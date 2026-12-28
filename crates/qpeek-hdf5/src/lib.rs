mod attrs;
mod reader;

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use hdf5_metno::plist::file_access::{FileAccess, FileCloseDegree};
use hdf5_metno::sync::sync;
use hdf5_metno::types::TypeDescriptor;
use hdf5_metno::{from_id, Dataset, File, Group};
use hdf5_metno_sys::h5f::{H5Fclose, H5Fopen, H5F_ACC_RDONLY};
use hdf5_metno_sys::h5i::{hid_t, H5Iis_valid};
use qpeek_core::{
    detect_supported_file_fast, global_cache_record, global_cache_remove, global_cache_touch,
    has_symbol_column_hint, has_time_column_hint, infer_column_timestamp_encoding_f64,
    infer_column_timestamp_encoding_i64, is_network_path, read_bytes_unlocked, ChartDataResult,
    ChartSeriesKind, ChartSeriesRequest, ColumnData, ColumnRole, ColumnSchema, CompressionKind,
    DataSource, DatasetAddress, DatasetMeta, FileFormat, FileStamp, OhlcvBar, QpeekError,
    QpeekResult, Slice3DSpec, SliceRequest, StreamingLineDownsampler, StreamingOhlcvDownsampler,
    TableSlice, TimestampEncoding, TreeNode, TreeNodeKind, DEFAULT_MAX_DECOMPRESSED_BYTES,
};

use crate::attrs::{
    format_storage_summary, format_type_descriptor_short, read_dataset_attributes_and_headers,
};
use crate::reader::{map_hdf5_type, read_dataset_columns, TabularLayout};

pub const FILTER_ID_DEFLATE: i32 = 1;
pub const FILTER_ID_LZF: i32 = 32000;
pub const FILTER_ID_BLOSC: i32 = 32001;
pub const FILTER_ID_ZSTD: i32 = 32015;

const MAX_GROUP_RECURSION_DEPTH: usize = 16;
const LAZY_SUBGROUP_MEMBER_THRESHOLD: usize = 64;
const CHART_STREAM_CHUNK_ROWS: usize = 16_384;
/// Aligned decoded row-window size (`4,096` rows = 8 scroll pages) cached in RAM to eliminate
/// repeated Zstd/Blosc/Deflate chunk decompression when scrolling 512-row table viewports.
const HOT_WINDOW_ROWS: usize = 4_096;
const MAX_HOT_WINDOWS_PER_FILE: usize = 8;
const MAX_HOT_WINDOW_BYTES: usize = 24 * 1024 * 1024;
const MAX_CACHED_HDF5_FILES: usize = 16;
const MAX_CACHED_HDF5_BYTES: usize = 128 * 1024 * 1024;
const MAX_EAGER_TS_SAMPLE_COLS: usize = 24;
/// Skips redundant Win32 `fs::metadata` syscalls across back-to-back 512-row scroll slices
/// on the same cached entry; bypassed on `inspect_*`, `read_chart_series`, and `F5` invalidation.
const STAMP_FRESHNESS_MS: u64 = 250;

#[inline]
fn monotonic_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

extern "C" {
    fn qpeek_register_hdf5_zstd_filter() -> c_int;
    fn qpeek_register_hdf5_vfds() -> c_int;
    fn qpeek_h5p_configure_readonly_fapl(fapl_id: hid_t) -> c_int;
    fn qpeek_h5p_configure_memory_fapl(fapl_id: hid_t, ptr: *const u8, len: usize) -> c_int;
    fn qpeek_zstd_decompress_stream_c(
        src: *const u8,
        src_len: usize,
        max_out: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> c_int;
    fn qpeek_free_c_buf(p: *mut c_void);
    fn qpeek_h5o_get_token(obj_id: hid_t, out_token: *mut u8) -> c_int;
    fn qpeek_h5l_classify_member(
        group_id: hid_t,
        name: *const c_char,
        out_link_type: *mut c_int,
        out_obj_type: *mut c_int,
        out_token: *mut u8,
    ) -> c_int;
    fn qpeek_hdf5_libversion(
        majnum: *mut c_uint,
        minnum: *mut c_uint,
        relnum: *mut c_uint,
    ) -> c_int;
    fn qpeek_hdf5_filter_avail(filter_id: c_int) -> c_int;
    #[cfg(test)]
    fn qpeek_h5p_set_zstd(dcpl_id: hid_t, level: c_uint) -> c_int;
}

thread_local! {
    static THREAD_ERRORS_SILENCED: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn ensure_thread_errors_silenced() {
    THREAD_ERRORS_SILENCED.with(|flag| {
        if !flag.get() {
            let _ = sync(|| hdf5_metno::silence_errors(true));
            flag.set(true);
        }
    });
}

/// Static `libhdf5` runtime and filter registration diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hdf5RuntimeInfo {
    pub version: String,
    pub deflate: bool,
    pub blosc: bool,
    pub lzf: bool,
    pub zstd: bool,
}

impl Hdf5RuntimeInfo {
    pub fn summary_badge(&self) -> String {
        let mut codecs = Vec::with_capacity(4);
        if self.deflate {
            codecs.push("zlib");
        }
        if self.blosc {
            codecs.push("blosc");
        }
        if self.lzf {
            codecs.push("lzf");
        }
        if self.zstd {
            codecs.push("zstd");
        }
        format!("libhdf5 {} [{}]", self.version, codecs.join("+"))
    }
}

static HDF5_INIT: OnceLock<Result<Hdf5RuntimeInfo, String>> = OnceLock::new();

/// Initializes `libhdf5` static filters (`zlib`, `blosc`, `lzf`, `zstd`) and custom Win32/Memory
/// read-only VFDs once per process and returns verified codec availability.
pub fn init_hdf5_runtime() -> QpeekResult<Hdf5RuntimeInfo> {
    let res = HDF5_INIT.get_or_init(|| {
        let deflate_crate = hdf5_metno::filters::deflate_available();
        let blosc_crate = hdf5_metno::filters::blosc_available();
        let lzf_crate = hdf5_metno::filters::lzf_available();

        sync(|| unsafe {
            let _ = hdf5_metno::silence_errors(true);

            if qpeek_register_hdf5_zstd_filter() < 0 {
                return Err("Failed to register built-in HDF5 Zstandard filter (32015)".to_string());
            }
            if qpeek_register_hdf5_vfds() < 0 {
                return Err("Failed to register custom HDF5 read-only VFDs".to_string());
            }

            let (mut maj, mut min, mut rel) = (0u32, 0u32, 0u32);
            if qpeek_hdf5_libversion(&mut maj, &mut min, &mut rel) < 0 {
                return Err("Failed to query static libhdf5 version".to_string());
            }

            let deflate = deflate_crate || qpeek_hdf5_filter_avail(FILTER_ID_DEFLATE) > 0;
            let blosc = blosc_crate || qpeek_hdf5_filter_avail(FILTER_ID_BLOSC) > 0;
            let lzf = lzf_crate || qpeek_hdf5_filter_avail(FILTER_ID_LZF) > 0;
            let zstd = qpeek_hdf5_filter_avail(FILTER_ID_ZSTD) > 0;

            Ok(Hdf5RuntimeInfo {
                version: format!("{maj}.{min}.{rel}"),
                deflate,
                blosc,
                lzf,
                zstd,
            })
        })
    });

    ensure_thread_errors_silenced();
    res.clone().map_err(|msg| QpeekError::engine("HDF5", msg))
}

/// Opens an HDF5 file strictly read-only with:
/// - Custom Windows full-share VFD (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`)
/// - `FileCloseDegree::Strong` (dropping `File` immediately closes all child handles and OS handle)
/// - `H5Pset_file_locking(fapl, 0, 1)` + 32 MiB Raw Data Chunk Cache + 256 KiB metadata/data sieving
/// Opens an HDF5 file strictly read-only with:
/// - Custom Windows full-share VFD (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`)
/// - `FileCloseDegree::Strong` (dropping `File` immediately closes all child handles and OS handle)
/// - `H5Pset_file_locking(fapl, 0, 1)` + 32 MiB Raw Data Chunk Cache + 256 KiB metadata/data sieving
pub fn open_hdf5_readonly_unlocked(path: &Path) -> QpeekResult<File> {
    init_hdf5_runtime()?;

    let path_str = path.to_str().ok_or_else(|| {
        QpeekError::engine(
            "HDF5",
            format!("Non-UTF-8 file path is not supported: '{}'", path.display()),
        )
    })?;
    let c_path = CString::new(path_str).map_err(|_| {
        QpeekError::engine(
            "HDF5",
            format!("Invalid NUL byte in file path: '{}'", path.display()),
        )
    })?;

    let fapl = FileAccess::build()
        .fclose_degree(FileCloseDegree::Strong)
        .finish()
        .map_err(|e| QpeekError::engine("HDF5", format!("Failed to build FAPL: {e}")))?;

    sync(|| unsafe {
        if qpeek_h5p_configure_readonly_fapl(fapl.id()) < 0 {
            return Err(QpeekError::engine(
                "HDF5",
                "Failed to configure full-share read-only HDF5 VFD",
            ));
        }
        let file_id = H5Fopen(c_path.as_ptr(), H5F_ACC_RDONLY, fapl.id());
        if file_id < 0 {
            return Err(QpeekError::engine(
                "HDF5",
                format!("Failed to open '{}'", path.display()),
            ));
        }
        from_id::<File>(file_id).map_err(|e| {
            if H5Iis_valid(file_id) > 0 {
                let _ = H5Fclose(file_id);
            }
            QpeekError::engine("HDF5", format!("Failed to wrap HDF5 File handle: {e}"))
        })
    })
}

/// Ensures an in-memory HDF5 `File` (`qpeek_mem_ro` VFD) always closes via `H5Fclose` strictly
/// before its backing `Arc<Vec<u8>>` allocation can be dropped.
struct GuardedHdf5File {
    file: File,
    _backing: Option<Arc<Vec<u8>>>,
}

impl std::ops::Deref for GuardedHdf5File {
    type Target = File;
    fn deref(&self) -> &Self::Target {
        &self.file
    }
}

fn open_hdf5_memory_image(bytes: Arc<Vec<u8>>) -> QpeekResult<GuardedHdf5File> {
    init_hdf5_runtime()?;

    let fapl = FileAccess::build()
        .fclose_degree(FileCloseDegree::Strong)
        .finish()
        .map_err(|e| QpeekError::engine("HDF5", format!("Failed to build memory FAPL: {e}")))?;
    let c_name = CString::new(format!(
        "qpeek_mem_{:x}_{}.h5",
        bytes.as_ptr() as usize,
        bytes.len()
    ))
    .expect("valid ascii virtual name");

    let file = sync(|| unsafe {
        if qpeek_h5p_configure_memory_fapl(fapl.id(), bytes.as_ptr(), bytes.len()) < 0 {
            return Err(QpeekError::engine(
                "HDF5",
                "Failed to configure zero-copy in-memory HDF5 VFD",
            ));
        }
        let file_id = H5Fopen(c_name.as_ptr(), H5F_ACC_RDONLY, fapl.id());
        if file_id < 0 {
            return Err(QpeekError::engine(
                "HDF5",
                "Failed to open in-memory HDF5 image",
            ));
        }
        from_id::<File>(file_id).map_err(|e| {
            if H5Iis_valid(file_id) > 0 {
                let _ = H5Fclose(file_id);
            }
            QpeekError::engine("HDF5", format!("Failed to wrap in-memory HDF5 handle: {e}"))
        })
    })?;
    Ok(GuardedHdf5File {
        file,
        _backing: Some(bytes),
    })
}

fn decompress_zstd_bytes_c(compressed: &[u8], max_out: usize) -> QpeekResult<Vec<u8>> {
    let mut out_ptr: *mut u8 = std::ptr::null_mut();
    let mut out_len: usize = 0;
    let rc = unsafe {
        qpeek_zstd_decompress_stream_c(
            compressed.as_ptr(),
            compressed.len(),
            max_out,
            &mut out_ptr,
            &mut out_len,
        )
    };
    if rc == -2 {
        return Err(QpeekError::engine(
            "HDF5",
            format!(
                "Decompressed .h5.zst exceeds safety cap ({} MiB)",
                max_out / (1024 * 1024)
            ),
        ));
    }
    if rc < 0 || out_ptr.is_null() {
        return Err(QpeekError::engine("HDF5", "Failed to decompress outer .zst HDF5 stream"));
    }
    let slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
    let owned = slice.to_vec();
    unsafe { qpeek_free_c_buf(out_ptr.cast()) };
    Ok(owned)
}

fn open_dataset_by_path(file: &File, internal_path: &str) -> QpeekResult<Dataset> {
    let trimmed = internal_path.trim();
    if trimmed.is_empty() || trimmed == "/" {
        return Err(QpeekError::NodeNotFound(
            "HDF5 root '/' is a Group, select a Dataset node".to_string(),
        ));
    }
    file.dataset(trimmed).map_err(|e| {
        QpeekError::NodeNotFound(format!("HDF5 dataset '{trimmed}' not found: {e}"))
    })
}

fn open_group_by_path(file: &File, internal_path: &str) -> QpeekResult<Group> {
    let trimmed = internal_path.trim();
    if trimmed.is_empty() || trimmed == "/" {
        return file
            .as_group()
            .map_err(|e| QpeekError::engine("HDF5", e.to_string()));
    }
    file.group(trimmed)
        .map_err(|e| QpeekError::NodeNotFound(format!("HDF5 group '{trimmed}' not found: {e}")))
}

fn enumerate_group_nodes_safe(
    file_path: &Path,
    group: &Group,
    parent_path: &str,
    depth: usize,
    lazy_subgroups: bool,
    visited_tokens: &mut HashSet<[u8; 16]>,
) -> Vec<TreeNode> {
    if depth > MAX_GROUP_RECURSION_DEPTH {
        return Vec::new();
    }
    let Ok(member_names) = group.member_names() else {
        return Vec::new();
    };

    let use_lazy_children = lazy_subgroups || member_names.len() > LAZY_SUBGROUP_MEMBER_THRESHOLD;
    let mut nodes = Vec::with_capacity(member_names.len());

    for name in member_names {
        let full_path = if parent_path == "/" {
            format!("/{name}")
        } else {
            format!("{parent_path}/{name}")
        };

        let mut link_type: c_int = 0;
        let mut obj_type: c_int = -1;
        let mut token = [0u8; 16];
        let classify_ok = CString::new(name.as_str()).ok().is_some_and(|cname| {
            sync(|| unsafe {
                qpeek_h5l_classify_member(
                    group.id(),
                    cname.as_ptr(),
                    &mut link_type,
                    &mut obj_type,
                    token.as_mut_ptr(),
                ) >= 0
            })
        });

        // External links (`H5L_TYPE_EXTERNAL`) must NEVER be auto-followed with default locked FAPL!
        if classify_ok && link_type == 2 {
            nodes.push(TreeNode {
                id: format!("h5:{}:{full_path}:extlink", file_path.display()),
                name: name.clone(),
                kind: TreeNodeKind::Broken {
                    name,
                    reason: "External HDF5 file link (skipped to preserve lock-free safety)"
                        .to_string(),
                },
                expandable: false,
                badge: Some("ExtLink".to_string()),
                children: None,
            });
            continue;
        }

        if classify_ok && obj_type == 0 {
            // Group node: check cyclic hard/soft link via `H5O_token_t`!
            let is_nonzero_tok = token.iter().any(|&b| b != 0);
            if is_nonzero_tok && !visited_tokens.insert(token) {
                nodes.push(TreeNode {
                    id: format!("h5:{}:{full_path}:cycle", file_path.display()),
                    name: name.clone(),
                    kind: TreeNodeKind::Broken {
                        name,
                        reason: "Cyclic HDF5 group link detected".to_string(),
                    },
                    expandable: false,
                    badge: Some("Cycle".to_string()),
                    children: None,
                });
                continue;
            }

            if use_lazy_children && depth >= 1 {
                if is_nonzero_tok {
                    visited_tokens.remove(&token);
                }
                nodes.push(TreeNode {
                    id: format!("h5:{}:{full_path}", file_path.display()),
                    name,
                    kind: TreeNodeKind::Group {
                        address: DatasetAddress::new(file_path, FileFormat::Hdf5, full_path),
                        child_count: None,
                    },
                    expandable: true,
                    badge: Some("Group".to_string()),
                    children: None,
                });
                continue;
            }

            if let Ok(sub_group) = group.group(&name) {
                if use_lazy_children {
                    // At root depth on SMB/large HDF5: peek member count without opening sub-datasets!
                    let sub_count = sub_group.member_names().map(|m| m.len()).unwrap_or(0);
                    if is_nonzero_tok {
                        visited_tokens.remove(&token);
                    }
                    nodes.push(TreeNode {
                        id: format!("h5:{}:{full_path}", file_path.display()),
                        name,
                        kind: TreeNodeKind::Group {
                            address: DatasetAddress::new(file_path, FileFormat::Hdf5, full_path),
                            child_count: Some(sub_count),
                        },
                        expandable: sub_count > 0,
                        badge: Some(format!("Group({sub_count})")),
                        children: if sub_count > 0 { None } else { Some(Vec::new()) },
                    });
                } else {
                    let children = enumerate_group_nodes_safe(
                        file_path,
                        &sub_group,
                        &full_path,
                        depth + 1,
                        false,
                        visited_tokens,
                    );
                    if is_nonzero_tok {
                        visited_tokens.remove(&token);
                    }
                    let count = children.len();
                    nodes.push(TreeNode {
                        id: format!("h5:{}:{full_path}", file_path.display()),
                        name,
                        kind: TreeNodeKind::Group {
                            address: DatasetAddress::new(file_path, FileFormat::Hdf5, full_path),
                            child_count: Some(count),
                        },
                        expandable: count > 0,
                        badge: Some(format!("Group({count})")),
                        children: Some(children),
                    });
                }
                continue;
            }
            if is_nonzero_tok {
                visited_tokens.remove(&token);
            }
        }

        if (!classify_ok || obj_type == 1) && group.dataset(&name).is_ok() {
            let ds = group.dataset(&name).unwrap();
            let shape = ds.shape();
            let desc_opt = ds.dtype().ok().and_then(|dt| dt.to_descriptor().ok());
            let dtype_summary = desc_opt
                .as_ref()
                .map(format_type_descriptor_short)
                .unwrap_or_else(|| "opaque".to_string());

            let shape_badge = match (&desc_opt, shape.len()) {
                (Some(TypeDescriptor::Compound(ct)), 1) => {
                    format!("Tick[{}×{}]", shape[0], ct.fields.len())
                }
                (Some(TypeDescriptor::Compound(ct)), 2) if shape[0] == 1 || shape[1] == 1 => {
                    format!("Tick[{}×{}]", shape[0] * shape[1], ct.fields.len())
                }
                (_, 0) => "Scalar".to_string(),
                (_, 3) => format!("3D[{}×{}×{}]", shape[0], shape[1], shape[2]),
                _ => format!(
                    "[{}]",
                    shape
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join("×")
                ),
            };

            let mut addr = DatasetAddress::new(file_path, FileFormat::Hdf5, full_path);
            if shape.len() == 3 {
                addr.slice_3d = Some(Slice3DSpec {
                    fixed_axis: 0,
                    fixed_index: 0,
                    axis_len: shape[0],
                });
            }

            nodes.push(TreeNode {
                id: format!("h5:{}:{}", file_path.display(), addr.internal_path),
                name,
                kind: TreeNodeKind::Dataset {
                    address: addr,
                    shape,
                    dtype_summary,
                },
                expandable: false,
                badge: Some(shape_badge),
                children: None,
            });
        } else {
            nodes.push(TreeNode {
                id: format!("h5:{}:{full_path}:broken", file_path.display()),
                name: name.clone(),
                kind: TreeNodeKind::Broken {
                    name,
                    reason: "Unresolved HDF5 link or unsupported object".to_string(),
                },
                expandable: false,
                badge: Some("Broken".to_string()),
                children: None,
            });
        }
    }
    nodes
}

fn infer_timestamp_for_column(col_name: &str, data: &ColumnData) -> Option<TimestampEncoding> {
    match data {
        ColumnData::Int64 { .. } | ColumnData::UInt64 { .. } => {
            let vals = data.valid_i64_samples(32);
            infer_column_timestamp_encoding_i64(col_name, &vals)
        }
        ColumnData::Float64 { .. } => {
            let vals = data.valid_f64_samples(32);
            infer_column_timestamp_encoding_f64(col_name, &vals)
        }
        _ => None,
    }
}

fn slice_cached_column(col: &ColumnData, rel_start: usize, count: usize) -> ColumnData {
    let end = (rel_start + count).min(col.len());
    if rel_start >= end {
        return ColumnData::Nulls(0);
    }
    let slice_v = |v: &Option<Vec<bool>>| v.as_ref().map(|b| b[rel_start..end].to_vec());
    match col {
        ColumnData::Nulls(_) => ColumnData::Nulls(end - rel_start),
        ColumnData::Bool { values, validity } => ColumnData::Bool {
            values: values[rel_start..end].to_vec(),
            validity: slice_v(validity),
        },
        ColumnData::Int64 { values, validity } => ColumnData::Int64 {
            values: values[rel_start..end].to_vec(),
            validity: slice_v(validity),
        },
        ColumnData::UInt64 { values, validity } => ColumnData::UInt64 {
            values: values[rel_start..end].to_vec(),
            validity: slice_v(validity),
        },
        ColumnData::Float64 { values, validity } => ColumnData::Float64 {
            values: values[rel_start..end].to_vec(),
            validity: slice_v(validity),
        },
        ColumnData::Float32 { values, validity } => ColumnData::Float32 {
            values: values[rel_start..end].to_vec(),
            validity: slice_v(validity),
        },
        ColumnData::Strings { values, validity } => ColumnData::Strings {
            values: values[rel_start..end].to_vec(),
            validity: slice_v(validity),
        },
        ColumnData::CompactStrings { .. } => {
            let mut b = qpeek_core::CompactStringBuilder::with_capacity(
                end - rel_start,
                (end - rel_start) * 12,
            );
            for r in rel_start..end {
                match col.cell_at(r) {
                    qpeek_core::CellRef::Str(s) => b.push_str(s),
                    qpeek_core::CellRef::Null => b.push_null(),
                    _ => b.push_str(""),
                }
            }
            b.finish()
        }
        ColumnData::Bytes { values, validity } => ColumnData::Bytes {
            values: values[rel_start..end].to_vec(),
            validity: slice_v(validity),
        },
    }
}

#[derive(Clone)]
struct DecodedHdf5Window {
    internal_path: String,
    slice_3d: Option<Slice3DSpec>,
    window_start: usize,
    window_rows: usize,
    total_rows: usize,
    total_cols: usize,
    col_indices: Vec<usize>,
    columns: Arc<Vec<ColumnData>>,
    approx_bytes: usize,
}

struct CachedHdf5Entry {
    stamp: FileStamp,
    last_verified_ms: AtomicU64,
    outer_compression: CompressionKind,
    /// Only `Some` for `.h5.zst` / `.hdf5.zst` outer-compressed archives (`0` OS handles held!).
    zstd_memory_image: Option<Arc<Vec<u8>>>,
    metas: Mutex<HashMap<(String, Option<Slice3DSpec>), DatasetMeta>>,
    hot_windows: Mutex<VecDeque<DecodedHdf5Window>>,
}

impl CachedHdf5Entry {
    fn approx_ram_bytes(&self) -> usize {
        let img = self.zstd_memory_image.as_ref().map_or(0, |b| b.len());
        let win: usize = self
            .hot_windows
            .lock()
            .map(|w| w.iter().map(|s| s.approx_bytes).sum())
            .unwrap_or(0);
        let metas = self.metas.lock().map_or(0, |m| m.len() * 4096);
        img + win + metas + 1024
    }

    fn open_file(&self, path: &Path) -> QpeekResult<GuardedHdf5File> {
        match &self.zstd_memory_image {
            Some(bytes) => open_hdf5_memory_image(bytes.clone()),
            None => Ok(GuardedHdf5File {
                file: open_hdf5_readonly_unlocked(path)?,
                _backing: None,
            }),
        }
    }
}

#[derive(Default)]
struct Hdf5LruState {
    entries: HashMap<PathBuf, Arc<CachedHdf5Entry>>,
    order: VecDeque<PathBuf>,
}

/// Lock-free HDF5 engine (static `libhdf5`, custom Windows `FILE_SHARE_DELETE` VFD, zero held handles when idle).
pub struct Hdf5Engine {
    state: Mutex<Hdf5LruState>,
}

impl std::fmt::Debug for Hdf5Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hdf5Engine").finish()
    }
}

impl Default for Hdf5Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Hdf5Engine {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(Hdf5LruState::default()),
        }
    }

    fn load_or_refresh(
        &self,
        path: &Path,
        force_stamp_check: bool,
    ) -> QpeekResult<Arc<CachedHdf5Entry>> {
        init_hdf5_runtime()?;
        let now_ms = monotonic_ms();

        if !force_stamp_check {
            if let Ok(mut st) = self.state.lock() {
                if let Some(existing) = st.entries.get(path).cloned() {
                    if now_ms.saturating_sub(existing.last_verified_ms.load(Ordering::Relaxed))
                        < STAMP_FRESHNESS_MS
                    {
                        st.order.retain(|k| k != path);
                        st.order.push_back(path.to_path_buf());
                        global_cache_touch(FileFormat::Hdf5, path);
                        return Ok(existing);
                    }
                }
            }
        }

        let current_stamp = FileStamp::capture(path)?;

        if let Ok(mut st) = self.state.lock() {
            if let Some(existing) = st.entries.get(path).cloned() {
                if existing.stamp == current_stamp {
                    existing.last_verified_ms.store(now_ms, Ordering::Relaxed);
                    st.order.retain(|k| k != path);
                    st.order.push_back(path.to_path_buf());
                    global_cache_touch(FileFormat::Hdf5, path);
                    return Ok(existing);
                }
            }
        }

        let outer_comp = detect_supported_file_fast(path)
            .map(|d| d.compression)
            .unwrap_or(CompressionKind::None);

        let zstd_memory_image = match outer_comp {
            CompressionKind::None => None,
            CompressionKind::Zstd => {
                let (_, raw_zst) = read_bytes_unlocked(path)?;
                let decompressed = decompress_zstd_bytes_c(&raw_zst, DEFAULT_MAX_DECOMPRESSED_BYTES)?;
                drop(raw_zst);
                Some(Arc::new(decompressed))
            }
            CompressionKind::Gzip => {
                return Err(QpeekError::engine(
                    "HDF5",
                    "Outer .gz wrapper on HDF5 container is not directly seekable; please gunzip the outer .gz wrapper (internal HDF5 zlib/deflate/blosc/lzf/zstd chunks are supported natively).",
                ));
            }
        };

        let entry = Arc::new(CachedHdf5Entry {
            stamp: current_stamp,
            last_verified_ms: AtomicU64::new(now_ms),
            outer_compression: outer_comp,
            zstd_memory_image,
            metas: Mutex::new(HashMap::new()),
            hot_windows: Mutex::new(VecDeque::with_capacity(MAX_HOT_WINDOWS_PER_FILE)),
        });

        let incoming = entry.approx_ram_bytes();
        if let Ok(mut st) = self.state.lock() {
            st.entries.remove(path);
            st.order.retain(|k| k != path);

            let mut total: usize = st.entries.values().map(|e| e.approx_ram_bytes()).sum();
            while !st.order.is_empty()
                && (st.entries.len() >= MAX_CACHED_HDF5_FILES
                    || total.saturating_add(incoming) > MAX_CACHED_HDF5_BYTES)
            {
                if let Some(evict) = st.order.pop_front() {
                    if let Some(old) = st.entries.remove(&evict) {
                        total = total.saturating_sub(old.approx_ram_bytes());
                        global_cache_remove(FileFormat::Hdf5, Some(&evict));
                    }
                }
            }
            st.order.push_back(path.to_path_buf());
            st.entries.insert(path.to_path_buf(), entry.clone());
        }
        global_cache_record(FileFormat::Hdf5, path, incoming);
        Ok(entry)
    }
}

impl DataSource for Hdf5Engine {
    fn format(&self) -> FileFormat {
        FileFormat::Hdf5
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        sync(|| {
            let entry = self.load_or_refresh(path, true)?;
            let file = entry.open_file(path)?;
            let root_group = file
                .as_group()
                .map_err(|e| QpeekError::engine("HDF5", e.to_string()))?;

            let mut visited = HashSet::new();
            let mut root_tok = [0u8; 16];
            if unsafe { qpeek_h5o_get_token(root_group.id(), root_tok.as_mut_ptr()) } >= 0
                && root_tok.iter().any(|&b| b != 0)
            {
                visited.insert(root_tok);
            }
            let lazy = is_network_path(path);
            let nodes =
                enumerate_group_nodes_safe(path, &root_group, "/", 0, lazy, &mut visited);
            drop(root_group);
            drop(file);
            Ok((entry.stamp, nodes))
        })
    }

    fn inspect_group_children(&self, address: &DatasetAddress) -> QpeekResult<Vec<TreeNode>> {
        sync(|| {
            let path = &address.file_path;
            let entry = self.load_or_refresh(path, true)?;
            let file = entry.open_file(path)?;
            let grp = open_group_by_path(&file, &address.internal_path)?;

            let mut visited = HashSet::new();
            let mut grp_tok = [0u8; 16];
            if unsafe { qpeek_h5o_get_token(grp.id(), grp_tok.as_mut_ptr()) } >= 0
                && grp_tok.iter().any(|&b| b != 0)
            {
                visited.insert(grp_tok);
            }
            let nodes = enumerate_group_nodes_safe(
                path,
                &grp,
                &address.internal_path,
                1,
                true,
                &mut visited,
            );
            drop(grp);
            drop(file);
            Ok(nodes)
        })
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        sync(|| {
            let path = &address.file_path;
            let entry = self.load_or_refresh(path, true)?;
            let cache_key = (address.internal_path.clone(), address.slice_3d);

            if let Ok(guard) = entry.metas.lock() {
                if let Some(cached) = guard.get(&cache_key) {
                    return Ok(cached.clone());
                }
            }

            let file = entry.open_file(path)?;
            let ds = open_dataset_by_path(&file, &address.internal_path)?;

            let raw_shape = ds.shape();
            let dtype = ds
                .dtype()
                .map_err(|e| QpeekError::engine("HDF5", format!("Failed to read dtype: {e}")))?;
            let desc = dtype.to_descriptor().map_err(|e| {
                QpeekError::engine("HDF5", format!("Unsupported HDF5 datatype: {e}"))
            })?;

            let layout = TabularLayout::resolve(&raw_shape, &desc, address.slice_3d);
            let row_count = layout.row_count();
            let col_count = layout.col_count();

            let (attributes, header_names) = read_dataset_attributes_and_headers(&ds, col_count);
            let mut storage_summary = format_storage_summary(&ds);
            if entry.outer_compression == CompressionKind::Zstd {
                storage_summary.push_str(" · outer zstd");
            }

            let mut col_specs: Vec<(String, String, qpeek_core::LogicalType)> =
                Vec::with_capacity(col_count);

            match &layout {
                TabularLayout::Compound1D { compound, .. } => {
                    for field in &compound.fields {
                        col_specs.push((
                            field.name.clone(),
                            format_type_descriptor_short(&field.ty),
                            map_hdf5_type(&field.ty),
                        ));
                    }
                }
                TabularLayout::Scalar { compound: Some(ct) } => {
                    for field in &ct.fields {
                        col_specs.push((
                            field.name.clone(),
                            format_type_descriptor_short(&field.ty),
                            map_hdf5_type(&field.ty),
                        ));
                    }
                }
                _ => {
                    let raw_t = format_type_descriptor_short(&desc);
                    let logical_t = map_hdf5_type(&desc);

                    for c in 0..col_count {
                        let name = header_names
                            .as_ref()
                            .and_then(|v| v.get(c).cloned())
                            .unwrap_or_else(|| {
                                if col_count == 1 {
                                    address
                                        .internal_path
                                        .rsplit('/')
                                        .find(|s| !s.is_empty())
                                        .unwrap_or("col_0")
                                        .to_string()
                                } else {
                                    format!("col_{c}")
                                }
                            });
                        col_specs.push((name, raw_t.clone(), logical_t.clone()));
                    }
                }
            }

            // Sample up to 32 rows on time-hinted numeric columns + leading 16 numeric columns (capped at 24)
            let mut hinted_indices = Vec::new();
            let mut leading_indices = Vec::new();
            for (i, (name, _, lt)) in col_specs.iter().enumerate() {
                if matches!(
                    lt,
                    qpeek_core::LogicalType::Int64
                        | qpeek_core::LogicalType::UInt64
                        | qpeek_core::LogicalType::Float64
                ) {
                    if has_time_column_hint(name) {
                        hinted_indices.push(i);
                    } else if i < 16 {
                        leading_indices.push(i);
                    }
                }
            }
            let mut candidate_indices = hinted_indices;
            for i in leading_indices {
                if candidate_indices.len() >= MAX_EAGER_TS_SAMPLE_COLS {
                    break;
                }
                candidate_indices.push(i);
            }
            candidate_indices.sort_unstable();
            candidate_indices.dedup();

            let mut inferred_ts: Vec<Option<TimestampEncoding>> = vec![None; col_count];
            if row_count > 0 && !candidate_indices.is_empty() {
                let sample_rows = row_count.min(32);
                if let Ok(sample_cols) =
                    read_dataset_columns(&ds, &desc, &layout, 0, sample_rows, &candidate_indices)
                {
                    for (pos, &col_idx) in candidate_indices.iter().enumerate() {
                        let name = &col_specs[col_idx].0;
                        inferred_ts[col_idx] = infer_timestamp_for_column(name, &sample_cols[pos]);
                    }
                }
            }

            drop(ds);
            drop(file);

            let mut has_frozen_ts = false;
            let mut columns = Vec::with_capacity(col_count);
            for (idx, (name, raw_type, logical_type)) in col_specs.into_iter().enumerate() {
                let ts = inferred_ts[idx];
                let is_first_ts = ts.is_some() && !has_frozen_ts;
                if ts.is_some() {
                    has_frozen_ts = true;
                }
                let frozen_by_default = is_first_ts || has_symbol_column_hint(&name);
                columns.push(ColumnSchema {
                    index: idx,
                    name,
                    raw_type,
                    logical_type,
                    role: ColumnRole::Regular,
                    nullable: false,
                    frozen_by_default,
                    inferred_timestamp: ts,
                    stats: None,
                });
            }

            let mut resolved_addr = address.clone();
            if let Some(s3) = layout.resolved_slice_3d() {
                resolved_addr.slice_3d = Some(s3);
            }

            let meta = DatasetMeta {
                address: resolved_addr.clone(),
                file_stamp: entry.stamp,
                row_count,
                col_count,
                raw_shape,
                columns,
                attributes,
                storage_summary: Some(storage_summary),
                csv_info: None,
            };

            if let Ok(mut guard) = entry.metas.lock() {
                guard.insert(cache_key, meta.clone());
                if resolved_addr.slice_3d != address.slice_3d {
                    guard.insert(
                        (resolved_addr.internal_path.clone(), resolved_addr.slice_3d),
                        meta.clone(),
                    );
                }
            }
            global_cache_record(FileFormat::Hdf5, path, entry.approx_ram_bytes());

            Ok(meta)
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        sync(|| {
            let path = &req.address.file_path;
            let entry = self.load_or_refresh(path, false)?;

            // 1. Check 4,096-row decoded hot window cache first (0 file opens, 0 chunk re-decompressions!)
            if req.row_limit > 0 {
                if let Ok(guard) = entry.hot_windows.lock() {
                    for win in guard.iter().rev() {
                        if win.internal_path == req.address.internal_path
                            && win.slice_3d == req.address.slice_3d
                            && req.row_offset >= win.window_start
                        {
                            let req_end = req
                                .row_offset
                                .saturating_add(req.row_limit)
                                .min(win.total_rows);
                            let win_end = win.window_start + win.window_rows;
                            if req_end <= win_end {
                                let wanted_cols: Vec<usize> = match &req.col_indices {
                                    Some(c) => c.clone(),
                                    None => win.col_indices.clone(),
                                };
                                let all_covered = match &req.col_indices {
                                    Some(_) => wanted_cols
                                        .iter()
                                        .all(|c| win.col_indices.contains(c)),
                                    None => {
                                        win.col_indices.len() == win.total_cols
                                            && win.col_indices.len() == win.columns.len()
                                            && win
                                                .col_indices
                                                .iter()
                                                .enumerate()
                                                .all(|(i, &c)| i == c)
                                    }
                                };
                                if all_covered {
                                    let rel = req.row_offset - win.window_start;
                                    let cnt = req_end.saturating_sub(req.row_offset);
                                    let mut sliced_cols = Vec::with_capacity(wanted_cols.len());
                                    let mut found_all = true;
                                    for &cid in &wanted_cols {
                                        if let Some(pos) =
                                            win.col_indices.iter().position(|&x| x == cid)
                                        {
                                            sliced_cols
                                                .push(slice_cached_column(&win.columns[pos], rel, cnt));
                                        } else {
                                            found_all = false;
                                            break;
                                        }
                                    }
                                    if found_all {
                                        let row_count =
                                            sliced_cols.first().map_or(0, ColumnData::len);
                                        return Ok(TableSlice {
                                            address: req.address.clone(),
                                            file_stamp: entry.stamp,
                                            row_offset: req.row_offset,
                                            row_count,
                                            total_rows: win.total_rows,
                                            col_indices: wanted_cols,
                                            columns: sliced_cols,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let file = entry.open_file(path)?;
            let ds = open_dataset_by_path(&file, &req.address.internal_path)?;

            let raw_shape = ds.shape();
            let dtype = ds
                .dtype()
                .map_err(|e| QpeekError::engine("HDF5", format!("Failed to read dtype: {e}")))?;
            let desc = dtype.to_descriptor().map_err(|e| {
                QpeekError::engine("HDF5", format!("Unsupported HDF5 datatype: {e}"))
            })?;

            let layout = TabularLayout::resolve(&raw_shape, &desc, req.address.slice_3d);
            let total_rows = layout.row_count();
            let total_cols = layout.col_count();
            let col_indices: Vec<usize> = match &req.col_indices {
                Some(cols) => cols.clone(),
                None => (0..total_cols).collect(),
            };

            // When reading a viewport page (`<= 1,024` rows) on a chunked or network HDF5 dataset
            // with reasonable width (`<= 64` projected columns), decode an aligned 4,096-row window
            // in one shot so the next 7 scroll pages hit pure RAM without re-opening or re-decompressing!
            let is_chunked_or_net = ds.chunk().is_some() || is_network_path(path);
            if is_chunked_or_net
                && total_rows > HOT_WINDOW_ROWS / 2
                && req.row_limit > 0
                && req.row_limit <= 1024
                && col_indices.len() <= 64
                && req.row_offset < total_rows
            {
                let win_start = (req.row_offset / HOT_WINDOW_ROWS) * HOT_WINDOW_ROWS;
                let win_limit = HOT_WINDOW_ROWS.min(total_rows - win_start);
                if req.row_offset + req.row_limit.min(total_rows - req.row_offset)
                    <= win_start + win_limit
                {
                    let mut win_cols =
                        read_dataset_columns(&ds, &desc, &layout, win_start, win_limit, &col_indices)?;
                    drop(ds);
                    drop(file);

                    for c in &mut win_cols {
                        c.compact_in_place();
                    }
                    let win_rows = win_cols.first().map_or(0, ColumnData::len);
                    let approx_bytes: usize =
                        win_cols.iter().map(ColumnData::approx_heap_bytes).sum();

                    let rel = req.row_offset - win_start;
                    let cnt = req
                        .row_limit
                        .min(total_rows - req.row_offset)
                        .min(win_rows.saturating_sub(rel));
                    let out_cols: Vec<ColumnData> = win_cols
                        .iter()
                        .map(|c| slice_cached_column(c, rel, cnt))
                        .collect();
                    let row_count = out_cols.first().map_or(0, ColumnData::len);

                    if approx_bytes <= MAX_HOT_WINDOW_BYTES {
                        if let Ok(mut guard) = entry.hot_windows.lock() {
                            guard.retain(|w| {
                                !(w.internal_path == req.address.internal_path
                                    && w.slice_3d == req.address.slice_3d
                                    && w.window_start == win_start)
                            });
                            let mut cur_bytes: usize = guard.iter().map(|w| w.approx_bytes).sum();
                            while !guard.is_empty()
                                && (guard.len() >= MAX_HOT_WINDOWS_PER_FILE
                                    || cur_bytes.saturating_add(approx_bytes)
                                        > MAX_HOT_WINDOW_BYTES)
                            {
                                if let Some(evicted) = guard.pop_front() {
                                    cur_bytes = cur_bytes.saturating_sub(evicted.approx_bytes);
                                }
                            }
                            guard.push_back(DecodedHdf5Window {
                                internal_path: req.address.internal_path.clone(),
                                slice_3d: req.address.slice_3d,
                                window_start: win_start,
                                window_rows: win_rows,
                                total_rows,
                                total_cols,
                                col_indices: col_indices.clone(),
                                columns: Arc::new(win_cols),
                                approx_bytes,
                            });
                        }
                        global_cache_record(FileFormat::Hdf5, path, entry.approx_ram_bytes());
                    }

                    return Ok(TableSlice {
                        address: req.address.clone(),
                        file_stamp: entry.stamp,
                        row_offset: req.row_offset,
                        row_count,
                        total_rows,
                        col_indices,
                        columns: out_cols,
                    });
                }
            }

            let columns = read_dataset_columns(
                &ds,
                &desc,
                &layout,
                req.row_offset,
                req.row_limit,
                &col_indices,
            )?;
            drop(ds);
            drop(file);

            let row_count = columns.first().map_or(0, ColumnData::len);
            Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: entry.stamp,
                row_offset: req.row_offset,
                row_count,
                total_rows,
                col_indices,
                columns,
            })
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        sync(|| {
            let path = &req.address.file_path;
            let entry = self.load_or_refresh(path, true)?;

            // Reuse cached column names if already inspected (avoids redundant 32-row timestamp reads!)
            let cached_col_names: Option<Vec<String>> = entry.metas.lock().ok().and_then(|g| {
                g.get(&(req.address.internal_path.clone(), req.address.slice_3d))
                    .map(|m| m.columns.iter().map(|c| c.name.clone()).collect())
            });

            let file = entry.open_file(path)?;
            let ds = open_dataset_by_path(&file, &req.address.internal_path)?;
            let raw_shape = ds.shape();
            let desc = ds
                .dtype()
                .and_then(|d| d.to_descriptor())
                .map_err(|e| QpeekError::engine("HDF5", e.to_string()))?;
            let layout = TabularLayout::resolve(&raw_shape, &desc, req.address.slice_3d);
            let total_rows = layout.row_count();

            if total_rows == 0 || req.row_start >= total_rows {
                drop(ds);
                drop(file);
                return match &req.kind {
                    ChartSeriesKind::Line { .. } => Ok(ChartDataResult::Lines {
                        address: req.address.clone(),
                        total_rows_scanned: 0,
                        downsampled: false,
                        series: Vec::new(),
                    }),
                    ChartSeriesKind::Candlestick { .. } => Ok(ChartDataResult::Candles {
                        address: req.address.clone(),
                        total_rows_scanned: 0,
                        downsampled: false,
                        bars: Vec::new(),
                    }),
                };
            }

            let end = req.row_end.unwrap_or(total_rows).min(total_rows);
            let row_limit = end.saturating_sub(req.row_start);

            // Align streaming chunk rows with HDF5 chunk row dimension when chunked so no chunk is split!
            let base_chunk = ds
                .chunk()
                .and_then(|c| c.first().copied())
                .filter(|&r| r > 0)
                .map(|r| {
                    if r >= CHART_STREAM_CHUNK_ROWS {
                        r.min(65_536)
                    } else {
                        (CHART_STREAM_CHUNK_ROWS / r).max(1) * r
                    }
                })
                .unwrap_or(CHART_STREAM_CHUNK_ROWS);

            let result = match &req.kind {
                ChartSeriesKind::Line { x_col, y_cols } => {
                    let mut requested = Vec::new();
                    if let Some(x) = *x_col {
                        requested.push(x);
                    }
                    requested.extend_from_slice(y_cols);

                    let resolve_col_name = |col_idx: usize| -> String {
                        if let Some(names) = &cached_col_names {
                            if let Some(n) = names.get(col_idx) {
                                return n.clone();
                            }
                        }
                        match &layout {
                            TabularLayout::Compound1D { compound, .. }
                            | TabularLayout::Scalar {
                                compound: Some(compound),
                            } => compound
                                .fields
                                .get(col_idx)
                                .map(|f| f.name.clone())
                                .unwrap_or_else(|| format!("col_{col_idx}")),
                            _ => format!("col_{col_idx}"),
                        }
                    };

                    let mut downsamplers: Vec<(String, StreamingLineDownsampler)> = y_cols
                        .iter()
                        .map(|&col_idx| {
                            (
                                resolve_col_name(col_idx),
                                StreamingLineDownsampler::new(
                                    row_limit,
                                    req.row_start,
                                    req.target_buckets,
                                ),
                            )
                        })
                        .collect();

                    let has_x = x_col.is_some();
                    let mut scanned = 0usize;
                    while scanned < row_limit {
                        let step = base_chunk.min(row_limit - scanned);
                        let cols = read_dataset_columns(
                            &ds,
                            &desc,
                            &layout,
                            req.row_start + scanned,
                            step,
                            &requested,
                        )?;
                        let n = cols.first().map_or(0, ColumnData::len);
                        if n == 0 {
                            break;
                        }
                        let x_vals = has_x.then(|| cols[0].to_f64_vec());
                        let y_slice = if has_x { &cols[1..] } else { &cols[..] };
                        for (s_idx, col) in y_slice.iter().enumerate() {
                            let ys = col.to_f64_vec();
                            let ds_acc = &mut downsamplers[s_idx].1;
                            for (i, &y) in ys.iter().enumerate() {
                                let xv = x_vals.as_ref().and_then(|v| v.get(i).copied());
                                ds_acc.push(scanned + i, xv, y);
                            }
                        }
                        scanned += n;
                    }

                    let mut any_downsampled = false;
                    let series = downsamplers
                        .into_iter()
                        .map(|(name, ds_acc)| {
                            let (is_ds, pts) = ds_acc.finish();
                            any_downsampled |= is_ds;
                            (name, pts)
                        })
                        .collect();

                    Ok(ChartDataResult::Lines {
                        address: req.address.clone(),
                        total_rows_scanned: scanned,
                        downsampled: any_downsampled,
                        series,
                    })
                }
                ChartSeriesKind::Candlestick {
                    time_col,
                    open_col,
                    high_col,
                    low_col,
                    close_col,
                    volume_col,
                } => {
                    let mut requested = vec![*open_col, *high_col, *low_col, *close_col];
                    let time_pos = time_col.map(|c| {
                        requested.push(c);
                        requested.len() - 1
                    });
                    let vol_pos = volume_col.map(|c| {
                        requested.push(c);
                        requested.len() - 1
                    });

                    let mut agg = StreamingOhlcvDownsampler::new(row_limit, req.target_buckets);
                    let mut scanned = 0usize;
                    while scanned < row_limit {
                        let step = base_chunk.min(row_limit - scanned);
                        let cols = read_dataset_columns(
                            &ds,
                            &desc,
                            &layout,
                            req.row_start + scanned,
                            step,
                            &requested,
                        )?;
                        let opens = cols[0].to_f64_vec();
                        if opens.is_empty() {
                            break;
                        }
                        let highs = cols[1].to_f64_vec();
                        let lows = cols[2].to_f64_vec();
                        let closes = cols[3].to_f64_vec();
                        let times = time_pos.map(|p| cols[p].to_opt_i64_vec());
                        let vols = vol_pos.map(|p| cols[p].to_f64_vec());

                        let n = opens
                            .len()
                            .min(highs.len())
                            .min(lows.len())
                            .min(closes.len());
                        for i in 0..n {
                            let local_idx = scanned + i;
                            let abs_row = req.row_start + local_idx;
                            agg.push(
                                local_idx,
                                OhlcvBar {
                                    source_row_start: abs_row,
                                    source_row_end: abs_row,
                                    timestamp_raw: times.as_ref().and_then(|t| t[i]),
                                    open: opens[i],
                                    high: highs[i],
                                    low: lows[i],
                                    close: closes[i],
                                    volume: vols.as_ref().map(|v| v[i]),
                                },
                            );
                        }
                        scanned += n;
                    }

                    let (downsampled, bars) = agg.finish();
                    Ok(ChartDataResult::Candles {
                        address: req.address.clone(),
                        total_rows_scanned: scanned,
                        downsampled,
                        bars,
                    })
                }
            };

            drop(ds);
            drop(file);
            result
        })
    }

    fn invalidate_cache(&self, path: Option<&Path>) {
        if let Ok(mut st) = self.state.lock() {
            match path {
                Some(p) => {
                    st.entries.remove(p);
                    st.order.retain(|k| k != p);
                }
                None => {
                    st.entries.clear();
                    st.order.clear();
                }
            }
        }
        global_cache_remove(FileFormat::Hdf5, path);
    }

    fn invalidate_cache_prefix(&self, dir_prefix: &Path) {
        let mut evicted = Vec::new();
        if let Ok(mut st) = self.state.lock() {
            st.entries.retain(|k, _| {
                if k.starts_with(dir_prefix) {
                    evicted.push(k.clone());
                    false
                } else {
                    true
                }
            });
            st.order.retain(|k| !k.starts_with(dir_prefix));
        }
        for p in evicted {
            global_cache_remove(FileFormat::Hdf5, Some(&p));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::str::FromStr;

    use hdf5_metno::filters::{Blosc, BloscShuffle};
    use hdf5_metno::types::{
        CompoundField, CompoundType, FixedAscii, FloatSize, IntSize, VarLenUnicode,
    };
    use hdf5_metno::Datatype;
    use ndarray::{Array2, Array3};
    use qpeek_core::{decode_bytes_utf8_or_gbk, CellRef, Slice3DSpec};

    #[test]
    fn static_libhdf5_initializes_all_four_compression_filters() {
        let info = init_hdf5_runtime().expect("init static libhdf5");
        assert!(!info.version.is_empty());
        assert!(info.deflate, "zlib/deflate filter should be available");
        assert!(info.blosc, "blosc filter should be available");
        assert!(info.lzf, "lzf filter should be available");
        assert!(info.zstd, "zstd (32015) filter should be available");
    }

    #[test]
    fn unlocked_hdf5_open_releases_handle_immediately_for_external_writers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("测试行情_rb2505.h5");

        {
            let file = hdf5_metno::File::create(&path).expect("create h5");
            let grp = file.create_group("bars_1m").expect("create group");
            grp.new_dataset_builder()
                .with_data(&[3520.0_f64, 3521.5, 3519.0])
                .create("close")
                .expect("create dataset");
        }

        let engine = Hdf5Engine::new();
        let (_stamp, tree) = engine.inspect_file_tree(&path).expect("inspect h5 tree");
        assert_eq!(tree.len(), 1);
        assert_eq!(tree[0].name, "bars_1m");

        // Even WHILE an HDF5 file is actively opened by our custom Win32 VFD, external concurrent
        // write (`FILE_SHARE_WRITE`) and rename/unlink (`FILE_SHARE_DELETE`) must succeed without WinError 32!
        {
            let _active_read = open_hdf5_readonly_unlocked(&path).expect("open with win32 ro vfd");
            let _concurrent_writer = fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .expect("concurrent writer must not hit WinError 32 during active HDF5 read!");
            drop(_concurrent_writer);

            let moved = dir.path().join("moved_while_open.h5");
            fs::rename(&path, &moved)
                .expect("renaming open HDF5 file must succeed via FILE_SHARE_DELETE!");
            let replacement = dir.path().join("replacement.h5");
            fs::write(&replacement, b"atomic_replace_while_open").expect("write temp");
            fs::rename(&replacement, &path)
                .expect("placing new file at original path while old handle is open must succeed!");
        }
        fs::remove_file(dir.path().join("moved_while_open.h5"))
            .expect("cleanup moved file after handle drop");

        fs::write(&path, b"overwritten_by_external_writer")
            .expect("external overwrite must succeed with 0 handles held");
        fs::remove_file(&path).expect("external delete must succeed with 0 handles held");
    }

    #[test]
    fn reads_compressed_2d_matrices_zlib_blosc_lzf_zstd_with_attr_headers_and_chart_downsample() {
        init_hdf5_runtime().expect("init hdf5");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("compressed_bars.h5");

        let rows = 6_000usize;
        let cols = 5usize;
        let mut matrix = Array2::<f64>::zeros((rows, cols));
        for r in 0..rows {
            matrix[[r, 0]] = (20261204093000_i64 + (r as i64 % 50)) as f64;
            matrix[[r, 1]] = 3500.0 + r as f64 * 0.1;
            matrix[[r, 2]] = 3505.0 + r as f64 * 0.1;
            matrix[[r, 3]] = 3495.0 + r as f64 * 0.1;
            matrix[[r, 4]] = if r == 2_345 {
                8_888.5
            } else {
                3502.0 + r as f64 * 0.1
            };
        }

        let headers = vec![
            VarLenUnicode::from_str("trade_time").unwrap(),
            VarLenUnicode::from_str("open").unwrap(),
            VarLenUnicode::from_str("high").unwrap(),
            VarLenUnicode::from_str("low").unwrap(),
            VarLenUnicode::from_str("close").unwrap(),
        ];

        {
            let file = hdf5_metno::File::create(&path).expect("create h5");

            let ds_zlib = file
                .new_dataset_builder()
                .chunk([256, 5])
                .deflate(3)
                .with_data(&matrix)
                .create("zlib_bars")
                .expect("create zlib ds");
            ds_zlib
                .new_attr_builder()
                .with_data(&headers)
                .create("columns")
                .expect("create columns attr");

            file.new_dataset_builder()
                .chunk([256, 5])
                .blosc(Blosc::LZ4, 5, BloscShuffle::Byte)
                .with_data(&matrix)
                .create("blosc_bars")
                .expect("create blosc ds");

            file.new_dataset_builder()
                .chunk([256, 5])
                .lzf()
                .with_data(&matrix)
                .create("lzf_bars")
                .expect("create lzf ds");

            let dcpl = hdf5_metno::plist::dataset_create::DatasetCreate::build()
                .chunk([256, 5])
                .finish()
                .expect("dcpl");
            let rc = sync(|| unsafe { qpeek_h5p_set_zstd(dcpl.id(), 3) });
            assert_eq!(rc, 0, "register zstd on dcpl");
            let ds_zstd = file
                .new_dataset::<f64>()
                .set_dcpl(&dcpl)
                .shape([rows, cols])
                .create("zstd_bars")
                .expect("create zstd ds");
            ds_zstd.write(&matrix).expect("write zstd data");
        }

        let engine = Hdf5Engine::new();
        for name in ["/zlib_bars", "/blosc_bars", "/lzf_bars", "/zstd_bars"] {
            let addr = DatasetAddress::new(&path, FileFormat::Hdf5, name);
            let meta = engine.inspect_dataset_meta(&addr).expect("inspect meta");
            assert_eq!(meta.row_count, rows);
            assert_eq!(meta.col_count, cols);
            if name == "/zlib_bars" {
                assert_eq!(meta.columns[0].name, "trade_time");
                assert_eq!(meta.columns[4].name, "close");
                assert_eq!(
                    meta.columns[0].inferred_timestamp,
                    Some(TimestampEncoding::CalendarSecond14)
                );
                assert!(meta.columns[0].frozen_by_default);
            } else {
                assert_eq!(meta.columns[0].name, "col_0");
            }

            let slice = engine
                .read_table_slice(&SliceRequest {
                    address: addr.clone(),
                    row_offset: 2_340,
                    row_limit: 10,
                    col_indices: None,
                })
                .expect("read compressed slice");
            assert_eq!(slice.row_count, 10);
            assert_eq!(slice.columns[4].cell_at(5), CellRef::Float64(8_888.5));
        }

        let chart = engine
            .read_chart_series(&ChartSeriesRequest {
                address: DatasetAddress::new(&path, FileFormat::Hdf5, "/zstd_bars"),
                row_start: 0,
                row_end: None,
                target_buckets: 300,
                kind: ChartSeriesKind::Line {
                    x_col: None,
                    y_cols: vec![4],
                },
            })
            .expect("read chart");
        match chart {
            ChartDataResult::Lines {
                downsampled,
                series,
                ..
            } => {
                assert!(downsampled);
                let peak = series[0]
                    .1
                    .iter()
                    .map(|p| p.y)
                    .fold(f64::NEG_INFINITY, f64::max);
                assert_eq!(peak, 8_888.5);
            }
            _ => panic!("expected lines"),
        }

        fs::remove_file(&path).expect("remove compressed h5 immediately");
    }

    #[test]
    fn reads_1d_compound_tick_array_with_gbk_bytes_and_timestamps() {
        init_hdf5_runtime().expect("init hdf5");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ctp_ticks.h5");

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RawTick {
            ts: i64,
            symbol: [u8; 16],
            price: f64,
            volume: u32,
            is_buy: u8,
            _pad: [u8; 3],
        }

        let compound = TypeDescriptor::Compound(CompoundType {
            fields: vec![
                CompoundField::new("timestamp", TypeDescriptor::Integer(IntSize::U8), 0, 0),
                CompoundField::new("symbol", TypeDescriptor::FixedAscii(16), 8, 1),
                CompoundField::new("last_price", TypeDescriptor::Float(FloatSize::U8), 24, 2),
                CompoundField::new("volume", TypeDescriptor::Unsigned(IntSize::U4), 32, 3),
                CompoundField::new("is_buy", TypeDescriptor::Boolean, 36, 4),
            ],
            size: std::mem::size_of::<RawTick>(),
        });

        let (gbk_name, _, _) = encoding_rs::GBK.encode("螺纹钢2505");
        let mut sym_buf = [0xCCu8; 16];
        sym_buf[..gbk_name.len()].copy_from_slice(&gbk_name);
        sym_buf[gbk_name.len()] = 0x00;

        let ticks = [
            RawTick {
                ts: 20261204145930500,
                symbol: sym_buf,
                price: 3521.5,
                volume: 42,
                is_buy: 1,
                _pad: [0; 3],
            },
            RawTick {
                ts: 20261204145931000,
                symbol: *b"IF2506\0\0\0\0\0\0\0\0\0\0",
                price: 4120.25,
                volume: 108,
                is_buy: 0,
                _pad: [0; 3],
            },
        ];

        {
            let file = hdf5_metno::File::create(&path).expect("create h5");
            let ds = file
                .new_dataset_builder()
                .empty_as(&compound)
                .shape([ticks.len()])
                .create("ticks")
                .expect("create compound ds");
            let mem_dt = Datatype::from_descriptor(&compound).expect("mem dt");
            let rc = sync(|| unsafe {
                hdf5_metno_sys::h5d::H5Dwrite(
                    ds.id(),
                    mem_dt.id(),
                    hdf5_metno_sys::h5s::H5S_ALL,
                    hdf5_metno_sys::h5s::H5S_ALL,
                    hdf5_metno_sys::h5p::H5P_DEFAULT,
                    ticks.as_ptr().cast(),
                )
            });
            assert!(rc >= 0, "write compound ticks");
        }

        let engine = Hdf5Engine::new();
        let addr = DatasetAddress::new(&path, FileFormat::Hdf5, "/ticks");
        let meta = engine.inspect_dataset_meta(&addr).expect("inspect compound");
        assert_eq!(meta.row_count, 2);
        assert_eq!(meta.col_count, 5);
        assert_eq!(meta.columns[0].name, "timestamp");
        assert_eq!(
            meta.columns[0].inferred_timestamp,
            Some(TimestampEncoding::CalendarMillis17)
        );
        assert!(meta.columns[0].frozen_by_default);
        assert_eq!(meta.columns[1].name, "symbol");
        assert!(meta.columns[1].frozen_by_default);

        let slice = engine
            .read_table_slice(&SliceRequest {
                address: addr,
                row_offset: 0,
                row_limit: 2,
                col_indices: None,
            })
            .expect("read compound slice");

        assert_eq!(slice.columns[0].cell_at(0), CellRef::Int64(20261204145930500));
        match slice.columns[1].cell_at(0) {
            CellRef::Bytes(b) => assert_eq!(decode_bytes_utf8_or_gbk(b), "螺纹钢2505"),
            other => panic!("expected bytes, got {other:?}"),
        }
        assert_eq!(slice.columns[2].cell_at(1), CellRef::Float64(4120.25));
        assert_eq!(slice.columns[3].cell_at(1), CellRef::UInt64(108));
        assert_eq!(slice.columns[4].cell_at(0), CellRef::Bool(true));
        assert_eq!(slice.columns[4].cell_at(1), CellRef::Bool(false));

        fs::remove_file(&path).expect("delete compound h5 immediately");
    }

    #[test]
    fn slices_3d_tensor_along_axis_0_1_and_2() {
        init_hdf5_runtime().expect("init hdf5");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tensor_3d.h5");

        let mut arr = Array3::<f64>::zeros((3, 4, 5));
        for a in 0..3 {
            for b in 0..4 {
                for c in 0..5 {
                    arr[[a, b, c]] = (a * 100 + b * 10 + c) as f64;
                }
            }
        }

        {
            let file = hdf5_metno::File::create(&path).expect("create h5");
            let ds = file
                .new_dataset_builder()
                .with_data(&arr)
                .create("cube")
                .expect("create 3d ds");
            let note = FixedAscii::<16>::from_ascii("alpha_cube_v1").unwrap();
            ds.new_attr_builder()
                .with_data(&[note])
                .create("note")
                .expect("create fixed ascii attr");
        }

        let engine = Hdf5Engine::new();

        let mut addr0 = DatasetAddress::new(&path, FileFormat::Hdf5, "/cube");
        addr0.slice_3d = Some(Slice3DSpec {
            fixed_axis: 0,
            fixed_index: 2,
            axis_len: 3,
        });
        let meta0 = engine.inspect_dataset_meta(&addr0).expect("meta axis0");
        assert_eq!(meta0.row_count, 4);
        assert_eq!(meta0.col_count, 5);
        assert_eq!(meta0.raw_shape, vec![3, 4, 5]);
        let s0 = engine
            .read_table_slice(&SliceRequest {
                address: addr0,
                row_offset: 0,
                row_limit: 4,
                col_indices: None,
            })
            .expect("slice axis0");
        assert_eq!(s0.columns[3].cell_at(1), CellRef::Float64(213.0));

        let mut addr1 = DatasetAddress::new(&path, FileFormat::Hdf5, "/cube");
        addr1.slice_3d = Some(Slice3DSpec {
            fixed_axis: 1,
            fixed_index: 3,
            axis_len: 4,
        });
        let s1 = engine
            .read_table_slice(&SliceRequest {
                address: addr1,
                row_offset: 0,
                row_limit: 3,
                col_indices: None,
            })
            .expect("slice axis1");
        assert_eq!(s1.row_count, 3);
        assert_eq!(s1.columns[4].cell_at(2), CellRef::Float64(234.0));

        let mut addr2 = DatasetAddress::new(&path, FileFormat::Hdf5, "/cube");
        addr2.slice_3d = Some(Slice3DSpec {
            fixed_axis: 2,
            fixed_index: 4,
            axis_len: 5,
        });
        let s2 = engine
            .read_table_slice(&SliceRequest {
                address: addr2,
                row_offset: 0,
                row_limit: 3,
                col_indices: None,
            })
            .expect("slice axis2");
        assert_eq!(s2.row_count, 3);
        assert_eq!(s2.columns[2].cell_at(1), CellRef::Float64(124.0));

        fs::remove_file(&path).expect("delete 3d h5 immediately");
    }

    #[test]
    fn optional_local_h5_infers_hhmmssmmm_time_format() {
        let Some(env_path) = std::env::var_os("QPEEK_TEST_HDF5_PATH") else {
            return;
        };
        let path = Path::new(&env_path);
        if !path.exists() {
            return;
        }
        let engine = Hdf5Engine::new();
        let (_stamp, tree) = engine.inspect_file_tree(path).expect("inspect local h5");

        fn first_dataset_addr(nodes: &[TreeNode]) -> Option<DatasetAddress> {
            for n in nodes {
                if let TreeNodeKind::Dataset { address, .. } = &n.kind {
                    return Some(address.clone());
                }
                if let Some(sub) = n.children.as_deref() {
                    if let Some(found) = first_dataset_addr(sub) {
                        return Some(found);
                    }
                }
            }
            None
        }

        let addr = first_dataset_addr(&tree).expect("at least one dataset in local h5");
        let meta = engine.inspect_dataset_meta(&addr).expect("meta local h5");
        let time_col = meta
            .columns
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("time"))
            .expect("time column in local h5");
        assert_eq!(
            time_col.inferred_timestamp,
            Some(qpeek_core::TimestampEncoding::TimeOfDayMillis9),
            "expected TimeOfDayMillis9 for time col, schema={time_col:?}"
        );

        let slice = engine
            .read_table_slice(&SliceRequest {
                address: addr,
                row_offset: 0,
                row_limit: 5,
                col_indices: Some(vec![time_col.index]),
            })
            .expect("read time col");
        let formatted = qpeek_core::format_cell(
            slice.columns[0].cell_at(0),
            time_col,
            qpeek_core::FormatOptions::default(),
        );
        assert_eq!(
            formatted.text.len(),
            12,
            "expected HH:MM:SS:xxx, got '{}'",
            formatted.text
        );
        assert_eq!(formatted.text.matches(':').count(), 3);
    }

    #[test]
    fn hot_window_cache_retains_eight_windows_without_thrashing() {
        init_hdf5_runtime().expect("init hdf5");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("many_windows.h5");

        let rows = 40_960usize; // 10 × 4,096-row windows
        let cols = 4usize;
        let mut matrix = Array2::<f64>::zeros((rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                matrix[[r, c]] = (r * 10 + c) as f64;
            }
        }
        {
            let file = hdf5_metno::File::create(&path).expect("create h5");
            file.new_dataset_builder()
                .chunk([512, cols])
                .deflate(3)
                .with_data(&matrix)
                .create("data")
                .expect("create chunked ds");
        }

        let engine = Hdf5Engine::new();
        let addr = DatasetAddress::new(&path, FileFormat::Hdf5, "/data");

        // Read 8 distinct 4,096-row windows (0..8) and verify all 8 stay resident in `hot_windows`
        for w in 0..MAX_HOT_WINDOWS_PER_FILE {
            let slice = engine
                .read_table_slice(&SliceRequest {
                    address: addr.clone(),
                    row_offset: w * HOT_WINDOW_ROWS + 512,
                    row_limit: 512,
                    col_indices: None,
                })
                .expect("read window slice");
            assert_eq!(slice.row_count, 512);
            let expected = ((w * HOT_WINDOW_ROWS + 512) * 10 + 2) as f64;
            assert_eq!(slice.columns[2].cell_at(0), CellRef::Float64(expected));
        }

        {
            let entry = engine.load_or_refresh(&path, false).expect("cached entry");
            let guard = entry.hot_windows.lock().expect("lock hot_windows");
            assert_eq!(guard.len(), MAX_HOT_WINDOWS_PER_FILE);
        }

        // Reading a 9th window evicts only the oldest (window 0) and keeps len capped at 8
        let s9 = engine
            .read_table_slice(&SliceRequest {
                address: addr,
                row_offset: 9 * HOT_WINDOW_ROWS,
                row_limit: 512,
                col_indices: None,
            })
            .expect("read 9th window");
        assert_eq!(
            s9.columns[0].cell_at(0),
            CellRef::Float64((9 * HOT_WINDOW_ROWS * 10) as f64)
        );
        {
            let entry = engine.load_or_refresh(&path, false).expect("cached entry");
            let guard = entry.hot_windows.lock().expect("lock hot_windows");
            assert_eq!(guard.len(), MAX_HOT_WINDOWS_PER_FILE);
            assert!(guard.iter().all(|w| w.window_start != 0));
            assert!(guard.iter().any(|w| w.window_start == 9 * HOT_WINDOW_ROWS));
        }
    }
}
