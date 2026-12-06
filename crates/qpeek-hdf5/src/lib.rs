mod attrs;
mod reader;

use std::ffi::{c_int, c_uint};
use std::path::Path;
use std::sync::OnceLock;

use hdf5_metno::plist::file_access::{FileAccess, FileCloseDegree};
use hdf5_metno::sync::sync;
use hdf5_metno::types::TypeDescriptor;
use hdf5_metno::{Dataset, File, Group};
use hdf5_metno_sys::h5i::hid_t;
use qpeek_core::{
    downsample_minmax_line, downsample_ohlcv_bars, has_symbol_column_hint,
    infer_column_timestamp_encoding_f64, infer_column_timestamp_encoding_i64, ChartDataResult,
    ChartSeriesKind, ChartSeriesRequest, ColumnData, ColumnRole, ColumnSchema, DataSource,
    DatasetAddress, DatasetMeta, FileFormat, FileStamp, OhlcvBar, QpeekError, QpeekResult,
    SliceRequest, TableSlice, TimestampEncoding, TreeNode, TreeNodeKind,
};

use crate::attrs::{
    extract_column_names_from_attrs, format_storage_summary, format_type_descriptor_short,
    read_dataset_attributes,
};
use crate::reader::{map_hdf5_type, read_dataset_columns, TabularLayout};

pub const FILTER_ID_DEFLATE: i32 = 1;
pub const FILTER_ID_LZF: i32 = 32000;
pub const FILTER_ID_BLOSC: i32 = 32001;
pub const FILTER_ID_ZSTD: i32 = 32015;

extern "C" {
    fn qpeek_register_hdf5_zstd_filter() -> c_int;
    fn qpeek_h5p_disable_file_locking(fapl_id: hid_t) -> c_int;
    fn qpeek_hdf5_libversion(
        majnum: *mut c_uint,
        minnum: *mut c_uint,
        relnum: *mut c_uint,
    ) -> c_int;
    fn qpeek_hdf5_filter_avail(filter_id: c_int) -> c_int;
    #[cfg(test)]
    fn qpeek_h5p_set_zstd(dcpl_id: hid_t, level: c_uint) -> c_int;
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

/// Initializes `libhdf5` static filters (`zlib`, `blosc`, `lzf`, `zstd`) once per process
/// and returns verified codec availability.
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

    res.clone().map_err(|msg| QpeekError::engine("HDF5", msg))
}

/// Opens an HDF5 file strictly read-only with:
/// - `FileCloseDegree::Strong` (dropping `File` immediately closes all child handles and OS handle)
/// - `H5Pset_file_locking(fapl, 0, 1)` (disables OS file locks so external Python/C++ writers never block)
pub fn open_hdf5_readonly_unlocked(path: &Path) -> QpeekResult<File> {
    init_hdf5_runtime()?;

    let fapl = FileAccess::build()
        .fclose_degree(FileCloseDegree::Strong)
        .finish()
        .map_err(|e| QpeekError::engine("HDF5", format!("Failed to build FAPL: {e}")))?;

    let rc = sync(|| unsafe { qpeek_h5p_disable_file_locking(fapl.id()) });
    if rc < 0 {
        return Err(QpeekError::engine(
            "HDF5",
            "H5Pset_file_locking(fapl, 0, 1) failed",
        ));
    }

    let mut builder = File::with_options();
    builder
        .set_fapl(&fapl)
        .map_err(|e| QpeekError::engine("HDF5", format!("Failed to apply FAPL: {e}")))?;
    builder.open(path).map_err(|e| {
        QpeekError::engine("HDF5", format!("Failed to open '{}': {e}", path.display()))
    })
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

fn enumerate_group_nodes(file_path: &Path, group: &Group, parent_path: &str) -> Vec<TreeNode> {
    let Ok(member_names) = group.member_names() else {
        return Vec::new();
    };

    let mut nodes = Vec::with_capacity(member_names.len());
    for name in member_names {
        let full_path = if parent_path == "/" {
            format!("/{name}")
        } else {
            format!("{parent_path}/{name}")
        };

        if let Ok(sub_group) = group.group(&name) {
            let children = enumerate_group_nodes(file_path, &sub_group, &full_path);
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
        } else if let Ok(ds) = group.dataset(&name) {
            let shape = ds.shape();
            let desc_opt = ds.dtype().ok().and_then(|dt| dt.to_descriptor().ok());
            let dtype_summary = desc_opt
                .as_ref()
                .map(format_type_descriptor_short)
                .unwrap_or_else(|| "unknown".to_string());

            let shape_badge = match (&desc_opt, shape.len()) {
                (Some(TypeDescriptor::Compound(ct)), 1) => {
                    format!("Tick[{}×{}]", shape[0], ct.fields.len())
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
                addr.slice_3d = Some(qpeek_core::Slice3DSpec {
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
        ColumnData::Int64 { values, .. } => infer_column_timestamp_encoding_i64(col_name, values),
        ColumnData::UInt64 { values, .. } => {
            let i64s: Vec<i64> = values
                .iter()
                .filter_map(|&v| i64::try_from(v).ok())
                .collect();
            infer_column_timestamp_encoding_i64(col_name, &i64s)
        }
        ColumnData::Float64 { values, .. } => infer_column_timestamp_encoding_f64(col_name, values),
        _ => None,
    }
}

/// Lock-free HDF5 engine (static `libhdf5`, zero held handles when idle).
#[derive(Debug, Default)]
pub struct Hdf5Engine;

impl Hdf5Engine {
    pub fn new() -> Self {
        Self
    }
}

impl DataSource for Hdf5Engine {
    fn format(&self) -> FileFormat {
        FileFormat::Hdf5
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let stamp = FileStamp::capture(path)?;
        let file = open_hdf5_readonly_unlocked(path)?;
        let root_group = file
            .as_group()
            .map_err(|e| QpeekError::engine("HDF5", e.to_string()))?;
        let nodes = enumerate_group_nodes(path, &root_group, "/");
        drop(root_group);
        drop(file);
        Ok((stamp, nodes))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let path = &address.file_path;
        let file_stamp = FileStamp::capture(path)?;
        let file = open_hdf5_readonly_unlocked(path)?;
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
        let attributes = read_dataset_attributes(&ds);
        let storage_summary = Some(format_storage_summary(&ds));

        // Build column names and raw/logical types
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
                let header_names = extract_column_names_from_attrs(&ds, col_count);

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

        // Sample up to 32 rows on numeric columns (on the same open handle) to infer timestamps
        let candidate_indices: Vec<usize> = col_specs
            .iter()
            .enumerate()
            .filter_map(|(i, (_, _, lt))| {
                matches!(
                    lt,
                    qpeek_core::LogicalType::Int64
                        | qpeek_core::LogicalType::UInt64
                        | qpeek_core::LogicalType::Float64
                )
                .then_some(i)
            })
            .collect();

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

        // Explicitly drop `ds` and `file` so OS handle is released immediately!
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

        Ok(DatasetMeta {
            address: resolved_addr,
            file_stamp,
            row_count,
            col_count,
            raw_shape,
            columns,
            attributes,
            storage_summary,
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let path = &req.address.file_path;
        let file_stamp = FileStamp::capture(path)?;
        let file = open_hdf5_readonly_unlocked(path)?;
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

        let columns =
            read_dataset_columns(&ds, &desc, &layout, req.row_offset, req.row_limit, &col_indices)?;
        drop(ds);
        drop(file);

        let row_count = columns.first().map_or(0, ColumnData::len);
        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp,
            row_offset: req.row_offset,
            row_count,
            total_rows,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let meta = self.inspect_dataset_meta(&req.address)?;
        let total_rows = meta.row_count;
        if total_rows == 0 || req.row_start >= total_rows {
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

        let file = open_hdf5_readonly_unlocked(&req.address.file_path)?;
        let ds = open_dataset_by_path(&file, &req.address.internal_path)?;
        let raw_shape = ds.shape();
        let desc = ds
            .dtype()
            .and_then(|d| d.to_descriptor())
            .map_err(|e| QpeekError::engine("HDF5", e.to_string()))?;
        let layout = TabularLayout::resolve(&raw_shape, &desc, req.address.slice_3d);

        let result = match &req.kind {
            ChartSeriesKind::Line { x_col, y_cols } => {
                let mut requested = Vec::new();
                if let Some(x) = *x_col {
                    requested.push(x);
                }
                requested.extend_from_slice(y_cols);

                let cols =
                    read_dataset_columns(&ds, &desc, &layout, req.row_start, row_limit, &requested)?;
                let (x_vals, y_slice) = if x_col.is_some() {
                    (Some(cols[0].to_f64_vec()), &cols[1..])
                } else {
                    (None, &cols[..])
                };

                let mut any_downsampled = false;
                let mut series = Vec::with_capacity(y_cols.len());
                for (i, &col_idx) in y_cols.iter().enumerate() {
                    let ys = y_slice[i].to_f64_vec();
                    let (ds_flag, pts) = downsample_minmax_line(
                        x_vals.as_deref(),
                        &ys,
                        req.row_start,
                        req.target_buckets,
                    );
                    any_downsampled |= ds_flag;
                    let name = meta
                        .columns
                        .get(col_idx)
                        .map(|c| c.name.clone())
                        .unwrap_or_else(|| format!("col_{col_idx}"));
                    series.push((name, pts));
                }

                Ok(ChartDataResult::Lines {
                    address: req.address.clone(),
                    total_rows_scanned: row_limit,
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

                let cols =
                    read_dataset_columns(&ds, &desc, &layout, req.row_start, row_limit, &requested)?;
                let opens = cols[0].to_f64_vec();
                let highs = cols[1].to_f64_vec();
                let lows = cols[2].to_f64_vec();
                let closes = cols[3].to_f64_vec();
                let times = time_pos.map(|p| cols[p].to_opt_i64_vec());
                let vols = vol_pos.map(|p| cols[p].to_f64_vec());

                let n = opens.len();
                let mut raw_bars = Vec::with_capacity(n);
                for i in 0..n {
                    raw_bars.push(OhlcvBar {
                        source_row_start: req.row_start + i,
                        source_row_end: req.row_start + i,
                        timestamp_raw: times.as_ref().and_then(|t| t[i]),
                        open: opens[i],
                        high: highs[i],
                        low: lows[i],
                        close: closes[i],
                        volume: vols.as_ref().map(|v| v[i]),
                    });
                }

                let (downsampled, bars) = downsample_ohlcv_bars(&raw_bars, req.target_buckets);
                Ok(ChartDataResult::Candles {
                    address: req.address.clone(),
                    total_rows_scanned: n,
                    downsampled,
                    bars,
                })
            }
        };

        drop(ds);
        drop(file);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::str::FromStr;

    use hdf5_metno::filters::{Blosc, BloscShuffle};
    use hdf5_metno::types::{CompoundField, CompoundType, FixedAscii, FloatSize, IntSize, VarLenUnicode};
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
            matrix[[r, 4]] = if r == 2_345 { 8_888.5 } else { 3502.0 + r as f64 * 0.1 };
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

            // 1. zlib/deflate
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

            // 2. blosc (lz4)
            file.new_dataset_builder()
                .chunk([256, 5])
                .blosc(Blosc::LZ4, 5, BloscShuffle::Byte)
                .with_data(&matrix)
                .create("blosc_bars")
                .expect("create blosc ds");

            // 3. lzf
            file.new_dataset_builder()
                .chunk([256, 5])
                .lzf()
                .with_data(&matrix)
                .create("lzf_bars")
                .expect("create lzf ds");

            // 4. zstd (built-in filter 32015)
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

        // Verify chart series MinMax downsampling over 6,000 rows preserves exact spike 8888.5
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

        // Zero-Hold Handle check after reading all 4 compressed datasets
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
        let mut sym_buf = [0xCCu8; 16]; // Intentionally fill with uninitialized C-stack 0xCC
        sym_buf[..gbk_name.len()].copy_from_slice(&gbk_name);
        sym_buf[gbk_name.len()] = 0x00; // NUL terminator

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
            // Also verify FixedAscii attribute reading
            let note = FixedAscii::<16>::from_ascii("alpha_cube_v1").unwrap();
            ds.new_attr_builder()
                .with_data(&[note])
                .create("note")
                .expect("create fixed ascii attr");
        }

        let engine = Hdf5Engine::new();

        // Slice Axis 0 at index 2 -> shape [4, 5], cell(r=1, c=3) = arr[2, 1, 3] = 213.0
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

        // Slice Axis 1 at index 3 -> shape [3, 5], cell(r=2, c=4) = arr[2, 3, 4] = 234.0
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

        // Slice Axis 2 at index 4 -> shape [3, 4], cell(r=1, c=2) = arr[1, 2, 4] = 124.0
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
        // Must format as `HH:MM:SS:xxx` (3 colons, 12 chars)
        assert_eq!(
            formatted.text.len(),
            12,
            "expected HH:MM:SS:xxx, got '{}'",
            formatted.text
        );
        assert_eq!(formatted.text.matches(':').count(), 3);
    }
}
