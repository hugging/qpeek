mod npy;
mod numpy;
mod pandas;
#[cfg(test)]
mod tests;
mod vm;

pub use npy::NumpyEngine;

use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use qpeek_core::{
    clean_file_stem, detect_supported_file_fast, evict_file_leases, global_cache_record,
    global_cache_remove, global_cache_touch, open_shared_readonly, read_decoded_stream_unlocked,
    ChartDataResult, ChartSeriesKind, ChartSeriesRequest, CompressionKind, DataSource,
    DatasetAddress, DatasetMeta, FileFormat, FileStamp, OhlcvBar, QpeekError, QpeekResult,
    Slice3DSpec, SliceRequest, StreamingLineDownsampler, StreamingOhlcvDownsampler, TableSlice,
    TreeNode, TreeNodeKind, DEFAULT_MAX_DECOMPRESSED_BYTES,
};

use crate::numpy::{invalidate_file_range_cache, invalidate_file_range_cache_prefix};
use crate::pandas::{PickleEntry, PickleTable};
use crate::vm::PickleVm;

const MAX_CACHED_PICKLE_FILES: usize = 8;
/// Soft heap RAM cap (256 MiB) across cached parsed Pickle documents (M1).
const MAX_CACHED_PICKLE_BYTES: usize = 256 * 1024 * 1024;

struct ParsedPickleDoc {
    stamp: FileStamp,
    compression_label: &'static str,
    uncompressed_bytes: usize,
    approx_ram_bytes: usize,
    root: PickleEntry,
}

#[derive(Default)]
struct DocLruCache {
    entries: HashMap<PathBuf, Arc<ParsedPickleDoc>>,
    order: VecDeque<PathBuf>,
}

impl DocLruCache {
    fn get_valid(&mut self, path: &Path, stamp: FileStamp) -> Option<Arc<ParsedPickleDoc>> {
        let doc = self.entries.get(path)?.clone();
        if doc.stamp != stamp {
            self.entries.remove(path);
            self.order.retain(|p| p != path);
            global_cache_remove(FileFormat::Pickle, Some(path));
            return None;
        }
        self.order.retain(|p| p != path);
        self.order.push_back(path.to_path_buf());
        global_cache_touch(FileFormat::Pickle, path);
        Some(doc)
    }

    fn insert(&mut self, path: PathBuf, doc: Arc<ParsedPickleDoc>) {
        if self.entries.remove(&path).is_some() {
            self.order.retain(|p| p != &path);
        }
        let incoming_bytes = doc.approx_ram_bytes;
        let mut total_bytes: usize = self.entries.values().map(|d| d.approx_ram_bytes).sum();
        while !self.order.is_empty()
            && (self.entries.len() >= MAX_CACHED_PICKLE_FILES
                || total_bytes.saturating_add(incoming_bytes) > MAX_CACHED_PICKLE_BYTES)
        {
            if let Some(evict) = self.order.pop_front() {
                if let Some(old) = self.entries.remove(&evict) {
                    total_bytes = total_bytes.saturating_sub(old.approx_ram_bytes);
                    global_cache_remove(FileFormat::Pickle, Some(&evict));
                }
            }
        }
        global_cache_record(FileFormat::Pickle, &path, incoming_bytes);
        self.order.push_back(path.clone());
        self.entries.insert(path, doc);
    }

    fn invalidate(&mut self, path: Option<&Path>) {
        match path {
            Some(p) => {
                self.entries.remove(p);
                self.order.retain(|item| item != p);
                global_cache_remove(FileFormat::Pickle, Some(p));
            }
            None => {
                self.entries.clear();
                self.order.clear();
                global_cache_remove(FileFormat::Pickle, None);
            }
        }
    }

    fn invalidate_prefix(&mut self, dir_prefix: &Path) {
        let victims: Vec<PathBuf> = self
            .entries
            .keys()
            .filter(|k| k.starts_with(dir_prefix))
            .cloned()
            .collect();
        for v in victims {
            self.entries.remove(&v);
            self.order.retain(|item| item != &v);
            global_cache_remove(FileFormat::Pickle, Some(&v));
        }
    }
}

/// Pure-Rust Pickle Protocol 0~5 VM + NumPy 1.x/2.x + Pandas 1.x~3.0 reconstructor.
///
/// **Zero-Hold Handle Iron Law**:
/// Streams `.pkl` / `.pkl.gz` / `.pkl.zst` with `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`,
/// immediately drops the OS `File` handle, and serves metadata/slices from an in-memory LRU cache
/// keyed by `(PathBuf, FileStamp)`.
pub struct PickleEngine {
    cache: Mutex<DocLruCache>,
}

impl Default for PickleEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for PickleEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PickleEngine").finish()
    }
}

impl PickleEngine {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(DocLruCache::default()),
        }
    }

    /// Parses raw (uncompressed) pickle bytes into a `PickleEntry` tree (exposed for direct VM testing).
    pub fn parse_raw_bytes(root_name: impl Into<String>, raw_bytes: &[u8]) -> QpeekResult<PickleEntry> {
        let mut vm = PickleVm::new(raw_bytes);
        let root_val = vm.execute()?;
        Ok(PickleEntry::build_from_root(root_name.into(), &root_val))
    }

    fn load_or_parse_doc(&self, path: &Path) -> QpeekResult<Arc<ParsedPickleDoc>> {
        let current_stamp = FileStamp::capture(path)?;
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(cached) = guard.get_valid(path, current_stamp) {
                return Ok(cached);
            }
        }
        evict_file_leases(Some(path));
        invalidate_file_range_cache(Some(path));

        let root_name = clean_file_stem(path).to_string();

        let detected_comp = detect_effective_compression(path)?;
        let (stamp, compression_label, uncompressed_bytes, root) =
            if detected_comp == CompressionKind::None {
                // Fast zero-OOM streaming path for uncompressed `.pkl` / `.pk` files:
                // reads opcodes via a 256 KB `BufReader`, skips large NumPy `BINBYTES`/`BINBYTES8`
                // blocks via `seek_relative` into `FileByteRange`, and immediately drops the OS `File` handle!
                let (stamp, mut vm) = PickleVm::from_file(path)?;
                let root_val = vm.execute()?;
                drop(vm);
                let root = PickleEntry::build_from_root(root_name, &root_val);
                drop(root_val);
                (
                    stamp,
                    "Uncompressed (Lazy Disk-Backed)",
                    stamp.size_bytes as usize,
                    root,
                )
            } else {
                let (stamp, compression_label, raw_pickle_bytes) =
                    read_and_decompress_unlocked(path, detected_comp)?;
                let uncompressed_bytes = raw_pickle_bytes.len();
                let root = Self::parse_raw_bytes(root_name, &raw_pickle_bytes)?;
                drop(raw_pickle_bytes);
                (stamp, compression_label, uncompressed_bytes, root)
            };

        let approx_ram_bytes = root.approx_ram_bytes();
        let doc = Arc::new(ParsedPickleDoc {
            stamp,
            compression_label,
            uncompressed_bytes,
            approx_ram_bytes,
            root,
        });

        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(path.to_path_buf(), doc.clone());
        }

        Ok(doc)
    }
}

/// Peeks extension + first 4 magic bytes via `open_shared_readonly` (immediately releasing the handle)
/// to distinguish raw uncompressed `.pkl` files from `.gz` / `.zst` compressed streams.
fn detect_effective_compression(path: &Path) -> QpeekResult<CompressionKind> {
    let ext_comp = detect_supported_file_fast(path)
        .map(|d| d.compression)
        .unwrap_or(CompressionKind::None);
    if ext_comp != CompressionKind::None {
        return Ok(ext_comp);
    }

    let mut file = open_shared_readonly(path)?;
    let mut header = [0u8; 4];
    let n_head = file.read(&mut header).map_err(|e| QpeekError::io(path, e))?;
    drop(file);

    let head_slice = &header[..n_head];
    if head_slice.starts_with(&[0x1F, 0x8B]) {
        Ok(CompressionKind::Gzip)
    } else if head_slice == [0x28, 0xB5, 0x2F, 0xFD] {
        Ok(CompressionKind::Zstd)
    } else {
        Ok(CompressionKind::None)
    }
}

/// Opens a compressed `.pkl.gz` / `.pkl.zst` file with full share mode, streams decompression into memory,
/// and immediately drops the OS `File` handle before returning!
fn read_and_decompress_unlocked(
    path: &Path,
    detected_comp: CompressionKind,
) -> QpeekResult<(FileStamp, &'static str, Vec<u8>)> {
    match detected_comp {
        CompressionKind::None => {
            let (stamp, out) = qpeek_core::read_bytes_unlocked(path)?;
            Ok((stamp, "Uncompressed", out))
        }
        CompressionKind::Gzip => {
            let (stamp, out) =
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                    Ok(flate2::bufread::MultiGzDecoder::new(reader))
                })?;
            Ok((stamp, "Gzip (.gz)", out))
        }
        CompressionKind::Zstd => {
            let (stamp, out) =
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                    zstd::stream::read::Decoder::with_buffer(reader)
                        .map_err(|e| QpeekError::engine("Pickle", format!("Zstd init failed: {e}")))
                })?;
            Ok((stamp, "Zstandard (.zst)", out))
        }
    }
}

fn encode_path_segment(seg: &str) -> String {
    seg.replace('~', "~0").replace('/', "~1")
}

fn decode_path_segment(seg: &str) -> String {
    seg.replace("~1", "/").replace("~0", "~")
}

fn find_entry_by_internal_path<'a>(root: &'a PickleEntry, internal_path: &str) -> Option<&'a PickleEntry> {
    let trimmed = internal_path.trim();
    if trimmed.is_empty() || trimmed == "/" {
        return Some(root);
    }

    let mut cur = root;
    for raw_seg in trimmed.trim_start_matches('/').split('/') {
        if raw_seg.is_empty() {
            continue;
        }
        let seg = decode_path_segment(raw_seg);
        let children = match cur {
            PickleEntry::Container { children, .. } | PickleEntry::Table { children, .. } => {
                children
            }
            PickleEntry::Tensor3D { .. } => return None,
        };
        cur = &children.iter().find(|(k, _)| k == &seg)?.1;
    }
    Some(cur)
}

fn entry_to_tree_node(file_path: &Path, entry: &PickleEntry, internal_path: String) -> TreeNode {
    match entry {
        PickleEntry::Table {
            name,
            table,
            children,
        } => {
            let child_nodes: Vec<TreeNode> = children
                .iter()
                .map(|(k, c)| {
                    let sub_path = join_internal_path(&internal_path, k);
                    entry_to_tree_node(file_path, c, sub_path)
                })
                .collect();
            let has_children = !child_nodes.is_empty();
            let badge = format!(
                "[{}]",
                table
                    .raw_shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join("×")
            );
            TreeNode {
                id: format!("pkl:{}:{internal_path}", file_path.display()),
                name: name.clone(),
                kind: TreeNodeKind::Dataset {
                    address: DatasetAddress::new(file_path, FileFormat::Pickle, internal_path),
                    shape: table.raw_shape.clone(),
                    dtype_summary: table.kind_summary.clone(),
                },
                expandable: has_children,
                badge: Some(badge),
                children: has_children.then_some(child_nodes),
            }
        }
        PickleEntry::Tensor3D { name, array } => {
            let shape = array.shape.clone();
            let mut addr = DatasetAddress::new(file_path, FileFormat::Pickle, internal_path.clone());
            addr.slice_3d = Some(Slice3DSpec {
                fixed_axis: 0,
                fixed_index: 0,
                axis_len: shape[0],
            });
            TreeNode {
                id: format!("pkl:{}:{internal_path}", file_path.display()),
                name: name.clone(),
                kind: TreeNodeKind::Dataset {
                    address: addr,
                    shape: shape.clone(),
                    dtype_summary: format!("ndarray ({})", array.dtype.raw_descr),
                },
                expandable: false,
                badge: Some(format!("3D[{}×{}×{}]", shape[0], shape[1], shape[2])),
                children: None,
            }
        }
        PickleEntry::Container {
            name,
            kind_label,
            children,
            summary_table,
        } => {
            let child_nodes: Vec<TreeNode> = children
                .iter()
                .map(|(k, c)| {
                    let sub_path = join_internal_path(&internal_path, k);
                    entry_to_tree_node(file_path, c, sub_path)
                })
                .collect();
            let count = child_nodes.len();
            // Expose container itself as Dataset if it has a key-value summary table so clicking it displays its fields!
            let kind = if let Some(tbl) = summary_table {
                TreeNodeKind::Dataset {
                    address: DatasetAddress::new(file_path, FileFormat::Pickle, internal_path.clone()),
                    shape: tbl.raw_shape.clone(),
                    dtype_summary: kind_label.clone(),
                }
            } else {
                TreeNodeKind::Group {
                    address: DatasetAddress::new(file_path, FileFormat::Pickle, internal_path.clone()),
                    child_count: Some(count),
                }
            };
            TreeNode {
                id: format!("pkl:{}:{internal_path}", file_path.display()),
                name: name.clone(),
                kind,
                expandable: count > 0,
                badge: Some(kind_label.clone()),
                children: Some(child_nodes),
            }
        }
    }
}

fn join_internal_path(parent: &str, seg: &str) -> String {
    let encoded = encode_path_segment(seg);
    if parent.is_empty() || parent == "/" {
        format!("/{encoded}")
    } else {
        format!("{parent}/{encoded}")
    }
}

fn resolve_table_from_doc(
    doc: &ParsedPickleDoc,
    address: &DatasetAddress,
) -> QpeekResult<Arc<PickleTable>> {
    let entry = find_entry_by_internal_path(&doc.root, &address.internal_path).ok_or_else(|| {
        QpeekError::NodeNotFound(format!(
            "Pickle path '{}' not found in '{}'",
            address.internal_path,
            address.file_path.display()
        ))
    })?;

    entry.resolve_table(address.slice_3d).ok_or_else(|| {
        QpeekError::NodeNotFound(format!(
            "Pickle container '{}' has no tabular representation",
            address.internal_path
        ))
    })
}

impl DataSource for PickleEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Pickle
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let doc = self.load_or_parse_doc(path)?;
        // If root is a `Container` (e.g. top-level dict/list of DataFrames), surface its children directly
        // while keeping `/` accessible when clicking the file node!
        let nodes = match &doc.root {
            PickleEntry::Container { children, .. } if !children.is_empty() => children
                .iter()
                .map(|(k, c)| entry_to_tree_node(path, c, join_internal_path("/", k)))
                .collect(),
            root => vec![entry_to_tree_node(path, root, "/".to_string())],
        };
        Ok((doc.stamp, nodes))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let doc = self.load_or_parse_doc(&address.file_path)?;
        let table = resolve_table_from_doc(&doc, address)?;

        let storage_summary = Some(format!(
            "Pickle VM · {} · {} · Unpacked {:.1} KiB (Cached in RAM · 0 Handles Held)",
            doc.compression_label,
            table.kind_summary,
            doc.uncompressed_bytes as f64 / 1024.0
        ));

        let mut resolved_addr = address.clone();
        if table.raw_shape.len() == 3 && resolved_addr.slice_3d.is_none() {
            resolved_addr.slice_3d = Some(Slice3DSpec {
                fixed_axis: 0,
                fixed_index: 0,
                axis_len: table.raw_shape[0],
            });
        }

        Ok(DatasetMeta {
            address: resolved_addr,
            file_stamp: doc.stamp,
            row_count: table.row_count,
            col_count: table.schemas.len(),
            raw_shape: table.raw_shape.clone(),
            columns: table.schemas_with_lazy_ts(),
            attributes: table.attributes.to_vec(),
            storage_summary,
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let doc = self.load_or_parse_doc(&req.address.file_path)?;
        let table = resolve_table_from_doc(&doc, &req.address)?;

        let total_cols = table.columns.len();
        let col_indices: Vec<usize> = match &req.col_indices {
            Some(cols) => cols.clone(),
            None => (0..total_cols).collect(),
        };

        for &c in &col_indices {
            if c >= total_cols {
                return Err(QpeekError::InvalidSlice(format!(
                    "column index {c} out of bounds (total {total_cols})"
                )));
            }
        }

        let columns: Vec<_> = col_indices
            .iter()
            .map(|&c| table.columns[c].slice(req.row_offset, req.row_limit))
            .collect();
        let row_count = columns.first().map_or(0, |c| c.len());

        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp: doc.stamp,
            row_offset: req.row_offset,
            row_count,
            total_rows: table.row_count,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let doc = self.load_or_parse_doc(&req.address.file_path)?;
        let table = resolve_table_from_doc(&doc, &req.address)?;
        let total_rows = table.row_count;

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

        const PICKLE_CHART_CHUNK_ROWS: usize = 16_384;
        let end = req.row_end.unwrap_or(total_rows).min(total_rows);
        let row_limit = end.saturating_sub(req.row_start);

        match &req.kind {
            ChartSeriesKind::Line { x_col, y_cols } => {
                let valid_y: Vec<(usize, String)> = y_cols
                    .iter()
                    .filter_map(|&col_idx| {
                        table.columns.get(col_idx)?;
                        let name = table
                            .schemas
                            .get(col_idx)
                            .map(|s| s.name.clone())
                            .unwrap_or_else(|| format!("col_{col_idx}"));
                        Some((col_idx, name))
                    })
                    .collect();

                let mut downsamplers: Vec<(String, StreamingLineDownsampler)> = valid_y
                    .iter()
                    .map(|(_, name)| {
                        (
                            name.clone(),
                            StreamingLineDownsampler::new(
                                row_limit,
                                req.row_start,
                                req.target_buckets,
                            ),
                        )
                    })
                    .collect();

                let mut offset = req.row_start;
                while offset < end {
                    let take = (end - offset).min(PICKLE_CHART_CHUNK_ROWS);
                    let base = offset - req.row_start;
                    let x_vals = x_col
                        .and_then(|c| table.columns.get(c))
                        .map(|col| col.slice(offset, take).to_f64_vec());
                    for (s_idx, &(col_idx, _)) in valid_y.iter().enumerate() {
                        let ys = table.columns[col_idx].slice(offset, take).to_f64_vec();
                        let ds = &mut downsamplers[s_idx].1;
                        for (i, &y) in ys.iter().enumerate() {
                            let xv = x_vals.as_ref().and_then(|v| v.get(i).copied());
                            ds.push(base + i, xv, y);
                        }
                    }
                    offset += take;
                }

                let mut any_downsampled = false;
                let series = downsamplers
                    .into_iter()
                    .map(|(name, ds)| {
                        let (is_ds, pts) = ds.finish();
                        any_downsampled |= is_ds;
                        (name, pts)
                    })
                    .collect();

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
                let mut agg = StreamingOhlcvDownsampler::new(row_limit, req.target_buckets);
                let mut offset = req.row_start;
                while offset < end {
                    let take = (end - offset).min(PICKLE_CHART_CHUNK_ROWS);
                    let base = offset - req.row_start;
                    let opens = table.columns[*open_col].slice(offset, take).to_f64_vec();
                    let highs = table.columns[*high_col].slice(offset, take).to_f64_vec();
                    let lows = table.columns[*low_col].slice(offset, take).to_f64_vec();
                    let closes = table.columns[*close_col].slice(offset, take).to_f64_vec();
                    let times = time_col.map(|c| table.columns[c].slice(offset, take).to_opt_i64_vec());
                    let vols = volume_col.map(|c| table.columns[c].slice(offset, take).to_f64_vec());

                    for i in 0..opens.len() {
                        let abs_row = offset + i;
                        agg.push(
                            base + i,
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
                    offset += take;
                }

                let (downsampled, bars) = agg.finish();
                Ok(ChartDataResult::Candles {
                    address: req.address.clone(),
                    total_rows_scanned: row_limit,
                    downsampled,
                    bars,
                })
            }
        }
    }

    fn invalidate_cache(&self, path: Option<&Path>) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.invalidate(path);
        }
        invalidate_file_range_cache(path);
    }

    fn invalidate_cache_prefix(&self, dir_prefix: &Path) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.invalidate_prefix(dir_prefix);
        }
        invalidate_file_range_cache_prefix(dir_prefix);
    }
}
