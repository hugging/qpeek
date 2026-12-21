mod convert;
pub mod ipc;
mod pandas_meta;
mod stats;

pub use ipc::ArrowEngine;

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use arrow_array::RecordBatch;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::ProjectionMask;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData};
use parquet::file::reader::{ChunkReader, Length};
use qpeek_core::{
    clean_file_stem, detect_supported_file_fast, evict_file_leases, global_cache_record,
    global_cache_remove, global_cache_touch, has_symbol_column_hint, has_time_column_hint,
    infer_column_timestamp_encoding_f64, infer_column_timestamp_encoding_i64, open_leased_readonly,
    read_decoded_stream_unlocked, truncate_utf8_preview, ChartDataResult, ChartSeriesKind,
    ChartSeriesRequest, ColumnData, ColumnRole, ColumnSchema, CompressionKind, DataSource,
    DatasetAddress, DatasetMeta, FileFormat, FileStamp, KeyValueAttr, LogicalType, OhlcvBar,
    QpeekError, QpeekResult, SliceRequest, StreamingLineDownsampler, StreamingOhlcvDownsampler,
    TableSlice, TimestampEncoding, TreeNode, TreeNodeKind, DEFAULT_MAX_DECOMPRESSED_BYTES,
};

use crate::convert::{batches_to_columns, map_arrow_type, reorder_projected_columns};
use crate::pandas_meta::PandasMetadata;
use crate::stats::extract_footer_stats_and_summary;

const MAX_CACHED_PARQUET_ENTRIES: usize = 32;
const MAX_CACHED_PARQUET_BYTES: usize = 128 * 1024 * 1024;
/// Maximum candidate numeric columns sampled during initial `inspect_dataset_meta` (prevents 2,000-col SMB seek storms).
const MAX_EAGER_TS_SAMPLE_COLS: usize = 24;

static TEMP_PQ_SEQ: AtomicU64 = AtomicU64::new(1);

struct CachedParquetEntry {
    stamp: FileStamp,
    outer_compression: CompressionKind,
    reader_meta: ArrowReaderMetadata,
    total_rows: usize,
    approx_bytes: usize,
    inferred_ts_cache: Mutex<Option<HashMap<usize, TimestampEncoding>>>,
    /// Only `Some` for outer-compressed `.parquet.gz` / `.parquet.zst` (kernel temporary delete-on-close file;
    /// holds 0 handles on the user's source file, and is `None` for normal `.parquet` files).
    ephemeral_backing: Option<(Arc<File>, u64)>,
}

/// Stateless positioned `ChunkReader` over a shared `Arc<File>`.
///
/// Uses `FileExt::seek_read` (Windows `OVERLAPPED` / `pread` on Unix) so multiple worker threads
/// reading concurrently from the same SMB leased `Arc<File>` or `.parquet.gz`/`.zst` temp file
/// NEVER race on the shared OS kernel file-offset pointer!
#[derive(Clone)]
struct PositionedFileChunkReader {
    file: Arc<File>,
    len: u64,
}

impl PositionedFileChunkReader {
    fn new(file: Arc<File>, len: u64) -> Self {
        Self { file, len }
    }
}

struct PositionedFileRead {
    file: Arc<File>,
    pos: u64,
    len: u64,
}

impl Read for PositionedFileRead {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.len || buf.is_empty() {
            return Ok(0);
        }
        let max_avail = (self.len - self.pos).min(buf.len() as u64) as usize;
        let slice = &mut buf[..max_avail];
        loop {
            #[cfg(windows)]
            let res = {
                use std::os::windows::fs::FileExt;
                self.file.seek_read(slice, self.pos)
            };
            #[cfg(unix)]
            let res = {
                use std::os::unix::fs::FileExt;
                self.file.read_at(slice, self.pos)
            };
            match res {
                Ok(n) => {
                    self.pos += n as u64;
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }
}

impl Length for PositionedFileChunkReader {
    fn len(&self) -> u64 {
        self.len
    }
}

impl ChunkReader for PositionedFileChunkReader {
    type T = PositionedFileRead;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(PositionedFileRead {
            file: self.file.clone(),
            pos: start,
            len: self.len,
        })
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<bytes::Bytes> {
        let mut reader = self.get_read(start)?;
        let mut buf = vec![0u8; length];
        reader
            .read_exact(&mut buf)
            .map_err(|e| parquet::errors::ParquetError::External(Box::new(e)))?;
        Ok(bytes::Bytes::from(buf))
    }
}

#[derive(Default)]
struct ParquetLruState {
    entries: HashMap<PathBuf, Arc<CachedParquetEntry>>,
    order: VecDeque<PathBuf>,
}

/// Pure-Rust Apache Parquet engine (`parquet` + `arrow-array`).
///
/// - **Zero-Hold Handle**: Holds 0 OS file handles when idle (`ArrowReaderMetadata` + PageIndex are
///   cached purely in RAM, eliminating duplicate opens and repeated Thrift Footer reads on every scroll page).
/// - **SMB Accelerated**: Pairs cached `ArrowReaderMetadata` with `open_leased_readonly` (250ms sliding
///   SMB2 Read-Caching lease on network paths, 0ms immediate drop on local drives).
pub struct ParquetEngine {
    cache: Mutex<ParquetLruState>,
}

impl std::fmt::Debug for ParquetEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetEngine").finish()
    }
}

impl Default for ParquetEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ParquetEngine {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(ParquetLruState::default()),
        }
    }

    fn load_or_refresh(
        &self,
        path: &Path,
    ) -> QpeekResult<(Arc<CachedParquetEntry>, PositionedFileChunkReader)> {
        let outer_comp = detect_supported_file_fast(path)
            .map(|d| d.compression)
            .unwrap_or(CompressionKind::None);

        if outer_comp == CompressionKind::None {
            // Single `open_leased_readonly` captures both current `FileStamp` and reusable `Arc<File>`!
            let leased = open_leased_readonly(path)?;
            let current_stamp = leased.stamp();
            let file_len = leased.len();
            let arc_file = leased.arc_file().clone();
            drop(leased);
            let reader = PositionedFileChunkReader::new(arc_file, file_len);

            if let Ok(mut st) = self.cache.lock() {
                if let Some(existing) = st.entries.get(path).cloned() {
                    if existing.stamp == current_stamp {
                        st.order.retain(|k| k != path);
                        st.order.push_back(path.to_path_buf());
                        global_cache_touch(FileFormat::Parquet, path);
                        return Ok((existing, reader));
                    }
                }
            }

            let opts = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
            let reader_meta = ArrowReaderMetadata::load(&reader, opts)
                .map_err(|e| QpeekError::engine("Parquet", format!("Failed to read footer: {e}")))?;

            let total_rows = compute_verified_total_rows(reader_meta.metadata());
            let approx_bytes = estimate_parquet_meta_bytes(reader_meta.metadata(), 0);
            let entry = Arc::new(CachedParquetEntry {
                stamp: current_stamp,
                outer_compression: CompressionKind::None,
                reader_meta,
                total_rows,
                approx_bytes,
                inferred_ts_cache: Mutex::new(None),
                ephemeral_backing: None,
            });
            self.insert_cache(path.to_path_buf(), entry.clone());
            return Ok((entry, reader));
        }

        // Outer-compressed `.parquet.gz` / `.parquet.zst`
        let current_stamp = FileStamp::capture(path)?;
        let mut stale = false;
        if let Ok(mut st) = self.cache.lock() {
            if let Some(existing) = st.entries.get(path).cloned() {
                if existing.stamp == current_stamp {
                    if let Some((backing, backing_len)) = &existing.ephemeral_backing {
                        st.order.retain(|k| k != path);
                        st.order.push_back(path.to_path_buf());
                        global_cache_touch(FileFormat::Parquet, path);
                        let reader =
                            PositionedFileChunkReader::new(backing.clone(), *backing_len);
                        return Ok((existing.clone(), reader));
                    }
                } else {
                    stale = true;
                }
            }
        }
        if stale {
            evict_file_leases(Some(path));
        }

        let (stamp, decompressed) = match outer_comp {
            CompressionKind::Gzip => {
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |br| {
                    Ok(flate2::read::GzDecoder::new(br))
                })?
            }
            CompressionKind::Zstd => {
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |br| {
                    zstd::stream::read::Decoder::new(br)
                        .map_err(|e| QpeekError::engine("Parquet", format!("zstd init error: {e}")))
                })?
            }
            CompressionKind::None => unreachable!(),
        };
        let decomp_len = decompressed.len();
        let temp_file = create_ephemeral_delete_on_close_file(&decompressed)?;
        drop(decompressed);

        let arc_temp = Arc::new(temp_file);
        let reader = PositionedFileChunkReader::new(arc_temp.clone(), decomp_len as u64);
        let opts = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
        let reader_meta = ArrowReaderMetadata::load(&reader, opts)
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to read footer: {e}")))?;

        let total_rows = compute_verified_total_rows(reader_meta.metadata());
        let approx_bytes = estimate_parquet_meta_bytes(reader_meta.metadata(), decomp_len);
        let entry = Arc::new(CachedParquetEntry {
            stamp,
            outer_compression: outer_comp,
            reader_meta,
            total_rows,
            approx_bytes,
            inferred_ts_cache: Mutex::new(None),
            ephemeral_backing: Some((arc_temp, decomp_len as u64)),
        });
        self.insert_cache(path.to_path_buf(), entry.clone());
        Ok((entry, reader))
    }

    fn insert_cache(&self, path: PathBuf, entry: Arc<CachedParquetEntry>) {
        let incoming = entry.approx_bytes;
        if let Ok(mut st) = self.cache.lock() {
            if st.entries.remove(&path).is_some() {
                st.order.retain(|k| k != &path);
            }
            let mut total: usize = st.entries.values().map(|e| e.approx_bytes).sum();
            while !st.order.is_empty()
                && (st.entries.len() >= MAX_CACHED_PARQUET_ENTRIES
                    || total.saturating_add(incoming) > MAX_CACHED_PARQUET_BYTES)
            {
                if let Some(victim) = st.order.pop_front() {
                    if let Some(old) = st.entries.remove(&victim) {
                        total = total.saturating_sub(old.approx_bytes);
                        global_cache_remove(FileFormat::Parquet, Some(&victim));
                    }
                }
            }
            st.order.push_back(path.clone());
            st.entries.insert(path.clone(), entry);
        }
        global_cache_record(FileFormat::Parquet, &path, incoming);
    }
}

fn create_ephemeral_delete_on_close_file(bytes: &[u8]) -> QpeekResult<File> {
    let pid = std::process::id();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos()) as u64;
    let mut last_err = None;
    let mut chosen_path = PathBuf::new();

    for attempt in 0..8u64 {
        let seq = TEMP_PQ_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = std::env::temp_dir().join(format!(
            "qpeek_pq_{pid}_{:x}_{seq}_{attempt}.tmp",
            nonce.wrapping_add(attempt)
        ));

        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create_new(true);

        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x0000_0100;
            const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
            const FILE_SHARE_READ: u32 = 0x0000_0001;
            const FILE_SHARE_DELETE: u32 = 0x0000_0004;
            opts.attributes(FILE_ATTRIBUTE_TEMPORARY)
                .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE);
        }

        match opts.open(&tmp_path) {
            Ok(mut f) => {
                #[cfg(not(windows))]
                let _ = std::fs::remove_file(&tmp_path);

                f.write_all(bytes)
                    .map_err(|e| QpeekError::io(&tmp_path, e))?;
                return Ok(f);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                chosen_path = tmp_path;
                last_err = Some(e);
                continue;
            }
            Err(e) => return Err(QpeekError::io(&tmp_path, e)),
        }
    }

    Err(QpeekError::io(
        &chosen_path,
        last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::AlreadyExists, "temp collision")),
    ))
}

fn compute_verified_total_rows(meta: &ParquetMetaData) -> usize {
    let mut sum_rgs = 0usize;
    for i in 0..meta.num_row_groups() {
        let rg_rows = usize::try_from(meta.row_group(i).num_rows().max(0)).unwrap_or(usize::MAX);
        sum_rgs = sum_rgs.saturating_add(rg_rows);
    }
    if meta.num_row_groups() > 0 {
        sum_rgs
    } else {
        usize::try_from(meta.file_metadata().num_rows().max(0)).unwrap_or(usize::MAX)
    }
}

fn estimate_parquet_meta_bytes(meta: &ParquetMetaData, extra_bytes: usize) -> usize {
    let cols_per_rg = meta
        .row_groups()
        .first()
        .map_or(0, |rg| rg.num_columns());
    let meta_est = 2048usize.saturating_add(
        meta.num_row_groups()
            .saturating_mul(cols_per_rg)
            .saturating_mul(256),
    );
    meta_est.saturating_add(extra_bytes)
}

/// Computes the minimal subset of RowGroups overlapping `[row_offset, row_offset + row_limit)`
/// and the relative row offset inside the first selected RowGroup.
fn select_row_groups_for_range(
    metadata: &ParquetMetaData,
    row_offset: usize,
    row_limit: usize,
) -> (Vec<usize>, usize) {
    if row_limit == 0 {
        return (Vec::new(), 0);
    }
    let target_end = row_offset.saturating_add(row_limit);
    let mut selected = Vec::new();
    let mut cursor = 0usize;
    let mut first_rg_start = 0usize;

    for rg_idx in 0..metadata.num_row_groups() {
        let rg_rows = metadata.row_group(rg_idx).num_rows().max(0) as usize;
        if rg_rows == 0 {
            continue;
        }
        let rg_start = cursor;
        let rg_end = cursor.saturating_add(rg_rows);
        cursor = rg_end;

        if rg_end <= row_offset {
            continue;
        }
        if rg_start >= target_end {
            break;
        }
        if selected.is_empty() {
            first_rg_start = rg_start;
        }
        selected.push(rg_idx);
    }

    (selected, row_offset.saturating_sub(first_rg_start))
}

/// Reads a projected slice of rows using pre-cached `ArrowReaderMetadata` (0 footer re-reads).
fn read_projected_columns_cached(
    entry: &CachedParquetEntry,
    arc_file: PositionedFileChunkReader,
    row_offset: usize,
    row_limit: usize,
    col_indices: &[usize],
) -> QpeekResult<Vec<ColumnData>> {
    let pq_meta = entry.reader_meta.metadata();
    let total_rows = entry.total_rows;
    let num_schema_cols = entry.reader_meta.schema().fields().len();
    let num_pq_roots = pq_meta.file_metadata().schema_descr().root_schema().get_fields().len();

    for &idx in col_indices {
        if idx >= num_schema_cols {
            return Err(QpeekError::InvalidSlice(format!(
                "column index {idx} out of bounds (total {num_schema_cols})"
            )));
        }
    }

    if total_rows == 0 || row_offset >= total_rows || row_limit == 0 || col_indices.is_empty() {
        return Ok((0..col_indices.len())
            .map(|_| ColumnData::Nulls(0))
            .collect());
    }

    let clamped_limit = row_limit.min(total_rows.saturating_sub(row_offset));
    let (rg_indices, rel_offset) = select_row_groups_for_range(pq_meta, row_offset, clamped_limit);
    if rg_indices.is_empty() {
        return Ok((0..col_indices.len())
            .map(|_| ColumnData::Nulls(0))
            .collect());
    }

    let mut unique_sorted_cols: Vec<usize> = col_indices
        .iter()
        .copied()
        .filter(|&c| c < num_pq_roots)
        .collect();
    unique_sorted_cols.sort_unstable();
    unique_sorted_cols.dedup();
    if unique_sorted_cols.len() != {
        let mut raw = col_indices.to_vec();
        raw.sort_unstable();
        raw.dedup();
        raw.len()
    } {
        // Fallback without root projection if ARROW:schema has virtual fields beyond Parquet roots
        let builder =
            ParquetRecordBatchReaderBuilder::new_with_metadata(arc_file, entry.reader_meta.clone());
        let batch_size = clamped_limit.clamp(64, 4096);
        let reader = builder
            .with_row_groups(rg_indices)
            .with_offset(rel_offset)
            .with_limit(clamped_limit)
            .with_batch_size(batch_size)
            .build()
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to build reader: {e}")))?;
        let batches: Vec<RecordBatch> = reader
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to decode page: {e}")))?;
        let all_cols = batches_to_columns(&batches, num_schema_cols);
        let all_ids: Vec<usize> = (0..num_schema_cols).collect();
        return Ok(reorder_projected_columns(all_cols, &all_ids, col_indices));
    }

    let builder =
        ParquetRecordBatchReaderBuilder::new_with_metadata(arc_file, entry.reader_meta.clone());
    let mask = ProjectionMask::roots(builder.parquet_schema(), unique_sorted_cols.iter().copied());
    let batch_size = clamped_limit.clamp(64, 4096);

    let reader = builder
        .with_row_groups(rg_indices)
        .with_projection(mask)
        .with_offset(rel_offset)
        .with_limit(clamped_limit)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| QpeekError::engine("Parquet", format!("Failed to build reader: {e}")))?;

    let mut batches: Vec<RecordBatch> = Vec::new();
    for batch_res in reader {
        let batch = batch_res
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to decode page: {e}")))?;
        if batch.num_rows() > 0 {
            batches.push(batch);
        }
    }

    let sorted_cols = batches_to_columns(&batches, unique_sorted_cols.len());
    Ok(reorder_projected_columns(
        sorted_cols,
        &unique_sorted_cols,
        col_indices,
    ))
}

/// Streams projected Parquet columns batch-by-batch (<= 8,192 rows per batch) into `on_batch`
/// using pre-cached `ArrowReaderMetadata`.
fn stream_projected_batches_cached<F>(
    entry: &CachedParquetEntry,
    arc_file: PositionedFileChunkReader,
    row_offset: usize,
    row_limit: usize,
    col_indices: &[usize],
    mut on_batch: F,
) -> QpeekResult<usize>
where
    F: FnMut(usize, &[ColumnData]),
{
    let pq_meta = entry.reader_meta.metadata();
    let total_rows = entry.total_rows;
    let num_schema_cols = entry.reader_meta.schema().fields().len();
    let num_pq_roots = pq_meta.file_metadata().schema_descr().root_schema().get_fields().len();

    for &idx in col_indices {
        if idx >= num_schema_cols {
            return Err(QpeekError::InvalidSlice(format!(
                "column index {idx} out of bounds (total {num_schema_cols})"
            )));
        }
    }

    if total_rows == 0 || row_offset >= total_rows || row_limit == 0 || col_indices.is_empty() {
        return Ok(0);
    }

    let clamped_limit = row_limit.min(total_rows.saturating_sub(row_offset));
    let (rg_indices, rel_offset) = select_row_groups_for_range(pq_meta, row_offset, clamped_limit);
    if rg_indices.is_empty() {
        return Ok(0);
    }

    let mut unique_sorted_cols = col_indices.to_vec();
    unique_sorted_cols.sort_unstable();
    unique_sorted_cols.dedup();
    if unique_sorted_cols.iter().any(|&c| c >= num_pq_roots) {
        return Err(QpeekError::engine(
            "Parquet",
            "Projected column index exceeds physical Parquet root fields",
        ));
    }

    let builder =
        ParquetRecordBatchReaderBuilder::new_with_metadata(arc_file, entry.reader_meta.clone());
    let mask = ProjectionMask::roots(builder.parquet_schema(), unique_sorted_cols.iter().copied());
    let batch_size = clamped_limit.clamp(64, 8192);

    let reader = builder
        .with_row_groups(rg_indices)
        .with_projection(mask)
        .with_offset(rel_offset)
        .with_limit(clamped_limit)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| QpeekError::engine("Parquet", format!("Failed to build reader: {e}")))?;

    let mut scanned = 0usize;
    for batch_res in reader {
        let batch = batch_res
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to decode batch: {e}")))?;
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let sorted_cols = batches_to_columns(&[batch], unique_sorted_cols.len());
        let ordered = reorder_projected_columns(sorted_cols, &unique_sorted_cols, col_indices);
        on_batch(scanned, &ordered);
        scanned += n;
    }
    Ok(scanned)
}

impl DataSource for ParquetEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Parquet
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let (entry, arc_file) = self.load_or_refresh(path)?;
        drop(arc_file);

        let total_rows = entry.total_rows;
        let total_cols = entry.reader_meta.schema().fields().len();
        let table_name = clean_file_stem(path).to_string();

        let node = TreeNode {
            id: format!("pq:{}:/", path.display()),
            name: table_name,
            kind: TreeNodeKind::Dataset {
                address: DatasetAddress::new(path, FileFormat::Parquet, "/"),
                shape: vec![total_rows, total_cols],
                dtype_summary: "Parquet Table".to_string(),
            },
            expandable: false,
            badge: Some(format!("[{total_rows}×{total_cols}]")),
            children: None,
        };

        Ok((entry.stamp, vec![node]))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let path = &address.file_path;
        let (entry, arc_file) = self.load_or_refresh(path)?;

        let pq_meta = entry.reader_meta.metadata();
        let arrow_schema = entry.reader_meta.schema();
        let total_rows = entry.total_rows;
        let col_count = arrow_schema.fields().len();

        let mut attributes = Vec::new();
        let mut pandas_meta: Option<PandasMetadata> = None;

        if let Some(created_by) = pq_meta.file_metadata().created_by() {
            attributes.push(KeyValueAttr {
                key: "created_by".to_string(),
                dtype: "string".to_string(),
                value: created_by.to_string(),
            });
        }

        if let Some(kvs) = pq_meta.file_metadata().key_value_metadata() {
            for kv in kvs {
                let val_str = kv.value.clone().unwrap_or_default();
                if kv.key == "pandas" {
                    pandas_meta = PandasMetadata::parse(&val_str);
                    attributes.push(KeyValueAttr {
                        key: "pandas".to_string(),
                        dtype: "json".to_string(),
                        value: truncate_utf8_preview(&val_str, 240, true),
                    });
                } else {
                    attributes.push(KeyValueAttr {
                        key: kv.key.clone(),
                        dtype: "string".to_string(),
                        value: truncate_utf8_preview(&val_str, 240, true),
                    });
                }
            }
        }

        // Reuse cached 32-row timestamp inference if already computed for this file stamp!
        let cached_ts = entry.inferred_ts_cache.lock().ok().and_then(|g| g.clone());
        let inferred_by_col = match cached_ts {
            Some(map) => {
                drop(arc_file);
                map
            }
            None => {
                // Sample only time-hinted numeric columns + leading 16 numeric columns (capped at 24)
                // so opening a 2,000-column float64 factor Parquet over SMB never triggers 2,000 seeks!
                let mut hinted_cols = Vec::new();
                let mut leading_cols = Vec::new();
                let num_pq_roots = pq_meta
                    .file_metadata()
                    .schema_descr()
                    .root_schema()
                    .get_fields()
                    .len();

                for (idx, field) in arrow_schema.fields().iter().enumerate() {
                    if idx >= num_pq_roots {
                        continue;
                    }
                    let (logical, explicit_ts) = map_arrow_type(field.data_type());
                    if explicit_ts.is_none()
                        && matches!(
                            logical,
                            LogicalType::Int64 | LogicalType::UInt64 | LogicalType::Float64
                        )
                    {
                        if has_time_column_hint(field.name()) {
                            hinted_cols.push(idx);
                        } else if idx < 16 {
                            leading_cols.push(idx);
                        }
                    }
                }

                let mut candidate_cols = hinted_cols;
                for idx in leading_cols {
                    if candidate_cols.len() >= MAX_EAGER_TS_SAMPLE_COLS {
                        break;
                    }
                    candidate_cols.push(idx);
                }
                candidate_cols.sort_unstable();
                candidate_cols.dedup();

                let mut map: HashMap<usize, TimestampEncoding> = HashMap::new();
                let first_non_empty_rg = (0..pq_meta.num_row_groups())
                    .find(|&i| pq_meta.row_group(i).num_rows() > 0);

                if total_rows > 0 && !candidate_cols.is_empty() {
                    if let Some(rg0) = first_non_empty_rg {
                        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(
                            arc_file,
                            entry.reader_meta.clone(),
                        );
                        let mask = ProjectionMask::roots(
                            builder.parquet_schema(),
                            candidate_cols.iter().copied(),
                        );
                        if let Ok(reader) = builder
                            .with_row_groups(vec![rg0])
                            .with_projection(mask)
                            .with_limit(32)
                            .with_batch_size(32)
                            .build()
                        {
                            let sample_batches: Vec<RecordBatch> =
                                reader.filter_map(Result::ok).collect();
                            let sample_cols =
                                batches_to_columns(&sample_batches, candidate_cols.len());
                            for (pos, &col_idx) in candidate_cols.iter().enumerate() {
                                let field_name = arrow_schema.field(col_idx).name();
                                let col = &sample_cols[pos];
                                let inferred = match col {
                                    ColumnData::Int64 { .. } | ColumnData::UInt64 { .. } => {
                                        let vals = col.valid_i64_samples(32);
                                        infer_column_timestamp_encoding_i64(field_name, &vals)
                                    }
                                    ColumnData::Float64 { .. } => {
                                        let vals = col.valid_f64_samples(32);
                                        infer_column_timestamp_encoding_f64(field_name, &vals)
                                    }
                                    _ => None,
                                };
                                if let Some(enc) = inferred {
                                    map.insert(col_idx, enc);
                                }
                            }
                        }
                    } else {
                        drop(arc_file);
                    }
                } else {
                    drop(arc_file);
                }

                if let Ok(mut guard) = entry.inferred_ts_cache.lock() {
                    *guard = Some(map.clone());
                }
                map
            }
        };

        let mut ts_hints_by_name: HashMap<String, TimestampEncoding> = HashMap::new();
        for (idx, field) in arrow_schema.fields().iter().enumerate() {
            let (_, explicit_ts) = map_arrow_type(field.data_type());
            if let Some(enc) = explicit_ts.or_else(|| inferred_by_col.get(&idx).copied()) {
                ts_hints_by_name.insert(field.name().clone(), enc);
            }
        }

        let (mut stats_map, mut storage_summary) =
            extract_footer_stats_and_summary(pq_meta, arrow_schema.as_ref(), &ts_hints_by_name);
        match entry.outer_compression {
            CompressionKind::None => {}
            CompressionKind::Gzip => storage_summary.push_str(" · outer gzip"),
            CompressionKind::Zstd => storage_summary.push_str(" · outer zstd"),
        }

        let mut has_frozen_timestamp = false;
        let mut columns = Vec::with_capacity(col_count);

        for (idx, field) in arrow_schema.fields().iter().enumerate() {
            let field_name = field.name();
            let (logical_type, explicit_ts) = map_arrow_type(field.data_type());
            let inferred_timestamp = explicit_ts.or_else(|| inferred_by_col.get(&idx).copied());

            let role = pandas_meta
                .as_ref()
                .and_then(|pm| pm.index_levels.get(field_name).copied())
                .map_or(ColumnRole::Regular, |level| ColumnRole::Index { level });

            let display_name = pandas_meta
                .as_ref()
                .and_then(|pm| pm.display_names.get(field_name).cloned())
                .unwrap_or_else(|| field_name.clone());

            let raw_type = match pandas_meta
                .as_ref()
                .and_then(|pm| pm.column_types.get(field_name))
            {
                Some(pt) => format!("{} · {}", field.data_type(), pt),
                None => format!("{}", field.data_type()),
            };

            let is_index = matches!(role, ColumnRole::Index { .. });
            let is_first_ts = inferred_timestamp.is_some() && !has_frozen_timestamp;
            if inferred_timestamp.is_some() {
                has_frozen_timestamp = true;
            }
            let frozen_by_default =
                is_index || is_first_ts || has_symbol_column_hint(&display_name);

            columns.push(ColumnSchema {
                index: idx,
                name: display_name,
                raw_type,
                logical_type,
                role,
                nullable: field.is_nullable(),
                frozen_by_default,
                inferred_timestamp,
                stats: stats_map.remove(field_name),
            });
        }

        Ok(DatasetMeta {
            address: address.clone(),
            file_stamp: entry.stamp,
            row_count: total_rows,
            col_count,
            raw_shape: vec![total_rows, col_count],
            columns,
            attributes,
            storage_summary: Some(storage_summary),
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let path = &req.address.file_path;
        let (entry, arc_file) = self.load_or_refresh(path)?;
        let num_cols = entry.reader_meta.schema().fields().len();

        let col_indices: Vec<usize> = match &req.col_indices {
            Some(cols) => cols.clone(),
            None => (0..num_cols).collect(),
        };

        let columns = read_projected_columns_cached(
            &entry,
            arc_file,
            req.row_offset,
            req.row_limit,
            &col_indices,
        )?;
        let row_count = columns.first().map_or(0, ColumnData::len);

        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp: entry.stamp,
            row_offset: req.row_offset,
            row_count,
            total_rows: entry.total_rows,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let path = &req.address.file_path;
        let (entry, arc_file) = self.load_or_refresh(path)?;
        let total_rows = entry.total_rows;
        let arrow_schema = entry.reader_meta.schema();

        if total_rows == 0 || req.row_start >= total_rows {
            drop(arc_file);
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

        match &req.kind {
            ChartSeriesKind::Line { x_col, y_cols } => {
                let mut requested = Vec::new();
                if let Some(x) = *x_col {
                    requested.push(x);
                }
                requested.extend_from_slice(y_cols);

                let mut downsamplers: Vec<(String, StreamingLineDownsampler)> = y_cols
                    .iter()
                    .map(|&col_idx| {
                        let name = arrow_schema
                            .fields()
                            .get(col_idx)
                            .map(|f| f.name().clone())
                            .unwrap_or_else(|| format!("col_{col_idx}"));
                        (
                            name,
                            StreamingLineDownsampler::new(
                                row_limit,
                                req.row_start,
                                req.target_buckets,
                            ),
                        )
                    })
                    .collect();

                let has_x = x_col.is_some();
                let scanned = stream_projected_batches_cached(
                    &entry,
                    arc_file,
                    req.row_start,
                    row_limit,
                    &requested,
                    |base, cols| {
                        let x_vals = has_x.then(|| cols[0].to_f64_vec());
                        let y_slice = if has_x { &cols[1..] } else { &cols[..] };
                        for (s_idx, col) in y_slice.iter().enumerate() {
                            let ys = col.to_f64_vec();
                            let ds = &mut downsamplers[s_idx].1;
                            for (i, &y) in ys.iter().enumerate() {
                                let xv = x_vals.as_ref().and_then(|v| v.get(i).copied());
                                ds.push(base + i, xv, y);
                            }
                        }
                    },
                )?;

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
                let row_start = req.row_start;
                let scanned = stream_projected_batches_cached(
                    &entry,
                    arc_file,
                    row_start,
                    row_limit,
                    &requested,
                    |base, cols| {
                        let opens = cols[0].to_f64_vec();
                        let highs = cols[1].to_f64_vec();
                        let lows = cols[2].to_f64_vec();
                        let closes = cols[3].to_f64_vec();
                        let times = time_pos.map(|p| cols[p].to_opt_i64_vec());
                        let vols = vol_pos.map(|p| cols[p].to_f64_vec());

                        for i in 0..opens.len() {
                            let local_idx = base + i;
                            let abs_row = row_start + local_idx;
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
                    },
                )?;

                let (downsampled, bars) = agg.finish();
                Ok(ChartDataResult::Candles {
                    address: req.address.clone(),
                    total_rows_scanned: scanned,
                    downsampled,
                    bars,
                })
            }
        }
    }

    fn invalidate_cache(&self, path: Option<&Path>) {
        if let Ok(mut st) = self.cache.lock() {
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
        global_cache_remove(FileFormat::Parquet, path);
    }

    fn invalidate_cache_prefix(&self, dir_prefix: &Path) {
        let mut evicted = Vec::new();
        if let Ok(mut st) = self.cache.lock() {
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
            global_cache_remove(FileFormat::Parquet, Some(&p));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::Arc;

    use arrow_array::{Float64Array, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{Compression, GzipLevel, ZstdLevel};
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;
    use qpeek_core::CellRef;

    fn write_sample_parquet(path: &Path, compression: Compression, rows: usize) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("trade_time", DataType::Int64, false),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("close", DataType::Float64, true),
            Field::new("volume", DataType::Int64, false),
        ]));

        let pandas_json = r#"{
            "index_columns": ["trade_time", "symbol"],
            "columns": [
                {"name": "trade_time", "field_name": "trade_time", "pandas_type": "int64", "numpy_type": "int64"},
                {"name": "symbol", "field_name": "symbol", "pandas_type": "unicode", "numpy_type": "object"},
                {"name": "close", "field_name": "close", "pandas_type": "float64", "numpy_type": "float64"},
                {"name": "volume", "field_name": "volume", "pandas_type": "int64", "numpy_type": "int64"}
            ],
            "pandas_version": "2.2.3"
        }"#;

        let props = WriterProperties::builder()
            .set_compression(compression)
            .set_max_row_group_row_count(Some(1000))
            .set_key_value_metadata(Some(vec![KeyValue::new(
                "pandas".to_string(),
                Some(pandas_json.to_string()),
            )]))
            .build();

        let file = fs::File::create(path).expect("create parquet file");
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).expect("writer");

        let chunk = 1000usize;
        let mut start = 0usize;
        while start < rows {
            let end = (start + chunk).min(rows);
            let ts: Vec<i64> = (start..end)
                .map(|i| 20261204093000000 + (i as i64 % 50) * 500)
                .collect();
            let syms: Vec<&str> = (start..end)
                .map(|i| if i % 2 == 0 { "rb2505" } else { "IF2506" })
                .collect();
            let closes: Vec<Option<f64>> = (start..end)
                .map(|i| {
                    if i == 5 {
                        None
                    } else if i == 3_456 {
                        Some(9_999.5)
                    } else {
                        Some(3500.0 + (i as f64) * 0.25)
                    }
                })
                .collect();
            let vols: Vec<i64> = (start..end).map(|i| 100 + (i as i64) * 10).collect();

            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(ts)),
                    Arc::new(StringArray::from(syms)),
                    Arc::new(Float64Array::from(closes)),
                    Arc::new(Int64Array::from(vols)),
                ],
            )
            .expect("batch");
            writer.write(&batch).expect("write batch");
            start = end;
        }

        writer.close().expect("close writer");
    }

    #[test]
    fn reads_all_five_compressions_pandas_multiindex_footer_stats_and_zero_hold() {
        let dir = tempfile::tempdir().expect("tempdir");
        let engine = ParquetEngine::new();

        let codecs = [
            ("uncompressed.parquet", Compression::UNCOMPRESSED),
            ("snappy.parquet", Compression::SNAPPY),
            ("zstd.parquet", Compression::ZSTD(ZstdLevel::default())),
            ("gzip.parquet", Compression::GZIP(GzipLevel::default())),
            ("lz4.parquet", Compression::LZ4_RAW),
        ];

        for (file_name, codec) in codecs {
            let path = dir.path().join(file_name);
            write_sample_parquet(&path, codec, 2_500);

            let (_stamp, tree) = engine.inspect_file_tree(&path).expect("inspect tree");
            assert_eq!(tree.len(), 1);
            assert_eq!(tree[0].badge.as_deref(), Some("[2500×4]"));

            let addr = DatasetAddress::new(&path, FileFormat::Parquet, "/");
            let meta = engine.inspect_dataset_meta(&addr).expect("inspect meta");
            assert_eq!(meta.row_count, 2_500);
            assert_eq!(meta.col_count, 4);

            assert_eq!(meta.columns[0].role, ColumnRole::Index { level: 0 });
            assert_eq!(meta.columns[1].role, ColumnRole::Index { level: 1 });
            assert!(meta.columns[0].frozen_by_default);
            assert!(meta.columns[1].frozen_by_default);
            assert_eq!(
                meta.columns[0].inferred_timestamp,
                Some(TimestampEncoding::CalendarMillis17)
            );

            let close_stats = meta.columns[2].stats.as_ref().expect("close stats");
            assert_eq!(close_stats.null_count, Some(1));
            assert!(close_stats.min_display.is_some());
            assert!(close_stats.max_display.is_some());

            let slice = engine
                .read_table_slice(&SliceRequest {
                    address: addr.clone(),
                    row_offset: 1_995,
                    row_limit: 15,
                    col_indices: Some(vec![2, 0]),
                })
                .expect("read cross-rg slice");
            assert_eq!(slice.row_count, 15);
            assert_eq!(slice.col_indices, vec![2, 0]);
            assert_eq!(slice.columns[0].cell_at(0), CellRef::Float64(3500.0 + 1995.0 * 0.25));
            assert_eq!(slice.columns[0].cell_at(14), CellRef::Float64(3500.0 + 2009.0 * 0.25));

            fs::write(&path, b"external_python_overwrite").expect("overwrite without WinError 32");
            fs::remove_file(&path).expect("delete without WinError 32");
        }
    }

    #[test]
    fn chart_series_engages_minmax_downsampling_above_5000_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ticks_large.pq");
        write_sample_parquet(&path, Compression::SNAPPY, 12_000);

        let engine = ParquetEngine::new();
        let addr = DatasetAddress::new(&path, FileFormat::Parquet, "/");
        let chart = engine
            .read_chart_series(&ChartSeriesRequest {
                address: addr,
                row_start: 0,
                row_end: None,
                target_buckets: 400,
                kind: ChartSeriesKind::Line {
                    x_col: None,
                    y_cols: vec![2],
                },
            })
            .expect("read chart series");

        match chart {
            ChartDataResult::Lines {
                total_rows_scanned,
                downsampled,
                series,
                ..
            } => {
                assert_eq!(total_rows_scanned, 12_000);
                assert!(downsampled);
                let max_y = series[0]
                    .1
                    .iter()
                    .map(|p| p.y)
                    .fold(f64::NEG_INFINITY, f64::max);
                assert_eq!(max_y, 9_999.5, "MinMax must preserve the exact peak at row 3456");
            }
            _ => panic!("expected line chart"),
        }
    }

    #[test]
    fn concurrent_multithreaded_parquet_gz_reads_stay_uncorrupted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let raw_path = dir.path().join("source.parquet");
        write_sample_parquet(&raw_path, Compression::SNAPPY, 5_000);
        let raw_bytes = fs::read(&raw_path).unwrap();

        let gz_path = dir.path().join("source.parquet.gz");
        {
            let mut enc = flate2::write::GzEncoder::new(
                fs::File::create(&gz_path).unwrap(),
                flate2::Compression::fast(),
            );
            enc.write_all(&raw_bytes).unwrap();
            enc.finish().unwrap();
        }

        let engine = Arc::new(ParquetEngine::new());
        let addr = DatasetAddress::new(&gz_path, FileFormat::Parquet, "/");
        // Warm cache (creates shared ephemeral temp backing)
        let meta = engine.inspect_dataset_meta(&addr).unwrap();
        assert_eq!(meta.row_count, 5_000);

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let eng = engine.clone();
            let a = addr.clone();
            handles.push(std::thread::spawn(move || {
                for iter in 0..8usize {
                    let row_offset = ((tid * 1000) + (iter * 73)) % 4800;
                    let slice = eng
                        .read_table_slice(&SliceRequest {
                            address: a.clone(),
                            row_offset,
                            row_limit: 120,
                            col_indices: Some(vec![3, 1]),
                        })
                        .expect("concurrent parquet.gz slice read");
                    assert_eq!(slice.row_count, 120);
                    let expected_vol = 100 + (row_offset as i64) * 10;
                    assert_eq!(slice.columns[0].cell_at(0), CellRef::Int64(expected_vol));
                    let expected_sym = if row_offset % 2 == 0 {
                        "rb2505"
                    } else {
                        "IF2506"
                    };
                    assert_eq!(slice.columns[1].cell_at(0), CellRef::Str(expected_sym));
                }
            }));
        }
        for h in handles {
            h.join().expect("reader thread succeeded");
        }
    }
}
