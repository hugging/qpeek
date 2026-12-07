pub mod encoding;
pub mod index;
pub mod json;
pub mod parser;
#[cfg(test)]
mod tests;

pub use json::JsonEngine;

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use qpeek_core::{
    detect_supported_file, open_shared_readonly, ChartDataResult, ChartSeriesKind,
    ChartSeriesRequest, ColumnSchema, CompressionKind, CsvDelimiterChoice, CsvDialectInfo,
    CsvDialectOverride, CsvEncodingChoice, DataSource, DatasetAddress, DatasetMeta, FileFormat,
    FileStamp, KeyValueAttr, OhlcvBar, QpeekError, QpeekResult, SliceRequest,
    StreamingLineDownsampler, StreamingOhlcvDownsampler, TableSlice, TreeNode, TreeNodeKind,
};

use crate::encoding::{decode_bytes, is_utf16, resolve_encoding};
use crate::index::SparseLineIndex;
use crate::parser::{
    infer_column_schemas, parse_f64_cell, parse_i64_cell, parse_records_to_columns, sniff_dialect,
    split_record_fields,
};

const MAX_CACHED_CSV_ENTRIES: usize = 16;
/// Soft byte cap (256 MiB) across cached CSV/TXT decompressed buffers & sparse line indices.
const MAX_CACHED_CSV_BYTES: usize = 256 * 1024 * 1024;
const MAX_PREV_INDICES: usize = 16;
const SAMPLE_READ_BYTES: usize = 64 * 1024;
const SAMPLE_SCHEMA_ROWS: usize = 256;
const CHART_SCAN_CHUNK_ROWS: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CsvCacheKey {
    path: PathBuf,
    override_spec: CsvDialectOverride,
}

enum CsvBacking {
    /// Uncompressed file on disk: zero-hold handle, O(1) seek-read-drop per slice.
    File(PathBuf),
    /// Decompressed bytes in memory for `.csv.gz` / `.csv.zst` / `.txt.gz` / `.txt.zst`.
    Memory(Arc<Vec<u8>>),
}

struct CachedCsv {
    stamp: FileStamp,
    compression: CompressionKind,
    dialect: CsvDialectInfo,
    index: SparseLineIndex,
    schemas: Vec<ColumnSchema>,
    backing: CsvBacking,
}

impl CachedCsv {
    fn approx_ram_bytes(&self) -> usize {
        let backing_bytes = match &self.backing {
            CsvBacking::File(_) => 0,
            CsvBacking::Memory(bytes) => bytes.len(),
        };
        let index_bytes = self.index.checkpoints.len() * std::mem::size_of::<u64>();
        backing_bytes + index_bytes
    }

    fn data_row_count(&self) -> usize {
        if self.dialect.has_header {
            self.index.total_records.saturating_sub(1)
        } else {
            self.index.total_records
        }
    }

    fn read_data_records(&self, data_row_offset: usize, count: usize) -> QpeekResult<Vec<String>> {
        let rec_offset = if self.dialect.has_header {
            data_row_offset.saturating_add(1)
        } else {
            data_row_offset
        };
        match &self.backing {
            CsvBacking::File(path) => self.index.read_records_from_file(path, rec_offset, count),
            CsvBacking::Memory(bytes) => {
                Ok(self.index.read_records_from_bytes(bytes, rec_offset, count))
            }
        }
    }

    fn storage_summary(&self) -> String {
        let mut parts = vec![
            self.dialect.encoding.label().to_string(),
            format!("sep={}", self.dialect.delimiter.short_label()),
        ];
        if self.dialect.has_header {
            parts.push("header".to_string());
        } else {
            parts.push("no-header".to_string());
        }
        match self.compression {
            CompressionKind::None => {}
            CompressionKind::Gzip => parts.push("gzip".to_string()),
            CompressionKind::Zstd => parts.push("zstd".to_string()),
        }
        parts.join(" · ")
    }
}

/// Pure-Rust, Zero-Hold, SIMD-indexed CSV / TSV / TXT engine supporting multi-delimiter sniffing,
/// CJK + UTF-8 + UTF-16 encodings, `.gz`/`.zst` streams, and incremental tail hot reload.
pub struct CsvEngine {
    cache: Mutex<HashMap<CsvCacheKey, Arc<CachedCsv>>>,
    lru: Mutex<Vec<CsvCacheKey>>,
    /// Retains last known `SparseLineIndex` across explicit `F5` invalidations so growing files
    /// can still take the fast incremental tail-scan path while guaranteed to revalidate disk contents.
    prev_indices: Mutex<HashMap<CsvCacheKey, SparseLineIndex>>,
}

impl Default for CsvEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl CsvEngine {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
            lru: Mutex::new(Vec::new()),
            prev_indices: Mutex::new(HashMap::new()),
        }
    }

    fn load_or_refresh(
        &self,
        path: &Path,
        override_spec: CsvDialectOverride,
    ) -> QpeekResult<Arc<CachedCsv>> {
        let current_stamp = FileStamp::capture(path)?;
        let key = CsvCacheKey {
            path: path.to_path_buf(),
            override_spec,
        };

        let existing = {
            let guard = self.cache.lock().unwrap();
            guard.get(&key).cloned()
        };

        if let Some(cached) = &existing {
            if cached.stamp == current_stamp {
                return Ok(cached.clone());
            }
            // Fast path: uncompressed file grew -> incremental tail index extension!
            if matches!(cached.backing, CsvBacking::File(_))
                && current_stamp.size_bytes > cached.stamp.size_bytes
            {
                if let Ok(refreshed_index) = cached.index.refresh_from_file(path) {
                    let refreshed = Arc::new(CachedCsv {
                        stamp: current_stamp,
                        compression: cached.compression,
                        dialect: cached.dialect,
                        index: refreshed_index,
                        schemas: cached.schemas.clone(),
                        backing: CsvBacking::File(path.to_path_buf()),
                    });
                    self.put_cache(key, refreshed.clone());
                    return Ok(refreshed);
                }
            }
        }

        let prev_idx = {
            let mut guard = self.prev_indices.lock().unwrap();
            guard.remove(&key)
        };
        let built = Arc::new(build_cached_csv(path, current_stamp, override_spec, prev_idx)?);
        self.put_cache(key, built.clone());
        Ok(built)
    }

    fn put_cache(&self, key: CsvCacheKey, value: Arc<CachedCsv>) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        lru.retain(|k| k != &key);
        cache.remove(&key);

        let incoming_bytes = value.approx_ram_bytes();
        let mut total_bytes: usize = cache.values().map(|v| v.approx_ram_bytes()).sum();
        while !lru.is_empty()
            && (lru.len() >= MAX_CACHED_CSV_ENTRIES
                || total_bytes.saturating_add(incoming_bytes) > MAX_CACHED_CSV_BYTES)
        {
            let evict = lru.remove(0);
            if let Some(old) = cache.remove(&evict) {
                total_bytes = total_bytes.saturating_sub(old.approx_ram_bytes());
            }
        }
        lru.push(key.clone());
        cache.insert(key, value);
    }
}

fn build_cached_csv(
    path: &Path,
    stamp: FileStamp,
    override_spec: CsvDialectOverride,
    prev_index: Option<SparseLineIndex>,
) -> QpeekResult<CachedCsv> {
    let compression = detect_supported_file(path)
        .map(|d| d.compression)
        .unwrap_or(CompressionKind::None);

    let (sample_bytes, backing) = match compression {
        CompressionKind::None => {
            // Read only up to 64 KB sample, then immediately drop OS handle
            let mut file = open_shared_readonly(path)?;
            let mut buf = vec![0u8; SAMPLE_READ_BYTES.min(stamp.size_bytes as usize)];
            let mut filled = 0usize;
            while filled < buf.len() {
                let n = file
                    .read(&mut buf[filled..])
                    .map_err(|e| QpeekError::io(path, e))?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            buf.truncate(filled);
            drop(file);
            (buf, CsvBacking::File(path.to_path_buf()))
        }
        CompressionKind::Gzip | CompressionKind::Zstd => {
            let mut file = open_shared_readonly(path)?;
            let mut raw = Vec::with_capacity(stamp.size_bytes as usize);
            file.read_to_end(&mut raw)
                .map_err(|e| QpeekError::io(path, e))?;
            drop(file);

            let decompressed = match compression {
                CompressionKind::Gzip => {
                    let mut dec = flate2::read::GzDecoder::new(raw.as_slice());
                    let mut out = Vec::new();
                    dec.read_to_end(&mut out)
                        .map_err(|e| QpeekError::engine("csv", format!("gzip decode error: {e}")))?;
                    out
                }
                CompressionKind::Zstd => zstd::stream::decode_all(raw.as_slice())
                    .map_err(|e| QpeekError::engine("csv", format!("zstd decode error: {e}")))?,
                CompressionKind::None => unreachable!(),
            };
            let sample = decompressed[..decompressed.len().min(SAMPLE_READ_BYTES)].to_vec();
            (sample, CsvBacking::Memory(Arc::new(decompressed)))
        }
    };

    // 1. Resolve encoding (BOM / UTF-8 / UTF-16 / CJK GB18030, Big5, Shift_JIS, EUC-KR)
    let detected_enc = resolve_encoding(&sample_bytes, override_spec.encoding);
    let start_offset = detected_enc.bom_len as u64;

    // 2. Decode sample records to sniff delimiter & header
    let sample_records = extract_sample_records(
        &sample_bytes[detected_enc.bom_len..],
        detected_enc.choice,
        SAMPLE_SCHEMA_ROWS + 1,
    );
    let sniffed = sniff_dialect(
        &sample_records,
        path,
        override_spec.delimiter,
        override_spec.has_header,
    );

    let quote_aware = !matches!(
        sniffed.delimiter,
        CsvDelimiterChoice::None | CsvDelimiterChoice::Whitespace
    );

    // 3. Build or incrementally extend SIMD SparseLineIndex (zero-hold file handle or memory buffer)
    let index = match &backing {
        CsvBacking::File(p) => {
            if let Some(prev) = prev_index.filter(|pi| {
                pi.encoding == detected_enc.choice
                    && pi.quote_aware == quote_aware
                    && pi.start_offset == start_offset
            }) {
                prev.refresh_from_file(p)?
            } else {
                SparseLineIndex::build_from_file(p, start_offset, detected_enc.choice, quote_aware)?
            }
        }
        CsvBacking::Memory(bytes) => {
            SparseLineIndex::build_from_bytes(bytes, start_offset, detected_enc.choice, quote_aware)
        }
    };

    // 4. Read exact first N records via index for schema inference
    let schema_records = match &backing {
        CsvBacking::File(p) => index.read_records_from_file(p, 0, SAMPLE_SCHEMA_ROWS + 1)?,
        CsvBacking::Memory(bytes) => index.read_records_from_bytes(bytes, 0, SAMPLE_SCHEMA_ROWS + 1),
    };

    let (header_fields, data_sample_recs) = if sniffed.has_header && !schema_records.is_empty() {
        (
            Some(split_record_fields(&schema_records[0], sniffed.delimiter)),
            &schema_records[1..],
        )
    } else {
        (None, schema_records.as_slice())
    };

    let sample_rows: Vec<Vec<String>> = data_sample_recs
        .iter()
        .map(|rec| split_record_fields(rec, sniffed.delimiter))
        .collect();

    let schemas = infer_column_schemas(header_fields.as_deref(), &sample_rows, sniffed.delimiter);

    Ok(CachedCsv {
        stamp,
        compression,
        dialect: CsvDialectInfo {
            encoding: detected_enc.choice,
            delimiter: sniffed.delimiter,
            has_header: sniffed.has_header,
            has_bom: detected_enc.has_bom(),
        },
        index,
        schemas,
        backing,
    })
}

/// Extracts decoded sample records from a leading byte buffer for delimiter & header sniffing.
fn extract_sample_records(bytes: &[u8], encoding: CsvEncodingChoice, max_recs: usize) -> Vec<String> {
    if bytes.is_empty() || max_recs == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if is_utf16(encoding) {
        let le = encoding == CsvEncodingChoice::Utf16Le;
        let mut start = 0usize;
        let mut i = 0usize;
        let mut in_quotes = false;
        while i + 1 < bytes.len() && out.len() < max_recs {
            let unit = if le {
                u16::from_le_bytes([bytes[i], bytes[i + 1]])
            } else {
                u16::from_be_bytes([bytes[i], bytes[i + 1]])
            };
            i += 2;
            if unit == b'"' as u16 {
                in_quotes = !in_quotes;
            } else if unit == b'\n' as u16 && !in_quotes {
                out.push(decode_bytes(&bytes[start..i], encoding).into_owned());
                start = i;
            }
        }
        if start < bytes.len() && out.len() < max_recs && out.is_empty() {
            // Single-line file without trailing newline
            let even_end = bytes.len() & !1;
            out.push(decode_bytes(&bytes[start..even_end], encoding).into_owned());
        }
        return out;
    }

    // ASCII-compatible encodings: split on non-quoted `\n`
    let mut start = 0usize;
    let mut pos = 0usize;
    let mut in_quotes = false;
    while pos < bytes.len() && out.len() < max_recs {
        match memchr::memchr2(b'\n', b'"', &bytes[pos..]) {
            Some(rel) => {
                let idx = pos + rel;
                if bytes[idx] == b'"' {
                    in_quotes = !in_quotes;
                } else if !in_quotes {
                    out.push(decode_bytes(&bytes[start..=idx], encoding).into_owned());
                    start = idx + 1;
                }
                pos = idx + 1;
            }
            None => break,
        }
    }
    if start < bytes.len() && out.len() < max_recs && (out.is_empty() || bytes.len() < SAMPLE_READ_BYTES) {
        out.push(decode_bytes(&bytes[start..], encoding).into_owned());
    }
    out
}

impl DataSource for CsvEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Csv
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let cached = self.load_or_refresh(path, CsvDialectOverride::default())?;
        let rows = cached.data_row_count();
        let cols = cached.schemas.len();
        let dtype_summary = cached.storage_summary();

        let node = TreeNode {
            id: format!("csv:{}", path.display()),
            name: if cached.dialect.delimiter == CsvDelimiterChoice::None {
                "Text".to_string()
            } else {
                "Table".to_string()
            },
            kind: TreeNodeKind::Dataset {
                address: DatasetAddress::new(path, FileFormat::Csv, "/"),
                shape: vec![rows, cols],
                dtype_summary: dtype_summary.clone(),
            },
            expandable: false,
            badge: Some(format!("{rows}×{cols}")),
            children: None,
        };

        Ok((cached.stamp, vec![node]))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let override_spec = address.csv_override.unwrap_or_default();
        let cached = self.load_or_refresh(&address.file_path, override_spec)?;
        let row_count = cached.data_row_count();
        let col_count = cached.schemas.len();
        let storage_summary = cached.storage_summary();

        let mut attributes = vec![
            KeyValueAttr {
                key: "encoding".to_string(),
                dtype: "string".to_string(),
                value: format!(
                    "{}{}",
                    cached.dialect.encoding.label(),
                    if cached.dialect.has_bom { " (BOM)" } else { "" }
                ),
            },
            KeyValueAttr {
                key: "delimiter".to_string(),
                dtype: "string".to_string(),
                value: cached.dialect.delimiter.label().to_string(),
            },
            KeyValueAttr {
                key: "has_header".to_string(),
                dtype: "bool".to_string(),
                value: cached.dialect.has_header.to_string(),
            },
            KeyValueAttr {
                key: "compression".to_string(),
                dtype: "string".to_string(),
                value: match cached.compression {
                    CompressionKind::None => "None (Uncompressed · Zero-Hold Seek)".to_string(),
                    CompressionKind::Gzip => "Gzip (.gz)".to_string(),
                    CompressionKind::Zstd => "Zstd (.zst)".to_string(),
                },
            },
            KeyValueAttr {
                key: "file_size_bytes".to_string(),
                dtype: "uint64".to_string(),
                value: cached.stamp.size_bytes.to_string(),
            },
            KeyValueAttr {
                key: "sparse_index".to_string(),
                dtype: "info".to_string(),
                value: format!(
                    "{} checkpoints (stride=1024, ~{} KB RAM)",
                    cached.index.checkpoints.len(),
                    (cached.index.memory_bytes() + 1023) / 1024
                ),
            },
        ];

        if let Some(ov) = address.csv_override {
            if ov != CsvDialectOverride::default() {
                attributes.push(KeyValueAttr {
                    key: "manual_override".to_string(),
                    dtype: "info".to_string(),
                    value: format!(
                        "enc={}, sep={}, header={:?}",
                        ov.encoding.short_label(),
                        ov.delimiter.short_label(),
                        ov.has_header
                    ),
                });
            }
        }

        Ok(DatasetMeta {
            address: address.clone(),
            file_stamp: cached.stamp,
            row_count,
            col_count,
            raw_shape: vec![row_count, col_count],
            columns: cached.schemas.clone(),
            attributes,
            storage_summary: Some(storage_summary),
            csv_info: Some(cached.dialect),
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let override_spec = req.address.csv_override.unwrap_or_default();
        let cached = self.load_or_refresh(&req.address.file_path, override_spec)?;
        let total_rows = cached.data_row_count();
        let total_cols = cached.schemas.len();

        let col_indices: Vec<usize> = match &req.col_indices {
            Some(cols) => cols.iter().copied().filter(|&c| c < total_cols).collect(),
            None => (0..total_cols).collect(),
        };

        if req.row_offset >= total_rows || req.row_limit == 0 {
            return Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: cached.stamp,
                row_offset: req.row_offset,
                row_count: 0,
                total_rows,
                col_indices,
                columns: Vec::new(),
            });
        }

        let records = cached.read_data_records(req.row_offset, req.row_limit)?;
        let actual_rows = records.len();
        let columns = parse_records_to_columns(
            &records,
            cached.dialect.delimiter,
            &cached.schemas,
            &col_indices,
        );

        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp: cached.stamp,
            row_offset: req.row_offset,
            row_count: actual_rows,
            total_rows,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let override_spec = req.address.csv_override.unwrap_or_default();
        let cached = self.load_or_refresh(&req.address.file_path, override_spec)?;
        let total_rows = cached.data_row_count();
        let start = req.row_start.min(total_rows);
        let end = req.row_end.unwrap_or(total_rows).min(total_rows);
        let span = end.saturating_sub(start);

        if span == 0 {
            return match &req.kind {
                ChartSeriesKind::Line { .. } => Ok(ChartDataResult::Lines {
                    address: req.address.clone(),
                    series: Vec::new(),
                    total_rows_scanned: 0,
                    downsampled: false,
                }),
                ChartSeriesKind::Candlestick { .. } => Ok(ChartDataResult::Candles {
                    address: req.address.clone(),
                    bars: Vec::new(),
                    total_rows_scanned: 0,
                    downsampled: false,
                }),
            };
        }

        let delimiter = cached.dialect.delimiter;
        match &req.kind {
            ChartSeriesKind::Line { x_col, y_cols } => {
                let valid_y_cols: Vec<usize> = y_cols
                    .iter()
                    .copied()
                    .filter(|&c| c < cached.schemas.len())
                    .collect();

                let mut downsamplers: Vec<(String, StreamingLineDownsampler)> = valid_y_cols
                    .iter()
                    .map(|&c| {
                        (
                            cached.schemas[c].name.clone(),
                            StreamingLineDownsampler::new(span, start, req.target_buckets),
                        )
                    })
                    .collect();

                let mut offset = start;
                while offset < end {
                    let take = (end - offset).min(CHART_SCAN_CHUNK_ROWS);
                    let records = cached.read_data_records(offset, take)?;
                    if records.is_empty() {
                        break;
                    }
                    for (local_i, rec) in records.iter().enumerate() {
                        let seq_idx = (offset - start) + local_i;
                        let fields = split_record_fields(rec, delimiter);
                        let xv = x_col.and_then(|xc| fields.get(xc).and_then(|s| parse_f64_cell(s)));
                        for (s_idx, &yc) in valid_y_cols.iter().enumerate() {
                            if let Some(yv) = fields.get(yc).and_then(|s| parse_f64_cell(s)) {
                                downsamplers[s_idx].1.push(seq_idx, xv, yv);
                            }
                        }
                    }
                    offset += records.len();
                }

                let mut any_downsampled = false;
                let series = downsamplers
                    .into_iter()
                    .map(|(name, ds)| {
                        let (is_ds, out) = ds.finish();
                        any_downsampled |= is_ds;
                        (name, out)
                    })
                    .collect();

                Ok(ChartDataResult::Lines {
                    address: req.address.clone(),
                    series,
                    total_rows_scanned: span,
                    downsampled: any_downsampled,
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
                let mut agg = StreamingOhlcvDownsampler::new(span, req.target_buckets);
                let mut offset = start;
                while offset < end {
                    let take = (end - offset).min(CHART_SCAN_CHUNK_ROWS);
                    let records = cached.read_data_records(offset, take)?;
                    if records.is_empty() {
                        break;
                    }
                    for (local_i, rec) in records.iter().enumerate() {
                        let row_idx = offset + local_i;
                        let fields = split_record_fields(rec, delimiter);
                        let (Some(o), Some(h), Some(l), Some(c)) = (
                            fields.get(*open_col).and_then(|s| parse_f64_cell(s)),
                            fields.get(*high_col).and_then(|s| parse_f64_cell(s)),
                            fields.get(*low_col).and_then(|s| parse_f64_cell(s)),
                            fields.get(*close_col).and_then(|s| parse_f64_cell(s)),
                        ) else {
                            continue;
                        };
                        let ts_raw = time_col.and_then(|tc| {
                            fields.get(tc).and_then(|s| {
                                parse_i64_cell(s)
                                    .or_else(|| parse_f64_cell(s).map(|v| v.round() as i64))
                            })
                        });
                        let vol = volume_col
                            .and_then(|vc| fields.get(vc).and_then(|s| parse_f64_cell(s)));

                        agg.push(
                            row_idx - start,
                            OhlcvBar {
                                source_row_start: row_idx,
                                source_row_end: row_idx,
                                timestamp_raw: ts_raw,
                                open: o,
                                high: h,
                                low: l,
                                close: c,
                                volume: vol,
                            },
                        );
                    }
                    offset += records.len();
                }

                let (downsampled, bars) = agg.finish();
                Ok(ChartDataResult::Candles {
                    address: req.address.clone(),
                    bars,
                    total_rows_scanned: span,
                    downsampled,
                })
            }
        }
    }

    fn invalidate_cache(&self, path: Option<&Path>) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        let mut prev = self.prev_indices.lock().unwrap();
        match path {
            Some(target) => {
                let removed: Vec<(CsvCacheKey, Arc<CachedCsv>)> = cache
                    .iter()
                    .filter(|(k, _)| k.path == target)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                for (k, v) in removed {
                    cache.remove(&k);
                    if target.exists() && matches!(v.backing, CsvBacking::File(_)) {
                        if prev.len() >= MAX_PREV_INDICES {
                            if let Some(evict_k) = prev.keys().next().cloned() {
                                prev.remove(&evict_k);
                            }
                        }
                        prev.insert(k, v.index.clone());
                    } else {
                        prev.remove(&k);
                    }
                }
                lru.retain(|k| k.path != target);
            }
            None => {
                for (k, v) in cache.drain() {
                    if k.path.exists() && matches!(v.backing, CsvBacking::File(_)) {
                        if prev.len() < MAX_PREV_INDICES {
                            prev.insert(k, v.index.clone());
                        }
                    }
                }
                lru.clear();
            }
        }
    }
}
