use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use qpeek_core::{
    detect_supported_file_fast, evict_file_leases, global_cache_record, global_cache_remove,
    global_cache_touch, has_symbol_column_hint, infer_column_timestamp_encoding_f64,
    infer_column_timestamp_encoding_i64, is_network_path, open_leased_readonly,
    read_bytes_unlocked, read_decoded_stream_unlocked, ChartDataResult, ChartSeriesKind,
    ChartSeriesRequest, ColumnData, ColumnRole, ColumnSchema, CompactStringBuilder,
    CompressionKind, CsvEncodingChoice, DataSource, DatasetAddress, DatasetMeta, FileFormat,
    FileStamp, KeyValueAttr, LogicalType, OhlcvBar, QpeekError, QpeekResult, SliceRequest,
    StreamingLineDownsampler, StreamingOhlcvDownsampler, TableSlice, TreeNode, TreeNodeKind,
    DEFAULT_MAX_DECOMPRESSED_BYTES,
};
use serde_json::Value;

use crate::index::SparseLineIndex;

const MAX_CACHED_JSON_ENTRIES: usize = 16;
/// Soft byte cap (256 MiB) across cached JSON DOMs / compressed buffers / JSONL indices.
const MAX_CACHED_JSON_BYTES: usize = 256 * 1024 * 1024;
const SAMPLE_JSONL_LINES: usize = 256;
const SAMPLE_SCHEMA_OBJECTS: usize = 512;
const SNIFF_READ_BYTES: usize = 64 * 1024;
const CHART_SCAN_CHUNK_ROWS: usize = 4096;
const MAX_TREE_DEPTH: usize = 6;
const MAX_TREE_CHILDREN: usize = 512;
const SMB_DEFER_JSONL_BYTES: u64 = 2 * 1024 * 1024;
const LOCAL_DEFER_JSONL_BYTES: u64 = 64 * 1024 * 1024;
const FAST_OPEN_JSONL_PREFIX_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InferredKind {
    Empty,
    Bool,
    Int64,
    UInt64,
    Float64,
    Utf8,
}

impl InferredKind {
    fn observe(&mut self, v: &Value) {
        match v {
            Value::Null => {}
            Value::Bool(_) => {
                *self = match *self {
                    Self::Empty | Self::Bool => Self::Bool,
                    _ => Self::Utf8,
                };
            }
            Value::Number(n) => {
                if n.is_i64() {
                    *self = match *self {
                        Self::Empty | Self::Int64 => Self::Int64,
                        Self::UInt64 | Self::Float64 => Self::Float64,
                        _ => Self::Utf8,
                    };
                } else if n.is_u64() {
                    *self = match *self {
                        Self::Empty | Self::UInt64 => Self::UInt64,
                        Self::Int64 | Self::Float64 => Self::Float64,
                        _ => Self::Utf8,
                    };
                } else {
                    *self = match *self {
                        Self::Empty | Self::Int64 | Self::UInt64 | Self::Float64 => Self::Float64,
                        _ => Self::Utf8,
                    };
                }
            }
            Value::String(_) | Value::Array(_) | Value::Object(_) => {
                *self = Self::Utf8;
            }
        }
    }

    fn logical_type(self) -> LogicalType {
        match self {
            Self::Empty => LogicalType::Null,
            Self::Bool => LogicalType::Boolean,
            Self::Int64 => LogicalType::Int64,
            Self::UInt64 => LogicalType::UInt64,
            Self::Float64 => LogicalType::Float64,
            Self::Utf8 => LogicalType::Utf8,
        }
    }

    fn raw_type_label(self) -> &'static str {
        match self {
            Self::Empty => "null",
            Self::Bool => "bool",
            Self::Int64 => "int64",
            Self::UInt64 => "uint64",
            Self::Float64 => "float64",
            Self::Utf8 => "string",
        }
    }
}

#[derive(Debug, Clone)]
enum JsonLinesLayout {
    /// Each line is a JSON object; columns map to object keys.
    ObjectKeys(Vec<String>),
    /// Each line is a JSON array; columns map to positional indices `0..width`.
    ArrayPositional,
    /// Scalar or mixed lines; single `value` column.
    SingleValue,
}

enum JsonBacking {
    File(PathBuf),
    Memory(Arc<Vec<u8>>),
}

struct JsonLinesData {
    backing: JsonBacking,
    index: SparseLineIndex,
    layout: JsonLinesLayout,
    schemas: Vec<ColumnSchema>,
}

impl JsonLinesData {
    fn approx_ram_bytes(&self) -> usize {
        let backing_bytes = match &self.backing {
            JsonBacking::File(_) => 0,
            JsonBacking::Memory(b) => b.len(),
        };
        backing_bytes + self.index.memory_bytes() + 1024
    }

    fn read_lines(&self, row_offset: usize, count: usize) -> QpeekResult<Vec<String>> {
        match &self.backing {
            JsonBacking::File(path) => self.index.read_records_from_file(path, row_offset, count),
            JsonBacking::Memory(bytes) => {
                Ok(self.index.read_records_from_bytes(bytes, row_offset, count))
            }
        }
    }
}

struct JsonDocumentData {
    root: Value,
    approx_bytes: usize,
}

enum CachedJsonPayload {
    Lines(JsonLinesData),
    Document(JsonDocumentData),
}

struct CachedJson {
    stamp: FileStamp,
    compression: CompressionKind,
    payload: CachedJsonPayload,
}

impl CachedJson {
    fn approx_ram_bytes(&self) -> usize {
        match &self.payload {
            CachedJsonPayload::Lines(l) => l.approx_ram_bytes(),
            CachedJsonPayload::Document(d) => d.approx_bytes,
        }
    }
}

/// Pure-Rust JSON / JSONL / NDJSON engine (`serde_json` + `SparseLineIndex`).
///
/// - **JSONL / NDJSON** (`.jsonl`, `.ndjson`, or newline-delimited `.json`): Zero-RAM sparse line
///   indexing on disk (`Zero-Hold Handle`), streaming pagination & chart downsampling, and fast
///   incremental hot reload.
/// - **Standard JSON** (`.json` + `.gz`/`.zst`): Auto-detects tabular layouts (array of objects /
///   Pandas `records`, Pandas `split`, columnar dict / `list`, array of arrays, scalar arrays)
///   and builds an interactive hierarchical tree for nested JSON documents.
pub struct JsonEngine {
    cache: Mutex<HashMap<PathBuf, Arc<CachedJson>>>,
    lru: Mutex<Vec<PathBuf>>,
}

impl Default for JsonEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonEngine {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
            lru: Mutex::new(Vec::new()),
        }
    }

    fn load_or_refresh(&self, path: &Path) -> QpeekResult<Arc<CachedJson>> {
        let current_stamp = FileStamp::capture(path)?;
        let existing = {
            let guard = self.cache.lock().unwrap();
            if let Some(cached) = guard.get(path) {
                if cached.stamp == current_stamp {
                    let mut lru = self.lru.lock().unwrap();
                    lru.retain(|k| k != path);
                    lru.push(path.to_path_buf());
                    global_cache_touch(FileFormat::Json, path);
                    return Ok(cached.clone());
                }
                Some(cached.clone())
            } else {
                None
            }
        };

        if let Some(cached) = &existing {
            evict_file_leases(Some(path));
            // Fast path: growing uncompressed JSONL -> incremental tail index extension
            if let CachedJsonPayload::Lines(lines) = &cached.payload {
                if matches!(lines.backing, JsonBacking::File(_))
                    && current_stamp.size_bytes > cached.stamp.size_bytes
                {
                    if let Ok(refreshed_idx) = lines.index.refresh_from_file(path) {
                        let refreshed = Arc::new(CachedJson {
                            stamp: current_stamp,
                            compression: cached.compression,
                            payload: CachedJsonPayload::Lines(JsonLinesData {
                                backing: JsonBacking::File(path.to_path_buf()),
                                index: refreshed_idx,
                                layout: lines.layout.clone(),
                                schemas: lines.schemas.clone(),
                            }),
                        });
                        self.put_cache(path.to_path_buf(), refreshed.clone());
                        return Ok(refreshed);
                    }
                }
            }
        }

        let built = Arc::new(build_cached_json(path, current_stamp)?);
        self.put_cache(path.to_path_buf(), built.clone());
        Ok(built)
    }

    fn put_cache(&self, key: PathBuf, value: Arc<CachedJson>) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        lru.retain(|k| k != &key);
        cache.remove(&key);

        let incoming = value.approx_ram_bytes();
        let mut total_bytes: usize = cache.values().map(|v| v.approx_ram_bytes()).sum();
        while !lru.is_empty()
            && (lru.len() >= MAX_CACHED_JSON_ENTRIES
                || total_bytes.saturating_add(incoming) > MAX_CACHED_JSON_BYTES)
        {
            let evict = lru.remove(0);
            if let Some(old) = cache.remove(&evict) {
                total_bytes = total_bytes.saturating_sub(old.approx_ram_bytes());
                global_cache_remove(FileFormat::Json, Some(&evict));
            }
        }
        global_cache_record(FileFormat::Json, &key, incoming);
        lru.push(key.clone());
        cache.insert(key, value);
    }
}

fn is_jsonl_extension(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    let stem = lower
        .strip_suffix(".gz")
        .or_else(|| lower.strip_suffix(".zst"))
        .unwrap_or(&lower);
    stem.ends_with(".jsonl") || stem.ends_with(".ndjson")
}

fn strip_utf8_bom_offset(bytes: &[u8]) -> u64 {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    }
}

/// Sniffs whether a `.json` file sample is actually newline-delimited JSON (JSONL / NDJSON).
fn sniff_is_jsonl(sample: &[u8]) -> bool {
    let start = strip_utf8_bom_offset(sample) as usize;
    let Ok(text) = std::str::from_utf8(&sample[start..]) else {
        return false;
    };
    let mut non_empty = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let Some(first) = non_empty.next() else {
        return false;
    };
    let Some(second) = non_empty.next() else {
        return false;
    };
    // Must have at least 2 complete JSON values on consecutive lines (most commonly objects `{...}`)
    if !((first.starts_with('{') && first.ends_with('}'))
        || (first.starts_with('[') && first.ends_with(']')))
    {
        return false;
    }
    if !(second.starts_with('{') || second.starts_with('[')) {
        return false;
    }
    serde_json::from_str::<Value>(first).is_ok()
}

fn read_sample_bytes(path: &Path, file_len: u64) -> QpeekResult<Vec<u8>> {
    let file = open_leased_readonly(path)?;
    let want = SNIFF_READ_BYTES.min(file_len as usize);
    let mut buf = vec![0u8; want];
    let filled = file
        .read_at(0, &mut buf)
        .map_err(|source| QpeekError::io(path, source))?;
    buf.truncate(filled);
    drop(file);
    Ok(buf)
}

fn decompress_outer(path: &Path, _stamp: FileStamp, comp: CompressionKind) -> QpeekResult<Vec<u8>> {
    match comp {
        CompressionKind::None => read_bytes_unlocked(path).map(|(_, b)| b),
        CompressionKind::Gzip => {
            read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                Ok(flate2::bufread::MultiGzDecoder::new(reader))
            })
            .map(|(_, b)| b)
        }
        CompressionKind::Zstd => {
            read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                zstd::stream::read::Decoder::with_buffer(reader)
                    .map_err(|e| QpeekError::engine("JSON", format!("zstd decode error: {e}")))
            })
            .map(|(_, b)| b)
        }
    }
}

fn build_cached_json(path: &Path, stamp: FileStamp) -> QpeekResult<CachedJson> {
    let compression = detect_supported_file_fast(path)
        .map(|d| d.compression)
        .unwrap_or(CompressionKind::None);

    let ext_jsonl = is_jsonl_extension(path);

    match compression {
        CompressionKind::None => {
            let sample = read_sample_bytes(path, stamp.size_bytes)?;
            let start_offset = strip_utf8_bom_offset(&sample);
            let use_jsonl = ext_jsonl || sniff_is_jsonl(&sample);

            if use_jsonl {
                let defer_threshold = if is_network_path(path) {
                    SMB_DEFER_JSONL_BYTES
                } else {
                    LOCAL_DEFER_JSONL_BYTES
                };
                let index = if stamp.size_bytes > defer_threshold {
                    SparseLineIndex::build_prefix_from_file(
                        path,
                        start_offset,
                        FAST_OPEN_JSONL_PREFIX_BYTES,
                        CsvEncodingChoice::Utf8,
                        false,
                    )?
                } else {
                    SparseLineIndex::build_from_file(
                        path,
                        start_offset,
                        CsvEncodingChoice::Utf8,
                        false,
                    )?
                };
                let sample_lines = index.read_records_from_file(path, 0, SAMPLE_JSONL_LINES)?;
                let (layout, schemas) = infer_jsonl_schema(&sample_lines);
                Ok(CachedJson {
                    stamp,
                    compression,
                    payload: CachedJsonPayload::Lines(JsonLinesData {
                        backing: JsonBacking::File(path.to_path_buf()),
                        index,
                        layout,
                        schemas,
                    }),
                })
            } else {
                let raw = decompress_outer(path, stamp, CompressionKind::None)?;
                let slice = &raw[start_offset as usize..];
                let root: Value = serde_json::from_slice(slice).map_err(|e| {
                    QpeekError::engine("JSON", format!("Failed to parse JSON: {e}"))
                })?;
                let approx_bytes = raw.len().saturating_mul(3).max(4096);
                Ok(CachedJson {
                    stamp,
                    compression,
                    payload: CachedJsonPayload::Document(JsonDocumentData { root, approx_bytes }),
                })
            }
        }
        CompressionKind::Gzip | CompressionKind::Zstd => {
            let decompressed = decompress_outer(path, stamp, compression)?;
            let start_offset = strip_utf8_bom_offset(&decompressed);
            let use_jsonl = ext_jsonl || sniff_is_jsonl(&decompressed);

            if use_jsonl {
                let index = SparseLineIndex::build_from_bytes(
                    &decompressed,
                    start_offset,
                    CsvEncodingChoice::Utf8,
                    false,
                );
                let sample_lines =
                    index.read_records_from_bytes(&decompressed, 0, SAMPLE_JSONL_LINES);
                let (layout, schemas) = infer_jsonl_schema(&sample_lines);
                Ok(CachedJson {
                    stamp,
                    compression,
                    payload: CachedJsonPayload::Lines(JsonLinesData {
                        backing: JsonBacking::Memory(Arc::new(decompressed)),
                        index,
                        layout,
                        schemas,
                    }),
                })
            } else {
                let slice = &decompressed[start_offset as usize..];
                let root: Value = serde_json::from_slice(slice).map_err(|e| {
                    QpeekError::engine("JSON", format!("Failed to parse JSON: {e}"))
                })?;
                let approx_bytes = decompressed.len().saturating_mul(3).max(4096);
                Ok(CachedJson {
                    stamp,
                    compression,
                    payload: CachedJsonPayload::Document(JsonDocumentData { root, approx_bytes }),
                })
            }
        }
    }
}

fn finalize_column_schemas(
    names: &[String],
    kinds: &[InferredKind],
    sample_values: &[Vec<&Value>],
    roles: Option<&[ColumnRole]>,
) -> Vec<ColumnSchema> {
    let mut has_frozen_ts = false;
    let mut cols = Vec::with_capacity(names.len());

    for (idx, name) in names.iter().enumerate() {
        let kind = kinds.get(idx).copied().unwrap_or(InferredKind::Utf8);
        let logical_type = kind.logical_type();

        let inferred_timestamp = match kind {
            InferredKind::Int64 => {
                let vals: Vec<i64> = sample_values
                    .get(idx)
                    .map(|sv| sv.iter().filter_map(|v| v.as_i64()).collect())
                    .unwrap_or_default();
                infer_column_timestamp_encoding_i64(name, &vals)
            }
            InferredKind::UInt64 => {
                let vals: Vec<i64> = sample_values
                    .get(idx)
                    .map(|sv| {
                        sv.iter()
                            .filter_map(|v| v.as_u64().and_then(|u| i64::try_from(u).ok()))
                            .collect()
                    })
                    .unwrap_or_default();
                infer_column_timestamp_encoding_i64(name, &vals)
            }
            InferredKind::Float64 => {
                let vals: Vec<f64> = sample_values
                    .get(idx)
                    .map(|sv| sv.iter().filter_map(|v| v.as_f64()).collect())
                    .unwrap_or_default();
                infer_column_timestamp_encoding_f64(name, &vals)
            }
            _ => None,
        };

        let role = roles
            .and_then(|r| r.get(idx).cloned())
            .unwrap_or(ColumnRole::Regular);
        let is_index = matches!(role, ColumnRole::Index { .. });
        let is_first_ts = inferred_timestamp.is_some() && !has_frozen_ts;
        if inferred_timestamp.is_some() {
            has_frozen_ts = true;
        }
        let frozen_by_default = is_index || is_first_ts || has_symbol_column_hint(name);

        cols.push(ColumnSchema {
            index: idx,
            name: name.clone(),
            raw_type: kind.raw_type_label().to_string(),
            logical_type,
            role,
            nullable: true,
            frozen_by_default,
            inferred_timestamp,
            stats: None,
        });
    }

    cols
}

fn infer_jsonl_schema(sample_lines: &[String]) -> (JsonLinesLayout, Vec<ColumnSchema>) {
    let mut parsed = Vec::new();
    for line in sample_lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            parsed.push(v);
        }
    }

    if parsed.is_empty() {
        let schema = vec![ColumnSchema {
            index: 0,
            name: "value".to_string(),
            raw_type: "string".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: true,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        }];
        return (JsonLinesLayout::SingleValue, schema);
    }

    let obj_count = parsed.iter().filter(|v| v.is_object()).count();
    let arr_count = parsed.iter().filter(|v| v.is_array()).count();

    if obj_count * 2 >= parsed.len() {
        let mut keys: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for v in &parsed {
            if let Value::Object(map) = v {
                for k in map.keys() {
                    if seen.insert(k.clone()) {
                        keys.push(k.clone());
                    }
                }
            }
        }
        if !keys.is_empty() {
            let mut kinds = vec![InferredKind::Empty; keys.len()];
            let mut samples: Vec<Vec<&Value>> = vec![Vec::new(); keys.len()];
            for v in &parsed {
                if let Value::Object(map) = v {
                    for (ci, k) in keys.iter().enumerate() {
                        if let Some(val) = map.get(k) {
                            kinds[ci].observe(val);
                            if samples[ci].len() < 32 {
                                samples[ci].push(val);
                            }
                        }
                    }
                }
            }
            let schemas = finalize_column_schemas(&keys, &kinds, &samples, None);
            return (JsonLinesLayout::ObjectKeys(keys), schemas);
        }
    }

    if arr_count * 2 >= parsed.len() {
        let width = parsed
            .iter()
            .filter_map(|v| v.as_array().map(Vec::len))
            .max()
            .unwrap_or(0);
        if width > 0 {
            let names: Vec<String> = (0..width).map(|i| format!("col_{i}")).collect();
            let mut kinds = vec![InferredKind::Empty; width];
            let mut samples: Vec<Vec<&Value>> = vec![Vec::new(); width];
            for v in &parsed {
                if let Value::Array(arr) = v {
                    for (ci, val) in arr.iter().enumerate() {
                        kinds[ci].observe(val);
                        if samples[ci].len() < 32 {
                            samples[ci].push(val);
                        }
                    }
                }
            }
            let schemas = finalize_column_schemas(&names, &kinds, &samples, None);
            return (JsonLinesLayout::ArrayPositional, schemas);
        }
    }

    let mut kind = InferredKind::Empty;
    let mut sample = Vec::new();
    for v in &parsed {
        kind.observe(v);
        if sample.len() < 32 {
            sample.push(v);
        }
    }
    let schemas = finalize_column_schemas(&["value".to_string()], &[kind], &[sample], None);
    (JsonLinesLayout::SingleValue, schemas)
}

fn value_to_display_string(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(_) | Value::Object(_) => {
            serde_json::to_string(v).unwrap_or_else(|_| "<json>".to_string())
        }
    }
}

fn build_column_data_from_values(
    logical: &LogicalType,
    vals: &[Option<&Value>],
) -> ColumnData {
    let n = vals.len();
    match logical {
        LogicalType::Null => ColumnData::Nulls(n),
        LogicalType::Boolean => {
            let mut values = Vec::with_capacity(n);
            let mut validity = Vec::with_capacity(n);
            let mut any_null = false;
            for v in vals {
                match v.and_then(|x| x.as_bool()) {
                    Some(b) => {
                        values.push(b);
                        validity.push(true);
                    }
                    None => {
                        values.push(false);
                        validity.push(false);
                        any_null = true;
                    }
                }
            }
            ColumnData::Bool {
                values,
                validity: any_null.then_some(validity),
            }
        }
        LogicalType::Int64 => {
            let mut values = Vec::with_capacity(n);
            let mut validity = Vec::with_capacity(n);
            let mut any_null = false;
            for v in vals {
                match v.and_then(|x| x.as_i64()) {
                    Some(i) => {
                        values.push(i);
                        validity.push(true);
                    }
                    None => {
                        values.push(0);
                        validity.push(false);
                        any_null = true;
                    }
                }
            }
            ColumnData::Int64 {
                values,
                validity: any_null.then_some(validity),
            }
        }
        LogicalType::UInt64 => {
            let mut values = Vec::with_capacity(n);
            let mut validity = Vec::with_capacity(n);
            let mut any_null = false;
            for v in vals {
                match v.and_then(|x| x.as_u64()) {
                    Some(u) => {
                        values.push(u);
                        validity.push(true);
                    }
                    None => {
                        values.push(0);
                        validity.push(false);
                        any_null = true;
                    }
                }
            }
            ColumnData::UInt64 {
                values,
                validity: any_null.then_some(validity),
            }
        }
        LogicalType::Float64 | LogicalType::Float32 => {
            let mut values = Vec::with_capacity(n);
            let mut validity = Vec::with_capacity(n);
            let mut any_null = false;
            for v in vals {
                match v.and_then(|x| x.as_f64()) {
                    Some(f) => {
                        values.push(f);
                        validity.push(true);
                    }
                    None => {
                        values.push(f64::NAN);
                        validity.push(false);
                        any_null = true;
                    }
                }
            }
            ColumnData::Float64 {
                values,
                validity: any_null.then_some(validity),
            }
        }
        _ => {
            let mut builder = CompactStringBuilder::with_capacity(n, n * 24);
            for v in vals {
                match v {
                    None | Some(Value::Null) => {
                        builder.push_null();
                    }
                    Some(Value::String(s)) => {
                        builder.push_str(s);
                    }
                    Some(other) => {
                        let formatted = value_to_display_string(other);
                        builder.push_str(&formatted);
                    }
                }
            }
            builder.finish()
        }
    }
}

fn parse_jsonl_rows_to_columns(
    lines: &[String],
    layout: &JsonLinesLayout,
    schemas: &[ColumnSchema],
    col_indices: &[usize],
) -> Vec<ColumnData> {
    let parsed: Vec<Option<Value>> = lines
        .iter()
        .map(|l| {
            let t = l.trim();
            if t.is_empty() {
                None
            } else {
                serde_json::from_str::<Value>(t).ok().or_else(|| Some(Value::String(t.to_string())))
            }
        })
        .collect();

    let mut out = Vec::with_capacity(col_indices.len());
    for &ci in col_indices {
        let logical = schemas
            .get(ci)
            .map(|s| &s.logical_type)
            .unwrap_or(&LogicalType::Utf8);
        let mut col_vals: Vec<Option<&Value>> = Vec::with_capacity(parsed.len());
        match layout {
            JsonLinesLayout::ObjectKeys(keys) => {
                let key = keys.get(ci).map(String::as_str);
                for row in &parsed {
                    let cell = match (row, key) {
                        (Some(Value::Object(map)), Some(k)) => map.get(k),
                        _ => None,
                    };
                    col_vals.push(cell);
                }
            }
            JsonLinesLayout::ArrayPositional => {
                for row in &parsed {
                    let cell = match row {
                        Some(Value::Array(arr)) => arr.get(ci),
                        _ => None,
                    };
                    col_vals.push(cell);
                }
            }
            JsonLinesLayout::SingleValue => {
                for row in &parsed {
                    col_vals.push(row.as_ref());
                }
            }
        }
        out.push(build_column_data_from_values(logical, &col_vals));
    }
    out
}

/// Escapes a single JSON object key for hierarchical `internal_path` segments (RFC 6901 style).
fn escape_path_segment(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

fn unescape_path_segment(seg: &str) -> String {
    seg.replace("~1", "/").replace("~0", "~")
}

fn resolve_json_path<'a>(root: &'a Value, internal_path: &str) -> QpeekResult<&'a Value> {
    let trimmed = internal_path.trim();
    if trimmed.is_empty() || trimmed == "/" {
        return Ok(root);
    }
    let mut cur = root;
    for raw_seg in trimmed.trim_start_matches('/').split('/') {
        if raw_seg.is_empty() {
            continue;
        }
        let seg = unescape_path_segment(raw_seg);
        match cur {
            Value::Object(map) => {
                cur = map.get(&seg).ok_or_else(|| {
                    QpeekError::NodeNotFound(format!("JSON key not found: {internal_path}"))
                })?;
            }
            Value::Array(arr) => {
                let idx: usize = seg.parse().map_err(|_| {
                    QpeekError::NodeNotFound(format!("Invalid JSON array index: {seg}"))
                })?;
                cur = arr.get(idx).ok_or_else(|| {
                    QpeekError::NodeNotFound(format!("JSON array index out of bounds: {idx}"))
                })?;
            }
            _ => {
                return Err(QpeekError::NodeNotFound(format!(
                    "Cannot traverse into scalar at {internal_path}"
                )));
            }
        }
    }
    Ok(cur)
}

enum ResolvedJsonTable<'a> {
    /// Array of JSON objects (`[{...}, ...]`, Pandas `orient="records"`).
    Records {
        rows: &'a [Value],
        keys: Vec<String>,
        schemas: Vec<ColumnSchema>,
    },
    /// Pandas `orient="split"` (`{"columns": [...], "data": [[...]], "index": [...]?}`).
    PandasSplit {
        data_rows: &'a [Value],
        index_rows: Option<&'a [Value]>,
        schemas: Vec<ColumnSchema>,
    },
    /// Columnar object (`{"col1": [...], "col2": [...]}`).
    Columnar {
        cols: Vec<&'a [Value]>,
        row_count: usize,
        schemas: Vec<ColumnSchema>,
    },
    /// Array of JSON arrays (`[[...], [...]]`).
    ArrayOfArrays {
        rows: &'a [Value],
        schemas: Vec<ColumnSchema>,
    },
    /// 1D scalar array (`[1, 2, 3]`).
    ScalarArray {
        rows: &'a [Value],
        schemas: Vec<ColumnSchema>,
    },
    /// Generic JSON object rendered as key/type/size/preview summary table.
    ObjectSummary {
        entries: Vec<(&'a String, &'a Value)>,
        schemas: Vec<ColumnSchema>,
    },
    /// Single scalar leaf rendered as a 1-row key/type/value table.
    ScalarLeaf {
        value: &'a Value,
        schemas: Vec<ColumnSchema>,
    },
}

impl<'a> ResolvedJsonTable<'a> {
    fn is_tabular(&self) -> bool {
        !matches!(self, Self::ObjectSummary { .. } | Self::ScalarLeaf { .. })
    }

    fn layout_label(&self) -> &'static str {
        match self {
            Self::Records { .. } => "JSON Records Table",
            Self::PandasSplit { .. } => "JSON Split Table",
            Self::Columnar { .. } => "JSON Columnar Table",
            Self::ArrayOfArrays { .. } => "JSON Matrix Table",
            Self::ScalarArray { .. } => "JSON 1D Array",
            Self::ObjectSummary { .. } => "JSON Object",
            Self::ScalarLeaf { .. } => "JSON Scalar",
        }
    }

    fn row_count(&self) -> usize {
        match self {
            Self::Records { rows, .. } => rows.len(),
            Self::PandasSplit { data_rows, .. } => data_rows.len(),
            Self::Columnar { row_count, .. } => *row_count,
            Self::ArrayOfArrays { rows, .. } => rows.len(),
            Self::ScalarArray { rows, .. } => rows.len(),
            Self::ObjectSummary { entries, .. } => entries.len(),
            Self::ScalarLeaf { .. } => 1,
        }
    }

    fn schemas(&self) -> &[ColumnSchema] {
        match self {
            Self::Records { schemas, .. }
            | Self::PandasSplit { schemas, .. }
            | Self::Columnar { schemas, .. }
            | Self::ArrayOfArrays { schemas, .. }
            | Self::ScalarArray { schemas, .. }
            | Self::ObjectSummary { schemas, .. }
            | Self::ScalarLeaf { schemas, .. } => schemas,
        }
    }

    fn read_slice(
        &self,
        row_offset: usize,
        row_limit: usize,
        col_indices: &[usize],
    ) -> QpeekResult<Vec<ColumnData>> {
        let total = self.row_count();
        let schemas = self.schemas();
        for &ci in col_indices {
            if ci >= schemas.len() {
                return Err(QpeekError::InvalidSlice(format!(
                    "column index {ci} out of bounds (total {})",
                    schemas.len()
                )));
            }
        }
        if total == 0 || row_offset >= total || row_limit == 0 || col_indices.is_empty() {
            return Ok((0..col_indices.len())
                .map(|_| ColumnData::Nulls(0))
                .collect());
        }
        let end = row_offset.saturating_add(row_limit).min(total);
        let len = end - row_offset;

        match self {
            Self::Records { rows, keys, schemas } => {
                let slice = &rows[row_offset..end];
                let mut out = Vec::with_capacity(col_indices.len());
                for &ci in col_indices {
                    let key = &keys[ci];
                    let vals: Vec<Option<&Value>> = slice
                        .iter()
                        .map(|r| r.as_object().and_then(|m| m.get(key)))
                        .collect();
                    out.push(build_column_data_from_values(
                        &schemas[ci].logical_type,
                        &vals,
                    ));
                }
                Ok(out)
            }
            Self::PandasSplit {
                data_rows,
                index_rows,
                schemas,
            } => {
                let has_index = index_rows.is_some();
                let mut out = Vec::with_capacity(col_indices.len());
                for &ci in col_indices {
                    let vals: Vec<Option<&Value>> = if has_index && ci == 0 {
                        let idx_arr = index_rows.unwrap();
                        (row_offset..end).map(|r| idx_arr.get(r)).collect()
                    } else {
                        let data_col = if has_index { ci - 1 } else { ci };
                        (row_offset..end)
                            .map(|r| {
                                data_rows
                                    .get(r)
                                    .and_then(|v| v.as_array())
                                    .and_then(|a| a.get(data_col))
                            })
                            .collect()
                    };
                    out.push(build_column_data_from_values(
                        &schemas[ci].logical_type,
                        &vals,
                    ));
                }
                Ok(out)
            }
            Self::Columnar { cols, schemas, .. } => {
                let mut out = Vec::with_capacity(col_indices.len());
                for &ci in col_indices {
                    let col_arr = cols[ci];
                    let vals: Vec<Option<&Value>> =
                        (row_offset..end).map(|r| col_arr.get(r)).collect();
                    out.push(build_column_data_from_values(
                        &schemas[ci].logical_type,
                        &vals,
                    ));
                }
                Ok(out)
            }
            Self::ArrayOfArrays { rows, schemas } => {
                let slice = &rows[row_offset..end];
                let mut out = Vec::with_capacity(col_indices.len());
                for &ci in col_indices {
                    let vals: Vec<Option<&Value>> = slice
                        .iter()
                        .map(|r| r.as_array().and_then(|a| a.get(ci)))
                        .collect();
                    out.push(build_column_data_from_values(
                        &schemas[ci].logical_type,
                        &vals,
                    ));
                }
                Ok(out)
            }
            Self::ScalarArray { rows, schemas } => {
                let slice = &rows[row_offset..end];
                let vals: Vec<Option<&Value>> = slice.iter().map(Some).collect();
                let col = build_column_data_from_values(&schemas[0].logical_type, &vals);
                Ok((0..col_indices.len()).map(|_| col.clone()).collect())
            }
            Self::ObjectSummary { entries, .. } => {
                let slice = &entries[row_offset..end];
                let mut out = Vec::with_capacity(col_indices.len());
                for &ci in col_indices {
                    let mut builder = CompactStringBuilder::with_capacity(len, len * 24);
                    for &(k, v) in slice {
                        match ci {
                            0 => builder.push_str(k),
                            1 => builder.push_str(json_type_tag(v)),
                            2 => {
                                let sz = json_size_label(v);
                                builder.push_str(&sz);
                            }
                            _ => {
                                let prev = json_preview_string(v, 140);
                                builder.push_str(&prev);
                            }
                        }
                    }
                    out.push(builder.finish());
                }
                Ok(out)
            }
            Self::ScalarLeaf { value, .. } => {
                let mut out = Vec::with_capacity(col_indices.len());
                for &ci in col_indices {
                    let mut builder = CompactStringBuilder::with_capacity(1, 32);
                    match ci {
                        0 => builder.push_str(json_type_tag(value)),
                        _ => {
                            let disp = value_to_display_string(value);
                            builder.push_str(&disp);
                        }
                    }
                    out.push(builder.finish());
                }
                Ok(out)
            }
        }
    }
}

fn json_type_tag(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(n) => {
            if n.is_i64() {
                "int"
            } else if n.is_u64() {
                "uint"
            } else {
                "float"
            }
        }
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn json_size_label(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("{} items", a.len()),
        Value::Object(m) => format!("{} keys", m.len()),
        Value::String(s) => format!("{} chars", s.chars().count()),
        _ => "-".to_string(),
    }
}

fn json_preview_string(v: &Value, max_chars: usize) -> String {
    let raw = value_to_display_string(v);
    let mut chars = raw.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{preview}…")
    } else {
        preview
    }
}

fn classify_json_value<'a>(val: &'a Value) -> ResolvedJsonTable<'a> {
    match val {
        Value::Array(arr) if !arr.is_empty() => {
            let sample_len = arr.len().min(64);
            let non_null: Vec<&Value> = arr[..sample_len]
                .iter()
                .filter(|v| !v.is_null())
                .collect();

            if !non_null.is_empty() {
                let obj_cnt = non_null.iter().filter(|v| v.is_object()).count();
                if obj_cnt * 2 >= non_null.len() {
                    // Pattern 1: Array of Objects (Pandas orient="records")
                    let scan_n = if arr.len() <= 4096 {
                        arr.len()
                    } else {
                        SAMPLE_SCHEMA_OBJECTS
                    };
                    let mut keys = Vec::new();
                    let mut seen = HashSet::new();
                    for item in &arr[..scan_n] {
                        if let Value::Object(map) = item {
                            for k in map.keys() {
                                if seen.insert(k.clone()) {
                                    keys.push(k.clone());
                                }
                            }
                        }
                    }
                    if !keys.is_empty() {
                        let mut kinds = vec![InferredKind::Empty; keys.len()];
                        let mut samples: Vec<Vec<&Value>> = vec![Vec::new(); keys.len()];
                        for item in &arr[..scan_n] {
                            if let Value::Object(map) = item {
                                for (ci, k) in keys.iter().enumerate() {
                                    if let Some(cell) = map.get(k) {
                                        kinds[ci].observe(cell);
                                        if samples[ci].len() < 32 {
                                            samples[ci].push(cell);
                                        }
                                    }
                                }
                            }
                        }
                        let schemas = finalize_column_schemas(&keys, &kinds, &samples, None);
                        return ResolvedJsonTable::Records {
                            rows: arr.as_slice(),
                            keys,
                            schemas,
                        };
                    }
                }

                let arr_cnt = non_null.iter().filter(|v| v.is_array()).count();
                if arr_cnt * 2 >= non_null.len() {
                    // Pattern 4: Array of Arrays
                    let scan_n = arr.len().min(SAMPLE_SCHEMA_OBJECTS);
                    let width = arr[..scan_n]
                        .iter()
                        .filter_map(|v| v.as_array().map(Vec::len))
                        .max()
                        .unwrap_or(0);
                    if width > 0 {
                        let names: Vec<String> = (0..width).map(|i| format!("col_{i}")).collect();
                        let mut kinds = vec![InferredKind::Empty; width];
                        let mut samples: Vec<Vec<&Value>> = vec![Vec::new(); width];
                        for item in &arr[..scan_n] {
                            if let Value::Array(row) = item {
                                for (ci, cell) in row.iter().enumerate() {
                                    kinds[ci].observe(cell);
                                    if samples[ci].len() < 32 {
                                        samples[ci].push(cell);
                                    }
                                }
                            }
                        }
                        let schemas = finalize_column_schemas(&names, &kinds, &samples, None);
                        return ResolvedJsonTable::ArrayOfArrays {
                            rows: arr.as_slice(),
                            schemas,
                        };
                    }
                }
            }

            // Pattern 5: 1D Scalar Array
            let scan_n = arr.len().min(SAMPLE_SCHEMA_OBJECTS);
            let mut kind = InferredKind::Empty;
            let mut sample = Vec::new();
            for item in &arr[..scan_n] {
                kind.observe(item);
                if sample.len() < 32 {
                    sample.push(item);
                }
            }
            let schemas =
                finalize_column_schemas(&["value".to_string()], &[kind], &[sample], None);
            ResolvedJsonTable::ScalarArray {
                rows: arr.as_slice(),
                schemas,
            }
        }
        Value::Array(empty) => {
            let schemas = vec![ColumnSchema {
                index: 0,
                name: "value".to_string(),
                raw_type: "null".to_string(),
                logical_type: LogicalType::Null,
                role: ColumnRole::Regular,
                nullable: true,
                frozen_by_default: false,
                inferred_timestamp: None,
                stats: None,
            }];
            ResolvedJsonTable::ScalarArray {
                rows: empty.as_slice(),
                schemas,
            }
        }
        Value::Object(map) => {
            // Pattern 2: Pandas orient="split" -> {"columns": [...], "data": [[...]], "index"?: [...]}
            if let (Some(Value::Array(col_vals)), Some(Value::Array(data_rows))) =
                (map.get("columns"), map.get("data"))
            {
                let valid_split_keys = map
                    .keys()
                    .all(|k| matches!(k.as_str(), "columns" | "data" | "index"));
                let rows_look_like_arrays =
                    data_rows.is_empty() || data_rows.iter().take(16).all(Value::is_array);
                if valid_split_keys && !col_vals.is_empty() && rows_look_like_arrays {
                    let index_rows = map
                        .get("index")
                        .and_then(Value::as_array)
                        .filter(|idx| idx.len() == data_rows.len())
                        .map(Vec::as_slice);

                    let mut names = Vec::with_capacity(col_vals.len() + usize::from(index_rows.is_some()));
                    let mut roles = Vec::with_capacity(names.capacity());
                    if index_rows.is_some() {
                        names.push("index".to_string());
                        roles.push(ColumnRole::Index { level: 0 });
                    }
                    for c in col_vals {
                        names.push(value_to_display_string(c));
                        roles.push(ColumnRole::Regular);
                    }

                    let mut kinds = vec![InferredKind::Empty; names.len()];
                    let mut samples: Vec<Vec<&Value>> = vec![Vec::new(); names.len()];
                    let scan_n = data_rows.len().min(SAMPLE_SCHEMA_OBJECTS);

                    if let Some(idx_arr) = index_rows {
                        for item in &idx_arr[..scan_n] {
                            kinds[0].observe(item);
                            if samples[0].len() < 32 {
                                samples[0].push(item);
                            }
                        }
                    }
                    let offset = usize::from(index_rows.is_some());
                    for row in &data_rows[..scan_n] {
                        if let Value::Array(cells) = row {
                            for (ci, cell) in cells.iter().enumerate() {
                                let target = ci + offset;
                                if target < kinds.len() {
                                    kinds[target].observe(cell);
                                    if samples[target].len() < 32 {
                                        samples[target].push(cell);
                                    }
                                }
                            }
                        }
                    }

                    let schemas = finalize_column_schemas(&names, &kinds, &samples, Some(&roles));
                    return ResolvedJsonTable::PandasSplit {
                        data_rows: data_rows.as_slice(),
                        index_rows,
                        schemas,
                    };
                }
            }

            // Pattern 3: Columnar Dict (all values are equal-length arrays with >= 1 row and >= 2 keys,
            // OR 1 key with array of scalars/objects)
            if map.len() >= 2 && map.values().all(Value::is_array) {
                let first_len = map
                    .values()
                    .next()
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                let all_same_len = map
                    .values()
                    .all(|v| v.as_array().map_or(false, |a| a.len() == first_len));
                if first_len > 0 && all_same_len {
                    let names: Vec<String> = map.keys().cloned().collect();
                    let cols: Vec<&[Value]> = map
                        .values()
                        .map(|v| v.as_array().unwrap().as_slice())
                        .collect();
                    let scan_n = first_len.min(SAMPLE_SCHEMA_OBJECTS);
                    let mut kinds = vec![InferredKind::Empty; cols.len()];
                    let mut samples: Vec<Vec<&Value>> = vec![Vec::new(); cols.len()];
                    for (ci, col) in cols.iter().enumerate() {
                        for cell in &col[..scan_n] {
                            kinds[ci].observe(cell);
                            if samples[ci].len() < 32 {
                                samples[ci].push(cell);
                            }
                        }
                    }
                    let schemas = finalize_column_schemas(&names, &kinds, &samples, None);
                    return ResolvedJsonTable::Columnar {
                        cols,
                        row_count: first_len,
                        schemas,
                    };
                }
            }

            // Generic JSON object -> Key/Type/Size/Preview Summary Table
            let entries: Vec<(&String, &Value)> = map.iter().collect();
            let schemas = vec![
                ColumnSchema {
                    index: 0,
                    name: "key".to_string(),
                    raw_type: "string".to_string(),
                    logical_type: LogicalType::Utf8,
                    role: ColumnRole::Index { level: 0 },
                    nullable: false,
                    frozen_by_default: true,
                    inferred_timestamp: None,
                    stats: None,
                },
                ColumnSchema {
                    index: 1,
                    name: "type".to_string(),
                    raw_type: "string".to_string(),
                    logical_type: LogicalType::Utf8,
                    role: ColumnRole::Regular,
                    nullable: false,
                    frozen_by_default: false,
                    inferred_timestamp: None,
                    stats: None,
                },
                ColumnSchema {
                    index: 2,
                    name: "size".to_string(),
                    raw_type: "string".to_string(),
                    logical_type: LogicalType::Utf8,
                    role: ColumnRole::Regular,
                    nullable: false,
                    frozen_by_default: false,
                    inferred_timestamp: None,
                    stats: None,
                },
                ColumnSchema {
                    index: 3,
                    name: "preview".to_string(),
                    raw_type: "string".to_string(),
                    logical_type: LogicalType::Utf8,
                    role: ColumnRole::Regular,
                    nullable: true,
                    frozen_by_default: false,
                    inferred_timestamp: None,
                    stats: None,
                },
            ];
            ResolvedJsonTable::ObjectSummary { entries, schemas }
        }
        other => {
            let schemas = vec![
                ColumnSchema {
                    index: 0,
                    name: "type".to_string(),
                    raw_type: "string".to_string(),
                    logical_type: LogicalType::Utf8,
                    role: ColumnRole::Regular,
                    nullable: false,
                    frozen_by_default: false,
                    inferred_timestamp: None,
                    stats: None,
                },
                ColumnSchema {
                    index: 1,
                    name: "value".to_string(),
                    raw_type: json_type_tag(other).to_string(),
                    logical_type: LogicalType::Utf8,
                    role: ColumnRole::Regular,
                    nullable: true,
                    frozen_by_default: false,
                    inferred_timestamp: None,
                    stats: None,
                },
            ];
            ResolvedJsonTable::ScalarLeaf {
                value: other,
                schemas,
            }
        }
    }
}

fn build_object_tree_children(
    path: &Path,
    map: &serde_json::Map<String, Value>,
    parent_path: &str,
    depth: usize,
) -> Vec<TreeNode> {
    let mut nodes = Vec::new();
    for (k, v) in map.iter().take(MAX_TREE_CHILDREN) {
        let seg = escape_path_segment(k);
        let child_path = if parent_path == "/" {
            format!("/{seg}")
        } else {
            format!("{parent_path}/{seg}")
        };
        let id = format!("json:{}:{child_path}", path.display());
        let addr = DatasetAddress::new(path, FileFormat::Json, &child_path);

        let classified = classify_json_value(v);
        if classified.is_tabular() {
            let rows = classified.row_count();
            let cols = classified.schemas().len();
            nodes.push(TreeNode {
                id,
                name: k.clone(),
                kind: TreeNodeKind::Dataset {
                    address: addr,
                    shape: vec![rows, cols],
                    dtype_summary: classified.layout_label().to_string(),
                },
                expandable: false,
                badge: Some(format!("[{rows}×{cols}]")),
                children: None,
            });
        } else if let Value::Object(sub_map) = v {
            let children = if depth < MAX_TREE_DEPTH && !sub_map.is_empty() {
                Some(build_object_tree_children(path, sub_map, &child_path, depth + 1))
            } else {
                None
            };
            let expandable = children.as_ref().map_or(false, |c| !c.is_empty());
            nodes.push(TreeNode {
                id,
                name: k.clone(),
                kind: TreeNodeKind::Group {
                    address: addr,
                    child_count: Some(sub_map.len()),
                },
                expandable,
                badge: Some(format!("{{{} keys}}", sub_map.len())),
                children,
            });
        } else {
            nodes.push(TreeNode {
                id,
                name: k.clone(),
                kind: TreeNodeKind::ScalarPreview {
                    address: addr,
                    dtype_summary: json_type_tag(v).to_string(),
                    value_preview: json_preview_string(v, 48),
                },
                expandable: false,
                badge: Some(json_type_tag(v).to_string()),
                children: None,
            });
        }
    }
    nodes
}

impl DataSource for JsonEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Json
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let cached = self.load_or_refresh(path)?;
        let stem = qpeek_core::clean_file_stem(path).to_string();

        match &cached.payload {
            CachedJsonPayload::Lines(lines) => {
                let rows = lines.index.effective_total_records();
                let cols = lines.schemas.len();
                let node = TreeNode {
                    id: format!("json:{}:/", path.display()),
                    name: stem,
                    kind: TreeNodeKind::Dataset {
                        address: DatasetAddress::new(path, FileFormat::Json, "/"),
                        shape: vec![rows, cols],
                        dtype_summary: "JSONL Table".to_string(),
                    },
                    expandable: false,
                    badge: Some(format!("[{rows}×{cols}]")),
                    children: None,
                };
                Ok((cached.stamp, vec![node]))
            }
            CachedJsonPayload::Document(doc) => {
                let root_table = classify_json_value(&doc.root);
                if root_table.is_tabular() {
                    let rows = root_table.row_count();
                    let cols = root_table.schemas().len();
                    let node = TreeNode {
                        id: format!("json:{}:/", path.display()),
                        name: stem,
                        kind: TreeNodeKind::Dataset {
                            address: DatasetAddress::new(path, FileFormat::Json, "/"),
                            shape: vec![rows, cols],
                            dtype_summary: root_table.layout_label().to_string(),
                        },
                        expandable: false,
                        badge: Some(format!("[{rows}×{cols}]")),
                        children: None,
                    };
                    Ok((cached.stamp, vec![node]))
                } else if let Value::Object(map) = &doc.root {
                    let children = build_object_tree_children(path, map, "/", 0);
                    Ok((cached.stamp, children))
                } else {
                    let node = TreeNode {
                        id: format!("json:{}:/", path.display()),
                        name: stem,
                        kind: TreeNodeKind::ScalarPreview {
                            address: DatasetAddress::new(path, FileFormat::Json, "/"),
                            dtype_summary: json_type_tag(&doc.root).to_string(),
                            value_preview: json_preview_string(&doc.root, 64),
                        },
                        expandable: false,
                        badge: Some(json_type_tag(&doc.root).to_string()),
                        children: None,
                    };
                    Ok((cached.stamp, vec![node]))
                }
            }
        }
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let cached = self.load_or_refresh(&address.file_path)?;
        let comp_suffix = match cached.compression {
            CompressionKind::None => "",
            CompressionKind::Gzip => " · gzip",
            CompressionKind::Zstd => " · zstd",
        };

        match &cached.payload {
            CachedJsonPayload::Lines(lines) => {
                let row_count = lines.index.effective_total_records();
                let col_count = lines.schemas.len();
                let idx_suffix = if lines.index.is_partial {
                    " · indexing…"
                } else {
                    ""
                };
                let layout_str = match &lines.layout {
                    JsonLinesLayout::ObjectKeys(_) => "JSON Lines (Objects)",
                    JsonLinesLayout::ArrayPositional => "JSON Lines (Arrays)",
                    JsonLinesLayout::SingleValue => "JSON Lines (Values)",
                };
                let attributes = vec![
                    KeyValueAttr {
                        key: "json_mode".to_string(),
                        dtype: "string".to_string(),
                        value: layout_str.to_string(),
                    },
                    KeyValueAttr {
                        key: "indexed_checkpoints".to_string(),
                        dtype: "int".to_string(),
                        value: lines.index.checkpoints.len().to_string(),
                    },
                ];
                Ok(DatasetMeta {
                    address: address.clone(),
                    file_stamp: cached.stamp,
                    row_count,
                    col_count,
                    raw_shape: vec![row_count, col_count],
                    columns: lines.schemas.clone(),
                    attributes,
                    storage_summary: Some(format!(
                        "{layout_str} · Sparse Index{comp_suffix}{idx_suffix}"
                    )),
                    csv_info: None,
                })
            }
            CachedJsonPayload::Document(doc) => {
                let target = resolve_json_path(&doc.root, &address.internal_path)?;
                let table = classify_json_value(target);
                let row_count = table.row_count();
                let schemas = table.schemas().to_vec();
                let col_count = schemas.len();
                let layout = table.layout_label();

                let attributes = vec![
                    KeyValueAttr {
                        key: "json_path".to_string(),
                        dtype: "string".to_string(),
                        value: address.internal_path.clone(),
                    },
                    KeyValueAttr {
                        key: "json_layout".to_string(),
                        dtype: "string".to_string(),
                        value: layout.to_string(),
                    },
                ];

                Ok(DatasetMeta {
                    address: address.clone(),
                    file_stamp: cached.stamp,
                    row_count,
                    col_count,
                    raw_shape: vec![row_count, col_count],
                    columns: schemas,
                    attributes,
                    storage_summary: Some(format!("{layout}{comp_suffix}")),
                    csv_info: None,
                })
            }
        }
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let mut cached = self.load_or_refresh(&req.address.file_path)?;
        if let CachedJsonPayload::Lines(lines) = &cached.payload {
            if lines.index.is_partial
                && req.row_offset.saturating_add(req.row_limit) > lines.index.total_records
            {
                let _ = self.finalize_background_index(&req.address);
                cached = self.load_or_refresh(&req.address.file_path)?;
            }
        }

        match &cached.payload {
            CachedJsonPayload::Lines(lines) => {
                let total_rows = lines.index.effective_total_records();
                let col_indices = match &req.col_indices {
                    Some(c) => c.clone(),
                    None => (0..lines.schemas.len()).collect(),
                };
                for &ci in &col_indices {
                    if ci >= lines.schemas.len() {
                        return Err(QpeekError::InvalidSlice(format!(
                            "column index {ci} out of bounds (total {})",
                            lines.schemas.len()
                        )));
                    }
                }
                if total_rows == 0
                    || req.row_offset >= total_rows
                    || req.row_limit == 0
                    || col_indices.is_empty()
                {
                    let empty = (0..col_indices.len())
                        .map(|_| ColumnData::Nulls(0))
                        .collect();
                    return Ok(TableSlice {
                        address: req.address.clone(),
                        file_stamp: cached.stamp,
                        row_offset: req.row_offset,
                        row_count: 0,
                        total_rows,
                        col_indices,
                        columns: empty,
                    });
                }

                let clamped = req.row_limit.min(total_rows.saturating_sub(req.row_offset));
                let raw_lines = lines.read_lines(req.row_offset, clamped)?;
                let columns =
                    parse_jsonl_rows_to_columns(&raw_lines, &lines.layout, &lines.schemas, &col_indices);
                let row_count = columns.first().map_or(0, ColumnData::len);

                Ok(TableSlice {
                    address: req.address.clone(),
                    file_stamp: cached.stamp,
                    row_offset: req.row_offset,
                    row_count,
                    total_rows,
                    col_indices,
                    columns,
                })
            }
            CachedJsonPayload::Document(doc) => {
                let target = resolve_json_path(&doc.root, &req.address.internal_path)?;
                let table = classify_json_value(target);
                let total_rows = table.row_count();
                let col_indices = match &req.col_indices {
                    Some(c) => c.clone(),
                    None => (0..table.schemas().len()).collect(),
                };
                let columns = table.read_slice(req.row_offset, req.row_limit, &col_indices)?;
                let row_count = columns.first().map_or(0, ColumnData::len);

                Ok(TableSlice {
                    address: req.address.clone(),
                    file_stamp: cached.stamp,
                    row_offset: req.row_offset,
                    row_count,
                    total_rows,
                    col_indices,
                    columns,
                })
            }
        }
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        if let Ok(cached) = self.load_or_refresh(&req.address.file_path) {
            if let CachedJsonPayload::Lines(lines) = &cached.payload {
                if lines.index.is_partial {
                    let _ = self.finalize_background_index(&req.address);
                }
            }
        }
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
                        let name = meta
                            .columns
                            .get(col_idx)
                            .map(|c| c.name.clone())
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
                let mut scanned = 0usize;
                let mut cursor = req.row_start;
                while cursor < end {
                    let chunk = (end - cursor).min(CHART_SCAN_CHUNK_ROWS);
                    let slice = self.read_table_slice(&SliceRequest {
                        address: req.address.clone(),
                        row_offset: cursor,
                        row_limit: chunk,
                        col_indices: Some(requested.clone()),
                    })?;
                    let n = slice.row_count;
                    if n == 0 {
                        break;
                    }
                    let x_vals = has_x.then(|| slice.columns[0].to_f64_vec());
                    let y_slice = if has_x {
                        &slice.columns[1..]
                    } else {
                        &slice.columns[..]
                    };
                    for (s_idx, col) in y_slice.iter().enumerate() {
                        let ys = col.to_f64_vec();
                        let ds = &mut downsamplers[s_idx].1;
                        for (i, &y) in ys.iter().enumerate() {
                            let xv = x_vals.as_ref().and_then(|v| v.get(i).copied());
                            ds.push(scanned + i, xv, y);
                        }
                    }
                    scanned += n;
                    cursor += n;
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
                let mut cursor = req.row_start;
                while cursor < end {
                    let chunk = (end - cursor).min(CHART_SCAN_CHUNK_ROWS);
                    let slice = self.read_table_slice(&SliceRequest {
                        address: req.address.clone(),
                        row_offset: cursor,
                        row_limit: chunk,
                        col_indices: Some(requested.clone()),
                    })?;
                    let n = slice.row_count;
                    if n == 0 {
                        break;
                    }
                    let opens = slice.columns[0].to_f64_vec();
                    let highs = slice.columns[1].to_f64_vec();
                    let lows = slice.columns[2].to_f64_vec();
                    let closes = slice.columns[3].to_f64_vec();
                    let times = time_pos.map(|p| slice.columns[p].to_opt_i64_vec());
                    let vols = vol_pos.map(|p| slice.columns[p].to_f64_vec());

                    let m = opens
                        .len()
                        .min(highs.len())
                        .min(lows.len())
                        .min(closes.len());
                    for i in 0..m {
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
                    cursor += n;
                }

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

    fn finalize_background_index(
        &self,
        address: &DatasetAddress,
    ) -> QpeekResult<Option<(usize, FileStamp, Option<String>)>> {
        let existing = {
            let guard = self.cache.lock().unwrap();
            guard.get(&address.file_path).cloned()
        };
        let Some(cached) = existing else {
            return Ok(None);
        };
        let CachedJsonPayload::Lines(lines) = &cached.payload else {
            return Ok(None);
        };
        if !lines.index.is_partial {
            return Ok(None);
        }
        let JsonBacking::File(ref file_path) = lines.backing else {
            return Ok(None);
        };
        let cur_stamp = FileStamp::capture(file_path)?;
        if cur_stamp != cached.stamp {
            evict_file_leases(Some(file_path));
        }
        let full_index = lines.index.refresh_from_file(file_path)?;
        let exact_rows = full_index.total_records;
        let comp_suffix = match cached.compression {
            CompressionKind::None => "",
            CompressionKind::Gzip => " · gzip",
            CompressionKind::Zstd => " · zstd",
        };
        let layout_str = match &lines.layout {
            JsonLinesLayout::ObjectKeys(_) => "JSON Lines (Objects)",
            JsonLinesLayout::ArrayPositional => "JSON Lines (Arrays)",
            JsonLinesLayout::SingleValue => "JSON Lines (Values)",
        };
        let summary = Some(format!("{layout_str} · Sparse Index{comp_suffix}"));
        let updated = Arc::new(CachedJson {
            stamp: cur_stamp,
            compression: cached.compression,
            payload: CachedJsonPayload::Lines(JsonLinesData {
                backing: JsonBacking::File(file_path.clone()),
                index: full_index,
                layout: lines.layout.clone(),
                schemas: lines.schemas.clone(),
            }),
        });
        {
            let mut cache = self.cache.lock().unwrap();
            if !cache
                .get(file_path)
                .is_some_and(|cur| Arc::ptr_eq(cur, &cached))
            {
                return Ok(None);
            }
            let mut lru = self.lru.lock().unwrap();
            lru.retain(|k| k != file_path);
            lru.push(file_path.clone());
            let approx = updated.approx_ram_bytes();
            cache.insert(file_path.clone(), updated);
            global_cache_record(FileFormat::Json, file_path, approx);
        }
        Ok(Some((exact_rows, cur_stamp, summary)))
    }

    fn invalidate_cache(&self, path: Option<&Path>) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        match path {
            Some(p) => {
                cache.remove(p);
                lru.retain(|k| k != p);
                global_cache_remove(FileFormat::Json, Some(p));
            }
            None => {
                cache.clear();
                lru.clear();
                global_cache_remove(FileFormat::Json, None);
            }
        }
    }

    fn invalidate_cache_prefix(&self, dir_prefix: &Path) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        let victims: Vec<PathBuf> = cache
            .keys()
            .filter(|k| k.starts_with(dir_prefix))
            .cloned()
            .collect();
        for v in victims {
            cache.remove(&v);
            lru.retain(|k| k != &v);
            global_cache_remove(FileFormat::Json, Some(&v));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qpeek_core::{CellRef, TimestampEncoding};
    use std::fs::{self, File};
    use std::io::Write;

    #[test]
    fn reads_tabular_records_pandas_split_columnar_and_nested_tree_json() {
        let dir = tempfile::tempdir().unwrap();
        let engine = JsonEngine::new();

        // 1. Array of objects (records)
        let records_path = dir.path().join("bars.json");
        fs::write(
            &records_path,
            r#"[
                {"ts": 1700000000000, "symbol": "IF2612", "open": 3500.0, "high": 3510.0, "low": 3495.0, "close": 3505.5},
                {"ts": 1700000060000, "symbol": "IF2612", "open": 3505.5, "high": 3515.0, "low": 3502.0, "close": 3512.0}
            ]"#,
        )
        .unwrap();

        let (_, nodes) = engine.inspect_file_tree(&records_path).unwrap();
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].badge.as_deref(), Some("[2×6]"));

        let addr = DatasetAddress::new(&records_path, FileFormat::Json, "/");
        let meta = engine.inspect_dataset_meta(&addr).unwrap();
        assert_eq!(meta.row_count, 2);
        assert_eq!(meta.col_count, 6);
        assert_eq!(
            meta.columns[0].inferred_timestamp,
            Some(TimestampEncoding::EpochMillis)
        );
        assert!(meta.columns[1].frozen_by_default);

        let slice = engine
            .read_table_slice(&SliceRequest {
                address: addr.clone(),
                row_offset: 0,
                row_limit: 10,
                col_indices: Some(vec![1, 5]),
            })
            .unwrap();
        assert_eq!(slice.row_count, 2);
        assert_eq!(slice.columns[0].cell_at(0), CellRef::Str("IF2612"));
        assert_eq!(slice.columns[1].cell_at(1), CellRef::Float64(3512.0));

        // 2. Pandas orient="split"
        let split_path = dir.path().join("split.json");
        fs::write(
            &split_path,
            r#"{"columns":["px","vol"],"index":["09:30","09:31"],"data":[[100.5,12],[101.25,20]]}"#,
        )
        .unwrap();
        let split_addr = DatasetAddress::new(&split_path, FileFormat::Json, "/");
        let split_meta = engine.inspect_dataset_meta(&split_addr).unwrap();
        assert_eq!(split_meta.row_count, 2);
        assert_eq!(split_meta.col_count, 3);
        assert_eq!(split_meta.columns[0].role, ColumnRole::Index { level: 0 });
        assert_eq!(split_meta.columns[1].name, "px");

        // 3. Nested JSON document with child dataset & config group
        let nested_path = dir.path().join("strategy_report.json");
        fs::write(
            &nested_path,
            r#"{
                "strategy": "alpha_v3",
                "params": {"lookback": 20, "leverage": 2.5},
                "trades": [
                    {"id": 1, "pnl": 120.5},
                    {"id": 2, "pnl": -45.0},
                    {"id": 3, "pnl": 310.0}
                ]
            }"#,
        )
        .unwrap();
        let (_, tree) = engine.inspect_file_tree(&nested_path).unwrap();
        assert_eq!(tree.len(), 3);
        let trades_addr = DatasetAddress::new(&nested_path, FileFormat::Json, "/trades");
        let trades_meta = engine.inspect_dataset_meta(&trades_addr).unwrap();
        assert_eq!(trades_meta.row_count, 3);
        assert_eq!(trades_meta.col_count, 2);

        let root_summary = engine
            .read_table_slice(&SliceRequest {
                address: DatasetAddress::new(&nested_path, FileFormat::Json, "/"),
                row_offset: 0,
                row_limit: 10,
                col_indices: None,
            })
            .unwrap();
        assert_eq!(root_summary.row_count, 3);
        assert_eq!(root_summary.columns.len(), 4);
    }

    #[test]
    fn reads_jsonl_sparse_indexed_streaming_chart_and_hot_reload_and_gz() {
        let dir = tempfile::tempdir().unwrap();
        let engine = JsonEngine::new();

        let jsonl_path = dir.path().join("ticks.jsonl");
        let mut content = String::new();
        for i in 0..80 {
            content.push_str(&format!(
                "{{\"ts\":{},\"open\":{:.1},\"high\":{:.1},\"low\":{:.1},\"close\":{:.1},\"vol\":{}}}\n",
                1_700_000_000_000i64 + i * 1000,
                100.0 + i as f64,
                102.0 + i as f64,
                99.0 + i as f64,
                101.0 + i as f64,
                (i + 1) * 10
            ));
        }
        fs::write(&jsonl_path, &content).unwrap();

        let addr = DatasetAddress::new(&jsonl_path, FileFormat::Json, "/");
        let meta = engine.inspect_dataset_meta(&addr).unwrap();
        assert_eq!(meta.row_count, 80);
        assert_eq!(meta.col_count, 6);
        assert!(meta
            .storage_summary
            .as_deref()
            .unwrap()
            .contains("Sparse Index"));

        let slice = engine
            .read_table_slice(&SliceRequest {
                address: addr.clone(),
                row_offset: 50,
                row_limit: 10,
                col_indices: Some(vec![4, 5]),
            })
            .unwrap();
        assert_eq!(slice.row_count, 10);
        assert_eq!(slice.columns[0].cell_at(0), CellRef::Float64(151.0));
        assert_eq!(slice.columns[1].cell_at(9), CellRef::Int64(600));

        // Incremental append hot reload (Zero-Hold Handle!)
        {
            let mut f = fs::OpenOptions::new().append(true).open(&jsonl_path).unwrap();
            writeln!(
                f,
                "{{\"ts\":1700000080000,\"open\":180.0,\"high\":182.0,\"low\":179.0,\"close\":181.0,\"vol\":810}}"
            )
            .unwrap();
        }
        let refreshed_meta = engine.inspect_dataset_meta(&addr).unwrap();
        assert_eq!(refreshed_meta.row_count, 81);

        // Streaming Line chart
        let line = engine
            .read_chart_series(&ChartSeriesRequest {
                address: addr.clone(),
                row_start: 0,
                row_end: None,
                target_buckets: 20,
                kind: ChartSeriesKind::Line {
                    x_col: Some(0),
                    y_cols: vec![4],
                },
            })
            .unwrap();
        match line {
            ChartDataResult::Lines {
                total_rows_scanned,
                series,
                ..
            } => {
                assert_eq!(total_rows_scanned, 81);
                assert_eq!(series.len(), 1);
                assert!(!series[0].1.is_empty());
            }
            _ => panic!("expected lines"),
        }

        // Outer .jsonl.gz compressed file
        let gz_path = dir.path().join("ticks.jsonl.gz");
        {
            let f = File::create(&gz_path).unwrap();
            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            enc.write_all(content.as_bytes()).unwrap();
            enc.finish().unwrap();
        }
        let gz_addr = DatasetAddress::new(&gz_path, FileFormat::Json, "/");
        let gz_meta = engine.inspect_dataset_meta(&gz_addr).unwrap();
        assert_eq!(gz_meta.row_count, 80);
        assert!(gz_meta.storage_summary.as_deref().unwrap().contains("gzip"));
    }
}
