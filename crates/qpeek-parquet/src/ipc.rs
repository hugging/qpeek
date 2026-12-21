use std::collections::{HashMap, VecDeque};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_ipc::reader::{read_footer_length, FileReaderBuilder, StreamReader};
use arrow_ipc::{root_as_footer, root_as_message, CompressionType, MessageHeader, MetadataVersion};
use arrow_schema::SchemaRef;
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

const ARROW_MAGIC: &[u8; 6] = b"ARROW1";
const FEATHER_V1_MAGIC: &[u8; 4] = b"FEA1";
const CONTINUATION_MARKER: [u8; 4] = [0xff, 0xff, 0xff, 0xff];

const MAX_CACHED_ARROW_ENTRIES: usize = 16;
const MAX_CACHED_ARROW_BYTES: usize = 256 * 1024 * 1024;
/// Maximum size of a single decoded `RecordBatch` retained in the hot scroll window cache (`32 MiB`).
const MAX_HOT_BATCH_WINDOW_BYTES: usize = 32 * 1024 * 1024;
const CHART_SUBBATCH_MAX_ROWS: usize = 8_192;
const TAIL_PREFETCH_BYTES: usize = 256 * 1024;
const MAX_EAGER_TS_SAMPLE_COLS: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrowContainerKind {
    /// Random-access Arrow IPC File / Feather v2 (`ARROW1` header + footer).
    File,
    /// Sequential Arrow IPC Stream (`.arrows` / streaming `.ipc`).
    Stream,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IpcCodecSummary {
    Uncompressed,
    Lz4Frame,
    Zstd,
    Mixed,
}

impl IpcCodecSummary {
    fn merge(self, next: Option<CompressionType>) -> Self {
        let incoming = match next {
            None => Self::Uncompressed,
            Some(c) if c == CompressionType::LZ4_FRAME => Self::Lz4Frame,
            Some(c) if c == CompressionType::ZSTD => Self::Zstd,
            Some(_) => Self::Mixed,
        };
        if self == incoming {
            self
        } else {
            Self::Mixed
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Uncompressed => "Uncompressed",
            Self::Lz4Frame => "LZ4",
            Self::Zstd => "ZSTD",
            Self::Mixed => "Mixed",
        }
    }
}

#[derive(Debug, Clone)]
struct BatchSpan {
    index: usize,
    start_row: usize,
    num_rows: usize,
    /// Exact byte offset of this `RecordBatch` message in an IPC `.arrows` stream (enables `O(1)` seek!).
    stream_offset: Option<u64>,
}

enum ArrowBacking {
    /// Uncompressed file on disk: zero-hold handle (with 250ms SMB micro-lease during bursts).
    File(PathBuf),
    /// Decompressed bytes in memory for `.arrow.gz` / `.feather.zst` / `.ipc.gz`.
    Memory(Arc<Vec<u8>>),
}

/// Small 2-slot hot cache of recently decompressed projected `RecordBatch`es inside one Arrow file,
/// eliminating 20× repeated decompression when scrolling 512-row pages inside a 65k/1M-row ZSTD batch.
#[derive(Clone)]
struct DecodedBatchSlot {
    batch_index: usize,
    projected_cols: Vec<usize>,
    batch: RecordBatch,
}

struct CachedArrowIndex {
    stamp: FileStamp,
    outer_compression: CompressionKind,
    container: ArrowContainerKind,
    ipc_version: Option<MetadataVersion>,
    codec: IpcCodecSummary,
    schema: SchemaRef,
    custom_metadata: HashMap<String, String>,
    batches: Vec<BatchSpan>,
    /// Schema + any DictionaryBatch messages needed as prefix to `O(1)`-seek any `RecordBatch` in an `.arrows` stream!
    stream_prefix_bytes: Vec<u8>,
    total_rows: usize,
    backing: ArrowBacking,
    inferred_ts_cache: Mutex<Option<HashMap<usize, TimestampEncoding>>>,
    hot_batches: Mutex<VecDeque<DecodedBatchSlot>>,
}

impl CachedArrowIndex {
    fn approx_ram_bytes(&self) -> usize {
        let mem = match &self.backing {
            ArrowBacking::File(_) => 0,
            ArrowBacking::Memory(b) => b.len(),
        };
        let hot_bytes: usize = self
            .hot_batches
            .lock()
            .map(|hb| hb.iter().map(|s| s.batch.get_array_memory_size()).sum())
            .unwrap_or(0);
        mem + self.stream_prefix_bytes.len()
            + self.batches.len() * std::mem::size_of::<BatchSpan>()
            + hot_bytes
            + 1024
    }

    fn format_version_label(&self) -> &'static str {
        match self.ipc_version {
            Some(v) if v == MetadataVersion::V1 => "V1",
            Some(v) if v == MetadataVersion::V2 => "V2",
            Some(v) if v == MetadataVersion::V3 => "V3",
            Some(v) if v == MetadataVersion::V4 => "V4",
            Some(v) if v == MetadataVersion::V5 => "V5",
            _ => "IPC",
        }
    }

    fn storage_summary(&self) -> String {
        let kind = match self.container {
            ArrowContainerKind::File => "Arrow IPC File (Feather v2)",
            ArrowContainerKind::Stream => "Arrow IPC Stream",
        };
        let mut parts = vec![
            kind.to_string(),
            format!("{} batches", self.batches.len()),
            self.codec.label().to_string(),
            self.format_version_label().to_string(),
        ];
        match self.outer_compression {
            CompressionKind::None => {}
            CompressionKind::Gzip => parts.push("gzip".to_string()),
            CompressionKind::Zstd => parts.push("zstd".to_string()),
        }
        parts.join(" · ")
    }
}

#[derive(Default)]
struct ArrowLruState {
    entries: HashMap<PathBuf, Arc<CachedArrowIndex>>,
    order: VecDeque<PathBuf>,
}

/// Pure-Rust Apache Arrow IPC / Feather v2 engine (`arrow-ipc` + `arrow-array`).
pub struct ArrowEngine {
    state: Mutex<ArrowLruState>,
}

impl Default for ArrowEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ArrowEngine {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ArrowLruState::default()),
        }
    }

    fn load_or_refresh(&self, path: &Path) -> QpeekResult<Arc<CachedArrowIndex>> {
        let current_stamp = FileStamp::capture(path)?;
        let mut stale = false;
        if let Ok(mut st) = self.state.lock() {
            if let Some(cached) = st.entries.get(path).cloned() {
                if cached.stamp == current_stamp {
                    st.order.retain(|k| k != path);
                    st.order.push_back(path.to_path_buf());
                    global_cache_touch(FileFormat::Arrow, path);
                    return Ok(cached);
                }
                stale = true;
            }
        }
        if stale {
            evict_file_leases(Some(path));
        }

        let built = Arc::new(build_arrow_index(path, current_stamp)?);
        self.put_cache(path.to_path_buf(), built.clone());
        Ok(built)
    }

    fn put_cache(&self, key: PathBuf, value: Arc<CachedArrowIndex>) {
        let incoming = value.approx_ram_bytes();
        if let Ok(mut st) = self.state.lock() {
            st.order.retain(|k| k != &key);
            st.entries.remove(&key);

            let mut total_bytes: usize = st.entries.values().map(|v| v.approx_ram_bytes()).sum();
            while !st.order.is_empty()
                && (st.order.len() >= MAX_CACHED_ARROW_ENTRIES
                    || total_bytes.saturating_add(incoming) > MAX_CACHED_ARROW_BYTES)
            {
                if let Some(evict) = st.order.pop_front() {
                    if let Some(old) = st.entries.remove(&evict) {
                        total_bytes = total_bytes.saturating_sub(old.approx_ram_bytes());
                        global_cache_remove(FileFormat::Arrow, Some(&evict));
                    }
                }
            }
            st.order.push_back(key.clone());
            st.entries.insert(key.clone(), value);
        }
        global_cache_record(FileFormat::Arrow, &key, incoming);
    }
}

fn read_exact_at<R: Read + Seek>(reader: &mut R, offset: u64, len: usize) -> std::io::Result<Vec<u8>> {
    reader.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

fn strip_ipc_message_prefix(meta_buf: &[u8]) -> &[u8] {
    if meta_buf.len() >= 8 && meta_buf[..4] == CONTINUATION_MARKER {
        let len = i32::from_le_bytes(meta_buf[4..8].try_into().unwrap()).max(0) as usize;
        let end = (8 + len).min(meta_buf.len());
        &meta_buf[8..end]
    } else if meta_buf.len() >= 4 {
        let len = i32::from_le_bytes(meta_buf[..4].try_into().unwrap()).max(0) as usize;
        let end = (4 + len).min(meta_buf.len());
        &meta_buf[4..end]
    } else {
        meta_buf
    }
}

fn inspect_ipc_file_metadata<R: Read + Seek>(
    reader: &mut R,
    total_len: u64,
) -> QpeekResult<(
    Option<MetadataVersion>,
    IpcCodecSummary,
    SchemaRef,
    HashMap<String, String>,
    Vec<BatchSpan>,
    usize,
)> {
    if total_len < 16 {
        return Err(QpeekError::engine(
            "Arrow",
            "File too small to be a valid Arrow IPC File",
        ));
    }

    // Single SMB-friendly tail prefetch (256 KB) captures both the 10-byte trailer and 99% of IPC footers!
    let tail_size = total_len.min(TAIL_PREFETCH_BYTES as u64) as usize;
    let tail_start = total_len - tail_size as u64;
    let tail_buf = read_exact_at(reader, tail_start, tail_size)
        .map_err(|e| QpeekError::engine("Arrow", format!("Failed to read IPC tail buffer: {e}")))?;

    let trailer_arr: [u8; 10] = tail_buf[tail_size - 10..tail_size].try_into().unwrap();
    let footer_len = read_footer_length(trailer_arr)
        .map_err(|e| QpeekError::engine("Arrow", format!("Invalid IPC footer length: {e}")))?;

    if (footer_len as u64) + 10 > total_len {
        return Err(QpeekError::engine(
            "Arrow",
            format!("Corrupt Arrow IPC footer length ({footer_len} bytes)"),
        ));
    }

    let footer_start = total_len - 10 - footer_len as u64;
    let owned_footer;
    let footer_bytes: &[u8] = if footer_start >= tail_start {
        let rel = (footer_start - tail_start) as usize;
        &tail_buf[rel..rel + footer_len]
    } else {
        owned_footer = read_exact_at(reader, footer_start, footer_len)
            .map_err(|e| QpeekError::engine("Arrow", format!("Failed to read IPC footer: {e}")))?;
        &owned_footer
    };

    let footer = root_as_footer(footer_bytes)
        .map_err(|e| QpeekError::engine("Arrow", format!("Invalid FlatBuffer IPC footer: {e}")))?;
    let ipc_version = Some(footer.version());

    // Parse Schema & custom_metadata directly from the already-in-memory Footer FlatBuffer
    // (zero extra disk reads, and preserves all columns instead of projecting empty!).
    let mut custom_metadata = HashMap::new();
    if let Some(kvs) = footer.custom_metadata() {
        for kv in kvs.iter() {
            if let Some(k) = kv.key() {
                custom_metadata.insert(k.to_string(), kv.value().unwrap_or("").to_string());
            }
        }
    }

    let fb_schema = footer.schema().ok_or_else(|| {
        QpeekError::engine("Arrow", "Missing Schema table in Arrow IPC Footer")
    })?;
    let schema: SchemaRef = Arc::new(arrow_ipc::convert::fb_to_schema(fb_schema));

    // Inspect each RecordBatch's FlatBuffer metadata block WITHOUT reading/decompressing body buffers,
    // coalescing reads that fall inside a rolling 256 KB window (and reusing `tail_buf` when at tail).
    let mut batches = Vec::new();
    let mut cursor_row = 0usize;
    let mut codec: Option<IpcCodecSummary> = None;
    let mut window_start: u64 = 0;
    let mut window_buf: Vec<u8> = Vec::new();

    if let Some(blocks) = footer.recordBatches() {
        batches.reserve(blocks.len());
        for (idx, block) in blocks.iter().enumerate() {
            let offset = block.offset();
            let meta_len = block.metaDataLength();
            if offset < 0 || meta_len <= 0 {
                return Err(QpeekError::engine(
                    "Arrow",
                    format!("Invalid RecordBatch #{idx} block descriptor in IPC footer"),
                ));
            }
            let off_u64 = offset as u64;
            let len_usize = meta_len as usize;
            let end_u64 = off_u64.saturating_add(len_usize as u64);
            if end_u64 > total_len {
                return Err(QpeekError::engine(
                    "Arrow",
                    format!("RecordBatch #{idx} metadata extends past EOF"),
                ));
            }

            let single_buf;
            let meta_slice: &[u8] = if off_u64 >= tail_start && end_u64 <= total_len {
                let rel = (off_u64 - tail_start) as usize;
                &tail_buf[rel..rel + len_usize]
            } else if !window_buf.is_empty()
                && off_u64 >= window_start
                && end_u64 <= window_start + window_buf.len() as u64
            {
                let rel = (off_u64 - window_start) as usize;
                &window_buf[rel..rel + len_usize]
            } else if len_usize <= 64 * 1024 {
                let fetch_len = (total_len - off_u64)
                    .min(256 * 1024)
                    .max(len_usize as u64) as usize;
                window_buf = read_exact_at(reader, off_u64, fetch_len).map_err(|e| {
                    QpeekError::engine(
                        "Arrow",
                        format!("Failed to read RecordBatch #{idx} metadata: {e}"),
                    )
                })?;
                window_start = off_u64;
                &window_buf[..len_usize]
            } else {
                single_buf = read_exact_at(reader, off_u64, len_usize).map_err(|e| {
                    QpeekError::engine(
                        "Arrow",
                        format!("Failed to read RecordBatch #{idx} metadata: {e}"),
                    )
                })?;
                &single_buf
            };

            let fb_slice = strip_ipc_message_prefix(meta_slice);
            let msg = root_as_message(fb_slice).map_err(|e| {
                QpeekError::engine(
                    "Arrow",
                    format!("Corrupt FlatBuffer header on RecordBatch #{idx}: {e}"),
                )
            })?;

            if msg.header_type() != MessageHeader::RecordBatch {
                return Err(QpeekError::engine(
                    "Arrow",
                    format!(
                        "Expected RecordBatch header on block #{idx}, got {:?}",
                        msg.header_type()
                    ),
                ));
            }
            let rb = msg.header_as_record_batch().ok_or_else(|| {
                QpeekError::engine("Arrow", format!("Missing RecordBatch table on block #{idx}"))
            })?;

            let num_rows = rb.length().max(0) as usize;
            let comp = rb.compression().map(|c| c.codec());
            codec = Some(match codec {
                None => match comp {
                    None => IpcCodecSummary::Uncompressed,
                    Some(c) if c == CompressionType::LZ4_FRAME => IpcCodecSummary::Lz4Frame,
                    Some(c) if c == CompressionType::ZSTD => IpcCodecSummary::Zstd,
                    Some(_) => IpcCodecSummary::Mixed,
                },
                Some(prev) => prev.merge(comp),
            });
            batches.push(BatchSpan {
                index: idx,
                start_row: cursor_row,
                num_rows,
                stream_offset: None,
            });
            cursor_row = cursor_row.saturating_add(num_rows);
        }
    }

    Ok((
        ipc_version,
        codec.unwrap_or(IpcCodecSummary::Uncompressed),
        schema,
        custom_metadata,
        batches,
        cursor_row,
    ))
}

fn inspect_ipc_stream_metadata<R: Read + Seek>(
    reader: &mut R,
    total_len: u64,
) -> QpeekResult<(
    Option<MetadataVersion>,
    IpcCodecSummary,
    SchemaRef,
    HashMap<String, String>,
    Vec<BatchSpan>,
    Vec<u8>,
    usize,
)> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| QpeekError::engine("Arrow", format!("Seek failed: {e}")))?;
    let stream_reader = StreamReader::try_new_buffered(&mut *reader, None)
        .map_err(|e| QpeekError::engine("Arrow", format!("Failed to open Arrow IPC Stream: {e}")))?;
    let schema = stream_reader.schema();
    drop(stream_reader);

    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| QpeekError::engine("Arrow", format!("Seek failed: {e}")))?;
    let mut buf_reader = BufReader::with_capacity(512 * 1024, &mut *reader);

    let mut pos = 0u64;
    let mut batches = Vec::new();
    let mut stream_prefix_bytes: Vec<u8> = Vec::new();
    let mut can_direct_seek = true;
    let mut batch_idx = 0usize;
    let mut cursor_row = 0usize;
    let mut ipc_version: Option<MetadataVersion> = None;
    let mut codec: Option<IpcCodecSummary> = None;
    let mut scan_ok = true;

    while pos + 4 <= total_len {
        let msg_start_offset = pos;
        let mut word = [0u8; 4];
        if buf_reader.read_exact(&mut word).is_err() {
            scan_ok = false;
            break;
        }
        pos += 4;

        let mut raw_header_prefix = Vec::with_capacity(8);
        raw_header_prefix.extend_from_slice(&word);

        let meta_len: usize = if word == CONTINUATION_MARKER {
            if pos + 4 > total_len {
                break;
            }
            let mut len_bytes = [0u8; 4];
            if buf_reader.read_exact(&mut len_bytes).is_err() {
                scan_ok = false;
                break;
            }
            pos += 4;
            raw_header_prefix.extend_from_slice(&len_bytes);
            let l = i32::from_le_bytes(len_bytes);
            if l <= 0 {
                break;
            }
            l as usize
        } else {
            let l = i32::from_le_bytes(word);
            if l <= 0 {
                break;
            }
            l as usize
        };

        const MAX_IPC_META_LEN: usize = 64 * 1024 * 1024;
        if meta_len > MAX_IPC_META_LEN
            || pos
                .checked_add(meta_len as u64)
                .is_none_or(|end| end > total_len)
        {
            scan_ok = false;
            break;
        }
        let mut meta_buf = vec![0u8; meta_len];
        if buf_reader.read_exact(&mut meta_buf).is_err() {
            scan_ok = false;
            break;
        }
        pos += meta_len as u64;

        let Ok(msg) = root_as_message(&meta_buf) else {
            scan_ok = false;
            break;
        };
        if ipc_version.is_none() {
            ipc_version = Some(msg.version());
        }

        let body_len_raw = msg.bodyLength();
        if body_len_raw < 0 {
            scan_ok = false;
            break;
        }
        let body_len = body_len_raw as u64;
        if pos
            .checked_add(body_len)
            .is_none_or(|end| end > total_len)
        {
            scan_ok = false;
            break;
        }
        let hdr_type = msg.header_type();

        if hdr_type == MessageHeader::Schema || hdr_type == MessageHeader::DictionaryBatch {
            // Capture Schema + any initial DictionaryBatch messages (up to 16 MiB) so we can
            // prepend them when `O(1)`-seeking directly to any `RecordBatch` in the stream!
            let msg_total_u64 = (raw_header_prefix.len() as u64)
                .saturating_add(meta_buf.len() as u64)
                .saturating_add(body_len);
            if can_direct_seek
                && batches.is_empty()
                && (stream_prefix_bytes.len() as u64).saturating_add(msg_total_u64)
                    <= 16 * 1024 * 1024
            {
                stream_prefix_bytes.extend_from_slice(&raw_header_prefix);
                stream_prefix_bytes.extend_from_slice(&meta_buf);
                if body_len > 0 {
                    let old_len = stream_prefix_bytes.len();
                    let body_usize = body_len as usize;
                    stream_prefix_bytes.resize(old_len + body_usize, 0);
                    if buf_reader
                        .read_exact(&mut stream_prefix_bytes[old_len..])
                        .is_err()
                    {
                        scan_ok = false;
                        break;
                    }
                    pos += body_len;
                    continue;
                }
            } else if hdr_type == MessageHeader::DictionaryBatch {
                // Mid-stream delta dictionary update requires sequential replay
                can_direct_seek = false;
            }
        } else if hdr_type == MessageHeader::RecordBatch {
            if let Some(rb) = msg.header_as_record_batch() {
                let num_rows = rb.length().max(0) as usize;
                let comp = rb.compression().map(|c| c.codec());
                codec = Some(match codec {
                    None => match comp {
                        None => IpcCodecSummary::Uncompressed,
                        Some(c) if c == CompressionType::LZ4_FRAME => IpcCodecSummary::Lz4Frame,
                        Some(c) if c == CompressionType::ZSTD => IpcCodecSummary::Zstd,
                        Some(_) => IpcCodecSummary::Mixed,
                    },
                    Some(prev) => prev.merge(comp),
                });
                batches.push(BatchSpan {
                    index: batch_idx,
                    start_row: cursor_row,
                    num_rows,
                    stream_offset: Some(msg_start_offset),
                });
                batch_idx += 1;
                cursor_row = cursor_row.saturating_add(num_rows);
            }
        }

        if body_len > 0 {
            pos = pos.saturating_add(body_len);
            if buf_reader.seek(SeekFrom::Start(pos)).is_err() {
                scan_ok = false;
                break;
            }
        }
    }
    drop(buf_reader);

    if !can_direct_seek || stream_prefix_bytes.is_empty() {
        stream_prefix_bytes.clear();
        for b in &mut batches {
            b.stream_offset = None;
        }
    }

    if !scan_ok {
        batches.clear();
        stream_prefix_bytes.clear();
        cursor_row = 0;
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|e| QpeekError::engine("Arrow", format!("Seek failed: {e}")))?;
        let sr = StreamReader::try_new_buffered(&mut *reader, None)
            .map_err(|e| QpeekError::engine("Arrow", format!("StreamReader fallback failed: {e}")))?;
        for (idx, b_res) in sr.enumerate() {
            let b = b_res
                .map_err(|e| QpeekError::engine("Arrow", format!("Stream batch decode failed: {e}")))?;
            let n = b.num_rows();
            batches.push(BatchSpan {
                index: idx,
                start_row: cursor_row,
                num_rows: n,
                stream_offset: None,
            });
            cursor_row = cursor_row.saturating_add(n);
        }
    }

    Ok((
        ipc_version,
        codec.unwrap_or(IpcCodecSummary::Uncompressed),
        schema,
        HashMap::new(),
        batches,
        stream_prefix_bytes,
        cursor_row,
    ))
}

fn detect_container_from_seekable<R: Read + Seek>(
    reader: &mut R,
    total_len: u64,
) -> QpeekResult<ArrowContainerKind> {
    if total_len < 4 {
        return Err(QpeekError::engine(
            "Arrow",
            "File is empty or too short to be an Arrow IPC / Feather file",
        ));
    }

    let head = read_exact_at(reader, 0, total_len.min(8) as usize)
        .map_err(|e| QpeekError::engine("Arrow", format!("Failed to read header magic: {e}")))?;

    if head.len() >= 4 && &head[..4] == FEATHER_V1_MAGIC {
        return Err(QpeekError::engine(
            "Arrow",
            "Legacy Feather v1 (FEA1) is not supported; please re-save as Feather v2 / Arrow IPC (ARROW1).",
        ));
    }

    if total_len >= 16 && head.len() >= 6 && &head[..6] == ARROW_MAGIC {
        let tail = read_exact_at(reader, total_len - 6, 6).map_err(|e| {
            QpeekError::engine("Arrow", format!("Failed to read footer magic: {e}"))
        })?;
        if &tail[..] == ARROW_MAGIC {
            return Ok(ArrowContainerKind::File);
        }
    }

    Ok(ArrowContainerKind::Stream)
}

fn build_arrow_index(path: &Path, stamp: FileStamp) -> QpeekResult<CachedArrowIndex> {
    let outer_compression = detect_supported_file_fast(path)
        .map(|d| d.compression)
        .unwrap_or(CompressionKind::None);

    let (backing, total_len) = match outer_compression {
        CompressionKind::None => (ArrowBacking::File(path.to_path_buf()), stamp.size_bytes),
        CompressionKind::Gzip => {
            let (_, decompressed) =
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |br| {
                    Ok(flate2::read::GzDecoder::new(br))
                })?;
            let len = decompressed.len() as u64;
            (ArrowBacking::Memory(Arc::new(decompressed)), len)
        }
        CompressionKind::Zstd => {
            let (_, decompressed) =
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |br| {
                    zstd::stream::read::Decoder::new(br)
                        .map_err(|e| QpeekError::engine("Arrow", format!("zstd init error: {e}")))
                })?;
            let len = decompressed.len() as u64;
            (ArrowBacking::Memory(Arc::new(decompressed)), len)
        }
    };

    let (
        container,
        ipc_version,
        codec,
        schema,
        custom_metadata,
        batches,
        stream_prefix_bytes,
        total_rows,
    ) = match &backing {
        ArrowBacking::File(p) => {
            let mut file = open_leased_readonly(p)?;
            let container = detect_container_from_seekable(&mut file, total_len)?;
            match container {
                ArrowContainerKind::File => {
                    let r = inspect_ipc_file_metadata(&mut file, total_len)?;
                    (container, r.0, r.1, r.2, r.3, r.4, Vec::new(), r.5)
                }
                ArrowContainerKind::Stream => {
                    let r = inspect_ipc_stream_metadata(&mut file, total_len)?;
                    (container, r.0, r.1, r.2, r.3, r.4, r.5, r.6)
                }
            }
        }
        ArrowBacking::Memory(bytes) => {
            let mut cursor = Cursor::new(bytes.as_slice());
            let container = detect_container_from_seekable(&mut cursor, total_len)?;
            match container {
                ArrowContainerKind::File => {
                    let r = inspect_ipc_file_metadata(&mut cursor, total_len)?;
                    (container, r.0, r.1, r.2, r.3, r.4, Vec::new(), r.5)
                }
                ArrowContainerKind::Stream => {
                    let r = inspect_ipc_stream_metadata(&mut cursor, total_len)?;
                    (container, r.0, r.1, r.2, r.3, r.4, r.5, r.6)
                }
            }
        }
    };

    Ok(CachedArrowIndex {
        stamp,
        outer_compression,
        container,
        ipc_version,
        codec,
        schema,
        custom_metadata,
        batches,
        stream_prefix_bytes,
        total_rows,
        backing,
        inferred_ts_cache: Mutex::new(None),
        hot_batches: Mutex::new(VecDeque::with_capacity(2)),
    })
}

fn try_slice_from_hot_cache(
    index: &CachedArrowIndex,
    span: &BatchSpan,
    unique_sorted_cols: &[usize],
    row_offset: usize,
    target_end: usize,
) -> Option<RecordBatch> {
    let guard = index.hot_batches.lock().ok()?;
    let slot = guard
        .iter()
        .find(|s| s.batch_index == span.index && s.projected_cols == unique_sorted_cols)?;
    let b_len = slot.batch.num_rows();
    let slice_start = row_offset.saturating_sub(span.start_row).min(b_len);
    let slice_end = target_end.saturating_sub(span.start_row).min(b_len);
    (slice_end > slice_start).then(|| slot.batch.slice(slice_start, slice_end - slice_start))
}

fn cache_hot_batch(
    index: &CachedArrowIndex,
    batch_index: usize,
    unique_sorted_cols: &[usize],
    batch: &RecordBatch,
) {
    // Only cache multi-page batches (`> 512` rows) that fit comfortably in 32 MiB
    if batch.num_rows() <= 512 || batch.get_array_memory_size() > MAX_HOT_BATCH_WINDOW_BYTES {
        return;
    }
    if let Ok(mut guard) = index.hot_batches.lock() {
        guard.retain(|s| !(s.batch_index == batch_index && s.projected_cols == unique_sorted_cols));
        if guard.len() >= 2 {
            guard.pop_front();
        }
        guard.push_back(DecodedBatchSlot {
            batch_index,
            projected_cols: unique_sorted_cols.to_vec(),
            batch: batch.clone(),
        });
    }
    if let ArrowBacking::File(path) = &index.backing {
        global_cache_record(FileFormat::Arrow, path, index.approx_ram_bytes());
    }
}

fn try_read_all_from_hot_cache(
    index: &CachedArrowIndex,
    row_offset: usize,
    row_limit: usize,
    unique_sorted_cols: &[usize],
) -> Option<Vec<RecordBatch>> {
    let target_end = row_offset.saturating_add(row_limit);
    let overlapping: Vec<&BatchSpan> = index
        .batches
        .iter()
        .filter(|b| {
            let b_end = b.start_row.saturating_add(b.num_rows);
            b_end > row_offset && b.start_row < target_end
        })
        .collect();
    if overlapping.is_empty() {
        return Some(Vec::new());
    }
    let mut hits = Vec::with_capacity(overlapping.len());
    for span in &overlapping {
        let sliced =
            try_slice_from_hot_cache(index, span, unique_sorted_cols, row_offset, target_end)?;
        hits.push(sliced);
    }
    Some(hits)
}

fn read_projected_from_seekable<R: Read + Seek>(
    mut reader: R,
    index: &CachedArrowIndex,
    row_offset: usize,
    row_limit: usize,
    unique_sorted_cols: &[usize],
) -> QpeekResult<Vec<RecordBatch>> {
    let target_end = row_offset.saturating_add(row_limit);
    let mut out = Vec::new();

    let overlapping: Vec<&BatchSpan> = index
        .batches
        .iter()
        .filter(|b| {
            let b_end = b.start_row.saturating_add(b.num_rows);
            b_end > row_offset && b.start_row < target_end
        })
        .collect();
    if overlapping.is_empty() {
        return Ok(out);
    }

    // Fast path: check if ALL overlapping batches are already in the hot decoded batch window!
    let mut hot_hits = Vec::with_capacity(overlapping.len());
    for span in &overlapping {
        if let Some(sliced) =
            try_slice_from_hot_cache(index, span, unique_sorted_cols, row_offset, target_end)
        {
            hot_hits.push(sliced);
        } else {
            hot_hits.clear();
            break;
        }
    }
    if !hot_hits.is_empty() && hot_hits.len() == overlapping.len() {
        return Ok(hot_hits);
    }

    match index.container {
        ArrowContainerKind::File => {
            let mut file_reader = FileReaderBuilder::new()
                .with_projection(unique_sorted_cols.to_vec())
                .build(BufReader::with_capacity(256 * 1024, reader))
                .map_err(|e| {
                    QpeekError::engine("Arrow", format!("Failed to build IPC FileReader: {e}"))
                })?;

            for span in overlapping {
                if let Some(sliced) = try_slice_from_hot_cache(
                    index,
                    span,
                    unique_sorted_cols,
                    row_offset,
                    target_end,
                ) {
                    out.push(sliced);
                    continue;
                }
                file_reader.set_index(span.index).map_err(|e| {
                    QpeekError::engine(
                        "Arrow",
                        format!("Failed to seek to batch #{}: {e}", span.index),
                    )
                })?;
                if let Some(batch_res) = file_reader.next() {
                    let batch = batch_res.map_err(|e| {
                        QpeekError::engine("Arrow", format!("Failed to decode IPC batch: {e}"))
                    })?;
                    let b_len = batch.num_rows();
                    if b_len == 0 {
                        continue;
                    }
                    cache_hot_batch(index, span.index, unique_sorted_cols, &batch);
                    let slice_start = row_offset.saturating_sub(span.start_row).min(b_len);
                    let slice_end = target_end.saturating_sub(span.start_row).min(b_len);
                    if slice_end > slice_start {
                        out.push(batch.slice(slice_start, slice_end - slice_start));
                    }
                }
            }
        }
        ArrowContainerKind::Stream => {
            // `O(1)` direct byte seek into `.arrows` stream whenever `stream_offset` + `stream_prefix_bytes` are available!
            if let Some(seek_off) = overlapping[0].stream_offset {
                if !index.stream_prefix_bytes.is_empty() {
                    reader.seek(SeekFrom::Start(seek_off)).map_err(|e| {
                        QpeekError::engine("Arrow", format!("Stream seek failed: {e}"))
                    })?;
                    let chained = Cursor::new(index.stream_prefix_bytes.as_slice()).chain(
                        BufReader::with_capacity(256 * 1024, reader),
                    );
                    let mut stream_reader = StreamReader::try_new_buffered(
                        chained,
                        Some(unique_sorted_cols.to_vec()),
                    )
                    .map_err(|e| {
                        QpeekError::engine(
                            "Arrow",
                            format!("Failed to build seeked IPC StreamReader: {e}"),
                        )
                    })?;

                    let first_idx = overlapping[0].index;
                    let last_idx = overlapping.last().unwrap().index;
                    for cur_idx in first_idx..=last_idx {
                        let Some(batch_res) = stream_reader.next() else {
                            break;
                        };
                        let batch = batch_res.map_err(|e| {
                            QpeekError::engine(
                                "Arrow",
                                format!("Failed to decode IPC stream batch: {e}"),
                            )
                        })?;
                        let b_len = batch.num_rows();
                        if b_len == 0 {
                            continue;
                        }
                        let span = &index.batches[cur_idx];
                        cache_hot_batch(index, span.index, unique_sorted_cols, &batch);
                        let slice_start = row_offset.saturating_sub(span.start_row).min(b_len);
                        let slice_end = target_end.saturating_sub(span.start_row).min(b_len);
                        if slice_end > slice_start {
                            out.push(batch.slice(slice_start, slice_end - slice_start));
                        }
                    }
                    return Ok(out);
                }
            }

            // Fallback sequential stream scan (e.g. mid-stream delta DictionaryBatch)
            let stream_reader = StreamReader::try_new_buffered(
                BufReader::with_capacity(256 * 1024, reader),
                Some(unique_sorted_cols.to_vec()),
            )
            .map_err(|e| {
                QpeekError::engine("Arrow", format!("Failed to build IPC StreamReader: {e}"))
            })?;

            let mut cursor = 0usize;
            for (b_idx, batch_res) in stream_reader.enumerate() {
                let batch = batch_res.map_err(|e| {
                    QpeekError::engine("Arrow", format!("Failed to decode IPC stream batch: {e}"))
                })?;
                let b_len = batch.num_rows();
                let b_start = cursor;
                let b_end = cursor.saturating_add(b_len);
                cursor = b_end;

                if b_end <= row_offset {
                    continue;
                }
                if b_start >= target_end {
                    break;
                }
                cache_hot_batch(index, b_idx, unique_sorted_cols, &batch);
                let slice_start = row_offset.saturating_sub(b_start).min(b_len);
                let slice_end = target_end.saturating_sub(b_start).min(b_len);
                if slice_end > slice_start {
                    out.push(batch.slice(slice_start, slice_end - slice_start));
                }
                if cursor >= target_end {
                    break;
                }
            }
        }
    }

    Ok(out)
}

fn stream_projected_from_seekable<R, F>(
    mut reader: R,
    index: &CachedArrowIndex,
    row_offset: usize,
    row_limit: usize,
    col_indices: &[usize],
    unique_sorted_cols: &[usize],
    mut on_batch: F,
) -> QpeekResult<usize>
where
    R: Read + Seek,
    F: FnMut(usize, &[ColumnData]),
{
    let target_end = row_offset.saturating_add(row_limit);
    let mut scanned = 0usize;

    // Sub-slice large RecordBatches (e.g. single 5M-row Feather batch) into <= 8,192-row windows
    // so `ColumnData` + `to_f64_vec()` peak RAM stays strictly O(8,192) (~256 KB instead of 500 MB)!
    let mut emit_batch = |batch: RecordBatch| {
        let total_n = batch.num_rows();
        let mut sub_off = 0usize;
        while sub_off < total_n {
            let sub_len = CHART_SUBBATCH_MAX_ROWS.min(total_n - sub_off);
            let sub = if sub_off == 0 && sub_len == total_n {
                batch.clone()
            } else {
                batch.slice(sub_off, sub_len)
            };
            let sorted_cols = batches_to_columns(&[sub], unique_sorted_cols.len());
            let ordered = reorder_projected_columns(sorted_cols, unique_sorted_cols, col_indices);
            on_batch(scanned, &ordered);
            scanned += sub_len;
            sub_off += sub_len;
        }
    };

    let overlapping: Vec<&BatchSpan> = index
        .batches
        .iter()
        .filter(|b| {
            let b_end = b.start_row.saturating_add(b.num_rows);
            b_end > row_offset && b.start_row < target_end
        })
        .collect();
    if overlapping.is_empty() {
        return Ok(0);
    }

    match index.container {
        ArrowContainerKind::File => {
            let mut file_reader = FileReaderBuilder::new()
                .with_projection(unique_sorted_cols.to_vec())
                .build(BufReader::with_capacity(512 * 1024, reader))
                .map_err(|e| {
                    QpeekError::engine("Arrow", format!("Failed to build IPC FileReader: {e}"))
                })?;

            for span in overlapping {
                file_reader.set_index(span.index).map_err(|e| {
                    QpeekError::engine(
                        "Arrow",
                        format!("Failed to seek to batch #{}: {e}", span.index),
                    )
                })?;
                if let Some(batch_res) = file_reader.next() {
                    let batch = batch_res.map_err(|e| {
                        QpeekError::engine("Arrow", format!("Failed to decode IPC batch: {e}"))
                    })?;
                    let b_len = batch.num_rows();
                    let slice_start = row_offset.saturating_sub(span.start_row).min(b_len);
                    let slice_end = target_end.saturating_sub(span.start_row).min(b_len);
                    if slice_end > slice_start {
                        emit_batch(batch.slice(slice_start, slice_end - slice_start));
                    }
                }
            }
        }
        ArrowContainerKind::Stream => {
            if let Some(seek_off) = overlapping[0].stream_offset {
                if !index.stream_prefix_bytes.is_empty() {
                    reader.seek(SeekFrom::Start(seek_off)).map_err(|e| {
                        QpeekError::engine("Arrow", format!("Stream seek failed: {e}"))
                    })?;
                    let chained = Cursor::new(index.stream_prefix_bytes.as_slice()).chain(
                        BufReader::with_capacity(512 * 1024, reader),
                    );
                    let mut stream_reader = StreamReader::try_new_buffered(
                        chained,
                        Some(unique_sorted_cols.to_vec()),
                    )
                    .map_err(|e| {
                        QpeekError::engine(
                            "Arrow",
                            format!("Failed to build seeked IPC StreamReader: {e}"),
                        )
                    })?;

                    let first_idx = overlapping[0].index;
                    let last_idx = overlapping.last().unwrap().index;
                    for cur_idx in first_idx..=last_idx {
                        let Some(batch_res) = stream_reader.next() else {
                            break;
                        };
                        let batch = batch_res.map_err(|e| {
                            QpeekError::engine(
                                "Arrow",
                                format!("Failed to decode IPC stream batch: {e}"),
                            )
                        })?;
                        let b_len = batch.num_rows();
                        let span = &index.batches[cur_idx];
                        let slice_start = row_offset.saturating_sub(span.start_row).min(b_len);
                        let slice_end = target_end.saturating_sub(span.start_row).min(b_len);
                        if slice_end > slice_start {
                            emit_batch(batch.slice(slice_start, slice_end - slice_start));
                        }
                    }
                    return Ok(scanned);
                }
            }

            let stream_reader = StreamReader::try_new_buffered(
                BufReader::with_capacity(512 * 1024, reader),
                Some(unique_sorted_cols.to_vec()),
            )
            .map_err(|e| {
                QpeekError::engine("Arrow", format!("Failed to build IPC StreamReader: {e}"))
            })?;

            let mut cursor = 0usize;
            for batch_res in stream_reader {
                let batch = batch_res.map_err(|e| {
                    QpeekError::engine("Arrow", format!("Failed to decode IPC stream batch: {e}"))
                })?;
                let b_len = batch.num_rows();
                let b_start = cursor;
                let b_end = cursor.saturating_add(b_len);
                cursor = b_end;

                if b_end <= row_offset {
                    continue;
                }
                if b_start >= target_end {
                    break;
                }
                let slice_start = row_offset.saturating_sub(b_start).min(b_len);
                let slice_end = target_end.saturating_sub(b_start).min(b_len);
                if slice_end > slice_start {
                    emit_batch(batch.slice(slice_start, slice_end - slice_start));
                }
                if cursor >= target_end {
                    break;
                }
            }
        }
    }

    Ok(scanned)
}

fn read_projected_columns(
    index: &CachedArrowIndex,
    row_offset: usize,
    row_limit: usize,
    col_indices: &[usize],
) -> QpeekResult<Vec<ColumnData>> {
    let num_schema_cols = index.schema.fields().len();
    for &idx in col_indices {
        if idx >= num_schema_cols {
            return Err(QpeekError::InvalidSlice(format!(
                "column index {idx} out of bounds (total {num_schema_cols})"
            )));
        }
    }

    if index.total_rows == 0
        || row_offset >= index.total_rows
        || row_limit == 0
        || col_indices.is_empty()
    {
        return Ok((0..col_indices.len())
            .map(|_| ColumnData::Nulls(0))
            .collect());
    }

    let clamped_limit = row_limit.min(index.total_rows.saturating_sub(row_offset));
    let mut unique_sorted_cols = col_indices.to_vec();
    unique_sorted_cols.sort_unstable();
    unique_sorted_cols.dedup();

    // Check hot decoded RecordBatch cache BEFORE opening/leasing the OS file handle!
    let batches = if let Some(hot_batches) =
        try_read_all_from_hot_cache(index, row_offset, clamped_limit, &unique_sorted_cols)
    {
        hot_batches
    } else {
        match &index.backing {
            ArrowBacking::File(path) => {
                let file = open_leased_readonly(path)?;
                read_projected_from_seekable(
                    file,
                    index,
                    row_offset,
                    clamped_limit,
                    &unique_sorted_cols,
                )?
            }
            ArrowBacking::Memory(bytes) => {
                let cursor = Cursor::new(bytes.as_slice());
                read_projected_from_seekable(
                    cursor,
                    index,
                    row_offset,
                    clamped_limit,
                    &unique_sorted_cols,
                )?
            }
        }
    };

    let sorted_cols = batches_to_columns(&batches, unique_sorted_cols.len());
    Ok(reorder_projected_columns(
        sorted_cols,
        &unique_sorted_cols,
        col_indices,
    ))
}

fn stream_projected_batches<F>(
    index: &CachedArrowIndex,
    row_offset: usize,
    row_limit: usize,
    col_indices: &[usize],
    on_batch: F,
) -> QpeekResult<usize>
where
    F: FnMut(usize, &[ColumnData]),
{
    let num_schema_cols = index.schema.fields().len();
    for &idx in col_indices {
        if idx >= num_schema_cols {
            return Err(QpeekError::InvalidSlice(format!(
                "column index {idx} out of bounds (total {num_schema_cols})"
            )));
        }
    }

    if index.total_rows == 0
        || row_offset >= index.total_rows
        || row_limit == 0
        || col_indices.is_empty()
    {
        return Ok(0);
    }

    let clamped_limit = row_limit.min(index.total_rows.saturating_sub(row_offset));
    let mut unique_sorted_cols = col_indices.to_vec();
    unique_sorted_cols.sort_unstable();
    unique_sorted_cols.dedup();

    match &index.backing {
        ArrowBacking::File(path) => {
            let file = open_leased_readonly(path)?;
            stream_projected_from_seekable(
                file,
                index,
                row_offset,
                clamped_limit,
                col_indices,
                &unique_sorted_cols,
                on_batch,
            )
        }
        ArrowBacking::Memory(bytes) => {
            let cursor = Cursor::new(bytes.as_slice());
            stream_projected_from_seekable(
                cursor,
                index,
                row_offset,
                clamped_limit,
                col_indices,
                &unique_sorted_cols,
                on_batch,
            )
        }
    }
}

impl DataSource for ArrowEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Arrow
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let index = self.load_or_refresh(path)?;
        let total_rows = index.total_rows;
        let total_cols = index.schema.fields().len();
        let table_name = clean_file_stem(path).to_string();

        let dtype_summary = match index.container {
            ArrowContainerKind::File => "Arrow / Feather v2",
            ArrowContainerKind::Stream => "Arrow IPC Stream",
        };

        let node = TreeNode {
            id: format!("arrow:{}:/", path.display()),
            name: table_name,
            kind: TreeNodeKind::Dataset {
                address: DatasetAddress::new(path, FileFormat::Arrow, "/"),
                shape: vec![total_rows, total_cols],
                dtype_summary: dtype_summary.to_string(),
            },
            expandable: false,
            badge: Some(format!("[{total_rows}×{total_cols}]")),
            children: None,
        };

        Ok((index.stamp, vec![node]))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let index = self.load_or_refresh(&address.file_path)?;
        let arrow_schema = &index.schema;
        let total_rows = index.total_rows;
        let col_count = arrow_schema.fields().len();

        let mut attributes = Vec::new();
        let mut pandas_meta: Option<PandasMetadata> = None;

        attributes.push(KeyValueAttr {
            key: "ipc_format".to_string(),
            dtype: "string".to_string(),
            value: match index.container {
                ArrowContainerKind::File => "Arrow IPC File (Feather v2)".to_string(),
                ArrowContainerKind::Stream => "Arrow IPC Stream".to_string(),
            },
        });
        attributes.push(KeyValueAttr {
            key: "compression".to_string(),
            dtype: "string".to_string(),
            value: index.codec.label().to_string(),
        });
        attributes.push(KeyValueAttr {
            key: "record_batches".to_string(),
            dtype: "int".to_string(),
            value: index.batches.len().to_string(),
        });

        let mut merged_meta: Vec<(&String, &String)> = arrow_schema.metadata().iter().collect();
        for (k, v) in &index.custom_metadata {
            if !arrow_schema.metadata().contains_key(k) {
                merged_meta.push((k, v));
            }
        }
        merged_meta.sort_by(|a, b| a.0.cmp(b.0));

        for (k, v) in merged_meta {
            if k == "pandas" {
                pandas_meta = PandasMetadata::parse(v);
                attributes.push(KeyValueAttr {
                    key: "pandas".to_string(),
                    dtype: "json".to_string(),
                    value: truncate_utf8_preview(v, 240, true),
                });
            } else {
                attributes.push(KeyValueAttr {
                    key: k.clone(),
                    dtype: "string".to_string(),
                    value: truncate_utf8_preview(v, 240, true),
                });
            }
        }

        let cached_ts = index.inferred_ts_cache.lock().ok().and_then(|g| g.clone());
        let inferred_by_col = match cached_ts {
            Some(map) => map,
            None => {
                let mut hinted_cols = Vec::new();
                let mut leading_cols = Vec::new();
                for (idx, field) in arrow_schema.fields().iter().enumerate() {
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
                if total_rows > 0 && !candidate_cols.is_empty() {
                    if let Ok(sample_cols) = read_projected_columns(&index, 0, 32, &candidate_cols) {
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
                }
                if let Ok(mut guard) = index.inferred_ts_cache.lock() {
                    *guard = Some(map.clone());
                }
                map
            }
        };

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
                stats: None,
            });
        }

        Ok(DatasetMeta {
            address: address.clone(),
            file_stamp: index.stamp,
            row_count: total_rows,
            col_count,
            raw_shape: vec![total_rows, col_count],
            columns,
            attributes,
            storage_summary: Some(index.storage_summary()),
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let index = self.load_or_refresh(&req.address.file_path)?;
        let col_indices = match &req.col_indices {
            Some(cols) => cols.clone(),
            None => (0..index.schema.fields().len()).collect(),
        };

        let columns = read_projected_columns(&index, req.row_offset, req.row_limit, &col_indices)?;
        let row_count = columns.first().map_or(0, ColumnData::len);
        global_cache_record(
            FileFormat::Arrow,
            &req.address.file_path,
            index.approx_ram_bytes(),
        );

        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp: index.stamp,
            row_offset: req.row_offset,
            row_count,
            total_rows: index.total_rows,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let index = self.load_or_refresh(&req.address.file_path)?;
        let total_rows = index.total_rows;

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
                        let name = index
                            .schema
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
                let scanned = stream_projected_batches(
                    &index,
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
                let scanned = stream_projected_batches(
                    &index,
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

                        let n = opens
                            .len()
                            .min(highs.len())
                            .min(lows.len())
                            .min(closes.len());
                        for i in 0..n {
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
        global_cache_remove(FileFormat::Arrow, path);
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
            global_cache_remove(FileFormat::Arrow, Some(&p));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Float64Array, Int64Array, StringArray};
    use arrow_ipc::writer::{FileWriter, IpcWriteOptions, StreamWriter};
    use arrow_schema::{DataType, Field, Schema};
    use qpeek_core::CellRef;
    use std::fs::{self, File};
    use std::io::Write;
    use std::sync::Arc;

    fn sample_schema_with_pandas() -> SchemaRef {
        let mut meta = HashMap::new();
        meta.insert(
            "pandas".to_string(),
            r#"{"index_columns":["ts"],"columns":[{"name":"ts","field_name":"ts","pandas_type":"int64","numpy_type":"int64"},{"name":"symbol","field_name":"symbol","pandas_type":"unicode","numpy_type":"object"},{"name":"open","field_name":"open","pandas_type":"float64","numpy_type":"float64"},{"name":"high","field_name":"high","pandas_type":"float64","numpy_type":"float64"},{"name":"low","field_name":"low","pandas_type":"float64","numpy_type":"float64"},{"name":"close","field_name":"close","pandas_type":"float64","numpy_type":"float64"}]}"#
                .to_string(),
        );
        Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("ts", DataType::Int64, false),
                Field::new("symbol", DataType::Utf8, false),
                Field::new("open", DataType::Float64, false),
                Field::new("high", DataType::Float64, false),
                Field::new("low", DataType::Float64, false),
                Field::new("close", DataType::Float64, false),
            ],
            meta,
        ))
    }

    fn sample_batch(schema: SchemaRef, start: usize, count: usize) -> RecordBatch {
        let ts: Vec<i64> = (0..count)
            .map(|i| 1_700_000_000_000i64 + ((start + i) as i64) * 60_000)
            .collect();
        let sym: Vec<String> = (0..count)
            .map(|i| format!("IF{:04}", (start + i) % 10))
            .collect();
        let open: Vec<f64> = (0..count).map(|i| 3500.0 + (start + i) as f64).collect();
        let high: Vec<f64> = open.iter().map(|v| v + 5.0).collect();
        let low: Vec<f64> = open.iter().map(|v| v - 3.0).collect();
        let close: Vec<f64> = open.iter().map(|v| v + 2.0).collect();

        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ts)),
                Arc::new(StringArray::from(sym)),
                Arc::new(Float64Array::from(open)),
                Arc::new(Float64Array::from(high)),
                Arc::new(Float64Array::from(low)),
                Arc::new(Float64Array::from(close)),
            ],
        )
        .unwrap()
    }

    fn write_ipc_file(path: &Path, compression: Option<CompressionType>) {
        let schema = sample_schema_with_pandas();
        let opts = IpcWriteOptions::default()
            .try_with_compression(compression)
            .unwrap();
        let file = File::create(path).unwrap();
        let mut writer = FileWriter::try_new_with_options(file, &schema, opts).unwrap();
        writer.write(&sample_batch(schema.clone(), 0, 50)).unwrap();
        writer.write(&sample_batch(schema.clone(), 50, 70)).unwrap();
        writer.finish().unwrap();
    }

    fn write_ipc_stream(path: &Path, compression: Option<CompressionType>) {
        let schema = sample_schema_with_pandas();
        let opts = IpcWriteOptions::default()
            .try_with_compression(compression)
            .unwrap();
        let file = File::create(path).unwrap();
        let mut writer = StreamWriter::try_new_with_options(file, &schema, opts).unwrap();
        writer.write(&sample_batch(schema.clone(), 0, 40)).unwrap();
        writer.write(&sample_batch(schema.clone(), 40, 60)).unwrap();
        writer.finish().unwrap();
    }

    #[test]
    fn reads_feather_v2_uncompressed_zstd_and_lz4_with_projection_and_charts() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ArrowEngine::new();

        for (fname, comp, expected_codec) in [
            ("bars_plain.feather", None, "Uncompressed"),
            ("bars_zstd.ftr", Some(CompressionType::ZSTD), "ZSTD"),
            ("bars_lz4.arrow", Some(CompressionType::LZ4_FRAME), "LZ4"),
        ] {
            let path = dir.path().join(fname);
            write_ipc_file(&path, comp);

            let (_, nodes) = engine.inspect_file_tree(&path).unwrap();
            assert_eq!(nodes.len(), 1);
            assert_eq!(nodes[0].badge.as_deref(), Some("[120×6]"));

            let addr = DatasetAddress::new(&path, FileFormat::Arrow, "/");
            let meta = engine.inspect_dataset_meta(&addr).unwrap();
            assert_eq!(meta.row_count, 120);
            assert_eq!(meta.col_count, 6);
            assert!(meta
                .storage_summary
                .as_deref()
                .unwrap()
                .contains(expected_codec));
            assert_eq!(meta.columns[0].role, ColumnRole::Index { level: 0 });
            assert_eq!(
                meta.columns[0].inferred_timestamp,
                Some(TimestampEncoding::EpochMillis)
            );
            assert!(meta.columns[1].frozen_by_default);

            let slice = engine
                .read_table_slice(&SliceRequest {
                    address: addr.clone(),
                    row_offset: 45,
                    row_limit: 20,
                    col_indices: Some(vec![5, 1]),
                })
                .unwrap();
            assert_eq!(slice.row_count, 20);
            assert_eq!(slice.total_rows, 120);
            assert_eq!(slice.columns[0].cell_at(0), CellRef::Float64(3547.0));
            assert_eq!(slice.columns[0].cell_at(19), CellRef::Float64(3566.0));
            assert_eq!(slice.columns[1].cell_at(0), CellRef::Str("IF0005"));

            let candles = engine
                .read_chart_series(&ChartSeriesRequest {
                    address: addr.clone(),
                    row_start: 0,
                    row_end: None,
                    target_buckets: 30,
                    kind: ChartSeriesKind::Candlestick {
                        time_col: Some(0),
                        open_col: 2,
                        high_col: 3,
                        low_col: 4,
                        close_col: 5,
                        volume_col: None,
                    },
                })
                .unwrap();
            match candles {
                ChartDataResult::Candles {
                    total_rows_scanned,
                    downsampled,
                    bars,
                    ..
                } => {
                    assert_eq!(total_rows_scanned, 120);
                    assert!(!downsampled);
                    assert_eq!(bars.len(), 120);
                }
                _ => panic!("expected candles"),
            }
        }

        let big_path = dir.path().join("big_zstd.feather");
        {
            let schema = sample_schema_with_pandas();
            let opts = IpcWriteOptions::default()
                .try_with_compression(Some(CompressionType::ZSTD))
                .unwrap();
            let file = File::create(&big_path).unwrap();
            let mut writer = FileWriter::try_new_with_options(file, &schema, opts).unwrap();
            writer.write(&sample_batch(schema.clone(), 0, 3000)).unwrap();
            writer
                .write(&sample_batch(schema.clone(), 3000, 3000))
                .unwrap();
            writer.finish().unwrap();
        }
        let big_addr = DatasetAddress::new(&big_path, FileFormat::Arrow, "/");
        let big_candles = engine
            .read_chart_series(&ChartSeriesRequest {
                address: big_addr,
                row_start: 0,
                row_end: None,
                target_buckets: 120,
                kind: ChartSeriesKind::Candlestick {
                    time_col: Some(0),
                    open_col: 2,
                    high_col: 3,
                    low_col: 4,
                    close_col: 5,
                    volume_col: None,
                },
            })
            .unwrap();
        match big_candles {
            ChartDataResult::Candles {
                total_rows_scanned,
                downsampled,
                bars,
                ..
            } => {
                assert_eq!(total_rows_scanned, 6000);
                assert!(downsampled);
                assert_eq!(bars.len(), 120);
            }
            _ => panic!("expected downsampled candles"),
        }
    }

    #[test]
    fn reads_arrow_ipc_stream_lz4_zstd_and_outer_gz_and_rejects_feather_v1() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ArrowEngine::new();

        let stream_path = dir.path().join("ticks.arrows");
        write_ipc_stream(&stream_path, Some(CompressionType::LZ4_FRAME));

        let addr = DatasetAddress::new(&stream_path, FileFormat::Arrow, "/");
        let meta = engine.inspect_dataset_meta(&addr).unwrap();
        assert_eq!(meta.row_count, 100);
        assert!(meta
            .storage_summary
            .as_deref()
            .unwrap()
            .contains("Arrow IPC Stream"));
        assert!(meta.storage_summary.as_deref().unwrap().contains("LZ4"));

        let slice = engine
            .read_table_slice(&SliceRequest {
                address: addr.clone(),
                row_offset: 35,
                row_limit: 15,
                col_indices: Some(vec![0, 5]),
            })
            .unwrap();
        assert_eq!(slice.row_count, 15);
        assert_eq!(slice.columns[1].cell_at(0), CellRef::Float64(3537.0));
        assert_eq!(slice.columns[1].cell_at(14), CellRef::Float64(3551.0));

        let raw_ipc = dir.path().join("inner.ipc");
        write_ipc_file(&raw_ipc, Some(CompressionType::ZSTD));
        let gz_path = dir.path().join("outer.ipc.gz");
        {
            let bytes = fs::read(&raw_ipc).unwrap();
            let f = File::create(&gz_path).unwrap();
            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            enc.write_all(&bytes).unwrap();
            enc.finish().unwrap();
        }
        let gz_addr = DatasetAddress::new(&gz_path, FileFormat::Arrow, "/");
        let gz_meta = engine.inspect_dataset_meta(&gz_addr).unwrap();
        assert_eq!(gz_meta.row_count, 120);
        assert!(gz_meta.storage_summary.as_deref().unwrap().contains("gzip"));
        assert_eq!(
            engine.inspect_file_tree(&gz_path).unwrap().1[0].name,
            "outer"
        );

        let v1_path = dir.path().join("legacy.feather");
        fs::write(&v1_path, b"FEA1dummy_payloadFEA1").unwrap();
        let err = engine.inspect_file_tree(&v1_path).unwrap_err();
        assert!(err.to_string().contains("Feather v1"));
    }
}
