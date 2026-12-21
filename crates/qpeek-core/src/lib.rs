pub mod downsample;
pub mod error;
pub mod format;
pub mod fs_open;
pub mod model;
pub mod worker;

pub use downsample::{
    downsample_minmax_line, downsample_ohlcv_bars, StreamingLineDownsampler,
    StreamingOhlcvDownsampler, CHART_DOWNSAMPLE_THRESHOLD, DEFAULT_TARGET_BUCKETS,
};
pub use error::{QpeekError, QpeekResult};
pub use format::{
    days_from_civil, decode_bytes_utf8_or_gbk, detect_timestamp_encoding, format_cell,
    format_f32_value, format_f64_value, format_slice_as_tsv, format_timestamp_i64,
    has_non_time_column_hint, has_symbol_column_hint, has_time_column_hint,
    infer_column_timestamp_encoding_f64, infer_column_timestamp_encoding_i64,
    infer_column_timestamp_encoding_str, parse_any_timestamp_str,
    parse_timestamp_str_with_encoding, truncate_utf8_preview, DisplayTimezone, FormatOptions,
    FormattedCell, TimestampEncoding, ValueBadge,
};
pub use fs_open::{
    badge_for_path, clean_file_stem, detect_supported_file, detect_supported_file_fast,
    evict_file_leases, evict_file_leases_prefix, global_cache_pop_victims, global_cache_record,
    global_cache_remove, global_cache_touch, is_network_path, open_leased_readonly,
    open_shared_readonly, read_bytes_unlocked, read_decoded_stream_unlocked,
    reap_expired_file_leases, scan_directory_shallow, sniff_db_magic, CompressionKind,
    DbMagicKind, DetectedFileKind, FileFormat, FileStamp, LeasedFile,
    DEFAULT_MAX_DECOMPRESSED_BYTES, GLOBAL_ENGINE_CACHE_BUDGET_BYTES,
};
pub use model::{
    CandleColorScheme, CellRef, ChartDataResult, ChartPoint, ChartSeriesKind, ChartSeriesRequest,
    ColumnData, ColumnRole, ColumnSchema, ColumnStats, CompactStringBuilder, CsvDelimiterChoice,
    CsvDialectInfo, CsvDialectOverride, CsvEncodingChoice, DataSource, DatasetAddress, DatasetMeta,
    KeyValueAttr, LogicalType, OhlcvBar, Slice3DSpec, SliceRequest, SqliteCipherChoice,
    SqliteKeyConfig, TableSlice, TreeNode, TreeNodeKind, ValidityBitmap,
};
pub use worker::{EngineRegistry, IoWorkerHandle, WorkerRequest, WorkerResponse};
