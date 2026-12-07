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
    decode_bytes_utf8_or_gbk, detect_timestamp_encoding, format_cell, format_f32_value,
    format_f64_value, format_slice_as_tsv, format_timestamp_i64, has_non_time_column_hint,
    has_symbol_column_hint, has_time_column_hint, infer_column_timestamp_encoding_f64,
    infer_column_timestamp_encoding_i64, DisplayTimezone, FormatOptions, FormattedCell,
    TimestampEncoding, ValueBadge,
};
pub use fs_open::{
    badge_for_path, detect_supported_file, open_shared_readonly, read_bytes_unlocked,
    scan_directory_shallow, sniff_db_magic, CompressionKind, DbMagicKind, DetectedFileKind,
    FileFormat, FileStamp,
};
pub use model::{
    CandleColorScheme, CellRef, ChartDataResult, ChartPoint, ChartSeriesKind, ChartSeriesRequest,
    ColumnData, ColumnRole, ColumnSchema, ColumnStats, CsvDelimiterChoice, CsvDialectInfo,
    CsvDialectOverride, CsvEncodingChoice, DataSource, DatasetAddress, DatasetMeta, KeyValueAttr,
    LogicalType, OhlcvBar, Slice3DSpec, SliceRequest, SqliteCipherChoice, SqliteKeyConfig,
    TableSlice, TreeNode, TreeNodeKind,
};
pub use worker::{EngineRegistry, IoWorkerHandle, WorkerRequest, WorkerResponse};
