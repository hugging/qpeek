use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::QpeekResult;
use crate::format::TimestampEncoding;
use crate::fs_open::{DetectedFileKind, FileFormat, FileStamp};

/// Single-dimension slice selector when viewing a 3D dataset as a 2D table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Slice3DSpec {
    pub fixed_axis: usize,
    pub fixed_index: usize,
    pub axis_len: usize,
}

/// User-selectable or auto-detected text encoding for CSV/TXT/TSV files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CsvEncodingChoice {
    #[default]
    Auto,
    Utf8,
    Gb18030,
    Big5,
    ShiftJis,
    EucKr,
    Utf16Le,
    Utf16Be,
    Windows1252,
}

impl CsvEncodingChoice {
    pub const ALL: &'static [Self] = &[
        Self::Auto,
        Self::Utf8,
        Self::Gb18030,
        Self::Big5,
        Self::ShiftJis,
        Self::EucKr,
        Self::Utf16Le,
        Self::Utf16Be,
        Self::Windows1252,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Utf8 => "UTF-8",
            Self::Gb18030 => "GB18030 (GBK)",
            Self::Big5 => "Big5",
            Self::ShiftJis => "Shift_JIS",
            Self::EucKr => "EUC-KR",
            Self::Utf16Le => "UTF-16LE",
            Self::Utf16Be => "UTF-16BE",
            Self::Windows1252 => "Win-1252",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Utf8 => "UTF-8",
            Self::Gb18030 => "GBK",
            Self::Big5 => "Big5",
            Self::ShiftJis => "SJIS",
            Self::EucKr => "EUC-KR",
            Self::Utf16Le => "UTF-16LE",
            Self::Utf16Be => "UTF-16BE",
            Self::Windows1252 => "Latin1",
        }
    }
}

/// User-selectable or auto-detected column delimiter for CSV/TXT/TSV files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CsvDelimiterChoice {
    #[default]
    Auto,
    Comma,
    Tab,
    Pipe,
    Semicolon,
    Whitespace,
    None,
}

impl CsvDelimiterChoice {
    pub const ALL: &'static [Self] = &[
        Self::Auto,
        Self::Comma,
        Self::Tab,
        Self::Pipe,
        Self::Semicolon,
        Self::Whitespace,
        Self::None,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Comma => "Comma (,)",
            Self::Tab => "Tab (\\t)",
            Self::Pipe => "Pipe (|)",
            Self::Semicolon => "Semicolon (;)",
            Self::Whitespace => "Space (\\s+)",
            Self::None => "Plain Text",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Comma => ",",
            Self::Tab => "Tab",
            Self::Pipe => "|",
            Self::Semicolon => ";",
            Self::Whitespace => "Space",
            Self::None => "Line",
        }
    }
}

/// Optional per-dataset CSV/TXT parse override carried on `DatasetAddress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct CsvDialectOverride {
    pub encoding: CsvEncodingChoice,
    pub delimiter: CsvDelimiterChoice,
    /// `None` = auto-detect header row, `Some(true)` = force header, `Some(false)` = force no header.
    pub has_header: Option<bool>,
}

/// Resolved CSV/TXT dialect reported back in `DatasetMeta` for UI status & toolbar sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CsvDialectInfo {
    pub encoding: CsvEncodingChoice,
    pub delimiter: CsvDelimiterChoice,
    pub has_header: bool,
    pub has_bom: bool,
}

/// Uniquely addresses a dataset or nested object inside a data file.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DatasetAddress {
    pub file_path: PathBuf,
    pub format: FileFormat,
    /// `/` or `/group/dataset` for HDF5, `/` for Parquet/CSV table, `/dict_key/df` for Pickle.
    pub internal_path: String,
    pub slice_3d: Option<Slice3DSpec>,
    pub csv_override: Option<CsvDialectOverride>,
}

impl DatasetAddress {
    pub fn new(
        file_path: impl Into<PathBuf>,
        format: FileFormat,
        internal_path: impl Into<String>,
    ) -> Self {
        Self {
            file_path: file_path.into(),
            format,
            internal_path: internal_path.into(),
            slice_3d: None,
            csv_override: None,
        }
    }

    pub fn format_badge(&self) -> &'static str {
        self.format.badge_for_path(&self.file_path)
    }

    pub fn display_title(&self) -> String {
        let file_name = self
            .file_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
        if self.internal_path.is_empty() || self.internal_path == "/" {
            file_name.to_string()
        } else {
            format!("{file_name}:{}", self.internal_path)
        }
    }
}

/// Hybrid left-sidebar navigation tree node (Workspace directory -> File -> Internal HDF5/Pickle/Parquet nodes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeNode {
    pub id: String,
    pub name: String,
    pub kind: TreeNodeKind,
    pub expandable: bool,
    pub badge: Option<String>,
    /// `None` means children have not been lazy-loaded yet.
    pub children: Option<Vec<TreeNode>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TreeNodeKind {
    Directory {
        path: PathBuf,
    },
    File {
        path: PathBuf,
        detected: DetectedFileKind,
        size_bytes: u64,
    },
    Group {
        address: DatasetAddress,
        child_count: Option<usize>,
    },
    Dataset {
        address: DatasetAddress,
        shape: Vec<usize>,
        dtype_summary: String,
    },
    ScalarPreview {
        address: DatasetAddress,
        dtype_summary: String,
        value_preview: String,
    },
    Broken {
        name: String,
        reason: String,
    },
}

/// Normalized logical column type used across HDF5, Parquet, and Pickle engines.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogicalType {
    Int64,
    UInt64,
    Float64,
    Float32,
    Boolean,
    Utf8,
    FixedBytes(usize),
    VarBytes,
    TimestampNs { tz: Option<String> },
    Date32,
    Null,
    Unknown(String),
}

impl LogicalType {
    pub fn is_numeric(&self) -> bool {
        matches!(
            self,
            Self::Int64 | Self::UInt64 | Self::Float64 | Self::Float32
        )
    }
}

/// Distinguishes regular columns from Pandas `Index` / `MultiIndex` columns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColumnRole {
    Regular,
    Index { level: usize },
}

/// Footer / precomputed column statistics (e.g., Parquet row-group footer aggregates).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ColumnStats {
    pub min_display: Option<String>,
    pub max_display: Option<String>,
    pub null_count: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnSchema {
    pub index: usize,
    pub name: String,
    pub raw_type: String,
    pub logical_type: LogicalType,
    pub role: ColumnRole,
    pub nullable: bool,
    pub frozen_by_default: bool,
    pub inferred_timestamp: Option<TimestampEncoding>,
    pub stats: Option<ColumnStats>,
}

impl ColumnSchema {
    /// Resolves either the explicitly inferred/configured `TimestampEncoding` or the canonical
    /// encoding implied by native `Date32` / `TimestampNs` logical types (e.g. DuckDB native dates/timestamps).
    #[inline]
    pub fn effective_timestamp_encoding(&self) -> Option<TimestampEncoding> {
        if let Some(enc) = self.inferred_timestamp {
            return Some(enc);
        }
        match &self.logical_type {
            LogicalType::Date32 => Some(TimestampEncoding::EpochDays),
            LogicalType::TimestampNs { tz: Some(_) } => Some(TimestampEncoding::EpochNanos),
            LogicalType::TimestampNs { tz: None } => Some(TimestampEncoding::CivilNanos),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyValueAttr {
    pub key: String,
    pub dtype: String,
    pub value: String,
}

/// Full metadata backing the `[Schema & Meta]` tab and configuring the `[Table]` & `[Chart]` views.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetMeta {
    pub address: DatasetAddress,
    pub file_stamp: FileStamp,
    pub row_count: usize,
    pub col_count: usize,
    pub raw_shape: Vec<usize>,
    pub columns: Vec<ColumnSchema>,
    pub attributes: Vec<KeyValueAttr>,
    pub storage_summary: Option<String>,
    pub csv_info: Option<CsvDialectInfo>,
}

/// Borrowed cell view over columnar `ColumnData`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellRef<'a> {
    Null,
    Bool(bool),
    Int64(i64),
    UInt64(u64),
    Float64(f64),
    Float32(f32),
    Str(&'a str),
    Bytes(&'a [u8]),
}

/// Compact 1-bit-per-row validity bitmap (`1` = valid, `0` = Null), 8× smaller than `Vec<bool>` and O(1) to clone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidityBitmap {
    words: Arc<[u64]>,
    len: usize,
}

impl ValidityBitmap {
    pub fn from_bools(bools: &[bool]) -> Self {
        let num_words = bools.len().div_ceil(64);
        let mut words = vec![0u64; num_words];
        for (i, &valid) in bools.iter().enumerate() {
            if valid {
                words[i >> 6] |= 1u64 << (i & 63);
            }
        }
        Self {
            words: Arc::from(words),
            len: bools.len(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_valid(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    pub fn slice(&self, offset: usize, end: usize) -> Self {
        let clamped_end = end.min(self.len);
        if offset >= clamped_end {
            return Self {
                words: Arc::from([]),
                len: 0,
            };
        }
        let n = clamped_end - offset;
        let mut words = vec![0u64; n.div_ceil(64)];
        for i in 0..n {
            if self.is_valid(offset + i) {
                words[i >> 6] |= 1u64 << (i & 63);
            }
        }
        Self {
            words: Arc::from(words),
            len: n,
        }
    }

    #[inline]
    pub fn approx_heap_bytes(&self) -> usize {
        self.words.len() * std::mem::size_of::<u64>()
    }
}

/// Zero-fragmentation builder for `ColumnData::CompactStrings` (packs all row strings into 1 contiguous allocation).
pub struct CompactStringBuilder {
    data: String,
    offsets: Vec<u32>,
    valid_words: Vec<u64>,
    len: usize,
    any_null: bool,
}

impl CompactStringBuilder {
    pub fn with_capacity(rows: usize, est_bytes: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows.saturating_add(1));
        offsets.push(0);
        Self {
            data: String::with_capacity(est_bytes),
            offsets,
            valid_words: Vec::new(),
            len: 0,
            any_null: false,
        }
    }

    #[inline]
    pub fn push_str(&mut self, s: &str) {
        if self.data.len().saturating_add(s.len()) <= u32::MAX as usize {
            self.data.push_str(s);
        }
        self.offsets.push(self.data.len() as u32);
        if self.any_null {
            let word_idx = self.len >> 6;
            if word_idx >= self.valid_words.len() {
                self.valid_words.resize(word_idx + 1, 0);
            }
            self.valid_words[word_idx] |= 1u64 << (self.len & 63);
        }
        self.len += 1;
    }

    #[inline]
    pub fn push_null(&mut self) {
        if !self.any_null {
            self.any_null = true;
            let words_needed = (self.len + 1).div_ceil(64);
            self.valid_words.resize(words_needed, !0u64);
            // Clear the bit for `self.len` and any trailing bits beyond `self.len`
            let last_word = self.len >> 6;
            let bit_in_word = self.len & 63;
            let mask_before = if bit_in_word == 0 {
                0
            } else {
                (1u64 << bit_in_word) - 1
            };
            self.valid_words[last_word] = mask_before;
        } else {
            let word_idx = self.len >> 6;
            if word_idx >= self.valid_words.len() {
                self.valid_words.resize(word_idx + 1, 0);
            }
        }
        self.offsets.push(self.data.len() as u32);
        self.len += 1;
    }

    pub fn finish(self) -> ColumnData {
        let validity = if self.any_null {
            Some(ValidityBitmap {
                words: Arc::from(self.valid_words),
                len: self.len,
            })
        } else {
            None
        };
        ColumnData::CompactStrings {
            len: self.len,
            data: Arc::from(self.data),
            offsets: Arc::from(self.offsets),
            validity,
        }
    }
}

/// Contiguous columnar viewport block with optional validity mask (`true` = valid, `false` = Null).
#[derive(Debug, Clone)]
pub enum ColumnData {
    Nulls(usize),
    Bool {
        values: Vec<bool>,
        validity: Option<Vec<bool>>,
    },
    Int64 {
        values: Vec<i64>,
        validity: Option<Vec<bool>>,
    },
    UInt64 {
        values: Vec<u64>,
        validity: Option<Vec<bool>>,
    },
    Float64 {
        values: Vec<f64>,
        validity: Option<Vec<bool>>,
    },
    Float32 {
        values: Vec<f32>,
        validity: Option<Vec<bool>>,
    },
    Strings {
        values: Vec<String>,
        validity: Option<Vec<bool>>,
    },
    /// Arrow-style contiguous UTF-8 string column (1 contiguous string buffer + u32 offsets + bitmask).
    CompactStrings {
        len: usize,
        data: Arc<str>,
        offsets: Arc<[u32]>,
        validity: Option<ValidityBitmap>,
    },
    Bytes {
        values: Vec<Vec<u8>>,
        validity: Option<Vec<bool>>,
    },
}

impl ColumnData {
    pub fn len(&self) -> usize {
        match self {
            Self::Nulls(n) => *n,
            Self::Bool { values, .. } => values.len(),
            Self::Int64 { values, .. } => values.len(),
            Self::UInt64 { values, .. } => values.len(),
            Self::Float64 { values, .. } => values.len(),
            Self::Float32 { values, .. } => values.len(),
            Self::Strings { values, .. } => values.len(),
            Self::CompactStrings { len, .. } => *len,
            Self::Bytes { values, .. } => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn is_valid(validity: &Option<Vec<bool>>, idx: usize) -> bool {
        validity
            .as_ref()
            .and_then(|v| v.get(idx).copied())
            .unwrap_or(true)
    }

    pub fn cell_at(&self, idx: usize) -> CellRef<'_> {
        match self {
            Self::Nulls(_) => CellRef::Null,
            Self::Bool { values, validity } => {
                if !Self::is_valid(validity, idx) {
                    return CellRef::Null;
                }
                values.get(idx).copied().map_or(CellRef::Null, CellRef::Bool)
            }
            Self::Int64 { values, validity } => {
                if !Self::is_valid(validity, idx) {
                    return CellRef::Null;
                }
                values
                    .get(idx)
                    .copied()
                    .map_or(CellRef::Null, CellRef::Int64)
            }
            Self::UInt64 { values, validity } => {
                if !Self::is_valid(validity, idx) {
                    return CellRef::Null;
                }
                values
                    .get(idx)
                    .copied()
                    .map_or(CellRef::Null, CellRef::UInt64)
            }
            Self::Float64 { values, validity } => {
                if !Self::is_valid(validity, idx) {
                    return CellRef::Null;
                }
                values
                    .get(idx)
                    .copied()
                    .map_or(CellRef::Null, CellRef::Float64)
            }
            Self::Float32 { values, validity } => {
                if !Self::is_valid(validity, idx) {
                    return CellRef::Null;
                }
                values
                    .get(idx)
                    .copied()
                    .map_or(CellRef::Null, CellRef::Float32)
            }
            Self::Strings { values, validity } => {
                if !Self::is_valid(validity, idx) {
                    return CellRef::Null;
                }
                values
                    .get(idx)
                    .map_or(CellRef::Null, |s| CellRef::Str(s.as_str()))
            }
            Self::CompactStrings {
                len,
                data,
                offsets,
                validity,
            } => {
                if idx >= *len {
                    return CellRef::Null;
                }
                if let Some(bm) = validity {
                    if !bm.is_valid(idx) {
                        return CellRef::Null;
                    }
                }
                let Some(&start_u32) = offsets.get(idx) else {
                    return CellRef::Null;
                };
                let Some(&end_u32) = offsets.get(idx + 1) else {
                    return CellRef::Null;
                };
                data.get(start_u32 as usize..end_u32 as usize)
                    .map_or(CellRef::Null, CellRef::Str)
            }
            Self::Bytes { values, validity } => {
                if !Self::is_valid(validity, idx) {
                    return CellRef::Null;
                }
                values
                    .get(idx)
                    .map_or(CellRef::Null, |b| CellRef::Bytes(b.as_slice()))
            }
        }
    }

    /// Converts heap-heavy `ColumnData::Strings` (`Vec<String>`) into contiguous `CompactStrings` in-place.
    pub fn compact_in_place(&mut self) {
        if let Self::Strings { values, validity } = self {
            let total_bytes: usize = values.iter().map(String::len).sum();
            if total_bytes <= u32::MAX as usize {
                let mut builder = CompactStringBuilder::with_capacity(values.len(), total_bytes);
                for (i, s) in values.iter().enumerate() {
                    let valid = validity
                        .as_ref()
                        .and_then(|v| v.get(i).copied())
                        .unwrap_or(true);
                    if valid {
                        builder.push_str(s);
                    } else {
                        builder.push_null();
                    }
                }
                *self = builder.finish();
            }
        }
    }

    /// Extracts non-null `i64` sample values (strictly skipping `Null` validity slots) for timestamp inference.
    pub fn valid_i64_samples(&self, max_samples: usize) -> Vec<i64> {
        if !matches!(self, Self::Int64 { .. } | Self::UInt64 { .. }) {
            return Vec::new();
        }
        let limit = self.len().min(max_samples);
        let mut out = Vec::with_capacity(limit);
        for i in 0..self.len() {
            if out.len() >= max_samples {
                break;
            }
            match self.cell_at(i) {
                CellRef::Int64(v) => out.push(v),
                CellRef::UInt64(u) => {
                    if let Ok(v) = i64::try_from(u) {
                        out.push(v);
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Extracts non-null `f64` sample values (strictly skipping `Null` validity slots) for timestamp inference.
    pub fn valid_f64_samples(&self, max_samples: usize) -> Vec<f64> {
        if !matches!(self, Self::Float64 { .. } | Self::Float32 { .. }) {
            return Vec::new();
        }
        let limit = self.len().min(max_samples);
        let mut out = Vec::with_capacity(limit);
        for i in 0..self.len() {
            if out.len() >= max_samples {
                break;
            }
            match self.cell_at(i) {
                CellRef::Float64(v) => out.push(v),
                CellRef::Float32(v) => out.push(f64::from(v)),
                _ => {}
            }
        }
        out
    }

    /// Estimates actual heap memory footprint of this column slice.
    pub fn approx_heap_bytes(&self) -> usize {
        match self {
            Self::Nulls(_) => 16,
            Self::Bool { values, validity } => {
                values.len() + validity.as_ref().map_or(0, Vec::len)
            }
            Self::Int64 { values, validity } => {
                values.len() * 8 + validity.as_ref().map_or(0, Vec::len)
            }
            Self::UInt64 { values, validity } => {
                values.len() * 8 + validity.as_ref().map_or(0, Vec::len)
            }
            Self::Float64 { values, validity } => {
                values.len() * 8 + validity.as_ref().map_or(0, Vec::len)
            }
            Self::Float32 { values, validity } => {
                values.len() * 4 + validity.as_ref().map_or(0, Vec::len)
            }
            Self::Strings { values, validity } => {
                values.iter().map(|s| 24 + s.capacity()).sum::<usize>()
                    + validity.as_ref().map_or(0, Vec::len)
            }
            Self::CompactStrings {
                data,
                offsets,
                validity,
                ..
            } => {
                data.len()
                    + offsets.len() * 4
                    + validity.as_ref().map_or(0, ValidityBitmap::approx_heap_bytes)
            }
            Self::Bytes { values, validity } => {
                values.iter().map(|b| 24 + b.capacity()).sum::<usize>()
                    + validity.as_ref().map_or(0, Vec::len)
            }
        }
    }

    /// Extracts numeric values as `Vec<f64>` (invalid/null/non-numeric entries become `f64::NAN`,
    /// while string time/datetime literals parse into their numeric timestamp scale) for chart rendering.
    pub fn to_f64_vec(&self) -> Vec<f64> {
        let n = self.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let v = match self.cell_at(i) {
                CellRef::Float64(v) => v,
                CellRef::Float32(v) => f64::from(v),
                CellRef::Int64(v) => v as f64,
                CellRef::UInt64(v) => v as f64,
                CellRef::Bool(b) => {
                    if b {
                        1.0
                    } else {
                        0.0
                    }
                }
                CellRef::Str(s) => {
                    crate::format::parse_any_timestamp_str(s).map_or(f64::NAN, |(_, v, _)| v as f64)
                }
                CellRef::Null | CellRef::Bytes(_) => f64::NAN,
            };
            out.push(v);
        }
        out
    }

    /// Extracts optional `i64` values (e.g. timestamps, including string time literals) for OHLCV bar construction.
    pub fn to_opt_i64_vec(&self) -> Vec<Option<i64>> {
        let n = self.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let v = match self.cell_at(i) {
                CellRef::Int64(v) => Some(v),
                CellRef::UInt64(v) => i64::try_from(v).ok(),
                CellRef::Float64(v) if v.is_finite() => Some(v as i64),
                CellRef::Str(s) => crate::format::parse_any_timestamp_str(s).map(|(_, v, _)| v),
                _ => None,
            };
            out.push(v);
        }
        out
    }
}

/// Request for a 2D viewport block of rows and projected columns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SliceRequest {
    pub address: DatasetAddress,
    pub row_offset: usize,
    pub row_limit: usize,
    /// `None` means read all columns; `Some(indices)` projects only visible + frozen columns.
    pub col_indices: Option<Vec<usize>>,
}

/// Returned viewport data block held purely in memory after releasing file handles.
#[derive(Debug, Clone)]
pub struct TableSlice {
    pub address: DatasetAddress,
    pub file_stamp: FileStamp,
    pub row_offset: usize,
    pub row_count: usize,
    pub total_rows: usize,
    pub col_indices: Vec<usize>,
    pub columns: Vec<ColumnData>,
}

impl TableSlice {
    pub fn compact_in_place(&mut self) {
        for col in &mut self.columns {
            col.compact_in_place();
        }
    }

    pub fn approx_heap_bytes(&self) -> usize {
        128 + self.col_indices.len() * 8
            + self
                .columns
                .iter()
                .map(ColumnData::approx_heap_bytes)
                .sum::<usize>()
    }
}

/// Cipher selection for encrypted SQLite databases (`SQLite3MultipleCiphers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SqliteCipherChoice {
    /// Automatically probes SQLCipher v4, ChaCha20 (sqleet), wxSQLite3 AES-256/128,
    /// SQLCipher v3/v2/v1, RC4, and Ascon-128.
    #[default]
    Auto,
    SqlCipher4,
    SqlCipher3,
    ChaCha20,
    Aes256Cbc,
    Aes128Cbc,
    Rc4,
    Ascon128,
}

impl SqliteCipherChoice {
    pub const ALL: &'static [Self] = &[
        Self::Auto,
        Self::SqlCipher4,
        Self::SqlCipher3,
        Self::ChaCha20,
        Self::Aes256Cbc,
        Self::Aes128Cbc,
        Self::Rc4,
        Self::Ascon128,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto Detect",
            Self::SqlCipher4 => "SQLCipher v4",
            Self::SqlCipher3 => "SQLCipher v3",
            Self::ChaCha20 => "ChaCha20 (sqleet)",
            Self::Aes256Cbc => "AES-256 CBC",
            Self::Aes128Cbc => "AES-128 CBC",
            Self::Rc4 => "RC4 (System.Data.SQLite)",
            Self::Ascon128 => "Ascon-128",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::SqlCipher4 => "SQLCipher 4",
            Self::SqlCipher3 => "SQLCipher 3",
            Self::ChaCha20 => "ChaCha20",
            Self::Aes256Cbc => "AES-256",
            Self::Aes128Cbc => "AES-128",
            Self::Rc4 => "RC4",
            Self::Ascon128 => "Ascon-128",
        }
    }
}

/// In-memory decryption key supplied by the user for an encrypted SQLite database (never persisted to disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqliteKeyConfig {
    pub passphrase: String,
    pub cipher: SqliteCipherChoice,
    pub is_raw_hex: bool,
}

/// Candlestick up/down color convention (default: China market Red-Up / Green-Down).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CandleColorScheme {
    #[default]
    RedUpGreenDown,
    GreenUpRedDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChartPoint {
    pub x: f64,
    pub y: f64,
    pub source_row: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OhlcvBar {
    pub source_row_start: usize,
    pub source_row_end: usize,
    pub timestamp_raw: Option<i64>,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ChartSeriesKind {
    Line {
        x_col: Option<usize>,
        y_cols: Vec<usize>,
    },
    Candlestick {
        time_col: Option<usize>,
        open_col: usize,
        high_col: usize,
        low_col: usize,
        close_col: usize,
        volume_col: Option<usize>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChartSeriesRequest {
    pub address: DatasetAddress,
    pub row_start: usize,
    pub row_end: Option<usize>,
    pub target_buckets: usize,
    pub kind: ChartSeriesKind,
}

#[derive(Debug, Clone)]
pub enum ChartDataResult {
    Lines {
        address: DatasetAddress,
        total_rows_scanned: usize,
        downsampled: bool,
        series: Vec<(String, Vec<ChartPoint>)>,
    },
    Candles {
        address: DatasetAddress,
        total_rows_scanned: usize,
        downsampled: bool,
        bars: Vec<OhlcvBar>,
    },
}

/// Stateless, lock-free engine trait implemented by `qpeek-hdf5`, `qpeek-parquet`, and `qpeek-pickle`.
///
/// **Zero-Hold Handle Contract**:
/// Implementations MUST NOT retain open OS `File` handles or `mmap` mappings across calls.
/// Every method opens the file with shared read access, extracts requested metadata/slices into
/// memory, and closes the OS file handle before returning.
pub trait DataSource: Send + Sync {
    fn format(&self) -> FileFormat;

    /// Inspects top-level internal nodes of `path` and returns `(FileStamp, children)`.
    fn inspect_file_tree(
        &self,
        path: &std::path::Path,
    ) -> QpeekResult<(FileStamp, Vec<TreeNode>)>;

    /// Loads schema, attributes, and column statistics for `address`.
    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta>;

    /// Reads a viewport window of rows and columns into memory and immediately releases the file.
    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice>;

    /// Reads and (when rows > 5,000) MinMax-downsamples series data for `[Chart]`.
    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult>;

    /// Inspects direct children of a lazy `TreeNodeKind::Group` (e.g. HDF5 subgroup on SMB).
    fn inspect_group_children(&self, _address: &DatasetAddress) -> QpeekResult<Vec<TreeNode>> {
        Ok(Vec::new())
    }

    /// Completes any deferred background indexing (e.g. progressive large CSV/JSONL row indexing)
    /// and returns `Some((exact_total_rows, stamp, updated_storage_summary))` when newly completed.
    fn finalize_background_index(
        &self,
        _address: &DatasetAddress,
    ) -> QpeekResult<Option<(usize, FileStamp, Option<String>)>> {
        Ok(None)
    }

    /// Purges any in-memory caches (called on `F5` / `Ctrl+R` hot reload).
    fn invalidate_cache(&self, _path: Option<&std::path::Path>) {}

    /// Purges cached entries located inside `dir_prefix` without evicting unrelated open files.
    fn invalidate_cache_prefix(&self, _dir_prefix: &std::path::Path) {}

    /// Supplies or clears an in-memory decryption credential for an encrypted database file.
    fn set_database_key(
        &self,
        _path: &std::path::Path,
        _key: Option<SqliteKeyConfig>,
    ) -> QpeekResult<()> {
        Ok(())
    }
}
