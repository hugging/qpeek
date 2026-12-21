use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock};

use qpeek_core::{
    open_leased_readonly, ColumnData, CompactStringBuilder, LogicalType, QpeekError, QpeekResult,
    Slice3DSpec, TimestampEncoding,
};

use crate::vm::VmVal;

/// Maximum single `FileByteRange` eligible for whole-block LRU caching (32 MB).
/// Larger single arrays (e.g. a 2 GB monolithic ndarray) use direct seek-window reads instead.
const MAX_CACHEABLE_RANGE_BYTES: usize = 32 * 1024 * 1024;
/// Total RAM budget for the on-demand Pickle `FileByteRange` block cache (64 MB).
const MAX_RANGE_CACHE_TOTAL_BYTES: usize = 64 * 1024 * 1024;
const MAX_RANGE_CACHE_ENTRIES: usize = 8;

/// Lazy on-disk byte range for large `BINBYTES` / `BINBYTES8` / `BYTEARRAY8` payloads
/// inside uncompressed `.pkl` files — keeps 5~10 GB pickles at `< 100 MB` RAM and 0 open handles!
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileByteRange {
    pub path: Arc<PathBuf>,
    pub offset: u64,
    pub len: usize,
}

impl FileByteRange {
    /// Opens the backing `.pkl` with `FILE_SHARE_READ | WRITE | DELETE`, reads `[rel_offset .. rel_offset + read_len]`,
    /// and immediately drops the OS file handle.
    pub fn read_window_unlocked(&self, rel_offset: usize, read_len: usize) -> QpeekResult<Vec<u8>> {
        if rel_offset >= self.len || read_len == 0 {
            return Ok(Vec::new());
        }
        let actual_len = read_len.min(self.len - rel_offset);
        let file = open_leased_readonly(&self.path)?;
        let mut buf = vec![0u8; actual_len];
        file.read_exact_at(self.offset.saturating_add(rel_offset as u64), &mut buf)
            .map_err(|source| QpeekError::io(self.path.as_ref(), source))?;
        drop(file);
        Ok(buf)
    }

    pub fn read_all_unlocked(&self) -> QpeekResult<Vec<u8>> {
        self.read_window_unlocked(0, self.len)
    }

    /// Loads and caches the full block when `self.len <= 32 MB` so slicing 335 columns from one
    /// DataFrame's `BlockManager` 2D array does a single OS file open instead of 335 syscalls!
    pub fn load_cached_if_small(&self) -> Option<Arc<Vec<u8>>> {
        if self.len > MAX_CACHEABLE_RANGE_BYTES {
            return None;
        }
        let cache = file_range_cache();
        let key = (self.path.as_ref().clone(), self.offset, self.len);
        if let Ok(mut guard) = cache.lock() {
            if let Some(hit) = guard.get(&key) {
                return Some(hit);
            }
        }
        let bytes = self.read_all_unlocked().ok()?;
        let arc = Arc::new(bytes);
        if let Ok(mut guard) = cache.lock() {
            guard.insert(key, arc.clone());
        }
        Some(arc)
    }
}

#[derive(Default)]
struct FileRangeLru {
    map: HashMap<(PathBuf, u64, usize), Arc<Vec<u8>>>,
    order: VecDeque<(PathBuf, u64, usize)>,
    total_bytes: usize,
}

impl FileRangeLru {
    fn get(&mut self, key: &(PathBuf, u64, usize)) -> Option<Arc<Vec<u8>>> {
        let hit = self.map.get(key)?.clone();
        self.order.retain(|k| k != key);
        self.order.push_back(key.clone());
        Some(hit)
    }

    fn insert(&mut self, key: (PathBuf, u64, usize), val: Arc<Vec<u8>>) {
        if let Some(prev) = self.map.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.len());
            self.order.retain(|k| k != &key);
        }
        while !self.order.is_empty()
            && (self.order.len() >= MAX_RANGE_CACHE_ENTRIES
                || self.total_bytes + val.len() > MAX_RANGE_CACHE_TOTAL_BYTES)
        {
            if let Some(evict) = self.order.pop_front() {
                if let Some(old) = self.map.remove(&evict) {
                    self.total_bytes = self.total_bytes.saturating_sub(old.len());
                }
            }
        }
        self.total_bytes += val.len();
        self.order.push_back(key.clone());
        self.map.insert(key, val);
    }

    fn invalidate(&mut self, path: Option<&Path>) {
        match path {
            Some(p) => {
                self.order.retain(|k| k.0 != p);
                self.map.retain(|k, _| k.0 != p);
                self.total_bytes = self.map.values().map(|v| v.len()).sum();
            }
            None => {
                self.map.clear();
                self.order.clear();
                self.total_bytes = 0;
            }
        }
    }
    fn invalidate_prefix(&mut self, dir_prefix: &Path) {
        self.order.retain(|k| !k.0.starts_with(dir_prefix));
        self.map.retain(|k, _| !k.0.starts_with(dir_prefix));
        self.total_bytes = self.map.values().map(|v| v.len()).sum();
    }
}

fn file_range_cache() -> &'static Mutex<FileRangeLru> {
    static CACHE: OnceLock<Mutex<FileRangeLru>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(FileRangeLru::default()))
}

/// Clears cached on-demand `FileByteRange` blocks (called on `F5` / `Ctrl+R` hot reload).
pub fn invalidate_file_range_cache(path: Option<&Path>) {
    if let Ok(mut guard) = file_range_cache().lock() {
        guard.invalidate(path);
    }
}

pub fn invalidate_file_range_cache_prefix(dir_prefix: &Path) {
    if let Ok(mut guard) = file_range_cache().lock() {
        guard.invalidate_prefix(dir_prefix);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
    NotApplicable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumpyScalarKind {
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float16,
    Float32,
    Float64,
    Bytes(usize),
    Unicode(usize), // elsize in bytes (4 bytes per UCS-4 code point)
    Datetime64(TimestampEncoding),
    Timedelta64,
    Object,
    Void(usize),
}

impl NumpyScalarKind {
    pub fn elem_byte_size(&self) -> usize {
        match self {
            Self::Bool | Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 | Self::Float16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 => 4,
            Self::Int64
            | Self::UInt64
            | Self::Float64
            | Self::Datetime64(_)
            | Self::Timedelta64 => 8,
            Self::Bytes(n) | Self::Unicode(n) | Self::Void(n) => *n,
            Self::Object => 0,
        }
    }

    pub fn to_logical_and_ts(&self) -> (LogicalType, Option<TimestampEncoding>) {
        match self {
            Self::Bool => (LogicalType::Boolean, None),
            Self::Int8 | Self::Int16 | Self::Int32 | Self::Int64 | Self::Timedelta64 => {
                (LogicalType::Int64, None)
            }
            Self::UInt8 | Self::UInt16 | Self::UInt32 | Self::UInt64 => {
                (LogicalType::UInt64, None)
            }
            Self::Float16 | Self::Float32 => (LogicalType::Float32, None),
            Self::Float64 => (LogicalType::Float64, None),
            Self::Bytes(n) => (LogicalType::FixedBytes(*n), None),
            Self::Unicode(_) => (LogicalType::Utf8, None),
            Self::Datetime64(enc) => (LogicalType::TimestampNs { tz: None }, Some(*enc)),
            Self::Object => (LogicalType::Utf8, None),
            Self::Void(n) => (LogicalType::FixedBytes(*n), None),
        }
    }
}

/// Structured/record field inside a NumPy structured `dtype` (analogous to HDF5 Compound).
#[derive(Debug, Clone)]
pub struct NumpyStructField {
    pub name: String,
    pub dtype: NumpyDtypeState,
    pub offset: usize,
}

#[derive(Debug, Clone)]
pub struct NumpyDtypeState {
    pub raw_descr: String,
    pub endian: Endian,
    pub kind: NumpyScalarKind,
    pub elsize: usize,
    pub struct_fields: Option<Vec<NumpyStructField>>,
}

impl NumpyDtypeState {
    pub fn parse(descr: &str) -> Self {
        let trimmed = descr.trim();
        let (endian, body) = match trimmed.as_bytes().first().copied() {
            Some(b'<') | Some(b'=') => (Endian::Little, &trimmed[1..]),
            Some(b'>') => (Endian::Big, &trimmed[1..]),
            Some(b'|') => (Endian::NotApplicable, &trimmed[1..]),
            _ => (Endian::Little, trimmed),
        };

        let kind = match body {
            "b1" | "?" | "bool" | "bool_" => NumpyScalarKind::Bool,
            "i1" | "b" | "int8" => NumpyScalarKind::Int8,
            "i2" | "h" | "int16" => NumpyScalarKind::Int16,
            "i4" | "i" | "l" | "int32" => NumpyScalarKind::Int32,
            "i8" | "q" | "int64" | "int_" => NumpyScalarKind::Int64,
            "u1" | "B" | "uint8" => NumpyScalarKind::UInt8,
            "u2" | "H" | "uint16" => NumpyScalarKind::UInt16,
            "u4" | "I" | "L" | "uint32" => NumpyScalarKind::UInt32,
            "u8" | "Q" | "uint64" => NumpyScalarKind::UInt64,
            "f2" | "e" | "float16" => NumpyScalarKind::Float16,
            "f4" | "f" | "float32" => NumpyScalarKind::Float32,
            "f8" | "d" | "float64" | "float_" => NumpyScalarKind::Float64,
            "O" | "O8" | "O4" | "object" | "str" => NumpyScalarKind::Object,
            s if s.starts_with("M8") || s.starts_with("datetime64") => {
                let enc = parse_datetime64_unit(s);
                NumpyScalarKind::Datetime64(enc)
            }
            s if s.starts_with("m8") || s.starts_with("timedelta64") => {
                NumpyScalarKind::Timedelta64
            }
            s if s.starts_with('S') || s.starts_with('a') => {
                let n = s[1..].parse::<usize>().unwrap_or(0);
                NumpyScalarKind::Bytes(n)
            }
            s if s.starts_with('U') => {
                let chars = s[1..].parse::<usize>().unwrap_or(0);
                NumpyScalarKind::Unicode(chars * 4)
            }
            s if s.starts_with('V') => {
                let n = s[1..].parse::<usize>().unwrap_or(0);
                NumpyScalarKind::Void(n)
            }
            _ => NumpyScalarKind::Object,
        };

        let elsize = kind.elem_byte_size();
        Self {
            raw_descr: trimmed.to_string(),
            endian,
            kind,
            elsize,
            struct_fields: None,
        }
    }
}

fn parse_datetime64_unit(s: &str) -> TimestampEncoding {
    if let Some(start) = s.find('[') {
        if let Some(end) = s[start + 1..].find(']') {
            let unit = &s[start + 1..start + 1 + end];
            return match unit {
                "s" => TimestampEncoding::CivilSec,
                "ms" => TimestampEncoding::CivilMillis,
                "us" => TimestampEncoding::CivilMicros,
                "ns" => TimestampEncoding::CivilNanos,
                "D" => TimestampEncoding::EpochDays,
                _ => TimestampEncoding::CivilNanos,
            };
        }
    }
    TimestampEncoding::CivilNanos
}

#[derive(Debug, Clone)]
pub enum NumpyStorage {
    Empty,
    RawBytes(Arc<Vec<u8>>),
    FileBytes(FileByteRange),
    Objects(Vec<SimpleScalar>),
}

/// Thread-safe (`Send + Sync`) representation of elements in a `dtype=object` NumPy array.
#[derive(Debug, Clone)]
pub enum SimpleScalar {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Arc<str>),
    Bytes(Arc<Vec<u8>>),
}

impl SimpleScalar {
    pub fn from_vm(v: &VmVal) -> Self {
        match v {
            VmVal::None => Self::Null,
            VmVal::Bool(b) => Self::Bool(*b),
            VmVal::Int(i) => Self::Int(*i),
            VmVal::BigInt(s) => Self::Str(Arc::from(s.as_str())),
            VmVal::Float(f) if f.is_nan() => Self::Null,
            VmVal::Float(f) => Self::Float(*f),
            VmVal::String(s) => Self::Str(s.clone()),
            VmVal::Bytes(b) => Self::Bytes(b.clone()),
            VmVal::FileBytes(r) => Self::Str(Arc::from(format!("<{} bytes on disk>", r.len))),
            VmVal::Object(rc) => {
                let obj = rc.borrow();
                if obj.class_name.contains("NAType") || obj.class_name == "NaTType" {
                    Self::Null
                } else if obj.module.starts_with("pandas") && obj.class_name.contains("Timestamp") {
                    if let Some(ts_str) = format_pandas_timestamp_obj(&obj) {
                        Self::Str(Arc::from(ts_str))
                    } else {
                        Self::Str(Arc::from(format!("<{}>", obj.full_name())))
                    }
                } else {
                    Self::Str(Arc::from(format!("<{}>", obj.full_name())))
                }
            }
            other => Self::Str(Arc::from(format!("{other:?}"))),
        }
    }
}

fn format_pandas_timestamp_obj(obj: &crate::vm::PyObjectInstance) -> Option<String> {
    // `pandas._libs.tslibs.timestamps._unpickle_timestamp(value, freq, tz, [reso])` -> args[0] is int64!
    let val = obj.args.first()?.as_i64()?;
    let has_tz = !matches!(obj.args.get(2), None | Some(VmVal::None));
    // Pandas 2.x/3.0 `_unpickle_timestamp` 4th arg `reso` (NPY_DATETIMEUNIT: 6=s, 7=ms, 8=us, 9=ns)
    let enc = match (has_tz, obj.args.get(3).and_then(VmVal::as_i64)) {
        (true, Some(6)) => TimestampEncoding::EpochSec,
        (true, Some(7)) => TimestampEncoding::EpochMillis,
        (true, Some(8)) => TimestampEncoding::EpochMicros,
        (true, _) => TimestampEncoding::EpochNanos,
        (false, Some(6)) => TimestampEncoding::CivilSec,
        (false, Some(7)) => TimestampEncoding::CivilMillis,
        (false, Some(8)) => TimestampEncoding::CivilMicros,
        (false, _) => TimestampEncoding::CivilNanos,
    };
    Some(qpeek_core::format_timestamp_i64(
        val,
        enc,
        qpeek_core::DisplayTimezone::UtcPlus8,
    ))
}

/// Thread-safe (`Send + Sync`) reconstructed NumPy `ndarray`.
#[derive(Debug, Clone)]
pub struct NumpyArrayState {
    pub shape: Vec<usize>,
    pub dtype: NumpyDtypeState,
    pub is_fortran: bool,
    pub storage: NumpyStorage,
}

impl NumpyArrayState {
    pub fn empty() -> Self {
        Self {
            shape: Vec::new(),
            dtype: NumpyDtypeState::parse("f8"),
            is_fortran: false,
            storage: NumpyStorage::Empty,
        }
    }

    pub fn total_elems(&self) -> usize {
        if self.shape.is_empty() {
            match &self.storage {
                NumpyStorage::Empty => 0,
                NumpyStorage::Objects(v) => v.len(),
                NumpyStorage::RawBytes(b) => {
                    if self.dtype.elsize > 0 {
                        b.len() / self.dtype.elsize
                    } else {
                        0
                    }
                }
                NumpyStorage::FileBytes(r) => {
                    if self.dtype.elsize > 0 {
                        r.len / self.dtype.elsize
                    } else {
                        0
                    }
                }
            }
        } else {
            self.shape.iter().copied().product()
        }
    }

    /// Extracts a 1D slice `[offset .. offset + limit]` as `ColumnData`.
    pub fn slice_1d(&self, offset: usize, limit: usize) -> ColumnData {
        let n = self.total_elems();
        if offset >= n || limit == 0 {
            return ColumnData::Nulls(0);
        }
        let count = limit.min(n - offset);
        let indices: Vec<usize> = (offset..offset + count).collect();
        self.gather_by_flat_indices(&indices)
    }

    /// Extracts one column `col_idx` from a 2D array of shape `[rows, cols]` (`axis_is_row_major_table == true`)
    /// OR from a Pandas `BlockManager` 2D block of shape `[n_block_cols, n_rows]` (`transposed == true`)!
    pub fn slice_2d_column(
        &self,
        col_idx: usize,
        row_offset: usize,
        row_limit: usize,
        transposed_block: bool,
    ) -> ColumnData {
        if self.shape.len() != 2 {
            return self.slice_1d(row_offset, row_limit);
        }
        let (d0, d1) = (self.shape[0], self.shape[1]);
        let total_rows = if transposed_block { d1 } else { d0 };
        let total_cols = if transposed_block { d0 } else { d1 };

        if col_idx >= total_cols || row_offset >= total_rows || row_limit == 0 {
            return ColumnData::Nulls(0);
        }
        let count = row_limit.min(total_rows - row_offset);
        let mut flat_indices = Vec::with_capacity(count);

        for r in row_offset..row_offset + count {
            let (i0, i1) = if transposed_block {
                (col_idx, r)
            } else {
                (r, col_idx)
            };
            let flat = if self.is_fortran {
                i0 + d0 * i1
            } else {
                i0 * d1 + i1
            };
            flat_indices.push(flat);
        }
        self.gather_by_flat_indices(&flat_indices)
    }

    /// Extracts one column `col_idx` from a 3D array `[d0, d1, d2]` sliced by `Slice3DSpec`.
    pub fn slice_3d_column(
        &self,
        spec: Slice3DSpec,
        col_idx: usize,
        row_offset: usize,
        row_limit: usize,
    ) -> ColumnData {
        if self.shape.len() != 3 {
            return ColumnData::Nulls(0);
        }
        let (d0, d1, d2) = (self.shape[0], self.shape[1], self.shape[2]);
        let axis = spec.fixed_axis.min(2);
        let fixed = spec.fixed_index.min(self.shape[axis].saturating_sub(1));
        let (rows, cols) = match axis {
            0 => (d1, d2),
            1 => (d0, d2),
            _ => (d0, d1),
        };
        if col_idx >= cols || row_offset >= rows || row_limit == 0 {
            return ColumnData::Nulls(0);
        }
        let count = row_limit.min(rows - row_offset);
        let mut flat_indices = Vec::with_capacity(count);
        for r in row_offset..row_offset + count {
            let (i0, i1, i2) = match axis {
                0 => (fixed, r, col_idx),
                1 => (r, fixed, col_idx),
                _ => (r, col_idx, fixed),
            };
            let flat = if self.is_fortran {
                i0 + d0 * (i1 + d1 * i2)
            } else {
                (i0 * d1 + i1) * d2 + i2
            };
            flat_indices.push(flat);
        }
        self.gather_by_flat_indices(&flat_indices)
    }

    /// Extracts one field `field_idx` of a 1D structured NumPy array (`struct_fields.is_some()`).
    pub fn slice_struct_field(
        &self,
        field_idx: usize,
        row_offset: usize,
        row_limit: usize,
    ) -> ColumnData {
        let Some(fields) = &self.dtype.struct_fields else {
            return ColumnData::Nulls(0);
        };
        let Some(field) = fields.get(field_idx) else {
            return ColumnData::Nulls(0);
        };
        let stride = self.dtype.elsize;
        if stride == 0 {
            return ColumnData::Nulls(0);
        }
        match &self.storage {
            NumpyStorage::RawBytes(raw) => {
                let total_rows = raw.len() / stride;
                if row_offset >= total_rows || row_limit == 0 {
                    return ColumnData::Nulls(0);
                }
                let count = row_limit.min(total_rows - row_offset);
                decode_bytes_with_stride(raw, row_offset, count, stride, field.offset, &field.dtype)
            }
            NumpyStorage::FileBytes(range) => {
                let total_rows = range.len / stride;
                if row_offset >= total_rows || row_limit == 0 {
                    return ColumnData::Nulls(0);
                }
                let count = row_limit.min(total_rows - row_offset);
                if let Some(cached) = range.load_cached_if_small() {
                    return decode_bytes_with_stride(
                        &cached,
                        row_offset,
                        count,
                        stride,
                        field.offset,
                        &field.dtype,
                    );
                }
                let win_start = row_offset * stride;
                let win_len = count * stride;
                match range.read_window_unlocked(win_start, win_len) {
                    Ok(buf) => {
                        decode_bytes_with_stride(&buf, 0, count, stride, field.offset, &field.dtype)
                    }
                    Err(_) => ColumnData::Nulls(count),
                }
            }
            _ => ColumnData::Nulls(0),
        }
    }

    fn gather_by_flat_indices(&self, indices: &[usize]) -> ColumnData {
        let count = indices.len();
        match &self.storage {
            NumpyStorage::Empty => ColumnData::Nulls(count),
            NumpyStorage::Objects(objs) => {
                // Determine if all non-null items are ints, floats, bools, or general strings
                let mut values = Vec::with_capacity(count);
                let mut validity = vec![true; count];
                let mut any_null = false;

                for (pos, &idx) in indices.iter().enumerate() {
                    match objs.get(idx) {
                        None | Some(SimpleScalar::Null) => {
                            any_null = true;
                            validity[pos] = false;
                            values.push(String::new());
                        }
                        Some(SimpleScalar::Bool(b)) => values.push(b.to_string()),
                        Some(SimpleScalar::Int(i)) => values.push(i.to_string()),
                        Some(SimpleScalar::Float(f)) => {
                            values.push(qpeek_core::format_f64_value(*f, false).0)
                        }
                        Some(SimpleScalar::Str(s)) => values.push(s.to_string()),
                        Some(SimpleScalar::Bytes(b)) => {
                            values.push(qpeek_core::decode_bytes_utf8_or_gbk(b.as_slice()).into_owned())
                        }
                    }
                }
                ColumnData::Strings {
                    values,
                    validity: any_null.then_some(validity),
                }
            }
            NumpyStorage::RawBytes(raw) => decode_indexed_bytes(raw, indices, &self.dtype),
            NumpyStorage::FileBytes(range) => {
                if count == 0 || self.dtype.elsize == 0 {
                    return ColumnData::Nulls(count);
                }
                if let Some(cached) = range.load_cached_if_small() {
                    return decode_indexed_bytes(&cached, indices, &self.dtype);
                }
                // Huge monolithic ndarray (> 32 MB): read only the exact `[min_byte .. max_byte]` window!
                let elsize = self.dtype.elsize;
                let mut min_byte = usize::MAX;
                let mut max_end = 0usize;
                for &idx in indices {
                    let b = idx.saturating_mul(elsize);
                    min_byte = min_byte.min(b);
                    max_end = max_end.max(b.saturating_add(elsize));
                }
                if min_byte >= range.len || max_end <= min_byte {
                    return ColumnData::Nulls(count);
                }
                let span = max_end.min(range.len) - min_byte;
                if span <= 32 * 1024 * 1024 {
                    if let Ok(buf) = range.read_window_unlocked(min_byte, span) {
                        let rel_offsets: Vec<usize> = indices
                            .iter()
                            .map(|&i| i.saturating_mul(elsize).saturating_sub(min_byte))
                            .collect();
                        return decode_at_byte_offsets(&buf, &rel_offsets, &self.dtype);
                    }
                    return ColumnData::Nulls(count);
                }
                // Extreme scattered strided read across > 32 MB: gather element-by-element via leased handle
                let Ok(file) = open_leased_readonly(&range.path) else {
                    return ColumnData::Nulls(count);
                };
                let mut packed = vec![0u8; count * elsize];
                let mut rel_offsets = Vec::with_capacity(count);
                for (pos, &idx) in indices.iter().enumerate() {
                    let b = idx.saturating_mul(elsize);
                    if b + elsize <= range.len {
                        let _ = file.read_exact_at(
                            range.offset + b as u64,
                            &mut packed[pos * elsize..(pos + 1) * elsize],
                        );
                    }
                    rel_offsets.push(pos * elsize);
                }
                drop(file);
                decode_at_byte_offsets(&packed, &rel_offsets, &self.dtype)
            }
        }
    }
}

fn decode_bytes_with_stride(
    raw: &[u8],
    row_offset: usize,
    count: usize,
    stride: usize,
    field_offset: usize,
    dtype: &NumpyDtypeState,
) -> ColumnData {
    let mut byte_offsets = Vec::with_capacity(count);
    for r in row_offset..row_offset + count {
        byte_offsets.push(r * stride + field_offset);
    }
    decode_at_byte_offsets(raw, &byte_offsets, dtype)
}

fn decode_indexed_bytes(raw: &[u8], indices: &[usize], dtype: &NumpyDtypeState) -> ColumnData {
    let elsize = dtype.elsize;
    if elsize == 0 {
        return ColumnData::Nulls(indices.len());
    }
    let byte_offsets: Vec<usize> = indices.iter().map(|&i| i * elsize).collect();
    decode_at_byte_offsets(raw, &byte_offsets, dtype)
}

fn decode_at_byte_offsets(
    raw: &[u8],
    byte_offsets: &[usize],
    dtype: &NumpyDtypeState,
) -> ColumnData {
    let n = byte_offsets.len();
    let be = dtype.endian == Endian::Big;

    match dtype.kind {
        NumpyScalarKind::Bool => {
            let values = byte_offsets
                .iter()
                .map(|&p| raw.get(p).copied().unwrap_or(0) != 0)
                .collect();
            ColumnData::Bool {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Int8 => {
            let values = byte_offsets
                .iter()
                .map(|&p| i64::from(raw.get(p).copied().unwrap_or(0) as i8))
                .collect();
            ColumnData::Int64 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Int16 => {
            let values = byte_offsets
                .iter()
                .map(|&p| {
                    let s = raw.get(p..p + 2).unwrap_or(&[0, 0]);
                    let v = if be {
                        i16::from_be_bytes([s[0], s[1]])
                    } else {
                        i16::from_le_bytes([s[0], s[1]])
                    };
                    i64::from(v)
                })
                .collect();
            ColumnData::Int64 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Int32 => {
            let values = byte_offsets
                .iter()
                .map(|&p| {
                    let s = raw.get(p..p + 4).unwrap_or(&[0; 4]);
                    let arr: [u8; 4] = s.try_into().unwrap();
                    let v = if be {
                        i32::from_be_bytes(arr)
                    } else {
                        i32::from_le_bytes(arr)
                    };
                    i64::from(v)
                })
                .collect();
            ColumnData::Int64 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Int64 | NumpyScalarKind::Timedelta64 => {
            let mut values = Vec::with_capacity(n);
            let mut validity = vec![true; n];
            let mut any_nat = false;
            let is_td = dtype.kind == NumpyScalarKind::Timedelta64;
            for (pos, &p) in byte_offsets.iter().enumerate() {
                let s = raw.get(p..p + 8).unwrap_or(&[0; 8]);
                let arr: [u8; 8] = s.try_into().unwrap();
                let v = if be {
                    i64::from_be_bytes(arr)
                } else {
                    i64::from_le_bytes(arr)
                };
                if is_td && v == i64::MIN {
                    any_nat = true;
                    validity[pos] = false;
                }
                values.push(v);
            }
            ColumnData::Int64 {
                values,
                validity: any_nat.then_some(validity),
            }
        }
        NumpyScalarKind::Datetime64(_) => {
            let mut values = Vec::with_capacity(n);
            let mut validity = vec![true; n];
            let mut any_nat = false;
            for (pos, &p) in byte_offsets.iter().enumerate() {
                let s = raw.get(p..p + 8).unwrap_or(&[0; 8]);
                let arr: [u8; 8] = s.try_into().unwrap();
                let v = if be {
                    i64::from_be_bytes(arr)
                } else {
                    i64::from_le_bytes(arr)
                };
                // NumPy / Pandas `NaT` is `i64::MIN`
                if v == i64::MIN {
                    any_nat = true;
                    validity[pos] = false;
                }
                values.push(v);
            }
            ColumnData::Int64 {
                values,
                validity: any_nat.then_some(validity),
            }
        }
        NumpyScalarKind::UInt8 => {
            let values = byte_offsets
                .iter()
                .map(|&p| u64::from(raw.get(p).copied().unwrap_or(0)))
                .collect();
            ColumnData::UInt64 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::UInt16 => {
            let values = byte_offsets
                .iter()
                .map(|&p| {
                    let s = raw.get(p..p + 2).unwrap_or(&[0; 2]);
                    let v = if be {
                        u16::from_be_bytes([s[0], s[1]])
                    } else {
                        u16::from_le_bytes([s[0], s[1]])
                    };
                    u64::from(v)
                })
                .collect();
            ColumnData::UInt64 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::UInt32 => {
            let values = byte_offsets
                .iter()
                .map(|&p| {
                    let s = raw.get(p..p + 4).unwrap_or(&[0; 4]);
                    let arr: [u8; 4] = s.try_into().unwrap();
                    let v = if be {
                        u32::from_be_bytes(arr)
                    } else {
                        u32::from_le_bytes(arr)
                    };
                    u64::from(v)
                })
                .collect();
            ColumnData::UInt64 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::UInt64 => {
            let values = byte_offsets
                .iter()
                .map(|&p| {
                    let s = raw.get(p..p + 8).unwrap_or(&[0; 8]);
                    let arr: [u8; 8] = s.try_into().unwrap();
                    if be {
                        u64::from_be_bytes(arr)
                    } else {
                        u64::from_le_bytes(arr)
                    }
                })
                .collect();
            ColumnData::UInt64 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Float16 => {
            let values = byte_offsets
                .iter()
                .map(|&p| {
                    let s = raw.get(p..p + 2).unwrap_or(&[0; 2]);
                    let bits = if be {
                        u16::from_be_bytes([s[0], s[1]])
                    } else {
                        u16::from_le_bytes([s[0], s[1]])
                    };
                    f16_bits_to_f32(bits)
                })
                .collect();
            ColumnData::Float32 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Float32 => {
            let values = byte_offsets
                .iter()
                .map(|&p| {
                    let s = raw.get(p..p + 4).unwrap_or(&[0; 4]);
                    let arr: [u8; 4] = s.try_into().unwrap();
                    if be {
                        f32::from_be_bytes(arr)
                    } else {
                        f32::from_le_bytes(arr)
                    }
                })
                .collect();
            ColumnData::Float32 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Float64 => {
            let values = byte_offsets
                .iter()
                .map(|&p| {
                    let s = raw.get(p..p + 8).unwrap_or(&[0; 8]);
                    let arr: [u8; 8] = s.try_into().unwrap();
                    if be {
                        f64::from_be_bytes(arr)
                    } else {
                        f64::from_le_bytes(arr)
                    }
                })
                .collect();
            ColumnData::Float64 {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Bytes(len) | NumpyScalarKind::Void(len) => {
            let values = byte_offsets
                .iter()
                .map(|&p| raw.get(p..p + len).unwrap_or(&[]).to_vec())
                .collect();
            ColumnData::Bytes {
                values,
                validity: None,
            }
        }
        NumpyScalarKind::Unicode(byte_len) => {
            let mut builder = CompactStringBuilder::with_capacity(n, n * (byte_len / 4).min(32));
            for &p in byte_offsets {
                let slice = raw.get(p..p + byte_len).unwrap_or(&[]);
                let decoded = decode_ucs4_slice(slice, be);
                builder.push_str(&decoded);
            }
            builder.finish()
        }
        NumpyScalarKind::Object => ColumnData::Nulls(n),
    }
}

fn decode_ucs4_slice(bytes: &[u8], be: bool) -> String {
    let mut chars = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let code = if be {
            u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        } else {
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        };
        if let Some(ch) = char::from_u32(code) {
            chars.push(ch);
        }
    }
    while chars.last() == Some(&'\0') {
        chars.pop();
    }
    chars.into_iter().collect()
}

/// Pure-Rust IEEE-754 binary16 -> binary32 conversion.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16
            let val = (mant as f32) * 2.0_f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Recognizes both NumPy 1.x (`numpy.core.*`) and NumPy 2.x (`numpy._core.*`, `numpy`).
pub fn is_numpy_module(module: &str) -> bool {
    module == "numpy" || module.starts_with("numpy.core") || module.starts_with("numpy._core")
}

pub fn construct_numpy_dtype(args: &[VmVal]) -> VmVal {
    let descr = args.first().and_then(VmVal::as_str).unwrap_or("O");
    VmVal::NumpyDtype(Rc::new(RefCell::new(NumpyDtypeState::parse(descr))))
}

/// Applies `dtype.__setstate__((version, endian, subdescr, names, fields, elsize, alignment, flags, [meta]))`.
pub fn apply_numpy_dtype_build(dtype: &mut NumpyDtypeState, state: &VmVal) {
    let Some(items) = state.as_tuple_or_list_vec() else {
        return;
    };
    if items.len() < 8 {
        return;
    }

    if let Some(endian_str) = items[1].as_str() {
        dtype.endian = match endian_str {
            ">" => Endian::Big,
            "|" => Endian::NotApplicable,
            _ => Endian::Little,
        };
    }

    if let Some(elsize) = items[5].as_i64() {
        if elsize > 0 {
            let sz = elsize as usize;
            dtype.elsize = sz;
            match &mut dtype.kind {
                NumpyScalarKind::Bytes(n) | NumpyScalarKind::Void(n) => *n = sz,
                NumpyScalarKind::Unicode(n) => *n = sz,
                _ => {}
            }
        }
    }

    // Structured / Compound NumPy dtype (`names` tuple + `fields` dict `{name: (field_dtype, offset)}`)
    if let Some(names) = items[3].as_tuple_or_list_vec() {
        if let VmVal::Dict(fields_rc) = &items[4] {
            let fields_map = fields_rc.borrow();
            let mut struct_fields = Vec::with_capacity(names.len());
            for name_val in names {
                let Some(fname) = name_val.as_str() else {
                    continue;
                };
                if let Some((_, entry)) = fields_map.iter().find(|(k, _)| k.as_str() == Some(fname))
                {
                    if let Some(pair) = entry.as_tuple_or_list_vec() {
                        if pair.len() >= 2 {
                            if let (VmVal::NumpyDtype(sub_dt), Some(off)) =
                                (&pair[0], pair[1].as_i64())
                            {
                                struct_fields.push(NumpyStructField {
                                    name: fname.to_string(),
                                    dtype: sub_dt.borrow().clone(),
                                    offset: off.max(0) as usize,
                                });
                            }
                        }
                    }
                }
            }
            if !struct_fields.is_empty() {
                dtype.struct_fields = Some(struct_fields);
            }
        }
    }

    // Datetime64 unit metadata in `items[8]` (`({"unit": "ns", "num": 1}, ...)`)
    if let Some(meta_item) = items.get(8) {
        let unit_opt = meta_item
            .dict_get_str("unit")
            .or_else(|| {
                meta_item
                    .as_tuple_or_list_vec()
                    .and_then(|v| v.into_iter().next())
                    .and_then(|first| first.dict_get_str("unit"))
            });
        if let Some(unit_str) = unit_opt.as_ref().and_then(VmVal::as_str) {
            if matches!(dtype.kind, NumpyScalarKind::Datetime64(_)) {
                let enc = match unit_str {
                    "s" => TimestampEncoding::CivilSec,
                    "ms" => TimestampEncoding::CivilMillis,
                    "us" => TimestampEncoding::CivilMicros,
                    "D" => TimestampEncoding::EpochDays,
                    _ => TimestampEncoding::CivilNanos,
                };
                dtype.kind = NumpyScalarKind::Datetime64(enc);
                dtype.raw_descr = format!("datetime64[{unit_str}]");
            }
        }
    }
}

pub fn construct_numpy_reconstruct(_args: &[VmVal]) -> VmVal {
    VmVal::NumpyArray(Rc::new(RefCell::new(NumpyArrayState::empty())))
}

/// Applies `ndarray.__setstate__((version, shape, dtype, is_fortran, raw_data))`.
pub fn apply_numpy_array_build(arr: &mut NumpyArrayState, state: VmVal) -> QpeekResult<()> {
    let Some(items) = state.as_tuple_or_list_vec() else {
        return Err(QpeekError::engine(
            "Pickle",
            "Invalid NumPy ndarray __setstate__ payload",
        ));
    };
    // Both 5-tuple `(version, shape, dtype, is_fortran, raw)` and 4-tuple `(shape, dtype, is_fortran, raw)` exist
    let offset = if items.len() >= 5 { 1 } else { 0 };
    if items.len() < offset + 4 {
        return Err(QpeekError::engine(
            "Pickle",
            "Truncated NumPy ndarray __setstate__ tuple",
        ));
    }

    if let Some(shape_vals) = items[offset].as_tuple_or_list_vec() {
        arr.shape = shape_vals
            .iter()
            .map(|v| v.as_i64().unwrap_or(0).max(0) as usize)
            .collect();
    }

    if let VmVal::NumpyDtype(dt_rc) = &items[offset + 1] {
        arr.dtype = dt_rc.borrow().clone();
    }

    arr.is_fortran = items[offset + 2].as_bool().unwrap_or(false);

    arr.storage = match &items[offset + 3] {
        VmVal::Bytes(b) => NumpyStorage::RawBytes(b.clone()),
        VmVal::FileBytes(r) => NumpyStorage::FileBytes(r.clone()),
        VmVal::String(latin1) => {
            let bytes: Vec<u8> = latin1.chars().map(|c| c as u8).collect();
            NumpyStorage::RawBytes(Arc::new(bytes))
        }
        VmVal::List(rc) => {
            let objs = rc.borrow().iter().map(SimpleScalar::from_vm).collect();
            NumpyStorage::Objects(objs)
        }
        VmVal::Tuple(v) => {
            let objs = v.iter().map(SimpleScalar::from_vm).collect();
            NumpyStorage::Objects(objs)
        }
        _ => NumpyStorage::Empty,
    };

    Ok(())
}

/// Handles NumPy 2.x / Protocol 5 `numpy._core.numeric._frombuffer(buf, dtype, shape, order)`.
pub fn construct_numpy_frombuffer(args: &[VmVal]) -> QpeekResult<VmVal> {
    if args.len() < 4 {
        return Err(QpeekError::engine(
            "Pickle",
            "Truncated numpy._frombuffer arguments",
        ));
    }
    let storage = match &args[0] {
        VmVal::Bytes(b) => NumpyStorage::RawBytes(b.clone()),
        VmVal::FileBytes(r) => NumpyStorage::FileBytes(r.clone()),
        VmVal::String(s) => NumpyStorage::RawBytes(Arc::new(s.chars().map(|c| c as u8).collect())),
        _ => NumpyStorage::Empty,
    };
    let dtype = match &args[1] {
        VmVal::NumpyDtype(rc) => rc.borrow().clone(),
        VmVal::String(s) => NumpyDtypeState::parse(s),
        _ => NumpyDtypeState::parse("f8"),
    };
    let shape = args[2]
        .as_tuple_or_list_vec()
        .unwrap_or_default()
        .iter()
        .map(|v| v.as_i64().unwrap_or(0).max(0) as usize)
        .collect();
    let is_fortran = args[3]
        .as_str()
        .is_some_and(|s| s.eq_ignore_ascii_case("F"));

    Ok(VmVal::NumpyArray(Rc::new(RefCell::new(NumpyArrayState {
        shape,
        dtype,
        is_fortran,
        storage,
    }))))
}

/// Reconstructs `numpy.core.multiarray.scalar(dtype, raw_bytes_or_val)`.
pub fn construct_numpy_scalar(args: &[VmVal]) -> VmVal {
    let Some(VmVal::NumpyDtype(dt_rc)) = args.first() else {
        return args.get(1).cloned().unwrap_or(VmVal::None);
    };
    let dt = dt_rc.borrow();
    let raw_bytes: Option<Vec<u8>> = match args.get(1) {
        Some(VmVal::Bytes(b)) => Some(b.as_ref().clone()),
        Some(VmVal::FileBytes(r)) => r.read_all_unlocked().ok(),
        Some(VmVal::String(s)) => Some(s.chars().map(|c| c as u8).collect()),
        _ => None,
    };
    let Some(raw) = raw_bytes else {
        return args.get(1).cloned().unwrap_or(VmVal::None);
    };

    let col = decode_at_byte_offsets(&raw, &[0], &dt);
    match col.cell_at(0) {
        qpeek_core::CellRef::Null => VmVal::None,
        qpeek_core::CellRef::Bool(b) => VmVal::Bool(b),
        qpeek_core::CellRef::Int64(v) => {
            if let NumpyScalarKind::Datetime64(enc) = dt.kind {
                VmVal::string(qpeek_core::format_timestamp_i64(
                    v,
                    enc,
                    qpeek_core::DisplayTimezone::UtcPlus8,
                ))
            } else {
                VmVal::Int(v)
            }
        }
        qpeek_core::CellRef::UInt64(v) => i64::try_from(v)
            .map(VmVal::Int)
            .unwrap_or_else(|_| VmVal::BigInt(v.to_string())),
        qpeek_core::CellRef::Float64(v) => VmVal::Float(v),
        qpeek_core::CellRef::Float32(v) => VmVal::Float(f64::from(v)),
        qpeek_core::CellRef::Str(s) => VmVal::string(s),
        qpeek_core::CellRef::Bytes(b) => {
            VmVal::string(qpeek_core::decode_bytes_utf8_or_gbk(b).as_ref())
        }
    }
}
