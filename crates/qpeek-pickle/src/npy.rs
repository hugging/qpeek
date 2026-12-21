//! Pure-Rust, Zero-Hold NumPy `.npy` (v1.0/v2.0/v3.0) and `.npz` (ZIP / ZIP64) engine.
//!
//! Reuses `qpeek-pickle`'s battle-tested `NumpyArrayState`, `NumpyDtypeState`, `FileByteRange`
//! lazy disk window slicing, 3D tensor axis slicing, compound struct decoding, and `PickleVm`
//! (for `allow_pickle=True` `dtype='|O'` arrays) with **zero extra Cargo dependencies**.

use std::collections::{HashMap, VecDeque};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use flate2::read::DeflateDecoder;
use qpeek_core::{
    clean_file_stem, detect_supported_file_fast, evict_file_leases, global_cache_record,
    global_cache_remove, global_cache_touch, has_symbol_column_hint, has_time_column_hint,
    infer_column_timestamp_encoding_f64, infer_column_timestamp_encoding_i64, open_shared_readonly,
    read_decoded_stream_unlocked, ChartDataResult, ChartSeriesKind, ChartSeriesRequest, ColumnData,
    ColumnRole, ColumnSchema, CompressionKind, DataSource, DatasetAddress, DatasetMeta, FileFormat,
    FileStamp, KeyValueAttr, LogicalType, OhlcvBar, QpeekError, QpeekResult, Slice3DSpec,
    SliceRequest, StreamingLineDownsampler, StreamingOhlcvDownsampler, TableSlice, TreeNode,
    TreeNodeKind, DEFAULT_MAX_DECOMPRESSED_BYTES,
};

use crate::numpy::{
    invalidate_file_range_cache, invalidate_file_range_cache_prefix, Endian, FileByteRange,
    NumpyArrayState, NumpyDtypeState, NumpyScalarKind, NumpyStorage, NumpyStructField,
    SimpleScalar,
};
use crate::vm::{PickleVm, VmVal};

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const MAX_CACHED_NUMPY_FILES: usize = 12;
const MAX_CACHED_NUMPY_BYTES: usize = 256 * 1024 * 1024;
const NPY_CHART_CHUNK_ROWS: usize = 16_384;

/// Parsed `.npy` header metadata.
#[derive(Debug, Clone)]
pub struct NpyHeader {
    pub major: u8,
    pub minor: u8,
    pub dtype: NumpyDtypeState,
    pub fortran_order: bool,
    pub shape: Vec<usize>,
    /// Byte offset from the start of the `.npy` stream where binary payload begins.
    pub data_offset: usize,
}

impl NpyHeader {
    pub fn total_elems(&self) -> usize {
        if self.shape.is_empty() {
            1
        } else {
            self.shape.iter().copied().product()
        }
    }
}

/// Parses an `.npy` header (v1.0 / v2.0 / v3.0) from any `Read` stream.
pub fn parse_npy_header_from_reader<R: Read>(reader: &mut R) -> QpeekResult<NpyHeader> {
    let mut magic_ver = [0u8; 8];
    reader
        .read_exact(&mut magic_ver)
        .map_err(|e| QpeekError::engine("NumPy", format!("Failed to read .npy magic: {e}")))?;

    if &magic_ver[0..6] != NPY_MAGIC {
        return Err(QpeekError::engine(
            "NumPy",
            "Invalid .npy header (missing \\x93NUMPY magic)",
        ));
    }

    let major = magic_ver[6];
    let minor = magic_ver[7];

    let (header_len, preamble_len) = match major {
        1 => {
            let mut len_buf = [0u8; 2];
            reader.read_exact(&mut len_buf).map_err(|e| {
                QpeekError::engine("NumPy", format!("Failed to read v1 header length: {e}"))
            })?;
            (u16::from_le_bytes(len_buf) as usize, 10usize)
        }
        2 | 3 => {
            let mut len_buf = [0u8; 4];
            reader.read_exact(&mut len_buf).map_err(|e| {
                QpeekError::engine("NumPy", format!("Failed to read v{major} header length: {e}"))
            })?;
            (u32::from_le_bytes(len_buf) as usize, 12usize)
        }
        other => {
            return Err(QpeekError::engine(
                "NumPy",
                format!("Unsupported .npy format version {other}.{minor}"),
            ));
        }
    };

    if header_len > 16 * 1024 * 1024 {
        return Err(QpeekError::engine(
            "NumPy",
            format!("Abnormally large .npy header ({header_len} bytes)"),
        ));
    }

    let mut hdr_bytes = vec![0u8; header_len];
    reader
        .read_exact(&mut hdr_bytes)
        .map_err(|e| QpeekError::engine("NumPy", format!("Failed to read .npy header dict: {e}")))?;

    let hdr_str = if major >= 3 {
        String::from_utf8_lossy(&hdr_bytes).into_owned()
    } else {
        // v1.0 / v2.0 headers are ASCII / Latin-1
        hdr_bytes.iter().map(|&b| b as char).collect()
    };

    let lit = parse_py_literal(hdr_str.trim())?;
    let PyLit::Dict(entries) = lit else {
        return Err(QpeekError::engine(
            "NumPy",
            "Expected Python dict literal in .npy header",
        ));
    };

    let mut descr_lit: Option<&PyLit> = None;
    let mut fortran_order = false;
    let mut shape: Option<Vec<usize>> = None;

    for (k, v) in &entries {
        if let PyLit::Str(key) = k {
            match key.as_str() {
                "descr" => descr_lit = Some(v),
                "fortran_order" => {
                    if let PyLit::Bool(b) = v {
                        fortran_order = *b;
                    }
                }
                "shape" => {
                    if let PyLit::Tuple(dims) | PyLit::List(dims) = v {
                        let mut parsed = Vec::with_capacity(dims.len());
                        for d in dims {
                            if let PyLit::Int(n) = d {
                                parsed.push((*n).max(0) as usize);
                            }
                        }
                        shape = Some(parsed);
                    }
                }
                _ => {}
            }
        }
    }

    let dtype = match descr_lit {
        Some(lit) => parse_dtype_from_literal(lit)?,
        None => {
            return Err(QpeekError::engine(
                "NumPy",
                "Missing 'descr' field in .npy header",
            ))
        }
    };

    let shape = shape.ok_or_else(|| {
        QpeekError::engine("NumPy", "Missing 'shape' field in .npy header")
    })?;

    Ok(NpyHeader {
        major,
        minor,
        dtype,
        fortran_order,
        shape,
        data_offset: preamble_len + header_len,
    })
}

// ============================================================================
// Lightweight Python Literal Parser for NPY Header Dicts (supports structured dtypes)
// ============================================================================

#[derive(Debug, Clone)]
enum PyLit {
    Dict(Vec<(PyLit, PyLit)>),
    List(Vec<PyLit>),
    Tuple(Vec<PyLit>),
    Str(String),
    Int(i64),
    Bool(bool),
    None,
}

struct PyLitParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PyLitParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> QpeekResult<PyLit> {
        let Some(ch) = self.peek() else {
            return Err(QpeekError::engine("NumPy", "Unexpected EOF in .npy header"));
        };
        match ch {
            b'{' => self.parse_dict(),
            b'[' => self.parse_list(),
            b'(' => self.parse_tuple(),
            b'\'' | b'"' => self.parse_str().map(PyLit::Str),
            b'-' | b'+' | b'0'..=b'9' => self.parse_int().map(PyLit::Int),
            b'b' if self.starts_with_bytes(b"b'") || self.starts_with_bytes(b"b\"") => {
                self.pos += 1;
                self.parse_str().map(PyLit::Str)
            }
            b'u' if self.starts_with_bytes(b"u'") || self.starts_with_bytes(b"u\"") => {
                self.pos += 1;
                self.parse_str().map(PyLit::Str)
            }
            _ => self.parse_ident(),
        }
    }

    fn starts_with_bytes(&self, pat: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(pat)
    }

    fn parse_dict(&mut self) -> QpeekResult<PyLit> {
        self.pos += 1; // '{'
        let mut items = Vec::new();
        loop {
            match self.peek() {
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                None => {
                    return Err(QpeekError::engine("NumPy", "Unterminated dict in .npy header"))
                }
                _ => {
                    let k = self.parse_val()?;
                    if self.peek() != Some(b':') {
                        return Err(QpeekError::engine("NumPy", "Expected ':' in .npy header dict"));
                    }
                    self.pos += 1;
                    let v = self.parse_val()?;
                    items.push((k, v));
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
            }
        }
        Ok(PyLit::Dict(items))
    }

    fn parse_list(&mut self) -> QpeekResult<PyLit> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            match self.peek() {
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                None => {
                    return Err(QpeekError::engine("NumPy", "Unterminated list in .npy header"))
                }
                _ => {
                    items.push(self.parse_val()?);
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
            }
        }
        Ok(PyLit::List(items))
    }

    fn parse_tuple(&mut self) -> QpeekResult<PyLit> {
        self.pos += 1; // '('
        let mut items = Vec::new();
        loop {
            match self.peek() {
                Some(b')') => {
                    self.pos += 1;
                    break;
                }
                None => {
                    return Err(QpeekError::engine("NumPy", "Unterminated tuple in .npy header"))
                }
                _ => {
                    items.push(self.parse_val()?);
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
            }
        }
        Ok(PyLit::Tuple(items))
    }

    fn parse_str(&mut self) -> QpeekResult<String> {
        let quote = self.bytes[self.pos];
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == quote {
                return Ok(out);
            }
            if b == b'\\' && self.pos < self.bytes.len() {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'\\' => out.push('\\'),
                    b'\'' => out.push('\''),
                    b'"' => out.push('"'),
                    b'x' if self.pos + 2 <= self.bytes.len() => {
                        if let Ok(hex_str) = std::str::from_utf8(&self.bytes[self.pos..self.pos + 2])
                        {
                            if let Ok(v) = u8::from_str_radix(hex_str, 16) {
                                out.push(v as char);
                                self.pos += 2;
                                continue;
                            }
                        }
                        out.push('x');
                    }
                    other => out.push(other as char),
                }
            } else {
                // Preserve UTF-8 multi-byte sequences cleanly
                let start = self.pos - 1;
                if b < 0x80 {
                    out.push(b as char);
                } else {
                    let s = std::str::from_utf8(&self.bytes[start..]).ok();
                    if let Some(ch) = s.and_then(|u| u.chars().next()) {
                        out.push(ch);
                        self.pos = start + ch.len_utf8();
                    } else {
                        out.push(b as char);
                    }
                }
            }
        }
        Err(QpeekError::engine("NumPy", "Unterminated string literal in .npy header"))
    }

    fn parse_int(&mut self) -> QpeekResult<i64> {
        let start = self.pos;
        if matches!(self.bytes.get(self.pos), Some(b'-' | b'+')) {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        // Optional Python 2 long suffix `L`
        let end = self.pos;
        if matches!(self.bytes.get(self.pos), Some(b'L' | b'l')) {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..end]).unwrap_or("0");
        s.parse::<i64>()
            .map_err(|_| QpeekError::engine("NumPy", format!("Invalid int '{s}' in .npy header")))
    }

    fn parse_ident(&mut self) -> QpeekResult<PyLit> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        let ident = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("");
        match ident {
            "True" => Ok(PyLit::Bool(true)),
            "False" => Ok(PyLit::Bool(false)),
            "None" => Ok(PyLit::None),
            other => Err(QpeekError::engine(
                "NumPy",
                format!("Unexpected token '{other}' in .npy header"),
            )),
        }
    }
}

fn parse_py_literal(src: &str) -> QpeekResult<PyLit> {
    let mut p = PyLitParser::new(src);
    p.parse_val()
}

fn parse_dtype_from_literal(lit: &PyLit) -> QpeekResult<NumpyDtypeState> {
    match lit {
        PyLit::Str(s) => Ok(NumpyDtypeState::parse(s)),
        PyLit::List(items) => {
            let mut fields = Vec::new();
            let mut offset = 0usize;
            for item in items {
                let PyLit::Tuple(elems) = item else {
                    continue;
                };
                if elems.len() < 2 {
                    continue;
                }
                let raw_name = match &elems[0] {
                    PyLit::Str(s) => s.clone(),
                    PyLit::Tuple(t) => t
                        .iter()
                        .rev()
                        .find_map(|x| match x {
                            PyLit::Str(s) if !s.is_empty() => Some(s.clone()),
                            _ => None,
                        })
                        .unwrap_or_default(),
                    _ => String::new(),
                };
                let sub_dtype = parse_dtype_from_literal(&elems[1])?;
                let sub_count: usize = match elems.get(2) {
                    None => 1,
                    Some(PyLit::Int(n)) => (*n).max(1) as usize,
                    Some(PyLit::Tuple(dims) | PyLit::List(dims)) => dims
                        .iter()
                        .filter_map(|d| match d {
                            PyLit::Int(n) => Some((*n).max(1) as usize),
                            _ => None,
                        })
                        .product::<usize>()
                        .max(1),
                    _ => 1,
                };
                let field_total_bytes = sub_dtype.elsize.saturating_mul(sub_count);

                // Void padding fields (`('', '|V4')`) advance offset without polluting columns
                if raw_name.is_empty() && matches!(sub_dtype.kind, NumpyScalarKind::Void(_)) {
                    offset = offset.saturating_add(field_total_bytes);
                    continue;
                }

                if let Some(nested) = &sub_dtype.struct_fields {
                    // Flatten nested struct fields with dotted prefix
                    for rep in 0..sub_count.min(32) {
                        let base_off = offset + rep * sub_dtype.elsize;
                        for nf in nested {
                            let fname = if sub_count == 1 {
                                format!("{raw_name}.{}", nf.name)
                            } else {
                                format!("{raw_name}[{rep}].{}", nf.name)
                            };
                            fields.push(NumpyStructField {
                                name: fname,
                                dtype: nf.dtype.clone(),
                                offset: base_off + nf.offset,
                            });
                        }
                    }
                } else if sub_count == 1 {
                    let fname = if raw_name.is_empty() {
                        format!("field_{}", fields.len())
                    } else {
                        raw_name
                    };
                    fields.push(NumpyStructField {
                        name: fname,
                        dtype: sub_dtype,
                        offset,
                    });
                } else if sub_count <= 64 {
                    let elsize = sub_dtype.elsize;
                    for k in 0..sub_count {
                        fields.push(NumpyStructField {
                            name: format!("{raw_name}[{k}]"),
                            dtype: sub_dtype.clone(),
                            offset: offset + k * elsize,
                        });
                    }
                } else {
                    fields.push(NumpyStructField {
                        name: format!("{raw_name}[{sub_count}]"),
                        dtype: NumpyDtypeState {
                            raw_descr: format!("|V{field_total_bytes}"),
                            endian: Endian::NotApplicable,
                            kind: NumpyScalarKind::Void(field_total_bytes),
                            elsize: field_total_bytes,
                            struct_fields: None,
                        },
                        offset,
                    });
                }

                offset = offset.saturating_add(field_total_bytes);
            }

            Ok(NumpyDtypeState {
                raw_descr: format!("struct({} fields, {}B)", fields.len(), offset),
                endian: Endian::Little,
                kind: NumpyScalarKind::Void(offset),
                elsize: offset,
                struct_fields: Some(fields),
            })
        }
        _ => Err(QpeekError::engine(
            "NumPy",
            "Unsupported 'descr' literal in .npy header",
        )),
    }
}

// ============================================================================
// Lightweight Read-Only ZIP / ZIP64 Central Directory Reader (for `.npz`)
// ============================================================================

#[derive(Debug, Clone)]
struct ZipEntryInfo {
    name: String,
    compression_method: u16,
    compressed_size: u64,
    uncompressed_size: u64,
    data_offset: u64,
}

fn read_le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_le_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Reads all ZIP/ZIP64 entries from a seekable reader (Zero-Hold compatible).
fn parse_zip_entries<R: Read + Seek>(reader: &mut R, file_len: u64) -> QpeekResult<Vec<ZipEntryInfo>> {
    if file_len < 22 {
        return Err(QpeekError::engine("NumPy", "File too small to be a valid .npz (ZIP) archive"));
    }

    let tail_len = file_len.min(65_557) as usize;
    let tail_start = file_len - tail_len as u64;
    reader
        .seek(SeekFrom::Start(tail_start))
        .map_err(|e| QpeekError::engine("NumPy", format!("ZIP seek failed: {e}")))?;
    let mut tail = vec![0u8; tail_len];
    reader
        .read_exact(&mut tail)
        .map_err(|e| QpeekError::engine("NumPy", format!("ZIP tail read failed: {e}")))?;

    // Scan backwards for EOCD signature PK\x05\x06 (0x06054b50)
    let mut eocd_rel: Option<usize> = None;
    for i in (0..=tail_len.saturating_sub(22)).rev() {
        if tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            let comment_len = read_le_u16(&tail, i + 20) as usize;
            if i + 22 + comment_len == tail_len {
                eocd_rel = Some(i);
                break;
            }
        }
    }
    let eocd_rel = eocd_rel
        .ok_or_else(|| QpeekError::engine("NumPy", "Missing ZIP End-Of-Central-Directory in .npz"))?;

    let mut cd_entries = read_le_u16(&tail, eocd_rel + 10) as u64;
    let mut cd_size = read_le_u32(&tail, eocd_rel + 12) as u64;
    let mut cd_offset = read_le_u32(&tail, eocd_rel + 16) as u64;

    // Check ZIP64 EOCD Locator (20 bytes immediately preceding EOCD)
    if (cd_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF)
        && eocd_rel >= 20
        && tail[eocd_rel - 20..eocd_rel - 16] == [0x50, 0x4b, 0x06, 0x07]
    {
        let zip64_eocd_off = read_le_u64(&tail, eocd_rel - 12);
        reader
            .seek(SeekFrom::Start(zip64_eocd_off))
            .map_err(|e| QpeekError::engine("NumPy", format!("ZIP64 seek failed: {e}")))?;
        let mut z64 = [0u8; 56];
        reader
            .read_exact(&mut z64)
            .map_err(|e| QpeekError::engine("NumPy", format!("ZIP64 read failed: {e}")))?;
        if z64[0..4] != [0x50, 0x4b, 0x06, 0x06] {
            return Err(QpeekError::engine("NumPy", "Invalid ZIP64 EOCD signature in .npz"));
        }
        cd_entries = read_le_u64(&z64, 32);
        cd_size = read_le_u64(&z64, 40);
        cd_offset = read_le_u64(&z64, 48);
    }

    if cd_size > 128 * 1024 * 1024 {
        return Err(QpeekError::engine("NumPy", "Abnormally large ZIP central directory in .npz"));
    }

    reader
        .seek(SeekFrom::Start(cd_offset))
        .map_err(|e| QpeekError::engine("NumPy", format!("ZIP CD seek failed: {e}")))?;
    let mut cd_buf = vec![0u8; cd_size as usize];
    reader
        .read_exact(&mut cd_buf)
        .map_err(|e| QpeekError::engine("NumPy", format!("ZIP CD read failed: {e}")))?;

    let mut raw_entries = Vec::with_capacity(cd_entries.min(4096) as usize);
    let mut cur = 0usize;
    while cur + 46 <= cd_buf.len() {
        if cd_buf[cur..cur + 4] != [0x50, 0x4b, 0x01, 0x02] {
            break;
        }
        let method = read_le_u16(&cd_buf, cur + 10);
        let mut comp_sz = read_le_u32(&cd_buf, cur + 20) as u64;
        let mut uncomp_sz = read_le_u32(&cd_buf, cur + 24) as u64;
        let fname_len = read_le_u16(&cd_buf, cur + 28) as usize;
        let extra_len = read_le_u16(&cd_buf, cur + 30) as usize;
        let comment_len = read_le_u16(&cd_buf, cur + 32) as usize;
        let mut lfh_off = read_le_u32(&cd_buf, cur + 42) as u64;

        let name_start = cur + 46;
        let extra_start = name_start + fname_len;
        let next_cur = extra_start + extra_len + comment_len;
        if next_cur > cd_buf.len() {
            break;
        }

        let name = String::from_utf8_lossy(&cd_buf[name_start..extra_start]).into_owned();

        // Parse ZIP64 Extended Information Extra Field (Header ID 0x0001) if needed
        if comp_sz == 0xFFFF_FFFF || uncomp_sz == 0xFFFF_FFFF || lfh_off == 0xFFFF_FFFF {
            let mut ex = extra_start;
            let ex_end = extra_start + extra_len;
            while ex + 4 <= ex_end {
                let tag = read_le_u16(&cd_buf, ex);
                let sz = read_le_u16(&cd_buf, ex + 2) as usize;
                let data_start = ex + 4;
                if data_start + sz > ex_end {
                    break;
                }
                if tag == 0x0001 {
                    let mut p = data_start;
                    if uncomp_sz == 0xFFFF_FFFF && p + 8 <= data_start + sz {
                        uncomp_sz = read_le_u64(&cd_buf, p);
                        p += 8;
                    }
                    if comp_sz == 0xFFFF_FFFF && p + 8 <= data_start + sz {
                        comp_sz = read_le_u64(&cd_buf, p);
                        p += 8;
                    }
                    if lfh_off == 0xFFFF_FFFF && p + 8 <= data_start + sz {
                        lfh_off = read_le_u64(&cd_buf, p);
                    }
                    break;
                }
                ex = data_start + sz;
            }
        }

        raw_entries.push((name, method, comp_sz, uncomp_sz, lfh_off));
        cur = next_cur;
    }

    // Resolve each Local File Header to get exact `data_offset`
    let mut entries = Vec::with_capacity(raw_entries.len());
    for (name, method, comp_sz, uncomp_sz, lfh_off) in raw_entries {
        if !name.to_ascii_lowercase().ends_with(".npy") {
            continue;
        }
        reader
            .seek(SeekFrom::Start(lfh_off))
            .map_err(|e| QpeekError::engine("NumPy", format!("ZIP LFH seek failed: {e}")))?;
        let mut lfh = [0u8; 30];
        reader
            .read_exact(&mut lfh)
            .map_err(|e| QpeekError::engine("NumPy", format!("ZIP LFH read failed: {e}")))?;
        if lfh[0..4] != [0x50, 0x4b, 0x03, 0x04] {
            continue;
        }
        let lfh_fname_len = read_le_u16(&lfh, 26) as u64;
        let lfh_extra_len = read_le_u16(&lfh, 28) as u64;
        let data_offset = lfh_off + 30 + lfh_fname_len + lfh_extra_len;
        entries.push(ZipEntryInfo {
            name,
            compression_method: method,
            compressed_size: comp_sz,
            uncompressed_size: uncomp_sz,
            data_offset,
        });
    }

    Ok(entries)
}

// ============================================================================
// Cached Document Representation & Lazy NPZ Entry Loading
// ============================================================================

#[derive(Debug, Clone)]
enum ArrayBacking {
    /// Already resolved `NumpyArrayState` (either Zero-RAM `FileBytes` or in-memory `RawBytes`/`Objects`).
    Ready(Arc<NumpyArrayState>),
    /// Compressed ZIP `DEFLATE` entry inside an `.npz` archive: only its header was peeked at tree
    /// inspection time; full decompression happens lazily on first access!
    LazyDeflateZip {
        path: Arc<PathBuf>,
        data_offset: u64,
        compressed_size: u64,
        uncompressed_size: u64,
    },
    /// Compressed ZIP `DEFLATE` entry inside an outer-compressed `.npz.gz`/`.npz.zst` byte buffer.
    LazyDeflateMem {
        archive_bytes: Arc<Vec<u8>>,
        data_offset: usize,
        compressed_size: usize,
        uncompressed_size: usize,
    },
}

struct NpyItem {
    display_name: String,
    header: NpyHeader,
    compression_label: String,
    uncompressed_bytes: u64,
    backing: Mutex<ArrayBacking>,
}

impl NpyItem {
    /// Resolves the underlying `NumpyArrayState`, returning `(array, transitioned_from_lazy)`.
    fn resolve_array(&self) -> QpeekResult<(Arc<NumpyArrayState>, bool)> {
        let mut guard = self.backing.lock().unwrap();
        match &*guard {
            ArrayBacking::Ready(arr) => return Ok((arr.clone(), false)),
            ArrayBacking::LazyDeflateZip {
                path,
                data_offset,
                compressed_size,
                uncompressed_size,
            } => {
                let mut file = open_shared_readonly(path)?;
                file.seek(SeekFrom::Start(*data_offset))
                    .map_err(|e| QpeekError::io(path.as_ref(), e))?;
                let limited = file.take(*compressed_size);
                let mut dec = DeflateDecoder::new(BufReader::with_capacity(64 * 1024, limited));
                let mut raw_npy =
                    Vec::with_capacity((*uncompressed_size as usize).min(64 * 1024 * 1024));
                dec.by_ref()
                    .take((DEFAULT_MAX_DECOMPRESSED_BYTES as u64) + 1)
                    .read_to_end(&mut raw_npy)
                    .map_err(|e| {
                        QpeekError::engine(
                            "NumPy",
                            format!("NPZ deflate failed for '{}': {e}", self.display_name),
                        )
                    })?;
                if raw_npy.len() > DEFAULT_MAX_DECOMPRESSED_BYTES {
                    return Err(QpeekError::engine(
                        "NumPy",
                        format!(
                            "NPZ entry '{}' exceeds {} MiB in-memory decompression limit",
                            self.display_name,
                            DEFAULT_MAX_DECOMPRESSED_BYTES / (1024 * 1024)
                        ),
                    ));
                }
                // OS file handle dropped immediately!
                let arr = Arc::new(build_array_from_memory_npy(&self.header, raw_npy)?);
                *guard = ArrayBacking::Ready(arr.clone());
                return Ok((arr, true));
            }
            ArrayBacking::LazyDeflateMem {
                archive_bytes,
                data_offset,
                compressed_size,
                uncompressed_size,
            } => {
                let end = data_offset
                    .saturating_add(*compressed_size)
                    .min(archive_bytes.len());
                let slice = &archive_bytes[*data_offset..end];
                let mut dec = DeflateDecoder::new(slice);
                let mut raw_npy = Vec::with_capacity((*uncompressed_size).min(64 * 1024 * 1024));
                dec.by_ref()
                    .take((DEFAULT_MAX_DECOMPRESSED_BYTES as u64) + 1)
                    .read_to_end(&mut raw_npy)
                    .map_err(|e| {
                        QpeekError::engine(
                            "NumPy",
                            format!("NPZ deflate failed for '{}': {e}", self.display_name),
                        )
                    })?;
                if raw_npy.len() > DEFAULT_MAX_DECOMPRESSED_BYTES {
                    return Err(QpeekError::engine(
                        "NumPy",
                        format!(
                            "NPZ entry '{}' exceeds {} MiB in-memory decompression limit",
                            self.display_name,
                            DEFAULT_MAX_DECOMPRESSED_BYTES / (1024 * 1024)
                        ),
                    ));
                }
                let arr = Arc::new(build_array_from_memory_npy(&self.header, raw_npy)?);
                *guard = ArrayBacking::Ready(arr.clone());
                return Ok((arr, true));
            }
        }
    }

    fn approx_ram_bytes(&self) -> usize {
        let guard = self.backing.lock().unwrap();
        match &*guard {
            ArrayBacking::Ready(arr) => match &arr.storage {
                NumpyStorage::RawBytes(b) => b.len(),
                NumpyStorage::Objects(v) => v.len() * 32,
                NumpyStorage::FileBytes(_) | NumpyStorage::Empty => 128,
            },
            ArrayBacking::LazyDeflateZip { .. } => 256,
            ArrayBacking::LazyDeflateMem { .. } => 256,
        }
    }
}

struct ParsedNumpyDoc {
    stamp: FileStamp,
    is_npz: bool,
    outer_compression: CompressionKind,
    outer_mem_bytes: usize,
    items: Vec<Arc<NpyItem>>,
}

impl ParsedNumpyDoc {
    fn approx_ram_bytes(&self) -> usize {
        let items_ram: usize = self.items.iter().map(|i| i.approx_ram_bytes()).sum();
        self.outer_mem_bytes + items_ram + 512
    }

    fn find_item(&self, internal_path: &str) -> Option<&Arc<NpyItem>> {
        let trimmed = internal_path.trim().trim_start_matches('/');
        if trimmed.is_empty() {
            return (!self.is_npz).then(|| self.items.first()).flatten();
        }
        let decoded = trimmed.replace("~1", "/").replace("~0", "~");
        self.items.iter().find(|i| i.display_name == decoded)
    }
}

fn build_array_from_memory_npy(header: &NpyHeader, full_npy_bytes: Vec<u8>) -> QpeekResult<NumpyArrayState> {
    let payload = if header.data_offset <= full_npy_bytes.len() {
        full_npy_bytes[header.data_offset..].to_vec()
    } else {
        Vec::new()
    };

    if matches!(header.dtype.kind, NumpyScalarKind::Object) && header.dtype.struct_fields.is_none() {
        return decode_object_array_from_pickle(header, &payload);
    }

    Ok(NumpyArrayState {
        shape: header.shape.clone(),
        dtype: header.dtype.clone(),
        is_fortran: header.fortran_order,
        storage: NumpyStorage::RawBytes(Arc::new(payload)),
    })
}

fn decode_object_array_from_pickle(header: &NpyHeader, payload: &[u8]) -> QpeekResult<NumpyArrayState> {
    let mut vm = PickleVm::new(payload);
    let root = vm.execute()?;
    let scalars = match root {
        VmVal::NumpyArray(rc) => {
            let inner = rc.borrow();
            match &inner.storage {
                NumpyStorage::Objects(v) => v.clone(),
                _ => vec![SimpleScalar::from_vm(&VmVal::NumpyArray(rc.clone()))],
            }
        }
        VmVal::List(rc) => rc.borrow().iter().map(SimpleScalar::from_vm).collect(),
        VmVal::Tuple(items) => items.iter().map(SimpleScalar::from_vm).collect(),
        other => vec![SimpleScalar::from_vm(&other)],
    };
    Ok(NumpyArrayState {
        shape: header.shape.clone(),
        dtype: header.dtype.clone(),
        is_fortran: header.fortran_order,
        storage: NumpyStorage::Objects(scalars),
    })
}

#[derive(Default)]
struct NumpyLruCache {
    entries: HashMap<PathBuf, Arc<ParsedNumpyDoc>>,
    order: VecDeque<PathBuf>,
}

impl NumpyLruCache {
    fn get_valid(&mut self, path: &Path, stamp: FileStamp) -> Option<Arc<ParsedNumpyDoc>> {
        let doc = self.entries.get(path)?.clone();
        if doc.stamp != stamp {
            self.entries.remove(path);
            self.order.retain(|p| p != path);
            global_cache_remove(FileFormat::Numpy, Some(path));
            return None;
        }
        self.order.retain(|p| p != path);
        self.order.push_back(path.to_path_buf());
        global_cache_touch(FileFormat::Numpy, path);
        Some(doc)
    }

    fn insert(&mut self, path: PathBuf, doc: Arc<ParsedNumpyDoc>) {
        if self.entries.remove(&path).is_some() {
            self.order.retain(|p| p != &path);
        }
        let incoming = doc.approx_ram_bytes();
        let mut total: usize = self.entries.values().map(|d| d.approx_ram_bytes()).sum();
        while !self.order.is_empty()
            && (self.entries.len() >= MAX_CACHED_NUMPY_FILES
                || total.saturating_add(incoming) > MAX_CACHED_NUMPY_BYTES)
        {
            if let Some(evict) = self.order.pop_front() {
                if let Some(old) = self.entries.remove(&evict) {
                    total = total.saturating_sub(old.approx_ram_bytes());
                    global_cache_remove(FileFormat::Numpy, Some(&evict));
                }
            }
        }
        global_cache_record(FileFormat::Numpy, &path, incoming);
        self.order.push_back(path.clone());
        self.entries.insert(path, doc);
    }

    /// Re-enforces the 256 MiB cache cap after a `LazyDeflate*` `.npz` entry decompresses into memory (Bug 15).
    fn rebalance_after_lazy_growth(&mut self, active_path: &Path) {
        let mut total: usize = self.entries.values().map(|d| d.approx_ram_bytes()).sum();
        if let Some(active_doc) = self.entries.get(active_path) {
            global_cache_record(FileFormat::Numpy, active_path, active_doc.approx_ram_bytes());
        }
        while self.order.len() > 1 && total > MAX_CACHED_NUMPY_BYTES {
            let Some(pos) = self.order.iter().position(|p| p != active_path) else {
                break;
            };
            if let Some(evict) = self.order.remove(pos) {
                if let Some(old) = self.entries.remove(&evict) {
                    total = total.saturating_sub(old.approx_ram_bytes());
                    global_cache_remove(FileFormat::Numpy, Some(&evict));
                }
            }
        }
    }

    fn invalidate(&mut self, path: Option<&Path>) {
        match path {
            Some(p) => {
                self.entries.remove(p);
                self.order.retain(|item| item != p);
                global_cache_remove(FileFormat::Numpy, Some(p));
            }
            None => {
                self.entries.clear();
                self.order.clear();
                global_cache_remove(FileFormat::Numpy, None);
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
            global_cache_remove(FileFormat::Numpy, Some(&v));
        }
    }
}

/// Pure-Rust, Zero-Hold NumPy `.npy` / `.npz` data engine.
pub struct NumpyEngine {
    cache: Mutex<NumpyLruCache>,
}

impl Default for NumpyEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for NumpyEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NumpyEngine").finish()
    }
}

impl NumpyEngine {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(NumpyLruCache::default()),
        }
    }

    fn load_or_open(&self, path: &Path) -> QpeekResult<Arc<ParsedNumpyDoc>> {
        let current_stamp = FileStamp::capture(path)?;
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(cached) = guard.get_valid(path, current_stamp) {
                return Ok(cached);
            }
        }
        evict_file_leases(Some(path));
        invalidate_file_range_cache(Some(path));

        let doc = Arc::new(open_numpy_file_unlocked(path, current_stamp)?);
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(path.to_path_buf(), doc.clone());
        }
        Ok(doc)
    }
}

fn open_numpy_file_unlocked(path: &Path, stamp: FileStamp) -> QpeekResult<ParsedNumpyDoc> {
    let detected = detect_supported_file_fast(path);
    let outer_comp = detected.map_or(CompressionKind::None, |d| d.compression);

    let is_npz_ext = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| {
            let l = s.to_ascii_lowercase();
            let stem = l
                .strip_suffix(".gz")
                .or_else(|| l.strip_suffix(".zst"))
                .unwrap_or(&l);
            stem.ends_with(".npz")
        })
        .unwrap_or(false);

    if outer_comp == CompressionKind::None {
        let mut file = open_shared_readonly(path)?;
        let mut magic4 = [0u8; 4];
        let n_magic = file.read(&mut magic4).map_err(|e| QpeekError::io(path, e))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| QpeekError::io(path, e))?;

        let is_zip = is_npz_ext || (n_magic >= 4 && magic4 == [0x50, 0x4b, 0x03, 0x04]);
        let path_arc = Arc::new(path.to_path_buf());

        if is_zip {
            let zip_entries = parse_zip_entries(&mut file, stamp.size_bytes)?;
            let mut items = Vec::with_capacity(zip_entries.len());
            for entry in zip_entries {
                let display_name = entry
                    .name
                    .strip_suffix(".npy")
                    .or_else(|| entry.name.strip_suffix(".NPY"))
                    .unwrap_or(&entry.name)
                    .to_string();

                match entry.compression_method {
                    0 => {
                        // Uncompressed `STORE` (`np.savez`): Zero-RAM lazy `FileByteRange` directly inside `.npz`!
                        file.seek(SeekFrom::Start(entry.data_offset))
                            .map_err(|e| QpeekError::io(path, e))?;
                        let header = parse_npy_header_from_reader(&mut file)?;
                        let payload_off = entry.data_offset + header.data_offset as u64;
                        let payload_len = entry
                            .uncompressed_size
                            .saturating_sub(header.data_offset as u64) as usize;

                        let backing = if matches!(header.dtype.kind, NumpyScalarKind::Object)
                            && header.dtype.struct_fields.is_none()
                        {
                            file.seek(SeekFrom::Start(payload_off))
                                .map_err(|e| QpeekError::io(path, e))?;
                            let mut payload = vec![0u8; payload_len];
                            file.read_exact(&mut payload)
                                .map_err(|e| QpeekError::io(path, e))?;
                            ArrayBacking::Ready(Arc::new(decode_object_array_from_pickle(
                                &header, &payload,
                            )?))
                        } else {
                            let arr = NumpyArrayState {
                                shape: header.shape.clone(),
                                dtype: header.dtype.clone(),
                                is_fortran: header.fortran_order,
                                storage: NumpyStorage::FileBytes(FileByteRange {
                                    path: path_arc.clone(),
                                    offset: payload_off,
                                    len: payload_len,
                                }),
                            };
                            ArrayBacking::Ready(Arc::new(arr))
                        };

                        items.push(Arc::new(NpyItem {
                            display_name,
                            header,
                            compression_label: "NPZ Store (Zero-RAM Seek)".to_string(),
                            uncompressed_bytes: entry.uncompressed_size,
                            backing: Mutex::new(backing),
                        }));
                    }
                    8 => {
                        // Compressed `DEFLATE` (`np.savez_compressed`): peek ONLY header now, decompress lazily on open!
                        file.seek(SeekFrom::Start(entry.data_offset))
                            .map_err(|e| QpeekError::io(path, e))?;
                        let limited = (&mut file).take(entry.compressed_size);
                        let mut dec = DeflateDecoder::new(limited);
                        let header = parse_npy_header_from_reader(&mut dec)?;

                        items.push(Arc::new(NpyItem {
                            display_name,
                            header,
                            compression_label: format!(
                                "NPZ Deflate ({:.1}×)",
                                if entry.compressed_size > 0 {
                                    entry.uncompressed_size as f64 / entry.compressed_size as f64
                                } else {
                                    1.0
                                }
                            ),
                            uncompressed_bytes: entry.uncompressed_size,
                            backing: Mutex::new(ArrayBacking::LazyDeflateZip {
                                path: path_arc.clone(),
                                data_offset: entry.data_offset,
                                compressed_size: entry.compressed_size,
                                uncompressed_size: entry.uncompressed_size,
                            }),
                        }));
                    }
                    other => {
                        return Err(QpeekError::engine(
                            "NumPy",
                            format!(
                                "Unsupported ZIP compression method {other} for '{}' in .npz",
                                entry.name
                            ),
                        ));
                    }
                }
            }
            drop(file);
            return Ok(ParsedNumpyDoc {
                stamp,
                is_npz: true,
                outer_compression: CompressionKind::None,
                outer_mem_bytes: 0,
                items,
            });
        }

        // Single uncompressed `.npy`: parse header (< 4 KB), map payload to Zero-RAM `FileByteRange`!
        let header = parse_npy_header_from_reader(&mut file)?;
        let payload_len = stamp.size_bytes.saturating_sub(header.data_offset as u64) as usize;
        let arr = if matches!(header.dtype.kind, NumpyScalarKind::Object)
            && header.dtype.struct_fields.is_none()
        {
            let mut payload = vec![0u8; payload_len];
            file.read_exact(&mut payload)
                .map_err(|e| QpeekError::io(path, e))?;
            decode_object_array_from_pickle(&header, &payload)?
        } else {
            NumpyArrayState {
                shape: header.shape.clone(),
                dtype: header.dtype.clone(),
                is_fortran: header.fortran_order,
                storage: NumpyStorage::FileBytes(FileByteRange {
                    path: path_arc,
                    offset: header.data_offset as u64,
                    len: payload_len,
                }),
            }
        };
        drop(file);

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("array")
            .to_string();

        return Ok(ParsedNumpyDoc {
            stamp,
            is_npz: false,
            outer_compression: CompressionKind::None,
            outer_mem_bytes: 0,
            items: vec![Arc::new(NpyItem {
                display_name: name,
                header,
                compression_label: "Uncompressed (Zero-RAM Seek)".to_string(),
                uncompressed_bytes: stamp.size_bytes,
                backing: Mutex::new(ArrayBacking::Ready(Arc::new(arr))),
            })],
        });
    }

    // Outer compressed `.npy.gz` / `.npy.zst` / `.npz.gz` / `.npz.zst`
    let (_st, decompressed) = match outer_comp {
        CompressionKind::Gzip => {
            read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                Ok(flate2::bufread::MultiGzDecoder::new(reader))
            })?
        }
        CompressionKind::Zstd => {
            read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                zstd::stream::read::Decoder::with_buffer(reader)
                    .map_err(|e| QpeekError::engine("NumPy", format!("Zstd init error: {e}")))
            })?
        }
        CompressionKind::None => unreachable!(),
    };

    let is_zip = is_npz_ext || decompressed.starts_with(&[0x50, 0x4b, 0x03, 0x04]);
    let comp_tag = match outer_comp {
        CompressionKind::Gzip => "Gzip (.gz)",
        CompressionKind::Zstd => "Zstandard (.zst)",
        CompressionKind::None => "Uncompressed",
    };

    if is_zip {
        let total_len = decompressed.len() as u64;
        let archive_arc = Arc::new(decompressed);
        let mut cursor = std::io::Cursor::new(archive_arc.as_slice());
        let zip_entries = parse_zip_entries(&mut cursor, total_len)?;
        let mut items = Vec::with_capacity(zip_entries.len());
        for entry in zip_entries {
            let display_name = entry
                .name
                .strip_suffix(".npy")
                .or_else(|| entry.name.strip_suffix(".NPY"))
                .unwrap_or(&entry.name)
                .to_string();
            let start = entry.data_offset as usize;
            let comp_end = start
                .saturating_add(entry.compressed_size as usize)
                .min(archive_arc.len());

            match entry.compression_method {
                0 => {
                    let mut c = std::io::Cursor::new(&archive_arc[start..comp_end]);
                    let header = parse_npy_header_from_reader(&mut c)?;
                    let arr = build_array_from_memory_npy(&header, archive_arc[start..comp_end].to_vec())?;
                    items.push(Arc::new(NpyItem {
                        display_name,
                        header,
                        compression_label: format!("NPZ Store · {comp_tag}"),
                        uncompressed_bytes: entry.uncompressed_size,
                        backing: Mutex::new(ArrayBacking::Ready(Arc::new(arr))),
                    }));
                }
                8 => {
                    let mut dec = DeflateDecoder::new(&archive_arc[start..comp_end]);
                    let header = parse_npy_header_from_reader(&mut dec)?;
                    items.push(Arc::new(NpyItem {
                        display_name,
                        header,
                        compression_label: format!("NPZ Deflate · {comp_tag}"),
                        uncompressed_bytes: entry.uncompressed_size,
                        backing: Mutex::new(ArrayBacking::LazyDeflateMem {
                            archive_bytes: archive_arc.clone(),
                            data_offset: start,
                            compressed_size: entry.compressed_size as usize,
                            uncompressed_size: entry.uncompressed_size as usize,
                        }),
                    }));
                }
                other => {
                    return Err(QpeekError::engine(
                        "NumPy",
                        format!("Unsupported ZIP compression method {other} in .npz"),
                    ));
                }
            }
        }
        return Ok(ParsedNumpyDoc {
            stamp,
            is_npz: true,
            outer_compression: outer_comp,
            outer_mem_bytes: archive_arc.len(),
            items,
        });
    }

    let mut cursor = std::io::Cursor::new(decompressed.as_slice());
    let header = parse_npy_header_from_reader(&mut cursor)?;
    let total_bytes = decompressed.len() as u64;
    let arr = build_array_from_memory_npy(&header, decompressed)?;
    let name = clean_file_stem(path).to_string();

    Ok(ParsedNumpyDoc {
        stamp,
        is_npz: false,
        outer_compression: outer_comp,
        outer_mem_bytes: 0,
        items: vec![Arc::new(NpyItem {
            display_name: name,
            header,
            compression_label: comp_tag.to_string(),
            uncompressed_bytes: total_bytes,
            backing: Mutex::new(ArrayBacking::Ready(Arc::new(arr))),
        })],
    })
}

// ============================================================================
// Table Layout & Slicing Helpers for `NumpyArrayState`
// ============================================================================

#[derive(Debug, Clone)]
enum NpyTableLayout {
    Struct {
        rows: usize,
    },
    Flat1D {
        rows: usize,
        col_name: String,
    },
    Matrix2D {
        rows: usize,
        cols: usize,
    },
    Tensor3D {
        spec: Slice3DSpec,
        rows: usize,
        cols: usize,
    },
}

fn resolve_npy_layout(
    header: &NpyHeader,
    display_name: &str,
    requested_3d: Option<Slice3DSpec>,
) -> NpyTableLayout {
    if header.dtype.struct_fields.is_some() {
        return NpyTableLayout::Struct {
            rows: header.total_elems(),
        };
    }
    match header.shape.len() {
        0 => NpyTableLayout::Flat1D {
            rows: 1,
            col_name: if display_name.is_empty() {
                "value".to_string()
            } else {
                display_name.to_string()
            },
        },
        1 => NpyTableLayout::Flat1D {
            rows: header.shape[0],
            col_name: if display_name.is_empty() {
                "value".to_string()
            } else {
                display_name.to_string()
            },
        },
        2 => NpyTableLayout::Matrix2D {
            rows: header.shape[0],
            cols: header.shape[1],
        },
        3 => {
            let shape = &header.shape;
            let axis = requested_3d.map_or(0, |s| s.fixed_axis.min(2));
            let axis_len = shape[axis];
            let fixed_index = if axis_len == 0 {
                0
            } else {
                requested_3d.map_or(0, |s| s.fixed_index).min(axis_len - 1)
            };
            let spec = Slice3DSpec {
                fixed_axis: axis,
                fixed_index,
                axis_len,
            };
            let (rows, cols) = match axis {
                0 => (shape[1], shape[2]),
                1 => (shape[0], shape[2]),
                _ => (shape[0], shape[1]),
            };
            NpyTableLayout::Tensor3D { spec, rows, cols }
        }
        _ => {
            // 4D+ tensor: safely project as 2D `[d0, d1*d2*...]`
            let rows = header.shape[0];
            let cols: usize = header.shape[1..].iter().copied().product();
            NpyTableLayout::Matrix2D { rows, cols }
        }
    }
}

fn slice_npy_column(
    arr: &NumpyArrayState,
    layout: &NpyTableLayout,
    col_idx: usize,
    row_offset: usize,
    row_limit: usize,
) -> ColumnData {
    match layout {
        NpyTableLayout::Struct { .. } => arr.slice_struct_field(col_idx, row_offset, row_limit),
        NpyTableLayout::Flat1D { .. } => arr.slice_1d(row_offset, row_limit),
        NpyTableLayout::Matrix2D { rows, cols } => {
            if arr.shape.len() == 2 {
                arr.slice_2d_column(col_idx, row_offset, row_limit, false)
            } else {
                // 4D+ flattened view `[rows, cols]`
                let flat_arr = NumpyArrayState {
                    shape: vec![*rows, *cols],
                    dtype: arr.dtype.clone(),
                    is_fortran: arr.is_fortran,
                    storage: arr.storage.clone(),
                };
                flat_arr.slice_2d_column(col_idx, row_offset, row_limit, false)
            }
        }
        NpyTableLayout::Tensor3D { spec, .. } => {
            arr.slice_3d_column(*spec, col_idx, row_offset, row_limit)
        }
    }
}

fn build_npy_schemas(arr: &NumpyArrayState, layout: &NpyTableLayout) -> Vec<ColumnSchema> {
    let (rows, mut schemas): (usize, Vec<ColumnSchema>) = match layout {
        NpyTableLayout::Struct { rows } => {
            let fields = arr.dtype.struct_fields.as_deref().unwrap_or(&[]);
            let list = fields
                .iter()
                .enumerate()
                .map(|(idx, f)| {
                    let (lt, ts) = f.dtype.kind.to_logical_and_ts();
                    ColumnSchema {
                        index: idx,
                        name: f.name.clone(),
                        raw_type: f.dtype.raw_descr.clone(),
                        logical_type: lt,
                        role: ColumnRole::Regular,
                        nullable: matches!(
                            f.dtype.kind,
                            NumpyScalarKind::Object | NumpyScalarKind::Datetime64(_)
                        ),
                        frozen_by_default: has_symbol_column_hint(&f.name),
                        inferred_timestamp: ts,
                        stats: None,
                    }
                })
                .collect();
            (*rows, list)
        }
        NpyTableLayout::Flat1D { rows, col_name } => {
            let (lt, ts) = arr.dtype.kind.to_logical_and_ts();
            (
                *rows,
                vec![ColumnSchema {
                    index: 0,
                    name: col_name.clone(),
                    raw_type: arr.dtype.raw_descr.clone(),
                    logical_type: lt,
                    role: ColumnRole::Regular,
                    nullable: matches!(
                        arr.dtype.kind,
                        NumpyScalarKind::Object | NumpyScalarKind::Datetime64(_)
                    ),
                    frozen_by_default: false,
                    inferred_timestamp: ts,
                    stats: None,
                }],
            )
        }
        NpyTableLayout::Matrix2D { rows, cols }
        | NpyTableLayout::Tensor3D { rows, cols, .. } => {
            let (lt, ts) = arr.dtype.kind.to_logical_and_ts();
            let nullable = matches!(
                arr.dtype.kind,
                NumpyScalarKind::Object | NumpyScalarKind::Datetime64(_)
            );
            let list = (0..*cols)
                .map(|c| ColumnSchema {
                    index: c,
                    name: format!("col_{c}"),
                    raw_type: arr.dtype.raw_descr.clone(),
                    logical_type: lt.clone(),
                    role: ColumnRole::Regular,
                    nullable,
                    frozen_by_default: false,
                    inferred_timestamp: ts,
                    stats: None,
                })
                .collect();
            (*rows, list)
        }
    };

    // Infer timestamp formatting on the first 32 rows for integer/float columns with plausible dates
    if rows > 0 {
        let mut any_ts_frozen = false;
        let sample_n = rows.min(32);
        for (idx, schema) in schemas.iter_mut().enumerate() {
            if schema.inferred_timestamp.is_none()
                && (matches!(schema.logical_type, LogicalType::Int64 | LogicalType::UInt64)
                    || has_time_column_hint(&schema.name)
                    || (idx == 0 && matches!(schema.logical_type, LogicalType::Float64)))
            {
                let sample = slice_npy_column(arr, layout, idx, 0, sample_n);
                schema.inferred_timestamp = match &sample {
                    ColumnData::Int64 { .. } | ColumnData::UInt64 { .. } => {
                        let valid = sample.valid_i64_samples(sample_n);
                        infer_column_timestamp_encoding_i64(&schema.name, &valid)
                    }
                    ColumnData::Float64 { .. } | ColumnData::Float32 { .. } => {
                        let valid = sample.valid_f64_samples(sample_n);
                        infer_column_timestamp_encoding_f64(&schema.name, &valid)
                    }
                    _ => None,
                };
            }
            if schema.inferred_timestamp.is_some() && !any_ts_frozen {
                schema.frozen_by_default = true;
                any_ts_frozen = true;
            }
        }
    }

    schemas
}

fn format_shape_badge(shape: &[usize]) -> String {
    if shape.is_empty() {
        "[scalar]".to_string()
    } else if shape.len() == 3 {
        format!("3D[{}×{}×{}]", shape[0], shape[1], shape[2])
    } else {
        format!(
            "[{}]",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("×")
        )
    }
}

fn encode_segment(s: &str) -> String {
    s.replace('~', "~0").replace('/', "~1")
}

/// Builds a summary `DatasetMeta` when the user clicks the root `.npz` archive node itself (`/`).
fn build_npz_root_meta(doc: &ParsedNumpyDoc, address: &DatasetAddress) -> DatasetMeta {
    let n = doc.items.len();
    let columns = vec![
        ColumnSchema {
            index: 0,
            name: "array".to_string(),
            raw_type: "str".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: true,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 1,
            name: "shape".to_string(),
            raw_type: "str".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 2,
            name: "dtype".to_string(),
            raw_type: "str".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 3,
            name: "order".to_string(),
            raw_type: "str".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 4,
            name: "storage".to_string(),
            raw_type: "str".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 5,
            name: "bytes".to_string(),
            raw_type: "uint64".to_string(),
            logical_type: LogicalType::UInt64,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
    ];

    let total_uncomp: u64 = doc.items.iter().map(|i| i.uncompressed_bytes).sum();
    let attributes = vec![
        KeyValueAttr {
            key: "archive_type".to_string(),
            dtype: "str".to_string(),
            value: "NumPy .npz archive (ZIP/ZIP64)".to_string(),
        },
        KeyValueAttr {
            key: "array_count".to_string(),
            dtype: "usize".to_string(),
            value: n.to_string(),
        },
        KeyValueAttr {
            key: "total_uncompressed_bytes".to_string(),
            dtype: "uint64".to_string(),
            value: total_uncomp.to_string(),
        },
    ];

    DatasetMeta {
        address: address.clone(),
        file_stamp: doc.stamp,
        row_count: n,
        col_count: columns.len(),
        raw_shape: vec![n, columns.len()],
        columns,
        attributes,
        storage_summary: Some(format!(
            "NumPy NPZ · {n} array(s) · {:.1} KiB unpacked",
            total_uncomp as f64 / 1024.0
        )),
        csv_info: None,
    }
}

fn slice_npz_root_table(doc: &ParsedNumpyDoc, req: &SliceRequest) -> TableSlice {
    let total_rows = doc.items.len();
    let col_indices: Vec<usize> = match &req.col_indices {
        Some(c) => c.iter().copied().filter(|&i| i < 6).collect(),
        None => (0..6).collect(),
    };
    if req.row_offset >= total_rows || req.row_limit == 0 {
        return TableSlice {
            address: req.address.clone(),
            file_stamp: doc.stamp,
            row_offset: req.row_offset,
            row_count: 0,
            total_rows,
            col_indices,
            columns: Vec::new(),
        };
    }
    let end = (req.row_offset + req.row_limit).min(total_rows);
    let slice_items = &doc.items[req.row_offset..end];
    let row_count = slice_items.len();

    let columns: Vec<ColumnData> = col_indices
        .iter()
        .map(|&ci| match ci {
            0 => ColumnData::Strings {
                values: slice_items.iter().map(|i| i.display_name.clone()).collect(),
                validity: None,
            },
            1 => ColumnData::Strings {
                values: slice_items
                    .iter()
                    .map(|i| format_shape_badge(&i.header.shape))
                    .collect(),
                validity: None,
            },
            2 => ColumnData::Strings {
                values: slice_items
                    .iter()
                    .map(|i| i.header.dtype.raw_descr.clone())
                    .collect(),
                validity: None,
            },
            3 => ColumnData::Strings {
                values: slice_items
                    .iter()
                    .map(|i| if i.header.fortran_order { "F" } else { "C" }.to_string())
                    .collect(),
                validity: None,
            },
            4 => ColumnData::Strings {
                values: slice_items
                    .iter()
                    .map(|i| i.compression_label.clone())
                    .collect(),
                validity: None,
            },
            _ => ColumnData::UInt64 {
                values: slice_items.iter().map(|i| i.uncompressed_bytes).collect(),
                validity: None,
            },
        })
        .collect();

    TableSlice {
        address: req.address.clone(),
        file_stamp: doc.stamp,
        row_offset: req.row_offset,
        row_count,
        total_rows,
        col_indices,
        columns,
    }
}

impl DataSource for NumpyEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Numpy
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let doc = self.load_or_open(path)?;
        let nodes: Vec<TreeNode> = doc
            .items
            .iter()
            .map(|item| {
                let internal_path = if doc.is_npz {
                    format!("/{}", encode_segment(&item.display_name))
                } else {
                    "/".to_string()
                };
                let mut addr = DatasetAddress::new(path, FileFormat::Numpy, internal_path.clone());
                if item.header.shape.len() == 3 && item.header.dtype.struct_fields.is_none() {
                    addr.slice_3d = Some(Slice3DSpec {
                        fixed_axis: 0,
                        fixed_index: 0,
                        axis_len: item.header.shape[0],
                    });
                }
                TreeNode {
                    id: format!("npy:{}:{internal_path}", path.display()),
                    name: item.display_name.clone(),
                    kind: TreeNodeKind::Dataset {
                        address: addr,
                        shape: item.header.shape.clone(),
                        dtype_summary: format!("ndarray ({})", item.header.dtype.raw_descr),
                    },
                    expandable: false,
                    badge: Some(format_shape_badge(&item.header.shape)),
                    children: None,
                }
            })
            .collect();

        Ok((doc.stamp, nodes))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let doc = self.load_or_open(&address.file_path)?;
        if doc.is_npz && (address.internal_path.is_empty() || address.internal_path == "/") {
            return Ok(build_npz_root_meta(&doc, address));
        }

        let item = doc.find_item(&address.internal_path).ok_or_else(|| {
            QpeekError::NodeNotFound(format!(
                "NumPy array '{}' not found in '{}'",
                address.internal_path,
                address.file_path.display()
            ))
        })?;

        let (arr, grew) = item.resolve_array()?;
        if grew {
            if let Ok(mut guard) = self.cache.lock() {
                guard.rebalance_after_lazy_growth(&address.file_path);
            }
        }
        let layout = resolve_npy_layout(&item.header, &item.display_name, address.slice_3d);
        let schemas = build_npy_schemas(&arr, &layout);
        let (row_count, resolved_3d) = match &layout {
            NpyTableLayout::Struct { rows }
            | NpyTableLayout::Flat1D { rows, .. }
            | NpyTableLayout::Matrix2D { rows, .. } => (*rows, None),
            NpyTableLayout::Tensor3D { spec, rows, .. } => (*rows, Some(*spec)),
        };

        let mut resolved_addr = address.clone();
        if resolved_3d.is_some() {
            resolved_addr.slice_3d = resolved_3d;
        }

        let mut attributes = vec![
            KeyValueAttr {
                key: "npy_version".to_string(),
                dtype: "str".to_string(),
                value: format!("{}.{}", item.header.major, item.header.minor),
            },
            KeyValueAttr {
                key: "dtype".to_string(),
                dtype: "str".to_string(),
                value: item.header.dtype.raw_descr.clone(),
            },
            KeyValueAttr {
                key: "memory_order".to_string(),
                dtype: "str".to_string(),
                value: if item.header.fortran_order {
                    "Fortran (column-major)"
                } else {
                    "C (row-major)"
                }
                .to_string(),
            },
            KeyValueAttr {
                key: "storage".to_string(),
                dtype: "str".to_string(),
                value: item.compression_label.clone(),
            },
            KeyValueAttr {
                key: "element_bytes".to_string(),
                dtype: "usize".to_string(),
                value: item.header.dtype.elsize.to_string(),
            },
        ];

        if let Some(spec) = resolved_3d {
            attributes.push(KeyValueAttr {
                key: "slice_3d".to_string(),
                dtype: "str".to_string(),
                value: format!(
                    "axis={}, index={}/{}",
                    spec.fixed_axis, spec.fixed_index, spec.axis_len
                ),
            });
        }

        let outer_tag = doc.outer_compression.suffix();
        let storage_summary = if outer_tag.is_empty() {
            format!(
                "NPY v{}.{} · {} · order={} · {}",
                item.header.major,
                item.header.minor,
                item.header.dtype.raw_descr,
                if item.header.fortran_order { "F" } else { "C" },
                item.compression_label
            )
        } else {
            format!(
                "NPY v{}.{} · {} · {} · {outer_tag}",
                item.header.major,
                item.header.minor,
                item.header.dtype.raw_descr,
                item.compression_label
            )
        };

        Ok(DatasetMeta {
            address: resolved_addr,
            file_stamp: doc.stamp,
            row_count,
            col_count: schemas.len(),
            raw_shape: if item.header.shape.is_empty() {
                vec![1, 1]
            } else {
                item.header.shape.clone()
            },
            columns: schemas,
            attributes,
            storage_summary: Some(storage_summary),
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let doc = self.load_or_open(&req.address.file_path)?;
        if doc.is_npz && (req.address.internal_path.is_empty() || req.address.internal_path == "/") {
            return Ok(slice_npz_root_table(&doc, req));
        }

        let item = doc.find_item(&req.address.internal_path).ok_or_else(|| {
            QpeekError::NodeNotFound(format!(
                "NumPy array '{}' not found in '{}'",
                req.address.internal_path,
                req.address.file_path.display()
            ))
        })?;

        let (arr, grew) = item.resolve_array()?;
        if grew {
            if let Ok(mut guard) = self.cache.lock() {
                guard.rebalance_after_lazy_growth(&req.address.file_path);
            }
        }
        let layout = resolve_npy_layout(&item.header, &item.display_name, req.address.slice_3d);
        let (total_rows, total_cols) = match &layout {
            NpyTableLayout::Struct { rows } => (
                *rows,
                arr.dtype.struct_fields.as_ref().map_or(0, Vec::len),
            ),
            NpyTableLayout::Flat1D { rows, .. } => (*rows, 1),
            NpyTableLayout::Matrix2D { rows, cols }
            | NpyTableLayout::Tensor3D { rows, cols, .. } => (*rows, *cols),
        };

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

        if req.row_offset >= total_rows || req.row_limit == 0 {
            return Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: doc.stamp,
                row_offset: req.row_offset,
                row_count: 0,
                total_rows,
                col_indices,
                columns: Vec::new(),
            });
        }

        let columns: Vec<ColumnData> = col_indices
            .iter()
            .map(|&c| slice_npy_column(&arr, &layout, c, req.row_offset, req.row_limit))
            .collect();
        let row_count = columns.first().map_or(0, ColumnData::len);

        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp: doc.stamp,
            row_offset: req.row_offset,
            row_count,
            total_rows,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let doc = self.load_or_open(&req.address.file_path)?;
        if doc.is_npz && (req.address.internal_path.is_empty() || req.address.internal_path == "/") {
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

        let item = doc.find_item(&req.address.internal_path).ok_or_else(|| {
            QpeekError::NodeNotFound(format!(
                "NumPy array '{}' not found in '{}'",
                req.address.internal_path,
                req.address.file_path.display()
            ))
        })?;
        let (arr, grew) = item.resolve_array()?;
        if grew {
            if let Ok(mut guard) = self.cache.lock() {
                guard.rebalance_after_lazy_growth(&req.address.file_path);
            }
        }
        let layout = resolve_npy_layout(&item.header, &item.display_name, req.address.slice_3d);
        let schemas = build_npy_schemas(&arr, &layout);
        let total_rows = match &layout {
            NpyTableLayout::Struct { rows }
            | NpyTableLayout::Flat1D { rows, .. }
            | NpyTableLayout::Matrix2D { rows, .. }
            | NpyTableLayout::Tensor3D { rows, .. } => *rows,
        };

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
                let valid_y: Vec<(usize, String)> = y_cols
                    .iter()
                    .filter_map(|&c| schemas.get(c).map(|s| (c, s.name.clone())))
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
                    let take = (end - offset).min(NPY_CHART_CHUNK_ROWS);
                    let base = offset - req.row_start;
                    let x_vals = x_col
                        .filter(|&c| c < schemas.len())
                        .map(|c| slice_npy_column(&arr, &layout, c, offset, take).to_f64_vec());
                    for (s_idx, &(yc, _)) in valid_y.iter().enumerate() {
                        let ys = slice_npy_column(&arr, &layout, yc, offset, take).to_f64_vec();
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
                    let take = (end - offset).min(NPY_CHART_CHUNK_ROWS);
                    let base = offset - req.row_start;
                    let opens = slice_npy_column(&arr, &layout, *open_col, offset, take).to_f64_vec();
                    let highs = slice_npy_column(&arr, &layout, *high_col, offset, take).to_f64_vec();
                    let lows = slice_npy_column(&arr, &layout, *low_col, offset, take).to_f64_vec();
                    let closes = slice_npy_column(&arr, &layout, *close_col, offset, take).to_f64_vec();
                    let times = time_col
                        .map(|c| slice_npy_column(&arr, &layout, c, offset, take).to_opt_i64_vec());
                    let vols = volume_col
                        .map(|c| slice_npy_column(&arr, &layout, c, offset, take).to_f64_vec());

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

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::{DeflateEncoder, GzEncoder};
    use flate2::Compression;
    use qpeek_core::{CellRef, TimestampEncoding};
    use std::io::Write;

    /// Builds a valid `.npy` v1.0 or v2.0 byte buffer with 64-byte header alignment.
    fn make_npy_bytes(version_major: u8, header_dict: &str, payload: &[u8]) -> Vec<u8> {
        let preamble_len = if version_major == 1 { 10 } else { 12 };
        let mut hdr = header_dict.as_bytes().to_vec();
        let rem = (preamble_len + hdr.len() + 1) % 64;
        let pad = if rem == 0 { 0 } else { 64 - rem };
        hdr.extend(std::iter::repeat(b' ').take(pad));
        hdr.push(b'\n');

        let mut out = Vec::with_capacity(preamble_len + hdr.len() + payload.len());
        out.extend_from_slice(NPY_MAGIC);
        out.push(version_major);
        out.push(0);
        if version_major == 1 {
            out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        } else {
            out.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        }
        out.extend_from_slice(&hdr);
        out.extend_from_slice(payload);
        out
    }

    /// Minimal ZIP builder supporting both `STORE` (0) and `DEFLATE` (8) entries for `.npz` testing.
    fn make_npz_bytes(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut archive = Vec::new();
        let mut central = Vec::new();

        for &(name, raw, compress) in entries {
            let lfh_offset = archive.len() as u32;
            let (method, data): (u16, Vec<u8>) = if compress {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(raw).unwrap();
                (8, enc.finish().unwrap())
            } else {
                (0, raw.to_vec())
            };
            let comp_len = data.len() as u32;
            let uncomp_len = raw.len() as u32;
            let name_bytes = name.as_bytes();

            // Local File Header
            archive.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
            archive.extend_from_slice(&20u16.to_le_bytes()); // version needed
            archive.extend_from_slice(&0u16.to_le_bytes()); // flags
            archive.extend_from_slice(&method.to_le_bytes());
            archive.extend_from_slice(&0u32.to_le_bytes()); // mod time/date
            archive.extend_from_slice(&0u32.to_le_bytes()); // crc32 (not checked on read)
            archive.extend_from_slice(&comp_len.to_le_bytes());
            archive.extend_from_slice(&uncomp_len.to_le_bytes());
            archive.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            archive.extend_from_slice(&0u16.to_le_bytes()); // extra len
            archive.extend_from_slice(name_bytes);
            archive.extend_from_slice(&data);

            // Central Directory Entry
            central.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            central.extend_from_slice(&20u16.to_le_bytes()); // version made by
            central.extend_from_slice(&20u16.to_le_bytes()); // version needed
            central.extend_from_slice(&0u16.to_le_bytes()); // flags
            central.extend_from_slice(&method.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes()); // mod time/date
            central.extend_from_slice(&0u32.to_le_bytes()); // crc32
            central.extend_from_slice(&comp_len.to_le_bytes());
            central.extend_from_slice(&uncomp_len.to_le_bytes());
            central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes()); // extra len
            central.extend_from_slice(&0u16.to_le_bytes()); // comment len
            central.extend_from_slice(&0u16.to_le_bytes()); // disk start
            central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            central.extend_from_slice(&lfh_offset.to_le_bytes());
            central.extend_from_slice(name_bytes);
        }

        let cd_offset = archive.len() as u32;
        let cd_size = central.len() as u32;
        archive.extend_from_slice(&central);

        // End of Central Directory
        archive.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        archive.extend_from_slice(&0u16.to_le_bytes()); // disk #
        archive.extend_from_slice(&0u16.to_le_bytes()); // start disk #
        archive.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        archive.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        archive.extend_from_slice(&cd_size.to_le_bytes());
        archive.extend_from_slice(&cd_offset.to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes()); // comment len
        archive
    }

    #[test]
    fn reads_npy_v1_v2_c_fortran_3d_compound_and_hot_reload_zero_hold() {
        let dir = tempfile::tempdir().expect("tempdir");
        let engine = NumpyEngine::new();

        // 1. 2D Fortran-order float64 matrix (3 rows × 2 cols)
        // Fortran layout: col0=[10.0, 20.0, 30.0], col1=[1.5, 2.5, 3.5]
        let f_payload: Vec<u8> = [10.0_f64, 20.0, 30.0, 1.5, 2.5, 3.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let p_2d = dir.path().join("matrix_f.npy");
        std::fs::write(
            &p_2d,
            make_npy_bytes(
                1,
                "{'descr': '<f8', 'fortran_order': True, 'shape': (3, 2), }",
                &f_payload,
            ),
        )
        .unwrap();

        let addr_2d = DatasetAddress::new(&p_2d, FileFormat::Numpy, "/");
        let meta_2d = engine.inspect_dataset_meta(&addr_2d).expect("meta 2d");
        assert_eq!(meta_2d.row_count, 3);
        assert_eq!(meta_2d.col_count, 2);

        let slice_2d = engine
            .read_table_slice(&SliceRequest {
                address: addr_2d.clone(),
                row_offset: 0,
                row_limit: 3,
                col_indices: None,
            })
            .expect("slice 2d");
        assert_eq!(slice_2d.columns[0].cell_at(2), CellRef::Float64(30.0));
        assert_eq!(slice_2d.columns[1].cell_at(1), CellRef::Float64(2.5));

        // Zero-Hold overwrite test + F5 invalidation
        let f_payload_v2: Vec<u8> = [99.0_f64, 20.0, 30.0, 1.5, 2.5, 9.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(
            &p_2d,
            make_npy_bytes(
                2,
                "{'descr': '<f8', 'fortran_order': True, 'shape': (3, 2), }",
                &f_payload_v2,
            ),
        )
        .unwrap();
        engine.invalidate_cache(Some(&p_2d));
        let slice_reloaded = engine
            .read_table_slice(&SliceRequest {
                address: addr_2d,
                row_offset: 0,
                row_limit: 3,
                col_indices: None,
            })
            .expect("slice reloaded");
        assert_eq!(slice_reloaded.columns[0].cell_at(0), CellRef::Float64(99.0));
        assert_eq!(slice_reloaded.columns[1].cell_at(2), CellRef::Float64(9.5));

        // 2. Structured compound dtype with padding + datetime64 + GBK fixed string
        let mut rec_payload = Vec::new();
        // row 0: ts=20261207 (i64), pad 4 bytes, symbol="rb2505\0\0" (|S8), close=3521.5 (f64)
        rec_payload.extend_from_slice(&20261207_i64.to_le_bytes());
        rec_payload.extend_from_slice(&[0u8; 4]);
        rec_payload.extend_from_slice(b"rb2505\0\0");
        rec_payload.extend_from_slice(&3521.5_f64.to_le_bytes());

        let p_struct = dir.path().join("ticks.npy");
        std::fs::write(
            &p_struct,
            make_npy_bytes(
                1,
                "{'descr': [('trade_date', '<i8'), ('', '|V4'), ('symbol', '|S8'), ('close', '<f8')], 'fortran_order': False, 'shape': (1,), }",
                &rec_payload,
            ),
        )
        .unwrap();
        let addr_st = DatasetAddress::new(&p_struct, FileFormat::Numpy, "/");
        let meta_st = engine.inspect_dataset_meta(&addr_st).expect("meta struct");
        assert_eq!(meta_st.col_count, 3);
        assert_eq!(meta_st.columns[0].name, "trade_date");
        assert_eq!(
            meta_st.columns[0].inferred_timestamp,
            Some(TimestampEncoding::CalendarDate8)
        );
        assert_eq!(meta_st.columns[1].name, "symbol");
        assert!(meta_st.columns[1].frozen_by_default);
        let sl_st = engine
            .read_table_slice(&SliceRequest {
                address: addr_st,
                row_offset: 0,
                row_limit: 1,
                col_indices: None,
            })
            .unwrap();
        assert_eq!(sl_st.columns[0].cell_at(0), CellRef::Int64(20261207));
        assert_eq!(sl_st.columns[2].cell_at(0), CellRef::Float64(3521.5));

        // 3. 3D tensor `[2, 3, 4]` interactive slicing along axis 0 index 1
        let t3_vals: Vec<u8> = (0..24)
            .map(|i| i as f64)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let p_3d = dir.path().join("tensor3d.npy");
        std::fs::write(
            &p_3d,
            make_npy_bytes(
                1,
                "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3, 4), }",
                &t3_vals,
            ),
        )
        .unwrap();
        let mut addr_3d = DatasetAddress::new(&p_3d, FileFormat::Numpy, "/");
        addr_3d.slice_3d = Some(Slice3DSpec {
            fixed_axis: 0,
            fixed_index: 1,
            axis_len: 2,
        });
        let meta_3d = engine.inspect_dataset_meta(&addr_3d).unwrap();
        assert_eq!(meta_3d.row_count, 3);
        assert_eq!(meta_3d.col_count, 4);
        let sl_3d = engine
            .read_table_slice(&SliceRequest {
                address: addr_3d,
                row_offset: 0,
                row_limit: 3,
                col_indices: None,
            })
            .unwrap();
        // index (1, 0, 0) = 12.0, index (1, 2, 3) = 23.0
        assert_eq!(sl_3d.columns[0].cell_at(0), CellRef::Float64(12.0));
        assert_eq!(sl_3d.columns[3].cell_at(2), CellRef::Float64(23.0));
    }

    #[test]
    fn reads_npz_store_and_deflate_and_outer_gz_and_streams_chart() {
        let dir = tempfile::tempdir().expect("tempdir");
        let engine = NumpyEngine::new();

        // 10,000-row 1D price array (for streaming MinMax chart downsampling) + 2D compressed matrix
        let n = 10_000usize;
        let mut prices: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.01).sin() * 5.0).collect();
        prices[2_345] = 10.0; // global valley
        prices[7_890] = 250.0; // global peak
        let prices_bytes: Vec<u8> = prices.iter().flat_map(|v| v.to_le_bytes()).collect();
        let npy_prices = make_npy_bytes(
            1,
            &format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({n},), }}"),
            &prices_bytes,
        );

        let mat_bytes: Vec<u8> = [1_i64, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let npy_mat = make_npy_bytes(
            1,
            "{'descr': '<i8', 'fortran_order': False, 'shape': (2, 2), }",
            &mat_bytes,
        );

        // Build mixed `.npz` with one uncompressed STORE array and one DEFLATE compressed array
        let npz_bytes = make_npz_bytes(&[
            ("prices.npy", &npy_prices, false),
            ("factors.npy", &npy_mat, true),
        ]);
        let p_npz = dir.path().join("bundle.npz");
        std::fs::write(&p_npz, &npz_bytes).unwrap();

        let (_stamp, tree) = engine.inspect_file_tree(&p_npz).expect("inspect npz");
        assert_eq!(tree.len(), 2);
        assert_eq!(tree[0].name, "prices");
        assert_eq!(tree[1].name, "factors");

        // Root `/` summary table
        let root_addr = DatasetAddress::new(&p_npz, FileFormat::Numpy, "/");
        let root_meta = engine.inspect_dataset_meta(&root_addr).unwrap();
        assert_eq!(root_meta.row_count, 2);
        assert_eq!(root_meta.col_count, 6);

        // Lazy DEFLATE child `factors`
        let f_addr = DatasetAddress::new(&p_npz, FileFormat::Numpy, "/factors");
        let f_sl = engine
            .read_table_slice(&SliceRequest {
                address: f_addr,
                row_offset: 0,
                row_limit: 2,
                col_indices: None,
            })
            .unwrap();
        assert_eq!(f_sl.columns[0].cell_at(0), CellRef::Int64(1));
        assert_eq!(f_sl.columns[1].cell_at(1), CellRef::Int64(4));

        // Streaming MinMax chart on 10,000-row STORE child `prices`
        let p_addr = DatasetAddress::new(&p_npz, FileFormat::Numpy, "/prices");
        let chart = engine
            .read_chart_series(&ChartSeriesRequest {
                address: p_addr,
                row_start: 0,
                row_end: None,
                target_buckets: 400,
                kind: ChartSeriesKind::Line {
                    x_col: None,
                    y_cols: vec![0],
                },
            })
            .expect("chart");
        match chart {
            ChartDataResult::Lines {
                downsampled,
                series,
                total_rows_scanned,
                ..
            } => {
                assert!(downsampled);
                assert_eq!(total_rows_scanned, 10_000);
                let pts = &series[0].1;
                assert_eq!(
                    pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min),
                    10.0
                );
                assert_eq!(
                    pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max),
                    250.0
                );
            }
            _ => panic!("expected lines"),
        }

        // Outer `.npy.gz` support
        let p_gz = dir.path().join("factors.npy.gz");
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&npy_mat).unwrap();
        std::fs::write(&p_gz, gz.finish().unwrap()).unwrap();
        let gz_addr = DatasetAddress::new(&p_gz, FileFormat::Numpy, "/");
        let gz_meta = engine.inspect_dataset_meta(&gz_addr).expect("meta npy.gz");
        assert_eq!(gz_meta.row_count, 2);
        assert_eq!(gz_meta.col_count, 2);
    }
}
