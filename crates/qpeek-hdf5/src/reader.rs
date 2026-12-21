use std::ffi::{c_int, c_void, CStr};

use hdf5_metno::sync::sync;
use hdf5_metno::types::{CompoundType, FloatSize, IntSize, TypeDescriptor};
use hdf5_metno::{Dataset, Datatype};
use hdf5_metno_sys::h5i::hid_t;
use qpeek_core::{
    decode_bytes_utf8_or_gbk, format_f32_value, format_f64_value, ColumnData, CompactStringBuilder,
    LogicalType, QpeekError, QpeekResult, Slice3DSpec,
};

use crate::attrs::format_type_descriptor_short;

extern "C" {
    fn qpeek_h5d_read_hyperslab(
        ds_id: hid_t,
        mem_type_id: hid_t,
        ndims: c_int,
        start: *const u64,
        count: *const u64,
        total_elems: u64,
        buf: *mut c_void,
    ) -> c_int;

    fn qpeek_h5d_read_cols_2d(
        ds_id: hid_t,
        mem_type_id: hid_t,
        row_offset: u64,
        row_count: u64,
        num_cols: c_int,
        sorted_cols: *const u64,
        buf: *mut c_void,
    ) -> c_int;

    fn qpeek_h5t_reclaim_vlen(mem_type_id: hid_t, total_elems: u64, buf: *mut c_void) -> c_int;
}

/// RAII guard ensuring `H5Treclaim` frees variable-length heap allocations even if decoding unwinds.
struct VlenGuard<'a> {
    active: bool,
    mem_type_id: hid_t,
    total_elems: usize,
    buf: &'a mut [u8],
}

impl<'a> VlenGuard<'a> {
    fn new(desc: &TypeDescriptor, mem_dtype: &Datatype, total_elems: usize, buf: &'a mut [u8]) -> Self {
        Self {
            active: total_elems > 0 && contains_vlen(desc),
            mem_type_id: mem_dtype.id(),
            total_elems,
            buf,
        }
    }

    fn as_slice(&self) -> &[u8] {
        self.buf
    }
}

impl Drop for VlenGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let id = self.mem_type_id;
            let n = self.total_elems as u64;
            let ptr = self.buf.as_mut_ptr().cast();
            let _ = sync(|| unsafe { qpeek_h5t_reclaim_vlen(id, n, ptr) });
        }
    }
}

/// Resolved 2D tabular view geometry over an HDF5 dataset (0D, 1D, 1D/2D Compound, 2D, 3D slice, 4D+).
#[derive(Debug, Clone)]
pub enum TabularLayout {
    Scalar {
        compound: Option<CompoundType>,
    },
    Compound1D {
        rows: usize,
        raw_ndims: usize,
        raw_shape: Vec<usize>,
        compound: CompoundType,
    },
    Vector1D {
        rows: usize,
    },
    Matrix2D {
        rows: usize,
        cols: usize,
    },
    Slice3D {
        spec: Slice3DSpec,
        rows: usize,
        cols: usize,
    },
    HighDimPinned {
        rank: usize,
        rows: usize,
        cols: usize,
    },
}

impl TabularLayout {
    pub fn resolve(shape: &[usize], desc: &TypeDescriptor, requested_3d: Option<Slice3DSpec>) -> Self {
        match shape.len() {
            0 => {
                let compound = match desc {
                    TypeDescriptor::Compound(ct) => Some(ct.clone()),
                    _ => None,
                };
                Self::Scalar { compound }
            }
            1 => {
                let rows = shape[0];
                if let TypeDescriptor::Compound(ct) = desc {
                    Self::Compound1D {
                        rows,
                        raw_ndims: 1,
                        raw_shape: shape.to_vec(),
                        compound: ct.clone(),
                    }
                } else {
                    Self::Vector1D { rows }
                }
            }
            2 => {
                // Support MATLAB / recarray `[N, 1]` or `[1, N]` 2D Compound datasets cleanly as a table!
                if let TypeDescriptor::Compound(ct) = desc {
                    if shape[1] == 1 || shape[0] == 1 {
                        let rows = if shape[0] == 0 || shape[1] == 0 {
                            0
                        } else {
                            shape[0] * shape[1]
                        };
                        return Self::Compound1D {
                            rows,
                            raw_ndims: 2,
                            raw_shape: shape.to_vec(),
                            compound: ct.clone(),
                        };
                    }
                }
                Self::Matrix2D {
                    rows: shape[0],
                    cols: shape[1],
                }
            }
            3 => {
                let fixed_axis = requested_3d.map_or(0, |s| s.fixed_axis.min(2));
                let axis_len = shape[fixed_axis];
                let fixed_index = if axis_len == 0 {
                    0
                } else {
                    requested_3d
                        .map_or(0, |s| s.fixed_index)
                        .min(axis_len - 1)
                };
                let (mut rows, cols) = match fixed_axis {
                    0 => (shape[1], shape[2]),
                    1 => (shape[0], shape[2]),
                    _ => (shape[0], shape[1]),
                };
                // If the pinned axis has extent 0 (e.g. extensible `[0, 10, 5]`), slice has 0 rows!
                if axis_len == 0 {
                    rows = 0;
                }
                Self::Slice3D {
                    spec: Slice3DSpec {
                        fixed_axis,
                        fixed_index,
                        axis_len,
                    },
                    rows,
                    cols,
                }
            }
            rank => {
                let has_empty_leading = shape[..rank - 2].contains(&0);
                Self::HighDimPinned {
                    rank,
                    rows: if has_empty_leading { 0 } else { shape[rank - 2] },
                    cols: shape[rank - 1],
                }
            }
        }
    }

    pub fn row_count(&self) -> usize {
        match self {
            Self::Scalar { .. } => 1,
            Self::Compound1D { rows, .. }
            | Self::Vector1D { rows }
            | Self::Matrix2D { rows, .. }
            | Self::Slice3D { rows, .. }
            | Self::HighDimPinned { rows, .. } => *rows,
        }
    }

    pub fn col_count(&self) -> usize {
        match self {
            Self::Scalar { compound } => compound.as_ref().map_or(1, |c| c.fields.len()),
            Self::Compound1D { compound, .. } => compound.fields.len(),
            Self::Vector1D { .. } => 1,
            Self::Matrix2D { cols, .. }
            | Self::Slice3D { cols, .. }
            | Self::HighDimPinned { cols, .. } => *cols,
        }
    }

    pub fn resolved_slice_3d(&self) -> Option<Slice3DSpec> {
        match self {
            Self::Slice3D { spec, .. } => Some(*spec),
            _ => None,
        }
    }
}

pub fn map_hdf5_type(desc: &TypeDescriptor) -> LogicalType {
    match desc {
        TypeDescriptor::Integer(_) => LogicalType::Int64,
        TypeDescriptor::Unsigned(_) => LogicalType::UInt64,
        TypeDescriptor::Float(FloatSize::U4) => LogicalType::Float32,
        TypeDescriptor::Float(FloatSize::U8) => LogicalType::Float64,
        TypeDescriptor::Boolean => LogicalType::Boolean,
        TypeDescriptor::FixedAscii(n) | TypeDescriptor::FixedUnicode(n) => {
            LogicalType::FixedBytes(*n)
        }
        TypeDescriptor::FixedArray(inner, n)
            if matches!(inner.as_ref(), TypeDescriptor::Unsigned(IntSize::U1)) =>
        {
            LogicalType::FixedBytes(*n)
        }
        TypeDescriptor::FixedArray(_, _)
        | TypeDescriptor::VarLenAscii
        | TypeDescriptor::VarLenUnicode
        | TypeDescriptor::Enum(_) => LogicalType::Utf8,
        other => LogicalType::Unknown(format_type_descriptor_short(other)),
    }
}

fn contains_vlen(desc: &TypeDescriptor) -> bool {
    match desc {
        TypeDescriptor::VarLenAscii
        | TypeDescriptor::VarLenUnicode
        | TypeDescriptor::VarLenArray(_) => true,
        TypeDescriptor::FixedArray(inner, _) => contains_vlen(inner),
        TypeDescriptor::Compound(ct) => ct.fields.iter().any(|f| contains_vlen(&f.ty)),
        _ => false,
    }
}

fn descriptor_byte_size(desc: &TypeDescriptor) -> usize {
    match desc {
        TypeDescriptor::Integer(s) | TypeDescriptor::Unsigned(s) => match s {
            IntSize::U1 => 1,
            IntSize::U2 => 2,
            IntSize::U4 => 4,
            IntSize::U8 => 8,
        },
        TypeDescriptor::Float(FloatSize::U4) => 4,
        TypeDescriptor::Float(FloatSize::U8) => 8,
        TypeDescriptor::Boolean => 1,
        TypeDescriptor::FixedAscii(n) | TypeDescriptor::FixedUnicode(n) => *n,
        TypeDescriptor::VarLenAscii | TypeDescriptor::VarLenUnicode => {
            std::mem::size_of::<*const std::ffi::c_char>()
        }
        TypeDescriptor::Enum(e) => match e.size {
            IntSize::U1 => 1,
            IntSize::U2 => 2,
            IntSize::U4 => 4,
            IntSize::U8 => 8,
        },
        TypeDescriptor::FixedArray(inner, n) => descriptor_byte_size(inner).saturating_mul(*n),
        TypeDescriptor::Compound(ct) => ct.size,
        TypeDescriptor::VarLenArray(_) => std::mem::size_of::<hdf5_metno_sys::h5t::hvl_t>(),
        _ => 0,
    }
}

fn read_raw_hyperslab(
    ds: &Dataset,
    mem_dtype: &Datatype,
    start: &[u64],
    count: &[u64],
    total_elems: usize,
) -> QpeekResult<Vec<u8>> {
    let elem_size = mem_dtype.size();
    let total_bytes = total_elems
        .checked_mul(elem_size)
        .ok_or_else(|| QpeekError::engine("HDF5", "Buffer byte size overflow"))?;
    let mut buf = vec![0u8; total_bytes];
    if total_elems == 0 {
        return Ok(buf);
    }

    let rc = sync(|| unsafe {
        qpeek_h5d_read_hyperslab(
            ds.id(),
            mem_dtype.id(),
            start.len() as c_int,
            start.as_ptr(),
            count.as_ptr(),
            total_elems as u64,
            buf.as_mut_ptr().cast(),
        )
    });

    if rc < 0 {
        return Err(QpeekError::engine(
            "HDF5",
            format!(
                "H5Dread failed for dataset '{}' (start={start:?}, count={count:?})",
                ds.name()
            ),
        ));
    }

    Ok(buf)
}

fn read_raw_cols_2d(
    ds: &Dataset,
    mem_dtype: &Datatype,
    row_offset: usize,
    row_count: usize,
    sorted_cols: &[u64],
) -> QpeekResult<Vec<u8>> {
    let elem_size = mem_dtype.size();
    let total_elems = row_count
        .checked_mul(sorted_cols.len())
        .ok_or_else(|| QpeekError::engine("HDF5", "Element count overflow"))?;
    let total_bytes = total_elems
        .checked_mul(elem_size)
        .ok_or_else(|| QpeekError::engine("HDF5", "Buffer byte size overflow"))?;
    let mut buf = vec![0u8; total_bytes];
    if total_elems == 0 {
        return Ok(buf);
    }

    let rc = sync(|| unsafe {
        qpeek_h5d_read_cols_2d(
            ds.id(),
            mem_dtype.id(),
            row_offset as u64,
            row_count as u64,
            sorted_cols.len() as c_int,
            sorted_cols.as_ptr(),
            buf.as_mut_ptr().cast(),
        )
    });

    if rc < 0 {
        return Err(QpeekError::engine(
            "HDF5",
            format!("H5Dread 2D union column read failed for '{}'", ds.name()),
        ));
    }

    Ok(buf)
}

fn format_single_element_inline(bytes: &[u8], desc: &TypeDescriptor) -> Option<String> {
    match desc {
        TypeDescriptor::Integer(IntSize::U1) => Some((bytes[0] as i8).to_string()),
        TypeDescriptor::Integer(IntSize::U2) => {
            Some(i16::from_ne_bytes(bytes[..2].try_into().ok()?).to_string())
        }
        TypeDescriptor::Integer(IntSize::U4) => {
            Some(i32::from_ne_bytes(bytes[..4].try_into().ok()?).to_string())
        }
        TypeDescriptor::Integer(IntSize::U8) => {
            Some(i64::from_ne_bytes(bytes[..8].try_into().ok()?).to_string())
        }
        TypeDescriptor::Unsigned(IntSize::U1) => Some(bytes[0].to_string()),
        TypeDescriptor::Unsigned(IntSize::U2) => {
            Some(u16::from_ne_bytes(bytes[..2].try_into().ok()?).to_string())
        }
        TypeDescriptor::Unsigned(IntSize::U4) => {
            Some(u32::from_ne_bytes(bytes[..4].try_into().ok()?).to_string())
        }
        TypeDescriptor::Unsigned(IntSize::U8) => {
            Some(u64::from_ne_bytes(bytes[..8].try_into().ok()?).to_string())
        }
        TypeDescriptor::Float(FloatSize::U4) => {
            let v = f32::from_ne_bytes(bytes[..4].try_into().ok()?);
            Some(format_f32_value(v, false).0)
        }
        TypeDescriptor::Float(FloatSize::U8) => {
            let v = f64::from_ne_bytes(bytes[..8].try_into().ok()?);
            Some(format_f64_value(v, false).0)
        }
        TypeDescriptor::Boolean => Some(if bytes[0] != 0 { "true" } else { "false" }.to_string()),
        TypeDescriptor::FixedAscii(n) | TypeDescriptor::FixedUnicode(n) => {
            Some(decode_bytes_utf8_or_gbk(&bytes[..(*n).min(bytes.len())]).into_owned())
        }
        _ => None,
    }
}

/// Reads a single column's values out of a strided native byte buffer (`row_count` elements,
/// each starting at `row * row_stride + col_offset`).
fn decode_strided_column(
    raw: &[u8],
    row_count: usize,
    row_stride: usize,
    col_offset: usize,
    desc: &TypeDescriptor,
) -> ColumnData {
    if row_count == 0 {
        return ColumnData::Nulls(0);
    }
    let field_sz = descriptor_byte_size(desc);
    let last_end = (row_count - 1)
        .saturating_mul(row_stride)
        .saturating_add(col_offset)
        .saturating_add(field_sz);
    if field_sz > 0 && (col_offset.saturating_add(field_sz) > row_stride || last_end > raw.len()) {
        let mut b = CompactStringBuilder::with_capacity(row_count, row_count * 12);
        for _ in 0..row_count {
            b.push_str("<bounds err>");
        }
        return b.finish();
    }

    match desc {
        TypeDescriptor::Integer(IntSize::U1) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(i64::from(raw[p] as i8));
            }
            ColumnData::Int64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Integer(IntSize::U2) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(i64::from(i16::from_ne_bytes([raw[p], raw[p + 1]])));
            }
            ColumnData::Int64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Integer(IntSize::U4) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(i64::from(i32::from_ne_bytes([
                    raw[p],
                    raw[p + 1],
                    raw[p + 2],
                    raw[p + 3],
                ])));
            }
            ColumnData::Int64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Integer(IntSize::U8) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(i64::from_ne_bytes(raw[p..p + 8].try_into().unwrap()));
            }
            ColumnData::Int64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Unsigned(IntSize::U1) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(u64::from(raw[p]));
            }
            ColumnData::UInt64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Unsigned(IntSize::U2) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(u64::from(u16::from_ne_bytes([raw[p], raw[p + 1]])));
            }
            ColumnData::UInt64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Unsigned(IntSize::U4) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(u64::from(u32::from_ne_bytes([
                    raw[p],
                    raw[p + 1],
                    raw[p + 2],
                    raw[p + 3],
                ])));
            }
            ColumnData::UInt64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Unsigned(IntSize::U8) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(u64::from_ne_bytes(raw[p..p + 8].try_into().unwrap()));
            }
            ColumnData::UInt64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Float(FloatSize::U4) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(f32::from_ne_bytes(raw[p..p + 4].try_into().unwrap()));
            }
            ColumnData::Float32 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Float(FloatSize::U8) => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(f64::from_ne_bytes(raw[p..p + 8].try_into().unwrap()));
            }
            ColumnData::Float64 {
                values,
                validity: None,
            }
        }
        TypeDescriptor::Boolean => {
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(raw[p] != 0);
            }
            ColumnData::Bool {
                values,
                validity: None,
            }
        }
        TypeDescriptor::FixedAscii(len) | TypeDescriptor::FixedUnicode(len) => {
            let len = *len;
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(raw[p..p + len].to_vec());
            }
            ColumnData::Bytes {
                values,
                validity: None,
            }
        }
        TypeDescriptor::FixedArray(inner, len)
            if matches!(inner.as_ref(), TypeDescriptor::Unsigned(IntSize::U1)) =>
        {
            let len = *len;
            let mut values = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                values.push(raw[p..p + len].to_vec());
            }
            ColumnData::Bytes {
                values,
                validity: None,
            }
        }
        TypeDescriptor::FixedArray(inner, len) => {
            let len = *len;
            let elem_sz = descriptor_byte_size(inner);
            if elem_sz > 0 {
                let show = len.min(16);
                let mut builder = CompactStringBuilder::with_capacity(row_count, row_count * show * 8);
                let mut cell_buf = String::with_capacity(show * 10 + 8);
                for r in 0..row_count {
                    let base = r * row_stride + col_offset;
                    cell_buf.clear();
                    cell_buf.push('[');
                    let mut ok = true;
                    for k in 0..show {
                        if k > 0 {
                            cell_buf.push_str(", ");
                        }
                        let off = base + k * elem_sz;
                        if let Some(s) = format_single_element_inline(&raw[off..off + elem_sz], inner)
                        {
                            cell_buf.push_str(&s);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        if len > show {
                            cell_buf.push_str(", ...]");
                        } else {
                            cell_buf.push(']');
                        }
                        builder.push_str(&cell_buf);
                    } else {
                        let label = format!("<{}>", format_type_descriptor_short(desc));
                        builder.push_str(&label);
                    }
                }
                return builder.finish();
            }
            let label = format!("<{}>", format_type_descriptor_short(desc));
            let mut b = CompactStringBuilder::with_capacity(row_count, row_count * label.len());
            for _ in 0..row_count {
                b.push_str(&label);
            }
            b.finish()
        }
        TypeDescriptor::VarLenAscii | TypeDescriptor::VarLenUnicode => {
            let ptr_size = std::mem::size_of::<*const std::ffi::c_char>();
            let mut builder = CompactStringBuilder::with_capacity(row_count, row_count * 12);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                let ptr_bytes = &raw[p..p + ptr_size];
                let ptr = usize::from_ne_bytes(ptr_bytes.try_into().unwrap())
                    as *const std::ffi::c_char;
                if ptr.is_null() {
                    builder.push_str("");
                } else {
                    let cstr = unsafe { CStr::from_ptr(ptr) };
                    builder.push_str(&decode_bytes_utf8_or_gbk(cstr.to_bytes()));
                }
            }
            builder.finish()
        }
        TypeDescriptor::Enum(enum_ty) => {
            let mut builder = CompactStringBuilder::with_capacity(row_count, row_count * 8);
            for r in 0..row_count {
                let p = r * row_stride + col_offset;
                let raw_val: u64 = match (enum_ty.signed, enum_ty.size) {
                    (false, IntSize::U1) => u64::from(raw[p]),
                    (false, IntSize::U2) => u64::from(u16::from_ne_bytes([raw[p], raw[p + 1]])),
                    (false, IntSize::U4) => {
                        u64::from(u32::from_ne_bytes(raw[p..p + 4].try_into().unwrap()))
                    }
                    (false, IntSize::U8) => u64::from_ne_bytes(raw[p..p + 8].try_into().unwrap()),
                    (true, IntSize::U1) => i64::from(raw[p] as i8) as u64,
                    (true, IntSize::U2) => {
                        i64::from(i16::from_ne_bytes([raw[p], raw[p + 1]])) as u64
                    }
                    (true, IntSize::U4) => {
                        i64::from(i32::from_ne_bytes(raw[p..p + 4].try_into().unwrap())) as u64
                    }
                    (true, IntSize::U8) => {
                        i64::from_ne_bytes(raw[p..p + 8].try_into().unwrap()) as u64
                    }
                };
                if let Some(m) = enum_ty.members.iter().find(|m| m.value == raw_val) {
                    builder.push_str(&m.name);
                } else if enum_ty.signed {
                    builder.push_str(&(raw_val as i64).to_string());
                } else {
                    builder.push_str(&raw_val.to_string());
                }
            }
            builder.finish()
        }
        other => {
            let label = format!("<{}>", format_type_descriptor_short(other));
            let mut builder =
                CompactStringBuilder::with_capacity(row_count, row_count * label.len());
            for _ in 0..row_count {
                builder.push_str(&label);
            }
            builder.finish()
        }
    }
}

/// Reads a rectangular slice `(row_offset..row_offset+row_limit, col_indices)` from an opened
/// HDF5 `Dataset` according to its resolved `TabularLayout`.
pub fn read_dataset_columns(
    ds: &Dataset,
    desc: &TypeDescriptor,
    layout: &TabularLayout,
    row_offset: usize,
    row_limit: usize,
    col_indices: &[usize],
) -> QpeekResult<Vec<ColumnData>> {
    let total_rows = layout.row_count();
    let total_cols = layout.col_count();

    for &c in col_indices {
        if c >= total_cols {
            return Err(QpeekError::InvalidSlice(format!(
                "column index {c} out of bounds (total {total_cols})"
            )));
        }
    }

    if total_rows == 0 || row_offset >= total_rows || row_limit == 0 || col_indices.is_empty() {
        return Ok((0..col_indices.len())
            .map(|_| ColumnData::Nulls(0))
            .collect());
    }

    let row_count = row_limit.min(total_rows.saturating_sub(row_offset));
    let mem_dtype = Datatype::from_descriptor(desc).map_err(|e| {
        QpeekError::engine("HDF5", format!("Unsupported memory datatype {desc:?}: {e}"))
    })?;
    let elem_size = mem_dtype.size();

    match layout {
        TabularLayout::Scalar { compound } => {
            if let Some(ct) = compound {
                if ct.size > elem_size {
                    return Err(QpeekError::engine(
                        "HDF5",
                        format!(
                            "Compound descriptor size ({}) exceeds native dtype size ({elem_size})",
                            ct.size
                        ),
                    ));
                }
            }
            let mut raw = read_raw_hyperslab(ds, &mem_dtype, &[], &[], 1)?;
            let guard = VlenGuard::new(desc, &mem_dtype, 1, &mut raw);
            let cols = match compound {
                Some(ct) => col_indices
                    .iter()
                    .map(|&c| {
                        let f = &ct.fields[c];
                        decode_strided_column(guard.as_slice(), 1, elem_size, f.offset, &f.ty)
                    })
                    .collect(),
                None => {
                    let col = decode_strided_column(guard.as_slice(), 1, elem_size, 0, desc);
                    vec![col; col_indices.len()]
                }
            };
            Ok(cols)
        }

        TabularLayout::Compound1D {
            raw_ndims,
            raw_shape,
            compound,
            ..
        } => {
            if compound.size > elem_size {
                return Err(QpeekError::engine(
                    "HDF5",
                    format!(
                        "Compound descriptor size ({}) exceeds native dtype size ({elem_size})",
                        compound.size
                    ),
                ));
            }
            let mut raw = if *raw_ndims == 2 {
                let (start, count) = if raw_shape.get(1) == Some(&1) {
                    ([row_offset as u64, 0], [row_count as u64, 1])
                } else {
                    ([0, row_offset as u64], [1, row_count as u64])
                };
                read_raw_hyperslab(ds, &mem_dtype, &start, &count, row_count)?
            } else {
                let start = [row_offset as u64];
                let count = [row_count as u64];
                read_raw_hyperslab(ds, &mem_dtype, &start, &count, row_count)?
            };
            let guard = VlenGuard::new(desc, &mem_dtype, row_count, &mut raw);
            let cols = col_indices
                .iter()
                .map(|&c| {
                    let f = &compound.fields[c];
                    decode_strided_column(guard.as_slice(), row_count, elem_size, f.offset, &f.ty)
                })
                .collect();
            Ok(cols)
        }

        TabularLayout::Vector1D { .. } => {
            let start = [row_offset as u64];
            let count = [row_count as u64];
            let mut raw = read_raw_hyperslab(ds, &mem_dtype, &start, &count, row_count)?;
            let guard = VlenGuard::new(desc, &mem_dtype, row_count, &mut raw);
            let col = decode_strided_column(guard.as_slice(), row_count, elem_size, 0, desc);
            Ok(vec![col; col_indices.len()])
        }

        TabularLayout::Matrix2D { cols: total_c, .. } => {
            // Single-pass `H5S_SELECT_OR` union hyperslab read when projecting a subset of columns:
            // visits & decompresses each underlying compressed chunk AT MOST ONCE across all K columns!
            if col_indices.len() * 2 <= *total_c {
                let mut unique_sorted: Vec<u64> = col_indices.iter().map(|&c| c as u64).collect();
                unique_sorted.sort_unstable();
                unique_sorted.dedup();
                let k = unique_sorted.len();
                let total_elems = row_count
                    .checked_mul(k)
                    .ok_or_else(|| QpeekError::engine("HDF5", "Element count overflow"))?;
                let row_stride = k
                    .checked_mul(elem_size)
                    .ok_or_else(|| QpeekError::engine("HDF5", "Row stride overflow"))?;
                let mut raw = read_raw_cols_2d(ds, &mem_dtype, row_offset, row_count, &unique_sorted)?;
                let guard = VlenGuard::new(desc, &mem_dtype, total_elems, &mut raw);

                let mut decoded_unique: Vec<Option<ColumnData>> = (0..k)
                    .map(|pos| {
                        Some(decode_strided_column(
                            guard.as_slice(),
                            row_count,
                            row_stride,
                            pos * elem_size,
                            desc,
                        ))
                    })
                    .collect();

                let mut ref_counts = vec![0usize; k];
                let mut positions = Vec::with_capacity(col_indices.len());
                for &c in col_indices {
                    let pos = unique_sorted.binary_search(&(c as u64)).unwrap();
                    ref_counts[pos] += 1;
                    positions.push(pos);
                }

                let mut out = Vec::with_capacity(col_indices.len());
                for pos in positions {
                    if ref_counts[pos] > 1 {
                        ref_counts[pos] -= 1;
                        out.push(decoded_unique[pos].as_ref().unwrap().clone());
                    } else {
                        out.push(decoded_unique[pos].take().unwrap());
                    }
                }
                return Ok(out);
            }

            let start = [row_offset as u64, 0];
            let count = [row_count as u64, *total_c as u64];
            let total_elems = row_count
                .checked_mul(*total_c)
                .ok_or_else(|| QpeekError::engine("HDF5", "Element count overflow"))?;
            let row_stride = total_c
                .checked_mul(elem_size)
                .ok_or_else(|| QpeekError::engine("HDF5", "Row stride overflow"))?;
            let mut raw = read_raw_hyperslab(ds, &mem_dtype, &start, &count, total_elems)?;
            let guard = VlenGuard::new(desc, &mem_dtype, total_elems, &mut raw);
            let cols = col_indices
                .iter()
                .map(|&c| {
                    decode_strided_column(
                        guard.as_slice(),
                        row_count,
                        row_stride,
                        c * elem_size,
                        desc,
                    )
                })
                .collect();
            Ok(cols)
        }

        TabularLayout::Slice3D {
            spec,
            cols: total_c,
            ..
        } => {
            if col_indices.len() * 4 <= *total_c {
                let mut out = Vec::with_capacity(col_indices.len());
                for &c in col_indices {
                    let (start, count) = match spec.fixed_axis {
                        0 => (
                            [spec.fixed_index as u64, row_offset as u64, c as u64],
                            [1, row_count as u64, 1],
                        ),
                        1 => (
                            [row_offset as u64, spec.fixed_index as u64, c as u64],
                            [row_count as u64, 1, 1],
                        ),
                        _ => (
                            [row_offset as u64, c as u64, spec.fixed_index as u64],
                            [row_count as u64, 1, 1],
                        ),
                    };
                    let mut raw = read_raw_hyperslab(ds, &mem_dtype, &start, &count, row_count)?;
                    let guard = VlenGuard::new(desc, &mem_dtype, row_count, &mut raw);
                    let col = decode_strided_column(guard.as_slice(), row_count, elem_size, 0, desc);
                    out.push(col);
                }
                return Ok(out);
            }

            let (start, count) = match spec.fixed_axis {
                0 => (
                    [spec.fixed_index as u64, row_offset as u64, 0],
                    [1, row_count as u64, *total_c as u64],
                ),
                1 => (
                    [row_offset as u64, spec.fixed_index as u64, 0],
                    [row_count as u64, 1, *total_c as u64],
                ),
                _ => (
                    [row_offset as u64, 0, spec.fixed_index as u64],
                    [row_count as u64, *total_c as u64, 1],
                ),
            };
            let total_elems = row_count
                .checked_mul(*total_c)
                .ok_or_else(|| QpeekError::engine("HDF5", "Element count overflow"))?;
            let row_stride = total_c
                .checked_mul(elem_size)
                .ok_or_else(|| QpeekError::engine("HDF5", "Row stride overflow"))?;
            let mut raw = read_raw_hyperslab(ds, &mem_dtype, &start, &count, total_elems)?;
            let guard = VlenGuard::new(desc, &mem_dtype, total_elems, &mut raw);
            let cols = col_indices
                .iter()
                .map(|&c| {
                    decode_strided_column(
                        guard.as_slice(),
                        row_count,
                        row_stride,
                        c * elem_size,
                        desc,
                    )
                })
                .collect();
            Ok(cols)
        }

        TabularLayout::HighDimPinned {
            rank,
            cols: total_c,
            ..
        } => {
            let mut start = vec![0u64; *rank];
            let mut count = vec![1u64; *rank];
            start[*rank - 2] = row_offset as u64;
            start[*rank - 1] = 0;
            count[*rank - 2] = row_count as u64;
            count[*rank - 1] = *total_c as u64;

            let total_elems = row_count
                .checked_mul(*total_c)
                .ok_or_else(|| QpeekError::engine("HDF5", "Element count overflow"))?;
            let row_stride = total_c
                .checked_mul(elem_size)
                .ok_or_else(|| QpeekError::engine("HDF5", "Row stride overflow"))?;
            let mut raw = read_raw_hyperslab(ds, &mem_dtype, &start, &count, total_elems)?;
            let guard = VlenGuard::new(desc, &mem_dtype, total_elems, &mut raw);
            let cols = col_indices
                .iter()
                .map(|&c| {
                    decode_strided_column(
                        guard.as_slice(),
                        row_count,
                        row_stride,
                        c * elem_size,
                        desc,
                    )
                })
                .collect();
            Ok(cols)
        }
    }
}
