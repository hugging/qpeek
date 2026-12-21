use std::ffi::{c_char, c_int, c_void, CStr};

use hdf5_metno::filters::Filter;
use hdf5_metno::sync::sync;
use hdf5_metno::types::{FloatSize, IntSize, TypeDescriptor};
use hdf5_metno::{Attribute, Dataset, Datatype};
use hdf5_metno_sys::h5i::hid_t;
use qpeek_core::{decode_bytes_utf8_or_gbk, truncate_utf8_preview, KeyValueAttr};

extern "C" {
    fn qpeek_h5t_reclaim_attr_vlen(
        mem_type_id: hid_t,
        space_id: hid_t,
        buf: *mut c_void,
    ) -> c_int;
}

const MAX_ATTR_ALLOC_BYTES: usize = 16 * 1024 * 1024;
const MAX_ATTR_VLEN_ELEMS: usize = 100_000;

struct AttrVlenGuard<'a> {
    armed: bool,
    mem_type_id: hid_t,
    space_id: hid_t,
    ptrs: &'a mut [*const c_char],
}

impl Drop for AttrVlenGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mem_type_id = self.mem_type_id;
            let space_id = self.space_id;
            let ptr = self.ptrs.as_mut_ptr().cast();
            let _ = sync(|| unsafe { qpeek_h5t_reclaim_attr_vlen(mem_type_id, space_id, ptr) });
        }
    }
}

const HEADER_ATTR_CANDIDATES: &[&str] = &[
    "columns",
    "names",
    "fields",
    "col_names",
    "column_names",
    "headers",
];

/// Single-pass attribute inspection returning both `[Schema & Meta]` attributes and any column
/// header list (`columns` / `names` / `fields` / ...) without querying `H5A` twice.
pub fn read_dataset_attributes_and_headers(
    ds: &Dataset,
    expected_cols: usize,
) -> (Vec<KeyValueAttr>, Option<Vec<String>>) {
    let Ok(names) = ds.attr_names() else {
        return (Vec::new(), None);
    };

    let mut out = Vec::with_capacity(names.len());
    let mut parsed_strings: Vec<(String, Vec<String>)> = Vec::new();

    for name in names {
        let Ok(attr) = ds.attr(&name) else {
            continue;
        };
        let dtype_str = attr
            .dtype()
            .ok()
            .and_then(|d| d.to_descriptor().ok())
            .map(|td| format_type_descriptor_short(&td))
            .unwrap_or_else(|| "unknown".to_string());

        let value = if let Some(strs) = read_string_list_attr(&attr) {
            let preview = format_preview_list(&strs);
            if HEADER_ATTR_CANDIDATES
                .iter()
                .any(|cand| name.eq_ignore_ascii_case(cand))
            {
                parsed_strings.push((name.clone(), strs));
            }
            preview
        } else {
            format_non_string_attribute_value(&attr)
        };

        out.push(KeyValueAttr {
            key: name,
            dtype: dtype_str,
            value,
        });
    }

    let mut resolved_headers = None;
    if expected_cols > 0 {
        for candidate in HEADER_ATTR_CANDIDATES {
            if let Some((_, cols)) = parsed_strings
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(candidate))
            {
                if let Some(matched) = match_header_list(cols, expected_cols) {
                    resolved_headers = Some(matched);
                    break;
                }
            }
        }
    }

    (out, resolved_headers)
}

fn match_header_list(cols: &[String], expected_cols: usize) -> Option<Vec<String>> {
    if cols.len() == expected_cols {
        return Some(cols.to_vec());
    }
    if cols.len() == 1 && expected_cols > 1 {
        let single = cols[0].trim();
        let split: Vec<String> = if single.starts_with('[') && single.ends_with(']') {
            single
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(',')
                .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
                .filter(|s| !s.is_empty())
                .collect()
        } else {
            single
                .split([',', ';', '\t'])
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };
        if split.len() == expected_cols {
            return Some(split);
        }
    }
    None
}

/// Safely reads an attribute whose elements are fixed-length or variable-length ASCII/Unicode strings.
///
/// Never uses `VarLenUnicode::as_str()` / `VarLenAscii::as_str()` (which call `from_utf8_unchecked`
/// on raw disk bytes and cause Undefined Behavior on GBK-encoded Chinese C++/CTP attributes).
pub fn read_string_list_attr(attr: &Attribute) -> Option<Vec<String>> {
    let dtype = attr.dtype().ok()?;
    let desc = dtype.to_descriptor().ok()?;
    let total_elems = attr.size();
    if total_elems == 0 {
        return Some(Vec::new());
    }

    match desc {
        TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii => {
            if total_elems > MAX_ATTR_VLEN_ELEMS {
                return None;
            }
            let mem_dtype = Datatype::from_descriptor(&desc).ok()?;
            let space = attr.space().ok()?;
            let mut ptrs: Vec<*const c_char> = vec![std::ptr::null(); total_elems];
            let mut guard = AttrVlenGuard {
                armed: false,
                mem_type_id: mem_dtype.id(),
                space_id: space.id(),
                ptrs: &mut ptrs,
            };
            let ok = sync(|| unsafe {
                hdf5_metno_sys::h5a::H5Aread(
                    attr.id(),
                    mem_dtype.id(),
                    guard.ptrs.as_mut_ptr().cast(),
                ) >= 0
            });
            if !ok {
                return None;
            }
            guard.armed = true;
            let mut out = Vec::with_capacity(total_elems);
            for &p in guard.ptrs.iter() {
                if p.is_null() {
                    out.push(String::new());
                } else {
                    let bytes = unsafe { CStr::from_ptr(p).to_bytes() };
                    out.push(decode_bytes_utf8_or_gbk(bytes).into_owned());
                }
            }
            drop(guard);
            Some(out)
        }
        TypeDescriptor::FixedAscii(len) | TypeDescriptor::FixedUnicode(len) => {
            if len == 0 {
                return Some(vec![String::new(); total_elems.min(MAX_ATTR_VLEN_ELEMS)]);
            }
            let total_bytes = total_elems.checked_mul(len)?;
            if total_bytes > MAX_ATTR_ALLOC_BYTES {
                return None;
            }
            let mut raw = vec![0u8; total_bytes];
            let ok = sync(|| unsafe {
                hdf5_metno_sys::h5a::H5Aread(attr.id(), dtype.id(), raw.as_mut_ptr().cast()) >= 0
            });
            if !ok {
                return None;
            }
            let mut out = Vec::with_capacity(total_elems);
            for chunk in raw.chunks_exact(len) {
                out.push(decode_bytes_utf8_or_gbk(chunk).into_owned());
            }
            Some(out)
        }
        _ => None,
    }
}

fn format_non_string_attribute_value(attr: &Attribute) -> String {
    let Ok(dtype) = attr.dtype() else {
        return "<unreadable>".to_string();
    };
    let Ok(desc) = dtype.to_descriptor() else {
        return "<opaque>".to_string();
    };

    match desc {
        TypeDescriptor::Integer(IntSize::U1) => attr
            .read_raw::<i8>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<i8 error>".to_string()),
        TypeDescriptor::Integer(IntSize::U2) => attr
            .read_raw::<i16>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<i16 error>".to_string()),
        TypeDescriptor::Integer(IntSize::U4) => attr
            .read_raw::<i32>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<i32 error>".to_string()),
        TypeDescriptor::Integer(IntSize::U8) => attr
            .read_raw::<i64>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<i64 error>".to_string()),
        TypeDescriptor::Unsigned(IntSize::U1) => attr
            .read_raw::<u8>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<u8 error>".to_string()),
        TypeDescriptor::Unsigned(IntSize::U2) => attr
            .read_raw::<u16>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<u16 error>".to_string()),
        TypeDescriptor::Unsigned(IntSize::U4) => attr
            .read_raw::<u32>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<u32 error>".to_string()),
        TypeDescriptor::Unsigned(IntSize::U8) => attr
            .read_raw::<u64>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<u64 error>".to_string()),
        TypeDescriptor::Float(FloatSize::U4) => attr
            .read_raw::<f32>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<f32 error>".to_string()),
        TypeDescriptor::Float(FloatSize::U8) => attr
            .read_raw::<f64>()
            .map(|v| format_preview_list(&v.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .unwrap_or_else(|_| "<f64 error>".to_string()),
        TypeDescriptor::Boolean => {
            // Read into `Vec<u8>` (never `Vec<bool>`) so C truthy bytes like `0xFF` or `2` never trigger Rust UB!
            let n = attr.size();
            if n == 0 {
                return "[]".to_string();
            }
            let Ok(u8_dt) = Datatype::from_descriptor(&TypeDescriptor::Boolean) else {
                return "<bool error>".to_string();
            };
            let step = u8_dt.size().max(1);
            let Some(total_bytes) = n.checked_mul(step) else {
                return "<bool too large>".to_string();
            };
            if total_bytes > MAX_ATTR_ALLOC_BYTES {
                return format!("<bool[{n}]>");
            }
            let mut raw = vec![0u8; total_bytes];
            let ok = sync(|| unsafe {
                hdf5_metno_sys::h5a::H5Aread(attr.id(), u8_dt.id(), raw.as_mut_ptr().cast()) >= 0
            });
            if !ok {
                return "<bool error>".to_string();
            }
            let strs: Vec<String> = raw
                .chunks_exact(step)
                .map(|c| if c.iter().any(|&b| b != 0) { "true" } else { "false" }.to_string())
                .collect();
            format_preview_list(&strs)
        }
        other => format!("<{}>", format_type_descriptor_short(&other)),
    }
}

fn format_preview_list(items: &[String]) -> String {
    if items.is_empty() {
        return "[]".to_string();
    }
    if items.len() == 1 {
        return truncate_utf8_preview(&items[0], 237, true);
    }
    let max_show = 16;
    if items.len() <= max_show {
        format!("[{}]", items.join(", "))
    } else {
        format!(
            "[{}, ... ({} total)]",
            items[..max_show].join(", "),
            items.len()
        )
    }
}

/// Concise human-readable description of an HDF5 `TypeDescriptor`.
pub fn format_type_descriptor_short(desc: &TypeDescriptor) -> String {
    match desc {
        TypeDescriptor::Integer(IntSize::U1) => "int8".to_string(),
        TypeDescriptor::Integer(IntSize::U2) => "int16".to_string(),
        TypeDescriptor::Integer(IntSize::U4) => "int32".to_string(),
        TypeDescriptor::Integer(IntSize::U8) => "int64".to_string(),
        TypeDescriptor::Unsigned(IntSize::U1) => "uint8".to_string(),
        TypeDescriptor::Unsigned(IntSize::U2) => "uint16".to_string(),
        TypeDescriptor::Unsigned(IntSize::U4) => "uint32".to_string(),
        TypeDescriptor::Unsigned(IntSize::U8) => "uint64".to_string(),
        TypeDescriptor::Float(FloatSize::U4) => "float32".to_string(),
        TypeDescriptor::Float(FloatSize::U8) => "float64".to_string(),
        TypeDescriptor::Boolean => "bool".to_string(),
        TypeDescriptor::FixedAscii(n) => format!("|S{n} (ascii)"),
        TypeDescriptor::FixedUnicode(n) => format!("|U{n} (utf8)"),
        TypeDescriptor::VarLenAscii => "vlen_ascii".to_string(),
        TypeDescriptor::VarLenUnicode => "vlen_utf8".to_string(),
        TypeDescriptor::Enum(e) => format!("enum({} variants)", e.members.len()),
        TypeDescriptor::Compound(c) => format!("compound({} fields, {}B)", c.fields.len(), c.size),
        TypeDescriptor::FixedArray(inner, n) => {
            format!("{}[{n}]", format_type_descriptor_short(inner))
        }
        TypeDescriptor::VarLenArray(inner) => {
            format!("vlen<{}>", format_type_descriptor_short(inner))
        }
        other => format!("{other:?}"),
    }
}

/// Formats chunking, active compression filters, and compression ratio for `[Schema & Meta]`.
pub fn format_storage_summary(ds: &Dataset) -> String {
    let layout = match ds.chunk() {
        Some(chunks) => format!(
            "Chunked [{}]",
            chunks
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("×")
        ),
        None => "Contiguous".to_string(),
    };

    let filters = ds.filters();
    let filter_names: Vec<String> = filters
        .iter()
        .map(|f| match f {
            Filter::Deflate(lvl) => format!("zlib({lvl})"),
            Filter::Shuffle => "shuffle".to_string(),
            Filter::Fletcher32 => "fletcher32".to_string(),
            Filter::LZF => "lzf".to_string(),
            Filter::Blosc(comp, lvl, _) => format!("blosc({comp:?},L{lvl})"),
            Filter::User(32015, _) => "zstd(32015)".to_string(),
            Filter::User(id, _) => format!("filter({id})"),
            other => format!("{other:?}"),
        })
        .collect();

    let codec_str = if filter_names.is_empty() {
        "Uncompressed".to_string()
    } else {
        filter_names.join(" + ")
    };

    let elem_size = ds.dtype().map_or(0, |d| d.size());
    let logical_bytes = (ds.size() as u64).saturating_mul(elem_size as u64);
    let stored_bytes = ds.storage_size();

    let ratio = if stored_bytes > 0 && logical_bytes > 0 {
        format!(
            " · {:.2}× ({} -> {})",
            logical_bytes as f64 / stored_bytes as f64,
            human_bytes(logical_bytes),
            human_bytes(stored_bytes)
        )
    } else {
        String::new()
    };

    format!("HDF5 {layout} · Filters: {codec_str}{ratio}")
}

fn human_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GiB", b / GB)
    } else if b >= MB {
        format!("{:.2} MiB", b / MB)
    } else if b >= KB {
        format!("{:.1} KiB", b / KB)
    } else {
        format!("{bytes} B")
    }
}
