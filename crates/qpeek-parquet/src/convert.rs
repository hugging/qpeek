use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, Decimal128Type, Decimal256Type, Float16Type, Float32Type, Float64Type,
    Int16Type, Int32Type, Int64Type, Int8Type, Time32MillisecondType, Time32SecondType,
    Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt16Type, UInt32Type,
    UInt64Type, UInt8Type,
};
use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch};
use arrow_schema::{DataType, TimeUnit};
use qpeek_core::{ColumnData, LogicalType, TimestampEncoding};

/// Maps an Arrow `DataType` into `qpeek_core::LogicalType` and optional explicit `TimestampEncoding`.
pub fn map_arrow_type(dt: &DataType) -> (LogicalType, Option<TimestampEncoding>) {
    match dt {
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            (LogicalType::Int64, None)
        }
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            (LogicalType::UInt64, None)
        }
        DataType::Float16 | DataType::Float32 => (LogicalType::Float32, None),
        DataType::Float64 => (LogicalType::Float64, None),
        DataType::Boolean => (LogicalType::Boolean, None),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => (LogicalType::Utf8, None),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            (LogicalType::VarBytes, None)
        }
        DataType::FixedSizeBinary(n) => (LogicalType::FixedBytes((*n).max(0) as usize), None),
        DataType::Timestamp(unit, tz) => {
            let enc = match unit {
                TimeUnit::Second => TimestampEncoding::EpochSec,
                TimeUnit::Millisecond => TimestampEncoding::EpochMillis,
                TimeUnit::Microsecond => TimestampEncoding::EpochMicros,
                TimeUnit::Nanosecond => TimestampEncoding::EpochNanos,
            };
            (
                LogicalType::TimestampNs {
                    tz: tz.as_ref().map(|s| s.to_string()),
                },
                Some(enc),
            )
        }
        DataType::Date32 => (LogicalType::Date32, Some(TimestampEncoding::EpochDays)),
        DataType::Date64 => (
            LogicalType::TimestampNs { tz: None },
            Some(TimestampEncoding::EpochMillis),
        ),
        DataType::Decimal128(_, _) | DataType::Decimal256(_, _) => (LogicalType::Utf8, None),
        DataType::Dictionary(_, value_type) => map_arrow_type(value_type),
        DataType::Null => (LogicalType::Null, None),
        other => (LogicalType::Unknown(format!("{other:?}")), None),
    }
}

fn validity_from_array(arr: &dyn Array) -> Option<Vec<bool>> {
    if arr.null_count() == 0 {
        return None;
    }
    let len = arr.len();
    let mut v = Vec::with_capacity(len);
    for i in 0..len {
        v.push(!arr.is_null(i));
    }
    Some(v)
}

fn format_i128_decimal(val: i128, scale: i8) -> String {
    if scale <= 0 {
        let factor = 10_i128.saturating_pow((-scale) as u32);
        return val.saturating_mul(factor).to_string();
    }
    let neg = val < 0;
    let abs_digits = val.unsigned_abs().to_string();
    let scale_usize = scale as usize;
    let body = if abs_digits.len() <= scale_usize {
        let zeros = "0".repeat(scale_usize - abs_digits.len());
        format!("0.{zeros}{abs_digits}")
    } else {
        let split = abs_digits.len() - scale_usize;
        format!("{}.{}", &abs_digits[..split], &abs_digits[split..])
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

fn format_time_of_day_ns(nanos: i64, subsec_digits: u8) -> String {
    let total_secs = nanos.div_euclid(1_000_000_000);
    let sub_ns = nanos.rem_euclid(1_000_000_000);
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    match subsec_digits {
        0 => format!("{h:02}:{m:02}:{s:02}"),
        3 => format!("{h:02}:{m:02}:{s:02}.{:03}", sub_ns / 1_000_000),
        6 => format!("{h:02}:{m:02}:{s:02}.{:06}", sub_ns / 1_000),
        _ => format!("{h:02}:{m:02}:{s:02}.{sub_ns:09}"),
    }
}

/// Converts a single Arrow `ArrayRef` into `qpeek_core::ColumnData`.
pub fn arrow_array_to_column_data(arr: &ArrayRef) -> ColumnData {
    let len = arr.len();
    let validity = validity_from_array(arr.as_ref());

    match arr.data_type() {
        DataType::Null => ColumnData::Nulls(len),
        DataType::Boolean => {
            let a = arr.as_any().downcast_ref::<BooleanArray>().unwrap();
            let mut values = Vec::with_capacity(len);
            for i in 0..len {
                values.push(if a.is_null(i) { false } else { a.value(i) });
            }
            ColumnData::Bool { values, validity }
        }
        DataType::Int8 => {
            let a = arr.as_primitive::<Int8Type>();
            ColumnData::Int64 {
                values: a.values().iter().map(|&v| i64::from(v)).collect(),
                validity,
            }
        }
        DataType::Int16 => {
            let a = arr.as_primitive::<Int16Type>();
            ColumnData::Int64 {
                values: a.values().iter().map(|&v| i64::from(v)).collect(),
                validity,
            }
        }
        DataType::Int32 => {
            let a = arr.as_primitive::<Int32Type>();
            ColumnData::Int64 {
                values: a.values().iter().map(|&v| i64::from(v)).collect(),
                validity,
            }
        }
        DataType::Int64 => {
            let a = arr.as_primitive::<Int64Type>();
            ColumnData::Int64 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::UInt8 => {
            let a = arr.as_primitive::<UInt8Type>();
            ColumnData::UInt64 {
                values: a.values().iter().map(|&v| u64::from(v)).collect(),
                validity,
            }
        }
        DataType::UInt16 => {
            let a = arr.as_primitive::<UInt16Type>();
            ColumnData::UInt64 {
                values: a.values().iter().map(|&v| u64::from(v)).collect(),
                validity,
            }
        }
        DataType::UInt32 => {
            let a = arr.as_primitive::<UInt32Type>();
            ColumnData::UInt64 {
                values: a.values().iter().map(|&v| u64::from(v)).collect(),
                validity,
            }
        }
        DataType::UInt64 => {
            let a = arr.as_primitive::<UInt64Type>();
            ColumnData::UInt64 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::Float16 => {
            let a = arr.as_primitive::<Float16Type>();
            ColumnData::Float32 {
                values: a.values().iter().map(|v| v.to_f32()).collect(),
                validity,
            }
        }
        DataType::Float32 => {
            let a = arr.as_primitive::<Float32Type>();
            ColumnData::Float32 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::Float64 => {
            let a = arr.as_primitive::<Float64Type>();
            ColumnData::Float64 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            let a = arr.as_primitive::<TimestampSecondType>();
            ColumnData::Int64 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            let a = arr.as_primitive::<TimestampMillisecondType>();
            ColumnData::Int64 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            let a = arr.as_primitive::<TimestampMicrosecondType>();
            ColumnData::Int64 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            let a = arr.as_primitive::<TimestampNanosecondType>();
            ColumnData::Int64 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::Date32 => {
            let a = arr.as_primitive::<Date32Type>();
            ColumnData::Int64 {
                values: a.values().iter().map(|&v| i64::from(v)).collect(),
                validity,
            }
        }
        DataType::Date64 => {
            let a = arr.as_primitive::<Date64Type>();
            ColumnData::Int64 {
                values: a.values().to_vec(),
                validity,
            }
        }
        DataType::Time32(TimeUnit::Second) => {
            let a = arr.as_primitive::<Time32SecondType>();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        format_time_of_day_ns(i64::from(a.value(i)) * 1_000_000_000, 0)
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            let a = arr.as_primitive::<Time32MillisecondType>();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        format_time_of_day_ns(i64::from(a.value(i)) * 1_000_000, 3)
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            let a = arr.as_primitive::<Time64MicrosecondType>();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        format_time_of_day_ns(a.value(i) * 1_000, 6)
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            let a = arr.as_primitive::<Time64NanosecondType>();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        format_time_of_day_ns(a.value(i), 9)
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::Utf8 => {
            let a = arr.as_string::<i32>();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        a.value(i).to_string()
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::LargeUtf8 => {
            let a = arr.as_string::<i64>();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        a.value(i).to_string()
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::Utf8View => {
            let a = arr.as_string_view();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        a.value(i).to_string()
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::Binary => {
            let a = arr.as_binary::<i32>();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        Vec::new()
                    } else {
                        a.value(i).to_vec()
                    }
                })
                .collect();
            ColumnData::Bytes { values, validity }
        }
        DataType::LargeBinary => {
            let a = arr.as_binary::<i64>();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        Vec::new()
                    } else {
                        a.value(i).to_vec()
                    }
                })
                .collect();
            ColumnData::Bytes { values, validity }
        }
        DataType::BinaryView => {
            let a = arr.as_binary_view();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        Vec::new()
                    } else {
                        a.value(i).to_vec()
                    }
                })
                .collect();
            ColumnData::Bytes { values, validity }
        }
        DataType::FixedSizeBinary(_) => {
            let a = arr.as_fixed_size_binary();
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        Vec::new()
                    } else {
                        a.value(i).to_vec()
                    }
                })
                .collect();
            ColumnData::Bytes { values, validity }
        }
        DataType::Decimal128(_, scale) => {
            let a = arr.as_primitive::<Decimal128Type>();
            let scale = *scale;
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        format_i128_decimal(a.value(i), scale)
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::Decimal256(_, scale) => {
            let a = arr.as_primitive::<Decimal256Type>();
            let scale = *scale;
            let values = (0..len)
                .map(|i| {
                    if a.is_null(i) {
                        String::new()
                    } else {
                        format!("{:?}e-{}", a.value(i), scale)
                    }
                })
                .collect();
            ColumnData::Strings { values, validity }
        }
        DataType::Dictionary(key_dt, _) => convert_dictionary_array(arr, key_dt, validity),
        other => {
            let tag = format!("<{other:?}>");
            ColumnData::Strings {
                values: vec![tag; len],
                validity,
            }
        }
    }
}

fn convert_dictionary_array(
    arr: &ArrayRef,
    key_dt: &DataType,
    validity: Option<Vec<bool>>,
) -> ColumnData {
    let len = arr.len();
    let keys: Option<Vec<Option<usize>>> = match key_dt {
        DataType::Int8 => {
            let d = arr.as_dictionary::<Int8Type>();
            let vals = arrow_array_to_column_data(d.values());
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if d.is_null(i) {
                    out.push(String::new());
                } else {
                    let k = d.keys().value(i) as usize;
                    out.push(format_col_value_plain(&vals, k));
                }
            }
            return ColumnData::Strings {
                values: out,
                validity,
            };
        }
        DataType::Int16 => {
            let d = arr.as_dictionary::<Int16Type>();
            let vals = arrow_array_to_column_data(d.values());
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if d.is_null(i) {
                    out.push(String::new());
                } else {
                    let k = d.keys().value(i) as usize;
                    out.push(format_col_value_plain(&vals, k));
                }
            }
            return ColumnData::Strings {
                values: out,
                validity,
            };
        }
        DataType::Int32 => {
            let d = arr.as_dictionary::<Int32Type>();
            let vals = arrow_array_to_column_data(d.values());
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if d.is_null(i) {
                    out.push(String::new());
                } else {
                    let k = d.keys().value(i) as usize;
                    out.push(format_col_value_plain(&vals, k));
                }
            }
            return ColumnData::Strings {
                values: out,
                validity,
            };
        }
        DataType::UInt32 => {
            let d = arr.as_dictionary::<UInt32Type>();
            let vals = arrow_array_to_column_data(d.values());
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if d.is_null(i) {
                    out.push(String::new());
                } else {
                    let k = d.keys().value(i) as usize;
                    out.push(format_col_value_plain(&vals, k));
                }
            }
            return ColumnData::Strings {
                values: out,
                validity,
            };
        }
        _ => None,
    };
    let _ = keys;
    ColumnData::Strings {
        values: vec!["<dict>".to_string(); len],
        validity,
    }
}

fn format_col_value_plain(col: &ColumnData, idx: usize) -> String {
    match col.cell_at(idx) {
        qpeek_core::CellRef::Null => String::new(),
        qpeek_core::CellRef::Bool(b) => b.to_string(),
        qpeek_core::CellRef::Int64(v) => v.to_string(),
        qpeek_core::CellRef::UInt64(v) => v.to_string(),
        qpeek_core::CellRef::Float64(v) => v.to_string(),
        qpeek_core::CellRef::Float32(v) => v.to_string(),
        qpeek_core::CellRef::Str(s) => s.to_string(),
        qpeek_core::CellRef::Bytes(b) => qpeek_core::decode_bytes_utf8_or_gbk(b).into_owned(),
    }
}

/// Concatenates one or more `RecordBatch`es column-by-column into `Vec<ColumnData>`.
pub fn batches_to_columns(batches: &[RecordBatch], num_cols: usize) -> Vec<ColumnData> {
    if batches.is_empty() {
        return (0..num_cols).map(|_| ColumnData::Nulls(0)).collect();
    }
    if batches.len() == 1 {
        return batches[0]
            .columns()
            .iter()
            .map(arrow_array_to_column_data)
            .collect();
    }

    let mut result = Vec::with_capacity(num_cols);
    for col_idx in 0..num_cols {
        let mut combined = arrow_array_to_column_data(batches[0].column(col_idx));
        for batch in &batches[1..] {
            let next = arrow_array_to_column_data(batch.column(col_idx));
            append_column_data(&mut combined, next);
        }
        result.push(combined);
    }
    result
}

fn merge_validity(
    dst: &mut Option<Vec<bool>>,
    dst_prev_len: usize,
    src: Option<Vec<bool>>,
    src_len: usize,
) {
    match (dst.as_mut(), src) {
        (Some(d), Some(s)) => d.extend(s),
        (Some(d), None) => d.extend(std::iter::repeat(true).take(src_len)),
        (None, Some(s)) => {
            let mut v = vec![true; dst_prev_len];
            v.extend(s);
            *dst = Some(v);
        }
        (None, None) => {}
    }
}

fn append_column_data(dst: &mut ColumnData, src: ColumnData) {
    let dst_len = dst.len();
    let src_len = src.len();
    match (dst, src) {
        (ColumnData::Nulls(a), ColumnData::Nulls(b)) => *a += b,
        (
            ColumnData::Bool {
                values: dv,
                validity: dval,
            },
            ColumnData::Bool {
                values: sv,
                validity: sval,
            },
        ) => {
            dv.extend(sv);
            merge_validity(dval, dst_len, sval, src_len);
        }
        (
            ColumnData::Int64 {
                values: dv,
                validity: dval,
            },
            ColumnData::Int64 {
                values: sv,
                validity: sval,
            },
        ) => {
            dv.extend(sv);
            merge_validity(dval, dst_len, sval, src_len);
        }
        (
            ColumnData::UInt64 {
                values: dv,
                validity: dval,
            },
            ColumnData::UInt64 {
                values: sv,
                validity: sval,
            },
        ) => {
            dv.extend(sv);
            merge_validity(dval, dst_len, sval, src_len);
        }
        (
            ColumnData::Float64 {
                values: dv,
                validity: dval,
            },
            ColumnData::Float64 {
                values: sv,
                validity: sval,
            },
        ) => {
            dv.extend(sv);
            merge_validity(dval, dst_len, sval, src_len);
        }
        (
            ColumnData::Float32 {
                values: dv,
                validity: dval,
            },
            ColumnData::Float32 {
                values: sv,
                validity: sval,
            },
        ) => {
            dv.extend(sv);
            merge_validity(dval, dst_len, sval, src_len);
        }
        (
            ColumnData::Strings {
                values: dv,
                validity: dval,
            },
            ColumnData::Strings {
                values: sv,
                validity: sval,
            },
        ) => {
            dv.extend(sv);
            merge_validity(dval, dst_len, sval, src_len);
        }
        (
            ColumnData::Bytes {
                values: dv,
                validity: dval,
            },
            ColumnData::Bytes {
                values: sv,
                validity: sval,
            },
        ) => {
            dv.extend(sv);
            merge_validity(dval, dst_len, sval, src_len);
        }
        _ => {}
    }
}
