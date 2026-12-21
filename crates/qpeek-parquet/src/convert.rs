use arrow_array::cast::AsArray;
use arrow_array::types::{
    ArrowDictionaryKeyType, Date32Type, Date64Type, Decimal128Type, Decimal256Type, Float16Type,
    Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt16Type, UInt32Type,
    UInt64Type, UInt8Type,
};
use arrow_array::{Array, ArrayRef, BooleanArray, DictionaryArray, RecordBatch};
use arrow_schema::{DataType, TimeUnit};
use qpeek_core::{
    CellRef, ColumnData, CompactStringBuilder, LogicalType, TimestampEncoding,
};

/// Maps an Arrow `DataType` into `qpeek_core::LogicalType` and optional explicit `TimestampEncoding`.
///
/// Timezone-naive `Timestamp(unit, None)` and `Date64` use `Civil*` encodings (preserving literal
/// wall-clock calendar timestamps without adding an extra `+8h` shift), while timezone-aware
/// `Timestamp(unit, Some(tz))` uses `Epoch*` encodings controlled by the UI `UTC+8 / UTC` toggle.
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
        DataType::Time32(_) | DataType::Time64(_) => (LogicalType::Utf8, None),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            (LogicalType::VarBytes, None)
        }
        DataType::FixedSizeBinary(n) => (LogicalType::FixedBytes((*n).max(0) as usize), None),
        DataType::Timestamp(unit, tz) => {
            let has_tz = tz.as_ref().is_some_and(|s| !s.trim().is_empty());
            let enc = match (unit, has_tz) {
                (TimeUnit::Second, true) => TimestampEncoding::EpochSec,
                (TimeUnit::Millisecond, true) => TimestampEncoding::EpochMillis,
                (TimeUnit::Microsecond, true) => TimestampEncoding::EpochMicros,
                (TimeUnit::Nanosecond, true) => TimestampEncoding::EpochNanos,
                (TimeUnit::Second, false) => TimestampEncoding::CivilSec,
                (TimeUnit::Millisecond, false) => TimestampEncoding::CivilMillis,
                (TimeUnit::Microsecond, false) => TimestampEncoding::CivilMicros,
                (TimeUnit::Nanosecond, false) => TimestampEncoding::CivilNanos,
            };
            (
                LogicalType::TimestampNs {
                    tz: has_tz.then(|| tz.as_ref().unwrap().to_string()),
                },
                Some(enc),
            )
        }
        DataType::Date32 => (LogicalType::Date32, Some(TimestampEncoding::EpochDays)),
        DataType::Date64 => (
            LogicalType::TimestampNs { tz: None },
            Some(TimestampEncoding::CivilMillis),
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

pub(crate) fn format_scaled_integer_digits(raw_str: &str, scale: i8) -> String {
    let (neg, abs_digits) = match raw_str.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, raw_str),
    };
    if abs_digits == "0" {
        return "0".to_string();
    }
    if scale <= 0 {
        let trailing_zeros = i32::from(scale).unsigned_abs() as usize;
        let mut out = String::with_capacity(abs_digits.len() + trailing_zeros + usize::from(neg));
        if neg {
            out.push('-');
        }
        out.push_str(abs_digits);
        for _ in 0..trailing_zeros {
            out.push('0');
        }
        return out;
    }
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

pub(crate) fn format_i128_decimal(val: i128, scale: i8) -> String {
    format_scaled_integer_digits(&val.to_string(), scale)
}

fn format_time_of_day_ns(nanos: i64, subsec_digits: u8) -> String {
    let total_secs = nanos.div_euclid(1_000_000_000);
    let sub_ns = nanos.rem_euclid(1_000_000_000);
    let h = total_secs.div_euclid(3600);
    let rem = total_secs.rem_euclid(3600);
    let m = rem / 60;
    let s = rem % 60;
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
            let mut b = CompactStringBuilder::with_capacity(len, len * 8);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(&format_time_of_day_ns(
                        i64::from(a.value(i)) * 1_000_000_000,
                        0,
                    ));
                }
            }
            b.finish()
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            let a = arr.as_primitive::<Time32MillisecondType>();
            let mut b = CompactStringBuilder::with_capacity(len, len * 12);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(&format_time_of_day_ns(
                        i64::from(a.value(i)) * 1_000_000,
                        3,
                    ));
                }
            }
            b.finish()
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            let a = arr.as_primitive::<Time64MicrosecondType>();
            let mut b = CompactStringBuilder::with_capacity(len, len * 15);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(&format_time_of_day_ns(a.value(i).saturating_mul(1_000), 6));
                }
            }
            b.finish()
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            let a = arr.as_primitive::<Time64NanosecondType>();
            let mut b = CompactStringBuilder::with_capacity(len, len * 18);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(&format_time_of_day_ns(a.value(i), 9));
                }
            }
            b.finish()
        }
        DataType::Utf8 => {
            let a = arr.as_string::<i32>();
            let mut b = CompactStringBuilder::with_capacity(len, len * 12);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(a.value(i));
                }
            }
            b.finish()
        }
        DataType::LargeUtf8 => {
            let a = arr.as_string::<i64>();
            let mut b = CompactStringBuilder::with_capacity(len, len * 12);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(a.value(i));
                }
            }
            b.finish()
        }
        DataType::Utf8View => {
            let a = arr.as_string_view();
            let mut b = CompactStringBuilder::with_capacity(len, len * 12);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(a.value(i));
                }
            }
            b.finish()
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
            let mut b = CompactStringBuilder::with_capacity(len, len * 14);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(&format_i128_decimal(a.value(i), scale));
                }
            }
            b.finish()
        }
        DataType::Decimal256(_, scale) => {
            let a = arr.as_primitive::<Decimal256Type>();
            let scale = *scale;
            let mut b = CompactStringBuilder::with_capacity(len, len * 18);
            for i in 0..len {
                if a.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(&format_scaled_integer_digits(
                        &a.value(i).to_string(),
                        scale,
                    ));
                }
            }
            b.finish()
        }
        DataType::Dictionary(key_dt, _) => convert_dictionary_array(arr, key_dt),
        other => {
            let tag = format!("<{other:?}>");
            let mut b = CompactStringBuilder::with_capacity(len, len * tag.len());
            for i in 0..len {
                if arr.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str(&tag);
                }
            }
            b.finish()
        }
    }
}

/// Extracts `Option<usize>` dictionary indices across all 8 Arrow integer dictionary key types,
/// validating both key nullability and target dictionary entry nullability without eagerly
/// materializing unused dictionary entries.
fn extract_dict_indices<K: ArrowDictionaryKeyType>(
    d: &DictionaryArray<K>,
    dict_len: usize,
    dict_values: &dyn Array,
) -> Vec<Option<usize>>
where
    K::Native: TryInto<usize> + Copy,
{
    let len = d.len();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if d.is_null(i) {
            out.push(None);
            continue;
        }
        match d.keys().value(i).try_into() {
            Ok(idx) if idx < dict_len && !dict_values.is_null(idx) => out.push(Some(idx)),
            _ => out.push(None),
        }
    }
    out
}

fn convert_dictionary_array(arr: &ArrayRef, key_dt: &DataType) -> ColumnData {
    let len = arr.len();
    let (indices, values_ref): (Vec<Option<usize>>, &ArrayRef) = match key_dt {
        DataType::Int8 => {
            let d = arr.as_dictionary::<Int8Type>();
            (
                extract_dict_indices(d, d.values().len(), d.values().as_ref()),
                d.values(),
            )
        }
        DataType::Int16 => {
            let d = arr.as_dictionary::<Int16Type>();
            (
                extract_dict_indices(d, d.values().len(), d.values().as_ref()),
                d.values(),
            )
        }
        DataType::Int32 => {
            let d = arr.as_dictionary::<Int32Type>();
            (
                extract_dict_indices(d, d.values().len(), d.values().as_ref()),
                d.values(),
            )
        }
        DataType::Int64 => {
            let d = arr.as_dictionary::<Int64Type>();
            (
                extract_dict_indices(d, d.values().len(), d.values().as_ref()),
                d.values(),
            )
        }
        DataType::UInt8 => {
            let d = arr.as_dictionary::<UInt8Type>();
            (
                extract_dict_indices(d, d.values().len(), d.values().as_ref()),
                d.values(),
            )
        }
        DataType::UInt16 => {
            let d = arr.as_dictionary::<UInt16Type>();
            (
                extract_dict_indices(d, d.values().len(), d.values().as_ref()),
                d.values(),
            )
        }
        DataType::UInt32 => {
            let d = arr.as_dictionary::<UInt32Type>();
            (
                extract_dict_indices(d, d.values().len(), d.values().as_ref()),
                d.values(),
            )
        }
        DataType::UInt64 => {
            let d = arr.as_dictionary::<UInt64Type>();
            (
                extract_dict_indices(d, d.values().len(), d.values().as_ref()),
                d.values(),
            )
        }
        _ => {
            let mut b = CompactStringBuilder::with_capacity(len, len * 6);
            for i in 0..len {
                if arr.is_null(i) {
                    b.push_null();
                } else {
                    b.push_str("<dict>");
                }
            }
            return b.finish();
        }
    };

    // Fast direct lookup on common string dictionaries WITHOUT converting the entire 50k+ dictionary!
    match values_ref.data_type() {
        DataType::Utf8 => {
            let dict = values_ref.as_string::<i32>();
            let mut b = CompactStringBuilder::with_capacity(len, len * 12);
            for opt_k in indices {
                match opt_k {
                    Some(k) => b.push_str(dict.value(k)),
                    None => b.push_null(),
                }
            }
            return b.finish();
        }
        DataType::LargeUtf8 => {
            let dict = values_ref.as_string::<i64>();
            let mut b = CompactStringBuilder::with_capacity(len, len * 12);
            for opt_k in indices {
                match opt_k {
                    Some(k) => b.push_str(dict.value(k)),
                    None => b.push_null(),
                }
            }
            return b.finish();
        }
        DataType::Utf8View => {
            let dict = values_ref.as_string_view();
            let mut b = CompactStringBuilder::with_capacity(len, len * 12);
            for opt_k in indices {
                match opt_k {
                    Some(k) => b.push_str(dict.value(k)),
                    None => b.push_null(),
                }
            }
            return b.finish();
        }
        _ => {}
    }

    // Preserve exact typed `ColumnData` for numeric / date / timestamp dictionaries so dates format
    // properly and numeric/timestamp dictionaries plot in `[Chart]` and color in heatmaps!
    let mut any_null = false;
    let mut validity = Vec::with_capacity(len);
    for opt_k in &indices {
        let valid = opt_k.is_some();
        if !valid {
            any_null = true;
        }
        validity.push(valid);
    }
    let val_mask = any_null.then_some(validity);

    // Gather only the referenced dictionary slots via single-element slices if dictionary is huge,
    // or direct array indexing for primitive types:
    match values_ref.data_type() {
        DataType::Float64 => {
            let dict = values_ref.as_primitive::<Float64Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(f64::NAN, |idx| dict.value(idx)))
                .collect();
            ColumnData::Float64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Float16 => {
            let dict = values_ref.as_primitive::<Float16Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(f32::NAN, |idx| dict.value(idx).to_f32()))
                .collect();
            ColumnData::Float32 {
                values,
                validity: val_mask,
            }
        }
        DataType::Float32 => {
            let dict = values_ref.as_primitive::<Float32Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(f32::NAN, |idx| dict.value(idx)))
                .collect();
            ColumnData::Float32 {
                values,
                validity: val_mask,
            }
        }
        DataType::Boolean => {
            let dict = values_ref.as_any().downcast_ref::<BooleanArray>().unwrap();
            let values = indices
                .into_iter()
                .map(|k| k.is_some_and(|idx| dict.value(idx)))
                .collect();
            ColumnData::Bool {
                values,
                validity: val_mask,
            }
        }
        DataType::Int8 => {
            let dict = values_ref.as_primitive::<Int8Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| i64::from(dict.value(idx))))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Int16 => {
            let dict = values_ref.as_primitive::<Int16Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| i64::from(dict.value(idx))))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Int64 => {
            let dict = values_ref.as_primitive::<Int64Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| dict.value(idx)))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Int32 => {
            let dict = values_ref.as_primitive::<Int32Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| i64::from(dict.value(idx))))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::UInt8 => {
            let dict = values_ref.as_primitive::<UInt8Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| u64::from(dict.value(idx))))
                .collect();
            ColumnData::UInt64 {
                values,
                validity: val_mask,
            }
        }
        DataType::UInt16 => {
            let dict = values_ref.as_primitive::<UInt16Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| u64::from(dict.value(idx))))
                .collect();
            ColumnData::UInt64 {
                values,
                validity: val_mask,
            }
        }
        DataType::UInt32 => {
            let dict = values_ref.as_primitive::<UInt32Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| u64::from(dict.value(idx))))
                .collect();
            ColumnData::UInt64 {
                values,
                validity: val_mask,
            }
        }
        DataType::UInt64 => {
            let dict = values_ref.as_primitive::<UInt64Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| dict.value(idx)))
                .collect();
            ColumnData::UInt64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Binary => {
            let dict = values_ref.as_binary::<i32>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or_else(Vec::new, |idx| dict.value(idx).to_vec()))
                .collect();
            ColumnData::Bytes {
                values,
                validity: val_mask,
            }
        }
        DataType::LargeBinary => {
            let dict = values_ref.as_binary::<i64>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or_else(Vec::new, |idx| dict.value(idx).to_vec()))
                .collect();
            ColumnData::Bytes {
                values,
                validity: val_mask,
            }
        }
        DataType::BinaryView => {
            let dict = values_ref.as_binary_view();
            let values = indices
                .into_iter()
                .map(|k| k.map_or_else(Vec::new, |idx| dict.value(idx).to_vec()))
                .collect();
            ColumnData::Bytes {
                values,
                validity: val_mask,
            }
        }
        DataType::FixedSizeBinary(_) => {
            let dict = values_ref.as_fixed_size_binary();
            let values = indices
                .into_iter()
                .map(|k| k.map_or_else(Vec::new, |idx| dict.value(idx).to_vec()))
                .collect();
            ColumnData::Bytes {
                values,
                validity: val_mask,
            }
        }
        DataType::Date32 => {
            let dict = values_ref.as_primitive::<Date32Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| i64::from(dict.value(idx))))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Date64 => {
            let dict = values_ref.as_primitive::<Date64Type>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| dict.value(idx)))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            let dict = values_ref.as_primitive::<TimestampSecondType>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| dict.value(idx)))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            let dict = values_ref.as_primitive::<TimestampMillisecondType>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| dict.value(idx)))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            let dict = values_ref.as_primitive::<TimestampMicrosecondType>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| dict.value(idx)))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            let dict = values_ref.as_primitive::<TimestampNanosecondType>();
            let values = indices
                .into_iter()
                .map(|k| k.map_or(0, |idx| dict.value(idx)))
                .collect();
            ColumnData::Int64 {
                values,
                validity: val_mask,
            }
        }
        _ => {
            let converted_dict = arrow_array_to_column_data(values_ref);
            let mut b = CompactStringBuilder::with_capacity(len, len * 10);
            for opt_k in indices {
                match opt_k {
                    Some(k) => match converted_dict.cell_at(k) {
                        CellRef::Null => b.push_null(),
                        CellRef::Bool(v) => b.push_str(if v { "true" } else { "false" }),
                        CellRef::Int64(v) => b.push_str(&v.to_string()),
                        CellRef::UInt64(v) => b.push_str(&v.to_string()),
                        CellRef::Float64(v) => b.push_str(&v.to_string()),
                        CellRef::Float32(v) => b.push_str(&v.to_string()),
                        CellRef::Str(s) => b.push_str(s),
                        CellRef::Bytes(bytes) => {
                            b.push_str(&qpeek_core::decode_bytes_utf8_or_gbk(bytes));
                        }
                    },
                    None => b.push_null(),
                }
            }
            b.finish()
        }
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

    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut result = Vec::with_capacity(num_cols);
    for col_idx in 0..num_cols {
        let first = arrow_array_to_column_data(batches[0].column(col_idx));
        if matches!(first, ColumnData::CompactStrings { .. } | ColumnData::Strings { .. }) {
            let mut builder = CompactStringBuilder::with_capacity(total_rows, total_rows * 12);
            for batch in batches {
                let col = arrow_array_to_column_data(batch.column(col_idx));
                for r in 0..col.len() {
                    match col.cell_at(r) {
                        CellRef::Str(s) => builder.push_str(s),
                        CellRef::Null => builder.push_null(),
                        _ => builder.push_str(""),
                    }
                }
            }
            result.push(builder.finish());
        } else {
            let mut combined = first;
            for batch in &batches[1..] {
                let next = arrow_array_to_column_data(batch.column(col_idx));
                append_column_data(&mut combined, next);
            }
            result.push(combined);
        }
    }
    result
}

/// Reorders `sorted_cols` (aligned with `unique_sorted_cols`) into caller's `col_indices` order,
/// moving vectors in `O(1)` via `Option::take()` instead of deep-cloning every `Vec<T>`!
pub fn reorder_projected_columns(
    sorted_cols: Vec<ColumnData>,
    unique_sorted_cols: &[usize],
    col_indices: &[usize],
) -> Vec<ColumnData> {
    let mut slots: Vec<Option<ColumnData>> = sorted_cols.into_iter().map(Some).collect();
    // Count how many times each sorted slot is referenced (almost always 1)
    let mut ref_counts = vec![0usize; unique_sorted_cols.len()];
    let mut positions = Vec::with_capacity(col_indices.len());
    for &col_id in col_indices {
        let pos = unique_sorted_cols
            .binary_search(&col_id)
            .expect("projected col_id must exist in unique_sorted_cols");
        ref_counts[pos] += 1;
        positions.push(pos);
    }

    let mut ordered = Vec::with_capacity(col_indices.len());
    for pos in positions {
        if ref_counts[pos] > 1 {
            ref_counts[pos] -= 1;
            ordered.push(slots[pos].as_ref().unwrap().clone());
        } else {
            ordered.push(slots[pos].take().unwrap());
        }
    }
    ordered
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
