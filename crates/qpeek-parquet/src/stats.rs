use std::collections::{BTreeSet, HashMap};

use arrow_schema::{DataType, Schema};
use parquet::file::metadata::ParquetMetaData;
use parquet::file::statistics::Statistics;
use qpeek_core::{
    decode_bytes_utf8_or_gbk, format_f32_value, format_f64_value, format_timestamp_i64,
    truncate_utf8_preview, ColumnStats, DisplayTimezone, TimestampEncoding,
};

use crate::convert::format_i128_decimal;

#[derive(Debug, Clone)]
enum StatScalar {
    Bool(bool),
    I64(i64),
    U64(u64),
    Decimal128 { val: i128, scale: i8 },
    F32(f32),
    F64(f64),
    Utf8Bytes(Vec<u8>),
    RawBinary(Vec<u8>),
}

impl StatScalar {
    fn min_with(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => Self::Bool(a.min(b)),
            (Self::I64(a), Self::I64(b)) => Self::I64(a.min(b)),
            (Self::U64(a), Self::U64(b)) => Self::U64(a.min(b)),
            (
                Self::Decimal128 { val: a, scale },
                Self::Decimal128 { val: b, .. },
            ) => Self::Decimal128 {
                val: a.min(b),
                scale,
            },
            (Self::F32(a), Self::F32(b)) => {
                if a.is_nan() {
                    Self::F32(b)
                } else if b.is_nan() {
                    Self::F32(a)
                } else {
                    Self::F32(a.min(b))
                }
            }
            (Self::F64(a), Self::F64(b)) => {
                if a.is_nan() {
                    Self::F64(b)
                } else if b.is_nan() {
                    Self::F64(a)
                } else {
                    Self::F64(a.min(b))
                }
            }
            (Self::Utf8Bytes(a), Self::Utf8Bytes(b)) => {
                if a <= b {
                    Self::Utf8Bytes(a)
                } else {
                    Self::Utf8Bytes(b)
                }
            }
            (Self::RawBinary(a), Self::RawBinary(b)) => {
                if a <= b {
                    Self::RawBinary(a)
                } else {
                    Self::RawBinary(b)
                }
            }
            (a, _) => a,
        }
    }

    fn max_with(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => Self::Bool(a.max(b)),
            (Self::I64(a), Self::I64(b)) => Self::I64(a.max(b)),
            (Self::U64(a), Self::U64(b)) => Self::U64(a.max(b)),
            (
                Self::Decimal128 { val: a, scale },
                Self::Decimal128 { val: b, .. },
            ) => Self::Decimal128 {
                val: a.max(b),
                scale,
            },
            (Self::F32(a), Self::F32(b)) => {
                if a.is_nan() {
                    Self::F32(b)
                } else if b.is_nan() {
                    Self::F32(a)
                } else {
                    Self::F32(a.max(b))
                }
            }
            (Self::F64(a), Self::F64(b)) => {
                if a.is_nan() {
                    Self::F64(b)
                } else if b.is_nan() {
                    Self::F64(a)
                } else {
                    Self::F64(a.max(b))
                }
            }
            (Self::Utf8Bytes(a), Self::Utf8Bytes(b)) => {
                if a >= b {
                    Self::Utf8Bytes(a)
                } else {
                    Self::Utf8Bytes(b)
                }
            }
            (Self::RawBinary(a), Self::RawBinary(b)) => {
                if a >= b {
                    Self::RawBinary(a)
                } else {
                    Self::RawBinary(b)
                }
            }
            (a, _) => a,
        }
    }

    fn format_display(&self, ts_encoding: Option<TimestampEncoding>) -> String {
        match self {
            Self::Bool(v) => v.to_string(),
            Self::I64(v) => {
                if let Some(enc) = ts_encoding {
                    format_timestamp_i64(*v, enc, DisplayTimezone::UtcPlus8)
                } else {
                    v.to_string()
                }
            }
            Self::U64(v) => {
                if let (Some(enc), Ok(vi64)) = (ts_encoding, i64::try_from(*v)) {
                    format_timestamp_i64(vi64, enc, DisplayTimezone::UtcPlus8)
                } else {
                    v.to_string()
                }
            }
            Self::Decimal128 { val, scale } => format_i128_decimal(*val, *scale),
            Self::F32(v) => format_f32_value(*v, false).0,
            Self::F64(v) => format_f64_value(*v, false).0,
            Self::Utf8Bytes(b) => {
                let s = decode_bytes_utf8_or_gbk(b);
                truncate_utf8_preview(s.as_ref(), 45, false)
            }
            Self::RawBinary(b) => {
                let preview = b.len().min(16);
                let mut hex = String::with_capacity(preview * 2 + 8);
                hex.push_str("0x");
                for byte in &b[..preview] {
                    use std::fmt::Write;
                    let _ = write!(&mut hex, "{byte:02x}");
                }
                if b.len() > preview {
                    hex.push_str("...");
                }
                hex
            }
        }
    }
}

fn decode_be_twos_complement_i128(bytes: &[u8]) -> Option<i128> {
    if bytes.is_empty() || bytes.len() > 16 {
        return None;
    }
    let negative = (bytes[0] & 0x80) != 0;
    let mut buf = if negative { [0xFFu8; 16] } else { [0x00u8; 16] };
    let start = 16 - bytes.len();
    buf[start..].copy_from_slice(bytes);
    Some(i128::from_be_bytes(buf))
}

fn decode_f16_le(bytes: &[u8]) -> Option<f32> {
    if bytes.len() != 2 {
        return None;
    }
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    Some(f32::from_bits(f32_bits))
}

#[derive(Default)]
struct ColumnStatAcc {
    min: Option<StatScalar>,
    max: Option<StatScalar>,
    null_count: u64,
    all_have_null_count: bool,
    all_have_min_max: bool,
    missing_any_rg: bool,
    seen_any_rg: bool,
}

impl ColumnStatAcc {
    fn mark_missing_rg(&mut self) {
        self.missing_any_rg = true;
        self.all_have_null_count = false;
        self.all_have_min_max = false;
    }

    fn ingest(&mut self, stats: &Statistics, arrow_dt: Option<&DataType>, rg_rows: u64) {
        if !self.seen_any_rg {
            self.seen_any_rg = true;
            self.all_have_null_count = !self.missing_any_rg;
            self.all_have_min_max = !self.missing_any_rg;
        }
        match stats.null_count_opt() {
            Some(n) => self.null_count = self.null_count.saturating_add(n),
            None => self.all_have_null_count = false,
        }

        let inner_dt = match arrow_dt {
            Some(DataType::Dictionary(_, value_dt)) => Some(value_dt.as_ref()),
            other => other,
        };
        let is_unsigned = matches!(
            inner_dt,
            Some(DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64)
        );
        let decimal_scale = match inner_dt {
            Some(DataType::Decimal128(_, s)) => Some(*s),
            _ => None,
        };
        let is_utf8 = match inner_dt {
            Some(DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View) | None => true,
            _ => false,
        };
        let deprecated = stats.is_min_max_deprecated();

        let pair: Option<(StatScalar, StatScalar)> = match stats {
            Statistics::Boolean(s) => s
                .min_opt()
                .zip(s.max_opt())
                .map(|(&lo, &hi)| (StatScalar::Bool(lo), StatScalar::Bool(hi))),
            Statistics::Int32(s) => s.min_opt().zip(s.max_opt()).and_then(|(&lo, &hi)| {
                if let Some(scale) = decimal_scale {
                    if deprecated {
                        return None;
                    }
                    Some((
                        StatScalar::Decimal128 {
                            val: i128::from(lo),
                            scale,
                        },
                        StatScalar::Decimal128 {
                            val: i128::from(hi),
                            scale,
                        },
                    ))
                } else if is_unsigned {
                    if deprecated {
                        return None;
                    }
                    Some((
                        StatScalar::U64(u64::from(lo as u32)),
                        StatScalar::U64(u64::from(hi as u32)),
                    ))
                } else {
                    Some((StatScalar::I64(i64::from(lo)), StatScalar::I64(i64::from(hi))))
                }
            }),
            Statistics::Int64(s) => s.min_opt().zip(s.max_opt()).and_then(|(&lo, &hi)| {
                if let Some(scale) = decimal_scale {
                    if deprecated {
                        return None;
                    }
                    Some((
                        StatScalar::Decimal128 {
                            val: i128::from(lo),
                            scale,
                        },
                        StatScalar::Decimal128 {
                            val: i128::from(hi),
                            scale,
                        },
                    ))
                } else if is_unsigned {
                    if deprecated {
                        return None;
                    }
                    Some((StatScalar::U64(lo as u64), StatScalar::U64(hi as u64)))
                } else {
                    Some((StatScalar::I64(lo), StatScalar::I64(hi)))
                }
            }),
            Statistics::Float(s) => s
                .min_opt()
                .zip(s.max_opt())
                .map(|(&lo, &hi)| (StatScalar::F32(lo), StatScalar::F32(hi))),
            Statistics::Double(s) => s
                .min_opt()
                .zip(s.max_opt())
                .map(|(&lo, &hi)| (StatScalar::F64(lo), StatScalar::F64(hi))),
            Statistics::ByteArray(s) => s.min_bytes_opt().zip(s.max_bytes_opt()).and_then(|(lo, hi)| {
                if let Some(scale) = decimal_scale {
                    if deprecated {
                        return None;
                    }
                    let a = decode_be_twos_complement_i128(lo)?;
                    let b = decode_be_twos_complement_i128(hi)?;
                    Some((
                        StatScalar::Decimal128 { val: a, scale },
                        StatScalar::Decimal128 { val: b, scale },
                    ))
                } else if is_utf8 {
                    Some((
                        StatScalar::Utf8Bytes(lo.to_vec()),
                        StatScalar::Utf8Bytes(hi.to_vec()),
                    ))
                } else {
                    Some((
                        StatScalar::RawBinary(lo.to_vec()),
                        StatScalar::RawBinary(hi.to_vec()),
                    ))
                }
            }),
            Statistics::FixedLenByteArray(s) => {
                s.min_bytes_opt().zip(s.max_bytes_opt()).and_then(|(lo, hi)| {
                    if let Some(scale) = decimal_scale {
                        if deprecated {
                            return None;
                        }
                        let a = decode_be_twos_complement_i128(lo)?;
                        let b = decode_be_twos_complement_i128(hi)?;
                        Some((
                            StatScalar::Decimal128 { val: a, scale },
                            StatScalar::Decimal128 { val: b, scale },
                        ))
                    } else if matches!(inner_dt, Some(DataType::Float16)) {
                        let a = decode_f16_le(lo)?;
                        let b = decode_f16_le(hi)?;
                        Some((StatScalar::F32(a), StatScalar::F32(b)))
                    } else if is_utf8 && inner_dt.is_none() {
                        Some((
                            StatScalar::Utf8Bytes(lo.to_vec()),
                            StatScalar::Utf8Bytes(hi.to_vec()),
                        ))
                    } else {
                        Some((
                            StatScalar::RawBinary(lo.to_vec()),
                            StatScalar::RawBinary(hi.to_vec()),
                        ))
                    }
                })
            }
            Statistics::Int96(_) => None,
        };

        if let Some((lo, hi)) = pair {
            self.min = Some(match self.min.take() {
                Some(prev) => prev.min_with(lo),
                None => lo,
            });
            self.max = Some(match self.max.take() {
                Some(prev) => prev.max_with(hi),
                None => hi,
            });
        } else if rg_rows > 0 && stats.null_count_opt() != Some(rg_rows) {
            self.all_have_min_max = false;
        }
    }

    fn finish(self, ts_encoding: Option<TimestampEncoding>) -> Option<ColumnStats> {
        if !self.seen_any_rg {
            return None;
        }
        let valid_min_max = self.all_have_min_max && !self.missing_any_rg;
        Some(ColumnStats {
            min_display: valid_min_max
                .then(|| self.min.map(|v| v.format_display(ts_encoding)))
                .flatten(),
            max_display: valid_min_max
                .then(|| self.max.map(|v| v.format_display(ts_encoding)))
                .flatten(),
            null_count: (self.all_have_null_count && !self.missing_any_rg)
                .then_some(self.null_count),
        })
    }
}

/// Extracts aggregated Footer column statistics keyed by top-level Parquet column name,
/// plus a concise storage/compression summary string (0 data pages read).
pub fn extract_footer_stats_and_summary(
    metadata: &ParquetMetaData,
    arrow_schema: &Schema,
    ts_hints_by_name: &HashMap<String, TimestampEncoding>,
) -> (HashMap<String, ColumnStats>, String) {
    let mut accumulators: HashMap<String, ColumnStatAcc> = HashMap::new();
    let mut codecs: BTreeSet<String> = BTreeSet::new();
    let mut total_compressed: i64 = 0;
    let mut total_uncompressed: i64 = 0;

    let dt_by_name: HashMap<&str, &DataType> = arrow_schema
        .fields()
        .iter()
        .map(|f| (f.name().as_str(), f.data_type()))
        .collect();

    let num_rgs = metadata.num_row_groups();
    for rg_idx in 0..num_rgs {
        let rg = metadata.row_group(rg_idx);
        for col_idx in 0..rg.num_columns() {
            let chunk = rg.column(col_idx);
            let path = chunk.column_descr().path().parts();
            if path.len() == 1 {
                let name = path[0].clone();
                let arrow_dt = dt_by_name.get(name.as_str()).copied();
                let acc = accumulators.entry(name).or_default();
                if let Some(stats) = chunk.statistics() {
                    acc.ingest(stats, arrow_dt, rg.num_rows().max(0) as u64);
                } else if rg.num_rows() > 0 {
                    acc.mark_missing_rg();
                }
            }
            codecs.insert(format!("{:?}", chunk.compression()));
            total_compressed = total_compressed.saturating_add(chunk.compressed_size());
            total_uncompressed = total_uncompressed.saturating_add(chunk.uncompressed_size());
        }
    }

    let stats_map = accumulators
        .into_iter()
        .filter_map(|(name, acc)| {
            let ts_hint = ts_hints_by_name.get(&name).copied();
            acc.finish(ts_hint).map(|st| (name, st))
        })
        .collect();

    let codecs_str = if codecs.is_empty() {
        "NONE".to_string()
    } else {
        codecs.into_iter().collect::<Vec<_>>().join(" + ")
    };

    let ratio = if total_compressed > 0 && total_uncompressed > 0 {
        format!(
            " · {:.2}× ({} -> {})",
            total_uncompressed as f64 / total_compressed as f64,
            human_bytes(total_uncompressed as u64),
            human_bytes(total_compressed as u64)
        )
    } else {
        String::new()
    };

    let summary = format!(
        "Parquet v{} · {} RowGroup(s) · Codec: {}{}",
        metadata.file_metadata().version(),
        num_rgs,
        codecs_str,
        ratio
    );

    (stats_map, summary)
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
