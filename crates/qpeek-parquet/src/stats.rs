use std::collections::{BTreeSet, HashMap};

use parquet::file::metadata::ParquetMetaData;
use parquet::file::statistics::Statistics;
use qpeek_core::{
    decode_bytes_utf8_or_gbk, format_f32_value, format_f64_value, format_timestamp_i64,
    ColumnStats, DisplayTimezone, TimestampEncoding,
};

#[derive(Debug, Clone)]
enum StatScalar {
    Bool(bool),
    I64(i64),
    F32(f32),
    F64(f64),
    Bytes(Vec<u8>),
}

impl StatScalar {
    fn min_with(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => Self::Bool(a.min(b)),
            (Self::I64(a), Self::I64(b)) => Self::I64(a.min(b)),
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
            (Self::Bytes(a), Self::Bytes(b)) => {
                if a <= b {
                    Self::Bytes(a)
                } else {
                    Self::Bytes(b)
                }
            }
            (a, _) => a,
        }
    }

    fn max_with(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => Self::Bool(a.max(b)),
            (Self::I64(a), Self::I64(b)) => Self::I64(a.max(b)),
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
            (Self::Bytes(a), Self::Bytes(b)) => {
                if a >= b {
                    Self::Bytes(a)
                } else {
                    Self::Bytes(b)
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
            Self::F32(v) => format_f32_value(*v, false).0,
            Self::F64(v) => format_f64_value(*v, false).0,
            Self::Bytes(b) => {
                let s = decode_bytes_utf8_or_gbk(b);
                if s.len() > 48 {
                    let truncated: String = s.chars().take(45).collect();
                    format!("{truncated}...")
                } else {
                    s.into_owned()
                }
            }
        }
    }
}

#[derive(Default)]
struct ColumnStatAcc {
    min: Option<StatScalar>,
    max: Option<StatScalar>,
    null_count: u64,
    all_have_null_count: bool,
    seen_any_rg: bool,
}

impl ColumnStatAcc {
    fn ingest(&mut self, stats: &Statistics) {
        if !self.seen_any_rg {
            self.seen_any_rg = true;
            self.all_have_null_count = true;
        }
        match stats.null_count_opt() {
            Some(n) => self.null_count = self.null_count.saturating_add(n),
            None => self.all_have_null_count = false,
        }

        let pair: Option<(StatScalar, StatScalar)> = match stats {
            Statistics::Boolean(s) => s
                .min_opt()
                .zip(s.max_opt())
                .map(|(&lo, &hi)| (StatScalar::Bool(lo), StatScalar::Bool(hi))),
            Statistics::Int32(s) => s
                .min_opt()
                .zip(s.max_opt())
                .map(|(&lo, &hi)| (StatScalar::I64(i64::from(lo)), StatScalar::I64(i64::from(hi)))),
            Statistics::Int64(s) => s
                .min_opt()
                .zip(s.max_opt())
                .map(|(&lo, &hi)| (StatScalar::I64(lo), StatScalar::I64(hi))),
            Statistics::Float(s) => s
                .min_opt()
                .zip(s.max_opt())
                .map(|(&lo, &hi)| (StatScalar::F32(lo), StatScalar::F32(hi))),
            Statistics::Double(s) => s
                .min_opt()
                .zip(s.max_opt())
                .map(|(&lo, &hi)| (StatScalar::F64(lo), StatScalar::F64(hi))),
            Statistics::ByteArray(s) => s.min_bytes_opt().zip(s.max_bytes_opt()).map(|(lo, hi)| {
                (StatScalar::Bytes(lo.to_vec()), StatScalar::Bytes(hi.to_vec()))
            }),
            Statistics::FixedLenByteArray(s) => {
                s.min_bytes_opt().zip(s.max_bytes_opt()).map(|(lo, hi)| {
                    (StatScalar::Bytes(lo.to_vec()), StatScalar::Bytes(hi.to_vec()))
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
        }
    }

    fn finish(self, ts_encoding: Option<TimestampEncoding>) -> Option<ColumnStats> {
        if !self.seen_any_rg {
            return None;
        }
        Some(ColumnStats {
            min_display: self.min.map(|v| v.format_display(ts_encoding)),
            max_display: self.max.map(|v| v.format_display(ts_encoding)),
            null_count: self.all_have_null_count.then_some(self.null_count),
        })
    }
}

/// Extracts aggregated Footer column statistics keyed by top-level Parquet column name,
/// plus a concise storage/compression summary string (0 data pages read).
pub fn extract_footer_stats_and_summary(
    metadata: &ParquetMetaData,
    ts_hints_by_name: &HashMap<String, TimestampEncoding>,
) -> (HashMap<String, ColumnStats>, String) {
    let mut accumulators: HashMap<String, ColumnStatAcc> = HashMap::new();
    let mut codecs: BTreeSet<String> = BTreeSet::new();
    let mut total_compressed: i64 = 0;
    let mut total_uncompressed: i64 = 0;

    let num_rgs = metadata.num_row_groups();
    for rg_idx in 0..num_rgs {
        let rg = metadata.row_group(rg_idx);
        for col_idx in 0..rg.num_columns() {
            let chunk = rg.column(col_idx);
            let path = chunk.column_descr().path().parts();
            // Only aggregate leaf columns directly corresponding to root fields
            if path.len() == 1 {
                let name = path[0].clone();
                if let Some(stats) = chunk.statistics() {
                    accumulators.entry(name).or_default().ingest(stats);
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
