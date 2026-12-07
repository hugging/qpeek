mod convert;
pub mod ipc;
mod pandas_meta;
mod stats;

pub use ipc::ArrowEngine;

use std::collections::HashMap;
use std::path::Path;

use arrow_array::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use parquet::file::metadata::ParquetMetaData;
use qpeek_core::{
    has_symbol_column_hint, infer_column_timestamp_encoding_f64,
    infer_column_timestamp_encoding_i64, open_shared_readonly, ChartDataResult, ChartSeriesKind,
    ChartSeriesRequest, ColumnData, ColumnRole, ColumnSchema, DataSource, DatasetAddress,
    DatasetMeta, FileFormat, FileStamp, KeyValueAttr, OhlcvBar, QpeekError, QpeekResult,
    SliceRequest, StreamingLineDownsampler, StreamingOhlcvDownsampler, TableSlice,
    TimestampEncoding, TreeNode, TreeNodeKind,
};

use crate::convert::{batches_to_columns, map_arrow_type};
use crate::pandas_meta::PandasMetadata;
use crate::stats::extract_footer_stats_and_summary;

/// Pure-Rust Apache Parquet engine (`parquet` + `arrow-array`).
///
/// Strictly follows the **Zero-Hold Handle** iron law: every method opens the file with
/// Windows `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`, reads only the needed
/// Footer / RowGroup / projected columns into memory, and drops the OS file handle immediately.
#[derive(Debug, Default)]
pub struct ParquetEngine;

impl ParquetEngine {
    pub fn new() -> Self {
        Self
    }
}

/// Computes the minimal subset of RowGroups overlapping `[row_offset, row_offset + row_limit)`
/// and the relative row offset inside the first selected RowGroup.
fn select_row_groups_for_range(
    metadata: &ParquetMetaData,
    row_offset: usize,
    row_limit: usize,
) -> (Vec<usize>, usize) {
    if row_limit == 0 {
        return (Vec::new(), 0);
    }
    let target_end = row_offset.saturating_add(row_limit);
    let mut selected = Vec::new();
    let mut cursor = 0usize;
    let mut first_rg_start = 0usize;

    for rg_idx in 0..metadata.num_row_groups() {
        let rg_rows = metadata.row_group(rg_idx).num_rows().max(0) as usize;
        let rg_start = cursor;
        let rg_end = cursor.saturating_add(rg_rows);
        cursor = rg_end;

        if rg_end <= row_offset {
            continue;
        }
        if rg_start >= target_end {
            break;
        }
        if selected.is_empty() {
            first_rg_start = rg_start;
        }
        selected.push(rg_idx);
    }

    (selected, row_offset.saturating_sub(first_rg_start))
}

/// Reads a projected slice of rows from a Parquet file, immediately dropping the OS file handle.
fn read_projected_columns(
    path: &Path,
    row_offset: usize,
    row_limit: usize,
    col_indices: &[usize],
) -> QpeekResult<(FileStamp, usize, Vec<ColumnData>)> {
    let file = open_shared_readonly(path)?;
    let meta_fs = file.metadata().map_err(|e| QpeekError::io(path, e))?;
    let file_stamp = FileStamp::from_metadata(&meta_fs);

    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| QpeekError::engine("Parquet", format!("Failed to read footer: {e}")))?;

    let pq_meta = builder.metadata().clone();
    let total_rows = pq_meta.file_metadata().num_rows().max(0) as usize;
    let num_schema_cols = builder.schema().fields().len();

    for &idx in col_indices {
        if idx >= num_schema_cols {
            return Err(QpeekError::InvalidSlice(format!(
                "column index {idx} out of bounds (total {num_schema_cols})"
            )));
        }
    }

    if total_rows == 0 || row_offset >= total_rows || row_limit == 0 || col_indices.is_empty() {
        drop(builder);
        let empty = (0..col_indices.len())
            .map(|_| ColumnData::Nulls(0))
            .collect();
        return Ok((file_stamp, total_rows, empty));
    }

    let clamped_limit = row_limit.min(total_rows.saturating_sub(row_offset));
    let (rg_indices, rel_offset) = select_row_groups_for_range(&pq_meta, row_offset, clamped_limit);
    if rg_indices.is_empty() {
        drop(builder);
        let empty = (0..col_indices.len())
            .map(|_| ColumnData::Nulls(0))
            .collect();
        return Ok((file_stamp, total_rows, empty));
    }

    // `ProjectionMask::roots` projects columns in schema order; we map back to caller's requested order.
    let mut unique_sorted_cols = col_indices.to_vec();
    unique_sorted_cols.sort_unstable();
    unique_sorted_cols.dedup();

    let mask = ProjectionMask::roots(builder.parquet_schema(), unique_sorted_cols.iter().copied());
    let batch_size = clamped_limit.clamp(64, 4096);

    let reader = builder
        .with_row_groups(rg_indices)
        .with_projection(mask)
        .with_offset(rel_offset)
        .with_limit(clamped_limit)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| QpeekError::engine("Parquet", format!("Failed to build reader: {e}")))?;

    let mut batches: Vec<RecordBatch> = Vec::new();
    for batch_res in reader {
        let batch = batch_res
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to decode page: {e}")))?;
        if batch.num_rows() > 0 {
            batches.push(batch);
        }
    }
    // `reader` (and underlying OS `File`) is dropped right here before returning!

    let sorted_cols = batches_to_columns(&batches, unique_sorted_cols.len());

    // Reorder into exact `col_indices` order requested by caller
    let pos_map: HashMap<usize, usize> = unique_sorted_cols
        .iter()
        .enumerate()
        .map(|(pos, &col_id)| (col_id, pos))
        .collect();

    let mut ordered = Vec::with_capacity(col_indices.len());
    for &col_id in col_indices {
        let pos = pos_map[&col_id];
        ordered.push(sorted_cols[pos].clone());
    }

    Ok((file_stamp, total_rows, ordered))
}

/// Streams projected Parquet columns batch-by-batch (<= 8,192 rows per batch) into `on_batch`,
/// keeping chart peak RAM constant `O(batch_size)` while still dropping the OS handle before returning.
fn stream_projected_batches<F>(
    path: &Path,
    row_offset: usize,
    row_limit: usize,
    col_indices: &[usize],
    mut on_batch: F,
) -> QpeekResult<usize>
where
    F: FnMut(usize, &[ColumnData]),
{
    let file = open_shared_readonly(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| QpeekError::engine("Parquet", format!("Failed to read footer: {e}")))?;

    let pq_meta = builder.metadata().clone();
    let total_rows = pq_meta.file_metadata().num_rows().max(0) as usize;
    let num_schema_cols = builder.schema().fields().len();

    for &idx in col_indices {
        if idx >= num_schema_cols {
            return Err(QpeekError::InvalidSlice(format!(
                "column index {idx} out of bounds (total {num_schema_cols})"
            )));
        }
    }

    if total_rows == 0 || row_offset >= total_rows || row_limit == 0 || col_indices.is_empty() {
        return Ok(0);
    }

    let clamped_limit = row_limit.min(total_rows.saturating_sub(row_offset));
    let (rg_indices, rel_offset) = select_row_groups_for_range(&pq_meta, row_offset, clamped_limit);
    if rg_indices.is_empty() {
        return Ok(0);
    }

    let mut unique_sorted_cols = col_indices.to_vec();
    unique_sorted_cols.sort_unstable();
    unique_sorted_cols.dedup();

    let pos_map: HashMap<usize, usize> = unique_sorted_cols
        .iter()
        .enumerate()
        .map(|(pos, &col_id)| (col_id, pos))
        .collect();

    let mask = ProjectionMask::roots(builder.parquet_schema(), unique_sorted_cols.iter().copied());
    let batch_size = clamped_limit.clamp(64, 8192);

    let reader = builder
        .with_row_groups(rg_indices)
        .with_projection(mask)
        .with_offset(rel_offset)
        .with_limit(clamped_limit)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| QpeekError::engine("Parquet", format!("Failed to build reader: {e}")))?;

    let mut scanned = 0usize;
    for batch_res in reader {
        let batch = batch_res
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to decode batch: {e}")))?;
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let sorted_cols = batches_to_columns(&[batch], unique_sorted_cols.len());
        let ordered: Vec<ColumnData> = col_indices
            .iter()
            .map(|col_id| sorted_cols[pos_map[col_id]].clone())
            .collect();
        on_batch(scanned, &ordered);
        scanned += n;
    }
    Ok(scanned)
}

impl DataSource for ParquetEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Parquet
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let file = open_shared_readonly(path)?;
        let meta_fs = file.metadata().map_err(|e| QpeekError::io(path, e))?;
        let file_stamp = FileStamp::from_metadata(&meta_fs);

        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to read footer: {e}")))?;
        let total_rows = builder.metadata().file_metadata().num_rows().max(0) as usize;
        let total_cols = builder.schema().fields().len();
        drop(builder);

        let table_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("table")
            .to_string();

        let node = TreeNode {
            id: format!("pq:{}:/", path.display()),
            name: table_name,
            kind: TreeNodeKind::Dataset {
                address: DatasetAddress::new(path, FileFormat::Parquet, "/"),
                shape: vec![total_rows, total_cols],
                dtype_summary: "Parquet Table".to_string(),
            },
            expandable: false,
            badge: Some(format!("[{total_rows}×{total_cols}]")),
            children: None,
        };

        Ok((file_stamp, vec![node]))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let path = &address.file_path;
        let file = open_shared_readonly(path)?;
        let meta_fs = file.metadata().map_err(|e| QpeekError::io(path, e))?;
        let file_stamp = FileStamp::from_metadata(&meta_fs);

        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| QpeekError::engine("Parquet", format!("Failed to read footer: {e}")))?;

        let pq_meta = builder.metadata().clone();
        let arrow_schema = builder.schema().clone();
        let total_rows = pq_meta.file_metadata().num_rows().max(0) as usize;
        let col_count = arrow_schema.fields().len();

        // Parse Key-Value Metadata (including Pandas Index / MultiIndex JSON)
        let mut attributes = Vec::new();
        let mut pandas_meta: Option<PandasMetadata> = None;

        if let Some(created_by) = pq_meta.file_metadata().created_by() {
            attributes.push(KeyValueAttr {
                key: "created_by".to_string(),
                dtype: "string".to_string(),
                value: created_by.to_string(),
            });
        }

        if let Some(kvs) = pq_meta.file_metadata().key_value_metadata() {
            for kv in kvs {
                let val_str = kv.value.clone().unwrap_or_default();
                if kv.key == "pandas" {
                    pandas_meta = PandasMetadata::parse(&val_str);
                    let preview = if val_str.len() > 240 {
                        format!("{}... ({} bytes)", &val_str[..240], val_str.len())
                    } else {
                        val_str
                    };
                    attributes.push(KeyValueAttr {
                        key: "pandas".to_string(),
                        dtype: "json".to_string(),
                        value: preview,
                    });
                } else {
                    let preview = if val_str.len() > 240 {
                        format!("{}... ({} bytes)", &val_str[..240], val_str.len())
                    } else {
                        val_str
                    };
                    attributes.push(KeyValueAttr {
                        key: kv.key.clone(),
                        dtype: "string".to_string(),
                        value: preview,
                    });
                }
            }
        }

        // Identify candidate Int64/UInt64/Float64 columns for lightweight 32-row timestamp inference
        let mut candidate_cols = Vec::new();
        for (idx, field) in arrow_schema.fields().iter().enumerate() {
            let (logical, explicit_ts) = map_arrow_type(field.data_type());
            if explicit_ts.is_none()
                && matches!(
                    logical,
                    qpeek_core::LogicalType::Int64
                        | qpeek_core::LogicalType::UInt64
                        | qpeek_core::LogicalType::Float64
                )
            {
                candidate_cols.push(idx);
            }
        }

        // Read at most 32 rows of only candidate numeric columns to infer integer/calendar timestamps
        let mut inferred_by_col: HashMap<usize, TimestampEncoding> = HashMap::new();
        if total_rows > 0 && !candidate_cols.is_empty() {
            let mask =
                ProjectionMask::roots(builder.parquet_schema(), candidate_cols.iter().copied());
            if let Ok(reader) = builder
                .with_row_groups(vec![0])
                .with_projection(mask)
                .with_limit(32)
                .with_batch_size(32)
                .build()
            {
                let sample_batches: Vec<RecordBatch> = reader.filter_map(Result::ok).collect();
                let sample_cols = batches_to_columns(&sample_batches, candidate_cols.len());
                for (pos, &col_idx) in candidate_cols.iter().enumerate() {
                    let field_name = arrow_schema.field(col_idx).name();
                    let inferred = match &sample_cols[pos] {
                        ColumnData::Int64 { values, .. } => {
                            infer_column_timestamp_encoding_i64(field_name, values)
                        }
                        ColumnData::UInt64 { values, .. } => {
                            let i64s: Vec<i64> =
                                values.iter().filter_map(|&v| i64::try_from(v).ok()).collect();
                            infer_column_timestamp_encoding_i64(field_name, &i64s)
                        }
                        ColumnData::Float64 { values, .. } => {
                            infer_column_timestamp_encoding_f64(field_name, values)
                        }
                        _ => None,
                    };
                    if let Some(enc) = inferred {
                        inferred_by_col.insert(col_idx, enc);
                    }
                }
            }
        } else {
            drop(builder);
        }

        // Build timestamp map by column name for Footer stats formatting
        let mut ts_hints_by_name: HashMap<String, TimestampEncoding> = HashMap::new();
        for (idx, field) in arrow_schema.fields().iter().enumerate() {
            let (_, explicit_ts) = map_arrow_type(field.data_type());
            if let Some(enc) = explicit_ts.or_else(|| inferred_by_col.get(&idx).copied()) {
                ts_hints_by_name.insert(field.name().clone(), enc);
            }
        }

        let (mut stats_map, storage_summary) =
            extract_footer_stats_and_summary(&pq_meta, &ts_hints_by_name);

        let mut has_frozen_timestamp = false;
        let mut columns = Vec::with_capacity(col_count);

        for (idx, field) in arrow_schema.fields().iter().enumerate() {
            let field_name = field.name();
            let (logical_type, explicit_ts) = map_arrow_type(field.data_type());
            let inferred_timestamp = explicit_ts.or_else(|| inferred_by_col.get(&idx).copied());

            let role = pandas_meta
                .as_ref()
                .and_then(|pm| pm.index_levels.get(field_name).copied())
                .map_or(ColumnRole::Regular, |level| ColumnRole::Index { level });

            let display_name = pandas_meta
                .as_ref()
                .and_then(|pm| pm.display_names.get(field_name).cloned())
                .unwrap_or_else(|| field_name.clone());

            let raw_type = match pandas_meta
                .as_ref()
                .and_then(|pm| pm.column_types.get(field_name))
            {
                Some(pt) => format!("{} · {}", field.data_type(), pt),
                None => format!("{}", field.data_type()),
            };

            let is_index = matches!(role, ColumnRole::Index { .. });
            let is_first_ts = inferred_timestamp.is_some() && !has_frozen_timestamp;
            if inferred_timestamp.is_some() {
                has_frozen_timestamp = true;
            }
            let frozen_by_default =
                is_index || is_first_ts || has_symbol_column_hint(&display_name);

            columns.push(ColumnSchema {
                index: idx,
                name: display_name,
                raw_type,
                logical_type,
                role,
                nullable: field.is_nullable(),
                frozen_by_default,
                inferred_timestamp,
                stats: stats_map.remove(field_name),
            });
        }

        Ok(DatasetMeta {
            address: address.clone(),
            file_stamp,
            row_count: total_rows,
            col_count,
            raw_shape: vec![total_rows, col_count],
            columns,
            attributes,
            storage_summary: Some(storage_summary),
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let path = &req.address.file_path;

        let col_indices = match &req.col_indices {
            Some(cols) => cols.clone(),
            None => {
                // Quick footer peek to get total column count
                let file = open_shared_readonly(path)?;
                let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                    .map_err(|e| QpeekError::engine("Parquet", e.to_string()))?;
                let n = builder.schema().fields().len();
                drop(builder);
                (0..n).collect()
            }
        };

        let (file_stamp, total_rows, columns) =
            read_projected_columns(path, req.row_offset, req.row_limit, &col_indices)?;
        let row_count = columns.first().map_or(0, ColumnData::len);

        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp,
            row_offset: req.row_offset,
            row_count,
            total_rows,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let path = &req.address.file_path;
        let meta = self.inspect_dataset_meta(&req.address)?;
        let total_rows = meta.row_count;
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
                let mut requested = Vec::new();
                if let Some(x) = *x_col {
                    requested.push(x);
                }
                requested.extend_from_slice(y_cols);

                let mut downsamplers: Vec<(String, StreamingLineDownsampler)> = y_cols
                    .iter()
                    .map(|&col_idx| {
                        let name = meta
                            .columns
                            .get(col_idx)
                            .map(|c| c.name.clone())
                            .unwrap_or_else(|| format!("col_{col_idx}"));
                        (
                            name,
                            StreamingLineDownsampler::new(
                                row_limit,
                                req.row_start,
                                req.target_buckets,
                            ),
                        )
                    })
                    .collect();

                let has_x = x_col.is_some();
                let scanned =
                    stream_projected_batches(path, req.row_start, row_limit, &requested, |base, cols| {
                        let x_vals = has_x.then(|| cols[0].to_f64_vec());
                        let y_slice = if has_x { &cols[1..] } else { &cols[..] };
                        for (s_idx, col) in y_slice.iter().enumerate() {
                            let ys = col.to_f64_vec();
                            let ds = &mut downsamplers[s_idx].1;
                            for (i, &y) in ys.iter().enumerate() {
                                let xv = x_vals.as_ref().and_then(|v| v.get(i).copied());
                                ds.push(base + i, xv, y);
                            }
                        }
                    })?;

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
                    total_rows_scanned: scanned,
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
                let mut requested = vec![*open_col, *high_col, *low_col, *close_col];
                let time_pos = time_col.map(|c| {
                    requested.push(c);
                    requested.len() - 1
                });
                let vol_pos = volume_col.map(|c| {
                    requested.push(c);
                    requested.len() - 1
                });

                let mut agg = StreamingOhlcvDownsampler::new(row_limit, req.target_buckets);
                let row_start = req.row_start;
                let scanned =
                    stream_projected_batches(path, row_start, row_limit, &requested, |base, cols| {
                        let opens = cols[0].to_f64_vec();
                        let highs = cols[1].to_f64_vec();
                        let lows = cols[2].to_f64_vec();
                        let closes = cols[3].to_f64_vec();
                        let times = time_pos.map(|p| cols[p].to_opt_i64_vec());
                        let vols = vol_pos.map(|p| cols[p].to_f64_vec());

                        for i in 0..opens.len() {
                            let local_idx = base + i;
                            let abs_row = row_start + local_idx;
                            agg.push(
                                local_idx,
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
                    })?;

                let (downsampled, bars) = agg.finish();
                Ok(ChartDataResult::Candles {
                    address: req.address.clone(),
                    total_rows_scanned: scanned,
                    downsampled,
                    bars,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::Arc;

    use arrow_array::{Float64Array, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{Compression, GzipLevel, ZstdLevel};
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;
    use qpeek_core::CellRef;

    fn write_sample_parquet(path: &Path, compression: Compression, rows: usize) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("trade_time", DataType::Int64, false),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("close", DataType::Float64, true),
            Field::new("volume", DataType::Int64, false),
        ]));

        let pandas_json = r#"{
            "index_columns": ["trade_time", "symbol"],
            "columns": [
                {"name": "trade_time", "field_name": "trade_time", "pandas_type": "int64", "numpy_type": "int64"},
                {"name": "symbol", "field_name": "symbol", "pandas_type": "unicode", "numpy_type": "object"},
                {"name": "close", "field_name": "close", "pandas_type": "float64", "numpy_type": "float64"},
                {"name": "volume", "field_name": "volume", "pandas_type": "int64", "numpy_type": "int64"}
            ],
            "pandas_version": "2.2.3"
        }"#;

        let props = WriterProperties::builder()
            .set_compression(compression)
            .set_max_row_group_row_count(Some(1000))
            .set_key_value_metadata(Some(vec![KeyValue::new(
                "pandas".to_string(),
                Some(pandas_json.to_string()),
            )]))
            .build();

        let file = fs::File::create(path).expect("create parquet file");
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).expect("writer");

        let chunk = 1000usize;
        let mut start = 0usize;
        while start < rows {
            let end = (start + chunk).min(rows);
            let ts: Vec<i64> = (start..end)
                .map(|i| 20261204093000000 + (i as i64 % 50) * 500)
                .collect();
            let syms: Vec<&str> = (start..end)
                .map(|i| if i % 2 == 0 { "rb2505" } else { "IF2506" })
                .collect();
            let closes: Vec<Option<f64>> = (start..end)
                .map(|i| {
                    if i == 5 {
                        None
                    } else if i == 3_456 {
                        Some(9_999.5)
                    } else {
                        Some(3500.0 + (i as f64) * 0.25)
                    }
                })
                .collect();
            let vols: Vec<i64> = (start..end).map(|i| 100 + (i as i64) * 10).collect();

            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(ts)),
                    Arc::new(StringArray::from(syms)),
                    Arc::new(Float64Array::from(closes)),
                    Arc::new(Int64Array::from(vols)),
                ],
            )
            .expect("batch");
            writer.write(&batch).expect("write batch");
            start = end;
        }

        writer.close().expect("close writer");
    }

    #[test]
    fn reads_all_five_compressions_pandas_multiindex_footer_stats_and_zero_hold() {
        let dir = tempfile::tempdir().expect("tempdir");
        let engine = ParquetEngine::new();

        let codecs = [
            ("uncompressed.parquet", Compression::UNCOMPRESSED),
            ("snappy.parquet", Compression::SNAPPY),
            ("zstd.parquet", Compression::ZSTD(ZstdLevel::default())),
            ("gzip.parquet", Compression::GZIP(GzipLevel::default())),
            ("lz4.parquet", Compression::LZ4_RAW),
        ];

        for (file_name, codec) in codecs {
            let path = dir.path().join(file_name);
            write_sample_parquet(&path, codec, 2_500);

            let (_stamp, tree) = engine.inspect_file_tree(&path).expect("inspect tree");
            assert_eq!(tree.len(), 1);
            assert_eq!(tree[0].badge.as_deref(), Some("[2500×4]"));

            let addr = DatasetAddress::new(&path, FileFormat::Parquet, "/");
            let meta = engine.inspect_dataset_meta(&addr).expect("inspect meta");
            assert_eq!(meta.row_count, 2_500);
            assert_eq!(meta.col_count, 4);

            // Pandas MultiIndex detected & frozen by default
            assert_eq!(meta.columns[0].role, ColumnRole::Index { level: 0 });
            assert_eq!(meta.columns[1].role, ColumnRole::Index { level: 1 });
            assert!(meta.columns[0].frozen_by_default);
            assert!(meta.columns[1].frozen_by_default);
            assert_eq!(
                meta.columns[0].inferred_timestamp,
                Some(TimestampEncoding::CalendarMillis17)
            );

            // Footer stats extracted without scanning pages
            let close_stats = meta.columns[2].stats.as_ref().expect("close stats");
            assert_eq!(close_stats.null_count, Some(1));
            assert!(close_stats.min_display.is_some());
            assert!(close_stats.max_display.is_some());

            // Cross-RowGroup slice (spanning RG 1 and RG 2: rows 1995..2010) + column projection
            let slice = engine
                .read_table_slice(&SliceRequest {
                    address: addr.clone(),
                    row_offset: 1_995,
                    row_limit: 15,
                    col_indices: Some(vec![2, 0]),
                })
                .expect("read cross-rg slice");
            assert_eq!(slice.row_count, 15);
            assert_eq!(slice.col_indices, vec![2, 0]);
            assert_eq!(slice.columns[0].cell_at(0), CellRef::Float64(3500.0 + 1995.0 * 0.25));
            assert_eq!(slice.columns[0].cell_at(14), CellRef::Float64(3500.0 + 2009.0 * 0.25));

            // Zero-Hold Handle proof: external overwrite & delete must succeed immediately!
            fs::write(&path, b"external_python_overwrite").expect("overwrite without WinError 32");
            fs::remove_file(&path).expect("delete without WinError 32");
        }
    }

    #[test]
    fn chart_series_engages_minmax_downsampling_above_5000_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ticks_large.pq");
        write_sample_parquet(&path, Compression::SNAPPY, 12_000);

        let engine = ParquetEngine::new();
        let addr = DatasetAddress::new(&path, FileFormat::Parquet, "/");
        let chart = engine
            .read_chart_series(&ChartSeriesRequest {
                address: addr,
                row_start: 0,
                row_end: None,
                target_buckets: 400,
                kind: ChartSeriesKind::Line {
                    x_col: None,
                    y_cols: vec![2],
                },
            })
            .expect("read chart series");

        match chart {
            ChartDataResult::Lines {
                total_rows_scanned,
                downsampled,
                series,
                ..
            } => {
                assert_eq!(total_rows_scanned, 12_000);
                assert!(downsampled);
                let max_y = series[0]
                    .1
                    .iter()
                    .map(|p| p.y)
                    .fold(f64::NEG_INFINITY, f64::max);
                assert_eq!(max_y, 9_999.5, "MinMax must preserve the exact peak at row 3456");
            }
            _ => panic!("expected line chart"),
        }
    }
}
