pub mod ffi;

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use qpeek_core::{
    detect_supported_file_fast, global_cache_record, global_cache_remove, global_cache_touch,
    has_symbol_column_hint, infer_column_timestamp_encoding_f64,
    infer_column_timestamp_encoding_i64, is_network_path, open_shared_readonly, ChartDataResult,
    ChartSeriesKind, ChartSeriesRequest, ColumnData, ColumnRole, ColumnSchema,
    CompactStringBuilder, CompressionKind, DataSource, DatasetAddress, DatasetMeta, FileFormat,
    FileStamp, KeyValueAttr, LogicalType, OhlcvBar, QpeekError, QpeekResult, SliceRequest,
    StreamingLineDownsampler, StreamingOhlcvDownsampler, TableSlice, TimestampEncoding, TreeNode,
    TreeNodeKind,
};

use crate::ffi::{
    duckdb_plugin_status, format_duckdb_time_ns, format_duckdb_time_us, format_duckdb_uuid,
    quote_ident, read_decimal_as_f64, row_is_valid, DuckDbChunk, DuckDbConn, DuckDbHugeInt,
    DuckDbPluginStatus, DuckDbStringT, DuckDbTypeInfo, DuckDbUHugeInt, DUCKDB_TYPE_BIGINT,
    DUCKDB_TYPE_BLOB, DUCKDB_TYPE_BOOLEAN, DUCKDB_TYPE_DATE, DUCKDB_TYPE_DECIMAL,
    DUCKDB_TYPE_DOUBLE, DUCKDB_TYPE_FLOAT, DUCKDB_TYPE_HUGEINT, DUCKDB_TYPE_INTEGER,
    DUCKDB_TYPE_SMALLINT, DUCKDB_TYPE_SQLNULL, DUCKDB_TYPE_TIME, DUCKDB_TYPE_TIMESTAMP,
    DUCKDB_TYPE_TIMESTAMP_MS, DUCKDB_TYPE_TIMESTAMP_NS, DUCKDB_TYPE_TIMESTAMP_S,
    DUCKDB_TYPE_TIMESTAMP_TZ, DUCKDB_TYPE_TIMESTAMP_TZ_NS, DUCKDB_TYPE_TIME_NS,
    DUCKDB_TYPE_TINYINT, DUCKDB_TYPE_UBIGINT, DUCKDB_TYPE_UHUGEINT, DUCKDB_TYPE_UINTEGER,
    DUCKDB_TYPE_USMALLINT, DUCKDB_TYPE_UTINYINT, DUCKDB_TYPE_UUID, DUCKDB_TYPE_VARCHAR,
};

const MAX_CACHED_DUCKDB_ENTRIES: usize = 16;
const SAMPLE_ROWS_FOR_META: usize = 32;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Returns a concise runtime banner badge for `--check-runtime`, Welcome screen, and About dialog.
pub fn duckdb_runtime_badge() -> String {
    match duckdb_plugin_status() {
        DuckDbPluginStatus::Loaded { version, .. } => {
            format!("DuckDB {version} (plugins\\duckdb.dll)")
        }
        DuckDbPluginStatus::NotFound { .. } => "DuckDB (plugin not installed)".to_string(),
        DuckDbPluginStatus::LoadFailed { .. } => "DuckDB (plugin load error)".to_string(),
    }
}

/// Returns true if `plugins\duckdb.dll` is installed and successfully loaded.
pub fn is_duckdb_plugin_available() -> bool {
    matches!(duckdb_plugin_status(), DuckDbPluginStatus::Loaded { .. })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DuckDbObjectKind {
    Table,
    View,
}

impl DuckDbObjectKind {
    const fn path_prefix(self) -> &'static str {
        match self {
            Self::Table => "/table/",
            Self::View => "/view/",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Table => "table",
            Self::View => "view",
        }
    }
}

/// Owned temporary file created for `.duckdb.gz` / `.duckdb.zst` decompression; deleted on `Drop`.
struct OwnedTempDb {
    path: PathBuf,
}

impl Drop for OwnedTempDb {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        // Clean up any WAL sidecar if DuckDB ever touched one
        let mut wal = self.path.as_os_str().to_os_string();
        wal.push(".wal");
        let _ = std::fs::remove_file(PathBuf::from(wal));
    }
}

#[derive(Debug, Clone)]
struct DuckDbColumnMeta {
    schema: ColumnSchema,
    type_info: DuckDbTypeInfo,
}

#[derive(Debug)]
struct DuckDbObjectInfo {
    schema_name: String,
    name: String,
    kind: DuckDbObjectKind,
    sql: String,
    row_count: AtomicUsize,
    row_count_exact: AtomicBool,
    columns: Vec<DuckDbColumnMeta>,
    /// True if evaluating the view failed (e.g. broken external path) so we still show the rest of the DB.
    broken_reason: Option<String>,
}

impl DuckDbObjectInfo {
    #[inline]
    fn current_row_count(&self) -> usize {
        self.row_count.load(Ordering::Relaxed)
    }

    fn ensure_exact_row_count(&self, db: &CachedDuckDb, original_path: &Path) -> usize {
        if self.row_count_exact.load(Ordering::Acquire) {
            return self.row_count.load(Ordering::Relaxed);
        }
        if let Ok(conn) = db.open_conn(original_path) {
            if let Ok(exact) = query_exact_row_count(&conn, &self.qualified_sql()) {
                self.row_count.store(exact, Ordering::Relaxed);
                self.row_count_exact.store(true, Ordering::Release);
                return exact;
            }
        }
        self.row_count.load(Ordering::Relaxed)
    }
    fn internal_path(&self) -> String {
        format!(
            "{}{}/{}",
            self.kind.path_prefix(),
            encode_segment(&self.schema_name),
            encode_segment(&self.name)
        )
    }

    fn qualified_sql(&self) -> String {
        format!(
            "{}.{}",
            quote_ident(&self.schema_name),
            quote_ident(&self.name)
        )
    }
}

struct CachedDuckDb {
    stamp: FileStamp,
    compression: CompressionKind,
    duckdb_version: String,
    /// Present only for `.duckdb.gz` / `.duckdb.zst`; holds the decompressed temp DB path on disk.
    temp_db: Option<Arc<OwnedTempDb>>,
    objects: Vec<DuckDbObjectInfo>,
    schema_count: usize,
}

impl CachedDuckDb {
    fn effective_path<'a>(&'a self, original_path: &'a Path) -> &'a Path {
        self.temp_db
            .as_deref()
            .map(|t| t.path.as_path())
            .unwrap_or(original_path)
    }

    fn open_conn(&self, original_path: &Path) -> QpeekResult<DuckDbConn> {
        DuckDbConn::open_readonly(self.effective_path(original_path))
    }

    fn storage_summary(&self) -> String {
        let mut parts = vec![format!("DuckDB {}", self.duckdb_version)];
        if self.compression != CompressionKind::None {
            parts.push(self.compression.suffix().trim_start_matches('.').to_ascii_uppercase());
        }
        parts.push("Read-Only".to_string());
        parts.join(" · ")
    }
}

/// Zero-Hold, dynamically loaded DuckDB engine (`plugins\duckdb.dll`).
///
/// Supports `.duckdb`, `.ddb`, `.db` (routed by `"DUCK"` header magic), plus `.gz`/`.zst` wrappers.
/// Inspects all non-internal schemas, tables, and views, and closes every DuckDB handle immediately
/// after each metadata/slice/chart request (`0` held OS handles at idle).
pub struct DuckDbEngine {
    cache: Mutex<HashMap<PathBuf, Arc<CachedDuckDb>>>,
    lru: Mutex<Vec<PathBuf>>,
}

impl Default for DuckDbEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DuckDbEngine {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
            lru: Mutex::new(Vec::new()),
        }
    }

    fn load_or_refresh(&self, path: &Path) -> QpeekResult<Arc<CachedDuckDb>> {
        let stamp = FileStamp::capture(path)?;

        {
            let cache = self.cache.lock().unwrap();
            if let Some(entry) = cache.get(path) {
                if entry.stamp == stamp {
                    let mut lru = self.lru.lock().unwrap();
                    lru.retain(|p| p != path);
                    lru.push(path.to_path_buf());
                    global_cache_touch(FileFormat::DuckDb, path);
                    return Ok(entry.clone());
                }
            }
        }

        let compression = detect_supported_file_fast(path)
            .map(|d| d.compression)
            .unwrap_or(CompressionKind::None);
        let is_smb = compression == CompressionKind::None && is_network_path(path);

        let temp_db = match compression {
            CompressionKind::None => None,
            CompressionKind::Gzip | CompressionKind::Zstd => {
                Some(Arc::new(decompress_to_temp_file(path, compression)?))
            }
        };

        let open_path = temp_db
            .as_deref()
            .map(|t| t.path.as_path())
            .unwrap_or(path);
        let conn = DuckDbConn::open_readonly(open_path)?;
        let duckdb_version = conn.version().to_string();
        let (objects, schema_count) = inspect_catalog(&conn, is_smb)?;
        drop(conn); // Zero-Hold Handle!

        let approx_bytes = 4096
            + objects
                .iter()
                .map(|o| 256 + o.sql.len() + o.columns.len() * 192)
                .sum::<usize>();
        let entry = Arc::new(CachedDuckDb {
            stamp,
            compression,
            duckdb_version,
            temp_db,
            objects,
            schema_count,
        });

        {
            let mut cache = self.cache.lock().unwrap();
            let mut lru = self.lru.lock().unwrap();
            cache.insert(path.to_path_buf(), entry.clone());
            lru.retain(|p| p != path);
            lru.push(path.to_path_buf());
            global_cache_record(FileFormat::DuckDb, path, approx_bytes);
            while lru.len() > MAX_CACHED_DUCKDB_ENTRIES {
                if let Some(oldest) = lru.first().cloned() {
                    lru.remove(0);
                    cache.remove(&oldest);
                    global_cache_remove(FileFormat::DuckDb, Some(&oldest));
                }
            }
        }

        Ok(entry)
    }
}

impl DataSource for DuckDbEngine {
    fn format(&self) -> FileFormat {
        FileFormat::DuckDb
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let db = self.load_or_refresh(path)?;

        if db.objects.is_empty() {
            return Ok((db.stamp, Vec::new()));
        }

        // Single schema ("main") -> crisp flat list of tables & views directly under file node.
        if db.schema_count <= 1 && db.objects.iter().all(|o| o.schema_name == "main") {
            let nodes = db
                .objects
                .iter()
                .map(|obj| build_object_tree_node(path, obj))
                .collect();
            return Ok((db.stamp, nodes));
        }

        // Multi-schema database -> group by schema (`main` first, then alphabetical).
        let mut by_schema: BTreeMap<(u8, String), Vec<&DuckDbObjectInfo>> = BTreeMap::new();
        for obj in &db.objects {
            let order = if obj.schema_name == "main" { 0 } else { 1 };
            by_schema
                .entry((order, obj.schema_name.clone()))
                .or_default()
                .push(obj);
        }

        let mut schema_nodes = Vec::with_capacity(by_schema.len());
        for ((_, schema_name), objs) in by_schema {
            let children: Vec<TreeNode> = objs
                .iter()
                .map(|obj| build_object_tree_node(path, obj))
                .collect();
            let count = children.len();
            let schema_addr = DatasetAddress::new(
                path,
                FileFormat::DuckDb,
                format!("/schema/{}", encode_segment(&schema_name)),
            );
            schema_nodes.push(TreeNode {
                id: format!("node:{}:{}", path.display(), schema_addr.internal_path),
                name: schema_name,
                kind: TreeNodeKind::Group {
                    address: schema_addr,
                    child_count: Some(count),
                },
                expandable: true,
                badge: Some(format!("[{count}]")),
                children: Some(children),
            });
        }

        Ok((db.stamp, schema_nodes))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let db = self.load_or_refresh(&address.file_path)?;

        if address.internal_path.is_empty() || address.internal_path == "/" {
            return Ok(build_root_overview_meta(address, &db));
        }

        let obj = find_object(&db, &address.internal_path)?;
        if let Some(reason) = &obj.broken_reason {
            return Err(QpeekError::engine("DuckDB", format!(
                "Cannot open DuckDB {} '{}.{}': {reason}",
                obj.kind.label(),
                obj.schema_name,
                obj.name
            )));
        }

        let mut attributes = vec![
            KeyValueAttr {
                key: "duckdb.version".to_string(),
                dtype: "str".to_string(),
                value: db.duckdb_version.clone(),
            },
            KeyValueAttr {
                key: "object.schema".to_string(),
                dtype: "str".to_string(),
                value: obj.schema_name.clone(),
            },
            KeyValueAttr {
                key: "object.kind".to_string(),
                dtype: "str".to_string(),
                value: obj.kind.label().to_string(),
            },
            KeyValueAttr {
                key: "object.name".to_string(),
                dtype: "str".to_string(),
                value: obj.name.clone(),
            },
        ];
        if !obj.sql.trim().is_empty() {
            attributes.push(KeyValueAttr {
                key: "object.sql".to_string(),
                dtype: "sql".to_string(),
                value: obj.sql.trim().to_string(),
            });
        }

        let columns: Vec<ColumnSchema> = obj.columns.iter().map(|c| c.schema.clone()).collect();
        let col_count = columns.len();
        let exact_rows = obj.ensure_exact_row_count(&db, &address.file_path);

        Ok(DatasetMeta {
            address: address.clone(),
            file_stamp: db.stamp,
            row_count: exact_rows,
            col_count,
            raw_shape: vec![exact_rows, col_count],
            columns,
            attributes,
            storage_summary: Some(db.storage_summary()),
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let db = self.load_or_refresh(&req.address.file_path)?;

        if req.address.internal_path.is_empty() || req.address.internal_path == "/" {
            return Ok(build_root_overview_slice(req, &db));
        }

        let obj = find_object(&db, &req.address.internal_path)?;
        if let Some(reason) = &obj.broken_reason {
            return Err(QpeekError::engine("DuckDB", format!(
                "Cannot read DuckDB {} '{}.{}': {reason}",
                obj.kind.label(),
                obj.schema_name,
                obj.name
            )));
        }

        let total_rows = obj.ensure_exact_row_count(&db, &req.address.file_path);
        let col_indices: Vec<usize> = match &req.col_indices {
            Some(list) => list
                .iter()
                .copied()
                .filter(|&i| i < obj.columns.len())
                .collect(),
            None => (0..obj.columns.len()).collect(),
        };

        if req.row_offset >= total_rows || req.row_limit == 0 || col_indices.is_empty() {
            let empty_cols = col_indices
                .iter()
                .map(|&ci| empty_column_data(&obj.columns[ci].schema.logical_type))
                .collect();
            return Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: db.stamp,
                row_offset: req.row_offset,
                row_count: 0,
                total_rows,
                col_indices,
                columns: empty_cols,
            });
        }

        let select_exprs: Vec<String> = col_indices
            .iter()
            .map(|&ci| {
                let col = &obj.columns[ci];
                let qcol = quote_ident(&col.schema.name);
                if col.type_info.needs_sql_varchar_cast() {
                    format!("CAST({qcol} AS VARCHAR)")
                } else {
                    qcol
                }
            })
            .collect();

        let sql = format!(
            "SELECT {} FROM {} LIMIT ? OFFSET ?;",
            select_exprs.join(", "),
            obj.qualified_sql()
        );

        let conn = db.open_conn(&req.address.file_path)?;
        let mut stmt = conn.prepare(&sql)?;
        stmt.bind_i64(1, req.row_limit as i64)?;
        stmt.bind_i64(2, req.row_offset as i64)?;
        let mut res = stmt.execute()?;

        let effective_types: Vec<DuckDbTypeInfo> = (0..col_indices.len())
            .map(|pos| res.column_type_info(pos))
            .collect();
        let mut builders: Vec<ColBuilder> = col_indices
            .iter()
            .zip(effective_types.iter())
            .map(|(&ci, &ti)| ColBuilder::new(&obj.columns[ci].schema.logical_type, ti))
            .collect();

        let mut fetched = 0usize;
        while let Some(chunk) = res.fetch_chunk() {
            let n = chunk.len();
            for (pos, builder) in builders.iter_mut().enumerate() {
                builder.append_chunk(&chunk, pos);
            }
            fetched += n;
        }
        drop(res);
        drop(stmt);
        drop(conn); // Zero-Hold Handle!

        let columns: Vec<ColumnData> = builders.into_iter().map(ColBuilder::finish).collect();

        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp: db.stamp,
            row_offset: req.row_offset,
            row_count: fetched,
            total_rows,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let db = self.load_or_refresh(&req.address.file_path)?;

        if req.address.internal_path.is_empty() || req.address.internal_path == "/" {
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

        let obj = find_object(&db, &req.address.internal_path)?;
        let total_rows = obj.ensure_exact_row_count(&db, &req.address.file_path);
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
        let conn = db.open_conn(&req.address.file_path)?;

        match &req.kind {
            ChartSeriesKind::Line { x_col, y_cols } => {
                let mut requested = Vec::new();
                if let Some(xc) = *x_col {
                    if xc < obj.columns.len() {
                        requested.push(xc);
                    }
                }
                let mut valid_y = Vec::new();
                for &yc in y_cols {
                    if yc < obj.columns.len() {
                        valid_y.push(yc);
                        if !requested.contains(&yc) {
                            requested.push(yc);
                        }
                    }
                }
                if valid_y.is_empty() {
                    return Ok(ChartDataResult::Lines {
                        address: req.address.clone(),
                        total_rows_scanned: 0,
                        downsampled: false,
                        series: Vec::new(),
                    });
                }

                let pos_of = |ci: usize| requested.iter().position(|&c| c == ci);
                let x_pos = x_col.and_then(pos_of);
                let select_exprs: Vec<String> = requested
                    .iter()
                    .map(|&ci| quote_ident(&obj.columns[ci].schema.name))
                    .collect();
                let sql = format!(
                    "SELECT {} FROM {} LIMIT ? OFFSET ?;",
                    select_exprs.join(", "),
                    obj.qualified_sql()
                );

                let mut stmt = conn.prepare(&sql)?;
                stmt.bind_i64(1, row_limit as i64)?;
                stmt.bind_i64(2, req.row_start as i64)?;
                let mut res = stmt.execute_streaming()?;

                let type_infos: Vec<DuckDbTypeInfo> = (0..requested.len())
                    .map(|p| res.column_type_info(p))
                    .collect();

                let mut aggs: Vec<(String, usize, StreamingLineDownsampler)> = valid_y
                    .iter()
                    .filter_map(|&yc| {
                        let p = pos_of(yc)?;
                        Some((
                            obj.columns[yc].schema.name.clone(),
                            p,
                            StreamingLineDownsampler::new(row_limit, req.row_start, req.target_buckets),
                        ))
                    })
                    .collect();

                let mut scanned = 0usize;
                while let Some(chunk) = res.fetch_chunk() {
                    let n = chunk.len();
                    for row in 0..n {
                        let x_val = x_pos.and_then(|xp| extract_f64(&chunk, xp, row, type_infos[xp]));
                        for (_, yp, agg) in aggs.iter_mut() {
                            if let Some(y_val) = extract_f64(&chunk, *yp, row, type_infos[*yp]) {
                                if y_val.is_finite() {
                                    agg.push(scanned, x_val, y_val);
                                }
                            }
                        }
                        scanned += 1;
                    }
                }
                drop(res);
                drop(stmt);
                drop(conn); // Zero-Hold Handle!

                let mut any_downsampled = false;
                let series = aggs
                    .into_iter()
                    .map(|(name, _, agg)| {
                        let (ds, pts) = agg.finish();
                        any_downsampled |= ds;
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
                let time_pos = time_col.and_then(|tc| {
                    if tc < obj.columns.len() {
                        let pos = requested.len();
                        requested.push(tc);
                        Some(pos)
                    } else {
                        None
                    }
                });
                let vol_pos = volume_col.and_then(|vc| {
                    if vc < obj.columns.len() {
                        let pos = requested.len();
                        requested.push(vc);
                        Some(pos)
                    } else {
                        None
                    }
                });

                let select_exprs: Vec<String> = requested
                    .iter()
                    .map(|&ci| {
                        obj.columns
                            .get(ci)
                            .map(|c| quote_ident(&c.schema.name))
                            .ok_or_else(|| {
                                QpeekError::engine("DuckDB", format!("Column index {ci} out of bounds"))
                            })
                    })
                    .collect::<QpeekResult<_>>()?;

                let sql = format!(
                    "SELECT {} FROM {} LIMIT ? OFFSET ?;",
                    select_exprs.join(", "),
                    obj.qualified_sql()
                );

                let mut stmt = conn.prepare(&sql)?;
                stmt.bind_i64(1, row_limit as i64)?;
                stmt.bind_i64(2, req.row_start as i64)?;
                let mut res = stmt.execute_streaming()?;

                let type_infos: Vec<DuckDbTypeInfo> = (0..requested.len())
                    .map(|p| res.column_type_info(p))
                    .collect();

                let mut agg = StreamingOhlcvDownsampler::new(row_limit, req.target_buckets);
                let mut scanned = 0usize;
                while let Some(chunk) = res.fetch_chunk() {
                    let n = chunk.len();
                    for row in 0..n {
                        let abs_row = req.row_start + scanned;
                        let o = extract_f64(&chunk, 0, row, type_infos[0]).unwrap_or(f64::NAN);
                        let h = extract_f64(&chunk, 1, row, type_infos[1]).unwrap_or(f64::NAN);
                        let l = extract_f64(&chunk, 2, row, type_infos[2]).unwrap_or(f64::NAN);
                        let c = extract_f64(&chunk, 3, row, type_infos[3]).unwrap_or(f64::NAN);
                        let ts_raw = time_pos.and_then(|p| extract_i64(&chunk, p, row, type_infos[p]));
                        let vol = vol_pos.and_then(|p| extract_f64(&chunk, p, row, type_infos[p]));
                        agg.push(
                            scanned,
                            OhlcvBar {
                                source_row_start: abs_row,
                                source_row_end: abs_row,
                                timestamp_raw: ts_raw,
                                open: o,
                                high: h,
                                low: l,
                                close: c,
                                volume: vol,
                            },
                        );
                        scanned += 1;
                    }
                }
                drop(res);
                drop(stmt);
                drop(conn); // Zero-Hold Handle!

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

    fn invalidate_cache(&self, path: Option<&Path>) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        match path {
            Some(p) => {
                cache.remove(p);
                lru.retain(|k| k != p);
                global_cache_remove(FileFormat::DuckDb, Some(p));
            }
            None => {
                cache.clear();
                lru.clear();
                global_cache_remove(FileFormat::DuckDb, None);
            }
        }
    }

    fn invalidate_cache_prefix(&self, dir_prefix: &Path) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        let victims: Vec<PathBuf> = cache
            .keys()
            .filter(|p| p.starts_with(dir_prefix))
            .cloned()
            .collect();
        for v in victims {
            cache.remove(&v);
            lru.retain(|k| k != &v);
            global_cache_remove(FileFormat::DuckDb, Some(&v));
        }
    }
}

// ============================================================================
// Catalog Introspection & Overview Table Builders
// ============================================================================

fn inspect_catalog(
    conn: &DuckDbConn,
    defer_view_counts: bool,
) -> QpeekResult<(Vec<DuckDbObjectInfo>, usize)> {
    let mut raw_entries: Vec<(String, String, DuckDbObjectKind, String)> = Vec::new();

    // 1. All non-internal base tables across all schemas
    {
        let mut res = conn.query(
            "SELECT schema_name, table_name, COALESCE(sql, '') \
             FROM duckdb_tables() \
             WHERE internal = false \
             ORDER BY CASE WHEN schema_name = 'main' THEN 0 ELSE 1 END, schema_name, table_name;",
        )?;
        while let Some(chunk) = res.fetch_chunk() {
            for r in 0..chunk.len() {
                let schema_name = extract_string(&chunk, 0, r).unwrap_or_else(|| "main".to_string());
                let name = extract_string(&chunk, 1, r).unwrap_or_default();
                let sql = extract_string(&chunk, 2, r).unwrap_or_default();
                if !name.is_empty() {
                    raw_entries.push((schema_name, name, DuckDbObjectKind::Table, sql));
                }
            }
        }
    }

    // 2. All non-internal views across all schemas
    {
        let mut res = conn.query(
            "SELECT schema_name, view_name, COALESCE(sql, '') \
             FROM duckdb_views() \
             WHERE internal = false \
             ORDER BY CASE WHEN schema_name = 'main' THEN 0 ELSE 1 END, schema_name, view_name;",
        )?;
        while let Some(chunk) = res.fetch_chunk() {
            for r in 0..chunk.len() {
                let schema_name = extract_string(&chunk, 0, r).unwrap_or_else(|| "main".to_string());
                let name = extract_string(&chunk, 1, r).unwrap_or_default();
                let sql = extract_string(&chunk, 2, r).unwrap_or_default();
                if !name.is_empty() {
                    raw_entries.push((schema_name, name, DuckDbObjectKind::View, sql));
                }
            }
        }
    }

    let mut distinct_schemas = std::collections::HashSet::new();
    let mut objects = Vec::with_capacity(raw_entries.len());

    for (schema_name, name, kind, sql) in raw_entries {
        distinct_schemas.insert(schema_name.clone());
        let obj = inspect_single_object(conn, schema_name, name, kind, sql, defer_view_counts);
        objects.push(obj);
    }

    Ok((objects, distinct_schemas.len()))
}

fn inspect_single_object(
    conn: &DuckDbConn,
    schema_name: String,
    name: String,
    kind: DuckDbObjectKind,
    sql: String,
    defer_view_counts: bool,
) -> DuckDbObjectInfo {
    let qualified = format!("{}.{}", quote_ident(&schema_name), quote_ident(&name));

    // Step A: Inspect exact SQL type strings via DESCRIBE (fallback to empty map if unavailable)
    let mut sql_type_names: HashMap<String, (String, bool)> = HashMap::new();
    if let Ok(mut desc) = conn.query(&format!("DESCRIBE SELECT * FROM {qualified};")) {
        while let Some(chunk) = desc.fetch_chunk() {
            for r in 0..chunk.len() {
                if let Some(col_name) = extract_string(&chunk, 0, r) {
                    let col_type = extract_string(&chunk, 1, r).unwrap_or_default();
                    let nullable = extract_string(&chunk, 2, r)
                        .map(|s| !s.eq_ignore_ascii_case("NO"))
                        .unwrap_or(true);
                    sql_type_names.insert(col_name, (col_type, nullable));
                }
            }
        }
    }

    // Step B: Inspect C-API logical types + sample first 32 rows for timestamp inference
    let sample_res = conn.query(&format!(
        "SELECT * FROM {qualified} LIMIT {SAMPLE_ROWS_FOR_META};"
    ));
    let mut res = match sample_res {
        Ok(r) => r,
        Err(err) => {
            return DuckDbObjectInfo {
                schema_name,
                name,
                kind,
                sql,
                row_count: AtomicUsize::new(0),
                row_count_exact: AtomicBool::new(true),
                columns: Vec::new(),
                broken_reason: Some(err.to_string()),
            };
        }
    };

    let ncols = res.column_count();
    let mut col_names = Vec::with_capacity(ncols);
    let mut col_types = Vec::with_capacity(ncols);
    for c in 0..ncols {
        col_names.push(res.column_name(c));
        col_types.push(res.column_type_info(c));
    }

    // Collect numeric samples for smart timestamp encoding inference on integer/float columns
    let mut int_samples: Vec<Vec<i64>> = vec![Vec::new(); ncols];
    let mut flt_samples: Vec<Vec<f64>> = vec![Vec::new(); ncols];
    let mut sampled_rows = 0usize;
    while let Some(chunk) = res.fetch_chunk() {
        sampled_rows += chunk.len();
        for r in 0..chunk.len() {
            for c in 0..ncols {
                let ti = col_types[c];
                if matches!(
                    ti.type_id,
                    DUCKDB_TYPE_TINYINT
                        | DUCKDB_TYPE_SMALLINT
                        | DUCKDB_TYPE_INTEGER
                        | DUCKDB_TYPE_BIGINT
                        | DUCKDB_TYPE_UTINYINT
                        | DUCKDB_TYPE_USMALLINT
                        | DUCKDB_TYPE_UINTEGER
                        | DUCKDB_TYPE_UBIGINT
                ) {
                    if let Some(v) = extract_i64(&chunk, c, r, ti) {
                        int_samples[c].push(v);
                    }
                } else if matches!(ti.type_id, DUCKDB_TYPE_FLOAT | DUCKDB_TYPE_DOUBLE) {
                    if let Some(v) = extract_f64(&chunk, c, r, ti) {
                        flt_samples[c].push(v);
                    }
                }
            }
        }
    }
    drop(res);

    // Step C: Exact row count (O(1) metadata read on base tables; deferred on SMB views unless <= 31 rows)
    let (row_count_val, row_count_exact) =
        if defer_view_counts && kind == DuckDbObjectKind::View && sampled_rows >= SAMPLE_ROWS_FOR_META {
            (sampled_rows, false)
        } else {
            (query_exact_row_count(conn, &qualified).unwrap_or(0), true)
        };

    let mut columns = Vec::with_capacity(ncols);
    for c in 0..ncols {
        let col_name = col_names[c].clone();
        let ti = col_types[c];
        let (raw_type, nullable) = sql_type_names
            .get(&col_name)
            .cloned()
            .unwrap_or_else(|| (default_type_name(ti.type_id).to_string(), true));

        let logical_type = map_duckdb_logical_type(ti);
        let inferred_timestamp = match &logical_type {
            LogicalType::Date32 => Some(TimestampEncoding::EpochDays),
            LogicalType::TimestampNs { tz: None } => Some(TimestampEncoding::CivilNanos),
            LogicalType::TimestampNs { tz: Some(_) } => Some(TimestampEncoding::EpochNanos),
            _ if !int_samples[c].is_empty() => {
                infer_column_timestamp_encoding_i64(&col_name, &int_samples[c])
            }
            _ if !flt_samples[c].is_empty() => {
                infer_column_timestamp_encoding_f64(&col_name, &flt_samples[c])
            }
            _ => None,
        };

        let is_time = matches!(
            logical_type,
            LogicalType::TimestampNs { .. } | LogicalType::Date32
        ) || inferred_timestamp.is_some();
        let frozen_by_default = is_time || has_symbol_column_hint(&col_name);

        columns.push(DuckDbColumnMeta {
            schema: ColumnSchema {
                index: c,
                name: col_name,
                raw_type,
                logical_type,
                role: ColumnRole::Regular,
                nullable,
                frozen_by_default,
                inferred_timestamp,
                stats: None,
            },
            type_info: ti,
        });
    }

    DuckDbObjectInfo {
        schema_name,
        name,
        kind,
        sql,
        row_count: AtomicUsize::new(row_count_val),
        row_count_exact: AtomicBool::new(row_count_exact),
        columns,
        broken_reason: None,
    }
}

fn query_exact_row_count(conn: &DuckDbConn, qualified: &str) -> QpeekResult<usize> {
    let mut res = conn.query(&format!("SELECT COUNT(*) FROM {qualified};"))?;
    let ti = res.column_type_info(0);
    if let Some(chunk) = res.fetch_chunk() {
        if !chunk.is_empty() {
            if let Some(v) = extract_i64(&chunk, 0, 0, ti) {
                return Ok(v.max(0) as usize);
            }
        }
    }
    Ok(0)
}

fn build_object_tree_node(path: &Path, obj: &DuckDbObjectInfo) -> TreeNode {
    if let Some(reason) = &obj.broken_reason {
        return TreeNode {
            id: format!("broken:{}:{}", path.display(), obj.internal_path()),
            name: obj.name.clone(),
            kind: TreeNodeKind::Broken {
                name: obj.name.clone(),
                reason: reason.clone(),
            },
            expandable: false,
            badge: Some("ERR".to_string()),
            children: None,
        };
    }

    let internal_path = obj.internal_path();
    let address = DatasetAddress::new(path, FileFormat::DuckDb, &internal_path);
    let ncols = obj.columns.len();
    let nrows = obj.current_row_count();
    let row_prefix = if obj.row_count_exact.load(Ordering::Relaxed) {
        ""
    } else {
        "≥"
    };
    let badge = match obj.kind {
        DuckDbObjectKind::Table => format!("[{row_prefix}{nrows}×{ncols}]"),
        DuckDbObjectKind::View => format!("VIEW [{row_prefix}{nrows}×{ncols}]"),
    };

    TreeNode {
        id: format!("node:{}:{}", path.display(), internal_path),
        name: obj.name.clone(),
        kind: TreeNodeKind::Dataset {
            address,
            shape: vec![nrows, ncols],
            dtype_summary: obj.kind.label().to_string(),
        },
        expandable: false,
        badge: Some(badge),
        children: None,
    }
}

fn build_root_overview_meta(address: &DatasetAddress, db: &CachedDuckDb) -> DatasetMeta {
    let cols = vec![
        simple_col(0, "schema", "VARCHAR", LogicalType::Utf8, true),
        simple_col(1, "name", "VARCHAR", LogicalType::Utf8, true),
        simple_col(2, "kind", "VARCHAR", LogicalType::Utf8, false),
        simple_col(3, "rows", "BIGINT", LogicalType::Int64, false),
        simple_col(4, "columns", "BIGINT", LogicalType::Int64, false),
        simple_col(5, "sql", "VARCHAR", LogicalType::Utf8, false),
    ];

    let table_cnt = db
        .objects
        .iter()
        .filter(|o| o.kind == DuckDbObjectKind::Table)
        .count();
    let view_cnt = db
        .objects
        .iter()
        .filter(|o| o.kind == DuckDbObjectKind::View)
        .count();

    DatasetMeta {
        address: address.clone(),
        file_stamp: db.stamp,
        row_count: db.objects.len(),
        col_count: cols.len(),
        raw_shape: vec![db.objects.len(), cols.len()],
        columns: cols,
        attributes: vec![
            KeyValueAttr {
                key: "duckdb.version".to_string(),
                dtype: "str".to_string(),
                value: db.duckdb_version.clone(),
            },
            KeyValueAttr {
                key: "database.schemas".to_string(),
                dtype: "int".to_string(),
                value: db.schema_count.to_string(),
            },
            KeyValueAttr {
                key: "database.tables".to_string(),
                dtype: "int".to_string(),
                value: table_cnt.to_string(),
            },
            KeyValueAttr {
                key: "database.views".to_string(),
                dtype: "int".to_string(),
                value: view_cnt.to_string(),
            },
        ],
        storage_summary: Some(db.storage_summary()),
        csv_info: None,
    }
}

fn build_root_overview_slice(req: &SliceRequest, db: &CachedDuckDb) -> TableSlice {
    let total_rows = db.objects.len();
    let start = req.row_offset.min(total_rows);
    let end = (start + req.row_limit).min(total_rows);
    let slice_objs = &db.objects[start..end];

    let col_indices: Vec<usize> = match &req.col_indices {
        Some(list) => list.iter().copied().filter(|&i| i < 6).collect(),
        None => (0..6).collect(),
    };

    let columns: Vec<ColumnData> = col_indices
        .iter()
        .map(|&ci| match ci {
            0 => ColumnData::Strings {
                values: slice_objs.iter().map(|o| o.schema_name.clone()).collect(),
                validity: None,
            },
            1 => ColumnData::Strings {
                values: slice_objs.iter().map(|o| o.name.clone()).collect(),
                validity: None,
            },
            2 => ColumnData::Strings {
                values: slice_objs
                    .iter()
                    .map(|o| o.kind.label().to_string())
                    .collect(),
                validity: None,
            },
            3 => ColumnData::Int64 {
                values: slice_objs
                    .iter()
                    .map(|o| o.current_row_count() as i64)
                    .collect(),
                validity: None,
            },
            4 => ColumnData::Int64 {
                values: slice_objs.iter().map(|o| o.columns.len() as i64).collect(),
                validity: None,
            },
            5 => ColumnData::Strings {
                values: slice_objs
                    .iter()
                    .map(|o| o.sql.split_whitespace().collect::<Vec<_>>().join(" "))
                    .collect(),
                validity: None,
            },
            _ => ColumnData::Nulls(slice_objs.len()),
        })
        .collect();

    TableSlice {
        address: req.address.clone(),
        file_stamp: db.stamp,
        row_offset: req.row_offset,
        row_count: slice_objs.len(),
        total_rows,
        col_indices,
        columns,
    }
}

fn simple_col(
    index: usize,
    name: &str,
    raw_type: &str,
    logical_type: LogicalType,
    frozen_by_default: bool,
) -> ColumnSchema {
    ColumnSchema {
        index,
        name: name.to_string(),
        raw_type: raw_type.to_string(),
        logical_type,
        role: ColumnRole::Regular,
        nullable: false,
        frozen_by_default,
        inferred_timestamp: None,
        stats: None,
    }
}

fn find_object<'a>(db: &'a CachedDuckDb, internal_path: &str) -> QpeekResult<&'a DuckDbObjectInfo> {
    db.objects
        .iter()
        .find(|o| o.internal_path() == internal_path)
        .ok_or_else(|| {
            QpeekError::engine("DuckDB", format!(
                "DuckDB object '{internal_path}' not found in catalog"
            ))
        })
}

fn encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b == b'/' || b == b'%' {
            out.push_str(&format!("%{b:02X}"));
        } else {
            out.push(b as char);
        }
    }
    out
}

// ============================================================================
// Column Builders & Native Chunk Vector Extractors
// ============================================================================

fn map_duckdb_logical_type(ti: DuckDbTypeInfo) -> LogicalType {
    match ti.type_id {
        DUCKDB_TYPE_BOOLEAN => LogicalType::Boolean,
        DUCKDB_TYPE_TINYINT
        | DUCKDB_TYPE_SMALLINT
        | DUCKDB_TYPE_INTEGER
        | DUCKDB_TYPE_BIGINT => LogicalType::Int64,
        DUCKDB_TYPE_UTINYINT
        | DUCKDB_TYPE_USMALLINT
        | DUCKDB_TYPE_UINTEGER
        | DUCKDB_TYPE_UBIGINT => LogicalType::UInt64,
        DUCKDB_TYPE_FLOAT => LogicalType::Float32,
        DUCKDB_TYPE_DOUBLE | DUCKDB_TYPE_DECIMAL => LogicalType::Float64,
        DUCKDB_TYPE_HUGEINT | DUCKDB_TYPE_UHUGEINT => LogicalType::Float64,
        DUCKDB_TYPE_DATE => LogicalType::Date32,
        DUCKDB_TYPE_TIMESTAMP
        | DUCKDB_TYPE_TIMESTAMP_S
        | DUCKDB_TYPE_TIMESTAMP_MS
        | DUCKDB_TYPE_TIMESTAMP_NS => LogicalType::TimestampNs { tz: None },
        DUCKDB_TYPE_TIMESTAMP_TZ | DUCKDB_TYPE_TIMESTAMP_TZ_NS => LogicalType::TimestampNs {
            tz: Some("UTC".to_string()),
        },
        DUCKDB_TYPE_BLOB => LogicalType::VarBytes,
        DUCKDB_TYPE_SQLNULL => LogicalType::Null,
        _ => LogicalType::Utf8,
    }
}

fn default_type_name(type_id: i32) -> &'static str {
    match type_id {
        DUCKDB_TYPE_BOOLEAN => "BOOLEAN",
        DUCKDB_TYPE_TINYINT => "TINYINT",
        DUCKDB_TYPE_SMALLINT => "SMALLINT",
        DUCKDB_TYPE_INTEGER => "INTEGER",
        DUCKDB_TYPE_BIGINT => "BIGINT",
        DUCKDB_TYPE_UTINYINT => "UTINYINT",
        DUCKDB_TYPE_USMALLINT => "USMALLINT",
        DUCKDB_TYPE_UINTEGER => "UINTEGER",
        DUCKDB_TYPE_UBIGINT => "UBIGINT",
        DUCKDB_TYPE_HUGEINT => "HUGEINT",
        DUCKDB_TYPE_UHUGEINT => "UHUGEINT",
        DUCKDB_TYPE_FLOAT => "FLOAT",
        DUCKDB_TYPE_DOUBLE => "DOUBLE",
        DUCKDB_TYPE_DECIMAL => "DECIMAL",
        DUCKDB_TYPE_DATE => "DATE",
        DUCKDB_TYPE_TIME => "TIME",
        DUCKDB_TYPE_TIME_NS => "TIME_NS",
        DUCKDB_TYPE_TIMESTAMP => "TIMESTAMP",
        DUCKDB_TYPE_TIMESTAMP_S => "TIMESTAMP_S",
        DUCKDB_TYPE_TIMESTAMP_MS => "TIMESTAMP_MS",
        DUCKDB_TYPE_TIMESTAMP_NS => "TIMESTAMP_NS",
        DUCKDB_TYPE_TIMESTAMP_TZ => "TIMESTAMPTZ",
        DUCKDB_TYPE_TIMESTAMP_TZ_NS => "TIMESTAMPTZ_NS",
        DUCKDB_TYPE_VARCHAR => "VARCHAR",
        DUCKDB_TYPE_BLOB => "BLOB",
        DUCKDB_TYPE_UUID => "UUID",
        _ => "ANY",
    }
}

fn empty_column_data(logical: &LogicalType) -> ColumnData {
    match logical {
        LogicalType::Boolean => ColumnData::Bool {
            values: Vec::new(),
            validity: None,
        },
        LogicalType::Int64 | LogicalType::Date32 | LogicalType::TimestampNs { .. } => {
            ColumnData::Int64 {
                values: Vec::new(),
                validity: None,
            }
        }
        LogicalType::UInt64 => ColumnData::UInt64 {
            values: Vec::new(),
            validity: None,
        },
        LogicalType::Float32 => ColumnData::Float32 {
            values: Vec::new(),
            validity: None,
        },
        LogicalType::Float64 => ColumnData::Float64 {
            values: Vec::new(),
            validity: None,
        },
        LogicalType::VarBytes | LogicalType::FixedBytes(_) => ColumnData::Bytes {
            values: Vec::new(),
            validity: None,
        },
        LogicalType::Null => ColumnData::Nulls(0),
        LogicalType::Utf8 | LogicalType::Unknown(_) => {
            CompactStringBuilder::with_capacity(0, 0).finish()
        }
    }
}

enum ColBuilder {
    Bool {
        values: Vec<bool>,
        validity: Vec<bool>,
        has_null: bool,
    },
    Int64 {
        ti: DuckDbTypeInfo,
        values: Vec<i64>,
        validity: Vec<bool>,
        has_null: bool,
    },
    UInt64 {
        ti: DuckDbTypeInfo,
        values: Vec<u64>,
        validity: Vec<bool>,
        has_null: bool,
    },
    Float32 {
        values: Vec<f32>,
        validity: Vec<bool>,
        has_null: bool,
    },
    Float64 {
        ti: DuckDbTypeInfo,
        values: Vec<f64>,
        validity: Vec<bool>,
        has_null: bool,
    },
    Bytes {
        values: Vec<Vec<u8>>,
        validity: Vec<bool>,
        has_null: bool,
    },
    Strings {
        ti: DuckDbTypeInfo,
        builder: CompactStringBuilder,
    },
    Nulls(usize),
}

impl ColBuilder {
    fn new(logical: &LogicalType, ti: DuckDbTypeInfo) -> Self {
        match logical {
            LogicalType::Boolean => Self::Bool {
                values: Vec::new(),
                validity: Vec::new(),
                has_null: false,
            },
            LogicalType::Int64 | LogicalType::Date32 | LogicalType::TimestampNs { .. } => {
                Self::Int64 {
                    ti,
                    values: Vec::new(),
                    validity: Vec::new(),
                    has_null: false,
                }
            }
            LogicalType::UInt64 => Self::UInt64 {
                ti,
                values: Vec::new(),
                validity: Vec::new(),
                has_null: false,
            },
            LogicalType::Float32 => Self::Float32 {
                values: Vec::new(),
                validity: Vec::new(),
                has_null: false,
            },
            LogicalType::Float64 => Self::Float64 {
                ti,
                values: Vec::new(),
                validity: Vec::new(),
                has_null: false,
            },
            LogicalType::VarBytes | LogicalType::FixedBytes(_) => Self::Bytes {
                values: Vec::new(),
                validity: Vec::new(),
                has_null: false,
            },
            LogicalType::Null => Self::Nulls(0),
            LogicalType::Utf8 | LogicalType::Unknown(_) => Self::Strings {
                ti,
                builder: CompactStringBuilder::with_capacity(512, 8192),
            },
        }
    }

    fn append_chunk(&mut self, chunk: &DuckDbChunk, col_pos: usize) {
        let n = chunk.len();
        let (data, validity_ptr) = chunk.vector_ptrs(col_pos);
        match self {
            Self::Nulls(count) => *count += n,

            Self::Bool {
                values,
                validity,
                has_null,
            } => {
                values.reserve(n);
                validity.reserve(n);
                for r in 0..n {
                    let ok = unsafe { row_is_valid(validity_ptr, r) };
                    validity.push(ok);
                    if ok && !data.is_null() {
                        values.push(unsafe { *(data as *const u8).add(r) != 0 });
                    } else {
                        *has_null = true;
                        values.push(false);
                    }
                }
            }

            Self::Int64 {
                ti,
                values,
                validity,
                has_null,
            } => {
                values.reserve(n);
                validity.reserve(n);
                for r in 0..n {
                    if let Some(v) = extract_i64(chunk, col_pos, r, *ti) {
                        validity.push(true);
                        values.push(v);
                    } else {
                        *has_null = true;
                        validity.push(false);
                        values.push(0);
                    }
                }
            }

            Self::UInt64 {
                ti,
                values,
                validity,
                has_null,
            } => {
                values.reserve(n);
                validity.reserve(n);
                for r in 0..n {
                    if let Some(v) = extract_u64(chunk, col_pos, r, *ti) {
                        validity.push(true);
                        values.push(v);
                    } else {
                        *has_null = true;
                        validity.push(false);
                        values.push(0);
                    }
                }
            }

            Self::Float32 {
                values,
                validity,
                has_null,
            } => {
                values.reserve(n);
                validity.reserve(n);
                for r in 0..n {
                    let ok = unsafe { row_is_valid(validity_ptr, r) };
                    validity.push(ok);
                    if ok && !data.is_null() {
                        values.push(unsafe { *(data as *const f32).add(r) });
                    } else {
                        *has_null = true;
                        values.push(f32::NAN);
                    }
                }
            }

            Self::Float64 {
                ti,
                values,
                validity,
                has_null,
            } => {
                values.reserve(n);
                validity.reserve(n);
                for r in 0..n {
                    if let Some(v) = extract_f64(chunk, col_pos, r, *ti) {
                        validity.push(true);
                        values.push(v);
                    } else {
                        *has_null = true;
                        validity.push(false);
                        values.push(f64::NAN);
                    }
                }
            }

            Self::Bytes {
                values,
                validity,
                has_null,
            } => {
                values.reserve(n);
                validity.reserve(n);
                for r in 0..n {
                    let ok = unsafe { row_is_valid(validity_ptr, r) };
                    validity.push(ok);
                    if ok && !data.is_null() {
                        let s = unsafe { &*(data as *const DuckDbStringT).add(r) };
                        values.push(unsafe { s.as_bytes().to_vec() });
                    } else {
                        *has_null = true;
                        values.push(Vec::new());
                    }
                }
            }

            Self::Strings { ti, builder } => {
                for r in 0..n {
                    let ok = unsafe { row_is_valid(validity_ptr, r) };
                    if !ok || data.is_null() {
                        builder.push_null();
                        continue;
                    }
                    match ti.type_id {
                        DUCKDB_TYPE_VARCHAR => {
                            let s = unsafe { &*(data as *const DuckDbStringT).add(r) };
                            let cow = String::from_utf8_lossy(unsafe { s.as_bytes() });
                            builder.push_str(&cow);
                        }
                        DUCKDB_TYPE_UUID => {
                            let h = unsafe { *(data as *const DuckDbHugeInt).add(r) };
                            let formatted = format_duckdb_uuid(h);
                            builder.push_str(&formatted);
                        }
                        DUCKDB_TYPE_TIME => {
                            let us = unsafe { *(data as *const i64).add(r) };
                            let formatted = format_duckdb_time_us(us);
                            builder.push_str(&formatted);
                        }
                        DUCKDB_TYPE_TIME_NS => {
                            let ns = unsafe { *(data as *const i64).add(r) };
                            let formatted = format_duckdb_time_ns(ns);
                            builder.push_str(&formatted);
                        }
                        _ => {
                            let s = unsafe { &*(data as *const DuckDbStringT).add(r) };
                            let cow = String::from_utf8_lossy(unsafe { s.as_bytes() });
                            builder.push_str(&cow);
                        }
                    }
                }
            }
        }
    }

    fn finish(self) -> ColumnData {
        match self {
            Self::Nulls(n) => ColumnData::Nulls(n),
            Self::Bool {
                values,
                validity,
                has_null,
            } => ColumnData::Bool {
                values,
                validity: has_null.then_some(validity),
            },
            Self::Int64 {
                values,
                validity,
                has_null,
                ..
            } => ColumnData::Int64 {
                values,
                validity: has_null.then_some(validity),
            },
            Self::UInt64 {
                values,
                validity,
                has_null,
                ..
            } => ColumnData::UInt64 {
                values,
                validity: has_null.then_some(validity),
            },
            Self::Float32 {
                values,
                validity,
                has_null,
            } => ColumnData::Float32 {
                values,
                validity: has_null.then_some(validity),
            },
            Self::Float64 {
                values,
                validity,
                has_null,
                ..
            } => ColumnData::Float64 {
                values,
                validity: has_null.then_some(validity),
            },
            Self::Bytes {
                values,
                validity,
                has_null,
            } => ColumnData::Bytes {
                values,
                validity: has_null.then_some(validity),
            },
            Self::Strings { builder, .. } => builder.finish(),
        }
    }
}

fn extract_string(chunk: &DuckDbChunk, col_pos: usize, row: usize) -> Option<String> {
    let (data, validity) = chunk.vector_ptrs(col_pos);
    if data.is_null() || !unsafe { row_is_valid(validity, row) } {
        return None;
    }
    let s = unsafe { &*(data as *const DuckDbStringT).add(row) };
    Some(String::from_utf8_lossy(unsafe { s.as_bytes() }).into_owned())
}

fn extract_i64(
    chunk: &DuckDbChunk,
    col_pos: usize,
    row: usize,
    ti: DuckDbTypeInfo,
) -> Option<i64> {
    let (data, validity) = chunk.vector_ptrs(col_pos);
    if data.is_null() || !unsafe { row_is_valid(validity, row) } {
        return None;
    }
    unsafe {
        match ti.type_id {
            DUCKDB_TYPE_TINYINT => Some(i64::from(*(data as *const i8).add(row))),
            DUCKDB_TYPE_SMALLINT => Some(i64::from(*(data as *const i16).add(row))),
            DUCKDB_TYPE_INTEGER | DUCKDB_TYPE_DATE => {
                Some(i64::from(*(data as *const i32).add(row)))
            }
            DUCKDB_TYPE_BIGINT => Some(*(data as *const i64).add(row)),
            DUCKDB_TYPE_UTINYINT => Some(i64::from(*(data as *const u8).add(row))),
            DUCKDB_TYPE_USMALLINT => Some(i64::from(*(data as *const u16).add(row))),
            DUCKDB_TYPE_UINTEGER => Some(i64::from(*(data as *const u32).add(row))),
            DUCKDB_TYPE_UBIGINT => Some((*(data as *const u64).add(row)) as i64),
            DUCKDB_TYPE_HUGEINT => Some((*(data as *const DuckDbHugeInt).add(row)).to_i128() as i64),
            DUCKDB_TYPE_TIMESTAMP | DUCKDB_TYPE_TIMESTAMP_TZ => {
                Some((*(data as *const i64).add(row)).saturating_mul(1_000))
            }
            DUCKDB_TYPE_TIMESTAMP_S => {
                Some((*(data as *const i64).add(row)).saturating_mul(1_000_000_000))
            }
            DUCKDB_TYPE_TIMESTAMP_MS => {
                Some((*(data as *const i64).add(row)).saturating_mul(1_000_000))
            }
            DUCKDB_TYPE_TIMESTAMP_NS | DUCKDB_TYPE_TIMESTAMP_TZ_NS => {
                Some(*(data as *const i64).add(row))
            }
            _ => None,
        }
    }
}

fn extract_u64(
    chunk: &DuckDbChunk,
    col_pos: usize,
    row: usize,
    ti: DuckDbTypeInfo,
) -> Option<u64> {
    let (data, validity) = chunk.vector_ptrs(col_pos);
    if data.is_null() || !unsafe { row_is_valid(validity, row) } {
        return None;
    }
    unsafe {
        match ti.type_id {
            DUCKDB_TYPE_UTINYINT => Some(u64::from(*(data as *const u8).add(row))),
            DUCKDB_TYPE_USMALLINT => Some(u64::from(*(data as *const u16).add(row))),
            DUCKDB_TYPE_UINTEGER => Some(u64::from(*(data as *const u32).add(row))),
            DUCKDB_TYPE_UBIGINT => Some(*(data as *const u64).add(row)),
            DUCKDB_TYPE_BIGINT => Some((*(data as *const i64).add(row)).max(0) as u64),
            _ => None,
        }
    }
}

fn extract_f64(
    chunk: &DuckDbChunk,
    col_pos: usize,
    row: usize,
    ti: DuckDbTypeInfo,
) -> Option<f64> {
    let (data, validity) = chunk.vector_ptrs(col_pos);
    if data.is_null() || !unsafe { row_is_valid(validity, row) } {
        return None;
    }
    unsafe {
        match ti.type_id {
            DUCKDB_TYPE_DOUBLE => Some(*(data as *const f64).add(row)),
            DUCKDB_TYPE_FLOAT => Some(f64::from(*(data as *const f32).add(row))),
            DUCKDB_TYPE_DECIMAL => Some(read_decimal_as_f64(
                data,
                row,
                ti.decimal_scale,
                ti.decimal_internal,
            )),
            DUCKDB_TYPE_TINYINT => Some(f64::from(*(data as *const i8).add(row))),
            DUCKDB_TYPE_SMALLINT => Some(f64::from(*(data as *const i16).add(row))),
            DUCKDB_TYPE_INTEGER | DUCKDB_TYPE_DATE => {
                Some(f64::from(*(data as *const i32).add(row)))
            }
            DUCKDB_TYPE_BIGINT => Some(*(data as *const i64).add(row) as f64),
            DUCKDB_TYPE_UTINYINT => Some(f64::from(*(data as *const u8).add(row))),
            DUCKDB_TYPE_USMALLINT => Some(f64::from(*(data as *const u16).add(row))),
            DUCKDB_TYPE_UINTEGER => Some(f64::from(*(data as *const u32).add(row))),
            DUCKDB_TYPE_UBIGINT => Some(*(data as *const u64).add(row) as f64),
            DUCKDB_TYPE_HUGEINT => Some((*(data as *const DuckDbHugeInt).add(row)).to_i128() as f64),
            DUCKDB_TYPE_UHUGEINT => {
                Some((*(data as *const DuckDbUHugeInt).add(row)).to_u128() as f64)
            }
            DUCKDB_TYPE_TIMESTAMP | DUCKDB_TYPE_TIMESTAMP_TZ => {
                Some((*(data as *const i64).add(row)).saturating_mul(1_000) as f64)
            }
            DUCKDB_TYPE_TIMESTAMP_S => {
                Some((*(data as *const i64).add(row)).saturating_mul(1_000_000_000) as f64)
            }
            DUCKDB_TYPE_TIMESTAMP_MS => {
                Some((*(data as *const i64).add(row)).saturating_mul(1_000_000) as f64)
            }
            DUCKDB_TYPE_TIMESTAMP_NS | DUCKDB_TYPE_TIMESTAMP_TZ_NS => {
                Some(*(data as *const i64).add(row) as f64)
            }
            DUCKDB_TYPE_BOOLEAN => Some(if *(data as *const u8).add(row) != 0 {
                1.0
            } else {
                0.0
            }),
            _ => None,
        }
    }
}

fn decompress_to_temp_file(path: &Path, comp: CompressionKind) -> QpeekResult<OwnedTempDb> {
    let file = open_shared_readonly(path)?;
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let temp_path = std::env::temp_dir().join(format!("qpeek_duckdb_{pid}_{seq}.duckdb"));
    let mut out = std::fs::File::create(&temp_path).map_err(|e| QpeekError::io(&temp_path, e))?;

    let mut copy_res: std::io::Result<u64> = match comp {
        CompressionKind::Gzip => {
            let mut dec = flate2::read::MultiGzDecoder::new(file);
            std::io::copy(&mut dec, &mut out)
        }
        CompressionKind::Zstd => {
            let mut dec = zstd::stream::read::Decoder::new(file)
                .map_err(|e| QpeekError::io(path, e))?;
            std::io::copy(&mut dec, &mut out)
        }
        CompressionKind::None => Ok(0),
    };
    if copy_res.is_ok() {
        copy_res = out.flush().map(|()| 0);
    }
    drop(out);

    if let Err(err) = copy_res {
        let _ = std::fs::remove_file(&temp_path);
        return Err(QpeekError::io(path, err));
    }

    Ok(OwnedTempDb { path: temp_path })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qpeek_core::{detect_supported_file, sniff_db_magic, CellRef, DbMagicKind, TimestampEncoding};

    #[test]
    fn reads_multi_schema_duckdb_tables_views_rich_types_zero_hold_and_streaming_charts() {
        if !is_duckdb_plugin_available() {
            if std::env::var("QPEEK_REQUIRE_DUCKDB_TESTS").is_ok() {
                panic!(
                    "DuckDB plugin DLL required by QPEEK_REQUIRE_DUCKDB_TESTS but not found; status = {:?}",
                    duckdb_plugin_status()
                );
            }
            let dir = tempfile::tempdir().unwrap();
            let dummy = dir.path().join("missing_plugin.duckdb");
            std::fs::write(&dummy, b"01234567DUCK").unwrap();
            let err = DuckDbEngine::new().inspect_file_tree(&dummy).unwrap_err();
            assert!(err.to_string().contains("plugins\\duckdb.dll") || err.to_string().contains("duckdb.dll"));
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("quant_analytics.db");

        // Build a real DuckDB v2.0 database with multiple schemas, tables, views, exotic types, and 6,000 OHLCV bars!
        {
            let conn = DuckDbConn::open_readwrite_for_test(&db_path).unwrap();
            conn.query(
                "CREATE TABLE bars (
                    ts BIGINT,
                    symbol VARCHAR,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    volume BIGINT,
                    px_dec DECIMAL(12, 4),
                    trade_date DATE,
                    tags VARCHAR[],
                    meta STRUCT(venue VARCHAR, lot INTEGER)
                );",
            )
            .unwrap();
            conn.query(
                "INSERT INTO bars
                 SELECT
                    1700000000000 + i * 60000,
                    'IF2612',
                    3500.0 + i * 0.5,
                    3504.0 + i * 0.5,
                    3498.0 + i * 0.5,
                    3501.5 + i * 0.5,
                    100 + i,
                    CAST(3501.2500 + (i % 10) * 0.125 AS DECIMAL(12,4)),
                    DATE '2026-12-08',
                    ['CFFEX', 'IDX'],
                    {'venue': 'CFFEX', 'lot': 300}
                 FROM range(0, 6000) t(i);",
            )
            .unwrap();
            conn.query(
                "CREATE VIEW recent_bars AS
                 SELECT ts, symbol, close, px_dec
                 FROM bars
                 ORDER BY ts DESC
                 LIMIT 10;",
            )
            .unwrap();
            conn.query("CREATE SCHEMA analytics;").unwrap();
            conn.query(
                "CREATE TABLE analytics.signals (
                    created_at TIMESTAMP,
                    ticker VARCHAR,
                    alpha DOUBLE,
                    active BOOLEAN
                );",
            )
            .unwrap();
            conn.query(
                "INSERT INTO analytics.signals VALUES
                 (TIMESTAMP '2026-12-08 09:30:00', 'IC2612', 0.85, true),
                 (TIMESTAMP '2026-12-08 09:31:00', 'IM2612', -0.42, false);",
            )
            .unwrap();
        }

        // 1. Magic sniffer routes `.db` to FileFormat::DuckDb automatically!
        assert_eq!(sniff_db_magic(&db_path), Some(DbMagicKind::DuckDb));
        assert_eq!(
            detect_supported_file(&db_path).unwrap().format,
            FileFormat::DuckDb
        );

        let engine = DuckDbEngine::new();
        let (_stamp, tree) = engine.inspect_file_tree(&db_path).unwrap();
        // Two schemas: `main` (bars + recent_bars) and `analytics` (signals)
        assert_eq!(tree.len(), 2);
        assert_eq!(tree[0].name, "main");
        assert_eq!(tree[0].children.as_ref().unwrap().len(), 2);
        assert_eq!(tree[1].name, "analytics");
        assert_eq!(tree[1].children.as_ref().unwrap().len(), 1);

        // 2. Root overview table `/`
        let root_addr = DatasetAddress::new(&db_path, FileFormat::DuckDb, "/");
        let root_meta = engine.inspect_dataset_meta(&root_addr).unwrap();
        assert_eq!(root_meta.row_count, 3);
        let root_slice = engine
            .read_table_slice(&SliceRequest {
                address: root_addr,
                row_offset: 0,
                row_limit: 10,
                col_indices: None,
            })
            .unwrap();
        assert_eq!(root_slice.row_count, 3);
        assert_eq!(root_slice.columns[0].cell_at(0), CellRef::Str("main"));
        assert_eq!(root_slice.columns[1].cell_at(0), CellRef::Str("bars"));
        assert_eq!(root_slice.columns[3].cell_at(0), CellRef::Int64(6000));

        // 3. Base table metadata + DECIMAL + DATE + LIST/STRUCT VARCHAR cast + timestamp inference
        let bars_addr = DatasetAddress::new(&db_path, FileFormat::DuckDb, "/table/main/bars");
        let bars_meta = engine.inspect_dataset_meta(&bars_addr).unwrap();
        assert_eq!(bars_meta.row_count, 6000);
        assert_eq!(
            bars_meta.columns[0].inferred_timestamp,
            Some(TimestampEncoding::EpochMillis)
        );
        assert!(bars_meta.columns[1].frozen_by_default);
        assert_eq!(bars_meta.columns[8].logical_type, LogicalType::Date32);

        let slice = engine
            .read_table_slice(&SliceRequest {
                address: bars_addr.clone(),
                row_offset: 500,
                row_limit: 4,
                col_indices: Some(vec![1, 5, 7, 9, 10]),
            })
            .unwrap();
        assert_eq!(slice.row_count, 4);
        assert_eq!(slice.columns[0].cell_at(0), CellRef::Str("IF2612"));
        assert_eq!(slice.columns[1].cell_at(0), CellRef::Float64(3751.5));
        assert_eq!(slice.columns[2].cell_at(0), CellRef::Float64(3501.25));
        match slice.columns[3].cell_at(0) {
            CellRef::Str(s) => assert!(s.contains("CFFEX"), "list cast: {s}"),
            other => panic!("expected formatted list string, got {other:?}"),
        }
        match slice.columns[4].cell_at(0) {
            CellRef::Str(s) => assert!(s.contains("300"), "struct cast: {s}"),
            other => panic!("expected formatted struct string, got {other:?}"),
        }

        // 4. View reading (`/view/main/recent_bars`)
        let view_addr = DatasetAddress::new(&db_path, FileFormat::DuckDb, "/view/main/recent_bars");
        let view_meta = engine.inspect_dataset_meta(&view_addr).unwrap();
        assert_eq!(view_meta.row_count, 10);
        let view_slice = engine
            .read_table_slice(&SliceRequest {
                address: view_addr,
                row_offset: 0,
                row_limit: 5,
                col_indices: None,
            })
            .unwrap();
        assert_eq!(view_slice.row_count, 5);
        assert_eq!(view_slice.columns[1].cell_at(0), CellRef::Str("IF2612"));

        // 5. Secondary schema table (`/table/analytics/signals`) with native TIMESTAMP & BOOLEAN
        let sig_addr =
            DatasetAddress::new(&db_path, FileFormat::DuckDb, "/table/analytics/signals");
        let sig_meta = engine.inspect_dataset_meta(&sig_addr).unwrap();
        assert_eq!(sig_meta.row_count, 2);
        assert!(matches!(
            sig_meta.columns[0].logical_type,
            LogicalType::TimestampNs { .. }
        ));
        let sig_slice = engine
            .read_table_slice(&SliceRequest {
                address: sig_addr,
                row_offset: 0,
                row_limit: 5,
                col_indices: None,
            })
            .unwrap();
        assert_eq!(sig_slice.columns[1].cell_at(0), CellRef::Str("IC2612"));
        assert_eq!(sig_slice.columns[3].cell_at(0), CellRef::Bool(true));
        assert_eq!(sig_slice.columns[3].cell_at(1), CellRef::Bool(false));

        // 6. Streaming OHLCV chart downsampling above 5,000 rows
        let candles = engine
            .read_chart_series(&ChartSeriesRequest {
                address: bars_addr.clone(),
                row_start: 0,
                row_end: None,
                target_buckets: 120,
                kind: ChartSeriesKind::Candlestick {
                    time_col: Some(0),
                    open_col: 2,
                    high_col: 3,
                    low_col: 4,
                    close_col: 5,
                    volume_col: Some(6),
                },
            })
            .unwrap();
        match candles {
            ChartDataResult::Candles {
                total_rows_scanned,
                downsampled,
                bars,
                ..
            } => {
                assert_eq!(total_rows_scanned, 6000);
                assert!(downsampled);
                assert_eq!(bars.len(), 120);
            }
            _ => panic!("expected candles"),
        }

        // 7. Zero-Hold Handle check: external RW writer appends a row cleanly with zero lock error!
        {
            let writer = DuckDbConn::open_readwrite_for_test(&db_path).unwrap();
            writer
                .query(
                    "INSERT INTO bars VALUES (1700500000000, 'IF2612', 4000, 4010, 3990, 4005, 999, 4005.0000, DATE '2026-12-08', ['CFFEX'], {'venue':'CFFEX','lot':300});",
                )
                .unwrap();
        }
        engine.invalidate_cache(Some(&db_path));
        let bars_meta_after = engine.inspect_dataset_meta(&bars_addr).unwrap();
        assert_eq!(bars_meta_after.row_count, 6001);
    }

    #[test]
    fn reads_compressed_duckdb_gz() {
        if !is_duckdb_plugin_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let raw_db = dir.path().join("inner.duckdb");
        {
            let conn = DuckDbConn::open_readwrite_for_test(&raw_db).unwrap();
            conn.query("CREATE TABLE quotes (id INTEGER, px DOUBLE);").unwrap();
            conn.query("INSERT INTO quotes VALUES (1, 101.5), (2, 102.25);")
                .unwrap();
        }

        let gz_db = dir.path().join("archive.duckdb.gz");
        {
            let bytes = std::fs::read(&raw_db).unwrap();
            let f = std::fs::File::create(&gz_db).unwrap();
            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            enc.write_all(&bytes).unwrap();
            enc.finish().unwrap();
        }

        let engine = DuckDbEngine::new();
        let (_stamp, tree) = engine.inspect_file_tree(&gz_db).unwrap();
        assert_eq!(tree.len(), 1);
        assert_eq!(tree[0].name, "quotes");
        assert_eq!(tree[0].badge.as_deref(), Some("[2×2]"));
    }
}
