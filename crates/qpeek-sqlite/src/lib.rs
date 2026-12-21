pub mod ffi;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use qpeek_core::{
    detect_supported_file_fast, global_cache_record, global_cache_remove, global_cache_touch,
    has_symbol_column_hint, infer_column_timestamp_encoding_f64,
    infer_column_timestamp_encoding_i64, is_network_path, read_decoded_stream_unlocked,
    sniff_db_magic, ChartDataResult, ChartSeriesKind, ChartSeriesRequest, ColumnData, ColumnRole,
    ColumnSchema, CompactStringBuilder, CompressionKind, DataSource, DatasetAddress, DatasetMeta,
    DbMagicKind, FileFormat, FileStamp, KeyValueAttr, LogicalType, OhlcvBar, QpeekError,
    QpeekResult, SliceRequest, SqliteKeyConfig, StreamingLineDownsampler,
    StreamingOhlcvDownsampler, TableSlice, TimestampEncoding, TreeNode, TreeNodeKind,
    DEFAULT_MAX_DECOMPRESSED_BYTES,
};

use crate::ffi::{
    quote_ident, sqlite_lib_version, ResolvedCipherProfile, SqliteConn, SqliteVal, SQLITE_BLOB,
    SQLITE_FLOAT, SQLITE_INTEGER, SQLITE_NULL, SQLITE_TEXT,
};

const MAX_CACHED_SQLITE_ENTRIES: usize = 16;
/// Soft byte cap (256 MiB) across cached decompressed `.sqlite.gz`/`.db.zst` buffers & metadata.
const MAX_CACHED_SQLITE_BYTES: usize = 256 * 1024 * 1024;
const SAMPLE_ROWS_FOR_META: usize = 32;
const LARGE_LOCAL_SQLITE_DEFER_BYTES: u64 = 128 * 1024 * 1024;
const SQLITE_CONN_LEASE_TTL: Duration = Duration::from_millis(250);
const MAX_LEASED_CONNS_PER_PATH: usize = 2;

struct SqliteLeasePool {
    state: Mutex<HashMap<PathBuf, Vec<(SqliteConn, FileStamp, Instant)>>>,
    cv: Condvar,
    lease_gen: AtomicU64,
}

fn sqlite_lease_pool() -> &'static Arc<SqliteLeasePool> {
    static POOL: OnceLock<Arc<SqliteLeasePool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool = Arc::new(SqliteLeasePool {
            state: Mutex::new(HashMap::new()),
            cv: Condvar::new(),
            lease_gen: AtomicU64::new(0),
        });
        let bg = pool.clone();
        let _ = std::thread::Builder::new()
            .name("qpeek-sqlite-lease".to_string())
            .spawn(move || {
                let mut guard = bg.state.lock().unwrap();
                loop {
                    if guard.is_empty() {
                        // Zero idle CPU when no 250ms SQLite connection leases are active
                        guard = bg.cv.wait(guard).unwrap();
                    } else {
                        let (g, _) = bg
                            .cv
                            .wait_timeout(guard, Duration::from_millis(100))
                            .unwrap();
                        guard = g;
                        let now = Instant::now();
                        let mut expired = Vec::new();
                        guard.retain(|_, list| {
                            let mut i = 0;
                            while i < list.len() {
                                if now.saturating_duration_since(list[i].2) >= SQLITE_CONN_LEASE_TTL
                                {
                                    expired.push(list.swap_remove(i).0);
                                } else {
                                    i += 1;
                                }
                            }
                            !list.is_empty()
                        });
                        if !expired.is_empty() {
                            drop(guard);
                            drop(expired);
                            guard = bg.state.lock().unwrap();
                        }
                    }
                }
            });
        pool
    })
}

fn should_use_sqlite_conn_lease(path: &Path, has_cipher_profile: bool) -> bool {
    if is_network_path(path) {
        return true;
    }
    if !has_cipher_profile {
        return false;
    }
    // Never hold even a 250ms connection inside OS temp dir so `TempDir::drop` in tests
    // never races `RemoveDirectoryW` against SQLite's non-FILE_SHARE_DELETE win32 VFS.
    !path.starts_with(std::env::temp_dir())
}

fn evict_sqlite_conn_leases(path: Option<&Path>) {
    let pool = sqlite_lease_pool();
    let evicted: Vec<SqliteConn> = {
        let mut guard = pool.state.lock().unwrap();
        pool.lease_gen.fetch_add(1, Ordering::AcqRel);
        match path {
            Some(p) => guard
                .remove(p)
                .unwrap_or_default()
                .into_iter()
                .map(|(c, _, _)| c)
                .collect(),
            None => guard
                .drain()
                .flat_map(|(_, v)| v.into_iter().map(|(c, _, _)| c))
                .collect(),
        }
    };
    drop(evicted);
}

fn evict_sqlite_conn_leases_prefix(dir_prefix: &Path) {
    let pool = sqlite_lease_pool();
    let mut evicted = Vec::new();
    {
        let mut guard = pool.state.lock().unwrap();
        pool.lease_gen.fetch_add(1, Ordering::AcqRel);
        let keys: Vec<PathBuf> = guard
            .keys()
            .filter(|k| k.starts_with(dir_prefix))
            .cloned()
            .collect();
        for k in keys {
            if let Some(list) = guard.remove(&k) {
                evicted.extend(list.into_iter().map(|(c, _, _)| c));
            }
        }
    }
    drop(evicted);
}

struct LeasedSqliteConn {
    conn: Option<SqliteConn>,
    return_to_pool: Option<(PathBuf, FileStamp, u64)>,
}

impl std::ops::Deref for LeasedSqliteConn {
    type Target = SqliteConn;
    fn deref(&self) -> &Self::Target {
        self.conn.as_ref().expect("active SqliteConn")
    }
}

impl Drop for LeasedSqliteConn {
    fn drop(&mut self) {
        let Some(conn) = self.conn.take() else {
            return;
        };
        let Some((path, stamp, gen)) = self.return_to_pool.take() else {
            drop(conn);
            return;
        };
        let pool = sqlite_lease_pool();
        let mut guard = pool.state.lock().unwrap();
        if pool.lease_gen.load(Ordering::Acquire) != gen {
            drop(guard);
            drop(conn);
            return;
        }
        let was_empty = guard.is_empty();
        let entry = guard.entry(path).or_default();
        if entry.len() < MAX_LEASED_CONNS_PER_PATH {
            entry.push((conn, stamp, Instant::now()));
            if was_empty {
                pool.cv.notify_one();
            }
        } else {
            drop(guard);
            drop(conn);
        }
    }
}

/// Returns a concise runtime banner badge for `--check-runtime` and About dialog.
pub fn sqlite_runtime_badge() -> String {
    format!("SQLite {} (sqlite3mc)", sqlite_lib_version())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SqliteObjectKind {
    Table,
    View,
}

impl SqliteObjectKind {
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

#[derive(Debug)]
struct SqliteObjectInfo {
    name: String,
    kind: SqliteObjectKind,
    sql: String,
    row_count: AtomicUsize,
    row_count_exact: AtomicBool,
    columns: Vec<ColumnSchema>,
    has_rowid: bool,
    min_rowid: Option<i64>,
    max_rowid: Option<i64>,
    contiguous_rowid: AtomicBool,
    error: Option<String>,
}

impl SqliteObjectInfo {
    #[inline]
    fn current_row_count(&self) -> usize {
        self.row_count.load(Ordering::Relaxed)
    }

    fn ensure_exact_row_count(
        &self,
        db: &CachedSqliteDb,
        path: &Path,
        profile: Option<&ResolvedCipherProfile>,
    ) -> usize {
        if self.row_count_exact.load(Ordering::Acquire) {
            return self.row_count.load(Ordering::Relaxed);
        }
        if let Ok(conn) = db.open_conn(path, profile) {
            let qname = quote_ident(&self.name);
            if let Ok(Some(n)) = conn.query_scalar_i64(&format!("SELECT COUNT(*) FROM {qname};")) {
                let exact = n.max(0) as usize;
                let is_contig = matches!(
                    (self.min_rowid, self.max_rowid),
                    (Some(1), Some(mx)) if mx >= 0 && mx as usize == exact
                );
                self.row_count.store(exact, Ordering::Relaxed);
                self.contiguous_rowid.store(is_contig, Ordering::Relaxed);
                self.row_count_exact.store(true, Ordering::Release);
                return exact;
            }
        }
        self.row_count.load(Ordering::Relaxed)
    }
}

struct CachedSqliteDb {
    stamp: FileStamp,
    compression: CompressionKind,
    decompressed_bytes: Option<Arc<Vec<u8>>>,
    cipher_label: String,
    page_size: Option<i64>,
    journal_mode: Option<String>,
    objects: Vec<SqliteObjectInfo>,
}

impl CachedSqliteDb {
    fn approx_ram_bytes(&self) -> usize {
        self.decompressed_bytes
            .as_ref()
            .map_or(0, |b| b.len())
            .saturating_add(self.objects.len() * 512 + 2048)
    }

    fn open_conn(
        &self,
        path: &Path,
        profile: Option<&ResolvedCipherProfile>,
    ) -> QpeekResult<LeasedSqliteConn> {
        match &self.decompressed_bytes {
            Some(bytes) => {
                let conn = SqliteConn::open_memory_readonly(bytes.as_slice(), path, profile)?;
                Ok(LeasedSqliteConn {
                    conn: Some(conn),
                    return_to_pool: None,
                })
            }
            None => {
                let use_lease = should_use_sqlite_conn_lease(path, profile.is_some());
                let pool_gen = if use_lease {
                    let pool = sqlite_lease_pool();
                    let mut stale = Vec::new();
                    let (reused, gen) = {
                        let mut guard = pool.state.lock().unwrap();
                        let gen = pool.lease_gen.load(Ordering::Acquire);
                        let mut found = None;
                        if let Some(list) = guard.get_mut(path) {
                            while let Some((c, st, ts)) = list.pop() {
                                if st == self.stamp
                                    && ts.elapsed() < SQLITE_CONN_LEASE_TTL
                                {
                                    found = Some(c);
                                    break;
                                } else {
                                    stale.push(c);
                                }
                            }
                            if list.is_empty() {
                                guard.remove(path);
                            }
                        }
                        (found, gen)
                    };
                    drop(stale);
                    if let Some(conn) = reused {
                        return Ok(LeasedSqliteConn {
                            conn: Some(conn),
                            return_to_pool: Some((path.to_path_buf(), self.stamp, gen)),
                        });
                    }
                    Some(gen)
                } else {
                    None
                };
                let conn = SqliteConn::open_readonly(path, profile)?;
                Ok(LeasedSqliteConn {
                    conn: Some(conn),
                    return_to_pool: pool_gen.map(|gen| (path.to_path_buf(), self.stamp, gen)),
                })
            }
        }
    }
}

/// Pure-C statically linked SQLite3 + SQLite3MultipleCiphers engine.
///
/// - Supports `.sqlite`, `.sqlite3`, `.db3`, `.s3db`, `.sl3`, `.sqlitedb`, `.db` (+ `.gz` / `.zst`).
/// - Supports **Plaintext** and **Multi-Cipher Encrypted** databases (`SQLCipher v1-v4`,
///   `ChaCha20 / sqleet`, `wxSQLite3 AES-256 / AES-128`, `RC4`, `Ascon-128`) with zero OpenSSL.
/// - Strictly obeys **Zero-Hold Handle**: every operation opens `?mode=ro` (`query_only=ON`),
///   reads the requested metadata/slice/stream, and immediately closes the connection on drop.
pub struct SqliteEngine {
    /// Validated in-memory decryption keys (never persisted to disk; preserved across F5 reload).
    keys: Mutex<HashMap<PathBuf, ResolvedCipherProfile>>,
    /// Lightweight table/view catalog & schema cache keyed by file path and validated against `FileStamp`.
    cache: Mutex<HashMap<PathBuf, Arc<CachedSqliteDb>>>,
    lru: Mutex<Vec<PathBuf>>,
}

impl Default for SqliteEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SqliteEngine {
    pub fn new() -> Self {
        Self {
            keys: Mutex::new(HashMap::new()),
            cache: Mutex::new(HashMap::new()),
            lru: Mutex::new(Vec::new()),
        }
    }

    fn current_profile(&self, path: &Path) -> Option<ResolvedCipherProfile> {
        self.keys.lock().unwrap().get(path).cloned()
    }

    fn load_or_refresh(&self, path: &Path) -> QpeekResult<Arc<CachedSqliteDb>> {
        let current_stamp = FileStamp::capture(path)?;
        let profile = self.current_profile(path);

        {
            let guard = self.cache.lock().unwrap();
            if let Some(cached) = guard.get(path) {
                if cached.stamp == current_stamp {
                    let mut lru = self.lru.lock().unwrap();
                    lru.retain(|p| p != path);
                    lru.push(path.to_path_buf());
                    global_cache_touch(FileFormat::Sqlite, path);
                    return Ok(cached.clone());
                }
            }
        }
        evict_sqlite_conn_leases(Some(path));

        let built = Arc::new(inspect_database_unlocked(
            path,
            current_stamp,
            profile.as_ref(),
        )?);
        self.put_cache(path.to_path_buf(), built.clone());
        Ok(built)
    }

    fn put_cache(&self, key: PathBuf, value: Arc<CachedSqliteDb>) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        lru.retain(|k| k != &key);
        cache.remove(&key);

        let incoming = value.approx_ram_bytes();
        let mut total_bytes: usize = cache.values().map(|v| v.approx_ram_bytes()).sum();
        while !lru.is_empty()
            && (lru.len() >= MAX_CACHED_SQLITE_ENTRIES
                || total_bytes.saturating_add(incoming) > MAX_CACHED_SQLITE_BYTES)
        {
            let evict = lru.remove(0);
            if let Some(old) = cache.remove(&evict) {
                total_bytes = total_bytes.saturating_sub(old.approx_ram_bytes());
                global_cache_remove(FileFormat::Sqlite, Some(&evict));
                evict_sqlite_conn_leases(Some(&evict));
            }
        }
        global_cache_record(FileFormat::Sqlite, &key, incoming);
        lru.push(key.clone());
        cache.insert(key, value);
    }
}

fn escape_path_seg(name: &str) -> String {
    name.replace('~', "~0").replace('/', "~1")
}

fn unescape_path_seg(seg: &str) -> String {
    seg.replace("~1", "/").replace("~0", "~")
}

fn decompress_outer_if_needed(
    path: &Path,
    _stamp: FileStamp,
) -> QpeekResult<(CompressionKind, Option<Arc<Vec<u8>>>)> {
    let comp = detect_supported_file_fast(path)
        .map(|d| d.compression)
        .unwrap_or(CompressionKind::None);

    match comp {
        CompressionKind::None => Ok((CompressionKind::None, None)),
        CompressionKind::Gzip => {
            let (_st, out) =
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                    Ok(flate2::bufread::MultiGzDecoder::new(reader))
                })?;
            Ok((comp, Some(Arc::new(out))))
        }
        CompressionKind::Zstd => {
            let (_st, out) =
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                    zstd::stream::read::Decoder::with_buffer(reader)
                        .map_err(|e| QpeekError::engine("SQLite", format!("zstd decode error: {e}")))
                })?;
            Ok((comp, Some(Arc::new(out))))
        }
    }
}

fn check_magic_bytes_slice(head: &[u8], total_len: usize) -> DbMagicKind {
    if total_len == 0 {
        return DbMagicKind::Empty;
    }
    if head.len() >= 16 && &head[..16] == b"SQLite format 3\0" {
        return DbMagicKind::SqlitePlain;
    }
    if head.len() >= 12 && &head[8..12] == b"DUCK" {
        return DbMagicKind::DuckDb;
    }
    DbMagicKind::UnknownOrEncrypted
}

fn inspect_database_unlocked(
    path: &Path,
    stamp: FileStamp,
    profile: Option<&ResolvedCipherProfile>,
) -> QpeekResult<CachedSqliteDb> {
    let inspect_gen = sqlite_lease_pool().lease_gen.load(Ordering::Acquire);
    let (compression, decompressed_bytes) = decompress_outer_if_needed(path, stamp)?;

    let magic = match &decompressed_bytes {
        Some(bytes) => check_magic_bytes_slice(&bytes[..bytes.len().min(16)], bytes.len()),
        None => sniff_db_magic(path).unwrap_or(DbMagicKind::UnknownOrEncrypted),
    };

    if magic == DbMagicKind::DuckDb {
        return Err(QpeekError::engine(
            "SQLite",
            "This .db file is a DuckDB database (magic 'DUCK'). DuckDB support via plugins\\duckdb.dll is planned for Step 5.",
        ));
    }

    if magic == DbMagicKind::UnknownOrEncrypted && profile.is_none() {
        return Err(QpeekError::EncryptedDatabase(path.to_path_buf()));
    }

    // Open read-only connection, inspect catalog & table schemas, and DROP immediately!
    let conn = match &decompressed_bytes {
        Some(bytes) => SqliteConn::open_memory_readonly(bytes.as_slice(), path, profile)?,
        None => SqliteConn::open_readonly(path, profile)?,
    };

    let page_size = conn.query_scalar_i64("PRAGMA page_size;").ok().flatten();
    let journal_mode = conn
        .query_scalar_string("PRAGMA journal_mode;")
        .ok()
        .flatten();

    let mut raw_entries: Vec<(String, SqliteObjectKind, String)> = Vec::new();
    {
        let mut stmt = conn.prepare(
            "SELECT name, type, COALESCE(sql, '') FROM sqlite_master \
             WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' \
             ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END, LOWER(name)",
        )?;
        while stmt.step()? {
            let name = match stmt.value(0) {
                SqliteVal::Text(s) => s,
                _ => continue,
            };
            let kind = match stmt.value(1) {
                SqliteVal::Text(ref s) if s.eq_ignore_ascii_case("view") => SqliteObjectKind::View,
                _ => SqliteObjectKind::Table,
            };
            let sql = match stmt.value(2) {
                SqliteVal::Text(s) => s,
                _ => String::new(),
            };
            raw_entries.push((name, kind, sql));
        }
    }

    let defer_heavy_counts = decompressed_bytes.is_none()
        && (is_network_path(path) || stamp.size_bytes > LARGE_LOCAL_SQLITE_DEFER_BYTES);

    let mut objects = Vec::with_capacity(raw_entries.len());
    for (name, kind, sql) in raw_entries {
        let info = inspect_single_object(&conn, &name, kind, sql, defer_heavy_counts);
        objects.push(info);
    }

    if should_use_sqlite_conn_lease(path, profile.is_some()) && decompressed_bytes.is_none() {
        drop(LeasedSqliteConn {
            conn: Some(conn),
            return_to_pool: Some((path.to_path_buf(), stamp, inspect_gen)),
        });
    } else {
        drop(conn); // Zero-Hold Handle!
    }

    let cipher_label = match profile {
        Some(p) => p.display_label.to_string(),
        None => "Plaintext".to_string(),
    };

    Ok(CachedSqliteDb {
        stamp,
        compression,
        decompressed_bytes,
        cipher_label,
        page_size,
        journal_mode,
        objects,
    })
}

fn map_declared_sqlite_type(decl: &str) -> (LogicalType, Option<TimestampEncoding>) {
    let up = decl.trim().to_ascii_uppercase();
    if up.is_empty() {
        return (LogicalType::Utf8, None);
    }
    if up.contains("BOOL") {
        return (LogicalType::Boolean, None);
    }
    if up.contains("INT") {
        return (LogicalType::Int64, None);
    }
    if up.contains("REAL") || up.contains("FLOA") || up.contains("DOUB") {
        return (LogicalType::Float64, None);
    }
    if up.contains("BLOB") || up.contains("BINARY") || up.contains("BYTE") {
        return (LogicalType::VarBytes, None);
    }
    if up.contains("CHAR") || up.contains("CLOB") || up.contains("TEXT") || up.contains("STR") {
        return (LogicalType::Utf8, None);
    }
    if up.contains("NUM") || up.contains("DEC") {
        return (LogicalType::Float64, None);
    }
    (LogicalType::Utf8, None)
}

fn inspect_single_object(
    conn: &SqliteConn,
    name: &str,
    kind: SqliteObjectKind,
    sql: String,
    defer_heavy_counts: bool,
) -> SqliteObjectInfo {
    let qname = quote_ident(name);

    // 1. Read column schema from `PRAGMA table_info(...)`
    let mut raw_cols: Vec<(String, String, bool, usize)> = Vec::new();
    match conn.prepare(&format!("PRAGMA table_info({qname});")) {
        Ok(mut stmt) => {
            while let Ok(true) = stmt.step() {
                let col_name = match stmt.value(1) {
                    SqliteVal::Text(s) => s,
                    _ => format!("col_{}", raw_cols.len()),
                };
                let col_type = match stmt.value(2) {
                    SqliteVal::Text(s) => s,
                    _ => String::new(),
                };
                let not_null = matches!(stmt.value(3), SqliteVal::Int64(v) if v != 0);
                let pk = match stmt.value(5) {
                    SqliteVal::Int64(v) if v > 0 => v as usize,
                    _ => 0,
                };
                raw_cols.push((col_name, col_type, not_null, pk));
            }
        }
        Err(e) => {
            return SqliteObjectInfo {
                name: name.to_string(),
                kind,
                sql,
                row_count: AtomicUsize::new(0),
                row_count_exact: AtomicBool::new(true),
                columns: Vec::new(),
                has_rowid: false,
                min_rowid: None,
                max_rowid: None,
                contiguous_rowid: AtomicBool::new(false),
                error: Some(e.to_string()),
            };
        }
    }

    // 2. Probe B-tree `rowid` bounds in true O(log N) via scalar subqueries (2 leaf pages!)
    //    to detect `WITHOUT ROWID`, `contiguous_rowid`, and avoid multi-GB full-table scans over SMB.
    //    Skip `_rowid_` fast path if a user column explicitly shadows `_rowid_`.
    let shadows_rowid = raw_cols
        .iter()
        .any(|(col_name, _, _, _)| col_name.eq_ignore_ascii_case("_rowid_"));
    let mut has_rowid = false;
    let mut min_max_rowid: Option<(i64, i64)> = None;
    if kind == SqliteObjectKind::Table && !shadows_rowid {
        if let Ok(mut st) = conn.prepare(&format!(
            "SELECT (SELECT MIN(_rowid_) FROM {qname}), (SELECT MAX(_rowid_) FROM {qname});"
        )) {
            has_rowid = true;
            if let Ok(true) = st.step() {
                if let (SqliteVal::Int64(mn), SqliteVal::Int64(mx)) = (st.value(0), st.value(1)) {
                    min_max_rowid = Some((mn, mx));
                }
            }
        }
    }

    // 3. Sample first 32 rows for dynamic type refinement & timestamp inference
    let col_count = raw_cols.len();
    let mut seen_int = vec![0usize; col_count];
    let mut seen_float = vec![0usize; col_count];
    let mut seen_text = vec![0usize; col_count];
    let mut seen_blob = vec![0usize; col_count];
    let mut sample_i64: Vec<Vec<i64>> = vec![Vec::new(); col_count];
    let mut sample_f64: Vec<Vec<f64>> = vec![Vec::new(); col_count];
    let mut sampled_rows = 0usize;

    if col_count > 0 {
        match conn.prepare(&format!(
            "SELECT * FROM {qname} LIMIT {SAMPLE_ROWS_FOR_META};"
        )) {
            Ok(mut stmt) => {
                while let Ok(true) = stmt.step() {
                    sampled_rows += 1;
                    let n = stmt.column_count().min(col_count);
                    for ci in 0..n {
                        match stmt.column_type(ci) {
                            SQLITE_INTEGER => {
                                seen_int[ci] += 1;
                                if let SqliteVal::Int64(v) = stmt.value(ci) {
                                    sample_i64[ci].push(v);
                                }
                            }
                            SQLITE_FLOAT => {
                                seen_float[ci] += 1;
                                if let SqliteVal::Float64(v) = stmt.value(ci) {
                                    sample_f64[ci].push(v);
                                }
                            }
                            SQLITE_TEXT => seen_text[ci] += 1,
                            SQLITE_BLOB => seen_blob[ci] += 1,
                            SQLITE_NULL | _ => {}
                        }
                    }
                }
            }
            Err(e) => {
                return SqliteObjectInfo {
                    name: name.to_string(),
                    kind,
                    sql,
                    row_count: AtomicUsize::new(0),
                    row_count_exact: AtomicBool::new(true),
                    columns: Vec::new(),
                    has_rowid: false,
                    min_rowid: None,
                    max_rowid: None,
                    contiguous_rowid: AtomicBool::new(false),
                    error: Some(e.to_string()),
                };
            }
        }
    }

    // 4. Resolve row count (instant if <= 31 rows; deferred on SMB / >128 MiB DBs to avoid full B-tree scan)
    let (row_count_val, row_count_exact, contiguous_rowid_val) =
        if sampled_rows < SAMPLE_ROWS_FOR_META && col_count > 0 {
            let contig = matches!(min_max_rowid, Some((1, mx)) if mx >= 0 && mx as usize == sampled_rows);
            (sampled_rows, true, contig)
        } else if defer_heavy_counts {
            match (kind, min_max_rowid) {
                (SqliteObjectKind::Table, Some((mn, mx))) if mx >= mn && mn > 0 => {
                    // Defer exact COUNT(*) & keep contiguous_rowid=false until exact count is verified.
                    ((mx - mn + 1) as usize, false, false)
                }
                _ => (sampled_rows, false, false),
            }
        } else {
            let exact = match conn.query_scalar_i64(&format!("SELECT COUNT(*) FROM {qname};")) {
                Ok(Some(n)) if n >= 0 => n as usize,
                Ok(_) => 0,
                Err(e) => {
                    return SqliteObjectInfo {
                        name: name.to_string(),
                        kind,
                        sql,
                        row_count: AtomicUsize::new(0),
                        row_count_exact: AtomicBool::new(true),
                        columns: Vec::new(),
                        has_rowid,
                        min_rowid: min_max_rowid.map(|(mn, _)| mn),
                        max_rowid: min_max_rowid.map(|(_, mx)| mx),
                        contiguous_rowid: AtomicBool::new(false),
                        error: Some(e.to_string()),
                    };
                }
            };
            let contig = matches!(min_max_rowid, Some((1, mx)) if mx >= 0 && mx as usize == exact);
            (exact, true, contig)
        };

    let mut has_frozen_ts = false;
    let mut columns = Vec::with_capacity(col_count);
    for (idx, (col_name, decl_type, not_null, pk)) in raw_cols.into_iter().enumerate() {
        let (mut logical_type, explicit_ts) = map_declared_sqlite_type(&decl_type);

        // Refine dynamic/untyped columns from actual observed SQLite storage classes
        let total_non_null = seen_int[idx] + seen_float[idx] + seen_text[idx] + seen_blob[idx];
        if total_non_null > 0 {
            if decl_type.trim().is_empty() {
                if seen_text[idx] == 0 && seen_blob[idx] == 0 {
                    if seen_float[idx] > 0 {
                        logical_type = LogicalType::Float64;
                    } else if seen_int[idx] > 0 {
                        logical_type = LogicalType::Int64;
                    }
                } else if seen_blob[idx] == total_non_null {
                    logical_type = LogicalType::VarBytes;
                } else {
                    logical_type = LogicalType::Utf8;
                }
            } else if matches!(logical_type, LogicalType::Int64) && seen_float[idx] > 0 {
                logical_type = LogicalType::Float64;
            } else if matches!(logical_type, LogicalType::Int64 | LogicalType::Float64)
                && seen_text[idx] > 0
                && seen_int[idx] == 0
                && seen_float[idx] == 0
            {
                // E.g. TIMESTAMP column storing ISO strings like "2026-12-07 09:30:00"
                logical_type = LogicalType::Utf8;
            }
        }

        let inferred_timestamp = explicit_ts.or_else(|| match logical_type {
            LogicalType::Int64 if !sample_i64[idx].is_empty() => {
                infer_column_timestamp_encoding_i64(&col_name, &sample_i64[idx])
            }
            LogicalType::Float64 if !sample_f64[idx].is_empty() => {
                infer_column_timestamp_encoding_f64(&col_name, &sample_f64[idx])
            }
            _ => None,
        });

        let role = if pk > 0 {
            ColumnRole::Index { level: pk - 1 }
        } else {
            ColumnRole::Regular
        };
        let is_index = matches!(role, ColumnRole::Index { .. });
        let is_first_ts = inferred_timestamp.is_some() && !has_frozen_ts;
        if inferred_timestamp.is_some() {
            has_frozen_ts = true;
        }
        let frozen_by_default = is_index || is_first_ts || has_symbol_column_hint(&col_name);

        let raw_type = if decl_type.trim().is_empty() {
            match &logical_type {
                LogicalType::Int64 => "INTEGER".to_string(),
                LogicalType::Float64 => "REAL".to_string(),
                LogicalType::VarBytes => "BLOB".to_string(),
                LogicalType::Boolean => "BOOLEAN".to_string(),
                _ => "TEXT".to_string(),
            }
        } else {
            decl_type
        };

        columns.push(ColumnSchema {
            index: idx,
            name: col_name,
            raw_type,
            logical_type,
            role,
            nullable: !not_null && pk == 0,
            frozen_by_default,
            inferred_timestamp,
            stats: None,
        });
    }

    SqliteObjectInfo {
        name: name.to_string(),
        kind,
        sql,
        row_count: AtomicUsize::new(row_count_val),
        row_count_exact: AtomicBool::new(row_count_exact),
        columns,
        has_rowid,
        min_rowid: min_max_rowid.map(|(mn, _)| mn),
        max_rowid: min_max_rowid.map(|(_, mx)| mx),
        contiguous_rowid: AtomicBool::new(contiguous_rowid_val),
        error: None,
    }
}

fn find_object<'a>(db: &'a CachedSqliteDb, internal_path: &str) -> QpeekResult<&'a SqliteObjectInfo> {
    let trimmed = internal_path.trim();
    if let Some(rest) = trimmed.strip_prefix("/table/") {
        let name = unescape_path_seg(rest);
        db.objects
            .iter()
            .find(|o| o.kind == SqliteObjectKind::Table && o.name == name)
            .ok_or_else(|| QpeekError::NodeNotFound(format!("SQLite table not found: {name}")))
    } else if let Some(rest) = trimmed.strip_prefix("/view/") {
        let name = unescape_path_seg(rest);
        db.objects
            .iter()
            .find(|o| o.kind == SqliteObjectKind::View && o.name == name)
            .ok_or_else(|| QpeekError::NodeNotFound(format!("SQLite view not found: {name}")))
    } else {
        // Bare "/<name>" convenience fallback
        let name = unescape_path_seg(trimmed.trim_start_matches('/'));
        db.objects
            .iter()
            .find(|o| o.name == name)
            .ok_or_else(|| QpeekError::NodeNotFound(format!("SQLite object not found: {trimmed}")))
    }
}

fn root_summary_schemas() -> Vec<ColumnSchema> {
    vec![
        ColumnSchema {
            index: 0,
            name: "name".to_string(),
            raw_type: "TEXT".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Index { level: 0 },
            nullable: false,
            frozen_by_default: true,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 1,
            name: "kind".to_string(),
            raw_type: "TEXT".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 2,
            name: "rows".to_string(),
            raw_type: "INTEGER".to_string(),
            logical_type: LogicalType::Int64,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 3,
            name: "columns".to_string(),
            raw_type: "INTEGER".to_string(),
            logical_type: LogicalType::Int64,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
        ColumnSchema {
            index: 4,
            name: "sql".to_string(),
            raw_type: "TEXT".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: true,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        },
    ]
}

fn convert_vals_to_column_data(logical: &LogicalType, vals: Vec<SqliteVal>) -> ColumnData {
    let n = vals.len();
    match logical {
        LogicalType::Boolean => {
            let mut out = Vec::with_capacity(n);
            let mut validity = Vec::with_capacity(n);
            let mut any_null = false;
            for v in &vals {
                match v {
                    SqliteVal::Int64(i) => {
                        out.push(*i != 0);
                        validity.push(true);
                    }
                    SqliteVal::Float64(f) => {
                        out.push(*f != 0.0);
                        validity.push(true);
                    }
                    SqliteVal::Text(s) => {
                        let b = matches!(
                            s.trim().to_ascii_lowercase().as_str(),
                            "1" | "true" | "t" | "yes" | "y"
                        );
                        out.push(b);
                        validity.push(true);
                    }
                    SqliteVal::Null | SqliteVal::Blob(_) => {
                        out.push(false);
                        validity.push(false);
                        any_null = true;
                    }
                }
            }
            ColumnData::Bool {
                values: out,
                validity: any_null.then_some(validity),
            }
        }
        LogicalType::Int64 => {
            let has_non_int_text = vals.iter().any(|v| {
                matches!(v, SqliteVal::Text(_) | SqliteVal::Float64(_) | SqliteVal::Blob(_))
            });
            if !has_non_int_text {
                let mut out = Vec::with_capacity(n);
                let mut validity = Vec::with_capacity(n);
                let mut any_null = false;
                for v in vals {
                    match v {
                        SqliteVal::Int64(i) => {
                            out.push(i);
                            validity.push(true);
                        }
                        _ => {
                            out.push(0);
                            validity.push(false);
                            any_null = true;
                        }
                    }
                }
                ColumnData::Int64 {
                    values: out,
                    validity: any_null.then_some(validity),
                }
            } else {
                vals_to_strings_col(vals)
            }
        }
        LogicalType::Float64 | LogicalType::Float32 => {
            let has_text_or_blob = vals
                .iter()
                .any(|v| matches!(v, SqliteVal::Text(_) | SqliteVal::Blob(_)));
            if !has_text_or_blob {
                let mut out = Vec::with_capacity(n);
                let mut validity = Vec::with_capacity(n);
                let mut any_null = false;
                for v in vals {
                    match v {
                        SqliteVal::Float64(f) => {
                            out.push(f);
                            validity.push(true);
                        }
                        SqliteVal::Int64(i) => {
                            out.push(i as f64);
                            validity.push(true);
                        }
                        _ => {
                            out.push(f64::NAN);
                            validity.push(false);
                            any_null = true;
                        }
                    }
                }
                ColumnData::Float64 {
                    values: out,
                    validity: any_null.then_some(validity),
                }
            } else {
                vals_to_strings_col(vals)
            }
        }
        LogicalType::VarBytes | LogicalType::FixedBytes(_) => {
            let mut out = Vec::with_capacity(n);
            let mut validity = Vec::with_capacity(n);
            let mut any_null = false;
            for v in vals {
                match v {
                    SqliteVal::Blob(b) => {
                        out.push(b);
                        validity.push(true);
                    }
                    SqliteVal::Text(s) => {
                        out.push(s.into_bytes());
                        validity.push(true);
                    }
                    SqliteVal::Null => {
                        out.push(Vec::new());
                        validity.push(false);
                        any_null = true;
                    }
                    SqliteVal::Int64(i) => {
                        out.push(i.to_string().into_bytes());
                        validity.push(true);
                    }
                    SqliteVal::Float64(f) => {
                        out.push(f.to_string().into_bytes());
                        validity.push(true);
                    }
                }
            }
            ColumnData::Bytes {
                values: out,
                validity: any_null.then_some(validity),
            }
        }
        _ => vals_to_strings_col(vals),
    }
}

fn vals_to_strings_col(vals: Vec<SqliteVal>) -> ColumnData {
    let mut builder = CompactStringBuilder::with_capacity(vals.len(), vals.len() * 16);
    let mut scratch = String::new();
    for v in vals {
        match v {
            SqliteVal::Null => {
                builder.push_null();
            }
            SqliteVal::Int64(i) => {
                scratch.clear();
                use std::fmt::Write;
                let _ = write!(&mut scratch, "{i}");
                builder.push_str(&scratch);
            }
            SqliteVal::Float64(f) => {
                scratch.clear();
                use std::fmt::Write;
                let _ = write!(&mut scratch, "{f}");
                builder.push_str(&scratch);
            }
            SqliteVal::Text(s) => {
                builder.push_str(&s);
            }
            SqliteVal::Blob(b) => {
                let preview_len = b.len().min(24);
                scratch.clear();
                scratch.push_str("0x");
                for byte in &b[..preview_len] {
                    use std::fmt::Write;
                    let _ = write!(&mut scratch, "{byte:02x}");
                }
                if b.len() > preview_len {
                    use std::fmt::Write;
                    let _ = write!(&mut scratch, "… ({}B)", b.len());
                }
                builder.push_str(&scratch);
            }
        }
    }
    builder.finish()
}

impl DataSource for SqliteEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Sqlite
    }

    fn set_database_key(
        &self,
        path: &Path,
        key: Option<SqliteKeyConfig>,
    ) -> QpeekResult<()> {
        match key {
            None => {
                self.keys.lock().unwrap().remove(path);
                evict_sqlite_conn_leases(Some(path));
                self.cache.lock().unwrap().remove(path);
                self.lru.lock().unwrap().retain(|p| p != path);
                global_cache_remove(FileFormat::Sqlite, Some(path));
                Ok(())
            }
            Some(cfg) => {
                evict_sqlite_conn_leases(Some(path));
                let stamp = FileStamp::capture(path)?;
                let (_comp, decompressed) = decompress_outer_if_needed(path, stamp)?;
                let resolved = SqliteConn::probe_and_unlock(
                    path,
                    decompressed.as_deref().map(Vec::as_slice),
                    &cfg,
                )?;
                self.keys
                    .lock()
                    .unwrap()
                    .insert(path.to_path_buf(), resolved);
                // Evict again after updating keys so any in-flight checkout using the old key cannot re-enter the pool.
                evict_sqlite_conn_leases(Some(path));
                // Force fresh metadata inspect on next call
                self.cache.lock().unwrap().remove(path);
                self.lru.lock().unwrap().retain(|p| p != path);
                global_cache_remove(FileFormat::Sqlite, Some(path));
                Ok(())
            }
        }
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let db = self.load_or_refresh(path)?;
        let mut nodes = Vec::with_capacity(db.objects.len());

        for obj in &db.objects {
            let internal_path = format!("{}{}", obj.kind.path_prefix(), escape_path_seg(&obj.name));
            let id = format!("sqlite:{}:{internal_path}", path.display());

            if let Some(err) = &obj.error {
                nodes.push(TreeNode {
                    id,
                    name: obj.name.clone(),
                    kind: TreeNodeKind::Broken {
                        name: obj.name.clone(),
                        reason: err.clone(),
                    },
                    expandable: false,
                    badge: Some("ERR".to_string()),
                    children: None,
                });
                continue;
            }

            let cols = obj.columns.len();
            let nrows = obj.current_row_count();
            let prefix = if obj.row_count_exact.load(Ordering::Relaxed) {
                ""
            } else {
                "~"
            };
            let badge = match obj.kind {
                SqliteObjectKind::Table => format!("[{prefix}{nrows}×{cols}]"),
                SqliteObjectKind::View => format!("VIEW [{prefix}{nrows}×{cols}]"),
            };
            let dtype_summary = match obj.kind {
                SqliteObjectKind::Table => "SQLite Table",
                SqliteObjectKind::View => "SQLite View",
            };

            nodes.push(TreeNode {
                id,
                name: obj.name.clone(),
                kind: TreeNodeKind::Dataset {
                    address: DatasetAddress::new(path, FileFormat::Sqlite, internal_path),
                    shape: vec![nrows, cols],
                    dtype_summary: dtype_summary.to_string(),
                },
                expandable: false,
                badge: Some(badge),
                children: None,
            });
        }

        Ok((db.stamp, nodes))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let db = self.load_or_refresh(&address.file_path)?;
        let comp_suffix = match db.compression {
            CompressionKind::None => "",
            CompressionKind::Gzip => " · gzip",
            CompressionKind::Zstd => " · zstd",
        };

        let mut base_attrs = vec![
            KeyValueAttr {
                key: "sqlite_version".to_string(),
                dtype: "string".to_string(),
                value: sqlite_lib_version(),
            },
            KeyValueAttr {
                key: "encryption".to_string(),
                dtype: "string".to_string(),
                value: db.cipher_label.clone(),
            },
        ];
        if let Some(ps) = db.page_size {
            base_attrs.push(KeyValueAttr {
                key: "page_size".to_string(),
                dtype: "int".to_string(),
                value: format!("{ps} bytes"),
            });
        }
        if let Some(jm) = &db.journal_mode {
            base_attrs.push(KeyValueAttr {
                key: "journal_mode".to_string(),
                dtype: "string".to_string(),
                value: jm.clone(),
            });
        }

        // Root "/" -> Database Overview Table (all tables & views)
        if address.internal_path == "/" || address.internal_path.is_empty() {
            let schemas = root_summary_schemas();
            let row_count = db.objects.len();
            let col_count = schemas.len();
            let table_cnt = db
                .objects
                .iter()
                .filter(|o| o.kind == SqliteObjectKind::Table)
                .count();
            let view_cnt = db.objects.len().saturating_sub(table_cnt);
            base_attrs.push(KeyValueAttr {
                key: "objects".to_string(),
                dtype: "info".to_string(),
                value: format!("{table_cnt} tables, {view_cnt} views"),
            });

            return Ok(DatasetMeta {
                address: address.clone(),
                file_stamp: db.stamp,
                row_count,
                col_count,
                raw_shape: vec![row_count, col_count],
                columns: schemas,
                attributes: base_attrs,
                storage_summary: Some(format!(
                    "{table_cnt} tables · {view_cnt} views · {}{comp_suffix}",
                    db.cipher_label
                )),
                csv_info: None,
            });
        }

        let obj = find_object(&db, &address.internal_path)?;
        if let Some(err) = &obj.error {
            return Err(QpeekError::engine("SQLite", err.clone()));
        }

        base_attrs.push(KeyValueAttr {
            key: "object_type".to_string(),
            dtype: "string".to_string(),
            value: obj.kind.label().to_string(),
        });
        if !obj.sql.is_empty() {
            let compact = obj.sql.split_whitespace().collect::<Vec<_>>().join(" ");
            base_attrs.push(KeyValueAttr {
                key: "ddl".to_string(),
                dtype: "sql".to_string(),
                value: compact,
            });
        }

        let page_str = db
            .page_size
            .map(|p| format!(" · {p}B pages"))
            .unwrap_or_default();
        let kind_str = match obj.kind {
            SqliteObjectKind::Table => "SQLite Table",
            SqliteObjectKind::View => "SQLite View",
        };

        let profile = self.current_profile(&address.file_path);
        let exact_rows = obj.ensure_exact_row_count(&db, &address.file_path, profile.as_ref());

        Ok(DatasetMeta {
            address: address.clone(),
            file_stamp: db.stamp,
            row_count: exact_rows,
            col_count: obj.columns.len(),
            raw_shape: vec![exact_rows, obj.columns.len()],
            columns: obj.columns.clone(),
            attributes: base_attrs,
            storage_summary: Some(format!(
                "{kind_str}{page_str} · {}{comp_suffix}",
                db.cipher_label
            )),
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let db = self.load_or_refresh(&req.address.file_path)?;

        // Root "/" -> Database Overview Table
        if req.address.internal_path == "/" || req.address.internal_path.is_empty() {
            let total_rows = db.objects.len();
            let col_indices = req.col_indices.clone().unwrap_or_else(|| vec![0, 1, 2, 3, 4]);
            if total_rows == 0 || req.row_offset >= total_rows || req.row_limit == 0 {
                return Ok(TableSlice {
                    address: req.address.clone(),
                    file_stamp: db.stamp,
                    row_offset: req.row_offset,
                    row_count: 0,
                    total_rows,
                    col_indices: col_indices.clone(),
                    columns: col_indices.iter().map(|_| ColumnData::Nulls(0)).collect(),
                });
            }
            let end = req.row_offset.saturating_add(req.row_limit).min(total_rows);
            let slice = &db.objects[req.row_offset..end];
            let mut columns = Vec::with_capacity(col_indices.len());
            for &ci in &col_indices {
                let col = match ci {
                    0 => ColumnData::Strings {
                        values: slice.iter().map(|o| o.name.clone()).collect(),
                        validity: None,
                    },
                    1 => ColumnData::Strings {
                        values: slice.iter().map(|o| o.kind.label().to_string()).collect(),
                        validity: None,
                    },
                    2 => ColumnData::Int64 {
                        values: slice
                            .iter()
                            .map(|o| o.current_row_count() as i64)
                            .collect(),
                        validity: None,
                    },
                    3 => ColumnData::Int64 {
                        values: slice.iter().map(|o| o.columns.len() as i64).collect(),
                        validity: None,
                    },
                    _ => ColumnData::Strings {
                        values: slice
                            .iter()
                            .map(|o| o.sql.split_whitespace().collect::<Vec<_>>().join(" "))
                            .collect(),
                        validity: None,
                    },
                };
                columns.push(col);
            }
            return Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: db.stamp,
                row_offset: req.row_offset,
                row_count: slice.len(),
                total_rows,
                col_indices,
                columns,
            });
        }

        let obj = find_object(&db, &req.address.internal_path)?;
        let profile = self.current_profile(&req.address.file_path);
        let total_rows = obj.ensure_exact_row_count(&db, &req.address.file_path, profile.as_ref());
        let col_indices: Vec<usize> = match &req.col_indices {
            Some(cols) => cols.clone(),
            None => (0..obj.columns.len()).collect(),
        };
        for &ci in &col_indices {
            if ci >= obj.columns.len() {
                return Err(QpeekError::InvalidSlice(format!(
                    "column index {ci} out of bounds (total {})",
                    obj.columns.len()
                )));
            }
        }
        if total_rows == 0
            || req.row_offset >= total_rows
            || req.row_limit == 0
            || col_indices.is_empty()
        {
            return Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: db.stamp,
                row_offset: req.row_offset,
                row_count: 0,
                total_rows,
                col_indices: col_indices.clone(),
                columns: col_indices.iter().map(|_| ColumnData::Nulls(0)).collect(),
            });
        }

        let clamped_limit = req.row_limit.min(total_rows.saturating_sub(req.row_offset));
        let select_cols: Vec<String> = col_indices
            .iter()
            .map(|&ci| quote_ident(&obj.columns[ci].name))
            .collect();
        let qtable = quote_ident(&obj.name);

        let conn = db.open_conn(&req.address.file_path, profile.as_ref())?;

        let sql = if obj.contiguous_rowid.load(Ordering::Relaxed) {
            format!(
                "SELECT {} FROM {qtable} WHERE _rowid_ > ?1 ORDER BY _rowid_ LIMIT ?2;",
                select_cols.join(", ")
            )
        } else if obj.has_rowid {
            format!(
                "SELECT {} FROM {qtable} ORDER BY _rowid_ LIMIT ?2 OFFSET ?1;",
                select_cols.join(", ")
            )
        } else {
            format!(
                "SELECT {} FROM {qtable} LIMIT ?2 OFFSET ?1;",
                select_cols.join(", ")
            )
        };

        let mut stmt = conn.prepare(&sql)?;
        stmt.bind_i64(1, req.row_offset as i64)?;
        stmt.bind_i64(2, clamped_limit as i64)?;

        let mut col_bufs: Vec<Vec<SqliteVal>> = (0..col_indices.len())
            .map(|_| Vec::with_capacity(clamped_limit))
            .collect();

        let mut fetched = 0usize;
        while stmt.step()? {
            for (pos, buf) in col_bufs.iter_mut().enumerate() {
                buf.push(stmt.value(pos));
            }
            fetched += 1;
        }
        drop(stmt);
        drop(conn); // Zero-Hold Handle!

        let columns: Vec<ColumnData> = col_indices
            .iter()
            .zip(col_bufs)
            .map(|(&ci, vals)| convert_vals_to_column_data(&obj.columns[ci].logical_type, vals))
            .collect();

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
        if req.address.internal_path == "/" || req.address.internal_path.is_empty() {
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
        let profile = self.current_profile(&req.address.file_path);
        let total_rows = obj.ensure_exact_row_count(&db, &req.address.file_path, profile.as_ref());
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
        let qtable = quote_ident(&obj.name);
        let conn = db.open_conn(&req.address.file_path, profile.as_ref())?;

        match &req.kind {
            ChartSeriesKind::Line { x_col, y_cols } => {
                let mut requested = Vec::new();
                if let Some(x) = *x_col {
                    requested.push(x);
                }
                requested.extend_from_slice(y_cols);
                if requested.is_empty() {
                    return Ok(ChartDataResult::Lines {
                        address: req.address.clone(),
                        total_rows_scanned: 0,
                        downsampled: false,
                        series: Vec::new(),
                    });
                }

                let select_cols: Vec<String> = requested
                    .iter()
                    .map(|&ci| {
                        obj.columns
                            .get(ci)
                            .map(|c| quote_ident(&c.name))
                            .ok_or_else(|| {
                                QpeekError::InvalidSlice(format!("column index {ci} out of bounds"))
                            })
                    })
                    .collect::<QpeekResult<_>>()?;

                let sql = if obj.contiguous_rowid.load(Ordering::Relaxed) {
                    format!(
                        "SELECT {} FROM {qtable} WHERE _rowid_ > ?1 ORDER BY _rowid_ LIMIT ?2;",
                        select_cols.join(", ")
                    )
                } else if obj.has_rowid {
                    format!(
                        "SELECT {} FROM {qtable} ORDER BY _rowid_ LIMIT ?2 OFFSET ?1;",
                        select_cols.join(", ")
                    )
                } else {
                    format!(
                        "SELECT {} FROM {qtable} LIMIT ?2 OFFSET ?1;",
                        select_cols.join(", ")
                    )
                };

                let mut downsamplers: Vec<(String, StreamingLineDownsampler)> = y_cols
                    .iter()
                    .map(|&ci| {
                        let name = obj
                            .columns
                            .get(ci)
                            .map(|c| c.name.clone())
                            .unwrap_or_else(|| format!("col_{ci}"));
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
                let mut stmt = conn.prepare(&sql)?;
                stmt.bind_i64(1, req.row_start as i64)?;
                stmt.bind_i64(2, row_limit as i64)?;

                let mut scanned = 0usize;
                while stmt.step()? {
                    let xv = has_x.then(|| stmt.value_as_f64(0));
                    let y_offset = usize::from(has_x);
                    for (s_idx, (_, ds)) in downsamplers.iter_mut().enumerate() {
                        let y = stmt.value_as_f64(y_offset + s_idx);
                        ds.push(scanned, xv, y);
                    }
                    scanned += 1;
                }
                drop(stmt);
                drop(conn); // Zero-Hold Handle!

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

                let select_cols: Vec<String> = requested
                    .iter()
                    .map(|&ci| {
                        obj.columns
                            .get(ci)
                            .map(|c| quote_ident(&c.name))
                            .ok_or_else(|| {
                                QpeekError::InvalidSlice(format!("column index {ci} out of bounds"))
                            })
                    })
                    .collect::<QpeekResult<_>>()?;

                let sql = if obj.contiguous_rowid.load(Ordering::Relaxed) {
                    format!(
                        "SELECT {} FROM {qtable} WHERE _rowid_ > ?1 ORDER BY _rowid_ LIMIT ?2;",
                        select_cols.join(", ")
                    )
                } else if obj.has_rowid {
                    format!(
                        "SELECT {} FROM {qtable} ORDER BY _rowid_ LIMIT ?2 OFFSET ?1;",
                        select_cols.join(", ")
                    )
                } else {
                    format!(
                        "SELECT {} FROM {qtable} LIMIT ?2 OFFSET ?1;",
                        select_cols.join(", ")
                    )
                };

                let mut agg = StreamingOhlcvDownsampler::new(row_limit, req.target_buckets);
                let mut stmt = conn.prepare(&sql)?;
                stmt.bind_i64(1, req.row_start as i64)?;
                stmt.bind_i64(2, row_limit as i64)?;

                let mut scanned = 0usize;
                while stmt.step()? {
                    let abs_row = req.row_start + scanned;
                    let bar = OhlcvBar {
                        source_row_start: abs_row,
                        source_row_end: abs_row,
                        timestamp_raw: time_pos.and_then(|p| stmt.value_as_opt_i64(p)),
                        open: stmt.value_as_f64(0),
                        high: stmt.value_as_f64(1),
                        low: stmt.value_as_f64(2),
                        close: stmt.value_as_f64(3),
                        volume: vol_pos.map(|p| stmt.value_as_f64(p)),
                    };
                    agg.push(scanned, bar);
                    scanned += 1;
                }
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
        evict_sqlite_conn_leases(path);
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        match path {
            Some(p) => {
                cache.remove(p);
                lru.retain(|k| k != p);
                global_cache_remove(FileFormat::Sqlite, Some(p));
            }
            None => {
                cache.clear();
                lru.clear();
                global_cache_remove(FileFormat::Sqlite, None);
            }
        }
    }

    fn invalidate_cache_prefix(&self, dir_prefix: &Path) {
        evict_sqlite_conn_leases_prefix(dir_prefix);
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
            global_cache_remove(FileFormat::Sqlite, Some(&v));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qpeek_core::{CellRef, SqliteCipherChoice};
    use std::fs::{self, File};
    use std::io::Write;

    fn populate_sample_bars(conn: &SqliteConn, rows: usize) {
        conn.exec(
            "CREATE TABLE bars (\
                ts INTEGER PRIMARY KEY, \
                symbol TEXT NOT NULL, \
                open REAL, high REAL, low REAL, close REAL, volume INTEGER\
            );",
        )
        .unwrap();
        conn.exec("BEGIN TRANSACTION;").unwrap();
        for i in 0..rows {
            let ts = 1_700_000_000_000i64 + (i as i64) * 60_000;
            let o = 3500.0 + i as f64 * 0.5;
            conn.exec(&format!(
                "INSERT INTO bars VALUES ({ts}, 'IF2612', {o}, {}, {}, {}, {});",
                o + 4.0,
                o - 2.0,
                o + 1.5,
                100 + i
            ))
            .unwrap();
        }
        conn.exec("COMMIT;").unwrap();
        conn.exec("CREATE VIEW recent_bars AS SELECT ts, symbol, close FROM bars ORDER BY ts DESC LIMIT 10;")
            .unwrap();
    }

    #[test]
    fn reads_plaintext_sqlite_tables_views_zero_hold_wal_and_streaming_charts() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("market.sqlite");
        {
            let conn = SqliteConn::open_readwrite_for_test(&db_path).unwrap();
            conn.exec("PRAGMA journal_mode = WAL;").unwrap();
            populate_sample_bars(&conn, 6000);
        }

        let engine = SqliteEngine::new();
        let (_stamp, tree) = engine.inspect_file_tree(&db_path).unwrap();
        assert_eq!(tree.len(), 2);
        assert_eq!(tree[0].name, "bars");
        assert_eq!(tree[0].badge.as_deref(), Some("[6000×7]"));
        assert_eq!(tree[1].name, "recent_bars");
        assert_eq!(tree[1].badge.as_deref(), Some("VIEW [10×3]"));

        // Root overview table
        let root_addr = DatasetAddress::new(&db_path, FileFormat::Sqlite, "/");
        let root_slice = engine
            .read_table_slice(&SliceRequest {
                address: root_addr,
                row_offset: 0,
                row_limit: 10,
                col_indices: None,
            })
            .unwrap();
        assert_eq!(root_slice.row_count, 2);
        assert_eq!(root_slice.columns[0].cell_at(0), CellRef::Str("bars"));
        assert_eq!(root_slice.columns[2].cell_at(0), CellRef::Int64(6000));

        // Table metadata, PK index role, timestamp inference & projected slice
        let tbl_addr = DatasetAddress::new(&db_path, FileFormat::Sqlite, "/table/bars");
        let meta = engine.inspect_dataset_meta(&tbl_addr).unwrap();
        assert_eq!(meta.row_count, 6000);
        assert_eq!(meta.columns[0].role, ColumnRole::Index { level: 0 });
        assert_eq!(
            meta.columns[0].inferred_timestamp,
            Some(TimestampEncoding::EpochMillis)
        );
        assert!(meta.columns[1].frozen_by_default);

        let slice = engine
            .read_table_slice(&SliceRequest {
                address: tbl_addr.clone(),
                row_offset: 500,
                row_limit: 5,
                col_indices: Some(vec![1, 5]),
            })
            .unwrap();
        assert_eq!(slice.row_count, 5);
        assert_eq!(slice.columns[0].cell_at(0), CellRef::Str("IF2612"));
        assert_eq!(slice.columns[1].cell_at(0), CellRef::Float64(3751.5));

        // Streaming OHLCV downsampling above 5,000 rows
        let candles = engine
            .read_chart_series(&ChartSeriesRequest {
                address: tbl_addr.clone(),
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

        // Zero-Hold Handle check: external writer appends a new row cleanly!
        {
            let writer = SqliteConn::open_readwrite_for_test(&db_path).unwrap();
            writer
                .exec("INSERT INTO bars VALUES (1700500000000, 'IF2612', 4000, 4010, 3990, 4005, 999);")
                .unwrap();
            writer.exec("PRAGMA wal_checkpoint(TRUNCATE);").unwrap();
        }
        engine.invalidate_cache(Some(&db_path));
        let meta_after = engine.inspect_dataset_meta(&tbl_addr).unwrap();
        assert_eq!(meta_after.row_count, 6001);
    }

    #[test]
    fn unlocks_encrypted_sqlcipher4_chacha20_and_aes256_via_auto_cipher_detection() {
        let dir = tempfile::tempdir().unwrap();
        let engine = SqliteEngine::new();

        for (fname, cipher_pragma, legacy_opt, expected_label) in [
            ("enc_sqlcipher4.db", "sqlcipher", Some(4u8), "SQLCipher v4"),
            ("enc_chacha20.sqlite", "chacha20", None, "ChaCha20 (sqleet)"),
            ("enc_aes256.db3", "aes256cbc", None, "AES-256 CBC"),
        ] {
            let path = dir.path().join(fname);
            {
                let conn = SqliteConn::open_readwrite_for_test(&path).unwrap();
                conn.exec(&format!("PRAGMA cipher = '{cipher_pragma}';")).unwrap();
                if let Some(leg) = legacy_opt {
                    conn.exec(&format!("PRAGMA legacy = {leg};")).unwrap();
                }
                conn.exec("PRAGMA key = 'quant-secret-2026';").unwrap();
                populate_sample_bars(&conn, 15);
            }

            // 1. Without key -> returns structured `EncryptedDatabase` error so UI pops Unlock modal!
            let err = engine.inspect_file_tree(&path).unwrap_err();
            assert!(
                matches!(err, QpeekError::EncryptedDatabase(_)),
                "expected EncryptedDatabase for {fname}, got {err}"
            );

            // 2. Wrong password -> fails cleanly
            let bad = engine.set_database_key(
                &path,
                Some(SqliteKeyConfig {
                    passphrase: "wrong-password".to_string(),
                    cipher: SqliteCipherChoice::Auto,
                    is_raw_hex: false,
                }),
            );
            assert!(bad.is_err());

            // 3. Correct password with `Auto` cipher -> unlocks and detects exact cipher!
            engine
                .set_database_key(
                    &path,
                    Some(SqliteKeyConfig {
                        passphrase: "quant-secret-2026".to_string(),
                        cipher: SqliteCipherChoice::Auto,
                        is_raw_hex: false,
                    }),
                )
                .expect("auto unlock should succeed");

            let (_, tree) = engine.inspect_file_tree(&path).unwrap();
            assert_eq!(tree.len(), 2);
            let tbl_addr = DatasetAddress::new(&path, FileFormat::Sqlite, "/table/bars");
            let meta = engine.inspect_dataset_meta(&tbl_addr).unwrap();
            assert_eq!(meta.row_count, 15);
            assert!(
                meta.storage_summary
                    .as_deref()
                    .unwrap()
                    .contains(expected_label),
                "expected summary to contain {expected_label}, got {:?}",
                meta.storage_summary
            );

            let slice = engine
                .read_table_slice(&SliceRequest {
                    address: tbl_addr,
                    row_offset: 0,
                    row_limit: 5,
                    col_indices: Some(vec![1, 5]),
                })
                .unwrap();
            assert_eq!(slice.row_count, 5);
            assert_eq!(slice.columns[0].cell_at(0), CellRef::Str("IF2612"));
        }
    }

    #[test]
    fn reads_compressed_sqlite_gz_and_reports_duckdb_magic_clearly() {
        let dir = tempfile::tempdir().unwrap();
        let engine = SqliteEngine::new();

        // 1. Plaintext SQLite wrapped in `.sqlite.gz`
        let raw_db = dir.path().join("inner.sqlite");
        {
            let conn = SqliteConn::open_readwrite_for_test(&raw_db).unwrap();
            populate_sample_bars(&conn, 12);
        }
        let gz_db = dir.path().join("archive.sqlite.gz");
        {
            let bytes = fs::read(&raw_db).unwrap();
            let f = File::create(&gz_db).unwrap();
            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            enc.write_all(&bytes).unwrap();
            enc.finish().unwrap();
        }
        let (_, tree) = engine.inspect_file_tree(&gz_db).unwrap();
        assert_eq!(tree[0].badge.as_deref(), Some("[12×7]"));

        // 2. DuckDB `.db` file reports clear diagnostic instead of crashing
        let duck_db = dir.path().join("analytics.db");
        let mut duck_hdr = [0u8; 64];
        duck_hdr[8..12].copy_from_slice(b"DUCK");
        fs::write(&duck_db, duck_hdr).unwrap();
        let err = engine.inspect_file_tree(&duck_db).unwrap_err();
        assert!(err.to_string().contains("DuckDB"));
    }

    #[test]
    fn worker_async_lock_unlock_roundtrip_with_raw_hex_key() {
        use qpeek_core::{EngineRegistry, IoWorkerHandle, WorkerRequest, WorkerResponse};

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("vault.db");
        let raw_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        {
            let conn = SqliteConn::open_readwrite_for_test(&db_path).unwrap();
            conn.exec("PRAGMA cipher = 'chacha20';").unwrap();
            conn.exec(&format!("PRAGMA key = \"x'{raw_hex}'\";")).unwrap();
            populate_sample_bars(&conn, 20);
        }

        let mut registry = EngineRegistry::new();
        registry.register(Arc::new(SqliteEngine::new()));
        let worker = IoWorkerHandle::spawn(registry);

        // 1. InspectFile without key -> DatabaseLocked
        let req1 = worker.allocate_request_id();
        worker
            .send(WorkerRequest::InspectFile {
                request_id: req1,
                path: db_path.clone(),
            })
            .unwrap();
        let resp1 = worker.receiver().recv().unwrap();
        assert!(matches!(resp1, WorkerResponse::DatabaseLocked { .. }));

        // 2. UnlockDatabase with wrong key -> DatabaseUnlocked(Err)
        let req2 = worker.allocate_request_id();
        worker
            .send(WorkerRequest::UnlockDatabase {
                request_id: req2,
                path: db_path.clone(),
                key: SqliteKeyConfig {
                    passphrase: "deadbeef".repeat(8),
                    cipher: SqliteCipherChoice::ChaCha20,
                    is_raw_hex: true,
                },
            })
            .unwrap();
        let resp2 = worker.receiver().recv().unwrap();
        assert!(matches!(
            resp2,
            WorkerResponse::DatabaseUnlocked { result: Err(_), .. }
        ));

        // 3. UnlockDatabase with right raw hex key -> DatabaseUnlocked(Ok)
        let req3 = worker.allocate_request_id();
        worker
            .send(WorkerRequest::UnlockDatabase {
                request_id: req3,
                path: db_path.clone(),
                key: SqliteKeyConfig {
                    passphrase: raw_hex.to_string(),
                    cipher: SqliteCipherChoice::Auto,
                    is_raw_hex: true,
                },
            })
            .unwrap();
        let resp3 = worker.receiver().recv().unwrap();
        match resp3 {
            WorkerResponse::DatabaseUnlocked {
                result: Ok((_stamp, nodes)),
                ..
            } => {
                assert_eq!(nodes.len(), 2);
                assert_eq!(nodes[0].name, "bars");
            }
            other => panic!("expected DatabaseUnlocked(Ok), got {other:?}"),
        }

        // 4. Subsequent LoadDatasetMeta works cleanly without re-entering key
        let req4 = worker.allocate_request_id();
        worker
            .send(WorkerRequest::LoadDatasetMeta {
                request_id: req4,
                address: DatasetAddress::new(&db_path, FileFormat::Sqlite, "/table/bars"),
            })
            .unwrap();
        let resp4 = worker.receiver().recv().unwrap();
        match resp4 {
            WorkerResponse::DatasetMetaLoaded {
                result: Ok(meta), ..
            } => {
                assert_eq!(meta.row_count, 20);
                assert!(meta
                    .storage_summary
                    .as_deref()
                    .unwrap_or("")
                    .contains("ChaCha20"));
            }
            other => panic!("expected DatasetMetaLoaded(Ok), got {other:?}"),
        }
    }
}
