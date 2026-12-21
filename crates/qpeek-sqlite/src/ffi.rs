use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int, c_uchar, c_void};
use std::path::Path;
use std::ptr;

use qpeek_core::{QpeekError, QpeekResult, SqliteCipherChoice, SqliteKeyConfig};

#[repr(C)]
pub struct sqlite3 {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sqlite3_stmt {
    _private: [u8; 0],
}

pub const SQLITE_OK: c_int = 0;
pub const SQLITE_BUSY: c_int = 5;
pub const SQLITE_LOCKED: c_int = 6;
pub const SQLITE_READONLY: c_int = 8;
pub const SQLITE_IOERR: c_int = 10;
pub const SQLITE_CANTOPEN: c_int = 14;
pub const SQLITE_NOTADB: c_int = 26;
pub const SQLITE_ROW: c_int = 100;
pub const SQLITE_DONE: c_int = 101;

pub const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
pub const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
pub const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
pub const SQLITE_OPEN_URI: c_int = 0x0000_0040;
pub const SQLITE_OPEN_MEMORY: c_int = 0x0000_0080;
pub const SQLITE_OPEN_NOMUTEX: c_int = 0x0000_8000;

pub const SQLITE_INTEGER: c_int = 1;
pub const SQLITE_FLOAT: c_int = 2;
pub const SQLITE_TEXT: c_int = 3;
pub const SQLITE_BLOB: c_int = 4;
pub const SQLITE_NULL: c_int = 5;

pub const SQLITE_DESERIALIZE_FREEONCLOSE: u32 = 1;
pub const SQLITE_DESERIALIZE_READONLY: u32 = 4;

extern "C" {
    fn sqlite3_libversion() -> *const c_char;
    fn sqlite3_open_v2(
        filename: *const c_char,
        pp_db: *mut *mut sqlite3,
        flags: c_int,
        z_vfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close_v2(db: *mut sqlite3) -> c_int;
    fn sqlite3_errmsg(db: *mut sqlite3) -> *const c_char;
    fn sqlite3_exec(
        db: *mut sqlite3,
        sql: *const c_char,
        callback: Option<
            extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int,
        >,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_prepare_v2(
        db: *mut sqlite3,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut sqlite3_stmt,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut sqlite3_stmt, idx: c_int, val: i64) -> c_int;
    fn sqlite3_step(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_finalize(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_column_count(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_column_name(stmt: *mut sqlite3_stmt, col: c_int) -> *const c_char;
    fn sqlite3_column_type(stmt: *mut sqlite3_stmt, col: c_int) -> c_int;
    fn sqlite3_column_int64(stmt: *mut sqlite3_stmt, col: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut sqlite3_stmt, col: c_int) -> c_double;
    fn sqlite3_column_text(stmt: *mut sqlite3_stmt, col: c_int) -> *const c_uchar;
    fn sqlite3_column_bytes(stmt: *mut sqlite3_stmt, col: c_int) -> c_int;
    fn sqlite3_column_blob(stmt: *mut sqlite3_stmt, col: c_int) -> *const c_void;
    fn sqlite3_malloc64(n: u64) -> *mut c_void;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_deserialize(
        db: *mut sqlite3,
        z_schema: *const c_char,
        p_data: *mut c_uchar,
        sz_db: i64,
        sz_buf: i64,
        m_flags: u32,
    ) -> c_int;
}

/// Returns the statically linked SQLite library version string (e.g. `"3.54.1"`).
pub fn sqlite_lib_version() -> String {
    unsafe {
        let ptr = sqlite3_libversion();
        if ptr.is_null() {
            "unknown".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

/// Concrete validated decryption profile retained in memory for an unlocked encrypted SQLite DB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCipherProfile {
    pub cipher_name: &'static str,
    pub legacy: Option<u8>,
    pub display_label: &'static str,
    pub passphrase: String,
    pub is_raw_hex: bool,
}

impl ResolvedCipherProfile {
    pub fn candidates_for(cfg: &SqliteKeyConfig) -> Vec<Self> {
        let make = |cipher_name: &'static str,
                    legacy: Option<u8>,
                    display_label: &'static str| Self {
            cipher_name,
            legacy,
            display_label,
            passphrase: cfg.passphrase.clone(),
            is_raw_hex: cfg.is_raw_hex,
        };

        match cfg.cipher {
            SqliteCipherChoice::Auto => vec![
                make("sqlcipher", Some(4), "SQLCipher v4"),
                make("chacha20", None, "ChaCha20 (sqleet)"),
                make("aes256cbc", None, "AES-256 CBC"),
                make("aes128cbc", None, "AES-128 CBC"),
                make("sqlcipher", Some(3), "SQLCipher v3"),
                make("rc4", None, "RC4"),
                make("ascon128", None, "Ascon-128"),
                make("sqlcipher", Some(2), "SQLCipher v2"),
                make("sqlcipher", Some(1), "SQLCipher v1"),
            ],
            SqliteCipherChoice::SqlCipher4 => vec![make("sqlcipher", Some(4), "SQLCipher v4")],
            SqliteCipherChoice::SqlCipher3 => vec![make("sqlcipher", Some(3), "SQLCipher v3")],
            SqliteCipherChoice::ChaCha20 => vec![make("chacha20", None, "ChaCha20 (sqleet)")],
            SqliteCipherChoice::Aes256Cbc => vec![make("aes256cbc", None, "AES-256 CBC")],
            SqliteCipherChoice::Aes128Cbc => vec![make("aes128cbc", None, "AES-128 CBC")],
            SqliteCipherChoice::Rc4 => vec![make("rc4", None, "RC4")],
            SqliteCipherChoice::Ascon128 => vec![make("ascon128", None, "Ascon-128")],
        }
    }
}

/// Owned RAII SQLite3 connection handle (`sqlite3_close_v2` guaranteed on Drop -> Zero-Hold Handle).
pub struct SqliteConn {
    raw: *mut sqlite3,
}

// SAFETY: Every `SqliteConn` is opened with `SQLITE_OPEN_NOMUTEX` (SQLite Multi-thread mode),
// which allows a `sqlite3*` handle to be moved across OS threads safely as long as no two threads
// access the same `SqliteConn` concurrently (enforced by `&self` single-owner checkout semantics).
unsafe impl Send for SqliteConn {}

impl Drop for SqliteConn {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                sqlite3_close_v2(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// Owned RAII prepared SQLite3 statement (`sqlite3_finalize` guaranteed on Drop).
pub struct SqliteStmt<'conn> {
    raw: *mut sqlite3_stmt,
    _conn: &'conn SqliteConn,
}

impl Drop for SqliteStmt<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                sqlite3_finalize(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// Dynamic cell value read directly from an active SQLite3 row.
#[derive(Debug, Clone)]
pub enum SqliteVal {
    Null,
    Int64(i64),
    Float64(f64),
    Text(String),
    Blob(Vec<u8>),
}

/// Encodes a local OS path as an RFC 8089 SQLite URI (`file:///C:/...`) with query parameters.
pub fn path_to_sqlite_uri(path: &Path, immutable: bool) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    let mut encoded = String::with_capacity(raw.len() + 32);

    if let Some(unc) = raw.strip_prefix("//") {
        encoded.push_str("file://");
        percent_encode_uri_path(unc, &mut encoded);
    } else if raw.starts_with('/') {
        encoded.push_str("file://");
        percent_encode_uri_path(&raw, &mut encoded);
    } else {
        encoded.push_str("file:///");
        percent_encode_uri_path(&raw, &mut encoded);
    }

    if immutable {
        encoded.push_str("?mode=ro&immutable=1");
    } else {
        encoded.push_str("?mode=ro");
    }
    encoded
}

fn percent_encode_uri_path(input: &str, out: &mut String) {
    for ch in input.chars() {
        match ch {
            '%' => out.push_str("%25"),
            '?' => out.push_str("%3F"),
            '#' => out.push_str("%23"),
            _ => out.push(ch),
        }
    }
}

fn escape_sql_string(s: &str) -> String {
    s.replace('\'', "''")
}

/// Quotes a SQLite identifier safely (`"foo""bar"`).
pub fn quote_ident(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

impl SqliteConn {
    fn last_error_msg(&self) -> String {
        if self.raw.is_null() {
            return "null sqlite3 connection".to_string();
        }
        unsafe {
            let ptr = sqlite3_errmsg(self.raw);
            if ptr.is_null() {
                "unknown sqlite3 error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    /// Opens an existing SQLite database strictly read-only (`?mode=ro`, falling back to
    /// `?mode=ro&immutable=1` if a read-only WAL directory cannot create `-shm`).
    pub fn open_readonly(
        path: &Path,
        profile: Option<&ResolvedCipherProfile>,
    ) -> QpeekResult<Self> {
        let try_open = |immutable: bool| -> Result<Self, (c_int, String)> {
            let uri = path_to_sqlite_uri(path, immutable);
            let c_uri = CString::new(uri)
                .map_err(|_| (SQLITE_CANTOPEN, "path contains interior NUL byte".to_string()))?;
            let mut db: *mut sqlite3 = ptr::null_mut();
            let flags = SQLITE_OPEN_READONLY | SQLITE_OPEN_URI | SQLITE_OPEN_NOMUTEX;
            let rc = unsafe { sqlite3_open_v2(c_uri.as_ptr(), &mut db, flags, ptr::null()) };
            let conn = Self { raw: db };
            if rc != SQLITE_OK {
                let msg = conn.last_error_msg();
                return Err((rc, msg));
            }
            let _ = conn.exec("PRAGMA busy_timeout = 1500;");
            let _ = conn.exec("PRAGMA query_only = ON;");
            if let Some(p) = profile {
                conn.apply_cipher_profile(p)
                    .map_err(|e| (SQLITE_NOTADB, e.to_string()))?;
            }
            Ok(conn)
        };

        match try_open(false) {
            Ok(conn) => {
                // Verify readability (catches read-only WAL `-shm` creation failures early!)
                if conn.verify_readable().is_ok() {
                    return Ok(conn);
                }
                drop(conn);
                // Retry with `immutable=1` for read-only media / locked WAL folders
                match try_open(true) {
                    Ok(imm_conn) => {
                        if let Err((rc, msg)) = imm_conn.verify_readable() {
                            if rc == SQLITE_NOTADB || msg.to_ascii_lowercase().contains("not a database")
                            {
                                return Err(QpeekError::EncryptedDatabase(path.to_path_buf()));
                            }
                            return Err(QpeekError::engine("SQLite", msg));
                        }
                        Ok(imm_conn)
                    }
                    Err((rc, msg)) => {
                        if rc == SQLITE_NOTADB || msg.to_ascii_lowercase().contains("not a database")
                        {
                            Err(QpeekError::EncryptedDatabase(path.to_path_buf()))
                        } else {
                            Err(QpeekError::engine("SQLite", msg))
                        }
                    }
                }
            }
            Err((rc, msg)) if matches!(rc, SQLITE_CANTOPEN | SQLITE_READONLY | SQLITE_IOERR) => {
                match try_open(true) {
                    Ok(imm_conn) => {
                        if let Err((rc2, msg2)) = imm_conn.verify_readable() {
                            if rc2 == SQLITE_NOTADB
                                || msg2.to_ascii_lowercase().contains("not a database")
                            {
                                return Err(QpeekError::EncryptedDatabase(path.to_path_buf()));
                            }
                            return Err(QpeekError::engine("SQLite", msg2));
                        }
                        Ok(imm_conn)
                    }
                    Err(_) => Err(QpeekError::engine("SQLite", msg)),
                }
            }
            Err((rc, msg)) => {
                if rc == SQLITE_NOTADB {
                    Err(QpeekError::EncryptedDatabase(path.to_path_buf()))
                } else {
                    Err(QpeekError::engine("SQLite", msg))
                }
            }
        }
    }

    /// Opens an in-memory read-only SQLite database from an already decompressed byte slice
    /// (used for `.sqlite.gz` / `.db.zst` without writing temporary files to disk).
    pub fn open_memory_readonly(
        bytes: &[u8],
        path_for_err: &Path,
        profile: Option<&ResolvedCipherProfile>,
    ) -> QpeekResult<Self> {
        let c_mem = CString::new(":memory:").unwrap();
        let mut db: *mut sqlite3 = ptr::null_mut();
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_MEMORY | SQLITE_OPEN_NOMUTEX;
        let rc = unsafe { sqlite3_open_v2(c_mem.as_ptr(), &mut db, flags, ptr::null()) };
        let conn = Self { raw: db };
        if rc != SQLITE_OK {
            return Err(QpeekError::engine("SQLite", conn.last_error_msg()));
        }

        if !bytes.is_empty() {
            let buf = unsafe { sqlite3_malloc64(bytes.len() as u64) as *mut c_uchar };
            if buf.is_null() {
                return Err(QpeekError::engine(
                    "SQLite",
                    "failed to allocate SQLite memory buffer",
                ));
            }
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
            }
            let main_c = CString::new("main").unwrap();
            let rc_des = unsafe {
                sqlite3_deserialize(
                    conn.raw,
                    main_c.as_ptr(),
                    buf,
                    bytes.len() as i64,
                    bytes.len() as i64,
                    SQLITE_DESERIALIZE_FREEONCLOSE | SQLITE_DESERIALIZE_READONLY,
                )
            };
            if rc_des != SQLITE_OK {
                unsafe {
                    sqlite3_free(buf as *mut c_void);
                }
                return Err(QpeekError::engine("SQLite", conn.last_error_msg()));
            }
        }

        let _ = conn.exec("PRAGMA query_only = ON;");
        if let Some(p) = profile {
            conn.apply_cipher_profile(p)?;
        }
        if let Err((rc_v, msg)) = conn.verify_readable() {
            if rc_v == SQLITE_NOTADB || msg.to_ascii_lowercase().contains("not a database") {
                return Err(QpeekError::EncryptedDatabase(path_for_err.to_path_buf()));
            }
            return Err(QpeekError::engine("SQLite", msg));
        }
        Ok(conn)
    }

    /// Probes candidate `sqlite3mc` cipher profiles in priority order until `sqlite_master` decrypts cleanly.
    pub fn probe_and_unlock(
        path: &Path,
        mem_bytes: Option<&[u8]>,
        key_cfg: &SqliteKeyConfig,
    ) -> QpeekResult<ResolvedCipherProfile> {
        let candidates = ResolvedCipherProfile::candidates_for(key_cfg);
        let mut last_err = "Incorrect password or unsupported cipher".to_string();

        for cand in candidates {
            let opened = match mem_bytes {
                Some(b) => Self::open_memory_readonly(b, path, Some(&cand)),
                None => Self::open_readonly(path, Some(&cand)),
            };
            match opened {
                Ok(_conn) => return Ok(cand),
                Err(e) => {
                    last_err = e.to_string();
                }
            }
        }

        Err(QpeekError::engine(
            "SQLite",
            format!(
                "Failed to decrypt database with cipher '{}': incorrect password or mismatched cipher ({last_err})",
                key_cfg.cipher.label()
            ),
        ))
    }

    pub fn apply_cipher_profile(&self, profile: &ResolvedCipherProfile) -> QpeekResult<()> {
        self.exec(&format!("PRAGMA cipher = '{}';", profile.cipher_name))?;
        if let Some(leg) = profile.legacy {
            self.exec(&format!("PRAGMA legacy = {leg};"))?;
        }

        let trimmed = profile.passphrase.trim();
        let key_sql = if profile.is_raw_hex {
            let hex_only = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
                .unwrap_or(trimmed);
            format!("PRAGMA key = \"x'{}'\";", escape_sql_string(hex_only))
        } else {
            format!("PRAGMA key = '{}';", escape_sql_string(&profile.passphrase))
        };
        self.exec(&key_sql)?;
        Ok(())
    }

    fn verify_readable(&self) -> Result<(), (c_int, String)> {
        let c_sql = CString::new("SELECT count(*) FROM sqlite_master;").unwrap();
        let mut stmt: *mut sqlite3_stmt = ptr::null_mut();
        let rc = unsafe {
            sqlite3_prepare_v2(self.raw, c_sql.as_ptr(), -1, &mut stmt, ptr::null_mut())
        };
        if rc != SQLITE_OK {
            return Err((rc, self.last_error_msg()));
        }
        let step_rc = unsafe { sqlite3_step(stmt) };
        unsafe {
            sqlite3_finalize(stmt);
        }
        if step_rc == SQLITE_ROW || step_rc == SQLITE_DONE {
            Ok(())
        } else {
            Err((step_rc, self.last_error_msg()))
        }
    }

    pub fn exec(&self, sql: &str) -> QpeekResult<()> {
        let c_sql = CString::new(sql)
            .map_err(|_| QpeekError::engine("SQLite", "SQL contains interior NUL byte"))?;
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let rc = unsafe {
            sqlite3_exec(self.raw, c_sql.as_ptr(), None, ptr::null_mut(), &mut err_ptr)
        };
        if rc != SQLITE_OK {
            let msg = if !err_ptr.is_null() {
                let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
                unsafe {
                    sqlite3_free(err_ptr as *mut c_void);
                }
                s
            } else {
                self.last_error_msg()
            };
            return Err(QpeekError::engine("SQLite", msg));
        }
        Ok(())
    }

    pub fn prepare(&self, sql: &str) -> QpeekResult<SqliteStmt<'_>> {
        let c_sql = CString::new(sql)
            .map_err(|_| QpeekError::engine("SQLite", "SQL contains interior NUL byte"))?;
        let mut stmt: *mut sqlite3_stmt = ptr::null_mut();
        let rc = unsafe {
            sqlite3_prepare_v2(self.raw, c_sql.as_ptr(), -1, &mut stmt, ptr::null_mut())
        };
        if rc != SQLITE_OK || stmt.is_null() {
            return Err(QpeekError::engine("SQLite", self.last_error_msg()));
        }
        Ok(SqliteStmt {
            raw: stmt,
            _conn: self,
        })
    }

    pub fn query_scalar_i64(&self, sql: &str) -> QpeekResult<Option<i64>> {
        let mut stmt = self.prepare(sql)?;
        if stmt.step()? {
            Ok(match stmt.value(0) {
                SqliteVal::Int64(v) => Some(v),
                SqliteVal::Float64(v) => Some(v as i64),
                _ => None,
            })
        } else {
            Ok(None)
        }
    }

    pub fn query_scalar_string(&self, sql: &str) -> QpeekResult<Option<String>> {
        let mut stmt = self.prepare(sql)?;
        if stmt.step()? {
            Ok(match stmt.value(0) {
                SqliteVal::Null => None,
                SqliteVal::Int64(v) => Some(v.to_string()),
                SqliteVal::Float64(v) => Some(v.to_string()),
                SqliteVal::Text(s) => Some(s),
                SqliteVal::Blob(b) => Some(format!("<{} bytes>", b.len())),
            })
        } else {
            Ok(None)
        }
    }

    /// Test-only helper to create plaintext or multi-cipher encrypted SQLite databases.
    #[cfg(test)]
    pub fn open_readwrite_for_test(path: &Path) -> QpeekResult<Self> {
        let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();
        let mut db: *mut sqlite3 = ptr::null_mut();
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX;
        let rc = unsafe { sqlite3_open_v2(c_path.as_ptr(), &mut db, flags, ptr::null()) };
        let conn = Self { raw: db };
        if rc != SQLITE_OK {
            return Err(QpeekError::engine("SQLite", conn.last_error_msg()));
        }
        Ok(conn)
    }
}

impl SqliteStmt<'_> {
    pub fn bind_i64(&mut self, index_1_based: c_int, value: i64) -> QpeekResult<()> {
        let rc = unsafe { sqlite3_bind_int64(self.raw, index_1_based, value) };
        if rc != SQLITE_OK {
            return Err(QpeekError::engine("SQLite", self._conn.last_error_msg()));
        }
        Ok(())
    }

    /// Advances to the next row. Returns `Ok(true)` if a row is ready, `Ok(false)` on `SQLITE_DONE`.
    pub fn step(&mut self) -> QpeekResult<bool> {
        let rc = unsafe { sqlite3_step(self.raw) };
        match rc {
            SQLITE_ROW => Ok(true),
            SQLITE_DONE => Ok(false),
            SQLITE_BUSY | SQLITE_LOCKED => Err(QpeekError::engine(
                "SQLite",
                "database is temporarily locked by another writer",
            )),
            _ => Err(QpeekError::engine("SQLite", self._conn.last_error_msg())),
        }
    }

    pub fn column_count(&self) -> usize {
        unsafe { sqlite3_column_count(self.raw).max(0) as usize }
    }

    pub fn column_name(&self, col: usize) -> String {
        unsafe {
            let ptr = sqlite3_column_name(self.raw, col as c_int);
            if ptr.is_null() {
                format!("col_{col}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    pub fn column_type(&self, col: usize) -> c_int {
        unsafe { sqlite3_column_type(self.raw, col as c_int) }
    }

    pub fn value(&self, col: usize) -> SqliteVal {
        let c = col as c_int;
        match self.column_type(col) {
            SQLITE_NULL => SqliteVal::Null,
            SQLITE_INTEGER => SqliteVal::Int64(unsafe { sqlite3_column_int64(self.raw, c) }),
            SQLITE_FLOAT => SqliteVal::Float64(unsafe { sqlite3_column_double(self.raw, c) }),
            SQLITE_TEXT => unsafe {
                let len = sqlite3_column_bytes(self.raw, c).max(0) as usize;
                let ptr = sqlite3_column_text(self.raw, c);
                if ptr.is_null() || len == 0 {
                    SqliteVal::Text(String::new())
                } else {
                    let slice = std::slice::from_raw_parts(ptr, len);
                    SqliteVal::Text(String::from_utf8_lossy(slice).into_owned())
                }
            },
            SQLITE_BLOB => unsafe {
                let len = sqlite3_column_bytes(self.raw, c).max(0) as usize;
                let ptr = sqlite3_column_blob(self.raw, c) as *const u8;
                if ptr.is_null() || len == 0 {
                    SqliteVal::Blob(Vec::new())
                } else {
                    SqliteVal::Blob(std::slice::from_raw_parts(ptr, len).to_vec())
                }
            },
            _ => SqliteVal::Null,
        }
    }

    pub fn value_as_f64(&self, col: usize) -> f64 {
        let c = col as c_int;
        match self.column_type(col) {
            SQLITE_INTEGER => unsafe { sqlite3_column_int64(self.raw, c) as f64 },
            SQLITE_FLOAT => unsafe { sqlite3_column_double(self.raw, c) },
            SQLITE_TEXT => match self.value(col) {
                SqliteVal::Text(s) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
                _ => f64::NAN,
            },
            _ => f64::NAN,
        }
    }

    pub fn value_as_opt_i64(&self, col: usize) -> Option<i64> {
        let c = col as c_int;
        match self.column_type(col) {
            SQLITE_INTEGER => Some(unsafe { sqlite3_column_int64(self.raw, c) }),
            SQLITE_FLOAT => {
                let v = unsafe { sqlite3_column_double(self.raw, c) };
                v.is_finite().then_some(v as i64)
            }
            _ => None,
        }
    }
}
