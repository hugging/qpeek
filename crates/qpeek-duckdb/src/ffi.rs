//! Zero-dependency dynamic Win32 loader (`LoadLibraryW` / `GetProcAddress`) and safe RAII
//! wrappers around the official DuckDB C API (`plugins\duckdb.dll`).
//!
//! ABI-verified against DuckDB v2.0.1 (`duckdb.h`) and backward-compatible with DuckDB v1.2+
//! shared libraries. When `duckdb.dll` is not installed (Lite build), loading degrades cleanly
//! without crashing `qpeek.exe`.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, OnceLock};

use qpeek_core::{QpeekError, QpeekResult};

// ============================================================================
// Official DuckDB C API Constants & Structs (ABI-exact with duckdb.h v2.0.1)
// ============================================================================

pub const DUCKDB_SUCCESS: c_int = 0;

pub const DUCKDB_TYPE_INVALID: c_int = 0;
pub const DUCKDB_TYPE_BOOLEAN: c_int = 1;
pub const DUCKDB_TYPE_TINYINT: c_int = 2;
pub const DUCKDB_TYPE_SMALLINT: c_int = 3;
pub const DUCKDB_TYPE_INTEGER: c_int = 4;
pub const DUCKDB_TYPE_BIGINT: c_int = 5;
pub const DUCKDB_TYPE_UTINYINT: c_int = 6;
pub const DUCKDB_TYPE_USMALLINT: c_int = 7;
pub const DUCKDB_TYPE_UINTEGER: c_int = 8;
pub const DUCKDB_TYPE_UBIGINT: c_int = 9;
pub const DUCKDB_TYPE_FLOAT: c_int = 10;
pub const DUCKDB_TYPE_DOUBLE: c_int = 11;
pub const DUCKDB_TYPE_TIMESTAMP: c_int = 12; // microseconds
pub const DUCKDB_TYPE_DATE: c_int = 13; // days since 1970-01-01
pub const DUCKDB_TYPE_TIME: c_int = 14; // microseconds since 00:00:00
pub const DUCKDB_TYPE_INTERVAL: c_int = 15;
pub const DUCKDB_TYPE_HUGEINT: c_int = 16;
pub const DUCKDB_TYPE_VARCHAR: c_int = 17;
pub const DUCKDB_TYPE_BLOB: c_int = 18;
pub const DUCKDB_TYPE_DECIMAL: c_int = 19;
pub const DUCKDB_TYPE_TIMESTAMP_S: c_int = 20;
pub const DUCKDB_TYPE_TIMESTAMP_MS: c_int = 21;
pub const DUCKDB_TYPE_TIMESTAMP_NS: c_int = 22;
pub const DUCKDB_TYPE_ENUM: c_int = 23;
pub const DUCKDB_TYPE_LIST: c_int = 24;
pub const DUCKDB_TYPE_STRUCT: c_int = 25;
pub const DUCKDB_TYPE_MAP: c_int = 26;
pub const DUCKDB_TYPE_UUID: c_int = 27;
pub const DUCKDB_TYPE_UNION: c_int = 28;
pub const DUCKDB_TYPE_BIT: c_int = 29;
pub const DUCKDB_TYPE_TIME_TZ: c_int = 30;
pub const DUCKDB_TYPE_TIMESTAMP_TZ: c_int = 31; // microseconds
pub const DUCKDB_TYPE_UHUGEINT: c_int = 32;
pub const DUCKDB_TYPE_ARRAY: c_int = 33;
pub const DUCKDB_TYPE_BIGNUM: c_int = 35;
pub const DUCKDB_TYPE_SQLNULL: c_int = 36;
pub const DUCKDB_TYPE_TIME_NS: c_int = 39;
pub const DUCKDB_TYPE_GEOMETRY: c_int = 40;
pub const DUCKDB_TYPE_VARIANT: c_int = 41;
pub const DUCKDB_TYPE_TIMESTAMP_TZ_NS: c_int = 42;

pub type IdxT = u64;
pub type DuckDbDatabase = *mut c_void;
pub type DuckDbConnection = *mut c_void;
pub type DuckDbConfig = *mut c_void;
pub type DuckDbPreparedStatement = *mut c_void;
pub type DuckDbDataChunk = *mut c_void;
pub type DuckDbVector = *mut c_void;
pub type DuckDbLogicalType = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DuckDbResultRaw {
    pub deprecated_column_count: IdxT,
    pub deprecated_row_count: IdxT,
    pub deprecated_rows_changed: IdxT,
    pub deprecated_columns: *mut c_void,
    pub deprecated_error_message: *mut c_char,
    pub internal_data: *mut c_void,
}

impl Default for DuckDbResultRaw {
    fn default() -> Self {
        Self {
            deprecated_column_count: 0,
            deprecated_row_count: 0,
            deprecated_rows_changed: 0,
            deprecated_columns: ptr::null_mut(),
            deprecated_error_message: ptr::null_mut(),
            internal_data: ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DuckDbHugeInt {
    pub lower: u64,
    pub upper: i64,
}

impl DuckDbHugeInt {
    #[inline]
    pub fn to_i128(self) -> i128 {
        ((self.upper as i128) << 64) | (self.lower as u128 as i128)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DuckDbUHugeInt {
    pub lower: u64,
    pub upper: u64,
}

impl DuckDbUHugeInt {
    #[inline]
    pub fn to_u128(self) -> u128 {
        ((self.upper as u128) << 64) | (self.lower as u128)
    }
}

/// DuckDB inline/pointer `string_t` (16 bytes).
/// If `length <= 12`, bytes are stored inline in `rest[0..length]`.
/// Otherwise, `rest[4..12]` holds a `*const u8` pointer to `length` bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DuckDbStringT {
    pub length: u32,
    pub rest: [u8; 12],
}

impl DuckDbStringT {
    /// Safety: `self` must originate from a valid DuckDB VARCHAR or BLOB vector whose chunk is still alive.
    #[inline]
    pub unsafe fn as_bytes(&self) -> &[u8] {
        let len = self.length as usize;
        if len == 0 {
            return &[];
        }
        if len <= 12 {
            &self.rest[..len]
        } else {
            let mut ptr_bytes = [0u8; 8];
            ptr_bytes.copy_from_slice(&self.rest[4..12]);
            let data_ptr = usize::from_ne_bytes(ptr_bytes) as *const u8;
            if data_ptr.is_null() {
                &[]
            } else {
                std::slice::from_raw_parts(data_ptr, len)
            }
        }
    }
}

// ============================================================================
// Dynamic Function Pointer Table
// ============================================================================

type FnCreateConfig = unsafe extern "C" fn(*mut DuckDbConfig) -> c_int;
type FnSetConfig = unsafe extern "C" fn(DuckDbConfig, *const c_char, *const c_char) -> c_int;
type FnDestroyConfig = unsafe extern "C" fn(*mut DuckDbConfig);
type FnOpenExt =
    unsafe extern "C" fn(*const c_char, *mut DuckDbDatabase, DuckDbConfig, *mut *mut c_char) -> c_int;
type FnClose = unsafe extern "C" fn(*mut DuckDbDatabase);
type FnConnect = unsafe extern "C" fn(DuckDbDatabase, *mut DuckDbConnection) -> c_int;
type FnDisconnect = unsafe extern "C" fn(*mut DuckDbConnection);
type FnLibraryVersion = unsafe extern "C" fn() -> *const c_char;
type FnQuery = unsafe extern "C" fn(DuckDbConnection, *const c_char, *mut DuckDbResultRaw) -> c_int;
type FnPrepare =
    unsafe extern "C" fn(DuckDbConnection, *const c_char, *mut DuckDbPreparedStatement) -> c_int;
type FnPrepareError = unsafe extern "C" fn(DuckDbPreparedStatement) -> *const c_char;
type FnDestroyPrepare = unsafe extern "C" fn(*mut DuckDbPreparedStatement);
type FnBindInt64 = unsafe extern "C" fn(DuckDbPreparedStatement, IdxT, i64) -> c_int;
type FnExecutePrepared =
    unsafe extern "C" fn(DuckDbPreparedStatement, *mut DuckDbResultRaw) -> c_int;
type FnExecutePreparedStreaming =
    unsafe extern "C" fn(DuckDbPreparedStatement, *mut DuckDbResultRaw) -> c_int;
type FnDestroyResult = unsafe extern "C" fn(*mut DuckDbResultRaw);
type FnResultError = unsafe extern "C" fn(*mut DuckDbResultRaw) -> *const c_char;
type FnColumnCount = unsafe extern "C" fn(*mut DuckDbResultRaw) -> IdxT;
type FnColumnName = unsafe extern "C" fn(*mut DuckDbResultRaw, IdxT) -> *const c_char;
type FnColumnLogicalType = unsafe extern "C" fn(*mut DuckDbResultRaw, IdxT) -> DuckDbLogicalType;
type FnFetchChunk = unsafe extern "C" fn(DuckDbResultRaw) -> DuckDbDataChunk;
type FnDestroyDataChunk = unsafe extern "C" fn(*mut DuckDbDataChunk);
type FnDataChunkGetSize = unsafe extern "C" fn(DuckDbDataChunk) -> IdxT;
type FnDataChunkGetVector = unsafe extern "C" fn(DuckDbDataChunk, IdxT) -> DuckDbVector;
type FnVectorGetData = unsafe extern "C" fn(DuckDbVector) -> *mut c_void;
type FnVectorGetValidity = unsafe extern "C" fn(DuckDbVector) -> *mut u64;
type FnGetTypeId = unsafe extern "C" fn(DuckDbLogicalType) -> c_int;
type FnDecimalScale = unsafe extern "C" fn(DuckDbLogicalType) -> u8;
type FnDecimalInternalType = unsafe extern "C" fn(DuckDbLogicalType) -> c_int;
type FnDestroyLogicalType = unsafe extern "C" fn(*mut DuckDbLogicalType);
type FnFree = unsafe extern "C" fn(*mut c_void);

pub struct DuckDbApi {
    _module: *mut c_void,
    pub dll_path: PathBuf,
    pub version: String,

    create_config: FnCreateConfig,
    set_config: FnSetConfig,
    destroy_config: FnDestroyConfig,
    open_ext: FnOpenExt,
    close: FnClose,
    connect: FnConnect,
    disconnect: FnDisconnect,
    query: FnQuery,
    prepare: FnPrepare,
    prepare_error: FnPrepareError,
    destroy_prepare: FnDestroyPrepare,
    bind_int64: FnBindInt64,
    execute_prepared: FnExecutePrepared,
    execute_prepared_streaming: Option<FnExecutePreparedStreaming>,
    destroy_result: FnDestroyResult,
    result_error: FnResultError,
    column_count: FnColumnCount,
    column_name: FnColumnName,
    column_logical_type: FnColumnLogicalType,
    fetch_chunk: FnFetchChunk,
    destroy_data_chunk: FnDestroyDataChunk,
    data_chunk_get_size: FnDataChunkGetSize,
    data_chunk_get_vector: FnDataChunkGetVector,
    vector_get_data: FnVectorGetData,
    vector_get_validity: FnVectorGetValidity,
    get_type_id: FnGetTypeId,
    decimal_scale: FnDecimalScale,
    decimal_internal_type: FnDecimalInternalType,
    destroy_logical_type: FnDestroyLogicalType,
    free: FnFree,
}

// Function pointers loaded from a process-lifetime DLL are immutable and thread-safe.
unsafe impl Send for DuckDbApi {}
unsafe impl Sync for DuckDbApi {}

/// Runtime discovery status of the optional `plugins\duckdb.dll` shared library.
#[derive(Debug, Clone)]
pub enum DuckDbPluginStatus {
    Loaded { version: String, dll_path: PathBuf },
    NotFound { expected_path: PathBuf },
    LoadFailed { dll_path: PathBuf, error: String },
}

#[cfg(windows)]
mod win_loader {
    use std::ffi::OsStr;
    use std::os::raw::{c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    pub fn load_library(path: &Path) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = OsStr::new(path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            let err = unsafe { GetLastError() };
            Err(format!(
                "LoadLibraryW('{}') failed (Win32 error {err})",
                path.display()
            ))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn get_symbol<T: Copy>(
        module: *mut c_void,
        name_nul: &'static [u8],
    ) -> Result<T, String> {
        debug_assert_eq!(name_nul.last(), Some(&0));
        let ptr = GetProcAddress(module, name_nul.as_ptr() as *const c_char);
        if ptr.is_null() {
            let sym = std::str::from_utf8(&name_nul[..name_nul.len() - 1]).unwrap_or("?");
            return Err(format!("Missing required DuckDB symbol '{sym}'"));
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
    }

    pub unsafe fn try_symbol<T: Copy>(module: *mut c_void, name_nul: &'static [u8]) -> Option<T> {
        debug_assert_eq!(name_nul.last(), Some(&0));
        let ptr = GetProcAddress(module, name_nul.as_ptr() as *const c_char);
        if ptr.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
        }
    }
}

/// Primary expected plugin path next to the running executable (`<exe_dir>\plugins\duckdb.dll`).
pub fn expected_plugin_dll_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("plugins").join("duckdb.dll")))
        .unwrap_or_else(|| PathBuf::from("plugins").join("duckdb.dll"))
}

fn candidate_plugin_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();

    // 1. Explicit env override (useful in custom installations / CI)
    if let Ok(raw) = std::env::var("QPEEK_DUCKDB_DLL") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
        }
    }

    // 2. Primary location: <exe_dir>\plugins\duckdb.dll
    // 3. Fallback location: <exe_dir>\duckdb.dll
    // (Never search CWD in Release builds to prevent CWD DLL planting.)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join("plugins").join("duckdb.dll"));
            out.push(dir.join("duckdb.dll"));

            // Dev / `cargo test` fallback: walk ancestors to locate `<workspace>\target\release\plugins\duckdb.dll`
            #[cfg(any(test, debug_assertions))]
            for anc in dir.ancestors().take(6) {
                let rel_plugin = anc.join("release").join("plugins").join("duckdb.dll");
                if !out.contains(&rel_plugin) {
                    out.push(rel_plugin);
                }
                let tgt_rel_plugin = anc
                    .join("target")
                    .join("release")
                    .join("plugins")
                    .join("duckdb.dll");
                if !out.contains(&tgt_rel_plugin) {
                    out.push(tgt_rel_plugin);
                }
            }
        }
    }

    #[cfg(any(test, debug_assertions))]
    out.push(
        PathBuf::from("target")
            .join("release")
            .join("plugins")
            .join("duckdb.dll"),
    );
    out
}

#[cfg(windows)]
fn load_duckdb_api_from_path(dll_path: PathBuf) -> Result<Arc<DuckDbApi>, String> {
    let module = win_loader::load_library(&dll_path)?;
    unsafe {
        let lib_ver: FnLibraryVersion =
            win_loader::get_symbol(module, b"duckdb_library_version\0")?;
        let ver_ptr = lib_ver();
        let version = if ver_ptr.is_null() {
            "unknown".to_string()
        } else {
            CStr::from_ptr(ver_ptr).to_string_lossy().into_owned()
        };

        Ok(Arc::new(DuckDbApi {
            _module: module,
            dll_path,
            version,
            create_config: win_loader::get_symbol(module, b"duckdb_create_config\0")?,
            set_config: win_loader::get_symbol(module, b"duckdb_set_config\0")?,
            destroy_config: win_loader::get_symbol(module, b"duckdb_destroy_config\0")?,
            open_ext: win_loader::get_symbol(module, b"duckdb_open_ext\0")?,
            close: win_loader::get_symbol(module, b"duckdb_close\0")?,
            connect: win_loader::get_symbol(module, b"duckdb_connect\0")?,
            disconnect: win_loader::get_symbol(module, b"duckdb_disconnect\0")?,
            query: win_loader::get_symbol(module, b"duckdb_query\0")?,
            prepare: win_loader::get_symbol(module, b"duckdb_prepare\0")?,
            prepare_error: win_loader::get_symbol(module, b"duckdb_prepare_error\0")?,
            destroy_prepare: win_loader::get_symbol(module, b"duckdb_destroy_prepare\0")?,
            bind_int64: win_loader::get_symbol(module, b"duckdb_bind_int64\0")?,
            execute_prepared: win_loader::get_symbol(module, b"duckdb_execute_prepared\0")?,
            execute_prepared_streaming: win_loader::try_symbol(
                module,
                b"duckdb_execute_prepared_streaming\0",
            ),
            destroy_result: win_loader::get_symbol(module, b"duckdb_destroy_result\0")?,
            result_error: win_loader::get_symbol(module, b"duckdb_result_error\0")?,
            column_count: win_loader::get_symbol(module, b"duckdb_column_count\0")?,
            column_name: win_loader::get_symbol(module, b"duckdb_column_name\0")?,
            column_logical_type: win_loader::get_symbol(
                module,
                b"duckdb_column_logical_type\0",
            )?,
            fetch_chunk: win_loader::get_symbol(module, b"duckdb_fetch_chunk\0")?,
            destroy_data_chunk: win_loader::get_symbol(module, b"duckdb_destroy_data_chunk\0")?,
            data_chunk_get_size: win_loader::get_symbol(module, b"duckdb_data_chunk_get_size\0")?,
            data_chunk_get_vector: win_loader::get_symbol(
                module,
                b"duckdb_data_chunk_get_vector\0",
            )?,
            vector_get_data: win_loader::get_symbol(module, b"duckdb_vector_get_data\0")?,
            vector_get_validity: win_loader::get_symbol(
                module,
                b"duckdb_vector_get_validity\0",
            )?,
            get_type_id: win_loader::get_symbol(module, b"duckdb_get_type_id\0")?,
            decimal_scale: win_loader::get_symbol(module, b"duckdb_decimal_scale\0")?,
            decimal_internal_type: win_loader::get_symbol(
                module,
                b"duckdb_decimal_internal_type\0",
            )?,
            destroy_logical_type: win_loader::get_symbol(
                module,
                b"duckdb_destroy_logical_type\0",
            )?,
            free: win_loader::get_symbol(module, b"duckdb_free\0")?,
        }))
    }
}

static LOADED_API: OnceLock<Result<Arc<DuckDbApi>, DuckDbPluginStatus>> = OnceLock::new();

fn resolve_loaded_api() -> &'static Result<Arc<DuckDbApi>, DuckDbPluginStatus> {
    LOADED_API.get_or_init(|| {
        #[cfg(not(windows))]
        {
            return Err(DuckDbPluginStatus::NotFound {
                expected_path: expected_plugin_dll_path(),
            });
        }

        #[cfg(windows)]
        {
            for cand in candidate_plugin_paths() {
                if cand.is_file() {
                    return match load_duckdb_api_from_path(cand.clone()) {
                        Ok(api) => Ok(api),
                        Err(err) => Err(DuckDbPluginStatus::LoadFailed {
                            dll_path: cand,
                            error: err,
                        }),
                    };
                }
            }
            Err(DuckDbPluginStatus::NotFound {
                expected_path: expected_plugin_dll_path(),
            })
        }
    })
}

/// Reports whether `plugins\duckdb.dll` is currently installed and loadable.
pub fn duckdb_plugin_status() -> DuckDbPluginStatus {
    match resolve_loaded_api() {
        Ok(api) => DuckDbPluginStatus::Loaded {
            version: api.version.clone(),
            dll_path: api.dll_path.clone(),
        },
        Err(status) => status.clone(),
    }
}

/// Returns a loaded `DuckDbApi` handle or a clean actionable error explaining how to install the plugin.
pub fn get_duckdb_api() -> QpeekResult<Arc<DuckDbApi>> {
    match resolve_loaded_api() {
        Ok(api) => Ok(api.clone()),
        Err(DuckDbPluginStatus::NotFound { expected_path }) => Err(QpeekError::engine("DuckDB", format!(
            "DuckDB plugin DLL not found. Place official 'duckdb.dll' at '{}' (or download 'qpeek-windows-x64-full.zip' from GitHub Releases) and restart qpeek.",
            expected_path.display()
        ))),
        Err(DuckDbPluginStatus::LoadFailed { dll_path, error }) => Err(QpeekError::engine("DuckDB", 
            format!(
                "Failed to load DuckDB plugin '{}': {error}",
                dll_path.display()
            ),
        )),
        Err(DuckDbPluginStatus::Loaded { .. }) => unreachable!(),
    }
}

// ============================================================================
// Safe RAII Wrappers (Zero-Hold Handle Contract)
// ============================================================================

/// Transient DuckDB database + connection pair; closes BOTH immediately on `Drop`.
pub struct DuckDbConn {
    api: Arc<DuckDbApi>,
    db: DuckDbDatabase,
    conn: DuckDbConnection,
}

impl DuckDbConn {
    /// Opens `path` strictly in `READ_ONLY` mode via `duckdb_open_ext`.
    pub fn open_readonly(path: &Path) -> QpeekResult<Self> {
        let api = get_duckdb_api()?;
        Self::open_with_mode(api, path, true)
    }

    #[cfg(test)]
    pub fn open_readwrite_for_test(path: &Path) -> QpeekResult<Self> {
        let api = get_duckdb_api()?;
        Self::open_with_mode(api, path, false)
    }

    fn open_with_mode(api: Arc<DuckDbApi>, path: &Path, read_only: bool) -> QpeekResult<Self> {
        let path_str = path.to_string_lossy();
        let c_path = CString::new(path_str.as_ref())
            .map_err(|_| QpeekError::engine("DuckDB", "DuckDB path contains interior NUL byte".to_string()))?;

        let mut cfg: DuckDbConfig = ptr::null_mut();
        if unsafe { (api.create_config)(&mut cfg) } != DUCKDB_SUCCESS {
            return Err(QpeekError::engine("DuckDB", 
                "duckdb_create_config failed".to_string(),
            ));
        }

        let set_opt = |k: &str, v: &str| {
            let ck = CString::new(k).unwrap();
            let cv = CString::new(v).unwrap();
            let _ = unsafe { (api.set_config)(cfg, ck.as_ptr(), cv.as_ptr()) };
        };

        if read_only {
            set_opt("access_mode", "READ_ONLY");
        } else {
            set_opt("access_mode", "READ_WRITE");
        }
        set_opt("threads", "2");

        let mut db: DuckDbDatabase = ptr::null_mut();
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let rc = unsafe { (api.open_ext)(c_path.as_ptr(), &mut db, cfg, &mut err_ptr) };
        unsafe { (api.destroy_config)(&mut cfg) };

        if rc != DUCKDB_SUCCESS || db.is_null() {
            let raw_err = if !err_ptr.is_null() {
                let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
                unsafe { (api.free)(err_ptr as *mut c_void) };
                s
            } else {
                "duckdb_open_ext failed".to_string()
            };
            let lower = raw_err.to_ascii_lowercase();
            if read_only
                && (lower.contains("lock")
                    || lower.contains("being used by another process")
                    || lower.contains("conflicting"))
            {
                return Err(QpeekError::engine("DuckDB", format!(
                    "DuckDB file is currently locked by an active external writer ({raw_err}). Close or checkpoint the writer, then press F5 to reload."
                )));
            }
            return Err(QpeekError::engine("DuckDB", format!("DuckDB open error: {raw_err}")));
        }
        if !err_ptr.is_null() {
            unsafe { (api.free)(err_ptr as *mut c_void) };
        }

        let mut conn: DuckDbConnection = ptr::null_mut();
        let rc = unsafe { (api.connect)(db, &mut conn) };
        if rc != DUCKDB_SUCCESS || conn.is_null() {
            unsafe { (api.close)(&mut db) };
            return Err(QpeekError::engine("DuckDB", "duckdb_connect failed".to_string()));
        }

        Ok(Self { api, db, conn })
    }

    pub fn version(&self) -> &str {
        &self.api.version
    }

    pub fn query(&self, sql: &str) -> QpeekResult<DuckDbResult> {
        let c_sql = CString::new(sql)
            .map_err(|_| QpeekError::engine("DuckDB", "SQL contains interior NUL byte".to_string()))?;
        let mut raw = DuckDbResultRaw::default();
        let rc = unsafe { (self.api.query)(self.conn, c_sql.as_ptr(), &mut raw) };
        let res = DuckDbResult {
            api: self.api.clone(),
            raw,
        };
        if rc != DUCKDB_SUCCESS {
            let msg = res.error_message().unwrap_or_else(|| "DuckDB query failed".to_string());
            return Err(QpeekError::engine("DuckDB", msg));
        }
        Ok(res)
    }

    pub fn prepare(&self, sql: &str) -> QpeekResult<DuckDbPrepared> {
        let c_sql = CString::new(sql)
            .map_err(|_| QpeekError::engine("DuckDB", "SQL contains interior NUL byte".to_string()))?;
        let mut stmt: DuckDbPreparedStatement = ptr::null_mut();
        let rc = unsafe { (self.api.prepare)(self.conn, c_sql.as_ptr(), &mut stmt) };
        if rc != DUCKDB_SUCCESS || stmt.is_null() {
            let msg = if !stmt.is_null() {
                let err_p = unsafe { (self.api.prepare_error)(stmt) };
                let s = if err_p.is_null() {
                    "duckdb_prepare failed".to_string()
                } else {
                    unsafe { CStr::from_ptr(err_p).to_string_lossy().into_owned() }
                };
                unsafe { (self.api.destroy_prepare)(&mut stmt) };
                s
            } else {
                "duckdb_prepare failed".to_string()
            };
            return Err(QpeekError::engine("DuckDB", msg));
        }
        Ok(DuckDbPrepared {
            api: self.api.clone(),
            stmt,
        })
    }
}

impl Drop for DuckDbConn {
    fn drop(&mut self) {
        if !self.conn.is_null() {
            unsafe { (self.api.disconnect)(&mut self.conn) };
            self.conn = ptr::null_mut();
        }
        if !self.db.is_null() {
            unsafe { (self.api.close)(&mut self.db) };
            self.db = ptr::null_mut();
        }
    }
}

pub struct DuckDbPrepared {
    api: Arc<DuckDbApi>,
    stmt: DuckDbPreparedStatement,
}

impl DuckDbPrepared {
    pub fn bind_i64(&mut self, param_idx_1_based: u64, val: i64) -> QpeekResult<()> {
        let rc = unsafe { (self.api.bind_int64)(self.stmt, param_idx_1_based, val) };
        if rc != DUCKDB_SUCCESS {
            return Err(QpeekError::engine("DuckDB", format!(
                "duckdb_bind_int64({param_idx_1_based}) failed"
            )));
        }
        Ok(())
    }

    pub fn execute(&mut self) -> QpeekResult<DuckDbResult> {
        let mut raw = DuckDbResultRaw::default();
        let rc = unsafe { (self.api.execute_prepared)(self.stmt, &mut raw) };
        let res = DuckDbResult {
            api: self.api.clone(),
            raw,
        };
        if rc != DUCKDB_SUCCESS {
            let msg = res
                .error_message()
                .unwrap_or_else(|| "duckdb_execute_prepared failed".to_string());
            return Err(QpeekError::engine("DuckDB", msg));
        }
        Ok(res)
    }

    /// Executes as a streaming result when supported by the loaded DLL (falls back to standard execute).
    pub fn execute_streaming(&mut self) -> QpeekResult<DuckDbResult> {
        if let Some(exec_stream) = self.api.execute_prepared_streaming {
            let mut raw = DuckDbResultRaw::default();
            let rc = unsafe { exec_stream(self.stmt, &mut raw) };
            let res = DuckDbResult {
                api: self.api.clone(),
                raw,
            };
            if rc != DUCKDB_SUCCESS {
                let msg = res
                    .error_message()
                    .unwrap_or_else(|| "duckdb_execute_prepared_streaming failed".to_string());
                return Err(QpeekError::engine("DuckDB", msg));
            }
            return Ok(res);
        }
        self.execute()
    }
}

impl Drop for DuckDbPrepared {
    fn drop(&mut self) {
        if !self.stmt.is_null() {
            unsafe { (self.api.destroy_prepare)(&mut self.stmt) };
            self.stmt = ptr::null_mut();
        }
    }
}

/// Decoded DuckDB logical column type metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DuckDbTypeInfo {
    pub type_id: c_int,
    pub decimal_scale: u8,
    pub decimal_internal: c_int,
}

impl DuckDbTypeInfo {
    /// Returns true if this type should be cast to `VARCHAR` in SQL (complex/nested/exotic types).
    pub fn needs_sql_varchar_cast(self) -> bool {
        !matches!(
            self.type_id,
            DUCKDB_TYPE_BOOLEAN
                | DUCKDB_TYPE_TINYINT
                | DUCKDB_TYPE_SMALLINT
                | DUCKDB_TYPE_INTEGER
                | DUCKDB_TYPE_BIGINT
                | DUCKDB_TYPE_UTINYINT
                | DUCKDB_TYPE_USMALLINT
                | DUCKDB_TYPE_UINTEGER
                | DUCKDB_TYPE_UBIGINT
                | DUCKDB_TYPE_HUGEINT
                | DUCKDB_TYPE_UHUGEINT
                | DUCKDB_TYPE_FLOAT
                | DUCKDB_TYPE_DOUBLE
                | DUCKDB_TYPE_DECIMAL
                | DUCKDB_TYPE_DATE
                | DUCKDB_TYPE_TIMESTAMP
                | DUCKDB_TYPE_TIMESTAMP_S
                | DUCKDB_TYPE_TIMESTAMP_MS
                | DUCKDB_TYPE_TIMESTAMP_NS
                | DUCKDB_TYPE_TIMESTAMP_TZ
                | DUCKDB_TYPE_TIMESTAMP_TZ_NS
                | DUCKDB_TYPE_TIME
                | DUCKDB_TYPE_TIME_NS
                | DUCKDB_TYPE_VARCHAR
                | DUCKDB_TYPE_BLOB
                | DUCKDB_TYPE_UUID
                | DUCKDB_TYPE_SQLNULL
        )
    }
}

pub struct DuckDbResult {
    api: Arc<DuckDbApi>,
    raw: DuckDbResultRaw,
}

impl DuckDbResult {
    pub fn error_message(&self) -> Option<String> {
        let mut copy = self.raw;
        let ptr = unsafe { (self.api.result_error)(&mut copy) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() })
        }
    }

    pub fn column_count(&self) -> usize {
        let mut copy = self.raw;
        unsafe { (self.api.column_count)(&mut copy) as usize }
    }

    pub fn column_name(&self, col: usize) -> String {
        let mut copy = self.raw;
        let ptr = unsafe { (self.api.column_name)(&mut copy, col as IdxT) };
        if ptr.is_null() {
            format!("col_{col}")
        } else {
            unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
        }
    }

    pub fn column_type_info(&self, col: usize) -> DuckDbTypeInfo {
        let mut copy = self.raw;
        let mut lt = unsafe { (self.api.column_logical_type)(&mut copy, col as IdxT) };
        if lt.is_null() {
            return DuckDbTypeInfo {
                type_id: DUCKDB_TYPE_INVALID,
                decimal_scale: 0,
                decimal_internal: DUCKDB_TYPE_INVALID,
            };
        }
        let type_id = unsafe { (self.api.get_type_id)(lt) };
        let (decimal_scale, decimal_internal) = if type_id == DUCKDB_TYPE_DECIMAL {
            unsafe {
                (
                    (self.api.decimal_scale)(lt),
                    (self.api.decimal_internal_type)(lt),
                )
            }
        } else {
            (0, DUCKDB_TYPE_INVALID)
        };
        unsafe { (self.api.destroy_logical_type)(&mut lt) };
        DuckDbTypeInfo {
            type_id,
            decimal_scale,
            decimal_internal,
        }
    }

    pub fn fetch_chunk(&mut self) -> Option<DuckDbChunk> {
        let chunk = unsafe { (self.api.fetch_chunk)(self.raw) };
        if chunk.is_null() {
            return None;
        }
        let size = unsafe { (self.api.data_chunk_get_size)(chunk) as usize };
        if size == 0 {
            let mut c = chunk;
            unsafe { (self.api.destroy_data_chunk)(&mut c) };
            return None;
        }
        Some(DuckDbChunk {
            api: self.api.clone(),
            chunk,
            size,
        })
    }
}

impl Drop for DuckDbResult {
    fn drop(&mut self) {
        unsafe { (self.api.destroy_result)(&mut self.raw) };
    }
}

pub struct DuckDbChunk {
    api: Arc<DuckDbApi>,
    chunk: DuckDbDataChunk,
    size: usize,
}

impl DuckDbChunk {
    #[inline]
    pub fn len(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Returns `(data_ptr, validity_ptr)` for column `col_idx` in this chunk.
    #[inline]
    pub fn vector_ptrs(&self, col_idx: usize) -> (*const c_void, *const u64) {
        unsafe {
            let vec = (self.api.data_chunk_get_vector)(self.chunk, col_idx as IdxT);
            let data = (self.api.vector_get_data)(vec) as *const c_void;
            let validity = (self.api.vector_get_validity)(vec) as *const u64;
            (data, validity)
        }
    }
}

impl Drop for DuckDbChunk {
    fn drop(&mut self) {
        if !self.chunk.is_null() {
            unsafe { (self.api.destroy_data_chunk)(&mut self.chunk) };
            self.chunk = ptr::null_mut();
        }
    }
}

#[inline]
pub unsafe fn row_is_valid(validity: *const u64, row: usize) -> bool {
    if validity.is_null() {
        return true;
    }
    let word = *validity.add(row >> 6);
    ((word >> (row & 63)) & 1) != 0
}

/// Safely double-quotes a DuckDB identifier (`"foo""bar"`).
pub fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// Formats a DuckDB 128-bit UUID (stored with flipped sign bit in `upper` per DuckDB's `hugeint` UUID encoding).
pub fn format_duckdb_uuid(raw: DuckDbHugeInt) -> String {
    let hi = (raw.upper as u64) ^ (1u64 << 63);
    let lo = raw.lower;
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&hi.to_be_bytes());
    b[8..16].copy_from_slice(&lo.to_be_bytes());
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

/// Formats DuckDB `TIME` (microseconds since midnight) as `HH:MM:SS` or `HH:MM:SS.ffffff`.
pub fn format_duckdb_time_us(us: i64) -> String {
    let clamped = us.max(0);
    let total_secs = clamped / 1_000_000;
    let rem_us = clamped % 1_000_000;
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    if rem_us == 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else if rem_us % 1000 == 0 {
        format!("{h:02}:{m:02}:{s:02}.{:03}", rem_us / 1000)
    } else {
        format!("{h:02}:{m:02}:{s:02}.{rem_us:06}")
    }
}

/// Formats DuckDB `TIME_NS` (nanoseconds since midnight) as `HH:MM:SS` or `HH:MM:SS.nnnnnnnnn`.
pub fn format_duckdb_time_ns(ns: i64) -> String {
    let clamped = ns.max(0);
    let total_secs = clamped / 1_000_000_000;
    let rem_ns = clamped % 1_000_000_000;
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    if rem_ns == 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else if rem_ns % 1_000_000 == 0 {
        format!("{h:02}:{m:02}:{s:02}.{:03}", rem_ns / 1_000_000)
    } else {
        format!("{h:02}:{m:02}:{s:02}.{rem_ns:09}")
    }
}

/// Extracts a `f64` from a DuckDB `DECIMAL` vector element according to its physical storage type.
pub unsafe fn read_decimal_as_f64(
    data: *const c_void,
    row: usize,
    scale: u8,
    internal_type: c_int,
) -> f64 {
    let raw_int: f64 = match internal_type {
        DUCKDB_TYPE_SMALLINT => *(data as *const i16).add(row) as f64,
        DUCKDB_TYPE_INTEGER => *(data as *const i32).add(row) as f64,
        DUCKDB_TYPE_BIGINT => *(data as *const i64).add(row) as f64,
        DUCKDB_TYPE_HUGEINT => (*(data as *const DuckDbHugeInt).add(row)).to_i128() as f64,
        _ => 0.0,
    };
    if scale == 0 {
        raw_int
    } else {
        raw_int / 10f64.powi(i32::from(scale))
    }
}
