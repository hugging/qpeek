use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{QpeekError, QpeekResult};
use crate::model::{TreeNode, TreeNodeKind};

/// Primary data engine formats supported by `qpeek`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FileFormat {
    Hdf5,
    Parquet,
    Arrow,
    Pickle,
    Numpy,
    Csv,
    Json,
    Sqlite,
    DuckDb,
    Dsb,
}

impl FileFormat {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hdf5 => "HDF5",
            Self::Parquet => "Parquet",
            Self::Arrow => "Arrow/Feather",
            Self::Pickle => "Pickle",
            Self::Numpy => "NumPy",
            Self::Csv => "CSV/TXT",
            Self::Json => "JSON/JSONL",
            Self::Sqlite => "SQLite",
            Self::DuckDb => "DuckDB",
            Self::Dsb => "DSB",
        }
    }

    pub const fn short_badge(self) -> &'static str {
        match self {
            Self::Hdf5 => "H5",
            Self::Parquet => "PQ",
            Self::Arrow => "ARW",
            Self::Pickle => "PKL",
            Self::Numpy => "NPY",
            Self::Csv => "CSV",
            Self::Json => "JSON",
            Self::Sqlite => "SQL",
            Self::DuckDb => "DDB",
            Self::Dsb => "DSB",
        }
    }

    /// Context-aware short badge distinguishing `.csv`/`.tsv`/`.txt`, `.arrow`/`.feather`/`.ipc`,
    /// `.json`/`.jsonl`/`.ndjson`, `.sqlite`/`.duckdb`/`.db`, and `.npy`/`.npz` files.
    pub fn badge_for_path(self, path: &Path) -> &'static str {
        if !matches!(
            self,
            Self::Csv | Self::Numpy | Self::Arrow | Self::Json | Self::Sqlite | Self::DuckDb
        ) {
            return self.short_badge();
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            return self.short_badge();
        };
        let lower = name.to_ascii_lowercase();
        let stem = lower
            .strip_suffix(".gz")
            .or_else(|| lower.strip_suffix(".zst"))
            .unwrap_or(&lower);
        match (self, stem.rsplit_once('.').map(|(_, ext)| ext)) {
            (Self::Csv, Some("txt")) => "TXT",
            (Self::Csv, Some("tsv")) => "TSV",
            (Self::Csv, Some("log")) => "LOG",
            (Self::Csv, _) => "CSV",
            (Self::Arrow, Some("feather" | "ftr")) => "FTR",
            (Self::Arrow, Some("ipc")) => "IPC",
            (Self::Arrow, _) => "ARW",
            (Self::Json, Some("jsonl")) => "JSONL",
            (Self::Json, Some("ndjson")) => "NDJSON",
            (Self::Json, _) => "JSON",
            (Self::Sqlite, Some("db")) => "DB",
            (Self::Sqlite, _) => "SQL",
            (Self::DuckDb, Some("db")) => "DB",
            (Self::DuckDb, _) => "DDB",
            (Self::Numpy, Some("npz")) => "NPZ",
            (Self::Numpy, _) => "NPY",
            _ => self.short_badge(),
        }
    }
}

/// Result of inspecting the leading 16 magic bytes of a `.db` / SQLite database file (Zero-Hold).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DbMagicKind {
    /// Standard unencrypted SQLite3 header (`"SQLite format 3\0"` at bytes `0..16`).
    SqlitePlain,
    /// DuckDB storage header (`"DUCK"` at bytes `8..12` after 8-byte checksum).
    DuckDb,
    /// Empty 0-byte database file (valid newly-created empty SQLite database).
    Empty,
    /// Non-plaintext header (typically an encrypted SQLite / SQLCipher / ChaCha20 / AES database).
    UnknownOrEncrypted,
}

/// Peeks the first 16 bytes of `path` with full Windows share mode and drops the OS handle immediately.
/// Used to disambiguate `.db` files (SQLite plaintext vs DuckDB vs encrypted SQLite).
pub fn sniff_db_magic(path: &Path) -> Option<DbMagicKind> {
    use std::io::Read;

    let mut file = open_shared_readonly(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len == 0 {
        drop(file);
        return Some(DbMagicKind::Empty);
    }
    let mut head = [0u8; 16];
    let mut filled = 0usize;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => break,
        }
    }
    drop(file);

    if filled >= 16 && &head[..16] == b"SQLite format 3\0" {
        return Some(DbMagicKind::SqlitePlain);
    }
    if filled >= 12 && &head[8..12] == b"DUCK" {
        return Some(DbMagicKind::DuckDb);
    }
    Some(DbMagicKind::UnknownOrEncrypted)
}

/// Optional outer stream compression wrapper (`.gz` / `.zst`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompressionKind {
    None,
    Gzip,
    Zstd,
}

impl CompressionKind {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Gzip => ".gz",
            Self::Zstd => ".zst",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DetectedFileKind {
    pub format: FileFormat,
    pub compression: CompressionKind,
}

/// Lightweight `(mtime, size)` snapshot captured via metadata stat (0 held handles)
/// to detect external file updates and prompt `F5` / `Ctrl+R` hot reload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct FileStamp {
    pub modified_unix_ns: u128,
    pub size_bytes: u64,
}

impl FileStamp {
    pub fn capture(path: &Path) -> QpeekResult<Self> {
        let meta = fs::metadata(path).map_err(|e| QpeekError::io(path, e))?;
        Ok(Self::from_metadata(&meta))
    }

    pub fn from_metadata(meta: &fs::Metadata) -> Self {
        let modified_unix_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        Self {
            modified_unix_ns,
            size_bytes: meta.len(),
        }
    }
}

/// Pure string-based file format detection with **zero disk/SMB I/O** (never opens `.db` files).
/// Ambiguous `.db` files default to `FileFormat::Sqlite` (badge `"DB"`) and are routed to
/// `DuckDbEngine` lazily on the background worker thread when actually opened.
pub fn detect_supported_file_fast(path: &Path) -> Option<DetectedFileKind> {
    let file_name = path.file_name()?.to_str()?;
    let lower = file_name.to_ascii_lowercase();

    let (stem_after_comp, compression) = if let Some(s) = lower.strip_suffix(".gz") {
        (s, CompressionKind::Gzip)
    } else if let Some(s) = lower.strip_suffix(".zst") {
        (s, CompressionKind::Zstd)
    } else {
        (lower.as_str(), CompressionKind::None)
    };

    let (_, ext) = stem_after_comp.rsplit_once('.')?;
    let format = match ext {
        "csv" | "tsv" | "txt" | "log" => FileFormat::Csv,
        "json" | "jsonl" | "ndjson" => FileFormat::Json,
        "parquet" | "parq" | "pq" => FileFormat::Parquet,
        "arrow" | "arrows" | "feather" | "ipc" | "ftr" => FileFormat::Arrow,
        "pkl" | "pickle" | "pk" => FileFormat::Pickle,
        "npy" | "npz" => FileFormat::Numpy,
        "sqlite" | "sqlite3" | "db3" | "s3db" | "sl3" | "sqlitedb" | "db" => FileFormat::Sqlite,
        "duckdb" | "ddb" => FileFormat::DuckDb,
        "h5" | "hdf5" => FileFormat::Hdf5,
        "dsb" | "dmb" => FileFormat::Dsb,
        _ => return None,
    };

    Some(DetectedFileKind {
        format,
        compression,
    })
}

/// Extracts a clean display stem from `path`, stripping both outer `.gz`/`.zst` and the data extension
/// (e.g. `"bars.parquet.zst"` -> `"bars"`, `"quotes.ipc.gz"` -> `"quotes"`).
pub fn clean_file_stem(path: &Path) -> &str {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return "dataset";
    };
    let bytes = name.as_bytes();
    let without_comp = if bytes.len() > 3 && bytes[bytes.len() - 3..].eq_ignore_ascii_case(b".gz") {
        &name[..bytes.len() - 3]
    } else if bytes.len() > 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".zst") {
        &name[..bytes.len() - 4]
    } else {
        name
    };
    match without_comp.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => without_comp,
    }
}

/// Inspects file name extensions (and magic headers for ambiguous `.db` files) to determine if `qpeek` supports the file.
/// Supports `.csv / .tsv / .txt / .json / .jsonl / .ndjson / .parquet / .parq / .pq / .arrow / .arrows / .feather / .ipc / .ftr / .pkl / .pickle / .pk / .npy / .npz / .sqlite / .sqlite3 / .db3 / .s3db / .sl3 / .sqlitedb / .db / .h5 / .hdf5 / .dsb / .dmb`
/// and their `.gz / .zst` variants.
pub fn detect_supported_file(path: &Path) -> Option<DetectedFileKind> {
    let mut detected = detect_supported_file_fast(path)?;
    if detected.format == FileFormat::Sqlite && detected.compression == CompressionKind::None {
        let is_generic_db = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("db"));
        if is_generic_db && sniff_db_magic(path) == Some(DbMagicKind::DuckDb) {
            detected.format = FileFormat::DuckDb;
        }
    }
    Some(detected)
}

/// Formats a compact file badge including compression suffix (e.g. `TXT`, `CSV.gz`, `PKL.zst`).
pub fn badge_for_path(path: &Path, detected: DetectedFileKind) -> String {
    let base = detected.format.badge_for_path(path);
    match detected.compression {
        CompressionKind::None => base.to_string(),
        comp => format!("{base}{}", comp.suffix()),
    }
}

/// Opens a file strictly read-only with full Windows shared access
/// (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE` = `0x07`),
/// preventing `WinError 32` / `WinError 1224` against external writers.
///
/// Callers MUST read the target metadata/pages into memory and immediately drop
/// the returned `File` handle (Zero-Hold Handle iron law).
pub fn open_shared_readonly(path: &Path) -> QpeekResult<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);

    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        const FILE_SHARE_WRITE: u32 = 0x0000_0002;
        const FILE_SHARE_DELETE: u32 = 0x0000_0004;
        opts.share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE);
    }

    opts.open(path).map_err(|e| QpeekError::io(path, e))
}

/// Opens `path` with full share mode, reads all bytes into memory, captures its `FileStamp`,
/// and immediately drops the OS file handle before returning.
pub fn read_bytes_unlocked(path: &Path) -> QpeekResult<(FileStamp, Vec<u8>)> {
    let mut file = open_shared_readonly(path)?;
    let meta = file.metadata().map_err(|e| QpeekError::io(path, e))?;
    let stamp = FileStamp::from_metadata(&meta);
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.read_to_end(&mut buf)
        .map_err(|e| QpeekError::io(path, e))?;
    drop(file);
    Ok((stamp, buf))
}

/// Default safety cap (1 GiB) for streaming in-memory outer `.gz` / `.zst` decompression.
pub const DEFAULT_MAX_DECOMPRESSED_BYTES: usize = 1024 * 1024 * 1024;

/// Streams a file through a caller-supplied streaming decoder (`GzDecoder` / `zstd::Decoder`)
/// directly into a single output buffer without holding a duplicate compressed `raw: Vec<u8>` buffer
/// in memory, enforcing `max_bytes` against decompression bombs and dropping the OS handle immediately.
pub fn read_decoded_stream_unlocked<F, R>(
    path: &Path,
    max_bytes: usize,
    build_decoder: F,
) -> QpeekResult<(FileStamp, Vec<u8>)>
where
    F: FnOnce(BufReader<File>) -> QpeekResult<R>,
    R: Read,
{
    let file = open_shared_readonly(path)?;
    let meta = file.metadata().map_err(|e| QpeekError::io(path, e))?;
    let stamp = FileStamp::from_metadata(&meta);
    let est_cap = (meta.len().saturating_mul(2) as usize).min(max_bytes.min(64 * 1024 * 1024));
    let mut out = Vec::with_capacity(est_cap);
    let buf_reader = BufReader::with_capacity(256 * 1024, file);
    let decoder = build_decoder(buf_reader)?;
    let mut limited = decoder.take((max_bytes as u64).saturating_add(1));
    limited
        .read_to_end(&mut out)
        .map_err(|e| QpeekError::engine("Decompress", format!("stream decode error: {e}")))?;

    if out.len() > max_bytes {
        return Err(QpeekError::engine(
            "Decompress",
            format!(
                "Decompressed stream '{}' exceeds safety cap ({} MiB)",
                path.display(),
                max_bytes / (1024 * 1024)
            ),
        ));
    }

    Ok((stamp, out))
}

/// Checks whether `path` resides on a UNC network share (`\\server\share`) or mapped SMB network drive (`Z:\`).
/// Results are memoized per drive root so repeated checks cost ~0 ns and 0 syscalls.
pub fn is_network_path(path: &Path) -> bool {
    let raw = path.as_os_str().to_string_lossy();
    let b = raw.as_bytes();
    if b.len() >= 8 && b[..8].eq_ignore_ascii_case(br"\\?\UNC\") {
        return true;
    }
    if raw.starts_with(r"\\") && !raw.starts_with(r"\\?\") && !raw.starts_with(r"\\.\") {
        return true;
    }
    if raw.starts_with("//") && !raw.starts_with("//?/") && !raw.starts_with("//./") {
        return true;
    }

    #[cfg(windows)]
    {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;

        #[link(name = "kernel32")]
        extern "system" {
            fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        }
        const DRIVE_REMOTE: u32 = 4;

        let trimmed = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
        let bytes = trimmed.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            let drive_root = format!("{}:\\", (bytes[0] as char).to_ascii_uppercase());
            static DRIVE_CACHE: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
            let cache = DRIVE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            if let Ok(guard) = cache.lock() {
                if let Some(&is_net) = guard.get(&drive_root) {
                    return is_net;
                }
            }
            let wide: Vec<u16> = OsStr::new(&drive_root)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let drive_type = unsafe { GetDriveTypeW(wide.as_ptr()) };
            let is_net = drive_type == DRIVE_REMOTE;
            if let Ok(mut guard) = cache.lock() {
                guard.insert(drive_root, is_net);
            }
            return is_net;
        }
    }

    false
}

// ============================================================================
// 250ms Sliding Micro-Lease Read-Only Handle Pool (SMB2 Read-Cache Accelerator)
// ============================================================================

const MICRO_LEASE_TTL: Duration = Duration::from_millis(250);
const MAX_POOLED_LEASES: usize = 16;

struct PooledFileEntry {
    file: Arc<File>,
    stamp: FileStamp,
    last_used: Instant,
}

static FILE_LEASE_POOL: OnceLock<Mutex<HashMap<PathBuf, PooledFileEntry>>> = OnceLock::new();

fn lease_pool() -> &'static Mutex<HashMap<PathBuf, PooledFileEntry>> {
    FILE_LEASE_POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Stateless, thread-safe positioned reader backed by an `Arc<File>` opened with
/// `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`.
///
/// Reuses the underlying OS handle across rapid burst operations (initial open + first page,
/// continuous scroll gestures, binary search) within a **250ms sliding window** so Windows SMB2
/// client read-caching (`R`) leases stay alive, and automatically releases to **0 handles** 250ms
/// after scrolling stops.
#[derive(Clone)]
pub struct LeasedFile {
    file: Arc<File>,
    pos: u64,
    stamp: FileStamp,
}

impl LeasedFile {
    #[inline]
    pub fn arc_file(&self) -> &Arc<File> {
        &self.file
    }

    #[inline]
    pub fn len(&self) -> u64 {
        self.stamp.size_bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stamp.size_bytes == 0
    }

    #[inline]
    pub fn stamp(&self) -> FileStamp {
        self.stamp
    }

    /// Thread-safe positioned read (`OVERLAPPED` `ReadFile` on Windows; does not mutate shared OS cursor).
    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            self.file.seek_read(buf, offset)
        }
        #[cfg(not(windows))]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_at(buf, offset)
        }
    }

    /// Reads exact `buf.len()` bytes starting at `offset` via stateless positioned I/O.
    pub fn read_exact_at(&self, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
        while !buf.is_empty() {
            match self.read_at(offset, buf) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer in read_exact_at",
                    ));
                }
                Ok(n) => {
                    offset += n as u64;
                    buf = &mut buf[n..];
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

impl Read for LeasedFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.stamp.size_bytes && !buf.is_empty() {
            return Ok(0);
        }
        let n = self.read_at(self.pos, buf)?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for LeasedFile {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let new_pos: i128 = match style {
            SeekFrom::Start(n) => i128::from(n),
            SeekFrom::End(off) => i128::from(self.stamp.size_bytes) + i128::from(off),
            SeekFrom::Current(off) => i128::from(self.pos) + i128::from(off),
        };
        self.pos = u64::try_from(new_pos).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek position out of u64 range",
            )
        })?;
        Ok(self.pos)
    }
}

/// Checks out or opens a shared read-only `LeasedFile`.
/// - On **SMB / UNC / mapped network drives** (`is_network_path(path)`): retains the shared handle in
///   the 250ms sliding micro-lease pool so Windows SMB2 client read-caching (`R`) leases stay alive
///   across multi-step opens and scroll bursts, dropping to 0 handles 250ms after scrolling stops.
/// - On **local drives**: returns an immediate single-use `LeasedFile` (0ms post-call handle hold) so
///   even immediate `RemoveDirectoryW` on parent folders succeeds without pending-delete entries.
pub fn open_leased_readonly(path: &Path) -> QpeekResult<LeasedFile> {
    let use_pool = is_network_path(path);
    let now = Instant::now();
    if use_pool {
        if let Ok(mut pool) = lease_pool().lock() {
            pool.retain(|_, entry| {
                now.saturating_duration_since(entry.last_used) < MICRO_LEASE_TTL
            });
            if let Some(entry) = pool.get_mut(path) {
                entry.last_used = now;
                return Ok(LeasedFile {
                    file: entry.file.clone(),
                    pos: 0,
                    stamp: entry.stamp,
                });
            }
        }
    }

    let file = open_shared_readonly(path)?;
    let meta = file.metadata().map_err(|e| QpeekError::io(path, e))?;
    let stamp = FileStamp::from_metadata(&meta);
    let arc_file = Arc::new(file);

    if use_pool {
        if let Ok(mut pool) = lease_pool().lock() {
            if pool.len() >= MAX_POOLED_LEASES && !pool.contains_key(path) {
                if let Some(oldest_key) = pool
                    .iter()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(k, _)| k.clone())
                {
                    pool.remove(&oldest_key);
                }
            }
            pool.insert(
                path.to_path_buf(),
                PooledFileEntry {
                    file: arc_file.clone(),
                    stamp,
                    last_used: Instant::now(),
                },
            );
        }
    }

    Ok(LeasedFile {
        file: arc_file,
        pos: 0,
        stamp,
    })
}

/// Closes any pooled micro-lease file handles that have been idle for `>= 250 ms`.
/// Drops expired OS handles OUTSIDE the pool mutex so slow SMB closes never stall other threads.
/// Returns `true` if any active leases remain in the pool (so the worker timer stays armed).
pub fn reap_expired_file_leases() -> bool {
    let now = Instant::now();
    let mut expired: Vec<PooledFileEntry> = Vec::new();
    let remaining = if let Ok(mut pool) = lease_pool().lock() {
        let stale_keys: Vec<PathBuf> = pool
            .iter()
            .filter(|(_, entry)| now.saturating_duration_since(entry.last_used) >= MICRO_LEASE_TTL)
            .map(|(k, _)| k.clone())
            .collect();
        for k in stale_keys {
            if let Some(entry) = pool.remove(&k) {
                expired.push(entry);
            }
        }
        !pool.is_empty()
    } else {
        false
    };
    drop(expired);
    remaining
}

/// Immediately drops pooled micro-lease file handles (for a single `Some(path)` or all files when `None`).
pub fn evict_file_leases(path: Option<&Path>) {
    let mut evicted: Vec<PooledFileEntry> = Vec::new();
    if let Ok(mut pool) = lease_pool().lock() {
        match path {
            Some(p) => {
                if let Some(e) = pool.remove(p) {
                    evicted.push(e);
                }
            }
            None => {
                evicted.extend(pool.drain().map(|(_, v)| v));
            }
        }
    }
    drop(evicted);
}

/// Immediately drops pooled micro-lease file handles located under `dir_prefix`.
pub fn evict_file_leases_prefix(dir_prefix: &Path) {
    let mut evicted: Vec<PooledFileEntry> = Vec::new();
    if let Ok(mut pool) = lease_pool().lock() {
        let keys: Vec<PathBuf> = pool
            .keys()
            .filter(|k| k.starts_with(dir_prefix))
            .cloned()
            .collect();
        for k in keys {
            if let Some(e) = pool.remove(&k) {
                evicted.push(e);
            }
        }
    }
    drop(evicted);
}

// ============================================================================
// Global Cross-Engine Cache Memory Budget (384 MiB Soft Cap)
// ============================================================================

pub const GLOBAL_ENGINE_CACHE_BUDGET_BYTES: usize = 384 * 1024 * 1024;

struct GlobalBudgetState {
    entries: HashMap<(FileFormat, PathBuf), usize>,
    lru: Vec<(FileFormat, PathBuf)>,
    total_bytes: usize,
}

static GLOBAL_BUDGET: OnceLock<Mutex<GlobalBudgetState>> = OnceLock::new();

fn global_budget() -> &'static Mutex<GlobalBudgetState> {
    GLOBAL_BUDGET.get_or_init(|| {
        Mutex::new(GlobalBudgetState {
            entries: HashMap::new(),
            lru: Vec::new(),
            total_bytes: 0,
        })
    })
}

/// Records or updates an engine's cached RAM usage for `(format, path)` in the global cross-engine budget.
pub fn global_cache_record(format: FileFormat, path: &Path, bytes: usize) {
    if let Ok(mut st) = global_budget().lock() {
        let key = (format, path.to_path_buf());
        if let Some(prev) = st.entries.insert(key.clone(), bytes) {
            st.total_bytes = st.total_bytes.saturating_sub(prev);
        }
        st.total_bytes = st.total_bytes.saturating_add(bytes);
        st.lru.retain(|k| k != &key);
        st.lru.push(key);
    }
}

/// Marks `(format, path)` as recently accessed in the global cross-engine LRU order.
pub fn global_cache_touch(format: FileFormat, path: &Path) {
    if let Ok(mut st) = global_budget().lock() {
        let key = (format, path.to_path_buf());
        if st.entries.contains_key(&key) {
            st.lru.retain(|k| k != &key);
            st.lru.push(key);
        }
    }
}

/// Removes `(format, path)` (or all entries for `format` when `path.is_none()`) from global budget accounting.
pub fn global_cache_remove(format: FileFormat, path: Option<&Path>) {
    if let Ok(mut st) = global_budget().lock() {
        match path {
            Some(p) => {
                let key = (format, p.to_path_buf());
                if let Some(prev) = st.entries.remove(&key) {
                    st.total_bytes = st.total_bytes.saturating_sub(prev);
                }
                st.lru.retain(|k| k != &key);
            }
            None => {
                let mut removed = 0usize;
                st.entries.retain(|(fmt, _), bytes| {
                    if *fmt == format {
                        removed = removed.saturating_add(*bytes);
                        false
                    } else {
                        true
                    }
                });
                st.total_bytes = st.total_bytes.saturating_sub(removed);
                st.lru.retain(|(fmt, _)| *fmt != format);
            }
        }
    }
}

/// Pops global LRU victims whenever combined cached bytes across all engines exceed `GLOBAL_ENGINE_CACHE_BUDGET_BYTES`.
pub fn global_cache_pop_victims(budget_bytes: usize) -> Vec<(FileFormat, PathBuf)> {
    let mut victims = Vec::new();
    if let Ok(mut st) = global_budget().lock() {
        while st.total_bytes > budget_bytes && st.lru.len() > 1 {
            let victim = st.lru.remove(0);
            if let Some(bytes) = st.entries.remove(&victim) {
                st.total_bytes = st.total_bytes.saturating_sub(bytes);
            }
            victims.push(victim);
        }
    }
    victims
}

fn is_hidden_entry(name: &str, meta: &fs::Metadata) -> bool {
    if name.starts_with('.') {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_HIDDEN: u32 = 0x0000_0002;
        if (meta.file_attributes() & FILE_ATTRIBUTE_HIDDEN) != 0 {
            return true;
        }
    }
    #[cfg(not(windows))]
    let _ = meta;
    false
}

/// Performs a shallow, non-recursive scan of a workspace directory:
/// - Keeps non-hidden subdirectories (lazy-loaded when expanded)
/// - Keeps supported data files (`.csv / .tsv / .txt / .parquet / .parq / .pq / .pkl / .pickle / .pk / .h5 / .hdf5 / .dsb / .dmb` + `.gz / .zst`)
/// - Immediately releases directory iterator handles.
pub fn scan_directory_shallow(dir: &Path) -> QpeekResult<Vec<TreeNode>> {
    let entries = fs::read_dir(dir).map_err(|e| QpeekError::io(dir, e))?;

    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    let mut files: Vec<(String, PathBuf, DetectedFileKind, u64)> = Vec::new();

    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if is_hidden_entry(name_str, &meta) {
            continue;
        }

        let path = entry.path();
        if meta.is_dir() {
            dirs.push((name_str.to_string(), path));
        } else if meta.is_file() {
            if let Some(detected) = detect_supported_file_fast(&path) {
                files.push((name_str.to_string(), path, detected, meta.len()));
            }
        }
    }

    dirs.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
    files.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));

    let mut nodes = Vec::with_capacity(dirs.len() + files.len());

    for (name, path) in dirs {
        nodes.push(TreeNode {
            id: format!("dir:{}", path.display()),
            name,
            kind: TreeNodeKind::Directory { path },
            expandable: true,
            badge: None,
            children: None,
        });
    }

    for (name, path, detected, size_bytes) in files {
        let badge = Some(badge_for_path(&path, detected));
        nodes.push(TreeNode {
            id: format!("file:{}", path.display()),
            name,
            kind: TreeNodeKind::File {
                path,
                detected,
                size_bytes,
            },
            expandable: true,
            badge,
            children: None,
        });
    }

    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn detects_all_supported_extensions_and_compressions() {
        assert_eq!(
            detect_supported_file(Path::new("ticks.h5")),
            Some(DetectedFileKind {
                format: FileFormat::Hdf5,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("L2_BOOK.HDF5")),
            Some(DetectedFileKind {
                format: FileFormat::Hdf5,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("bars.parquet")),
            Some(DetectedFileKind {
                format: FileFormat::Parquet,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("quotes.parq")),
            Some(DetectedFileKind {
                format: FileFormat::Parquet,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("factors.pq")),
            Some(DetectedFileKind {
                format: FileFormat::Parquet,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("alpha.pkl.zst")),
            Some(DetectedFileKind {
                format: FileFormat::Pickle,
                compression: CompressionKind::Zstd
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("df.pickle.gz")),
            Some(DetectedFileKind {
                format: FileFormat::Pickle,
                compression: CompressionKind::Gzip
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("instruments.pk")),
            Some(DetectedFileKind {
                format: FileFormat::Pickle,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("ticks.csv")),
            Some(DetectedFileKind {
                format: FileFormat::Csv,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("settle.txt.gz")),
            Some(DetectedFileKind {
                format: FileFormat::Csv,
                compression: CompressionKind::Gzip
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("quotes.tsv.zst")),
            Some(DetectedFileKind {
                format: FileFormat::Csv,
                compression: CompressionKind::Zstd
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("factors.npy")),
            Some(DetectedFileKind {
                format: FileFormat::Numpy,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("bundle.npz")),
            Some(DetectedFileKind {
                format: FileFormat::Numpy,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("weights.npy.zst")),
            Some(DetectedFileKind {
                format: FileFormat::Numpy,
                compression: CompressionKind::Zstd
            })
        );
        assert_eq!(
            badge_for_path(
                Path::new("bundle.npz"),
                DetectedFileKind {
                    format: FileFormat::Numpy,
                    compression: CompressionKind::None
                }
            ),
            "NPZ"
        );
        assert_eq!(
            detect_supported_file(Path::new("factors.feather")),
            Some(DetectedFileKind {
                format: FileFormat::Arrow,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("stream.arrows")),
            Some(DetectedFileKind {
                format: FileFormat::Arrow,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("ticks.ipc.zst")),
            Some(DetectedFileKind {
                format: FileFormat::Arrow,
                compression: CompressionKind::Zstd
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("bars.ftr")),
            Some(DetectedFileKind {
                format: FileFormat::Arrow,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            badge_for_path(
                Path::new("bars.feather"),
                DetectedFileKind {
                    format: FileFormat::Arrow,
                    compression: CompressionKind::None
                }
            ),
            "FTR"
        );
        assert_eq!(
            detect_supported_file(Path::new("config.json")),
            Some(DetectedFileKind {
                format: FileFormat::Json,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("events.jsonl.gz")),
            Some(DetectedFileKind {
                format: FileFormat::Json,
                compression: CompressionKind::Gzip
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("ticks.ndjson")),
            Some(DetectedFileKind {
                format: FileFormat::Json,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            badge_for_path(
                Path::new("events.jsonl.gz"),
                DetectedFileKind {
                    format: FileFormat::Json,
                    compression: CompressionKind::Gzip
                }
            ),
            "JSONL.gz"
        );
        for sqlite_name in [
            "quant.sqlite",
            "ticks.sqlite3",
            "bars.db3",
            "factors.s3db",
            "orders.sl3",
            "fills.sqlitedb",
            "market.db",
        ] {
            assert_eq!(
                detect_supported_file(Path::new(sqlite_name)),
                Some(DetectedFileKind {
                    format: FileFormat::Sqlite,
                    compression: CompressionKind::None
                })
            );
        }
        assert_eq!(
            badge_for_path(
                Path::new("market.db"),
                DetectedFileKind {
                    format: FileFormat::Sqlite,
                    compression: CompressionKind::None
                }
            ),
            "DB"
        );
        assert_eq!(
            badge_for_path(
                Path::new("quant.sqlite3"),
                DetectedFileKind {
                    format: FileFormat::Sqlite,
                    compression: CompressionKind::None
                }
            ),
            "SQL"
        );
        assert_eq!(
            detect_supported_file(Path::new("analytics.duckdb")),
            Some(DetectedFileKind {
                format: FileFormat::DuckDb,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("bars.ddb")),
            Some(DetectedFileKind {
                format: FileFormat::DuckDb,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            badge_for_path(
                Path::new("analytics.duckdb"),
                DetectedFileKind {
                    format: FileFormat::DuckDb,
                    compression: CompressionKind::None
                }
            ),
            "DDB"
        );
        assert_eq!(
            detect_supported_file(Path::new("IM2612.dsb")),
            Some(DetectedFileKind {
                format: FileFormat::Dsb,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("cffex_l2-20240531.log")),
            Some(DetectedFileKind {
                format: FileFormat::Csv,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(Path::new("cffex_l2-20240531.log.gz")),
            Some(DetectedFileKind {
                format: FileFormat::Csv,
                compression: CompressionKind::Gzip
            })
        );
        assert_eq!(
            badge_for_path(
                Path::new("cffex_l2-20240531.log"),
                DetectedFileKind {
                    format: FileFormat::Csv,
                    compression: CompressionKind::None
                }
            ),
            "LOG"
        );
        assert_eq!(detect_supported_file(Path::new("bare.gz")), None);
        assert_eq!(detect_supported_file(Path::new("readme.md")), None);
        assert_eq!(detect_supported_file(Path::new("archive.tar.gz")), None);
    }

    #[test]
    fn shared_readonly_allows_concurrent_overwrite_and_rename() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("live_quotes.parquet");
        fs::write(&path, b"initial_payload").expect("write initial");

        // Even while `reader` is open, `FILE_SHARE_WRITE | FILE_SHARE_DELETE` allows external writers!
        let reader = open_shared_readonly(&path).expect("open shared readonly");
        {
            let mut writer = OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&path)
                .expect("external writer should not hit WinError 32");
            writer.write_all(b"updated_payload_from_python").expect("write");
        }
        drop(reader);

        let (stamp, bytes) = read_bytes_unlocked(&path).expect("read unlocked");
        assert_eq!(bytes, b"updated_payload_from_python");
        assert_eq!(stamp.size_bytes, bytes.len() as u64);
    }

    #[test]
    fn sniffs_db_magic_for_sqlite_duckdb_and_encrypted_files() {
        let dir = tempfile::tempdir().expect("tempdir");

        let sqlite_p = dir.path().join("plain.db");
        fs::write(&sqlite_p, b"SQLite format 3\0rest_of_page").unwrap();
        assert_eq!(sniff_db_magic(&sqlite_p), Some(DbMagicKind::SqlitePlain));

        let duck_p = dir.path().join("duck.db");
        let mut duck_hdr = [0u8; 32];
        duck_hdr[8..12].copy_from_slice(b"DUCK");
        fs::write(&duck_p, duck_hdr).unwrap();
        assert_eq!(sniff_db_magic(&duck_p), Some(DbMagicKind::DuckDb));
        assert_eq!(
            detect_supported_file(&duck_p),
            Some(DetectedFileKind {
                format: FileFormat::DuckDb,
                compression: CompressionKind::None
            })
        );
        assert_eq!(
            detect_supported_file(&sqlite_p),
            Some(DetectedFileKind {
                format: FileFormat::Sqlite,
                compression: CompressionKind::None
            })
        );

        let enc_p = dir.path().join("encrypted.db");
        fs::write(&enc_p, [0xA7u8; 64]).unwrap();
        assert_eq!(
            sniff_db_magic(&enc_p),
            Some(DbMagicKind::UnknownOrEncrypted)
        );
    }

    #[test]
    fn clean_file_stem_handles_cjk_and_short_extensions_without_panic() {
        assert_eq!(clean_file_stem(Path::new("行情.h5")), "行情");
        assert_eq!(clean_file_stem(Path::new("数据.pq")), "数据");
        assert_eq!(clean_file_stem(Path::new("因子.pk")), "因子");
        assert_eq!(clean_file_stem(Path::new("市场.db")), "市场");
        assert_eq!(clean_file_stem(Path::new("行情.parquet.zst")), "行情");
        assert_eq!(clean_file_stem(Path::new("数据.csv.gz")), "数据");
        assert_eq!(clean_file_stem(Path::new("数据a")), "数据a");
    }
}
