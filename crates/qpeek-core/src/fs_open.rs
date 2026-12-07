use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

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

/// Inspects file name extensions (and magic headers for ambiguous `.db` files) to determine if `qpeek` supports the file.
/// Supports `.csv / .tsv / .txt / .json / .jsonl / .ndjson / .parquet / .parq / .pq / .arrow / .arrows / .feather / .ipc / .ftr / .pkl / .pickle / .pk / .npy / .npz / .sqlite / .sqlite3 / .db3 / .s3db / .sl3 / .sqlitedb / .db / .h5 / .hdf5 / .dsb / .dmb`
/// and their `.gz / .zst` variants.
pub fn detect_supported_file(path: &Path) -> Option<DetectedFileKind> {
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
        "csv" | "tsv" | "txt" => FileFormat::Csv,
        "json" | "jsonl" | "ndjson" => FileFormat::Json,
        "parquet" | "parq" | "pq" => FileFormat::Parquet,
        "arrow" | "arrows" | "feather" | "ipc" | "ftr" => FileFormat::Arrow,
        "pkl" | "pickle" | "pk" => FileFormat::Pickle,
        "npy" | "npz" => FileFormat::Numpy,
        "sqlite" | "sqlite3" | "db3" | "s3db" | "sl3" | "sqlitedb" => FileFormat::Sqlite,
        "duckdb" | "ddb" => FileFormat::DuckDb,
        "db" => {
            if compression == CompressionKind::None
                && sniff_db_magic(path) == Some(DbMagicKind::DuckDb)
            {
                FileFormat::DuckDb
            } else {
                FileFormat::Sqlite
            }
        }
        "h5" | "hdf5" => FileFormat::Hdf5,
        "dsb" | "dmb" => FileFormat::Dsb,
        _ => return None,
    };

    Some(DetectedFileKind {
        format,
        compression,
    })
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
    use std::io::Read;

    let mut file = open_shared_readonly(path)?;
    let meta = file.metadata().map_err(|e| QpeekError::io(path, e))?;
    let stamp = FileStamp::from_metadata(&meta);
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.read_to_end(&mut buf)
        .map_err(|e| QpeekError::io(path, e))?;
    drop(file);
    Ok((stamp, buf))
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
            if let Some(detected) = detect_supported_file(&path) {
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
}
