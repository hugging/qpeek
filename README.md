# qpeek: Quant Peek — Fast, Read-Only, Native Quant Data Explorer

**qpeek** is a fast, strictly read-only, native Windows desktop data explorer built in Rust for quantitative research, market data inspection, and multi-gigabyte tabular datasets.

It compiles into a **single standalone executable** with **zero external runtime dependencies** — no Python installation, no WebView2/Electron, and no external HDF5 DLLs required.

---

## Highlights

- **Zero-Hold Handle (Lock-Free Read-Only)**
  - Opens files strictly read-only with full Windows shared access (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`) and `H5Pset_file_locking(..., false)` for HDF5.
  - Immediately releases OS file handles after every metadata/page read (`0` held handles at idle), never blocking external Python/C++ pipelines from overwriting, appending, or renaming live data files (`WinError 32` / `WinError 1224` safe).
  - Monitors file `(mtime, size)` via metadata stat and supports one-key lock-free hot reload (`F5` / `Ctrl+R`).
- **Native GPU-Accelerated UI**
  - Powered by `gpui` + `gpui-component` (`DirectX 12` / `DirectWrite`) with Dark & Light themes.
  - Hybrid workspace Explorer (folders + files + internal HDF5/Pickle hierarchy), single-click Preview tab reuse & double-click Pinned tabs.
- **Multi-Gigabyte & High-Width Friendly**
  - Lazy disk-backed streaming for multi-GB uncompressed Pickle files (skips large NumPy byte payloads via `seek` and slices on demand) and uncompressed CSV/DSB/Parquet/HDF5 files.
  - Deduplicated schema sharing for multi-thousand-table Pickle dictionaries, adaptive column-width `PageCache`, automatic background cache eviction on tab close, and constant-memory streaming MinMax/OHLCV chart aggregation.

---

## Supported Formats

| Format | Extensions | Engine Highlights |
| :--- | :--- | :--- |
| **CSV / TXT** | `.csv`, `.tsv`, `.txt`, `.gz`, `.zst` | SIMD (`memchr`) sparse line index, auto-sniffed delimiters (`,`, `\t`, `\|`, `;`, whitespace, line), auto/manual encodings (`UTF-8`, `UTF-16 LE/BE`, `GB18030/GBK`, `Big5`, `Shift_JIS`, `EUC-KR`, `Win-1252`), incremental tail hot reload |
| **JSON / JSONL** | `.json`, `.jsonl`, `.ndjson`, `.gz`, `.zst` | Auto-detects JSON Lines (Zero-RAM sparse line index + incremental tail hot reload) and tabular JSON (records, Pandas `split`, columnar dict, 1D/2D arrays) + interactive hierarchical tree for nested JSON documents |
| **Parquet** | `.parquet`, `.parq`, `.pq` | Pure-Rust Apache Arrow/Parquet reader (`uncompressed`, `snappy`, `zstd`, `gzip`, `lz4`), projected column/RowGroup lazy slicing, Pandas `Index`/`MultiIndex` frozen columns, Footer min/max/null stats |
| **Arrow / Feather** | `.arrow`, `.arrows`, `.feather`, `.ipc`, `.ftr`, `.gz`, `.zst` | Pure-Rust Arrow IPC File (Feather v2) & IPC Stream reader (`uncompressed`, `zstd`, `lz4`), metadata-only batch indexing, projected column lazy slicing, Pandas metadata & streaming charts |
| **Pickle** | `.pkl`, `.pickle`, `.pk`, `.gz`, `.zst` | Pure-Rust Pickle Protocol `0–5` VM + NumPy `1.x/2.x` + Pandas `1.x–3.0` (`DataFrame`, `Series`, `BlockManager`, `MultiIndex`, `Categorical`, `ArrowExtensionArray`, nullable masks), lazy disk-backed NumPy blocks, safe read-only fallback for unknown Python classes |
| **NumPy** | `.npy`, `.npz`, `.gz`, `.zst` | Native `.npy` (v1/v2/v3, C/Fortran order, 1D/2D/3D tensor slicing, structured compound dtypes, pickled `\|O` arrays) and `.npz` (ZIP/ZIP64 central directory, Zero-RAM uncompressed seek & lazy per-array DEFLATE decompression) |
| **SQLite** | `.sqlite`, `.sqlite3`, `.db3`, `.s3db`, `.sl3`, `.sqlitedb`, `.db` (+ `.gz`/`.zst`) | Pure-C statically compiled `SQLite3MultipleCiphers` (`SQLite 3.54.1`, zero OpenSSL) with automatic `.db` magic routing, Zero-Hold read-only WAL/immutable access, `O(log N)` `rowid` pagination, streaming charts, and in-memory multi-cipher unlock (`SQLCipher 1–4`, `ChaCha20/sqleet`, `wxSQLite3 AES-256/128`, `RC4`, `Ascon-128`) |
| **DuckDB** | `.duckdb`, `.ddb`, `.db` (+ `.gz`/`.zst`) | Dynamic plugin loader (`plugins\duckdb.dll`, DuckDB `v2.0.1` C API, zero main-binary bloat) with automatic `.db` `"DUCK"` magic routing, full multi-schema Tables & Views, native `DECIMAL`/`DATE`/`TIMESTAMP`/`UUID` + formatted `STRUCT`/`LIST`/`MAP`, Zero-Hold `READ_ONLY` access, and streaming charts |
| **HDF5** | `.h5`, `.hdf5` | Statically linked `libhdf5 2.2.0` with built-in `zlib`, `blosc`, `lzf`, and `zstd` filters; supports 1D/2D matrices, 1D `Compound` Tick structs, and interactive 3D tensor axis slicing |
| **WonderTrader DSB** | `.dsb`, `.dmb` (+ `.gz`/`.zst`) | Native binary decoder for WonderTrader K-Line (`WTSBarStruct`), 10-level Tick (`WTSTickStruct` with `DBL_MAX` cleaning), and L2 Order Queue / Order Detail / Transaction structs, streaming Zstd decompression + zero-RAM uncompressed seek |

---

## Interactive Views & Features

- **Table View (`Ctrl+1`)**
  - Bidirectional virtual scrolling with frozen `Index` / `timestamp` / `symbol` columns and compact auto-fitted column widths.
  - **Smart vs. Raw Formatting**: Auto-detects Unix epoch (`10/13/16/19`-digit), calendar integers (`YYYYMMDD[HHMM[SS[mmm]]]`), intraday `HHMMSSmmm`, and WonderTrader minute-bar timestamps with `UTC+8` / `UTC` toggle; removes IEEE-754 mantissa noise in Smart mode and shows exact raw values in `Raw` mode.
  - **Subtle Value Coloring (`Options → Table Value Coloring`)**: Low-saturation sequential slate-blue tint (`Tint`) and bottom micro-bars (`Bar`) with `[P2, P98]` outlier clamping, zero-centered diverging palettes synced with `Up: Red / Up: Green`, automatic date/ID column skipping, and configurable intensity (`0.15` default).
  - Rectangular cell/range selection and `Ctrl+C` TSV export for pasting directly into Excel or spreadsheets.
- **Chart View (`Ctrl+2`)**
  - **Multi-Series Line Chart**: Expandable, real-time filterable & scrollable `X` and `Y` multi-column pickers (designed for 300+ factor column tables).
  - **Candlestick (K-Line) Chart**: Auto-detects `open / high / low / close / volume` columns with configurable `Red-Up / Green-Down` vs. `Green-Up / Red-Down` palettes.
  - **Streaming MinMax Downsampling**: Automatically engages peak/valley-preserving downsampling above `5,000` rows in constant memory, plus custom `[Start .. End]` row slicing and live crosshair HUD.
- **Schema & Meta View (`Ctrl+3`)**
  - Displays dataset shape, storage/codec summary, file modification timestamp, column logical/raw types, inferred timestamp encodings, Parquet footer statistics, and HDF5/Pickle/SQLite/DuckDB/DSB attributes.
- **Windows File Associations (`Options → File Associations...`)**
  - Zero-UAC, current-user (`HKCU\Software\Classes`) file association manager with grouped checkboxes (specialized quant/binary/DB formats pre-selected; `.csv`/`.json`/`.db` opt-in), portable exe path repair, instant Explorer icon refresh (`SHChangeNotify`), one-click Windows Default Apps launcher, and clean `Unregister All` (also via `--register-assoc` / `--unregister-assoc` CLI flags).

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+O` | Open Data File(s) |
| `Ctrl+Shift+O` | Open Workspace Folder |
| `Ctrl+P` | Quick Switcher (fuzzy search files & internal datasets) |
| `Ctrl+G` | Go To Row Index or Timestamp (with binary search) |
| `Ctrl+1` / `Ctrl+2` / `Ctrl+3` | Switch between Table / Chart / Schema & Meta views |
| `Ctrl+C` | Copy selected cell/range as TSV |
| `Ctrl+W` | Close active tab (and release unused engine cache) |
| `F5` / `Ctrl+R` | Lock-free Hot Reload |
| `F1` | About `qpeek` |
| `↑` / `↓` / `PageUp` / `PageDown` | Navigate table rows |

---

## Building from Source (Windows)

### Prerequisites

- **OS**: Windows 10 / 11 (`x86_64-pc-windows-msvc`)
- **Rust**: Stable toolchain (`rustup`, Rust 1.85+) with `rust-lld`
- **Build Tools**: Visual Studio Build Tools (C++ MSVC workload), Windows 10/11 SDK (including `fxc.exe`), `CMake`, and `Ninja`

### Build & Test

```powershell
# Run all workspace unit tests
cargo test --workspace

# Build optimized standalone Release executable (~21 MiB Lite; place optional duckdb.dll under target\release\plugins\duckdb.dll)
cargo build --release -p qpeek-app

# Verify version, embedded engines, and optional DuckDB plugin
.\target\release\qpeek.exe --version
.\target\release\qpeek.exe --check-runtime

# Optional: register / unregister current-user Windows file associations (no Admin / UAC)
.\target\release\qpeek.exe --register-assoc
.\target\release\qpeek.exe --unregister-assoc
```

### Command-Line Usage

```powershell
# Launch GUI directly with one or more files or folders
qpeek.exe path\to\bars.parquet path\to\ticks.h5 path\to\workspace_dir

# Print version / verify embedded engines & static HDF5 filters
qpeek.exe --version
qpeek.exe --check-runtime
```

---

## Workspace Architecture

```text
qpeek/
├── .cargo/config.toml        # rust-lld, /OPT:REF /OPT:ICF, and C /Gw /Gy flags
├── .github/workflows/        # GitHub Actions CI & automated Windows release builds
├── assets/                   # Application .ico and mip-matched .png icons
├── Cargo.toml                # Workspace manifest & tiered Release/Dev profiles
├── Cargo.lock                # Locked dependency snapshot for reproducible builds
└── crates/
    ├── qpeek-core/           # DataSource trait, Zero-Hold I/O, formatters, streaming downsamplers, worker
    ├── qpeek-csv/            # SIMD-indexed CSV / TSV / TXT & JSON / JSONL engine
    ├── qpeek-parquet/        # Pure-Rust Parquet & Arrow IPC / Feather v2 engine
    ├── qpeek-pickle/         # Pure-Rust Pickle VM + NumPy (.npy/.npz) & Pandas reconstructor
    ├── qpeek-sqlite/         # Pure-C SQLite3MultipleCiphers engine (Zero-Hold read-only + multi-cipher unlock)
    ├── qpeek-duckdb/         # Dynamic plugins\duckdb.dll C API engine (multi-schema Tables & Views)
    ├── qpeek-hdf5/           # Static libhdf5 engine (zlib + blosc + lzf + zstd)
    ├── qpeek-dsb/            # WonderTrader DSB / DMB binary market data engine
    └── qpeek-app/            # GPUI native desktop UI (Explorer, Tabs, Table, Chart, Schema)
```

---

## Acknowledgments

- [DanielHauge/h5v](https://github.com/DanielHauge/h5v) — inspiration for static `hdf5-metno` and embedded HDF5 compression filter integration (with Zstandard filter registration following netCDF-C `H5Zzstd.c`).
- [gpui-kit](https://github.com/longbridge/gpui-kit) / [GPUI](https://www.gpui.rs/) — GPU-accelerated native desktop UI framework.
- [Apache Arrow / Parquet (`arrow-rs`)](https://github.com/apache/arrow-rs) & [hdf5-metno](https://github.com/metno/hdf5-rust) — Rust columnar and HDF5 ecosystem foundations.
- [SQLite3MultipleCiphers](https://github.com/utelle/SQLite3MultipleCiphers) — pure-C SQLite encryption extension supporting SQLCipher, ChaCha20, wxSQLite3 AES, RC4, and Ascon-128.
- [DuckDB](https://duckdb.org/) — official C API shared library dynamically loaded from `plugins\duckdb.dll`.
- [WonderTrader](https://github.com/wondertrader/wondertrader) — `.dsb` / `.dmb` binary market data format specification.

---

## License

Licensed under the [Affero Copyleft + No Claude License v1.0 (`AGPLNC-1.0`)](LICENSE) (`SPDX-License-Identifier: LicenseRef-AGPLNC-1.0` · [specification](https://github.com/hugging/agplnc)).

Third-party permissive library notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Copyright © 2026 **bwq**.
