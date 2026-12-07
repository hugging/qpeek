use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, Sender};

use crate::error::QpeekError;
use crate::fs_open::{
    detect_supported_file, scan_directory_shallow, FileFormat, FileStamp,
};
use crate::model::{
    ChartDataResult, ChartSeriesRequest, DataSource, DatasetAddress, DatasetMeta, SliceRequest,
    SqliteKeyConfig, TableSlice, TreeNode,
};

/// Registry of format-specific engines (`Hdf5Engine`, `ParquetEngine`, `PickleEngine`).
#[derive(Clone, Default)]
pub struct EngineRegistry {
    engines: HashMap<FileFormat, Arc<dyn DataSource>>,
}

impl EngineRegistry {
    pub fn new() -> Self {
        Self {
            engines: HashMap::new(),
        }
    }

    pub fn register(&mut self, engine: Arc<dyn DataSource>) {
        self.engines.insert(engine.format(), engine);
    }

    pub fn get(&self, format: FileFormat) -> Option<&Arc<dyn DataSource>> {
        self.engines.get(&format)
    }

    pub fn invalidate_all(&self, path: Option<&std::path::Path>) {
        for engine in self.engines.values() {
            engine.invalidate_cache(path);
        }
    }
}

/// Commands dispatched from the GPUI main thread to the background I/O worker.
#[derive(Debug, Clone)]
pub enum WorkerRequest {
    ScanDirectory {
        request_id: u64,
        dir: PathBuf,
    },
    InspectFile {
        request_id: u64,
        path: PathBuf,
    },
    LoadDatasetMeta {
        request_id: u64,
        address: DatasetAddress,
    },
    LoadTableSlice {
        request_id: u64,
        slice: SliceRequest,
    },
    LoadChartSeries {
        request_id: u64,
        chart: ChartSeriesRequest,
    },
    CheckFileStamps {
        request_id: u64,
        tracked: Vec<(PathBuf, FileStamp)>,
    },
    InvalidateCache {
        request_id: u64,
        path: Option<PathBuf>,
    },
    /// Silently evicts cached engine state (e.g. on tab close / preview switch)
    /// without broadcasting `CacheInvalidated` to reload unrelated open tabs.
    EvictCache {
        request_id: u64,
        path: Option<PathBuf>,
    },
    FindRowByTime {
        request_id: u64,
        address: DatasetAddress,
        time_col_idx: usize,
        col_schema: crate::model::ColumnSchema,
        total_rows: usize,
        query: String,
        format_opts: crate::format::FormatOptions,
    },
    /// Supplies an in-memory password & cipher to unlock an encrypted database and inspect its tree.
    UnlockDatabase {
        request_id: u64,
        path: PathBuf,
        key: SqliteKeyConfig,
    },
    Shutdown,
}

/// Asynchronous results delivered from the background I/O worker back to the UI.
#[derive(Debug)]
pub enum WorkerResponse {
    DirectoryScanned {
        request_id: u64,
        dir: PathBuf,
        result: Result<Vec<TreeNode>, String>,
    },
    FileInspected {
        request_id: u64,
        path: PathBuf,
        result: Result<(FileStamp, Vec<TreeNode>), String>,
    },
    DatabaseLocked {
        request_id: u64,
        path: PathBuf,
        message: String,
    },
    DatabaseUnlocked {
        request_id: u64,
        path: PathBuf,
        result: Result<(FileStamp, Vec<TreeNode>), String>,
    },
    DatasetMetaLoaded {
        request_id: u64,
        address: DatasetAddress,
        result: Result<DatasetMeta, String>,
    },
    TableSliceLoaded {
        request_id: u64,
        address: DatasetAddress,
        result: Result<TableSlice, String>,
    },
    ChartSeriesLoaded {
        request_id: u64,
        address: DatasetAddress,
        result: Result<ChartDataResult, String>,
    },
    FileStampsChecked {
        request_id: u64,
        changed_files: Vec<(PathBuf, FileStamp)>,
    },
    CacheInvalidated {
        request_id: u64,
        path: Option<PathBuf>,
    },
    RowTimeFound {
        request_id: u64,
        address: DatasetAddress,
        query: String,
        result: Result<Option<usize>, String>,
    },
}

/// Handle owned by the UI layer to dispatch non-blocking file/slice requests.
pub struct IoWorkerHandle {
    tx: Sender<WorkerRequest>,
    rx: Receiver<WorkerResponse>,
    next_id: AtomicU64,
    join_handle: Option<JoinHandle<()>>,
}

impl IoWorkerHandle {
    pub fn spawn(registry: EngineRegistry) -> Self {
        let (req_tx, req_rx) = crossbeam_channel::unbounded::<WorkerRequest>();
        let (resp_tx, resp_rx) = crossbeam_channel::unbounded::<WorkerResponse>();

        let join_handle = thread::Builder::new()
            .name("qpeek-io-worker".to_string())
            .spawn(move || run_worker_loop(registry, req_rx, resp_tx))
            .expect("failed to spawn qpeek-io-worker thread");

        Self {
            tx: req_tx,
            rx: resp_rx,
            next_id: AtomicU64::new(1),
            join_handle: Some(join_handle),
        }
    }

    pub fn allocate_request_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn send(&self, req: WorkerRequest) -> Result<(), String> {
        self.tx
            .send(req)
            .map_err(|_| "qpeek background I/O worker is disconnected".to_string())
    }

    pub fn receiver(&self) -> &Receiver<WorkerResponse> {
        &self.rx
    }

    pub fn drain_responses(&self) -> Vec<WorkerResponse> {
        self.rx.try_iter().collect()
    }
}

impl Drop for IoWorkerHandle {
    fn drop(&mut self) {
        let _ = self.tx.send(WorkerRequest::Shutdown);
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

fn run_worker_loop(
    registry: EngineRegistry,
    req_rx: Receiver<WorkerRequest>,
    resp_tx: Sender<WorkerResponse>,
) {
    while let Ok(req) = req_rx.recv() {
        let resp = match req {
            WorkerRequest::Shutdown => break,

            WorkerRequest::ScanDirectory { request_id, dir } => {
                let result = scan_directory_shallow(&dir).map_err(|e| e.to_string());
                WorkerResponse::DirectoryScanned {
                    request_id,
                    dir,
                    result,
                }
            }

            WorkerRequest::InspectFile { request_id, path } => {
                match detect_supported_file(&path) {
                    None => WorkerResponse::FileInspected {
                        request_id,
                        path: path.clone(),
                        result: Err(QpeekError::UnsupportedFormat(path).to_string()),
                    },
                    Some(detected) => match registry.get(detected.format) {
                        Some(engine) => match engine.inspect_file_tree(&path) {
                            Ok(ok) => WorkerResponse::FileInspected {
                                request_id,
                                path,
                                result: Ok(ok),
                            },
                            Err(QpeekError::EncryptedDatabase(locked_path)) => {
                                WorkerResponse::DatabaseLocked {
                                    request_id,
                                    path: locked_path,
                                    message: "Database is encrypted — enter password to unlock"
                                        .to_string(),
                                }
                            }
                            Err(e) => WorkerResponse::FileInspected {
                                request_id,
                                path,
                                result: Err(e.to_string()),
                            },
                        },
                        None => WorkerResponse::FileInspected {
                            request_id,
                            path,
                            result: Err(format!(
                                "No engine registered for format {}",
                                detected.format.label()
                            )),
                        },
                    },
                }
            }

            WorkerRequest::UnlockDatabase {
                request_id,
                path,
                key,
            } => {
                let result = match detect_supported_file(&path) {
                    None => Err(QpeekError::UnsupportedFormat(path.clone()).to_string()),
                    Some(detected) => match registry.get(detected.format) {
                        Some(engine) => match engine.set_database_key(&path, Some(key)) {
                            Ok(()) => match engine.inspect_file_tree(&path) {
                                Ok(ok) => Ok(ok),
                                Err(e) => {
                                    let _ = engine.set_database_key(&path, None);
                                    Err(e.to_string())
                                }
                            },
                            Err(e) => {
                                let _ = engine.set_database_key(&path, None);
                                Err(e.to_string())
                            }
                        },
                        None => Err(format!(
                            "No engine registered for format {}",
                            detected.format.label()
                        )),
                    },
                };
                WorkerResponse::DatabaseUnlocked {
                    request_id,
                    path,
                    result,
                }
            }

            WorkerRequest::LoadDatasetMeta {
                request_id,
                address,
            } => match registry.get(address.format) {
                Some(engine) => match engine.inspect_dataset_meta(&address) {
                    Ok(meta) => WorkerResponse::DatasetMetaLoaded {
                        request_id,
                        address,
                        result: Ok(meta),
                    },
                    Err(QpeekError::EncryptedDatabase(locked_path)) => {
                        WorkerResponse::DatabaseLocked {
                            request_id,
                            path: locked_path,
                            message: "Database is encrypted — enter password to unlock".to_string(),
                        }
                    }
                    Err(e) => WorkerResponse::DatasetMetaLoaded {
                        request_id,
                        address,
                        result: Err(e.to_string()),
                    },
                },
                None => WorkerResponse::DatasetMetaLoaded {
                    request_id,
                    address: address.clone(),
                    result: Err(format!(
                        "No engine registered for format {}",
                        address.format.label()
                    )),
                },
            },

            WorkerRequest::LoadTableSlice { request_id, slice } => {
                let address = slice.address.clone();
                let result = match registry.get(address.format) {
                    Some(engine) => engine.read_table_slice(&slice).map_err(|e| e.to_string()),
                    None => Err(format!(
                        "No engine registered for format {}",
                        address.format.label()
                    )),
                };
                WorkerResponse::TableSliceLoaded {
                    request_id,
                    address,
                    result,
                }
            }

            WorkerRequest::LoadChartSeries { request_id, chart } => {
                let address = chart.address.clone();
                let result = match registry.get(address.format) {
                    Some(engine) => engine.read_chart_series(&chart).map_err(|e| e.to_string()),
                    None => Err(format!(
                        "No engine registered for format {}",
                        address.format.label()
                    )),
                };
                WorkerResponse::ChartSeriesLoaded {
                    request_id,
                    address,
                    result,
                }
            }

            WorkerRequest::CheckFileStamps {
                request_id,
                tracked,
            } => {
                let mut changed_files = Vec::new();
                for (path, prev_stamp) in tracked {
                    if let Ok(cur_stamp) = FileStamp::capture(&path) {
                        if cur_stamp != prev_stamp {
                            changed_files.push((path, cur_stamp));
                        }
                    }
                }
                WorkerResponse::FileStampsChecked {
                    request_id,
                    changed_files,
                }
            }

            WorkerRequest::InvalidateCache { request_id, path } => {
                registry.invalidate_all(path.as_deref());
                WorkerResponse::CacheInvalidated { request_id, path }
            }

            WorkerRequest::EvictCache { path, .. } => {
                registry.invalidate_all(path.as_deref());
                continue;
            }

            WorkerRequest::FindRowByTime {
                request_id,
                address,
                time_col_idx,
                col_schema,
                total_rows,
                query,
                format_opts,
            } => {
                let result = match registry.get(address.format) {
                    Some(engine) => find_row_by_time_in_engine(
                        engine.as_ref(),
                        &address,
                        time_col_idx,
                        &col_schema,
                        total_rows,
                        &query,
                        format_opts,
                    ),
                    None => Err(format!(
                        "No engine registered for format {}",
                        address.format.label()
                    )),
                };
                WorkerResponse::RowTimeFound {
                    request_id,
                    address,
                    query,
                    result,
                }
            }
        };

        if resp_tx.send(resp).is_err() {
            break;
        }
    }
}

fn find_row_by_time_in_engine(
    engine: &dyn DataSource,
    address: &DatasetAddress,
    time_col_idx: usize,
    col_schema: &crate::model::ColumnSchema,
    total_rows: usize,
    query: &str,
    format_opts: crate::format::FormatOptions,
) -> Result<Option<usize>, String> {
    let needle = query.trim().to_ascii_lowercase();
    if needle.is_empty() || total_rows == 0 {
        return Ok(None);
    }

    const CHUNK: usize = 4_096;
    let mut raw_opts = format_opts;
    raw_opts.raw_mode = true;

    let read_cell_pair = |row: usize| -> Result<Option<(String, String)>, String> {
        let slice = engine
            .read_table_slice(&SliceRequest {
                address: address.clone(),
                row_offset: row,
                row_limit: 1,
                col_indices: Some(vec![time_col_idx]),
            })
            .map_err(|e| e.to_string())?;
        let Some(col) = slice.columns.first() else {
            return Ok(None);
        };
        if col.is_empty() {
            return Ok(None);
        }
        let cell = col.cell_at(0);
        let fmt = crate::format::format_cell(cell, col_schema, format_opts)
            .text
            .to_ascii_lowercase();
        let raw = crate::format::format_cell(cell, col_schema, raw_opts)
            .text
            .to_ascii_lowercase();
        Ok(Some((fmt, raw)))
    };

    // Fast path for large sorted datasets when searching by ISO date/timestamp prefix (e.g. "2026-12-04 14:59").
    let looks_iso_prefix = needle.len() >= 7
        && needle.as_bytes()[0..4].iter().all(|b| b.is_ascii_digit())
        && needle.as_bytes().get(4) == Some(&b'-');

    if total_rows > CHUNK * 2 && looks_iso_prefix {
        if let (Ok(Some((first_fmt, _))), Ok(Some((last_fmt, _)))) =
            (read_cell_pair(0), read_cell_pair(total_rows - 1))
        {
            if !first_fmt.is_empty() && first_fmt <= last_fmt {
                // Binary search the first row with formatted_time >= needle
                let mut lo = 0usize;
                let mut hi = total_rows;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    match read_cell_pair(mid)? {
                        Some((mid_fmt, _)) if mid_fmt < needle => lo = mid + 1,
                        _ => hi = mid,
                    }
                }
                if lo < total_rows {
                    return Ok(Some(lo));
                }
                return Ok(Some(total_rows - 1));
            }
        }
    }

    // General chunked single-column scan (handles substring match like "14:59:30" and unsorted data)
    let mut offset = 0usize;
    let scan_cap = total_rows.min(1_000_000);
    while offset < scan_cap {
        let limit = CHUNK.min(scan_cap - offset);
        let slice = engine
            .read_table_slice(&SliceRequest {
                address: address.clone(),
                row_offset: offset,
                row_limit: limit,
                col_indices: Some(vec![time_col_idx]),
            })
            .map_err(|e| e.to_string())?;
        let Some(col) = slice.columns.first() else {
            break;
        };
        if col.is_empty() {
            break;
        }
        for i in 0..col.len() {
            let cell = col.cell_at(i);
            let fmt = crate::format::format_cell(cell, col_schema, format_opts).text;
            if fmt.to_ascii_lowercase().contains(&needle) {
                return Ok(Some(offset + i));
            }
            let raw = crate::format::format_cell(cell, col_schema, raw_opts).text;
            if raw.to_ascii_lowercase().contains(&needle) {
                return Ok(Some(offset + i));
            }
        }
        offset += col.len();
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;

    #[test]
    fn worker_scans_directory_and_detects_external_file_updates() {
        let temp = tempfile::tempdir().expect("tempdir");
        let h5_path = temp.path().join("quotes.h5");
        let csv_path = temp.path().join("ticks.txt");
        let md_path = temp.path().join("notes.md");
        fs::write(&h5_path, b"v1").expect("write h5");
        fs::write(&csv_path, b"a,b\n1,2\n").expect("write txt");
        fs::write(&md_path, b"ignore").expect("write md");

        let stamp_v1 = FileStamp::capture(&h5_path).expect("stamp v1");

        let worker = IoWorkerHandle::spawn(EngineRegistry::new());
        let req_id = worker.allocate_request_id();
        worker
            .send(WorkerRequest::ScanDirectory {
                request_id: req_id,
                dir: temp.path().to_path_buf(),
            })
            .expect("send scan");

        let resp = worker
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("recv scan");
        match resp {
            WorkerResponse::DirectoryScanned {
                request_id,
                result: Ok(nodes),
                ..
            } => {
                assert_eq!(request_id, req_id);
                assert_eq!(nodes.len(), 2);
                assert_eq!(nodes[0].name, "quotes.h5");
                assert_eq!(nodes[1].name, "ticks.txt");
            }
            other => panic!("unexpected response: {other:?}"),
        }

        // Simulate external Python/C++ process writing more bytes
        fs::write(&h5_path, b"v2_appended_rows").expect("write v2");
        let check_id = worker.allocate_request_id();
        worker
            .send(WorkerRequest::CheckFileStamps {
                request_id: check_id,
                tracked: vec![(h5_path.clone(), stamp_v1)],
            })
            .expect("send stamp check");

        let resp2 = worker
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("recv stamp check");
        match resp2 {
            WorkerResponse::FileStampsChecked { changed_files, .. } => {
                assert_eq!(changed_files.len(), 1);
                assert_eq!(changed_files[0].0, h5_path);
            }
            other => panic!("unexpected response: {other:?}"),
        }
    }

    struct MockTimeSource {
        rows: Vec<i64>,
    }

    impl DataSource for MockTimeSource {
        fn format(&self) -> FileFormat {
            FileFormat::Parquet
        }

        fn inspect_file_tree(
            &self,
            _path: &std::path::Path,
        ) -> crate::QpeekResult<(FileStamp, Vec<TreeNode>)> {
            Ok((FileStamp::default(), Vec::new()))
        }

        fn inspect_dataset_meta(&self, _address: &DatasetAddress) -> crate::QpeekResult<DatasetMeta> {
            Err(QpeekError::engine("mock", "unused"))
        }

        fn read_table_slice(&self, req: &SliceRequest) -> crate::QpeekResult<TableSlice> {
            let start = req.row_offset.min(self.rows.len());
            let end = (start + req.row_limit).min(self.rows.len());
            let vals = self.rows[start..end].to_vec();
            Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: FileStamp::default(),
                row_offset: start,
                row_count: vals.len(),
                total_rows: self.rows.len(),
                col_indices: vec![0],
                columns: vec![crate::ColumnData::Int64 {
                    values: vals,
                    validity: None,
                }],
            })
        }

        fn read_chart_series(
            &self,
            _req: &ChartSeriesRequest,
        ) -> crate::QpeekResult<ChartDataResult> {
            Err(QpeekError::engine("mock", "unused"))
        }
    }

    #[test]
    fn worker_finds_row_by_formatted_or_raw_timestamp_including_binary_search() {
        // 10,000 sorted 1-second bars starting at 2026-12-04 09:30:00 UTC+8 (= 1796347800 UTC)
        let base_sec: i64 = 1_796_347_800;
        let rows: Vec<i64> = (0..10_000).map(|i| base_sec + i).collect();
        let mut reg = EngineRegistry::new();
        reg.register(Arc::new(MockTimeSource { rows }));
        let worker = IoWorkerHandle::spawn(reg);

        let schema = crate::ColumnSchema {
            index: 0,
            name: "ts".to_string(),
            raw_type: "Int64".to_string(),
            logical_type: crate::LogicalType::Int64,
            role: crate::ColumnRole::Regular,
            nullable: false,
            frozen_by_default: true,
            inferred_timestamp: Some(crate::TimestampEncoding::EpochSec),
            stats: None,
        };
        let addr = DatasetAddress::new("mock.parquet", FileFormat::Parquet, "/");

        // 1. ISO prefix binary search (triggers fast path since total_rows = 10,000 > 8,192)
        // base_sec + 3600 -> 10:30:00 UTC+8
        let req1 = worker.allocate_request_id();
        worker
            .send(WorkerRequest::FindRowByTime {
                request_id: req1,
                address: addr.clone(),
                time_col_idx: 0,
                col_schema: schema.clone(),
                total_rows: 10_000,
                query: "2026-12-04 10:30:00".to_string(),
                format_opts: crate::FormatOptions::default(),
            })
            .expect("send iso find");
        match worker
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("recv iso")
        {
            WorkerResponse::RowTimeFound {
                result: Ok(Some(row)),
                ..
            } => assert_eq!(row, 3_600),
            other => panic!("unexpected response: {other:?}"),
        }

        // 2. Time-of-day substring scan ("09:31:40" -> row 100)
        let req2 = worker.allocate_request_id();
        worker
            .send(WorkerRequest::FindRowByTime {
                request_id: req2,
                address: addr,
                time_col_idx: 0,
                col_schema: schema,
                total_rows: 10_000,
                query: "09:31:40".to_string(),
                format_opts: crate::FormatOptions::default(),
            })
            .expect("send time scan");
        match worker
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("recv scan")
        {
            WorkerResponse::RowTimeFound {
                result: Ok(Some(row)),
                ..
            } => assert_eq!(row, 100),
            other => panic!("unexpected response: {other:?}"),
        }
    }
}
