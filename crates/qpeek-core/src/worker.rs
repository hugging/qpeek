use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};

use crate::error::QpeekError;
use crate::format::{format_cell, FormatOptions};
use crate::fs_open::{
    detect_supported_file_fast, evict_file_leases, evict_file_leases_prefix,
    global_cache_pop_victims, global_cache_remove, reap_expired_file_leases,
    scan_directory_shallow, sniff_db_magic, CompressionKind, DbMagicKind, FileFormat, FileStamp,
    GLOBAL_ENGINE_CACHE_BUDGET_BYTES,
};
use crate::model::{
    ChartDataResult, ChartSeriesRequest, ColumnSchema, DataSource, DatasetAddress, DatasetMeta,
    SliceRequest, SqliteKeyConfig, TableSlice, TreeNode,
};

/// Registry of format-specific engines (`Hdf5Engine`, `ParquetEngine`, `PickleEngine`, etc.).
#[derive(Clone, Default)]
pub struct EngineRegistry {
    engines: HashMap<FileFormat, Arc<dyn DataSource>>,
    db_magic_cache: Arc<Mutex<HashMap<PathBuf, FileFormat>>>,
}

impl EngineRegistry {
    pub fn new() -> Self {
        Self {
            engines: HashMap::new(),
            db_magic_cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn register(&mut self, engine: Arc<dyn DataSource>) {
        self.engines.insert(engine.format(), engine);
    }

    pub fn get(&self, format: FileFormat) -> Option<&Arc<dyn DataSource>> {
        self.engines.get(&format)
    }

    /// Lazily resolves ambiguous `.db` files (`SQLite` vs `DuckDB`) on the worker thread
    /// so UI path ingestion and SMB directory scans never open `.db` files eagerly.
    pub fn resolve_effective_format(&self, path: &Path, hint: FileFormat) -> FileFormat {
        if !matches!(hint, FileFormat::Sqlite | FileFormat::DuckDb) {
            return hint;
        }
        let is_generic_db = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("db"));
        if !is_generic_db {
            return hint;
        }
        if let Ok(guard) = self.db_magic_cache.lock() {
            if let Some(&cached) = guard.get(path) {
                return cached;
            }
        }
        match sniff_db_magic(path) {
            Some(magic) => {
                let resolved = if magic == DbMagicKind::DuckDb {
                    FileFormat::DuckDb
                } else {
                    FileFormat::Sqlite
                };
                if let Ok(mut guard) = self.db_magic_cache.lock() {
                    guard.insert(path.to_path_buf(), resolved);
                }
                resolved
            }
            None => hint,
        }
    }

    pub fn resolve_address(&self, addr: &DatasetAddress) -> DatasetAddress {
        let fmt = self.resolve_effective_format(&addr.file_path, addr.format);
        if fmt == addr.format {
            addr.clone()
        } else {
            let mut updated = addr.clone();
            updated.format = fmt;
            updated
        }
    }

    pub fn invalidate_all(&self, path: Option<&Path>) {
        evict_file_leases(path);
        if let Ok(mut guard) = self.db_magic_cache.lock() {
            match path {
                Some(p) => {
                    guard.remove(p);
                }
                None => {
                    guard.clear();
                }
            }
        }
        for (&fmt, engine) in &self.engines {
            engine.invalidate_cache(path);
            global_cache_remove(fmt, path);
        }
    }

    pub fn invalidate_prefix(&self, dir_prefix: &Path) {
        evict_file_leases_prefix(dir_prefix);
        if let Ok(mut guard) = self.db_magic_cache.lock() {
            guard.retain(|k, _| !k.starts_with(dir_prefix));
        }
        for engine in self.engines.values() {
            engine.invalidate_cache_prefix(dir_prefix);
        }
    }

    pub fn enforce_global_budget(&self) {
        for (fmt, victim_path) in global_cache_pop_victims(GLOBAL_ENGINE_CACHE_BUDGET_BYTES) {
            if let Some(engine) = self.engines.get(&fmt) {
                engine.invalidate_cache(Some(&victim_path));
            }
        }
    }
}

/// Commands dispatched from the GPUI main thread to the background I/O worker pool.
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
    /// Lazily inspects a child group inside a hierarchical container (e.g. HDF5 subgroup).
    InspectGroup {
        request_id: u64,
        node_id: String,
        address: DatasetAddress,
    },
    /// Single-pass cold open pipeline: optionally inspects file tree, loads `DatasetMeta`, and reads
    /// the initial viewport slice (`0..initial_rows`) in one continuous burst (cutting cold SMB open RTTs by 3-4×).
    OpenDatasetFast {
        meta_request_id: u64,
        slice_request_id: u64,
        tree_request_id: Option<u64>,
        address: DatasetAddress,
        initial_rows: usize,
        initial_cols: Option<Vec<usize>>,
    },
    LoadDatasetMeta {
        request_id: u64,
        address: DatasetAddress,
    },
    LoadTableSlice {
        request_id: u64,
        slice: SliceRequest,
    },
    /// Reads an arbitrary multi-page rectangular selection directly from disk/engine for lossless `Ctrl+C` TSV copy.
    CopyTableRangeTsv {
        request_id: u64,
        address: DatasetAddress,
        row_start: usize,
        row_end: usize,
        col_indices: Vec<usize>,
        schemas: Vec<ColumnSchema>,
        include_headers: bool,
        format_opts: FormatOptions,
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
    /// Silently evicts cached engine state only for files inside `dir_prefix` (e.g. removing a folder root).
    EvictCachePrefix {
        request_id: u64,
        dir_prefix: PathBuf,
    },
    FindRowByTime {
        request_id: u64,
        address: DatasetAddress,
        time_col_idx: usize,
        col_schema: ColumnSchema,
        total_rows: usize,
        query: String,
        format_opts: FormatOptions,
    },
    /// Completes deferred full-file indexing in the background (e.g. multi-GB CSV/JSONL over SMB).
    FinishBackgroundIndex {
        address: DatasetAddress,
    },
    /// Supplies an in-memory password & cipher to unlock an encrypted database and inspect its tree.
    UnlockDatabase {
        request_id: u64,
        path: PathBuf,
        key: SqliteKeyConfig,
    },
    Shutdown,
}

/// Asynchronous results delivered from the background I/O workers back to the UI.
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
    GroupInspected {
        request_id: u64,
        node_id: String,
        address: DatasetAddress,
        result: Result<Vec<TreeNode>, String>,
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
    DatasetRowCountUpdated {
        address: DatasetAddress,
        total_rows: usize,
        file_stamp: FileStamp,
        storage_summary: Option<String>,
    },
    TableSliceLoaded {
        request_id: u64,
        address: DatasetAddress,
        row_offset: usize,
        result: Result<TableSlice, String>,
    },
    TableSliceSkipped {
        request_id: u64,
        address: DatasetAddress,
        row_offset: usize,
    },
    TableRangeTsvCopied {
        request_id: u64,
        rows: usize,
        cols: usize,
        result: Result<String, String>,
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

/// Active visible row window for a dataset tab, updated on scroll in O(1) so fast workers
/// prioritize on-screen pages (LIFO) and skip obsolete intermediate scroll pages without disk I/O.
#[derive(Debug, Clone, Copy)]
struct ActiveViewport {
    vis_start_row: usize,
    vis_end_row: usize,
}

#[derive(Default)]
struct FastQueue {
    shutdown: bool,
    control_fifo: VecDeque<WorkerRequest>,
    slices_lifo: Vec<WorkerRequest>,
}

struct FastLaneShared {
    queue: Mutex<FastQueue>,
    cvar: Condvar,
    viewports: Mutex<HashMap<PathBuf, (String, ActiveViewport)>>,
}

#[derive(Default)]
struct BgQueue {
    shutdown: bool,
    tasks: VecDeque<WorkerRequest>,
}

struct BgLaneShared {
    queue: Mutex<BgQueue>,
    cvar: Condvar,
    latest_time_search_id: AtomicU64,
}

/// Handle owned by the UI layer to dispatch non-blocking file/slice/chart requests across
/// an interactive priority viewport pool (2 fast threads) and an isolated heavy background thread.
pub struct IoWorkerHandle {
    fast: Arc<FastLaneShared>,
    bg: Arc<BgLaneShared>,
    rx: Receiver<WorkerResponse>,
    next_id: AtomicU64,
    shutdown_sent: AtomicBool,
    join_handles: Vec<JoinHandle<()>>,
}

impl IoWorkerHandle {
    pub fn spawn(registry: EngineRegistry) -> Self {
        let (resp_tx, resp_rx) = crossbeam_channel::unbounded::<WorkerResponse>();

        let fast = Arc::new(FastLaneShared {
            queue: Mutex::new(FastQueue::default()),
            cvar: Condvar::new(),
            viewports: Mutex::new(HashMap::new()),
        });
        let bg = Arc::new(BgLaneShared {
            queue: Mutex::new(BgQueue::default()),
            cvar: Condvar::new(),
            latest_time_search_id: AtomicU64::new(0),
        });

        let mut join_handles = Vec::with_capacity(3);
        for idx in 0..2 {
            let reg_clone = registry.clone();
            let fast_clone = fast.clone();
            let bg_clone = bg.clone();
            let tx_clone = resp_tx.clone();
            let h = thread::Builder::new()
                .name(format!("qpeek-io-fast-{idx}"))
                .spawn(move || run_fast_worker_loop(reg_clone, fast_clone, bg_clone, tx_clone))
                .expect("failed to spawn qpeek-io-fast worker thread");
            join_handles.push(h);
        }

        {
            let reg_clone = registry;
            let bg_clone = bg.clone();
            let tx_clone = resp_tx;
            let h = thread::Builder::new()
                .name("qpeek-io-bg".to_string())
                .spawn(move || run_bg_worker_loop(reg_clone, bg_clone, tx_clone))
                .expect("failed to spawn qpeek-io-bg worker thread");
            join_handles.push(h);
        }

        Self {
            fast,
            bg,
            rx: resp_rx,
            next_id: AtomicU64::new(1),
            shutdown_sent: AtomicBool::new(false),
            join_handles,
        }
    }

    pub fn allocate_request_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Updates the currently visible row window `[vis_start_row, vis_end_row]` for `address`.
    /// Queued `LoadTableSlice` requests far outside this window are skipped immediately without I/O.
    pub fn update_active_viewport(
        &self,
        address: &DatasetAddress,
        vis_start_row: usize,
        vis_end_row: usize,
    ) {
        if let Ok(mut vp) = self.fast.viewports.lock() {
            vp.insert(
                address.file_path.clone(),
                (
                    address.internal_path.clone(),
                    ActiveViewport {
                        vis_start_row,
                        vis_end_row: vis_end_row.max(vis_start_row),
                    },
                ),
            );
        }
    }

    pub fn clear_active_viewport(&self, file_path: &Path) {
        if let Ok(mut vp) = self.fast.viewports.lock() {
            vp.remove(file_path);
        }
    }

    pub fn send(&self, req: WorkerRequest) -> Result<(), String> {
        if self.shutdown_sent.load(Ordering::Relaxed) {
            return Err("qpeek background I/O worker is shutting down".to_string());
        }

        match req {
            WorkerRequest::Shutdown => {
                self.shutdown_all();
            }
            WorkerRequest::LoadChartSeries { .. }
            | WorkerRequest::CheckFileStamps { .. }
            | WorkerRequest::FinishBackgroundIndex { .. } => {
                let mut q = self.bg.queue.lock().unwrap();
                // Coalesce superseded chart loads or stamp checks so rapid interactions never backlog
                match &req {
                    WorkerRequest::LoadChartSeries { chart, .. } => {
                        q.tasks.retain(|existing| {
                            !matches!(
                                existing,
                                WorkerRequest::LoadChartSeries { chart: prev, .. }
                                    if prev.address.file_path == chart.address.file_path
                                        && prev.address.internal_path == chart.address.internal_path
                            )
                        });
                    }
                    WorkerRequest::CheckFileStamps { .. } => {
                        q.tasks
                            .retain(|existing| !matches!(existing, WorkerRequest::CheckFileStamps { .. }));
                    }
                    WorkerRequest::FinishBackgroundIndex { address } => {
                        let already_queued = q.tasks.iter().any(|existing| {
                            matches!(
                                existing,
                                WorkerRequest::FinishBackgroundIndex { address: prev }
                                    if prev == address
                            )
                        });
                        if already_queued {
                            return Ok(());
                        }
                    }
                    _ => {}
                }
                q.tasks.push_back(req);
                self.bg.cvar.notify_one();
            }
            WorkerRequest::FindRowByTime { request_id, .. } => {
                self.bg
                    .latest_time_search_id
                    .store(request_id, Ordering::Release);
                let mut q = self.bg.queue.lock().unwrap();
                q.tasks
                    .retain(|existing| !matches!(existing, WorkerRequest::FindRowByTime { .. }));
                q.tasks.push_front(req);
                self.bg.cvar.notify_one();
            }
            WorkerRequest::LoadTableSlice { mut slice, request_id } => {
                let mut q = self.fast.queue.lock().unwrap();
                // Deduplicate identical page requests already sitting in queue, merging horizontal
                // `col_indices` projections so adjacent wide-table buckets are never dropped.
                let mut merged_cols: Option<Vec<usize>> = slice.col_indices.take();
                let mut saw_full_cols = merged_cols.is_none();
                q.slices_lifo.retain(|existing| {
                    if let WorkerRequest::LoadTableSlice { slice: prev, .. } = existing {
                        if prev.address == slice.address && prev.row_offset == slice.row_offset {
                            if !saw_full_cols {
                                match (&prev.col_indices, &mut merged_cols) {
                                    (None, _) => {
                                        saw_full_cols = true;
                                        merged_cols = None;
                                    }
                                    (Some(prev_cols), Some(cur_cols)) => {
                                        for &c in prev_cols {
                                            if !cur_cols.contains(&c) {
                                                cur_cols.push(c);
                                            }
                                        }
                                    }
                                    (Some(_), None) => {}
                                }
                            }
                            return false;
                        }
                    }
                    true
                });
                slice.col_indices = if saw_full_cols { None } else { merged_cols };
                q.slices_lifo
                    .push(WorkerRequest::LoadTableSlice { request_id, slice });
                self.fast.cvar.notify_one();
            }
            control_req => {
                let mut q = self.fast.queue.lock().unwrap();
                q.control_fifo.push_back(control_req);
                self.fast.cvar.notify_one();
            }
        }
        Ok(())
    }

    pub fn receiver(&self) -> &Receiver<WorkerResponse> {
        &self.rx
    }

    pub fn drain_responses(&self) -> Vec<WorkerResponse> {
        self.rx.try_iter().collect()
    }

    fn shutdown_all(&self) {
        if self.shutdown_sent.swap(true, Ordering::SeqCst) {
            return;
        }
        self.bg
            .latest_time_search_id
            .store(u64::MAX, Ordering::Release);
        if let Ok(mut fq) = self.fast.queue.lock() {
            fq.shutdown = true;
            self.fast.cvar.notify_all();
        }
        if let Ok(mut bq) = self.bg.queue.lock() {
            bq.shutdown = true;
            self.bg.cvar.notify_all();
        }
    }
}

impl Drop for IoWorkerHandle {
    fn drop(&mut self) {
        self.shutdown_all();
        for handle in self.join_handles.drain(..) {
            let _ = handle.join();
        }
        evict_file_leases(None);
    }
}

/// Margin around the visible viewport (`±3,072` rows = ±6 pages) kept eligible in queue;
/// queued slices outside this margin are obsolete intermediate scroll positions and skipped cleanly.
const VIEWPORT_KEEP_MARGIN_ROWS: usize = 3_072;

fn pop_next_fast_request(
    fast: &FastLaneShared,
    resp_tx: &Sender<WorkerResponse>,
) -> Option<WorkerRequest> {
    let mut has_leases = reap_expired_file_leases();
    let mut guard = fast.queue.lock().unwrap();

    loop {
        if guard.shutdown {
            return None;
        }

        // 1. Control, metadata, and cold-open requests execute immediately in FIFO order
        if let Some(req) = guard.control_fifo.pop_front() {
            return Some(req);
        }

        // 2. Pop the highest-priority valid `LoadTableSlice` in LIFO order, pruning stale scroll pages
        if !guard.slices_lifo.is_empty() {
            let vp_snapshot = fast.viewports.lock().ok().map(|g| g.clone()).unwrap_or_default();

            // Prune stale scrolled-past slices first (zero disk/SMB I/O!)
            let mut idx = guard.slices_lifo.len();
            while idx > 0 {
                idx -= 1;
                let is_stale = match &guard.slices_lifo[idx] {
                    WorkerRequest::LoadTableSlice { slice, .. } => {
                        if let Some((active_internal, vp)) =
                            vp_snapshot.get(&slice.address.file_path)
                        {
                            if active_internal == &slice.address.internal_path {
                                let keep_min =
                                    vp.vis_start_row.saturating_sub(VIEWPORT_KEEP_MARGIN_ROWS);
                                let keep_max =
                                    vp.vis_end_row.saturating_add(VIEWPORT_KEEP_MARGIN_ROWS);
                                let slice_end = slice.row_offset.saturating_add(slice.row_limit);
                                slice_end < keep_min || slice.row_offset > keep_max
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    _ => false,
                };

                if is_stale {
                    if let WorkerRequest::LoadTableSlice { request_id, slice } =
                        guard.slices_lifo.remove(idx)
                    {
                        let _ = resp_tx.send(WorkerResponse::TableSliceSkipped {
                            request_id,
                            address: slice.address,
                            row_offset: slice.row_offset,
                        });
                    }
                }
            }

            if !guard.slices_lifo.is_empty() {
                // Prefer directly visible on-screen slices (searched from back/LIFO) over prefetch slices
                let mut best_pos: Option<usize> = None;
                for i in (0..guard.slices_lifo.len()).rev() {
                    if let WorkerRequest::LoadTableSlice { slice, .. } = &guard.slices_lifo[i] {
                        if let Some((active_internal, vp)) =
                            vp_snapshot.get(&slice.address.file_path)
                        {
                            if active_internal == &slice.address.internal_path {
                                let slice_end = slice.row_offset.saturating_add(slice.row_limit);
                                if slice_end > vp.vis_start_row && slice.row_offset <= vp.vis_end_row
                                {
                                    best_pos = Some(i);
                                    break;
                                }
                            }
                        }
                    }
                }
                let chosen = best_pos.unwrap_or(guard.slices_lifo.len() - 1);
                return Some(guard.slices_lifo.remove(chosen));
            }
        }

        // 3. Park thread: if micro-leases are alive, wake in 100ms to reap expired handles
        //    OUTSIDE the queue lock; once all handles are closed, park with 0.0% idle CPU wakeups!
        if has_leases {
            let (new_guard, _) = fast
                .cvar
                .wait_timeout(guard, Duration::from_millis(100))
                .unwrap();
            drop(new_guard);
            has_leases = reap_expired_file_leases();
            guard = fast.queue.lock().unwrap();
        } else {
            let new_guard = fast.cvar.wait(guard).unwrap();
            drop(new_guard);
            has_leases = reap_expired_file_leases();
            guard = fast.queue.lock().unwrap();
        }
    }
}

fn enqueue_bg_index_if_needed(bg: &BgLaneShared, address: &DatasetAddress) {
    if matches!(address.format, FileFormat::Csv | FileFormat::Json) {
        if let Ok(mut q) = bg.queue.lock() {
            let exists = q.tasks.iter().any(|t| {
                matches!(
                    t,
                    WorkerRequest::FinishBackgroundIndex { address: prev } if prev == address
                )
            });
            if !exists {
                q.tasks.push_back(WorkerRequest::FinishBackgroundIndex {
                    address: address.clone(),
                });
                bg.cvar.notify_one();
            }
        }
    }
}

fn run_fast_worker_loop(
    registry: EngineRegistry,
    fast: Arc<FastLaneShared>,
    bg: Arc<BgLaneShared>,
    resp_tx: Sender<WorkerResponse>,
) {
    while let Some(req) = pop_next_fast_request(&fast, &resp_tx) {
        match req {
            WorkerRequest::Shutdown => break,

            WorkerRequest::ScanDirectory { request_id, dir } => {
                let result = scan_directory_shallow(&dir).map_err(|e| e.to_string());
                if resp_tx
                    .send(WorkerResponse::DirectoryScanned {
                        request_id,
                        dir,
                        result,
                    })
                    .is_err()
                {
                    break;
                }
            }

            WorkerRequest::InspectFile { request_id, path } => {
                let resp = match detect_supported_file_fast(&path) {
                    None => WorkerResponse::FileInspected {
                        request_id,
                        path: path.clone(),
                        result: Err(QpeekError::UnsupportedFormat(path).to_string()),
                    },
                    Some(detected) => {
                        let fmt = registry.resolve_effective_format(&path, detected.format);
                        match registry.get(fmt) {
                            Some(engine) => match engine.inspect_file_tree(&path) {
                                Ok(ok) => {
                                    registry.enforce_global_budget();
                                    WorkerResponse::FileInspected {
                                        request_id,
                                        path,
                                        result: Ok(ok),
                                    }
                                }
                                Err(QpeekError::EncryptedDatabase(locked_path)) => {
                                    WorkerResponse::DatabaseLocked {
                                        request_id,
                                        path: locked_path,
                                        message:
                                            "Database is encrypted — enter password to unlock"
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
                                    fmt.label()
                                )),
                            },
                        }
                    }
                };
                if resp_tx.send(resp).is_err() {
                    break;
                }
            }

            WorkerRequest::InspectGroup {
                request_id,
                node_id,
                address,
            } => {
                let resolved = registry.resolve_address(&address);
                let result = match registry.get(resolved.format) {
                    Some(engine) => engine
                        .inspect_group_children(&resolved)
                        .map_err(|e| e.to_string()),
                    None => Err(format!(
                        "No engine registered for format {}",
                        resolved.format.label()
                    )),
                };
                if resp_tx
                    .send(WorkerResponse::GroupInspected {
                        request_id,
                        node_id,
                        address: resolved,
                        result,
                    })
                    .is_err()
                {
                    break;
                }
            }

            WorkerRequest::UnlockDatabase {
                request_id,
                path,
                key,
            } => {
                let result = match detect_supported_file_fast(&path) {
                    None => Err(QpeekError::UnsupportedFormat(path.clone()).to_string()),
                    Some(detected) => {
                        let fmt = if detected.compression == CompressionKind::None {
                            registry.resolve_effective_format(&path, detected.format)
                        } else {
                            detected.format
                        };
                        match registry.get(fmt) {
                            Some(engine) => match engine.set_database_key(&path, Some(key)) {
                                Ok(()) => match engine.inspect_file_tree(&path) {
                                    Ok(ok) => {
                                        registry.enforce_global_budget();
                                        Ok(ok)
                                    }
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
                                fmt.label()
                            )),
                        }
                    }
                };
                if resp_tx
                    .send(WorkerResponse::DatabaseUnlocked {
                        request_id,
                        path,
                        result,
                    })
                    .is_err()
                {
                    break;
                }
            }

            WorkerRequest::OpenDatasetFast {
                meta_request_id,
                slice_request_id,
                tree_request_id,
                address,
                initial_rows,
                initial_cols,
            } => {
                let resolved = registry.resolve_address(&address);
                let Some(engine) = registry.get(resolved.format) else {
                    let err = format!(
                        "No engine registered for format {}",
                        resolved.format.label()
                    );
                    if let Some(tid) = tree_request_id {
                        let _ = resp_tx.send(WorkerResponse::FileInspected {
                            request_id: tid,
                            path: resolved.file_path.clone(),
                            result: Err(err.clone()),
                        });
                    }
                    let _ = resp_tx.send(WorkerResponse::DatasetMetaLoaded {
                        request_id: meta_request_id,
                        address: resolved,
                        result: Err(err),
                    });
                    continue;
                };

                if let Some(tid) = tree_request_id {
                    match engine.inspect_file_tree(&resolved.file_path) {
                        Ok(ok) => {
                            let _ = resp_tx.send(WorkerResponse::FileInspected {
                                request_id: tid,
                                path: resolved.file_path.clone(),
                                result: Ok(ok),
                            });
                        }
                        Err(QpeekError::EncryptedDatabase(locked_path)) => {
                            let _ = resp_tx.send(WorkerResponse::DatabaseLocked {
                                request_id: tid,
                                path: locked_path,
                                message: "Database is encrypted — enter password to unlock"
                                    .to_string(),
                            });
                            continue;
                        }
                        Err(e) => {
                            let _ = resp_tx.send(WorkerResponse::FileInspected {
                                request_id: tid,
                                path: resolved.file_path.clone(),
                                result: Err(e.to_string()),
                            });
                        }
                    }
                }

                match engine.inspect_dataset_meta(&resolved) {
                    Ok(meta) => {
                        let col_count = meta.col_count;
                        let row_count = meta.row_count;
                        let proj_cols = match initial_cols {
                            Some(cols) => Some(
                                cols.into_iter()
                                    .filter(|&c| c < col_count)
                                    .collect::<Vec<_>>(),
                            ),
                            None if col_count > 32 => {
                                // Project frozen columns + first 24 visible columns on initial wide-table paint!
                                let mut cols: Vec<usize> = meta
                                    .columns
                                    .iter()
                                    .filter(|c| c.frozen_by_default)
                                    .map(|c| c.index)
                                    .collect();
                                for idx in 0..col_count.min(24) {
                                    if !cols.contains(&idx) {
                                        cols.push(idx);
                                    }
                                }
                                cols.sort_unstable();
                                Some(cols)
                            }
                            None => None,
                        };

                        let _ = resp_tx.send(WorkerResponse::DatasetMetaLoaded {
                            request_id: meta_request_id,
                            address: resolved.clone(),
                            result: Ok(meta),
                        });

                        if row_count > 0 && initial_rows > 0 {
                            let slice_req = SliceRequest {
                                address: resolved.clone(),
                                row_offset: 0,
                                row_limit: initial_rows.min(row_count),
                                col_indices: proj_cols,
                            };
                            let slice_res = engine
                                .read_table_slice(&slice_req)
                                .map(|mut s| {
                                    s.compact_in_place();
                                    s
                                })
                                .map_err(|e| e.to_string());
                            let _ = resp_tx.send(WorkerResponse::TableSliceLoaded {
                                request_id: slice_request_id,
                                address: resolved.clone(),
                                row_offset: 0,
                                result: slice_res,
                            });
                        }

                        registry.enforce_global_budget();
                        enqueue_bg_index_if_needed(&bg, &resolved);
                    }
                    Err(QpeekError::EncryptedDatabase(locked_path)) => {
                        let _ = resp_tx.send(WorkerResponse::DatabaseLocked {
                            request_id: meta_request_id,
                            path: locked_path,
                            message: "Database is encrypted — enter password to unlock".to_string(),
                        });
                    }
                    Err(e) => {
                        let _ = resp_tx.send(WorkerResponse::DatasetMetaLoaded {
                            request_id: meta_request_id,
                            address: resolved,
                            result: Err(e.to_string()),
                        });
                    }
                }
            }

            WorkerRequest::LoadDatasetMeta {
                request_id,
                address,
            } => {
                let resolved = registry.resolve_address(&address);
                let resp = match registry.get(resolved.format) {
                    Some(engine) => match engine.inspect_dataset_meta(&resolved) {
                        Ok(meta) => {
                            registry.enforce_global_budget();
                            enqueue_bg_index_if_needed(&bg, &resolved);
                            WorkerResponse::DatasetMetaLoaded {
                                request_id,
                                address: resolved,
                                result: Ok(meta),
                            }
                        }
                        Err(QpeekError::EncryptedDatabase(locked_path)) => {
                            WorkerResponse::DatabaseLocked {
                                request_id,
                                path: locked_path,
                                message: "Database is encrypted — enter password to unlock"
                                    .to_string(),
                            }
                        }
                        Err(e) => WorkerResponse::DatasetMetaLoaded {
                            request_id,
                            address: resolved,
                            result: Err(e.to_string()),
                        },
                    },
                    None => WorkerResponse::DatasetMetaLoaded {
                        request_id,
                        address: resolved.clone(),
                        result: Err(format!(
                            "No engine registered for format {}",
                            resolved.format.label()
                        )),
                    },
                };
                if resp_tx.send(resp).is_err() {
                    break;
                }
            }

            WorkerRequest::LoadTableSlice {
                request_id,
                mut slice,
            } => {
                slice.address = registry.resolve_address(&slice.address);
                let address = slice.address.clone();
                let row_offset = slice.row_offset;
                let result = match registry.get(address.format) {
                    Some(engine) => engine
                        .read_table_slice(&slice)
                        .map(|mut s| {
                            s.compact_in_place();
                            s
                        })
                        .map_err(|e| e.to_string()),
                    None => Err(format!(
                        "No engine registered for format {}",
                        address.format.label()
                    )),
                };
                registry.enforce_global_budget();
                if resp_tx
                    .send(WorkerResponse::TableSliceLoaded {
                        request_id,
                        address,
                        row_offset,
                        result,
                    })
                    .is_err()
                {
                    break;
                }
            }

            WorkerRequest::CopyTableRangeTsv {
                request_id,
                address,
                row_start,
                row_end,
                col_indices,
                schemas,
                include_headers,
                format_opts,
            } => {
                let resolved = registry.resolve_address(&address);
                // `row_end` is exclusive (`[row_start..row_end)`), matching UI range planning.
                let total_req_rows = row_end.saturating_sub(row_start);
                let cols_len = col_indices.len();
                let (copied_rows, result) = match registry.get(resolved.format) {
                    Some(engine) => match build_range_tsv_from_engine(
                        engine.as_ref(),
                        &resolved,
                        row_start,
                        total_req_rows,
                        &col_indices,
                        &schemas,
                        include_headers,
                        format_opts,
                    ) {
                        Ok((actual_rows, tsv)) => (actual_rows, Ok(tsv)),
                        Err(e) => (0, Err(e)),
                    },
                    None => (
                        0,
                        Err(format!(
                            "No engine registered for format {}",
                            resolved.format.label()
                        )),
                    ),
                };
                if resp_tx
                    .send(WorkerResponse::TableRangeTsvCopied {
                        request_id,
                        rows: copied_rows,
                        cols: cols_len,
                        result,
                    })
                    .is_err()
                {
                    break;
                }
            }

            WorkerRequest::InvalidateCache { request_id, path } => {
                registry.invalidate_all(path.as_deref());
                if resp_tx
                    .send(WorkerResponse::CacheInvalidated { request_id, path })
                    .is_err()
                {
                    break;
                }
            }

            WorkerRequest::EvictCache { path, .. } => {
                registry.invalidate_all(path.as_deref());
            }

            WorkerRequest::EvictCachePrefix { dir_prefix, .. } => {
                registry.invalidate_prefix(&dir_prefix);
            }

            // Heavy requests are routed to `run_bg_worker_loop`, never here
            WorkerRequest::LoadChartSeries { .. }
            | WorkerRequest::CheckFileStamps { .. }
            | WorkerRequest::FindRowByTime { .. }
            | WorkerRequest::FinishBackgroundIndex { .. } => {}
        }
    }
}

fn pop_next_bg_request(bg: &BgLaneShared) -> Option<WorkerRequest> {
    let mut has_leases = reap_expired_file_leases();
    let mut guard = bg.queue.lock().unwrap();
    loop {
        if guard.shutdown {
            return None;
        }
        if let Some(req) = guard.tasks.pop_front() {
            return Some(req);
        }
        if has_leases {
            let (new_guard, _) = bg
                .cvar
                .wait_timeout(guard, Duration::from_millis(100))
                .unwrap();
            drop(new_guard);
            has_leases = reap_expired_file_leases();
            guard = bg.queue.lock().unwrap();
        } else {
            let new_guard = bg.cvar.wait(guard).unwrap();
            drop(new_guard);
            has_leases = reap_expired_file_leases();
            guard = bg.queue.lock().unwrap();
        }
    }
}

fn run_bg_worker_loop(
    registry: EngineRegistry,
    bg: Arc<BgLaneShared>,
    resp_tx: Sender<WorkerResponse>,
) {
    while let Some(req) = pop_next_bg_request(&bg) {
        match req {
            WorkerRequest::Shutdown => break,

            WorkerRequest::LoadChartSeries {
                request_id,
                mut chart,
            } => {
                chart.address = registry.resolve_address(&chart.address);
                let address = chart.address.clone();
                let result = match registry.get(address.format) {
                    Some(engine) => engine.read_chart_series(&chart).map_err(|e| e.to_string()),
                    None => Err(format!(
                        "No engine registered for format {}",
                        address.format.label()
                    )),
                };
                registry.enforce_global_budget();
                if resp_tx
                    .send(WorkerResponse::ChartSeriesLoaded {
                        request_id,
                        address,
                        result,
                    })
                    .is_err()
                {
                    break;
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
                if resp_tx
                    .send(WorkerResponse::FileStampsChecked {
                        request_id,
                        changed_files,
                    })
                    .is_err()
                {
                    break;
                }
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
                let resolved = registry.resolve_address(&address);
                let result = match registry.get(resolved.format) {
                    Some(engine) => find_row_by_time_in_engine(
                        engine.as_ref(),
                        &resolved,
                        time_col_idx,
                        &col_schema,
                        total_rows,
                        &query,
                        format_opts,
                        request_id,
                        &bg.latest_time_search_id,
                    ),
                    None => Err(format!(
                        "No engine registered for format {}",
                        resolved.format.label()
                    )),
                };
                if resp_tx
                    .send(WorkerResponse::RowTimeFound {
                        request_id,
                        address: resolved,
                        query,
                        result,
                    })
                    .is_err()
                {
                    break;
                }
            }

            WorkerRequest::FinishBackgroundIndex { address } => {
                let resolved = registry.resolve_address(&address);
                if let Some(engine) = registry.get(resolved.format) {
                    if let Ok(Some((total_rows, file_stamp, storage_summary))) =
                        engine.finalize_background_index(&resolved)
                    {
                        registry.enforce_global_budget();
                        let _ = resp_tx.send(WorkerResponse::DatasetRowCountUpdated {
                            address: resolved,
                            total_rows,
                            file_stamp,
                            storage_summary,
                        });
                    }
                }
            }

            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_range_tsv_from_engine(
    engine: &dyn DataSource,
    address: &DatasetAddress,
    row_start: usize,
    total_rows: usize,
    col_indices: &[usize],
    schemas: &[ColumnSchema],
    include_headers: bool,
    format_opts: FormatOptions,
) -> Result<(usize, String), String> {
    const COPY_CHUNK_ROWS: usize = 4_096;
    const MAX_CLIPBOARD_TSV_BYTES: usize = 64 * 1024 * 1024; // 64 MiB clipboard OOM safety cap

    if total_rows == 0 || col_indices.is_empty() {
        return Ok((0, String::new()));
    }

    // Resolve the exact schema for each requested source column (supports BOTH projected
    // `schemas.len() == col_indices.len()` from UI and full dataset `schemas` arrays).
    let resolved_schemas: Vec<Option<&ColumnSchema>> = col_indices
        .iter()
        .enumerate()
        .map(|(req_pos, &src_col)| {
            schemas
                .iter()
                .find(|s| s.index == src_col)
                .or_else(|| schemas.get(req_pos))
                .or_else(|| schemas.get(src_col))
        })
        .collect();

    let est_cap = total_rows
        .min(16_384)
        .saturating_mul(col_indices.len().max(1))
        .saturating_mul(12)
        .min(4 * 1024 * 1024);
    let mut out = String::with_capacity(est_cap);

    if include_headers {
        for (i, schema_opt) in resolved_schemas.iter().enumerate() {
            if i > 0 {
                out.push('\t');
            }
            if let Some(schema) = schema_opt {
                out.push_str(&schema.name);
            }
        }
        out.push_str("\r\n");
    }

    let mut offset = row_start;
    let end = row_start.saturating_add(total_rows);
    let mut copied_rows = 0usize;

    while offset < end {
        let limit = COPY_CHUNK_ROWS.min(end - offset);
        let slice = engine
            .read_table_slice(&SliceRequest {
                address: address.clone(),
                row_offset: offset,
                row_limit: limit,
                col_indices: Some(col_indices.to_vec()),
            })
            .map_err(|e| e.to_string())?;
        if slice.row_count == 0 {
            break;
        }

        // Map each requested column back to its actual position inside `slice.col_indices`
        // (preserving display order even if an engine returns columns sorted by source index).
        let pos_map: Vec<Option<usize>> = col_indices
            .iter()
            .map(|&src_col| slice.col_indices.iter().position(|&c| c == src_col))
            .collect();

        for r in 0..slice.row_count {
            for (i, &pos_opt) in pos_map.iter().enumerate() {
                if i > 0 {
                    out.push('\t');
                }
                let Some(pos) = pos_opt else {
                    continue;
                };
                let Some(col_data) = slice.columns.get(pos) else {
                    continue;
                };
                let Some(schema) = resolved_schemas[i] else {
                    continue;
                };
                let cell = col_data.cell_at(r);
                if matches!(cell, crate::CellRef::Null) {
                    continue;
                }
                let formatted = format_cell(cell, schema, format_opts);
                let clean = formatted.text.replace(['\t', '\r', '\n'], " ");
                out.push_str(&clean);
            }
            out.push_str("\r\n");
            copied_rows += 1;

            if out.len() > MAX_CLIPBOARD_TSV_BYTES {
                return Err(format!(
                    "Selection exceeds 64 MiB clipboard copy safety cap (stopped after {copied_rows} rows); select a smaller range."
                ));
            }
        }
        offset += slice.row_count;
    }

    Ok((copied_rows, out))
}

#[allow(clippy::too_many_arguments)]
fn find_row_by_time_in_engine(
    engine: &dyn DataSource,
    address: &DatasetAddress,
    time_col_idx: usize,
    col_schema: &ColumnSchema,
    total_rows: usize,
    query: &str,
    format_opts: FormatOptions,
    request_id: u64,
    latest_id: &AtomicU64,
) -> Result<Option<usize>, String> {
    let needle = query.trim().to_ascii_lowercase();
    if needle.is_empty() || total_rows == 0 {
        return Ok(None);
    }

    const CHUNK: usize = 8_192;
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
        let fmt = format_cell(cell, col_schema, format_opts)
            .text
            .to_ascii_lowercase();
        let raw = format_cell(cell, col_schema, raw_opts)
            .text
            .to_ascii_lowercase();
        Ok(Some((fmt, raw)))
    };

    // Fast path for globally sorted datasets when searching by ISO date/timestamp prefix (e.g. "2026-12-04 14:59").
    let looks_iso_prefix = needle.len() >= 7
        && needle.as_bytes()[0..4].iter().all(|b| b.is_ascii_digit())
        && needle.as_bytes().get(4) == Some(&b'-');

    if total_rows > CHUNK * 2 && looks_iso_prefix {
        // Multi-point monotonicity verification (9 checkpoints across table) to avoid wrong binary
        // search jumps on multi-symbol panel tables sorted by `(symbol, time)`.
        let mut checkpoints = Vec::with_capacity(9);
        for k in 0..=8usize {
            let r = if k == 8 {
                total_rows - 1
            } else {
                (((total_rows - 1) as u128) * (k as u128) / 8) as usize
            };
            checkpoints.push(r);
        }
        checkpoints.dedup();

        let is_iso_like = |s: &str| -> bool {
            let b = s.as_bytes();
            b.len() >= 5 && b[0..4].iter().all(|c| c.is_ascii_digit()) && b[4] == b'-'
        };

        let mut prev_fmt: Option<String> = None;
        let mut globally_monotonic = true;
        let mut last_fmt_val = String::new();
        for &r in &checkpoints {
            let cur_latest = latest_id.load(Ordering::Acquire);
            if cur_latest != 0 && cur_latest != request_id {
                return Ok(None);
            }
            match read_cell_pair(r)? {
                Some((fmt, _)) if is_iso_like(&fmt) => {
                    if let Some(prev) = &prev_fmt {
                        if &fmt < prev {
                            globally_monotonic = false;
                            break;
                        }
                    }
                    last_fmt_val = fmt.clone();
                    prev_fmt = Some(fmt);
                }
                _ => {
                    globally_monotonic = false;
                    break;
                }
            }
        }

        if globally_monotonic && !last_fmt_val.is_empty() {
            // Compare UTF-8 byte prefixes safely (never slice `&str` at arbitrary byte offsets!).
            let lb = last_fmt_val.as_bytes();
            let nb = needle.as_bytes();
            let max_prefix = if lb.len() > nb.len() {
                &lb[..nb.len()]
            } else {
                lb
            };
            if nb > max_prefix && !last_fmt_val.contains(&needle) {
                return Ok(None);
            }

            // Binary search the first row with `formatted_time >= needle`
            let mut lo = 0usize;
            let mut hi = total_rows;
            let mut saw_invalid = false;
            while lo < hi {
                let cur_latest = latest_id.load(Ordering::Acquire);
                if cur_latest != 0 && cur_latest != request_id {
                    return Ok(None);
                }
                let mid = lo + (hi - lo) / 2;
                match read_cell_pair(mid)? {
                    Some((mid_fmt, _)) if is_iso_like(&mid_fmt) => {
                        if mid_fmt < needle {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    _ => {
                        saw_invalid = true;
                        break;
                    }
                }
            }
            if !saw_invalid {
                if lo < total_rows {
                    return Ok(Some(lo));
                }
                return Ok(None);
            }
        }
    }

    // General chunked single-column scan across ALL rows (no 1,000,000-row cutoff!), with instant cancellation
    let mut offset = 0usize;
    while offset < total_rows {
        if latest_id.load(Ordering::Acquire) != 0
            && latest_id.load(Ordering::Acquire) != request_id
        {
            return Ok(None);
        }
        let limit = CHUNK.min(total_rows - offset);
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
            let fmt = format_cell(cell, col_schema, format_opts).text;
            if fmt.to_ascii_lowercase().contains(&needle) {
                return Ok(Some(offset + i));
            }
            let raw = format_cell(cell, col_schema, raw_opts).text;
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
        // 20,000 sorted 1-second bars starting at 2026-12-04 09:30:00 UTC+8 (= 1796347800 UTC)
        let base_sec: i64 = 1_796_347_800;
        let rows: Vec<i64> = (0..20_000).map(|i| base_sec + i).collect();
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

        // 1. ISO prefix binary search (triggers fast path since total_rows = 20,000 > 16,384)
        let req1 = worker.allocate_request_id();
        worker
            .send(WorkerRequest::FindRowByTime {
                request_id: req1,
                address: addr.clone(),
                time_col_idx: 0,
                col_schema: schema.clone(),
                total_rows: 20_000,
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

        // 2. Out-of-range future date ("2099-01-01") must return `Ok(None)`, NOT `total_rows - 1`!
        let req_miss = worker.allocate_request_id();
        worker
            .send(WorkerRequest::FindRowByTime {
                request_id: req_miss,
                address: addr.clone(),
                time_col_idx: 0,
                col_schema: schema.clone(),
                total_rows: 20_000,
                query: "2099-01-01".to_string(),
                format_opts: crate::FormatOptions::default(),
            })
            .expect("send out-of-range iso");
        match worker
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("recv out-of-range")
        {
            WorkerResponse::RowTimeFound {
                result: Ok(None), ..
            } => {}
            other => panic!("expected Ok(None) for 2099-01-01, got: {other:?}"),
        }

        // 3. Time-of-day substring scan ("09:31:40" -> row 100)
        let req2 = worker.allocate_request_id();
        worker
            .send(WorkerRequest::FindRowByTime {
                request_id: req2,
                address: addr,
                time_col_idx: 0,
                col_schema: schema,
                total_rows: 20_000,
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

    #[test]
    fn worker_copies_multipage_tsv_and_handles_non_monotonic_timestamps() {
        // Multi-symbol concatenated rows (non-monotonic timestamps: second segment jumps backward!)
        let base_sec: i64 = 1_796_347_800; // 2026-12-04 09:30:00 UTC+8
        let mut rows: Vec<i64> = (0..12_000).map(|i| base_sec + 3_600 + i).collect(); // 10:30:00 ..
        rows.extend((0..12_000).map(|i| base_sec + i)); // second symbol starts back at 09:30:00!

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
        let addr = DatasetAddress::new("multi_symbol.parquet", FileFormat::Parquet, "/");

        // 1. Non-monotonic ISO search detects unsorted segments and falls back to linear scan cleanly
        let req_find = worker.allocate_request_id();
        worker
            .send(WorkerRequest::FindRowByTime {
                request_id: req_find,
                address: addr.clone(),
                time_col_idx: 0,
                col_schema: schema.clone(),
                total_rows: 24_000,
                query: "2026-12-04 09:30:05".to_string(),
                format_opts: crate::FormatOptions::default(),
            })
            .expect("send non-monotonic find");
        match worker
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("recv non-monotonic find")
        {
            WorkerResponse::RowTimeFound {
                result: Ok(Some(row)),
                ..
            } => assert_eq!(row, 12_005),
            other => panic!("expected row 12005 on non-monotonic dataset, got: {other:?}"),
        }

        // 2. Multi-page lossless `CopyTableRangeTsv` across 1,202 exclusive rows (`11_998..13_200`)
        let req_tsv = worker.allocate_request_id();
        worker
            .send(WorkerRequest::CopyTableRangeTsv {
                request_id: req_tsv,
                address: addr,
                row_start: 11_998,
                row_end: 13_200,
                col_indices: vec![0],
                schemas: vec![schema],
                include_headers: true,
                format_opts: crate::FormatOptions::default(),
            })
            .expect("send multipage tsv copy");
        match worker
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("recv multipage tsv")
        {
            WorkerResponse::TableRangeTsvCopied {
                rows,
                cols,
                result: Ok(tsv),
                ..
            } => {
                assert_eq!(rows, 1_202);
                assert_eq!(cols, 1);
                let lines: Vec<&str> = tsv.lines().collect();
                assert_eq!(lines.len(), 1_203); // 1 header + 1,202 data rows, zero "(not loaded)"!
                assert_eq!(lines[0], "ts");
                assert!(!tsv.contains("not loaded"));
            }
            other => panic!("expected TableRangeTsvCopied, got: {other:?}"),
        }
    }

    struct MockMultiColSource;

    impl DataSource for MockMultiColSource {
        fn format(&self) -> FileFormat {
            FileFormat::Parquet
        }

        fn inspect_file_tree(
            &self,
            _path: &Path,
        ) -> crate::QpeekResult<(FileStamp, Vec<TreeNode>)> {
            Ok((FileStamp::default(), Vec::new()))
        }

        fn inspect_dataset_meta(
            &self,
            address: &DatasetAddress,
        ) -> crate::QpeekResult<DatasetMeta> {
            Ok(DatasetMeta {
                address: address.clone(),
                file_stamp: FileStamp::default(),
                row_count: 3,
                col_count: 3,
                raw_shape: vec![3, 3],
                columns: Vec::new(),
                attributes: Vec::new(),
                storage_summary: None,
                csv_info: None,
            })
        }

        fn read_table_slice(&self, req: &SliceRequest) -> crate::QpeekResult<TableSlice> {
            let start = req.row_offset.min(3);
            let end = req.row_offset.saturating_add(req.row_limit).min(3);
            let len = end.saturating_sub(start);
            // Intentionally return sorted col_indices [1, 2] even if caller requested [2, 1]
            let mut cols = req.col_indices.clone().unwrap_or_else(|| vec![0, 1, 2]);
            cols.sort_unstable();
            let columns = cols
                .iter()
                .map(|&c| crate::ColumnData::Int64 {
                    values: (start..end).map(|r| (r * 10 + c) as i64).collect(),
                    validity: None,
                })
                .collect();
            Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: FileStamp::default(),
                row_offset: start,
                row_count: len,
                total_rows: 3,
                col_indices: cols,
                columns,
            })
        }

        fn read_chart_series(
            &self,
            req: &crate::ChartSeriesRequest,
        ) -> crate::QpeekResult<crate::ChartDataResult> {
            Ok(crate::ChartDataResult::Lines {
                address: req.address.clone(),
                series: Vec::new(),
                total_rows_scanned: 0,
                downsampled: false,
            })
        }
    }

    #[test]
    fn worker_copies_projected_reordered_columns_tsv_without_panicking() {
        let mut reg = EngineRegistry::new();
        reg.register(Arc::new(MockMultiColSource));
        let worker = IoWorkerHandle::spawn(reg);

        let mk_schema = |index: usize, name: &str| crate::ColumnSchema {
            index,
            name: name.to_string(),
            raw_type: "Int64".to_string(),
            logical_type: crate::LogicalType::Int64,
            role: crate::ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        };
        let addr = DatasetAddress::new("wide.parquet", FileFormat::Parquet, "/");
        let req_tsv = worker.allocate_request_id();
        worker
            .send(WorkerRequest::CopyTableRangeTsv {
                request_id: req_tsv,
                address: addr,
                row_start: 0,
                row_end: 2,
                col_indices: vec![2, 1],
                // UI sends projected schemas aligned 1:1 with `col_indices` (len == 2 < col_idx 2)
                schemas: vec![mk_schema(2, "col_c"), mk_schema(1, "col_b")],
                include_headers: true,
                format_opts: crate::FormatOptions::default(),
            })
            .expect("send projected tsv");
        match worker
            .receiver()
            .recv_timeout(Duration::from_secs(2))
            .expect("recv projected tsv")
        {
            WorkerResponse::TableRangeTsvCopied {
                rows,
                cols,
                result: Ok(tsv),
                ..
            } => {
                assert_eq!(rows, 2);
                assert_eq!(cols, 2);
                assert_eq!(tsv, "col_c\tcol_b\r\n2\t1\r\n12\t11\r\n");
            }
            other => panic!("expected projected TableRangeTsvCopied, got: {other:?}"),
        }
    }
}
