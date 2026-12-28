use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::scroll::{Scrollbar, ScrollbarMode};
use gpui_kit::component::tab::{Tab, TabBar};
use gpui_kit::component::theme::{ActiveTheme as _, Theme, ThemeMode};
use gpui_kit::component::{Disableable as _, Sizable as _, TitleBar};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use qpeek_core::{
    is_network_path, CandleColorScheme, ChartSeriesRequest, CsvDelimiterChoice, CsvDialectOverride,
    CsvEncodingChoice, DatasetAddress, FileFormat, FileStamp, FormatOptions, IoWorkerHandle,
    SqliteCipherChoice, SqliteKeyConfig, TreeNode, TreeNodeKind, WorkerRequest, WorkerResponse,
};
use qpeek_duckdb::duckdb_runtime_badge;
use qpeek_hdf5::Hdf5RuntimeInfo;
use qpeek_sqlite::sqlite_runtime_badge;

use crate::actions::{
    CloseActiveTab, CloseOverlay, CopySelection, GoToRowOrTime, NextTab, OpenFiles, OpenFolder,
    PageDown, PageUp, PrevTab, QuickSwitcher, ReloadHot, RowDown, RowUp, ShowAbout, SwitchToChart,
    SwitchToSchema, SwitchToTable, ToggleCandleScheme, ToggleRaw, ToggleTheme, ToggleTimezone,
    QUICK_SWITCHER_CONTEXT, TABLE_NAV_CONTEXT, WORKSPACE_CONTEXT,
};
use crate::config::{
    AppConfig, TableHeatmapMode, DEFAULT_HEATMAP_INTENSITY, MAX_HEATMAP_INTENSITY,
    MIN_HEATMAP_INTENSITY,
};
use crate::dataset_panel::{make_page_request_callback, DatasetTabPanel, WorkspaceViewTab};
use crate::file_assoc::{self, AssocStatus, ASSOC_GROUPS};
use crate::hybrid_tree::{
    contains_file_path, find_node, flatten_tree, openable_address_for_node, set_directory_children,
    set_file_children, set_group_children, upsert_root_path, FlatTreeRow,
};
use crate::quick_nav::{
    collect_searchable_items, filter_quick_items, find_primary_time_column, parse_jump_query,
    JumpTarget, QuickSearchItem,
};
use crate::table_view::{TableHeatmapConfig, TsvExportPlan, PAGE_SIZE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveOverlay {
    None,
    QuickSwitcher,
    GoToRowOrTime,
    UnlockDatabase,
    FileAssociations,
    About,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveCsvMenu {
    None,
    Encoding,
    Delimiter,
}

/// Exact physical-pixel DPI buckets embedded for zero-downsampling 1:1 GPU rendering
/// (`DirectXAtlas` uses `MipLevels: 1` + straight-alpha bilinear filtering; matching exact
/// physical device pixels + alpha edge color-bleed eliminates all small-icon jaggedness).
const BRAND_ICON_BUCKETS: &[u32] = &[20, 25, 30, 35, 40, 48, 60, 64, 72, 80, 96, 128];

fn select_brand_icon_bucket(logical_px: f32, scale_factor: f32) -> u32 {
    let target = (logical_px * scale_factor.max(1.0)).round() as u32;
    *BRAND_ICON_BUCKETS
        .iter()
        .min_by_key(|&&sz| sz.abs_diff(target))
        .unwrap_or(&40)
}

fn app_brand_icon_for_logical_px(logical_px: f32, scale_factor: f32) -> Arc<Image> {
    macro_rules! cached_icon {
        ($path:literal) => {{
            static ICON: OnceLock<Arc<Image>> = OnceLock::new();
            ICON.get_or_init(|| {
                Arc::new(Image::from_bytes(
                    ImageFormat::Png,
                    include_bytes!($path).to_vec(),
                ))
            })
            .clone()
        }};
    }

    match select_brand_icon_bucket(logical_px, scale_factor) {
        20 => cached_icon!("../../../assets/qpeek_icon_20.png"),
        25 => cached_icon!("../../../assets/qpeek_icon_25.png"),
        30 => cached_icon!("../../../assets/qpeek_icon_30.png"),
        35 => cached_icon!("../../../assets/qpeek_icon_35.png"),
        40 => cached_icon!("../../../assets/qpeek_icon_40.png"),
        48 => cached_icon!("../../../assets/qpeek_icon_48.png"),
        60 => cached_icon!("../../../assets/qpeek_icon_60.png"),
        64 => cached_icon!("../../../assets/qpeek_icon_64.png"),
        72 => cached_icon!("../../../assets/qpeek_icon_72.png"),
        80 => cached_icon!("../../../assets/qpeek_icon_80.png"),
        96 => cached_icon!("../../../assets/qpeek_icon_96.png"),
        _ => cached_icon!("../../../assets/qpeek_icon_128.png"),
    }
}

/// Canonical tab key ignoring transient 3D slice index so changing a 3D slice reuses the same tab.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TabKey {
    file_path: PathBuf,
    internal_path: String,
}

impl From<&DatasetAddress> for TabKey {
    fn from(addr: &DatasetAddress) -> Self {
        Self {
            file_path: addr.file_path.clone(),
            internal_path: addr.internal_path.clone(),
        }
    }
}

pub struct QpeekWorkspaceView {
    worker: Arc<IoWorkerHandle>,
    hdf5_info: Result<Hdf5RuntimeInfo, String>,
    config: AppConfig,
    config_path: PathBuf,

    // Left hybrid tree state (virtualized via `uniform_list` + cached `flat_tree_rows` for 10,000+ file workspaces)
    tree_roots: Vec<TreeNode>,
    expanded_ids: HashSet<String>,
    loading_ids: HashSet<String>,
    selected_node_id: Option<String>,
    flat_tree_rows: Arc<Vec<FlatTreeRow>>,
    flat_tree_dirty: bool,
    sidebar_scroll_handle: UniformListScrollHandle,
    quick_switcher_cache: RefCell<Option<Arc<Vec<QuickSearchItem>>>>,

    // Multi-tab workspace state: every opened file/table stays open in the tab bar until closed.
    tab_order: Vec<TabKey>,
    tab_scroll_handle: ScrollHandle,
    last_tab_count: usize,
    panels_by_key: HashMap<TabKey, Entity<DatasetTabPanel>>,
    active_key: Option<TabKey>,

    // FileStamp tracking for external modification alerts & F5 lock-free hot reload
    tracked_stamps: HashMap<PathBuf, FileStamp>,
    modified_files: HashSet<PathBuf>,
    stamp_poll_tick: u64,
    window_active: bool,
    last_viewport_size: (f32, f32),

    // Toolbar & formatting state
    active_tab: WorkspaceViewTab,
    format_opts: FormatOptions,
    candle_scheme: CandleColorScheme,
    heatmap_mode: TableHeatmapMode,
    heatmap_intensity: f32,
    dark_mode: bool,
    status_message: String,

    // Ctrl+P Quick Switcher, Ctrl+G Go-To, & Options / Help / Tabs dropdown menu state
    active_overlay: ActiveOverlay,
    options_menu_open: bool,
    help_menu_open: bool,
    tabs_menu_open: bool,
    csv_menu: ActiveCsvMenu,
    overlay_input: Entity<InputState>,
    overlay_selected_idx: usize,

    // Encrypted SQLite unlock modal state (in-memory only, never persisted)
    unlock_target_path: Option<PathBuf>,
    unlock_password_input: Entity<InputState>,
    unlock_cipher: SqliteCipherChoice,
    unlock_raw_hex: bool,
    unlock_error: Option<String>,
    unlock_busy: bool,

    // Windows HKCU File Associations modal state
    assoc_status: Option<AssocStatus>,
    assoc_selected_groups: HashSet<&'static str>,
    assoc_feedback: Option<(bool, String)>,

    focus_handle: FocusHandle,
    _subscriptions: Vec<Subscription>,
    _background_tasks: Vec<Task<()>>,
}

impl QpeekWorkspaceView {
    pub fn new(
        worker: IoWorkerHandle,
        hdf5_info: Result<Hdf5RuntimeInfo, String>,
        startup_paths: Vec<PathBuf>,
        config: AppConfig,
        config_path: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let worker = Arc::new(worker);

        // 1. Zero-CPU event pump waking GPUI immediately when the background I/O worker responds.
        let worker_rx = worker.receiver().clone();
        let bg_exec = cx.background_executor().clone();
        let pump_window = window.window_handle();
        let pump_task = cx.spawn(async move |view, cx| loop {
            let rx_clone = worker_rx.clone();
            let first = bg_exec.spawn(async move { rx_clone.recv().ok() }).await;
            let Some(first_resp) = first else {
                break;
            };
            let mut batch = vec![first_resp];
            while let Ok(more) = worker_rx.try_recv() {
                batch.push(more);
            }
            let alive = pump_window.update(cx, |_, window, cx| {
                view.update(cx, |this, cx| {
                    let mut needs_workspace_notify = false;
                    for resp in batch {
                        needs_workspace_notify |= this.handle_worker_response(resp, window, cx);
                    }
                    if needs_workspace_notify {
                        cx.notify();
                    }
                })
            });
            if alive.is_err() || matches!(alive, Ok(Err(_))) {
                break;
            }
        });

        // 2. Smart Lock-free FileStamp monitor (pauses when window is inactive for 0.0% idle CPU,
        //    polls local files every 1.5s and network/SMB files every ~9s).
        let poll_exec = cx.background_executor().clone();
        let stamp_task = cx.spawn(async move |view, cx| loop {
            poll_exec.timer(Duration::from_millis(1500)).await;
            let alive = view.update(cx, |this, _cx| {
                if !this.window_active || this.tracked_stamps.is_empty() {
                    return;
                }
                this.stamp_poll_tick = this.stamp_poll_tick.wrapping_add(1);
                let check_smb = this.stamp_poll_tick % 6 == 0;
                let tracked: Vec<(PathBuf, FileStamp)> = this
                    .tracked_stamps
                    .iter()
                    .filter(|(p, _)| check_smb || !is_network_path(p))
                    .map(|(p, s)| (p.clone(), *s))
                    .collect();
                if !tracked.is_empty() {
                    let req_id = this.worker.allocate_request_id();
                    let _ = this.worker.send(WorkerRequest::CheckFileStamps {
                        request_id: req_id,
                        tracked,
                    });
                }
            });
            if alive.is_err() {
                break;
            }
        });

        let focus_handle = cx.focus_handle();
        let overlay_input = cx.new(|cx| InputState::new(window, cx).placeholder("Search..."));
        let overlay_sub = cx.subscribe_in(&overlay_input, window, |this, _, ev: &InputEvent, window, cx| {
            match ev {
                InputEvent::Change => {
                    this.overlay_selected_idx = 0;
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    this.confirm_active_overlay(window, cx);
                }
                _ => {}
            }
        });

        let unlock_password_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Enter database password (or hex key)...")
                .masked(true)
        });
        let unlock_sub = cx.subscribe_in(
            &unlock_password_input,
            window,
            |this, _, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    if this.unlock_error.is_some() {
                        this.unlock_error = None;
                        cx.notify();
                    }
                }
                InputEvent::PressEnter { .. } => {
                    if this.active_overlay == ActiveOverlay::UnlockDatabase {
                        this.submit_database_unlock(window, cx);
                    }
                }
                _ => {}
            },
        );

        let format_opts = FormatOptions {
            raw_mode: config.raw_mode,
            timezone: config.timezone,
        };
        let candle_scheme = config.candle_scheme;
        let heatmap_mode = config.heatmap_mode;
        let heatmap_intensity = config.heatmap_intensity;
        let dark_mode = config.dark_mode;
        let initial_viewport = (config.window_width, config.window_height);

        let mut this = Self {
            worker,
            hdf5_info,
            config,
            config_path,
            tree_roots: Vec::new(),
            expanded_ids: HashSet::new(),
            loading_ids: HashSet::new(),
            selected_node_id: None,
            flat_tree_rows: Arc::new(Vec::new()),
            flat_tree_dirty: true,
            sidebar_scroll_handle: UniformListScrollHandle::new(),
            quick_switcher_cache: RefCell::new(None),
            tab_order: Vec::new(),
            tab_scroll_handle: ScrollHandle::new(),
            last_tab_count: 0,
            panels_by_key: HashMap::new(),
            active_key: None,
            tracked_stamps: HashMap::new(),
            modified_files: HashSet::new(),
            stamp_poll_tick: 0,
            window_active: true,
            last_viewport_size: initial_viewport,
            active_tab: WorkspaceViewTab::Table,
            format_opts,
            candle_scheme,
            heatmap_mode,
            heatmap_intensity,
            dark_mode,
            status_message: "Ready · Zero-Hold Handle (0 open file descriptors)".to_string(),
            active_overlay: ActiveOverlay::None,
            options_menu_open: false,
            help_menu_open: false,
            tabs_menu_open: false,
            csv_menu: ActiveCsvMenu::None,
            overlay_input,
            overlay_selected_idx: 0,
            unlock_target_path: None,
            unlock_password_input,
            unlock_cipher: SqliteCipherChoice::Auto,
            unlock_raw_hex: false,
            unlock_error: None,
            unlock_busy: false,
            assoc_status: None,
            assoc_selected_groups: file_assoc::recommended_group_ids(),
            assoc_feedback: None,
            focus_handle,
            _subscriptions: vec![overlay_sub, unlock_sub],
            _background_tasks: vec![pump_task, stamp_task],
        };

        if !startup_paths.is_empty() {
            this.ingest_paths(startup_paths, window, cx);
        }

        this
    }

    fn mark_tree_dirty(&mut self) {
        self.flat_tree_dirty = true;
        *self.quick_switcher_cache.borrow_mut() = None;
    }

    fn invalidate_quick_switcher_cache(&self) {
        *self.quick_switcher_cache.borrow_mut() = None;
    }

    fn ensure_flat_tree_rows(&mut self) -> Arc<Vec<FlatTreeRow>> {
        if self.flat_tree_dirty {
            self.flat_tree_rows = Arc::new(flatten_tree(
                &self.tree_roots,
                &self.expanded_ids,
                &self.loading_ids,
            ));
            self.flat_tree_dirty = false;
        }
        Arc::clone(&self.flat_tree_rows)
    }

    fn scroll_sidebar_to_node_id(&mut self, node_id: &str) {
        let rows = self.ensure_flat_tree_rows();
        if let Some(ix) = rows.iter().position(|r| r.id == node_id) {
            self.sidebar_scroll_handle
                .scroll_to_item(ix, ScrollStrategy::Nearest);
        }
    }

    fn find_tree_node_id_for_tab(nodes: &[TreeNode], key: &TabKey) -> Option<String> {
        let mut file_fallback: Option<String> = None;
        for node in nodes {
            match &node.kind {
                TreeNodeKind::Dataset { address, .. }
                | TreeNodeKind::ScalarPreview { address, .. }
                    if address.file_path == key.file_path
                        && address.internal_path == key.internal_path =>
                {
                    return Some(node.id.clone());
                }
                TreeNodeKind::File { path, .. } if path == &key.file_path => {
                    if key.internal_path.is_empty() || key.internal_path == "/" {
                        return Some(node.id.clone());
                    }
                    if file_fallback.is_none() {
                        file_fallback = Some(node.id.clone());
                    }
                    if let Some(children) = node.children.as_deref() {
                        if let Some(found) = Self::find_tree_node_id_for_tab(children, key) {
                            return Some(found);
                        }
                    }
                    continue;
                }
                TreeNodeKind::Directory { path } if key.file_path.starts_with(path) => {
                    if let Some(children) = node.children.as_deref() {
                        if let Some(found) = Self::find_tree_node_id_for_tab(children, key) {
                            return Some(found);
                        }
                    }
                    continue;
                }
                TreeNodeKind::Group { address, .. } if address.file_path == key.file_path => {
                    if let Some(children) = node.children.as_deref() {
                        if let Some(found) = Self::find_tree_node_id_for_tab(children, key) {
                            return Some(found);
                        }
                    }
                    continue;
                }
                _ => {}
            }
        }
        file_fallback
    }

    fn select_tab_by_index(&mut self, index: usize, cx: &mut Context<Self>) {
        self.csv_menu = ActiveCsvMenu::None;
        self.tabs_menu_open = false;
        if let Some(key) = self.tab_order.get(index).cloned() {
            if let Some(panel) = self.panels_by_key.get(&key) {
                self.active_tab = panel.read(cx).active_view();
                if let Some(node_id) = Self::find_tree_node_id_for_tab(&self.tree_roots, &key) {
                    self.scroll_sidebar_to_node_id(&node_id);
                    self.selected_node_id = Some(node_id);
                }
                self.active_key = Some(key);
                self.tab_scroll_handle.scroll_to_item(index);
                cx.notify();
            }
        }
    }

    fn step_active_tab(&mut self, delta: isize, cx: &mut Context<Self>) {
        let len = self.tab_order.len();
        if len <= 1 {
            return;
        }
        let cur_ix = self
            .active_key
            .as_ref()
            .and_then(|ak| self.tab_order.iter().position(|k| k == ak))
            .unwrap_or(0);
        let next_ix = ((cur_ix as isize + delta).rem_euclid(len as isize)) as usize;
        self.select_tab_by_index(next_ix, cx);
    }

    fn scroll_or_step_tabs(&mut self, dir: isize, cx: &mut Context<Self>) {
        self.tabs_menu_open = false;
        let max_x = f32::from(self.tab_scroll_handle.max_offset().x).max(0.0);
        let cur = self.tab_scroll_handle.offset();
        let cur_x = f32::from(cur.x);

        if max_x > 1.0 {
            let vp_w = f32::from(self.tab_scroll_handle.bounds().size.width);
            let step = if vp_w > 120.0 { vp_w * 0.65 } else { 220.0 };
            if dir < 0 && cur_x < -0.5 {
                let next_x = (cur_x + step).min(0.0);
                self.tab_scroll_handle.set_offset(point(px(next_x), cur.y));
                cx.notify();
                return;
            }
            if dir > 0 && (-cur_x) < (max_x - 0.5) {
                let next_x = (cur_x - step).max(-max_x);
                self.tab_scroll_handle.set_offset(point(px(next_x), cur.y));
                cx.notify();
                return;
            }
        }
        self.step_active_tab(dir, cx);
    }

    fn apply_active_csv_override(&mut self, next: CsvDialectOverride, cx: &mut Context<Self>) {
        self.csv_menu = ActiveCsvMenu::None;
        let Some(panel) = self.active_panel() else {
            return;
        };
        if panel.read(cx).address().format != FileFormat::Csv {
            return;
        }
        let updated_addr = panel.update(cx, |p, cx| p.set_csv_override(next, cx));
        self.status_message = format!(
            "Re-parsing '{}' (enc={}, sep={})...",
            updated_addr.display_title(),
            next.encoding.short_label(),
            next.delimiter.short_label(),
        );
        self.dispatch_fast_open_for_panel(&panel, updated_addr, None, cx);
        cx.notify();
    }

    /// Unified entry point for CLI arguments, native file/folder dialogs, and drag-and-drop.
    pub fn ingest_paths(&mut self, paths: Vec<PathBuf>, window: &mut Window, cx: &mut Context<Self>) {
        let mut openable: Vec<(DatasetAddress, u64)> = Vec::new();

        for path in paths {
            let Some(node_id) = upsert_root_path(&mut self.tree_roots, path.clone()) else {
                self.status_message = format!("Skipped unsupported path: '{}'", path.display());
                continue;
            };

            let is_dir_node = find_node(&self.tree_roots, &node_id)
                .is_some_and(|n| matches!(n.kind, TreeNodeKind::Directory { .. }));

            self.expanded_ids.insert(node_id.clone());
            self.loading_ids.insert(node_id.clone());
            self.mark_tree_dirty();

            let req_id = self.worker.allocate_request_id();
            if is_dir_node {
                let _ = self.worker.send(WorkerRequest::ScanDirectory {
                    request_id: req_id,
                    dir: path.clone(),
                });
                self.status_message = format!("Scanning workspace '{}'...", path.display());
            } else {
                let open_addr = find_node(&self.tree_roots, &node_id)
                    .and_then(|node| openable_address_for_node(&node.kind));
                if let Some(addr) = open_addr {
                    openable.push((addr, req_id));
                } else {
                    let _ = self.worker.send(WorkerRequest::InspectFile {
                        request_id: req_id,
                        path: path.clone(),
                    });
                }
                self.status_message = format!("Inspecting '{}'...", path.display());
            }
        }

        // Open a persistent tab for each dropped/selected file (up to 8 at once); if > 8 files
        // are dropped simultaneously, open the first tab and only inspect the rest in the tree.
        const MAX_BULK_OPEN_TABS: usize = 8;
        if openable.len() <= MAX_BULK_OPEN_TABS {
            for (addr, tree_req_id) in openable {
                self.open_dataset_tab_inner(addr, Some(tree_req_id), window, cx);
            }
        } else {
            let mut iter = openable.into_iter();
            if let Some((first_addr, first_req_id)) = iter.next() {
                self.open_dataset_tab_inner(first_addr, Some(first_req_id), window, cx);
            }
            for (addr, req_id) in iter {
                let _ = self.worker.send(WorkerRequest::InspectFile {
                    request_id: req_id,
                    path: addr.file_path,
                });
            }
        }
        cx.notify();
    }

    fn open_file_dialog(&mut self, directories: bool, window: &mut Window, cx: &mut Context<Self>) {
        let prompt_msg = if directories {
            "Open Quant Workspace Folder"
        } else {
            "Open Data File (.csv, .tsv, .txt, .log, .json, .jsonl, .parquet, .arrow, .feather, .ipc, .pkl, .npy, .npz, .h5, .sqlite, .duckdb, .ddb, .db, .dsb)"
        };
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: !directories,
            directories,
            multiple: !directories,
            prompt: Some(prompt_msg.into()),
        });

        let window_handle = window.window_handle();
        cx.spawn(async move |view, cx| {
            let Ok(Ok(Some(paths))) = receiver.await else {
                return;
            };
            let _ = window_handle.update(cx, |_, window, cx| {
                let _ = view.update(cx, |this, cx| {
                    this.ingest_paths(paths, window, cx);
                });
            });
        })
        .detach();
    }

    fn toggle_tree_node_expand(&mut self, row: &FlatTreeRow, cx: &mut Context<Self>) {
        if !row.expandable {
            return;
        }
        if self.expanded_ids.contains(&row.id) {
            self.expanded_ids.remove(&row.id);
            self.mark_tree_dirty();
            cx.notify();
            return;
        }

        self.expanded_ids.insert(row.id.clone());
        let needs_load = !row.has_loaded_children;

        if needs_load {
            self.loading_ids.insert(row.id.clone());
            let req_id = self.worker.allocate_request_id();
            match &row.kind {
                TreeNodeKind::Directory { path } => {
                    let _ = self.worker.send(WorkerRequest::ScanDirectory {
                        request_id: req_id,
                        dir: path.clone(),
                    });
                }
                TreeNodeKind::File { path, .. } => {
                    let _ = self.worker.send(WorkerRequest::InspectFile {
                        request_id: req_id,
                        path: path.clone(),
                    });
                }
                TreeNodeKind::Group { address, .. } => {
                    let _ = self.worker.send(WorkerRequest::InspectGroup {
                        request_id: req_id,
                        node_id: row.id.clone(),
                        address: address.clone(),
                    });
                }
                _ => {
                    self.loading_ids.remove(&row.id);
                }
            }
        }
        self.mark_tree_dirty();
        cx.notify();
    }

    fn on_tree_row_click(
        &mut self,
        row: &FlatTreeRow,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.selected_node_id = Some(row.id.clone());

        if let Some(addr) = openable_address_for_node(&row.kind) {
            self.open_dataset_tab(addr, window, cx);
            // Also expand file node if collapsed so user sees internal table shape
            if matches!(row.kind, TreeNodeKind::File { .. }) && !self.expanded_ids.contains(&row.id)
            {
                self.toggle_tree_node_expand(row, cx);
            }
        } else if row.expandable {
            self.toggle_tree_node_expand(row, cx);
        }
        cx.notify();
    }

    /// Opens `address` as a persistent tab in the workspace `TabBar`, or focuses its existing tab.
    pub fn open_dataset_tab(
        &mut self,
        address: DatasetAddress,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_dataset_tab_inner(address, None, window, cx);
    }

    fn open_dataset_tab_inner(
        &mut self,
        address: DatasetAddress,
        tree_request_id: Option<u64>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = TabKey::from(&address);

        // 1. Already open in an existing tab? Focus it without duplicating.
        if let Some(existing) = self.panels_by_key.get(&key).cloned() {
            if let Some(tid) = tree_request_id {
                let _ = self.worker.send(WorkerRequest::InspectFile {
                    request_id: tid,
                    path: address.file_path.clone(),
                });
            }
            if let Some(existing_ix) = self.tab_order.iter().position(|k| k == &key) {
                self.tab_scroll_handle.scroll_to_item(existing_ix);
            }
            self.active_key = Some(key);
            self.active_tab = existing.read(cx).active_view();
            cx.notify();
            return;
        }

        // 2. Create a fresh persistent `DatasetTabPanel` and append to the workspace `TabBar`
        let worker_for_page = self.worker.clone();
        let on_request_page = make_page_request_callback(move |slice| {
            let req_id = worker_for_page.allocate_request_id();
            let _ = worker_for_page.send(WorkerRequest::LoadTableSlice { request_id: req_id, slice });
        });

        let worker_for_vp = self.worker.clone();
        let on_viewport_changed: crate::table_view::ViewportChangedCallback =
            Rc::new(move |addr, start, end| {
                worker_for_vp.update_active_viewport(addr, start, end);
            });

        let worker_for_chart = self.worker.clone();
        let on_request_chart = Rc::new(move |chart: ChartSeriesRequest| {
            let req_id = worker_for_chart.allocate_request_id();
            let _ = worker_for_chart.send(WorkerRequest::LoadChartSeries {
                request_id: req_id,
                chart,
            });
        });

        let worker_for_3d = self.worker.clone();
        let on_slice_3d_changed = Rc::new(move |next_addr: DatasetAddress| -> u64 {
            let meta_req_id = worker_for_3d.allocate_request_id();
            let slice_req_id = worker_for_3d.allocate_request_id();
            worker_for_3d.update_active_viewport(&next_addr, 0, PAGE_SIZE);
            let _ = worker_for_3d.send(WorkerRequest::OpenDatasetFast {
                meta_request_id: meta_req_id,
                slice_request_id: slice_req_id,
                tree_request_id: None,
                address: next_addr,
                initial_rows: PAGE_SIZE,
                initial_cols: None,
            });
            meta_req_id
        });

        let format_opts = self.format_opts;
        let candle_scheme = self.candle_scheme;
        let heatmap = self.current_heatmap_config();
        let panel = cx.new(|cx| {
            DatasetTabPanel::new(
                address.clone(),
                format_opts,
                candle_scheme,
                heatmap,
                on_request_page,
                on_viewport_changed,
                on_request_chart,
                on_slice_3d_changed,
                window,
                cx,
            )
        });

        let new_ix = self.tab_order.len();
        self.tab_order.push(key.clone());
        self.panels_by_key.insert(key.clone(), panel.clone());
        self.active_key = Some(key);
        self.active_tab = WorkspaceViewTab::Table;
        self.invalidate_quick_switcher_cache();
        self.tab_scroll_handle.scroll_to_item(new_ix);
        self.dispatch_fast_open_for_panel(&panel, address, tree_request_id, cx);
        cx.notify();
    }

    /// Dispatches a single-pass `OpenDatasetFast` request (optional tree + metadata + initial 512 rows)
    /// and pre-marks page 0 as in-flight so `apply_meta` doesn't send a redundant second slice request!
    fn dispatch_fast_open_for_panel(
        &self,
        panel: &Entity<DatasetTabPanel>,
        address: DatasetAddress,
        tree_request_id: Option<u64>,
        cx: &mut Context<Self>,
    ) {
        let meta_req_id = self.worker.allocate_request_id();
        let slice_req_id = self.worker.allocate_request_id();
        panel.update(cx, |p, cx| {
            p.set_expected_meta_req_id(meta_req_id);
            p.mark_initial_page_in_flight(cx);
        });
        self.worker
            .update_active_viewport(&address, 0, PAGE_SIZE);
        let _ = self.worker.send(WorkerRequest::OpenDatasetFast {
            meta_request_id: meta_req_id,
            slice_request_id: slice_req_id,
            tree_request_id,
            address,
            initial_rows: PAGE_SIZE,
            initial_cols: None,
        });
    }

    fn dispatch_load_meta_for_panel(
        &self,
        panel: &Entity<DatasetTabPanel>,
        address: DatasetAddress,
        cx: &mut Context<Self>,
    ) {
        let req_id = self.worker.allocate_request_id();
        panel.update(cx, |p, _cx| {
            p.set_expected_meta_req_id(req_id);
        });
        let _ = self.worker.send(WorkerRequest::LoadDatasetMeta {
            request_id: req_id,
            address,
        });
    }

    fn handle_worker_response(
        &mut self,
        resp: WorkerResponse,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        match resp {
            WorkerResponse::DirectoryScanned { dir, result, .. } => {
                let dir_id = format!("dir:{}", dir.display());
                self.loading_ids.remove(&dir_id);
                match result {
                    Ok(children) => {
                        let count = children.len();
                        set_directory_children(&mut self.tree_roots, &dir, children);
                        self.status_message = format!(
                            "Loaded {count} items from '{}' (0 handles held)",
                            dir.display()
                        );
                    }
                    Err(err) => {
                        self.status_message = format!("Scan error: {err}");
                    }
                }
                self.mark_tree_dirty();
                true
            }

            WorkerResponse::FileInspected { path, result, .. } => {
                let file_id = format!("file:{}", path.display());
                self.loading_ids.remove(&file_id);
                match result {
                    Ok((stamp, children)) => {
                        let still_relevant = contains_file_path(&self.tree_roots, &path)
                            || self.panels_by_key.keys().any(|k| k.file_path == path);
                        if still_relevant {
                            self.tracked_stamps.insert(path.clone(), stamp);
                            self.modified_files.remove(&path);
                            let count = children.len();
                            set_file_children(&mut self.tree_roots, &path, children);
                            self.status_message = format!(
                                "Inspected '{}' ({count} node(s), handle released)",
                                path.display()
                            );
                        }
                    }
                    Err(err) => {
                        self.status_message = format!("Inspect error: {err}");
                    }
                }
                self.mark_tree_dirty();
                true
            }

            WorkerResponse::GroupInspected {
                node_id,
                address,
                result,
                ..
            } => {
                self.loading_ids.remove(&node_id);
                match result {
                    Ok(children) => {
                        let count = children.len();
                        set_group_children(&mut self.tree_roots, &node_id, children);
                        self.status_message = format!(
                            "Expanded '{}' ({count} child node(s), 0 handles held)",
                            address.internal_path
                        );
                    }
                    Err(err) => {
                        self.status_message = format!("Group expand error: {err}");
                    }
                }
                self.mark_tree_dirty();
                true
            }

            WorkerResponse::DatabaseLocked { path, message, .. } => {
                let file_id = format!("file:{}", path.display());
                self.loading_ids.remove(&file_id);
                self.mark_tree_dirty();
                for (key, panel) in &self.panels_by_key {
                    if key.file_path == path && panel.read(cx).meta().is_none() {
                        panel.update(cx, |p, cx| {
                            p.apply_error(
                                format!(
                                    "{message}. Click the file in Explorer or press F5 to retry unlock."
                                ),
                                cx,
                            );
                        });
                    }
                }
                self.open_unlock_modal(path, Some(message), window, cx);
                true
            }

            WorkerResponse::DatabaseUnlocked { path, result, .. } => {
                self.unlock_busy = false;
                let file_id = format!("file:{}", path.display());
                self.loading_ids.remove(&file_id);
                match result {
                    Ok((stamp, children)) => {
                        self.unlock_password_input.update(cx, |inp, cx| {
                            inp.set_value("", window, cx);
                            inp.set_masked(true, window, cx);
                        });
                        self.unlock_target_path = None;
                        self.unlock_error = None;
                        if self.active_overlay == ActiveOverlay::UnlockDatabase {
                            self.active_overlay = ActiveOverlay::None;
                            self.focus_handle.focus(window, cx);
                        }

                        self.tracked_stamps.insert(path.clone(), stamp);
                        self.modified_files.remove(&path);
                        let count = children.len();
                        set_file_children(&mut self.tree_roots, &path, children);
                        self.expanded_ids.insert(file_id);
                        self.mark_tree_dirty();

                        let matching_panels: Vec<Entity<DatasetTabPanel>> = self
                            .panels_by_key
                            .iter()
                            .filter(|(k, _)| k.file_path == path)
                            .map(|(_, p)| p.clone())
                            .collect();
                        if matching_panels.is_empty() {
                            self.open_dataset_tab(
                                DatasetAddress::new(&path, FileFormat::Sqlite, "/"),
                                window,
                                cx,
                            );
                        } else {
                            for panel in matching_panels {
                                let addr = panel.read(cx).address().clone();
                                panel.update(cx, |p, cx| p.prepare_hot_reload(cx));
                                self.dispatch_load_meta_for_panel(&panel, addr, cx);
                            }
                        }

                        self.status_message = format!(
                            "Unlocked '{}' ({count} object(s), 0 handles held)",
                            path.display()
                        );
                    }
                    Err(err) => {
                        self.mark_tree_dirty();
                        self.unlock_target_path = Some(path);
                        self.active_overlay = ActiveOverlay::UnlockDatabase;
                        self.unlock_error = Some(err.clone());
                        self.status_message = format!("Unlock failed: {err}");
                        self.unlock_password_input
                            .update(cx, |inp, cx| inp.focus(window, cx));
                    }
                }
                true
            }

            WorkerResponse::DatasetMetaLoaded {
                request_id,
                address,
                result,
            } => {
                let key = TabKey::from(&address);
                if let Some(panel) = self.panels_by_key.get(&key).cloned() {
                    // Ignore stale out-of-order metadata responses (including rapid 3D slice steps)
                    if !panel.read(cx).accepts_meta_req_id(request_id) {
                        return false;
                    }
                    match result {
                        Ok(meta) => {
                            let still_relevant =
                                contains_file_path(&self.tree_roots, &address.file_path)
                                    || self.panels_by_key.contains_key(&key);
                            if still_relevant {
                                self.tracked_stamps
                                    .insert(address.file_path.clone(), meta.file_stamp);
                                self.modified_files.remove(&address.file_path);
                            }
                            self.status_message = format!(
                                "Loaded '{}' · {} rows × {} cols (0 handles held)",
                                address.display_title(),
                                meta.row_count,
                                meta.col_count
                            );
                            panel.update(cx, |p, cx| p.apply_meta(meta, cx));
                        }
                        Err(err) => {
                            self.status_message = format!("Load error: {err}");
                            panel.update(cx, |p, cx| p.apply_error(err, cx));
                        }
                    }
                    return true;
                }
                false
            }

            WorkerResponse::DatasetRowCountUpdated {
                address,
                total_rows,
                file_stamp,
                storage_summary,
            } => {
                let key = TabKey::from(&address);
                if contains_file_path(&self.tree_roots, &address.file_path)
                    || self.panels_by_key.contains_key(&key)
                {
                    self.tracked_stamps
                        .insert(address.file_path.clone(), file_stamp);
                }
                if let Some(panel) = self.panels_by_key.get(&key).cloned() {
                    if panel.read(cx).address().csv_override != address.csv_override {
                        return false;
                    }
                    panel.update(cx, |p, cx| {
                        p.update_total_rows(total_rows, file_stamp, storage_summary, cx);
                    });
                    self.status_message = format!(
                        "Indexed '{}' · exact {} rows (0 handles held)",
                        address.display_title(),
                        total_rows
                    );
                    return true;
                }
                false
            }

            WorkerResponse::TableSliceLoaded {
                address,
                row_offset,
                result,
                ..
            } => {
                let key = TabKey::from(&address);
                if let Some(panel) = self.panels_by_key.get(&key).cloned() {
                    match result {
                        Ok(slice) => {
                            self.tracked_stamps
                                .insert(address.file_path.clone(), slice.file_stamp);
                            panel.update(cx, |p, cx| p.ingest_slice(slice, cx));
                            return false;
                        }
                        Err(err) => {
                            // Bug 7 fix: clear `in_flight` on slice error so cells never deadlock on "···"
                            panel.update(cx, |p, cx| p.clear_slice_in_flight(row_offset, cx));
                            self.status_message = format!("Slice read error: {err}");
                            return true;
                        }
                    }
                }
                false
            }

            WorkerResponse::TableSliceSkipped {
                address,
                row_offset,
                ..
            } => {
                let key = TabKey::from(&address);
                if let Some(panel) = self.panels_by_key.get(&key).cloned() {
                    panel.update(cx, |p, cx| p.clear_slice_in_flight(row_offset, cx));
                }
                false
            }

            WorkerResponse::TableRangeTsvCopied {
                rows, cols, result, ..
            } => {
                match result {
                    Ok(tsv) => {
                        cx.write_to_clipboard(ClipboardItem::new_string(tsv));
                        self.status_message = format!("Copied {rows} × {cols} cells as TSV");
                    }
                    Err(err) => {
                        self.status_message = format!("TSV copy error: {err}");
                    }
                }
                true
            }

            WorkerResponse::FileStampsChecked { changed_files, .. } => {
                if !changed_files.is_empty() {
                    for (path, _new_stamp) in &changed_files {
                        self.modified_files.insert(path.clone());
                    }
                    for (key, panel) in &self.panels_by_key {
                        if self.modified_files.contains(&key.file_path) {
                            panel.update(cx, |p, cx| p.set_externally_modified(true, cx));
                        }
                    }
                    self.status_message = format!(
                        "{} external file(s) updated — press F5 / Ctrl+R for lock-free reload",
                        self.modified_files.len()
                    );
                    return true;
                }
                false
            }

            WorkerResponse::CacheInvalidated { .. } => {
                // Re-fetch active dataset & any modified files cleanly while preserving scroll viewport!
                let panels: Vec<Entity<DatasetTabPanel>> =
                    self.panels_by_key.values().cloned().collect();
                for panel in panels {
                    let addr = panel.read(cx).address().clone();
                    panel.update(cx, |p, cx| p.prepare_hot_reload(cx));
                    self.dispatch_load_meta_for_panel(&panel, addr, cx);
                }
                let reload_files: Vec<PathBuf> = self.modified_files.drain().collect();
                for path in reload_files {
                    let req_id = self.worker.allocate_request_id();
                    let _ = self.worker.send(WorkerRequest::InspectFile {
                        request_id: req_id,
                        path,
                    });
                }
                self.status_message = "Hot reload completed · 0 handles held".to_string();
                true
            }

            WorkerResponse::ChartSeriesLoaded {
                address, result, ..
            } => {
                let key = TabKey::from(&address);
                if let Some(panel) = self.panels_by_key.get(&key).cloned() {
                    let mut updated_status = false;
                    if let Ok(ref chart_res) = result {
                        let summary = match chart_res {
                            qpeek_core::ChartDataResult::Lines {
                                total_rows_scanned,
                                downsampled,
                                series,
                                ..
                            } => format!(
                                "Chart ready · {} series · {} rows{}",
                                series.len(),
                                total_rows_scanned,
                                if *downsampled { " (MinMax)" } else { "" }
                            ),
                            qpeek_core::ChartDataResult::Candles {
                                total_rows_scanned,
                                downsampled,
                                bars,
                                ..
                            } => format!(
                                "K-Line ready · {} bars from {} rows{}",
                                bars.len(),
                                total_rows_scanned,
                                if *downsampled { " (MinMax OHLC)" } else { "" }
                            ),
                        };
                        self.status_message = summary;
                        updated_status = true;
                    }
                    panel.update(cx, |p, cx| p.ingest_chart_result(result, cx));
                    return updated_status;
                }
                false
            }

            WorkerResponse::RowTimeFound {
                address,
                query,
                result,
                ..
            } => {
                let key = TabKey::from(&address);
                match result {
                    Ok(Some(row)) => {
                        if let Some(panel) = self.panels_by_key.get(&key).cloned() {
                            panel.update(cx, |p, cx| p.jump_to_row(row, cx));
                            self.active_tab = WorkspaceViewTab::Table;
                        }
                        self.status_message =
                            format!("Jumped to row #{row} matching timestamp '{query}'");
                    }
                    Ok(None) => {
                        self.status_message =
                            format!("No row matching '{query}' found in timestamp column");
                    }
                    Err(err) => {
                        self.status_message = format!("Jump search error: {err}");
                    }
                }
                true
            }
        }
    }

    fn active_panel(&self) -> Option<Entity<DatasetTabPanel>> {
        self.active_key
            .as_ref()
            .and_then(|key| self.panels_by_key.get(key).cloned())
    }

    fn set_active_view_tab(&mut self, tab: WorkspaceViewTab, cx: &mut Context<Self>) {
        self.active_tab = tab;
        if let Some(panel) = self.active_panel() {
            panel.update(cx, |p, cx| p.set_active_view(tab, cx));
        }
        cx.notify();
    }

    fn persist_config(&mut self) {
        self.config.dark_mode = self.dark_mode;
        self.config.timezone = self.format_opts.timezone;
        self.config.raw_mode = self.format_opts.raw_mode;
        self.config.candle_scheme = self.candle_scheme;
        self.config.heatmap_mode = self.heatmap_mode;
        self.config.heatmap_intensity = self.heatmap_intensity;
        if self.last_viewport_size.0 >= 400.0 && self.last_viewport_size.1 >= 300.0 {
            self.config.window_width = self.last_viewport_size.0;
            self.config.window_height = self.last_viewport_size.1;
        }
        let _ = self.config.save_to(&self.config_path);
    }

    fn current_heatmap_config(&self) -> TableHeatmapConfig {
        TableHeatmapConfig {
            mode: self.heatmap_mode,
            intensity: self.heatmap_intensity,
            candle_scheme: self.candle_scheme,
        }
    }

    fn broadcast_heatmap_config(&mut self, cx: &mut Context<Self>) {
        self.persist_config();
        let cfg = self.current_heatmap_config();
        for panel in self.panels_by_key.values() {
            panel.update(cx, |p, cx| p.set_heatmap_config(cfg, cx));
        }
        cx.notify();
    }

    fn set_heatmap_mode(&mut self, mode: TableHeatmapMode, cx: &mut Context<Self>) {
        self.heatmap_mode = mode;
        self.broadcast_heatmap_config(cx);
    }

    fn set_heatmap_intensity(&mut self, intensity: f32, cx: &mut Context<Self>) {
        let clamped = ((intensity * 100.0).round() / 100.0)
            .clamp(MIN_HEATMAP_INTENSITY, MAX_HEATMAP_INTENSITY);
        self.heatmap_intensity = clamped;
        self.broadcast_heatmap_config(cx);
    }

    fn evict_file_cache_if_unused(&self, file_path: &std::path::Path) {
        let still_open = self
            .panels_by_key
            .keys()
            .any(|k| k.file_path == file_path);
        if !still_open {
            self.worker.clear_active_viewport(file_path);
            let req_id = self.worker.allocate_request_id();
            let _ = self.worker.send(WorkerRequest::EvictCache {
                request_id: req_id,
                path: Some(file_path.to_path_buf()),
            });
        }
    }

    fn close_tab_by_key(&mut self, key: &TabKey, window: &mut Window, cx: &mut Context<Self>) {
        if self.panels_by_key.remove(key).is_none() {
            return;
        }
        let removed_pos = self.tab_order.iter().position(|k| k == key);
        if let Some(pos) = removed_pos {
            self.tab_order.remove(pos);
        }
        self.invalidate_quick_switcher_cache();
        // M1: Release background engine caches (Pickle/DSB/CSV) once no open tab references this file.
        self.evict_file_cache_if_unused(&key.file_path);
        // Move focus back to the workspace before tearing down the panel so any focused
        // child view (e.g. ChartView InputState or DataTable) releases focus cleanly.
        self.focus_handle.focus(window, cx);

        if self.tab_order.is_empty() {
            self.active_key = None;
            self.active_tab = WorkspaceViewTab::Table;
            self.tabs_menu_open = false;
        } else if self.active_key.as_ref() == Some(key) {
            let next_ix = removed_pos.unwrap_or(0).min(self.tab_order.len() - 1);
            let next_key = self.tab_order[next_ix].clone();
            if let Some(next_panel) = self.panels_by_key.get(&next_key) {
                self.active_tab = next_panel.read(cx).active_view();
            }
            if let Some(node_id) = Self::find_tree_node_id_for_tab(&self.tree_roots, &next_key) {
                self.scroll_sidebar_to_node_id(&node_id);
                self.selected_node_id = Some(node_id);
            }
            self.active_key = Some(next_key);
            self.tab_scroll_handle.scroll_to_item(next_ix);
        }
        self.status_message = "Closed tab · cache released · 0 handles held".to_string();
        cx.notify();
    }

    fn close_other_tabs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.tabs_menu_open = false;
        let Some(active) = self.active_key.clone() else {
            return;
        };
        let to_close: Vec<TabKey> = self
            .tab_order
            .iter()
            .filter(|k| *k != &active)
            .cloned()
            .collect();
        let closed_count = to_close.len();
        for key in to_close {
            self.panels_by_key.remove(&key);
            self.tab_order.retain(|k| k != &key);
            self.evict_file_cache_if_unused(&key.file_path);
        }
        if closed_count > 0 {
            self.invalidate_quick_switcher_cache();
            self.focus_handle.focus(window, cx);
            self.tab_scroll_handle.set_offset(point(px(0.0), px(0.0)));
            self.status_message =
                format!("Closed {closed_count} other tab(s) · cache released · 0 handles held");
            cx.notify();
        }
    }

    fn close_all_tabs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.tabs_menu_open = false;
        if self.tab_order.is_empty() {
            return;
        }
        let closed_count = self.tab_order.len();
        let keys: Vec<TabKey> = self.tab_order.drain(..).collect();
        self.panels_by_key.clear();
        for key in &keys {
            self.evict_file_cache_if_unused(&key.file_path);
        }
        self.active_key = None;
        self.active_tab = WorkspaceViewTab::Table;
        self.invalidate_quick_switcher_cache();
        self.focus_handle.focus(window, cx);
        self.tab_scroll_handle.set_offset(point(px(0.0), px(0.0)));
        self.status_message =
            format!("Closed all {closed_count} tab(s) · cache released · 0 handles held");
        cx.notify();
    }

    fn close_active_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(key) = self.active_key.clone() {
            self.close_tab_by_key(&key, window, cx);
        }
    }

    fn remove_tree_root(&mut self, root_id: &str, window: &mut Window, cx: &mut Context<Self>) {
        let Some(pos) = self.tree_roots.iter().position(|n| n.id == root_id) else {
            return;
        };
        let removed = self.tree_roots.remove(pos);
        self.expanded_ids.remove(&removed.id);
        self.loading_ids.remove(&removed.id);
        self.mark_tree_dirty();
        if self.selected_node_id.as_deref() == Some(removed.id.as_str()) {
            self.selected_node_id = None;
        }

        let (root_path, is_dir) = match &removed.kind {
            TreeNodeKind::Directory { path } => (Some(path.clone()), true),
            TreeNodeKind::File { path, .. } => (Some(path.clone()), false),
            _ => (None, false),
        };

        if let Some(path) = root_path {
            let matching_keys: Vec<TabKey> = self
                .panels_by_key
                .keys()
                .filter(|k| {
                    if is_dir {
                        k.file_path.starts_with(&path)
                    } else {
                        k.file_path == path
                    }
                })
                .cloned()
                .collect();
            for key in matching_keys {
                self.close_tab_by_key(&key, window, cx);
            }

            self.tracked_stamps.retain(|p, _| {
                if is_dir {
                    !p.starts_with(&path)
                } else {
                    p != &path
                }
            });
            self.modified_files.retain(|p| {
                if is_dir {
                    !p.starts_with(&path)
                } else {
                    p != &path
                }
            });
            let req_id = self.worker.allocate_request_id();
            if is_dir {
                let _ = self.worker.send(WorkerRequest::EvictCachePrefix {
                    request_id: req_id,
                    dir_prefix: path,
                });
            } else {
                self.worker.clear_active_viewport(&path);
                let _ = self.worker.send(WorkerRequest::EvictCache {
                    request_id: req_id,
                    path: Some(path),
                });
            }
        }
        self.status_message = format!("Closed '{}' · 0 handles held", removed.name);
        cx.notify();
    }

    fn clear_all_roots(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.focus_handle.focus(window, cx);
        self.tree_roots.clear();
        self.expanded_ids.clear();
        self.loading_ids.clear();
        self.selected_node_id = None;
        self.mark_tree_dirty();
        self.sidebar_scroll_handle
            .scroll_to_item(0, ScrollStrategy::Top);
        self.tab_order.clear();
        self.panels_by_key.clear();
        self.active_key = None;
        self.tabs_menu_open = false;
        self.active_tab = WorkspaceViewTab::Table;
        self.tracked_stamps.clear();
        self.modified_files.clear();
        let req_id = self.worker.allocate_request_id();
        let _ = self.worker.send(WorkerRequest::EvictCache {
            request_id: req_id,
            path: None,
        });
        self.status_message = "Cleared workspace · 0 handles held".to_string();
        cx.notify();
    }

    fn broadcast_format_opts(&mut self, cx: &mut Context<Self>) {
        self.persist_config();
        let opts = self.format_opts;
        for panel in self.panels_by_key.values() {
            panel.update(cx, |p, cx| p.set_format_opts(opts, cx));
        }
        cx.notify();
    }

    fn toggle_candle_scheme(&mut self, cx: &mut Context<Self>) {
        let next = match self.candle_scheme {
            CandleColorScheme::RedUpGreenDown => CandleColorScheme::GreenUpRedDown,
            CandleColorScheme::GreenUpRedDown => CandleColorScheme::RedUpGreenDown,
        };
        self.set_candle_scheme(next, cx);
    }

    fn set_candle_scheme(&mut self, scheme: CandleColorScheme, cx: &mut Context<Self>) {
        self.candle_scheme = scheme;
        self.persist_config();
        for panel in self.panels_by_key.values() {
            panel.update(cx, |p, cx| p.set_candle_scheme(scheme, cx));
        }
        cx.notify();
    }

    fn open_overlay(&mut self, overlay: ActiveOverlay, window: &mut Window, cx: &mut Context<Self>) {
        if overlay == ActiveOverlay::GoToRowOrTime && self.active_panel().is_none() {
            self.status_message = "Open a dataset first before pressing Ctrl+G".to_string();
            cx.notify();
            return;
        }
        self.options_menu_open = false;
        self.help_menu_open = false;
        self.tabs_menu_open = false;
        self.csv_menu = ActiveCsvMenu::None;
        self.active_overlay = overlay;
        self.overlay_selected_idx = 0;
        if matches!(overlay, ActiveOverlay::QuickSwitcher | ActiveOverlay::GoToRowOrTime) {
            self.overlay_input.update(cx, |inp, cx| {
                inp.set_value("", window, cx);
                inp.focus(window, cx);
            });
        }
        cx.notify();
    }

    fn open_unlock_modal(
        &mut self,
        path: PathBuf,
        message: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.active_overlay == ActiveOverlay::UnlockDatabase
            && self.unlock_target_path.as_ref() == Some(&path)
        {
            return;
        }
        self.options_menu_open = false;
        self.help_menu_open = false;
        self.tabs_menu_open = false;
        self.csv_menu = ActiveCsvMenu::None;
        self.active_overlay = ActiveOverlay::UnlockDatabase;
        self.unlock_target_path = Some(path);
        self.unlock_cipher = SqliteCipherChoice::Auto;
        self.unlock_raw_hex = false;
        self.unlock_error = None;
        self.unlock_busy = false;
        self.unlock_password_input.update(cx, |inp, cx| {
            inp.set_value("", window, cx);
            inp.set_masked(true, window, cx);
            inp.focus(window, cx);
        });
        if let Some(msg) = message {
            self.status_message = msg;
        }
        cx.notify();
    }

    fn submit_database_unlock(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.unlock_busy {
            return;
        }
        let Some(path) = self.unlock_target_path.clone() else {
            return;
        };
        let passphrase = self.unlock_password_input.read(cx).value().to_string();
        if passphrase.is_empty() {
            self.unlock_error = Some("Please enter a password or raw hex key.".to_string());
            self.unlock_password_input
                .update(cx, |inp, cx| inp.focus(window, cx));
            cx.notify();
            return;
        }
        self.unlock_busy = true;
        self.unlock_error = None;
        let req_id = self.worker.allocate_request_id();
        let _ = self.worker.send(WorkerRequest::UnlockDatabase {
            request_id: req_id,
            path: path.clone(),
            key: SqliteKeyConfig {
                passphrase,
                cipher: self.unlock_cipher,
                is_raw_hex: self.unlock_raw_hex,
            },
        });
        self.status_message = format!(
            "Unlocking '{}' ({})...",
            path.display(),
            self.unlock_cipher.label()
        );
        cx.notify();
    }

    fn open_file_associations_modal(&mut self, cx: &mut Context<Self>) {
        self.options_menu_open = false;
        self.help_menu_open = false;
        self.tabs_menu_open = false;
        self.csv_menu = ActiveCsvMenu::None;
        let status = file_assoc::inspect_associations();
        self.assoc_selected_groups = status.initial_selected_groups();
        self.assoc_status = Some(status);
        self.assoc_feedback = None;
        self.active_overlay = ActiveOverlay::FileAssociations;
        cx.notify();
    }

    fn apply_file_associations(&mut self, cx: &mut Context<Self>) {
        match file_assoc::apply_associations(&self.assoc_selected_groups) {
            Ok(0) => {
                let status = file_assoc::inspect_associations();
                self.assoc_status = Some(status);
                self.assoc_feedback = Some((
                    false,
                    "All qpeek file associations removed from HKCU\\Software\\Classes.".to_string(),
                ));
                self.status_message = "Cleared Windows file associations (HKCU)".to_string();
            }
            Ok(count) => {
                let status = file_assoc::inspect_associations();
                self.assoc_status = Some(status);
                self.assoc_feedback = Some((
                    false,
                    format!(
                        "Registered {count} extension(s) in HKCU\\Software\\Classes (no admin required) and refreshed Explorer."
                    ),
                ));
                self.status_message = format!("Registered {count} Windows file association(s) (HKCU)");
            }
            Err(err) => {
                self.assoc_feedback = Some((true, err.clone()));
                self.status_message = format!("File association error: {err}");
            }
        }
        cx.notify();
    }

    fn unregister_file_associations(&mut self, cx: &mut Context<Self>) {
        match file_assoc::unregister_all_associations() {
            Ok(()) => {
                let status = file_assoc::inspect_associations();
                self.assoc_selected_groups.clear();
                self.assoc_status = Some(status);
                self.assoc_feedback = Some((
                    false,
                    "Unregistered all qpeek file associations and ProgID keys cleanly.".to_string(),
                ));
                self.status_message = "Unregistered all Windows file associations (HKCU)".to_string();
            }
            Err(err) => {
                self.assoc_feedback = Some((true, err.clone()));
                self.status_message = format!("Unregister error: {err}");
            }
        }
        cx.notify();
    }

    fn close_overlay(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let had_menu = self.options_menu_open
            || self.help_menu_open
            || self.tabs_menu_open
            || self.csv_menu != ActiveCsvMenu::None;
        self.options_menu_open = false;
        self.help_menu_open = false;
        self.tabs_menu_open = false;
        self.csv_menu = ActiveCsvMenu::None;
        if self.active_overlay == ActiveOverlay::UnlockDatabase {
            self.unlock_password_input.update(cx, |inp, cx| {
                inp.set_value("", window, cx);
                inp.set_masked(true, window, cx);
            });
            self.unlock_target_path = None;
            self.unlock_error = None;
            self.unlock_busy = false;
        }
        if self.active_overlay != ActiveOverlay::None || had_menu {
            self.active_overlay = ActiveOverlay::None;
            self.overlay_selected_idx = 0;
            self.invalidate_quick_switcher_cache();
            self.focus_handle.focus(window, cx);
            cx.notify();
        }
    }

    fn quick_switcher_matches(&self, cx: &App) -> Vec<QuickSearchItem> {
        let all = {
            let mut guard = self.quick_switcher_cache.borrow_mut();
            if let Some(cached) = guard.as_ref() {
                Arc::clone(cached)
            } else {
                let open_addrs: Vec<DatasetAddress> = self
                    .panels_by_key
                    .values()
                    .map(|p| p.read(cx).address().clone())
                    .collect();
                let built = Arc::new(collect_searchable_items(&self.tree_roots, &open_addrs));
                *guard = Some(Arc::clone(&built));
                built
            }
        };
        let query = self.overlay_input.read(cx).value();
        filter_quick_items(&all, &query, 18)
    }

    fn select_quick_item(
        &mut self,
        item: QuickSearchItem,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.close_overlay(window, cx);
        // For unexpanded HDF5 files, expand the file node in tree so datasets appear
        let is_unexpanded_h5_root = item.address.format == qpeek_core::FileFormat::Hdf5
            && (item.address.internal_path.is_empty() || item.address.internal_path == "/");
        if is_unexpanded_h5_root {
            let file_id = format!("file:{}", item.address.file_path.display());
            self.expanded_ids.insert(file_id.clone());
            self.selected_node_id = Some(file_id.clone());
            self.loading_ids.insert(file_id.clone());
            self.mark_tree_dirty();
            self.scroll_sidebar_to_node_id(&file_id);
            let req_id = self.worker.allocate_request_id();
            let _ = self.worker.send(WorkerRequest::InspectFile {
                request_id: req_id,
                path: item.address.file_path.clone(),
            });
            self.status_message =
                format!("Inspecting HDF5 '{}'...", item.address.file_path.display());
            cx.notify();
            return;
        }
        self.open_dataset_tab(item.address, window, cx);
    }

    fn confirm_active_overlay(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match self.active_overlay {
            ActiveOverlay::None => {}
            ActiveOverlay::About | ActiveOverlay::FileAssociations => {
                self.close_overlay(window, cx);
            }
            ActiveOverlay::UnlockDatabase => {
                self.submit_database_unlock(window, cx);
            }
            ActiveOverlay::QuickSwitcher => {
                let matches = self.quick_switcher_matches(cx);
                if let Some(item) = matches
                    .get(self.overlay_selected_idx)
                    .or_else(|| matches.first())
                    .cloned()
                {
                    self.select_quick_item(item, window, cx);
                } else {
                    self.close_overlay(window, cx);
                }
            }
            ActiveOverlay::GoToRowOrTime => {
                let query = self.overlay_input.read(cx).value().to_string();
                let Some(panel) = self.active_panel() else {
                    self.close_overlay(window, cx);
                    return;
                };
                let Some(meta) = panel.read(cx).meta().cloned() else {
                    self.status_message = "Dataset metadata is still loading...".to_string();
                    self.close_overlay(window, cx);
                    return;
                };
                let time_col = find_primary_time_column(&meta);
                let target = parse_jump_query(&query, meta.row_count, time_col.is_some());
                self.close_overlay(window, cx);

                match target {
                    Some(JumpTarget::Row(row)) => {
                        panel.update(cx, |p, cx| p.jump_to_row(row, cx));
                        self.active_tab = WorkspaceViewTab::Table;
                        self.status_message =
                            format!("Jumped to row #{row} / {}", meta.row_count.saturating_sub(1));
                    }
                    Some(JumpTarget::TimeQuery(q)) => {
                        if let Some((col_idx, col_schema)) = time_col {
                            let req_id = self.worker.allocate_request_id();
                            let _ = self.worker.send(WorkerRequest::FindRowByTime {
                                request_id: req_id,
                                address: meta.address.clone(),
                                time_col_idx: col_idx,
                                col_schema,
                                total_rows: meta.row_count,
                                query: q.clone(),
                                format_opts: self.format_opts,
                            });
                            self.status_message = format!("Searching timestamp '{q}'...");
                        } else {
                            self.status_message =
                                "No timestamp column detected; enter a numeric row index".to_string();
                        }
                    }
                    None => {}
                }
                cx.notify();
            }
        }
    }

    fn trigger_hot_reload(&mut self, cx: &mut Context<Self>) {
        // Bug 1 fix: send `InvalidateCache` (not `EvictCache`) so the worker emits `CacheInvalidated`
        // and reloads all open dataset panels + modified files cleanly!
        let req_id = self.worker.allocate_request_id();
        let _ = self.worker.send(WorkerRequest::InvalidateCache {
            request_id: req_id,
            path: None,
        });
        self.status_message = "Refreshing cache (Zero-Hold Handle)...".to_string();
        cx.notify();
    }

    fn trigger_copy_tsv(&mut self, cx: &mut Context<Self>) {
        if let Some(panel) = self.active_panel() {
            match panel.read(cx).plan_selection_tsv(cx) {
                Some(TsvExportPlan::Immediate { tsv, status }) => {
                    cx.write_to_clipboard(ClipboardItem::new_string(tsv));
                    self.status_message = status;
                    cx.notify();
                    return;
                }
                Some(TsvExportPlan::AsyncWorker {
                    address,
                    row_start,
                    row_end,
                    col_indices,
                    schemas,
                    include_headers,
                    format_opts,
                    rows,
                    cols,
                }) => {
                    let req_id = self.worker.allocate_request_id();
                    let _ = self.worker.send(WorkerRequest::CopyTableRangeTsv {
                        request_id: req_id,
                        address,
                        row_start,
                        row_end,
                        col_indices,
                        schemas,
                        include_headers,
                        format_opts,
                    });
                    self.status_message =
                        format!("Reading {rows} × {cols} cells for lossless TSV copy...");
                    cx.notify();
                    return;
                }
                None => {}
            }
        }
        self.status_message = "Select a cell, row, or Shift+Click range before pressing Ctrl+C"
            .to_string();
        cx.notify();
    }

    fn toggle_theme(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.dark_mode = !self.dark_mode;
        self.persist_config();
        let next_mode = if self.dark_mode {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        Theme::change(next_mode, Some(window), cx);
        cx.notify();
    }

    fn render_title_bar(&self, scale_factor: f32, cx: &mut Context<Self>) -> impl IntoElement {
        let active_tab = self.active_tab;
        let raw_mode = self.format_opts.raw_mode;
        let tz = self.format_opts.timezone;
        let dark_mode = self.dark_mode;
        let has_updates = !self.modified_files.is_empty();

        TitleBar::new()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        img(app_brand_icon_for_logical_px(20.0, scale_factor))
                            .w(px(20.0))
                            .h(px(20.0))
                            .flex_shrink_0(),
                    )
                    .child(
                        Button::new("open-files-btn")
                            .xsmall()
                            .ghost()
                            .label("Open File")
                            .tooltip("Open Data File (Ctrl+O)")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.open_file_dialog(false, window, cx);
                            })),
                    )
                    .child(
                        Button::new("open-folder-btn")
                            .xsmall()
                            .ghost()
                            .label("Open Folder")
                            .tooltip("Open Workspace Folder (Ctrl+Shift+O)")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.open_file_dialog(true, window, cx);
                            })),
                    )
                    .child(
                        Button::new("quick-switcher-btn")
                            .xsmall()
                            .ghost()
                            .label("Search")
                            .tooltip("Quick Search (Ctrl+P)")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.open_overlay(ActiveOverlay::QuickSwitcher, window, cx);
                            })),
                    )
                    .child(
                        Button::new("goto-row-btn")
                            .xsmall()
                            .ghost()
                            .label("Go To")
                            .tooltip("Jump to Row / Time (Ctrl+G)")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.open_overlay(ActiveOverlay::GoToRowOrTime, window, cx);
                            })),
                    )
                    .child({
                        let btn = Button::new("options-menu-btn")
                            .xsmall()
                            .label(if self.options_menu_open {
                                "Options ▴"
                            } else {
                                "Options ▾"
                            });
                        let btn = if self.options_menu_open {
                            btn.primary()
                        } else {
                            btn.ghost()
                        };
                        btn.on_click(cx.listener(|this, _, _, cx| {
                            this.csv_menu = ActiveCsvMenu::None;
                            this.help_menu_open = false;
                            this.tabs_menu_open = false;
                            this.options_menu_open = !this.options_menu_open;
                            cx.notify();
                        }))
                    })
                    .child({
                        let btn = Button::new("help-menu-btn")
                            .xsmall()
                            .label(if self.help_menu_open { "Help ▴" } else { "Help ▾" });
                        let btn = if self.help_menu_open {
                            btn.primary()
                        } else {
                            btn.ghost()
                        };
                        btn.on_click(cx.listener(|this, _, _, cx| {
                            this.csv_menu = ActiveCsvMenu::None;
                            this.options_menu_open = false;
                            this.tabs_menu_open = false;
                            this.help_menu_open = !this.help_menu_open;
                            cx.notify();
                        }))
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .mr_2()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .children(
                        [
                            WorkspaceViewTab::Table,
                            WorkspaceViewTab::Chart,
                            WorkspaceViewTab::SchemaMeta,
                        ]
                        .into_iter()
                        .map(|tab| {
                            let is_selected = active_tab == tab;
                            let id = match tab {
                                WorkspaceViewTab::Table => "tab-table",
                                WorkspaceViewTab::Chart => "tab-chart",
                                WorkspaceViewTab::SchemaMeta => "tab-schema",
                            };
                            let btn = Button::new(id).xsmall().label(tab.label());
                            let btn = if is_selected {
                                btn.primary()
                            } else {
                                btn.ghost()
                            };
                            btn.on_click(cx.listener(move |this, _, _, cx| {
                                this.set_active_view_tab(tab, cx);
                            }))
                        }),
                    )
                    .when_some(
                        self.active_panel()
                            .filter(|p| p.read(cx).address().format == FileFormat::Csv),
                        |el, panel| {
                            let p = panel.read(cx);
                            let ov = p.csv_override();
                            let info = p.csv_info();
                            let enc_text = match (ov.encoding, info) {
                                (CsvEncodingChoice::Auto, Some(i)) => {
                                    format!("{} ▾", i.encoding.short_label())
                                }
                                (CsvEncodingChoice::Auto, None) => "Enc ▾".to_string(),
                                (chosen, _) => format!("{} ▾", chosen.short_label()),
                            };
                            let sep_text = match (ov.delimiter, info) {
                                (CsvDelimiterChoice::Auto, Some(i)) => {
                                    format!("Sep:{} ▾", i.delimiter.short_label())
                                }
                                (CsvDelimiterChoice::Auto, None) => "Sep ▾".to_string(),
                                (chosen, _) => format!("Sep:{} ▾", chosen.short_label()),
                            };
                            let has_header = ov
                                .has_header
                                .or_else(|| info.map(|i| i.has_header))
                                .unwrap_or(true);
                            let enc_open = self.csv_menu == ActiveCsvMenu::Encoding;
                            let sep_open = self.csv_menu == ActiveCsvMenu::Delimiter;

                            let enc_btn = Button::new("csv-encoding-btn")
                                .xsmall()
                                .label(enc_text)
                                .tooltip("CSV/TXT Character Encoding (Auto / UTF-8 / GB18030 / Big5 / UTF-16)");
                            let enc_btn = if enc_open {
                                enc_btn.primary()
                            } else {
                                enc_btn.outline()
                            };

                            let sep_btn = Button::new("csv-delimiter-btn")
                                .xsmall()
                                .label(sep_text)
                                .tooltip("CSV/TXT Field Delimiter (Auto / Comma / Tab / Pipe / Semicolon / Space)");
                            let sep_btn = if sep_open {
                                sep_btn.primary()
                            } else {
                                sep_btn.outline()
                            };

                            let hdr_btn = Button::new("csv-header-toggle")
                                .xsmall()
                                .label("Hdr")
                                .tooltip("Toggle whether row 0 is treated as column header");
                            let hdr_btn = if has_header {
                                hdr_btn.primary()
                            } else {
                                hdr_btn.outline()
                            };

                            el.child(enc_btn.on_click(cx.listener(|this, _, _, cx| {
                                this.options_menu_open = false;
                                this.help_menu_open = false;
                                this.tabs_menu_open = false;
                                this.csv_menu = if this.csv_menu == ActiveCsvMenu::Encoding {
                                    ActiveCsvMenu::None
                                } else {
                                    ActiveCsvMenu::Encoding
                                };
                                cx.notify();
                            })))
                            .child(sep_btn.on_click(cx.listener(|this, _, _, cx| {
                                this.options_menu_open = false;
                                this.help_menu_open = false;
                                this.tabs_menu_open = false;
                                this.csv_menu = if this.csv_menu == ActiveCsvMenu::Delimiter {
                                    ActiveCsvMenu::None
                                } else {
                                    ActiveCsvMenu::Delimiter
                                };
                                cx.notify();
                            })))
                            .child(hdr_btn.on_click(cx.listener(move |this, _, _, cx| {
                                let mut next = ov;
                                next.has_header = Some(!has_header);
                                this.apply_active_csv_override(next, cx);
                            })))
                        },
                    )
                    .child(
                        Button::new("copy-tsv-btn")
                            .xsmall()
                            .ghost()
                            .label("Copy TSV")
                            .tooltip("Copy Selection as TSV (Ctrl+C)")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.trigger_copy_tsv(cx);
                            })),
                    )
                    .child(
                        Button::new("toggle-tz")
                            .xsmall()
                            .outline()
                            .label(tz.label())
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.format_opts.timezone = this.format_opts.timezone.toggle();
                                this.broadcast_format_opts(cx);
                            })),
                    )
                    .child({
                        let btn = Button::new("toggle-raw").xsmall().label("Raw");
                        let btn = if raw_mode { btn.primary() } else { btn.outline() };
                        btn.on_click(cx.listener(|this, _, _, cx| {
                            this.format_opts.raw_mode = !this.format_opts.raw_mode;
                            this.broadcast_format_opts(cx);
                        }))
                    })
                    .child({
                        let btn = Button::new("hot-reload-f5")
                            .xsmall()
                            .label(if has_updates { "Reload*" } else { "Reload" })
                            .tooltip("Lock-Free Hot Reload (F5)");
                        let btn = if has_updates { btn.warning() } else { btn.ghost() };
                        btn.on_click(cx.listener(|this, _, _, cx| {
                            this.trigger_hot_reload(cx);
                        }))
                    })
                    .child(
                        Button::new("toggle-theme")
                            .xsmall()
                            .ghost()
                            .label(if dark_mode { "Dark" } else { "Light" })
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.toggle_theme(window, cx);
                            })),
                    ),
            )
    }

    fn render_tree_row(
        &self,
        ix: usize,
        row: &FlatTreeRow,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let border_color = theme.border;
        let fg = theme.foreground;
        let fg_muted = theme.muted_foreground;
        let list_active = theme.list_active;
        let list_hover = theme.list_hover;
        let accent = theme.primary;
        let mono_font = theme.mono_font_family.clone();

        let is_selected = self.selected_node_id.as_deref() == Some(&row.id);
        let is_modified = row
            .file_path
            .as_ref()
            .is_some_and(|p| self.modified_files.contains(p));
        let indent = px((row.depth as f32) * 14.0 + 6.0);

        let chevron = if !row.expandable {
            "·"
        } else if row.is_loading {
            "…"
        } else if row.expanded {
            "▾"
        } else {
            "▸"
        };

        let kind_icon = match &row.kind {
            TreeNodeKind::Directory { .. } => "📁",
            TreeNodeKind::File { .. } => "📄",
            TreeNodeKind::Group { .. } => "🗂",
            TreeNodeKind::Dataset { .. } => "⊞",
            TreeNodeKind::ScalarPreview { .. } => "◈",
            TreeNodeKind::Broken { .. } => "⚠",
        };

        let badge_text = row.badge.clone().unwrap_or_default();
        let is_root_row = row.depth == 0;
        let root_id_for_close = row.id.clone();
        let row_clone = row.clone();
        let row_for_chevron = row.clone();
        let name_text = row.name.clone();

        // Strict uniform 25px item height so `uniform_list` measures O(1) and virtualizes 10,000+ rows smoothly.
        div()
            .w_full()
            .h(px(25.0))
            .px_1p5()
            .pr_3()
            .py(px(1.0))
            .child(
                div()
                    .id(("tree-row", ix))
                    .size_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pl(indent)
                    .pr_2()
                    .rounded(px(4.0))
                    .cursor_pointer()
                    .bg(if is_selected {
                        list_active
                    } else {
                        gpui_kit::transparent_black()
                    })
                    .hover(move |s| s.bg(list_hover))
                    .on_click(cx.listener(move |this, _event: &ClickEvent, window, cx| {
                        this.on_tree_row_click(&row_clone, window, cx);
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .overflow_hidden()
                            .child(
                                div()
                                    .id(("tree-chevron", ix))
                                    .w(px(14.0))
                                    .text_xs()
                                    .text_color(fg_muted)
                                    .on_click(cx.listener(
                                        move |this, _event: &ClickEvent, _w, cx| {
                                            cx.stop_propagation();
                                            this.toggle_tree_node_expand(&row_for_chevron, cx);
                                        },
                                    ))
                                    .child(chevron),
                            )
                            .child(div().text_xs().child(kind_icon))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(if is_selected { accent } else { fg })
                                    .truncate()
                                    .child(name_text),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .flex_shrink_0()
                            .when(is_modified, |el| {
                                el.child(
                                    div()
                                        .w(px(6.0))
                                        .h(px(6.0))
                                        .rounded_full()
                                        .bg(rgb(0xf59e0b)),
                                )
                            })
                            .when(!badge_text.is_empty(), |el| {
                                el.child(
                                    div()
                                        .font_family(mono_font)
                                        .text_xs()
                                        .text_color(fg_muted)
                                        .child(badge_text),
                                )
                            })
                            .when(is_root_row, |el| {
                                el.child(
                                    div()
                                        .id(("tree-close", ix))
                                        .px_1()
                                        .rounded(px(3.0))
                                        .text_xs()
                                        .text_color(fg_muted)
                                        .hover(move |s| s.bg(border_color).text_color(fg))
                                        .on_click(cx.listener(
                                            move |this, _ev: &ClickEvent, window, cx| {
                                                cx.stop_propagation();
                                                this.remove_tree_root(
                                                    &root_id_for_close,
                                                    window,
                                                    cx,
                                                );
                                            },
                                        ))
                                        .child("×"),
                                )
                            }),
                    ),
            )
    }

    fn render_sidebar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let flat_rows = self.ensure_flat_tree_rows();
        let row_count = flat_rows.len();
        let has_roots = !self.tree_roots.is_empty();

        let theme = cx.theme();
        let border_color = theme.border;
        let sidebar_bg = theme.sidebar;
        let fg_muted = theme.muted_foreground;

        div()
            .flex()
            .flex_col()
            .w(px(self.config.sidebar_width))
            .flex_shrink_0()
            .h_full()
            .bg(sidebar_bg)
            .border_r_1()
            .border_color(border_color)
            .child(
                div()
                    .px_3()
                    .py_1p5()
                    .border_b_1()
                    .border_color(border_color)
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(fg_muted)
                            .child("EXPLORER"),
                    )
                    .child(if has_roots {
                        Button::new("explorer-clear-all")
                            .xsmall()
                            .ghost()
                            .label("Clear")
                            .tooltip("Close all opened files & tabs")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.clear_all_roots(window, cx);
                            }))
                            .into_any_element()
                    } else {
                        div()
                            .text_xs()
                            .text_color(fg_muted)
                            .child("Click to Open Tab")
                            .into_any_element()
                    }),
            )
            .child(if row_count == 0 {
                div()
                    .flex()
                    .flex_col()
                    .p_3()
                    .gap_2()
                    .text_xs()
                    .text_color(fg_muted)
                    .child("Drop files/folders here or press Ctrl+O:")
                    .child("• CSV / TXT (.csv, .tsv, .txt, .log, .gz, .zst)")
                    .child("• JSON / JSONL (.json, .jsonl, .ndjson, .gz, .zst)")
                    .child("• Parquet (.parquet, .parq, .pq)")
                    .child("• Arrow / Feather (.arrow, .arrows, .feather, .ipc, .ftr)")
                    .child("• Pickle (.pkl, .pickle, .pk, .gz, .zst)")
                    .child("• NumPy (.npy, .npz, .gz, .zst)")
                    .child("• HDF5 (.h5, .hdf5)")
                    .child("• SQLite (.sqlite, .sqlite3, .db3, .db, .gz, .zst)")
                    .child("• DuckDB (.duckdb, .ddb, .db · plugins\\duckdb.dll)")
                    .child("• WonderTrader DSB (.dsb, .dmb)")
                    .into_any_element()
            } else {
                div()
                    .relative()
                    .flex_1()
                    .size_full()
                    .overflow_hidden()
                    .child(
                        uniform_list(
                            "hybrid-tree-uniform-list",
                            row_count,
                            cx.processor(
                                move |this,
                                      visible_range: std::ops::Range<usize>,
                                      _window,
                                      cx| {
                                    let mut items = Vec::with_capacity(
                                        visible_range.end.saturating_sub(visible_range.start),
                                    );
                                    for ix in visible_range {
                                        if let Some(row) = flat_rows.get(ix) {
                                            items.push(this.render_tree_row(ix, row, cx));
                                        }
                                    }
                                    items
                                },
                            ),
                        )
                        .size_full()
                        .with_sizing_behavior(ListSizingBehavior::Auto)
                        .track_scroll(&self.sidebar_scroll_handle),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .right_0()
                            .bottom_0()
                            .w(Scrollbar::width())
                            .child(
                                Scrollbar::vertical(&self.sidebar_scroll_handle)
                                    .viewport_from_layout()
                                    .mode(ScrollbarMode::Always),
                            ),
                    )
                    .into_any_element()
            })
    }

    fn render_center_workspace(&self, scale_factor: f32, cx: &mut Context<Self>) -> impl IntoElement {
        if !self.tab_order.is_empty() {
            let theme = cx.theme();
            let primary = theme.primary;
            let hover_bg = theme.secondary;
            let hover_fg = theme.foreground;
            let muted_fg = theme.muted_foreground;

            let active_ix = self
                .active_key
                .as_ref()
                .and_then(|ak| self.tab_order.iter().position(|k| k == ak))
                .unwrap_or(0);

            let tabs: Vec<Tab> = self
                .tab_order
                .iter()
                .enumerate()
                .filter_map(|(ix, key)| {
                    let panel = self.panels_by_key.get(key)?;
                    let p = panel.read(cx);
                    let badge = p.address().format_badge();
                    let title = p.address().display_title();
                    let is_modified = p.is_externally_modified();
                    let key_for_close = key.clone();
                    let key_for_mid = key.clone();

                    let mut label = div()
                        .flex()
                        .items_center()
                        .gap_1p5()
                        .on_mouse_down(
                            MouseButton::Middle,
                            cx.listener(move |this, _, window, cx| {
                                cx.stop_propagation();
                                this.close_tab_by_key(&key_for_mid, window, cx);
                            }),
                        )
                        .child(
                            div()
                                .px_1()
                                .rounded(px(3.0))
                                .bg(primary.opacity(0.18))
                                .text_color(primary)
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .flex_shrink_0()
                                .child(badge),
                        )
                        .child(
                            div()
                                .max_w(px(164.0))
                                .truncate()
                                .text_xs()
                                .child(title),
                        );

                    if is_modified {
                        label = label.child(
                            div()
                                .w(px(6.0))
                                .h(px(6.0))
                                .rounded_full()
                                .bg(rgb(0xf59e0b)),
                        );
                    }

                    let close_btn = div()
                        .id(("workspace-tab-close", ix))
                        .ml_1()
                        .px_1()
                        .rounded(px(3.0))
                        .text_xs()
                        .text_color(muted_fg)
                        .cursor_pointer()
                        .hover(move |s| s.bg(hover_bg).text_color(hover_fg))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            cx.stop_propagation();
                            this.close_tab_by_key(&key_for_close, window, cx);
                        }))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .child("×");

                    Some(Tab::new().child(label).suffix(close_btn))
                })
                .collect();

            let active_panel = self
                .active_panel()
                .or_else(|| self.tab_order.first().and_then(|k| self.panels_by_key.get(k).cloned()));

            let tab_count = self.tab_order.len();
            let border_color = theme.border;
            let tab_bar_bg = theme.tab_bar;
            let tabs_menu_open = self.tabs_menu_open;
            let max_scroll_x = f32::from(self.tab_scroll_handle.max_offset().x);
            let cur_scroll_x = f32::from(self.tab_scroll_handle.offset().x);
            let can_scroll_left = max_scroll_x > 1.0 && cur_scroll_x < -0.5;
            let can_scroll_right = max_scroll_x > 1.0 && (-cur_scroll_x) < (max_scroll_x - 0.5);

            let tab_bar = TabBar::new("qpeek-workspace-tabs")
                .track_scroll(&self.tab_scroll_handle)
                .selected_index(active_ix)
                .on_click(cx.listener(|this, ix: &usize, _window, cx| {
                    this.select_tab_by_index(*ix, cx);
                }))
                .children(tabs)
                .when(tab_count > 1, |bar| {
                    let left_btn = Button::new("tab-scroll-left")
                        .xsmall()
                        .label("‹")
                        .tooltip("Scroll Tabs Left / Previous Tab (Ctrl+Shift+Tab)");
                    let left_btn = if can_scroll_left {
                        left_btn.outline()
                    } else {
                        left_btn.ghost()
                    };

                    let right_btn = Button::new("tab-scroll-right")
                        .xsmall()
                        .label("›")
                        .tooltip("Scroll Tabs Right / Next Tab (Ctrl+Tab)");
                    let right_btn = if can_scroll_right {
                        right_btn.outline()
                    } else {
                        right_btn.ghost()
                    };

                    let list_btn = Button::new("tab-list-menu-btn")
                        .xsmall()
                        .label(if tabs_menu_open {
                            format!("{tab_count} ▴")
                        } else {
                            format!("{tab_count} ▾")
                        })
                        .tooltip("All Open Tabs & Bulk Close");
                    let list_btn = if tabs_menu_open {
                        list_btn.primary()
                    } else {
                        list_btn.ghost()
                    };

                    bar.suffix(
                        div()
                            .flex()
                            .items_center()
                            .gap_0p5()
                            .px_1p5()
                            .h_full()
                            .bg(tab_bar_bg)
                            .border_l_1()
                            .border_color(border_color)
                            .flex_shrink_0()
                            .child(left_btn.on_click(cx.listener(|this, _, _, cx| {
                                this.scroll_or_step_tabs(-1, cx);
                            })))
                            .child(right_btn.on_click(cx.listener(|this, _, _, cx| {
                                this.scroll_or_step_tabs(1, cx);
                            })))
                            .child(list_btn.on_click(cx.listener(|this, _, _, cx| {
                                this.options_menu_open = false;
                                this.help_menu_open = false;
                                this.csv_menu = ActiveCsvMenu::None;
                                this.tabs_menu_open = !this.tabs_menu_open;
                                cx.notify();
                            }))),
                    )
                });

            return div()
                .flex_1()
                .h_full()
                .flex()
                .flex_col()
                .overflow_hidden()
                .child(tab_bar)
                .child(
                    div()
                        .flex_1()
                        .overflow_hidden()
                        .children(active_panel),
                )
                .into_any_element();
        }

        let theme = cx.theme();
        let bg = theme.background;
        let card_bg = theme.secondary;
        let border_color = theme.border;
        let fg = theme.foreground;
        let fg_muted = theme.muted_foreground;

        let hdf5_summary = match &self.hdf5_info {
            Ok(info) => format!(
                "Static {} · Filters ready (zlib={}, blosc={}, lzf={}, zstd={})",
                info.summary_badge(),
                info.deflate,
                info.blosc,
                info.lzf,
                info.zstd
            ),
            Err(err) => format!("HDF5 init error: {err}"),
        };

        div()
            .flex_1()
            .h_full()
            .bg(bg)
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .p_6()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .p_6()
                    .max_w(px(660.0))
                    .rounded(px(8.0))
                    .bg(card_bg)
                    .border_1()
                    .border_color(border_color)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .child(
                                img(app_brand_icon_for_logical_px(48.0, scale_factor))
                                    .w(px(48.0))
                                    .h(px(48.0))
                                    .flex_shrink_0(),
                            )
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(fg)
                                    .child("qpeek — Zero-Hold Quant Data Explorer"),
                            ),
                    )
                    .child(
                        div()
                            .text_sm()
                            .text_color(fg_muted)
                            .child("Drag & drop .csv / .txt / .log / .json / .jsonl / .parquet / .arrow / .feather / .pkl / .npy / .npz / .h5 / .sqlite / .duckdb / .ddb / .db / .dsb files or click Open File (Ctrl+O) / Open Folder (Ctrl+Shift+O)."),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                Button::new("welcome-open-file")
                                    .primary()
                                    .small()
                                    .label("Open File (Ctrl+O)")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.open_file_dialog(false, window, cx);
                                    })),
                            )
                            .child(
                                Button::new("welcome-open-folder")
                                    .outline()
                                    .small()
                                    .label("Open Workspace Folder")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.open_file_dialog(true, window, cx);
                                    })),
                            ),
                    )
                    .child(
                        div()
                            .pt_2()
                            .border_t_1()
                            .border_color(border_color)
                            .text_xs()
                            .text_color(fg_muted)
                            .child(hdf5_summary),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(fg_muted)
                            .child(format!(
                                "All 10 Engines Ready: CSV/TXT · JSON/JSONL · Parquet · Arrow/Feather · Pickle · NumPy · Static HDF5 · {} · {} · WonderTrader DSB",
                                sqlite_runtime_badge(),
                                duckdb_runtime_badge(),
                            )),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(fg_muted)
                            .child("Shortcuts: Ctrl+O Open · Ctrl+P Quick Search · Ctrl+G Jump Row/Time · Ctrl+1/2/3 Table/Chart/Schema · Ctrl+C Copy TSV · F5 Lock-Free Reload"),
                    ),
            )
            .into_any_element()
    }

    fn render_overlay(&self, scale_factor: f32, cx: &mut Context<Self>) -> Option<AnyElement> {
        if self.active_overlay == ActiveOverlay::None {
            return None;
        }
        let theme = cx.theme();
        let card_bg = theme.background;
        let border = theme.border;
        let fg = theme.foreground;
        let fg_muted = theme.muted_foreground;
        let mono_font = theme.mono_font_family.clone();

        let dialog_content = match self.active_overlay {
            ActiveOverlay::None => return None,
            ActiveOverlay::QuickSwitcher => {
                let matches = self.quick_switcher_matches(cx);
                let sel_idx = self
                    .overlay_selected_idx
                    .min(matches.len().saturating_sub(1));

                div()
                    .w(px(560.0))
                    .max_h(px(460.0))
                    .rounded(px(8.0))
                    .bg(card_bg)
                    .border_1()
                    .border_color(border)
                    .shadow_lg()
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        div()
                            .p_2p5()
                            .border_b_1()
                            .border_color(border)
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(fg)
                                            .child("Quick Switcher — Fuzzy Search Files & Nodes (Ctrl+P)"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(fg_muted)
                                            .child("Enter Open · ↑/↓ Select · Esc Close"),
                                    ),
                            )
                            .child(Input::new(&self.overlay_input).small()),
                    )
                    .child(if matches.is_empty() {
                        div()
                            .p_4()
                            .text_xs()
                            .text_color(fg_muted)
                            .child("No matching files or dataset nodes. Open a file or folder with Ctrl+O first.")
                            .into_any_element()
                    } else {
                        div()
                            .id("quick-switcher-results")
                            .flex_1()
                            .max_h(px(340.0))
                            .overflow_y_scroll()
                            .p_1p5()
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .children(matches.into_iter().enumerate().map(|(ix, item)| {
                                let is_sel = ix == sel_idx;
                                let item_click = item.clone();
                                div()
                                    .id(("quick-item", ix))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .px_2p5()
                                    .py_1p5()
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .bg(if is_sel {
                                        theme.list_active
                                    } else {
                                        gpui_kit::transparent_black()
                                    })
                                    .hover(|s| s.bg(theme.list_hover))
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.select_quick_item(item_click.clone(), window, cx);
                                    }))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .overflow_hidden()
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(if is_sel {
                                                        theme.primary
                                                    } else {
                                                        fg
                                                    })
                                                    .truncate()
                                                    .child(item.title),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(fg_muted)
                                                    .truncate()
                                                    .child(item.subtitle),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .px_1p5()
                                            .py_0p5()
                                            .rounded(px(3.0))
                                            .bg(theme.secondary)
                                            .font_family(mono_font.clone())
                                            .text_xs()
                                            .text_color(fg_muted)
                                            .child(item.badge),
                                    )
                            }))
                            .into_any_element()
                    })
                    .into_any_element()
            }

            ActiveOverlay::GoToRowOrTime => {
                let hint = self
                    .active_panel()
                    .and_then(|p| p.read(cx).meta().cloned())
                    .map(|m| {
                        let time_hint = find_primary_time_column(&m)
                            .map(|(_, col)| {
                                format!(
                                    " · Time col '{}' (e.g. 2026-12-04 14:59 or 20261204)",
                                    col.name
                                )
                            })
                            .unwrap_or_default();
                        format!(
                            "Row 0..{}{time_hint}",
                            m.row_count.saturating_sub(1)
                        )
                    })
                    .unwrap_or_else(|| "Enter row number or timestamp".to_string());

                div()
                    .w(px(480.0))
                    .rounded(px(8.0))
                    .bg(card_bg)
                    .border_1()
                    .border_color(border)
                    .shadow_lg()
                    .p_3()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(fg)
                                    .child("Go To Row / Timestamp (Ctrl+G)"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(fg_muted)
                                    .child("Enter Jump · Esc Cancel"),
                            ),
                    )
                    .child(Input::new(&self.overlay_input).small())
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_family(mono_font)
                                    .text_xs()
                                    .text_color(fg_muted)
                                    .child(hint),
                            )
                            .child(
                                Button::new("goto-confirm-btn")
                                    .primary()
                                    .xsmall()
                                    .label("Jump")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.confirm_active_overlay(window, cx);
                                    })),
                            ),
                    )
                    .into_any_element()
            }

            ActiveOverlay::UnlockDatabase => {
                let target_name = self
                    .unlock_target_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("Encrypted Database")
                    .to_string();
                let target_full = self
                    .unlock_target_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                let cur_cipher = self.unlock_cipher;
                let raw_hex = self.unlock_raw_hex;
                let is_busy = self.unlock_busy;

                div()
                    .w(px(500.0))
                    .rounded(px(10.0))
                    .bg(card_bg)
                    .border_1()
                    .border_color(border)
                    .shadow_lg()
                    .p_4()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(fg)
                                            .child("Unlock Encrypted SQLite Database"),
                                    )
                                    .child(
                                        div()
                                            .px_1p5()
                                            .py_0p5()
                                            .rounded(px(4.0))
                                            .bg(theme.primary.opacity(0.15))
                                            .text_color(theme.primary)
                                            .font_family(mono_font.clone())
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("Read-Only"),
                                    ),
                            )
                            .child(
                                div()
                                    .font_family(mono_font.clone())
                                    .text_xs()
                                    .text_color(fg)
                                    .truncate()
                                    .child(target_name),
                            )
                            .when(!target_full.is_empty(), |el| {
                                el.child(
                                    div()
                                        .font_family(mono_font.clone())
                                        .text_xs()
                                        .text_color(fg_muted)
                                        .truncate()
                                        .child(target_full),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(fg_muted)
                                            .child(if raw_hex {
                                                "Raw Hex Key (without x'...' quotes)"
                                            } else {
                                                "Database Password / Passphrase"
                                            }),
                                    )
                                    .child({
                                        let btn = Button::new("unlock-raw-hex-toggle")
                                            .xsmall()
                                            .label(if raw_hex {
                                                "Raw Hex: ON"
                                            } else {
                                                "Raw Hex Key"
                                            })
                                            .tooltip(
                                                "Send key as raw hexadecimal bytes via PRAGMA key = \"x'...'\"",
                                            );
                                        let btn = if raw_hex {
                                            btn.primary()
                                        } else {
                                            btn.outline()
                                        };
                                        btn.on_click(cx.listener(|this, _, window, cx| {
                                            this.unlock_raw_hex = !this.unlock_raw_hex;
                                            this.unlock_error = None;
                                            this.unlock_password_input
                                                .update(cx, |inp, cx| inp.focus(window, cx));
                                            cx.notify();
                                        }))
                                    }),
                            )
                            .child(
                                Input::new(&self.unlock_password_input)
                                    .small()
                                    .mask_toggle(),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1p5()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(fg_muted)
                                            .child("Cipher Profile"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(fg_muted)
                                            .child(cur_cipher.label()),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap_1()
                                    .children(SqliteCipherChoice::ALL.iter().enumerate().map(
                                        |(ix, &choice)| {
                                            let active = choice == cur_cipher;
                                            let btn = Button::new(("unlock-cipher-opt", ix))
                                                .xsmall()
                                                .label(choice.short_label())
                                                .tooltip(choice.label());
                                            let btn = if active {
                                                btn.primary()
                                            } else {
                                                btn.outline()
                                            };
                                            btn.on_click(cx.listener(
                                                move |this, _, window, cx| {
                                                    this.unlock_cipher = choice;
                                                    this.unlock_error = None;
                                                    this.unlock_password_input.update(
                                                        cx,
                                                        |inp, cx| inp.focus(window, cx),
                                                    );
                                                    cx.notify();
                                                },
                                            ))
                                        },
                                    )),
                            ),
                    )
                    .when_some(self.unlock_error.clone(), |el, err| {
                        el.child(
                            div()
                                .px_2p5()
                                .py_1p5()
                                .rounded(px(6.0))
                                .bg(gpui_kit::rgba(0xef44441a))
                                .border_1()
                                .border_color(gpui_kit::rgba(0xef444455))
                                .text_xs()
                                .text_color(rgb(0xef4444))
                                .child(err),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .pt_1()
                            .border_t_1()
                            .border_color(border)
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(fg_muted)
                                    .child("Session memory only · Never saved to disk"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1p5()
                                    .child(
                                        Button::new("unlock-cancel-btn")
                                            .outline()
                                            .small()
                                            .label("Cancel")
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.close_overlay(window, cx);
                                            })),
                                    )
                                    .child(
                                        Button::new("unlock-submit-btn")
                                            .primary()
                                            .small()
                                            .disabled(is_busy)
                                            .label(if is_busy {
                                                "Unlocking..."
                                            } else {
                                                "Unlock"
                                            })
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.submit_database_unlock(window, cx);
                                            })),
                                    ),
                            ),
                    )
                    .into_any_element()
            }

            ActiveOverlay::FileAssociations => {
                let status = self
                    .assoc_status
                    .clone()
                    .unwrap_or_else(file_assoc::inspect_associations);
                let selected_exts = file_assoc::extensions_for_groups(&self.assoc_selected_groups);
                let has_mismatch = status.has_path_mismatch();
                let reg_count = status.registered_extensions.len();
                let status_line = if has_mismatch {
                    format!(
                        "Registered path moved ({}) — click Apply to update",
                        status
                            .registered_exe
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default()
                    )
                } else if reg_count > 0 {
                    format!("Active in HKCU · {reg_count} extension(s) registered")
                } else {
                    "Not registered yet · Recommended quant formats pre-selected".to_string()
                };

                div()
                    .w(px(620.0))
                    .max_h(px(620.0))
                    .rounded(px(10.0))
                    .bg(card_bg)
                    .border_1()
                    .border_color(border)
                    .shadow_lg()
                    .p_4()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(fg)
                                            .child("Windows File Associations (Default Open-With)"),
                                    )
                                    .child(
                                        div()
                                            .px_1p5()
                                            .py_0p5()
                                            .rounded(px(4.0))
                                            .bg(theme.primary.opacity(0.15))
                                            .text_color(theme.primary)
                                            .font_family(mono_font.clone())
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("HKCU · No Admin"),
                                    ),
                            )
                            .child(
                                div()
                                    .font_family(mono_font.clone())
                                    .text_xs()
                                    .text_color(fg_muted)
                                    .truncate()
                                    .child(format!("Exe: {}", status.current_exe.display())),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(if has_mismatch {
                                        rgb(0xf59e0b).into()
                                    } else if reg_count > 0 {
                                        theme.primary
                                    } else {
                                        fg_muted
                                    })
                                    .child(status_line),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(
                                        Button::new("assoc-sel-rec")
                                            .xsmall()
                                            .outline()
                                            .label("Recommended")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.assoc_selected_groups =
                                                    file_assoc::recommended_group_ids();
                                                this.assoc_feedback = None;
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        Button::new("assoc-sel-all")
                                            .xsmall()
                                            .outline()
                                            .label("Select All")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.assoc_selected_groups =
                                                    file_assoc::all_group_ids();
                                                this.assoc_feedback = None;
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        Button::new("assoc-sel-clear")
                                            .xsmall()
                                            .ghost()
                                            .label("Clear")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.assoc_selected_groups.clear();
                                                this.assoc_feedback = None;
                                                cx.notify();
                                            })),
                                    ),
                            )
                            .child(
                                div()
                                    .font_family(mono_font.clone())
                                    .text_xs()
                                    .text_color(fg_muted)
                                    .child(format!(
                                        "{}/{} groups · {} extensions",
                                        self.assoc_selected_groups.len(),
                                        ASSOC_GROUPS.len(),
                                        selected_exts.len()
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .id("file-assoc-groups-scroll")
                            .max_h(px(330.0))
                            .overflow_y_scroll()
                            .pr_1()
                            .flex()
                            .flex_col()
                            .gap_1p5()
                            .children(ASSOC_GROUPS.iter().enumerate().map(|(ix, group)| {
                                let checked = self.assoc_selected_groups.contains(group.id);
                                let already_reg = group
                                    .extensions
                                    .iter()
                                    .all(|ext| status.registered_extensions.contains(*ext));
                                let group_id = group.id;
                                let ext_text = group.extensions.join("  ");
                                div()
                                    .id(("assoc-group-row", ix))
                                    .px_2p5()
                                    .py_1p5()
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .border_1()
                                    .border_color(if checked {
                                        theme.primary.opacity(0.6)
                                    } else {
                                        border
                                    })
                                    .bg(if checked {
                                        theme.primary.opacity(0.08)
                                    } else {
                                        theme.secondary.opacity(0.45)
                                    })
                                    .hover(|s| s.bg(theme.list_hover))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        if !this.assoc_selected_groups.remove(group_id) {
                                            this.assoc_selected_groups.insert(group_id);
                                        }
                                        this.assoc_feedback = None;
                                        cx.notify();
                                    }))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap_2()
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap_2()
                                            .overflow_hidden()
                                            .child(
                                                div()
                                                    .w(px(16.0))
                                                    .text_sm()
                                                    .text_color(if checked {
                                                        theme.primary
                                                    } else {
                                                        fg_muted
                                                    })
                                                    .child(if checked { "☑" } else { "☐" }),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_col()
                                                    .overflow_hidden()
                                                    .child(
                                                        div()
                                                            .flex()
                                                            .items_center()
                                                            .gap_1p5()
                                                            .child(
                                                                div()
                                                                    .text_xs()
                                                                    .font_weight(
                                                                        FontWeight::SEMIBOLD,
                                                                    )
                                                                    .text_color(fg)
                                                                    .child(group.label),
                                                            )
                                                            .child(
                                                                div()
                                                                    .text_xs()
                                                                    .text_color(fg_muted)
                                                                    .child(group.note),
                                                            ),
                                                    )
                                                    .child(
                                                        div()
                                                            .font_family(mono_font.clone())
                                                            .text_xs()
                                                            .text_color(if checked {
                                                                theme.primary
                                                            } else {
                                                                fg_muted
                                                            })
                                                            .truncate()
                                                            .child(ext_text),
                                                    ),
                                            ),
                                    )
                                    .when(already_reg, |el| {
                                        el.child(
                                            div()
                                                .px_1p5()
                                                .py_0p5()
                                                .rounded(px(3.0))
                                                .bg(theme.secondary)
                                                .font_family(mono_font.clone())
                                                .text_xs()
                                                .text_color(fg_muted)
                                                .flex_shrink_0()
                                                .child("Bound"),
                                        )
                                    })
                            })),
                    )
                    .when_some(self.assoc_feedback.clone(), |el, (is_err, msg)| {
                        el.child(
                            div()
                                .px_2p5()
                                .py_1p5()
                                .rounded(px(6.0))
                                .bg(if is_err {
                                    gpui_kit::rgba(0xef44441a)
                                } else {
                                    gpui_kit::rgba(0x22c55e1a)
                                })
                                .border_1()
                                .border_color(if is_err {
                                    gpui_kit::rgba(0xef444455)
                                } else {
                                    gpui_kit::rgba(0x22c55e55)
                                })
                                .text_xs()
                                .text_color(if is_err {
                                    rgb(0xef4444)
                                } else {
                                    rgb(0x22c55e)
                                })
                                .child(msg),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .pt_1()
                            .border_t_1()
                            .border_color(border)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1p5()
                                    .child(
                                        Button::new("assoc-win-settings")
                                            .ghost()
                                            .xsmall()
                                            .label("Windows Default Apps")
                                            .tooltip(
                                                "Open Windows Settings -> Default Apps for protected extensions",
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Err(err) =
                                                    file_assoc::open_system_default_apps()
                                                {
                                                    this.assoc_feedback = Some((true, err));
                                                    cx.notify();
                                                }
                                            })),
                                    )
                                    .child(
                                        Button::new("assoc-unregister-all")
                                            .outline()
                                            .xsmall()
                                            .label("Unregister All")
                                            .tooltip(
                                                "Cleanly remove all qpeek entries from HKCU\\Software\\Classes",
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.unregister_file_associations(cx);
                                            })),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1p5()
                                    .child(
                                        Button::new("assoc-close-btn")
                                            .outline()
                                            .small()
                                            .label("Close")
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.close_overlay(window, cx);
                                            })),
                                    )
                                    .child(
                                        Button::new("assoc-apply-btn")
                                            .primary()
                                            .small()
                                            .label("Apply Associations")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.apply_file_associations(cx);
                                            })),
                                    ),
                            ),
                    )
                    .into_any_element()
            }

            ActiveOverlay::About => {
                let hdf5_ver = match &self.hdf5_info {
                    Ok(info) => info.summary_badge(),
                    Err(_) => "libhdf5 static".to_string(),
                };
                let sqlite_ver = sqlite_runtime_badge();
                let duckdb_ver = duckdb_runtime_badge();

                div()
                    .w(px(460.0))
                    .rounded(px(10.0))
                    .bg(card_bg)
                    .border_1()
                    .border_color(border)
                    .shadow_lg()
                    .p_5()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3p5()
                            .child(
                                img(app_brand_icon_for_logical_px(64.0, scale_factor))
                                    .w(px(64.0))
                                    .h(px(64.0))
                                    .flex_shrink_0(),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_base()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(fg)
                                            .child("qpeek - Quant Peek - Quant Data Explorer"),
                                    )
                                    .child(
                                        div()
                                            .font_family(mono_font.clone())
                                            .text_xs()
                                            .text_color(theme.primary)
                                            .child(format!("Version v{}", env!("CARGO_PKG_VERSION"))),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .py_2p5()
                            .px_3()
                            .rounded(px(6.0))
                            .bg(theme.secondary)
                            .border_1()
                            .border_color(border)
                            .flex()
                            .flex_col()
                            .gap_1p5()
                            .text_xs()
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .child(div().text_color(fg_muted).child("Name"))
                                    .child(
                                        div()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(fg)
                                            .child("qpeek - Quant Peek - Quant Data Explorer"),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .child(div().text_color(fg_muted).child("Version"))
                                    .child(
                                        div()
                                            .font_family(mono_font.clone())
                                            .text_color(fg)
                                            .child(format!("v{}", env!("CARGO_PKG_VERSION"))),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .child(div().text_color(fg_muted).child("Author"))
                                    .child(
                                        div()
                                            .font_family(mono_font.clone())
                                            .text_color(fg)
                                            .child("bwq"),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .child(div().text_color(fg_muted).child("License"))
                                    .child(
                                        div()
                                            .font_family(mono_font.clone())
                                            .text_color(fg)
                                            .child("AGPLNC-1.0"),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(fg_muted)
                            .child(format!(
                                "Engines: CSV / TXT · JSON / JSONL · Parquet · Arrow / Feather · Pickle · NumPy · Static {hdf5_ver} · {sqlite_ver} · {duckdb_ver} · WonderTrader DSB · Zero-Hold Handle"
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .justify_end()
                            .pt_1()
                            .child(
                                Button::new("about-close-btn")
                                    .primary()
                                    .small()
                                    .label("OK")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.close_overlay(window, cx);
                                    })),
                            ),
                    )
                    .into_any_element()
            }
        };

        Some(
            div()
                .id("qpeek-overlay-backdrop")
                .absolute()
                .top_0()
                .left_0()
                .size_full()
                .bg(gpui_kit::black().opacity(0.45))
                .flex()
                .items_start()
                .justify_center()
                .pt(px(72.0))
                .capture_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                    match ev.keystroke.key.as_str() {
                        "escape" => {
                            cx.stop_propagation();
                            this.close_overlay(window, cx);
                        }
                        "down" if this.active_overlay == ActiveOverlay::QuickSwitcher => {
                            cx.stop_propagation();
                            let count = this.quick_switcher_matches(cx).len();
                            if count > 0 {
                                this.overlay_selected_idx =
                                    (this.overlay_selected_idx + 1).min(count - 1);
                                cx.notify();
                            }
                        }
                        "up" if this.active_overlay == ActiveOverlay::QuickSwitcher => {
                            cx.stop_propagation();
                            this.overlay_selected_idx =
                                this.overlay_selected_idx.saturating_sub(1);
                            cx.notify();
                        }
                        _ => {}
                    }
                }))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, window, cx| {
                        this.close_overlay(window, cx);
                    }),
                )
                .child(dialog_content)
                .into_any_element(),
        )
    }

    fn render_options_menu(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if !self.options_menu_open {
            return None;
        }
        let theme = cx.theme();
        let card_bg = theme.background;
        let border = theme.border;
        let fg = theme.foreground;
        let fg_muted = theme.muted_foreground;
        let primary = theme.primary;
        let list_hover = theme.list_hover;
        let mono_font = theme.mono_font_family.clone();
        let cur_mode = self.heatmap_mode;
        let cur_intensity = self.heatmap_intensity;
        let cur_scheme = self.candle_scheme;
        let is_dark = theme.mode == ThemeMode::Dark;

        let coral_rgb: (u8, u8, u8) = if is_dark {
            (220, 106, 114)
        } else {
            (206, 82, 92)
        };
        let sage_rgb: (u8, u8, u8) = if is_dark {
            (102, 182, 142)
        } else {
            (58, 152, 110)
        };
        let (up_rgb, down_rgb) = match cur_scheme {
            CandleColorScheme::RedUpGreenDown => (coral_rgb, sage_rgb),
            CandleColorScheme::GreenUpRedDown => (sage_rgb, coral_rgb),
        };
        let make_swatch = |rgb: (u8, u8, u8), alpha: f32| -> Hsla {
            let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u32;
            let hex = (u32::from(rgb.0) << 24)
                | (u32::from(rgb.1) << 16)
                | (u32::from(rgb.2) << 8)
                | a;
            gpui_kit::rgba(hex).into()
        };

        const PRESETS: &[(f32, &str)] = &[
            (0.08, "Ultra Subtle"),
            (0.11, "Subtle"),
            (0.15, "Balanced (Default)"),
            (0.19, "Medium"),
            (0.24, "Rich"),
        ];

        Some(
            div()
                .id("qpeek-options-menu-backdrop")
                .absolute()
                .top_0()
                .left_0()
                .size_full()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _window, cx| {
                        this.options_menu_open = false;
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(34.0))
                        .left(px(266.0))
                        .w(px(252.0))
                        .rounded(px(6.0))
                        .bg(card_bg)
                        .border_1()
                        .border_color(border)
                        .shadow_lg()
                        .p_2()
                        .flex()
                        .flex_col()
                        .gap_1p5()
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .px_1()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(fg_muted)
                                .child("Table Value Coloring")
                                .child(
                                    div()
                                        .font_family(mono_font.clone())
                                        .text_color(fg)
                                        .child(cur_mode.short_label()),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .children(TableHeatmapMode::ALL.iter().enumerate().map(
                                    |(ix, &mode)| {
                                        let active = mode == cur_mode;
                                        let btn = Button::new(("opt-heat-mode", ix))
                                            .xsmall()
                                            .label(mode.short_label());
                                        let btn = if active { btn.primary() } else { btn.outline() };
                                        btn.on_click(cx.listener(move |this, _, _, cx| {
                                            this.set_heatmap_mode(mode, cx);
                                        }))
                                    },
                                )),
                        )
                        .child(div().h(px(1.0)).w_full().bg(border).my_0p5())
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .px_1()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(fg_muted)
                                .child("Up / Down Color (Table & K-Line)"),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child({
                                    let active =
                                        cur_scheme == CandleColorScheme::RedUpGreenDown;
                                    let btn = Button::new("opt-color-red-up")
                                        .xsmall()
                                        .label("Up: Red");
                                    let btn = if active { btn.primary() } else { btn.outline() };
                                    btn.on_click(cx.listener(|this, _, _, cx| {
                                        this.set_candle_scheme(
                                            CandleColorScheme::RedUpGreenDown,
                                            cx,
                                        );
                                    }))
                                })
                                .child({
                                    let active =
                                        cur_scheme == CandleColorScheme::GreenUpRedDown;
                                    let btn = Button::new("opt-color-green-up")
                                        .xsmall()
                                        .label("Up: Green");
                                    let btn = if active { btn.primary() } else { btn.outline() };
                                    btn.on_click(cx.listener(|this, _, _, cx| {
                                        this.set_candle_scheme(
                                            CandleColorScheme::GreenUpRedDown,
                                            cx,
                                        );
                                    }))
                                }),
                        )
                        .child(div().h(px(1.0)).w_full().bg(border).my_0p5())
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .px_1()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(fg_muted)
                                .child("Heatmap Intensity")
                                .child(
                                    div()
                                        .font_family(mono_font.clone())
                                        .text_color(primary)
                                        .child(format!("{cur_intensity:.2}")),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_1()
                                .px_1()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(
                                            Button::new("opt-heat-dec")
                                                .xsmall()
                                                .outline()
                                                .label("-0.01")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.set_heatmap_intensity(
                                                        this.heatmap_intensity - 0.01,
                                                        cx,
                                                    );
                                                })),
                                        )
                                        .child(
                                            Button::new("opt-heat-inc")
                                                .xsmall()
                                                .outline()
                                                .label("+0.01")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.set_heatmap_intensity(
                                                        this.heatmap_intensity + 0.01,
                                                        cx,
                                                    );
                                                })),
                                        ),
                                )
                                .child(
                                    Button::new("opt-heat-reset")
                                        .xsmall()
                                        .ghost()
                                        .label("Reset")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.set_heatmap_intensity(
                                                DEFAULT_HEATMAP_INTENSITY,
                                                cx,
                                            );
                                        })),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .children(PRESETS.iter().enumerate().map(|(ix, &(val, label))| {
                                    let is_selected = (cur_intensity - val).abs() < 0.005;
                                    div()
                                        .id(("opt-heat-preset", ix))
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .px_2()
                                        .py_1()
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .text_xs()
                                        .text_color(if is_selected { primary } else { fg })
                                        .hover(move |s| s.bg(list_hover))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.set_heatmap_intensity(val, cx);
                                        }))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap_2()
                                                .child(
                                                    div()
                                                        .flex()
                                                        .w(px(16.0))
                                                        .h(px(12.0))
                                                        .rounded(px(2.5))
                                                        .overflow_hidden()
                                                        .border_1()
                                                        .border_color(border)
                                                        .child(
                                                            div()
                                                                .w(px(8.0))
                                                                .h_full()
                                                                .bg(make_swatch(down_rgb, val * 1.9)),
                                                        )
                                                        .child(
                                                            div()
                                                                .w(px(8.0))
                                                                .h_full()
                                                                .bg(make_swatch(up_rgb, val * 1.9)),
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .font_family(mono_font.clone())
                                                        .child(format!("{val:.2}")),
                                                )
                                                .child(
                                                    div()
                                                        .text_color(if is_selected {
                                                            primary
                                                        } else {
                                                            fg_muted
                                                        })
                                                        .child(label),
                                                ),
                                        )
                                        .child(if is_selected { "✓" } else { "" })
                                })),
                        )
                        .child(div().h(px(1.0)).w_full().bg(border).my_0p5())
                        .child(
                            div()
                                .id("options-file-associations")
                                .flex()
                                .items_center()
                                .justify_between()
                                .px_2()
                                .py_1p5()
                                .rounded(px(4.0))
                                .cursor_pointer()
                                .text_xs()
                                .text_color(fg)
                                .hover(move |s| s.bg(list_hover))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.open_file_associations_modal(cx);
                                }))
                                .child("File Associations...")
                                .child(div().text_color(fg_muted).child("Win HKCU")),
                        ),
                )
                .into_any_element(),
        )
    }

    fn render_help_menu(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if !self.help_menu_open {
            return None;
        }
        let theme = cx.theme();
        let card_bg = theme.background;
        let border = theme.border;
        let fg = theme.foreground;
        let fg_muted = theme.muted_foreground;

        Some(
            div()
                .id("qpeek-help-menu-backdrop")
                .absolute()
                .top_0()
                .left_0()
                .size_full()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _window, cx| {
                        this.help_menu_open = false;
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(34.0))
                        .left(px(340.0))
                        .w(px(210.0))
                        .rounded(px(6.0))
                        .bg(card_bg)
                        .border_1()
                        .border_color(border)
                        .shadow_lg()
                        .p_1()
                        .flex()
                        .flex_col()
                        .gap_0p5()
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .child(
                            div()
                                .id("help-menu-about")
                                .flex()
                                .items_center()
                                .justify_between()
                                .px_2p5()
                                .py_1p5()
                                .rounded(px(4.0))
                                .cursor_pointer()
                                .text_xs()
                                .text_color(fg)
                                .hover(|s| s.bg(theme.list_hover))
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.open_overlay(ActiveOverlay::About, window, cx);
                                }))
                                .child("About qpeek")
                                .child(div().text_color(fg_muted).child("F1")),
                        ),
                )
                .into_any_element(),
        )
    }

    fn render_csv_menu(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if self.csv_menu == ActiveCsvMenu::None {
            return None;
        }
        let panel = self.active_panel()?;
        let p = panel.read(cx);
        if p.address().format != FileFormat::Csv {
            return None;
        }
        let cur_ov = p.csv_override();
        let cur_info = p.csv_info();

        let theme = cx.theme();
        let card_bg = theme.background;
        let border = theme.border;
        let fg = theme.foreground;
        let fg_muted = theme.muted_foreground;
        let primary = theme.primary;
        let list_hover = theme.list_hover;

        let (right_offset, title, items): (f32, &str, Vec<AnyElement>) = match self.csv_menu {
            ActiveCsvMenu::None => return None,
            ActiveCsvMenu::Encoding => {
                let items = CsvEncodingChoice::ALL
                    .iter()
                    .enumerate()
                    .map(|(ix, &choice)| {
                        let is_selected = cur_ov.encoding == choice;
                        let detected_hint = if choice == CsvEncodingChoice::Auto {
                            cur_info.map(|i| format!("({})", i.encoding.short_label()))
                        } else {
                            None
                        };
                        div()
                            .id(("csv-enc-opt", ix))
                            .flex()
                            .items_center()
                            .justify_between()
                            .px_2p5()
                            .py_1()
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .text_xs()
                            .text_color(if is_selected { primary } else { fg })
                            .hover(move |s| s.bg(list_hover))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let mut next = cur_ov;
                                next.encoding = choice;
                                this.apply_active_csv_override(next, cx);
                            }))
                            .child(match detected_hint {
                                Some(h) => format!("{} {h}", choice.label()),
                                None => choice.label().to_string(),
                            })
                            .child(if is_selected { "✓" } else { "" })
                            .into_any_element()
                    })
                    .collect();
                (555.0, "Character Encoding", items)
            }
            ActiveCsvMenu::Delimiter => {
                let items = CsvDelimiterChoice::ALL
                    .iter()
                    .enumerate()
                    .map(|(ix, &choice)| {
                        let is_selected = cur_ov.delimiter == choice;
                        let detected_hint = if choice == CsvDelimiterChoice::Auto {
                            cur_info.map(|i| format!("({})", i.delimiter.short_label()))
                        } else {
                            None
                        };
                        div()
                            .id(("csv-sep-opt", ix))
                            .flex()
                            .items_center()
                            .justify_between()
                            .px_2p5()
                            .py_1()
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .text_xs()
                            .text_color(if is_selected { primary } else { fg })
                            .hover(move |s| s.bg(list_hover))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let mut next = cur_ov;
                                next.delimiter = choice;
                                this.apply_active_csv_override(next, cx);
                            }))
                            .child(match detected_hint {
                                Some(h) => format!("{} {h}", choice.label()),
                                None => choice.label().to_string(),
                            })
                            .child(if is_selected { "✓" } else { "" })
                            .into_any_element()
                    })
                    .collect();
                (480.0, "Field Delimiter", items)
            }
        };

        Some(
            div()
                .id("qpeek-csv-menu-backdrop")
                .absolute()
                .top_0()
                .left_0()
                .size_full()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _window, cx| {
                        this.csv_menu = ActiveCsvMenu::None;
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(34.0))
                        .right(px(right_offset))
                        .w(px(190.0))
                        .rounded(px(6.0))
                        .bg(card_bg)
                        .border_1()
                        .border_color(border)
                        .shadow_lg()
                        .p_1()
                        .flex()
                        .flex_col()
                        .gap_0p5()
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .child(
                            div()
                                .px_2p5()
                                .py_1()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(fg_muted)
                                .child(title),
                        )
                        .children(items),
                )
                .into_any_element(),
        )
    }

    fn render_tabs_menu(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if !self.tabs_menu_open || self.tab_order.is_empty() {
            return None;
        }
        let theme = cx.theme();
        let card_bg = theme.background;
        let border = theme.border;
        let fg = theme.foreground;
        let fg_muted = theme.muted_foreground;
        let primary = theme.primary;
        let list_hover = theme.list_hover;
        let list_active = theme.list_active;
        let mono_font = theme.mono_font_family.clone();

        let tab_count = self.tab_order.len();
        let items: Vec<AnyElement> = self
            .tab_order
            .iter()
            .enumerate()
            .filter_map(|(ix, key)| {
                let panel = self.panels_by_key.get(key)?;
                let p = panel.read(cx);
                let addr = p.address();
                let badge = addr.format_badge();
                let title = addr.display_title();
                let file_hint = addr
                    .file_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .filter(|fname| *fname != title)
                    .map(|s| s.to_string());
                let is_active = self.active_key.as_ref() == Some(key);
                let is_modified = p.is_externally_modified();
                let key_for_close = key.clone();

                Some(
                    div()
                        .id(("open-tabs-menu-row", ix))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .px_2()
                        .py_1p5()
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(if is_active {
                            list_active
                        } else {
                            gpui_kit::transparent_black()
                        })
                        .hover(move |s| s.bg(list_hover))
                        .on_click(cx.listener(move |this, _, _window, cx| {
                            this.select_tab_by_index(ix, cx);
                        }))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1p5()
                                .overflow_hidden()
                                .child(
                                    div()
                                        .w(px(12.0))
                                        .text_xs()
                                        .text_color(primary)
                                        .flex_shrink_0()
                                        .child(if is_active { "✓" } else { "" }),
                                )
                                .child(
                                    div()
                                        .px_1()
                                        .rounded(px(3.0))
                                        .bg(primary.opacity(0.16))
                                        .text_color(primary)
                                        .font_family(mono_font.clone())
                                        .text_xs()
                                        .font_weight(FontWeight::BOLD)
                                        .flex_shrink_0()
                                        .child(badge),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .overflow_hidden()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(if is_active {
                                                    FontWeight::SEMIBOLD
                                                } else {
                                                    FontWeight::NORMAL
                                                })
                                                .text_color(if is_active { primary } else { fg })
                                                .truncate()
                                                .child(title),
                                        )
                                        .when_some(file_hint, |el, hint| {
                                            el.child(
                                                div()
                                                    .text_xs()
                                                    .text_color(fg_muted)
                                                    .truncate()
                                                    .child(hint),
                                            )
                                        }),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .flex_shrink_0()
                                .when(is_modified, |el| {
                                    el.child(
                                        div()
                                            .w(px(6.0))
                                            .h(px(6.0))
                                            .rounded_full()
                                            .bg(rgb(0xf59e0b)),
                                    )
                                })
                                .child(
                                    div()
                                        .id(("open-tabs-menu-close", ix))
                                        .px_1()
                                        .rounded(px(3.0))
                                        .text_xs()
                                        .text_color(fg_muted)
                                        .hover(move |s| s.bg(border).text_color(fg))
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            cx.stop_propagation();
                                            this.close_tab_by_key(&key_for_close, window, cx);
                                        }))
                                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                            cx.stop_propagation();
                                        })
                                        .child("×"),
                                ),
                        )
                        .into_any_element(),
                )
            })
            .collect();

        Some(
            div()
                .id("qpeek-tabs-menu-backdrop")
                .absolute()
                .top_0()
                .left_0()
                .size_full()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _window, cx| {
                        this.tabs_menu_open = false;
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(66.0))
                        .right(px(8.0))
                        .w(px(340.0))
                        .max_h(px(440.0))
                        .rounded(px(6.0))
                        .bg(card_bg)
                        .border_1()
                        .border_color(border)
                        .shadow_lg()
                        .p_1p5()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .px_2()
                                .py_1()
                                .border_b_1()
                                .border_color(border)
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(fg)
                                        .child(format!("Open Tabs ({tab_count})")),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(fg_muted)
                                        .child("Ctrl+Tab · Wheel Scroll"),
                                ),
                        )
                        .child(
                            div()
                                .id("open-tabs-menu-scroll")
                                .max_h(px(330.0))
                                .overflow_y_scroll()
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .children(items),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .pt_1()
                                .px_1()
                                .border_t_1()
                                .border_color(border)
                                .child(
                                    Button::new("tabs-menu-close-others")
                                        .xsmall()
                                        .ghost()
                                        .disabled(tab_count <= 1)
                                        .label("Close Others")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.close_other_tabs(window, cx);
                                        })),
                                )
                                .child(
                                    Button::new("tabs-menu-close-all")
                                        .xsmall()
                                        .ghost()
                                        .label("Close All Tabs")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.close_all_tabs(window, cx);
                                        })),
                                ),
                        ),
                )
                .into_any_element(),
        )
    }

    fn render_status_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let border_color = theme.border;
        let bar_bg = theme.title_bar;
        let fg_muted = theme.muted_foreground;
        let has_updates = !self.modified_files.is_empty();

        let (active_meta_summary, active_engine_badge) = match self.active_panel() {
            Some(p) => {
                let panel = p.read(cx);
                let tab_count = self.tab_order.len();
                let dims = panel
                    .meta()
                    .map(|m| {
                        if tab_count > 1 {
                            format!("{} × {} · {tab_count} tabs", m.row_count, m.col_count)
                        } else {
                            format!("{} × {}", m.row_count, m.col_count)
                        }
                    })
                    .unwrap_or_default();
                let engine_badge = match panel.address().format {
                    FileFormat::Parquet => panel
                        .meta()
                        .and_then(|m| m.storage_summary.clone())
                        .map(|s| format!("Parquet · {s}"))
                        .unwrap_or_else(|| "Parquet".to_string()),
                    FileFormat::Arrow => {
                        let tag = panel.address().format_badge();
                        panel
                            .meta()
                            .and_then(|m| m.storage_summary.clone())
                            .map(|s| format!("{tag} · {s}"))
                            .unwrap_or_else(|| tag.to_string())
                    }
                    FileFormat::Hdf5 => {
                        let ver = self
                            .hdf5_info
                            .as_ref()
                            .map(|info| info.version.as_str())
                            .unwrap_or("static");
                        panel
                            .meta()
                            .and_then(|m| m.storage_summary.clone())
                            .map(|s| format!("HDF5 {ver} · {s}"))
                            .unwrap_or_else(|| format!("HDF5 · libhdf5 {ver}"))
                    }
                    FileFormat::Pickle => panel
                        .meta()
                        .and_then(|m| m.storage_summary.clone())
                        .map(|s| format!("Pickle · {s}"))
                        .unwrap_or_else(|| "Pickle".to_string()),
                    FileFormat::Numpy
                    | FileFormat::Csv
                    | FileFormat::Json
                    | FileFormat::Sqlite
                    | FileFormat::DuckDb => {
                        let tag = panel.address().format_badge();
                        panel
                            .meta()
                            .and_then(|m| m.storage_summary.clone())
                            .map(|s| format!("{tag} · {s}"))
                            .unwrap_or_else(|| tag.to_string())
                    }
                    FileFormat::Dsb => panel
                        .meta()
                        .and_then(|m| m.storage_summary.clone())
                        .map(|s| format!("DSB · {s}"))
                        .unwrap_or_else(|| "DSB".to_string()),
                };
                (dims, engine_badge)
            }
            None => (
                String::new(),
                "CSV / TXT · JSON / JSONL · Parquet · Arrow / Feather · Pickle · NumPy · HDF5 · SQLite · DuckDB · WonderTrader DSB".to_string(),
            ),
        };

        div()
            .flex()
            .items_center()
            .justify_between()
            .h(px(26.0))
            .px_3()
            .bg(bar_bg)
            .border_t_1()
            .border_color(border_color)
            .text_xs()
            .text_color(if has_updates {
                rgb(0xf59e0b).into()
            } else {
                fg_muted
            })
            .child(self.status_message.clone())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .text_color(fg_muted)
                    .when(!active_meta_summary.is_empty(), |el| {
                        el.child(active_meta_summary)
                    })
                    .child("Read-Only · 0 Handles")
                    .child(active_engine_badge)
                    .child(self.format_opts.timezone.label())
                    .child(if self.format_opts.raw_mode {
                        "RAW"
                    } else {
                        "SMART"
                    }),
            )
    }
}

impl Focusable for QpeekWorkspaceView {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for QpeekWorkspaceView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Track window size & activation state for config persistence and 0.0%-CPU background polling
        let vp = window.viewport_size();
        let cur_w = f32::from(vp.width);
        let cur_h = f32::from(vp.height);
        if (cur_w - self.last_viewport_size.0).abs() > 2.0
            || (cur_h - self.last_viewport_size.1).abs() > 2.0
            || self.tab_order.len() != self.last_tab_count
        {
            self.last_viewport_size = (cur_w, cur_h);
            self.last_tab_count = self.tab_order.len();
            let view = cx.entity().downgrade();
            window.on_next_frame(move |_, cx| {
                let _ = view.update(cx, |_, cx| cx.notify());
            });
        }
        let is_active = window.is_window_active();
        if is_active && !self.window_active && !self.tracked_stamps.is_empty() {
            // Window just regained focus -> run an immediate FileStamp check!
            let tracked: Vec<(PathBuf, FileStamp)> = self
                .tracked_stamps
                .iter()
                .map(|(p, s)| (p.clone(), *s))
                .collect();
            let req_id = self.worker.allocate_request_id();
            let _ = self.worker.send(WorkerRequest::CheckFileStamps {
                request_id: req_id,
                tracked,
            });
        }
        self.window_active = is_active;

        let table_nav_active =
            self.active_overlay == ActiveOverlay::None && self.active_tab == WorkspaceViewTab::Table;
        let quick_switcher_active = self.active_overlay == ActiveOverlay::QuickSwitcher;

        let scale_factor = window.scale_factor();
        let theme = cx.theme();
        let bg = theme.background;
        let fg = theme.foreground;

        div()
            .key_context(WORKSPACE_CONTEXT)
            .size_full()
            .child(
                div()
                    .id("qpeek-workspace-root")
                    .when(table_nav_active, |el| el.key_context(TABLE_NAV_CONTEXT))
                    .when(quick_switcher_active, |el| {
                        el.key_context(QUICK_SWITCHER_CONTEXT)
                    })
                    .track_focus(&self.focus_handle)
            .flex()
            .flex_col()
            .relative()
            .size_full()
            .bg(bg)
            .text_color(fg)
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                let list: Vec<PathBuf> = paths.paths().to_vec();
                if !list.is_empty() {
                    this.ingest_paths(list, window, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &OpenFiles, window, cx| {
                this.open_file_dialog(false, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenFolder, window, cx| {
                this.open_file_dialog(true, window, cx);
            }))
            .on_action(cx.listener(|this, _: &CloseActiveTab, window, cx| {
                this.close_active_tab(window, cx);
            }))
            .on_action(cx.listener(|this, _: &NextTab, _window, cx| {
                this.step_active_tab(1, cx);
            }))
            .on_action(cx.listener(|this, _: &PrevTab, _window, cx| {
                this.step_active_tab(-1, cx);
            }))
            .on_action(cx.listener(|this, _: &QuickSwitcher, window, cx| {
                this.open_overlay(ActiveOverlay::QuickSwitcher, window, cx);
            }))
            .on_action(cx.listener(|this, _: &GoToRowOrTime, window, cx| {
                this.open_overlay(ActiveOverlay::GoToRowOrTime, window, cx);
            }))
            .on_action(cx.listener(|this, _: &ShowAbout, window, cx| {
                this.open_overlay(ActiveOverlay::About, window, cx);
            }))
            .on_action(cx.listener(|this, _: &CloseOverlay, window, cx| {
                this.close_overlay(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ReloadHot, _window, cx| {
                this.trigger_hot_reload(cx);
            }))
            .on_action(cx.listener(|this, _: &CopySelection, _window, cx| {
                this.trigger_copy_tsv(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleRaw, _window, cx| {
                this.format_opts.raw_mode = !this.format_opts.raw_mode;
                this.broadcast_format_opts(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleTimezone, _window, cx| {
                this.format_opts.timezone = this.format_opts.timezone.toggle();
                this.broadcast_format_opts(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleTheme, window, cx| {
                this.toggle_theme(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleCandleScheme, _window, cx| {
                this.toggle_candle_scheme(cx);
            }))
            .on_action(cx.listener(|this, _: &SwitchToTable, _window, cx| {
                this.set_active_view_tab(WorkspaceViewTab::Table, cx);
            }))
            .on_action(cx.listener(|this, _: &SwitchToChart, _window, cx| {
                this.set_active_view_tab(WorkspaceViewTab::Chart, cx);
            }))
            .on_action(cx.listener(|this, _: &SwitchToSchema, _window, cx| {
                this.set_active_view_tab(WorkspaceViewTab::SchemaMeta, cx);
            }))
            .on_action(cx.listener(|this, _: &RowDown, _window, cx| {
                if this.active_overlay == ActiveOverlay::QuickSwitcher {
                    let count = this.quick_switcher_matches(cx).len();
                    if count > 0 {
                        this.overlay_selected_idx = (this.overlay_selected_idx + 1).min(count - 1);
                        cx.notify();
                    }
                    return;
                }
                if let Some(panel) = this.active_panel() {
                    panel.update(cx, |p, cx| p.navigate_rows(1, cx));
                }
            }))
            .on_action(cx.listener(|this, _: &RowUp, _window, cx| {
                if this.active_overlay == ActiveOverlay::QuickSwitcher {
                    this.overlay_selected_idx = this.overlay_selected_idx.saturating_sub(1);
                    cx.notify();
                    return;
                }
                if let Some(panel) = this.active_panel() {
                    panel.update(cx, |p, cx| p.navigate_rows(-1, cx));
                }
            }))
            .on_action(cx.listener(|this, _: &PageDown, _window, cx| {
                if let Some(panel) = this.active_panel() {
                    panel.update(cx, |p, cx| p.navigate_rows(30, cx));
                }
            }))
            .on_action(cx.listener(|this, _: &PageUp, _window, cx| {
                if let Some(panel) = this.active_panel() {
                    panel.update(cx, |p, cx| p.navigate_rows(-30, cx));
                }
            }))
            .child(self.render_title_bar(scale_factor, cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .overflow_hidden()
                    .child(self.render_sidebar(cx))
                    .child(self.render_center_workspace(scale_factor, cx)),
            )
            .child(self.render_status_bar(cx))
            .children(self.render_options_menu(cx))
            .children(self.render_help_menu(cx))
            .children(self.render_tabs_menu(cx))
                    .children(self.render_csv_menu(cx))
                    .children(self.render_overlay(scale_factor, cx)),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::select_brand_icon_bucket;

    #[test]
    fn brand_icon_bucket_matches_windows_dpi_1_to_1() {
        // 20px TitleBar icon across 100%, 125%, 150%, 175%, 200% Windows DPI
        assert_eq!(select_brand_icon_bucket(20.0, 1.0), 20);
        assert_eq!(select_brand_icon_bucket(20.0, 1.25), 25);
        assert_eq!(select_brand_icon_bucket(20.0, 1.5), 30);
        assert_eq!(select_brand_icon_bucket(20.0, 1.75), 35);
        assert_eq!(select_brand_icon_bucket(20.0, 2.0), 40);

        // 48px Welcome & 64px About icons across standard Windows DPI scales
        assert_eq!(select_brand_icon_bucket(48.0, 1.0), 48);
        assert_eq!(select_brand_icon_bucket(48.0, 1.25), 60);
        assert_eq!(select_brand_icon_bucket(48.0, 1.5), 72);
        assert_eq!(select_brand_icon_bucket(48.0, 2.0), 96);
        assert_eq!(select_brand_icon_bucket(64.0, 1.0), 64);
        assert_eq!(select_brand_icon_bucket(64.0, 1.25), 80);
        assert_eq!(select_brand_icon_bucket(64.0, 1.5), 96);
        assert_eq!(select_brand_icon_bucket(64.0, 2.0), 128);
    }
}
