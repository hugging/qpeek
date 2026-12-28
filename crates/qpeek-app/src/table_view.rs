use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::rc::Rc;

use gpui_kit::component::table::{Column, TableDelegate, TableSelection, TableState};
use gpui_kit::component::theme::{ActiveTheme as _, ThemeMode};
use gpui_kit::*;
use qpeek_core::{
    format_cell, CandleColorScheme, CellRef, ColumnRole, ColumnSchema, DatasetAddress, DatasetMeta,
    FormatOptions, LogicalType, SliceRequest, TableSlice, ValueBadge,
};

use crate::config::{TableHeatmapMode, DEFAULT_HEATMAP_INTENSITY};

/// Number of rows fetched per background lazy page request.
pub const PAGE_SIZE: usize = 512;
/// Tables wider than 32 columns project only frozen + visible horizontal columns (+ margin) per slice!
pub const WIDE_COL_PROJECTION_THRESHOLD: usize = 32;
const HORIZ_BUCKET_COLS: usize = 16;
const HORIZ_MARGIN_BEFORE: usize = 6;
const HORIZ_MARGIN_AFTER: usize = 12;
/// Minimum and maximum page cache cap per open tab (narrow tables keep up to 32 pages;
/// wide 300+ column tables automatically scale down to 4 pages = 2,048 rows to cut RAM by 75%+).
const MIN_CACHED_PAGES: usize = 4;
const MAX_CACHED_PAGES: usize = 32;
/// Soft per-tab viewport page cache RAM budget (~6 MiB).
const PAGE_CACHE_TARGET_BYTES: usize = 6 * 1024 * 1024;

/// Computes adaptive `PageCache` capacity from table column count (`[4, 32]` pages).
pub fn adaptive_max_cached_pages(col_count: usize) -> usize {
    let cols = col_count.max(1);
    let est_page_bytes = PAGE_SIZE.saturating_mul(cols).saturating_mul(16);
    (PAGE_CACHE_TARGET_BYTES / est_page_bytes.max(1)).clamp(MIN_CACHED_PAGES, MAX_CACHED_PAGES)
}

/// Callback invoked by `QuantTableDelegate` when the virtual viewport scrolls over unloaded pages.
pub type PageRequestCallback = Rc<dyn Fn(SliceRequest)>;
/// Callback notifying the background worker of the active on-screen row range for LIFO queue pruning.
pub type ViewportChangedCallback = Rc<dyn Fn(&DatasetAddress, usize, usize)>;

/// Strategy for `Ctrl+C` / `Copy TSV` (synchronous when 100% cached, background worker when multi-page/uncached).
pub enum TsvExportPlan {
    Immediate {
        tsv: String,
        status: String,
    },
    AsyncWorker {
        address: DatasetAddress,
        row_start: usize,
        row_end: usize,
        col_indices: Vec<usize>,
        schemas: Vec<ColumnSchema>,
        include_headers: bool,
        format_opts: FormatOptions,
        rows: usize,
        cols: usize,
    },
}

/// Display column definition mapping visible column positions (with left-fixed columns first)
/// back to original `DatasetMeta.columns` indices.
#[derive(Debug, Clone)]
pub struct DisplayColumnSpec {
    pub source_col_idx: usize,
    pub schema: ColumnSchema,
    pub is_frozen: bool,
    pub width: Pixels,
    pub align_right: bool,
}

/// Rectangular cell/row selection for `Ctrl+C` TSV export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectionRect {
    pub row_start: usize,
    pub row_end: usize,
    pub col_start: usize,
    pub col_end: usize,
}

impl SelectionRect {
    pub fn normalized(a: (usize, usize), b: (usize, usize)) -> Self {
        Self {
            row_start: a.0.min(b.0),
            row_end: a.0.max(b.0),
            col_start: a.1.min(b.1),
            col_end: a.1.max(b.1),
        }
    }

    pub fn contains(&self, row: usize, col: usize) -> bool {
        row >= self.row_start
            && row <= self.row_end
            && col >= self.col_start
            && col <= self.col_end
    }
}

#[derive(Clone)]
struct CachedCellFmt {
    text: SharedString,
    badge: Option<ValueBadge>,
    is_numeric_or_time: bool,
    finite_val: Option<f64>,
}

struct CachedPage {
    slice: TableSlice,
    fmt_opts: FormatOptions,
    /// Lazily populated per-column (`pos` in `slice.col_indices`) formatted cell strings (`O(1)` `SharedString` reuse at 120FPS).
    formatted_cols: Vec<Option<Vec<CachedCellFmt>>>,
}

impl CachedPage {
    fn new(mut slice: TableSlice, fmt_opts: FormatOptions) -> Self {
        slice.compact_in_place();
        let ncols = slice.columns.len();
        Self {
            slice,
            fmt_opts,
            formatted_cols: vec![None; ncols],
        }
    }

    fn invalidate_formatting(&mut self, next_opts: FormatOptions) {
        if self.fmt_opts != next_opts {
            self.fmt_opts = next_opts;
            for slot in &mut self.formatted_cols {
                *slot = None;
            }
        }
    }

    #[inline]
    fn find_col_pos(&self, source_col_idx: usize) -> Option<usize> {
        if self.slice.col_indices.get(source_col_idx) == Some(&source_col_idx) {
            Some(source_col_idx)
        } else {
            self.slice.col_indices.iter().position(|&c| c == source_col_idx)
        }
    }

    fn merge_columns(&mut self, mut incoming: TableSlice, fmt_opts: FormatOptions) {
        incoming.compact_in_place();
        self.invalidate_formatting(fmt_opts);
        self.slice.total_rows = incoming.total_rows;
        for (src_col, col_data) in incoming.col_indices.into_iter().zip(incoming.columns) {
            if let Some(existing_pos) = self.find_col_pos(src_col) {
                self.slice.columns[existing_pos] = col_data;
                if let Some(slot) = self.formatted_cols.get_mut(existing_pos) {
                    *slot = None;
                }
            } else {
                self.slice.col_indices.push(src_col);
                self.slice.columns.push(col_data);
                self.formatted_cols.push(None);
            }
        }
    }

    fn get_or_format_cell(
        &mut self,
        local_row: usize,
        spec: &DisplayColumnSpec,
        fmt_opts: FormatOptions,
    ) -> Option<&CachedCellFmt> {
        if local_row >= self.slice.row_count {
            return None;
        }
        self.invalidate_formatting(fmt_opts);
        let col_pos = self.find_col_pos(spec.source_col_idx)?;
        if self.formatted_cols.get(col_pos)?.is_none() {
            let col_data = self.slice.columns.get(col_pos)?;
            let limit = self.slice.row_count.min(col_data.len());
            let mut built = Vec::with_capacity(limit);
            for r in 0..limit {
                let cell_ref = col_data.cell_at(r);
                let finite_val = cell_to_finite_f64(cell_ref);
                let fmt = format_cell(cell_ref, &spec.schema, fmt_opts);
                built.push(CachedCellFmt {
                    text: SharedString::from(fmt.text),
                    badge: fmt.badge,
                    is_numeric_or_time: fmt.is_numeric_or_time,
                    finite_val,
                });
            }
            self.formatted_cols[col_pos] = Some(built);
        }
        self.formatted_cols[col_pos].as_ref()?.get(local_row)
    }
}

/// LRU cache of `CachedPage`s keyed by `page_idx = row_offset / PAGE_SIZE`.
struct PageCache {
    pages: HashMap<usize, CachedPage>,
    lru_order: VecDeque<usize>,
    in_flight: HashSet<usize>,
    horiz_in_flight: HashSet<(usize, usize)>,
    max_pages: usize,
}

impl Default for PageCache {
    fn default() -> Self {
        Self {
            pages: HashMap::new(),
            lru_order: VecDeque::new(),
            in_flight: HashSet::new(),
            horiz_in_flight: HashSet::new(),
            max_pages: MAX_CACHED_PAGES,
        }
    }
}

impl PageCache {
    fn clear(&mut self) {
        self.pages.clear();
        self.lru_order.clear();
        self.in_flight.clear();
        self.horiz_in_flight.clear();
    }

    fn invalidate_formatting(&mut self, opts: FormatOptions) {
        for page in self.pages.values_mut() {
            page.invalidate_formatting(opts);
        }
    }

    fn set_max_pages(&mut self, max_pages: usize) {
        self.max_pages = max_pages.clamp(MIN_CACHED_PAGES, MAX_CACHED_PAGES);
        while self.pages.len() > self.max_pages {
            if let Some(evict) = self.lru_order.pop_front() {
                self.pages.remove(&evict);
            } else {
                break;
            }
        }
    }

    fn insert(&mut self, slice: TableSlice, fmt_opts: FormatOptions) {
        let page_idx = slice.row_offset / PAGE_SIZE;
        self.in_flight.remove(&page_idx);
        self.horiz_in_flight.retain(|&(p, _)| p != page_idx);

        if let Some(existing) = self.pages.get_mut(&page_idx) {
            self.lru_order.retain(|&p| p != page_idx);
            self.lru_order.push_back(page_idx);
            if existing.slice.row_offset == slice.row_offset
                && existing.slice.row_count == slice.row_count
                && existing.slice.file_stamp == slice.file_stamp
            {
                existing.merge_columns(slice, fmt_opts);
                return;
            }
        }

        if !self.pages.contains_key(&page_idx) {
            while self.pages.len() >= self.max_pages {
                if let Some(evict) = self.lru_order.pop_front() {
                    self.pages.remove(&evict);
                } else {
                    break;
                }
            }
        } else {
            self.lru_order.retain(|&p| p != page_idx);
        }
        self.lru_order.push_back(page_idx);
        self.pages.insert(page_idx, CachedPage::new(slice, fmt_opts));
    }

    fn get_cell(&self, row_ix: usize, source_col_idx: usize) -> Option<CellRef<'_>> {
        let page_idx = row_ix / PAGE_SIZE;
        let page = self.pages.get(&page_idx)?;
        let local_row = row_ix.checked_sub(page.slice.row_offset)?;
        if local_row >= page.slice.row_count {
            return None;
        }
        let col_pos = page.find_col_pos(source_col_idx)?;
        Some(page.slice.columns.get(col_pos)?.cell_at(local_row))
    }

    fn has_page_loaded(&self, page_idx: usize) -> bool {
        self.pages.contains_key(&page_idx)
    }

    fn has_col_in_page(&self, page_idx: usize, source_col_idx: usize) -> bool {
        self.pages
            .get(&page_idx)
            .and_then(|p| p.find_col_pos(source_col_idx))
            .is_some()
    }

    fn needs_page(&self, page_idx: usize) -> bool {
        !self.pages.contains_key(&page_idx) && !self.in_flight.contains(&page_idx)
    }

    fn mark_in_flight(&mut self, page_idx: usize) {
        self.in_flight.insert(page_idx);
    }
}

/// Configuration controlling subtle Pandas-style value coloring in `QuantTableDelegate`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TableHeatmapConfig {
    pub mode: TableHeatmapMode,
    pub intensity: f32,
    pub candle_scheme: CandleColorScheme,
}

impl Default for TableHeatmapConfig {
    fn default() -> Self {
        Self {
            mode: TableHeatmapMode::Off,
            intensity: DEFAULT_HEATMAP_INTENSITY,
            candle_scheme: CandleColorScheme::RedUpGreenDown,
        }
    }
}

/// Robust per-column normalization bounds computed over cached viewport pages (`[P2, P50, P98]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColumnHeatScale {
    Disabled,
    Sequential { lo: f64, mid: f64, hi: f64 },
    Diverging { max_abs: f64 },
}

fn is_heatmap_eligible_column(schema: &ColumnSchema) -> bool {
    if !schema.logical_type.is_numeric() {
        return false;
    }
    if matches!(schema.role, ColumnRole::Index { .. }) {
        return false;
    }
    if schema.inferred_timestamp.is_some()
        || matches!(
            schema.logical_type,
            LogicalType::TimestampNs { .. } | LogicalType::Date32
        )
    {
        return false;
    }
    let lower = schema.name.trim().to_ascii_lowercase();
    let norm = lower.replace([' ', '-'], "_");
    !matches!(
        norm.as_str(),
        "id" | "row_id"
            | "rowid"
            | "index"
            | "idx"
            | "seq"
            | "seq_no"
            | "order_id"
            | "trade_id"
            | "ask_order"
            | "bid_order"
            | "level_0"
            | "unnamed:_0"
    )
}

fn cell_to_finite_f64(cell: CellRef<'_>) -> Option<f64> {
    let v = match cell {
        CellRef::Float64(v) => v,
        CellRef::Float32(v) => f64::from(v),
        CellRef::Int64(v) => v as f64,
        CellRef::UInt64(v) => v as f64,
        _ => return None,
    };
    v.is_finite().then_some(v)
}

pub fn compute_column_heat_scale(values: &[f64]) -> ColumnHeatScale {
    let mut finite: Vec<f64> = Vec::with_capacity(values.len());
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            finite.push(v);
        }
    }
    let n = finite.len();
    if n < 2 || (max_v - min_v).abs() <= f64::EPSILON {
        return ColumnHeatScale::Disabled;
    }

    // Linear O(N) quickselect (`select_nth_unstable_by`) instead of O(N log N) full sorts!
    if min_v < 0.0 && max_v > 0.0 {
        for v in &mut finite {
            *v = v.abs();
        }
        let max_abs_all = min_v.abs().max(max_v.abs());
        let second_max_abs = if n >= 4 {
            let (_, &mut v, _) = finite.select_nth_unstable_by(n - 2, |a, b| a.total_cmp(b));
            v
        } else {
            0.0
        };
        let idx_hi = ((n * 98) / 100).min(n - 1);
        let hi_bound = if n >= 4 && idx_hi < n - 2 {
            let (_, &mut v, _) =
                finite[..n - 2].select_nth_unstable_by(idx_hi, |a, b| a.total_cmp(b));
            v
        } else if n >= 4 && idx_hi == n - 2 {
            second_max_abs
        } else {
            let (_, &mut v, _) = finite.select_nth_unstable_by(idx_hi, |a, b| a.total_cmp(b));
            v
        };
        let mut max_abs = hi_bound;
        if n >= 4 && second_max_abs > 0.0 && max_abs > second_max_abs * 3.0 {
            max_abs = second_max_abs;
        }
        if max_abs <= f64::EPSILON {
            max_abs = max_abs_all;
        }
        return ColumnHeatScale::Diverging {
            max_abs: max_abs.max(1e-12),
        };
    }

    let (mut lo, p50, mut hi, second_max) = if n <= 4 {
        finite.sort_unstable_by(|a, b| a.total_cmp(b));
        let lo = finite[0];
        let p50 = finite[n / 2];
        let hi = finite[n - 1];
        let second_max = if n >= 2 { finite[n - 2] } else { hi };
        (lo, p50, hi, second_max)
    } else {
        let (_, &mut second_max, _) =
            finite.select_nth_unstable_by(n - 2, |a, b| a.total_cmp(b));
        let idx_hi = ((n * 98) / 100).min(n - 1);
        let hi = if idx_hi < n - 2 {
            let (_, &mut v, _) =
                finite[..n - 2].select_nth_unstable_by(idx_hi, |a, b| a.total_cmp(b));
            v
        } else if idx_hi == n - 2 {
            second_max
        } else {
            max_v
        };

        let mid_idx = n / 2;
        let p50 = if mid_idx < idx_hi {
            let (_, &mut v, _) =
                finite[..idx_hi].select_nth_unstable_by(mid_idx, |a, b| a.total_cmp(b));
            v
        } else {
            hi
        };

        let idx_lo = (n * 2) / 100;
        let lo = if idx_lo == 0 {
            min_v
        } else if idx_lo < mid_idx {
            let (_, &mut v, _) =
                finite[..mid_idx].select_nth_unstable_by(idx_lo, |a, b| a.total_cmp(b));
            v
        } else {
            p50
        };
        (lo, p50, hi, second_max)
    };

    if n >= 4 && second_max > lo && second_max > 0.0 && hi > second_max * 3.0 {
        hi = second_max;
    }
    if (hi - lo).abs() <= f64::EPSILON {
        lo = min_v;
        hi = max_v;
    }
    if (hi - lo).abs() <= f64::EPSILON {
        ColumnHeatScale::Disabled
    } else {
        let mid = if p50 > lo && p50 < hi {
            p50
        } else {
            (lo + hi) * 0.5
        };
        ColumnHeatScale::Sequential { lo, mid, hi }
    }
}

#[inline]
fn rgba_u8(r: u8, g: u8, b: u8, alpha: f32) -> Hsla {
    let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u32;
    let hex = (u32::from(r) << 24) | (u32::from(g) << 16) | (u32::from(b) << 8) | a;
    gpui_kit::rgba(hex).into()
}

/// Low-saturation Morandi Up/Down palette driven by `CandleColorScheme`:
/// - `is_high_or_pos = true`: Up color (Dusty Coral in `RedUpGreenDown`, Sage Green in `GreenUpRedDown`)
/// - `is_high_or_pos = false`: Down color (Sage Green in `RedUpGreenDown`, Dusty Coral in `GreenUpRedDown`)
#[inline]
fn heat_palette_rgb(
    is_dark: bool,
    candle_scheme: CandleColorScheme,
    is_high_or_pos: bool,
) -> (u8, u8, u8) {
    let coral = if is_dark {
        (220, 106, 114)
    } else {
        (206, 82, 92)
    };
    let sage = if is_dark {
        (102, 182, 142)
    } else {
        (58, 152, 110)
    };
    match (candle_scheme, is_high_or_pos) {
        (CandleColorScheme::RedUpGreenDown, true) | (CandleColorScheme::GreenUpRedDown, false) => {
            coral
        }
        (CandleColorScheme::RedUpGreenDown, false) | (CandleColorScheme::GreenUpRedDown, true) => {
            sage
        }
    }
}

pub struct QuantTableDelegate {
    address: DatasetAddress,
    total_rows: usize,
    columns: Vec<DisplayColumnSpec>,
    heat_scales: Vec<ColumnHeatScale>,
    heat_scales_ingested_since_update: usize,
    cache: PageCache,
    format_opts: FormatOptions,
    heatmap: TableHeatmapConfig,
    on_request_page: PageRequestCallback,
    on_viewport_changed: Option<ViewportChangedCallback>,
    auto_sized_from_content: bool,
    preserving_reload: bool,
    scrolling_up: bool,
    /// Horizontal visible display column window `[start..end]` for wide-table (`> 32` cols) column projection.
    active_horiz_cols: Range<usize>,
    pub last_visible_rows: Range<usize>,
    /// Multi-cell rectangular range anchor/selection (Shift+Click)
    pub range_anchor: Option<(usize, usize)>,
    pub range_rect: Option<SelectionRect>,
}

impl QuantTableDelegate {
    pub fn new(
        address: DatasetAddress,
        format_opts: FormatOptions,
        heatmap: TableHeatmapConfig,
        on_request_page: PageRequestCallback,
    ) -> Self {
        Self {
            address,
            total_rows: 0,
            columns: Vec::new(),
            heat_scales: Vec::new(),
            heat_scales_ingested_since_update: 0,
            cache: PageCache::default(),
            format_opts,
            heatmap,
            on_request_page,
            on_viewport_changed: None,
            auto_sized_from_content: false,
            preserving_reload: false,
            scrolling_up: false,
            active_horiz_cols: 0..24,
            last_visible_rows: 0..0,
            range_anchor: None,
            range_rect: None,
        }
    }

    pub fn with_viewport_callback(mut self, cb: ViewportChangedCallback) -> Self {
        self.on_viewport_changed = Some(cb);
        self
    }

    pub fn mark_page_in_flight(&mut self, page_idx: usize) {
        self.cache.mark_in_flight(page_idx);
    }

    pub fn clear_in_flight(&mut self, row_offset: usize) {
        let page_idx = row_offset / PAGE_SIZE;
        self.cache.in_flight.remove(&page_idx);
        self.cache.horiz_in_flight.retain(|&(p, _)| p != page_idx);
    }

    pub fn update_total_rows(&mut self, total_rows: usize) {
        if total_rows > self.total_rows && self.total_rows > 0 {
            // Evict any previously-partial tail page so scrolling past the old estimate fetches all 512 rows.
            let old_tail_page = (self.total_rows - 1) / PAGE_SIZE;
            self.cache.pages.remove(&old_tail_page);
            self.cache.in_flight.remove(&old_tail_page);
        }
        self.total_rows = total_rows;
    }

    pub fn set_address(&mut self, address: DatasetAddress) {
        self.address = address;
        self.total_rows = 0;
        self.columns.clear();
        self.heat_scales.clear();
        self.heat_scales_ingested_since_update = 0;
        self.cache.clear();
        self.auto_sized_from_content = false;
        self.preserving_reload = false;
        self.scrolling_up = false;
        self.active_horiz_cols = 0..24;
        self.range_anchor = None;
        self.range_rect = None;
    }

    /// Computes projected `source_col_idx` list for wide tables (`> 32` cols), or `None` for narrow tables.
    pub fn projected_source_cols(&self) -> Option<Vec<usize>> {
        if self.columns.len() <= WIDE_COL_PROJECTION_THRESHOLD {
            return None;
        }
        let start = self.active_horiz_cols.start.saturating_sub(HORIZ_MARGIN_BEFORE);
        let end = (self.active_horiz_cols.end + HORIZ_MARGIN_AFTER).min(self.columns.len());
        let mut out = Vec::with_capacity((end.saturating_sub(start)) + 6);
        for (disp_ix, spec) in self.columns.iter().enumerate() {
            if spec.is_frozen || (disp_ix >= start && disp_ix < end) {
                out.push(spec.source_col_idx);
            }
        }
        out.sort_unstable();
        out.dedup();
        if out.len() >= self.columns.len() {
            None
        } else {
            Some(out)
        }
    }

    pub fn apply_meta(&mut self, meta: &DatasetMeta) {
        let is_hot_reload = self.preserving_reload;
        self.preserving_reload = false;
        let saved_vis = self.last_visible_rows.clone();
        let saved_horiz = self.active_horiz_cols.clone();
        let saved_anchor = self.range_anchor;
        let saved_rect = self.range_rect;

        self.address = meta.address.clone();
        self.total_rows = meta.row_count;
        // Note: preserve `in_flight` on cold `OpenDatasetFast` where page 0 was pre-marked in-flight!
        let keep_page0_inflight = !is_hot_reload && self.cache.in_flight.contains(&0);
        self.cache.clear();
        if keep_page0_inflight {
            self.cache.mark_in_flight(0);
        }
        self.heat_scales.clear();
        self.heat_scales_ingested_since_update = 0;
        self.cache
            .set_max_pages(adaptive_max_cached_pages(meta.columns.len()));
        self.auto_sized_from_content = false;

        if !is_hot_reload {
            self.active_horiz_cols = 0..24.min(meta.columns.len().max(1));
            self.last_visible_rows = 0..0;
            self.range_anchor = None;
            self.range_rect = None;
        }

        // `gpui-component` Table requires left-fixed columns to appear first.
        // Order: Pandas Index/MultiIndex (by level) -> other frozen columns -> regular columns.
        let mut frozen_index: Vec<&ColumnSchema> = Vec::new();
        let mut frozen_other: Vec<&ColumnSchema> = Vec::new();
        let mut regular: Vec<&ColumnSchema> = Vec::new();

        for col in &meta.columns {
            match col.role {
                ColumnRole::Index { .. } => frozen_index.push(col),
                ColumnRole::Regular if col.frozen_by_default => frozen_other.push(col),
                ColumnRole::Regular => regular.push(col),
            }
        }
        frozen_index.sort_by_key(|c| match c.role {
            ColumnRole::Index { level } => level,
            ColumnRole::Regular => usize::MAX,
        });

        // Cap default frozen columns: up to 4 Pandas Index levels, and at most 2 regular symbol/time hints
        // so wide tables (e.g. 25+ columns) always preserve generous horizontal scroll viewport.
        let mut ordered = Vec::with_capacity(meta.columns.len());
        let mut frozen_count = 0usize;
        for col in frozen_index {
            let is_frozen = frozen_count < 4;
            if is_frozen {
                frozen_count += 1;
            }
            ordered.push(Self::build_col_spec(col, is_frozen));
        }
        let mut regular_frozen = 0usize;
        for col in frozen_other {
            let is_frozen = frozen_count < 4 && regular_frozen < 2;
            if is_frozen {
                frozen_count += 1;
                regular_frozen += 1;
            }
            ordered.push(Self::build_col_spec(col, is_frozen));
        }
        for col in regular {
            ordered.push(Self::build_col_spec(col, false));
        }

        self.columns = ordered;
        self.heat_scales = vec![ColumnHeatScale::Disabled; self.columns.len()];

        if is_hot_reload && self.total_rows > 0 && !self.columns.is_empty() {
            let max_r = self.total_rows - 1;
            let max_c = self.columns.len() - 1;
            self.active_horiz_cols =
                saved_horiz.start.min(max_c)..saved_horiz.end.min(self.columns.len()).max(1);
            self.range_anchor = saved_anchor.map(|(r, c)| (r.min(max_r), c.min(max_c)));
            self.range_rect = saved_rect.map(|rect| SelectionRect {
                row_start: rect.row_start.min(max_r),
                row_end: rect.row_end.min(max_r),
                col_start: rect.col_start.min(max_c),
                col_end: rect.col_end.min(max_c),
            });
            let reload_range = if !saved_vis.is_empty() && saved_vis.start < self.total_rows {
                saved_vis.start..saved_vis.end.min(self.total_rows)
            } else {
                0..PAGE_SIZE.min(self.total_rows)
            };
            self.last_visible_rows = reload_range.clone();
            self.ensure_pages_for_range_inner(reload_range, true);
        } else if self.total_rows > 0 {
            // Cold open: fetch initial page 0 only (if not already dispatched by `OpenDatasetFast`)
            self.ensure_pages_for_range_inner(0..PAGE_SIZE.min(self.total_rows), false);
        }
    }

    fn mono_units(text: &str) -> f32 {
        text.chars()
            .map(|c| if c.is_ascii() { 1.0_f32 } else { 1.82_f32 })
            .sum()
    }

    fn header_units(text: &str) -> f32 {
        text.chars()
            .map(|c| {
                if !c.is_ascii() {
                    1.82_f32
                } else if matches!(c, 'i' | 'l' | 'j' | 't' | 'f' | 'I' | '1' | '.' | ':' | '-' | ' ') {
                    0.56_f32
                } else if c.is_ascii_uppercase() || matches!(c, 'm' | 'w' | 'M' | 'W' | '_') {
                    1.12_f32
                } else {
                    0.92_f32
                }
            })
            .sum()
    }

    fn header_width_px(schema: &ColumnSchema, is_frozen: bool) -> f32 {
        let badge_extra = if matches!(schema.role, ColumnRole::Index { .. }) || is_frozen {
            30.0
        } else {
            0.0
        };
        Self::header_units(&schema.name) * 7.2 + 22.0 + badge_extra
    }

    fn build_col_spec(schema: &ColumnSchema, is_frozen: bool) -> DisplayColumnSpec {
        let is_time = schema.effective_timestamp_encoding().is_some();
        let align_right = schema.logical_type.is_numeric() && !is_time;

        let type_hint_width: f32 = if is_time {
            92.0
        } else if matches!(schema.logical_type, LogicalType::Boolean) {
            42.0
        } else if matches!(
            schema.logical_type,
            LogicalType::Int64 | LogicalType::UInt64 | LogicalType::Float64 | LogicalType::Float32
        ) {
            58.0
        } else {
            68.0
        };
        let header_w = Self::header_width_px(schema, is_frozen);
        let width = px(header_w.max(type_hint_width).clamp(38.0, 220.0));

        DisplayColumnSpec {
            source_col_idx: schema.index,
            schema: schema.clone(),
            is_frozen,
            width,
            align_right,
        }
    }

    pub fn set_format_opts(&mut self, opts: FormatOptions) {
        if self.format_opts != opts {
            self.format_opts = opts;
            self.cache.invalidate_formatting(opts);
        }
    }

    pub fn set_heatmap_config(&mut self, heatmap: TableHeatmapConfig) {
        let was_off = self.heatmap.mode == TableHeatmapMode::Off;
        self.heatmap = heatmap;
        self.heat_scales_ingested_since_update = 0;
        if heatmap.mode == TableHeatmapMode::Off {
            self.heat_scales.fill(ColumnHeatScale::Disabled);
        } else if was_off {
            self.recompute_heat_scales();
        }
    }

    pub fn clear_cache_for_reload(&mut self) {
        self.preserving_reload = true;
        self.cache.clear();
        self.heat_scales.fill(ColumnHeatScale::Disabled);
        self.heat_scales_ingested_since_update = 0;
        self.auto_sized_from_content = false;
    }

    /// Ingests a background data page; returns `true` if column widths were auto-fitted from content
    /// on the first loaded page so the caller should call `table.refresh(cx)`.
    pub fn ingest_slice(&mut self, slice: TableSlice) -> bool {
        if slice.address != self.address {
            return false;
        }
        self.total_rows = slice.total_rows;
        let sample_rows = slice.row_count.min(64);
        let should_fit = !self.auto_sized_from_content && sample_rows > 0;

        if should_fit {
            for spec in &mut self.columns {
                let col_pos = if slice.col_indices.get(spec.source_col_idx)
                    == Some(&spec.source_col_idx)
                {
                    Some(spec.source_col_idx)
                } else {
                    slice
                        .col_indices
                        .iter()
                        .position(|&c| c == spec.source_col_idx)
                };
                let Some(col_data) = col_pos.and_then(|p| slice.columns.get(p)) else {
                    continue;
                };

                let mut max_units = 0.0_f32;
                for r in 0..sample_rows.min(col_data.len()) {
                    let cell = col_data.cell_at(r);
                    let formatted = format_cell(cell, &spec.schema, self.format_opts);
                    max_units = max_units.max(Self::mono_units(&formatted.text));
                }

                let header_w = Self::header_width_px(&spec.schema, spec.is_frozen);
                let content_w = max_units * 7.0 + 18.0;
                spec.width = px(header_w.max(content_w).clamp(40.0, 260.0));
            }
            self.auto_sized_from_content = true;
        }

        self.cache.insert(slice, self.format_opts);
        if self.heatmap.mode != TableHeatmapMode::Off {
            self.heat_scales_ingested_since_update += 1;
            if self.cache.pages.len() <= 2 || self.heat_scales_ingested_since_update >= 4 {
                self.heat_scales_ingested_since_update = 0;
                self.recompute_heat_scales();
            }
        }
        should_fit
    }

    /// Recomputes per-column robust `[P2, P98]` heatmap scales over currently cached `PageCache` pages
    /// with bounded sampling (`<= 2,048` samples/col) and O(N) quickselect. Short-circuits in O(1) when `Off`!
    fn recompute_heat_scales(&mut self) {
        const MAX_SAMPLES_PER_COL: usize = 2048;

        if self.heat_scales.len() != self.columns.len() {
            self.heat_scales = vec![ColumnHeatScale::Disabled; self.columns.len()];
        }
        if self.heatmap.mode == TableHeatmapMode::Off
            || self.cache.pages.is_empty()
            || self.columns.is_empty()
        {
            self.heat_scales.fill(ColumnHeatScale::Disabled);
            return;
        }

        let total_cached_rows: usize = self.cache.pages.values().map(|p| p.slice.row_count).sum();
        if total_cached_rows < 2 {
            self.heat_scales.fill(ColumnHeatScale::Disabled);
            return;
        }
        let step = (total_cached_rows / MAX_SAMPLES_PER_COL).max(1);
        let mut buf: Vec<f64> = Vec::with_capacity(total_cached_rows.min(MAX_SAMPLES_PER_COL) + 16);

        for (disp_ix, spec) in self.columns.iter().enumerate() {
            if !is_heatmap_eligible_column(&spec.schema) {
                self.heat_scales[disp_ix] = ColumnHeatScale::Disabled;
                continue;
            }
            buf.clear();
            for page in self.cache.pages.values() {
                let Some(col_pos) = page.find_col_pos(spec.source_col_idx) else {
                    continue;
                };
                let Some(col_data) = page.slice.columns.get(col_pos) else {
                    continue;
                };
                let limit = page.slice.row_count.min(col_data.len());
                let mut r = 0usize;
                while r < limit {
                    if let Some(v) = cell_to_finite_f64(col_data.cell_at(r)) {
                        buf.push(v);
                    }
                    r += step;
                }
            }
            self.heat_scales[disp_ix] = compute_column_heat_scale(&buf);
        }
    }

    pub fn ensure_pages_for_range(&mut self, rows: Range<usize>) {
        self.ensure_pages_for_range_inner(rows, true);
    }

    fn ensure_pages_for_range_inner(&mut self, rows: Range<usize>, with_prefetch: bool) {
        if self.total_rows == 0 || rows.start >= self.total_rows {
            return;
        }
        let clamped_end = rows.end.min(self.total_rows);
        if rows.start >= clamped_end {
            return;
        }

        if let Some(cb) = &self.on_viewport_changed {
            cb(&self.address, rows.start, clamped_end);
        }

        let vis_start_page = rows.start / PAGE_SIZE;
        let vis_end_page = (clamped_end - 1) / PAGE_SIZE;
        let max_page = (self.total_rows - 1) / PAGE_SIZE;

        // Direction-aware bidirectional prefetch (2 pages in scroll direction + 1 page behind),
        // pushing prefetch pages FIRST and visible pages LAST so the worker LIFO stack pops visible pages FIRST!
        let (start_page, end_page) = if !with_prefetch {
            (vis_start_page, vis_end_page)
        } else if self.scrolling_up {
            (
                vis_start_page.saturating_sub(2),
                (vis_end_page + 1).min(max_page),
            )
        } else {
            (
                vis_start_page.saturating_sub(1),
                (vis_end_page + 2).min(max_page),
            )
        };

        let col_indices = self.projected_source_cols();

        // 1. Enqueue prefetch pages first (sit deeper in worker LIFO stack)
        for page_idx in start_page..=end_page {
            if page_idx >= vis_start_page && page_idx <= vis_end_page {
                continue;
            }
            if self.cache.needs_page(page_idx) {
                self.cache.mark_in_flight(page_idx);
                let row_offset = page_idx * PAGE_SIZE;
                let row_limit = PAGE_SIZE.min(self.total_rows.saturating_sub(row_offset));
                (self.on_request_page)(SliceRequest {
                    address: self.address.clone(),
                    row_offset,
                    row_limit,
                    col_indices: col_indices.clone(),
                });
            }
        }
        // 2. Enqueue on-screen visible pages last (popped FIRST by worker LIFO stack!)
        for page_idx in (vis_start_page..=vis_end_page).rev() {
            if self.cache.needs_page(page_idx) {
                self.cache.mark_in_flight(page_idx);
                let row_offset = page_idx * PAGE_SIZE;
                let row_limit = PAGE_SIZE.min(self.total_rows.saturating_sub(row_offset));
                (self.on_request_page)(SliceRequest {
                    address: self.address.clone(),
                    row_offset,
                    row_limit,
                    col_indices: col_indices.clone(),
                });
            }
        }
    }

    fn request_horizontal_expansion(&mut self, page_idx: usize, display_col_ix: usize) {
        let bucket = display_col_ix / HORIZ_BUCKET_COLS;
        if !self.cache.horiz_in_flight.insert((page_idx, bucket)) {
            return;
        }
        let start_disp = (bucket * HORIZ_BUCKET_COLS).saturating_sub(4);
        let end_disp = ((bucket + 1) * HORIZ_BUCKET_COLS + 8).min(self.columns.len());
        let mut missing_src = Vec::new();
        for disp_ix in start_disp..end_disp {
            let src = self.columns[disp_ix].source_col_idx;
            if !self.cache.has_col_in_page(page_idx, src) {
                missing_src.push(src);
            }
        }
        missing_src.sort_unstable();
        missing_src.dedup();
        if missing_src.is_empty() {
            self.cache.horiz_in_flight.remove(&(page_idx, bucket));
            return;
        }
        let row_offset = page_idx * PAGE_SIZE;
        let row_limit = PAGE_SIZE.min(self.total_rows.saturating_sub(row_offset));
        (self.on_request_page)(SliceRequest {
            address: self.address.clone(),
            row_offset,
            row_limit,
            col_indices: Some(missing_src),
        });
    }

    /// Formats a single cell at `(row_ix, display_col_ix)` as plain text for TSV/a11y.
    pub fn formatted_text_at(&self, row_ix: usize, display_col_ix: usize) -> Option<String> {
        let col = self.columns.get(display_col_ix)?;
        let cell = self.cache.get_cell(row_ix, col.source_col_idx)?;
        if matches!(cell, CellRef::Null) {
            return Some(String::new());
        }
        let formatted = format_cell(cell, &col.schema, self.format_opts);
        Some(formatted.text)
    }

    fn is_rect_fully_cached(&self, rect: SelectionRect) -> bool {
        if self.columns.is_empty() || self.total_rows == 0 {
            return false;
        }
        let max_col = self.columns.len() - 1;
        let c0 = rect.col_start.min(max_col);
        let c1 = rect.col_end.min(max_col);
        let r1 = rect.row_end.min(self.total_rows - 1);
        if rect.row_start > r1 {
            return false;
        }
        let p0 = rect.row_start / PAGE_SIZE;
        let p1 = r1 / PAGE_SIZE;
        for p in p0..=p1 {
            if !self.cache.has_page_loaded(p) {
                return false;
            }
            for c in c0..=c1 {
                if !self.cache.has_col_in_page(p, self.columns[c].source_col_idx) {
                    return false;
                }
            }
        }
        true
    }

    fn make_async_plan(&self, rect: SelectionRect, include_headers: bool) -> TsvExportPlan {
        let max_col = self.columns.len() - 1;
        let c0 = rect.col_start.min(max_col);
        let c1 = rect.col_end.min(max_col);
        let r1 = rect.row_end.min(self.total_rows - 1);
        let row_start = rect.row_start.min(r1);
        let row_end = r1 + 1;
        let col_indices: Vec<usize> = (c0..=c1)
            .map(|c| self.columns[c].source_col_idx)
            .collect();
        let schemas: Vec<ColumnSchema> = (c0..=c1)
            .map(|c| self.columns[c].schema.clone())
            .collect();
        TsvExportPlan::AsyncWorker {
            address: self.address.clone(),
            row_start,
            row_end,
            col_indices,
            schemas,
            include_headers,
            format_opts: self.format_opts,
            rows: row_end - row_start,
            cols: c1 - c0 + 1,
        }
    }

    /// Plans a lossless TSV export: executes synchronously when all cells are in `PageCache`,
    /// or dispatches `CopyTableRangeTsv` to the worker when the selection spans uncached pages/columns (Bug 6).
    pub fn plan_selection_tsv(&self, table_selection: TableSelection) -> Option<TsvExportPlan> {
        if self.columns.is_empty() || self.total_rows == 0 {
            return None;
        }

        if let Some(rect) = self.range_rect {
            let include_headers = rect.row_end > rect.row_start || rect.col_end > rect.col_start;
            if self.is_rect_fully_cached(rect) {
                let tsv = self.build_tsv_rect(rect, include_headers);
                let rows = rect.row_end.min(self.total_rows - 1) - rect.row_start + 1;
                let cols = rect.col_end.min(self.columns.len() - 1) - rect.col_start + 1;
                return Some(TsvExportPlan::Immediate {
                    tsv,
                    status: format!("Copied {rows} × {cols} cells as TSV"),
                });
            }
            return Some(self.make_async_plan(rect, include_headers));
        }

        match table_selection {
            TableSelection::Cell(r, c) => {
                let rect = SelectionRect {
                    row_start: r,
                    row_end: r,
                    col_start: c,
                    col_end: c,
                };
                if self.is_rect_fully_cached(rect) {
                    let text = self.formatted_text_at(r, c).unwrap_or_default();
                    Some(TsvExportPlan::Immediate {
                        tsv: text,
                        status: format!("Copied cell ({r}, {c})"),
                    })
                } else {
                    Some(self.make_async_plan(rect, false))
                }
            }
            TableSelection::Row(r) => {
                let rect = SelectionRect {
                    row_start: r,
                    row_end: r,
                    col_start: 0,
                    col_end: self.columns.len() - 1,
                };
                if self.is_rect_fully_cached(rect) {
                    let tsv = self.build_tsv_rect(rect, true);
                    Some(TsvExportPlan::Immediate {
                        tsv,
                        status: format!("Copied row {r} ({} cols) as TSV", self.columns.len()),
                    })
                } else {
                    Some(self.make_async_plan(rect, true))
                }
            }
            TableSelection::Column(c) => {
                let Some(col_spec) = self.columns.get(c) else {
                    return None;
                };
                let start = self.last_visible_rows.start;
                let end = self
                    .last_visible_rows
                    .end
                    .min(self.total_rows)
                    .saturating_sub(1);
                if end < start {
                    return None;
                }
                let rect = SelectionRect {
                    row_start: start,
                    row_end: end,
                    col_start: c,
                    col_end: c,
                };
                if self.is_rect_fully_cached(rect) {
                    let tsv = self.build_tsv_rect(rect, true);
                    let count = end - start + 1;
                    Some(TsvExportPlan::Immediate {
                        tsv,
                        status: format!(
                            "Copied {count} visible rows of col '{name}' as TSV",
                            name = col_spec.schema.name
                        ),
                    })
                } else {
                    Some(self.make_async_plan(rect, true))
                }
            }
            TableSelection::None => None,
        }
    }

    /// Exports current selection from cached pages (used by unit tests).
    #[cfg(test)]
    pub fn export_selection_tsv(&self, table_selection: TableSelection) -> Option<(String, String)> {
        if self.columns.is_empty() || self.total_rows == 0 {
            return None;
        }

        if let Some(rect) = self.range_rect {
            let include_headers = rect.row_end > rect.row_start || rect.col_end > rect.col_start;
            let tsv = self.build_tsv_rect(rect, include_headers);
            let rows = rect.row_end - rect.row_start + 1;
            let cols = rect.col_end - rect.col_start + 1;
            return Some((tsv, format!("Copied {rows} × {cols} cells as TSV")));
        }

        match table_selection {
            TableSelection::Cell(r, c) => {
                let text = self.formatted_text_at(r, c).unwrap_or_default();
                Some((text, format!("Copied cell ({r}, {c})")))
            }
            TableSelection::Row(r) => {
                let rect = SelectionRect {
                    row_start: r,
                    row_end: r,
                    col_start: 0,
                    col_end: self.columns.len() - 1,
                };
                let tsv = self.build_tsv_rect(rect, true);
                Some((tsv, format!("Copied row {r} ({} cols) as TSV", self.columns.len())))
            }
            TableSelection::Column(c) => {
                let Some(col_spec) = self.columns.get(c) else {
                    return None;
                };
                let start = self.last_visible_rows.start;
                let end = self
                    .last_visible_rows
                    .end
                    .min(self.total_rows)
                    .saturating_sub(1);
                if end < start {
                    return None;
                }
                let rect = SelectionRect {
                    row_start: start,
                    row_end: end,
                    col_start: c,
                    col_end: c,
                };
                let tsv = self.build_tsv_rect(rect, true);
                let count = end - start + 1;
                Some((
                    tsv,
                    format!(
                        "Copied {count} visible rows of col '{name}' as TSV",
                        name = col_spec.schema.name
                    ),
                ))
            }
            TableSelection::None => None,
        }
    }

    fn build_tsv_rect(&self, rect: SelectionRect, include_headers: bool) -> String {
        let mut out = String::new();
        let max_col = self.columns.len().saturating_sub(1);
        let c0 = rect.col_start.min(max_col);
        let c1 = rect.col_end.min(max_col);

        if include_headers {
            for c in c0..=c1 {
                if c > c0 {
                    out.push('\t');
                }
                out.push_str(&self.columns[c].schema.name);
            }
            out.push_str("\r\n");
        }

        let r1 = rect.row_end.min(self.total_rows.saturating_sub(1));
        for r in rect.row_start..=r1 {
            for c in c0..=c1 {
                if c > c0 {
                    out.push('\t');
                }
                if let Some(txt) = self.formatted_text_at(r, c) {
                    out.push_str(&txt.replace(['\t', '\r', '\n'], " "));
                }
            }
            out.push_str("\r\n");
        }
        out
    }
}

impl TableDelegate for QuantTableDelegate {
    fn columns_count(&self, _cx: &App) -> usize {
        self.columns.len()
    }

    fn rows_count(&self, _cx: &App) -> usize {
        self.total_rows
    }

    fn column(&self, col_ix: usize, _cx: &App) -> Column {
        let Some(spec) = self.columns.get(col_ix) else {
            return Column::default();
        };

        let mut col = Column::new(spec.schema.name.clone(), spec.schema.name.clone())
            .width(spec.width)
            .paddings(Edges {
                top: px(0.0),
                bottom: px(0.0),
                left: px(6.0),
                right: px(6.0),
            })
            .resizable(true)
            .movable(false)
            .selectable(true);

        if spec.is_frozen {
            col = col.fixed_left();
        }
        if spec.align_right {
            col = col.text_right();
        }
        col
    }

    fn render_th(
        &mut self,
        col_ix: usize,
        _window: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        let Some(spec) = self.columns.get(col_ix) else {
            return div().into_any_element();
        };
        let theme = cx.theme();
        let badge = match spec.schema.role {
            ColumnRole::Index { level } => Some(format!("IDX{level}")),
            ColumnRole::Regular if spec.is_frozen => Some("PIN".to_string()),
            _ => None,
        };

        let mut row = div()
            .flex()
            .items_center()
            .gap_1()
            .w_full()
            .overflow_hidden();

        if spec.align_right {
            row = row.justify_end();
        }

        if let Some(tag) = badge {
            row = row.child(
                div()
                    .px_1()
                    .rounded(px(3.0))
                    .bg(theme.primary.opacity(0.18))
                    .text_color(theme.primary)
                    .text_size(px(9.5))
                    .font_weight(FontWeight::BOLD)
                    .flex_shrink_0()
                    .child(tag),
            );
        }

        row.child(
            div()
                .truncate()
                .text_size(px(11.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.foreground)
                .child(spec.schema.name.clone()),
        )
        .into_any_element()
    }

    fn render_td(
        &mut self,
        row_ix: usize,
        col_ix: usize,
        _window: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        if col_ix >= self.columns.len() {
            return div().into_any_element();
        }
        let (source_col_idx, is_frozen, align_right) = {
            let s = &self.columns[col_ix];
            (s.source_col_idx, s.is_frozen, s.align_right)
        };

        // Track active horizontal scroll window on wide tables (> 32 cols) without thrashing
        // on ultrawide monitors displaying > 24 columns simultaneously.
        if !is_frozen && self.columns.len() > WIDE_COL_PROJECTION_THRESHOLD {
            const MAX_HORIZ_WINDOW: usize = 64;
            let len = self.columns.len();
            if col_ix < self.active_horiz_cols.start {
                let new_start = col_ix.saturating_sub(8);
                let new_end = self
                    .active_horiz_cols
                    .end
                    .min(new_start + MAX_HORIZ_WINDOW)
                    .max((col_ix + 16).min(len));
                self.active_horiz_cols = new_start..new_end;
            } else if col_ix >= self.active_horiz_cols.end {
                let new_end = (col_ix + 16).min(len);
                let new_start = self
                    .active_horiz_cols
                    .start
                    .max(new_end.saturating_sub(MAX_HORIZ_WINDOW))
                    .min(col_ix.saturating_sub(8));
                self.active_horiz_cols = new_start..new_end;
            }
        }

        let theme = cx.theme();
        let mono_font = theme.mono_font_family.clone();
        let in_range = self
            .range_rect
            .is_some_and(|rect| rect.contains(row_ix, col_ix));

        let mut cell_box = div()
            .w_full()
            .h_full()
            .flex()
            .items_center()
            .overflow_hidden();

        if align_right {
            cell_box = cell_box.justify_end();
        }
        if in_range {
            cell_box = cell_box.bg(theme.primary.opacity(0.18));
        }

        cell_box = cell_box.on_mouse_down(
            MouseButton::Left,
            cx.listener(move |table, event: &MouseDownEvent, _window, cx| {
                let delegate = table.delegate_mut();
                if event.modifiers.shift {
                    let anchor = delegate.range_anchor.unwrap_or((row_ix, col_ix));
                    delegate.range_anchor = Some(anchor);
                    delegate.range_rect =
                        Some(SelectionRect::normalized(anchor, (row_ix, col_ix)));
                    cx.notify();
                } else {
                    delegate.range_anchor = Some((row_ix, col_ix));
                    delegate.range_rect = None;
                }
            }),
        );

        let page_idx = row_ix / PAGE_SIZE;
        let fmt_opts = self.format_opts;
        let mut need_horiz_expand = false;
        let cached_fmt = {
            let spec_ref = &self.columns[col_ix];
            if let Some(page) = self.cache.pages.get_mut(&page_idx) {
                let local_row = row_ix.saturating_sub(page.slice.row_offset);
                if local_row < page.slice.row_count && page.find_col_pos(source_col_idx).is_none() {
                    // Vertical page is already cached, but horizontal scroll uncovered an unprojected column!
                    need_horiz_expand = true;
                    None
                } else {
                    page.get_or_format_cell(local_row, spec_ref, fmt_opts).cloned()
                }
            } else {
                None
            }
        };
        if need_horiz_expand {
            self.request_horizontal_expansion(page_idx, col_ix);
        }

        let Some(formatted) = cached_fmt else {
            return cell_box
                .text_color(theme.muted_foreground.opacity(0.5))
                .font_family(mono_font)
                .child("···")
                .into_any_element();
        };

        if let Some(badge) = formatted.badge {
            return cell_box
                .child(
                    div()
                        .px_1p5()
                        .py_0p5()
                        .rounded(px(3.0))
                        .bg(theme.muted)
                        .text_color(theme.muted_foreground)
                        .font_family(mono_font)
                        .text_xs()
                        .child(badge.label()),
                )
                .into_any_element();
        }

        // Subtle Pandas-style value coloring (`Tint` or `Bar`), skipped when cell is inside selection rect
        let mut micro_bar: Option<AnyElement> = None;
        if !in_range && self.heatmap.mode != TableHeatmapMode::Off {
            if let Some(val) = formatted.finite_val {
                let scale = self
                    .heat_scales
                    .get(col_ix)
                    .copied()
                    .unwrap_or(ColumnHeatScale::Disabled);
                let is_dark = theme.mode == ThemeMode::Dark;
                let max_alpha = self.heatmap.intensity;
                let bar_alpha = (max_alpha * 3.1).min(0.65);

                match scale {
                    ColumnHeatScale::Disabled => {}
                    ColumnHeatScale::Sequential { lo, mid, hi } => {
                        let is_high = val >= mid;
                        let mag = if is_high {
                            ((val - mid) / (hi - mid).max(1e-12)).clamp(0.0, 1.0) as f32
                        } else {
                            ((mid - val) / (mid - lo).max(1e-12)).clamp(0.0, 1.0) as f32
                        };
                        let t = ((val - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) as f32;
                        let (r, g, b) =
                            heat_palette_rgb(is_dark, self.heatmap.candle_scheme, is_high);
                        match self.heatmap.mode {
                            TableHeatmapMode::Off => {}
                            TableHeatmapMode::Tint => {
                                if mag > 0.03 {
                                    cell_box = cell_box.bg(rgba_u8(r, g, b, mag * max_alpha));
                                }
                            }
                            TableHeatmapMode::Bar => {
                                cell_box = cell_box.relative();
                                if mag > 0.03 {
                                    cell_box =
                                        cell_box.bg(rgba_u8(r, g, b, mag * max_alpha * 0.24));
                                }
                                if t > 0.02 {
                                    micro_bar = Some(
                                        div()
                                            .absolute()
                                            .left(px(3.0))
                                            .right(px(3.0))
                                            .bottom(px(1.0))
                                            .h(px(2.5))
                                            .flex()
                                            .items_center()
                                            .child(
                                                div()
                                                    .h_full()
                                                    .w(relative(t))
                                                    .rounded(px(1.5))
                                                    .bg(rgba_u8(r, g, b, bar_alpha)),
                                            )
                                            .into_any_element(),
                                    );
                                }
                            }
                        }
                    }
                    ColumnHeatScale::Diverging { max_abs } => {
                        let mag = (val.abs() / max_abs).clamp(0.0, 1.0) as f32;
                        let is_pos = val >= 0.0;
                        let (r, g, b) =
                            heat_palette_rgb(is_dark, self.heatmap.candle_scheme, is_pos);
                        match self.heatmap.mode {
                            TableHeatmapMode::Off => {}
                            TableHeatmapMode::Tint => {
                                if mag > 0.01 {
                                    cell_box = cell_box.bg(rgba_u8(r, g, b, mag * max_alpha));
                                }
                            }
                            TableHeatmapMode::Bar => {
                                cell_box = cell_box.relative();
                                if mag > 0.01 {
                                    cell_box =
                                        cell_box.bg(rgba_u8(r, g, b, mag * max_alpha * 0.22));
                                }
                                let zero_tick_color = if is_dark {
                                    rgba_u8(255, 255, 255, 0.16)
                                } else {
                                    rgba_u8(0, 0, 0, 0.14)
                                };
                                let neg_frac = if !is_pos && mag > 0.01 { mag } else { 0.0 };
                                let pos_frac = if is_pos && mag > 0.01 { mag } else { 0.0 };
                                let bar_col = rgba_u8(r, g, b, bar_alpha);

                                let mut left_half =
                                    div().w(relative(0.5)).h_full().flex().justify_end();
                                if neg_frac > 0.0 {
                                    left_half = left_half.child(
                                        div()
                                            .h_full()
                                            .w(relative(neg_frac))
                                            .rounded(px(1.5))
                                            .bg(bar_col),
                                    );
                                }
                                let mut right_half =
                                    div().w(relative(0.5)).h_full().flex().justify_start();
                                if pos_frac > 0.0 {
                                    right_half = right_half.child(
                                        div()
                                            .h_full()
                                            .w(relative(pos_frac))
                                            .rounded(px(1.5))
                                            .bg(bar_col),
                                    );
                                }
                                micro_bar = Some(
                                    div()
                                        .absolute()
                                        .left(px(3.0))
                                        .right(px(3.0))
                                        .bottom(px(1.0))
                                        .h(px(2.5))
                                        .flex()
                                        .items_center()
                                        .child(left_half)
                                        .child(
                                            div()
                                                .w(px(1.0))
                                                .h(px(4.0))
                                                .bg(zero_tick_color)
                                                .flex_shrink_0(),
                                        )
                                        .child(right_half)
                                        .into_any_element(),
                                );
                            }
                        }
                    }
                }
            }
        }

        let mut text_el = div()
            .truncate()
            .text_xs()
            .text_color(theme.foreground);

        if formatted.is_numeric_or_time {
            text_el = text_el.font_family(mono_font);
        }

        if let Some(bar_el) = micro_bar {
            cell_box = cell_box.child(bar_el);
        }

        cell_box.child(text_el.child(formatted.text)).into_any_element()
    }

    fn cell_label(&self, row_ix: usize, col_ix: usize, _cx: &App) -> Option<SharedString> {
        self.formatted_text_at(row_ix, col_ix).map(Into::into)
    }

    fn visible_rows_changed(
        &mut self,
        visible_range: Range<usize>,
        _window: &mut Window,
        _cx: &mut Context<TableState<Self>>,
    ) {
        if !self.last_visible_rows.is_empty() && visible_range.start != self.last_visible_rows.start
        {
            self.scrolling_up = visible_range.start < self.last_visible_rows.start;
        }
        self.last_visible_rows = visible_range.clone();
        self.ensure_pages_for_range_inner(visible_range, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    use qpeek_core::{ColumnData, DisplayTimezone, FileFormat, FileStamp, TimestampEncoding};

    fn make_meta(addr: &DatasetAddress) -> DatasetMeta {
        DatasetMeta {
            address: addr.clone(),
            file_stamp: FileStamp::default(),
            row_count: 3,
            col_count: 3,
            raw_shape: vec![3, 3],
            columns: vec![
                ColumnSchema {
                    index: 0,
                    name: "close".to_string(),
                    raw_type: "Float64".to_string(),
                    logical_type: LogicalType::Float64,
                    role: ColumnRole::Regular,
                    nullable: true,
                    frozen_by_default: false,
                    inferred_timestamp: None,
                    stats: None,
                },
                ColumnSchema {
                    index: 1,
                    name: "trade_date".to_string(),
                    raw_type: "Int64".to_string(),
                    logical_type: LogicalType::Int64,
                    role: ColumnRole::Index { level: 0 },
                    nullable: false,
                    frozen_by_default: true,
                    inferred_timestamp: Some(TimestampEncoding::CalendarDate8),
                    stats: None,
                },
                ColumnSchema {
                    index: 2,
                    name: "symbol".to_string(),
                    raw_type: "Utf8".to_string(),
                    logical_type: LogicalType::Utf8,
                    role: ColumnRole::Index { level: 1 },
                    nullable: false,
                    frozen_by_default: true,
                    inferred_timestamp: None,
                    stats: None,
                },
            ],
            attributes: Vec::new(),
            storage_summary: None,
            csv_info: None,
        }
    }

    #[core::prelude::v1::test]
    fn reorders_frozen_index_columns_first_and_exports_raw_or_formatted_tsv() {
        let addr = DatasetAddress::new("ticks.parquet", FileFormat::Parquet, "/");
        let requested_pages = Rc::new(RefCell::new(Vec::new()));
        let req_clone = requested_pages.clone();

        let mut delegate = QuantTableDelegate::new(
            addr.clone(),
            FormatOptions {
                raw_mode: false,
                timezone: DisplayTimezone::UtcPlus8,
            },
            TableHeatmapConfig::default(),
            Rc::new(move |req| req_clone.borrow_mut().push(req)),
        );

        let meta = make_meta(&addr);
        delegate.apply_meta(&meta);
        assert_eq!(requested_pages.borrow().len(), 1);
        assert_eq!(delegate.columns[0].schema.name, "trade_date");
        assert!(delegate.columns[0].is_frozen);
        assert_eq!(delegate.columns[1].schema.name, "symbol");
        assert!(delegate.columns[1].is_frozen);
        assert_eq!(delegate.columns[2].schema.name, "close");
        assert!(!delegate.columns[2].is_frozen);

        let fitted = delegate.ingest_slice(TableSlice {
            address: addr,
            file_stamp: FileStamp::default(),
            row_offset: 0,
            row_count: 3,
            total_rows: 3,
            col_indices: vec![0, 1, 2],
            columns: vec![
                ColumnData::Float64 {
                    values: vec![0.1 + 0.2, 3521.2000000000003, f64::NAN],
                    validity: None,
                },
                ColumnData::Int64 {
                    values: vec![20261204, 20261205, 20261206],
                    validity: None,
                },
                ColumnData::Strings {
                    values: vec![
                        "rb2505".to_string(),
                        "IF2506".to_string(),
                        "IC2506".to_string(),
                    ],
                    validity: None,
                },
            ],
        });
        assert!(fitted);
        // Short column `close` ("3521.2") auto-sizes compactly instead of staying overly wide
        assert!(f32::from(delegate.columns[2].width) < 90.0);

        // Smart formatted TSV for row 0..=1 across display cols 0..=2
        delegate.range_rect = Some(SelectionRect::normalized((0, 0), (1, 2)));
        let (tsv_smart, _) = delegate
            .export_selection_tsv(TableSelection::None)
            .expect("tsv smart");
        assert_eq!(
            tsv_smart,
            "trade_date\tsymbol\tclose\r\n2026-12-04\trb2505\t0.3\r\n2026-12-05\tIF2506\t3521.2\r\n"
        );

        // Toggle Raw mode -> instant raw integer + raw IEEE-754 float in TSV!
        delegate.set_format_opts(FormatOptions {
            raw_mode: true,
            timezone: DisplayTimezone::UtcPlus8,
        });
        let (tsv_raw, _) = delegate
            .export_selection_tsv(TableSelection::None)
            .expect("tsv raw");
        assert!(tsv_raw.contains("20261204\trb2505\t0.30000000000000004"));
    }

    #[core::prelude::v1::test]
    fn adaptive_page_cache_scales_down_for_wide_tables() {
        assert_eq!(adaptive_max_cached_pages(8), 32);
        assert!(adaptive_max_cached_pages(100) <= 10);
        assert_eq!(adaptive_max_cached_pages(340), 4);
    }

    #[core::prelude::v1::test]
    fn heatmap_scale_clamps_outliers_detects_diverging_and_skips_time_or_id_columns() {
        // Sequential column with a single extreme outlier (1850) -> clamped to second highest (120), centered at P50
        let seq = compute_column_heat_scale(&[14.0, 26.0, 42.0, 63.0, 88.0, 105.0, 120.0, 1850.0]);
        assert_eq!(
            seq,
            ColumnHeatScale::Sequential {
                lo: 14.0,
                mid: 88.0,
                hi: 120.0
            }
        );

        // Verify Up: Red vs Up: Green flips high/low colors cleanly for both dark and light themes
        let up_red_high = heat_palette_rgb(true, CandleColorScheme::RedUpGreenDown, true);
        let up_red_low = heat_palette_rgb(true, CandleColorScheme::RedUpGreenDown, false);
        let up_green_high = heat_palette_rgb(true, CandleColorScheme::GreenUpRedDown, true);
        let up_green_low = heat_palette_rgb(true, CandleColorScheme::GreenUpRedDown, false);
        assert_eq!(up_red_high, up_green_low);
        assert_eq!(up_red_low, up_green_high);
        assert_ne!(up_red_high, up_red_low);

        // Diverging zero-crossing column
        let div = compute_column_heat_scale(&[-14.1, -7.8, 0.0, 5.2, 12.4]);
        assert_eq!(div, ColumnHeatScale::Diverging { max_abs: 14.1 });

        // Constant column -> Disabled
        assert_eq!(
            compute_column_heat_scale(&[42.0, 42.0, 42.0]),
            ColumnHeatScale::Disabled
        );

        // 3-element unsorted column -> true median (2.0), never corrupted by unpartitioned max (190.0)
        assert_eq!(
            compute_column_heat_scale(&[1.0, 190.0, 2.0]),
            ColumnHeatScale::Sequential {
                lo: 1.0,
                mid: 2.0,
                hi: 190.0
            }
        );

        // Eligibility checks
        let price_col = ColumnSchema {
            index: 0,
            name: "price".to_string(),
            raw_type: "f64".to_string(),
            logical_type: LogicalType::Float64,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        };
        assert!(is_heatmap_eligible_column(&price_col));

        let mut date_col = price_col.clone();
        date_col.name = "trading_date".to_string();
        date_col.inferred_timestamp = Some(TimestampEncoding::CalendarDate8);
        assert!(!is_heatmap_eligible_column(&date_col));

        let mut id_col = price_col.clone();
        id_col.name = "order_id".to_string();
        assert!(!is_heatmap_eligible_column(&id_col));

        let mut idx_col = price_col;
        idx_col.role = ColumnRole::Index { level: 0 };
        assert!(!is_heatmap_eligible_column(&idx_col));
    }
}
