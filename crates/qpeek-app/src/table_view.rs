use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::rc::Rc;

use gpui_kit::component::table::{Column, TableDelegate, TableSelection, TableState};
use gpui_kit::component::theme::{ActiveTheme as _, ThemeMode};
use gpui_kit::*;
use qpeek_core::{
    format_cell, CandleColorScheme, CellRef, ColumnRole, ColumnSchema, DatasetAddress, DatasetMeta,
    FormatOptions, LogicalType, SliceRequest, TableSlice,
};

use crate::config::{TableHeatmapMode, DEFAULT_HEATMAP_INTENSITY};

/// Number of rows fetched per background lazy page request.
pub const PAGE_SIZE: usize = 512;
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

/// LRU cache of `TableSlice` pages keyed by `page_idx = row_offset / PAGE_SIZE`.
struct PageCache {
    pages: HashMap<usize, TableSlice>,
    lru_order: VecDeque<usize>,
    in_flight: HashSet<usize>,
    max_pages: usize,
}

impl Default for PageCache {
    fn default() -> Self {
        Self {
            pages: HashMap::new(),
            lru_order: VecDeque::new(),
            in_flight: HashSet::new(),
            max_pages: MAX_CACHED_PAGES,
        }
    }
}

impl PageCache {
    fn clear(&mut self) {
        self.pages.clear();
        self.lru_order.clear();
        self.in_flight.clear();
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

    fn insert(&mut self, slice: TableSlice) {
        let page_idx = slice.row_offset / PAGE_SIZE;
        self.in_flight.remove(&page_idx);
        if self.pages.contains_key(&page_idx) {
            self.lru_order.retain(|&p| p != page_idx);
        } else {
            while self.pages.len() >= self.max_pages {
                if let Some(evict) = self.lru_order.pop_front() {
                    self.pages.remove(&evict);
                } else {
                    break;
                }
            }
        }
        self.lru_order.push_back(page_idx);
        self.pages.insert(page_idx, slice);
    }

    fn get_cell(&self, row_ix: usize, source_col_idx: usize) -> Option<CellRef<'_>> {
        let page_idx = row_ix / PAGE_SIZE;
        let page = self.pages.get(&page_idx)?;
        let local_row = row_ix.checked_sub(page.row_offset)?;
        if local_row >= page.row_count {
            return None;
        }
        // Fast path: full-column page where col_indices == 0..n
        let col_pos = if page.col_indices.get(source_col_idx) == Some(&source_col_idx) {
            source_col_idx
        } else {
            page.col_indices.iter().position(|&c| c == source_col_idx)?
        };
        Some(page.columns.get(col_pos)?.cell_at(local_row))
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
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 2 {
        return ColumnHeatScale::Disabled;
    }
    finite.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = finite.len();
    let min_v = finite[0];
    let max_v = finite[n - 1];
    if (max_v - min_v).abs() <= f64::EPSILON {
        return ColumnHeatScale::Disabled;
    }

    if min_v < 0.0 && max_v > 0.0 {
        let mut abs_vals: Vec<f64> = finite.iter().map(|v| v.abs()).collect();
        abs_vals.sort_unstable_by(|a, b| a.total_cmp(b));
        let idx_hi = ((n * 98) / 100).min(n - 1);
        let mut max_abs = abs_vals[idx_hi];
        if n >= 4 && abs_vals[n - 2] > 0.0 && max_abs > abs_vals[n - 2] * 3.0 {
            max_abs = abs_vals[n - 2];
        }
        if max_abs <= f64::EPSILON {
            max_abs = abs_vals[n - 1];
        }
        return ColumnHeatScale::Diverging {
            max_abs: max_abs.max(1e-12),
        };
    }

    let idx_lo = (n * 2) / 100;
    let idx_hi = ((n * 98) / 100).min(n - 1);
    let mut lo = finite[idx_lo];
    let mut hi = finite[idx_hi];
    if n >= 4 && finite[n - 2] > lo && finite[n - 2] > 0.0 && hi > finite[n - 2] * 3.0 {
        hi = finite[n - 2];
    }
    if (hi - lo).abs() <= f64::EPSILON {
        lo = min_v;
        hi = max_v;
    }
    if (hi - lo).abs() <= f64::EPSILON {
        ColumnHeatScale::Disabled
    } else {
        let p50 = finite[n / 2];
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
    cache: PageCache,
    format_opts: FormatOptions,
    heatmap: TableHeatmapConfig,
    on_request_page: PageRequestCallback,
    auto_sized_from_content: bool,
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
            cache: PageCache::default(),
            format_opts,
            heatmap,
            on_request_page,
            auto_sized_from_content: false,
            last_visible_rows: 0..0,
            range_anchor: None,
            range_rect: None,
        }
    }

    pub fn set_address(&mut self, address: DatasetAddress) {
        self.address = address;
        self.total_rows = 0;
        self.columns.clear();
        self.heat_scales.clear();
        self.cache.clear();
        self.auto_sized_from_content = false;
        self.range_anchor = None;
        self.range_rect = None;
    }

    pub fn apply_meta(&mut self, meta: &DatasetMeta) {
        self.address = meta.address.clone();
        self.total_rows = meta.row_count;
        self.cache.clear();
        self.heat_scales.clear();
        self.cache
            .set_max_pages(adaptive_max_cached_pages(meta.columns.len()));
        self.auto_sized_from_content = false;
        self.range_anchor = None;
        self.range_rect = None;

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

        // Prefetch page 0 immediately
        if self.total_rows > 0 {
            self.ensure_pages_for_range(0..PAGE_SIZE.min(self.total_rows));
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
        let is_time = schema.inferred_timestamp.is_some()
            || matches!(
                schema.logical_type,
                LogicalType::TimestampNs { .. } | LogicalType::Date32
            );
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
        self.format_opts = opts;
    }

    pub fn set_heatmap_config(&mut self, heatmap: TableHeatmapConfig) {
        self.heatmap = heatmap;
    }

    pub fn clear_cache_for_reload(&mut self) {
        self.cache.clear();
        self.heat_scales.fill(ColumnHeatScale::Disabled);
        self.auto_sized_from_content = false;
        if self.total_rows > 0 {
            let range = if self.last_visible_rows.is_empty() {
                0..PAGE_SIZE.min(self.total_rows)
            } else {
                self.last_visible_rows.clone()
            };
            self.ensure_pages_for_range(range);
        }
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

        self.cache.insert(slice);
        self.recompute_heat_scales();
        should_fit
    }

    /// Recomputes per-column robust `[P2, P98]` heatmap scales over currently cached `PageCache` pages
    /// with bounded sampling (`<= 2,048` samples/col) so even 300-column wide tables stay sub-millisecond.
    fn recompute_heat_scales(&mut self) {
        const MAX_SAMPLES_PER_COL: usize = 2048;

        if self.heat_scales.len() != self.columns.len() {
            self.heat_scales = vec![ColumnHeatScale::Disabled; self.columns.len()];
        }
        if self.cache.pages.is_empty() || self.columns.is_empty() {
            self.heat_scales.fill(ColumnHeatScale::Disabled);
            return;
        }

        let total_cached_rows: usize = self.cache.pages.values().map(|p| p.row_count).sum();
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
                let col_pos = if page.col_indices.get(spec.source_col_idx)
                    == Some(&spec.source_col_idx)
                {
                    Some(spec.source_col_idx)
                } else {
                    page.col_indices.iter().position(|&c| c == spec.source_col_idx)
                };
                let Some(col_data) = col_pos.and_then(|p| page.columns.get(p)) else {
                    continue;
                };
                let limit = page.row_count.min(col_data.len());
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
        if self.total_rows == 0 || rows.start >= self.total_rows {
            return;
        }
        let clamped_end = rows.end.min(self.total_rows);
        if rows.start >= clamped_end {
            return;
        }

        let start_page = rows.start / PAGE_SIZE;
        let max_page = (self.total_rows - 1) / PAGE_SIZE;
        // Prefetch 1 extra page ahead for silky 120FPS scrolling
        let end_page = ((clamped_end - 1) / PAGE_SIZE + 1).min(max_page);

        for page_idx in start_page..=end_page {
            if self.cache.needs_page(page_idx) {
                self.cache.mark_in_flight(page_idx);
                let row_offset = page_idx * PAGE_SIZE;
                let row_limit = PAGE_SIZE.min(self.total_rows.saturating_sub(row_offset));
                (self.on_request_page)(SliceRequest {
                    address: self.address.clone(),
                    row_offset,
                    row_limit,
                    col_indices: None,
                });
            }
        }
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

    /// Exports current selection (rectangular Shift-range, single row, single column, or single cell)
    /// into Excel-compatible TSV (`\t` + `\r\n`).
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
                Some((tsv, format!("Copied {count} visible rows of col '{name}' as TSV", name = self.columns[c].schema.name)))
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
        let Some(spec) = self.columns.get(col_ix) else {
            return div().into_any_element();
        };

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

        if spec.align_right {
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

        let Some(cell_ref) = self.cache.get_cell(row_ix, spec.source_col_idx) else {
            return cell_box
                .text_color(theme.muted_foreground.opacity(0.5))
                .font_family(mono_font)
                .child("···")
                .into_any_element();
        };

        let formatted = format_cell(cell_ref, &spec.schema, self.format_opts);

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
            if let Some(val) = cell_to_finite_f64(cell_ref) {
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
        self.last_visible_rows = visible_range.clone();
        self.ensure_pages_for_range(visible_range);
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
