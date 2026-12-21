use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::scroll::{Scrollbar, ScrollbarMode};
use gpui_kit::component::theme::ActiveTheme as _;
use gpui_kit::component::Sizable as _;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use qpeek_core::{
    format_cell, CandleColorScheme, CellRef, ChartDataResult, ChartPoint, ChartSeriesKind,
    ChartSeriesRequest, ColumnSchema, DatasetAddress, DatasetMeta, FormatOptions, LogicalType,
    OhlcvBar, CHART_DOWNSAMPLE_THRESHOLD, DEFAULT_TARGET_BUCKETS,
};

/// Callback dispatching a background chart series load (with MinMax downsampling > 5,000 rows).
pub type ChartRequestCallback = Rc<dyn Fn(ChartSeriesRequest)>;

/// High-contrast 8-color palette for multi-series line overlays.
const SERIES_PALETTE: [u32; 8] = [
    0x3b82f6, // Blue
    0xf59e0b, // Amber
    0x10b981, // Emerald
    0xa855f7, // Purple
    0xec4899, // Pink
    0x06b6d4, // Cyan
    0xf97316, // Orange
    0x84cc16, // Lime
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartMode {
    Line,
    Candlestick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickerSlot {
    XAxis,
    YSeries,
    Open,
    High,
    Low,
    Close,
    Volume,
}

impl PickerSlot {
    fn label(self) -> &'static str {
        match self {
            Self::XAxis => "X / Time",
            Self::YSeries => "Y Series",
            Self::Open => "Open",
            Self::High => "High",
            Self::Low => "Low",
            Self::Close => "Close",
            Self::Volume => "Volume",
        }
    }
}

/// Auto-detected or manually mapped OHLCV column indices.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OhlcvMapping {
    pub time_col: Option<usize>,
    pub open_col: Option<usize>,
    pub high_col: Option<usize>,
    pub low_col: Option<usize>,
    pub close_col: Option<usize>,
    pub volume_col: Option<usize>,
    pub auto_matched: bool,
}

impl OhlcvMapping {
    pub fn is_complete(&self) -> bool {
        self.open_col.is_some()
            && self.high_col.is_some()
            && self.low_col.is_some()
            && self.close_col.is_some()
    }
}

fn is_time_like_column(col: &ColumnSchema) -> bool {
    if col.inferred_timestamp.is_some()
        || matches!(col.logical_type, LogicalType::TimestampNs { .. } | LogicalType::Date32)
    {
        return true;
    }
    let lower = col.name.to_ascii_lowercase();
    lower.contains("time") || lower.contains("date") || lower == "ts" || lower.ends_with("_ts")
}

/// Automatically detects `open / high / low / close (/ volume)` and `time` columns from schema names.
pub fn auto_detect_ohlcv(columns: &[ColumnSchema]) -> OhlcvMapping {
    let mut mapping = OhlcvMapping::default();

    for col in columns {
        if mapping.time_col.is_none() && is_time_like_column(col) {
            mapping.time_col = Some(col.index);
        }
        if !col.logical_type.is_numeric() {
            continue;
        }
        let lower = col.name.trim().to_ascii_lowercase();
        let norm = lower.replace([' ', '-'], "_");

        if mapping.open_col.is_none()
            && matches!(norm.as_str(), "open" | "o" | "open_price" | "openpx" | "open_px")
        {
            mapping.open_col = Some(col.index);
        } else if mapping.high_col.is_none()
            && matches!(norm.as_str(), "high" | "h" | "high_price" | "highpx" | "high_px")
        {
            mapping.high_col = Some(col.index);
        } else if mapping.low_col.is_none()
            && matches!(norm.as_str(), "low" | "l" | "low_price" | "lowpx" | "low_px")
        {
            mapping.low_col = Some(col.index);
        } else if mapping.close_col.is_none()
            && matches!(
                norm.as_str(),
                "close" | "c" | "close_price" | "closepx" | "close_px" | "last" | "settle"
            )
        {
            mapping.close_col = Some(col.index);
        } else if mapping.volume_col.is_none()
            && matches!(
                norm.as_str(),
                "volume" | "vol" | "v" | "qty" | "quantity" | "turnover" | "amount"
            )
        {
            mapping.volume_col = Some(col.index);
        }
    }

    mapping.auto_matched = mapping.is_complete();
    mapping
}

/// Picks default `(x_col, y_cols)` for Line mode: full timestamp column as X, or sub-second
/// intraday time column (e.g. `HH:MM:SS:mmm:uuu` in single-day L2 `.log`) when no separate date
/// column exists, or Row Index when date and intraday tick time are split across separate columns.
pub fn default_line_selection(columns: &[ColumnSchema]) -> (Option<usize>, Vec<usize>) {
    let has_split_tick_time = columns.iter().any(|c| {
        matches!(
            c.inferred_timestamp,
            Some(
                qpeek_core::TimestampEncoding::TimeOfDayMillis9
                    | qpeek_core::TimestampEncoding::TimeOfDayMicros
            )
        )
    });
    let has_date_only_col = columns.iter().any(|c| {
        matches!(c.logical_type, LogicalType::Date32)
            || matches!(
                c.inferred_timestamp,
                Some(
                    qpeek_core::TimestampEncoding::CalendarDate8
                        | qpeek_core::TimestampEncoding::EpochDays
                )
            )
    });

    // 1. Prefer full datetime columns (Epoch*, Civil*, CalendarMinute12/Second14/Millis17, WtBarMinute)
    let x_col = columns
        .iter()
        .find(|c| {
            matches!(c.logical_type, LogicalType::TimestampNs { .. })
                || matches!(
                    c.inferred_timestamp,
                    Some(ts)
                        if !matches!(
                            ts,
                            qpeek_core::TimestampEncoding::CalendarDate8
                                | qpeek_core::TimestampEncoding::EpochDays
                                | qpeek_core::TimestampEncoding::TimeOfDayMillis9
                                | qpeek_core::TimestampEncoding::TimeOfDayMicros
                        )
                )
        })
        // 2. For single-day intraday tick files (no separate date column), prefer sub-second
        //    string time-of-day (e.g. CFFEX `col_27` = `09:29:08:694:595`), then second-level time-of-day.
        .or_else(|| {
            if has_date_only_col {
                return None;
            }
            columns
                .iter()
                .find(|c| {
                    c.inferred_timestamp == Some(qpeek_core::TimestampEncoding::TimeOfDayMicros)
                        && (c.raw_type.contains("us") || c.raw_type.contains("ms"))
                })
                .or_else(|| {
                    columns.iter().find(|c| {
                        c.inferred_timestamp == Some(qpeek_core::TimestampEncoding::TimeOfDayMicros)
                    })
                })
        })
        // 3. Only fall back to a date-only column (`YYYYMMDD` / `Date32`) when there is NO intraday
        //    tick time column (e.g. daily bars), avoiding collapsing single-day ticks onto one date X value.
        .or_else(|| {
            (!has_split_tick_time).then(|| {
                columns.iter().find(|c| {
                    matches!(c.logical_type, LogicalType::Date32)
                        || matches!(
                            c.inferred_timestamp,
                            Some(
                                qpeek_core::TimestampEncoding::CalendarDate8
                                    | qpeek_core::TimestampEncoding::EpochDays
                            )
                        )
                })
            })?
        })
        .map(|c| c.index);

    let numeric_cols: Vec<&ColumnSchema> = columns
        .iter()
        .filter(|c| c.logical_type.is_numeric() && Some(c.index) != x_col && !is_time_like_column(c))
        .collect();

    let mut y_cols = Vec::new();
    if let Some(close_col) = numeric_cols.iter().find(|c| {
        let lower = c.name.trim().to_ascii_lowercase();
        matches!(lower.as_str(), "close" | "last" | "price" | "last_price" | "mid")
    }) {
        y_cols.push(close_col.index);
    }
    for col in &numeric_cols {
        if y_cols.len() >= 2 {
            break;
        }
        if !y_cols.contains(&col.index) {
            y_cols.push(col.index);
        }
    }
    if y_cols.is_empty() {
        if let Some(first_num) = columns.iter().find(|c| c.logical_type.is_numeric()) {
            y_cols.push(first_num.index);
        }
    }
    (x_col, y_cols)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ValueBounds {
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
}

fn compute_line_bounds(series: &[(String, Vec<ChartPoint>)]) -> Option<ValueBounds> {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;

    for (_, pts) in series {
        for p in pts {
            if p.x.is_finite() && p.y.is_finite() {
                x_min = x_min.min(p.x);
                x_max = x_max.max(p.x);
                y_min = y_min.min(p.y);
                y_max = y_max.max(p.y);
            }
        }
    }
    if !x_min.is_finite() || !y_min.is_finite() {
        return None;
    }
    if (x_max - x_min).abs() < f64::EPSILON {
        x_min -= 1.0;
        x_max += 1.0;
    }
    let y_span = y_max - y_min;
    if y_span.abs() < 1e-12 {
        let pad = (y_max.abs() * 0.05).max(1.0);
        y_min -= pad;
        y_max += pad;
    } else {
        let pad = y_span * 0.06;
        y_min -= pad;
        y_max += pad;
    }

    Some(ValueBounds {
        x_min,
        x_max,
        y_min,
        y_max,
    })
}

fn format_axis_number(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    let abs = v.abs();
    if abs == 0.0 {
        return "0".to_string();
    }
    if abs >= 1e9 {
        format!("{:.2}B", v / 1e9)
    } else if abs >= 1e6 {
        format!("{:.2}M", v / 1e6)
    } else if abs >= 1e4 {
        format!("{:.1}k", v / 1e3)
    } else if abs >= 100.0 {
        format!("{:.2}", v)
    } else if abs >= 1.0 {
        format!("{:.4}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn format_x_value(
    x: f64,
    x_schema: Option<&ColumnSchema>,
    format_opts: FormatOptions,
) -> String {
    if let Some(schema) = x_schema {
        if schema.effective_timestamp_encoding().is_some() {
            let formatted = format_cell(CellRef::Int64(x.round() as i64), schema, format_opts);
            return formatted.text;
        }
        return format_axis_number(x);
    }
    format!("#{}", x.round() as i64)
}

fn is_x_monotonic_non_decreasing(pts: &[ChartPoint]) -> bool {
    pts.windows(2)
        .all(|w| w[0].x.is_finite() && w[1].x.is_finite() && w[1].x >= w[0].x)
}

fn find_nearest_point(
    pts: &[ChartPoint],
    target_x: f64,
    is_monotonic: bool,
) -> Option<&ChartPoint> {
    if pts.is_empty() || !target_x.is_finite() {
        return None;
    }
    if is_monotonic {
        let pos = pts.partition_point(|p| p.x < target_x);
        match (pos.checked_sub(1).and_then(|i| pts.get(i)), pts.get(pos)) {
            (Some(left), Some(right)) => {
                if (target_x - left.x).abs() <= (right.x - target_x).abs() {
                    Some(left)
                } else {
                    Some(right)
                }
            }
            (Some(left), None) => Some(left),
            (None, Some(right)) => Some(right),
            (None, None) => None,
        }
    } else {
        pts.iter().min_by(|a, b| {
            (a.x - target_x)
                .abs()
                .partial_cmp(&(b.x - target_x).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }
}

fn format_candle_time(
    bar: &OhlcvBar,
    time_schema: Option<&ColumnSchema>,
    format_opts: FormatOptions,
) -> String {
    if let (Some(ts), Some(schema)) = (bar.timestamp_raw, time_schema) {
        let formatted = format_cell(CellRef::Int64(ts), schema, format_opts);
        return formatted.text;
    }
    if bar.source_row_start == bar.source_row_end {
        format!("#{}", bar.source_row_start)
    } else {
        format!("#{}..{}", bar.source_row_start, bar.source_row_end)
    }
}

/// Interactive financial chart view (`[Chart]` tab) supporting multi-series Line & OHLCV K-line.
pub struct ChartView {
    address: DatasetAddress,
    meta: Option<Arc<DatasetMeta>>,
    mode: ChartMode,
    x_col: Option<usize>,
    selected_y_cols: Vec<usize>,
    ohlcv: OhlcvMapping,
    picker_slot: Option<PickerSlot>,
    picker_filter_input: Entity<InputState>,
    picker_scroll_handle: ScrollHandle,
    row_start: usize,
    row_end: Option<usize>,
    row_start_input: Entity<InputState>,
    row_end_input: Entity<InputState>,
    format_opts: FormatOptions,
    candle_scheme: CandleColorScheme,
    data: Option<Arc<ChartDataResult>>,
    cached_line_bounds: Option<ValueBounds>,
    series_x_monotonic: Arc<[bool]>,
    loading: bool,
    error: Option<String>,
    dirty: bool,
    hover_pos: Option<Point<Pixels>>,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    on_request_chart: ChartRequestCallback,
    _subscriptions: Vec<Subscription>,
}

impl ChartView {
    pub fn new(
        address: DatasetAddress,
        format_opts: FormatOptions,
        candle_scheme: CandleColorScheme,
        on_request_chart: ChartRequestCallback,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let row_start_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Start (0)"));
        let row_end_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("End (All)"));
        let picker_filter_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Filter columns..."));

        let s1 = cx.subscribe(&row_start_input, |this, _, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::PressEnter { .. }) {
                this.apply_row_range_from_inputs(cx);
            }
        });
        let s2 = cx.subscribe(&row_end_input, |this, _, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::PressEnter { .. }) {
                this.apply_row_range_from_inputs(cx);
            }
        });
        let s3 = cx.subscribe(&picker_filter_input, |_this, _, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                cx.notify();
            }
        });

        Self {
            address,
            meta: None,
            mode: ChartMode::Line,
            x_col: None,
            selected_y_cols: Vec::new(),
            ohlcv: OhlcvMapping::default(),
            picker_slot: None,
            picker_filter_input,
            picker_scroll_handle: ScrollHandle::new(),
            row_start: 0,
            row_end: None,
            row_start_input,
            row_end_input,
            format_opts,
            candle_scheme,
            data: None,
            cached_line_bounds: None,
            series_x_monotonic: Arc::from([]),
            loading: false,
            error: None,
            dirty: true,
            hover_pos: None,
            canvas_bounds: Rc::new(Cell::new(Bounds::default())),
            on_request_chart,
            _subscriptions: vec![s1, s2, s3],
        }
    }

    pub fn set_address(&mut self, address: DatasetAddress, cx: &mut Context<Self>) {
        self.address = address;
        self.meta = None;
        self.data = None;
        self.cached_line_bounds = None;
        self.series_x_monotonic = Arc::from([]);
        self.error = None;
        self.loading = false;
        self.dirty = true;
        self.hover_pos = None;
        self.picker_slot = None;
        self.row_start = 0;
        self.row_end = None;
        cx.notify();
    }

    /// Updates the 3D slice selector on the same dataset while preserving user-selected Y columns,
    /// X column, chart mode, and row range (Bug 17).
    pub fn set_slice_3d_address(&mut self, address: DatasetAddress, cx: &mut Context<Self>) {
        self.address = address;
        self.data = None;
        self.cached_line_bounds = None;
        self.series_x_monotonic = Arc::from([]);
        self.error = None;
        self.loading = false;
        self.dirty = true;
        cx.notify();
    }

    pub fn update_total_rows(&mut self, total_rows: usize, cx: &mut Context<Self>) {
        if let Some(prev) = &self.meta {
            let mut next = (**prev).clone();
            next.row_count = total_rows;
            if let Some(first_dim) = next.raw_shape.first_mut() {
                *first_dim = total_rows;
            }
            self.meta = Some(Arc::new(next));
            cx.notify();
        }
    }

    pub fn set_format_opts(&mut self, opts: FormatOptions, cx: &mut Context<Self>) {
        self.format_opts = opts;
        cx.notify();
    }

    pub fn set_candle_scheme(&mut self, scheme: CandleColorScheme, cx: &mut Context<Self>) {
        if self.candle_scheme != scheme {
            self.candle_scheme = scheme;
            cx.notify();
        }
    }

    pub fn apply_meta(
        &mut self,
        meta: DatasetMeta,
        is_visible: bool,
        cx: &mut Context<Self>,
    ) {
        let same_dataset = self.meta.as_ref().is_some_and(|prev| {
            prev.address.file_path == meta.address.file_path
                && prev.address.internal_path == meta.address.internal_path
        });
        let ncols = meta.columns.len();

        self.address = meta.address.clone();
        let auto_ohlcv = auto_detect_ohlcv(&meta.columns);
        let (def_x_col, def_y_cols) = default_line_selection(&meta.columns);

        if same_dataset {
            // Preserve user's selected columns, mode, and row range across hot reload or 3D slice step!
            if self.x_col.is_some_and(|c| c >= ncols) {
                self.x_col = def_x_col;
            }
            self.selected_y_cols.retain(|&c| c < ncols);
            if self.selected_y_cols.is_empty() {
                self.selected_y_cols = def_y_cols;
            }
            let ohlcv_still_valid = self.ohlcv.open_col.is_some_and(|c| c < ncols)
                && self.ohlcv.high_col.is_some_and(|c| c < ncols)
                && self.ohlcv.low_col.is_some_and(|c| c < ncols)
                && self.ohlcv.close_col.is_some_and(|c| c < ncols);
            if !ohlcv_still_valid {
                self.ohlcv = auto_ohlcv;
            } else {
                if self.ohlcv.time_col.is_some_and(|c| c >= ncols) {
                    self.ohlcv.time_col = auto_ohlcv.time_col;
                }
                if self.ohlcv.volume_col.is_some_and(|c| c >= ncols) {
                    self.ohlcv.volume_col = auto_ohlcv.volume_col;
                }
            }
            if meta.row_count > 0 {
                self.row_start = self.row_start.min(meta.row_count - 1);
                if let Some(end) = self.row_end {
                    self.row_end = Some(end.min(meta.row_count).max(self.row_start + 1));
                }
            } else {
                self.row_start = 0;
                self.row_end = None;
            }
        } else {
            if auto_ohlcv.auto_matched && self.meta.is_none() {
                self.mode = ChartMode::Line;
            }
            self.x_col = def_x_col;
            self.selected_y_cols = def_y_cols;
            self.ohlcv = auto_ohlcv;
            self.row_start = 0;
            self.row_end = None;
        }

        self.data = None;
        self.cached_line_bounds = None;
        self.series_x_monotonic = Arc::from([]);
        self.error = None;
        self.dirty = true;
        self.meta = Some(Arc::new(meta));

        if is_visible {
            self.dispatch_chart_request(cx);
        } else {
            cx.notify();
        }
    }

    pub fn ensure_loaded(&mut self, cx: &mut Context<Self>) {
        if self.dirty && !self.loading && self.meta.is_some() {
            self.dispatch_chart_request(cx);
        }
    }

    pub fn prepare_hot_reload(&mut self, cx: &mut Context<Self>) {
        self.data = None;
        self.cached_line_bounds = None;
        self.series_x_monotonic = Arc::from([]);
        self.error = None;
        self.loading = false;
        self.dirty = true;
        cx.notify();
    }

    pub fn ingest_chart_result(
        &mut self,
        result: Result<ChartDataResult, String>,
        cx: &mut Context<Self>,
    ) {
        self.loading = false;
        match result {
            Ok(data) => {
                if let ChartDataResult::Lines { series, .. } = &data {
                    self.cached_line_bounds = compute_line_bounds(series);
                    let mono: Vec<bool> = series
                        .iter()
                        .map(|(_, pts)| is_x_monotonic_non_decreasing(pts))
                        .collect();
                    self.series_x_monotonic = Arc::from(mono);
                } else {
                    self.cached_line_bounds = None;
                    self.series_x_monotonic = Arc::from([]);
                }
                self.data = Some(Arc::new(data));
                self.error = None;
                self.dirty = false;
            }
            Err(err) => {
                self.error = Some(err);
                self.dirty = false;
            }
        }
        cx.notify();
    }

    fn apply_row_range_from_inputs(&mut self, cx: &mut Context<Self>) {
        let total = self.meta.as_ref().map_or(0, |m| m.row_count);
        let start_str = self.row_start_input.read(cx).value().trim().to_string();
        let end_str = self.row_end_input.read(cx).value().trim().to_string();

        let parsed_start = if start_str.is_empty() {
            0
        } else {
            start_str
                .replace([',', '_'], "")
                .parse::<usize>()
                .unwrap_or(0)
                .min(total.saturating_sub(1))
        };
        let parsed_end = if end_str.is_empty() {
            None
        } else {
            let v = end_str
                .replace([',', '_'], "")
                .parse::<usize>()
                .unwrap_or(total)
                .min(total);
            if v > parsed_start {
                Some(v)
            } else {
                Some((parsed_start + 1).min(total))
            }
        };

        self.row_start = parsed_start;
        self.row_end = parsed_end;
        self.dispatch_chart_request(cx);
    }

    fn set_quick_range(
        &mut self,
        start: usize,
        end: Option<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.row_start = start;
        self.row_end = end;
        let s_txt = if start == 0 && end.is_none() {
            String::new()
        } else {
            start.to_string()
        };
        let e_txt = end.map(|v| v.to_string()).unwrap_or_default();
        self.row_start_input
            .update(cx, |inp, cx| inp.set_value(s_txt, window, cx));
        self.row_end_input
            .update(cx, |inp, cx| inp.set_value(e_txt, window, cx));
        self.dispatch_chart_request(cx);
    }

    fn toggle_y_col(&mut self, col_idx: usize, cx: &mut Context<Self>) {
        if let Some(pos) = self.selected_y_cols.iter().position(|&c| c == col_idx) {
            if self.selected_y_cols.len() > 1 {
                self.selected_y_cols.remove(pos);
            }
        } else {
            self.selected_y_cols.push(col_idx);
        }
        self.dispatch_chart_request(cx);
    }

    fn toggle_picker_slot(
        &mut self,
        slot: PickerSlot,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.picker_slot == Some(slot) {
            self.picker_slot = None;
        } else {
            self.picker_slot = Some(slot);
            self.picker_scroll_handle = ScrollHandle::new();
            self.picker_filter_input
                .update(cx, |inp, cx| inp.set_value("", window, cx));
        }
        cx.notify();
    }

    fn assign_picker_col(&mut self, slot: PickerSlot, col: Option<usize>, cx: &mut Context<Self>) {
        match slot {
            PickerSlot::XAxis => {
                self.x_col = col;
                self.ohlcv.time_col = col;
            }
            PickerSlot::YSeries => {
                if let Some(c) = col {
                    self.toggle_y_col(c, cx);
                }
                return;
            }
            PickerSlot::Open => self.ohlcv.open_col = col,
            PickerSlot::High => self.ohlcv.high_col = col,
            PickerSlot::Low => self.ohlcv.low_col = col,
            PickerSlot::Close => self.ohlcv.close_col = col,
            PickerSlot::Volume => self.ohlcv.volume_col = col,
        }
        self.picker_slot = None;
        self.dispatch_chart_request(cx);
    }

    fn dispatch_chart_request(&mut self, cx: &mut Context<Self>) {
        let Some(meta) = &self.meta else {
            return;
        };
        if meta.row_count == 0 {
            self.data = None;
            self.error = None;
            self.loading = false;
            self.dirty = false;
            cx.notify();
            return;
        }

        let kind = match self.mode {
            ChartMode::Line => {
                if self.selected_y_cols.is_empty() {
                    self.data = None;
                    self.error = Some("No numeric column selected for Line chart".to_string());
                    self.loading = false;
                    self.dirty = false;
                    cx.notify();
                    return;
                }
                ChartSeriesKind::Line {
                    x_col: self.x_col,
                    y_cols: self.selected_y_cols.clone(),
                }
            }
            ChartMode::Candlestick => {
                let (Some(o), Some(h), Some(l), Some(c)) = (
                    self.ohlcv.open_col,
                    self.ohlcv.high_col,
                    self.ohlcv.low_col,
                    self.ohlcv.close_col,
                ) else {
                    self.data = None;
                    self.error = Some(
                        "K-Line requires Open / High / Low / Close columns — pick them above."
                            .to_string(),
                    );
                    self.loading = false;
                    self.dirty = false;
                    cx.notify();
                    return;
                };
                ChartSeriesKind::Candlestick {
                    time_col: self.ohlcv.time_col,
                    open_col: o,
                    high_col: h,
                    low_col: l,
                    close_col: c,
                    volume_col: self.ohlcv.volume_col,
                }
            }
        };

        let target_buckets = match self.mode {
            ChartMode::Line => DEFAULT_TARGET_BUCKETS,
            ChartMode::Candlestick => 240,
        };

        self.loading = true;
        self.error = None;
        self.dirty = false;
        let req = ChartSeriesRequest {
            address: self.address.clone(),
            row_start: self.row_start,
            row_end: self.row_end,
            target_buckets,
            kind,
        };
        (self.on_request_chart)(req);
        cx.notify();
    }

    fn col_name(&self, idx: Option<usize>) -> String {
        let Some(meta) = &self.meta else {
            return "—".to_string();
        };
        match idx.and_then(|i| meta.columns.get(i)) {
            Some(c) => c.name.clone(),
            None => "Row #".to_string(),
        }
    }

    fn render_controls(&self, meta: &DatasetMeta, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let border = theme.border;
        let bar_bg = theme.secondary;
        let fg_muted = theme.muted_foreground;
        let mono_font = theme.mono_font_family.clone();
        let total_rows = meta.row_count;

        let numeric_cols: Vec<&ColumnSchema> = meta
            .columns
            .iter()
            .filter(|c| c.logical_type.is_numeric())
            .collect();

        // Row 1: Mode switcher + Row range slicer + Downsample badge
        let downsample_badge = match self.data.as_deref() {
            Some(ChartDataResult::Lines {
                total_rows_scanned,
                downsampled,
                series,
                ..
            }) => {
                let pts = series.first().map_or(0, |(_, p)| p.len());
                if *downsampled {
                    Some(format!(
                        "MinMax Downsampled ({total_rows_scanned} → {pts} pts)"
                    ))
                } else {
                    Some(format!("{total_rows_scanned} rows ({pts} pts)"))
                }
            }
            Some(ChartDataResult::Candles {
                total_rows_scanned,
                downsampled,
                bars,
                ..
            }) => {
                if *downsampled {
                    Some(format!(
                        "MinMax OHLC Agg ({total_rows_scanned} → {} bars)",
                        bars.len()
                    ))
                } else {
                    Some(format!("{} bars", bars.len()))
                }
            }
            None if total_rows > CHART_DOWNSAMPLE_THRESHOLD => {
                Some(format!("Auto MinMax (> {CHART_DOWNSAMPLE_THRESHOLD})"))
            }
            None => None,
        };

        let row1 = div()
            .flex()
            .items_center()
            .justify_between()
            .flex_wrap()
            .gap_2()
            .px_3()
            .py_1p5()
            .bg(bar_bg)
            .border_b_1()
            .border_color(border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1p5()
                    .child({
                        let btn = Button::new("chart-mode-line").xsmall().label("Line");
                        let btn = if self.mode == ChartMode::Line {
                            btn.primary()
                        } else {
                            btn.outline()
                        };
                        btn.on_click(cx.listener(|this, _, _, cx| {
                            if this.mode != ChartMode::Line {
                                this.mode = ChartMode::Line;
                                this.picker_slot = None;
                                this.dispatch_chart_request(cx);
                            }
                        }))
                    })
                    .child({
                        let k_label = if self.ohlcv.auto_matched {
                            "K-Line (OHLC)"
                        } else {
                            "K-Line"
                        };
                        let btn = Button::new("chart-mode-candle").xsmall().label(k_label);
                        let btn = if self.mode == ChartMode::Candlestick {
                            btn.primary()
                        } else {
                            btn.outline()
                        };
                        btn.on_click(cx.listener(|this, _, _, cx| {
                            if this.mode != ChartMode::Candlestick {
                                this.mode = ChartMode::Candlestick;
                                this.picker_slot = None;
                                this.dispatch_chart_request(cx);
                            }
                        }))
                    })
                    .children(downsample_badge.map(|badge| {
                        div()
                            .px_1p5()
                            .py_0p5()
                            .rounded(px(4.0))
                            .bg(theme.primary.opacity(0.15))
                            .text_color(theme.primary)
                            .font_family(mono_font.clone())
                            .text_xs()
                            .child(badge)
                    })),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(div().text_xs().text_color(fg_muted).child("Rows:"))
                    .child(
                        div()
                            .w(px(86.0))
                            .child(Input::new(&self.row_start_input).xsmall()),
                    )
                    .child(div().text_xs().text_color(fg_muted).child(".."))
                    .child(
                        div()
                            .w(px(86.0))
                            .child(Input::new(&self.row_end_input).xsmall()),
                    )
                    .child(
                        Button::new("chart-range-apply")
                            .xsmall()
                            .outline()
                            .label("Apply")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.apply_row_range_from_inputs(cx);
                            })),
                    )
                    .child(
                        Button::new("chart-range-all")
                            .xsmall()
                            .ghost()
                            .label("All")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.set_quick_range(0, None, window, cx);
                            })),
                    )
                    .child(
                        Button::new("chart-range-first5k")
                            .xsmall()
                            .ghost()
                            .label("First 5k")
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.set_quick_range(0, Some(5_000.min(total_rows)), window, cx);
                            })),
                    )
                    .child(
                        Button::new("chart-range-last5k")
                            .xsmall()
                            .ghost()
                            .label("Last 5k")
                            .on_click(cx.listener(move |this, _, window, cx| {
                                let start = total_rows.saturating_sub(5_000);
                                this.set_quick_range(start, Some(total_rows), window, cx);
                            })),
                    ),
            );

        // Row 2: Mode-specific column selectors
        let row2 = match self.mode {
            ChartMode::Line => {
                let x_open = self.picker_slot == Some(PickerSlot::XAxis);
                let y_open = self.picker_slot == Some(PickerSlot::YSeries);
                let x_arrow = if x_open { "▴" } else { "▾" };
                let y_arrow = if y_open { "▴" } else { "▾" };
                let x_btn = Button::new("chart-x-picker")
                    .xsmall()
                    .label(format!("X: {} {x_arrow}", self.col_name(self.x_col)));
                let x_btn = if x_open { x_btn.primary() } else { x_btn.outline() };

                let y_btn = Button::new("chart-y-picker").xsmall().label(format!(
                    "Y ({}/{}) {y_arrow}",
                    self.selected_y_cols.len(),
                    numeric_cols.len()
                ));
                let y_btn = if y_open { y_btn.primary() } else { y_btn.outline() };

                let can_remove_y = self.selected_y_cols.len() > 1;
                let hover_bg = theme.list_hover;

                div()
                    .flex()
                    .items_center()
                    .flex_wrap()
                    .gap_1p5()
                    .px_3()
                    .py_1()
                    .bg(theme.background)
                    .border_b_1()
                    .border_color(border)
                    .child(x_btn.on_click(cx.listener(|this, _, window, cx| {
                        this.toggle_picker_slot(PickerSlot::XAxis, window, cx);
                    })))
                    .child(y_btn.on_click(cx.listener(|this, _, window, cx| {
                        this.toggle_picker_slot(PickerSlot::YSeries, window, cx);
                    })))
                    .children(
                        self.selected_y_cols
                            .iter()
                            .copied()
                            .enumerate()
                            .map(|(pos, col_idx)| {
                                let hex = SERIES_PALETTE[pos % SERIES_PALETTE.len()];
                                let name = meta
                                    .columns
                                    .get(col_idx)
                                    .map(|c| c.name.clone())
                                    .unwrap_or_else(|| format!("#{col_idx}"));

                                div()
                                    .id(("chart-active-y-chip", col_idx))
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .px_2()
                                    .py_0p5()
                                    .rounded(px(4.0))
                                    .border_1()
                                    .border_color(rgb(hex))
                                    .bg(rgb(hex).opacity(0.16))
                                    .text_color(theme.foreground)
                                    .cursor_pointer()
                                    .text_xs()
                                    .font_family(mono_font.clone())
                                    .hover(move |s| s.bg(hover_bg))
                                    .child(
                                        div()
                                            .w(px(7.0))
                                            .h(px(7.0))
                                            .rounded_full()
                                            .bg(rgb(hex)),
                                    )
                                    .child(name)
                                    .when(can_remove_y, |el| {
                                        el.child(div().text_color(fg_muted).child("×"))
                                    })
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        if can_remove_y {
                                            this.toggle_y_col(col_idx, cx);
                                        } else {
                                            this.toggle_picker_slot(
                                                PickerSlot::YSeries,
                                                window,
                                                cx,
                                            );
                                        }
                                    }))
                            }),
                    )
                    .into_any_element()
            }

            ChartMode::Candlestick => {
                let slots = [
                    (PickerSlot::XAxis, self.ohlcv.time_col),
                    (PickerSlot::Open, self.ohlcv.open_col),
                    (PickerSlot::High, self.ohlcv.high_col),
                    (PickerSlot::Low, self.ohlcv.low_col),
                    (PickerSlot::Close, self.ohlcv.close_col),
                    (PickerSlot::Volume, self.ohlcv.volume_col),
                ];
                div()
                    .flex()
                    .items_center()
                    .flex_wrap()
                    .gap_1p5()
                    .px_3()
                    .py_1()
                    .bg(theme.background)
                    .border_b_1()
                    .border_color(border)
                    .children(slots.into_iter().enumerate().map(|(ix, (slot, cur))| {
                        let name = match (slot, cur) {
                            (PickerSlot::XAxis, None) => "Row #".to_string(),
                            (PickerSlot::Volume, None) => "None".to_string(),
                            (_, None) => "Select…".to_string(),
                            (_, Some(i)) => self.col_name(Some(i)),
                        };
                        let active = self.picker_slot == Some(slot);
                        let arrow = if active { "▴" } else { "▾" };
                        let btn = Button::new(("ohlc-slot", ix))
                            .xsmall()
                            .label(format!("{}: {} {arrow}", slot.label(), name));
                        let btn = if active {
                            btn.primary()
                        } else if cur.is_none()
                            && !matches!(slot, PickerSlot::XAxis | PickerSlot::Volume)
                        {
                            btn.warning()
                        } else {
                            btn.outline()
                        };
                        btn.on_click(cx.listener(move |this, _, window, cx| {
                            this.toggle_picker_slot(slot, window, cx);
                        }))
                    }))
                    .into_any_element()
            }
        };

        // Optional Row 3: Expandable, filterable & scrollable column picker panel
        let picker_row = self.picker_slot.map(|slot| {
            let allow_none = matches!(slot, PickerSlot::XAxis | PickerSlot::Volume);
            let all_candidates: Vec<&ColumnSchema> = if slot == PickerSlot::XAxis {
                meta.columns
                    .iter()
                    .filter(|c| c.logical_type.is_numeric() || is_time_like_column(c))
                    .collect()
            } else {
                numeric_cols.clone()
            };
            let total_candidates = all_candidates.len();
            let filter_q = self
                .picker_filter_input
                .read(cx)
                .value()
                .trim()
                .to_ascii_lowercase();
            let candidates: Vec<&ColumnSchema> = if filter_q.is_empty() {
                all_candidates
            } else {
                all_candidates
                    .into_iter()
                    .filter(|c| c.name.to_ascii_lowercase().contains(&filter_q))
                    .collect()
            };

            let cur_single_col = match slot {
                PickerSlot::XAxis => {
                    if self.mode == ChartMode::Line {
                        self.x_col
                    } else {
                        self.ohlcv.time_col
                    }
                }
                PickerSlot::YSeries => None,
                PickerSlot::Open => self.ohlcv.open_col,
                PickerSlot::High => self.ohlcv.high_col,
                PickerSlot::Low => self.ohlcv.low_col,
                PickerSlot::Close => self.ohlcv.close_col,
                PickerSlot::Volume => self.ohlcv.volume_col,
            };

            let title_text = if slot == PickerSlot::YSeries {
                format!(
                    "Select Y Series ({} active / {total_candidates} numeric):",
                    self.selected_y_cols.len()
                )
            } else {
                format!("Pick {} column ({total_candidates}):", slot.label())
            };

            let show_scrollbar = candidates.len() > 16;
            let hover_bg = theme.list_hover;
            let fg_color = theme.foreground;
            let item_bg = theme.background;

            div()
                .flex()
                .flex_col()
                .gap_1p5()
                .px_3()
                .py_1p5()
                .bg(bar_bg)
                .border_b_1()
                .border_color(border)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .flex_wrap()
                        .gap_1p5()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .flex_wrap()
                                .gap_1p5()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.primary)
                                        .child(title_text),
                                )
                                .child(
                                    div()
                                        .w(px(168.0))
                                        .child(Input::new(&self.picker_filter_input).xsmall()),
                                )
                                .children(allow_none.then(|| {
                                    let btn = Button::new("picker-none").xsmall().label(
                                        if slot == PickerSlot::XAxis {
                                            "Row # (Index)"
                                        } else {
                                            "None (Hide Volume)"
                                        },
                                    );
                                    let btn = if cur_single_col.is_none() {
                                        btn.primary()
                                    } else {
                                        btn.outline()
                                    };
                                    btn.on_click(cx.listener(move |this, _, _, cx| {
                                        this.assign_picker_col(slot, None, cx);
                                    }))
                                }))
                                .when(
                                    slot == PickerSlot::YSeries
                                        && self.selected_y_cols.len() > 1,
                                    |el| {
                                        el.child(
                                            Button::new("picker-y-keep-first")
                                                .xsmall()
                                                .outline()
                                                .label("Keep 1st Only")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.selected_y_cols.truncate(1);
                                                    this.dispatch_chart_request(cx);
                                                })),
                                        )
                                    },
                                ),
                        )
                        .child(
                            Button::new("picker-collapse")
                                .xsmall()
                                .ghost()
                                .label("Done ▴")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.picker_slot = None;
                                    cx.notify();
                                })),
                        ),
                )
                .child(if candidates.is_empty() {
                    div()
                        .py_1()
                        .text_xs()
                        .text_color(fg_muted)
                        .child("No columns matching filter")
                        .into_any_element()
                } else {
                    div()
                        .relative()
                        .w_full()
                        .child(
                            div()
                                .id("chart-picker-scroll")
                                .w_full()
                                .max_h(px(164.0))
                                .overflow_y_scroll()
                                .track_scroll(&self.picker_scroll_handle)
                                .when(show_scrollbar, |el| el.pr_3())
                                .flex()
                                .flex_wrap()
                                .gap_1()
                                .children(candidates.into_iter().map(|col| {
                                    let idx = col.index;
                                    if slot == PickerSlot::YSeries {
                                        let sel_pos =
                                            self.selected_y_cols.iter().position(|&c| c == idx);
                                        let color_hex = sel_pos
                                            .map(|p| SERIES_PALETTE[p % SERIES_PALETTE.len()]);

                                        let mut chip = div()
                                            .id(("picker-y-opt", idx))
                                            .flex()
                                            .items_center()
                                            .gap_1()
                                            .px_2()
                                            .py_0p5()
                                            .rounded(px(4.0))
                                            .border_1()
                                            .cursor_pointer()
                                            .text_xs()
                                            .font_family(mono_font.clone());

                                        if let Some(hex) = color_hex {
                                            chip = chip
                                                .border_color(rgb(hex))
                                                .bg(rgb(hex).opacity(0.18))
                                                .text_color(fg_color)
                                                .child(
                                                    div()
                                                        .w(px(7.0))
                                                        .h(px(7.0))
                                                        .rounded_full()
                                                        .bg(rgb(hex)),
                                                );
                                        } else {
                                            chip = chip
                                                .border_color(border)
                                                .bg(item_bg)
                                                .text_color(fg_muted)
                                                .hover(move |s| {
                                                    s.bg(hover_bg).text_color(fg_color)
                                                });
                                        }

                                        chip.child(col.name.clone())
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.toggle_y_col(idx, cx);
                                            }))
                                            .into_any_element()
                                    } else {
                                        let is_cur = cur_single_col == Some(idx);
                                        let btn = Button::new(("picker-col", idx))
                                            .xsmall()
                                            .label(col.name.clone());
                                        let btn = if is_cur {
                                            btn.primary()
                                        } else {
                                            btn.outline()
                                        };
                                        btn.on_click(cx.listener(move |this, _, _, cx| {
                                            this.assign_picker_col(slot, Some(idx), cx);
                                        }))
                                        .into_any_element()
                                    }
                                })),
                        )
                        .when(show_scrollbar, |el| {
                            el.child(
                                div()
                                    .absolute()
                                    .top_0()
                                    .right_0()
                                    .bottom_0()
                                    .w(Scrollbar::width())
                                    .child(
                                        Scrollbar::vertical(&self.picker_scroll_handle)
                                            .mode(ScrollbarMode::Always),
                                    ),
                            )
                        })
                        .into_any_element()
                })
        });

        let mut container = div().flex().flex_col().child(row1).child(row2);
        if let Some(p) = picker_row {
            container = container.child(p);
        }
        container
    }

    fn render_hover_hud(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let fg_muted = theme.muted_foreground;
        let mono_font = theme.mono_font_family.clone();
        let bounds = self.canvas_bounds.get();
        let plot_left = f32::from(bounds.origin.x) + 72.0;
        let plot_right =
            (f32::from(bounds.origin.x) + f32::from(bounds.size.width) - 18.0).max(plot_left + 1.0);

        let hud_text: String = match (self.data.as_deref(), self.hover_pos) {
            (Some(ChartDataResult::Lines { series, .. }), Some(pos)) if !series.is_empty() => {
                if let Some(vb) = self.cached_line_bounds.or_else(|| compute_line_bounds(series)) {
                    let frac = ((f32::from(pos.x) - plot_left) / (plot_right - plot_left))
                        .clamp(0.0, 1.0);
                    let target_x = vb.x_min + (frac as f64) * (vb.x_max - vb.x_min);
                    let x_schema = self
                        .meta
                        .as_ref()
                        .and_then(|m| self.x_col.and_then(|i| m.columns.get(i)));

                    let mut parts = Vec::new();
                    let mut header_shown = false;
                    for (s_idx, (name, pts)) in series.iter().enumerate() {
                        let is_mono = self.series_x_monotonic.get(s_idx).copied().unwrap_or(false);
                        if let Some(best) = find_nearest_point(pts, target_x, is_mono) {
                            if !header_shown {
                                let x_lbl = format_x_value(best.x, x_schema, self.format_opts);
                                parts.push(format!("Row #{} · {x_lbl}", best.source_row));
                                header_shown = true;
                            }
                            parts.push(format!("{name}: {}", format_axis_number(best.y)));
                        }
                    }
                    parts.join("  |  ")
                } else {
                    "Hover over chart to inspect values".to_string()
                }
            }
            (Some(ChartDataResult::Candles { bars, .. }), Some(pos)) if !bars.is_empty() => {
                let frac = ((f32::from(pos.x) - plot_left) / (plot_right - plot_left))
                    .clamp(0.0, 0.9999);
                let idx = ((frac as f64) * (bars.len() as f64)) as usize;
                let bar = &bars[idx.min(bars.len() - 1)];
                let time_schema = self
                    .meta
                    .as_ref()
                    .and_then(|m| self.ohlcv.time_col.and_then(|i| m.columns.get(i)));
                let t_str = format_candle_time(bar, time_schema, self.format_opts);
                let pct = if bar.open.abs() > 1e-12 {
                    ((bar.close - bar.open) / bar.open) * 100.0
                } else {
                    0.0
                };
                let vol_part = bar
                    .volume
                    .map(|v| format!("  Vol {}", format_axis_number(v)))
                    .unwrap_or_default();
                format!(
                    "{t_str}  |  O {}  H {}  L {}  C {} ({:+.2}%){vol_part}",
                    format_axis_number(bar.open),
                    format_axis_number(bar.high),
                    format_axis_number(bar.low),
                    format_axis_number(bar.close),
                    pct
                )
            }
            _ => match self.mode {
                ChartMode::Line => "Hover chart to inspect exact points · Click Y above to compare 1~N columns".to_string(),
                ChartMode::Candlestick => {
                    let scheme_str = match self.candle_scheme {
                        CandleColorScheme::RedUpGreenDown => "Red Up / Green Down",
                        CandleColorScheme::GreenUpRedDown => "Green Up / Red Down",
                    };
                    format!("Hover candlestick to inspect OHLCV · Scheme: {scheme_str}")
                }
            },
        };

        div()
            .flex()
            .items_center()
            .justify_between()
            .h(px(24.0))
            .px_3()
            .bg(theme.background)
            .border_b_1()
            .border_color(theme.border.opacity(0.6))
            .font_family(mono_font)
            .text_xs()
            .text_color(fg_muted)
            .child(hud_text)
    }

    fn render_chart_canvas(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let bg = theme.background;
        let grid_color = theme.border.opacity(0.55);
        let text_color = theme.muted_foreground;
        let crosshair_color = theme.foreground.opacity(0.35);
        let mono_font = theme.mono_font_family.clone();

        let data = self.data.clone();
        let cached_vb = self.cached_line_bounds;
        let mono_flags = self.series_x_monotonic.clone();
        let hover_pos = self.hover_pos;
        let format_opts = self.format_opts;
        let candle_scheme = self.candle_scheme;
        let x_schema = self
            .meta
            .as_ref()
            .and_then(|m| self.x_col.and_then(|i| m.columns.get(i)))
            .cloned();
        let time_schema = self
            .meta
            .as_ref()
            .and_then(|m| self.ohlcv.time_col.and_then(|i| m.columns.get(i)))
            .cloned();
        let bounds_cell = self.canvas_bounds.clone();

        div()
            .id("qpeek-chart-canvas-host")
            .flex_1()
            .size_full()
            .bg(bg)
            .relative()
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                this.hover_pos = Some(ev.position);
                cx.notify();
            }))
            .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                if !*hovered {
                    this.hover_pos = None;
                    cx.notify();
                }
            }))
            .child(
                canvas(
                    move |bounds, _window, _cx| {
                        bounds_cell.set(bounds);
                    },
                    move |bounds, (), window, cx| {
                        let w = f32::from(bounds.size.width);
                        let h = f32::from(bounds.size.height);
                        if w < 120.0 || h < 80.0 {
                            return;
                        }

                        let pad_l = 72.0_f32;
                        let pad_r = 18.0_f32;
                        let pad_t = 16.0_f32;
                        let pad_b = 26.0_f32;
                        let ox = f32::from(bounds.origin.x);
                        let oy = f32::from(bounds.origin.y);
                        let plot_x0 = ox + pad_l;
                        let plot_x1 = ox + w - pad_r;
                        let plot_y0 = oy + pad_t;
                        let plot_y1 = oy + h - pad_b;
                        let plot_w = (plot_x1 - plot_x0).max(1.0);
                        let plot_h = (plot_y1 - plot_y0).max(1.0);

                        let font = Font {
                            family: mono_font.clone(),
                            features: FontFeatures::default(),
                            fallbacks: None,
                            weight: FontWeight::NORMAL,
                            style: FontStyle::Normal,
                        };
                        let label_size = px(10.5);
                        let paint_label = |text: String,
                                           pos: Point<Pixels>,
                                           align: TextAlign,
                                           align_w: Option<Pixels>,
                                           window: &mut Window,
                                           cx: &mut App| {
                            let run = TextRun {
                                len: text.len(),
                                font: font.clone(),
                                color: text_color,
                                background_color: None,
                                underline: None,
                                strikethrough: None,
                            };
                            let shaped = window.text_system().shape_line(
                                text.into(),
                                label_size,
                                &[run],
                                None,
                            );
                            let _ = shaped.paint(pos, px(14.0), align, align_w, window, cx);
                        };

                        let Some(chart_data) = data.as_deref() else {
                            return;
                        };

                        match chart_data {
                            ChartDataResult::Lines { series, .. } => {
                                let Some(vb) = cached_vb.or_else(|| compute_line_bounds(series)) else {
                                    return;
                                };

                                // 1. Horizontal gridlines & Y ticks
                                let y_ticks = 5usize;
                                for i in 0..=y_ticks {
                                    let t = (i as f32) / (y_ticks as f32);
                                    let py = plot_y0 + t * plot_h;
                                    let val = vb.y_max - (t as f64) * (vb.y_max - vb.y_min);
                                    window.paint_quad(fill(
                                        Bounds::new(
                                            point(px(plot_x0), px(py)),
                                            size(px(plot_w), px(1.0)),
                                        ),
                                        grid_color,
                                    ));
                                    paint_label(
                                        format_axis_number(val),
                                        point(px(ox + 4.0), px(py - 7.0)),
                                        TextAlign::Right,
                                        Some(px(pad_l - 10.0)),
                                        window,
                                        cx,
                                    );
                                }

                                // 2. Vertical gridlines & X ticks
                                let x_ticks = 5usize;
                                for i in 0..=x_ticks {
                                    let t = (i as f32) / (x_ticks as f32);
                                    let px_pos = plot_x0 + t * plot_w;
                                    let val = vb.x_min + (t as f64) * (vb.x_max - vb.x_min);
                                    window.paint_quad(fill(
                                        Bounds::new(
                                            point(px(px_pos), px(plot_y0)),
                                            size(px(1.0), px(plot_h)),
                                        ),
                                        grid_color.opacity(0.6),
                                    ));
                                    let lbl = format_x_value(val, x_schema.as_ref(), format_opts);
                                    let align = if i == 0 {
                                        TextAlign::Left
                                    } else if i == x_ticks {
                                        TextAlign::Right
                                    } else {
                                        TextAlign::Center
                                    };
                                    let lx = if i == 0 {
                                        px_pos
                                    } else if i == x_ticks {
                                        px_pos - 120.0
                                    } else {
                                        px_pos - 60.0
                                    };
                                    paint_label(
                                        lbl,
                                        point(px(lx), px(plot_y1 + 6.0)),
                                        align,
                                        Some(px(120.0)),
                                        window,
                                        cx,
                                    );
                                }

                                // 3. Paint each line series
                                let map_x = |x: f64| -> f32 {
                                    plot_x0
                                        + (((x - vb.x_min) / (vb.x_max - vb.x_min)) as f32) * plot_w
                                };
                                let map_y = |y: f64| -> f32 {
                                    plot_y1
                                        - (((y - vb.y_min) / (vb.y_max - vb.y_min)) as f32) * plot_h
                                };

                                for (s_idx, (_name, pts)) in series.iter().enumerate() {
                                    if pts.is_empty() {
                                        continue;
                                    }
                                    let color = rgb(SERIES_PALETTE[s_idx % SERIES_PALETTE.len()]);
                                    if pts.len() == 1 {
                                        let cx_p = map_x(pts[0].x);
                                        let cy_p = map_y(pts[0].y);
                                        window.paint_quad(fill(
                                            Bounds::new(
                                                point(px(cx_p - 3.0), px(cy_p - 3.0)),
                                                size(px(6.0), px(6.0)),
                                            ),
                                            color,
                                        ));
                                        continue;
                                    }
                                    let mut pb = PathBuilder::stroke(px(1.75));
                                    pb.move_to(point(px(map_x(pts[0].x)), px(map_y(pts[0].y))));
                                    for p in pts.iter().skip(1) {
                                        pb.line_to(point(px(map_x(p.x)), px(map_y(p.y))));
                                    }
                                    if let Ok(path) = pb.build() {
                                        window.paint_path(path, color);
                                    }
                                }

                                // 4. Hover crosshair & snapped dots
                                if let Some(pos) = hover_pos {
                                    let hx = f32::from(pos.x);
                                    let hy = f32::from(pos.y);
                                    if hx >= plot_x0
                                        && hx <= plot_x1
                                        && hy >= plot_y0
                                        && hy <= plot_y1
                                    {
                                        window.paint_quad(fill(
                                            Bounds::new(
                                                point(px(hx), px(plot_y0)),
                                                size(px(1.0), px(plot_h)),
                                            ),
                                            crosshair_color,
                                        ));
                                        window.paint_quad(fill(
                                            Bounds::new(
                                                point(px(plot_x0), px(hy)),
                                                size(px(plot_w), px(1.0)),
                                            ),
                                            crosshair_color.opacity(0.6),
                                        ));

                                        let frac = ((hx - plot_x0) / plot_w).clamp(0.0, 1.0);
                                        let target_x =
                                            vb.x_min + (frac as f64) * (vb.x_max - vb.x_min);
                                        for (s_idx, (_name, pts)) in series.iter().enumerate() {
                                            let is_mono =
                                                mono_flags.get(s_idx).copied().unwrap_or(false);
                                            if let Some(best) =
                                                find_nearest_point(pts, target_x, is_mono)
                                            {
                                                let dx = map_x(best.x);
                                                let dy = map_y(best.y);
                                                let col =
                                                    rgb(SERIES_PALETTE[s_idx % SERIES_PALETTE.len()]);
                                                window.paint_quad(fill(
                                                    Bounds::new(
                                                        point(px(dx - 3.5), px(dy - 3.5)),
                                                        size(px(7.0), px(7.0)),
                                                    ),
                                                    col,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }

                            ChartDataResult::Candles { bars, .. } => {
                                if bars.is_empty() {
                                    return;
                                }
                                let has_vol = bars.iter().any(|b| b.volume.is_some());
                                let price_h = if has_vol { plot_h * 0.76 } else { plot_h };
                                let price_y1 = plot_y0 + price_h;
                                let vol_y0 = price_y1 + plot_h * 0.04;
                                let vol_h = (plot_y1 - vol_y0).max(1.0);

                                let mut p_min = f64::INFINITY;
                                let mut p_max = f64::NEG_INFINITY;
                                let mut v_max = 0.0_f64;
                                for bar in bars {
                                    if bar.low.is_finite() {
                                        p_min = p_min.min(bar.low);
                                    }
                                    if bar.high.is_finite() {
                                        p_max = p_max.max(bar.high);
                                    }
                                    if let Some(v) = bar.volume.filter(|v| v.is_finite()) {
                                        v_max = v_max.max(v);
                                    }
                                }
                                if !p_min.is_finite() || !p_max.is_finite() {
                                    return;
                                }
                                let span = p_max - p_min;
                                if span.abs() < 1e-12 {
                                    let pad = (p_max.abs() * 0.05).max(1.0);
                                    p_min -= pad;
                                    p_max += pad;
                                } else {
                                    p_min -= span * 0.05;
                                    p_max += span * 0.05;
                                }

                                let (up_color, down_color) = match candle_scheme {
                                    CandleColorScheme::RedUpGreenDown => {
                                        (rgb(0xef4444), rgb(0x22c55e))
                                    }
                                    CandleColorScheme::GreenUpRedDown => {
                                        (rgb(0x22c55e), rgb(0xef4444))
                                    }
                                };
                                let flat_color = rgb(0x94a3b8);

                                // 1. Price horizontal grid & labels
                                let y_ticks = 5usize;
                                for i in 0..=y_ticks {
                                    let t = (i as f32) / (y_ticks as f32);
                                    let py = plot_y0 + t * price_h;
                                    let val = p_max - (t as f64) * (p_max - p_min);
                                    window.paint_quad(fill(
                                        Bounds::new(
                                            point(px(plot_x0), px(py)),
                                            size(px(plot_w), px(1.0)),
                                        ),
                                        grid_color,
                                    ));
                                    paint_label(
                                        format_axis_number(val),
                                        point(px(ox + 4.0), px(py - 7.0)),
                                        TextAlign::Right,
                                        Some(px(pad_l - 10.0)),
                                        window,
                                        cx,
                                    );
                                }

                                // Volume divider & max label
                                if has_vol && v_max > 0.0 {
                                    window.paint_quad(fill(
                                        Bounds::new(
                                            point(px(plot_x0), px(vol_y0)),
                                            size(px(plot_w), px(1.0)),
                                        ),
                                        grid_color,
                                    ));
                                    paint_label(
                                        format!("V {}", format_axis_number(v_max)),
                                        point(px(ox + 4.0), px(vol_y0 + 1.0)),
                                        TextAlign::Right,
                                        Some(px(pad_l - 10.0)),
                                        window,
                                        cx,
                                    );
                                }

                                let n = bars.len();
                                let step = plot_w / (n as f32);
                                let body_w = (step * 0.68).clamp(1.2, 16.0);
                                let map_py = |p: f64| -> f32 {
                                    price_y1 - (((p - p_min) / (p_max - p_min)) as f32) * price_h
                                };

                                // 2. X axis ticks (up to 6 evenly spaced bars)
                                let x_ticks = 5usize.min(n.saturating_sub(1)).max(1);
                                for i in 0..=x_ticks {
                                    let bar_idx = if x_ticks == 0 {
                                        0
                                    } else {
                                        (i * (n - 1)) / x_ticks
                                    };
                                    let cx_bar = plot_x0 + ((bar_idx as f32) + 0.5) * step;
                                    window.paint_quad(fill(
                                        Bounds::new(
                                            point(px(cx_bar), px(plot_y0)),
                                            size(px(1.0), px(plot_h)),
                                        ),
                                        grid_color.opacity(0.45),
                                    ));
                                    let lbl = format_candle_time(
                                        &bars[bar_idx],
                                        time_schema.as_ref(),
                                        format_opts,
                                    );
                                    let align = if i == 0 {
                                        TextAlign::Left
                                    } else if i == x_ticks {
                                        TextAlign::Right
                                    } else {
                                        TextAlign::Center
                                    };
                                    let lx = if i == 0 {
                                        cx_bar
                                    } else if i == x_ticks {
                                        cx_bar - 120.0
                                    } else {
                                        cx_bar - 60.0
                                    };
                                    paint_label(
                                        lbl,
                                        point(px(lx), px(plot_y1 + 6.0)),
                                        align,
                                        Some(px(120.0)),
                                        window,
                                        cx,
                                    );
                                }

                                // 3. Paint hovered column highlight first (behind candles)
                                if let Some(pos) = hover_pos {
                                    let mx = f32::from(pos.x);
                                    let my = f32::from(pos.y);
                                    if mx >= plot_x0
                                        && mx <= plot_x1
                                        && my >= plot_y0
                                        && my <= plot_y1
                                    {
                                        let idx =
                                            (((mx - plot_x0) / step) as usize).min(n - 1);
                                        let hx = plot_x0 + (idx as f32) * step;
                                        window.paint_quad(fill(
                                            Bounds::new(
                                                point(px(hx), px(plot_y0)),
                                                size(px(step.max(2.0)), px(plot_h)),
                                            ),
                                            crosshair_color.opacity(0.18),
                                        ));
                                    }
                                }

                                // 4. Paint wicks, candle bodies, and volume bars
                                for (i, bar) in bars.iter().enumerate() {
                                    if !(bar.open.is_finite()
                                        && bar.high.is_finite()
                                        && bar.low.is_finite()
                                        && bar.close.is_finite())
                                    {
                                        continue;
                                    }
                                    let color = if bar.close > bar.open {
                                        up_color
                                    } else if bar.close < bar.open {
                                        down_color
                                    } else {
                                        flat_color
                                    };

                                    let cx_bar = plot_x0 + ((i as f32) + 0.5) * step;
                                    let y_high = map_py(bar.high);
                                    let y_low = map_py(bar.low);
                                    let y_open = map_py(bar.open);
                                    let y_close = map_py(bar.close);

                                    // High-Low wick
                                    let wick_h = (y_low - y_high).max(1.0);
                                    window.paint_quad(fill(
                                        Bounds::new(
                                            point(px(cx_bar - 0.5), px(y_high)),
                                            size(px(1.0), px(wick_h)),
                                        ),
                                        color,
                                    ));

                                    // Open-Close body
                                    let body_top = y_open.min(y_close);
                                    let body_h = (y_open - y_close).abs().max(1.5);
                                    window.paint_quad(fill(
                                        Bounds::new(
                                            point(px(cx_bar - body_w * 0.5), px(body_top)),
                                            size(px(body_w), px(body_h)),
                                        ),
                                        color,
                                    ));

                                    // Volume histogram bar
                                    if has_vol && v_max > 0.0 {
                                        if let Some(v) = bar.volume.filter(|v| v.is_finite() && *v > 0.0) {
                                            let vh = (((v / v_max) as f32) * vol_h).max(1.0);
                                            window.paint_quad(fill(
                                                Bounds::new(
                                                    point(
                                                        px(cx_bar - body_w * 0.5),
                                                        px(plot_y1 - vh),
                                                    ),
                                                    size(px(body_w), px(vh)),
                                                ),
                                                color.opacity(0.55),
                                            ));
                                        }
                                    }
                                }

                                // 5. Horizontal crosshair hairline
                                if let Some(pos) = hover_pos {
                                    let mx = f32::from(pos.x);
                                    let my = f32::from(pos.y);
                                    if mx >= plot_x0
                                        && mx <= plot_x1
                                        && my >= plot_y0
                                        && my <= plot_y1
                                    {
                                        window.paint_quad(fill(
                                            Bounds::new(
                                                point(px(plot_x0), px(my)),
                                                size(px(plot_w), px(1.0)),
                                            ),
                                            crosshair_color.opacity(0.65),
                                        ));
                                    }
                                }
                            }
                        }
                    },
                )
                .size_full(),
            )
    }
}

impl Render for ChartView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let bg = theme.background;
        let fg_muted = theme.muted_foreground;

        let Some(meta) = self.meta.clone() else {
            return div()
                .size_full()
                .bg(bg)
                .flex()
                .items_center()
                .justify_center()
                .text_xs()
                .text_color(fg_muted)
                .child("No dataset metadata loaded for chart")
                .into_any_element();
        };

        let body = if self.loading {
            div()
                .flex_1()
                .flex()
                .items_center()
                .justify_center()
                .text_xs()
                .text_color(fg_muted)
                .child("Computing chart series (Zero-Hold Handle · MinMax Downsampling)...")
                .into_any_element()
        } else if let Some(err) = &self.error {
            div()
                .flex_1()
                .flex()
                .items_center()
                .justify_center()
                .p_6()
                .text_xs()
                .text_color(theme.warning)
                .child(err.clone())
                .into_any_element()
        } else if self.data.is_none() {
            div()
                .flex_1()
                .flex()
                .items_center()
                .justify_center()
                .text_xs()
                .text_color(fg_muted)
                .child("No chartable data in selected range")
                .into_any_element()
        } else {
            self.render_chart_canvas(cx).into_any_element()
        };

        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(bg)
            .child(self.render_controls(&meta, cx))
            .child(self.render_hover_hud(cx))
            .child(body)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qpeek_core::{ColumnRole, TimestampEncoding};

    fn make_col(index: usize, name: &str, logical_type: LogicalType, ts: Option<TimestampEncoding>) -> ColumnSchema {
        ColumnSchema {
            index,
            name: name.to_string(),
            raw_type: format!("{logical_type:?}"),
            logical_type,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: ts,
            stats: None,
        }
    }

    #[core::prelude::v1::test]
    fn auto_detects_ohlcv_and_line_defaults() {
        let cols = vec![
            make_col(0, "timestamp", LogicalType::Int64, Some(TimestampEncoding::EpochMillis)),
            make_col(1, "Open", LogicalType::Float64, None),
            make_col(2, "HIGH", LogicalType::Float64, None),
            make_col(3, "low_price", LogicalType::Float64, None),
            make_col(4, "Close", LogicalType::Float64, None),
            make_col(5, "vol", LogicalType::Float64, None),
        ];

        let ohlcv = auto_detect_ohlcv(&cols);
        assert!(ohlcv.auto_matched);
        assert_eq!(ohlcv.time_col, Some(0));
        assert_eq!(ohlcv.open_col, Some(1));
        assert_eq!(ohlcv.high_col, Some(2));
        assert_eq!(ohlcv.low_col, Some(3));
        assert_eq!(ohlcv.close_col, Some(4));
        assert_eq!(ohlcv.volume_col, Some(5));

        let (x, ys) = default_line_selection(&cols);
        assert_eq!(x, Some(0));
        assert_eq!(ys[0], 4); // Close prioritized first
        assert!(!ys.contains(&0));

        // CFFEX L2 .log layout: col_1 is `time(s)`, col_27 is `time(us)` -> col_27 auto-selected as X!
        let mut c1 = make_col(1, "col_1", LogicalType::Utf8, Some(TimestampEncoding::TimeOfDayMicros));
        c1.raw_type = "time(s)".to_string();
        let c3 = make_col(3, "col_3", LogicalType::Float64, None);
        let mut c27 = make_col(27, "col_27", LogicalType::Utf8, Some(TimestampEncoding::TimeOfDayMicros));
        c27.raw_type = "time(us)".to_string();
        let (log_x, log_ys) = default_line_selection(&[c1, c3, c27]);
        assert_eq!(log_x, Some(27));
        assert_eq!(log_ys, vec![3]);
    }

    #[core::prelude::v1::test]
    fn line_bounds_handles_flat_and_nan_series() {
        let series = vec![(
            "flat".to_string(),
            vec![
                ChartPoint { x: 0.0, y: 100.0, source_row: 0 },
                ChartPoint { x: 1.0, y: f64::NAN, source_row: 1 },
                ChartPoint { x: 2.0, y: 100.0, source_row: 2 },
            ],
        )];
        let vb = compute_line_bounds(&series).expect("bounds");
        assert_eq!(vb.x_min, 0.0);
        assert_eq!(vb.x_max, 2.0);
        assert!(vb.y_min < 100.0 && vb.y_max > 100.0);
    }
}
