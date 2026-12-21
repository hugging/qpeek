use std::rc::Rc;

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::scroll::ScrollbarMode;
use gpui_kit::component::table::{DataTable, TableSelection, TableState};
use gpui_kit::component::theme::ActiveTheme as _;
use gpui_kit::component::Sizable as _;
use gpui_kit::*;
use qpeek_core::{
    CandleColorScheme, ChartDataResult, CsvDialectInfo, CsvDialectOverride, DatasetAddress,
    DatasetMeta, FileStamp, FormatOptions, Slice3DSpec, SliceRequest, TableSlice,
};

use crate::chart_view::{ChartRequestCallback, ChartView};
use crate::schema_view::{render_schema_meta_view, SchemaColumnsDelegate};
use crate::table_view::{
    PageRequestCallback, QuantTableDelegate, TableHeatmapConfig, TsvExportPlan,
    ViewportChangedCallback,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceViewTab {
    Table,
    Chart,
    SchemaMeta,
}

impl WorkspaceViewTab {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Table => "Table",
            Self::Chart => "Chart",
            Self::SchemaMeta => "Schema & Meta",
        }
    }
}

/// Callback invoked when the user changes a 3D dataset's slice axis or index.
/// Returns the newly allocated metadata request ID so stale out-of-order responses are rejected.
pub type OnSlice3DChangedCallback = Rc<dyn Fn(DatasetAddress) -> u64>;

/// One open dataset tab rendered inside the workspace `TabBar`.
pub struct DatasetTabPanel {
    address: DatasetAddress,
    is_preview: bool,
    active_view: WorkspaceViewTab,
    format_opts: FormatOptions,
    heatmap: TableHeatmapConfig,
    meta: Option<DatasetMeta>,
    expected_meta_req_id: Option<u64>,
    error: Option<String>,
    loading_meta: bool,
    externally_modified: bool,
    slice_dropdown_open: bool,
    table_state: Entity<TableState<QuantTableDelegate>>,
    schema_table_state: Entity<TableState<SchemaColumnsDelegate>>,
    chart_view: Entity<ChartView>,
    focus_handle: FocusHandle,
    on_slice_3d_changed: OnSlice3DChangedCallback,
}

impl DatasetTabPanel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        address: DatasetAddress,
        is_preview: bool,
        format_opts: FormatOptions,
        candle_scheme: CandleColorScheme,
        heatmap: TableHeatmapConfig,
        on_request_page: PageRequestCallback,
        on_viewport_changed: ViewportChangedCallback,
        on_request_chart: ChartRequestCallback,
        on_slice_3d_changed: OnSlice3DChangedCallback,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let delegate =
            QuantTableDelegate::new(address.clone(), format_opts, heatmap, on_request_page)
                .with_viewport_callback(on_viewport_changed);
        let table_state = cx.new(|cx| {
            TableState::new(delegate, window, cx)
                .cell_selectable(true)
                .row_selectable(true)
                .col_selectable(true)
                .col_resizable(true)
                .col_movable(false)
                .sortable(false)
                .loop_selection(false)
        });
        let schema_table_state = cx.new(|cx| {
            TableState::new(SchemaColumnsDelegate::new(), window, cx)
                .cell_selectable(true)
                .row_selectable(true)
                .col_selectable(false)
                .col_resizable(true)
                .col_movable(false)
                .sortable(false)
                .loop_selection(false)
        });
        let chart_view = cx.new(|cx| {
            ChartView::new(
                address.clone(),
                format_opts,
                candle_scheme,
                on_request_chart,
                window,
                cx,
            )
        });

        Self {
            address,
            is_preview,
            active_view: WorkspaceViewTab::Table,
            format_opts,
            heatmap,
            meta: None,
            expected_meta_req_id: None,
            error: None,
            loading_meta: true,
            externally_modified: false,
            slice_dropdown_open: false,
            table_state,
            schema_table_state,
            chart_view,
            focus_handle: cx.focus_handle(),
            on_slice_3d_changed,
        }
    }

    pub fn set_expected_meta_req_id(&mut self, req_id: u64) {
        self.expected_meta_req_id = Some(req_id);
    }

    pub fn accepts_meta_req_id(&self, req_id: u64) -> bool {
        self.expected_meta_req_id.map_or(true, |expected| expected == req_id)
    }

    pub fn mark_initial_page_in_flight(&mut self, cx: &mut Context<Self>) {
        self.table_state.update(cx, |table, _cx| {
            table.delegate_mut().mark_page_in_flight(0);
        });
    }

    pub fn clear_slice_in_flight(&mut self, row_offset: usize, cx: &mut Context<Self>) {
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().clear_in_flight(row_offset);
            cx.notify();
        });
    }

    pub fn update_total_rows(
        &mut self,
        total_rows: usize,
        stamp: FileStamp,
        storage_summary: Option<String>,
        cx: &mut Context<Self>,
    ) {
        if let Some(meta) = &mut self.meta {
            meta.row_count = total_rows;
            meta.file_stamp = stamp;
            if let Some(first_dim) = meta.raw_shape.first_mut() {
                *first_dim = total_rows;
            }
            if let Some(summary) = storage_summary {
                meta.storage_summary = Some(summary);
            }
        }
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().update_total_rows(total_rows);
            table.refresh(cx);
        });
        self.chart_view
            .update(cx, |chart, cx| chart.update_total_rows(total_rows, cx));
        cx.notify();
    }

    pub fn address(&self) -> &DatasetAddress {
        &self.address
    }

    pub fn is_preview(&self) -> bool {
        self.is_preview
    }

    pub fn is_externally_modified(&self) -> bool {
        self.externally_modified
    }

    pub fn active_view(&self) -> WorkspaceViewTab {
        self.active_view
    }

    pub fn meta(&self) -> Option<&DatasetMeta> {
        self.meta.as_ref()
    }

    pub fn csv_override(&self) -> CsvDialectOverride {
        self.address.csv_override.unwrap_or_default()
    }

    pub fn csv_info(&self) -> Option<CsvDialectInfo> {
        self.meta.as_ref().and_then(|m| m.csv_info)
    }

    /// Applies a manual CSV/TXT dialect override (`encoding / delimiter / has_header`) and returns
    /// the updated `DatasetAddress` so the workspace can trigger a fresh metadata + slice reload.
    pub fn set_csv_override(
        &mut self,
        override_spec: CsvDialectOverride,
        cx: &mut Context<Self>,
    ) -> DatasetAddress {
        self.address.csv_override = Some(override_spec);
        self.loading_meta = true;
        self.error = None;
        let next_addr = self.address.clone();
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().set_address(next_addr.clone());
            table.refresh(cx);
        });
        self.chart_view
            .update(cx, |chart, cx| chart.set_address(next_addr.clone(), cx));
        cx.notify();
        next_addr
    }

    pub fn pin(&mut self, cx: &mut Context<Self>) {
        if self.is_preview {
            self.is_preview = false;
            cx.notify();
        }
    }

    pub fn switch_dataset(
        &mut self,
        address: DatasetAddress,
        is_preview: bool,
        cx: &mut Context<Self>,
    ) {
        self.address = address.clone();
        self.is_preview = is_preview;
        self.meta = None;
        self.expected_meta_req_id = None;
        self.error = None;
        self.loading_meta = true;
        self.externally_modified = false;
        self.slice_dropdown_open = false;
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().set_address(address.clone());
            table.refresh(cx);
        });
        self.chart_view
            .update(cx, |chart, cx| chart.set_address(address, cx));
        cx.notify();
    }

    pub fn set_active_view(&mut self, view: WorkspaceViewTab, cx: &mut Context<Self>) {
        if self.active_view != view {
            self.active_view = view;
            if view == WorkspaceViewTab::Chart {
                self.chart_view.update(cx, |chart, cx| chart.ensure_loaded(cx));
            }
            cx.notify();
        }
    }

    pub fn set_format_opts(&mut self, opts: FormatOptions, cx: &mut Context<Self>) {
        self.format_opts = opts;
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().set_format_opts(opts);
            cx.notify();
        });
        self.chart_view
            .update(cx, |chart, cx| chart.set_format_opts(opts, cx));
        cx.notify();
    }

    pub fn set_candle_scheme(&mut self, scheme: CandleColorScheme, cx: &mut Context<Self>) {
        self.heatmap.candle_scheme = scheme;
        let heatmap = self.heatmap;
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().set_heatmap_config(heatmap);
            cx.notify();
        });
        self.chart_view
            .update(cx, |chart, cx| chart.set_candle_scheme(scheme, cx));
        cx.notify();
    }

    pub fn set_heatmap_config(&mut self, heatmap: TableHeatmapConfig, cx: &mut Context<Self>) {
        self.heatmap = heatmap;
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().set_heatmap_config(heatmap);
            cx.notify();
        });
        cx.notify();
    }

    pub fn apply_meta(&mut self, meta: DatasetMeta, cx: &mut Context<Self>) {
        if meta.address.file_path != self.address.file_path
            || meta.address.internal_path != self.address.internal_path
        {
            return;
        }
        self.address = meta.address.clone();
        self.loading_meta = false;
        self.error = None;
        self.externally_modified = false;
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().apply_meta(&meta);
            table.refresh(cx);
        });
        self.schema_table_state.update(cx, |table, cx| {
            table.delegate_mut().set_columns(&meta.columns);
            table.refresh(cx);
        });
        let chart_visible = self.active_view == WorkspaceViewTab::Chart;
        let meta_for_chart = meta.clone();
        self.chart_view.update(cx, |chart, cx| {
            chart.apply_meta(meta_for_chart, chart_visible, cx);
        });
        self.meta = Some(meta);
        cx.notify();
    }

    pub fn set_slice_3d(&mut self, fixed_axis: usize, fixed_index: usize, cx: &mut Context<Self>) {
        let Some(meta) = &self.meta else {
            return;
        };
        if meta.raw_shape.len() != 3 {
            return;
        }
        let axis = fixed_axis.min(2);
        let axis_len = meta.raw_shape[axis];
        let clamped_idx = if axis_len == 0 {
            0
        } else {
            fixed_index.min(axis_len - 1)
        };
        let next_spec = Slice3DSpec {
            fixed_axis: axis,
            fixed_index: clamped_idx,
            axis_len,
        };
        if self.address.slice_3d == Some(next_spec) {
            self.slice_dropdown_open = false;
            cx.notify();
            return;
        }

        self.address.slice_3d = Some(next_spec);
        self.slice_dropdown_open = false;
        self.loading_meta = true;
        let next_addr = self.address.clone();
        self.table_state.update(cx, |table, cx| {
            let delegate = table.delegate_mut();
            delegate.set_address(next_addr.clone());
            delegate.mark_page_in_flight(0);
            table.refresh(cx);
        });
        self.chart_view
            .update(cx, |chart, cx| chart.set_slice_3d_address(next_addr.clone(), cx));
        let meta_req_id = (self.on_slice_3d_changed)(next_addr);
        self.expected_meta_req_id = Some(meta_req_id);
        cx.notify();
    }

    fn render_3d_slice_bar(&self, meta: &DatasetMeta, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let border = theme.border;
        let bar_bg = theme.secondary;
        let fg = theme.foreground;
        let fg_muted = theme.muted_foreground;
        let mono_font = theme.mono_font_family.clone();

        let shape = &meta.raw_shape;
        let spec = self.address.slice_3d.unwrap_or(Slice3DSpec {
            fixed_axis: 0,
            fixed_index: 0,
            axis_len: shape[0],
        });
        let cur_axis = spec.fixed_axis;
        let cur_idx = spec.fixed_index;
        let max_idx = spec.axis_len.saturating_sub(1);

        // Build quick-select index options (every index when <= 120, otherwise 60 evenly spaced stops)
        let dropdown_indices: Vec<usize> = if spec.axis_len <= 120 {
            (0..spec.axis_len).collect()
        } else {
            let mut idxs = Vec::with_capacity(64);
            let step = (spec.axis_len / 60).max(1);
            let mut v = 0usize;
            while v < spec.axis_len {
                idxs.push(v);
                v += step;
            }
            if idxs.last() != Some(&max_idx) {
                idxs.push(max_idx);
            }
            if !idxs.contains(&cur_idx) {
                idxs.push(cur_idx);
                idxs.sort_unstable();
            }
            idxs
        };

        div()
            .flex()
            .flex_col()
            .bg(bar_bg)
            .border_b_1()
            .border_color(border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .h(px(34.0))
                    .px_3()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .child(
                                div()
                                    .px_1p5()
                                    .py_0p5()
                                    .rounded(px(4.0))
                                    .bg(theme.primary.opacity(0.18))
                                    .text_color(theme.primary)
                                    .font_family(mono_font.clone())
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .child(format!("3D [{}×{}×{}]", shape[0], shape[1], shape[2])),
                            )
                            .child(div().text_xs().text_color(fg_muted).child("Slice Axis:"))
                            .children((0..3usize).map(|axis| {
                                let label = format!("Axis {axis} ({})", shape[axis]);
                                let btn = Button::new(("slice-axis", axis)).xsmall().label(label);
                                let btn = if cur_axis == axis {
                                    btn.primary()
                                } else {
                                    btn.ghost()
                                };
                                btn.on_click(cx.listener(move |this, _, _, cx| {
                                    this.set_slice_3d(axis, 0, cx);
                                }))
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(
                                Button::new("slice-first")
                                    .xsmall()
                                    .ghost()
                                    .label("|<")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_slice_3d(cur_axis, 0, cx);
                                    })),
                            )
                            .child(
                                Button::new("slice-prev-10")
                                    .xsmall()
                                    .ghost()
                                    .label("-10")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_slice_3d(cur_axis, cur_idx.saturating_sub(10), cx);
                                    })),
                            )
                            .child(
                                Button::new("slice-prev")
                                    .xsmall()
                                    .outline()
                                    .label("◀")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_slice_3d(cur_axis, cur_idx.saturating_sub(1), cx);
                                    })),
                            )
                            .child(
                                Button::new("slice-dropdown-toggle")
                                    .xsmall()
                                    .outline()
                                    .label(format!(
                                        "Index {cur_idx} / {max_idx} {}",
                                        if self.slice_dropdown_open { "▴" } else { "▾" }
                                    ))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.slice_dropdown_open = !this.slice_dropdown_open;
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("slice-next")
                                    .xsmall()
                                    .outline()
                                    .label("▶")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_slice_3d(
                                            cur_axis,
                                            (cur_idx + 1).min(max_idx),
                                            cx,
                                        );
                                    })),
                            )
                            .child(
                                Button::new("slice-next-10")
                                    .xsmall()
                                    .ghost()
                                    .label("+10")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_slice_3d(
                                            cur_axis,
                                            (cur_idx + 10).min(max_idx),
                                            cx,
                                        );
                                    })),
                            )
                            .child(
                                Button::new("slice-last")
                                    .xsmall()
                                    .ghost()
                                    .label(">|")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_slice_3d(cur_axis, max_idx, cx);
                                    })),
                            ),
                    ),
            )
            .child(if self.slice_dropdown_open {
                div()
                    .id("slice-3d-index-list")
                    .max_h(px(140.0))
                    .overflow_y_scroll()
                    .px_3()
                    .py_2()
                    .border_t_1()
                    .border_color(border)
                    .bg(theme.background)
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .children(dropdown_indices.into_iter().map(|idx| {
                        let selected = idx == cur_idx;
                        let btn = Button::new(("slice-pick", idx))
                            .xsmall()
                            .label(idx.to_string());
                        let btn = if selected { btn.primary() } else { btn.outline() };
                        btn.on_click(cx.listener(move |this, _, _, cx| {
                            this.set_slice_3d(cur_axis, idx, cx);
                        }))
                    }))
                    .into_any_element()
            } else {
                div().text_color(fg).into_any_element()
            })
    }

    pub fn apply_error(&mut self, err: String, cx: &mut Context<Self>) {
        self.loading_meta = false;
        self.error = Some(err);
        cx.notify();
    }

    pub fn ingest_slice(&mut self, slice: TableSlice, cx: &mut Context<Self>) {
        if slice.address != self.address {
            return;
        }
        self.table_state.update(cx, |table, cx| {
            let widths_updated = table.delegate_mut().ingest_slice(slice);
            if widths_updated {
                table.refresh(cx);
            } else {
                cx.notify();
            }
        });
    }

    pub fn ingest_chart_result(
        &mut self,
        result: Result<ChartDataResult, String>,
        cx: &mut Context<Self>,
    ) {
        self.chart_view
            .update(cx, |chart, cx| chart.ingest_chart_result(result, cx));
    }

    pub fn set_externally_modified(&mut self, modified: bool, cx: &mut Context<Self>) {
        if self.externally_modified != modified {
            self.externally_modified = modified;
            cx.notify();
        }
    }

    pub fn prepare_hot_reload(&mut self, cx: &mut Context<Self>) {
        self.loading_meta = true;
        self.error = None;
        self.externally_modified = false;
        self.table_state.update(cx, |table, cx| {
            table.delegate_mut().clear_cache_for_reload();
            cx.notify();
        });
        self.chart_view
            .update(cx, |chart, cx| chart.prepare_hot_reload(cx));
        cx.notify();
    }

    pub fn jump_to_row(&mut self, row: usize, cx: &mut Context<Self>) {
        let total = self.meta.as_ref().map_or(0, |m| m.row_count);
        if total == 0 {
            return;
        }
        let target = row.min(total - 1);
        self.active_view = WorkspaceViewTab::Table;
        self.table_state.update(cx, |table, cx| {
            table.set_selected_row(target, cx);
            table.scroll_to_row(target, cx);
            let start = target.saturating_sub(16);
            let end = (target + 64).min(total);
            table.delegate_mut().ensure_pages_for_range(start..end);
        });
        cx.notify();
    }

    pub fn plan_selection_tsv(&self, cx: &App) -> Option<TsvExportPlan> {
        let table = self.table_state.read(cx);
        let sel = table.selection();
        table.delegate().plan_selection_tsv(sel)
    }

    pub fn navigate_rows(&mut self, delta: isize, cx: &mut Context<Self>) {
        let total = self.meta.as_ref().map_or(0, |m| m.row_count);
        if total == 0 {
            return;
        }
        self.table_state.update(cx, |table, cx| {
            let current = match table.selection() {
                TableSelection::Row(r) | TableSelection::Cell(r, _) => r,
                _ => table.delegate().last_visible_rows.start,
            };
            let target = (current as isize + delta).clamp(0, (total - 1) as isize) as usize;
            table.set_selected_row(target, cx);
            table.scroll_to_row(target, cx);
            let end = (target + 64).min(total);
            table.delegate_mut().ensure_pages_for_range(target..end);
        });
    }
}

impl Focusable for DatasetTabPanel {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for DatasetTabPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let bg = theme.background;
        let fg_muted = theme.muted_foreground;

        if let Some(err) = &self.error {
            return div()
                .size_full()
                .bg(bg)
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .p_6()
                .gap_2()
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.danger)
                        .child("Failed to load dataset"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(fg_muted)
                        .max_w(px(560.0))
                        .child(err.clone()),
                )
                .into_any_element();
        }

        if self.loading_meta && self.meta.is_none() {
            return div()
                .size_full()
                .bg(bg)
                .flex()
                .items_center()
                .justify_center()
                .text_xs()
                .text_color(fg_muted)
                .child(format!("Loading '{}' (Zero-Hold Handle)...", self.address.display_title()))
                .into_any_element();
        }

        match self.active_view {
            WorkspaceViewTab::Table => {
                let slice_bar = self
                    .meta
                    .as_ref()
                    .filter(|m| m.raw_shape.len() == 3)
                    .map(|m| self.render_3d_slice_bar(m, cx).into_any_element());

                let mut root = div().flex().flex_col().size_full().bg(bg);
                if let Some(bar) = slice_bar {
                    root = root.child(bar);
                }
                root.child(
                    div().flex_1().overflow_hidden().child(
                        DataTable::new(&self.table_state)
                            .stripe(true)
                            .bordered(true)
                            .fixed_cols_border(true)
                            .scrollbar_visible(true, true)
                            .scrollbar_mode(ScrollbarMode::Always)
                            .small(),
                    ),
                )
                .into_any_element()
            }

            WorkspaceViewTab::SchemaMeta => {
                if let Some(meta) = &self.meta {
                    render_schema_meta_view(
                        meta,
                        self.format_opts.timezone,
                        &self.schema_table_state,
                        cx,
                    )
                    .into_any_element()
                } else {
                    div()
                        .size_full()
                        .bg(bg)
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .text_color(fg_muted)
                        .child("No metadata loaded")
                        .into_any_element()
                }
            }

            WorkspaceViewTab::Chart => {
                let slice_bar = self
                    .meta
                    .as_ref()
                    .filter(|m| m.raw_shape.len() == 3)
                    .map(|m| self.render_3d_slice_bar(m, cx).into_any_element());

                let mut root = div().flex().flex_col().size_full().bg(bg);
                if let Some(bar) = slice_bar {
                    root = root.child(bar);
                }
                root.child(div().flex_1().overflow_hidden().child(self.chart_view.clone()))
                    .into_any_element()
            }
        }
    }
}

/// Helper to create a `PageRequestCallback` dispatching to a shared request sender.
pub fn make_page_request_callback(
    dispatch: impl Fn(SliceRequest) + 'static,
) -> PageRequestCallback {
    Rc::new(dispatch)
}
