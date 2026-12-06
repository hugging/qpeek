use gpui_kit::component::theme::ActiveTheme as _;
use gpui_kit::*;
use qpeek_core::{
    format_timestamp_i64, ColumnRole, DatasetMeta, DisplayTimezone, TimestampEncoding,
};

fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GiB", b / GB)
    } else if b >= MB {
        format!("{:.2} MiB", b / MB)
    } else if b >= KB {
        format!("{:.1} KiB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Renders the `[Schema & Meta 结构与属性]` view for a loaded `DatasetMeta`.
pub fn render_schema_meta_view(
    meta: &DatasetMeta,
    timezone: DisplayTimezone,
    cx: &App,
) -> impl IntoElement {
    let theme = cx.theme();
    let bg = theme.background;
    let card_bg = theme.secondary;
    let border = theme.border;
    let fg = theme.foreground;
    let fg_muted = theme.muted_foreground;
    let accent = theme.primary;
    let mono_font = theme.mono_font_family.clone();

    let shape_str = format!(
        "[{}]",
        meta.raw_shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" × ")
    );
    let mtime_str = if meta.file_stamp.modified_unix_ns > 0 {
        let secs = (meta.file_stamp.modified_unix_ns / 1_000_000_000) as i64;
        format!(
            "{} ({})",
            format_timestamp_i64(secs, TimestampEncoding::EpochSec, timezone),
            timezone.label()
        )
    } else {
        "—".to_string()
    };

    let storage_text = meta
        .storage_summary
        .clone()
        .unwrap_or_else(|| format!("{} Engine", meta.address.format.label()));

    div()
        .id("schema-meta-scroll")
        .size_full()
        .bg(bg)
        .overflow_y_scroll()
        .p_4()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_4()
                .max_w(px(1200.0))
                // 1. Overview Summary Cards
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .p_3()
                        .rounded(px(6.0))
                        .bg(card_bg)
                        .border_1()
                        .border_color(border)
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_2()
                                        .child(
                                            div()
                                                .px_1p5()
                                                .py_0p5()
                                                .rounded(px(4.0))
                                                .bg(accent)
                                                .text_color(theme.primary_foreground)
                                                .text_xs()
                                                .font_weight(FontWeight::BOLD)
                                                .child(meta.address.format.label()),
                                        )
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(fg)
                                                .child(meta.address.display_title()),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(fg_muted)
                                        .child("Read-Only · 0 Handles Held"),
                                ),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_family(mono_font.clone())
                                .text_color(fg_muted)
                                .child(meta.address.file_path.display().to_string()),
                        )
                        .child(
                            div()
                                .mt_1()
                                .flex()
                                .flex_wrap()
                                .gap_4()
                                .child(metric_pill("Rows", meta.row_count.to_string(), &mono_font, fg, fg_muted))
                                .child(metric_pill("Columns", meta.col_count.to_string(), &mono_font, fg, fg_muted))
                                .child(metric_pill("Shape", shape_str, &mono_font, fg, fg_muted))
                                .child(metric_pill(
                                    "File Size",
                                    format_file_size(meta.file_stamp.size_bytes),
                                    &mono_font,
                                    fg,
                                    fg_muted,
                                ))
                                .child(metric_pill("Modified", mtime_str, &mono_font, fg, fg_muted)),
                        )
                        .child(
                            div()
                                .pt_1()
                                .border_t_1()
                                .border_color(border)
                                .text_xs()
                                .text_color(fg_muted)
                                .child(storage_text),
                        ),
                )
                // 2. Column Schema & Footer Statistics Table
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .rounded(px(6.0))
                        .border_1()
                        .border_color(border)
                        .overflow_hidden()
                        .child(
                            div()
                                .px_3()
                                .py_2()
                                .bg(card_bg)
                                .border_b_1()
                                .border_color(border)
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(fg)
                                        .child(format!(
                                            "COLUMNS & FOOTER STATISTICS ({})",
                                            meta.columns.len()
                                        )),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(fg_muted)
                                        .child("Min / Max / Null Count extracted directly from metadata"),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .px_3()
                                .py_1p5()
                                .bg(theme.table_head)
                                .border_b_1()
                                .border_color(border)
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(fg_muted)
                                .child(div().w(px(36.0)).child("#"))
                                .child(div().w(px(190.0)).child("Column"))
                                .child(div().w(px(110.0)).child("Role / Pin"))
                                .child(div().w(px(210.0)).child("Raw Type"))
                                .child(div().w(px(125.0)).child("Time Hint"))
                                .child(div().flex_1().min_w(px(120.0)).child("Min"))
                                .child(div().flex_1().min_w(px(120.0)).child("Max"))
                                .child(div().w(px(90.0)).text_right().child("Nulls")),
                        )
                        .children(meta.columns.iter().enumerate().map(|(i, col)| {
                            let row_bg = if i % 2 == 0 { bg } else { theme.table_even };
                            let role_text = match col.role {
                                ColumnRole::Index { level } => format!("Index[L{level}]"),
                                ColumnRole::Regular => {
                                    if col.frozen_by_default {
                                        "Pinned".to_string()
                                    } else {
                                        "Regular".to_string()
                                    }
                                }
                            };
                            let ts_text = col
                                .inferred_timestamp
                                .map(|t| format!("{t:?}"))
                                .unwrap_or_else(|| "—".to_string());
                            let (min_s, max_s, null_s) = match &col.stats {
                                Some(st) => (
                                    st.min_display.clone().unwrap_or_else(|| "—".to_string()),
                                    st.max_display.clone().unwrap_or_else(|| "—".to_string()),
                                    st.null_count
                                        .map(|n| n.to_string())
                                        .unwrap_or_else(|| "—".to_string()),
                                ),
                                None => ("—".to_string(), "—".to_string(), "—".to_string()),
                            };

                            div()
                                .flex()
                                .items_center()
                                .px_3()
                                .py_1p5()
                                .bg(row_bg)
                                .border_b_1()
                                .border_color(border.opacity(0.5))
                                .text_xs()
                                .child(
                                    div()
                                        .w(px(36.0))
                                        .font_family(mono_font.clone())
                                        .text_color(fg_muted)
                                        .child(col.index.to_string()),
                                )
                                .child(
                                    div()
                                        .w(px(190.0))
                                        .pr_2()
                                        .font_weight(if col.frozen_by_default {
                                            FontWeight::SEMIBOLD
                                        } else {
                                            FontWeight::NORMAL
                                        })
                                        .text_color(fg)
                                        .truncate()
                                        .child(col.name.clone()),
                                )
                                .child(
                                    div()
                                        .w(px(110.0))
                                        .text_color(if col.frozen_by_default {
                                            accent
                                        } else {
                                            fg_muted
                                        })
                                        .child(role_text),
                                )
                                .child(
                                    div()
                                        .w(px(210.0))
                                        .pr_2()
                                        .font_family(mono_font.clone())
                                        .text_color(fg_muted)
                                        .truncate()
                                        .child(col.raw_type.clone()),
                                )
                                .child(
                                    div()
                                        .w(px(125.0))
                                        .pr_2()
                                        .font_family(mono_font.clone())
                                        .text_color(fg_muted)
                                        .truncate()
                                        .child(ts_text),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w(px(120.0))
                                        .pr_2()
                                        .font_family(mono_font.clone())
                                        .text_color(fg)
                                        .truncate()
                                        .child(min_s),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w(px(120.0))
                                        .pr_2()
                                        .font_family(mono_font.clone())
                                        .text_color(fg)
                                        .truncate()
                                        .child(max_s),
                                )
                                .child(
                                    div()
                                        .w(px(90.0))
                                        .font_family(mono_font.clone())
                                        .text_right()
                                        .text_color(fg_muted)
                                        .child(null_s),
                                )
                        })),
                )
                // 3. File / Dataset Attributes & Key-Value Metadata
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .rounded(px(6.0))
                        .border_1()
                        .border_color(border)
                        .overflow_hidden()
                        .child(
                            div()
                                .px_3()
                                .py_2()
                                .bg(card_bg)
                                .border_b_1()
                                .border_color(border)
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(fg)
                                .child(format!(
                                    "ATTRIBUTES & KEY-VALUE METADATA ({})",
                                    meta.attributes.len()
                                )),
                        )
                        .child(if meta.attributes.is_empty() {
                            div()
                                .px_3()
                                .py_3()
                                .text_xs()
                                .text_color(fg_muted)
                                .child("No custom attributes or key-value metadata found.")
                                .into_any_element()
                        } else {
                            div()
                                .flex()
                                .flex_col()
                                .children(meta.attributes.iter().enumerate().map(|(i, attr)| {
                                    let row_bg = if i % 2 == 0 { bg } else { theme.table_even };
                                    div()
                                        .flex()
                                        .items_start()
                                        .gap_3()
                                        .px_3()
                                        .py_2()
                                        .bg(row_bg)
                                        .border_b_1()
                                        .border_color(border.opacity(0.5))
                                        .text_xs()
                                        .child(
                                            div()
                                                .w(px(180.0))
                                                .flex_shrink_0()
                                                .font_family(mono_font.clone())
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(fg)
                                                .child(attr.key.clone()),
                                        )
                                        .child(
                                            div()
                                                .w(px(72.0))
                                                .flex_shrink_0()
                                                .font_family(mono_font.clone())
                                                .text_color(fg_muted)
                                                .child(attr.dtype.clone()),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .font_family(mono_font.clone())
                                                .text_color(fg_muted)
                                                .child(attr.value.clone()),
                                        )
                                }))
                                .into_any_element()
                        }),
                ),
        )
}

fn metric_pill(
    label: &'static str,
    value: String,
    mono_font: &SharedString,
    fg: Hsla,
    fg_muted: Hsla,
) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_0p5()
        .child(div().text_xs().text_color(fg_muted).child(label))
        .child(
            div()
                .text_sm()
                .font_family(mono_font.clone())
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(fg)
                .child(value),
        )
}
