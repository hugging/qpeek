use std::collections::HashSet;
use std::path::PathBuf;

use qpeek_core::{
    ColumnSchema, DatasetAddress, DatasetMeta, LogicalType, TreeNode, TreeNodeKind,
};

use crate::hybrid_tree::openable_address_for_node;

/// Searchable dataset/file entry presented in the `Ctrl+P` Quick Switcher.
#[derive(Debug, Clone)]
pub struct QuickSearchItem {
    pub title: String,
    pub subtitle: String,
    pub badge: String,
    pub address: DatasetAddress,
    pub is_open: bool,
    title_lower: String,
    combined_lower: String,
}

impl QuickSearchItem {
    pub fn new(
        title: String,
        subtitle: String,
        badge: String,
        address: DatasetAddress,
        is_open: bool,
    ) -> Self {
        let title_lower = title.to_ascii_lowercase();
        let mut combined_lower = String::with_capacity(title_lower.len() + 1 + subtitle.len());
        combined_lower.push_str(&title_lower);
        combined_lower.push(' ');
        for ch in subtitle.chars() {
            combined_lower.push(ch.to_ascii_lowercase());
        }
        Self {
            title,
            subtitle,
            badge,
            address,
            is_open,
            title_lower,
            combined_lower,
        }
    }
}

/// Collects all openable files/datasets from the left workspace tree and currently open tabs.
pub fn collect_searchable_items(
    roots: &[TreeNode],
    open_addresses: &[DatasetAddress],
) -> Vec<QuickSearchItem> {
    let open_set: HashSet<(PathBuf, String)> = open_addresses
        .iter()
        .map(|a| (a.file_path.clone(), a.internal_path.clone()))
        .collect();
    let mut seen: HashSet<(PathBuf, String)> = HashSet::new();
    let mut items = Vec::new();

    // Prioritize already-open tabs first
    for addr in open_addresses {
        let key = (addr.file_path.clone(), addr.internal_path.clone());
        if seen.insert(key) {
            items.push(QuickSearchItem::new(
                addr.display_title(),
                addr.file_path.display().to_string(),
                format!("OPEN · {}", addr.format.short_badge()),
                addr.clone(),
                true,
            ));
        }
    }

    fn walk(
        nodes: &[TreeNode],
        open_set: &HashSet<(PathBuf, String)>,
        seen: &mut HashSet<(PathBuf, String)>,
        out: &mut Vec<QuickSearchItem>,
    ) {
        for node in nodes {
            if let Some(addr) = openable_address_for_node(&node.kind) {
                let key = (addr.file_path.clone(), addr.internal_path.clone());
                if seen.insert(key.clone()) {
                    let badge = node
                        .badge
                        .clone()
                        .unwrap_or_else(|| addr.format.short_badge().to_string());
                    out.push(QuickSearchItem::new(
                        addr.display_title(),
                        addr.file_path.display().to_string(),
                        badge,
                        addr,
                        open_set.contains(&key),
                    ));
                }
            } else if let TreeNodeKind::File { path, detected, .. } = &node.kind {
                // Include HDF5 files even before expansion so Ctrl+P finds them immediately
                let addr = DatasetAddress::new(path, detected.format, "/");
                let key = (addr.file_path.clone(), addr.internal_path.clone());
                if seen.insert(key.clone()) {
                    out.push(QuickSearchItem::new(
                        node.name.clone(),
                        path.display().to_string(),
                        detected.format.short_badge().to_string(),
                        addr,
                        open_set.contains(&key),
                    ));
                }
            }
            if let Some(children) = node.children.as_deref() {
                walk(children, open_set, seen, out);
            }
        }
    }

    walk(roots, &open_set, &mut seen, &mut items);
    items
}

#[inline]
fn fuzzy_score_lower_tokens(h: &str, tokens: &[&str]) -> Option<i32> {
    if tokens.is_empty() {
        return Some(0);
    }
    let mut total_score = 0i32;

    for &token in tokens {
        if let Some(pos) = h.find(token) {
            let boundary_bonus = if pos == 0
                || matches!(
                    h.as_bytes().get(pos.saturating_sub(1)),
                    Some(b'/' | b'\\' | b'_' | b'-' | b'.' | b':' | b' ')
                ) {
                40
            } else {
                0
            };
            total_score += 120 + boundary_bonus - (pos as i32).min(80);
            continue;
        }

        let mut h_chars = h.char_indices();
        let mut prev_pos: Option<usize> = None;
        let mut token_score = 0i32;

        for qc in token.chars() {
            let mut matched_pos = None;
            for (idx, hc) in h_chars.by_ref() {
                if hc == qc {
                    matched_pos = Some(idx);
                    break;
                }
            }
            let pos = matched_pos?;
            if prev_pos.is_some_and(|p| p + 1 == pos) {
                token_score += 12;
            } else {
                token_score += 4;
            }
            prev_pos = Some(pos);
        }
        total_score += token_score;
    }

    Some(total_score)
}

/// Filters and ranks `QuickSearchItem`s for `Ctrl+P` with zero per-item heap allocations.
pub fn filter_quick_items(
    items: &[QuickSearchItem],
    query: &str,
    limit: usize,
) -> Vec<QuickSearchItem> {
    if limit == 0 || items.is_empty() {
        return Vec::new();
    }
    let q = query.trim().to_ascii_lowercase();
    let tokens: Vec<&str> = q.split_whitespace().collect();
    if tokens.is_empty() {
        // Empty query: fast-path open tabs first, then leading items without full 10k sort
        let mut head: Vec<QuickSearchItem> = Vec::with_capacity(limit);
        for item in items.iter().filter(|i| i.is_open) {
            head.push(item.clone());
            if head.len() >= limit {
                return head;
            }
        }
        for item in items.iter().filter(|i| !i.is_open) {
            head.push(item.clone());
            if head.len() >= limit {
                break;
            }
        }
        return head;
    }

    let mut scored: Vec<(i32, &QuickSearchItem)> = items
        .iter()
        .filter_map(|item| {
            let mut score = fuzzy_score_lower_tokens(&item.combined_lower, &tokens)?;
            if item.is_open {
                score += 25;
            }
            if let Some(title_score) = fuzzy_score_lower_tokens(&item.title_lower, &tokens) {
                score += title_score / 2;
            }
            Some((score, item))
        })
        .collect();

    if scored.len() > limit {
        scored.select_nth_unstable_by(limit, |a, b| {
            b.0.cmp(&a.0).then_with(|| a.1.title.cmp(&b.1.title))
        });
        scored.truncate(limit);
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.title.cmp(&b.1.title)));
    scored.into_iter().map(|(_, item)| item.clone()).collect()
}

/// Parsed intent for `Ctrl+G` ("Go to Row or Timestamp").
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JumpTarget {
    Row(usize),
    TimeQuery(String),
}

/// Parses user input from `Ctrl+G` into either a direct row index or a timestamp search query.
pub fn parse_jump_query(input: &str, total_rows: usize, has_time_col: bool) -> Option<JumpTarget> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }

    let cleaned = trimmed
        .trim_start_matches('#')
        .trim_start_matches(':')
        .trim();

    // Pure integer? Check whether it's a calendar/epoch timestamp (e.g. `20261204`) vs row index.
    let digits_only = cleaned.replace([',', '_'], "");
    if !digits_only.is_empty() && digits_only.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(num) = digits_only.parse::<usize>() {
            let digit_len = digits_only.len();
            let looks_like_timestamp_digits =
                matches!(digit_len, 8 | 10 | 12 | 13 | 14 | 16 | 17 | 19) && num >= 19_000_000;
            if has_time_col && looks_like_timestamp_digits && num >= total_rows {
                return Some(JumpTarget::TimeQuery(digits_only));
            }
            let clamped = if total_rows == 0 {
                0
            } else {
                num.min(total_rows - 1)
            };
            return Some(JumpTarget::Row(clamped));
        }
    }

    Some(JumpTarget::TimeQuery(trimmed.to_string()))
}

/// Finds the primary timestamp column in `meta` (for `Ctrl+G` jump-by-time).
pub fn find_primary_time_column(meta: &DatasetMeta) -> Option<(usize, ColumnSchema)> {
    // 1. Prefer full datetime or sub-second inferred timestamp columns (e.g. `col_27` `time(us)`)
    if let Some(col) = meta.columns.iter().find(|c| {
        matches!(
            c.logical_type,
            LogicalType::TimestampNs { .. } | LogicalType::Date32
        ) || matches!(
            c.inferred_timestamp,
            Some(ts) if ts != qpeek_core::TimestampEncoding::TimeOfDayMicros
        ) || (c.inferred_timestamp == Some(qpeek_core::TimestampEncoding::TimeOfDayMicros)
            && (c.raw_type.contains("us") || c.raw_type.contains("ms")))
    }) {
        return Some((col.index, col.clone()));
    }
    // 2. Any remaining inferred timestamp (e.g. second-level `time(s)`)
    if let Some(col) = meta.columns.iter().find(|c| c.inferred_timestamp.is_some()) {
        return Some((col.index, col.clone()));
    }
    // 3. Fallback: column name hint (e.g. string ISO timestamp column)
    meta.columns
        .iter()
        .find(|c| {
            let l = c.name.to_ascii_lowercase();
            l.contains("time") || l.contains("date") || l == "ts" || l.ends_with("_ts")
        })
        .map(|c| (c.index, c.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qpeek_core::FileFormat;

    #[core::prelude::v1::test]
    fn fuzzy_search_ranks_exact_and_subsequence_matches() {
        let items = vec![
            QuickSearchItem::new(
                "quotes.h5:/ticks/btcusdt".to_string(),
                "D:/data/quotes.h5".to_string(),
                "H5".to_string(),
                DatasetAddress::new("D:/data/quotes.h5", FileFormat::Hdf5, "/ticks/btcusdt"),
                false,
            ),
            QuickSearchItem::new(
                "bars_eth.parquet".to_string(),
                "D:/data/bars_eth.parquet".to_string(),
                "PQ".to_string(),
                DatasetAddress::new("D:/data/bars_eth.parquet", FileFormat::Parquet, "/"),
                false,
            ),
        ];

        let res = filter_quick_items(&items, "btc tick", 10);
        assert_eq!(res.len(), 1);
        assert!(res[0].title.contains("btcusdt"));

        let res_sub = filter_quick_items(&items, "bepq", 10);
        assert_eq!(res_sub.len(), 1);
        assert_eq!(res_sub[0].title, "bars_eth.parquet");
    }

    #[core::prelude::v1::test]
    fn parse_jump_query_distinguishes_rows_and_timestamps() {
        assert_eq!(
            parse_jump_query("#1,250", 50_000, true),
            Some(JumpTarget::Row(1250))
        );
        assert_eq!(
            parse_jump_query("999999", 50_000, true),
            Some(JumpTarget::Row(49_999))
        );
        assert_eq!(
            parse_jump_query("20261204", 50_000, true),
            Some(JumpTarget::TimeQuery("20261204".to_string()))
        );
        assert_eq!(
            parse_jump_query("2026-12-04 14:59", 50_000, true),
            Some(JumpTarget::TimeQuery("2026-12-04 14:59".to_string()))
        );
    }
}
