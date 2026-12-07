use qpeek_core::{
    decode_bytes_utf8_or_gbk, format_timestamp_i64, ColumnData, ColumnRole, ColumnSchema,
    DisplayTimezone, LogicalType, QpeekError, QpeekResult, TimestampEncoding,
};

use crate::header::{DsbBlockKind, DsbHeader};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldValueKind {
    U32,
    I32,
    U64,
    I64,
    F64,
    FixedStr(usize),
    CharFlag,
    QueueU32 { qsize_offset: usize, max_items: usize },
    QueueF64 { qsize_offset: usize, max_items: usize },
    HexBytes(usize),
}

#[derive(Debug, Clone)]
pub struct DsbFieldSpec {
    pub name: String,
    pub raw_type: &'static str,
    pub offset: usize,
    pub kind: FieldValueKind,
    pub logical_type: LogicalType,
    pub frozen_by_default: bool,
    pub inferred_timestamp: Option<TimestampEncoding>,
}

#[derive(Debug, Clone)]
pub struct DsbRecordLayout {
    pub struct_name: &'static str,
    pub resolved_kind: DsbBlockKind,
    pub stride: usize,
    pub fields: Vec<DsbFieldSpec>,
}

impl DsbRecordLayout {
    pub fn schemas(&self) -> Vec<ColumnSchema> {
        self.fields
            .iter()
            .enumerate()
            .map(|(idx, f)| ColumnSchema {
                index: idx,
                name: f.name.clone(),
                raw_type: f.raw_type.to_string(),
                logical_type: f.logical_type.clone(),
                role: ColumnRole::Regular,
                nullable: false,
                frozen_by_default: f.frozen_by_default,
                inferred_timestamp: f.inferred_timestamp,
                stats: None,
            })
            .collect()
    }
}

/// Resolves the exact fixed-width binary struct layout for a `.dsb` / `.dmb` payload
/// by combining header hints with **multi-row calendar date / time / symbol plausibility validation**
/// across up to 32 sampled records.
pub fn resolve_record_layout(
    header: &DsbHeader,
    sample_payload: &[u8],
    total_bytes: usize,
) -> QpeekResult<DsbRecordLayout> {
    let kind = header.kind;
    let version = header.version;
    let is_daily = kind == DsbBlockKind::HisDay;
    let prefer_old = matches!(version, 1 | 2);

    if total_bytes == 0 {
        return Ok(if kind.is_rt_cache() {
            build_rt_cache_516_layout()
        } else if kind.is_tick() {
            if prefer_old {
                build_tick_402_old_layout(kind)
            } else {
                build_tick_512_layout(kind)
            }
        } else {
            build_kline_layout(is_daily, kind)
        });
    }

    // 1. Build ordered primary candidates according to `header.kind` & `header.version`
    let mut primary: Vec<DsbRecordLayout> = Vec::new();
    if kind.is_rt_cache() {
        // `cache.dmb` (`type = 4`): header often says `version = 1`, yet inner tick is ALWAYS 512B V2 (`516B` total)!
        primary.push(build_rt_cache_516_layout());
        primary.push(build_tick_512_layout(DsbBlockKind::RtTicks));
    } else if kind.is_kline() {
        if prefer_old {
            primary.push(build_kline_old_68_layout(is_daily, kind));
            primary.push(build_kline_old_60_layout(is_daily, kind));
            primary.push(build_kline_layout(is_daily, kind));
        } else {
            primary.push(build_kline_layout(is_daily, kind));
            primary.push(build_kline_old_68_layout(is_daily, kind));
            primary.push(build_kline_old_60_layout(is_daily, kind));
        }
    } else if kind.is_tick() {
        if prefer_old {
            primary.push(build_tick_402_old_layout(kind));
            primary.push(build_tick_512_layout(kind));
        } else {
            primary.push(build_tick_512_layout(kind));
            primary.push(build_tick_402_old_layout(kind));
        }
        primary.push(build_tick_432_layout(kind));
        primary.push(build_tick_384_layout(kind));
    } else if kind.is_order_detail() {
        primary.push(build_orddtl_layout(104, kind));
        primary.push(build_orddtl_layout(96, kind));
    } else if kind.is_transaction() {
        primary.push(build_trans_layout(112, kind));
        primary.push(build_trans_layout(104, kind));
    } else if kind.is_order_queue() {
        primary.push(build_ordque_f64_layout(kind));
        primary.push(build_ordque_u32_layout(kind));
    }

    // 2. Evaluate primary candidates with multi-row date/time/symbol plausibility first
    if let Some(matched) = pick_best_plausible_layout(
        &primary,
        sample_payload,
        total_bytes,
        header.rt_record_count,
        true,
    ) {
        return Ok(matched);
    }

    // 3. Cross-family multi-row self-healing: handles `BlockType` differences across WonderTrader
    //    forks/versions (e.g. `24 = BT_HIS_Ticks` vs legacy `24 = OrderQueue`, or custom `raw_type`).
    let rt = kind.is_realtime();
    let tick_kind = if rt {
        DsbBlockKind::RtTicks
    } else {
        DsbBlockKind::HisTicks
    };
    let bar_kind = if rt {
        DsbBlockKind::RtMinute1
    } else {
        DsbBlockKind::HisMinute1
    };
    let oq_kind = if rt {
        DsbBlockKind::RtOrderQueue
    } else {
        DsbBlockKind::HisOrderQueue
    };
    let od_kind = if rt {
        DsbBlockKind::RtOrderDetail
    } else {
        DsbBlockKind::HisOrderDetail
    };
    let tr_kind = if rt {
        DsbBlockKind::RtTransaction
    } else {
        DsbBlockKind::HisTransaction
    };

    let all_candidates = [
        build_tick_512_layout(tick_kind),
        build_tick_402_old_layout(tick_kind),
        build_rt_cache_516_layout(),
        build_kline_layout(is_daily, bar_kind),
        build_kline_old_68_layout(is_daily, bar_kind),
        build_kline_old_60_layout(is_daily, bar_kind),
        build_ordque_f64_layout(oq_kind),
        build_ordque_u32_layout(oq_kind),
        build_trans_layout(112, tr_kind),
        build_trans_layout(104, tr_kind),
        build_orddtl_layout(104, od_kind),
        build_orddtl_layout(96, od_kind),
        build_tick_432_layout(tick_kind),
        build_tick_384_layout(tick_kind),
    ];

    if let Some(matched) = pick_best_plausible_layout(
        &all_candidates,
        sample_payload,
        total_bytes,
        header.rt_record_count,
        true,
    ) {
        return Ok(matched);
    }

    // 4. If all records are zero-initialized (e.g. freshly pre-allocated empty `.dmb`), fall back to stride match on primary
    if let Some(matched) = pick_best_plausible_layout(
        &primary,
        sample_payload,
        total_bytes,
        header.rt_record_count,
        false,
    ) {
        return Ok(matched);
    }

    if kind.is_kline() {
        return Err(QpeekError::engine(
            "dsb",
            format!(
                "invalid K-line payload length ({total_bytes} bytes does not match 88B WTSBarStruct or 68B/60B WTSBarStructOld)"
            ),
        ));
    }

    // 5. Generic fixed-chunk hex fallback so even custom/proprietary DSB blocks can be inspected safely
    let fallback_stride = [512usize, 402, 256, 128, 88, 64, 32, 16]
        .into_iter()
        .find(|&s| total_bytes % s == 0)
        .unwrap_or(total_bytes.min(64).max(1));

    Ok(DsbRecordLayout {
        struct_name: "RawBinaryBlock",
        resolved_kind: kind,
        stride: fallback_stride,
        fields: vec![DsbFieldSpec {
            name: "raw_hex".to_string(),
            raw_type: "bytes",
            offset: 0,
            kind: FieldValueKind::HexBytes(fallback_stride),
            logical_type: LogicalType::Utf8,
            frozen_by_default: false,
            inferred_timestamp: None,
        }],
    })
}

/// Evaluates candidate layouts across up to **32 rows** (both head rows and evenly spaced rows across
/// `sample_payload`), verifying calendar dates (`YYYYMMDD`), intraday/bar times, ASCII symbols, and prices.
fn pick_best_plausible_layout(
    candidates: &[DsbRecordLayout],
    sample_payload: &[u8],
    total_bytes: usize,
    rt_record_count: Option<usize>,
    require_valid_dates: bool,
) -> Option<DsbRecordLayout> {
    let mut best: Option<(i64, usize, &DsbRecordLayout)> = None;

    for (priority_idx, cand) in candidates.iter().enumerate() {
        if cand.stride == 0 || total_bytes % cand.stride != 0 {
            continue;
        }
        let capacity_rows = total_bytes / cand.stride;
        if let Some(rt_n) = rt_record_count {
            if rt_n > capacity_rows {
                continue;
            }
        }

        if !require_valid_dates {
            return Some(cand.clone());
        }

        if let Some(score) =
            score_layout_multi_row(cand, sample_payload, rt_record_count)
        {
            // Priority bonus preserves declared version preference when two layouts tie
            let total_score = score * 100 - (priority_idx as i64);
            match best {
                None => best = Some((total_score, priority_idx, cand)),
                Some((best_score, _, _)) if total_score > best_score => {
                    best = Some((total_score, priority_idx, cand));
                }
                _ => {}
            }
        }
    }

    best.map(|(_, _, c)| c.clone())
}

/// Inspects up to 32 records from `sample_payload` and returns a plausibility score `0..=1000`
/// (`None` if sampled records fail calendar date / intraday time / symbol checks).
fn score_layout_multi_row(
    layout: &DsbRecordLayout,
    sample_payload: &[u8],
    rt_record_count: Option<usize>,
) -> Option<i64> {
    let avail_rows = sample_payload.len() / layout.stride;
    let max_active = rt_record_count.unwrap_or(avail_rows).min(avail_rows);
    if max_active == 0 {
        return None;
    }

    // Collect up to 32 distinct row indices: first 16 contiguous rows + up to 16 strided rows
    let mut row_indices: Vec<usize> = (0..max_active.min(16)).collect();
    if max_active > 16 {
        let extra = (max_active - 16).min(16);
        let span = max_active - 16;
        for k in 0..extra {
            let r = 16 + ((k + 1) * span / (extra + 1)).min(span - 1);
            if !row_indices.contains(&r) {
                row_indices.push(r);
            }
        }
    }

    let mut non_zero_rows = 0usize;
    let mut valid_rows = 0usize;
    let mut clean_price_rows = 0usize;
    let mut prev_primary_date: Option<u32> = None;
    let mut consistent_date_transitions = 0usize;

    for r in row_indices {
        let rec = &sample_payload[r * layout.stride..(r + 1) * layout.stride];
        if rec.iter().all(|&b| b == 0) {
            continue;
        }
        non_zero_rows += 1;

        if !record_passes_plausibility(layout, rec, &mut prev_primary_date, &mut consistent_date_transitions) {
            continue;
        }
        valid_rows += 1;
        if record_has_reasonable_price(layout, rec) {
            clean_price_rows += 1;
        }
    }

    if non_zero_rows == 0 {
        return None;
    }

    // Require >= 80% of sampled non-zero rows (and at least 1 row) to pass strict date+time+symbol checks!
    if valid_rows == 0 || valid_rows * 5 < non_zero_rows * 4 {
        return None;
    }

    let valid_permille = (valid_rows * 800 / non_zero_rows) as i64;
    let price_bonus = (clean_price_rows * 150 / non_zero_rows) as i64;
    let consistency_bonus = if non_zero_rows > 1 {
        (consistent_date_transitions * 50 / (non_zero_rows - 1)) as i64
    } else {
        40
    };

    Some(valid_permille + price_bonus + consistency_bonus)
}

fn record_passes_plausibility(
    layout: &DsbRecordLayout,
    rec: &[u8],
    prev_primary_date: &mut Option<u32>,
    consistent_transitions: &mut usize,
) -> bool {
    let mut valid_date_count = 0usize;
    let mut first_valid_date: Option<u32> = None;

    for f in &layout.fields {
        // 1. Validate all `CalendarDate8` columns (`trading_date`, `action_date`, `date`, `cache_date`)
        if f.inferred_timestamp == Some(TimestampEncoding::CalendarDate8)
            && f.kind == FieldValueKind::U32
            && f.offset + 4 <= rec.len()
        {
            let d = read_u32_le(rec, f.offset);
            if d != 0 {
                if !is_valid_yyyymmdd(d) {
                    return false;
                }
                valid_date_count += 1;
                if first_valid_date.is_none() {
                    first_valid_date = Some(d);
                }
            }
        }

        // 2. Validate `TimeOfDayMillis9` (`action_time`: `HHMMSSmmm`)
        if f.inferred_timestamp == Some(TimestampEncoding::TimeOfDayMillis9)
            && f.kind == FieldValueKind::U32
            && f.offset + 4 <= rec.len()
        {
            let t = read_u32_le(rec, f.offset);
            if t != 0 && !is_valid_hhmmssmmm(t) {
                return false;
            }
        }

        // 3. Validate `WtBarMinute` (`time` in K-line structs)
        if f.inferred_timestamp == Some(TimestampEncoding::WtBarMinute) {
            let t = match f.kind {
                FieldValueKind::U64 if f.offset + 8 <= rec.len() => read_u64_le(rec, f.offset),
                FieldValueKind::U32 if f.offset + 4 <= rec.len() => read_u32_le(rec, f.offset) as u64,
                _ => 0,
            };
            if t != 0 && !is_valid_wt_bar_minute(t) {
                return false;
            }
        }

        // 4. Validate `exchg` / `code` fixed-char ASCII symbol headers
        if let FieldValueKind::FixedStr(len) = f.kind {
            if (f.name == "exchg" || f.name == "code") && f.offset + len <= rec.len() {
                if !is_plausible_symbol_bytes(&rec[f.offset..f.offset + len]) {
                    return false;
                }
            }
        }
    }

    if valid_date_count == 0 {
        return false;
    }

    // Track multi-row date continuity (same day or plausible neighboring trading date)
    if let Some(cur_d) = first_valid_date {
        if let Some(prev_d) = *prev_primary_date {
            let cur_y = (cur_d / 10_000) as i32;
            let prev_y = (prev_d / 10_000) as i32;
            if cur_d >= prev_d && (cur_y - prev_y).abs() <= 2 {
                *consistent_transitions += 1;
            }
        }
        *prev_primary_date = Some(cur_d);
    }

    true
}

fn record_has_reasonable_price(layout: &DsbRecordLayout, rec: &[u8]) -> bool {
    for f in &layout.fields {
        if matches!(f.name.as_str(), "price" | "open" | "close")
            && f.kind == FieldValueKind::F64
            && f.offset + 8 <= rec.len()
        {
            let v = read_f64_le(rec, f.offset);
            if v.is_nan() {
                return false;
            }
            // Allow DBL_MAX sentinel (> 1e300) or zero, otherwise require non-denormal magnitude
            if v.abs() <= 1e300 && v != 0.0 && (v.abs() < 1e-8 || v.abs() > 1e11) {
                return false;
            }
        }
    }
    true
}

fn is_plausible_symbol_bytes(buf: &[u8]) -> bool {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let head = &buf[..nul_pos];
    if head.is_empty() {
        return true;
    }
    // Exchange & contract codes in WonderTrader are printable ASCII (`CFFEX`, `IC2612`, `SHFE`, `rb2505`, `000001.SZ`)
    head.iter()
        .all(|&b| b.is_ascii_graphic() || b == b' ')
}

#[inline]
fn max_days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0) => 29,
        2 => 28,
        _ => 0,
    }
}

#[inline]
fn is_valid_yyyymmdd(d: u32) -> bool {
    if !(1990_01_01..=2099_12_31).contains(&d) {
        return false;
    }
    let y = (d / 10_000) as i32;
    let m = (d / 100) % 100;
    let day = d % 100;
    (1..=12).contains(&m) && day >= 1 && day <= max_days_in_month(y, m)
}

#[inline]
fn is_valid_hhmmssmmm(t: u32) -> bool {
    if t == 240_000_000 || (240_000..240_060).contains(&t) {
        return true;
    }
    if t > 235_959_999 {
        return false;
    }
    let hms = t / 1_000;
    let hh = hms / 10_000;
    let mm = (hms / 100) % 100;
    let ss = hms % 100;
    hh <= 23 && mm <= 59 && ss <= 59
}

#[inline]
fn is_valid_wt_bar_minute(t: u64) -> bool {
    if t <= 2400 {
        let hh = t / 100;
        let mm = t % 100;
        return hh <= 24 && mm <= 59 && !(hh == 24 && mm > 0);
    }
    let year_part = t / 100_000_000;
    let year = if year_part >= 1900 {
        year_part as i32
    } else {
        (1990 + year_part) as i32
    };
    let rest = t % 100_000_000;
    let m = (rest / 1_000_000) as u32;
    let d = ((rest / 10_000) % 100) as u32;
    let hh = ((rest / 100) % 100) as u32;
    let mm = (rest % 100) as u32;
    (1990..=2099).contains(&year)
        && (1..=12).contains(&m)
        && d >= 1
        && d <= max_days_in_month(year, m)
        && hh <= 24
        && mm <= 59
}

/// Canonical 88-byte `WTSBarStruct` (`BT_HIS_Minute1 / Minute5 / Day` & `BT_RT_Minute1 / Minute5` V2).
pub fn build_kline_layout(is_daily: bool, resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    let time_enc = if is_daily {
        None
    } else {
        Some(TimestampEncoding::WtBarMinute)
    };
    DsbRecordLayout {
        struct_name: "WTSBarStruct",
        resolved_kind,
        stride: 88,
        fields: vec![
            field_u32("date", 0, true, Some(TimestampEncoding::CalendarDate8)),
            field_u64("time", 8, !is_daily, time_enc),
            field_f64("open", 16),
            field_f64("high", 24),
            field_f64("low", 32),
            field_f64("close", 40),
            field_f64("settle", 48),
            field_f64("money", 56),
            field_f64("vol", 64),
            field_f64("hold", 72),
            field_f64("add", 80),
        ],
    }
}

/// Legacy 68-byte packed `WTSBarStructOld` (`ver <= 2`: `u32 date, u32 time, 6×f64, u32 vol, u32 hold, i32 add`).
pub fn build_kline_old_68_layout(is_daily: bool, resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    let time_enc = if is_daily {
        None
    } else {
        Some(TimestampEncoding::WtBarMinute)
    };
    DsbRecordLayout {
        struct_name: "WTSBarStructOld",
        resolved_kind,
        stride: 68,
        fields: vec![
            field_u32("date", 0, true, Some(TimestampEncoding::CalendarDate8)),
            field_u32("time", 4, !is_daily, time_enc),
            field_f64("open", 8),
            field_f64("high", 16),
            field_f64("low", 24),
            field_f64("close", 32),
            field_f64("settle", 40),
            field_f64("money", 48),
            field_u32("vol", 56, false, None),
            field_u32("hold", 60, false, None),
            field_i32("add", 64),
        ],
    }
}

/// Legacy 60-byte packed `WTSBarStructOld` variant (without `settle`).
fn build_kline_old_60_layout(is_daily: bool, resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    let time_enc = if is_daily {
        None
    } else {
        Some(TimestampEncoding::WtBarMinute)
    };
    DsbRecordLayout {
        struct_name: "WTSBarStructOld(60B)",
        resolved_kind,
        stride: 60,
        fields: vec![
            field_u32("date", 0, true, Some(TimestampEncoding::CalendarDate8)),
            field_u32("time", 4, !is_daily, time_enc),
            field_f64("open", 8),
            field_f64("high", 16),
            field_f64("low", 24),
            field_f64("close", 32),
            field_f64("money", 40),
            field_u32("vol", 48, false, None),
            field_u32("hold", 52, false, None),
            field_i32("add", 56),
        ],
    }
}

fn push_tick_v2_fields(fields: &mut Vec<DsbFieldSpec>, base: usize) {
    fields.extend([
        field_u32(
            "trading_date",
            base + 152,
            true,
            Some(TimestampEncoding::CalendarDate8),
        ),
        field_u32(
            "action_date",
            base + 156,
            false,
            Some(TimestampEncoding::CalendarDate8),
        ),
        field_u32(
            "action_time",
            base + 160,
            true,
            Some(TimestampEncoding::TimeOfDayMillis9),
        ),
        field_str("exchg", base, 16, false),
        field_str("code", base + 16, 32, false),
        field_f64("price", base + 48),
        field_f64("open", base + 56),
        field_f64("high", base + 64),
        field_f64("low", base + 72),
        field_f64("pre_close", base + 168),
        field_f64("settle_price", base + 80),
        field_f64("pre_settle", base + 176),
        field_f64("upper_limit", base + 88),
        field_f64("lower_limit", base + 96),
        field_f64("volume", base + 112),
        field_f64("total_volume", base + 104),
        field_f64("turn_over", base + 128),
        field_f64("total_turnover", base + 120),
        field_f64("open_interest", base + 136),
        field_f64("diff_interest", base + 144),
        field_f64("pre_interest", base + 184),
    ]);

    for lvl in 0..10usize {
        let n = lvl + 1;
        fields.push(field_f64_named(
            format!("bid_price_{n}"),
            base + 192 + lvl * 8,
        ));
        fields.push(field_f64_named(
            format!("bid_qty_{n}"),
            base + 352 + lvl * 8,
        ));
        fields.push(field_f64_named(
            format!("ask_price_{n}"),
            base + 272 + lvl * 8,
        ));
        fields.push(field_f64_named(
            format!("ask_qty_{n}"),
            base + 432 + lvl * 8,
        ));
    }
}

/// Modern 512-byte `WTSTickStruct` (`pack(8)`, `exchg[16] + code[32]`, `f64` volumes & 10-level orderbook).
pub fn build_tick_512_layout(resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    let mut fields = Vec::with_capacity(61);
    push_tick_v2_fields(&mut fields, 0);
    DsbRecordLayout {
        struct_name: "WTSTickStruct",
        resolved_kind,
        stride: 512,
        fields,
    }
}

/// `cache.dmb` 516-byte `TickCacheItem` (`u32 cache_date` + 512-byte `WTSTickStruct`).
pub fn build_rt_cache_516_layout() -> DsbRecordLayout {
    let mut fields = Vec::with_capacity(62);
    fields.push(field_u32(
        "cache_date",
        0,
        true,
        Some(TimestampEncoding::CalendarDate8),
    ));
    push_tick_v2_fields(&mut fields, 4);
    // Keep `code` frozen on multi-symbol `cache.dmb` snapshots for easy scanning
    if let Some(code_field) = fields.iter_mut().find(|f| f.name == "code") {
        code_field.frozen_by_default = true;
    }
    if let Some(td_field) = fields.iter_mut().find(|f| f.name == "trading_date") {
        td_field.frozen_by_default = false;
    }
    DsbRecordLayout {
        struct_name: "TickCacheItem",
        resolved_kind: DsbBlockKind::RtCache,
        stride: 516,
        fields,
    }
}

/// Canonical legacy **402-byte packed `WTSTickStructOld`** (`version = 0/1/2` in `.dsb` and `.dmb`):
/// `exchg[10] + code[32]` (42B, NO padding) + `7×f64` + `2×u32` + `2×f64` + `u32+i32` + `3×u32` +
/// `2×f64` + `i32` + `10×f64 bid_prices` + `10×f64 ask_prices` + `10×u32 bid_qty` + `10×u32 ask_qty` = 402B.
pub fn build_tick_402_old_layout(resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    let mut fields = vec![
        field_u32(
            "trading_date",
            130,
            true,
            Some(TimestampEncoding::CalendarDate8),
        ),
        field_u32(
            "action_date",
            134,
            false,
            Some(TimestampEncoding::CalendarDate8),
        ),
        field_u32(
            "action_time",
            138,
            true,
            Some(TimestampEncoding::TimeOfDayMillis9),
        ),
        field_str("exchg", 0, 10, false),
        field_str("code", 10, 32, false),
        field_f64("price", 42),
        field_f64("open", 50),
        field_f64("high", 58),
        field_f64("low", 66),
        field_f64("pre_close", 142),
        field_f64("settle_price", 74),
        field_f64("pre_settle", 150),
        field_f64("upper_limit", 82),
        field_f64("lower_limit", 90),
        field_u32("volume", 102, false, None),
        field_u32("total_volume", 98, false, None),
        field_f64("turn_over", 114),
        field_f64("total_turnover", 106),
        field_u32("open_interest", 122, false, None),
        field_i32("diff_interest", 126),
        field_i32("pre_interest", 158),
    ];

    for lvl in 0..10usize {
        let n = lvl + 1;
        fields.push(field_f64_named(format!("bid_price_{n}"), 162 + lvl * 8));
        fields.push(field_u32_named(format!("bid_qty_{n}"), 322 + lvl * 4));
        fields.push(field_f64_named(format!("ask_price_{n}"), 242 + lvl * 8));
        fields.push(field_u32_named(format!("ask_qty_{n}"), 362 + lvl * 4));
    }

    DsbRecordLayout {
        struct_name: "WTSTickStructOld",
        resolved_kind,
        stride: 402,
        fields,
    }
}

/// Variant 432-byte `WTSTickStruct` (where `bid_qty[10]` & `ask_qty[10]` are `u32` instead of `f64`).
fn build_tick_432_layout(resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    let mut fields = vec![
        field_u32("trading_date", 152, true, Some(TimestampEncoding::CalendarDate8)),
        field_u32("action_date", 156, false, Some(TimestampEncoding::CalendarDate8)),
        field_u32("action_time", 160, true, Some(TimestampEncoding::TimeOfDayMillis9)),
        field_str("exchg", 0, 16, false),
        field_str("code", 16, 32, false),
        field_f64("price", 48),
        field_f64("open", 56),
        field_f64("high", 64),
        field_f64("low", 72),
        field_f64("pre_close", 168),
        field_f64("settle_price", 80),
        field_f64("pre_settle", 176),
        field_f64("upper_limit", 88),
        field_f64("lower_limit", 96),
        field_f64("volume", 112),
        field_f64("total_volume", 104),
        field_f64("turn_over", 128),
        field_f64("total_turnover", 120),
        field_f64("open_interest", 136),
        field_f64("diff_interest", 144),
        field_f64("pre_interest", 184),
    ];
    for lvl in 0..10usize {
        let n = lvl + 1;
        fields.push(field_f64_named(format!("bid_price_{n}"), 192 + lvl * 8));
        fields.push(field_u32_named(format!("bid_qty_{n}"), 352 + lvl * 4));
        fields.push(field_f64_named(format!("ask_price_{n}"), 272 + lvl * 8));
        fields.push(field_u32_named(format!("ask_qty_{n}"), 392 + lvl * 4));
    }
    DsbRecordLayout {
        struct_name: "WTSTickStruct(432B)",
        resolved_kind,
        stride: 432,
        fields,
    }
}

/// Variant 384-byte `WTSTickStructOld` (`exchg[10] + code[32]` padded to 48B, `u32` volumes & qtys).
fn build_tick_384_layout(resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    let mut fields = vec![
        field_u32("trading_date", 128, true, Some(TimestampEncoding::CalendarDate8)),
        field_u32("action_date", 132, false, Some(TimestampEncoding::CalendarDate8)),
        field_u32("action_time", 136, true, Some(TimestampEncoding::TimeOfDayMillis9)),
        field_str("exchg", 0, 10, false),
        field_str("code", 10, 32, false),
        field_f64("price", 48),
        field_f64("open", 56),
        field_f64("high", 64),
        field_f64("low", 72),
        field_f64("pre_close", 144),
        field_f64("settle_price", 80),
        field_f64("pre_settle", 152),
        field_f64("upper_limit", 88),
        field_f64("lower_limit", 96),
        field_u32("volume", 108, false, None),
        field_u32("total_volume", 104, false, None),
        field_f64("total_turnover", 112),
        field_u32("open_interest", 120, false, None),
        field_i32("diff_interest", 124),
    ];
    for lvl in 0..10usize {
        let n = lvl + 1;
        fields.push(field_f64_named(format!("bid_price_{n}"), 168 + lvl * 8));
        fields.push(field_u32_named(format!("bid_qty_{n}"), 304 + lvl * 4));
        fields.push(field_f64_named(format!("ask_price_{n}"), 248 + lvl * 8));
        fields.push(field_u32_named(format!("ask_qty_{n}"), 344 + lvl * 4));
    }
    DsbRecordLayout {
        struct_name: "WTSTickStructOld(384B)",
        resolved_kind,
        stride: 384,
        fields,
    }
}

/// Level-2 Order Detail `WTSOrdDtlStruct` (`type = 26 / 6`).
pub fn build_orddtl_layout(stride: usize, resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    DsbRecordLayout {
        struct_name: "WTSOrdDtlStruct",
        resolved_kind,
        stride,
        fields: vec![
            field_u32("trading_date", 48, true, Some(TimestampEncoding::CalendarDate8)),
            field_u32("action_date", 52, false, Some(TimestampEncoding::CalendarDate8)),
            field_u32("action_time", 56, true, Some(TimestampEncoding::TimeOfDayMillis9)),
            field_str("exchg", 0, 16, false),
            field_str("code", 16, 32, false),
            field_u64("index", 64, false, None),
            field_f64("price", 72),
            field_f64("volume", 80),
            field_char_flag("side", 88),
            field_char_flag("otype", 92),
        ],
    }
}

/// Level-2 Transaction `WTSTransStruct` (`type = 25 / 5`).
pub fn build_trans_layout(stride: usize, resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    let mut fields = vec![
        field_u32("trading_date", 48, true, Some(TimestampEncoding::CalendarDate8)),
        field_u32("action_date", 52, false, Some(TimestampEncoding::CalendarDate8)),
        field_u32("action_time", 56, true, Some(TimestampEncoding::TimeOfDayMillis9)),
        field_str("exchg", 0, 16, false),
        field_str("code", 16, 32, false),
        field_i64("index", 64),
        field_char_flag("ttype", 72),
        field_char_flag("side", 76),
        field_f64("price", 80),
        field_f64("volume", 88),
        field_i64("ask_order", 96),
    ];
    if stride >= 112 {
        fields.push(field_i64("bid_order", 104));
    }
    DsbRecordLayout {
        struct_name: "WTSTransStruct",
        resolved_kind,
        stride,
        fields,
    }
}

/// Level-2 Order Queue `WTSOrdQueStruct` (`type = 27 / 7`, 480-byte `f64[50]` queue).
pub fn build_ordque_f64_layout(resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    DsbRecordLayout {
        struct_name: "WTSOrdQueStruct",
        resolved_kind,
        stride: 480,
        fields: vec![
            field_u32("trading_date", 48, true, Some(TimestampEncoding::CalendarDate8)),
            field_u32("action_date", 52, false, Some(TimestampEncoding::CalendarDate8)),
            field_u32("action_time", 56, true, Some(TimestampEncoding::TimeOfDayMillis9)),
            field_str("exchg", 0, 16, false),
            field_str("code", 16, 32, false),
            field_char_flag("side", 60),
            field_f64("price", 64),
            field_u32("order_items", 72, false, None),
            field_u32("qsize", 76, false, None),
            DsbFieldSpec {
                name: "volumes".to_string(),
                raw_type: "f64[50]",
                offset: 80,
                kind: FieldValueKind::QueueF64 {
                    qsize_offset: 76,
                    max_items: 50,
                },
                logical_type: LogicalType::Utf8,
                frozen_by_default: false,
                inferred_timestamp: None,
            },
        ],
    }
}

/// Level-2 Order Queue `WTSOrdQueStruct` (`280`-byte `u32[50]` queue).
fn build_ordque_u32_layout(resolved_kind: DsbBlockKind) -> DsbRecordLayout {
    DsbRecordLayout {
        struct_name: "WTSOrdQueStruct(280B)",
        resolved_kind,
        stride: 280,
        fields: vec![
            field_u32("trading_date", 48, true, Some(TimestampEncoding::CalendarDate8)),
            field_u32("action_date", 52, false, Some(TimestampEncoding::CalendarDate8)),
            field_u32("action_time", 56, true, Some(TimestampEncoding::TimeOfDayMillis9)),
            field_str("exchg", 0, 16, false),
            field_str("code", 16, 32, false),
            field_char_flag("side", 60),
            field_f64("price", 64),
            field_u32("order_items", 72, false, None),
            field_u32("qsize", 76, false, None),
            DsbFieldSpec {
                name: "volumes".to_string(),
                raw_type: "u32[50]",
                offset: 80,
                kind: FieldValueKind::QueueU32 {
                    qsize_offset: 76,
                    max_items: 50,
                },
                logical_type: LogicalType::Utf8,
                frozen_by_default: false,
                inferred_timestamp: None,
            },
        ],
    }
}

fn field_u32(
    name: &str,
    offset: usize,
    frozen: bool,
    ts: Option<TimestampEncoding>,
) -> DsbFieldSpec {
    DsbFieldSpec {
        name: name.to_string(),
        raw_type: "u32",
        offset,
        kind: FieldValueKind::U32,
        logical_type: LogicalType::Int64,
        frozen_by_default: frozen,
        inferred_timestamp: ts,
    }
}

fn field_u32_named(name: String, offset: usize) -> DsbFieldSpec {
    DsbFieldSpec {
        name,
        raw_type: "u32",
        offset,
        kind: FieldValueKind::U32,
        logical_type: LogicalType::Int64,
        frozen_by_default: false,
        inferred_timestamp: None,
    }
}

fn field_i32(name: &str, offset: usize) -> DsbFieldSpec {
    DsbFieldSpec {
        name: name.to_string(),
        raw_type: "i32",
        offset,
        kind: FieldValueKind::I32,
        logical_type: LogicalType::Int64,
        frozen_by_default: false,
        inferred_timestamp: None,
    }
}

fn field_u64(
    name: &str,
    offset: usize,
    frozen: bool,
    ts: Option<TimestampEncoding>,
) -> DsbFieldSpec {
    DsbFieldSpec {
        name: name.to_string(),
        raw_type: "u64",
        offset,
        kind: FieldValueKind::U64,
        logical_type: LogicalType::Int64,
        frozen_by_default: frozen,
        inferred_timestamp: ts,
    }
}

fn field_i64(name: &str, offset: usize) -> DsbFieldSpec {
    DsbFieldSpec {
        name: name.to_string(),
        raw_type: "i64",
        offset,
        kind: FieldValueKind::I64,
        logical_type: LogicalType::Int64,
        frozen_by_default: false,
        inferred_timestamp: None,
    }
}

fn field_f64(name: &str, offset: usize) -> DsbFieldSpec {
    field_f64_named(name.to_string(), offset)
}

fn field_f64_named(name: String, offset: usize) -> DsbFieldSpec {
    DsbFieldSpec {
        name,
        raw_type: "f64",
        offset,
        kind: FieldValueKind::F64,
        logical_type: LogicalType::Float64,
        frozen_by_default: false,
        inferred_timestamp: None,
    }
}

fn field_str(name: &str, offset: usize, len: usize, frozen: bool) -> DsbFieldSpec {
    DsbFieldSpec {
        name: name.to_string(),
        raw_type: "char[]",
        offset,
        kind: FieldValueKind::FixedStr(len),
        logical_type: LogicalType::Utf8,
        frozen_by_default: frozen,
        inferred_timestamp: None,
    }
}

fn field_char_flag(name: &str, offset: usize) -> DsbFieldSpec {
    DsbFieldSpec {
        name: name.to_string(),
        raw_type: "char",
        offset,
        kind: FieldValueKind::CharFlag,
        logical_type: LogicalType::Utf8,
        frozen_by_default: false,
        inferred_timestamp: None,
    }
}

#[inline]
pub fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub fn read_i32_le(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
pub fn read_i64_le(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
pub fn read_f64_le(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Decodes `row_count` contiguous fixed-stride records from `raw_slice` into columnar `ColumnData`
/// for only the requested `col_indices`.
pub fn decode_slice_columns(
    raw_slice: &[u8],
    layout: &DsbRecordLayout,
    row_count: usize,
    col_indices: &[usize],
) -> Vec<ColumnData> {
    let stride = layout.stride;
    let mut out = Vec::with_capacity(col_indices.len());

    for &col_idx in col_indices {
        let Some(field) = layout.fields.get(col_idx) else {
            out.push(ColumnData::Nulls(row_count));
            continue;
        };

        let col_data = match field.kind {
            FieldValueKind::U32 => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let base = r * stride + field.offset;
                    vals.push(read_u32_le(raw_slice, base) as i64);
                }
                ColumnData::Int64 {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::I32 => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let base = r * stride + field.offset;
                    vals.push(read_i32_le(raw_slice, base) as i64);
                }
                ColumnData::Int64 {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::U64 => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let base = r * stride + field.offset;
                    vals.push(read_u64_le(raw_slice, base) as i64);
                }
                ColumnData::Int64 {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::I64 => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let base = r * stride + field.offset;
                    vals.push(read_i64_le(raw_slice, base));
                }
                ColumnData::Int64 {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::F64 => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let base = r * stride + field.offset;
                    let v = read_f64_le(raw_slice, base);
                    // CTP/WonderTrader uses DBL_MAX (~1.797e308) as invalid/empty quote sentinel!
                    let cleaned = if v.abs() > 1e300 { f64::NAN } else { v };
                    vals.push(cleaned);
                }
                ColumnData::Float64 {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::FixedStr(len) => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let base = r * stride + field.offset;
                    let slice = &raw_slice[base..base + len];
                    vals.push(decode_bytes_utf8_or_gbk(slice).into_owned());
                }
                ColumnData::Strings {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::CharFlag => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let base = r * stride + field.offset;
                    let b = raw_slice[base];
                    let s = if b == 0 {
                        String::new()
                    } else if b.is_ascii_graphic() {
                        (b as char).to_string()
                    } else {
                        read_i32_le(raw_slice, base).to_string()
                    };
                    vals.push(s);
                }
                ColumnData::Strings {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::QueueU32 {
                qsize_offset,
                max_items,
            } => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let rec = &raw_slice[r * stride..(r + 1) * stride];
                    let n = (read_u32_le(rec, qsize_offset) as usize).min(max_items);
                    let mut parts = Vec::with_capacity(n);
                    for i in 0..n {
                        parts.push(read_u32_le(rec, field.offset + i * 4).to_string());
                    }
                    vals.push(format!("[{}]", parts.join(", ")));
                }
                ColumnData::Strings {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::QueueF64 {
                qsize_offset,
                max_items,
            } => {
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let rec = &raw_slice[r * stride..(r + 1) * stride];
                    let n = (read_u32_le(rec, qsize_offset) as usize).min(max_items);
                    let mut parts = Vec::with_capacity(n);
                    for i in 0..n {
                        parts.push(format!("{}", read_f64_le(rec, field.offset + i * 8)));
                    }
                    vals.push(format!("[{}]", parts.join(", ")));
                }
                ColumnData::Strings {
                    values: vals,
                    validity: None,
                }
            }
            FieldValueKind::HexBytes(len) => {
                let show = len.min(48);
                let mut vals = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let rec = &raw_slice[r * stride..r * stride + show];
                    let mut hex = String::with_capacity(show * 3);
                    for (i, &b) in rec.iter().enumerate() {
                        if i > 0 {
                            hex.push(' ');
                        }
                        use std::fmt::Write;
                        let _ = write!(&mut hex, "{b:02X}");
                    }
                    if len > show {
                        hex.push_str(" …");
                    }
                    vals.push(hex);
                }
                ColumnData::Strings {
                    values: vals,
                    validity: None,
                }
            }
        };

        out.push(col_data);
    }

    out
}

/// Fast single-field numeric extraction over raw struct slice for `[Chart]` MinMax downsampling.
pub fn extract_field_f64_vec(
    raw_slice: &[u8],
    layout: &DsbRecordLayout,
    row_count: usize,
    col_idx: usize,
) -> Vec<f64> {
    let Some(field) = layout.fields.get(col_idx) else {
        return vec![f64::NAN; row_count];
    };
    let stride = layout.stride;
    let mut out = Vec::with_capacity(row_count);
    match field.kind {
        FieldValueKind::F64 => {
            for r in 0..row_count {
                let v = read_f64_le(raw_slice, r * stride + field.offset);
                out.push(if v.abs() > 1e300 { f64::NAN } else { v });
            }
        }
        FieldValueKind::U32 => {
            for r in 0..row_count {
                out.push(read_u32_le(raw_slice, r * stride + field.offset) as f64);
            }
        }
        FieldValueKind::I32 => {
            for r in 0..row_count {
                out.push(read_i32_le(raw_slice, r * stride + field.offset) as f64);
            }
        }
        FieldValueKind::U64 => {
            for r in 0..row_count {
                out.push(read_u64_le(raw_slice, r * stride + field.offset) as f64);
            }
        }
        FieldValueKind::I64 => {
            for r in 0..row_count {
                out.push(read_i64_le(raw_slice, r * stride + field.offset) as f64);
            }
        }
        _ => out.resize(row_count, f64::NAN),
    }
    out
}

/// Fast optional `i64` extraction (e.g. timestamps) over raw struct slice for `[Chart]` K-line bars.
pub fn extract_field_opt_i64_vec(
    raw_slice: &[u8],
    layout: &DsbRecordLayout,
    row_count: usize,
    col_idx: usize,
) -> Vec<Option<i64>> {
    let Some(field) = layout.fields.get(col_idx) else {
        return vec![None; row_count];
    };
    let stride = layout.stride;
    let mut out = Vec::with_capacity(row_count);
    match field.kind {
        FieldValueKind::U32 => {
            for r in 0..row_count {
                out.push(Some(read_u32_le(raw_slice, r * stride + field.offset) as i64));
            }
        }
        FieldValueKind::I32 => {
            for r in 0..row_count {
                out.push(Some(read_i32_le(raw_slice, r * stride + field.offset) as i64));
            }
        }
        FieldValueKind::U64 => {
            for r in 0..row_count {
                out.push(Some(read_u64_le(raw_slice, r * stride + field.offset) as i64));
            }
        }
        FieldValueKind::I64 => {
            for r in 0..row_count {
                out.push(Some(read_i64_le(raw_slice, r * stride + field.offset)));
            }
        }
        _ => out.resize(row_count, None),
    }
    out
}

/// Formats a concise timestamp summary of a single record (used for `first_record` / `last_record` metadata).
pub fn summarize_record_timestamp(rec: &[u8], layout: &DsbRecordLayout) -> Option<String> {
    let mut parts = Vec::new();
    for f in layout.fields.iter().take(4) {
        let Some(enc) = f.inferred_timestamp else {
            continue;
        };
        let raw_v = match f.kind {
            FieldValueKind::U32 if f.offset + 4 <= rec.len() => read_u32_le(rec, f.offset) as i64,
            FieldValueKind::U64 if f.offset + 8 <= rec.len() => read_u64_le(rec, f.offset) as i64,
            _ => continue,
        };
        if raw_v > 0 {
            let formatted = format_timestamp_i64(raw_v, enc, DisplayTimezone::UtcPlus8);
            parts.push(format!("{}={formatted} ({raw_v})", f.name));
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(", "))
    }
}
