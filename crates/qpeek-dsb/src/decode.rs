use qpeek_core::{
    decode_bytes_utf8_or_gbk, format_timestamp_i64, ColumnData, ColumnRole, ColumnSchema,
    DisplayTimezone, LogicalType, QpeekError, QpeekResult, TimestampEncoding,
};

use crate::header::DsbBlockKind;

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

/// Resolves the exact fixed-width binary struct layout for a `.dsb` / `.dmb` payload.
pub fn resolve_record_layout(kind: DsbBlockKind, sample_payload: &[u8], total_bytes: usize) -> QpeekResult<DsbRecordLayout> {
    if kind.is_kline() {
        if total_bytes % 88 != 0 {
            return Err(QpeekError::engine(
                "dsb",
                format!(
                    "invalid K-line payload length ({total_bytes} bytes is not a multiple of 88-byte WTSBarStruct)"
                ),
            ));
        }
        return Ok(build_kline_layout(kind == DsbBlockKind::HisDay));
    }

    if kind.is_tick() {
        let candidates = [
            build_tick_512_layout(),
            build_tick_432_layout(),
            build_tick_384_layout(),
        ];
        if let Some(matched) = pick_matching_layout(&candidates, sample_payload, total_bytes) {
            return Ok(matched);
        }
    }

    if kind.is_order_detail() {
        let candidates = [build_orddtl_layout(104), build_orddtl_layout(96)];
        if let Some(matched) = pick_matching_layout(&candidates, sample_payload, total_bytes) {
            return Ok(matched);
        }
    }

    if kind.is_transaction() {
        let candidates = [build_trans_layout(112), build_trans_layout(104)];
        if let Some(matched) = pick_matching_layout(&candidates, sample_payload, total_bytes) {
            return Ok(matched);
        }
    }

    if kind.is_order_queue() {
        let candidates = [build_ordque_f64_layout(), build_ordque_u32_layout()];
        if let Some(matched) = pick_matching_layout(&candidates, sample_payload, total_bytes) {
            return Ok(matched);
        }
    }

    // Fallback: if payload divides into 88-byte bars with valid YYYYMMDD date at [0..4], treat as WTSBarStruct
    if total_bytes > 0 && total_bytes % 88 == 0 && sample_payload.len() >= 88 {
        let d = read_u32_le(sample_payload, 0);
        if is_valid_yyyymmdd(d) {
            return Ok(build_kline_layout(false));
        }
    }

    // Generic fixed-chunk hex fallback so even custom/proprietary DSB blocks can be inspected safely
    if total_bytes == 0 {
        return Ok(build_kline_layout(false));
    }
    let fallback_stride = [512usize, 256, 128, 88, 64, 32, 16]
        .into_iter()
        .find(|&s| total_bytes % s == 0)
        .unwrap_or(total_bytes.min(64).max(1));

    Ok(DsbRecordLayout {
        struct_name: "RawBinaryBlock",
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

fn pick_matching_layout(
    candidates: &[DsbRecordLayout],
    sample_payload: &[u8],
    total_bytes: usize,
) -> Option<DsbRecordLayout> {
    if total_bytes == 0 {
        return candidates.first().cloned();
    }
    // First pass: exact stride divisibility AND valid YYYYMMDD date in record 0
    for cand in candidates {
        if total_bytes % cand.stride == 0 && sample_payload.len() >= cand.stride {
            if layout_has_plausible_date(cand, &sample_payload[..cand.stride]) {
                return Some(cand.clone());
            }
        }
    }
    // Second pass: stride divisibility alone (e.g. zero-initialized records)
    for cand in candidates {
        if total_bytes % cand.stride == 0 {
            return Some(cand.clone());
        }
    }
    None
}

fn layout_has_plausible_date(layout: &DsbRecordLayout, first_rec: &[u8]) -> bool {
    for f in &layout.fields {
        if f.inferred_timestamp == Some(TimestampEncoding::CalendarDate8)
            && f.kind == FieldValueKind::U32
            && f.offset + 4 <= first_rec.len()
        {
            let d = read_u32_le(first_rec, f.offset);
            if is_valid_yyyymmdd(d) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn is_valid_yyyymmdd(d: u32) -> bool {
    if !(1990_01_01..=2099_12_31).contains(&d) {
        return false;
    }
    let m = (d / 100) % 100;
    let day = d % 100;
    (1..=12).contains(&m) && (1..=31).contains(&day)
}

/// Canonical 88-byte `WTSBarStruct` (`BT_HIS_Minute1 / Minute5 / Day` & `BT_RT_Minute1 / Minute5`).
pub fn build_kline_layout(is_daily: bool) -> DsbRecordLayout {
    let time_enc = if is_daily {
        None
    } else {
        Some(TimestampEncoding::WtBarMinute)
    };
    DsbRecordLayout {
        struct_name: "WTSBarStruct",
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

/// Modern 512-byte `WTSTickStruct` (`exchg[16] + code[32]`, `f64` volumes & 10-level orderbook).
pub fn build_tick_512_layout() -> DsbRecordLayout {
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

    // Interleave 10-level depth (`bid_price_1, bid_qty_1, ask_price_1, ask_qty_1` .. level 10)
    for lvl in 0..10usize {
        let n = lvl + 1;
        fields.push(field_f64_named(format!("bid_price_{n}"), 192 + lvl * 8));
        fields.push(field_f64_named(format!("bid_qty_{n}"), 352 + lvl * 8));
        fields.push(field_f64_named(format!("ask_price_{n}"), 272 + lvl * 8));
        fields.push(field_f64_named(format!("ask_qty_{n}"), 432 + lvl * 8));
    }

    DsbRecordLayout {
        struct_name: "WTSTickStruct",
        stride: 512,
        fields,
    }
}

/// Variant 432-byte `WTSTickStruct` (where `bid_qty[10]` & `ask_qty[10]` are `u32` instead of `f64`).
fn build_tick_432_layout() -> DsbRecordLayout {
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
        stride: 432,
        fields,
    }
}

/// Legacy 384-byte `WTSTickStructOld` (`exchg[10] + code[32]` padded to 48B, `u32` volumes & qtys).
fn build_tick_384_layout() -> DsbRecordLayout {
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
        stride: 384,
        fields,
    }
}

/// Level-2 Order Detail `WTSOrdDtlStruct` (`type = 25 / 6`).
pub fn build_orddtl_layout(stride: usize) -> DsbRecordLayout {
    DsbRecordLayout {
        struct_name: "WTSOrdDtlStruct",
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

/// Level-2 Transaction `WTSTransStruct` (`type = 26 / 5`).
pub fn build_trans_layout(stride: usize) -> DsbRecordLayout {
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
        stride,
        fields,
    }
}

/// Level-2 Order Queue `WTSOrdQueStruct` (`type = 24 / 7`, 480-byte `f64[50]` queue).
pub fn build_ordque_f64_layout() -> DsbRecordLayout {
    DsbRecordLayout {
        struct_name: "WTSOrdQueStruct",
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
fn build_ordque_u32_layout() -> DsbRecordLayout {
    DsbRecordLayout {
        struct_name: "WTSOrdQueStruct(280B)",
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
