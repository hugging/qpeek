use std::borrow::Cow;

use encoding_rs::GBK;
use serde::{Deserialize, Serialize};

use crate::model::{CellRef, ColumnSchema, TableSlice};

/// Display timezone for Unix Epoch timestamps (`UTC+8` China Standard Time by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DisplayTimezone {
    #[default]
    UtcPlus8,
    Utc,
}

impl DisplayTimezone {
    pub const fn offset_seconds(self) -> i64 {
        match self {
            Self::UtcPlus8 => 8 * 3600,
            Self::Utc => 0,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::UtcPlus8 => "UTC+8",
            Self::Utc => "UTC",
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Self::UtcPlus8 => Self::Utc,
            Self::Utc => Self::UtcPlus8,
        }
    }
}

/// Supported integer/calendar timestamp encodings (digit counts never collide).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimestampEncoding {
    /// 10-digit Unix Epoch seconds (`s`)
    EpochSec,
    /// 13-digit Unix Epoch milliseconds (`ms`)
    EpochMillis,
    /// 16-digit Unix Epoch microseconds (`us`)
    EpochMicros,
    /// 19-digit Unix Epoch nanoseconds (`ns`)
    EpochNanos,
    /// Timezone-naive wall-clock civil seconds since `1970-01-01 00:00:00` (e.g. Arrow `Timestamp(Second, None)`, NumPy `datetime64[s]`)
    CivilSec,
    /// Timezone-naive wall-clock civil milliseconds since `1970-01-01 00:00:00`
    CivilMillis,
    /// Timezone-naive wall-clock civil microseconds since `1970-01-01 00:00:00`
    CivilMicros,
    /// Timezone-naive wall-clock civil nanoseconds since `1970-01-01 00:00:00`
    CivilNanos,
    /// Days since Unix Epoch `1970-01-01` (Parquet/Arrow `Date32`, DuckDB `DATE`)
    EpochDays,
    /// 8-digit decimal calendar `YYYYMMDD`
    CalendarDate8,
    /// 12-digit decimal calendar `YYYYMMDDHHMM`
    CalendarMinute12,
    /// 14-digit decimal calendar `YYYYMMDDHHMMSS`
    CalendarSecond14,
    /// 17-digit decimal calendar `YYYYMMDDHHMMSSmmm`
    CalendarMillis17,
    /// Intraday tick time-of-day `HHMMSSmmm` (e.g. `145957500` -> `14:59:57:500`, `90000500` -> `09:00:00:500`)
    TimeOfDayMillis9,
    /// Intraday time-of-day in continuous microseconds since midnight `00:00:00` (`0..=86_400_000_000`),
    /// parsed from string time literals like `09:29:00`, `09:29:08.694595`, or `09:29:08:694:595`.
    TimeOfDayMicros,
    /// WonderTrader minute bar timestamp `(YYYY - 1990) * 100_000_000 + MMDDHHMM`
    /// (e.g. `3611261500` -> `2026-11-26 15:00`, `2004160916` -> `2010-04-16 09:16`).
    WtBarMinute,
}

/// Special badge rendered in light gray for missing or non-finite values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValueBadge {
    Null,
    NaN,
    PosInf,
    NegInf,
}

impl ValueBadge {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Null => "Null",
            Self::NaN => "NaN",
            Self::PosInf => "Inf",
            Self::NegInf => "-Inf",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FormatOptions {
    pub raw_mode: bool,
    pub timezone: DisplayTimezone,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormattedCell {
    pub text: String,
    pub badge: Option<ValueBadge>,
    pub is_numeric_or_time: bool,
}

/// Checks whether a column name suggests a date/timestamp field.
pub fn has_time_column_hint(col_name: &str) -> bool {
    let lower = col_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const HINTS: &[&str] = &[
        "time",
        "timestamp",
        "datetime",
        "date",
        "trading_day",
        "action_day",
        "natural_day",
        "exch_time",
        "local_time",
        "recv_time",
        "send_time",
        "update_time",
    ];
    if HINTS.iter().any(|h| lower.contains(h)) {
        return true;
    }
    // Exact or token-bounded `ts` / `dt`
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| matches!(tok, "ts" | "dt" | "day"))
}

/// Checks whether a column name represents a primary instrument/symbol/ticker code
/// (eligible for default left-freezing in financial tables).
pub fn has_symbol_column_hint(col_name: &str) -> bool {
    let lower = col_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const EXACT_OR_TOKEN: &[&str] = &[
        "symbol",
        "code",
        "ticker",
        "instrument",
        "instrumentid",
        "contract",
        "secid",
        "windcode",
        "tscode",
        "stock",
    ];
    if EXACT_OR_TOKEN.contains(&lower.as_str()) {
        return true;
    }
    lower.contains("symbol")
        || lower.contains("ticker")
        || lower.contains("instrument")
        || lower.ends_with("_code")
        || lower == "ts_code"
        || lower == "sec_id"
        || lower == "stock_code"
        || lower == "order_book_id"
}

/// Checks whether a column name explicitly denotes a non-timestamp quantity
/// (preventing accidental 8/10-digit timestamp formatting on volumes or turnovers).
pub fn has_non_time_column_hint(col_name: &str) -> bool {
    if has_time_column_hint(col_name) {
        return false;
    }
    let lower = col_name.trim().to_ascii_lowercase();
    const NON_TIME_TOKENS: &[&str] = &[
        "vol",
        "volume",
        "qty",
        "quantity",
        "amount",
        "turnover",
        "oi",
        "open_interest",
        "price",
        "open",
        "high",
        "low",
        "close",
        "bid",
        "ask",
        "vwap",
        "code",
        "symbol",
        "ticker",
        "instrument",
        "seq",
        "order_id",
        "trade_id",
    ];
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| NON_TIME_TOKENS.contains(&tok))
}

#[inline]
pub const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

#[inline]
pub const fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

#[inline]
fn validate_ymd(year: i32, month: u32, day: u32) -> bool {
    (1970..=2199).contains(&year)
        && (1..=12).contains(&month)
        && day >= 1
        && day <= days_in_month(year, month)
}

#[inline]
fn validate_hm(hour: u32, minute: u32) -> bool {
    hour <= 23 && minute <= 59
}

#[inline]
fn validate_hms(hour: u32, minute: u32, second: u32) -> bool {
    validate_hm(hour, minute) && second <= 59
}

#[inline]
fn validate_hms_ms(value: i64) -> Option<(u32, u32, u32, u32)> {
    if !(0..=235_959_999).contains(&value) {
        return None;
    }
    let hms = value / 1_000;
    let ms = (value % 1_000) as u32;
    let hh = (hms / 10_000) as u32;
    let mm = ((hms / 100) % 100) as u32;
    let ss = (hms % 100) as u32;
    if validate_hms(hh, mm, ss) {
        Some((hh, mm, ss, ms))
    } else {
        None
    }
}

fn is_date_only_column_name(col_name: &str) -> bool {
    let lower = col_name.trim().to_ascii_lowercase();
    (lower.contains("date") || lower.contains("day")) && !lower.contains("time")
}

/// Detects which `TimestampEncoding` a single `i64` matches, taking column hint into account.
pub fn detect_timestamp_encoding(value: i64, has_name_hint: bool) -> Option<TimestampEncoding> {
    if value <= 0 {
        return None;
    }

    // 1. Check Decimal Calendar integers (8, 12, 14, 17 digits) with strict calendar validation.
    if (19_700_101..=21_991_231).contains(&value) {
        let y = (value / 10_000) as i32;
        let m = ((value / 100) % 100) as u32;
        let d = (value % 100) as u32;
        if validate_ymd(y, m, d) {
            return Some(TimestampEncoding::CalendarDate8);
        }
    } else if (197_001_010_000..=219_912_312_359).contains(&value) {
        let ymd = value / 10_000;
        let hm = value % 10_000;
        let y = (ymd / 10_000) as i32;
        let m = ((ymd / 100) % 100) as u32;
        let d = (ymd % 100) as u32;
        let hh = (hm / 100) as u32;
        let mm = (hm % 100) as u32;
        if validate_ymd(y, m, d) && validate_hm(hh, mm) {
            return Some(TimestampEncoding::CalendarMinute12);
        }
    } else if (19_700_101_000_000..=21_991_231_235_959).contains(&value) {
        let ymd = value / 1_000_000;
        let hms = value % 1_000_000;
        let y = (ymd / 10_000) as i32;
        let m = ((ymd / 100) % 100) as u32;
        let d = (ymd % 100) as u32;
        let hh = (hms / 10_000) as u32;
        let mm = ((hms / 100) % 100) as u32;
        let ss = (hms % 100) as u32;
        if validate_ymd(y, m, d) && validate_hms(hh, mm, ss) {
            return Some(TimestampEncoding::CalendarSecond14);
        }
    } else if (19_700_101_000_000_000..=21_991_231_235_959_999).contains(&value) {
        let ymdhms = value / 1_000;
        let millis = (value % 1_000) as u32;
        let ymd = ymdhms / 1_000_000;
        let hms = ymdhms % 1_000_000;
        let y = (ymd / 10_000) as i32;
        let m = ((ymd / 100) % 100) as u32;
        let d = (ymd % 100) as u32;
        let hh = (hms / 10_000) as u32;
        let mm = ((hms / 100) % 100) as u32;
        let ss = (hms % 100) as u32;
        if millis <= 999 && validate_ymd(y, m, d) && validate_hms(hh, mm, ss) {
            return Some(TimestampEncoding::CalendarMillis17);
        }
    }

    // 2. Check Unix Epoch integers (10s, 13ms, 16us, 19ns).
    // Strict 10/13/16/19 digit ranges:
    // Without column name hint: require 2001-09-09 (`1_000_000_000`) ..= 2100-01-01 (`4_102_444_800`)
    // With column name hint: allow full 10-digit `1_000_000_000..=9_999_999_999` (plus 1980+ 9-digit if hinted).
    let (sec_min, sec_max) = if has_name_hint {
        (315_532_800_i64, 9_999_999_999_i64)
    } else {
        (1_000_000_000_i64, 4_102_444_800_i64)
    };

    if has_name_hint && (sec_min..=sec_max).contains(&value) && value >= 1_000_000_000 {
        return Some(TimestampEncoding::EpochSec);
    }
    if !has_name_hint && (1_000_000_000..=4_102_444_800).contains(&value) {
        return Some(TimestampEncoding::EpochSec);
    }
    if has_name_hint && (315_532_800..1_000_000_000).contains(&value) {
        return Some(TimestampEncoding::EpochSec);
    }

    let ms_min = if has_name_hint {
        1_000_000_000_000_i64
    } else {
        1_000_000_000_000_i64
    };
    let ms_max = if has_name_hint {
        9_999_999_999_999_i64
    } else {
        4_102_444_800_000_i64
    };
    if (ms_min..=ms_max).contains(&value) {
        return Some(TimestampEncoding::EpochMillis);
    }

    let us_max = if has_name_hint {
        9_999_999_999_999_999_i64
    } else {
        4_102_444_800_000_000_i64
    };
    if (1_000_000_000_000_000..=us_max).contains(&value) {
        return Some(TimestampEncoding::EpochMicros);
    }

    let ns_max = if has_name_hint {
        i64::MAX
    } else {
        4_102_444_800_000_000_000_i64
    };
    if (1_000_000_000_000_000_000..=ns_max).contains(&value) {
        return Some(TimestampEncoding::EpochNanos);
    }

    None
}

/// Infers a consistent `TimestampEncoding` across a sample of `i64` values in a column.
pub fn infer_column_timestamp_encoding_i64(
    col_name: &str,
    samples: &[i64],
) -> Option<TimestampEncoding> {
    if samples.is_empty() || has_non_time_column_hint(col_name) {
        return None;
    }
    let name_hint = has_time_column_hint(col_name);

    let mut candidate: Option<TimestampEncoding> = None;
    let mut matched = 0usize;
    let mut non_zero = 0usize;

    for &v in samples.iter().take(128) {
        if v == 0 {
            continue;
        }
        non_zero += 1;
        if let Some(enc) = detect_timestamp_encoding(v, name_hint) {
            match candidate {
                None => {
                    candidate = Some(enc);
                    matched += 1;
                }
                Some(prev) if prev == enc => {
                    matched += 1;
                }
                Some(_) => return None,
            }
        }
    }

    if non_zero == 0 {
        return None;
    }

    // Without a column name hint, avoid turning arbitrary 10-digit integers into EpochSec
    // unless explicitly hinted; 8/12/14/17 calendar & 13/16/19 epoch are unambiguous.
    if let Some(enc) = candidate {
        if enc == TimestampEncoding::EpochSec && !name_hint {
            return None;
        }
        if matched * 10 >= non_zero * 9 {
            return Some(enc);
        }
    }

    // Fallback: Check intraday `HHMMSSmmm` tick time (e.g. `145957500` -> `14:59:57:500`, `90000500` -> `09:00:00:500`).
    if !is_date_only_column_name(col_name) {
        let mut hms_valid = 0usize;
        let mut hms_total = 0usize;
        let mut max_v = 0_i64;
        for &v in samples.iter().take(128) {
            hms_total += 1;
            if validate_hms_ms(v).is_some() {
                hms_valid += 1;
                if v > max_v {
                    max_v = v;
                }
            }
        }
        let strong_magnitude = if name_hint {
            max_v >= 100_000 // at least 00:01:00:000 when column name hints time
        } else {
            max_v >= 80_000_000 // at least 08:00:00:000 if unnamed
        };
        if hms_total > 0 && strong_magnitude && hms_valid * 10 >= hms_total * 9 {
            return Some(TimestampEncoding::TimeOfDayMillis9);
        }
    }
    None
}

/// Infers timestamp encoding for exact integer-valued `f64` columns (common in homogeneous HDF5 2D matrices).
pub fn infer_column_timestamp_encoding_f64(
    col_name: &str,
    samples: &[f64],
) -> Option<TimestampEncoding> {
    const MAX_EXACT_INT_F64: f64 = 9_007_199_254_740_992.0; // 2^53
    if samples.is_empty() || has_non_time_column_hint(col_name) {
        return None;
    }

    let mut int_samples = Vec::with_capacity(samples.len().min(128));
    for &v in samples.iter().take(128) {
        if !v.is_finite() {
            continue;
        }
        if v.fract() != 0.0 || v.abs() >= MAX_EXACT_INT_F64 {
            return None;
        }
        int_samples.push(v as i64);
    }

    infer_column_timestamp_encoding_i64(col_name, &int_samples)
}

/// Howard Hinnant's exact `days_from_civil` algorithm: converts `(year, month, day)` to days since `1970-01-01`.
#[inline]
pub const fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = (year as i64) - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[inline]
fn parse_ascii_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || bytes.len() > 9 {
        return None;
    }
    let mut acc = 0u32;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc * 10 + u32::from(b - b'0');
    }
    Some(acc)
}

/// Parses an intraday time-of-day prefix (`HH:MM:SS`, `HH:MM:SS.fff[uuu[nnn]]`, `HH:MM:SS:mmm`,
/// `HH:MM:SS:mmm:uuu`) into `(micros_since_midnight, has_subsec, bytes_consumed)`.
fn parse_time_of_day_prefix(b: &[u8]) -> Option<(i64, bool, usize)> {
    if b.len() < 8 || b[2] != b':' || b[5] != b':' {
        return None;
    }
    let hh = parse_ascii_u32(&b[0..2])?;
    let mm = parse_ascii_u32(&b[3..5])?;
    let ss = parse_ascii_u32(&b[6..8])?;
    let is_24 = hh == 24 && mm == 0 && ss == 0;
    if !is_24 && !validate_hms(hh, mm, ss) {
        return None;
    }

    let mut pos = 8usize;
    let mut subsec_us = 0u32;
    let mut has_subsec = false;

    if pos < b.len() && (b[pos] == b'.' || b[pos] == b',') {
        let start = pos + 1;
        let mut end = start;
        while end < b.len() && b[end].is_ascii_digit() {
            end += 1;
        }
        let digit_len = end - start;
        if digit_len == 0 || digit_len > 9 {
            return None;
        }
        // Scale fractional seconds to microseconds (first 6 digits, right-padded with zeros)
        let mut us = 0u32;
        for i in 0..6 {
            us *= 10;
            if i < digit_len {
                us += u32::from(b[start + i] - b'0');
            }
        }
        subsec_us = us;
        has_subsec = true;
        pos = end;
    } else if pos < b.len() && b[pos] == b':' {
        // Colon-separated subseconds common in exchange L2 logs: `HH:MM:SS:mmm` or `HH:MM:SS:mmm:uuu`
        let s1 = pos + 1;
        let mut e1 = s1;
        while e1 < b.len() && b[e1].is_ascii_digit() {
            e1 += 1;
        }
        let d1 = e1 - s1;
        if d1 == 0 || d1 > 6 {
            return None;
        }
        let v1 = parse_ascii_u32(&b[s1..e1])?;
        if e1 < b.len() && b[e1] == b':' {
            // `HH:MM:SS:mmm:uuu` (e.g. `09:29:08:694:595`)
            if d1 > 3 || v1 > 999 {
                return None;
            }
            let s2 = e1 + 1;
            let mut e2 = s2;
            while e2 < b.len() && b[e2].is_ascii_digit() {
                e2 += 1;
            }
            let d2 = e2 - s2;
            if d2 == 0 || d2 > 3 {
                return None;
            }
            let v2 = parse_ascii_u32(&b[s2..e2])?;
            if v2 > 999 {
                return None;
            }
            subsec_us = v1 * 1_000 + v2;
            has_subsec = true;
            pos = e2;
        } else if d1 <= 3 {
            if v1 > 999 {
                return None;
            }
            subsec_us = v1 * 1_000;
            has_subsec = true;
            pos = e1;
        } else if d1 == 6 {
            if v1 > 999_999 {
                return None;
            }
            subsec_us = v1;
            has_subsec = true;
            pos = e1;
        } else {
            return None;
        }
    }

    if is_24 && subsec_us != 0 {
        return None;
    }
    let total_us =
        (i64::from(hh) * 3_600 + i64::from(mm) * 60 + i64::from(ss)) * 1_000_000 + i64::from(subsec_us);
    Some((total_us, has_subsec, pos))
}

/// Parses a string time/date/datetime literal into `(TimestampEncoding, numeric_value, has_subsec)`.
///
/// Supported formats (zero heap allocations):
/// - Time-of-day: `HH:MM:SS`, `HH:MM:SS.fff[uuu[nnn]]`, `HH:MM:SS:mmm`, `HH:MM:SS:mmm:uuu` -> `TimeOfDayMicros`
/// - Date-only: `YYYY-MM-DD`, `YYYY/MM/DD` -> `EpochDays`
/// - Datetime: `YYYY-MM-DD[ T]HH:MM:SS[(.frac | :mmm[:uuu])][Z | ±HH:MM | ±HHMM]` -> `CivilMicros` or `EpochMicros`
pub fn parse_any_timestamp_str(s: &str) -> Option<(TimestampEncoding, i64, bool)> {
    let t = s.trim();
    let b = t.as_bytes();
    if b.len() < 8 || b.len() > 40 || !b[0].is_ascii_digit() {
        return None;
    }

    // 1. Intraday time-of-day (`HH:MM:SS...`)
    if b[2] == b':' && b[5] == b':' {
        let (us, has_subsec, consumed) = parse_time_of_day_prefix(b)?;
        if consumed == b.len() {
            return Some((TimestampEncoding::TimeOfDayMicros, us, has_subsec));
        }
        return None;
    }

    // 2. Date or Datetime (`YYYY-MM-DD...` or `YYYY/MM/DD...`)
    if b.len() >= 10 && (b[4] == b'-' || b[4] == b'/') && b[7] == b[4] {
        let year = parse_ascii_u32(&b[0..4])? as i32;
        let month = parse_ascii_u32(&b[5..7])?;
        let day = parse_ascii_u32(&b[8..10])?;
        if !validate_ymd(year, month, day) {
            return None;
        }
        let days = days_from_civil(year, month, day);
        if b.len() == 10 {
            return Some((TimestampEncoding::EpochDays, days, false));
        }
        if b.len() >= 19 && matches!(b[10], b' ' | b'T' | b't') {
            let (tod_us, has_subsec, consumed) = parse_time_of_day_prefix(&b[11..])?;
            let rest = &b[11 + consumed..];
            let base_us = days
                .checked_mul(86_400_000_000)?
                .checked_add(tod_us)?;
            if rest.is_empty() {
                return Some((TimestampEncoding::CivilMicros, base_us, has_subsec));
            }
            if rest == b"Z" || rest == b"z" {
                return Some((TimestampEncoding::EpochMicros, base_us, has_subsec));
            }
            if matches!(rest[0], b'+' | b'-') {
                let sign: i64 = if rest[0] == b'+' { 1 } else { -1 };
                let (oh, om) = if rest.len() == 6 && rest[3] == b':' {
                    (parse_ascii_u32(&rest[1..3])?, parse_ascii_u32(&rest[4..6])?)
                } else if rest.len() == 5 {
                    (parse_ascii_u32(&rest[1..3])?, parse_ascii_u32(&rest[3..5])?)
                } else {
                    return None;
                };
                if oh > 23 || om > 59 {
                    return None;
                }
                let offset_us = sign * (i64::from(oh) * 3_600 + i64::from(om) * 60) * 1_000_000;
                return Some((
                    TimestampEncoding::EpochMicros,
                    base_us.checked_sub(offset_us)?,
                    has_subsec,
                ));
            }
        }
    }
    None
}

/// Parses a string timestamp literal converted into the unit of `encoding`.
pub fn parse_timestamp_str_with_encoding(s: &str, encoding: TimestampEncoding) -> Option<i64> {
    let (parsed_enc, val, _) = parse_any_timestamp_str(s)?;
    if parsed_enc == encoding {
        return Some(val);
    }
    match (parsed_enc, encoding) {
        (TimestampEncoding::CivilMicros, TimestampEncoding::CivilSec)
        | (TimestampEncoding::EpochMicros, TimestampEncoding::EpochSec) => {
            Some(val.div_euclid(1_000_000))
        }
        (TimestampEncoding::CivilMicros, TimestampEncoding::CivilMillis)
        | (TimestampEncoding::EpochMicros, TimestampEncoding::EpochMillis) => {
            Some(val.div_euclid(1_000))
        }
        (TimestampEncoding::CivilMicros, TimestampEncoding::CivilNanos)
        | (TimestampEncoding::EpochMicros, TimestampEncoding::EpochNanos) => {
            val.checked_mul(1_000)
        }
        (TimestampEncoding::EpochMicros, TimestampEncoding::CivilMicros)
        | (TimestampEncoding::CivilMicros, TimestampEncoding::EpochMicros) => Some(val),
        _ => None,
    }
}

/// Infers a string timestamp encoding across a sample of non-null string cells.
/// Returns `Some((encoding, has_subsec))` when `>= 90%` of non-empty samples match consistently.
pub fn infer_column_timestamp_encoding_str(
    col_name: &str,
    samples: &[&str],
) -> Option<(TimestampEncoding, bool)> {
    if samples.is_empty() || has_non_time_column_hint(col_name) {
        return None;
    }

    let mut candidate: Option<TimestampEncoding> = None;
    let mut matched = 0usize;
    let mut total = 0usize;
    let mut any_subsec = false;

    for &raw in samples.iter().take(128) {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        total += 1;
        if let Some((enc, _, has_subsec)) = parse_any_timestamp_str(t) {
            match candidate {
                None => {
                    candidate = Some(enc);
                    matched += 1;
                    any_subsec |= has_subsec;
                }
                Some(prev) if prev == enc => {
                    matched += 1;
                    any_subsec |= has_subsec;
                }
                Some(TimestampEncoding::CivilMicros) if enc == TimestampEncoding::EpochMicros => {
                    candidate = Some(TimestampEncoding::EpochMicros);
                    matched += 1;
                    any_subsec |= has_subsec;
                }
                Some(TimestampEncoding::EpochMicros) if enc == TimestampEncoding::CivilMicros => {
                    matched += 1;
                    any_subsec |= has_subsec;
                }
                Some(_) => return None,
            }
        }
    }

    if total > 0 && matched * 10 >= total * 9 {
        candidate.map(|enc| (enc, any_subsec))
    } else {
        None
    }
}

/// Howard Hinnant's exact `civil_from_days` algorithm: converts days since `1970-01-01` to `(year, month, day)`.
#[inline]
pub const fn civil_from_days(days_since_1970: i64) -> (i32, u32, u32) {
    let z = days_since_1970 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year as i32, m as u32, d as u32)
}

fn format_epoch_parts(epoch_secs: i64, subsec_nanos: u32, precision: u8, tz: DisplayTimezone) -> String {
    let local_secs = epoch_secs.saturating_add(tz.offset_seconds());
    let days = local_secs.div_euclid(86_400);
    let secs_of_day = local_secs.rem_euclid(86_400) as u32;
    let (year, month, day) = civil_from_days(days);
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    match precision {
        0 => format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}"),
        3 => {
            let ms = subsec_nanos / 1_000_000;
            format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}.{ms:03}")
        }
        6 => {
            let us = subsec_nanos / 1_000;
            format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}.{us:06}")
        }
        _ => {
            format!(
                "{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}.{subsec_nanos:09}"
            )
        }
    }
}

/// Formats an integer value according to a known `TimestampEncoding` and `DisplayTimezone`.
/// Falls back to raw integer string if out-of-range for a calendar encoding.
pub fn format_timestamp_i64(value: i64, encoding: TimestampEncoding, tz: DisplayTimezone) -> String {
    match encoding {
        TimestampEncoding::EpochSec => format_epoch_parts(value, 0, 0, tz),
        TimestampEncoding::EpochMillis => {
            let secs = value.div_euclid(1_000);
            let ms = value.rem_euclid(1_000) as u32;
            format_epoch_parts(secs, ms * 1_000_000, 3, tz)
        }
        TimestampEncoding::EpochMicros => {
            let secs = value.div_euclid(1_000_000);
            let us = value.rem_euclid(1_000_000) as u32;
            format_epoch_parts(secs, us * 1_000, 6, tz)
        }
        TimestampEncoding::EpochNanos => {
            let secs = value.div_euclid(1_000_000_000);
            let ns = value.rem_euclid(1_000_000_000) as u32;
            if ns == 0 {
                format_epoch_parts(secs, 0, 0, tz)
            } else if ns % 1_000_000 == 0 {
                format_epoch_parts(secs, ns, 3, tz)
            } else if ns % 1_000 == 0 {
                format_epoch_parts(secs, ns, 6, tz)
            } else {
                format_epoch_parts(secs, ns, 9, tz)
            }
        }
        TimestampEncoding::CivilSec => format_epoch_parts(value, 0, 0, DisplayTimezone::Utc),
        TimestampEncoding::CivilMillis => {
            let secs = value.div_euclid(1_000);
            let ms = value.rem_euclid(1_000) as u32;
            format_epoch_parts(secs, ms * 1_000_000, 3, DisplayTimezone::Utc)
        }
        TimestampEncoding::CivilMicros => {
            let secs = value.div_euclid(1_000_000);
            let us = value.rem_euclid(1_000_000) as u32;
            format_epoch_parts(secs, us * 1_000, 6, DisplayTimezone::Utc)
        }
        TimestampEncoding::CivilNanos => {
            let secs = value.div_euclid(1_000_000_000);
            let ns = value.rem_euclid(1_000_000_000) as u32;
            if ns == 0 {
                format_epoch_parts(secs, 0, 0, DisplayTimezone::Utc)
            } else if ns % 1_000_000 == 0 {
                format_epoch_parts(secs, ns, 3, DisplayTimezone::Utc)
            } else if ns % 1_000 == 0 {
                format_epoch_parts(secs, ns, 6, DisplayTimezone::Utc)
            } else {
                format_epoch_parts(secs, ns, 9, DisplayTimezone::Utc)
            }
        }
        TimestampEncoding::EpochDays => {
            let (year, month, day) = civil_from_days(value);
            format!("{year:04}-{month:02}-{day:02}")
        }
        TimestampEncoding::CalendarDate8 => {
            if detect_timestamp_encoding(value, true) == Some(TimestampEncoding::CalendarDate8) {
                let y = value / 10_000;
                let m = (value / 100) % 100;
                let d = value % 100;
                format!("{y:04}-{m:02}-{d:02}")
            } else {
                value.to_string()
            }
        }
        TimestampEncoding::CalendarMinute12 => {
            if detect_timestamp_encoding(value, true) == Some(TimestampEncoding::CalendarMinute12) {
                let ymd = value / 10_000;
                let hm = value % 10_000;
                let y = ymd / 10_000;
                let m = (ymd / 100) % 100;
                let d = ymd % 100;
                let hh = hm / 100;
                let mm = hm % 100;
                format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
            } else {
                value.to_string()
            }
        }
        TimestampEncoding::CalendarSecond14 => {
            if detect_timestamp_encoding(value, true) == Some(TimestampEncoding::CalendarSecond14) {
                let ymd = value / 1_000_000;
                let hms = value % 1_000_000;
                let y = ymd / 10_000;
                let m = (ymd / 100) % 100;
                let d = ymd % 100;
                let hh = hms / 10_000;
                let mm = (hms / 100) % 100;
                let ss = hms % 100;
                format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02}")
            } else {
                value.to_string()
            }
        }
        TimestampEncoding::CalendarMillis17 => {
            if detect_timestamp_encoding(value, true) == Some(TimestampEncoding::CalendarMillis17) {
                let ymdhms = value / 1_000;
                let ms = value % 1_000;
                let ymd = ymdhms / 1_000_000;
                let hms = ymdhms % 1_000_000;
                let y = ymd / 10_000;
                let m = (ymd / 100) % 100;
                let d = ymd % 100;
                let hh = hms / 10_000;
                let mm = (hms / 100) % 100;
                let ss = hms % 100;
                format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02}.{ms:03}")
            } else {
                value.to_string()
            }
        }
        TimestampEncoding::TimeOfDayMillis9 => {
            if let Some((hh, mm, ss, ms)) = validate_hms_ms(value) {
                format!("{hh:02}:{mm:02}:{ss:02}:{ms:03}")
            } else if value == 240_000_000 {
                "24:00:00:000".to_string()
            } else if (240_000..240_060).contains(&value) {
                format!("24:00:{:02}:000", value % 100)
            } else {
                value.to_string()
            }
        }
        TimestampEncoding::TimeOfDayMicros => {
            if (0..=86_400_000_000).contains(&value) {
                let total_secs = value / 1_000_000;
                let us = (value % 1_000_000) as u32;
                let hh = total_secs / 3_600;
                let mm = (total_secs % 3_600) / 60;
                let ss = total_secs % 60;
                if us == 0 {
                    format!("{hh:02}:{mm:02}:{ss:02}")
                } else if us % 1_000 == 0 {
                    format!("{hh:02}:{mm:02}:{ss:02}.{:03}", us / 1_000)
                } else {
                    format!("{hh:02}:{mm:02}:{ss:02}.{us:06}")
                }
            } else {
                value.to_string()
            }
        }
        TimestampEncoding::WtBarMinute => {
            if value <= 0 {
                return value.to_string();
            }
            if value <= 2400 {
                let hh = (value / 100) as u32;
                let mm = (value % 100) as u32;
                if hh <= 24 && mm <= 59 && !(hh == 24 && mm > 0) {
                    return format!("{hh:02}:{mm:02}");
                }
            }
            let year_part = value / 100_000_000;
            let year = if year_part >= 1900 {
                year_part as i32
            } else {
                (1990 + year_part) as i32
            };
            let rest = value % 100_000_000;
            let m = (rest / 1_000_000) as u32;
            let d = ((rest / 10_000) % 100) as u32;
            let hh = ((rest / 100) % 100) as u32;
            let mm = (rest % 100) as u32;
            if validate_ymd(year, m, d) && hh <= 24 && mm <= 59 {
                format!("{year:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
            } else {
                value.to_string()
            }
        }
    }
}

/// Decodes fixed-length or variable-length bytes:
/// 1. Truncates at the first C-style NUL byte (`0x00`) to handle zero-padded NumPy `|S` and C/CTP `char[N]` structs.
/// 2. Attempts zero-copy UTF-8 decoding first.
/// 3. Automatically falls back to `encoding_rs::GBK` for Chinese futures/equity exchange strings.
pub fn decode_bytes_utf8_or_gbk(bytes: &[u8]) -> Cow<'_, str> {
    let slice = match bytes.iter().position(|&b| b == 0) {
        Some(nul_pos) => &bytes[..nul_pos],
        None => bytes,
    };

    if slice.is_empty() {
        return Cow::Borrowed("");
    }

    if let Ok(utf8) = std::str::from_utf8(slice) {
        return Cow::Borrowed(utf8);
    }

    let (decoded, _, _) = GBK.decode(slice);
    decoded
}

fn trim_decimal_trailing_zeros(mut s: String) -> String {
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" {
        return "0".to_string();
    }
    s
}

fn trim_scientific_zeros(raw_exp: String) -> String {
    if let Some((mantissa, exp)) = raw_exp.split_once('e') {
        let clean_mantissa = trim_decimal_trailing_zeros(mantissa.to_string());
        format!("{clean_mantissa}e{exp}")
    } else {
        raw_exp
    }
}

/// Formats an `f64` value, stripping IEEE-754 binary mantissa noise (e.g. `0.30000000000000004` -> `"0.3"`)
/// while preserving up to 14 significant digits in normal mode, or full round-trip precision in `raw_mode`.
pub fn format_f64_value(value: f64, raw_mode: bool) -> (String, Option<ValueBadge>) {
    if value.is_nan() {
        return ("NaN".to_string(), Some(ValueBadge::NaN));
    }
    if value.is_infinite() {
        return if value.is_sign_positive() {
            ("Inf".to_string(), Some(ValueBadge::PosInf))
        } else {
            ("-Inf".to_string(), Some(ValueBadge::NegInf))
        };
    }

    if raw_mode {
        // Preserve full round-trip representation including `.0` or binary noise
        let mut s = value.to_string();
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            s.push_str(".0");
        }
        return (s, None);
    }

    if value == 0.0 {
        return ("0".to_string(), None);
    }

    let abs = value.abs();
    // Exact integer within 53-bit mantissa: zero fractional noise
    if value.fract() == 0.0 && abs < 9_007_199_254_740_992.0 {
        return ((value as i64).to_string(), None);
    }

    if (1e-6..1e15).contains(&abs) {
        let mag = abs.log10().floor() as i32;
        let decimals = (13 - mag).clamp(0, 15) as usize;
        let formatted = format!("{value:.decimals$}");
        (trim_decimal_trailing_zeros(formatted), None)
    } else {
        let formatted = format!("{value:.13e}");
        (trim_scientific_zeros(formatted), None)
    }
}

/// Formats an `f32` value, stripping 32-bit mantissa noise (`~7` decimal digits) in normal mode.
pub fn format_f32_value(value: f32, raw_mode: bool) -> (String, Option<ValueBadge>) {
    if value.is_nan() {
        return ("NaN".to_string(), Some(ValueBadge::NaN));
    }
    if value.is_infinite() {
        return if value.is_sign_positive() {
            ("Inf".to_string(), Some(ValueBadge::PosInf))
        } else {
            ("-Inf".to_string(), Some(ValueBadge::NegInf))
        };
    }

    if raw_mode {
        let mut s = value.to_string();
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            s.push_str(".0");
        }
        return (s, None);
    }

    if value == 0.0 {
        return ("0".to_string(), None);
    }

    let abs = value.abs();
    if value.fract() == 0.0 && abs < 16_777_216.0 {
        return ((value as i64).to_string(), None);
    }

    let val64 = f64::from(value);
    if (1e-5..1e9).contains(&abs) {
        let mag = abs.log10().floor() as i32;
        let decimals = (5 - mag).clamp(0, 8) as usize;
        let formatted = format!("{val64:.decimals$}");
        (trim_decimal_trailing_zeros(formatted), None)
    } else {
        let formatted = format!("{val64:.5e}");
        (trim_scientific_zeros(formatted), None)
    }
}

/// Truncates a UTF-8 string safely on character boundaries (never panicking on multi-byte CJK chars).
/// If `s` exceeds `max_chars` Unicode scalar values, truncates to `keep_chars` and appends `suffix_with_byte_len`.
pub fn truncate_utf8_preview(s: &str, max_chars: usize, include_byte_len: bool) -> String {
    let mut char_indices = s.char_indices();
    if let Some((byte_cut, _)) = char_indices.nth(max_chars) {
        let prefix = &s[..byte_cut];
        if include_byte_len {
            format!("{prefix}... ({} bytes)", s.len())
        } else {
            format!("{prefix}...")
        }
    } else {
        s.to_string()
    }
}

/// Formats any `CellRef` using its `ColumnSchema` and user `FormatOptions`.
pub fn format_cell(cell: CellRef<'_>, schema: &ColumnSchema, opts: FormatOptions) -> FormattedCell {
    match cell {
        CellRef::Null => FormattedCell {
            text: "Null".to_string(),
            badge: Some(ValueBadge::Null),
            is_numeric_or_time: false,
        },
        CellRef::Bool(b) => FormattedCell {
            text: if b { "true" } else { "false" }.to_string(),
            badge: None,
            is_numeric_or_time: false,
        },
        CellRef::Int64(v) => {
            if !opts.raw_mode {
                if let Some(enc) = schema.effective_timestamp_encoding() {
                    return FormattedCell {
                        text: format_timestamp_i64(v, enc, opts.timezone),
                        badge: None,
                        is_numeric_or_time: true,
                    };
                }
            }
            FormattedCell {
                text: v.to_string(),
                badge: None,
                is_numeric_or_time: true,
            }
        }
        CellRef::UInt64(v) => {
            if !opts.raw_mode {
                if let (Some(enc), Ok(vi64)) = (schema.effective_timestamp_encoding(), i64::try_from(v)) {
                    return FormattedCell {
                        text: format_timestamp_i64(vi64, enc, opts.timezone),
                        badge: None,
                        is_numeric_or_time: true,
                    };
                }
            }
            FormattedCell {
                text: v.to_string(),
                badge: None,
                is_numeric_or_time: true,
            }
        }
        CellRef::Float64(v) => {
            if !opts.raw_mode && v.is_finite() && v.fract() == 0.0 && v.abs() < 9_007_199_254_740_992.0
            {
                if let Some(enc) = schema.effective_timestamp_encoding() {
                    return FormattedCell {
                        text: format_timestamp_i64(v as i64, enc, opts.timezone),
                        badge: None,
                        is_numeric_or_time: true,
                    };
                }
            }
            let (text, badge) = format_f64_value(v, opts.raw_mode);
            FormattedCell {
                text,
                badge,
                is_numeric_or_time: true,
            }
        }
        CellRef::Float32(v) => {
            let (text, badge) = format_f32_value(v, opts.raw_mode);
            FormattedCell {
                text,
                badge,
                is_numeric_or_time: true,
            }
        }
        CellRef::Str(s) => FormattedCell {
            text: s.to_string(),
            badge: None,
            is_numeric_or_time: schema.effective_timestamp_encoding().is_some(),
        },
        CellRef::Bytes(b) => {
            if opts.raw_mode {
                let hex = b
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                FormattedCell {
                    text: format!("0x[{hex}]"),
                    badge: None,
                    is_numeric_or_time: true,
                }
            } else {
                FormattedCell {
                    text: decode_bytes_utf8_or_gbk(b).into_owned(),
                    badge: None,
                    is_numeric_or_time: false,
                }
            }
        }
    }
}

/// Serializes a rectangular selection of a `TableSlice` into Excel-compatible TSV (`\t` + `\r\n`).
pub fn format_slice_as_tsv(
    slice: &TableSlice,
    schemas: &[ColumnSchema],
    local_rows: std::ops::Range<usize>,
    local_cols: &[usize],
    include_headers: bool,
    opts: FormatOptions,
) -> String {
    let mut out = String::new();

    if include_headers {
        for (i, &col_pos) in local_cols.iter().enumerate() {
            if i > 0 {
                out.push('\t');
            }
            if let Some(&global_col) = slice.col_indices.get(col_pos) {
                if let Some(schema) = schemas.get(global_col) {
                    out.push_str(&schema.name);
                }
            }
        }
        out.push_str("\r\n");
    }

    let end_row = local_rows.end.min(slice.row_count);
    for row in local_rows.start..end_row {
        for (i, &col_pos) in local_cols.iter().enumerate() {
            if i > 0 {
                out.push('\t');
            }
            let Some(col_data) = slice.columns.get(col_pos) else {
                continue;
            };
            let Some(&global_col) = slice.col_indices.get(col_pos) else {
                continue;
            };
            let Some(schema) = schemas.get(global_col) else {
                continue;
            };
            let cell = col_data.cell_at(row);
            if matches!(cell, CellRef::Null) {
                continue;
            }
            let formatted = format_cell(cell, schema, opts);
            // Escape embedded tabs/newlines so Excel cells stay aligned
            let clean = formatted.text.replace(['\t', '\r', '\n'], " ");
            out.push_str(&clean);
        }
        out.push_str("\r\n");
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ColumnRole, LogicalType};

    fn sample_schema(name: &str, inferred_timestamp: Option<TimestampEncoding>) -> ColumnSchema {
        ColumnSchema {
            index: 0,
            name: name.to_string(),
            raw_type: "int64".to_string(),
            logical_type: LogicalType::Int64,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp,
            stats: None,
        }
    }

    #[test]
    fn formats_unix_epoch_10_13_16_19_in_utc8_and_utc() {
        // 2026-12-04 06:59:30 UTC == 2026-12-04 14:59:30 UTC+8
        // 2026-12-04 00:00:00 UTC = 1_796_342_400
        // + 6*3600 + 59*60 + 30 = +25_170 -> 1_796_367_570
        let sec = 1_796_367_570_i64;
        let ms = sec * 1_000 + 500;
        let us = sec * 1_000_000 + 500_250;
        let ns = sec * 1_000_000_000 + 500_250_125;

        assert_eq!(
            detect_timestamp_encoding(sec, true),
            Some(TimestampEncoding::EpochSec)
        );
        assert_eq!(
            detect_timestamp_encoding(ms, false),
            Some(TimestampEncoding::EpochMillis)
        );
        assert_eq!(
            detect_timestamp_encoding(us, false),
            Some(TimestampEncoding::EpochMicros)
        );
        assert_eq!(
            detect_timestamp_encoding(ns, false),
            Some(TimestampEncoding::EpochNanos)
        );

        assert_eq!(
            format_timestamp_i64(sec, TimestampEncoding::EpochSec, DisplayTimezone::UtcPlus8),
            "2026-12-04 14:59:30"
        );
        assert_eq!(
            format_timestamp_i64(sec, TimestampEncoding::EpochSec, DisplayTimezone::Utc),
            "2026-12-04 06:59:30"
        );
        assert_eq!(
            format_timestamp_i64(ms, TimestampEncoding::EpochMillis, DisplayTimezone::UtcPlus8),
            "2026-12-04 14:59:30.500"
        );
        assert_eq!(
            format_timestamp_i64(us, TimestampEncoding::EpochMicros, DisplayTimezone::UtcPlus8),
            "2026-12-04 14:59:30.500250"
        );
        assert_eq!(
            format_timestamp_i64(ns, TimestampEncoding::EpochNanos, DisplayTimezone::UtcPlus8),
            "2026-12-04 14:59:30.500250125"
        );
    }

    #[test]
    fn formats_decimal_calendar_8_12_14_17_with_range_validation() {
        assert_eq!(
            detect_timestamp_encoding(20261204, false),
            Some(TimestampEncoding::CalendarDate8)
        );
        assert_eq!(
            format_timestamp_i64(
                20261204,
                TimestampEncoding::CalendarDate8,
                DisplayTimezone::UtcPlus8
            ),
            "2026-12-04"
        );

        assert_eq!(
            detect_timestamp_encoding(202612041459, false),
            Some(TimestampEncoding::CalendarMinute12)
        );
        assert_eq!(
            format_timestamp_i64(
                202612041459,
                TimestampEncoding::CalendarMinute12,
                DisplayTimezone::UtcPlus8
            ),
            "2026-12-04 14:59"
        );

        assert_eq!(
            detect_timestamp_encoding(20261204145930, false),
            Some(TimestampEncoding::CalendarSecond14)
        );
        assert_eq!(
            format_timestamp_i64(
                20261204145930,
                TimestampEncoding::CalendarSecond14,
                DisplayTimezone::UtcPlus8
            ),
            "2026-12-04 14:59:30"
        );

        assert_eq!(
            detect_timestamp_encoding(20261204145930500, false),
            Some(TimestampEncoding::CalendarMillis17)
        );
        assert_eq!(
            format_timestamp_i64(
                20261204145930500,
                TimestampEncoding::CalendarMillis17,
                DisplayTimezone::UtcPlus8
            ),
            "2026-12-04 14:59:30.500"
        );

        // Leap year check: 2024-02-29 valid, 2026-02-29 invalid!
        assert_eq!(
            detect_timestamp_encoding(20240229, false),
            Some(TimestampEncoding::CalendarDate8)
        );
        assert_eq!(detect_timestamp_encoding(20260229, true), None);
        assert_eq!(detect_timestamp_encoding(20261301, true), None);
        assert_eq!(detect_timestamp_encoding(202612042400, true), None);
        assert_eq!(detect_timestamp_encoding(20261204146030, true), None);
    }

    #[test]
    fn column_inference_respects_name_hints_and_raw_mode_toggle() {
        let samples_sec = [1_796_367_570_i64, 1_796_367_571, 1_796_367_572];
        // With time column hint -> EpochSec
        assert_eq!(
            infer_column_timestamp_encoding_i64("update_time", &samples_sec),
            Some(TimestampEncoding::EpochSec)
        );
        // With volume column hint -> never treated as timestamp even if 8-digit
        assert_eq!(
            infer_column_timestamp_encoding_i64("volume", &[20261204, 20261205]),
            None
        );
        // Unnamed HDF5 matrix col_0 with 17-digit calendar integer -> inferred automatically
        assert_eq!(
            infer_column_timestamp_encoding_f64("col_0", &[20261204.0, 20261205.0]),
            Some(TimestampEncoding::CalendarDate8)
        );

        let schema = sample_schema("ts", Some(TimestampEncoding::CalendarMillis17));
        let normal = format_cell(
            CellRef::Int64(20261204145930500),
            &schema,
            FormatOptions::default(),
        );
        assert_eq!(normal.text, "2026-12-04 14:59:30.500");

        let raw = format_cell(
            CellRef::Int64(20261204145930500),
            &schema,
            FormatOptions {
                raw_mode: true,
                timezone: DisplayTimezone::UtcPlus8,
            },
        );
        assert_eq!(raw.text, "20261204145930500");

        // Intraday `HHMMSSmmm` tick time (e.g. `time`: 145957500 -> 14:59:57:500)
        let tick_times = [90_000_500_i64, 145_957_500, 210_000_000, 500];
        assert_eq!(
            infer_column_timestamp_encoding_i64("time", &tick_times),
            Some(TimestampEncoding::TimeOfDayMillis9)
        );
        let tick_schema = sample_schema("time", Some(TimestampEncoding::TimeOfDayMillis9));
        assert_eq!(
            format_cell(CellRef::Int64(145_957_500), &tick_schema, FormatOptions::default()).text,
            "14:59:57:500"
        );
        assert_eq!(
            format_cell(CellRef::Int64(90_000_500), &tick_schema, FormatOptions::default()).text,
            "09:00:00:500"
        );
        assert_eq!(
            format_cell(CellRef::Int64(500), &tick_schema, FormatOptions::default()).text,
            "00:00:00:500"
        );
        assert_eq!(
            format_cell(
                CellRef::Int64(145_957_500),
                &tick_schema,
                FormatOptions {
                    raw_mode: true,
                    timezone: DisplayTimezone::UtcPlus8,
                }
            )
            .text,
            "145957500"
        );

        // WonderTrader `(YYYY - 1990) * 100_000_000 + MMDDHHMM` bar time
        let wt_schema = sample_schema("time", Some(TimestampEncoding::WtBarMinute));
        assert_eq!(
            format_cell(CellRef::Int64(2_004_160_916), &wt_schema, FormatOptions::default()).text,
            "2010-04-16 09:16"
        );
        assert_eq!(
            format_cell(CellRef::Int64(3_611_261_500), &wt_schema, FormatOptions::default()).text,
            "2026-11-26 15:00"
        );
        assert_eq!(
            format_cell(
                CellRef::Int64(3_611_261_500),
                &wt_schema,
                FormatOptions {
                    raw_mode: true,
                    timezone: DisplayTimezone::UtcPlus8,
                }
            )
            .text,
            "3611261500"
        );
    }

    #[test]
    fn decodes_utf8_and_gbk_fixed_bytes_with_nul_padding() {
        // UTF-8 with trailing NULs
        let utf8_bytes = b"rb2505\0\0\0\0";
        assert_eq!(decode_bytes_utf8_or_gbk(utf8_bytes), "rb2505");

        // GBK encoded "螺纹钢2505" followed by C-struct NUL + uninitialized stack bytes 0xCC
        let (gbk_encoded, _, _) = GBK.encode("螺纹钢2505");
        let mut c_struct_buf = gbk_encoded.into_owned();
        c_struct_buf.extend_from_slice(&[0x00, 0xCC, 0xCC, 0xFF]);
        assert_eq!(decode_bytes_utf8_or_gbk(&c_struct_buf), "螺纹钢2505");
    }

    #[test]
    fn strips_float_mantissa_noise_and_badges_special_values() {
        let noisy = 0.1_f64 + 0.2_f64;
        assert_eq!(format_f64_value(noisy, false), ("0.3".to_string(), None));
        let (raw_str, badge) = format_f64_value(noisy, true);
        assert!(raw_str.starts_with("0.30000000000000004"));
        assert_eq!(badge, None);

        assert_eq!(
            format_f64_value(3521.2000000000003, false),
            ("3521.2".to_string(), None)
        );
        assert_eq!(
            format_f64_value(123_456_789_012.34, false),
            ("123456789012.34".to_string(), None)
        );
        assert_eq!(
            format_f64_value(f64::NAN, false),
            ("NaN".to_string(), Some(ValueBadge::NaN))
        );
        assert_eq!(
            format_f64_value(f64::INFINITY, false),
            ("Inf".to_string(), Some(ValueBadge::PosInf))
        );
        assert_eq!(
            format_f64_value(f64::NEG_INFINITY, false),
            ("-Inf".to_string(), Some(ValueBadge::NegInf))
        );
    }

    #[test]
    fn civil_timestamps_ignore_timezone_toggle_and_compact_strings_and_utf8_truncation_are_safe() {
        use crate::{ColumnData, ColumnRole, CompactStringBuilder, LogicalType};

        // 1. Timezone-naive CivilMillis displays identical wall-clock calendar time in UTC+8 and UTC
        let civil_ms: i64 = 1_796_377_170_500; // 2026-12-04 09:39:30.500 civil epoch
        let civil_schema = sample_schema("dt_naive", Some(TimestampEncoding::CivilMillis));
        let utc8 = FormatOptions {
            raw_mode: false,
            timezone: DisplayTimezone::UtcPlus8,
        };
        let utc0 = FormatOptions {
            raw_mode: false,
            timezone: DisplayTimezone::Utc,
        };
        assert_eq!(
            format_cell(CellRef::Int64(civil_ms), &civil_schema, utc8).text,
            "2026-12-04 09:39:30.500"
        );
        assert_eq!(
            format_cell(CellRef::Int64(civil_ms), &civil_schema, utc0).text,
            "2026-12-04 09:39:30.500"
        );

        // Whereas timezone-aware EpochMillis shifts by +8h when toggled
        let epoch_schema = sample_schema("dt_tz", Some(TimestampEncoding::EpochMillis));
        assert_eq!(
            format_cell(CellRef::Int64(civil_ms), &epoch_schema, utc0).text,
            "2026-12-04 09:39:30.500"
        );
        assert_eq!(
            format_cell(CellRef::Int64(civil_ms), &epoch_schema, utc8).text,
            "2026-12-04 17:39:30.500"
        );

        // 2. LogicalType::Date without explicit `inferred_timestamp` still formats via `effective_timestamp_encoding`
        let date_schema = ColumnSchema {
            index: 0,
            name: "trade_date".to_string(),
            raw_type: "DATE".to_string(),
            logical_type: LogicalType::Date32,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        };
        assert_eq!(
            format_cell(CellRef::Int64(20_791), &date_schema, utc8).text,
            "2026-12-04"
        );

        // 3. UTF-8 char-boundary-safe truncation on multi-byte CJK text
        let cjk = "量化行情数据测试_螺纹钢主力合约RB2605";
        let preview = truncate_utf8_preview(cjk, 8, true);
        assert!(preview.starts_with("量化行情数据测试... ("));

        // 4. CompactStringBuilder + ValidityBitmap round-trip
        let mut builder = CompactStringBuilder::with_capacity(4, 32);
        builder.push_str("IF2612");
        builder.push_null();
        builder.push_str("IM2612");
        builder.push_str("");
        let col = builder.finish();
        assert!(matches!(col, ColumnData::CompactStrings { .. }));
        assert_eq!(col.len(), 4);
        assert_eq!(col.cell_at(0), CellRef::Str("IF2612"));
        assert_eq!(col.cell_at(1), CellRef::Null);
        assert_eq!(col.cell_at(2), CellRef::Str("IM2612"));
        assert_eq!(col.cell_at(3), CellRef::Str(""));
    }

    #[test]
    fn parses_string_time_of_day_colon_micros_and_iso_datetimes() {
        // CFFEX L2 .log format: `HH:MM:SS:mmm:uuu` and `HH:MM:SS`
        let (enc, us, has_subsec) =
            parse_any_timestamp_str("09:29:08:694:595").expect("parse CFFEX colon micros");
        assert_eq!(enc, TimestampEncoding::TimeOfDayMicros);
        assert!(has_subsec);
        assert_eq!(us, (9 * 3600 + 29 * 60 + 8) * 1_000_000 + 694_595);
        assert_eq!(
            format_timestamp_i64(us, TimestampEncoding::TimeOfDayMicros, DisplayTimezone::UtcPlus8),
            "09:29:08.694595"
        );

        let (enc_s, sec_us, has_subsec_s) =
            parse_any_timestamp_str("09:29:00").expect("parse HH:MM:SS");
        assert_eq!(enc_s, TimestampEncoding::TimeOfDayMicros);
        assert!(!has_subsec_s);
        assert_eq!(
            format_timestamp_i64(sec_us, TimestampEncoding::TimeOfDayMicros, DisplayTimezone::Utc),
            "09:29:00"
        );

        // ISO civil datetime & date round-trip
        assert_eq!(civil_from_days(days_from_civil(2024, 5, 31)), (2024, 5, 31));
        assert_eq!(civil_from_days(days_from_civil(2000, 2, 29)), (2000, 2, 29));
        let (dt_enc, dt_us, dt_sub) =
            parse_any_timestamp_str("2024-05-31 09:29:08.694595").expect("parse ISO datetime");
        assert_eq!(dt_enc, TimestampEncoding::CivilMicros);
        assert!(dt_sub);
        assert_eq!(
            format_timestamp_i64(dt_us, dt_enc, DisplayTimezone::UtcPlus8),
            "2024-05-31 09:29:08.694595"
        );

        // Column inference on unnamed `col_27`
        assert_eq!(
            infer_column_timestamp_encoding_str(
                "col_27",
                &["09:29:08:694:595", "09:29:08:694:632", "09:29:08:694:642"]
            ),
            Some((TimestampEncoding::TimeOfDayMicros, true))
        );
        assert_eq!(
            infer_column_timestamp_encoding_str("col_0", &["HO2406-C-1950", "HO2406-C-2000"]),
            None
        );
    }
}
