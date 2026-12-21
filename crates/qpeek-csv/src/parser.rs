use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use qpeek_core::{
    has_symbol_column_hint, has_time_column_hint, infer_column_timestamp_encoding_f64,
    infer_column_timestamp_encoding_i64, infer_column_timestamp_encoding_str, ColumnData,
    ColumnRole, ColumnSchema, CompactStringBuilder, CsvDelimiterChoice, LogicalType,
    TimestampEncoding,
};

/// Result of sniffing delimiter and header presence from sample records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SniffedDialect {
    pub delimiter: CsvDelimiterChoice,
    pub has_header: bool,
}

/// Splits one decoded UTF-8 logical record into fields according to `delimiter`.
///
/// Operating on decoded UTF-8 text guarantees that multi-byte CJK encodings
/// (`GB18030/GBK`, `Big5`, `Shift_JIS`) whose trail byte happens to be `0x7C ('|')`
/// are NEVER falsely split inside a CJK character.
pub fn split_record_fields(record: &str, delimiter: CsvDelimiterChoice) -> Vec<String> {
    let mut cows = Vec::new();
    split_record_fields_cow(record, delimiter, &mut cows);
    cows.into_iter().map(Cow::into_owned).collect()
}

/// Zero-allocation field splitter on unquoted CSV/TSV/Pipe/Semicolon/Whitespace lines!
/// Reuses `out` capacity across millions of records during chart scans and table page parses.
pub fn split_record_fields_cow<'a>(
    record: &'a str,
    delimiter: CsvDelimiterChoice,
    out: &mut Vec<Cow<'a, str>>,
) {
    out.clear();
    let line = strip_line_ending(record);
    match delimiter {
        CsvDelimiterChoice::None => out.push(Cow::Borrowed(line)),
        CsvDelimiterChoice::Whitespace => {
            if memchr::memchr(b'"', line.as_bytes()).is_none() {
                for tok in line.split(|c| c == ' ' || c == '\t').filter(|s| !s.is_empty()) {
                    out.push(Cow::Borrowed(tok));
                }
                if out.is_empty() {
                    out.push(Cow::Borrowed(""));
                }
            } else {
                out.extend(split_whitespace_fields(line).into_iter().map(Cow::Owned));
            }
        }
        CsvDelimiterChoice::Comma => split_char_delimited_cow(line, ',', out),
        CsvDelimiterChoice::Tab => split_char_delimited_cow(line, '\t', out),
        CsvDelimiterChoice::Pipe => split_char_delimited_cow(line, '|', out),
        CsvDelimiterChoice::Semicolon => split_char_delimited_cow(line, ';', out),
        CsvDelimiterChoice::Auto => split_char_delimited_cow(line, ',', out),
    }
}

fn split_char_delimited_cow<'a>(line: &'a str, sep: char, out: &mut Vec<Cow<'a, str>>) {
    let sep_byte = sep as u8;
    let bytes = line.as_bytes();
    if memchr::memchr(b'"', bytes).is_none() {
        let mut start = 0usize;
        for pos in memchr::memchr_iter(sep_byte, bytes) {
            out.push(Cow::Borrowed(&line[start..pos]));
            start = pos + 1;
        }
        out.push(Cow::Borrowed(&line[start..]));
    } else {
        out.extend(split_char_delimited(line, sep).into_iter().map(Cow::Owned));
    }
}

#[inline]
pub fn strip_line_ending(s: &str) -> &str {
    let s = s.strip_suffix('\n').unwrap_or(s);
    s.strip_suffix('\r').unwrap_or(s)
}

/// RFC-4180 quote-aware single-character delimiter splitter (fast ASCII byte path on UTF-8 str).
fn split_char_delimited(line: &str, sep: char) -> Vec<String> {
    let sep_byte = sep as u8;
    let bytes = line.as_bytes();

    // Fast path: no double quotes at all -> zero-escape slice splitting
    if memchr::memchr(b'"', bytes).is_none() {
        let mut fields = Vec::new();
        let mut start = 0usize;
        for pos in memchr::memchr_iter(sep_byte, bytes) {
            fields.push(line[start..pos].to_string());
            start = pos + 1;
        }
        fields.push(line[start..].to_string());
        return fields;
    }

    // Quote-aware RFC-4180 state machine
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut at_field_start = true;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    cur.push('"');
                    i += 2;
                } else {
                    in_quotes = false;
                    i += 1;
                }
            } else {
                // Copy full UTF-8 char safely
                let ch = line[i..].chars().next().unwrap();
                cur.push(ch);
                i += ch.len_utf8();
            }
        } else if b == b'"' && at_field_start {
            in_quotes = true;
            at_field_start = false;
            i += 1;
        } else if b == sep_byte {
            fields.push(std::mem::take(&mut cur));
            at_field_start = true;
            i += 1;
        } else {
            let ch = line[i..].chars().next().unwrap();
            cur.push(ch);
            if !matches!(ch, ' ' | '\t') {
                at_field_start = false;
            }
            i += ch.len_utf8();
        }
    }
    fields.push(cur);
    fields
}

/// Splits on runs of spaces/tabs while keeping double-quoted phrases intact.
fn split_whitespace_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut in_token = false;
    let bytes = line.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    cur.push('"');
                    i += 2;
                } else {
                    in_quotes = false;
                    i += 1;
                }
            } else {
                let ch = line[i..].chars().next().unwrap();
                cur.push(ch);
                i += ch.len_utf8();
            }
        } else if b == b' ' || b == b'\t' {
            if in_token {
                fields.push(std::mem::take(&mut cur));
                in_token = false;
            }
            i += 1;
        } else if b == b'"' && !in_token {
            in_quotes = true;
            in_token = true;
            i += 1;
        } else {
            let ch = line[i..].chars().next().unwrap();
            cur.push(ch);
            in_token = true;
            i += ch.len_utf8();
        }
    }
    if in_token || fields.is_empty() {
        fields.push(cur);
    }
    fields
}

/// Auto-sniffs the field delimiter and header row from decoded sample records.
pub fn sniff_dialect(
    sample_records: &[String],
    path: &Path,
    delim_override: CsvDelimiterChoice,
    header_override: Option<bool>,
) -> SniffedDialect {
    let non_empty: Vec<&str> = sample_records
        .iter()
        .map(|s| strip_line_ending(s))
        .filter(|s| !s.trim().is_empty())
        .take(64)
        .collect();

    let delimiter = if delim_override != CsvDelimiterChoice::Auto {
        delim_override
    } else {
        sniff_delimiter(&non_empty, path)
    };

    let has_header = match header_override {
        Some(forced) => forced,
        None => detect_has_header(&non_empty, delimiter),
    };

    SniffedDialect {
        delimiter,
        has_header,
    }
}

fn sniff_delimiter(lines: &[&str], path: &Path) -> CsvDelimiterChoice {
    if lines.is_empty() {
        return CsvDelimiterChoice::Comma;
    }

    let ext_lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|n| {
            let l = n.to_ascii_lowercase();
            let stem = l
                .strip_suffix(".gz")
                .or_else(|| l.strip_suffix(".zst"))
                .unwrap_or(&l);
            stem.rsplit_once('.').map(|(_, e)| e.to_string()).unwrap_or_default()
        })
        .unwrap_or_default();

    let candidates = [
        CsvDelimiterChoice::Comma,
        CsvDelimiterChoice::Tab,
        CsvDelimiterChoice::Pipe,
        CsvDelimiterChoice::Semicolon,
        CsvDelimiterChoice::Whitespace,
    ];

    let mut best_delim = CsvDelimiterChoice::None;
    let mut best_score = 0.0_f64;

    for cand in candidates {
        let mut counts: HashMap<usize, usize> = HashMap::new();
        let mut valid_lines = 0usize;
        let mut multi_col_lines = 0usize;

        for line in lines {
            let fields = split_record_fields(line, cand);
            let n = fields.len();
            *counts.entry(n).or_insert(0) += 1;
            valid_lines += 1;
            if n >= 2 {
                multi_col_lines += 1;
            }
        }

        if valid_lines == 0 || multi_col_lines == 0 {
            continue;
        }

        // Most frequent column count >= 2
        let Some((&mode_cols, &mode_freq)) = counts
            .iter()
            .filter(|(&cols, _)| cols >= 2)
            .max_by_key(|&(&cols, &freq)| (freq, cols))
        else {
            continue;
        };

        let consistency = (mode_freq as f64) / (valid_lines as f64);
        // Require high consistency (for 1-line files, require >= 2 cols)
        if valid_lines >= 3 && consistency < 0.72 {
            continue;
        }

        // Prefer structured delimiters (, \t | ;) over Whitespace when equally consistent,
        // because CSV/TSV fields often contain spaces inside timestamps or names!
        let struct_bonus = match cand {
            CsvDelimiterChoice::Comma => 1.18,
            CsvDelimiterChoice::Tab => 1.22,
            CsvDelimiterChoice::Pipe => 1.20,
            CsvDelimiterChoice::Semicolon => 1.12,
            CsvDelimiterChoice::Whitespace => 0.78,
            _ => 1.0,
        };

        let ext_bonus = match (ext_lower.as_str(), cand) {
            ("csv", CsvDelimiterChoice::Comma) => 1.15,
            ("tsv", CsvDelimiterChoice::Tab) => 1.25,
            _ => 1.0,
        };

        // Mild logarithmic reward for column count (capped so stray spaces don't beat real delimiters)
        let col_factor = (mode_cols.min(64) as f64).ln_1p();
        let score = consistency * consistency * 100.0 * struct_bonus * ext_bonus + col_factor * 6.0;

        if score > best_score {
            best_score = score;
            best_delim = cand;
        }
    }

    best_delim
}

/// Heuristically determines whether row 0 is a column header or already data.
fn detect_has_header(lines: &[&str], delimiter: CsvDelimiterChoice) -> bool {
    if delimiter == CsvDelimiterChoice::None || lines.len() < 2 {
        return false;
    }

    let first = split_record_fields(lines[0], delimiter);
    if first.is_empty() {
        return false;
    }

    // If any non-empty cell in row 0 looks purely numeric, date-like, or boolean, row 0 is data!
    let mut non_empty_first = 0usize;
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut duplicate_names = 0usize;

    for raw in &first {
        let cell = raw.trim();
        if cell.is_empty() {
            continue;
        }
        non_empty_first += 1;
        if parse_i64_cell(cell).is_some()
            || parse_f64_cell(cell).is_some()
            || parse_bool_cell(cell).is_some()
            || looks_like_timestamp_literal(cell)
        {
            return false;
        }
        // Very long prose cells (> 64 chars) are usually data/log lines, not column headers
        if cell.chars().count() > 64 {
            return false;
        }
        if !seen_names.insert(cell.to_ascii_lowercase()) {
            duplicate_names += 1;
        }
    }

    if non_empty_first == 0 || duplicate_names * 2 > non_empty_first {
        return false;
    }

    // Compare against subsequent rows: if rows 1.. contain numeric/date/bool values or matching column count
    let sample_data_rows = &lines[1..lines.len().min(20)];
    let mut any_typed_data_below = false;
    for line in sample_data_rows {
        let fields = split_record_fields(line, delimiter);
        for raw in &fields {
            let cell = raw.trim();
            if parse_i64_cell(cell).is_some()
                || parse_f64_cell(cell).is_some()
                || parse_bool_cell(cell).is_some()
                || looks_like_timestamp_literal(cell)
            {
                any_typed_data_below = true;
                break;
            }
        }
        if any_typed_data_below {
            break;
        }
    }

    // All-string CSV with unique short identifiers on row 0 is also commonly a header
    any_typed_data_below || first.len() >= 2
}

/// Checks if a cell is a null/missing sentinel (`""`, `"null"`, `"NA"`, `"N/A"`, `"None"`).
#[inline]
pub fn is_null_sentinel(cell: &str) -> bool {
    let t = cell.trim();
    t.is_empty()
        || t.eq_ignore_ascii_case("null")
        || t.eq_ignore_ascii_case("none")
        || t.eq_ignore_ascii_case("na")
        || t.eq_ignore_ascii_case("n/a")
}

#[inline]
pub fn is_nan_sentinel(cell: &str) -> bool {
    let t = cell.trim();
    t.eq_ignore_ascii_case("nan")
        || t.eq_ignore_ascii_case("inf")
        || t.eq_ignore_ascii_case("+inf")
        || t.eq_ignore_ascii_case("-inf")
        || t.eq_ignore_ascii_case("infinity")
        || t.eq_ignore_ascii_case("-infinity")
}

#[inline]
pub fn parse_i64_cell(cell: &str) -> Option<i64> {
    let t = cell.trim();
    if t.is_empty() {
        return None;
    }
    // Preserve leading-zero instrument codes like "000001" as Strings, not Int64!
    let digits = t.strip_prefix('-').or_else(|| t.strip_prefix('+')).unwrap_or(t);
    if digits.len() > 1 && digits.starts_with('0') {
        return None;
    }
    t.parse::<i64>().ok()
}

#[inline]
pub fn parse_f64_cell(cell: &str) -> Option<f64> {
    let t = cell.trim();
    if t.is_empty() {
        return None;
    }
    if t.eq_ignore_ascii_case("nan") {
        return Some(f64::NAN);
    }
    if t.eq_ignore_ascii_case("inf") || t.eq_ignore_ascii_case("+inf") || t.eq_ignore_ascii_case("infinity") {
        return Some(f64::INFINITY);
    }
    if t.eq_ignore_ascii_case("-inf") || t.eq_ignore_ascii_case("-infinity") {
        return Some(f64::NEG_INFINITY);
    }
    // Reject leading-zero integer codes like "000001" (without decimal point)
    let digits = t.strip_prefix('-').or_else(|| t.strip_prefix('+')).unwrap_or(t);
    if digits.len() > 1 && digits.starts_with('0') && !digits.as_bytes().get(1).is_some_and(|&b| b == b'.' || b == b'e' || b == b'E') {
        return None;
    }
    t.parse::<f64>().ok()
}

#[inline]
pub fn parse_bool_cell(cell: &str) -> Option<bool> {
    let t = cell.trim();
    if t.eq_ignore_ascii_case("true") {
        Some(true)
    } else if t.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn looks_like_timestamp_literal(cell: &str) -> bool {
    let b = cell.as_bytes();
    // YYYY-MM-DD... or YYYY/MM/DD...
    if b.len() >= 10
        && b[0..4].iter().all(|c| c.is_ascii_digit())
        && (b[4] == b'-' || b[4] == b'/')
        && b[5..7].iter().all(|c| c.is_ascii_digit())
        && (b[7] == b'-' || b[7] == b'/')
        && b[8..10].iter().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    // HH:MM:SS...
    if b.len() >= 8
        && b[0..2].iter().all(|c| c.is_ascii_digit())
        && b[2] == b':'
        && b[3..5].iter().all(|c| c.is_ascii_digit())
        && b[5] == b':'
        && b[6..8].iter().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    false
}

/// Infers `ColumnSchema` from optional header row and sample data rows.
pub fn infer_column_schemas(
    header_fields: Option<&[String]>,
    sample_rows: &[Vec<String>],
    delimiter: CsvDelimiterChoice,
) -> Vec<ColumnSchema> {
    if delimiter == CsvDelimiterChoice::None {
        return vec![ColumnSchema {
            index: 0,
            name: "line".to_string(),
            raw_type: "text".to_string(),
            logical_type: LogicalType::Utf8,
            role: ColumnRole::Regular,
            nullable: false,
            frozen_by_default: false,
            inferred_timestamp: None,
            stats: None,
        }];
    }

    let mut col_count = header_fields.map_or(0, |h| h.len());
    for row in sample_rows {
        col_count = col_count.max(row.len());
    }
    if col_count == 0 {
        return Vec::new();
    }

    let mut schemas = Vec::with_capacity(col_count);
    let has_explicit_header = header_fields.is_some();
    for col_idx in 0..col_count {
        let name = header_fields
            .and_then(|h| h.get(col_idx))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("col_{col_idx}"));

        let mut non_null = 0usize;
        let mut nullable = false;
        let mut all_int = true;
        let mut all_float = true;
        let mut all_bool = true;
        let mut int_samples = Vec::new();
        let mut float_samples = Vec::new();
        let mut str_samples: Vec<&str> = Vec::new();

        for row in sample_rows {
            let raw = row.get(col_idx).map(String::as_str).unwrap_or("");
            if is_null_sentinel(raw) {
                nullable = true;
                continue;
            }
            non_null += 1;
            if str_samples.len() < 128 {
                str_samples.push(raw);
            }

            if all_bool && parse_bool_cell(raw).is_none() {
                all_bool = false;
            }
            if all_int {
                if let Some(v) = parse_i64_cell(raw) {
                    int_samples.push(v);
                } else {
                    all_int = false;
                }
            }
            if all_float {
                if let Some(v) = parse_f64_cell(raw) {
                    float_samples.push(v);
                } else {
                    all_float = false;
                }
            }
        }

        let (logical_type, raw_type, inferred_timestamp) = if non_null == 0 {
            (LogicalType::Utf8, "string".to_string(), None)
        } else if all_bool {
            (LogicalType::Boolean, "bool".to_string(), None)
        } else if all_int {
            let ts = infer_column_timestamp_encoding_i64(&name, &int_samples);
            (LogicalType::Int64, "int64".to_string(), ts)
        } else if all_float {
            let ts = infer_column_timestamp_encoding_f64(&name, &float_samples);
            (LogicalType::Float64, "float64".to_string(), ts)
        } else if let Some((ts_enc, has_subsec)) =
            infer_column_timestamp_encoding_str(&name, &str_samples)
        {
            let label = match ts_enc {
                TimestampEncoding::TimeOfDayMicros if has_subsec => "time(us)",
                TimestampEncoding::TimeOfDayMicros => "time(s)",
                TimestampEncoding::EpochDays => "date",
                _ => "datetime",
            };
            (LogicalType::Utf8, label.to_string(), Some(ts_enc))
        } else {
            (LogicalType::Utf8, "string".to_string(), None)
        };

        // Preserve natural `col_0, col_1, ...` order in headerless logs/CSVs so distant time
        // columns like `col_27` aren't yanked to the far left ahead of `col_0`.
        let frozen_by_default = has_explicit_header
            && (inferred_timestamp.is_some()
                || has_time_column_hint(&name)
                || has_symbol_column_hint(&name));

        schemas.push(ColumnSchema {
            index: col_idx,
            name,
            raw_type,
            logical_type,
            role: ColumnRole::Regular,
            nullable,
            frozen_by_default,
            inferred_timestamp,
            stats: None,
        });
    }

    schemas
}

/// Parses a slice of decoded records into columnar `ColumnData` for the requested column indices.
///
/// Resilient against messy real-world CSV/TXT files: if an `Int64`/`Float64`/`Boolean` column
/// encounters an unexpected non-matching value on a later page, that page gracefully promotes
/// to `Float64` or `Strings` instead of failing the read.
pub fn parse_records_to_columns(
    records: &[String],
    delimiter: CsvDelimiterChoice,
    schemas: &[ColumnSchema],
    col_indices: &[usize],
) -> Vec<ColumnData> {
    let row_count = records.len();
    let mut split_rows: Vec<Vec<Cow<'_, str>>> = Vec::with_capacity(row_count);
    for rec in records {
        let mut fields = Vec::with_capacity(schemas.len());
        split_record_fields_cow(rec, delimiter, &mut fields);
        split_rows.push(fields);
    }

    let mut out = Vec::with_capacity(col_indices.len());
    for &col_idx in col_indices {
        let logical = schemas
            .get(col_idx)
            .map(|s| &s.logical_type)
            .unwrap_or(&LogicalType::Utf8);

        let col_data = match logical {
            LogicalType::Int64 => parse_int64_column(&split_rows, col_idx),
            LogicalType::Float64 | LogicalType::Float32 => parse_float64_column(&split_rows, col_idx),
            LogicalType::Boolean => parse_bool_column(&split_rows, col_idx),
            _ => parse_string_column(&split_rows, col_idx),
        };
        out.push(col_data);
    }
    out
}

fn parse_int64_column(rows: &[Vec<Cow<'_, str>>], col_idx: usize) -> ColumnData {
    let n = rows.len();
    let mut values = Vec::with_capacity(n);
    let mut validity = Vec::with_capacity(n);
    let mut any_null = false;
    let mut fallback_float = false;
    let mut fallback_str = false;

    for row in rows {
        let raw = row.get(col_idx).map(AsRef::as_ref).unwrap_or("");
        if is_null_sentinel(raw) {
            values.push(0);
            validity.push(false);
            any_null = true;
        } else if let Some(v) = parse_i64_cell(raw) {
            values.push(v);
            validity.push(true);
        } else if parse_f64_cell(raw).is_some() {
            fallback_float = true;
            break;
        } else {
            fallback_str = true;
            break;
        }
    }

    if fallback_str {
        return parse_string_column(rows, col_idx);
    }
    if fallback_float {
        return parse_float64_column(rows, col_idx);
    }

    ColumnData::Int64 {
        values,
        validity: if any_null { Some(validity) } else { None },
    }
}

fn parse_float64_column(rows: &[Vec<Cow<'_, str>>], col_idx: usize) -> ColumnData {
    let n = rows.len();
    let mut values = Vec::with_capacity(n);
    let mut validity = Vec::with_capacity(n);
    let mut any_null = false;

    for row in rows {
        let raw = row.get(col_idx).map(AsRef::as_ref).unwrap_or("");
        if is_null_sentinel(raw) {
            values.push(0.0);
            validity.push(false);
            any_null = true;
        } else if let Some(v) = parse_f64_cell(raw) {
            values.push(v);
            validity.push(true);
        } else {
            return parse_string_column(rows, col_idx);
        }
    }

    ColumnData::Float64 {
        values,
        validity: if any_null { Some(validity) } else { None },
    }
}

fn parse_bool_column(rows: &[Vec<Cow<'_, str>>], col_idx: usize) -> ColumnData {
    let n = rows.len();
    let mut values = Vec::with_capacity(n);
    let mut validity = Vec::with_capacity(n);
    let mut any_null = false;

    for row in rows {
        let raw = row.get(col_idx).map(AsRef::as_ref).unwrap_or("");
        if is_null_sentinel(raw) {
            values.push(false);
            validity.push(false);
            any_null = true;
        } else if let Some(v) = parse_bool_cell(raw) {
            values.push(v);
            validity.push(true);
        } else {
            return parse_string_column(rows, col_idx);
        }
    }

    ColumnData::Bool {
        values,
        validity: if any_null { Some(validity) } else { None },
    }
}

fn parse_string_column(rows: &[Vec<Cow<'_, str>>], col_idx: usize) -> ColumnData {
    let n = rows.len();
    let mut builder = CompactStringBuilder::with_capacity(n, n * 16);

    for row in rows {
        let raw = row.get(col_idx).map(AsRef::as_ref).unwrap_or("");
        if raw.is_empty() {
            builder.push_null();
        } else {
            builder.push_str(raw);
        }
    }

    builder.finish()
}
