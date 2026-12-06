use std::borrow::Cow;

use encoding_rs::{Encoding, BIG5, EUC_KR, GB18030, SHIFT_JIS, UTF_16BE, UTF_16LE, UTF_8, WINDOWS_1252};
use qpeek_core::CsvEncodingChoice;

/// Result of inspecting the leading bytes of a CSV/TXT stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectedEncoding {
    pub choice: CsvEncodingChoice,
    pub bom_len: usize,
}

impl DetectedEncoding {
    pub fn has_bom(self) -> bool {
        self.bom_len > 0
    }
}

/// Maps `CsvEncodingChoice` to the corresponding `encoding_rs::Encoding`.
pub fn to_encoding_rs(choice: CsvEncodingChoice) -> &'static Encoding {
    match choice {
        CsvEncodingChoice::Auto | CsvEncodingChoice::Utf8 => UTF_8,
        CsvEncodingChoice::Gb18030 => GB18030,
        CsvEncodingChoice::Big5 => BIG5,
        CsvEncodingChoice::ShiftJis => SHIFT_JIS,
        CsvEncodingChoice::EucKr => EUC_KR,
        CsvEncodingChoice::Utf16Le => UTF_16LE,
        CsvEncodingChoice::Utf16Be => UTF_16BE,
        CsvEncodingChoice::Windows1252 => WINDOWS_1252,
    }
}

/// Returns `true` for 2-byte UTF-16 encodings (which require 2-byte aligned newline scanning).
#[inline]
pub fn is_utf16(choice: CsvEncodingChoice) -> bool {
    matches!(choice, CsvEncodingChoice::Utf16Le | CsvEncodingChoice::Utf16Be)
}

/// Detects BOM prefix length for a given resolved encoding.
pub fn detect_bom(bytes: &[u8]) -> Option<DetectedEncoding> {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        Some(DetectedEncoding {
            choice: CsvEncodingChoice::Utf8,
            bom_len: 3,
        })
    } else if bytes.starts_with(&[0xFF, 0xFE]) {
        Some(DetectedEncoding {
            choice: CsvEncodingChoice::Utf16Le,
            bom_len: 2,
        })
    } else if bytes.starts_with(&[0xFE, 0xFF]) {
        Some(DetectedEncoding {
            choice: CsvEncodingChoice::Utf16Be,
            bom_len: 2,
        })
    } else {
        None
    }
}

/// Resolves the effective encoding from an optional user override and a leading sample (typically up to 64 KB).
pub fn resolve_encoding(sample: &[u8], override_choice: CsvEncodingChoice) -> DetectedEncoding {
    let bom = detect_bom(sample);
    if override_choice != CsvEncodingChoice::Auto {
        let bom_len = match bom {
            Some(b) if b.choice == override_choice => b.bom_len,
            _ => 0,
        };
        return DetectedEncoding {
            choice: override_choice,
            bom_len,
        };
    }

    if let Some(b) = bom {
        return b;
    }

    sniff_encoding_no_bom(sample)
}

/// Sniffs encoding without BOM, with strong CJK accuracy (`UTF-8`, `UTF-16`, `GB18030/GBK`, `Big5`, `Shift_JIS`, `EUC-KR`, `Win-1252`).
fn sniff_encoding_no_bom(sample: &[u8]) -> DetectedEncoding {
    if sample.is_empty() {
        return DetectedEncoding {
            choice: CsvEncodingChoice::Utf8,
            bom_len: 0,
        };
    }

    // 1. Check BOM-less UTF-16 (common when ASCII/CSV text has alternating 0x00 bytes)
    if sample.len() >= 8 {
        let pairs = (sample.len() / 2).min(2048);
        let mut even_zeros = 0usize;
        let mut odd_zeros = 0usize;
        for i in 0..pairs {
            if sample[i * 2] == 0 {
                even_zeros += 1;
            }
            if sample[i * 2 + 1] == 0 {
                odd_zeros += 1;
            }
        }
        if odd_zeros * 4 >= pairs && even_zeros * 10 < pairs {
            return DetectedEncoding {
                choice: CsvEncodingChoice::Utf16Le,
                bom_len: 0,
            };
        }
        if even_zeros * 4 >= pairs && odd_zeros * 10 < pairs {
            return DetectedEncoding {
                choice: CsvEncodingChoice::Utf16Be,
                bom_len: 0,
            };
        }
    }

    // 2. Pure ASCII is valid UTF-8
    let has_non_ascii = sample.iter().any(|&b| b >= 0x80);
    if !has_non_ascii {
        return DetectedEncoding {
            choice: CsvEncodingChoice::Utf8,
            bom_len: 0,
        };
    }

    // 3. Strict UTF-8 check (tolerating up to 3 truncated trailing bytes at a 64 KB boundary)
    if is_valid_utf8_prefix(sample) {
        return DetectedEncoding {
            choice: CsvEncodingChoice::Utf8,
            bom_len: 0,
        };
    }

    // 4. Score CJK multi-byte encodings (trimming 1 trailing byte if cut mid-character at sample end)
    let trim_sample = if sample.len() >= 4096 {
        // Trim back to last newline if present so we never split a CJK character at the 64 KB boundary
        match memchr::memrchr(b'\n', sample) {
            Some(pos) if pos >= 64 => &sample[..pos],
            _ => sample,
        }
    } else {
        sample
    };

    let candidates = [
        CsvEncodingChoice::Gb18030,
        CsvEncodingChoice::Big5,
        CsvEncodingChoice::ShiftJis,
        CsvEncodingChoice::EucKr,
    ];

    let mut best_choice = CsvEncodingChoice::Windows1252;
    let mut best_score = i64::MIN;

    for choice in candidates {
        let score = score_cjk_candidate(trim_sample, choice);
        if score > best_score {
            best_score = score;
            best_choice = choice;
        }
    }

    // If every CJK candidate had significant decoding errors or no CJK characters, fall back to Win-1252.
    if best_score < 0 {
        best_choice = CsvEncodingChoice::Windows1252;
    }

    DetectedEncoding {
        choice: best_choice,
        bom_len: 0,
    }
}

/// Returns `true` if `bytes` is valid UTF-8, allowing an incomplete multi-byte sequence at the very end.
fn is_valid_utf8_prefix(bytes: &[u8]) -> bool {
    match std::str::from_utf8(bytes) {
        Ok(_) => true,
        Err(err) => err.error_len().is_none() && bytes.len() - err.valid_up_to() <= 3,
    }
}

/// Top ~60 highest-frequency Korean Hangul syllables (particles, verb stems, finance/date terms).
/// Genuine Korean text hits these heavily (>25% of Hangul chars), whereas GBK Chinese decoded as
/// EUC-KR lands on rare gibberish Hangul syllables almost exclusively.
const COMMON_KOREAN_HANGUL: &[char] = &[
    '이', '다', '는', '의', '에', '을', '가', '하', '고', '을', '를', '한', '로', '은', '기', '지',
    '서', '어', '사', '아', '리', '시', '자', '도', '인', '그', '수', '대', '정', '전', '일', '원',
    '월', '년', '가', '격', '거', '래', '량', '종', '목', '주', '식', '시', '장', '매', '도', '수',
    '국', '한', '성', '상', '중', '보', '금', '액', '명', '코', '드', '날', '짜',
];

/// Scores how plausibly `bytes` decodes under a given CJK encoding.
fn score_cjk_candidate(bytes: &[u8], choice: CsvEncodingChoice) -> i64 {
    let enc = to_encoding_rs(choice);
    let (decoded, _, had_errors) = enc.decode(bytes);

    let mut replacement_count = 0i64;
    let mut cjk_ideographs = 0i64;
    let mut fullwidth_kana = 0i64;
    let mut halfwidth_kana = 0i64;
    let mut hangul_total = 0i64;
    let mut hangul_common = 0i64;
    let mut cjk_punct = 0i64;
    let mut weird_ctrl = 0i64;

    for ch in decoded.chars() {
        match ch {
            '\u{FFFD}' => replacement_count += 1,
            '\u{4E00}'..='\u{9FFF}' => cjk_ideographs += 1,
            '\u{3041}'..='\u{3096}' | '\u{30A1}'..='\u{30FA}' | '\u{30FC}' => fullwidth_kana += 1,
            '\u{FF66}'..='\u{FF9F}' => halfwidth_kana += 1,
            '\u{AC00}'..='\u{D7A3}' => {
                hangul_total += 1;
                if COMMON_KOREAN_HANGUL.contains(&ch) {
                    hangul_common += 1;
                }
            }
            '\u{3000}'..='\u{303F}' | '\u{FF01}'..='\u{FF60}' => cjk_punct += 1,
            c if c.is_control() && !matches!(c, '\n' | '\r' | '\t') => weird_ctrl += 1,
            _ => {}
        }
    }

    // Heavy penalty for decode errors or invalid control bytes
    let mut score = -replacement_count * 400 - weird_ctrl * 120;
    if had_errors {
        score -= 300;
    }

    match choice {
        CsvEncodingChoice::Gb18030 => {
            // GB2312 Level-1/2 byte-pair density (0xB0..=0xF7 followed by 0xA1..=0xFE)
            let gb_pairs = count_gb2312_pairs(bytes);
            score += cjk_ideographs * 16 + cjk_punct * 6 + gb_pairs * 4;
            if !had_errors && cjk_ideographs > 0 {
                score += 25;
            }
        }
        CsvEncodingChoice::Big5 => {
            let big5_common = count_big5_common_pairs(bytes);
            score += cjk_ideographs * 14 + cjk_punct * 6 + big5_common * 4;
        }
        CsvEncodingChoice::ShiftJis => {
            // Fullwidth Hiragana/Katakana strongly indicates genuine Japanese;
            // halfwidth katakana alone is penalized slightly since GBK bytes can hit 0xA1..0xDF.
            score += fullwidth_kana * 40 + cjk_ideographs * 10 + cjk_punct * 4 - halfwidth_kana * 8;
        }
        CsvEncodingChoice::EucKr => {
            // Genuine Korean hits common Hangul syllables frequently; random GBK bytes decoded as
            // EUC-KR produce mostly rare/uncommon Hangul syllables, which should NOT beat GB18030!
            let rare_hangul = hangul_total - hangul_common;
            score += hangul_common * 48 + cjk_ideographs * 6 + cjk_punct * 4 - rare_hangul * 6;
        }
        _ => {}
    }

    if cjk_ideographs + fullwidth_kana + hangul_total + cjk_punct == 0 {
        return -100;
    }

    score
}

/// Counts valid GB2312 Level-1 (most frequent Simplified Chinese) double-byte pairs.
fn count_gb2312_pairs(bytes: &[u8]) -> i64 {
    let mut count = 0i64;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        let b0 = bytes[i];
        if b0 >= 0x80 {
            let b1 = bytes[i + 1];
            // GB2312 Level-1 Hanzi: 0xB0..=0xD7, 0xA1..=0xFE (3,755 most common Simplified Chinese chars)
            if (0xB0..=0xD7).contains(&b0) && (0xA1..=0xFE).contains(&b1) {
                count += 2;
            } else if (0xD8..=0xF7).contains(&b0) && (0xA1..=0xFE).contains(&b1) {
                count += 1;
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    count
}

/// Counts Big5 Level-1 (most frequent Traditional Chinese) double-byte pairs.
fn count_big5_common_pairs(bytes: &[u8]) -> i64 {
    let mut count = 0i64;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        let b0 = bytes[i];
        if b0 >= 0x80 {
            let b1 = bytes[i + 1];
            // Big5 Level-1 common Traditional Chinese: 0xA4..=0xC6, (0x40..=0x7E | 0xA1..=0xFE)
            if (0xA4..=0xC6).contains(&b0)
                && ((0x40..=0x7E).contains(&b1) || (0xA1..=0xFE).contains(&b1))
            {
                // Extra boost when trail byte is in 0x40..=0x7E (unique to Big5/GBK ext, not GB2312)
                count += if (0x40..=0x7E).contains(&b1) { 2 } else { 1 };
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    count
}

/// Decodes a raw byte slice into UTF-8 using the resolved `CsvEncodingChoice` (without BOM stripping).
pub fn decode_bytes<'a>(bytes: &'a [u8], choice: CsvEncodingChoice) -> Cow<'a, str> {
    if bytes.is_empty() {
        return Cow::Borrowed("");
    }
    if matches!(choice, CsvEncodingChoice::Auto | CsvEncodingChoice::Utf8) {
        if let Ok(s) = std::str::from_utf8(bytes) {
            return Cow::Borrowed(s);
        }
        return String::from_utf8_lossy(bytes);
    }
    let enc = to_encoding_rs(choice);
    let (cow, _) = enc.decode_without_bom_handling(bytes);
    cow
}
