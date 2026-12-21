use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use qpeek_core::{
    open_leased_readonly, open_shared_readonly, CsvEncodingChoice, LeasedFile, QpeekError,
    QpeekResult,
};

use crate::encoding::{decode_bytes, is_utf16};

/// Store 1 byte-offset checkpoint every 1,024 logical records (~78 KB RAM for 10M rows).
pub const INDEX_STRIDE: usize = 1024;
const SCAN_BUF_SIZE: usize = 256 * 1024;
/// Safety cap on a single quoted record so an unmatched stray quote in a messy `.txt` file
/// cannot swallow the rest of a multi-GB file.
const MAX_QUOTED_SPAN_BYTES: usize = 64 * 1024;
const FINGERPRINT_LEN: usize = 64;

/// Stateless positioned `Read + Seek` adapter over a `LeasedFile` (zero OS `SetFilePointerEx` syscalls on seek).
pub struct PositionedLeasedReader<'a> {
    file: &'a LeasedFile,
    pos: u64,
    len: u64,
}

impl<'a> PositionedLeasedReader<'a> {
    pub fn new(file: &'a LeasedFile) -> Self {
        Self {
            file,
            pos: 0,
            len: file.len(),
        }
    }

    pub fn with_limit(file: &'a LeasedFile, limit: u64) -> Self {
        Self {
            file,
            pos: 0,
            len: file.len().min(limit),
        }
    }
}

impl Read for PositionedLeasedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.len || buf.is_empty() {
            return Ok(0);
        }
        let max_avail = (self.len - self.pos).min(buf.len() as u64) as usize;
        let n = self.file.read_at(self.pos, &mut buf[..max_avail])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for PositionedLeasedReader<'_> {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let next = match style {
            SeekFrom::Start(off) => Some(off),
            SeekFrom::End(rel) => {
                if rel >= 0 {
                    self.len.checked_add(rel as u64)
                } else {
                    self.len.checked_sub(rel.unsigned_abs())
                }
            }
            SeekFrom::Current(rel) => {
                if rel >= 0 {
                    self.pos.checked_add(rel as u64)
                } else {
                    self.pos.checked_sub(rel.unsigned_abs())
                }
            }
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid seek offset"))?;
        self.pos = next;
        Ok(self.pos)
    }
}

/// Compact sparse byte-offset index enabling O(1) random-access pagination over multi-GB CSV/TXT files.
#[derive(Debug, Clone)]
pub struct SparseLineIndex {
    /// Byte offset (from start of stream/file) of logical record `k * INDEX_STRIDE`.
    pub checkpoints: Vec<u64>,
    /// Exact number of logical records indexed so far within `0..indexed_bytes`.
    pub total_records: usize,
    /// Total record count (equals `total_records` when `!is_partial`; extrapolated when `is_partial`).
    pub estimated_total_records: usize,
    /// True when only an initial prefix was scanned for `< 25 ms` cold SMB/multi-GB open.
    pub is_partial: bool,
    /// Total byte length covered by this index.
    pub indexed_bytes: u64,
    /// Byte offset where record 0 begins (after BOM).
    pub start_offset: u64,
    /// Start offset of the last logical record (used to resume cleanly on incremental append).
    pub last_record_start: u64,
    /// Whether the indexed stream ended with a newline (`\n`).
    pub ended_with_newline: bool,
    /// Leading bytes fingerprint to detect external overwrite vs pure append.
    pub head_fingerprint: Vec<u8>,
    /// Trailing bytes fingerprint right before `indexed_bytes`.
    pub tail_fingerprint: Vec<u8>,
    pub encoding: CsvEncodingChoice,
    pub quote_aware: bool,
}

impl SparseLineIndex {
    /// Approximate heap memory used by the checkpoint vector.
    pub fn memory_bytes(&self) -> usize {
        self.checkpoints.len() * std::mem::size_of::<u64>()
    }

    #[inline]
    pub fn effective_total_records(&self) -> usize {
        if self.is_partial {
            self.estimated_total_records.max(self.total_records)
        } else {
            self.total_records
        }
    }

    /// Scans only an initial `max_prefix_bytes` prefix of an uncompressed file and extrapolates
    /// `estimated_total_records`, enabling `< 25 ms` cold opens on multi-hundred-MB SMB CSV/JSONL files.
    /// When `file_len <= start_offset + max_prefix_bytes`, builds the full exact index directly.
    pub fn build_prefix_from_file(
        path: &Path,
        start_offset: u64,
        max_prefix_bytes: u64,
        encoding: CsvEncodingChoice,
        quote_aware: bool,
    ) -> QpeekResult<Self> {
        let leased = open_leased_readonly(path)?;
        let file_len = leased.len();
        let mut scan_limit = start_offset.saturating_add(max_prefix_bytes);
        if is_utf16(encoding) && scan_limit.saturating_sub(start_offset) % 2 == 1 {
            scan_limit = scan_limit.saturating_sub(1);
        }
        if file_len <= scan_limit {
            drop(leased);
            return Self::build_from_file(path, start_offset, encoding, quote_aware);
        }

        let mut reader = PositionedLeasedReader::with_limit(&leased, scan_limit);
        let head_fp =
            read_fingerprint_at(&mut reader, 0, scan_limit.min(FINGERPRINT_LEN as u64) as usize)
                .map_err(|e| QpeekError::io(path, e))?;
        let tail_start = scan_limit.saturating_sub(FINGERPRINT_LEN as u64);
        let tail_fp =
            read_fingerprint_at(&mut reader, tail_start, (scan_limit - tail_start) as usize)
                .map_err(|e| QpeekError::io(path, e))?;

        let mut idx = scan_reader_from(
            &mut reader,
            path,
            start_offset,
            scan_limit,
            encoding,
            quote_aware,
            Vec::new(),
            0,
            head_fp,
            tail_fp,
        )?;
        drop(leased);

        let scanned_payload = scan_limit.saturating_sub(start_offset).max(1);
        let total_payload = file_len.saturating_sub(start_offset);
        let complete_recs = if idx.ended_with_newline {
            idx.total_records
        } else {
            idx.total_records.saturating_sub(1)
        };
        let est = if complete_recs > 0 {
            ((complete_recs as u128 * total_payload as u128) / (scanned_payload as u128)) as usize
        } else {
            idx.total_records
        };
        idx.is_partial = true;
        idx.estimated_total_records = est.max(idx.total_records);
        Ok(idx)
    }

    /// Scans an uncompressed file on disk via `open_shared_readonly` and immediately releases the handle.
    pub fn build_from_file(
        path: &Path,
        start_offset: u64,
        encoding: CsvEncodingChoice,
        quote_aware: bool,
    ) -> QpeekResult<Self> {
        let mut file = open_shared_readonly(path)?;
        let file_len = file
            .metadata()
            .map_err(|e| QpeekError::io(path, e))?
            .len();

        let head_fp = read_fingerprint_at(&mut file, 0, file_len.min(FINGERPRINT_LEN as u64) as usize)
            .map_err(|e| QpeekError::io(path, e))?;
        let tail_start = file_len.saturating_sub(FINGERPRINT_LEN as u64);
        let tail_fp = read_fingerprint_at(&mut file, tail_start, (file_len - tail_start) as usize)
            .map_err(|e| QpeekError::io(path, e))?;

        let idx = scan_reader_from(
            &mut file,
            path,
            start_offset,
            file_len,
            encoding,
            quote_aware,
            Vec::new(),
            0,
            head_fp,
            tail_fp,
        )?;
        drop(file);
        Ok(idx)
    }

    /// Attempts a fast incremental tail scan when an external writer appended new rows to the file.
    /// Falls back cleanly to a full SIMD scan if the file shrank or was rewritten.
    pub fn refresh_from_file(&self, path: &Path) -> QpeekResult<Self> {
        let mut file = open_shared_readonly(path)?;
        let file_len = file
            .metadata()
            .map_err(|e| QpeekError::io(path, e))?
            .len();

        // Can only incrementally extend if the file strictly grew and prefix/tail fingerprints still match.
        if file_len > self.indexed_bytes && self.indexed_bytes >= self.start_offset && !self.checkpoints.is_empty() {
            let cur_head =
                read_fingerprint_at(&mut file, 0, self.head_fingerprint.len())
                    .map_err(|e| QpeekError::io(path, e))?;
            let tail_start = self.indexed_bytes.saturating_sub(self.tail_fingerprint.len() as u64);
            let cur_tail =
                read_fingerprint_at(&mut file, tail_start, self.tail_fingerprint.len())
                    .map_err(|e| QpeekError::io(path, e))?;

            if cur_head == self.head_fingerprint && cur_tail == self.tail_fingerprint {
                let new_tail_start = file_len.saturating_sub(FINGERPRINT_LEN as u64);
                let new_tail_fp =
                    read_fingerprint_at(&mut file, new_tail_start, (file_len - new_tail_start) as usize)
                        .map_err(|e| QpeekError::io(path, e))?;

                let mut checkpoints = self.checkpoints.clone();
                let (resume_offset, resume_record) = if self.ended_with_newline {
                    (self.indexed_bytes, self.total_records)
                } else {
                    // Re-scan the final incomplete record in case the writer finished it
                    let prev_rec = self.total_records.saturating_sub(1);
                    while checkpoints.len() * INDEX_STRIDE > prev_rec && !checkpoints.is_empty() {
                        if (checkpoints.len() - 1) * INDEX_STRIDE >= prev_rec && prev_rec > 0 {
                            checkpoints.pop();
                        } else {
                            break;
                        }
                    }
                    if prev_rec == 0 {
                        checkpoints.clear();
                    }
                    (self.last_record_start, prev_rec)
                };

                let mut extended = scan_reader_from(
                    &mut file,
                    path,
                    resume_offset,
                    file_len,
                    self.encoding,
                    self.quote_aware,
                    checkpoints,
                    resume_record,
                    self.head_fingerprint.clone(),
                    new_tail_fp,
                )?;
                extended.start_offset = self.start_offset;
                drop(file);
                return Ok(extended);
            }
        }

        drop(file);
        Self::build_from_file(path, self.start_offset, self.encoding, self.quote_aware)
    }

    /// Scans an in-memory decompressed byte buffer (for `.csv.gz` / `.csv.zst` / `.txt.gz` / `.txt.zst`).
    pub fn build_from_bytes(
        bytes: &[u8],
        start_offset: u64,
        encoding: CsvEncodingChoice,
        quote_aware: bool,
    ) -> Self {
        let len = bytes.len() as u64;
        let head_fp = bytes[..bytes.len().min(FINGERPRINT_LEN)].to_vec();
        let tail_start = bytes.len().saturating_sub(FINGERPRINT_LEN);
        let tail_fp = bytes[tail_start..].to_vec();

        let mut cursor = std::io::Cursor::new(bytes);
        scan_reader_from(
            &mut cursor,
            Path::new("<memory>"),
            start_offset,
            len,
            encoding,
            quote_aware,
            Vec::new(),
            0,
            head_fp,
            tail_fp,
        )
        .expect("in-memory cursor scan never fails I/O")
    }

    /// Reads and decodes `count` logical records starting at `start_record` from an uncompressed file,
    /// immediately releasing the OS file handle before returning.
    pub fn read_records_from_file(
        &self,
        path: &Path,
        start_record: usize,
        count: usize,
    ) -> QpeekResult<Vec<String>> {
        if count == 0 || start_record >= self.effective_total_records() {
            return Ok(Vec::new());
        }
        let leased = open_leased_readonly(path)?;
        let mut reader = PositionedLeasedReader::new(&leased);
        let out = self.read_records_from_reader(&mut reader, path, start_record, count)?;
        drop(leased);
        Ok(out)
    }

    /// Streams logical records `[start_record .. start_record + count)` through `on_record` using
    /// a single leased handle and reusable buffers (ideal for high-speed chart scans).
    pub fn stream_records_from_file<F>(
        &self,
        path: &Path,
        start_record: usize,
        count: usize,
        mut on_record: F,
    ) -> QpeekResult<usize>
    where
        F: FnMut(usize, &str),
    {
        if count == 0 || start_record >= self.effective_total_records() {
            return Ok(0);
        }
        let leased = open_leased_readonly(path)?;
        let mut reader = PositionedLeasedReader::new(&leased);
        let n = self.stream_records_from_reader(&mut reader, path, start_record, count, &mut on_record)?;
        drop(leased);
        Ok(n)
    }

    pub fn stream_records_from_bytes<F>(
        &self,
        bytes: &[u8],
        start_record: usize,
        count: usize,
        mut on_record: F,
    ) -> usize
    where
        F: FnMut(usize, &str),
    {
        if count == 0 || start_record >= self.effective_total_records() {
            return 0;
        }
        let mut cursor = std::io::Cursor::new(bytes);
        self.stream_records_from_reader(
            &mut cursor,
            Path::new("<memory>"),
            start_record,
            count,
            &mut on_record,
        )
        .unwrap_or(0)
    }

    /// Reads and decodes `count` logical records starting at `start_record` from an in-memory buffer.
    pub fn read_records_from_bytes(
        &self,
        bytes: &[u8],
        start_record: usize,
        count: usize,
    ) -> Vec<String> {
        if count == 0 || start_record >= self.total_records {
            return Vec::new();
        }
        let mut cursor = std::io::Cursor::new(bytes);
        self.read_records_from_reader(&mut cursor, Path::new("<memory>"), start_record, count)
            .unwrap_or_default()
    }

    fn read_records_from_reader<R: Read + Seek>(
        &self,
        reader: &mut R,
        path: &Path,
        start_record: usize,
        count: usize,
    ) -> QpeekResult<Vec<String>> {
        let end_record = (start_record + count).min(self.effective_total_records());
        let want = end_record.saturating_sub(start_record);
        if want == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(want.min(8192));
        self.stream_records_from_reader(reader, path, start_record, want, &mut |_, s: &str| {
            out.push(s.to_string());
        })?;
        Ok(out)
    }

    fn stream_records_from_reader<R: Read + Seek, F>(
        &self,
        reader: &mut R,
        path: &Path,
        start_record: usize,
        count: usize,
        on_record: &mut F,
    ) -> QpeekResult<usize>
    where
        F: FnMut(usize, &str),
    {
        let end_record = (start_record + count).min(self.effective_total_records());
        let want = end_record.saturating_sub(start_record);
        if want == 0 {
            return Ok(0);
        }

        let cp_idx = (start_record / INDEX_STRIDE).min(self.checkpoints.len().saturating_sub(1));
        let cp_offset = self
            .checkpoints
            .get(cp_idx)
            .copied()
            .unwrap_or(self.start_offset);
        let mut cur_rec = cp_idx * INDEX_STRIDE;

        reader
            .seek(SeekFrom::Start(cp_offset))
            .map_err(|e| QpeekError::io(path, e))?;

        let mut emitted = 0usize;
        if is_utf16(self.encoding) {
            let le = self.encoding == CsvEncodingChoice::Utf16Le;
            let mut rec_buf = Vec::with_capacity(256);
            let mut read_buf = vec![0u8; 64 * 1024];
            let mut carry: Option<u8> = None;
            let mut in_quotes = false;
            let mut quoted_bytes = 0usize;

            'outer_u16: loop {
                let n = reader
                    .read(&mut read_buf)
                    .map_err(|e| QpeekError::io(path, e))?;
                if n == 0 {
                    if let Some(b) = carry.take() {
                        rec_buf.push(b);
                    }
                    if !rec_buf.is_empty() && cur_rec >= start_record && cur_rec < end_record {
                        let decoded = decode_bytes(&rec_buf, self.encoding);
                        on_record(emitted, &decoded);
                        emitted += 1;
                    }
                    break;
                }

                let mut i = 0usize;
                while i < n {
                    let (b0, b1) = if let Some(prev) = carry.take() {
                        let next = read_buf[i];
                        i += 1;
                        (prev, next)
                    } else if i + 1 < n {
                        let pair = (read_buf[i], read_buf[i + 1]);
                        i += 2;
                        pair
                    } else {
                        carry = Some(read_buf[i]);
                        break;
                    };

                    let unit = if le {
                        u16::from_le_bytes([b0, b1])
                    } else {
                        u16::from_be_bytes([b0, b1])
                    };

                    if self.quote_aware && unit == b'"' as u16 {
                        in_quotes = !in_quotes;
                        quoted_bytes = 0;
                    } else if in_quotes {
                        quoted_bytes += 2;
                        if quoted_bytes > MAX_QUOTED_SPAN_BYTES {
                            in_quotes = false;
                            quoted_bytes = 0;
                        }
                    }

                    if cur_rec >= start_record {
                        rec_buf.push(b0);
                        rec_buf.push(b1);
                    }

                    if unit == b'\n' as u16 && !in_quotes {
                        if cur_rec >= start_record {
                            let decoded = decode_bytes(&rec_buf, self.encoding);
                            on_record(emitted, &decoded);
                            emitted += 1;
                            rec_buf.clear();
                        }
                        cur_rec += 1;
                        if cur_rec >= end_record {
                            break 'outer_u16;
                        }
                    }
                }
            }
            return Ok(emitted);
        }

        // Fast SIMD byte path for UTF-8, GB18030/GBK, Big5, Shift_JIS, EUC-KR, Windows-1252
        let mut read_buf = vec![0u8; 256 * 1024];
        let mut rec_buf = Vec::with_capacity(256);
        let mut in_quotes = false;
        let mut quoted_bytes = 0usize;

        'outer: loop {
            let n = reader
                .read(&mut read_buf)
                .map_err(|e| QpeekError::io(path, e))?;
            if n == 0 {
                if !rec_buf.is_empty() && cur_rec >= start_record && cur_rec < end_record {
                    let decoded = decode_bytes(&rec_buf, self.encoding);
                    on_record(emitted, &decoded);
                    emitted += 1;
                }
                break;
            }
            let chunk = &read_buf[..n];
            let mut pos = 0usize;

            while pos < chunk.len() {
                let next_hit = if self.quote_aware {
                    memchr::memchr2(b'\n', b'"', &chunk[pos..])
                } else {
                    memchr::memchr(b'\n', &chunk[pos..])
                };

                match next_hit {
                    Some(rel) => {
                        let hit_idx = pos + rel;
                        let hit_byte = chunk[hit_idx];
                        if cur_rec >= start_record {
                            rec_buf.extend_from_slice(&chunk[pos..=hit_idx]);
                        }
                        if in_quotes {
                            quoted_bytes += rel + 1;
                            if quoted_bytes > MAX_QUOTED_SPAN_BYTES {
                                in_quotes = false;
                                quoted_bytes = 0;
                            }
                        }
                        pos = hit_idx + 1;

                        if hit_byte == b'"' && self.quote_aware {
                            in_quotes = !in_quotes;
                            quoted_bytes = 0;
                        } else if hit_byte == b'\n' && !in_quotes {
                            if cur_rec >= start_record {
                                // Zero-copy UTF-8 fast path when rec_buf wasn't split or is valid UTF-8!
                                let decoded = decode_bytes(&rec_buf, self.encoding);
                                on_record(emitted, &decoded);
                                emitted += 1;
                                rec_buf.clear();
                            }
                            cur_rec += 1;
                            if cur_rec >= end_record {
                                break 'outer;
                            }
                        }
                    }
                    None => {
                        if cur_rec >= start_record {
                            rec_buf.extend_from_slice(&chunk[pos..]);
                        }
                        if in_quotes {
                            quoted_bytes += chunk.len() - pos;
                            if quoted_bytes > MAX_QUOTED_SPAN_BYTES {
                                in_quotes = false;
                                quoted_bytes = 0;
                            }
                        }
                        break;
                    }
                }
            }
        }

        Ok(emitted)
    }
}

fn read_fingerprint_at<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    len: usize,
) -> std::io::Result<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    reader.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn scan_reader_from<R: Read + Seek>(
    reader: &mut R,
    path: &Path,
    resume_offset: u64,
    total_len: u64,
    encoding: CsvEncodingChoice,
    quote_aware: bool,
    mut checkpoints: Vec<u64>,
    mut record_count: usize,
    head_fingerprint: Vec<u8>,
    tail_fingerprint: Vec<u8>,
) -> QpeekResult<SparseLineIndex> {
    if resume_offset >= total_len {
        return Ok(SparseLineIndex {
            checkpoints,
            total_records: record_count,
            estimated_total_records: record_count,
            is_partial: false,
            indexed_bytes: total_len,
            start_offset: resume_offset,
            last_record_start: resume_offset,
            ended_with_newline: true,
            head_fingerprint,
            tail_fingerprint,
            encoding,
            quote_aware,
        });
    }

    reader
        .seek(SeekFrom::Start(resume_offset))
        .map_err(|e| QpeekError::io(path, e))?;

    let mut cur_offset = resume_offset;
    let mut cur_record_start = resume_offset;
    let mut has_bytes_in_cur_record = false;
    let mut in_quotes = false;
    let mut quoted_bytes = 0usize;
    let mut ended_with_newline = false;

    if is_utf16(encoding) {
        let le = encoding == CsvEncodingChoice::Utf16Le;
        let mut buf = vec![0u8; SCAN_BUF_SIZE];
        let mut carry: Option<u8> = None;
        let mut read_cursor = resume_offset;

        loop {
            let remaining = total_len.saturating_sub(read_cursor);
            if remaining == 0 {
                if carry.take().is_some() {
                    if !has_bytes_in_cur_record {
                        cur_record_start = cur_offset;
                        if record_count % INDEX_STRIDE == 0 {
                            checkpoints.push(cur_record_start);
                        }
                        has_bytes_in_cur_record = true;
                    }
                    cur_offset = read_cursor;
                }
                break;
            }
            let to_read = (remaining.min(buf.len() as u64)) as usize;
            let n = reader
                .read(&mut buf[..to_read])
                .map_err(|e| QpeekError::io(path, e))?;
            if n == 0 {
                if carry.take().is_some() {
                    if !has_bytes_in_cur_record {
                        cur_record_start = cur_offset;
                        if record_count % INDEX_STRIDE == 0 {
                            checkpoints.push(cur_record_start);
                        }
                        has_bytes_in_cur_record = true;
                    }
                    cur_offset = read_cursor;
                }
                break;
            }
            read_cursor += n as u64;
            let mut i = 0usize;
            while i < n {
                let (b0, b1) = if let Some(prev) = carry.take() {
                    let next = buf[i];
                    i += 1;
                    (prev, next)
                } else if i + 1 < n {
                    let pair = (buf[i], buf[i + 1]);
                    i += 2;
                    pair
                } else {
                    carry = Some(buf[i]);
                    break;
                };

                if !has_bytes_in_cur_record {
                    cur_record_start = cur_offset;
                    if record_count % INDEX_STRIDE == 0 {
                        checkpoints.push(cur_record_start);
                    }
                    has_bytes_in_cur_record = true;
                }

                let unit = if le {
                    u16::from_le_bytes([b0, b1])
                } else {
                    u16::from_be_bytes([b0, b1])
                };
                cur_offset += 2;

                if quote_aware && unit == b'"' as u16 {
                    in_quotes = !in_quotes;
                    quoted_bytes = 0;
                } else if in_quotes {
                    quoted_bytes += 2;
                    if quoted_bytes > MAX_QUOTED_SPAN_BYTES {
                        in_quotes = false;
                        quoted_bytes = 0;
                    }
                }

                if unit == b'\n' as u16 && !in_quotes {
                    record_count += 1;
                    has_bytes_in_cur_record = false;
                    ended_with_newline = true;
                } else {
                    ended_with_newline = false;
                }
            }
        }
    } else {
        // High-speed SIMD memchr scanner (> 1.5 GB/s on NVMe)
        let mut buf = vec![0u8; SCAN_BUF_SIZE];
        loop {
            let remaining = total_len.saturating_sub(cur_offset);
            if remaining == 0 {
                break;
            }
            let to_read = (remaining.min(buf.len() as u64)) as usize;
            let n = reader
                .read(&mut buf[..to_read])
                .map_err(|e| QpeekError::io(path, e))?;
            if n == 0 {
                break;
            }
            let chunk = &buf[..n];
            let mut pos = 0usize;

            while pos < chunk.len() {
                if !has_bytes_in_cur_record {
                    cur_record_start = cur_offset + pos as u64;
                    if record_count % INDEX_STRIDE == 0 {
                        checkpoints.push(cur_record_start);
                    }
                    has_bytes_in_cur_record = true;
                }

                let hit = if quote_aware {
                    memchr::memchr2(b'\n', b'"', &chunk[pos..])
                } else {
                    memchr::memchr(b'\n', &chunk[pos..])
                };

                match hit {
                    Some(rel) => {
                        let hit_idx = pos + rel;
                        let hit_byte = chunk[hit_idx];
                        if in_quotes {
                            quoted_bytes += rel + 1;
                            if quoted_bytes > MAX_QUOTED_SPAN_BYTES {
                                in_quotes = false;
                                quoted_bytes = 0;
                            }
                        }
                        pos = hit_idx + 1;

                        if hit_byte == b'"' && quote_aware {
                            in_quotes = !in_quotes;
                            quoted_bytes = 0;
                            ended_with_newline = false;
                        } else if hit_byte == b'\n' && !in_quotes {
                            record_count += 1;
                            has_bytes_in_cur_record = false;
                            ended_with_newline = true;
                        } else {
                            ended_with_newline = false;
                        }
                    }
                    None => {
                        if in_quotes {
                            quoted_bytes += chunk.len() - pos;
                            if quoted_bytes > MAX_QUOTED_SPAN_BYTES {
                                in_quotes = false;
                                quoted_bytes = 0;
                            }
                        }
                        ended_with_newline = false;
                        break;
                    }
                }
            }
            cur_offset += n as u64;
        }
    }

    // Final non-empty record without trailing `\n`
    if has_bytes_in_cur_record {
        record_count += 1;
    }

    Ok(SparseLineIndex {
        checkpoints,
        total_records: record_count,
        estimated_total_records: record_count,
        is_partial: false,
        indexed_bytes: cur_offset,
        start_offset: resume_offset,
        last_record_start: cur_record_start,
        ended_with_newline,
        head_fingerprint,
        tail_fingerprint,
        encoding,
        quote_aware,
    })
}
