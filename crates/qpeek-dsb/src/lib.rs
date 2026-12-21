pub mod decode;
pub mod header;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use qpeek_core::{
    detect_supported_file_fast, evict_file_leases, global_cache_record, global_cache_remove,
    global_cache_touch, open_leased_readonly, open_shared_readonly, read_decoded_stream_unlocked,
    ChartDataResult, ChartSeriesKind, ChartSeriesRequest, CompressionKind, DataSource,
    DatasetAddress, DatasetMeta, FileFormat, FileStamp, KeyValueAttr, OhlcvBar, QpeekError,
    QpeekResult, SliceRequest, StreamingLineDownsampler, StreamingOhlcvDownsampler, TableSlice,
    TreeNode, TreeNodeKind, DEFAULT_MAX_DECOMPRESSED_BYTES,
};

use crate::decode::{
    decode_slice_columns, extract_field_f64_vec, extract_field_opt_i64_vec, resolve_record_layout,
    summarize_record_timestamp, DsbRecordLayout,
};
use crate::header::{parse_dsb_header, DsbHeader};

/// Maximum number of decompressed `.dsb` files retained in LRU cache.
const MAX_CACHED_DSB_FILES: usize = 8;
/// Soft byte cap (256 MB) across cached decompressed `.dsb` buffers.
const MAX_CACHED_DSB_BYTES: usize = 256 * 1024 * 1024;

enum DsbBacking {
    /// Uncompressed `.dsb` / `.dmb` on disk: Zero-Hold `seek + read + drop` per viewport slice (`0 B` RAM).
    UncompressedFile {
        path: PathBuf,
        data_offset: u64,
    },
    /// Decompressed contiguous raw struct buffer in memory (`version = 4` Zstd or outer `.gz/.zst`).
    Memory(Arc<Vec<u8>>),
}

struct CachedDsb {
    stamp: FileStamp,
    outer_compression: CompressionKind,
    header: DsbHeader,
    layout: DsbRecordLayout,
    row_count: usize,
    raw_payload_bytes: usize,
    first_summary: Option<String>,
    last_summary: Option<String>,
    backing: DsbBacking,
}

impl CachedDsb {
    fn approx_cached_ram(&self) -> usize {
        match &self.backing {
            DsbBacking::UncompressedFile { .. } => 0,
            DsbBacking::Memory(buf) => buf.len(),
        }
    }

    fn storage_summary(&self) -> String {
        let comp = if self.header.is_zstd_compressed {
            format!("zstd v{}", self.header.version)
        } else {
            format!("raw v{}", self.header.version)
        };
        let outer = self.outer_compression.suffix();
        if outer.is_empty() {
            format!(
                "{} · {} ({}B) · {comp}",
                self.layout.resolved_kind.short_code(),
                self.layout.struct_name,
                self.layout.stride
            )
        } else {
            format!(
                "{} · {} ({}B) · {comp} · {outer}",
                self.layout.resolved_kind.short_code(),
                self.layout.struct_name,
                self.layout.stride
            )
        }
    }

    /// Obtains raw contiguous struct bytes for `[row_offset .. row_offset + count]`.
    /// For uncompressed files, opens shared-readonly, seeks, reads only `count * stride` bytes, and drops the handle!
    fn with_row_bytes<T>(
        &self,
        row_offset: usize,
        count: usize,
        f: impl FnOnce(&[u8]) -> T,
    ) -> QpeekResult<T> {
        let stride = self.layout.stride;
        let start_byte = row_offset.saturating_mul(stride);
        let byte_len = count.saturating_mul(stride);

        match &self.backing {
            DsbBacking::Memory(buf) => {
                let end_byte = (start_byte + byte_len).min(buf.len());
                let slice = if start_byte < end_byte {
                    &buf[start_byte..end_byte]
                } else {
                    &[]
                };
                Ok(f(slice))
            }
            DsbBacking::UncompressedFile { path, data_offset } => {
                let file = open_leased_readonly(path)?;
                let mut buf = vec![0u8; byte_len];
                file.read_exact_at(data_offset + start_byte as u64, &mut buf)
                    .map_err(|source| QpeekError::io(path, source))?;
                drop(file);
                Ok(f(&buf))
            }
        }
    }
}

/// High-speed, Zero-Hold WonderTrader `.dsb` / `.dmb` binary engine supporting K-line (`m1/m5/d1`),
/// 10-level Tick (`WTSTickStruct`), and Level-2 (`OrderDetail / Transaction / OrderQueue`).
pub struct DsbEngine {
    cache: Mutex<HashMap<PathBuf, Arc<CachedDsb>>>,
    lru: Mutex<Vec<PathBuf>>,
}

impl Default for DsbEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DsbEngine {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
            lru: Mutex::new(Vec::new()),
        }
    }

    fn load_or_open(&self, path: &Path) -> QpeekResult<Arc<CachedDsb>> {
        let current_stamp = FileStamp::capture(path)?;
        let mut stale = false;
        {
            let guard = self.cache.lock().unwrap();
            if let Some(existing) = guard.get(path) {
                if existing.stamp == current_stamp {
                    let mut lru = self.lru.lock().unwrap();
                    lru.retain(|p| p != path);
                    lru.push(path.to_path_buf());
                    global_cache_touch(FileFormat::Dsb, path);
                    return Ok(existing.clone());
                }
                stale = true;
            }
        }
        if stale {
            evict_file_leases(Some(path));
        }

        let loaded = Arc::new(open_dsb_unlocked(path, current_stamp)?);
        self.insert_cache(path.to_path_buf(), loaded.clone());
        Ok(loaded)
    }

    fn insert_cache(&self, path: PathBuf, entry: Arc<CachedDsb>) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        lru.retain(|p| p != &path);
        global_cache_record(FileFormat::Dsb, &path, entry.approx_cached_ram() + 1024);
        cache.insert(path.clone(), entry);
        lru.push(path);

        while lru.len() > MAX_CACHED_DSB_FILES
            || (lru.len() > 1
                && cache.values().map(|v| v.approx_cached_ram()).sum::<usize>()
                    > MAX_CACHED_DSB_BYTES)
        {
            let evict = lru.remove(0);
            cache.remove(&evict);
            global_cache_remove(FileFormat::Dsb, Some(&evict));
        }
    }
}

/// Opens `.dsb` via `open_shared_readonly`, parses `BlockHeaderV2`, stream-decompresses Zstd (if compressed)
/// or sets up zero-RAM seek metadata (if uncompressed), and immediately drops the OS `File` handle.
fn open_dsb_unlocked(path: &Path, stamp: FileStamp) -> QpeekResult<CachedDsb> {
    let outer_compression = detect_supported_file_fast(path)
        .map(|d| d.compression)
        .unwrap_or(CompressionKind::None);

    // Outer `.dsb.gz` / `.dsb.zst` wrapper support (single-buffer streaming decompression)
    if outer_compression != CompressionKind::None {
        let (_st, inner_file_bytes) = match outer_compression {
            CompressionKind::Gzip => {
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                    Ok(flate2::bufread::MultiGzDecoder::new(reader))
                })?
            }
            CompressionKind::Zstd => {
                read_decoded_stream_unlocked(path, DEFAULT_MAX_DECOMPRESSED_BYTES, |reader| {
                    zstd::stream::read::Decoder::with_buffer(reader).map_err(|e| {
                        QpeekError::engine("dsb", format!("outer zstd decode error: {e}"))
                    })
                })?
            }
            CompressionKind::None => unreachable!(),
        };
        return parse_dsb_from_memory_file(stamp, outer_compression, &inner_file_bytes);
    }

    // Standard `.dsb` / `.dmb` file on disk
    let mut file = open_shared_readonly(path)?;
    let file_len = stamp.size_bytes;
    let mut prefix = [0u8; 64];
    let prefix_n = read_up_to(&mut file, &mut prefix).map_err(|e| QpeekError::io(path, e))?;
    let header = parse_dsb_header(&prefix[..prefix_n], file_len)?;

    if header.is_zstd_compressed {
        // Read compressed payload and IMMEDIATELY drop the OS file handle before decompressing!
        file.seek(SeekFrom::Start(header.header_len as u64))
            .map_err(|e| QpeekError::io(path, e))?;
        let mut packed = vec![0u8; header.payload_size as usize];
        file.read_exact(&mut packed)
            .map_err(|e| QpeekError::io(path, e))?;
        drop(file);

        let raw = decompress_zstd_stream(&packed)?;
        let layout = resolve_record_layout(&header, &raw, raw.len())?;
        let capacity_rows = raw.len() / layout.stride;
        let row_count = header
            .rt_record_count
            .map_or(capacity_rows, |n| n.min(capacity_rows));
        let (first_summary, last_summary) = compute_edge_summaries(&raw, &layout, row_count);

        Ok(CachedDsb {
            stamp,
            outer_compression,
            header,
            layout,
            row_count,
            raw_payload_bytes: raw.len(),
            first_summary,
            last_summary,
            backing: DsbBacking::Memory(Arc::new(raw)),
        })
    } else {
        // Uncompressed `.dsb` / `.dmb`: sample up to 32 records (~16.5 KiB) for multi-row date/time validation,
        // read last active record summary, and immediately drop the OS handle (`0 B` cached payload RAM)!
        let data_offset = header.header_len as u64;
        let avail_bytes = header.payload_size as usize;
        let sample_len = avail_bytes.min(32 * 516);
        file.seek(SeekFrom::Start(data_offset))
            .map_err(|e| QpeekError::io(path, e))?;
        let mut sample = vec![0u8; sample_len];
        file.read_exact(&mut sample)
            .map_err(|e| QpeekError::io(path, e))?;

        let layout = resolve_record_layout(&header, &sample, avail_bytes)?;
        let capacity_rows = avail_bytes / layout.stride;
        let row_count = match header.rt_record_count {
            Some(rt_n) => rt_n.min(capacity_rows),
            None => capacity_rows,
        };

        let first_summary = if row_count > 0 && sample.len() >= layout.stride {
            summarize_record_timestamp(&sample[..layout.stride], &layout)
        } else {
            None
        };

        let last_summary = if row_count > 0 {
            let last_off = data_offset + ((row_count - 1) * layout.stride) as u64;
            file.seek(SeekFrom::Start(last_off))
                .map_err(|e| QpeekError::io(path, e))?;
            let mut last_rec = vec![0u8; layout.stride];
            file.read_exact(&mut last_rec)
                .map_err(|e| QpeekError::io(path, e))?;
            summarize_record_timestamp(&last_rec, &layout)
        } else {
            None
        };
        drop(file);

        let raw_payload_bytes = row_count * layout.stride;
        Ok(CachedDsb {
            stamp,
            outer_compression,
            header,
            layout,
            row_count,
            raw_payload_bytes,
            first_summary,
            last_summary,
            backing: DsbBacking::UncompressedFile {
                path: path.to_path_buf(),
                data_offset,
            },
        })
    }
}

fn parse_dsb_from_memory_file(
    stamp: FileStamp,
    outer_compression: CompressionKind,
    file_bytes: &[u8],
) -> QpeekResult<CachedDsb> {
    let header = parse_dsb_header(
        &file_bytes[..file_bytes.len().min(64)],
        file_bytes.len() as u64,
    )?;
    let payload_end = (header.header_len + header.payload_size as usize).min(file_bytes.len());
    let payload = &file_bytes[header.header_len..payload_end];

    let raw = if header.is_zstd_compressed {
        decompress_zstd_stream(payload)?
    } else {
        payload.to_vec()
    };

    let layout = resolve_record_layout(&header, &raw, raw.len())?;
    let capacity_rows = raw.len() / layout.stride;
    let row_count = header
        .rt_record_count
        .map_or(capacity_rows, |n| n.min(capacity_rows));
    let (first_summary, last_summary) = compute_edge_summaries(&raw, &layout, row_count);

    let raw_payload_bytes = row_count * layout.stride;
    Ok(CachedDsb {
        stamp,
        outer_compression,
        header,
        layout,
        row_count,
        raw_payload_bytes,
        first_summary,
        last_summary,
        backing: DsbBacking::Memory(Arc::new(raw)),
    })
}

/// Stream-decompresses a Zstd payload (`ZSTD_decompressStream` semantics via `zstd::stream::read::Decoder`)
/// without requiring frame header content size to be present.
fn decompress_zstd_stream(packed: &[u8]) -> QpeekResult<Vec<u8>> {
    if packed.is_empty() {
        return Ok(Vec::new());
    }
    let mut decoder = zstd::stream::read::Decoder::new(packed)
        .map_err(|e| QpeekError::engine("dsb", format!("zstd init error: {e}")))?;
    let mut out = Vec::with_capacity(packed.len().saturating_mul(3));
    decoder
        .read_to_end(&mut out)
        .map_err(|e| QpeekError::engine("dsb", format!("zstd stream decode error: {e}")))?;
    Ok(out)
}

fn compute_edge_summaries(
    raw: &[u8],
    layout: &DsbRecordLayout,
    row_count: usize,
) -> (Option<String>, Option<String>) {
    if row_count == 0 || raw.len() < layout.stride {
        return (None, None);
    }
    let first = summarize_record_timestamp(&raw[..layout.stride], layout);
    let last_start = (row_count - 1) * layout.stride;
    let last = summarize_record_timestamp(&raw[last_start..last_start + layout.stride], layout);
    (first, last)
}

fn read_up_to(file: &mut std::fs::File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = file.read(&mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(filled)
}

impl DataSource for DsbEngine {
    fn format(&self) -> FileFormat {
        FileFormat::Dsb
    }

    fn inspect_file_tree(&self, path: &Path) -> QpeekResult<(FileStamp, Vec<TreeNode>)> {
        let cached = self.load_or_open(path)?;
        let cols = cached.layout.fields.len();
        let node = TreeNode {
            id: format!("dsb:{}", path.display()),
            name: format!(
                "{} ({})",
                cached.layout.resolved_kind.short_code(),
                cached.layout.struct_name
            ),
            kind: TreeNodeKind::Dataset {
                address: DatasetAddress::new(path, FileFormat::Dsb, "/"),
                shape: vec![cached.row_count, cols],
                dtype_summary: cached.storage_summary(),
            },
            expandable: false,
            badge: Some(format!("{}×{}", cached.row_count, cols)),
            children: None,
        };
        Ok((cached.stamp, vec![node]))
    }

    fn inspect_dataset_meta(&self, address: &DatasetAddress) -> QpeekResult<DatasetMeta> {
        let cached = self.load_or_open(&address.file_path)?;
        let columns = cached.layout.schemas();
        let col_count = columns.len();
        let storage_summary = cached.storage_summary();

        let ratio = if cached.header.payload_size > 0 {
            (cached.raw_payload_bytes as f64) / (cached.header.payload_size as f64)
        } else {
            1.0
        };

        let mut attributes = vec![
            KeyValueAttr {
                key: "block_type".to_string(),
                dtype: "uint16".to_string(),
                value: cached
                    .layout
                    .resolved_kind
                    .description_with_raw(cached.header.raw_type),
            },
            KeyValueAttr {
                key: "block_version".to_string(),
                dtype: "uint16".to_string(),
                value: cached.header.version_description(),
            },
            KeyValueAttr {
                key: "record_struct".to_string(),
                dtype: "struct".to_string(),
                value: format!("{} ({} bytes / record)", cached.layout.struct_name, cached.layout.stride),
            },
            KeyValueAttr {
                key: "record_count".to_string(),
                dtype: "usize".to_string(),
                value: cached.row_count.to_string(),
            },
            KeyValueAttr {
                key: "payload_bytes".to_string(),
                dtype: "info".to_string(),
                value: if cached.header.is_zstd_compressed {
                    format!(
                        "{} B compressed -> {} B raw ({ratio:.2}×)",
                        cached.header.payload_size, cached.raw_payload_bytes
                    )
                } else {
                    format!("{} B uncompressed (Zero-RAM Seek)", cached.raw_payload_bytes)
                },
            },
        ];

        if let Some(cap) = cached.header.rt_capacity {
            attributes.push(KeyValueAttr {
                key: "rt_capacity".to_string(),
                dtype: "usize".to_string(),
                value: cap.to_string(),
            });
        }
        if let Some(rt_date) = cached.header.rt_date {
            attributes.push(KeyValueAttr {
                key: "rt_trading_date".to_string(),
                dtype: "uint32".to_string(),
                value: rt_date.to_string(),
            });
        }
        if let Some(first) = &cached.first_summary {
            attributes.push(KeyValueAttr {
                key: "first_record".to_string(),
                dtype: "timestamp".to_string(),
                value: first.clone(),
            });
        }
        if let Some(last) = &cached.last_summary {
            attributes.push(KeyValueAttr {
                key: "last_record".to_string(),
                dtype: "timestamp".to_string(),
                value: last.clone(),
            });
        }

        Ok(DatasetMeta {
            address: address.clone(),
            file_stamp: cached.stamp,
            row_count: cached.row_count,
            col_count,
            raw_shape: vec![cached.row_count, col_count],
            columns,
            attributes,
            storage_summary: Some(storage_summary),
            csv_info: None,
        })
    }

    fn read_table_slice(&self, req: &SliceRequest) -> QpeekResult<TableSlice> {
        let cached = self.load_or_open(&req.address.file_path)?;
        let total_rows = cached.row_count;
        let total_cols = cached.layout.fields.len();

        let col_indices: Vec<usize> = match &req.col_indices {
            Some(cols) => cols.iter().copied().filter(|&c| c < total_cols).collect(),
            None => (0..total_cols).collect(),
        };

        if req.row_offset >= total_rows || req.row_limit == 0 {
            return Ok(TableSlice {
                address: req.address.clone(),
                file_stamp: cached.stamp,
                row_offset: req.row_offset,
                row_count: 0,
                total_rows,
                col_indices,
                columns: Vec::new(),
            });
        }

        let actual_rows = req.row_limit.min(total_rows - req.row_offset);
        let columns = cached.with_row_bytes(req.row_offset, actual_rows, |raw_slice| {
            decode_slice_columns(raw_slice, &cached.layout, actual_rows, &col_indices)
        })?;

        Ok(TableSlice {
            address: req.address.clone(),
            file_stamp: cached.stamp,
            row_offset: req.row_offset,
            row_count: actual_rows,
            total_rows,
            col_indices,
            columns,
        })
    }

    fn read_chart_series(&self, req: &ChartSeriesRequest) -> QpeekResult<ChartDataResult> {
        let cached = self.load_or_open(&req.address.file_path)?;
        let total_rows = cached.row_count;
        let start = req.row_start.min(total_rows);
        let end = req.row_end.unwrap_or(total_rows).min(total_rows);
        let span = end.saturating_sub(start);

        if span == 0 {
            return match &req.kind {
                ChartSeriesKind::Line { .. } => Ok(ChartDataResult::Lines {
                    address: req.address.clone(),
                    total_rows_scanned: 0,
                    downsampled: false,
                    series: Vec::new(),
                }),
                ChartSeriesKind::Candlestick { .. } => Ok(ChartDataResult::Candles {
                    address: req.address.clone(),
                    total_rows_scanned: 0,
                    downsampled: false,
                    bars: Vec::new(),
                }),
            };
        }

        const DSB_CHART_CHUNK_ROWS: usize = 16_384;

        match &req.kind {
            ChartSeriesKind::Line { x_col, y_cols } => {
                let valid_y: Vec<(usize, String)> = y_cols
                    .iter()
                    .filter_map(|&yc| {
                        cached
                            .layout
                            .fields
                            .get(yc)
                            .map(|f| (yc, f.name.clone()))
                    })
                    .collect();
                let mut downsamplers: Vec<(String, StreamingLineDownsampler)> = valid_y
                    .iter()
                    .map(|(_, name)| {
                        (
                            name.clone(),
                            StreamingLineDownsampler::new(span, start, req.target_buckets),
                        )
                    })
                    .collect();

                let mut offset = start;
                while offset < end {
                    let take = (end - offset).min(DSB_CHART_CHUNK_ROWS);
                    let base = offset - start;
                    cached.with_row_bytes(offset, take, |raw_slice| {
                        let xs_vec =
                            x_col.map(|xc| extract_field_f64_vec(raw_slice, &cached.layout, take, xc));
                        for (s_idx, &(yc, _)) in valid_y.iter().enumerate() {
                            let ys = extract_field_f64_vec(raw_slice, &cached.layout, take, yc);
                            let ds = &mut downsamplers[s_idx].1;
                            for (i, &y) in ys.iter().enumerate() {
                                let xv = xs_vec.as_ref().and_then(|v| v.get(i).copied());
                                ds.push(base + i, xv, y);
                            }
                        }
                    })?;
                    offset += take;
                }

                let mut any_downsampled = false;
                let series = downsamplers
                    .into_iter()
                    .map(|(name, ds)| {
                        let (is_ds, pts) = ds.finish();
                        any_downsampled |= is_ds;
                        (name, pts)
                    })
                    .collect();

                Ok(ChartDataResult::Lines {
                    address: req.address.clone(),
                    total_rows_scanned: span,
                    downsampled: any_downsampled,
                    series,
                })
            }

            ChartSeriesKind::Candlestick {
                time_col,
                open_col,
                high_col,
                low_col,
                close_col,
                volume_col,
            } => {
                let mut agg = StreamingOhlcvDownsampler::new(span, req.target_buckets);
                let mut offset = start;
                while offset < end {
                    let take = (end - offset).min(DSB_CHART_CHUNK_ROWS);
                    let base = offset - start;
                    cached.with_row_bytes(offset, take, |raw_slice| {
                        let times = time_col
                            .map(|tc| extract_field_opt_i64_vec(raw_slice, &cached.layout, take, tc));
                        let opens = extract_field_f64_vec(raw_slice, &cached.layout, take, *open_col);
                        let highs = extract_field_f64_vec(raw_slice, &cached.layout, take, *high_col);
                        let lows = extract_field_f64_vec(raw_slice, &cached.layout, take, *low_col);
                        let closes =
                            extract_field_f64_vec(raw_slice, &cached.layout, take, *close_col);
                        let vols = volume_col
                            .map(|vc| extract_field_f64_vec(raw_slice, &cached.layout, take, vc));

                        for i in 0..take {
                            let row_idx = offset + i;
                            agg.push(
                                base + i,
                                OhlcvBar {
                                    source_row_start: row_idx,
                                    source_row_end: row_idx,
                                    timestamp_raw: times.as_ref().and_then(|t| t[i]),
                                    open: opens[i],
                                    high: highs[i],
                                    low: lows[i],
                                    close: closes[i],
                                    volume: vols.as_ref().map(|v| v[i]),
                                },
                            );
                        }
                    })?;
                    offset += take;
                }

                let (downsampled, bars) = agg.finish();
                Ok(ChartDataResult::Candles {
                    address: req.address.clone(),
                    total_rows_scanned: span,
                    downsampled,
                    bars,
                })
            }
        }
    }

    fn invalidate_cache(&self, path: Option<&Path>) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        match path {
            Some(target) => {
                cache.remove(target);
                lru.retain(|p| p != target);
                global_cache_remove(FileFormat::Dsb, Some(target));
            }
            None => {
                cache.clear();
                lru.clear();
                global_cache_remove(FileFormat::Dsb, None);
            }
        }
    }

    fn invalidate_cache_prefix(&self, dir_prefix: &Path) {
        let mut cache = self.cache.lock().unwrap();
        let mut lru = self.lru.lock().unwrap();
        let victims: Vec<PathBuf> = cache
            .keys()
            .filter(|p| p.starts_with(dir_prefix))
            .cloned()
            .collect();
        for v in victims {
            cache.remove(&v);
            lru.retain(|p| p != &v);
            global_cache_remove(FileFormat::Dsb, Some(&v));
        }
    }
}
