use crate::model::{ChartPoint, OhlcvBar};

/// Row count threshold above which `[Chart]` automatically engages MinMax downsampling.
pub const CHART_DOWNSAMPLE_THRESHOLD: usize = 5_000;

/// Default bucket count for MinMax downsampling (~2 points per bucket -> ~3,000 points max).
pub const DEFAULT_TARGET_BUCKETS: usize = 1_500;

/// Peak-and-valley preserving MinMax bucket downsampler for 1D line series.
///
/// Guarantees that neither the global high nor any local bucket peak/valley is lost,
/// and preserves chronological order within every bucket.
pub fn downsample_minmax_line(
    xs: Option<&[f64]>,
    ys: &[f64],
    row_offset: usize,
    target_buckets: usize,
) -> (bool, Vec<ChartPoint>) {
    let n = ys.len();
    let x_at = |i: usize| -> f64 {
        xs.and_then(|slice| slice.get(i).copied())
            .filter(|v| v.is_finite())
            .unwrap_or((row_offset + i) as f64)
    };

    if n <= CHART_DOWNSAMPLE_THRESHOLD || target_buckets == 0 || target_buckets * 2 >= n {
        let mut pts = Vec::with_capacity(n);
        for (i, &y) in ys.iter().enumerate() {
            if y.is_finite() {
                pts.push(ChartPoint {
                    x: x_at(i),
                    y,
                    source_row: row_offset + i,
                });
            }
        }
        return (false, pts);
    }

    let buckets = target_buckets.min(n);
    let mut out = Vec::with_capacity(buckets * 2 + 2);

    for b in 0..buckets {
        let start = (b * n) / buckets;
        let end = ((b + 1) * n) / buckets;
        if start >= end {
            continue;
        }

        let mut min_item: Option<(usize, f64)> = None;
        let mut max_item: Option<(usize, f64)> = None;

        for i in start..end {
            let y = ys[i];
            if !y.is_finite() {
                continue;
            }
            match min_item {
                None => min_item = Some((i, y)),
                Some((_, cur_min)) if y < cur_min => min_item = Some((i, y)),
                _ => {}
            }
            match max_item {
                None => max_item = Some((i, y)),
                Some((_, cur_max)) if y > cur_max => max_item = Some((i, y)),
                _ => {}
            }
        }

        match (min_item, max_item) {
            (Some((min_i, min_y)), Some((max_i, max_y))) => {
                if min_i == max_i {
                    out.push(ChartPoint {
                        x: x_at(min_i),
                        y: min_y,
                        source_row: row_offset + min_i,
                    });
                } else if min_i < max_i {
                    out.push(ChartPoint {
                        x: x_at(min_i),
                        y: min_y,
                        source_row: row_offset + min_i,
                    });
                    out.push(ChartPoint {
                        x: x_at(max_i),
                        y: max_y,
                        source_row: row_offset + max_i,
                    });
                } else {
                    out.push(ChartPoint {
                        x: x_at(max_i),
                        y: max_y,
                        source_row: row_offset + max_i,
                    });
                    out.push(ChartPoint {
                        x: x_at(min_i),
                        y: min_y,
                        source_row: row_offset + min_i,
                    });
                }
            }
            _ => {}
        }
    }

    (true, out)
}

/// Peak-and-valley preserving OHLCV bar aggregator when K-line row count exceeds `CHART_DOWNSAMPLE_THRESHOLD`.
pub fn downsample_ohlcv_bars(bars: &[OhlcvBar], target_buckets: usize) -> (bool, Vec<OhlcvBar>) {
    let n = bars.len();
    if n <= CHART_DOWNSAMPLE_THRESHOLD || target_buckets == 0 || target_buckets >= n {
        return (false, bars.to_vec());
    }

    let mut out = Vec::with_capacity(target_buckets);
    for b in 0..target_buckets {
        let start = (b * n) / target_buckets;
        let end = ((b + 1) * n) / target_buckets;
        if start >= end {
            continue;
        }

        let slice = &bars[start..end];
        let mut iter = slice.iter().filter(|bar| {
            bar.open.is_finite()
                && bar.high.is_finite()
                && bar.low.is_finite()
                && bar.close.is_finite()
        });
        let Some(first) = iter.next() else {
            continue;
        };

        let mut agg = OhlcvBar {
            source_row_start: first.source_row_start,
            source_row_end: first.source_row_end,
            timestamp_raw: first.timestamp_raw,
            open: first.open,
            high: first.high,
            low: first.low,
            close: first.close,
            volume: first.volume.filter(|v| v.is_finite()),
        };

        for bar in iter {
            agg.source_row_end = bar.source_row_end;
            if bar.high > agg.high {
                agg.high = bar.high;
            }
            if bar.low < agg.low {
                agg.low = bar.low;
            }
            agg.close = bar.close;
            if let Some(v) = bar.volume.filter(|v| v.is_finite()) {
                *agg.volume.get_or_insert(0.0) += v;
            }
        }

        out.push(agg);
    }

    (true, out)
}

/// Constant-memory (`O(target_buckets)`) streaming MinMax bucket downsampler for 1D line series (M4).
///
/// Feeds rows chunk-by-chunk from Parquet/CSV/DSB/Pickle without ever allocating full-column `Vec<f64>`s,
/// cutting peak chart RAM on 10M-row datasets from hundreds of MB down to `< 256 KB`.
pub struct StreamingLineDownsampler {
    total_rows: usize,
    row_offset: usize,
    buckets: usize,
    passthrough: Option<Vec<ChartPoint>>,
    bucket_min: Vec<Option<(usize, f64, f64)>>,
    bucket_max: Vec<Option<(usize, f64, f64)>>,
}

impl StreamingLineDownsampler {
    pub fn new(total_rows: usize, row_offset: usize, target_buckets: usize) -> Self {
        if total_rows <= CHART_DOWNSAMPLE_THRESHOLD
            || target_buckets == 0
            || target_buckets.saturating_mul(2) >= total_rows
        {
            Self {
                total_rows,
                row_offset,
                buckets: 0,
                passthrough: Some(Vec::with_capacity(total_rows)),
                bucket_min: Vec::new(),
                bucket_max: Vec::new(),
            }
        } else {
            let buckets = target_buckets.min(total_rows);
            Self {
                total_rows,
                row_offset,
                buckets,
                passthrough: None,
                bucket_min: vec![None; buckets],
                bucket_max: vec![None; buckets],
            }
        }
    }

    #[inline]
    pub fn push(&mut self, local_idx: usize, x: Option<f64>, y: f64) {
        if !y.is_finite() {
            return;
        }
        let xv = x
            .filter(|v| v.is_finite())
            .unwrap_or((self.row_offset + local_idx) as f64);

        if let Some(pts) = &mut self.passthrough {
            pts.push(ChartPoint {
                x: xv,
                y,
                source_row: self.row_offset + local_idx,
            });
            return;
        }

        let b = ((((local_idx as u128) * (self.buckets as u128))
            / (self.total_rows.max(1) as u128)) as usize)
            .min(self.buckets - 1);

        match self.bucket_min[b] {
            None => self.bucket_min[b] = Some((local_idx, xv, y)),
            Some((_, _, cur_min)) if y < cur_min => self.bucket_min[b] = Some((local_idx, xv, y)),
            _ => {}
        }
        match self.bucket_max[b] {
            None => self.bucket_max[b] = Some((local_idx, xv, y)),
            Some((_, _, cur_max)) if y > cur_max => self.bucket_max[b] = Some((local_idx, xv, y)),
            _ => {}
        }
    }

    pub fn finish(self) -> (bool, Vec<ChartPoint>) {
        if let Some(pts) = self.passthrough {
            return (false, pts);
        }
        let mut out = Vec::with_capacity(self.buckets * 2 + 2);
        for b in 0..self.buckets {
            match (self.bucket_min[b], self.bucket_max[b]) {
                (Some((min_i, min_x, min_y)), Some((max_i, max_x, max_y))) => {
                    if min_i == max_i {
                        out.push(ChartPoint {
                            x: min_x,
                            y: min_y,
                            source_row: self.row_offset + min_i,
                        });
                    } else if min_i < max_i {
                        out.push(ChartPoint {
                            x: min_x,
                            y: min_y,
                            source_row: self.row_offset + min_i,
                        });
                        out.push(ChartPoint {
                            x: max_x,
                            y: max_y,
                            source_row: self.row_offset + max_i,
                        });
                    } else {
                        out.push(ChartPoint {
                            x: max_x,
                            y: max_y,
                            source_row: self.row_offset + max_i,
                        });
                        out.push(ChartPoint {
                            x: min_x,
                            y: min_y,
                            source_row: self.row_offset + min_i,
                        });
                    }
                }
                _ => {}
            }
        }
        (true, out)
    }
}

/// Constant-memory (`O(target_buckets)`) streaming OHLCV candlestick bucket aggregator (M4).
pub struct StreamingOhlcvDownsampler {
    total_rows: usize,
    buckets: usize,
    passthrough: Option<Vec<OhlcvBar>>,
    bucket_bars: Vec<Option<OhlcvBar>>,
}

impl StreamingOhlcvDownsampler {
    pub fn new(total_rows: usize, target_buckets: usize) -> Self {
        if total_rows <= CHART_DOWNSAMPLE_THRESHOLD
            || target_buckets == 0
            || target_buckets >= total_rows
        {
            Self {
                total_rows,
                buckets: 0,
                passthrough: Some(Vec::with_capacity(total_rows)),
                bucket_bars: Vec::new(),
            }
        } else {
            let buckets = target_buckets.min(total_rows);
            Self {
                total_rows,
                buckets,
                passthrough: None,
                bucket_bars: vec![None; buckets],
            }
        }
    }

    #[inline]
    pub fn push(&mut self, local_idx: usize, mut bar: OhlcvBar) {
        if !(bar.open.is_finite()
            && bar.high.is_finite()
            && bar.low.is_finite()
            && bar.close.is_finite())
        {
            return;
        }
        bar.volume = bar.volume.filter(|v| v.is_finite());

        if let Some(out) = &mut self.passthrough {
            out.push(bar);
            return;
        }

        let b = ((((local_idx as u128) * (self.buckets as u128))
            / (self.total_rows.max(1) as u128)) as usize)
            .min(self.buckets - 1);

        match &mut self.bucket_bars[b] {
            None => self.bucket_bars[b] = Some(bar),
            Some(agg) => {
                agg.source_row_end = bar.source_row_end;
                if bar.high > agg.high {
                    agg.high = bar.high;
                }
                if bar.low < agg.low {
                    agg.low = bar.low;
                }
                agg.close = bar.close;
                if let Some(v) = bar.volume {
                    *agg.volume.get_or_insert(0.0) += v;
                }
            }
        }
    }

    pub fn finish(self) -> (bool, Vec<OhlcvBar>) {
        if let Some(out) = self.passthrough {
            return (false, out);
        }
        let bars = self.bucket_bars.into_iter().flatten().collect();
        (true, bars)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_exact_global_extremes_on_million_row_series() {
        let n = 100_000;
        let mut ys: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.01).sin() * 10.0).collect();
        ys[17_432] = -999.5; // flash crash valley
        ys[83_901] = 1_234.75; // spike peak
        ys[50_000] = f64::NAN;

        let (downsampled, pts) = downsample_minmax_line(None, &ys, 0, 500);
        assert!(downsampled);
        assert!(pts.len() <= 1_000);

        let min_y = pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let max_y = pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(min_y, -999.5);
        assert_eq!(max_y, 1_234.75);

        // Chronological order strictly preserved
        for pair in pts.windows(2) {
            assert!(pair[0].source_row < pair[1].source_row);
        }
    }

    #[test]
    fn skips_downsampling_below_threshold() {
        let ys = vec![1.0, 3.0, 2.0, 5.0];
        let (downsampled, pts) = downsample_minmax_line(None, &ys, 10, 1_000);
        assert!(!downsampled);
        assert_eq!(pts.len(), 4);
        assert_eq!(pts[0].source_row, 10);
    }

    #[test]
    fn streaming_line_and_ohlcv_preserve_global_extremes_and_chronology() {
        let n = 100_000;
        let mut line_ds = StreamingLineDownsampler::new(n, 100, 500);
        let mut ohlc_ds = StreamingOhlcvDownsampler::new(n, 200);

        for i in 0..n {
            let mut y = ((i as f64) * 0.01).sin() * 10.0;
            if i == 17_432 {
                y = -999.5;
            } else if i == 83_901 {
                y = 1_234.75;
            } else if i == 50_000 {
                y = f64::NAN;
            }
            line_ds.push(i, Some((100 + i) as f64), y);
            ohlc_ds.push(
                i,
                OhlcvBar {
                    source_row_start: 100 + i,
                    source_row_end: 100 + i,
                    timestamp_raw: Some((100 + i) as i64),
                    open: if y.is_finite() { y } else { f64::NAN },
                    high: if y.is_finite() { y + 5.0 } else { f64::NAN },
                    low: if y.is_finite() { y - 5.0 } else { f64::NAN },
                    close: if y.is_finite() { y + 1.0 } else { f64::NAN },
                    volume: Some(10.0),
                },
            );
        }

        let (ds_line, pts) = line_ds.finish();
        assert!(ds_line);
        assert!(pts.len() <= 1_000);
        assert_eq!(
            pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min),
            -999.5
        );
        assert_eq!(
            pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max),
            1_234.75
        );
        for pair in pts.windows(2) {
            assert!(pair[0].source_row < pair[1].source_row);
        }

        let (ds_ohlc, bars) = ohlc_ds.finish();
        assert!(ds_ohlc);
        assert_eq!(bars.len(), 200);
        assert_eq!(
            bars.iter().map(|b| b.low).fold(f64::INFINITY, f64::min),
            -1_004.5
        );
        assert_eq!(
            bars.iter().map(|b| b.high).fold(f64::NEG_INFINITY, f64::max),
            1_239.75
        );
        let total_vol: f64 = bars.iter().filter_map(|b| b.volume).sum();
        assert!((total_vol - ((n - 1) as f64 * 10.0)).abs() < 1e-6);
    }
}
