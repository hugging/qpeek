use std::fs::{self, OpenOptions};
use std::io::Write;

use encoding_rs::{BIG5, EUC_KR, GB18030, SHIFT_JIS};
use qpeek_core::{
    CellRef, ChartDataResult, ChartSeriesKind, ChartSeriesRequest, CsvDelimiterChoice,
    CsvDialectOverride, CsvEncodingChoice, DataSource, DatasetAddress, FileFormat, LogicalType,
    SliceRequest, TimestampEncoding,
};

use crate::CsvEngine;

#[test]
fn sniffs_all_delimiters_and_header_vs_headerless_and_plain_text() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = CsvEngine::new();

    // 1. Comma CSV with header + leading-zero stock code preserved as String
    let csv_path = dir.path().join("quotes.csv");
    fs::write(
        &csv_path,
        "trade_date,symbol,close,volume\n20261204,000001,12.35,1000\n20261205,000002,12.80,1500\n",
    )
    .unwrap();
    let addr = DatasetAddress::new(&csv_path, FileFormat::Csv, "/");
    let meta = engine.inspect_dataset_meta(&addr).unwrap();
    let info = meta.csv_info.unwrap();
    assert_eq!(info.delimiter, CsvDelimiterChoice::Comma);
    assert!(info.has_header);
    assert_eq!(meta.row_count, 2);
    assert_eq!(meta.col_count, 4);
    assert_eq!(meta.columns[0].logical_type, LogicalType::Int64);
    assert_eq!(
        meta.columns[0].inferred_timestamp,
        Some(TimestampEncoding::CalendarDate8)
    );
    assert_eq!(meta.columns[1].logical_type, LogicalType::Utf8);
    assert_eq!(meta.columns[2].logical_type, LogicalType::Float64);

    // 2. Tab TSV
    let tsv_path = dir.path().join("bars.tsv");
    fs::write(&tsv_path, "ts\topen\tclose\n100\t1.5\t1.6\n200\t1.6\t1.7\n").unwrap();
    let meta_tsv = engine
        .inspect_dataset_meta(&DatasetAddress::new(&tsv_path, FileFormat::Csv, "/"))
        .unwrap();
    assert_eq!(meta_tsv.csv_info.unwrap().delimiter, CsvDelimiterChoice::Tab);
    assert!(meta_tsv.csv_info.unwrap().has_header);
    assert_eq!(meta_tsv.col_count, 3);

    // 3. Pipe `|` TXT
    let pipe_path = dir.path().join("settle.txt");
    fs::write(
        &pipe_path,
        "date|account|balance\n20261204|A001|100000.5\n20261205|A001|102500.0\n",
    )
    .unwrap();
    let meta_pipe = engine
        .inspect_dataset_meta(&DatasetAddress::new(&pipe_path, FileFormat::Csv, "/"))
        .unwrap();
    assert_eq!(meta_pipe.csv_info.unwrap().delimiter, CsvDelimiterChoice::Pipe);
    assert!(meta_pipe.csv_info.unwrap().has_header);

    // 4. Semicolon `;` CSV
    let semi_path = dir.path().join("eu.csv");
    fs::write(&semi_path, "id;px;qty\n1;99.5;10\n2;100.2;20\n").unwrap();
    let meta_semi = engine
        .inspect_dataset_meta(&DatasetAddress::new(&semi_path, FileFormat::Csv, "/"))
        .unwrap();
    assert_eq!(
        meta_semi.csv_info.unwrap().delimiter,
        CsvDelimiterChoice::Semicolon
    );

    // 5. Whitespace aligned matrix WITHOUT header -> must NOT swallow row 0!
    let ws_path = dir.path().join("matrix.txt");
    fs::write(
        &ws_path,
        "20261204   100.5   101.2   500\n20261205   101.2   102.0   620\n20261206   102.0   101.8   480\n",
    )
    .unwrap();
    let meta_ws = engine
        .inspect_dataset_meta(&DatasetAddress::new(&ws_path, FileFormat::Csv, "/"))
        .unwrap();
    let info_ws = meta_ws.csv_info.unwrap();
    assert_eq!(info_ws.delimiter, CsvDelimiterChoice::Whitespace);
    assert!(!info_ws.has_header);
    assert_eq!(meta_ws.row_count, 3);
    assert_eq!(meta_ws.col_count, 4);
    assert_eq!(meta_ws.columns[0].name, "col_0");

    // 6. Plain unstructured text log -> degrades cleanly to 1-column `line` view
    let log_path = dir.path().join("strategy.txt");
    fs::write(
        &log_path,
        "[INFO] Engine started cleanly\n[WARN] Reconnecting gateway in 3s...\nDone.\n",
    )
    .unwrap();
    let meta_log = engine
        .inspect_dataset_meta(&DatasetAddress::new(&log_path, FileFormat::Csv, "/"))
        .unwrap();
    assert_eq!(meta_log.csv_info.unwrap().delimiter, CsvDelimiterChoice::None);
    assert_eq!(meta_log.col_count, 1);
    assert_eq!(meta_log.columns[0].name, "line");
    assert_eq!(meta_log.row_count, 3);
}

#[test]
fn detects_cjk_gb18030_big5_shift_jis_utf16_and_guards_pipe_trail_byte_trap() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = CsvEngine::new();

    // 1. GB18030/GBK pipe-delimited Chinese futures settlement containing characters whose
    //    GBK trail byte is 0x7C ('|'), e.g. '哌' (0xDF 0x7C) and '钶' / '沪锌主力'!
    let gbk_text = "合约代码|合约名称|收盘价|备注\r\nZN2701|沪锌主力|24850.5|哌正常成交\r\nRB2505|螺纹钢主力|3521.0|夜盘收盘\r\n";
    let (gbk_bytes, _, had_err) = GB18030.encode(gbk_text);
    assert!(!had_err);
    // Confirm 0x7C genuinely appears inside the GBK character bytes (not only as ASCII delimiter)
    assert!(gbk_bytes.windows(2).any(|w| w[0] >= 0x80 && w[1] == b'|'));

    let gbk_path = dir.path().join("settlement_gbk.txt");
    fs::write(&gbk_path, gbk_bytes.as_ref()).unwrap();
    let gbk_addr = DatasetAddress::new(&gbk_path, FileFormat::Csv, "/");
    let gbk_meta = engine.inspect_dataset_meta(&gbk_addr).unwrap();
    let gbk_info = gbk_meta.csv_info.unwrap();
    assert_eq!(gbk_info.encoding, CsvEncodingChoice::Gb18030);
    assert_eq!(gbk_info.delimiter, CsvDelimiterChoice::Pipe);
    assert!(gbk_info.has_header);
    assert_eq!(gbk_meta.col_count, 4);
    assert_eq!(gbk_meta.columns[1].name, "合约名称");

    let gbk_slice = engine
        .read_table_slice(&SliceRequest {
            address: gbk_addr,
            row_offset: 0,
            row_limit: 10,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(gbk_slice.row_count, 2);
    assert_eq!(gbk_slice.columns[1].cell_at(0), CellRef::Str("沪锌主力"));
    assert_eq!(gbk_slice.columns[3].cell_at(0), CellRef::Str("哌正常成交"));

    // 2. UTF-8 with BOM -> BOM must be stripped from first header column name
    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice("品种,价格\n黄金,618.5\n白银,7.92\n".as_bytes());
    let bom_path = dir.path().join("utf8_bom.csv");
    fs::write(&bom_path, &utf8_bom).unwrap();
    let bom_meta = engine
        .inspect_dataset_meta(&DatasetAddress::new(&bom_path, FileFormat::Csv, "/"))
        .unwrap();
    assert_eq!(bom_meta.csv_info.unwrap().encoding, CsvEncodingChoice::Utf8);
    assert!(bom_meta.csv_info.unwrap().has_bom);
    assert_eq!(bom_meta.columns[0].name, "品种");

    // 3. UTF-16LE with BOM (Excel "Unicode 文本 .txt")
    let u16_text = "股票\t涨跌幅\r\n贵州茅台\t1.85\r\n宁德时代\t-0.42\r\n";
    let mut u16_le = vec![0xFF, 0xFE];
    for unit in u16_text.encode_utf16() {
        u16_le.extend_from_slice(&unit.to_le_bytes());
    }
    let u16_path = dir.path().join("excel_unicode.txt");
    fs::write(&u16_path, &u16_le).unwrap();
    let u16_addr = DatasetAddress::new(&u16_path, FileFormat::Csv, "/");
    let u16_meta = engine.inspect_dataset_meta(&u16_addr).unwrap();
    assert_eq!(u16_meta.csv_info.unwrap().encoding, CsvEncodingChoice::Utf16Le);
    assert_eq!(u16_meta.csv_info.unwrap().delimiter, CsvDelimiterChoice::Tab);
    assert_eq!(u16_meta.row_count, 2);
    let u16_slice = engine
        .read_table_slice(&SliceRequest {
            address: u16_addr,
            row_offset: 0,
            row_limit: 5,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(u16_slice.columns[0].cell_at(0), CellRef::Str("贵州茅台"));
    assert_eq!(u16_slice.columns[1].cell_at(1), CellRef::Float64(-0.42));

    // 4. Shift_JIS Japanese CSV
    let sjis_text = "銘柄,終値\nトヨタ自動車,2850.5\nソニーグループ,3120.0\n";
    let (sjis_bytes, _, _) = SHIFT_JIS.encode(sjis_text);
    let sjis_path = dir.path().join("tokyo.csv");
    fs::write(&sjis_path, sjis_bytes.as_ref()).unwrap();
    let sjis_meta = engine
        .inspect_dataset_meta(&DatasetAddress::new(&sjis_path, FileFormat::Csv, "/"))
        .unwrap();
    assert_eq!(
        sjis_meta.csv_info.unwrap().encoding,
        CsvEncodingChoice::ShiftJis
    );
    assert_eq!(sjis_meta.columns[0].name, "銘柄");

    // 5. Big5 Traditional Chinese CSV + manual override verification
    let big5_text = "代號,名稱,收盤\n2330,台積電,1050.0\n2317,鴻海,210.5\n";
    let (big5_bytes, _, _) = BIG5.encode(big5_text);
    let big5_path = dir.path().join("taipei.csv");
    fs::write(&big5_path, big5_bytes.as_ref()).unwrap();
    let mut big5_addr = DatasetAddress::new(&big5_path, FileFormat::Csv, "/");
    big5_addr.csv_override = Some(CsvDialectOverride {
        encoding: CsvEncodingChoice::Big5,
        delimiter: CsvDelimiterChoice::Comma,
        has_header: Some(true),
    });
    let big5_slice = engine
        .read_table_slice(&SliceRequest {
            address: big5_addr,
            row_offset: 0,
            row_limit: 5,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(big5_slice.columns[1].cell_at(0), CellRef::Str("台積電"));

    // 6. EUC-KR Korean CSV auto-detection
    let kr_text = "종목코드,종목명,가격,거래량\n005930,삼성전자,78500,120000\n000660,SK하이닉스,192000,85000\n";
    let (kr_bytes, _, _) = EUC_KR.encode(kr_text);
    let kr_path = dir.path().join("seoul.csv");
    fs::write(&kr_path, kr_bytes.as_ref()).unwrap();
    let kr_meta = engine
        .inspect_dataset_meta(&DatasetAddress::new(&kr_path, FileFormat::Csv, "/"))
        .unwrap();
    assert_eq!(kr_meta.csv_info.unwrap().encoding, CsvEncodingChoice::EucKr);
    assert_eq!(kr_meta.columns[1].name, "종목명");
}

#[test]
fn sparse_index_random_access_incremental_hot_reload_and_zero_hold() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("live_ticks.csv");

    {
        let mut f = fs::File::create(&path).unwrap();
        writeln!(f, "trade_date,time,symbol,close,note").unwrap();
        for i in 0..3500usize {
            let hh = 9 + (i / 3600);
            let mm = (i / 60) % 60;
            let ss = i % 60;
            let time_ms = hh * 10_000_000 + mm * 100_000 + ss * 1_000 + 500;
            if i == 2500 {
                // Quoted multiline field right in the middle of checkpoint range!
                writeln!(f, "20261204,{time_ms},ZN2701,{:.2},\"lineA\nlineB\"", 24000.0 + i as f64 * 0.5).unwrap();
            } else {
                writeln!(f, "20261204,{time_ms},ZN2701,{:.2},ok_{i}", 24000.0 + i as f64 * 0.5).unwrap();
            }
        }
    }

    let engine = CsvEngine::new();
    let addr = DatasetAddress::new(&path, FileFormat::Csv, "/");
    let meta = engine.inspect_dataset_meta(&addr).unwrap();
    assert_eq!(meta.row_count, 3500);
    assert_eq!(
        meta.columns[1].inferred_timestamp,
        Some(TimestampEncoding::TimeOfDayMillis9)
    );

    // O(1) random-access seek across multiple 1,024-row checkpoints (including quoted newline!)
    let mid = engine
        .read_table_slice(&SliceRequest {
            address: addr.clone(),
            row_offset: 2500,
            row_limit: 3,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(mid.row_count, 3);
    assert_eq!(mid.columns[3].cell_at(0), CellRef::Float64(25250.0));
    assert_eq!(mid.columns[4].cell_at(0), CellRef::Str("lineA\nlineB"));
    assert_eq!(mid.columns[4].cell_at(1), CellRef::Str("ok_2501"));

    // External live writer appends 1,500 rows with zero handle locking!
    {
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        for i in 3500..5000usize {
            writeln!(f, "20261204,145957500,ZN2701,{:.2},appended_{i}", 24000.0 + i as f64 * 0.5).unwrap();
        }
    }
    engine.invalidate_cache(Some(&path));
    let meta2 = engine.inspect_dataset_meta(&addr).unwrap();
    assert_eq!(meta2.row_count, 5000);

    let tail = engine
        .read_table_slice(&SliceRequest {
            address: addr.clone(),
            row_offset: 4998,
            row_limit: 2,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(tail.row_count, 2);
    assert_eq!(tail.columns[4].cell_at(1), CellRef::Str("appended_4999"));

    // External writer truncates & completely rewrites the file -> F5 reload handles shrink cleanly!
    fs::write(&path, "trade_date,time,symbol,close,note\n20261205,090000000,ZN2701,25500.0,reset\n").unwrap();
    engine.invalidate_cache(Some(&path));
    let meta3 = engine.inspect_dataset_meta(&addr).unwrap();
    assert_eq!(meta3.row_count, 1);
}

#[test]
fn handles_dirty_rows_compressed_gz_zst_and_chart_minmax_downsampling() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = CsvEngine::new();

    // 1. 6,000-row OHLCV CSV -> MinMax downsampling + dirty string on row 400
    let mut csv_payload = String::from("ts,open,high,low,close,volume\n");
    for i in 0..6000usize {
        let base = 100.0 + (i as f64 * 0.01);
        let high = if i == 3333 { 999.0 } else { base + 1.0 };
        let low = if i == 4444 { 1.0 } else { base - 1.0 };
        csv_payload.push_str(&format!(
            "{},{base:.2},{high:.2},{low:.2},{:.2},{}\n",
            1_700_000_000 + i,
            base + 0.5,
            100 + i
        ));
    }

    // Write as `.csv.gz`
    let gz_path = dir.path().join("bars_6k.csv.gz");
    {
        let f = fs::File::create(&gz_path).unwrap();
        let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        enc.write_all(csv_payload.as_bytes()).unwrap();
        enc.finish().unwrap();
    }
    let gz_addr = DatasetAddress::new(&gz_path, FileFormat::Csv, "/");
    let gz_meta = engine.inspect_dataset_meta(&gz_addr).unwrap();
    assert_eq!(gz_meta.row_count, 6000);

    let chart = engine
        .read_chart_series(&ChartSeriesRequest {
            address: gz_addr,
            row_start: 0,
            row_end: None,
            target_buckets: 500,
            kind: ChartSeriesKind::Candlestick {
                time_col: Some(0),
                open_col: 1,
                high_col: 2,
                low_col: 3,
                close_col: 4,
                volume_col: Some(5),
            },
        })
        .unwrap();
    match chart {
        ChartDataResult::Candles {
            bars,
            total_rows_scanned,
            downsampled,
            ..
        } => {
            assert_eq!(total_rows_scanned, 6000);
            assert!(downsampled);
            let global_max = bars.iter().map(|b| b.high).fold(f64::NEG_INFINITY, f64::max);
            let global_min = bars.iter().map(|b| b.low).fold(f64::INFINITY, f64::min);
            assert!((global_max - 999.0).abs() < 1e-6);
            assert!((global_min - 1.0).abs() < 1e-6);
        }
        _ => panic!("expected candles"),
    }

    // 2. `.txt.zst` with dirty non-numeric value after schema sample window (> 256 rows)
    let mut dirty = String::from("id|val\n");
    for i in 0..300usize {
        if i == 290 {
            dirty.push_str("290|停牌\n");
        } else {
            dirty.push_str(&format!("{i}|{}\n", i * 10));
        }
    }
    let zst_path = dir.path().join("dirty.txt.zst");
    let compressed = zstd::stream::encode_all(dirty.as_bytes(), 1).unwrap();
    fs::write(&zst_path, compressed).unwrap();
    let zst_addr = DatasetAddress::new(&zst_path, FileFormat::Csv, "/");
    let zst_meta = engine.inspect_dataset_meta(&zst_addr).unwrap();
    assert_eq!(zst_meta.columns[1].logical_type, LogicalType::Int64);

    // Reading page containing dirty row 290 gracefully promotes to Strings instead of failing!
    let slice = engine
        .read_table_slice(&SliceRequest {
            address: zst_addr,
            row_offset: 288,
            row_limit: 5,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(slice.row_count, 5);
    assert_eq!(slice.columns[1].cell_at(2), CellRef::Str("停牌"));
}

#[test]
fn prefix_sparse_index_respects_limit_and_refreshes_exact_count() {
    use crate::index::SparseLineIndex;

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("prefix_test.csv");
    {
        let mut f = fs::File::create(&path).unwrap();
        writeln!(f, "id,symbol,price").unwrap();
        for i in 0..2000usize {
            writeln!(f, "{i},IF2612,{:.2}", 3500.0 + i as f64 * 0.25).unwrap();
        }
    }
    let file_len = fs::metadata(&path).unwrap().len();
    assert!(file_len > 8192);

    // Scan only an 8 KiB prefix; must stop at 8 KiB (not EOF!) and extrapolate accurately.
    let prefix =
        SparseLineIndex::build_prefix_from_file(&path, 0, 8192, CsvEncodingChoice::Utf8, true)
            .unwrap();
    assert!(prefix.is_partial);
    assert_eq!(prefix.indexed_bytes, 8192);
    assert!(prefix.total_records < 2001);
    assert!(
        (1500..=2600).contains(&prefix.estimated_total_records),
        "extrapolated rows {} out of expected range for 2001-record file",
        prefix.estimated_total_records
    );

    // Finalizing via `refresh_from_file` must yield exact 2,001 records (header + 2,000 rows), never doubled!
    let full = prefix.refresh_from_file(&path).unwrap();
    assert!(!full.is_partial);
    assert_eq!(full.indexed_bytes, file_len);
    assert_eq!(full.total_records, 2001);
    assert_eq!(full.effective_total_records(), 2001);
}

#[test]
fn reads_cffex_l2_log_and_plots_string_micros_time_column_as_chart_x_axis() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("cffex_l2-20240531.log");
    fs::write(
        &path,
        concat!(
            "HO2406-C-1950,09:29:00,100,535.400000,0,0.000000,48.000000,500.000000,1,534.800000,1,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,09:29:08:694:595,09:29:08,694595\n",
            "HO2406-C-2000,09:29:00,100,474.800000,0,0.000000,41.000000,452.800000,1,481.800000,1,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,09:29:08:694:632,09:29:08,694632\n",
            "HO2406-C-2050,09:29:00,100,448.000000,0,0.000000,50.000000,403.000000,1,432.000000,1,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,0.000000,0,09:29:08:694:642,09:29:08,694642\n"
        ),
    )
    .unwrap();

    let engine = CsvEngine::new();
    let addr = DatasetAddress::new(&path, FileFormat::Csv, "/");
    let meta = engine.inspect_dataset_meta(&addr).unwrap();
    assert_eq!(meta.row_count, 3);
    assert_eq!(meta.col_count, 30);
    assert!(!meta.csv_info.unwrap().has_header);

    // col_1 (`09:29:00`), col_27 (`09:29:08:694:595`), col_28 (`09:29:08`) are inferred as TimeOfDayMicros
    assert_eq!(meta.columns[1].inferred_timestamp, Some(TimestampEncoding::TimeOfDayMicros));
    assert_eq!(meta.columns[1].raw_type, "time(s)");
    assert_eq!(meta.columns[27].inferred_timestamp, Some(TimestampEncoding::TimeOfDayMicros));
    assert_eq!(meta.columns[27].raw_type, "time(us)");
    assert!(!meta.columns[27].frozen_by_default);

    // Chart Line mode with `x_col: Some(27)` extracts exact microsecond X coordinates!
    let chart = engine
        .read_chart_series(&ChartSeriesRequest {
            address: addr,
            row_start: 0,
            row_end: None,
            target_buckets: 100,
            kind: ChartSeriesKind::Line {
                x_col: Some(27),
                y_cols: vec![3],
            },
        })
        .unwrap();
    match chart {
        ChartDataResult::Lines { series, .. } => {
            assert_eq!(series.len(), 1);
            let pts = &series[0].1;
            assert_eq!(pts.len(), 3);
            let expected_x0 = ((9_i64 * 3600 + 29 * 60 + 8) * 1_000_000 + 694_595) as f64;
            let expected_x1 = ((9_i64 * 3600 + 29 * 60 + 8) * 1_000_000 + 694_632) as f64;
            assert!((pts[0].x - expected_x0).abs() < 1e-3);
            assert!((pts[1].x - expected_x1).abs() < 1e-3);
            assert!((pts[0].y - 535.4).abs() < 1e-6);
        }
        _ => panic!("expected Line chart result"),
    }
}
