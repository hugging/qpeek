use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use qpeek_core::{
    format_cell, CellRef, ChartDataResult, ChartSeriesKind, ChartSeriesRequest, DataSource,
    DatasetAddress, FileFormat, FormatOptions, SliceRequest, ValueBadge,
};

use crate::DsbEngine;

fn make_v2_header(block_type: u16, version: u16, payload_size: u64) -> [u8; 20] {
    let mut hdr = [0u8; 20];
    hdr[0..8].copy_from_slice(b"&^%$#@!\0");
    hdr[8..10].copy_from_slice(&block_type.to_le_bytes());
    hdr[10..12].copy_from_slice(&version.to_le_bytes());
    hdr[12..20].copy_from_slice(&payload_size.to_le_bytes());
    hdr
}

fn make_bar_bytes(
    date: u32,
    wt_time: u64,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    vol: f64,
    hold: f64,
) -> [u8; 88] {
    let mut b = [0u8; 88];
    b[0..4].copy_from_slice(&date.to_le_bytes());
    b[8..16].copy_from_slice(&wt_time.to_le_bytes());
    b[16..24].copy_from_slice(&open.to_le_bytes());
    b[24..32].copy_from_slice(&high.to_le_bytes());
    b[32..40].copy_from_slice(&low.to_le_bytes());
    b[40..48].copy_from_slice(&close.to_le_bytes());
    b[48..56].copy_from_slice(&close.to_le_bytes()); // settle
    b[56..64].copy_from_slice(&(close * vol * 200.0).to_le_bytes()); // money
    b[64..72].copy_from_slice(&vol.to_le_bytes());
    b[72..80].copy_from_slice(&hold.to_le_bytes());
    b[80..88].copy_from_slice(&0.0_f64.to_le_bytes());
    b
}

#[test]
fn reads_optional_local_dsb_end_to_end_and_downsamples_chart() {
    let Some(env_path) = std::env::var_os("QPEEK_TEST_DSB_PATH") else {
        return;
    };
    let real_path = Path::new(&env_path);
    if !real_path.exists() {
        return;
    }

    let engine = DsbEngine::new();
    let (_stamp, tree) = engine.inspect_file_tree(real_path).expect("inspect tree");
    assert_eq!(tree.len(), 1);

    let addr = DatasetAddress::new(real_path, FileFormat::Dsb, "/");
    let meta = engine.inspect_dataset_meta(&addr).expect("inspect meta");
    assert!(meta.row_count > 0 && meta.col_count > 0);
    assert!(meta.attributes.iter().any(|a| a.key == "first_record"));
    assert!(meta.attributes.iter().any(|a| a.key == "last_record"));

    // Read first 5 bars & last 5 bars
    let head = engine
        .read_table_slice(&SliceRequest {
            address: addr.clone(),
            row_offset: 0,
            row_limit: 5,
            col_indices: None,
        })
        .expect("head slice");
    assert_eq!(head.row_count, 5.min(meta.row_count));

    // Verify timestamp column formatting produces non-empty text
    let formatted_t0 = format_cell(
        head.columns[1].cell_at(0),
        &meta.columns[1],
        FormatOptions::default(),
    );
    assert!(!formatted_t0.text.is_empty());
    assert_eq!(&formatted_t0.text[4..5], "-");
    assert_eq!(&formatted_t0.text[13..14], ":");

    // Verify OHLC sanity (`low <= open <= high` and `low <= close <= high`)
    for r in 0..head.row_count {
        let (
            CellRef::Float64(o),
            CellRef::Float64(h),
            CellRef::Float64(l),
            CellRef::Float64(c),
        ) = (
            head.columns[2].cell_at(r),
            head.columns[3].cell_at(r),
            head.columns[4].cell_at(r),
            head.columns[5].cell_at(r),
        )
        else {
            panic!("expected f64 OHLC");
        };
        assert!(l <= o && o <= h && l <= c && c <= h);
    }

    // Verify K-line chart MinMax downsampling over all 36,480 bars
    let chart = engine
        .read_chart_series(&ChartSeriesRequest {
            address: addr,
            row_start: 0,
            row_end: None,
            target_buckets: 600,
            kind: ChartSeriesKind::Candlestick {
                time_col: Some(1),
                open_col: 2,
                high_col: 3,
                low_col: 4,
                close_col: 5,
                volume_col: Some(8),
            },
        })
        .expect("chart series");
    match chart {
        ChartDataResult::Candles {
            total_rows_scanned,
            downsampled,
            bars,
            ..
        } => {
            assert_eq!(total_rows_scanned, 36_480);
            assert!(downsampled);
            assert!(!bars.is_empty() && bars.len() <= 600);
        }
        _ => panic!("expected candles"),
    }
}

#[test]
fn decodes_10_level_wtstickstruct_zstd_and_cleans_dbl_max_sentinel() {
    let dir = tempfile::tempdir().expect("tempdir");
    let tick_path = dir.path().join("CFFEX.IM2612_tick.dsb");

    // Construct two 512-byte `WTSTickStruct` records
    let mut raw = vec![0u8; 512 * 2];
    for i in 0..2usize {
        let rec = &mut raw[i * 512..(i + 1) * 512];
        rec[0..5].copy_from_slice(b"CFFEX");
        rec[16..22].copy_from_slice(b"IM2612");
        rec[48..56].copy_from_slice(&(6250.5 + i as f64).to_le_bytes()); // price
        rec[56..64].copy_from_slice(&6200.0_f64.to_le_bytes()); // open
        rec[64..72].copy_from_slice(&6280.0_f64.to_le_bytes()); // high
        rec[72..80].copy_from_slice(&6190.0_f64.to_le_bytes()); // low
        // CTP uninitialized settle_price = DBL_MAX (~1.7976931348623157e308) -> must become NaN!
        rec[80..88].copy_from_slice(&f64::MAX.to_le_bytes());
        rec[112..120].copy_from_slice(&12.0_f64.to_le_bytes()); // volume
        rec[152..156].copy_from_slice(&20261204_u32.to_le_bytes()); // trading_date
        rec[156..160].copy_from_slice(&20261204_u32.to_le_bytes()); // action_date
        rec[160..164].copy_from_slice(&(145_957_500_u32 + i as u32 * 500).to_le_bytes()); // action_time

        for lvl in 0..10usize {
            let bid_px = 6250.0 - lvl as f64 * 0.2;
            let ask_px = 6250.2 + lvl as f64 * 0.2;
            let bid_q = (lvl + 1) as f64 * 2.0;
            let ask_q = (lvl + 1) as f64 * 3.0;
            rec[192 + lvl * 8..200 + lvl * 8].copy_from_slice(&bid_px.to_le_bytes());
            rec[272 + lvl * 8..280 + lvl * 8].copy_from_slice(&ask_px.to_le_bytes());
            rec[352 + lvl * 8..360 + lvl * 8].copy_from_slice(&bid_q.to_le_bytes());
            rec[432 + lvl * 8..440 + lvl * 8].copy_from_slice(&ask_q.to_le_bytes());
        }
    }

    let compressed = zstd::stream::encode_all(raw.as_slice(), 3).unwrap();
    let hdr = make_v2_header(20, 4, compressed.len() as u64);
    let mut file_bytes = Vec::with_capacity(20 + compressed.len());
    file_bytes.extend_from_slice(&hdr);
    file_bytes.extend_from_slice(&compressed);
    fs::write(&tick_path, &file_bytes).unwrap();

    let engine = DsbEngine::new();
    let addr = DatasetAddress::new(&tick_path, FileFormat::Dsb, "/");
    let meta = engine.inspect_dataset_meta(&addr).unwrap();
    assert_eq!(meta.row_count, 2);
    assert_eq!(meta.col_count, 61); // 21 core fields + 40 (10-level bid/ask px/qty)

    let slice = engine
        .read_table_slice(&SliceRequest {
            address: addr,
            row_offset: 0,
            row_limit: 2,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(slice.columns[0].cell_at(0), CellRef::Int64(20261204));
    assert_eq!(slice.columns[2].cell_at(0), CellRef::Int64(145_957_500));
    assert_eq!(slice.columns[3].cell_at(0), CellRef::Str("CFFEX"));
    assert_eq!(slice.columns[4].cell_at(0), CellRef::Str("IM2612"));
    assert_eq!(slice.columns[5].cell_at(0), CellRef::Float64(6250.5));

    // Verify DBL_MAX became NaN badge
    let settle_cell = format_cell(
        slice.columns[10].cell_at(0),
        &meta.columns[10],
        FormatOptions::default(),
    );
    assert_eq!(settle_cell.badge, Some(ValueBadge::NaN));

    // Verify Level-10 ask_qty_10 (last column index 60) = 30.0
    assert_eq!(slice.columns[60].cell_at(0), CellRef::Float64(30.0));
}

#[test]
fn decodes_l2_order_detail_transaction_and_order_queue() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = DsbEngine::new();

    // 1. OrderQueue (type = 24, 480B)
    let mut oq_rec = vec![0u8; 480];
    oq_rec[0..4].copy_from_slice(b"SHSE");
    oq_rec[16..22].copy_from_slice(b"600519");
    oq_rec[48..52].copy_from_slice(&20261204_u32.to_le_bytes());
    oq_rec[52..56].copy_from_slice(&20261204_u32.to_le_bytes());
    oq_rec[56..60].copy_from_slice(&93_000_500_u32.to_le_bytes());
    oq_rec[60] = b'B';
    oq_rec[64..72].copy_from_slice(&1520.0_f64.to_le_bytes());
    oq_rec[72..76].copy_from_slice(&18_u32.to_le_bytes());
    oq_rec[76..80].copy_from_slice(&3_u32.to_le_bytes()); // qsize = 3
    oq_rec[80..88].copy_from_slice(&100.0_f64.to_le_bytes());
    oq_rec[88..96].copy_from_slice(&200.0_f64.to_le_bytes());
    oq_rec[96..104].copy_from_slice(&50.0_f64.to_le_bytes());

    let oq_comp = zstd::stream::encode_all(oq_rec.as_slice(), 1).unwrap();
    let oq_path = dir.path().join("ordque.dsb");
    let mut oq_file = make_v2_header(24, 4, oq_comp.len() as u64).to_vec();
    oq_file.extend_from_slice(&oq_comp);
    fs::write(&oq_path, oq_file).unwrap();

    let oq_addr = DatasetAddress::new(&oq_path, FileFormat::Dsb, "/");
    let oq_slice = engine
        .read_table_slice(&SliceRequest {
            address: oq_addr,
            row_offset: 0,
            row_limit: 5,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(oq_slice.columns[5].cell_at(0), CellRef::Str("B"));
    assert_eq!(
        oq_slice.columns[9].cell_at(0),
        CellRef::Str("[100, 200, 50]")
    );

    // 2. Transaction (type = 26, 112B)
    let mut tr_rec = vec![0u8; 112];
    tr_rec[0..4].copy_from_slice(b"SZSE");
    tr_rec[16..22].copy_from_slice(b"000001");
    tr_rec[48..52].copy_from_slice(&20261204_u32.to_le_bytes());
    tr_rec[52..56].copy_from_slice(&20261204_u32.to_le_bytes());
    tr_rec[56..60].copy_from_slice(&100_102_300_u32.to_le_bytes());
    tr_rec[64..72].copy_from_slice(&8888_i64.to_le_bytes());
    tr_rec[72] = b'C';
    tr_rec[76] = b'B';
    tr_rec[80..88].copy_from_slice(&12.34_f64.to_le_bytes());
    tr_rec[88..96].copy_from_slice(&500.0_f64.to_le_bytes());
    let tr_path = dir.path().join("trans.dsb");
    let mut tr_file = make_v2_header(26, 3, tr_rec.len() as u64).to_vec();
    tr_file.extend_from_slice(&tr_rec);
    fs::write(&tr_path, tr_file).unwrap();

    let tr_slice = engine
        .read_table_slice(&SliceRequest {
            address: DatasetAddress::new(&tr_path, FileFormat::Dsb, "/"),
            row_offset: 0,
            row_limit: 5,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(tr_slice.columns[4].cell_at(0), CellRef::Str("000001"));
    assert_eq!(tr_slice.columns[8].cell_at(0), CellRef::Float64(12.34));
}

#[test]
fn uncompressed_dsb_zero_ram_seek_zero_hold_and_hot_reload() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("raw_bars.dsb");

    let bar0 = make_bar_bytes(20261204, 3_612_040_931, 100.0, 102.0, 99.5, 101.0, 50.0, 200.0);
    let bar1 = make_bar_bytes(20261204, 3_612_040_932, 101.0, 103.0, 100.5, 102.5, 60.0, 210.0);
    let mut initial = make_v2_header(21, 0, 176).to_vec();
    initial.extend_from_slice(&bar0);
    initial.extend_from_slice(&bar1);
    fs::write(&path, &initial).unwrap();

    let engine = DsbEngine::new();
    let addr = DatasetAddress::new(&path, FileFormat::Dsb, "/");
    let meta1 = engine.inspect_dataset_meta(&addr).unwrap();
    assert_eq!(meta1.row_count, 2);

    // Verify Zero-Hold Handle: external writer can overwrite immediately without WinError 32
    {
        let bar2 = make_bar_bytes(20261204, 3_612_040_933, 102.5, 105.0, 102.0, 104.0, 80.0, 220.0);
        let mut updated = make_v2_header(21, 0, 264).to_vec();
        updated.extend_from_slice(&bar0);
        updated.extend_from_slice(&bar1);
        updated.extend_from_slice(&bar2);
        let mut writer = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&path)
            .expect("zero-hold allows concurrent overwrite");
        writer.write_all(&updated).unwrap();
    }

    engine.invalidate_cache(Some(&path));
    let meta2 = engine.inspect_dataset_meta(&addr).unwrap();
    assert_eq!(meta2.row_count, 3);

    let last = engine
        .read_table_slice(&SliceRequest {
            address: addr,
            row_offset: 2,
            row_limit: 1,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(last.columns[5].cell_at(0), CellRef::Float64(104.0));
}
