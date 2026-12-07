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
    // Canonical BT_HIS_Ticks = 24, BLOCK_VERSION_CMP_V2 = 4
    let hdr = make_v2_header(24, 4, compressed.len() as u64);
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

    // 2. Transaction (canonical BT_HIS_Trnsctn = 25, 112B)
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
    let mut tr_file = make_v2_header(25, 3, tr_rec.len() as u64).to_vec();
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
fn decodes_tick_old_402b_packed_and_rt_dmb_and_cache_dmb_and_lcm_disambiguation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = DsbEngine::new();

    // 1. Canonical 402-byte packed `WTSTickStructOld` (type=24, version=2 Zstd)
    let mut old_raw = vec![0u8; 402 * 10];
    for i in 0..10usize {
        let rec = &mut old_raw[i * 402..(i + 1) * 402];
        rec[0..5].copy_from_slice(b"CFFEX");
        rec[10..16].copy_from_slice(b"IF2101");
        rec[42..50].copy_from_slice(&(5230.0 + i as f64 * 0.2).to_le_bytes()); // price @ 42
        rec[50..58].copy_from_slice(&5230.0_f64.to_le_bytes()); // open @ 50
        rec[58..66].copy_from_slice(&5240.0_f64.to_le_bytes()); // high @ 58
        rec[66..74].copy_from_slice(&5220.0_f64.to_le_bytes()); // low @ 66
        rec[98..102].copy_from_slice(&(240_u32 + i as u32 * 5).to_le_bytes()); // total_volume @ 98
        rec[102..106].copy_from_slice(&5_u32.to_le_bytes()); // volume @ 102
        rec[122..126].copy_from_slice(&90767_u32.to_le_bytes()); // open_interest @ 122
        rec[126..130].copy_from_slice(&(-59_i32).to_le_bytes()); // diff_interest @ 126
        rec[130..134].copy_from_slice(&20210104_u32.to_le_bytes()); // trading_date @ 130
        rec[134..138].copy_from_slice(&20210104_u32.to_le_bytes()); // action_date @ 134
        rec[138..142].copy_from_slice(&(92_900_400_u32 + i as u32 * 500).to_le_bytes()); // action_time @ 138
        rec[162..170].copy_from_slice(&5229.8_f64.to_le_bytes()); // bid_price_1 @ 162
        rec[242..250].copy_from_slice(&5230.2_f64.to_le_bytes()); // ask_price_1 @ 242
        rec[322..326].copy_from_slice(&12_u32.to_le_bytes()); // bid_qty_1 @ 322
        rec[362..366].copy_from_slice(&8_u32.to_le_bytes()); // ask_qty_1 @ 362
    }
    let old_comp = zstd::stream::encode_all(old_raw.as_slice(), 3).unwrap();
    let old_path = dir.path().join("IF_old_tick.dsb");
    let mut old_file = make_v2_header(24, 2, old_comp.len() as u64).to_vec();
    old_file.extend_from_slice(&old_comp);
    fs::write(&old_path, old_file).unwrap();

    let old_addr = DatasetAddress::new(&old_path, FileFormat::Dsb, "/");
    let old_meta = engine.inspect_dataset_meta(&old_addr).unwrap();
    assert_eq!(old_meta.row_count, 10);
    assert!(old_meta
        .storage_summary
        .as_deref()
        .unwrap()
        .contains("WTSTickStructOld (402B)"));
    let old_slice = engine
        .read_table_slice(&SliceRequest {
            address: old_addr,
            row_offset: 0,
            row_limit: 3,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(old_slice.columns[0].cell_at(0), CellRef::Int64(20210104));
    assert_eq!(old_slice.columns[2].cell_at(0), CellRef::Int64(92_900_400));
    assert_eq!(old_slice.columns[4].cell_at(0), CellRef::Str("IF2101"));
    assert_eq!(old_slice.columns[5].cell_at(0), CellRef::Float64(5230.0));
    assert_eq!(old_slice.columns[19].cell_at(0), CellRef::Int64(-59));
    assert_eq!(old_slice.columns[22].cell_at(0), CellRef::Int64(12)); // bid_qty_1

    // 2. LCM byte-length disambiguation (15 * 512 == 7680 == 16 * 480):
    //    Multi-row date/time validation must pick 512B WTSTickStruct without false-matching 480B OrdQue!
    let mut lcm_ticks = vec![0u8; 512 * 15];
    for i in 0..15usize {
        let rec = &mut lcm_ticks[i * 512..(i + 1) * 512];
        rec[0..5].copy_from_slice(b"CFFEX");
        rec[16..22].copy_from_slice(b"IC2612");
        rec[48..56].copy_from_slice(&(5800.0 + i as f64).to_le_bytes());
        rec[152..156].copy_from_slice(&20261207_u32.to_le_bytes());
        rec[156..160].copy_from_slice(&20261207_u32.to_le_bytes());
        rec[160..164].copy_from_slice(&(93_000_000_u32 + i as u32 * 500).to_le_bytes());
    }
    let lcm_path = dir.path().join("lcm_tick.dsb");
    let mut lcm_file = make_v2_header(24, 3, lcm_ticks.len() as u64).to_vec();
    lcm_file.extend_from_slice(&lcm_ticks);
    fs::write(&lcm_path, lcm_file).unwrap();
    let lcm_meta = engine
        .inspect_dataset_meta(&DatasetAddress::new(&lcm_path, FileFormat::Dsb, "/"))
        .unwrap();
    assert_eq!(lcm_meta.row_count, 15);
    assert!(lcm_meta
        .storage_summary
        .as_deref()
        .unwrap()
        .contains("WTSTickStruct (512B)"));

    // 3. `cache.dmb` (`type=4`, `version=1` header, 20B RTBlockHeader + 516B TickCacheItem, active=2, capacity=4)
    let cache_path = dir.path().join("cache.dmb");
    let mut cache_bytes = vec![0u8; 20 + 516 * 4];
    cache_bytes[0..8].copy_from_slice(b"&^%$#@!\0");
    cache_bytes[8..10].copy_from_slice(&4_u16.to_le_bytes()); // BT_RT_Cache
    cache_bytes[10..12].copy_from_slice(&1_u16.to_le_bytes()); // ver=1 (untrustworthy in cache.dmb!)
    cache_bytes[12..16].copy_from_slice(&2_u32.to_le_bytes()); // size = 2
    cache_bytes[16..20].copy_from_slice(&4_u32.to_le_bytes()); // capacity = 4
    for i in 0..2usize {
        let item = &mut cache_bytes[20 + i * 516..20 + (i + 1) * 516];
        item[0..4].copy_from_slice(&20261207_u32.to_le_bytes()); // cache_date
        let tick = &mut item[4..516];
        tick[0..5].copy_from_slice(b"CFFEX");
        tick[16..22].copy_from_slice(if i == 0 { b"IF2612" } else { b"IC2612" });
        tick[48..56].copy_from_slice(&(3980.2 + i as f64 * 2500.0).to_le_bytes());
        tick[152..156].copy_from_slice(&20261207_u32.to_le_bytes());
        tick[156..160].copy_from_slice(&20261207_u32.to_le_bytes());
        tick[160..164].copy_from_slice(&93_650_500_u32.to_le_bytes());
    }
    fs::write(&cache_path, cache_bytes).unwrap();

    let cache_addr = DatasetAddress::new(&cache_path, FileFormat::Dsb, "/");
    let cache_meta = engine.inspect_dataset_meta(&cache_addr).unwrap();
    assert_eq!(cache_meta.row_count, 2);
    assert!(cache_meta
        .storage_summary
        .as_deref()
        .unwrap()
        .contains("TickCacheItem (516B)"));
    let cache_slice = engine
        .read_table_slice(&SliceRequest {
            address: cache_addr,
            row_offset: 0,
            row_limit: 5,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(cache_slice.row_count, 2);
    assert_eq!(cache_slice.columns[0].cell_at(0), CellRef::Int64(20261207));
    assert_eq!(cache_slice.columns[5].cell_at(0), CellRef::Str("IF2612"));
    assert_eq!(cache_slice.columns[5].cell_at(1), CellRef::Str("IC2612"));

    // 4. `rt/ticks/*.dmb` (`RTDayBlockHeader` 24B: `[12..16]=size, [16..20]=cap, [20..24]=date`)
    let rt_path = dir.path().join("IC2612.dmb");
    let mut rt_bytes = vec![0u8; 24 + 512 * 5];
    rt_bytes[0..8].copy_from_slice(b"&^%$#@!\0");
    rt_bytes[8..10].copy_from_slice(&3_u16.to_le_bytes()); // BT_RT_Ticks
    rt_bytes[10..12].copy_from_slice(&3_u16.to_le_bytes()); // RAW_V2
    rt_bytes[12..16].copy_from_slice(&3_u32.to_le_bytes()); // size = 3
    rt_bytes[16..20].copy_from_slice(&5_u32.to_le_bytes()); // capacity = 5
    rt_bytes[20..24].copy_from_slice(&20261207_u32.to_le_bytes()); // date = 20261207
    for i in 0..3usize {
        let rec = &mut rt_bytes[24 + i * 512..24 + (i + 1) * 512];
        rec[0..5].copy_from_slice(b"CFFEX");
        rec[16..22].copy_from_slice(b"IC2612");
        rec[48..56].copy_from_slice(&(6510.0 + i as f64).to_le_bytes());
        rec[152..156].copy_from_slice(&20261207_u32.to_le_bytes());
        rec[156..160].copy_from_slice(&20261207_u32.to_le_bytes());
        rec[160..164].copy_from_slice(&(93_100_000_u32 + i as u32 * 500).to_le_bytes());
    }
    fs::write(&rt_path, rt_bytes).unwrap();

    let rt_addr = DatasetAddress::new(&rt_path, FileFormat::Dsb, "/");
    let rt_meta = engine.inspect_dataset_meta(&rt_addr).unwrap();
    assert_eq!(rt_meta.row_count, 3);
    assert_eq!(
        rt_meta
            .attributes
            .iter()
            .find(|a| a.key == "rt_trading_date")
            .map(|a| a.value.as_str()),
        Some("20261207")
    );
}

#[test]
fn reads_optional_local_tick_dsb_end_to_end() {
    let Some(env_path) = std::env::var_os("QPEEK_TEST_TICK_DSB_PATH") else {
        return;
    };
    let real_path = Path::new(&env_path);
    if !real_path.exists() {
        return;
    }

    let engine = DsbEngine::new();
    let (_stamp, tree) = engine.inspect_file_tree(real_path).expect("inspect tick tree");
    assert_eq!(tree.len(), 1);
    assert!(
        tree[0].name.starts_with("tick"),
        "expected tick node, got {}",
        tree[0].name
    );

    let addr = DatasetAddress::new(real_path, FileFormat::Dsb, "/");
    let meta = engine.inspect_dataset_meta(&addr).expect("inspect tick meta");
    assert!(meta.row_count > 0);
    assert_eq!(meta.col_count, 61);

    let slice = engine
        .read_table_slice(&SliceRequest {
            address: addr.clone(),
            row_offset: 0,
            row_limit: 20,
            col_indices: None,
        })
        .expect("read tick head slice");
    assert!(slice.row_count > 0);

    // Check multiple rows for valid formatted YYYY-MM-DD dates & HH:MM:SS:mmm times
    for r in 0..slice.row_count {
        let d_fmt = format_cell(
            slice.columns[0].cell_at(r),
            &meta.columns[0],
            FormatOptions::default(),
        );
        let t_fmt = format_cell(
            slice.columns[2].cell_at(r),
            &meta.columns[2],
            FormatOptions::default(),
        );
        assert_eq!(
            d_fmt.text.len(),
            10,
            "row {r} trading_date should format as YYYY-MM-DD, got {}",
            d_fmt.text
        );
        assert_eq!(&d_fmt.text[4..5], "-");
        assert!(
            t_fmt.text.contains(':'),
            "row {r} action_time should format as HH:MM:SS:mmm, got {}",
            t_fmt.text
        );
    }

    let first_attr = meta
        .attributes
        .iter()
        .find(|a| a.key == "first_record")
        .map(|a| a.value.as_str())
        .unwrap_or("");
    let last_attr = meta
        .attributes
        .iter()
        .find(|a| a.key == "last_record")
        .map(|a| a.value.as_str())
        .unwrap_or("");
    println!(
        "Verified tick DSB: rows={}, summary={:?}, exchg={:?}, code={:?}, price0={:?}, first={}, last={}",
        meta.row_count,
        meta.storage_summary,
        slice.columns[3].cell_at(0),
        slice.columns[4].cell_at(0),
        slice.columns[5].cell_at(0),
        first_attr,
        last_attr
    );

    // Verify Line chart series over `price` column (index 5)
    let line = engine
        .read_chart_series(&ChartSeriesRequest {
            address: addr,
            row_start: 0,
            row_end: None,
            target_buckets: 600,
            kind: ChartSeriesKind::Line {
                x_col: None,
                y_cols: vec![5],
            },
        })
        .expect("tick price line chart");
    match line {
        ChartDataResult::Lines {
            total_rows_scanned,
            series,
            ..
        } => {
            assert_eq!(total_rows_scanned, meta.row_count);
            assert_eq!(series.len(), 1);
            assert!(!series[0].1.is_empty());
        }
        _ => panic!("expected line chart"),
    }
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
