use std::fs;
use std::io::Write;
use std::sync::Arc;

use arrow_array::{RecordBatch, StringArray};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use flate2::write::GzEncoder;
use flate2::Compression;
use qpeek_core::{
    CellRef, ChartDataResult, ChartSeriesKind, ChartSeriesRequest, ColumnRole, DataSource,
    DatasetAddress, FileFormat, Slice3DSpec, SliceRequest, TimestampEncoding,
};

use crate::PickleEngine;

/// Minimal deterministic Pickle Protocol 2~5 bytecode builder for zero-Python unit testing.
struct PickleWriter {
    buf: Vec<u8>,
}

impl PickleWriter {
    fn new(proto: u8) -> Self {
        Self {
            buf: vec![0x80, proto],
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.buf.push(0x2e); // STOP
        self.buf
    }

    fn finish_with_frame(mut self) -> Vec<u8> {
        let payload = self.buf.split_off(2);
        let mut framed = Vec::with_capacity(2 + 9 + payload.len() + 1);
        framed.extend_from_slice(&self.buf); // PROTO 4/5
        framed.push(0x95); // FRAME
        let frame_len = (payload.len() + 1) as u64;
        framed.extend_from_slice(&frame_len.to_le_bytes());
        framed.extend_from_slice(&payload);
        framed.push(0x2e); // STOP
        framed
    }

    fn mark(&mut self) {
        self.buf.push(0x28);
    }
    fn none(&mut self) {
        self.buf.push(0x4e);
    }
    fn bool(&mut self, v: bool) {
        self.buf.push(if v { 0x88 } else { 0x89 });
    }
    fn int(&mut self, v: i64) {
        if (0..=255).contains(&v) {
            self.buf.push(0x4b); // BININT1
            self.buf.push(v as u8);
        } else if let Ok(v32) = i32::try_from(v) {
            self.buf.push(0x4a); // BININT
            self.buf.extend_from_slice(&v32.to_le_bytes());
        } else {
            self.buf.push(0x8a); // LONG1
            self.buf.push(8);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    fn float(&mut self, v: f64) {
        self.buf.push(0x47); // BINFLOAT (big-endian)
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn str(&mut self, s: &str) {
        let b = s.as_bytes();
        if b.len() < 256 {
            self.buf.push(0x8c); // SHORT_BINUNICODE
            self.buf.push(b.len() as u8);
        } else {
            self.buf.push(0x58); // BINUNICODE
            self.buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
        }
        self.buf.extend_from_slice(b);
    }
    fn bytes(&mut self, b: &[u8]) {
        if b.len() < 256 {
            self.buf.push(0x43); // SHORT_BINBYTES
            self.buf.push(b.len() as u8);
        } else {
            self.buf.push(0x42); // BINBYTES
            self.buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
        }
        self.buf.extend_from_slice(b);
    }
    fn bytearray8_readonly(&mut self, b: &[u8]) {
        self.buf.push(0x96); // BYTEARRAY8 (Protocol 5)
        self.buf.extend_from_slice(&(b.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(b);
        self.buf.push(0x98); // READONLY_BUFFER (Protocol 5)
    }
    fn stack_global(&mut self, module: &str, name: &str) {
        self.str(module);
        self.str(name);
        self.buf.push(0x93); // STACK_GLOBAL
    }
    fn global_p2(&mut self, module: &str, name: &str) {
        self.buf.push(0x63); // GLOBAL
        self.buf.extend_from_slice(module.as_bytes());
        self.buf.push(b'\n');
        self.buf.extend_from_slice(name.as_bytes());
        self.buf.push(b'\n');
    }
    fn empty_tuple(&mut self) {
        self.buf.push(0x29);
    }
    fn tuple(&mut self) {
        self.buf.push(0x74);
    }
    fn tuple1(&mut self) {
        self.buf.push(0x85);
    }
    fn tuple2(&mut self) {
        self.buf.push(0x86);
    }
    fn tuple3(&mut self) {
        self.buf.push(0x87);
    }
    fn empty_list(&mut self) {
        self.buf.push(0x5d);
    }
    fn appends(&mut self) {
        self.buf.push(0x65);
    }
    fn empty_dict(&mut self) {
        self.buf.push(0x7d);
    }
    fn setitems(&mut self) {
        self.buf.push(0x75);
    }
    fn reduce(&mut self) {
        self.buf.push(0x52);
    }
    fn newobj(&mut self) {
        self.buf.push(0x81);
    }
    fn build(&mut self) {
        self.buf.push(0x62);
    }
    fn memoize(&mut self) {
        self.buf.push(0x94);
    }
    fn binget(&mut self, idx: u8) {
        self.buf.push(0x68);
        self.buf.push(idx);
    }

    /// Emits `numpy.dtype(descr)` + optional `BUILD` for endian/elsize.
    fn numpy_dtype(&mut self, module: &str, descr: &str, endian: &str, elsize: i64) {
        self.stack_global(module, "dtype");
        self.str(descr);
        self.bool(false);
        self.bool(true);
        self.tuple3();
        self.reduce();
        self.mark();
        self.int(3);
        self.str(endian);
        self.none();
        self.none();
        self.none();
        self.int(elsize);
        self.int(-1);
        self.int(0);
        self.tuple();
        self.build();
    }

    /// Emits NumPy 1.x/2.x `_reconstruct` + `BUILD` array with raw bytes.
    fn numpy_array_bytes(
        &mut self,
        core_mod: &str,
        shape: &[usize],
        descr: &str,
        endian: &str,
        elsize: i64,
        is_fortran: bool,
        raw_bytes: &[u8],
    ) {
        let multi = format!("{core_mod}.multiarray");
        self.stack_global(&multi, "_reconstruct");
        self.stack_global("numpy", "ndarray");
        self.int(0);
        self.tuple1();
        self.bytes(b"b");
        self.tuple3();
        self.reduce();

        self.mark();
        self.int(1);
        self.mark();
        for &d in shape {
            self.int(d as i64);
        }
        self.tuple();
        self.numpy_dtype("numpy", descr, endian, elsize);
        self.bool(is_fortran);
        self.bytes(raw_bytes);
        self.tuple();
        self.build();
    }

    /// Emits NumPy `dtype=object` 1D array populated via callback.
    fn numpy_object_array(&mut self, core_mod: &str, len: usize, emit_items: impl FnOnce(&mut Self)) {
        let multi = format!("{core_mod}.multiarray");
        self.stack_global(&multi, "_reconstruct");
        self.stack_global("numpy", "ndarray");
        self.int(0);
        self.tuple1();
        self.bytes(b"b");
        self.tuple3();
        self.reduce();

        self.mark();
        self.int(1);
        self.int(len as i64);
        self.tuple1();
        self.numpy_dtype("numpy", "O", "|", 8);
        self.bool(false);
        self.empty_list();
        self.mark();
        emit_items(self);
        self.appends();
        self.tuple();
        self.build();
    }

    /// Emits Pandas `_new_Index(Index, {"data": ..., "name": ...})`.
    fn pandas_index(
        &mut self,
        idx_cls: &str,
        name: Option<&str>,
        emit_data: impl FnOnce(&mut Self),
    ) {
        self.stack_global("pandas.core.indexes.base", "_new_Index");
        self.stack_global("pandas.core.indexes.base", idx_cls);
        self.empty_dict();
        self.mark();
        self.str("data");
        emit_data(self);
        self.str("name");
        match name {
            Some(s) => self.str(s),
            None => self.none(),
        }
        self.setitems();
        self.tuple2();
        self.reduce();
    }
}

#[test]
fn protocol_2_to_5_primitives_memo_and_framing() {
    // Protocol 4 framed dict with MEMOIZE + BINGET referencing mutated list
    let mut w = PickleWriter::new(4);
    w.empty_dict();
    w.mark();
    w.str("alpha");
    w.empty_list();
    w.memoize(); // memo[0] = list (empty when memoized!)
    w.mark();
    w.float(1.25);
    w.int(-42);
    w.appends(); // mutates memo[0] in place!
    w.str("same_ref");
    w.binget(0); // retrieves populated list!
    w.str("ts_date");
    w.global_p2("datetime", "date");
    w.bytes(&[0x07, 0xEA, 12, 4]); // 2026-12-04
    w.tuple1();
    w.reduce();
    w.setitems();

    let raw = w.finish_with_frame();
    let entry = PickleEngine::parse_raw_bytes("root", &raw).expect("parse protocol 4");
    let tbl = entry.resolve_table(None).expect("summary table");
    assert_eq!(tbl.row_count, 3);
    let col_val = tbl.columns[2].slice(0, 3);
    assert_eq!(col_val.cell_at(0), CellRef::Str("list(len=2)"));
    assert_eq!(col_val.cell_at(1), CellRef::Str("list(len=2)"));
    assert_eq!(col_val.cell_at(2), CellRef::Str("2026-12-04"));
}

#[test]
fn numpy_1x_and_2x_fortran_3d_unicode_datetime64_nat_and_protocol5_frombuffer() {
    // 1. NumPy 1.x (`numpy.core`) 3D Fortran-order array [2, 3, 2]
    // Fortran layout: flat = i + 2 * (j + 3 * k)
    let mut f_vals = vec![0.0_f64; 12];
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..2 {
                f_vals[i + 2 * (j + 3 * k)] = (i * 100 + j * 10 + k) as f64;
            }
        }
    }
    let f_bytes: Vec<u8> = f_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut w1 = PickleWriter::new(4);
    w1.numpy_array_bytes("numpy.core", &[2, 3, 2], "f8", "<", 8, true, &f_bytes);
    let e1 = PickleEngine::parse_raw_bytes("cube", &w1.finish()).expect("parse numpy 1.x 3d");
    // Slice Axis 1 at index 2 -> rows=2 (d0), cols=2 (d2): cell(r=1, c=1) = [1, 2, 1] = 121.0
    let t1 = e1
        .resolve_table(Some(Slice3DSpec {
            fixed_axis: 1,
            fixed_index: 2,
            axis_len: 3,
        }))
        .expect("3d slice");
    assert_eq!(t1.row_count, 2);
    assert_eq!(t1.columns.len(), 2);
    assert_eq!(t1.columns[1].slice(0, 2).cell_at(1), CellRef::Float64(121.0));

    // 2. NumPy 2.x (`numpy._core.numeric._frombuffer`) Protocol 5 BYTEARRAY8 + READONLY_BUFFER
    //    with datetime64[ms] containing NaT (i64::MIN)
    let ms_vals = [1_796_367_570_500_i64, i64::MIN];
    let ms_bytes: Vec<u8> = ms_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut w2 = PickleWriter::new(5);
    w2.stack_global("numpy._core.numeric", "_frombuffer");
    w2.bytearray8_readonly(&ms_bytes);
    w2.numpy_dtype("numpy", "<M8[ms]", "<", 8);
    w2.int(2);
    w2.tuple1();
    w2.str("C");
    w2.mark();
    // Build 4-tuple cleanly
    let mut w2b = PickleWriter::new(5);
    w2b.stack_global("numpy._core.numeric", "_frombuffer");
    w2b.mark();
    w2b.bytearray8_readonly(&ms_bytes);
    w2b.numpy_dtype("numpy", "<M8[ms]", "<", 8);
    w2b.int(2);
    w2b.tuple1();
    w2b.str("C");
    w2b.tuple();
    w2b.reduce();
    let _ = w2;

    let e2 = PickleEngine::parse_raw_bytes("ts", &w2b.finish_with_frame()).expect("parse numpy 2.x");
    let t2 = e2.resolve_table(None).expect("ts table");
    assert_eq!(
        t2.schemas[0].inferred_timestamp,
        Some(TimestampEncoding::EpochMillis)
    );
    let c2 = t2.columns[0].slice(0, 2);
    assert_eq!(c2.cell_at(0), CellRef::Int64(1_796_367_570_500));
    assert_eq!(c2.cell_at(1), CellRef::Null, "NaT must decode as Null");

    // 3. NumPy 2.x UCS-4 `<U4` Chinese contract name `"螺纹钢"`
    let mut u4_bytes = Vec::new();
    for ch in ['螺', '纹', '钢', '\0'] {
        u4_bytes.extend_from_slice(&(ch as u32).to_le_bytes());
    }
    let mut w3 = PickleWriter::new(4);
    w3.numpy_array_bytes("numpy._core", &[1], "U4", "<", 16, false, &u4_bytes);
    let e3 = PickleEngine::parse_raw_bytes("names", &w3.finish()).expect("parse ucs4");
    let t3 = e3.resolve_table(None).expect("ucs4 table");
    assert_eq!(t3.columns[0].slice(0, 1).cell_at(0), CellRef::Str("螺纹钢"));
}

#[test]
fn pandas_dataframe_multiindex_fortran_block_categorical_arrow_string_and_masked_int() {
    // 3 rows × 4 data cols + 2-level MultiIndex (DatetimeIndex, symbol Index)
    // Data cols: 0="open" (f64), 1="close" (f64), 2="sector" (Categorical), 3="note" (ArrowStringArray), 4="qty" (nullable Int64)
    let mut w = PickleWriter::new(4);
    w.stack_global("pandas.core.frame", "DataFrame");
    w.empty_tuple();
    w.newobj();

    // DataFrame.__setstate__({"_mgr": BlockManager})
    w.empty_dict();
    w.mark();
    w.str("_mgr");

    // BlockManager: NEWOBJ + BUILD((axes, blocks))
    w.stack_global("pandas.core.internals.managers", "BlockManager");
    w.empty_tuple();
    w.newobj();

    // state = ([col_index, row_multi_index], [block0, block1, block2, block3])
    w.empty_list();
    w.mark();
    // axes[0]: columns Index(["open", "close", "sector", "note", "qty"])
    w.pandas_index("Index", None, |w| {
        w.numpy_object_array("numpy._core", 5, |w| {
            w.str("open");
            w.str("close");
            w.str("sector");
            w.str("note");
            w.str("qty");
        });
    });

    // axes[1]: MultiIndex(levels=[DatetimeIndex, Index(["rb2505", "IF2506"])], codes=[[0, 1, 1], [0, 1, -1]], names=["dt", "symbol"])
    w.stack_global("pandas.core.indexes.base", "_new_Index");
    w.stack_global("pandas.core.indexes.multi", "MultiIndex");
    w.empty_dict();
    w.mark();
    w.str("levels");
    w.empty_list();
    w.mark();
    // Level 0: DatetimeIndex (2 timestamps)
    let ts_ns: Vec<u8> = [1_796_367_570_000_000_000_i64, 1_796_367_630_000_000_000_i64]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    w.pandas_index("DatetimeIndex", Some("dt"), |w| {
        w.numpy_array_bytes("numpy._core", &[2], "<M8[ns]", "<", 8, false, &ts_ns);
    });
    // Level 1: symbol Index
    w.pandas_index("Index", Some("symbol"), |w| {
        w.numpy_object_array("numpy._core", 2, |w| {
            w.str("rb2505");
            w.str("IF2506");
        });
    });
    w.appends();

    w.str("codes");
    w.empty_list();
    w.mark();
    w.numpy_array_bytes("numpy._core", &[3], "i1", "|", 1, false, &[0, 1, 1]);
    w.numpy_array_bytes(
        "numpy._core",
        &[3],
        "i1",
        "|",
        1,
        false,
        &[0, 1, (-1i8) as u8],
    );
    w.appends();

    w.str("names");
    w.empty_list();
    w.mark();
    w.str("dt");
    w.str("symbol");
    w.appends();
    w.setitems();
    w.tuple2();
    w.reduce();
    w.appends(); // end axes

    // blocks list
    w.empty_list();
    w.mark();

    // Block 0: Consolidated 2D Fortran-order FloatBlock shape=(2, 3) for cols slice(0, 2, 1)
    // col 0 ("open") = [3500.0, 3510.0, 3520.0], col 1 ("close") = [3505.0, 3515.0, 3525.0]
    // Fortran layout (d0=2, d1=3): [open0, close0, open1, close1, open2, close2]
    let f64_bytes: Vec<u8> = [3500.0_f64, 3505.0, 3510.0, 3515.0, 3520.0, 3525.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    w.stack_global("pandas._libs.internals", "_unpickle_block");
    w.numpy_array_bytes("numpy._core", &[2, 3], "f8", "<", 8, true, &f64_bytes);
    w.stack_global("builtins", "slice");
    w.int(0);
    w.int(2);
    w.int(1);
    w.tuple3();
    w.reduce();
    w.int(2);
    w.tuple3();
    w.reduce();

    // Block 1: Categorical for col 2 ("sector"): codes=[0, 1, -1], categories=["Metals", "Index"]
    w.stack_global("pandas._libs.internals", "_unpickle_block");
    w.stack_global("pandas.core.arrays.categorical", "Categorical");
    w.empty_tuple();
    w.newobj();
    w.empty_dict();
    w.mark();
    w.str("_codes");
    w.numpy_array_bytes("numpy._core", &[3], "i1", "|", 1, false, &[0, 1, (-1i8) as u8]);
    w.str("_categories");
    w.pandas_index("Index", None, |w| {
        w.numpy_object_array("numpy._core", 2, |w| {
            w.str("Metals");
            w.str("Index");
        });
    });
    w.setitems();
    w.build();
    w.int(2);
    w.int(2);
    w.tuple3();
    w.reduce();

    // Block 2: Pandas 3.0 `ArrowStringArray` (`_from_pyarrow_array` + PyArrow `_restore_array` LargeUtf8 buffers)
    // Rows: ["bull", None, "bear"], bitmap = 0b0000_0101 = 0x05, i64 offsets = [0, 4, 4, 8], data = b"bullbear"
    let offsets_i64: Vec<u8> = [0_i64, 4, 4, 8]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    w.stack_global("pandas._libs.internals", "_unpickle_block");
    w.stack_global(
        "pandas.core.arrays.string_arrow",
        "ArrowStringArray._from_pyarrow_array",
    );
    w.stack_global("pyarrow.lib", "_restore_array");
    w.mark();
    w.int(3); // length
    w.int(1); // null_count
    w.empty_list();
    w.mark();
    w.bytes(&[0b0000_0101]); // validity bitmap (row 1 is null)
    w.bytes(&offsets_i64);
    w.bytes(b"bullbear");
    w.appends();
    w.tuple();
    w.str("large_string");
    w.tuple2();
    w.reduce();
    w.tuple1();
    w.reduce();
    w.int(3);
    w.int(2);
    w.tuple3();
    w.reduce();

    // Block 3: Nullable `IntegerArray` for col 4 ("qty"): data=[100, 200, 300], mask=[false, true, false]
    let qty_bytes: Vec<u8> = [100_i64, 200, 300]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    w.stack_global("pandas._libs.internals", "_unpickle_block");
    w.stack_global("pandas.core.arrays.integer", "IntegerArray");
    w.empty_tuple();
    w.newobj();
    w.empty_dict();
    w.mark();
    w.str("_data");
    w.numpy_array_bytes("numpy._core", &[3], "i8", "<", 8, false, &qty_bytes);
    w.str("_mask");
    w.numpy_array_bytes("numpy._core", &[3], "b1", "|", 1, false, &[0, 1, 0]);
    w.setitems();
    w.build();
    w.int(4);
    w.int(2);
    w.tuple3();
    w.reduce();

    w.appends(); // end blocks
    w.tuple2(); // (axes, blocks)
    w.build(); // build BlockManager

    w.setitems(); // {"_mgr": BlockManager}
    w.build(); // build DataFrame

    let raw = w.finish_with_frame();
    let entry = PickleEngine::parse_raw_bytes("df", &raw).expect("parse pandas dataframe");
    let tbl = entry.resolve_table(None).expect("dataframe table");

    assert_eq!(tbl.row_count, 3);
    assert_eq!(tbl.schemas.len(), 7); // 2 MultiIndex + 5 data cols

    // MultiIndex levels are frozen Index[L0] & Index[L1] with DatetimeIndex formatted cleanly!
    assert_eq!(tbl.schemas[0].name, "dt");
    assert_eq!(tbl.schemas[0].role, ColumnRole::Index { level: 0 });
    assert!(tbl.schemas[0].frozen_by_default);
    assert_eq!(tbl.schemas[1].name, "symbol");
    assert_eq!(tbl.schemas[1].role, ColumnRole::Index { level: 1 });
    assert!(tbl.schemas[1].frozen_by_default);

    assert_eq!(
        tbl.columns[0].slice(0, 3).cell_at(0),
        CellRef::Str("2026-12-04 14:59:30")
    );
    assert_eq!(tbl.columns[1].slice(0, 3).cell_at(0), CellRef::Str("rb2505"));
    assert_eq!(tbl.columns[1].slice(0, 3).cell_at(2), CellRef::Null);

    // Consolidated Fortran FloatBlock
    assert_eq!(tbl.columns[2].slice(0, 3).cell_at(1), CellRef::Float64(3510.0));
    assert_eq!(tbl.columns[3].slice(0, 3).cell_at(2), CellRef::Float64(3525.0));

    // Categorical with -1 -> Null
    assert_eq!(tbl.columns[4].slice(0, 3).cell_at(0), CellRef::Str("Metals"));
    assert_eq!(tbl.columns[4].slice(0, 3).cell_at(2), CellRef::Null);

    // ArrowStringArray LargeUtf8 with validity bitmap
    assert_eq!(tbl.columns[5].slice(0, 3).cell_at(0), CellRef::Str("bull"));
    assert_eq!(tbl.columns[5].slice(0, 3).cell_at(1), CellRef::Null);
    assert_eq!(tbl.columns[5].slice(0, 3).cell_at(2), CellRef::Str("bear"));

    // Nullable IntegerArray
    assert_eq!(tbl.columns[6].slice(0, 3).cell_at(0), CellRef::Int64(100));
    assert_eq!(tbl.columns[6].slice(0, 3).cell_at(1), CellRef::Null);
    assert_eq!(tbl.columns[6].slice(0, 3).cell_at(2), CellRef::Int64(300));
}

#[test]
fn pandas_series_range_index_and_arrow_ipc_stream() {
    // Build a real Arrow IPC stream payload for `ArrowExtensionArray`
    let schema = Arc::new(Schema::new(vec![Field::new("ticker", DataType::Utf8, true)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringArray::from(vec![
            Some("600519.SH"),
            None,
            Some("000858.SZ"),
        ]))],
    )
    .expect("batch");
    let mut ipc_buf = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut ipc_buf, &schema).expect("ipc writer");
        writer.write(&batch).expect("write ipc");
        writer.finish().expect("finish ipc");
    }

    let mut w = PickleWriter::new(4);
    w.stack_global("pandas.core.series", "Series");
    w.empty_tuple();
    w.newobj();
    w.empty_dict();
    w.mark();
    w.str("name");
    w.str("top_picks");
    w.str("_mgr");

    w.stack_global("pandas.core.internals.managers", "SingleBlockManager");
    w.empty_tuple();
    w.newobj();

    // axes = [RangeIndex(_range=range(10, 16, 2), name="rank")]
    w.empty_list();
    w.mark();
    w.stack_global("pandas.core.indexes.base", "_new_Index");
    w.stack_global("pandas.core.indexes.range", "RangeIndex");
    w.empty_dict();
    w.mark();
    w.str("_range");
    w.stack_global("builtins", "range");
    w.int(10);
    w.int(16);
    w.int(2);
    w.tuple3();
    w.reduce();
    w.str("name");
    w.str("rank");
    w.setitems();
    w.tuple2();
    w.reduce();
    w.appends();

    // blocks = [ArrowExtensionArray backed by Arrow IPC bytes]
    w.empty_list();
    w.mark();
    w.stack_global("pandas.core.arrays.arrow.array", "ArrowExtensionArray");
    w.empty_tuple();
    w.newobj();
    w.empty_dict();
    w.mark();
    w.str("_pa_array");
    w.bytes(&ipc_buf);
    w.setitems();
    w.build();
    w.appends();

    w.tuple2();
    w.build(); // build SingleBlockManager
    w.setitems();
    w.build(); // build Series

    let entry = PickleEngine::parse_raw_bytes("s", &w.finish()).expect("parse series");
    let tbl = entry.resolve_table(None).expect("series table");
    assert_eq!(tbl.row_count, 3);
    assert_eq!(tbl.schemas[0].name, "rank");
    assert_eq!(tbl.schemas[1].name, "top_picks");
    assert_eq!(tbl.columns[0].slice(0, 3).cell_at(0), CellRef::Int64(10));
    assert_eq!(tbl.columns[0].slice(0, 3).cell_at(2), CellRef::Int64(14));
    assert_eq!(tbl.columns[1].slice(0, 3).cell_at(0), CellRef::Str("600519.SH"));
    assert_eq!(tbl.columns[1].slice(0, 3).cell_at(1), CellRef::Null);
    assert_eq!(tbl.columns[1].slice(0, 3).cell_at(2), CellRef::Str("000858.SZ"));
}

#[test]
fn unknown_custom_python_class_with_slots_and_nested_dict_degrades_safely() {
    let mut w = PickleWriter::new(4);
    w.empty_dict();
    w.mark();
    w.str("report");

    // Unknown user class `quant.backtest.StrategyReport` with `(None, {"sharpe": 2.45, "name": "alpha_v3"})` __slots__ state!
    w.stack_global("quant.backtest", "StrategyReport");
    w.empty_tuple();
    w.newobj();
    w.none();
    w.empty_dict();
    w.mark();
    w.str("sharpe");
    w.float(2.45);
    w.str("name");
    w.str("alpha_v3");
    w.setitems();
    w.tuple2();
    w.build();

    w.setitems();

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("backtest_result.pkl");
    fs::write(&path, w.finish_with_frame()).expect("write pkl");

    let engine = PickleEngine::new();
    let (_stamp, tree) = engine.inspect_file_tree(&path).expect("inspect nested pkl");
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].name, "report");

    let report_addr = DatasetAddress::new(&path, FileFormat::Pickle, "/report");
    let meta = engine.inspect_dataset_meta(&report_addr).expect("inspect custom class");
    assert_eq!(meta.row_count, 2);
    assert_eq!(meta.col_count, 3); // field, type, value
    assert!(meta
        .attributes
        .iter()
        .any(|a| a.key == "python_class" && a.value == "quant.backtest.StrategyReport"));

    let slice = engine
        .read_table_slice(&SliceRequest {
            address: report_addr,
            row_offset: 0,
            row_limit: 2,
            col_indices: None,
        })
        .expect("read custom class table");
    assert_eq!(slice.columns[0].cell_at(0), CellRef::Str("sharpe"));
    assert_eq!(slice.columns[2].cell_at(0), CellRef::Str("2.45"));
    assert_eq!(slice.columns[0].cell_at(1), CellRef::Str("name"));
    assert_eq!(slice.columns[2].cell_at(1), CellRef::Str("alpha_v3"));

    fs::remove_file(&path).expect("remove immediately with 0 handles held");
}

#[test]
fn streaming_raw_gzip_zstd_zero_hold_hot_reload_and_chart_downsample() {
    let rows = 6_000usize;
    let mut vals: Vec<f64> = (0..rows).map(|i| 100.0 + (i as f64) * 0.05).collect();
    vals[4_321] = 9_876.5; // spike peak
    let raw_f64: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut w = PickleWriter::new(4);
    w.numpy_array_bytes("numpy._core", &[rows, 1], "f8", "<", 8, false, &raw_f64);
    let pkl_bytes = w.finish_with_frame();

    let dir = tempfile::tempdir().expect("tempdir");
    let raw_path = dir.path().join("curve.pkl");
    let gz_path = dir.path().join("curve.pkl.gz");
    let zst_path = dir.path().join("curve.pkl.zst");

    fs::write(&raw_path, &pkl_bytes).expect("write raw pkl");

    {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&pkl_bytes).expect("gz write");
        fs::write(&gz_path, enc.finish().expect("gz finish")).expect("write gz");
    }
    {
        let zst_bytes = zstd::stream::encode_all(pkl_bytes.as_slice(), 3).expect("zst encode");
        fs::write(&zst_path, zst_bytes).expect("write zst");
    }

    let engine = PickleEngine::new();
    for path in [&raw_path, &gz_path, &zst_path] {
        let addr = DatasetAddress::new(path, FileFormat::Pickle, "/");
        let meta = engine.inspect_dataset_meta(&addr).expect("inspect pkl");
        assert_eq!(meta.row_count, rows);

        let chart = engine
            .read_chart_series(&ChartSeriesRequest {
                address: addr,
                row_start: 0,
                row_end: None,
                target_buckets: 300,
                kind: ChartSeriesKind::Line {
                    x_col: None,
                    y_cols: vec![0],
                },
            })
            .expect("chart series");
        match chart {
            ChartDataResult::Lines {
                downsampled,
                series,
                ..
            } => {
                assert!(downsampled);
                let peak = series[0]
                    .1
                    .iter()
                    .map(|p| p.y)
                    .fold(f64::NEG_INFINITY, f64::max);
                assert_eq!(peak, 9_876.5);
            }
            _ => panic!("expected lines"),
        }
    }

    // Zero-Hold Handle + F5 hot reload test: overwrite `raw_path` externally on Windows!
    let mut w_new = PickleWriter::new(4);
    let new_bytes: Vec<u8> = [777.25_f64].iter().flat_map(|v| v.to_le_bytes()).collect();
    w_new.numpy_array_bytes("numpy._core", &[1, 1], "f8", "<", 8, false, &new_bytes);
    fs::write(&raw_path, w_new.finish()).expect("external overwrite must succeed with 0 handles");

    engine.invalidate_cache(Some(&raw_path));
    let addr = DatasetAddress::new(&raw_path, FileFormat::Pickle, "/");
    let updated_slice = engine
        .read_table_slice(&SliceRequest {
            address: addr,
            row_offset: 0,
            row_limit: 5,
            col_indices: None,
        })
        .expect("read reloaded slice");
    assert_eq!(updated_slice.row_count, 1);
    assert_eq!(updated_slice.columns[0].cell_at(0), CellRef::Float64(777.25));

    fs::remove_file(&raw_path).expect("delete raw pkl");
    fs::remove_file(&gz_path).expect("delete gz pkl");
    fs::remove_file(&zst_path).expect("delete zst pkl");
}

#[test]
fn records_list_of_dicts_and_real_instruments_pk() {
    // 1. Synthetic Protocol 2 `list[dict]` with heterogeneous keys across stock & futures rows
    let mut w = PickleWriter::new(2);
    w.empty_list();
    w.mark();
    // Row 0: Stock dict
    w.empty_dict();
    w.mark();
    w.str("order_book_id");
    w.str("000001.XSHE");
    w.str("symbol");
    w.str("平安银行");
    w.str("round_lot");
    w.int(100);
    w.setitems();
    // Row 1: Futures dict with extra `contract_multiplier` key
    w.empty_dict();
    w.mark();
    w.str("order_book_id");
    w.str("IF2506");
    w.str("symbol");
    w.str("沪深2506");
    w.str("contract_multiplier");
    w.float(300.0);
    w.setitems();
    w.appends();

    let entry = PickleEngine::parse_raw_bytes("root", &w.finish()).expect("parse list[dict]");
    let tbl = entry.resolve_table(None).expect("records table");
    assert_eq!(tbl.row_count, 2);
    assert_eq!(tbl.schemas.len(), 4);
    assert_eq!(tbl.schemas[0].name, "order_book_id");
    assert!(tbl.schemas[0].frozen_by_default);
    assert_eq!(tbl.schemas[3].name, "contract_multiplier");
    // Row 0 missing `contract_multiplier` -> Null; Row 1 -> 300.0
    let cm_col = tbl.columns[3].slice(0, 2);
    assert_eq!(cm_col.cell_at(0), CellRef::Null);
    assert_eq!(cm_col.cell_at(1), CellRef::Float64(300.0));

    // 2. Optional real-world records `.pk` verification via `QPEEK_TEST_RECORDS_PK_PATH`
    if let Some(env_path) = std::env::var_os("QPEEK_TEST_RECORDS_PK_PATH") {
        let real_pk = std::path::Path::new(&env_path);
        if real_pk.exists() {
            assert!(qpeek_core::detect_supported_file(real_pk).is_some());
            let engine = PickleEngine::new();
            let (_stamp, tree) = engine.inspect_file_tree(real_pk).expect("inspect local pk");
            assert!(!tree.is_empty());

            let addr = DatasetAddress::new(real_pk, FileFormat::Pickle, "/");
            let meta = engine
                .inspect_dataset_meta(&addr)
                .expect("meta local pk");
            assert!(meta.row_count > 0 && meta.col_count > 0);

            let first_page = engine
                .read_table_slice(&SliceRequest {
                    address: addr,
                    row_offset: 0,
                    row_limit: 5,
                    col_indices: None,
                })
                .expect("slice local pk");
            assert_eq!(first_page.row_count, 5.min(meta.row_count));
        }
    }
}

#[test]
fn streaming_file_backed_lazy_binbytes_and_hot_reload() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("lazy_matrix.pkl");

    // Create a 2D float64 NumPy array > 4 KB (1,000 rows × 2 cols = 16,000 bytes) so `PickleVm::from_file`
    // skips the payload into `NumpyStorage::FileBytes(FileByteRange)` with 0 upfront array RAM.
    let mut raw_f64 = Vec::with_capacity(1_000 * 2 * 8);
    for r in 0..1_000usize {
        raw_f64.extend_from_slice(&(r as f64).to_le_bytes());
        raw_f64.extend_from_slice(&((r as f64) * 10.0).to_le_bytes());
    }

    let mut w = PickleWriter::new(4);
    w.numpy_array_bytes("numpy._core", &[1_000, 2], "f8", "<", 8, false, &raw_f64);
    std::fs::write(&path, w.finish()).unwrap();

    let engine = PickleEngine::new();
    let addr = DatasetAddress::new(&path, FileFormat::Pickle, "/");
    let meta = engine.inspect_dataset_meta(&addr).unwrap();
    assert_eq!(meta.row_count, 1_000);
    assert_eq!(meta.col_count, 2);
    assert!(meta
        .storage_summary
        .as_deref()
        .unwrap_or_default()
        .contains("Lazy Disk-Backed"));

    let slice = engine
        .read_table_slice(&SliceRequest {
            address: addr.clone(),
            row_offset: 995,
            row_limit: 5,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(slice.row_count, 5);
    assert_eq!(slice.columns[0].cell_at(4), CellRef::Float64(999.0));
    assert_eq!(slice.columns[1].cell_at(4), CellRef::Float64(9990.0));

    // Verify Zero-Hold overwrite + F5 cache invalidation refreshes `FileRangeCache` cleanly!
    let mut raw_v2 = Vec::with_capacity(1_000 * 2 * 8);
    for r in 0..1_000usize {
        raw_v2.extend_from_slice(&(r as f64 + 1.0).to_le_bytes());
        raw_v2.extend_from_slice(&((r as f64) * 100.0).to_le_bytes());
    }
    let mut w2 = PickleWriter::new(4);
    w2.numpy_array_bytes("numpy._core", &[1_000, 2], "f8", "<", 8, false, &raw_v2);
    std::fs::write(&path, w2.finish()).unwrap();

    engine.invalidate_cache(Some(&path));
    let slice2 = engine
        .read_table_slice(&SliceRequest {
            address: addr,
            row_offset: 995,
            row_limit: 5,
            col_indices: None,
        })
        .unwrap();
    assert_eq!(slice2.columns[1].cell_at(4), CellRef::Float64(99900.0));
}

#[test]
#[ignore = "Scans multi-GB local pickles via QPEEK_TEST_LARGE_PICKLES (`;`-separated); run in release mode"]
fn large_local_pickles_open_without_oom() {
    let Ok(paths_env) = std::env::var("QPEEK_TEST_LARGE_PICKLES") else {
        return;
    };
    let engine = PickleEngine::new();
    for path_str in paths_env.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let p = std::path::Path::new(path_str);
        if !p.exists() {
            continue;
        }
        let (_stamp, tree) = engine
            .inspect_file_tree(p)
            .unwrap_or_else(|e| panic!("failed to inspect {path_str}: {e}"));
        assert!(!tree.is_empty(), "expected non-empty tree for {path_str}");

        let first_addr = tree
            .iter()
            .find_map(|n| match &n.kind {
                qpeek_core::TreeNodeKind::Dataset { address, .. } => Some(address.clone()),
                _ => None,
            })
            .unwrap_or_else(|| DatasetAddress::new(p, FileFormat::Pickle, "/"));

        let meta = engine
            .inspect_dataset_meta(&first_addr)
            .unwrap_or_else(|e| panic!("failed meta {path_str}: {e}"));
        assert!(meta.row_count > 0 && meta.col_count > 0);

        let slice = engine
            .read_table_slice(&SliceRequest {
                address: first_addr,
                row_offset: 0,
                row_limit: 5,
                col_indices: None,
            })
            .unwrap_or_else(|e| panic!("failed slice {path_str}: {e}"));
        assert_eq!(slice.row_count, 5.min(meta.row_count));
    }
}
