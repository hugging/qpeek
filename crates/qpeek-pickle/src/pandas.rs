use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::Cursor;
use std::sync::Arc;

use arrow_array::{Array, RecordBatch};
use arrow_ipc::reader::{FileReader as IpcFileReader, StreamReader as IpcStreamReader};
use qpeek_core::{
    decode_bytes_utf8_or_gbk, format_f64_value, has_symbol_column_hint, has_time_column_hint,
    infer_column_timestamp_encoding_f64, infer_column_timestamp_encoding_i64, ColumnData,
    ColumnRole, ColumnSchema, CompactStringBuilder, KeyValueAttr, LogicalType, Slice3DSpec,
    TimestampEncoding, ValidityBitmap,
};

use crate::numpy::{NumpyArrayState, NumpyScalarKind, NumpyStorage};
use crate::vm::{PyObjectInstance, VmVal};

/// Thread-safe (`Send + Sync`), zero-copy column backing store for reconstructed Pickle tables.
#[derive(Debug, Clone)]
pub enum BackingColumn {
    Range {
        start: i64,
        step: i64,
        len: usize,
    },
    Numpy1D {
        array: Arc<NumpyArrayState>,
    },
    Numpy2DCol {
        array: Arc<NumpyArrayState>,
        col_idx: usize,
        transposed_block: bool,
    },
    NumpyStructField {
        array: Arc<NumpyArrayState>,
        field_idx: usize,
    },
    Masked {
        data: Box<BackingColumn>,
        mask: Arc<NumpyArrayState>,
    },
    Categorical {
        codes: Arc<NumpyArrayState>,
        categories: Arc<Vec<String>>,
    },
    Materialized(Arc<ColumnData>),
}

impl BackingColumn {
    pub fn is_file_backed(&self) -> bool {
        match self {
            Self::Numpy1D { array }
            | Self::Numpy2DCol { array, .. }
            | Self::NumpyStructField { array, .. } => {
                matches!(array.storage, NumpyStorage::FileBytes(_))
            }
            Self::Masked { data, mask } => {
                data.is_file_backed() || matches!(mask.storage, NumpyStorage::FileBytes(_))
            }
            Self::Categorical { codes, .. } => matches!(codes.storage, NumpyStorage::FileBytes(_)),
            Self::Range { .. } | Self::Materialized(_) => false,
        }
    }

    pub fn slice(&self, row_offset: usize, row_limit: usize) -> ColumnData {
        match self {
            Self::Range { start, step, len } => {
                if row_offset >= *len || row_limit == 0 {
                    return ColumnData::Nulls(0);
                }
                let count = row_limit.min(*len - row_offset);
                let values = (row_offset..row_offset + count)
                    .map(|i| start.saturating_add((i as i64).saturating_mul(*step)))
                    .collect();
                ColumnData::Int64 {
                    values,
                    validity: None,
                }
            }
            Self::Numpy1D { array } => array.slice_1d(row_offset, row_limit),
            Self::Numpy2DCol {
                array,
                col_idx,
                transposed_block,
            } => array.slice_2d_column(*col_idx, row_offset, row_limit, *transposed_block),
            Self::NumpyStructField { array, field_idx } => {
                array.slice_struct_field(*field_idx, row_offset, row_limit)
            }
            Self::Masked { data, mask } => {
                let mut col = data.slice(row_offset, row_limit);
                let mask_slice = mask.slice_1d(row_offset, row_limit);
                if let ColumnData::Bool {
                    values: mask_bits, ..
                } = mask_slice
                {
                    apply_null_mask(&mut col, &mask_bits);
                } else if let ColumnData::UInt64 {
                    values: mask_u8, ..
                } = mask_slice
                {
                    let bits: Vec<bool> = mask_u8.into_iter().map(|v| v != 0).collect();
                    apply_null_mask(&mut col, &bits);
                }
                col
            }
            Self::Categorical { codes, categories } => {
                let code_col = codes.slice_1d(row_offset, row_limit);
                let count = code_col.len();
                let mut builder = CompactStringBuilder::with_capacity(count, count * 12);

                for i in 0..count {
                    let code_opt = match code_col.cell_at(i) {
                        qpeek_core::CellRef::Int64(c) => Some(c),
                        qpeek_core::CellRef::UInt64(c) => i64::try_from(c).ok(),
                        _ => None,
                    };
                    match code_opt {
                        Some(c) if c >= 0 && (c as usize) < categories.len() => {
                            builder.push_str(&categories[c as usize]);
                        }
                        _ => {
                            builder.push_null();
                        }
                    }
                }
                builder.finish()
            }
            Self::Materialized(col) => slice_column_data(col, row_offset, row_limit),
        }
    }
}

fn apply_null_mask(col: &mut ColumnData, mask_true_means_null: &[bool]) {
    if !mask_true_means_null.iter().any(|&m| m) {
        return;
    }
    let new_validity: Vec<bool> = mask_true_means_null.iter().map(|&is_null| !is_null).collect();
    if let ColumnData::CompactStrings { len, validity, .. } = col {
        let merged: Vec<bool> = (0..*len)
            .map(|i| {
                let prev = validity.as_ref().map_or(true, |bm| bm.is_valid(i));
                let nv = new_validity.get(i).copied().unwrap_or(true);
                prev && nv
            })
            .collect();
        *validity = Some(ValidityBitmap::from_bools(&merged));
        return;
    }
    let slot = match col {
        ColumnData::Nulls(_) | ColumnData::CompactStrings { .. } => return,
        ColumnData::Bool { validity, .. }
        | ColumnData::Int64 { validity, .. }
        | ColumnData::UInt64 { validity, .. }
        | ColumnData::Float64 { validity, .. }
        | ColumnData::Float32 { validity, .. }
        | ColumnData::Strings { validity, .. }
        | ColumnData::Bytes { validity, .. } => validity,
    };
    match slot {
        Some(existing) => {
            for (e, &nv) in existing.iter_mut().zip(&new_validity) {
                *e &= nv;
            }
        }
        None => *slot = Some(new_validity),
    }
}

fn slice_column_data(col: &ColumnData, offset: usize, limit: usize) -> ColumnData {
    let n = col.len();
    if offset >= n || limit == 0 {
        return ColumnData::Nulls(0);
    }
    let end = (offset + limit).min(n);
    let slice_val = |v: &Option<Vec<bool>>| v.as_ref().map(|b| b[offset..end].to_vec());

    match col {
        ColumnData::Nulls(_) => ColumnData::Nulls(end - offset),
        ColumnData::Bool { values, validity } => ColumnData::Bool {
            values: values[offset..end].to_vec(),
            validity: slice_val(validity),
        },
        ColumnData::Int64 { values, validity } => ColumnData::Int64 {
            values: values[offset..end].to_vec(),
            validity: slice_val(validity),
        },
        ColumnData::UInt64 { values, validity } => ColumnData::UInt64 {
            values: values[offset..end].to_vec(),
            validity: slice_val(validity),
        },
        ColumnData::Float64 { values, validity } => ColumnData::Float64 {
            values: values[offset..end].to_vec(),
            validity: slice_val(validity),
        },
        ColumnData::Float32 { values, validity } => ColumnData::Float32 {
            values: values[offset..end].to_vec(),
            validity: slice_val(validity),
        },
        ColumnData::Strings { values, validity } => ColumnData::Strings {
            values: values[offset..end].to_vec(),
            validity: slice_val(validity),
        },
        ColumnData::CompactStrings {
            data,
            offsets,
            validity,
            ..
        } => ColumnData::CompactStrings {
            len: end - offset,
            data: data.clone(),
            offsets: Arc::from(&offsets[offset..=end]),
            validity: validity.as_ref().map(|bm| bm.slice(offset, end)),
        },
        ColumnData::Bytes { values, validity } => ColumnData::Bytes {
            values: values[offset..end].to_vec(),
            validity: slice_val(validity),
        },
    }
}

/// Reconstructed 2D table (DataFrame, Series, 1D/2D/Struct ndarray, dict/class fallback).
#[derive(Debug, Clone)]
pub struct PickleTable {
    pub kind_summary: String,
    pub row_count: usize,
    pub raw_shape: Vec<usize>,
    /// Shared across homogeneous dict tables (M2: collapses e.g. 1,509 × 340 = 513k schemas to 1 `Arc`).
    pub schemas: Arc<[ColumnSchema]>,
    pub columns: Vec<BackingColumn>,
    pub attributes: Arc<[KeyValueAttr]>,
}

impl PickleTable {
    /// Lazily infers timestamp encodings for file-backed columns of THIS single opened table
    /// (called in `inspect_dataset_meta`, never across thousands of unopened dict entries).
    pub fn schemas_with_lazy_ts(&self) -> Vec<ColumnSchema> {
        let mut schemas = self.schemas.to_vec();
        if self.row_count == 0 {
            return schemas;
        }
        for (schema, backing) in schemas.iter_mut().zip(&self.columns) {
            if schema.inferred_timestamp.is_none()
                && backing.is_file_backed()
                && (matches!(
                    schema.logical_type,
                    LogicalType::Int64 | LogicalType::UInt64
                ) || has_time_column_hint(&schema.name))
            {
                let sample = backing.slice(0, self.row_count.min(32));
                schema.inferred_timestamp = match &sample {
                    ColumnData::Int64 { .. } | ColumnData::UInt64 { .. } => {
                        let valid = sample.valid_i64_samples(32);
                        infer_column_timestamp_encoding_i64(&schema.name, &valid)
                    }
                    ColumnData::Float64 { .. } | ColumnData::Float32 { .. } => {
                        let valid = sample.valid_f64_samples(32);
                        infer_column_timestamp_encoding_f64(&schema.name, &valid)
                    }
                    _ => None,
                };
            }
        }
        schemas
    }

    fn approx_ram_bytes(&self, seen_arcs: &mut HashSet<usize>) -> usize {
        let mut total = std::mem::size_of::<Self>()
            + self.kind_summary.len()
            + self.raw_shape.len() * std::mem::size_of::<usize>()
            + self.columns.len() * std::mem::size_of::<BackingColumn>();

        let schema_ptr = Arc::as_ptr(&self.schemas) as *const () as usize;
        if seen_arcs.insert(schema_ptr) {
            total += self.schemas.len() * (std::mem::size_of::<ColumnSchema>() + 40);
        }
        let attr_ptr = Arc::as_ptr(&self.attributes) as *const () as usize;
        if seen_arcs.insert(attr_ptr) {
            total += self.attributes.len() * (std::mem::size_of::<KeyValueAttr>() + 48);
        }
        for col in &self.columns {
            total += backing_approx_ram_bytes(col, seen_arcs);
        }
        total
    }
}

fn numpy_approx_ram_bytes(arr: &Arc<NumpyArrayState>, seen_arcs: &mut HashSet<usize>) -> usize {
    let ptr = Arc::as_ptr(arr) as usize;
    if !seen_arcs.insert(ptr) {
        return 0;
    }
    let storage_bytes = match &arr.storage {
        NumpyStorage::RawBytes(b) => b.len(),
        NumpyStorage::FileBytes(_) => 64,
        NumpyStorage::Objects(v) => v.len() * 32,
        NumpyStorage::Empty => 0,
    };
    std::mem::size_of::<NumpyArrayState>() + storage_bytes
}

fn column_data_approx_ram_bytes(col: &Arc<ColumnData>, seen_arcs: &mut HashSet<usize>) -> usize {
    let ptr = Arc::as_ptr(col) as usize;
    if !seen_arcs.insert(ptr) {
        return 0;
    }
    match col.as_ref() {
        ColumnData::Nulls(_) => 16,
        ColumnData::Bool { values, validity } => {
            values.len() + validity.as_ref().map_or(0, Vec::len)
        }
        ColumnData::Int64 { values, validity } => {
            values.len() * 8 + validity.as_ref().map_or(0, Vec::len)
        }
        ColumnData::UInt64 { values, validity } => {
            values.len() * 8 + validity.as_ref().map_or(0, Vec::len)
        }
        ColumnData::Float64 { values, validity } => {
            values.len() * 8 + validity.as_ref().map_or(0, Vec::len)
        }
        ColumnData::Float32 { values, validity } => {
            values.len() * 4 + validity.as_ref().map_or(0, Vec::len)
        }
        ColumnData::Strings { values, validity } => {
            values.iter().map(|s| 24 + s.len()).sum::<usize>()
                + validity.as_ref().map_or(0, Vec::len)
        }
        ColumnData::CompactStrings {
            data,
            offsets,
            validity,
            ..
        } => {
            data.len()
                + offsets.len() * std::mem::size_of::<u32>()
                + validity
                    .as_ref()
                    .map_or(0, ValidityBitmap::approx_heap_bytes)
        }
        ColumnData::Bytes { values, validity } => {
            values.iter().map(|b| 24 + b.len()).sum::<usize>()
                + validity.as_ref().map_or(0, Vec::len)
        }
    }
}

fn backing_approx_ram_bytes(col: &BackingColumn, seen_arcs: &mut HashSet<usize>) -> usize {
    match col {
        BackingColumn::Range { .. } => 0,
        BackingColumn::Numpy1D { array }
        | BackingColumn::Numpy2DCol { array, .. }
        | BackingColumn::NumpyStructField { array, .. } => numpy_approx_ram_bytes(array, seen_arcs),
        BackingColumn::Masked { data, mask } => {
            backing_approx_ram_bytes(data, seen_arcs) + numpy_approx_ram_bytes(mask, seen_arcs)
        }
        BackingColumn::Categorical { codes, categories } => {
            let cat_ptr = Arc::as_ptr(categories) as usize;
            let cat_bytes = if seen_arcs.insert(cat_ptr) {
                categories.iter().map(|s| 24 + s.len()).sum::<usize>()
            } else {
                0
            };
            numpy_approx_ram_bytes(codes, seen_arcs) + cat_bytes
        }
        BackingColumn::Materialized(data) => column_data_approx_ram_bytes(data, seen_arcs),
    }
}

/// Thread-safe tree of datasets & containers extracted from a `.pkl` file.
#[derive(Debug, Clone)]
pub enum PickleEntry {
    Table {
        name: String,
        table: Arc<PickleTable>,
        /// Optional nested children (e.g. when a custom Python class or dict also contains sub-DataFrames)
        children: Vec<(String, PickleEntry)>,
    },
    Tensor3D {
        name: String,
        array: Arc<NumpyArrayState>,
    },
    Container {
        name: String,
        kind_label: String,
        children: Vec<(String, PickleEntry)>,
        summary_table: Option<Arc<PickleTable>>,
    },
}

impl PickleEntry {
    pub fn build_from_root(root_name: String, val: &VmVal) -> Self {
        let mut ctx = BuildContext::default();
        convert_vm_to_entry(root_name, val, 0, &mut ctx)
    }

    /// Estimates deduplicated in-memory heap footprint of this parsed pickle tree
    /// (lazy `FileBytes` blocks count as metadata only, not on-disk GBs).
    pub fn approx_ram_bytes(&self) -> usize {
        let mut seen = HashSet::new();
        self.approx_ram_bytes_inner(&mut seen)
    }

    fn approx_ram_bytes_inner(&self, seen: &mut HashSet<usize>) -> usize {
        match self {
            Self::Table {
                name,
                table,
                children,
            } => {
                let mut total = name.len() + 48;
                let t_ptr = Arc::as_ptr(table) as usize;
                if seen.insert(t_ptr) {
                    total += table.approx_ram_bytes(seen);
                }
                for (k, c) in children {
                    total += k.len() + c.approx_ram_bytes_inner(seen);
                }
                total
            }
            Self::Tensor3D { name, array } => name.len() + numpy_approx_ram_bytes(array, seen),
            Self::Container {
                name,
                kind_label,
                children,
                summary_table,
            } => {
                let mut total = name.len() + kind_label.len() + 64;
                if let Some(tbl) = summary_table {
                    let t_ptr = Arc::as_ptr(tbl) as usize;
                    if seen.insert(t_ptr) {
                        total += tbl.approx_ram_bytes(seen);
                    }
                }
                for (k, c) in children {
                    total += k.len() + c.approx_ram_bytes_inner(seen);
                }
                total
            }
        }
    }

    /// Resolves a table view for `self` (including dynamically slicing a 3D NumPy tensor!).
    pub fn resolve_table(&self, slice_3d: Option<Slice3DSpec>) -> Option<Arc<PickleTable>> {
        match self {
            Self::Table { table, .. } => Some(table.clone()),
            Self::Container { summary_table, .. } => summary_table.clone(),
            Self::Tensor3D { array, .. } => Some(Arc::new(build_numpy_3d_slice_table(array, slice_3d))),
        }
    }
}

/// Shared reconstruction context (M2):
/// - Deduplicates identical `ColumnSchema` & `KeyValueAttr` slices across dict DataFrames (`Arc<[T]>`).
/// - Memoizes `Arc<NumpyArrayState>` and decoded `Index` objects shared via Pickle `MEMO` (`BINGET`).
#[derive(Default)]
struct BuildContext {
    visited: HashSet<usize>,
    schema_pool: HashMap<u64, Vec<Arc<[ColumnSchema]>>>,
    attr_pool: HashMap<u64, Vec<Arc<[KeyValueAttr]>>>,
    numpy_cache: HashMap<usize, Arc<NumpyArrayState>>,
    col_labels_cache: HashMap<usize, Arc<[String]>>,
    row_index_cache: HashMap<usize, ResolvedIndex>,
}

impl BuildContext {
    fn intern_numpy(
        &mut self,
        rc: &std::rc::Rc<std::cell::RefCell<NumpyArrayState>>,
    ) -> Arc<NumpyArrayState> {
        let ptr = rc_ptr_addr(rc);
        if let Some(existing) = self.numpy_cache.get(&ptr) {
            return existing.clone();
        }
        let arc = Arc::new(rc.borrow().clone());
        self.numpy_cache.insert(ptr, arc.clone());
        arc
    }

    fn intern_schemas(&mut self, schemas: Vec<ColumnSchema>) -> Arc<[ColumnSchema]> {
        let h = hash_schemas(&schemas);
        let bucket = self.schema_pool.entry(h).or_default();
        for existing in bucket.iter() {
            if schemas_slice_eq(existing.as_ref(), &schemas) {
                return existing.clone();
            }
        }
        let arc: Arc<[ColumnSchema]> = Arc::from(schemas);
        bucket.push(arc.clone());
        arc
    }

    fn intern_attrs(&mut self, attrs: Vec<KeyValueAttr>) -> Arc<[KeyValueAttr]> {
        let h = hash_attrs(&attrs);
        let bucket = self.attr_pool.entry(h).or_default();
        for existing in bucket.iter() {
            if attrs_slice_eq(existing.as_ref(), &attrs) {
                return existing.clone();
            }
        }
        let arc: Arc<[KeyValueAttr]> = Arc::from(attrs);
        bucket.push(arc.clone());
        arc
    }
}

fn hash_schemas(schemas: &[ColumnSchema]) -> u64 {
    let mut h = DefaultHasher::new();
    schemas.len().hash(&mut h);
    for s in schemas {
        s.index.hash(&mut h);
        s.name.hash(&mut h);
        s.raw_type.hash(&mut h);
        std::mem::discriminant(&s.logical_type).hash(&mut h);
        if let LogicalType::TimestampNs { tz } = &s.logical_type {
            tz.hash(&mut h);
        }
        match s.role {
            ColumnRole::Regular => 0u8.hash(&mut h),
            ColumnRole::Index { level } => {
                1u8.hash(&mut h);
                level.hash(&mut h);
            }
        }
        s.nullable.hash(&mut h);
        s.frozen_by_default.hash(&mut h);
        s.inferred_timestamp.hash(&mut h);
    }
    h.finish()
}

fn schemas_slice_eq(a: &[ColumnSchema], b: &[ColumnSchema]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(x, y)| {
        x.index == y.index
            && x.name == y.name
            && x.raw_type == y.raw_type
            && x.logical_type == y.logical_type
            && x.role == y.role
            && x.nullable == y.nullable
            && x.frozen_by_default == y.frozen_by_default
            && x.inferred_timestamp == y.inferred_timestamp
            && x.stats.is_none()
            && y.stats.is_none()
    })
}

fn hash_attrs(attrs: &[KeyValueAttr]) -> u64 {
    let mut h = DefaultHasher::new();
    attrs.len().hash(&mut h);
    for a in attrs {
        a.key.hash(&mut h);
        a.dtype.hash(&mut h);
        a.value.hash(&mut h);
    }
    h.finish()
}

fn attrs_slice_eq(a: &[KeyValueAttr], b: &[KeyValueAttr]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| x.key == y.key && x.dtype == y.dtype && x.value == y.value)
}

#[derive(Clone)]
struct ResolvedCol {
    name: String,
    raw_type: String,
    logical_type: LogicalType,
    explicit_ts: Option<TimestampEncoding>,
    nullable: bool,
    len: usize,
    backing: BackingColumn,
}

#[derive(Clone)]
struct ResolvedIndex {
    cols: Vec<ResolvedCol>,
    is_trivial_range: bool,
    labels_if_small: Option<Arc<[String]>>,
    len: usize,
}

fn convert_vm_to_entry(
    name: String,
    val: &VmVal,
    depth: usize,
    ctx: &mut BuildContext,
) -> PickleEntry {
    if depth > 24 {
        return scalar_fallback_entry(name, "MaxDepth", "<max recursion depth>".to_string(), ctx);
    }

    match val {
        VmVal::NumpyArray(rc) => {
            let ptr = rc_ptr_addr(rc);
            if !ctx.visited.insert(ptr) {
                return scalar_fallback_entry(name, "ndarray", "<cyclic ndarray>".to_string(), ctx);
            }
            let arr = ctx.intern_numpy(rc);
            ctx.visited.remove(&ptr);
            build_numpy_entry(name, arr, ctx)
        }

        VmVal::Object(rc) => {
            let ptr = std::rc::Rc::as_ptr(rc) as usize;
            if !ctx.visited.insert(ptr) {
                return scalar_fallback_entry(name, "object", "<cyclic reference>".to_string(), ctx);
            }
            let obj = rc.borrow().clone();
            let entry = convert_py_object_to_entry(name, &obj, depth, ctx);
            ctx.visited.remove(&ptr);
            entry
        }

        VmVal::Dict(rc) => {
            let ptr = std::rc::Rc::as_ptr(rc) as usize;
            if !ctx.visited.insert(ptr) {
                return scalar_fallback_entry(name, "dict", "<cyclic dict>".to_string(), ctx);
            }
            let items = rc.borrow().clone();
            let entry = convert_dict_to_entry(name, "dict", &items, Vec::new(), depth, ctx);
            ctx.visited.remove(&ptr);
            entry
        }

        VmVal::List(rc) => {
            let ptr = std::rc::Rc::as_ptr(rc) as usize;
            if !ctx.visited.insert(ptr) {
                return scalar_fallback_entry(name, "list", "<cyclic list>".to_string(), ctx);
            }
            let entry = {
                let items = rc.borrow();
                convert_sequence_to_entry(name, "list", &items, depth, ctx)
            };
            ctx.visited.remove(&ptr);
            entry
        }

        VmVal::Tuple(items) => convert_sequence_to_entry(name, "tuple", items, depth, ctx),

        VmVal::Set(rc) => {
            let items = rc.borrow();
            convert_sequence_to_entry(name, "set", &items, depth, ctx)
        }

        other => {
            let (ty, preview) = describe_scalar_vm(other);
            scalar_fallback_entry(name, ty, preview, ctx)
        }
    }
}

#[inline]
fn rc_ptr_addr<T>(rc: &std::rc::Rc<std::cell::RefCell<T>>) -> usize {
    std::rc::Rc::as_ptr(rc) as usize
}

fn build_numpy_entry(name: String, arr: Arc<NumpyArrayState>, ctx: &mut BuildContext) -> PickleEntry {
    if arr.shape.len() == 3 {
        return PickleEntry::Tensor3D { name, array: arr };
    }

    let mut cols: Vec<ResolvedCol> = Vec::new();
    let row_count: usize;

    if let Some(fields) = &arr.dtype.struct_fields {
        row_count = if arr.dtype.elsize > 0 {
            match &arr.storage {
                NumpyStorage::RawBytes(b) => b.len() / arr.dtype.elsize,
                NumpyStorage::FileBytes(r) => r.len / arr.dtype.elsize,
                _ => arr.total_elems(),
            }
        } else {
            0
        };
        for (f_idx, f) in fields.iter().enumerate() {
            let (lt, ts) = f.dtype.kind.to_logical_and_ts();
            cols.push(ResolvedCol {
                name: f.name.clone(),
                raw_type: f.dtype.raw_descr.clone(),
                logical_type: lt,
                explicit_ts: ts,
                nullable: false,
                len: row_count,
                backing: BackingColumn::NumpyStructField {
                    array: arr.clone(),
                    field_idx: f_idx,
                },
            });
        }
    } else if arr.shape.len() == 2 {
        row_count = arr.shape[0];
        let n_cols = arr.shape[1];
        let (lt, ts) = arr.dtype.kind.to_logical_and_ts();
        for c in 0..n_cols {
            cols.push(ResolvedCol {
                name: format!("col_{c}"),
                raw_type: arr.dtype.raw_descr.clone(),
                logical_type: lt.clone(),
                explicit_ts: ts,
                nullable: matches!(arr.dtype.kind, NumpyScalarKind::Object),
                len: row_count,
                backing: BackingColumn::Numpy2DCol {
                    array: arr.clone(),
                    col_idx: c,
                    transposed_block: false,
                },
            });
        }
    } else {
        row_count = arr.total_elems();
        let (lt, ts) = arr.dtype.kind.to_logical_and_ts();
        cols.push(ResolvedCol {
            name: if name.is_empty() || name == "/" {
                "value".to_string()
            } else {
                name.clone()
            },
            raw_type: arr.dtype.raw_descr.clone(),
            logical_type: lt,
            explicit_ts: ts,
            nullable: matches!(arr.dtype.kind, NumpyScalarKind::Object),
            len: row_count,
            backing: BackingColumn::Numpy1D { array: arr.clone() },
        });
    }

    let raw_shape = if arr.shape.is_empty() {
        vec![row_count, cols.len()]
    } else {
        arr.shape.clone()
    };

    let attrs = vec![
        KeyValueAttr {
            key: "python_type".to_string(),
            dtype: "str".to_string(),
            value: "numpy.ndarray".to_string(),
        },
        KeyValueAttr {
            key: "dtype".to_string(),
            dtype: "str".to_string(),
            value: arr.dtype.raw_descr.clone(),
        },
        KeyValueAttr {
            key: "order".to_string(),
            dtype: "str".to_string(),
            value: if arr.is_fortran { "F" } else { "C" }.to_string(),
        },
    ];

    let table = finalize_pickle_table(
        format!("NumPy ndarray ({})", arr.dtype.raw_descr),
        row_count,
        raw_shape,
        Vec::new(),
        cols,
        attrs,
        false,
        Some(ctx),
    );

    PickleEntry::Table {
        name,
        table: Arc::new(table),
        children: Vec::new(),
    }
}

fn build_numpy_3d_slice_table(
    arr: &Arc<NumpyArrayState>,
    requested: Option<Slice3DSpec>,
) -> PickleTable {
    let shape = &arr.shape;
    let axis = requested.map_or(0, |s| s.fixed_axis.min(2));
    let axis_len = shape[axis];
    let fixed_index = if axis_len == 0 {
        0
    } else {
        requested.map_or(0, |s| s.fixed_index).min(axis_len - 1)
    };
    let spec = Slice3DSpec {
        fixed_axis: axis,
        fixed_index,
        axis_len,
    };
    let (rows, n_cols) = match axis {
        0 => (shape[1], shape[2]),
        1 => (shape[0], shape[2]),
        _ => (shape[0], shape[1]),
    };

    let (lt, ts) = arr.dtype.kind.to_logical_and_ts();
    let mut cols = Vec::with_capacity(n_cols);
    for c in 0..n_cols {
        // Materialize the 2D slice columns (fast and compact for viewing)
        let col_data = arr.slice_3d_column(spec, c, 0, rows);
        cols.push(ResolvedCol {
            name: format!("col_{c}"),
            raw_type: arr.dtype.raw_descr.clone(),
            logical_type: lt.clone(),
            explicit_ts: ts,
            nullable: false,
            len: rows,
            backing: BackingColumn::Materialized(Arc::new(col_data)),
        });
    }

    finalize_pickle_table(
        format!("NumPy 3D ndarray ({})", arr.dtype.raw_descr),
        rows,
        shape.clone(),
        Vec::new(),
        cols,
        vec![KeyValueAttr {
            key: "slice_3d".to_string(),
            dtype: "str".to_string(),
            value: format!("axis={axis}, index={fixed_index}/{axis_len}"),
        }],
        false,
        None,
    )
}

fn convert_py_object_to_entry(
    name: String,
    obj: &PyObjectInstance,
    depth: usize,
    ctx: &mut BuildContext,
) -> PickleEntry {
    let cls = obj.class_name.as_str();
    let module = obj.module.as_str();

    // 1. Pandas `DataFrame` (1.x, 2.x, 3.0: `__setstate__` OR `DataFrame._from_mgr`)
    if cls == "DataFrame" || cls.ends_with("DataFrame._from_mgr") || cls == "_from_mgr" && module.contains("frame") {
        if let Some(table) = reconstruct_dataframe(obj, ctx) {
            return PickleEntry::Table {
                name,
                table: Arc::new(table),
                children: Vec::new(),
            };
        }
    }

    // 2. Pandas `Series` (1.x, 2.x, 3.0)
    if cls == "Series" || cls.ends_with("Series._from_mgr") {
        if let Some(table) = reconstruct_series(obj, &name, ctx) {
            return PickleEntry::Table {
                name,
                table: Arc::new(table),
                children: Vec::new(),
            };
        }
    }

    // 3. Standalone Pandas `Index` / `MultiIndex` / `DatetimeIndex` / `Categorical` / `ExtensionArray`
    if module.starts_with("pandas") {
        if let Some(idx) = resolve_pandas_index_from_obj(obj, false, ctx) {
            let attrs = vec![KeyValueAttr {
                key: "pandas_object".to_string(),
                dtype: "str".to_string(),
                value: obj.full_name(),
            }];
            let row_count = idx.len;
            let n_cols = idx.cols.len();
            let table = finalize_pickle_table(
                obj.full_name(),
                row_count,
                vec![row_count, n_cols],
                idx.cols,
                Vec::new(),
                attrs,
                false,
                Some(ctx),
            );
            return PickleEntry::Table {
                name,
                table: Arc::new(table),
                children: Vec::new(),
            };
        }

        if let Some(col) = resolve_1d_extension_or_array_obj(obj, &name, ctx) {
            let row_count = col.len;
            let table = finalize_pickle_table(
                obj.full_name(),
                row_count,
                vec![row_count, 1],
                Vec::new(),
                vec![col],
                vec![KeyValueAttr {
                    key: "pandas_array".to_string(),
                    dtype: "str".to_string(),
                    value: obj.full_name(),
                }],
                false,
                Some(ctx),
            );
            return PickleEntry::Table {
                name,
                table: Arc::new(table),
                children: Vec::new(),
            };
        }
    }

    // 4. Unknown custom Python `class`: safely degrade to field dictionary + nested children!
    degrade_unknown_python_class(name, obj, depth, ctx)
}

/// Reconstructs Pandas `1.x ~ 3.0` `DataFrame` from `BlockManager` / `ArrayManager` / `_from_mgr`.
fn reconstruct_dataframe(obj: &PyObjectInstance, ctx: &mut BuildContext) -> Option<PickleTable> {
    // Locate manager object (`_mgr`, `_data`, or `args[0]` in `_from_mgr(mgr, axes)`)
    let mgr_val = obj
        .state
        .as_ref()
        .and_then(|st| st.dict_get_str("_mgr").or_else(|| st.dict_get_str("_data")))
        .or_else(|| obj.args.first().cloned())?;

    let mut extra_attrs = vec![KeyValueAttr {
        key: "python_type".to_string(),
        dtype: "str".to_string(),
        value: "pandas.DataFrame".to_string(),
    }];

    // Extract DataFrame `.attrs` metadata dict if non-empty
    if let Some(VmVal::Dict(attrs_rc)) = obj.state.as_ref().and_then(|s| s.dict_get_str("_attrs")) {
        for (k, v) in attrs_rc.borrow().iter() {
            if let Some(ks) = k.as_str() {
                let (dt, pv) = describe_scalar_vm(v);
                extra_attrs.push(KeyValueAttr {
                    key: format!("attrs.{ks}"),
                    dtype: dt.to_string(),
                    value: pv,
                });
            }
        }
    }

    reconstruct_table_from_manager(&mgr_val, None, false, extra_attrs, ctx)
}

/// Reconstructs Pandas `1.x ~ 3.0` `Series` from `SingleBlockManager` / `SingleArrayManager` / raw array.
fn reconstruct_series(
    obj: &PyObjectInstance,
    fallback_name: &str,
    ctx: &mut BuildContext,
) -> Option<PickleTable> {
    let series_name = obj
        .state
        .as_ref()
        .and_then(|st| st.dict_get_str("name"))
        .and_then(|v| value_to_label(&v))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if fallback_name.is_empty() || fallback_name == "/" {
                "value".to_string()
            } else {
                fallback_name.to_string()
            }
        });

    let attrs = vec![KeyValueAttr {
        key: "python_type".to_string(),
        dtype: "str".to_string(),
        value: "pandas.Series".to_string(),
    }];

    if let Some(mgr_val) = obj
        .state
        .as_ref()
        .and_then(|st| st.dict_get_str("_mgr").or_else(|| st.dict_get_str("_data")))
        .or_else(|| obj.args.first().cloned())
    {
        if let Some(tbl) =
            reconstruct_table_from_manager(&mgr_val, Some(&series_name), true, attrs.clone(), ctx)
        {
            return Some(tbl);
        }
    }

    // Legacy Series tuple/dict fallback `{"_data": ndarray, "index": idx}`
    if let Some(st) = &obj.state {
        if let Some(index_val) = st.dict_get_str("index") {
            let idx = resolve_pandas_index(&index_val, false, ctx);
            if let Some(vals) = st.dict_get_str("_values").or_else(|| st.dict_get_str("data")) {
                if let Some(col) = resolve_1d_column(&vals, &series_name, ctx) {
                    let rows = col.len;
                    let idx_cols = idx.map_or_else(Vec::new, |i| i.cols);
                    let total_c = idx_cols.len() + 1;
                    return Some(finalize_pickle_table(
                        "pandas.Series".to_string(),
                        rows,
                        vec![rows, total_c],
                        idx_cols,
                        vec![col],
                        attrs,
                        false,
                        Some(ctx),
                    ));
                }
            }
        }
    }

    None
}

fn reconstruct_table_from_manager(
    mgr_val: &VmVal,
    single_series_name: Option<&str>,
    is_series: bool,
    mut attrs: Vec<KeyValueAttr>,
    ctx: &mut BuildContext,
) -> Option<PickleTable> {
    // Extract `(axes_list, blocks_or_arrays_list, is_array_manager)`
    let (axes_items, blocks_items, is_array_mgr) = extract_manager_parts(mgr_val)?;

    if axes_items.is_empty() {
        return None;
    }

    if is_series || axes_items.len() == 1 {
        // SingleBlockManager / SingleArrayManager: `axes[0]` is row Index!
        let row_index = resolve_pandas_index(&axes_items[0], false, ctx)?;
        let row_count = row_index.len;
        let col_name = single_series_name.unwrap_or("value").to_string();

        let val_col = if let Some(first_blk) = blocks_items.first() {
            extract_single_block_column(first_blk, &col_name, row_count, ctx)?
        } else {
            ResolvedCol {
                name: col_name,
                raw_type: "null".to_string(),
                logical_type: LogicalType::Null,
                explicit_ts: None,
                nullable: true,
                len: row_count,
                backing: BackingColumn::Materialized(Arc::new(ColumnData::Nulls(row_count))),
            }
        };

        // For Series, always show the index (even RangeIndex) so index -> value mapping is visible
        let total_cols = row_index.cols.len() + 1;
        return Some(finalize_pickle_table(
            "pandas.Series".to_string(),
            row_count,
            vec![row_count, total_cols],
            row_index.cols,
            vec![val_col],
            attrs,
            false,
            Some(ctx),
        ));
    }

    // 2D Manager:
    // In `BlockManager`: `axes[0]` is columns Index, `axes[1]` is row Index!
    // In `ArrayManager`: `axes[0]` is row Index, `axes[1]` is columns Index!
    let (col_axis_val, row_axis_val) = if is_array_mgr {
        (&axes_items[1], &axes_items[0])
    } else {
        (&axes_items[0], &axes_items[1])
    };

    // Fast path: reuse cached column label slice when Pickle `MEMO` shares the columns `Index` object!
    let (num_data_cols, col_labels): (usize, Arc<[String]>) = match col_axis_val {
        VmVal::Object(rc) => {
            let ptr = rc_ptr_addr(rc);
            if let Some(cached) = ctx.col_labels_cache.get(&ptr) {
                (cached.len(), cached.clone())
            } else {
                let col_index = resolve_pandas_index(col_axis_val, true, ctx)?;
                let n = col_index.len;
                let labels: Arc<[String]> = col_index.labels_if_small.unwrap_or_else(|| {
                    Arc::from((0..n).map(|i| format!("col_{i}")).collect::<Vec<_>>())
                });
                ctx.col_labels_cache.insert(ptr, labels.clone());
                (n, labels)
            }
        }
        _ => {
            let col_index = resolve_pandas_index(col_axis_val, true, ctx)?;
            let n = col_index.len;
            let labels: Arc<[String]> = col_index.labels_if_small.unwrap_or_else(|| {
                Arc::from((0..n).map(|i| format!("col_{i}")).collect::<Vec<_>>())
            });
            (n, labels)
        }
    };

    // Row index NEVER needs `labels_if_small` materialized — saves millions of String allocations!
    let row_index = resolve_pandas_index(row_axis_val, false, ctx)?;
    let row_count = row_index.len;

    let mut placed_cols: Vec<Option<ResolvedCol>> = (0..num_data_cols).map(|_| None).collect();

    if is_array_mgr {
        for (col_pos, arr_val) in blocks_items.iter().enumerate().take(num_data_cols) {
            let cname = col_labels
                .get(col_pos)
                .cloned()
                .unwrap_or_else(|| format!("col_{col_pos}"));
            placed_cols[col_pos] = resolve_1d_column(arr_val, &cname, ctx);
        }
    } else {
        for blk_val in &blocks_items {
            place_block_into_columns(blk_val, &col_labels, row_count, &mut placed_cols, ctx);
        }
    }

    let mut data_cols = Vec::with_capacity(num_data_cols);
    for (i, slot) in placed_cols.into_iter().enumerate() {
        let cname = col_labels
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("col_{i}"));
        data_cols.push(slot.unwrap_or_else(|| ResolvedCol {
            name: cname,
            raw_type: "null".to_string(),
            logical_type: LogicalType::Null,
            explicit_ts: None,
            nullable: true,
            len: row_count,
            backing: BackingColumn::Materialized(Arc::new(ColumnData::Nulls(row_count))),
        }));
    }

    // Omit trivial unnamed `RangeIndex(0, row_count, 1)` on non-empty DataFrames (matches Parquet behavior)
    let index_cols = if row_index.is_trivial_range && !data_cols.is_empty() {
        Vec::new()
    } else {
        row_index.cols
    };

    attrs.push(KeyValueAttr {
        key: "manager".to_string(),
        dtype: "str".to_string(),
        value: if is_array_mgr {
            "ArrayManager".to_string()
        } else {
            format!("BlockManager ({} block(s))", blocks_items.len())
        },
    });

    let raw_shape = vec![row_count, num_data_cols];
    Some(finalize_pickle_table(
        "pandas.DataFrame".to_string(),
        row_count,
        raw_shape,
        index_cols,
        data_cols,
        attrs,
        false,
        Some(ctx),
    ))
}

fn extract_manager_parts(mgr_val: &VmVal) -> Option<(Vec<VmVal>, Vec<VmVal>, bool)> {
    match mgr_val {
        // Direct tuple `(axes, blocks, ...)`
        VmVal::Tuple(_) | VmVal::List(_) => {
            let seq = mgr_val.as_tuple_or_list_vec()?;
            if seq.len() >= 2 {
                let axes = seq[0].as_tuple_or_list_vec()?;
                let blocks = seq[1].as_tuple_or_list_vec()?;
                return Some((axes, blocks, false));
            }
            None
        }
        VmVal::Object(rc) => {
            let obj = rc.borrow();
            let is_array_mgr = obj.class_name.contains("ArrayManager");

            // Check `obj.state` first (standard `NEWOBJ(BlockManager)` + `BUILD(state)`)
            if let Some(st) = &obj.state {
                if let Some(seq) = st.as_tuple_or_list_vec() {
                    if seq.len() >= 2 {
                        let axes = seq[0].as_tuple_or_list_vec()?;
                        let blocks = seq[1].as_tuple_or_list_vec()?;
                        return Some((axes, blocks, is_array_mgr));
                    }
                }
                if let (Some(axes_v), Some(blks_v)) = (
                    st.dict_get_str("axes").or_else(|| st.dict_get_str("_axes")),
                    st.dict_get_str("blocks")
                        .or_else(|| st.dict_get_str("arrays")),
                ) {
                    return Some((
                        axes_v.as_tuple_or_list_vec()?,
                        blks_v.as_tuple_or_list_vec()?,
                        is_array_mgr,
                    ));
                }
            }

            // Check `obj.args` (e.g. `REDUCE(BlockManager, (blocks, axes))` — note reversed order in constructor!)
            if obj.args.len() >= 2 {
                if let (Some(first), Some(second)) = (
                    obj.args[0].as_tuple_or_list_vec(),
                    obj.args[1].as_tuple_or_list_vec(),
                ) {
                    // Heuristic: axes elements are `Index` objects!
                    let first_looks_like_axes = first.first().is_some_and(looks_like_index);
                    if first_looks_like_axes {
                        return Some((first, second, is_array_mgr));
                    } else {
                        return Some((second, first, is_array_mgr));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn looks_like_index(v: &VmVal) -> bool {
    match v {
        VmVal::Object(rc) => {
            let o = rc.borrow();
            o.class_name.contains("Index") || o.module.contains("indexes")
        }
        _ => false,
    }
}

fn extract_single_block_column(
    blk_val: &VmVal,
    col_name: &str,
    row_count: usize,
    ctx: &mut BuildContext,
) -> Option<ResolvedCol> {
    let values_val = match blk_val {
        VmVal::Object(rc) => {
            let o = rc.borrow();
            if o.class_name.contains("_unpickle_block") || o.class_name.contains("Block") {
                o.args
                    .first()
                    .cloned()
                    .or_else(|| o.state.as_ref().and_then(|s| s.dict_get_str("values")))
                    .unwrap_or_else(|| blk_val.clone())
            } else {
                blk_val.clone()
            }
        }
        VmVal::Tuple(t) if !t.is_empty() => t[0].clone(),
        _ => blk_val.clone(),
    };

    if let VmVal::NumpyArray(arr_rc) = &values_val {
        let arr = ctx.intern_numpy(arr_rc);
        let (lt, ts) = arr.dtype.kind.to_logical_and_ts();
        if arr.shape.len() == 2 && arr.shape[0] == 1 {
            return Some(ResolvedCol {
                name: col_name.to_string(),
                raw_type: arr.dtype.raw_descr.clone(),
                logical_type: lt,
                explicit_ts: ts,
                nullable: matches!(arr.dtype.kind, NumpyScalarKind::Object),
                len: arr.shape[1],
                backing: BackingColumn::Numpy2DCol {
                    array: arr,
                    col_idx: 0,
                    transposed_block: true,
                },
            });
        }
    }

    let mut col = resolve_1d_column(&values_val, col_name, ctx)?;
    col.len = col.len.max(row_count);
    Some(col)
}

fn place_block_into_columns(
    blk_val: &VmVal,
    col_labels: &[String],
    row_count: usize,
    placed_cols: &mut [Option<ResolvedCol>],
    ctx: &mut BuildContext,
) {
    // Extract `(values, placement)` from `_unpickle_block(values, placement, ndim)` OR `(values, placement)` tuple OR `Block` state
    let (values_val, placement_val) = match blk_val {
        VmVal::Object(rc) => {
            let obj = rc.borrow();
            if obj.args.len() >= 2 {
                (obj.args[0].clone(), obj.args[1].clone())
            } else if let Some(st) = &obj.state {
                if let Some(seq) = st.as_tuple_or_list_vec() {
                    if seq.len() >= 2 {
                        (seq[0].clone(), seq[1].clone())
                    } else {
                        return;
                    }
                } else if let (Some(v), Some(p)) =
                    (st.dict_get_str("values"), st.dict_get_str("mgr_locs"))
                {
                    (v, p)
                } else {
                    return;
                }
            } else {
                return;
            }
        }
        VmVal::Tuple(items) if items.len() >= 2 => (items[0].clone(), items[1].clone()),
        _ => return,
    };

    let locs = resolve_block_locations(&placement_val, placed_cols.len());
    if locs.is_empty() {
        return;
    }

    // Case A: 2D `NumpyArray` of shape `(n_block_cols, n_rows)`!
    if let VmVal::NumpyArray(arr_rc) = &values_val {
        let arr = ctx.intern_numpy(arr_rc);
        if arr.shape.len() == 2 {
            let (lt, ts) = arr.dtype.kind.to_logical_and_ts();
            let nullable = matches!(
                arr.dtype.kind,
                NumpyScalarKind::Object | NumpyScalarKind::Datetime64(_)
            );
            for (blk_row, &target_col) in locs.iter().enumerate() {
                if target_col < placed_cols.len() && blk_row < arr.shape[0] {
                    let cname = col_labels
                        .get(target_col)
                        .cloned()
                        .unwrap_or_else(|| format!("col_{target_col}"));
                    placed_cols[target_col] = Some(ResolvedCol {
                        name: cname,
                        raw_type: arr.dtype.raw_descr.clone(),
                        logical_type: lt.clone(),
                        explicit_ts: ts,
                        nullable,
                        len: row_count,
                        backing: BackingColumn::Numpy2DCol {
                            array: arr.clone(),
                            col_idx: blk_row,
                            transposed_block: true,
                        },
                    });
                }
            }
            return;
        }
    }

    // Case B: 1D ExtensionArray (`DatetimeArray` [possibly 2D `(1, N)` in Pandas 2.x!], `Categorical`, `ArrowExtensionArray`, `StringArray`, `MaskedArray`)
    if locs.len() == 1 {
        let target_col = locs[0];
        if target_col < placed_cols.len() {
            let cname = col_labels
                .get(target_col)
                .cloned()
                .unwrap_or_else(|| format!("col_{target_col}"));
            placed_cols[target_col] = resolve_1d_column(&values_val, &cname, ctx);
        }
    } else {
        // Multi-column ExtensionBlock or 2D DatetimeArray `(k, N)`
        if let Some(cols_2d) = resolve_2d_extension_block(&values_val, &locs, col_labels, row_count)
        {
            for (target_col, col) in cols_2d {
                if target_col < placed_cols.len() {
                    placed_cols[target_col] = Some(col);
                }
            }
        }
    }
}

fn resolve_2d_extension_block(
    val: &VmVal,
    locs: &[usize],
    col_labels: &[String],
    row_count: usize,
) -> Option<Vec<(usize, ResolvedCol)>> {
    let VmVal::Object(rc) = val else {
        return None;
    };
    let obj = rc.borrow();
    // Pandas 2.x/3.0 `DatetimeArray` / `TimedeltaArray` can wrap a 2D `(k, N)` `_ndarray`!
    let nd_val = extract_ndarray_from_ext_obj(&obj)?;
    let VmVal::NumpyArray(arr_rc) = nd_val else {
        return None;
    };
    let mut arr = arr_rc.borrow().clone();
    if let Some((enc, tz)) = extract_datetime_tz_and_reso(&obj) {
        arr.dtype.kind = NumpyScalarKind::Datetime64(enc);
        if let Some(tz_s) = tz {
            arr.dtype.raw_descr = format!("datetime64[{enc:?}, {tz_s}]");
        }
    }
    if arr.shape.len() != 2 {
        return None;
    }
    let shared_arr = Arc::new(arr);
    let (lt, ts) = shared_arr.dtype.kind.to_logical_and_ts();
    let mut out = Vec::with_capacity(locs.len());
    for (blk_row, &target_col) in locs.iter().enumerate() {
        if blk_row < shared_arr.shape[0] {
            let cname = col_labels
                .get(target_col)
                .cloned()
                .unwrap_or_else(|| format!("col_{target_col}"));
            out.push((
                target_col,
                ResolvedCol {
                    name: cname,
                    raw_type: shared_arr.dtype.raw_descr.clone(),
                    logical_type: lt.clone(),
                    explicit_ts: ts,
                    nullable: true,
                    len: row_count,
                    backing: BackingColumn::Numpy2DCol {
                        array: shared_arr.clone(),
                        col_idx: blk_row,
                        transposed_block: true,
                    },
                },
            ));
        }
    }
    Some(out)
}

fn resolve_block_locations(placement: &VmVal, max_cols: usize) -> Vec<usize> {
    match placement {
        VmVal::Slice { start, stop, step } => {
            let s = start.unwrap_or(0).max(0) as usize;
            let e = stop.unwrap_or(max_cols as i64).max(0) as usize;
            let st = step.unwrap_or(1);
            if st <= 0 {
                return Vec::new();
            }
            (s..e.min(max_cols)).step_by(st as usize).collect()
        }
        VmVal::Int(idx) if *idx >= 0 => vec![*idx as usize],
        VmVal::NumpyArray(rc) => {
            let arr = rc.borrow();
            let col = arr.slice_1d(0, arr.total_elems());
            extract_usize_vec_from_col(&col)
        }
        VmVal::List(_) | VmVal::Tuple(_) => placement
            .as_tuple_or_list_vec()
            .unwrap_or_default()
            .iter()
            .filter_map(|v| v.as_i64().filter(|&i| i >= 0).map(|i| i as usize))
            .collect(),
        VmVal::Object(rc) => {
            // `BlockPlacement` wrapper object
            let obj = rc.borrow();
            if let Some(first) = obj.args.first() {
                return resolve_block_locations(first, max_cols);
            }
            if let Some(st) = &obj.state {
                return resolve_block_locations(st, max_cols);
            }
            Vec::new()
        }
        _ => Vec::new(),
    }
}

fn extract_usize_vec_from_col(col: &ColumnData) -> Vec<usize> {
    let mut out = Vec::with_capacity(col.len());
    for i in 0..col.len() {
        match col.cell_at(i) {
            qpeek_core::CellRef::Int64(v) if v >= 0 => out.push(v as usize),
            qpeek_core::CellRef::UInt64(v) => out.push(v as usize),
            _ => {}
        }
    }
    out
}

/// Resolves any Pandas `Index` (`Index`, `RangeIndex`, `DatetimeIndex`, `CategoricalIndex`, `MultiIndex`).
/// Only materializes `labels_if_small` when `need_labels == true` (i.e. DataFrame columns axis),
/// avoiding millions of discarded label `String`s across row indices in multi-thousand-table dicts!
fn resolve_pandas_index(
    val: &VmVal,
    need_labels: bool,
    ctx: &mut BuildContext,
) -> Option<ResolvedIndex> {
    match val {
        VmVal::Object(rc) => {
            let ptr = rc_ptr_addr(rc);
            if !need_labels {
                if let Some(cached) = ctx.row_index_cache.get(&ptr) {
                    return Some(cached.clone());
                }
            }
            let obj = rc.borrow().clone();
            let resolved = resolve_pandas_index_from_obj(&obj, need_labels, ctx)?;
            if !need_labels {
                ctx.row_index_cache.insert(ptr, resolved.clone());
            }
            Some(resolved)
        }
        VmVal::NumpyArray(_) | VmVal::List(_) | VmVal::Tuple(_) => {
            let col = resolve_1d_column(val, "index", ctx)?;
            let len = col.len;
            let labels = (need_labels && len <= 4096)
                .then(|| Arc::from(materialize_labels(&col.backing, len, col.explicit_ts)));
            Some(ResolvedIndex {
                cols: vec![col],
                is_trivial_range: false,
                labels_if_small: labels,
                len,
            })
        }
        _ => None,
    }
}

fn resolve_pandas_index_from_obj(
    obj: &PyObjectInstance,
    need_labels: bool,
    ctx: &mut BuildContext,
) -> Option<ResolvedIndex> {
    let cls = obj.class_name.as_str();

    // `_new_Index(cls, state_dict)`
    if cls == "_new_Index" || cls.ends_with("._new_Index") {
        let target_cls = match obj.args.first() {
            Some(VmVal::Global { name, .. }) => name.as_str(),
            _ => "Index",
        };
        let state = obj.args.get(1).or(obj.state.as_ref())?;
        return resolve_index_by_class_and_state(target_cls, state, need_labels, ctx);
    }

    if cls == "_new_MultiIndex" || cls.contains("MultiIndex") {
        let state = obj.state.as_ref().or_else(|| obj.args.last())?;
        return resolve_multi_index(state, ctx);
    }

    if cls.contains("Index") {
        if let Some(st) = obj.state.as_ref() {
            return resolve_index_by_class_and_state(cls, st, need_labels, ctx);
        }
        if let Some(first_arg) = obj.args.first() {
            return resolve_index_by_class_and_state(cls, first_arg, need_labels, ctx);
        }
    }

    None
}

fn resolve_index_by_class_and_state(
    cls_name: &str,
    state: &VmVal,
    need_labels: bool,
    ctx: &mut BuildContext,
) -> Option<ResolvedIndex> {
    if cls_name.contains("MultiIndex") {
        return resolve_multi_index(state, ctx);
    }

    let idx_name_opt = state
        .dict_get_str("name")
        .and_then(|v| value_to_label(&v))
        .filter(|s| !s.is_empty());

    // 1. `RangeIndex`
    if cls_name.contains("RangeIndex") {
        let (start, stop, step) = if let Some(VmVal::Range { start, stop, step }) =
            state.dict_get_str("_range")
        {
            (start, stop, step)
        } else {
            let s = state
                .dict_get_str("start")
                .or_else(|| state.dict_get_str("_start"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let e = state
                .dict_get_str("stop")
                .or_else(|| state.dict_get_str("_stop"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let st = state
                .dict_get_str("step")
                .or_else(|| state.dict_get_str("_step"))
                .and_then(|v| v.as_i64())
                .unwrap_or(1);
            (s, e, st)
        };

        let len = compute_range_len(start, stop, step);
        let is_trivial_range = idx_name_opt.is_none() && start == 0 && step == 1;
        let col_name = idx_name_opt.unwrap_or_else(|| "index".to_string());
        let backing = BackingColumn::Range { start, step, len };
        let labels = (need_labels && len <= 4096)
            .then(|| Arc::from(materialize_labels(&backing, len, None)));

        return Some(ResolvedIndex {
            cols: vec![ResolvedCol {
                name: col_name,
                raw_type: format!("RangeIndex(start={start}, stop={stop}, step={step})"),
                logical_type: LogicalType::Int64,
                explicit_ts: None,
                nullable: false,
                len,
                backing,
            }],
            is_trivial_range,
            labels_if_small: labels,
            len,
        });
    }

    // 2. General `Index` / `DatetimeIndex` / `CategoricalIndex`
    let data_val = state
        .dict_get_str("data")
        .or_else(|| state.dict_get_str("_data"))
        .unwrap_or_else(|| state.clone());

    let col_name = idx_name_opt.unwrap_or_else(|| "index".to_string());
    let mut col = resolve_1d_column(&data_val, &col_name, ctx)?;

    // If `DatetimeIndex` carries explicit `tz` or was raw int64 nanos in Pandas 1.x
    if cls_name.contains("DatetimeIndex") {
        let tz_str = state.dict_get_str("tz").and_then(|v| describe_tz(&v));
        if tz_str.is_some() {
            col.explicit_ts = Some(match col.explicit_ts {
                Some(TimestampEncoding::CivilSec | TimestampEncoding::EpochSec) => {
                    TimestampEncoding::EpochSec
                }
                Some(TimestampEncoding::CivilMillis | TimestampEncoding::EpochMillis) => {
                    TimestampEncoding::EpochMillis
                }
                Some(TimestampEncoding::CivilMicros | TimestampEncoding::EpochMicros) => {
                    TimestampEncoding::EpochMicros
                }
                _ => TimestampEncoding::EpochNanos,
            });
        } else if col.explicit_ts.is_none() {
            col.explicit_ts = Some(TimestampEncoding::CivilNanos);
        }
        if tz_str.is_some()
            || !matches!(col.logical_type, LogicalType::TimestampNs { tz: Some(_) })
        {
            col.logical_type = LogicalType::TimestampNs { tz: tz_str };
        }
    }

    let len = col.len;
    let labels = (need_labels && len <= 4096)
        .then(|| Arc::from(materialize_labels(&col.backing, len, col.explicit_ts)));
    Some(ResolvedIndex {
        cols: vec![col],
        is_trivial_range: false,
        labels_if_small: labels,
        len,
    })
}

fn resolve_multi_index(state: &VmVal, ctx: &mut BuildContext) -> Option<ResolvedIndex> {
    let (levels_val, codes_val, names_val) = if let Some(seq) = state.as_tuple_or_list_vec() {
        if seq.len() < 2 {
            return None;
        }
        (seq[0].clone(), seq[1].clone(), seq.get(3).or_else(|| seq.get(2)).cloned())
    } else {
        let lv = state.dict_get_str("levels")?;
        let cd = state
            .dict_get_str("codes")
            .or_else(|| state.dict_get_str("labels"))?;
        let nm = state.dict_get_str("names");
        (lv, cd, nm)
    };

    let levels_list = levels_val.as_tuple_or_list_vec()?;
    let codes_list = codes_val.as_tuple_or_list_vec()?;
    let names_list = names_val
        .and_then(|v| v.as_tuple_or_list_vec())
        .unwrap_or_default();

    let n_levels = levels_list.len().min(codes_list.len());
    if n_levels == 0 {
        return None;
    }

    let mut cols = Vec::with_capacity(n_levels);
    let mut total_rows = 0usize;

    for lvl in 0..n_levels {
        let lvl_idx = resolve_pandas_index(&levels_list[lvl], false, ctx)?;
        let lvl_col = lvl_idx.cols.first()?;
        let categories = Arc::new(materialize_labels(
            &lvl_col.backing,
            lvl_col.len,
            lvl_col.explicit_ts,
        ));

        let VmVal::NumpyArray(codes_rc) = &codes_list[lvl] else {
            return None;
        };
        let codes_arr = ctx.intern_numpy(codes_rc);
        total_rows = codes_arr.total_elems();

        let name = names_list
            .get(lvl)
            .and_then(value_to_label)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("level_{lvl}"));

        cols.push(ResolvedCol {
            name,
            raw_type: format!("MultiIndex[L{lvl}] ({})", lvl_col.raw_type),
            logical_type: LogicalType::Utf8,
            explicit_ts: None,
            nullable: true,
            len: total_rows,
            backing: BackingColumn::Categorical {
                codes: codes_arr,
                categories,
            },
        });
    }

    Some(ResolvedIndex {
        cols,
        is_trivial_range: false,
        labels_if_small: None,
        len: total_rows,
    })
}

fn compute_range_len(start: i64, stop: i64, step: i64) -> usize {
    if step == 0 {
        return 0;
    }
    if step > 0 {
        if start >= stop {
            0
        } else {
            ((stop - start - 1) / step + 1) as usize
        }
    } else if start <= stop {
        0
    } else {
        ((start - stop - 1) / (-step) + 1) as usize
    }
}

fn materialize_labels(
    backing: &BackingColumn,
    len: usize,
    explicit_ts: Option<TimestampEncoding>,
) -> Vec<String> {
    let col = backing.slice(0, len);
    let mut out = Vec::with_capacity(col.len());
    for i in 0..col.len() {
        let s = match col.cell_at(i) {
            qpeek_core::CellRef::Null => "Null".to_string(),
            qpeek_core::CellRef::Bool(b) => b.to_string(),
            qpeek_core::CellRef::Int64(v) => {
                if let Some(enc) = explicit_ts {
                    qpeek_core::format_timestamp_i64(v, enc, qpeek_core::DisplayTimezone::UtcPlus8)
                } else {
                    v.to_string()
                }
            }
            qpeek_core::CellRef::UInt64(v) => v.to_string(),
            qpeek_core::CellRef::Float64(v) => format_f64_value(v, false).0,
            qpeek_core::CellRef::Float32(v) => v.to_string(),
            qpeek_core::CellRef::Str(s) => s.to_string(),
            qpeek_core::CellRef::Bytes(b) => decode_bytes_utf8_or_gbk(b).into_owned(),
        };
        out.push(s);
    }
    out
}

/// Resolves a 1D column from `NumpyArray`, Pandas `ExtensionArray`, PyArrow `Array`/`ChunkedArray`, or Python `list`.
fn resolve_1d_column(val: &VmVal, name: &str, ctx: &mut BuildContext) -> Option<ResolvedCol> {
    match val {
        VmVal::NumpyArray(rc) => {
            let needs_flatten = {
                let b = rc.borrow();
                b.shape.len() == 2 && (b.shape[0] == 1 || b.shape[1] == 1)
            };
            let arr = if needs_flatten {
                let mut cloned = rc.borrow().clone();
                let n = cloned.shape[0] * cloned.shape[1];
                cloned.shape = vec![n];
                Arc::new(cloned)
            } else {
                ctx.intern_numpy(rc)
            };
            let len = arr.total_elems();
            let (lt, ts) = arr.dtype.kind.to_logical_and_ts();
            let nullable = matches!(
                arr.dtype.kind,
                NumpyScalarKind::Object | NumpyScalarKind::Datetime64(_)
            );
            let raw_type = arr.dtype.raw_descr.clone();
            Some(ResolvedCol {
                name: name.to_string(),
                raw_type,
                logical_type: lt,
                explicit_ts: ts,
                nullable,
                len,
                backing: BackingColumn::Numpy1D { array: arr },
            })
        }
        VmVal::Object(rc) => {
            let obj = rc.borrow().clone();
            resolve_1d_extension_or_array_obj(&obj, name, ctx)
        }
        VmVal::List(_) | VmVal::Tuple(_) => {
            let items = val.as_tuple_or_list_vec()?;
            let len = items.len();
            let mut values = Vec::with_capacity(len);
            let mut validity = vec![true; len];
            let mut any_null = false;
            for (i, item) in items.iter().enumerate() {
                if matches!(item, VmVal::None) {
                    any_null = true;
                    validity[i] = false;
                    values.push(String::new());
                } else {
                    values.push(describe_scalar_vm(item).1);
                }
            }
            Some(ResolvedCol {
                name: name.to_string(),
                raw_type: "list".to_string(),
                logical_type: LogicalType::Utf8,
                explicit_ts: None,
                nullable: any_null,
                len,
                backing: BackingColumn::Materialized(Arc::new(ColumnData::Strings {
                    values,
                    validity: any_null.then_some(validity),
                })),
            })
        }
        _ => None,
    }
}

fn resolve_1d_extension_or_array_obj(
    obj: &PyObjectInstance,
    name: &str,
    ctx: &mut BuildContext,
) -> Option<ResolvedCol> {
    let cls = obj.class_name.as_str();
    let module = obj.module.as_str();

    // 1. `DatetimeArray` / `TimedeltaArray`
    if cls.contains("DatetimeArray") || cls.contains("TimedeltaArray") {
        let nd_val = extract_ndarray_from_ext_obj(obj)?;
        let VmVal::NumpyArray(arr_rc) = nd_val else {
            return None;
        };
        let mut arr = arr_rc.borrow().clone();
        if arr.shape.len() == 2 && (arr.shape[0] == 1 || arr.shape[1] == 1) {
            arr.shape = vec![arr.shape[0] * arr.shape[1]];
        }
        let mut tz_opt = None;
        if cls.contains("DatetimeArray") {
            let (enc, tz) =
                extract_datetime_tz_and_reso(obj).unwrap_or((TimestampEncoding::CivilNanos, None));
            arr.dtype.kind = NumpyScalarKind::Datetime64(enc);
            tz_opt = tz;
        } else {
            arr.dtype.kind = NumpyScalarKind::Timedelta64;
        }
        let len = arr.total_elems();
        let ( mut lt, ts) = arr.dtype.kind.to_logical_and_ts();
        if let LogicalType::TimestampNs { tz } = &mut lt {
            *tz = tz_opt.clone();
        }
        let raw_type = match tz_opt {
            Some(t) => format!("{}[{t}]", cls),
            None => cls.to_string(),
        };
        return Some(ResolvedCol {
            name: name.to_string(),
            raw_type,
            logical_type: lt,
            explicit_ts: ts,
            nullable: true,
            len,
            backing: BackingColumn::Numpy1D {
                array: Arc::new(arr),
            },
        });
    }

    // 2. `Categorical` (`_codes` + `_categories` / `_dtype`)
    if cls.contains("Categorical") {
        let state = obj.state.as_ref();
        let codes_val = state
            .and_then(|s| s.dict_get_str("_codes").or_else(|| s.dict_get_str("codes")))
            .or_else(|| {
                state
                    .and_then(VmVal::as_tuple_or_list_vec)
                    .and_then(|v| v.first().cloned())
            })
            .or_else(|| obj.args.first().cloned())?;

        let cats_val = state
            .and_then(|s| {
                s.dict_get_str("_categories")
                    .or_else(|| s.dict_get_str("categories"))
                    .or_else(|| {
                        s.dict_get_str("_dtype")
                            .and_then(|dt| dt.dict_get_str("categories").or_else(|| dt.dict_get_str("_categories")))
                    })
            })
            .or_else(|| {
                obj.args.get(1).and_then(|dt| {
                    dt.dict_get_str("categories")
                        .or_else(|| dt.dict_get_str("_categories"))
                        .or_else(|| {
                            if let VmVal::Object(dt_rc) = dt {
                                dt_rc.borrow().args.first().cloned()
                            } else {
                                None
                            }
                        })
                        .or_else(|| Some(dt.clone()))
                })
            })?;

        let VmVal::NumpyArray(codes_rc) = codes_val else {
            return None;
        };
        let codes_arr = ctx.intern_numpy(&codes_rc);
        let len = codes_arr.total_elems();

        let cats_idx = resolve_pandas_index(&cats_val, false, ctx)?;
        let cats_col = cats_idx.cols.first()?;
        let categories = Arc::new(materialize_labels(
            &cats_col.backing,
            cats_col.len,
            cats_col.explicit_ts,
        ));

        return Some(ResolvedCol {
            name: name.to_string(),
            raw_type: format!("category ({} levels)", categories.len()),
            logical_type: LogicalType::Utf8,
            explicit_ts: None,
            nullable: true,
            len,
            backing: BackingColumn::Categorical {
                codes: codes_arr,
                categories,
            },
        });
    }

    // 3. Pandas `StringArray` / `ArrowStringArray` / `ArrowStringArrayNumpySemantics` / `ArrowExtensionArray`
    //    AND direct `pyarrow` `Array` / `ChunkedArray`!
    if cls.contains("Arrow") || module.starts_with("pyarrow") {
        if let Some(mut col) = decode_pyarrow_backed_object(obj, name) {
            if cls.contains("String") {
                col.raw_type = "string[pyarrow]".to_string();
            }
            return Some(col);
        }
    }

    if cls.contains("StringArray") {
        // Object-ndarray backed `StringArray` (`StringDtype("python")` in Pandas 1.x ~ 3.0)
        if let Some(nd_val) = extract_ndarray_from_ext_obj(obj) {
            if let Some(mut col) = resolve_1d_column(&nd_val, name, ctx) {
                col.raw_type = "string[python]".to_string();
                col.nullable = true;
                return Some(col);
            }
        }
    }

    // 4. Pandas Nullable Masked Arrays (`IntegerArray`, `FloatingArray`, `BooleanArray`, etc.)
    if let Some((data_val, mask_val)) = extract_masked_array_parts(obj) {
        let mut inner = resolve_1d_column(&data_val, name, ctx)?;
        if let VmVal::NumpyArray(mask_rc) = mask_val {
            inner.raw_type = format!("{} (nullable)", cls);
            inner.nullable = true;
            inner.backing = BackingColumn::Masked {
                data: Box::new(inner.backing),
                mask: ctx.intern_numpy(&mask_rc),
            };
            return Some(inner);
        }
    }

    // 5. Generic wrapper around `_ndarray` / `_data`
    if let Some(nd_val) = extract_ndarray_from_ext_obj(obj) {
        return resolve_1d_column(&nd_val, name, ctx);
    }

    None
}

fn extract_ndarray_from_ext_obj(obj: &PyObjectInstance) -> Option<VmVal> {
    if let Some(st) = &obj.state {
        if let Some(nd) = st
            .dict_get_str("_ndarray")
            .or_else(|| st.dict_get_str("_data"))
            .or_else(|| st.dict_get_str("data"))
        {
            return Some(nd);
        }
        if let Some(seq) = st.as_tuple_or_list_vec() {
            if let Some(first) = seq.first() {
                if matches!(first, VmVal::NumpyArray(_)) {
                    return Some(first.clone());
                }
            }
        }
    }
    obj.args
        .iter()
        .find(|a| matches!(a, VmVal::NumpyArray(_)))
        .cloned()
}

fn extract_masked_array_parts(obj: &PyObjectInstance) -> Option<(VmVal, VmVal)> {
    if let Some(st) = &obj.state {
        if let (Some(d), Some(m)) = (st.dict_get_str("_data"), st.dict_get_str("_mask")) {
            return Some((d, m));
        }
        if let Some(seq) = st.as_tuple_or_list_vec() {
            if seq.len() >= 2
                && matches!(seq[0], VmVal::NumpyArray(_))
                && matches!(seq[1], VmVal::NumpyArray(_))
            {
                return Some((seq[0].clone(), seq[1].clone()));
            }
        }
    }
    if obj.args.len() >= 2
        && matches!(obj.args[0], VmVal::NumpyArray(_))
        && matches!(obj.args[1], VmVal::NumpyArray(_))
    {
        return Some((obj.args[0].clone(), obj.args[1].clone()));
    }
    None
}

fn extract_datetime_tz_and_reso(obj: &PyObjectInstance) -> Option<(TimestampEncoding, Option<String>)> {
    let dt_val = obj
        .state
        .as_ref()
        .and_then(|s| s.dict_get_str("_dtype").or_else(|| s.dict_get_str("dtype")))
        .or_else(|| {
            obj.state
                .as_ref()
                .and_then(VmVal::as_tuple_or_list_vec)
                .and_then(|v| v.get(1).cloned())
        })
        .or_else(|| obj.args.get(1).cloned())?;

    match dt_val {
        VmVal::NumpyDtype(rc) => {
            if let NumpyScalarKind::Datetime64(enc) = rc.borrow().kind {
                return Some((enc, None));
            }
            None
        }
        VmVal::Object(dt_rc) => {
            let dt_obj = dt_rc.borrow();
            // `DatetimeTZDtype`: state or args has `(unit, tz)` e.g. `("ns", ZoneInfo("Asia/Shanghai"))`
            let unit_str = dt_obj
                .state
                .as_ref()
                .and_then(|s| s.dict_get_str("unit").or_else(|| s.dict_get_str("_unit")))
                .or_else(|| {
                    dt_obj
                        .state
                        .as_ref()
                        .and_then(VmVal::as_tuple_or_list_vec)
                        .and_then(|v| v.first().cloned())
                })
                .or_else(|| dt_obj.args.first().cloned());

            let tz_val = dt_obj
                .state
                .as_ref()
                .and_then(|s| s.dict_get_str("tz").or_else(|| s.dict_get_str("_tz")))
                .or_else(|| {
                    dt_obj
                        .state
                        .as_ref()
                        .and_then(VmVal::as_tuple_or_list_vec)
                        .and_then(|v| v.get(1).cloned())
                })
                .or_else(|| dt_obj.args.get(1).cloned());

            let tz = tz_val.and_then(|v| describe_tz(&v));
            let enc = match (tz.is_some(), unit_str.as_ref().and_then(VmVal::as_str)) {
                (true, Some("s")) => TimestampEncoding::EpochSec,
                (true, Some("ms")) => TimestampEncoding::EpochMillis,
                (true, Some("us")) => TimestampEncoding::EpochMicros,
                (true, _) => TimestampEncoding::EpochNanos,
                (false, Some("s")) => TimestampEncoding::CivilSec,
                (false, Some("ms")) => TimestampEncoding::CivilMillis,
                (false, Some("us")) => TimestampEncoding::CivilMicros,
                (false, _) => TimestampEncoding::CivilNanos,
            };
            Some((enc, tz))
        }
        _ => None,
    }
}

fn describe_tz(val: &VmVal) -> Option<String> {
    match val {
        VmVal::None => None,
        VmVal::String(s) => Some(s.to_string()),
        VmVal::Object(rc) => {
            let o = rc.borrow();
            if let Some(first) = o.args.first().and_then(VmVal::as_str) {
                return Some(first.to_string());
            }
            Some(o.class_name.clone())
        }
        _ => None,
    }
}

/// Decodes Pandas `ArrowExtensionArray` / `ArrowStringArray` / PyArrow `ChunkedArray` / `Array`.
/// Supports BOTH:
/// 1. Embedded Arrow IPC stream/file bytes (`0xFFFFFFFF` continuation or `ARROW1` magic)
/// 2. PyArrow `_restore_array` raw buffer tuples `(length, null_count, [bitmap, offsets/views, data])`!
fn decode_pyarrow_backed_object(obj: &PyObjectInstance, name: &str) -> Option<ResolvedCol> {
    // Unwrap `ArrowExtensionArray` / `ArrowStringArray` -> inner `_pa_array` / `_data` / `args[0]`
    if obj.module.starts_with("pandas") {
        let inner = obj
            .state
            .as_ref()
            .and_then(|s| s.dict_get_str("_pa_array").or_else(|| s.dict_get_str("_data")))
            .or_else(|| obj.args.first().cloned())?;
        return decode_pyarrow_vm_val(&inner, name);
    }

    decode_pyarrow_instance(obj, name)
}

fn decode_pyarrow_vm_val(val: &VmVal, name: &str) -> Option<ResolvedCol> {
    match val {
        VmVal::Object(rc) => decode_pyarrow_instance(&rc.borrow(), name),
        VmVal::Bytes(b) => decode_arrow_ipc_bytes(b, name),
        VmVal::FileBytes(r) => r
            .read_all_unlocked()
            .ok()
            .and_then(|b| decode_arrow_ipc_bytes(&b, name)),
        VmVal::List(_) | VmVal::Tuple(_) => {
            // List of PyArrow `Array` chunks!
            let chunks = val.as_tuple_or_list_vec()?;
            concat_pyarrow_chunks(&chunks, name)
        }
        _ => None,
    }
}

fn decode_pyarrow_instance(obj: &PyObjectInstance, name: &str) -> Option<ResolvedCol> {
    // 1. Check if any `Bytes` arg in `obj.args` is a valid Arrow IPC stream/file!
    for arg in &obj.args {
        if let VmVal::Bytes(b) = arg {
            if let Some(col) = decode_arrow_ipc_bytes(b, name) {
                return Some(col);
            }
        } else if let VmVal::FileBytes(r) = arg {
            if let Ok(b) = r.read_all_unlocked() {
                if let Some(col) = decode_arrow_ipc_bytes(&b, name) {
                    return Some(col);
                }
            }
        }
    }

    // 2. `chunked_array([chunk0, chunk1, ...])` or `_restore_chunked_array`
    if obj.class_name.contains("chunked") || obj.class_name.contains("Chunked") {
        if let Some(first) = obj.args.first() {
            if let Some(chunks) = first.as_tuple_or_list_vec() {
                return concat_pyarrow_chunks(&chunks, name);
            }
        }
    }

    // 3. PyArrow `_restore_array(data_tuple, type_obj)` raw buffer layout
    //    `data_tuple` typically has `(..., length, null_count, buffers_list, ...)`
    if let Some(data_tuple) = obj.args.first().and_then(VmVal::as_tuple_or_list_vec) {
        if let Some(col) = decode_pyarrow_raw_buffer_tuple(&data_tuple, obj.args.get(1), name) {
            return Some(col);
        }
    }

    None
}

fn concat_pyarrow_chunks(chunks: &[VmVal], name: &str) -> Option<ResolvedCol> {
    if chunks.is_empty() {
        return Some(ResolvedCol {
            name: name.to_string(),
            raw_type: "arrow[empty]".to_string(),
            logical_type: LogicalType::Utf8,
            explicit_ts: None,
            nullable: true,
            len: 0,
            backing: BackingColumn::Materialized(Arc::new(ColumnData::Nulls(0))),
        });
    }
    let first = decode_pyarrow_vm_val(&chunks[0], name)?;
    if chunks.len() == 1 {
        return Some(first);
    }

    let mut all_vals = Vec::new();
    let mut all_valid = Vec::new();
    let mut any_null = false;

    for ch in chunks {
        let c = decode_pyarrow_vm_val(ch, name)?;
        let data = c.backing.slice(0, c.len);
        for i in 0..data.len() {
            match data.cell_at(i) {
                qpeek_core::CellRef::Null => {
                    any_null = true;
                    all_valid.push(false);
                    all_vals.push(String::new());
                }
                qpeek_core::CellRef::Str(s) => {
                    all_valid.push(true);
                    all_vals.push(s.to_string());
                }
                other => {
                    all_valid.push(true);
                    all_vals.push(format!("{other:?}"));
                }
            }
        }
    }

    let len = all_vals.len();
    Some(ResolvedCol {
        name: name.to_string(),
        raw_type: first.raw_type,
        logical_type: LogicalType::Utf8,
        explicit_ts: None,
        nullable: true,
        len,
        backing: BackingColumn::Materialized(Arc::new(ColumnData::Strings {
            values: all_vals,
            validity: any_null.then_some(all_valid),
        })),
    })
}

fn decode_arrow_ipc_bytes(bytes: &[u8], name: &str) -> Option<ResolvedCol> {
    if bytes.len() < 8 {
        return None;
    }
    let batches: Vec<RecordBatch> = if bytes.starts_with(b"ARROW1") {
        let reader = IpcFileReader::try_new(Cursor::new(bytes), None).ok()?;
        reader.filter_map(Result::ok).collect()
    } else if bytes.starts_with(&[0xFF, 0xFF, 0xFF, 0xFF]) {
        let reader = IpcStreamReader::try_new(Cursor::new(bytes), None).ok()?;
        reader.filter_map(Result::ok).collect()
    } else {
        return None;
    };

    if batches.is_empty() || batches[0].num_columns() == 0 {
        return None;
    }
    let dt = batches[0].schema().field(0).data_type().clone();
    let mut vals = Vec::new();
    let mut valid = Vec::new();
    let mut any_null = false;

    for b in &batches {
        let arr = b.column(0);
        for i in 0..arr.len() {
            if arr.is_null(i) {
                any_null = true;
                valid.push(false);
                vals.push(String::new());
            } else {
                valid.push(true);
                vals.push(arrow_scalar_to_string(arr.as_ref(), i));
            }
        }
    }

    let len = vals.len();
    Some(ResolvedCol {
        name: name.to_string(),
        raw_type: format!("{dt}[pyarrow]"),
        logical_type: LogicalType::Utf8,
        explicit_ts: None,
        nullable: true,
        len,
        backing: BackingColumn::Materialized(Arc::new(ColumnData::Strings {
            values: vals,
            validity: any_null.then_some(valid),
        })),
    })
}

fn arrow_scalar_to_string(arr: &dyn Array, idx: usize) -> String {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float64Type, Int64Type};
    use arrow_schema::DataType;

    match arr.data_type() {
        DataType::Utf8 => arr.as_string::<i32>().value(idx).to_string(),
        DataType::LargeUtf8 => arr.as_string::<i64>().value(idx).to_string(),
        DataType::Utf8View => arr.as_string_view().value(idx).to_string(),
        DataType::Int64 => arr.as_primitive::<Int64Type>().value(idx).to_string(),
        DataType::Float64 => format_f64_value(arr.as_primitive::<Float64Type>().value(idx), false).0,
        other => format!("<{other}>"),
    }
}

/// Decodes PyArrow `_restore_array` buffer tuples `(..., length, null_count, [bitmap, offsets, data], ...)`.
fn decode_pyarrow_raw_buffer_tuple(
    tuple: &[VmVal],
    type_hint: Option<&VmVal>,
    name: &str,
) -> Option<ResolvedCol> {
    // Find `(length: Int, null_count: Int, buffers: List/Tuple)` inside `tuple`
    let mut found: Option<(usize, usize, Vec<Option<Arc<Vec<u8>>>>)> = None;
    for win_start in 0..tuple.len().saturating_sub(2) {
        if let (Some(len_i), Some(nc_i), Some(bufs_seq)) = (
            tuple[win_start].as_i64(),
            tuple[win_start + 1].as_i64(),
            tuple[win_start + 2].as_tuple_or_list_vec(),
        ) {
            if len_i >= 0 && nc_i >= 0 {
                let bufs: Vec<Option<Arc<Vec<u8>>>> = bufs_seq
                    .iter()
                    .map(|b| extract_buffer_bytes(b))
                    .collect();
                found = Some((len_i as usize, nc_i as usize, bufs));
                break;
            }
        }
    }

    let (len, null_count, bufs) = found?;
    let validity = if null_count > 0 {
        bufs.first()
            .and_then(|opt| opt.as_ref())
            .map(|bm| unpack_arrow_validity_bitmap(bm, len))
    } else {
        None
    };

    let type_desc = type_hint
        .map(|t| describe_scalar_vm(t).1.to_ascii_lowercase())
        .unwrap_or_default();

    // 3 buffers = Arrow variable-size binary / string (`[bitmap, i32_or_i64_offsets, utf8_bytes]`)
    // OR `string_view` (`[bitmap, 16B_views, variadic_buf_0, ...]`)!
    if bufs.len() >= 3 {
        if type_desc.contains("view")
            || bufs[1]
                .as_ref()
                .is_some_and(|b| len > 0 && b.len() == len * 16 && bufs[2].is_some())
        {
            if let Some(views_buf) = bufs[1].as_ref() {
                if views_buf.len() >= len * 16 {
                    let data_bufs: Vec<&[u8]> = bufs[2..]
                        .iter()
                        .filter_map(|b| b.as_deref().map(Vec::as_slice))
                        .collect();
                    let values = decode_arrow_string_views(views_buf, &data_bufs, len, validity.as_deref());
                    return Some(ResolvedCol {
                        name: name.to_string(),
                        raw_type: "string_view[pyarrow]".to_string(),
                        logical_type: LogicalType::Utf8,
                        explicit_ts: None,
                        nullable: true,
                        len,
                        backing: BackingColumn::Materialized(Arc::new(ColumnData::Strings {
                            values,
                            validity,
                        })),
                    });
                }
            }
        }

        let offsets_buf = bufs[1].as_ref()?;
        let data_buf = bufs[2].as_deref().map_or(&[][..], Vec::as_slice);
        let mut values = Vec::with_capacity(len);

        if offsets_buf.len() >= (len + 1) * 8
            && (type_desc.contains("large") || offsets_buf.len() != (len + 1) * 4)
        {
            // LargeUtf8 (`i64` offsets)
            for i in 0..len {
                let s_off =
                    i64::from_le_bytes(offsets_buf[i * 8..i * 8 + 8].try_into().unwrap()).max(0)
                        as usize;
                let e_off = i64::from_le_bytes(
                    offsets_buf[(i + 1) * 8..(i + 1) * 8 + 8].try_into().unwrap(),
                )
                .max(0) as usize;
                let slice = data_buf.get(s_off..e_off).unwrap_or(&[]);
                values.push(String::from_utf8_lossy(slice).into_owned());
            }
        } else if offsets_buf.len() >= (len + 1) * 4 {
            // Utf8 (`i32` offsets)
            for i in 0..len {
                let s_off =
                    i32::from_le_bytes(offsets_buf[i * 4..i * 4 + 4].try_into().unwrap()).max(0)
                        as usize;
                let e_off = i32::from_le_bytes(
                    offsets_buf[(i + 1) * 4..(i + 1) * 4 + 4].try_into().unwrap(),
                )
                .max(0) as usize;
                let slice = data_buf.get(s_off..e_off).unwrap_or(&[]);
                values.push(String::from_utf8_lossy(slice).into_owned());
            }
        } else {
            return None;
        }

        return Some(ResolvedCol {
            name: name.to_string(),
            raw_type: "string[pyarrow]".to_string(),
            logical_type: LogicalType::Utf8,
            explicit_ts: None,
            nullable: true,
            len,
            backing: BackingColumn::Materialized(Arc::new(ColumnData::Strings {
                values,
                validity,
            })),
        });
    }

    // 2 buffers = Primitive `[bitmap, values_bytes]`
    if bufs.len() == 2 {
        let val_buf = bufs[1].as_ref()?;
        if type_desc.contains("float") || type_desc.contains("double") {
            if val_buf.len() >= len * 8 {
                let values = (0..len)
                    .map(|i| f64::from_le_bytes(val_buf[i * 8..i * 8 + 8].try_into().unwrap()))
                    .collect();
                return Some(ResolvedCol {
                    name: name.to_string(),
                    raw_type: "double[pyarrow]".to_string(),
                    logical_type: LogicalType::Float64,
                    explicit_ts: None,
                    nullable: true,
                    len,
                    backing: BackingColumn::Materialized(Arc::new(ColumnData::Float64 {
                        values,
                        validity,
                    })),
                });
            }
        } else if val_buf.len() >= len * 8 {
            let values = (0..len)
                .map(|i| i64::from_le_bytes(val_buf[i * 8..i * 8 + 8].try_into().unwrap()))
                .collect();
            return Some(ResolvedCol {
                name: name.to_string(),
                raw_type: "int64[pyarrow]".to_string(),
                logical_type: LogicalType::Int64,
                explicit_ts: None,
                nullable: true,
                len,
                backing: BackingColumn::Materialized(Arc::new(ColumnData::Int64 {
                    values,
                    validity,
                })),
            });
        }
    }

    None
}

fn extract_buffer_bytes(val: &VmVal) -> Option<Arc<Vec<u8>>> {
    match val {
        VmVal::None => None,
        VmVal::Bytes(b) => Some(b.clone()),
        VmVal::FileBytes(r) => r.read_all_unlocked().ok().map(Arc::new),
        VmVal::Object(rc) => {
            // `pyarrow.py_buffer(b"...")`
            rc.borrow().args.first().and_then(extract_buffer_bytes)
        }
        _ => None,
    }
}

fn unpack_arrow_validity_bitmap(bitmap: &[u8], len: usize) -> Vec<bool> {
    (0..len)
        .map(|i| {
            let byte = bitmap.get(i / 8).copied().unwrap_or(0);
            ((byte >> (i % 8)) & 1) != 0
        })
        .collect()
}

fn decode_arrow_string_views(
    views_buf: &[u8],
    data_bufs: &[&[u8]],
    len: usize,
    validity: Option<&[bool]>,
) -> Vec<String> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if validity.is_some_and(|v| !v.get(i).copied().unwrap_or(true)) {
            out.push(String::new());
            continue;
        }
        let view = &views_buf[i * 16..(i + 1) * 16];
        let str_len = i32::from_le_bytes(view[0..4].try_into().unwrap()).max(0) as usize;
        if str_len <= 12 {
            out.push(String::from_utf8_lossy(&view[4..4 + str_len]).into_owned());
        } else {
            let buf_idx = i32::from_le_bytes(view[8..12].try_into().unwrap()).max(0) as usize;
            let offset = i32::from_le_bytes(view[12..16].try_into().unwrap()).max(0) as usize;
            let slice = data_bufs
                .get(buf_idx)
                .and_then(|b| b.get(offset..offset + str_len))
                .unwrap_or(&[]);
            out.push(String::from_utf8_lossy(slice).into_owned());
        }
    }
    out
}

/// Converts a Python `dict` into either a `Container` (with nested children + key-value summary table)
/// or a pure key-value `Table`.
fn convert_dict_to_entry(
    name: String,
    kind_label: &str,
    items: &[(VmVal, VmVal)],
    extra_attrs: Vec<KeyValueAttr>,
    depth: usize,
    ctx: &mut BuildContext,
) -> PickleEntry {
    let mut children = Vec::new();
    let mut keys_col = Vec::with_capacity(items.len());
    let mut types_col = Vec::with_capacity(items.len());
    let mut vals_col = Vec::with_capacity(items.len());

    for (i, (k, v)) in items.iter().enumerate() {
        let key_str = value_to_label(k).unwrap_or_else(|| format!("key_{i}"));
        let (v_ty, v_prev) = describe_scalar_vm(v);
        keys_col.push(key_str.clone());
        types_col.push(v_ty.to_string());
        vals_col.push(v_prev);

        if is_compound_tree_candidate(v) {
            let child = convert_vm_to_entry(key_str.clone(), v, depth + 1, ctx);
            children.push((key_str, child));
        }
    }

    let summary_table = Arc::new(build_kv_summary_table(
        kind_label,
        keys_col,
        types_col,
        vals_col,
        extra_attrs,
        ctx,
    ));

    if children.is_empty() {
        PickleEntry::Table {
            name,
            table: summary_table,
            children: Vec::new(),
        }
    } else {
        PickleEntry::Container {
            name,
            kind_label: format!("{kind_label}({})", items.len()),
            children,
            summary_table: Some(summary_table),
        }
    }
}

fn convert_sequence_to_entry(
    name: String,
    seq_kind: &str,
    items: &[VmVal],
    depth: usize,
    ctx: &mut BuildContext,
) -> PickleEntry {
    // 1. Records sequence (`list[dict]` / `tuple[dict]`, e.g. RQAlpha/Qlib `instruments.pk`):
    //    reconstruct directly as a multi-column records table!
    if let Some(records_table) = try_build_records_table(seq_kind, items, ctx) {
        return PickleEntry::Table {
            name,
            table: Arc::new(records_table),
            children: Vec::new(),
        };
    }

    // 2. Check if any item is a nested DataFrame / Series / ndarray / dict
    let has_nested = items.iter().take(64).any(is_compound_tree_candidate);

    if has_nested && items.len() <= 512 {
        let mut children = Vec::new();
        let mut idx_col = Vec::with_capacity(items.len());
        let mut types_col = Vec::with_capacity(items.len());
        let mut vals_col = Vec::with_capacity(items.len());

        for (i, item) in items.iter().enumerate() {
            let item_name = format!("[{i}]");
            let (ty, prev) = describe_scalar_vm(item);
            idx_col.push(item_name.clone());
            types_col.push(ty.to_string());
            vals_col.push(prev);

            if is_compound_tree_candidate(item) {
                let child = convert_vm_to_entry(item_name.clone(), item, depth + 1, ctx);
                children.push((item_name, child));
            }
        }

        let summary = Arc::new(build_kv_summary_table(
            seq_kind,
            idx_col,
            types_col,
            vals_col,
            Vec::new(),
            ctx,
        ));

        return PickleEntry::Container {
            name,
            kind_label: format!("{seq_kind}[{}]", items.len()),
            children,
            summary_table: Some(summary),
        };
    }

    // Primitive 1D sequence -> 1-column table
    let col = resolve_1d_column(&VmVal::Tuple(items.to_vec()), "value", ctx).unwrap_or(ResolvedCol {
        name: "value".to_string(),
        raw_type: seq_kind.to_string(),
        logical_type: LogicalType::Utf8,
        explicit_ts: None,
        nullable: true,
        len: 0,
        backing: BackingColumn::Materialized(Arc::new(ColumnData::Nulls(0))),
    });
    let rows = col.len;
    let table = finalize_pickle_table(
        format!("Python {seq_kind}"),
        rows,
        vec![rows, 1],
        Vec::new(),
        vec![col],
        Vec::new(),
        false,
        Some(ctx),
    );
    PickleEntry::Table {
        name,
        table: Arc::new(table),
        children: Vec::new(),
    }
}

/// Safely degrades any unknown custom Python `class` into its raw field dictionary table
/// (plus expandable child nodes if any field holds a DataFrame/Series/ndarray/dict).
fn degrade_unknown_python_class(
    name: String,
    obj: &PyObjectInstance,
    depth: usize,
    ctx: &mut BuildContext,
) -> PickleEntry {
    let mut pairs: Vec<(VmVal, VmVal)> = obj.dict_items.clone();

    if let Some(st) = &obj.state {
        match st {
            VmVal::Dict(rc) => pairs.extend(rc.borrow().iter().cloned()),
            // Python `(dict_state, slot_state_dict)` tuple used by `@dataclass(slots=True)` / `__slots__`
            VmVal::Tuple(t) => {
                let mut extracted_dict = false;
                for part in t {
                    if let VmVal::Dict(rc) = part {
                        pairs.extend(rc.borrow().iter().cloned());
                        extracted_dict = true;
                    }
                }
                if !extracted_dict {
                    for (i, part) in t.iter().enumerate() {
                        pairs.push((VmVal::string(format!("state[{i}]")), part.clone()));
                    }
                }
            }
            other if !matches!(other, VmVal::None) => {
                pairs.push((VmVal::string("__state__"), other.clone()));
            }
            _ => {}
        }
    }

    for (i, arg) in obj.args.iter().enumerate() {
        pairs.push((VmVal::string(format!("arg[{i}]")), arg.clone()));
    }
    for (k, v) in &obj.kwargs {
        pairs.push((VmVal::string(k.as_str()), v.clone()));
    }

    let full_cls = obj.full_name();
    let attrs = vec![
        KeyValueAttr {
            key: "python_class".to_string(),
            dtype: "class".to_string(),
            value: full_cls.clone(),
        },
        KeyValueAttr {
            key: "fallback_mode".to_string(),
            dtype: "str".to_string(),
            value: "Safe read-only field dictionary".to_string(),
        },
    ];

    convert_dict_to_entry(
        name,
        &format!("class {full_cls}"),
        &pairs,
        attrs,
        depth,
        ctx,
    )
}

fn build_kv_summary_table(
    kind_label: &str,
    keys: Vec<String>,
    types: Vec<String>,
    values: Vec<String>,
    mut attrs: Vec<KeyValueAttr>,
    ctx: &mut BuildContext,
) -> PickleTable {
    let rows = keys.len();
    attrs.insert(
        0,
        KeyValueAttr {
            key: "container_type".to_string(),
            dtype: "str".to_string(),
            value: kind_label.to_string(),
        },
    );

    let cols = vec![
        ResolvedCol {
            name: "field".to_string(),
            raw_type: "str".to_string(),
            logical_type: LogicalType::Utf8,
            explicit_ts: None,
            nullable: false,
            len: rows,
            backing: BackingColumn::Materialized(Arc::new(ColumnData::Strings {
                values: keys,
                validity: None,
            })),
        },
        ResolvedCol {
            name: "type".to_string(),
            raw_type: "str".to_string(),
            logical_type: LogicalType::Utf8,
            explicit_ts: None,
            nullable: false,
            len: rows,
            backing: BackingColumn::Materialized(Arc::new(ColumnData::Strings {
                values: types,
                validity: None,
            })),
        },
        ResolvedCol {
            name: "value".to_string(),
            raw_type: "any".to_string(),
            logical_type: LogicalType::Utf8,
            explicit_ts: None,
            nullable: false,
            len: rows,
            backing: BackingColumn::Materialized(Arc::new(ColumnData::Strings {
                values,
                validity: None,
            })),
        },
    ];

    finalize_pickle_table(
        kind_label.to_string(),
        rows,
        vec![rows, 3],
        Vec::new(),
        cols,
        attrs,
        true,
        Some(ctx),
    )
}

fn scalar_fallback_entry(
    name: String,
    dtype: &str,
    value: String,
    ctx: &mut BuildContext,
) -> PickleEntry {
    let table = build_kv_summary_table(
        dtype,
        vec![name.clone()],
        vec![dtype.to_string()],
        vec![value],
        Vec::new(),
        ctx,
    );
    PickleEntry::Table {
        name,
        table: Arc::new(table),
        children: Vec::new(),
    }
}

fn finalize_pickle_table(
    kind_summary: String,
    row_count: usize,
    raw_shape: Vec<usize>,
    index_cols: Vec<ResolvedCol>,
    data_cols: Vec<ResolvedCol>,
    attributes: Vec<KeyValueAttr>,
    freeze_first_col: bool,
    ctx: Option<&mut BuildContext>,
) -> PickleTable {
    let total_cols = index_cols.len() + data_cols.len();
    let mut schemas = Vec::with_capacity(total_cols);
    let mut backings = Vec::with_capacity(total_cols);
    let mut has_frozen_ts = false;

    for (lvl, col) in index_cols.into_iter().enumerate() {
        let ts = col
            .explicit_ts
            .or_else(|| infer_ts_from_backing(&col.name, &col.backing, row_count));
        if ts.is_some() {
            has_frozen_ts = true;
        }
        let col_idx = schemas.len();
        schemas.push(ColumnSchema {
            index: col_idx,
            name: col.name,
            raw_type: col.raw_type,
            logical_type: col.logical_type,
            role: ColumnRole::Index { level: lvl },
            nullable: col.nullable,
            frozen_by_default: true,
            inferred_timestamp: ts,
            stats: None,
        });
        backings.push(col.backing);
    }

    for col in data_cols {
        let ts = col
            .explicit_ts
            .or_else(|| infer_ts_from_backing(&col.name, &col.backing, row_count));
        let is_first_ts = ts.is_some() && !has_frozen_ts;
        if ts.is_some() {
            has_frozen_ts = true;
        }
        let frozen = is_first_ts || has_symbol_column_hint(&col.name);
        let col_idx = schemas.len();
        schemas.push(ColumnSchema {
            index: col_idx,
            name: col.name,
            raw_type: col.raw_type,
            logical_type: col.logical_type,
            role: ColumnRole::Regular,
            nullable: col.nullable,
            frozen_by_default: frozen,
            inferred_timestamp: ts,
            stats: None,
        });
        backings.push(col.backing);
    }

    if freeze_first_col {
        if let Some(first_col) = schemas.first_mut() {
            first_col.frozen_by_default = true;
        }
    }

    let (schemas_arc, attrs_arc) = match ctx {
        Some(c) => (c.intern_schemas(schemas), c.intern_attrs(attributes)),
        None => (Arc::from(schemas), Arc::from(attributes)),
    };

    PickleTable {
        kind_summary,
        row_count,
        raw_shape,
        schemas: schemas_arc,
        columns: backings,
        attributes: attrs_arc,
    }
}

fn infer_ts_from_backing(
    col_name: &str,
    backing: &BackingColumn,
    row_count: usize,
) -> Option<TimestampEncoding> {
    if row_count == 0 || backing.is_file_backed() {
        // Defer timestamp sampling on lazy disk-backed NumPy blocks until a single table is
        // opened in `inspect_dataset_meta`, avoiding thousands of disk reads across dict entries!
        return None;
    }
    let sample = backing.slice(0, row_count.min(32));
    match sample {
        ColumnData::Int64 { values, .. } => infer_column_timestamp_encoding_i64(col_name, &values),
        ColumnData::UInt64 { values, .. } => {
            let v: Vec<i64> = values.into_iter().filter_map(|u| i64::try_from(u).ok()).collect();
            infer_column_timestamp_encoding_i64(col_name, &v)
        }
        ColumnData::Float64 { values, .. } => {
            infer_column_timestamp_encoding_f64(col_name, &values)
        }
        _ => None,
    }
}

fn is_compound_tree_candidate(v: &VmVal) -> bool {
    match v {
        VmVal::NumpyArray(_) | VmVal::Dict(_) => true,
        VmVal::List(rc) => !rc.borrow().is_empty(),
        VmVal::Object(rc) => {
            let o = rc.borrow();
            !(o.module.starts_with("pandas._libs.tslibs") || o.class_name.contains("Timestamp"))
        }
        _ => false,
    }
}

fn value_to_label(v: &VmVal) -> Option<String> {
    match v {
        VmVal::None => None,
        VmVal::String(s) => Some(s.to_string()),
        VmVal::Int(i) => Some(i.to_string()),
        VmVal::BigInt(s) => Some(s.clone()),
        VmVal::Bool(b) => Some(b.to_string()),
        VmVal::Float(f) => Some(format_f64_value(*f, false).0),
        VmVal::Tuple(items) => {
            let parts: Vec<String> = items.iter().filter_map(value_to_label).collect();
            Some(format!("({})", parts.join(", ")))
        }
        VmVal::Object(rc) => {
            let o = rc.borrow();
            if o.class_name.contains("Timestamp") {
                if let Some(val) = o.args.first().and_then(VmVal::as_i64) {
                    return Some(qpeek_core::format_timestamp_i64(
                        val,
                        TimestampEncoding::EpochNanos,
                        qpeek_core::DisplayTimezone::UtcPlus8,
                    ));
                }
            }
            Some(format!("<{}>", o.full_name()))
        }
        _ => None,
    }
}

fn describe_scalar_vm(v: &VmVal) -> (&'static str, String) {
    match v {
        VmVal::None => ("NoneType", "None".to_string()),
        VmVal::Bool(b) => ("bool", b.to_string()),
        VmVal::Int(i) => ("int", i.to_string()),
        VmVal::BigInt(s) => ("int", s.clone()),
        VmVal::Float(f) => ("float", format_f64_value(*f, false).0),
        VmVal::String(s) => {
            if s.len() > 200 {
                (
                    "str",
                    format!(
                        "{}... ({} chars)",
                        s.chars().take(197).collect::<String>(),
                        s.len()
                    ),
                )
            } else {
                ("str", s.to_string())
            }
        }
        VmVal::Bytes(b) => ("bytes", format!("<{} bytes>", b.len())),
        VmVal::FileBytes(r) => ("bytes", format!("<{} bytes>", r.len)),
        VmVal::Tuple(t) => ("tuple", format!("tuple(len={})", t.len())),
        VmVal::List(rc) => ("list", format!("list(len={})", rc.borrow().len())),
        VmVal::Dict(rc) => ("dict", format!("dict({} keys)", rc.borrow().len())),
        VmVal::Set(rc) => ("set", format!("set(len={})", rc.borrow().len())),
        VmVal::Slice { start, stop, step } => (
            "slice",
            format!("slice({start:?}, {stop:?}, {step:?})"),
        ),
        VmVal::Range { start, stop, step } => (
            "range",
            format!("range({start}, {stop}, {step})"),
        ),
        VmVal::Global { module, name } => ("type", format!("{module}.{name}")),
        VmVal::NumpyDtype(rc) => ("dtype", rc.borrow().raw_descr.clone()),
        VmVal::NumpyArray(rc) => {
            let a = rc.borrow();
            (
                "ndarray",
                format!(
                    "ndarray(shape={:?}, dtype={})",
                    a.shape, a.dtype.raw_descr
                ),
            )
        }
        VmVal::Object(rc) => {
            let o = rc.borrow();
            if o.class_name == "DataFrame" {
                ("DataFrame", "pandas.DataFrame".to_string())
            } else if o.class_name == "Series" {
                ("Series", "pandas.Series".to_string())
            } else if let Some(lbl) = value_to_label(v) {
                ("object", lbl)
            } else {
                ("object", format!("<{}>", o.full_name()))
            }
        }
    }
}

enum RecordColStorage {
    Empty,
    Bool(Vec<bool>),
    Int(Vec<i64>),
    Float(Vec<f64>),
    Str(Vec<String>),
}

struct RecordColBuilder {
    name: String,
    n_rows: usize,
    validity: Vec<bool>,
    storage: RecordColStorage,
}

impl RecordColBuilder {
    fn new(name: String, n_rows: usize) -> Self {
        Self {
            name,
            n_rows,
            validity: vec![false; n_rows],
            storage: RecordColStorage::Empty,
        }
    }

    fn upgrade_to_strings(&mut self) -> &mut Vec<String> {
        if !matches!(self.storage, RecordColStorage::Str(_)) {
            let mut strs = vec![String::new(); self.n_rows];
            match &self.storage {
                RecordColStorage::Empty => {}
                RecordColStorage::Bool(bs) => {
                    for (i, &valid) in self.validity.iter().enumerate() {
                        if valid {
                            strs[i] = bs[i].to_string();
                        }
                    }
                }
                RecordColStorage::Int(is) => {
                    for (i, &valid) in self.validity.iter().enumerate() {
                        if valid {
                            strs[i] = is[i].to_string();
                        }
                    }
                }
                RecordColStorage::Float(fs) => {
                    for (i, &valid) in self.validity.iter().enumerate() {
                        if valid {
                            strs[i] = format_f64_value(fs[i], false).0;
                        }
                    }
                }
                RecordColStorage::Str(_) => unreachable!(),
            }
            self.storage = RecordColStorage::Str(strs);
        }
        match &mut self.storage {
            RecordColStorage::Str(v) => v,
            _ => unreachable!(),
        }
    }

    fn set_row(&mut self, row: usize, val: &VmVal) {
        match val {
            VmVal::None => {}
            VmVal::Bool(b) => {
                match &mut self.storage {
                    RecordColStorage::Empty => {
                        let mut v = vec![false; self.n_rows];
                        v[row] = *b;
                        self.storage = RecordColStorage::Bool(v);
                    }
                    RecordColStorage::Bool(v) => v[row] = *b,
                    _ => {
                        let s = b.to_string();
                        self.upgrade_to_strings()[row] = s;
                    }
                }
                self.validity[row] = true;
            }
            VmVal::Int(i) => {
                match &mut self.storage {
                    RecordColStorage::Empty => {
                        let mut v = vec![0i64; self.n_rows];
                        v[row] = *i;
                        self.storage = RecordColStorage::Int(v);
                    }
                    RecordColStorage::Int(v) => v[row] = *i,
                    RecordColStorage::Float(v) => v[row] = *i as f64,
                    _ => {
                        let s = i.to_string();
                        self.upgrade_to_strings()[row] = s;
                    }
                }
                self.validity[row] = true;
            }
            VmVal::Float(f) => {
                match &mut self.storage {
                    RecordColStorage::Empty => {
                        let mut v = vec![0.0f64; self.n_rows];
                        v[row] = *f;
                        self.storage = RecordColStorage::Float(v);
                    }
                    RecordColStorage::Float(v) => v[row] = *f,
                    RecordColStorage::Int(ints) => {
                        let mut flts = vec![0.0f64; self.n_rows];
                        for (idx, &valid) in self.validity.iter().enumerate() {
                            if valid {
                                flts[idx] = ints[idx] as f64;
                            }
                        }
                        flts[row] = *f;
                        self.storage = RecordColStorage::Float(flts);
                    }
                    _ => {
                        let s = format_f64_value(*f, false).0;
                        self.upgrade_to_strings()[row] = s;
                    }
                }
                self.validity[row] = true;
            }
            VmVal::String(s) => {
                self.upgrade_to_strings()[row] = s.to_string();
                self.validity[row] = true;
            }
            other => {
                let text = format_record_nested_cell(other);
                self.upgrade_to_strings()[row] = text;
                self.validity[row] = true;
            }
        }
    }

    fn finish(self) -> ResolvedCol {
        let has_null = self.validity.iter().any(|&v| !v);
        let validity_opt = has_null.then_some(self.validity);

        let (raw_type, logical_type, col_data) = match self.storage {
            RecordColStorage::Empty => (
                "NoneType".to_string(),
                LogicalType::Null,
                ColumnData::Nulls(self.n_rows),
            ),
            RecordColStorage::Bool(values) => (
                "bool".to_string(),
                LogicalType::Boolean,
                ColumnData::Bool {
                    values,
                    validity: validity_opt,
                },
            ),
            RecordColStorage::Int(values) => (
                "int64".to_string(),
                LogicalType::Int64,
                ColumnData::Int64 {
                    values,
                    validity: validity_opt,
                },
            ),
            RecordColStorage::Float(values) => (
                "float64".to_string(),
                LogicalType::Float64,
                ColumnData::Float64 {
                    values,
                    validity: validity_opt,
                },
            ),
            RecordColStorage::Str(values) => (
                "str".to_string(),
                LogicalType::Utf8,
                ColumnData::Strings {
                    values,
                    validity: validity_opt,
                },
            ),
        };

        ResolvedCol {
            name: self.name,
            raw_type,
            logical_type,
            explicit_ts: None,
            nullable: has_null,
            len: self.n_rows,
            backing: BackingColumn::Materialized(Arc::new(col_data)),
        }
    }
}

fn format_record_nested_cell(v: &VmVal) -> String {
    match v {
        VmVal::Tuple(items) if items.len() <= 8 => {
            let parts: Vec<String> = items.iter().map(|x| describe_scalar_vm(x).1).collect();
            format!("({})", parts.join(", "))
        }
        VmVal::List(rc) => {
            let items = rc.borrow();
            if items.len() <= 8 {
                let parts: Vec<String> = items.iter().map(|x| describe_scalar_vm(x).1).collect();
                format!("[{}]", parts.join(", "))
            } else {
                format!("list(len={})", items.len())
            }
        }
        other => describe_scalar_vm(other).1,
    }
}

fn is_heavy_dataset_val(v: &VmVal) -> bool {
    match v {
        VmVal::NumpyArray(_) => true,
        VmVal::Object(rc) => {
            let o = rc.borrow();
            matches!(o.class_name.as_str(), "DataFrame" | "Series")
        }
        _ => false,
    }
}

/// Converts a Python `list[dict]` / `tuple[dict]` (such as RQAlpha `instruments.pk`)
/// into a multi-column records table (`pd.DataFrame.from_records` style).
fn try_build_records_table(
    seq_kind: &str,
    items: &[VmVal],
    ctx: &mut BuildContext,
) -> Option<PickleTable> {
    if items.is_empty() {
        return None;
    }

    let mut non_none = 0usize;
    let mut dict_like = 0usize;
    for item in items.iter().take(64) {
        if matches!(item, VmVal::None) {
            continue;
        }
        non_none += 1;
        if let VmVal::Dict(rc) = item {
            let pairs = rc.borrow();
            // Skip converting to flat records if values are nested DataFrames / ndarrays
            if pairs.iter().any(|(_, v)| is_heavy_dataset_val(v)) {
                return None;
            }
            if pairs.iter().all(|(k, _)| k.as_str().is_some()) && !pairs.is_empty() {
                dict_like += 1;
            }
        }
    }

    if non_none == 0 || dict_like * 5 < non_none * 4 {
        return None;
    }

    // Pass 1: collect ordered union of all string keys across the entire sequence
    let mut col_names: Vec<String> = Vec::new();
    let mut col_idx_map: HashMap<String, usize> = HashMap::new();

    for item in items {
        let VmVal::Dict(rc) = item else {
            continue;
        };
        for (k, _) in rc.borrow().iter() {
            if let Some(ks) = k.as_str() {
                if !col_idx_map.contains_key(ks) {
                    let idx = col_names.len();
                    if idx >= 2_048 {
                        return None;
                    }
                    let owned = ks.to_string();
                    col_names.push(owned.clone());
                    col_idx_map.insert(owned, idx);
                }
            }
        }
    }

    if col_names.is_empty() {
        return None;
    }

    // Pass 2: populate typed columns in O(total_kv_pairs)
    let n_rows = items.len();
    let n_cols = col_names.len();
    let mut builders: Vec<RecordColBuilder> = col_names
        .into_iter()
        .map(|name| RecordColBuilder::new(name, n_rows))
        .collect();

    for (row_idx, item) in items.iter().enumerate() {
        let VmVal::Dict(rc) = item else {
            continue;
        };
        for (k, v) in rc.borrow().iter() {
            if let Some(ks) = k.as_str() {
                if let Some(&col_idx) = col_idx_map.get(ks) {
                    builders[col_idx].set_row(row_idx, v);
                }
            }
        }
    }

    let data_cols: Vec<ResolvedCol> = builders.into_iter().map(RecordColBuilder::finish).collect();
    let attrs = vec![KeyValueAttr {
        key: "python_type".to_string(),
        dtype: "str".to_string(),
        value: format!("{seq_kind}[dict] ({n_rows} records × {n_cols} fields)"),
    }];

    Some(finalize_pickle_table(
        format!("{seq_kind}[dict]"),
        n_rows,
        vec![n_rows, n_cols],
        Vec::new(),
        data_cols,
        attrs,
        false,
        Some(ctx),
    ))
}
