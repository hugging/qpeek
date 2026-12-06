use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use qpeek_core::{decode_bytes_utf8_or_gbk, open_shared_readonly, FileStamp, QpeekError, QpeekResult};

use crate::numpy::{
    apply_numpy_array_build, apply_numpy_dtype_build, construct_numpy_dtype,
    construct_numpy_frombuffer, construct_numpy_reconstruct, construct_numpy_scalar,
    is_numpy_module, FileByteRange, NumpyArrayState, NumpyDtypeState,
};

/// Minimum `BINBYTES` / `BINBYTES8` / `BYTEARRAY8` byte size skipped lazily via `FileByteRange`
/// when streaming uncompressed `.pkl` files from disk (keeps 5~10 GB pickles under ~100 MB RAM).
const LAZY_BYTES_THRESHOLD: usize = 4096;

/// Generic Python class instance captured by the Pickle VM (`NEWOBJ`, `NEWOBJ_EX`, `REDUCE`, `INST`, `OBJ`).
#[derive(Debug, Clone)]
pub struct PyObjectInstance {
    pub module: String,
    pub class_name: String,
    pub args: Vec<VmVal>,
    pub kwargs: Vec<(String, VmVal)>,
    pub state: Option<VmVal>,
    pub dict_items: Vec<(VmVal, VmVal)>,
    pub list_items: Vec<VmVal>,
}

impl PyObjectInstance {
    pub fn new(module: String, class_name: String, args: Vec<VmVal>) -> Self {
        Self {
            module,
            class_name,
            args,
            kwargs: Vec::new(),
            state: None,
            dict_items: Vec::new(),
            list_items: Vec::new(),
        }
    }

    pub fn full_name(&self) -> String {
        if self.module.is_empty() {
            self.class_name.clone()
        } else {
            format!("{}.{}", self.module, self.class_name)
        }
    }
}

/// Runtime value on the Pickle VM stack and memo table.
/// Uses `Rc<RefCell<...>>` during single-threaded unpickling so `MEMOIZE` + in-place
/// `APPEND` / `SETITEMS` / `BUILD` match CPython `_pickle.c` reference semantics 1:1.
#[derive(Debug, Clone)]
pub enum VmVal {
    None,
    Bool(bool),
    Int(i64),
    BigInt(String),
    Float(f64),
    String(Arc<str>),
    Bytes(Arc<Vec<u8>>),
    FileBytes(FileByteRange),
    Tuple(Vec<VmVal>),
    List(Rc<RefCell<Vec<VmVal>>>),
    Dict(Rc<RefCell<Vec<(VmVal, VmVal)>>>),
    Set(Rc<RefCell<Vec<VmVal>>>),
    Global {
        module: String,
        name: String,
    },
    Slice {
        start: Option<i64>,
        stop: Option<i64>,
        step: Option<i64>,
    },
    Range {
        start: i64,
        stop: i64,
        step: i64,
    },
    NumpyDtype(Rc<RefCell<NumpyDtypeState>>),
    NumpyArray(Rc<RefCell<NumpyArrayState>>),
    Object(Rc<RefCell<PyObjectInstance>>),
}

impl VmVal {
    #[inline]
    pub fn string(s: impl Into<Arc<str>>) -> Self {
        Self::String(s.into())
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_ref()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Int(v) => Some(*v != 0),
            _ => None,
        }
    }

    pub fn as_tuple_or_list_vec(&self) -> Option<Vec<VmVal>> {
        match self {
            Self::Tuple(v) => Some(v.clone()),
            Self::List(rc) => Some(rc.borrow().clone()),
            _ => None,
        }
    }

    pub fn dict_get_str(&self, key: &str) -> Option<VmVal> {
        match self {
            Self::Dict(rc) => rc
                .borrow()
                .iter()
                .find_map(|(k, v)| (k.as_str() == Some(key)).then(|| v.clone())),
            Self::Object(rc) => {
                let obj = rc.borrow();
                if let Some(found) = obj
                    .dict_items
                    .iter()
                    .find_map(|(k, v)| (k.as_str() == Some(key)).then(|| v.clone()))
                {
                    return Some(found);
                }
                if let Some(state) = &obj.state {
                    return state.dict_get_str(key);
                }
                None
            }
            _ => None,
        }
    }
}

enum PickleSource<'a> {
    Memory {
        buf: &'a [u8],
        pos: usize,
    },
    File {
        reader: BufReader<File>,
        path: Arc<PathBuf>,
        pos: u64,
        len: u64,
    },
}

/// Pure-Rust Pickle Protocol 0 ~ 5 Stack Virtual Machine (in-memory OR streaming disk-backed).
pub struct PickleVm<'a> {
    source: PickleSource<'a>,
    scratch: Vec<u8>,
    stack: Vec<VmVal>,
    marks: Vec<usize>,
    /// Fast dense O(1) memo table for sequential Protocol 4 `MEMOIZE` indices.
    memo_dense: Vec<Option<VmVal>>,
    /// Fallback sparse memo table for non-sequential explicit `PUT`/`LONG_BINPUT` keys.
    memo_sparse: HashMap<u32, VmVal>,
    memo_count: u32,
}

impl<'a> PickleVm<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self {
            source: PickleSource::Memory { buf, pos: 0 },
            scratch: Vec::with_capacity(256),
            stack: Vec::with_capacity(64),
            marks: Vec::with_capacity(16),
            memo_dense: Vec::with_capacity(256),
            memo_sparse: HashMap::new(),
            memo_count: 0,
        }
    }
}

impl PickleVm<'static> {
    /// Streams an uncompressed `.pkl` / `.pk` directly from disk via `open_shared_readonly`
    /// with a 256 KB buffer, skipping large `BINBYTES`/`BINBYTES8` payloads via `seek_relative`
    /// and releasing the OS `File` handle as soon as `PickleVm` is dropped.
    pub fn from_file(path: &Path) -> QpeekResult<(FileStamp, Self)> {
        let file = open_shared_readonly(path)?;
        let meta = file.metadata().map_err(|e| QpeekError::io(path, e))?;
        let stamp = FileStamp::from_metadata(&meta);
        let len = meta.len();
        let reader = BufReader::with_capacity(256 * 1024, file);
        Ok((
            stamp,
            Self {
                source: PickleSource::File {
                    reader,
                    path: Arc::new(path.to_path_buf()),
                    pos: 0,
                    len,
                },
                scratch: Vec::with_capacity(256),
                stack: Vec::with_capacity(64),
                marks: Vec::with_capacity(16),
                memo_dense: Vec::with_capacity(4096),
                memo_sparse: HashMap::new(),
                memo_count: 0,
            },
        ))
    }
}

impl<'a> PickleVm<'a> {
    #[inline]
    fn has_more(&self) -> bool {
        match &self.source {
            PickleSource::Memory { buf, pos } => *pos < buf.len(),
            PickleSource::File { pos, len, .. } => *pos < *len,
        }
    }

    #[inline]
    fn current_pos(&self) -> u64 {
        match &self.source {
            PickleSource::Memory { pos, .. } => *pos as u64,
            PickleSource::File { pos, .. } => *pos,
        }
    }

    pub fn execute(&mut self) -> QpeekResult<VmVal> {
        while self.has_more() {
            let op = self.read_u8()?;
            match op {
                // PROTO (Protocol 2+)
                0x80 => {
                    let proto = self.read_u8()?;
                    if proto > 5 {
                        return Err(QpeekError::engine(
                            "Pickle",
                            format!("Unsupported Pickle protocol version {proto} (expected 0..=5)"),
                        ));
                    }
                }
                // FRAME (Protocol 4+): 8-byte frame size hint; opcodes follow inline immediately
                0x95 => {
                    let _frame_len = self.read_u64_le()?;
                }
                // STOP
                0x2e => {
                    return self.pop_val();
                }
                // MARK '('
                0x28 => {
                    self.marks.push(self.stack.len());
                }
                // POP '0'
                0x30 => {
                    if self.marks.last().copied() == Some(self.stack.len()) {
                        self.marks.pop();
                    } else {
                        self.pop_val()?;
                    }
                }
                // POP_MARK '1'
                0x31 => {
                    let mark = self.pop_mark()?;
                    self.stack.truncate(mark);
                }
                // DUP '2'
                0x32 => {
                    let top = self.peek_val()?.clone();
                    self.stack.push(top);
                }

                // NONE 'N'
                0x4e => self.stack.push(VmVal::None),
                // NEWTRUE / NEWFALSE (Protocol 2+)
                0x88 => self.stack.push(VmVal::Bool(true)),
                0x89 => self.stack.push(VmVal::Bool(false)),

                // INT 'I'
                0x49 => {
                    let line = self.read_line_ascii()?;
                    if line == "00" {
                        self.stack.push(VmVal::Bool(false));
                    } else if line == "01" {
                        self.stack.push(VmVal::Bool(true));
                    } else {
                        let v: i64 = line.parse().map_err(|_| {
                            QpeekError::engine("Pickle", format!("Invalid INT literal '{line}'"))
                        })?;
                        self.stack.push(VmVal::Int(v));
                    }
                }
                // BININT 'J'
                0x4a => {
                    let v = self.read_i32_le()?;
                    self.stack.push(VmVal::Int(i64::from(v)));
                }
                // BININT1 'K'
                0x4b => {
                    let v = self.read_u8()?;
                    self.stack.push(VmVal::Int(i64::from(v)));
                }
                // BININT2 'M'
                0x4d => {
                    let v = self.read_u16_le()?;
                    self.stack.push(VmVal::Int(i64::from(v)));
                }
                // LONG 'L'
                0x4c => {
                    let line = self.read_line_ascii()?;
                    let trimmed = line.trim_end_matches('L');
                    if let Ok(v) = trimmed.parse::<i64>() {
                        self.stack.push(VmVal::Int(v));
                    } else {
                        self.stack.push(VmVal::BigInt(trimmed.to_string()));
                    }
                }
                // LONG1 (Protocol 2+)
                0x8a => {
                    let n = self.read_u8()? as usize;
                    let bytes = self.read_into_scratch(n)?;
                    let val = decode_twos_complement_le(bytes);
                    self.stack.push(val);
                }
                // LONG4 (Protocol 2+)
                0x8b => {
                    let n = self.read_i32_le()?;
                    if n < 0 {
                        return Err(QpeekError::engine("Pickle", "Negative LONG4 byte length"));
                    }
                    let bytes = self.read_into_scratch(n as usize)?;
                    let val = decode_twos_complement_le(bytes);
                    self.stack.push(val);
                }

                // FLOAT 'F'
                0x46 => {
                    let line = self.read_line_ascii()?;
                    let v = match line.as_str() {
                        "nan" | "NaN" | "-nan" => f64::NAN,
                        "inf" | "Infinity" | "+inf" => f64::INFINITY,
                        "-inf" | "-Infinity" => f64::NEG_INFINITY,
                        other => other.parse::<f64>().map_err(|_| {
                            QpeekError::engine("Pickle", format!("Invalid FLOAT '{other}'"))
                        })?,
                    };
                    self.stack.push(VmVal::Float(v));
                }
                // BINFLOAT 'G' (big-endian IEEE-754 f64!)
                0x47 => {
                    let b = self.read_fixed::<8>()?;
                    let v = f64::from_be_bytes(b);
                    self.stack.push(VmVal::Float(v));
                }

                // STRING 'S'
                0x53 => {
                    let raw = self.read_line_into_scratch()?;
                    let s = unescape_py_string(raw);
                    self.stack.push(VmVal::string(s));
                }
                // BINSTRING 'T'
                0x54 => {
                    let n = self.read_i32_le()?;
                    if n < 0 {
                        return Err(QpeekError::engine("Pickle", "Negative BINSTRING length"));
                    }
                    let b = self.read_into_scratch(n as usize)?;
                    let s = decode_latin1_or_utf8(b);
                    self.stack.push(VmVal::string(s));
                }
                // SHORT_BINSTRING 'U'
                0x55 => {
                    let n = self.read_u8()? as usize;
                    let b = self.read_into_scratch(n)?;
                    let s = decode_latin1_or_utf8(b);
                    self.stack.push(VmVal::string(s));
                }
                // UNICODE 'V'
                0x56 => {
                    let b = self.read_line_into_scratch()?;
                    let s = decode_bytes_utf8_or_gbk(b).into_owned();
                    self.stack.push(VmVal::string(s));
                }
                // BINUNICODE 'X'
                0x58 => {
                    let n = self.read_u32_le()? as usize;
                    let b = self.read_into_scratch(n)?;
                    let s = String::from_utf8_lossy(b).into_owned();
                    self.stack.push(VmVal::string(s));
                }
                // SHORT_BINUNICODE (Protocol 4+)
                0x8c => {
                    let n = self.read_u8()? as usize;
                    let b = self.read_into_scratch(n)?;
                    let s = String::from_utf8_lossy(b).into_owned();
                    self.stack.push(VmVal::string(s));
                }
                // BINUNICODE8 (Protocol 4+)
                0x8d => {
                    let n = self.read_checked_usize_u64()?;
                    let b = self.read_into_scratch(n)?;
                    let s = String::from_utf8_lossy(b).into_owned();
                    self.stack.push(VmVal::string(s));
                }

                // BINBYTES 'B' (Protocol 3+)
                0x42 => {
                    let n = self.read_u32_le()? as usize;
                    let val = self.read_bytes_val(n)?;
                    self.stack.push(val);
                }
                // SHORT_BINBYTES 'C' (Protocol 3+)
                0x43 => {
                    let n = self.read_u8()? as usize;
                    let val = self.read_bytes_val(n)?;
                    self.stack.push(val);
                }
                // BINBYTES8 (Protocol 4+) / BYTEARRAY8 (Protocol 5: 0x96)
                0x8e | 0x96 => {
                    let n = self.read_checked_usize_u64()?;
                    let val = self.read_bytes_val(n)?;
                    self.stack.push(val);
                }
                // READONLY_BUFFER (Protocol 5): leaves top Bytes buffer in place
                0x98 => {}
                // NEXT_BUFFER (Protocol 5 out-of-band buffer)
                0x97 => {
                    return Err(QpeekError::engine(
                        "Pickle",
                        "Out-of-band PickleBuffer (NEXT_BUFFER) is not supported in standalone .pkl files",
                    ));
                }

                // EMPTY_TUPLE ')'
                0x29 => self.stack.push(VmVal::Tuple(Vec::new())),
                // TUPLE 't'
                0x74 => {
                    let items = self.pop_since_mark()?;
                    self.stack.push(VmVal::Tuple(items));
                }
                // TUPLE1 / TUPLE2 / TUPLE3 (Protocol 2+)
                0x85 => {
                    let a = self.pop_val()?;
                    self.stack.push(VmVal::Tuple(vec![a]));
                }
                0x86 => {
                    let b = self.pop_val()?;
                    let a = self.pop_val()?;
                    self.stack.push(VmVal::Tuple(vec![a, b]));
                }
                0x87 => {
                    let c = self.pop_val()?;
                    let b = self.pop_val()?;
                    let a = self.pop_val()?;
                    self.stack.push(VmVal::Tuple(vec![a, b, c]));
                }

                // EMPTY_LIST ']'
                0x5d => self.stack.push(VmVal::List(Rc::new(RefCell::new(Vec::new())))),
                // LIST 'l'
                0x6c => {
                    let items = self.pop_since_mark()?;
                    self.stack.push(VmVal::List(Rc::new(RefCell::new(items))));
                }
                // APPEND 'a'
                0x61 => {
                    let item = self.pop_val()?;
                    let top = self.peek_val()?;
                    match top {
                        VmVal::List(rc) => rc.borrow_mut().push(item),
                        VmVal::Object(rc) => rc.borrow_mut().list_items.push(item),
                        _ => {
                            return Err(QpeekError::engine(
                                "Pickle",
                                "APPEND target is neither List nor Object",
                            ));
                        }
                    }
                }
                // APPENDS 'e'
                0x65 => {
                    let items = self.pop_since_mark()?;
                    let top = self.peek_val()?;
                    match top {
                        VmVal::List(rc) => rc.borrow_mut().extend(items),
                        VmVal::Object(rc) => rc.borrow_mut().list_items.extend(items),
                        _ => {
                            return Err(QpeekError::engine(
                                "Pickle",
                                "APPENDS target is neither List nor Object",
                            ));
                        }
                    }
                }

                // EMPTY_DICT '}'
                0x7d => self.stack.push(VmVal::Dict(Rc::new(RefCell::new(Vec::new())))),
                // DICT 'd'
                0x64 => {
                    let items = self.pop_since_mark()?;
                    let pairs = chunk_kv_pairs(items)?;
                    self.stack.push(VmVal::Dict(Rc::new(RefCell::new(pairs))));
                }
                // SETITEM 's'
                0x73 => {
                    let val = self.pop_val()?;
                    let key = self.pop_val()?;
                    let top = self.peek_val()?;
                    match top {
                        VmVal::Dict(rc) => rc.borrow_mut().push((key, val)),
                        VmVal::Object(rc) => rc.borrow_mut().dict_items.push((key, val)),
                        _ => {
                            return Err(QpeekError::engine(
                                "Pickle",
                                "SETITEM target is neither Dict nor Object",
                            ));
                        }
                    }
                }
                // SETITEMS 'u'
                0x75 => {
                    let items = self.pop_since_mark()?;
                    let pairs = chunk_kv_pairs(items)?;
                    let top = self.peek_val()?;
                    match top {
                        VmVal::Dict(rc) => rc.borrow_mut().extend(pairs),
                        VmVal::Object(rc) => rc.borrow_mut().dict_items.extend(pairs),
                        _ => {
                            return Err(QpeekError::engine(
                                "Pickle",
                                "SETITEMS target is neither Dict nor Object",
                            ));
                        }
                    }
                }

                // EMPTY_SET / ADDITEMS / FROZENSET (Protocol 4+)
                0x8f => self.stack.push(VmVal::Set(Rc::new(RefCell::new(Vec::new())))),
                0x90 => {
                    let items = self.pop_since_mark()?;
                    let top = self.peek_val()?;
                    if let VmVal::Set(rc) = top {
                        rc.borrow_mut().extend(items);
                    }
                }
                0x91 => {
                    let items = self.pop_since_mark()?;
                    self.stack.push(VmVal::Set(Rc::new(RefCell::new(items))));
                }

                // PUT 'p' / BINPUT 'q' / LONG_BINPUT 'r' / MEMOIZE (0x94)
                0x70 => {
                    let key: u32 = self.read_line_ascii()?.parse().map_err(|_| {
                        QpeekError::engine("Pickle", "Invalid PUT memo index")
                    })?;
                    let top = self.peek_val()?.clone();
                    self.insert_memo(key, top);
                }
                0x71 => {
                    let key = u32::from(self.read_u8()?);
                    let top = self.peek_val()?.clone();
                    self.insert_memo(key, top);
                }
                0x72 => {
                    let key = self.read_u32_le()?;
                    let top = self.peek_val()?.clone();
                    self.insert_memo(key, top);
                }
                0x94 => {
                    let key = self.memo_count;
                    let top = self.peek_val()?.clone();
                    self.insert_memo(key, top);
                }

                // GET 'g' / BINGET 'h' / LONG_BINGET 'j'
                0x67 => {
                    let key: u32 = self.read_line_ascii()?.parse().map_err(|_| {
                        QpeekError::engine("Pickle", "Invalid GET memo index")
                    })?;
                    let val = self.get_memo(key)?;
                    self.stack.push(val);
                }
                0x68 => {
                    let key = u32::from(self.read_u8()?);
                    let val = self.get_memo(key)?;
                    self.stack.push(val);
                }
                0x6a => {
                    let key = self.read_u32_le()?;
                    let val = self.get_memo(key)?;
                    self.stack.push(val);
                }

                // GLOBAL 'c'
                0x63 => {
                    let module = self.read_line_utf8()?;
                    let name = self.read_line_utf8()?;
                    self.stack.push(VmVal::Global { module, name });
                }
                // STACK_GLOBAL (Protocol 4+)
                0x93 => {
                    let name_val = self.pop_val()?;
                    let mod_val = self.pop_val()?;
                    let module = mod_val.as_str().unwrap_or("<unknown>").to_string();
                    let name = name_val.as_str().unwrap_or("<unknown>").to_string();
                    self.stack.push(VmVal::Global { module, name });
                }
                // EXT1 / EXT2 / EXT4
                0x82 => {
                    let code = u32::from(self.read_u8()?);
                    self.stack.push(VmVal::Global {
                        module: "copyreg".to_string(),
                        name: format!("ext_{code}"),
                    });
                }
                0x83 => {
                    let code = u32::from(self.read_u16_le()?);
                    self.stack.push(VmVal::Global {
                        module: "copyreg".to_string(),
                        name: format!("ext_{code}"),
                    });
                }
                0x84 => {
                    let code = self.read_u32_le()?;
                    self.stack.push(VmVal::Global {
                        module: "copyreg".to_string(),
                        name: format!("ext_{code}"),
                    });
                }

                // INST 'i'
                0x69 => {
                    let module = self.read_line_utf8()?;
                    let name = self.read_line_utf8()?;
                    let args = self.pop_since_mark()?;
                    let val = apply_callable(&VmVal::Global { module, name }, args, Vec::new())?;
                    self.stack.push(val);
                }
                // OBJ 'o'
                0x6f => {
                    let mut items = self.pop_since_mark()?;
                    if items.is_empty() {
                        return Err(QpeekError::engine("Pickle", "OBJ with empty mark slice"));
                    }
                    let cls = items.remove(0);
                    let val = apply_callable(&cls, items, Vec::new())?;
                    self.stack.push(val);
                }
                // NEWOBJ (Protocol 2+)
                0x81 => {
                    let args_val = self.pop_val()?;
                    let cls = self.pop_val()?;
                    let args = args_val.as_tuple_or_list_vec().unwrap_or_default();
                    let val = apply_callable(&cls, args, Vec::new())?;
                    self.stack.push(val);
                }
                // NEWOBJ_EX (Protocol 4+)
                0x92 => {
                    let kwargs_val = self.pop_val()?;
                    let args_val = self.pop_val()?;
                    let cls = self.pop_val()?;
                    let args = args_val.as_tuple_or_list_vec().unwrap_or_default();
                    let mut kwargs = Vec::new();
                    if let VmVal::Dict(rc) = kwargs_val {
                        for (k, v) in rc.borrow().iter() {
                            if let Some(ks) = k.as_str() {
                                kwargs.push((ks.to_string(), v.clone()));
                            }
                        }
                    }
                    let val = apply_callable(&cls, args, kwargs)?;
                    self.stack.push(val);
                }
                // REDUCE 'R'
                0x52 => {
                    let args_val = self.pop_val()?;
                    let callable = self.pop_val()?;
                    let args = args_val.as_tuple_or_list_vec().unwrap_or_default();
                    let val = apply_callable(&callable, args, Vec::new())?;
                    self.stack.push(val);
                }
                // BUILD 'b'
                0x62 => {
                    let state = self.pop_val()?;
                    let target = self.peek_val()?.clone();
                    apply_build(&target, state)?;
                }

                // PERSID 'P' / BINPERSID 'Q'
                0x50 => {
                    let id = self.read_line_utf8()?;
                    self.stack.push(VmVal::string(format!("<persid:{id}>")));
                }
                0x51 => {
                    let id = self.pop_val()?;
                    self.stack.push(VmVal::string(format!("<persid:{id:?}>")));
                }

                other => {
                    return Err(QpeekError::engine(
                        "Pickle",
                        format!(
                            "Unknown Pickle opcode 0x{other:02x} at byte offset {}",
                            self.current_pos().saturating_sub(1)
                        ),
                    ));
                }
            }
        }

        Err(QpeekError::engine(
            "Pickle",
            "Unexpected EOF before Pickle STOP (0x2e) opcode",
        ))
    }

    #[inline]
    fn insert_memo(&mut self, key: u32, val: VmVal) {
        let idx = key as usize;
        if idx <= self.memo_dense.len() + 1024 && idx < 32_000_000 {
            if idx == self.memo_dense.len() {
                self.memo_dense.push(Some(val));
                self.memo_count = self.memo_count.saturating_add(1);
            } else {
                if idx >= self.memo_dense.len() {
                    self.memo_dense.resize(idx + 1, None);
                }
                if self.memo_dense[idx].is_none() {
                    self.memo_count = self.memo_count.saturating_add(1);
                }
                self.memo_dense[idx] = Some(val);
            }
        } else if self.memo_sparse.insert(key, val).is_none() {
            self.memo_count = self.memo_count.saturating_add(1);
        }
    }

    #[inline]
    fn get_memo(&self, key: u32) -> QpeekResult<VmVal> {
        if let Some(Some(v)) = self.memo_dense.get(key as usize) {
            return Ok(v.clone());
        }
        self.memo_sparse.get(&key).cloned().ok_or_else(|| {
            QpeekError::engine("Pickle", format!("Memo key {key} referenced before assignment"))
        })
    }

    #[inline]
    fn pop_val(&mut self) -> QpeekResult<VmVal> {
        self.stack
            .pop()
            .ok_or_else(|| QpeekError::engine("Pickle", "Pickle VM stack underflow"))
    }

    #[inline]
    fn peek_val(&self) -> QpeekResult<&VmVal> {
        self.stack
            .last()
            .ok_or_else(|| QpeekError::engine("Pickle", "Pickle VM stack is empty"))
    }

    #[inline]
    fn pop_mark(&mut self) -> QpeekResult<usize> {
        self.marks
            .pop()
            .ok_or_else(|| QpeekError::engine("Pickle", "Pickle VM mark stack underflow"))
    }

    fn pop_since_mark(&mut self) -> QpeekResult<Vec<VmVal>> {
        let mark = self.pop_mark()?;
        if mark > self.stack.len() {
            return Err(QpeekError::engine("Pickle", "Invalid mark index on stack"));
        }
        Ok(self.stack.split_off(mark))
    }

    #[inline]
    fn read_u8(&mut self) -> QpeekResult<u8> {
        let b = self.read_fixed::<1>()?;
        Ok(b[0])
    }

    #[inline]
    fn read_fixed<const N: usize>(&mut self) -> QpeekResult<[u8; N]> {
        match &mut self.source {
            PickleSource::Memory { buf, pos } => {
                let end = pos
                    .checked_add(N)
                    .ok_or_else(|| QpeekError::engine("Pickle", "Slice length overflow"))?;
                if end > buf.len() {
                    return Err(QpeekError::engine(
                        "Pickle",
                        format!("Unexpected EOF reading {N} bytes at offset {pos} (total {})", buf.len()),
                    ));
                }
                let mut out = [0u8; N];
                out.copy_from_slice(&buf[*pos..end]);
                *pos = end;
                Ok(out)
            }
            PickleSource::File {
                reader,
                path,
                pos,
                len,
            } => {
                let end = pos
                    .checked_add(N as u64)
                    .ok_or_else(|| QpeekError::engine("Pickle", "File offset overflow"))?;
                if end > *len {
                    return Err(QpeekError::engine(
                        "Pickle",
                        format!("Unexpected EOF reading {N} bytes at offset {pos} (total {len})"),
                    ));
                }
                let mut out = [0u8; N];
                reader
                    .read_exact(&mut out)
                    .map_err(|e| QpeekError::io(path.as_ref(), e))?;
                *pos = end;
                Ok(out)
            }
        }
    }

    fn read_into_scratch(&mut self, len: usize) -> QpeekResult<&[u8]> {
        match &mut self.source {
            PickleSource::Memory { buf, pos } => {
                let end = pos
                    .checked_add(len)
                    .ok_or_else(|| QpeekError::engine("Pickle", "Slice length overflow"))?;
                if end > buf.len() {
                    return Err(QpeekError::engine(
                        "Pickle",
                        format!(
                            "Unexpected EOF reading {len} bytes at offset {pos} (total {})",
                            buf.len()
                        ),
                    ));
                }
                let s = &buf[*pos..end];
                *pos = end;
                Ok(s)
            }
            PickleSource::File {
                reader,
                path,
                pos,
                len: total_len,
            } => {
                let end = pos
                    .checked_add(len as u64)
                    .ok_or_else(|| QpeekError::engine("Pickle", "File offset overflow"))?;
                if end > *total_len {
                    return Err(QpeekError::engine(
                        "Pickle",
                        format!("Unexpected EOF reading {len} bytes at offset {pos} (total {total_len})"),
                    ));
                }
                self.scratch.resize(len, 0);
                reader
                    .read_exact(&mut self.scratch)
                    .map_err(|e| QpeekError::io(path.as_ref(), e))?;
                *pos = end;
                Ok(&self.scratch)
            }
        }
    }

    /// Reads a `BINBYTES` / `BINBYTES8` / `BYTEARRAY8` value.
    /// In streaming `File` mode, payloads `>= 4 KB` are skipped in O(1) via `seek_relative`
    /// and returned as a zero-RAM `VmVal::FileBytes(FileByteRange)`!
    fn read_bytes_val(&mut self, n: usize) -> QpeekResult<VmVal> {
        match &mut self.source {
            PickleSource::Memory { buf, pos } => {
                let end = pos
                    .checked_add(n)
                    .ok_or_else(|| QpeekError::engine("Pickle", "Slice length overflow"))?;
                if end > buf.len() {
                    return Err(QpeekError::engine(
                        "Pickle",
                        format!(
                            "Unexpected EOF reading {n} bytes at offset {pos} (total {})",
                            buf.len()
                        ),
                    ));
                }
                let owned = buf[*pos..end].to_vec();
                *pos = end;
                Ok(VmVal::Bytes(Arc::new(owned)))
            }
            PickleSource::File {
                reader,
                path,
                pos,
                len: total_len,
            } => {
                let end = pos
                    .checked_add(n as u64)
                    .ok_or_else(|| QpeekError::engine("Pickle", "File offset overflow"))?;
                if end > *total_len {
                    return Err(QpeekError::engine(
                        "Pickle",
                        format!("Unexpected EOF reading {n} bytes at offset {pos} (total {total_len})"),
                    ));
                }
                if n >= LAZY_BYTES_THRESHOLD {
                    let offset = *pos;
                    let delta = i64::try_from(n)
                        .map_err(|_| QpeekError::engine("Pickle", "Lazy byte range exceeds i64"))?;
                    reader
                        .seek_relative(delta)
                        .map_err(|e| QpeekError::io(path.as_ref(), e))?;
                    *pos = end;
                    return Ok(VmVal::FileBytes(FileByteRange {
                        path: path.clone(),
                        offset,
                        len: n,
                    }));
                }
                let mut owned = vec![0u8; n];
                reader
                    .read_exact(&mut owned)
                    .map_err(|e| QpeekError::io(path.as_ref(), e))?;
                *pos = end;
                Ok(VmVal::Bytes(Arc::new(owned)))
            }
        }
    }

    #[inline]
    fn read_u16_le(&mut self) -> QpeekResult<u16> {
        Ok(u16::from_le_bytes(self.read_fixed::<2>()?))
    }

    #[inline]
    fn read_i32_le(&mut self) -> QpeekResult<i32> {
        Ok(i32::from_le_bytes(self.read_fixed::<4>()?))
    }

    #[inline]
    fn read_u32_le(&mut self) -> QpeekResult<u32> {
        Ok(u32::from_le_bytes(self.read_fixed::<4>()?))
    }

    #[inline]
    fn read_u64_le(&mut self) -> QpeekResult<u64> {
        Ok(u64::from_le_bytes(self.read_fixed::<8>()?))
    }

    #[inline]
    fn read_checked_usize_u64(&mut self) -> QpeekResult<usize> {
        let v = self.read_u64_le()?;
        usize::try_from(v)
            .map_err(|_| QpeekError::engine("Pickle", "64-bit buffer length exceeds usize"))
    }

    fn read_line_into_scratch(&mut self) -> QpeekResult<&[u8]> {
        match &mut self.source {
            PickleSource::Memory { buf, pos } => {
                let rem = &buf[*pos..];
                let nl = rem
                    .iter()
                    .position(|&b| b == b'\n')
                    .ok_or_else(|| {
                        QpeekError::engine("Pickle", "Missing newline in line-delimited opcode")
                    })?;
                let mut line = &rem[..nl];
                if line.ends_with(b"\r") {
                    line = &line[..line.len() - 1];
                }
                *pos += nl + 1;
                Ok(line)
            }
            PickleSource::File {
                reader, path, pos, ..
            } => {
                self.scratch.clear();
                let read_n = reader
                    .read_until(b'\n', &mut self.scratch)
                    .map_err(|e| QpeekError::io(path.as_ref(), e))?;
                if read_n == 0 || self.scratch.last() != Some(&b'\n') {
                    return Err(QpeekError::engine(
                        "Pickle",
                        "Missing newline in line-delimited opcode",
                    ));
                }
                *pos += read_n as u64;
                self.scratch.pop(); // strip '\n'
                if self.scratch.last() == Some(&b'\r') {
                    self.scratch.pop();
                }
                Ok(&self.scratch)
            }
        }
    }

    fn read_line_ascii(&mut self) -> QpeekResult<String> {
        let b = self.read_line_into_scratch()?;
        std::str::from_utf8(b)
            .map(ToString::to_string)
            .map_err(|_| QpeekError::engine("Pickle", "Non-ASCII bytes in numeric/key opcode"))
    }

    fn read_line_utf8(&mut self) -> QpeekResult<String> {
        let b = self.read_line_into_scratch()?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
}

fn chunk_kv_pairs(items: Vec<VmVal>) -> QpeekResult<Vec<(VmVal, VmVal)>> {
    if items.len() % 2 != 0 {
        return Err(QpeekError::engine(
            "Pickle",
            "Odd number of elements in DICT / SETITEMS mark slice",
        ));
    }
    let mut out = Vec::with_capacity(items.len() / 2);
    let mut iter = items.into_iter();
    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
        out.push((k, v));
    }
    Ok(out)
}

fn decode_twos_complement_le(bytes: &[u8]) -> VmVal {
    if bytes.is_empty() {
        return VmVal::Int(0);
    }
    if bytes.len() <= 8 {
        let negative = (bytes[bytes.len() - 1] & 0x80) != 0;
        let mut buf = if negative { [0xFFu8; 8] } else { [0x00u8; 8] };
        buf[..bytes.len()].copy_from_slice(bytes);
        return VmVal::Int(i64::from_le_bytes(buf));
    }
    if bytes.len() <= 16 {
        let negative = (bytes[bytes.len() - 1] & 0x80) != 0;
        let mut buf = if negative { [0xFFu8; 16] } else { [0x00u8; 16] };
        buf[..bytes.len()].copy_from_slice(bytes);
        return VmVal::BigInt(i128::from_le_bytes(buf).to_string());
    }
    VmVal::BigInt(format!("0x({}B_int)", bytes.len()))
}

fn decode_latin1_or_utf8(bytes: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(bytes) {
        return s.to_string();
    }
    // Preserve 1:1 byte values in Latin-1 chars (needed if `_codecs.encode(..., 'latin1')` follows)
    bytes.iter().map(|&b| char::from(b)).collect()
}

fn unescape_py_string(raw: &[u8]) -> String {
    let s = String::from_utf8_lossy(raw);
    let trimmed = s.trim();
    let inner = if (trimmed.starts_with('\'') && trimmed.ends_with('\''))
        || (trimmed.starts_with('"') && trimmed.ends_with('"'))
    {
        if trimmed.len() >= 2 {
            &trimmed[1..trimmed.len() - 1]
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some('\'') => out.push('\''),
            Some('"') => out.push('"'),
            Some('x') => {
                let h1 = chars.next();
                let h2 = chars.next();
                if let (Some(a), Some(b)) = (h1, h2) {
                    let hex = [a as u8, b as u8];
                    if let Ok(hex_str) = std::str::from_utf8(&hex) {
                        if let Ok(byte) = u8::from_str_radix(hex_str, 16) {
                            out.push(char::from(byte));
                            continue;
                        }
                    }
                }
            }
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// Intercepts Python built-in reducers, NumPy `1.x/2.x` constructors, datetime/Timestamp constructors,
/// and falls back cleanly to `VmVal::Object(PyObjectInstance)` for Pandas & user-defined classes.
fn apply_callable(
    callable: &VmVal,
    args: Vec<VmVal>,
    kwargs: Vec<(String, VmVal)>,
) -> QpeekResult<VmVal> {
    let VmVal::Global { module, name } = callable else {
        let mut obj = PyObjectInstance::new("<callable>".to_string(), format!("{callable:?}"), args);
        obj.kwargs = kwargs;
        return Ok(VmVal::Object(Rc::new(RefCell::new(obj))));
    };

    let m = module.as_str();
    let n = name.as_str();

    // 1. Python `builtins` / `__builtin__` / `_codecs` / `copyreg`
    if matches!(m, "builtins" | "__builtin__") {
        match n {
            "slice" => {
                let start = args.first().and_then(VmVal::as_i64);
                let stop = args.get(1).and_then(VmVal::as_i64);
                let step = args.get(2).and_then(VmVal::as_i64);
                return Ok(VmVal::Slice { start, stop, step });
            }
            "range" | "xrange" => {
                let (start, stop, step) = match args.len() {
                    1 => (0, args[0].as_i64().unwrap_or(0), 1),
                    2 => (
                        args[0].as_i64().unwrap_or(0),
                        args[1].as_i64().unwrap_or(0),
                        1,
                    ),
                    _ => (
                        args.first().and_then(VmVal::as_i64).unwrap_or(0),
                        args.get(1).and_then(VmVal::as_i64).unwrap_or(0),
                        args.get(2).and_then(VmVal::as_i64).unwrap_or(1),
                    ),
                };
                return Ok(VmVal::Range { start, stop, step });
            }
            "getattr" => {
                if let (Some(target), Some(attr)) = (args.first(), args.get(1).and_then(VmVal::as_str))
                {
                    if let VmVal::Global {
                        module: tm,
                        name: tn,
                    } = target
                    {
                        return Ok(VmVal::Global {
                            module: tm.clone(),
                            name: format!("{tn}.{attr}"),
                        });
                    }
                }
            }
            "bytearray" | "bytes" => {
                if let Some(VmVal::Bytes(b)) = args.first() {
                    return Ok(VmVal::Bytes(b.clone()));
                }
                if let Some(VmVal::FileBytes(r)) = args.first() {
                    return Ok(VmVal::FileBytes(r.clone()));
                }
                if args.is_empty() {
                    return Ok(VmVal::Bytes(Arc::new(Vec::new())));
                }
            }
            "set" | "frozenset" => {
                let items = args
                    .first()
                    .and_then(VmVal::as_tuple_or_list_vec)
                    .unwrap_or_default();
                return Ok(VmVal::Set(Rc::new(RefCell::new(items))));
            }
            "dict" => {
                return Ok(VmVal::Dict(Rc::new(RefCell::new(Vec::new()))));
            }
            "list" => {
                let items = args
                    .first()
                    .and_then(VmVal::as_tuple_or_list_vec)
                    .unwrap_or_default();
                return Ok(VmVal::List(Rc::new(RefCell::new(items))));
            }
            "complex" => {
                let re = args.first().map(vm_to_f64).unwrap_or(0.0);
                let im = args.get(1).map(vm_to_f64).unwrap_or(0.0);
                return Ok(VmVal::string(format!("{re}+{im}j")));
            }
            _ => {}
        }
    }

    // `_codecs.encode(latin1_str, 'latin1')` -> raw Bytes (Protocol 2 Python2->3 bridge)
    if matches!(m, "_codecs" | "codecs") && n == "encode" {
        if let Some(s) = args.first().and_then(VmVal::as_str) {
            let enc = args.get(1).and_then(VmVal::as_str).unwrap_or("utf-8");
            if enc.eq_ignore_ascii_case("latin1") || enc.eq_ignore_ascii_case("latin-1") {
                let raw: Vec<u8> = s.chars().map(|c| c as u8).collect();
                return Ok(VmVal::Bytes(Arc::new(raw)));
            }
            return Ok(VmVal::Bytes(Arc::new(s.as_bytes().to_vec())));
        }
    }

    // `copy_reg._reconstructor(cls, base, state)` / `copyreg._reconstructor`
    if matches!(m, "copy_reg" | "copyreg") && n == "_reconstructor" {
        if let Some(cls) = args.first() {
            let obj = apply_callable(cls, Vec::new(), Vec::new())?;
            if let Some(state) = args.get(2) {
                if !matches!(state, VmVal::None) {
                    apply_build(&obj, state.clone())?;
                }
            }
            return Ok(obj);
        }
    }

    // `collections.OrderedDict`
    if m == "collections" && n == "OrderedDict" {
        let mut pairs = Vec::new();
        if let Some(seq) = args.first().and_then(VmVal::as_tuple_or_list_vec) {
            for item in seq {
                if let Some(mut kv) = item.as_tuple_or_list_vec() {
                    if kv.len() == 2 {
                        let v = kv.pop().unwrap();
                        let k = kv.pop().unwrap();
                        pairs.push((k, v));
                    }
                }
            }
        }
        return Ok(VmVal::Dict(Rc::new(RefCell::new(pairs))));
    }

    // Python standard `datetime.date` / `datetime.datetime`
    if m == "datetime" && (n == "date" || n == "datetime") {
        if let Some(iso) = decode_py_datetime_args(n, &args) {
            return Ok(VmVal::string(iso));
        }
    }

    // 2. NumPy 1.x (`numpy.core.*`) & NumPy 2.x (`numpy._core.*` / `numpy`)
    if is_numpy_module(m) {
        match n {
            "dtype" => return Ok(construct_numpy_dtype(&args)),
            "_reconstruct" | "ndarray" => return Ok(construct_numpy_reconstruct(&args)),
            "_frombuffer" => return construct_numpy_frombuffer(&args),
            "scalar" => return Ok(construct_numpy_scalar(&args)),
            _ => {}
        }
    }

    // 3. Pandas `<NA>` singleton
    if m.starts_with("pandas") && (n == "NAType" || n == "_nat_unpickle") {
        return Ok(VmVal::None);
    }

    // 4. Default: preserve full class & constructor arguments as `PyObjectInstance`
    // (interpreted by `pandas.rs` for DataFrame/Series/Index/MultiIndex/ExtensionArray,
    // or safely degraded to a field dictionary table for unknown user classes!)
    let mut obj = PyObjectInstance::new(module.clone(), name.clone(), args);
    obj.kwargs = kwargs;
    Ok(VmVal::Object(Rc::new(RefCell::new(obj))))
}

fn apply_build(target: &VmVal, state: VmVal) -> QpeekResult<()> {
    match target {
        VmVal::NumpyDtype(rc) => {
            apply_numpy_dtype_build(&mut rc.borrow_mut(), &state);
            Ok(())
        }
        VmVal::NumpyArray(rc) => apply_numpy_array_build(&mut rc.borrow_mut(), state),
        VmVal::Object(rc) => {
            let mut obj = rc.borrow_mut();
            // Python default `BUILD` accepts either `state` OR `(dict_state, slot_state_dict)`
            obj.state = Some(state);
            Ok(())
        }
        VmVal::Dict(rc) => {
            if let VmVal::Dict(src) = state {
                rc.borrow_mut().extend(src.borrow().iter().cloned());
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn vm_to_f64(v: &VmVal) -> f64 {
    match v {
        VmVal::Float(f) => *f,
        VmVal::Int(i) => *i as f64,
        _ => 0.0,
    }
}

fn decode_py_datetime_args(kind: &str, args: &[VmVal]) -> Option<String> {
    if let Some(VmVal::Bytes(b)) = args.first() {
        if kind == "date" && b.len() == 4 {
            let year = u16::from_be_bytes([b[0], b[1]]);
            let month = b[2];
            let day = b[3];
            return Some(format!("{year:04}-{month:02}-{day:02}"));
        }
        if kind == "datetime" && b.len() >= 10 {
            let year = u16::from_be_bytes([b[0], b[1]]);
            let month = b[2];
            let day = b[3];
            let hour = b[4];
            let minute = b[5];
            let second = b[6];
            let us = (u32::from(b[7]) << 16) | (u32::from(b[8]) << 8) | u32::from(b[9]);
            if us == 0 {
                return Some(format!(
                    "{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}"
                ));
            }
            return Some(format!(
                "{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}.{us:06}"
            ));
        }
    }
    // Or integer constructor `datetime(2026, 12, 4, ...)`
    if args.len() >= 3 {
        let y = args[0].as_i64()?;
        let m = args[1].as_i64()?;
        let d = args[2].as_i64()?;
        if kind == "date" || args.len() == 3 {
            return Some(format!("{y:04}-{m:02}-{d:02}"));
        }
        let hh = args.get(3).and_then(VmVal::as_i64).unwrap_or(0);
        let mm = args.get(4).and_then(VmVal::as_i64).unwrap_or(0);
        let ss = args.get(5).and_then(VmVal::as_i64).unwrap_or(0);
        return Some(format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02}"));
    }
    None
}
