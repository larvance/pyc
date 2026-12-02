//! Phase 33 Serialization, Logging & Arbitrary-Precision Decimal Stdlib (100% pure safe Rust):
//! - `pickle` / `_pickle`: Protocols 0–5 binary wire-compatible with CPython 3.14 (frames,
//!   memoization, BigInt `LONG1`/`LONG4`, containers, `__reduce__`/`__reduce_ex__`/`__getstate__`/
//!   `__setstate__`, class/function global resolution, `PickleBuffer`).
//! - `logging`: `Logger` hierarchy & propagation, `LogRecord`, `Formatter`, `Filter`, `Handler`,
//!   `StreamHandler`, `FileHandler`, `NullHandler`, `basicConfig`, thread-safe locks.
//! - `decimal` / `_decimal`: IEEE 754-2008 / IBM General Decimal Arithmetic (`Decimal`, `Context`,
//!   all 8 rounding modes, `getcontext`/`setcontext`/`localcontext`, `quantize`, `sqrt`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};

use num_bigint::{BigInt, BigUint, Sign};
use num_traits::{One, Signed, ToPrimitive, Zero};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, with_rt};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_i64, as_str_exact, collect_seq, ensure_exc_subclass, extract_payload,
    kw_get, make_fn, make_module, make_native_obj, make_native_obj_with, pin, py_bytes_val,
    py_dict_val, py_int_val, py_list_val, py_not_implemented, py_str_val, py_tuple_val, raise_exc,
};

// =========================================================================
// PART 1: `pickle` / `_pickle` (Protocols 0–5, CPython 3.14 Wire-Compatible)
// =========================================================================

const HIGHEST_PROTOCOL: i64 = 5;
const DEFAULT_PROTOCOL: i64 = 4;

// Standard CPython pickle opcodes
const OP_MARK: u8 = b'(';
const OP_STOP: u8 = b'.';
const OP_POP: u8 = b'0';
const OP_POP_MARK: u8 = b'1';
const OP_DUP: u8 = b'2';
const OP_FLOAT: u8 = b'F';
const OP_INT: u8 = b'I';
const OP_BININT: u8 = b'J';
const OP_BININT1: u8 = b'K';
const OP_LONG: u8 = b'L';
const OP_BININT2: u8 = b'M';
const OP_NONE: u8 = b'N';
const OP_REDUCE: u8 = b'R';
const OP_STRING: u8 = b'S';
const OP_BINSTRING: u8 = b'T';
const OP_SHORT_BINSTRING: u8 = b'U';
const OP_UNICODE: u8 = b'V';
const OP_BINUNICODE: u8 = b'X';
const OP_APPEND: u8 = b'a';
const OP_BUILD: u8 = b'b';
const OP_GLOBAL: u8 = b'c';
const OP_DICT: u8 = b'd';
const OP_EMPTY_DICT: u8 = b'}';
const OP_APPENDS: u8 = b'e';
const OP_GET: u8 = b'g';
const OP_BINGET: u8 = b'h';
const OP_INST: u8 = b'i';
const OP_LONG_BINGET: u8 = b'j';
const OP_LIST: u8 = b'l';
const OP_EMPTY_LIST: u8 = b']';
const OP_OBJ: u8 = b'o';
const OP_PUT: u8 = b'p';
const OP_BINPUT: u8 = b'q';
const OP_LONG_BINPUT: u8 = b'r';
const OP_SETITEM: u8 = b's';
const OP_TUPLE: u8 = b't';
const OP_EMPTY_TUPLE: u8 = b')';
const OP_SETITEMS: u8 = b'u';
const OP_BINFLOAT: u8 = b'G';
const OP_PROTO: u8 = 0x80;
const OP_NEWOBJ: u8 = 0x81;
const OP_TUPLE1: u8 = 0x85;
const OP_TUPLE2: u8 = 0x86;
const OP_TUPLE3: u8 = 0x87;
const OP_NEWTRUE: u8 = 0x88;
const OP_NEWFALSE: u8 = 0x89;
const OP_LONG1: u8 = 0x8a;
const OP_LONG4: u8 = 0x8b;
const OP_BINBYTES: u8 = b'B';
const OP_SHORT_BINBYTES: u8 = b'C';
const OP_SHORT_BINUNICODE: u8 = 0x8c;
const OP_BINUNICODE8: u8 = 0x8d;
const OP_BINBYTES8: u8 = 0x8e;
const OP_EMPTY_SET: u8 = 0x8f;
const OP_ADDITEMS: u8 = 0x90;
const OP_FROZENSET: u8 = 0x91;
const OP_NEWOBJ_EX: u8 = 0x92;
const OP_STACK_GLOBAL: u8 = 0x93;
const OP_MEMOIZE: u8 = 0x94;
const OP_FRAME: u8 = 0x95;
const OP_BYTEARRAY8: u8 = 0x96;
const OP_NEXT_BUFFER: u8 = 0x97;
const OP_READONLY_BUFFER: u8 = 0x98;

struct PickleBufferPayload(Arc<Mutex<Vec<u8>>>);

fn wrap_pickle_buffer(data: Vec<u8>) -> PyVal {
    let st = Arc::new(Mutex::new(data));
    let s = Arc::clone(&st);
    let raw_fn = make_fn("raw", move |_, _| {
        let b = s.lock().ok().map(|g| g.clone()).unwrap_or_default();
        py_bytes_val(b)
    });
    let s = Arc::clone(&st);
    let release_fn = make_fn("release", move |_, _| {
        if let Ok(mut g) = s.lock() {
            g.clear();
        }
        PyVal::NONE
    });
    let s = Arc::clone(&st);
    let bytes_fn = make_fn("__bytes__", move |_, _| {
        let b = s.lock().ok().map(|g| g.clone()).unwrap_or_default();
        py_bytes_val(b)
    });
    make_native_obj_with(
        "PickleBuffer",
        vec![
            ("raw".to_owned(), raw_fn),
            ("release".to_owned(), release_fn),
            ("__bytes__".to_owned(), bytes_fn),
        ],
        PickleBufferPayload(st),
    )
}

fn encode_bigint_twos_complement(n: &BigInt) -> Vec<u8> {
    if n.is_zero() {
        return Vec::new();
    }
    n.to_signed_bytes_le()
}

fn decode_bigint_twos_complement(bytes: &[u8]) -> BigInt {
    if bytes.is_empty() {
        return BigInt::zero();
    }
    BigInt::from_signed_bytes_le(bytes)
}

fn make_int_from_bigint(n: BigInt) -> PyVal {
    if let Some(i) = n.to_i64() {
        py_int_val(i)
    } else {
        pyc_rt::heap::alloc(PyObject::BigInt(n))
    }
}

struct Pickler {
    proto: i64,
    out: Vec<u8>,
    memo: HashMap<u32, usize>,
    buffers_cb: Option<PyVal>,
}

impl Pickler {
    fn new(proto: i64, buffers_cb: Option<PyVal>) -> Self {
        Self {
            proto,
            out: Vec::with_capacity(256),
            memo: HashMap::new(),
            buffers_cb,
        }
    }

    fn dump(&mut self, val: PyVal) -> Result<Vec<u8>, String> {
        if self.proto >= 2 {
            self.out.push(OP_PROTO);
            self.out.push(self.proto as u8);
        }
        let body_start = self.out.len();
        self.save(val)?;
        self.out.push(OP_STOP);

        if self.proto >= 4 {
            let body_len = (self.out.len() - body_start) as u64;
            let mut framed = Vec::with_capacity(self.out.len() + 9);
            framed.extend_from_slice(&self.out[..body_start]);
            framed.push(OP_FRAME);
            framed.extend_from_slice(&body_len.to_le_bytes());
            framed.extend_from_slice(&self.out[body_start..]);
            return Ok(framed);
        }
        Ok(std::mem::take(&mut self.out))
    }

    fn write_memoize(&mut self, oid: u32) {
        let idx = self.memo.len();
        self.memo.insert(oid, idx);
        if self.proto >= 4 {
            self.out.push(OP_MEMOIZE);
        } else if self.proto >= 1 {
            if idx < 256 {
                self.out.push(OP_BINPUT);
                self.out.push(idx as u8);
            } else {
                self.out.push(OP_LONG_BINPUT);
                self.out.extend_from_slice(&(idx as u32).to_le_bytes());
            }
        } else {
            self.out.push(OP_PUT);
            self.out.extend_from_slice(format!("{idx}\n").as_bytes());
        }
    }

    fn write_get(&mut self, idx: usize) {
        if self.proto >= 1 {
            if idx < 256 {
                self.out.push(OP_BINGET);
                self.out.push(idx as u8);
            } else {
                self.out.push(OP_LONG_BINGET);
                self.out.extend_from_slice(&(idx as u32).to_le_bytes());
            }
        } else {
            self.out.push(OP_GET);
            self.out.extend_from_slice(format!("{idx}\n").as_bytes());
        }
    }

    fn write_str(&mut self, s: &str) {
        let b = s.as_bytes();
        if self.proto >= 4 && b.len() < 256 {
            self.out.push(OP_SHORT_BINUNICODE);
            self.out.push(b.len() as u8);
            self.out.extend_from_slice(b);
        } else if self.proto >= 1 && b.len() <= u32::MAX as usize {
            self.out.push(OP_BINUNICODE);
            self.out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            self.out.extend_from_slice(b);
        } else if self.proto >= 4 {
            self.out.push(OP_BINUNICODE8);
            self.out.extend_from_slice(&(b.len() as u64).to_le_bytes());
            self.out.extend_from_slice(b);
        } else {
            self.out.push(OP_UNICODE);
            for ch in s.chars() {
                match ch {
                    '\\' => self.out.extend_from_slice(b"\\u005c"),
                    '\0' => self.out.extend_from_slice(b"\\u0000"),
                    '\n' => self.out.extend_from_slice(b"\\u000a"),
                    '\r' => self.out.extend_from_slice(b"\\u000d"),
                    c if c.is_ascii() => self.out.push(c as u8),
                    c => {
                        let cp = c as u32;
                        if cp <= 0xffff {
                            self.out
                                .extend_from_slice(format!("\\u{cp:04x}").as_bytes());
                        } else {
                            self.out
                                .extend_from_slice(format!("\\U{cp:08x}").as_bytes());
                        }
                    }
                }
            }
            self.out.push(b'\n');
        }
    }

    fn write_bytes(&mut self, b: &[u8]) {
        if self.proto >= 3 {
            if b.len() < 256 {
                self.out.push(OP_SHORT_BINBYTES);
                self.out.push(b.len() as u8);
            } else if b.len() <= u32::MAX as usize {
                self.out.push(OP_BINBYTES);
                self.out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            } else {
                self.out.push(OP_BINBYTES8);
                self.out.extend_from_slice(&(b.len() as u64).to_le_bytes());
            }
            self.out.extend_from_slice(b);
        } else {
            // Protocols 0-2 encode bytes via `_codecs.encode(latin1_str, 'latin1')`.
            self.write_global("_codecs", "encode");
            let latin: String = b.iter().map(|&x| char::from(x)).collect();
            if self.proto >= 2 {
                self.write_str(&latin);
                self.write_str("latin1");
                self.out.push(OP_TUPLE2);
            } else {
                self.out.push(OP_MARK);
                self.write_str(&latin);
                self.write_str("latin1");
                self.out.push(OP_TUPLE);
            }
            self.out.push(OP_REDUCE);
        }
    }

    fn write_global(&mut self, module: &str, name: &str) {
        if self.proto >= 4 {
            self.write_str(module);
            self.write_str(name);
            self.out.push(OP_STACK_GLOBAL);
        } else {
            self.out.push(OP_GLOBAL);
            self.out.extend_from_slice(module.as_bytes());
            self.out.push(b'\n');
            self.out.extend_from_slice(name.as_bytes());
            self.out.push(b'\n');
        }
    }

    fn write_int(&mut self, n: i64) {
        if self.proto >= 1 {
            if (0..=255).contains(&n) {
                self.out.push(OP_BININT1);
                self.out.push(n as u8);
            } else if (0..=65_535).contains(&n) {
                self.out.push(OP_BININT2);
                self.out.extend_from_slice(&(n as u16).to_le_bytes());
            } else if i32::try_from(n).is_ok() {
                self.out.push(OP_BININT);
                self.out.extend_from_slice(&(n as i32).to_le_bytes());
            } else {
                self.write_bigint(&BigInt::from(n));
            }
        } else {
            self.out.push(OP_INT);
            self.out.extend_from_slice(format!("{n}\n").as_bytes());
        }
    }

    fn write_bigint(&mut self, n: &BigInt) {
        if self.proto >= 2 {
            let bytes = encode_bigint_twos_complement(n);
            if bytes.len() < 256 {
                self.out.push(OP_LONG1);
                self.out.push(bytes.len() as u8);
            } else {
                self.out.push(OP_LONG4);
                self.out
                    .extend_from_slice(&(bytes.len() as i32).to_le_bytes());
            }
            self.out.extend_from_slice(&bytes);
        } else {
            self.out.push(OP_LONG);
            self.out.extend_from_slice(format!("{n}L\n").as_bytes());
        }
    }

    fn save(&mut self, val: PyVal) -> Result<(), String> {
        if val.is_none() {
            self.out.push(OP_NONE);
            return Ok(());
        }
        if let Some(b) = val.as_bool() {
            if self.proto >= 2 {
                self.out.push(if b { OP_NEWTRUE } else { OP_NEWFALSE });
            } else {
                self.out
                    .extend_from_slice(if b { b"I01\n" } else { b"I00\n" });
            }
            return Ok(());
        }
        if let Some(n) = val.as_inline_int() {
            self.write_int(n);
            return Ok(());
        }
        if let Some(f) = val.as_float() {
            if self.proto >= 1 {
                self.out.push(OP_BINFLOAT);
                self.out.extend_from_slice(&f.to_bits().to_be_bytes());
            } else {
                self.out.push(OP_FLOAT);
                self.out.extend_from_slice(format!("{f:?}\n").as_bytes());
            }
            return Ok(());
        }

        let Some(oid) = val.as_obj() else {
            return Err("cannot pickle non-object sentinel".to_owned());
        };
        if let Some(&idx) = self.memo.get(&oid.0) {
            self.write_get(idx);
            return Ok(());
        }

        // Check `PickleBuffer` first for protocol 5 out-of-band buffers!
        if let Some(pb) = extract_payload::<PickleBufferPayload>(val) {
            let raw = pb.0.lock().ok().map(|g| g.clone()).unwrap_or_default();
            if self.proto >= 5
                && let Some(cb) = self.buffers_cb
            {
                let _ = ops::call_value(cb, &[val], &[]);
                if ops::has_exc() {
                    ops::clear_exc();
                    return Err("buffer_callback raised an exception".to_owned());
                }
                self.out.push(OP_NEXT_BUFFER);
                return Ok(());
            }
            self.write_bytes(&raw);
            self.write_memoize(oid.0);
            return Ok(());
        }

        enum Snap {
            BigInt(BigInt),
            Str(String),
            Bytes(Vec<u8>),
            ListRef,
            Tuple(Vec<PyVal>),
            Dict(Vec<(PyVal, PyVal)>),
            Set(Vec<PyVal>),
            Class(String),
            Func(String),
            InstanceRaw {
                cls: PyVal,
                shape_id: u32,
                slots: Vec<PyVal>,
            },
            Unsupported(String),
        }

        let snap = pyc_rt::arena::with_obj(oid, |o| match o {
            PyObject::BigInt(bi) => Snap::BigInt(bi.clone()),
            PyObject::Str(s) => Snap::Str(s.to_owned_string()),
            PyObject::Bytes(b) => Snap::Bytes(b.clone()),
            PyObject::List(_) => Snap::ListRef,
            PyObject::Tuple(t) => Snap::Tuple(t.clone()),
            PyObject::Dict(d) => Snap::Dict(d.iter_pairs().collect()),
            PyObject::Set(s) => Snap::Set(s.iter_items().collect()),
            PyObject::Class(c) => Snap::Class(c.name.clone()),
            PyObject::Func(f) => Snap::Func(f.name.clone()),
            PyObject::Instance(inst) => Snap::InstanceRaw {
                cls: inst.class,
                shape_id: inst.shape_id,
                slots: inst.slots.clone(),
            },
            _ => Snap::Unsupported("object".to_owned()),
        })
        .unwrap_or_else(|| Snap::Unsupported("object".to_owned()));

        match snap {
            Snap::BigInt(bi) => {
                self.write_bigint(&bi);
            }
            Snap::Str(s) => {
                self.write_str(&s);
                self.write_memoize(oid.0);
            }
            Snap::Bytes(b) => {
                if self.proto < 3 {
                    self.write_global("_codecs", "encode");
                    self.out.push(OP_MARK);
                    let latin: String = b.iter().map(|&x| char::from(x)).collect();
                    self.write_str(&latin);
                    self.write_str("latin1");
                    self.out.push(OP_TUPLE);
                    self.out.push(OP_REDUCE);
                } else {
                    self.write_bytes(&b);
                }
                self.write_memoize(oid.0);
            }
            Snap::ListRef => {
                let items = pyc_rt::list_storage::list_to_vals_in_rt(oid).unwrap_or_default();
                if self.proto >= 1 {
                    self.out.push(OP_EMPTY_LIST);
                } else {
                    self.out.push(OP_MARK);
                    self.out.push(OP_LIST);
                }
                self.write_memoize(oid.0);
                if !items.is_empty() {
                    if self.proto >= 1 {
                        self.out.push(OP_MARK);
                        for it in items {
                            self.save(it)?;
                        }
                        self.out.push(OP_APPENDS);
                    } else {
                        for it in items {
                            self.save(it)?;
                            self.out.push(OP_APPEND);
                        }
                    }
                }
            }
            Snap::Tuple(items) => {
                if items.is_empty() {
                    if self.proto >= 1 {
                        self.out.push(OP_EMPTY_TUPLE);
                    } else {
                        self.out.push(OP_MARK);
                        self.out.push(OP_TUPLE);
                    }
                } else if self.proto >= 2 && items.len() <= 3 {
                    for it in &items {
                        self.save(*it)?;
                    }
                    self.out.push(match items.len() {
                        1 => OP_TUPLE1,
                        2 => OP_TUPLE2,
                        _ => OP_TUPLE3,
                    });
                    self.write_memoize(oid.0);
                } else {
                    self.out.push(OP_MARK);
                    for it in items {
                        self.save(it)?;
                    }
                    self.out.push(OP_TUPLE);
                    self.write_memoize(oid.0);
                }
            }
            Snap::Dict(pairs) => {
                if self.proto >= 1 {
                    self.out.push(OP_EMPTY_DICT);
                } else {
                    self.out.push(OP_MARK);
                    self.out.push(OP_DICT);
                }
                self.write_memoize(oid.0);
                if !pairs.is_empty() {
                    if self.proto >= 1 {
                        self.out.push(OP_MARK);
                        for (k, v) in pairs {
                            self.save(k)?;
                            self.save(v)?;
                        }
                        self.out.push(OP_SETITEMS);
                    } else {
                        for (k, v) in pairs {
                            self.save(k)?;
                            self.save(v)?;
                            self.out.push(OP_SETITEM);
                        }
                    }
                }
            }
            Snap::Set(items) => {
                if self.proto >= 4 {
                    self.out.push(OP_EMPTY_SET);
                    self.write_memoize(oid.0);
                    if !items.is_empty() {
                        self.out.push(OP_MARK);
                        for it in items {
                            self.save(it)?;
                        }
                        self.out.push(OP_ADDITEMS);
                    }
                } else {
                    self.write_global("builtins", "set");
                    self.out.push(OP_MARK);
                    let lst = py_list_val(items);
                    self.save(lst)?;
                    self.out.push(OP_TUPLE);
                    self.out.push(OP_REDUCE);
                    self.write_memoize(oid.0);
                }
            }
            Snap::Class(name) | Snap::Func(name) => {
                self.write_global("__main__", &name);
                self.write_memoize(oid.0);
            }
            Snap::InstanceRaw {
                cls,
                shape_id,
                slots,
            } => {
                let cls_name = cls
                    .as_obj()
                    .and_then(|cid| {
                        pyc_rt::arena::with_obj(cid, |co| match co {
                            PyObject::Class(c) => Some(c.name.clone()),
                            _ => None,
                        })
                        .flatten()
                    })
                    .unwrap_or_else(|| "object".to_owned());
                let names = pyc_rt::heap::with_shapes(|s| s.names(shape_id).to_vec());
                let attrs: Vec<(String, PyVal)> = names.into_iter().zip(slots).collect();
                // 1. Honor custom `__reduce_ex__` / `__reduce__` if defined on the user class!
                let custom_reduce = cls.as_obj().and_then(|cid| {
                    pyc_rt::heap::class_lookup_arena(cls, "__reduce_ex__")
                        .map(|m| (m, true))
                        .or_else(|| {
                            let _ = cid;
                            pyc_rt::heap::class_lookup_arena(cls, "__reduce__").map(|m| (m, false))
                        })
                });
                if let Some((rm, is_ex)) = custom_reduce {
                    let red = if is_ex {
                        ops::call_value(rm, &[val, py_int_val(self.proto)], &[])
                    } else {
                        ops::call_value(rm, &[val], &[])
                    };
                    if ops::has_exc() {
                        ops::clear_exc();
                        return Err("__reduce__ raised an exception".to_owned());
                    }
                    let elems = collect_seq(red);
                    if elems.len() >= 2 {
                        self.save(elems[0])?;
                        self.save(elems[1])?;
                        self.out.push(OP_REDUCE);
                        self.write_memoize(oid.0);
                        if let Some(&state_v) = elems.get(2)
                            && !state_v.is_none()
                        {
                            self.save(state_v)?;
                            self.out.push(OP_BUILD);
                        }
                        return Ok(());
                    }
                }
                // 2. Standard class instance pickling (`NEWOBJ` + optional `__getstate__`/dict `BUILD`).
                let state_val =
                    if let Some(gs) = pyc_rt::heap::class_lookup_arena(cls, "__getstate__") {
                        let sv = ops::call_value(gs, &[val], &[]);
                        if ops::has_exc() {
                            ops::clear_exc();
                            return Err("__getstate__ raised an exception".to_owned());
                        }
                        sv
                    } else {
                        let pairs: Vec<(PyVal, PyVal)> =
                            attrs.into_iter().map(|(k, v)| (py_str_val(k), v)).collect();
                        py_dict_val(pairs)
                    };
                if self.proto >= 2 {
                    self.write_global("__main__", &cls_name);
                    self.out.push(OP_EMPTY_TUPLE);
                    self.out.push(OP_NEWOBJ);
                } else {
                    self.write_global("copyreg", "_reconstructor");
                    self.out.push(OP_MARK);
                    self.write_global("__main__", &cls_name);
                    self.write_global("builtins", "object");
                    self.out.push(OP_NONE);
                    self.out.push(OP_TUPLE);
                    self.out.push(OP_REDUCE);
                }
                self.write_memoize(oid.0);
                if !state_val.is_none() {
                    self.save(state_val)?;
                    self.out.push(OP_BUILD);
                }
            }
            Snap::Unsupported(t) => {
                return Err(format!("can't pickle {t} objects"));
            }
        }
        Ok(())
    }
}

struct Unpickler<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<PyVal>,
    marks: Vec<usize>,
    memo: HashMap<usize, PyVal>,
    buffers: Vec<PyVal>,
    buf_idx: usize,
}

impl<'a> Unpickler<'a> {
    fn new(data: &'a [u8], buffers: Vec<PyVal>) -> Self {
        Self {
            data,
            pos: 0,
            stack: Vec::with_capacity(32),
            marks: Vec::new(),
            memo: HashMap::new(),
            buffers,
            buf_idx: 0,
        }
    }

    fn read_byte(&mut self) -> Result<u8, String> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| "Ran out of input".to_owned())?;
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "pickle length overflow".to_owned())?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| "Ran out of input".to_owned())?;
        self.pos = end;
        Ok(slice)
    }

    fn read_line_bytes(&mut self) -> Result<&'a [u8], String> {
        let start = self.pos;
        while self.pos < self.data.len() {
            if self.data[self.pos] == b'\n' {
                let mut end = self.pos;
                self.pos += 1;
                if end > start && self.data[end - 1] == b'\r' {
                    end -= 1;
                }
                return Ok(&self.data[start..end]);
            }
            self.pos += 1;
        }
        Err("Ran out of input reading pickle line".to_owned())
    }

    fn read_line(&mut self) -> Result<String, String> {
        let raw = self.read_line_bytes()?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn pop(&mut self) -> Result<PyVal, String> {
        self.stack
            .pop()
            .ok_or_else(|| "pickle stack underflow".to_owned())
    }

    fn pop_mark(&mut self) -> Result<Vec<PyVal>, String> {
        let mark = self
            .marks
            .pop()
            .ok_or_else(|| "pickle mark stack underflow".to_owned())?;
        Ok(self.stack.split_off(mark))
    }

    fn resolve_global(module: &str, name: &str) -> Result<PyVal, String> {
        // Handle `copyreg._reconstructor` built-in helper for protocol 0/1 class instances!
        if (module == "copyreg" || module == "copy_reg") && name == "_reconstructor" {
            return Ok(make_fn("_reconstructor", |args, _| {
                if args.is_empty() {
                    return PyVal::NONE;
                }
                let cls = args[0];
                allocate_blank_instance(cls)
            }));
        }
        if module == "__builtin__" || module == "builtins" {
            if let Some(v) = with_rt(|rt| rt.builtins.get(name).copied()) {
                return Ok(v);
            }
            return Err(format!("Can't get attribute '{name}' on builtins"));
        }
        if module == "__main__" {
            if let Some(v) = with_rt(|rt| rt.globals.get(name).copied()) {
                return Ok(v);
            }
            if let Some(g) = pyc_rt::hooks::current_globals_frame() {
                let key = py_str_val(name);
                let val = ops::py_getitem(g, key);
                if !ops::has_exc() {
                    return Ok(val);
                }
                ops::clear_exc();
            }
            return Err(format!("Can't get attribute '{name}' on __main__"));
        }
        let mod_name = if module == "_codecs" {
            "codecs"
        } else {
            module
        };
        let mod_val = pyc_rt::hooks::import_module_full(mod_name);
        if ops::has_exc() {
            ops::clear_exc();
            return Err(format!("No module named '{module}'"));
        }
        let mut cur = mod_val;
        for part in name.split('.') {
            cur = ops::py_getattr(cur, part);
            if ops::has_exc() {
                ops::clear_exc();
                return Err(format!("Can't get attribute '{name}' on module '{module}'"));
            }
        }
        Ok(cur)
    }

    fn load(&mut self) -> Result<PyVal, String> {
        loop {
            let op = self.read_byte()?;
            match op {
                OP_PROTO => {
                    let p = self.read_byte()?;
                    if i64::from(p) > HIGHEST_PROTOCOL {
                        return Err(format!("unsupported pickle protocol: {p}"));
                    }
                }
                OP_FRAME => {
                    let _ = self.read_exact(8)?;
                }
                OP_STOP => {
                    return self.pop();
                }
                OP_NONE => self.stack.push(PyVal::NONE),
                OP_NEWTRUE => self.stack.push(PyVal::TRUE),
                OP_NEWFALSE => self.stack.push(PyVal::FALSE),
                OP_INT => {
                    let line = self.read_line()?;
                    if line == "01" {
                        self.stack.push(PyVal::TRUE);
                    } else if line == "00" {
                        self.stack.push(PyVal::FALSE);
                    } else {
                        let n = line
                            .parse::<BigInt>()
                            .map_err(|_| format!("invalid pickle INT '{line}'"))?;
                        self.stack.push(make_int_from_bigint(n));
                    }
                }
                OP_BININT => {
                    let b: [u8; 4] = self.read_exact(4)?.try_into().map_err(|_| "bad BININT")?;
                    self.stack
                        .push(py_int_val(i64::from(i32::from_le_bytes(b))));
                }
                OP_BININT1 => {
                    let b = self.read_byte()?;
                    self.stack.push(py_int_val(i64::from(b)));
                }
                OP_BININT2 => {
                    let b: [u8; 2] = self.read_exact(2)?.try_into().map_err(|_| "bad BININT2")?;
                    self.stack
                        .push(py_int_val(i64::from(u16::from_le_bytes(b))));
                }
                OP_LONG => {
                    let line = self.read_line()?;
                    let trimmed = line.strip_suffix('L').unwrap_or(&line);
                    let n = trimmed
                        .parse::<BigInt>()
                        .map_err(|_| format!("invalid pickle LONG '{line}'"))?;
                    self.stack.push(make_int_from_bigint(n));
                }
                OP_LONG1 => {
                    let n = self.read_byte()? as usize;
                    let raw = self.read_exact(n)?;
                    self.stack
                        .push(make_int_from_bigint(decode_bigint_twos_complement(raw)));
                }
                OP_LONG4 => {
                    let b: [u8; 4] = self.read_exact(4)?.try_into().map_err(|_| "bad LONG4")?;
                    let n = i32::from_le_bytes(b);
                    if n < 0 {
                        return Err("negative LONG4 length".to_owned());
                    }
                    let raw = self.read_exact(n as usize)?;
                    self.stack
                        .push(make_int_from_bigint(decode_bigint_twos_complement(raw)));
                }
                OP_FLOAT => {
                    let line = self.read_line()?;
                    let f = line
                        .parse::<f64>()
                        .map_err(|_| format!("invalid pickle FLOAT '{line}'"))?;
                    self.stack.push(PyVal::from_float(f));
                }
                OP_BINFLOAT => {
                    let b: [u8; 8] = self.read_exact(8)?.try_into().map_err(|_| "bad BINFLOAT")?;
                    self.stack.push(PyVal::from_float(f64::from_be_bytes(b)));
                }
                OP_STRING => {
                    let line = self.read_line()?;
                    let s = unquote_pickle_string(&line);
                    self.stack.push(py_str_val(s));
                }
                OP_BINSTRING => {
                    let b: [u8; 4] = self
                        .read_exact(4)?
                        .try_into()
                        .map_err(|_| "bad BINSTRING")?;
                    let n = i32::from_le_bytes(b).max(0) as usize;
                    let raw = self.read_exact(n)?;
                    self.stack
                        .push(py_str_val(String::from_utf8_lossy(raw).into_owned()));
                }
                OP_SHORT_BINSTRING => {
                    let n = self.read_byte()? as usize;
                    let raw = self.read_exact(n)?;
                    self.stack
                        .push(py_str_val(String::from_utf8_lossy(raw).into_owned()));
                }
                OP_UNICODE => {
                    let raw = self.read_line_bytes()?;
                    let latin1: String = raw.iter().map(|&b| char::from(b)).collect();
                    self.stack
                        .push(py_str_val(decode_raw_unicode_escape(&latin1)));
                }
                OP_BINUNICODE => {
                    let b: [u8; 4] = self
                        .read_exact(4)?
                        .try_into()
                        .map_err(|_| "bad BINUNICODE")?;
                    let n = u32::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    let s = String::from_utf8(raw.to_vec())
                        .map_err(|e| format!("invalid UTF-8 in pickle: {e}"))?;
                    self.stack.push(py_str_val(s));
                }
                OP_SHORT_BINUNICODE => {
                    let n = self.read_byte()? as usize;
                    let raw = self.read_exact(n)?;
                    let s = String::from_utf8(raw.to_vec())
                        .map_err(|e| format!("invalid UTF-8 in pickle: {e}"))?;
                    self.stack.push(py_str_val(s));
                }
                OP_BINUNICODE8 => {
                    let b: [u8; 8] = self
                        .read_exact(8)?
                        .try_into()
                        .map_err(|_| "bad BINUNICODE8")?;
                    let n = u64::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    let s = String::from_utf8(raw.to_vec())
                        .map_err(|e| format!("invalid UTF-8 in pickle: {e}"))?;
                    self.stack.push(py_str_val(s));
                }
                OP_BINBYTES => {
                    let b: [u8; 4] = self.read_exact(4)?.try_into().map_err(|_| "bad BINBYTES")?;
                    let n = u32::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    self.stack.push(py_bytes_val(raw.to_vec()));
                }
                OP_SHORT_BINBYTES => {
                    let n = self.read_byte()? as usize;
                    let raw = self.read_exact(n)?;
                    self.stack.push(py_bytes_val(raw.to_vec()));
                }
                OP_BINBYTES8 => {
                    let b: [u8; 8] = self
                        .read_exact(8)?
                        .try_into()
                        .map_err(|_| "bad BINBYTES8")?;
                    let n = u64::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    self.stack.push(py_bytes_val(raw.to_vec()));
                }
                OP_BYTEARRAY8 => {
                    let b: [u8; 8] = self
                        .read_exact(8)?
                        .try_into()
                        .map_err(|_| "bad BYTEARRAY8")?;
                    let n = u64::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    self.stack.push(py_bytes_val(raw.to_vec()));
                }
                OP_MARK => self.marks.push(self.stack.len()),
                OP_POP => {
                    let _ = self.pop()?;
                }
                OP_POP_MARK => {
                    let _ = self.pop_mark()?;
                }
                OP_DUP => {
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on DUP".to_owned())?;
                    self.stack.push(top);
                }
                OP_EMPTY_LIST => self.stack.push(py_list_val(Vec::new())),
                OP_LIST => {
                    let items = self.pop_mark()?;
                    self.stack.push(py_list_val(items));
                }
                OP_APPEND => {
                    let item = self.pop()?;
                    let list = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on APPEND".to_owned())?;
                    let app = ops::py_getattr(list, "append");
                    if !ops::has_exc() {
                        let _ = ops::call_value(app, &[item], &[]);
                    }
                    if ops::has_exc() {
                        ops::clear_exc();
                    }
                }
                OP_APPENDS => {
                    let items = self.pop_mark()?;
                    let list = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on APPENDS".to_owned())?;
                    let app = ops::py_getattr(list, "append");
                    if !ops::has_exc() {
                        for it in items {
                            let _ = ops::call_value(app, &[it], &[]);
                            if ops::has_exc() {
                                ops::clear_exc();
                                break;
                            }
                        }
                    } else {
                        ops::clear_exc();
                    }
                }
                OP_EMPTY_TUPLE => self.stack.push(py_tuple_val(Vec::new())),
                OP_TUPLE => {
                    let items = self.pop_mark()?;
                    self.stack.push(py_tuple_val(items));
                }
                OP_TUPLE1 => {
                    let a = self.pop()?;
                    self.stack.push(py_tuple_val(vec![a]));
                }
                OP_TUPLE2 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(py_tuple_val(vec![a, b]));
                }
                OP_TUPLE3 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(py_tuple_val(vec![a, b, c]));
                }
                OP_EMPTY_DICT => self.stack.push(py_dict_val(Vec::new())),
                OP_DICT => {
                    let items = self.pop_mark()?;
                    let mut pairs = Vec::with_capacity(items.len() / 2);
                    for &[k, v] in items.as_chunks::<2>().0 {
                        pairs.push((k, v));
                    }
                    self.stack.push(py_dict_val(pairs));
                }
                OP_SETITEM => {
                    let val = self.pop()?;
                    let key = self.pop()?;
                    let dict = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on SETITEM".to_owned())?;
                    ops::py_setitem(dict, key, val);
                }
                OP_SETITEMS => {
                    let items = self.pop_mark()?;
                    let dict = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on SETITEMS".to_owned())?;
                    for &[k, v] in items.as_chunks::<2>().0 {
                        ops::py_setitem(dict, k, v);
                    }
                }
                OP_EMPTY_SET => {
                    self.stack
                        .push(pyc_rt::dict_storage::alloc_set_from_items(Vec::new()));
                }
                OP_ADDITEMS => {
                    let items = self.pop_mark()?;
                    let set_v = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on ADDITEMS".to_owned())?;
                    if let Some(sid) = set_v.as_obj() {
                        for it in items {
                            let _ = pyc_rt::dict_storage::set_add(sid, it);
                        }
                    }
                }
                OP_FROZENSET => {
                    let items = self.pop_mark()?;
                    self.stack
                        .push(pyc_rt::dict_storage::alloc_set_from_items(items));
                }
                OP_PUT => {
                    let idx = self
                        .read_line()?
                        .parse::<usize>()
                        .map_err(|_| "bad PUT index")?;
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on PUT".to_owned())?;
                    pin(top);
                    self.memo.insert(idx, top);
                }
                OP_BINPUT => {
                    let idx = self.read_byte()? as usize;
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on BINPUT".to_owned())?;
                    pin(top);
                    self.memo.insert(idx, top);
                }
                OP_LONG_BINPUT => {
                    let b: [u8; 4] = self
                        .read_exact(4)?
                        .try_into()
                        .map_err(|_| "bad LONG_BINPUT")?;
                    let idx = u32::from_le_bytes(b) as usize;
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on LONG_BINPUT".to_owned())?;
                    pin(top);
                    self.memo.insert(idx, top);
                }
                OP_MEMOIZE => {
                    let idx = self.memo.len();
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on MEMOIZE".to_owned())?;
                    pin(top);
                    self.memo.insert(idx, top);
                }
                OP_GET => {
                    let idx = self
                        .read_line()?
                        .parse::<usize>()
                        .map_err(|_| "bad GET index")?;
                    let v = *self
                        .memo
                        .get(&idx)
                        .ok_or_else(|| format!("memo key {idx} not found"))?;
                    self.stack.push(v);
                }
                OP_BINGET => {
                    let idx = self.read_byte()? as usize;
                    let v = *self
                        .memo
                        .get(&idx)
                        .ok_or_else(|| format!("memo key {idx} not found"))?;
                    self.stack.push(v);
                }
                OP_LONG_BINGET => {
                    let b: [u8; 4] = self
                        .read_exact(4)?
                        .try_into()
                        .map_err(|_| "bad LONG_BINGET")?;
                    let idx = u32::from_le_bytes(b) as usize;
                    let v = *self
                        .memo
                        .get(&idx)
                        .ok_or_else(|| format!("memo key {idx} not found"))?;
                    self.stack.push(v);
                }
                OP_GLOBAL => {
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    let obj = Self::resolve_global(&module, &name)?;
                    self.stack.push(obj);
                }
                OP_STACK_GLOBAL => {
                    let name = fmt::py_str(self.pop()?);
                    let module = fmt::py_str(self.pop()?);
                    let obj = Self::resolve_global(&module, &name)?;
                    self.stack.push(obj);
                }
                OP_REDUCE => {
                    let args_v = self.pop()?;
                    let func = self.pop()?;
                    let args = collect_seq(args_v);
                    let res = ops::call_value(func, &args, &[]);
                    if ops::has_exc() {
                        let emsg = fmt::py_str(ops::get_exc());
                        ops::clear_exc();
                        return Err(format!("pickle REDUCE call failed: {emsg}"));
                    }
                    self.stack.push(res);
                }
                OP_NEWOBJ => {
                    let args_v = self.pop()?;
                    let cls = self.pop()?;
                    let args = collect_seq(args_v);
                    let obj = construct_newobj(cls, &args, &[])?;
                    self.stack.push(obj);
                }
                OP_NEWOBJ_EX => {
                    let kwargs_v = self.pop()?;
                    let args_v = self.pop()?;
                    let cls = self.pop()?;
                    let args = collect_seq(args_v);
                    let mut kw = Vec::new();
                    if let Some(did) = kwargs_v.as_obj() {
                        let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                            PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                            _ => Vec::new(),
                        })
                        .unwrap_or_default();
                        for (k, v) in pairs {
                            kw.push((fmt::py_str(k), v));
                        }
                    }
                    let obj = construct_newobj(cls, &args, &kw)?;
                    self.stack.push(obj);
                }
                OP_INST => {
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    let args = self.pop_mark()?;
                    let cls = Self::resolve_global(&module, &name)?;
                    let inst = ops::call_value(cls, &args, &[]);
                    if ops::has_exc() {
                        ops::clear_exc();
                        return Err("pickle INST construction failed".to_owned());
                    }
                    self.stack.push(inst);
                }
                OP_OBJ => {
                    let mut items = self.pop_mark()?;
                    if items.is_empty() {
                        return Err("empty OBJ arguments".to_owned());
                    }
                    let cls = items.remove(0);
                    let inst = ops::call_value(cls, &items, &[]);
                    if ops::has_exc() {
                        ops::clear_exc();
                        return Err("pickle OBJ construction failed".to_owned());
                    }
                    self.stack.push(inst);
                }
                OP_BUILD => {
                    let state = self.pop()?;
                    let inst = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on BUILD".to_owned())?;
                    apply_build_state(inst, state)?;
                }
                OP_NEXT_BUFFER => {
                    let buf = *self
                        .buffers
                        .get(self.buf_idx)
                        .ok_or_else(|| "not enough out-of-band buffers".to_owned())?;
                    self.buf_idx += 1;
                    self.stack.push(buf);
                }
                OP_READONLY_BUFFER => {
                    // Leave buffer on top of stack cleanly.
                }
                other => {
                    return Err(format!("unsupported pickle opcode 0x{other:02x}"));
                }
            }
        }
    }
}

fn allocate_blank_instance(cls: PyVal) -> PyVal {
    pyc_rt::object_model::object_new(cls)
}

fn construct_newobj(cls: PyVal, args: &[PyVal], kw: &[(String, PyVal)]) -> Result<PyVal, String> {
    if let Some(new_m) = pyc_rt::heap::class_lookup_arena(cls, "__new__") {
        let mut call_args = Vec::with_capacity(args.len() + 1);
        call_args.push(cls);
        call_args.extend_from_slice(args);
        let obj = ops::call_value(new_m, &call_args, kw);
        if !ops::has_exc() {
            return Ok(obj);
        }
        ops::clear_exc();
    }
    Ok(allocate_blank_instance(cls))
}

fn apply_build_state(inst: PyVal, state: PyVal) -> Result<(), String> {
    if let Some(iid) = inst.as_obj() {
        let cls_opt = pyc_rt::arena::with_obj(iid, |o| match o {
            PyObject::Instance(i) => Some(i.class),
            _ => None,
        })
        .flatten();
        if let Some(cls) = cls_opt
            && let Some(setstate_m) = pyc_rt::heap::class_lookup_arena(cls, "__setstate__")
        {
            let _ = ops::call_value(setstate_m, &[inst, state], &[]);
            if ops::has_exc() {
                ops::clear_exc();
                return Err("__setstate__ failed".to_owned());
            }
            return Ok(());
        }
    }
    // Check `(dict_state, slot_state)` 2-tuple or plain dict state.
    let (dict_part, slot_part) = if let Some(sid) = state.as_obj() {
        pyc_rt::arena::with_obj(sid, |o| match o {
            PyObject::Tuple(t) if t.len() == 2 => (t[0], t[1]),
            _ => (state, PyVal::NONE),
        })
        .unwrap_or((state, PyVal::NONE))
    } else {
        (state, PyVal::NONE)
    };

    for part in [dict_part, slot_part] {
        if let Some(did) = part.as_obj() {
            let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
            for (k, v) in pairs {
                let kname = fmt::py_str(k);
                ops::py_setattr(inst, &kname, v);
                if ops::has_exc() {
                    ops::clear_exc();
                }
            }
        }
    }
    Ok(())
}

fn unquote_pickle_string(s: &str) -> String {
    let trimmed =
        if (s.starts_with('\'') && s.ends_with('\'')) || (s.starts_with('"') && s.ends_with('"')) {
            &s[1..s.len() - 1]
        } else {
            s
        };
    decode_raw_unicode_escape(trimmed)
}

fn decode_raw_unicode_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            match chars[i + 1] {
                'u' if i + 6 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 6].iter().collect();
                    if let Ok(cp) = u32::from_str_radix(&hex, 16)
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                        i += 6;
                        continue;
                    }
                }
                'U' if i + 10 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 10].iter().collect();
                    if let Ok(cp) = u32::from_str_radix(&hex, 16)
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                        i += 10;
                        continue;
                    }
                }
                'x' if i + 4 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 4].iter().collect();
                    if let Ok(cp) = u32::from_str_radix(&hex, 16)
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                        i += 4;
                        continue;
                    }
                }
                'n' => {
                    out.push('\n');
                    i += 2;
                    continue;
                }
                'r' => {
                    out.push('\r');
                    i += 2;
                    continue;
                }
                't' => {
                    out.push('\t');
                    i += 2;
                    continue;
                }
                '\\' => {
                    out.push('\\');
                    i += 2;
                    continue;
                }
                '\'' => {
                    out.push('\'');
                    i += 2;
                    continue;
                }
                '"' => {
                    out.push('"');
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

pub(crate) fn pickle_dumps_bytes(obj: PyVal) -> Result<Vec<u8>, String> {
    let mut p = Pickler::new(DEFAULT_PROTOCOL, None);
    p.dump(obj)
}

pub(crate) fn pickle_loads_bytes(data: &[u8]) -> Result<PyVal, String> {
    let mut u = Unpickler::new(data, Vec::new());
    u.load()
}

pub(crate) fn build_pickle_module(name: &str) -> PyVal {
    let pickle_err = ensure_exc_subclass("PickleError", "Exception");
    let pickling_err = ensure_exc_subclass("PicklingError", "PickleError");
    let unpickling_err = ensure_exc_subclass("UnpicklingError", "PickleError");

    let dumps_fn = make_fn("dumps", |args, kw| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "dumps() missing required argument 'obj'");
        };
        let proto = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "protocol"))
            .filter(|v| !v.is_none())
            .and_then(as_i64)
            .map_or(
                DEFAULT_PROTOCOL,
                |p| if p < 0 { HIGHEST_PROTOCOL } else { p },
            );
        if proto > HIGHEST_PROTOCOL {
            return raise_exc(
                "ValueError",
                format!("pickle protocol must be <= {HIGHEST_PROTOCOL}"),
            );
        }
        let buf_cb = kw_get(kw, "buffer_callback").filter(|v| !v.is_none());
        let mut p = Pickler::new(proto, buf_cb);
        match p.dump(obj) {
            Ok(bytes) => py_bytes_val(bytes),
            Err(e) => raise_exc("PicklingError", e),
        }
    });

    let loads_fn = make_fn("loads", |args, kw| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let buffers = kw_get(kw, "buffers")
            .filter(|v| !v.is_none())
            .map(collect_seq)
            .unwrap_or_default();
        let mut u = Unpickler::new(&data, buffers);
        match u.load() {
            Ok(val) => val,
            Err(e) => raise_exc("UnpicklingError", e),
        }
    });

    let dump_fn = make_fn("dump", |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "dump() requires obj and file");
        }
        let proto = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "protocol"))
            .filter(|v| !v.is_none())
            .and_then(as_i64)
            .map_or(
                DEFAULT_PROTOCOL,
                |p| if p < 0 { HIGHEST_PROTOCOL } else { p },
            );
        let buf_cb = kw_get(kw, "buffer_callback").filter(|v| !v.is_none());
        let mut p = Pickler::new(proto, buf_cb);
        let bytes = match p.dump(args[0]) {
            Ok(b) => b,
            Err(e) => return raise_exc("PicklingError", e),
        };
        let write_m = ops::py_getattr(args[1], "write");
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let _ = ops::call_value(write_m, &[py_bytes_val(bytes)], &[]);
        PyVal::NONE
    });

    let load_fn = make_fn("load", |args, kw| {
        let Some(&file_obj) = args.first() else {
            return raise_exc("TypeError", "load() missing required argument 'file'");
        };
        let read_m = ops::py_getattr(file_obj, "read");
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let raw_v = ops::call_value(read_m, &[], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let Some(data) = as_bytes_exact(raw_v) else {
            return raise_exc("TypeError", "file.read() must return bytes");
        };
        let buffers = kw_get(kw, "buffers")
            .filter(|v| !v.is_none())
            .map(collect_seq)
            .unwrap_or_default();
        let mut u = Unpickler::new(&data, buffers);
        match u.load() {
            Ok(val) => val,
            Err(e) => raise_exc("UnpicklingError", e),
        }
    });

    let pb_ctor = make_fn("PickleBuffer", |args, _| {
        let Some(&arg) = args.first() else {
            return raise_exc("TypeError", "PickleBuffer() missing buffer argument");
        };
        let bytes = as_bytes_exact(arg).unwrap_or_default();
        wrap_pickle_buffer(bytes)
    });

    make_module(
        name,
        vec![
            ("HIGHEST_PROTOCOL".to_owned(), py_int_val(HIGHEST_PROTOCOL)),
            ("DEFAULT_PROTOCOL".to_owned(), py_int_val(DEFAULT_PROTOCOL)),
            ("dumps".to_owned(), dumps_fn),
            ("loads".to_owned(), loads_fn),
            ("dump".to_owned(), dump_fn),
            ("load".to_owned(), load_fn),
            ("PickleBuffer".to_owned(), pb_ctor),
            ("PickleError".to_owned(), pickle_err),
            ("PicklingError".to_owned(), pickling_err),
            ("UnpicklingError".to_owned(), unpickling_err),
        ],
    )
}

// =========================================================================
// PART 2: `logging` (Hierarchical Loggers, Handlers, Formatters, Filters)
// =========================================================================

const LOG_NOTSET: i64 = 0;
const LOG_DEBUG: i64 = 10;
const LOG_INFO: i64 = 20;
const LOG_WARNING: i64 = 30;
const LOG_ERROR: i64 = 40;
const LOG_CRITICAL: i64 = 50;

fn level_to_name(level: i64) -> String {
    match level {
        LOG_NOTSET => "NOTSET".to_owned(),
        LOG_DEBUG => "DEBUG".to_owned(),
        LOG_INFO => "INFO".to_owned(),
        LOG_WARNING => "WARNING".to_owned(),
        LOG_ERROR => "ERROR".to_owned(),
        LOG_CRITICAL => "CRITICAL".to_owned(),
        other => format!("Level {other}"),
    }
}

fn name_to_level(v: PyVal) -> i64 {
    if let Some(n) = as_i64(v) {
        return n;
    }
    match fmt::py_str(v).to_ascii_uppercase().as_str() {
        "CRITICAL" | "FATAL" => LOG_CRITICAL,
        "ERROR" => LOG_ERROR,
        "WARNING" | "WARN" => LOG_WARNING,
        "INFO" => LOG_INFO,
        "DEBUG" => LOG_DEBUG,
        _ => LOG_NOTSET,
    }
}

struct FormatterState {
    fmt: String,
}
struct FormatterHandle(Arc<Mutex<FormatterState>>);

enum HandlerSink {
    Null,
    Stderr,
    Stream(PyVal),
    File(String),
}

struct HandlerState {
    level: i64,
    formatter: Option<Arc<Mutex<FormatterState>>>,
    filters: Vec<PyVal>,
    sink: HandlerSink,
}
struct HandlerHandle(Arc<Mutex<HandlerState>>);

struct LoggerInner {
    name: String,
    level: i64,
    propagate: bool,
    handlers: Vec<PyVal>,
    filters: Vec<PyVal>,
}

struct LoggerState {
    inner: Mutex<LoggerInner>,
}

fn logger_registry() -> &'static Mutex<HashMap<String, Arc<LoggerState>>> {
    static REG: OnceLock<Mutex<HashMap<String, Arc<LoggerState>>>> = OnceLock::new();
    REG.get_or_init(|| {
        let mut map = HashMap::new();
        map.insert(
            "root".to_owned(),
            Arc::new(LoggerState {
                inner: Mutex::new(LoggerInner {
                    name: "root".to_owned(),
                    level: LOG_WARNING,
                    propagate: true,
                    handlers: Vec::new(),
                    filters: Vec::new(),
                }),
            }),
        );
        Mutex::new(map)
    })
}

fn get_or_create_logger(name: &str) -> Arc<LoggerState> {
    let key = if name.is_empty() || name == "root" {
        "root".to_owned()
    } else {
        name.to_owned()
    };
    let reg = logger_registry();
    if let Ok(mut g) = reg.lock() {
        if let Some(existing) = g.get(&key) {
            return Arc::clone(existing);
        }
        let lg = Arc::new(LoggerState {
            inner: Mutex::new(LoggerInner {
                name: key.clone(),
                level: LOG_NOTSET,
                propagate: true,
                handlers: Vec::new(),
                filters: Vec::new(),
            }),
        });
        g.insert(key, Arc::clone(&lg));
        return lg;
    }
    Arc::new(LoggerState {
        inner: Mutex::new(LoggerInner {
            name: key,
            level: LOG_NOTSET,
            propagate: true,
            handlers: Vec::new(),
            filters: Vec::new(),
        }),
    })
}

fn parent_logger_name(name: &str) -> Option<String> {
    if name == "root" || name.is_empty() {
        return None;
    }
    match name.rfind('.') {
        Some(dot) => Some(name[..dot].to_owned()),
        None => Some("root".to_owned()),
    }
}

fn effective_level(lg: &Arc<LoggerState>) -> i64 {
    let mut cur = Arc::clone(lg);
    loop {
        let (lvl, name) = cur
            .inner
            .lock()
            .ok()
            .map(|g| (g.level, g.name.clone()))
            .unwrap_or((LOG_NOTSET, "root".to_owned()));
        if lvl != LOG_NOTSET {
            return lvl;
        }
        let Some(p_name) = parent_logger_name(&name) else {
            return LOG_NOTSET;
        };
        cur = get_or_create_logger(&p_name);
    }
}

fn format_log_message(msg: PyVal, args: &[PyVal]) -> String {
    let base = fmt::py_str(msg);
    if args.is_empty() {
        return base;
    }
    // Use Python `%` formatting (`ops::py_binop` Mod) cleanly!
    let rhs = if args.len() == 1 {
        args[0]
    } else {
        py_tuple_val(args.to_vec())
    };
    let formatted = ops::py_binop(ops::BINOP_MOD, py_str_val(&base), rhs);
    if ops::has_exc() {
        ops::clear_exc();
        base
    } else {
        fmt::py_str(formatted)
    }
}

fn format_record_with(
    fmt_str: &str,
    name: &str,
    level: i64,
    levelname: &str,
    message: &str,
) -> String {
    fmt_str
        .replace("%(levelname)s", levelname)
        .replace("%(name)s", name)
        .replace("%(message)s", message)
        .replace("%(levelno)d", &level.to_string())
        .replace("%(levelno)s", &level.to_string())
}

fn make_log_record_obj(name: &str, level: i64, msg: &str) -> PyVal {
    let levelname = level_to_name(level);
    let msg_s = msg.to_owned();
    let get_msg = make_fn("getMessage", move |_, _| py_str_val(msg_s.clone()));
    make_native_obj(
        "LogRecord",
        vec![
            ("name".to_owned(), py_str_val(name)),
            ("levelno".to_owned(), py_int_val(level)),
            ("levelname".to_owned(), py_str_val(levelname)),
            ("msg".to_owned(), py_str_val(msg)),
            ("message".to_owned(), py_str_val(msg)),
            ("getMessage".to_owned(), get_msg),
        ],
    )
}

fn passes_filters(filters: &[PyVal], record: PyVal, _rec_name: &str) -> bool {
    for &f in filters {
        let filter_m = ops::py_getattr(f, "filter");
        let res = if !ops::has_exc() {
            ops::call_value(filter_m, &[record], &[])
        } else {
            ops::clear_exc();
            ops::call_value(f, &[record], &[])
        };
        if ops::has_exc() {
            ops::clear_exc();
            return false;
        }
        if !ops::py_truthy(res) {
            return false;
        }
    }
    true
}

fn emit_to_handler(handler_val: PyVal, record: PyVal, name: &str, level: i64, msg: &str) {
    if let Some(hh) = extract_payload::<HandlerHandle>(handler_val) {
        let (h_lvl, filters, fmt_str, sink_kind) = {
            let Ok(g) = hh.0.lock() else {
                return;
            };
            let fstr = g
                .formatter
                .as_ref()
                .and_then(|f| f.lock().ok().map(|fg| fg.fmt.clone()))
                .unwrap_or_else(|| "%(message)s".to_owned());
            let sk = match &g.sink {
                HandlerSink::Null => 0u8,
                HandlerSink::Stderr => 1u8,
                HandlerSink::Stream(sv) => {
                    let _ = sv;
                    2u8
                }
                HandlerSink::File(_) => 3u8,
            };
            (g.level, g.filters.clone(), fstr, sk)
        };
        if level < h_lvl || !passes_filters(&filters, record, name) {
            return;
        }
        let line = format!(
            "{}\n",
            format_record_with(&fmt_str, name, level, &level_to_name(level), msg)
        );
        match sink_kind {
            0 => {}
            1 => {
                let _ = std::io::stderr().write_all(line.as_bytes());
            }
            2 => {
                let stream_v = hh.0.lock().ok().and_then(|g| match g.sink {
                    HandlerSink::Stream(sv) => Some(sv),
                    _ => None,
                });
                if let Some(sv) = stream_v {
                    let wm = ops::py_getattr(sv, "write");
                    if !ops::has_exc() {
                        let _ = ops::call_value(wm, &[py_str_val(line)], &[]);
                        if ops::has_exc() {
                            ops::clear_exc();
                        }
                    } else {
                        ops::clear_exc();
                    }
                }
            }
            3 => {
                let path = hh.0.lock().ok().and_then(|g| match &g.sink {
                    HandlerSink::File(p) => Some(p.clone()),
                    _ => None,
                });
                if let Some(p) = path
                    && let Ok(mut f) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(p)
                {
                    let _ = f.write_all(line.as_bytes());
                }
            }
            _ => {}
        }
        return;
    }
    // Custom Python Handler subclass: call `handler.handle(record)` or `handler.emit(record)`.
    let hm = ops::py_getattr(handler_val, "handle");
    if !ops::has_exc() {
        let _ = ops::call_value(hm, &[record], &[]);
    } else {
        ops::clear_exc();
        let em = ops::py_getattr(handler_val, "emit");
        if !ops::has_exc() {
            let _ = ops::call_value(em, &[record], &[]);
        }
    }
    if ops::has_exc() {
        ops::clear_exc();
    }
}

fn logger_log_impl(lg: &Arc<LoggerState>, level: i64, msg: PyVal, msg_args: &[PyVal]) {
    if level < effective_level(lg) {
        return;
    }
    let rec_name = lg
        .inner
        .lock()
        .ok()
        .map(|g| g.name.clone())
        .unwrap_or_else(|| "root".to_owned());
    let formatted_msg = format_log_message(msg, msg_args);
    let record = make_log_record_obj(&rec_name, level, &formatted_msg);

    let own_filters = lg
        .inner
        .lock()
        .ok()
        .map(|g| g.filters.clone())
        .unwrap_or_default();
    if !passes_filters(&own_filters, record, &rec_name) {
        return;
    }

    let mut cur = Arc::clone(lg);
    let mut found_any_handler = false;
    loop {
        let (handlers, propagate, name) = cur
            .inner
            .lock()
            .ok()
            .map(|g| (g.handlers.clone(), g.propagate, g.name.clone()))
            .unwrap_or((Vec::new(), false, "root".to_owned()));
        for h in handlers {
            found_any_handler = true;
            emit_to_handler(h, record, &rec_name, level, &formatted_msg);
        }
        if !propagate {
            break;
        }
        let Some(p_name) = parent_logger_name(&name) else {
            break;
        };
        cur = get_or_create_logger(&p_name);
    }
    if !found_any_handler && level >= LOG_WARNING {
        let _ = std::io::stderr().write_all(format!("{formatted_msg}\n").as_bytes());
    }
}

fn wrap_handler(sink: HandlerSink, type_name: &'static str) -> PyVal {
    let st = Arc::new(Mutex::new(HandlerState {
        level: LOG_NOTSET,
        formatter: None,
        filters: Vec::new(),
        sink,
    }));

    let s = Arc::clone(&st);
    let set_level = make_fn("setLevel", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = s.lock()
        {
            g.level = name_to_level(v);
        }
        PyVal::NONE
    });
    let s = Arc::clone(&st);
    let set_fmt = make_fn("setFormatter", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = s.lock()
        {
            g.formatter = extract_payload::<FormatterHandle>(v).map(|fh| Arc::clone(&fh.0));
        }
        PyVal::NONE
    });
    let s = Arc::clone(&st);
    let add_flt = make_fn("addFilter", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = s.lock()
        {
            pin(v);
            g.filters.push(v);
        }
        PyVal::NONE
    });
    let s = Arc::clone(&st);
    let rem_flt = make_fn("removeFilter", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = s.lock()
        {
            g.filters.retain(|&x| x.to_bits() != v.to_bits());
        }
        PyVal::NONE
    });
    let flush_fn = make_fn("flush", |_, _| PyVal::NONE);
    let close_fn = make_fn("close", |_, _| PyVal::NONE);

    make_native_obj_with(
        type_name,
        vec![
            ("setLevel".to_owned(), set_level),
            ("setFormatter".to_owned(), set_fmt),
            ("addFilter".to_owned(), add_flt),
            ("removeFilter".to_owned(), rem_flt),
            ("flush".to_owned(), flush_fn),
            ("close".to_owned(), close_fn),
        ],
        HandlerHandle(st),
    )
}

fn wrap_logger(lg: Arc<LoggerState>) -> PyVal {
    let l = Arc::clone(&lg);
    let set_level = make_fn("setLevel", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = l.inner.lock()
        {
            g.level = name_to_level(v);
        }
        PyVal::NONE
    });
    let l = Arc::clone(&lg);
    let get_eff = make_fn("getEffectiveLevel", move |_, _| {
        py_int_val(effective_level(&l))
    });
    let l = Arc::clone(&lg);
    let is_en = make_fn("isEnabledFor", move |args, _| {
        let lvl = args.first().map_or(LOG_NOTSET, |&v| name_to_level(v));
        PyVal::from_bool(lvl >= effective_level(&l))
    });
    let l = Arc::clone(&lg);
    let add_h = make_fn("addHandler", move |args, _| {
        if let Some(&h) = args.first()
            && let Ok(mut g) = l.inner.lock()
            && !g.handlers.iter().any(|&x| x.to_bits() == h.to_bits())
        {
            pin(h);
            g.handlers.push(h);
        }
        PyVal::NONE
    });
    let l = Arc::clone(&lg);
    let rem_h = make_fn("removeHandler", move |args, _| {
        if let Some(&h) = args.first()
            && let Ok(mut g) = l.inner.lock()
        {
            g.handlers.retain(|&x| x.to_bits() != h.to_bits());
        }
        PyVal::NONE
    });
    let l = Arc::clone(&lg);
    let add_f = make_fn("addFilter", move |args, _| {
        if let Some(&f) = args.first()
            && let Ok(mut g) = l.inner.lock()
        {
            pin(f);
            g.filters.push(f);
        }
        PyVal::NONE
    });
    let l = Arc::clone(&lg);
    let rem_f = make_fn("removeFilter", move |args, _| {
        if let Some(&f) = args.first()
            && let Ok(mut g) = l.inner.lock()
        {
            g.filters.retain(|&x| x.to_bits() != f.to_bits());
        }
        PyVal::NONE
    });

    let make_lvl_method = |mname: &'static str, lvl: i64, lg_c: Arc<LoggerState>| {
        make_fn(mname, move |args, _| {
            if let Some(&msg) = args.first() {
                logger_log_impl(&lg_c, lvl, msg, &args[1..]);
            }
            PyVal::NONE
        })
    };

    let l = Arc::clone(&lg);
    let log_fn = make_fn("log", move |args, _| {
        if args.len() >= 2 {
            let lvl = name_to_level(args[0]);
            logger_log_impl(&l, lvl, args[1], &args[2..]);
        }
        PyVal::NONE
    });

    let l = Arc::clone(&lg);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let k = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        let Ok(g) = l.inner.lock() else {
            return raise_exc("RuntimeError", "Logger lock poisoned");
        };
        match k.as_str() {
            "name" => py_str_val(g.name.clone()),
            "level" => py_int_val(g.level),
            "propagate" => PyVal::from_bool(g.propagate),
            "handlers" => py_list_val(g.handlers.clone()),
            "parent" => {
                let pname = parent_logger_name(&g.name);
                drop(g);
                match pname {
                    Some(pn) => wrap_logger(get_or_create_logger(&pn)),
                    None => PyVal::NONE,
                }
            }
            _ => raise_exc(
                "AttributeError",
                format!("'Logger' object has no attribute '{k}'"),
            ),
        }
    });

    let l = Arc::clone(&lg);
    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let k = as_str_exact(args[0]).unwrap_or_default();
        if let Ok(mut g) = l.inner.lock() {
            match k.as_str() {
                "propagate" => g.propagate = ops::py_truthy(args[1]),
                "level" => g.level = name_to_level(args[1]),
                _ => {}
            }
        }
        PyVal::NONE
    });

    make_native_obj(
        "Logger",
        vec![
            ("setLevel".to_owned(), set_level),
            ("getEffectiveLevel".to_owned(), get_eff),
            ("isEnabledFor".to_owned(), is_en),
            ("addHandler".to_owned(), add_h),
            ("removeHandler".to_owned(), rem_h),
            ("addFilter".to_owned(), add_f),
            ("removeFilter".to_owned(), rem_f),
            (
                "debug".to_owned(),
                make_lvl_method("debug", LOG_DEBUG, Arc::clone(&lg)),
            ),
            (
                "info".to_owned(),
                make_lvl_method("info", LOG_INFO, Arc::clone(&lg)),
            ),
            (
                "warning".to_owned(),
                make_lvl_method("warning", LOG_WARNING, Arc::clone(&lg)),
            ),
            (
                "warn".to_owned(),
                make_lvl_method("warn", LOG_WARNING, Arc::clone(&lg)),
            ),
            (
                "error".to_owned(),
                make_lvl_method("error", LOG_ERROR, Arc::clone(&lg)),
            ),
            (
                "exception".to_owned(),
                make_lvl_method("exception", LOG_ERROR, Arc::clone(&lg)),
            ),
            (
                "critical".to_owned(),
                make_lvl_method("critical", LOG_CRITICAL, Arc::clone(&lg)),
            ),
            (
                "fatal".to_owned(),
                make_lvl_method("fatal", LOG_CRITICAL, Arc::clone(&lg)),
            ),
            ("log".to_owned(), log_fn),
            ("__getattr__".to_owned(), getattr_fn),
            ("__setattr__".to_owned(), setattr_fn),
        ],
    )
}

pub(crate) fn build_logging_module() -> PyVal {
    let get_logger = make_fn("getLogger", |args, _| {
        let name = args
            .first()
            .filter(|v| !v.is_none())
            .map_or_else(|| "root".to_owned(), |&v| fmt::py_str(v));
        wrap_logger(get_or_create_logger(&name))
    });

    let get_level_name = make_fn("getLevelName", |args, _| {
        let Some(&v) = args.first() else {
            return py_str_val("NOTSET");
        };
        if let Some(n) = as_i64(v) {
            py_str_val(level_to_name(n))
        } else {
            py_int_val(name_to_level(v))
        }
    });

    let formatter_ctor = make_fn("Formatter", |args, kw| {
        let fmt_s = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "fmt"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| "%(message)s".to_owned());
        let st = Arc::new(Mutex::new(FormatterState { fmt: fmt_s }));
        let s = Arc::clone(&st);
        let format_fn = make_fn("format", move |args, _| {
            let Some(&rec) = args.first() else {
                return py_str_val(String::new());
            };
            let name = fmt::py_str(ops::py_getattr(rec, "name"));
            let level = as_i64(ops::py_getattr(rec, "levelno")).unwrap_or(0);
            let lname = fmt::py_str(ops::py_getattr(rec, "levelname"));
            let get_m = ops::py_getattr(rec, "getMessage");
            let msg = if !ops::has_exc() {
                fmt::py_str(ops::call_value(get_m, &[], &[]))
            } else {
                ops::clear_exc();
                fmt::py_str(ops::py_getattr(rec, "msg"))
            };
            if ops::has_exc() {
                ops::clear_exc();
            }
            let fs = s
                .lock()
                .ok()
                .map(|g| g.fmt.clone())
                .unwrap_or_else(|| "%(message)s".to_owned());
            py_str_val(format_record_with(&fs, &name, level, &lname, &msg))
        });
        make_native_obj_with(
            "Formatter",
            vec![("format".to_owned(), format_fn)],
            FormatterHandle(st),
        )
    });

    type BoundMethodFn = Arc<dyn Fn(PyVal, &[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;
    let make_method_desc = |mname: &'static str, f: BoundMethodFn| -> PyVal {
        let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
        let get_fn = make_fn("__get__", move |args, _| {
            let inst = args.get(1).copied().unwrap_or(PyVal::NONE);
            if inst.is_none() {
                let fa = Arc::clone(&f);
                return make_fn(mname, move |cargs, ckw| {
                    let Some(&self_v) = cargs.first() else {
                        return raise_exc("TypeError", "missing self argument");
                    };
                    fa(self_v, &cargs[1..], ckw)
                });
            }
            let fa = Arc::clone(&f);
            make_fn(mname, move |cargs, ckw| fa(inst, cargs, ckw))
        });
        let d_dict = py_dict_val(vec![(py_str_val("__get__"), get_fn)]);
        let d_cls = pyc_rt::object_model::build_class("_MethodDesc", &[obj_cls], d_dict, &[]);
        pyc_rt::object_model::object_new(d_cls)
    };

    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let filter_init = make_fn("__init__", |args, kw| {
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let name = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_default();
        let nlen = name.len() as i64;
        ops::py_setattr(self_v, "name", py_str_val(name));
        ops::py_setattr(self_v, "nlen", py_int_val(nlen));
        PyVal::NONE
    });
    let filter_method = make_method_desc(
        "filter",
        Arc::new(|self_v, args, _| {
            let Some(&rec) = args.first() else {
                return PyVal::TRUE;
            };
            let prefix_v = ops::py_getattr(self_v, "name");
            let prefix = if ops::has_exc() {
                ops::clear_exc();
                String::new()
            } else {
                fmt::py_str(prefix_v)
            };
            let rec_name_v = ops::py_getattr(rec, "name");
            let rec_name = if ops::has_exc() {
                ops::clear_exc();
                String::new()
            } else {
                fmt::py_str(rec_name_v)
            };
            let ok = prefix.is_empty()
                || rec_name == prefix
                || rec_name.starts_with(&format!("{prefix}."));
            PyVal::from_bool(ok)
        }),
    );
    let filter_dict = py_dict_val(vec![
        (py_str_val("__init__"), filter_init),
        (py_str_val("filter"), filter_method),
    ]);
    let filter_ctor = pyc_rt::object_model::build_class("Filter", &[obj_cls], filter_dict, &[]);

    let stream_handler_ctor = make_fn("StreamHandler", |args, kw| {
        let stream = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "stream"))
            .filter(|v| !v.is_none());
        let sink = match stream {
            Some(sv) => {
                pin(sv);
                HandlerSink::Stream(sv)
            }
            None => HandlerSink::Stderr,
        };
        wrap_handler(sink, "StreamHandler")
    });

    let file_handler_ctor = make_fn("FileHandler", |args, kw| {
        let Some(fname) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "filename"))
            .map(fmt::py_str)
        else {
            return raise_exc("TypeError", "FileHandler() missing filename");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "a".to_owned());
        if mode.starts_with('w') {
            let _ = std::fs::write(&fname, b"");
        }
        wrap_handler(HandlerSink::File(fname), "FileHandler")
    });

    let null_handler_ctor = make_fn("NullHandler", |_, _| {
        wrap_handler(HandlerSink::Null, "NullHandler")
    });

    let basic_config = make_fn("basicConfig", |_, kw| {
        let root = get_or_create_logger("root");
        let force = kw_get(kw, "force").is_some_and(ops::py_truthy);
        if force && let Ok(mut g) = root.inner.lock() {
            g.handlers.clear();
        }
        if let Some(lvl_v) = kw_get(kw, "level").filter(|v| !v.is_none())
            && let Ok(mut g) = root.inner.lock()
        {
            g.level = name_to_level(lvl_v);
        }
        let fmt_str = kw_get(kw, "format")
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| "%(levelname)s:%(name)s:%(message)s".to_owned());
        let formatter = Arc::new(Mutex::new(FormatterState { fmt: fmt_str }));

        let need_handler = root
            .inner
            .lock()
            .ok()
            .is_some_and(|g| g.handlers.is_empty());
        if need_handler {
            let h = if let Some(hv) = kw_get(kw, "handlers").filter(|v| !v.is_none()) {
                for item in collect_seq(hv) {
                    pin(item);
                    if let Ok(mut g) = root.inner.lock() {
                        g.handlers.push(item);
                    }
                }
                return PyVal::NONE;
            } else if let Some(fv) = kw_get(kw, "filename").filter(|v| !v.is_none()) {
                let p = fmt::py_str(fv);
                let mode = kw_get(kw, "filemode")
                    .and_then(as_str_exact)
                    .unwrap_or_else(|| "a".to_owned());
                if mode.starts_with('w') {
                    let _ = std::fs::write(&p, b"");
                }
                wrap_handler(HandlerSink::File(p), "FileHandler")
            } else if let Some(sv) = kw_get(kw, "stream").filter(|v| !v.is_none()) {
                pin(sv);
                wrap_handler(HandlerSink::Stream(sv), "StreamHandler")
            } else {
                wrap_handler(HandlerSink::Stderr, "StreamHandler")
            };
            if let Some(hh) = extract_payload::<HandlerHandle>(h)
                && let Ok(mut hg) = hh.0.lock()
            {
                hg.formatter = Some(formatter);
            }
            pin(h);
            if let Ok(mut g) = root.inner.lock() {
                g.handlers.push(h);
            }
        }
        PyVal::NONE
    });

    let root_shortcut = |mname: &'static str, lvl: i64| {
        make_fn(mname, move |args, _| {
            if let Some(&msg) = args.first() {
                let root = get_or_create_logger("root");
                logger_log_impl(&root, lvl, msg, &args[1..]);
            }
            PyVal::NONE
        })
    };

    make_module(
        "logging",
        vec![
            ("NOTSET".to_owned(), py_int_val(LOG_NOTSET)),
            ("DEBUG".to_owned(), py_int_val(LOG_DEBUG)),
            ("INFO".to_owned(), py_int_val(LOG_INFO)),
            ("WARNING".to_owned(), py_int_val(LOG_WARNING)),
            ("WARN".to_owned(), py_int_val(LOG_WARNING)),
            ("ERROR".to_owned(), py_int_val(LOG_ERROR)),
            ("CRITICAL".to_owned(), py_int_val(LOG_CRITICAL)),
            ("FATAL".to_owned(), py_int_val(LOG_CRITICAL)),
            ("getLogger".to_owned(), get_logger),
            ("getLevelName".to_owned(), get_level_name),
            ("Formatter".to_owned(), formatter_ctor),
            ("Filter".to_owned(), filter_ctor),
            ("Handler".to_owned(), stream_handler_ctor),
            ("StreamHandler".to_owned(), stream_handler_ctor),
            ("FileHandler".to_owned(), file_handler_ctor),
            ("NullHandler".to_owned(), null_handler_ctor),
            ("basicConfig".to_owned(), basic_config),
            ("debug".to_owned(), root_shortcut("debug", LOG_DEBUG)),
            ("info".to_owned(), root_shortcut("info", LOG_INFO)),
            ("warning".to_owned(), root_shortcut("warning", LOG_WARNING)),
            ("error".to_owned(), root_shortcut("error", LOG_ERROR)),
            (
                "critical".to_owned(),
                root_shortcut("critical", LOG_CRITICAL),
            ),
        ],
    )
}

// =========================================================================
// PART 3: `decimal` / `_decimal` (IBM General Decimal Arithmetic / IEEE 754-2008)
// =========================================================================

const R_CEILING: &str = "ROUND_CEILING";
const R_DOWN: &str = "ROUND_DOWN";
const R_FLOOR: &str = "ROUND_FLOOR";
const R_HALF_DOWN: &str = "ROUND_HALF_DOWN";
const R_HALF_EVEN: &str = "ROUND_HALF_EVEN";
const R_HALF_UP: &str = "ROUND_HALF_UP";
const R_UP: &str = "ROUND_UP";
const R_05UP: &str = "ROUND_05UP";

#[derive(Clone, Debug)]
struct DecContext {
    prec: usize,
    rounding: String,
}

impl Default for DecContext {
    fn default() -> Self {
        Self {
            prec: 28,
            rounding: R_HALF_EVEN.to_owned(),
        }
    }
}

thread_local! {
    static DEC_CTX: RefCell<Arc<Mutex<DecContext>>> =
        RefCell::new(Arc::new(Mutex::new(DecContext::default())));
}

fn current_dec_ctx() -> DecContext {
    DEC_CTX.with(|c| {
        c.borrow()
            .lock()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_default()
    })
}

#[derive(Clone, Debug)]
enum DecNum {
    Finite { neg: bool, coeff: BigUint, exp: i64 },
    Inf { neg: bool },
    NaN,
}

fn pow10(n: usize) -> BigUint {
    BigUint::from(10u32).pow(n as u32)
}

fn count_digits(n: &BigUint) -> usize {
    if n.is_zero() {
        1
    } else {
        n.to_str_radix(10).len()
    }
}

fn parse_decimal_str(raw: &str) -> Result<DecNum, String> {
    let mut s = raw.trim().replace('_', "");
    if s.is_empty() {
        return Err(format!("Invalid literal for Decimal: '{raw}'"));
    }
    let mut neg = false;
    if let Some(r) = s.strip_prefix('-') {
        neg = true;
        s = r.to_owned();
    } else if let Some(r) = s.strip_prefix('+') {
        s = r.to_owned();
    }
    let low = s.to_ascii_lowercase();
    if low == "inf" || low == "infinity" {
        return Ok(DecNum::Inf { neg });
    }
    if low == "nan" || low == "snan" {
        return Ok(DecNum::NaN);
    }
    let (mant, exp_part) = match s.find(['e', 'E']) {
        Some(pos) => (&s[..pos], Some(&s[pos + 1..])),
        None => (s.as_str(), None),
    };
    let explicit_exp = if let Some(es) = exp_part {
        es.parse::<i64>()
            .map_err(|_| format!("Invalid literal for Decimal: '{raw}'"))?
    } else {
        0
    };
    let (digits_str, frac_len) = match mant.split_once('.') {
        Some((i_part, f_part)) => (format!("{i_part}{f_part}"), f_part.len() as i64),
        None => (mant.to_owned(), 0i64),
    };
    if digits_str.is_empty() || !digits_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("Invalid literal for Decimal: '{raw}'"));
    }
    let coeff = BigUint::parse_bytes(digits_str.as_bytes(), 10)
        .ok_or_else(|| format!("Invalid literal for Decimal: '{raw}'"))?;
    Ok(DecNum::Finite {
        neg,
        coeff,
        exp: explicit_exp - frac_len,
    })
}

fn should_round_up(neg: bool, q: &BigUint, rem: &BigUint, div: &BigUint, mode: &str) -> bool {
    if rem.is_zero() {
        return false;
    }
    match mode {
        R_DOWN => false,
        R_UP => true,
        R_CEILING => !neg,
        R_FLOOR => neg,
        R_HALF_UP => {
            let twice = rem << 1usize;
            twice >= *div
        }
        R_HALF_DOWN => {
            let twice = rem << 1usize;
            twice > *div
        }
        R_HALF_EVEN => {
            let twice = rem << 1usize;
            if twice > *div {
                true
            } else if twice < *div {
                false
            } else {
                // Tie -> round to even last digit!
                !(q % 2u32).is_zero()
            }
        }
        R_05UP => {
            let last = (q % 10u32).to_u32().unwrap_or(0);
            last == 0 || last == 5
        }
        _ => {
            let twice = rem << 1usize;
            twice > *div || (twice == *div && !(q % 2u32).is_zero())
        }
    }
}

impl DecNum {
    fn round_to_prec(self, prec: usize, mode: &str) -> Self {
        let Self::Finite { neg, coeff, exp } = self else {
            return self;
        };
        let digits = count_digits(&coeff);
        if digits <= prec {
            return Self::Finite { neg, coeff, exp };
        }
        let drop = digits - prec;
        let div = pow10(drop);
        let q = &coeff / &div;
        let rem = &coeff % &div;
        let mut out_q = if should_round_up(neg, &q, &rem, &div, mode) {
            q + BigUint::one()
        } else {
            q
        };
        let mut out_exp = exp + drop as i64;
        if count_digits(&out_q) > prec {
            out_q /= 10u32;
            out_exp += 1;
        }
        Self::Finite {
            neg,
            coeff: out_q,
            exp: out_exp,
        }
    }

    fn quantize(&self, target_exp: i64, mode: &str) -> Result<Self, &'static str> {
        let Self::Finite { neg, coeff, exp } = self else {
            return Err("quantize on non-finite Decimal");
        };
        if *exp == target_exp {
            return Ok(self.clone());
        }
        if *exp > target_exp {
            let shift = (*exp - target_exp) as usize;
            return Ok(Self::Finite {
                neg: *neg,
                coeff: coeff * pow10(shift),
                exp: target_exp,
            });
        }
        let drop = (target_exp - *exp) as usize;
        let div = pow10(drop);
        let q = coeff / &div;
        let rem = coeff % &div;
        let out_q = if should_round_up(*neg, &q, &rem, &div, mode) {
            q + BigUint::one()
        } else {
            q
        };
        Ok(Self::Finite {
            neg: *neg,
            coeff: out_q,
            exp: target_exp,
        })
    }

    fn normalize(&self) -> Self {
        let Self::Finite { neg, coeff, exp } = self else {
            return self.clone();
        };
        if coeff.is_zero() {
            return Self::Finite {
                neg: *neg,
                coeff: BigUint::zero(),
                exp: 0,
            };
        }
        let mut c = coeff.clone();
        let mut e = *exp;
        while (&c % 10u32).is_zero() {
            c /= 10u32;
            e += 1;
        }
        Self::Finite {
            neg: *neg,
            coeff: c,
            exp: e,
        }
    }

    fn to_signed(&self) -> Option<(BigInt, i64)> {
        match self {
            Self::Finite { neg, coeff, exp } => {
                let sign = if *neg && !coeff.is_zero() {
                    Sign::Minus
                } else {
                    Sign::Plus
                };
                Some((BigInt::from_biguint(sign, coeff.clone()), *exp))
            }
            _ => None,
        }
    }

    fn add_impl(&self, other: &Self, ctx: &DecContext) -> Result<Self, &'static str> {
        match (self, other) {
            (Self::NaN, _) | (_, Self::NaN) => Ok(Self::NaN),
            (Self::Inf { neg: a }, Self::Inf { neg: b }) => {
                if a == b {
                    Ok(Self::Inf { neg: *a })
                } else {
                    Err("InvalidOperation")
                }
            }
            (Self::Inf { neg }, _) | (_, Self::Inf { neg }) => Ok(Self::Inf { neg: *neg }),
            (
                Self::Finite {
                    neg: na,
                    coeff: ca,
                    exp: ea,
                },
                Self::Finite {
                    neg: nb,
                    coeff: cb,
                    exp: eb,
                },
            ) => {
                let min_e = (*ea).min(*eb);
                let sa = BigInt::from_biguint(
                    if *na && !ca.is_zero() {
                        Sign::Minus
                    } else {
                        Sign::Plus
                    },
                    ca * pow10((*ea - min_e) as usize),
                );
                let sb = BigInt::from_biguint(
                    if *nb && !cb.is_zero() {
                        Sign::Minus
                    } else {
                        Sign::Plus
                    },
                    cb * pow10((*eb - min_e) as usize),
                );
                let sum = sa + sb;
                let neg = if sum.is_zero() {
                    *na && *nb || (ctx.rounding == R_FLOOR && (*na || *nb))
                } else {
                    sum.is_negative()
                };
                let mag = sum.magnitude().clone();
                Ok(Self::Finite {
                    neg,
                    coeff: mag,
                    exp: min_e,
                }
                .round_to_prec(ctx.prec, &ctx.rounding))
            }
        }
    }

    fn neg_val(&self) -> Self {
        match self {
            Self::Finite { neg, coeff, exp } => Self::Finite {
                neg: !neg,
                coeff: coeff.clone(),
                exp: *exp,
            },
            Self::Inf { neg } => Self::Inf { neg: !neg },
            Self::NaN => Self::NaN,
        }
    }

    fn mul_impl(&self, other: &Self, ctx: &DecContext) -> Result<Self, &'static str> {
        match (self, other) {
            (Self::NaN, _) | (_, Self::NaN) => Ok(Self::NaN),
            (Self::Inf { neg: a }, Self::Finite { neg: b, coeff, .. })
            | (Self::Finite { neg: b, coeff, .. }, Self::Inf { neg: a }) => {
                if coeff.is_zero() {
                    Err("InvalidOperation")
                } else {
                    Ok(Self::Inf { neg: *a ^ *b })
                }
            }
            (Self::Inf { neg: a }, Self::Inf { neg: b }) => Ok(Self::Inf { neg: *a ^ *b }),
            (
                Self::Finite {
                    neg: na,
                    coeff: ca,
                    exp: ea,
                },
                Self::Finite {
                    neg: nb,
                    coeff: cb,
                    exp: eb,
                },
            ) => Ok(Self::Finite {
                neg: *na ^ *nb,
                coeff: ca * cb,
                exp: *ea + *eb,
            }
            .round_to_prec(ctx.prec, &ctx.rounding)),
        }
    }

    fn div_impl(&self, other: &Self, ctx: &DecContext) -> Result<Self, &'static str> {
        match (self, other) {
            (Self::NaN, _) | (_, Self::NaN) => Ok(Self::NaN),
            (Self::Finite { coeff: cb, .. }, Self::Finite { coeff: ca, .. }) if ca.is_zero() => {
                if cb.is_zero() {
                    Err("InvalidOperation")
                } else {
                    Err("DivisionByZero")
                }
            }
            (
                Self::Finite {
                    neg: na,
                    coeff: ca,
                    exp: ea,
                },
                Self::Finite {
                    neg: nb,
                    coeff: cb,
                    exp: eb,
                },
            ) => {
                let neg = *na ^ *nb;
                if ca.is_zero() {
                    return Ok(Self::Finite {
                        neg,
                        coeff: BigUint::zero(),
                        exp: *ea - *eb,
                    });
                }
                // Compute quotient with `ctx.prec` significant digits + exact remainder rounding.
                let da = count_digits(ca) as i64;
                let db = count_digits(cb) as i64;
                let mut shift = (ctx.prec as i64) + db - da;
                if shift < 0 {
                    shift = 0;
                }
                let mut num = ca * pow10(shift as usize);
                let mut q = &num / cb;
                let mut rem = &num % cb;
                // Ensure `q` has at least `ctx.prec` digits when remainder is non-zero.
                while !rem.is_zero() && count_digits(&q) < ctx.prec {
                    shift += 1;
                    num *= 10u32;
                    q = &num / cb;
                    rem = &num % cb;
                }
                let mut exp = *ea - *eb - shift;
                // Trim excess digits above `ctx.prec` cleanly, keeping remainder sticky.
                while count_digits(&q) > ctx.prec {
                    let tail = &q % 10u32;
                    q /= 10u32;
                    if !tail.is_zero() || !rem.is_zero() {
                        // Scale up for exact rounding on final digit drop.
                        rem = tail * cb + rem;
                        let div = cb * 10u32;
                        if count_digits(&q) == ctx.prec {
                            if should_round_up(neg, &q, &rem, &div, &ctx.rounding) {
                                q += BigUint::one();
                            }
                            exp += 1;
                            if count_digits(&q) > ctx.prec {
                                q /= 10u32;
                                exp += 1;
                            }
                            return Ok(Self::Finite { neg, coeff: q, exp });
                        }
                    }
                    exp += 1;
                }
                if !rem.is_zero() && should_round_up(neg, &q, &rem, cb, &ctx.rounding) {
                    q += BigUint::one();
                    if count_digits(&q) > ctx.prec {
                        q /= 10u32;
                        exp += 1;
                    }
                } else if rem.is_zero() {
                    // Exact quotient: strip trailing zeros back toward preferred exponent `ea - eb`.
                    let pref_exp = *ea - *eb;
                    while exp < pref_exp && (&q % 10u32).is_zero() {
                        q /= 10u32;
                        exp += 1;
                    }
                }
                Ok(Self::Finite { neg, coeff: q, exp })
            }
            _ => Err("InvalidOperation"),
        }
    }

    fn sqrt_impl(&self, ctx: &DecContext) -> Result<Self, &'static str> {
        let Self::Finite { neg, coeff, exp } = self else {
            return Err("InvalidOperation");
        };
        if coeff.is_zero() {
            return Ok(Self::Finite {
                neg: *neg,
                coeff: BigUint::zero(),
                exp: exp.div_euclid(2),
            });
        }
        if *neg {
            return Err("InvalidOperation");
        }
        // Scale so exponent is even and we have >= 2*(prec+2) digits for exact rounding.
        let extra = (ctx.prec + 4) * 2;
        let cur_digits = count_digits(coeff);
        let mut scale = extra.saturating_sub(cur_digits);
        if ((*exp - scale as i64) & 1) != 0 {
            scale += 1;
        }
        let scaled = coeff * pow10(scale);
        let out_exp = (*exp - scale as i64) / 2;
        // Exact integer square root via Newton-Raphson.
        let mut x = pow10(count_digits(&scaled).div_ceil(2));
        loop {
            let next = (&x + &scaled / &x) >> 1usize;
            if next >= x {
                break;
            }
            x = next;
        }
        let exact = &x * &x == scaled;
        let res = Self::Finite {
            neg: false,
            coeff: x,
            exp: out_exp,
        }
        .round_to_prec(ctx.prec, &ctx.rounding);
        if exact { Ok(res.normalize()) } else { Ok(res) }
    }

    fn cmp_num(&self, other: &Self) -> Option<std::cmp::Ordering> {
        match (self, other) {
            (Self::NaN, _) | (_, Self::NaN) => None,
            (Self::Inf { neg: a }, Self::Inf { neg: b }) => Some(b.cmp(a)),
            (Self::Inf { neg }, _) => Some(if *neg {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }),
            (_, Self::Inf { neg }) => Some(if *neg {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            }),
            (Self::Finite { .. }, Self::Finite { .. }) => {
                let (sa, ea) = self.to_signed()?;
                let (sb, eb) = other.to_signed()?;
                if sa.is_zero() && sb.is_zero() {
                    return Some(std::cmp::Ordering::Equal);
                }
                let min_e = ea.min(eb);
                let la = sa * BigInt::from(pow10((ea - min_e) as usize));
                let lb = sb * BigInt::from(pow10((eb - min_e) as usize));
                Some(la.cmp(&lb))
            }
        }
    }

    fn format_str(&self) -> String {
        match self {
            Self::NaN => "NaN".to_owned(),
            Self::Inf { neg } => {
                if *neg {
                    "-Infinity".to_owned()
                } else {
                    "Infinity".to_owned()
                }
            }
            Self::Finite { neg, coeff, exp } => {
                let sign = if *neg { "-" } else { "" };
                let digits = coeff.to_str_radix(10);
                let adj = *exp + (digits.len() as i64) - 1;
                if *exp <= 0 && adj >= -6 {
                    if *exp == 0 {
                        return format!("{sign}{digits}");
                    }
                    let frac_len = (-*exp) as usize;
                    if digits.len() > frac_len {
                        let split = digits.len() - frac_len;
                        format!("{sign}{}.{}", &digits[..split], &digits[split..])
                    } else {
                        let zeros = "0".repeat(frac_len - digits.len());
                        format!("{sign}0.{zeros}{digits}")
                    }
                } else {
                    let mant = if digits.len() == 1 {
                        digits
                    } else {
                        format!("{}.{}", &digits[..1], &digits[1..])
                    };
                    if adj >= 0 {
                        format!("{sign}{mant}E+{adj}")
                    } else {
                        format!("{sign}{mant}E{adj}")
                    }
                }
            }
        }
    }
}

fn coerce_decimal(v: PyVal) -> Option<DecNum> {
    if let Some(d) = extract_payload::<DecNum>(v) {
        return Some((*d).clone());
    }
    if let Some(i) = as_i64(v) {
        return Some(DecNum::Finite {
            neg: i < 0,
            coeff: BigUint::from(i.unsigned_abs()),
            exp: 0,
        });
    }
    if let Some(oid) = v.as_obj() {
        let bi_opt = pyc_rt::arena::with_obj(oid, |o| match o {
            PyObject::BigInt(bi) => Some(bi.clone()),
            _ => None,
        })
        .flatten();
        if let Some(bi) = bi_opt {
            return Some(DecNum::Finite {
                neg: bi.is_negative(),
                coeff: bi.magnitude().clone(),
                exp: 0,
            });
        }
    }
    None
}

fn wrap_decimal(d: DecNum) -> PyVal {
    let d_arc = Arc::new(d);

    let d1 = Arc::clone(&d_arc);
    let str_fn = make_fn("__str__", move |_, _| py_str_val(d1.format_str()));
    let d2 = Arc::clone(&d_arc);
    let repr_fn = make_fn("__repr__", move |_, _| {
        py_str_val(format!("Decimal('{}')", d2.format_str()))
    });
    let d3 = Arc::clone(&d_arc);
    let bool_fn = make_fn("__bool__", move |_, _| {
        let nz = match &*d3 {
            DecNum::Finite { coeff, .. } => !coeff.is_zero(),
            _ => true,
        };
        PyVal::from_bool(nz)
    });
    let d4 = Arc::clone(&d_arc);
    let neg_fn = make_fn("__neg__", move |_, _| wrap_decimal(d4.neg_val()));
    let d5 = Arc::clone(&d_arc);
    let pos_fn = make_fn("__pos__", move |_, _| wrap_decimal((*d5).clone()));
    let d6 = Arc::clone(&d_arc);
    let abs_fn = make_fn("__abs__", move |_, _| match &*d6 {
        DecNum::Finite { coeff, exp, .. } => wrap_decimal(DecNum::Finite {
            neg: false,
            coeff: coeff.clone(),
            exp: *exp,
        }),
        DecNum::Inf { .. } => wrap_decimal(DecNum::Inf { neg: false }),
        DecNum::NaN => wrap_decimal(DecNum::NaN),
    });

    let bin = |op: &'static str, d_c: Arc<DecNum>, swap: bool| {
        make_fn(op, move |args, _| {
            let Some(other) = args.first().and_then(|&v| coerce_decimal(v)) else {
                return py_not_implemented();
            };
            let (lhs, rhs) = if swap {
                (&other, &*d_c)
            } else {
                (&*d_c, &other)
            };
            let ctx = current_dec_ctx();
            let res = match op {
                "__add__" | "__radd__" => lhs.add_impl(rhs, &ctx),
                "__sub__" | "__rsub__" => lhs.add_impl(&rhs.neg_val(), &ctx),
                "__mul__" | "__rmul__" => lhs.mul_impl(rhs, &ctx),
                "__truediv__" | "__rtruediv__" => lhs.div_impl(rhs, &ctx),
                _ => return py_not_implemented(),
            };
            match res {
                Ok(v) => wrap_decimal(v),
                Err(kind) => raise_exc(kind, kind),
            }
        })
    };

    let d_q = Arc::clone(&d_arc);
    let quantize_fn = make_fn("quantize", move |args, kw| {
        let Some(exp_d) = args.first().and_then(|&v| coerce_decimal(v)) else {
            return raise_exc("TypeError", "quantize() requires Decimal exponent");
        };
        let DecNum::Finite { exp: target_e, .. } = exp_d else {
            return raise_exc("InvalidOperation", "quantize exponent must be finite");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "rounding"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| current_dec_ctx().rounding);
        match d_q.quantize(target_e, &mode) {
            Ok(v) => wrap_decimal(v),
            Err(e) => raise_exc("InvalidOperation", e),
        }
    });

    let d_sq = Arc::clone(&d_arc);
    let sqrt_fn = make_fn("sqrt", move |_, _| {
        match d_sq.sqrt_impl(&current_dec_ctx()) {
            Ok(v) => wrap_decimal(v),
            Err(e) => raise_exc("InvalidOperation", e),
        }
    });

    let d_norm = Arc::clone(&d_arc);
    let normalize_fn = make_fn("normalize", move |_, _| wrap_decimal(d_norm.normalize()));

    let d_eq = Arc::clone(&d_arc);
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(other) = args.first().and_then(|&v| coerce_decimal(v)) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(d_eq.cmp_num(&other) == Some(std::cmp::Ordering::Equal))
    });

    let cmp_fn = |op: &'static str, d_c: Arc<DecNum>| {
        make_fn(op, move |args, _| {
            let Some(other) = args.first().and_then(|&v| coerce_decimal(v)) else {
                return py_not_implemented();
            };
            let ord = d_c.cmp_num(&other);
            let res = matches!(
                (op, ord),
                ("__lt__", Some(std::cmp::Ordering::Less))
                    | (
                        "__le__",
                        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    )
                    | ("__gt__", Some(std::cmp::Ordering::Greater))
                    | (
                        "__ge__",
                        Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
                    )
            );
            PyVal::from_bool(res)
        })
    };

    let d_f = Arc::clone(&d_arc);
    let float_fn = make_fn("__float__", move |_, _| {
        let f = d_f.format_str().parse::<f64>().unwrap_or(f64::NAN);
        PyVal::from_float(f)
    });
    let d_i = Arc::clone(&d_arc);
    let int_fn = make_fn("__int__", move |_, _| {
        let Ok(DecNum::Finite { neg, coeff, .. }) = d_i.quantize(0, R_DOWN) else {
            return raise_exc("ValueError", "cannot convert non-finite Decimal to int");
        };
        let bi = BigInt::from_biguint(
            if neg && !coeff.is_zero() {
                Sign::Minus
            } else {
                Sign::Plus
            },
            coeff,
        );
        make_int_from_bigint(bi)
    });

    let d_fin = Arc::clone(&d_arc);
    let is_finite = make_fn("is_finite", move |_, _| {
        PyVal::from_bool(matches!(&*d_fin, DecNum::Finite { .. }))
    });
    let d_nan = Arc::clone(&d_arc);
    let is_nan = make_fn("is_nan", move |_, _| {
        PyVal::from_bool(matches!(&*d_nan, DecNum::NaN))
    });
    let d_inf = Arc::clone(&d_arc);
    let is_infinite = make_fn("is_infinite", move |_, _| {
        PyVal::from_bool(matches!(&*d_inf, DecNum::Inf { .. }))
    });
    let d_zero = Arc::clone(&d_arc);
    let is_zero = make_fn("is_zero", move |_, _| {
        PyVal::from_bool(matches!(&*d_zero, DecNum::Finite { coeff, .. } if coeff.is_zero()))
    });

    make_native_obj_with(
        "Decimal",
        vec![
            ("__str__".to_owned(), str_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__bool__".to_owned(), bool_fn),
            ("__neg__".to_owned(), neg_fn),
            ("__pos__".to_owned(), pos_fn),
            ("__abs__".to_owned(), abs_fn),
            (
                "__add__".to_owned(),
                bin("__add__", Arc::clone(&d_arc), false),
            ),
            (
                "__radd__".to_owned(),
                bin("__radd__", Arc::clone(&d_arc), true),
            ),
            (
                "__sub__".to_owned(),
                bin("__sub__", Arc::clone(&d_arc), false),
            ),
            (
                "__rsub__".to_owned(),
                bin("__rsub__", Arc::clone(&d_arc), true),
            ),
            (
                "__mul__".to_owned(),
                bin("__mul__", Arc::clone(&d_arc), false),
            ),
            (
                "__rmul__".to_owned(),
                bin("__rmul__", Arc::clone(&d_arc), true),
            ),
            (
                "__truediv__".to_owned(),
                bin("__truediv__", Arc::clone(&d_arc), false),
            ),
            (
                "__rtruediv__".to_owned(),
                bin("__rtruediv__", Arc::clone(&d_arc), true),
            ),
            ("quantize".to_owned(), quantize_fn),
            ("sqrt".to_owned(), sqrt_fn),
            ("normalize".to_owned(), normalize_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__lt__".to_owned(), cmp_fn("__lt__", Arc::clone(&d_arc))),
            ("__le__".to_owned(), cmp_fn("__le__", Arc::clone(&d_arc))),
            ("__gt__".to_owned(), cmp_fn("__gt__", Arc::clone(&d_arc))),
            ("__ge__".to_owned(), cmp_fn("__ge__", Arc::clone(&d_arc))),
            ("__float__".to_owned(), float_fn),
            ("__int__".to_owned(), int_fn),
            ("is_finite".to_owned(), is_finite),
            ("is_nan".to_owned(), is_nan),
            ("is_infinite".to_owned(), is_infinite),
            ("is_zero".to_owned(), is_zero),
        ],
        (*d_arc).clone(),
    )
}

struct ContextHandle(Arc<Mutex<DecContext>>);

fn wrap_dec_context(ctx: Arc<Mutex<DecContext>>) -> PyVal {
    let c1 = Arc::clone(&ctx);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let k = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        let Ok(g) = c1.lock() else {
            return raise_exc("RuntimeError", "Context lock poisoned");
        };
        match k.as_str() {
            "prec" => py_int_val(g.prec as i64),
            "rounding" => py_str_val(g.rounding.clone()),
            _ => raise_exc(
                "AttributeError",
                format!("'Context' object has no attribute '{k}'"),
            ),
        }
    });
    let c2 = Arc::clone(&ctx);
    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let k = as_str_exact(args[0]).unwrap_or_default();
        if let Ok(mut g) = c2.lock() {
            match k.as_str() {
                "prec" => {
                    if let Some(p) = as_i64(args[1]) {
                        g.prec = p.max(1) as usize;
                    }
                }
                "rounding" => {
                    g.rounding = fmt::py_str(args[1]);
                }
                _ => {}
            }
        }
        PyVal::NONE
    });
    let c3 = Arc::clone(&ctx);
    let copy_fn = make_fn("copy", move |_, _| {
        let snap = c3.lock().ok().map(|g| g.clone()).unwrap_or_default();
        wrap_dec_context(Arc::new(Mutex::new(snap)))
    });
    make_native_obj_with(
        "Context",
        vec![
            ("__getattr__".to_owned(), getattr_fn),
            ("__setattr__".to_owned(), setattr_fn),
            ("copy".to_owned(), copy_fn),
        ],
        ContextHandle(ctx),
    )
}

pub(crate) fn build_decimal_module(name: &str) -> PyVal {
    let dec_exc = ensure_exc_subclass("DecimalException", "ArithmeticError");
    let inv_op = ensure_exc_subclass("InvalidOperation", "DecimalException");
    let div_zero = ensure_exc_subclass("DivisionByZero", "DecimalException");

    let dec_ctor = make_fn("Decimal", |args, _| {
        let Some(&arg) = args.first() else {
            return wrap_decimal(DecNum::Finite {
                neg: false,
                coeff: BigUint::zero(),
                exp: 0,
            });
        };
        if let Some(d) = coerce_decimal(arg) {
            return wrap_decimal(d);
        }
        if let Some(f) = arg.as_float() {
            let s = format!("{f}");
            return match parse_decimal_str(&s) {
                Ok(d) => wrap_decimal(d),
                Err(e) => raise_exc("InvalidOperation", e),
            };
        }
        let s = fmt::py_str(arg);
        match parse_decimal_str(&s) {
            Ok(d) => wrap_decimal(d),
            Err(e) => raise_exc("InvalidOperation", e),
        }
    });

    let ctx_ctor = make_fn("Context", |args, kw| {
        let mut ctx = DecContext::default();
        if let Some(p) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "prec"))
            .and_then(as_i64)
        {
            ctx.prec = p.max(1) as usize;
        }
        if let Some(r) = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "rounding"))
            .filter(|v| !v.is_none())
        {
            ctx.rounding = fmt::py_str(r);
        }
        wrap_dec_context(Arc::new(Mutex::new(ctx)))
    });

    let getctx_fn = make_fn("getcontext", |_, _| {
        DEC_CTX.with(|c| wrap_dec_context(Arc::clone(&c.borrow())))
    });

    let setctx_fn = make_fn("setcontext", |args, _| {
        if let Some(ch) = args
            .first()
            .and_then(|&v| extract_payload::<ContextHandle>(v))
        {
            DEC_CTX.with(|c| *c.borrow_mut() = Arc::clone(&ch.0));
        }
        PyVal::NONE
    });

    let localctx_fn = make_fn("localcontext", |args, kw| {
        let base_snap = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "ctx"))
            .filter(|v| !v.is_none())
            .and_then(extract_payload::<ContextHandle>)
            .and_then(|ch| ch.0.lock().ok().map(|g| g.clone()))
            .unwrap_or_else(current_dec_ctx);
        let mut new_ctx = base_snap;
        if let Some(p) = kw_get(kw, "prec").and_then(as_i64) {
            new_ctx.prec = p.max(1) as usize;
        }
        if let Some(r) = kw_get(kw, "rounding").filter(|v| !v.is_none()) {
            new_ctx.rounding = fmt::py_str(r);
        }
        let new_arc = Arc::new(Mutex::new(new_ctx));
        let saved: Arc<Mutex<Option<Arc<Mutex<DecContext>>>>> = Arc::new(Mutex::new(None));

        let n_c = Arc::clone(&new_arc);
        let s_c = Arc::clone(&saved);
        let enter_fn = make_fn("__enter__", move |_, _| {
            let prev = DEC_CTX.with(|c| std::mem::replace(&mut *c.borrow_mut(), Arc::clone(&n_c)));
            if let Ok(mut g) = s_c.lock() {
                *g = Some(prev);
            }
            wrap_dec_context(Arc::clone(&n_c))
        });
        let s_c = Arc::clone(&saved);
        let exit_fn = make_fn("__exit__", move |_, _| {
            if let Ok(mut g) = s_c.lock()
                && let Some(prev) = g.take()
            {
                DEC_CTX.with(|c| *c.borrow_mut() = prev);
            }
            PyVal::FALSE
        });
        make_native_obj(
            "_ContextManager",
            vec![
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        )
    });

    make_module(
        name,
        vec![
            ("Decimal".to_owned(), dec_ctor),
            ("Context".to_owned(), ctx_ctor),
            ("getcontext".to_owned(), getctx_fn),
            ("setcontext".to_owned(), setctx_fn),
            ("localcontext".to_owned(), localctx_fn),
            ("DecimalException".to_owned(), dec_exc),
            ("InvalidOperation".to_owned(), inv_op),
            ("DivisionByZero".to_owned(), div_zero),
            ("ROUND_CEILING".to_owned(), py_str_val(R_CEILING)),
            ("ROUND_DOWN".to_owned(), py_str_val(R_DOWN)),
            ("ROUND_FLOOR".to_owned(), py_str_val(R_FLOOR)),
            ("ROUND_HALF_DOWN".to_owned(), py_str_val(R_HALF_DOWN)),
            ("ROUND_HALF_EVEN".to_owned(), py_str_val(R_HALF_EVEN)),
            ("ROUND_HALF_UP".to_owned(), py_str_val(R_HALF_UP)),
            ("ROUND_UP".to_owned(), py_str_val(R_UP)),
            ("ROUND_05UP".to_owned(), py_str_val(R_05UP)),
        ],
    )
}
