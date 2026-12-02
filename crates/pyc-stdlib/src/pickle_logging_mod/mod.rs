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

mod decimal_mod;
mod logging_mod;
mod pickler;
mod unpickler;

pub(crate) use decimal_mod::build_decimal_module;
#[allow(unused_imports)]
use decimal_mod::*;
pub(crate) use logging_mod::build_logging_module;
#[allow(unused_imports)]
use logging_mod::*;
#[allow(unused_imports)]
use pickler::*;
#[allow(unused_imports)]
use unpickler::*;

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
