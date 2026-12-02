//! Phase 17 runtime support for `IrOp::CallNative` (`pyc-bindgen` generated zero-`PyObject` FFI).
//!
//! * [`native_resolve`] lazily `dlopen`s a shared library and `dlsym`s a symbol exactly once per call
//!   site (the compiled code caches the returned function pointer in a writable data slot).
//! * [`native_arg_i64`] / [`native_arg_f64`] / [`native_arg_ptr`] convert boxed Python values into raw
//!   C ABI scalars and pointers with CPython-style `TypeError`s (used only when the compiler could
//!   not prove the argument is already an unboxed scalar).
//! * [`native_ret_cstr`] converts a returned `char*` into a Python `str`.

#![allow(unsafe_code)]

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::heap::PyObject;
use crate::hooks::acquire_buffer_view_nocopy;
use crate::list_storage::{BUF_KIND_F64, BUF_KIND_I64, BUF_KIND_U8, pin_buffer};
use crate::val::PyVal;

const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;
/// Maximum number of live NUL-terminated string conversions kept alive across nested native calls.
const CSTR_RING: usize = 64;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

/// Native argument codes shared with `pyc_ir::NativeTy::code`.
const CODE_CSTR: i32 = 13;
const CODE_BUF_U8: i32 = 14;
const CODE_BUF_I32: i32 = 15;
const CODE_BUF_I64: i32 = 16;
const CODE_BUF_F32: i32 = 17;
const CODE_BUF_F64: i32 = 18;

type ResolveCache = HashMap<(String, String), u64>;

fn resolve_cache() -> &'static Mutex<ResolveCache> {
    static CACHE: OnceLock<Mutex<ResolveCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn last_dl_error() -> String {
    // SAFETY: `dlerror` returns either NULL or a valid NUL-terminated string owned by libc.
    let p = unsafe { dlerror() };
    if p.is_null() {
        "unknown dynamic loader error".to_owned()
    } else {
        // SAFETY: non-null pointer returned by `dlerror` is a valid C string.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

fn raise(exc: &str, msg: String) {
    let _ = crate::heap::raise_msg(exc, msg);
}

/// Resolves `lib::sym` to a function address (`0` plus a pending `OSError`/`AttributeError` on failure).
pub fn native_resolve(lib: &str, sym: &str) -> u64 {
    let key = (lib.to_owned(), sym.to_owned());
    if let Some(&addr) = resolve_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
    {
        return addr;
    }
    let Ok(csym) = CString::new(sym) else {
        raise("ValueError", format!("invalid native symbol name {sym:?}"));
        return 0;
    };
    let handle = if lib.is_empty() {
        // SAFETY: `dlopen(NULL, ...)` returns a handle for the main program and its global scope.
        unsafe { dlopen(std::ptr::null(), RTLD_NOW | RTLD_GLOBAL) }
    } else {
        let Ok(clib) = CString::new(lib) else {
            raise("ValueError", format!("invalid native library name {lib:?}"));
            return 0;
        };
        // SAFETY: `clib` is a valid NUL-terminated string for the duration of the call.
        unsafe { dlopen(clib.as_ptr(), RTLD_NOW | RTLD_GLOBAL) }
    };
    if handle.is_null() {
        raise(
            "OSError",
            format!("cannot load native library '{lib}': {}", last_dl_error()),
        );
        return 0;
    }
    // SAFETY: `handle` is a live dlopen handle and `csym` is a valid C string.
    let addr = unsafe { dlsym(handle, csym.as_ptr()) } as usize as u64;
    if addr == 0 {
        raise(
            "AttributeError",
            format!("native library '{lib}' has no symbol '{sym}'"),
        );
        return 0;
    }
    resolve_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(key, addr);
    addr
}

/// Converts `v` (`int`/`bool`) into an `i64` register value (`TypeError` + `0` otherwise).
pub fn native_arg_i64(v: PyVal) -> i64 {
    if let Some(n) = crate::heap::as_i64(v) {
        return n;
    }
    let big_u64 = v.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::BigInt(bi) => bi.to_string().parse::<u64>().ok(),
            _ => None,
        }))
        .flatten()
    });
    if let Some(u) = big_u64 {
        return u as i64;
    }
    raise(
        "TypeError",
        "native call: an integer is required".to_owned(),
    );
    0
}

/// Converts `v` (`float`/`int`/`bool`) into an `f64` register value (`TypeError` + `0.0` otherwise).
pub fn native_arg_f64(v: PyVal) -> f64 {
    if let Some(f) = v.as_float() {
        return f;
    }
    if let Some(n) = crate::heap::as_i64(v) {
        return n as f64;
    }
    raise("TypeError", "native call: a float is required".to_owned());
    0.0
}

thread_local! {
    static CSTR_KEEPALIVE: RefCell<VecDeque<CString>> = const { RefCell::new(VecDeque::new()) };
}

fn keep_cstring(c: CString) -> u64 {
    let ptr = c.as_ptr() as usize as u64;
    CSTR_KEEPALIVE.with(|ring| {
        let mut ring = ring.borrow_mut();
        ring.push_back(c);
        while ring.len() > CSTR_RING {
            ring.pop_front();
        }
    });
    ptr
}

fn view_ptr(v: PyVal, itemsize: usize, formats: &[&str]) -> Option<u64> {
    let view = acquire_buffer_view_nocopy(v)?;
    if view.ptr == 0 || view.ndim != 1 || view.itemsize != itemsize {
        return None;
    }
    if view.strides.first().copied() != Some(itemsize as isize) {
        return None;
    }
    if !formats.contains(&view.format.as_str()) {
        return None;
    }
    Some(view.ptr as u64)
}

fn nd_tensor_ptr(v: PyVal, expected: crate::dlpack::NdDtype) -> Option<u64> {
    let view = crate::dlpack::acquire_nd_buffer_view(v, false)?;
    if view.ptr != 0 && view.dtype == expected && view.is_c_contiguous() {
        Some(view.ptr as u64)
    } else {
        None
    }
}

fn fast_native_buf_ptr(v: PyVal, code: i32) -> Option<u64> {
    let id = v.as_obj()?;
    crate::arena::with_obj(id, |o| match o {
        PyObject::List(pl) => match (code, &pl.storage) {
            (CODE_BUF_F64, crate::list_storage::ListStorage::Float64(vec)) => {
                Some(if vec.is_empty() {
                    8
                } else {
                    vec.as_ptr() as u64
                })
            }
            (CODE_BUF_I64, crate::list_storage::ListStorage::Int64(vec)) => {
                Some(if vec.is_empty() {
                    8
                } else {
                    vec.as_ptr() as u64
                })
            }
            (CODE_BUF_U8, crate::list_storage::ListStorage::Bool(vec)) => Some(if vec.is_empty() {
                8
            } else {
                vec.as_ptr() as u64
            }),
            _ => None,
        },
        PyObject::NativeObj {
            type_name, payload, ..
        } if type_name == "memoryview" => {
            let view = payload.0.downcast_ref::<crate::hooks::PyBufferView>()?;
            if view.ptr == 0 || view.ndim != 1 {
                return None;
            }
            let fmt = view
                .format
                .strip_prefix(['@', '=', '<'])
                .unwrap_or(&view.format);
            let (expected_itemsize, ok_fmt) = match code {
                CODE_BUF_F64 => (8, fmt == "d"),
                CODE_BUF_F32 => (4, fmt == "f"),
                CODE_BUF_I64 => (8, fmt == "q" || fmt == "l"),
                CODE_BUF_I32 => (4, fmt == "i" || fmt == "l"),
                CODE_BUF_U8 => (1, fmt == "B" || fmt == "b" || fmt == "c"),
                _ => return None,
            };
            if view.itemsize == expected_itemsize
                && ok_fmt
                && view.strides.first().copied() == Some(expected_itemsize as isize)
            {
                Some(view.ptr as u64)
            } else {
                None
            }
        }
        PyObject::NativeObj {
            type_name, payload, ..
        } if type_name == "NdTensor" => {
            let t = payload.0.downcast_ref::<crate::dlpack::NdTensorPayload>()?;
            let expected = match code {
                CODE_BUF_F64 => crate::dlpack::NdDtype::F64,
                CODE_BUF_F32 => crate::dlpack::NdDtype::F32,
                CODE_BUF_I64 => crate::dlpack::NdDtype::I64,
                CODE_BUF_I32 => crate::dlpack::NdDtype::I32,
                CODE_BUF_U8 => crate::dlpack::NdDtype::U8,
                _ => return None,
            };
            if t.ptr != 0 && t.dtype == expected && t.as_view().is_c_contiguous() {
                Some(t.ptr as u64)
            } else {
                None
            }
        }
        _ => None,
    })
    .flatten()
}

/// Converts `v` into a raw pointer according to `code` (`cstr` or one of the contiguous buffer kinds).
/// `None` maps to a NULL pointer. Returns `0` with a pending `TypeError` when the object is unsuitable.
pub fn native_arg_ptr(v: PyVal, code: i32) -> u64 {
    if v == PyVal::NONE {
        return 0;
    }
    if code >= CODE_BUF_U8
        && let Some(p) = fast_native_buf_ptr(v, code)
    {
        return p;
    }
    let ptr = match code {
        CODE_CSTR => {
            let text: Option<Vec<u8>> = v.as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(s.as_bytes().to_vec()),
                    PyObject::Bytes(b) => Some(b.clone()),
                    _ => None,
                }))
                .flatten()
            });
            text.and_then(|bytes| CString::new(bytes).ok())
                .map(keep_cstring)
        }
        CODE_BUF_U8 => pin_buffer(v, BUF_KIND_U8, false)
            .map(|(p, _)| p as u64)
            .or_else(|| view_ptr(v, 1, &["B", "b", "c"]))
            .or_else(|| nd_tensor_ptr(v, crate::dlpack::NdDtype::U8)),
        CODE_BUF_I64 => pin_buffer(v, BUF_KIND_I64, false)
            .map(|(p, _)| p as u64)
            .or_else(|| view_ptr(v, 8, &["q", "l"]))
            .or_else(|| nd_tensor_ptr(v, crate::dlpack::NdDtype::I64)),
        CODE_BUF_F64 => pin_buffer(v, BUF_KIND_F64, false)
            .map(|(p, _)| p as u64)
            .or_else(|| view_ptr(v, 8, &["d"]))
            .or_else(|| nd_tensor_ptr(v, crate::dlpack::NdDtype::F64)),
        CODE_BUF_I32 => {
            view_ptr(v, 4, &["i", "l"]).or_else(|| nd_tensor_ptr(v, crate::dlpack::NdDtype::I32))
        }
        CODE_BUF_F32 => {
            view_ptr(v, 4, &["f"]).or_else(|| nd_tensor_ptr(v, crate::dlpack::NdDtype::F32))
        }
        _ => None,
    };
    match ptr {
        Some(p) => p,
        None => {
            raise(
                "TypeError",
                "native call: argument does not provide a compatible contiguous buffer or string"
                    .to_owned(),
            );
            0
        }
    }
}

/// Converts a returned `char*` into a Python `str` (`None` for NULL).
pub fn native_ret_cstr(ptr: u64) -> PyVal {
    if ptr == 0 {
        return PyVal::NONE;
    }
    // SAFETY: the native callee contract guarantees a valid NUL-terminated C string.
    let text = unsafe { CStr::from_ptr(ptr as usize as *const c_char) }
        .to_string_lossy()
        .into_owned();
    crate::heap::make_str(text)
}
