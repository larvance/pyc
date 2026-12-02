//! Phase 11 — Clean-Room Native C-API (`pyc-capi`: HPy + Stable ABI `abi3` + Pinned-Header Core C-API).
//!
//! Executes HPy extensions (`HPyInit_<mod>`) and clean-room `abi3` / core C-API extensions
//! compiled against `include/pyc_capi/{hpy.h, Python.h}` directly on `pyc-rt` with
//! **ZERO `libpython` dependency**!
//!
//! All `Py*` ABI functions are exported under the zero-collision `pyc_Py*` namespace so
//! Phase 11 clean-room extensions and Phase 10 unmodified CPython `.so` wheels can coexist
//! peacefully inside the exact same compiled executable.

#![allow(unsafe_code, clippy::missing_safety_doc)]

mod abi3_core;
mod custom_type;
mod hpy_ctx;
mod hpy_types;
mod loader;

#[allow(unused_imports)]
use abi3_core::*;
#[allow(unused_imports)]
pub use abi3_core::{
    pyc_Py_DecRef, pyc_Py_False, pyc_Py_IncRef, pyc_Py_None, pyc_Py_True, pyc_PyBool_FromLong,
    pyc_PyBuffer_FillInfo, pyc_PyBuffer_Release, pyc_PyBytes_AsStringAndSize,
    pyc_PyBytes_FromStringAndSize, pyc_PyDict_GetItemString, pyc_PyDict_New,
    pyc_PyDict_SetItemString, pyc_PyDict_Size, pyc_PyErr_Clear, pyc_PyErr_Occurred,
    pyc_PyErr_SetString, pyc_PyExc_Exception, pyc_PyExc_IndexError, pyc_PyExc_KeyError,
    pyc_PyExc_RuntimeError, pyc_PyExc_TypeError, pyc_PyExc_ValueError, pyc_PyExc_ZeroDivisionError,
    pyc_PyFloat_AsDouble, pyc_PyFloat_FromDouble, pyc_PyList_Append, pyc_PyList_GetItem,
    pyc_PyList_New, pyc_PyList_SetItem, pyc_PyList_Size, pyc_PyLong_AsLong, pyc_PyLong_AsLongLong,
    pyc_PyLong_FromLong, pyc_PyLong_FromLongLong, pyc_PyModule_AddIntConstant,
    pyc_PyModule_AddObject, pyc_PyModule_AddStringConstant, pyc_PyModule_Create2,
    pyc_PyObject_Call, pyc_PyObject_Free, pyc_PyObject_GetAttrString, pyc_PyObject_GetBuffer,
    pyc_PyObject_Length, pyc_PyObject_Repr, pyc_PyObject_SetAttrString, pyc_PyObject_Str,
    pyc_PyTuple_GetItem, pyc_PyTuple_New, pyc_PyTuple_SetItem, pyc_PyTuple_Size,
    pyc_PyType_GenericAlloc, pyc_PyType_Ready, pyc_PyUnicode_AsUTF8, pyc_PyUnicode_AsUTF8AndSize,
    pyc_PyUnicode_FromString, pyc_PyUnicode_FromStringAndSize,
};
#[allow(unused_imports)]
use custom_type::*;
#[allow(unused_imports)]
pub(crate) use custom_type::{ptr_to_pyval_borrowed, ptr_to_pyval_owned, wrap_custom_type};
#[allow(unused_imports)]
use hpy_ctx::*;
#[allow(unused_imports)]
pub use hpy_ctx::{HPy, HPyField, HPyGlobal, HPyTracker};
#[allow(unused_imports)]
use hpy_types::*;
#[allow(unused_imports)]
use loader::*;

mod abi3_ext;
pub use abi3_ext::*;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_double, c_int, c_long, c_longlong, c_ulong, c_void};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::fmt;
use pyc_rt::heap::{
    NativeFnWrapper, NativePayload, PyObject as PycObj, dec_ref, inc_ref, with_rt, with_rt_mut,
};
use pyc_rt::hooks::{PyBufferView, register_native_buffer_hook, register_native_capi_import_hook};
use pyc_rt::ops;
use pyc_rt::val::PyVal;
use rustc_hash::FxHashSet;

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;
pub(crate) const METH_KEYWORDS: c_int = 0x0002;
const METH_NOARGS: c_int = 0x0004;
const METH_O: c_int = 0x0008;
pub(crate) const METH_FASTCALL: c_int = 0x0080;
const PYBUF_FULL_RO: c_int = 0x001c;
const IMMORTAL_REFCNT: isize = isize::MAX / 4;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

// =========================================================================
// Part 1: Clean-Room Stable ABI (`abi3`) + Pinned-Header C Structs
// =========================================================================

#[derive(Debug)]
#[repr(C)]
pub struct PycPyObject {
    pub ob_refcnt: isize,
    pub ob_type: *mut PycPyTypeObject,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycPyVarObject {
    pub ob_base: PycPyObject,
    pub ob_size: isize,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycPyBuffer {
    pub buf: *mut c_void,
    pub obj: *mut PycPyObject,
    pub len: isize,
    pub itemsize: isize,
    pub readonly: c_int,
    pub ndim: c_int,
    pub format: *mut c_char,
    pub shape: *mut isize,
    pub strides: *mut isize,
    pub suboffsets: *mut isize,
    pub internal: *mut c_void,
}

impl Default for PycPyBuffer {
    fn default() -> Self {
        Self {
            buf: std::ptr::null_mut(),
            obj: std::ptr::null_mut(),
            len: 0,
            itemsize: 1,
            readonly: 1,
            ndim: 1,
            format: std::ptr::null_mut(),
            shape: std::ptr::null_mut(),
            strides: std::ptr::null_mut(),
            suboffsets: std::ptr::null_mut(),
            internal: std::ptr::null_mut(),
        }
    }
}

pub(crate) type PyCFunction =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyObject) -> *mut PycPyObject;
type PyCFunctionWithKw =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyObject, *mut PycPyObject) -> *mut PycPyObject;
pub(crate) type UnaryFunc = unsafe extern "C" fn(*mut PycPyObject) -> *mut PycPyObject;
pub(crate) type BinaryFunc =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyObject) -> *mut PycPyObject;
pub(crate) type LenFunc = unsafe extern "C" fn(*mut PycPyObject) -> isize;
pub(crate) type SsizeArgFunc = unsafe extern "C" fn(*mut PycPyObject, isize) -> *mut PycPyObject;
pub(crate) type ObjObjArgProc =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyObject, *mut PycPyObject) -> c_int;
pub(crate) type GetBufferProc =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyBuffer, c_int) -> c_int;
pub(crate) type ReleaseBufferProc = unsafe extern "C" fn(*mut PycPyObject, *mut PycPyBuffer);
pub(crate) type Destructor = unsafe extern "C" fn(*mut PycPyObject);
pub(crate) type ReprFunc = unsafe extern "C" fn(*mut PycPyObject) -> *mut PycPyObject;
pub(crate) type NewFunc = unsafe extern "C" fn(
    *mut PycPyTypeObject,
    *mut PycPyObject,
    *mut PycPyObject,
) -> *mut PycPyObject;
pub(crate) type InitProc =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyObject, *mut PycPyObject) -> c_int;
type AllocFunc = unsafe extern "C" fn(*mut PycPyTypeObject, isize) -> *mut PycPyObject;
type FreeFunc = unsafe extern "C" fn(*mut c_void);

#[derive(Debug)]
#[repr(C)]
pub struct PycMethodDef {
    pub ml_name: *const c_char,
    pub ml_meth: Option<PyCFunction>,
    pub ml_flags: c_int,
    pub ml_doc: *const c_char,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycNumberMethods {
    pub nb_add: Option<BinaryFunc>,
    pub nb_subtract: Option<BinaryFunc>,
    pub nb_multiply: Option<BinaryFunc>,
    pub nb_remainder: Option<BinaryFunc>,
    pub nb_negative: Option<UnaryFunc>,
    pub nb_positive: Option<UnaryFunc>,
    pub nb_true_divide: Option<BinaryFunc>,
    pub nb_floor_divide: Option<BinaryFunc>,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycSequenceMethods {
    pub sq_length: Option<LenFunc>,
    pub sq_item: Option<SsizeArgFunc>,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycMappingMethods {
    pub mp_length: Option<LenFunc>,
    pub mp_subscript: Option<BinaryFunc>,
    pub mp_ass_subscript: Option<ObjObjArgProc>,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycBufferProcs {
    pub bf_getbuffer: Option<GetBufferProc>,
    pub bf_releasebuffer: Option<ReleaseBufferProc>,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycPyTypeObject {
    pub ob_base: PycPyVarObject,
    pub tp_name: *const c_char,
    pub tp_basicsize: isize,
    pub tp_itemsize: isize,
    pub tp_dealloc: Option<Destructor>,
    pub tp_repr: Option<ReprFunc>,
    pub tp_as_number: *mut PycNumberMethods,
    pub tp_as_sequence: *mut PycSequenceMethods,
    pub tp_as_mapping: *mut PycMappingMethods,
    pub tp_str: Option<ReprFunc>,
    pub tp_as_buffer: *mut PycBufferProcs,
    pub tp_flags: c_ulong,
    pub tp_doc: *const c_char,
    pub tp_methods: *mut PycMethodDef,
    pub tp_init: Option<InitProc>,
    pub tp_alloc: Option<AllocFunc>,
    pub tp_new: Option<NewFunc>,
    pub tp_free: Option<FreeFunc>,
    // Phase 36: PEP 384 / full protocol slots (appended for backwards ABI compatibility)
    pub tp_members: *mut PycMemberDef,
    pub tp_getset: *mut PycGetSetDef,
    pub tp_call: Option<TernaryFunc>,
    pub tp_iter: Option<UnaryFunc>,
    pub tp_iternext: Option<UnaryFunc>,
    pub tp_richcompare: Option<RichCmpFunc>,
    pub tp_hash: Option<HashFunc>,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycModuleDefBase {
    pub ob_base: PycPyObject,
    pub m_init: Option<unsafe extern "C" fn() -> *mut PycPyObject>,
    pub m_index: isize,
    pub m_copy: *mut PycPyObject,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycModuleDef {
    pub m_base: PycModuleDefBase,
    pub m_name: *const c_char,
    pub m_doc: *const c_char,
    pub m_size: isize,
    pub m_methods: *mut PycMethodDef,
    // Phase 36: PEP 489 multi-phase init slots & GC callbacks
    pub m_slots: *mut PycModuleDefSlot,
    pub m_traverse: *mut c_void,
    pub m_clear: *mut c_void,
    pub m_free: *mut c_void,
}

#[repr(C)]
struct PycBoxedObj {
    base: PycPyObject,
    val_bits: u64,
    cstr_cache: *mut c_char,
    cstr_len: isize,
    immortal: bool,
}

struct PtrRegistry {
    boxed: FxHashSet<usize>,
    types: FxHashSet<usize>,
    custom_insts: FxHashSet<usize>,
}

fn registry() -> &'static Mutex<PtrRegistry> {
    static REG: OnceLock<Mutex<PtrRegistry>> = OnceLock::new();
    REG.get_or_init(|| {
        Mutex::new(PtrRegistry {
            boxed: FxHashSet::default(),
            types: FxHashSet::default(),
            custom_insts: FxHashSet::default(),
        })
    })
}

pub(crate) fn register_custom_type_ptr(addr: usize) {
    if let Ok(mut reg) = registry().lock() {
        reg.types.insert(addr);
    }
}

thread_local! {
    /// Per-call borrowed reference frame released safely when the C call unwinds.
    static BORROW_FRAMES: RefCell<Vec<Vec<usize>>> = const { RefCell::new(Vec::new()) };
    /// Thread-local UTF-8 string cache for `HPyUnicode_AsUTF8AndSize` / `HPyBytes_AsString`.
    static HPY_STR_POOL: RefCell<Vec<CString>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn with_capi_frame<T>(f: impl FnOnce() -> T) -> T {
    BORROW_FRAMES.with(|bf| bf.borrow_mut().push(Vec::new()));
    let res = f();
    let borrowed = BORROW_FRAMES.with(|bf| bf.borrow_mut().pop().unwrap_or_default());
    for addr in borrowed {
        unsafe { pyc_Py_DecRef(addr as *mut PycPyObject) };
    }
    res
}

pub(crate) fn make_borrowed(v: PyVal) -> *mut PycPyObject {
    let p = box_pyval(v);
    BORROW_FRAMES.with(|bf| {
        if let Some(frame) = bf.borrow_mut().last_mut() {
            frame.push(p as usize);
        }
    });
    p
}

pub(crate) fn box_pyval(v: PyVal) -> *mut PycPyObject {
    if let Some(ptr) = extract_custom_inst_ptr(v) {
        let p = ptr as *mut PycPyObject;
        unsafe { pyc_Py_IncRef(p) };
        return p;
    }
    inc_ref(v);
    let boxed = Box::new(PycBoxedObj {
        base: PycPyObject {
            ob_refcnt: 1,
            ob_type: std::ptr::null_mut(),
        },
        val_bits: v.to_bits(),
        cstr_cache: std::ptr::null_mut(),
        cstr_len: 0,
        immortal: false,
    });
    let raw = Box::into_raw(boxed) as *mut PycPyObject;
    if let Ok(mut reg) = registry().lock() {
        reg.boxed.insert(raw as usize);
    }
    raw
}

pub(crate) fn make_immortal_exc(exc_name: &str) -> usize {
    let val = with_rt(|rt| rt.exc_classes.get(exc_name).copied().unwrap_or(PyVal::NONE));
    inc_ref(val);
    let boxed = Box::new(PycBoxedObj {
        base: PycPyObject {
            ob_refcnt: IMMORTAL_REFCNT,
            ob_type: std::ptr::null_mut(),
        },
        val_bits: val.to_bits(),
        cstr_cache: std::ptr::null_mut(),
        cstr_len: 0,
        immortal: true,
    });
    let raw = Box::into_raw(boxed) as usize;
    if let Ok(mut reg) = registry().lock() {
        reg.boxed.insert(raw);
    }
    raw
}

pub(crate) fn make_immortal_val(val: PyVal) -> usize {
    let boxed = Box::new(PycBoxedObj {
        base: PycPyObject {
            ob_refcnt: IMMORTAL_REFCNT,
            ob_type: std::ptr::null_mut(),
        },
        val_bits: val.to_bits(),
        cstr_cache: std::ptr::null_mut(),
        cstr_len: 0,
        immortal: true,
    });
    let raw = Box::into_raw(boxed) as usize;
    if let Ok(mut reg) = registry().lock() {
        reg.boxed.insert(raw);
    }
    raw
}

pub(crate) fn make_fn<F>(name: &str, f: F) -> PyVal
where
    F: Fn(&[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync + 'static,
{
    let v = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeFn {
            name: name.to_owned(),
            func: NativeFnWrapper(Arc::new(f)),
        })
    });
    inc_ref(v);
    v
}

/// Registers the Phase 11/36 Clean-Room Native C-API (HPy 0.9 + `abi3` + Core C-API) hooks.
pub fn init_native_capi() {
    register_native_capi_import_hook(native_capi_import_hook);
    register_native_buffer_hook(acquire_native_buffer);
    pyc_rt::dlpack::register_capi_dlpack_hook(abi3_ext::consume_capi_dlpack_capsule);
}
