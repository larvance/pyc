//! Phase 10 + Phase 36 Tier-1 Exhaustive C-API Bridge (`pyc-capi-bridge`).
//!
//! Lazily loads `libpython3.14.so.1.0` via `dlopen(..., RTLD_LAZY | RTLD_GLOBAL)` ONLY when a
//! CPython C-extension `.so` is imported, providing:
//! - Identity-preserving `PyVal <-> PyObject*` foreign object proxies (`ForeignPyObj`),
//! - PEP 590 `PyObject_Vectorcall` fast call marshaling,
//! - Full dunder delegation (attributes, calls, arithmetic, comparisons, indexing, slicing,
//!   iteration, hashing, `int()`/`float()`/`__index__`, `isinstance`/`issubclass`, context managers),
//! - Subclassing CPython C-extension types from pure Python (`class Sub(ExtType):`),
//! - `weakref.ref` support on bridged CPython objects (`PyWeakref_NewRef`),
//! - `PyCapsule` & `PyDateTime_CAPI` capsule bridging,
//! - Bidirectional callbacks (`pyc` functions callable from CPython C extensions via `PyCFunction`),
//! - Full multi-dimensional strided Buffer Protocol (`Py_buffer` / `memoryview`, `ndim >= 0`,
//!   positive & negative strides, PIL `suboffsets`, `cast()`, `hex()`, `release()`, live export lock),
//! - Bidirectional exception translation (including custom C-extension exception classes) and GIL guards.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_longlong, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::fmt;
use pyc_rt::heap::{
    NativeFnWrapper, NativePayload, PyObject as PycObj, dec_ref, inc_ref, with_rt, with_rt_mut,
};
use pyc_rt::hooks::{
    PyBufferView, acquire_buffer_view, register_buffer_hook, register_ext_import_hook,
    register_foreign_subclass_hook, register_foreign_weakref_hook, register_memoryview_hook,
};
use pyc_rt::ops;
use pyc_rt::val::PyVal;
use rustc_hash::FxHashMap;

mod buffer;
mod foreign_obj;
mod marshal;

#[allow(unused_imports)]
use buffer::*;
#[allow(unused_imports)]
use foreign_obj::*;
#[allow(unused_imports)]
use marshal::*;

const RTLD_LAZY: c_int = 1;
const RTLD_GLOBAL: c_int = 0x100;
const METH_VARARGS: c_int = 0x0001;
const METH_KEYWORDS: c_int = 0x0002;
const PYBUF_SIMPLE: c_int = 0x0000;
const PYBUF_FULL_RO: c_int = 0x001c;
const PYBUF_INDIRECT: c_int = 0x0100 | 0x0010 | 0x0008;
const PYBUF_RECORDS_RO: c_int = 0x0018 | 0x0004;

const PY_LT: c_int = 0;
const PY_LE: c_int = 1;
const PY_EQ: c_int = 2;
const PY_NE: c_int = 3;
const PY_GT: c_int = 4;
const PY_GE: c_int = 5;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// Opaque CPython `PyObject` handle.
#[derive(Debug)]
#[repr(C)]
pub struct CPythonObject {
    _private: [u8; 0],
}

/// Exact Python 3.11–3.14 stable `abi3` `Py_buffer` layout (verified against `/usr/include/python3.14/pybuffer.h`).
#[repr(C)]
struct CPyBuffer {
    buf: *mut c_void,
    obj: *mut CPythonObject,
    len: isize,
    itemsize: isize,
    readonly: c_int,
    ndim: c_int,
    format: *mut c_char,
    shape: *mut isize,
    strides: *mut isize,
    suboffsets: *mut isize,
    internal: *mut c_void,
}

impl Default for CPyBuffer {
    fn default() -> Self {
        Self {
            buf: std::ptr::null_mut(),
            obj: std::ptr::null_mut(),
            len: 0,
            itemsize: 0,
            readonly: 1,
            ndim: 0,
            format: std::ptr::null_mut(),
            shape: std::ptr::null_mut(),
            strides: std::ptr::null_mut(),
            suboffsets: std::ptr::null_mut(),
            internal: std::ptr::null_mut(),
        }
    }
}

type PyCFunctionWithKeywords = unsafe extern "C" fn(
    *mut CPythonObject,
    *mut CPythonObject,
    *mut CPythonObject,
) -> *mut CPythonObject;

#[repr(C)]
struct CPyMethodDef {
    ml_name: *const c_char,
    ml_meth: PyCFunctionWithKeywords,
    ml_flags: c_int,
    ml_doc: *const c_char,
}

unsafe impl Sync for CPyMethodDef {}

static PYC_CB_METHOD_DEF: CPyMethodDef = CPyMethodDef {
    ml_name: c"pyc_callback".as_ptr(),
    ml_meth: pyc_callback_trampoline,
    ml_flags: METH_VARARGS | METH_KEYWORDS,
    ml_doc: std::ptr::null(),
};

type UnaryObjFn = unsafe extern "C" fn(*mut CPythonObject) -> *mut CPythonObject;
type BinaryObjFn =
    unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> *mut CPythonObject;
type VectorcallFn = unsafe extern "C" fn(
    *mut CPythonObject,
    *const *mut CPythonObject,
    usize,
    *mut CPythonObject,
) -> *mut CPythonObject;

struct CPyApi {
    py_initialize_ex: unsafe extern "C" fn(c_int),
    py_eval_save_thread: unsafe extern "C" fn() -> *mut c_void,
    gil_ensure: unsafe extern "C" fn() -> c_int,
    gil_release: unsafe extern "C" fn(c_int),
    inc_ref: unsafe extern "C" fn(*mut CPythonObject),
    dec_ref: unsafe extern "C" fn(*mut CPythonObject),
    py_none: *mut CPythonObject,
    py_true: *mut CPythonObject,
    py_false: *mut CPythonObject,
    type_type: *mut CPythonObject,
    type_base_object: *mut CPythonObject,
    type_long: *mut CPythonObject,
    type_bool: *mut CPythonObject,
    type_float: *mut CPythonObject,
    type_unicode: *mut CPythonObject,
    type_bytes: *mut CPythonObject,
    type_list: *mut CPythonObject,
    type_tuple: *mut CPythonObject,
    type_dict: *mut CPythonObject,
    exc_exception: *mut *mut CPythonObject,
    exc_runtime_error: *mut *mut CPythonObject,
    exc_value_error: *mut *mut CPythonObject,
    exc_type_error: *mut *mut CPythonObject,
    exc_key_error: *mut *mut CPythonObject,
    exc_index_error: *mut *mut CPythonObject,
    exc_attr_error: *mut *mut CPythonObject,
    exc_buffer_error: *mut *mut CPythonObject,
    obj_type: UnaryObjFn,
    long_from_ll: unsafe extern "C" fn(c_longlong) -> *mut CPythonObject,
    long_from_str:
        unsafe extern "C" fn(*const c_char, *mut *mut c_char, c_int) -> *mut CPythonObject,
    long_as_ll_overflow: unsafe extern "C" fn(*mut CPythonObject, *mut c_int) -> c_longlong,
    float_from_f64: unsafe extern "C" fn(c_double) -> *mut CPythonObject,
    float_as_f64: unsafe extern "C" fn(*mut CPythonObject) -> c_double,
    unicode_from_str: unsafe extern "C" fn(*const c_char, isize) -> *mut CPythonObject,
    unicode_as_utf8: unsafe extern "C" fn(*mut CPythonObject, *mut isize) -> *const c_char,
    bytes_from_str: unsafe extern "C" fn(*const c_char, isize) -> *mut CPythonObject,
    bytes_as_str: unsafe extern "C" fn(*mut CPythonObject, *mut *mut c_char, *mut isize) -> c_int,
    list_new: unsafe extern "C" fn(isize) -> *mut CPythonObject,
    list_size: unsafe extern "C" fn(*mut CPythonObject) -> isize,
    list_get: unsafe extern "C" fn(*mut CPythonObject, isize) -> *mut CPythonObject,
    list_set: unsafe extern "C" fn(*mut CPythonObject, isize, *mut CPythonObject) -> c_int,
    list_append: unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int,
    tuple_new: unsafe extern "C" fn(isize) -> *mut CPythonObject,
    tuple_size: unsafe extern "C" fn(*mut CPythonObject) -> isize,
    tuple_get: unsafe extern "C" fn(*mut CPythonObject, isize) -> *mut CPythonObject,
    tuple_set: unsafe extern "C" fn(*mut CPythonObject, isize, *mut CPythonObject) -> c_int,
    dict_new: unsafe extern "C" fn() -> *mut CPythonObject,
    dict_set:
        unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject, *mut CPythonObject) -> c_int,
    dict_next: unsafe extern "C" fn(
        *mut CPythonObject,
        *mut isize,
        *mut *mut CPythonObject,
        *mut *mut CPythonObject,
    ) -> c_int,
    set_new: unsafe extern "C" fn(*mut CPythonObject) -> *mut CPythonObject,
    set_add: unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int,
    slice_new: unsafe extern "C" fn(
        *mut CPythonObject,
        *mut CPythonObject,
        *mut CPythonObject,
    ) -> *mut CPythonObject,
    getattr_str: unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> *mut CPythonObject,
    setattr_str:
        unsafe extern "C" fn(*mut CPythonObject, *const c_char, *mut CPythonObject) -> c_int,
    call_obj: unsafe extern "C" fn(
        *mut CPythonObject,
        *mut CPythonObject,
        *mut CPythonObject,
    ) -> *mut CPythonObject,
    vectorcall: Option<VectorcallFn>,
    obj_isinstance: unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int,
    obj_issubclass: unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int,
    obj_hash: unsafe extern "C" fn(*mut CPythonObject) -> isize,
    obj_str: UnaryObjFn,
    obj_repr: UnaryObjFn,
    obj_len: unsafe extern "C" fn(*mut CPythonObject) -> isize,
    obj_is_true: unsafe extern "C" fn(*mut CPythonObject) -> c_int,
    obj_getitem: BinaryObjFn,
    obj_setitem:
        unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject, *mut CPythonObject) -> c_int,
    obj_delitem: unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int,
    obj_richcmp_bool: unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject, c_int) -> c_int,
    obj_get_iter: UnaryObjFn,
    iter_next: UnaryObjFn,
    seq_contains: unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int,
    num_add: BinaryObjFn,
    num_sub: BinaryObjFn,
    num_mul: BinaryObjFn,
    num_truediv: BinaryObjFn,
    num_floordiv: BinaryObjFn,
    num_rem: BinaryObjFn,
    num_pow: unsafe extern "C" fn(
        *mut CPythonObject,
        *mut CPythonObject,
        *mut CPythonObject,
    ) -> *mut CPythonObject,
    num_matmul: BinaryObjFn,
    num_and: BinaryObjFn,
    num_or: BinaryObjFn,
    num_xor: BinaryObjFn,
    num_lshift: BinaryObjFn,
    num_rshift: BinaryObjFn,
    num_neg: UnaryObjFn,
    num_pos: UnaryObjFn,
    num_inv: UnaryObjFn,
    num_long: UnaryObjFn,
    num_float: UnaryObjFn,
    num_index: UnaryObjFn,
    import_module: unsafe extern "C" fn(*const c_char) -> *mut CPythonObject,
    sys_get_obj: unsafe extern "C" fn(*const c_char) -> *mut CPythonObject,
    err_occurred: unsafe extern "C" fn() -> *mut CPythonObject,
    err_fetch: unsafe extern "C" fn(
        *mut *mut CPythonObject,
        *mut *mut CPythonObject,
        *mut *mut CPythonObject,
    ),
    err_normalize: unsafe extern "C" fn(
        *mut *mut CPythonObject,
        *mut *mut CPythonObject,
        *mut *mut CPythonObject,
    ),
    err_clear: unsafe extern "C" fn(),
    err_set_string: unsafe extern "C" fn(*mut CPythonObject, *const c_char),
    check_buffer: unsafe extern "C" fn(*mut CPythonObject) -> c_int,
    get_buffer: unsafe extern "C" fn(*mut CPythonObject, *mut CPyBuffer, c_int) -> c_int,
    release_buffer: unsafe extern "C" fn(*mut CPyBuffer),
    memview_from_obj: UnaryObjFn,
    cfunc_new_ex: unsafe extern "C" fn(
        *const CPyMethodDef,
        *mut CPythonObject,
        *mut CPythonObject,
    ) -> *mut CPythonObject,
    capsule_new: unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        Option<unsafe extern "C" fn(*mut CPythonObject)>,
    ) -> *mut CPythonObject,
    capsule_get_ptr: unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> *mut c_void,
    capsule_get_name: unsafe extern "C" fn(*mut CPythonObject) -> *const c_char,
    capsule_set_name: unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> c_int,
    capsule_is_valid: unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> c_int,
    weakref_new: unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> *mut CPythonObject,
    eval_builtins: *mut CPythonObject,
}

unsafe impl Send for CPyApi {}
unsafe impl Sync for CPyApi {}

static CPY_API: OnceLock<Option<CPyApi>> = OnceLock::new();
static FOREIGN_IDENTITY: OnceLock<Mutex<FxHashMap<usize, PyVal>>> = OnceLock::new();
static METHOD_WRAPPER_FACTORY: OnceLock<usize> = OnceLock::new();

fn identity_table() -> &'static Mutex<FxHashMap<usize, PyVal>> {
    FOREIGN_IDENTITY.get_or_init(|| Mutex::new(FxHashMap::default()))
}

fn load_cpy() -> Option<&'static CPyApi> {
    CPY_API
        .get_or_init(|| unsafe {
            let candidates = [
                c"libpython3.14.so.1.0",
                c"libpython3.14.so",
                c"libpython3.13.so.1.0",
                c"libpython3.12.so.1.0",
            ];
            let mut handle = std::ptr::null_mut();
            for cand in candidates {
                handle = dlopen(cand.as_ptr(), RTLD_LAZY | RTLD_GLOBAL);
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return None;
            }
            let sym = |name: &CStr| -> Option<*mut c_void> {
                let p = dlsym(handle, name.as_ptr());
                if p.is_null() { None } else { Some(p) }
            };
            macro_rules! load_fn {
                ($name:literal, $ty:ty) => {
                    std::mem::transmute::<*mut c_void, $ty>(sym(CStr::from_bytes_with_nul(
                        concat!($name, "\0").as_bytes(),
                    )
                    .ok()?)?)
                };
            }
            let vectorcall = sym(c"PyObject_Vectorcall")
                .map(|p| std::mem::transmute::<*mut c_void, VectorcallFn>(p));
            let mut api = CPyApi {
                py_initialize_ex: load_fn!("Py_InitializeEx", unsafe extern "C" fn(c_int)),
                py_eval_save_thread: load_fn!(
                    "PyEval_SaveThread",
                    unsafe extern "C" fn() -> *mut c_void
                ),
                gil_ensure: load_fn!("PyGILState_Ensure", unsafe extern "C" fn() -> c_int),
                gil_release: load_fn!("PyGILState_Release", unsafe extern "C" fn(c_int)),
                inc_ref: load_fn!("Py_IncRef", unsafe extern "C" fn(*mut CPythonObject)),
                dec_ref: load_fn!("Py_DecRef", unsafe extern "C" fn(*mut CPythonObject)),
                py_none: sym(c"_Py_NoneStruct")?.cast(),
                py_true: sym(c"_Py_TrueStruct")?.cast(),
                py_false: sym(c"_Py_FalseStruct")?.cast(),
                type_type: sym(c"PyType_Type")?.cast(),
                type_base_object: sym(c"PyBaseObject_Type")?.cast(),
                type_long: sym(c"PyLong_Type")?.cast(),
                type_bool: sym(c"PyBool_Type")?.cast(),
                type_float: sym(c"PyFloat_Type")?.cast(),
                type_unicode: sym(c"PyUnicode_Type")?.cast(),
                type_bytes: sym(c"PyBytes_Type")?.cast(),
                type_list: sym(c"PyList_Type")?.cast(),
                type_tuple: sym(c"PyTuple_Type")?.cast(),
                type_dict: sym(c"PyDict_Type")?.cast(),
                exc_exception: sym(c"PyExc_Exception")?.cast(),
                exc_runtime_error: sym(c"PyExc_RuntimeError")?.cast(),
                exc_value_error: sym(c"PyExc_ValueError")?.cast(),
                exc_type_error: sym(c"PyExc_TypeError")?.cast(),
                exc_key_error: sym(c"PyExc_KeyError")?.cast(),
                exc_index_error: sym(c"PyExc_IndexError")?.cast(),
                exc_attr_error: sym(c"PyExc_AttributeError")?.cast(),
                exc_buffer_error: sym(c"PyExc_BufferError")?.cast(),
                obj_type: load_fn!("PyObject_Type", UnaryObjFn),
                long_from_ll: load_fn!(
                    "PyLong_FromLongLong",
                    unsafe extern "C" fn(c_longlong) -> *mut CPythonObject
                ),
                long_from_str: load_fn!(
                    "PyLong_FromString",
                    unsafe extern "C" fn(
                        *const c_char,
                        *mut *mut c_char,
                        c_int,
                    ) -> *mut CPythonObject
                ),
                long_as_ll_overflow: load_fn!(
                    "PyLong_AsLongLongAndOverflow",
                    unsafe extern "C" fn(*mut CPythonObject, *mut c_int) -> c_longlong
                ),
                float_from_f64: load_fn!(
                    "PyFloat_FromDouble",
                    unsafe extern "C" fn(c_double) -> *mut CPythonObject
                ),
                float_as_f64: load_fn!(
                    "PyFloat_AsDouble",
                    unsafe extern "C" fn(*mut CPythonObject) -> c_double
                ),
                unicode_from_str: load_fn!(
                    "PyUnicode_FromStringAndSize",
                    unsafe extern "C" fn(*const c_char, isize) -> *mut CPythonObject
                ),
                unicode_as_utf8: load_fn!(
                    "PyUnicode_AsUTF8AndSize",
                    unsafe extern "C" fn(*mut CPythonObject, *mut isize) -> *const c_char
                ),
                bytes_from_str: load_fn!(
                    "PyBytes_FromStringAndSize",
                    unsafe extern "C" fn(*const c_char, isize) -> *mut CPythonObject
                ),
                bytes_as_str: load_fn!(
                    "PyBytes_AsStringAndSize",
                    unsafe extern "C" fn(*mut CPythonObject, *mut *mut c_char, *mut isize) -> c_int
                ),
                list_new: load_fn!(
                    "PyList_New",
                    unsafe extern "C" fn(isize) -> *mut CPythonObject
                ),
                list_size: load_fn!(
                    "PyList_Size",
                    unsafe extern "C" fn(*mut CPythonObject) -> isize
                ),
                list_get: load_fn!(
                    "PyList_GetItem",
                    unsafe extern "C" fn(*mut CPythonObject, isize) -> *mut CPythonObject
                ),
                list_set: load_fn!(
                    "PyList_SetItem",
                    unsafe extern "C" fn(*mut CPythonObject, isize, *mut CPythonObject) -> c_int
                ),
                list_append: load_fn!(
                    "PyList_Append",
                    unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int
                ),
                tuple_new: load_fn!(
                    "PyTuple_New",
                    unsafe extern "C" fn(isize) -> *mut CPythonObject
                ),
                tuple_size: load_fn!(
                    "PyTuple_Size",
                    unsafe extern "C" fn(*mut CPythonObject) -> isize
                ),
                tuple_get: load_fn!(
                    "PyTuple_GetItem",
                    unsafe extern "C" fn(*mut CPythonObject, isize) -> *mut CPythonObject
                ),
                tuple_set: load_fn!(
                    "PyTuple_SetItem",
                    unsafe extern "C" fn(*mut CPythonObject, isize, *mut CPythonObject) -> c_int
                ),
                dict_new: load_fn!("PyDict_New", unsafe extern "C" fn() -> *mut CPythonObject),
                dict_set: load_fn!(
                    "PyDict_SetItem",
                    unsafe extern "C" fn(
                        *mut CPythonObject,
                        *mut CPythonObject,
                        *mut CPythonObject,
                    ) -> c_int
                ),
                dict_next: load_fn!(
                    "PyDict_Next",
                    unsafe extern "C" fn(
                        *mut CPythonObject,
                        *mut isize,
                        *mut *mut CPythonObject,
                        *mut *mut CPythonObject,
                    ) -> c_int
                ),
                set_new: load_fn!(
                    "PySet_New",
                    unsafe extern "C" fn(*mut CPythonObject) -> *mut CPythonObject
                ),
                set_add: load_fn!(
                    "PySet_Add",
                    unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int
                ),
                slice_new: load_fn!(
                    "PySlice_New",
                    unsafe extern "C" fn(
                        *mut CPythonObject,
                        *mut CPythonObject,
                        *mut CPythonObject,
                    ) -> *mut CPythonObject
                ),
                getattr_str: load_fn!(
                    "PyObject_GetAttrString",
                    unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> *mut CPythonObject
                ),
                setattr_str: load_fn!(
                    "PyObject_SetAttrString",
                    unsafe extern "C" fn(
                        *mut CPythonObject,
                        *const c_char,
                        *mut CPythonObject,
                    ) -> c_int
                ),
                call_obj: load_fn!(
                    "PyObject_Call",
                    unsafe extern "C" fn(
                        *mut CPythonObject,
                        *mut CPythonObject,
                        *mut CPythonObject,
                    ) -> *mut CPythonObject
                ),
                vectorcall,
                obj_isinstance: load_fn!(
                    "PyObject_IsInstance",
                    unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int
                ),
                obj_issubclass: load_fn!(
                    "PyObject_IsSubclass",
                    unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int
                ),
                obj_hash: load_fn!(
                    "PyObject_Hash",
                    unsafe extern "C" fn(*mut CPythonObject) -> isize
                ),
                obj_str: load_fn!("PyObject_Str", UnaryObjFn),
                obj_repr: load_fn!("PyObject_Repr", UnaryObjFn),
                obj_len: load_fn!(
                    "PyObject_Length",
                    unsafe extern "C" fn(*mut CPythonObject) -> isize
                ),
                obj_is_true: load_fn!(
                    "PyObject_IsTrue",
                    unsafe extern "C" fn(*mut CPythonObject) -> c_int
                ),
                obj_getitem: load_fn!("PyObject_GetItem", BinaryObjFn),
                obj_setitem: load_fn!(
                    "PyObject_SetItem",
                    unsafe extern "C" fn(
                        *mut CPythonObject,
                        *mut CPythonObject,
                        *mut CPythonObject,
                    ) -> c_int
                ),
                obj_delitem: load_fn!(
                    "PyObject_DelItem",
                    unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int
                ),
                obj_richcmp_bool: load_fn!(
                    "PyObject_RichCompareBool",
                    unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject, c_int) -> c_int
                ),
                obj_get_iter: load_fn!("PyObject_GetIter", UnaryObjFn),
                iter_next: load_fn!("PyIter_Next", UnaryObjFn),
                seq_contains: load_fn!(
                    "PySequence_Contains",
                    unsafe extern "C" fn(*mut CPythonObject, *mut CPythonObject) -> c_int
                ),
                num_add: load_fn!("PyNumber_Add", BinaryObjFn),
                num_sub: load_fn!("PyNumber_Subtract", BinaryObjFn),
                num_mul: load_fn!("PyNumber_Multiply", BinaryObjFn),
                num_truediv: load_fn!("PyNumber_TrueDivide", BinaryObjFn),
                num_floordiv: load_fn!("PyNumber_FloorDivide", BinaryObjFn),
                num_rem: load_fn!("PyNumber_Remainder", BinaryObjFn),
                num_pow: load_fn!(
                    "PyNumber_Power",
                    unsafe extern "C" fn(
                        *mut CPythonObject,
                        *mut CPythonObject,
                        *mut CPythonObject,
                    ) -> *mut CPythonObject
                ),
                num_matmul: load_fn!("PyNumber_MatrixMultiply", BinaryObjFn),
                num_and: load_fn!("PyNumber_And", BinaryObjFn),
                num_or: load_fn!("PyNumber_Or", BinaryObjFn),
                num_xor: load_fn!("PyNumber_Xor", BinaryObjFn),
                num_lshift: load_fn!("PyNumber_Lshift", BinaryObjFn),
                num_rshift: load_fn!("PyNumber_Rshift", BinaryObjFn),
                num_neg: load_fn!("PyNumber_Negative", UnaryObjFn),
                num_pos: load_fn!("PyNumber_Positive", UnaryObjFn),
                num_inv: load_fn!("PyNumber_Invert", UnaryObjFn),
                num_long: load_fn!("PyNumber_Long", UnaryObjFn),
                num_float: load_fn!("PyNumber_Float", UnaryObjFn),
                num_index: load_fn!("PyNumber_Index", UnaryObjFn),
                import_module: load_fn!(
                    "PyImport_ImportModule",
                    unsafe extern "C" fn(*const c_char) -> *mut CPythonObject
                ),
                sys_get_obj: load_fn!(
                    "PySys_GetObject",
                    unsafe extern "C" fn(*const c_char) -> *mut CPythonObject
                ),
                err_occurred: load_fn!(
                    "PyErr_Occurred",
                    unsafe extern "C" fn() -> *mut CPythonObject
                ),
                err_fetch: load_fn!(
                    "PyErr_Fetch",
                    unsafe extern "C" fn(
                        *mut *mut CPythonObject,
                        *mut *mut CPythonObject,
                        *mut *mut CPythonObject,
                    )
                ),
                err_normalize: load_fn!(
                    "PyErr_NormalizeException",
                    unsafe extern "C" fn(
                        *mut *mut CPythonObject,
                        *mut *mut CPythonObject,
                        *mut *mut CPythonObject,
                    )
                ),
                err_clear: load_fn!("PyErr_Clear", unsafe extern "C" fn()),
                err_set_string: load_fn!(
                    "PyErr_SetString",
                    unsafe extern "C" fn(*mut CPythonObject, *const c_char)
                ),
                check_buffer: load_fn!(
                    "PyObject_CheckBuffer",
                    unsafe extern "C" fn(*mut CPythonObject) -> c_int
                ),
                get_buffer: load_fn!(
                    "PyObject_GetBuffer",
                    unsafe extern "C" fn(*mut CPythonObject, *mut CPyBuffer, c_int) -> c_int
                ),
                release_buffer: load_fn!("PyBuffer_Release", unsafe extern "C" fn(*mut CPyBuffer)),
                memview_from_obj: load_fn!("PyMemoryView_FromObject", UnaryObjFn),
                cfunc_new_ex: load_fn!(
                    "PyCFunction_NewEx",
                    unsafe extern "C" fn(
                        *const CPyMethodDef,
                        *mut CPythonObject,
                        *mut CPythonObject,
                    ) -> *mut CPythonObject
                ),
                capsule_new: load_fn!(
                    "PyCapsule_New",
                    unsafe extern "C" fn(
                        *mut c_void,
                        *const c_char,
                        Option<unsafe extern "C" fn(*mut CPythonObject)>,
                    ) -> *mut CPythonObject
                ),
                capsule_get_ptr: load_fn!(
                    "PyCapsule_GetPointer",
                    unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> *mut c_void
                ),
                capsule_get_name: load_fn!(
                    "PyCapsule_GetName",
                    unsafe extern "C" fn(*mut CPythonObject) -> *const c_char
                ),
                capsule_set_name: load_fn!(
                    "PyCapsule_SetName",
                    unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> c_int
                ),
                capsule_is_valid: load_fn!(
                    "PyCapsule_IsValid",
                    unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> c_int
                ),
                weakref_new: load_fn!(
                    "PyWeakref_NewRef",
                    unsafe extern "C" fn(
                        *mut CPythonObject,
                        *mut CPythonObject,
                    ) -> *mut CPythonObject
                ),
                eval_builtins: std::ptr::null_mut(),
            };
            // Initialize embedded CPython interpreter without installing signal handlers,
            // grab `builtins.eval` for method descriptor wrapping, then release main GIL!
            (api.py_initialize_ex)(0);
            let builtins_mod = (api.import_module)(c"builtins".as_ptr());
            if !builtins_mod.is_null() {
                api.eval_builtins = (api.getattr_str)(builtins_mod, c"eval".as_ptr());
                (api.dec_ref)(builtins_mod);
            }
            let _ = (api.py_eval_save_thread)();
            Some(api)
        })
        .as_ref()
}

struct GilGuard {
    api: &'static CPyApi,
    state: c_int,
}

impl GilGuard {
    fn acquire(api: &'static CPyApi) -> Self {
        let state = unsafe { (api.gil_ensure)() };
        Self { api, state }
    }
}

impl Drop for GilGuard {
    fn drop(&mut self) {
        unsafe { (self.api.gil_release)(self.state) };
    }
}

/// Owned handle to a live CPython `PyObject*` stored inside `PyObject::NativeObj.payload`.
struct ForeignHandle {
    ptr: usize,
}

impl Drop for ForeignHandle {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        if let Ok(mut g) = identity_table().lock() {
            g.remove(&self.ptr);
        }
        if let Some(api) = CPY_API.get().and_then(Option::as_ref) {
            let _gil = GilGuard::acquire(api);
            unsafe { (api.dec_ref)(self.ptr as *mut CPythonObject) };
        }
    }
}

fn make_fn<F>(name: &str, f: F) -> PyVal
where
    F: Fn(&[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync + 'static,
{
    with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeFn {
            name: name.to_owned(),
            func: NativeFnWrapper(Arc::new(f)),
        })
    })
}

// =========================================================================
// Dynamic CPython `.so` Extension Importer Hook
// =========================================================================

fn sync_pyc_sys_path_to_cpython(api: &CPyApi) {
    let live_paths: Vec<String> = with_rt_mut(|rt| {
        let pid = rt
            .modules
            .get("sys")
            .copied()
            .and_then(PyVal::as_obj)
            .and_then(|sid| {
                pyc_rt::arena::with_obj(sid, |o| match o {
                    PycObj::Module { attrs, .. } => attrs.get("path"),
                    _ => None,
                })
                .flatten()
            })
            .and_then(PyVal::as_obj);
        if let Some(pid) = pid
            && let Some(xs) = rt.list_to_vals(pid)
        {
            return xs
                .iter()
                .filter_map(|&v| {
                    v.as_obj().and_then(|id| {
                        pyc_rt::arena::with_obj(id, |o| match o {
                            PycObj::Str(s) => Some(s.to_owned_string()),
                            _ => None,
                        })
                        .flatten()
                    })
                })
                .collect();
        }
        rt.sys_path.clone()
    });
    let mut live_paths = live_paths;
    if let Some(ext_dir) = pyc_rt::heap::materialize_bundled_ext_dir() {
        let s = ext_dir.to_string_lossy().into_owned();
        if !live_paths.contains(&s) {
            live_paths.insert(0, s);
        }
    }

    let isolated = with_rt(|rt| rt.isolated);

    unsafe {
        let cpy_path = (api.sys_get_obj)(c"path".as_ptr());
        if cpy_path.is_null() {
            return;
        }
        if isolated {
            let clear_m = (api.getattr_str)(cpy_path, c"clear".as_ptr());
            if !clear_m.is_null() {
                let empty_tup = (api.tuple_new)(0);
                let r = (api.call_obj)(clear_m, empty_tup, std::ptr::null_mut());
                if !r.is_null() {
                    (api.dec_ref)(r);
                } else {
                    (api.err_clear)();
                }
                (api.dec_ref)(empty_tup);
                (api.dec_ref)(clear_m);
            } else {
                (api.err_clear)();
            }
        }
        let existing_len = (api.list_size)(cpy_path).max(0);
        let mut existing = Vec::with_capacity(existing_len as usize);
        for i in 0..existing_len {
            let item = (api.list_get)(cpy_path, i);
            if let Some(s) = read_py_unicode(api, item) {
                existing.push(s);
            }
        }
        for p in live_paths {
            if !existing.contains(&p) {
                let s_obj = (api.unicode_from_str)(p.as_ptr().cast(), p.len() as isize);
                if !s_obj.is_null() {
                    let _ = (api.list_append)(cpy_path, s_obj);
                    (api.dec_ref)(s_obj);
                }
            }
        }
    }
}

fn cpython_ext_import_hook(mod_name: &str) -> Option<PyVal> {
    let api = load_cpy()?;
    let _gil = GilGuard::acquire(api);
    sync_pyc_sys_path_to_cpython(api);

    let Ok(cname) = CString::new(mod_name) else {
        return None;
    };
    let m = unsafe { (api.import_module)(cname.as_ptr()) };
    if m.is_null() {
        unsafe { (api.err_clear)() };
        return None;
    }
    Some(unsafe { cpy_to_pyval_owned(api, m) })
}

fn consume_foreign_dlpack_capsule(cap: PyVal) -> Option<usize> {
    let raw_addr = extract_foreign_ptr(cap)?;
    let api = load_cpy()?;
    let _gil = GilGuard::acquire(api);
    let raw = raw_addr as *mut CPythonObject;
    unsafe {
        if (api.capsule_is_valid)(raw, c"dltensor".as_ptr()) == 0 {
            return None;
        }
        let managed = (api.capsule_get_ptr)(raw, c"dltensor".as_ptr());
        if managed.is_null() {
            (api.err_clear)();
            return None;
        }
        let _ = (api.capsule_set_name)(raw, c"used_dltensor".as_ptr());
        if !(api.err_occurred)().is_null() {
            (api.err_clear)();
        }
        Some(managed as usize)
    }
}

/// Registers the Phase 10 + Phase 36 + Phase 39 Tier-1 C-API Bridge (`ext` importer, N-D
/// `Py_buffer`, `memoryview`, foreign subclassing, foreign weakrefs, and DLPack zero-copy hook).
pub fn init_capi_bridge() {
    register_ext_import_hook(cpython_ext_import_hook);
    register_buffer_hook(acquire_foreign_buffer);
    register_memoryview_hook(memoryview_ctor);
    register_foreign_subclass_hook(foreign_subclass_hook);
    register_foreign_weakref_hook(foreign_weakref_hook);
    pyc_rt::dlpack::register_foreign_dlpack_hook(consume_foreign_dlpack_capsule);
}
