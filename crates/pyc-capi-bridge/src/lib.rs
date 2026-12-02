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

fn extract_foreign_ptr(v: PyVal) -> Option<usize> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj { payload, .. } => Arc::clone(&payload.0)
            .downcast::<ForeignHandle>()
            .ok()
            .map(|h| h.ptr),
        _ => None,
    })
    .flatten()
}

unsafe fn read_py_unicode(api: &CPyApi, obj: *mut CPythonObject) -> Option<String> {
    let mut len: isize = 0;
    let p = unsafe { (api.unicode_as_utf8)(obj, &mut len) };
    if p.is_null() {
        unsafe { (api.err_clear)() };
        return None;
    }
    let slice = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len.max(0) as usize) };
    Some(String::from_utf8_lossy(slice).into_owned())
}

/// Translates any active CPython exception into the matching `pyc-rt` exception (preserving
/// custom C-extension exception types on `_foreign_exc_type` so `except ext.MyError:` works!).
unsafe fn translate_cpy_exception(api: &'static CPyApi) -> PyVal {
    if unsafe { (api.err_occurred)() }.is_null() {
        return PyVal::NONE;
    }
    let mut ptype: *mut CPythonObject = std::ptr::null_mut();
    let mut pvalue: *mut CPythonObject = std::ptr::null_mut();
    let mut ptb: *mut CPythonObject = std::ptr::null_mut();
    unsafe {
        (api.err_fetch)(&mut ptype, &mut pvalue, &mut ptb);
        (api.err_normalize)(&mut ptype, &mut pvalue, &mut ptb);
    }

    let mut exc_name = "RuntimeError".to_owned();
    if !ptype.is_null() {
        let name_obj = unsafe { (api.getattr_str)(ptype, c"__name__".as_ptr()) };
        if !name_obj.is_null() {
            if let Some(s) = unsafe { read_py_unicode(api, name_obj) } {
                exc_name = s;
            }
            unsafe { (api.dec_ref)(name_obj) };
        }
    }
    let mut msg = String::new();
    if !pvalue.is_null() {
        let str_obj = unsafe { (api.obj_str)(pvalue) };
        if !str_obj.is_null() {
            if let Some(s) = unsafe { read_py_unicode(api, str_obj) } {
                msg = s;
            }
            unsafe { (api.dec_ref)(str_obj) };
        }
    }
    let foreign_ptype = if !ptype.is_null() {
        // Transfer ownership of `ptype` ref into `ForeignPyObj`.
        Some(wrap_foreign_pyobj(api, ptype))
    } else {
        None
    };
    unsafe {
        if !pvalue.is_null() {
            (api.dec_ref)(pvalue);
        }
        if !ptb.is_null() {
            (api.dec_ref)(ptb);
        }
        (api.err_clear)();
    }

    let exc_cls = with_rt(|rt| {
        rt.exc_classes
            .get(&exc_name)
            .or_else(|| rt.exc_classes.get("Exception"))
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    let mut exc =
        pyc_rt::heap::PyException::new(exc_cls, exc_name, vec![pyc_rt::heap::make_str(msg)], None);
    if let Some(fty) = foreign_ptype {
        exc.extra_attrs.push(("_foreign_exc_type".to_owned(), fty));
    }
    let exc_val = pyc_rt::heap::alloc(PycObj::Exception(exc));
    ops::raise_val(Some(exc_val));
    PyVal::NONE
}

/// Trampoline allowing CPython C extensions to call directly back into `pyc` functions!
unsafe extern "C" fn pyc_callback_trampoline(
    self_cap: *mut CPythonObject,
    args_tup: *mut CPythonObject,
    kwargs_dict: *mut CPythonObject,
) -> *mut CPythonObject {
    let Some(api) = CPY_API.get().and_then(Option::as_ref) else {
        return std::ptr::null_mut();
    };
    let raw_bits = unsafe { (api.capsule_get_ptr)(self_cap, c"pyc_cb".as_ptr()) } as u64;
    let callee = PyVal::from_bits(raw_bits);

    let mut pos = Vec::new();
    if !args_tup.is_null() {
        let n = unsafe { (api.tuple_size)(args_tup) }.max(0);
        for i in 0..n {
            let item = unsafe { (api.tuple_get)(args_tup, i) };
            unsafe { (api.inc_ref)(item) };
            pos.push(unsafe { cpy_to_pyval_owned(api, item) });
        }
    }
    let mut kw = Vec::new();
    if !kwargs_dict.is_null() {
        let mut ppos: isize = 0;
        let mut k: *mut CPythonObject = std::ptr::null_mut();
        let mut v: *mut CPythonObject = std::ptr::null_mut();
        while unsafe { (api.dict_next)(kwargs_dict, &mut ppos, &mut k, &mut v) } != 0 {
            let kname = unsafe { read_py_unicode(api, k) }.unwrap_or_default();
            unsafe { (api.inc_ref)(v) };
            let pv = unsafe { cpy_to_pyval_owned(api, v) };
            kw.push((kname, pv));
        }
    }

    let res = ops::call_value(callee, &pos, &kw);
    if ops::has_exc() {
        let exc = ops::get_exc();
        let ename = exc
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PycObj::Exception(e) => Some(e.type_name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "RuntimeError".to_owned());
        let emsg = fmt::py_str(exc);
        ops::clear_exc();
        let exc_cls = unsafe {
            match ename.as_str() {
                "ValueError" => *api.exc_value_error,
                "TypeError" => *api.exc_type_error,
                "KeyError" => *api.exc_key_error,
                "IndexError" => *api.exc_index_error,
                "AttributeError" => *api.exc_attr_error,
                "BufferError" => *api.exc_buffer_error,
                "Exception" => *api.exc_exception,
                _ => *api.exc_runtime_error,
            }
        };
        let cmsg = CString::new(emsg).unwrap_or_default();
        unsafe { (api.err_set_string)(exc_cls, cmsg.as_ptr()) };
        return std::ptr::null_mut();
    }
    unsafe { pyval_to_cpy(api, res) }
}

/// Returns a CPython helper `lambda cb: (lambda *a, **kw: cb(*a, **kw))` so Python methods placed on
/// a CPython subclass of a C-extension type are genuine CPython `FunctionType` descriptors!
unsafe fn get_method_wrapper_factory(api: &'static CPyApi) -> *mut CPythonObject {
    let addr = *METHOD_WRAPPER_FACTORY.get_or_init(|| {
        if api.eval_builtins.is_null() {
            return 0;
        }
        let expr = "lambda cb: (lambda *a, **kw: cb(*a, **kw))";
        let s = unsafe { (api.unicode_from_str)(expr.as_ptr().cast(), expr.len() as isize) };
        let g = unsafe { (api.dict_new)() };
        let tup = unsafe { (api.tuple_new)(2) };
        unsafe {
            (api.tuple_set)(tup, 0, s);
            (api.tuple_set)(tup, 1, g);
        }
        let factory = unsafe { (api.call_obj)(api.eval_builtins, tup, std::ptr::null_mut()) };
        unsafe { (api.dec_ref)(tup) };
        if factory.is_null() {
            unsafe { (api.err_clear)() };
            0
        } else {
            factory as usize
        }
    });
    addr as *mut CPythonObject
}

/// Converts a `pyc` [`PyVal`] into a new owned CPython `*mut CPythonObject`.
unsafe fn pyval_to_cpy(api: &'static CPyApi, v: PyVal) -> *mut CPythonObject {
    if v.is_none() {
        unsafe { (api.inc_ref)(api.py_none) };
        return api.py_none;
    }
    if let Some(b) = v.as_bool() {
        let p = if b { api.py_true } else { api.py_false };
        unsafe { (api.inc_ref)(p) };
        return p;
    }
    if let Some(i) = v.as_inline_int() {
        return unsafe { (api.long_from_ll)(i) };
    }
    if let Some(f) = v.as_float() {
        return unsafe { (api.float_from_f64)(f) };
    }
    if let Some(fptr) = extract_foreign_ptr(v) {
        let p = fptr as *mut CPythonObject;
        unsafe { (api.inc_ref)(p) };
        return p;
    }

    enum Snap {
        BigInt(String),
        Str(String),
        Bytes(Vec<u8>),
        List(Vec<PyVal>),
        Tuple(Vec<PyVal>),
        Dict(Vec<(PyVal, PyVal)>),
        Set(Vec<PyVal>),
        Slice(Option<i64>, Option<i64>, Option<i64>),
        BuiltinClass(String),
        MemViewBytes(Vec<u8>),
        Callable(PyVal),
        Fallback,
    }

    let snap = (|| {
        let Some(id) = v.as_obj() else {
            return Snap::Fallback;
        };
        if pyc_rt::arena::with_obj(id, |o| matches!(o, PycObj::List(_))).unwrap_or(false) {
            return Snap::List(pyc_rt::heap::list_to_vals(id).unwrap_or_default());
        }
        pyc_rt::arena::with_obj(id, |o| match o {
            PycObj::BigInt(bi) => Snap::BigInt(bi.to_string()),
            PycObj::Str(s) => Snap::Str(s.to_owned_string()),
            PycObj::Bytes(b) => Snap::Bytes(b.clone()),
            PycObj::Tuple(xs) => Snap::Tuple(xs.clone()),
            PycObj::Dict(d) => Snap::Dict(d.pairs_vec()),
            PycObj::Set(s) => Snap::Set(s.items_vec()),
            PycObj::Slice { start, stop, step } => Snap::Slice(*start, *stop, *step),
            PycObj::Class(c) => Snap::BuiltinClass(c.name.clone()),
            PycObj::NativeObj {
                type_name, payload, ..
            } if type_name == "memoryview" => {
                if let Some(mv) = payload.0.downcast_ref::<PyBufferView>() {
                    Snap::MemViewBytes(mv.bytes_copy.clone())
                } else {
                    Snap::Fallback
                }
            }
            PycObj::Func(_)
            | PycObj::NativeFn { .. }
            | PycObj::BuiltinFn(_)
            | PycObj::BoundMethod { .. } => Snap::Callable(v),
            _ => Snap::Fallback,
        })
        .unwrap_or(Snap::Fallback)
    })();

    match snap {
        Snap::BigInt(s) => {
            let cs = CString::new(s).unwrap_or_default();
            unsafe { (api.long_from_str)(cs.as_ptr(), std::ptr::null_mut(), 10) }
        }
        Snap::Str(s) => unsafe { (api.unicode_from_str)(s.as_ptr().cast(), s.len() as isize) },
        Snap::Bytes(b) => unsafe { (api.bytes_from_str)(b.as_ptr().cast(), b.len() as isize) },
        Snap::List(xs) => {
            let lst = unsafe { (api.list_new)(xs.len() as isize) };
            for (i, item) in xs.into_iter().enumerate() {
                let citem = unsafe { pyval_to_cpy(api, item) };
                unsafe { (api.list_set)(lst, i as isize, citem) };
            }
            lst
        }
        Snap::Tuple(xs) => {
            let tup = unsafe { (api.tuple_new)(xs.len() as isize) };
            for (i, item) in xs.into_iter().enumerate() {
                let citem = unsafe { pyval_to_cpy(api, item) };
                unsafe { (api.tuple_set)(tup, i as isize, citem) };
            }
            tup
        }
        Snap::Dict(ps) => {
            let d = unsafe { (api.dict_new)() };
            for (k, val) in ps {
                let ck = unsafe { pyval_to_cpy(api, k) };
                let cv = unsafe { pyval_to_cpy(api, val) };
                unsafe {
                    (api.dict_set)(d, ck, cv);
                    (api.dec_ref)(ck);
                    (api.dec_ref)(cv);
                }
            }
            d
        }
        Snap::Set(xs) => {
            let s = unsafe { (api.set_new)(std::ptr::null_mut()) };
            for item in xs {
                let ci = unsafe { pyval_to_cpy(api, item) };
                unsafe {
                    let _ = (api.set_add)(s, ci);
                    (api.dec_ref)(ci);
                }
            }
            s
        }
        Snap::Slice(start, stop, step) => {
            let s0 = start.map_or_else(
                || {
                    unsafe { (api.inc_ref)(api.py_none) };
                    api.py_none
                },
                |n| unsafe { (api.long_from_ll)(n) },
            );
            let s1 = stop.map_or_else(
                || {
                    unsafe { (api.inc_ref)(api.py_none) };
                    api.py_none
                },
                |n| unsafe { (api.long_from_ll)(n) },
            );
            let s2 = step.map_or_else(
                || {
                    unsafe { (api.inc_ref)(api.py_none) };
                    api.py_none
                },
                |n| unsafe { (api.long_from_ll)(n) },
            );
            let sl = unsafe { (api.slice_new)(s0, s1, s2) };
            unsafe {
                (api.dec_ref)(s0);
                (api.dec_ref)(s1);
                (api.dec_ref)(s2);
            }
            sl
        }
        Snap::BuiltinClass(name) => {
            let ty_ptr = unsafe {
                match name.as_str() {
                    "object" => api.type_base_object,
                    "type" => api.type_type,
                    "int" => api.type_long,
                    "bool" => api.type_bool,
                    "float" => api.type_float,
                    "str" => api.type_unicode,
                    "bytes" => api.type_bytes,
                    "list" => api.type_list,
                    "tuple" => api.type_tuple,
                    "dict" => api.type_dict,
                    "Exception" => *api.exc_exception,
                    "ValueError" => *api.exc_value_error,
                    "TypeError" => *api.exc_type_error,
                    "RuntimeError" => *api.exc_runtime_error,
                    "KeyError" => *api.exc_key_error,
                    "IndexError" => *api.exc_index_error,
                    "AttributeError" => *api.exc_attr_error,
                    "BufferError" => *api.exc_buffer_error,
                    _ => std::ptr::null_mut(),
                }
            };
            if !ty_ptr.is_null() {
                unsafe { (api.inc_ref)(ty_ptr) };
                return ty_ptr;
            }
            let s = fmt::py_str(v);
            unsafe { (api.unicode_from_str)(s.as_ptr().cast(), s.len() as isize) }
        }
        Snap::MemViewBytes(bs) => {
            let b_obj = unsafe { (api.bytes_from_str)(bs.as_ptr().cast(), bs.len() as isize) };
            let mv = unsafe { (api.memview_from_obj)(b_obj) };
            unsafe { (api.dec_ref)(b_obj) };
            mv
        }
        Snap::Callable(cb) => {
            inc_ref(cb);
            let cap =
                unsafe { (api.capsule_new)(cb.to_bits() as *mut c_void, c"pyc_cb".as_ptr(), None) };
            let func = unsafe { (api.cfunc_new_ex)(&PYC_CB_METHOD_DEF, cap, std::ptr::null_mut()) };
            unsafe { (api.dec_ref)(cap) };
            func
        }
        Snap::Fallback => {
            let s = fmt::py_str(v);
            unsafe { (api.unicode_from_str)(s.as_ptr().cast(), s.len() as isize) }
        }
    }
}

/// Converts an OWNED CPython `*mut CPythonObject` into a [`PyVal`] (always consumes `ptr`'s refcount).
unsafe fn cpy_to_pyval_owned(api: &'static CPyApi, ptr: *mut CPythonObject) -> PyVal {
    if ptr.is_null() {
        return unsafe { translate_cpy_exception(api) };
    }
    if ptr == api.py_none {
        unsafe { (api.dec_ref)(ptr) };
        return PyVal::NONE;
    }
    if ptr == api.py_true {
        unsafe { (api.dec_ref)(ptr) };
        return PyVal::TRUE;
    }
    if ptr == api.py_false {
        unsafe { (api.dec_ref)(ptr) };
        return PyVal::FALSE;
    }

    let ty = unsafe { (api.obj_type)(ptr) };
    let ret = if ty == api.type_bool {
        let t = unsafe { (api.obj_is_true)(ptr) } != 0;
        Some(PyVal::from_bool(t))
    } else if ty == api.type_long {
        let mut overflow: c_int = 0;
        let v = unsafe { (api.long_as_ll_overflow)(ptr, &mut overflow) };
        if overflow == 0 && unsafe { (api.err_occurred)() }.is_null() {
            Some(pyc_rt::heap::make_int(v))
        } else {
            unsafe { (api.err_clear)() };
            let s_obj = unsafe { (api.obj_str)(ptr) };
            let txt = if s_obj.is_null() {
                "0".to_owned()
            } else {
                let s = unsafe { read_py_unicode(api, s_obj) }.unwrap_or_else(|| "0".to_owned());
                unsafe { (api.dec_ref)(s_obj) };
                s
            };
            Some(PyVal::from_bits(unsafe {
                pyc_rt::ffi::pyc_rt_const_bigint(txt.as_ptr(), txt.len())
            }))
        }
    } else if ty == api.type_float {
        let f = unsafe { (api.float_as_f64)(ptr) };
        Some(PyVal::from_float(f))
    } else if ty == api.type_unicode {
        let s = unsafe { read_py_unicode(api, ptr) }.unwrap_or_default();
        Some(pyc_rt::heap::make_str(s))
    } else if ty == api.type_bytes {
        let mut buf: *mut c_char = std::ptr::null_mut();
        let mut len: isize = 0;
        let vec = if unsafe { (api.bytes_as_str)(ptr, &mut buf, &mut len) } == 0 && !buf.is_null() {
            unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), len.max(0) as usize) }.to_vec()
        } else {
            unsafe { (api.err_clear)() };
            Vec::new()
        };
        Some(pyc_rt::heap::alloc(PycObj::Bytes(vec)))
    } else if ty == api.type_list {
        let n = unsafe { (api.list_size)(ptr) }.max(0);
        let mut items = Vec::with_capacity(n as usize);
        for i in 0..n {
            let it = unsafe { (api.list_get)(ptr, i) };
            unsafe { (api.inc_ref)(it) };
            items.push(unsafe { cpy_to_pyval_owned(api, it) });
        }
        Some(pyc_rt::heap::make_list(items))
    } else if ty == api.type_tuple {
        let n = unsafe { (api.tuple_size)(ptr) }.max(0);
        let mut items = Vec::with_capacity(n as usize);
        for i in 0..n {
            let it = unsafe { (api.tuple_get)(ptr, i) };
            unsafe { (api.inc_ref)(it) };
            items.push(unsafe { cpy_to_pyval_owned(api, it) });
        }
        Some(pyc_rt::heap::alloc(PycObj::Tuple(items)))
    } else if ty == api.type_dict {
        let mut pos: isize = 0;
        let mut k: *mut CPythonObject = std::ptr::null_mut();
        let mut v: *mut CPythonObject = std::ptr::null_mut();
        let mut pairs = Vec::new();
        while unsafe { (api.dict_next)(ptr, &mut pos, &mut k, &mut v) } != 0 {
            unsafe {
                (api.inc_ref)(k);
                (api.inc_ref)(v);
            }
            let pk = unsafe { cpy_to_pyval_owned(api, k) };
            let pv = unsafe { cpy_to_pyval_owned(api, v) };
            pairs.push((pk, pv));
        }
        Some(pyc_rt::dict_storage::alloc_dict_from_pairs(pairs))
    } else {
        None
    };

    unsafe { (api.dec_ref)(ty) };
    if let Some(v) = ret {
        unsafe { (api.dec_ref)(ptr) };
        return v;
    }

    // Wrap non-primitive CPython object in identity-preserving `ForeignPyObj`!
    wrap_foreign_pyobj(api, ptr)
}

/// Calls a CPython callable using PEP 590 `PyObject_Vectorcall` fast path (avoiding heap tuple/dict
/// allocations on hot calls!), falling back to `PyObject_Call` when unavailable.
unsafe fn call_cpy_fast(
    api: &'static CPyApi,
    callee: *mut CPythonObject,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> *mut CPythonObject {
    if let Some(vcall) = api.vectorcall {
        let total = args.len() + kw.len();
        let mut stack_buf: [*mut CPythonObject; 8] = [std::ptr::null_mut(); 8];
        let mut heap_buf: Vec<*mut CPythonObject> = Vec::new();
        let slice: &mut [*mut CPythonObject] = if total <= 8 {
            &mut stack_buf[..total]
        } else {
            heap_buf.resize(total, std::ptr::null_mut());
            &mut heap_buf[..total]
        };
        for (i, &a) in args.iter().enumerate() {
            slice[i] = unsafe { pyval_to_cpy(api, a) };
        }
        let kwnames = if kw.is_empty() {
            std::ptr::null_mut()
        } else {
            let kt = unsafe { (api.tuple_new)(kw.len() as isize) };
            for (j, (k, v)) in kw.iter().enumerate() {
                let ck = unsafe { (api.unicode_from_str)(k.as_ptr().cast(), k.len() as isize) };
                unsafe { (api.tuple_set)(kt, j as isize, ck) };
                slice[args.len() + j] = unsafe { pyval_to_cpy(api, *v) };
            }
            kt
        };
        let res = unsafe {
            vcall(
                callee,
                if total == 0 {
                    std::ptr::null()
                } else {
                    slice.as_ptr()
                },
                args.len(),
                kwnames,
            )
        };
        for &p in slice.iter() {
            if !p.is_null() {
                unsafe { (api.dec_ref)(p) };
            }
        }
        if !kwnames.is_null() {
            unsafe { (api.dec_ref)(kwnames) };
        }
        return res;
    }

    let tup = unsafe { (api.tuple_new)(args.len() as isize) };
    for (i, &a) in args.iter().enumerate() {
        let ca = unsafe { pyval_to_cpy(api, a) };
        unsafe { (api.tuple_set)(tup, i as isize, ca) };
    }
    let kw_ptr = if kw.is_empty() {
        std::ptr::null_mut()
    } else {
        let d = unsafe { (api.dict_new)() };
        for (k, v) in kw {
            let ck = unsafe { (api.unicode_from_str)(k.as_ptr().cast(), k.len() as isize) };
            let cv = unsafe { pyval_to_cpy(api, *v) };
            unsafe {
                (api.dict_set)(d, ck, cv);
                (api.dec_ref)(ck);
                (api.dec_ref)(cv);
            }
        }
        d
    };
    let res = unsafe { (api.call_obj)(callee, tup, kw_ptr) };
    unsafe {
        (api.dec_ref)(tup);
        if !kw_ptr.is_null() {
            (api.dec_ref)(kw_ptr);
        }
    }
    res
}

fn wrap_foreign_pyobj(api: &'static CPyApi, ptr: *mut CPythonObject) -> PyVal {
    let addr = ptr as usize;
    let cached = identity_table()
        .lock()
        .ok()
        .and_then(|g| g.get(&addr).copied());
    if let Some(existing) = cached {
        // Release the duplicate owned ref we just received because the cached proxy already owns 1 ref.
        unsafe { (api.dec_ref)(ptr) };
        return existing;
    }

    let make_bin = |name: &'static str, op_fn: BinaryObjFn, reverse: bool| {
        make_fn(name, move |args, _| {
            let Some(&other) = args.first() else {
                return with_rt(|rt| rt.not_implemented);
            };
            let _gil = GilGuard::acquire(api);
            let o_ptr = unsafe { pyval_to_cpy(api, other) };
            let res = if reverse {
                unsafe { op_fn(o_ptr, addr as *mut CPythonObject) }
            } else {
                unsafe { op_fn(addr as *mut CPythonObject, o_ptr) }
            };
            unsafe { (api.dec_ref)(o_ptr) };
            unsafe { cpy_to_pyval_owned(api, res) }
        })
    };

    let make_cmp = |name: &'static str, op_code: c_int| {
        make_fn(name, move |args, _| {
            let Some(&other) = args.first() else {
                return PyVal::FALSE;
            };
            let _gil = GilGuard::acquire(api);
            let o_ptr = unsafe { pyval_to_cpy(api, other) };
            let rc = unsafe { (api.obj_richcmp_bool)(addr as *mut CPythonObject, o_ptr, op_code) };
            unsafe { (api.dec_ref)(o_ptr) };
            if rc < 0 {
                return unsafe { translate_cpy_exception(api) };
            }
            PyVal::from_bool(rc != 0)
        })
    };

    let make_unary = |name: &'static str, op_fn: UnaryObjFn| {
        make_fn(name, move |_, _| {
            let _gil = GilGuard::acquire(api);
            let res = unsafe { op_fn(addr as *mut CPythonObject) };
            unsafe { cpy_to_pyval_owned(api, res) }
        })
    };

    let pow_fn = make_fn("__pow__", move |args, _| {
        let Some(&other) = args.first() else {
            return with_rt(|rt| rt.not_implemented);
        };
        let _gil = GilGuard::acquire(api);
        let o_ptr = unsafe { pyval_to_cpy(api, other) };
        let res = unsafe { (api.num_pow)(addr as *mut CPythonObject, o_ptr, api.py_none) };
        unsafe { (api.dec_ref)(o_ptr) };
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let call_fn = make_fn("__call__", move |args, kw| {
        let _gil = GilGuard::acquire(api);
        let res = unsafe { call_cpy_fast(api, addr as *mut CPythonObject, args, kw) };
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if attr == "__pyc_capsule_name__" {
            let _gil = GilGuard::acquire(api);
            let cname = unsafe { (api.capsule_get_name)(addr as *mut CPythonObject) };
            if !unsafe { (api.err_occurred)() }.is_null() {
                unsafe { (api.err_clear)() };
                return PyVal::NONE;
            }
            if cname.is_null() {
                return PyVal::NONE;
            }
            let s = unsafe { CStr::from_ptr(cname) }
                .to_string_lossy()
                .into_owned();
            return pyc_rt::heap::make_str(s);
        }
        let Ok(cs) = CString::new(attr.as_str()) else {
            return pyc_rt::heap::raise_msg("AttributeError", attr);
        };
        let _gil = GilGuard::acquire(api);
        let res = unsafe { (api.getattr_str)(addr as *mut CPythonObject, cs.as_ptr()) };
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let attr = fmt::py_str(args[0]);
        let Ok(cs) = CString::new(attr.as_str()) else {
            return pyc_rt::heap::raise_msg("AttributeError", attr);
        };
        let _gil = GilGuard::acquire(api);
        let cv = unsafe { pyval_to_cpy(api, args[1]) };
        let rc = unsafe { (api.setattr_str)(addr as *mut CPythonObject, cs.as_ptr(), cv) };
        unsafe { (api.dec_ref)(cv) };
        if rc < 0 {
            return unsafe { translate_cpy_exception(api) };
        }
        PyVal::NONE
    });

    let delattr_fn = make_fn("__delattr__", move |args, _| {
        let Some(&av) = args.first() else {
            return PyVal::NONE;
        };
        let attr = fmt::py_str(av);
        let Ok(cs) = CString::new(attr.as_str()) else {
            return pyc_rt::heap::raise_msg("AttributeError", attr);
        };
        let _gil = GilGuard::acquire(api);
        let rc = unsafe {
            (api.setattr_str)(
                addr as *mut CPythonObject,
                cs.as_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc < 0 {
            return unsafe { translate_cpy_exception(api) };
        }
        PyVal::NONE
    });

    let inst_check = make_fn("__instancecheck__", move |args, _| {
        let Some(&inst) = args.first() else {
            return PyVal::FALSE;
        };
        let _gil = GilGuard::acquire(api);
        let ci = unsafe { pyval_to_cpy(api, inst) };
        let rc = unsafe { (api.obj_isinstance)(ci, addr as *mut CPythonObject) };
        unsafe { (api.dec_ref)(ci) };
        if rc < 0 {
            unsafe { (api.err_clear)() };
            return PyVal::FALSE;
        }
        PyVal::from_bool(rc != 0)
    });

    let sub_check = make_fn("__subclasscheck__", move |args, _| {
        let Some(&sub) = args.first() else {
            return PyVal::FALSE;
        };
        let _gil = GilGuard::acquire(api);
        let cs = unsafe { pyval_to_cpy(api, sub) };
        let rc = unsafe { (api.obj_issubclass)(cs, addr as *mut CPythonObject) };
        unsafe { (api.dec_ref)(cs) };
        if rc < 0 {
            unsafe { (api.err_clear)() };
            return PyVal::FALSE;
        }
        PyVal::from_bool(rc != 0)
    });

    let hash_fn = make_fn("__hash__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let h = unsafe { (api.obj_hash)(addr as *mut CPythonObject) };
        if h == -1 && !unsafe { (api.err_occurred)() }.is_null() {
            return unsafe { translate_cpy_exception(api) };
        }
        pyc_rt::heap::make_int(h as i64)
    });

    let str_fn = make_fn("__str__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let s_obj = unsafe { (api.obj_str)(addr as *mut CPythonObject) };
        unsafe { cpy_to_pyval_owned(api, s_obj) }
    });

    let repr_fn = make_fn("__repr__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let r_obj = unsafe { (api.obj_repr)(addr as *mut CPythonObject) };
        unsafe { cpy_to_pyval_owned(api, r_obj) }
    });

    let len_fn = make_fn("__len__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let n = unsafe { (api.obj_len)(addr as *mut CPythonObject) };
        if n < 0 {
            return unsafe { translate_cpy_exception(api) };
        }
        pyc_rt::heap::make_int(n as i64)
    });

    let bool_fn = make_fn("__bool__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let rc = unsafe { (api.obj_is_true)(addr as *mut CPythonObject) };
        if rc < 0 {
            return unsafe { translate_cpy_exception(api) };
        }
        PyVal::from_bool(rc != 0)
    });

    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(&k) = args.first() else {
            return pyc_rt::heap::raise_msg("TypeError", "missing key");
        };
        let _gil = GilGuard::acquire(api);
        let ck = unsafe { pyval_to_cpy(api, k) };
        let res = unsafe { (api.obj_getitem)(addr as *mut CPythonObject, ck) };
        unsafe { (api.dec_ref)(ck) };
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let setitem_fn = make_fn("__setitem__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let _gil = GilGuard::acquire(api);
        let ck = unsafe { pyval_to_cpy(api, args[0]) };
        let cv = unsafe { pyval_to_cpy(api, args[1]) };
        let rc = unsafe { (api.obj_setitem)(addr as *mut CPythonObject, ck, cv) };
        unsafe {
            (api.dec_ref)(ck);
            (api.dec_ref)(cv);
        }
        if rc < 0 {
            return unsafe { translate_cpy_exception(api) };
        }
        PyVal::NONE
    });

    let delitem_fn = make_fn("__delitem__", move |args, _| {
        let Some(&k) = args.first() else {
            return PyVal::NONE;
        };
        let _gil = GilGuard::acquire(api);
        let ck = unsafe { pyval_to_cpy(api, k) };
        let rc = unsafe { (api.obj_delitem)(addr as *mut CPythonObject, ck) };
        unsafe { (api.dec_ref)(ck) };
        if rc < 0 {
            return unsafe { translate_cpy_exception(api) };
        }
        PyVal::NONE
    });

    let contains_fn = make_fn("__contains__", move |args, _| {
        let Some(&k) = args.first() else {
            return PyVal::FALSE;
        };
        let _gil = GilGuard::acquire(api);
        let ck = unsafe { pyval_to_cpy(api, k) };
        let rc = unsafe { (api.seq_contains)(addr as *mut CPythonObject, ck) };
        unsafe { (api.dec_ref)(ck) };
        if rc < 0 {
            return unsafe { translate_cpy_exception(api) };
        }
        PyVal::from_bool(rc != 0)
    });

    let iter_fn = make_fn("__iter__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let it = unsafe { (api.obj_get_iter)(addr as *mut CPythonObject) };
        unsafe { cpy_to_pyval_owned(api, it) }
    });

    let next_fn = make_fn("__next__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let item = unsafe { (api.iter_next)(addr as *mut CPythonObject) };
        if item.is_null() {
            if !unsafe { (api.err_occurred)() }.is_null() {
                return unsafe { translate_cpy_exception(api) };
            }
            return pyc_rt::heap::raise_msg("StopIteration", "");
        }
        unsafe { cpy_to_pyval_owned(api, item) }
    });

    let enter_fn = make_fn("__enter__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let m = unsafe { (api.getattr_str)(addr as *mut CPythonObject, c"__enter__".as_ptr()) };
        if m.is_null() {
            return unsafe { translate_cpy_exception(api) };
        }
        let res = unsafe { call_cpy_fast(api, m, &[], &[]) };
        unsafe { (api.dec_ref)(m) };
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let exit_fn = make_fn("__exit__", move |args, _| {
        let _gil = GilGuard::acquire(api);
        let m = unsafe { (api.getattr_str)(addr as *mut CPythonObject, c"__exit__".as_ptr()) };
        if m.is_null() {
            return unsafe { translate_cpy_exception(api) };
        }
        let a0 = args.first().copied().unwrap_or(PyVal::NONE);
        let a1 = args.get(1).copied().unwrap_or(PyVal::NONE);
        let a2 = args.get(2).copied().unwrap_or(PyVal::NONE);
        let res = unsafe { call_cpy_fast(api, m, &[a0, a1, a2], &[]) };
        unsafe { (api.dec_ref)(m) };
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let coerce_exc_fn = make_fn("__coerce_exception__", move |_, _| {
        let _gil = GilGuard::acquire(api);
        let obj = addr as *mut CPythonObject;
        let builtins = unsafe { (api.import_module)(c"builtins".as_ptr()) };
        if builtins.is_null() {
            unsafe { (api.err_clear)() };
            return PyVal::NONE;
        }
        let base_exc = unsafe { (api.getattr_str)(builtins, c"BaseException".as_ptr()) };
        unsafe { (api.dec_ref)(builtins) };
        if base_exc.is_null() {
            unsafe { (api.err_clear)() };
            return PyVal::NONE;
        }
        let is_inst = unsafe { (api.obj_isinstance)(obj, base_exc) };
        if is_inst < 0 {
            unsafe { (api.err_clear)() };
        }
        let is_sub = if is_inst <= 0 {
            let r = unsafe { (api.obj_issubclass)(obj, base_exc) };
            if r < 0 {
                unsafe { (api.err_clear)() };
            }
            r
        } else {
            0
        };
        unsafe { (api.dec_ref)(base_exc) };
        if is_inst <= 0 && is_sub <= 0 {
            return PyVal::NONE;
        }
        let (exc_ty, msg) = if is_inst > 0 {
            let ty = unsafe { (api.obj_type)(obj) };
            let str_obj = unsafe { (api.obj_str)(obj) };
            let m = if !str_obj.is_null() {
                let s = unsafe { read_py_unicode(api, str_obj) }.unwrap_or_default();
                unsafe { (api.dec_ref)(str_obj) };
                s
            } else {
                unsafe { (api.err_clear)() };
                String::new()
            };
            (ty, m)
        } else {
            unsafe { (api.inc_ref)(obj) };
            (obj, String::new())
        };
        let mut exc_name = "Exception".to_owned();
        if !exc_ty.is_null() {
            let nm = unsafe { (api.getattr_str)(exc_ty, c"__name__".as_ptr()) };
            if !nm.is_null() {
                if let Some(s) = unsafe { read_py_unicode(api, nm) } {
                    exc_name = s;
                }
                unsafe { (api.dec_ref)(nm) };
            } else {
                unsafe { (api.err_clear)() };
            }
        }
        let fty = if !exc_ty.is_null() {
            Some(wrap_foreign_pyobj(api, exc_ty))
        } else {
            None
        };
        let exc_cls = with_rt(|rt| {
            rt.exc_classes
                .get(&exc_name)
                .or_else(|| rt.exc_classes.get("Exception"))
                .copied()
                .unwrap_or(PyVal::NONE)
        });
        let args = if msg.is_empty() && is_sub > 0 {
            Vec::new()
        } else {
            vec![pyc_rt::heap::make_str(msg)]
        };
        let mut exc = pyc_rt::heap::PyException::new(exc_cls, exc_name, args, None);
        if let Some(ft) = fty {
            exc.extra_attrs.push(("_foreign_exc_type".to_owned(), ft));
        }
        pyc_rt::heap::alloc(PycObj::Exception(exc))
    });

    let attrs = vec![
        ("__call__".to_owned(), call_fn),
        ("__getattr__".to_owned(), getattr_fn),
        ("__setattr__".to_owned(), setattr_fn),
        ("__delattr__".to_owned(), delattr_fn),
        ("__instancecheck__".to_owned(), inst_check),
        ("__subclasscheck__".to_owned(), sub_check),
        ("__coerce_exception__".to_owned(), coerce_exc_fn),
        ("__hash__".to_owned(), hash_fn),
        ("__int__".to_owned(), make_unary("__int__", api.num_long)),
        (
            "__float__".to_owned(),
            make_unary("__float__", api.num_float),
        ),
        (
            "__index__".to_owned(),
            make_unary("__index__", api.num_index),
        ),
        ("__str__".to_owned(), str_fn),
        ("__repr__".to_owned(), repr_fn),
        ("__len__".to_owned(), len_fn),
        ("__bool__".to_owned(), bool_fn),
        ("__getitem__".to_owned(), getitem_fn),
        ("__setitem__".to_owned(), setitem_fn),
        ("__delitem__".to_owned(), delitem_fn),
        ("__contains__".to_owned(), contains_fn),
        ("__iter__".to_owned(), iter_fn),
        ("__next__".to_owned(), next_fn),
        ("__enter__".to_owned(), enter_fn),
        ("__exit__".to_owned(), exit_fn),
        ("__eq__".to_owned(), make_cmp("__eq__", PY_EQ)),
        ("__ne__".to_owned(), make_cmp("__ne__", PY_NE)),
        ("__lt__".to_owned(), make_cmp("__lt__", PY_LT)),
        ("__le__".to_owned(), make_cmp("__le__", PY_LE)),
        ("__gt__".to_owned(), make_cmp("__gt__", PY_GT)),
        ("__ge__".to_owned(), make_cmp("__ge__", PY_GE)),
        (
            "__add__".to_owned(),
            make_bin("__add__", api.num_add, false),
        ),
        (
            "__radd__".to_owned(),
            make_bin("__radd__", api.num_add, true),
        ),
        (
            "__sub__".to_owned(),
            make_bin("__sub__", api.num_sub, false),
        ),
        (
            "__rsub__".to_owned(),
            make_bin("__rsub__", api.num_sub, true),
        ),
        (
            "__mul__".to_owned(),
            make_bin("__mul__", api.num_mul, false),
        ),
        (
            "__rmul__".to_owned(),
            make_bin("__rmul__", api.num_mul, true),
        ),
        (
            "__truediv__".to_owned(),
            make_bin("__truediv__", api.num_truediv, false),
        ),
        (
            "__rtruediv__".to_owned(),
            make_bin("__rtruediv__", api.num_truediv, true),
        ),
        (
            "__floordiv__".to_owned(),
            make_bin("__floordiv__", api.num_floordiv, false),
        ),
        (
            "__rfloordiv__".to_owned(),
            make_bin("__rfloordiv__", api.num_floordiv, true),
        ),
        (
            "__mod__".to_owned(),
            make_bin("__mod__", api.num_rem, false),
        ),
        (
            "__rmod__".to_owned(),
            make_bin("__rmod__", api.num_rem, true),
        ),
        ("__pow__".to_owned(), pow_fn),
        (
            "__matmul__".to_owned(),
            make_bin("__matmul__", api.num_matmul, false),
        ),
        (
            "__and__".to_owned(),
            make_bin("__and__", api.num_and, false),
        ),
        ("__or__".to_owned(), make_bin("__or__", api.num_or, false)),
        (
            "__xor__".to_owned(),
            make_bin("__xor__", api.num_xor, false),
        ),
        (
            "__lshift__".to_owned(),
            make_bin("__lshift__", api.num_lshift, false),
        ),
        (
            "__rshift__".to_owned(),
            make_bin("__rshift__", api.num_rshift, false),
        ),
        ("__neg__".to_owned(), make_unary("__neg__", api.num_neg)),
        ("__pos__".to_owned(), make_unary("__pos__", api.num_pos)),
        (
            "__invert__".to_owned(),
            make_unary("__invert__", api.num_inv),
        ),
    ];

    let obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "ForeignPyObj".to_owned(),
            attrs,
            payload: NativePayload(Arc::new(ForeignHandle { ptr: addr })),
        })
    });
    if let Ok(mut g) = identity_table().lock() {
        g.insert(addr, obj);
    }
    obj
}

// =========================================================================
// Phase 36: Subclassing C Extension Types & Weakrefs on Foreign Objects
// =========================================================================

fn foreign_subclass_hook(
    name: &str,
    bases: &[PyVal],
    namespace: PyVal,
    _kw: &[(String, PyVal)],
) -> Option<PyVal> {
    let api = load_cpy()?;
    let _gil = GilGuard::acquire(api);

    let cname = unsafe { (api.unicode_from_str)(name.as_ptr().cast(), name.len() as isize) };
    let cbases = unsafe { (api.tuple_new)(bases.len() as isize) };
    for (i, &b) in bases.iter().enumerate() {
        let cb = unsafe { pyval_to_cpy(api, b) };
        unsafe { (api.tuple_set)(cbases, i as isize, cb) };
    }
    let cns = unsafe { (api.dict_new)() };
    let factory = unsafe { get_method_wrapper_factory(api) };
    let pairs = namespace
        .as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PycObj::Dict(d) => Some(d.pairs_vec()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_default();

    for (k, v) in pairs {
        let ck = unsafe { pyval_to_cpy(api, k) };
        let is_py_fn = v.as_obj().is_some_and(|id| {
            pyc_rt::arena::with_obj(id, |o| matches!(o, PycObj::Func(_))).unwrap_or(false)
        });
        let cv = if is_py_fn && !factory.is_null() {
            let raw_cb = unsafe { pyval_to_cpy(api, v) };
            let wtup = unsafe { (api.tuple_new)(1) };
            unsafe { (api.tuple_set)(wtup, 0, raw_cb) };
            let wrapped = unsafe { (api.call_obj)(factory, wtup, std::ptr::null_mut()) };
            unsafe { (api.dec_ref)(wtup) };
            if wrapped.is_null() {
                unsafe { (api.err_clear)() };
                unsafe { pyval_to_cpy(api, v) }
            } else {
                wrapped
            }
        } else {
            unsafe { pyval_to_cpy(api, v) }
        };
        unsafe {
            (api.dict_set)(cns, ck, cv);
            (api.dec_ref)(ck);
            (api.dec_ref)(cv);
        }
    }

    let args_tup = unsafe { (api.tuple_new)(3) };
    unsafe {
        (api.tuple_set)(args_tup, 0, cname);
        (api.tuple_set)(args_tup, 1, cbases);
        (api.tuple_set)(args_tup, 2, cns);
    }
    let sub_cls = unsafe { (api.call_obj)(api.type_type, args_tup, std::ptr::null_mut()) };
    unsafe { (api.dec_ref)(args_tup) };
    Some(unsafe { cpy_to_pyval_owned(api, sub_cls) })
}

fn foreign_weakref_hook(target: PyVal, callback: Option<PyVal>) -> Option<PyVal> {
    let addr = extract_foreign_ptr(target)?;
    let api = load_cpy()?;
    let _gil = GilGuard::acquire(api);
    let cb_ptr = match callback {
        Some(c) if !c.is_none() => unsafe { pyval_to_cpy(api, c) },
        _ => std::ptr::null_mut(),
    };
    let wr = unsafe { (api.weakref_new)(addr as *mut CPythonObject, cb_ptr) };
    if !cb_ptr.is_null() {
        unsafe { (api.dec_ref)(cb_ptr) };
    }
    Some(unsafe { cpy_to_pyval_owned(api, wr) })
}

// =========================================================================
// Multi-Dimensional Strided Buffer Protocol (`Py_buffer` / `memoryview`)
// =========================================================================

unsafe fn nd_elem_ptr(
    base: *const u8,
    indices: &[isize],
    strides: &[isize],
    suboffsets: &[isize],
) -> *const u8 {
    let mut ptr = base;
    for (dim, (&idx, &stride)) in indices.iter().zip(strides.iter()).enumerate() {
        ptr = unsafe { ptr.offset(idx * stride) };
        if let Some(&sub) = suboffsets.get(dim)
            && sub >= 0
        {
            let indirect = unsafe { *(ptr as *const *const u8) };
            ptr = unsafe { indirect.offset(sub) };
        }
    }
    ptr
}

unsafe fn linearize_nd_bytes(
    base: *const u8,
    itemsize: usize,
    shape: &[isize],
    strides: &[isize],
    suboffsets: &[isize],
) -> Vec<u8> {
    if base.is_null() {
        return Vec::new();
    }
    if shape.is_empty() {
        return unsafe { std::slice::from_raw_parts(base, itemsize) }.to_vec();
    }
    let mut total_elems: usize = 1;
    for &dim in shape {
        if dim <= 0 {
            return Vec::new();
        }
        total_elems = total_elems.saturating_mul(dim as usize);
    }
    let mut out = Vec::with_capacity(total_elems.saturating_mul(itemsize));
    let mut coords = vec![0isize; shape.len()];
    #[allow(clippy::too_many_arguments)]
    fn walk(
        dim: usize,
        base: *const u8,
        itemsize: usize,
        shape: &[isize],
        strides: &[isize],
        suboffsets: &[isize],
        coords: &mut [isize],
        out: &mut Vec<u8>,
    ) {
        if dim == shape.len() {
            let ptr = unsafe { nd_elem_ptr(base, coords, strides, suboffsets) };
            let sl = unsafe { std::slice::from_raw_parts(ptr, itemsize) };
            out.extend_from_slice(sl);
            return;
        }
        for i in 0..shape[dim] {
            coords[dim] = i;
            walk(
                dim + 1,
                base,
                itemsize,
                shape,
                strides,
                suboffsets,
                coords,
                out,
            );
        }
    }
    walk(
        0,
        base,
        itemsize,
        shape,
        strides,
        suboffsets,
        &mut coords,
        &mut out,
    );
    out
}

fn is_c_contiguous(shape: &[isize], strides: &[isize], itemsize: usize) -> bool {
    if shape.is_empty() {
        return true;
    }
    let mut expected = itemsize as isize;
    for (&dim, &st) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && st != expected {
            return false;
        }
        expected = expected.saturating_mul(dim.max(1));
    }
    true
}

fn is_f_contiguous(shape: &[isize], strides: &[isize], itemsize: usize) -> bool {
    if shape.is_empty() {
        return true;
    }
    let mut expected = itemsize as isize;
    for (&dim, &st) in shape.iter().zip(strides.iter()) {
        if dim > 1 && st != expected {
            return false;
        }
        expected = expected.saturating_mul(dim.max(1));
    }
    true
}

fn acquire_foreign_buffer(obj: PyVal) -> Option<PyBufferView> {
    let addr = extract_foreign_ptr(obj)?;
    let api = load_cpy()?;
    let _gil = GilGuard::acquire(api);
    let ptr = addr as *mut CPythonObject;
    if unsafe { (api.check_buffer)(ptr) } == 0 {
        return None;
    }
    let mut buf = CPyBuffer::default();
    let got = unsafe { (api.get_buffer)(ptr, &mut buf, PYBUF_INDIRECT | 0x0004) } == 0
        || unsafe {
            (api.err_clear)();
            (api.get_buffer)(ptr, &mut buf, PYBUF_FULL_RO) == 0
        }
        || unsafe {
            (api.err_clear)();
            (api.get_buffer)(ptr, &mut buf, PYBUF_RECORDS_RO) == 0
        }
        || unsafe {
            (api.err_clear)();
            (api.get_buffer)(ptr, &mut buf, PYBUF_SIMPLE) == 0
        };
    if !got {
        unsafe { (api.err_clear)() };
        return None;
    }
    let len = buf.len.max(0) as usize;
    let itemsize = buf.itemsize.max(1) as usize;
    let ndim = buf.ndim.max(0) as usize;
    let format = if buf.format.is_null() {
        "B".to_owned()
    } else {
        unsafe { CStr::from_ptr(buf.format) }
            .to_string_lossy()
            .into_owned()
    };
    let shape = if ndim == 0 {
        Vec::new()
    } else if !buf.shape.is_null() {
        unsafe { std::slice::from_raw_parts(buf.shape, ndim) }.to_vec()
    } else {
        vec![(len / itemsize) as isize]
    };
    let strides = if ndim == 0 {
        Vec::new()
    } else if !buf.strides.is_null() {
        unsafe { std::slice::from_raw_parts(buf.strides, ndim) }.to_vec()
    } else {
        let mut st = vec![itemsize as isize; ndim];
        for i in (0..ndim.saturating_sub(1)).rev() {
            st[i] = st[i + 1] * shape[i + 1].max(1);
        }
        st
    };
    let suboffsets = if !buf.suboffsets.is_null() && ndim > 0 {
        unsafe { std::slice::from_raw_parts(buf.suboffsets, ndim) }.to_vec()
    } else {
        Vec::new()
    };
    let bytes_copy = if pyc_rt::hooks::buffer_copy_wanted() && !buf.buf.is_null() && len > 0 {
        if suboffsets.is_empty() && is_c_contiguous(&shape, &strides, itemsize) {
            unsafe { std::slice::from_raw_parts(buf.buf.cast::<u8>(), len) }.to_vec()
        } else {
            unsafe {
                linearize_nd_bytes(
                    buf.buf.cast::<u8>(),
                    itemsize,
                    &shape,
                    &strides,
                    &suboffsets,
                )
            }
        }
    } else {
        Vec::new()
    };
    let raw_ptr = buf.buf as usize;
    let readonly = buf.readonly != 0;
    unsafe { (api.release_buffer)(&mut buf) };

    Some(PyBufferView {
        ptr: raw_ptr,
        len,
        itemsize,
        ndim,
        format,
        shape,
        strides,
        suboffsets,
        readonly,
        bytes_copy,
    })
}

fn format_itemsize(fmt_code: &str) -> Option<usize> {
    let code = fmt_code.trim_start_matches(['@', '=', '<', '>', '!']);
    match code {
        "b" | "B" | "c" | "?" => Some(1),
        "h" | "H" => Some(2),
        "i" | "I" | "f" => Some(4),
        "l" | "L" | "q" | "Q" | "d" | "n" | "N" => Some(8),
        _ => None,
    }
}

fn unpack_element(fmt_code: &str, slice: &[u8]) -> PyVal {
    let code = fmt_code.trim_start_matches(['@', '=', '<', '>', '!']);
    match code {
        "?" => PyVal::from_bool(slice.first().copied().unwrap_or(0) != 0),
        "b" => pyc_rt::heap::make_int(i64::from(slice.first().copied().unwrap_or(0) as i8)),
        "B" => pyc_rt::heap::make_int(i64::from(slice.first().copied().unwrap_or(0))),
        "c" => pyc_rt::heap::alloc(PycObj::Bytes(slice.get(..1).unwrap_or(&[]).to_vec())),
        "h" => {
            let a: [u8; 2] = slice
                .get(..2)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 2]);
            pyc_rt::heap::make_int(i64::from(i16::from_ne_bytes(a)))
        }
        "H" => {
            let a: [u8; 2] = slice
                .get(..2)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 2]);
            pyc_rt::heap::make_int(i64::from(u16::from_ne_bytes(a)))
        }
        "i" => {
            let a: [u8; 4] = slice
                .get(..4)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 4]);
            pyc_rt::heap::make_int(i64::from(i32::from_ne_bytes(a)))
        }
        "I" => {
            let a: [u8; 4] = slice
                .get(..4)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 4]);
            pyc_rt::heap::make_int(i64::from(u32::from_ne_bytes(a)))
        }
        "l" | "q" | "n" => {
            let a: [u8; 8] = slice
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 8]);
            pyc_rt::heap::make_int(i64::from_ne_bytes(a))
        }
        "L" | "Q" | "N" => {
            let a: [u8; 8] = slice
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 8]);
            pyc_rt::heap::make_int(u64::from_ne_bytes(a) as i64)
        }
        "f" => {
            let a: [u8; 4] = slice
                .get(..4)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 4]);
            PyVal::from_float(f64::from(f32::from_ne_bytes(a)))
        }
        "d" => {
            let a: [u8; 8] = slice
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 8]);
            PyVal::from_float(f64::from_ne_bytes(a))
        }
        _ => pyc_rt::heap::make_int(i64::from(slice.first().copied().unwrap_or(0))),
    }
}

fn pack_element(fmt_code: &str, val: PyVal, dst: &mut [u8]) -> Result<(), &'static str> {
    let code = fmt_code.trim_start_matches(['@', '=', '<', '>', '!']);
    match code {
        "d" if dst.len() == 8 => {
            let f = pyc_rt::heap::as_f64(val).ok_or("expected float")?;
            dst.copy_from_slice(&f.to_ne_bytes());
        }
        "f" if dst.len() == 4 => {
            let f = pyc_rt::heap::as_f64(val).ok_or("expected float")?;
            dst.copy_from_slice(&(f as f32).to_ne_bytes());
        }
        "q" | "l" | "n" if dst.len() == 8 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&i.to_ne_bytes());
        }
        "Q" | "L" | "N" if dst.len() == 8 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as u64).to_ne_bytes());
        }
        "i" if dst.len() == 4 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as i32).to_ne_bytes());
        }
        "I" if dst.len() == 4 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as u32).to_ne_bytes());
        }
        "h" if dst.len() == 2 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as i16).to_ne_bytes());
        }
        "H" if dst.len() == 2 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as u16).to_ne_bytes());
        }
        "b" if dst.len() == 1 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst[0] = (i as i8) as u8;
        }
        "B" if dst.len() == 1 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst[0] = i as u8;
        }
        _ => return Err("unsupported memoryview format for assignment"),
    }
    Ok(())
}

fn read_view_bytes(v: &PyBufferView) -> Vec<u8> {
    if v.ptr != 0 {
        if v.suboffsets.is_empty() && is_c_contiguous(&v.shape, &v.strides, v.itemsize) {
            unsafe { std::slice::from_raw_parts(v.ptr as *const u8, v.len) }.to_vec()
        } else {
            unsafe {
                linearize_nd_bytes(
                    v.ptr as *const u8,
                    v.itemsize,
                    &v.shape,
                    &v.strides,
                    &v.suboffsets,
                )
            }
        }
    } else {
        v.bytes_copy.clone()
    }
}

fn build_nd_tolist(v: &PyBufferView) -> PyVal {
    let linear = read_view_bytes(v);
    if v.ndim == 0 || v.shape.is_empty() {
        return unpack_element(&v.format, &linear[..v.itemsize.min(linear.len())]);
    }
    fn build_rec(
        dim: usize,
        shape: &[isize],
        fmt: &str,
        itemsize: usize,
        linear: &[u8],
        cursor: &mut usize,
    ) -> PyVal {
        let count = shape[dim].max(0) as usize;
        let mut out = Vec::with_capacity(count);
        if dim + 1 == shape.len() {
            for _ in 0..count {
                let off = *cursor;
                *cursor += itemsize;
                let sl = linear.get(off..off + itemsize).unwrap_or(&[]);
                out.push(unpack_element(fmt, sl));
            }
        } else {
            for _ in 0..count {
                out.push(build_rec(dim + 1, shape, fmt, itemsize, linear, cursor));
            }
        }
        pyc_rt::heap::make_list(out)
    }
    let mut cursor = 0usize;
    build_rec(0, &v.shape, &v.format, v.itemsize, &linear, &mut cursor)
}

fn make_memoryview_from_view(view: PyBufferView, owner: Option<PyVal>) -> PyVal {
    if let Some(ow) = owner {
        inc_ref(ow);
    }
    struct OwnerGuard(Option<PyVal>);
    impl Drop for OwnerGuard {
        fn drop(&mut self) {
            if let Some(v) = self.0.take() {
                dec_ref(v);
            }
        }
    }
    let owner_arc = Arc::new(OwnerGuard(owner));
    let view_arc = Arc::new(view);
    let released = Arc::new(Mutex::new(false));

    let v1 = Arc::clone(&view_arc);
    let r1 = Arc::clone(&released);
    let tobytes_fn = make_fn("tobytes", move |_, _| {
        if r1.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        pyc_rt::heap::alloc(PycObj::Bytes(read_view_bytes(&v1)))
    });

    let v_hex = Arc::clone(&view_arc);
    let r_hex = Arc::clone(&released);
    let hex_fn = make_fn("hex", move |_, _| {
        if r_hex.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let bs = read_view_bytes(&v_hex);
        let mut s = String::with_capacity(bs.len() * 2);
        for &b in &bs {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        pyc_rt::heap::make_str(s)
    });

    let v2 = Arc::clone(&view_arc);
    let r2 = Arc::clone(&released);
    let tolist_fn = make_fn("tolist", move |_, _| {
        if r2.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        build_nd_tolist(&v2)
    });

    let v3 = Arc::clone(&view_arc);
    let len_fn = make_fn("__len__", move |_, _| {
        let n = v3.shape.first().copied().unwrap_or(0) as i64;
        pyc_rt::heap::make_int(n)
    });

    let v4 = Arc::clone(&view_arc);
    let r4 = Arc::clone(&released);
    let ow4 = Arc::clone(&owner_arc);
    let getitem_fn = make_fn("__getitem__", move |ga, _| {
        if r4.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        let Some(&key) = ga.first() else {
            return pyc_rt::heap::raise_msg("TypeError", "missing index");
        };
        // 1. Tuple index for N-D memoryview: `mv[i, j]`
        let tuple_coords: Option<Vec<i64>> = key.as_obj().and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PycObj::Tuple(elts) => elts
                    .iter()
                    .map(|&e| pyc_rt::heap::as_i64(e))
                    .collect::<Option<Vec<i64>>>(),
                _ => None,
            })
            .flatten()
        });
        if let Some(raw_coords) = tuple_coords {
            if raw_coords.len() != v4.ndim {
                return pyc_rt::heap::raise_msg("IndexError", "invalid number of indices");
            }
            let mut coords = Vec::with_capacity(v4.ndim);
            for (d, mut idx) in raw_coords.into_iter().enumerate() {
                let dim = v4.shape[d] as i64;
                if idx < 0 {
                    idx += dim;
                }
                if idx < 0 || idx >= dim {
                    return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
                }
                coords.push(idx as isize);
            }
            if v4.ptr != 0 {
                let p = unsafe {
                    nd_elem_ptr(v4.ptr as *const u8, &coords, &v4.strides, &v4.suboffsets)
                };
                let sl = unsafe { std::slice::from_raw_parts(p, v4.itemsize) };
                return unpack_element(&v4.format, sl);
            }
            // Linear fallback for owned byte copy.
            let mut flat = 0usize;
            for (d, &c) in coords.iter().enumerate() {
                flat = flat * (v4.shape[d].max(1) as usize) + (c as usize);
            }
            let off = flat * v4.itemsize;
            return unpack_element(
                &v4.format,
                v4.bytes_copy.get(off..off + v4.itemsize).unwrap_or(&[]),
            );
        }

        // 2. Slice index on memoryview: `mv[start:stop:step]`
        let slice_opt: Option<(Option<i64>, Option<i64>, Option<i64>)> =
            key.as_obj().and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PycObj::Slice { start, stop, step } => Some((*start, *stop, *step)),
                    _ => None,
                })
                .flatten()
            });
        if let Some((st_v, sp_v, step_v)) = slice_opt {
            if v4.ndim == 0 {
                return pyc_rt::heap::raise_msg("TypeError", "cannot slice 0-d memoryview");
            }
            let dim0 = v4.shape[0] as i64;
            let step = step_v.unwrap_or(1);
            if step == 0 {
                return pyc_rt::heap::raise_msg("ValueError", "slice step cannot be zero");
            }
            let (def_start, def_stop) = if step > 0 { (0, dim0) } else { (dim0 - 1, -1) };
            let mut start = st_v.unwrap_or(def_start);
            let mut stop = sp_v.unwrap_or(def_stop);
            if start < 0 {
                start += dim0;
            }
            if sp_v.is_some() && stop < 0 {
                stop += dim0;
            }
            if step > 0 {
                start = start.clamp(0, dim0);
                stop = stop.clamp(0, dim0);
            } else {
                start = start.clamp(-1, dim0 - 1);
                stop = stop.clamp(-1, dim0 - 1);
            }
            let new_len0 = if (step > 0 && start >= stop) || (step < 0 && start <= stop) {
                0isize
            } else if step > 0 {
                ((stop - start + step - 1) / step) as isize
            } else {
                ((start - stop - step - 1) / (-step)) as isize
            };
            let mut new_shape = v4.shape.clone();
            new_shape[0] = new_len0;
            let mut new_strides = v4.strides.clone();
            new_strides[0] = v4.strides[0] * (step as isize);
            let elem_per_row: usize = new_shape[1..].iter().map(|&d| d.max(0) as usize).product();
            let new_nbytes = (new_len0.max(0) as usize) * elem_per_row * v4.itemsize;
            let new_ptr = if v4.ptr != 0 && new_len0 > 0 {
                unsafe { (v4.ptr as *const u8).offset((start as isize) * v4.strides[0]) as usize }
            } else {
                0
            };
            let bytes_copy = if new_ptr != 0 {
                unsafe {
                    linearize_nd_bytes(
                        new_ptr as *const u8,
                        v4.itemsize,
                        &new_shape,
                        &new_strides,
                        &v4.suboffsets,
                    )
                }
            } else {
                let mut cp = Vec::new();
                let mut cur = start;
                let row_bytes = elem_per_row * v4.itemsize;
                while (step > 0 && cur < stop) || (step < 0 && cur > stop) {
                    let off = (cur as usize) * row_bytes;
                    if let Some(sl) = v4.bytes_copy.get(off..off + row_bytes) {
                        cp.extend_from_slice(sl);
                    }
                    cur += step;
                }
                cp
            };
            return make_memoryview_from_view(
                PyBufferView {
                    ptr: new_ptr,
                    len: new_nbytes,
                    itemsize: v4.itemsize,
                    ndim: v4.ndim,
                    format: v4.format.clone(),
                    shape: new_shape,
                    strides: new_strides,
                    suboffsets: v4.suboffsets.clone(),
                    readonly: v4.readonly,
                    bytes_copy,
                },
                ow4.0,
            );
        }

        // 3. Single integer index: 1D scalar or sub-dimension.
        let Some(mut idx) = pyc_rt::heap::as_i64(key) else {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview indices must be integers or tuples",
            );
        };
        if v4.ndim == 0 {
            return pyc_rt::heap::raise_msg("TypeError", "invalid indexing of 0-dim memory");
        }
        let dim0 = v4.shape[0] as i64;
        if idx < 0 {
            idx += dim0;
        }
        if idx < 0 || idx >= dim0 {
            return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
        }
        if v4.ndim == 1 {
            if v4.ptr != 0 {
                let p = unsafe {
                    nd_elem_ptr(
                        v4.ptr as *const u8,
                        &[idx as isize],
                        &v4.strides,
                        &v4.suboffsets,
                    )
                };
                let sl = unsafe { std::slice::from_raw_parts(p, v4.itemsize) };
                return unpack_element(&v4.format, sl);
            }
            let off = (idx as usize) * v4.itemsize;
            return unpack_element(
                &v4.format,
                v4.bytes_copy.get(off..off + v4.itemsize).unwrap_or(&[]),
            );
        }
        // Return (ndim - 1) sub-view
        let new_shape = v4.shape[1..].to_vec();
        let new_strides = v4.strides[1..].to_vec();
        let new_sub = if v4.suboffsets.len() > 1 {
            v4.suboffsets[1..].to_vec()
        } else {
            Vec::new()
        };
        let new_ptr = if v4.ptr != 0 {
            unsafe {
                nd_elem_ptr(
                    v4.ptr as *const u8,
                    &[idx as isize],
                    &v4.strides[..1],
                    &v4.suboffsets,
                ) as usize
            }
        } else {
            0
        };
        let new_nbytes: usize = new_shape
            .iter()
            .map(|&d| d.max(0) as usize)
            .product::<usize>()
            * v4.itemsize;
        let bytes_copy = if new_ptr != 0 {
            unsafe {
                linearize_nd_bytes(
                    new_ptr as *const u8,
                    v4.itemsize,
                    &new_shape,
                    &new_strides,
                    &new_sub,
                )
            }
        } else {
            let off = (idx as usize) * new_nbytes;
            v4.bytes_copy
                .get(off..off + new_nbytes)
                .unwrap_or(&[])
                .to_vec()
        };
        make_memoryview_from_view(
            PyBufferView {
                ptr: new_ptr,
                len: new_nbytes,
                itemsize: v4.itemsize,
                ndim: v4.ndim - 1,
                format: v4.format.clone(),
                shape: new_shape,
                strides: new_strides,
                suboffsets: new_sub,
                readonly: v4.readonly,
                bytes_copy,
            },
            ow4.0,
        )
    });

    let v5 = Arc::clone(&view_arc);
    let r5 = Arc::clone(&released);
    let setitem_fn = make_fn("__setitem__", move |sa, _| {
        if r5.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        if v5.readonly || v5.ptr == 0 {
            return with_rt_mut(|rt| rt.raise_msg("TypeError", "cannot modify read-only memory"));
        }
        if sa.len() < 2 {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview assignment requires key and value",
            );
        }
        let coords: Vec<isize> = if let Some(t) = sa[0].as_obj().and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PycObj::Tuple(elts) => elts
                    .iter()
                    .map(|&e| pyc_rt::heap::as_i64(e))
                    .collect::<Option<Vec<i64>>>(),
                _ => None,
            })
            .flatten()
        }) {
            if t.len() != v5.ndim {
                return pyc_rt::heap::raise_msg("IndexError", "invalid number of indices");
            }
            let mut out = Vec::with_capacity(v5.ndim);
            for (d, mut idx) in t.into_iter().enumerate() {
                let dim = v5.shape[d] as i64;
                if idx < 0 {
                    idx += dim;
                }
                if idx < 0 || idx >= dim {
                    return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
                }
                out.push(idx as isize);
            }
            out
        } else if let Some(mut idx) = pyc_rt::heap::as_i64(sa[0]) {
            if v5.ndim != 1 {
                return pyc_rt::heap::raise_msg(
                    "TypeError",
                    "expected tuple index for multi-dimensional memoryview",
                );
            }
            let dim0 = v5.shape[0] as i64;
            if idx < 0 {
                idx += dim0;
            }
            if idx < 0 || idx >= dim0 {
                return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
            }
            vec![idx as isize]
        } else {
            return pyc_rt::heap::raise_msg("TypeError", "memoryview indices must be integers");
        };

        let p = unsafe {
            nd_elem_ptr(v5.ptr as *const u8, &coords, &v5.strides, &v5.suboffsets) as *mut u8
        };
        let dst = unsafe { std::slice::from_raw_parts_mut(p, v5.itemsize) };
        if let Err(msg) = pack_element(&v5.format, sa[1], dst) {
            return pyc_rt::heap::raise_msg("TypeError", msg);
        }
        PyVal::NONE
    });

    let v_cast = Arc::clone(&view_arc);
    let ow_cast = Arc::clone(&owner_arc);
    let cast_fn = make_fn("cast", move |args, kw| {
        let new_fmt = args
            .first()
            .map_or_else(|| "B".to_owned(), |&v| fmt::py_str(v));
        let Some(new_itemsize) = format_itemsize(&new_fmt) else {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                format!("memoryview: destination format '{new_fmt}' unsupported"),
            );
        };
        if !is_c_contiguous(&v_cast.shape, &v_cast.strides, v_cast.itemsize) {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview: casts are restricted to C-contiguous views",
            );
        }
        if !v_cast.len.is_multiple_of(new_itemsize) {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview: length is not a multiple of itemsize",
            );
        }
        let shape_arg = args
            .get(1)
            .copied()
            .or_else(|| kw.iter().find(|(k, _)| k == "shape").map(|(_, v)| *v));
        let new_shape: Vec<isize> = if let Some(sv) = shape_arg {
            let dims: Vec<isize> = ops::collect_iterable(sv)
                .into_iter()
                .map(|x| pyc_rt::heap::as_i64(x).unwrap_or(0) as isize)
                .collect();
            let prod: usize = dims.iter().map(|&d| d.max(0) as usize).product();
            if prod * new_itemsize != v_cast.len {
                return pyc_rt::heap::raise_msg(
                    "TypeError",
                    "memoryview: product(shape) * itemsize != buffer size",
                );
            }
            dims
        } else {
            vec![(v_cast.len / new_itemsize) as isize]
        };
        let mut new_strides = vec![new_itemsize as isize; new_shape.len()];
        for i in (0..new_shape.len().saturating_sub(1)).rev() {
            new_strides[i] = new_strides[i + 1] * new_shape[i + 1].max(1);
        }
        let bytes_copy = if v_cast.ptr != 0 {
            Vec::new()
        } else {
            read_view_bytes(&v_cast)
        };
        make_memoryview_from_view(
            PyBufferView {
                ptr: v_cast.ptr,
                len: v_cast.len,
                itemsize: new_itemsize,
                ndim: new_shape.len(),
                format: new_fmt,
                shape: new_shape,
                strides: new_strides,
                suboffsets: Vec::new(),
                readonly: v_cast.readonly,
                bytes_copy,
            },
            ow_cast.0,
        )
    });

    let r_rel = Arc::clone(&released);
    let release_fn = make_fn("release", move |_, _| {
        if let Ok(mut g) = r_rel.lock() {
            *g = true;
        }
        PyVal::NONE
    });
    let r_exit = Arc::clone(&released);
    let exit_fn = make_fn("__exit__", move |_, _| {
        if let Ok(mut g) = r_exit.lock() {
            *g = true;
        }
        PyVal::FALSE
    });

    let shape_tup = with_rt_mut(|rt| {
        let xs: Vec<PyVal> = view_arc
            .shape
            .iter()
            .map(|&s| rt.make_int(s as i64))
            .collect();
        rt.alloc(PycObj::Tuple(xs))
    });
    let strides_tup = with_rt_mut(|rt| {
        let xs: Vec<PyVal> = view_arc
            .strides
            .iter()
            .map(|&s| rt.make_int(s as i64))
            .collect();
        rt.alloc(PycObj::Tuple(xs))
    });
    let suboffsets_tup = with_rt_mut(|rt| {
        let xs: Vec<PyVal> = view_arc
            .suboffsets
            .iter()
            .map(|&s| rt.make_int(s as i64))
            .collect();
        rt.alloc(PycObj::Tuple(xs))
    });
    let c_contig = view_arc.suboffsets.is_empty()
        && is_c_contiguous(&view_arc.shape, &view_arc.strides, view_arc.itemsize);
    let f_contig = view_arc.suboffsets.is_empty()
        && is_f_contiguous(&view_arc.shape, &view_arc.strides, view_arc.itemsize);
    let fmt_s = pyc_rt::heap::make_str(view_arc.format.clone());
    let itemsize_v = pyc_rt::heap::make_int(view_arc.itemsize as i64);
    let nbytes_v = pyc_rt::heap::make_int(view_arc.len as i64);
    let ndim_v = pyc_rt::heap::make_int(view_arc.ndim as i64);
    let ro_v = PyVal::from_bool(view_arc.readonly);

    let v_dl = Arc::clone(&view_arc);
    let r_dl = Arc::clone(&released);
    let ow_dl = Arc::clone(&owner_arc);
    let dlpack_fn = make_fn("__dlpack__", move |_, _| {
        if r_dl.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        if v_dl.ptr == 0 || !v_dl.suboffsets.is_empty() || v_dl.itemsize == 0 {
            return pyc_rt::heap::raise_msg(
                "BufferError",
                "memoryview.__dlpack__ requires a direct contiguous or strided CPU pointer",
            );
        }
        let Some(dtype) = pyc_rt::dlpack::NdDtype::from_format(&v_dl.format, v_dl.itemsize) else {
            return pyc_rt::heap::raise_msg(
                "BufferError",
                format!("unsupported DLPack format {:?}", v_dl.format),
            );
        };
        let itemsize = v_dl.itemsize as isize;
        let strides_elems: Option<Vec<isize>> = v_dl
            .strides
            .iter()
            .map(|&s| (s % itemsize == 0).then_some(s / itemsize))
            .collect();
        let Some(strides_elems) = strides_elems else {
            return pyc_rt::heap::raise_msg(
                "BufferError",
                "memoryview strides are not multiples of itemsize",
            );
        };
        let nd_view = pyc_rt::dlpack::NdBufferView {
            ptr: v_dl.ptr,
            dtype,
            shape: v_dl.shape.iter().map(|&d| d.max(0) as usize).collect(),
            strides_elems,
            readonly: v_dl.readonly,
            _dlpack_guard: None,
            _owned_backing: None,
        };
        pyc_rt::dlpack::export_nd_view_as_dlpack(&nd_view, ow_dl.0)
    });

    let dlpack_dev_fn = make_fn("__dlpack_device__", move |_, _| {
        with_rt_mut(|rt| {
            let d = rt.make_int(i64::from(pyc_rt::dlpack::K_DL_CPU));
            let id = rt.make_int(0);
            rt.alloc(PycObj::Tuple(vec![d, id]))
        })
    });

    let self_holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sh_enter = Arc::clone(&self_holder);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sh_enter.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let mv_obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "memoryview".to_owned(),
            attrs: vec![
                ("format".to_owned(), fmt_s),
                ("itemsize".to_owned(), itemsize_v),
                ("nbytes".to_owned(), nbytes_v),
                ("ndim".to_owned(), ndim_v),
                ("shape".to_owned(), shape_tup),
                ("strides".to_owned(), strides_tup),
                ("suboffsets".to_owned(), suboffsets_tup),
                ("readonly".to_owned(), ro_v),
                ("c_contiguous".to_owned(), PyVal::from_bool(c_contig)),
                ("f_contiguous".to_owned(), PyVal::from_bool(f_contig)),
                (
                    "contiguous".to_owned(),
                    PyVal::from_bool(c_contig || f_contig),
                ),
                ("tobytes".to_owned(), tobytes_fn),
                ("hex".to_owned(), hex_fn),
                ("tolist".to_owned(), tolist_fn),
                ("cast".to_owned(), cast_fn),
                ("release".to_owned(), release_fn),
                ("__dlpack__".to_owned(), dlpack_fn),
                ("__dlpack_device__".to_owned(), dlpack_dev_fn),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
                ("__len__".to_owned(), len_fn),
                ("__getitem__".to_owned(), getitem_fn),
                ("__setitem__".to_owned(), setitem_fn),
            ],
            payload: NativePayload(view_arc),
        })
    });
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(mv_obj);
    }
    mv_obj
}

fn memoryview_ctor(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    let Some(&obj) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "memoryview() missing argument 'obj'");
    };
    let Some(view) = acquire_buffer_view(obj) else {
        return with_rt_mut(|rt| {
            rt.raise_msg("TypeError", "memoryview: a bytes-like object is required")
        });
    };
    make_memoryview_from_view(view, Some(obj))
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
