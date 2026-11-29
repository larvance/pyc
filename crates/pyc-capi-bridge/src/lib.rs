//! Phase 10 Tier-1 Instant Full C-API Bridge (`pyc-capi-bridge` — "It Just Works" Milestone).
//!
//! Lazily loads `libpython3.14.so.1.0` via `dlopen(..., RTLD_LAZY | RTLD_GLOBAL)` ONLY when a
//! CPython C-extension `.so` is imported, providing:
//! - Identity-preserving `PyVal <-> PyObject*` foreign object proxies (`ForeignPyObj`),
//! - Full dunder delegation (attributes, calls, arithmetic, comparisons, indexing, iteration, context managers),
//! - Bidirectional callbacks (`pyc` functions callable from CPython C extensions via `PyCFunction`),
//! - Full Buffer Protocol (`Py_buffer` / `memoryview`) with `shape`, `strides`, `format`, `tobytes()`, `tolist()`,
//! - Bidirectional exception translation and thread-safe GIL marshaling.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_longlong, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::fmt;
use pyc_rt::heap::{
    NativeFnWrapper, NativePayload, PyObject as PycObj, inc_ref, with_rt, with_rt_mut,
};
use pyc_rt::hooks::{
    PyBufferView, acquire_buffer_view, register_buffer_hook, register_ext_import_hook,
    register_memoryview_hook,
};
use pyc_rt::ops;
use pyc_rt::val::PyVal;
use rustc_hash::FxHashMap;

const RTLD_LAZY: c_int = 1;
const RTLD_GLOBAL: c_int = 0x100;
const METH_VARARGS: c_int = 0x0001;
const METH_KEYWORDS: c_int = 0x0002;
const PYBUF_FULL_RO: c_int = 0x001c;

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
    type_long: *mut CPythonObject,
    type_bool: *mut CPythonObject,
    type_float: *mut CPythonObject,
    type_unicode: *mut CPythonObject,
    type_bytes: *mut CPythonObject,
    type_list: *mut CPythonObject,
    type_tuple: *mut CPythonObject,
    type_dict: *mut CPythonObject,
    exc_runtime_error: *mut *mut CPythonObject,
    exc_value_error: *mut *mut CPythonObject,
    exc_type_error: *mut *mut CPythonObject,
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
    getattr_str: unsafe extern "C" fn(*mut CPythonObject, *const c_char) -> *mut CPythonObject,
    setattr_str:
        unsafe extern "C" fn(*mut CPythonObject, *const c_char, *mut CPythonObject) -> c_int,
    call_obj: unsafe extern "C" fn(
        *mut CPythonObject,
        *mut CPythonObject,
        *mut CPythonObject,
    ) -> *mut CPythonObject,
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
}

unsafe impl Send for CPyApi {}
unsafe impl Sync for CPyApi {}

static CPY_API: OnceLock<Option<CPyApi>> = OnceLock::new();
static FOREIGN_IDENTITY: OnceLock<Mutex<FxHashMap<usize, PyVal>>> = OnceLock::new();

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
            let api = CPyApi {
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
                type_long: sym(c"PyLong_Type")?.cast(),
                type_bool: sym(c"PyBool_Type")?.cast(),
                type_float: sym(c"PyFloat_Type")?.cast(),
                type_unicode: sym(c"PyUnicode_Type")?.cast(),
                type_bytes: sym(c"PyBytes_Type")?.cast(),
                type_list: sym(c"PyList_Type")?.cast(),
                type_tuple: sym(c"PyTuple_Type")?.cast(),
                type_dict: sym(c"PyDict_Type")?.cast(),
                exc_runtime_error: sym(c"PyExc_RuntimeError")?.cast(),
                exc_value_error: sym(c"PyExc_ValueError")?.cast(),
                exc_type_error: sym(c"PyExc_TypeError")?.cast(),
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
            };
            // Initialize embedded CPython interpreter without installing signal handlers,
            // then release the main GIL so any `pyc` OS thread can use `PyGILState_Ensure` safely!
            (api.py_initialize_ex)(0);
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

/// Translates any active CPython exception into the matching `pyc-rt` exception!
unsafe fn translate_cpy_exception(api: &CPyApi) -> PyVal {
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
    unsafe {
        if !ptype.is_null() {
            (api.dec_ref)(ptype);
        }
        if !pvalue.is_null() {
            (api.dec_ref)(pvalue);
        }
        if !ptb.is_null() {
            (api.dec_ref)(ptb);
        }
        (api.err_clear)();
    }

    with_rt_mut(|rt| {
        if rt.exc_classes.contains_key(&exc_name) {
            rt.raise_msg(&exc_name, msg)
        } else {
            rt.raise_msg("RuntimeError", format!("{exc_name}: {msg}"))
        }
    })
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
        let ename = with_rt(|_rt| {
            exc.as_obj()
                .and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PycObj::Exception(e) => Some(e.type_name.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
                .unwrap_or_else(|| "RuntimeError".to_owned())
        });
        let emsg = fmt::py_str(exc);
        ops::clear_exc();
        let exc_cls = unsafe {
            match ename.as_str() {
                "ValueError" => *api.exc_value_error,
                "TypeError" => *api.exc_type_error,
                _ => *api.exc_runtime_error,
            }
        };
        let cmsg = CString::new(emsg).unwrap_or_default();
        unsafe { (api.err_set_string)(exc_cls, cmsg.as_ptr()) };
        return std::ptr::null_mut();
    }
    unsafe { pyval_to_cpy(api, res) }
}

/// Converts a `pyc` [`PyVal`] into a new owned CPython `*mut CPythonObject`.
unsafe fn pyval_to_cpy(api: &CPyApi, v: PyVal) -> *mut CPythonObject {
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
        let res = unsafe { (api.call_obj)(addr as *mut CPythonObject, tup, kw_ptr) };
        unsafe {
            (api.dec_ref)(tup);
            if !kw_ptr.is_null() {
                (api.dec_ref)(kw_ptr);
            }
        }
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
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
        let tup = unsafe { (api.tuple_new)(0) };
        let res = unsafe { (api.call_obj)(m, tup, std::ptr::null_mut()) };
        unsafe {
            (api.dec_ref)(tup);
            (api.dec_ref)(m);
        }
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let exit_fn = make_fn("__exit__", move |args, _| {
        let _gil = GilGuard::acquire(api);
        let m = unsafe { (api.getattr_str)(addr as *mut CPythonObject, c"__exit__".as_ptr()) };
        if m.is_null() {
            return unsafe { translate_cpy_exception(api) };
        }
        let tup = unsafe { (api.tuple_new)(3) };
        for i in 0..3 {
            let ca = args.get(i).map_or_else(
                || {
                    unsafe { (api.inc_ref)(api.py_none) };
                    api.py_none
                },
                |&v| unsafe { pyval_to_cpy(api, v) },
            );
            unsafe { (api.tuple_set)(tup, i as isize, ca) };
        }
        let res = unsafe { (api.call_obj)(m, tup, std::ptr::null_mut()) };
        unsafe {
            (api.dec_ref)(tup);
            (api.dec_ref)(m);
        }
        unsafe { cpy_to_pyval_owned(api, res) }
    });

    let attrs = vec![
        ("__call__".to_owned(), call_fn),
        ("__getattr__".to_owned(), getattr_fn),
        ("__setattr__".to_owned(), setattr_fn),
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
// Buffer Protocol (`Py_buffer` / `memoryview`)
// =========================================================================

fn acquire_foreign_buffer(obj: PyVal) -> Option<PyBufferView> {
    let addr = extract_foreign_ptr(obj)?;
    let api = load_cpy()?;
    let _gil = GilGuard::acquire(api);
    let ptr = addr as *mut CPythonObject;
    if unsafe { (api.check_buffer)(ptr) } == 0 {
        return None;
    }
    let mut buf = CPyBuffer::default();
    if unsafe { (api.get_buffer)(ptr, &mut buf, PYBUF_FULL_RO) } != 0 {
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
    let shape = if !buf.shape.is_null() && ndim > 0 {
        unsafe { std::slice::from_raw_parts(buf.shape, ndim) }.to_vec()
    } else {
        vec![(len / itemsize) as isize]
    };
    let strides = if !buf.strides.is_null() && ndim > 0 {
        unsafe { std::slice::from_raw_parts(buf.strides, ndim) }.to_vec()
    } else {
        vec![itemsize as isize]
    };
    let bytes_copy = if pyc_rt::hooks::buffer_copy_wanted() && !buf.buf.is_null() && len > 0 {
        unsafe { std::slice::from_raw_parts(buf.buf.cast::<u8>(), len) }.to_vec()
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
        ndim: ndim.max(1),
        format,
        shape,
        strides,
        readonly,
        bytes_copy,
    })
}

fn unpack_element(fmt_code: &str, slice: &[u8]) -> PyVal {
    let code = fmt_code.trim_start_matches(['@', '=', '<', '>', '!']);
    match code {
        "b" => pyc_rt::heap::make_int(i64::from(slice.first().copied().unwrap_or(0) as i8)),
        "B" => pyc_rt::heap::make_int(i64::from(slice.first().copied().unwrap_or(0))),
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
        "l" | "q" => {
            let a: [u8; 8] = slice
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 8]);
            pyc_rt::heap::make_int(i64::from_ne_bytes(a))
        }
        "L" | "Q" => {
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

fn memoryview_ctor(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    let Some(&obj) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "memoryview() missing argument 'obj'");
    };
    let Some(view) = acquire_buffer_view(obj) else {
        return with_rt_mut(|rt| {
            rt.raise_msg("TypeError", "memoryview: a bytes-like object is required")
        });
    };
    let view_arc = Arc::new(view);

    let v1 = Arc::clone(&view_arc);
    let tobytes_fn = make_fn("tobytes", move |_, _| {
        let bs = v1.bytes_copy.clone();
        pyc_rt::heap::alloc(PycObj::Bytes(bs))
    });

    let v2 = Arc::clone(&view_arc);
    let tolist_fn = make_fn("tolist", move |_, _| {
        let count = v2.len.checked_div(v2.itemsize).unwrap_or(0);
        let mut out = Vec::with_capacity(count);
        if v2.ptr != 0 {
            let live = unsafe { std::slice::from_raw_parts(v2.ptr as *const u8, v2.len) };
            for i in 0..count {
                let off = i * v2.itemsize;
                out.push(unpack_element(&v2.format, &live[off..off + v2.itemsize]));
            }
        } else {
            for i in 0..count {
                let off = i * v2.itemsize;
                out.push(unpack_element(
                    &v2.format,
                    &v2.bytes_copy[off..off + v2.itemsize],
                ));
            }
        }
        pyc_rt::heap::make_list(out)
    });

    let v3 = Arc::clone(&view_arc);
    let len_fn = make_fn("__len__", move |_, _| {
        let n = v3.shape.first().copied().unwrap_or(0) as i64;
        pyc_rt::heap::make_int(n)
    });

    let v4 = Arc::clone(&view_arc);
    let getitem_fn = make_fn("__getitem__", move |ga, _| {
        let Some(mut idx) = ga.first().and_then(|&x| pyc_rt::heap::as_i64(x)) else {
            return pyc_rt::heap::raise_msg("TypeError", "memoryview indices must be integers");
        };
        let count = (v4.len / v4.itemsize.max(1)) as i64;
        if idx < 0 {
            idx += count;
        }
        if idx < 0 || idx >= count {
            return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
        }
        let off = (idx as usize) * v4.itemsize;
        if v4.ptr != 0 {
            let live = unsafe { std::slice::from_raw_parts(v4.ptr as *const u8, v4.len) };
            unpack_element(&v4.format, &live[off..off + v4.itemsize])
        } else {
            unpack_element(&v4.format, &v4.bytes_copy[off..off + v4.itemsize])
        }
    });

    let v5 = Arc::clone(&view_arc);
    let setitem_fn = make_fn("__setitem__", move |sa, _| {
        if v5.readonly || v5.ptr == 0 {
            return with_rt_mut(|rt| rt.raise_msg("TypeError", "cannot modify read-only memory"));
        }
        if sa.len() < 2 {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview assignment requires key and value",
            );
        }
        let Some(mut idx) = pyc_rt::heap::as_i64(sa[0]) else {
            return pyc_rt::heap::raise_msg("TypeError", "memoryview indices must be integers");
        };
        let count = (v5.len / v5.itemsize.max(1)) as i64;
        if idx < 0 {
            idx += count;
        }
        if idx < 0 || idx >= count {
            return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
        }
        let off = (idx as usize) * v5.itemsize;
        let live = unsafe { std::slice::from_raw_parts_mut(v5.ptr as *mut u8, v5.len) };
        match v5.format.as_str() {
            "d" if v5.itemsize == 8 => {
                if let Some(f) = pyc_rt::heap::as_f64(sa[1]) {
                    live[off..off + 8].copy_from_slice(&f.to_ne_bytes());
                }
            }
            "q" | "l" if v5.itemsize == 8 => {
                if let Some(i) = pyc_rt::heap::as_i64(sa[1]) {
                    live[off..off + 8].copy_from_slice(&i.to_ne_bytes());
                }
            }
            "i" if v5.itemsize == 4 => {
                if let Some(i) = pyc_rt::heap::as_i64(sa[1]) {
                    live[off..off + 4].copy_from_slice(&(i as i32).to_ne_bytes());
                }
            }
            "B" if v5.itemsize == 1 => {
                if let Some(i) = pyc_rt::heap::as_i64(sa[1]) {
                    live[off] = i as u8;
                }
            }
            _ => {}
        }
        PyVal::NONE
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
    let fmt_s = pyc_rt::heap::make_str(view_arc.format.clone());
    let itemsize_v = pyc_rt::heap::make_int(view_arc.itemsize as i64);
    let nbytes_v = pyc_rt::heap::make_int(view_arc.len as i64);
    let ndim_v = pyc_rt::heap::make_int(view_arc.ndim as i64);
    let ro_v = PyVal::from_bool(view_arc.readonly);

    with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "memoryview".to_owned(),
            attrs: vec![
                ("format".to_owned(), fmt_s),
                ("itemsize".to_owned(), itemsize_v),
                ("nbytes".to_owned(), nbytes_v),
                ("ndim".to_owned(), ndim_v),
                ("shape".to_owned(), shape_tup),
                ("strides".to_owned(), strides_tup),
                ("readonly".to_owned(), ro_v),
                ("tobytes".to_owned(), tobytes_fn),
                ("tolist".to_owned(), tolist_fn),
                ("__len__".to_owned(), len_fn),
                ("__getitem__".to_owned(), getitem_fn),
                ("__setitem__".to_owned(), setitem_fn),
            ],
            payload: NativePayload(view_arc),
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
                (pyc_rt::arena::with_obj(sid, |__o| match __o {
                    PycObj::Module { attrs, .. } => attrs.get("path"),
                    _ => None,
                }))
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
                        (pyc_rt::arena::with_obj(id, |__o| match __o {
                            PycObj::Str(s) => Some(s.to_owned_string()),
                            _ => None,
                        }))
                        .flatten()
                    })
                })
                .collect();
        }
        rt.sys_path.clone()
    });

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

/// Registers the Phase 10 Tier-1 C-API Bridge (`ext` importer, `Py_buffer`, and `memoryview`).
pub fn init_capi_bridge() {
    register_ext_import_hook(cpython_ext_import_hook);
    register_buffer_hook(acquire_foreign_buffer);
    register_memoryview_hook(memoryview_ctor);
}
