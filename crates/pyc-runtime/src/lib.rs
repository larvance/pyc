//! Unified Static Runtime Archive (`libpyc_runtime.a`).
//!
//! Combines `pyc-rt` (core NaN-boxed runtime), `pyc-stdlib` (core standard library), and
//! `pyc-jit` (embedded Cranelift JIT for `eval`/`exec`/dynamic `.py` import) into a SINGLE
//! Rust `staticlib` archive with zero duplicate `std` symbols.

#![allow(unsafe_code)]

pub use pyc_capi::{
    pyc_Py_DecRef, pyc_Py_False, pyc_Py_IncRef, pyc_Py_None, pyc_Py_True, pyc_PyBool_FromLong,
    pyc_PyBuffer_FillInfo, pyc_PyBuffer_Release, pyc_PyBytes_AsStringAndSize,
    pyc_PyBytes_FromStringAndSize, pyc_PyDict_GetItemString, pyc_PyDict_New,
    pyc_PyDict_SetItemString, pyc_PyDict_Size, pyc_PyErr_Clear, pyc_PyErr_Occurred,
    pyc_PyErr_SetString, pyc_PyExc_Exception, pyc_PyExc_IndexError, pyc_PyExc_KeyError,
    pyc_PyExc_RuntimeError, pyc_PyExc_TypeError, pyc_PyExc_ValueError,
    pyc_PyExc_ZeroDivisionError, pyc_PyFloat_AsDouble, pyc_PyFloat_FromDouble,
    pyc_PyList_Append, pyc_PyList_GetItem, pyc_PyList_New, pyc_PyList_SetItem, pyc_PyList_Size,
    pyc_PyLong_AsLong, pyc_PyLong_AsLongLong, pyc_PyLong_FromLong, pyc_PyLong_FromLongLong,
    pyc_PyModule_AddIntConstant, pyc_PyModule_AddObject, pyc_PyModule_AddStringConstant,
    pyc_PyModule_Create2, pyc_PyObject_Call, pyc_PyObject_Free, pyc_PyObject_GetAttrString,
    pyc_PyObject_GetBuffer, pyc_PyObject_Length, pyc_PyObject_Repr, pyc_PyObject_SetAttrString,
    pyc_PyObject_Str, pyc_PyTuple_GetItem, pyc_PyTuple_New, pyc_PyTuple_SetItem,
    pyc_PyTuple_Size, pyc_PyType_GenericAlloc, pyc_PyType_Ready, pyc_PyUnicode_AsUTF8,
    pyc_PyUnicode_AsUTF8AndSize, pyc_PyUnicode_FromString, pyc_PyUnicode_FromStringAndSize,
};

/// Initializes all extended runtime subsystems (`pyc-stdlib`, `pyc-jit`, Phase 11 `pyc-capi`, Phase 10 `pyc-capi-bridge`).
/// Called immediately after `pyc_rt_init()` in every AOT-compiled `main()`.
#[unsafe(no_mangle)]
pub extern "C" fn pyc_runtime_init() {
    pyc_rt::heap::init_runtime();
    pyc_stdlib::init_stdlib();
    pyc_jit::init_jit();
    pyc_capi::init_native_capi();
    pyc_capi_bridge::init_capi_bridge();
}
