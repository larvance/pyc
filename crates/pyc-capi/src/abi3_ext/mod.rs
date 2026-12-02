//! Phase 36 Clean-Room `abi3` (PEP 384), Multi-Phase Init (PEP 489), PEP 590 Vectorcall,
//! `PyCapsule`, `PyWeakref`, `PyStructSequence`, Protocol APIs, and `PyEval_SaveThread` / `PyMem_*`.
//!
//! All symbols live under the zero-collision `pyc_Py*` namespace so clean-room `abi3` extensions
//! execute with ZERO `libpython` dependency alongside Phase 10 bridged `.so` extensions.

#![allow(unsafe_code, clippy::missing_safety_doc)]

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_long, c_ulong, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::arena::BlockingScope;
use pyc_rt::fmt;
use pyc_rt::heap::{NativePayload, PyObject as PycObj, dec_ref, inc_ref, with_rt, with_rt_mut};
use pyc_rt::hooks::{PyBufferView, call_memoryview};
use pyc_rt::ops;
use pyc_rt::val::PyVal;
use rustc_hash::FxHashMap;

use crate::{
    BinaryFunc, Destructor, GetBufferProc, InitProc, LenFunc, METH_KEYWORDS, NewFunc,
    ObjObjArgProc, PycBufferProcs, PycMappingMethods, PycMethodDef, PycModuleDef, PycNumberMethods,
    PycPyObject, PycPyTypeObject, PycPyVarObject, PycSequenceMethods, ReleaseBufferProc, ReprFunc,
    SsizeArgFunc, UnaryFunc, box_pyval, make_borrowed, make_fn, make_immortal_exc,
    ptr_to_pyval_borrowed, ptr_to_pyval_owned, pyc_Py_DecRef, pyc_Py_IncRef, pyc_Py_None,
    pyc_PyModule_Create2, pyc_PyObject_Free, pyc_PyType_GenericAlloc, pyc_PyType_Ready,
    register_custom_type_ptr, with_capi_frame, wrap_custom_type,
};

mod capsule_weakref;
mod misc_api;
mod protocols;

#[allow(unused_imports)]
pub(crate) use capsule_weakref::consume_capi_dlpack_capsule;
#[allow(unused_imports)]
use capsule_weakref::*;
#[allow(unused_imports)]
pub use capsule_weakref::{
    CapsuleDestructor, pyc_PyCapsule_CheckExact, pyc_PyCapsule_GetContext, pyc_PyCapsule_GetName,
    pyc_PyCapsule_GetPointer, pyc_PyCapsule_IsValid, pyc_PyCapsule_New, pyc_PyCapsule_SetContext,
    pyc_PyCapsule_SetName, pyc_PyCapsule_SetPointer, pyc_PyWeakref_GetObject, pyc_PyWeakref_GetRef,
    pyc_PyWeakref_NewRef,
};
#[allow(unused_imports)]
use misc_api::*;
#[allow(unused_imports)]
pub use misc_api::{
    pyc_Py_NotImplemented, pyc_PyDict_DelItemString, pyc_PyDict_GetItem, pyc_PyDict_SetItem,
    pyc_PyErr_ExceptionMatches, pyc_PyErr_NewException, pyc_PyErr_NoMemory, pyc_PyErr_SetObject,
    pyc_PyEval_RestoreThread, pyc_PyEval_SaveThread, pyc_PyExc_AttributeError,
    pyc_PyExc_BufferError, pyc_PyExc_MemoryError, pyc_PyExc_NotImplementedError, pyc_PyExc_OSError,
    pyc_PyExc_OverflowError, pyc_PyExc_StopIteration, pyc_PyFloat_FromDouble_checked,
    pyc_PyMem_Calloc, pyc_PyMem_Free, pyc_PyMem_Malloc, pyc_PyMem_Realloc, pyc_PyObject_DelItem,
    pyc_PyObject_GetItem, pyc_PyObject_HasAttrString, pyc_PyObject_Hash, pyc_PyObject_IsInstance,
    pyc_PyObject_IsTrue, pyc_PyObject_RichCompareBool, pyc_PyObject_SetItem, pyc_PySet_Add,
    pyc_PySet_Contains, pyc_PySet_New, pyc_PySet_Size,
};
#[allow(unused_imports)]
use protocols::*;
#[allow(unused_imports)]
pub use protocols::{
    PycStructSequenceDesc, PycStructSequenceField, pyc_PyByteArray_AsString,
    pyc_PyByteArray_FromStringAndSize, pyc_PyByteArray_Resize, pyc_PyByteArray_Size,
    pyc_PyBytes_AsString, pyc_PyBytes_FromString, pyc_PyBytes_Size, pyc_PyIter_Next,
    pyc_PyMapping_Check, pyc_PyMapping_GetItemString, pyc_PyMapping_HasKeyString,
    pyc_PyMapping_Items, pyc_PyMapping_Keys, pyc_PyMapping_SetItemString, pyc_PyMapping_Size,
    pyc_PyMapping_Values, pyc_PyMemoryView_FromMemory, pyc_PyMemoryView_FromObject,
    pyc_PyNumber_Absolute, pyc_PyNumber_Add, pyc_PyNumber_Float, pyc_PyNumber_FloorDivide,
    pyc_PyNumber_Index, pyc_PyNumber_Long, pyc_PyNumber_Multiply, pyc_PyNumber_Negative,
    pyc_PyNumber_Positive, pyc_PyNumber_Power, pyc_PyNumber_Remainder, pyc_PyNumber_Subtract,
    pyc_PyNumber_TrueDivide, pyc_PyObject_GetIter, pyc_PySequence_Check, pyc_PySequence_Concat,
    pyc_PySequence_Contains, pyc_PySequence_Fast, pyc_PySequence_GetItem, pyc_PySequence_List,
    pyc_PySequence_Size, pyc_PySequence_Tuple, pyc_PyStructSequence_GetItem,
    pyc_PyStructSequence_New, pyc_PyStructSequence_NewType, pyc_PyStructSequence_SetItem,
    pyc_PyUnicode_AsUTF8String, pyc_PyUnicode_CompareWithASCIIString, pyc_PyUnicode_Concat,
    pyc_PyUnicode_GetLength, pyc_PyUnicode_Join,
};

unsafe extern "C" {
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn malloc(size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

// =========================================================================
// PEP 489 Multi-Phase Module Initialization & Per-Module State
// =========================================================================

pub const PY_MOD_CREATE: c_int = 1;
pub const PY_MOD_EXEC: c_int = 2;
pub const PY_MOD_MULTIPLE_INTERPRETERS: c_int = 3;
pub const PY_MOD_GIL: c_int = 4;

#[derive(Debug)]
#[repr(C)]
pub struct PycModuleDefSlot {
    pub slot: c_int,
    pub value: *mut c_void,
}

type ModCreateFn = unsafe extern "C" fn(*mut PycPyObject, *mut PycModuleDef) -> *mut PycPyObject;
type ModExecFn = unsafe extern "C" fn(*mut PycPyObject) -> c_int;

struct ModuleMeta {
    def_addr: usize,
    state_ptr: usize,
    name: String,
}

fn module_meta_table() -> &'static Mutex<FxHashMap<u64, ModuleMeta>> {
    static TBL: OnceLock<Mutex<FxHashMap<u64, ModuleMeta>>> = OnceLock::new();
    TBL.get_or_init(|| Mutex::new(FxHashMap::default()))
}

fn pending_multiphase_defs() -> &'static Mutex<FxHashMap<usize, usize>> {
    static TBL: OnceLock<Mutex<FxHashMap<usize, usize>>> = OnceLock::new();
    TBL.get_or_init(|| Mutex::new(FxHashMap::default()))
}

pub(crate) fn register_module_meta(mod_val: PyVal, def: *mut PycModuleDef, name: String) {
    let m_size = if def.is_null() {
        0
    } else {
        unsafe { (*def).m_size.max(0) as usize }
    };
    let state_ptr = if m_size > 0 {
        unsafe { calloc(1, m_size) as usize }
    } else {
        0
    };
    if let Ok(mut g) = module_meta_table().lock() {
        g.insert(
            mod_val.to_bits(),
            ModuleMeta {
                def_addr: def as usize,
                state_ptr,
                name,
            },
        );
    }
}

/// Checks if a pointer returned from `PyInit_<mod>` is a PEP 489 `PyModuleDef_Init` marker;
/// if so, executes `Py_mod_create` and all `Py_mod_exec` slots and returns the initialized module.
pub(crate) fn try_exec_multiphase_marker(marker: *mut PycPyObject) -> Option<PyVal> {
    let def_addr = pending_multiphase_defs()
        .lock()
        .ok()
        .and_then(|g| g.get(&(marker as usize)).copied())?;
    let def = def_addr as *mut PycModuleDef;
    if def.is_null() {
        return None;
    }

    let mut create_fn: Option<ModCreateFn> = None;
    let mut exec_fns: Vec<ModExecFn> = Vec::new();
    let mut sp = unsafe { (*def).m_slots };
    while !sp.is_null() && unsafe { (*sp).slot } != 0 {
        let slot_id = unsafe { (*sp).slot };
        let val = unsafe { (*sp).value };
        match slot_id {
            PY_MOD_CREATE if !val.is_null() => {
                create_fn = Some(unsafe { std::mem::transmute::<*mut c_void, ModCreateFn>(val) });
            }
            PY_MOD_EXEC if !val.is_null() => {
                exec_fns.push(unsafe { std::mem::transmute::<*mut c_void, ModExecFn>(val) });
            }
            _ => {}
        }
        sp = unsafe { sp.add(1) };
    }

    let mod_ptr = with_capi_frame(|| {
        if let Some(cfn) = create_fn {
            let spec_ptr = pyc_Py_None();
            unsafe { cfn(spec_ptr, def) }
        } else {
            unsafe { pyc_PyModule_Create2(def, 1013) }
        }
    });
    if mod_ptr.is_null() {
        return None;
    }

    for efn in exec_fns {
        let rc = with_capi_frame(|| unsafe { efn(mod_ptr) });
        if rc < 0 {
            unsafe { pyc_Py_DecRef(mod_ptr) };
            return None;
        }
    }
    Some(unsafe { ptr_to_pyval_owned(mod_ptr) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModuleDef_Init(def: *mut PycModuleDef) -> *mut PycPyObject {
    if def.is_null() {
        return std::ptr::null_mut();
    }
    let marker = def.cast::<PycPyObject>();
    if let Ok(mut g) = pending_multiphase_defs().lock() {
        g.insert(marker as usize, def as usize);
    }
    marker
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_GetState(m: *mut PycPyObject) -> *mut c_void {
    let mv = unsafe { ptr_to_pyval_borrowed(m) };
    module_meta_table()
        .lock()
        .ok()
        .and_then(|g| {
            g.get(&mv.to_bits())
                .map(|meta| meta.state_ptr as *mut c_void)
        })
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_GetDef(m: *mut PycPyObject) -> *mut PycModuleDef {
    let mv = unsafe { ptr_to_pyval_borrowed(m) };
    module_meta_table()
        .lock()
        .ok()
        .and_then(|g| {
            g.get(&mv.to_bits())
                .map(|meta| meta.def_addr as *mut PycModuleDef)
        })
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_GetName(m: *mut PycPyObject) -> *const c_char {
    let mv = unsafe { ptr_to_pyval_borrowed(m) };
    let name = module_meta_table()
        .lock()
        .ok()
        .and_then(|g| g.get(&mv.to_bits()).map(|meta| meta.name.clone()))
        .unwrap_or_default();
    let cs = CString::new(name).unwrap_or_default();
    static NAME_POOL: OnceLock<Mutex<Vec<CString>>> = OnceLock::new();
    let pool = NAME_POOL.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut g) = pool.lock() {
        g.push(cs);
        return g.last().map_or(std::ptr::null(), |c| c.as_ptr());
    }
    std::ptr::null()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_AddObjectRef(
    m: *mut PycPyObject,
    name: *const c_char,
    val: *mut PycPyObject,
) -> c_int {
    if m.is_null() || name.is_null() || val.is_null() {
        return -1;
    }
    // Unlike `PyModule_AddObject`, `AddObjectRef` does NOT steal the caller's reference.
    unsafe { pyc_Py_IncRef(val) };
    unsafe { crate::pyc_PyModule_AddObject(m, name, val) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_AddType(
    m: *mut PycPyObject,
    ty: *mut PycPyTypeObject,
) -> c_int {
    if m.is_null() || ty.is_null() {
        return -1;
    }
    if unsafe { pyc_PyType_Ready(ty) } < 0 {
        return -1;
    }
    let full_name = if unsafe { (*ty).tp_name.is_null() } {
        "CType".to_owned()
    } else {
        unsafe { CStr::from_ptr((*ty).tp_name) }
            .to_string_lossy()
            .into_owned()
    };
    let short_name = full_name.rsplit('.').next().unwrap_or(&full_name);
    let Ok(cs) = CString::new(short_name) else {
        return -1;
    };
    unsafe { pyc_PyModule_AddObjectRef(m, cs.as_ptr(), ty.cast()) }
}

// =========================================================================
// PEP 384 Dynamic Heap Types (`PyType_FromSpec` / `PyType_FromSpecWithBases`)
// + `PyGetSetDef` & `PyMemberDef`
// =========================================================================

pub type GetterFunc = unsafe extern "C" fn(*mut PycPyObject, *mut c_void) -> *mut PycPyObject;
pub type SetterFunc =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyObject, *mut c_void) -> c_int;
pub type TernaryFunc =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyObject, *mut PycPyObject) -> *mut PycPyObject;
pub type RichCmpFunc =
    unsafe extern "C" fn(*mut PycPyObject, *mut PycPyObject, c_int) -> *mut PycPyObject;
pub type HashFunc = unsafe extern "C" fn(*mut PycPyObject) -> isize;
pub type VectorcallCFunc =
    unsafe extern "C" fn(*mut PycPyObject, *const *mut PycPyObject, isize) -> *mut PycPyObject;
pub type VectorcallKwCFunc = unsafe extern "C" fn(
    *mut PycPyObject,
    *const *mut PycPyObject,
    isize,
    *mut PycPyObject,
) -> *mut PycPyObject;

#[derive(Debug)]
#[repr(C)]
pub struct PycGetSetDef {
    pub name: *const c_char,
    pub get: Option<GetterFunc>,
    pub set: Option<SetterFunc>,
    pub doc: *const c_char,
    pub closure: *mut c_void,
}

pub const T_SHORT: c_int = 0;
pub const T_INT: c_int = 1;
pub const T_LONG: c_int = 2;
pub const T_FLOAT: c_int = 3;
pub const T_DOUBLE: c_int = 4;
pub const T_STRING: c_int = 5;
pub const T_OBJECT: c_int = 6;
pub const T_CHAR: c_int = 7;
pub const T_BYTE: c_int = 8;
pub const T_UBYTE: c_int = 9;
pub const T_USHORT: c_int = 10;
pub const T_UINT: c_int = 11;
pub const T_ULONG: c_int = 12;
pub const T_BOOL: c_int = 14;
pub const T_OBJECT_EX: c_int = 16;
pub const T_LONGLONG: c_int = 17;
pub const T_ULONGLONG: c_int = 18;
pub const T_PYSSIZET: c_int = 19;
pub const READONLY: c_int = 1;

#[derive(Debug)]
#[repr(C)]
pub struct PycMemberDef {
    pub name: *const c_char,
    pub kind: c_int,
    pub offset: isize,
    pub flags: c_int,
    pub doc: *const c_char,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycTypeSlot {
    pub slot: c_int,
    pub pfunc: *mut c_void,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycTypeSpec {
    pub name: *const c_char,
    pub basicsize: c_int,
    pub itemsize: c_int,
    pub flags: u32,
    pub slots: *mut PycTypeSlot,
}

// Standard PEP 384 `Py_tp_*` / `Py_nb_*` / `Py_sq_*` / `Py_mp_*` / `Py_bf_*` slot IDs
const PY_BF_GETBUFFER: c_int = 1;
const PY_BF_RELEASEBUFFER: c_int = 2;
const PY_MP_ASS_SUBSCRIPT: c_int = 3;
const PY_MP_LENGTH: c_int = 4;
const PY_MP_SUBSCRIPT: c_int = 5;
const PY_NB_ADD: c_int = 7;
const PY_NB_FLOOR_DIVIDE: c_int = 12;
const PY_NB_MULTIPLY: c_int = 24;
const PY_NB_NEGATIVE: c_int = 25;
const PY_NB_POSITIVE: c_int = 27;
const PY_NB_REMAINDER: c_int = 29;
const PY_NB_SUBTRACT: c_int = 31;
const PY_NB_TRUE_DIVIDE: c_int = 32;
const PY_SQ_ITEM: c_int = 44;
const PY_SQ_LENGTH: c_int = 45;
const PY_TP_CALL: c_int = 50;
const PY_TP_DEALLOC: c_int = 52;
const PY_TP_DOC: c_int = 56;
const PY_TP_HASH: c_int = 59;
const PY_TP_INIT: c_int = 60;
const PY_TP_ITER: c_int = 62;
const PY_TP_ITERNEXT: c_int = 63;
const PY_TP_METHODS: c_int = 64;
const PY_TP_NEW: c_int = 65;
const PY_TP_REPR: c_int = 66;
const PY_TP_RICHCOMPARE: c_int = 67;
const PY_TP_STR: c_int = 70;
const PY_TP_MEMBERS: c_int = 72;
const PY_TP_GETSET: c_int = 73;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyType_FromSpecWithBases(
    spec: *mut PycTypeSpec,
    _bases: *mut PycPyObject,
) -> *mut PycPyObject {
    if spec.is_null() {
        return std::ptr::null_mut();
    }
    let name_dup = if unsafe { (*spec).name.is_null() } {
        CString::new("HeapType").unwrap_or_default()
    } else {
        unsafe { CStr::from_ptr((*spec).name) }.to_owned()
    };
    let name_ptr = name_dup.into_raw();

    let num = Box::into_raw(Box::new(PycNumberMethods {
        nb_add: None,
        nb_subtract: None,
        nb_multiply: None,
        nb_remainder: None,
        nb_negative: None,
        nb_positive: None,
        nb_true_divide: None,
        nb_floor_divide: None,
    }));
    let seq = Box::into_raw(Box::new(PycSequenceMethods {
        sq_length: None,
        sq_item: None,
    }));
    let map = Box::into_raw(Box::new(PycMappingMethods {
        mp_length: None,
        mp_subscript: None,
        mp_ass_subscript: None,
    }));
    let buf = Box::into_raw(Box::new(PycBufferProcs {
        bf_getbuffer: None,
        bf_releasebuffer: None,
    }));
    let mut has_num = false;
    let mut has_seq = false;
    let mut has_map = false;
    let mut has_buf = false;

    let ty = Box::into_raw(Box::new(PycPyTypeObject {
        ob_base: PycPyVarObject {
            ob_base: PycPyObject {
                ob_refcnt: 1,
                ob_type: std::ptr::null_mut(),
            },
            ob_size: 0,
        },
        tp_name: name_ptr,
        tp_basicsize: unsafe { (*spec).basicsize as isize },
        tp_itemsize: unsafe { (*spec).itemsize as isize },
        tp_dealloc: None,
        tp_repr: None,
        tp_as_number: std::ptr::null_mut(),
        tp_as_sequence: std::ptr::null_mut(),
        tp_as_mapping: std::ptr::null_mut(),
        tp_str: None,
        tp_as_buffer: std::ptr::null_mut(),
        tp_flags: unsafe { c_ulong::from((*spec).flags) },
        tp_doc: std::ptr::null(),
        tp_methods: std::ptr::null_mut(),
        tp_init: None,
        tp_alloc: Some(pyc_PyType_GenericAlloc),
        tp_new: None,
        tp_free: Some(pyc_PyObject_Free),
        tp_members: std::ptr::null_mut(),
        tp_getset: std::ptr::null_mut(),
        tp_call: None,
        tp_iter: None,
        tp_iternext: None,
        tp_richcompare: None,
        tp_hash: None,
    }));

    let mut sp = unsafe { (*spec).slots };
    while !sp.is_null() && unsafe { (*sp).slot } != 0 {
        let sid = unsafe { (*sp).slot };
        let pf = unsafe { (*sp).pfunc };
        if !pf.is_null() {
            unsafe {
                match sid {
                    PY_TP_DOC => (*ty).tp_doc = pf.cast(),
                    PY_TP_DEALLOC => {
                        (*ty).tp_dealloc = Some(std::mem::transmute::<*mut c_void, Destructor>(pf))
                    }
                    PY_TP_REPR => {
                        (*ty).tp_repr = Some(std::mem::transmute::<*mut c_void, ReprFunc>(pf))
                    }
                    PY_TP_STR => {
                        (*ty).tp_str = Some(std::mem::transmute::<*mut c_void, ReprFunc>(pf))
                    }
                    PY_TP_METHODS => (*ty).tp_methods = pf.cast::<PycMethodDef>(),
                    PY_TP_MEMBERS => (*ty).tp_members = pf.cast::<PycMemberDef>(),
                    PY_TP_GETSET => (*ty).tp_getset = pf.cast::<PycGetSetDef>(),
                    PY_TP_INIT => {
                        (*ty).tp_init = Some(std::mem::transmute::<*mut c_void, InitProc>(pf))
                    }
                    PY_TP_NEW => {
                        (*ty).tp_new = Some(std::mem::transmute::<*mut c_void, NewFunc>(pf))
                    }
                    PY_TP_CALL => {
                        (*ty).tp_call = Some(std::mem::transmute::<*mut c_void, TernaryFunc>(pf))
                    }
                    PY_TP_ITER => {
                        (*ty).tp_iter = Some(std::mem::transmute::<*mut c_void, UnaryFunc>(pf))
                    }
                    PY_TP_ITERNEXT => {
                        (*ty).tp_iternext = Some(std::mem::transmute::<*mut c_void, UnaryFunc>(pf))
                    }
                    PY_TP_RICHCOMPARE => {
                        (*ty).tp_richcompare =
                            Some(std::mem::transmute::<*mut c_void, RichCmpFunc>(pf))
                    }
                    PY_TP_HASH => {
                        (*ty).tp_hash = Some(std::mem::transmute::<*mut c_void, HashFunc>(pf))
                    }
                    PY_NB_ADD => {
                        (*num).nb_add = Some(std::mem::transmute::<*mut c_void, BinaryFunc>(pf));
                        has_num = true;
                    }
                    PY_NB_SUBTRACT => {
                        (*num).nb_subtract =
                            Some(std::mem::transmute::<*mut c_void, BinaryFunc>(pf));
                        has_num = true;
                    }
                    PY_NB_MULTIPLY => {
                        (*num).nb_multiply =
                            Some(std::mem::transmute::<*mut c_void, BinaryFunc>(pf));
                        has_num = true;
                    }
                    PY_NB_REMAINDER => {
                        (*num).nb_remainder =
                            Some(std::mem::transmute::<*mut c_void, BinaryFunc>(pf));
                        has_num = true;
                    }
                    PY_NB_NEGATIVE => {
                        (*num).nb_negative =
                            Some(std::mem::transmute::<*mut c_void, UnaryFunc>(pf));
                        has_num = true;
                    }
                    PY_NB_POSITIVE => {
                        (*num).nb_positive =
                            Some(std::mem::transmute::<*mut c_void, UnaryFunc>(pf));
                        has_num = true;
                    }
                    PY_NB_TRUE_DIVIDE => {
                        (*num).nb_true_divide =
                            Some(std::mem::transmute::<*mut c_void, BinaryFunc>(pf));
                        has_num = true;
                    }
                    PY_NB_FLOOR_DIVIDE => {
                        (*num).nb_floor_divide =
                            Some(std::mem::transmute::<*mut c_void, BinaryFunc>(pf));
                        has_num = true;
                    }
                    PY_SQ_LENGTH => {
                        (*seq).sq_length = Some(std::mem::transmute::<*mut c_void, LenFunc>(pf));
                        has_seq = true;
                    }
                    PY_SQ_ITEM => {
                        (*seq).sq_item = Some(std::mem::transmute::<*mut c_void, SsizeArgFunc>(pf));
                        has_seq = true;
                    }
                    PY_MP_LENGTH => {
                        (*map).mp_length = Some(std::mem::transmute::<*mut c_void, LenFunc>(pf));
                        has_map = true;
                    }
                    PY_MP_SUBSCRIPT => {
                        (*map).mp_subscript =
                            Some(std::mem::transmute::<*mut c_void, BinaryFunc>(pf));
                        has_map = true;
                    }
                    PY_MP_ASS_SUBSCRIPT => {
                        (*map).mp_ass_subscript =
                            Some(std::mem::transmute::<*mut c_void, ObjObjArgProc>(pf));
                        has_map = true;
                    }
                    PY_BF_GETBUFFER => {
                        (*buf).bf_getbuffer =
                            Some(std::mem::transmute::<*mut c_void, GetBufferProc>(pf));
                        has_buf = true;
                    }
                    PY_BF_RELEASEBUFFER => {
                        (*buf).bf_releasebuffer =
                            Some(std::mem::transmute::<*mut c_void, ReleaseBufferProc>(pf));
                        has_buf = true;
                    }
                    _ => {}
                }
            }
        }
        sp = unsafe { sp.add(1) };
    }

    unsafe {
        if has_num {
            (*ty).tp_as_number = num;
        } else {
            drop(Box::from_raw(num));
        }
        if has_seq {
            (*ty).tp_as_sequence = seq;
        } else {
            drop(Box::from_raw(seq));
        }
        if has_map {
            (*ty).tp_as_mapping = map;
        } else {
            drop(Box::from_raw(map));
        }
        if has_buf {
            (*ty).tp_as_buffer = buf;
        } else {
            drop(Box::from_raw(buf));
        }
    }
    register_custom_type_ptr(ty as usize);
    let _ = wrap_custom_type(ty);
    ty.cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyType_FromSpec(spec: *mut PycTypeSpec) -> *mut PycPyObject {
    unsafe { pyc_PyType_FromSpecWithBases(spec, std::ptr::null_mut()) }
}

/// Reads a `PyMemberDef` field from a C struct instance at `base_ptr + offset`.
#[allow(clippy::unnecessary_cast)]
pub(crate) unsafe fn read_c_member(base_ptr: *const u8, kind: c_int, offset: isize) -> PyVal {
    let field = unsafe { base_ptr.offset(offset) };
    match kind {
        T_SHORT => pyc_rt::heap::make_int(i64::from(unsafe { *(field as *const i16) })),
        T_USHORT => pyc_rt::heap::make_int(i64::from(unsafe { *(field as *const u16) })),
        T_INT => pyc_rt::heap::make_int(i64::from(unsafe { *(field as *const c_int) })),
        T_UINT => pyc_rt::heap::make_int(i64::from(unsafe { *(field as *const u32) })),
        T_LONG => pyc_rt::heap::make_int(unsafe { *(field as *const c_long) } as i64),
        T_ULONG => pyc_rt::heap::make_int(unsafe { *(field as *const c_ulong) } as i64),
        T_LONGLONG => pyc_rt::heap::make_int(unsafe { *(field as *const i64) }),
        T_ULONGLONG => pyc_rt::heap::make_int(unsafe { *(field as *const u64) } as i64),
        T_PYSSIZET => pyc_rt::heap::make_int(unsafe { *(field as *const isize) } as i64),
        T_FLOAT => PyVal::from_float(f64::from(unsafe { *(field as *const f32) })),
        T_DOUBLE => PyVal::from_float(unsafe { *(field as *const f64) }),
        T_BYTE => pyc_rt::heap::make_int(i64::from(unsafe { *(field as *const i8) })),
        T_UBYTE => pyc_rt::heap::make_int(i64::from(unsafe { *field })),
        T_CHAR => pyc_rt::heap::make_str((unsafe { *field } as char).to_string()),
        T_BOOL => PyVal::from_bool(unsafe { *field } != 0),
        T_STRING => {
            let sp = unsafe { *(field as *const *const c_char) };
            if sp.is_null() {
                PyVal::NONE
            } else {
                pyc_rt::heap::make_str(unsafe { CStr::from_ptr(sp) }.to_string_lossy().into_owned())
            }
        }
        T_OBJECT | T_OBJECT_EX => {
            let op = unsafe { *(field as *const *mut PycPyObject) };
            if op.is_null() {
                if kind == T_OBJECT_EX {
                    pyc_rt::heap::raise_msg("AttributeError", "member not set")
                } else {
                    PyVal::NONE
                }
            } else {
                unsafe { ptr_to_pyval_borrowed(op) }
            }
        }
        _ => PyVal::NONE,
    }
}

/// Writes a `PyMemberDef` field on a C struct instance at `base_ptr + offset`.
pub(crate) unsafe fn write_c_member(
    base_ptr: *mut u8,
    kind: c_int,
    offset: isize,
    flags: c_int,
    val: PyVal,
) {
    if (flags & READONLY) != 0 {
        let _ = pyc_rt::heap::raise_msg("AttributeError", "readonly attribute");
        return;
    }
    let field = unsafe { base_ptr.offset(offset) };
    match kind {
        T_SHORT => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut i16) = n as i16 };
            }
        }
        T_USHORT => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut u16) = n as u16 };
            }
        }
        T_INT => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut c_int) = n as c_int };
            }
        }
        T_UINT => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut u32) = n as u32 };
            }
        }
        T_LONG => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut c_long) = n as c_long };
            }
        }
        T_ULONG => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut c_ulong) = n as c_ulong };
            }
        }
        T_LONGLONG => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut i64) = n };
            }
        }
        T_ULONGLONG => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut u64) = n as u64 };
            }
        }
        T_PYSSIZET => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut isize) = n as isize };
            }
        }
        T_FLOAT => {
            if let Some(f) = pyc_rt::heap::as_f64(val) {
                unsafe { *(field as *mut f32) = f as f32 };
            }
        }
        T_DOUBLE => {
            if let Some(f) = pyc_rt::heap::as_f64(val) {
                unsafe { *(field as *mut f64) = f };
            }
        }
        T_BYTE => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *(field as *mut i8) = n as i8 };
            }
        }
        T_UBYTE => {
            if let Some(n) = pyc_rt::heap::as_i64(val) {
                unsafe { *field = n as u8 };
            }
        }
        T_BOOL => {
            unsafe { *field = u8::from(ops::py_truthy(val)) };
        }
        T_OBJECT | T_OBJECT_EX => {
            let slot = field as *mut *mut PycPyObject;
            let old = unsafe { *slot };
            let new_p = box_pyval(val);
            unsafe { *slot = new_p };
            if !old.is_null() {
                unsafe { pyc_Py_DecRef(old) };
            }
        }
        _ => {}
    }
}

// =========================================================================
// PEP 590 Vectorcall (`PyObject_Vectorcall`, `METH_FASTCALL`)
// =========================================================================

const PY_VECTORCALL_ARGUMENTS_OFFSET: usize = 1usize << (usize::BITS - 1);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_Vectorcall(
    callable: *mut PycPyObject,
    args: *const *mut PycPyObject,
    nargsf: usize,
    kwnames: *mut PycPyObject,
) -> *mut PycPyObject {
    if callable.is_null() {
        return std::ptr::null_mut();
    }
    let nargs = nargsf & !PY_VECTORCALL_ARGUMENTS_OFFSET;
    let kw_vec: Vec<String> = if kwnames.is_null() {
        Vec::new()
    } else {
        let kv = unsafe { ptr_to_pyval_borrowed(kwnames) };
        ops::collect_iterable(kv)
            .into_iter()
            .map(fmt::py_str)
            .collect()
    };
    let mut pos = Vec::with_capacity(nargs);
    let mut kw = Vec::with_capacity(kw_vec.len());
    if !args.is_null() {
        for i in 0..nargs {
            let p = unsafe { *args.add(i) };
            pos.push(unsafe { ptr_to_pyval_borrowed(p) });
        }
        for (j, kname) in kw_vec.into_iter().enumerate() {
            let p = unsafe { *args.add(nargs + j) };
            kw.push((kname, unsafe { ptr_to_pyval_borrowed(p) }));
        }
    }
    let callee = unsafe { ptr_to_pyval_borrowed(callable) };
    let res = ops::call_value(callee, &pos, &kw);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_CallNoArgs(callable: *mut PycPyObject) -> *mut PycPyObject {
    unsafe { pyc_PyObject_Vectorcall(callable, std::ptr::null(), 0, std::ptr::null_mut()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_CallOneArg(
    callable: *mut PycPyObject,
    arg: *mut PycPyObject,
) -> *mut PycPyObject {
    let arr = [arg];
    unsafe { pyc_PyObject_Vectorcall(callable, arr.as_ptr(), 1, std::ptr::null_mut()) }
}

pub(crate) fn invoke_fastcall_method(
    self_obj: *mut PycPyObject,
    meth_addr: usize,
    flags: c_int,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> *mut PycPyObject {
    let mut boxed: Vec<*mut PycPyObject> = Vec::with_capacity(args.len() + kw.len());
    for &a in args {
        boxed.push(box_pyval(a));
    }
    let res = if (flags & METH_KEYWORDS) != 0 {
        let mut knames = Vec::with_capacity(kw.len());
        for (k, v) in kw {
            knames.push(pyc_rt::heap::make_str(k.clone()));
            boxed.push(box_pyval(*v));
        }
        let kwtup = if knames.is_empty() {
            std::ptr::null_mut()
        } else {
            box_pyval(pyc_rt::heap::alloc(PycObj::Tuple(knames)))
        };
        let f: VectorcallKwCFunc = unsafe { std::mem::transmute(meth_addr) };
        let r = unsafe { f(self_obj, boxed.as_ptr(), args.len() as isize, kwtup) };
        if !kwtup.is_null() {
            unsafe { pyc_Py_DecRef(kwtup) };
        }
        r
    } else {
        let f: VectorcallCFunc = unsafe { std::mem::transmute(meth_addr) };
        unsafe { f(self_obj, boxed.as_ptr(), args.len() as isize) }
    };
    for p in boxed {
        unsafe { pyc_Py_DecRef(p) };
    }
    res
}
