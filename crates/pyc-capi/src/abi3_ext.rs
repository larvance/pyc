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

// =========================================================================
// `PyCapsule_*` (with real destructor execution on Drop!)
// =========================================================================

pub type CapsuleDestructor = unsafe extern "C" fn(*mut PycPyObject);

struct CapsulePayload {
    ptr: Mutex<usize>,
    name: Mutex<Option<CString>>,
    context: Mutex<usize>,
    destructor: Option<CapsuleDestructor>,
}

type DtorCapsuleEntry = (usize, Option<CString>, usize);

fn dtor_capsules() -> &'static Mutex<FxHashMap<usize, DtorCapsuleEntry>> {
    static TBL: OnceLock<Mutex<FxHashMap<usize, DtorCapsuleEntry>>> = OnceLock::new();
    TBL.get_or_init(|| Mutex::new(FxHashMap::default()))
}

impl Drop for CapsulePayload {
    fn drop(&mut self) {
        if let Some(dtor) = self.destructor {
            let p_val = self.ptr.lock().ok().map_or(0, |g| *g);
            if p_val != 0 {
                // Re-entrancy-safe: never touch `with_rt_mut` during Drop (may run under global RT lock).
                let name_c = self.name.lock().ok().and_then(|g| g.clone());
                let ctx_val = self.context.lock().ok().map_or(0, |g| *g);
                let mut dummy = PycPyObject {
                    ob_refcnt: 1,
                    ob_type: std::ptr::null_mut(),
                };
                let daddr = (&raw mut dummy) as usize;
                if let Ok(mut g) = dtor_capsules().lock() {
                    g.insert(daddr, (p_val, name_c, ctx_val));
                }
                unsafe { dtor(&raw mut dummy) };
                if let Ok(mut g) = dtor_capsules().lock() {
                    g.remove(&daddr);
                }
            }
        }
    }
}

fn extract_capsule(v: PyVal) -> Option<Arc<CapsulePayload>> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj {
            type_name, payload, ..
        } if type_name == "PyCapsule" => Arc::clone(&payload.0).downcast::<CapsulePayload>().ok(),
        _ => None,
    })
    .flatten()
}

fn extract_dlpack_capsule(v: PyVal) -> Option<Arc<pyc_rt::dlpack::DlPackCapsulePayload>> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj {
            type_name, payload, ..
        } if type_name == "PyCapsule" => Arc::clone(&payload.0)
            .downcast::<pyc_rt::dlpack::DlPackCapsulePayload>()
            .ok(),
        _ => None,
    })
    .flatten()
}

/// Hook registered with `pyc_rt::dlpack` so `from_dlpack()` consumes clean-room C-API `"dltensor"` capsules.
pub(crate) fn consume_capi_dlpack_capsule(cap: PyVal) -> Option<usize> {
    let payload = extract_capsule(cap)?;
    let mut name_g = payload.name.lock().ok()?;
    let is_dltensor = name_g.as_ref().is_some_and(|c| c.to_bytes() == b"dltensor");
    if !is_dltensor {
        return None;
    }
    let ptr_addr = payload.ptr.lock().ok().map_or(0, |g| *g);
    if ptr_addr == 0 {
        return None;
    }
    *name_g = CString::new("used_dltensor").ok();
    Some(ptr_addr)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_New(
    pointer: *mut c_void,
    name: *const c_char,
    destructor: Option<CapsuleDestructor>,
) -> *mut PycPyObject {
    if pointer.is_null() {
        let _ = pyc_rt::heap::raise_msg("ValueError", "PyCapsule_New called with null pointer");
        return std::ptr::null_mut();
    }
    let cname = if name.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(name) }.to_owned())
    };
    let repr_name = cname.as_ref().map_or_else(
        || "NULL".to_owned(),
        |c| format!("\"{}\"", c.to_string_lossy()),
    );
    let repr_s = format!("<capsule object {repr_name}>");
    let repr_fn = make_fn("__repr__", move |_, _| {
        pyc_rt::heap::make_str(repr_s.clone())
    });
    let obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "PyCapsule".to_owned(),
            attrs: vec![("__repr__".to_owned(), repr_fn)],
            payload: NativePayload(Arc::new(CapsulePayload {
                ptr: Mutex::new(pointer as usize),
                name: Mutex::new(cname),
                context: Mutex::new(0),
                destructor,
            })),
        })
    });
    let boxed = box_pyval(obj);
    dec_ref(obj);
    boxed
}

fn capsule_name_matches_opt(stored: Option<&CString>, name: *const c_char) -> bool {
    match (stored, name.is_null()) {
        (None, true) => true,
        (Some(s), false) => s.as_c_str() == unsafe { CStr::from_ptr(name) },
        _ => false,
    }
}

fn capsule_name_matches(cap: &CapsulePayload, name: *const c_char) -> bool {
    let stored = cap.name.lock().ok().and_then(|g| g.clone());
    capsule_name_matches_opt(stored.as_ref(), name)
}

fn dlpack_name_matches(cap: &pyc_rt::dlpack::DlPackCapsulePayload, name: *const c_char) -> bool {
    let stored = cap.name.lock().ok().map(|g| g.clone()).unwrap_or_default();
    if name.is_null() {
        stored.is_empty()
    } else {
        unsafe { CStr::from_ptr(name) }.to_bytes() == stored.as_bytes()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_GetPointer(
    capsule: *mut PycPyObject,
    name: *const c_char,
) -> *mut c_void {
    if let Ok(g) = dtor_capsules().lock()
        && let Some((p_val, stored_name, _)) = g.get(&(capsule as usize))
    {
        if capsule_name_matches_opt(stored_name.as_ref(), name) {
            return *p_val as *mut c_void;
        }
        return std::ptr::null_mut();
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        if !dlpack_name_matches(&dlcap, name) {
            let _ = pyc_rt::heap::raise_msg(
                "ValueError",
                "PyCapsule_GetPointer called with incorrect name",
            );
            return std::ptr::null_mut();
        }
        return dlcap.managed.lock().ok().map_or(0, |g| *g) as *mut c_void;
    }
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_GetPointer called with invalid PyCapsule object",
        );
        return std::ptr::null_mut();
    };
    if !capsule_name_matches(&cap, name) {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_GetPointer called with incorrect name",
        );
        return std::ptr::null_mut();
    }
    cap.ptr.lock().ok().map_or(0, |g| *g) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_GetName(capsule: *mut PycPyObject) -> *const c_char {
    if let Ok(g) = dtor_capsules().lock()
        && let Some((_, stored_name, _)) = g.get(&(capsule as usize))
    {
        return stored_name
            .as_ref()
            .map_or(std::ptr::null(), |c| c.as_ptr());
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        let name_s = dlcap
            .name
            .lock()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_default();
        if name_s.is_empty() {
            return std::ptr::null();
        }
        if name_s == "dltensor" {
            return c"dltensor".as_ptr();
        }
        if name_s == "used_dltensor" {
            return c"used_dltensor".as_ptr();
        }
        static DL_NAME_POOL: OnceLock<Mutex<Vec<CString>>> = OnceLock::new();
        let pool = DL_NAME_POOL.get_or_init(|| Mutex::new(Vec::new()));
        if let Ok(cs) = CString::new(name_s)
            && let Ok(mut g) = pool.lock()
        {
            g.push(cs);
            return g.last().map_or(std::ptr::null(), |c| c.as_ptr());
        }
        return std::ptr::null();
    }
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_GetName called with invalid PyCapsule object",
        );
        return std::ptr::null();
    };
    let Ok(g) = cap.name.lock() else {
        return std::ptr::null();
    };
    g.as_ref().map_or(std::ptr::null(), |c| c.as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_SetName(
    capsule: *mut PycPyObject,
    name: *const c_char,
) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        let new_name = if name.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        if let Ok(mut g) = dlcap.name.lock() {
            *g = new_name;
            return 0;
        }
        return -1;
    }
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_SetName called with invalid PyCapsule object",
        );
        return -1;
    };
    let cname = if name.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(name) }.to_owned())
    };
    if let Ok(mut g) = cap.name.lock() {
        *g = cname;
        return 0;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_GetContext(capsule: *mut PycPyObject) -> *mut c_void {
    if let Ok(g) = dtor_capsules().lock()
        && let Some((_, _, ctx_val)) = g.get(&(capsule as usize))
    {
        return *ctx_val as *mut c_void;
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_GetContext called with invalid PyCapsule object",
        );
        return std::ptr::null_mut();
    };
    cap.context.lock().ok().map_or(0, |g| *g) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_SetContext(
    capsule: *mut PycPyObject,
    context: *mut c_void,
) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_SetContext called with invalid PyCapsule object",
        );
        return -1;
    };
    if let Ok(mut g) = cap.context.lock() {
        *g = context as usize;
        return 0;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_SetPointer(
    capsule: *mut PycPyObject,
    pointer: *mut c_void,
) -> c_int {
    if pointer.is_null() {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_SetPointer called with null pointer",
        );
        return -1;
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        if let Ok(mut g) = dlcap.managed.lock() {
            *g = pointer as usize;
            return 0;
        }
        return -1;
    }
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_SetPointer called with invalid PyCapsule object",
        );
        return -1;
    };
    if let Ok(mut g) = cap.ptr.lock() {
        *g = pointer as usize;
        return 0;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_IsValid(
    capsule: *mut PycPyObject,
    name: *const c_char,
) -> c_int {
    if let Ok(g) = dtor_capsules().lock()
        && let Some((p_val, stored_name, _)) = g.get(&(capsule as usize))
    {
        return c_int::from(*p_val != 0 && capsule_name_matches_opt(stored_name.as_ref(), name));
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        let valid_ptr = dlcap.managed.lock().ok().is_some_and(|g| *g != 0);
        return c_int::from(valid_ptr && dlpack_name_matches(&dlcap, name));
    }
    let Some(cap) = extract_capsule(v) else {
        return 0;
    };
    let valid_ptr = cap.ptr.lock().ok().is_some_and(|g| *g != 0);
    c_int::from(valid_ptr && capsule_name_matches(&cap, name))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_CheckExact(o: *mut PycPyObject) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    c_int::from(extract_capsule(v).is_some() || extract_dlpack_capsule(v).is_some())
}

// =========================================================================
// `PyWeakref_*`
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyWeakref_NewRef(
    ob: *mut PycPyObject,
    _callback: *mut PycPyObject,
) -> *mut PycPyObject {
    let target = unsafe { ptr_to_pyval_borrowed(ob) };
    let wr = pyc_rt::gc::make_weakref(target);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(wr)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyWeakref_GetRef(
    wr: *mut PycPyObject,
    pobj: *mut *mut PycPyObject,
) -> c_int {
    if pobj.is_null() {
        return -1;
    }
    let wr_v = unsafe { ptr_to_pyval_borrowed(wr) };
    let target = ops::call_value(wr_v, &[], &[]);
    if ops::has_exc() {
        unsafe { *pobj = std::ptr::null_mut() };
        return -1;
    }
    if target.is_none() {
        unsafe { *pobj = std::ptr::null_mut() };
        0
    } else {
        unsafe { *pobj = box_pyval(target) };
        1
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyWeakref_GetObject(wr: *mut PycPyObject) -> *mut PycPyObject {
    let wr_v = unsafe { ptr_to_pyval_borrowed(wr) };
    let target = ops::call_value(wr_v, &[], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return pyc_Py_None();
    }
    if target.is_none() {
        pyc_Py_None()
    } else {
        make_borrowed(target)
    }
}

// =========================================================================
// `PyIter_*`, `PySequence_*`, `PyMapping_*`, `PyNumber_*`
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_GetIter(o: *mut PycPyObject) -> *mut PycPyObject {
    let it = ops::py_get_iter(unsafe { ptr_to_pyval_borrowed(o) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(it)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyIter_Next(it: *mut PycPyObject) -> *mut PycPyObject {
    let item = ops::py_iter_next(unsafe { ptr_to_pyval_borrowed(it) });
    if item == PyVal::STOP_ITER {
        return std::ptr::null_mut();
    }
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    box_pyval(item)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Check(o: *mut PycPyObject) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    let is_seq = v.as_obj().is_some_and(|id| {
        pyc_rt::arena::with_obj(id, |obj| {
            matches!(
                obj,
                PycObj::List(_) | PycObj::Tuple(_) | PycObj::Str(_) | PycObj::Bytes(_)
            )
        })
        .unwrap_or(false)
    });
    c_int::from(is_seq)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Size(o: *mut PycPyObject) -> isize {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    ops::py_len(v).unwrap_or(-1) as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_GetItem(o: *mut PycPyObject, i: isize) -> *mut PycPyObject {
    let res = ops::py_getitem(
        unsafe { ptr_to_pyval_borrowed(o) },
        pyc_rt::heap::make_int(i as i64),
    );
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_List(o: *mut PycPyObject) -> *mut PycPyObject {
    let items = ops::collect_iterable(unsafe { ptr_to_pyval_borrowed(o) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(pyc_rt::heap::make_list(items))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Tuple(o: *mut PycPyObject) -> *mut PycPyObject {
    let items = ops::collect_iterable(unsafe { ptr_to_pyval_borrowed(o) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(pyc_rt::heap::alloc(PycObj::Tuple(items)))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Fast(
    o: *mut PycPyObject,
    msg: *const c_char,
) -> *mut PycPyObject {
    let items = ops::collect_iterable(unsafe { ptr_to_pyval_borrowed(o) });
    if ops::has_exc() {
        if !msg.is_null() {
            ops::clear_exc();
            let s = unsafe { CStr::from_ptr(msg) }
                .to_string_lossy()
                .into_owned();
            let _ = pyc_rt::heap::raise_msg("TypeError", s);
        }
        return std::ptr::null_mut();
    }
    box_pyval(pyc_rt::heap::make_list(items))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Contains(
    seq: *mut PycPyObject,
    item: *mut PycPyObject,
) -> c_int {
    let ok = ops::py_contains(unsafe { ptr_to_pyval_borrowed(item) }, unsafe {
        ptr_to_pyval_borrowed(seq)
    });
    if ops::has_exc() { -1 } else { c_int::from(ok) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Concat(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    let res = ops::py_binop(
        ops::BINOP_ADD,
        unsafe { ptr_to_pyval_borrowed(a) },
        unsafe { ptr_to_pyval_borrowed(b) },
    );
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Check(o: *mut PycPyObject) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    let is_map = v.as_obj().is_some_and(|id| {
        pyc_rt::arena::with_obj(id, |obj| matches!(obj, PycObj::Dict(_))).unwrap_or(false)
    });
    c_int::from(is_map)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Size(o: *mut PycPyObject) -> isize {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    ops::py_len(v).unwrap_or(-1) as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_GetItemString(
    o: *mut PycPyObject,
    key: *const c_char,
) -> *mut PycPyObject {
    if key.is_null() {
        return std::ptr::null_mut();
    }
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    let res = ops::py_getitem(
        unsafe { ptr_to_pyval_borrowed(o) },
        pyc_rt::heap::make_str(ks),
    );
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_SetItemString(
    o: *mut PycPyObject,
    key: *const c_char,
    val: *mut PycPyObject,
) -> c_int {
    if key.is_null() {
        return -1;
    }
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    ops::py_setitem(
        unsafe { ptr_to_pyval_borrowed(o) },
        pyc_rt::heap::make_str(ks),
        unsafe { ptr_to_pyval_borrowed(val) },
    );
    if ops::has_exc() { -1 } else { 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_HasKeyString(
    o: *mut PycPyObject,
    key: *const c_char,
) -> c_int {
    if key.is_null() {
        return 0;
    }
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    let ok = ops::py_contains(pyc_rt::heap::make_str(ks), unsafe {
        ptr_to_pyval_borrowed(o)
    });
    if ops::has_exc() {
        ops::clear_exc();
        0
    } else {
        c_int::from(ok)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Keys(o: *mut PycPyObject) -> *mut PycPyObject {
    let m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(o) }, "keys");
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let view = ops::call_value(m, &[], &[]);
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let xs = ops::collect_iterable(view);
    box_pyval(pyc_rt::heap::make_list(xs))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Values(o: *mut PycPyObject) -> *mut PycPyObject {
    let m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(o) }, "values");
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let view = ops::call_value(m, &[], &[]);
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let xs = ops::collect_iterable(view);
    box_pyval(pyc_rt::heap::make_list(xs))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Items(o: *mut PycPyObject) -> *mut PycPyObject {
    let m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(o) }, "items");
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let view = ops::call_value(m, &[], &[]);
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let xs = ops::collect_iterable(view);
    box_pyval(pyc_rt::heap::make_list(xs))
}

fn num_bin(tag: u8, a: *mut PycPyObject, b: *mut PycPyObject) -> *mut PycPyObject {
    let res = ops::py_binop(tag, unsafe { ptr_to_pyval_borrowed(a) }, unsafe {
        ptr_to_pyval_borrowed(b)
    });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Add(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_ADD, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Subtract(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_SUB, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Multiply(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_MUL, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_TrueDivide(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_DIV, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_FloorDivide(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_FLOORDIV, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Remainder(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_MOD, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Power(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
    _c: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_POW, a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Negative(a: *mut PycPyObject) -> *mut PycPyObject {
    let res = ops::py_unaryop(ops::UNARY_NEG, unsafe { ptr_to_pyval_borrowed(a) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Positive(a: *mut PycPyObject) -> *mut PycPyObject {
    let res = ops::py_unaryop(ops::UNARY_POS, unsafe { ptr_to_pyval_borrowed(a) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Absolute(a: *mut PycPyObject) -> *mut PycPyObject {
    let abs_fn = with_rt(|rt| rt.builtins.get("abs").copied().unwrap_or(PyVal::NONE));
    let res = ops::call_value(abs_fn, &[unsafe { ptr_to_pyval_borrowed(a) }], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Long(a: *mut PycPyObject) -> *mut PycPyObject {
    let int_fn = with_rt(|rt| rt.builtins.get("int").copied().unwrap_or(PyVal::NONE));
    let res = ops::call_value(int_fn, &[unsafe { ptr_to_pyval_borrowed(a) }], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Float(a: *mut PycPyObject) -> *mut PycPyObject {
    let flt_fn = with_rt(|rt| rt.builtins.get("float").copied().unwrap_or(PyVal::NONE));
    let res = ops::call_value(flt_fn, &[unsafe { ptr_to_pyval_borrowed(a) }], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Index(a: *mut PycPyObject) -> *mut PycPyObject {
    let v = unsafe { ptr_to_pyval_borrowed(a) };
    if pyc_rt::heap::as_i64(v).is_some() {
        return box_pyval(v);
    }
    let idx_m = ops::py_getattr(v, "__index__");
    if ops::has_exc() {
        ops::clear_exc();
        let _ = pyc_rt::heap::raise_msg("TypeError", "object cannot be interpreted as an integer");
        return std::ptr::null_mut();
    }
    let res = ops::call_value(idx_m, &[], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

// =========================================================================
// `PyUnicode_*`, `PyBytes_*`, `PyByteArray_*`, `PyMemoryView_*`, `PyStructSequence_*`
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_GetLength(o: *mut PycPyObject) -> isize {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    v.as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |obj| match obj {
                PycObj::Str(s) => Some(s.char_len() as isize),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_CompareWithASCIIString(
    uni: *mut PycPyObject,
    s: *const c_char,
) -> c_int {
    if s.is_null() {
        return -1;
    }
    let a = fmt::py_str(unsafe { ptr_to_pyval_borrowed(uni) });
    let b = unsafe { CStr::from_ptr(s) }.to_string_lossy();
    match a.as_str().cmp(b.as_ref()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_Concat(
    left: *mut PycPyObject,
    right: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(0, left, right)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_Join(
    sep: *mut PycPyObject,
    seq: *mut PycPyObject,
) -> *mut PycPyObject {
    let m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(sep) }, "join");
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let res = ops::call_value(m, &[unsafe { ptr_to_pyval_borrowed(seq) }], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_AsUTF8String(o: *mut PycPyObject) -> *mut PycPyObject {
    let s = fmt::py_str(unsafe { ptr_to_pyval_borrowed(o) });
    box_pyval(pyc_rt::heap::alloc(PycObj::Bytes(s.into_bytes())))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBytes_FromString(s: *const c_char) -> *mut PycPyObject {
    if s.is_null() {
        return box_pyval(pyc_rt::heap::alloc(PycObj::Bytes(Vec::new())));
    }
    let bs = unsafe { CStr::from_ptr(s) }.to_bytes().to_vec();
    box_pyval(pyc_rt::heap::alloc(PycObj::Bytes(bs)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBytes_Size(o: *mut PycPyObject) -> isize {
    let mut ptr: *mut c_char = std::ptr::null_mut();
    let mut len: isize = -1;
    if unsafe { crate::pyc_PyBytes_AsStringAndSize(o, &mut ptr, &mut len) } == 0 {
        len
    } else {
        -1
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBytes_AsString(o: *mut PycPyObject) -> *mut c_char {
    let mut ptr: *mut c_char = std::ptr::null_mut();
    let mut len: isize = 0;
    if unsafe { crate::pyc_PyBytes_AsStringAndSize(o, &mut ptr, &mut len) } == 0 {
        ptr
    } else {
        std::ptr::null_mut()
    }
}

struct ByteArrayPayload {
    buf: Mutex<Vec<u8>>,
}

fn extract_bytearray(v: PyVal) -> Option<Arc<ByteArrayPayload>> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj {
            type_name, payload, ..
        } if type_name == "bytearray" => Arc::clone(&payload.0).downcast::<ByteArrayPayload>().ok(),
        _ => None,
    })
    .flatten()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyByteArray_FromStringAndSize(
    s: *const c_char,
    len: isize,
) -> *mut PycPyObject {
    let n = len.max(0) as usize;
    let data = if s.is_null() {
        vec![0u8; n]
    } else {
        unsafe { std::slice::from_raw_parts(s.cast::<u8>(), n) }.to_vec()
    };
    let ba = Arc::new(ByteArrayPayload {
        buf: Mutex::new(data),
    });
    let b1 = Arc::clone(&ba);
    let len_fn = make_fn("__len__", move |_, _| {
        pyc_rt::heap::make_int(b1.buf.lock().ok().map_or(0, |g| g.len()) as i64)
    });
    let b2 = Arc::clone(&ba);
    let bytes_fn = make_fn("__bytes__", move |_, _| {
        let cp = b2.buf.lock().ok().map(|g| g.clone()).unwrap_or_default();
        pyc_rt::heap::alloc(PycObj::Bytes(cp))
    });
    let b3 = Arc::clone(&ba);
    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(mut idx) = args.first().and_then(|&v| pyc_rt::heap::as_i64(v)) else {
            return pyc_rt::heap::raise_msg("TypeError", "bytearray indices must be integers");
        };
        let Ok(g) = b3.buf.lock() else {
            return PyVal::NONE;
        };
        if idx < 0 {
            idx += g.len() as i64;
        }
        if idx < 0 || (idx as usize) >= g.len() {
            return pyc_rt::heap::raise_msg("IndexError", "bytearray index out of range");
        }
        pyc_rt::heap::make_int(i64::from(g[idx as usize]))
    });
    let b4 = Arc::clone(&ba);
    let setitem_fn = make_fn("__setitem__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let Some(mut idx) = pyc_rt::heap::as_i64(args[0]) else {
            return pyc_rt::heap::raise_msg("TypeError", "bytearray indices must be integers");
        };
        let Some(val) = pyc_rt::heap::as_i64(args[1]) else {
            return pyc_rt::heap::raise_msg("TypeError", "an integer is required");
        };
        if let Ok(mut g) = b4.buf.lock() {
            if idx < 0 {
                idx += g.len() as i64;
            }
            if idx < 0 || (idx as usize) >= g.len() {
                return pyc_rt::heap::raise_msg("IndexError", "bytearray index out of range");
            }
            g[idx as usize] = val as u8;
        }
        PyVal::NONE
    });
    let obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "bytearray".to_owned(),
            attrs: vec![
                ("__len__".to_owned(), len_fn),
                ("__bytes__".to_owned(), bytes_fn),
                ("__getitem__".to_owned(), getitem_fn),
                ("__setitem__".to_owned(), setitem_fn),
            ],
            payload: NativePayload(ba),
        })
    });
    box_pyval(obj)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyByteArray_Size(o: *mut PycPyObject) -> isize {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    extract_bytearray(v)
        .and_then(|ba| ba.buf.lock().ok().map(|g| g.len() as isize))
        .unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyByteArray_AsString(o: *mut PycPyObject) -> *mut c_char {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    extract_bytearray(v)
        .and_then(|ba| {
            ba.buf
                .lock()
                .ok()
                .map(|mut g| g.as_mut_ptr().cast::<c_char>())
        })
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyByteArray_Resize(o: *mut PycPyObject, new_len: isize) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    let Some(ba) = extract_bytearray(v) else {
        return -1;
    };
    if new_len < 0 {
        return -1;
    }
    if let Ok(mut g) = ba.buf.lock() {
        g.resize(new_len as usize, 0);
        return 0;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMemoryView_FromObject(base: *mut PycPyObject) -> *mut PycPyObject {
    let v = unsafe { ptr_to_pyval_borrowed(base) };
    let mv = call_memoryview(&[v], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(mv)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMemoryView_FromMemory(
    mem: *mut c_char,
    size: isize,
    flags: c_int,
) -> *mut PycPyObject {
    let len = size.max(0) as usize;
    let bytes_copy = if !mem.is_null() && len > 0 {
        unsafe { std::slice::from_raw_parts(mem.cast::<u8>(), len) }.to_vec()
    } else {
        Vec::new()
    };
    let readonly = (flags & 0x0200) == 0; // PyBUF_WRITE = 0x200
    let view = PyBufferView {
        ptr: mem as usize,
        len,
        itemsize: 1,
        ndim: 1,
        format: "B".to_owned(),
        shape: vec![len as isize],
        strides: vec![1],
        suboffsets: Vec::new(),
        readonly,
        bytes_copy,
    };
    let mv_holder = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "memoryview".to_owned(),
            attrs: Vec::new(),
            payload: NativePayload(Arc::new(view)),
        })
    });
    let mv = call_memoryview(&[mv_holder], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(mv)
    }
}

// `PyStructSequence_*`
#[derive(Debug)]
#[repr(C)]
pub struct PycStructSequenceField {
    pub name: *const c_char,
    pub doc: *const c_char,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycStructSequenceDesc {
    pub name: *const c_char,
    pub doc: *const c_char,
    pub fields: *mut PycStructSequenceField,
    pub n_in_sequence: c_int,
}

struct StructSeqSchema {
    name: String,
    fields: Vec<String>,
    n_in_seq: usize,
}

struct StructSeqInst {
    schema: Arc<StructSeqSchema>,
    slots: Mutex<Vec<PyVal>>,
}

impl Drop for StructSeqInst {
    fn drop(&mut self) {
        if let Ok(mut g) = self.slots.lock() {
            for v in g.drain(..) {
                dec_ref(v);
            }
        }
    }
}

fn struct_seq_schemas() -> &'static Mutex<FxHashMap<usize, Arc<StructSeqSchema>>> {
    static TBL: OnceLock<Mutex<FxHashMap<usize, Arc<StructSeqSchema>>>> = OnceLock::new();
    TBL.get_or_init(|| Mutex::new(FxHashMap::default()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyStructSequence_NewType(
    desc: *mut PycStructSequenceDesc,
) -> *mut PycPyTypeObject {
    if desc.is_null() {
        return std::ptr::null_mut();
    }
    let name = if unsafe { (*desc).name.is_null() } {
        "structseq".to_owned()
    } else {
        unsafe { CStr::from_ptr((*desc).name) }
            .to_string_lossy()
            .into_owned()
    };
    let mut fields = Vec::new();
    let mut fp = unsafe { (*desc).fields };
    while !fp.is_null() && unsafe { !(*fp).name.is_null() } {
        fields.push(
            unsafe { CStr::from_ptr((*fp).name) }
                .to_string_lossy()
                .into_owned(),
        );
        fp = unsafe { fp.add(1) };
    }
    let n_in_seq = unsafe { (*desc).n_in_sequence.max(0) as usize }.min(fields.len());
    let name_c = CString::new(name.as_str()).unwrap_or_default().into_raw();
    let ty = Box::into_raw(Box::new(PycPyTypeObject {
        ob_base: PycPyVarObject {
            ob_base: PycPyObject {
                ob_refcnt: 1,
                ob_type: std::ptr::null_mut(),
            },
            ob_size: 0,
        },
        tp_name: name_c,
        tp_basicsize: std::mem::size_of::<PycPyObject>() as isize,
        tp_itemsize: 0,
        tp_dealloc: None,
        tp_repr: None,
        tp_as_number: std::ptr::null_mut(),
        tp_as_sequence: std::ptr::null_mut(),
        tp_as_mapping: std::ptr::null_mut(),
        tp_str: None,
        tp_as_buffer: std::ptr::null_mut(),
        tp_flags: 0,
        tp_doc: std::ptr::null(),
        tp_methods: std::ptr::null_mut(),
        tp_init: None,
        tp_alloc: None,
        tp_new: None,
        tp_free: None,
        tp_members: std::ptr::null_mut(),
        tp_getset: std::ptr::null_mut(),
        tp_call: None,
        tp_iter: None,
        tp_iternext: None,
        tp_richcompare: None,
        tp_hash: None,
    }));
    if let Ok(mut g) = struct_seq_schemas().lock() {
        g.insert(
            ty as usize,
            Arc::new(StructSeqSchema {
                name,
                fields,
                n_in_seq,
            }),
        );
    }
    register_custom_type_ptr(ty as usize);
    ty
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyStructSequence_New(ty: *mut PycPyTypeObject) -> *mut PycPyObject {
    let schema = struct_seq_schemas()
        .lock()
        .ok()
        .and_then(|g| g.get(&(ty as usize)).cloned())
        .unwrap_or_else(|| {
            Arc::new(StructSeqSchema {
                name: "structseq".to_owned(),
                fields: Vec::new(),
                n_in_seq: 0,
            })
        });
    let inst = Arc::new(StructSeqInst {
        slots: Mutex::new(vec![PyVal::NONE; schema.fields.len()]),
        schema: Arc::clone(&schema),
    });
    let i1 = Arc::clone(&inst);
    let getattr = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Some(pos) = i1.schema.fields.iter().position(|f| f == &attr) {
            return i1
                .slots
                .lock()
                .ok()
                .and_then(|g| g.get(pos).copied())
                .unwrap_or(PyVal::NONE);
        }
        pyc_rt::heap::raise_msg(
            "AttributeError",
            format!("'{}' has no attribute '{attr}'", i1.schema.name),
        )
    });
    let i2 = Arc::clone(&inst);
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(mut idx) = args.first().and_then(|&v| pyc_rt::heap::as_i64(v)) else {
            return pyc_rt::heap::raise_msg("TypeError", "indices must be integers");
        };
        let n = i2.schema.n_in_seq as i64;
        if idx < 0 {
            idx += n;
        }
        if idx < 0 || idx >= n {
            return pyc_rt::heap::raise_msg("IndexError", "tuple index out of range");
        }
        i2.slots
            .lock()
            .ok()
            .and_then(|g| g.get(idx as usize).copied())
            .unwrap_or(PyVal::NONE)
    });
    let i3 = Arc::clone(&inst);
    let len_fn = make_fn("__len__", move |_, _| {
        pyc_rt::heap::make_int(i3.schema.n_in_seq as i64)
    });
    let i4 = Arc::clone(&inst);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let vs = i4
            .slots
            .lock()
            .ok()
            .map(|g| g[..i4.schema.n_in_seq.min(g.len())].to_vec())
            .unwrap_or_default();
        ops::py_get_iter(pyc_rt::heap::alloc(PycObj::Tuple(vs)))
    });
    let i5 = Arc::clone(&inst);
    let repr_fn = make_fn("__repr__", move |_, _| {
        let parts: Vec<String> = i5
            .slots
            .lock()
            .ok()
            .map(|g| {
                i5.schema
                    .fields
                    .iter()
                    .take(i5.schema.n_in_seq)
                    .enumerate()
                    .map(|(idx, f)| {
                        let v = g.get(idx).copied().unwrap_or(PyVal::NONE);
                        format!("{f}={}", fmt::py_repr(v))
                    })
                    .collect()
            })
            .unwrap_or_default();
        pyc_rt::heap::make_str(format!("{}({})", i5.schema.name, parts.join(", ")))
    });
    let obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: schema.name.clone(),
            attrs: vec![
                ("__getattr__".to_owned(), getattr),
                ("__getitem__".to_owned(), getitem),
                ("__len__".to_owned(), len_fn),
                ("__iter__".to_owned(), iter_fn),
                ("__repr__".to_owned(), repr_fn),
            ],
            payload: NativePayload(inst),
        })
    });
    box_pyval(obj)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyStructSequence_SetItem(
    seq: *mut PycPyObject,
    pos: isize,
    val: *mut PycPyObject,
) {
    let sv = unsafe { ptr_to_pyval_borrowed(seq) };
    let v = unsafe { ptr_to_pyval_owned(val) };
    if let Some(id) = sv.as_obj()
        && let Some(inst) = pyc_rt::arena::with_obj(id, |o| match o {
            PycObj::NativeObj { payload, .. } => {
                Arc::clone(&payload.0).downcast::<StructSeqInst>().ok()
            }
            _ => None,
        })
        .flatten()
        && let Ok(mut g) = inst.slots.lock()
        && pos >= 0
        && (pos as usize) < g.len()
    {
        inc_ref(v);
        let old = std::mem::replace(&mut g[pos as usize], v);
        dec_ref(old);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyStructSequence_GetItem(
    seq: *mut PycPyObject,
    pos: isize,
) -> *mut PycPyObject {
    let sv = unsafe { ptr_to_pyval_borrowed(seq) };
    if let Some(id) = sv.as_obj()
        && let Some(inst) = pyc_rt::arena::with_obj(id, |o| match o {
            PycObj::NativeObj { payload, .. } => {
                Arc::clone(&payload.0).downcast::<StructSeqInst>().ok()
            }
            _ => None,
        })
        .flatten()
        && let Ok(g) = inst.slots.lock()
        && pos >= 0
        && (pos as usize) < g.len()
    {
        return make_borrowed(g[pos as usize]);
    }
    pyc_Py_None()
}

// =========================================================================
// Additional `PyErr_*`, `PyExc_*`, `PyEval_SaveThread`/`RestoreThread`, `PyMem_*`, `PyObject_*`, `PyDict_*`, `PySet_*`
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_AttributeError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("AttributeError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_MemoryError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("MemoryError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_OverflowError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("OverflowError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_StopIteration() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("StopIteration")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_NotImplementedError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("NotImplementedError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_OSError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("OSError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_BufferError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("BufferError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyErr_NoMemory() -> *mut PycPyObject {
    let _ = pyc_rt::heap::raise_msg("MemoryError", "out of memory");
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyErr_SetObject(exc_type: *mut PycPyObject, value: *mut PycPyObject) {
    let ename = unsafe { ptr_to_pyval_borrowed(exc_type) }
        .as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PycObj::Class(c) => Some(c.name.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| "RuntimeError".to_owned());
    let msg = if value.is_null() {
        String::new()
    } else {
        fmt::py_str(unsafe { ptr_to_pyval_borrowed(value) })
    };
    let _ = pyc_rt::heap::raise_msg(&ename, msg);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyErr_ExceptionMatches(exc_type: *mut PycPyObject) -> c_int {
    if !ops::has_exc() {
        return 0;
    }
    let cur = ops::get_exc();
    let target = unsafe { ptr_to_pyval_borrowed(exc_type) };
    c_int::from(ops::exc_matches(cur, target))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyErr_NewException(
    name: *const c_char,
    base: *mut PycPyObject,
    _dict: *mut PycPyObject,
) -> *mut PycPyObject {
    let full = if name.is_null() {
        "error".to_owned()
    } else {
        unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned()
    };
    let short = full.rsplit('.').next().unwrap_or(&full).to_owned();
    let base_v = if base.is_null() {
        with_rt(|rt| {
            rt.exc_classes
                .get("Exception")
                .copied()
                .unwrap_or(PyVal::NONE)
        })
    } else {
        unsafe { ptr_to_pyval_borrowed(base) }
    };
    let cls = with_rt_mut(|rt| {
        if let Some(&ex) = rt.exc_classes.get(&short) {
            return ex;
        }
        let type_cls = rt.builtins.get("type").copied().unwrap_or(PyVal::NONE);
        let bmro = rt.class_mro(base_v);
        let c = rt.alloc(PycObj::Class(pyc_rt::heap::PyClass {
            name: short.clone(),
            qualname: short.clone(),
            doc: None,
            bases: vec![base_v],
            mro: Vec::new(),
            metaclass: type_cls,
            slots: None,
            has_dict: true,
            attrs: pyc_rt::OrderedAttrMap::new(),
            builtin_type: Some(pyc_rt::heap::BuiltinType::Exception),
            is_exception: true,
        }));
        let mut mro = vec![c];
        mro.extend(bmro);
        if let Some(cid) = c.as_obj() {
            let _ = pyc_rt::arena::with_obj_mut(cid, |o| {
                if let PycObj::Class(cl) = o {
                    cl.mro = mro;
                }
            });
        }
        rt.exc_classes.insert(short, c);
        c
    });
    box_pyval(cls)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyEval_SaveThread() -> *mut c_void {
    Box::into_raw(Box::new(BlockingScope::enter())).cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyEval_RestoreThread(state: *mut c_void) {
    if !state.is_null() {
        let scope = unsafe { Box::from_raw(state.cast::<BlockingScope>()) };
        drop(scope);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMem_Malloc(n: usize) -> *mut c_void {
    unsafe { malloc(n.max(1)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMem_Calloc(nelem: usize, elsize: usize) -> *mut c_void {
    unsafe { calloc(nelem.max(1), elsize.max(1)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMem_Realloc(p: *mut c_void, n: usize) -> *mut c_void {
    unsafe { realloc(p, n.max(1)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMem_Free(p: *mut c_void) {
    if !p.is_null() {
        unsafe { free(p) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_IsTrue(o: *mut PycPyObject) -> c_int {
    c_int::from(ops::py_truthy(unsafe { ptr_to_pyval_borrowed(o) }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_RichCompareBool(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
    opid: c_int,
) -> c_int {
    let av = unsafe { ptr_to_pyval_borrowed(a) };
    let bv = unsafe { ptr_to_pyval_borrowed(b) };
    let res = match opid {
        0 => ops::py_cmp(ops::CMP_LT, av, bv),
        1 => ops::py_cmp(ops::CMP_LTE, av, bv),
        2 => ops::py_cmp(ops::CMP_EQ, av, bv),
        3 => ops::py_cmp(ops::CMP_NOTEQ, av, bv),
        4 => ops::py_cmp(ops::CMP_GT, av, bv),
        5 => ops::py_cmp(ops::CMP_GTE, av, bv),
        _ => PyVal::FALSE,
    };
    if ops::has_exc() {
        -1
    } else {
        c_int::from(ops::py_truthy(res))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_Hash(o: *mut PycPyObject) -> isize {
    let hash_fn = with_rt(|rt| rt.builtins.get("hash").copied().unwrap_or(PyVal::NONE));
    let res = ops::call_value(hash_fn, &[unsafe { ptr_to_pyval_borrowed(o) }], &[]);
    if ops::has_exc() {
        -1
    } else {
        pyc_rt::heap::as_i64(res).unwrap_or(0) as isize
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_HasAttrString(
    o: *mut PycPyObject,
    name: *const c_char,
) -> c_int {
    if name.is_null() {
        return 0;
    }
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let _ = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(o) }, &attr);
    if ops::has_exc() {
        ops::clear_exc();
        0
    } else {
        1
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_GetItem(
    o: *mut PycPyObject,
    key: *mut PycPyObject,
) -> *mut PycPyObject {
    let res = ops::py_getitem(unsafe { ptr_to_pyval_borrowed(o) }, unsafe {
        ptr_to_pyval_borrowed(key)
    });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_SetItem(
    o: *mut PycPyObject,
    key: *mut PycPyObject,
    val: *mut PycPyObject,
) -> c_int {
    ops::py_setitem(
        unsafe { ptr_to_pyval_borrowed(o) },
        unsafe { ptr_to_pyval_borrowed(key) },
        unsafe { ptr_to_pyval_borrowed(val) },
    );
    if ops::has_exc() { -1 } else { 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_DelItem(o: *mut PycPyObject, key: *mut PycPyObject) -> c_int {
    ops::py_delitem(unsafe { ptr_to_pyval_borrowed(o) }, unsafe {
        ptr_to_pyval_borrowed(key)
    });
    if ops::has_exc() { -1 } else { 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_IsInstance(
    inst: *mut PycPyObject,
    cls: *mut PycPyObject,
) -> c_int {
    let f = with_rt(|rt| {
        rt.builtins
            .get("isinstance")
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    let r = ops::call_value(
        f,
        &[unsafe { ptr_to_pyval_borrowed(inst) }, unsafe {
            ptr_to_pyval_borrowed(cls)
        }],
        &[],
    );
    if ops::has_exc() {
        -1
    } else {
        c_int::from(ops::py_truthy(r))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyDict_SetItem(
    d: *mut PycPyObject,
    k: *mut PycPyObject,
    v: *mut PycPyObject,
) -> c_int {
    ops::py_setitem(
        unsafe { ptr_to_pyval_borrowed(d) },
        unsafe { ptr_to_pyval_borrowed(k) },
        unsafe { ptr_to_pyval_borrowed(v) },
    );
    if ops::has_exc() { -1 } else { 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyDict_GetItem(
    d: *mut PycPyObject,
    k: *mut PycPyObject,
) -> *mut PycPyObject {
    let dv = unsafe { ptr_to_pyval_borrowed(d) };
    let kv = unsafe { ptr_to_pyval_borrowed(k) };
    let res = ops::py_getitem(dv, kv);
    if ops::has_exc() {
        ops::clear_exc();
        return std::ptr::null_mut();
    }
    make_borrowed(res)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyDict_DelItemString(
    d: *mut PycPyObject,
    key: *const c_char,
) -> c_int {
    if key.is_null() {
        return -1;
    }
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    ops::py_delitem(
        unsafe { ptr_to_pyval_borrowed(d) },
        pyc_rt::heap::make_str(ks),
    );
    if ops::has_exc() { -1 } else { 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySet_New(iterable: *mut PycPyObject) -> *mut PycPyObject {
    let set_fn = with_rt(|rt| rt.builtins.get("set").copied().unwrap_or(PyVal::NONE));
    let res = if iterable.is_null() {
        ops::call_value(set_fn, &[], &[])
    } else {
        ops::call_value(set_fn, &[unsafe { ptr_to_pyval_borrowed(iterable) }], &[])
    };
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySet_Add(s: *mut PycPyObject, key: *mut PycPyObject) -> c_int {
    let add_m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(s) }, "add");
    if ops::has_exc() {
        return -1;
    }
    let _ = ops::call_value(add_m, &[unsafe { ptr_to_pyval_borrowed(key) }], &[]);
    if ops::has_exc() { -1 } else { 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySet_Contains(s: *mut PycPyObject, key: *mut PycPyObject) -> c_int {
    let ok = ops::py_contains(unsafe { ptr_to_pyval_borrowed(key) }, unsafe {
        ptr_to_pyval_borrowed(s)
    });
    if ops::has_exc() { -1 } else { c_int::from(ok) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySet_Size(s: *mut PycPyObject) -> isize {
    ops::py_len(unsafe { ptr_to_pyval_borrowed(s) }).unwrap_or(-1) as isize
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_Py_NotImplemented() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| {
        let ni = with_rt(|rt| rt.not_implemented);
        crate::make_immortal_val(ni)
    }) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyFloat_FromDouble_checked(v: c_double) -> *mut PycPyObject {
    box_pyval(PyVal::from_float(v))
}
