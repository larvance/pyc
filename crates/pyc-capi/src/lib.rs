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

/// Owned handle to a clean-room C custom `PyTypeObject` instance (`tp_alloc` allocated).
struct CustomCInstHandle {
    ptr: usize,
}

impl Drop for CustomCInstHandle {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe { pyc_Py_DecRef(self.ptr as *mut PycPyObject) };
        }
    }
}

fn extract_custom_inst_ptr(v: PyVal) -> Option<usize> {
    with_rt(|_rt| {
        let id = v.as_obj()?;
        (pyc_rt::arena::with_obj(id, |__o| match __o {
            PycObj::NativeObj { payload, .. } => Arc::clone(&payload.0)
                .downcast::<CustomCInstHandle>()
                .ok()
                .map(|h| h.ptr),
            _ => None,
        }))
        .flatten()
    })
}

pub(crate) unsafe fn ptr_to_pyval_borrowed(ptr: *mut PycPyObject) -> PyVal {
    if ptr.is_null() {
        return PyVal::NONE;
    }
    let addr = ptr as usize;
    let (is_boxed, is_type, is_custom) = registry().lock().map_or((false, false, false), |r| {
        (
            r.boxed.contains(&addr),
            r.types.contains(&addr),
            r.custom_insts.contains(&addr),
        )
    });

    if is_boxed {
        let b = unsafe { &*(ptr as *const PycBoxedObj) };
        return PyVal::from_bits(b.val_bits);
    }
    if is_type {
        return wrap_custom_type(ptr as *mut PycPyTypeObject);
    }
    if is_custom {
        unsafe { pyc_Py_IncRef(ptr) };
        return wrap_custom_instance(ptr);
    }
    PyVal::NONE
}

pub(crate) unsafe fn ptr_to_pyval_owned(ptr: *mut PycPyObject) -> PyVal {
    if ptr.is_null() {
        return PyVal::NONE;
    }
    let addr = ptr as usize;
    let (is_boxed, is_type, is_custom) = registry().lock().map_or((false, false, false), |r| {
        (
            r.boxed.contains(&addr),
            r.types.contains(&addr),
            r.custom_insts.contains(&addr),
        )
    });
    if is_boxed {
        let val = PyVal::from_bits(unsafe { (*(ptr as *const PycBoxedObj)).val_bits });
        inc_ref(val);
        unsafe { pyc_Py_DecRef(ptr) };
        return val;
    }
    if is_type {
        return wrap_custom_type(ptr as *mut PycPyTypeObject);
    }
    if is_custom {
        return wrap_custom_instance(ptr);
    }
    PyVal::NONE
}

fn invoke_c_method(
    self_ptr: usize,
    meth_addr: usize,
    flags: c_int,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> PyVal {
    with_capi_frame(|| {
        let self_obj = self_ptr as *mut PycPyObject;
        let res_ptr = if (flags & METH_FASTCALL) != 0 {
            abi3_ext::invoke_fastcall_method(self_obj, meth_addr, flags, args, kw)
        } else if (flags & METH_NOARGS) != 0 {
            let f: PyCFunction = unsafe { std::mem::transmute(meth_addr) };
            unsafe { f(self_obj, std::ptr::null_mut()) }
        } else if (flags & METH_O) != 0 {
            let arg = args.first().copied().unwrap_or(PyVal::NONE);
            let a_ptr = box_pyval(arg);
            let f: PyCFunction = unsafe { std::mem::transmute(meth_addr) };
            let r = unsafe { f(self_obj, a_ptr) };
            unsafe { pyc_Py_DecRef(a_ptr) };
            r
        } else {
            let tup_val = pyc_rt::heap::alloc(PycObj::Tuple(args.to_vec()));
            let tup_ptr = box_pyval(tup_val);
            let r = if (flags & METH_KEYWORDS) != 0 {
                let kw_ptr = if kw.is_empty() {
                    std::ptr::null_mut()
                } else {
                    let dv = pyc_rt::heap::make_str_dict(kw);
                    box_pyval(dv)
                };
                let f: PyCFunctionWithKw = unsafe { std::mem::transmute(meth_addr) };
                let r = unsafe { f(self_obj, tup_ptr, kw_ptr) };
                if !kw_ptr.is_null() {
                    unsafe { pyc_Py_DecRef(kw_ptr) };
                }
                r
            } else {
                let f: PyCFunction = unsafe { std::mem::transmute(meth_addr) };
                unsafe { f(self_obj, tup_ptr) }
            };
            unsafe { pyc_Py_DecRef(tup_ptr) };
            r
        };

        if res_ptr.is_null() {
            if !ops::has_exc() {
                return pyc_rt::heap::raise_msg(
                    "SystemError",
                    "C function returned NULL without exception",
                );
            }
            return PyVal::NONE;
        }
        unsafe { ptr_to_pyval_owned(res_ptr) }
    })
}

pub(crate) fn wrap_custom_type(ty: *mut PycPyTypeObject) -> PyVal {
    let ty_addr = ty as usize;
    let type_name = unsafe {
        if (*ty).tp_name.is_null() {
            "CType".to_owned()
        } else {
            CStr::from_ptr((*ty).tp_name).to_string_lossy().into_owned()
        }
    };
    let short_name = type_name
        .rsplit('.')
        .next()
        .unwrap_or(&type_name)
        .to_owned();
    let call_fn = make_fn("__call__", move |args, kw| {
        with_capi_frame(|| {
            let ty_ptr = ty_addr as *mut PycPyTypeObject;
            let tup_val = pyc_rt::heap::alloc(PycObj::Tuple(args.to_vec()));
            let tup_ptr = box_pyval(tup_val);
            let kw_ptr = if kw.is_empty() {
                std::ptr::null_mut()
            } else {
                let dv = pyc_rt::heap::make_str_dict(kw);
                box_pyval(dv)
            };

            let inst = unsafe {
                if let Some(tp_new) = (*ty_ptr).tp_new {
                    tp_new(ty_ptr, tup_ptr, kw_ptr)
                } else {
                    pyc_PyType_GenericAlloc(ty_ptr, 0)
                }
            };
            if !inst.is_null() {
                if let Some(tp_init) = unsafe { (*ty_ptr).tp_init } {
                    let rc = unsafe { tp_init(inst, tup_ptr, kw_ptr) };
                    if rc < 0 {
                        unsafe {
                            pyc_Py_DecRef(inst);
                            pyc_Py_DecRef(tup_ptr);
                            if !kw_ptr.is_null() {
                                pyc_Py_DecRef(kw_ptr);
                            }
                        }
                        return PyVal::NONE;
                    }
                }
            }
            unsafe {
                pyc_Py_DecRef(tup_ptr);
                if !kw_ptr.is_null() {
                    pyc_Py_DecRef(kw_ptr);
                }
            }
            if inst.is_null() {
                return PyVal::NONE;
            }
            wrap_custom_instance(inst)
        })
    });
    let inst_check = make_fn("__instancecheck__", move |args, _| {
        let Some(&obj) = args.first() else {
            return PyVal::FALSE;
        };
        if let Some(ptr) = extract_custom_inst_ptr(obj) {
            let ob_ty = unsafe { (*(ptr as *const PycPyObject)).ob_type as usize };
            return PyVal::from_bool(ob_ty == ty_addr);
        }
        PyVal::FALSE
    });
    let name_val = pyc_rt::heap::make_str(short_name);
    let repr_s = format!("<class '{type_name}'>");
    let repr_fn = make_fn("__repr__", move |_, _| {
        pyc_rt::heap::make_str(repr_s.clone())
    });

    with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: format!("type({type_name})"),
            attrs: vec![
                ("__call__".to_owned(), call_fn),
                ("__instancecheck__".to_owned(), inst_check),
                ("__name__".to_owned(), name_val),
                ("__repr__".to_owned(), repr_fn),
            ],
            payload: NativePayload(Arc::new(ty_addr)),
        })
    })
}

fn wrap_custom_instance(inst: *mut PycPyObject) -> PyVal {
    let addr = inst as usize;
    let ty = unsafe { (*inst).ob_type };
    let type_name = if ty.is_null() || unsafe { (*ty).tp_name.is_null() } {
        "CInstance".to_owned()
    } else {
        unsafe { CStr::from_ptr((*ty).tp_name) }
            .to_string_lossy()
            .into_owned()
    };

    let mut attrs: Vec<(String, PyVal)> = Vec::new();

    if !ty.is_null() {
        // Bind `tp_methods`
        let mut mp = unsafe { (*ty).tp_methods };
        while !mp.is_null() && unsafe { !(*mp).ml_name.is_null() } {
            let mname = unsafe { CStr::from_ptr((*mp).ml_name) }
                .to_string_lossy()
                .into_owned();
            if let Some(meth) = unsafe { (*mp).ml_meth } {
                let maddr = meth as usize;
                let flags = unsafe { (*mp).ml_flags };
                let f = make_fn(&mname, move |args, kw| {
                    invoke_c_method(addr, maddr, flags, args, kw)
                });
                attrs.push((mname, f));
            }
            mp = unsafe { mp.add(1) };
        }

        // Phase 36: `tp_members` + `tp_getset` dynamic descriptor attributes
        let mut members_meta: Vec<(String, c_int, isize, c_int)> = Vec::new();
        let mut memp = unsafe { (*ty).tp_members };
        while !memp.is_null() && unsafe { !(*memp).name.is_null() } {
            let mname = unsafe { CStr::from_ptr((*memp).name) }
                .to_string_lossy()
                .into_owned();
            members_meta.push((
                mname,
                unsafe { (*memp).kind },
                unsafe { (*memp).offset },
                unsafe { (*memp).flags },
            ));
            memp = unsafe { memp.add(1) };
        }
        let mut getset_meta: Vec<(String, usize, usize, usize)> = Vec::new();
        let mut gsp = unsafe { (*ty).tp_getset };
        while !gsp.is_null() && unsafe { !(*gsp).name.is_null() } {
            let gname = unsafe { CStr::from_ptr((*gsp).name) }
                .to_string_lossy()
                .into_owned();
            let g_addr = unsafe { (*gsp).get }.map_or(0, |f| f as usize);
            let s_addr = unsafe { (*gsp).set }.map_or(0, |f| f as usize);
            let clos = unsafe { (*gsp).closure as usize };
            getset_meta.push((gname, g_addr, s_addr, clos));
            gsp = unsafe { gsp.add(1) };
        }
        if !members_meta.is_empty() || !getset_meta.is_empty() {
            let m_arc = Arc::new(members_meta);
            let gs_arc = Arc::new(getset_meta);
            let tname_ga = type_name.clone();
            let m1 = Arc::clone(&m_arc);
            let g1 = Arc::clone(&gs_arc);
            attrs.push((
                "__getattr__".to_owned(),
                make_fn("__getattr__", move |args, _| {
                    let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
                    if let Some((_, kind, offset, _)) = m1.iter().find(|(n, ..)| n == &attr) {
                        return unsafe {
                            abi3_ext::read_c_member(addr as *const u8, *kind, *offset)
                        };
                    }
                    if let Some((_, g_addr, _, clos)) = g1.iter().find(|(n, ..)| n == &attr) {
                        if *g_addr == 0 {
                            return pyc_rt::heap::raise_msg(
                                "AttributeError",
                                format!("unreadable attribute '{attr}'"),
                            );
                        }
                        return with_capi_frame(|| {
                            let getter: abi3_ext::GetterFunc =
                                unsafe { std::mem::transmute(*g_addr) };
                            let r =
                                unsafe { getter(addr as *mut PycPyObject, *clos as *mut c_void) };
                            if r.is_null() {
                                PyVal::NONE
                            } else {
                                unsafe { ptr_to_pyval_owned(r) }
                            }
                        });
                    }
                    pyc_rt::heap::raise_msg(
                        "AttributeError",
                        format!("'{tname_ga}' object has no attribute '{attr}'"),
                    )
                }),
            ));
            let tname_sa = type_name.clone();
            attrs.push((
                "__setattr__".to_owned(),
                make_fn("__setattr__", move |args, _| {
                    if args.len() < 2 {
                        return PyVal::NONE;
                    }
                    let attr = fmt::py_str(args[0]);
                    let val = args[1];
                    if let Some((_, kind, offset, flags)) = m_arc.iter().find(|(n, ..)| n == &attr)
                    {
                        unsafe {
                            abi3_ext::write_c_member(addr as *mut u8, *kind, *offset, *flags, val);
                        }
                        return PyVal::NONE;
                    }
                    if let Some((_, _, s_addr, clos)) = gs_arc.iter().find(|(n, ..)| n == &attr) {
                        if *s_addr == 0 {
                            return pyc_rt::heap::raise_msg(
                                "AttributeError",
                                format!(
                                    "attribute '{attr}' of '{tname_sa}' objects is not writable"
                                ),
                            );
                        }
                        with_capi_frame(|| {
                            let setter: abi3_ext::SetterFunc =
                                unsafe { std::mem::transmute(*s_addr) };
                            let vp = box_pyval(val);
                            let _ = unsafe {
                                setter(addr as *mut PycPyObject, vp, *clos as *mut c_void)
                            };
                            unsafe { pyc_Py_DecRef(vp) };
                        });
                        return PyVal::NONE;
                    }
                    pyc_rt::heap::raise_msg(
                        "AttributeError",
                        format!("'{tname_sa}' object has no attribute '{attr}'"),
                    )
                }),
            ));
        }

        // `tp_str` / `tp_repr`
        if let Some(f_str) = unsafe { (*ty).tp_str } {
            let fa = f_str as usize;
            attrs.push((
                "__str__".to_owned(),
                make_fn("__str__", move |_, _| {
                    with_capi_frame(|| {
                        let f: ReprFunc = unsafe { std::mem::transmute(fa) };
                        let r = unsafe { f(addr as *mut PycPyObject) };
                        unsafe { ptr_to_pyval_owned(r) }
                    })
                }),
            ));
        }
        if let Some(f_repr) = unsafe { (*ty).tp_repr } {
            let fa = f_repr as usize;
            attrs.push((
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| {
                    with_capi_frame(|| {
                        let f: ReprFunc = unsafe { std::mem::transmute(fa) };
                        let r = unsafe { f(addr as *mut PycPyObject) };
                        unsafe { ptr_to_pyval_owned(r) }
                    })
                }),
            ));
        }

        // Phase 36: `tp_call`, `tp_iter`, `tp_iternext`, `tp_richcompare`, `tp_hash`
        if let Some(f_call) = unsafe { (*ty).tp_call } {
            let fa = f_call as usize;
            attrs.push((
                "__call__".to_owned(),
                make_fn("__call__", move |args, kw| {
                    with_capi_frame(|| {
                        let tup = box_pyval(pyc_rt::heap::alloc(PycObj::Tuple(args.to_vec())));
                        let kwp = if kw.is_empty() {
                            std::ptr::null_mut()
                        } else {
                            box_pyval(pyc_rt::heap::make_str_dict(kw))
                        };
                        let f: abi3_ext::TernaryFunc = unsafe { std::mem::transmute(fa) };
                        let r = unsafe { f(addr as *mut PycPyObject, tup, kwp) };
                        unsafe {
                            pyc_Py_DecRef(tup);
                            if !kwp.is_null() {
                                pyc_Py_DecRef(kwp);
                            }
                        }
                        if r.is_null() {
                            PyVal::NONE
                        } else {
                            unsafe { ptr_to_pyval_owned(r) }
                        }
                    })
                }),
            ));
        }
        if let Some(f_iter) = unsafe { (*ty).tp_iter } {
            let fa = f_iter as usize;
            attrs.push((
                "__iter__".to_owned(),
                make_fn("__iter__", move |_, _| {
                    with_capi_frame(|| {
                        let f: UnaryFunc = unsafe { std::mem::transmute(fa) };
                        let r = unsafe { f(addr as *mut PycPyObject) };
                        if r.is_null() {
                            PyVal::NONE
                        } else {
                            unsafe { ptr_to_pyval_owned(r) }
                        }
                    })
                }),
            ));
        }
        if let Some(f_next) = unsafe { (*ty).tp_iternext } {
            let fa = f_next as usize;
            attrs.push((
                "__next__".to_owned(),
                make_fn("__next__", move |_, _| {
                    with_capi_frame(|| {
                        let f: UnaryFunc = unsafe { std::mem::transmute(fa) };
                        let r = unsafe { f(addr as *mut PycPyObject) };
                        if r.is_null() {
                            if !ops::has_exc() {
                                return pyc_rt::heap::raise_msg("StopIteration", "");
                            }
                            return PyVal::NONE;
                        }
                        unsafe { ptr_to_pyval_owned(r) }
                    })
                }),
            ));
        }
        if let Some(f_rcmp) = unsafe { (*ty).tp_richcompare } {
            let fa = f_rcmp as usize;
            for (dunder, opid) in [
                ("__lt__", 0 as c_int),
                ("__le__", 1),
                ("__eq__", 2),
                ("__ne__", 3),
                ("__gt__", 4),
                ("__ge__", 5),
            ] {
                attrs.push((
                    dunder.to_owned(),
                    make_fn(dunder, move |args, _| {
                        let Some(&rhs) = args.first() else {
                            return with_rt(|rt| rt.not_implemented);
                        };
                        with_capi_frame(|| {
                            let rp = box_pyval(rhs);
                            let f: abi3_ext::RichCmpFunc = unsafe { std::mem::transmute(fa) };
                            let r = unsafe { f(addr as *mut PycPyObject, rp, opid) };
                            unsafe { pyc_Py_DecRef(rp) };
                            if r.is_null() {
                                PyVal::NONE
                            } else {
                                unsafe { ptr_to_pyval_owned(r) }
                            }
                        })
                    }),
                ));
            }
        }
        if let Some(f_hash) = unsafe { (*ty).tp_hash } {
            let fa = f_hash as usize;
            attrs.push((
                "__hash__".to_owned(),
                make_fn("__hash__", move |_, _| {
                    let f: abi3_ext::HashFunc = unsafe { std::mem::transmute(fa) };
                    let h = unsafe { f(addr as *mut PycPyObject) };
                    pyc_rt::heap::make_int(h as i64)
                }),
            ));
        }

        // `tp_as_number`
        let num = unsafe { (*ty).tp_as_number };
        if !num.is_null() {
            let mut add_bin = |dunder: &str, opt: Option<BinaryFunc>| {
                if let Some(bf) = opt {
                    let fa = bf as usize;
                    attrs.push((
                        dunder.to_owned(),
                        make_fn(dunder, move |args, _| {
                            let Some(&rhs) = args.first() else {
                                return with_rt(|rt| rt.not_implemented);
                            };
                            with_capi_frame(|| {
                                let rp = box_pyval(rhs);
                                let f: BinaryFunc = unsafe { std::mem::transmute(fa) };
                                let res = unsafe { f(addr as *mut PycPyObject, rp) };
                                unsafe { pyc_Py_DecRef(rp) };
                                if res.is_null() {
                                    return PyVal::NONE;
                                }
                                unsafe { ptr_to_pyval_owned(res) }
                            })
                        }),
                    ));
                }
            };
            let (nb_add, nb_sub, nb_mul, nb_rem, nb_tdiv, nb_fdiv, nb_neg, nb_pos) = unsafe {
                (
                    (*num).nb_add,
                    (*num).nb_subtract,
                    (*num).nb_multiply,
                    (*num).nb_remainder,
                    (*num).nb_true_divide,
                    (*num).nb_floor_divide,
                    (*num).nb_negative,
                    (*num).nb_positive,
                )
            };
            add_bin("__add__", nb_add);
            add_bin("__sub__", nb_sub);
            add_bin("__mul__", nb_mul);
            add_bin("__mod__", nb_rem);
            add_bin("__truediv__", nb_tdiv);
            add_bin("__floordiv__", nb_fdiv);
            if let Some(uf) = nb_neg {
                let fa = uf as usize;
                attrs.push((
                    "__neg__".to_owned(),
                    make_fn("__neg__", move |_, _| {
                        with_capi_frame(|| {
                            let f: UnaryFunc = unsafe { std::mem::transmute(fa) };
                            let res = unsafe { f(addr as *mut PycPyObject) };
                            unsafe { ptr_to_pyval_owned(res) }
                        })
                    }),
                ));
            }
            if let Some(uf) = nb_pos {
                let fa = uf as usize;
                attrs.push((
                    "__pos__".to_owned(),
                    make_fn("__pos__", move |_, _| {
                        with_capi_frame(|| {
                            let f: UnaryFunc = unsafe { std::mem::transmute(fa) };
                            let res = unsafe { f(addr as *mut PycPyObject) };
                            unsafe { ptr_to_pyval_owned(res) }
                        })
                    }),
                ));
            }
        }

        // `tp_as_sequence`
        let seq = unsafe { (*ty).tp_as_sequence };
        if !seq.is_null() {
            if let Some(lf) = unsafe { (*seq).sq_length } {
                let fa = lf as usize;
                attrs.push((
                    "__len__".to_owned(),
                    make_fn("__len__", move |_, _| {
                        let f: LenFunc = unsafe { std::mem::transmute(fa) };
                        let n = unsafe { f(addr as *mut PycPyObject) };
                        pyc_rt::heap::make_int(n as i64)
                    }),
                ));
            }
            if let Some(gf) = unsafe { (*seq).sq_item } {
                let fa = gf as usize;
                attrs.push((
                    "__getitem__".to_owned(),
                    make_fn("__getitem__", move |args, _| {
                        let Some(idx) = args.first().and_then(|&x| pyc_rt::heap::as_i64(x)) else {
                            return pyc_rt::heap::raise_msg(
                                "TypeError",
                                "sequence index must be int",
                            );
                        };
                        with_capi_frame(|| {
                            let f: SsizeArgFunc = unsafe { std::mem::transmute(fa) };
                            let res = unsafe { f(addr as *mut PycPyObject, idx as isize) };
                            unsafe { ptr_to_pyval_owned(res) }
                        })
                    }),
                ));
            }
        }

        // `tp_as_mapping`
        let map = unsafe { (*ty).tp_as_mapping };
        if !map.is_null() {
            if let Some(lf) = unsafe { (*map).mp_length } {
                let fa = lf as usize;
                attrs.push((
                    "__len__".to_owned(),
                    make_fn("__len__", move |_, _| {
                        let f: LenFunc = unsafe { std::mem::transmute(fa) };
                        let n = unsafe { f(addr as *mut PycPyObject) };
                        pyc_rt::heap::make_int(n as i64)
                    }),
                ));
            }
            if let Some(gf) = unsafe { (*map).mp_subscript } {
                let fa = gf as usize;
                attrs.push((
                    "__getitem__".to_owned(),
                    make_fn("__getitem__", move |args, _| {
                        let Some(&k) = args.first() else {
                            return PyVal::NONE;
                        };
                        with_capi_frame(|| {
                            let kp = box_pyval(k);
                            let f: BinaryFunc = unsafe { std::mem::transmute(fa) };
                            let res = unsafe { f(addr as *mut PycPyObject, kp) };
                            unsafe { pyc_Py_DecRef(kp) };
                            unsafe { ptr_to_pyval_owned(res) }
                        })
                    }),
                ));
            }
            if let Some(sf) = unsafe { (*map).mp_ass_subscript } {
                let fa = sf as usize;
                attrs.push((
                    "__setitem__".to_owned(),
                    make_fn("__setitem__", move |args, _| {
                        if args.len() < 2 {
                            return PyVal::NONE;
                        }
                        with_capi_frame(|| {
                            let kp = box_pyval(args[0]);
                            let vp = box_pyval(args[1]);
                            let f: ObjObjArgProc = unsafe { std::mem::transmute(fa) };
                            let _ = unsafe { f(addr as *mut PycPyObject, kp, vp) };
                            unsafe {
                                pyc_Py_DecRef(kp);
                                pyc_Py_DecRef(vp);
                            }
                            PyVal::NONE
                        })
                    }),
                ));
            }
        }
    }

    with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name,
            attrs,
            payload: NativePayload(Arc::new(CustomCInstHandle { ptr: addr })),
        })
    })
}

/// Clean-room native Buffer Protocol acquisition (`Py_buffer` without `libpython`).
fn acquire_native_buffer(obj: PyVal) -> Option<PyBufferView> {
    let addr = extract_custom_inst_ptr(obj)?;
    let ptr = addr as *mut PycPyObject;
    let mut buf = PycPyBuffer::default();
    if unsafe { pyc_PyObject_GetBuffer(ptr, &mut buf, PYBUF_FULL_RO) } != 0 {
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
    let suboffsets = if !buf.suboffsets.is_null() && ndim > 0 {
        unsafe { std::slice::from_raw_parts(buf.suboffsets, ndim) }.to_vec()
    } else {
        Vec::new()
    };
    let bytes_copy = if pyc_rt::hooks::buffer_copy_wanted() && !buf.buf.is_null() && len > 0 {
        unsafe { std::slice::from_raw_parts(buf.buf.cast::<u8>(), len) }.to_vec()
    } else {
        Vec::new()
    };
    let raw_ptr = buf.buf as usize;
    let readonly = buf.readonly != 0;
    unsafe { pyc_PyBuffer_Release(&mut buf) };
    Some(PyBufferView {
        ptr: raw_ptr,
        len,
        itemsize,
        ndim: ndim.max(1),
        format,
        shape,
        strides,
        suboffsets,
        readonly,
        bytes_copy,
    })
}

// =========================================================================
// Exported `pyc_Py*` Clean-Room Stable ABI (`abi3`) + Core C-API Symbols
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_Py_None() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_val(PyVal::NONE)) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_Py_True() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_val(PyVal::TRUE)) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_Py_False() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_val(PyVal::FALSE)) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_Exception() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("Exception")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_ValueError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("ValueError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_TypeError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("TypeError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_RuntimeError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("RuntimeError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_ZeroDivisionError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("ZeroDivisionError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_IndexError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("IndexError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyExc_KeyError() -> *mut PycPyObject {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| make_immortal_exc("KeyError")) as *mut PycPyObject
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_Py_IncRef(o: *mut PycPyObject) {
    if o.is_null() {
        return;
    }
    let rc = unsafe { (*o).ob_refcnt };
    if rc < IMMORTAL_REFCNT / 2 {
        unsafe { (*o).ob_refcnt = rc + 1 };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_Py_DecRef(o: *mut PycPyObject) {
    if o.is_null() {
        return;
    }
    let rc = unsafe { (*o).ob_refcnt };
    if rc >= IMMORTAL_REFCNT / 2 {
        return;
    }
    let next = rc - 1;
    unsafe { (*o).ob_refcnt = next };
    if next > 0 {
        return;
    }

    let addr = o as usize;
    let (was_boxed, was_custom) = registry().lock().map_or((false, false), |mut r| {
        (r.boxed.remove(&addr), r.custom_insts.remove(&addr))
    });

    if was_boxed {
        let bx = unsafe { Box::from_raw(o as *mut PycBoxedObj) };
        if !bx.cstr_cache.is_null() {
            unsafe { free(bx.cstr_cache.cast()) };
        }
        dec_ref(PyVal::from_bits(bx.val_bits));
    } else if was_custom {
        let ty = unsafe { (*o).ob_type };
        if !ty.is_null() {
            if let Some(dealloc) = unsafe { (*ty).tp_dealloc } {
                unsafe { dealloc(o) };
                return;
            }
            if let Some(tp_free) = unsafe { (*ty).tp_free } {
                unsafe { tp_free(o.cast()) };
                return;
            }
        }
        unsafe { free(o.cast()) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyType_Ready(ty: *mut PycPyTypeObject) -> c_int {
    if ty.is_null() {
        return -1;
    }
    unsafe {
        if (*ty).tp_alloc.is_none() {
            (*ty).tp_alloc = Some(pyc_PyType_GenericAlloc);
        }
        if (*ty).tp_free.is_none() {
            (*ty).tp_free = Some(pyc_PyObject_Free);
        }
    }
    if let Ok(mut reg) = registry().lock() {
        reg.types.insert(ty as usize);
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyType_GenericAlloc(
    ty: *mut PycPyTypeObject,
    nitems: isize,
) -> *mut PycPyObject {
    if ty.is_null() {
        return std::ptr::null_mut();
    }
    let size = unsafe {
        (*ty)
            .tp_basicsize
            .max(std::mem::size_of::<PycPyObject>() as isize)
            + nitems.max(0) * (*ty).tp_itemsize.max(0)
    } as usize;
    let mem = unsafe { calloc(1, size) } as *mut PycPyObject;
    if mem.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        (*mem).ob_refcnt = 1;
        (*mem).ob_type = ty;
    }
    if let Ok(mut reg) = registry().lock() {
        reg.custom_insts.insert(mem as usize);
    }
    mem
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_Free(p: *mut c_void) {
    if !p.is_null() {
        unsafe { free(p) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_Create2(
    def: *mut PycModuleDef,
    _apiver: c_int,
) -> *mut PycPyObject {
    if def.is_null() {
        return std::ptr::null_mut();
    }
    let name = if unsafe { (*def).m_name.is_null() } {
        "c_ext".to_owned()
    } else {
        unsafe { CStr::from_ptr((*def).m_name) }
            .to_string_lossy()
            .into_owned()
    };

    let name_val = pyc_rt::heap::make_str(name.clone());
    inc_ref(name_val);
    let mut attrs: Vec<(String, PyVal)> = vec![("__name__".to_owned(), name_val)];
    let mod_val = with_rt_mut(|rt| {
        rt.alloc(PycObj::Module {
            name: name.clone(),
            attrs: pyc_rt::OrderedAttrMap::from_vec(attrs.clone()),
        })
    });
    let mod_bits = mod_val.to_bits();
    let mod_ptr = box_pyval(mod_val);

    let mut mp = unsafe { (*def).m_methods };
    while !mp.is_null() && unsafe { !(*mp).ml_name.is_null() } {
        let mname = unsafe { CStr::from_ptr((*mp).ml_name) }
            .to_string_lossy()
            .into_owned();
        if let Some(meth) = unsafe { (*mp).ml_meth } {
            let maddr = meth as usize;
            let flags = unsafe { (*mp).ml_flags };
            let f = make_fn(&mname, move |args, kw| {
                let sp = box_pyval(PyVal::from_bits(mod_bits));
                let r = invoke_c_method(sp as usize, maddr, flags, args, kw);
                unsafe { pyc_Py_DecRef(sp) };
                r
            });
            attrs.push((mname, f));
        }
        mp = unsafe { mp.add(1) };
    }

    if let Some(id) = mod_val.as_obj() {
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PycObj::Module { attrs: ma, .. } = o {
                *ma = pyc_rt::OrderedAttrMap::from_vec(attrs);
            }
        });
    }
    abi3_ext::register_module_meta(mod_val, def, name);
    mod_ptr
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_AddObject(
    m: *mut PycPyObject,
    name: *const c_char,
    val: *mut PycPyObject,
) -> c_int {
    if m.is_null() || name.is_null() || val.is_null() {
        return -1;
    }
    let mval = unsafe { ptr_to_pyval_borrowed(m) };
    let vval = unsafe { ptr_to_pyval_owned(val) };
    inc_ref(vval);
    let k = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    if let Some(id) = mval.as_obj() {
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PycObj::Module { attrs, .. } = o {
                let _ = attrs.set(k, vval);
            }
        });
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_AddIntConstant(
    m: *mut PycPyObject,
    name: *const c_char,
    val: c_long,
) -> c_int {
    let o = pyc_PyLong_FromLong(val);
    unsafe { pyc_PyModule_AddObject(m, name, o) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyModule_AddStringConstant(
    m: *mut PycPyObject,
    name: *const c_char,
    val: *const c_char,
) -> c_int {
    let o = unsafe { pyc_PyUnicode_FromString(val) };
    unsafe { pyc_PyModule_AddObject(m, name, o) }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyLong_FromLong(v: c_long) -> *mut PycPyObject {
    let pv = pyc_rt::heap::make_int(v);
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyLong_FromLongLong(v: c_longlong) -> *mut PycPyObject {
    let pv = pyc_rt::heap::make_int(v);
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyLong_AsLongLong(o: *mut PycPyObject) -> c_longlong {
    let pv = unsafe { ptr_to_pyval_borrowed(o) };
    if let Some(n) = pyc_rt::heap::as_i64(pv) {
        return n;
    }
    with_rt_mut(|rt| {
        let _ = rt.raise_msg("TypeError", "an integer is required");
    });
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyLong_AsLong(o: *mut PycPyObject) -> c_long {
    unsafe { pyc_PyLong_AsLongLong(o) as c_long }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyFloat_FromDouble(v: c_double) -> *mut PycPyObject {
    box_pyval(PyVal::from_float(v))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyFloat_AsDouble(o: *mut PycPyObject) -> c_double {
    let pv = unsafe { ptr_to_pyval_borrowed(o) };
    if let Some(f) = pv.as_float() {
        return f;
    }
    if let Some(i) = pyc_rt::heap::as_i64(pv) {
        return i as f64;
    }
    with_rt_mut(|rt| {
        let _ = rt.raise_msg("TypeError", "must be real number");
    });
    -1.0
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyBool_FromLong(v: c_long) -> *mut PycPyObject {
    box_pyval(PyVal::from_bool(v != 0))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_FromString(s: *const c_char) -> *mut PycPyObject {
    if s.is_null() {
        return pyc_Py_None();
    }
    let txt = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
    let pv = pyc_rt::heap::make_str(txt);
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_FromStringAndSize(
    s: *const c_char,
    len: isize,
) -> *mut PycPyObject {
    if s.is_null() || len <= 0 {
        let pv = pyc_rt::heap::make_str(String::new());
        return box_pyval(pv);
    }
    let slice = unsafe { std::slice::from_raw_parts(s.cast::<u8>(), len as usize) };
    let txt = String::from_utf8_lossy(slice).into_owned();
    let pv = pyc_rt::heap::make_str(txt);
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_AsUTF8AndSize(
    o: *mut PycPyObject,
    size: *mut isize,
) -> *const c_char {
    if o.is_null() {
        return std::ptr::null();
    }
    let is_boxed = registry()
        .lock()
        .is_ok_and(|r| r.boxed.contains(&(o as usize)));
    if !is_boxed {
        with_rt_mut(|rt| {
            let _ = rt.raise_msg("TypeError", "expected str");
        });
        return std::ptr::null();
    }
    let bx = unsafe { &mut *(o as *mut PycBoxedObj) };
    if bx.cstr_cache.is_null() {
        let pv = PyVal::from_bits(bx.val_bits);
        let maybe_s = with_rt(|_rt| {
            pv.as_obj().and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PycObj::Str(s) => Some(s.to_owned_string()),
                    _ => None,
                }))
                .flatten()
            })
        });
        let Some(s) = maybe_s else {
            with_rt_mut(|rt| {
                let _ = rt.raise_msg("TypeError", "expected str");
            });
            return std::ptr::null();
        };
        bx.cstr_len = s.len() as isize;
        let mem = unsafe { calloc(1, s.len() + 1) } as *mut c_char;
        if mem.is_null() {
            return std::ptr::null();
        }
        unsafe { std::ptr::copy_nonoverlapping(s.as_ptr().cast::<c_char>(), mem, s.len()) };
        bx.cstr_cache = mem;
    }
    if !size.is_null() {
        unsafe { *size = bx.cstr_len };
    }
    bx.cstr_cache
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_AsUTF8(o: *mut PycPyObject) -> *const c_char {
    unsafe { pyc_PyUnicode_AsUTF8AndSize(o, std::ptr::null_mut()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBytes_FromStringAndSize(
    s: *const c_char,
    len: isize,
) -> *mut PycPyObject {
    let bytes = if s.is_null() || len <= 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(s.cast::<u8>(), len as usize) }.to_vec()
    };
    let pv = pyc_rt::heap::alloc(PycObj::Bytes(bytes));
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBytes_AsStringAndSize(
    o: *mut PycPyObject,
    buf: *mut *mut c_char,
    len: *mut isize,
) -> c_int {
    let is_boxed = registry()
        .lock()
        .is_ok_and(|r| r.boxed.contains(&(o as usize)));
    if !is_boxed {
        return -1;
    }
    let bx = unsafe { &mut *(o as *mut PycBoxedObj) };
    if bx.cstr_cache.is_null() {
        let pv = PyVal::from_bits(bx.val_bits);
        let maybe_b = with_rt(|_rt| {
            pv.as_obj().and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PycObj::Bytes(b) => Some(b.clone()),
                    _ => None,
                }))
                .flatten()
            })
        });
        let Some(mut b) = maybe_b else {
            return -1;
        };
        bx.cstr_len = b.len() as isize;
        b.push(0);
        // SAFETY: replace interior NUL only if converting to CString; allocate raw buffer directly instead.
        let mem = unsafe { calloc(1, b.len()) } as *mut c_char;
        if mem.is_null() {
            return -1;
        }
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().cast::<c_char>(), mem, b.len()) };
        bx.cstr_cache = mem;
    }
    if !buf.is_null() {
        unsafe { *buf = bx.cstr_cache };
    }
    if !len.is_null() {
        unsafe { *len = bx.cstr_len };
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyList_New(len: isize) -> *mut PycPyObject {
    let n = len.max(0) as usize;
    let pv = pyc_rt::heap::make_list(vec![PyVal::NONE; n]);
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyList_Size(lst: *mut PycPyObject) -> isize {
    let pv = unsafe { ptr_to_pyval_borrowed(lst) };
    with_rt(|_rt| {
        pv.as_obj()
            .and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PycObj::List(xs) => Some(xs.len() as isize),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or(-1)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyList_GetItem(lst: *mut PycPyObject, idx: isize) -> *mut PycPyObject {
    let pv = unsafe { ptr_to_pyval_borrowed(lst) };
    let item = with_rt_mut(|rt| {
        if idx < 0 {
            return None;
        }
        pv.as_obj().and_then(|id| rt.list_get(id, idx as usize))
    });
    match item {
        Some(v) => make_borrowed(v),
        None => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyList_SetItem(
    lst: *mut PycPyObject,
    idx: isize,
    item: *mut PycPyObject,
) -> c_int {
    let pv = unsafe { ptr_to_pyval_borrowed(lst) };
    let iv = unsafe { ptr_to_pyval_owned(item) };
    let (ok, old) = with_rt_mut(|rt| {
        if let Some(id) = pv.as_obj()
            && let Some(PycObj::List(xs)) = &pyc_rt::arena::snap(id)
            && idx >= 0
            && (idx as usize) < xs.len()
        {
            let old = rt.list_set(id, idx as usize, iv);
            return (true, old);
        }
        (false, None)
    });
    if let Some(ov) = old {
        dec_ref(ov);
    }
    if ok { 0 } else { -1 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyList_Append(lst: *mut PycPyObject, item: *mut PycPyObject) -> c_int {
    let pv = unsafe { ptr_to_pyval_borrowed(lst) };
    let iv = unsafe { ptr_to_pyval_borrowed(item) };
    with_rt_mut(|rt| {
        if let Some(id) = pv.as_obj()
            && pyc_rt::arena::with_obj(id, |o| matches!(o, PycObj::List(_))).unwrap_or(false)
        {
            rt.list_push(id, iv);
            return 0;
        }
        -1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyTuple_New(len: isize) -> *mut PycPyObject {
    let n = len.max(0) as usize;
    let pv = pyc_rt::heap::alloc(PycObj::Tuple(vec![PyVal::NONE; n]));
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyTuple_Size(tup: *mut PycPyObject) -> isize {
    let pv = unsafe { ptr_to_pyval_borrowed(tup) };
    with_rt(|_rt| {
        pv.as_obj()
            .and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PycObj::Tuple(xs) => Some(xs.len() as isize),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or(-1)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyTuple_GetItem(
    tup: *mut PycPyObject,
    idx: isize,
) -> *mut PycPyObject {
    let pv = unsafe { ptr_to_pyval_borrowed(tup) };
    let item = with_rt(|_rt| {
        pv.as_obj().and_then(|id| {
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PycObj::Tuple(xs) if idx >= 0 && (idx as usize) < xs.len() => {
                    Some(xs[idx as usize])
                }
                _ => None,
            }))
            .flatten()
        })
    });
    match item {
        Some(v) => make_borrowed(v),
        None => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyTuple_SetItem(
    tup: *mut PycPyObject,
    idx: isize,
    item: *mut PycPyObject,
) -> c_int {
    let pv = unsafe { ptr_to_pyval_borrowed(tup) };
    let iv = unsafe { ptr_to_pyval_owned(item) };
    // Tuples are immutable arena objects (lock-free reads), so `PyTuple_SetItem` on a freshly
    // created tuple rebuilds the tuple and rebinds the boxed handle's value bits in place.
    let Some(id) = pv.as_obj() else {
        return -1;
    };
    let Some(mut xs) = pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::Tuple(xs) => Some(xs.clone()),
        _ => None,
    })
    .flatten() else {
        return -1;
    };
    if idx < 0 || (idx as usize) >= xs.len() {
        return -1;
    }
    xs[idx as usize] = iv;
    let new_tup = pyc_rt::heap::alloc(PycObj::Tuple(xs));
    // The tuple now owns its own reference to `iv`; release the stolen reference we held.
    dec_ref(iv);
    inc_ref(new_tup);
    let addr = tup as usize;
    let is_boxed = registry().lock().is_ok_and(|r| r.boxed.contains(&addr));
    if is_boxed {
        unsafe { (*(tup as *mut PycBoxedObj)).val_bits = new_tup.to_bits() };
        dec_ref(pv);
        0
    } else {
        dec_ref(new_tup);
        -1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyDict_New() -> *mut PycPyObject {
    let pv = pyc_rt::heap::make_dict_empty();
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyDict_SetItemString(
    d: *mut PycPyObject,
    key: *const c_char,
    val: *mut PycPyObject,
) -> c_int {
    if d.is_null() || key.is_null() || val.is_null() {
        return -1;
    }
    let dv = unsafe { ptr_to_pyval_borrowed(d) };
    let vv = unsafe { ptr_to_pyval_borrowed(val) };
    inc_ref(vv);
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    let kv = pyc_rt::heap::make_str(ks);
    ops::py_setitem(dv, kv, vv);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyDict_GetItemString(
    d: *mut PycPyObject,
    key: *const c_char,
) -> *mut PycPyObject {
    if d.is_null() || key.is_null() {
        return std::ptr::null_mut();
    }
    let dv = unsafe { ptr_to_pyval_borrowed(d) };
    let ks = unsafe { CStr::from_ptr(key) }.to_string_lossy();
    let found = dv.as_obj().and_then(|id| {
        pyc_rt::arena::with_obj(id, |o| match o {
            PycObj::Dict(dict) => dict.get_str(ks.as_ref()),
            _ => None,
        })
        .flatten()
    });
    match found {
        Some(v) => make_borrowed(v),
        None => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyDict_Size(d: *mut PycPyObject) -> isize {
    let dv = unsafe { ptr_to_pyval_borrowed(d) };
    with_rt(|_rt| {
        dv.as_obj()
            .and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PycObj::Dict(dict) => Some(dict.len() as isize),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or(-1)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_Call(
    callable: *mut PycPyObject,
    args: *mut PycPyObject,
    kw: *mut PycPyObject,
) -> *mut PycPyObject {
    let cv = unsafe { ptr_to_pyval_borrowed(callable) };
    let pos: Vec<PyVal> = if args.is_null() {
        Vec::new()
    } else {
        let av = unsafe { ptr_to_pyval_borrowed(args) };
        with_rt_mut(|rt| {
            let Some(id) = av.as_obj() else {
                return Vec::new();
            };
            if pyc_rt::arena::with_obj(id, |o| matches!(o, PycObj::List(_))).unwrap_or(false) {
                return rt.list_to_vals(id).unwrap_or_default();
            }
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PycObj::Tuple(xs) => xs.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new())
        })
    };
    let kws: Vec<(String, PyVal)> = if kw.is_null() {
        Vec::new()
    } else {
        let kv = unsafe { ptr_to_pyval_borrowed(kw) };
        with_rt(|_rt| {
            kv.as_obj()
                .and_then(|id| match &pyc_rt::arena::snap(id) {
                    Some(PycObj::Dict(dict)) => Some(
                        dict.iter_pairs()
                            .filter_map(|(k, v)| {
                                k.as_obj().and_then(|kid| match &pyc_rt::arena::snap(kid) {
                                    Some(PycObj::Str(s)) => Some((s.to_owned_string(), v)),
                                    _ => None,
                                })
                            })
                            .collect(),
                    ),
                    _ => None,
                })
                .unwrap_or_default()
        })
    };
    let res = ops::call_value(cv, &pos, &kws);
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    box_pyval(res)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_GetAttrString(
    o: *mut PycPyObject,
    name: *const c_char,
) -> *mut PycPyObject {
    if o.is_null() || name.is_null() {
        return std::ptr::null_mut();
    }
    let ov = unsafe { ptr_to_pyval_borrowed(o) };
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let res = ops::py_getattr(ov, &attr);
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    box_pyval(res)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_SetAttrString(
    o: *mut PycPyObject,
    name: *const c_char,
    val: *mut PycPyObject,
) -> c_int {
    if o.is_null() || name.is_null() || val.is_null() {
        return -1;
    }
    let ov = unsafe { ptr_to_pyval_borrowed(o) };
    let vv = unsafe { ptr_to_pyval_borrowed(val) };
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    ops::py_setattr(ov, &attr, vv);
    if ops::has_exc() { -1 } else { 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_Str(o: *mut PycPyObject) -> *mut PycPyObject {
    let ov = unsafe { ptr_to_pyval_borrowed(o) };
    let s = fmt::py_str(ov);
    let pv = pyc_rt::heap::make_str(s);
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_Repr(o: *mut PycPyObject) -> *mut PycPyObject {
    let ov = unsafe { ptr_to_pyval_borrowed(o) };
    let s = fmt::py_repr(ov);
    let pv = pyc_rt::heap::make_str(s);
    box_pyval(pv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_Length(o: *mut PycPyObject) -> isize {
    let ov = unsafe { ptr_to_pyval_borrowed(o) };
    let lv = ops::py_len(ov);
    if ops::has_exc() {
        return -1;
    }
    lv.unwrap_or(-1) as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBuffer_FillInfo(
    view: *mut PycPyBuffer,
    exporter: *mut PycPyObject,
    buf: *mut c_void,
    len: isize,
    readonly: c_int,
    _flags: c_int,
) -> c_int {
    if view.is_null() {
        return -1;
    }
    unsafe {
        (*view).buf = buf;
        (*view).obj = exporter;
        if !exporter.is_null() {
            pyc_Py_IncRef(exporter);
        }
        (*view).len = len;
        (*view).itemsize = 1;
        (*view).readonly = readonly;
        (*view).ndim = 1;
        (*view).format = std::ptr::null_mut();
        (*view).shape = std::ptr::null_mut();
        (*view).strides = std::ptr::null_mut();
        (*view).suboffsets = std::ptr::null_mut();
        (*view).internal = std::ptr::null_mut();
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_GetBuffer(
    exporter: *mut PycPyObject,
    view: *mut PycPyBuffer,
    flags: c_int,
) -> c_int {
    if exporter.is_null() || view.is_null() {
        return -1;
    }
    let ty = unsafe { (*exporter).ob_type };
    if !ty.is_null() {
        let bp = unsafe { (*ty).tp_as_buffer };
        if !bp.is_null()
            && let Some(getbuf) = unsafe { (*bp).bf_getbuffer }
        {
            return unsafe { getbuf(exporter, view, flags) };
        }
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBuffer_Release(view: *mut PycPyBuffer) {
    if view.is_null() {
        return;
    }
    let obj = unsafe { (*view).obj };
    if !obj.is_null() {
        let ty = unsafe { (*obj).ob_type };
        if !ty.is_null() {
            let bp = unsafe { (*ty).tp_as_buffer };
            if !bp.is_null()
                && let Some(rel) = unsafe { (*bp).bf_releasebuffer }
            {
                unsafe { rel(obj, view) };
            }
        }
        unsafe {
            (*view).obj = std::ptr::null_mut();
            pyc_Py_DecRef(obj);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyErr_SetString(exc_type: *mut PycPyObject, msg: *const c_char) {
    let ev = unsafe { ptr_to_pyval_borrowed(exc_type) };
    let ename = with_rt(|_rt| {
        ev.as_obj()
            .and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PycObj::Class(c) => Some(c.name.clone()),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or_else(|| "RuntimeError".to_owned())
    });
    let txt = if msg.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(msg) }
            .to_string_lossy()
            .into_owned()
    };
    with_rt_mut(|rt| {
        let _ = rt.raise_msg(&ename, txt);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyErr_Occurred() -> *mut PycPyObject {
    if ops::has_exc() {
        pyc_PyExc_Exception()
    } else {
        std::ptr::null_mut()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_PyErr_Clear() {
    ops::clear_exc();
}

// =========================================================================
// Part 2: Clean-Room Native HPy 0.9 Runtime (HPy == 64-bit NaN-boxed PyVal!)
// =========================================================================

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct HPy {
    pub i: u64,
}

impl HPy {
    const NULL: Self = Self { i: 0 };
    #[inline]
    fn from_val(v: PyVal) -> Self {
        Self { i: v.to_bits() }
    }
    #[inline]
    fn to_val(self) -> PyVal {
        PyVal::from_bits(self.i)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct HPyField {
    pub i: u64,
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct HPyGlobal {
    pub i: u64,
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct HPyTracker {
    pub i: usize,
}

const HPY_FUNC_VARARGS: c_int = 1;
const HPY_FUNC_KEYWORDS: c_int = 2;
const HPY_FUNC_NOARGS: c_int = 3;
const HPY_FUNC_O: c_int = 4;

const HPY_DEF_KIND_METH: c_int = 1;
const HPY_DEF_KIND_SLOT: c_int = 2;
const HPY_DEF_KIND_MEMBER: c_int = 3;
const HPY_DEF_KIND_GETSET: c_int = 4;

const HPY_MP_ASS_SUBSCRIPT: c_int = 3;
const HPY_MP_LENGTH: c_int = 4;
const HPY_MP_SUBSCRIPT: c_int = 5;
const HPY_NB_ADD: c_int = 7;
const HPY_NB_MULTIPLY: c_int = 24;
const HPY_NB_NEGATIVE: c_int = 25;
const HPY_NB_SUBTRACT: c_int = 31;
const HPY_SQ_ITEM: c_int = 44;
const HPY_SQ_LENGTH: c_int = 45;
const HPY_TP_CALL: c_int = 50;
const HPY_TP_HASH: c_int = 59;
const HPY_TP_INIT: c_int = 60;
const HPY_TP_NEW: c_int = 65;
const HPY_TP_REPR: c_int = 66;
const HPY_TP_RICHCOMPARE: c_int = 67;
const HPY_TP_STR: c_int = 70;
const HPY_TP_DESTROY: c_int = 1000;
const HPY_MOD_EXEC: c_int = 2000;

type HPyFuncNoargs = unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy;
type HPyFuncO = unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy;
type HPyFuncVarargs = unsafe extern "C" fn(*mut HPyContext, HPy, *const HPy, usize) -> HPy;
type HPyFuncKeywords = unsafe extern "C" fn(*mut HPyContext, HPy, *const HPy, usize, HPy) -> HPy;
type HPyFuncDestroy = unsafe extern "C" fn(*mut c_void);
type HPyFuncInit = unsafe extern "C" fn(*mut HPyContext, HPy, *const HPy, isize, HPy) -> c_int;
type HPyFuncNew = unsafe extern "C" fn(*mut HPyContext, HPy, *const HPy, isize, HPy) -> HPy;
type HPyFuncUnary = unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy;
type HPyFuncBinary = unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy;
type HPyFuncRichCmp = unsafe extern "C" fn(*mut HPyContext, HPy, HPy, c_int) -> HPy;
type HPyFuncHash = unsafe extern "C" fn(*mut HPyContext, HPy) -> isize;
type HPyFuncLen = unsafe extern "C" fn(*mut HPyContext, HPy) -> isize;
type HPyFuncSsizeArg = unsafe extern "C" fn(*mut HPyContext, HPy, isize) -> HPy;
type HPyFuncObjObjArg = unsafe extern "C" fn(*mut HPyContext, HPy, HPy, HPy) -> c_int;
type HPyFuncGetter = unsafe extern "C" fn(*mut HPyContext, HPy, *mut c_void) -> HPy;
type HPyFuncSetter = unsafe extern "C" fn(*mut HPyContext, HPy, HPy, *mut c_void) -> c_int;
type HPyFuncModExec = unsafe extern "C" fn(*mut HPyContext, HPy) -> c_int;

#[derive(Copy, Clone)]
#[repr(C)]
struct HPyMeth {
    name: *const c_char,
    impl_fn: *mut c_void,
    signature: c_int,
    doc: *const c_char,
}

#[derive(Copy, Clone)]
#[repr(C)]
struct HPySlot {
    slot: c_int,
    impl_fn: *mut c_void,
    cpy_trampoline: *mut c_void,
}

#[derive(Copy, Clone)]
#[repr(C)]
struct HPyMember {
    name: *const c_char,
    kind: c_int,
    offset: isize,
    readonly: c_int,
    doc: *const c_char,
}

#[derive(Copy, Clone)]
#[repr(C)]
struct HPyGetSet {
    name: *const c_char,
    getter_impl: *mut c_void,
    setter_impl: *mut c_void,
    doc: *const c_char,
    closure: *mut c_void,
}

#[derive(Copy, Clone)]
#[repr(C)]
union HPyDefData {
    meth: HPyMeth,
    slot: HPySlot,
    member: HPyMember,
    getset: HPyGetSet,
}

#[repr(C)]
struct HPyDef {
    kind: c_int,
    data: HPyDefData,
}

#[repr(C)]
struct HPyModuleDef {
    name: *const c_char,
    doc: *const c_char,
    size: isize,
    defines: *mut *mut HPyDef,
}

#[repr(C)]
struct HPyTypeSpec {
    name: *const c_char,
    basicsize: c_int,
    itemsize: c_int,
    flags: c_ulong,
    defines: *mut *mut HPyDef,
}

#[repr(C)]
struct HPyTypeSpecParam {
    kind: c_int,
    object: HPy,
}

#[repr(C)]
struct HPyContext {
    abi_version: c_int,
    h_none: HPy,
    h_true: HPy,
    h_false: HPy,
    h_value_error: HPy,
    h_type_error: HPy,
    h_runtime_error: HPy,
    h_zero_div_error: HPy,
    h_index_error: HPy,
    h_key_error: HPy,

    ctx_dup: unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy,
    ctx_close: unsafe extern "C" fn(*mut HPyContext, HPy),
    ctx_module_create: unsafe extern "C" fn(*mut HPyContext, *mut HPyModuleDef) -> HPy,

    ctx_long_from_ll: unsafe extern "C" fn(*mut HPyContext, c_longlong) -> HPy,
    ctx_long_as_ll: unsafe extern "C" fn(*mut HPyContext, HPy) -> c_longlong,
    ctx_float_from_f64: unsafe extern "C" fn(*mut HPyContext, c_double) -> HPy,
    ctx_float_as_f64: unsafe extern "C" fn(*mut HPyContext, HPy) -> c_double,

    ctx_unicode_from_str: unsafe extern "C" fn(*mut HPyContext, *const c_char) -> HPy,
    ctx_unicode_as_utf8: unsafe extern "C" fn(*mut HPyContext, HPy, *mut isize) -> *const c_char,
    ctx_bytes_from_str: unsafe extern "C" fn(*mut HPyContext, *const c_char, isize) -> HPy,
    ctx_bytes_as_str: unsafe extern "C" fn(*mut HPyContext, HPy) -> *const c_char,
    ctx_bytes_size: unsafe extern "C" fn(*mut HPyContext, HPy) -> isize,

    ctx_list_new: unsafe extern "C" fn(*mut HPyContext, isize) -> HPy,
    ctx_list_append: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> c_int,
    ctx_tuple_from_array: unsafe extern "C" fn(*mut HPyContext, *const HPy, isize) -> HPy,
    ctx_dict_new: unsafe extern "C" fn(*mut HPyContext) -> HPy,

    ctx_length: unsafe extern "C" fn(*mut HPyContext, HPy) -> isize,
    ctx_getitem: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy,
    ctx_getitem_i: unsafe extern "C" fn(*mut HPyContext, HPy, isize) -> HPy,
    ctx_setitem: unsafe extern "C" fn(*mut HPyContext, HPy, HPy, HPy) -> c_int,
    ctx_setitem_s: unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char, HPy) -> c_int,

    ctx_add: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy,
    ctx_sub: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy,
    ctx_mul: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy,
    ctx_call_tuple_dict: unsafe extern "C" fn(*mut HPyContext, HPy, HPy, HPy) -> HPy,

    ctx_err_set_string: unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char),
    ctx_err_occurred: unsafe extern "C" fn(*mut HPyContext) -> c_int,
    ctx_err_clear: unsafe extern "C" fn(*mut HPyContext),

    // Phase 36: HPy 0.9 slots (appended to preserve Phase 11 binary compatibility)
    ctx_field_store: unsafe extern "C" fn(*mut HPyContext, HPy, *mut HPyField, HPy),
    ctx_field_load: unsafe extern "C" fn(*mut HPyContext, HPy, HPyField) -> HPy,
    ctx_global_store: unsafe extern "C" fn(*mut HPyContext, *mut HPyGlobal, HPy),
    ctx_global_load: unsafe extern "C" fn(*mut HPyContext, HPyGlobal) -> HPy,
    ctx_tracker_new: unsafe extern "C" fn(*mut HPyContext, isize) -> HPyTracker,
    ctx_tracker_add: unsafe extern "C" fn(*mut HPyContext, HPyTracker, HPy) -> c_int,
    ctx_tracker_forget_all: unsafe extern "C" fn(*mut HPyContext, HPyTracker),
    ctx_tracker_close: unsafe extern "C" fn(*mut HPyContext, HPyTracker),
    ctx_type_from_spec:
        unsafe extern "C" fn(*mut HPyContext, *mut HPyTypeSpec, *mut HPyTypeSpecParam) -> HPy,
    ctx_new: unsafe extern "C" fn(*mut HPyContext, HPy, *mut *mut c_void) -> HPy,
    ctx_as_struct_object: unsafe extern "C" fn(*mut HPyContext, HPy) -> *mut c_void,
    ctx_getattr_s: unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char) -> HPy,
    ctx_setattr_s: unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char, HPy) -> c_int,
    ctx_hasattr_s: unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char) -> c_int,
    ctx_repr: unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy,
    ctx_str: unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy,
    ctx_is_true: unsafe extern "C" fn(*mut HPyContext, HPy) -> c_int,
    ctx_richcompare_bool: unsafe extern "C" fn(*mut HPyContext, HPy, HPy, c_int) -> c_int,
    ctx_type: unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy,
    ctx_typecheck: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> c_int,
    ctx_bool_from_bool: unsafe extern "C" fn(*mut HPyContext, c_int) -> HPy,
}

unsafe extern "C" fn hpy_dup(_ctx: *mut HPyContext, h: HPy) -> HPy {
    if h.i != 0 {
        inc_ref(h.to_val());
    }
    h
}

unsafe extern "C" fn hpy_close(_ctx: *mut HPyContext, h: HPy) {
    if h.i != 0 {
        dec_ref(h.to_val());
    }
}

#[inline]
fn hpy_owned(v: PyVal) -> HPy {
    inc_ref(v);
    HPy::from_val(v)
}

unsafe extern "C" fn hpy_long_from_ll(_ctx: *mut HPyContext, v: c_longlong) -> HPy {
    hpy_owned(pyc_rt::heap::make_int(v))
}

unsafe extern "C" fn hpy_long_as_ll(_ctx: *mut HPyContext, h: HPy) -> c_longlong {
    if let Some(n) = pyc_rt::heap::as_i64(h.to_val()) {
        return n;
    }
    with_rt_mut(|rt| {
        let _ = rt.raise_msg("TypeError", "an integer is required");
    });
    -1
}

unsafe extern "C" fn hpy_float_from_f64(_ctx: *mut HPyContext, v: c_double) -> HPy {
    HPy::from_val(PyVal::from_float(v))
}

unsafe extern "C" fn hpy_float_as_f64(_ctx: *mut HPyContext, h: HPy) -> c_double {
    let v = h.to_val();
    if let Some(f) = v.as_float() {
        return f;
    }
    if let Some(i) = pyc_rt::heap::as_i64(v) {
        return i as f64;
    }
    with_rt_mut(|rt| {
        let _ = rt.raise_msg("TypeError", "must be real number");
    });
    -1.0
}

unsafe extern "C" fn hpy_unicode_from_str(_ctx: *mut HPyContext, s: *const c_char) -> HPy {
    let txt = if s.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    };
    hpy_owned(pyc_rt::heap::make_str(txt))
}

unsafe extern "C" fn hpy_unicode_as_utf8(
    _ctx: *mut HPyContext,
    h: HPy,
    size: *mut isize,
) -> *const c_char {
    let maybe = with_rt(|_rt| {
        h.to_val().as_obj().and_then(|id| {
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PycObj::Str(s) => Some(s.to_owned_string()),
                _ => None,
            }))
            .flatten()
        })
    });
    let Some(s) = maybe else {
        with_rt_mut(|rt| {
            let _ = rt.raise_msg("TypeError", "expected str");
        });
        return std::ptr::null();
    };
    if !size.is_null() {
        unsafe { *size = s.len() as isize };
    }
    let cs = CString::new(s).unwrap_or_default();
    HPY_STR_POOL.with(|p| {
        let mut pool = p.borrow_mut();
        pool.push(cs);
        pool.last().map_or(std::ptr::null(), |c| c.as_ptr())
    })
}

unsafe extern "C" fn hpy_bytes_from_str(
    _ctx: *mut HPyContext,
    v: *const c_char,
    len: isize,
) -> HPy {
    let bs = if v.is_null() || len <= 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(v.cast::<u8>(), len as usize) }.to_vec()
    };
    hpy_owned(pyc_rt::heap::alloc(PycObj::Bytes(bs)))
}

unsafe extern "C" fn hpy_bytes_as_str(_ctx: *mut HPyContext, h: HPy) -> *const c_char {
    let maybe = with_rt(|_rt| {
        h.to_val().as_obj().and_then(|id| {
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PycObj::Bytes(b) => Some(b.clone()),
                _ => None,
            }))
            .flatten()
        })
    });
    let Some(b) = maybe else {
        return std::ptr::null();
    };
    let cs = CString::new(b).unwrap_or_default();
    HPY_STR_POOL.with(|p| {
        let mut pool = p.borrow_mut();
        pool.push(cs);
        pool.last().map_or(std::ptr::null(), |c| c.as_ptr())
    })
}

unsafe extern "C" fn hpy_bytes_size(_ctx: *mut HPyContext, h: HPy) -> isize {
    with_rt(|_rt| {
        h.to_val()
            .as_obj()
            .and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PycObj::Bytes(b) => Some(b.len() as isize),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or(-1)
    })
}

unsafe extern "C" fn hpy_list_new(_ctx: *mut HPyContext, len: isize) -> HPy {
    let n = len.max(0) as usize;
    hpy_owned(pyc_rt::heap::make_list(vec![PyVal::NONE; n]))
}

unsafe extern "C" fn hpy_list_append(_ctx: *mut HPyContext, list: HPy, item: HPy) -> c_int {
    let iv = item.to_val();
    with_rt_mut(|rt| {
        if let Some(id) = list.to_val().as_obj()
            && pyc_rt::arena::with_obj(id, |o| matches!(o, PycObj::List(_))).unwrap_or(false)
        {
            rt.list_push(id, iv);
            return 0;
        }
        -1
    })
}

unsafe extern "C" fn hpy_tuple_from_array(
    _ctx: *mut HPyContext,
    items: *const HPy,
    n: isize,
) -> HPy {
    let count = n.max(0) as usize;
    let mut vals = Vec::with_capacity(count);
    if !items.is_null() {
        let sl = unsafe { std::slice::from_raw_parts(items, count) };
        for &h in sl {
            let v = h.to_val();
            inc_ref(v);
            vals.push(v);
        }
    }
    hpy_owned(pyc_rt::heap::alloc(PycObj::Tuple(vals)))
}

unsafe extern "C" fn hpy_dict_new(_ctx: *mut HPyContext) -> HPy {
    hpy_owned(pyc_rt::heap::make_dict_empty())
}

unsafe extern "C" fn hpy_length(_ctx: *mut HPyContext, h: HPy) -> isize {
    let lv = ops::py_len(h.to_val());
    if ops::has_exc() {
        return -1;
    }
    lv.unwrap_or(-1) as isize
}

unsafe extern "C" fn hpy_getitem(_ctx: *mut HPyContext, obj: HPy, key: HPy) -> HPy {
    let res = ops::py_getitem(obj.to_val(), key.to_val());
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

unsafe extern "C" fn hpy_getitem_i(_ctx: *mut HPyContext, obj: HPy, idx: isize) -> HPy {
    let k = pyc_rt::heap::make_int(idx as i64);
    let res = ops::py_getitem(obj.to_val(), k);
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

unsafe extern "C" fn hpy_setitem(_ctx: *mut HPyContext, obj: HPy, key: HPy, val: HPy) -> c_int {
    ops::py_setitem(obj.to_val(), key.to_val(), val.to_val());
    if ops::has_exc() { -1 } else { 0 }
}

unsafe extern "C" fn hpy_setitem_s(
    _ctx: *mut HPyContext,
    obj: HPy,
    key: *const c_char,
    val: HPy,
) -> c_int {
    if key.is_null() {
        return -1;
    }
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    let kv = pyc_rt::heap::make_str(ks);
    ops::py_setitem(obj.to_val(), kv, val.to_val());
    if ops::has_exc() { -1 } else { 0 }
}

unsafe extern "C" fn hpy_add(_ctx: *mut HPyContext, a: HPy, b: HPy) -> HPy {
    let res = ops::py_binop(ops::BINOP_ADD, a.to_val(), b.to_val());
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

unsafe extern "C" fn hpy_sub(_ctx: *mut HPyContext, a: HPy, b: HPy) -> HPy {
    let res = ops::py_binop(ops::BINOP_SUB, a.to_val(), b.to_val());
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

unsafe extern "C" fn hpy_mul(_ctx: *mut HPyContext, a: HPy, b: HPy) -> HPy {
    let res = ops::py_binop(ops::BINOP_MUL, a.to_val(), b.to_val());
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

unsafe extern "C" fn hpy_call_tuple_dict(
    _ctx: *mut HPyContext,
    callable: HPy,
    args: HPy,
    kw: HPy,
) -> HPy {
    let pos: Vec<PyVal> = if args.i == 0 {
        Vec::new()
    } else {
        with_rt_mut(|rt| {
            let Some(id) = args.to_val().as_obj() else {
                return Vec::new();
            };
            if pyc_rt::arena::with_obj(id, |o| matches!(o, PycObj::List(_))).unwrap_or(false) {
                return rt.list_to_vals(id).unwrap_or_default();
            }
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PycObj::Tuple(xs) => xs.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new())
        })
    };
    let kws: Vec<(String, PyVal)> = if kw.i == 0 {
        Vec::new()
    } else {
        with_rt(|_rt| {
            kw.to_val()
                .as_obj()
                .and_then(|id| match &pyc_rt::arena::snap(id) {
                    Some(PycObj::Dict(dict)) => Some(
                        dict.iter_pairs()
                            .filter_map(|(k, v)| {
                                k.as_obj().and_then(|kid| match &pyc_rt::arena::snap(kid) {
                                    Some(PycObj::Str(s)) => Some((s.to_owned_string(), v)),
                                    _ => None,
                                })
                            })
                            .collect(),
                    ),
                    _ => None,
                })
                .unwrap_or_default()
        })
    };
    let res = ops::call_value(callable.to_val(), &pos, &kws);
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

unsafe extern "C" fn hpy_err_set_string(_ctx: *mut HPyContext, exc_type: HPy, msg: *const c_char) {
    let ename = with_rt(|_rt| {
        exc_type
            .to_val()
            .as_obj()
            .and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PycObj::Class(c) => Some(c.name.clone()),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or_else(|| "RuntimeError".to_owned())
    });
    let txt = if msg.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(msg) }
            .to_string_lossy()
            .into_owned()
    };
    with_rt_mut(|rt| {
        let _ = rt.raise_msg(&ename, txt);
    });
}

unsafe extern "C" fn hpy_err_occurred(_ctx: *mut HPyContext) -> c_int {
    c_int::from(ops::has_exc())
}

unsafe extern "C" fn hpy_err_clear(_ctx: *mut HPyContext) {
    ops::clear_exc();
}

// --- HPy 0.9: HPyField, HPyGlobal, HPyTracker ---

unsafe extern "C" fn hpy_field_store(
    _ctx: *mut HPyContext,
    _target: HPy,
    pf: *mut HPyField,
    h: HPy,
) {
    if pf.is_null() {
        return;
    }
    let old = unsafe { (*pf).i };
    if h.i != 0 {
        inc_ref(h.to_val());
    }
    unsafe { (*pf).i = h.i };
    if old != 0 {
        dec_ref(PyVal::from_bits(old));
    }
}

unsafe extern "C" fn hpy_field_load(_ctx: *mut HPyContext, _source: HPy, pf: HPyField) -> HPy {
    if pf.i == 0 {
        return HPy::NULL;
    }
    inc_ref(PyVal::from_bits(pf.i));
    HPy { i: pf.i }
}

unsafe extern "C" fn hpy_global_store(_ctx: *mut HPyContext, global: *mut HPyGlobal, h: HPy) {
    if global.is_null() {
        return;
    }
    let old = unsafe { (*global).i };
    if h.i != 0 {
        inc_ref(h.to_val());
    }
    unsafe { (*global).i = h.i };
    if old != 0 {
        dec_ref(PyVal::from_bits(old));
    }
}

unsafe extern "C" fn hpy_global_load(_ctx: *mut HPyContext, global: HPyGlobal) -> HPy {
    if global.i == 0 {
        return HPy::NULL;
    }
    inc_ref(PyVal::from_bits(global.i));
    HPy { i: global.i }
}

unsafe extern "C" fn hpy_tracker_new(_ctx: *mut HPyContext, size: isize) -> HPyTracker {
    let v: Box<Vec<u64>> = Box::new(Vec::with_capacity(size.max(0) as usize));
    HPyTracker {
        i: Box::into_raw(v) as usize,
    }
}

unsafe extern "C" fn hpy_tracker_add(_ctx: *mut HPyContext, ht: HPyTracker, h: HPy) -> c_int {
    if ht.i == 0 {
        return -1;
    }
    let v = unsafe { &mut *(ht.i as *mut Vec<u64>) };
    v.push(h.i);
    0
}

unsafe extern "C" fn hpy_tracker_forget_all(_ctx: *mut HPyContext, ht: HPyTracker) {
    if ht.i == 0 {
        return;
    }
    let v = unsafe { &mut *(ht.i as *mut Vec<u64>) };
    v.clear();
}

unsafe extern "C" fn hpy_tracker_close(_ctx: *mut HPyContext, ht: HPyTracker) {
    if ht.i == 0 {
        return;
    }
    let v = unsafe { Box::from_raw(ht.i as *mut Vec<u64>) };
    for bits in *v {
        if bits != 0 {
            dec_ref(PyVal::from_bits(bits));
        }
    }
}

// --- HPy 0.9: HPyType_FromSpec / HPy_New / HPy_AsStruct ---

struct HpyTypeMeta {
    name: String,
    basicsize: usize,
    methods: Vec<(String, usize, c_int)>,
    members: Vec<(String, c_int, isize, c_int)>,
    getsets: Vec<(String, usize, usize, usize)>,
    tp_new: Option<usize>,
    tp_init: Option<usize>,
    tp_destroy: Option<usize>,
    tp_repr: Option<usize>,
    tp_str: Option<usize>,
    tp_call: Option<usize>,
    tp_richcompare: Option<usize>,
    tp_hash: Option<usize>,
    nb_add: Option<usize>,
    nb_sub: Option<usize>,
    nb_mul: Option<usize>,
    nb_neg: Option<usize>,
    sq_len: Option<usize>,
    sq_item: Option<usize>,
    mp_len: Option<usize>,
    mp_sub: Option<usize>,
    mp_ass_sub: Option<usize>,
}

struct HpyInstPayload {
    type_bits: u64,
    data_ptr: usize,
    destroy_fn: Option<usize>,
}

impl Drop for HpyInstPayload {
    fn drop(&mut self) {
        if self.data_ptr != 0 {
            if let Some(daddr) = self.destroy_fn {
                let dtor: HPyFuncDestroy = unsafe { std::mem::transmute(daddr) };
                unsafe { dtor(self.data_ptr as *mut c_void) };
            }
            unsafe { free(self.data_ptr as *mut c_void) };
            self.data_ptr = 0;
        }
    }
}

fn invoke_hpy_method(
    ctx_addr: usize,
    self_h: HPy,
    impl_addr: usize,
    sig: c_int,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> PyVal {
    let cptr = ctx_addr as *mut HPyContext;
    let res = match sig {
        HPY_FUNC_NOARGS => {
            let func: HPyFuncNoargs = unsafe { std::mem::transmute(impl_addr) };
            unsafe { func(cptr, self_h) }
        }
        HPY_FUNC_O => {
            let a = HPy::from_val(args.first().copied().unwrap_or(PyVal::NONE));
            let func: HPyFuncO = unsafe { std::mem::transmute(impl_addr) };
            unsafe { func(cptr, self_h, a) }
        }
        HPY_FUNC_VARARGS => {
            let hargs: Vec<HPy> = args.iter().map(|&v| HPy::from_val(v)).collect();
            let func: HPyFuncVarargs = unsafe { std::mem::transmute(impl_addr) };
            unsafe { func(cptr, self_h, hargs.as_ptr(), hargs.len()) }
        }
        HPY_FUNC_KEYWORDS => {
            let mut hargs: Vec<HPy> = args.iter().map(|&v| HPy::from_val(v)).collect();
            let mut knames = Vec::with_capacity(kw.len());
            for (k, v) in kw {
                knames.push(pyc_rt::heap::make_str(k.clone()));
                hargs.push(HPy::from_val(*v));
            }
            let kwtup = if knames.is_empty() {
                HPy::NULL
            } else {
                HPy::from_val(pyc_rt::heap::alloc(PycObj::Tuple(knames)))
            };
            let func: HPyFuncKeywords = unsafe { std::mem::transmute(impl_addr) };
            unsafe { func(cptr, self_h, hargs.as_ptr(), args.len(), kwtup) }
        }
        _ => HPy::NULL,
    };
    if res.i == 0 {
        PyVal::NONE
    } else {
        res.to_val()
    }
}

fn build_hpy_args_kw(args: &[PyVal], kw: &[(String, PyVal)]) -> (Vec<HPy>, HPy) {
    let mut hargs: Vec<HPy> = args.iter().map(|&v| HPy::from_val(v)).collect();
    let mut knames = Vec::with_capacity(kw.len());
    for (k, v) in kw {
        knames.push(pyc_rt::heap::make_str(k.clone()));
        hargs.push(HPy::from_val(*v));
    }
    let kwtup = if knames.is_empty() {
        HPy::NULL
    } else {
        HPy::from_val(pyc_rt::heap::alloc(PycObj::Tuple(knames)))
    };
    (hargs, kwtup)
}

fn extract_hpy_type_meta(h_type: HPy) -> Option<Arc<HpyTypeMeta>> {
    let id = h_type.to_val().as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj { payload, .. } => Arc::clone(&payload.0).downcast::<HpyTypeMeta>().ok(),
        _ => None,
    })
    .flatten()
}

fn extract_hpy_inst_payload(v: PyVal) -> Option<Arc<HpyInstPayload>> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj { payload, .. } => {
            Arc::clone(&payload.0).downcast::<HpyInstPayload>().ok()
        }
        _ => None,
    })
    .flatten()
}

fn alloc_hpy_instance(
    ctx: *mut HPyContext,
    h_type: HPy,
    meta: &Arc<HpyTypeMeta>,
) -> (HPy, *mut c_void) {
    let sz = meta.basicsize.max(8);
    let data = unsafe { calloc(1, sz) };
    let data_addr = data as usize;
    let ctx_addr = ctx as usize;
    let payload = Arc::new(HpyInstPayload {
        type_bits: h_type.i,
        data_ptr: data_addr,
        destroy_fn: meta.tp_destroy,
    });
    let inst_val = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: meta.name.clone(),
            attrs: Vec::new(),
            payload: NativePayload(payload),
        })
    });
    let self_h = HPy::from_val(inst_val);
    let mut attrs: Vec<(String, PyVal)> = Vec::new();

    for (mname, impl_addr, sig) in &meta.methods {
        let ia = *impl_addr;
        let sg = *sig;
        attrs.push((
            mname.clone(),
            make_fn(mname, move |args, kw| {
                invoke_hpy_method(ctx_addr, self_h, ia, sg, args, kw)
            }),
        ));
    }

    if !meta.members.is_empty() || !meta.getsets.is_empty() {
        let mems = meta.members.clone();
        let gss = meta.getsets.clone();
        let tname_ga = meta.name.clone();
        let mems2 = mems.clone();
        let gss2 = gss.clone();
        let tname_sa = meta.name.clone();
        attrs.push((
            "__getattr__".to_owned(),
            make_fn("__getattr__", move |args, _| {
                let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
                if let Some((_, kind, offset, _)) = mems.iter().find(|(n, ..)| n == &attr) {
                    if *kind == abi3_ext::T_OBJECT || *kind == abi3_ext::T_OBJECT_EX {
                        let bits =
                            unsafe { *((data_addr as *const u8).offset(*offset) as *const u64) };
                        return if bits == 0 {
                            if *kind == abi3_ext::T_OBJECT_EX {
                                pyc_rt::heap::raise_msg("AttributeError", "member not set")
                            } else {
                                PyVal::NONE
                            }
                        } else {
                            PyVal::from_bits(bits)
                        };
                    }
                    return unsafe {
                        abi3_ext::read_c_member(data_addr as *const u8, *kind, *offset)
                    };
                }
                if let Some((_, gaddr, _, clos)) = gss.iter().find(|(n, ..)| n == &attr) {
                    if *gaddr == 0 {
                        return pyc_rt::heap::raise_msg(
                            "AttributeError",
                            format!("unreadable attribute '{attr}'"),
                        );
                    }
                    let getter: HPyFuncGetter = unsafe { std::mem::transmute(*gaddr) };
                    let r = unsafe {
                        getter(ctx_addr as *mut HPyContext, self_h, *clos as *mut c_void)
                    };
                    return if r.i == 0 { PyVal::NONE } else { r.to_val() };
                }
                pyc_rt::heap::raise_msg(
                    "AttributeError",
                    format!("'{tname_ga}' object has no attribute '{attr}'"),
                )
            }),
        ));
        attrs.push((
            "__setattr__".to_owned(),
            make_fn("__setattr__", move |args, _| {
                if args.len() < 2 {
                    return PyVal::NONE;
                }
                let attr = fmt::py_str(args[0]);
                let val = args[1];
                if let Some((_, kind, offset, ro)) = mems2.iter().find(|(n, ..)| n == &attr) {
                    if *ro != 0 {
                        return pyc_rt::heap::raise_msg("AttributeError", "readonly attribute");
                    }
                    if *kind == abi3_ext::T_OBJECT || *kind == abi3_ext::T_OBJECT_EX {
                        let slot =
                            unsafe { (data_addr as *mut u8).offset(*offset) as *mut HPyField };
                        unsafe {
                            hpy_field_store(
                                ctx_addr as *mut HPyContext,
                                self_h,
                                slot,
                                HPy::from_val(val),
                            );
                        }
                        return PyVal::NONE;
                    }
                    unsafe {
                        abi3_ext::write_c_member(data_addr as *mut u8, *kind, *offset, 0, val);
                    }
                    return PyVal::NONE;
                }
                if let Some((_, _, saddr, clos)) = gss2.iter().find(|(n, ..)| n == &attr) {
                    if *saddr == 0 {
                        return pyc_rt::heap::raise_msg(
                            "AttributeError",
                            format!("attribute '{attr}' of '{tname_sa}' objects is not writable"),
                        );
                    }
                    let setter: HPyFuncSetter = unsafe { std::mem::transmute(*saddr) };
                    let _ = unsafe {
                        setter(
                            ctx_addr as *mut HPyContext,
                            self_h,
                            HPy::from_val(val),
                            *clos as *mut c_void,
                        )
                    };
                    return PyVal::NONE;
                }
                pyc_rt::heap::raise_msg(
                    "AttributeError",
                    format!("'{tname_sa}' object has no attribute '{attr}'"),
                )
            }),
        ));
    }

    if let Some(fa) = meta.tp_repr {
        attrs.push((
            "__repr__".to_owned(),
            make_fn("__repr__", move |_, _| {
                let f: HPyFuncUnary = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.tp_str {
        attrs.push((
            "__str__".to_owned(),
            make_fn("__str__", move |_, _| {
                let f: HPyFuncUnary = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.tp_call {
        attrs.push((
            "__call__".to_owned(),
            make_fn("__call__", move |args, kw| {
                let (hargs, kwtup) = build_hpy_args_kw(args, kw);
                let f: HPyFuncKeywords = unsafe { std::mem::transmute(fa) };
                let r = unsafe {
                    f(
                        ctx_addr as *mut HPyContext,
                        self_h,
                        hargs.as_ptr(),
                        args.len(),
                        kwtup,
                    )
                };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.tp_richcompare {
        for (dunder, opid) in [
            ("__lt__", 0 as c_int),
            ("__le__", 1),
            ("__eq__", 2),
            ("__ne__", 3),
            ("__gt__", 4),
            ("__ge__", 5),
        ] {
            attrs.push((
                dunder.to_owned(),
                make_fn(dunder, move |args, _| {
                    let Some(&rhs) = args.first() else {
                        return with_rt(|rt| rt.not_implemented);
                    };
                    let f: HPyFuncRichCmp = unsafe { std::mem::transmute(fa) };
                    let r = unsafe {
                        f(
                            ctx_addr as *mut HPyContext,
                            self_h,
                            HPy::from_val(rhs),
                            opid,
                        )
                    };
                    if r.i == 0 { PyVal::NONE } else { r.to_val() }
                }),
            ));
        }
    }
    if let Some(fa) = meta.tp_hash {
        attrs.push((
            "__hash__".to_owned(),
            make_fn("__hash__", move |_, _| {
                let f: HPyFuncHash = unsafe { std::mem::transmute(fa) };
                let h = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                pyc_rt::heap::make_int(h as i64)
            }),
        ));
    }
    for (dunder, slot_fn) in [
        ("__add__", meta.nb_add),
        ("__sub__", meta.nb_sub),
        ("__mul__", meta.nb_mul),
    ] {
        if let Some(fa) = slot_fn {
            attrs.push((
                dunder.to_owned(),
                make_fn(dunder, move |args, _| {
                    let Some(&rhs) = args.first() else {
                        return with_rt(|rt| rt.not_implemented);
                    };
                    let f: HPyFuncBinary = unsafe { std::mem::transmute(fa) };
                    let r = unsafe { f(ctx_addr as *mut HPyContext, self_h, HPy::from_val(rhs)) };
                    if r.i == 0 { PyVal::NONE } else { r.to_val() }
                }),
            ));
        }
    }
    if let Some(fa) = meta.nb_neg {
        attrs.push((
            "__neg__".to_owned(),
            make_fn("__neg__", move |_, _| {
                let f: HPyFuncUnary = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.sq_len.or(meta.mp_len) {
        attrs.push((
            "__len__".to_owned(),
            make_fn("__len__", move |_, _| {
                let f: HPyFuncLen = unsafe { std::mem::transmute(fa) };
                let n = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                pyc_rt::heap::make_int(n as i64)
            }),
        ));
    }
    if let Some(fa) = meta.mp_sub {
        attrs.push((
            "__getitem__".to_owned(),
            make_fn("__getitem__", move |args, _| {
                let Some(&k) = args.first() else {
                    return PyVal::NONE;
                };
                let f: HPyFuncBinary = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h, HPy::from_val(k)) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    } else if let Some(fa) = meta.sq_item {
        attrs.push((
            "__getitem__".to_owned(),
            make_fn("__getitem__", move |args, _| {
                let Some(idx) = args.first().and_then(|&x| pyc_rt::heap::as_i64(x)) else {
                    return pyc_rt::heap::raise_msg("TypeError", "sequence index must be int");
                };
                let f: HPyFuncSsizeArg = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h, idx as isize) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.mp_ass_sub {
        attrs.push((
            "__setitem__".to_owned(),
            make_fn("__setitem__", move |args, _| {
                if args.len() < 2 {
                    return PyVal::NONE;
                }
                let f: HPyFuncObjObjArg = unsafe { std::mem::transmute(fa) };
                let _ = unsafe {
                    f(
                        ctx_addr as *mut HPyContext,
                        self_h,
                        HPy::from_val(args[0]),
                        HPy::from_val(args[1]),
                    )
                };
                PyVal::NONE
            }),
        ));
    }

    if let Some(id) = inst_val.as_obj() {
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PycObj::NativeObj { attrs: ma, .. } = o {
                *ma = attrs;
            }
        });
    }
    (HPy::from_val(inst_val), data)
}

unsafe extern "C" fn hpy_type_from_spec(
    ctx: *mut HPyContext,
    spec: *mut HPyTypeSpec,
    _params: *mut HPyTypeSpecParam,
) -> HPy {
    if spec.is_null() {
        return HPy::NULL;
    }
    let name = if unsafe { (*spec).name.is_null() } {
        "HPyType".to_owned()
    } else {
        unsafe { CStr::from_ptr((*spec).name) }
            .to_string_lossy()
            .into_owned()
    };
    let short_name = name.rsplit('.').next().unwrap_or(&name).to_owned();
    let mut meta = HpyTypeMeta {
        name: name.clone(),
        basicsize: unsafe { (*spec).basicsize.max(0) as usize },
        methods: Vec::new(),
        members: Vec::new(),
        getsets: Vec::new(),
        tp_new: None,
        tp_init: None,
        tp_destroy: None,
        tp_repr: None,
        tp_str: None,
        tp_call: None,
        tp_richcompare: None,
        tp_hash: None,
        nb_add: None,
        nb_sub: None,
        nb_mul: None,
        nb_neg: None,
        sq_len: None,
        sq_item: None,
        mp_len: None,
        mp_sub: None,
        mp_ass_sub: None,
    };

    let mut dp = unsafe { (*spec).defines };
    while !dp.is_null() && unsafe { !(*dp).is_null() } {
        let d = unsafe { *dp };
        let kind = unsafe { (*d).kind };
        match kind {
            HPY_DEF_KIND_METH => {
                let m = unsafe { (*d).data.meth };
                if !m.name.is_null() && !m.impl_fn.is_null() {
                    let mname = unsafe { CStr::from_ptr(m.name) }
                        .to_string_lossy()
                        .into_owned();
                    meta.methods.push((mname, m.impl_fn as usize, m.signature));
                }
            }
            HPY_DEF_KIND_SLOT => {
                let s = unsafe { (*d).data.slot };
                if !s.impl_fn.is_null() {
                    let addr = Some(s.impl_fn as usize);
                    match s.slot {
                        HPY_TP_NEW => meta.tp_new = addr,
                        HPY_TP_INIT => meta.tp_init = addr,
                        HPY_TP_DESTROY => meta.tp_destroy = addr,
                        HPY_TP_REPR => meta.tp_repr = addr,
                        HPY_TP_STR => meta.tp_str = addr,
                        HPY_TP_CALL => meta.tp_call = addr,
                        HPY_TP_RICHCOMPARE => meta.tp_richcompare = addr,
                        HPY_TP_HASH => meta.tp_hash = addr,
                        HPY_NB_ADD => meta.nb_add = addr,
                        HPY_NB_SUBTRACT => meta.nb_sub = addr,
                        HPY_NB_MULTIPLY => meta.nb_mul = addr,
                        HPY_NB_NEGATIVE => meta.nb_neg = addr,
                        HPY_SQ_LENGTH => meta.sq_len = addr,
                        HPY_SQ_ITEM => meta.sq_item = addr,
                        HPY_MP_LENGTH => meta.mp_len = addr,
                        HPY_MP_SUBSCRIPT => meta.mp_sub = addr,
                        HPY_MP_ASS_SUBSCRIPT => meta.mp_ass_sub = addr,
                        _ => {}
                    }
                }
            }
            HPY_DEF_KIND_MEMBER => {
                let mem = unsafe { (*d).data.member };
                if !mem.name.is_null() {
                    let mname = unsafe { CStr::from_ptr(mem.name) }
                        .to_string_lossy()
                        .into_owned();
                    meta.members
                        .push((mname, mem.kind, mem.offset, mem.readonly));
                }
            }
            HPY_DEF_KIND_GETSET => {
                let gs = unsafe { (*d).data.getset };
                if !gs.name.is_null() {
                    let gname = unsafe { CStr::from_ptr(gs.name) }
                        .to_string_lossy()
                        .into_owned();
                    meta.getsets.push((
                        gname,
                        gs.getter_impl as usize,
                        gs.setter_impl as usize,
                        gs.closure as usize,
                    ));
                }
            }
            _ => {}
        }
        dp = unsafe { dp.add(1) };
    }

    let meta_arc = Arc::new(meta);
    let ty_val = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: format!("type({name})"),
            attrs: Vec::new(),
            payload: NativePayload(Arc::clone(&meta_arc) as Arc<dyn std::any::Any + Send + Sync>),
        })
    });
    let ty_h = HPy::from_val(ty_val);
    let ctx_addr = ctx as usize;
    let m_call = Arc::clone(&meta_arc);
    let call_fn = make_fn("__call__", move |args, kw| {
        let cptr = ctx_addr as *mut HPyContext;
        let (hargs, kwtup) = build_hpy_args_kw(args, kw);
        let inst_h = if let Some(new_addr) = m_call.tp_new {
            let f: HPyFuncNew = unsafe { std::mem::transmute(new_addr) };
            unsafe { f(cptr, ty_h, hargs.as_ptr(), args.len() as isize, kwtup) }
        } else {
            alloc_hpy_instance(cptr, ty_h, &m_call).0
        };
        if inst_h.i == 0 {
            return PyVal::NONE;
        }
        if let Some(init_addr) = m_call.tp_init {
            let f: HPyFuncInit = unsafe { std::mem::transmute(init_addr) };
            let rc = unsafe { f(cptr, inst_h, hargs.as_ptr(), args.len() as isize, kwtup) };
            if rc < 0 {
                dec_ref(inst_h.to_val());
                return PyVal::NONE;
            }
        }
        inst_h.to_val()
    });
    let inst_check = make_fn("__instancecheck__", move |args, _| {
        let Some(&obj) = args.first() else {
            return PyVal::FALSE;
        };
        let matched = extract_hpy_inst_payload(obj).is_some_and(|p| p.type_bits == ty_h.i);
        PyVal::from_bool(matched)
    });
    let repr_s = format!("<class '{name}'>");
    let repr_fn = make_fn("__repr__", move |_, _| {
        pyc_rt::heap::make_str(repr_s.clone())
    });
    let name_val = pyc_rt::heap::make_str(short_name);

    if let Some(id) = ty_val.as_obj() {
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PycObj::NativeObj { attrs, .. } = o {
                *attrs = vec![
                    ("__call__".to_owned(), call_fn),
                    ("__instancecheck__".to_owned(), inst_check),
                    ("__name__".to_owned(), name_val),
                    ("__repr__".to_owned(), repr_fn),
                ];
            }
        });
    }
    hpy_owned(ty_val)
}

unsafe extern "C" fn hpy_new(ctx: *mut HPyContext, h_type: HPy, data: *mut *mut c_void) -> HPy {
    let Some(meta) = extract_hpy_type_meta(h_type) else {
        let _ = pyc_rt::heap::raise_msg("TypeError", "HPy_New requires an HPy type");
        return HPy::NULL;
    };
    let (inst_h, ptr) = alloc_hpy_instance(ctx, h_type, &meta);
    if !data.is_null() {
        unsafe { *data = ptr };
    }
    inst_h
}

unsafe extern "C" fn hpy_as_struct_object(_ctx: *mut HPyContext, h: HPy) -> *mut c_void {
    extract_hpy_inst_payload(h.to_val()).map_or(std::ptr::null_mut(), |p| p.data_ptr as *mut c_void)
}

unsafe extern "C" fn hpy_getattr_s(_ctx: *mut HPyContext, obj: HPy, name: *const c_char) -> HPy {
    if name.is_null() {
        return HPy::NULL;
    }
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let res = ops::py_getattr(obj.to_val(), &attr);
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

unsafe extern "C" fn hpy_setattr_s(
    _ctx: *mut HPyContext,
    obj: HPy,
    name: *const c_char,
    val: HPy,
) -> c_int {
    if name.is_null() {
        return -1;
    }
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    ops::py_setattr(obj.to_val(), &attr, val.to_val());
    if ops::has_exc() { -1 } else { 0 }
}

unsafe extern "C" fn hpy_hasattr_s(_ctx: *mut HPyContext, obj: HPy, name: *const c_char) -> c_int {
    if name.is_null() {
        return 0;
    }
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let _ = ops::py_getattr(obj.to_val(), &attr);
    if ops::has_exc() {
        ops::clear_exc();
        0
    } else {
        1
    }
}

unsafe extern "C" fn hpy_repr(_ctx: *mut HPyContext, h: HPy) -> HPy {
    let s = fmt::py_repr(h.to_val());
    hpy_owned(pyc_rt::heap::make_str(s))
}

unsafe extern "C" fn hpy_str(_ctx: *mut HPyContext, h: HPy) -> HPy {
    let s = fmt::py_str(h.to_val());
    hpy_owned(pyc_rt::heap::make_str(s))
}

unsafe extern "C" fn hpy_is_true(_ctx: *mut HPyContext, h: HPy) -> c_int {
    c_int::from(ops::py_truthy(h.to_val()))
}

unsafe extern "C" fn hpy_richcompare_bool(
    _ctx: *mut HPyContext,
    v: HPy,
    w: HPy,
    op: c_int,
) -> c_int {
    let av = v.to_val();
    let bv = w.to_val();
    let res = match op {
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

unsafe extern "C" fn hpy_type(_ctx: *mut HPyContext, obj: HPy) -> HPy {
    if let Some(p) = extract_hpy_inst_payload(obj.to_val()) {
        return hpy_owned(PyVal::from_bits(p.type_bits));
    }
    let ty = with_rt(|rt| rt.type_of(obj.to_val()));
    hpy_owned(ty)
}

unsafe extern "C" fn hpy_typecheck(_ctx: *mut HPyContext, obj: HPy, tp: HPy) -> c_int {
    if let Some(p) = extract_hpy_inst_payload(obj.to_val()) {
        return c_int::from(p.type_bits == tp.i);
    }
    let isinst = with_rt(|rt| {
        rt.builtins
            .get("isinstance")
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    let r = ops::call_value(isinst, &[obj.to_val(), tp.to_val()], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        0
    } else {
        c_int::from(ops::py_truthy(r))
    }
}

unsafe extern "C" fn hpy_bool_from_bool(_ctx: *mut HPyContext, v: c_int) -> HPy {
    HPy::from_val(PyVal::from_bool(v != 0))
}

unsafe extern "C" fn hpy_module_create(ctx: *mut HPyContext, def: *mut HPyModuleDef) -> HPy {
    if def.is_null() {
        return HPy::NULL;
    }
    let name = if unsafe { (*def).name.is_null() } {
        "hpy_ext".to_owned()
    } else {
        unsafe { CStr::from_ptr((*def).name) }
            .to_string_lossy()
            .into_owned()
    };

    let mod_val = with_rt_mut(|rt| {
        let ns = rt.make_str(name.clone());
        rt.alloc(PycObj::Module {
            name: name.clone(),
            attrs: pyc_rt::OrderedAttrMap::from_vec(vec![("__name__".to_owned(), ns)]),
        })
    });
    let self_h = HPy::from_val(mod_val);
    let ctx_addr = ctx as usize;

    let mut attrs = vec![("__name__".to_owned(), pyc_rt::heap::make_str(name))];
    let mut exec_slots: Vec<usize> = Vec::new();

    let mut dp = unsafe { (*def).defines };
    while !dp.is_null() && unsafe { !(*dp).is_null() } {
        let d = unsafe { *dp };
        let kind = unsafe { (*d).kind };
        if kind == HPY_DEF_KIND_METH {
            let m = unsafe { (*d).data.meth };
            if !m.name.is_null() && !m.impl_fn.is_null() {
                let mname = unsafe { CStr::from_ptr(m.name) }
                    .to_string_lossy()
                    .into_owned();
                let impl_addr = m.impl_fn as usize;
                let sig = m.signature;
                let f = make_fn(&mname, move |args, kw| {
                    invoke_hpy_method(ctx_addr, self_h, impl_addr, sig, args, kw)
                });
                attrs.push((mname, f));
            }
        } else if kind == HPY_DEF_KIND_SLOT {
            let s = unsafe { (*d).data.slot };
            if s.slot == HPY_MOD_EXEC && !s.impl_fn.is_null() {
                exec_slots.push(s.impl_fn as usize);
            }
        }
        dp = unsafe { dp.add(1) };
    }

    if let Some(id) = mod_val.as_obj() {
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PycObj::Module { attrs: ma, .. } = o {
                *ma = pyc_rt::OrderedAttrMap::from_vec(attrs);
            }
        });
    }

    for exec_addr in exec_slots {
        let efn: HPyFuncModExec = unsafe { std::mem::transmute(exec_addr) };
        let rc = unsafe { efn(ctx, self_h) };
        if rc < 0 {
            return HPy::NULL;
        }
    }
    self_h
}

fn get_hpy_ctx() -> *mut HPyContext {
    static CTX_ADDR: OnceLock<usize> = OnceLock::new();
    *CTX_ADDR.get_or_init(|| {
        let exc = |n: &str| {
            HPy::from_val(with_rt(|rt| {
                rt.exc_classes.get(n).copied().unwrap_or(PyVal::NONE)
            }))
        };
        let b = Box::new(HPyContext {
            abi_version: 9,
            h_none: HPy::from_val(PyVal::NONE),
            h_true: HPy::from_val(PyVal::TRUE),
            h_false: HPy::from_val(PyVal::FALSE),
            h_value_error: exc("ValueError"),
            h_type_error: exc("TypeError"),
            h_runtime_error: exc("RuntimeError"),
            h_zero_div_error: exc("ZeroDivisionError"),
            h_index_error: exc("IndexError"),
            h_key_error: exc("KeyError"),
            ctx_dup: hpy_dup,
            ctx_close: hpy_close,
            ctx_module_create: hpy_module_create,
            ctx_long_from_ll: hpy_long_from_ll,
            ctx_long_as_ll: hpy_long_as_ll,
            ctx_float_from_f64: hpy_float_from_f64,
            ctx_float_as_f64: hpy_float_as_f64,
            ctx_unicode_from_str: hpy_unicode_from_str,
            ctx_unicode_as_utf8: hpy_unicode_as_utf8,
            ctx_bytes_from_str: hpy_bytes_from_str,
            ctx_bytes_as_str: hpy_bytes_as_str,
            ctx_bytes_size: hpy_bytes_size,
            ctx_list_new: hpy_list_new,
            ctx_list_append: hpy_list_append,
            ctx_tuple_from_array: hpy_tuple_from_array,
            ctx_dict_new: hpy_dict_new,
            ctx_length: hpy_length,
            ctx_getitem: hpy_getitem,
            ctx_getitem_i: hpy_getitem_i,
            ctx_setitem: hpy_setitem,
            ctx_setitem_s: hpy_setitem_s,
            ctx_add: hpy_add,
            ctx_sub: hpy_sub,
            ctx_mul: hpy_mul,
            ctx_call_tuple_dict: hpy_call_tuple_dict,
            ctx_err_set_string: hpy_err_set_string,
            ctx_err_occurred: hpy_err_occurred,
            ctx_err_clear: hpy_err_clear,
            ctx_field_store: hpy_field_store,
            ctx_field_load: hpy_field_load,
            ctx_global_store: hpy_global_store,
            ctx_global_load: hpy_global_load,
            ctx_tracker_new: hpy_tracker_new,
            ctx_tracker_add: hpy_tracker_add,
            ctx_tracker_forget_all: hpy_tracker_forget_all,
            ctx_tracker_close: hpy_tracker_close,
            ctx_type_from_spec: hpy_type_from_spec,
            ctx_new: hpy_new,
            ctx_as_struct_object: hpy_as_struct_object,
            ctx_getattr_s: hpy_getattr_s,
            ctx_setattr_s: hpy_setattr_s,
            ctx_hasattr_s: hpy_hasattr_s,
            ctx_repr: hpy_repr,
            ctx_str: hpy_str,
            ctx_is_true: hpy_is_true,
            ctx_richcompare_bool: hpy_richcompare_bool,
            ctx_type: hpy_type,
            ctx_typecheck: hpy_typecheck,
            ctx_bool_from_bool: hpy_bool_from_bool,
        });
        Box::into_raw(b) as usize
    }) as *mut HPyContext
}

// =========================================================================
// Part 3: Clean-Room Native Extension Importer (Tried BEFORE Tier-1 Bridge)
// =========================================================================

fn collect_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let live = with_rt_mut(|rt| {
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
    for p in live {
        if !p.is_empty() {
            dirs.push(PathBuf::from(p));
        }
    }
    let isolated = with_rt(|rt| rt.isolated);
    if !isolated {
        if let Ok(env_pp) = std::env::var("PYTHONPATH") {
            for p in env_pp.split(':') {
                if !p.is_empty() {
                    let pb = PathBuf::from(p);
                    if !dirs.contains(&pb) {
                        dirs.push(pb);
                    }
                }
            }
        }
        dirs.push(PathBuf::from("."));
    }
    if let Some(ext_dir) = pyc_rt::heap::materialize_bundled_ext_dir()
        && !dirs.contains(&ext_dir)
    {
        dirs.insert(0, ext_dir);
    }
    dirs
}

fn native_capi_import_hook(mod_name: &str) -> Option<PyVal> {
    let leaf = mod_name.rsplit('.').next().unwrap_or(mod_name);
    let rel_dir = mod_name.replace('.', "/");
    let suffixes = [
        ".pyc_capi.so",
        ".hpy.so",
        ".abi3.so",
        ".so",
        ".cpython-314-x86_64-linux-gnu.so",
    ];

    let dirs = collect_search_dirs();
    for dir in dirs {
        for suf in suffixes {
            let cand = dir.join(format!("{rel_dir}{suf}"));
            if !cand.is_file() {
                continue;
            }
            let Ok(cpath) = CString::new(cand.to_string_lossy().as_bytes()) else {
                continue;
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }

            // 1. Check for Native HPy entry point (`HPyInit_<leaf>`)
            if let Ok(hsym) = CString::new(format!("HPyInit_{leaf}")) {
                let hinit = unsafe { dlsym(handle, hsym.as_ptr()) };
                if !hinit.is_null() {
                    let init_fn: unsafe extern "C" fn(*mut HPyContext) -> HPy =
                        unsafe { std::mem::transmute(hinit) };
                    let m = unsafe { init_fn(get_hpy_ctx()) };
                    if m.i != 0 {
                        return Some(m.to_val());
                    }
                    return None;
                }
            }

            // 2. Check for Clean-Room `abi3` / Core C-API marker (`pyc_capi_native_abi_version`) + `PyInit_<leaf>`
            let marker = unsafe { dlsym(handle, c"pyc_capi_native_abi_version".as_ptr()) };
            if !marker.is_null()
                && let Ok(psym) = CString::new(format!("PyInit_{leaf}"))
            {
                let pinit = unsafe { dlsym(handle, psym.as_ptr()) };
                if !pinit.is_null() {
                    let init_fn: unsafe extern "C" fn() -> *mut PycPyObject =
                        unsafe { std::mem::transmute(pinit) };
                    let m = with_capi_frame(|| unsafe { init_fn() });
                    if !m.is_null() {
                        // Phase 36: PEP 489 multi-phase module initialization (`PyModuleDef_Init`)
                        if let Some(mp_mod) = abi3_ext::try_exec_multiphase_marker(m) {
                            return Some(mp_mod);
                        }
                        return Some(unsafe { ptr_to_pyval_owned(m) });
                    }
                    return None;
                }
            }

            // Not a Phase 11 clean-room native module -> close handle and let Phase 10 bridge handle it!
            unsafe { dlclose(handle) };
        }
    }
    None
}

/// Registers the Phase 11/36 Clean-Room Native C-API (HPy 0.9 + `abi3` + Core C-API) hooks.
pub fn init_native_capi() {
    register_native_capi_import_hook(native_capi_import_hook);
    register_native_buffer_hook(acquire_native_buffer);
    pyc_rt::dlpack::register_capi_dlpack_hook(abi3_ext::consume_capi_dlpack_capsule);
}
