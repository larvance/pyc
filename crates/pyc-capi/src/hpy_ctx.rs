//! Clean-room HPy 0.9 handle structs, `HPyContext` vtable, and core operations.

#[allow(unused_imports)]
use super::*;

// =========================================================================
// Part 2: Clean-Room Native HPy 0.9 Runtime (HPy == 64-bit NaN-boxed PyVal!)
// =========================================================================

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct HPy {
    pub i: u64,
}

impl HPy {
    pub(super) const NULL: Self = Self { i: 0 };
    #[inline]
    pub(super) fn from_val(v: PyVal) -> Self {
        Self { i: v.to_bits() }
    }
    #[inline]
    pub(super) fn to_val(self) -> PyVal {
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

pub(super) const HPY_FUNC_VARARGS: c_int = 1;
pub(super) const HPY_FUNC_KEYWORDS: c_int = 2;
pub(super) const HPY_FUNC_NOARGS: c_int = 3;
pub(super) const HPY_FUNC_O: c_int = 4;

pub(super) const HPY_DEF_KIND_METH: c_int = 1;
pub(super) const HPY_DEF_KIND_SLOT: c_int = 2;
pub(super) const HPY_DEF_KIND_MEMBER: c_int = 3;
pub(super) const HPY_DEF_KIND_GETSET: c_int = 4;

pub(super) const HPY_MP_ASS_SUBSCRIPT: c_int = 3;
pub(super) const HPY_MP_LENGTH: c_int = 4;
pub(super) const HPY_MP_SUBSCRIPT: c_int = 5;
pub(super) const HPY_NB_ADD: c_int = 7;
pub(super) const HPY_NB_MULTIPLY: c_int = 24;
pub(super) const HPY_NB_NEGATIVE: c_int = 25;
pub(super) const HPY_NB_SUBTRACT: c_int = 31;
pub(super) const HPY_SQ_ITEM: c_int = 44;
pub(super) const HPY_SQ_LENGTH: c_int = 45;
pub(super) const HPY_TP_CALL: c_int = 50;
pub(super) const HPY_TP_HASH: c_int = 59;
pub(super) const HPY_TP_INIT: c_int = 60;
pub(super) const HPY_TP_NEW: c_int = 65;
pub(super) const HPY_TP_REPR: c_int = 66;
pub(super) const HPY_TP_RICHCOMPARE: c_int = 67;
pub(super) const HPY_TP_STR: c_int = 70;
pub(super) const HPY_TP_DESTROY: c_int = 1000;
pub(super) const HPY_MOD_EXEC: c_int = 2000;

pub(super) type HPyFuncNoargs = unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy;
pub(super) type HPyFuncO = unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy;
pub(super) type HPyFuncVarargs =
    unsafe extern "C" fn(*mut HPyContext, HPy, *const HPy, usize) -> HPy;
pub(super) type HPyFuncKeywords =
    unsafe extern "C" fn(*mut HPyContext, HPy, *const HPy, usize, HPy) -> HPy;
pub(super) type HPyFuncDestroy = unsafe extern "C" fn(*mut c_void);
pub(super) type HPyFuncInit =
    unsafe extern "C" fn(*mut HPyContext, HPy, *const HPy, isize, HPy) -> c_int;
pub(super) type HPyFuncNew =
    unsafe extern "C" fn(*mut HPyContext, HPy, *const HPy, isize, HPy) -> HPy;
pub(super) type HPyFuncUnary = unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy;
pub(super) type HPyFuncBinary = unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy;
pub(super) type HPyFuncRichCmp = unsafe extern "C" fn(*mut HPyContext, HPy, HPy, c_int) -> HPy;
pub(super) type HPyFuncHash = unsafe extern "C" fn(*mut HPyContext, HPy) -> isize;
pub(super) type HPyFuncLen = unsafe extern "C" fn(*mut HPyContext, HPy) -> isize;
pub(super) type HPyFuncSsizeArg = unsafe extern "C" fn(*mut HPyContext, HPy, isize) -> HPy;
pub(super) type HPyFuncObjObjArg = unsafe extern "C" fn(*mut HPyContext, HPy, HPy, HPy) -> c_int;
pub(super) type HPyFuncGetter = unsafe extern "C" fn(*mut HPyContext, HPy, *mut c_void) -> HPy;
pub(super) type HPyFuncSetter =
    unsafe extern "C" fn(*mut HPyContext, HPy, HPy, *mut c_void) -> c_int;
pub(super) type HPyFuncModExec = unsafe extern "C" fn(*mut HPyContext, HPy) -> c_int;

#[derive(Copy, Clone)]
#[repr(C)]
pub(super) struct HPyMeth {
    pub(super) name: *const c_char,
    pub(super) impl_fn: *mut c_void,
    pub(super) signature: c_int,
    pub(super) doc: *const c_char,
}

#[derive(Copy, Clone)]
#[repr(C)]
pub(super) struct HPySlot {
    pub(super) slot: c_int,
    pub(super) impl_fn: *mut c_void,
    pub(super) cpy_trampoline: *mut c_void,
}

#[derive(Copy, Clone)]
#[repr(C)]
pub(super) struct HPyMember {
    pub(super) name: *const c_char,
    pub(super) kind: c_int,
    pub(super) offset: isize,
    pub(super) readonly: c_int,
    pub(super) doc: *const c_char,
}

#[derive(Copy, Clone)]
#[repr(C)]
pub(super) struct HPyGetSet {
    pub(super) name: *const c_char,
    pub(super) getter_impl: *mut c_void,
    pub(super) setter_impl: *mut c_void,
    pub(super) doc: *const c_char,
    pub(super) closure: *mut c_void,
}

#[derive(Copy, Clone)]
#[repr(C)]
pub(super) union HPyDefData {
    pub(super) meth: HPyMeth,
    pub(super) slot: HPySlot,
    pub(super) member: HPyMember,
    pub(super) getset: HPyGetSet,
}

#[repr(C)]
pub(super) struct HPyDef {
    pub(super) kind: c_int,
    pub(super) data: HPyDefData,
}

#[repr(C)]
pub(super) struct HPyModuleDef {
    pub(super) name: *const c_char,
    pub(super) doc: *const c_char,
    pub(super) size: isize,
    pub(super) defines: *mut *mut HPyDef,
}

#[repr(C)]
pub(super) struct HPyTypeSpec {
    pub(super) name: *const c_char,
    pub(super) basicsize: c_int,
    pub(super) itemsize: c_int,
    pub(super) flags: c_ulong,
    pub(super) defines: *mut *mut HPyDef,
}

#[repr(C)]
pub(super) struct HPyTypeSpecParam {
    pub(super) kind: c_int,
    pub(super) object: HPy,
}

#[repr(C)]
pub(super) struct HPyContext {
    pub(super) abi_version: c_int,
    pub(super) h_none: HPy,
    pub(super) h_true: HPy,
    pub(super) h_false: HPy,
    pub(super) h_value_error: HPy,
    pub(super) h_type_error: HPy,
    pub(super) h_runtime_error: HPy,
    pub(super) h_zero_div_error: HPy,
    pub(super) h_index_error: HPy,
    pub(super) h_key_error: HPy,

    pub(super) ctx_dup: unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy,
    pub(super) ctx_close: unsafe extern "C" fn(*mut HPyContext, HPy),
    pub(super) ctx_module_create: unsafe extern "C" fn(*mut HPyContext, *mut HPyModuleDef) -> HPy,

    pub(super) ctx_long_from_ll: unsafe extern "C" fn(*mut HPyContext, c_longlong) -> HPy,
    pub(super) ctx_long_as_ll: unsafe extern "C" fn(*mut HPyContext, HPy) -> c_longlong,
    pub(super) ctx_float_from_f64: unsafe extern "C" fn(*mut HPyContext, c_double) -> HPy,
    pub(super) ctx_float_as_f64: unsafe extern "C" fn(*mut HPyContext, HPy) -> c_double,

    pub(super) ctx_unicode_from_str: unsafe extern "C" fn(*mut HPyContext, *const c_char) -> HPy,
    pub(super) ctx_unicode_as_utf8:
        unsafe extern "C" fn(*mut HPyContext, HPy, *mut isize) -> *const c_char,
    pub(super) ctx_bytes_from_str:
        unsafe extern "C" fn(*mut HPyContext, *const c_char, isize) -> HPy,
    pub(super) ctx_bytes_as_str: unsafe extern "C" fn(*mut HPyContext, HPy) -> *const c_char,
    pub(super) ctx_bytes_size: unsafe extern "C" fn(*mut HPyContext, HPy) -> isize,

    pub(super) ctx_list_new: unsafe extern "C" fn(*mut HPyContext, isize) -> HPy,
    pub(super) ctx_list_append: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> c_int,
    pub(super) ctx_tuple_from_array:
        unsafe extern "C" fn(*mut HPyContext, *const HPy, isize) -> HPy,
    pub(super) ctx_dict_new: unsafe extern "C" fn(*mut HPyContext) -> HPy,

    pub(super) ctx_length: unsafe extern "C" fn(*mut HPyContext, HPy) -> isize,
    pub(super) ctx_getitem: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy,
    pub(super) ctx_getitem_i: unsafe extern "C" fn(*mut HPyContext, HPy, isize) -> HPy,
    pub(super) ctx_setitem: unsafe extern "C" fn(*mut HPyContext, HPy, HPy, HPy) -> c_int,
    pub(super) ctx_setitem_s:
        unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char, HPy) -> c_int,

    pub(super) ctx_add: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy,
    pub(super) ctx_sub: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy,
    pub(super) ctx_mul: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> HPy,
    pub(super) ctx_call_tuple_dict: unsafe extern "C" fn(*mut HPyContext, HPy, HPy, HPy) -> HPy,

    pub(super) ctx_err_set_string: unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char),
    pub(super) ctx_err_occurred: unsafe extern "C" fn(*mut HPyContext) -> c_int,
    pub(super) ctx_err_clear: unsafe extern "C" fn(*mut HPyContext),

    // Phase 36: HPy 0.9 slots (appended to preserve Phase 11 binary compatibility)
    pub(super) ctx_field_store: unsafe extern "C" fn(*mut HPyContext, HPy, *mut HPyField, HPy),
    pub(super) ctx_field_load: unsafe extern "C" fn(*mut HPyContext, HPy, HPyField) -> HPy,
    pub(super) ctx_global_store: unsafe extern "C" fn(*mut HPyContext, *mut HPyGlobal, HPy),
    pub(super) ctx_global_load: unsafe extern "C" fn(*mut HPyContext, HPyGlobal) -> HPy,
    pub(super) ctx_tracker_new: unsafe extern "C" fn(*mut HPyContext, isize) -> HPyTracker,
    pub(super) ctx_tracker_add: unsafe extern "C" fn(*mut HPyContext, HPyTracker, HPy) -> c_int,
    pub(super) ctx_tracker_forget_all: unsafe extern "C" fn(*mut HPyContext, HPyTracker),
    pub(super) ctx_tracker_close: unsafe extern "C" fn(*mut HPyContext, HPyTracker),
    pub(super) ctx_type_from_spec:
        unsafe extern "C" fn(*mut HPyContext, *mut HPyTypeSpec, *mut HPyTypeSpecParam) -> HPy,
    pub(super) ctx_new: unsafe extern "C" fn(*mut HPyContext, HPy, *mut *mut c_void) -> HPy,
    pub(super) ctx_as_struct_object: unsafe extern "C" fn(*mut HPyContext, HPy) -> *mut c_void,
    pub(super) ctx_getattr_s: unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char) -> HPy,
    pub(super) ctx_setattr_s:
        unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char, HPy) -> c_int,
    pub(super) ctx_hasattr_s: unsafe extern "C" fn(*mut HPyContext, HPy, *const c_char) -> c_int,
    pub(super) ctx_repr: unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy,
    pub(super) ctx_str: unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy,
    pub(super) ctx_is_true: unsafe extern "C" fn(*mut HPyContext, HPy) -> c_int,
    pub(super) ctx_richcompare_bool:
        unsafe extern "C" fn(*mut HPyContext, HPy, HPy, c_int) -> c_int,
    pub(super) ctx_type: unsafe extern "C" fn(*mut HPyContext, HPy) -> HPy,
    pub(super) ctx_typecheck: unsafe extern "C" fn(*mut HPyContext, HPy, HPy) -> c_int,
    pub(super) ctx_bool_from_bool: unsafe extern "C" fn(*mut HPyContext, c_int) -> HPy,
}

pub(super) unsafe extern "C" fn hpy_dup(_ctx: *mut HPyContext, h: HPy) -> HPy {
    if h.i != 0 {
        inc_ref(h.to_val());
    }
    h
}

pub(super) unsafe extern "C" fn hpy_close(_ctx: *mut HPyContext, h: HPy) {
    if h.i != 0 {
        dec_ref(h.to_val());
    }
}

#[inline]
pub(super) fn hpy_owned(v: PyVal) -> HPy {
    inc_ref(v);
    HPy::from_val(v)
}

pub(super) unsafe extern "C" fn hpy_long_from_ll(_ctx: *mut HPyContext, v: c_longlong) -> HPy {
    hpy_owned(pyc_rt::heap::make_int(v))
}

pub(super) unsafe extern "C" fn hpy_long_as_ll(_ctx: *mut HPyContext, h: HPy) -> c_longlong {
    if let Some(n) = pyc_rt::heap::as_i64(h.to_val()) {
        return n;
    }
    with_rt_mut(|rt| {
        let _ = rt.raise_msg("TypeError", "an integer is required");
    });
    -1
}

pub(super) unsafe extern "C" fn hpy_float_from_f64(_ctx: *mut HPyContext, v: c_double) -> HPy {
    HPy::from_val(PyVal::from_float(v))
}

pub(super) unsafe extern "C" fn hpy_float_as_f64(_ctx: *mut HPyContext, h: HPy) -> c_double {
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

pub(super) unsafe extern "C" fn hpy_unicode_from_str(
    _ctx: *mut HPyContext,
    s: *const c_char,
) -> HPy {
    let txt = if s.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    };
    hpy_owned(pyc_rt::heap::make_str(txt))
}

pub(super) unsafe extern "C" fn hpy_unicode_as_utf8(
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

pub(super) unsafe extern "C" fn hpy_bytes_from_str(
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

pub(super) unsafe extern "C" fn hpy_bytes_as_str(_ctx: *mut HPyContext, h: HPy) -> *const c_char {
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

pub(super) unsafe extern "C" fn hpy_bytes_size(_ctx: *mut HPyContext, h: HPy) -> isize {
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

pub(super) unsafe extern "C" fn hpy_list_new(_ctx: *mut HPyContext, len: isize) -> HPy {
    let n = len.max(0) as usize;
    hpy_owned(pyc_rt::heap::make_list(vec![PyVal::NONE; n]))
}

pub(super) unsafe extern "C" fn hpy_list_append(
    _ctx: *mut HPyContext,
    list: HPy,
    item: HPy,
) -> c_int {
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

pub(super) unsafe extern "C" fn hpy_tuple_from_array(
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

pub(super) unsafe extern "C" fn hpy_dict_new(_ctx: *mut HPyContext) -> HPy {
    hpy_owned(pyc_rt::heap::make_dict_empty())
}

pub(super) unsafe extern "C" fn hpy_length(_ctx: *mut HPyContext, h: HPy) -> isize {
    let lv = ops::py_len(h.to_val());
    if ops::has_exc() {
        return -1;
    }
    lv.unwrap_or(-1) as isize
}

pub(super) unsafe extern "C" fn hpy_getitem(_ctx: *mut HPyContext, obj: HPy, key: HPy) -> HPy {
    let res = ops::py_getitem(obj.to_val(), key.to_val());
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

pub(super) unsafe extern "C" fn hpy_getitem_i(_ctx: *mut HPyContext, obj: HPy, idx: isize) -> HPy {
    let k = pyc_rt::heap::make_int(idx as i64);
    let res = ops::py_getitem(obj.to_val(), k);
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

pub(super) unsafe extern "C" fn hpy_setitem(
    _ctx: *mut HPyContext,
    obj: HPy,
    key: HPy,
    val: HPy,
) -> c_int {
    ops::py_setitem(obj.to_val(), key.to_val(), val.to_val());
    if ops::has_exc() { -1 } else { 0 }
}

pub(super) unsafe extern "C" fn hpy_setitem_s(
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

pub(super) unsafe extern "C" fn hpy_add(_ctx: *mut HPyContext, a: HPy, b: HPy) -> HPy {
    let res = ops::py_binop(ops::BINOP_ADD, a.to_val(), b.to_val());
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

pub(super) unsafe extern "C" fn hpy_sub(_ctx: *mut HPyContext, a: HPy, b: HPy) -> HPy {
    let res = ops::py_binop(ops::BINOP_SUB, a.to_val(), b.to_val());
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

pub(super) unsafe extern "C" fn hpy_mul(_ctx: *mut HPyContext, a: HPy, b: HPy) -> HPy {
    let res = ops::py_binop(ops::BINOP_MUL, a.to_val(), b.to_val());
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

pub(super) unsafe extern "C" fn hpy_call_tuple_dict(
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

pub(super) unsafe extern "C" fn hpy_err_set_string(
    _ctx: *mut HPyContext,
    exc_type: HPy,
    msg: *const c_char,
) {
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

pub(super) unsafe extern "C" fn hpy_err_occurred(_ctx: *mut HPyContext) -> c_int {
    c_int::from(ops::has_exc())
}

pub(super) unsafe extern "C" fn hpy_err_clear(_ctx: *mut HPyContext) {
    ops::clear_exc();
}

// --- HPy 0.9: HPyField, HPyGlobal, HPyTracker ---

pub(super) unsafe extern "C" fn hpy_field_store(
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

pub(super) unsafe extern "C" fn hpy_field_load(
    _ctx: *mut HPyContext,
    _source: HPy,
    pf: HPyField,
) -> HPy {
    if pf.i == 0 {
        return HPy::NULL;
    }
    inc_ref(PyVal::from_bits(pf.i));
    HPy { i: pf.i }
}

pub(super) unsafe extern "C" fn hpy_global_store(
    _ctx: *mut HPyContext,
    global: *mut HPyGlobal,
    h: HPy,
) {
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

pub(super) unsafe extern "C" fn hpy_global_load(_ctx: *mut HPyContext, global: HPyGlobal) -> HPy {
    if global.i == 0 {
        return HPy::NULL;
    }
    inc_ref(PyVal::from_bits(global.i));
    HPy { i: global.i }
}

pub(super) unsafe extern "C" fn hpy_tracker_new(_ctx: *mut HPyContext, size: isize) -> HPyTracker {
    let v: Box<Vec<u64>> = Box::new(Vec::with_capacity(size.max(0) as usize));
    HPyTracker {
        i: Box::into_raw(v) as usize,
    }
}

pub(super) unsafe extern "C" fn hpy_tracker_add(
    _ctx: *mut HPyContext,
    ht: HPyTracker,
    h: HPy,
) -> c_int {
    if ht.i == 0 {
        return -1;
    }
    let v = unsafe { &mut *(ht.i as *mut Vec<u64>) };
    v.push(h.i);
    0
}

pub(super) unsafe extern "C" fn hpy_tracker_forget_all(_ctx: *mut HPyContext, ht: HPyTracker) {
    if ht.i == 0 {
        return;
    }
    let v = unsafe { &mut *(ht.i as *mut Vec<u64>) };
    v.clear();
}

pub(super) unsafe extern "C" fn hpy_tracker_close(_ctx: *mut HPyContext, ht: HPyTracker) {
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
