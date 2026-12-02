//! Exported `pyc_Py*` clean-room Stable ABI (`abi3`) and core C-API symbols.

#[allow(unused_imports)]
use super::*;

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
