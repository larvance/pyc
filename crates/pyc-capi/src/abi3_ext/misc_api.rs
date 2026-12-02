//! `PyErr_*`, `PyExc_*`, `PyEval_*`, `PyMem_*`, `PyObject_*`, `PyDict_*`, and `PySet_*`.

#[allow(unused_imports)]
use super::*;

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
