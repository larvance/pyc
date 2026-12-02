//! Foreign CPython object proxy wrapper, subclassing, and weakref hooks.

#[allow(unused_imports)]
use super::*;

pub(super) fn wrap_foreign_pyobj(api: &'static CPyApi, ptr: *mut CPythonObject) -> PyVal {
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

pub(super) fn foreign_subclass_hook(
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

pub(super) fn foreign_weakref_hook(target: PyVal, callback: Option<PyVal>) -> Option<PyVal> {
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
