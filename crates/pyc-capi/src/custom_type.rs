//! Custom C `PyTypeObject` instance wrapping and slot dispatch.

#[allow(unused_imports)]
use super::*;

/// Owned handle to a clean-room C custom `PyTypeObject` instance (`tp_alloc` allocated).
pub(super) struct CustomCInstHandle {
    pub(super) ptr: usize,
}

impl Drop for CustomCInstHandle {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe { pyc_Py_DecRef(self.ptr as *mut PycPyObject) };
        }
    }
}

pub(super) fn extract_custom_inst_ptr(v: PyVal) -> Option<usize> {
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

pub(super) fn invoke_c_method(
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

pub(super) fn wrap_custom_instance(inst: *mut PycPyObject) -> PyVal {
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
pub(super) fn acquire_native_buffer(obj: PyVal) -> Option<PyBufferView> {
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
