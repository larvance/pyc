//! C scalar, array, pointer, `ctype` objects, and libffi callback closures.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_c_scalar_obj(kind: CTypeKind, init_bytes: Vec<u8>) -> PyVal {
    let is_str_buf = kind == CTypeKind::CharP && init_bytes.len() != 8;
    let mem = CMemObj::from_bytes(Arc::new(CTypeSpec::Scalar(kind)), init_bytes);
    let m_ga = mem.clone();
    let m_sa = mem.clone();
    let ga = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match attr.as_str() {
            "value" => {
                if is_str_buf {
                    let b = m_ga.read_slice(0, m_ga.size);
                    let trimmed = match b.iter().position(|&x| x == 0) {
                        Some(z) => b[..z].to_vec(),
                        None => b,
                    };
                    py_bytes_val(trimmed)
                } else {
                    read_scalar_bytes(kind, &m_ga.read_slice(0, kind.size_bytes()))
                }
            }
            "raw" => py_bytes_val(m_ga.read_slice(0, m_ga.size)),
            _ => raise_exc(
                "AttributeError",
                format!("c_value has no attribute '{attr}'"),
            ),
        }
    });
    let sa = make_fn("__setattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let val = args.get(1).copied().unwrap_or(PyVal::NONE);
        if attr == "value" {
            if is_str_buf {
                let raw = as_bytes_exact(val).unwrap_or_else(|| fmt::py_str(val).into_bytes());
                let mut padded = vec![0u8; m_sa.size];
                let n = raw.len().min(m_sa.size);
                padded[..n].copy_from_slice(&raw[..n]);
                m_sa.write_slice(0, &padded);
            } else {
                let mut keep = Vec::new();
                let slot = write_scalar_to_slot(kind, val, &mut keep);
                let sz = kind.size_bytes();
                m_sa.write_slice(0, &slot[..sz]);
            }
            return PyVal::NONE;
        }
        if attr == "raw" {
            let raw = as_bytes_exact(val).unwrap_or_else(|| fmt::py_str(val).into_bytes());
            let n = raw.len().min(m_sa.size);
            m_sa.write_slice(0, &raw[..n]);
            return PyVal::NONE;
        }
        raise_exc("AttributeError", format!("cannot set attribute '{attr}'"))
    });
    let m_len = mem.clone();
    let len_fn = make_fn("__len__", move |_, _| py_int_val(m_len.size as i64));
    make_native_obj_with(
        "c_value",
        vec![
            ("__getattr__".to_owned(), ga),
            ("__setattr__".to_owned(), sa),
            ("__len__".to_owned(), len_fn),
        ],
        mem,
    )
}

pub(super) fn make_array_instance(mem: CMemObj) -> PyVal {
    let (elem, len) = match mem.spec.as_ref() {
        CTypeSpec::Array { elem, len } => (Arc::clone(elem), *len),
        _ => return PyVal::NONE,
    };
    let esz = elem.size_bytes();

    let m_get = mem.clone();
    let e_get = Arc::clone(&elem);
    let m_set = mem.clone();
    let e_set = Arc::clone(&elem);
    let m_iter = mem.clone();
    let e_iter = Arc::clone(&elem);

    make_native_obj_with(
        "c_array",
        vec![
            (
                "__len__".to_owned(),
                make_fn("__len__", move |_, _| py_int_val(len as i64)),
            ),
            (
                "__getitem__".to_owned(),
                make_fn("c_array.__getitem__", move |args, _| {
                    let key = args.first().copied().unwrap_or(PyVal::NONE);
                    if let Some(mut idx) = as_i64(key) {
                        if idx < 0 {
                            idx += len as i64;
                        }
                        if idx < 0 || idx >= len as i64 {
                            return raise_exc("IndexError", "array index out of range");
                        }
                        return read_value_at(
                            &e_get,
                            m_get.base_addr + (idx as usize) * esz,
                            m_get._owner.clone(),
                        );
                    }
                    if let Some(sid) = key.as_obj() {
                        let sl = pyc_rt::arena::with_obj(sid, |o| match o {
                            PyObject::Slice { start, stop, step } => Some((*start, *stop, *step)),
                            _ => None,
                        })
                        .flatten();
                        if let Some((start, stop, step)) = sl {
                            let st = step.unwrap_or(1);
                            if st <= 0 {
                                return raise_exc("ValueError", "slice step must be positive");
                            }
                            let n = len as i64;
                            let lo =
                                start.map_or(0, |s| if s < 0 { (n + s).max(0) } else { s.min(n) });
                            let hi =
                                stop.map_or(n, |e| if e < 0 { (n + e).max(0) } else { e.min(n) });
                            let mut items = Vec::new();
                            let mut i = lo;
                            while i < hi {
                                items.push(read_value_at(
                                    &e_get,
                                    m_get.base_addr + (i as usize) * esz,
                                    m_get._owner.clone(),
                                ));
                                i += st;
                            }
                            return py_list_val(items);
                        }
                    }
                    raise_exc("TypeError", "array indices must be integers or slices")
                }),
            ),
            (
                "__setitem__".to_owned(),
                make_fn("c_array.__setitem__", move |args, _| {
                    let key = args.first().copied().unwrap_or(PyVal::NONE);
                    let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                    let Some(mut idx) = as_i64(key) else {
                        return raise_exc("TypeError", "array index must be int");
                    };
                    if idx < 0 {
                        idx += len as i64;
                    }
                    if idx < 0 || idx >= len as i64 {
                        return raise_exc("IndexError", "array index out of range");
                    }
                    if let Err(e) =
                        write_value_at(&e_set, m_set.base_addr + (idx as usize) * esz, val)
                    {
                        return raise_exc("TypeError", e);
                    }
                    PyVal::NONE
                }),
            ),
            (
                "__iter__".to_owned(),
                make_fn("c_array.__iter__", move |_, _| {
                    let mut items = Vec::with_capacity(len);
                    for i in 0..len {
                        items.push(read_value_at(
                            &e_iter,
                            m_iter.base_addr + i * esz,
                            m_iter._owner.clone(),
                        ));
                    }
                    ops::py_get_iter(py_list_val(items))
                }),
            ),
        ],
        mem,
    )
}

pub(super) fn make_pointer_instance(
    target: Arc<CTypeSpec>,
    pointee_addr: usize,
    keepalive: Option<PinnedBuf>,
) -> PyVal {
    let ptr_spec = Arc::new(CTypeSpec::Pointer {
        target: Arc::clone(&target),
    });
    let mem = CMemObj::from_bytes(ptr_spec, pointee_addr.to_ne_bytes().to_vec());
    let keep = Arc::new(Mutex::new(keepalive));

    let m_ga = mem.clone();
    let t_ga = Arc::clone(&target);
    let k_ga = Arc::clone(&keep);
    let m_sa = mem.clone();
    let t_sa = Arc::clone(&target);
    let m_get = mem.clone();
    let t_get = Arc::clone(&target);
    let k_get = Arc::clone(&keep);
    let m_set = mem.clone();
    let t_set = Arc::clone(&target);
    let m_bool = mem.clone();

    make_native_obj_with(
        "LP_ctype",
        vec![
            (
                "__getattr__".to_owned(),
                make_fn("LP.__getattr__", move |args, _| {
                    let attr = args
                        .first()
                        .and_then(|&v| as_str_exact(v))
                        .unwrap_or_default();
                    if attr != "contents" {
                        return raise_exc("AttributeError", attr);
                    }
                    let b = m_ga.read_slice(0, 8);
                    let addr = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                    if addr == 0 {
                        return raise_exc("ValueError", "NULL pointer access");
                    }
                    let owner = k_ga.lock().ok().and_then(|g| g.clone());
                    match t_ga.as_ref() {
                        CTypeSpec::Scalar(k) => {
                            // `p.contents` returns a c_value-like view whose `.value` reads/writes `*p`!
                            let view = CMemObj::view_at(Arc::clone(&t_ga), addr, owner);
                            let v_ga = view.clone();
                            let v_sa = view.clone();
                            let k_copy = *k;
                            make_native_obj_with(
                                "c_value",
                                vec![
                                    (
                                        "__getattr__".to_owned(),
                                        make_fn("__getattr__", move |a, _| {
                                            let nm = a
                                                .first()
                                                .map_or_else(String::new, |&x| fmt::py_str(x));
                                            if nm != "value" {
                                                return raise_exc("AttributeError", nm);
                                            }
                                            read_scalar_bytes(
                                                k_copy,
                                                &v_ga.read_slice(0, k_copy.size_bytes()),
                                            )
                                        }),
                                    ),
                                    (
                                        "__setattr__".to_owned(),
                                        make_fn("__setattr__", move |a, _| {
                                            let nm = a
                                                .first()
                                                .map_or_else(String::new, |&x| fmt::py_str(x));
                                            let val = a.get(1).copied().unwrap_or(PyVal::NONE);
                                            if nm != "value" {
                                                return raise_exc("AttributeError", nm);
                                            }
                                            let mut kp = Vec::new();
                                            let slot = write_scalar_to_slot(k_copy, val, &mut kp);
                                            v_sa.write_slice(0, &slot[..k_copy.size_bytes()]);
                                            PyVal::NONE
                                        }),
                                    ),
                                ],
                                view,
                            )
                        }
                        _ => read_value_at(&t_ga, addr, owner),
                    }
                }),
            ),
            (
                "__setattr__".to_owned(),
                make_fn("LP.__setattr__", move |args, _| {
                    let attr = args
                        .first()
                        .and_then(|&v| as_str_exact(v))
                        .unwrap_or_default();
                    let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                    if attr == "contents" {
                        if let Some(a) = extract_raw_addr(val) {
                            m_sa.write_slice(0, &a.to_ne_bytes());
                            return PyVal::NONE;
                        }
                        let b = m_sa.read_slice(0, 8);
                        let addr = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                        if let Err(e) = write_value_at(&t_sa, addr, val) {
                            return raise_exc("ValueError", e);
                        }
                        return PyVal::NONE;
                    }
                    raise_exc("AttributeError", attr)
                }),
            ),
            (
                "__getitem__".to_owned(),
                make_fn("LP.__getitem__", move |args, _| {
                    let idx = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
                    let b = m_get.read_slice(0, 8);
                    let base = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                    if base == 0 {
                        return raise_exc("ValueError", "NULL pointer access");
                    }
                    let elem_sz = t_get.size_bytes() as isize;
                    let target_addr = (base as isize + (idx as isize) * elem_sz) as usize;
                    let owner = k_get.lock().ok().and_then(|g| g.clone());
                    read_value_at(&t_get, target_addr, owner)
                }),
            ),
            (
                "__setitem__".to_owned(),
                make_fn("LP.__setitem__", move |args, _| {
                    let idx = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
                    let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                    let b = m_set.read_slice(0, 8);
                    let base = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                    if base == 0 {
                        return raise_exc("ValueError", "NULL pointer access");
                    }
                    let elem_sz = t_set.size_bytes() as isize;
                    let target_addr = (base as isize + (idx as isize) * elem_sz) as usize;
                    if let Err(e) = write_value_at(&t_set, target_addr, val) {
                        return raise_exc("TypeError", e);
                    }
                    PyVal::NONE
                }),
            ),
            (
                "__bool__".to_owned(),
                make_fn("LP.__bool__", move |_, _| {
                    let b = m_bool.read_slice(0, 8);
                    let addr = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                    PyVal::from_bool(addr != 0)
                }),
            ),
        ],
        mem,
    )
}

pub(super) fn wrap_struct_instance_from_mem(layout: Arc<StructLayout>, mem: CMemObj) -> PyVal {
    if let Some(cls) = layout.cls_val {
        let inst = pyc_rt::object_model::object_new(cls);
        let storage_obj = make_native_obj_with("_CStorage", Vec::new(), mem);
        pyc_rt::object_model::object_setattr(inst, "_c_storage", storage_obj);
        return inst;
    }
    make_native_obj_with("_CStruct", Vec::new(), mem)
}

pub(super) fn make_ctype_object(name: &str, spec: Arc<CTypeSpec>) -> PyVal {
    let s_call = Arc::clone(&spec);
    let s_mul = Arc::clone(&spec);
    let s_rmul = Arc::clone(&spec);
    let nm_mul = name.to_owned();
    let nm_rmul = name.to_owned();

    let call_fn = make_fn(name, move |args, _| match s_call.as_ref() {
        CTypeSpec::Scalar(kind) => {
            let v = args.first().copied().unwrap_or(PyVal::NONE);
            if *kind == CTypeKind::CharP {
                let raw = if v.is_none() {
                    Vec::new()
                } else {
                    as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes())
                };
                return make_c_scalar_obj(*kind, raw);
            }
            let mut keep = Vec::new();
            let slot = write_scalar_to_slot(*kind, v, &mut keep);
            let sz = kind.size_bytes().max(1);
            make_c_scalar_obj(*kind, slot[..sz].to_vec())
        }
        CTypeSpec::Array { elem, len } => {
            let mem = CMemObj::new_owned(Arc::clone(&s_call));
            let esz = elem.size_bytes();
            for (i, &val) in args.iter().take(*len).enumerate() {
                if let Err(e) = write_value_at(elem, mem.base_addr + i * esz, val) {
                    return raise_exc("TypeError", e);
                }
            }
            make_array_instance(mem)
        }
        CTypeSpec::Pointer { target } => {
            if let Some(&arg) = args.first() {
                if let Some(mem) = extract_mem_from_py(arg) {
                    return make_pointer_instance(Arc::clone(target), mem.base_addr, mem._owner);
                }
                if arg.is_none() {
                    return make_pointer_instance(Arc::clone(target), 0, None);
                }
                return raise_exc("TypeError", "pointer() argument must be a ctypes instance");
            }
            make_pointer_instance(Arc::clone(target), 0, None)
        }
        CTypeSpec::Struct(sl) => {
            let mem = CMemObj::new_owned(Arc::clone(&s_call));
            for (i, &v) in args.iter().enumerate() {
                if let Some(fl) = sl.fields.get(i)
                    && let Err(e) = write_field_to_mem(&mem, fl, v)
                {
                    return raise_exc("TypeError", e);
                }
            }
            wrap_struct_instance_from_mem(Arc::clone(sl), mem)
        }
        CTypeSpec::FuncPtr { restype, argtypes } => {
            let Some(&py_cb) = args.first() else {
                return raise_exc("TypeError", "CFUNCTYPE() missing callable");
            };
            match create_libffi_closure(Arc::clone(restype), argtypes.clone(), py_cb) {
                Ok(v) => v,
                Err(e) => raise_exc("RuntimeError", e),
            }
        }
    });

    let mul_fn = make_fn("__mul__", move |args, _| {
        let Some(n) = args.first().and_then(|&v| as_i64(v)) else {
            return py_not_implemented();
        };
        if n < 0 {
            return raise_exc("ValueError", "Array length must be >= 0");
        }
        let arr_spec = Arc::new(CTypeSpec::Array {
            elem: Arc::clone(&s_mul),
            len: n as usize,
        });
        make_ctype_object(&format!("{nm_mul}_Array_{n}"), arr_spec)
    });
    let rmul_fn = make_fn("__rmul__", move |args, _| {
        let Some(n) = args.first().and_then(|&v| as_i64(v)) else {
            return py_not_implemented();
        };
        if n < 0 {
            return raise_exc("ValueError", "Array length must be >= 0");
        }
        let arr_spec = Arc::new(CTypeSpec::Array {
            elem: Arc::clone(&s_rmul),
            len: n as usize,
        });
        make_ctype_object(&format!("{nm_rmul}_Array_{n}"), arr_spec)
    });

    make_native_obj_with(
        name,
        vec![
            ("__call__".to_owned(), call_fn),
            ("__mul__".to_owned(), mul_fn),
            ("__rmul__".to_owned(), rmul_fn),
        ],
        CTypeObj(spec),
    )
}

pub(super) fn spec_from_py_type(v: PyVal) -> Option<Arc<CTypeSpec>> {
    if v.is_none() {
        return Some(Arc::new(CTypeSpec::Scalar(CTypeKind::Void)));
    }
    if let Some(tag) = extract_payload::<CTypeObj>(v) {
        return Some(Arc::clone(&tag.0));
    }
    if let Some(cid) = v.as_obj()
        && let Ok(g) = struct_layouts().lock()
        && let Some(sl) = g.get(&cid)
    {
        return Some(Arc::new(CTypeSpec::Struct(Arc::clone(sl))));
    }
    None
}

// =========================================================================
// libffi Closures (`CFUNCTYPE`)
// =========================================================================

pub(super) struct ClosureState {
    pub(super) cif: Box<FfiCif>,
    pub(super) _ffi_arg_types: Vec<*mut c_void>,
    pub(super) arg_specs: Vec<Arc<CTypeSpec>>,
    pub(super) ret_spec: Arc<CTypeSpec>,
    pub(super) py_callable: PyVal,
}

pub(super) struct ClosureGuard {
    pub(super) closure_ptr: *mut c_void,
    pub(super) code_ptr: *mut c_void,
    pub(super) state_ptr: *mut ClosureState,
}

unsafe impl Send for ClosureGuard {}
unsafe impl Sync for ClosureGuard {}

impl Drop for ClosureGuard {
    fn drop(&mut self) {
        if !self.closure_ptr.is_null()
            && let Some(api) = load_libffi()
            && let Some(free_fn) = api.closure_free
        {
            unsafe {
                free_fn(self.closure_ptr);
            }
            self.closure_ptr = std::ptr::null_mut();
        }
        if !self.state_ptr.is_null() {
            let st = unsafe { Box::from_raw(self.state_ptr) };
            dec_ref(st.py_callable);
            self.state_ptr = std::ptr::null_mut();
        }
    }
}

unsafe extern "C" fn closure_trampoline(
    _cif: *mut FfiCif,
    ret: *mut c_void,
    args: *mut *mut c_void,
    user_data: *mut c_void,
) {
    if user_data.is_null() {
        return;
    }
    let state = unsafe { &*(user_data.cast::<ClosureState>()) };
    let mut py_args = Vec::with_capacity(state.arg_specs.len());
    for (i, spec) in state.arg_specs.iter().enumerate() {
        let arg_ptr = unsafe { *args.add(i) };
        let val = match spec.as_ref() {
            CTypeSpec::Scalar(k) => {
                let sz = k.size_bytes();
                let slice = if arg_ptr.is_null() || sz == 0 {
                    &[][..]
                } else {
                    unsafe { std::slice::from_raw_parts(arg_ptr.cast::<u8>(), sz) }
                };
                read_scalar_bytes(*k, slice)
            }
            CTypeSpec::Pointer { target } => {
                let addr = if arg_ptr.is_null() {
                    0usize
                } else {
                    unsafe { *(arg_ptr.cast::<usize>()) }
                };
                make_pointer_instance(Arc::clone(target), addr, None)
            }
            _ => {
                let addr = if arg_ptr.is_null() {
                    0usize
                } else {
                    unsafe { *(arg_ptr.cast::<usize>()) }
                };
                py_int_val(addr as i64)
            }
        };
        py_args.push(val);
    }

    let res = ops::call_value(state.py_callable, &py_args, &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return;
    }
    if ret.is_null() {
        return;
    }
    match state.ret_spec.as_ref() {
        CTypeSpec::Scalar(CTypeKind::Void) => {}
        CTypeSpec::Scalar(CTypeKind::Float) => unsafe {
            *(ret.cast::<f32>()) = as_f64(res).unwrap_or(0.0) as f32;
        },
        CTypeSpec::Scalar(CTypeKind::Double) => unsafe {
            *(ret.cast::<f64>()) = as_f64(res).unwrap_or(0.0);
        },
        CTypeSpec::Scalar(k) if k.is_signed_int() => unsafe {
            // libffi x86_64 requires writing signed integer returns as full `ffi_sarg` (`i64`)!
            *(ret.cast::<i64>()) = as_i64(res).unwrap_or(0);
        },
        CTypeSpec::Scalar(CTypeKind::Bool) => unsafe {
            *(ret.cast::<u64>()) = u64::from(ops::py_truthy(res));
        },
        CTypeSpec::Scalar(_) | CTypeSpec::Pointer { .. } | CTypeSpec::FuncPtr { .. } => unsafe {
            let v =
                extract_raw_addr(res).map_or_else(|| as_i64(res).unwrap_or(0) as u64, |a| a as u64);
            *(ret.cast::<u64>()) = v;
        },
        _ => {}
    }
}

pub(super) fn create_libffi_closure(
    restype: Arc<CTypeSpec>,
    argtypes: Vec<Arc<CTypeSpec>>,
    py_callable: PyVal,
) -> Result<PyVal, String> {
    let api = load_libffi().ok_or_else(|| "libffi.so.8 not available".to_owned())?;
    let alloc_fn = api
        .closure_alloc
        .ok_or_else(|| "ffi_closure_alloc not available".to_owned())?;
    let prep_loc_fn = api
        .prep_closure_loc
        .ok_or_else(|| "ffi_prep_closure_loc not available".to_owned())?;

    let mut ffi_arg_types: Vec<*mut c_void> = argtypes.iter().map(|s| s.ffi_type(api)).collect();
    let mut cif = Box::new(FfiCif {
        _opaque: [0u64; 16],
    });
    let rc = unsafe {
        (api.prep_cif)(
            &mut *cif,
            FFI_DEFAULT_ABI,
            ffi_arg_types.len() as c_uint,
            restype.ffi_type(api),
            if ffi_arg_types.is_empty() {
                std::ptr::null_mut()
            } else {
                ffi_arg_types.as_mut_ptr()
            },
        )
    };
    if rc != FFI_OK {
        return Err(format!("ffi_prep_cif for closure failed ({rc})"));
    }

    let mut code_ptr: *mut c_void = std::ptr::null_mut();
    // 128 bytes comfortably exceeds sizeof(ffi_closure) across x86_64/aarch64 Linux.
    let closure_ptr = unsafe { alloc_fn(128, &mut code_ptr) };
    if closure_ptr.is_null() || code_ptr.is_null() {
        return Err("ffi_closure_alloc failed".to_owned());
    }

    inc_ref(py_callable);
    let state = Box::new(ClosureState {
        cif,
        _ffi_arg_types: ffi_arg_types,
        arg_specs: argtypes,
        ret_spec: restype,
        py_callable,
    });
    let state_ptr = Box::into_raw(state);
    let prep_rc = unsafe {
        prep_loc_fn(
            closure_ptr,
            &mut *(*state_ptr).cif,
            closure_trampoline,
            state_ptr.cast::<c_void>(),
            code_ptr,
        )
    };
    if prep_rc != FFI_OK {
        let st = unsafe { Box::from_raw(state_ptr) };
        dec_ref(st.py_callable);
        if let Some(free_fn) = api.closure_free {
            unsafe {
                free_fn(closure_ptr);
            }
        }
        return Err(format!("ffi_prep_closure_loc failed ({prep_rc})"));
    }

    let guard = Arc::new(ClosureGuard {
        closure_ptr,
        code_ptr,
        state_ptr,
    });
    let g_call = Arc::clone(&guard);
    Ok(make_native_obj_with(
        "CFunctionType",
        vec![(
            "__call__".to_owned(),
            make_fn("CFunctionType.__call__", move |cargs, ckw| {
                let st = unsafe { &*g_call.state_ptr };
                ops::call_value(st.py_callable, cargs, ckw)
            }),
        )],
        guard,
    ))
}

// =========================================================================
// Dynamic C Function Invocation (`_FuncPtr` with fixed & variadic calls)
// =========================================================================

pub(super) struct CFuncPtrState {
    pub(super) sym_ptr: usize,
    pub(super) argtypes: Option<Vec<Arc<CTypeSpec>>>,
    pub(super) restype: Arc<CTypeSpec>,
}

pub(super) fn infer_variadic_spec(a: PyVal) -> Arc<CTypeSpec> {
    if extract_payload::<ByRefObj>(a).is_some() || extract_payload::<Arc<ClosureGuard>>(a).is_some()
    {
        return Arc::new(CTypeSpec::Scalar(CTypeKind::VoidP));
    }
    if let Some(mem) = extract_payload::<CMemObj>(a) {
        return match mem.spec.as_ref() {
            CTypeSpec::Scalar(CTypeKind::Float) => Arc::new(CTypeSpec::Scalar(CTypeKind::Double)),
            CTypeSpec::Scalar(CTypeKind::Int8 | CTypeKind::Int16 | CTypeKind::Char) => {
                Arc::new(CTypeSpec::Scalar(CTypeKind::Int32))
            }
            CTypeSpec::Scalar(CTypeKind::UInt8 | CTypeKind::UInt16 | CTypeKind::Bool) => {
                Arc::new(CTypeSpec::Scalar(CTypeKind::UInt32))
            }
            CTypeSpec::Scalar(k) => Arc::new(CTypeSpec::Scalar(*k)),
            _ => Arc::new(CTypeSpec::Scalar(CTypeKind::VoidP)),
        };
    }
    if a.is_float() {
        Arc::new(CTypeSpec::Scalar(CTypeKind::Double))
    } else if as_bytes_exact(a).is_some() {
        Arc::new(CTypeSpec::Scalar(CTypeKind::CharP))
    } else if extract_raw_addr(a).is_some() {
        Arc::new(CTypeSpec::Scalar(CTypeKind::VoidP))
    } else {
        Arc::new(CTypeSpec::Scalar(CTypeKind::Int32))
    }
}
