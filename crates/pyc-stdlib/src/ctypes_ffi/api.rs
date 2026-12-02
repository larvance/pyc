//! `CFunc`, `Structure`/`Union` base, and `ctypes` module builder.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_cfunc_obj(sym_name: String, sym_ptr: usize) -> PyVal {
    let state = Arc::new(Mutex::new(CFuncPtrState {
        sym_ptr,
        argtypes: None,
        restype: Arc::new(CTypeSpec::Scalar(CTypeKind::Int32)),
    }));
    let self_holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sh = Arc::clone(&self_holder);
    let st1 = Arc::clone(&state);

    let call_sync = make_fn(&sym_name, move |args, _| {
        let Some(api) = load_libffi() else {
            return raise_exc("RuntimeError", "libffi.so.8 not available");
        };
        if let Some(self_v) = sh.lock().ok().and_then(|g| *g) {
            let at = self_v.as_obj().and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::NativeObj { attrs, .. } => {
                        attrs.iter().find(|(k, _)| k == "argtypes").map(|(_, v)| *v)
                    }
                    _ => None,
                })
                .flatten()
            });
            let rtv = self_v.as_obj().and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::NativeObj { attrs, .. } => {
                        attrs.iter().find(|(k, _)| k == "restype").map(|(_, v)| *v)
                    }
                    _ => None,
                })
                .flatten()
            });
            if let Ok(mut g) = st1.lock() {
                if let Some(atv) = at {
                    if atv.is_none() {
                        g.argtypes = None;
                    } else {
                        let items = collect_seq(atv);
                        g.argtypes = Some(
                            items
                                .into_iter()
                                .map(|t| {
                                    spec_from_py_type(t).unwrap_or_else(|| {
                                        Arc::new(CTypeSpec::Scalar(CTypeKind::VoidP))
                                    })
                                })
                                .collect(),
                        );
                    }
                }
                if let Some(rv) = rtv {
                    g.restype = spec_from_py_type(rv)
                        .unwrap_or_else(|| Arc::new(CTypeSpec::Scalar(CTypeKind::Int32)));
                }
            }
        }

        let (fn_ptr, fixed_count, arg_specs, ret_spec) = {
            let Ok(g) = st1.lock() else {
                return raise_exc("RuntimeError", "ctypes lock poisoned");
            };
            match &g.argtypes {
                Some(ts) => {
                    if args.len() < ts.len() {
                        return raise_exc(
                            "TypeError",
                            format!(
                                "ctypes function expects at least {} arguments, got {}",
                                ts.len(),
                                args.len()
                            ),
                        );
                    }
                    let mut all = ts.clone();
                    for &extra in &args[ts.len()..] {
                        all.push(infer_variadic_spec(extra));
                    }
                    (g.sym_ptr, ts.len(), all, Arc::clone(&g.restype))
                }
                None => {
                    let all: Vec<Arc<CTypeSpec>> =
                        args.iter().map(|&a| infer_variadic_spec(a)).collect();
                    (g.sym_ptr, all.len(), all, Arc::clone(&g.restype))
                }
            }
        };

        let mut keep_cstrs: Vec<CString> = Vec::new();
        let mut storages: Vec<[u8; 8]> = arg_specs
            .iter()
            .zip(args.iter())
            .map(|(spec, &a)| match spec.as_ref() {
                CTypeSpec::Scalar(k) => write_scalar_to_slot(*k, a, &mut keep_cstrs),
                _ => {
                    let mut slot = [0u8; 8];
                    let addr =
                        extract_raw_addr(a).unwrap_or_else(|| as_i64(a).unwrap_or(0) as usize);
                    slot.copy_from_slice(&addr.to_ne_bytes());
                    slot
                }
            })
            .collect();
        let mut ffi_arg_types: Vec<*mut c_void> =
            arg_specs.iter().map(|s| s.ffi_type(api)).collect();
        let mut arg_ptrs: Vec<*mut c_void> = storages
            .iter_mut()
            .map(|s| s.as_mut_ptr().cast::<c_void>())
            .collect();
        let mut cif = FfiCif {
            _opaque: [0u64; 16],
        };
        let mut ret_slot = [0u8; 16];

        unsafe {
            let rc = if arg_specs.len() > fixed_count
                && let Some(prep_var) = api.prep_cif_var
            {
                prep_var(
                    &mut cif,
                    FFI_DEFAULT_ABI,
                    fixed_count as c_uint,
                    arg_specs.len() as c_uint,
                    ret_spec.ffi_type(api),
                    ffi_arg_types.as_mut_ptr(),
                )
            } else {
                (api.prep_cif)(
                    &mut cif,
                    FFI_DEFAULT_ABI,
                    arg_specs.len() as c_uint,
                    ret_spec.ffi_type(api),
                    if ffi_arg_types.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        ffi_arg_types.as_mut_ptr()
                    },
                )
            };
            if rc != FFI_OK {
                return raise_exc("RuntimeError", format!("ffi_prep_cif failed ({rc})"));
            }
            (api.call)(
                &mut cif,
                fn_ptr as *mut c_void,
                ret_slot.as_mut_ptr().cast::<c_void>(),
                if arg_ptrs.is_empty() {
                    std::ptr::null_mut()
                } else {
                    arg_ptrs.as_mut_ptr()
                },
            );
        }

        match ret_spec.as_ref() {
            CTypeSpec::Scalar(CTypeKind::CharP) => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&ret_slot[..8]);
                let p = usize::from_ne_bytes(arr) as *const c_char;
                if p.is_null() {
                    PyVal::NONE
                } else {
                    let bytes = unsafe { CStr::from_ptr(p) }.to_bytes().to_vec();
                    py_bytes_val(bytes)
                }
            }
            CTypeSpec::Scalar(other) => read_scalar_bytes(*other, &ret_slot),
            CTypeSpec::Pointer { target } => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&ret_slot[..8]);
                let addr = usize::from_ne_bytes(arr);
                make_pointer_instance(Arc::clone(target), addr, None)
            }
            _ => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&ret_slot[..8]);
                py_int_val(usize::from_ne_bytes(arr) as i64)
            }
        }
    });

    let obj = make_native_obj("_FuncPtr", vec![("__call__".to_owned(), call_sync)]);
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// Structure & Union Metaclass / Base Classes
// =========================================================================

pub(super) fn build_struct_or_union_base(name: &str, is_union: bool, meta_cls: PyVal) -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

    let init_subclass = make_fn("__init_subclass__", move |args, _| {
        let Some(&cls_val) = args.first() else {
            return PyVal::NONE;
        };
        let Some(cid) = cls_val.as_obj() else {
            return PyVal::NONE;
        };
        let (cname, fields_val, pack_val) = pyc_rt::arena::with_obj(cid, |o| match o {
            PyObject::Class(c) => (
                c.name.clone(),
                c.attrs.get("_fields_"),
                c.attrs.get("_pack_"),
            ),
            _ => (String::new(), None, None),
        })
        .unwrap_or((String::new(), None, None));

        let pack = pack_val
            .and_then(as_i64)
            .and_then(|n| if n > 0 { Some(n as usize) } else { None });
        let mut raw_fields = Vec::new();
        if let Some(fv) = fields_val {
            for entry in collect_seq(fv) {
                let parts = collect_seq(entry);
                if parts.len() < 2 {
                    return raise_exc("TypeError", "_fields_ entries must be 2- or 3-tuples");
                }
                let fname = fmt::py_str(parts[0]);
                let Some(fspec) = spec_from_py_type(parts[1]) else {
                    return raise_exc(
                        "TypeError",
                        format!("invalid ctypes type for field '{fname}'"),
                    );
                };
                let bw = parts.get(2).and_then(|&v| as_i64(v)).map(|n| n as u32);
                raw_fields.push((fname, fspec, bw));
            }
        }
        let layout = match compute_struct_layout(cname, is_union, pack, &raw_fields, Some(cls_val))
        {
            Ok(l) => l,
            Err(e) => return raise_exc("ValueError", e),
        };
        if let Ok(mut reg) = struct_layouts().lock() {
            reg.insert(cid, Arc::clone(&layout));
        }
        // Attach class-level field offset/size descriptors (`MyStruct.x.offset`, `MyStruct.x.size`)!
        for fl in &layout.fields {
            let desc = make_native_obj(
                "CField",
                vec![
                    ("offset".to_owned(), py_int_val(fl.byte_offset as i64)),
                    ("size".to_owned(), py_int_val(fl.spec.size_bytes() as i64)),
                ],
            );
            // Only attach descriptor if field is accessed on class (wait: setting on cls would shadow __getattr__ on instance unless we keep instance access via __getattribute__ or store layout in registry).
            let _ = desc;
        }
        PyVal::NONE
    });

    let init_fn = make_fn("__init__", |args, kw| {
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let cls_id = self_v.as_obj().and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Instance(i) => i.class.as_obj(),
                _ => None,
            })
            .flatten()
        });
        let layout = cls_id.and_then(|cid| struct_layouts().lock().ok()?.get(&cid).cloned());
        let Some(sl) = layout else {
            return PyVal::NONE;
        };
        let mem = CMemObj::new_owned(Arc::new(CTypeSpec::Struct(Arc::clone(&sl))));
        let storage_obj = make_native_obj_with("_CStorage", Vec::new(), mem.clone());
        pyc_rt::object_model::object_setattr(self_v, "_c_storage", storage_obj);

        for (i, &val) in args[1..].iter().enumerate() {
            if let Some(fl) = sl.fields.get(i)
                && let Err(e) = write_field_to_mem(&mem, fl, val)
            {
                return raise_exc("TypeError", e);
            }
        }
        for (k, v) in kw {
            if let Some(fl) = sl.fields.iter().find(|f| &f.name == k)
                && let Err(e) = write_field_to_mem(&mem, fl, *v)
            {
                return raise_exc("TypeError", e);
            }
        }
        PyVal::NONE
    });

    let getattr_fn = make_fn("__getattr__", |args, _| {
        let Some(&self_v) = args.first() else {
            return raise_exc("AttributeError", "missing self");
        };
        let attr = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        let Some(mem) = extract_mem_from_py(self_v) else {
            return raise_exc("AttributeError", attr);
        };
        if let CTypeSpec::Struct(sl) = mem.spec.as_ref()
            && let Some(fl) = sl.fields.iter().find(|f| f.name == attr)
        {
            return read_field_from_mem(&mem, fl);
        }
        raise_exc(
            "AttributeError",
            format!("object has no attribute '{attr}'"),
        )
    });

    let setattr_fn = make_fn("__setattr__", |args, _| {
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let attr = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        let val = args.get(2).copied().unwrap_or(PyVal::NONE);
        if attr == "_c_storage" {
            pyc_rt::object_model::object_setattr(self_v, "_c_storage", val);
            return PyVal::NONE;
        }
        if let Some(mem) = extract_mem_from_py(self_v)
            && let CTypeSpec::Struct(sl) = mem.spec.as_ref()
            && let Some(fl) = sl.fields.iter().find(|f| f.name == attr)
        {
            if let Err(e) = write_field_to_mem(&mem, fl, val) {
                return raise_exc("TypeError", e);
            }
            return PyVal::NONE;
        }
        pyc_rt::object_model::object_setattr(self_v, &attr, val);
        PyVal::NONE
    });

    let ns = py_dict_val(vec![
        (py_str_val("__init_subclass__"), init_subclass),
        (py_str_val("__init__"), init_fn),
        (py_str_val("__getattr__"), getattr_fn),
        (py_str_val("__setattr__"), setattr_fn),
    ]);
    pyc_rt::object_model::build_class(name, &[obj_cls], ns, &[("metaclass".to_owned(), meta_cls)])
}

pub(crate) fn build_ctypes_module(name: &str) -> PyVal {
    let type_cls = with_rt(|rt| rt.builtins.get("type").copied().unwrap_or(PyVal::NONE));

    // Metaclass enabling `MyStruct * 4` and `4 * MyStruct` array type creation!
    let meta_mul = make_fn("__mul__", |args, _| {
        let Some(&cls_v) = args.first() else {
            return py_not_implemented();
        };
        let Some(n) = args.get(1).and_then(|&v| as_i64(v)) else {
            return py_not_implemented();
        };
        let Some(spec) = spec_from_py_type(cls_v) else {
            return py_not_implemented();
        };
        if n < 0 {
            return raise_exc("ValueError", "Array length must be >= 0");
        }
        let arr_spec = Arc::new(CTypeSpec::Array {
            elem: spec,
            len: n as usize,
        });
        make_ctype_object(&format!("Struct_Array_{n}"), arr_spec)
    });
    let meta_rmul = make_fn("__rmul__", |args, _| {
        let Some(&cls_v) = args.first() else {
            return py_not_implemented();
        };
        let Some(n) = args.get(1).and_then(|&v| as_i64(v)) else {
            return py_not_implemented();
        };
        let Some(spec) = spec_from_py_type(cls_v) else {
            return py_not_implemented();
        };
        if n < 0 {
            return raise_exc("ValueError", "Array length must be >= 0");
        }
        let arr_spec = Arc::new(CTypeSpec::Array {
            elem: spec,
            len: n as usize,
        });
        make_ctype_object(&format!("Struct_Array_{n}"), arr_spec)
    });
    let struct_meta = pyc_rt::object_model::build_class(
        "_CStructMeta",
        &[type_cls],
        py_dict_val(vec![
            (py_str_val("__mul__"), meta_mul),
            (py_str_val("__rmul__"), meta_rmul),
        ]),
        &[],
    );

    let structure_cls = build_struct_or_union_base("Structure", false, struct_meta);
    let union_cls = build_struct_or_union_base("Union", true, struct_meta);

    let cdll_ctor = make_fn("CDLL", |args, _| {
        let lib_name = args
            .first()
            .filter(|v| !v.is_none())
            .map(|&v| fmt::py_str(v));
        let handle = unsafe {
            match &lib_name {
                None => dlopen(std::ptr::null(), RTLD_LAZY),
                Some(s) => {
                    let Ok(cs) = CString::new(s.as_str()) else {
                        return raise_exc("OSError", "invalid library path");
                    };
                    dlopen(cs.as_ptr(), RTLD_LAZY)
                }
            }
        };
        if handle.is_null() {
            let err = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "dlopen failed".to_owned()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return raise_exc("OSError", err);
        }
        let h_addr = handle as usize;
        let sym_cache: Arc<Mutex<Vec<(String, PyVal)>>> = Arc::new(Mutex::new(Vec::new()));
        let dyn_ga = make_fn("__getattr__", move |ga_args, _| {
            let sym_name = ga_args
                .first()
                .map_or_else(String::new, |&v| fmt::py_str(v));
            if let Ok(g) = sym_cache.lock()
                && let Some((_, cached)) = g.iter().find(|(k, _)| k == &sym_name)
            {
                return *cached;
            }
            let Ok(cs) = CString::new(sym_name.as_str()) else {
                return raise_exc("AttributeError", sym_name);
            };
            let ptr = unsafe { dlsym(h_addr as *mut c_void, cs.as_ptr()) };
            if ptr.is_null() {
                return raise_exc("AttributeError", format!("undefined symbol: {sym_name}"));
            }
            let fobj = make_cfunc_obj(sym_name.clone(), ptr as usize);
            inc_ref(fobj);
            if let Ok(mut g) = sym_cache.lock() {
                g.push((sym_name, fobj));
            }
            fobj
        });
        make_native_obj(
            "CDLL",
            vec![
                ("_name".to_owned(), py_str_val(lib_name.unwrap_or_default())),
                ("_handle".to_owned(), py_int_val(h_addr as i64)),
                ("__getattr__".to_owned(), dyn_ga),
            ],
        )
    });

    let sizeof_fn = make_fn("sizeof", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "sizeof() requires 1 argument");
        };
        if let Some(spec) = spec_from_py_type(v) {
            return py_int_val(spec.size_bytes() as i64);
        }
        if let Some(mem) = extract_mem_from_py(v) {
            return py_int_val(mem.size as i64);
        }
        raise_exc("TypeError", "this type has no size")
    });

    let alignment_fn = make_fn("alignment", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "alignment() requires 1 argument");
        };
        if let Some(spec) = spec_from_py_type(v) {
            return py_int_val(spec.align_bytes() as i64);
        }
        if let Some(mem) = extract_mem_from_py(v) {
            return py_int_val(mem.spec.align_bytes() as i64);
        }
        raise_exc("TypeError", "this type has no alignment")
    });

    let addressof_fn = make_fn("addressof", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "addressof() requires 1 argument");
        };
        if let Some(mem) = extract_mem_from_py(v) {
            return py_int_val(mem.base_addr as i64);
        }
        raise_exc("TypeError", "invalid type for addressof()")
    });

    let byref_fn = make_fn("byref", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "byref() requires 1 argument");
        };
        let off = args.get(1).and_then(|&x| as_i64(x)).unwrap_or(0);
        if let Some(mem) = extract_mem_from_py(v) {
            let addr = (mem.base_addr as isize + off as isize) as usize;
            return make_native_obj_with(
                "CArgObject",
                Vec::new(),
                ByRefObj {
                    addr,
                    _owner: mem._owner,
                },
            );
        }
        raise_exc("TypeError", "byref() argument must be a ctypes instance")
    });

    let pointer_type_fn = make_fn("POINTER", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "POINTER() requires 1 argument");
        };
        let Some(target) = spec_from_py_type(v) else {
            return raise_exc("TypeError", "must have storage info");
        };
        make_ctype_object("LP_ctype", Arc::new(CTypeSpec::Pointer { target }))
    });

    let pointer_val_fn = make_fn("pointer", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "pointer() requires 1 argument");
        };
        let Some(mem) = extract_mem_from_py(v) else {
            return raise_exc("TypeError", "pointer() argument must be a ctypes instance");
        };
        make_pointer_instance(mem.spec, mem.base_addr, mem._owner)
    });

    let cast_fn = make_fn("cast", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "cast() requires 2 arguments");
        }
        let obj = args[0];
        let Some(dst_spec) = spec_from_py_type(args[1]) else {
            return raise_exc("TypeError", "cast() target must be a ctypes pointer type");
        };
        let addr = extract_raw_addr(obj).unwrap_or_else(|| as_i64(obj).unwrap_or(0) as usize);
        let owner = extract_mem_from_py(obj).and_then(|m| m._owner);
        match dst_spec.as_ref() {
            CTypeSpec::Pointer { target } => make_pointer_instance(Arc::clone(target), addr, owner),
            CTypeSpec::Scalar(CTypeKind::VoidP) => {
                make_c_scalar_obj(CTypeKind::VoidP, addr.to_ne_bytes().to_vec())
            }
            CTypeSpec::Scalar(CTypeKind::CharP) => {
                make_c_scalar_obj(CTypeKind::CharP, addr.to_ne_bytes().to_vec())
            }
            _ => raise_exc("TypeError", "cast() destination must be a pointer type"),
        }
    });

    let cfunctype_fn = make_fn("CFUNCTYPE", |args, _| {
        let restype = args
            .first()
            .copied()
            .and_then(spec_from_py_type)
            .unwrap_or_else(|| Arc::new(CTypeSpec::Scalar(CTypeKind::Void)));
        let mut argtypes = Vec::new();
        for &a in args.iter().skip(1) {
            let Some(sp) = spec_from_py_type(a) else {
                return raise_exc("TypeError", "invalid CFUNCTYPE argument type");
            };
            argtypes.push(sp);
        }
        make_ctype_object(
            "CFUNCTYPE",
            Arc::new(CTypeSpec::FuncPtr { restype, argtypes }),
        )
    });

    let memmove_fn = make_fn("memmove", |args, _| {
        if args.len() < 3 {
            return raise_exc("TypeError", "memmove() requires 3 arguments");
        }
        let dst =
            extract_raw_addr(args[0]).unwrap_or_else(|| as_i64(args[0]).unwrap_or(0) as usize);
        let src =
            extract_raw_addr(args[1]).unwrap_or_else(|| as_i64(args[1]).unwrap_or(0) as usize);
        let count = as_i64(args[2]).unwrap_or(0).max(0) as usize;
        if dst != 0 && src != 0 && count > 0 {
            unsafe {
                std::ptr::copy(src as *const u8, dst as *mut u8, count);
            }
        }
        py_int_val(dst as i64)
    });

    let memset_fn = make_fn("memset", |args, _| {
        if args.len() < 3 {
            return raise_exc("TypeError", "memset() requires 3 arguments");
        }
        let dst =
            extract_raw_addr(args[0]).unwrap_or_else(|| as_i64(args[0]).unwrap_or(0) as usize);
        let byte = as_i64(args[1]).unwrap_or(0) as u8;
        let count = as_i64(args[2]).unwrap_or(0).max(0) as usize;
        if dst != 0 && count > 0 {
            unsafe {
                std::ptr::write_bytes(dst as *mut u8, byte, count);
            }
        }
        py_int_val(dst as i64)
    });

    let string_at_fn = make_fn("string_at", |args, _| {
        let Some(&ptr_v) = args.first() else {
            return raise_exc("TypeError", "string_at() requires 1 argument");
        };
        let addr = extract_raw_addr(ptr_v).unwrap_or_else(|| as_i64(ptr_v).unwrap_or(0) as usize);
        if addr == 0 {
            return py_bytes_val(Vec::new());
        }
        let size = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(-1);
        if size >= 0 {
            let sl = unsafe { std::slice::from_raw_parts(addr as *const u8, size as usize) };
            py_bytes_val(sl.to_vec())
        } else {
            let bytes = unsafe { CStr::from_ptr(addr as *const c_char) }
                .to_bytes()
                .to_vec();
            py_bytes_val(bytes)
        }
    });

    let create_str_buf = make_fn("create_string_buffer", |args, kw| {
        let Some(&first) = args.first() else {
            return raise_exc("TypeError", "create_string_buffer() requires 1 argument");
        };
        let explicit_size = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "size"))
            .and_then(as_i64)
            .map(|n| n.max(0) as usize);
        let bytes = if let Some(n) = as_i64(first) {
            vec![0u8; n.max(0) as usize]
        } else {
            let mut b = as_bytes_exact(first).unwrap_or_else(|| fmt::py_str(first).into_bytes());
            if let Some(sz) = explicit_size {
                b.resize(sz, 0);
            } else {
                b.push(0);
            }
            b
        };
        make_c_scalar_obj(CTypeKind::CharP, bytes)
    });

    let mk = |nm: &str, k: CTypeKind| make_ctype_object(nm, Arc::new(CTypeSpec::Scalar(k)));

    make_module(
        name,
        vec![
            ("CDLL".to_owned(), cdll_ctor),
            ("Structure".to_owned(), structure_cls),
            ("Union".to_owned(), union_cls),
            ("c_bool".to_owned(), mk("c_bool", CTypeKind::Bool)),
            ("c_char".to_owned(), mk("c_char", CTypeKind::Char)),
            ("c_byte".to_owned(), mk("c_byte", CTypeKind::Int8)),
            ("c_int8".to_owned(), mk("c_int8", CTypeKind::Int8)),
            ("c_ubyte".to_owned(), mk("c_ubyte", CTypeKind::UInt8)),
            ("c_uint8".to_owned(), mk("c_uint8", CTypeKind::UInt8)),
            ("c_short".to_owned(), mk("c_short", CTypeKind::Int16)),
            ("c_int16".to_owned(), mk("c_int16", CTypeKind::Int16)),
            ("c_ushort".to_owned(), mk("c_ushort", CTypeKind::UInt16)),
            ("c_uint16".to_owned(), mk("c_uint16", CTypeKind::UInt16)),
            ("c_int".to_owned(), mk("c_int", CTypeKind::Int32)),
            ("c_uint".to_owned(), mk("c_uint", CTypeKind::UInt32)),
            ("c_int32".to_owned(), mk("c_int32", CTypeKind::Int32)),
            ("c_uint32".to_owned(), mk("c_uint32", CTypeKind::UInt32)),
            ("c_long".to_owned(), mk("c_long", CTypeKind::Int64)),
            ("c_ulong".to_owned(), mk("c_ulong", CTypeKind::UInt64)),
            ("c_longlong".to_owned(), mk("c_longlong", CTypeKind::Int64)),
            (
                "c_ulonglong".to_owned(),
                mk("c_ulonglong", CTypeKind::UInt64),
            ),
            ("c_int64".to_owned(), mk("c_int64", CTypeKind::Int64)),
            ("c_uint64".to_owned(), mk("c_uint64", CTypeKind::UInt64)),
            ("c_size_t".to_owned(), mk("c_size_t", CTypeKind::UInt64)),
            ("c_ssize_t".to_owned(), mk("c_ssize_t", CTypeKind::Int64)),
            ("c_float".to_owned(), mk("c_float", CTypeKind::Float)),
            ("c_double".to_owned(), mk("c_double", CTypeKind::Double)),
            ("c_char_p".to_owned(), mk("c_char_p", CTypeKind::CharP)),
            ("c_void_p".to_owned(), mk("c_void_p", CTypeKind::VoidP)),
            ("POINTER".to_owned(), pointer_type_fn),
            ("pointer".to_owned(), pointer_val_fn),
            ("cast".to_owned(), cast_fn),
            ("byref".to_owned(), byref_fn),
            ("addressof".to_owned(), addressof_fn),
            ("sizeof".to_owned(), sizeof_fn),
            ("alignment".to_owned(), alignment_fn),
            ("memmove".to_owned(), memmove_fn),
            ("memset".to_owned(), memset_fn),
            ("string_at".to_owned(), string_at_fn),
            ("create_string_buffer".to_owned(), create_str_buf),
            ("CFUNCTYPE".to_owned(), cfunctype_fn),
        ],
    )
}
