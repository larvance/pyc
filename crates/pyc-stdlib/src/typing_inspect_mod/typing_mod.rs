//! `typing` special forms, `Protocol`, `NamedTuple`, and module builder.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_special_form(name: &'static str, origin_opt: Option<PyVal>) -> PyVal {
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sr_get = Arc::clone(&self_ref);
    let sr_or = Arc::clone(&self_ref);
    let getitem = make_fn("__getitem__", move |args, _| {
        let key = args.first().copied().unwrap_or(PyVal::NONE);
        let me = sr_get.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        let orig = origin_opt.unwrap_or(me);
        if name == "Optional" {
            let none_ty = with_rt(|rt| rt.type_of(PyVal::NONE));
            return ops::make_pep604_union(key, none_ty);
        }
        if name == "Union" {
            let items = key
                .as_obj()
                .and_then(|id| {
                    pyc_rt::arena::with_obj(id, |o| match o {
                        PyObject::Tuple(xs) => Some(xs.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| vec![key]);
            if items.is_empty() {
                return me;
            }
            let mut acc = items[0];
            for &it in &items[1..] {
                acc = ops::make_pep604_union(acc, it);
            }
            return acc;
        }
        if name == "Annotated" {
            let items = key
                .as_obj()
                .and_then(|id| {
                    pyc_rt::arena::with_obj(id, |o| match o {
                        PyObject::Tuple(xs) => Some(xs.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| vec![key]);
            let base = items.first().copied().unwrap_or(PyVal::NONE);
            let meta = py_tuple_val(items.get(1..).map(<[PyVal]>::to_vec).unwrap_or_default());
            let args_tup = py_tuple_val(items);
            return make_native_obj(
                "_AnnotatedAlias",
                vec![
                    ("__origin__".to_owned(), base),
                    ("__metadata__".to_owned(), meta),
                    ("__args__".to_owned(), args_tup),
                ],
            );
        }
        ops::make_generic_alias(orig, key)
    });
    let or_fn = make_fn("__or__", move |args, _| {
        let me = sr_or.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        let other = args.first().copied().unwrap_or(PyVal::NONE);
        ops::make_pep604_union(me, other)
    });
    let repr_fn = make_fn("__repr__", move |_, _| py_str_val(format!("typing.{name}")));
    let obj = make_native_obj(
        "_SpecialForm",
        vec![
            ("_name".to_owned(), py_str_val(name)),
            ("__getitem__".to_owned(), getitem),
            ("__or__".to_owned(), or_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__str__".to_owned(), repr_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

pub(super) fn protocol_required_members(proto_cls: PyVal) -> Vec<(String, bool)> {
    let mro = with_rt(|rt| rt.class_mro(proto_cls));
    let mut members: Vec<(String, bool)> = Vec::new();
    for c in mro {
        let Some(cid) = c.as_obj() else {
            continue;
        };
        let (cname, attrs_list, ann_names) = pyc_rt::arena::with_obj(cid, |o| match o {
            PyObject::Class(pc) => {
                let mut anns = Vec::new();
                if let Some(av) = pc.attrs.get("__annotations__")
                    && let Some(aid) = av.as_obj()
                {
                    let _ = pyc_rt::arena::with_obj(aid, |ao| {
                        if let PyObject::Dict(d) = ao {
                            for k in d.iter_keys() {
                                anns.push(fmt::py_str(k));
                            }
                        }
                    });
                }
                let attrs: Vec<(String, PyVal)> =
                    pc.attrs.iter().map(|(k, v)| (k.clone(), *v)).collect();
                (pc.name.clone(), attrs, anns)
            }
            _ => (String::new(), Vec::new(), Vec::new()),
        })
        .unwrap_or((String::new(), Vec::new(), Vec::new()));

        if matches!(cname.as_str(), "object" | "Protocol" | "Generic" | "ABC") {
            continue;
        }
        for (k, v) in attrs_list {
            if k.starts_with('_') {
                continue;
            }
            let is_method = v.as_obj().is_some_and(|id| {
                pyc_rt::arena::with_obj(id, |o| {
                    matches!(
                        o,
                        PyObject::Func(_)
                            | PyObject::BuiltinFn(_)
                            | PyObject::NativeFn { .. }
                            | PyObject::ClassMethod(_)
                            | PyObject::StaticMethod(_)
                    )
                })
                .unwrap_or(false)
            });
            if !members.iter().any(|(n, _)| n == &k) {
                members.push((k, is_method));
            }
        }
        for an in ann_names {
            if !an.starts_with('_') && !members.iter().any(|(n, _)| n == &an) {
                members.push((an, false));
            }
        }
    }
    members
}

pub(super) fn check_protocol_instance(proto_cls: PyVal, inst: PyVal) -> Result<bool, String> {
    let inst_ty = with_rt(|rt| rt.type_of(inst));
    if pyc_rt::heap::is_subclass_arena(inst_ty, proto_cls) {
        return Ok(true);
    }
    let rt_flag = ops::py_getattr(proto_cls, "_is_runtime_protocol");
    let is_rt = if ops::has_exc() {
        ops::clear_exc();
        false
    } else {
        ops::py_truthy(rt_flag)
    };
    if !is_rt {
        return Err(
            "Instance and class checks can only be used with @runtime_checkable protocols"
                .to_owned(),
        );
    }
    let members = protocol_required_members(proto_cls);
    for (name, expect_callable) in members {
        let attr = ops::py_getattr(inst, &name);
        if ops::has_exc() {
            ops::clear_exc();
            return Ok(false);
        }
        if expect_callable {
            let callable_fn =
                with_rt(|rt| rt.builtins.get("callable").copied().unwrap_or(PyVal::NONE));
            let is_c = ops::call_value(callable_fn, &[attr], &[]);
            if ops::has_exc() {
                ops::clear_exc();
                return Ok(false);
            }
            if !ops::py_truthy(is_c) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

pub(super) fn make_namedtuple_class(name: &str, field_names: Vec<String>) -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let fnames = Arc::new(field_names);
    let fn_new = Arc::clone(&fnames);
    let fn_get = Arc::clone(&fnames);
    let fn_iter = Arc::clone(&fnames);
    let fn_len = Arc::clone(&fnames);
    let fn_repr = Arc::clone(&fnames);
    let fn_eq = Arc::clone(&fnames);
    let fn_asdict = Arc::clone(&fnames);
    let fn_replace = Arc::clone(&fnames);
    let cname = name.to_owned();

    let init_fn = make_fn("__init__", move |args, kw| {
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let pos = &args[1..];
        let mut vals = Vec::with_capacity(fn_new.len());
        for (i, fname) in fn_new.iter().enumerate() {
            let v = if let Some(&p) = pos.get(i) {
                p
            } else if let Some(kv) = kw_get(kw, fname) {
                kv
            } else {
                return raise_exc(
                    "TypeError",
                    format!("__new__() missing required positional argument: '{fname}'"),
                );
            };
            ops::py_setattr(self_v, fname, v);
            vals.push(v);
        }
        ops::py_setattr(self_v, "_nt_values", py_tuple_val(vals));
        PyVal::NONE
    });
    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let _ = &fn_get;
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let key = args.get(1).copied().unwrap_or(PyVal::NONE);
        let tup = ops::py_getattr(self_v, "_nt_values");
        ops::py_getitem(tup, key)
    });
    let iter_fn = make_fn("__iter__", move |args, _| {
        let _ = &fn_iter;
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let tup = ops::py_getattr(self_v, "_nt_values");
        ops::py_get_iter(tup)
    });
    let len_fn = make_fn("__len__", move |_, _| py_int_val(fn_len.len() as i64));
    let repr_fn = make_fn("__repr__", move |args, _| {
        let Some(&self_v) = args.first() else {
            return py_str_val(format!("{cname}()"));
        };
        let parts: Vec<String> = fn_repr
            .iter()
            .map(|f| {
                let v = ops::py_getattr(self_v, f);
                format!("{f}={}", fmt::py_repr(v))
            })
            .collect();
        py_str_val(format!("{cname}({})", parts.join(", ")))
    });
    let eq_fn = make_fn("__eq__", move |args, _| {
        let _ = &fn_eq;
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        let a = ops::py_getattr(args[0], "_nt_values");
        let b = {
            let v = ops::py_getattr(args[1], "_nt_values");
            if ops::has_exc() {
                ops::clear_exc();
                args[1]
            } else {
                v
            }
        };
        PyVal::from_bool(ops::py_eq(a, b))
    });
    type NtMethodFn = Arc<dyn Fn(PyVal, &[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;
    let mk_nt_desc = |mname: &'static str, f: NtMethodFn| -> PyVal {
        let get_fn = make_fn("__get__", move |gargs, _| {
            let inst = gargs.get(1).copied().unwrap_or(PyVal::NONE);
            let fa = Arc::clone(&f);
            if inst.is_none() {
                return make_fn(mname, move |cargs, ckw| {
                    let Some(&sv) = cargs.first() else {
                        return raise_exc("TypeError", "missing self");
                    };
                    fa(sv, &cargs[1..], ckw)
                });
            }
            let ik = crate::KeepVal::new(inst);
            make_fn(mname, move |cargs, ckw| fa(ik.val(), cargs, ckw))
        });
        let d_cls = pyc_rt::object_model::build_class(
            "_NTMethodDesc",
            &[obj_cls],
            py_dict_val(vec![(py_str_val("__get__"), get_fn)]),
            &[],
        );
        pyc_rt::object_model::object_new(d_cls)
    };
    let asdict_fn = mk_nt_desc(
        "_asdict",
        Arc::new(move |self_v, _, _| {
            let pairs: Vec<(PyVal, PyVal)> = fn_asdict
                .iter()
                .map(|f| (py_str_val(f.clone()), ops::py_getattr(self_v, f)))
                .collect();
            py_dict_val(pairs)
        }),
    );
    let replace_fn = mk_nt_desc(
        "_replace",
        Arc::new(move |self_v, _, kw| {
            let cls = with_rt(|rt| rt.type_of(self_v));
            let mut new_args = Vec::with_capacity(fn_replace.len());
            for f in fn_replace.iter() {
                let v = kw_get(kw, f).unwrap_or_else(|| ops::py_getattr(self_v, f));
                new_args.push(v);
            }
            ops::call_value(cls, &new_args, &[])
        }),
    );
    let fields_tup = py_tuple_val(fnames.iter().map(|s| py_str_val(s.clone())).collect());
    let dict = py_dict_val(vec![
        (py_str_val("_fields"), fields_tup),
        (py_str_val("__init__"), init_fn),
        (py_str_val("__getitem__"), getitem_fn),
        (py_str_val("__iter__"), iter_fn),
        (py_str_val("__len__"), len_fn),
        (py_str_val("__repr__"), repr_fn),
        (py_str_val("__eq__"), eq_fn),
        (py_str_val("_asdict"), asdict_fn),
        (py_str_val("_replace"), replace_fn),
    ]);
    pyc_rt::object_model::build_class(name, &[obj_cls], dict, &[])
}

pub(crate) fn build_typing_module() -> PyVal {
    let (abc_meta, _) = get_or_build_abc_classes();
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let dict_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::Dict)
            .copied()
            .unwrap_or(obj_cls)
    });
    let list_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::List)
            .copied()
            .unwrap_or(obj_cls)
    });
    let set_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::Set)
            .copied()
            .unwrap_or(obj_cls)
    });
    let tuple_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::Tuple)
            .copied()
            .unwrap_or(obj_cls)
    });

    // Generic: `__class_getitem__` returns a real subclass proxy so `class Box(Generic[T]):` works!
    let generic_cls_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let gcr = Arc::clone(&generic_cls_ref);
    let generic_cgi = make_fn("__class_getitem__", move |args, _| {
        let base_cls = args
            .first()
            .copied()
            .unwrap_or_else(|| gcr.lock().ok().and_then(|g| *g).unwrap_or(obj_cls));
        let key = args.get(1).copied().unwrap_or(PyVal::NONE);
        let args_vec = key
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Tuple(xs) => Some(xs.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| vec![key]);
        let cname = base_cls
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "Generic".to_owned());
        let ns = py_dict_val(vec![
            (py_str_val("__origin__"), base_cls),
            (py_str_val("__args__"), py_tuple_val(args_vec)),
        ]);
        pyc_rt::object_model::build_class(&cname, &[base_cls], ns, &[])
    });
    let generic_cls = pyc_rt::object_model::build_class(
        "Generic",
        &[obj_cls],
        py_dict_val(vec![(
            py_str_val("__class_getitem__"),
            pyc_rt::heap::alloc(PyObject::ClassMethod(generic_cgi)),
        )]),
        &[],
    );
    if let Ok(mut g) = generic_cls_ref.lock() {
        *g = Some(generic_cls);
    }

    // Protocol + _ProtocolMeta + @runtime_checkable
    let proto_instcheck = make_fn("__instancecheck__", |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        match check_protocol_instance(args[0], args[1]) {
            Ok(b) => PyVal::from_bool(b),
            Err(e) => raise_exc("TypeError", e),
        }
    });
    let proto_subcheck = make_fn("__subclasscheck__", |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        let proto_cls = args[0];
        let sub_cls = args[1];
        if pyc_rt::heap::is_subclass_arena(sub_cls, proto_cls) {
            return PyVal::TRUE;
        }
        let rt_flag = ops::py_getattr(proto_cls, "_is_runtime_protocol");
        let is_rt = if ops::has_exc() {
            ops::clear_exc();
            false
        } else {
            ops::py_truthy(rt_flag)
        };
        if !is_rt {
            return raise_exc(
                "TypeError",
                "Instance and class checks can only be used with @runtime_checkable protocols",
            );
        }
        let members = protocol_required_members(proto_cls);
        for (name, _) in members {
            if pyc_rt::heap::class_lookup_arena(sub_cls, &name).is_none() {
                return PyVal::FALSE;
            }
        }
        PyVal::TRUE
    });
    let proto_meta = pyc_rt::object_model::build_class(
        "_ProtocolMeta",
        &[abc_meta],
        py_dict_val(vec![
            (py_str_val("__instancecheck__"), proto_instcheck),
            (py_str_val("__subclasscheck__"), proto_subcheck),
        ]),
        &[],
    );
    let proto_cls = pyc_rt::object_model::build_class(
        "Protocol",
        &[generic_cls],
        py_dict_val(vec![(py_str_val("_is_protocol"), PyVal::TRUE)]),
        &[("metaclass".to_owned(), proto_meta)],
    );
    let runtime_checkable_fn = make_fn("runtime_checkable", |args, _| {
        let Some(&cls) = args.first() else {
            return raise_exc("TypeError", "runtime_checkable() requires a Protocol class");
        };
        ops::py_setattr(cls, "_is_runtime_protocol", PyVal::TRUE);
        cls
    });

    // TypeVar, ParamSpec, TypeVarTuple
    let typevar_ctor = make_fn("TypeVar", |args, kw| {
        let name = args
            .first()
            .map_or_else(|| "T".to_owned(), |&v| fmt::py_str(v));
        let bound = kw_get(kw, "bound").unwrap_or(PyVal::NONE);
        let constraints = py_tuple_val(args.get(1..).map(<[PyVal]>::to_vec).unwrap_or_default());
        let nm_repr = name.clone();
        make_native_obj(
            "TypeVar",
            vec![
                ("__name__".to_owned(), py_str_val(name)),
                ("__bound__".to_owned(), bound),
                ("__constraints__".to_owned(), constraints),
                (
                    "__repr__".to_owned(),
                    make_fn("__repr__", move |_, _| py_str_val(format!("~{nm_repr}"))),
                ),
            ],
        )
    });
    let paramspec_ctor = make_fn("ParamSpec", |args, _| {
        let name = args
            .first()
            .map_or_else(|| "P".to_owned(), |&v| fmt::py_str(v));
        let nm_r = name.clone();
        make_native_obj(
            "ParamSpec",
            vec![
                ("__name__".to_owned(), py_str_val(name)),
                (
                    "__repr__".to_owned(),
                    make_fn("__repr__", move |_, _| py_str_val(format!("~{nm_r}"))),
                ),
            ],
        )
    });
    let tvt_ctor = make_fn("TypeVarTuple", |args, _| {
        let name = args
            .first()
            .map_or_else(|| "Ts".to_owned(), |&v| fmt::py_str(v));
        let nm_r = name.clone();
        make_native_obj(
            "TypeVarTuple",
            vec![
                ("__name__".to_owned(), py_str_val(name)),
                (
                    "__repr__".to_owned(),
                    make_fn("__repr__", move |_, _| py_str_val(nm_r.clone())),
                ),
            ],
        )
    });

    // TypedDict: supports both `class Movie(TypedDict): ...` and `TypedDict("Movie", {...})`!
    let td_new = make_fn("__new__", move |args, kw| {
        // Functional call: `TypedDict("Movie", {"x": int})` vs instantiation of subclass `Movie(x=1)`
        let Some(&cls) = args.first() else {
            return py_dict_val(Vec::new());
        };
        let cls_name = cls
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        if cls_name == "TypedDict" && args.len() >= 3 {
            let td_name = fmt::py_str(args[1]);
            let ann = args[2];
            let sub = pyc_rt::object_model::build_class(
                &td_name,
                &[cls],
                py_dict_val(vec![(py_str_val("__annotations__"), ann)]),
                &[],
            );
            return sub;
        }
        if let Some(&mapping) = args.get(1) {
            ops::call_value(dict_cls, &[mapping], kw)
        } else {
            py_dict_val(
                kw.iter()
                    .map(|(k, v)| (py_str_val(k.clone()), *v))
                    .collect(),
            )
        }
    });
    let typeddict_cls = pyc_rt::object_model::build_class(
        "TypedDict",
        &[dict_cls],
        py_dict_val(vec![(py_str_val("__new__"), td_new)]),
        &[],
    );

    // NamedTuple: supports both `class Pt(NamedTuple): x: int; y: int` and `NamedTuple("Pt", [("x", int)])`
    let nt_init_sub = make_fn("__init_subclass__", |args, _| {
        let Some(&sub_cls) = args.first() else {
            return PyVal::NONE;
        };
        let (cname, field_names) = sub_cls
            .as_obj()
            .and_then(|cid| {
                pyc_rt::arena::with_obj(cid, |o| match o {
                    PyObject::Class(c) => {
                        let mut fns = Vec::new();
                        if let Some(av) = c.attrs.get("__annotations__")
                            && let Some(aid) = av.as_obj()
                        {
                            let _ = pyc_rt::arena::with_obj(aid, |ao| {
                                if let PyObject::Dict(d) = ao {
                                    for k in d.iter_keys() {
                                        fns.push(fmt::py_str(k));
                                    }
                                }
                            });
                        }
                        Some((c.name.clone(), fns))
                    }
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        let helper = make_namedtuple_class(&cname, field_names);
        // Copy generated NamedTuple methods onto `sub_cls`!
        if let Some(hid) = helper.as_obj() {
            let methods: Vec<(String, PyVal)> = pyc_rt::arena::with_obj(hid, |o| match o {
                PyObject::Class(c) => c.attrs.iter().map(|(k, v)| (k.clone(), *v)).collect(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
            for (k, v) in methods {
                ops::py_setattr(sub_cls, &k, v);
            }
        }
        PyVal::NONE
    });
    let nt_new = make_fn("__new__", |args, _| {
        let Some(&cls) = args.first() else {
            return PyVal::NONE;
        };
        let cls_name = cls
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        if cls_name == "NamedTuple" && args.len() >= 3 {
            let nm = fmt::py_str(args[1]);
            let mut fnames = Vec::new();
            for item in collect_seq(args[2]) {
                let parts = collect_seq(item);
                if let Some(&first) = parts.first() {
                    fnames.push(fmt::py_str(first));
                }
            }
            return make_namedtuple_class(&nm, fnames);
        }
        pyc_rt::object_model::object_new(cls)
    });
    let namedtuple_cls = pyc_rt::object_model::build_class(
        "NamedTuple",
        &[obj_cls],
        py_dict_val(vec![
            (py_str_val("__init_subclass__"), nt_init_sub),
            (py_str_val("__new__"), nt_new),
        ]),
        &[],
    );

    let union_form = make_special_form("Union", None);
    let union_form_for_origin = union_form;
    let get_origin_fn = make_fn("get_origin", move |args, _| {
        let Some(&tp) = args.first() else {
            return PyVal::NONE;
        };
        if let Some(id) = tp.as_obj() {
            let is_union = pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::NativeObj { type_name, .. } => type_name == "types.UnionType",
                _ => false,
            })
            .unwrap_or(false);
            if is_union {
                return union_form_for_origin;
            }
        }
        let orig = ops::py_getattr(tp, "__origin__");
        if ops::has_exc() {
            ops::clear_exc();
            PyVal::NONE
        } else {
            orig
        }
    });
    let get_args_fn = make_fn("get_args", |args, _| {
        let Some(&tp) = args.first() else {
            return py_tuple_val(Vec::new());
        };
        let a = ops::py_getattr(tp, "__args__");
        if ops::has_exc() {
            ops::clear_exc();
            py_tuple_val(Vec::new())
        } else {
            a
        }
    });
    let get_type_hints_fn = make_fn("get_type_hints", |args, _| {
        let Some(&obj) = args.first() else {
            return py_dict_val(Vec::new());
        };
        let ann = ops::py_getattr(obj, "__annotations__");
        if ops::has_exc() {
            ops::clear_exc();
            return py_dict_val(Vec::new());
        }
        let pairs: Vec<(PyVal, PyVal)> = ann
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Dict(d) => Some(d.iter_pairs().collect::<Vec<_>>()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        py_dict_val(pairs)
    });
    let cast_fn = make_fn("cast", |args, _| {
        args.get(1).copied().unwrap_or(PyVal::NONE)
    });
    let identity_dec = make_fn("identity_decorator", |args, _| {
        args.first().copied().unwrap_or(PyVal::NONE)
    });

    make_module(
        "typing",
        vec![
            ("Any".to_owned(), make_special_form("Any", None)),
            ("Union".to_owned(), union_form),
            ("Optional".to_owned(), make_special_form("Optional", None)),
            ("Literal".to_owned(), make_special_form("Literal", None)),
            ("Annotated".to_owned(), make_special_form("Annotated", None)),
            ("Callable".to_owned(), make_special_form("Callable", None)),
            ("Final".to_owned(), make_special_form("Final", None)),
            ("ClassVar".to_owned(), make_special_form("ClassVar", None)),
            ("Never".to_owned(), make_special_form("Never", None)),
            ("NoReturn".to_owned(), make_special_form("NoReturn", None)),
            ("Self".to_owned(), make_special_form("Self", None)),
            ("Unpack".to_owned(), make_special_form("Unpack", None)),
            ("List".to_owned(), make_special_form("List", Some(list_cls))),
            ("Dict".to_owned(), make_special_form("Dict", Some(dict_cls))),
            ("Set".to_owned(), make_special_form("Set", Some(set_cls))),
            (
                "FrozenSet".to_owned(),
                make_special_form("FrozenSet", Some(set_cls)),
            ),
            (
                "Tuple".to_owned(),
                make_special_form("Tuple", Some(tuple_cls)),
            ),
            ("Sequence".to_owned(), make_special_form("Sequence", None)),
            (
                "MutableSequence".to_owned(),
                make_special_form("MutableSequence", None),
            ),
            ("Mapping".to_owned(), make_special_form("Mapping", None)),
            (
                "MutableMapping".to_owned(),
                make_special_form("MutableMapping", None),
            ),
            ("Iterable".to_owned(), make_special_form("Iterable", None)),
            ("Iterator".to_owned(), make_special_form("Iterator", None)),
            ("Generator".to_owned(), make_special_form("Generator", None)),
            ("Awaitable".to_owned(), make_special_form("Awaitable", None)),
            ("Coroutine".to_owned(), make_special_form("Coroutine", None)),
            ("Type".to_owned(), make_special_form("Type", None)),
            ("Generic".to_owned(), generic_cls),
            ("Protocol".to_owned(), proto_cls),
            ("runtime_checkable".to_owned(), runtime_checkable_fn),
            ("TypeVar".to_owned(), typevar_ctor),
            ("ParamSpec".to_owned(), paramspec_ctor),
            ("TypeVarTuple".to_owned(), tvt_ctor),
            ("TypedDict".to_owned(), typeddict_cls),
            ("NamedTuple".to_owned(), namedtuple_cls),
            ("get_origin".to_owned(), get_origin_fn),
            ("get_args".to_owned(), get_args_fn),
            ("get_type_hints".to_owned(), get_type_hints_fn),
            ("cast".to_owned(), cast_fn),
            ("overload".to_owned(), identity_dec),
            ("final".to_owned(), identity_dec),
            ("override".to_owned(), identity_dec),
            ("TYPE_CHECKING".to_owned(), PyVal::FALSE),
        ],
    )
}

// =========================================================================
// Full `dataclasses` Module
// =========================================================================
