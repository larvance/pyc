//! `enum` (`Enum`, `IntEnum`, `StrEnum`, `Flag`, `IntFlag`) module builder.

#[allow(unused_imports)]
use super::*;

pub(super) struct AutoSentinel;

pub(super) fn is_auto_val(v: PyVal) -> bool {
    extract_payload::<AutoSentinel>(v).is_some()
}

pub(super) fn enum_members_list(cls: PyVal) -> Vec<PyVal> {
    let mlist = ops::py_getattr(cls, "_member_list_");
    if ops::has_exc() {
        ops::clear_exc();
        Vec::new()
    } else {
        collect_seq(mlist)
    }
}

pub(super) fn make_flag_composite(cls: PyVal, val: i64) -> PyVal {
    // Return exact existing member if one matches `val`!
    for m in enum_members_list(cls) {
        let mv = ops::py_getattr(m, "value");
        if !ops::has_exc() && as_i64(mv) == Some(val) {
            return m;
        }
        if ops::has_exc() {
            ops::clear_exc();
        }
    }
    let mut parts = Vec::new();
    for m in enum_members_list(cls) {
        let mv = as_i64(ops::py_getattr(m, "value")).unwrap_or(0);
        if mv != 0 && (val & mv) == mv {
            parts.push(fmt::py_str(ops::py_getattr(m, "name")));
        }
    }
    let comp = pyc_rt::object_model::object_new(cls);
    let nm = if parts.is_empty() {
        PyVal::NONE
    } else {
        py_str_val(parts.join("|"))
    };
    ops::py_setattr(comp, "name", nm);
    ops::py_setattr(comp, "value", py_int_val(val));
    comp
}

pub(crate) fn build_enum_module() -> PyVal {
    let type_cls = with_rt(|rt| rt.builtins.get("type").copied().unwrap_or(PyVal::NONE));
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

    let meta_iter = make_fn("__iter__", |args, _| {
        let Some(&cls) = args.first() else {
            return ops::py_get_iter(py_list_val(Vec::new()));
        };
        ops::py_get_iter(py_list_val(enum_members_list(cls)))
    });
    let meta_len = make_fn("__len__", |args, _| {
        let Some(&cls) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(enum_members_list(cls).len() as i64)
    });
    let meta_getitem = make_fn("__getitem__", |args, _| {
        let Some(&cls) = args.first() else {
            return raise_exc("KeyError", "missing enum name");
        };
        let key = args.get(1).copied().unwrap_or(PyVal::NONE);
        let mmap = ops::py_getattr(cls, "_member_map_");
        if ops::has_exc() {
            ops::clear_exc();
            return raise_exc("KeyError", fmt::py_repr(key));
        }
        ops::py_getitem(mmap, key)
    });
    let meta_call = make_fn("__call__", |args, _| {
        let Some(&cls) = args.first() else {
            return raise_exc("TypeError", "Enum lookup requires value");
        };
        let Some(&val) = args.get(1) else {
            return raise_exc("TypeError", "Enum lookup missing value");
        };
        let vmap = ops::py_getattr(cls, "_value2member_map_");
        if !ops::has_exc() {
            let found = ops::py_getitem(vmap, val);
            if !ops::has_exc() {
                return found;
            }
            ops::clear_exc();
        } else {
            ops::clear_exc();
        }
        // For Flag/IntFlag, allow composite bitwise combinations like `Perm(3)`!
        let is_flag = ops::py_getattr(cls, "_is_flag_");
        if !ops::has_exc()
            && ops::py_truthy(is_flag)
            && let Some(n) = as_i64(val)
        {
            return make_flag_composite(cls, n);
        }
        if ops::has_exc() {
            ops::clear_exc();
        }
        raise_exc(
            "ValueError",
            format!("{} is not a valid enum value", fmt::py_repr(val)),
        )
    });

    let enum_meta = pyc_rt::object_model::build_class(
        "EnumType",
        &[type_cls],
        py_dict_val(vec![
            (py_str_val("__iter__"), meta_iter),
            (py_str_val("__len__"), meta_len),
            (py_str_val("__getitem__"), meta_getitem),
            (py_str_val("__call__"), meta_call),
        ]),
        &[],
    );

    let init_subclass = make_fn("__init_subclass__", |args, _| {
        let Some(&cls_val) = args.first() else {
            return PyVal::NONE;
        };
        let is_flag = {
            let v = ops::py_getattr(cls_val, "_is_flag_");
            if ops::has_exc() {
                ops::clear_exc();
                false
            } else {
                ops::py_truthy(v)
            }
        };
        let is_str_enum = {
            let v = ops::py_getattr(cls_val, "_is_str_enum_");
            if ops::has_exc() {
                ops::clear_exc();
                false
            } else {
                ops::py_truthy(v)
            }
        };
        let raw_members: Vec<(String, PyVal)> = cls_val
            .as_obj()
            .and_then(|cid| {
                pyc_rt::arena::with_obj(cid, |o| match o {
                    PyObject::Class(c) => {
                        let mut members = Vec::new();
                        for (k, v) in &c.attrs {
                            if k.starts_with('_') {
                                continue;
                            }
                            let is_callable_or_desc = v.as_obj().is_some_and(|oid| {
                                pyc_rt::arena::with_obj(oid, |mo| {
                                    matches!(
                                        mo,
                                        PyObject::Func(_)
                                            | PyObject::BuiltinFn(_)
                                            | PyObject::NativeFn { .. }
                                            | PyObject::Class(_)
                                            | PyObject::StaticMethod(_)
                                            | PyObject::ClassMethod(_)
                                            | PyObject::Property { .. }
                                    )
                                })
                                .unwrap_or(false)
                            });
                            if !is_callable_or_desc {
                                members.push((k.clone(), *v));
                            }
                        }
                        Some(members)
                    }
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();

        let mut member_map = Vec::with_capacity(raw_members.len());
        let mut val_map: Vec<(PyVal, PyVal)> = Vec::new();
        let mut member_list = Vec::new();
        let mut next_auto: i64 = 1;
        let mut seen_vals: Vec<(PyVal, PyVal)> = Vec::new();

        for (mname, raw_v) in raw_members {
            let mval = if is_auto_val(raw_v) {
                if is_str_enum {
                    py_str_val(mname.to_ascii_lowercase())
                } else if is_flag {
                    let v = next_auto;
                    next_auto <<= 1;
                    py_int_val(v)
                } else {
                    let v = next_auto;
                    next_auto += 1;
                    py_int_val(v)
                }
            } else {
                if let Some(n) = as_i64(raw_v) {
                    if is_flag {
                        if n > 0 {
                            let mut p = 1i64;
                            while p <= n {
                                p <<= 1;
                            }
                            next_auto = next_auto.max(p);
                        }
                    } else {
                        next_auto = next_auto.max(n + 1);
                    }
                }
                raw_v
            };

            // Alias handling: if another member already has the exact same value, point to canonical!
            if let Some((_, canonical)) = seen_vals.iter().find(|(sv, _)| ops::py_eq(*sv, mval)) {
                ops::py_setattr(cls_val, &mname, *canonical);
                member_map.push((py_str_val(mname), *canonical));
                continue;
            }
            let member = pyc_rt::object_model::object_new(cls_val);
            ops::py_setattr(member, "name", py_str_val(mname.clone()));
            ops::py_setattr(member, "value", mval);
            ops::py_setattr(cls_val, &mname, member);
            member_map.push((py_str_val(mname), member));
            val_map.push((mval, member));
            seen_vals.push((mval, member));
            member_list.push(member);
        }
        ops::py_setattr(cls_val, "_member_map_", py_dict_val(member_map));
        ops::py_setattr(cls_val, "_value2member_map_", py_dict_val(val_map));
        ops::py_setattr(cls_val, "_member_list_", py_list_val(member_list));
        PyVal::NONE
    });

    let enum_repr = make_fn("__repr__", |args, _| {
        let Some(&self_v) = args.first() else {
            return py_str_val("<Enum>");
        };
        let cname = with_rt(|rt| rt.type_of(self_v))
            .as_obj()
            .and_then(|cid| {
                pyc_rt::arena::with_obj(cid, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "Enum".to_owned());
        let mname = ops::py_getattr(self_v, "name");
        let mval = ops::py_getattr(self_v, "value");
        py_str_val(format!(
            "<{cname}.{}: {}>",
            fmt::py_str(mname),
            fmt::py_repr(mval)
        ))
    });
    let enum_str = make_fn("__str__", |args, _| {
        let Some(&self_v) = args.first() else {
            return py_str_val("Enum");
        };
        let cname = with_rt(|rt| rt.type_of(self_v))
            .as_obj()
            .and_then(|cid| {
                pyc_rt::arena::with_obj(cid, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "Enum".to_owned());
        let mname = ops::py_getattr(self_v, "name");
        py_str_val(format!("{cname}.{}", fmt::py_str(mname)))
    });
    let enum_eq = make_fn("__eq__", |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        PyVal::from_bool(args[0] == args[1])
    });
    let enum_hash = make_fn("__hash__", |args, _| {
        let Some(&self_v) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(pyc_rt::dict_storage::mix64(self_v.to_bits()) as i64)
    });

    let enum_cls = pyc_rt::object_model::build_class(
        "Enum",
        &[obj_cls],
        py_dict_val(vec![
            (py_str_val("__init_subclass__"), init_subclass),
            (py_str_val("__repr__"), enum_repr),
            (py_str_val("__str__"), enum_str),
            (py_str_val("__eq__"), enum_eq),
            (py_str_val("__hash__"), enum_hash),
        ]),
        &[("metaclass".to_owned(), enum_meta)],
    );

    let extract_enum_val = |v: PyVal| -> PyVal {
        let gv = ops::py_getattr(v, "value");
        if ops::has_exc() {
            ops::clear_exc();
            v
        } else {
            gv
        }
    };

    let int_enum_eq = make_fn("__eq__", move |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        PyVal::from_bool(ops::py_eq(
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        ))
    });
    let int_enum_lt = make_fn("__lt__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_cmp(
            ops::CMP_LT,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_le = make_fn("__le__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_cmp(
            ops::CMP_LTE,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_gt = make_fn("__gt__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_cmp(
            ops::CMP_GT,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_ge = make_fn("__ge__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_cmp(
            ops::CMP_GTE,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_add = make_fn("__add__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_binop(
            ops::BINOP_ADD,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_radd = make_fn("__radd__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_binop(
            ops::BINOP_ADD,
            extract_enum_val(args[1]),
            extract_enum_val(args[0]),
        )
    });
    let int_enum_hash = make_fn("__hash__", move |args, _| {
        let Some(&s) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(pyc_rt::dict_storage::py_hash_u64(extract_enum_val(s)).unwrap_or(0) as i64)
    });
    let int_enum_int = make_fn("__int__", move |args, _| {
        args.first().map_or(py_int_val(0), |&s| extract_enum_val(s))
    });
    let int_enum_cls = pyc_rt::object_model::build_class(
        "IntEnum",
        &[enum_cls],
        py_dict_val(vec![
            (py_str_val("__eq__"), int_enum_eq),
            (py_str_val("__lt__"), int_enum_lt),
            (py_str_val("__le__"), int_enum_le),
            (py_str_val("__gt__"), int_enum_gt),
            (py_str_val("__ge__"), int_enum_ge),
            (py_str_val("__add__"), int_enum_add),
            (py_str_val("__radd__"), int_enum_radd),
            (py_str_val("__hash__"), int_enum_hash),
            (py_str_val("__int__"), int_enum_int),
        ]),
        &[],
    );

    // StrEnum
    let str_enum_str = make_fn("__str__", move |args, _| {
        args.first()
            .map_or_else(|| py_str_val(""), |&s| extract_enum_val(s))
    });
    let str_enum_eq = make_fn("__eq__", move |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        PyVal::from_bool(ops::py_eq(
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        ))
    });
    let str_enum_hash = make_fn("__hash__", move |args, _| {
        let Some(&s) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(pyc_rt::dict_storage::py_hash_u64(extract_enum_val(s)).unwrap_or(0) as i64)
    });
    let str_enum_len = make_fn("__len__", move |args, _| {
        let Some(&s) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(ops::py_len(extract_enum_val(s)).unwrap_or(0))
    });
    let str_enum_cls = pyc_rt::object_model::build_class(
        "StrEnum",
        &[enum_cls],
        py_dict_val(vec![
            (py_str_val("_is_str_enum_"), PyVal::TRUE),
            (py_str_val("__str__"), str_enum_str),
            (py_str_val("__eq__"), str_enum_eq),
            (py_str_val("__hash__"), str_enum_hash),
            (py_str_val("__len__"), str_enum_len),
        ]),
        &[],
    );

    // Flag & IntFlag
    let flag_or = make_fn("__or__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        let cls = with_rt(|rt| rt.type_of(args[0]));
        let a = as_i64(extract_enum_val(args[0])).unwrap_or(0);
        let b = as_i64(extract_enum_val(args[1])).unwrap_or(0);
        make_flag_composite(cls, a | b)
    });
    let flag_and = make_fn("__and__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        let cls = with_rt(|rt| rt.type_of(args[0]));
        let a = as_i64(extract_enum_val(args[0])).unwrap_or(0);
        let b = as_i64(extract_enum_val(args[1])).unwrap_or(0);
        make_flag_composite(cls, a & b)
    });
    let flag_xor = make_fn("__xor__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        let cls = with_rt(|rt| rt.type_of(args[0]));
        let a = as_i64(extract_enum_val(args[0])).unwrap_or(0);
        let b = as_i64(extract_enum_val(args[1])).unwrap_or(0);
        make_flag_composite(cls, a ^ b)
    });
    let flag_invert = make_fn("__invert__", move |args, _| {
        let Some(&s) = args.first() else {
            return py_not_implemented();
        };
        let cls = with_rt(|rt| rt.type_of(s));
        let mut all_bits = 0i64;
        for m in enum_members_list(cls) {
            all_bits |= as_i64(ops::py_getattr(m, "value")).unwrap_or(0);
        }
        let a = as_i64(extract_enum_val(s)).unwrap_or(0);
        make_flag_composite(cls, all_bits & !a)
    });
    let flag_contains = make_fn("__contains__", move |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        let a = as_i64(extract_enum_val(args[0])).unwrap_or(0);
        let b = as_i64(extract_enum_val(args[1])).unwrap_or(0);
        PyVal::from_bool((a & b) == b)
    });
    let flag_bool = make_fn("__bool__", move |args, _| {
        let Some(&s) = args.first() else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(as_i64(extract_enum_val(s)).unwrap_or(0) != 0)
    });
    let flag_eq = make_fn("__eq__", move |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        let c1 = with_rt(|rt| rt.type_of(args[0]));
        let c2 = with_rt(|rt| rt.type_of(args[1]));
        if c1 != c2 {
            return PyVal::FALSE;
        }
        PyVal::from_bool(ops::py_eq(
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        ))
    });

    let flag_cls = pyc_rt::object_model::build_class(
        "Flag",
        &[enum_cls],
        py_dict_val(vec![
            (py_str_val("_is_flag_"), PyVal::TRUE),
            (py_str_val("__or__"), flag_or),
            (py_str_val("__and__"), flag_and),
            (py_str_val("__xor__"), flag_xor),
            (py_str_val("__invert__"), flag_invert),
            (py_str_val("__contains__"), flag_contains),
            (py_str_val("__bool__"), flag_bool),
            (py_str_val("__eq__"), flag_eq),
        ]),
        &[],
    );

    let int_flag_cls = pyc_rt::object_model::build_class(
        "IntFlag",
        &[int_enum_cls, flag_cls],
        py_dict_val(vec![
            (py_str_val("_is_flag_"), PyVal::TRUE),
            (py_str_val("__eq__"), int_enum_eq),
            (py_str_val("__or__"), flag_or),
            (py_str_val("__and__"), flag_and),
            (py_str_val("__xor__"), flag_xor),
            (py_str_val("__invert__"), flag_invert),
            (py_str_val("__contains__"), flag_contains),
            (py_str_val("__bool__"), flag_bool),
            (py_str_val("__int__"), int_enum_int),
            (py_str_val("__hash__"), int_enum_hash),
        ]),
        &[],
    );

    let auto_fn = make_fn("auto", |_, _| {
        make_native_obj_with("auto", Vec::new(), AutoSentinel)
    });

    let unique_fn = make_fn("unique", |args, _| {
        let Some(&cls) = args.first() else {
            return PyVal::NONE;
        };
        let mmap = ops::py_getattr(cls, "_member_map_");
        if ops::has_exc() {
            ops::clear_exc();
            return cls;
        }
        let pairs: Vec<(String, PyVal)> = mmap
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Dict(d) => {
                        Some(d.iter_pairs().map(|(k, v)| (fmt::py_str(k), v)).collect())
                    }
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        let mut dups = Vec::new();
        for (name, member) in pairs {
            let canonical_name = fmt::py_str(ops::py_getattr(member, "name"));
            if name != canonical_name {
                dups.push(format!("{name} -> {canonical_name}"));
            }
        }
        if !dups.is_empty() {
            return raise_exc(
                "ValueError",
                format!("duplicate values found in enum: {}", dups.join(", ")),
            );
        }
        cls
    });

    make_module(
        "enum",
        vec![
            ("Enum".to_owned(), enum_cls),
            ("IntEnum".to_owned(), int_enum_cls),
            ("StrEnum".to_owned(), str_enum_cls),
            ("Flag".to_owned(), flag_cls),
            ("IntFlag".to_owned(), int_flag_cls),
            ("EnumType".to_owned(), enum_meta),
            ("EnumMeta".to_owned(), enum_meta),
            ("auto".to_owned(), auto_fn),
            ("unique".to_owned(), unique_fn),
        ],
    )
}
