//! `dataclasses` field specs, synthesis, and module builder.

#[allow(unused_imports)]
use super::*;

pub(super) struct MissingSentinel;
pub(super) struct KwOnlySentinel;

#[derive(Clone)]
pub(super) struct FieldSpec {
    pub(super) name: String,
    pub(super) typ: crate::KeepVal,
    pub(super) default: Option<crate::KeepVal>,
    pub(super) default_factory: Option<crate::KeepVal>,
    pub(super) init: bool,
    pub(super) repr: bool,
    pub(super) compare: bool,
    pub(super) kw_only: bool,
    pub(super) metadata: crate::KeepVal,
}

pub(super) fn is_missing(v: PyVal) -> bool {
    extract_payload::<MissingSentinel>(v).is_some()
}

pub(super) fn is_kw_only_marker(v: PyVal) -> bool {
    extract_payload::<KwOnlySentinel>(v).is_some()
}

pub(super) fn make_field_obj(spec: &FieldSpec, missing_val: PyVal) -> PyVal {
    make_native_obj_with(
        "Field",
        vec![
            ("name".to_owned(), py_str_val(spec.name.clone())),
            ("type".to_owned(), spec.typ.val()),
            (
                "default".to_owned(),
                spec.default.as_ref().map_or(missing_val, |k| k.val()),
            ),
            (
                "default_factory".to_owned(),
                spec.default_factory
                    .as_ref()
                    .map_or(missing_val, |k| k.val()),
            ),
            ("init".to_owned(), PyVal::from_bool(spec.init)),
            ("repr".to_owned(), PyVal::from_bool(spec.repr)),
            ("compare".to_owned(), PyVal::from_bool(spec.compare)),
            ("kw_only".to_owned(), PyVal::from_bool(spec.kw_only)),
            ("metadata".to_owned(), spec.metadata.val()),
        ],
        spec.clone(),
    )
}

pub(super) fn extract_dc_fields(cls: PyVal) -> Vec<FieldSpec> {
    let fdict = ops::py_getattr(cls, "__dataclass_fields__");
    if ops::has_exc() {
        ops::clear_exc();
        return Vec::new();
    }
    let vals: Vec<PyVal> = fdict
        .as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Dict(d) => Some(d.iter_pairs().map(|(_, v)| v).collect::<Vec<_>>()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_default();
    vals.into_iter()
        .filter_map(|v| extract_payload::<FieldSpec>(v).map(|f| (*f).clone()))
        .collect()
}

pub(super) fn dc_asdict_rec(val: PyVal) -> PyVal {
    let cls = with_rt(|rt| rt.type_of(val));
    let fspecs = extract_dc_fields(cls);
    if !fspecs.is_empty() {
        let mut pairs = Vec::with_capacity(fspecs.len());
        for f in &fspecs {
            let fv = ops::py_getattr(val, &f.name);
            pairs.push((py_str_val(f.name.clone()), dc_asdict_rec(fv)));
        }
        return py_dict_val(pairs);
    }
    if let Some(id) = val.as_obj() {
        let kind = pyc_rt::arena::with_obj(id, |o| match o {
            PyObject::List(_) => 1u8,
            PyObject::Tuple(_) => 2u8,
            PyObject::Dict(_) => 3u8,
            _ => 0u8,
        })
        .unwrap_or(0);
        match kind {
            1 => {
                let xs = collect_seq(val).into_iter().map(dc_asdict_rec).collect();
                return py_list_val(xs);
            }
            2 => {
                let xs = collect_seq(val).into_iter().map(dc_asdict_rec).collect();
                return py_tuple_val(xs);
            }
            3 => {
                let pairs: Vec<(PyVal, PyVal)> = pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                    _ => Vec::new(),
                })
                .unwrap_or_default();
                return py_dict_val(
                    pairs
                        .into_iter()
                        .map(|(k, v)| (dc_asdict_rec(k), dc_asdict_rec(v)))
                        .collect(),
                );
            }
            _ => {}
        }
    }
    val
}

pub(super) fn dc_astuple_rec(val: PyVal) -> PyVal {
    let cls = with_rt(|rt| rt.type_of(val));
    let fspecs = extract_dc_fields(cls);
    if !fspecs.is_empty() {
        let mut items = Vec::with_capacity(fspecs.len());
        for f in &fspecs {
            let fv = ops::py_getattr(val, &f.name);
            items.push(dc_astuple_rec(fv));
        }
        return py_tuple_val(items);
    }
    if let Some(id) = val.as_obj() {
        let kind = pyc_rt::arena::with_obj(id, |o| match o {
            PyObject::List(_) => 1u8,
            PyObject::Tuple(_) => 2u8,
            _ => 0u8,
        })
        .unwrap_or(0);
        match kind {
            1 => return py_list_val(collect_seq(val).into_iter().map(dc_astuple_rec).collect()),
            2 => return py_tuple_val(collect_seq(val).into_iter().map(dc_astuple_rec).collect()),
            _ => {}
        }
    }
    val
}

pub(crate) fn build_dataclasses_module() -> PyVal {
    let frozen_err = ensure_exc_subclass("FrozenInstanceError", "AttributeError");
    let missing_val = make_native_obj_with(
        "_MISSING_TYPE",
        vec![(
            "__repr__".to_owned(),
            make_fn("__repr__", |_, _| py_str_val("MISSING")),
        )],
        MissingSentinel,
    );
    let kw_only_val = make_native_obj_with(
        "_KW_ONLY_TYPE",
        vec![(
            "__repr__".to_owned(),
            make_fn("__repr__", |_, _| py_str_val("KW_ONLY")),
        )],
        KwOnlySentinel,
    );

    let m_for_field = missing_val;
    let field_fn = make_fn("field", move |_, kw| {
        let def = kw_get(kw, "default").filter(|v| !is_missing(*v));
        let def_fac = kw_get(kw, "default_factory").filter(|v| !is_missing(*v));
        if def.is_some() && def_fac.is_some() {
            return raise_exc(
                "ValueError",
                "cannot specify both default and default_factory",
            );
        }
        let spec = FieldSpec {
            name: String::new(),
            typ: crate::KeepVal::new(PyVal::NONE),
            default: def.map(crate::KeepVal::new),
            default_factory: def_fac.map(crate::KeepVal::new),
            init: kw_get(kw, "init").is_none_or(ops::py_truthy),
            repr: kw_get(kw, "repr").is_none_or(ops::py_truthy),
            compare: kw_get(kw, "compare").is_none_or(ops::py_truthy),
            kw_only: kw_get(kw, "kw_only").is_some_and(|v| !is_missing(v) && ops::py_truthy(v)),
            metadata: crate::KeepVal::new(
                kw_get(kw, "metadata")
                    .filter(|v| !v.is_none())
                    .unwrap_or_else(|| py_dict_val(Vec::new())),
            ),
        };
        make_field_obj(&spec, m_for_field)
    });

    let m_for_dc = missing_val;
    let dataclass_fn = make_fn("dataclass", move |args, kw| {
        let gen_init = kw_get(kw, "init").is_none_or(ops::py_truthy);
        let gen_repr = kw_get(kw, "repr").is_none_or(ops::py_truthy);
        let gen_eq = kw_get(kw, "eq").is_none_or(ops::py_truthy);
        let gen_order = kw_get(kw, "order").is_some_and(ops::py_truthy);
        let unsafe_hash = kw_get(kw, "unsafe_hash").is_some_and(ops::py_truthy);
        let frozen = kw_get(kw, "frozen").is_some_and(ops::py_truthy);
        let cls_kw_only = kw_get(kw, "kw_only").is_some_and(ops::py_truthy);
        let use_slots = kw_get(kw, "slots").is_some_and(ops::py_truthy);
        let missing_v = m_for_dc;

        let decorate = move |cls: PyVal| -> PyVal {
            let mro = with_rt(|rt| rt.class_mro(cls));
            let (cls_name, has_init, has_repr, has_eq, has_hash) = cls
                .as_obj()
                .and_then(|cid| {
                    pyc_rt::arena::with_obj(cid, |o| match o {
                        PyObject::Class(c) => Some((
                            c.name.clone(),
                            c.attrs.contains_key("__init__"),
                            c.attrs.contains_key("__repr__"),
                            c.attrs.contains_key("__eq__"),
                            c.attrs.contains_key("__hash__"),
                        )),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| (String::new(), true, true, true, true));

            // Collect inherited + own dataclass fields in MRO base->derived order!
            let mut specs: Vec<FieldSpec> = Vec::new();
            for &base in mro.iter().rev() {
                if base == cls {
                    continue;
                }
                for bf in extract_dc_fields(base) {
                    if let Some(pos) = specs.iter().position(|x| x.name == bf.name) {
                        specs[pos] = bf;
                    } else {
                        specs.push(bf);
                    }
                }
            }
            let own_ann: Vec<(String, PyVal)> = cls
                .as_obj()
                .and_then(|cid| {
                    pyc_rt::arena::with_obj(cid, |o| match o {
                        PyObject::Class(c) => c.attrs.get("__annotations__"),
                        _ => None,
                    })
                    .flatten()
                })
                .and_then(|av| {
                    av.as_obj().and_then(|aid| {
                        pyc_rt::arena::with_obj(aid, |o| match o {
                            PyObject::Dict(d) => {
                                Some(d.iter_pairs().map(|(k, v)| (fmt::py_str(k), v)).collect())
                            }
                            _ => None,
                        })
                        .flatten()
                    })
                })
                .unwrap_or_default();

            let mut after_kw_only = cls_kw_only;
            for (fname, ftyp) in own_ann {
                if is_kw_only_marker(ftyp) {
                    after_kw_only = true;
                    continue;
                }
                let attr_val = cls.as_obj().and_then(|cid| {
                    pyc_rt::arena::with_obj(cid, |o| match o {
                        PyObject::Class(c) => c.attrs.get(&fname),
                        _ => None,
                    })
                    .flatten()
                });
                let spec = if let Some(av) = attr_val
                    && let Some(fs) = extract_payload::<FieldSpec>(av)
                {
                    let mut s = (*fs).clone();
                    s.name = fname.clone();
                    s.typ = crate::KeepVal::new(ftyp);
                    if after_kw_only {
                        s.kw_only = true;
                    }
                    s
                } else {
                    FieldSpec {
                        name: fname.clone(),
                        typ: crate::KeepVal::new(ftyp),
                        default: attr_val.map(crate::KeepVal::new),
                        default_factory: None,
                        init: true,
                        repr: true,
                        compare: true,
                        kw_only: after_kw_only,
                        metadata: crate::KeepVal::new(py_dict_val(Vec::new())),
                    }
                };
                if let Some(pos) = specs.iter().position(|x| x.name == spec.name) {
                    specs[pos] = spec;
                } else {
                    specs.push(spec);
                }
            }

            let dc_field_pairs: Vec<(PyVal, PyVal)> = specs
                .iter()
                .map(|s| (py_str_val(s.name.clone()), make_field_obj(s, missing_v)))
                .collect();
            ops::py_setattr(cls, "__dataclass_fields__", py_dict_val(dc_field_pairs));

            if use_slots {
                let slot_names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
                let slots_tup =
                    py_tuple_val(slot_names.iter().map(|s| py_str_val(s.clone())).collect());
                ops::py_setattr(cls, "__slots__", slots_tup);
                if let Some(cid) = cls.as_obj() {
                    let mut s_all = slot_names;
                    if frozen {
                        s_all.push("_dc_frozen_done".to_owned());
                    }
                    let _ = pyc_rt::arena::with_obj_mut(cid, |o| {
                        if let PyObject::Class(c) = o {
                            c.slots = Some(s_all);
                            c.has_dict = false;
                        }
                    });
                }
            }

            let specs_arc = Arc::new(specs);

            if gen_init && !has_init {
                let sf = Arc::clone(&specs_arc);
                let is_frozen = frozen;
                let init_fn = make_fn("__init__", move |iargs, ikw| {
                    let Some(&self_v) = iargs.first() else {
                        return PyVal::NONE;
                    };
                    let pos = &iargs[1..];
                    let pos_fields: Vec<&FieldSpec> =
                        sf.iter().filter(|f| f.init && !f.kw_only).collect();
                    if pos.len() > pos_fields.len() {
                        return raise_exc(
                            "TypeError",
                            format!(
                                "__init__() takes {} positional arguments but {} were given",
                                pos_fields.len() + 1,
                                pos.len() + 1
                            ),
                        );
                    }
                    let mut pos_idx = 0usize;
                    for f in sf.iter() {
                        let val = if !f.init {
                            if let Some(ref df) = f.default_factory {
                                let r = ops::call_value(df.val(), &[], &[]);
                                if ops::has_exc() {
                                    return PyVal::NONE;
                                }
                                r
                            } else if let Some(ref dv) = f.default {
                                dv.val()
                            } else {
                                continue;
                            }
                        } else if !f.kw_only && pos_idx < pos.len() {
                            let v = pos[pos_idx];
                            pos_idx += 1;
                            v
                        } else if let Some(kv) = kw_get(ikw, &f.name) {
                            kv
                        } else if let Some(ref df) = f.default_factory {
                            let r = ops::call_value(df.val(), &[], &[]);
                            if ops::has_exc() {
                                return PyVal::NONE;
                            }
                            r
                        } else if let Some(ref dv) = f.default {
                            dv.val()
                        } else {
                            return raise_exc(
                                "TypeError",
                                format!("__init__() missing required argument: '{}'", f.name),
                            );
                        };
                        pyc_rt::object_model::object_setattr(self_v, &f.name, val);
                    }
                    // Invoke `__post_init__` if defined on class!
                    let cls_now = with_rt(|rt| rt.type_of(self_v));
                    if let Some(post) = pyc_rt::heap::class_lookup_arena(cls_now, "__post_init__") {
                        let _ = ops::call_value(post, &[self_v], &[]);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                    }
                    if is_frozen {
                        pyc_rt::object_model::object_setattr(
                            self_v,
                            "_dc_frozen_done",
                            PyVal::TRUE,
                        );
                    }
                    PyVal::NONE
                });
                ops::py_setattr(cls, "__init__", init_fn);
            }

            if frozen {
                let sa_fn = make_fn("__setattr__", |sargs, _| {
                    let Some(&self_v) = sargs.first() else {
                        return PyVal::NONE;
                    };
                    let attr = sargs.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
                    let val = sargs.get(2).copied().unwrap_or(PyVal::NONE);
                    let done = self_v.as_obj().is_some_and(|oid| {
                        pyc_rt::arena::with_obj(oid, |o| match o {
                            PyObject::Instance(inst) => {
                                let names =
                                    pyc_rt::heap::with_shapes(|s| s.names(inst.shape_id).to_vec());
                                names.iter().any(|n| n == "_dc_frozen_done")
                            }
                            _ => false,
                        })
                        .unwrap_or(false)
                    });
                    if done {
                        return raise_exc(
                            "FrozenInstanceError",
                            format!("cannot assign to field '{attr}'"),
                        );
                    }
                    pyc_rt::object_model::object_setattr(self_v, &attr, val);
                    PyVal::NONE
                });
                let da_fn = make_fn("__delattr__", |dargs, _| {
                    let attr = dargs.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
                    raise_exc(
                        "FrozenInstanceError",
                        format!("cannot delete field '{attr}'"),
                    )
                });
                ops::py_setattr(cls, "__setattr__", sa_fn);
                ops::py_setattr(cls, "__delattr__", da_fn);
            }

            if gen_repr && !has_repr {
                let sf = Arc::clone(&specs_arc);
                let cname = cls_name.clone();
                let repr_fn = make_fn("__repr__", move |rargs, _| {
                    let Some(&self_v) = rargs.first() else {
                        return py_str_val(format!("{cname}()"));
                    };
                    let parts: Vec<String> = sf
                        .iter()
                        .filter(|f| f.repr)
                        .map(|f| {
                            let v = ops::py_getattr(self_v, &f.name);
                            format!("{}={}", f.name, fmt::py_repr(v))
                        })
                        .collect();
                    py_str_val(format!("{cname}({})", parts.join(", ")))
                });
                ops::py_setattr(cls, "__repr__", repr_fn);
            }

            if gen_eq && !has_eq {
                let sf = Arc::clone(&specs_arc);
                let eq_fn = make_fn("__eq__", move |eargs, _| {
                    if eargs.len() < 2 {
                        return py_not_implemented();
                    }
                    let c1 = with_rt(|rt| rt.type_of(eargs[0]));
                    let c2 = with_rt(|rt| rt.type_of(eargs[1]));
                    if c1 != c2 {
                        return py_not_implemented();
                    }
                    for f in sf.iter().filter(|f| f.compare) {
                        let a = ops::py_getattr(eargs[0], &f.name);
                        let b = ops::py_getattr(eargs[1], &f.name);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        if !ops::py_eq(a, b) {
                            return PyVal::FALSE;
                        }
                    }
                    PyVal::TRUE
                });
                ops::py_setattr(cls, "__eq__", eq_fn);
            }

            if gen_order {
                let mk_cmp = |op: u8, dname: &'static str, sf: Arc<Vec<FieldSpec>>| {
                    make_fn(dname, move |cargs, _| {
                        if cargs.len() < 2 {
                            return py_not_implemented();
                        }
                        let c1 = with_rt(|rt| rt.type_of(cargs[0]));
                        let c2 = with_rt(|rt| rt.type_of(cargs[1]));
                        if c1 != c2 {
                            return py_not_implemented();
                        }
                        let t1 = py_tuple_val(
                            sf.iter()
                                .filter(|f| f.compare)
                                .map(|f| ops::py_getattr(cargs[0], &f.name))
                                .collect(),
                        );
                        let t2 = py_tuple_val(
                            sf.iter()
                                .filter(|f| f.compare)
                                .map(|f| ops::py_getattr(cargs[1], &f.name))
                                .collect(),
                        );
                        ops::py_cmp(op, t1, t2)
                    })
                };
                ops::py_setattr(
                    cls,
                    "__lt__",
                    mk_cmp(ops::CMP_LT, "__lt__", Arc::clone(&specs_arc)),
                );
                ops::py_setattr(
                    cls,
                    "__le__",
                    mk_cmp(ops::CMP_LTE, "__le__", Arc::clone(&specs_arc)),
                );
                ops::py_setattr(
                    cls,
                    "__gt__",
                    mk_cmp(ops::CMP_GT, "__gt__", Arc::clone(&specs_arc)),
                );
                ops::py_setattr(
                    cls,
                    "__ge__",
                    mk_cmp(ops::CMP_GTE, "__ge__", Arc::clone(&specs_arc)),
                );
            }

            if (frozen || unsafe_hash) && !has_hash {
                let sf = Arc::clone(&specs_arc);
                let hash_fn = make_fn("__hash__", move |hargs, _| {
                    let Some(&self_v) = hargs.first() else {
                        return py_int_val(0);
                    };
                    let tup = py_tuple_val(
                        sf.iter()
                            .filter(|f| f.compare)
                            .map(|f| ops::py_getattr(self_v, &f.name))
                            .collect(),
                    );
                    let h = pyc_rt::dict_storage::py_hash_u64(tup).unwrap_or(0);
                    py_int_val(h as i64)
                });
                ops::py_setattr(cls, "__hash__", hash_fn);
            }
            cls
        };

        if let Some(&cls) = args.first()
            && !cls.is_none()
        {
            decorate(cls)
        } else {
            make_fn("dataclass_decorator", move |dargs, _| {
                if let Some(&cls) = dargs.first() {
                    decorate(cls)
                } else {
                    PyVal::NONE
                }
            })
        }
    });

    let m_for_fields = missing_val;
    let fields_fn = make_fn("fields", move |args, _| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "fields() requires 1 argument");
        };
        let cls = if obj.as_obj().is_some_and(|id| {
            pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
        }) {
            obj
        } else {
            with_rt(|rt| rt.type_of(obj))
        };
        let specs = extract_dc_fields(cls);
        py_tuple_val(
            specs
                .iter()
                .map(|s| make_field_obj(s, m_for_fields))
                .collect(),
        )
    });

    let asdict_fn = make_fn("asdict", |args, _| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "asdict() requires 1 argument");
        };
        dc_asdict_rec(obj)
    });

    let astuple_fn = make_fn("astuple", |args, _| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "astuple() requires 1 argument");
        };
        dc_astuple_rec(obj)
    });

    let replace_fn = make_fn("replace", |args, kw| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "replace() requires 1 argument");
        };
        let cls = with_rt(|rt| rt.type_of(obj));
        let specs = extract_dc_fields(cls);
        let mut new_kw: Vec<(String, PyVal)> = Vec::new();
        for f in specs.iter().filter(|f| f.init) {
            let v = kw_get(kw, &f.name).unwrap_or_else(|| ops::py_getattr(obj, &f.name));
            new_kw.push((f.name.clone(), v));
        }
        ops::call_value(cls, &[], &new_kw)
    });

    let is_dc_fn = make_fn("is_dataclass", |args, _| {
        let Some(&obj) = args.first() else {
            return PyVal::FALSE;
        };
        let cls = if obj.as_obj().is_some_and(|id| {
            pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
        }) {
            obj
        } else {
            with_rt(|rt| rt.type_of(obj))
        };
        PyVal::from_bool(!extract_dc_fields(cls).is_empty())
    });

    make_module(
        "dataclasses",
        vec![
            ("dataclass".to_owned(), dataclass_fn),
            ("field".to_owned(), field_fn),
            ("fields".to_owned(), fields_fn),
            ("asdict".to_owned(), asdict_fn),
            ("astuple".to_owned(), astuple_fn),
            ("replace".to_owned(), replace_fn),
            ("is_dataclass".to_owned(), is_dc_fn),
            ("MISSING".to_owned(), missing_val),
            ("KW_ONLY".to_owned(), kw_only_val),
            ("FrozenInstanceError".to_owned(), frozen_err),
        ],
    )
}

// =========================================================================
// Full `enum` Module (`Enum`, `IntEnum`, `StrEnum`, `Flag`, `IntFlag`, `auto`, `unique`)
// =========================================================================
