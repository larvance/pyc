//! Phase 7 Complete Python Object Model:
//! - Exact C3 linearization MRO (`__mro__`, `mro()`)
//! - Metaclasses (`__prepare__`, `__new__`, `__init__`, `__call__`, `__init_subclass__`, `__set_name__`)
//! - Full Data & Non-Data Descriptor Protocol (`property`, `classmethod`, `staticmethod`, `__get__`/`__set__`/`__delete__`)
//! - Zero-arg & 2-arg `super()`
//! - `__slots__` enforcement and `__getattribute__` / `__getattr__` / `__setattr__` / `__delattr__`

use crate::fmt;
use crate::heap::{
    BuiltinMethodKind, BuiltinType, PyClass, PyInstance, PyObject, dec_ref, with_rt, with_rt_mut,
    with_thread, with_thread_mut,
};
use crate::ops;
use crate::val::{ObjId, PyVal};

/// Computes exact C3 linearization MRO for `cls` given its direct `bases`.
pub fn compute_c3_mro(cls: PyVal, bases: &[PyVal]) -> Result<Vec<PyVal>, String> {
    if bases.is_empty() {
        return Ok(vec![cls]);
    }
    let mut seqs: Vec<Vec<PyVal>> = Vec::with_capacity(bases.len() + 1);
    with_rt(|rt| {
        for &b in bases {
            seqs.push(rt.class_mro(b));
        }
    });
    seqs.push(bases.to_vec());

    let mut result = vec![cls];
    loop {
        seqs.retain(|s| !s.is_empty());
        if seqs.is_empty() {
            return Ok(result);
        }
        // Find first head not appearing in the tail of any sequence.
        let mut chosen = None;
        for seq in &seqs {
            let head = seq[0];
            let in_any_tail = seqs.iter().any(|s| s[1..].contains(&head));
            if !in_any_tail {
                chosen = Some(head);
                break;
            }
        }
        let Some(head) = chosen else {
            return Err("Cannot create a consistent method resolution order (MRO)".to_owned());
        };
        result.push(head);
        for seq in &mut seqs {
            if seq.first().copied() == Some(head) {
                seq.remove(0);
            }
        }
    }
}

/// Determines the most-derived metaclass among `explicit_meta` and the metaclasses of `bases`.
pub fn determine_metaclass(bases: &[PyVal], explicit_meta: Option<PyVal>) -> Result<PyVal, String> {
    with_rt(|rt| {
        let type_cls = rt
            .type_classes
            .get(&BuiltinType::Type)
            .copied()
            .unwrap_or(PyVal::NONE);
        let mut winner = explicit_meta.unwrap_or(type_cls);
        // If explicit metaclass is not a `type` subclass (e.g. a function metaclass), use it directly.
        let winner_is_type = rt.is_subclass(winner, type_cls);
        if !winner_is_type {
            return Ok(winner);
        }
        for &b in bases {
            let b_meta = rt.type_of(b);
            if b_meta == winner || rt.is_subclass(winner, b_meta) {
                continue;
            }
            if rt.is_subclass(b_meta, winner) {
                winner = b_meta;
            } else {
                return Err(
                    "metaclass conflict: the metaclass of a derived class must be a (non-strict) subclass of the metaclasses of all its bases"
                        .to_owned(),
                );
            }
        }
        Ok(winner)
    })
}

/// Invokes `metaclass.__prepare__(name, bases, **extra_kw)` if defined, else returns `{}`.
pub fn prepare_class(name: &str, bases: &[PyVal], keywords: &[(String, PyVal)]) -> PyVal {
    let mut explicit_meta = None;
    let mut extra_kw = Vec::new();
    for (k, v) in keywords {
        if k == "metaclass" {
            explicit_meta = Some(*v);
        } else {
            extra_kw.push((k.clone(), *v));
        }
    }
    let meta = match determine_metaclass(bases, explicit_meta) {
        Ok(m) => m,
        Err(msg) => return with_rt_mut(|rt| rt.raise_msg("TypeError", msg)),
    };

    let prep_fn = with_rt(|rt| {
        let type_cls = rt
            .type_classes
            .get(&BuiltinType::Type)
            .copied()
            .unwrap_or(PyVal::NONE);
        if meta == type_cls {
            None
        } else {
            rt.class_lookup(meta, "__prepare__")
        }
    });

    if let Some(prep) = prep_fn {
        let name_v = with_rt_mut(|rt| rt.make_str(name));
        let bases_tup = with_rt_mut(|rt| rt.alloc(PyObject::Tuple(bases.to_vec())));
        // Bind `@classmethod` or plain function on metaclass!
        let callee = bind_descriptor_on_class(prep, meta);
        let ns = ops::call_value(callee, &[name_v, bases_tup], &extra_kw);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        return ns;
    }

    with_rt_mut(|rt| rt.alloc(PyObject::Dict(Vec::new())))
}

/// Builds a class from a `class` statement (`MakeClass`), dispatching to custom metaclasses
/// when `metaclass != type`.
pub fn build_class(
    name: &str,
    bases: &[PyVal],
    namespace: PyVal,
    keywords: &[(String, PyVal)],
) -> PyVal {
    let mut explicit_meta = None;
    let mut extra_kw = Vec::new();
    for (k, v) in keywords {
        if k == "metaclass" {
            explicit_meta = Some(*v);
        } else {
            extra_kw.push((k.clone(), *v));
        }
    }
    let meta = match determine_metaclass(bases, explicit_meta) {
        Ok(m) => m,
        Err(msg) => return with_rt_mut(|rt| rt.raise_msg("TypeError", msg)),
    };

    let type_cls = with_rt(|rt| {
        rt.type_classes
            .get(&BuiltinType::Type)
            .copied()
            .unwrap_or(PyVal::NONE)
    });

    if meta != type_cls {
        let name_v = with_rt_mut(|rt| rt.make_str(name));
        let bases_tup = with_rt_mut(|rt| rt.alloc(PyObject::Tuple(bases.to_vec())));
        return ops::call_value(meta, &[name_v, bases_tup, namespace], &extra_kw);
    }

    create_class_from_type(type_cls, name, bases, namespace, &extra_kw)
}

/// Core `type.__new__(mcs, name, bases, namespace, **extra_kw)` implementation:
/// computes C3 MRO, extracts `__slots__`, binds `defining_class` for 0-arg `super()`,
/// calls descriptor `__set_name__`, and calls base `__init_subclass__`.
pub fn create_class_from_type(
    metaclass: PyVal,
    name: &str,
    bases_in: &[PyVal],
    namespace: PyVal,
    extra_kw: &[(String, PyVal)],
) -> PyVal {
    let bases: Vec<PyVal> = if bases_in.is_empty() {
        let obj_cls = with_rt(|rt| {
            rt.type_classes
                .get(&BuiltinType::Object)
                .copied()
                .unwrap_or(PyVal::NONE)
        });
        if obj_cls.is_none() {
            Vec::new()
        } else {
            vec![obj_cls]
        }
    } else {
        bases_in.to_vec()
    };

    // Extract namespace `(String, PyVal)` entries (works for both built-in `dict` and custom mappings!).
    let attrs = extract_namespace_attrs(namespace);
    if ops::has_exc() {
        return PyVal::NONE;
    }

    // Extract `__qualname__`, `__doc__`, and `__slots__`.
    let qualname = attrs
        .iter()
        .find(|(k, _)| k == "__qualname__")
        .map(|(_, v)| fmt::py_str(*v))
        .unwrap_or_else(|| name.to_owned());
    let doc = attrs.iter().find(|(k, _)| k == "__doc__").and_then(|(_, v)| {
        if v.is_none() {
            None
        } else {
            Some(fmt::py_str(*v))
        }
    });

    // Extract own `__slots__` if present.
    let own_slots: Option<Vec<String>> =
        if let Some((_, slots_v)) = attrs.iter().find(|(k, _)| k == "__slots__") {
            let is_str = with_rt(|rt| {
                slots_v
                    .as_obj()
                    .is_some_and(|id| matches!(rt.get(id), Some(PyObject::Str(_))))
            });
            if is_str {
                Some(vec![fmt::py_str(*slots_v)])
            } else {
                let items = ops::collect_iterable(*slots_v);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                Some(items.into_iter().map(fmt::py_str).collect())
            }
        } else {
            None
        };

    // Determine effective slots & `has_dict` across inheritance hierarchy.
    let (eff_slots, has_dict, is_exception) = with_rt(|rt| {
        let is_exc = bases.iter().any(|&b| {
            rt.exc_classes
                .get("BaseException")
                .is_some_and(|&be| rt.is_subclass(b, be))
        });

        // A class has `__dict__` if it does not define `__slots__`, OR `"__dict__"` is in `__slots__`,
        // OR any non-`object` base has `__dict__`.
        let base_has_dict = bases.iter().any(|&b| {
            b.as_obj().is_some_and(|bid| match rt.get(bid) {
                Some(PyObject::Class(bc)) => {
                    bc.builtin_type != Some(BuiltinType::Object) && bc.has_dict
                }
                _ => false,
            })
        });

        let has_dict = match &own_slots {
            None => true,
            Some(sl) => sl.iter().any(|s| s == "__dict__") || base_has_dict,
        };

        let eff_slots = if has_dict {
            None
        } else {
            let mut combined = own_slots.clone().unwrap_or_default();
            for &b in &bases {
                if let Some(bid) = b.as_obj()
                    && let Some(PyObject::Class(bc)) = rt.get(bid)
                    && let Some(bslots) = &bc.slots
                {
                    for s in bslots {
                        if !combined.contains(s) {
                            combined.push(s.clone());
                        }
                    }
                }
            }
            Some(combined)
        };
        (eff_slots, has_dict, is_exc)
    });

    // Allocate the class placeholder first so we have its `PyVal` to place at `mro[0]`!
    let cls_val = with_rt_mut(|rt| {
        rt.alloc(PyObject::Class(PyClass {
            name: name.to_owned(),
            qualname,
            doc,
            bases: bases.clone(),
            mro: Vec::new(),
            metaclass,
            slots: eff_slots,
            has_dict,
            attrs: attrs.clone(),
            builtin_type: None,
            is_exception,
        }))
    });

    // Compute exact C3 MRO.
    let mro = match compute_c3_mro(cls_val, &bases) {
        Ok(m) => m,
        Err(msg) => return with_rt_mut(|rt| rt.raise_msg("TypeError", msg)),
    };

    // Populate `mro` and bind `defining_class = Some(cls_val)` on methods for zero-arg `super()`.
    with_rt_mut(|rt| {
        for &m in &mro {
            if m != cls_val {
                rt.inc_ref_val(m);
            }
        }
        if let Some(cid) = cls_val.as_obj()
            && let Some(PyObject::Class(c)) = rt.get_mut(cid)
        {
            c.mro = mro.clone();
        }

        // Bind `defining_class` on every function (or wrapped function) defined in this class body.
        let mut func_ids_to_bind: Vec<ObjId> = Vec::new();
        for (_, v) in &attrs {
            if let Some(oid) = v.as_obj() {
                match rt.get(oid) {
                    Some(PyObject::Func(_)) => func_ids_to_bind.push(oid),
                    Some(PyObject::ClassMethod(inner)) | Some(PyObject::StaticMethod(inner)) => {
                        if let Some(fid) = inner.as_obj() {
                            func_ids_to_bind.push(fid);
                        }
                    }
                    Some(PyObject::Property {
                        fget, fset, fdel, ..
                    }) => {
                        for opt in [fget, fset, fdel] {
                            if let Some(fv) = opt
                                && let Some(fid) = fv.as_obj()
                            {
                                func_ids_to_bind.push(fid);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for fid in func_ids_to_bind {
            if let Some(PyObject::Func(pf)) = rt.get_mut(fid)
                && pf.defining_class.is_none()
            {
                pf.defining_class = Some(cls_val);
                rt.inc_ref_val(cls_val);
            }
        }
    });

    // PEP 487: Call descriptor `__set_name__(owner, name)` for every attribute with `__set_name__`.
    for (attr_name, attr_val) in &attrs {
        let set_name_fn = with_rt(|rt| {
            let aty = rt.type_of(*attr_val);
            rt.class_lookup(aty, "__set_name__")
        });
        if let Some(sn) = set_name_fn {
            let name_str = with_rt_mut(|rt| rt.make_str(attr_name.clone()));
            let _ = ops::call_value(sn, &[*attr_val, cls_val, name_str], &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
        }
    }

    // PEP 487: Call `__init_subclass__(cls, **extra_kw)` on first superclass defining it!
    let init_sub = with_rt(|rt| rt.class_lookup_after(cls_val, cls_val, "__init_subclass__"));
    if let Some(init_fn) = init_sub {
        // `__init_subclass__` is implicitly a classmethod in Python 3.6+!
        let fn_to_call = with_rt(|rt| {
            if let Some(id) = init_fn.as_obj()
                && let Some(PyObject::ClassMethod(inner)) = rt.get(id)
            {
                return *inner;
            }
            init_fn
        });
        let _ = ops::call_value(fn_to_call, &[cls_val], extra_kw);
        if ops::has_exc() {
            return PyVal::NONE;
        }
    } else if !extra_kw.is_empty() {
        return with_rt_mut(|rt| {
            rt.raise_msg(
                "TypeError",
                format!(
                    "{}.__init_subclass__() takes no keyword arguments",
                    name
                ),
            )
        });
    }

    cls_val
}

fn extract_namespace_attrs(namespace: PyVal) -> Vec<(String, PyVal)> {
    let direct_dict = with_rt(|rt| {
        namespace.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Dict(pairs)) => Some(pairs.clone()),
            _ => None,
        })
    });
    if let Some(pairs) = direct_dict {
        return pairs
            .into_iter()
            .map(|(k, v)| (fmt::py_str(k), v))
            .collect();
    }

    // Custom mapping object (from `metaclass.__prepare__`): iterate keys and call `__getitem__`!
    let keys = ops::collect_iterable(namespace);
    if ops::has_exc() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        let v = ops::py_getitem(namespace, k);
        if ops::has_exc() {
            return Vec::new();
        }
        out.push((fmt::py_str(k), v));
    }
    out
}

/// Returns `true` if `val` is a Python data descriptor (defines `__set__` or `__delete__`, or is `property`).
pub fn is_data_descriptor(val: PyVal) -> bool {
    with_rt(|rt| {
        let Some(oid) = val.as_obj() else {
            return false;
        };
        match rt.get(oid) {
            Some(PyObject::Property { .. }) => true,
            Some(PyObject::Instance(inst)) => {
                rt.class_lookup(inst.class, "__set__").is_some()
                    || rt.class_lookup(inst.class, "__delete__").is_some()
            }
            _ => false,
        }
    })
}

/// Applies Python's descriptor `__get__(desc, instance, owner)` protocol on an attribute found on a class.
pub fn bind_descriptor_on_instance(attr: PyVal, inst: PyVal, owner: PyVal) -> PyVal {
    enum Action {
        PropertyGet(Option<PyVal>),
        ClassMethod(PyVal),
        StaticMethod(PyVal),
        BindFunc(PyVal),
        CustomGet(PyVal),
        Raw,
    }

    let action = with_rt(|rt| {
        let Some(aid) = attr.as_obj() else {
            return Action::Raw;
        };
        match rt.get(aid) {
            Some(PyObject::Property { fget, .. }) => Action::PropertyGet(*fget),
            Some(PyObject::ClassMethod(f)) => Action::ClassMethod(*f),
            Some(PyObject::StaticMethod(f)) => Action::StaticMethod(*f),
            Some(PyObject::Func(_))
            | Some(PyObject::BuiltinFn(crate::heap::BuiltinId::TypeCall)) => Action::BindFunc(attr),
            Some(PyObject::Instance(desc_inst)) => {
                if let Some(get_fn) = rt.class_lookup(desc_inst.class, "__get__") {
                    Action::CustomGet(get_fn)
                } else {
                    Action::Raw
                }
            }
            _ => Action::Raw,
        }
    });

    match action {
        Action::PropertyGet(Some(fget)) => ops::call_value(fget, &[inst], &[]),
        Action::PropertyGet(None) => {
            with_rt_mut(|rt| rt.raise_msg("AttributeError", "property has no getter"))
        }
        Action::ClassMethod(f) => with_rt_mut(|rt| {
            rt.alloc(PyObject::BoundMethod {
                receiver: owner,
                func: f,
            })
        }),
        Action::StaticMethod(f) => f,
        Action::BindFunc(f) => with_rt_mut(|rt| {
            rt.alloc(PyObject::BoundMethod {
                receiver: inst,
                func: f,
            })
        }),
        Action::CustomGet(get_fn) => ops::call_value(get_fn, &[attr, inst, owner], &[]),
        Action::Raw => attr,
    }
}

/// Applies Python's descriptor `__get__(desc, None, cls)` protocol when accessing an attribute on a class.
pub fn bind_descriptor_on_class(attr: PyVal, cls: PyVal) -> PyVal {
    enum Action {
        ClassMethod(PyVal),
        StaticMethod(PyVal),
        CustomGet(PyVal),
        Raw,
    }

    let action = with_rt(|rt| {
        let Some(aid) = attr.as_obj() else {
            return Action::Raw;
        };
        match rt.get(aid) {
            Some(PyObject::ClassMethod(f)) => Action::ClassMethod(*f),
            Some(PyObject::StaticMethod(f)) => Action::StaticMethod(*f),
            Some(PyObject::Instance(desc_inst)) => {
                if let Some(get_fn) = rt.class_lookup(desc_inst.class, "__get__") {
                    Action::CustomGet(get_fn)
                } else {
                    Action::Raw
                }
            }
            _ => Action::Raw,
        }
    });

    match action {
        Action::ClassMethod(f) => with_rt_mut(|rt| {
            rt.alloc(PyObject::BoundMethod {
                receiver: cls,
                func: f,
            })
        }),
        Action::StaticMethod(f) => f,
        Action::CustomGet(get_fn) => ops::call_value(get_fn, &[attr, PyVal::NONE, cls], &[]),
        Action::Raw => attr,
    }
}

/// Complete CPython `object.__getattribute__` + `__getattr__` implementation for user instances.
pub fn instance_getattr(obj: PyVal, oid: ObjId, name: &str) -> PyVal {
    let cls = with_rt(|rt| match rt.get(oid) {
        Some(PyObject::Instance(inst)) => Some(inst.class),
        _ => None,
    });
    let Some(cls) = cls else {
        return with_rt_mut(|rt| rt.raise_msg("AttributeError", format!("no attribute '{name}'")));
    };

    if name == "__class__" {
        return cls;
    }
    if name == "__dict__" {
        let (has_dict, pairs) = with_rt(|rt| {
            let hd = cls.as_obj().is_none_or(|cid| match rt.get(cid) {
                Some(PyObject::Class(c)) => c.has_dict,
                _ => true,
            });
            let attrs = match rt.get(oid) {
                Some(PyObject::Instance(inst)) => rt
                    .shapes
                    .names(inst.shape_id)
                    .iter()
                    .zip(inst.slots.iter())
                    .map(|(k, &v)| (k.clone(), v))
                    .collect(),
                _ => Vec::new(),
            };
            (hd, attrs)
        });
        if !has_dict {
            return with_rt_mut(|rt| {
                rt.raise_msg("AttributeError", "object has no attribute '__dict__'")
            });
        }
        return with_rt_mut(|rt| {
            let dict_pairs: Vec<(PyVal, PyVal)> = pairs
                .into_iter()
                .map(|(k, v)| (rt.make_str(k), v))
                .collect();
            rt.alloc(PyObject::Dict(dict_pairs))
        });
    }

    // 0. Check custom `__getattribute__` hook (guarded against re-entrant recursion!).
    let already_in_hook = with_thread(|ts| {
        ts.in_attr_hook
            .iter()
            .any(|(id, n)| *id == oid && n == "__getattribute__")
    });
    if !already_in_hook {
        let custom_ga = with_rt(|rt| rt.class_lookup(cls, "__getattribute__"));
        if let Some(ga_fn) = custom_ga {
            with_thread_mut(|ts| ts.in_attr_hook.push((oid, "__getattribute__".to_owned())));
            let name_v = with_rt_mut(|rt| rt.make_str(name));
            let res = ops::call_value(ga_fn, &[obj, name_v], &[]);
            with_thread_mut(|ts| {
                ts.in_attr_hook.pop();
            });
            return res;
        }
    }

    instance_getattribute_default(obj, oid, cls, name)
}

/// Default `object.__getattribute__` descriptor + instance dict + `__getattr__` lookup.
pub fn instance_getattribute_default(obj: PyVal, oid: ObjId, cls: PyVal, name: &str) -> PyVal {
    let cls_attr = with_rt(|rt| rt.class_lookup(cls, name));

    // 1. Data descriptor on class takes precedence over instance `__dict__`!
    if let Some(attr) = cls_attr
        && is_data_descriptor(attr)
    {
        return bind_descriptor_on_instance(attr, obj, cls);
    }

    // 2. Instance hidden-class shape slots (O(1) lookup!).
    let inst_attr = with_rt(|rt| {
        if let Some(PyObject::Instance(inst)) = rt.get(oid)
            && let Some(slot_idx) = rt.shapes.lookup(inst.shape_id, name)
        {
            return inst.slots.get(slot_idx).copied();
        }
        None
    });
    if let Some(v) = inst_attr {
        return v;
    }

    // 3. Non-data descriptor / method / plain class attribute.
    if let Some(attr) = cls_attr {
        return bind_descriptor_on_instance(attr, obj, cls);
    }

    // 4. Fallback `__getattr__(self, name)` hook!
    let custom_getattr = with_rt(|rt| rt.class_lookup(cls, "__getattr__"));
    if let Some(ga_fn) = custom_getattr {
        let name_v = with_rt_mut(|rt| rt.make_str(name));
        return ops::call_value(ga_fn, &[obj, name_v], &[]);
    }

    let cname = with_rt(|rt| {
        cls.as_obj()
            .and_then(|cid| match rt.get(cid) {
                Some(PyObject::Class(c)) => Some(c.name.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "object".to_owned())
    });
    with_rt_mut(|rt| {
        rt.raise_msg(
            "AttributeError",
            format!("'{cname}' object has no attribute '{name}'"),
        )
    })
}

/// Complete CPython `object.__setattr__` (with custom `__setattr__`, data descriptors, and `__slots__`).
pub fn instance_setattr(obj: PyVal, oid: ObjId, name: &str, val: PyVal) {
    let cls = with_rt(|rt| match rt.get(oid) {
        Some(PyObject::Instance(inst)) => Some(inst.class),
        _ => None,
    });
    let Some(cls) = cls else {
        return;
    };

    // 0. Check custom `__setattr__` hook (guarded against recursion!).
    let already_in_hook = with_thread(|ts| {
        ts.in_attr_hook
            .iter()
            .any(|(id, n)| *id == oid && n == "__setattr__")
    });
    if !already_in_hook {
        let custom_sa = with_rt(|rt| rt.class_lookup(cls, "__setattr__"));
        if let Some(sa_fn) = custom_sa {
            with_thread_mut(|ts| ts.in_attr_hook.push((oid, "__setattr__".to_owned())));
            let name_v = with_rt_mut(|rt| rt.make_str(name));
            let _ = ops::call_value(sa_fn, &[obj, name_v, val], &[]);
            with_thread_mut(|ts| {
                ts.in_attr_hook.pop();
            });
            return;
        }
    }

    // 1. Check data descriptor (`property.fset` or custom `__set__`).
    if let Some(cls_attr) = with_rt(|rt| rt.class_lookup(cls, name)) {
        enum SetAction {
            PropSet(Option<PyVal>),
            CustomSet(PyVal),
            ReadOnlyDesc,
            None,
        }
        let act = with_rt(|rt| {
            let Some(aid) = cls_attr.as_obj() else {
                return SetAction::None;
            };
            match rt.get(aid) {
                Some(PyObject::Property { fset, .. }) => SetAction::PropSet(*fset),
                Some(PyObject::Instance(dinst)) => {
                    if let Some(sfn) = rt.class_lookup(dinst.class, "__set__") {
                        SetAction::CustomSet(sfn)
                    } else if rt.class_lookup(dinst.class, "__delete__").is_some() {
                        SetAction::ReadOnlyDesc
                    } else {
                        SetAction::None
                    }
                }
                _ => SetAction::None,
            }
        });
        match act {
            SetAction::PropSet(Some(fset)) => {
                let _ = ops::call_value(fset, &[obj, val], &[]);
                return;
            }
            SetAction::PropSet(None) => {
                with_rt_mut(|rt| rt.raise_msg("AttributeError", "property has no setter"));
                return;
            }
            SetAction::CustomSet(sfn) => {
                let _ = ops::call_value(sfn, &[cls_attr, obj, val], &[]);
                return;
            }
            SetAction::ReadOnlyDesc => {
                with_rt_mut(|rt| rt.raise_msg("AttributeError", "attribute is read-only"));
                return;
            }
            SetAction::None => {}
        }
    }

    // 2. Enforce `__slots__` when `has_dict == false`.
    let slot_violation = with_rt(|rt| {
        if let Some(cid) = cls.as_obj()
            && let Some(PyObject::Class(c)) = rt.get(cid)
            && !c.has_dict
            && let Some(slots) = &c.slots
            && !slots.iter().any(|s| s == name)
        {
            return Some(c.name.clone());
        }
        None
    });
    if let Some(cname) = slot_violation {
        with_rt_mut(|rt| {
            rt.raise_msg(
                "AttributeError",
                format!("'{cname}' object has no attribute '{name}'"),
            );
        });
        return;
    }

    // 3. Store into instance hidden-class shape slots with balanced RC.
    let replaced = with_rt_mut(|rt| {
        let cur_shape = match rt.get(oid) {
            Some(PyObject::Instance(inst)) => inst.shape_id,
            _ => return None,
        };
        let (new_shape, slot_idx) = rt.shapes.transition(cur_shape, name);
        let mut old_val = None;
        if let Some(PyObject::Instance(inst)) = rt.get_mut(oid) {
            inst.shape_id = new_shape;
            if slot_idx < inst.slots.len() {
                old_val = Some(std::mem::replace(&mut inst.slots[slot_idx], val));
            } else {
                inst.slots.resize(slot_idx, PyVal::NONE);
                inst.slots.push(val);
            }
            rt.inc_ref_val(val);
        }
        old_val
    });
    if let Some(old) = replaced {
        dec_ref(old);
    }
}

/// Complete CPython `object.__delattr__` (with custom `__delattr__` and data descriptor `__delete__`).
pub fn instance_delattr(obj: PyVal, oid: ObjId, name: &str) {
    let cls = with_rt(|rt| match rt.get(oid) {
        Some(PyObject::Instance(inst)) => Some(inst.class),
        _ => None,
    });
    let Some(cls) = cls else {
        return;
    };

    let already_in_hook = with_thread(|ts| {
        ts.in_attr_hook
            .iter()
            .any(|(id, n)| *id == oid && n == "__delattr__")
    });
    if !already_in_hook {
        let custom_da = with_rt(|rt| rt.class_lookup(cls, "__delattr__"));
        if let Some(da_fn) = custom_da {
            with_thread_mut(|ts| ts.in_attr_hook.push((oid, "__delattr__".to_owned())));
            let name_v = with_rt_mut(|rt| rt.make_str(name));
            let _ = ops::call_value(da_fn, &[obj, name_v], &[]);
            with_thread_mut(|ts| {
                ts.in_attr_hook.pop();
            });
            return;
        }
    }

    if let Some(cls_attr) = with_rt(|rt| rt.class_lookup(cls, name)) {
        enum DelAction {
            PropDel(Option<PyVal>),
            CustomDel(PyVal),
            None,
        }
        let act = with_rt(|rt| {
            let Some(aid) = cls_attr.as_obj() else {
                return DelAction::None;
            };
            match rt.get(aid) {
                Some(PyObject::Property { fdel, .. }) => DelAction::PropDel(*fdel),
                Some(PyObject::Instance(dinst)) => rt
                    .class_lookup(dinst.class, "__delete__")
                    .map_or(DelAction::None, DelAction::CustomDel),
                _ => DelAction::None,
            }
        });
        match act {
            DelAction::PropDel(Some(fdel)) => {
                let _ = ops::call_value(fdel, &[obj], &[]);
                return;
            }
            DelAction::PropDel(None) => {
                with_rt_mut(|rt| rt.raise_msg("AttributeError", "property has no deleter"));
                return;
            }
            DelAction::CustomDel(dfn) => {
                let _ = ops::call_value(dfn, &[cls_attr, obj], &[]);
                return;
            }
            DelAction::None => {}
        }
    }

    let removed = with_rt_mut(|rt| {
        let cur_shape = match rt.get(oid) {
            Some(PyObject::Instance(inst)) => inst.shape_id,
            _ => {
                let _ = rt.raise_msg("AttributeError", format!("object has no attribute '{name}'"));
                return None;
            }
        };
        if let Some((new_shape, pos)) = rt.shapes.remove_attr(cur_shape, name)
            && let Some(PyObject::Instance(inst)) = rt.get_mut(oid)
            && pos < inst.slots.len()
        {
            inst.shape_id = new_shape;
            return Some(inst.slots.remove(pos));
        }
        let _ = rt.raise_msg("AttributeError", format!("object has no attribute '{name}'"));
        None
    });
    if let Some(old) = removed {
        dec_ref(old);
    }
}

/// Complete CPython `type.__getattribute__` for accessing attributes on a class object.
pub fn class_getattr(cls_val: PyVal, cid: ObjId, name: &str) -> PyVal {
    match name {
        "__name__" => {
            let n = with_rt(|rt| match rt.get(cid) {
                Some(PyObject::Class(c)) => c.name.clone(),
                _ => String::new(),
            });
            return with_rt_mut(|rt| rt.make_str(n));
        }
        "__qualname__" => {
            let qn = with_rt(|rt| match rt.get(cid) {
                Some(PyObject::Class(c)) => c.qualname.clone(),
                _ => String::new(),
            });
            return with_rt_mut(|rt| rt.make_str(qn));
        }
        "__doc__" => {
            let doc = with_rt(|rt| match rt.get(cid) {
                Some(PyObject::Class(c)) => c.doc.clone(),
                _ => None,
            });
            return match doc {
                Some(d) => with_rt_mut(|rt| rt.make_str(d)),
                None => PyVal::NONE,
            };
        }
        "__mro__" => {
            let mro = with_rt(|rt| rt.class_mro(cls_val));
            return with_rt_mut(|rt| rt.alloc(PyObject::Tuple(mro)));
        }
        "__bases__" => {
            let bases = with_rt(|rt| match rt.get(cid) {
                Some(PyObject::Class(c)) => c.bases.clone(),
                _ => Vec::new(),
            });
            return with_rt_mut(|rt| rt.alloc(PyObject::Tuple(bases)));
        }
        "__class__" => return with_rt(|rt| rt.type_of(cls_val)),
        "__dict__" => {
            let attrs = with_rt(|rt| match rt.get(cid) {
                Some(PyObject::Class(c)) => c.attrs.clone(),
                _ => Vec::new(),
            });
            return with_rt_mut(|rt| {
                let pairs: Vec<(PyVal, PyVal)> = attrs
                    .into_iter()
                    .map(|(k, v)| (rt.make_str(k), v))
                    .collect();
                rt.alloc(PyObject::Dict(pairs))
            });
        }
        _ => {}
    }

    // 1. Check metaclass for data descriptor FIRST.
    let meta = with_rt(|rt| rt.type_of(cls_val));
    let meta_attr = with_rt(|rt| rt.class_lookup(meta, name));
    if let Some(ma) = meta_attr
        && is_data_descriptor(ma)
    {
        return bind_descriptor_on_instance(ma, cls_val, meta);
    }

    // 2. Check class MRO.
    if let Some(attr) = with_rt(|rt| rt.class_lookup(cls_val, name)) {
        return bind_descriptor_on_class(attr, cls_val);
    }

    // 3. Check metaclass non-data descriptor / method (e.g. custom metaclass methods!).
    if let Some(ma) = meta_attr {
        return bind_descriptor_on_instance(ma, cls_val, meta);
    }

    let cname = with_rt(|rt| match rt.get(cid) {
        Some(PyObject::Class(c)) => c.name.clone(),
        _ => "type".to_owned(),
    });
    with_rt_mut(|rt| {
        rt.raise_msg(
            "AttributeError",
            format!("type object '{cname}' has no attribute '{name}'"),
        )
    })
}

/// Constructs a `super()` proxy (both 0-arg `super()` and 2-arg `super(type, obj_or_type)`).
pub fn make_super(args: &[PyVal]) -> PyVal {
    let (start_type, obj) = if args.is_empty() {
        // Zero-arg `super()`: inspect active thread call stack for nearest enclosing method frame!
        let found = with_thread(|ts| {
            for &(def_cls, first_arg) in ts.call_stack.iter().rev() {
                if let (Some(c), Some(a)) = (def_cls, first_arg) {
                    return Some((c, a));
                }
            }
            None
        });
        let Some((c, a)) = found else {
            return with_rt_mut(|rt| {
                rt.raise_msg("RuntimeError", "super(): no arguments and no active class method")
            });
        };
        (c, a)
    } else if args.len() >= 2 {
        (args[0], args[1])
    } else {
        return with_rt_mut(|rt| rt.raise_msg("TypeError", "super() expects 0 or 2 arguments"));
    };

    let obj_type = with_rt(|rt| {
        let is_cls = obj
            .as_obj()
            .is_some_and(|id| matches!(rt.get(id), Some(PyObject::Class(_))));
        if is_cls && rt.is_subclass(obj, start_type) {
            Some(obj)
        } else {
            let t = rt.type_of(obj);
            if rt.is_subclass(t, start_type) {
                Some(t)
            } else {
                None
            }
        }
    });

    let Some(obj_type) = obj_type else {
        return with_rt_mut(|rt| {
            rt.raise_msg(
                "TypeError",
                "super(type, obj): obj must be an instance or subtype of type",
            )
        });
    };

    with_rt_mut(|rt| {
        rt.alloc(PyObject::Super {
            start_type,
            obj,
            obj_type,
        })
    })
}

/// Resolves attribute lookup on a `super(start_type, obj)` proxy object!
pub fn super_getattr(start_type: PyVal, obj: PyVal, obj_type: PyVal, name: &str) -> PyVal {
    if name == "__self__" {
        return obj;
    }
    if name == "__self_class__" {
        return obj_type;
    }
    if name == "__thisclass__" {
        return start_type;
    }

    let attr = with_rt(|rt| rt.class_lookup_after(obj_type, start_type, name));
    let Some(attr) = attr else {
        return with_rt_mut(|rt| {
            rt.raise_msg(
                "AttributeError",
                format!("'super' object has no attribute '{name}'"),
            )
        });
    };

    // Class-bound `super(cls, subcls)` has `obj == obj_type`; instance-bound `super(cls, inst)`
    // (including a class that is an instance of its metaclass!) has `obj != obj_type`.
    if obj == obj_type {
        bind_descriptor_on_class(attr, obj)
    } else {
        bind_descriptor_on_instance(attr, obj, obj_type)
    }
}

/// Resolves `property` attributes (`.getter`, `.setter`, `.deleter`, `.fget`, `.fset`, `.fdel`, `.__doc__`).
pub fn property_getattr(prop_val: PyVal, pid: ObjId, name: &str) -> PyVal {
    match name {
        "getter" => with_rt_mut(|rt| {
            rt.alloc(PyObject::BuiltinMethod {
                receiver: prop_val,
                kind: BuiltinMethodKind::PropGetter,
            })
        }),
        "setter" => with_rt_mut(|rt| {
            rt.alloc(PyObject::BuiltinMethod {
                receiver: prop_val,
                kind: BuiltinMethodKind::PropSetter,
            })
        }),
        "deleter" => with_rt_mut(|rt| {
            rt.alloc(PyObject::BuiltinMethod {
                receiver: prop_val,
                kind: BuiltinMethodKind::PropDeleter,
            })
        }),
        "fget" => with_rt(|rt| match rt.get(pid) {
            Some(PyObject::Property { fget, .. }) => fget.unwrap_or(PyVal::NONE),
            _ => PyVal::NONE,
        }),
        "fset" => with_rt(|rt| match rt.get(pid) {
            Some(PyObject::Property { fset, .. }) => fset.unwrap_or(PyVal::NONE),
            _ => PyVal::NONE,
        }),
        "fdel" => with_rt(|rt| match rt.get(pid) {
            Some(PyObject::Property { fdel, .. }) => fdel.unwrap_or(PyVal::NONE),
            _ => PyVal::NONE,
        }),
        "__doc__" => with_rt(|rt| match rt.get(pid) {
            Some(PyObject::Property { doc, .. }) => doc.unwrap_or(PyVal::NONE),
            _ => PyVal::NONE,
        }),
        _ => with_rt_mut(|rt| {
            rt.raise_msg(
                "AttributeError",
                format!("'property' object has no attribute '{name}'"),
            )
        }),
    }
}

/// Allocates a new default instance of `cls` (implements `object.__new__(cls, *args, **kw)`).
pub fn object_new(cls: PyVal) -> PyVal {
    with_rt_mut(|rt| rt.alloc(PyObject::Instance(PyInstance::new(cls))))
}
