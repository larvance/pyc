//! Phase 7 Complete Python Object Model:
//! - Exact C3 linearization MRO (`__mro__`, `mro()`)
//! - Metaclasses (`__prepare__`, `__new__`, `__init__`, `__call__`, `__init_subclass__`, `__set_name__`)
//! - Full Data & Non-Data Descriptor Protocol (`property`, `classmethod`, `staticmethod`, `__get__`/`__set__`/`__delete__`)
//! - Zero-arg & 2-arg `super()`
//! - `__slots__` enforcement and `__getattribute__` / `__getattr__` / `__setattr__` / `__delattr__`

mod attrs;

#[allow(unused_imports)]
use crate::fmt;
#[allow(unused_imports)]
use crate::heap::{
    BuiltinMethodKind, BuiltinType, PyClass, PyInstance, PyObject, dec_ref, with_rt, with_thread,
    with_thread_mut,
};
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::val::{ObjId, PyVal};

#[allow(unused_imports)]
use self::attrs::instance_setattr_default;
pub use self::attrs::{
    class_getattr, instance_delattr, instance_setattr, is_builtin_object_setattr, make_super,
    object_new, object_setattr, property_getattr, super_getattr,
};

/// Computes exact C3 linearization MRO for `cls` given its direct `bases`.
pub fn compute_c3_mro(cls: PyVal, bases: &[PyVal]) -> Result<Vec<PyVal>, String> {
    if bases.is_empty() {
        return Ok(vec![cls]);
    }
    let mut seqs: Vec<Vec<PyVal>> = Vec::with_capacity(bases.len() + 1);
    for &b in bases {
        seqs.push(crate::heap::class_mro_arena(b));
    }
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

fn has_foreign_base(bases: &[PyVal]) -> bool {
    bases.iter().any(|&b| {
        b.as_obj().is_some_and(|id| {
            crate::arena::with_obj(
                id,
                |o| matches!(o, PyObject::NativeObj { type_name, .. } if type_name == "ForeignPyObj"),
            )
            .unwrap_or(false)
        })
    })
}

/// Invokes `metaclass.__prepare__(name, bases, **extra_kw)` if defined, else returns `{}`.
pub fn prepare_class(name: &str, bases: &[PyVal], keywords: &[(String, PyVal)]) -> PyVal {
    if has_foreign_base(bases) {
        return crate::heap::make_dict_empty();
    }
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
        Err(msg) => return crate::heap::raise_msg("TypeError", msg),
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
        let name_v = crate::heap::make_str(name);
        let bases_tup = crate::heap::alloc(PyObject::Tuple(bases.to_vec()));
        // Bind `@classmethod` or plain function on metaclass!
        let callee = bind_descriptor_on_class(prep, meta);
        let ns = ops::call_value(callee, &[name_v, bases_tup], &extra_kw);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        return ns;
    }

    crate::heap::make_dict_empty()
}

/// Builds a class from a `class` statement (`MakeClass`), dispatching to custom metaclasses
/// when `metaclass != type`.
pub fn build_class(
    name: &str,
    bases: &[PyVal],
    namespace: PyVal,
    keywords: &[(String, PyVal)],
) -> PyVal {
    if has_foreign_base(bases)
        && let Some(sub) = crate::hooks::try_foreign_subclass(name, bases, namespace, keywords)
    {
        return sub;
    }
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
        Err(msg) => return crate::heap::raise_msg("TypeError", msg),
    };

    let type_cls = with_rt(|rt| {
        rt.type_classes
            .get(&BuiltinType::Type)
            .copied()
            .unwrap_or(PyVal::NONE)
    });

    if meta != type_cls {
        let name_v = crate::heap::make_str(name);
        let bases_tup = crate::heap::alloc(PyObject::Tuple(bases.to_vec()));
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
    let doc = attrs
        .iter()
        .find(|(k, _)| k == "__doc__")
        .and_then(|(_, v)| {
            if v.is_none() {
                None
            } else {
                Some(fmt::py_str(*v))
            }
        });

    // Extract own `__slots__` if present.
    let own_slots: Option<Vec<String>> =
        if let Some((_, slots_v)) = attrs.iter().find(|(k, _)| k == "__slots__") {
            let is_str = slots_v.as_obj().is_some_and(|id| {
                crate::arena::with_obj(id, |o| matches!(o, PyObject::Str(_))).unwrap_or(false)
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
            b.as_obj().is_some_and(|bid| {
                (crate::arena::with_obj(bid, |__o| match __o {
                    PyObject::Class(bc) => {
                        bc.builtin_type != Some(BuiltinType::Object) && bc.has_dict
                    }
                    _ => false,
                }))
                .unwrap_or(false)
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
                    && let Some(PyObject::Class(bc)) = &crate::arena::snap(bid)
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
    let cls_val = crate::heap::alloc(PyObject::Class(PyClass {
        name: name.to_owned(),
        qualname,
        doc,
        bases: bases.clone(),
        mro: Vec::new(),
        metaclass,
        slots: eff_slots,
        has_dict,
        attrs: crate::dict_storage::OrderedAttrMap::from_vec(attrs.clone()),
        builtin_type: None,
        is_exception,
    }));

    // Compute exact C3 MRO.
    let mro = match compute_c3_mro(cls_val, &bases) {
        Ok(m) => m,
        Err(msg) => return crate::heap::raise_msg("TypeError", msg),
    };

    // Populate `mro` and bind `defining_class = Some(cls_val)` on methods for zero-arg `super()`.
    for &m in &mro {
        if m != cls_val {
            crate::arena::inc_ref_val(m);
        }
    }
    if let Some(cid) = cls_val.as_obj() {
        let mro_c = mro.clone();
        let _ = crate::arena::with_obj_mut(cid, |o| {
            if let PyObject::Class(c) = o {
                c.mro = mro_c;
            }
        });
    }

    // Bind `defining_class` on every function (or wrapped function) defined in this class body.
    let mut func_ids_to_bind: Vec<ObjId> = Vec::new();
    for (_, v) in &attrs {
        if let Some(oid) = v.as_obj() {
            let _ = crate::arena::with_obj(oid, |o| match o {
                PyObject::Func(_) => func_ids_to_bind.push(oid),
                PyObject::ClassMethod(inner) | PyObject::StaticMethod(inner) => {
                    if let Some(fid) = inner.as_obj() {
                        func_ids_to_bind.push(fid);
                    }
                }
                PyObject::Property {
                    fget, fset, fdel, ..
                } => {
                    for opt in [fget, fset, fdel] {
                        if let Some(fv) = opt
                            && let Some(fid) = fv.as_obj()
                        {
                            func_ids_to_bind.push(fid);
                        }
                    }
                }
                _ => {}
            });
        }
    }
    crate::arena::immortalize_if_code(cls_val);
    for &fid in &func_ids_to_bind {
        crate::arena::mark_immortal(fid);
    }
    for (_, v) in &attrs {
        crate::arena::immortalize_if_code(*v);
    }
    for fid in func_ids_to_bind {
        let bound = crate::arena::with_obj_mut(fid, |o| {
            if let PyObject::Func(pf) = o
                && pf.defining_class.is_none()
            {
                pf.defining_class = Some(cls_val);
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
        if bound {
            crate::arena::inc_ref_val(cls_val);
        }
    }

    // PEP 487: Call descriptor `__set_name__(owner, name)` for every attribute with `__set_name__`.
    for (attr_name, attr_val) in &attrs {
        let set_name_fn = with_rt(|rt| {
            let aty = rt.type_of(*attr_val);
            rt.class_lookup(aty, "__set_name__")
        });
        if let Some(sn) = set_name_fn {
            let name_str = crate::heap::make_str(attr_name.clone());
            let _ = ops::call_value(sn, &[*attr_val, cls_val, name_str], &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
        }
    }

    // PEP 487: Call `__init_subclass__(cls, **extra_kw)` on first superclass defining it!
    let init_sub = crate::heap::class_lookup_after_arena(cls_val, cls_val, "__init_subclass__");
    if let Some(init_fn) = init_sub {
        // `__init_subclass__` is implicitly a classmethod in Python 3.6+!
        let fn_to_call = (|| {
            if let Some(id) = init_fn.as_obj()
                && let Some(PyObject::ClassMethod(inner)) = &crate::arena::snap(id)
            {
                return *inner;
            }
            init_fn
        })();
        let _ = ops::call_value(fn_to_call, &[cls_val], extra_kw);
        if ops::has_exc() {
            return PyVal::NONE;
        }
    } else if !extra_kw.is_empty() {
        return crate::heap::raise_msg(
            "TypeError",
            format!("{}.__init_subclass__() takes no keyword arguments", name),
        );
    }

    cls_val
}

fn extract_namespace_attrs(namespace: PyVal) -> Vec<(String, PyVal)> {
    let direct_dict = namespace.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::Dict(d) => Some(d.pairs_vec()),
            _ => None,
        }))
        .flatten()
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
    (|| {
        let Some(oid) = val.as_obj() else {
            return false;
        };
        match &crate::arena::snap(oid) {
            Some(PyObject::Property { .. }) => true,
            Some(PyObject::Instance(inst)) => {
                crate::heap::class_lookup_arena(inst.class, "__set__").is_some()
                    || crate::heap::class_lookup_arena(inst.class, "__delete__").is_some()
            }
            _ => false,
        }
    })()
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

    let action = (|| {
        let Some(aid) = attr.as_obj() else {
            return Action::Raw;
        };
        match &crate::arena::snap(aid) {
            Some(PyObject::Property { fget, .. }) => Action::PropertyGet(*fget),
            Some(PyObject::ClassMethod(f)) => Action::ClassMethod(*f),
            Some(PyObject::StaticMethod(f)) => Action::StaticMethod(*f),
            Some(PyObject::Func(_))
            | Some(PyObject::BuiltinFn(crate::heap::BuiltinId::TypeCall)) => Action::BindFunc(attr),
            Some(PyObject::Instance(desc_inst)) => {
                if let Some(get_fn) = crate::heap::class_lookup_arena(desc_inst.class, "__get__") {
                    Action::CustomGet(get_fn)
                } else {
                    Action::Raw
                }
            }
            _ => Action::Raw,
        }
    })();

    match action {
        Action::PropertyGet(Some(fget)) => ops::call_value(fget, &[inst], &[]),
        Action::PropertyGet(None) => {
            crate::heap::raise_msg("AttributeError", "property has no getter")
        }
        Action::ClassMethod(f) => crate::heap::alloc(PyObject::BoundMethod {
            receiver: owner,
            func: f,
        }),
        Action::StaticMethod(f) => f,
        Action::BindFunc(f) => crate::heap::alloc(PyObject::BoundMethod {
            receiver: inst,
            func: f,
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

    let action = (|| {
        let Some(aid) = attr.as_obj() else {
            return Action::Raw;
        };
        match &crate::arena::snap(aid) {
            Some(PyObject::ClassMethod(f)) => Action::ClassMethod(*f),
            Some(PyObject::StaticMethod(f)) => Action::StaticMethod(*f),
            Some(PyObject::Instance(desc_inst)) => {
                if let Some(get_fn) = crate::heap::class_lookup_arena(desc_inst.class, "__get__") {
                    Action::CustomGet(get_fn)
                } else {
                    Action::Raw
                }
            }
            _ => Action::Raw,
        }
    })();

    match action {
        Action::ClassMethod(f) => crate::heap::alloc(PyObject::BoundMethod {
            receiver: cls,
            func: f,
        }),
        Action::StaticMethod(f) => f,
        Action::CustomGet(get_fn) => ops::call_value(get_fn, &[attr, PyVal::NONE, cls], &[]),
        Action::Raw => attr,
    }
}

/// Complete CPython `object.__getattribute__` + `__getattr__` implementation for user instances.
pub fn instance_getattr(obj: PyVal, oid: ObjId, name: &str) -> PyVal {
    let cls = crate::arena::with_obj(oid, |o| match o {
        PyObject::Instance(inst) => Some(inst.class),
        _ => None,
    })
    .flatten();
    let Some(cls) = cls else {
        return crate::heap::raise_msg("AttributeError", format!("no attribute '{name}'"));
    };

    if name == "__class__" {
        return cls;
    }
    if name == "__dict__" {
        let has_dict = cls.as_obj().is_none_or(|cid| {
            crate::arena::with_obj(cid, |o| match o {
                PyObject::Class(c) => c.has_dict,
                _ => true,
            })
            .unwrap_or(true)
        });
        let pairs: Vec<(String, PyVal)> = crate::arena::with_obj(oid, |o| match o {
            PyObject::Instance(inst) => crate::heap::with_shapes(|sh| {
                sh.names(inst.shape_id)
                    .iter()
                    .zip(inst.slots.iter())
                    .map(|(k, &v)| (k.clone(), v))
                    .collect()
            }),
            _ => Vec::new(),
        })
        .unwrap_or_default();
        if !has_dict {
            return crate::heap::raise_msg("AttributeError", "object has no attribute '__dict__'");
        }
        return crate::heap::make_str_dict(&pairs);
    }

    // 0. Check custom `__getattribute__` hook (guarded against re-entrant recursion!).
    let already_in_hook = with_thread(|ts| {
        ts.in_attr_hook
            .iter()
            .any(|(id, n)| *id == oid && n == "__getattribute__")
    });
    if !already_in_hook {
        let custom_ga = crate::heap::class_lookup_arena(cls, "__getattribute__");
        if let Some(ga_fn) = custom_ga {
            with_thread_mut(|ts| ts.in_attr_hook.push((oid, "__getattribute__".to_owned())));
            let name_v = crate::heap::make_str(name);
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
    let cls_attr = crate::heap::class_lookup_arena(cls, name);

    // 1. Data descriptor on class takes precedence over instance `__dict__`!
    if let Some(attr) = cls_attr
        && is_data_descriptor(attr)
    {
        return bind_descriptor_on_instance(attr, obj, cls);
    }

    // 2. Instance hidden-class shape slots (O(1) lookup!).
    let inst_attr = crate::arena::with_obj(oid, |o| match o {
        PyObject::Instance(inst) => crate::heap::with_shapes(|sh| sh.lookup(inst.shape_id, name))
            .and_then(|slot_idx| inst.slots.get(slot_idx).copied()),
        _ => None,
    })
    .flatten();
    if let Some(v) = inst_attr {
        return v;
    }

    // 3. Non-data descriptor / method / plain class attribute.
    if let Some(attr) = cls_attr {
        return bind_descriptor_on_instance(attr, obj, cls);
    }

    // 4. Fallback `__getattr__(self, name)` hook!
    let custom_getattr = crate::heap::class_lookup_arena(cls, "__getattr__");
    if let Some(ga_fn) = custom_getattr {
        let name_v = crate::heap::make_str(name);
        return ops::call_value(ga_fn, &[obj, name_v], &[]);
    }

    let cname = cls
        .as_obj()
        .and_then(|cid| {
            crate::arena::with_obj(cid, |o| match o {
                PyObject::Class(c) => Some(c.name.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| "object".to_owned());
    crate::heap::raise_msg(
        "AttributeError",
        format!("'{cname}' object has no attribute '{name}'"),
    )
}
