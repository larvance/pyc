//! Object attribute mutation, `class_getattr`, `super`, `property`, and `object.__new__`.

#[allow(unused_imports)]
use super::*;

/// Returns `true` iff `v` is the built-in `object.__setattr__` descriptor (not a user override).
#[inline]
pub fn is_builtin_object_setattr(v: PyVal) -> bool {
    v.as_obj()
        .and_then(|aid| {
            crate::arena::with_obj(aid, |o| {
                matches!(
                    o,
                    PyObject::BuiltinFn(crate::heap::BuiltinId::ObjectSetAttr)
                )
            })
        })
        .unwrap_or(false)
}

/// Built-in `object.__setattr__(obj, name, val)` — bypasses custom `__setattr__` hooks.
pub fn object_setattr(obj: PyVal, name: &str, val: PyVal) {
    let Some(oid) = obj.as_obj() else {
        crate::heap::raise_msg("AttributeError", "cannot set attribute on primitive object");
        return;
    };
    let cls = crate::arena::with_obj(oid, |o| match o {
        PyObject::Instance(inst) => Some(inst.class),
        _ => None,
    })
    .flatten();
    if let Some(cls) = cls {
        instance_setattr_default(obj, oid, cls, name, val);
    } else {
        ops::py_setattr(obj, name, val);
    }
}

/// Complete CPython attribute assignment (with custom `__setattr__`, data descriptors, and `__slots__`).
pub fn instance_setattr(obj: PyVal, oid: ObjId, name: &str, val: PyVal) {
    let cls = crate::arena::with_obj(oid, |o| match o {
        PyObject::Instance(inst) => Some(inst.class),
        _ => None,
    })
    .flatten();
    let Some(cls) = cls else {
        return;
    };

    // 0. Check custom `__setattr__` hook (guarded against recursion, ignoring `object.__setattr__`).
    let already_in_hook = with_thread(|ts| {
        ts.in_attr_hook
            .iter()
            .any(|(id, n)| *id == oid && n == "__setattr__")
    });
    if !already_in_hook {
        let custom_sa = crate::heap::class_lookup_arena(cls, "__setattr__");
        if let Some(sa_fn) = custom_sa
            && !is_builtin_object_setattr(sa_fn)
        {
            with_thread_mut(|ts| ts.in_attr_hook.push((oid, "__setattr__".to_owned())));
            let name_v = crate::heap::make_str(name);
            let _ = ops::call_value(sa_fn, &[obj, name_v, val], &[]);
            with_thread_mut(|ts| {
                ts.in_attr_hook.pop();
            });
            return;
        }
    }

    instance_setattr_default(obj, oid, cls, name, val);
}

pub(super) fn instance_setattr_default(obj: PyVal, oid: ObjId, cls: PyVal, name: &str, val: PyVal) {
    // 1. Check data descriptor (`property.fset` or custom `__set__`).
    if let Some(cls_attr) = crate::heap::class_lookup_arena(cls, name) {
        enum SetAction {
            PropSet(Option<PyVal>),
            CustomSet(PyVal),
            ReadOnlyDesc,
            None,
        }
        let act = (|| {
            let Some(aid) = cls_attr.as_obj() else {
                return SetAction::None;
            };
            enum Kind {
                Prop(Option<PyVal>),
                Inst(PyVal),
                Other,
            }
            let kind = crate::arena::with_obj(aid, |o| match o {
                PyObject::Property { fset, .. } => Kind::Prop(*fset),
                PyObject::Instance(dinst) => Kind::Inst(dinst.class),
                _ => Kind::Other,
            })
            .unwrap_or(Kind::Other);
            match kind {
                Kind::Prop(f) => SetAction::PropSet(f),
                Kind::Inst(dc) => {
                    if let Some(sfn) = crate::heap::class_lookup_arena(dc, "__set__") {
                        SetAction::CustomSet(sfn)
                    } else if crate::heap::class_lookup_arena(dc, "__delete__").is_some() {
                        SetAction::ReadOnlyDesc
                    } else {
                        SetAction::None
                    }
                }
                Kind::Other => SetAction::None,
            }
        })();
        match act {
            SetAction::PropSet(Some(fset)) => {
                let _ = ops::call_value(fset, &[obj, val], &[]);
                return;
            }
            SetAction::PropSet(None) => {
                crate::heap::raise_msg("AttributeError", "property has no setter");
                return;
            }
            SetAction::CustomSet(sfn) => {
                let _ = ops::call_value(sfn, &[cls_attr, obj, val], &[]);
                return;
            }
            SetAction::ReadOnlyDesc => {
                crate::heap::raise_msg("AttributeError", "attribute is read-only");
                return;
            }
            SetAction::None => {}
        }
    }

    // 2. Enforce `__slots__` when `has_dict == false`.
    let slot_violation = (|| {
        let cid = cls.as_obj()?;
        crate::arena::with_obj(cid, |o| {
            if let PyObject::Class(c) = o
                && !c.has_dict
                && let Some(slots) = &c.slots
                && !slots.iter().any(|s| s == name)
            {
                return Some(c.name.clone());
            }
            None
        })
        .flatten()
    })();
    if let Some(cname) = slot_violation {
        {
            crate::heap::raise_msg(
                "AttributeError",
                format!("'{cname}' object has no attribute '{name}'"),
            );
        };
        return;
    }

    // 3. Store into instance hidden-class shape slots with balanced RC.
    let replaced = crate::arena::with_obj_mut(oid, |o| {
        let PyObject::Instance(inst) = o else {
            return None;
        };
        let cur_shape = inst.shape_id;
        let (new_shape, slot_idx) =
            match crate::heap::with_shapes(|sh| sh.peek_transition(cur_shape, name)) {
                Some(t) => t,
                None => crate::heap::with_shapes_mut(|sh| sh.transition(cur_shape, name)),
            };
        let mut old_val = None;
        inst.shape_id = new_shape;
        if slot_idx < inst.slots.len() {
            old_val = Some(std::mem::replace(&mut inst.slots[slot_idx], val));
        } else {
            inst.slots.resize(slot_idx, PyVal::NONE);
            inst.slots.push(val);
        }
        crate::arena::inc_ref_val(val);
        old_val
    })
    .flatten();
    if let Some(old) = replaced {
        dec_ref(old);
    }
}

/// Complete CPython `object.__delattr__` (with custom `__delattr__` and data descriptor `__delete__`).
pub fn instance_delattr(obj: PyVal, oid: ObjId, name: &str) {
    let cls = crate::arena::with_obj(oid, |o| match o {
        PyObject::Instance(inst) => Some(inst.class),
        _ => None,
    })
    .flatten();
    let Some(cls) = cls else {
        return;
    };

    let already_in_hook = with_thread(|ts| {
        ts.in_attr_hook
            .iter()
            .any(|(id, n)| *id == oid && n == "__delattr__")
    });
    if !already_in_hook {
        let custom_da = crate::heap::class_lookup_arena(cls, "__delattr__");
        if let Some(da_fn) = custom_da {
            with_thread_mut(|ts| ts.in_attr_hook.push((oid, "__delattr__".to_owned())));
            let name_v = crate::heap::make_str(name);
            let _ = ops::call_value(da_fn, &[obj, name_v], &[]);
            with_thread_mut(|ts| {
                ts.in_attr_hook.pop();
            });
            return;
        }
    }

    if let Some(cls_attr) = crate::heap::class_lookup_arena(cls, name) {
        enum DelAction {
            PropDel(Option<PyVal>),
            CustomDel(PyVal),
            None,
        }
        let act = {
            enum Kind {
                Prop(Option<PyVal>),
                Inst(PyVal),
                Other,
            }
            match cls_attr.as_obj() {
                None => DelAction::None,
                Some(aid) => {
                    let kind = crate::arena::with_obj(aid, |o| match o {
                        PyObject::Property { fdel, .. } => Kind::Prop(*fdel),
                        PyObject::Instance(dinst) => Kind::Inst(dinst.class),
                        _ => Kind::Other,
                    })
                    .unwrap_or(Kind::Other);
                    match kind {
                        Kind::Prop(f) => DelAction::PropDel(f),
                        Kind::Inst(dc) => crate::heap::class_lookup_arena(dc, "__delete__")
                            .map_or(DelAction::None, DelAction::CustomDel),
                        Kind::Other => DelAction::None,
                    }
                }
            }
        };
        match act {
            DelAction::PropDel(Some(fdel)) => {
                let _ = ops::call_value(fdel, &[obj], &[]);
                return;
            }
            DelAction::PropDel(None) => {
                crate::heap::raise_msg("AttributeError", "property has no deleter");
                return;
            }
            DelAction::CustomDel(dfn) => {
                let _ = ops::call_value(dfn, &[cls_attr, obj], &[]);
                return;
            }
            DelAction::None => {}
        }
    }

    let removed = crate::arena::with_obj_mut(oid, |o| {
        let PyObject::Instance(inst) = o else {
            return None;
        };
        let cur_shape = inst.shape_id;
        if let Some((new_shape, pos)) =
            crate::heap::with_shapes_mut(|sh| sh.remove_attr(cur_shape, name))
            && pos < inst.slots.len()
        {
            inst.shape_id = new_shape;
            return Some(inst.slots.remove(pos));
        }
        None
    })
    .flatten();
    match removed {
        Some(old) => dec_ref(old),
        None => {
            crate::heap::raise_msg(
                "AttributeError",
                format!("object has no attribute '{name}'"),
            );
        }
    }
}

/// Complete CPython `type.__getattribute__` for accessing attributes on a class object.
pub fn class_getattr(cls_val: PyVal, cid: ObjId, name: &str) -> PyVal {
    match name {
        "__name__" => {
            let n = (crate::arena::with_obj(cid, |__o| match __o {
                PyObject::Class(c) => c.name.clone(),
                _ => String::new(),
            }))
            .unwrap_or(String::new());
            return crate::heap::make_str(n);
        }
        "__qualname__" => {
            let qn = (crate::arena::with_obj(cid, |__o| match __o {
                PyObject::Class(c) => c.qualname.clone(),
                _ => String::new(),
            }))
            .unwrap_or(String::new());
            return crate::heap::make_str(qn);
        }
        "__doc__" => {
            let doc = (crate::arena::with_obj(cid, |__o| match __o {
                PyObject::Class(c) => c.doc.clone(),
                _ => None,
            }))
            .flatten();
            return match doc {
                Some(d) => crate::heap::make_str(d),
                None => PyVal::NONE,
            };
        }
        "__mro__" => {
            let mro = crate::heap::class_mro_arena(cls_val);
            return crate::heap::alloc(PyObject::Tuple(mro));
        }
        "__bases__" => {
            let bases = (crate::arena::with_obj(cid, |__o| match __o {
                PyObject::Class(c) => c.bases.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            return crate::heap::alloc(PyObject::Tuple(bases));
        }
        "__class__" => return with_rt(|rt| rt.type_of(cls_val)),
        "__dict__" => {
            let attrs = (crate::arena::with_obj(cid, |__o| match __o {
                PyObject::Class(c) => c.attrs.to_vec(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            return crate::heap::make_str_dict(&attrs);
        }
        _ => {}
    }

    // 1. Check metaclass for data descriptor FIRST.
    let meta = with_rt(|rt| rt.type_of(cls_val));
    let meta_attr = crate::heap::class_lookup_arena(meta, name);
    if let Some(ma) = meta_attr
        && is_data_descriptor(ma)
    {
        return bind_descriptor_on_instance(ma, cls_val, meta);
    }

    // 2. Check class MRO.
    if let Some(attr) = crate::heap::class_lookup_arena(cls_val, name) {
        return bind_descriptor_on_class(attr, cls_val);
    }

    // 3. Check metaclass non-data descriptor / method (e.g. custom metaclass methods!).
    if let Some(ma) = meta_attr {
        return bind_descriptor_on_instance(ma, cls_val, meta);
    }

    let cname = (crate::arena::with_obj(cid, |__o| match __o {
        PyObject::Class(c) => c.name.clone(),
        _ => "type".to_owned(),
    }))
    .unwrap_or("type".to_owned());
    crate::heap::raise_msg(
        "AttributeError",
        format!("type object '{cname}' has no attribute '{name}'"),
    )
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
            return crate::heap::raise_msg(
                "RuntimeError",
                "super(): no arguments and no active class method",
            );
        };
        (c, a)
    } else if args.len() >= 2 {
        (args[0], args[1])
    } else {
        return crate::heap::raise_msg("TypeError", "super() expects 0 or 2 arguments");
    };

    let obj_type = with_rt(|rt| {
        let is_cls = obj.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
        });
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
        return crate::heap::raise_msg(
            "TypeError",
            "super(type, obj): obj must be an instance or subtype of type",
        );
    };

    crate::heap::alloc(PyObject::Super {
        start_type,
        obj,
        obj_type,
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

    let attr = crate::heap::class_lookup_after_arena(obj_type, start_type, name);
    let Some(attr) = attr else {
        return crate::heap::raise_msg(
            "AttributeError",
            format!("'super' object has no attribute '{name}'"),
        );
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
        "getter" => crate::heap::alloc(PyObject::BuiltinMethod {
            receiver: prop_val,
            kind: BuiltinMethodKind::PropGetter,
        }),
        "setter" => crate::heap::alloc(PyObject::BuiltinMethod {
            receiver: prop_val,
            kind: BuiltinMethodKind::PropSetter,
        }),
        "deleter" => crate::heap::alloc(PyObject::BuiltinMethod {
            receiver: prop_val,
            kind: BuiltinMethodKind::PropDeleter,
        }),
        "fget" => (crate::arena::with_obj(pid, |__o| match __o {
            PyObject::Property { fget, .. } => fget.unwrap_or(PyVal::NONE),
            _ => PyVal::NONE,
        }))
        .unwrap_or(PyVal::NONE),
        "fset" => (crate::arena::with_obj(pid, |__o| match __o {
            PyObject::Property { fset, .. } => fset.unwrap_or(PyVal::NONE),
            _ => PyVal::NONE,
        }))
        .unwrap_or(PyVal::NONE),
        "fdel" => (crate::arena::with_obj(pid, |__o| match __o {
            PyObject::Property { fdel, .. } => fdel.unwrap_or(PyVal::NONE),
            _ => PyVal::NONE,
        }))
        .unwrap_or(PyVal::NONE),
        "__doc__" => (crate::arena::with_obj(pid, |__o| match __o {
            PyObject::Property { doc, .. } => doc.unwrap_or(PyVal::NONE),
            _ => PyVal::NONE,
        }))
        .unwrap_or(PyVal::NONE),
        _ => crate::heap::raise_msg(
            "AttributeError",
            format!("'property' object has no attribute '{name}'"),
        ),
    }
}

/// Allocates a new default instance of `cls` (implements `object.__new__(cls, *args, **kw)`).
pub fn object_new(cls: PyVal) -> PyVal {
    crate::heap::alloc(PyObject::Instance(PyInstance::new(cls)))
}
