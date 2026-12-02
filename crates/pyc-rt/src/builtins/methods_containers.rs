//! Built-in `list`, `tuple`, `dict`, and `set` methods.

use super::call_core::sort_py_items;
#[allow(unused_imports)]
use super::*;
use crate::val::ObjId;

pub(super) fn call_container_method(
    recv: PyVal,
    rid: ObjId,
    kind: BuiltinMethodKind,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> PyVal {
    match kind {
        // ---------------- list methods ----------------
        BuiltinMethodKind::ListAppend => {
            if let Some(&v) = args.first() {
                {
                    crate::heap::list_push(rid, v);
                };
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListExtend => {
            if let Some(&other) = args.first() {
                ops::py_list_extend(recv, other);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListPop => {
            let idx_arg = args.first().and_then(|&v| crate::heap::as_i64(v));
            let popped = (|| {
                let len = match &crate::arena::snap(rid) {
                    Some(PyObject::List(xs)) => xs.len(),
                    _ => return None,
                };
                if len == 0 {
                    let _ = crate::heap::raise_msg("IndexError", "pop from empty list");
                    return None;
                }
                let mut i = idx_arg.unwrap_or(len as i64 - 1);
                if i < 0 {
                    i += len as i64;
                }
                if i >= 0 && (i as usize) < len {
                    crate::heap::list_remove_at(rid, i as usize)
                } else {
                    let _ = crate::heap::raise_msg("IndexError", "pop index out of range");
                    None
                }
            })();
            if let Some(val) = popped {
                if let Some(id) = val.as_obj()
                    && has_active_temp_frame()
                {
                    push_temp_root(id);
                }
                val
            } else {
                PyVal::NONE
            }
        }
        BuiltinMethodKind::ListInsert => {
            if args.len() >= 2 {
                let idx = crate::heap::as_i64(args[0]).unwrap_or(0);
                let val = args[1];
                let inserted = crate::arena::with_obj_mut(rid, |o| {
                    let PyObject::List(pl) = o else {
                        return false;
                    };
                    if !matches!(pl.storage, crate::list_storage::ListStorage::Dyn(_)) {
                        let vals = match pl.try_to_vals_inline() {
                            Ok(v) => v,
                            Err(raw) => raw.into_iter().map(crate::heap::make_int).collect(),
                        };
                        pl.storage = crate::list_storage::ListStorage::Dyn(vals);
                    }
                    if let crate::list_storage::ListStorage::Dyn(xs) = &mut pl.storage {
                        let len = xs.len() as i64;
                        let pos = if idx < 0 {
                            (len + idx).max(0) as usize
                        } else {
                            (idx as usize).min(xs.len())
                        };
                        xs.insert(pos, val);
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
                if inserted {
                    crate::arena::inc_ref_val(val);
                }
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListRemove => {
            if let Some(&target) = args.first() {
                let xs = crate::heap::list_to_vals(rid).unwrap_or_default();
                if let Some(pos) = xs.iter().position(|&x| ops::py_eq(x, target)) {
                    let removed = crate::heap::list_remove_at(rid, pos);
                    if let Some(old) = removed {
                        dec_ref(old);
                    }
                } else {
                    return crate::heap::raise_msg("ValueError", "list.remove(x): x not in list");
                }
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListReverse => {
            let _ = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::List(xs) = o {
                    xs.reverse();
                }
            });
            PyVal::NONE
        }
        BuiltinMethodKind::ListSort => {
            let key_fn = kw.iter().find(|(k, _)| k == "key").map(|(_, v)| *v);
            let reverse = kw
                .iter()
                .find(|(k, _)| k == "reverse")
                .is_some_and(|(_, v)| ops::py_truthy(*v));
            let xs = crate::heap::list_to_vals(rid).unwrap_or_default();
            let sorted = sort_py_items(xs, key_fn, reverse);
            if !ops::has_exc() {
                let _ = crate::arena::with_obj_mut(rid, |o| {
                    if let PyObject::List(list) = o {
                        *list = crate::list_storage::PyList::from_vals(sorted);
                    }
                });
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListCopy => {
            let cloned = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::List(xs) => xs.clone(),
                _ => crate::list_storage::PyList::new(),
            }))
            .unwrap_or(crate::list_storage::PyList::new());
            crate::heap::alloc_pylist(cloned)
        }
        BuiltinMethodKind::ListClear => {
            let old_ids: Vec<_> = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::List(pl) = o {
                    let ids = match &mut pl.storage {
                        crate::list_storage::ListStorage::Dyn(xs) => {
                            xs.drain(..).filter_map(PyVal::as_obj).collect()
                        }
                        _ => Vec::new(),
                    };
                    pl.clear();
                    ids
                } else {
                    Vec::new()
                }
            })
            .unwrap_or_default();
            if !old_ids.is_empty() {
                dec_ref_many(old_ids);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListIndex | BuiltinMethodKind::TupleIndex => {
            let Some(&target) = args.first() else {
                return crate::heap::raise_msg("TypeError", "index() requires 1 arg");
            };
            let xs = if crate::arena::with_obj(rid, |o| matches!(o, PyObject::List(_)))
                .unwrap_or(false)
            {
                crate::heap::list_to_vals(rid).unwrap_or_default()
            } else if let Some(PyObject::Tuple(t)) = &crate::arena::snap(rid) {
                t.clone()
            } else {
                Vec::new()
            };
            if let Some(pos) = xs.iter().position(|&x| ops::py_eq(x, target)) {
                crate::heap::make_int(pos as i64)
            } else {
                crate::heap::raise_msg("ValueError", "value not in sequence")
            }
        }
        BuiltinMethodKind::ListCount | BuiltinMethodKind::TupleCount => {
            let Some(&target) = args.first() else {
                return crate::heap::make_int(0);
            };
            let xs = if crate::arena::with_obj(rid, |o| matches!(o, PyObject::List(_)))
                .unwrap_or(false)
            {
                crate::heap::list_to_vals(rid).unwrap_or_default()
            } else if let Some(PyObject::Tuple(t)) = &crate::arena::snap(rid) {
                t.clone()
            } else {
                Vec::new()
            };
            let c = xs.iter().filter(|&&x| ops::py_eq(x, target)).count() as i64;
            crate::heap::make_int(c)
        }

        // ---------------- dict methods ----------------
        BuiltinMethodKind::DictGet => {
            let Some(&key) = args.first() else {
                return crate::heap::raise_msg("TypeError", "get expected at least 1 argument");
            };
            let default = args.get(1).copied().unwrap_or(PyVal::NONE);
            match dict_storage::dict_get(rid, key) {
                Ok(Some(v)) => v,
                Ok(None) => default,
                Err(_) => PyVal::NONE,
            }
        }
        BuiltinMethodKind::DictKeys => crate::heap::alloc(PyObject::DictView {
            dict_id: rid,
            kind: DictViewKind::Keys,
        }),
        BuiltinMethodKind::DictValues => crate::heap::alloc(PyObject::DictView {
            dict_id: rid,
            kind: DictViewKind::Values,
        }),
        BuiltinMethodKind::DictItems => crate::heap::alloc(PyObject::DictView {
            dict_id: rid,
            kind: DictViewKind::Items,
        }),
        BuiltinMethodKind::DictPop => {
            let Some(&key) = args.first() else {
                return crate::heap::raise_msg("TypeError", "pop expected at least 1 arg");
            };
            match dict_storage::dict_remove(rid, key) {
                Ok(Some(rv)) => {
                    if let Some(id) = rv.as_obj()
                        && has_active_temp_frame()
                    {
                        push_temp_root(id);
                    }
                    rv
                }
                Ok(None) => {
                    if let Some(&def) = args.get(1) {
                        def
                    } else {
                        let ks = fmt::py_repr(key);
                        crate::heap::raise_msg("KeyError", ks)
                    }
                }
                Err(_) => PyVal::NONE,
            }
        }
        BuiltinMethodKind::DictPopItem => {
            let kv = crate::arena::with_obj_mut(rid, |o| match o {
                PyObject::Dict(d) => d.popitem(),
                _ => None,
            })
            .flatten();
            let popped = if let Some((k, v)) = kv {
                let tup = crate::heap::alloc(PyObject::Tuple(vec![k, v]));
                Some((tup, k, v))
            } else {
                crate::heap::raise_msg("KeyError", "popitem(): dictionary is empty");
                None
            };
            if let Some((tup, k, v)) = popped {
                // `rt.alloc(Tuple)` incremented refs for `k` and `v`; release the dict's transferred refs.
                dec_ref(k);
                dec_ref(v);
                tup
            } else {
                PyVal::NONE
            }
        }
        BuiltinMethodKind::DictUpdate => {
            if let Some(&other) = args.first() {
                ops::py_dict_update(recv, other);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            for (k, v) in kw {
                let ks = crate::heap::make_str(k.clone());
                ops::py_dict_set(recv, ks, *v);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::DictSetDefault => {
            let Some(&key) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "setdefault expected at least 1 argument",
                );
            };
            let default = args.get(1).copied().unwrap_or(PyVal::NONE);
            match dict_storage::dict_get(rid, key) {
                Ok(Some(v)) => v,
                Ok(None) => {
                    if dict_storage::dict_set(rid, key, default).is_err() {
                        PyVal::NONE
                    } else {
                        default
                    }
                }
                Err(_) => PyVal::NONE,
            }
        }
        BuiltinMethodKind::DictCopy => {
            let copied = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Dict(d) => d.clone(),
                _ => PyDict::new(),
            }))
            .unwrap_or(PyDict::new());
            crate::heap::alloc(PyObject::Dict(copied))
        }
        BuiltinMethodKind::DictClear => {
            let old_ids: Vec<_> = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::Dict(d) = o {
                    d.clear()
                        .into_iter()
                        .flat_map(|(k, v)| [k.as_obj(), v.as_obj()])
                        .flatten()
                        .collect()
                } else {
                    Vec::new()
                }
            })
            .unwrap_or_default();
            if !old_ids.is_empty() {
                dec_ref_many(old_ids);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::DictViewIsDisjoint => {
            let Some(&other) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "isdisjoint() takes exactly one argument",
                );
            };
            let Some(sid) = dict_storage::materialize_as_set(recv) else {
                return PyVal::NONE;
            };
            PyVal::from_bool(dict_storage::set_isdisjoint_iter(sid, other))
        }

        // ---------------- set methods ----------------
        BuiltinMethodKind::SetAdd => {
            if let Some(&v) = args.first() {
                ops::py_set_add(recv, v);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::SetRemove | BuiltinMethodKind::SetDiscard => {
            if let Some(&target) = args.first() {
                match dict_storage::set_remove(rid, target) {
                    Ok(true) => {}
                    Ok(false) => {
                        if kind == BuiltinMethodKind::SetRemove {
                            let ks = fmt::py_repr(target);
                            return crate::heap::raise_msg("KeyError", ks);
                        }
                    }
                    Err(_) => {}
                }
            }
            PyVal::NONE
        }
        BuiltinMethodKind::SetPop => {
            let popped = crate::arena::with_obj_mut(rid, |o| match o {
                PyObject::Set(s) => s.pop(),
                _ => None,
            })
            .flatten();
            if popped.is_none() {
                crate::heap::raise_msg("KeyError", "pop from an empty set");
            }
            if let Some(v) = popped {
                if let Some(id) = v.as_obj()
                    && has_active_temp_frame()
                {
                    push_temp_root(id);
                }
                v
            } else {
                PyVal::NONE
            }
        }
        BuiltinMethodKind::SetUpdate => {
            for &a in args {
                ops::py_set_update(recv, a);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            PyVal::NONE
        }
        BuiltinMethodKind::SetUnion => {
            let base = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Set(s) => s.clone(),
                _ => PySet::new(),
            }))
            .unwrap_or(PySet::new());
            let out = crate::heap::alloc(PyObject::Set(base));
            for &a in args {
                ops::py_set_update(out, a);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            out
        }
        BuiltinMethodKind::SetIntersection => {
            let mut cur_id = rid;
            let mut cur_val = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Set(s) => Some(s.clone()),
                _ => None,
            }))
            .flatten()
            .map(|s| crate::heap::alloc(PyObject::Set(s)))
            .unwrap_or_else(crate::heap::make_set_empty);
            if let Some(id) = cur_val.as_obj() {
                cur_id = id;
            }
            for &a in args {
                let Some(oid) = dict_storage::materialize_as_set(a) else {
                    return PyVal::NONE;
                };
                cur_val = dict_storage::set_binop(ops::BINOP_BITAND, cur_id, oid);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(id) = cur_val.as_obj() {
                    cur_id = id;
                }
            }
            cur_val
        }
        BuiltinMethodKind::SetDifference => {
            let mut cur_id = rid;
            let mut cur_val = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Set(s) => Some(s.clone()),
                _ => None,
            }))
            .flatten()
            .map(|s| crate::heap::alloc(PyObject::Set(s)))
            .unwrap_or_else(crate::heap::make_set_empty);
            if let Some(id) = cur_val.as_obj() {
                cur_id = id;
            }
            for &a in args {
                let Some(oid) = dict_storage::materialize_as_set(a) else {
                    return PyVal::NONE;
                };
                cur_val = dict_storage::set_binop(ops::BINOP_SUB, cur_id, oid);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(id) = cur_val.as_obj() {
                    cur_id = id;
                }
            }
            cur_val
        }
        BuiltinMethodKind::SetSymmetricDifference => {
            let Some(&a) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "symmetric_difference() takes exactly one argument",
                );
            };
            let Some(oid) = dict_storage::materialize_as_set(a) else {
                return PyVal::NONE;
            };
            dict_storage::set_binop(ops::BINOP_BITXOR, rid, oid)
        }
        BuiltinMethodKind::SetIsSubset => {
            let Some(&a) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "issubset() takes exactly one argument",
                );
            };
            let Some(oid) = dict_storage::materialize_as_set(a) else {
                return PyVal::NONE;
            };
            PyVal::from_bool(dict_storage::set_issubset(rid, oid))
        }
        BuiltinMethodKind::SetIsSuperset => {
            let Some(&a) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "issuperset() takes exactly one argument",
                );
            };
            let Some(oid) = dict_storage::materialize_as_set(a) else {
                return PyVal::NONE;
            };
            PyVal::from_bool(dict_storage::set_issubset(oid, rid))
        }
        BuiltinMethodKind::SetIsDisjoint => {
            let Some(&a) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "isdisjoint() takes exactly one argument",
                );
            };
            PyVal::from_bool(dict_storage::set_isdisjoint_iter(rid, a))
        }
        BuiltinMethodKind::SetCopy => {
            let copied = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Set(s) => s.clone(),
                _ => PySet::new(),
            }))
            .unwrap_or(PySet::new());
            crate::heap::alloc(PyObject::Set(copied))
        }
        BuiltinMethodKind::SetClear => {
            let old_ids: Vec<_> = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::Set(s) = o {
                    s.clear().into_iter().filter_map(PyVal::as_obj).collect()
                } else {
                    Vec::new()
                }
            })
            .unwrap_or_default();
            if !old_ids.is_empty() {
                dec_ref_many(old_ids);
            }
            PyVal::NONE
        }
        _ => PyVal::NONE,
    }
}
