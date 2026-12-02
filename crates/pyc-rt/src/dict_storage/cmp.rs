//! Set-algebra binary operators and set-like rich comparison helpers.

#[allow(unused_imports)]
use super::*;

/// O(N) set equality (`s1 == s2`) using hash probing on `bid`.
pub fn set_eq(aid: ObjId, bid: ObjId) -> bool {
    if aid == bid {
        return true;
    }
    let (Some(la), Some(lb)) = (set_len_of(aid), set_len_of(bid)) else {
        return false;
    };
    if la != lb {
        return false;
    }
    for x in set_items_of(aid) {
        match set_contains(bid, x) {
            Ok(true) => {}
            _ => return false,
        }
    }
    true
}

/// O(N) subset check (`a <= b`) for two sets.
pub fn set_issubset(aid: ObjId, bid: ObjId) -> bool {
    if aid == bid {
        return true;
    }
    let (Some(la), Some(lb)) = (set_len_of(aid), set_len_of(bid)) else {
        return false;
    };
    if la > lb {
        return false;
    }
    for x in set_items_of(aid) {
        match set_contains(bid, x) {
            Ok(true) => {}
            _ => return false,
        }
    }
    true
}

/// O(N) disjointness check (`s.isdisjoint(iterable)`).
pub fn set_isdisjoint_iter(sid: ObjId, other: PyVal) -> bool {
    let items = ops::collect_iterable(other);
    if ops::has_exc() {
        return false;
    }
    for x in items {
        match set_contains(sid, x) {
            Ok(true) => return false,
            Ok(false) => {}
            Err(PyExc) => return false,
        }
    }
    true
}

/// O(N) set algebra (`|`, `&`, `-`, `^`) between two `PySet` objects.
pub fn set_binop(op: u8, aid: ObjId, bid: ObjId) -> PyVal {
    match op {
        ops::BINOP_BITOR => {
            let out = arena::with_obj(aid, |o| match o {
                PyObject::Set(a) => a.clone(),
                _ => PySet::new(),
            })
            .unwrap_or_default();
            let res = crate::heap::alloc(PyObject::Set(out));
            let b_items = set_items_of(bid);
            if let Some(rid) = res.as_obj() {
                for x in b_items {
                    if set_add(rid, x).is_err() {
                        return PyVal::NONE;
                    }
                }
            }
            res
        }
        ops::BINOP_BITAND => {
            let la = set_len_of(aid).unwrap_or(0);
            let lb = set_len_of(bid).unwrap_or(0);
            let (small_id, big_id) = if la <= lb { (aid, bid) } else { (bid, aid) };
            let small_items = set_items_of(small_id);
            let res = crate::heap::make_set_empty();
            if let Some(rid) = res.as_obj() {
                for x in small_items {
                    match set_contains(big_id, x) {
                        Ok(true) => {
                            if set_add(rid, x).is_err() {
                                return PyVal::NONE;
                            }
                        }
                        Ok(false) => {}
                        Err(PyExc) => return PyVal::NONE,
                    }
                }
            }
            res
        }
        ops::BINOP_SUB => {
            let a_items = set_items_of(aid);
            let res = crate::heap::make_set_empty();
            if let Some(rid) = res.as_obj() {
                for x in a_items {
                    match set_contains(bid, x) {
                        Ok(false) => {
                            if set_add(rid, x).is_err() {
                                return PyVal::NONE;
                            }
                        }
                        Ok(true) => {}
                        Err(PyExc) => return PyVal::NONE,
                    }
                }
            }
            res
        }
        ops::BINOP_BITXOR => {
            let a_items = set_items_of(aid);
            let b_items = set_items_of(bid);
            let res = crate::heap::make_set_empty();
            if let Some(rid) = res.as_obj() {
                for x in a_items {
                    match set_contains(bid, x) {
                        Ok(false) => {
                            if set_add(rid, x).is_err() {
                                return PyVal::NONE;
                            }
                        }
                        Ok(true) => {}
                        Err(PyExc) => return PyVal::NONE,
                    }
                }
                for y in b_items {
                    match set_contains(aid, y) {
                        Ok(false) => {
                            if set_add(rid, y).is_err() {
                                return PyVal::NONE;
                            }
                        }
                        Ok(true) => {}
                        Err(PyExc) => return PyVal::NONE,
                    }
                }
            }
            res
        }
        _ => PyVal::NONE,
    }
}

/// Checks membership (`needle in view`) on a live `PyObject::DictView`.
pub fn dict_view_contains(dict_id: ObjId, kind: DictViewKind, needle: PyVal) -> bool {
    match kind {
        DictViewKind::Keys => dict_get(dict_id, needle).ok().flatten().is_some(),
        DictViewKind::Values => {
            let vals = with_dict(dict_id, |d| d.values_vec());
            vals.into_iter().any(|v| ops::py_eq(needle, v))
        }
        DictViewKind::Items => {
            let kv = needle.as_obj().and_then(|nid| {
                arena::with_obj(nid, |o| match o {
                    PyObject::Tuple(elts) if elts.len() == 2 => Some((elts[0], elts[1])),
                    _ => None,
                })
                .flatten()
            });
            let Some((k, v)) = kv else {
                return false;
            };
            match dict_get(dict_id, k) {
                Ok(Some(found)) => ops::py_eq(found, v),
                Ok(None) | Err(PyExc) => false,
            }
        }
    }
}

/// Materializes a set-like `DictView` (`Keys` or `Items`) or `Set` or arbitrary iterable into a `PySet`.
pub fn materialize_as_set(val: PyVal) -> Option<ObjId> {
    enum Source {
        ExistingSet(ObjId),
        DictKeys(ObjId),
        DictItems(ObjId),
        Iterable,
    }
    let src = match val.as_obj() {
        None => Source::Iterable,
        Some(oid) => arena::with_obj(oid, |o| match o {
            PyObject::Set(_) => Source::ExistingSet(oid),
            PyObject::DictView {
                dict_id,
                kind: DictViewKind::Keys,
            } => Source::DictKeys(*dict_id),
            PyObject::DictView {
                dict_id,
                kind: DictViewKind::Items,
            } => Source::DictItems(*dict_id),
            _ => Source::Iterable,
        })
        .unwrap_or(Source::Iterable),
    };
    match src {
        Source::ExistingSet(sid) => Some(sid),
        Source::DictKeys(did) => {
            let keys = with_dict(did, |d| d.keys_vec());
            let s = alloc_set_from_items(keys);
            if ops::has_exc() { None } else { s.as_obj() }
        }
        Source::DictItems(did) => {
            let pairs = with_dict(did, |d| d.pairs_vec());
            let tups: Vec<PyVal> = pairs
                .into_iter()
                .map(|(k, v)| crate::heap::alloc(PyObject::Tuple(vec![k, v])))
                .collect();
            let s = alloc_set_from_items(tups);
            if ops::has_exc() { None } else { s.as_obj() }
        }
        Source::Iterable => {
            let items = ops::collect_iterable(val);
            if ops::has_exc() {
                return None;
            }
            let s = alloc_set_from_items(items);
            if ops::has_exc() { None } else { s.as_obj() }
        }
    }
}

/// Set-like equality between a `DictView` (`Keys` or `Items`) and another set or `DictView`.
pub fn set_like_eq(a: PyVal, b: PyVal) -> bool {
    let (Some(sa), Some(sb)) = (materialize_as_set(a), materialize_as_set(b)) else {
        ops::clear_exc();
        return false;
    };
    set_eq(sa, sb)
}

/// Set-like comparison (`<`, `<=`, `>`, `>=`) for sets and `DictView` (`Keys`/`Items`).
pub fn set_like_cmp(op: u8, a: PyVal, b: PyVal) -> Option<bool> {
    let sa = materialize_as_set(a)?;
    let sb = materialize_as_set(b)?;
    let la = set_len_of(sa).unwrap_or(0);
    let lb = set_len_of(sb).unwrap_or(0);
    Some(match op {
        ops::CMP_LTE => set_issubset(sa, sb),
        ops::CMP_LT => la < lb && set_issubset(sa, sb),
        ops::CMP_GTE => set_issubset(sb, sa),
        ops::CMP_GT => la > lb && set_issubset(sb, sa),
        _ => false,
    })
}
