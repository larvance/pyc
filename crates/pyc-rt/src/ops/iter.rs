//! `py_delitem`, dict/set/list mutations, `py_get_iter`, and `py_iter_next`.

#[allow(unused_imports)]
use super::*;

/// Subscript delete (`del obj[key]`).
pub fn py_delitem(obj: PyVal, key: PyVal) {
    let Some(oid) = obj.as_obj() else {
        crate::heap::raise_msg("TypeError", "object does not support item deletion");
        return;
    };
    match dict_storage::dict_remove_in(oid, key) {
        Err(dict_storage::FastPathErr::NotDict) => {}
        Ok(Some((ek, ev))) => {
            if ek.as_obj().is_some() {
                dec_ref(ek);
            }
            if ev.as_obj().is_some() {
                dec_ref(ev);
            }
            return;
        }
        Ok(None) => {
            let ks = fmt::py_repr(key);
            crate::heap::raise_msg("KeyError", ks);
            return;
        }
        Err(err) => {
            match dict_storage::dict_remove_finish(oid, key, Err(err)) {
                Ok(Some(ev)) => {
                    if ev.as_obj().is_some() {
                        dec_ref(ev);
                    }
                }
                Ok(None) => {
                    let ks = fmt::py_repr(key);
                    crate::heap::raise_msg("KeyError", ks);
                }
                Err(_) => {}
            }
            return;
        }
    }
    enum Kind {
        Inst(PyVal),
        Native(Option<PyVal>),
        List(usize),
        Other,
    }
    let kind = crate::arena::with_obj(oid, |o| match o {
        PyObject::Instance(inst) => Kind::Inst(inst.class),
        PyObject::NativeObj { attrs, .. } => Kind::Native(
            attrs
                .iter()
                .find(|(k, _)| k == "__delitem__")
                .map(|(_, m)| *m),
        ),
        PyObject::List(xs) => Kind::List(xs.len()),
        _ => Kind::Other,
    })
    .unwrap_or(Kind::Other);
    match kind {
        Kind::Inst(cls) => {
            if let Some(m) = crate::heap::class_lookup_arena(cls, "__delitem__") {
                let _ = call_value(m, &[obj, key], &[]);
            } else {
                crate::heap::raise_msg("TypeError", "object does not support item deletion");
            }
        }
        Kind::Native(Some(m)) => {
            let _ = call_value(m, &[key], &[]);
        }
        Kind::List(len) => {
            if let Some(mut i) = crate::heap::as_i64(key) {
                if i < 0 {
                    i += len as i64;
                }
                if i >= 0 && (i as usize) < len {
                    if let Some(old) = crate::heap::list_remove_at(oid, i as usize)
                        && old.as_obj().is_some()
                    {
                        dec_ref(old);
                    }
                    return;
                }
                crate::heap::raise_msg("IndexError", "list assignment index out of range");
            } else {
                crate::heap::raise_msg("TypeError", "list indices must be integers");
            }
        }
        Kind::Native(None) | Kind::Other => {
            crate::heap::raise_msg("TypeError", "object does not support item deletion");
        }
    }
}

/// Inserts or updates `(key, val)` in dict `dict` while preserving Python 3.7+ insertion order (O(1)).
pub fn py_dict_set(dict: PyVal, key: PyVal, val: PyVal) {
    let Some(did) = dict.as_obj() else {
        return;
    };
    let _ = dict_storage::dict_set(did, key, val);
}

/// Updates `dict` with all key-value pairs from `other` (mapping or iterable of `(k, v)` pairs).
pub fn py_dict_update(dict: PyVal, other: PyVal) {
    if let Some(mod_val) = crate::hooks::unwrap_module_dict(other) {
        let entries = mod_val
            .as_obj()
            .and_then(|id| {
                crate::arena::with_obj(id, |o| match o {
                    PyObject::Module { attrs, .. } => Some(attrs.to_vec()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        for (k, v) in entries {
            py_dict_set(dict, crate::heap::make_str(k), v);
            if has_exc() {
                return;
            }
        }
        return;
    }
    let pairs: Option<Vec<(PyVal, PyVal)>> = other.as_obj().and_then(|oid| {
        (crate::arena::with_obj(oid, |__o| match __o {
            PyObject::Dict(d) => Some(d.pairs_vec()),
            _ => None,
        }))
        .flatten()
    });
    if let Some(ps) = pairs {
        for (k, v) in ps {
            py_dict_set(dict, k, v);
            if has_exc() {
                return;
            }
        }
    } else {
        let items = collect_iterable(other);
        if has_exc() {
            return;
        }
        for p in items {
            let kv = collect_iterable(p);
            if has_exc() {
                return;
            }
            if kv.len() != 2 {
                {
                    crate::heap::raise_msg(
                        "ValueError",
                        format!(
                            "dictionary update sequence element has length {}; 2 is required",
                            kv.len()
                        ),
                    );
                };
                return;
            }
            py_dict_set(dict, kv[0], kv[1]);
            if has_exc() {
                return;
            }
        }
    }
}

/// Inserts `item` into set `set` if not already equal to an existing element (O(1)).
pub fn py_set_add(set: PyVal, item: PyVal) {
    let Some(sid) = set.as_obj() else {
        return;
    };
    let _ = dict_storage::set_add(sid, item);
}

/// Adds all items from iterable `other` into `set`.
pub fn py_set_update(set: PyVal, other: PyVal) {
    let items = collect_iterable(other);
    if has_exc() {
        return;
    }
    for item in items {
        py_set_add(set, item);
        if has_exc() {
            return;
        }
    }
}

/// Extends `list` with all items from iterable `other`.
pub fn py_list_extend(list: PyVal, other: PyVal) {
    let items = collect_iterable(other);
    if has_exc() {
        return;
    }
    let Some(lid) = list.as_obj() else {
        return;
    };
    for v in items {
        crate::heap::list_push(lid, v);
    }
}

/// Creates a Python iterator (`iter(obj)`).
pub fn py_get_iter(obj: PyVal) -> PyVal {
    // Check user instance or NativeObj `__iter__`.
    let custom = (|| {
        let id = obj.as_obj()?;
        match &crate::arena::snap(id) {
            Some(PyObject::Instance(inst)) => {
                crate::heap::class_lookup_arena(inst.class, "__iter__").map(|m| (m, false))
            }
            Some(PyObject::Class(c)) => {
                crate::heap::class_lookup_arena(c.metaclass, "__iter__").map(|m| (m, false))
            }
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__iter__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    })();
    if let Some((m, bound)) = custom {
        let res = if bound {
            call_value(m, &[], &[])
        } else {
            call_value(m, &[obj], &[])
        };
        if has_exc() {
            return PyVal::NONE;
        }
        let is_already_iter = res.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Iterator(_))).unwrap_or(false)
                || crate::arena::with_obj(
                    id,
                    |o| matches!(o, PyObject::Generator(g) if g.kind == PyGenKind::Generator),
                )
                .unwrap_or(false)
        });
        if is_already_iter {
            return res;
        }
        return crate::heap::alloc(PyObject::Iterator(PyIter::Custom(res)));
    }

    (|| {
        let Some(oid) = obj.as_obj() else {
            return crate::heap::raise_msg("TypeError", "object is not iterable");
        };
        enum IterPlan {
            SelfObj,
            ListRef(ObjId),
            DictIter(ObjId, DictViewKind, u64),
            SetIter(ObjId, u64),
            Tuple(Vec<PyVal>),
            Str(crate::str_storage::PyStr),
            Bytes(Vec<u8>),
            Range(i64, i64, i64),
            Err,
        }
        let plan = match &crate::arena::snap(oid) {
            Some(PyObject::Iterator(_)) => IterPlan::SelfObj,
            Some(PyObject::Generator(g)) if g.kind == PyGenKind::Generator => IterPlan::SelfObj,
            Some(PyObject::List(_)) => IterPlan::ListRef(oid),
            Some(PyObject::Tuple(xs)) => IterPlan::Tuple(xs.clone()),
            Some(PyObject::Dict(d)) => IterPlan::DictIter(oid, DictViewKind::Keys, d.size_version),
            Some(PyObject::DictView { dict_id, kind }) => {
                let did = *dict_id;
                let k = *kind;
                let sv = match &crate::arena::snap(did) {
                    Some(PyObject::Dict(d)) => d.size_version,
                    _ => 0,
                };
                IterPlan::DictIter(did, k, sv)
            }
            Some(PyObject::Set(s)) => IterPlan::SetIter(oid, s.size_version),
            Some(PyObject::Str(s)) => IterPlan::Str(s.clone()),
            Some(PyObject::Bytes(bs)) => IterPlan::Bytes(bs.clone()),
            Some(PyObject::Range { start, stop, step }) => IterPlan::Range(*start, *stop, *step),
            _ => IterPlan::Err,
        };
        match plan {
            IterPlan::SelfObj => obj,
            IterPlan::ListRef(list_id) => {
                crate::heap::alloc(PyObject::Iterator(PyIter::ListRef { list_id, pos: 0 }))
            }
            IterPlan::DictIter(dict_id, kind, expected_size_version) => {
                crate::heap::alloc(PyObject::Iterator(PyIter::DictIter {
                    dict_id,
                    next_idx: 0,
                    kind,
                    expected_size_version,
                    reverse: false,
                }))
            }
            IterPlan::SetIter(set_id, expected_size_version) => {
                crate::heap::alloc(PyObject::Iterator(PyIter::SetIter {
                    set_id,
                    next_idx: 0,
                    expected_size_version,
                }))
            }
            IterPlan::Tuple(items) => {
                crate::heap::alloc(PyObject::Iterator(PyIter::Seq { items, pos: 0 }))
            }
            IterPlan::Str(s) => {
                let items: Vec<PyVal> = match &s.buf {
                    crate::str_storage::StrBuf::Ascii(a) => {
                        a.bytes().map(crate::heap::ascii_char_val).collect()
                    }
                    crate::str_storage::StrBuf::Utf8 { data, .. } => data
                        .chars()
                        .map(|ch| {
                            if ch.is_ascii() {
                                crate::heap::ascii_char_val(ch as u8)
                            } else {
                                crate::heap::make_pystr(crate::str_storage::PyStr::from_char(ch))
                            }
                        })
                        .collect(),
                    crate::str_storage::StrBuf::Wtf8 { units, .. } => units
                        .iter()
                        .map(|&cp| {
                            if cp < 128 {
                                crate::heap::ascii_char_val(cp as u8)
                            } else {
                                crate::heap::make_pystr(crate::str_storage::PyStr::from_codepoint(
                                    cp,
                                ))
                            }
                        })
                        .collect(),
                };
                crate::heap::alloc(PyObject::Iterator(PyIter::Seq { items, pos: 0 }))
            }
            IterPlan::Bytes(bs) => {
                let items: Vec<PyVal> = bs
                    .into_iter()
                    .map(|b| crate::heap::make_int(i64::from(b)))
                    .collect();
                crate::heap::alloc(PyObject::Iterator(PyIter::Seq { items, pos: 0 }))
            }
            IterPlan::Range(start, stop, step) => {
                crate::heap::alloc(PyObject::Iterator(PyIter::Range {
                    cur: start,
                    stop,
                    step,
                }))
            }
            IterPlan::Err => crate::heap::raise_msg("TypeError", "object is not iterable"),
        }
    })()
}

/// Advances iterator `it`, returning the next item or `PyVal::STOP_ITER` on exhaustion.
pub fn py_iter_next(it: PyVal) -> PyVal {
    let Some(iid) = it.as_obj() else {
        return crate::heap::raise_msg("TypeError", "object is not an iterator");
    };

    enum NextStep {
        Ready(PyVal),
        Generator,
        Enumerate { inner: ObjId, count: i64 },
        Zip(Vec<ObjId>),
        Map { func: PyVal, inners: Vec<ObjId> },
        Filter { func: Option<PyVal>, inner: ObjId },
        Custom(PyVal),
    }

    // Phase 24 & 29: single zero-Arc critical section on the iterator object; DictIter/SetIter
    // and ListRef read their target container outside the iterator lock (zero nested locks!).
    enum NextStepRaw {
        Step(NextStep),
        ListAt(ObjId, usize),
        Int(i64),
        LiveDictSet(bool, ObjId, usize, DictViewKind, u64, bool),
        NotIter,
    }
    let raw = crate::arena::with_obj_mut_fast(iid, |o| match o {
        PyObject::Iterator(PyIter::ListRef { list_id, pos }) => {
            let lid = *list_id;
            let cur = *pos;
            *pos += 1;
            NextStepRaw::ListAt(lid, cur)
        }
        PyObject::Iterator(PyIter::Seq { items, pos }) => {
            if *pos < items.len() {
                let v = items[*pos];
                *pos += 1;
                NextStepRaw::Step(NextStep::Ready(v))
            } else {
                NextStepRaw::Step(NextStep::Ready(PyVal::STOP_ITER))
            }
        }
        PyObject::Iterator(PyIter::Range { cur, stop, step }) => {
            let c = *cur;
            let done = if *step > 0 { c >= *stop } else { c <= *stop };
            if done {
                NextStepRaw::Step(NextStep::Ready(PyVal::STOP_ITER))
            } else {
                *cur = c.saturating_add(*step);
                NextStepRaw::Int(c)
            }
        }
        PyObject::Generator(g) if g.kind == PyGenKind::Generator => {
            NextStepRaw::Step(NextStep::Generator)
        }
        PyObject::Iterator(PyIter::DictIter {
            dict_id,
            next_idx,
            kind,
            expected_size_version,
            reverse,
        }) => NextStepRaw::LiveDictSet(
            true,
            *dict_id,
            *next_idx,
            *kind,
            *expected_size_version,
            *reverse,
        ),
        PyObject::Iterator(PyIter::SetIter {
            set_id,
            next_idx,
            expected_size_version,
        }) => NextStepRaw::LiveDictSet(
            false,
            *set_id,
            *next_idx,
            DictViewKind::Keys,
            *expected_size_version,
            false,
        ),
        PyObject::Iterator(PyIter::Enumerate { inner, count }) => {
            let r = NextStep::Enumerate {
                inner: *inner,
                count: *count,
            };
            *count += 1;
            NextStepRaw::Step(r)
        }
        PyObject::Iterator(PyIter::Zip { inners }) => {
            NextStepRaw::Step(NextStep::Zip(inners.clone()))
        }
        PyObject::Iterator(PyIter::Map { func, inners }) => NextStepRaw::Step(NextStep::Map {
            func: *func,
            inners: inners.clone(),
        }),
        PyObject::Iterator(PyIter::Filter { func, inner }) => NextStepRaw::Step(NextStep::Filter {
            func: *func,
            inner: *inner,
        }),
        PyObject::Iterator(PyIter::Custom(obj)) => NextStepRaw::Step(NextStep::Custom(*obj)),
        PyObject::NativeObj { .. } | PyObject::Instance(_) => {
            NextStepRaw::Step(NextStep::Custom(it))
        }
        _ => NextStepRaw::NotIter,
    })
    .unwrap_or(NextStepRaw::NotIter);
    let step = match raw {
        NextStepRaw::ListAt(lid, cur) => {
            let item = crate::arena::with_obj_fast(lid, |o| match o {
                PyObject::List(l) => l.get_raw(cur),
                _ => None,
            })
            .flatten();
            return match item {
                Some(Ok(v)) => v,
                Some(Err(n)) => crate::heap::make_int(n),
                None => PyVal::STOP_ITER,
            };
        }
        NextStepRaw::Step(NextStep::Ready(v)) => return v,
        NextStepRaw::Step(s) => s,
        NextStepRaw::Int(c) => return crate::heap::make_int(c),
        NextStepRaw::LiveDictSet(is_dict, target_id, mut idx, kind, expected_sv, reverse) => {
            let set_next_idx = |new_idx: usize| {
                let _ = crate::arena::with_obj_mut_fast(iid, |o| match o {
                    PyObject::Iterator(PyIter::DictIter { next_idx, .. })
                    | PyObject::Iterator(PyIter::SetIter { next_idx, .. }) => *next_idx = new_idx,
                    _ => {}
                });
            };
            if is_dict {
                enum DictStep {
                    SizeChanged,
                    Item(PyVal, PyVal, usize),
                    Done(usize),
                }
                let res = crate::arena::with_obj_fast(target_id, |o| match o {
                    PyObject::Dict(d) => {
                        if d.size_version != expected_sv {
                            DictStep::SizeChanged
                        } else if !reverse {
                            let mut found = None;
                            while idx < d.entries.len() {
                                let e = &d.entries[idx];
                                idx += 1;
                                if let Some(k) = e.key {
                                    found = Some((k, e.val));
                                    break;
                                }
                            }
                            match found {
                                Some((k, v)) => DictStep::Item(k, v, idx),
                                None => DictStep::Done(idx),
                            }
                        } else {
                            let mut found = None;
                            while idx > 0 {
                                idx -= 1;
                                if let Some(e) = d.entries.get(idx)
                                    && let Some(k) = e.key
                                {
                                    found = Some((k, e.val));
                                    break;
                                }
                            }
                            match found {
                                Some((k, v)) => DictStep::Item(k, v, idx),
                                None => DictStep::Done(idx),
                            }
                        }
                    }
                    _ => DictStep::Done(idx),
                })
                .unwrap_or(DictStep::Done(idx));
                return match res {
                    DictStep::SizeChanged => crate::heap::raise_msg(
                        "RuntimeError",
                        "dictionary changed size during iteration",
                    ),
                    DictStep::Done(new_idx) => {
                        set_next_idx(new_idx);
                        PyVal::STOP_ITER
                    }
                    DictStep::Item(k, v, new_idx) => {
                        set_next_idx(new_idx);
                        match kind {
                            DictViewKind::Keys => k,
                            DictViewKind::Values => v,
                            DictViewKind::Items => crate::heap::alloc(PyObject::Tuple(vec![k, v])),
                        }
                    }
                };
            }
            enum SetStep {
                SizeChanged,
                Item(PyVal, usize),
                Done(usize),
            }
            let res = crate::arena::with_obj_fast(target_id, |o| match o {
                PyObject::Set(s) => {
                    if s.size_version != expected_sv {
                        SetStep::SizeChanged
                    } else {
                        let mut found = None;
                        while idx < s.entries.len() {
                            let e = &s.entries[idx];
                            idx += 1;
                            if let Some(k) = e.key {
                                found = Some(k);
                                break;
                            }
                        }
                        match found {
                            Some(k) => SetStep::Item(k, idx),
                            None => SetStep::Done(idx),
                        }
                    }
                }
                _ => SetStep::Done(idx),
            })
            .unwrap_or(SetStep::Done(idx));
            return match res {
                SetStep::SizeChanged => {
                    crate::heap::raise_msg("RuntimeError", "Set changed size during iteration")
                }
                SetStep::Done(new_idx) => {
                    set_next_idx(new_idx);
                    PyVal::STOP_ITER
                }
                SetStep::Item(k, new_idx) => {
                    set_next_idx(new_idx);
                    k
                }
            };
        }
        NextStepRaw::NotIter => {
            return crate::heap::raise_msg("TypeError", "object is not an iterator");
        }
    };

    match step {
        NextStep::Ready(v) => v,
        NextStep::Generator => coro::gen_next_for_iter(it),
        NextStep::Enumerate { inner, count } => {
            let v = py_iter_next(PyVal::from_obj(inner));
            if has_exc() || v.is_stop_iter() {
                return v;
            }
            {
                let idx = crate::heap::make_int(count);
                crate::heap::alloc(PyObject::Tuple(vec![idx, v]))
            }
        }
        NextStep::Zip(inners) => {
            if inners.is_empty() {
                return PyVal::STOP_ITER;
            }
            let mut vals = Vec::with_capacity(inners.len());
            for inner in inners {
                let v = py_iter_next(PyVal::from_obj(inner));
                if has_exc() || v.is_stop_iter() {
                    return v;
                }
                vals.push(v);
            }
            crate::heap::alloc(PyObject::Tuple(vals))
        }
        NextStep::Map { func, inners } => {
            if inners.is_empty() {
                return PyVal::STOP_ITER;
            }
            let mut args = Vec::with_capacity(inners.len());
            for inner in inners {
                let v = py_iter_next(PyVal::from_obj(inner));
                if has_exc() || v.is_stop_iter() {
                    return v;
                }
                args.push(v);
            }
            call_value(func, &args, &[])
        }
        NextStep::Filter { func, inner } => loop {
            let v = py_iter_next(PyVal::from_obj(inner));
            if has_exc() || v.is_stop_iter() {
                return v;
            }
            let keep = match func {
                Some(f) => {
                    let r = call_value(f, &[v], &[]);
                    if has_exc() {
                        return PyVal::NONE;
                    }
                    py_truthy(r)
                }
                None => py_truthy(v),
            };
            if keep {
                return v;
            }
        },
        NextStep::Custom(obj) => {
            let next_m = obj.as_obj().and_then(|oid| match &crate::arena::snap(oid) {
                Some(PyObject::Instance(inst)) => {
                    crate::heap::class_lookup_arena(inst.class, "__next__").map(|m| (m, false))
                }
                Some(PyObject::NativeObj { attrs, .. }) => attrs
                    .iter()
                    .find(|(k, _)| k == "__next__")
                    .map(|(_, m)| (*m, true)),
                _ => None,
            });
            let Some((m, bound)) = next_m else {
                return crate::heap::raise_msg("TypeError", "object is not an iterator");
            };
            let v = if bound {
                call_value(m, &[], &[])
            } else {
                call_value(m, &[obj], &[])
            };
            if has_exc() {
                let exc = get_exc();
                let stop_cls = with_rt(|rt| rt.exc_classes.get("StopIteration").copied());
                if let Some(sc) = stop_cls
                    && exc_matches(exc, sc)
                {
                    let stop_val = exc
                        .as_obj()
                        .and_then(|eid| {
                            (crate::arena::with_obj(eid, |__o| match __o {
                                PyObject::Exception(e) => e.args.first().copied(),
                                _ => None,
                            }))
                            .flatten()
                        })
                        .unwrap_or(PyVal::NONE);
                    coro::set_last_stop_value(stop_val);
                    clear_exc();
                    return PyVal::STOP_ITER;
                }
                return PyVal::NONE;
            }
            v
        }
    }
}
