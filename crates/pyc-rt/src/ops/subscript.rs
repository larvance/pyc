//! Slice index resolution, `py_getitem`, and `py_setitem`.

#[allow(unused_imports)]
use super::*;

/// Adjusts Python slice `(start, stop, step)` against sequence length `len` matching CPython exactly.
/// Resolves Python `a[start:stop]` (`step == 1`) slice bounds in O(1) without index allocation.
#[inline]
pub fn resolve_unit_slice_bounds(
    len: usize,
    start: Option<i64>,
    stop: Option<i64>,
) -> (usize, usize) {
    let ilen = len as i64;
    let s = match start {
        Some(mut v) => {
            if v < 0 {
                v += ilen;
            }
            v.clamp(0, ilen) as usize
        }
        None => 0,
    };
    let e = match stop {
        Some(mut v) => {
            if v < 0 {
                v += ilen;
            }
            v.clamp(0, ilen) as usize
        }
        None => len,
    };
    if s >= e { (s, s) } else { (s, e) }
}

pub fn compute_slice_indices(
    len: usize,
    start: Option<i64>,
    stop: Option<i64>,
    step: Option<i64>,
) -> Result<Vec<usize>, &'static str> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err("slice step cannot be zero");
    }
    let ilen = len as i64;
    let mut s = match start {
        Some(mut v) => {
            if v < 0 {
                v += ilen;
            }
            if step > 0 {
                v.clamp(0, ilen)
            } else {
                v.clamp(-1, ilen - 1)
            }
        }
        None => {
            if step > 0 {
                0
            } else {
                ilen - 1
            }
        }
    };
    let e = match stop {
        Some(mut v) => {
            if v < 0 {
                v += ilen;
            }
            if step > 0 {
                v.clamp(0, ilen)
            } else {
                v.clamp(-1, ilen - 1)
            }
        }
        None => {
            if step > 0 {
                ilen
            } else {
                -1
            }
        }
    };

    let mut indices = Vec::new();
    if step > 0 {
        while s < e {
            indices.push(s as usize);
            s += step;
        }
    } else {
        while s > e {
            indices.push(s as usize);
            s += step;
        }
    }
    Ok(indices)
}

/// Indexing & slicing read (`obj[key]`).
pub fn py_getitem(obj: PyVal, key: PyVal) -> PyVal {
    enum GetOutcome {
        Done(PyVal),
        Custom(PyVal, bool),
        DictMissing,
        DictSlow(ObjId, dict_storage::FastPathErr),
    }

    let Some(oid) = obj.as_obj() else {
        return crate::heap::raise_msg("TypeError", "object is not subscriptable");
    };
    if let Some(i) = key.as_inline_int()
        && let Some(Some(hit)) = crate::arena::with_obj_fast(oid, |o| match o {
            PyObject::List(v) => {
                let len = v.len() as i64;
                let idx = if i < 0 { len + i } else { i };
                if idx >= 0 && idx < len {
                    v.get_raw(idx as usize)
                } else {
                    None
                }
            }
            PyObject::Tuple(v) => {
                let len = v.len() as i64;
                let idx = if i < 0 { len + i } else { i };
                if idx >= 0 && idx < len {
                    v.get(idx as usize).copied().map(Ok)
                } else {
                    None
                }
            }
            _ => None,
        })
    {
        return match hit {
            Ok(v) => v,
            Err(n) => crate::heap::make_int(n),
        };
    }
    let slice_spec = key.as_obj().and_then(|kid| {
        crate::arena::with_obj(kid, |o| match o {
            PyObject::Slice { start, stop, step } => Some((*start, *stop, *step)),
            _ => None,
        })
        .flatten()
    });
    let int_idx = crate::heap::as_i64(key);

    #[allow(clippy::large_enum_variant)]
    enum GetRes {
        Val(PyVal),
        Alloc(PyObject),
        Int(i64),
        Err(&'static str, &'static str),
    }
    #[allow(clippy::large_enum_variant)]
    enum Pre {
        Out(GetOutcome),
        Res(GetRes),
        Inst(PyVal),
        Class(PyVal, bool),
    }
    // One per-object read: lock-free for str/bytes/tuple, exclusive-free shared read for list/dict.
    let pre = crate::arena::with_obj(oid, |o| match o {
        PyObject::Dict(d) => Pre::Out(match dict_storage::dict_get_in(d, key) {
            Ok(Some(v)) => GetOutcome::Done(v),
            Ok(None) => GetOutcome::DictMissing,
            Err(err) => GetOutcome::DictSlow(oid, err),
        }),
        PyObject::Instance(inst) => Pre::Inst(inst.class),
        PyObject::Class(c) => Pre::Class(c.metaclass, c.builtin_type.is_some()),
        PyObject::NativeObj { attrs, .. } => match attrs.iter().find(|(k, _)| k == "__getitem__") {
            Some((_, m)) => Pre::Out(GetOutcome::Custom(*m, true)),
            None => Pre::Res(GetRes::Err("TypeError", "object is not subscriptable")),
        },
        _ => Pre::Res(match o {
            PyObject::List(xs) => {
                if let Some((s, e, st)) = slice_spec {
                    if st.unwrap_or(1) == 1 {
                        let (lo, hi) = resolve_unit_slice_bounds(xs.len(), s, e);
                        GetRes::Alloc(PyObject::List(xs.slice_contiguous(lo, hi)))
                    } else {
                        match compute_slice_indices(xs.len(), s, e, st) {
                            Ok(idxs) => GetRes::Alloc(PyObject::List(xs.slice_by_indices(&idxs))),
                            Err(msg) => GetRes::Err("ValueError", msg),
                        }
                    }
                } else if let Some(mut i) = int_idx {
                    if i < 0 {
                        i += xs.len() as i64;
                    }
                    if i >= 0 && (i as usize) < xs.len() {
                        match xs.get_raw(i as usize) {
                            Some(Ok(v)) => GetRes::Val(v),
                            Some(Err(raw_i)) => GetRes::Int(raw_i),
                            None => GetRes::Err("IndexError", "list index out of range"),
                        }
                    } else {
                        GetRes::Err("IndexError", "list index out of range")
                    }
                } else {
                    GetRes::Err("TypeError", "list indices must be integers or slices")
                }
            }
            PyObject::Tuple(xs) => {
                if let Some((s, e, st)) = slice_spec {
                    if st.unwrap_or(1) == 1 {
                        let (lo, hi) = resolve_unit_slice_bounds(xs.len(), s, e);
                        GetRes::Alloc(PyObject::Tuple(xs[lo..hi].to_vec()))
                    } else {
                        match compute_slice_indices(xs.len(), s, e, st) {
                            Ok(idxs) => {
                                let sliced: Vec<PyVal> = idxs.into_iter().map(|i| xs[i]).collect();
                                GetRes::Alloc(PyObject::Tuple(sliced))
                            }
                            Err(msg) => GetRes::Err("ValueError", msg),
                        }
                    }
                } else if let Some(mut i) = int_idx {
                    if i < 0 {
                        i += xs.len() as i64;
                    }
                    if i >= 0 && (i as usize) < xs.len() {
                        GetRes::Val(xs[i as usize])
                    } else {
                        GetRes::Err("IndexError", "tuple index out of range")
                    }
                } else {
                    GetRes::Err("TypeError", "tuple indices must be integers or slices")
                }
            }
            PyObject::Str(s) => {
                if let Some((lo, hi, st)) = slice_spec {
                    match s.slice_range(lo, hi, st) {
                        Ok(sliced) => GetRes::Alloc(PyObject::Str(sliced)),
                        Err(msg) => GetRes::Err("ValueError", msg),
                    }
                } else if let Some(mut i) = int_idx {
                    let len = s.char_len() as i64;
                    if i < 0 {
                        i += len;
                    }
                    if i >= 0 && (i as usize) < (len as usize) {
                        let idx = i as usize;
                        if let Some(b) = s.ascii_byte_at(idx) {
                            GetRes::Val(crate::heap::ascii_char_val(b))
                        } else if let Some(ch_s) = s.index_str(idx) {
                            GetRes::Alloc(PyObject::Str(ch_s))
                        } else {
                            GetRes::Err("IndexError", "string index out of range")
                        }
                    } else {
                        GetRes::Err("IndexError", "string index out of range")
                    }
                } else {
                    GetRes::Err("TypeError", "string indices must be integers or slices")
                }
            }
            PyObject::Bytes(bs) => {
                if let Some((lo, hi, st)) = slice_spec {
                    if st.unwrap_or(1) == 1 {
                        let (s_idx, e_idx) = resolve_unit_slice_bounds(bs.len(), lo, hi);
                        GetRes::Alloc(PyObject::Bytes(bs[s_idx..e_idx].to_vec()))
                    } else {
                        match compute_slice_indices(bs.len(), lo, hi, st) {
                            Ok(idxs) => {
                                let sliced: Vec<u8> = idxs.into_iter().map(|i| bs[i]).collect();
                                GetRes::Alloc(PyObject::Bytes(sliced))
                            }
                            Err(msg) => GetRes::Err("ValueError", msg),
                        }
                    }
                } else if let Some(mut i) = int_idx {
                    if i < 0 {
                        i += bs.len() as i64;
                    }
                    if i >= 0 && (i as usize) < bs.len() {
                        GetRes::Int(i64::from(bs[i as usize]))
                    } else {
                        GetRes::Err("IndexError", "index out of range")
                    }
                } else {
                    GetRes::Err("TypeError", "byte indices must be integers or slices")
                }
            }
            PyObject::Range { start, stop, step } => {
                let len = range_len(*start, *stop, *step);
                if let Some(mut i) = int_idx {
                    if i < 0 {
                        i += len;
                    }
                    if i >= 0 && i < len {
                        GetRes::Int(*start + i * *step)
                    } else {
                        GetRes::Err("IndexError", "range object index out of range")
                    }
                } else {
                    GetRes::Err("TypeError", "range indices must be integers")
                }
            }
            _ => GetRes::Err("TypeError", "object is not subscriptable"),
        }),
    })
    .unwrap_or(Pre::Res(GetRes::Err(
        "TypeError",
        "object is not subscriptable",
    )));

    let outcome = match pre {
        Pre::Out(out) => out,
        Pre::Inst(cls) => match crate::heap::class_lookup_arena(cls, "__getitem__") {
            Some(m) => GetOutcome::Custom(m, false),
            None => GetOutcome::Done(crate::heap::raise_msg(
                "TypeError",
                "object is not subscriptable",
            )),
        },
        Pre::Class(meta, is_builtin) => {
            if let Some(m) = crate::heap::class_lookup_arena(meta, "__getitem__") {
                GetOutcome::Custom(m, false)
            } else if let Some(m) = crate::heap::class_lookup_arena(obj, "__class_getitem__") {
                let unwrapped = m
                    .as_obj()
                    .and_then(|id| {
                        crate::arena::with_obj(id, |o| match o {
                            PyObject::ClassMethod(f) => Some(*f),
                            _ => None,
                        })
                        .flatten()
                    })
                    .unwrap_or(m);
                GetOutcome::Custom(unwrapped, false)
            } else if is_builtin {
                GetOutcome::Done(make_generic_alias(obj, key))
            } else {
                GetOutcome::Done(crate::heap::raise_msg(
                    "TypeError",
                    "'type' object is not subscriptable",
                ))
            }
        }
        Pre::Res(res) => GetOutcome::Done(match res {
            GetRes::Val(v) => v,
            GetRes::Alloc(PyObject::Str(ps)) => crate::heap::make_pystr(ps),
            GetRes::Alloc(o) => crate::heap::alloc(o),
            GetRes::Int(n) => crate::heap::make_int(n),
            GetRes::Err(kind, msg) => crate::heap::raise_msg(kind, msg),
        }),
    };

    match outcome {
        GetOutcome::Done(v) => v,
        GetOutcome::Custom(m, bound) => {
            if bound {
                call_value(m, &[key], &[])
            } else {
                call_value(m, &[obj, key], &[])
            }
        }
        GetOutcome::DictMissing => {
            let kstr = fmt::py_repr(key);
            crate::heap::raise_msg("KeyError", kstr)
        }
        GetOutcome::DictSlow(did, err) => match dict_storage::dict_get_finish(did, key, Err(err)) {
            Ok(Some(v)) => v,
            Ok(None) => {
                let kstr = fmt::py_repr(key);
                crate::heap::raise_msg("KeyError", kstr)
            }
            Err(_) => PyVal::NONE,
        },
    }
}

/// Subscript write (`obj[key] = val`).
pub fn py_setitem(obj: PyVal, key: PyVal, val: PyVal) {
    let Some(oid) = obj.as_obj() else {
        crate::heap::raise_msg("TypeError", "object does not support item assignment");
        return;
    };
    // 1. Dict fast path under only the dict's own critical section.
    match dict_storage::dict_set_in(oid, key, val) {
        Err(dict_storage::FastPathErr::NotDict) => {}
        Ok(Some(old)) => {
            if old.as_obj().is_some() {
                dec_ref(old);
            }
            return;
        }
        Ok(None) => return,
        Err(err) => {
            let _ = dict_storage::dict_set_finish(oid, key, val, Err(err));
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
                .find(|(k, _)| k == "__setitem__")
                .map(|(_, m)| *m),
        ),
        PyObject::List(xs) => Kind::List(xs.len()),
        _ => Kind::Other,
    })
    .unwrap_or(Kind::Other);
    match kind {
        Kind::Inst(cls) => {
            if let Some(m) = crate::heap::class_lookup_arena(cls, "__setitem__") {
                let _ = call_value(m, &[obj, key, val], &[]);
            } else {
                crate::heap::raise_msg("TypeError", "object does not support item assignment");
            }
        }
        Kind::Native(Some(m)) => {
            let _ = call_value(m, &[key, val], &[]);
        }
        Kind::List(len) => {
            if let Some(mut i) = crate::heap::as_i64(key) {
                if i < 0 {
                    i += len as i64;
                }
                if i >= 0 && (i as usize) < len {
                    if let Some(old) = crate::heap::list_set(oid, i as usize, val)
                        && old.as_obj().is_some()
                    {
                        dec_ref(old);
                    }
                    return;
                }
                crate::heap::raise_msg("IndexError", "list assignment index out of range");
            } else if let Some((s, e, st)) = key.as_obj().and_then(|kid| {
                crate::arena::with_obj(kid, |o| match o {
                    PyObject::Slice { start, stop, step } => Some((*start, *stop, *step)),
                    _ => None,
                })
                .flatten()
            }) {
                // Fast homogeneous contiguous slice assignment (`a[lo:hi] = b` when both are same-kind PyList).
                if st.unwrap_or(1) == 1
                    && let Some(void) = val.as_obj()
                {
                    enum HomogRhs {
                        Int64(Vec<i64>),
                        Float64(Vec<f64>),
                        Bool(Vec<u8>),
                        Empty,
                        Other,
                    }
                    let rhs_kind = crate::arena::with_obj(void, |o| match o {
                        PyObject::List(pl) => match &pl.storage {
                            crate::list_storage::ListStorage::Int64(v) => {
                                HomogRhs::Int64(v.clone())
                            }
                            crate::list_storage::ListStorage::Float64(v) => {
                                HomogRhs::Float64(v.clone())
                            }
                            crate::list_storage::ListStorage::Bool(v) => HomogRhs::Bool(v.clone()),
                            crate::list_storage::ListStorage::Empty => HomogRhs::Empty,
                            crate::list_storage::ListStorage::Dyn(_) => HomogRhs::Other,
                        },
                        _ => HomogRhs::Other,
                    })
                    .unwrap_or(HomogRhs::Other);
                    let fast_done = match rhs_kind {
                        HomogRhs::Int64(src) => crate::arena::with_obj_mut(oid, |o| {
                            if let PyObject::List(dst) = o {
                                let (lo, hi) = resolve_unit_slice_bounds(dst.len(), s, e);
                                match &mut dst.storage {
                                    crate::list_storage::ListStorage::Int64(dv) => {
                                        if hi - lo == src.len() {
                                            dv[lo..hi].copy_from_slice(&src);
                                        } else {
                                            dv.splice(lo..hi, src);
                                        }
                                        return true;
                                    }
                                    crate::list_storage::ListStorage::Empty => {
                                        dst.storage = crate::list_storage::ListStorage::Int64(src);
                                        return true;
                                    }
                                    _ => {}
                                }
                            }
                            false
                        })
                        .unwrap_or(false),
                        HomogRhs::Float64(src) => crate::arena::with_obj_mut(oid, |o| {
                            if let PyObject::List(dst) = o {
                                let (lo, hi) = resolve_unit_slice_bounds(dst.len(), s, e);
                                match &mut dst.storage {
                                    crate::list_storage::ListStorage::Float64(dv) => {
                                        if hi - lo == src.len() {
                                            dv[lo..hi].copy_from_slice(&src);
                                        } else {
                                            dv.splice(lo..hi, src);
                                        }
                                        return true;
                                    }
                                    crate::list_storage::ListStorage::Empty => {
                                        dst.storage =
                                            crate::list_storage::ListStorage::Float64(src);
                                        return true;
                                    }
                                    _ => {}
                                }
                            }
                            false
                        })
                        .unwrap_or(false),
                        HomogRhs::Bool(src) => crate::arena::with_obj_mut(oid, |o| {
                            if let PyObject::List(dst) = o {
                                let (lo, hi) = resolve_unit_slice_bounds(dst.len(), s, e);
                                match &mut dst.storage {
                                    crate::list_storage::ListStorage::Bool(dv) => {
                                        if hi - lo == src.len() {
                                            dv[lo..hi].copy_from_slice(&src);
                                        } else {
                                            dv.splice(lo..hi, src);
                                        }
                                        return true;
                                    }
                                    crate::list_storage::ListStorage::Empty => {
                                        dst.storage = crate::list_storage::ListStorage::Bool(src);
                                        return true;
                                    }
                                    _ => {}
                                }
                            }
                            false
                        })
                        .unwrap_or(false),
                        HomogRhs::Empty | HomogRhs::Other => false,
                    };
                    if fast_done {
                        return;
                    }
                }

                // General slice assignment for any iterable RHS (unit or extended step).
                let iter = py_get_iter(val);
                if has_exc() {
                    return;
                }
                let mut rhs_vals = Vec::new();
                loop {
                    let item = py_iter_next(iter);
                    if has_exc() {
                        return;
                    }
                    if item == PyVal::STOP_ITER {
                        break;
                    }
                    rhs_vals.push(item);
                }
                let step = st.unwrap_or(1);
                if step == 0 {
                    crate::heap::raise_msg("ValueError", "slice step cannot be zero");
                    return;
                }
                let mut old_vals = Vec::new();
                if step == 1 {
                    let (lo, hi) = resolve_unit_slice_bounds(len, s, e);
                    for &v in &rhs_vals {
                        if v.as_obj().is_some() {
                            crate::heap::inc_ref(v);
                        }
                    }
                    let mut handled = false;
                    let mut bigints_to_alloc = Vec::new();
                    let _ = crate::arena::with_obj_mut(oid, |o| {
                        if let PyObject::List(dst) = o {
                            if matches!(
                                dst.storage,
                                crate::list_storage::ListStorage::Int64(_)
                                    | crate::list_storage::ListStorage::Float64(_)
                                    | crate::list_storage::ListStorage::Bool(_)
                                    | crate::list_storage::ListStorage::Empty
                            ) && let Ok(mut cur) = dst.try_to_vals_inline()
                            {
                                old_vals.extend(cur.splice(lo..hi, rhs_vals.iter().copied()));
                                dst.storage = crate::list_storage::PyList::from_vals(cur).storage;
                                handled = true;
                                return;
                            }
                            if let crate::list_storage::ListStorage::Int64(v) = &dst.storage {
                                bigints_to_alloc = v.clone();
                            } else if let crate::list_storage::ListStorage::Dyn(dv) =
                                &mut dst.storage
                            {
                                old_vals.extend(dv.splice(lo..hi, rhs_vals.iter().copied()));
                                handled = true;
                            }
                        }
                    });
                    if !handled && !bigints_to_alloc.is_empty() {
                        let mut cur: Vec<PyVal> = bigints_to_alloc
                            .into_iter()
                            .map(crate::heap::make_int)
                            .collect();
                        old_vals.extend(cur.splice(lo..hi, rhs_vals.iter().copied()));
                        let _ = crate::arena::with_obj_mut(oid, |o| {
                            if let PyObject::List(dst) = o {
                                dst.storage = crate::list_storage::ListStorage::Dyn(cur);
                            }
                        });
                    }
                } else {
                    match compute_slice_indices(len, s, e, st) {
                        Ok(idxs) => {
                            if idxs.len() != rhs_vals.len() {
                                crate::heap::raise_msg(
                                    "ValueError",
                                    format!(
                                        "attempt to assign sequence of size {} to extended slice of size {}",
                                        rhs_vals.len(),
                                        idxs.len()
                                    ),
                                );
                                return;
                            }
                            for (idx, v) in idxs.into_iter().zip(rhs_vals) {
                                if let Some(old) = crate::heap::list_set(oid, idx, v)
                                    && old.as_obj().is_some()
                                {
                                    old_vals.push(old);
                                }
                            }
                        }
                        Err(msg) => {
                            crate::heap::raise_msg("ValueError", msg);
                            return;
                        }
                    }
                }
                for old in old_vals {
                    if old.as_obj().is_some() {
                        dec_ref(old);
                    }
                }
            } else {
                crate::heap::raise_msg("TypeError", "list indices must be integers or slices");
            }
        }
        Kind::Native(None) | Kind::Other => {
            crate::heap::raise_msg("TypeError", "object does not support item assignment");
        }
    }
}
