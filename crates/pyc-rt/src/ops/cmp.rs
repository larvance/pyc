//! In-place binary ops, unary ops, rich equality/ordering, membership, and comparisons.

#[allow(unused_imports)]
use super::*;

/// Dynamic in-place binary operator (`+=`, `-=`, `*=`, `|=`, etc.) honoring `__i<op>__` dunders
/// and in-place container mutation (`list +=`, `dict |=`, `set |= &= -= ^=`), falling back to [`py_binop`].
pub fn py_inplace_binop(op: u8, lhs: PyVal, rhs: PyVal) -> PyVal {
    // 1. User instance `__i<op>__` hook first!
    let idunder = match op {
        BINOP_ADD => "__iadd__",
        BINOP_SUB => "__isub__",
        BINOP_MUL => "__imul__",
        BINOP_DIV => "__itruediv__",
        BINOP_FLOORDIV => "__ifloordiv__",
        BINOP_MOD => "__imod__",
        BINOP_POW => "__ipow__",
        BINOP_MATMULT => "__imatmul__",
        BINOP_BITAND => "__iand__",
        BINOP_BITOR => "__ior__",
        BINOP_BITXOR => "__ixor__",
        BINOP_LSHIFT => "__ilshift__",
        BINOP_RSHIFT => "__irshift__",
        _ => "",
    };
    let inst_method = (|| {
        if let Some(id) = lhs.as_obj()
            && let Some(PyObject::Instance(inst)) = &crate::arena::snap(id)
        {
            return crate::heap::class_lookup_arena(inst.class, idunder);
        }
        None
    })();
    if let Some(method) = inst_method {
        let res = call_value(method, &[lhs, rhs], &[]);
        if has_exc() {
            return PyVal::NONE;
        }
        if !crate::heap::is_not_implemented_val(res) {
            return res;
        }
    }

    // 2. Built-in mutable container in-place operations (`list +=`, `dict |=`, `set |= &= -= ^=`).
    enum InplaceBuiltin {
        ListExtend,
        DictUpdate,
        SetUpdate,
        SetInplaceOp(u8),
        Fallback,
    }
    let kind = (|| {
        let Some(lid) = lhs.as_obj() else {
            return InplaceBuiltin::Fallback;
        };
        match (op, &crate::arena::snap(lid)) {
            (BINOP_ADD, Some(PyObject::List(_))) => InplaceBuiltin::ListExtend,
            (BINOP_BITOR, Some(PyObject::Dict(_))) => InplaceBuiltin::DictUpdate,
            (BINOP_BITOR, Some(PyObject::Set(_))) => InplaceBuiltin::SetUpdate,
            (BINOP_BITAND | BINOP_SUB | BINOP_BITXOR, Some(PyObject::Set(_))) => {
                InplaceBuiltin::SetInplaceOp(op)
            }
            _ => InplaceBuiltin::Fallback,
        }
    })();
    match kind {
        InplaceBuiltin::ListExtend => {
            py_list_extend(lhs, rhs);
            lhs
        }
        InplaceBuiltin::DictUpdate => {
            py_dict_update(lhs, rhs);
            lhs
        }
        InplaceBuiltin::SetUpdate => {
            py_set_update(lhs, rhs);
            lhs
        }
        InplaceBuiltin::SetInplaceOp(sop) => {
            let Some(lid) = lhs.as_obj() else {
                return lhs;
            };
            let Some(rid) = rhs.as_obj() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "unsupported operand type(s) for set in-place op",
                );
            };
            let is_rhs_set =
                crate::arena::with_obj(rid, |o| matches!(o, PyObject::Set(_))).unwrap_or(false);
            if !is_rhs_set {
                return crate::heap::raise_msg(
                    "TypeError",
                    "unsupported operand type(s) for set in-place op",
                );
            }
            let new_set_val = dict_storage::set_binop(sop, lid, rid);
            if has_exc() {
                return PyVal::NONE;
            }
            let new_set = new_set_val.as_obj().and_then(|nid| {
                (crate::arena::with_obj(nid, |__o| match __o {
                    PyObject::Set(s) => Some(s.clone()),
                    _ => None,
                }))
                .flatten()
            });
            if let Some(ns) = new_set {
                let evicted: Vec<_> = {
                    let new_items: Vec<PyVal> = ns.items_vec();
                    for v in new_items {
                        crate::arena::inc_ref_val(v);
                    }
                    crate::arena::with_obj_mut(lid, |o| {
                        if let PyObject::Set(cur) = o {
                            let old = cur.clear();
                            *cur = ns;
                            old.into_iter().filter_map(PyVal::as_obj).collect()
                        } else {
                            Vec::new()
                        }
                    })
                    .unwrap_or_default()
                };
                if !evicted.is_empty() {
                    crate::heap::dec_ref_many(evicted);
                }
            }
            lhs
        }
        InplaceBuiltin::Fallback => py_binop(op, lhs, rhs),
    }
}

/// Dynamic unary operator (`+x`, `-x`, `~x`, `not x`).
pub fn py_unaryop(op: u8, val: PyVal) -> PyVal {
    if op == UNARY_NOT {
        return PyVal::from_bool(!py_truthy(val));
    }

    let dunder = match op {
        UNARY_POS => "__pos__",
        UNARY_NEG => "__neg__",
        UNARY_INVERT => "__invert__",
        _ => "",
    };
    let custom = (|| {
        let id = val.as_obj()?;
        match &crate::arena::snap(id) {
            Some(PyObject::Instance(inst)) => {
                crate::heap::class_lookup_arena(inst.class, dunder).map(|m| (m, false))
            }
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == dunder)
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    })();
    if let Some((m, bound)) = custom {
        return if bound {
            call_value(m, &[], &[])
        } else {
            call_value(m, &[val], &[])
        };
    }

    (|| {
        if let Some(bi) = crate::heap::as_bigint(val)
            && !val.is_float()
        {
            return match op {
                UNARY_POS => crate::heap::make_bigint(bi),
                UNARY_NEG => crate::heap::make_bigint(-bi),
                UNARY_INVERT => crate::heap::make_bigint(!bi),
                _ => PyVal::NONE,
            };
        }
        if let Some(f) = val.as_float() {
            return match op {
                UNARY_POS => PyVal::from_float(f),
                UNARY_NEG => PyVal::from_float(-f),
                _ => crate::heap::raise_msg("TypeError", "bad operand type for unary ~: 'float'"),
            };
        }
        crate::heap::raise_msg("TypeError", "bad operand type for unary operator")
    })()
}

/// Exact structural Python equality (`a == b`), handling `int`/`float`/`bool`, containers, and `__eq__`.
pub fn py_eq(a: PyVal, b: PyVal) -> bool {
    if a == b {
        // NaN != NaN!
        if let Some(f) = a.as_float() {
            return !f.is_nan();
        }
        return true;
    }

    // Custom `__eq__` on user instance or NativeObj (with CPython `NotImplemented` reflection!).
    let (lhs_eq, rhs_eq) = {
        let le = a.as_obj().and_then(|id| match &crate::arena::snap(id) {
            Some(PyObject::Instance(inst)) => {
                crate::heap::class_lookup_arena(inst.class, "__eq__").map(|m| (m, false))
            }
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__eq__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        });
        let re = b.as_obj().and_then(|id| match &crate::arena::snap(id) {
            Some(PyObject::Instance(inst)) => {
                crate::heap::class_lookup_arena(inst.class, "__eq__").map(|m| (m, false))
            }
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__eq__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        });
        (le, re)
    };
    if let Some((m, bound)) = lhs_eq {
        let res = if bound {
            call_value(m, &[b], &[])
        } else {
            call_value(m, &[a, b], &[])
        };
        if has_exc() {
            return false;
        }
        if !crate::heap::is_not_implemented_val(res) {
            return py_truthy(res);
        }
    }
    if let Some((m, bound)) = rhs_eq {
        let res = if bound {
            call_value(m, &[a], &[])
        } else {
            call_value(m, &[b, a], &[])
        };
        if has_exc() {
            return false;
        }
        if !crate::heap::is_not_implemented_val(res) {
            return py_truthy(res);
        }
    }

    // Numeric cross-type equality (`1 == 1.0 == True`).
    let num_eq = (|| {
        if let (Some(ai), Some(bi)) = (crate::heap::as_bigint(a), crate::heap::as_bigint(b))
            && !a.is_float()
            && !b.is_float()
        {
            return Some(ai == bi);
        }
        if (a.is_float() || b.is_float())
            && let (Some(af), Some(bf)) = (crate::heap::as_f64(a), crate::heap::as_f64(b))
        {
            return Some(af == bf);
        }
        None
    })();
    if let Some(eq) = num_eq {
        return eq;
    }

    // Snapshot containers for recursive equality without holding `RUNTIME` borrow!
    enum Pair {
        Bool(bool),
        Seq(Vec<PyVal>, Vec<PyVal>),
        Dict(ObjId, ObjId),
        Set(ObjId, ObjId),
        SetLike,
    }

    let pair = (|| {
        let (Some(aid), Some(bid)) = (a.as_obj(), b.as_obj()) else {
            return Pair::Bool(false);
        };
        if crate::arena::with_obj(aid, |o| matches!(o, PyObject::List(_))).unwrap_or(false)
            && crate::arena::with_obj(bid, |o| matches!(o, PyObject::List(_))).unwrap_or(false)
        {
            let la = (crate::arena::with_obj(aid, |__o| match __o {
                PyObject::List(x) => x.len(),
                _ => 0,
            }))
            .unwrap_or(0);
            let lb = (crate::arena::with_obj(bid, |__o| match __o {
                PyObject::List(y) => y.len(),
                _ => 0,
            }))
            .unwrap_or(0);
            if la != lb {
                return Pair::Bool(false);
            }
            let xs = crate::heap::list_to_vals(aid).unwrap_or_default();
            let ys = crate::heap::list_to_vals(bid).unwrap_or_default();
            return Pair::Seq(xs, ys);
        }
        match (&crate::arena::snap(aid), &crate::arena::snap(bid)) {
            (Some(PyObject::Str(x)), Some(PyObject::Str(y))) => Pair::Bool(x == y),
            (Some(PyObject::Bytes(x)), Some(PyObject::Bytes(y))) => Pair::Bool(x == y),
            (Some(PyObject::Complex(ar, ai)), Some(PyObject::Complex(br, bi))) => {
                Pair::Bool(*ar == *br && *ai == *bi)
            }
            (Some(PyObject::Tuple(x)), Some(PyObject::Tuple(y))) => {
                if x.len() != y.len() {
                    Pair::Bool(false)
                } else {
                    Pair::Seq(x.clone(), y.clone())
                }
            }
            (Some(PyObject::Dict(x)), Some(PyObject::Dict(y))) => {
                if x.len() != y.len() {
                    Pair::Bool(false)
                } else {
                    Pair::Dict(aid, bid)
                }
            }
            (Some(PyObject::Set(x)), Some(PyObject::Set(y))) => {
                if x.len() != y.len() {
                    Pair::Bool(false)
                } else {
                    Pair::Set(aid, bid)
                }
            }
            (
                Some(
                    PyObject::Set(_)
                    | PyObject::DictView {
                        kind: DictViewKind::Keys | DictViewKind::Items,
                        ..
                    },
                ),
                Some(
                    PyObject::Set(_)
                    | PyObject::DictView {
                        kind: DictViewKind::Keys | DictViewKind::Items,
                        ..
                    },
                ),
            ) => Pair::SetLike,
            _ => Pair::Bool(false),
        }
    })();

    match pair {
        Pair::Bool(eq) => eq,
        Pair::Seq(xs, ys) => xs.iter().zip(ys.iter()).all(|(&x, &y)| py_eq(x, y)),
        Pair::Dict(aid, bid) => dict_storage::dict_eq(aid, bid),
        Pair::Set(aid, bid) => dict_storage::set_eq(aid, bid),
        Pair::SetLike => dict_storage::set_like_eq(a, b),
    }
}

/// Total/partial Python ordering (`<`, `<=`, `>`, `>=`) for numbers, strings, lists, tuples, instances.
pub fn py_order(a: PyVal, b: PyVal) -> Option<Ordering> {
    // Fast inline int/bool/float.
    if let (Some(ai), Some(bi)) = (a.as_inline_int(), b.as_inline_int()) {
        return Some(ai.cmp(&bi));
    }

    let num_ord = (|| {
        if let (Some(ai), Some(bi)) = (crate::heap::as_bigint(a), crate::heap::as_bigint(b))
            && !a.is_float()
            && !b.is_float()
        {
            return Some(Some(ai.cmp(&bi)));
        }
        if (a.is_float() || b.is_float())
            && let (Some(af), Some(bf)) = (crate::heap::as_f64(a), crate::heap::as_f64(b))
        {
            return Some(af.partial_cmp(&bf));
        }
        None
    })();
    if let Some(ord) = num_ord {
        return ord;
    }

    enum SeqPair {
        Done(Option<Ordering>),
        Seq(Vec<PyVal>, Vec<PyVal>),
    }

    let sp = (|| {
        let (Some(aid), Some(bid)) = (a.as_obj(), b.as_obj()) else {
            return SeqPair::Done(None);
        };
        if crate::arena::with_obj(aid, |o| matches!(o, PyObject::List(_))).unwrap_or(false)
            && crate::arena::with_obj(bid, |o| matches!(o, PyObject::List(_))).unwrap_or(false)
        {
            let xs = crate::heap::list_to_vals(aid).unwrap_or_default();
            let ys = crate::heap::list_to_vals(bid).unwrap_or_default();
            return SeqPair::Seq(xs, ys);
        }
        match (&crate::arena::snap(aid), &crate::arena::snap(bid)) {
            (Some(PyObject::Str(x)), Some(PyObject::Str(y))) => SeqPair::Done(Some(x.cmp(y))),
            (Some(PyObject::Bytes(x)), Some(PyObject::Bytes(y))) => SeqPair::Done(Some(x.cmp(y))),
            (Some(PyObject::Tuple(x)), Some(PyObject::Tuple(y))) => {
                SeqPair::Seq(x.clone(), y.clone())
            }
            _ => SeqPair::Done(None),
        }
    })();

    match sp {
        SeqPair::Done(o) => o,
        SeqPair::Seq(xs, ys) => {
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                if !py_eq(x, y) {
                    return py_order(x, y);
                }
            }
            Some(xs.len().cmp(&ys.len()))
        }
    }
}

/// Checks Python membership (`needle in container`).
pub fn py_contains(needle: PyVal, container: PyVal) -> bool {
    enum Check {
        Result(bool),
        Custom(PyVal, bool),
        Items(Vec<PyVal>),
        DictSlow(ObjId, dict_storage::FastPathErr),
        SetSlow(ObjId, dict_storage::FastPathErr),
        DictView(ObjId, DictViewKind),
        Iter(PyVal),
    }

    let Some(cid) = container.as_obj() else {
        return false;
    };
    enum Pre {
        Chk(Check),
        List,
        Inst(PyVal),
    }
    let pre = crate::arena::with_obj(cid, |o| match o {
        PyObject::List(_) => Pre::List,
        PyObject::Dict(d) => Pre::Chk(match dict_storage::dict_get_in(d, needle) {
            Ok(opt) => Check::Result(opt.is_some()),
            Err(err) => Check::DictSlow(cid, err),
        }),
        PyObject::Set(s) => Pre::Chk(match dict_storage::set_contains_in(s, needle) {
            Ok(b) => Check::Result(b),
            Err(err) => Check::SetSlow(cid, err),
        }),
        PyObject::Instance(inst) => Pre::Inst(inst.class),
        PyObject::NativeObj { attrs, .. } => {
            Pre::Chk(match attrs.iter().find(|(k, _)| k == "__contains__") {
                Some((_, m)) => Check::Custom(*m, true),
                None => Check::Iter(container),
            })
        }
        PyObject::Str(hay) => {
            let found = needle.as_obj().and_then(|nid| {
                crate::arena::with_obj(nid, |n| match n {
                    PyObject::Str(sub) => Some(hay.contains_sub(sub)),
                    _ => None,
                })
                .flatten()
            });
            Pre::Chk(Check::Result(found.unwrap_or(false)))
        }
        PyObject::Tuple(xs) => Pre::Chk(Check::Items(xs.clone())),
        PyObject::DictView { dict_id, kind } => Pre::Chk(Check::DictView(*dict_id, *kind)),
        PyObject::Range { start, stop, step } => {
            let Some(n) = crate::heap::as_i64(needle) else {
                return Pre::Chk(Check::Result(false));
            };
            let in_bounds = if *step > 0 {
                n >= *start && n < *stop && (n - *start) % *step == 0
            } else if *step < 0 {
                n <= *start && n > *stop && (*start - n) % (-*step) == 0
            } else {
                false
            };
            Pre::Chk(Check::Result(in_bounds))
        }
        _ => Pre::Chk(Check::Iter(container)),
    })
    .unwrap_or(Pre::Chk(Check::Iter(container)));
    let chk = match pre {
        Pre::Chk(c) => c,
        Pre::List => Check::Items(crate::heap::list_to_vals(cid).unwrap_or_default()),
        Pre::Inst(cls) => match crate::heap::class_lookup_arena(cls, "__contains__") {
            Some(m) => Check::Custom(m, false),
            None => Check::Iter(container),
        },
    };

    match chk {
        Check::Result(b) => b,
        Check::Custom(m, bound) => {
            let res = if bound {
                call_value(m, &[needle], &[])
            } else {
                call_value(m, &[container, needle], &[])
            };
            if has_exc() { false } else { py_truthy(res) }
        }
        Check::Items(xs) => xs.iter().any(|&x| py_eq(needle, x)),
        Check::DictSlow(did, err) => dict_storage::dict_get_finish(did, needle, Err(err))
            .ok()
            .flatten()
            .is_some(),
        Check::SetSlow(sid, err) => {
            dict_storage::set_contains_finish(sid, needle, Err(err)).unwrap_or(false)
        }
        Check::DictView(did, kind) => dict_storage::dict_view_contains(did, kind, needle),
        Check::Iter(c) => {
            let it = py_get_iter(c);
            if has_exc() {
                return false;
            }
            loop {
                let nxt = py_iter_next(it);
                if has_exc() || nxt.is_stop_iter() {
                    return false;
                }
                if py_eq(needle, nxt) {
                    return true;
                }
            }
        }
    }
}

/// Dynamic comparison operator (`==`, `!=`, `<`, `<=`, `>`, `>=`, `is`, `is not`, `in`, `not in`).
pub fn py_cmp(op: u8, lhs: PyVal, rhs: PyVal) -> PyVal {
    match op {
        CMP_IS => PyVal::from_bool(lhs == rhs),
        CMP_ISNOT => PyVal::from_bool(lhs != rhs),
        CMP_EQ => PyVal::from_bool(py_eq(lhs, rhs)),
        CMP_NOTEQ => {
            let custom_ne = lhs.as_obj().and_then(|id| match &crate::arena::snap(id) {
                Some(PyObject::Instance(inst)) => {
                    crate::heap::class_lookup_arena(inst.class, "__ne__").map(|m| (m, false))
                }
                Some(PyObject::NativeObj { attrs, .. }) => attrs
                    .iter()
                    .find(|(k, _)| k == "__ne__")
                    .map(|(_, m)| (*m, true)),
                _ => None,
            });
            if let Some((m, bound)) = custom_ne {
                let r = if bound {
                    call_value(m, &[rhs], &[])
                } else {
                    call_value(m, &[lhs, rhs], &[])
                };
                if has_exc() {
                    return PyVal::NONE;
                }
                if !crate::heap::is_not_implemented_val(r) {
                    return r;
                }
            }
            PyVal::from_bool(!py_eq(lhs, rhs))
        }
        CMP_IN => PyVal::from_bool(py_contains(lhs, rhs)),
        CMP_NOTIN => PyVal::from_bool(!py_contains(lhs, rhs)),
        CMP_LT | CMP_LTE | CMP_GT | CMP_GTE => {
            let (dunder, rdunder) = match op {
                CMP_LT => ("__lt__", "__gt__"),
                CMP_LTE => ("__le__", "__ge__"),
                CMP_GT => ("__gt__", "__lt__"),
                CMP_GTE => ("__ge__", "__le__"),
                _ => ("", ""),
            };
            let (lm, rm) = {
                let l = lhs.as_obj().and_then(|id| match &crate::arena::snap(id) {
                    Some(PyObject::Instance(inst)) => {
                        crate::heap::class_lookup_arena(inst.class, dunder).map(|m| (m, false))
                    }
                    Some(PyObject::NativeObj { attrs, .. }) => attrs
                        .iter()
                        .find(|(k, _)| k == dunder)
                        .map(|(_, m)| (*m, true)),
                    _ => None,
                });
                let r = rhs.as_obj().and_then(|id| match &crate::arena::snap(id) {
                    Some(PyObject::Instance(inst)) => {
                        crate::heap::class_lookup_arena(inst.class, rdunder).map(|m| (m, false))
                    }
                    Some(PyObject::NativeObj { attrs, .. }) => attrs
                        .iter()
                        .find(|(k, _)| k == rdunder)
                        .map(|(_, m)| (*m, true)),
                    _ => None,
                });
                (l, r)
            };
            if let Some((m, bound)) = lm {
                let res = if bound {
                    call_value(m, &[rhs], &[])
                } else {
                    call_value(m, &[lhs, rhs], &[])
                };
                if has_exc() {
                    return PyVal::NONE;
                }
                if !crate::heap::is_not_implemented_val(res) {
                    return res;
                }
            }
            if let Some((m, bound)) = rm {
                let res = if bound {
                    call_value(m, &[lhs], &[])
                } else {
                    call_value(m, &[rhs, lhs], &[])
                };
                if has_exc() {
                    return PyVal::NONE;
                }
                if !crate::heap::is_not_implemented_val(res) {
                    return res;
                }
            }
            let is_set_like_pair = {
                let is_sl = |v: PyVal| {
                    v.as_obj().is_some_and(|id| {
                        crate::arena::with_obj(id, |o| {
                            matches!(
                                o,
                                PyObject::Set(_)
                                    | PyObject::DictView {
                                        kind: DictViewKind::Keys | DictViewKind::Items,
                                        ..
                                    }
                            )
                        })
                        .unwrap_or(false)
                    })
                };
                is_sl(lhs) && is_sl(rhs)
            };
            if is_set_like_pair {
                if let Some(b) = dict_storage::set_like_cmp(op, lhs, rhs) {
                    return PyVal::from_bool(b);
                }
                return PyVal::NONE;
            }
            if let Some(ord) = py_order(lhs, rhs) {
                let res = match op {
                    CMP_LT => ord == Ordering::Less,
                    CMP_LTE => ord != Ordering::Greater,
                    CMP_GT => ord == Ordering::Greater,
                    CMP_GTE => ord != Ordering::Less,
                    _ => false,
                };
                PyVal::from_bool(res)
            } else if lhs.as_float().is_some_and(f64::is_nan)
                || rhs.as_float().is_some_and(f64::is_nan)
            {
                PyVal::FALSE
            } else {
                crate::heap::raise_msg("TypeError", "unorderable types in comparison")
            }
        }
        _ => PyVal::FALSE,
    }
}
