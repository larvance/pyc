//! Core Python runtime operations: arithmetic, comparisons, indexing/slicing, iteration,
//! unpacking, attributes, dunder dispatch, and re-entrancy-safe dynamic calls.

mod call;
mod cmp;
mod getattr;
mod iter;
mod subscript;
mod typing_ops;

#[allow(unused_imports)]
use crate::builtins;
#[allow(unused_imports)]
use crate::coro;
#[allow(unused_imports)]
use crate::dict_storage::{self, DictViewKind};
#[allow(unused_imports)]
use crate::fmt;
#[allow(unused_imports)]
use crate::gc;
#[allow(unused_imports)]
use crate::heap::{
    BuiltinMethodKind, BuiltinType, CompiledThunk, PyException, PyFunc, PyGenKind, PyInstance,
    PyIter, PyObject, dec_ref, with_rt, with_thread, with_thread_mut,
};
#[allow(unused_imports)]
use crate::object_model;
#[allow(unused_imports)]
use crate::val::{ObjId, PyVal};
#[allow(unused_imports)]
use num_bigint::BigInt;
#[allow(unused_imports)]
use num_traits::{Signed, ToPrimitive, Zero};
#[allow(unused_imports)]
use std::cmp::Ordering;

#[allow(unused_imports)]
use self::call::{FAST_CALL_MAX_ARGS, FastCall, call_value_inner, invoke_compiled_func};
pub use self::call::{call_value, py_delattr, py_setattr, type_call_default};
pub use self::cmp::{py_cmp, py_contains, py_eq, py_inplace_binop, py_order, py_unaryop};
#[allow(unused_imports)]
use self::getattr::LockFreeRt;
pub use self::getattr::{collect_iterable, py_getattr, py_unpack_get, py_unpack_slice};
pub use self::iter::{
    py_delitem, py_dict_set, py_dict_update, py_get_iter, py_iter_next, py_list_extend, py_set_add,
    py_set_update,
};
pub use self::subscript::{
    compute_slice_indices, py_getitem, py_setitem, resolve_unit_slice_bounds,
};
#[allow(unused_imports)]
use self::typing_ops::flatten_union_arg;
pub use self::typing_ops::{make_generic_alias, make_pep604_union, make_pep604_union_from_vec};

pub const BINOP_ADD: u8 = 0;
pub const BINOP_SUB: u8 = 1;
pub const BINOP_MUL: u8 = 2;
pub const BINOP_DIV: u8 = 3;
pub const BINOP_FLOORDIV: u8 = 4;
pub const BINOP_MOD: u8 = 5;
pub const BINOP_POW: u8 = 6;
pub const BINOP_MATMULT: u8 = 7;
pub const BINOP_BITAND: u8 = 8;
pub const BINOP_BITOR: u8 = 9;
pub const BINOP_BITXOR: u8 = 10;
pub const BINOP_LSHIFT: u8 = 11;
pub const BINOP_RSHIFT: u8 = 12;

pub const UNARY_POS: u8 = 0;
pub const UNARY_NEG: u8 = 1;
pub const UNARY_INVERT: u8 = 2;
pub const UNARY_NOT: u8 = 3;

pub const CMP_EQ: u8 = 0;
pub const CMP_NOTEQ: u8 = 1;
pub const CMP_LT: u8 = 2;
pub const CMP_LTE: u8 = 3;
pub const CMP_GT: u8 = 4;
pub const CMP_GTE: u8 = 5;
pub const CMP_IS: u8 = 6;
pub const CMP_ISNOT: u8 = 7;
pub const CMP_IN: u8 = 8;
pub const CMP_NOTIN: u8 = 9;

/// Returns `true` if the calling OS thread currently has a pending exception.
#[inline]
pub fn has_exc() -> bool {
    with_thread(|ts| ts.pending_exc.is_some())
}

/// Returns the calling thread's pending exception value (or `None`).
#[inline]
pub fn get_exc() -> PyVal {
    let exc = with_thread(|ts| ts.pending_exc);
    if let Some(e) = exc {
        crate::frame::attach_unwinding_frame(e);
        e
    } else {
        PyVal::NONE
    }
}

/// Clears any pending exception on the calling thread.
#[inline]
pub fn clear_exc() {
    let old = with_thread_mut(|ts| {
        ts.captured_tb.clear();
        ts.pending_exc.take()
    });
    if let Some(v) = old {
        dec_ref(v);
    }
}

/// Pushes an exception onto the calling thread's active handled-exception stack (`except` entry).
#[inline]
pub fn push_handled_exc(exc: PyVal) {
    crate::frame::attach_unwinding_frame(exc);
    crate::arena::inc_ref_val(exc);
    with_thread_mut(|ts| {
        ts.handled_exc_stack.push(exc);
    });
}

/// Pops the active handled exception from the calling thread's stack (`except` exit).
#[inline]
pub fn pop_handled_exc() {
    let popped = with_thread_mut(|ts| ts.handled_exc_stack.pop());
    if let Some(v) = popped {
        dec_ref(v);
    }
}

/// Resolves an exception value or class (for `raise exc` / `from cause`) into an exception instance.
fn coerce_exception_val(v: PyVal, err_msg: &str) -> Option<PyVal> {
    if let Some(id) = v.as_obj() {
        if crate::arena::with_obj(id, |o| matches!(o, PyObject::Exception(_))).unwrap_or(false) {
            return Some(v);
        }
        if let Some((cname, true)) = crate::arena::with_obj(id, |o| match o {
            PyObject::Class(c) => Some((c.name.clone(), c.is_exception)),
            _ => None,
        })
        .flatten()
        {
            let inst = crate::heap::alloc(PyObject::Exception(PyException::new(
                v,
                cname,
                Vec::new(),
                None,
            )));
            return Some(inst);
        }
        let native_coerce = crate::arena::with_obj(id, |o| match o {
            PyObject::NativeObj { attrs, .. } => attrs
                .iter()
                .find(|(k, _)| k == "__coerce_exception__")
                .map(|(_, m)| *m),
            _ => None,
        })
        .flatten();
        if let Some(m) = native_coerce {
            let coerced = call_value(m, &[], &[]);
            if !has_exc()
                && let Some(cid) = coerced.as_obj()
                && crate::arena::with_obj(cid, |o| matches!(o, PyObject::Exception(_)))
                    .unwrap_or(false)
            {
                return Some(coerced);
            }
        }
    }
    crate::heap::raise_msg("TypeError", err_msg);
    None
}

/// Sets a pending exception on the calling thread from `raise [exc]`.
pub fn raise_val(exc: Option<PyVal>) {
    raise_from(exc, None, false);
}

/// Sets a pending exception from `raise [exc [from cause]]`, handling:
/// - bare `raise` (re-raises active exception from `handled_exc_stack`),
/// - explicit `raise B from A` (`__cause__ = A`, `__suppress_context__ = True`),
/// - explicit `raise B from None` (`__cause__ = None`, `__suppress_context__ = True`),
/// - implicit `__context__` chaining when raising inside an active `except` handler,
/// - shadow-stack traceback capture & PEP 669 `RAISE` / `sys.settrace` `'exception'` hooks.
pub fn raise_from(exc: Option<PyVal>, cause: Option<PyVal>, has_cause: bool) {
    if let Some(v) = exc {
        let Some(inst) = coerce_exception_val(v, "exceptions must derive from BaseException")
        else {
            return;
        };
        let explicit_cause: Option<Option<PyVal>> = if has_cause {
            match cause {
                None => Some(None),
                Some(cv) if cv.is_none() => Some(None),
                Some(cv) => {
                    match coerce_exception_val(
                        cv,
                        "exception causes must derive from BaseException",
                    ) {
                        Some(cinst) => Some(Some(cinst)),
                        None => return,
                    }
                }
            }
        } else {
            None
        };
        crate::frame::attach_exception_on_raise(inst, explicit_cause, false);
        crate::arena::inc_ref_val(inst);
        let old = with_thread_mut(|ts| {
            if ts.captured_tb.is_empty() && !ts.tb_stack.is_empty() {
                ts.captured_tb = ts.tb_stack.clone();
            }
            ts.pending_exc.replace(inst)
        });
        if let Some(o) = old {
            dec_ref(o);
        }
        crate::frame::on_raise_event(inst);
    } else if !has_exc() {
        let active = with_thread(|ts| ts.handled_exc_stack.last().copied());
        if let Some(active_exc) = active {
            crate::frame::attach_exception_on_raise(active_exc, None, true);
            crate::arena::inc_ref_val(active_exc);
            let old = with_thread_mut(|ts| {
                if ts.captured_tb.is_empty() && !ts.tb_stack.is_empty() {
                    ts.captured_tb = ts.tb_stack.clone();
                }
                ts.pending_exc.replace(active_exc)
            });
            if let Some(o) = old {
                dec_ref(o);
            }
            crate::frame::on_raise_event(active_exc);
        } else {
            crate::heap::raise_msg("RuntimeError", "No active exception to reraise");
        }
    }
}

/// Checks if exception `exc` matches `exc_type` (single exception class, ForeignPyObj exception class, or tuple of classes).
pub fn exc_matches(exc: PyVal, exc_type: PyVal) -> bool {
    let Some((exc_cls, foreign_ty)) = exc.as_obj().and_then(|id| {
        crate::arena::with_obj(id, |o| match o {
            PyObject::Exception(e) => {
                let fty = e
                    .extra_attrs
                    .iter()
                    .find(|(k, _)| k == "_foreign_exc_type")
                    .map(|(_, v)| *v);
                Some((e.class, fty))
            }
            _ => None,
        })
        .flatten()
    }) else {
        return false;
    };

    pub(super) fn match_one(exc_cls: PyVal, foreign_ty: Option<PyVal>, target: PyVal) -> bool {
        if crate::heap::is_subclass_arena(exc_cls, target) {
            return true;
        }
        if let Some(fty) = foreign_ty
            && let Some(tid) = target.as_obj()
        {
            let sub_chk = crate::arena::with_obj(tid, |o| match o {
                PyObject::NativeObj { attrs, .. } => attrs
                    .iter()
                    .find(|(k, _)| k == "__subclasscheck__")
                    .map(|(_, m)| *m),
                _ => None,
            })
            .flatten();
            if let Some(chk) = sub_chk {
                let r = call_value(chk, &[fty], &[]);
                if has_exc() {
                    clear_exc();
                    return false;
                }
                return py_truthy(r);
            }
        }
        false
    }

    if let Some(tid) = exc_type.as_obj()
        && let Some(PyObject::Tuple(elts)) = &crate::arena::snap(tid)
    {
        return elts.iter().any(|&t| match_one(exc_cls, foreign_ty, t));
    }
    match_one(exc_cls, foreign_ty, exc_type)
}

/// Exact Python floor division toward `-inf` for `i64` (sets `ZeroDivisionError` if `b == 0`).
pub fn py_i64_floordiv(a: i64, b: i64) -> i64 {
    if b == 0 {
        {
            crate::heap::raise_msg("ZeroDivisionError", "integer division or modulo by zero");
        };
        return 0;
    }
    let q = a.wrapping_div(b);
    let r = a.wrapping_rem(b);
    if (r != 0) && ((r < 0) != (b < 0)) {
        q.wrapping_sub(1)
    } else {
        q
    }
}

/// Exact Python modulo toward `-inf` for `i64` (sets `ZeroDivisionError` if `b == 0`).
pub fn py_i64_mod(a: i64, b: i64) -> i64 {
    if b == 0 {
        {
            crate::heap::raise_msg("ZeroDivisionError", "integer modulo by zero");
        };
        return 0;
    }
    let r = a.wrapping_rem(b);
    if (r != 0) && ((r < 0) != (b < 0)) {
        r.wrapping_add(b)
    } else {
        r
    }
}

fn bigint_div_floor(a: &BigInt, b: &BigInt) -> BigInt {
    let q = a / b;
    let r = a % b;
    if !r.is_zero() && (r.is_negative() != b.is_negative()) {
        q - 1
    } else {
        q
    }
}

fn bigint_mod_floor(a: &BigInt, b: &BigInt) -> BigInt {
    let r = a % b;
    if !r.is_zero() && (r.is_negative() != b.is_negative()) {
        r + b
    } else {
        r
    }
}

/// Evaluates Python truthiness `bool(v)` (honoring `__bool__` and `__len__` on instances).
pub fn py_truthy(v: PyVal) -> bool {
    if v.is_none() {
        return false;
    }
    if let Some(b) = v.as_bool() {
        return b;
    }
    if let Some(n) = v.as_inline_int() {
        return n != 0;
    }
    if let Some(f) = v.as_float() {
        return f != 0.0;
    }
    let Some(id) = v.as_obj() else {
        return false;
    };

    enum T {
        Val(bool),
        Inst(PyVal),
        Custom(PyVal, bool, bool),
        View(ObjId),
    }
    // Single per-object read (zero lock for immutable str/bytes/tuple/bigint).
    let t = crate::arena::with_obj(id, |o| match o {
        PyObject::Instance(inst) => T::Inst(inst.class),
        PyObject::NativeObj { attrs, .. } => {
            if let Some((_, m)) = attrs.iter().find(|(k, _)| k == "__bool__") {
                T::Custom(*m, true, true)
            } else if let Some((_, m)) = attrs.iter().find(|(k, _)| k == "__len__") {
                T::Custom(*m, false, true)
            } else {
                T::Val(true)
            }
        }
        PyObject::BigInt(bi) => T::Val(!bi.is_zero()),
        PyObject::Complex(r, i) => T::Val(*r != 0.0 || *i != 0.0),
        PyObject::Str(s) => T::Val(!s.is_empty()),
        PyObject::Bytes(b) => T::Val(!b.is_empty()),
        PyObject::List(xs) => T::Val(!xs.is_empty()),
        PyObject::Tuple(xs) => T::Val(!xs.is_empty()),
        PyObject::Dict(d) => T::Val(!d.is_empty()),
        PyObject::Set(s) => T::Val(!s.is_empty()),
        PyObject::DictView { dict_id, .. } => T::View(*dict_id),
        PyObject::Range { start, stop, step } => T::Val(range_len(*start, *stop, *step) > 0),
        _ => T::Val(true),
    })
    .unwrap_or(T::Val(true));

    let (method, is_bool, bound) = match t {
        T::Val(b) => return b,
        T::View(did) => {
            return crate::arena::with_obj(
                did,
                |o| matches!(o, PyObject::Dict(d) if !d.is_empty()),
            )
            .unwrap_or(false);
        }
        T::Inst(cls) => {
            if let Some(m) = crate::heap::class_lookup_arena(cls, "__bool__") {
                (m, true, false)
            } else if let Some(m) = crate::heap::class_lookup_arena(cls, "__len__") {
                (m, false, false)
            } else {
                return true;
            }
        }
        T::Custom(m, b, bound) => (m, b, bound),
    };
    let res = if bound {
        call_value(method, &[], &[])
    } else {
        call_value(method, &[v], &[])
    };
    if has_exc() {
        return false;
    }
    if is_bool {
        res.as_bool().unwrap_or(true)
    } else {
        crate::heap::as_i64(res).unwrap_or(1) != 0
    }
}

/// Computes `len(range(start, stop, step))` matching CPython exactly.
pub fn range_len(start: i64, stop: i64, step: i64) -> i64 {
    if step > 0 && start < stop {
        1 + (stop - 1 - start) / step
    } else if step < 0 && start > stop {
        1 + (start - 1 - stop) / (-step)
    } else {
        0
    }
}

/// Evaluates `len(v)` (calling `__len__` on instances and NativeObjs).
pub fn py_len(v: PyVal) -> Option<i64> {
    enum L {
        Val(Option<i64>),
        Inst(PyVal),
        Custom(PyVal),
        View(ObjId),
    }
    let id = v.as_obj()?;
    let l = crate::arena::with_obj(id, |o| match o {
        PyObject::Instance(inst) => L::Inst(inst.class),
        PyObject::Class(c) => L::Inst(c.metaclass),
        PyObject::NativeObj {
            type_name,
            attrs,
            payload,
        } => {
            if type_name == "memoryview"
                && let Some(v) = payload.0.downcast_ref::<crate::hooks::PyBufferView>()
            {
                L::Val(Some(v.shape.first().copied().unwrap_or(0) as i64))
            } else if type_name == "NdTensor"
                && let Some(t) = payload.0.downcast_ref::<crate::dlpack::NdTensorPayload>()
            {
                L::Val(Some(t.shape.first().copied().unwrap_or(0) as i64))
            } else {
                match attrs.iter().find(|(k, _)| k == "__len__") {
                    Some((_, m)) => L::Custom(*m),
                    None => L::Val(None),
                }
            }
        }
        PyObject::Str(s) => L::Val(Some(s.char_len() as i64)),
        PyObject::Bytes(b) => L::Val(Some(b.len() as i64)),
        PyObject::List(xs) => L::Val(Some(xs.len() as i64)),
        PyObject::Tuple(xs) => L::Val(Some(xs.len() as i64)),
        PyObject::Dict(d) => L::Val(Some(d.len() as i64)),
        PyObject::Set(s) => L::Val(Some(s.len() as i64)),
        PyObject::DictView { dict_id, .. } => L::View(*dict_id),
        PyObject::Range { start, stop, step } => L::Val(Some(range_len(*start, *stop, *step))),
        _ => L::Val(None),
    })?;
    let (method, bound) = match l {
        L::Val(r) => return r,
        L::View(did) => {
            return Some(
                crate::arena::with_obj(did, |o| match o {
                    PyObject::Dict(d) => d.len() as i64,
                    _ => 0,
                })
                .unwrap_or(0),
            );
        }
        L::Inst(cls) => (crate::heap::class_lookup_arena(cls, "__len__")?, false),
        L::Custom(m) => (m, true),
    };
    let res = if bound {
        call_value(method, &[], &[])
    } else {
        call_value(method, &[v], &[])
    };
    if has_exc() {
        return None;
    }
    crate::heap::as_i64(res)
}

/// Dynamic binary operator with full Python semantics, BigInt auto-promotion, and reflected dunder dispatch.
pub fn py_binop(op: u8, lhs: PyVal, rhs: PyVal) -> PyVal {
    // 1. User instance forward & reflected dunder dispatch (`__add__`, `__radd__`, `NotImplemented`).
    let (dunder_name, rdunder_name) = match op {
        BINOP_ADD => ("__add__", "__radd__"),
        BINOP_SUB => ("__sub__", "__rsub__"),
        BINOP_MUL => ("__mul__", "__rmul__"),
        BINOP_DIV => ("__truediv__", "__rtruediv__"),
        BINOP_FLOORDIV => ("__floordiv__", "__rfloordiv__"),
        BINOP_MOD => ("__mod__", "__rmod__"),
        BINOP_POW => ("__pow__", "__rpow__"),
        BINOP_MATMULT => ("__matmul__", "__rmatmul__"),
        BINOP_BITAND => ("__and__", "__rand__"),
        BINOP_BITOR => ("__or__", "__ror__"),
        BINOP_BITXOR => ("__xor__", "__rxor__"),
        BINOP_LSHIFT => ("__lshift__", "__rlshift__"),
        BINOP_RSHIFT => ("__rshift__", "__rrshift__"),
        _ => ("", ""),
    };

    // 0. NativeObj forward & reflected dunder dispatch (`Path / "sub"`, `Counter + Counter`, `Fraction + Fraction`, etc.).
    let (nat_lm, nat_rm) = {
        let lm = lhs.as_obj().and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::NativeObj { attrs, .. } => attrs
                    .iter()
                    .find(|(k, _)| k == dunder_name)
                    .map(|(_, v)| *v),
                _ => None,
            }))
            .flatten()
        });
        let rm = rhs.as_obj().and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::NativeObj { attrs, .. } => attrs
                    .iter()
                    .find(|(k, _)| k == rdunder_name)
                    .map(|(_, v)| *v),
                _ => None,
            }))
            .flatten()
        });
        (lm, rm)
    };
    if let Some(m) = nat_lm {
        let r = call_value(m, &[rhs], &[]);
        if has_exc() {
            return PyVal::NONE;
        }
        if !crate::heap::is_not_implemented_val(r) {
            return r;
        }
    }
    if let Some(m) = nat_rm {
        let r = call_value(m, &[lhs], &[]);
        if has_exc() {
            return PyVal::NONE;
        }
        if !crate::heap::is_not_implemented_val(r) {
            return r;
        }
    }

    let (lhs_cls, rhs_cls, lhs_method, rhs_rmethod, rhs_is_strict_sub) = {
        let lc = lhs.as_obj().and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::Instance(inst) => Some((inst.class, true)),
                PyObject::Class(c) => Some((c.metaclass, false)),
                _ => None,
            }))
            .flatten()
        });
        let rc = rhs.as_obj().and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::Instance(inst) => Some((inst.class, true)),
                PyObject::Class(c) => Some((c.metaclass, false)),
                _ => None,
            }))
            .flatten()
        });
        let lm = lc.and_then(|(c, _)| crate::heap::class_lookup_arena(c, dunder_name));
        let rm = rc.and_then(|(c, _)| crate::heap::class_lookup_arena(c, rdunder_name));
        let lc_is_inst = lc.is_some_and(|(_, is_i)| is_i);
        let rc_is_inst = rc.is_some_and(|(_, is_i)| is_i);
        let strict_sub = match (lc, rc) {
            (Some((l, _)), Some((r, _))) if l != r => {
                crate::heap::is_subclass_arena(r, l)
                    && rm.is_some()
                    && crate::heap::class_lookup_arena(l, rdunder_name) != rm
            }
            _ => false,
        };
        let eff_lc = if lc_is_inst || lm.is_some() {
            lc.map(|(c, _)| c)
        } else {
            None
        };
        let eff_rc = if rc_is_inst || rm.is_some() {
            rc.map(|(c, _)| c)
        } else {
            None
        };
        (eff_lc, eff_rc, lm, rm, strict_sub)
    };

    // PEP 604: `X | Y` on classes / None produces a union type when no custom metaclass `__or__` matched.
    if op == BINOP_BITOR && lhs_method.is_none() && rhs_rmethod.is_none() {
        let lhs_is_cls = lhs.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
        });
        let rhs_is_cls = rhs.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
        });
        if (lhs_is_cls && (rhs_is_cls || rhs.is_none())) || (lhs.is_none() && rhs_is_cls) {
            return make_pep604_union(lhs, rhs);
        }
    }

    if lhs_cls.is_some() || rhs_cls.is_some() {
        let mut tried_r = false;
        // CPython rule: if type(rhs) is a strict subclass of type(lhs) and overrides __r<op>__, try it FIRST!
        if rhs_is_strict_sub && let Some(rm) = rhs_rmethod {
            tried_r = true;
            let r = call_value(rm, &[rhs, lhs], &[]);
            if has_exc() {
                return PyVal::NONE;
            }
            if !crate::heap::is_not_implemented_val(r) {
                return r;
            }
        }
        if let Some(lm) = lhs_method {
            let r = call_value(lm, &[lhs, rhs], &[]);
            if has_exc() {
                return PyVal::NONE;
            }
            if !crate::heap::is_not_implemented_val(r) {
                return r;
            }
        }
        if !tried_r && let Some(rm) = rhs_rmethod {
            let r = call_value(rm, &[rhs, lhs], &[]);
            if has_exc() {
                return PyVal::NONE;
            }
            if !crate::heap::is_not_implemented_val(r) {
                return r;
            }
        }
        // Both returned NotImplemented (or neither defined the op) -> TypeError!
        return crate::heap::raise_msg(
            "TypeError",
            "unsupported operand type(s) for binary operator",
        );
    }

    // 2. Fast inline int + inline int path!
    if let (Some(a), Some(b)) = (
        lhs.as_inline_int().or_else(|| lhs.as_bool().map(i64::from)),
        rhs.as_inline_int().or_else(|| rhs.as_bool().map(i64::from)),
    ) {
        match op {
            BINOP_ADD => {
                if let Some(r) = a.checked_add(b)
                    && let Some(v) = PyVal::try_from_inline_int(r)
                {
                    return v;
                }
            }
            BINOP_SUB => {
                if let Some(r) = a.checked_sub(b)
                    && let Some(v) = PyVal::try_from_inline_int(r)
                {
                    return v;
                }
            }
            BINOP_MUL => {
                if let Some(r) = a.checked_mul(b)
                    && let Some(v) = PyVal::try_from_inline_int(r)
                {
                    return v;
                }
            }
            BINOP_DIV => {
                if b == 0 {
                    return crate::heap::raise_msg("ZeroDivisionError", "division by zero");
                }
                return PyVal::from_float((a as f64) / (b as f64));
            }
            BINOP_FLOORDIV => {
                if b == 0 {
                    return crate::heap::raise_msg(
                        "ZeroDivisionError",
                        "integer division or modulo by zero",
                    );
                }
                let q = py_i64_floordiv(a, b);
                return crate::heap::make_int(q);
            }
            BINOP_MOD => {
                if b == 0 {
                    return crate::heap::raise_msg("ZeroDivisionError", "integer modulo by zero");
                }
                let r = py_i64_mod(a, b);
                return crate::heap::make_int(r);
            }
            BINOP_BITAND => return crate::heap::make_int(a & b),
            BINOP_BITOR => return crate::heap::make_int(a | b),
            BINOP_BITXOR => return crate::heap::make_int(a ^ b),
            _ => {}
        }
    }

    // 3. General BigInt / Float / Complex / Str / List / Tuple / Set / Dict operations.
    let res = (|| {
        // Exact arbitrary-precision integer arithmetic (`int` / `bool` / `BigInt`).
        if let (Some(a), Some(b)) = (crate::heap::as_bigint(lhs), crate::heap::as_bigint(rhs))
            && !lhs.is_float()
            && !rhs.is_float()
        {
            return match op {
                BINOP_ADD => crate::heap::make_bigint(a + b),
                BINOP_SUB => crate::heap::make_bigint(a - b),
                BINOP_MUL => crate::heap::make_bigint(a * b),
                BINOP_DIV => {
                    if b.is_zero() {
                        crate::heap::raise_msg("ZeroDivisionError", "division by zero")
                    } else {
                        PyVal::from_float(
                            a.to_f64().unwrap_or(f64::INFINITY)
                                / b.to_f64().unwrap_or(f64::INFINITY),
                        )
                    }
                }
                BINOP_FLOORDIV => {
                    if b.is_zero() {
                        crate::heap::raise_msg(
                            "ZeroDivisionError",
                            "integer division or modulo by zero",
                        )
                    } else {
                        crate::heap::make_bigint(bigint_div_floor(&a, &b))
                    }
                }
                BINOP_MOD => {
                    if b.is_zero() {
                        crate::heap::raise_msg("ZeroDivisionError", "integer modulo by zero")
                    } else {
                        crate::heap::make_bigint(bigint_mod_floor(&a, &b))
                    }
                }
                BINOP_POW => {
                    if b.is_negative() {
                        let af = a.to_f64().unwrap_or(0.0);
                        let bf = b.to_f64().unwrap_or(0.0);
                        if af == 0.0 {
                            crate::heap::raise_msg(
                                "ZeroDivisionError",
                                "0.0 cannot be raised to a negative power",
                            )
                        } else {
                            PyVal::from_float(af.powf(bf))
                        }
                    } else if let Some(exp) = b.to_u32() {
                        crate::heap::make_bigint(a.pow(exp))
                    } else {
                        crate::heap::raise_msg("OverflowError", "exponent too large")
                    }
                }
                BINOP_BITAND => crate::heap::make_bigint(a & b),
                BINOP_BITOR => crate::heap::make_bigint(a | b),
                BINOP_BITXOR => crate::heap::make_bigint(a ^ b),
                BINOP_LSHIFT => {
                    if b.is_negative() {
                        crate::heap::raise_msg("ValueError", "negative shift count")
                    } else if let Some(sh) = b.to_usize() {
                        crate::heap::make_bigint(a << sh)
                    } else {
                        crate::heap::raise_msg("OverflowError", "shift count too large")
                    }
                }
                BINOP_RSHIFT => {
                    if b.is_negative() {
                        crate::heap::raise_msg("ValueError", "negative shift count")
                    } else if let Some(sh) = b.to_usize() {
                        crate::heap::make_bigint(a >> sh)
                    } else {
                        crate::heap::make_int(if a.is_negative() { -1 } else { 0 })
                    }
                }
                _ => crate::heap::raise_msg("TypeError", "unsupported operand type(s)"),
            };
        }

        // Float / mixed numeric arithmetic.
        if (lhs.is_float() || rhs.is_float())
            && let (Some(a), Some(b)) = (crate::heap::as_f64(lhs), crate::heap::as_f64(rhs))
        {
            return match op {
                BINOP_ADD => PyVal::from_float(a + b),
                BINOP_SUB => PyVal::from_float(a - b),
                BINOP_MUL => PyVal::from_float(a * b),
                BINOP_DIV => {
                    if b == 0.0 {
                        crate::heap::raise_msg("ZeroDivisionError", "float division by zero")
                    } else {
                        PyVal::from_float(a / b)
                    }
                }
                BINOP_FLOORDIV => {
                    if b == 0.0 {
                        crate::heap::raise_msg("ZeroDivisionError", "float floor division by zero")
                    } else {
                        PyVal::from_float((a / b).floor())
                    }
                }
                BINOP_MOD => {
                    if b == 0.0 {
                        crate::heap::raise_msg("ZeroDivisionError", "float modulo")
                    } else {
                        let q = (a / b).floor();
                        PyVal::from_float(a - q * b)
                    }
                }
                BINOP_POW => PyVal::from_float(a.powf(b)),
                _ => crate::heap::raise_msg("TypeError", "unsupported float operand"),
            };
        }

        // Complex arithmetic.
        let as_complex = |v: PyVal| -> Option<(f64, f64)> {
            if let Some(id) = v.as_obj()
                && let Some(PyObject::Complex(r, i)) = &crate::arena::snap(id)
            {
                return Some((*r, *i));
            }
            crate::heap::as_f64(v).map(|r| (r, 0.0))
        };
        let lhs_is_complex = lhs.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Complex(_, _))).unwrap_or(false)
        });
        let rhs_is_complex = rhs.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Complex(_, _))).unwrap_or(false)
        });
        if (lhs_is_complex || rhs_is_complex)
            && let (Some((ar, ai)), Some((br, bi))) = (as_complex(lhs), as_complex(rhs))
        {
            return match op {
                BINOP_ADD => crate::heap::alloc(PyObject::Complex(ar + br, ai + bi)),
                BINOP_SUB => crate::heap::alloc(PyObject::Complex(ar - br, ai - bi)),
                BINOP_MUL => {
                    crate::heap::alloc(PyObject::Complex(ar * br - ai * bi, ar * bi + ai * br))
                }
                BINOP_DIV => {
                    let denom = br * br + bi * bi;
                    if denom == 0.0 {
                        crate::heap::raise_msg("ZeroDivisionError", "complex division by zero")
                    } else {
                        crate::heap::alloc(PyObject::Complex(
                            (ar * br + ai * bi) / denom,
                            (ai * br - ar * bi) / denom,
                        ))
                    }
                }
                _ => crate::heap::raise_msg("TypeError", "unsupported complex operation"),
            };
        }

        // String concatenation & repetition (`"a" + "b"`, `"a" * 3`, `3 * "a"`).
        let lhs_obj = lhs.as_obj().and_then(crate::arena::snap);
        let rhs_obj = rhs.as_obj().and_then(crate::arena::snap);

        match (op, lhs_obj, rhs_obj) {
            (BINOP_ADD, Some(PyObject::Str(a)), Some(PyObject::Str(b))) => {
                crate::heap::make_pystr(a.concat(&b))
            }
            (BINOP_MUL, Some(PyObject::Str(s)), _) if crate::heap::as_i64(rhs).is_some() => {
                let n = crate::heap::as_i64(rhs).unwrap_or(0).max(0) as usize;
                crate::heap::make_pystr(s.repeat(n))
            }
            (BINOP_MUL, _, Some(PyObject::Str(s))) if crate::heap::as_i64(lhs).is_some() => {
                let n = crate::heap::as_i64(lhs).unwrap_or(0).max(0) as usize;
                crate::heap::make_pystr(s.repeat(n))
            }
            (BINOP_MOD, Some(PyObject::Str(_)), _) => {
                // Handled below via re-entrancy-safe `fmt::py_printf_format`.
                PyVal::STOP_ITER
            }
            (BINOP_ADD, Some(PyObject::Bytes(mut a)), Some(PyObject::Bytes(b))) => {
                a.extend_from_slice(&b);
                crate::heap::alloc(PyObject::Bytes(a))
            }
            (BINOP_MUL, Some(PyObject::Bytes(bs)), _) if crate::heap::as_i64(rhs).is_some() => {
                let n = crate::heap::as_i64(rhs).unwrap_or(0).max(0) as usize;
                crate::heap::alloc(PyObject::Bytes(bs.repeat(n)))
            }
            (BINOP_MUL, _, Some(PyObject::Bytes(bs))) if crate::heap::as_i64(lhs).is_some() => {
                let n = crate::heap::as_i64(lhs).unwrap_or(0).max(0) as usize;
                crate::heap::alloc(PyObject::Bytes(bs.repeat(n)))
            }
            (BINOP_ADD, Some(PyObject::List(a)), Some(PyObject::List(b))) => {
                let res = a.concat_with(&b, |bi| crate::heap::alloc(PyObject::BigInt(bi)));
                crate::heap::alloc_pylist(res)
            }
            (BINOP_MUL, Some(PyObject::List(xs)), _) if crate::heap::as_i64(rhs).is_some() => {
                let n = crate::heap::as_i64(rhs).unwrap_or(0).max(0) as usize;
                crate::heap::alloc_pylist(xs.repeat(n))
            }
            (BINOP_MUL, _, Some(PyObject::List(xs))) if crate::heap::as_i64(lhs).is_some() => {
                let n = crate::heap::as_i64(lhs).unwrap_or(0).max(0) as usize;
                crate::heap::alloc_pylist(xs.repeat(n))
            }
            (BINOP_ADD, Some(PyObject::Tuple(mut a)), Some(PyObject::Tuple(b))) => {
                a.extend(b);
                crate::heap::alloc(PyObject::Tuple(a))
            }
            (BINOP_MUL, Some(PyObject::Tuple(xs)), _) if crate::heap::as_i64(rhs).is_some() => {
                let n = crate::heap::as_i64(rhs).unwrap_or(0).max(0) as usize;
                let mut out = Vec::with_capacity(xs.len().saturating_mul(n));
                for _ in 0..n {
                    out.extend_from_slice(&xs);
                }
                crate::heap::alloc(PyObject::Tuple(out))
            }
            (BINOP_MUL, _, Some(PyObject::Tuple(xs))) if crate::heap::as_i64(lhs).is_some() => {
                let n = crate::heap::as_i64(lhs).unwrap_or(0).max(0) as usize;
                let mut out = Vec::with_capacity(xs.len().saturating_mul(n));
                for _ in 0..n {
                    out.extend_from_slice(&xs);
                }
                crate::heap::alloc(PyObject::Tuple(out))
            }
            (BINOP_BITOR, Some(PyObject::Dict(_)), Some(PyObject::Dict(_)))
            | (
                BINOP_BITOR | BINOP_BITAND | BINOP_SUB | BINOP_BITXOR,
                Some(PyObject::Set(_)),
                Some(PyObject::Set(_)),
            )
            | (
                BINOP_BITOR | BINOP_BITAND | BINOP_SUB | BINOP_BITXOR,
                Some(PyObject::DictView {
                    kind: DictViewKind::Keys | DictViewKind::Items,
                    ..
                }),
                _,
            )
            | (
                BINOP_BITOR | BINOP_BITAND | BINOP_SUB | BINOP_BITXOR,
                _,
                Some(PyObject::DictView {
                    kind: DictViewKind::Keys | DictViewKind::Items,
                    ..
                }),
            ) => {
                // Handled below using O(N) hash operations without holding `RUNTIME` borrow!
                PyVal::STOP_ITER
            }
            (BINOP_ADD, Some(PyObject::Str(_)), _) => crate::heap::raise_msg(
                "TypeError",
                format!(
                    "can only concatenate str (not \"{}\") to str",
                    fmt::py_type_name(rhs)
                ),
            ),
            _ => crate::heap::raise_msg(
                "TypeError",
                "unsupported operand type(s) for binary operator",
            ),
        }
    })();

    // Finish Str `%`, Dict `|`, Set `|`, `&`, `-`, `^`, and DictView set algebra without holding lock.
    if !res.is_stop_iter() {
        return res;
    }

    if op == BINOP_MOD {
        return fmt::py_printf_format(lhs, rhs);
    }

    enum SetOrDict {
        Dict(ObjId, ObjId),
        Set(ObjId, ObjId),
        ViewSetLike,
    }
    let sd = (|| {
        let (aid, bid) = (lhs.as_obj(), rhs.as_obj());
        let kind_of = |id: Option<ObjId>| {
            id.and_then(|i| {
                crate::arena::with_obj(i, |o| match o {
                    PyObject::Dict(_) => 1u8,
                    PyObject::Set(_) => 2u8,
                    _ => 0u8,
                })
            })
            .unwrap_or(0)
        };
        match (kind_of(aid), kind_of(bid)) {
            (1, 1) => Some(SetOrDict::Dict(aid?, bid?)),
            (2, 2) => Some(SetOrDict::Set(aid?, bid?)),
            _ => Some(SetOrDict::ViewSetLike),
        }
    })();

    match sd {
        Some(SetOrDict::Dict(aid, bid)) => {
            let base = crate::arena::with_obj(aid, |o| match o {
                PyObject::Dict(a) => a.clone(),
                _ => crate::dict_storage::PyDict::new(),
            })
            .unwrap_or_default();
            let out = crate::heap::alloc(PyObject::Dict(base));
            let b_pairs = crate::arena::with_obj(bid, |o| match o {
                PyObject::Dict(b) => b.pairs_vec(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
            if let Some(oid) = out.as_obj() {
                for (k, v) in b_pairs {
                    if dict_storage::dict_set(oid, k, v).is_err() {
                        return PyVal::NONE;
                    }
                }
            }
            out
        }
        Some(SetOrDict::Set(aid, bid)) => dict_storage::set_binop(op, aid, bid),
        Some(SetOrDict::ViewSetLike) => {
            let Some(sa) = dict_storage::materialize_as_set(lhs) else {
                return PyVal::NONE;
            };
            let Some(sb) = dict_storage::materialize_as_set(rhs) else {
                return PyVal::NONE;
            };
            dict_storage::set_binop(op, sa, sb)
        }
        None => PyVal::NONE,
    }
}
