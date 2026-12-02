//! Core Python runtime operations: arithmetic, comparisons, indexing/slicing, iteration,
//! unpacking, attributes, dunder dispatch, and re-entrancy-safe dynamic calls.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::builtins;
use crate::coro;
use crate::dict_storage::{self, DictViewKind};
use crate::fmt;
use crate::gc;
use crate::heap::{
    BuiltinMethodKind, BuiltinType, CompiledThunk, PyException, PyFunc, PyGenKind, PyInstance,
    PyIter, PyObject, dec_ref, with_rt, with_thread, with_thread_mut,
};
use crate::object_model;
use crate::val::{ObjId, PyVal};

// Opcode numeric tags shared between `pyc-codegen` and `pyc-rt/src/ffi.rs`.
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

    fn match_one(exc_cls: PyVal, foreign_ty: Option<PyVal>, target: PyVal) -> bool {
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

/// Collects any Python iterable into a `Vec<PyVal>`.
pub fn collect_iterable(obj: PyVal) -> Vec<PyVal> {
    let it = py_get_iter(obj);
    if has_exc() {
        return Vec::new();
    }
    let mut out = Vec::new();
    loop {
        let v = py_iter_next(it);
        if has_exc() || v.is_stop_iter() {
            break;
        }
        out.push(v);
    }
    out
}

/// Unpacks element at signed `idx` (supports negative indexing from end).
pub fn py_unpack_get(seq: PyVal, idx: i64) -> PyVal {
    let Some(sid) = seq.as_obj() else {
        return crate::heap::raise_msg("TypeError", "cannot unpack non-iterable");
    };
    enum Got {
        Val(PyVal),
        ListAt(usize),
        Short,
        NotSeq,
    }
    let got = crate::arena::with_obj(sid, |o| match o {
        PyObject::List(pl) => {
            let len = pl.len() as i64;
            let actual = if idx < 0 { len + idx } else { idx };
            if actual >= 0 && actual < len {
                Got::ListAt(actual as usize)
            } else {
                Got::Short
            }
        }
        PyObject::Tuple(xs) => {
            let len = xs.len() as i64;
            let actual = if idx < 0 { len + idx } else { idx };
            if actual >= 0 && actual < len {
                Got::Val(xs[actual as usize])
            } else {
                Got::Short
            }
        }
        _ => Got::NotSeq,
    })
    .unwrap_or(Got::NotSeq);
    match got {
        Got::Val(v) => v,
        Got::ListAt(i) => crate::heap::list_get(sid, i).unwrap_or(PyVal::NONE),
        Got::Short => crate::heap::raise_msg("ValueError", "not enough values to unpack"),
        Got::NotSeq => crate::heap::raise_msg("TypeError", "cannot unpack object"),
    }
}

/// Materializes iterable into a list slice `[before .. len - after]`.
pub fn py_unpack_slice(val: PyVal, before: i64, after: i64) -> PyVal {
    let items = collect_iterable(val);
    if has_exc() {
        return PyVal::NONE;
    }
    let b = before.max(0) as usize;
    let a = after.max(0) as usize;
    if b + a > items.len() {
        return crate::heap::raise_msg("ValueError", "not enough values to unpack");
    }
    let end = items.len() - a;
    crate::heap::make_list(items[b..end].to_vec())
}

/// Attribute read (`getattr(obj, name)`).
/// Zero-sized stand-in for [`crate::heap::RuntimeState`] whose allocation helpers use only the
/// lock-free arena entry points; global runtime state is read lazily (and briefly) on cold paths.
struct LockFreeRt;

impl LockFreeRt {
    #[inline]
    fn alloc(&self, obj: PyObject) -> PyVal {
        crate::heap::alloc(obj)
    }

    #[inline]
    fn make_str(&self, s: impl Into<String>) -> PyVal {
        crate::heap::make_str(s)
    }

    #[inline]
    fn make_int(&self, i: i64) -> PyVal {
        crate::heap::make_int(i)
    }

    #[inline]
    fn raise_msg(&self, name: &str, msg: impl Into<String>) -> PyVal {
        crate::heap::raise_msg(name, msg)
    }

    #[inline]
    fn type_of(&self, v: PyVal) -> PyVal {
        with_rt(|rt| rt.type_of(v))
    }
}

pub fn py_getattr(obj: PyVal, name: &str) -> PyVal {
    enum FastDispatch {
        Instance(ObjId),
        Class(ObjId),
        Super {
            start_type: PyVal,
            sobj: PyVal,
            obj_type: PyVal,
        },
        Property(ObjId),
        NativeObj(ObjId),
        Other,
    }

    let dispatch = (|| {
        let Some(oid) = obj.as_obj() else {
            return FastDispatch::Other;
        };
        (crate::arena::with_obj(oid, |__o| match __o {
            PyObject::Instance(_) => FastDispatch::Instance(oid),
            PyObject::Class(_) => FastDispatch::Class(oid),
            PyObject::Super {
                start_type,
                obj: sobj,
                obj_type,
            } => FastDispatch::Super {
                start_type: *start_type,
                sobj: *sobj,
                obj_type: *obj_type,
            },
            PyObject::Property { .. } => FastDispatch::Property(oid),
            PyObject::NativeObj { .. } => FastDispatch::NativeObj(oid),
            _ => FastDispatch::Other,
        }))
        .unwrap_or(FastDispatch::Other)
    })();

    match dispatch {
        FastDispatch::Instance(oid) => return object_model::instance_getattr(obj, oid, name),
        FastDispatch::Class(cid) => return object_model::class_getattr(obj, cid, name),
        FastDispatch::Super {
            start_type,
            sobj,
            obj_type,
        } => return object_model::super_getattr(start_type, sobj, obj_type, name),
        FastDispatch::Property(pid) => return object_model::property_getattr(obj, pid, name),
        FastDispatch::NativeObj(nid) => {
            if name == "__class__" {
                return with_rt(|rt| rt.type_of(obj));
            }
            let (found, dyn_ga, tname) = (crate::arena::with_obj(nid, |__o| match __o {
                PyObject::NativeObj {
                    type_name, attrs, ..
                } => {
                    let f = attrs.iter().find(|(k, _)| k == name).map(|(_, v)| *v);
                    let ga = attrs
                        .iter()
                        .find(|(k, _)| k == "__getattr__")
                        .map(|(_, v)| *v);
                    (f, ga, type_name.clone())
                }
                _ => (None, None, String::new()),
            }))
            .unwrap_or((None, None, String::new()));
            if let Some(v) = found {
                return v;
            }
            if let Some(ga) = dyn_ga {
                let nval = crate::heap::make_str(name);
                return call_value(ga, &[nval], &[]);
            }
            return crate::heap::raise_msg(
                "AttributeError",
                format!("'{tname}' object has no attribute '{name}'"),
            );
        }
        FastDispatch::Other => {}
    }

    if name != "__class__"
        && name != "__dict__"
        && let Some(oid) = obj.as_obj()
    {
        let module_hit = crate::arena::with_obj(oid, |o| match o {
            PyObject::Module { name: mname, attrs } => {
                Some(attrs.get(name).ok_or_else(|| mname.clone()))
            }
            _ => None,
        })
        .flatten();
        match module_hit {
            Some(Ok(v)) => return v,
            Some(Err(mname)) => {
                return crate::heap::raise_msg(
                    "AttributeError",
                    format!("module '{mname}' has no attribute '{name}'"),
                );
            }
            None => {}
        }
    }

    (|rt: &LockFreeRt| {
        if name == "__class__" {
            return rt.type_of(obj);
        }
        let Some(oid) = obj.as_obj() else {
            if let Some(f) = obj.as_float() {
                match name {
                    "real" => return obj,
                    "imag" => return PyVal::from_float(0.0),
                    "conjugate" => {
                        return rt.alloc(PyObject::NativeFn {
                            name: "conjugate".to_owned(),
                            func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
                                PyVal::from_float(f)
                            })),
                        });
                    }
                    "is_integer" => {
                        return rt.alloc(PyObject::NativeFn {
                            name: "is_integer".to_owned(),
                            func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
                                PyVal::from_bool(f.is_finite() && f.fract() == 0.0)
                            })),
                        });
                    }
                    "as_integer_ratio" => {
                        return rt.alloc(PyObject::NativeFn {
                            name: "as_integer_ratio".to_owned(),
                            func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
                                if f.is_nan() {
                                    return crate::heap::raise_msg(
                                        "ValueError",
                                        "cannot convert NaN to integer ratio",
                                    );
                                }
                                if f.is_infinite() {
                                    return crate::heap::raise_msg(
                                        "OverflowError",
                                        "cannot convert Infinity to integer ratio",
                                    );
                                }
                                if f == 0.0 {
                                    return crate::heap::alloc(PyObject::Tuple(vec![
                                        crate::heap::make_int(0),
                                        crate::heap::make_int(1),
                                    ]));
                                }
                                let bits = f.to_bits();
                                let neg = (bits >> 63) != 0;
                                let raw_exp = ((bits >> 52) & 0x7FF) as i32;
                                let raw_frac = bits & 0x000F_FFFF_FFFF_FFFF;
                                let (mut mant, mut exp) = if raw_exp == 0 {
                                    (raw_frac, -1074i32)
                                } else {
                                    (raw_frac | (1u64 << 52), raw_exp - 1075)
                                };
                                let tz = mant.trailing_zeros();
                                mant >>= tz;
                                exp += tz as i32;
                                let (num_bi, den_bi) = if exp >= 0 {
                                    let mut n = BigInt::from(mant) << (exp as usize);
                                    if neg {
                                        n = -n;
                                    }
                                    (n, BigInt::from(1u8))
                                } else {
                                    let mut n = BigInt::from(mant);
                                    if neg {
                                        n = -n;
                                    }
                                    (n, BigInt::from(1u8) << ((-exp) as usize))
                                };
                                crate::heap::alloc(PyObject::Tuple(vec![
                                    crate::heap::make_bigint(num_bi),
                                    crate::heap::make_bigint(den_bi),
                                ]))
                            })),
                        });
                    }
                    _ => {}
                }
            }
            return rt.raise_msg(
                "AttributeError",
                format!("object has no attribute '{name}'"),
            );
        };

        #[allow(clippy::large_enum_variant)]
        enum AttrRes {
            Val(PyVal),
            Str(String),
            Alloc(PyObject),
            Err(String),
        }

        let res = match &crate::arena::shallow_snap(oid) {
            Some(PyObject::Func(pf)) => match name {
                "__name__" => AttrRes::Str(pf.name.clone()),
                "__qualname__" => AttrRes::Str(pf.qualname.clone()),
                "__doc__" => match &pf.doc {
                    Some(d) => AttrRes::Str(d.clone()),
                    None => AttrRes::Val(PyVal::NONE),
                },
                "__defaults__" => {
                    if pf.defaults.is_empty() {
                        AttrRes::Val(PyVal::NONE)
                    } else {
                        AttrRes::Alloc(PyObject::Tuple(pf.defaults.clone()))
                    }
                }
                "__code__" => {
                    let vararg_slots = usize::from(pf.has_vararg);
                    let kwarg_slots = usize::from(pf.has_kwarg);
                    let pos_count = pf
                        .param_names
                        .len()
                        .saturating_sub(vararg_slots + kwarg_slots + pf.kwonly_count as usize);
                    AttrRes::Alloc(PyObject::CodeObj {
                        name: pf.name.clone(),
                        qualname: pf.qualname.clone(),
                        filename: "<compiled>".to_owned(),
                        firstlineno: 1,
                        argcount: pos_count as i64,
                        varnames: pf.param_names.clone(),
                    })
                }
                _ => {
                    if let Some((_, v)) = pf.attrs.iter().find(|(k, _)| k == name) {
                        AttrRes::Val(*v)
                    } else {
                        AttrRes::Err(format!("'function' object has no attribute '{name}'"))
                    }
                }
            },
            Some(PyObject::CodeObj {
                name: cname,
                qualname,
                filename,
                firstlineno,
                argcount,
                varnames,
            }) => match name {
                "co_name" => AttrRes::Str(cname.clone()),
                "co_qualname" => AttrRes::Str(qualname.clone()),
                "co_filename" => AttrRes::Str(filename.clone()),
                "co_firstlineno" => return rt.make_int(*firstlineno),
                "co_argcount" => return rt.make_int(*argcount),
                "co_posonlyargcount" | "co_kwonlyargcount" | "co_flags" | "co_stacksize" => {
                    return rt.make_int(0);
                }
                "co_nlocals" => return rt.make_int(varnames.len() as i64),
                "co_varnames" => {
                    let names = varnames.clone();
                    let vals: Vec<PyVal> = names.into_iter().map(|s| rt.make_str(s)).collect();
                    return rt.alloc(PyObject::Tuple(vals));
                }
                "co_freevars" | "co_cellvars" | "co_names" | "co_consts" => {
                    return rt.alloc(PyObject::Tuple(Vec::new()));
                }
                "co_code" => return rt.alloc(PyObject::Bytes(Vec::new())),
                _ => AttrRes::Err(format!("'code' object has no attribute '{name}'")),
            },
            Some(PyObject::Frame(fr)) => match name {
                "f_code" => AttrRes::Val(fr.code),
                "f_globals" => AttrRes::Val(fr.globals),
                "f_locals" => {
                    if fr.frame_id != 0
                        && let Some(live) = crate::frame::live_frame_locals(fr.frame_id)
                    {
                        return live;
                    }
                    AttrRes::Val(fr.locals)
                }
                "f_builtins" => AttrRes::Val(fr.builtins),
                "f_back" => AttrRes::Val(fr.back.unwrap_or(PyVal::NONE)),
                "f_lineno" => {
                    let ln = if fr.frame_id != 0 {
                        crate::frame::live_frame_lineno(fr.frame_id).unwrap_or(fr.lineno)
                    } else {
                        fr.lineno
                    };
                    return rt.make_int(ln);
                }
                "f_lasti" => {
                    let li = if fr.frame_id != 0 {
                        crate::frame::live_frame_lasti(fr.frame_id).unwrap_or(fr.lasti)
                    } else {
                        fr.lasti
                    };
                    return rt.make_int(li);
                }
                "f_trace" => {
                    if fr.frame_id != 0
                        && let Some(tr) = crate::frame::live_frame_trace(fr.frame_id)
                    {
                        return tr.unwrap_or(PyVal::NONE);
                    }
                    AttrRes::Val(fr.trace.unwrap_or(PyVal::NONE))
                }
                "f_trace_lines" => AttrRes::Val(PyVal::from_bool(fr.trace_lines)),
                "f_trace_opcodes" => AttrRes::Val(PyVal::from_bool(fr.trace_opcodes)),
                "clear" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::FrameClear,
                }),
                _ => AttrRes::Err(format!("'frame' object has no attribute '{name}'")),
            },
            Some(PyObject::Traceback(tb)) => match name {
                "tb_frame" => AttrRes::Val(tb.frame),
                "tb_lineno" => return rt.make_int(tb.lineno),
                "tb_lasti" => return rt.make_int(tb.lasti),
                "tb_next" => AttrRes::Val(tb.next.unwrap_or(PyVal::NONE)),
                _ => AttrRes::Err(format!("'traceback' object has no attribute '{name}'")),
            },
            Some(PyObject::Module { name: mname, attrs }) => {
                if name == "__dict__" {
                    return crate::hooks::live_module_dict_view(obj);
                } else if let Some(v) = attrs.get(name) {
                    AttrRes::Val(v)
                } else {
                    AttrRes::Err(format!("module '{mname}' has no attribute '{name}'"))
                }
            }
            Some(PyObject::Exception(exc)) => match name {
                "args" => AttrRes::Alloc(PyObject::Tuple(exc.args.clone())),
                "__traceback__" => {
                    return crate::frame::get_or_materialize_exc_traceback(obj);
                }
                "__cause__" => AttrRes::Val(exc.cause.unwrap_or(PyVal::NONE)),
                "__context__" => AttrRes::Val(exc.context.unwrap_or(PyVal::NONE)),
                "__suppress_context__" => AttrRes::Val(PyVal::from_bool(exc.suppress_context)),
                "__notes__" => match exc.notes {
                    Some(n) => AttrRes::Val(n),
                    None => AttrRes::Err(format!(
                        "'{}' object has no attribute '__notes__'",
                        exc.type_name
                    )),
                },
                "with_traceback" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcWithTraceback,
                }),
                "add_note" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcAddNote,
                }),
                "value" if exc.type_name == "StopIteration" => {
                    AttrRes::Val(exc.args.first().copied().unwrap_or(PyVal::NONE))
                }
                "message" if exc.exceptions.is_some() => {
                    AttrRes::Val(exc.args.first().copied().unwrap_or(PyVal::NONE))
                }
                "exceptions" if exc.exceptions.is_some() => {
                    AttrRes::Alloc(PyObject::Tuple(exc.exceptions.clone().unwrap_or_default()))
                }
                "split" if exc.exceptions.is_some() => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcGroupSplit,
                }),
                "subgroup" if exc.exceptions.is_some() => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcGroupSubgroup,
                }),
                _ => {
                    if let Some((_, v)) = exc.extra_attrs.iter().find(|(k, _)| k == name) {
                        AttrRes::Val(*v)
                    } else if let Some(v) = crate::heap::class_lookup_arena(exc.class, name) {
                        // Bind method if class attr is a function.
                        let is_fn = v.as_obj().is_some_and(|fid| {
                            crate::arena::with_obj(fid, |o| matches!(o, PyObject::Func(_)))
                                .unwrap_or(false)
                        });
                        if is_fn {
                            AttrRes::Alloc(PyObject::BoundMethod {
                                receiver: obj,
                                func: v,
                            })
                        } else {
                            AttrRes::Val(v)
                        }
                    } else {
                        AttrRes::Err(format!(
                            "'{}' object has no attribute '{name}'",
                            exc.type_name
                        ))
                    }
                }
            },
            Some(PyObject::Str(_)) => {
                let kind = match name {
                    "upper" => Some(BuiltinMethodKind::StrUpper),
                    "lower" => Some(BuiltinMethodKind::StrLower),
                    "strip" => Some(BuiltinMethodKind::StrStrip),
                    "lstrip" => Some(BuiltinMethodKind::StrLStrip),
                    "rstrip" => Some(BuiltinMethodKind::StrRStrip),
                    "split" => Some(BuiltinMethodKind::StrSplit),
                    "rsplit" => Some(BuiltinMethodKind::StrRSplit),
                    "splitlines" => Some(BuiltinMethodKind::StrSplitLines),
                    "join" => Some(BuiltinMethodKind::StrJoin),
                    "replace" => Some(BuiltinMethodKind::StrReplace),
                    "startswith" => Some(BuiltinMethodKind::StrStartsWith),
                    "endswith" => Some(BuiltinMethodKind::StrEndsWith),
                    "find" => Some(BuiltinMethodKind::StrFind),
                    "rfind" => Some(BuiltinMethodKind::StrRFind),
                    "index" => Some(BuiltinMethodKind::StrIndex),
                    "rindex" => Some(BuiltinMethodKind::StrRIndex),
                    "count" => Some(BuiltinMethodKind::StrCount),
                    "isdigit" => Some(BuiltinMethodKind::StrIsDigit),
                    "isalpha" => Some(BuiltinMethodKind::StrIsAlpha),
                    "isalnum" => Some(BuiltinMethodKind::StrIsAlnum),
                    "isspace" => Some(BuiltinMethodKind::StrIsSpace),
                    "isascii" => Some(BuiltinMethodKind::StrIsAscii),
                    "isdecimal" => Some(BuiltinMethodKind::StrIsDecimal),
                    "isnumeric" => Some(BuiltinMethodKind::StrIsNumeric),
                    "isidentifier" => Some(BuiltinMethodKind::StrIsIdentifier),
                    "islower" => Some(BuiltinMethodKind::StrIsLower),
                    "isupper" => Some(BuiltinMethodKind::StrIsUpper),
                    "istitle" => Some(BuiltinMethodKind::StrIsTitle),
                    "isprintable" => Some(BuiltinMethodKind::StrIsPrintable),
                    "title" => Some(BuiltinMethodKind::StrTitle),
                    "capitalize" => Some(BuiltinMethodKind::StrCapitalize),
                    "swapcase" => Some(BuiltinMethodKind::StrSwapCase),
                    "casefold" => Some(BuiltinMethodKind::StrCaseFold),
                    "removeprefix" => Some(BuiltinMethodKind::StrRemovePrefix),
                    "removesuffix" => Some(BuiltinMethodKind::StrRemoveSuffix),
                    "partition" => Some(BuiltinMethodKind::StrPartition),
                    "rpartition" => Some(BuiltinMethodKind::StrRPartition),
                    "center" => Some(BuiltinMethodKind::StrCenter),
                    "ljust" => Some(BuiltinMethodKind::StrLJust),
                    "rjust" => Some(BuiltinMethodKind::StrRJust),
                    "zfill" => Some(BuiltinMethodKind::StrZFill),
                    "expandtabs" => Some(BuiltinMethodKind::StrExpandTabs),
                    "translate" => Some(BuiltinMethodKind::StrTranslate),
                    "format" => Some(BuiltinMethodKind::StrFormat),
                    "format_map" => Some(BuiltinMethodKind::StrFormatMap),
                    "encode" => Some(BuiltinMethodKind::StrEncode),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'str' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::List(_)) => {
                let kind = match name {
                    "append" => Some(BuiltinMethodKind::ListAppend),
                    "extend" => Some(BuiltinMethodKind::ListExtend),
                    "pop" => Some(BuiltinMethodKind::ListPop),
                    "insert" => Some(BuiltinMethodKind::ListInsert),
                    "remove" => Some(BuiltinMethodKind::ListRemove),
                    "reverse" => Some(BuiltinMethodKind::ListReverse),
                    "sort" => Some(BuiltinMethodKind::ListSort),
                    "copy" => Some(BuiltinMethodKind::ListCopy),
                    "clear" => Some(BuiltinMethodKind::ListClear),
                    "index" => Some(BuiltinMethodKind::ListIndex),
                    "count" => Some(BuiltinMethodKind::ListCount),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'list' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::Tuple(_)) => {
                let kind = match name {
                    "count" => Some(BuiltinMethodKind::TupleCount),
                    "index" => Some(BuiltinMethodKind::TupleIndex),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'tuple' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::Dict(_)) => {
                let kind = match name {
                    "get" => Some(BuiltinMethodKind::DictGet),
                    "keys" => Some(BuiltinMethodKind::DictKeys),
                    "values" => Some(BuiltinMethodKind::DictValues),
                    "items" => Some(BuiltinMethodKind::DictItems),
                    "pop" => Some(BuiltinMethodKind::DictPop),
                    "popitem" => Some(BuiltinMethodKind::DictPopItem),
                    "update" => Some(BuiltinMethodKind::DictUpdate),
                    "setdefault" => Some(BuiltinMethodKind::DictSetDefault),
                    "copy" => Some(BuiltinMethodKind::DictCopy),
                    "clear" => Some(BuiltinMethodKind::DictClear),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'dict' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::DictView { kind, .. }) => {
                if name == "isdisjoint" && matches!(kind, DictViewKind::Keys | DictViewKind::Items)
                {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::DictViewIsDisjoint,
                    })
                } else {
                    AttrRes::Err(format!(
                        "'{}' object has no attribute '{name}'",
                        kind.type_name()
                    ))
                }
            }
            Some(PyObject::Set(_)) => {
                let kind = match name {
                    "add" => Some(BuiltinMethodKind::SetAdd),
                    "remove" => Some(BuiltinMethodKind::SetRemove),
                    "discard" => Some(BuiltinMethodKind::SetDiscard),
                    "pop" => Some(BuiltinMethodKind::SetPop),
                    "update" => Some(BuiltinMethodKind::SetUpdate),
                    "union" => Some(BuiltinMethodKind::SetUnion),
                    "intersection" => Some(BuiltinMethodKind::SetIntersection),
                    "difference" => Some(BuiltinMethodKind::SetDifference),
                    "symmetric_difference" => Some(BuiltinMethodKind::SetSymmetricDifference),
                    "issubset" => Some(BuiltinMethodKind::SetIsSubset),
                    "issuperset" => Some(BuiltinMethodKind::SetIsSuperset),
                    "isdisjoint" => Some(BuiltinMethodKind::SetIsDisjoint),
                    "copy" => Some(BuiltinMethodKind::SetCopy),
                    "clear" => Some(BuiltinMethodKind::SetClear),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'set' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::Bytes(_)) => {
                let kind = match name {
                    "decode" => Some(BuiltinMethodKind::BytesDecode),
                    "hex" => Some(BuiltinMethodKind::BytesHex),
                    "upper" => Some(BuiltinMethodKind::BytesUpper),
                    "lower" => Some(BuiltinMethodKind::BytesLower),
                    "strip" => Some(BuiltinMethodKind::BytesStrip),
                    "lstrip" => Some(BuiltinMethodKind::BytesLStrip),
                    "rstrip" => Some(BuiltinMethodKind::BytesRStrip),
                    "split" => Some(BuiltinMethodKind::BytesSplit),
                    "rsplit" => Some(BuiltinMethodKind::BytesRSplit),
                    "join" => Some(BuiltinMethodKind::BytesJoin),
                    "replace" => Some(BuiltinMethodKind::BytesReplace),
                    "startswith" => Some(BuiltinMethodKind::BytesStartsWith),
                    "endswith" => Some(BuiltinMethodKind::BytesEndsWith),
                    "find" => Some(BuiltinMethodKind::BytesFind),
                    "rfind" => Some(BuiltinMethodKind::BytesRFind),
                    "index" => Some(BuiltinMethodKind::BytesIndex),
                    "count" => Some(BuiltinMethodKind::BytesCount),
                    "removeprefix" => Some(BuiltinMethodKind::BytesRemovePrefix),
                    "removesuffix" => Some(BuiltinMethodKind::BytesRemoveSuffix),
                    "partition" => Some(BuiltinMethodKind::BytesPartition),
                    "rpartition" => Some(BuiltinMethodKind::BytesRPartition),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'bytes' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::Complex(r, i)) => match name {
                "real" => AttrRes::Val(PyVal::from_float(*r)),
                "imag" => AttrRes::Val(PyVal::from_float(*i)),
                _ => AttrRes::Err(format!("'complex' object has no attribute '{name}'")),
            },
            Some(PyObject::Thread(th)) => match name {
                "start" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ThreadStart,
                }),
                "join" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ThreadJoin,
                }),
                "is_alive" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ThreadIsAlive,
                }),
                "name" => AttrRes::Str(th.name.clone()),
                _ => AttrRes::Err(format!("'Thread' object has no attribute '{name}'")),
            },
            Some(PyObject::Lock(_)) => match name {
                "acquire" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::LockAcquire,
                }),
                "release" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::LockRelease,
                }),
                "__enter__" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::LockEnter,
                }),
                "__exit__" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::LockExit,
                }),
                _ => AttrRes::Err(format!("'lock' object has no attribute '{name}'")),
            },
            Some(PyObject::Event(_)) => match name {
                "set" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::EventSet,
                }),
                "clear" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::EventClear,
                }),
                "is_set" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::EventIsSet,
                }),
                "wait" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::EventWait,
                }),
                _ => AttrRes::Err(format!("'Event' object has no attribute '{name}'")),
            },
            Some(PyObject::Queue(_)) => match name {
                "put" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::QueuePut,
                }),
                "get" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::QueueGet,
                }),
                "empty" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::QueueEmpty,
                }),
                "qsize" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::QueueQsize,
                }),
                _ => AttrRes::Err(format!("'Queue' object has no attribute '{name}'")),
            },
            Some(PyObject::Generator(g)) => match (g.kind, name) {
                (PyGenKind::Generator | PyGenKind::Coroutine, "send") => {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::GenSend,
                    })
                }
                (PyGenKind::Generator | PyGenKind::Coroutine, "throw") => {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::GenThrow,
                    })
                }
                (PyGenKind::Generator | PyGenKind::Coroutine, "close") => {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::GenClose,
                    })
                }
                (PyGenKind::Generator, "__iter__") => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::GenIter,
                }),
                (PyGenKind::Generator, "__next__") => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::GenNext,
                }),
                (PyGenKind::AsyncGen, "__aiter__") => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::AsyncGenAiter,
                }),
                (PyGenKind::AsyncGen, "__anext__") => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::AsyncGenAnext,
                }),
                (_, "__name__") => AttrRes::Str(g.name.clone()),
                (PyGenKind::Generator, "gi_running")
                | (PyGenKind::Coroutine, "cr_running")
                | (PyGenKind::AsyncGen, "ag_running") => AttrRes::Val(PyVal::from_bool(g.running)),
                _ => AttrRes::Err(format!("generator/coroutine has no attribute '{name}'")),
            },
            Some(PyObject::AsyncTask(_)) => match name {
                "done" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::TaskDone,
                }),
                "result" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::TaskResult,
                }),
                _ => AttrRes::Err(format!("'Task' object has no attribute '{name}'")),
            },
            Some(PyObject::ContextVar { name: cname, .. }) => match name {
                "name" => AttrRes::Str(cname.clone()),
                "get" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextVarGet,
                }),
                "set" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextVarSet,
                }),
                "reset" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextVarReset,
                }),
                _ => AttrRes::Err(format!("'ContextVar' object has no attribute '{name}'")),
            },
            Some(PyObject::Context(_)) => match name {
                "run" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextRun,
                }),
                "copy" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextCopy,
                }),
                "get" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextGet,
                }),
                _ => AttrRes::Err(format!("'Context' object has no attribute '{name}'")),
            },
            Some(PyObject::ContextToken { old_val, .. }) => match name {
                "old_value" => AttrRes::Val(old_val.unwrap_or(PyVal::NONE)),
                _ => AttrRes::Err(format!("'Token' object has no attribute '{name}'")),
            },
            Some(PyObject::NativeFn { name: fname, .. }) => match name {
                "__name__" | "__qualname__" => AttrRes::Str(fname.clone()),
                _ => AttrRes::Err(format!(
                    "'builtin_function_or_method' object has no attribute '{name}'"
                )),
            },
            Some(PyObject::CompiledCode { filename, mode, .. }) => match name {
                "co_filename" => AttrRes::Str(filename.clone()),
                "co_name" => AttrRes::Str(match mode.as_str() {
                    "eval" => "<eval>".to_owned(),
                    "single" => "<single>".to_owned(),
                    _ => "<module>".to_owned(),
                }),
                _ => AttrRes::Err(format!("'code' object has no attribute '{name}'")),
            },
            Some(PyObject::NativeObj {
                type_name, attrs, ..
            }) => {
                if let Some((_, v)) = attrs.iter().find(|(k, _)| k == name) {
                    AttrRes::Val(*v)
                } else {
                    AttrRes::Err(format!("'{type_name}' object has no attribute '{name}'"))
                }
            }
            _ => AttrRes::Err(format!("object has no attribute '{name}'")),
        };

        match res {
            AttrRes::Val(v) => v,
            AttrRes::Str(s) => rt.make_str(s),
            AttrRes::Alloc(o) => rt.alloc(o),
            AttrRes::Err(msg) => rt.raise_msg("AttributeError", msg),
        }
    })(&LockFreeRt)
}

/// Attribute write (`setattr(obj, name, val)`).
pub fn py_setattr(obj: PyVal, name: &str, val: PyVal) {
    let (is_inst, native_setter) = (|| {
        let Some(id) = obj.as_obj() else {
            return (None, None);
        };
        crate::arena::with_obj(id, |o| match o {
            PyObject::Instance(_) => (Some(id), None),
            PyObject::NativeObj { attrs, .. } => (
                None,
                attrs
                    .iter()
                    .find(|(k, _)| k == "__setattr__")
                    .map(|(_, m)| *m),
            ),
            _ => (None, None),
        })
        .unwrap_or((None, None))
    })();
    if let Some(oid) = is_inst {
        object_model::instance_setattr(obj, oid, name, val);
        return;
    }
    if let Some(setter) = native_setter {
        let k = crate::heap::make_str(name);
        let _ = call_value(setter, &[k, val], &[]);
        return;
    }

    let str_val_if_meta = if matches!(name, "__qualname__" | "__doc__" | "__name__") {
        if val.is_none() {
            None
        } else {
            Some(fmt::py_str(val))
        }
    } else {
        None
    };

    let Some(oid) = obj.as_obj() else {
        crate::heap::raise_msg("AttributeError", "cannot set attribute on primitive object");
        return;
    };
    let mut old_val = None;
    let mut stored = false;
    let mut bumped_class = false;
    let supported = crate::arena::with_obj_mut(oid, |o| match o {
        PyObject::Class(cls) => {
            if name == "__doc__" {
                cls.doc = str_val_if_meta;
            } else if name == "__qualname__"
                && let Some(s) = str_val_if_meta
            {
                cls.qualname = s;
            }
            old_val = cls.attrs.set(name.to_owned(), val);
            stored = true;
            bumped_class = true;
            crate::heap::bump_type_epoch();
            true
        }
        PyObject::Func(pf) => {
            match name {
                "__qualname__" => {
                    if let Some(s) = str_val_if_meta {
                        pf.qualname = s;
                    }
                }
                "__doc__" => {
                    pf.doc = str_val_if_meta;
                }
                "__name__" => {
                    if let Some(s) = str_val_if_meta {
                        pf.name = s;
                    }
                }
                _ => {
                    if let Some((_, slot)) = pf.attrs.iter_mut().find(|(k, _)| k == name) {
                        old_val = Some(std::mem::replace(slot, val));
                    } else {
                        pf.attrs.push((name.to_owned(), val));
                    }
                    stored = true;
                }
            }
            true
        }
        PyObject::Module { attrs, .. } => {
            old_val = attrs.set(name.to_owned(), val);
            stored = true;
            bumped_class = true;
            crate::heap::bump_global_fn_epoch();
            true
        }
        PyObject::NativeObj { attrs, .. } => {
            if let Some((_, slot)) = attrs.iter_mut().find(|(k, _)| k == name) {
                old_val = Some(std::mem::replace(slot, val));
            } else {
                attrs.push((name.to_owned(), val));
            }
            stored = true;
            true
        }
        _ => false,
    })
    .unwrap_or(false);
    if !supported {
        // Phase 25: writable Exception, Frame, and Traceback attributes (validated outside per-object write lock).
        let is_tb_or_none = val.is_none()
            || val.as_obj().is_some_and(|vid| {
                crate::arena::with_obj(vid, |o| matches!(o, PyObject::Traceback(_)))
                    .unwrap_or(false)
            });
        let is_exc_or_none = val.is_none()
            || val.as_obj().is_some_and(|vid| {
                crate::arena::with_obj(vid, |o| matches!(o, PyObject::Exception(_)))
                    .unwrap_or(false)
            });
        let mut type_err: Option<&'static str> = None;
        let mut live_trace_sync: Option<(usize, Option<PyVal>)> = None;
        let mut extra_dec: Vec<ObjId> = Vec::new();
        let handled = crate::arena::with_obj_mut(oid, |o| match o {
            PyObject::Exception(exc) => match name {
                "__traceback__" => {
                    if !is_tb_or_none {
                        type_err = Some("__traceback__ must be a traceback or None");
                    } else {
                        old_val = exc.traceback.take();
                        for s in exc.tb_frames.drain(..) {
                            if let Some(gid) = s.globals.and_then(PyVal::as_obj) {
                                extra_dec.push(gid);
                            }
                            for (_, lv) in s.locals {
                                if let Some(lid) = lv.as_obj() {
                                    extra_dec.push(lid);
                                }
                            }
                        }
                        if !val.is_none() {
                            exc.traceback = Some(val);
                            stored = true;
                        }
                    }
                    true
                }
                "__cause__" => {
                    if !is_exc_or_none {
                        type_err =
                            Some("exception cause must be None or derive from BaseException");
                    } else {
                        old_val = exc.cause.take();
                        if !val.is_none() {
                            exc.cause = Some(val);
                            stored = true;
                        }
                        exc.suppress_context = true;
                    }
                    true
                }
                "__context__" => {
                    if !is_exc_or_none {
                        type_err =
                            Some("exception context must be None or derive from BaseException");
                    } else {
                        old_val = exc.context.take();
                        if !val.is_none() {
                            exc.context = Some(val);
                            stored = true;
                        }
                    }
                    true
                }
                "__suppress_context__" => {
                    if let Some(b) = val.as_bool() {
                        exc.suppress_context = b;
                    } else {
                        type_err = Some("__suppress_context__ must be a bool");
                    }
                    true
                }
                "__notes__" => {
                    old_val = exc.notes.replace(val);
                    stored = true;
                    true
                }
                _ => {
                    if let Some((_, slot)) = exc.extra_attrs.iter_mut().find(|(k, _)| k == name) {
                        old_val = Some(std::mem::replace(slot, val));
                    } else {
                        exc.extra_attrs.push((name.to_owned(), val));
                    }
                    stored = true;
                    true
                }
            },
            PyObject::Frame(fr) => match name {
                "f_trace" => {
                    old_val = fr.trace.take();
                    let new_tr = if val.is_none() {
                        None
                    } else {
                        stored = true;
                        Some(val)
                    };
                    fr.trace = new_tr;
                    if let Some(depth) = fr.live_depth {
                        live_trace_sync = Some((depth, new_tr));
                    }
                    true
                }
                "f_trace_lines" => {
                    fr.trace_lines = val.as_bool().unwrap_or(true);
                    true
                }
                "f_trace_opcodes" => {
                    fr.trace_opcodes = val.as_bool().unwrap_or(false);
                    true
                }
                _ => false,
            },
            PyObject::Traceback(tb) => match name {
                "tb_next" => {
                    if !is_tb_or_none {
                        type_err = Some("expected traceback object or None");
                    } else {
                        old_val = tb.next.take();
                        if !val.is_none() {
                            tb.next = Some(val);
                            stored = true;
                        }
                    }
                    true
                }
                _ => false,
            },
            _ => false,
        })
        .unwrap_or(false);
        if !extra_dec.is_empty() {
            crate::heap::dec_ref_many(extra_dec);
        }
        if let Some((depth, tr)) = live_trace_sync {
            crate::frame::sync_live_frame_trace(depth, tr);
        }
        if let Some(msg) = type_err {
            crate::heap::raise_msg("TypeError", msg);
            return;
        }
        if !handled {
            crate::heap::raise_msg(
                "AttributeError",
                "object does not support attribute assignment",
            );
        }
    }
    if stored {
        crate::arena::inc_ref_val(val);
    }
    if bumped_class {
        crate::heap::bump_epoch();
    }
    if let Some(old) = old_val {
        dec_ref(old);
    }
}

/// Attribute delete (`delattr(obj, name)`).
pub fn py_delattr(obj: PyVal, name: &str) {
    let is_inst = obj.as_obj().filter(|&id| {
        crate::arena::with_obj(id, |o| matches!(o, PyObject::Instance(_))).unwrap_or(false)
    });
    if let Some(oid) = is_inst {
        object_model::instance_delattr(obj, oid, name);
        return;
    }

    let Some(oid) = obj.as_obj() else {
        crate::heap::raise_msg("AttributeError", "cannot delete attribute");
        return;
    };
    let removed = crate::arena::with_obj_mut(oid, |o| match o {
        PyObject::Class(cls) => {
            let old = cls.attrs.remove(name);
            if old.is_some() {
                crate::heap::bump_epoch();
                crate::heap::bump_type_epoch();
            }
            old
        }
        PyObject::Func(pf) => pf
            .attrs
            .iter()
            .position(|(k, _)| k == name)
            .map(|pos| pf.attrs.remove(pos).1),
        PyObject::Module { attrs, .. } => {
            let old = attrs.remove(name);
            if old.is_some() {
                crate::heap::bump_epoch();
                crate::heap::bump_global_fn_epoch();
            }
            old
        }
        PyObject::NativeObj { attrs, .. } => attrs
            .iter()
            .position(|(k, _)| k == name)
            .map(|pos| attrs.remove(pos).1),
        _ => None,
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

/// Standard `type.__call__(cls, *pos_args, **kw_args)` instantiation (`__new__` then `__init__`).
pub fn type_call_default(cls: PyVal, pos_args: &[PyVal], kw_args: &[(String, PyVal)]) -> PyVal {
    let (name, builtin_type, is_exception) = cls
        .as_obj()
        .and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::Class(c) => Some((c.name.clone(), c.builtin_type, c.is_exception)),
                _ => None,
            }))
            .flatten()
        })
        .unwrap_or_else(|| (String::new(), None, false));

    if is_exception {
        let is_exc_group = with_rt(|rt| {
            rt.exc_classes
                .get("BaseExceptionGroup")
                .is_some_and(|&bg| rt.is_subclass(cls, bg))
        });
        if is_exc_group {
            return coro::construct_exception_group(cls, &name, pos_args);
        }
        let inst = crate::heap::alloc(PyObject::Exception(PyException::new(
            cls,
            name,
            pos_args.to_vec(),
            None,
        )));
        if let Some(init) = crate::heap::class_lookup_arena(cls, "__init__") {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(inst);
            full.extend_from_slice(pos_args);
            let _ = call_value_inner(init, &full, kw_args, false);
            if has_exc() {
                return PyVal::NONE;
            }
        }
        return inst;
    }
    if let Some(bt) = builtin_type {
        return builtins::call_builtin_type(bt, pos_args, kw_args);
    }

    // Check PEP 3119 `__abstractmethods__` before instantiating user class.
    if let Some(ab_val) = cls.as_obj().and_then(|cid| {
        crate::arena::with_obj(cid, |o| match o {
            PyObject::Class(c) => c.attrs.get("__abstractmethods__"),
            _ => None,
        })
        .flatten()
    }) {
        let items = collect_iterable(ab_val);
        if has_exc() {
            clear_exc();
        } else if !items.is_empty() {
            let mut names: Vec<String> = items.iter().map(|&v| fmt::py_str(v)).collect();
            names.sort();
            let joined = names
                .iter()
                .map(|s| format!("'{s}'"))
                .collect::<Vec<_>>()
                .join(", ");
            let noun = if names.len() == 1 {
                "method"
            } else {
                "methods"
            };
            return crate::heap::raise_msg(
                "TypeError",
                format!(
                    "Can't instantiate abstract class {name} without an implementation for abstract {noun} {joined}"
                ),
            );
        }
    }

    // 1. Look up custom `__new__` along MRO (stopping before built-in `object.__new__` unless overridden).
    let custom_new = (|| {
        let new_fn = crate::heap::class_lookup_arena(cls, "__new__")?;
        let is_default_obj_new = new_fn.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| {
                matches!(o, PyObject::BuiltinFn(crate::heap::BuiltinId::ObjectNew))
            })
            .unwrap_or(false)
        });
        if is_default_obj_new {
            None
        } else {
            Some(new_fn)
        }
    })();

    let inst = if let Some(new_fn) = custom_new {
        // `__new__` is implicitly a staticmethod receiving `(cls, *args, **kw)`!
        let fn_to_call = (|| {
            if let Some(id) = new_fn.as_obj()
                && let Some(PyObject::StaticMethod(inner)) = &crate::arena::snap(id)
            {
                return *inner;
            }
            new_fn
        })();
        let mut full = Vec::with_capacity(pos_args.len() + 1);
        full.push(cls);
        full.extend_from_slice(pos_args);
        let res = call_value(fn_to_call, &full, kw_args);
        if has_exc() {
            return PyVal::NONE;
        }
        res
    } else {
        crate::heap::alloc(PyObject::Instance(PyInstance::new(cls)))
    };

    // 2. Python rule: invoke `__init__` ONLY if `isinstance(inst, cls)`!
    let should_init = with_rt(|rt| {
        let ity = rt.type_of(inst);
        rt.is_subclass(ity, cls)
    });
    if should_init {
        let init_fn = with_rt(|rt| {
            let ity = rt.type_of(inst);
            rt.class_lookup(ity, "__init__")
        });
        if let Some(init) = init_fn {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(inst);
            full.extend_from_slice(pos_args);
            let _ = call_value(init, &full, kw_args);
            if has_exc() {
                return PyVal::NONE;
            }
        }
    }
    inst
}

/// Re-entrancy-safe dynamic call on ANY Python callable (`func`, `builtin`, `method`, `class`, `weakref`, `instance.__call__`).
pub fn call_value(callee: PyVal, pos_args: &[PyVal], kw_args: &[(String, PyVal)]) -> PyVal {
    call_value_inner(callee, pos_args, kw_args, true)
}

fn call_value_inner(
    callee: PyVal,
    pos_args: &[PyVal],
    kw_args: &[(String, PyVal)],
    fire_monitoring: bool,
) -> PyVal {
    if fire_monitoring && crate::frame::TRACE_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        crate::frame::on_call_event(callee, pos_args);
    }
    enum Target {
        Builtin(crate::heap::BuiltinId),
        BuiltinMethod(PyVal, BuiltinMethodKind),
        BoundMethod(PyVal, PyVal),
        NativeFn(crate::hooks::NativeCallback),
        NativeObjCall(PyVal),
        WeakRef,
        Func(Box<PyFunc>, Option<CompiledThunk>),
        /// Plain positional-only call of a compiled function: arguments are already bound into a
        /// stack buffer, so no `PyFunc` clone or slot vectors are needed.
        FastFunc(Box<FastCall>),
        Class {
            meta_call: Option<PyVal>,
        },
        InstanceCall(PyVal),
        NotCallable,
    }

    let target = with_rt(|rt| {
        let Some(cid) = callee.as_obj() else {
            return Target::NotCallable;
        };
        match &crate::arena::snap(cid) {
            Some(PyObject::BuiltinFn(id)) => Target::Builtin(*id),
            Some(PyObject::BuiltinMethod { receiver, kind }) => {
                Target::BuiltinMethod(*receiver, *kind)
            }
            Some(PyObject::BoundMethod { receiver, func }) => Target::BoundMethod(*receiver, *func),
            Some(PyObject::NativeFn { func, .. }) => Target::NativeFn(func.0.clone()),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__call__")
                .map_or(Target::NotCallable, |(_, m)| Target::NativeObjCall(*m)),
            Some(PyObject::WeakRef { .. }) => Target::WeakRef,
            Some(PyObject::Func(f)) => {
                let thunk = rt.thunks.get(&f.func_id).copied();
                if let Some(t) = thunk
                    && let Some(fast) = FastCall::bind(f, t, pos_args, kw_args)
                {
                    return Target::FastFunc(Box::new(fast));
                }
                Target::Func(Box::new(f.clone()), thunk)
            }
            Some(PyObject::Class(c)) => {
                let type_cls = rt
                    .type_classes
                    .get(&BuiltinType::Type)
                    .copied()
                    .unwrap_or(PyVal::NONE);
                let meta_call = if !c.metaclass.is_none() && c.metaclass != type_cls {
                    rt.class_lookup(c.metaclass, "__call__").filter(|mc| {
                        !mc.as_obj().is_some_and(|mid| {
                            crate::arena::with_obj(mid, |o| {
                                matches!(o, PyObject::BuiltinFn(crate::heap::BuiltinId::TypeCall))
                            })
                            .unwrap_or(false)
                        })
                    })
                } else {
                    None
                };
                Target::Class { meta_call }
            }
            Some(PyObject::Instance(inst)) => match rt.class_lookup(inst.class, "__call__") {
                Some(m) => Target::InstanceCall(m),
                None => Target::NotCallable,
            },
            _ => Target::NotCallable,
        }
    });

    match target {
        Target::Builtin(id) => builtins::call_builtin(id, pos_args, kw_args),
        Target::BuiltinMethod(recv, kind) => {
            builtins::call_builtin_method(recv, kind, pos_args, kw_args)
        }
        Target::NativeFn(cb) => (cb)(pos_args, kw_args),
        Target::NativeObjCall(m) => call_value_inner(m, pos_args, kw_args, false),
        Target::WeakRef => gc::deref_weakref(callee),
        Target::BoundMethod(recv, func) => {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(recv);
            full.extend_from_slice(pos_args);
            call_value_inner(func, &full, kw_args, false)
        }
        Target::InstanceCall(method) => {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(callee);
            full.extend_from_slice(pos_args);
            call_value_inner(method, &full, kw_args, false)
        }
        Target::Class { meta_call } => {
            if let Some(mc) = meta_call {
                let mut full = Vec::with_capacity(pos_args.len() + 1);
                full.push(callee);
                full.extend_from_slice(pos_args);
                return call_value_inner(mc, &full, kw_args, false);
            }
            type_call_default(callee, pos_args, kw_args)
        }
        Target::FastFunc(fast) => fast.invoke(),
        Target::Func(py_fn, Some(thunk)) => invoke_compiled_func(&py_fn, thunk, pos_args, kw_args),
        Target::Func(_, None) => {
            crate::heap::raise_msg("RuntimeError", "compiled function thunk not registered")
        }
        Target::NotCallable => crate::heap::raise_msg("TypeError", "object is not callable"),
    }
}

/// Maximum parameter count handled by the allocation-free [`FastCall`] binder.
const FAST_CALL_MAX_ARGS: usize = 8;

/// A fully bound plain positional call (no keywords, `*args`, `**kwargs`, or keyword-only
/// parameters), prepared while the runtime is borrowed so invocation needs no further lookups.
struct FastCall {
    thunk: CompiledThunk,
    module_globals: Option<PyVal>,
    captures: Vec<PyVal>,
    defining_class: Option<PyVal>,
    argc: usize,
    args: [u64; FAST_CALL_MAX_ARGS],
}

impl FastCall {
    fn bind(
        f: &PyFunc,
        thunk: CompiledThunk,
        pos_args: &[PyVal],
        kw_args: &[(String, PyVal)],
    ) -> Option<FastCall> {
        let total = f.param_names.len();
        if !kw_args.is_empty()
            || f.has_vararg
            || f.has_kwarg
            || f.kwonly_count != 0
            || total > FAST_CALL_MAX_ARGS
            || pos_args.len() > total
            || pos_args.len() + f.defaults.len() < total
        {
            return None;
        }
        let mut args = [0u64; FAST_CALL_MAX_ARGS];
        for (slot, v) in args.iter_mut().zip(pos_args) {
            *slot = v.to_bits();
        }
        let def_start = total - f.defaults.len();
        for (i, slot) in args.iter_mut().enumerate().take(total).skip(pos_args.len()) {
            *slot = f.defaults.get(i - def_start)?.to_bits();
        }
        Some(FastCall {
            thunk,
            module_globals: f.module_globals,
            captures: f.captures.clone(),
            defining_class: f.defining_class,
            argc: total,
            args,
        })
    }

    fn invoke(self) -> PyVal {
        let first_bound = (self.argc > 0).then(|| PyVal::from_bits(self.args[0]));
        crate::hooks::push_globals_frame_opt(self.module_globals);
        with_thread_mut(|ts| {
            ts.env_stack.push(self.captures);
            ts.call_stack.push((self.defining_class, first_bound));
        });
        let ret_bits = (self.thunk)(self.args.as_ptr(), self.argc as u32);
        with_thread_mut(|ts| {
            ts.call_stack.pop();
            ts.env_stack.pop();
        });
        crate::hooks::pop_globals_frame();
        PyVal::from_bits(ret_bits)
    }
}

/// Binds Python positional, keyword, default, kwonly, `*args`, and `**kwargs` arguments into the
/// canonical slot order `[pos..., kwonly..., vararg?, kwarg?]` and invokes `thunk` re-entrantly!
fn invoke_compiled_func(
    py_fn: &PyFunc,
    thunk: CompiledThunk,
    pos_args: &[PyVal],
    kw_args: &[(String, PyVal)],
) -> PyVal {
    let total_slots = py_fn.param_names.len();
    let vararg_slots = usize::from(py_fn.has_vararg);
    let kwarg_slots = usize::from(py_fn.has_kwarg);
    let kwonly_count = py_fn.kwonly_count as usize;
    let pos_count = total_slots.saturating_sub(vararg_slots + kwarg_slots + kwonly_count);

    let mut slots: Vec<Option<PyVal>> = vec![None; total_slots];
    let mut extra_pos: Vec<PyVal> = Vec::new();
    let mut extra_kw: Vec<(String, PyVal)> = Vec::new();

    // 1. Bind positional arguments.
    for (i, &val) in pos_args.iter().enumerate() {
        if i < pos_count {
            slots[i] = Some(val);
        } else if py_fn.has_vararg {
            extra_pos.push(val);
        } else {
            return crate::heap::raise_msg(
                "TypeError",
                format!(
                    "{}() takes {} positional argument(s) but {} were given",
                    py_fn.name,
                    pos_count,
                    pos_args.len()
                ),
            );
        }
    }

    // 2. Bind keyword arguments.
    let named_end = pos_count + kwonly_count;
    for (k, v) in kw_args {
        if let Some(idx) = py_fn.param_names[..named_end].iter().position(|p| p == k) {
            if slots[idx].is_some() {
                return crate::heap::raise_msg(
                    "TypeError",
                    format!("{}() got multiple values for argument '{k}'", py_fn.name),
                );
            }
            slots[idx] = Some(*v);
        } else if py_fn.has_kwarg {
            extra_kw.push((k.clone(), *v));
        } else {
            return crate::heap::raise_msg(
                "TypeError",
                format!("{}() got an unexpected keyword argument '{k}'", py_fn.name),
            );
        }
    }

    // 3. Fill positional defaults (right-aligned to `pos_count`).
    let def_start = pos_count.saturating_sub(py_fn.defaults.len());
    for (i, &dval) in py_fn.defaults.iter().enumerate() {
        let slot_idx = def_start + i;
        if slot_idx < pos_count && slots[slot_idx].is_none() {
            slots[slot_idx] = Some(dval);
        }
    }

    // 4. Fill keyword-only defaults.
    for (kname, dval) in &py_fn.kw_defaults {
        if let Some(idx) = py_fn.param_names[pos_count..named_end]
            .iter()
            .position(|p| p == kname)
        {
            let abs_idx = pos_count + idx;
            if slots[abs_idx].is_none() {
                slots[abs_idx] = Some(*dval);
            }
        }
    }

    // 5. Pack `*args` tuple and `**kwargs` dict into trailing slots.
    let mut cursor = named_end;
    if py_fn.has_vararg {
        let tup = crate::heap::alloc(PyObject::Tuple(extra_pos));
        if cursor < total_slots {
            slots[cursor] = Some(tup);
        }
        cursor += 1;
    }
    if py_fn.has_kwarg {
        let dict = crate::heap::make_str_dict(&extra_kw);
        if cursor < total_slots {
            slots[cursor] = Some(dict);
        }
    }

    // 6. Verify all required parameters are bound.
    let first_bound = slots.first().and_then(|s| *s);
    let mut raw_args: Vec<u64> = Vec::with_capacity(total_slots);
    for (i, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(v) => raw_args.push(v.to_bits()),
            None => {
                let pname = py_fn.param_names.get(i).map(String::as_str).unwrap_or("?");
                return crate::heap::raise_msg(
                    "TypeError",
                    format!("{}() missing required argument: '{pname}'", py_fn.name),
                );
            }
        }
    }

    // 7. Push closure environment, defining module globals, & method call frame,
    //    then invoke compiled thunk WITHOUT holding any lock!
    crate::hooks::push_globals_frame_opt(py_fn.module_globals);
    with_thread_mut(|ts| {
        ts.env_stack.push(py_fn.captures.clone());
        ts.call_stack.push((py_fn.defining_class, first_bound));
    });
    let ret_bits = thunk(
        raw_args.as_ptr(),
        u32::try_from(raw_args.len()).unwrap_or(0),
    );
    with_thread_mut(|ts| {
        ts.call_stack.pop();
        ts.env_stack.pop();
    });
    crate::hooks::pop_globals_frame();
    PyVal::from_bits(ret_bits)
}

fn flatten_union_arg(v: PyVal, out: &mut Vec<PyVal>) {
    let norm = if v.is_none() {
        with_rt(|rt| rt.type_of(PyVal::NONE))
    } else {
        v
    };
    if let Some(id) = norm.as_obj() {
        let nested_args = crate::arena::with_obj(id, |o| match o {
            PyObject::NativeObj {
                type_name, attrs, ..
            } if type_name == "types.UnionType" => {
                attrs.iter().find(|(k, _)| k == "__args__").map(|(_, a)| *a)
            }
            _ => None,
        })
        .flatten();
        if let Some(na) = nested_args {
            for item in collect_iterable(na) {
                if !out.contains(&item) {
                    out.push(item);
                }
            }
            return;
        }
    }
    if !out.contains(&norm) {
        out.push(norm);
    }
}

/// Constructs a PEP 604 `types.UnionType` (`X | Y`) with `__args__`, `__or__`, `__ror__`,
/// `__instancecheck__`, `__subclasscheck__`, and `__eq__`.
pub fn make_pep604_union(lhs: PyVal, rhs: PyVal) -> PyVal {
    let mut flat = Vec::new();
    flatten_union_arg(lhs, &mut flat);
    flatten_union_arg(rhs, &mut flat);
    if flat.len() == 1 {
        return flat[0];
    }
    make_pep604_union_from_vec(flat)
}

pub fn make_pep604_union_from_vec(flat: Vec<PyVal>) -> PyVal {
    let args_tup = crate::heap::alloc(PyObject::Tuple(flat.clone()));
    let flat_ic = flat.clone();
    let inst_check = crate::heap::alloc(PyObject::NativeFn {
        name: "__instancecheck__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&inst) = cargs.first() else {
                return PyVal::FALSE;
            };
            let isinst = with_rt(|rt| {
                rt.builtins
                    .get("isinstance")
                    .copied()
                    .unwrap_or(PyVal::NONE)
            });
            for &t in &flat_ic {
                let r = call_value(isinst, &[inst, t], &[]);
                if has_exc() {
                    return PyVal::NONE;
                }
                if py_truthy(r) {
                    return PyVal::TRUE;
                }
            }
            PyVal::FALSE
        })),
    });
    let flat_sc = flat.clone();
    let sub_check = crate::heap::alloc(PyObject::NativeFn {
        name: "__subclasscheck__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&sub) = cargs.first() else {
                return PyVal::FALSE;
            };
            let issub = with_rt(|rt| {
                rt.builtins
                    .get("issubclass")
                    .copied()
                    .unwrap_or(PyVal::NONE)
            });
            for &t in &flat_sc {
                let r = call_value(issub, &[sub, t], &[]);
                if has_exc() {
                    return PyVal::NONE;
                }
                if py_truthy(r) {
                    return PyVal::TRUE;
                }
            }
            PyVal::FALSE
        })),
    });
    let flat_or = flat.clone();
    let or_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__or__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return with_rt(|rt| rt.not_implemented);
            };
            let mut next = flat_or.clone();
            flatten_union_arg(other, &mut next);
            make_pep604_union_from_vec(next)
        })),
    });
    let flat_ror = flat.clone();
    let ror_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__ror__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return with_rt(|rt| rt.not_implemented);
            };
            let mut next = Vec::new();
            flatten_union_arg(other, &mut next);
            for &x in &flat_ror {
                if !next.contains(&x) {
                    next.push(x);
                }
            }
            make_pep604_union_from_vec(next)
        })),
    });
    let flat_eq = flat.clone();
    let eq_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__eq__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return PyVal::FALSE;
            };
            let o_args = other.as_obj().and_then(|id| {
                crate::arena::with_obj(id, |o| match o {
                    PyObject::NativeObj {
                        type_name, attrs, ..
                    } if type_name == "types.UnionType" => {
                        attrs.iter().find(|(k, _)| k == "__args__").map(|(_, a)| *a)
                    }
                    _ => None,
                })
                .flatten()
            });
            let Some(oa) = o_args else {
                return PyVal::FALSE;
            };
            let o_vec = collect_iterable(oa);
            PyVal::from_bool(
                o_vec.len() == flat_eq.len() && flat_eq.iter().all(|x| o_vec.contains(x)),
            )
        })),
    });
    let repr_parts: Vec<String> = flat
        .iter()
        .map(|&v| {
            v.as_obj()
                .and_then(|id| {
                    crate::arena::with_obj(id, |o| match o {
                        PyObject::Class(c) => Some(c.name.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| fmt::py_repr(v))
        })
        .collect();
    let repr_str = repr_parts.join(" | ");
    let repr_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__repr__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
            crate::heap::make_str(&repr_str)
        })),
    });
    crate::heap::alloc(PyObject::NativeObj {
        type_name: "types.UnionType".to_owned(),
        payload: crate::heap::NativePayload(std::sync::Arc::new(())),
        attrs: vec![
            ("__args__".to_owned(), args_tup),
            ("__instancecheck__".to_owned(), inst_check),
            ("__subclasscheck__".to_owned(), sub_check),
            ("__or__".to_owned(), or_fn),
            ("__ror__".to_owned(), ror_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__str__".to_owned(), repr_fn),
        ],
    })
}

/// Constructs a PEP 585 `types.GenericAlias` (`list[int]`, `dict[str, int]`, etc.).
pub fn make_generic_alias(origin: PyVal, key: PyVal) -> PyVal {
    let args_vec: Vec<PyVal> = key
        .as_obj()
        .and_then(|id| {
            crate::arena::with_obj(id, |o| match o {
                PyObject::Tuple(xs) => Some(xs.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| vec![key]);
    let args_tup = crate::heap::alloc(PyObject::Tuple(args_vec.clone()));
    let call_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__call__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, ckw| {
            call_value(origin, cargs, ckw)
        })),
    });
    let orig_name = origin
        .as_obj()
        .and_then(|id| {
            crate::arena::with_obj(id, |o| match o {
                PyObject::Class(c) => Some(c.name.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| fmt::py_repr(origin));
    let arg_names: Vec<String> = args_vec
        .iter()
        .map(|&v| {
            v.as_obj()
                .and_then(|id| {
                    crate::arena::with_obj(id, |o| match o {
                        PyObject::Class(c) => Some(c.name.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| fmt::py_repr(v))
        })
        .collect();
    let repr_s = format!("{orig_name}[{}]", arg_names.join(", "));
    let repr_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__repr__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
            crate::heap::make_str(&repr_s)
        })),
    });
    let eq_origin = origin;
    let eq_args = args_vec;
    let eq_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__eq__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return PyVal::FALSE;
            };
            let o_orig = py_getattr(other, "__origin__");
            if has_exc() {
                clear_exc();
                return PyVal::FALSE;
            }
            let o_args = py_getattr(other, "__args__");
            if has_exc() {
                clear_exc();
                return PyVal::FALSE;
            }
            let o_vec = collect_iterable(o_args);
            PyVal::from_bool(
                py_eq(eq_origin, o_orig)
                    && eq_args.len() == o_vec.len()
                    && eq_args.iter().zip(o_vec.iter()).all(|(&a, &b)| py_eq(a, b)),
            )
        })),
    });
    let self_ref: std::sync::Arc<std::sync::Mutex<Option<PyVal>>> =
        std::sync::Arc::new(std::sync::Mutex::new(None));
    let sr1 = std::sync::Arc::clone(&self_ref);
    let or_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__or__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return with_rt(|rt| rt.not_implemented);
            };
            let me = sr1.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
            make_pep604_union(me, other)
        })),
    });
    let obj = crate::heap::alloc(PyObject::NativeObj {
        type_name: "types.GenericAlias".to_owned(),
        payload: crate::heap::NativePayload(std::sync::Arc::new(())),
        attrs: vec![
            ("__origin__".to_owned(), origin),
            ("__args__".to_owned(), args_tup),
            ("__call__".to_owned(), call_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__str__".to_owned(), repr_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__or__".to_owned(), or_fn),
        ],
    });
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}
