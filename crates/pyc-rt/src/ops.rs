//! Core Python runtime operations: arithmetic, comparisons, indexing/slicing, iteration,
//! unpacking, attributes, dunder dispatch, and re-entrancy-safe dynamic calls.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::builtins;
use crate::coro;
use crate::fmt;
use crate::gc;
use crate::heap::{
    BuiltinMethodKind, BuiltinType, CompiledThunk, PyException, PyFunc, PyGenKind, PyInstance,
    PyIter, PyObject, dec_ref, with_rt, with_rt_mut, with_thread, with_thread_mut,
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
    with_thread(|ts| ts.pending_exc.unwrap_or(PyVal::NONE))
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

/// Sets a pending exception on the calling thread from `raise [exc]`.
pub fn raise_val(exc: Option<PyVal>) {
    if let Some(v) = exc {
        let to_set = with_rt_mut(|rt| {
            if let Some(id) = v.as_obj() {
                if matches!(rt.get(id), Some(PyObject::Exception(_))) {
                    rt.inc_ref_val(v);
                    return Some(v);
                }
                if let Some(PyObject::Class(c)) = rt.get(id).cloned()
                    && c.is_exception
                {
                    let inst = rt.alloc(PyObject::Exception(PyException {
                        class: v,
                        type_name: c.name,
                        args: Vec::new(),
                        exceptions: None,
                    }));
                    rt.inc_ref_val(inst);
                    return Some(inst);
                }
            }
            rt.raise_msg("TypeError", "exceptions must derive from BaseException");
            None
        });
        if let Some(inst) = to_set {
            let old = with_thread_mut(|ts| {
                if ts.captured_tb.is_empty() && !ts.tb_stack.is_empty() {
                    ts.captured_tb = ts.tb_stack.clone();
                }
                ts.pending_exc.replace(inst)
            });
            if let Some(o) = old {
                dec_ref(o);
            }
        }
    } else if !has_exc() {
        with_rt_mut(|rt| {
            rt.raise_msg("RuntimeError", "No active exception to reraise");
        });
    }
}

/// Checks if exception `exc` matches `exc_type` (single exception class or tuple of classes).
pub fn exc_matches(exc: PyVal, exc_type: PyVal) -> bool {
    with_rt(|rt| {
        let Some(exc_cls) = exc.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Exception(e)) => Some(e.class),
            _ => None,
        }) else {
            return false;
        };
        if let Some(tid) = exc_type.as_obj()
            && let Some(PyObject::Tuple(elts)) = rt.get(tid)
        {
            return elts.iter().any(|&t| rt.is_subclass(exc_cls, t));
        }
        rt.is_subclass(exc_cls, exc_type)
    })
}

/// Exact Python floor division toward `-inf` for `i64` (sets `ZeroDivisionError` if `b == 0`).
pub fn py_i64_floordiv(a: i64, b: i64) -> i64 {
    if b == 0 {
        with_rt_mut(|rt| {
            rt.raise_msg("ZeroDivisionError", "integer division or modulo by zero");
        });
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
        with_rt_mut(|rt| {
            rt.raise_msg("ZeroDivisionError", "integer modulo by zero");
        });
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

    // Check custom instance or NativeObj `__bool__` / `__len__` without holding lock!
    let custom = with_rt(|rt| {
        let id = v.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Instance(inst)) => {
                if let Some(m) = rt.class_lookup(inst.class, "__bool__") {
                    return Some((m, true, false));
                }
                if let Some(m) = rt.class_lookup(inst.class, "__len__") {
                    return Some((m, false, false));
                }
                None
            }
            Some(PyObject::NativeObj { attrs, .. }) => {
                if let Some((_, m)) = attrs.iter().find(|(k, _)| k == "__bool__") {
                    return Some((*m, true, true));
                }
                if let Some((_, m)) = attrs.iter().find(|(k, _)| k == "__len__") {
                    return Some((*m, false, true));
                }
                None
            }
            _ => None,
        }
    });
    if let Some((method, is_bool, bound)) = custom {
        let res = if bound {
            call_value(method, &[], &[])
        } else {
            call_value(method, &[v], &[])
        };
        if has_exc() {
            return false;
        }
        return if is_bool {
            res.as_bool().unwrap_or(true)
        } else {
            with_rt(|rt| rt.as_i64(res).unwrap_or(1) != 0)
        };
    }

    with_rt(|rt| {
        let Some(id) = v.as_obj() else {
            return false;
        };
        match rt.get(id) {
            Some(PyObject::BigInt(bi)) => !bi.is_zero(),
            Some(PyObject::Complex(r, i)) => *r != 0.0 || *i != 0.0,
            Some(PyObject::Str(s)) => !s.is_empty(),
            Some(PyObject::Bytes(b)) => !b.is_empty(),
            Some(PyObject::List(xs)) => !xs.is_empty(),
            Some(PyObject::Tuple(xs)) => !xs.is_empty(),
            Some(PyObject::Dict(pairs)) => !pairs.is_empty(),
            Some(PyObject::Set(xs)) => !xs.is_empty(),
            Some(PyObject::Range { start, stop, step }) => range_len(*start, *stop, *step) > 0,
            _ => true,
        }
    })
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
    let custom = with_rt(|rt| {
        let id = v.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Instance(inst)) => rt.class_lookup(inst.class, "__len__").map(|m| (m, false)),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__len__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    });
    if let Some((method, bound)) = custom {
        let res = if bound {
            call_value(method, &[], &[])
        } else {
            call_value(method, &[v], &[])
        };
        if has_exc() {
            return None;
        }
        return with_rt(|rt| rt.as_i64(res));
    }

    with_rt(|rt| {
        let id = v.as_obj()?;
        match rt.get(id)? {
            PyObject::Str(s) => Some(s.chars().count() as i64),
            PyObject::Bytes(b) => Some(b.len() as i64),
            PyObject::List(xs) => Some(xs.len() as i64),
            PyObject::Tuple(xs) => Some(xs.len() as i64),
            PyObject::Dict(pairs) => Some(pairs.len() as i64),
            PyObject::Set(xs) => Some(xs.len() as i64),
            PyObject::Range { start, stop, step } => Some(range_len(*start, *stop, *step)),
            _ => None,
        }
    })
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
    let (nat_lm, nat_rm) = with_rt(|rt| {
        let lm = lhs.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::NativeObj { attrs, .. }) => {
                attrs.iter().find(|(k, _)| k == dunder_name).map(|(_, v)| *v)
            }
            _ => None,
        });
        let rm = rhs.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == rdunder_name)
                .map(|(_, v)| *v),
            _ => None,
        });
        (lm, rm)
    });
    if let Some(m) = nat_lm {
        let r = call_value(m, &[rhs], &[]);
        if has_exc() {
            return PyVal::NONE;
        }
        if !with_rt(|rt| rt.is_not_implemented(r)) {
            return r;
        }
    }
    if let Some(m) = nat_rm {
        let r = call_value(m, &[lhs], &[]);
        if has_exc() {
            return PyVal::NONE;
        }
        if !with_rt(|rt| rt.is_not_implemented(r)) {
            return r;
        }
    }

    let (lhs_cls, rhs_cls, lhs_method, rhs_rmethod, rhs_is_strict_sub) = with_rt(|rt| {
        let lc = lhs.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Instance(inst)) => Some(inst.class),
            _ => None,
        });
        let rc = rhs.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Instance(inst)) => Some(inst.class),
            _ => None,
        });
        let lm = lc.and_then(|c| rt.class_lookup(c, dunder_name));
        let rm = rc.and_then(|c| rt.class_lookup(c, rdunder_name));
        let strict_sub = match (lc, rc) {
            (Some(l), Some(r)) if l != r => rt.is_subclass(r, l) && rm.is_some() && rt.class_lookup(l, rdunder_name) != rm,
            _ => false,
        };
        (lc, rc, lm, rm, strict_sub)
    });

    if lhs_cls.is_some() || rhs_cls.is_some() {
        let mut tried_r = false;
        // CPython rule: if type(rhs) is a strict subclass of type(lhs) and overrides __r<op>__, try it FIRST!
        if rhs_is_strict_sub && let Some(rm) = rhs_rmethod {
            tried_r = true;
            let r = call_value(rm, &[rhs, lhs], &[]);
            if has_exc() {
                return PyVal::NONE;
            }
            if !with_rt(|rt| rt.is_not_implemented(r)) {
                return r;
            }
        }
        if let Some(lm) = lhs_method {
            let r = call_value(lm, &[lhs, rhs], &[]);
            if has_exc() {
                return PyVal::NONE;
            }
            if !with_rt(|rt| rt.is_not_implemented(r)) {
                return r;
            }
        }
        if !tried_r && let Some(rm) = rhs_rmethod {
            let r = call_value(rm, &[rhs, lhs], &[]);
            if has_exc() {
                return PyVal::NONE;
            }
            if !with_rt(|rt| rt.is_not_implemented(r)) {
                return r;
            }
        }
        // Both returned NotImplemented (or neither defined the op) -> TypeError!
        return with_rt_mut(|rt| {
            rt.raise_msg("TypeError", "unsupported operand type(s) for binary operator")
        });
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
                    return with_rt_mut(|rt| rt.raise_msg("ZeroDivisionError", "division by zero"));
                }
                return PyVal::from_float((a as f64) / (b as f64));
            }
            BINOP_FLOORDIV => {
                if b == 0 {
                    return with_rt_mut(|rt| {
                        rt.raise_msg("ZeroDivisionError", "integer division or modulo by zero")
                    });
                }
                let q = py_i64_floordiv(a, b);
                return with_rt_mut(|rt| rt.make_int(q));
            }
            BINOP_MOD => {
                if b == 0 {
                    return with_rt_mut(|rt| {
                        rt.raise_msg("ZeroDivisionError", "integer modulo by zero")
                    });
                }
                let r = py_i64_mod(a, b);
                return with_rt_mut(|rt| rt.make_int(r));
            }
            BINOP_BITAND => return with_rt_mut(|rt| rt.make_int(a & b)),
            BINOP_BITOR => return with_rt_mut(|rt| rt.make_int(a | b)),
            BINOP_BITXOR => return with_rt_mut(|rt| rt.make_int(a ^ b)),
            _ => {}
        }
    }

    // 3. General BigInt / Float / Complex / Str / List / Tuple / Set / Dict operations.
    let res = with_rt_mut(|rt| {
        // Exact arbitrary-precision integer arithmetic (`int` / `bool` / `BigInt`).
        if let (Some(a), Some(b)) = (rt.as_bigint(lhs), rt.as_bigint(rhs))
            && !lhs.is_float()
            && !rhs.is_float()
        {
            return match op {
                BINOP_ADD => rt.make_bigint(a + b),
                BINOP_SUB => rt.make_bigint(a - b),
                BINOP_MUL => rt.make_bigint(a * b),
                BINOP_DIV => {
                    if b.is_zero() {
                        rt.raise_msg("ZeroDivisionError", "division by zero")
                    } else {
                        PyVal::from_float(
                            a.to_f64().unwrap_or(f64::INFINITY)
                                / b.to_f64().unwrap_or(f64::INFINITY),
                        )
                    }
                }
                BINOP_FLOORDIV => {
                    if b.is_zero() {
                        rt.raise_msg("ZeroDivisionError", "integer division or modulo by zero")
                    } else {
                        rt.make_bigint(bigint_div_floor(&a, &b))
                    }
                }
                BINOP_MOD => {
                    if b.is_zero() {
                        rt.raise_msg("ZeroDivisionError", "integer modulo by zero")
                    } else {
                        rt.make_bigint(bigint_mod_floor(&a, &b))
                    }
                }
                BINOP_POW => {
                    if b.is_negative() {
                        let af = a.to_f64().unwrap_or(0.0);
                        let bf = b.to_f64().unwrap_or(0.0);
                        if af == 0.0 {
                            rt.raise_msg("ZeroDivisionError", "0.0 cannot be raised to a negative power")
                        } else {
                            PyVal::from_float(af.powf(bf))
                        }
                    } else if let Some(exp) = b.to_u32() {
                        rt.make_bigint(a.pow(exp))
                    } else {
                        rt.raise_msg("OverflowError", "exponent too large")
                    }
                }
                BINOP_BITAND => rt.make_bigint(a & b),
                BINOP_BITOR => rt.make_bigint(a | b),
                BINOP_BITXOR => rt.make_bigint(a ^ b),
                BINOP_LSHIFT => {
                    if b.is_negative() {
                        rt.raise_msg("ValueError", "negative shift count")
                    } else if let Some(sh) = b.to_usize() {
                        rt.make_bigint(a << sh)
                    } else {
                        rt.raise_msg("OverflowError", "shift count too large")
                    }
                }
                BINOP_RSHIFT => {
                    if b.is_negative() {
                        rt.raise_msg("ValueError", "negative shift count")
                    } else if let Some(sh) = b.to_usize() {
                        rt.make_bigint(a >> sh)
                    } else {
                        rt.make_int(if a.is_negative() { -1 } else { 0 })
                    }
                }
                _ => rt.raise_msg("TypeError", "unsupported operand type(s)"),
            };
        }

        // Float / mixed numeric arithmetic.
        if (lhs.is_float() || rhs.is_float())
            && let (Some(a), Some(b)) = (rt.as_f64(lhs), rt.as_f64(rhs))
        {
            return match op {
                BINOP_ADD => PyVal::from_float(a + b),
                BINOP_SUB => PyVal::from_float(a - b),
                BINOP_MUL => PyVal::from_float(a * b),
                BINOP_DIV => {
                    if b == 0.0 {
                        rt.raise_msg("ZeroDivisionError", "float division by zero")
                    } else {
                        PyVal::from_float(a / b)
                    }
                }
                BINOP_FLOORDIV => {
                    if b == 0.0 {
                        rt.raise_msg("ZeroDivisionError", "float floor division by zero")
                    } else {
                        PyVal::from_float((a / b).floor())
                    }
                }
                BINOP_MOD => {
                    if b == 0.0 {
                        rt.raise_msg("ZeroDivisionError", "float modulo")
                    } else {
                        let q = (a / b).floor();
                        PyVal::from_float(a - q * b)
                    }
                }
                BINOP_POW => PyVal::from_float(a.powf(b)),
                _ => rt.raise_msg("TypeError", "unsupported float operand"),
            };
        }

        // Complex arithmetic.
        let as_complex = |v: PyVal| -> Option<(f64, f64)> {
            if let Some(id) = v.as_obj()
                && let Some(PyObject::Complex(r, i)) = rt.get(id)
            {
                return Some((*r, *i));
            }
            rt.as_f64(v).map(|r| (r, 0.0))
        };
        let lhs_is_complex = lhs
            .as_obj()
            .is_some_and(|id| matches!(rt.get(id), Some(PyObject::Complex(_, _))));
        let rhs_is_complex = rhs
            .as_obj()
            .is_some_and(|id| matches!(rt.get(id), Some(PyObject::Complex(_, _))));
        if (lhs_is_complex || rhs_is_complex)
            && let (Some((ar, ai)), Some((br, bi))) = (as_complex(lhs), as_complex(rhs))
        {
            return match op {
                BINOP_ADD => rt.alloc(PyObject::Complex(ar + br, ai + bi)),
                BINOP_SUB => rt.alloc(PyObject::Complex(ar - br, ai - bi)),
                BINOP_MUL => rt.alloc(PyObject::Complex(ar * br - ai * bi, ar * bi + ai * br)),
                BINOP_DIV => {
                    let denom = br * br + bi * bi;
                    if denom == 0.0 {
                        rt.raise_msg("ZeroDivisionError", "complex division by zero")
                    } else {
                        rt.alloc(PyObject::Complex(
                            (ar * br + ai * bi) / denom,
                            (ai * br - ar * bi) / denom,
                        ))
                    }
                }
                _ => rt.raise_msg("TypeError", "unsupported complex operation"),
            };
        }

        // String concatenation & repetition (`"a" + "b"`, `"a" * 3`, `3 * "a"`).
        let lhs_obj = lhs.as_obj().and_then(|id| rt.get(id).cloned());
        let rhs_obj = rhs.as_obj().and_then(|id| rt.get(id).cloned());

        match (op, lhs_obj, rhs_obj) {
            (BINOP_ADD, Some(PyObject::Str(a)), Some(PyObject::Str(b))) => {
                rt.make_str(format!("{a}{b}"))
            }
            (BINOP_MUL, Some(PyObject::Str(s)), _) if rt.as_i64(rhs).is_some() => {
                let n = rt.as_i64(rhs).unwrap_or(0).max(0) as usize;
                rt.make_str(s.repeat(n))
            }
            (BINOP_MUL, _, Some(PyObject::Str(s))) if rt.as_i64(lhs).is_some() => {
                let n = rt.as_i64(lhs).unwrap_or(0).max(0) as usize;
                rt.make_str(s.repeat(n))
            }
            (BINOP_ADD, Some(PyObject::Bytes(mut a)), Some(PyObject::Bytes(b))) => {
                a.extend_from_slice(&b);
                rt.alloc(PyObject::Bytes(a))
            }
            (BINOP_MUL, Some(PyObject::Bytes(bs)), _) if rt.as_i64(rhs).is_some() => {
                let n = rt.as_i64(rhs).unwrap_or(0).max(0) as usize;
                rt.alloc(PyObject::Bytes(bs.repeat(n)))
            }
            (BINOP_MUL, _, Some(PyObject::Bytes(bs))) if rt.as_i64(lhs).is_some() => {
                let n = rt.as_i64(lhs).unwrap_or(0).max(0) as usize;
                rt.alloc(PyObject::Bytes(bs.repeat(n)))
            }
            (BINOP_ADD, Some(PyObject::List(a)), Some(PyObject::List(b))) => {
                let res = a.concat_with(&b, |bi| rt.alloc(PyObject::BigInt(bi)));
                rt.alloc_pylist(res)
            }
            (BINOP_MUL, Some(PyObject::List(xs)), _) if rt.as_i64(rhs).is_some() => {
                let n = rt.as_i64(rhs).unwrap_or(0).max(0) as usize;
                rt.alloc_pylist(xs.repeat(n))
            }
            (BINOP_MUL, _, Some(PyObject::List(xs))) if rt.as_i64(lhs).is_some() => {
                let n = rt.as_i64(lhs).unwrap_or(0).max(0) as usize;
                rt.alloc_pylist(xs.repeat(n))
            }
            (BINOP_ADD, Some(PyObject::Tuple(mut a)), Some(PyObject::Tuple(b))) => {
                a.extend(b);
                rt.alloc(PyObject::Tuple(a))
            }
            (BINOP_MUL, Some(PyObject::Tuple(xs)), _) if rt.as_i64(rhs).is_some() => {
                let n = rt.as_i64(rhs).unwrap_or(0).max(0) as usize;
                let mut out = Vec::with_capacity(xs.len().saturating_mul(n));
                for _ in 0..n {
                    out.extend_from_slice(&xs);
                }
                rt.alloc(PyObject::Tuple(out))
            }
            (BINOP_MUL, _, Some(PyObject::Tuple(xs))) if rt.as_i64(lhs).is_some() => {
                let n = rt.as_i64(lhs).unwrap_or(0).max(0) as usize;
                let mut out = Vec::with_capacity(xs.len().saturating_mul(n));
                for _ in 0..n {
                    out.extend_from_slice(&xs);
                }
                rt.alloc(PyObject::Tuple(out))
            }
            (BINOP_BITOR, Some(PyObject::Dict(_)), Some(PyObject::Dict(_)))
            | (
                BINOP_BITOR | BINOP_BITAND | BINOP_SUB | BINOP_BITXOR,
                Some(PyObject::Set(_)),
                Some(PyObject::Set(_)),
            ) => {
                // Handled below using structural `py_eq` without holding `RUNTIME` borrow!
                PyVal::STOP_ITER
            }
            _ => rt.raise_msg("TypeError", "unsupported operand type(s) for binary operator"),
        }
    });

    // Finish Dict `|` and Set `|`, `&`, `-`, `^` using full structural `py_eq`.
    if !res.is_stop_iter() {
        return res;
    }

    enum SetOrDict {
        Dict(Vec<(PyVal, PyVal)>, Vec<(PyVal, PyVal)>),
        Set(Vec<PyVal>, Vec<PyVal>),
    }
    let sd = with_rt(|rt| {
        let (Some(aid), Some(bid)) = (lhs.as_obj(), rhs.as_obj()) else {
            return None;
        };
        match (rt.get(aid), rt.get(bid)) {
            (Some(PyObject::Dict(a)), Some(PyObject::Dict(b))) => {
                Some(SetOrDict::Dict(a.clone(), b.clone()))
            }
            (Some(PyObject::Set(a)), Some(PyObject::Set(b))) => {
                Some(SetOrDict::Set(a.clone(), b.clone()))
            }
            _ => None,
        }
    });

    match sd {
        Some(SetOrDict::Dict(mut a, b)) => {
            for (k, v) in b {
                if let Some((_, slot)) = a.iter_mut().find(|(ek, _)| py_eq(*ek, k)) {
                    *slot = v;
                } else {
                    a.push((k, v));
                }
            }
            with_rt_mut(|rt| rt.alloc(PyObject::Dict(a)))
        }
        Some(SetOrDict::Set(a, b)) => {
            let out: Vec<PyVal> = match op {
                BINOP_BITOR => {
                    let mut res = a;
                    for item in b {
                        if !res.iter().any(|&x| py_eq(x, item)) {
                            res.push(item);
                        }
                    }
                    res
                }
                BINOP_BITAND => a
                    .into_iter()
                    .filter(|&x| b.iter().any(|&y| py_eq(x, y)))
                    .collect(),
                BINOP_SUB => a
                    .into_iter()
                    .filter(|&x| !b.iter().any(|&y| py_eq(x, y)))
                    .collect(),
                BINOP_BITXOR => {
                    let mut res: Vec<PyVal> = a
                        .iter()
                        .copied()
                        .filter(|&x| !b.iter().any(|&y| py_eq(x, y)))
                        .collect();
                    for item in b {
                        if !a.iter().any(|&x| py_eq(x, item))
                            && !res.iter().any(|&x| py_eq(x, item))
                        {
                            res.push(item);
                        }
                    }
                    res
                }
                _ => Vec::new(),
            };
            with_rt_mut(|rt| rt.alloc(PyObject::Set(out)))
        }
        None => PyVal::NONE,
    }
}

/// Dynamic in-place binary operator (`+=`, `-=`, `*=`, `|=`, etc.) honoring `__i<op>__` dunders
/// and in-place container mutation (`list +=`, `dict |=`, `set |=`), falling back to [`py_binop`].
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
    let inst_method = with_rt(|rt| {
        if let Some(id) = lhs.as_obj()
            && let Some(PyObject::Instance(inst)) = rt.get(id)
        {
            return rt.class_lookup(inst.class, idunder);
        }
        None
    });
    if let Some(method) = inst_method {
        let res = call_value(method, &[lhs, rhs], &[]);
        if has_exc() {
            return PyVal::NONE;
        }
        if !with_rt(|rt| rt.is_not_implemented(res)) {
            return res;
        }
    }

    // 2. Built-in mutable container in-place operations (`list +=`, `dict |=`, `set |=`).
    enum InplaceBuiltin {
        ListExtend,
        DictUpdate,
        SetUpdate,
        Fallback,
    }
    let kind = with_rt(|rt| {
        let Some(lid) = lhs.as_obj() else {
            return InplaceBuiltin::Fallback;
        };
        match (op, rt.get(lid)) {
            (BINOP_ADD, Some(PyObject::List(_))) => InplaceBuiltin::ListExtend,
            (BINOP_BITOR, Some(PyObject::Dict(_))) => InplaceBuiltin::DictUpdate,
            (BINOP_BITOR, Some(PyObject::Set(_))) => InplaceBuiltin::SetUpdate,
            _ => InplaceBuiltin::Fallback,
        }
    });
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
    let custom = with_rt(|rt| {
        let id = val.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Instance(inst)) => rt.class_lookup(inst.class, dunder).map(|m| (m, false)),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == dunder)
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    });
    if let Some((m, bound)) = custom {
        return if bound {
            call_value(m, &[], &[])
        } else {
            call_value(m, &[val], &[])
        };
    }

    with_rt_mut(|rt| {
        if let Some(bi) = rt.as_bigint(val)
            && !val.is_float()
        {
            return match op {
                UNARY_POS => rt.make_bigint(bi),
                UNARY_NEG => rt.make_bigint(-bi),
                UNARY_INVERT => rt.make_bigint(!bi),
                _ => PyVal::NONE,
            };
        }
        if let Some(f) = val.as_float() {
            return match op {
                UNARY_POS => PyVal::from_float(f),
                UNARY_NEG => PyVal::from_float(-f),
                _ => rt.raise_msg("TypeError", "bad operand type for unary ~: 'float'"),
            };
        }
        rt.raise_msg("TypeError", "bad operand type for unary operator")
    })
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
    let (lhs_eq, rhs_eq) = with_rt(|rt| {
        let le = a.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Instance(inst)) => {
                rt.class_lookup(inst.class, "__eq__").map(|m| (m, false))
            }
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__eq__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        });
        let re = b.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Instance(inst)) => {
                rt.class_lookup(inst.class, "__eq__").map(|m| (m, false))
            }
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__eq__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        });
        (le, re)
    });
    if let Some((m, bound)) = lhs_eq {
        let res = if bound {
            call_value(m, &[b], &[])
        } else {
            call_value(m, &[a, b], &[])
        };
        if has_exc() {
            return false;
        }
        if !with_rt(|rt| rt.is_not_implemented(res)) {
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
        if !with_rt(|rt| rt.is_not_implemented(res)) {
            return py_truthy(res);
        }
    }

    // Numeric cross-type equality (`1 == 1.0 == True`).
    let num_eq = with_rt(|rt| {
        if let (Some(ai), Some(bi)) = (rt.as_bigint(a), rt.as_bigint(b))
            && !a.is_float()
            && !b.is_float()
        {
            return Some(ai == bi);
        }
        if (a.is_float() || b.is_float())
            && let (Some(af), Some(bf)) = (rt.as_f64(a), rt.as_f64(b))
        {
            return Some(af == bf);
        }
        None
    });
    if let Some(eq) = num_eq {
        return eq;
    }

    // Snapshot containers for recursive equality without holding `RUNTIME` borrow!
    enum Pair {
        Bool(bool),
        Seq(Vec<PyVal>, Vec<PyVal>),
        Dict(Vec<(PyVal, PyVal)>, Vec<(PyVal, PyVal)>),
        Set(Vec<PyVal>, Vec<PyVal>),
    }

    let pair = with_rt_mut(|rt| {
        let (Some(aid), Some(bid)) = (a.as_obj(), b.as_obj()) else {
            return Pair::Bool(false);
        };
        if matches!(rt.get(aid), Some(PyObject::List(_)))
            && matches!(rt.get(bid), Some(PyObject::List(_)))
        {
            let la = match rt.get(aid) {
                Some(PyObject::List(x)) => x.len(),
                _ => 0,
            };
            let lb = match rt.get(bid) {
                Some(PyObject::List(y)) => y.len(),
                _ => 0,
            };
            if la != lb {
                return Pair::Bool(false);
            }
            let xs = rt.list_to_vals(aid).unwrap_or_default();
            let ys = rt.list_to_vals(bid).unwrap_or_default();
            return Pair::Seq(xs, ys);
        }
        match (rt.get(aid), rt.get(bid)) {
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
                    Pair::Dict(x.clone(), y.clone())
                }
            }
            (Some(PyObject::Set(x)), Some(PyObject::Set(y))) => {
                if x.len() != y.len() {
                    Pair::Bool(false)
                } else {
                    Pair::Set(x.clone(), y.clone())
                }
            }
            _ => Pair::Bool(false),
        }
    });

    match pair {
        Pair::Bool(eq) => eq,
        Pair::Seq(xs, ys) => xs.iter().zip(ys.iter()).all(|(&x, &y)| py_eq(x, y)),
        Pair::Dict(xs, ys) => xs.iter().all(|&(k, v)| {
            ys.iter()
                .find(|&&(yk, _)| py_eq(k, yk))
                .is_some_and(|&(_, yv)| py_eq(v, yv))
        }),
        Pair::Set(xs, ys) => xs.iter().all(|&x| ys.iter().any(|&y| py_eq(x, y))),
    }
}

/// Total/partial Python ordering (`<`, `<=`, `>`, `>=`) for numbers, strings, lists, tuples, instances.
pub fn py_order(a: PyVal, b: PyVal) -> Option<Ordering> {
    // Fast inline int/bool/float.
    if let (Some(ai), Some(bi)) = (a.as_inline_int(), b.as_inline_int()) {
        return Some(ai.cmp(&bi));
    }

    let num_ord = with_rt(|rt| {
        if let (Some(ai), Some(bi)) = (rt.as_bigint(a), rt.as_bigint(b))
            && !a.is_float()
            && !b.is_float()
        {
            return Some(Some(ai.cmp(&bi)));
        }
        if (a.is_float() || b.is_float())
            && let (Some(af), Some(bf)) = (rt.as_f64(a), rt.as_f64(b))
        {
            return Some(af.partial_cmp(&bf));
        }
        None
    });
    if let Some(ord) = num_ord {
        return ord;
    }

    enum SeqPair {
        Done(Option<Ordering>),
        Seq(Vec<PyVal>, Vec<PyVal>),
    }

    let sp = with_rt_mut(|rt| {
        let (Some(aid), Some(bid)) = (a.as_obj(), b.as_obj()) else {
            return SeqPair::Done(None);
        };
        if matches!(rt.get(aid), Some(PyObject::List(_)))
            && matches!(rt.get(bid), Some(PyObject::List(_)))
        {
            let xs = rt.list_to_vals(aid).unwrap_or_default();
            let ys = rt.list_to_vals(bid).unwrap_or_default();
            return SeqPair::Seq(xs, ys);
        }
        match (rt.get(aid), rt.get(bid)) {
            (Some(PyObject::Str(x)), Some(PyObject::Str(y))) => SeqPair::Done(Some(x.cmp(y))),
            (Some(PyObject::Bytes(x)), Some(PyObject::Bytes(y))) => SeqPair::Done(Some(x.cmp(y))),
            (Some(PyObject::Tuple(x)), Some(PyObject::Tuple(y))) => {
                SeqPair::Seq(x.clone(), y.clone())
            }
            _ => SeqPair::Done(None),
        }
    });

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
    let custom = with_rt(|rt| {
        let id = container.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Instance(inst)) => rt
                .class_lookup(inst.class, "__contains__")
                .map(|m| (m, false)),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__contains__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    });
    if let Some((m, bound)) = custom {
        let res = if bound {
            call_value(m, &[needle], &[])
        } else {
            call_value(m, &[container, needle], &[])
        };
        if !has_exc() {
            return py_truthy(res);
        }
    }

    enum Check {
        Result(bool),
        Items(Vec<PyVal>),
        Iter(PyVal),
    }

    let chk = with_rt_mut(|rt| {
        let Some(cid) = container.as_obj() else {
            return Check::Result(false);
        };
        if matches!(rt.get(cid), Some(PyObject::List(_))) {
            return Check::Items(rt.list_to_vals(cid).unwrap_or_default());
        }
        match rt.get(cid) {
            Some(PyObject::Str(hay)) => {
                let sub = needle.as_obj().and_then(|nid| match rt.get(nid) {
                    Some(PyObject::Str(s)) => Some(s.as_str()),
                    _ => None,
                });
                match sub {
                    Some(s) => Check::Result(hay.contains(s)),
                    None => Check::Result(false),
                }
            }
            Some(PyObject::Tuple(xs)) | Some(PyObject::Set(xs)) => {
                Check::Items(xs.clone())
            }
            Some(PyObject::Dict(pairs)) => {
                Check::Items(pairs.iter().map(|&(k, _)| k).collect())
            }
            Some(PyObject::Range { start, stop, step }) => {
                let Some(n) = rt.as_i64(needle) else {
                    return Check::Result(false);
                };
                let in_bounds = if *step > 0 {
                    n >= *start && n < *stop && (n - *start) % *step == 0
                } else if *step < 0 {
                    n <= *start && n > *stop && (*start - n) % (-*step) == 0
                } else {
                    false
                };
                Check::Result(in_bounds)
            }
            _ => Check::Iter(container),
        }
    });

    match chk {
        Check::Result(b) => b,
        Check::Items(xs) => xs.iter().any(|&x| py_eq(needle, x)),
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
            let custom_ne = with_rt(|rt| {
                lhs.as_obj().and_then(|id| match rt.get(id) {
                    Some(PyObject::Instance(inst)) => {
                        rt.class_lookup(inst.class, "__ne__").map(|m| (m, false))
                    }
                    Some(PyObject::NativeObj { attrs, .. }) => attrs
                        .iter()
                        .find(|(k, _)| k == "__ne__")
                        .map(|(_, m)| (*m, true)),
                    _ => None,
                })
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
                if !with_rt(|rt| rt.is_not_implemented(r)) {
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
            let (lm, rm) = with_rt(|rt| {
                let l = lhs.as_obj().and_then(|id| match rt.get(id) {
                    Some(PyObject::Instance(inst)) => {
                        rt.class_lookup(inst.class, dunder).map(|m| (m, false))
                    }
                    Some(PyObject::NativeObj { attrs, .. }) => attrs
                        .iter()
                        .find(|(k, _)| k == dunder)
                        .map(|(_, m)| (*m, true)),
                    _ => None,
                });
                let r = rhs.as_obj().and_then(|id| match rt.get(id) {
                    Some(PyObject::Instance(inst)) => {
                        rt.class_lookup(inst.class, rdunder).map(|m| (m, false))
                    }
                    Some(PyObject::NativeObj { attrs, .. }) => attrs
                        .iter()
                        .find(|(k, _)| k == rdunder)
                        .map(|(_, m)| (*m, true)),
                    _ => None,
                });
                (l, r)
            });
            if let Some((m, bound)) = lm {
                let res = if bound {
                    call_value(m, &[rhs], &[])
                } else {
                    call_value(m, &[lhs, rhs], &[])
                };
                if has_exc() {
                    return PyVal::NONE;
                }
                if !with_rt(|rt| rt.is_not_implemented(res)) {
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
                if !with_rt(|rt| rt.is_not_implemented(res)) {
                    return res;
                }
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
                with_rt_mut(|rt| rt.raise_msg("TypeError", "unorderable types in comparison"))
            }
        }
        _ => PyVal::FALSE,
    }
}

/// Adjusts Python slice `(start, stop, step)` against sequence length `len` matching CPython exactly.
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
    let custom = with_rt(|rt| {
        let id = obj.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Instance(inst)) => rt
                .class_lookup(inst.class, "__getitem__")
                .map(|m| (m, false)),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__getitem__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    });
    if let Some((m, bound)) = custom {
        return if bound {
            call_value(m, &[key], &[])
        } else {
            call_value(m, &[obj, key], &[])
        };
    }

    // Dict lookup requires `py_eq`, so snapshot entries cleanly.
    let dict_entries = with_rt(|rt| {
        obj.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Dict(pairs)) => Some(pairs.clone()),
            _ => None,
        })
    });
    if let Some(pairs) = dict_entries {
        for (k, v) in pairs {
            if py_eq(k, key) {
                return v;
            }
        }
        let kstr = fmt::py_repr(key);
        return with_rt_mut(|rt| rt.raise_msg("KeyError", kstr));
    }

    with_rt_mut(|rt| {
        let Some(oid) = obj.as_obj() else {
            return rt.raise_msg("TypeError", "object is not subscriptable");
        };
        let slice_spec = key.as_obj().and_then(|kid| match rt.get(kid) {
            Some(PyObject::Slice { start, stop, step }) => Some((*start, *stop, *step)),
            _ => None,
        });
        let int_idx = rt.as_i64(key);

        #[allow(clippy::large_enum_variant)]
        enum GetRes {
            Val(PyVal),
            Alloc(PyObject),
            Int(i64),
            Err(&'static str, &'static str),
        }

        let res = match rt.get(oid) {
            Some(PyObject::List(xs)) => {
                if let Some((s, e, st)) = slice_spec {
                    match compute_slice_indices(xs.len(), s, e, st) {
                        Ok(idxs) => GetRes::Alloc(PyObject::List(xs.slice_by_indices(&idxs))),
                        Err(msg) => GetRes::Err("ValueError", msg),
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
            Some(PyObject::Tuple(xs)) => {
                if let Some((s, e, st)) = slice_spec {
                    match compute_slice_indices(xs.len(), s, e, st) {
                        Ok(idxs) => {
                            let sliced: Vec<PyVal> = idxs.into_iter().map(|i| xs[i]).collect();
                            GetRes::Alloc(PyObject::Tuple(sliced))
                        }
                        Err(msg) => GetRes::Err("ValueError", msg),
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
            Some(PyObject::Str(s)) => {
                let chars: Vec<char> = s.chars().collect();
                if let Some((lo, hi, st)) = slice_spec {
                    match compute_slice_indices(chars.len(), lo, hi, st) {
                        Ok(idxs) => {
                            let sliced: String = idxs.into_iter().map(|i| chars[i]).collect();
                            GetRes::Alloc(PyObject::Str(sliced))
                        }
                        Err(msg) => GetRes::Err("ValueError", msg),
                    }
                } else if let Some(mut i) = int_idx {
                    if i < 0 {
                        i += chars.len() as i64;
                    }
                    if i >= 0 && (i as usize) < chars.len() {
                        GetRes::Alloc(PyObject::Str(chars[i as usize].to_string()))
                    } else {
                        GetRes::Err("IndexError", "string index out of range")
                    }
                } else {
                    GetRes::Err("TypeError", "string indices must be integers or slices")
                }
            }
            Some(PyObject::Bytes(bs)) => {
                if let Some((lo, hi, st)) = slice_spec {
                    match compute_slice_indices(bs.len(), lo, hi, st) {
                        Ok(idxs) => {
                            let sliced: Vec<u8> = idxs.into_iter().map(|i| bs[i]).collect();
                            GetRes::Alloc(PyObject::Bytes(sliced))
                        }
                        Err(msg) => GetRes::Err("ValueError", msg),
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
            Some(PyObject::Range { start, stop, step }) => {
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
        };

        match res {
            GetRes::Val(v) => v,
            GetRes::Alloc(o) => rt.alloc(o),
            GetRes::Int(n) => rt.make_int(n),
            GetRes::Err(kind, msg) => rt.raise_msg(kind, msg),
        }
    })
}

/// Subscript write (`obj[key] = val`).
pub fn py_setitem(obj: PyVal, key: PyVal, val: PyVal) {
    let custom = with_rt(|rt| {
        let id = obj.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Instance(inst)) => rt
                .class_lookup(inst.class, "__setitem__")
                .map(|m| (m, false)),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__setitem__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    });
    if let Some((m, bound)) = custom {
        let _ = if bound {
            call_value(m, &[key, val], &[])
        } else {
            call_value(m, &[obj, key, val], &[])
        };
        return;
    }

    let is_dict = with_rt(|rt| {
        obj.as_obj()
            .is_some_and(|id| matches!(rt.get(id), Some(PyObject::Dict(_))))
    });
    if is_dict {
        py_dict_set(obj, key, val);
        return;
    }

    let replaced = with_rt_mut(|rt| {
        let Some(oid) = obj.as_obj() else {
            rt.raise_msg("TypeError", "object does not support item assignment");
            return None;
        };
        let int_idx = rt.as_i64(key);
        let list_len = match rt.get(oid) {
            Some(PyObject::List(xs)) => Some(xs.len()),
            _ => None,
        };
        if let Some(len) = list_len {
            if let Some(mut i) = int_idx {
                if i < 0 {
                    i += len as i64;
                }
                if i >= 0 && (i as usize) < len {
                    return rt.list_set(oid, i as usize, val);
                }
                rt.raise_msg("IndexError", "list assignment index out of range");
            } else {
                rt.raise_msg("TypeError", "list indices must be integers");
            }
        } else {
            rt.raise_msg("TypeError", "object does not support item assignment");
        }
        None
    });
    if let Some(old) = replaced {
        dec_ref(old);
    }
}

/// Subscript delete (`del obj[key]`).
pub fn py_delitem(obj: PyVal, key: PyVal) {
    let custom = with_rt(|rt| {
        let id = obj.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Instance(inst)) => rt
                .class_lookup(inst.class, "__delitem__")
                .map(|m| (m, false)),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__delitem__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    });
    if let Some((m, bound)) = custom {
        let _ = if bound {
            call_value(m, &[key], &[])
        } else {
            call_value(m, &[obj, key], &[])
        };
        return;
    }

    let dict_entries = with_rt(|rt| {
        obj.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Dict(pairs)) => Some((id, pairs.clone())),
            _ => None,
        })
    });
    if let Some((did, pairs)) = dict_entries {
        if let Some(pos) = pairs.iter().position(|&(k, _)| py_eq(k, key)) {
            let removed = with_rt_mut(|rt| {
                if let Some(PyObject::Dict(p)) = rt.get_mut(did)
                    && pos < p.len()
                {
                    return Some(p.remove(pos));
                }
                None
            });
            if let Some((rk, rv)) = removed {
                dec_ref(rk);
                dec_ref(rv);
            }
        } else {
            let ks = fmt::py_repr(key);
            with_rt_mut(|rt| {
                rt.raise_msg("KeyError", ks);
            });
        }
        return;
    }

    let removed = with_rt_mut(|rt| {
        let Some(oid) = obj.as_obj() else {
            rt.raise_msg("TypeError", "object does not support item deletion");
            return None;
        };
        let int_idx = rt.as_i64(key);
        let list_len = match rt.get(oid) {
            Some(PyObject::List(xs)) => Some(xs.len()),
            _ => None,
        };
        if let Some(len) = list_len {
            if let Some(mut i) = int_idx {
                if i < 0 {
                    i += len as i64;
                }
                if i >= 0 && (i as usize) < len {
                    return rt.list_remove_at(oid, i as usize);
                }
                rt.raise_msg("IndexError", "list assignment index out of range");
            } else {
                rt.raise_msg("TypeError", "list indices must be integers");
            }
        } else {
            rt.raise_msg("TypeError", "object does not support item deletion");
        }
        None
    });
    if let Some(old) = removed {
        dec_ref(old);
    }
}

/// Inserts or updates `(key, val)` in dict `dict` while preserving Python 3.7+ insertion order.
pub fn py_dict_set(dict: PyVal, key: PyVal, val: PyVal) {
    let Some(did) = dict.as_obj() else {
        return;
    };
    let existing_keys: Vec<PyVal> = with_rt(|rt| match rt.get(did) {
        Some(PyObject::Dict(pairs)) => pairs.iter().map(|&(k, _)| k).collect(),
        _ => Vec::new(),
    });
    let found = existing_keys.iter().position(|&k| py_eq(k, key));
    let old_val = with_rt_mut(|rt| {
        rt.inc_ref_val(val);
        let mut replaced = None;
        let mut inserted_new = false;
        if let Some(PyObject::Dict(pairs)) = rt.get_mut(did) {
            if let Some(pos) = found
                && pos < pairs.len()
            {
                replaced = Some(std::mem::replace(&mut pairs[pos].1, val));
            } else {
                pairs.push((key, val));
                inserted_new = true;
            }
        }
        if inserted_new {
            rt.inc_ref_val(key);
        }
        replaced
    });
    if let Some(old) = old_val {
        dec_ref(old);
    }
}

/// Updates `dict` with all key-value pairs from `other`.
pub fn py_dict_update(dict: PyVal, other: PyVal) {
    let pairs: Option<Vec<(PyVal, PyVal)>> = with_rt(|rt| {
        other.as_obj().and_then(|oid| match rt.get(oid) {
            Some(PyObject::Dict(ps)) => Some(ps.clone()),
            _ => None,
        })
    });
    if let Some(ps) = pairs {
        for (k, v) in ps {
            py_dict_set(dict, k, v);
        }
    } else {
        with_rt_mut(|rt| {
            rt.raise_msg("TypeError", "dict update requires a mapping");
        });
    }
}

/// Inserts `item` into set `set` if not already equal to an existing element.
pub fn py_set_add(set: PyVal, item: PyVal) {
    let Some(sid) = set.as_obj() else {
        return;
    };
    let existing: Vec<PyVal> = with_rt(|rt| match rt.get(sid) {
        Some(PyObject::Set(xs)) => xs.clone(),
        _ => Vec::new(),
    });
    if existing.iter().any(|&x| py_eq(x, item)) {
        return;
    }
    with_rt_mut(|rt| {
        let mut added = false;
        if let Some(PyObject::Set(xs)) = rt.get_mut(sid) {
            xs.push(item);
            added = true;
        }
        if added {
            rt.inc_ref_val(item);
        }
    });
}

/// Adds all items from iterable `other` into `set`.
pub fn py_set_update(set: PyVal, other: PyVal) {
    let items = collect_iterable(other);
    if has_exc() {
        return;
    }
    for item in items {
        py_set_add(set, item);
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
    with_rt_mut(|rt| {
        for v in items {
            rt.list_push(lid, v);
        }
    });
}

/// Creates a Python iterator (`iter(obj)`).
pub fn py_get_iter(obj: PyVal) -> PyVal {
    // Check user instance or NativeObj `__iter__`.
    let custom = with_rt(|rt| {
        let id = obj.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Instance(inst)) => {
                rt.class_lookup(inst.class, "__iter__").map(|m| (m, false))
            }
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__iter__")
                .map(|(_, m)| (*m, true)),
            _ => None,
        }
    });
    if let Some((m, bound)) = custom {
        let res = if bound {
            call_value(m, &[], &[])
        } else {
            call_value(m, &[obj], &[])
        };
        if has_exc() {
            return PyVal::NONE;
        }
        let is_already_iter = with_rt(|rt| {
            res.as_obj().is_some_and(|id| {
                matches!(rt.get(id), Some(PyObject::Iterator(_)))
                    || matches!(rt.get(id), Some(PyObject::Generator(g)) if g.kind == PyGenKind::Generator)
            })
        });
        if is_already_iter {
            return res;
        }
        return with_rt_mut(|rt| rt.alloc(PyObject::Iterator(PyIter::Custom(res))));
    }

    with_rt_mut(|rt| {
        let Some(oid) = obj.as_obj() else {
            return rt.raise_msg("TypeError", "object is not iterable");
        };
        match rt.get(oid).cloned() {
            Some(PyObject::Iterator(_)) => obj,
            Some(PyObject::Generator(g)) if g.kind == PyGenKind::Generator => obj,
            Some(PyObject::List(_)) => rt.alloc(PyObject::Iterator(PyIter::ListRef {
                list_id: oid,
                pos: 0,
            })),
            Some(PyObject::Tuple(xs)) | Some(PyObject::Set(xs)) => {
                rt.alloc(PyObject::Iterator(PyIter::Seq { items: xs, pos: 0 }))
            }
            Some(PyObject::Dict(pairs)) => {
                let keys: Vec<PyVal> = pairs.into_iter().map(|(k, _)| k).collect();
                rt.alloc(PyObject::Iterator(PyIter::Seq {
                    items: keys,
                    pos: 0,
                }))
            }
            Some(PyObject::Str(s)) => {
                let items: Vec<PyVal> = s
                    .chars()
                    .map(|ch| rt.make_str(ch.to_string()))
                    .collect();
                rt.alloc(PyObject::Iterator(PyIter::Seq { items, pos: 0 }))
            }
            Some(PyObject::Bytes(bs)) => {
                let items: Vec<PyVal> = bs.into_iter().map(|b| rt.make_int(i64::from(b))).collect();
                rt.alloc(PyObject::Iterator(PyIter::Seq { items, pos: 0 }))
            }
            Some(PyObject::Range { start, stop, step }) => {
                rt.alloc(PyObject::Iterator(PyIter::Range {
                    cur: start,
                    stop,
                    step,
                }))
            }
            _ => rt.raise_msg("TypeError", "object is not iterable"),
        }
    })
}

/// Advances iterator `it`, returning the next item or `PyVal::STOP_ITER` on exhaustion.
pub fn py_iter_next(it: PyVal) -> PyVal {
    let Some(iid) = it.as_obj() else {
        return with_rt_mut(|rt| rt.raise_msg("TypeError", "object is not an iterator"));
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

    let step = with_rt_mut(|rt| match rt.get_mut(iid) {
        Some(PyObject::Generator(g)) if g.kind == PyGenKind::Generator => NextStep::Generator,
        Some(PyObject::Iterator(PyIter::Seq { items, pos })) => {
            if *pos < items.len() {
                let v = items[*pos];
                *pos += 1;
                NextStep::Ready(v)
            } else {
                NextStep::Ready(PyVal::STOP_ITER)
            }
        }
        Some(PyObject::Iterator(PyIter::ListRef { list_id, pos })) => {
            let lid = *list_id;
            let cur = *pos;
            *pos += 1;
            let item = rt.list_get(lid, cur);
            NextStep::Ready(item.unwrap_or(PyVal::STOP_ITER))
        }
        Some(PyObject::Iterator(PyIter::Range { cur, stop, step })) => {
            let c = *cur;
            let done = if *step > 0 { c >= *stop } else { c <= *stop };
            if done {
                NextStep::Ready(PyVal::STOP_ITER)
            } else {
                *cur = c.saturating_add(*step);
                NextStep::Ready(rt.make_int(c))
            }
        }
        Some(PyObject::Iterator(PyIter::Enumerate { inner, count })) => {
            let r = NextStep::Enumerate {
                inner: *inner,
                count: *count,
            };
            *count += 1;
            r
        }
        Some(PyObject::Iterator(PyIter::Zip { inners })) => NextStep::Zip(inners.clone()),
        Some(PyObject::Iterator(PyIter::Map { func, inners })) => NextStep::Map {
            func: *func,
            inners: inners.clone(),
        },
        Some(PyObject::Iterator(PyIter::Filter { func, inner })) => NextStep::Filter {
            func: *func,
            inner: *inner,
        },
        Some(PyObject::Iterator(PyIter::Custom(obj))) => NextStep::Custom(*obj),
        Some(PyObject::NativeObj { .. }) | Some(PyObject::Instance(_)) => NextStep::Custom(it),
        _ => NextStep::Ready(rt.raise_msg("TypeError", "object is not an iterator")),
    });

    match step {
        NextStep::Ready(v) => v,
        NextStep::Generator => coro::gen_next_for_iter(it),
        NextStep::Enumerate { inner, count } => {
            let v = py_iter_next(PyVal::from_obj(inner));
            if has_exc() || v.is_stop_iter() {
                return v;
            }
            with_rt_mut(|rt| {
                let idx = rt.make_int(count);
                rt.alloc(PyObject::Tuple(vec![idx, v]))
            })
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
            with_rt_mut(|rt| rt.alloc(PyObject::Tuple(vals)))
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
            let next_m = with_rt(|rt| {
                obj.as_obj().and_then(|oid| match rt.get(oid) {
                    Some(PyObject::Instance(inst)) => {
                        rt.class_lookup(inst.class, "__next__").map(|m| (m, false))
                    }
                    Some(PyObject::NativeObj { attrs, .. }) => attrs
                        .iter()
                        .find(|(k, _)| k == "__next__")
                        .map(|(_, m)| (*m, true)),
                    _ => None,
                })
            });
            let Some((m, bound)) = next_m else {
                return with_rt_mut(|rt| rt.raise_msg("TypeError", "object is not an iterator"));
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
                    let stop_val = with_rt(|rt| {
                        exc.as_obj()
                            .and_then(|eid| match rt.get(eid) {
                                Some(PyObject::Exception(e)) => e.args.first().copied(),
                                _ => None,
                            })
                            .unwrap_or(PyVal::NONE)
                    });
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
    with_rt_mut(|rt| {
        let Some(sid) = seq.as_obj() else {
            return rt.raise_msg("TypeError", "cannot unpack non-iterable");
        };
        if let Some(PyObject::List(pl)) = rt.get(sid) {
            let len = pl.len() as i64;
            let actual = if idx < 0 { len + idx } else { idx };
            if actual >= 0 && actual < len {
                return rt.list_get(sid, actual as usize).unwrap_or(PyVal::NONE);
            }
            return rt.raise_msg("ValueError", "not enough values to unpack");
        }
        let slice = match rt.get(sid) {
            Some(PyObject::Tuple(xs)) => xs,
            _ => return rt.raise_msg("TypeError", "cannot unpack object"),
        };
        let len = slice.len() as i64;
        let actual = if idx < 0 { len + idx } else { idx };
        if actual >= 0 && actual < len {
            slice[actual as usize]
        } else {
            rt.raise_msg("ValueError", "not enough values to unpack")
        }
    })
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
        return with_rt_mut(|rt| rt.raise_msg("ValueError", "not enough values to unpack"));
    }
    let end = items.len() - a;
    with_rt_mut(|rt| rt.make_list(items[b..end].to_vec()))
}

/// Attribute read (`getattr(obj, name)`).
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

    let dispatch = with_rt(|rt| {
        let Some(oid) = obj.as_obj() else {
            return FastDispatch::Other;
        };
        match rt.get(oid) {
            Some(PyObject::Instance(_)) => FastDispatch::Instance(oid),
            Some(PyObject::Class(_)) => FastDispatch::Class(oid),
            Some(PyObject::Super {
                start_type,
                obj: sobj,
                obj_type,
            }) => FastDispatch::Super {
                start_type: *start_type,
                sobj: *sobj,
                obj_type: *obj_type,
            },
            Some(PyObject::Property { .. }) => FastDispatch::Property(oid),
            Some(PyObject::NativeObj { .. }) => FastDispatch::NativeObj(oid),
            _ => FastDispatch::Other,
        }
    });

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
            let (found, dyn_ga, tname) = with_rt(|rt| match rt.get(nid) {
                Some(PyObject::NativeObj {
                    type_name, attrs, ..
                }) => {
                    let f = attrs.iter().find(|(k, _)| k == name).map(|(_, v)| *v);
                    let ga = attrs
                        .iter()
                        .find(|(k, _)| k == "__getattr__")
                        .map(|(_, v)| *v);
                    (f, ga, type_name.clone())
                }
                _ => (None, None, String::new()),
            });
            if let Some(v) = found {
                return v;
            }
            if let Some(ga) = dyn_ga {
                let nval = with_rt_mut(|rt| rt.make_str(name));
                return call_value(ga, &[nval], &[]);
            }
            return with_rt_mut(|rt| {
                rt.raise_msg(
                    "AttributeError",
                    format!("'{tname}' object has no attribute '{name}'"),
                )
            });
        }
        FastDispatch::Other => {}
    }

    with_rt_mut(|rt| {
        if name == "__class__" {
            return rt.type_of(obj);
        }
        let Some(oid) = obj.as_obj() else {
            return rt.raise_msg("AttributeError", format!("object has no attribute '{name}'"));
        };

        #[allow(clippy::large_enum_variant)]
        enum AttrRes {
            Val(PyVal),
            Alloc(PyObject),
            Err(String),
        }

        let res = match rt.get(oid) {
            Some(PyObject::Func(pf)) => match name {
                "__name__" => AttrRes::Alloc(PyObject::Str(pf.name.clone())),
                "__qualname__" => AttrRes::Alloc(PyObject::Str(pf.qualname.clone())),
                "__doc__" => match &pf.doc {
                    Some(d) => AttrRes::Alloc(PyObject::Str(d.clone())),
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
                argcount,
                varnames,
            }) => match name {
                "co_name" => AttrRes::Alloc(PyObject::Str(cname.clone())),
                "co_qualname" => AttrRes::Alloc(PyObject::Str(qualname.clone())),
                "co_argcount" => {
                    let n = *argcount;
                    return rt.make_int(n);
                }
                "co_varnames" => {
                    let names = varnames.clone();
                    let vals: Vec<PyVal> = names.into_iter().map(|s| rt.make_str(s)).collect();
                    return rt.alloc(PyObject::Tuple(vals));
                }
                _ => AttrRes::Err(format!("'code' object has no attribute '{name}'")),
            },
            Some(PyObject::Module { name: mname, attrs }) => {
                if name == "__dict__" {
                    let entries = attrs.clone();
                    let pairs: Vec<(PyVal, PyVal)> = entries
                        .into_iter()
                        .map(|(k, v)| (rt.make_str(k), v))
                        .collect();
                    return rt.alloc(PyObject::Dict(pairs));
                } else if let Some((_, v)) = attrs.iter().find(|(k, _)| k == name) {
                    AttrRes::Val(*v)
                } else {
                    AttrRes::Err(format!("module '{mname}' has no attribute '{name}'"))
                }
            }
            Some(PyObject::Exception(exc)) => match name {
                "args" => AttrRes::Alloc(PyObject::Tuple(exc.args.clone())),
                "value" if exc.type_name == "StopIteration" => {
                    AttrRes::Val(exc.args.first().copied().unwrap_or(PyVal::NONE))
                }
                "message" if exc.exceptions.is_some() => {
                    AttrRes::Val(exc.args.first().copied().unwrap_or(PyVal::NONE))
                }
                "exceptions" if exc.exceptions.is_some() => AttrRes::Alloc(PyObject::Tuple(
                    exc.exceptions.clone().unwrap_or_default(),
                )),
                "split" if exc.exceptions.is_some() => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcGroupSplit,
                }),
                "subgroup" if exc.exceptions.is_some() => {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::ExcGroupSubgroup,
                    })
                }
                _ => AttrRes::Err(format!("exception has no attribute '{name}'")),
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
                    "count" => Some(BuiltinMethodKind::StrCount),
                    "isdigit" => Some(BuiltinMethodKind::StrIsDigit),
                    "isalpha" => Some(BuiltinMethodKind::StrIsAlpha),
                    "isalnum" => Some(BuiltinMethodKind::StrIsAlnum),
                    "isspace" => Some(BuiltinMethodKind::StrIsSpace),
                    "title" => Some(BuiltinMethodKind::StrTitle),
                    "capitalize" => Some(BuiltinMethodKind::StrCapitalize),
                    "format" => Some(BuiltinMethodKind::StrFormat),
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
                if name == "decode" {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::BytesDecode,
                    })
                } else {
                    AttrRes::Err(format!("'bytes' object has no attribute '{name}'"))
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
                "name" => AttrRes::Alloc(PyObject::Str(th.name.clone())),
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
                (_, "__name__") => AttrRes::Alloc(PyObject::Str(g.name.clone())),
                (PyGenKind::Generator, "gi_running")
                | (PyGenKind::Coroutine, "cr_running")
                | (PyGenKind::AsyncGen, "ag_running") => {
                    AttrRes::Val(PyVal::from_bool(g.running))
                }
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
                "name" => AttrRes::Alloc(PyObject::Str(cname.clone())),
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
                "__name__" | "__qualname__" => AttrRes::Alloc(PyObject::Str(fname.clone())),
                _ => AttrRes::Err(format!(
                    "'builtin_function_or_method' object has no attribute '{name}'"
                )),
            },
            Some(PyObject::CompiledCode {
                filename, mode, ..
            }) => match name {
                "co_filename" => AttrRes::Alloc(PyObject::Str(filename.clone())),
                "co_name" => AttrRes::Alloc(PyObject::Str(match mode.as_str() {
                    "eval" => "<eval>".to_owned(),
                    "single" => "<single>".to_owned(),
                    _ => "<module>".to_owned(),
                })),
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
            AttrRes::Alloc(o) => rt.alloc(o),
            AttrRes::Err(msg) => rt.raise_msg("AttributeError", msg),
        }
    })
}

/// Attribute write (`setattr(obj, name, val)`).
pub fn py_setattr(obj: PyVal, name: &str, val: PyVal) {
    let (is_inst, native_setter) = with_rt(|rt| {
        let Some(id) = obj.as_obj() else {
            return (None, None);
        };
        match rt.get(id) {
            Some(PyObject::Instance(_)) => (Some(id), None),
            Some(PyObject::NativeObj { attrs, .. }) => (
                None,
                attrs
                    .iter()
                    .find(|(k, _)| k == "__setattr__")
                    .map(|(_, m)| *m),
            ),
            _ => (None, None),
        }
    });
    if let Some(oid) = is_inst {
        object_model::instance_setattr(obj, oid, name, val);
        return;
    }
    if let Some(setter) = native_setter {
        let k = with_rt_mut(|rt| rt.make_str(name));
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

    let replaced = with_rt_mut(|rt| {
        let Some(oid) = obj.as_obj() else {
            rt.raise_msg("AttributeError", "cannot set attribute on primitive object");
            return None;
        };
        let mut old_val = None;
        let mut stored = false;
        let mut bumped_class = false;
        match rt.get_mut(oid) {
            Some(PyObject::Class(cls)) => {
                if name == "__doc__" {
                    cls.doc = str_val_if_meta;
                } else if name == "__qualname__"
                    && let Some(s) = str_val_if_meta
                {
                    cls.qualname = s;
                }
                if let Some((_, slot)) = cls.attrs.iter_mut().find(|(k, _)| k == name) {
                    old_val = Some(std::mem::replace(slot, val));
                } else {
                    cls.attrs.push((name.to_owned(), val));
                }
                stored = true;
                bumped_class = true;
                crate::heap::bump_type_epoch();
            }
            Some(PyObject::Func(pf)) => match name {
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
            },
            Some(PyObject::Module { attrs, .. }) => {
                if let Some((_, slot)) = attrs.iter_mut().find(|(k, _)| k == name) {
                    old_val = Some(std::mem::replace(slot, val));
                } else {
                    attrs.push((name.to_owned(), val));
                }
                stored = true;
                bumped_class = true;
                crate::heap::bump_global_fn_epoch();
            }
            Some(PyObject::NativeObj { attrs, .. }) => {
                if let Some((_, slot)) = attrs.iter_mut().find(|(k, _)| k == name) {
                    old_val = Some(std::mem::replace(slot, val));
                } else {
                    attrs.push((name.to_owned(), val));
                }
                stored = true;
            }
            _ => {
                rt.raise_msg("AttributeError", "object does not support attribute assignment");
            }
        }
        if stored {
            rt.inc_ref_val(val);
        }
        if bumped_class {
            rt.epoch = rt.epoch.saturating_add(1);
        }
        old_val
    });
    if let Some(old) = replaced {
        dec_ref(old);
    }
}

/// Attribute delete (`delattr(obj, name)`).
pub fn py_delattr(obj: PyVal, name: &str) {
    let is_inst = with_rt(|rt| {
        obj.as_obj()
            .filter(|&id| matches!(rt.get(id), Some(PyObject::Instance(_))))
    });
    if let Some(oid) = is_inst {
        object_model::instance_delattr(obj, oid, name);
        return;
    }

    let removed = with_rt_mut(|rt| {
        let Some(oid) = obj.as_obj() else {
            rt.raise_msg("AttributeError", "cannot delete attribute");
            return None;
        };
        match rt.get_mut(oid) {
            Some(PyObject::Class(cls)) => {
                if let Some(pos) = cls.attrs.iter().position(|(k, _)| k == name) {
                    let old = cls.attrs.remove(pos).1;
                    rt.epoch = rt.epoch.saturating_add(1);
                    return Some(old);
                }
            }
            Some(PyObject::Func(pf)) => {
                if let Some(pos) = pf.attrs.iter().position(|(k, _)| k == name) {
                    return Some(pf.attrs.remove(pos).1);
                }
            }
            Some(PyObject::Module { attrs, .. }) => {
                if let Some(pos) = attrs.iter().position(|(k, _)| k == name) {
                    let old = attrs.remove(pos).1;
                    rt.epoch = rt.epoch.saturating_add(1);
                    crate::heap::bump_global_fn_epoch();
                    return Some(old);
                }
            }
            Some(PyObject::NativeObj { attrs, .. }) => {
                if let Some(pos) = attrs.iter().position(|(k, _)| k == name) {
                    return Some(attrs.remove(pos).1);
                }
            }
            _ => {}
        }
        rt.raise_msg("AttributeError", format!("object has no attribute '{name}'"));
        None
    });
    if let Some(old) = removed {
        dec_ref(old);
    }
}

/// Standard `type.__call__(cls, *pos_args, **kw_args)` instantiation (`__new__` then `__init__`).
pub fn type_call_default(cls: PyVal, pos_args: &[PyVal], kw_args: &[(String, PyVal)]) -> PyVal {
    let (name, builtin_type, is_exception) = with_rt(|rt| {
        cls.as_obj()
            .and_then(|id| match rt.get(id) {
                Some(PyObject::Class(c)) => Some((c.name.clone(), c.builtin_type, c.is_exception)),
                _ => None,
            })
            .unwrap_or_else(|| (String::new(), None, false))
    });

    if is_exception {
        let is_exc_group = with_rt(|rt| {
            rt.exc_classes
                .get("BaseExceptionGroup")
                .is_some_and(|&bg| rt.is_subclass(cls, bg))
        });
        if is_exc_group {
            return coro::construct_exception_group(cls, &name, pos_args);
        }
        return with_rt_mut(|rt| {
            rt.alloc(PyObject::Exception(PyException {
                class: cls,
                type_name: name,
                args: pos_args.to_vec(),
                exceptions: None,
            }))
        });
    }
    if let Some(bt) = builtin_type {
        return builtins::call_builtin_type(bt, pos_args, kw_args);
    }

    // 1. Look up custom `__new__` along MRO (stopping before built-in `object.__new__` unless overridden).
    let custom_new = with_rt(|rt| {
        let new_fn = rt.class_lookup(cls, "__new__")?;
        let is_default_obj_new = new_fn.as_obj().is_some_and(|id| {
            matches!(
                rt.get(id),
                Some(PyObject::BuiltinFn(crate::heap::BuiltinId::ObjectNew))
            )
        });
        if is_default_obj_new {
            None
        } else {
            Some(new_fn)
        }
    });

    let inst = if let Some(new_fn) = custom_new {
        // `__new__` is implicitly a staticmethod receiving `(cls, *args, **kw)`!
        let fn_to_call = with_rt(|rt| {
            if let Some(id) = new_fn.as_obj()
                && let Some(PyObject::StaticMethod(inner)) = rt.get(id)
            {
                return *inner;
            }
            new_fn
        });
        let mut full = Vec::with_capacity(pos_args.len() + 1);
        full.push(cls);
        full.extend_from_slice(pos_args);
        let res = call_value(fn_to_call, &full, kw_args);
        if has_exc() {
            return PyVal::NONE;
        }
        res
    } else {
        with_rt_mut(|rt| rt.alloc(PyObject::Instance(PyInstance::new(cls))))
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
        match rt.get(cid) {
            Some(PyObject::BuiltinFn(id)) => Target::Builtin(*id),
            Some(PyObject::BuiltinMethod { receiver, kind }) => {
                Target::BuiltinMethod(*receiver, *kind)
            }
            Some(PyObject::BoundMethod { receiver, func }) => {
                Target::BoundMethod(*receiver, *func)
            }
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
                            matches!(
                                rt.get(mid),
                                Some(PyObject::BuiltinFn(crate::heap::BuiltinId::TypeCall))
                            )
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
        Target::NativeObjCall(m) => call_value(m, pos_args, kw_args),
        Target::WeakRef => gc::deref_weakref(callee),
        Target::BoundMethod(recv, func) => {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(recv);
            full.extend_from_slice(pos_args);
            call_value(func, &full, kw_args)
        }
        Target::InstanceCall(method) => {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(callee);
            full.extend_from_slice(pos_args);
            call_value(method, &full, kw_args)
        }
        Target::Class { meta_call } => {
            if let Some(mc) = meta_call {
                let mut full = Vec::with_capacity(pos_args.len() + 1);
                full.push(callee);
                full.extend_from_slice(pos_args);
                return call_value(mc, &full, kw_args);
            }
            type_call_default(callee, pos_args, kw_args)
        }
        Target::FastFunc(fast) => fast.invoke(),
        Target::Func(py_fn, Some(thunk)) => invoke_compiled_func(&py_fn, thunk, pos_args, kw_args),
        Target::Func(_, None) => {
            with_rt_mut(|rt| rt.raise_msg("RuntimeError", "compiled function thunk not registered"))
        }
        Target::NotCallable => {
            with_rt_mut(|rt| rt.raise_msg("TypeError", "object is not callable"))
        }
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
            return with_rt_mut(|rt| {
                rt.raise_msg(
                    "TypeError",
                    format!(
                        "{}() takes {} positional argument(s) but {} were given",
                        py_fn.name,
                        pos_count,
                        pos_args.len()
                    ),
                )
            });
        }
    }

    // 2. Bind keyword arguments.
    let named_end = pos_count + kwonly_count;
    for (k, v) in kw_args {
        if let Some(idx) = py_fn.param_names[..named_end]
            .iter()
            .position(|p| p == k)
        {
            if slots[idx].is_some() {
                return with_rt_mut(|rt| {
                    rt.raise_msg(
                        "TypeError",
                        format!("{}() got multiple values for argument '{k}'", py_fn.name),
                    )
                });
            }
            slots[idx] = Some(*v);
        } else if py_fn.has_kwarg {
            extra_kw.push((k.clone(), *v));
        } else {
            return with_rt_mut(|rt| {
                rt.raise_msg(
                    "TypeError",
                    format!("{}() got an unexpected keyword argument '{k}'", py_fn.name),
                )
            });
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
        let tup = with_rt_mut(|rt| rt.alloc(PyObject::Tuple(extra_pos)));
        if cursor < total_slots {
            slots[cursor] = Some(tup);
        }
        cursor += 1;
    }
    if py_fn.has_kwarg {
        let dict = with_rt_mut(|rt| {
            let pairs: Vec<(PyVal, PyVal)> = extra_kw
                .into_iter()
                .map(|(k, v)| (rt.make_str(k), v))
                .collect();
            rt.alloc(PyObject::Dict(pairs))
        });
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
                let pname = py_fn
                    .param_names
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("?");
                return with_rt_mut(|rt| {
                    rt.raise_msg(
                        "TypeError",
                        format!("{}() missing required argument: '{pname}'", py_fn.name),
                    )
                });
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
    let ret_bits = thunk(raw_args.as_ptr(), u32::try_from(raw_args.len()).unwrap_or(0));
    with_thread_mut(|ts| {
        ts.call_stack.pop();
        ts.env_stack.pop();
    });
    crate::hooks::pop_globals_frame();
    PyVal::from_bits(ret_bits)
}
