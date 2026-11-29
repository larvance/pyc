//! Phase 16 Zero-Copy Buffer Expression Fusion Runtime Kernels (`buffer_ops.rs`).
//!
//! Operates directly over pinned contiguous `f64` slices (`PyList(Float64)`, `array.array('d')`,
//! `memoryview`, and C-extension / NumPy-style `Py_buffer` objects) with zero intermediate
//! allocations and 4-way unrolled SIMD-vectorizable inner loops.

#![allow(unsafe_code)]

use std::slice;

use crate::heap::PyObject;
use crate::list_storage::{BUF_KIND_F64, PyList, pin_buffer};
use crate::ops::{self, call_value, has_exc};
use crate::val::PyVal;

pub const FUSED_OP_AFFINE: u8 = 0;
pub const FUSED_OP_AXPBY: u8 = 1;
pub const FUSED_OP_AXPBYPCZ: u8 = 2;
pub const FUSED_OP_MUL_ADD: u8 = 3;
pub const FUSED_OP_MUL_SUB: u8 = 4;

/// Allocates a homogeneous `PyList` backed directly by `ListStorage::Float64(vec![0.0; len])`.
pub fn buf_alloc_f64(len: i64) -> PyVal {
    if len <= 0 {
        return crate::heap::alloc_pylist(PyList::new());
    }
    let n = usize::try_from(len).unwrap_or(0);
    crate::heap::alloc_pylist(PyList::from_f64_vec(vec![0.0f64; n]))
}

/// Single-pass 4-accumulator unrolled SIMD dot product over any two equal-length contiguous `f64`
/// buffers (`list[float]`, `array.array('d')`, `memoryview`, or C-extension `Py_buffer`).
/// Returns `PyVal::STOP_ITER` on incompatible inputs so caller falls back to dynamic Python.
pub fn fused_dot_f64(a: PyVal, b: PyVal) -> PyVal {
    let Some((pa, la)) = pin_buffer(a, BUF_KIND_F64, false) else {
        return PyVal::STOP_ITER;
    };
    let Some((pb, lb)) = pin_buffer(b, BUF_KIND_F64, false) else {
        return PyVal::STOP_ITER;
    };
    if la != lb {
        return PyVal::STOP_ITER;
    }
    if la == 0 {
        return PyVal::from_float(0.0);
    }
    let sa = unsafe { slice::from_raw_parts(pa as *const f64, la) };
    let sb = unsafe { slice::from_raw_parts(pb as *const f64, lb) };
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let chunks = la / 4;
    let mut i = 0usize;
    for _ in 0..chunks {
        s0 += sa[i] * sb[i];
        s1 += sa[i + 1] * sb[i + 1];
        s2 += sa[i + 2] * sb[i + 2];
        s3 += sa[i + 3] * sb[i + 3];
        i += 4;
    }
    let mut total = (s0 + s1) + (s2 + s3);
    while i < la {
        total += sa[i] * sb[i];
        i += 1;
    }
    PyVal::from_float(total)
}

/// Checks if `v` is an external `Py_buffer`-backed array object (NOT a plain Python `list`/`str`/`int`)
/// exposing a compatible `__pyc_empty_like__` allocator method.
fn find_empty_like_hook(v: PyVal) -> Option<PyVal> {
    let is_ext_buf = (|| {
        let id = v.as_obj()?;
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::NativeObj { .. } | PyObject::Instance(_) => Some(()),
            _ => None,
        }))
        .flatten()
    })()
    .is_some();
    if !is_ext_buf {
        return None;
    }
    let hook = ops::py_getattr(v, "__pyc_empty_like__");
    if has_exc() {
        crate::ops::clear_exc();
        return None;
    }
    Some(hook)
}

/// Evaluates a fused multi-operator arithmetic expression tree directly over contiguous `f64`
/// `Py_buffer` array objects in ONE single-pass zero-temporary native SIMD loop!
///
/// Returns `PyVal::STOP_ITER` if any guard fails (wrong type, mismatched length, non-contiguous,
/// dirty `TYPE_EPOCH`, or missing `__pyc_empty_like__`), ensuring 100% sound dynamic fallback.
#[allow(clippy::too_many_arguments)]
pub fn fused_buf_eval(
    op_tag: u8,
    a: PyVal,
    b: PyVal,
    c: PyVal,
    s0: f64,
    s1: f64,
    s2: f64,
    bias: f64,
) -> PyVal {
    if crate::heap::get_type_epoch() != 0 {
        return PyVal::STOP_ITER;
    }
    let Some(empty_like) = find_empty_like_hook(a) else {
        return PyVal::STOP_ITER;
    };
    let Some((pa, n)) = pin_buffer(a, BUF_KIND_F64, false) else {
        return PyVal::STOP_ITER;
    };

    let pb_opt = if op_tag != FUSED_OP_AFFINE {
        let Some((pb, lb)) = pin_buffer(b, BUF_KIND_F64, false) else {
            return PyVal::STOP_ITER;
        };
        if lb != n {
            return PyVal::STOP_ITER;
        }
        Some(pb)
    } else {
        None
    };

    let pc_opt = if matches!(
        op_tag,
        FUSED_OP_AXPBYPCZ | FUSED_OP_MUL_ADD | FUSED_OP_MUL_SUB
    ) {
        let Some((pc, lc)) = pin_buffer(c, BUF_KIND_F64, false) else {
            return PyVal::STOP_ITER;
        };
        if lc != n {
            return PyVal::STOP_ITER;
        }
        Some(pc)
    } else {
        None
    };

    // Allocate ONE single output buffer via `a.__pyc_empty_like__(n)` (ZERO temporary buffers!).
    let n_val = crate::heap::make_int(n as i64);
    let out = call_value(empty_like, &[n_val], &[]);
    if has_exc() {
        crate::ops::clear_exc();
        return PyVal::STOP_ITER;
    }
    let Some((pdst, ldst)) = pin_buffer(out, BUF_KIND_F64, true) else {
        return PyVal::STOP_ITER;
    };
    if ldst != n {
        return PyVal::STOP_ITER;
    }
    if n == 0 {
        return out;
    }

    let sa = unsafe { slice::from_raw_parts(pa as *const f64, n) };
    let dst = unsafe { slice::from_raw_parts_mut(pdst as *mut f64, n) };

    match op_tag {
        FUSED_OP_AFFINE => {
            for i in 0..n {
                dst[i] = sa[i] * s0 + bias;
            }
        }
        FUSED_OP_AXPBY => {
            let Some(pb) = pb_opt else {
                return PyVal::STOP_ITER;
            };
            let sb = unsafe { slice::from_raw_parts(pb as *const f64, n) };
            for i in 0..n {
                dst[i] = sa[i] * s0 + sb[i] * s1 + bias;
            }
        }
        FUSED_OP_AXPBYPCZ => {
            let (Some(pb), Some(pc)) = (pb_opt, pc_opt) else {
                return PyVal::STOP_ITER;
            };
            let sb = unsafe { slice::from_raw_parts(pb as *const f64, n) };
            let sc = unsafe { slice::from_raw_parts(pc as *const f64, n) };
            for i in 0..n {
                dst[i] = sa[i] * s0 + sb[i] * s1 + sc[i] * s2 + bias;
            }
        }
        FUSED_OP_MUL_ADD => {
            let (Some(pb), Some(pc)) = (pb_opt, pc_opt) else {
                return PyVal::STOP_ITER;
            };
            let sb = unsafe { slice::from_raw_parts(pb as *const f64, n) };
            let sc = unsafe { slice::from_raw_parts(pc as *const f64, n) };
            for i in 0..n {
                dst[i] = sa[i] * sb[i] + sc[i];
            }
        }
        FUSED_OP_MUL_SUB => {
            let (Some(pb), Some(pc)) = (pb_opt, pc_opt) else {
                return PyVal::STOP_ITER;
            };
            let sb = unsafe { slice::from_raw_parts(pb as *const f64, n) };
            let sc = unsafe { slice::from_raw_parts(pc as *const f64, n) };
            for i in 0..n {
                dst[i] = sa[i] * sb[i] - sc[i];
            }
        }
        _ => return PyVal::STOP_ITER,
    }

    out
}
