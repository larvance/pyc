//! Phase 16 & Phase 30 Zero-Copy Multi-Dtype Buffer Expression Fusion Runtime Kernels (`buffer_ops.rs`).
//!
//! Operates directly over pinned contiguous 1D and 2D broadcastable `f64`, `f32`, `i64`, and `i32`
//! buffers (`PyList(Float64|Int64)`, `array.array`, `memoryview`, C-extension `Py_buffer`, and
//! DLPack-compatible views) with zero intermediate allocations and SIMD-vectorizable inner loops.

#![allow(unsafe_code)]

mod nd;
mod reduce;

#[allow(unused_imports)]
use crate::heap::PyObject;
#[allow(unused_imports)]
use crate::hooks::acquire_buffer_view_nocopy;
#[allow(unused_imports)]
use crate::list_storage::{BUF_KIND_F64, ListStorage, PyList, pin_buffer};
#[allow(unused_imports)]
use crate::ops::{self, call_value, has_exc};
#[allow(unused_imports)]
use crate::val::PyVal;
#[allow(unused_imports)]
use std::slice;

#[allow(unused_imports)]
use self::nd::{FUSED_ND_EVAL_COUNT, alloc_empty_like_nd};
pub use self::nd::{fused_nd_eval, fused_nd_eval_count, reset_fused_nd_eval_count};
#[allow(unused_imports)]
use self::reduce::{cmp_f64, cmp_i64, eval_i32, eval_i64};
pub use self::reduce::{fused_buf_reduce, fused_buf_where};

pub const FUSED_OP_AFFINE: u8 = 0;
pub const FUSED_OP_AXPBY: u8 = 1;
pub const FUSED_OP_AXPBYPCZ: u8 = 2;
pub const FUSED_OP_MUL_ADD: u8 = 3;
pub const FUSED_OP_MUL_SUB: u8 = 4;

pub const FUSED_RED_SUM: u8 = 0;
pub const FUSED_RED_DOT: u8 = 1;
pub const FUSED_RED_MIN: u8 = 2;
pub const FUSED_RED_MAX: u8 = 3;
pub const FUSED_RED_NORM2: u8 = 4;
pub const FUSED_RED_EXT_MUL: u8 = 0x10;

pub const FUSED_CMP_GT: u8 = 0;
pub const FUSED_CMP_LT: u8 = 1;
pub const FUSED_CMP_GTE: u8 = 2;
pub const FUSED_CMP_LTE: u8 = 3;
pub const FUSED_CMP_EQ: u8 = 4;
pub const FUSED_CMP_NEQ: u8 = 5;
pub const FUSED_WHERE_BUF_RHS: u8 = 0x10;
pub const FUSED_WHERE_MASK_ONLY: u8 = 0x20;

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum BufDtype {
    F64,
    F32,
    I64,
    I32,
}

#[derive(Copy, Clone, Debug)]
struct TypedBufView {
    pub(super) ptr: usize,
    pub(super) dtype: BufDtype,
    pub(super) ndim: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) row_stride_elems: usize,
    pub(super) col_stride_elems: usize,
}

impl TypedBufView {
    #[inline]
    pub(super) fn total_elems(self) -> usize {
        self.rows.saturating_mul(self.cols)
    }

    #[inline]
    pub(super) fn is_c_contiguous(self) -> bool {
        self.col_stride_elems == 1 && (self.ndim == 1 || self.row_stride_elems == self.cols)
    }
}

/// Allocates a homogeneous `PyList` backed directly by `ListStorage::Float64(vec![0.0; len])`.
pub fn buf_alloc_f64(len: i64) -> PyVal {
    if len <= 0 {
        return crate::heap::alloc_pylist(PyList::new());
    }
    let n = usize::try_from(len).unwrap_or(0);
    crate::heap::alloc_pylist(PyList::from_f64_vec(vec![0.0f64; n]))
}

/// Allocates a homogeneous `PyList` backed directly by `ListStorage::Int64(vec![0; len])`.
pub fn buf_alloc_i64(len: i64) -> PyVal {
    if len <= 0 {
        return crate::heap::alloc_pylist(PyList::new());
    }
    let n = usize::try_from(len).unwrap_or(0);
    crate::heap::alloc_pylist(PyList::from_i64_vec(vec![0i64; n]))
}

fn acquire_typed_buf(v: PyVal, writable: bool) -> Option<TypedBufView> {
    let oid = v.as_obj()?;

    // 1. Direct homogeneous `PyList` fast path.
    let list_view = crate::arena::with_obj_mut(oid, |o| match o {
        PyObject::List(pl) => match &mut pl.storage {
            ListStorage::Float64(vec) => Some(TypedBufView {
                ptr: if vec.is_empty() {
                    8
                } else {
                    vec.as_mut_ptr() as usize
                },
                dtype: BufDtype::F64,
                ndim: 1,
                rows: 1,
                cols: vec.len(),
                row_stride_elems: vec.len(),
                col_stride_elems: 1,
            }),
            ListStorage::Int64(vec) => Some(TypedBufView {
                ptr: if vec.is_empty() {
                    8
                } else {
                    vec.as_mut_ptr() as usize
                },
                dtype: BufDtype::I64,
                ndim: 1,
                rows: 1,
                cols: vec.len(),
                row_stride_elems: vec.len(),
                col_stride_elems: 1,
            }),
            _ => None,
        },
        _ => None,
    })
    .flatten();
    if let Some(lv) = list_view {
        return Some(lv);
    }

    // 2. Buffer Protocol path (`memoryview`, `array.array`, C-API `Py_buffer`, 1D & 2D views).
    let view = acquire_buffer_view_nocopy(v)?;
    if (writable && view.readonly) || view.ptr == 0 {
        return None;
    }
    let fmt = view
        .format
        .strip_prefix(['@', '=', '<'])
        .unwrap_or(&view.format);
    let (dtype, itemsize) = match fmt {
        "d" if view.itemsize == 8 => (BufDtype::F64, 8usize),
        "f" if view.itemsize == 4 => (BufDtype::F32, 4usize),
        "q" | "l" if view.itemsize == 8 => (BufDtype::I64, 8usize),
        "i" if view.itemsize == 4 => (BufDtype::I32, 4usize),
        _ => return None,
    };

    if view.ndim == 1 {
        let s0 = view.strides.first().copied()?;
        if s0 < 0 || !(s0 as usize).is_multiple_of(itemsize) {
            return None;
        }
        let col_stride = (s0 as usize) / itemsize;
        if col_stride != 1 {
            return None;
        }
        let cols = view
            .shape
            .first()
            .copied()
            .and_then(|s| usize::try_from(s).ok())
            .unwrap_or(view.len / itemsize);
        return Some(TypedBufView {
            ptr: view.ptr,
            dtype,
            ndim: 1,
            rows: 1,
            cols,
            row_stride_elems: cols,
            col_stride_elems: 1,
        });
    }

    if view.ndim == 2 && view.shape.len() >= 2 && view.strides.len() >= 2 {
        let rows = usize::try_from(view.shape[0]).ok()?;
        let cols = usize::try_from(view.shape[1]).ok()?;
        let sr = view.strides[0];
        let sc = view.strides[1];
        if sr < 0
            || sc < 0
            || !(sr as usize).is_multiple_of(itemsize)
            || !(sc as usize).is_multiple_of(itemsize)
        {
            return None;
        }
        let row_stride_elems = (sr as usize) / itemsize;
        let col_stride_elems = (sc as usize) / itemsize;
        if col_stride_elems != 1 && cols > 1 {
            return None;
        }
        return Some(TypedBufView {
            ptr: view.ptr,
            dtype,
            ndim: 2,
            rows,
            cols,
            row_stride_elems,
            col_stride_elems,
        });
    }

    None
}

/// Resolves 1D/2D NumPy-style broadcast target `(out_rows, out_cols, is_2d)` across operands.
fn resolve_broadcast_shape(views: &[TypedBufView]) -> Option<(usize, usize, bool)> {
    let is_2d = views.iter().any(|v| v.ndim == 2);
    let mut out_rows = 1usize;
    let mut out_cols = 1usize;
    for &v in views {
        let vr = if v.ndim == 1 { 1 } else { v.rows };
        let vc = v.cols;
        if vr == 0 || vc == 0 {
            if views.iter().all(|u| u.total_elems() == 0) {
                return Some((if is_2d { vr } else { 1 }, vc, is_2d));
            }
            return None;
        }
        if out_rows == 1 {
            out_rows = vr;
        } else if vr != 1 && vr != out_rows {
            return None;
        }
        if out_cols == 1 {
            out_cols = vc;
        } else if vc != 1 && vc != out_cols {
            return None;
        }
    }
    Some((out_rows, out_cols, is_2d))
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
fn find_empty_like_hook(v: PyVal, attr: &str) -> Option<PyVal> {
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
    let hook = ops::py_getattr(v, attr);
    if has_exc() {
        crate::ops::clear_exc();
        return None;
    }
    Some(hook)
}

fn alloc_empty_like(hook: PyVal, rows: usize, cols: usize, is_2d: bool) -> Option<PyVal> {
    if is_2d {
        let r_val = crate::heap::make_int(rows as i64);
        let c_val = crate::heap::make_int(cols as i64);
        let out = call_value(hook, &[r_val, c_val], &[]);
        if !has_exc() {
            return Some(out);
        }
        crate::ops::clear_exc();
    }
    let n_val = crate::heap::make_int(rows.saturating_mul(cols) as i64);
    let out = call_value(hook, &[n_val], &[]);
    if has_exc() {
        crate::ops::clear_exc();
        return None;
    }
    Some(out)
}

#[inline]
fn exact_i64_coeff(x: f64) -> Option<i64> {
    if !x.is_finite() || x.fract() != 0.0 || x < (i64::MIN as f64) || x >= (i64::MAX as f64) {
        return None;
    }
    Some(x as i64)
}

/// Evaluates a fused multi-operator arithmetic expression tree directly over contiguous 1D or 2D
/// broadcastable `f64`/`f32`/`i64`/`i32` `Py_buffer` array objects in ONE single-pass zero-temporary
/// native SIMD loop!
///
/// Returns `PyVal::STOP_ITER` if any guard fails (wrong type, dtype mismatch, incompatible shape,
/// integer overflow, dirty `TYPE_EPOCH`, or missing `__pyc_empty_like__`).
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
    let need_b = op_tag != FUSED_OP_AFFINE;
    let need_c = matches!(
        op_tag,
        FUSED_OP_AXPBYPCZ | FUSED_OP_MUL_ADD | FUSED_OP_MUL_SUB
    );
    let Some(va) = acquire_typed_buf(a, false) else {
        return fused_nd_eval(op_tag, a, b, c, s0, s1, s2, bias);
    };

    let vb_opt = if need_b {
        let Some(vb) = acquire_typed_buf(b, false) else {
            return fused_nd_eval(op_tag, a, b, c, s0, s1, s2, bias);
        };
        if vb.dtype != va.dtype {
            return fused_nd_eval(op_tag, a, b, c, s0, s1, s2, bias);
        }
        Some(vb)
    } else {
        None
    };

    let vc_opt = if need_c {
        let Some(vc) = acquire_typed_buf(c, false) else {
            return fused_nd_eval(op_tag, a, b, c, s0, s1, s2, bias);
        };
        if vc.dtype != va.dtype {
            return fused_nd_eval(op_tag, a, b, c, s0, s1, s2, bias);
        }
        Some(vc)
    } else {
        None
    };

    let mut active_views = Vec::with_capacity(3);
    active_views.push(va);
    if let Some(vb) = vb_opt {
        active_views.push(vb);
    }
    if let Some(vc) = vc_opt {
        active_views.push(vc);
    }
    let Some((out_rows, out_cols, is_2d)) = resolve_broadcast_shape(&active_views) else {
        return PyVal::STOP_ITER;
    };

    // Pick the highest-ndim operand to host `__pyc_empty_like__` (so 1D + 2D produces a 2D array!).
    let proto = if is_2d && va.ndim < 2 {
        if vb_opt.is_some_and(|v| v.ndim == 2) {
            b
        } else if vc_opt.is_some_and(|v| v.ndim == 2) {
            c
        } else {
            a
        }
    } else {
        a
    };
    let Some(empty_like) = find_empty_like_hook(proto, "__pyc_empty_like__") else {
        return PyVal::STOP_ITER;
    };
    let Some(out) = alloc_empty_like(empty_like, out_rows, out_cols, is_2d) else {
        return PyVal::STOP_ITER;
    };
    let Some(vdst) = acquire_typed_buf(out, true) else {
        return PyVal::STOP_ITER;
    };
    let total = out_rows.saturating_mul(out_cols);
    if vdst.dtype != va.dtype || !vdst.is_c_contiguous() || vdst.total_elems() != total {
        return PyVal::STOP_ITER;
    }
    if is_2d && (vdst.ndim != 2 || vdst.rows != out_rows || vdst.cols != out_cols) {
        return PyVal::STOP_ITER;
    }
    if total == 0 {
        return out;
    }

    let all_flat_equal = !is_2d
        && va.is_c_contiguous()
        && va.cols == total
        && vb_opt.is_none_or(|v| v.is_c_contiguous() && v.cols == total)
        && vc_opt.is_none_or(|v| v.is_c_contiguous() && v.cols == total);

    let ok = match va.dtype {
        BufDtype::F64 => eval_f64(
            op_tag,
            va,
            vb_opt,
            vc_opt,
            vdst,
            out_rows,
            out_cols,
            all_flat_equal,
            s0,
            s1,
            s2,
            bias,
        ),
        BufDtype::F32 => eval_f32(
            op_tag,
            va,
            vb_opt,
            vc_opt,
            vdst,
            out_rows,
            out_cols,
            all_flat_equal,
            s0 as f32,
            s1 as f32,
            s2 as f32,
            bias as f32,
        ),
        BufDtype::I64 => {
            let (Some(k0), Some(k1), Some(k2), Some(kb)) = (
                exact_i64_coeff(s0),
                exact_i64_coeff(s1),
                exact_i64_coeff(s2),
                exact_i64_coeff(bias),
            ) else {
                return PyVal::STOP_ITER;
            };
            eval_i64(
                op_tag,
                va,
                vb_opt,
                vc_opt,
                vdst,
                out_rows,
                out_cols,
                all_flat_equal,
                k0,
                k1,
                k2,
                kb,
            )
        }
        BufDtype::I32 => {
            let (Some(k0), Some(k1), Some(k2), Some(kb)) = (
                exact_i64_coeff(s0),
                exact_i64_coeff(s1),
                exact_i64_coeff(s2),
                exact_i64_coeff(bias),
            ) else {
                return PyVal::STOP_ITER;
            };
            eval_i32(
                op_tag,
                va,
                vb_opt,
                vc_opt,
                vdst,
                out_rows,
                out_cols,
                all_flat_equal,
                k0,
                k1,
                k2,
                kb,
            )
        }
    };

    if ok { out } else { PyVal::STOP_ITER }
}

#[inline]
fn row_slice_index(v: TypedBufView, r: usize) -> (usize, bool) {
    let vr = if v.ndim == 1 { 1 } else { v.rows };
    let base = if vr == 1 { 0 } else { r * v.row_stride_elems };
    (base, v.cols == 1)
}

#[allow(clippy::too_many_arguments)]
fn eval_f64(
    op_tag: u8,
    va: TypedBufView,
    vb_opt: Option<TypedBufView>,
    vc_opt: Option<TypedBufView>,
    vdst: TypedBufView,
    out_rows: usize,
    out_cols: usize,
    all_flat: bool,
    s0: f64,
    s1: f64,
    s2: f64,
    bias: f64,
) -> bool {
    let total = out_rows * out_cols;
    let dst = unsafe { slice::from_raw_parts_mut(vdst.ptr as *mut f64, total) };
    if all_flat {
        let sa = unsafe { slice::from_raw_parts(va.ptr as *const f64, total) };
        match op_tag {
            FUSED_OP_AFFINE => {
                for i in 0..total {
                    dst[i] = sa[i] * s0 + bias;
                }
                return true;
            }
            FUSED_OP_AXPBY => {
                let Some(vb) = vb_opt else { return false };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, total) };
                for i in 0..total {
                    dst[i] = sa[i] * s0 + sb[i] * s1 + bias;
                }
                return true;
            }
            FUSED_OP_AXPBYPCZ => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, total) };
                let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f64, total) };
                for i in 0..total {
                    dst[i] = sa[i] * s0 + sb[i] * s1 + sc[i] * s2 + bias;
                }
                return true;
            }
            FUSED_OP_MUL_ADD => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, total) };
                let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f64, total) };
                for i in 0..total {
                    dst[i] = sa[i] * sb[i] + sc[i];
                }
                return true;
            }
            FUSED_OP_MUL_SUB => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, total) };
                let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f64, total) };
                for i in 0..total {
                    dst[i] = sa[i] * sb[i] - sc[i];
                }
                return true;
            }
            _ => return false,
        }
    }

    // 2D / broadcast evaluation (row-major inner loop auto-vectorizes across `out_cols`!).
    let pa = va.ptr as *const f64;
    for r in 0..out_rows {
        let drow = &mut dst[r * out_cols..(r + 1) * out_cols];
        let (ab, a_scalar) = row_slice_index(va, r);
        match op_tag {
            FUSED_OP_AFFINE => {
                if a_scalar {
                    let av = unsafe { *pa.add(ab) } * s0 + bias;
                    drow.fill(av);
                } else {
                    let arow = unsafe { slice::from_raw_parts(pa.add(ab), out_cols) };
                    for c in 0..out_cols {
                        drow[c] = arow[c] * s0 + bias;
                    }
                }
            }
            FUSED_OP_AXPBY => {
                let Some(vb) = vb_opt else { return false };
                let pb = vb.ptr as *const f64;
                let (bb, b_scalar) = row_slice_index(vb, r);
                match (a_scalar, b_scalar) {
                    (false, false) => {
                        let arow = unsafe { slice::from_raw_parts(pa.add(ab), out_cols) };
                        let brow = unsafe { slice::from_raw_parts(pb.add(bb), out_cols) };
                        for c in 0..out_cols {
                            drow[c] = arow[c] * s0 + brow[c] * s1 + bias;
                        }
                    }
                    (false, true) => {
                        let arow = unsafe { slice::from_raw_parts(pa.add(ab), out_cols) };
                        let bv = unsafe { *pb.add(bb) } * s1 + bias;
                        for c in 0..out_cols {
                            drow[c] = arow[c] * s0 + bv;
                        }
                    }
                    (true, false) => {
                        let av = unsafe { *pa.add(ab) } * s0 + bias;
                        let brow = unsafe { slice::from_raw_parts(pb.add(bb), out_cols) };
                        for c in 0..out_cols {
                            drow[c] = av + brow[c] * s1;
                        }
                    }
                    (true, true) => {
                        let v = unsafe { *pa.add(ab) } * s0 + unsafe { *pb.add(bb) } * s1 + bias;
                        drow.fill(v);
                    }
                }
            }
            FUSED_OP_AXPBYPCZ | FUSED_OP_MUL_ADD | FUSED_OP_MUL_SUB => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let pb = vb.ptr as *const f64;
                let pc = vc.ptr as *const f64;
                let (bb, b_scalar) = row_slice_index(vb, r);
                let (cb, c_scalar) = row_slice_index(vc, r);
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) };
                    let bv = unsafe { *pb.add(bb + if b_scalar { 0 } else { col }) };
                    let cv = unsafe { *pc.add(cb + if c_scalar { 0 } else { col }) };
                    *dst_cell = match op_tag {
                        FUSED_OP_AXPBYPCZ => av * s0 + bv * s1 + cv * s2 + bias,
                        FUSED_OP_MUL_ADD => av * bv + cv,
                        _ => av * bv - cv,
                    };
                }
            }
            _ => return false,
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_f32(
    op_tag: u8,
    va: TypedBufView,
    vb_opt: Option<TypedBufView>,
    vc_opt: Option<TypedBufView>,
    vdst: TypedBufView,
    out_rows: usize,
    out_cols: usize,
    all_flat: bool,
    s0: f32,
    s1: f32,
    s2: f32,
    bias: f32,
) -> bool {
    let total = out_rows * out_cols;
    let dst = unsafe { slice::from_raw_parts_mut(vdst.ptr as *mut f32, total) };
    if all_flat {
        let sa = unsafe { slice::from_raw_parts(va.ptr as *const f32, total) };
        match op_tag {
            FUSED_OP_AFFINE => {
                for i in 0..total {
                    dst[i] = sa[i] * s0 + bias;
                }
                return true;
            }
            FUSED_OP_AXPBY => {
                let Some(vb) = vb_opt else { return false };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f32, total) };
                for i in 0..total {
                    dst[i] = sa[i] * s0 + sb[i] * s1 + bias;
                }
                return true;
            }
            FUSED_OP_AXPBYPCZ => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f32, total) };
                let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f32, total) };
                for i in 0..total {
                    dst[i] = sa[i] * s0 + sb[i] * s1 + sc[i] * s2 + bias;
                }
                return true;
            }
            FUSED_OP_MUL_ADD => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f32, total) };
                let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f32, total) };
                for i in 0..total {
                    dst[i] = sa[i] * sb[i] + sc[i];
                }
                return true;
            }
            FUSED_OP_MUL_SUB => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f32, total) };
                let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f32, total) };
                for i in 0..total {
                    dst[i] = sa[i] * sb[i] - sc[i];
                }
                return true;
            }
            _ => return false,
        }
    }

    let pa = va.ptr as *const f32;
    for r in 0..out_rows {
        let drow = &mut dst[r * out_cols..(r + 1) * out_cols];
        let (ab, a_scalar) = row_slice_index(va, r);
        match op_tag {
            FUSED_OP_AFFINE => {
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) };
                    *dst_cell = av * s0 + bias;
                }
            }
            FUSED_OP_AXPBY => {
                let Some(vb) = vb_opt else { return false };
                let pb = vb.ptr as *const f32;
                let (bb, b_scalar) = row_slice_index(vb, r);
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) };
                    let bv = unsafe { *pb.add(bb + if b_scalar { 0 } else { col }) };
                    *dst_cell = av * s0 + bv * s1 + bias;
                }
            }
            FUSED_OP_AXPBYPCZ | FUSED_OP_MUL_ADD | FUSED_OP_MUL_SUB => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let pb = vb.ptr as *const f32;
                let pc = vc.ptr as *const f32;
                let (bb, b_scalar) = row_slice_index(vb, r);
                let (cb, c_scalar) = row_slice_index(vc, r);
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) };
                    let bv = unsafe { *pb.add(bb + if b_scalar { 0 } else { col }) };
                    let cv = unsafe { *pc.add(cb + if c_scalar { 0 } else { col }) };
                    *dst_cell = match op_tag {
                        FUSED_OP_AXPBYPCZ => av * s0 + bv * s1 + cv * s2 + bias,
                        FUSED_OP_MUL_ADD => av * bv + cv,
                        _ => av * bv - cv,
                    };
                }
            }
            _ => return false,
        }
    }
    true
}
