//! Phase 16 & Phase 30 Zero-Copy Multi-Dtype Buffer Expression Fusion Runtime Kernels (`buffer_ops.rs`).
//!
//! Operates directly over pinned contiguous 1D and 2D broadcastable `f64`, `f32`, `i64`, and `i32`
//! buffers (`PyList(Float64|Int64)`, `array.array`, `memoryview`, C-extension `Py_buffer`, and
//! DLPack-compatible views) with zero intermediate allocations and SIMD-vectorizable inner loops.

#![allow(unsafe_code)]

use std::slice;

use crate::heap::PyObject;
use crate::hooks::acquire_buffer_view_nocopy;
use crate::list_storage::{BUF_KIND_F64, ListStorage, PyList, pin_buffer};
use crate::ops::{self, call_value, has_exc};
use crate::val::PyVal;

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
    ptr: usize,
    dtype: BufDtype,
    ndim: usize,
    rows: usize,
    cols: usize,
    row_stride_elems: usize,
    col_stride_elems: usize,
}

impl TypedBufView {
    #[inline]
    fn total_elems(self) -> usize {
        self.rows.saturating_mul(self.cols)
    }

    #[inline]
    fn is_c_contiguous(self) -> bool {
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

#[allow(clippy::too_many_arguments)]
fn eval_i64(
    op_tag: u8,
    va: TypedBufView,
    vb_opt: Option<TypedBufView>,
    vc_opt: Option<TypedBufView>,
    vdst: TypedBufView,
    out_rows: usize,
    out_cols: usize,
    _all_flat: bool,
    k0: i64,
    k1: i64,
    k2: i64,
    kb: i64,
) -> bool {
    let total = out_rows * out_cols;
    let dst = unsafe { slice::from_raw_parts_mut(vdst.ptr as *mut i64, total) };
    let pa = va.ptr as *const i64;
    for r in 0..out_rows {
        let drow = &mut dst[r * out_cols..(r + 1) * out_cols];
        let (ab, a_scalar) = row_slice_index(va, r);
        match op_tag {
            FUSED_OP_AFFINE => {
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) };
                    let Some(v) = av.checked_mul(k0).and_then(|t| t.checked_add(kb)) else {
                        return false;
                    };
                    *dst_cell = v;
                }
            }
            FUSED_OP_AXPBY => {
                let Some(vb) = vb_opt else { return false };
                let pb = vb.ptr as *const i64;
                let (bb, b_scalar) = row_slice_index(vb, r);
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) };
                    let bv = unsafe { *pb.add(bb + if b_scalar { 0 } else { col }) };
                    let Some(v) = av
                        .checked_mul(k0)
                        .and_then(|t| bv.checked_mul(k1).and_then(|u| t.checked_add(u)))
                        .and_then(|t| t.checked_add(kb))
                    else {
                        return false;
                    };
                    *dst_cell = v;
                }
            }
            FUSED_OP_AXPBYPCZ | FUSED_OP_MUL_ADD | FUSED_OP_MUL_SUB => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let pb = vb.ptr as *const i64;
                let pc = vc.ptr as *const i64;
                let (bb, b_scalar) = row_slice_index(vb, r);
                let (cb, c_scalar) = row_slice_index(vc, r);
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) };
                    let bv = unsafe { *pb.add(bb + if b_scalar { 0 } else { col }) };
                    let cv = unsafe { *pc.add(cb + if c_scalar { 0 } else { col }) };
                    let res = match op_tag {
                        FUSED_OP_AXPBYPCZ => av
                            .checked_mul(k0)
                            .and_then(|t| bv.checked_mul(k1).and_then(|u| t.checked_add(u)))
                            .and_then(|t| cv.checked_mul(k2).and_then(|u| t.checked_add(u)))
                            .and_then(|t| t.checked_add(kb)),
                        FUSED_OP_MUL_ADD => av.checked_mul(bv).and_then(|t| t.checked_add(cv)),
                        _ => av.checked_mul(bv).and_then(|t| t.checked_sub(cv)),
                    };
                    let Some(v) = res else { return false };
                    *dst_cell = v;
                }
            }
            _ => return false,
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_i32(
    op_tag: u8,
    va: TypedBufView,
    vb_opt: Option<TypedBufView>,
    vc_opt: Option<TypedBufView>,
    vdst: TypedBufView,
    out_rows: usize,
    out_cols: usize,
    _all_flat: bool,
    k0: i64,
    k1: i64,
    k2: i64,
    kb: i64,
) -> bool {
    let total = out_rows * out_cols;
    let dst = unsafe { slice::from_raw_parts_mut(vdst.ptr as *mut i32, total) };
    let pa = va.ptr as *const i32;
    for r in 0..out_rows {
        let drow = &mut dst[r * out_cols..(r + 1) * out_cols];
        let (ab, a_scalar) = row_slice_index(va, r);
        match op_tag {
            FUSED_OP_AFFINE => {
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = i64::from(unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) });
                    let Some(v) = av
                        .checked_mul(k0)
                        .and_then(|t| t.checked_add(kb))
                        .and_then(|t| i32::try_from(t).ok())
                    else {
                        return false;
                    };
                    *dst_cell = v;
                }
            }
            FUSED_OP_AXPBY => {
                let Some(vb) = vb_opt else { return false };
                let pb = vb.ptr as *const i32;
                let (bb, b_scalar) = row_slice_index(vb, r);
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = i64::from(unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) });
                    let bv = i64::from(unsafe { *pb.add(bb + if b_scalar { 0 } else { col }) });
                    let Some(v) = av
                        .checked_mul(k0)
                        .and_then(|t| bv.checked_mul(k1).and_then(|u| t.checked_add(u)))
                        .and_then(|t| t.checked_add(kb))
                        .and_then(|t| i32::try_from(t).ok())
                    else {
                        return false;
                    };
                    *dst_cell = v;
                }
            }
            FUSED_OP_AXPBYPCZ | FUSED_OP_MUL_ADD | FUSED_OP_MUL_SUB => {
                let (Some(vb), Some(vc)) = (vb_opt, vc_opt) else {
                    return false;
                };
                let pb = vb.ptr as *const i32;
                let pc = vc.ptr as *const i32;
                let (bb, b_scalar) = row_slice_index(vb, r);
                let (cb, c_scalar) = row_slice_index(vc, r);
                for (col, dst_cell) in drow.iter_mut().enumerate() {
                    let av = i64::from(unsafe { *pa.add(ab + if a_scalar { 0 } else { col }) });
                    let bv = i64::from(unsafe { *pb.add(bb + if b_scalar { 0 } else { col }) });
                    let cv = i64::from(unsafe { *pc.add(cb + if c_scalar { 0 } else { col }) });
                    let res = match op_tag {
                        FUSED_OP_AXPBYPCZ => av
                            .checked_mul(k0)
                            .and_then(|t| bv.checked_mul(k1).and_then(|u| t.checked_add(u)))
                            .and_then(|t| cv.checked_mul(k2).and_then(|u| t.checked_add(u)))
                            .and_then(|t| t.checked_add(kb)),
                        FUSED_OP_MUL_ADD => av.checked_mul(bv).and_then(|t| t.checked_add(cv)),
                        _ => av.checked_mul(bv).and_then(|t| t.checked_sub(cv)),
                    };
                    let Some(v) = res.and_then(|t| i32::try_from(t).ok()) else {
                        return false;
                    };
                    *dst_cell = v;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Single-pass SIMD reduction (`sum`, `dot`, `min`, `max`, `norm2`) over 1D `f64`/`f32`/`i64`/`i32`
/// homogeneous lists or contiguous `Py_buffer` objects. Returns `PyVal::STOP_ITER` on fallback.
pub fn fused_buf_reduce(op_tag: u8, a: PyVal, b: PyVal) -> PyVal {
    let ext_mul = (op_tag & FUSED_RED_EXT_MUL) != 0;
    let base_op = op_tag & 0x0F;
    if ext_mul {
        if crate::heap::get_type_epoch() != 0 {
            return PyVal::STOP_ITER;
        }
        if find_empty_like_hook(a, "__pyc_empty_like__").is_none() {
            return PyVal::STOP_ITER;
        }
        if base_op == FUSED_RED_DOT && find_empty_like_hook(b, "__pyc_empty_like__").is_none() {
            return PyVal::STOP_ITER;
        }
    }
    let Some(va) = acquire_typed_buf(a, false) else {
        return PyVal::STOP_ITER;
    };
    if va.ndim != 1 || !va.is_c_contiguous() {
        return PyVal::STOP_ITER;
    }
    let n = va.total_elems();

    if base_op == FUSED_RED_DOT {
        let Some(vb) = acquire_typed_buf(b, false) else {
            return PyVal::STOP_ITER;
        };
        if vb.ndim != 1 || !vb.is_c_contiguous() || vb.dtype != va.dtype || vb.total_elems() != n {
            return PyVal::STOP_ITER;
        }
        if n == 0 {
            return crate::heap::make_int(0);
        }
        return match va.dtype {
            BufDtype::F64 => {
                let sa = unsafe { slice::from_raw_parts(va.ptr as *const f64, n) };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, n) };
                let mut s = 0.0f64;
                let mut comp = 0.0f64;
                for i in 0..n {
                    let prod = sa[i] * sb[i];
                    let t = s + prod;
                    if s.abs() >= prod.abs() {
                        comp += (s - t) + prod;
                    } else {
                        comp += (prod - t) + s;
                    }
                    s = t;
                }
                let res = s + comp;
                if !res.is_finite() {
                    return PyVal::STOP_ITER;
                }
                PyVal::from_float(res)
            }
            BufDtype::F32 => {
                let sa = unsafe { slice::from_raw_parts(va.ptr as *const f32, n) };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f32, n) };
                let mut s = 0.0f64;
                let mut comp = 0.0f64;
                for i in 0..n {
                    let prod = f64::from(sa[i]) * f64::from(sb[i]);
                    let t = s + prod;
                    if s.abs() >= prod.abs() {
                        comp += (s - t) + prod;
                    } else {
                        comp += (prod - t) + s;
                    }
                    s = t;
                }
                let res = s + comp;
                if !res.is_finite() {
                    return PyVal::STOP_ITER;
                }
                PyVal::from_float(res)
            }
            BufDtype::I64 => {
                let sa = unsafe { slice::from_raw_parts(va.ptr as *const i64, n) };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const i64, n) };
                let mut acc = 0i128;
                for i in 0..n {
                    let p = i128::from(sa[i]) * i128::from(sb[i]);
                    let Some(next) = acc.checked_add(p) else {
                        return PyVal::STOP_ITER;
                    };
                    acc = next;
                }
                let Ok(res) = i64::try_from(acc) else {
                    return PyVal::STOP_ITER;
                };
                crate::heap::make_int(res)
            }
            BufDtype::I32 => {
                let sa = unsafe { slice::from_raw_parts(va.ptr as *const i32, n) };
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const i32, n) };
                let mut acc = 0i128;
                for i in 0..n {
                    acc += i128::from(sa[i]) * i128::from(sb[i]);
                }
                let Ok(res) = i64::try_from(acc) else {
                    return PyVal::STOP_ITER;
                };
                crate::heap::make_int(res)
            }
        };
    }

    if n == 0 {
        return match base_op {
            FUSED_RED_SUM | FUSED_RED_NORM2 => crate::heap::make_int(0),
            _ => PyVal::STOP_ITER,
        };
    }

    match (base_op, va.dtype) {
        (FUSED_RED_SUM, BufDtype::F64) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const f64, n) };
            // Neumaier compensated summation matches CPython 3.12-3.14 `sum()` float accuracy.
            let mut s = 0.0f64;
            let mut comp = 0.0f64;
            for &x in sa {
                let t = s + x;
                if s.abs() >= x.abs() {
                    comp += (s - t) + x;
                } else {
                    comp += (x - t) + s;
                }
                s = t;
            }
            let res = s + comp;
            if !res.is_finite() {
                return PyVal::STOP_ITER;
            }
            PyVal::from_float(res)
        }
        (FUSED_RED_SUM, BufDtype::F32) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const f32, n) };
            let mut s = 0.0f64;
            let mut comp = 0.0f64;
            for &xf in sa {
                let x = f64::from(xf);
                let t = s + x;
                if s.abs() >= x.abs() {
                    comp += (s - t) + x;
                } else {
                    comp += (x - t) + s;
                }
                s = t;
            }
            let res = s + comp;
            if !res.is_finite() {
                return PyVal::STOP_ITER;
            }
            PyVal::from_float(res)
        }
        (FUSED_RED_SUM, BufDtype::I64) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const i64, n) };
            let mut s0 = 0i128;
            let mut s1 = 0i128;
            let mut s2 = 0i128;
            let mut s3 = 0i128;
            let chunks = n / 4;
            let mut i = 0usize;
            for _ in 0..chunks {
                s0 += i128::from(sa[i]);
                s1 += i128::from(sa[i + 1]);
                s2 += i128::from(sa[i + 2]);
                s3 += i128::from(sa[i + 3]);
                i += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while i < n {
                acc += i128::from(sa[i]);
                i += 1;
            }
            let Ok(res) = i64::try_from(acc) else {
                return PyVal::STOP_ITER;
            };
            crate::heap::make_int(res)
        }
        (FUSED_RED_SUM, BufDtype::I32) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const i32, n) };
            let mut acc = 0i64;
            for &x in sa {
                acc += i64::from(x);
            }
            crate::heap::make_int(acc)
        }
        (FUSED_RED_NORM2, BufDtype::F64) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const f64, n) };
            let mut s = 0.0f64;
            let mut comp = 0.0f64;
            for &x in sa {
                let sq = x * x;
                let t = s + sq;
                if s.abs() >= sq.abs() {
                    comp += (s - t) + sq;
                } else {
                    comp += (sq - t) + s;
                }
                s = t;
            }
            let res = s + comp;
            if !res.is_finite() {
                return PyVal::STOP_ITER;
            }
            PyVal::from_float(res)
        }
        (FUSED_RED_NORM2, BufDtype::F32) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const f32, n) };
            let mut s = 0.0f64;
            let mut comp = 0.0f64;
            for &xf in sa {
                let x = f64::from(xf);
                let sq = x * x;
                let t = s + sq;
                if s.abs() >= sq.abs() {
                    comp += (s - t) + sq;
                } else {
                    comp += (sq - t) + s;
                }
                s = t;
            }
            let res = s + comp;
            if !res.is_finite() {
                return PyVal::STOP_ITER;
            }
            PyVal::from_float(res)
        }
        (FUSED_RED_NORM2, BufDtype::I64) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const i64, n) };
            let mut acc = 0i128;
            for &x in sa {
                let sq = i128::from(x) * i128::from(x);
                let Some(next) = acc.checked_add(sq) else {
                    return PyVal::STOP_ITER;
                };
                acc = next;
            }
            let Ok(res) = i64::try_from(acc) else {
                return PyVal::STOP_ITER;
            };
            crate::heap::make_int(res)
        }
        (FUSED_RED_NORM2, BufDtype::I32) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const i32, n) };
            let mut acc = 0i128;
            for &x in sa {
                acc += i128::from(x) * i128::from(x);
            }
            let Ok(res) = i64::try_from(acc) else {
                return PyVal::STOP_ITER;
            };
            crate::heap::make_int(res)
        }
        (FUSED_RED_MIN | FUSED_RED_MAX, BufDtype::F64) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const f64, n) };
            let mut best = sa[0];
            if best.is_nan() {
                return PyVal::STOP_ITER;
            }
            let is_max = base_op == FUSED_RED_MAX;
            for &x in &sa[1..] {
                if x.is_nan() {
                    return PyVal::STOP_ITER;
                }
                if (is_max && x > best) || (!is_max && x < best) {
                    best = x;
                }
            }
            PyVal::from_float(best)
        }
        (FUSED_RED_MIN | FUSED_RED_MAX, BufDtype::F32) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const f32, n) };
            let mut best = sa[0];
            if best.is_nan() {
                return PyVal::STOP_ITER;
            }
            let is_max = base_op == FUSED_RED_MAX;
            for &x in &sa[1..] {
                if x.is_nan() {
                    return PyVal::STOP_ITER;
                }
                if (is_max && x > best) || (!is_max && x < best) {
                    best = x;
                }
            }
            PyVal::from_float(f64::from(best))
        }
        (FUSED_RED_MIN | FUSED_RED_MAX, BufDtype::I64) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const i64, n) };
            let mut best = sa[0];
            let is_max = base_op == FUSED_RED_MAX;
            for &x in &sa[1..] {
                if (is_max && x > best) || (!is_max && x < best) {
                    best = x;
                }
            }
            crate::heap::make_int(best)
        }
        (FUSED_RED_MIN | FUSED_RED_MAX, BufDtype::I32) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const i32, n) };
            let mut best = sa[0];
            let is_max = base_op == FUSED_RED_MAX;
            for &x in &sa[1..] {
                if (is_max && x > best) || (!is_max && x < best) {
                    best = x;
                }
            }
            crate::heap::make_int(i64::from(best))
        }
        _ => PyVal::STOP_ITER,
    }
}

#[inline]
fn cmp_f64(op: u8, lhs: f64, rhs: f64) -> bool {
    match op {
        FUSED_CMP_GT => lhs > rhs,
        FUSED_CMP_LT => lhs < rhs,
        FUSED_CMP_GTE => lhs >= rhs,
        FUSED_CMP_LTE => lhs <= rhs,
        FUSED_CMP_EQ => lhs == rhs,
        FUSED_CMP_NEQ => lhs != rhs,
        _ => false,
    }
}

#[inline]
fn cmp_i64(op: u8, lhs: i64, rhs: i64) -> bool {
    match op {
        FUSED_CMP_GT => lhs > rhs,
        FUSED_CMP_LT => lhs < rhs,
        FUSED_CMP_GTE => lhs >= rhs,
        FUSED_CMP_LTE => lhs <= rhs,
        FUSED_CMP_EQ => lhs == rhs,
        FUSED_CMP_NEQ => lhs != rhs,
        _ => false,
    }
}

/// Single-pass SIMD boolean mask (`a <cmp> (b|thresh)`) or conditional ternary selection
/// (`where(a <cmp> (b|thresh), x, y)`) over 1D `f64`/`f32`/`i64`/`i32` lists or `Py_buffer`s.
/// When `limit >= 0`, evaluates the first `limit` elements (returning `STOP_ITER` if any input
/// has fewer than `limit` elements); when `limit < 0`, evaluates full buffer length.
#[allow(clippy::too_many_arguments)]
pub fn fused_buf_where(
    cmp_tag: u8,
    a: PyVal,
    b: PyVal,
    x: PyVal,
    y: PyVal,
    thresh: f64,
    limit: i64,
) -> PyVal {
    let op = cmp_tag & 0x07;
    let buf_rhs = (cmp_tag & FUSED_WHERE_BUF_RHS) != 0;
    let mask_only = (cmp_tag & FUSED_WHERE_MASK_ONLY) != 0;

    let Some(va) = acquire_typed_buf(a, false) else {
        return PyVal::STOP_ITER;
    };
    if va.ndim != 1 || !va.is_c_contiguous() {
        return PyVal::STOP_ITER;
    }
    let n = if limit >= 0 {
        let Ok(lim) = usize::try_from(limit) else {
            return PyVal::STOP_ITER;
        };
        if va.total_elems() < lim {
            return PyVal::STOP_ITER;
        }
        lim
    } else {
        va.total_elems()
    };

    let vb_opt = if buf_rhs {
        let Some(vb) = acquire_typed_buf(b, false) else {
            return PyVal::STOP_ITER;
        };
        let len_ok = if limit >= 0 {
            vb.total_elems() >= n
        } else {
            vb.total_elems() == n
        };
        if vb.ndim != 1 || !vb.is_c_contiguous() || vb.dtype != va.dtype || !len_ok {
            return PyVal::STOP_ITER;
        }
        Some(vb)
    } else {
        None
    };

    if mask_only {
        let mut out_bools = vec![0u8; n];
        match va.dtype {
            BufDtype::F64 => {
                let sa = unsafe { slice::from_raw_parts(va.ptr as *const f64, n) };
                if let Some(vb) = vb_opt {
                    let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, n) };
                    for i in 0..n {
                        out_bools[i] = u8::from(cmp_f64(op, sa[i], sb[i]));
                    }
                } else {
                    for i in 0..n {
                        out_bools[i] = u8::from(cmp_f64(op, sa[i], thresh));
                    }
                }
            }
            BufDtype::F32 => {
                let sa = unsafe { slice::from_raw_parts(va.ptr as *const f32, n) };
                if let Some(vb) = vb_opt {
                    let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f32, n) };
                    for i in 0..n {
                        out_bools[i] = u8::from(cmp_f64(op, f64::from(sa[i]), f64::from(sb[i])));
                    }
                } else {
                    for i in 0..n {
                        out_bools[i] = u8::from(cmp_f64(op, f64::from(sa[i]), thresh));
                    }
                }
            }
            BufDtype::I64 => {
                let sa = unsafe { slice::from_raw_parts(va.ptr as *const i64, n) };
                if let Some(vb) = vb_opt {
                    let sb = unsafe { slice::from_raw_parts(vb.ptr as *const i64, n) };
                    for i in 0..n {
                        out_bools[i] = u8::from(cmp_i64(op, sa[i], sb[i]));
                    }
                } else {
                    let Some(th) = exact_i64_coeff(thresh) else {
                        return PyVal::STOP_ITER;
                    };
                    for i in 0..n {
                        out_bools[i] = u8::from(cmp_i64(op, sa[i], th));
                    }
                }
            }
            BufDtype::I32 => {
                let sa = unsafe { slice::from_raw_parts(va.ptr as *const i32, n) };
                if let Some(vb) = vb_opt {
                    let sb = unsafe { slice::from_raw_parts(vb.ptr as *const i32, n) };
                    for i in 0..n {
                        out_bools[i] = u8::from(cmp_i64(op, i64::from(sa[i]), i64::from(sb[i])));
                    }
                } else {
                    let Some(th) = exact_i64_coeff(thresh) else {
                        return PyVal::STOP_ITER;
                    };
                    for i in 0..n {
                        out_bools[i] = u8::from(cmp_i64(op, i64::from(sa[i]), th));
                    }
                }
            }
        }
        return crate::heap::alloc_pylist(PyList {
            storage: ListStorage::Bool(out_bools),
        });
    }

    // Ternary `where(cond, x, y)` producing homogeneous `PyList` of `x`/`y`'s dtype.
    let (Some(vx), Some(vy)) = (acquire_typed_buf(x, false), acquire_typed_buf(y, false)) else {
        return PyVal::STOP_ITER;
    };
    let xy_len_ok = if limit >= 0 {
        vx.total_elems() >= n && vy.total_elems() >= n
    } else {
        vx.total_elems() == n && vy.total_elems() == n
    };
    if vx.ndim != 1
        || vy.ndim != 1
        || !vx.is_c_contiguous()
        || !vy.is_c_contiguous()
        || vx.dtype != vy.dtype
        || !xy_len_ok
    {
        return PyVal::STOP_ITER;
    }

    match (va.dtype, vx.dtype) {
        (BufDtype::F64, BufDtype::F64) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const f64, n) };
            let sx = unsafe { slice::from_raw_parts(vx.ptr as *const f64, n) };
            let sy = unsafe { slice::from_raw_parts(vy.ptr as *const f64, n) };
            let mut out = vec![0.0f64; n];
            if let Some(vb) = vb_opt {
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, n) };
                for i in 0..n {
                    out[i] = if cmp_f64(op, sa[i], sb[i]) {
                        sx[i]
                    } else {
                        sy[i]
                    };
                }
            } else {
                for i in 0..n {
                    out[i] = if cmp_f64(op, sa[i], thresh) {
                        sx[i]
                    } else {
                        sy[i]
                    };
                }
            }
            crate::heap::alloc_pylist(PyList::from_f64_vec(out))
        }
        (BufDtype::F32, BufDtype::F32) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const f32, n) };
            let sx = unsafe { slice::from_raw_parts(vx.ptr as *const f32, n) };
            let sy = unsafe { slice::from_raw_parts(vy.ptr as *const f32, n) };
            let mut out = vec![0.0f64; n];
            if let Some(vb) = vb_opt {
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f32, n) };
                for i in 0..n {
                    out[i] = f64::from(if cmp_f64(op, f64::from(sa[i]), f64::from(sb[i])) {
                        sx[i]
                    } else {
                        sy[i]
                    });
                }
            } else {
                for i in 0..n {
                    out[i] = f64::from(if cmp_f64(op, f64::from(sa[i]), thresh) {
                        sx[i]
                    } else {
                        sy[i]
                    });
                }
            }
            crate::heap::alloc_pylist(PyList::from_f64_vec(out))
        }
        (BufDtype::I64, BufDtype::I64) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const i64, n) };
            let sx = unsafe { slice::from_raw_parts(vx.ptr as *const i64, n) };
            let sy = unsafe { slice::from_raw_parts(vy.ptr as *const i64, n) };
            let mut out = vec![0i64; n];
            if let Some(vb) = vb_opt {
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const i64, n) };
                for i in 0..n {
                    out[i] = if cmp_i64(op, sa[i], sb[i]) {
                        sx[i]
                    } else {
                        sy[i]
                    };
                }
            } else {
                let Some(th) = exact_i64_coeff(thresh) else {
                    return PyVal::STOP_ITER;
                };
                for i in 0..n {
                    out[i] = if cmp_i64(op, sa[i], th) { sx[i] } else { sy[i] };
                }
            }
            crate::heap::alloc_pylist(PyList::from_i64_vec(out))
        }
        (BufDtype::I32, BufDtype::I32) => {
            let sa = unsafe { slice::from_raw_parts(va.ptr as *const i32, n) };
            let sx = unsafe { slice::from_raw_parts(vx.ptr as *const i32, n) };
            let sy = unsafe { slice::from_raw_parts(vy.ptr as *const i32, n) };
            let mut out = vec![0i64; n];
            if let Some(vb) = vb_opt {
                let sb = unsafe { slice::from_raw_parts(vb.ptr as *const i32, n) };
                for i in 0..n {
                    out[i] = i64::from(if cmp_i64(op, i64::from(sa[i]), i64::from(sb[i])) {
                        sx[i]
                    } else {
                        sy[i]
                    });
                }
            } else {
                let Some(th) = exact_i64_coeff(thresh) else {
                    return PyVal::STOP_ITER;
                };
                for i in 0..n {
                    out[i] = i64::from(if cmp_i64(op, i64::from(sa[i]), th) {
                        sx[i]
                    } else {
                        sy[i]
                    });
                }
            }
            crate::heap::alloc_pylist(PyList::from_i64_vec(out))
        }
        _ => PyVal::STOP_ITER,
    }
}

// =========================================================================
// Phase 39: General N-D Strided & DLPack Zero-Copy Tensor Fusion
// =========================================================================

use std::sync::atomic::{AtomicU64, Ordering};

static FUSED_ND_EVAL_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of fused N-D / DLPack expressions evaluated via [`fused_nd_eval`].
pub fn fused_nd_eval_count() -> u64 {
    FUSED_ND_EVAL_COUNT.load(Ordering::Relaxed)
}

/// Resets the Phase 39 fused N-D evaluation counter.
pub fn reset_fused_nd_eval_count() {
    FUSED_ND_EVAL_COUNT.store(0, Ordering::Relaxed);
}

fn alloc_empty_like_nd(proto: PyVal, out_shape: &[usize]) -> Option<PyVal> {
    if let Some(hook) = find_empty_like_hook(proto, "__pyc_empty_like_nd__") {
        let shape_tup = crate::heap::alloc(PyObject::Tuple(
            out_shape
                .iter()
                .map(|&d| crate::heap::make_int(d as i64))
                .collect(),
        ));
        let out = call_value(hook, &[shape_tup], &[]);
        if !has_exc() {
            return Some(out);
        }
        crate::ops::clear_exc();
    }
    if let Some(hook) = find_empty_like_hook(proto, "__pyc_empty_like__") {
        let args: Vec<PyVal> = out_shape
            .iter()
            .map(|&d| crate::heap::make_int(d as i64))
            .collect();
        let out = call_value(hook, &args, &[]);
        if !has_exc() {
            return Some(out);
        }
        crate::ops::clear_exc();
    }
    None
}

/// Evaluates a fused multi-operator arithmetic expression tree directly over arbitrary N-D
/// strided `Py_buffer` or DLPack (`__dlpack__` / `__dlpack_device__`) tensors with full
/// right-aligned NumPy broadcasting and zero intermediate tensor allocations.
#[allow(clippy::too_many_arguments)]
pub fn fused_nd_eval(
    op_tag: u8,
    a: PyVal,
    b: PyVal,
    c: PyVal,
    s0: f64,
    s1: f64,
    s2: f64,
    bias: f64,
) -> PyVal {
    use crate::dlpack::{
        NdDtype, acquire_nd_buffer_view, advance_coords, broadcast_nd_shapes, broadcast_strides_for,
    };

    let Some(va) = acquire_nd_buffer_view(a, false) else {
        return PyVal::STOP_ITER;
    };
    let need_b = op_tag != FUSED_OP_AFFINE;
    let need_c = matches!(
        op_tag,
        FUSED_OP_AXPBYPCZ | FUSED_OP_MUL_ADD | FUSED_OP_MUL_SUB
    );
    let vb_opt = if need_b {
        let Some(vb) = acquire_nd_buffer_view(b, false) else {
            return PyVal::STOP_ITER;
        };
        Some(vb)
    } else {
        None
    };
    let vc_opt = if need_c {
        let Some(vc) = acquire_nd_buffer_view(c, false) else {
            return PyVal::STOP_ITER;
        };
        Some(vc)
    } else {
        None
    };

    let mut shapes: Vec<&[usize]> = Vec::with_capacity(3);
    shapes.push(&va.shape);
    if let Some(vb) = &vb_opt {
        shapes.push(&vb.shape);
    }
    if let Some(vc) = &vc_opt {
        shapes.push(&vc.shape);
    }
    let Some(out_shape) = broadcast_nd_shapes(&shapes) else {
        return PyVal::STOP_ITER;
    };

    // Select prototype operand with highest rank (preferring objects with `__pyc_empty_like_nd__`).
    let mut proto = a;
    let mut best_ndim = va.ndim();
    if let Some(vb) = &vb_opt
        && vb.ndim() > best_ndim
    {
        proto = b;
        best_ndim = vb.ndim();
    }
    if let Some(vc) = &vc_opt
        && vc.ndim() > best_ndim
    {
        proto = c;
    }

    let Some(out_obj) = alloc_empty_like_nd(proto, &out_shape)
        .or_else(|| alloc_empty_like_nd(a, &out_shape))
        .or_else(|| {
            if need_b {
                alloc_empty_like_nd(b, &out_shape)
            } else {
                None
            }
        })
        .or_else(|| {
            if need_c {
                alloc_empty_like_nd(c, &out_shape)
            } else {
                None
            }
        })
    else {
        return PyVal::STOP_ITER;
    };

    let Some(vout) = acquire_nd_buffer_view(out_obj, true) else {
        return PyVal::STOP_ITER;
    };
    if vout.shape != out_shape || !vout.is_c_contiguous() {
        return PyVal::STOP_ITER;
    }

    FUSED_ND_EVAL_COUNT.fetch_add(1, Ordering::Relaxed);
    let total = vout.total_elems();
    if total == 0 {
        return out_obj;
    }

    // Fast path: all operands C-contiguous `f64` with identical shape (zero coordinate math!).
    let all_flat_f64 = va.dtype == NdDtype::F64
        && vout.dtype == NdDtype::F64
        && va.shape == out_shape
        && va.is_c_contiguous()
        && vb_opt
            .as_ref()
            .is_none_or(|v| v.dtype == NdDtype::F64 && v.shape == out_shape && v.is_c_contiguous())
        && vc_opt
            .as_ref()
            .is_none_or(|v| v.dtype == NdDtype::F64 && v.shape == out_shape && v.is_c_contiguous());

    if all_flat_f64 {
        let sa = unsafe { slice::from_raw_parts(va.ptr as *const f64, total) };
        let dst = unsafe { slice::from_raw_parts_mut(vout.ptr as *mut f64, total) };
        match op_tag {
            FUSED_OP_AFFINE => {
                for i in 0..total {
                    dst[i] = sa[i] * s0 + bias;
                }
            }
            FUSED_OP_AXPBY => {
                if let Some(vb) = &vb_opt {
                    let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, total) };
                    for i in 0..total {
                        dst[i] = sa[i] * s0 + sb[i] * s1 + bias;
                    }
                }
            }
            FUSED_OP_AXPBYPCZ => {
                if let (Some(vb), Some(vc)) = (&vb_opt, &vc_opt) {
                    let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, total) };
                    let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f64, total) };
                    for i in 0..total {
                        dst[i] = sa[i] * s0 + sb[i] * s1 + sc[i] * s2 + bias;
                    }
                }
            }
            FUSED_OP_MUL_ADD => {
                if let (Some(vb), Some(vc)) = (&vb_opt, &vc_opt) {
                    let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, total) };
                    let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f64, total) };
                    for i in 0..total {
                        dst[i] = sa[i] * sb[i] + sc[i];
                    }
                }
            }
            FUSED_OP_MUL_SUB => {
                if let (Some(vb), Some(vc)) = (&vb_opt, &vc_opt) {
                    let sb = unsafe { slice::from_raw_parts(vb.ptr as *const f64, total) };
                    let sc = unsafe { slice::from_raw_parts(vc.ptr as *const f64, total) };
                    for i in 0..total {
                        dst[i] = sa[i] * sb[i] - sc[i];
                    }
                }
            }
            _ => return PyVal::STOP_ITER,
        }
        return out_obj;
    }

    // General N-D strided broadcast kernel (supports 1D/2D/3D/4D+, transposed views, mixed dtypes).
    let st_a = broadcast_strides_for(&va, &out_shape);
    let st_b = vb_opt
        .as_ref()
        .map(|v| broadcast_strides_for(v, &out_shape));
    let st_c = vc_opt
        .as_ref()
        .map(|v| broadcast_strides_for(v, &out_shape));
    let ndim = out_shape.len();
    let mut coords = vec![0usize; ndim];

    for flat in 0..total {
        let mut off_a = 0isize;
        let mut off_b = 0isize;
        let mut off_c = 0isize;
        for d in 0..ndim {
            let ci = coords[d] as isize;
            off_a += ci * st_a[d];
            if let Some(sb) = &st_b {
                off_b += ci * sb[d];
            }
            if let Some(sc) = &st_c {
                off_c += ci * sc[d];
            }
        }
        // SAFETY: `coords` stays strictly inside `out_shape` and broadcast strides stay in bounds.
        let xa = unsafe { va.read_f64(off_a) };
        let xb = vb_opt
            .as_ref()
            .map_or(0.0, |v| unsafe { v.read_f64(off_b) });
        let xc = vc_opt
            .as_ref()
            .map_or(0.0, |v| unsafe { v.read_f64(off_c) });
        let res = match op_tag {
            FUSED_OP_AFFINE => xa * s0 + bias,
            FUSED_OP_AXPBY => xa * s0 + xb * s1 + bias,
            FUSED_OP_AXPBYPCZ => xa * s0 + xb * s1 + xc * s2 + bias,
            FUSED_OP_MUL_ADD => xa * xb + xc,
            FUSED_OP_MUL_SUB => xa * xb - xc,
            _ => return PyVal::STOP_ITER,
        };
        unsafe { vout.write_f64(flat as isize, res) };
        advance_coords(&mut coords, &out_shape);
    }

    out_obj
}
