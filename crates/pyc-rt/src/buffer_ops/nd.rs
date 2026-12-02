//! N-dimensional contiguous and broadcast fused tensor evaluation kernels.

#[allow(unused_imports)]
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) static FUSED_ND_EVAL_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of fused N-D / DLPack expressions evaluated via [`fused_nd_eval`].
pub fn fused_nd_eval_count() -> u64 {
    FUSED_ND_EVAL_COUNT.load(Ordering::Relaxed)
}

/// Resets the Phase 39 fused N-D evaluation counter.
pub fn reset_fused_nd_eval_count() {
    FUSED_ND_EVAL_COUNT.store(0, Ordering::Relaxed);
}

pub(super) fn alloc_empty_like_nd(proto: PyVal, out_shape: &[usize]) -> Option<PyVal> {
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
