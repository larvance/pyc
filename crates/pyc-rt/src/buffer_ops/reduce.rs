//! Fused buffer reductions (`sum`, `min`, `max`, `dot`, `norm2`) and `where` kernels.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_i64(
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
pub(super) fn eval_i32(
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
pub(super) fn cmp_f64(op: u8, lhs: f64, rhs: f64) -> bool {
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
pub(super) fn cmp_i64(op: u8, lhs: i64, rhs: i64) -> bool {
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
