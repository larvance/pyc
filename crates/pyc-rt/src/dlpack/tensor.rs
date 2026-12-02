//! DLPack tensor construction, export/import capsules, and elementwise tensor helpers.

#[allow(unused_imports)]
use super::*;

/// Helper to export any `pyc` buffer (`memoryview`, `array.array`, `list`, `NdTensor`) as a DLPack capsule.
pub fn export_pyval_dlpack(obj: PyVal) -> PyVal {
    let Some(view) = acquire_nd_buffer_view(obj, false) else {
        return crate::heap::raise_msg(
            "TypeError",
            "object cannot be exported via DLPack protocol",
        );
    };
    export_nd_view_as_dlpack(&view, Some(obj))
}

pub(super) fn make_rt_fn<F>(name: &str, f: F) -> PyVal
where
    F: Fn(&[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync + 'static,
{
    crate::heap::alloc(PyObject::NativeFn {
        name: name.to_owned(),
        func: crate::heap::NativeFnWrapper(Arc::new(f)),
    })
}

pub(super) fn build_nd_tolist(view: &NdBufferView, dim: usize, base_off: isize) -> PyVal {
    if dim >= view.shape.len() {
        // SAFETY: `base_off` is within `view.shape` bounds.
        let v = unsafe { view.read_f64(base_off) };
        return match view.dtype {
            NdDtype::F64 | NdDtype::F32 => PyVal::from_float(v),
            NdDtype::Bool => PyVal::from_bool(v != 0.0),
            _ => crate::heap::make_int(v as i64),
        };
    }
    let n = view.shape[dim];
    let st = view.strides_elems[dim];
    if dim + 1 == view.shape.len() && matches!(view.dtype, NdDtype::F64) {
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            // SAFETY: within bounds.
            vals.push(unsafe { view.read_f64(base_off + (i as isize) * st) });
        }
        return crate::heap::alloc_pylist(PyList::from_f64_vec(vals));
    }
    let mut items = Vec::with_capacity(n);
    for i in 0..n {
        items.push(build_nd_tolist(view, dim + 1, base_off + (i as isize) * st));
    }
    crate::heap::alloc_pylist(PyList::from_vals(items))
}

/// Allocates a new writable zero-initialized C-contiguous `NdTensor` with the given `shape` and `dtype`.
pub fn alloc_empty_nd_tensor(shape: Vec<usize>, dtype: NdDtype) -> PyVal {
    let total: usize = shape.iter().copied().product();
    let nbytes = total.saturating_mul(dtype.itemsize());
    let mut buf = vec![0u8; nbytes.max(8)];
    let ptr = buf.as_mut_ptr() as usize;
    let backing = Arc::new(Mutex::new(buf));
    let strides = c_contiguous_strides(&shape);
    make_nd_tensor_obj(NdTensorPayload {
        ptr,
        dtype,
        shape,
        strides_elems: strides,
        readonly: false,
        backing: Some(backing),
        dlpack_guard: None,
    })
}

/// Wraps an [`NdTensorPayload`] into a Python-visible `NdTensor` object supporting `__dlpack__`,
/// `__dlpack_device__`, `shape`, `strides`, `ndim`, `dtype`, `data_ptr`, `tolist()`, `transpose()`,
/// `__pyc_empty_like_nd__`, and elementwise `+`/`-`/`*`/`/` (fusing via `IrOp::FusedBufEval`!).
pub fn make_nd_tensor_obj(payload: NdTensorPayload) -> PyVal {
    let shape_tup = crate::heap::alloc(PyObject::Tuple(
        payload
            .shape
            .iter()
            .map(|&d| crate::heap::make_int(d as i64))
            .collect(),
    ));
    let strides_tup = crate::heap::alloc(PyObject::Tuple(
        payload
            .strides_elems
            .iter()
            .map(|&s| crate::heap::make_int(s as i64))
            .collect(),
    ));
    let ndim_v = crate::heap::make_int(payload.shape.len() as i64);
    let dtype_v = crate::heap::make_str(payload.dtype.name().to_owned());
    let ptr_v = crate::heap::make_int(payload.ptr as i64);
    let arc = Arc::new(payload);

    let a_dl = Arc::clone(&arc);
    let dlpack_fn = make_rt_fn("__dlpack__", move |_, _| {
        let view = a_dl.as_view();
        export_nd_view_as_dlpack(&view, None)
    });

    let dlpack_dev_fn = make_rt_fn("__dlpack_device__", move |_, _| {
        crate::heap::alloc(PyObject::Tuple(vec![
            crate::heap::make_int(i64::from(K_DL_CPU)),
            crate::heap::make_int(0),
        ]))
    });

    let a_list = Arc::clone(&arc);
    let tolist_fn = make_rt_fn("tolist", move |_, _| {
        let view = a_list.as_view();
        build_nd_tolist(&view, 0, 0)
    });

    let a_tr = Arc::clone(&arc);
    let transpose_fn = make_rt_fn("transpose", move |args, _| {
        let ndim = a_tr.shape.len();
        let axes: Vec<usize> = if args.is_empty() {
            (0..ndim).rev().collect()
        } else {
            let raw: Vec<i64> = if args.len() == 1 && crate::heap::as_i64(args[0]).is_none() {
                ops::collect_iterable(args[0])
                    .into_iter()
                    .filter_map(crate::heap::as_i64)
                    .collect()
            } else {
                args.iter()
                    .copied()
                    .filter_map(crate::heap::as_i64)
                    .collect()
            };
            if raw.len() != ndim {
                return crate::heap::raise_msg(
                    "ValueError",
                    "axes don't match tensor ndim in transpose()",
                );
            }
            let mut perm = Vec::with_capacity(ndim);
            let mut seen = vec![false; ndim];
            for mut ax in raw {
                if ax < 0 {
                    ax += ndim as i64;
                }
                if ax < 0 || (ax as usize) >= ndim || seen[ax as usize] {
                    return crate::heap::raise_msg("ValueError", "invalid axis in transpose()");
                }
                seen[ax as usize] = true;
                perm.push(ax as usize);
            }
            perm
        };
        let sh: Vec<usize> = axes.iter().map(|&ax| a_tr.shape[ax]).collect();
        let st: Vec<isize> = axes.iter().map(|&ax| a_tr.strides_elems[ax]).collect();
        make_nd_tensor_obj(NdTensorPayload {
            ptr: a_tr.ptr,
            dtype: a_tr.dtype,
            shape: sh,
            strides_elems: st,
            readonly: a_tr.readonly,
            backing: a_tr.backing.clone(),
            dlpack_guard: a_tr.dlpack_guard.clone(),
        })
    });

    let a_empty = Arc::clone(&arc);
    let empty_like_nd_fn = make_rt_fn("__pyc_empty_like_nd__", move |args, _| {
        let Some(&sh_arg) = args.first() else {
            return alloc_empty_nd_tensor(a_empty.shape.clone(), a_empty.dtype);
        };
        let dims: Vec<usize> = ops::collect_iterable(sh_arg)
            .into_iter()
            .map(|v| crate::heap::as_i64(v).unwrap_or(0).max(0) as usize)
            .collect();
        alloc_empty_nd_tensor(dims, a_empty.dtype)
    });

    let a_empty2 = Arc::clone(&arc);
    let empty_like_fn = make_rt_fn("__pyc_empty_like__", move |args, _| {
        let dims: Vec<usize> = args
            .iter()
            .map(|&v| crate::heap::as_i64(v).unwrap_or(0).max(0) as usize)
            .collect();
        if dims.is_empty() {
            alloc_empty_nd_tensor(a_empty2.shape.clone(), a_empty2.dtype)
        } else {
            alloc_empty_nd_tensor(dims, a_empty2.dtype)
        }
    });

    let a_len = Arc::clone(&arc);
    let len_fn = make_rt_fn("__len__", move |_, _| {
        crate::heap::make_int(a_len.shape.first().copied().unwrap_or(0) as i64)
    });

    let make_bin = |op_name: &str, op_code: u8| {
        let a_self = Arc::clone(&arc);
        make_rt_fn(op_name, move |args, _| {
            let Some(&other) = args.first() else {
                return crate::heap::raise_msg("TypeError", "binary op requires operand");
            };
            eval_nd_binary_op(&a_self.as_view(), other, op_code, false)
        })
    };
    let make_rbin = |op_name: &str, op_code: u8| {
        let a_self = Arc::clone(&arc);
        make_rt_fn(op_name, move |args, _| {
            let Some(&other) = args.first() else {
                return crate::heap::raise_msg("TypeError", "binary op requires operand");
            };
            eval_nd_binary_op(&a_self.as_view(), other, op_code, true)
        })
    };

    crate::heap::alloc(PyObject::NativeObj {
        type_name: "NdTensor".to_owned(),
        attrs: vec![
            ("shape".to_owned(), shape_tup),
            ("strides".to_owned(), strides_tup),
            ("ndim".to_owned(), ndim_v),
            ("dtype".to_owned(), dtype_v),
            ("data_ptr".to_owned(), ptr_v),
            ("__dlpack__".to_owned(), dlpack_fn),
            ("__dlpack_device__".to_owned(), dlpack_dev_fn),
            ("tolist".to_owned(), tolist_fn),
            ("transpose".to_owned(), transpose_fn),
            ("__pyc_empty_like_nd__".to_owned(), empty_like_nd_fn),
            ("__pyc_empty_like__".to_owned(), empty_like_fn),
            ("__len__".to_owned(), len_fn),
            ("__add__".to_owned(), make_bin("__add__", 0)),
            ("__radd__".to_owned(), make_rbin("__radd__", 0)),
            ("__sub__".to_owned(), make_bin("__sub__", 1)),
            ("__rsub__".to_owned(), make_rbin("__rsub__", 1)),
            ("__mul__".to_owned(), make_bin("__mul__", 2)),
            ("__rmul__".to_owned(), make_rbin("__rmul__", 2)),
            ("__truediv__".to_owned(), make_bin("__truediv__", 3)),
            ("__rtruediv__".to_owned(), make_rbin("__rtruediv__", 3)),
        ],
        payload: NativePayload(arc),
    })
}

pub(super) fn scalar_as_f64(v: PyVal) -> Option<f64> {
    if let Some(f) = v.as_float() {
        return Some(f);
    }
    crate::heap::as_i64(v).map(|n| n as f64)
}

/// Right-aligned NumPy-style broadcast shape resolution across arbitrary N-D views.
pub fn broadcast_nd_shapes(shapes: &[&[usize]]) -> Option<Vec<usize>> {
    let max_ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; max_ndim];
    for sh in shapes {
        let pad = max_ndim - sh.len();
        for (i, &dim) in sh.iter().enumerate() {
            let cur = out[pad + i];
            if cur == 1 {
                out[pad + i] = dim;
            } else if dim != 1 && dim != cur {
                return None;
            }
        }
    }
    Some(out)
}

/// Computes effective right-aligned broadcast strides for `view` matching `out_shape`.
pub fn broadcast_strides_for(view: &NdBufferView, out_shape: &[usize]) -> Vec<isize> {
    let pad = out_shape.len().saturating_sub(view.shape.len());
    let mut eff = vec![0isize; out_shape.len()];
    for (i, (&dim, &st)) in view.shape.iter().zip(view.strides_elems.iter()).enumerate() {
        eff[pad + i] = if dim == 1 && out_shape[pad + i] > 1 {
            0
        } else {
            st
        };
    }
    eff
}

/// Helper for single binary ops on `NdTensor` (`+`, `-`, `*`, `/`) supporting scalars and arbitrary N-D broadcast.
pub(super) fn eval_nd_binary_op(
    lhs: &NdBufferView,
    rhs_val: PyVal,
    op: u8,
    reverse: bool,
) -> PyVal {
    if let Some(sc) = scalar_as_f64(rhs_val) {
        let out_obj = alloc_empty_nd_tensor(lhs.shape.clone(), NdDtype::F64);
        let Some(out_view) = acquire_nd_buffer_view(out_obj, true) else {
            return crate::heap::raise_msg("RuntimeError", "failed to pin NdTensor output");
        };
        let total = out_view.total_elems();
        let ndim = lhs.shape.len();
        let mut coords = vec![0usize; ndim];
        for flat in 0..total {
            let mut off = 0isize;
            for (&c, &st) in coords.iter().zip(&lhs.strides_elems) {
                off += (c as isize) * st;
            }
            // SAFETY: `coords` is in-bounds of `lhs.shape`, `flat` is in-bounds of `out_view`.
            let a = unsafe { lhs.read_f64(off) };
            let (x, y) = if reverse { (sc, a) } else { (a, sc) };
            let r = match op {
                0 => x + y,
                1 => x - y,
                2 => x * y,
                _ => x / y,
            };
            unsafe { out_view.write_f64(flat as isize, r) };
            advance_coords(&mut coords, &lhs.shape);
        }
        return out_obj;
    }

    let Some(rhs) = acquire_nd_buffer_view(rhs_val, false) else {
        return crate::heap::raise_msg("TypeError", "unsupported operand type for NdTensor");
    };
    let Some(out_shape) = broadcast_nd_shapes(&[&lhs.shape, &rhs.shape]) else {
        return crate::heap::raise_msg(
            "ValueError",
            "operands could not be broadcast together with shapes",
        );
    };
    let st_l = broadcast_strides_for(lhs, &out_shape);
    let st_r = broadcast_strides_for(&rhs, &out_shape);
    let out_obj = alloc_empty_nd_tensor(out_shape.clone(), NdDtype::F64);
    let Some(out_view) = acquire_nd_buffer_view(out_obj, true) else {
        return crate::heap::raise_msg("RuntimeError", "failed to pin NdTensor output");
    };
    let total = out_view.total_elems();
    let ndim = out_shape.len();
    let mut coords = vec![0usize; ndim];
    for flat in 0..total {
        let mut off_l = 0isize;
        let mut off_r = 0isize;
        for d in 0..ndim {
            let c = coords[d] as isize;
            off_l += c * st_l[d];
            off_r += c * st_r[d];
        }
        // SAFETY: coordinates are strictly within broadcast bounds.
        let a = unsafe { lhs.read_f64(off_l) };
        let b = unsafe { rhs.read_f64(off_r) };
        let (x, y) = if reverse { (b, a) } else { (a, b) };
        let r = match op {
            0 => x + y,
            1 => x - y,
            2 => x * y,
            _ => x / y,
        };
        unsafe { out_view.write_f64(flat as isize, r) };
        advance_coords(&mut coords, &out_shape);
    }
    out_obj
}

#[inline]
pub fn advance_coords(coords: &mut [usize], shape: &[usize]) {
    for d in (0..shape.len()).rev() {
        coords[d] += 1;
        if coords[d] < shape[d] {
            return;
        }
        coords[d] = 0;
    }
}

/// Python-callable `pyc_dlpack.from_dlpack(ext_tensor)`: zero-copy imports ANY DLPack producer
/// (or raw `"dltensor"` `PyCapsule`) into an [`NdTensor`] sharing the exact same memory address!
pub fn py_from_dlpack(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    let Some(&obj) = args.first() else {
        return crate::heap::raise_msg("TypeError", "from_dlpack() missing 1 required argument");
    };
    // Accept either a raw `"dltensor"` PyCapsule OR an object implementing `__dlpack__()`.
    let view = consume_dlpack_capsule(obj).or_else(|| {
        let dl_fn = ops::py_getattr(obj, "__dlpack__");
        if has_exc() {
            clear_exc();
            return None;
        }
        let cap = call_value(dl_fn, &[], &[]);
        if has_exc() {
            return None;
        }
        consume_dlpack_capsule(cap)
    });
    if has_exc() {
        return PyVal::NONE;
    }
    let Some(v) = view else {
        return crate::heap::raise_msg(
            "TypeError",
            "from_dlpack(): object does not expose a valid CPU DLPack tensor",
        );
    };
    make_nd_tensor_obj(NdTensorPayload {
        ptr: v.ptr,
        dtype: v.dtype,
        shape: v.shape,
        strides_elems: v.strides_elems,
        readonly: v.readonly,
        backing: v._owned_backing,
        dlpack_guard: v._dlpack_guard,
    })
}

/// Python-callable `pyc_dlpack.tensor(flat_data, shape, dtype="float64")`: builds a C-contiguous
/// `NdTensor` initialized from `flat_data` (list/iterable) with arbitrary N-D `shape`.
pub fn py_make_tensor(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let Some(&data_arg) = args.first() else {
        return crate::heap::raise_msg("TypeError", "tensor() requires data argument");
    };
    let flat_vals: Vec<f64> = ops::collect_iterable(data_arg)
        .into_iter()
        .map(|v| scalar_as_f64(v).unwrap_or(0.0))
        .collect();
    let shape: Vec<usize> = if let Some(&sh_arg) = args.get(1) {
        ops::collect_iterable(sh_arg)
            .into_iter()
            .map(|v| crate::heap::as_i64(v).unwrap_or(0).max(0) as usize)
            .collect()
    } else {
        vec![flat_vals.len()]
    };
    let dtype_str = args
        .get(2)
        .copied()
        .or_else(|| kw.iter().find(|(k, _)| k == "dtype").map(|(_, v)| *v))
        .map(crate::fmt::py_str)
        .unwrap_or_else(|| "float64".to_owned());
    let dtype = match dtype_str.as_str() {
        "float64" | "f64" | "d" => NdDtype::F64,
        "float32" | "f32" | "f" => NdDtype::F32,
        "int64" | "i64" | "q" => NdDtype::I64,
        "int32" | "i32" | "i" => NdDtype::I32,
        _ => NdDtype::F64,
    };
    let total: usize = shape.iter().copied().product();
    if total != flat_vals.len() {
        return crate::heap::raise_msg(
            "ValueError",
            format!(
                "cannot reshape {} elements into shape {:?}",
                flat_vals.len(),
                shape
            ),
        );
    }
    let obj = alloc_empty_nd_tensor(shape, dtype);
    if let Some(view) = acquire_nd_buffer_view(obj, true) {
        for (i, &val) in flat_vals.iter().enumerate() {
            // SAFETY: `i < total` which equals `view.total_elems()`.
            unsafe { view.write_f64(i as isize, val) };
        }
    }
    obj
}

/// Python-callable `pyc_dlpack.to_dlpack(obj)`: exports any compatible buffer (`NdTensor`,
/// `memoryview`, `array.array`, homogeneous `list`, or DLPack producer) as a `"dltensor"` `PyCapsule`.
pub fn py_to_dlpack(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    let Some(&obj) = args.first() else {
        return crate::heap::raise_msg("TypeError", "to_dlpack() missing 1 required argument");
    };
    let Some(view) = acquire_nd_buffer_view(obj, false) else {
        return crate::heap::raise_msg(
            "TypeError",
            "to_dlpack(): object does not expose a compatible CPU buffer",
        );
    };
    export_nd_view_as_dlpack(&view, Some(obj))
}
