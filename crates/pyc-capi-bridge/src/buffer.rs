//! Multi-dimensional strided `Py_buffer` protocol and `memoryview` wrapper.

#[allow(unused_imports)]
use super::*;

// =========================================================================
// Multi-Dimensional Strided Buffer Protocol (`Py_buffer` / `memoryview`)
// =========================================================================

pub(super) unsafe fn nd_elem_ptr(
    base: *const u8,
    indices: &[isize],
    strides: &[isize],
    suboffsets: &[isize],
) -> *const u8 {
    let mut ptr = base;
    for (dim, (&idx, &stride)) in indices.iter().zip(strides.iter()).enumerate() {
        ptr = unsafe { ptr.offset(idx * stride) };
        if let Some(&sub) = suboffsets.get(dim)
            && sub >= 0
        {
            let indirect = unsafe { *(ptr as *const *const u8) };
            ptr = unsafe { indirect.offset(sub) };
        }
    }
    ptr
}

pub(super) unsafe fn linearize_nd_bytes(
    base: *const u8,
    itemsize: usize,
    shape: &[isize],
    strides: &[isize],
    suboffsets: &[isize],
) -> Vec<u8> {
    if base.is_null() {
        return Vec::new();
    }
    if shape.is_empty() {
        return unsafe { std::slice::from_raw_parts(base, itemsize) }.to_vec();
    }
    let mut total_elems: usize = 1;
    for &dim in shape {
        if dim <= 0 {
            return Vec::new();
        }
        total_elems = total_elems.saturating_mul(dim as usize);
    }
    let mut out = Vec::with_capacity(total_elems.saturating_mul(itemsize));
    let mut coords = vec![0isize; shape.len()];
    #[allow(clippy::too_many_arguments)]
    fn walk(
        dim: usize,
        base: *const u8,
        itemsize: usize,
        shape: &[isize],
        strides: &[isize],
        suboffsets: &[isize],
        coords: &mut [isize],
        out: &mut Vec<u8>,
    ) {
        if dim == shape.len() {
            let ptr = unsafe { nd_elem_ptr(base, coords, strides, suboffsets) };
            let sl = unsafe { std::slice::from_raw_parts(ptr, itemsize) };
            out.extend_from_slice(sl);
            return;
        }
        for i in 0..shape[dim] {
            coords[dim] = i;
            walk(
                dim + 1,
                base,
                itemsize,
                shape,
                strides,
                suboffsets,
                coords,
                out,
            );
        }
    }
    walk(
        0,
        base,
        itemsize,
        shape,
        strides,
        suboffsets,
        &mut coords,
        &mut out,
    );
    out
}

pub(super) fn is_c_contiguous(shape: &[isize], strides: &[isize], itemsize: usize) -> bool {
    if shape.is_empty() {
        return true;
    }
    let mut expected = itemsize as isize;
    for (&dim, &st) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && st != expected {
            return false;
        }
        expected = expected.saturating_mul(dim.max(1));
    }
    true
}

pub(super) fn is_f_contiguous(shape: &[isize], strides: &[isize], itemsize: usize) -> bool {
    if shape.is_empty() {
        return true;
    }
    let mut expected = itemsize as isize;
    for (&dim, &st) in shape.iter().zip(strides.iter()) {
        if dim > 1 && st != expected {
            return false;
        }
        expected = expected.saturating_mul(dim.max(1));
    }
    true
}

pub(super) fn acquire_foreign_buffer(obj: PyVal) -> Option<PyBufferView> {
    let addr = extract_foreign_ptr(obj)?;
    let api = load_cpy()?;
    let _gil = GilGuard::acquire(api);
    let ptr = addr as *mut CPythonObject;
    if unsafe { (api.check_buffer)(ptr) } == 0 {
        return None;
    }
    let mut buf = CPyBuffer::default();
    let got = unsafe { (api.get_buffer)(ptr, &mut buf, PYBUF_INDIRECT | 0x0004) } == 0
        || unsafe {
            (api.err_clear)();
            (api.get_buffer)(ptr, &mut buf, PYBUF_FULL_RO) == 0
        }
        || unsafe {
            (api.err_clear)();
            (api.get_buffer)(ptr, &mut buf, PYBUF_RECORDS_RO) == 0
        }
        || unsafe {
            (api.err_clear)();
            (api.get_buffer)(ptr, &mut buf, PYBUF_SIMPLE) == 0
        };
    if !got {
        unsafe { (api.err_clear)() };
        return None;
    }
    let len = buf.len.max(0) as usize;
    let itemsize = buf.itemsize.max(1) as usize;
    let ndim = buf.ndim.max(0) as usize;
    let format = if buf.format.is_null() {
        "B".to_owned()
    } else {
        unsafe { CStr::from_ptr(buf.format) }
            .to_string_lossy()
            .into_owned()
    };
    let shape = if ndim == 0 {
        Vec::new()
    } else if !buf.shape.is_null() {
        unsafe { std::slice::from_raw_parts(buf.shape, ndim) }.to_vec()
    } else {
        vec![(len / itemsize) as isize]
    };
    let strides = if ndim == 0 {
        Vec::new()
    } else if !buf.strides.is_null() {
        unsafe { std::slice::from_raw_parts(buf.strides, ndim) }.to_vec()
    } else {
        let mut st = vec![itemsize as isize; ndim];
        for i in (0..ndim.saturating_sub(1)).rev() {
            st[i] = st[i + 1] * shape[i + 1].max(1);
        }
        st
    };
    let suboffsets = if !buf.suboffsets.is_null() && ndim > 0 {
        unsafe { std::slice::from_raw_parts(buf.suboffsets, ndim) }.to_vec()
    } else {
        Vec::new()
    };
    let bytes_copy = if pyc_rt::hooks::buffer_copy_wanted() && !buf.buf.is_null() && len > 0 {
        if suboffsets.is_empty() && is_c_contiguous(&shape, &strides, itemsize) {
            unsafe { std::slice::from_raw_parts(buf.buf.cast::<u8>(), len) }.to_vec()
        } else {
            unsafe {
                linearize_nd_bytes(
                    buf.buf.cast::<u8>(),
                    itemsize,
                    &shape,
                    &strides,
                    &suboffsets,
                )
            }
        }
    } else {
        Vec::new()
    };
    let raw_ptr = buf.buf as usize;
    let readonly = buf.readonly != 0;
    unsafe { (api.release_buffer)(&mut buf) };

    Some(PyBufferView {
        ptr: raw_ptr,
        len,
        itemsize,
        ndim,
        format,
        shape,
        strides,
        suboffsets,
        readonly,
        bytes_copy,
    })
}

pub(super) fn format_itemsize(fmt_code: &str) -> Option<usize> {
    let code = fmt_code.trim_start_matches(['@', '=', '<', '>', '!']);
    match code {
        "b" | "B" | "c" | "?" => Some(1),
        "h" | "H" => Some(2),
        "i" | "I" | "f" => Some(4),
        "l" | "L" | "q" | "Q" | "d" | "n" | "N" => Some(8),
        _ => None,
    }
}

pub(super) fn unpack_element(fmt_code: &str, slice: &[u8]) -> PyVal {
    let code = fmt_code.trim_start_matches(['@', '=', '<', '>', '!']);
    match code {
        "?" => PyVal::from_bool(slice.first().copied().unwrap_or(0) != 0),
        "b" => pyc_rt::heap::make_int(i64::from(slice.first().copied().unwrap_or(0) as i8)),
        "B" => pyc_rt::heap::make_int(i64::from(slice.first().copied().unwrap_or(0))),
        "c" => pyc_rt::heap::alloc(PycObj::Bytes(slice.get(..1).unwrap_or(&[]).to_vec())),
        "h" => {
            let a: [u8; 2] = slice
                .get(..2)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 2]);
            pyc_rt::heap::make_int(i64::from(i16::from_ne_bytes(a)))
        }
        "H" => {
            let a: [u8; 2] = slice
                .get(..2)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 2]);
            pyc_rt::heap::make_int(i64::from(u16::from_ne_bytes(a)))
        }
        "i" => {
            let a: [u8; 4] = slice
                .get(..4)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 4]);
            pyc_rt::heap::make_int(i64::from(i32::from_ne_bytes(a)))
        }
        "I" => {
            let a: [u8; 4] = slice
                .get(..4)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 4]);
            pyc_rt::heap::make_int(i64::from(u32::from_ne_bytes(a)))
        }
        "l" | "q" | "n" => {
            let a: [u8; 8] = slice
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 8]);
            pyc_rt::heap::make_int(i64::from_ne_bytes(a))
        }
        "L" | "Q" | "N" => {
            let a: [u8; 8] = slice
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 8]);
            pyc_rt::heap::make_int(u64::from_ne_bytes(a) as i64)
        }
        "f" => {
            let a: [u8; 4] = slice
                .get(..4)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 4]);
            PyVal::from_float(f64::from(f32::from_ne_bytes(a)))
        }
        "d" => {
            let a: [u8; 8] = slice
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 8]);
            PyVal::from_float(f64::from_ne_bytes(a))
        }
        _ => pyc_rt::heap::make_int(i64::from(slice.first().copied().unwrap_or(0))),
    }
}

pub(super) fn pack_element(fmt_code: &str, val: PyVal, dst: &mut [u8]) -> Result<(), &'static str> {
    let code = fmt_code.trim_start_matches(['@', '=', '<', '>', '!']);
    match code {
        "d" if dst.len() == 8 => {
            let f = pyc_rt::heap::as_f64(val).ok_or("expected float")?;
            dst.copy_from_slice(&f.to_ne_bytes());
        }
        "f" if dst.len() == 4 => {
            let f = pyc_rt::heap::as_f64(val).ok_or("expected float")?;
            dst.copy_from_slice(&(f as f32).to_ne_bytes());
        }
        "q" | "l" | "n" if dst.len() == 8 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&i.to_ne_bytes());
        }
        "Q" | "L" | "N" if dst.len() == 8 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as u64).to_ne_bytes());
        }
        "i" if dst.len() == 4 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as i32).to_ne_bytes());
        }
        "I" if dst.len() == 4 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as u32).to_ne_bytes());
        }
        "h" if dst.len() == 2 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as i16).to_ne_bytes());
        }
        "H" if dst.len() == 2 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst.copy_from_slice(&(i as u16).to_ne_bytes());
        }
        "b" if dst.len() == 1 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst[0] = (i as i8) as u8;
        }
        "B" if dst.len() == 1 => {
            let i = pyc_rt::heap::as_i64(val).ok_or("expected int")?;
            dst[0] = i as u8;
        }
        _ => return Err("unsupported memoryview format for assignment"),
    }
    Ok(())
}

pub(super) fn read_view_bytes(v: &PyBufferView) -> Vec<u8> {
    if v.ptr != 0 {
        if v.suboffsets.is_empty() && is_c_contiguous(&v.shape, &v.strides, v.itemsize) {
            unsafe { std::slice::from_raw_parts(v.ptr as *const u8, v.len) }.to_vec()
        } else {
            unsafe {
                linearize_nd_bytes(
                    v.ptr as *const u8,
                    v.itemsize,
                    &v.shape,
                    &v.strides,
                    &v.suboffsets,
                )
            }
        }
    } else {
        v.bytes_copy.clone()
    }
}

pub(super) fn build_nd_tolist(v: &PyBufferView) -> PyVal {
    let linear = read_view_bytes(v);
    if v.ndim == 0 || v.shape.is_empty() {
        return unpack_element(&v.format, &linear[..v.itemsize.min(linear.len())]);
    }
    fn build_rec(
        dim: usize,
        shape: &[isize],
        fmt: &str,
        itemsize: usize,
        linear: &[u8],
        cursor: &mut usize,
    ) -> PyVal {
        let count = shape[dim].max(0) as usize;
        let mut out = Vec::with_capacity(count);
        if dim + 1 == shape.len() {
            for _ in 0..count {
                let off = *cursor;
                *cursor += itemsize;
                let sl = linear.get(off..off + itemsize).unwrap_or(&[]);
                out.push(unpack_element(fmt, sl));
            }
        } else {
            for _ in 0..count {
                out.push(build_rec(dim + 1, shape, fmt, itemsize, linear, cursor));
            }
        }
        pyc_rt::heap::make_list(out)
    }
    let mut cursor = 0usize;
    build_rec(0, &v.shape, &v.format, v.itemsize, &linear, &mut cursor)
}

pub(super) fn make_memoryview_from_view(view: PyBufferView, owner: Option<PyVal>) -> PyVal {
    if let Some(ow) = owner {
        inc_ref(ow);
    }
    struct OwnerGuard(Option<PyVal>);
    impl Drop for OwnerGuard {
        fn drop(&mut self) {
            if let Some(v) = self.0.take() {
                dec_ref(v);
            }
        }
    }
    let owner_arc = Arc::new(OwnerGuard(owner));
    let view_arc = Arc::new(view);
    let released = Arc::new(Mutex::new(false));

    let v1 = Arc::clone(&view_arc);
    let r1 = Arc::clone(&released);
    let tobytes_fn = make_fn("tobytes", move |_, _| {
        if r1.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        pyc_rt::heap::alloc(PycObj::Bytes(read_view_bytes(&v1)))
    });

    let v_hex = Arc::clone(&view_arc);
    let r_hex = Arc::clone(&released);
    let hex_fn = make_fn("hex", move |_, _| {
        if r_hex.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let bs = read_view_bytes(&v_hex);
        let mut s = String::with_capacity(bs.len() * 2);
        for &b in &bs {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        pyc_rt::heap::make_str(s)
    });

    let v2 = Arc::clone(&view_arc);
    let r2 = Arc::clone(&released);
    let tolist_fn = make_fn("tolist", move |_, _| {
        if r2.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        build_nd_tolist(&v2)
    });

    let v3 = Arc::clone(&view_arc);
    let len_fn = make_fn("__len__", move |_, _| {
        let n = v3.shape.first().copied().unwrap_or(0) as i64;
        pyc_rt::heap::make_int(n)
    });

    let v4 = Arc::clone(&view_arc);
    let r4 = Arc::clone(&released);
    let ow4 = Arc::clone(&owner_arc);
    let getitem_fn = make_fn("__getitem__", move |ga, _| {
        if r4.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        let Some(&key) = ga.first() else {
            return pyc_rt::heap::raise_msg("TypeError", "missing index");
        };
        // 1. Tuple index for N-D memoryview: `mv[i, j]`
        let tuple_coords: Option<Vec<i64>> = key.as_obj().and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PycObj::Tuple(elts) => elts
                    .iter()
                    .map(|&e| pyc_rt::heap::as_i64(e))
                    .collect::<Option<Vec<i64>>>(),
                _ => None,
            })
            .flatten()
        });
        if let Some(raw_coords) = tuple_coords {
            if raw_coords.len() != v4.ndim {
                return pyc_rt::heap::raise_msg("IndexError", "invalid number of indices");
            }
            let mut coords = Vec::with_capacity(v4.ndim);
            for (d, mut idx) in raw_coords.into_iter().enumerate() {
                let dim = v4.shape[d] as i64;
                if idx < 0 {
                    idx += dim;
                }
                if idx < 0 || idx >= dim {
                    return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
                }
                coords.push(idx as isize);
            }
            if v4.ptr != 0 {
                let p = unsafe {
                    nd_elem_ptr(v4.ptr as *const u8, &coords, &v4.strides, &v4.suboffsets)
                };
                let sl = unsafe { std::slice::from_raw_parts(p, v4.itemsize) };
                return unpack_element(&v4.format, sl);
            }
            // Linear fallback for owned byte copy.
            let mut flat = 0usize;
            for (d, &c) in coords.iter().enumerate() {
                flat = flat * (v4.shape[d].max(1) as usize) + (c as usize);
            }
            let off = flat * v4.itemsize;
            return unpack_element(
                &v4.format,
                v4.bytes_copy.get(off..off + v4.itemsize).unwrap_or(&[]),
            );
        }

        // 2. Slice index on memoryview: `mv[start:stop:step]`
        let slice_opt: Option<(Option<i64>, Option<i64>, Option<i64>)> =
            key.as_obj().and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PycObj::Slice { start, stop, step } => Some((*start, *stop, *step)),
                    _ => None,
                })
                .flatten()
            });
        if let Some((st_v, sp_v, step_v)) = slice_opt {
            if v4.ndim == 0 {
                return pyc_rt::heap::raise_msg("TypeError", "cannot slice 0-d memoryview");
            }
            let dim0 = v4.shape[0] as i64;
            let step = step_v.unwrap_or(1);
            if step == 0 {
                return pyc_rt::heap::raise_msg("ValueError", "slice step cannot be zero");
            }
            let (def_start, def_stop) = if step > 0 { (0, dim0) } else { (dim0 - 1, -1) };
            let mut start = st_v.unwrap_or(def_start);
            let mut stop = sp_v.unwrap_or(def_stop);
            if start < 0 {
                start += dim0;
            }
            if sp_v.is_some() && stop < 0 {
                stop += dim0;
            }
            if step > 0 {
                start = start.clamp(0, dim0);
                stop = stop.clamp(0, dim0);
            } else {
                start = start.clamp(-1, dim0 - 1);
                stop = stop.clamp(-1, dim0 - 1);
            }
            let new_len0 = if (step > 0 && start >= stop) || (step < 0 && start <= stop) {
                0isize
            } else if step > 0 {
                ((stop - start + step - 1) / step) as isize
            } else {
                ((start - stop - step - 1) / (-step)) as isize
            };
            let mut new_shape = v4.shape.clone();
            new_shape[0] = new_len0;
            let mut new_strides = v4.strides.clone();
            new_strides[0] = v4.strides[0] * (step as isize);
            let elem_per_row: usize = new_shape[1..].iter().map(|&d| d.max(0) as usize).product();
            let new_nbytes = (new_len0.max(0) as usize) * elem_per_row * v4.itemsize;
            let new_ptr = if v4.ptr != 0 && new_len0 > 0 {
                unsafe { (v4.ptr as *const u8).offset((start as isize) * v4.strides[0]) as usize }
            } else {
                0
            };
            let bytes_copy = if new_ptr != 0 {
                unsafe {
                    linearize_nd_bytes(
                        new_ptr as *const u8,
                        v4.itemsize,
                        &new_shape,
                        &new_strides,
                        &v4.suboffsets,
                    )
                }
            } else {
                let mut cp = Vec::new();
                let mut cur = start;
                let row_bytes = elem_per_row * v4.itemsize;
                while (step > 0 && cur < stop) || (step < 0 && cur > stop) {
                    let off = (cur as usize) * row_bytes;
                    if let Some(sl) = v4.bytes_copy.get(off..off + row_bytes) {
                        cp.extend_from_slice(sl);
                    }
                    cur += step;
                }
                cp
            };
            return make_memoryview_from_view(
                PyBufferView {
                    ptr: new_ptr,
                    len: new_nbytes,
                    itemsize: v4.itemsize,
                    ndim: v4.ndim,
                    format: v4.format.clone(),
                    shape: new_shape,
                    strides: new_strides,
                    suboffsets: v4.suboffsets.clone(),
                    readonly: v4.readonly,
                    bytes_copy,
                },
                ow4.0,
            );
        }

        // 3. Single integer index: 1D scalar or sub-dimension.
        let Some(mut idx) = pyc_rt::heap::as_i64(key) else {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview indices must be integers or tuples",
            );
        };
        if v4.ndim == 0 {
            return pyc_rt::heap::raise_msg("TypeError", "invalid indexing of 0-dim memory");
        }
        let dim0 = v4.shape[0] as i64;
        if idx < 0 {
            idx += dim0;
        }
        if idx < 0 || idx >= dim0 {
            return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
        }
        if v4.ndim == 1 {
            if v4.ptr != 0 {
                let p = unsafe {
                    nd_elem_ptr(
                        v4.ptr as *const u8,
                        &[idx as isize],
                        &v4.strides,
                        &v4.suboffsets,
                    )
                };
                let sl = unsafe { std::slice::from_raw_parts(p, v4.itemsize) };
                return unpack_element(&v4.format, sl);
            }
            let off = (idx as usize) * v4.itemsize;
            return unpack_element(
                &v4.format,
                v4.bytes_copy.get(off..off + v4.itemsize).unwrap_or(&[]),
            );
        }
        // Return (ndim - 1) sub-view
        let new_shape = v4.shape[1..].to_vec();
        let new_strides = v4.strides[1..].to_vec();
        let new_sub = if v4.suboffsets.len() > 1 {
            v4.suboffsets[1..].to_vec()
        } else {
            Vec::new()
        };
        let new_ptr = if v4.ptr != 0 {
            unsafe {
                nd_elem_ptr(
                    v4.ptr as *const u8,
                    &[idx as isize],
                    &v4.strides[..1],
                    &v4.suboffsets,
                ) as usize
            }
        } else {
            0
        };
        let new_nbytes: usize = new_shape
            .iter()
            .map(|&d| d.max(0) as usize)
            .product::<usize>()
            * v4.itemsize;
        let bytes_copy = if new_ptr != 0 {
            unsafe {
                linearize_nd_bytes(
                    new_ptr as *const u8,
                    v4.itemsize,
                    &new_shape,
                    &new_strides,
                    &new_sub,
                )
            }
        } else {
            let off = (idx as usize) * new_nbytes;
            v4.bytes_copy
                .get(off..off + new_nbytes)
                .unwrap_or(&[])
                .to_vec()
        };
        make_memoryview_from_view(
            PyBufferView {
                ptr: new_ptr,
                len: new_nbytes,
                itemsize: v4.itemsize,
                ndim: v4.ndim - 1,
                format: v4.format.clone(),
                shape: new_shape,
                strides: new_strides,
                suboffsets: new_sub,
                readonly: v4.readonly,
                bytes_copy,
            },
            ow4.0,
        )
    });

    let v5 = Arc::clone(&view_arc);
    let r5 = Arc::clone(&released);
    let setitem_fn = make_fn("__setitem__", move |sa, _| {
        if r5.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        if v5.readonly || v5.ptr == 0 {
            return with_rt_mut(|rt| rt.raise_msg("TypeError", "cannot modify read-only memory"));
        }
        if sa.len() < 2 {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview assignment requires key and value",
            );
        }
        let coords: Vec<isize> = if let Some(t) = sa[0].as_obj().and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PycObj::Tuple(elts) => elts
                    .iter()
                    .map(|&e| pyc_rt::heap::as_i64(e))
                    .collect::<Option<Vec<i64>>>(),
                _ => None,
            })
            .flatten()
        }) {
            if t.len() != v5.ndim {
                return pyc_rt::heap::raise_msg("IndexError", "invalid number of indices");
            }
            let mut out = Vec::with_capacity(v5.ndim);
            for (d, mut idx) in t.into_iter().enumerate() {
                let dim = v5.shape[d] as i64;
                if idx < 0 {
                    idx += dim;
                }
                if idx < 0 || idx >= dim {
                    return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
                }
                out.push(idx as isize);
            }
            out
        } else if let Some(mut idx) = pyc_rt::heap::as_i64(sa[0]) {
            if v5.ndim != 1 {
                return pyc_rt::heap::raise_msg(
                    "TypeError",
                    "expected tuple index for multi-dimensional memoryview",
                );
            }
            let dim0 = v5.shape[0] as i64;
            if idx < 0 {
                idx += dim0;
            }
            if idx < 0 || idx >= dim0 {
                return pyc_rt::heap::raise_msg("IndexError", "index out of bounds");
            }
            vec![idx as isize]
        } else {
            return pyc_rt::heap::raise_msg("TypeError", "memoryview indices must be integers");
        };

        let p = unsafe {
            nd_elem_ptr(v5.ptr as *const u8, &coords, &v5.strides, &v5.suboffsets) as *mut u8
        };
        let dst = unsafe { std::slice::from_raw_parts_mut(p, v5.itemsize) };
        if let Err(msg) = pack_element(&v5.format, sa[1], dst) {
            return pyc_rt::heap::raise_msg("TypeError", msg);
        }
        PyVal::NONE
    });

    let v_cast = Arc::clone(&view_arc);
    let ow_cast = Arc::clone(&owner_arc);
    let cast_fn = make_fn("cast", move |args, kw| {
        let new_fmt = args
            .first()
            .map_or_else(|| "B".to_owned(), |&v| fmt::py_str(v));
        let Some(new_itemsize) = format_itemsize(&new_fmt) else {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                format!("memoryview: destination format '{new_fmt}' unsupported"),
            );
        };
        if !is_c_contiguous(&v_cast.shape, &v_cast.strides, v_cast.itemsize) {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview: casts are restricted to C-contiguous views",
            );
        }
        if !v_cast.len.is_multiple_of(new_itemsize) {
            return pyc_rt::heap::raise_msg(
                "TypeError",
                "memoryview: length is not a multiple of itemsize",
            );
        }
        let shape_arg = args
            .get(1)
            .copied()
            .or_else(|| kw.iter().find(|(k, _)| k == "shape").map(|(_, v)| *v));
        let new_shape: Vec<isize> = if let Some(sv) = shape_arg {
            let dims: Vec<isize> = ops::collect_iterable(sv)
                .into_iter()
                .map(|x| pyc_rt::heap::as_i64(x).unwrap_or(0) as isize)
                .collect();
            let prod: usize = dims.iter().map(|&d| d.max(0) as usize).product();
            if prod * new_itemsize != v_cast.len {
                return pyc_rt::heap::raise_msg(
                    "TypeError",
                    "memoryview: product(shape) * itemsize != buffer size",
                );
            }
            dims
        } else {
            vec![(v_cast.len / new_itemsize) as isize]
        };
        let mut new_strides = vec![new_itemsize as isize; new_shape.len()];
        for i in (0..new_shape.len().saturating_sub(1)).rev() {
            new_strides[i] = new_strides[i + 1] * new_shape[i + 1].max(1);
        }
        let bytes_copy = if v_cast.ptr != 0 {
            Vec::new()
        } else {
            read_view_bytes(&v_cast)
        };
        make_memoryview_from_view(
            PyBufferView {
                ptr: v_cast.ptr,
                len: v_cast.len,
                itemsize: new_itemsize,
                ndim: new_shape.len(),
                format: new_fmt,
                shape: new_shape,
                strides: new_strides,
                suboffsets: Vec::new(),
                readonly: v_cast.readonly,
                bytes_copy,
            },
            ow_cast.0,
        )
    });

    let r_rel = Arc::clone(&released);
    let release_fn = make_fn("release", move |_, _| {
        if let Ok(mut g) = r_rel.lock() {
            *g = true;
        }
        PyVal::NONE
    });
    let r_exit = Arc::clone(&released);
    let exit_fn = make_fn("__exit__", move |_, _| {
        if let Ok(mut g) = r_exit.lock() {
            *g = true;
        }
        PyVal::FALSE
    });

    let shape_tup = with_rt_mut(|rt| {
        let xs: Vec<PyVal> = view_arc
            .shape
            .iter()
            .map(|&s| rt.make_int(s as i64))
            .collect();
        rt.alloc(PycObj::Tuple(xs))
    });
    let strides_tup = with_rt_mut(|rt| {
        let xs: Vec<PyVal> = view_arc
            .strides
            .iter()
            .map(|&s| rt.make_int(s as i64))
            .collect();
        rt.alloc(PycObj::Tuple(xs))
    });
    let suboffsets_tup = with_rt_mut(|rt| {
        let xs: Vec<PyVal> = view_arc
            .suboffsets
            .iter()
            .map(|&s| rt.make_int(s as i64))
            .collect();
        rt.alloc(PycObj::Tuple(xs))
    });
    let c_contig = view_arc.suboffsets.is_empty()
        && is_c_contiguous(&view_arc.shape, &view_arc.strides, view_arc.itemsize);
    let f_contig = view_arc.suboffsets.is_empty()
        && is_f_contiguous(&view_arc.shape, &view_arc.strides, view_arc.itemsize);
    let fmt_s = pyc_rt::heap::make_str(view_arc.format.clone());
    let itemsize_v = pyc_rt::heap::make_int(view_arc.itemsize as i64);
    let nbytes_v = pyc_rt::heap::make_int(view_arc.len as i64);
    let ndim_v = pyc_rt::heap::make_int(view_arc.ndim as i64);
    let ro_v = PyVal::from_bool(view_arc.readonly);

    let v_dl = Arc::clone(&view_arc);
    let r_dl = Arc::clone(&released);
    let ow_dl = Arc::clone(&owner_arc);
    let dlpack_fn = make_fn("__dlpack__", move |_, _| {
        if r_dl.lock().ok().is_some_and(|g| *g) {
            return pyc_rt::heap::raise_msg(
                "ValueError",
                "operation forbidden on released memoryview object",
            );
        }
        if v_dl.ptr == 0 || !v_dl.suboffsets.is_empty() || v_dl.itemsize == 0 {
            return pyc_rt::heap::raise_msg(
                "BufferError",
                "memoryview.__dlpack__ requires a direct contiguous or strided CPU pointer",
            );
        }
        let Some(dtype) = pyc_rt::dlpack::NdDtype::from_format(&v_dl.format, v_dl.itemsize) else {
            return pyc_rt::heap::raise_msg(
                "BufferError",
                format!("unsupported DLPack format {:?}", v_dl.format),
            );
        };
        let itemsize = v_dl.itemsize as isize;
        let strides_elems: Option<Vec<isize>> = v_dl
            .strides
            .iter()
            .map(|&s| (s % itemsize == 0).then_some(s / itemsize))
            .collect();
        let Some(strides_elems) = strides_elems else {
            return pyc_rt::heap::raise_msg(
                "BufferError",
                "memoryview strides are not multiples of itemsize",
            );
        };
        let nd_view = pyc_rt::dlpack::NdBufferView {
            ptr: v_dl.ptr,
            dtype,
            shape: v_dl.shape.iter().map(|&d| d.max(0) as usize).collect(),
            strides_elems,
            readonly: v_dl.readonly,
            _dlpack_guard: None,
            _owned_backing: None,
        };
        pyc_rt::dlpack::export_nd_view_as_dlpack(&nd_view, ow_dl.0)
    });

    let dlpack_dev_fn = make_fn("__dlpack_device__", move |_, _| {
        with_rt_mut(|rt| {
            let d = rt.make_int(i64::from(pyc_rt::dlpack::K_DL_CPU));
            let id = rt.make_int(0);
            rt.alloc(PycObj::Tuple(vec![d, id]))
        })
    });

    let self_holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sh_enter = Arc::clone(&self_holder);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sh_enter.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let mv_obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "memoryview".to_owned(),
            attrs: vec![
                ("format".to_owned(), fmt_s),
                ("itemsize".to_owned(), itemsize_v),
                ("nbytes".to_owned(), nbytes_v),
                ("ndim".to_owned(), ndim_v),
                ("shape".to_owned(), shape_tup),
                ("strides".to_owned(), strides_tup),
                ("suboffsets".to_owned(), suboffsets_tup),
                ("readonly".to_owned(), ro_v),
                ("c_contiguous".to_owned(), PyVal::from_bool(c_contig)),
                ("f_contiguous".to_owned(), PyVal::from_bool(f_contig)),
                (
                    "contiguous".to_owned(),
                    PyVal::from_bool(c_contig || f_contig),
                ),
                ("tobytes".to_owned(), tobytes_fn),
                ("hex".to_owned(), hex_fn),
                ("tolist".to_owned(), tolist_fn),
                ("cast".to_owned(), cast_fn),
                ("release".to_owned(), release_fn),
                ("__dlpack__".to_owned(), dlpack_fn),
                ("__dlpack_device__".to_owned(), dlpack_dev_fn),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
                ("__len__".to_owned(), len_fn),
                ("__getitem__".to_owned(), getitem_fn),
                ("__setitem__".to_owned(), setitem_fn),
            ],
            payload: NativePayload(view_arc),
        })
    });
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(mv_obj);
    }
    mv_obj
}

pub(super) fn memoryview_ctor(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    let Some(&obj) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "memoryview() missing argument 'obj'");
    };
    let Some(view) = acquire_buffer_view(obj) else {
        return with_rt_mut(|rt| {
            rt.raise_msg("TypeError", "memoryview: a bytes-like object is required")
        });
    };
    make_memoryview_from_view(view, Some(obj))
}
