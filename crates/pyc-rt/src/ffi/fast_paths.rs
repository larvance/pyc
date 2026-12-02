//! C-ABI IC/PIC, pinned buffer, fused array, PGO, and native-stub FFI exports.

#[allow(unused_imports)]
use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_pgo_record_branch(
    fn_ptr: *const u8,
    fn_len: usize,
    site_id: u32,
    taken: u8,
) {
    let fn_name = unsafe { read_str(fn_ptr, fn_len) };
    crate::pgo::record_branch(fn_name, site_id, taken != 0);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_pgo_record_call(
    fn_ptr: *const u8,
    fn_len: usize,
    site_id: u32,
    callee_bits: u64,
) {
    let fn_name = unsafe { read_str(fn_ptr, fn_len) };
    crate::pgo::record_call(fn_name, site_id, PyVal::from_bits(callee_bits));
}

// =========================================================================
// Phase 16: Zero-Copy Buffer Expression Fusion Kernels
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_buf_alloc_f64(len: i64) -> u64 {
    crate::buffer_ops::buf_alloc_f64(len).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_buf_alloc_i64(len: i64) -> u64 {
    crate::buffer_ops::buf_alloc_i64(len).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_fused_dot_f64(a: u64, b: u64) -> u64 {
    crate::buffer_ops::fused_dot_f64(PyVal::from_bits(a), PyVal::from_bits(b)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_fused_buf_eval(
    op_tag: u8,
    a: u64,
    b: u64,
    c: u64,
    s0: f64,
    s1: f64,
    s2: f64,
    bias: f64,
) -> u64 {
    crate::buffer_ops::fused_buf_eval(
        op_tag,
        PyVal::from_bits(a),
        PyVal::from_bits(b),
        PyVal::from_bits(c),
        s0,
        s1,
        s2,
        bias,
    )
    .to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_fused_buf_reduce(op_tag: u8, a: u64, b: u64) -> u64 {
    crate::buffer_ops::fused_buf_reduce(op_tag, PyVal::from_bits(a), PyVal::from_bits(b)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_fused_buf_where(
    cmp_tag: u8,
    a: u64,
    b: u64,
    x: u64,
    y: u64,
    thresh: f64,
    limit: i64,
) -> u64 {
    crate::buffer_ops::fused_buf_where(
        cmp_tag,
        PyVal::from_bits(a),
        PyVal::from_bits(b),
        PyVal::from_bits(x),
        PyVal::from_bits(y),
        thresh,
        limit,
    )
    .to_bits()
}

// =========================================================================
// Phase 17: `IrOp::CallNative` support (`pyc-bindgen` zero-`PyObject` FFI)
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_native_resolve(
    lib_ptr: *const u8,
    lib_len: usize,
    sym_ptr: *const u8,
    sym_len: usize,
) -> u64 {
    let lib = unsafe { read_str(lib_ptr, lib_len) };
    let sym = unsafe { read_str(sym_ptr, sym_len) };
    crate::native_ffi::native_resolve(lib, sym)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_native_arg_i64(v: u64) -> i64 {
    crate::native_ffi::native_arg_i64(PyVal::from_bits(v))
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_native_arg_f64(v: u64) -> f64 {
    crate::native_ffi::native_arg_f64(PyVal::from_bits(v))
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_native_arg_ptr(v: u64, code: i32) -> u64 {
    crate::native_ffi::native_arg_ptr(PyVal::from_bits(v), code)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_native_ret_cstr(ptr: u64) -> u64 {
    crate::native_ffi::native_ret_cstr(ptr).to_bits()
}

// =========================================================================
// Phase 29: 4-Way PIC Method Dispatch, Libm & Builtin Intrinsics
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_call_method_ic(
    obj: u64,
    name_ptr: *const u8,
    name_len: usize,
    args_ptr: *const u64,
    argc: u32,
    ic_slot: u32,
) -> u64 {
    let name = unsafe { read_str(name_ptr, name_len) };
    let n = argc as usize;
    if n == 0 || args_ptr.is_null() {
        return crate::ic::call_method_ic(PyVal::from_bits(obj), name, &[], ic_slot).to_bits();
    }
    let slice = unsafe { std::slice::from_raw_parts(args_ptr, n) };
    if n <= 8 {
        let mut stack = [PyVal::NONE; 8];
        for (dst, &bits) in stack.iter_mut().zip(slice) {
            *dst = PyVal::from_bits(bits);
        }
        return crate::ic::call_method_ic(PyVal::from_bits(obj), name, &stack[..n], ic_slot)
            .to_bits();
    }
    let args: Vec<PyVal> = slice.iter().copied().map(PyVal::from_bits).collect();
    crate::ic::call_method_ic(PyVal::from_bits(obj), name, &args, ic_slot).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_libm_sin(x: f64) -> f64 {
    x.sin()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_libm_cos(x: f64) -> f64 {
    x.cos()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_libm_tan(x: f64) -> f64 {
    x.tan()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_libm_exp(x: f64) -> f64 {
    x.exp()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_libm_log(x: f64) -> f64 {
    x.ln()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_libm_hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_libm_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_libm_fma(x: f64, y: f64, z: f64) -> f64 {
    x.mul_add(y, z)
}

/// Fast O(1) `len(obj)` for built-in containers; returns `-1` if slow Python `len()` is needed
/// (custom `__len__`, unsized object -> `TypeError`, or negative `__len__` -> `ValueError`).
#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_fast_len(obj: u64) -> i64 {
    let Some(id) = PyVal::from_bits(obj).as_obj() else {
        return -1;
    };
    let view_dict = crate::arena::with_obj(id, |o| match o {
        crate::heap::PyObject::List(xs) => Ok(xs.len() as i64),
        crate::heap::PyObject::Tuple(xs) => Ok(xs.len() as i64),
        crate::heap::PyObject::Str(s) => Ok(s.char_len() as i64),
        crate::heap::PyObject::Bytes(b) => Ok(b.len() as i64),
        crate::heap::PyObject::Dict(d) => Ok(d.len() as i64),
        crate::heap::PyObject::Set(s) => Ok(s.len() as i64),
        crate::heap::PyObject::Range { start, stop, step } => {
            Ok(ops::range_len(*start, *stop, *step))
        }
        crate::heap::PyObject::DictView { dict_id, .. } => Err(Some(*dict_id)),
        _ => Err(None),
    });
    match view_dict {
        Some(Ok(n)) => n,
        Some(Err(Some(did))) => crate::arena::with_obj(did, |o| match o {
            crate::heap::PyObject::Dict(d) => d.len() as i64,
            _ => -1,
        })
        .unwrap_or(-1),
        _ => -1,
    }
}

/// Fast O(1) `ord(s)` for single-codepoint `str` or 1-byte `bytes`; returns `-1` on fallback/error.
#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_fast_ord(obj: u64) -> i64 {
    let Some(id) = PyVal::from_bits(obj).as_obj() else {
        return -1;
    };
    crate::arena::with_obj(id, |o| match o {
        crate::heap::PyObject::Str(s) if s.char_len() == 1 => {
            s.codepoint_at(0).map_or(-1, i64::from)
        }
        crate::heap::PyObject::Bytes(b) if b.len() == 1 => i64::from(b[0]),
        _ => -1,
    })
    .unwrap_or(-1)
}

/// Fast O(1) `chr(n)` returning immortal single-ASCII string for `0..128` or UTF-8 scalar string;
/// returns `STOP_ITER` on surrogates / out-of-range so caller falls back to full `chr()`.
#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_fast_chr(cp: i64) -> u64 {
    if (0..128).contains(&cp) {
        return crate::heap::ascii_char_val(cp as u8).to_bits();
    }
    if (0..=0x10_FFFF).contains(&cp)
        && let Some(ch) = char::from_u32(cp as u32)
    {
        return crate::heap::make_str(ch.to_string()).to_bits();
    }
    PyVal::STOP_ITER.to_bits()
}

/// Fast `isinstance(obj, BuiltinType)` for `tag`:
/// `0=int, 1=float, 2=bool, 3=str, 4=list, 5=dict, 6=tuple, 7=bytes`.
/// Returns `1` (True), `0` (False), or `-1` when `obj` is a user class instance requiring MRO check.
#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_isinstance_builtin(obj: u64, tag: u8) -> i64 {
    let v = PyVal::from_bits(obj);
    if v.as_bool().is_some() {
        return i64::from(matches!(tag, 0 | 2));
    }
    if v.as_inline_int().is_some() {
        return i64::from(tag == 0);
    }
    if v.as_float().is_some() {
        return i64::from(tag == 1);
    }
    if v.is_none() {
        return 0;
    }
    let Some(id) = v.as_obj() else {
        return 0;
    };
    crate::arena::with_obj_fast(id, |o| match o {
        crate::heap::PyObject::BigInt(_) => i64::from(tag == 0),
        crate::heap::PyObject::Str(_) => i64::from(tag == 3),
        crate::heap::PyObject::List(_) => i64::from(tag == 4),
        crate::heap::PyObject::Dict(_) => i64::from(tag == 5),
        crate::heap::PyObject::Tuple(_) => i64::from(tag == 6),
        crate::heap::PyObject::Bytes(_) => i64::from(tag == 7),
        crate::heap::PyObject::Instance(_) => -1,
        _ => 0,
    })
    .unwrap_or(0)
}

/// Fast-path `obj.append(item)` for plain `PyObject::List`; returns `1` on hit, `0` on non-list.
#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_try_list_append(obj: u64, item: u64) -> u8 {
    let Some(id) = PyVal::from_bits(obj).as_obj() else {
        return 0;
    };
    let is_list = crate::arena::with_obj_fast(id, |o| matches!(o, crate::heap::PyObject::List(_)))
        .unwrap_or(false);
    if !is_list {
        return 0;
    }
    crate::heap::list_push(id, PyVal::from_bits(item));
    1
}

/// Phase 29 compiled 4-way PIC probe: returns cached compiled method `func_id` (`>= 0`) or `-1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_pic_method_func_id(
    obj: u64,
    name_ptr: *const u8,
    name_len: usize,
    ic_slot: u32,
) -> i64 {
    let name = unsafe { read_str(name_ptr, name_len) };
    crate::ic::pic_method_func_id(PyVal::from_bits(obj), name, ic_slot)
}

/// Phase 29 fused 4-way PIC probe + up to 4 preloaded instance/class attributes in one lock hold.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_pic_method_attrs(
    obj: u64,
    name_ptr: *const u8,
    name_len: usize,
    ic_slot: u32,
    spec_ptr: *const u8,
    spec_len: usize,
    out_ptr: *mut u64,
) -> i64 {
    if !out_ptr.is_null() {
        let out_arr = unsafe { &mut *out_ptr.cast::<[PyVal; crate::ic::MAX_PRELOAD_ATTRS]>() };
        let fast = crate::ic::try_pic_method_attrs_fast(
            PyVal::from_bits(obj),
            name_ptr as usize,
            name_len,
            ic_slot,
            spec_ptr as usize,
            spec_len,
            out_arr,
        );
        if fast != -2 {
            return fast;
        }
    }
    unsafe {
        pyc_rt_pic_method_attrs_slow_ffi(
            obj, name_ptr, name_len, ic_slot, spec_ptr, spec_len, out_ptr,
        )
    }
}

#[cold]
#[inline(never)]
pub(super) unsafe fn pyc_rt_pic_method_attrs_slow_ffi(
    obj: u64,
    name_ptr: *const u8,
    name_len: usize,
    ic_slot: u32,
    spec_ptr: *const u8,
    spec_len: usize,
    out_ptr: *mut u64,
) -> i64 {
    let name = unsafe { read_str(name_ptr, name_len) };
    let spec = unsafe { read_str(spec_ptr, spec_len) };
    let mut dummy = [PyVal::NONE; crate::ic::MAX_PRELOAD_ATTRS];
    let out_arr = if !out_ptr.is_null() {
        unsafe { &mut *out_ptr.cast::<[PyVal; crate::ic::MAX_PRELOAD_ATTRS]>() }
    } else {
        &mut dummy
    };
    crate::ic::pic_method_attrs_slow_pub(PyVal::from_bits(obj), name, ic_slot, spec, out_arr)
}

/// Phase 29 single-lock indexed step for exact built-in `list` iteration (`for x in list:`).
/// Returns `PyVal::STOP_ITER` when `idx >= len` or non-list; otherwise returns `list[idx]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_list_iter_next(list_val: u64, idx: i64) -> u64 {
    if idx < 0 {
        return PyVal::STOP_ITER.to_bits();
    }
    let Some(oid) = PyVal::from_bits(list_val).as_obj() else {
        return PyVal::STOP_ITER.to_bits();
    };
    let raw = crate::arena::with_obj_fast(oid, |o| match o {
        crate::heap::PyObject::List(ls) => ls.get_raw(idx as usize),
        _ => None,
    })
    .flatten();
    let Some(entry) = raw else {
        return PyVal::STOP_ITER.to_bits();
    };
    let val = match entry {
        Ok(v) => {
            if let Some(eid) = v.as_obj() {
                let tid = crate::heap::current_tid();
                crate::arena::inc_ref_id(eid, tid);
                if crate::heap::has_active_temp_frame() {
                    crate::heap::record_temp_alloc(eid);
                }
            }
            v
        }
        Err(big_i64) => crate::heap::make_int(big_i64),
    };
    val.to_bits()
}

/// Fast-path single-argument unshadowed `print(val)` (zero stack-buffer packing overhead).
/// Delegates directly to [`BuiltinId::Print`] so `sys.stdout` redirection and custom `__str__`
/// preserve 100% CPython semantics.
#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_print_one(val: u64) {
    let _ =
        crate::builtins::call_builtin(crate::heap::BuiltinId::Print, &[PyVal::from_bits(val)], &[]);
}

/// Fast-path positional multi-argument unshadowed `print(a, b, ...)` bypassing `LoadGlobal` + `CallDyn`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_print(args_ptr: *const u64, argc: i32) {
    let args: Vec<PyVal> = if args_ptr.is_null() || argc <= 0 {
        Vec::new()
    } else {
        let raw = unsafe { slice::from_raw_parts(args_ptr, argc as usize) };
        raw.iter().map(|&b| PyVal::from_bits(b)).collect()
    };
    let _ = crate::builtins::call_builtin(crate::heap::BuiltinId::Print, &args, &[]);
}

/// Raises a statically proven built-in exception `(exc_type, msg)` directly.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_raise_static(
    exc_ptr: *const u8,
    exc_len: usize,
    msg_ptr: *const u8,
    msg_len: usize,
) {
    let exc_type = unsafe { read_str(exc_ptr, exc_len) };
    let msg = unsafe { read_str(msg_ptr, msg_len) };
    let _ = crate::heap::raise_msg(exc_type, msg);
}
