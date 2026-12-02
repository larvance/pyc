//! C-ABI container, attribute, exception, generator, and traceback runtime exports.

#[allow(unused_imports)]
use super::*;

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_make_slice(lo: u64, hi: u64, st: u64) -> u64 {
    {
        let parse_opt = |bits: u64| -> Option<i64> {
            let v = PyVal::from_bits(bits);
            if v.is_none() {
                None
            } else {
                crate::heap::as_i64(v)
            }
        };
        let start = parse_opt(lo);
        let stop = parse_opt(hi);
        let step = parse_opt(st);
        crate::heap::alloc(PyObject::Slice { start, stop, step })
    }
    .to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_seq_len(obj: u64) -> i64 {
    ops::py_len(PyVal::from_bits(obj)).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_unpack_get(seq: u64, idx: i64) -> u64 {
    ops::py_unpack_get(PyVal::from_bits(seq), idx).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_unpack_slice(val: u64, before: i64, after: i64) -> u64 {
    ops::py_unpack_slice(PyVal::from_bits(val), before, after).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_is_sequence(val: u64) -> u8 {
    let ok = PyVal::from_bits(val).as_obj().is_some_and(|id| {
        crate::arena::with_obj(id, |o| matches!(o, PyObject::List(_) | PyObject::Tuple(_)))
            .unwrap_or(false)
    });
    u8::from(ok)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_is_mapping(val: u64) -> u8 {
    let ok = PyVal::from_bits(val).as_obj().is_some_and(|id| {
        crate::arena::with_obj(id, |o| matches!(o, PyObject::Dict(_))).unwrap_or(false)
    });
    u8::from(ok)
}

// =========================================================================
// Iteration
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_get_iter(obj: u64) -> u64 {
    ops::py_get_iter(PyVal::from_bits(obj)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_iter_next(it: u64) -> u64 {
    ops::py_iter_next(PyVal::from_bits(it)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_is_stop_iter(val: u64) -> u8 {
    u8::from(PyVal::from_bits(val).is_stop_iter())
}

// =========================================================================
// Classes & Attributes
// =========================================================================

pub(super) fn extract_bases_and_kw(
    bases_list: u64,
    kw_dict: u64,
) -> (Vec<PyVal>, Vec<(String, PyVal)>) {
    let (bases, raw_kw) = {
        let bases = PyVal::from_bits(bases_list)
            .as_obj()
            .and_then(crate::heap::list_to_vals)
            .unwrap_or_default();
        let raw_kw = PyVal::from_bits(kw_dict)
            .as_obj()
            .and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Dict(d) => Some(d.pairs_vec()),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or_default();
        (bases, raw_kw)
    };
    let kw: Vec<(String, PyVal)> = raw_kw
        .into_iter()
        .map(|(k, v)| (fmt::py_str(k), v))
        .collect();
    (bases, kw)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_prepare_class(
    name_ptr: *const u8,
    name_len: usize,
    bases_list: u64,
    kw_dict: u64,
) -> u64 {
    let name = unsafe { read_str(name_ptr, name_len) };
    let (bases, kw) = extract_bases_and_kw(bases_list, kw_dict);
    object_model::prepare_class(name, &bases, &kw).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_make_class(
    name_ptr: *const u8,
    name_len: usize,
    bases_list: u64,
    dict: u64,
    kw_dict: u64,
) -> u64 {
    let name = unsafe { read_str(name_ptr, name_len) };
    let (bases, kw) = extract_bases_and_kw(bases_list, kw_dict);
    object_model::build_class(name, &bases, PyVal::from_bits(dict), &kw).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_getattr(obj: u64, name_ptr: *const u8, name_len: usize) -> u64 {
    let name = unsafe { read_str(name_ptr, name_len) };
    ops::py_getattr(PyVal::from_bits(obj), name).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_setattr(obj: u64, name_ptr: *const u8, name_len: usize, val: u64) {
    let name = unsafe { read_str(name_ptr, name_len) };
    ops::py_setattr(PyVal::from_bits(obj), name, PyVal::from_bits(val));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_delattr(obj: u64, name_ptr: *const u8, name_len: usize) {
    let name = unsafe { read_str(name_ptr, name_len) };
    ops::py_delattr(PyVal::from_bits(obj), name);
}

// =========================================================================
// String Formatting
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_format_value(val: u64, conversion: i8, spec: u64) -> u64 {
    let spec_s = fmt::py_str(PyVal::from_bits(spec));
    let out = fmt::py_format_value(PyVal::from_bits(val), conversion, &spec_s);
    crate::heap::make_str(out).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_str_concat(ptr: *const u64, len: u32) -> u64 {
    let vals = unsafe { read_vals(ptr, len) };
    let mut out = String::new();
    for v in vals {
        out.push_str(&fmt::py_str(v));
    }
    crate::heap::make_str(out).to_bits()
}

// =========================================================================
// Exceptions
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_check_exc() -> u8 {
    u8::from(ops::has_exc())
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_get_exc() -> u64 {
    ops::get_exc().to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_clear_exc() {
    ops::clear_exc();
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_raise(has_val: u8, val: u64) {
    if has_val != 0 {
        ops::raise_val(Some(PyVal::from_bits(val)));
    } else {
        ops::raise_val(None);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_raise_from(exc: u64, cause: u64) {
    ops::raise_from(
        Some(PyVal::from_bits(exc)),
        Some(PyVal::from_bits(cause)),
        true,
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_push_handled_exc(exc: u64) {
    ops::push_handled_exc(PyVal::from_bits(exc));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_pop_handled_exc() {
    ops::pop_handled_exc();
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_exc_matches(exc: u64, ty: u64) -> u8 {
    u8::from(ops::exc_matches(
        PyVal::from_bits(exc),
        PyVal::from_bits(ty),
    ))
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_assert_fail(has_msg: u8, msg: u64) {
    let text = if has_msg != 0 {
        fmt::py_str(PyVal::from_bits(msg))
    } else {
        String::new()
    };
    {
        crate::heap::raise_msg("AssertionError", text);
    };
}

// =========================================================================
// Phase 8: Generators, Coroutines, Asyncio, ExceptionGroup (`except*`)
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_exc_group_split(exc: u64, ty: u64) -> u64 {
    coro::exc_group_split(PyVal::from_bits(exc), PyVal::from_bits(ty)).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_make_generator(
    resume_func_id: u32,
    kind: u8,
    name_ptr: *const u8,
    name_len: usize,
    num_slots: u32,
    init_args_ptr: *const u64,
    init_argc: u32,
) -> u64 {
    let name = unsafe { read_str(name_ptr, name_len) }.to_owned();
    let init_args = unsafe { read_vals(init_args_ptr, init_argc) };
    coro::make_generator(resume_func_id, kind, name, num_slots, init_args).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_gen_get_state(gen_val: u64) -> i64 {
    coro::gen_get_state(PyVal::from_bits(gen_val))
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_gen_set_state(gen_val: u64, state: i64) {
    coro::gen_set_state(PyVal::from_bits(gen_val), state);
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_gen_load_slot(gen_val: u64, idx: u32) -> u64 {
    coro::gen_load_slot(PyVal::from_bits(gen_val), idx).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_gen_store_slot(gen_val: u64, idx: u32, val: u64) {
    coro::gen_store_slot(PyVal::from_bits(gen_val), idx, PyVal::from_bits(val));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_gen_finish(gen_val: u64, ret_val: u64) -> u64 {
    coro::gen_finish(PyVal::from_bits(gen_val), PyVal::from_bits(ret_val)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_subiter_send(sub: u64, sent: u64) -> u64 {
    coro::subiter_send(PyVal::from_bits(sub), PyVal::from_bits(sent)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_last_stop_value() -> u64 {
    coro::last_stop_value().to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_get_awaitable(val: u64) -> u64 {
    coro::get_awaitable(PyVal::from_bits(val)).to_bits()
}

// =========================================================================
// Phase 12: Hardware-Overflow Deopt, Epoch Watchpoints, Tracebacks & SumAcc
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_signal_deopt() {
    crate::heap::with_thread_mut(|ts| ts.deopt_requested = true);
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_take_deopt() -> u8 {
    crate::heap::with_thread_mut(|ts| {
        let was = ts.deopt_requested;
        ts.deopt_requested = false;
        u8::from(was)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_global_fn_epoch() -> u64 {
    crate::heap::get_global_fn_epoch()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_type_epoch() -> u64 {
    crate::heap::get_type_epoch()
}

thread_local! {
    /// Direct-mapped 64-entry cache of `(ptr, len) -> TbName` for static traceback filenames and
    /// function names (zero HashMap, zero `RefCell`, zero `Arc::clone`/`Arc::drop` on hot calls!).
    static TB_NAME_CACHE: [std::cell::Cell<(usize, usize, crate::heap::TbName)>; 64] =
        const { [const { std::cell::Cell::new((0, 0, crate::heap::TbName(0))) }; 64] };
}

#[inline]
pub(super) fn intern_tb_name_fast(ptr: *const u8, len: usize) -> crate::heap::TbName {
    let addr = ptr as usize;
    let slot = ((addr >> 4) ^ len.wrapping_mul(0x9E37_79B9)) & 63;
    TB_NAME_CACHE.with(|cache| {
        let cell = &cache[slot];
        let (c_addr, c_len, c_id) = cell.get();
        if c_addr == addr && c_len == len && addr != 0 {
            return c_id;
        }
        let text = unsafe { read_str(ptr, len) };
        let id = crate::heap::intern_tb_name(text);
        if addr != 0 {
            cell.set((addr, len, id));
        }
        id
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_tb_push(
    file_ptr: *const u8,
    file_len: usize,
    func_ptr: *const u8,
    func_len: usize,
    line: u32,
    argcount: u32,
) {
    let file = intern_tb_name_fast(file_ptr, file_len);
    let func = intern_tb_name_fast(func_ptr, func_len);
    crate::frame::on_tb_push(file, func, line, argcount);
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_tb_set_line(line: u32) {
    crate::frame::on_tb_set_line(line);
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_tb_pop() {
    crate::frame::on_tb_pop_ret(PyVal::NONE);
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_tb_pop_ret(ret_val: u64) {
    crate::frame::on_tb_pop_ret(PyVal::from_bits(ret_val));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_frame_set_local(name_ptr: *const u8, name_len: usize, val: u64) {
    let name = intern_tb_name_fast(name_ptr, name_len).to_arc();
    crate::frame::frame_set_local(name, PyVal::from_bits(val));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_i64_add_bigint(a: i64, b: i64) -> u64 {
    let res = i128::from(a) + i128::from(b);
    crate::heap::alloc(PyObject::BigInt(num_bigint::BigInt::from(res))).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_i64_sub_bigint(a: i64, b: i64) -> u64 {
    let res = i128::from(a) - i128::from(b);
    crate::heap::alloc(PyObject::BigInt(num_bigint::BigInt::from(res))).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_i64_mul_bigint(a: i64, b: i64) -> u64 {
    let res = i128::from(a) * i128::from(b);
    crate::heap::alloc(PyObject::BigInt(num_bigint::BigInt::from(res))).to_bits()
}

/// Adds a single `PyVal` into an adaptive [`crate::heap::SumAcc`].
pub fn sum_acc_add_val(acc: &mut crate::heap::SumAcc, item: PyVal) {
    if let Some(n) = item.as_inline_int() {
        sum_acc_add_i64_inner(acc, n);
        return;
    }
    if let Some(b) = item.as_bool() {
        sum_acc_add_i64_inner(acc, i64::from(b));
        return;
    }
    if let Some(f) = item.as_float() {
        match acc {
            crate::heap::SumAcc::I128(s) => *acc = crate::heap::SumAcc::Float((*s as f64) + f),
            crate::heap::SumAcc::Float(s) => *s += f,
            crate::heap::SumAcc::Big(bi) => {
                let bf = num_traits::ToPrimitive::to_f64(bi).unwrap_or(f64::INFINITY);
                *acc = crate::heap::SumAcc::Float(bf + f);
            }
            crate::heap::SumAcc::Dyn(v) => {
                let next = ops::py_binop(ops::BINOP_ADD, *v, item);
                inc_ref(next);
                let old = *v;
                *v = next;
                dec_ref(old);
            }
        }
        return;
    }
    let maybe_bi = item.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::BigInt(bi) => Some(bi.clone()),
            _ => None,
        }))
        .flatten()
    });
    if let Some(bi) = maybe_bi {
        match acc {
            crate::heap::SumAcc::I128(s) => {
                *acc = crate::heap::SumAcc::Big(num_bigint::BigInt::from(*s) + bi);
            }
            crate::heap::SumAcc::Big(cur) => {
                *cur += bi;
            }
            crate::heap::SumAcc::Float(s) => {
                let bf = num_traits::ToPrimitive::to_f64(&bi).unwrap_or(f64::INFINITY);
                *s += bf;
            }
            crate::heap::SumAcc::Dyn(v) => {
                let next = ops::py_binop(ops::BINOP_ADD, *v, item);
                inc_ref(next);
                let old = *v;
                *v = next;
                dec_ref(old);
            }
        }
        return;
    }
    // General Python object fallback (`list + list`, user `__add__`, etc.)
    let cur = match std::mem::replace(acc, crate::heap::SumAcc::I128(0)) {
        crate::heap::SumAcc::Dyn(v) => v,
        other => {
            let pv = sum_acc_into_pyval(other);
            inc_ref(pv);
            pv
        }
    };
    let next = ops::py_binop(ops::BINOP_ADD, cur, item);
    inc_ref(next);
    dec_ref(cur);
    *acc = crate::heap::SumAcc::Dyn(next);
}

#[inline]
pub(super) fn sum_acc_add_i64_inner(acc: &mut crate::heap::SumAcc, n: i64) {
    match acc {
        crate::heap::SumAcc::I128(s) => {
            if let Some(next) = s.checked_add(i128::from(n)) {
                *s = next;
            } else {
                *acc = crate::heap::SumAcc::Big(
                    num_bigint::BigInt::from(*s) + num_bigint::BigInt::from(n),
                );
            }
        }
        crate::heap::SumAcc::Float(s) => *s += n as f64,
        crate::heap::SumAcc::Big(bi) => *bi += n,
        crate::heap::SumAcc::Dyn(v) => {
            let rhs = crate::heap::make_int(n);
            let next = ops::py_binop(ops::BINOP_ADD, *v, rhs);
            inc_ref(next);
            let old = *v;
            *v = next;
            dec_ref(old);
        }
    }
}

/// Converts a finished [`crate::heap::SumAcc`] into a [`PyVal`].
pub fn sum_acc_into_pyval(acc: crate::heap::SumAcc) -> PyVal {
    match acc {
        crate::heap::SumAcc::I128(s) => {
            if let Ok(n) = i64::try_from(s) {
                crate::heap::make_int(n)
            } else {
                crate::heap::alloc(PyObject::BigInt(num_bigint::BigInt::from(s)))
            }
        }
        crate::heap::SumAcc::Float(f) => PyVal::from_float(f),
        crate::heap::SumAcc::Big(bi) => {
            if let Some(n) = num_traits::ToPrimitive::to_i64(&bi)
                && let Some(v) = PyVal::try_from_inline_int(n)
            {
                return v;
            }
            crate::heap::alloc(PyObject::BigInt(bi))
        }
        crate::heap::SumAcc::Dyn(v) => v,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_sum_init() -> u64 {
    crate::heap::with_thread_mut(|ts| {
        let idx = ts.sum_accs.len() as u64;
        ts.sum_accs.push(crate::heap::SumAcc::I128(0));
        idx
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_sum_add_i64(handle: u64, val: i64) {
    crate::heap::with_thread_mut(|ts| {
        if let Some(acc) = ts.sum_accs.get_mut(handle as usize) {
            sum_acc_add_i64_inner(acc, val);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_sum_add_dyn(handle: u64, val: u64) {
    let mut acc = crate::heap::with_thread_mut(|ts| {
        ts.sum_accs
            .get_mut(handle as usize)
            .map(|a| std::mem::replace(a, crate::heap::SumAcc::I128(0)))
    });
    if let Some(ref mut a) = acc {
        sum_acc_add_val(a, PyVal::from_bits(val));
    }
    if let Some(updated) = acc {
        crate::heap::with_thread_mut(|ts| {
            if let Some(slot) = ts.sum_accs.get_mut(handle as usize) {
                *slot = updated;
            }
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_sum_finish(handle: u64) -> u64 {
    let acc = crate::heap::with_thread_mut(|ts| {
        if handle as usize + 1 == ts.sum_accs.len() {
            ts.sum_accs.pop()
        } else {
            ts.sum_accs
                .get_mut(handle as usize)
                .map(|a| std::mem::replace(a, crate::heap::SumAcc::I128(0)))
        }
    });
    match acc {
        Some(a) => sum_acc_into_pyval(a).to_bits(),
        None => crate::heap::make_int(0).to_bits(),
    }
}

// =========================================================================
// Phase 13: Monomorphic Shape-Guarded Inline Caches (`GetAttr` / `SetAttr`)
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_getattr_ic(
    obj: u64,
    name_ptr: *const u8,
    name_len: usize,
    ic_slot: u32,
) -> u64 {
    let name = unsafe { read_str(name_ptr, name_len) };
    crate::ic::getattr_ic(PyVal::from_bits(obj), name, ic_slot).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_setattr_ic(
    obj: u64,
    name_ptr: *const u8,
    name_len: usize,
    val: u64,
    ic_slot: u32,
) {
    let name = unsafe { read_str(name_ptr, name_len) };
    crate::ic::setattr_ic(PyVal::from_bits(obj), name, PyVal::from_bits(val), ic_slot);
}

// =========================================================================
// Phase 14: Adaptive Homogeneous Containers & Zero-Copy Buffer Pinning
// =========================================================================

/// Pins a homogeneous `PyList`, `bytes`, or contiguous 1D `Py_buffer`/`memoryview` for
/// direct unboxed loop access. Writes element count to `*out_len` and returns raw pointer
/// (or `0` on incompatible storage so caller falls back to dynamic loop).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_pin_buffer(
    container: u64,
    kind: u8,
    writable: u8,
    out_len: *mut i64,
) -> i64 {
    if let Some((ptr, len)) =
        crate::list_storage::pin_buffer(PyVal::from_bits(container), kind, writable != 0)
    {
        if !out_len.is_null() {
            unsafe {
                *out_len = len as i64;
            }
        }
        ptr as i64
    } else {
        if !out_len.is_null() {
            unsafe {
                *out_len = 0;
            }
        }
        0
    }
}

// =========================================================================
// Phase 15: Profile-Guided Optimization (PGO) Instrumentation Hooks
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_pgo_init(path_ptr: *const u8, path_len: usize) {
    let path = unsafe { read_str(path_ptr, path_len) };
    crate::pgo::init_pgo(path);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_pgo_record_param(
    fn_ptr: *const u8,
    fn_len: usize,
    param_idx: u32,
    val_bits: u64,
) {
    let fn_name = unsafe { read_str(fn_ptr, fn_len) };
    crate::pgo::record_param(fn_name, param_idx, PyVal::from_bits(val_bits));
}
