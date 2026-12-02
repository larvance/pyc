//! Narrow C-ABI export shim (`pyc_rt_*`) linking Cranelift-compiled native ELF objects
//! against the pure-safe Rust [`pyc_rt`](crate) runtime.
//!
//! This is the ONLY file in the entire workspace that allows `unsafe` (strictly for
//! `#[unsafe(no_mangle)]` C symbols and reconstructing read-only slices from `.rodata` / stack).

#![allow(unsafe_code, clippy::missing_safety_doc)]

mod fast_paths;
mod objects;

#[allow(unused_imports)]
use crate::builtins;
#[allow(unused_imports)]
use crate::coro;
#[allow(unused_imports)]
use crate::fmt;
#[allow(unused_imports)]
use crate::heap::{
    CompiledThunk, PyFunc, PyObject, dec_ref, drain_current_temp_frame, frame_enter, frame_exit,
    inc_ref, init_runtime, register_thunk, store_local_rc, with_rt_mut, with_thread,
};
#[allow(unused_imports)]
use crate::object_model;
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::val::PyVal;
#[allow(unused_imports)]
use num_bigint::BigInt;
#[allow(unused_imports)]
use num_traits::Num;
#[allow(unused_imports)]
use std::io::Write;
#[allow(unused_imports)]
use std::slice;

#[allow(unused_imports)]
use self::fast_paths::pyc_rt_pic_method_attrs_slow_ffi;
pub use self::fast_paths::{
    pyc_rt_buf_alloc_f64, pyc_rt_buf_alloc_i64, pyc_rt_call_method_ic, pyc_rt_fast_chr,
    pyc_rt_fast_len, pyc_rt_fast_ord, pyc_rt_fused_buf_eval, pyc_rt_fused_buf_reduce,
    pyc_rt_fused_buf_where, pyc_rt_fused_dot_f64, pyc_rt_isinstance_builtin, pyc_rt_libm_cos,
    pyc_rt_libm_exp, pyc_rt_libm_fma, pyc_rt_libm_hypot, pyc_rt_libm_log, pyc_rt_libm_pow,
    pyc_rt_libm_sin, pyc_rt_libm_tan, pyc_rt_list_iter_next, pyc_rt_native_arg_f64,
    pyc_rt_native_arg_i64, pyc_rt_native_arg_ptr, pyc_rt_native_resolve, pyc_rt_native_ret_cstr,
    pyc_rt_pgo_record_branch, pyc_rt_pgo_record_call, pyc_rt_pic_method_attrs,
    pyc_rt_pic_method_func_id, pyc_rt_print, pyc_rt_print_one, pyc_rt_raise_static,
    pyc_rt_try_list_append,
};
#[allow(unused_imports)]
use self::objects::{extract_bases_and_kw, intern_tb_name_fast, sum_acc_add_i64_inner};
pub use self::objects::{
    pyc_rt_assert_fail, pyc_rt_check_exc, pyc_rt_clear_exc, pyc_rt_delattr, pyc_rt_exc_group_split,
    pyc_rt_exc_matches, pyc_rt_format_value, pyc_rt_frame_set_local, pyc_rt_gen_finish,
    pyc_rt_gen_get_state, pyc_rt_gen_load_slot, pyc_rt_gen_set_state, pyc_rt_gen_store_slot,
    pyc_rt_get_awaitable, pyc_rt_get_exc, pyc_rt_get_iter, pyc_rt_getattr, pyc_rt_getattr_ic,
    pyc_rt_global_fn_epoch, pyc_rt_i64_add_bigint, pyc_rt_i64_mul_bigint, pyc_rt_i64_sub_bigint,
    pyc_rt_is_mapping, pyc_rt_is_sequence, pyc_rt_is_stop_iter, pyc_rt_iter_next,
    pyc_rt_last_stop_value, pyc_rt_make_class, pyc_rt_make_generator, pyc_rt_make_slice,
    pyc_rt_pgo_init, pyc_rt_pgo_record_param, pyc_rt_pin_buffer, pyc_rt_pop_handled_exc,
    pyc_rt_prepare_class, pyc_rt_push_handled_exc, pyc_rt_raise, pyc_rt_raise_from, pyc_rt_seq_len,
    pyc_rt_setattr, pyc_rt_setattr_ic, pyc_rt_signal_deopt, pyc_rt_str_concat, pyc_rt_subiter_send,
    pyc_rt_sum_add_dyn, pyc_rt_sum_add_i64, pyc_rt_sum_finish, pyc_rt_sum_init, pyc_rt_take_deopt,
    pyc_rt_tb_pop, pyc_rt_tb_pop_ret, pyc_rt_tb_push, pyc_rt_tb_set_line, pyc_rt_type_epoch,
    pyc_rt_unpack_get, pyc_rt_unpack_slice, sum_acc_add_val, sum_acc_into_pyval,
};

#[inline(always)]
unsafe fn read_str<'a>(ptr: *const u8, len: usize) -> &'a str {
    if ptr.is_null() || len == 0 {
        return "";
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    // All string literals, identifiers, attribute names, and preload specs passed from compiled
    // AOT/JIT code are emitted from valid Rust UTF-8 `String`s into immutable `.rodata`.
    unsafe { std::str::from_utf8_unchecked(bytes) }
}

unsafe fn read_bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        return &[];
    }
    unsafe { slice::from_raw_parts(ptr, len) }
}

unsafe fn read_vals(ptr: *const u64, len: u32) -> Vec<PyVal> {
    if ptr.is_null() || len == 0 {
        return Vec::new();
    }
    let raw = unsafe { slice::from_raw_parts(ptr, len as usize) };
    raw.iter().map(|&b| PyVal::from_bits(b)).collect()
}

// =========================================================================
// Lifecycle & Reference Counting Frames
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_init() {
    init_runtime();
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_register_fn(func_id: u32, thunk: CompiledThunk) {
    register_thunk(func_id, thunk);
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_frame_enter() {
    frame_enter();
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_frame_exit(ret_val: u64) {
    frame_exit(PyVal::from_bits(ret_val));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_drain_temps() {
    drain_current_temp_frame();
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_store_local_rc(old_val: u64, new_val: u64) {
    store_local_rc(PyVal::from_bits(old_val), PyVal::from_bits(new_val));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_inc_ref(val: u64) {
    inc_ref(PyVal::from_bits(val));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_dec_ref(val: u64) {
    dec_ref(PyVal::from_bits(val));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_finish() -> i32 {
    crate::pgo::flush_pgo();
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    if ops::has_exc() {
        let exc = ops::get_exc();
        let (tname, first_arg) = with_rt_mut(|_rt| {
            if let Some(id) = exc.as_obj()
                && let Some(PyObject::Exception(e)) = &crate::arena::snap(id)
            {
                return (e.type_name.clone(), e.args.first().copied());
            }
            ("Exception".to_owned(), None)
        });
        if tname == "SystemExit" {
            return match first_arg {
                None => 0,
                Some(v) if v.is_none() => 0,
                Some(v) => {
                    if let Some(code) = crate::heap::as_i64(v) {
                        i32::try_from(code).unwrap_or(if code == 0 { 0 } else { 1 })
                    } else {
                        let text = fmt::py_str(v);
                        if !text.is_empty() {
                            let mut stderr = std::io::stderr().lock();
                            let _ = writeln!(stderr, "{text}");
                        }
                        1
                    }
                }
            };
        }
        let lines = crate::frame::format_exception_chain(exc, None, None, true);
        let mut stderr = std::io::stderr().lock();
        for line in &lines {
            let _ = stderr.write_all(line.as_bytes());
        }
        1
    } else {
        0
    }
}

// =========================================================================
// Constants & Boxing / Unboxing
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_box_int(n: i64) -> u64 {
    match PyVal::try_from_inline_int(n) {
        Some(v) => v.to_bits(),
        None => crate::heap::make_int(n).to_bits(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_unbox_int(bits: u64) -> i64 {
    let v = PyVal::from_bits(bits);
    if let Some(n) = v.as_inline_int() {
        return n;
    }
    crate::heap::as_i64(v).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_box_float(f: f64) -> u64 {
    PyVal::from_float(f).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_unbox_float(bits: u64) -> f64 {
    let v = PyVal::from_bits(bits);
    if let Some(f) = v.as_float() {
        return f;
    }
    crate::heap::as_f64(v).unwrap_or(0.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_box_bool(b: u8) -> u64 {
    PyVal::from_bool(b != 0).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_unbox_bool(bits: u64) -> u8 {
    u8::from(ops::py_truthy(PyVal::from_bits(bits)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_const_bigint(ptr: *const u8, len: usize) -> u64 {
    let s = unsafe { read_str(ptr, len) };
    let bi = BigInt::from_str_radix(s, 10).unwrap_or_default();
    crate::heap::make_bigint(bi).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_const_str(ptr: *const u8, len: usize) -> u64 {
    let s = unsafe { read_str(ptr, len) };
    crate::heap::make_str(s).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_const_bytes(ptr: *const u8, len: usize) -> u64 {
    let bytes = unsafe { read_bytes(ptr, len) };
    crate::heap::alloc(PyObject::Bytes(bytes.to_vec())).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_const_complex(imag: f64) -> u64 {
    crate::heap::alloc(PyObject::Complex(0.0, imag)).to_bits()
}

// =========================================================================
// Exact Python Division / Modulo Helpers for Unboxed Ops
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_int_floordiv(a: i64, b: i64) -> i64 {
    ops::py_i64_floordiv(a, b)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_int_mod(a: i64, b: i64) -> i64 {
    ops::py_i64_mod(a, b)
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_float_div(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        crate::heap::raise_msg("ZeroDivisionError", "float division by zero");
        0.0
    } else {
        a / b
    }
}

// =========================================================================
// Dynamic Operations
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_dyn_binop(op: u8, lhs: u64, rhs: u64) -> u64 {
    ops::py_binop(op, PyVal::from_bits(lhs), PyVal::from_bits(rhs)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_dyn_inplace_binop(op: u8, lhs: u64, rhs: u64) -> u64 {
    ops::py_inplace_binop(op, PyVal::from_bits(lhs), PyVal::from_bits(rhs)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_dyn_unaryop(op: u8, val: u64) -> u64 {
    ops::py_unaryop(op, PyVal::from_bits(val)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_dyn_cmp(op: u8, lhs: u64, rhs: u64) -> u64 {
    ops::py_cmp(op, PyVal::from_bits(lhs), PyVal::from_bits(rhs)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_dyn_truthy(val: u64) -> u8 {
    u8::from(ops::py_truthy(PyVal::from_bits(val)))
}

// =========================================================================
// Globals, Imports, Cells & Closures
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_load_global(ptr: *const u8, len: usize) -> u64 {
    let name = unsafe { read_str(ptr, len) };
    crate::hooks::load_global_name(name).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_store_global(ptr: *const u8, len: usize, val: u64) {
    let name = unsafe { read_str(ptr, len) };
    crate::hooks::store_global_name(name, PyVal::from_bits(val));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_del_global(ptr: *const u8, len: usize) {
    let name = unsafe { read_str(ptr, len) };
    crate::hooks::del_global_name(name);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_import_module(ptr: *const u8, len: usize) -> u64 {
    let name = unsafe { read_str(ptr, len) };
    builtins::import_module(name).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_import_from_attr(mod_val: u64, ptr: *const u8, len: usize) -> u64 {
    let attr = unsafe { read_str(ptr, len) };
    crate::hooks::import_from_attr(PyVal::from_bits(mod_val), attr).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_import_star(mod_val: u64) {
    crate::hooks::import_star(PyVal::from_bits(mod_val));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_register_aot_module(
    name_ptr: *const u8,
    name_len: usize,
    file_ptr: *const u8,
    file_len: usize,
    pkg_ptr: *const u8,
    pkg_len: usize,
    entry: crate::hooks::AotModuleEntry,
) {
    let name = unsafe { read_str(name_ptr, name_len) }.to_owned();
    let file = unsafe { read_str(file_ptr, file_len) }.to_owned();
    let pkg = unsafe { read_str(pkg_ptr, pkg_len) }.to_owned();
    crate::hooks::register_aot_module(name, file, pkg, entry);
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_configure_flags(optimize: u8, isolated: u8, unbuffered: u8, frozen: u8) {
    with_rt_mut(|rt| {
        if optimize > rt.optimize {
            rt.optimize = optimize.min(2);
        }
        if isolated != 0 {
            rt.isolated = true;
            // Remove empty CWD entry and any PYTHONPATH entries in isolated mode.
            let pp_entries: Vec<String> = std::env::var("PYTHONPATH")
                .map(|pp| {
                    pp.split(':')
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            rt.sys_path
                .retain(|p| !p.is_empty() && !pp_entries.iter().any(|x| x == p));
        }
        if unbuffered != 0 {
            rt.unbuffered = true;
        }
        if frozen != 0 {
            rt.frozen = true;
        }
        rt.builtins
            .insert("__debug__".to_owned(), PyVal::from_bool(rt.optimize == 0));
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_register_asset(
    name_ptr: *const u8,
    name_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) {
    let name = unsafe { read_str(name_ptr, name_len) }.to_owned();
    let bytes = if data_ptr.is_null() || data_len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data_ptr, data_len) }.to_vec()
    };
    with_rt_mut(|rt| {
        rt.bundled_assets.insert(name, bytes);
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_set_main_meta(
    file_ptr: *const u8,
    file_len: usize,
    pkg_ptr: *const u8,
    pkg_len: usize,
) {
    let file = unsafe { read_str(file_ptr, file_len) }.to_owned();
    let pkg = unsafe { read_str(pkg_ptr, pkg_len) }.to_owned();
    with_rt_mut(|rt| {
        if !file.is_empty() {
            if !rt.isolated
                && let Some(parent) = std::path::Path::new(&file).parent()
            {
                let p = parent.to_string_lossy().into_owned();
                if !p.is_empty() && !rt.sys_path.contains(&p) {
                    rt.sys_path.insert(0, p);
                }
            }
            let fv = rt.make_str(file);
            rt.inc_ref_val(fv);
            rt.globals.insert("__file__".to_owned(), fv);
        }
        let pv = if pkg.is_empty() {
            PyVal::NONE
        } else if pkg == "\0" {
            let s = rt.make_str("");
            rt.inc_ref_val(s);
            s
        } else {
            let s = rt.make_str(pkg);
            rt.inc_ref_val(s);
            s
        };
        rt.globals.insert("__package__".to_owned(), pv);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_make_cell(val: u64) -> u64 {
    crate::heap::alloc(PyObject::Cell(PyVal::from_bits(val))).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_load_cell(cell: u64) -> u64 {
    PyVal::from_bits(cell)
        .as_obj()
        .and_then(|id| {
            crate::arena::with_obj(id, |o| match o {
                PyObject::Cell(v) => Some(*v),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or(PyVal::NONE)
        .to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_store_cell(cell: u64, val: u64) {
    let new_val = PyVal::from_bits(val);
    crate::arena::inc_ref_val(new_val);
    let old_val = PyVal::from_bits(cell).as_obj().and_then(|id| {
        crate::arena::with_obj_mut(id, |o| match o {
            PyObject::Cell(slot) => Some(std::mem::replace(slot, new_val)),
            _ => None,
        })
        .flatten()
    });
    if let Some(old) = old_val {
        dec_ref(old);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_load_env(idx: u32) -> u64 {
    with_thread(|ts| {
        ts.env_stack
            .last()
            .and_then(|frame| frame.get(idx as usize).copied())
            .unwrap_or(PyVal::NONE)
    })
    .to_bits()
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pyc_rt_make_func(
    func_id: u32,
    name_ptr: *const u8,
    name_len: usize,
    captures_list: u64,
    defaults_list: u64,
    kw_defaults_dict: u64,
    param_names_list: u64,
    kwonly_count: u32,
    flags: u32,
) -> u64 {
    let name = unsafe { read_str(name_ptr, name_len) }.to_owned();
    let has_vararg = (flags & 1) != 0;
    let has_kwarg = (flags & 2) != 0;
    let module_globals = crate::hooks::current_globals_frame();

    {
        let captures = PyVal::from_bits(captures_list)
            .as_obj()
            .and_then(crate::heap::list_to_vals)
            .unwrap_or_default();
        let defaults = PyVal::from_bits(defaults_list)
            .as_obj()
            .and_then(crate::heap::list_to_vals)
            .unwrap_or_default();
        let param_vals = PyVal::from_bits(param_names_list)
            .as_obj()
            .and_then(crate::heap::list_to_vals)
            .unwrap_or_default();
        let param_names: Vec<String> = param_vals
            .into_iter()
            .map(|v| {
                v.as_obj()
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Str(s) => Some(s.to_owned_string()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default()
            })
            .collect();
        let kw_defaults: Vec<(String, PyVal)> = PyVal::from_bits(kw_defaults_dict)
            .as_obj()
            .and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Dict(d) => Some(d.pairs_vec()),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or_default()
            .into_iter()
            .map(|(k, v)| {
                let ks = k
                    .as_obj()
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Str(s) => Some(s.to_owned_string()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                (ks, v)
            })
            .collect();

        let qualname = name.clone();
        crate::heap::alloc(PyObject::Func(PyFunc {
            func_id,
            name,
            qualname,
            doc: None,
            defining_class: None,
            module_globals,
            captures,
            defaults,
            kw_defaults,
            param_names,
            kwonly_count,
            has_vararg,
            has_kwarg,
            attrs: Vec::new(),
        }))
    }
    .to_bits()
}

// =========================================================================
// Dynamic Calls
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_call_dyn(callee: u64, args_ptr: *const u64, argc: u32) -> u64 {
    let args = unsafe { read_vals(args_ptr, argc) };
    ops::call_value(PyVal::from_bits(callee), &args, &[]).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_call_dyn_ex(callee: u64, args_list: u64, kwargs_dict: u64) -> u64 {
    let (pos, kw) = {
        let pos = PyVal::from_bits(args_list)
            .as_obj()
            .and_then(crate::heap::list_to_vals)
            .unwrap_or_default();
        let kw: Vec<(String, PyVal)> = PyVal::from_bits(kwargs_dict)
            .as_obj()
            .and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Dict(d) => Some(d.pairs_vec()),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or_default()
            .into_iter()
            .map(|(k, v)| {
                let ks = k
                    .as_obj()
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Str(s) => Some(s.to_owned_string()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                (ks, v)
            })
            .collect();
        (pos, kw)
    };
    ops::call_value(PyVal::from_bits(callee), &pos, &kw).to_bits()
}

// =========================================================================
// Containers, Indexing, Slicing & Unpacking
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_make_list(ptr: *const u64, len: u32) -> u64 {
    let vals = unsafe { read_vals(ptr, len) };
    crate::heap::make_list(vals).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_make_tuple(ptr: *const u64, len: u32) -> u64 {
    let vals = unsafe { read_vals(ptr, len) };
    crate::heap::alloc(PyObject::Tuple(vals)).to_bits()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_rt_make_set(ptr: *const u64, len: u32) -> u64 {
    let vals = unsafe { read_vals(ptr, len) };
    let set = crate::heap::make_set_empty();
    for v in vals {
        ops::py_set_add(set, v);
    }
    set.to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_make_dict() -> u64 {
    crate::heap::make_dict_empty().to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_list_append(list: u64, item: u64) {
    let val = PyVal::from_bits(item);
    (if let Some(id) = PyVal::from_bits(list).as_obj() {
        crate::heap::list_push(id, val);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_list_extend(list: u64, other: u64) {
    ops::py_list_extend(PyVal::from_bits(list), PyVal::from_bits(other));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_set_add(set: u64, item: u64) {
    ops::py_set_add(PyVal::from_bits(set), PyVal::from_bits(item));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_set_update(set: u64, other: u64) {
    ops::py_set_update(PyVal::from_bits(set), PyVal::from_bits(other));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_dict_set(dict: u64, key: u64, val: u64) {
    ops::py_dict_set(
        PyVal::from_bits(dict),
        PyVal::from_bits(key),
        PyVal::from_bits(val),
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_dict_update(dict: u64, other: u64) {
    ops::py_dict_update(PyVal::from_bits(dict), PyVal::from_bits(other));
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_getitem(obj: u64, key: u64) -> u64 {
    ops::py_getitem(PyVal::from_bits(obj), PyVal::from_bits(key)).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_setitem(obj: u64, key: u64, val: u64) {
    ops::py_setitem(
        PyVal::from_bits(obj),
        PyVal::from_bits(key),
        PyVal::from_bits(val),
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn pyc_rt_delitem(obj: u64, key: u64) {
    ops::py_delitem(PyVal::from_bits(obj), PyVal::from_bits(key));
}
