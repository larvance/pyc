//! Narrow C-ABI export shim (`pyc_rt_*`) linking Cranelift-compiled native ELF objects
//! against the pure-safe Rust [`pyc_rt`](crate) runtime.
//!
//! This is the ONLY file in the entire workspace that allows `unsafe` (strictly for
//! `#[unsafe(no_mangle)]` C symbols and reconstructing read-only slices from `.rodata` / stack).

#![allow(unsafe_code, clippy::missing_safety_doc)]

use std::io::Write;
use std::slice;

use num_bigint::BigInt;
use num_traits::Num;

use crate::builtins;
use crate::coro;
use crate::fmt;
use crate::heap::{
    CompiledThunk, PyFunc, PyObject, dec_ref, drain_current_temp_frame, frame_enter, frame_exit,
    inc_ref, init_runtime, register_thunk, store_local_rc, with_rt_mut, with_thread,
};
use crate::object_model;
use crate::ops;
use crate::val::PyVal;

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

fn extract_bases_and_kw(bases_list: u64, kw_dict: u64) -> (Vec<PyVal>, Vec<(String, PyVal)>) {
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
fn intern_tb_name_fast(ptr: *const u8, len: usize) -> crate::heap::TbName {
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
fn sum_acc_add_i64_inner(acc: &mut crate::heap::SumAcc, n: i64) {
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
unsafe fn pyc_rt_pic_method_attrs_slow_ffi(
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
