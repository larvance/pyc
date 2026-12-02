//! Phase 9 Embedded Cranelift JIT (`pyc-jit`): runtime compilation for `eval()`, `exec()`,
//! `compile()`, and dynamic `.py` / CPython stdlib filesystem imports via `cranelift-jit`.

#![allow(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use cranelift_codegen::settings::{self, Configurable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::Linkage;

use pyc_codegen::{AotOptions, compile_ir_into_module, frontend_to_ir};
use pyc_rt::ffi;
use pyc_rt::fmt;
use pyc_rt::heap::{CompiledThunk, PyObject, dec_ref, register_thunk, with_rt, with_rt_mut};
use pyc_rt::hooks::{
    EvalMode, alloc_jit_func_id_block, pop_globals_frame, push_globals_frame,
    register_jit_eval_hook, register_jit_import_hook,
};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

/// Keeps all finalized `JITModule` memory pages alive for the process lifetime so closures,
/// functions, and generators defined in `eval`/`exec` or JIT-imported modules stay valid.
struct LiveJitPool(Mutex<Vec<JITModule>>);

// JITModule owns finalized executable pages accessed read-only once finalized;
// creation/pushing is serialized under the Mutex.
unsafe impl Send for LiveJitPool {}
unsafe impl Sync for LiveJitPool {}

static JIT_POOL: OnceLock<LiveJitPool> = OnceLock::new();

fn keep_jit_module_alive(m: JITModule) {
    let pool = JIT_POOL.get_or_init(|| LiveJitPool(Mutex::new(Vec::new())));
    if let Ok(mut g) = pool.0.lock() {
        g.push(m);
    }
}

/// Registers the `pyc-jit` `eval`/`exec` and dynamic `.py` import hooks into `pyc-rt`.
pub fn init_jit() {
    register_jit_eval_hook(jit_eval_hook);
    register_jit_import_hook(jit_import_hook);
}

fn build_jit_module() -> Result<JITModule, String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| format!("cranelift jit flag error: {e}"))?;
    flag_builder
        .set("is_pic", "false")
        .map_err(|e| format!("cranelift jit flag error: {e}"))?;
    let isa_builder =
        cranelift_native::builder().map_err(|e| format!("unsupported host ISA: {e}"))?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| format!("cranelift jit ISA error: {e}"))?;

    let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());

    // Bind every `pyc_rt_*` C-ABI runtime symbol directly into the JIT symbol table!
    let syms: &[(&str, *const u8)] = &[
        ("pyc_rt_init", ffi::pyc_rt_init as *const u8),
        ("pyc_rt_register_fn", ffi::pyc_rt_register_fn as *const u8),
        (
            "pyc_rt_register_aot_module",
            ffi::pyc_rt_register_aot_module as *const u8,
        ),
        (
            "pyc_rt_set_main_meta",
            ffi::pyc_rt_set_main_meta as *const u8,
        ),
        (
            "pyc_rt_configure_flags",
            ffi::pyc_rt_configure_flags as *const u8,
        ),
        (
            "pyc_rt_register_asset",
            ffi::pyc_rt_register_asset as *const u8,
        ),
        ("pyc_rt_finish", ffi::pyc_rt_finish as *const u8),
        ("pyc_rt_frame_enter", ffi::pyc_rt_frame_enter as *const u8),
        ("pyc_rt_frame_exit", ffi::pyc_rt_frame_exit as *const u8),
        ("pyc_rt_drain_temps", ffi::pyc_rt_drain_temps as *const u8),
        (
            "pyc_rt_store_local_rc",
            ffi::pyc_rt_store_local_rc as *const u8,
        ),
        ("pyc_rt_inc_ref", ffi::pyc_rt_inc_ref as *const u8),
        ("pyc_rt_dec_ref", ffi::pyc_rt_dec_ref as *const u8),
        ("pyc_rt_box_int", ffi::pyc_rt_box_int as *const u8),
        ("pyc_rt_unbox_int", ffi::pyc_rt_unbox_int as *const u8),
        ("pyc_rt_box_float", ffi::pyc_rt_box_float as *const u8),
        ("pyc_rt_unbox_float", ffi::pyc_rt_unbox_float as *const u8),
        ("pyc_rt_box_bool", ffi::pyc_rt_box_bool as *const u8),
        ("pyc_rt_unbox_bool", ffi::pyc_rt_unbox_bool as *const u8),
        ("pyc_rt_const_bigint", ffi::pyc_rt_const_bigint as *const u8),
        ("pyc_rt_const_str", ffi::pyc_rt_const_str as *const u8),
        ("pyc_rt_const_bytes", ffi::pyc_rt_const_bytes as *const u8),
        (
            "pyc_rt_const_complex",
            ffi::pyc_rt_const_complex as *const u8,
        ),
        ("pyc_rt_int_floordiv", ffi::pyc_rt_int_floordiv as *const u8),
        ("pyc_rt_int_mod", ffi::pyc_rt_int_mod as *const u8),
        ("pyc_rt_float_div", ffi::pyc_rt_float_div as *const u8),
        ("pyc_rt_dyn_binop", ffi::pyc_rt_dyn_binop as *const u8),
        (
            "pyc_rt_dyn_inplace_binop",
            ffi::pyc_rt_dyn_inplace_binop as *const u8,
        ),
        ("pyc_rt_dyn_unaryop", ffi::pyc_rt_dyn_unaryop as *const u8),
        ("pyc_rt_dyn_cmp", ffi::pyc_rt_dyn_cmp as *const u8),
        ("pyc_rt_dyn_truthy", ffi::pyc_rt_dyn_truthy as *const u8),
        ("pyc_rt_load_global", ffi::pyc_rt_load_global as *const u8),
        ("pyc_rt_store_global", ffi::pyc_rt_store_global as *const u8),
        ("pyc_rt_del_global", ffi::pyc_rt_del_global as *const u8),
        (
            "pyc_rt_import_module",
            ffi::pyc_rt_import_module as *const u8,
        ),
        (
            "pyc_rt_import_from_attr",
            ffi::pyc_rt_import_from_attr as *const u8,
        ),
        ("pyc_rt_import_star", ffi::pyc_rt_import_star as *const u8),
        ("pyc_rt_make_cell", ffi::pyc_rt_make_cell as *const u8),
        ("pyc_rt_load_cell", ffi::pyc_rt_load_cell as *const u8),
        ("pyc_rt_store_cell", ffi::pyc_rt_store_cell as *const u8),
        ("pyc_rt_load_env", ffi::pyc_rt_load_env as *const u8),
        ("pyc_rt_make_func", ffi::pyc_rt_make_func as *const u8),
        ("pyc_rt_call_dyn", ffi::pyc_rt_call_dyn as *const u8),
        ("pyc_rt_call_dyn_ex", ffi::pyc_rt_call_dyn_ex as *const u8),
        ("pyc_rt_make_list", ffi::pyc_rt_make_list as *const u8),
        ("pyc_rt_make_tuple", ffi::pyc_rt_make_tuple as *const u8),
        ("pyc_rt_make_set", ffi::pyc_rt_make_set as *const u8),
        ("pyc_rt_make_dict", ffi::pyc_rt_make_dict as *const u8),
        ("pyc_rt_list_append", ffi::pyc_rt_list_append as *const u8),
        ("pyc_rt_list_extend", ffi::pyc_rt_list_extend as *const u8),
        ("pyc_rt_set_add", ffi::pyc_rt_set_add as *const u8),
        ("pyc_rt_set_update", ffi::pyc_rt_set_update as *const u8),
        ("pyc_rt_dict_set", ffi::pyc_rt_dict_set as *const u8),
        ("pyc_rt_dict_update", ffi::pyc_rt_dict_update as *const u8),
        ("pyc_rt_getitem", ffi::pyc_rt_getitem as *const u8),
        ("pyc_rt_setitem", ffi::pyc_rt_setitem as *const u8),
        ("pyc_rt_delitem", ffi::pyc_rt_delitem as *const u8),
        ("pyc_rt_make_slice", ffi::pyc_rt_make_slice as *const u8),
        ("pyc_rt_seq_len", ffi::pyc_rt_seq_len as *const u8),
        ("pyc_rt_unpack_get", ffi::pyc_rt_unpack_get as *const u8),
        ("pyc_rt_unpack_slice", ffi::pyc_rt_unpack_slice as *const u8),
        ("pyc_rt_is_sequence", ffi::pyc_rt_is_sequence as *const u8),
        ("pyc_rt_is_mapping", ffi::pyc_rt_is_mapping as *const u8),
        ("pyc_rt_get_iter", ffi::pyc_rt_get_iter as *const u8),
        ("pyc_rt_iter_next", ffi::pyc_rt_iter_next as *const u8),
        ("pyc_rt_is_stop_iter", ffi::pyc_rt_is_stop_iter as *const u8),
        (
            "pyc_rt_prepare_class",
            ffi::pyc_rt_prepare_class as *const u8,
        ),
        ("pyc_rt_make_class", ffi::pyc_rt_make_class as *const u8),
        ("pyc_rt_getattr", ffi::pyc_rt_getattr as *const u8),
        ("pyc_rt_setattr", ffi::pyc_rt_setattr as *const u8),
        ("pyc_rt_delattr", ffi::pyc_rt_delattr as *const u8),
        ("pyc_rt_format_value", ffi::pyc_rt_format_value as *const u8),
        ("pyc_rt_str_concat", ffi::pyc_rt_str_concat as *const u8),
        ("pyc_rt_check_exc", ffi::pyc_rt_check_exc as *const u8),
        ("pyc_rt_get_exc", ffi::pyc_rt_get_exc as *const u8),
        ("pyc_rt_clear_exc", ffi::pyc_rt_clear_exc as *const u8),
        ("pyc_rt_raise", ffi::pyc_rt_raise as *const u8),
        ("pyc_rt_raise_from", ffi::pyc_rt_raise_from as *const u8),
        (
            "pyc_rt_push_handled_exc",
            ffi::pyc_rt_push_handled_exc as *const u8,
        ),
        (
            "pyc_rt_pop_handled_exc",
            ffi::pyc_rt_pop_handled_exc as *const u8,
        ),
        ("pyc_rt_exc_matches", ffi::pyc_rt_exc_matches as *const u8),
        (
            "pyc_rt_exc_group_split",
            ffi::pyc_rt_exc_group_split as *const u8,
        ),
        ("pyc_rt_assert_fail", ffi::pyc_rt_assert_fail as *const u8),
        (
            "pyc_rt_make_generator",
            ffi::pyc_rt_make_generator as *const u8,
        ),
        (
            "pyc_rt_gen_get_state",
            ffi::pyc_rt_gen_get_state as *const u8,
        ),
        (
            "pyc_rt_gen_set_state",
            ffi::pyc_rt_gen_set_state as *const u8,
        ),
        (
            "pyc_rt_gen_load_slot",
            ffi::pyc_rt_gen_load_slot as *const u8,
        ),
        (
            "pyc_rt_gen_store_slot",
            ffi::pyc_rt_gen_store_slot as *const u8,
        ),
        ("pyc_rt_gen_finish", ffi::pyc_rt_gen_finish as *const u8),
        ("pyc_rt_subiter_send", ffi::pyc_rt_subiter_send as *const u8),
        (
            "pyc_rt_last_stop_value",
            ffi::pyc_rt_last_stop_value as *const u8,
        ),
        (
            "pyc_rt_get_awaitable",
            ffi::pyc_rt_get_awaitable as *const u8,
        ),
        ("pyc_rt_signal_deopt", ffi::pyc_rt_signal_deopt as *const u8),
        ("pyc_rt_take_deopt", ffi::pyc_rt_take_deopt as *const u8),
        (
            "pyc_rt_global_fn_epoch",
            ffi::pyc_rt_global_fn_epoch as *const u8,
        ),
        ("pyc_rt_type_epoch", ffi::pyc_rt_type_epoch as *const u8),
        ("pyc_rt_tb_push", ffi::pyc_rt_tb_push as *const u8),
        ("pyc_rt_tb_set_line", ffi::pyc_rt_tb_set_line as *const u8),
        ("pyc_rt_tb_pop", ffi::pyc_rt_tb_pop as *const u8),
        ("pyc_rt_tb_pop_ret", ffi::pyc_rt_tb_pop_ret as *const u8),
        (
            "pyc_rt_frame_set_local",
            ffi::pyc_rt_frame_set_local as *const u8,
        ),
        ("pyc_rt_pin_buffer", ffi::pyc_rt_pin_buffer as *const u8),
        (
            "pyc_rt_i64_add_bigint",
            ffi::pyc_rt_i64_add_bigint as *const u8,
        ),
        (
            "pyc_rt_i64_sub_bigint",
            ffi::pyc_rt_i64_sub_bigint as *const u8,
        ),
        (
            "pyc_rt_i64_mul_bigint",
            ffi::pyc_rt_i64_mul_bigint as *const u8,
        ),
        ("pyc_rt_sum_init", ffi::pyc_rt_sum_init as *const u8),
        ("pyc_rt_sum_add_i64", ffi::pyc_rt_sum_add_i64 as *const u8),
        ("pyc_rt_sum_add_dyn", ffi::pyc_rt_sum_add_dyn as *const u8),
        ("pyc_rt_sum_finish", ffi::pyc_rt_sum_finish as *const u8),
        ("pyc_rt_getattr_ic", ffi::pyc_rt_getattr_ic as *const u8),
        ("pyc_rt_setattr_ic", ffi::pyc_rt_setattr_ic as *const u8),
        (
            "pyc_rt_call_method_ic",
            ffi::pyc_rt_call_method_ic as *const u8,
        ),
        (
            "pyc_rt_pic_method_func_id",
            ffi::pyc_rt_pic_method_func_id as *const u8,
        ),
        (
            "pyc_rt_pic_method_attrs",
            ffi::pyc_rt_pic_method_attrs as *const u8,
        ),
        (
            "pyc_rt_list_iter_next",
            ffi::pyc_rt_list_iter_next as *const u8,
        ),
        ("pyc_rt_libm_sin", ffi::pyc_rt_libm_sin as *const u8),
        ("pyc_rt_libm_cos", ffi::pyc_rt_libm_cos as *const u8),
        ("pyc_rt_libm_tan", ffi::pyc_rt_libm_tan as *const u8),
        ("pyc_rt_libm_exp", ffi::pyc_rt_libm_exp as *const u8),
        ("pyc_rt_libm_log", ffi::pyc_rt_libm_log as *const u8),
        ("pyc_rt_libm_hypot", ffi::pyc_rt_libm_hypot as *const u8),
        ("pyc_rt_libm_pow", ffi::pyc_rt_libm_pow as *const u8),
        ("pyc_rt_libm_fma", ffi::pyc_rt_libm_fma as *const u8),
        ("pyc_rt_fast_len", ffi::pyc_rt_fast_len as *const u8),
        ("pyc_rt_fast_ord", ffi::pyc_rt_fast_ord as *const u8),
        ("pyc_rt_fast_chr", ffi::pyc_rt_fast_chr as *const u8),
        (
            "pyc_rt_isinstance_builtin",
            ffi::pyc_rt_isinstance_builtin as *const u8,
        ),
        (
            "pyc_rt_try_list_append",
            ffi::pyc_rt_try_list_append as *const u8,
        ),
        ("pyc_rt_pgo_init", ffi::pyc_rt_pgo_init as *const u8),
        (
            "pyc_rt_pgo_record_param",
            ffi::pyc_rt_pgo_record_param as *const u8,
        ),
        (
            "pyc_rt_pgo_record_branch",
            ffi::pyc_rt_pgo_record_branch as *const u8,
        ),
        (
            "pyc_rt_pgo_record_call",
            ffi::pyc_rt_pgo_record_call as *const u8,
        ),
        (
            "pyc_rt_buf_alloc_f64",
            ffi::pyc_rt_buf_alloc_f64 as *const u8,
        ),
        (
            "pyc_rt_fused_dot_f64",
            ffi::pyc_rt_fused_dot_f64 as *const u8,
        ),
        (
            "pyc_rt_native_resolve",
            ffi::pyc_rt_native_resolve as *const u8,
        ),
        (
            "pyc_rt_native_arg_i64",
            ffi::pyc_rt_native_arg_i64 as *const u8,
        ),
        (
            "pyc_rt_native_arg_f64",
            ffi::pyc_rt_native_arg_f64 as *const u8,
        ),
        (
            "pyc_rt_native_arg_ptr",
            ffi::pyc_rt_native_arg_ptr as *const u8,
        ),
        (
            "pyc_rt_native_ret_cstr",
            ffi::pyc_rt_native_ret_cstr as *const u8,
        ),
        (
            "pyc_rt_fused_buf_eval",
            ffi::pyc_rt_fused_buf_eval as *const u8,
        ),
        (
            "pyc_rt_buf_alloc_i64",
            ffi::pyc_rt_buf_alloc_i64 as *const u8,
        ),
        (
            "pyc_rt_fused_buf_reduce",
            ffi::pyc_rt_fused_buf_reduce as *const u8,
        ),
        (
            "pyc_rt_fused_buf_where",
            ffi::pyc_rt_fused_buf_where as *const u8,
        ),
        ("pyc_rt_print_one", ffi::pyc_rt_print_one as *const u8),
        ("pyc_rt_print", ffi::pyc_rt_print as *const u8),
        ("pyc_rt_raise_static", ffi::pyc_rt_raise_static as *const u8),
    ];
    for &(name, ptr) in syms {
        builder.symbol(name, ptr);
    }

    Ok(JITModule::new(builder))
}

/// Compiles Python source bytes with Cranelift JIT, registers all generated function thunks,
/// keeps the JIT pages alive, and returns the callable entry function pointer.
pub fn compile_python_jit(
    module_name: &str,
    source_bytes: &[u8],
) -> Result<extern "C" fn() -> u64, String> {
    let opts = AotOptions {
        is_sub_module: true,
        ..AotOptions::default()
    };
    let ir = frontend_to_ir(module_name, source_bytes, opts)?;
    let fn_count = u32::try_from(ir.functions.len().saturating_add(4)).unwrap_or(64);
    let func_id_offset = alloc_jit_func_id_block(fn_count);
    let sym_prefix = format!("jit_{func_id_offset}_");

    let mut jit = build_jit_module()?;
    let handles = compile_ir_into_module(
        &ir,
        &mut jit,
        &sym_prefix,
        func_id_offset,
        Linkage::Export,
        Linkage::Export,
        false,
    )?;

    jit.finalize_definitions()
        .map_err(|e| format!("cranelift jit finalize error: {e}"))?;

    for (global_fid, thunk_clif_id) in handles.thunk_entries {
        let code_ptr = jit.get_finalized_function(thunk_clif_id);
        let thunk = unsafe { std::mem::transmute::<*const u8, CompiledThunk>(code_ptr) };
        register_thunk(global_fid, thunk);
    }

    let entry_ptr = jit.get_finalized_function(handles.entry_clif_id);
    let entry_fn = unsafe { std::mem::transmute::<*const u8, extern "C" fn() -> u64>(entry_ptr) };
    keep_jit_module_alive(jit);
    Ok(entry_fn)
}

/// Implements runtime `eval()`, `exec()`, and `compile()` execution via Cranelift JIT.
fn jit_eval_hook(source: &str, mode: EvalMode, globals: PyVal, locals: PyVal) -> PyVal {
    let eval_key = "__pyc_jit_eval_result__";
    let compiled_src = match mode {
        EvalMode::Eval => {
            let trimmed = source.trim();
            if trimmed.is_empty() {
                return pyc_rt::heap::raise_msg("SyntaxError", "unexpected EOF while parsing");
            }
            format!("{eval_key} = ({trimmed})\n")
        }
        EvalMode::Exec | EvalMode::Single => source.to_owned(),
    };

    let entry = match compile_python_jit("<eval>", compiled_src.as_bytes()) {
        Ok(f) => f,
        Err(msg) => return pyc_rt::heap::raise_msg("SyntaxError", msg),
    };

    let implicit_globals = globals.is_none();
    let eff_globals = if implicit_globals {
        pyc_rt::hooks::current_globals_dict()
    } else {
        globals
    };

    // If `locals` is a separate dict from `eff_globals`, execute against a merged working dict and
    // copy newly written keys back into `locals` so both globals and locals are visible.
    let separate_locals = !locals.is_none() && locals != eff_globals;
    let exec_ns = if separate_locals {
        let merged = pyc_rt::heap::make_dict_empty();
        ops::py_dict_update(merged, eff_globals);
        ops::py_dict_update(merged, locals);
        merged
    } else {
        eff_globals
    };

    push_globals_frame(exec_ns);
    let _ = entry();
    pop_globals_frame();

    if ops::has_exc() {
        return PyVal::NONE;
    }

    if separate_locals {
        // Propagate mutations into `locals` (excluding our internal eval temp key).
        let pairs = with_rt(|_rt| {
            exec_ns
                .as_obj()
                .and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Dict(d) => Some(d.pairs_vec()),
                        _ => None,
                    }))
                    .flatten()
                })
                .unwrap_or_default()
        });
        for (k, v) in pairs {
            let ks = fmt::py_str(k);
            if ks != eval_key {
                ops::py_dict_set(locals, k, v);
            }
        }
    }

    if mode == EvalMode::Eval {
        if let Some(id) = exec_ns.as_obj() {
            let key_v = pyc_rt::heap::make_str(eval_key);
            if let Ok(Some(v)) = pyc_rt::dict_storage::dict_remove(id, key_v) {
                if let Some(vid) = v.as_obj()
                    && pyc_rt::heap::has_active_temp_frame()
                {
                    pyc_rt::heap::push_temp_root(vid);
                }
                return v;
            }
        }
        return PyVal::NONE;
    }

    if implicit_globals && !separate_locals {
        pyc_rt::hooks::sync_dict_into_main_globals(exec_ns);
    }

    PyVal::NONE
}

/// Searches live `sys.path` for a pure-Python `.py` file or package `__init__.py` and JIT-compiles it!
fn jit_import_hook(mod_name: &str) -> Option<PyVal> {
    // Read live `sys.path` from `sys.modules["sys"]` first so runtime `sys.path.insert/append` works!
    let live_sys_path: Option<Vec<PyVal>> = with_rt_mut(|rt| {
        let sys_mod = rt.modules.get("sys").copied()?;
        let sid = sys_mod.as_obj()?;
        let path_val = match &pyc_rt::arena::snap(sid) {
            Some(PyObject::Module { attrs, .. }) => attrs.get("path")?,
            _ => return None,
        };
        let pid = path_val.as_obj()?;
        rt.list_to_vals(pid)
    });
    let search_dirs: Vec<String> = match live_sys_path {
        Some(vals) => vals.into_iter().map(fmt::py_str).collect(),
        None => with_rt(|rt| rt.sys_path.clone()),
    };
    let rel_path: PathBuf = mod_name.split('.').collect();

    let mut found: Option<(PathBuf, bool)> = None;
    for dir in &search_dirs {
        let base = if dir.is_empty() {
            PathBuf::from(".")
        } else {
            PathBuf::from(dir)
        };
        let pkg_init = base.join(&rel_path).join("__init__.py");
        if pkg_init.is_file() {
            found = Some((pkg_init, true));
            break;
        }
        let mod_file = base.join(&rel_path).with_extension("py");
        if mod_file.is_file() {
            found = Some((mod_file, false));
            break;
        }
    }

    let (file_path, is_pkg) = found?;
    let source_bytes = match std::fs::read(&file_path) {
        Ok(b) => b,
        Err(e) => {
            return Some(with_rt_mut(|rt| {
                rt.raise_msg(
                    "ImportError",
                    format!("cannot read '{}': {e}", file_path.display()),
                )
            }));
        }
    };

    let entry = match compile_python_jit(mod_name, &source_bytes) {
        Ok(f) => f,
        Err(msg) => {
            return Some(with_rt_mut(|rt| {
                rt.raise_msg(
                    "ImportError",
                    format!("failed to compile module '{mod_name}': {msg}"),
                )
            }));
        }
    };

    let file_str = file_path.to_string_lossy().into_owned();
    let package = if is_pkg {
        mod_name.to_owned()
    } else {
        mod_name
            .rsplit_once('.')
            .map(|(p, _)| p.to_owned())
            .unwrap_or_default()
    };

    let mod_val = with_rt_mut(|rt| {
        let n_v = rt.make_str(mod_name);
        let f_v = rt.make_str(file_str.clone());
        let p_v = rt.make_str(package);
        let mut attrs = vec![
            ("__name__".to_owned(), n_v),
            ("__file__".to_owned(), f_v),
            ("__package__".to_owned(), p_v),
        ];
        if is_pkg {
            let dir_str = Path::new(&file_str)
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let dir_v = rt.make_str(dir_str);
            let path_list = rt.make_list(vec![dir_v]);
            attrs.push(("__path__".to_owned(), path_list));
        }
        let m = rt.alloc(PyObject::Module {
            name: mod_name.to_owned(),
            attrs: pyc_rt::OrderedAttrMap::from_vec(attrs),
        });
        rt.inc_ref_val(m);
        rt.modules.insert(mod_name.to_owned(), m);
        m
    });

    push_globals_frame(mod_val);
    let _ = entry();
    pop_globals_frame();

    if ops::has_exc() {
        let removed = with_rt_mut(|rt| rt.modules.remove(mod_name));
        if let Some(r) = removed {
            dec_ref(r);
        }
        return Some(PyVal::NONE);
    }

    Some(mod_val)
}
