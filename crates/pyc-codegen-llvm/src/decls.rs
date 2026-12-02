//! On-demand LLVM runtime and intrinsic declaration registry with accurate LLVM attributes.
//!
//! Instead of emitting all 140+ `declare` prototypes unconditionally into every `.ll` module,
//! [`emit_module_header_and_decls`] scans the emitted body and globals and emits ONLY the
//! declarations actually referenced by the module, annotated with `nounwind`, `willreturn`,
//! `cold`, and `readonly` attributes to aid LLVM `-O3` optimization and code layout.

use std::fmt::Write as _;

use rustc_hash::FxHashSet;

use crate::config::LlvmSubModuleSpec;

/// Complete catalog of `(symbol_name, llvm_declare_line)` entries in deterministic order.
const RUNTIME_DECLS: &[(&str, &str)] = &[
    // LLVM hardware overflow & math intrinsics
    (
        "llvm.sadd.with.overflow.i64",
        "declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)",
    ),
    (
        "llvm.ssub.with.overflow.i64",
        "declare { i64, i1 } @llvm.ssub.with.overflow.i64(i64, i64)",
    ),
    (
        "llvm.smul.with.overflow.i64",
        "declare { i64, i1 } @llvm.smul.with.overflow.i64(i64, i64)",
    ),
    ("llvm.sqrt.f64", "declare double @llvm.sqrt.f64(double)"),
    ("llvm.sin.f64", "declare double @llvm.sin.f64(double)"),
    ("llvm.cos.f64", "declare double @llvm.cos.f64(double)"),
    ("llvm.exp.f64", "declare double @llvm.exp.f64(double)"),
    ("llvm.log.f64", "declare double @llvm.log.f64(double)"),
    ("llvm.floor.f64", "declare double @llvm.floor.f64(double)"),
    ("llvm.ceil.f64", "declare double @llvm.ceil.f64(double)"),
    ("llvm.fabs.f64", "declare double @llvm.fabs.f64(double)"),
    (
        "llvm.pow.f64",
        "declare double @llvm.pow.f64(double, double)",
    ),
    (
        "llvm.fma.f64",
        "declare double @llvm.fma.f64(double, double, double)",
    ),
    // Runtime startup, registration & lifecycle
    ("pyc_rt_init", "declare void @pyc_rt_init() nounwind"),
    (
        "pyc_runtime_init",
        "declare void @pyc_runtime_init() nounwind",
    ),
    (
        "pyc_rt_register_fn",
        "declare void @pyc_rt_register_fn(i32, ptr) nounwind willreturn",
    ),
    (
        "pyc_rt_register_aot_module",
        "declare void @pyc_rt_register_aot_module(ptr, i64, ptr, i64, ptr, i64, ptr) nounwind willreturn",
    ),
    (
        "pyc_rt_set_main_meta",
        "declare void @pyc_rt_set_main_meta(ptr, i64, ptr, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_configure_flags",
        "declare void @pyc_rt_configure_flags(i8, i8, i8, i8) nounwind willreturn",
    ),
    (
        "pyc_rt_register_asset",
        "declare void @pyc_rt_register_asset(ptr, i64, ptr, i64) nounwind willreturn",
    ),
    ("pyc_rt_finish", "declare i32 @pyc_rt_finish() nounwind"),
    // Frame, temporary arenas & refcounting
    (
        "pyc_rt_frame_enter",
        "declare void @pyc_rt_frame_enter() nounwind willreturn",
    ),
    (
        "pyc_rt_frame_exit",
        "declare void @pyc_rt_frame_exit(i64) nounwind",
    ),
    (
        "pyc_rt_drain_temps",
        "declare void @pyc_rt_drain_temps() nounwind",
    ),
    (
        "pyc_rt_store_local_rc",
        "declare void @pyc_rt_store_local_rc(i64, i64) nounwind",
    ),
    (
        "pyc_rt_inc_ref",
        "declare void @pyc_rt_inc_ref(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_dec_ref",
        "declare void @pyc_rt_dec_ref(i64) nounwind",
    ),
    // Slow-path boxing / unboxing
    (
        "pyc_rt_box_int",
        "declare i64 @pyc_rt_box_int(i64) cold nounwind willreturn",
    ),
    (
        "pyc_rt_unbox_int",
        "declare i64 @pyc_rt_unbox_int(i64) cold nounwind willreturn",
    ),
    (
        "pyc_rt_box_float",
        "declare i64 @pyc_rt_box_float(double) nounwind willreturn",
    ),
    (
        "pyc_rt_unbox_float",
        "declare double @pyc_rt_unbox_float(i64) cold nounwind willreturn",
    ),
    (
        "pyc_rt_box_bool",
        "declare i64 @pyc_rt_box_bool(i8) nounwind willreturn",
    ),
    (
        "pyc_rt_unbox_bool",
        "declare i8 @pyc_rt_unbox_bool(i64) cold nounwind willreturn",
    ),
    // Constants
    (
        "pyc_rt_const_bigint",
        "declare i64 @pyc_rt_const_bigint(ptr, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_const_str",
        "declare i64 @pyc_rt_const_str(ptr, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_const_bytes",
        "declare i64 @pyc_rt_const_bytes(ptr, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_const_complex",
        "declare i64 @pyc_rt_const_complex(double) nounwind willreturn",
    ),
    // Arithmetic & dynamic ops
    (
        "pyc_rt_int_floordiv",
        "declare i64 @pyc_rt_int_floordiv(i64, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_int_mod",
        "declare i64 @pyc_rt_int_mod(i64, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_float_div",
        "declare double @pyc_rt_float_div(double, double) nounwind willreturn",
    ),
    (
        "pyc_rt_dyn_binop",
        "declare i64 @pyc_rt_dyn_binop(i8, i64, i64) nounwind",
    ),
    (
        "pyc_rt_dyn_inplace_binop",
        "declare i64 @pyc_rt_dyn_inplace_binop(i8, i64, i64) nounwind",
    ),
    (
        "pyc_rt_dyn_unaryop",
        "declare i64 @pyc_rt_dyn_unaryop(i8, i64) nounwind",
    ),
    (
        "pyc_rt_dyn_cmp",
        "declare i64 @pyc_rt_dyn_cmp(i8, i64, i64) nounwind",
    ),
    (
        "pyc_rt_dyn_truthy",
        "declare i8 @pyc_rt_dyn_truthy(i64) nounwind",
    ),
    // Globals, imports, closures & calls
    (
        "pyc_rt_load_global",
        "declare i64 @pyc_rt_load_global(ptr, i64) nounwind",
    ),
    (
        "pyc_rt_store_global",
        "declare void @pyc_rt_store_global(ptr, i64, i64) nounwind",
    ),
    (
        "pyc_rt_del_global",
        "declare void @pyc_rt_del_global(ptr, i64) nounwind",
    ),
    (
        "pyc_rt_import_module",
        "declare i64 @pyc_rt_import_module(ptr, i64) nounwind",
    ),
    (
        "pyc_rt_import_from_attr",
        "declare i64 @pyc_rt_import_from_attr(i64, ptr, i64) nounwind",
    ),
    (
        "pyc_rt_import_star",
        "declare void @pyc_rt_import_star(i64) nounwind",
    ),
    (
        "pyc_rt_make_cell",
        "declare i64 @pyc_rt_make_cell(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_load_cell",
        "declare i64 @pyc_rt_load_cell(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_store_cell",
        "declare void @pyc_rt_store_cell(i64, i64) nounwind",
    ),
    (
        "pyc_rt_load_env",
        "declare i64 @pyc_rt_load_env(i32) nounwind willreturn",
    ),
    (
        "pyc_rt_make_func",
        "declare i64 @pyc_rt_make_func(i32, ptr, i64, i64, i64, i64, i64, i32, i32) nounwind willreturn",
    ),
    (
        "pyc_rt_call_dyn",
        "declare i64 @pyc_rt_call_dyn(i64, ptr, i32) nounwind",
    ),
    (
        "pyc_rt_call_dyn_ex",
        "declare i64 @pyc_rt_call_dyn_ex(i64, i64, i64) nounwind",
    ),
    // Containers, slicing & iteration
    (
        "pyc_rt_make_list",
        "declare i64 @pyc_rt_make_list(ptr, i32) nounwind willreturn",
    ),
    (
        "pyc_rt_make_tuple",
        "declare i64 @pyc_rt_make_tuple(ptr, i32) nounwind willreturn",
    ),
    (
        "pyc_rt_make_set",
        "declare i64 @pyc_rt_make_set(ptr, i32) nounwind",
    ),
    (
        "pyc_rt_make_dict",
        "declare i64 @pyc_rt_make_dict() nounwind willreturn",
    ),
    (
        "pyc_rt_list_append",
        "declare void @pyc_rt_list_append(i64, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_list_extend",
        "declare void @pyc_rt_list_extend(i64, i64) nounwind",
    ),
    (
        "pyc_rt_set_add",
        "declare void @pyc_rt_set_add(i64, i64) nounwind",
    ),
    (
        "pyc_rt_set_update",
        "declare void @pyc_rt_set_update(i64, i64) nounwind",
    ),
    (
        "pyc_rt_dict_set",
        "declare void @pyc_rt_dict_set(i64, i64, i64) nounwind",
    ),
    (
        "pyc_rt_dict_update",
        "declare void @pyc_rt_dict_update(i64, i64) nounwind",
    ),
    (
        "pyc_rt_getitem",
        "declare i64 @pyc_rt_getitem(i64, i64) nounwind",
    ),
    (
        "pyc_rt_setitem",
        "declare void @pyc_rt_setitem(i64, i64, i64) nounwind",
    ),
    (
        "pyc_rt_delitem",
        "declare void @pyc_rt_delitem(i64, i64) nounwind",
    ),
    (
        "pyc_rt_make_slice",
        "declare i64 @pyc_rt_make_slice(i64, i64, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_seq_len",
        "declare i64 @pyc_rt_seq_len(i64) nounwind",
    ),
    (
        "pyc_rt_unpack_get",
        "declare i64 @pyc_rt_unpack_get(i64, i64) nounwind",
    ),
    (
        "pyc_rt_unpack_slice",
        "declare i64 @pyc_rt_unpack_slice(i64, i64, i64) nounwind",
    ),
    (
        "pyc_rt_is_sequence",
        "declare i8 @pyc_rt_is_sequence(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_is_mapping",
        "declare i8 @pyc_rt_is_mapping(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_get_iter",
        "declare i64 @pyc_rt_get_iter(i64) nounwind",
    ),
    (
        "pyc_rt_iter_next",
        "declare i64 @pyc_rt_iter_next(i64) nounwind",
    ),
    (
        "pyc_rt_is_stop_iter",
        "declare i8 @pyc_rt_is_stop_iter(i64) nounwind willreturn",
    ),
    // Classes, attributes & formatting
    (
        "pyc_rt_prepare_class",
        "declare i64 @pyc_rt_prepare_class(ptr, i64, i64, i64) nounwind",
    ),
    (
        "pyc_rt_make_class",
        "declare i64 @pyc_rt_make_class(ptr, i64, i64, i64, i64) nounwind",
    ),
    (
        "pyc_rt_delattr",
        "declare void @pyc_rt_delattr(i64, ptr, i64) nounwind",
    ),
    (
        "pyc_rt_format_value",
        "declare i64 @pyc_rt_format_value(i64, i8, i64) nounwind",
    ),
    (
        "pyc_rt_str_concat",
        "declare i64 @pyc_rt_str_concat(ptr, i32) nounwind",
    ),
    // Exceptions
    (
        "pyc_rt_check_exc",
        "declare i8 @pyc_rt_check_exc() readonly nounwind willreturn",
    ),
    (
        "pyc_rt_get_exc",
        "declare i64 @pyc_rt_get_exc() nounwind willreturn",
    ),
    (
        "pyc_rt_clear_exc",
        "declare void @pyc_rt_clear_exc() nounwind willreturn",
    ),
    (
        "pyc_rt_raise",
        "declare void @pyc_rt_raise(i8, i64) cold nounwind",
    ),
    (
        "pyc_rt_raise_from",
        "declare void @pyc_rt_raise_from(i64, i64) cold nounwind",
    ),
    (
        "pyc_rt_push_handled_exc",
        "declare void @pyc_rt_push_handled_exc(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_pop_handled_exc",
        "declare void @pyc_rt_pop_handled_exc() nounwind",
    ),
    (
        "pyc_rt_exc_matches",
        "declare i8 @pyc_rt_exc_matches(i64, i64) nounwind",
    ),
    (
        "pyc_rt_exc_group_split",
        "declare i64 @pyc_rt_exc_group_split(i64, i64) nounwind",
    ),
    (
        "pyc_rt_assert_fail",
        "declare void @pyc_rt_assert_fail(i8, i64) cold nounwind",
    ),
    // Generators & coroutines
    (
        "pyc_rt_make_generator",
        "declare i64 @pyc_rt_make_generator(i32, i8, ptr, i64, i32, ptr, i32) nounwind willreturn",
    ),
    (
        "pyc_rt_gen_get_state",
        "declare i64 @pyc_rt_gen_get_state(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_gen_set_state",
        "declare void @pyc_rt_gen_set_state(i64, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_gen_load_slot",
        "declare i64 @pyc_rt_gen_load_slot(i64, i32) nounwind willreturn",
    ),
    (
        "pyc_rt_gen_store_slot",
        "declare void @pyc_rt_gen_store_slot(i64, i32, i64) nounwind",
    ),
    (
        "pyc_rt_gen_finish",
        "declare i64 @pyc_rt_gen_finish(i64, i64) nounwind",
    ),
    (
        "pyc_rt_subiter_send",
        "declare i64 @pyc_rt_subiter_send(i64, i64) nounwind",
    ),
    (
        "pyc_rt_last_stop_value",
        "declare i64 @pyc_rt_last_stop_value() nounwind willreturn",
    ),
    (
        "pyc_rt_get_awaitable",
        "declare i64 @pyc_rt_get_awaitable(i64) nounwind",
    ),
    // Deopt, epochs & tracebacks
    (
        "pyc_rt_signal_deopt",
        "declare void @pyc_rt_signal_deopt() cold nounwind willreturn",
    ),
    (
        "pyc_rt_take_deopt",
        "declare i8 @pyc_rt_take_deopt() nounwind willreturn",
    ),
    (
        "pyc_rt_global_fn_epoch",
        "declare i64 @pyc_rt_global_fn_epoch() readonly nounwind willreturn",
    ),
    (
        "pyc_rt_type_epoch",
        "declare i64 @pyc_rt_type_epoch() readonly nounwind willreturn",
    ),
    (
        "pyc_rt_tb_push",
        "declare void @pyc_rt_tb_push(ptr, i64, ptr, i64, i32, i32) nounwind willreturn",
    ),
    (
        "pyc_rt_tb_set_line",
        "declare void @pyc_rt_tb_set_line(i32) nounwind willreturn",
    ),
    (
        "pyc_rt_tb_pop",
        "declare void @pyc_rt_tb_pop() nounwind willreturn",
    ),
    (
        "pyc_rt_tb_pop_ret",
        "declare void @pyc_rt_tb_pop_ret(i64) nounwind",
    ),
    (
        "pyc_rt_frame_set_local",
        "declare void @pyc_rt_frame_set_local(ptr, i64, i64) nounwind",
    ),
    // Checked i64 BigInt fallback & sum accumulators
    (
        "pyc_rt_i64_add_bigint",
        "declare i64 @pyc_rt_i64_add_bigint(i64, i64) cold nounwind willreturn",
    ),
    (
        "pyc_rt_i64_sub_bigint",
        "declare i64 @pyc_rt_i64_sub_bigint(i64, i64) cold nounwind willreturn",
    ),
    (
        "pyc_rt_i64_mul_bigint",
        "declare i64 @pyc_rt_i64_mul_bigint(i64, i64) cold nounwind willreturn",
    ),
    (
        "pyc_rt_sum_init",
        "declare i64 @pyc_rt_sum_init() nounwind willreturn",
    ),
    (
        "pyc_rt_sum_add_i64",
        "declare void @pyc_rt_sum_add_i64(i64, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_sum_add_dyn",
        "declare void @pyc_rt_sum_add_dyn(i64, i64) nounwind",
    ),
    (
        "pyc_rt_sum_finish",
        "declare i64 @pyc_rt_sum_finish(i64) nounwind willreturn",
    ),
    // Inline caches, PIC & intrinsics
    (
        "pyc_rt_getattr_ic",
        "declare i64 @pyc_rt_getattr_ic(i64, ptr, i64, i32) nounwind",
    ),
    (
        "pyc_rt_setattr_ic",
        "declare void @pyc_rt_setattr_ic(i64, ptr, i64, i64, i32) nounwind",
    ),
    (
        "pyc_rt_call_method_ic",
        "declare i64 @pyc_rt_call_method_ic(i64, ptr, i64, ptr, i32, i32) nounwind",
    ),
    (
        "pyc_rt_pic_method_func_id",
        "declare i64 @pyc_rt_pic_method_func_id(i64, ptr, i64, i32) nounwind",
    ),
    (
        "pyc_rt_pic_method_attrs",
        "declare i64 @pyc_rt_pic_method_attrs(i64, ptr, i64, i32, ptr, i64, ptr) nounwind",
    ),
    (
        "pyc_rt_list_iter_next",
        "declare i64 @pyc_rt_list_iter_next(i64, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_libm_tan",
        "declare double @pyc_rt_libm_tan(double) nounwind willreturn",
    ),
    (
        "pyc_rt_libm_hypot",
        "declare double @pyc_rt_libm_hypot(double, double) nounwind willreturn",
    ),
    (
        "pyc_rt_fast_len",
        "declare i64 @pyc_rt_fast_len(i64) nounwind",
    ),
    (
        "pyc_rt_fast_ord",
        "declare i64 @pyc_rt_fast_ord(i64) nounwind",
    ),
    (
        "pyc_rt_fast_chr",
        "declare i64 @pyc_rt_fast_chr(i64) nounwind",
    ),
    (
        "pyc_rt_isinstance_builtin",
        "declare i64 @pyc_rt_isinstance_builtin(i64, i8) nounwind",
    ),
    (
        "pyc_rt_try_list_append",
        "declare i8 @pyc_rt_try_list_append(i64, i64) nounwind willreturn",
    ),
    // Buffer pinning, PGO, fused buffer kernels & native FFI
    (
        "pyc_rt_pin_buffer",
        "declare i64 @pyc_rt_pin_buffer(i64, i8, i8, ptr) nounwind",
    ),
    (
        "pyc_rt_pgo_init",
        "declare void @pyc_rt_pgo_init(ptr, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_pgo_record_param",
        "declare void @pyc_rt_pgo_record_param(ptr, i64, i32, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_pgo_record_branch",
        "declare void @pyc_rt_pgo_record_branch(ptr, i64, i32, i8) nounwind willreturn",
    ),
    (
        "pyc_rt_pgo_record_call",
        "declare void @pyc_rt_pgo_record_call(ptr, i64, i32, i64) nounwind willreturn",
    ),
    (
        "pyc_rt_buf_alloc_f64",
        "declare i64 @pyc_rt_buf_alloc_f64(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_buf_alloc_i64",
        "declare i64 @pyc_rt_buf_alloc_i64(i64) nounwind willreturn",
    ),
    (
        "pyc_rt_fused_dot_f64",
        "declare i64 @pyc_rt_fused_dot_f64(i64, i64) nounwind",
    ),
    (
        "pyc_rt_fused_buf_eval",
        "declare i64 @pyc_rt_fused_buf_eval(i8, i64, i64, i64, double, double, double, double) nounwind",
    ),
    (
        "pyc_rt_fused_buf_reduce",
        "declare i64 @pyc_rt_fused_buf_reduce(i8, i64, i64) nounwind",
    ),
    (
        "pyc_rt_fused_buf_where",
        "declare i64 @pyc_rt_fused_buf_where(i8, i64, i64, i64, i64, double, i64) nounwind",
    ),
    (
        "pyc_rt_native_resolve",
        "declare i64 @pyc_rt_native_resolve(ptr, i64, ptr, i64) nounwind",
    ),
    (
        "pyc_rt_native_arg_i64",
        "declare i64 @pyc_rt_native_arg_i64(i64) nounwind",
    ),
    (
        "pyc_rt_native_arg_f64",
        "declare double @pyc_rt_native_arg_f64(i64) nounwind",
    ),
    (
        "pyc_rt_native_arg_ptr",
        "declare i64 @pyc_rt_native_arg_ptr(i64, i32) nounwind",
    ),
    (
        "pyc_rt_native_ret_cstr",
        "declare i64 @pyc_rt_native_ret_cstr(i64) nounwind",
    ),
    (
        "pyc_rt_print_one",
        "declare void @pyc_rt_print_one(i64) nounwind",
    ),
    (
        "pyc_rt_print",
        "declare void @pyc_rt_print(ptr, i32) nounwind",
    ),
    (
        "pyc_rt_raise_static",
        "declare void @pyc_rt_raise_static(ptr, i64, ptr, i64) cold nounwind",
    ),
];

/// Scans `body` for `@<symbol>` identifiers and returns the set of referenced runtime/intrinsic names.
fn collect_referenced_symbols(body: &str) -> FxHashSet<&str> {
    let mut used = FxHashSet::default();
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_' || bytes[end] == b'.')
            {
                end += 1;
            }
            if end > start {
                let sym = &body[start..end];
                if sym.starts_with("pyc_rt_")
                    || sym.starts_with("pyc_runtime_")
                    || sym.starts_with("llvm.")
                {
                    used.insert(sym);
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    used
}

/// Emits the LLVM module header, ONLY referenced runtime/intrinsic declarations, and sub-module externs.
pub(crate) fn emit_module_header_and_decls(
    target_triple: &str,
    sub_modules: &[LlvmSubModuleSpec],
    body: &str,
) -> String {
    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "; Generated by pyc-codegen-llvm (Stage: lowered; pass --stage opt for post-LLVM -O3 IR)\n\
         source_filename = \"pyc_module\"\n\
         target triple = \"{target_triple}\"\n"
    );

    let used = collect_referenced_symbols(body);
    let mut emitted_any = false;
    for &(sym, decl) in RUNTIME_DECLS {
        if used.contains(sym) {
            out.push_str(decl);
            out.push('\n');
            emitted_any = true;
        }
    }
    for spec in sub_modules {
        let _ = writeln!(out, "declare void @{}register_thunks()", spec.sym_prefix);
        let _ = writeln!(out, "declare i64 @{}entry()", spec.sym_prefix);
        emitted_any = true;
    }
    if emitted_any {
        out.push('\n');
    }
    out
}
