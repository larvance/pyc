//! Optional LLVM `-O3` Backend (`pyc-codegen-llvm`):
//! Pure-safe Rust textual LLVM 18 IR (`.ll`) emitter + `clang -O3 -c` object compiler.
//!
//! Exports the exact same C-ABI symbols (`pyc_main_*`, `pyc_thunk_*`, `main`) as Cranelift
//! `pyc-codegen`, linking seamlessly against `libpyc_runtime.{so,a}`, while unlocking full LLVM
//! `-O3` auto-vectorization (SSE4.2/AVX2), loop unrolling, GVN, LICM, and `!prof` PGO branch weights.

mod config;
mod decls;
mod driver;
mod emitter;
mod filter;
mod helpers;

use std::fmt::Write as _;

use pyc_ir::{IrModule, IrType};

pub use crate::config::{
    CompiledLlvmObject, LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig, LlvmSubModuleSpec,
};
pub use crate::driver::emit_llvm_stage;
pub use crate::filter::{filter_assembly, filter_llvm_ir};

use crate::config::resolve_llvm_triple;
use crate::driver::compile_ll_text_to_object;
use crate::emitter::ModuleEmitter;

/// Emits complete LLVM 18 textual IR (`.ll`) for `ir_module` (with `main()` entry point).
pub fn emit_llvm_ir(
    ir_module: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
) -> String {
    emit_llvm_ir_ex(
        ir_module,
        main_file,
        main_pkg,
        sub_modules,
        &LlvmStartupConfig::default(),
    )
}

/// Emits complete LLVM 18 textual IR (`.ll`) with explicit startup flags, bundled assets, and DWARF debug info.
pub fn emit_llvm_ir_ex(
    ir_module: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
    config: &LlvmStartupConfig,
) -> String {
    let mut ctx = ModuleEmitter::new("pyc_main_");
    let triple = resolve_llvm_triple(config.target_triple.as_deref());
    let is_windows = pyc_sys::TargetSpec::resolve(config.target_triple.as_deref())
        .is_ok_and(|s| s.os == pyc_sys::TargetOs::Windows);
    if config.debug_info {
        let src_path = if !main_file.is_empty() {
            main_file
        } else {
            &ir_module.file_name
        };
        ctx.init_debug_info(src_path, is_windows);
    }

    let liveness = ir_module
        .clean_codegen
        .then(|| crate::emitter::clean::compute_module_fn_liveness(ir_module));

    for func in &ir_module.functions {
        if let Some((ref reachable, _)) = liveness
            && !reachable.contains(&func.id)
        {
            continue;
        }
        ctx.emit_function(func, ir_module, 0);
    }

    let mut thunk_entries: Vec<(u32, String)> = Vec::new();
    for func in &ir_module.functions {
        if let Some((_, ref indirect)) = liveness
            && !indirect.contains(&func.id)
        {
            continue;
        }
        if !func.is_specialized
            && func.return_type == IrType::Dyn
            && func.param_types.iter().all(|&t| t == IrType::Dyn)
        {
            let thunk_sym = format!("{}thunk_{}", ctx.sym_prefix, func.id.0);
            ctx.emit_thunk(func, &thunk_sym);
            thunk_entries.push((func.id.0, thunk_sym));
        }
    }

    let entry_sym = ctx.fn_sym(ir_module.entry);
    ctx.emit_main(
        &entry_sym,
        &thunk_entries,
        main_file,
        main_pkg,
        sub_modules,
        config,
    );

    ctx.finish(&triple, sub_modules)
}

/// Emits complete LLVM 18 textual IR (`.ll`) for an AOT sub-module (without `main()`).
pub fn emit_sub_module_llvm_ir(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    config: &LlvmStartupConfig,
) -> String {
    let mut ctx = ModuleEmitter::new(sym_prefix);
    let triple = resolve_llvm_triple(config.target_triple.as_deref());
    let is_windows = pyc_sys::TargetSpec::resolve(config.target_triple.as_deref())
        .is_ok_and(|s| s.os == pyc_sys::TargetOs::Windows);
    if config.debug_info {
        ctx.init_debug_info(&ir_module.file_name, is_windows);
    }

    let liveness = ir_module
        .clean_codegen
        .then(|| crate::emitter::clean::compute_module_fn_liveness(ir_module));

    for func in &ir_module.functions {
        if let Some((ref reachable, _)) = liveness
            && !reachable.contains(&func.id)
        {
            continue;
        }
        ctx.emit_function(func, ir_module, func_id_offset);
    }

    let mut thunk_entries: Vec<(u32, String)> = Vec::new();
    for func in &ir_module.functions {
        if let Some((_, ref indirect)) = liveness
            && !indirect.contains(&func.id)
        {
            continue;
        }
        if !func.is_specialized
            && func.return_type == IrType::Dyn
            && func.param_types.iter().all(|&t| t == IrType::Dyn)
        {
            let thunk_sym = format!("{}thunk_{}", ctx.sym_prefix, func.id.0);
            ctx.emit_thunk(func, &thunk_sym);
            thunk_entries.push((func.id.0 + func_id_offset, thunk_sym));
        }
    }

    let _ = writeln!(
        ctx.body,
        "define void @{sym_prefix}register_thunks() {{\nentry:"
    );
    for (fid, tsym) in &thunk_entries {
        let _ = writeln!(
            ctx.body,
            "  call void @pyc_rt_register_fn(i32 {fid}, ptr @{tsym})"
        );
    }
    ctx.body.push_str("  ret void\n}\n\n");

    let entry_sym = ctx.fn_sym(ir_module.entry);
    let _ = writeln!(
        ctx.body,
        "define i64 @{sym_prefix}entry() {{\nentry:\n  %r = call i64 @{entry_sym}()\n  ret i64 %r\n}}\n"
    );

    ctx.finish(&triple, &[])
}

/// Emits LLVM IR for `ir_module` and compiles it to an ELF object via `clang -O3 -march=native -c`.
pub fn compile_ir_to_llvm_object(
    ir_module: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
    capture_ir: bool,
) -> Result<CompiledLlvmObject, String> {
    compile_ir_to_llvm_object_ex(
        ir_module,
        main_file,
        main_pkg,
        sub_modules,
        capture_ir,
        &LlvmStartupConfig::default(),
    )
}

/// Emits LLVM IR with startup flags / bundled assets and compiles it via `clang -O3 -c`.
pub fn compile_ir_to_llvm_object_ex(
    ir_module: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
    capture_ir: bool,
    config: &LlvmStartupConfig,
) -> Result<CompiledLlvmObject, String> {
    let ll_text = emit_llvm_ir_ex(ir_module, main_file, main_pkg, sub_modules, config);
    compile_ll_text_to_object(ll_text, capture_ir, config)
}

/// Emits LLVM IR for an AOT sub-module and compiles it via `clang -O3 -c`.
pub fn compile_sub_module_llvm_object_ex(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    capture_ir: bool,
    config: &LlvmStartupConfig,
) -> Result<CompiledLlvmObject, String> {
    let ll_text = emit_sub_module_llvm_ir(ir_module, sym_prefix, func_id_offset, config);
    compile_ll_text_to_object(ll_text, capture_ir, config)
}
