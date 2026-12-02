//! Clang/LLVM 18 compilation driver for object emission, optimized IR, and target assembly.

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_ir::IrModule;

use crate::config::{
    CompiledLlvmObject, LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig, LlvmSubModuleSpec,
    resolve_llvm_triple,
};
use crate::filter::{filter_assembly, filter_llvm_ir};
use crate::{emit_llvm_ir_ex, emit_sub_module_llvm_ir};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Emits LLVM IR (`Lowered` / `Optimized`) or native target assembly (`Assembly`) for an IR module,
/// applying optional `--fn` function slicing and `--no-decls` filtering.
#[allow(clippy::too_many_arguments)]
pub fn emit_llvm_stage(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
    is_main: bool,
    config: &LlvmStartupConfig,
    stage: LlvmEmitStage,
    filter: &LlvmFilterOptions,
) -> Result<String, String> {
    let ll_text = if is_main {
        emit_llvm_ir_ex(ir_module, main_file, main_pkg, sub_modules, config)
    } else {
        emit_sub_module_llvm_ir(ir_module, sym_prefix, func_id_offset, config)
    };

    match stage {
        LlvmEmitStage::Lowered => Ok(filter_llvm_ir(
            &ll_text, ir_module, sym_prefix, is_main, filter,
        )),
        LlvmEmitStage::Optimized | LlvmEmitStage::Assembly => {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_dir = std::env::temp_dir();
            let ll_path = tmp_dir.join(format!("pyc_emit_{}_{seq}.ll", std::process::id()));
            let out_ext = if stage == LlvmEmitStage::Optimized {
                "opt.ll"
            } else {
                "s"
            };
            let out_path = tmp_dir.join(format!("pyc_emit_{}_{seq}.{out_ext}", std::process::id()));

            std::fs::write(&ll_path, &ll_text)
                .map_err(|e| format!("failed to write LLVM IR {}: {e}", ll_path.display()))?;

            let clang = std::env::var("PYC_CLANG").unwrap_or_else(|_| "clang".to_owned());
            let mut cmd = Command::new(&clang);
            cmd.arg("-O3").arg("-S").arg("-Wno-override-module");
            if stage == LlvmEmitStage::Optimized {
                cmd.arg("-emit-llvm");
            }
            configure_clang_target_and_debug(&mut cmd, config);
            let out = cmd
                .arg(&ll_path)
                .arg("-o")
                .arg(&out_path)
                .output()
                .map_err(|e| format!("failed to invoke `{clang}` for LLVM emission: {e}"))?;

            let _ = std::fs::remove_file(&ll_path);
            if !out.status.success() {
                let _ = std::fs::remove_file(&out_path);
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(format!(
                    "LLVM emission (`{clang} -O3 -S`) failed (status {}):\n{stderr}",
                    out.status
                ));
            }

            let emitted = std::fs::read_to_string(&out_path).map_err(|e| {
                format!(
                    "failed to read emitted LLVM output {}: {e}",
                    out_path.display()
                )
            })?;
            let _ = std::fs::remove_file(&out_path);

            if stage == LlvmEmitStage::Optimized {
                Ok(filter_llvm_ir(
                    &emitted, ir_module, sym_prefix, is_main, filter,
                ))
            } else {
                Ok(filter_assembly(
                    &emitted, ir_module, sym_prefix, is_main, filter,
                ))
            }
        }
    }
}

/// Compiles textual LLVM IR to a relocatable native object via `clang -O3 -c`.
pub(crate) fn compile_ll_text_to_object(
    ll_text: String,
    capture_ir: bool,
    config: &LlvmStartupConfig,
) -> Result<CompiledLlvmObject, String> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir();
    let ll_path = tmp_dir.join(format!("pyc_llvm_{}_{seq}.ll", std::process::id()));
    let obj_path = tmp_dir.join(format!("pyc_llvm_{}_{seq}.o", std::process::id()));

    std::fs::write(&ll_path, &ll_text)
        .map_err(|e| format!("failed to write LLVM IR {}: {e}", ll_path.display()))?;

    let clang = std::env::var("PYC_CLANG").unwrap_or_else(|_| "clang".to_owned());
    let mut cmd = Command::new(&clang);
    cmd.arg("-O3").arg("-c").arg("-Wno-override-module");
    configure_clang_target_and_debug(&mut cmd, config);
    let out = cmd
        .arg(&ll_path)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .map_err(|e| format!("failed to invoke `{clang}` for --backend llvm: {e}"))?;

    let _ = std::fs::remove_file(&ll_path);
    if !out.status.success() {
        let _ = std::fs::remove_file(&obj_path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "LLVM backend (`{clang} -O3 -c`) failed (status {}):\n{stderr}",
            out.status
        ));
    }

    let object_bytes = std::fs::read(&obj_path)
        .map_err(|e| format!("failed to read LLVM object {}: {e}", obj_path.display()))?;
    let _ = std::fs::remove_file(&obj_path);

    Ok(CompiledLlvmObject {
        object_bytes,
        llvm_ir: if capture_ir { Some(ll_text) } else { None },
    })
}

fn configure_clang_target_and_debug(cmd: &mut Command, config: &LlvmStartupConfig) {
    if config.target_triple.is_some() {
        let triple = resolve_llvm_triple(config.target_triple.as_deref());
        cmd.arg(format!("--target={triple}"));
    } else {
        cmd.arg("-march=native");
    }
    if config.debug_info {
        cmd.arg("-g");
        if pyc_sys::TargetSpec::resolve(config.target_triple.as_deref())
            .is_ok_and(|s| s.os == pyc_sys::TargetOs::Windows)
        {
            cmd.arg("-gcodeview");
        }
    }
}
