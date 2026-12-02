//! Phase 5 AOT Native Backend (`pyc-codegen`): end-to-end Python source -> AST -> Semantic Analysis
//! -> SSA IR -> Monomorphic Specialization & Unboxing -> Cranelift Native ELF `.o` -> Linked Native Executable.

pub mod dwarf;
use std::path::PathBuf;

pub mod clif;
pub mod link;
pub use clif as lower_clif;
pub mod macos;
pub mod windows;

pub use macos::{MACHO_FAT_MAGIC, MacOsLinkPlan, build_macos_link_plan, write_macho_universal_fat};
pub use windows::{
    CrossSysrootPlan, WindowsLinkPlan, build_cross_sysroot_plan, build_windows_link_plan,
    generate_msvc_def_file,
};

pub use pyc_codegen_llvm::{
    LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig, LlvmSubModuleSpec,
    compile_ir_to_llvm_object_ex, compile_sub_module_llvm_object_ex, emit_llvm_stage,
    emit_sub_module_llvm_ir,
};
use pyc_ir::{IrModule, NativeStubTable, lower_module_with_trace, verify_module};
use pyc_opt::optimize_module_with_config;
pub use pyc_opt::{OptConfig, OptTier, StaticDiagnostic, StaticErrorMode};
use pyc_parser::{ParseOptions, parse_bytes};
use pyc_pgo::PgoProfile;
use pyc_sema::analyze;
use pyc_source::PythonVersion;

pub use link::{
    build_executable_from_bytes, detect_fast_linker, detected_linker_name,
    find_runtime_static_archive, find_runtime_staticlib, link_executable, link_objects,
    link_objects_ex, link_objects_with_options,
};
pub use lower_clif::{
    AotModuleSpec, BundledAsset, CompiledIrHandles, CompiledObject, RuntimeStartupFlags,
    compile_ir_into_module, compile_ir_into_module_ex, compile_ir_to_object,
    compile_multi_main_object, compile_multi_main_object_ex, compile_multi_main_object_for_target,
    compile_sub_module_object, compile_sub_module_object_ex, compile_sub_module_object_for_target,
};

/// Native code generation backend selectable via `--backend cranelift|llvm`.
#[derive(Copy, Clone, Default, Eq, PartialEq, Debug)]
pub enum CodegenBackend {
    /// Fast ~100 ms default native backend via Cranelift.
    #[default]
    Cranelift,
    /// Release-tier LLVM `-O3 -march=native` backend via `pyc-codegen-llvm`.
    Llvm,
}

/// End-to-end AOT compilation options.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct AotOptions {
    /// Target Python language version (defaults to Python 3.14).
    pub version: PythonVersion,
    /// Enable Phase 4+ static type inference, specialization, unboxing, SROA, and loop/buffer opts.
    pub optimize: bool,
    /// CPython optimization level (`0` = default, `1` = `-O` strip asserts/`__debug__=False`, `2` = `-OO` also strip docstrings).
    pub optimize_level: u8,
    /// Composable compiler optimization tier, per-heuristic flags, and static error policy.
    pub opt_config: OptConfig,
    /// True when compiling an imported sub-module or JIT snippet (preserves all module global exports).
    pub is_sub_module: bool,
    /// Emit DWARF v4 `.debug_line` / `.debug_info` sections (`-g`).
    pub debug_info: bool,
    /// Force full line/frame tracing & `FrameLayout` emission across all functions (`--trace`).
    pub trace: bool,
    /// Optional real source file path recorded into `IrModule.file_name` for tracebacks and DWARF.
    pub source_path: Option<PathBuf>,
    /// Capture textual Cranelift CLIF or LLVM IR in [`BuildReport`].
    pub emit_clif: bool,
    /// Opt-in unchecked wrapping 64-bit integer arithmetic (`--fast-i64`). False by default (100% sound BigInt overflow deopt).
    pub fast_i64: bool,
    /// Native backend (`Cranelift` default, or `Llvm` via `--backend llvm`).
    pub backend: CodegenBackend,
    /// Optional Phase 15 PGO instrumentation output `.pycprof` path (`--instrument <path>`).
    pub pgo_instrument: Option<PathBuf>,
    /// Optional Phase 15 PGO profile input `.pycprof` path (`--pgo <path>`).
    pub pgo_use: Option<PathBuf>,
    /// Project-wide native stub table (built by the linker) enabling cross-module direct native
    /// calls into `pyc bindgen` stub modules.
    pub native_stubs: std::sync::Arc<NativeStubTable>,
    /// Optional explicit LLVM target triple (`--target <triple>`).
    pub target_triple: Option<String>,
    /// Strip build-directory paths & non-deterministic linker build-ids (`--reproducible`).
    pub reproducible: bool,
}

impl Default for AotOptions {
    fn default() -> Self {
        Self {
            version: PythonVersion::Py314,
            optimize: true,
            optimize_level: 0,
            opt_config: OptConfig::default(),
            is_sub_module: false,
            debug_info: false,
            trace: false,
            source_path: None,
            emit_clif: false,
            fast_i64: false,
            backend: CodegenBackend::Cranelift,
            pgo_instrument: None,
            pgo_use: None,
            native_stubs: std::sync::Arc::new(NativeStubTable::default()),
            target_triple: None,
            reproducible: false,
        }
    }
}

/// Summary returned by [`build_executable_from_bytes`].
#[derive(Clone, Debug)]
pub struct BuildReport {
    pub ir: IrModule,
    pub clif_ir: Option<String>,
    pub exe_path: PathBuf,
}

/// Compiles Python source bytes through Phases 1–4 (+ optional PGO) into verified [`IrModule`].
pub fn frontend_to_ir(
    module_name: &str,
    source_bytes: &[u8],
    options: AotOptions,
) -> Result<IrModule, String> {
    let parsed = parse_bytes(source_bytes, ParseOptions::for_version(options.version));
    if parsed.has_errors() {
        let msgs: Vec<String> = parsed
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.message.clone())
            .collect();
        return Err(format!("syntax error(s):\n{}", msgs.join("\n")));
    }

    let sema = analyze(&parsed.module, &parsed.interner);
    if sema.has_errors() {
        let msgs: Vec<String> = sema
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.message.clone())
            .collect();
        return Err(format!("semantic error(s):\n{}", msgs.join("\n")));
    }

    let file_name = if let Some(ref sp) = options.source_path {
        sp.to_string_lossy().into_owned()
    } else if module_name.ends_with(".py") {
        module_name.to_owned()
    } else {
        format!("{module_name}.py")
    };
    let src_text = String::from_utf8_lossy(source_bytes);
    let mut ir = lower_module_with_trace(
        module_name,
        file_name.clone(),
        &src_text,
        &parsed.module,
        &parsed.interner,
        &sema,
        &options.native_stubs,
        options.optimize_level,
        options.trace,
    );
    ir.fast_i64 = options.fast_i64 || options.opt_config.fast_i64;
    ir.is_sub_module = options.is_sub_module;
    verify_module(&ir).map_err(|e| format!("pre-opt IR verify error: {}", e.join("; ")))?;

    let mut eff_cfg = options.opt_config.clone();
    if !options.optimize {
        eff_cfg.apply_tier(OptTier::None);
    }
    if options.fast_i64 {
        eff_cfg.fast_i64 = true;
    }

    let diagnostics: Vec<StaticDiagnostic> = if eff_cfg.tier != OptTier::None
        || eff_cfg.any_heuristics_enabled()
        || eff_cfg.static_errors != StaticErrorMode::Off
    {
        let diags = if let Some(ref prof_path) = options.pgo_use {
            let prof = PgoProfile::load_file(prof_path)?;
            optimize_module_with_config(&mut ir, None, Some(&prof), &eff_cfg)
        } else if let Some(ref inst_path) = options.pgo_instrument {
            let inst_str = inst_path.to_string_lossy();
            optimize_module_with_config(&mut ir, Some(&inst_str), None, &eff_cfg)
        } else {
            optimize_module_with_config(&mut ir, None, None, &eff_cfg)
        };
        verify_module(&ir).map_err(|e| format!("post-opt IR verify error: {}", e.join("; ")))?;
        diags
    } else {
        Vec::new()
    };

    match eff_cfg.static_errors {
        StaticErrorMode::Off => {}
        StaticErrorMode::Warn => {
            for d in &diagnostics {
                eprintln!("{}", d.format_with_file(&file_name, false));
            }
        }
        StaticErrorMode::Error => {
            if !diagnostics.is_empty() {
                let formatted: Vec<String> = diagnostics
                    .iter()
                    .map(|d| d.format_with_file(&file_name, true))
                    .collect();
                return Err(formatted.join("\n"));
            }
        }
    }

    Ok(ir)
}

/// Compiles `__main__` IR to native ELF `.o` bytes using the selected backend (`Cranelift` or `Llvm`).
pub fn compile_main_object_with_backend(
    main_ir: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[AotModuleSpec],
    options: &AotOptions,
) -> Result<CompiledObject, String> {
    let flags = RuntimeStartupFlags {
        optimize: options.optimize_level,
        ..RuntimeStartupFlags::default()
    };
    compile_main_object_with_config(
        main_ir,
        main_file,
        main_pkg,
        sub_modules,
        options,
        &flags,
        &[],
    )
}

/// Compiles `__main__` IR with explicit startup runtime flags, bundled assets, and optional DWARF `-g`.
pub fn compile_main_object_with_config(
    main_ir: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[AotModuleSpec],
    options: &AotOptions,
    flags: &RuntimeStartupFlags,
    assets: &[BundledAsset],
) -> Result<CompiledObject, String> {
    let eff_flags = RuntimeStartupFlags {
        optimize: flags.optimize.max(options.optimize_level),
        isolated: flags.isolated,
        unbuffered: flags.unbuffered,
        frozen: flags.frozen,
    };
    match effective_backend(options) {
        CodegenBackend::Cranelift => compile_multi_main_object_for_target(
            main_ir,
            main_file,
            main_pkg,
            sub_modules,
            options.emit_clif,
            options.debug_info,
            &eff_flags,
            assets,
            options.target_triple.as_deref(),
        ),
        CodegenBackend::Llvm => {
            let specs: Vec<LlvmSubModuleSpec> = sub_modules
                .iter()
                .map(|s| LlvmSubModuleSpec {
                    module_name: s.module_name.clone(),
                    file_path: s.file_path.clone(),
                    package: s.package.clone(),
                    sym_prefix: s.sym_prefix.clone(),
                })
                .collect();
            let llvm_cfg = LlvmStartupConfig {
                optimize: eff_flags.optimize,
                isolated: eff_flags.isolated,
                unbuffered: eff_flags.unbuffered,
                frozen: eff_flags.frozen,
                debug_info: options.debug_info,
                assets: assets
                    .iter()
                    .map(|a| (a.name.clone(), a.bytes.clone()))
                    .collect(),
                target_triple: options.target_triple.clone(),
            };
            let obj = compile_ir_to_llvm_object_ex(
                main_ir,
                main_file,
                main_pkg,
                &specs,
                options.emit_clif,
                &llvm_cfg,
            )?;
            Ok(CompiledObject {
                object_bytes: obj.object_bytes,
                clif_ir: obj.llvm_ir,
            })
        }
    }
}

fn effective_backend(options: &AotOptions) -> CodegenBackend {
    if options.backend == CodegenBackend::Cranelift
        && pyc_sys::TargetSpec::resolve(options.target_triple.as_deref()).is_ok_and(|s| {
            s.os == pyc_sys::TargetOs::Windows && s.arch == pyc_sys::TargetArch::AArch64
        })
    {
        // Upstream `cranelift-object 0.138` does not yet implement AArch64 COFF relocation
        // encodings; transparently route `aarch64-pc-windows-msvc` to LLVM COFF emission.
        CodegenBackend::Llvm
    } else {
        options.backend
    }
}

/// Compiles a sub-module IR (`without main()`) using the selected backend (`Cranelift` or `Llvm`).
pub fn compile_sub_module_object_with_backend(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    options: &AotOptions,
    capture_clif: bool,
) -> Result<CompiledObject, String> {
    match effective_backend(options) {
        CodegenBackend::Cranelift => compile_sub_module_object_for_target(
            ir_module,
            sym_prefix,
            func_id_offset,
            capture_clif,
            options.debug_info,
            options.target_triple.as_deref(),
        ),
        CodegenBackend::Llvm => {
            let llvm_cfg = LlvmStartupConfig {
                optimize: options.optimize_level,
                debug_info: options.debug_info,
                target_triple: options.target_triple.clone(),
                ..LlvmStartupConfig::default()
            };
            let obj = compile_sub_module_llvm_object_ex(
                ir_module,
                sym_prefix,
                func_id_offset,
                capture_clif,
                &llvm_cfg,
            )?;
            Ok(CompiledObject {
                object_bytes: obj.object_bytes,
                clif_ir: obj.llvm_ir,
            })
        }
    }
}
