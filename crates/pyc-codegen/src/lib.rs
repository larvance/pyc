//! Phase 5 AOT Native Backend (`pyc-codegen`): end-to-end Python source -> AST -> Semantic Analysis
//! -> SSA IR -> Monomorphic Specialization & Unboxing -> Cranelift Native ELF `.o` -> Linked Native Executable.

pub mod dwarf;
pub mod lower_clif;
pub mod macos;
pub mod windows;

pub use macos::{MACHO_FAT_MAGIC, MacOsLinkPlan, build_macos_link_plan, write_macho_universal_fat};
pub use windows::{
    CrossSysrootPlan, WindowsLinkPlan, build_cross_sysroot_plan, build_windows_link_plan,
    generate_msvc_def_file,
};

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

pub use pyc_codegen_llvm::{
    LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig, LlvmSubModuleSpec,
    compile_ir_to_llvm_object_ex, compile_sub_module_llvm_object_ex, emit_llvm_stage,
    emit_sub_module_llvm_ir,
};
use pyc_ir::{IrModule, NativeStubTable, lower_module_with_trace, verify_module};
use pyc_opt::{optimize_module, optimize_module_with_pgo};
use pyc_parser::{ParseOptions, parse_bytes};
use pyc_pgo::PgoProfile;
use pyc_sema::analyze;
use pyc_source::PythonVersion;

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
        file_name,
        &src_text,
        &parsed.module,
        &parsed.interner,
        &sema,
        &options.native_stubs,
        options.optimize_level,
        options.trace,
    );
    ir.fast_i64 = options.fast_i64;
    verify_module(&ir).map_err(|e| format!("pre-opt IR verify error: {}", e.join("; ")))?;

    if options.optimize {
        if let Some(ref prof_path) = options.pgo_use {
            let prof = PgoProfile::load_file(prof_path)?;
            optimize_module_with_pgo(&mut ir, None, Some(&prof));
        } else if let Some(ref inst_path) = options.pgo_instrument {
            let inst_str = inst_path.to_string_lossy();
            optimize_module_with_pgo(&mut ir, Some(&inst_str), None);
        } else {
            optimize_module(&mut ir);
        }
        verify_module(&ir).map_err(|e| format!("post-opt IR verify error: {}", e.join("; ")))?;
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

fn search_runtime_lib(names: &[&str], env_var: &str) -> Result<PathBuf, String> {
    // 1. Explicit override via env var.
    if let Ok(explicit) = std::env::var(env_var) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Ok(p);
        }
    }

    // 2. Sibling of current binary (`target/release/` or `target/debug/` or `target/*/deps/`).
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for &lib_name in names {
            let direct = dir.join(lib_name);
            if direct.is_file() {
                return Ok(direct);
            }
            if let Some(parent) = dir.parent() {
                let up = parent.join(lib_name);
                if up.is_file() {
                    return Ok(up);
                }
            }
        }
    }

    // 3. Workspace target directories relative to `CARGO_MANIFEST_DIR` or cwd.
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Some(ws) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        roots.push(ws.to_path_buf());
    }
    for root in roots {
        for profile in ["release", "debug"] {
            for &lib_name in names {
                let candidate = root.join("target").join(profile).join(lib_name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    Err(format!(
        "could not locate {} (build it with `cargo build -p pyc-runtime` or set {env_var})",
        names.join(" or ")
    ))
}

/// Locates the host shared runtime library (`libpyc_runtime.so` / `libpyc_runtime.dylib` / `pyc_runtime.dll`)
/// or static archive (`libpyc_runtime.a` / `pyc_runtime.lib`).
pub fn find_runtime_staticlib() -> Result<PathBuf, String> {
    let host = pyc_sys::TargetSpec::host();
    let shared = host.runtime_lib_filename(false);
    let archive = host.runtime_lib_filename(true);
    let names = [shared.as_str(), archive.as_str()];
    search_runtime_lib(&names, "PYC_RT_LIB")
}

/// Strictly locates the host static archive (`libpyc_runtime.a` / `pyc_runtime.lib`) for self-contained
/// `pyc bundle` binaries with zero shared runtime dependency.
pub fn find_runtime_static_archive() -> Result<PathBuf, String> {
    let host = pyc_sys::TargetSpec::host();
    let archive = host.runtime_lib_filename(true);
    let names = [archive.as_str()];
    search_runtime_lib(&names, "PYC_RT_STATIC_LIB")
}

fn find_exe_in_path(names: &[&str]) -> bool {
    let Ok(path_env) = std::env::var("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_env) {
        for &name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return true;
            }
        }
    }
    false
}

/// Detects the fastest available linker (`mold` -> `lld` -> `None` for system `cc` default).
/// Honors the `PYC_LINKER` environment override (`mold`, `lld`, `ld`/`default`/`bfd`).
pub fn detect_fast_linker() -> Option<&'static str> {
    if let Ok(raw) = std::env::var("PYC_LINKER") {
        let norm = raw.trim().to_ascii_lowercase();
        return match norm.as_str() {
            "mold" => Some("mold"),
            "lld" | "ld.lld" => Some("lld"),
            "ld" | "bfd" | "default" | "none" => None,
            _ => None,
        };
    }
    static DETECTED: OnceLock<Option<&'static str>> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        if find_exe_in_path(&["mold", "ld.mold"]) {
            Some("mold")
        } else if find_exe_in_path(&["ld.lld", "lld"]) {
            Some("lld")
        } else {
            None
        }
    })
}

/// Returns the human-readable linker selected by [`detect_fast_linker`] (`"mold"`, `"lld"`, or `"default"`).
pub fn detected_linker_name() -> &'static str {
    detect_fast_linker().unwrap_or("default")
}

/// Links one or more compiled native object files against the runtime library into a standalone executable.
pub fn link_objects(
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
) -> Result<(), String> {
    link_objects_with_options(object_paths, runtime_lib, output_exe, false)
}

fn invoke_cc_link(
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
    reproducible: bool,
    fuse_ld: Option<&str>,
) -> Result<std::process::Output, String> {
    let host = pyc_sys::TargetSpec::host();
    let mut cmd = Command::new("cc");
    if let Some(ld) = fuse_ld {
        cmd.arg(format!("-fuse-ld={ld}"));
    }
    for p in object_paths {
        cmd.arg(p);
    }
    cmd.arg(runtime_lib);
    if runtime_lib
        .extension()
        .is_some_and(|e| e == host.shared_lib_ext())
        && let Some(parent) = runtime_lib.parent()
    {
        for flag in host.linker_rpath_flags(&parent.display().to_string()) {
            cmd.arg(flag);
        }
    }
    if export_dynamic {
        for flag in host.linker_export_dynamic_flags() {
            cmd.arg(flag);
        }
    }
    if reproducible && host.os == pyc_sys::TargetOs::Linux {
        cmd.arg("-Wl,--build-id=none");
    }
    cmd.arg("-o").arg(output_exe);
    match host.os {
        pyc_sys::TargetOs::Linux => {
            cmd.arg("-lm").arg("-lpthread").arg("-ldl");
        }
        pyc_sys::TargetOs::MacOs => {
            cmd.arg("-lm").arg("-lpthread");
        }
        pyc_sys::TargetOs::Windows => {}
    }
    cmd.output()
        .map_err(|e| format!("failed to invoke system linker `cc`: {e}"))
}

/// Links compiled object files with optional symbol export (`export_dynamic`) and optional
/// deterministic linking (`reproducible`: strips linker build-id variance).
pub fn link_objects_ex(
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
    reproducible: bool,
) -> Result<(), String> {
    if let Some(fast_ld) = detect_fast_linker() {
        let out = invoke_cc_link(
            object_paths,
            runtime_lib,
            output_exe,
            export_dynamic,
            reproducible,
            Some(fast_ld),
        )?;
        if out.status.success() {
            return Ok(());
        }
        // Gracefully fall back to system default linker if `-fuse-ld=<fast_ld>` is unsupported by `cc`.
    }
    let out = invoke_cc_link(
        object_paths,
        runtime_lib,
        output_exe,
        export_dynamic,
        reproducible,
        None,
    )?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("linker failed (status {}):\n{stderr}", out.status));
    }
    Ok(())
}

/// Links compiled ELF `.o` files with optional `-Wl,--export-dynamic` (for static bundled executables
/// that may still `dlopen` clean-room `pyc-capi` native extensions at runtime) and automatic
/// fast-linker selection (`mold` -> `lld` -> `cc` fallback).
pub fn link_objects_with_options(
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
) -> Result<(), String> {
    link_objects_ex(object_paths, runtime_lib, output_exe, export_dynamic, false)
}

/// Links compiled ELF object bytes against `libpyc_runtime.{so,a}` into a standalone native executable.
pub fn link_executable(
    object_bytes: &[u8],
    runtime_lib: &Path,
    output_exe: &Path,
) -> Result<(), String> {
    let obj_path = output_exe.with_extension("pyc.o");
    std::fs::write(&obj_path, object_bytes)
        .map_err(|e| format!("failed to write object file {}: {e}", obj_path.display()))?;
    let res = link_objects(&[obj_path.as_path()], runtime_lib, output_exe);
    let _ = std::fs::remove_file(&obj_path);
    res
}

/// End-to-end AOT compilation from Python source bytes to a standalone native ELF executable!
pub fn build_executable_from_bytes(
    module_name: &str,
    source_bytes: &[u8],
    output_exe: &Path,
    mut options: AotOptions,
) -> Result<BuildReport, String> {
    if options.reproducible
        && let Some(ref sp) = options.source_path
        && let Some(fname) = sp.file_name()
    {
        options.source_path = Some(PathBuf::from(fname));
    }
    let ir = frontend_to_ir(module_name, source_bytes, options.clone())?;
    let compiled = compile_main_object_with_backend(&ir, "", "", &[], &options)?;
    let rt_lib = find_runtime_staticlib()?;
    let obj_path = output_exe.with_extension("pyc.o");
    std::fs::write(&obj_path, &compiled.object_bytes)
        .map_err(|e| format!("failed to write object file {}: {e}", obj_path.display()))?;
    let res = link_objects_ex(
        &[obj_path.as_path()],
        &rt_lib,
        output_exe,
        false,
        options.reproducible,
    );
    let _ = std::fs::remove_file(&obj_path);
    res?;
    Ok(BuildReport {
        ir,
        clif_ir: compiled.clif_ir,
        exe_path: output_exe.to_path_buf(),
    })
}
