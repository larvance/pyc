//! Standalone single-file executable bundler (`pyc bundle`).
//!
//! Compiles an entry script plus all discovered project/venv/pure-Python modules, embeds optional
//! static data assets (`--asset <src[:dest]>`), and links strictly against `libpyc_runtime.a` so
//! the output binary has ZERO dependency on `libpyc_runtime.so` or `libpython`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use pyc_codegen::{AotOptions, BundledAsset, CodegenBackend, RuntimeStartupFlags};
use pyc_linker::{LinkOptions, build_project_executable};
use pyc_source::PythonVersion;

pub(crate) fn cmd_bundle(args: &[String]) -> ExitCode {
    let mut aot = AotOptions::default();
    let mut file: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut venv_dir: Option<PathBuf> = None;
    let mut search_paths: Vec<PathBuf> = Vec::new();
    let mut extra_modules: Vec<String> = Vec::new();
    let mut asset_specs: Vec<String> = Vec::new();
    let mut isolated = false;
    let mut unbuffered = false;
    let mut universal = false;

    let mut i = 0usize;
    while i < args.len() {
        match crate::opt_flags::try_parse_opt_flag(&mut aot, args, &mut i) {
            Ok(true) => {
                i += 1;
                continue;
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
            Ok(false) => {}
        }
        match args[i].as_str() {
            "-h" | "--help" => {
                print_bundle_usage();
                return ExitCode::SUCCESS;
            }
            "-o" | "--output" => {
                i += 1;
                let Some(o) = args.get(i) else {
                    eprintln!("error: -o requires an output path");
                    return ExitCode::from(2);
                };
                output = Some(PathBuf::from(o));
            }
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a Python version");
                    return ExitCode::from(2);
                };
                match v.parse::<PythonVersion>() {
                    Ok(ver) => aot.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--backend" => {
                i += 1;
                let Some(b) = args.get(i) else {
                    eprintln!("error: --backend requires cranelift|llvm");
                    return ExitCode::from(2);
                };
                match b.as_str() {
                    "cranelift" => aot.backend = CodegenBackend::Cranelift,
                    "llvm" => aot.backend = CodegenBackend::Llvm,
                    other => {
                        eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                        return ExitCode::from(2);
                    }
                }
            }
            a if a.starts_with("--backend=") => match &a["--backend=".len()..] {
                "cranelift" => aot.backend = CodegenBackend::Cranelift,
                "llvm" => aot.backend = CodegenBackend::Llvm,
                other => {
                    eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                    return ExitCode::from(2);
                }
            },
            "--venv" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --venv requires a directory");
                    return ExitCode::from(2);
                };
                venv_dir = Some(PathBuf::from(v));
            }
            "-I" => isolated = true,
            "-u" => unbuffered = true,
            "--universal" => universal = true,
            "--reproducible" => aot.reproducible = true,
            "-g" | "--debug-info" => aot.debug_info = true,
            "-O" => aot.optimize_level = aot.optimize_level.saturating_add(1).min(2),
            "-OO" => aot.optimize_level = 2,
            "--search-path" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --search-path requires a directory");
                    return ExitCode::from(2);
                };
                search_paths.push(PathBuf::from(p));
            }
            "--include-module" => {
                i += 1;
                let Some(m) = args.get(i) else {
                    eprintln!("error: --include-module requires a module name");
                    return ExitCode::from(2);
                };
                extra_modules.push(m.clone());
            }
            "--asset" => {
                i += 1;
                let Some(spec) = args.get(i) else {
                    eprintln!("error: --asset requires <path> or <src:dest>");
                    return ExitCode::from(2);
                };
                asset_specs.push(spec.clone());
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option '{other}' for `pyc bundle`");
                return ExitCode::from(2);
            }
            path => file = Some(PathBuf::from(path)),
        }
        i += 1;
    }

    let Some(entry) = file else {
        eprintln!("error: missing entry Python file for `pyc bundle`");
        print_bundle_usage();
        return ExitCode::from(2);
    };

    let mut assets = Vec::new();
    for spec in &asset_specs {
        if let Err(e) = collect_asset(spec, &mut assets) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(ref vd) = venv_dir {
        assets.extend(pyc_linker::packaging::collect_venv_bundle_assets(vd));
    }

    let out_exe = output.unwrap_or_else(|| {
        let stem = entry
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("app_bundle");
        PathBuf::from(format!("{stem}_standalone"))
    });

    if universal {
        return run_universal_bundle(&entry, &out_exe, aot);
    }

    let startup_flags = RuntimeStartupFlags {
        optimize: aot.optimize_level,
        isolated,
        unbuffered,
        frozen: true,
    };

    let link_opts = LinkOptions {
        aot,
        search_paths,
        bundle_static: true,
        extra_modules,
        assets,
        startup_flags,
        venv_dir,
        ..LinkOptions::default()
    };

    let t0 = Instant::now();
    match build_project_executable(&entry, &out_exe, &link_opts) {
        Ok(report) => {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "bundled '{}' ({} module(s), {} asset(s), static runtime) in {:.1} ms",
                report.exe_path.display(),
                report.sub_modules.len() + 1,
                report.bundled_assets,
                elapsed_ms
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_universal_bundle(entry: &Path, out_path: &Path, base_aot: AotOptions) -> ExitCode {
    let source_bytes = match fs::read(entry) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: failed to read '{}': {e}", entry.display());
            return ExitCode::FAILURE;
        }
    };
    let mod_name = entry
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("__main__");
    let mut aot_arm = base_aot.clone();
    aot_arm.source_path = Some(entry.to_path_buf());
    aot_arm.target_triple = Some("aarch64-apple-darwin".to_owned());

    let mut aot_x64 = base_aot;
    aot_x64.source_path = Some(entry.to_path_buf());
    aot_x64.target_triple = Some("x86_64-apple-darwin".to_owned());

    let t0 = Instant::now();
    let ir = match pyc_codegen::frontend_to_ir(mod_name, &source_bytes, aot_arm.clone()) {
        Ok(ir) => ir,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let entry_str = entry.display().to_string();
    let arm_obj =
        match pyc_codegen::compile_main_object_with_backend(&ir, &entry_str, "", &[], &aot_arm) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("error: arm64 Mach-O compilation failed: {e}");
                return ExitCode::FAILURE;
            }
        };
    let x64_obj =
        match pyc_codegen::compile_main_object_with_backend(&ir, &entry_str, "", &[], &aot_x64) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("error: x86_64 Mach-O compilation failed: {e}");
                return ExitCode::FAILURE;
            }
        };
    let fat = match pyc_codegen::write_macho_universal_fat(&[
        (
            pyc_sys::TargetArch::AArch64,
            arm_obj.object_bytes.as_slice(),
        ),
        (pyc_sys::TargetArch::X86_64, x64_obj.object_bytes.as_slice()),
    ]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = fs::write(out_path, &fat) {
        eprintln!(
            "error: failed to write universal Mach-O output '{}': {e}",
            out_path.display()
        );
        return ExitCode::FAILURE;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "bundled universal Mach-O '{}' (arm64 + x86_64, {} bytes) in {:.1} ms",
        out_path.display(),
        fat.len(),
        elapsed_ms
    );
    ExitCode::SUCCESS
}

fn collect_asset(spec: &str, out: &mut Vec<BundledAsset>) -> Result<(), String> {
    let (src_str, dest_override) = match spec.split_once(':') {
        Some((s, d)) if !d.is_empty() => (s, Some(d)),
        _ => (spec, None),
    };
    let src = Path::new(src_str);
    if src.is_file() {
        let bytes =
            fs::read(src).map_err(|e| format!("failed to read asset '{}': {e}", src.display()))?;
        let name = dest_override
            .map(str::to_owned)
            .or_else(|| src.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| src_str.to_owned());
        out.push(BundledAsset { name, bytes });
        Ok(())
    } else if src.is_dir() {
        let base_dest = dest_override
            .map(str::to_owned)
            .or_else(|| src.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        collect_dir_assets(src, &base_dest, out)
    } else {
        Err(format!("asset path does not exist: '{}'", src.display()))
    }
}

fn collect_dir_assets(dir: &Path, prefix: &str, out: &mut Vec<BundledAsset>) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("failed to read asset dir '{}': {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();
    for p in entries {
        let fname = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let rel = if prefix.is_empty() {
            fname
        } else {
            format!("{prefix}/{fname}")
        };
        if p.is_dir() {
            collect_dir_assets(&p, &rel, out)?;
        } else if p.is_file() {
            let bytes =
                fs::read(&p).map_err(|e| format!("failed to read asset '{}': {e}", p.display()))?;
            out.push(BundledAsset { name: rel, bytes });
        }
    }
    Ok(())
}

fn print_bundle_usage() {
    eprintln!(
        "\
USAGE:
    pyc bundle [OPTIONS] <ENTRY.py>

OPTIONS:
    -o, --output <PATH>        Output standalone executable path
    --asset <SRC[:DEST]>       Embed a file or directory (accessible via `import pyc_bundle`)
    --include-module <MOD>     Explicitly include a module in the standalone binary
    --venv <DIR>               Discover site-packages from a PEP 405 virtual environment
    --search-path <DIR>        Add an extra module search path
    --backend cranelift|llvm   Native codegen backend (default: cranelift)
    --opt-tier=0|1|2|3         Optimization tier: 0=none, 1=default, 2=aggressive, 3=max
    --static-errors=off|warn|error  Compile-time sure error detection
    --universal                Emit Apple Universal Mach-O fat binary (arm64 + x86_64)
    -O / -OO                   Strip asserts / docstrings (`__debug__ = False`)
    -g, --debug-info           Emit DWARF v4 `.debug_line` / `.debug_info` sections
    -u                         Unbuffered stdout/stderr
    -I                         Isolated mode (ignore PYTHONPATH and cwd)"
    );
}
