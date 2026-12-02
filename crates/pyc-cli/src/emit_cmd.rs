//! Phase 21 — `pyc dump-llvm` CLI driver for inspecting lowered LLVM 18 IR, post-`-O3`
//! optimized LLVM IR, and native target assembly across single-file and multi-module projects.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use pyc_codegen::{
    AotOptions, CodegenBackend, LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig,
    LlvmSubModuleSpec, RuntimeStartupFlags, emit_llvm_stage,
};
use pyc_linker::{LinkOptions, lower_project_ir};
use pyc_source::PythonVersion;

pub(crate) fn cmd_dump_llvm(args: &[String]) -> ExitCode {
    let mut aot = AotOptions {
        backend: CodegenBackend::Llvm,
        ..AotOptions::default()
    };
    let mut stage = LlvmEmitStage::Lowered;
    let mut filter = LlvmFilterOptions::default();
    let mut all_modules = false;
    let mut out_path: Option<PathBuf> = None;
    let mut venv_dir: Option<PathBuf> = None;
    let mut isolated = false;
    let mut file: Option<&str> = None;

    let mut i = 0;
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
                print_dump_llvm_usage();
                return ExitCode::SUCCESS;
            }
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_str(v) {
                    Ok(ver) => aot.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--stage" => {
                i += 1;
                let Some(s) = args.get(i) else {
                    eprintln!("error: --stage requires lowered|opt|asm");
                    return ExitCode::from(2);
                };
                match parse_stage(s) {
                    Ok(st) => stage = st,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            arg if arg.starts_with("--stage=") => match parse_stage(&arg["--stage=".len()..]) {
                Ok(st) => stage = st,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--fn" => {
                i += 1;
                let Some(name) = args.get(i) else {
                    eprintln!("error: --fn requires a function name");
                    return ExitCode::from(2);
                };
                filter.fn_filter = Some(name.clone());
            }
            arg if arg.starts_with("--fn=") => {
                filter.fn_filter = Some(arg["--fn=".len()..].to_owned());
            }
            "--no-decls" => filter.strip_decls = true,
            "--all-modules" => all_modules = true,
            "-O" => aot.optimize_level = aot.optimize_level.saturating_add(1).min(2),
            "-OO" => aot.optimize_level = 2,
            "-g" | "--debug-info" => aot.debug_info = true,
            "-I" => isolated = true,
            "--pgo" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --pgo requires a .pycprof path");
                    return ExitCode::from(2);
                };
                aot.pgo_use = Some(PathBuf::from(p));
            }
            arg if arg.starts_with("--pgo=") => {
                aot.pgo_use = Some(PathBuf::from(&arg["--pgo=".len()..]));
            }
            "--target" => {
                i += 1;
                let Some(t) = args.get(i) else {
                    eprintln!("error: --target requires a target triple");
                    return ExitCode::from(2);
                };
                aot.target_triple = Some(t.clone());
            }
            arg if arg.starts_with("--target=") => {
                aot.target_triple = Some(arg["--target=".len()..].to_owned());
            }
            "--venv" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --venv requires a directory");
                    return ExitCode::from(2);
                };
                venv_dir = Some(PathBuf::from(d));
            }
            arg if arg.starts_with("--venv=") => {
                venv_dir = Some(PathBuf::from(&arg["--venv=".len()..]));
            }
            "-o" | "--output" => {
                i += 1;
                let Some(o) = args.get(i) else {
                    eprintln!("error: -o requires a file or directory path");
                    return ExitCode::from(2);
                };
                out_path = Some(PathBuf::from(o));
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option '{other}' for dump-llvm");
                print_dump_llvm_usage();
                return ExitCode::from(2);
            }
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file for dump-llvm");
        print_dump_llvm_usage();
        return ExitCode::from(2);
    };

    let startup_flags = RuntimeStartupFlags {
        optimize: aot.optimize_level,
        isolated,
        unbuffered: false,
        frozen: false,
    };
    let link_opts = LinkOptions {
        aot: aot.clone(),
        startup_flags,
        venv_dir,
        ..LinkOptions::default()
    };

    let project = match lower_project_ir(Path::new(path), &link_opts) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let llvm_specs: Vec<LlvmSubModuleSpec> = project
        .sub_modules
        .iter()
        .map(|sm| LlvmSubModuleSpec {
            module_name: sm.spec.module_name.clone(),
            file_path: sm.spec.file_path.clone(),
            package: sm.spec.package.clone(),
            sym_prefix: sm.spec.sym_prefix.clone(),
        })
        .collect();
    let llvm_cfg = LlvmStartupConfig {
        optimize: aot.optimize_level,
        isolated,
        unbuffered: false,
        frozen: false,
        debug_info: aot.debug_info,
        assets: Vec::new(),
        target_triple: aot.target_triple.clone(),
    };

    let main_text = match emit_llvm_stage(
        &project.main_ir,
        "pyc_main_",
        0,
        &project.main_file_str,
        &project.encoded_pkg,
        &llvm_specs,
        true,
        &llvm_cfg,
        stage,
        &filter,
    ) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let stage_ext = match stage {
        LlvmEmitStage::Lowered => "ll",
        LlvmEmitStage::Optimized => "opt.ll",
        LlvmEmitStage::Assembly => "s",
    };

    if all_modules {
        if let Some(ref dir) = out_path {
            if let Err(e) = std::fs::create_dir_all(dir) {
                eprintln!(
                    "error: failed to create output directory '{}': {e}",
                    dir.display()
                );
                return ExitCode::FAILURE;
            }
            let main_out = dir.join(format!("__main__.{stage_ext}"));
            if let Err(e) = std::fs::write(&main_out, &main_text) {
                eprintln!("error: failed to write '{}': {e}", main_out.display());
                return ExitCode::FAILURE;
            }
            eprintln!("wrote {}", main_out.display());
            for sm in &project.sub_modules {
                let sub_text = match emit_llvm_stage(
                    &sm.ir,
                    &sm.spec.sym_prefix,
                    sm.spec.func_id_offset,
                    "",
                    "",
                    &[],
                    false,
                    &llvm_cfg,
                    stage,
                    &filter,
                ) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let stem = sm.spec.module_name.replace('.', "_");
                let sub_out = dir.join(format!("{stem}.{stage_ext}"));
                if let Err(e) = std::fs::write(&sub_out, &sub_text) {
                    eprintln!("error: failed to write '{}': {e}", sub_out.display());
                    return ExitCode::FAILURE;
                }
                eprintln!("wrote {}", sub_out.display());
            }
        } else {
            let banner = if stage == LlvmEmitStage::Assembly {
                "#"
            } else {
                ";"
            };
            println!("{banner} === module: __main__ ===");
            print!("{main_text}");
            for sm in &project.sub_modules {
                let sub_text = match emit_llvm_stage(
                    &sm.ir,
                    &sm.spec.sym_prefix,
                    sm.spec.func_id_offset,
                    "",
                    "",
                    &[],
                    false,
                    &llvm_cfg,
                    stage,
                    &filter,
                ) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                println!("\n{banner} === module: {} ===", sm.spec.module_name);
                print!("{sub_text}");
            }
        }
        return ExitCode::SUCCESS;
    }

    if let Some(ref dst) = out_path {
        let target_file = if dst.is_dir() {
            dst.join(format!("__main__.{stage_ext}"))
        } else {
            dst.clone()
        };
        if let Err(e) = std::fs::write(&target_file, &main_text) {
            eprintln!("error: failed to write '{}': {e}", target_file.display());
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {}", target_file.display());
    } else {
        print!("{main_text}");
    }

    ExitCode::SUCCESS
}

fn parse_stage(s: &str) -> Result<LlvmEmitStage, String> {
    match s {
        "lowered" | "llvm" => Ok(LlvmEmitStage::Lowered),
        "opt" | "optimized" | "llvm-opt" => Ok(LlvmEmitStage::Optimized),
        "asm" | "assembly" => Ok(LlvmEmitStage::Assembly),
        other => Err(format!(
            "unknown --stage '{other}' (expected lowered|opt|asm)"
        )),
    }
}

fn parse_version_str(val: &str) -> Result<PythonVersion, String> {
    let mut parts = val.split('.');
    let major: u8 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("invalid Python version '{val}'"))?;
    let minor: u8 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("invalid Python version '{val}'"))?;
    PythonVersion::from_tuple(major, minor)
        .ok_or_else(|| format!("unsupported Python version '{val}' (supported: 3.0..=3.14)"))
}

fn print_dump_llvm_usage() {
    eprintln!(
        "\
USAGE:
    pyc dump-llvm [OPTIONS] <FILE.py>

OPTIONS:
    --stage lowered|opt|asm  Emit pre-Clang LLVM IR (default), post-Clang -O3 IR, or target asm
    --fn <NAME>              Slice output to matching Python function(s) (includes specialized clones)
    --no-decls               Omit runtime extern declarations from LLVM IR output
    --all-modules            Emit all reachable project modules (writes per-module files with -o <DIR>)
    --opt-tier=0|1|2|3       Optimization tier: 0=none, 1=default, 2=aggressive heuristics, 3=max
    --opt-heuristics         Alias for --opt-tier=2
    --f<pass> / --fno-<pass> Toggle global-opt, const-eval, container-sroa, fast-builtins, clean-codegen
    --static-errors=off|warn|error  Zero-false-positive compile-time error detection (--warn-type-errors, --strict-types)
    --no-opt                 Disable pyc-opt specialization/unboxing before LLVM lowering
    -O / -OO                 Enable Python optimization level 1 or 2
    -g / --debug-info        Include LLVM DWARF debug metadata (!DICompileUnit / !DILocation)
    --fast-i64               Use unchecked wrapping 64-bit integer arithmetic
    --pgo <FILE.pycprof>     Apply PGO profile before LLVM lowering
    --target <TRIPLE>        Override LLVM target triple (e.g. aarch64-unknown-linux-gnu)
    --venv <DIR>             Resolve imports from PEP 405 virtual environment
    -o <FILE|DIR>            Write output to file (or directory when --all-modules is set)"
    );
}
