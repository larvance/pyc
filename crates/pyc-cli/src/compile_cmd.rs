//! Compiler/execution CLI subcommands (`dump-ir`, `build`, `run`).

#[allow(unused_imports)]
use super::*;

pub(super) fn cmd_dump_ir(args: &[String]) -> ExitCode {
    let mut opts = AotOptions::default();
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match crate::opt_flags::try_parse_opt_flag(&mut opts, args, &mut i) {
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
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--trace" => opts.trace = true,
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    opts.source_path = Some(PathBuf::from(path));
    let mod_name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("module");

    match frontend_to_ir(mod_name, &bytes, opts) {
        Ok(ir) => {
            print!("{}", dump_module(&ir));
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

pub(super) fn cmd_build(args: &[String]) -> ExitCode {
    let mut opts = AotOptions::default();
    let mut file: Option<&str> = None;
    let mut output: Option<PathBuf> = None;
    let mut venv_dir: Option<PathBuf> = None;
    let mut emit = EmitKinds::default();
    let mut isolated = false;
    let mut unbuffered = false;
    let mut jobs: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match crate::opt_flags::try_parse_opt_flag(&mut opts, args, &mut i) {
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
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--trace" => opts.trace = true,
            "-O" => opts.optimize_level = opts.optimize_level.saturating_add(1).min(2),
            "-OO" => opts.optimize_level = 2,
            "-g" | "--debug-info" => opts.debug_info = true,
            "-u" => unbuffered = true,
            "-I" => isolated = true,
            "-j" | "--jobs" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: -j/--jobs requires a positive integer");
                    return ExitCode::from(2);
                };
                let Ok(n) = val.parse::<usize>() else {
                    eprintln!("error: invalid --jobs value '{val}'");
                    return ExitCode::from(2);
                };
                jobs = Some(n.max(1));
            }
            arg if arg.starts_with("--jobs=") => {
                let val = &arg["--jobs=".len()..];
                let Ok(n) = val.parse::<usize>() else {
                    eprintln!("error: invalid --jobs value '{val}'");
                    return ExitCode::from(2);
                };
                jobs = Some(n.max(1));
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
            "--emit-clif" => {
                opts.emit_clif = true;
                emit.clif = true;
            }
            "--emit-llvm" => emit.llvm = true,
            "--emit" => {
                i += 1;
                let Some(spec) = args.get(i) else {
                    eprintln!("error: --emit requires ir,clif,llvm,llvm-opt,asm");
                    return ExitCode::from(2);
                };
                if let Err(e) = emit.parse_into(spec) {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
            arg if arg.starts_with("--emit=") => {
                if let Err(e) = emit.parse_into(&arg["--emit=".len()..]) {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
            "--target" => {
                i += 1;
                let Some(t) = args.get(i) else {
                    eprintln!("error: --target requires a target triple");
                    return ExitCode::from(2);
                };
                opts.target_triple = Some(t.clone());
            }
            arg if arg.starts_with("--target=") => {
                opts.target_triple = Some(arg["--target=".len()..].to_owned());
            }
            "--reproducible" => opts.reproducible = true,
            "--backend" => {
                i += 1;
                let Some(b) = args.get(i) else {
                    eprintln!("error: --backend requires cranelift|llvm");
                    return ExitCode::from(2);
                };
                match b.as_str() {
                    "cranelift" => opts.backend = pyc_codegen::CodegenBackend::Cranelift,
                    "llvm" => opts.backend = pyc_codegen::CodegenBackend::Llvm,
                    other => {
                        eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--instrument" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --instrument requires an output .pycprof path");
                    return ExitCode::from(2);
                };
                opts.pgo_instrument = Some(PathBuf::from(p));
            }
            "--pgo" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --pgo requires a .pycprof path");
                    return ExitCode::from(2);
                };
                opts.pgo_use = Some(PathBuf::from(p));
            }
            arg if arg.starts_with("--pgo=") => {
                opts.pgo_use = Some(PathBuf::from(&arg["--pgo=".len()..]));
            }
            arg if arg.starts_with("--instrument=") => {
                opts.pgo_instrument = Some(PathBuf::from(&arg["--instrument=".len()..]));
            }
            arg if arg.starts_with("--backend=") => match &arg["--backend=".len()..] {
                "cranelift" => opts.backend = pyc_codegen::CodegenBackend::Cranelift,
                "llvm" => opts.backend = pyc_codegen::CodegenBackend::Llvm,
                other => {
                    eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                    return ExitCode::from(2);
                }
            },
            "-o" | "--output" => {
                i += 1;
                let Some(o) = args.get(i) else {
                    eprintln!("error: -o requires an output path");
                    return ExitCode::from(2);
                };
                output = Some(PathBuf::from(o));
            }
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let mod_name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("a.out");
    let out_exe = output.unwrap_or_else(|| PathBuf::from(mod_name));

    let startup_flags = RuntimeStartupFlags {
        optimize: opts.optimize_level,
        isolated,
        unbuffered,
        frozen: false,
    };
    let link_opts = LinkOptions {
        aot: opts,
        startup_flags,
        venv_dir,
        emit,
        jobs,
        ..LinkOptions::default()
    };

    let t0 = Instant::now();
    match build_project_executable(Path::new(path), &out_exe, &link_opts) {
        Ok(report) => {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "built '{}' ({} module(s), {} compiled, {} cached) in {:.1} ms",
                report.exe_path.display(),
                report.sub_modules.len() + 1,
                report.compiled_count,
                report.cache_hits,
                elapsed_ms
            );
            for ef in &report.emitted_files {
                eprintln!("emitted {}", ef.display());
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

pub(super) fn cmd_run(args: &[String]) -> ExitCode {
    let mut opts = AotOptions::default();
    let mut file: Option<&str> = None;
    let mut script_args: Vec<String> = Vec::new();
    let mut venv_dir: Option<PathBuf> = None;
    let mut isolated = false;
    let mut unbuffered = false;

    let mut i = 0;
    while i < args.len() {
        match crate::opt_flags::try_parse_opt_flag(&mut opts, args, &mut i) {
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
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--trace" => opts.trace = true,
            "-O" => opts.optimize_level = opts.optimize_level.saturating_add(1).min(2),
            "-OO" => opts.optimize_level = 2,
            "-g" | "--debug-info" => opts.debug_info = true,
            "-u" => unbuffered = true,
            "-I" => isolated = true,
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
            "--backend" => {
                i += 1;
                let Some(b) = args.get(i) else {
                    eprintln!("error: --backend requires cranelift|llvm");
                    return ExitCode::from(2);
                };
                match b.as_str() {
                    "cranelift" => opts.backend = pyc_codegen::CodegenBackend::Cranelift,
                    "llvm" => opts.backend = pyc_codegen::CodegenBackend::Llvm,
                    other => {
                        eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--pgo" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --pgo requires a .pycprof path");
                    return ExitCode::from(2);
                };
                opts.pgo_use = Some(PathBuf::from(p));
            }
            arg if arg.starts_with("--pgo=") => {
                opts.pgo_use = Some(PathBuf::from(&arg["--pgo=".len()..]));
            }
            arg if arg.starts_with("--backend=") => match &arg["--backend=".len()..] {
                "cranelift" => opts.backend = pyc_codegen::CodegenBackend::Cranelift,
                "llvm" => opts.backend = pyc_codegen::CodegenBackend::Llvm,
                other => {
                    eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                    return ExitCode::from(2);
                }
            },
            path => {
                file = Some(path);
                script_args.extend_from_slice(&args[i + 1..]);
                break;
            }
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let mod_name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("pyc_run");

    let tmp_exe = env::temp_dir().join(format!("pyc_run_{}_{mod_name}", std::process::id()));
    let startup_flags = RuntimeStartupFlags {
        optimize: opts.optimize_level,
        isolated,
        unbuffered,
        frozen: false,
    };
    let link_opts = LinkOptions {
        aot: opts,
        startup_flags,
        venv_dir: venv_dir.clone(),
        ..LinkOptions::default()
    };
    if let Err(err) = build_project_executable(Path::new(path), &tmp_exe, &link_opts) {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }

    let mut cmd = Command::new(&tmp_exe);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.arg0(path);
    }
    cmd.args(&script_args);
    if let Some(ref vd) = venv_dir {
        cmd.env("PYC_VENV", vd);
    }
    let status = cmd.status();
    let _ = fs::remove_file(&tmp_exe);

    match status {
        Ok(st) => ExitCode::from(u8::try_from(st.code().unwrap_or(1)).unwrap_or(1)),
        Err(e) => {
            eprintln!("error: failed to execute compiled binary: {e}");
            ExitCode::FAILURE
        }
    }
}
