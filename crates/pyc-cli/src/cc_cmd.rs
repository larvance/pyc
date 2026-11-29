//! `pyc cc`: Cython frontend, HPy/C-API recompilation and dual-entry kernel extraction.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use pyc_cc::{CompileRequest, compile_extension, translate_pyx};

/// Runs `pyc cc <file.pyx|file.c> [-o outdir] [--module m] [-I dir] [-D X] [--no-extract]
/// [--no-compile]`.
pub(crate) fn cmd_cc(args: &[String]) -> ExitCode {
    let mut req = CompileRequest {
        extract: true,
        out_dir: PathBuf::from("."),
        ..CompileRequest::default()
    };
    let mut file: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let value = |i: &mut usize| -> Option<String> {
            *i += 1;
            let v = args.get(*i).cloned();
            if v.is_none() {
                eprintln!("error: {arg} requires a value");
            }
            v
        };
        match arg {
            "-o" => {
                let Some(v) = value(&mut i) else {
                    return ExitCode::from(2);
                };
                req.out_dir = PathBuf::from(v);
            }
            "--module" => {
                let Some(v) = value(&mut i) else {
                    return ExitCode::from(2);
                };
                req.module = Some(v);
            }
            "-I" => {
                let Some(v) = value(&mut i) else {
                    return ExitCode::from(2);
                };
                req.include_dirs.push(PathBuf::from(v));
            }
            "-D" => {
                let Some(v) = value(&mut i) else {
                    return ExitCode::from(2);
                };
                req.defines.push(v);
            }
            "--no-extract" => req.extract = false,
            "--no-compile" => req.no_compile = true,
            other if other.starts_with('-') => {
                eprintln!("error: unknown cc option '{other}'");
                return ExitCode::from(2);
            }
            other => file = Some(PathBuf::from(other)),
        }
        i += 1;
    }
    let Some(file) = file else {
        eprintln!("error: pyc cc requires a <file.pyx|file.c> argument");
        return ExitCode::from(2);
    };
    req.source = file.clone();

    if file.extension().is_some_and(|e| e == "pyx") {
        let src = match fs::read_to_string(&file) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", file.display());
                return ExitCode::from(1);
            }
        };
        let out = match translate_pyx(&src) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("error: {}: {e}", file.display());
                return ExitCode::from(1);
            }
        };
        if let Err(e) = fs::create_dir_all(&req.out_dir) {
            eprintln!("error: cannot create {}: {e}", req.out_dir.display());
            return ExitCode::from(1);
        }
        let stem = req
            .module
            .clone()
            .or_else(|| file.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "module".to_owned());
        let target = req.out_dir.join(format!("{stem}.py"));
        if let Err(e) = fs::write(&target, &out.python) {
            eprintln!("error: cannot write {}: {e}", target.display());
            return ExitCode::from(1);
        }
        println!(
            "wrote {} ({} typed function(s): {})",
            target.display(),
            out.typed_functions.len(),
            out.typed_functions.join(", ")
        );
        return ExitCode::SUCCESS;
    }

    match compile_extension(&req) {
        Ok(out) => {
            println!("module {} ({:?} ABI)", out.module, out.abi);
            if let Some(so) = &out.so_path {
                println!("wrote {}", so.display());
            }
            if let Some(stub) = &out.stub_path {
                println!("wrote {}", stub.display());
            }
            if let Some(ex) = &out.extraction {
                for e in &ex.entries {
                    println!(
                        "  unboxed {} -> {} ({})",
                        e.py_name,
                        e.symbol,
                        e.signature()
                    );
                }
                for s in &ex.skipped {
                    println!("  boxed-only {}: {}", s.name, s.reason);
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
