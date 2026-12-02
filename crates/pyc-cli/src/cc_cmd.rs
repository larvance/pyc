//! `pyc cc`: Cython frontend, HPy/C-API recompilation and dual-entry kernel extraction.

use std::path::PathBuf;
use std::process::ExitCode;

use pyc_cc::{CompileRequest, PyxCompileRequest, compile_extension, compile_pyx};

/// Runs `pyc cc <file.pyx|file.c> [-o outdir] [--module m] [-I dir] [-D X] [-l lib] [--no-extract]
/// [--no-compile]`.
pub(crate) fn cmd_cc(args: &[String]) -> ExitCode {
    let mut req = CompileRequest {
        extract: true,
        out_dir: PathBuf::from("."),
        ..CompileRequest::default()
    };
    let mut libraries: Vec<String> = Vec::new();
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
            "-l" | "--lib" => {
                let Some(v) = value(&mut i) else {
                    return ExitCode::from(2);
                };
                libraries.push(v);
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
        let pyx_req = PyxCompileRequest {
            source_path: Some(file.clone()),
            source_text: None,
            module_name: req.module.clone(),
            out_dir: req.out_dir.clone(),
            include_dirs: req.include_dirs.clone(),
            defines: req.defines.clone(),
            libraries,
            compile_c_shim: !req.no_compile,
        };
        let out = match compile_pyx(&pyx_req) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("error: {}: {e}", file.display());
                return ExitCode::from(1);
            }
        };
        println!(
            "wrote {} (direct IR fns: {}, C99 shim fns: {}, cdef classes: {}, prange fns: {})",
            out.python_path.display(),
            out.direct_ir_functions.len(),
            out.c_shim_functions.len(),
            out.cdef_classes.len(),
            out.prange_functions.len(),
        );
        if let Some(so) = &out.c_shim_so {
            println!("compiled C99 shim {}", so.display());
        }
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
