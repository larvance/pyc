//! `pyc bindgen`: generate native C/C++ bindings from headers.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use pyc_bindgen::{BindgenOptions, generate_bindings, generate_cpp_bindings};

/// Runs `pyc bindgen <header.h>... -l <lib> [-I dir] [-D X] [-o outdir] [--module name] [--c++ [--std c++17] [--instantiate Spec]] [--stub file.pyi]`.
pub(crate) fn cmd_bindgen(args: &[String]) -> ExitCode {
    let mut opts = BindgenOptions::default();
    let mut out_dir = PathBuf::from(".");
    let mut extern_c_only = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let take = |i: &mut usize, flag: &str| -> Option<String> {
            *i += 1;
            let v = args.get(*i).cloned();
            if v.is_none() {
                eprintln!("error: {flag} requires a value");
            }
            v
        };
        match arg {
            "-l" | "--lib" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.library = v;
            }
            "-I" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.include_dirs.push(PathBuf::from(v));
            }
            "-D" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.defines.push(v);
            }
            "-o" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                out_dir = PathBuf::from(v);
            }
            "--module" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.module_name = v;
            }
            "--prefix" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.prefix = Some(v);
            }
            "--only" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.only.extend(v.split(',').map(str::to_owned));
            }
            "--std" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.cpp_std = Some(v);
                opts.cplusplus = true;
            }
            "--instantiate" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.instantiations.extend(
                    v.split(';')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty()),
                );
                opts.cplusplus = true;
            }
            "--stub" => {
                let Some(v) = take(&mut i, arg) else {
                    return ExitCode::from(2);
                };
                opts.stub_files.push(PathBuf::from(v));
            }
            "--c++" => opts.cplusplus = true,
            "--extern-c-only" => extern_c_only = true,
            "--follow-includes" => opts.follow_includes = true,
            other if other.starts_with("-I") => {
                opts.include_dirs.push(PathBuf::from(&other[2..]));
            }
            other if other.starts_with("-D") => opts.defines.push(other[2..].to_owned()),
            other if other.starts_with('-') => {
                eprintln!("error: unknown bindgen option '{other}'");
                return ExitCode::from(2);
            }
            other => opts.headers.push(PathBuf::from(other)),
        }
        i += 1;
    }
    if opts.module_name.is_empty() {
        opts.module_name = opts
            .headers
            .first()
            .and_then(|h| h.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "bindings".to_owned());
    }

    let module = opts.module_name.clone();
    let pyc_dir = out_dir.join("pyc");
    let ctypes_dir = out_dir.join("ctypes");
    for dir in [&pyc_dir, &ctypes_dir] {
        if let Err(e) = fs::create_dir_all(dir) {
            eprintln!("error: cannot create {}: {e}", dir.display());
            return ExitCode::from(1);
        }
    }

    if opts.cplusplus && !extern_c_only {
        opts.shim_out_dir = Some(out_dir.join("shim"));
        let generated = match generate_cpp_bindings(&opts) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let outputs = [
            (
                pyc_dir.join(format!("{module}.py")),
                &generated.pyc_module_src,
            ),
            (pyc_dir.join(format!("{module}.pyi")), &generated.pyi_src),
            (
                ctypes_dir.join(format!("{module}.py")),
                &generated.ctypes_module_src,
            ),
        ];
        for (path, text) in outputs {
            if let Err(e) = fs::write(&path, text) {
                eprintln!("error: cannot write {}: {e}", path.display());
                return ExitCode::from(1);
            }
            println!("wrote {}", path.display());
        }
        if let Some(so) = &generated.shim_so_path {
            println!("compiled C++ shim {}", so.display());
        }
        println!(
            "bound {} classes, {} enums, {} functions; skipped {}",
            generated.classes.len(),
            generated.enums.len(),
            generated.functions.len(),
            generated.skipped.len()
        );
        for s in &generated.skipped {
            println!("  skipped {}: {}", s.name, s.reason);
        }
        return ExitCode::SUCCESS;
    }

    let generated = match generate_bindings(&opts) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let outputs = [
        (
            pyc_dir.join(format!("{module}.py")),
            &generated.pyc_module_src,
        ),
        (pyc_dir.join(format!("{module}.pyi")), &generated.pyi_src),
        (
            ctypes_dir.join(format!("{module}.py")),
            &generated.ctypes_module_src,
        ),
    ];
    for (path, text) in outputs {
        if let Err(e) = fs::write(&path, text) {
            eprintln!("error: cannot write {}: {e}", path.display());
            return ExitCode::from(1);
        }
        println!("wrote {}", path.display());
    }
    println!(
        "bound {} functions, skipped {}",
        generated.functions.len(),
        generated.skipped.len()
    );
    for s in &generated.skipped {
        println!("  skipped {}: {}", s.name, s.reason);
    }
    ExitCode::SUCCESS
}
