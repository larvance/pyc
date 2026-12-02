//! Phase 40 — `pyc pip` Packaging, Wheel & Virtual Environment CLI (`wheel_cmd.rs`).
//!
//! Supports:
//! - `pyc pip tags [--python 3.14]` — display prioritized PEP 425 wheel compatibility tags
//! - `pyc pip venv <DIR> [--python 3.14]` — create a fresh PEP 405 virtual environment
//! - `pyc pip list [--venv <DIR>]` — list installed `.dist-info` distributions
//! - `pyc pip install [--venv <DIR>] [-e <LOCAL_DIR>] [<WHEEL.whl>|<SPEC>...]` —
//!   installs local PEP 427 `.whl` wheels & PEP 660 editable packages directly in pure Rust,
//!   or delegates live PyPI specs/sdists to `uv pip` / `python3.14 -m pip` with `VIRTUAL_ENV`,
//!   `PYC_INCLUDE_DIR=<include/pyc_capi>`, `CFLAGS`, `CXXFLAGS`, and `CC`/`CXX` configured!

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use pyc_cc::capi_include_dir;
use pyc_linker::packaging::{
    create_venv_layout, host_arch, host_os, install_editable_into_venv, install_wheel_into_venv,
    list_venv_distributions, supported_wheel_tags,
};
use pyc_source::PythonVersion;

pub(crate) fn cmd_pip(args: &[String]) -> ExitCode {
    let Some(sub) = args.first().map(String::as_str) else {
        print_pip_usage();
        return ExitCode::from(2);
    };
    let rest = &args[1..];
    match sub {
        "-h" | "--help" | "help" => {
            print_pip_usage();
            ExitCode::SUCCESS
        }
        "tags" => cmd_pip_tags(rest),
        "venv" => cmd_pip_venv(rest),
        "list" => cmd_pip_list(rest),
        "install" => cmd_pip_install(rest),
        _ => {
            // Delegate unrecognized pip subcommands (e.g. `show`, `freeze`, `uninstall`) cleanly.
            delegate_to_external_pip(None, args)
        }
    }
}

fn print_pip_usage() {
    eprintln!(
        "\
pyc pip — PEP 425/427/517/660 wheel & virtual environment manager

USAGE:
    pyc pip tags [--python 3.14] [--arch x86_64|aarch64] [--os linux|macos|windows]
    pyc pip venv <DIR> [--python 3.14]
    pyc pip list [--venv <DIR>]
    pyc pip install [--venv <DIR>] [-e <PROJECT_DIR>] [<WHEEL.whl>|<PKG_SPEC>...]"
    );
}

fn resolve_target_venv(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    for var in ["PYC_VENV", "VIRTUAL_ENV"] {
        if let Ok(val) = env::var(var)
            && !val.is_empty()
        {
            return Some(PathBuf::from(val));
        }
    }
    None
}

fn cmd_pip_tags(args: &[String]) -> ExitCode {
    let mut py_ver = PythonVersion::LATEST;
    let mut arch = host_arch().to_owned();
    let mut os = host_os().to_owned();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--python" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --python requires a version");
                    return ExitCode::from(2);
                };
                match v.parse::<PythonVersion>() {
                    Ok(ver) => py_ver = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--arch" => {
                i += 1;
                let Some(a) = args.get(i) else {
                    eprintln!("error: --arch requires a value");
                    return ExitCode::from(2);
                };
                arch = a.clone();
            }
            "--os" => {
                i += 1;
                let Some(o) = args.get(i) else {
                    eprintln!("error: --os requires a value");
                    return ExitCode::from(2);
                };
                os = o.clone();
            }
            other => {
                eprintln!("error: unknown option '{other}' for `pyc pip tags`");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    for tag in supported_wheel_tags(py_ver, &arch, &os) {
        println!("{tag}");
    }
    ExitCode::SUCCESS
}

fn cmd_pip_venv(args: &[String]) -> ExitCode {
    let mut py_ver = PythonVersion::LATEST;
    let mut target: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--python" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --python requires a version");
                    return ExitCode::from(2);
                };
                match v.parse::<PythonVersion>() {
                    Ok(ver) => py_ver = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option '{other}' for `pyc pip venv`");
                return ExitCode::from(2);
            }
            dir => target = Some(PathBuf::from(dir)),
        }
        i += 1;
    }
    let Some(dir) = target else {
        eprintln!("error: `pyc pip venv` requires a target directory");
        return ExitCode::from(2);
    };
    match create_venv_layout(&dir, py_ver) {
        Ok(sp) => {
            println!(
                "created PEP 405 venv at {} ({})",
                dir.display(),
                sp.display()
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_pip_list(args: &[String]) -> ExitCode {
    let mut explicit_venv: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--venv" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --venv requires a directory");
                    return ExitCode::from(2);
                };
                explicit_venv = Some(PathBuf::from(d));
            }
            a if a.starts_with("--venv=") => {
                explicit_venv = Some(PathBuf::from(&a["--venv=".len()..]));
            }
            other => {
                eprintln!("error: unknown option '{other}' for `pyc pip list`");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let Some(venv) = resolve_target_venv(explicit_venv.as_deref()) else {
        eprintln!("error: no virtual environment specified (pass --venv <DIR> or set VIRTUAL_ENV)");
        return ExitCode::from(2);
    };
    let dists = list_venv_distributions(&venv);
    for (name, version) in dists {
        println!("{name}=={version}");
    }
    ExitCode::SUCCESS
}

fn cmd_pip_install(args: &[String]) -> ExitCode {
    let mut explicit_venv: Option<PathBuf> = None;
    let mut py_ver = PythonVersion::LATEST;
    let mut editable_dirs: Vec<PathBuf> = Vec::new();
    let mut local_wheels: Vec<PathBuf> = Vec::new();
    let mut external_specs: Vec<String> = Vec::new();
    let mut force_delegate = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--venv" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --venv requires a directory");
                    return ExitCode::from(2);
                };
                explicit_venv = Some(PathBuf::from(d));
            }
            a if a.starts_with("--venv=") => {
                explicit_venv = Some(PathBuf::from(&a["--venv=".len()..]));
            }
            "--python" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --python requires a version");
                    return ExitCode::from(2);
                };
                match v.parse::<PythonVersion>() {
                    Ok(ver) => py_ver = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "-e" | "--editable" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: -e/--editable requires a project directory");
                    return ExitCode::from(2);
                };
                editable_dirs.push(PathBuf::from(d));
            }
            "--delegate" => force_delegate = true,
            spec => {
                let p = Path::new(spec);
                if !force_delegate
                    && p.is_file()
                    && p.extension().and_then(|e| e.to_str()) == Some("whl")
                {
                    local_wheels.push(p.to_path_buf());
                } else {
                    external_specs.push(spec.to_owned());
                }
            }
        }
        i += 1;
    }

    let Some(venv) = resolve_target_venv(explicit_venv.as_deref()) else {
        eprintln!("error: no virtual environment specified (pass --venv <DIR> or set VIRTUAL_ENV)");
        return ExitCode::from(2);
    };

    if force_delegate
        || (!external_specs.is_empty() && local_wheels.is_empty() && editable_dirs.is_empty())
    {
        let mut forward = vec!["install".to_owned()];
        for e in &editable_dirs {
            forward.push("-e".to_owned());
            forward.push(e.to_string_lossy().into_owned());
        }
        for w in &local_wheels {
            forward.push(w.to_string_lossy().into_owned());
        }
        forward.extend(external_specs);
        return delegate_to_external_pip(Some(&venv), &forward);
    }

    for whl in &local_wheels {
        match install_wheel_into_venv(whl, &venv, py_ver, None) {
            Ok(rep) => {
                println!(
                    "installed {}=={} ({} file(s)) into {}",
                    rep.distribution,
                    rep.version,
                    rep.files_written,
                    rep.site_packages.display()
                );
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    for dir in &editable_dirs {
        match install_editable_into_venv(dir, &venv, py_ver) {
            Ok(rep) => {
                println!(
                    "installed editable {}=={} (PEP 660) into {}",
                    rep.distribution,
                    rep.version,
                    rep.site_packages.display()
                );
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if !external_specs.is_empty() {
        let mut forward = vec!["install".to_owned()];
        forward.extend(external_specs);
        return delegate_to_external_pip(Some(&venv), &forward);
    }

    ExitCode::SUCCESS
}

/// Builds the environment configured for `uv pip` / `pip` sdist compilation against `pyc-capi`
/// (`VIRTUAL_ENV`, `PYC_INCLUDE_DIR`, `CFLAGS`, `CXXFLAGS`, `CC`, `CXX`).
pub(crate) fn configure_pip_command(cmd: &mut Command, venv: Option<&Path>) {
    if let Some(vd) = venv {
        cmd.env("VIRTUAL_ENV", vd);
    }
    if let Some(inc) = capi_include_dir() {
        let inc_s = inc.to_string_lossy().into_owned();
        cmd.env("PYC_INCLUDE_DIR", &inc_s);
        let flag = format!("-I{inc_s}");
        let cflags = env::var("CFLAGS")
            .map(|c| format!("{c} {flag}"))
            .unwrap_or_else(|_| flag.clone());
        let cxxflags = env::var("CXXFLAGS")
            .map(|c| format!("{c} {flag}"))
            .unwrap_or(flag);
        cmd.env("CFLAGS", cflags);
        cmd.env("CXXFLAGS", cxxflags);
    }
    if env::var("CC").is_err() {
        cmd.env("CC", "cc");
    }
    if env::var("CXX").is_err() {
        cmd.env("CXX", "c++");
    }
}

fn delegate_to_external_pip(venv: Option<&Path>, pip_args: &[String]) -> ExitCode {
    // Prefer `uv pip` when available, otherwise `<python3.14> -m pip`.
    let has_uv = Command::new("uv")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());

    let mut cmd = if has_uv {
        let mut c = Command::new("uv");
        c.arg("pip");
        c
    } else {
        let py = if Path::new("/usr/bin/python3.14").is_file() {
            "/usr/bin/python3.14"
        } else {
            "python3"
        };
        let mut c = Command::new(py);
        c.args(["-m", "pip"]);
        c
    };
    configure_pip_command(&mut cmd, venv);
    cmd.args(pip_args);
    match cmd.status() {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(st) => ExitCode::from(u8::try_from(st.code().unwrap_or(1)).unwrap_or(1)),
        Err(e) => {
            eprintln!("error: failed to launch external pip/uv: {e}");
            ExitCode::FAILURE
        }
    }
}
