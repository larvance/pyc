//! CPython drop-in CLI driver (`pyc [-O|-OO] [-u] [-I] [-g] [-V] [-c cmd | -m mod | script.py] [args...]`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

use pyc_codegen::{AotOptions, CodegenBackend, RuntimeStartupFlags};
use pyc_linker::{
    LinkOptions, build_project_executable, collect_search_paths, resolve_module_entry,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Prints CPython-compatible version string (`Python 3.14.0 (pyc ...)`).
pub(crate) fn print_version(verbose: bool) {
    if verbose {
        println!(
            "Python 3.14.0 (pyc {} AOT compiler, Cranelift + LLVM 18)",
            env!("CARGO_PKG_VERSION")
        );
    } else {
        println!("Python 3.14.0 (pyc {})", env!("CARGO_PKG_VERSION"));
    }
}

enum Target {
    Code(String),
    Module(String),
    Script(PathBuf, String),
}

/// Executes a CPython-style CLI invocation (`-c`, `-m`, `-O`, `-OO`, `-u`, `-I`, `-V`, `-g`, `<script.py>`).
pub(crate) fn cmd_python(args: &[String]) -> ExitCode {
    let mut optimize_level: u8 = 0;
    let mut isolated = false;
    let mut ignore_env = false;
    let mut unbuffered = false;
    let mut debug_info = false;
    let mut backend = CodegenBackend::Cranelift;
    let mut venv_dir: Option<PathBuf> = None;
    let mut target: Option<Target> = None;
    let mut script_args: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            i += 1;
            if let Some(script) = args.get(i) {
                target = Some(Target::Script(PathBuf::from(script), script.clone()));
                script_args.extend_from_slice(&args[i + 1..]);
            }
            break;
        }
        match arg {
            "-V" | "--version" => {
                print_version(false);
                return ExitCode::SUCCESS;
            }
            "-VV" => {
                print_version(true);
                return ExitCode::SUCCESS;
            }
            "--venv" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --venv requires a directory");
                    return ExitCode::from(2);
                };
                venv_dir = Some(PathBuf::from(d));
            }
            a if a.starts_with("--venv=") => {
                venv_dir = Some(PathBuf::from(&a["--venv=".len()..]));
            }
            "--backend" => {
                i += 1;
                let Some(b) = args.get(i) else {
                    eprintln!("error: --backend requires cranelift|llvm");
                    return ExitCode::from(2);
                };
                match parse_backend(b) {
                    Ok(bk) => backend = bk,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            a if a.starts_with("--backend=") => match parse_backend(&a["--backend=".len()..]) {
                Ok(bk) => backend = bk,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "-c" => {
                i += 1;
                let Some(code) = args.get(i) else {
                    eprintln!("Argument expected for the -c option");
                    return ExitCode::from(2);
                };
                target = Some(Target::Code(code.clone()));
                script_args.extend_from_slice(&args[i + 1..]);
                break;
            }
            "-m" => {
                i += 1;
                let Some(mod_name) = args.get(i) else {
                    eprintln!("Argument expected for the -m option");
                    return ExitCode::from(2);
                };
                target = Some(Target::Module(mod_name.clone()));
                script_args.extend_from_slice(&args[i + 1..]);
                break;
            }
            a if a.starts_with('-') && a.len() > 1 && !a.starts_with("--") => {
                // Parse clustered CPython short flags (`-Ou`, `-OO`, `-Iu`, `-c<code>`, `-m<mod>`).
                let chars: Vec<char> = a[1..].chars().collect();
                let mut j = 0usize;
                let mut stop = false;
                while j < chars.len() {
                    match chars[j] {
                        'O' => optimize_level = optimize_level.saturating_add(1).min(2),
                        'u' => unbuffered = true,
                        'I' => {
                            isolated = true;
                            ignore_env = true;
                        }
                        'E' => ignore_env = true,
                        'g' => debug_info = true,
                        'B' | 's' | 'S' | 'q' | 'P' => {}
                        'V' => {
                            let verbose = chars.get(j + 1) == Some(&'V');
                            print_version(verbose);
                            return ExitCode::SUCCESS;
                        }
                        'c' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            let code = if !rest.is_empty() {
                                rest
                            } else {
                                i += 1;
                                let Some(c) = args.get(i) else {
                                    eprintln!("Argument expected for the -c option");
                                    return ExitCode::from(2);
                                };
                                c.clone()
                            };
                            target = Some(Target::Code(code));
                            script_args.extend_from_slice(&args[i + 1..]);
                            stop = true;
                            break;
                        }
                        'm' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            let mod_name = if !rest.is_empty() {
                                rest
                            } else {
                                i += 1;
                                let Some(m) = args.get(i) else {
                                    eprintln!("Argument expected for the -m option");
                                    return ExitCode::from(2);
                                };
                                m.clone()
                            };
                            target = Some(Target::Module(mod_name));
                            script_args.extend_from_slice(&args[i + 1..]);
                            stop = true;
                            break;
                        }
                        unknown => {
                            eprintln!("Unknown option: -{unknown}");
                            return ExitCode::from(2);
                        }
                    }
                    j += 1;
                }
                if stop {
                    break;
                }
            }
            a if a.starts_with("--") => {
                eprintln!("Unknown option: {a}");
                return ExitCode::from(2);
            }
            script => {
                target = Some(Target::Script(PathBuf::from(script), script.to_owned()));
                script_args.extend_from_slice(&args[i + 1..]);
                break;
            }
        }
        i += 1;
    }

    let Some(target) = target else {
        eprintln!("error: missing script, -c <code>, or -m <module>");
        return ExitCode::from(2);
    };

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let work_dir = env::temp_dir().join(format!("pyc_cli_{pid}_{seq}"));
    if let Err(e) = fs::create_dir_all(&work_dir) {
        eprintln!("error: cannot create temp dir: {e}");
        return ExitCode::FAILURE;
    }

    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let eff_isolated = isolated || ignore_env;
    let startup_flags = RuntimeStartupFlags {
        optimize: optimize_level,
        isolated: eff_isolated,
        unbuffered,
        frozen: false,
    };

    let (entry_path, argv0, main_package, main_file_override, extra_search): (
        PathBuf,
        String,
        Option<String>,
        Option<String>,
        Vec<PathBuf>,
    ) = match target {
        Target::Code(code) => {
            let src_file = work_dir.join("inline_code.py");
            if let Err(e) = fs::write(&src_file, code.as_bytes()) {
                let _ = fs::remove_dir_all(&work_dir);
                eprintln!("error: cannot write temp code: {e}");
                return ExitCode::FAILURE;
            }
            let search = if eff_isolated {
                Vec::new()
            } else {
                vec![cwd.clone()]
            };
            (src_file, "-c".to_owned(), None, Some(String::new()), search)
        }
        Target::Module(mod_name) => {
            let search_dirs = collect_search_paths(
                if eff_isolated { None } else { Some(&cwd) },
                &[],
                venv_dir.as_deref(),
                eff_isolated,
                true,
            );
            match resolve_module_entry(&mod_name, &search_dirs) {
                Ok((path, pkg)) => {
                    let abs = fs::canonicalize(&path).unwrap_or(path);
                    let display = abs.to_string_lossy().into_owned();
                    let extra = if eff_isolated {
                        Vec::new()
                    } else {
                        vec![cwd.clone()]
                    };
                    (abs, display, Some(pkg), None, extra)
                }
                Err(msg) => {
                    let _ = fs::remove_dir_all(&work_dir);
                    eprintln!("pyc: {msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
        Target::Script(path, raw_arg) => {
            if !path.is_file() {
                let _ = fs::remove_dir_all(&work_dir);
                eprintln!(
                    "pyc: can't open file '{}': [Errno 2] No such file or directory",
                    path.display()
                );
                return ExitCode::from(2);
            }
            (path, raw_arg, None, None, Vec::new())
        }
    };

    let exe_path = work_dir.join("pyc_exec");
    let cache_dir = env::temp_dir().join("pyc_cli_obj_cache");
    let link_opts = LinkOptions {
        aot: AotOptions {
            optimize_level,
            debug_info,
            backend,
            ..AotOptions::default()
        },
        search_paths: extra_search,
        cache_dir: Some(cache_dir),
        main_package,
        startup_flags,
        venv_dir: venv_dir.clone(),
        main_file_override,
        ..LinkOptions::default()
    };

    if let Err(err) = build_project_executable(&entry_path, &exe_path, &link_opts) {
        let _ = fs::remove_dir_all(&work_dir);
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }

    let status = run_with_argv0(
        &exe_path,
        &argv0,
        &script_args,
        venv_dir.as_deref(),
        eff_isolated,
        unbuffered,
        optimize_level,
    );
    let _ = fs::remove_dir_all(&work_dir);

    match status {
        Ok(st) => ExitCode::from(u8::try_from(st.code().unwrap_or(1)).unwrap_or(1)),
        Err(e) => {
            eprintln!("error: failed to execute compiled binary: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_with_argv0(
    exe: &Path,
    argv0: &str,
    args: &[String],
    venv_dir: Option<&Path>,
    isolated: bool,
    unbuffered: bool,
    optimize: u8,
) -> std::io::Result<std::process::ExitStatus> {
    let mut cmd = Command::new(exe);
    #[cfg(unix)]
    cmd.arg0(argv0);
    #[cfg(not(unix))]
    let _ = argv0;
    cmd.args(args);
    if let Some(vd) = venv_dir {
        cmd.env("PYC_VENV", vd);
    }
    if isolated {
        cmd.env("PYC_ISOLATED", "1");
        cmd.env_remove("PYTHONPATH");
        if venv_dir.is_none() {
            cmd.env_remove("VIRTUAL_ENV");
        }
    }
    if unbuffered {
        cmd.env("PYC_UNBUFFERED", "1");
    }
    if optimize > 0 {
        cmd.env("PYC_OPTIMIZE", optimize.to_string());
    }
    cmd.status()
}

fn parse_backend(s: &str) -> Result<CodegenBackend, String> {
    match s {
        "cranelift" => Ok(CodegenBackend::Cranelift),
        "llvm" => Ok(CodegenBackend::Llvm),
        other => Err(format!(
            "unknown backend '{other}' (expected cranelift|llvm)"
        )),
    }
}
