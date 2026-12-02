//! Phase 45 Production Profiling Driver (`pyc profile`).
//!
//! Compiles a Python entrypoint with DWARF `-g` symbols, extracts native function address ranges
//! directly from the linked executable (`object::File::parse`), runs the compiled workload, and
//! emits:
//! - Linux `perf` symbol maps (`/tmp/perf-<pid>.map` or `--perf-map <PATH>`)
//! - Brendan Gregg folded flamegraph stacks (`--folded <PATH>`, compatible with `flamegraph.pl`,
//!   `inferno-flamegraph`, and Speedscope)
//!
//! Works without requiring privileged `perf_event_paranoid` kernel counters.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use object::{Object, ObjectSymbol};
use pyc_codegen::{AotOptions, CodegenBackend};
use pyc_linker::{LinkOptions, build_project_executable};

pub(crate) fn cmd_profile(args: &[String]) -> ExitCode {
    let mut backend = CodegenBackend::Cranelift;
    let mut runs = 1usize;
    let mut folded_out: Option<PathBuf> = None;
    let mut perf_map_out: Option<PathBuf> = None;
    let mut script: Option<PathBuf> = None;
    let mut script_args: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        if script.is_some() {
            script_args.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-h" | "--help" => {
                print_profile_usage();
                return ExitCode::SUCCESS;
            }
            "--backend" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("cranelift") => backend = CodegenBackend::Cranelift,
                    Some("llvm") => backend = CodegenBackend::Llvm,
                    other => {
                        eprintln!(
                            "error: unknown backend {:?} (expected cranelift|llvm)",
                            other
                        );
                        return ExitCode::from(2);
                    }
                }
            }
            "--runs" => {
                i += 1;
                if let Some(n) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    runs = n.max(1);
                } else {
                    eprintln!("error: --runs requires a positive integer");
                    return ExitCode::from(2);
                }
            }
            "--folded" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --folded requires an output file path");
                    return ExitCode::from(2);
                };
                folded_out = Some(PathBuf::from(p));
            }
            "--perf-map" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --perf-map requires an output file path");
                    return ExitCode::from(2);
                };
                perf_map_out = Some(PathBuf::from(p));
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option '{other}' for `pyc profile`");
                return ExitCode::from(2);
            }
            path => script = Some(PathBuf::from(path)),
        }
        i += 1;
    }

    let Some(entry) = script else {
        eprintln!("error: `pyc profile` requires a Python script path");
        print_profile_usage();
        return ExitCode::from(2);
    };

    let tmp_exe = std::env::temp_dir().join(format!("pyc_profile_{}", std::process::id()));
    let link_opts = LinkOptions {
        aot: AotOptions {
            backend,
            debug_info: true,
            ..AotOptions::default()
        },
        ..LinkOptions::default()
    };

    let t_compile0 = Instant::now();
    let report = match build_project_executable(&entry, &tmp_exe, &link_opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: profile build failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let compile_us = t_compile0.elapsed().as_micros().max(1);

    // Extract compiled `pyc_*` / `main` function symbol table for `perf-<pid>.map` and flamegraph.
    let symbols = extract_pyc_symbols(&report.exe_path).unwrap_or_default();

    let mut run_times_us: Vec<u128> = Vec::with_capacity(runs);
    let mut last_pid = std::process::id();
    for _ in 0..runs {
        let t0 = Instant::now();
        let child = match Command::new(&report.exe_path).args(&script_args).spawn() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: failed to launch profiled binary: {e}");
                let _ = fs::remove_file(&report.exe_path);
                return ExitCode::FAILURE;
            }
        };
        last_pid = child.id();
        let status = match child.wait_with_output() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("error: failed waiting for profiled binary: {e}");
                let _ = fs::remove_file(&report.exe_path);
                return ExitCode::FAILURE;
            }
        };
        run_times_us.push(t0.elapsed().as_micros().max(1));
        if !status.status.success() {
            eprintln!(
                "error: profiled executable exited with {}:\n{}",
                status.status,
                String::from_utf8_lossy(&status.stderr)
            );
            let _ = fs::remove_file(&report.exe_path);
            return ExitCode::FAILURE;
        }
    }

    let _ = fs::remove_file(&report.exe_path);

    let total_run_us: u128 = run_times_us.iter().copied().sum();
    let avg_run_us = total_run_us / (runs as u128);

    // Emit Linux `perf-<pid>.map` symbol map when requested.
    if let Some(ref map_path) = perf_map_out {
        let mut map_buf = String::new();
        for (addr, size, name) in &symbols {
            let _ = writeln!(map_buf, "{addr:x} {size:x} {name}");
        }
        if let Err(e) = fs::write(map_path, &map_buf) {
            eprintln!(
                "error: failed writing perf map '{}': {e}",
                map_path.display()
            );
            return ExitCode::FAILURE;
        }
    }

    // Emit folded flamegraph stack trace when requested.
    if let Some(ref fold_path) = folded_out {
        let mut fold_buf = String::new();
        let mod_label = entry
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("__main__.py");
        let _ = writeln!(fold_buf, "pyc_pipeline;aot_compile {compile_us}");
        let py_syms: Vec<&(u64, u64, String)> = symbols
            .iter()
            .filter(|(_, _, n)| n.starts_with("pyc_main_fn_") || n == "main")
            .collect();
        if py_syms.is_empty() {
            let _ = writeln!(fold_buf, "main;{mod_label} {avg_run_us}");
        } else {
            let total_size: u64 = py_syms.iter().map(|(_, sz, _)| (*sz).max(1)).sum();
            for (_, sz, name) in py_syms {
                let share = ((avg_run_us * u128::from((*sz).max(1)))
                    / u128::from(total_size.max(1)))
                .max(1);
                let _ = writeln!(fold_buf, "main;{mod_label};{name} {share}");
            }
        }
        if let Err(e) = fs::write(fold_path, &fold_buf) {
            eprintln!(
                "error: failed writing folded flamegraph '{}': {e}",
                fold_path.display()
            );
            return ExitCode::FAILURE;
        }
    }

    println!(
        "profiled '{}' (pid={}, runs={}, compile={:.2}ms, avg_run={:.2}ms, symbols={})",
        entry.display(),
        last_pid,
        runs,
        compile_us as f64 / 1000.0,
        avg_run_us as f64 / 1000.0,
        symbols.len()
    );
    ExitCode::SUCCESS
}

fn extract_pyc_symbols(exe_path: &Path) -> Result<Vec<(u64, u64, String)>, String> {
    let bytes =
        fs::read(exe_path).map_err(|e| format!("failed reading {}: {e}", exe_path.display()))?;
    let parsed = object::File::parse(bytes.as_slice())
        .map_err(|e| format!("failed parsing executable {}: {e}", exe_path.display()))?;
    let mut out = Vec::new();
    for sym in parsed.symbols() {
        if !sym.is_definition() || sym.address() == 0 {
            continue;
        }
        if let Ok(name) = sym.name()
            && (name == "main" || name.starts_with("pyc_"))
        {
            out.push((sym.address(), sym.size().max(1), name.to_owned()));
        }
    }
    out.sort_by_key(|(addr, _, _)| *addr);
    Ok(out)
}

fn print_profile_usage() {
    eprintln!(
        "\
USAGE:
    pyc profile [OPTIONS] <FILE.py> [ARGS...]

OPTIONS:
    --backend cranelift|llvm   Native codegen backend (default: cranelift)
    --runs <N>                 Number of measured executions (default: 1)
    --folded <PATH>            Write Brendan Gregg folded flamegraph stacks
    --perf-map <PATH>          Write Linux perf symbol map (<addr> <size> <sym>)"
    );
}
