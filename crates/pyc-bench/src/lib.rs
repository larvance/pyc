//! Phase 20 Compatibility Gauntlet & `pyperformance`-Style Macro-Benchmark Harness (`pyc-bench`).
//!
//! Provides reproducible differential parity testing (18 CPython `Lib/test`-derived suites across
//! Cranelift and LLVM `-O3`) and macro-benchmarking (11 compute, OOP, array, PGO, and stdlib
//! workloads comparing `/usr/bin/python3.14` against Cranelift, LLVM `-O3`, and PGO + LLVM `-O3`).

pub mod benchmarks;
pub mod ecosystem;
pub mod libtest_runner;
pub mod parity;

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{AotOptions, CodegenBackend};
use pyc_linker::{LinkOptions, build_project_executable};

pub use benchmarks::{MACRO_BENCHMARKS, MacroBenchmark};
pub use ecosystem::{
    EcosystemReport, WheelCompatResult, format_ecosystem_markdown, run_ecosystem_harness,
};
pub use libtest_runner::{LibtestCaseResult, LibtestScorecard, LibtestStatus, run_libtest_harness};
pub use parity::{PARITY_SUITES, ParitySuite};

static WORK_SEQ: AtomicU64 = AtomicU64::new(1);

/// Result of running a single parity suite on CPython, Cranelift, and LLVM.
#[derive(Clone, Debug)]
pub struct ParityResult {
    pub name: &'static str,
    pub category: &'static str,
    pub cranelift_ok: bool,
    pub llvm_ok: bool,
    pub cranelift_ms: f64,
    pub llvm_ms: f64,
    pub detail: Option<String>,
}

/// Measured timing & parity record for one macro-benchmark.
#[derive(Clone, Debug)]
pub struct BenchResult {
    pub name: &'static str,
    pub category: &'static str,
    pub cpython_s: f64,
    pub cranelift_s: f64,
    pub llvm_s: f64,
    pub pgo_llvm_s: f64,
    pub output_match: bool,
    pub mismatch_detail: Option<String>,
}

impl BenchResult {
    pub fn cranelift_speedup(&self) -> f64 {
        self.cpython_s / self.cranelift_s.max(1e-6)
    }

    pub fn llvm_speedup(&self) -> f64 {
        self.cpython_s / self.llvm_s.max(1e-6)
    }

    pub fn pgo_llvm_speedup(&self) -> f64 {
        self.cpython_s / self.pgo_llvm_s.max(1e-6)
    }

    pub fn best_speedup(&self) -> f64 {
        self.cranelift_speedup()
            .max(self.llvm_speedup())
            .max(self.pgo_llvm_speedup())
    }
}

fn fresh_work_dir(tag: &str) -> Result<PathBuf, String> {
    let n = WORK_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_bench_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    Ok(dir)
}

fn run_cpython_once(python_bin: &str, script: &Path, cwd: &Path) -> Result<(String, f64), String> {
    let t0 = Instant::now();
    let out = Command::new(python_bin)
        .arg(script)
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("failed to spawn {python_bin}: {e}"))?;
    let secs = t0.elapsed().as_secs_f64();
    if !out.status.success() {
        return Err(format!(
            "{python_bin} failed on {}:\nstderr:\n{}",
            script.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok((String::from_utf8_lossy(&out.stdout).into_owned(), secs))
}

fn run_binary_once(exe: &Path, cwd: &Path) -> Result<(String, f64), String> {
    let t0 = Instant::now();
    let out = Command::new(exe)
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("failed to run {}: {e}", exe.display()))?;
    let secs = t0.elapsed().as_secs_f64();
    if !out.status.success() {
        return Err(format!(
            "binary {} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
            exe.display(),
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ));
    }
    Ok((String::from_utf8_lossy(&out.stdout).into_owned(), secs))
}

fn median_time<F>(runs: usize, mut run: F) -> Result<(String, f64), String>
where
    F: FnMut() -> Result<(String, f64), String>,
{
    let n = runs.max(1);
    let (first_out, _) = run()?; // warmup
    let mut times = Vec::with_capacity(n);
    for _ in 0..n {
        let (out, secs) = run()?;
        if out != first_out {
            return Err("non-deterministic output across benchmark runs".to_owned());
        }
        times.push(secs);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[times.len() / 2];
    Ok((first_out, med))
}

fn build_exe(
    script: &Path,
    exe: &Path,
    cache_dir: &Path,
    backend: CodegenBackend,
    pgo_instrument: Option<PathBuf>,
    pgo_use: Option<PathBuf>,
) -> Result<f64, String> {
    let opts = LinkOptions {
        aot: AotOptions {
            backend,
            pgo_instrument,
            pgo_use,
            ..AotOptions::default()
        },
        cache_dir: Some(cache_dir.to_path_buf()),
        ..LinkOptions::default()
    };
    let t0 = Instant::now();
    let _ = build_project_executable(script, exe, &opts)?;
    Ok(t0.elapsed().as_secs_f64() * 1000.0)
}

/// Runs all 18 CPython `Lib/test`-derived differential parity suites on both Cranelift and LLVM.
pub fn run_parity_gauntlet(python_bin: &str) -> Result<Vec<ParityResult>, String> {
    let root = fresh_work_dir("parity")?;
    let mut results = Vec::with_capacity(PARITY_SUITES.len());

    for suite in PARITY_SUITES {
        let sdir = root.join(suite.name);
        fs::create_dir_all(&sdir).map_err(|e| format!("mkdir {}: {e}", sdir.display()))?;
        let script = sdir.join(format!("{}.py", suite.name));
        fs::write(&script, suite.source).map_err(|e| format!("write {}: {e}", script.display()))?;

        let (expected, _) = run_cpython_once(python_bin, &script, &sdir)?;

        let mut detail_parts = Vec::new();
        let clif_exe = sdir.join("prog_clif");
        let (cranelift_ok, cranelift_ms) = match build_exe(
            &script,
            &clif_exe,
            &sdir.join(".cache_clif"),
            CodegenBackend::Cranelift,
            None,
            None,
        ) {
            Ok(ms) => match run_binary_once(&clif_exe, &sdir) {
                Ok((out, _)) if out == expected => (true, ms),
                Ok((out, _)) => {
                    detail_parts.push(format!(
                        "Cranelift mismatch: expected {expected:?}, got {out:?}"
                    ));
                    (false, ms)
                }
                Err(e) => {
                    detail_parts.push(format!("Cranelift runtime error: {e}"));
                    (false, ms)
                }
            },
            Err(e) => {
                detail_parts.push(format!("Cranelift build error: {e}"));
                (false, 0.0)
            }
        };

        let llvm_exe = sdir.join("prog_llvm");
        let (llvm_ok, llvm_ms) = match build_exe(
            &script,
            &llvm_exe,
            &sdir.join(".cache_llvm"),
            CodegenBackend::Llvm,
            None,
            None,
        ) {
            Ok(ms) => match run_binary_once(&llvm_exe, &sdir) {
                Ok((out, _)) if out == expected => (true, ms),
                Ok((out, _)) => {
                    detail_parts.push(format!("LLVM mismatch: expected {expected:?}, got {out:?}"));
                    (false, ms)
                }
                Err(e) => {
                    detail_parts.push(format!("LLVM runtime error: {e}"));
                    (false, ms)
                }
            },
            Err(e) => {
                detail_parts.push(format!("LLVM build error: {e}"));
                (false, 0.0)
            }
        };

        results.push(ParityResult {
            name: suite.name,
            category: suite.category,
            cranelift_ok,
            llvm_ok,
            cranelift_ms,
            llvm_ms,
            detail: (!detail_parts.is_empty()).then(|| detail_parts.join("; ")),
        });
    }

    let _ = fs::remove_dir_all(&root);
    Ok(results)
}

/// Runs all 11 macro-benchmarks comparing CPython 3.14 vs Cranelift, LLVM `-O3`, and PGO + LLVM `-O3`.
pub fn run_benchmark_suite(python_bin: &str, runs: usize) -> Result<Vec<BenchResult>, String> {
    let root = fresh_work_dir("macro")?;
    let mut results = Vec::with_capacity(MACRO_BENCHMARKS.len());

    for (idx, bench) in MACRO_BENCHMARKS.iter().enumerate() {
        let bdir = root.join(format!("b{idx}"));
        fs::create_dir_all(&bdir).map_err(|e| format!("mkdir {}: {e}", bdir.display()))?;
        let script = bdir.join("bench.py");
        fs::write(&script, bench.source).map_err(|e| format!("write {}: {e}", script.display()))?;

        // 1. CPython baseline
        let (expected, cpython_s) =
            median_time(runs, || run_cpython_once(python_bin, &script, &bdir))?;

        // 2. Cranelift AOT
        let clif_exe = bdir.join("bench_clif");
        let _ = build_exe(
            &script,
            &clif_exe,
            &bdir.join(".cache_clif"),
            CodegenBackend::Cranelift,
            None,
            None,
        )?;
        let (clif_out, cranelift_s) = median_time(runs, || run_binary_once(&clif_exe, &bdir))?;

        // 3. LLVM -O3 AOT
        let llvm_exe = bdir.join("bench_llvm");
        let _ = build_exe(
            &script,
            &llvm_exe,
            &bdir.join(".cache_llvm"),
            CodegenBackend::Llvm,
            None,
            None,
        )?;
        let (llvm_out, llvm_s) = median_time(runs, || run_binary_once(&llvm_exe, &bdir))?;

        // 4. PGO + LLVM -O3 AOT (collect profile via instrumented binary, then rebuild with --pgo)
        let prof_path = bdir.join("bench.pycprof");
        let inst_exe = bdir.join("bench_inst");
        let _ = build_exe(
            &script,
            &inst_exe,
            &bdir.join(".cache_inst"),
            CodegenBackend::Cranelift,
            Some(prof_path.clone()),
            None,
        )?;
        let (inst_out, _) = run_binary_once(&inst_exe, &bdir)?;

        let pgo_exe = bdir.join("bench_pgo_llvm");
        let _ = build_exe(
            &script,
            &pgo_exe,
            &bdir.join(".cache_pgo"),
            CodegenBackend::Llvm,
            None,
            Some(prof_path),
        )?;
        let (pgo_out, pgo_llvm_s) = median_time(runs, || run_binary_once(&pgo_exe, &bdir))?;

        let mut mismatches = Vec::new();
        if clif_out != expected {
            mismatches.push(format!("Cranelift got {clif_out:?} != {expected:?}"));
        }
        if llvm_out != expected {
            mismatches.push(format!("LLVM got {llvm_out:?} != {expected:?}"));
        }
        if inst_out != expected {
            mismatches.push(format!("PGO-inst got {inst_out:?} != {expected:?}"));
        }
        if pgo_out != expected {
            mismatches.push(format!("PGO+LLVM got {pgo_out:?} != {expected:?}"));
        }

        results.push(BenchResult {
            name: bench.name,
            category: bench.category,
            cpython_s,
            cranelift_s,
            llvm_s,
            pgo_llvm_s,
            output_match: mismatches.is_empty(),
            mismatch_detail: (!mismatches.is_empty()).then(|| mismatches.join("; ")),
        });
    }

    let _ = fs::remove_dir_all(&root);
    Ok(results)
}

/// Renders the parity results as a Markdown compatibility table.
pub fn format_parity_markdown(results: &[ParityResult]) -> String {
    let mut out = String::new();
    let total = results.len();
    let clif_pass = results.iter().filter(|r| r.cranelift_ok).count();
    let llvm_pass = results.iter().filter(|r| r.llvm_ok).count();
    let _ = writeln!(
        out,
        "### CPython 3.14 Parity Gauntlet ({clif_pass}/{total} Cranelift, {llvm_pass}/{total} LLVM -O3)\n"
    );
    let _ = writeln!(
        out,
        "| Suite | Category | Cranelift | LLVM -O3 | Compile (Clif / LLVM) |"
    );
    let _ = writeln!(out, "|---|---|---:|---:|---:|");
    for r in results {
        let c = if r.cranelift_ok { "PASS" } else { "FAIL" };
        let l = if r.llvm_ok { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} | {:.0} ms / {:.0} ms |",
            r.name, r.category, c, l, r.cranelift_ms, r.llvm_ms
        );
    }
    out
}

/// Renders the macro-benchmark results and geometric mean speedups as a Markdown table.
pub fn format_bench_markdown(results: &[BenchResult]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "### Macro-Benchmark Suite vs CPython 3.14\n");
    let _ = writeln!(
        out,
        "| Benchmark | Category | CPython 3.14 | Cranelift | LLVM -O3 | PGO + LLVM -O3 | Best Speedup | Parity |"
    );
    let _ = writeln!(out, "|---|---|---:|---:|---:|---:|---:|:---:|");
    let mut log_clif = 0.0f64;
    let mut log_llvm = 0.0f64;
    let mut log_pgo = 0.0f64;
    let mut log_best = 0.0f64;
    for r in results {
        log_clif += r.cranelift_speedup().ln();
        log_llvm += r.llvm_speedup().ln();
        log_pgo += r.pgo_llvm_speedup().ln();
        log_best += r.best_speedup().ln();
        let par = if r.output_match { "Exact" } else { "MISMATCH" };
        let _ = writeln!(
            out,
            "| `{}` | {} | {:.1} ms | {:.1} ms ({:.1}x) | {:.1} ms ({:.1}x) | {:.1} ms ({:.1}x) | **{:.1}x** | {} |",
            r.name,
            r.category,
            r.cpython_s * 1000.0,
            r.cranelift_s * 1000.0,
            r.cranelift_speedup(),
            r.llvm_s * 1000.0,
            r.llvm_speedup(),
            r.pgo_llvm_s * 1000.0,
            r.pgo_llvm_speedup(),
            r.best_speedup(),
            par,
        );
    }
    if !results.is_empty() {
        let n = results.len() as f64;
        let _ = writeln!(
            out,
            "| **Geometric Mean** | {} workloads | 1.0x | **{:.1}x** | **{:.1}x** | **{:.1}x** | **{:.1}x** | {}/{} |",
            results.len(),
            (log_clif / n).exp(),
            (log_llvm / n).exp(),
            (log_pgo / n).exp(),
            (log_best / n).exp(),
            results.iter().filter(|r| r.output_match).count(),
            results.len(),
        );
    }
    out
}
