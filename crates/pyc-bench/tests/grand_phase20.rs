//! Phase 20 Grand Verification Suite — Full CPython 3.14 Parity Gauntlet (18 suites x Cranelift & LLVM)
//! and `pyperformance`-Style Macro-Benchmark Suite (11 workloads x CPython / Cranelift / LLVM / PGO+LLVM).

use pyc_bench::{
    format_bench_markdown, format_parity_markdown, run_benchmark_suite, run_parity_gauntlet,
};

const PYTHON_BIN: &str = "/usr/bin/python3.14";

#[test]
fn phase20_cpython_parity_gauntlet_18_suites_cranelift_and_llvm() {
    let results =
        run_parity_gauntlet(PYTHON_BIN).unwrap_or_else(|e| panic!("parity gauntlet failed: {e}"));
    eprintln!("\n{}", format_parity_markdown(&results));
    assert_eq!(results.len(), 18, "expected 18 parity suites");
    for r in &results {
        assert!(
            r.cranelift_ok,
            "Cranelift parity failed on {}: {:?}",
            r.name, r.detail
        );
        assert!(
            r.llvm_ok,
            "LLVM -O3 parity failed on {}: {:?}",
            r.name, r.detail
        );
    }
}

#[test]
fn phase20_macro_benchmark_suite_parity_and_speedups() {
    let results = run_benchmark_suite(PYTHON_BIN, 3)
        .unwrap_or_else(|e| panic!("macro benchmark suite failed: {e}"));
    eprintln!("\n{}", format_bench_markdown(&results));
    assert_eq!(results.len(), 11, "expected 11 macro benchmarks");

    let mut log_best = 0.0f64;
    for r in &results {
        assert!(
            r.output_match,
            "output mismatch on {}: {:?}",
            r.name, r.mismatch_detail
        );
        log_best += r.best_speedup().ln();
    }

    let geo_mean = (log_best / (results.len() as f64)).exp();
    eprintln!("[Phase 20] Geometric mean best speedup across 11 macro-benchmarks: {geo_mean:.2}x");
    assert!(
        geo_mean >= 5.0,
        "expected >= 5.0x geometric mean speedup across macro-benchmarks, got {geo_mean:.2}x"
    );

    // PGO + LLVM must meaningfully accelerate the indirect dynamic-dispatch benchmark over static LLVM.
    let pgo_bench = results
        .iter()
        .find(|r| r.name.starts_with("pgo_dispatch"))
        .unwrap_or_else(|| panic!("pgo_dispatch benchmark missing"));
    assert!(
        pgo_bench.llvm_s / pgo_bench.pgo_llvm_s.max(1e-6) >= 2.0,
        "expected PGO+LLVM to be >= 2x faster than static LLVM on pgo_dispatch (static={:.4}s, pgo={:.4}s)",
        pgo_bench.llvm_s,
        pgo_bench.pgo_llvm_s
    );
}
