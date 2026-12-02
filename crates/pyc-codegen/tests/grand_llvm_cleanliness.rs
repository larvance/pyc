//! Wave 1 Grand Verification: LLVM IR cleanliness, on-demand declarations with attributes,
//! module-level global privatization, bounded additive accumulator unboxing, and CPython 3.14 parity.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{
    AotOptions, CodegenBackend, LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig,
    build_executable_from_bytes, emit_llvm_stage, frontend_to_ir,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_exe(tag: &str) -> PathBuf {
    let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("pyc_w1_test_{tag}_{}_{id}", std::process::id()))
}

fn cpython_run(src: &str) -> (String, f64) {
    let t0 = Instant::now();
    let out = Command::new("python3.14")
        .arg("-c")
        .arg(src)
        .output()
        .or_else(|_| Command::new("python3").arg("-c").arg(src).output());
    let elapsed = t0.elapsed().as_secs_f64();
    let out = match out {
        Ok(o) => o,
        Err(e) => panic!("failed to run CPython: {e}"),
    };
    assert!(
        out.status.success(),
        "CPython exited with {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    (String::from_utf8_lossy(&out.stdout).into_owned(), elapsed)
}

fn pyc_llvm_build_and_run(tag: &str, src: &str) -> (String, f64) {
    let exe = temp_exe(tag);
    let opts = AotOptions {
        backend: CodegenBackend::Llvm,
        ..AotOptions::default()
    };
    let res = build_executable_from_bytes(tag, src.as_bytes(), &exe, opts);
    assert!(res.is_ok(), "LLVM build failed for {tag}: {:?}", res.err());

    let t0 = Instant::now();
    let out = Command::new(&exe).output();
    let elapsed = t0.elapsed().as_secs_f64();
    let _ = std::fs::remove_file(&exe);
    let out = match out {
        Ok(o) => o,
        Err(e) => panic!("failed to run compiled binary for {tag}: {e}"),
    };
    assert!(
        out.status.success(),
        "compiled binary {tag} exited with {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    (String::from_utf8_lossy(&out.stdout).into_owned(), elapsed)
}

#[test]
fn wave1_llvm_ir_cleanliness_on_demand_decls_and_loop_unboxing() {
    let src = "\
x = 5
for i in range(10_000_000):
    x = x + 5 + i
print(x)
";
    let ir = match frontend_to_ir("clean_demo", src.as_bytes(), AotOptions::default()) {
        Ok(ir) => ir,
        Err(e) => panic!("frontend_to_ir failed: {e}"),
    };
    let lowered = match emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        "clean_demo.py",
        "",
        &[],
        true,
        &LlvmStartupConfig::default(),
        LlvmEmitStage::Lowered,
        &LlvmFilterOptions::default(),
    ) {
        Ok(s) => s,
        Err(e) => panic!("emit_llvm_stage(Lowered) failed: {e}"),
    };

    // 1. On-demand declarations: dramatic reduction from 140+ down to only referenced symbols.
    let decl_lines: Vec<&str> = lowered
        .lines()
        .filter(|l| l.starts_with("declare "))
        .collect();
    assert!(
        decl_lines.len() <= 25,
        "expected <= 25 on-demand declarations, got {}:\n{}",
        decl_lines.len(),
        decl_lines.join("\n")
    );
    assert!(
        lowered.contains("Stage: lowered; pass --stage opt"),
        "expected stage hint header in lowered LLVM IR"
    );
    assert!(
        decl_lines.iter().any(|l| l.contains("nounwind")),
        "expected nounwind attribute on runtime declarations"
    );
    assert!(
        decl_lines
            .iter()
            .any(|l| l.contains("@pyc_rt_box_int") && l.contains("cold")),
        "expected cold attribute on @pyc_rt_box_int"
    );

    // 2. Zero dummy `add i64 0, ` constant materializations.
    assert!(
        !lowered.contains("add i64 0, "),
        "found redundant dummy `add i64 0, ` in lowered IR:\n{lowered}"
    );
    // 3. Constant `5` must be NaN-boxed at compile time without a `bi_fast_` diamond for it.
    assert!(
        lowered.contains("-1688849860263931"),
        "expected compile-time NaN-boxed constant 5 (-1688849860263931) in lowered IR"
    );
    // 4. Zero dynamic binop / global lookup inside the privatized top-level loop.
    assert!(
        !lowered.contains("@pyc_rt_dyn_binop"),
        "expected zero @pyc_rt_dyn_binop calls after module global privatization:\n{lowered}"
    );
    // 5. No consecutive duplicate `@pyc_rt_drain_temps()` calls.
    let mut prev_drain = false;
    for line in lowered.lines() {
        let trimmed = line.trim();
        let is_drain = trimmed == "call void @pyc_rt_drain_temps()";
        assert!(
            !(prev_drain && is_drain),
            "found back-to-back duplicate drain_temps:\n{lowered}"
        );
        if !trimmed.is_empty() && !trimmed.starts_with(';') {
            prev_drain = is_drain;
        }
    }

    // 6. Post-LLVM `-O3` IR collapses the 10M loop completely (no back-edge `phi` loop!).
    let opt_ir = match emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        "clean_demo.py",
        "",
        &[],
        true,
        &LlvmStartupConfig::default(),
        LlvmEmitStage::Optimized,
        &LlvmFilterOptions {
            fn_filter: Some("__main__".to_owned()),
            strip_decls: false,
        },
    ) {
        Ok(s) => s,
        Err(e) => panic!("emit_llvm_stage(Optimized) failed: {e}"),
    };
    assert!(
        !opt_ir.contains("; Function Attrs:"),
        "expected no orphan `; Function Attrs:` lines in --fn sliced optimized IR:\n{opt_ir}"
    );
    assert!(
        !opt_ir.contains("!llvm.loop"),
        "expected LLVM -O3 to fold the closed-form 10M loop:\n{opt_ir}"
    );
}

#[test]
fn wave1_module_global_privatization_parity_soundness_and_speedup() {
    let additive = "\
x = 5
for i in range(10_000_000):
    x = x + 5 + i
print(x, i)
";
    let (py_out, py_s) = cpython_run(additive);
    let (pyc_out, pyc_s) = pyc_llvm_build_and_run("additive", additive);
    assert_eq!(pyc_out, py_out, "additive loop parity mismatch");
    assert_eq!(pyc_out.trim(), "50000045000005 9999999");
    assert!(
        pyc_s * 10.0 < py_s || pyc_s < 0.05,
        "expected >=10x speedup (or <50ms) on 10M top-level loop: pyc={pyc_s:.4}s vs cpython={py_s:.4}s"
    );

    let cases: &[(&str, &str)] = &[
        (
            "exponential_bigint",
            "\
x = 5
for i in range(40):
    x = x * 5 + x
print(x, i)
",
        ),
        (
            "zero_trip_existing",
            "\
x = 5
i = 42
for i in range(0):
    x = x + 5 + i
print(x, i)
",
        ),
        (
            "zero_trip_nameerror",
            "\
x = 5
for i in range(0):
    x = x + 5 + i
try:
    print(i)
except NameError:
    print('NAME_ERROR_OK', x)
",
        ),
        (
            "evil_dunder_global_mutation",
            "\
class Evil:
    def __add__(self, other):
        global y
        y += 100
        return self
x = Evil()
y = 1
for i in range(5):
    z = x + i
print(y, i)
",
        ),
        (
            "try_except_mid_loop",
            "\
x = 10
try:
    for i in range(5):
        x = x + 100 // (2 - i)
except ZeroDivisionError:
    print('CAUGHT', x, i)
",
        ),
        (
            "two_globals_and_subtraction",
            "\
x = 1000
y = 7
for i in range(1000):
    x = x + y - i
print(x, y, i)
",
        ),
    ];

    for &(name, code) in cases {
        let (expected, _) = cpython_run(code);
        let (actual, _) = pyc_llvm_build_and_run(name, code);
        assert_eq!(actual, expected, "parity mismatch for case `{name}`");
    }
}
