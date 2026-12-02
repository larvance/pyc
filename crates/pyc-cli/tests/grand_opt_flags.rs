//! End-to-end CLI verification for progressive optimization tiers (`--opt-tier`, `--opt`,
//! `--opt-heuristics`, `--f*`/`--fno-*`) and zero-false-positive compile-time static error
//! detection (`--static-errors`, `--warn-type-errors`, `--strict-types`, `--deny-type-errors`).

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

fn pyc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pyc-cli")
}

fn write_temp_py(label: &str, src: &str) -> PathBuf {
    let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "pyc_opt_flags_{label}_{}_{id}.py",
        std::process::id()
    ));
    if let Err(e) = std::fs::write(&path, src) {
        panic!("failed to write temp python file {}: {e}", path.display());
    }
    path
}

fn run_pyc(args: &[&str]) -> Output {
    match Command::new(pyc_bin()).args(args).output() {
        Ok(out) => out,
        Err(e) => panic!("failed to invoke pyc-cli ({args:?}): {e}"),
    }
}

#[test]
fn dump_llvm_default_vs_tier2_vs_composable_toggles() {
    let py = write_temp_py("str_plus_int", "x = 5\n\ny = \"hello\"\n\nprint(y + x)\n");
    let py_s = py.to_string_lossy().into_owned();

    // 1. Default (Tier 1) preserves legacy IR pipeline (`store_global`, `dyn_binop`, `tb_sync_do_`).
    let t1 = run_pyc(&["dump-llvm", &py_s]);
    assert!(
        t1.status.success(),
        "default dump-llvm failed: {}",
        String::from_utf8_lossy(&t1.stderr)
    );
    let t1_ir = String::from_utf8_lossy(&t1.stdout);
    assert!(
        t1_ir.contains("@pyc_rt_store_global"),
        "default Tier 1 dump-llvm should keep @pyc_rt_store_global"
    );
    assert!(
        t1_ir.contains("@pyc_rt_dyn_binop"),
        "default Tier 1 dump-llvm should keep @pyc_rt_dyn_binop"
    );
    assert!(
        t1_ir.contains("tb_sync_do_"),
        "default Tier 1 dump-llvm should keep lazy tb_sync_do_ blocks"
    );

    // 2. Tier 2 (`--opt-tier=2` and aliases `--opt-heuristics`, `--opt=aggressive`) folds cleanly
    //    into a direct `@pyc_rt_raise_static` with zero globals, zero tb_sync, zero thunks!
    for flag in ["--opt-tier=2", "--opt-heuristics", "--opt=aggressive"] {
        let t2 = run_pyc(&["dump-llvm", flag, &py_s]);
        assert!(
            t2.status.success(),
            "dump-llvm {flag} failed: {}",
            String::from_utf8_lossy(&t2.stderr)
        );
        let t2_ir = String::from_utf8_lossy(&t2.stdout);
        assert!(
            t2_ir.contains("@pyc_rt_raise_static"),
            "dump-llvm {flag} should fold 'hello' + 5 to @pyc_rt_raise_static:\n{t2_ir}"
        );
        assert!(
            !t2_ir.contains("@pyc_rt_store_global"),
            "dump-llvm {flag} should eliminate dead @pyc_rt_store_global:\n{t2_ir}"
        );
        assert!(
            !t2_ir.contains("@pyc_rt_load_global"),
            "dump-llvm {flag} should eliminate forwarded @pyc_rt_load_global:\n{t2_ir}"
        );
        assert!(
            !t2_ir.contains("tb_sync_do_"),
            "dump-llvm {flag} should eliminate tb_sync_do_ diamonds:\n{t2_ir}"
        );
        assert!(
            !t2_ir.contains("@pyc_main_thunk_"),
            "dump-llvm {flag} should prune unused thunks:\n{t2_ir}"
        );
    }

    // 3. Composable toggles: `--opt-tier=2 --fno-clean-codegen` keeps RaiseStatic but restores tb_sync_do_.
    let t2_noclean = run_pyc(&["dump-llvm", "--opt-tier=2", "--fno-clean-codegen", &py_s]);
    assert!(
        t2_noclean.status.success(),
        "dump-llvm --opt-tier=2 --fno-clean-codegen failed: {}",
        String::from_utf8_lossy(&t2_noclean.stderr)
    );
    let t2_noclean_ir = String::from_utf8_lossy(&t2_noclean.stdout);
    assert!(
        t2_noclean_ir.contains("@pyc_rt_raise_static"),
        "expected @pyc_rt_raise_static with --opt-tier=2 --fno-clean-codegen"
    );
    assert!(
        t2_noclean_ir.contains("tb_sync_do_"),
        "expected tb_sync_do_ restored when --fno-clean-codegen is passed"
    );

    // 4. Composable opt-in on Tier 1: `--opt-tier=1 --fglobal-opt --fconst-eval` folds RaiseStatic.
    let t1_plus = run_pyc(&[
        "dump-llvm",
        "--opt-tier=1",
        "--fglobal-opt",
        "--fconst-eval",
        &py_s,
    ]);
    assert!(
        t1_plus.status.success(),
        "dump-llvm --opt-tier=1 --fglobal-opt --fconst-eval failed: {}",
        String::from_utf8_lossy(&t1_plus.stderr)
    );
    let t1_plus_ir = String::from_utf8_lossy(&t1_plus.stdout);
    assert!(
        t1_plus_ir.contains("@pyc_rt_raise_static"),
        "expected @pyc_rt_raise_static when enabling --fglobal-opt --fconst-eval on Tier 1"
    );

    // 5. Tier 0 (`--opt-tier=0` / `--opt=none`) works cleanly without crashing.
    let t0 = run_pyc(&["dump-llvm", "--opt-tier=0", &py_s]);
    assert!(
        t0.status.success(),
        "dump-llvm --opt-tier=0 failed: {}",
        String::from_utf8_lossy(&t0.stderr)
    );

    // 6. `dump-ir --opt-tier=2` shows `RaiseStatic` in SSA IR.
    let ir_out = run_pyc(&["dump-ir", "--opt-tier=2", &py_s]);
    assert!(
        ir_out.status.success(),
        "dump-ir --opt-tier=2 failed: {}",
        String::from_utf8_lossy(&ir_out.stderr)
    );
    let ir_txt = String::from_utf8_lossy(&ir_out.stdout);
    assert!(
        ir_txt.contains("RaiseStatic"),
        "dump-ir --opt-tier=2 should display RaiseStatic:\n{ir_txt}"
    );

    let _ = std::fs::remove_file(&py);
}

#[test]
fn check_build_run_static_error_modes_and_orthogonality() {
    let bad_py = write_temp_py("sure_type_err", "x = 5\n\ny = \"hello\"\n\nprint(y + x)\n");
    let bad_s = bad_py.to_string_lossy().into_owned();

    // 1. Default (`--static-errors=off`): `pyc check` succeeds (deferred to runtime like CPython).
    let off = run_pyc(&["check", &bad_s]);
    assert!(
        off.status.success(),
        "default check should succeed: {}",
        String::from_utf8_lossy(&off.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&off.stderr).contains("E4001"),
        "default check must not emit E4001"
    );

    // 2. Warning mode (`--warn-type-errors` / `--static-errors=warn`): exits 0 with W4001 on stderr.
    for flag in ["--warn-type-errors", "--static-errors=warn"] {
        let warn = run_pyc(&["check", flag, &bad_s]);
        assert!(
            warn.status.success(),
            "check {flag} should exit 0: {}",
            String::from_utf8_lossy(&warn.stderr)
        );
        let err = String::from_utf8_lossy(&warn.stderr);
        assert!(
            err.contains("W4001") && err.contains("TypeError") && err.contains(":5:"),
            "check {flag} should warn with W4001 TypeError at line 5, got:\n{err}"
        );
    }

    // 3. Error mode (`--strict-types`, `--deny-type-errors`, `--static-errors=error`) works across
    //    ALL opt tiers (including Tier 0, Tier 1, Tier 2, Tier 3) and aborts with non-zero exit!
    for tier in ["0", "1", "2", "3"] {
        let tier_flag = format!("--opt-tier={tier}");
        let strict = run_pyc(&["check", &tier_flag, "--strict-types", &bad_s]);
        assert!(
            !strict.status.success(),
            "check {tier_flag} --strict-types should fail on sure TypeError"
        );
        let err = String::from_utf8_lossy(&strict.stderr);
        assert!(
            err.contains("E4001") && err.contains("TypeError") && err.contains(":5:"),
            "check {tier_flag} --strict-types should report E4001 TypeError at line 5, got:\n{err}"
        );
    }

    // 4. `run --strict-types` and `build --strict-types` also reject sure errors before codegen!
    let run_strict = run_pyc(&["run", "--strict-types", &bad_s]);
    assert!(
        !run_strict.status.success(),
        "run --strict-types should abort on sure TypeError"
    );
    assert!(
        String::from_utf8_lossy(&run_strict.stderr).contains("E4001"),
        "run --strict-types stderr should contain E4001"
    );

    let out_exe = std::env::temp_dir().join(format!("pyc_strict_abort_{}", std::process::id()));
    let out_s = out_exe.to_string_lossy().into_owned();
    let build_strict = run_pyc(&["build", "--deny-type-errors", &bad_s, "-o", &out_s]);
    assert!(
        !build_strict.status.success(),
        "build --deny-type-errors should abort on sure TypeError"
    );
    assert!(
        !out_exe.exists(),
        "build --deny-type-errors must not produce an output binary"
    );

    // 5. Caught exceptions and dead branches MUST produce ZERO false positives under `--strict-types`!
    let safe_py = write_temp_py(
        "safe_caught",
        "try:\n    print('a' + 1)\nexcept TypeError:\n    print('caught')\nif False:\n    print(1 // 0)\n",
    );
    let safe_s = safe_py.to_string_lossy().into_owned();
    for tier in ["0", "1", "2", "3"] {
        let tier_flag = format!("--opt-tier={tier}");
        let ok = run_pyc(&["check", &tier_flag, "--strict-types", &safe_s]);
        assert!(
            ok.status.success(),
            "FALSE POSITIVE on caught/dead-branch code at {tier_flag}: {}",
            String::from_utf8_lossy(&ok.stderr)
        );
    }

    let _ = std::fs::remove_file(&bad_py);
    let _ = std::fs::remove_file(&safe_py);
}

#[test]
fn build_and_run_tier2_tier3_and_invalid_flag_diagnostics() {
    let ok_py = write_temp_py(
        "compute_ok",
        "def sum_sq(n):\n    s = 0\n    for i in range(n):\n        s += i * i\n    return s\nprint(sum_sq(10))\n",
    );
    let ok_s = ok_py.to_string_lossy().into_owned();

    // 1. `pyc run --opt-tier=2` and `--opt-tier=3` execute with exact CPython result (285).
    for tier_flag in ["--opt-tier=2", "--opt-tier=3"] {
        let out = run_pyc(&["run", tier_flag, &ok_s]);
        assert!(
            out.status.success(),
            "pyc run {tier_flag} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "285",
            "unexpected stdout for pyc run {tier_flag}"
        );
    }

    // 2. `pyc build --opt-tier=2 --backend llvm` produces a working standalone native executable!
    let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let exe = std::env::temp_dir().join(format!("pyc_build_t2_llvm_{}_{id}", std::process::id()));
    let exe_s = exe.to_string_lossy().into_owned();
    let build = run_pyc(&[
        "build",
        "--opt-tier=2",
        "--backend",
        "llvm",
        &ok_s,
        "-o",
        &exe_s,
    ]);
    assert!(
        build.status.success(),
        "pyc build --opt-tier=2 --backend llvm failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let exec_out = match Command::new(&exe).output() {
        Ok(o) => o,
        Err(e) => panic!("failed to run compiled binary {}: {e}", exe.display()),
    };
    let _ = std::fs::remove_file(&exe);
    assert!(exec_out.status.success());
    assert_eq!(String::from_utf8_lossy(&exec_out.stdout).trim(), "285");

    // 3. Invalid flag values return exit code 2 with clear diagnostic message.
    for bad_args in [
        vec!["dump-llvm", "--opt-tier=9", ok_s.as_str()],
        vec!["dump-llvm", "--opt=bogus", ok_s.as_str()],
        vec!["check", "--static-errors=invalid", ok_s.as_str()],
    ] {
        let res = run_pyc(&bad_args);
        assert_eq!(
            res.status.code(),
            Some(2),
            "expected exit code 2 for {bad_args:?}, got {:?}",
            res.status.code()
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains("error:"),
            "expected clear error message on stderr for {bad_args:?}, got: {stderr}"
        );
    }

    let _ = std::fs::remove_file(&ok_py);
}
