//! Phase 21 Grand Verification Suite: Compiler Introspection & Backend IR Emission.
//!
//! Verifies `pyc dump-llvm` (`--stage lowered|opt|asm`, `--fn`, `--no-decls`, `-g`,
//! `--all-modules`, `-o`), `pyc build --emit=ir,clif,llvm,llvm-opt,asm`, `--emit-llvm`,
//! and fixed `--emit-clif` on both single-file and multi-module Python projects.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_p21_{tag}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn pyc_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_pyc-cli"))
}

fn run_cmd(exe: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(exe)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()));
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_cpython(script: &Path) -> String {
    let (code, stdout, stderr) = run_cmd(
        Path::new("/usr/bin/python3.14"),
        &[&script.to_string_lossy()],
    );
    assert_eq!(
        code,
        0,
        "CPython 3.14 failed on {}:\n{stderr}",
        script.display()
    );
    stdout
}

#[test]
fn phase21_dump_llvm_stages_lowered_opt_asm_and_dwarf() {
    let dir = fresh_dir("stages");
    let script = dir.join("kernels.py");
    fs::write(
        &script,
        r#"
import math

def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

def hypot_sum(n):
    acc = 0.0
    for i in range(1, n + 1):
        x = i * 1.0
        acc += math.sqrt(x * x + 1.0)
    return acc

print(fib(12), round(hypot_sum(50), 6))
"#,
    )
    .unwrap_or_else(|e| panic!("write failed: {e}"));

    let sp = script.to_string_lossy().into_owned();

    // 1. Default `--stage lowered`
    let (code, lowered, stderr) = run_cmd(&pyc_bin(), &["dump-llvm", &sp]);
    assert_eq!(code, 0, "dump-llvm lowered failed:\n{stderr}");
    assert!(
        lowered.contains("target triple = \"x86_64-unknown-linux-gnu\""),
        "missing target triple in lowered LLVM IR"
    );
    assert!(
        lowered.contains("; pyc-fn: fib$i64"),
        "missing specialized fib$i64 annotation in lowered LLVM IR"
    );
    assert!(
        lowered.contains("call double @llvm.sqrt.f64("),
        "missing @llvm.sqrt.f64 intrinsic in lowered LLVM IR"
    );
    assert!(
        lowered.contains("define i32 @main()"),
        "missing @main entry point in lowered LLVM IR"
    );

    // 2. `--stage opt` (post-Clang -O3 LLVM IR)
    let (code, opt_ir, stderr) = run_cmd(&pyc_bin(), &["dump-llvm", "--stage", "opt", &sp]);
    assert_eq!(code, 0, "dump-llvm --stage opt failed:\n{stderr}");
    assert!(
        opt_ir.contains("define ") && opt_ir.contains("target triple"),
        "unexpected post-O3 LLVM IR output"
    );

    // 3. `--stage asm` (native x86_64 assembly)
    let (code, asm, stderr) = run_cmd(&pyc_bin(), &["dump-llvm", "--stage", "asm", &sp]);
    assert_eq!(code, 0, "dump-llvm --stage asm failed:\n{stderr}");
    assert!(
        asm.contains("sqrtsd") && (asm.contains("retq") || asm.contains("\tret")),
        "expected x86_64 sqrtsd & ret in emitted assembly"
    );

    // 4. `-g` DWARF metadata in LLVM IR
    let (code, dbg_ir, stderr) = run_cmd(&pyc_bin(), &["dump-llvm", "-g", &sp]);
    assert_eq!(code, 0, "dump-llvm -g failed:\n{stderr}");
    assert!(
        dbg_ir.contains("!DICompileUnit(")
            && dbg_ir.contains("!DISubprogram(")
            && dbg_ir.contains("!DILocation("),
        "expected LLVM DWARF metadata with dump-llvm -g"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase21_dump_llvm_fn_slicing_and_no_decls() {
    let dir = fresh_dir("slice");
    let script = dir.join("slice.py");
    fs::write(
        &script,
        r#"
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

def square(x):
    return x * x

print(fib(10), square(9))
"#,
    )
    .unwrap_or_else(|e| panic!("write failed: {e}"));
    let sp = script.to_string_lossy().into_owned();

    // Slice to `fib` + `--no-decls` on lowered LLVM IR
    let (code, sliced, stderr) =
        run_cmd(&pyc_bin(), &["dump-llvm", "--fn", "fib", "--no-decls", &sp]);
    assert_eq!(code, 0, "dump-llvm --fn fib failed:\n{stderr}");
    assert!(
        sliced.contains("; pyc-fn: fib\n"),
        "missing generic fib:\n{sliced}"
    );
    assert!(
        sliced.contains("; pyc-fn: fib$i64\n"),
        "missing specialized fib$i64:\n{sliced}"
    );
    assert!(
        !sliced.contains("\ndeclare ") && !sliced.starts_with("declare "),
        "--no-decls must omit runtime extern declarations"
    );
    assert!(
        !sliced.contains("pyc-fn: square") && !sliced.contains("define i32 @main("),
        "--fn fib must exclude unrelated functions"
    );

    // Slice on `--stage opt` and `--stage asm`
    let (code, opt_fib, stderr) = run_cmd(
        &pyc_bin(),
        &["dump-llvm", "--stage=opt", "--fn=fib", "--no-decls", &sp],
    );
    assert_eq!(code, 0, "dump-llvm --stage=opt --fn=fib failed:\n{stderr}");
    assert!(
        opt_fib.contains("; pyc-fn: fib"),
        "expected sliced post-O3 IR for fib:\n{opt_fib}"
    );

    let (code, asm_fib, stderr) =
        run_cmd(&pyc_bin(), &["dump-llvm", "--stage=asm", "--fn=fib", &sp]);
    assert_eq!(code, 0, "dump-llvm --stage=asm --fn=fib failed:\n{stderr}");
    assert!(
        asm_fib.contains("# pyc-fn: fib"),
        "expected sliced assembly for fib:\n{asm_fib}"
    );

    // Non-matching `--fn` returns clean diagnostic comment
    let (code, missing, _) = run_cmd(&pyc_bin(), &["dump-llvm", "--fn", "nonexistent", &sp]);
    assert_eq!(code, 0);
    assert!(
        missing.contains("no functions matched '--fn nonexistent'"),
        "expected clean no-match note, got:\n{missing}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase21_dump_llvm_all_modules_and_directory_output() {
    let dir = fresh_dir("multimod");
    fs::write(
        dir.join("helper.py"),
        r#"
def helper_mul(a, b):
    return a * b + 1
"#,
    )
    .unwrap_or_else(|e| panic!("write helper failed: {e}"));
    let main_py = dir.join("app.py");
    fs::write(
        &main_py,
        r#"
import helper
print(helper.helper_mul(6, 7))
"#,
    )
    .unwrap_or_else(|e| panic!("write app failed: {e}"));

    let out_dir = dir.join("ll_out");
    let (code, _, stderr) = run_cmd(
        &pyc_bin(),
        &[
            "dump-llvm",
            "--all-modules",
            "-o",
            &out_dir.to_string_lossy(),
            &main_py.to_string_lossy(),
        ],
    );
    assert_eq!(code, 0, "dump-llvm --all-modules failed:\n{stderr}");

    let main_ll = fs::read_to_string(out_dir.join("__main__.ll"))
        .unwrap_or_else(|e| panic!("missing __main__.ll: {e}"));
    let helper_ll = fs::read_to_string(out_dir.join("helper.ll"))
        .unwrap_or_else(|e| panic!("missing helper.ll: {e}"));
    assert!(
        main_ll.contains("define i32 @main()"),
        "missing main() in __main__.ll"
    );
    assert!(
        helper_ll.contains("; pyc-fn: helper_mul")
            && helper_ll.contains("define i64 @pyc_m0_entry()")
            && helper_ll.contains("define void @pyc_m0_register_thunks()"),
        "unexpected sub-module LLVM IR:\n{helper_ll}"
    );

    let opt_dir = dir.join("opt_out");
    let (code, _, stderr) = run_cmd(
        &pyc_bin(),
        &[
            "dump-llvm",
            "--stage",
            "opt",
            "--all-modules",
            "-o",
            &opt_dir.to_string_lossy(),
            &main_py.to_string_lossy(),
        ],
    );
    assert_eq!(
        code, 0,
        "dump-llvm --stage opt --all-modules failed:\n{stderr}"
    );
    assert!(opt_dir.join("__main__.opt.ll").is_file());
    assert!(opt_dir.join("helper.opt.ll").is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase21_build_emit_all_artifacts_and_exact_execution_parity() {
    let dir = fresh_dir("build_emit");
    let script = dir.join("prog.py");
    fs::write(
        &script,
        r#"
def sum_sq(n):
    s = 0
    for i in range(n):
        s += i * i
    return s

print("sum_sq:", sum_sq(100))
"#,
    )
    .unwrap_or_else(|e| panic!("write prog.py failed: {e}"));
    let expected = run_cpython(&script);

    // 1. Single-module `pyc build --backend llvm --emit=ir,clif,llvm,llvm-opt,asm`
    let out_bin = dir.join("prog_bin");
    let (code, _, stderr) = run_cmd(
        &pyc_bin(),
        &[
            "build",
            "--backend",
            "llvm",
            "--emit=ir,clif,llvm,llvm-opt,asm",
            "-o",
            &out_bin.to_string_lossy(),
            &script.to_string_lossy(),
        ],
    );
    assert_eq!(code, 0, "pyc build --emit failed:\n{stderr}");

    for ext in [".ir", ".clif", ".ll", ".opt.ll", ".s"] {
        let mut os = out_bin.as_os_str().to_os_string();
        os.push(ext);
        let p = PathBuf::from(os);
        let text = fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("expected emitted artifact {}: {e}", p.display()));
        assert!(
            !text.trim().is_empty(),
            "emitted artifact {} was empty",
            p.display()
        );
    }
    let (rcode, rstdout, rstderr) = run_cmd(&out_bin, &[]);
    assert_eq!(rcode, 0, "built binary failed:\n{rstderr}");
    assert_eq!(rstdout, expected, "built binary stdout mismatch");

    // 2. Convenience aliases `--emit-clif` and `--emit-llvm` on default Cranelift backend
    let clif_bin = dir.join("prog_clif");
    let (code, _, stderr) = run_cmd(
        &pyc_bin(),
        &[
            "build",
            "--emit-clif",
            "--emit-llvm",
            "-o",
            &clif_bin.to_string_lossy(),
            &script.to_string_lossy(),
        ],
    );
    assert_eq!(
        code, 0,
        "pyc build --emit-clif --emit-llvm failed:\n{stderr}"
    );
    let clif_txt = fs::read_to_string(dir.join("prog_clif.clif"))
        .unwrap_or_else(|e| panic!("expected prog_clif.clif: {e}"));
    let ll_txt = fs::read_to_string(dir.join("prog_clif.ll"))
        .unwrap_or_else(|e| panic!("expected prog_clif.ll: {e}"));
    assert!(
        clif_txt.contains("function "),
        "expected Cranelift CLIF functions"
    );
    assert!(
        ll_txt.contains("define i32 @main()"),
        "expected LLVM IR main()"
    );

    // 3. Multi-module `pyc build --emit=ir,llvm`
    fs::write(dir.join("mylib.py"), "def cube(x):\n    return x * x * x\n")
        .unwrap_or_else(|e| panic!("write mylib.py failed: {e}"));
    let multi_py = dir.join("multi.py");
    fs::write(&multi_py, "import mylib\nprint(mylib.cube(5))\n")
        .unwrap_or_else(|e| panic!("write multi.py failed: {e}"));
    let multi_expected = run_cpython(&multi_py);
    let multi_bin = dir.join("multi_bin");
    let (code, _, stderr) = run_cmd(
        &pyc_bin(),
        &[
            "build",
            "--emit",
            "ir,llvm",
            "-o",
            &multi_bin.to_string_lossy(),
            &multi_py.to_string_lossy(),
        ],
    );
    assert_eq!(code, 0, "multi-module build --emit failed:\n{stderr}");
    let emit_dir = dir.join("multi_bin.emit");
    assert!(emit_dir.join("__main__.ir").is_file());
    assert!(emit_dir.join("__main__.ll").is_file());
    assert!(emit_dir.join("mylib.ir").is_file());
    assert!(emit_dir.join("mylib.ll").is_file());
    let (mcode, mstdout, mstderr) = run_cmd(&multi_bin, &[]);
    assert_eq!(mcode, 0, "multi binary failed:\n{mstderr}");
    assert_eq!(mstdout, multi_expected);

    let _ = fs::remove_dir_all(&dir);
}
