//! Phase 12 Grand Verification Suite (Soundness & Precision Hardening):
//! 1. Hardware overflow-checked `i64` ops (`sadd_overflow`/`ssub_overflow`/`smul_overflow`) with transparent
//!    cold `BigInt` deopt + `sum(i*i for i in range(50_000_000))` exact 23-digit parity vs CPython 3.14.
//! 2. PEP 509 / CPython 3.12-style module & type epoch watchpoint guards (`globals()["f"] = ...`,
//!    class method monkey-patching) invalidating specialized `CallDirect` paths cleanly.
//! 3. Zero-cost shadow stack emitting CPython-exact multi-frame tracebacks with file names and line numbers.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase12_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython(src: &str) -> String {
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    assert!(
        out.status.success(),
        "CPython 3.14 failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_aot(tag: &str, src: &str) -> String {
    let dir = fresh_dir(tag);
    let exe = dir.join("prog");
    let rep = build_executable_from_bytes(tag, src.as_bytes(), &exe, AotOptions::default())
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let out = Command::new(&rep.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "compiled binary {tag} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

#[test]
fn phase12_exact_overflow_deopt_and_sum_50m() {
    let src = r#"
def fact(n):
    r = 1
    for i in range(2, n + 1):
        r = r * i
    return r

def fib_iter(n):
    a = 0
    b = 1
    for _ in range(n):
        c = a + b
        a = b
        b = c
    return a

def sub_big(a, b):
    return a - b

def neg_val(x):
    return -x

def outer_calls_inner(n):
    return fact(n) + 7

# 1. Pure specialized fast-path (fits in i64) + transparent cold BigInt deopt (> i64::MAX)!
print("fact20:", fact(20))
print("fact50:", fact(50))
print("fib90:", fib_iter(90))
print("fib100:", fib_iter(100))
print("outer50:", outer_calls_inner(50))
print("sub_ovf:", sub_big(-9000000000000000000, 9000000000000000000))
print("neg_min:", neg_val(-9223372036854775808))

# 2. Impure code with side effects BEFORE overflow must NEVER double-print or wrap!
print("impure_marker")
acc = 0
for _ in range(4):
    acc = acc + (1 << 62)
print("impure_acc:", acc)

# 3. Exact 23-digit BigInt result for sum(i*i for i in range(50_000_000))!
s50m = sum(i * i for i in range(50_000_000))
print("sum50m:", s50m)
"#;

    let actual = run_aot("ovf_deopt", src);
    // Compute exact expected via closed form n*(n-1)*(2*n-1)//6 in CPython so the test runs in <0.5s!
    let cpy_fast_check = src.replace(
        "s50m = sum(i * i for i in range(50_000_000))",
        "n = 50_000_000; s50m = (n - 1) * n * (2 * n - 1) // 6",
    );
    let expected = run_cpython(&cpy_fast_check);
    assert_eq!(
        actual, expected,
        "Phase 12 overflow deopt / sum50m mismatch"
    );
}

#[test]
fn phase12_pep509_epoch_watchpoints_monkey_patching() {
    let src = r#"
def compute(x):
    return x * 2 + 1

def caller(n):
    return compute(n) + 10

print("before:", compute(5), caller(5))

# Monkey-patch via globals() — must invalidate specialized CallDirect paths cleanly!
def patched_num(x):
    return x * 100

globals()["compute"] = patched_num
print("after_num:", compute(5), caller(5))

# Monkey-patch to a completely different return type (str instead of int)!
globals()["compute"] = lambda x: f"mock:{x}"
print("after_str:", compute(5))

# Class method monkey-patching (TYPE_EPOCH)
class Service:
    def fetch(self, k):
        return k + 1

svc = Service()
print("cls_before:", svc.fetch(9))
Service.fetch = lambda self, k: k * 10
print("cls_after:", svc.fetch(9))
"#;

    let expected = run_cpython(src);
    let actual = run_aot("epoch_patch", src);
    assert_eq!(
        actual, expected,
        "Phase 12 PEP 509 monkey-patching mismatch"
    );
}

#[test]
fn phase12_exact_multi_frame_tracebacks() {
    let src = "\
def level3(x):
    if x < 0:
        raise ValueError(f'boom:{x}')
    return x

def level2(x):
    return level3(x - 5)

def level1(x):
    return level2(x * 2)

level1(2)
";
    let dir = fresh_dir("tracebacks");
    let exe = dir.join("tb_prog");
    let rep =
        build_executable_from_bytes("tb_test.py", src.as_bytes(), &exe, AotOptions::default())
            .unwrap_or_else(|e| panic!("build tb_prog failed: {e}"));
    let out = Command::new(&rep.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("run tb_prog failed: {e}"));
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let _ = fs::remove_dir_all(&dir);

    assert!(
        !out.status.success(),
        "expected non-zero exit on unhandled ValueError"
    );
    let expected_lines = [
        "Traceback (most recent call last):",
        "  File \"tb_test.py\", line 12, in <module>",
        "  File \"tb_test.py\", line 10, in level1",
        "  File \"tb_test.py\", line 7, in level2",
        "  File \"tb_test.py\", line 3, in level3",
        "ValueError: boom:-1",
    ];
    for line in expected_lines {
        assert!(
            stderr.contains(line),
            "missing expected traceback line `{line}` in stderr:\n{stderr}"
        );
    }
}
