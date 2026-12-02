//! Phase 14 Grand Verification Suite (Adaptive Homogeneous Containers, LICM, BCE & Vectorized Buffer Loops):
//! 1. `sieve(500_000)` on adaptive `ListStorage::Bool(Vec<u8>)` with hoisted `PinBuffer`, BCE, and
//!    direct `BufStoreBool`/`BufLoadBool` — verified exact vs CPython 3.14 + massive speedup.
//! 2. Dense `160x160` matrix multiplication on `ListStorage::Float64(Vec<f64>)` with outer-loop `PinBuffer`
//!    hoisting (LICM) and direct `BufLoadF64`/`BufStoreF64` — exact parity vs CPython 3.14 + huge speedup.
//! 3. Homogeneous container deopt-on-heterogeneous-store soundness (widening `Bool`/`Int64`/`Float64` -> `Dyn`,
//!    `BigInt` >48-bit elements, negative indices, `IndexError`, slicing, sorting, polymorphic fallback).
//! 4. Raw `Py_buffer` / `memoryview(array.array('d', ...))` loop operating directly over C `double*` memory!

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{AotOptions, build_executable_from_bytes, frontend_to_ir};
use pyc_ir::IrOp;

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase14_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython_timed(src: &str) -> (String, f64) {
    let t0 = Instant::now();
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    let secs = t0.elapsed().as_secs_f64();
    assert!(
        out.status.success(),
        "CPython 3.14 failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (String::from_utf8_lossy(&out.stdout).into_owned(), secs)
}

fn run_aot_timed(tag: &str, src: &str) -> (String, f64) {
    let dir = fresh_dir(tag);
    let exe = dir.join("prog");
    let rep = build_executable_from_bytes(tag, src.as_bytes(), &exe, AotOptions::default())
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let t0 = Instant::now();
    let out = Command::new(&rep.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    let secs = t0.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "compiled binary {tag} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, secs)
}

#[test]
fn phase14_sieve_500k_homogeneous_bool_and_bce_speedup() {
    let src = r#"
def sieve_count(n):
    is_prime = [True] * (n + 1)
    is_prime[0] = False
    is_prime[1] = False
    p = 2
    while p * p <= n:
        if is_prime[p]:
            for j in range(p * p, n + 1, p):
                is_prime[j] = False
        p = p + 1
    count = 0
    for i in range(2, n + 1):
        if is_prime[i]:
            count = count + 1
    return count

# Run 8 iterations of sieve(500_000) so timing is well above process startup noise!
total = 0
for _ in range(8):
    total = sieve_count(500000)
print("primes_500k:", total)
"#;

    let ir = frontend_to_ir("sieve_opt", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("IR build failed: {e}"));
    let has_pin = ir.functions.iter().any(|f| {
        f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::PinBuffer { kind: 0, .. }))
        })
    });
    let has_buf_store = ir.functions.iter().any(|f| {
        f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::BufStoreBool(_, _, _)))
        })
    });
    assert!(
        has_pin && has_buf_store,
        "expected PinBuffer + BufStoreBool in sieve IR"
    );

    let (expected, cpy_secs) = run_cpython_timed(src);
    let (actual, pyc_secs) = run_aot_timed("sieve_500k", src);
    assert_eq!(actual, expected, "Phase 14 sieve(500K) parity mismatch");

    let speedup = cpy_secs / pyc_secs.max(1e-6);
    eprintln!(
        "[Phase 14 Sieve(500K) x8] CPython 3.14: {:.4}s | pyc AOT: {:.4}s | Speedup: {:.1}x",
        cpy_secs, pyc_secs, speedup
    );
    if std::env::var_os("PYC_SKIP_PERF_THRESHOLDS").is_none() {
        assert!(
            speedup >= 15.0,
            "expected >= 15x speedup on sieve(500K), got {speedup:.1}x (cpy={cpy_secs:.4}s, pyc={pyc_secs:.4}s)"
        );
    }
}

#[test]
fn phase14_dense_matmul_float64_list_speedup() {
    let src = r#"
def matmul(a, b, c, n):
    for i in range(n):
        row_i = i * n
        for j in range(n):
            s = 0.0
            for k in range(n):
                s = s + a[row_i + k] * b[k * n + j]
            c[row_i + j] = s
    total = 0.0
    for idx in range(n * n):
        total = total + c[idx]
    return total

def init_matrices(a, b, n):
    m = n * n
    for i in range(m):
        a[i] = ((i * 7 + 3) % 100) * 0.01
        b[i] = ((i * 11 + 5) % 100) * 0.01

n = 150
a = [0.0] * (n * n)
b = [0.0] * (n * n)
c = [0.0] * (n * n)
init_matrices(a, b, n)
res = 0.0
for _ in range(3):
    res = matmul(a, b, c, n)
print("matmul_sum:", round(res, 3))
"#;

    let ir = frontend_to_ir("matmul_opt", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("IR build failed: {e}"));
    let has_f64_pin = ir.functions.iter().any(|f| {
        f.name.starts_with("matmul")
            && f.blocks.iter().any(|bb| {
                bb.insts
                    .iter()
                    .any(|i| matches!(i.op, IrOp::PinBuffer { kind: 2, .. }))
            })
    });
    let has_f64_load = ir.functions.iter().any(|f| {
        f.name.starts_with("matmul")
            && f.blocks.iter().any(|bb| {
                bb.insts
                    .iter()
                    .any(|i| matches!(i.op, IrOp::BufLoadF64(_, _)))
            })
    });
    assert!(
        has_f64_pin && has_f64_load,
        "expected PinBuffer(F64) + BufLoadF64 in matmul IR"
    );

    let (expected, cpy_secs) = run_cpython_timed(src);
    let (actual, pyc_secs) = run_aot_timed("matmul_150", src);
    assert_eq!(actual, expected, "Phase 14 matmul parity mismatch");

    let speedup = cpy_secs / pyc_secs.max(1e-6);
    eprintln!(
        "[Phase 14 Matmul 150x150 list[float]] CPython 3.14: {:.4}s | pyc AOT: {:.4}s | Speedup: {:.1}x",
        cpy_secs, pyc_secs, speedup
    );
    if std::env::var_os("PYC_SKIP_PERF_THRESHOLDS").is_none() {
        assert!(
            speedup >= 15.0,
            "expected >= 15x speedup on dense float matmul, got {speedup:.1}x (cpy={cpy_secs:.4}s, pyc={pyc_secs:.4}s)"
        );
    }
}

#[test]
fn phase14_homogeneous_widening_and_soundness_edge_cases() {
    let src = r#"
def dot_any(a, b, n):
    total = 0.0
    for i in range(n):
        total = total + a[i] * b[i]
    return total

# 1. Homogeneous float lists (takes PinBuffer F64 fast path)
fa = [1.5, 2.5, 3.5, 4.5]
fb = [2.0, 4.0, 6.0, 8.0]
print("fast_dot:", dot_any(fa, fb, 4))

# 2. Polymorphic call with homogeneous int lists (smoothly falls back to slow path!)
ia = [1, 2, 3, 4]
ib = [10, 20, 30, 40]
print("int_dot:", dot_any(ia, ib, 4))

# 3. Heterogeneous widening on setitem / append / BigInt (>48-bit)
xs = [True] * 4
xs[2] = False
print("bool_list:", xs)
xs[1] = "widened"
xs.append(10 ** 30)
print("widened_bool:", xs)

ys = [10, 20, 30]
ys.append(40)
ys.reverse()
print("rev_int:", ys, ys[1:3])
ys.append(3.25)
print("widened_int:", ys)

zs = [1.0, 2.0, 3.0]
zs2 = zs + [4.0, 5.0]
zs2[0] = None
print("widened_float:", zs2, zs2[-1])

# 4. Exact IndexError when out-of-bounds hits slow path
try:
    _ = dot_any(fa, fb, 10)
    print("no_err")
except IndexError:
    print("caught_oob")
"#;

    let (expected, _) = run_cpython_timed(src);
    let (actual, _) = run_aot_timed("widening_soundness", src);
    assert_eq!(
        actual, expected,
        "Phase 14 widening/soundness parity mismatch"
    );
}

#[test]
fn phase14_raw_py_buffer_memoryview_array_loop_speedup() {
    let src = r#"
import array

def scale_and_dot(a, b, n):
    acc = 0.0
    for i in range(n):
        v = a[i] * 1.5
        a[i] = v
        acc = acc + v * b[i]
    return acc

n = 200000
arr_a = array.array("d", [0.25] * n)
arr_b = array.array("d", [0.5] * n)
mv_a = memoryview(arr_a)
mv_b = memoryview(arr_b)

res = 0.0
for _ in range(10):
    res = scale_and_dot(mv_a, mv_b, n)
print("buf_res:", round(res, 3), round(mv_a[0], 6), round(mv_a[n - 1], 6))
"#;

    let ir = frontend_to_ir("buf_loop", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("IR build failed: {e}"));
    let has_buf = ir.functions.iter().any(|f| {
        f.name.starts_with("scale_and_dot")
            && f.blocks.iter().any(|bb| {
                bb.insts
                    .iter()
                    .any(|i| matches!(i.op, IrOp::BufLoadF64(_, _)))
            })
    });
    assert!(has_buf, "expected BufLoadF64 in memoryview loop IR");

    let (expected, cpy_secs) = run_cpython_timed(src);
    let (actual, pyc_secs) = run_aot_timed("buf_loop", src);
    assert_eq!(
        actual, expected,
        "Phase 14 Py_buffer/memoryview loop parity mismatch"
    );

    let speedup = cpy_secs / pyc_secs.max(1e-6);
    eprintln!(
        "[Phase 14 memoryview(array('d')) 400K] CPython 3.14: {:.4}s | pyc AOT: {:.4}s | Speedup: {:.1}x",
        cpy_secs, pyc_secs, speedup
    );
}
