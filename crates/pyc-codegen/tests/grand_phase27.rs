//! Phase 27 Grand Verification Suite (`pyc-codegen`) — Checked-i64 Chains, Static Overflow
//! Proofs, Impure-Caller Buffer Pinning, Recursive `$inner` Deopt ABI, and Macro-Benchmark Targets:
//! 1. Verifies exact arbitrary-precision BigInt overflow soundness across 48-bit inline and 64-bit
//!    signed `i64` boundaries, negative power-of-two `//` and `%` strength reductions, and dynamic
//!    `TypeError` propagation on BOTH Cranelift and LLVM vs CPython 3.14.
//! 2. Verifies pure specialized recursive functions lower to register-only `$inner -> { ty, i1 }`
//!    with ZERO `@pyc_rt_global_fn_epoch`, ZERO `@pyc_rt_take_deopt`, ZERO `@pyc_rt_signal_deopt`,
//!    and ZERO `@pyc_rt_frame_enter`, while preserving exact recursive BigInt deopt fallback and
//!    `globals()` monkey-patching soundness on BOTH Cranelift and LLVM vs CPython 3.14.
//! 3. Verifies impure callers invoking pure scalar callees inside subscript loops hoist buffer
//!    pinning + epoch guards, inline overflow-free pure callees, emit native `fdiv`/`ashr`, and
//!    preserve exact monkey-patch and mixed-type list fallbacks on BOTH Cranelift and LLVM.
//! 4. Verifies measured LLVM `-O3` (and PGO + LLVM `-O3`) speedups vs CPython 3.14:
//!    `fib(36) >= 15.0x`, `spectral_norm(220) >= 15.0x`, and `pgo_dispatch(1.5M) >= 3.0x`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{
    AotOptions, CodegenBackend, LlvmStartupConfig, build_executable_from_bytes, frontend_to_ir,
};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase27_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython_file(py_path: &Path, cwd: &Path) -> (i32, String, String) {
    let out = Command::new("/usr/bin/python3.14")
        .arg(py_path)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_aot_file(
    tag: &str,
    py_path: &Path,
    cwd: &Path,
    backend: CodegenBackend,
) -> (i32, String, String) {
    let src = fs::read(py_path).unwrap_or_else(|e| panic!("read {}: {e}", py_path.display()));
    let exe = cwd.join(format!("prog_{tag}_{backend:?}"));
    let opts = AotOptions {
        backend,
        source_path: Some(py_path.to_path_buf()),
        ..AotOptions::default()
    };
    let rep = build_executable_from_bytes(tag, &src, &exe, opts)
        .unwrap_or_else(|e| panic!("AOT build ({backend:?}) failed for {tag}: {e}"));
    let out = Command::new(&rep.exe_path)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn assert_both_backends_match_cpython(tag: &str, src: &str) {
    let dir = fresh_dir(tag);
    let py_path = dir.join(format!("{tag}.py"));
    fs::write(&py_path, src).unwrap_or_else(|e| panic!("write {}: {e}", py_path.display()));

    let (cp_code, cp_out, cp_err) = run_cpython_file(&py_path, &dir);
    assert_eq!(
        cp_code, 0,
        "CPython 3.14 failed for {tag}:\nstdout:\n{cp_out}\nstderr:\n{cp_err}"
    );

    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let (code, out, err) = run_aot_file(tag, &py_path, &dir, backend);
        assert_eq!(
            code, 0,
            "pyc ({backend:?}) exited {code} for {tag}:\nstdout:\n{out}\nstderr:\n{err}"
        );
        assert_eq!(
            out, cp_out,
            "stdout mismatch on {tag} ({backend:?})\n--- pyc ---\n{out}\n--- cpython ---\n{cp_out}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_checked_i64_bigint_overflow_and_type_error_soundness() {
    let src = r#"
def chain_overflow(x, y):
    return x * 3 + y - 1

def impure_acc_overflow(vals):
    acc = 0
    for v in vals:
        acc += v
    return acc

def fact_impure(n):
    res = 1
    out = []
    for i in range(1, n + 1):
        res = res * i
        if i in (10, 20, 21, 30, 40):
            out.append(res)
    return out

def pow2_div_mod_signed(nums):
    res = []
    for x in nums:
        res.append((x // 2, x // 4, x // 8, x % 2, x % 4, x % 8))
    return res

def mixed_type_error(items):
    acc = 0
    for x in items:
        acc += x
    return acc

# 1. Cross 48-bit inline boundary and 64-bit i64 boundary
print(chain_overflow(10, 5))
print(chain_overflow((1 << 46) + 7, 19))
print(chain_overflow(1 << 62, 1 << 61))
print(chain_overflow(-(1 << 62), -(1 << 61)))

# 2. Impure accumulator crossing 48-bit and 64-bit boundaries
print(impure_acc_overflow([1 << 46, 1 << 46, 1 << 47, 1 << 61, 1 << 62, 1 << 62, -17]))

# 3. Factorial crossing i64::MAX at 21! up to 40!
print(fact_impure(40))

# 4. Signed negative power-of-two floor division & modulo exact Python semantics
print(pow2_div_mod_signed([-17, -9, -8, -7, -4, -3, -2, -1, 0, 1, 2, 3, 4, 7, 8, 9, 17]))

# 5. Dynamic TypeError when accumulator encounters non-int mid-loop
try:
    mixed_type_error([1, 2, 3, "boom", 5])
    print("UNEXPECTED_OK")
except TypeError:
    print("CAUGHT_TYPE_ERROR")
"#;
    assert_both_backends_match_cpython("checked_i64_soundness", src);
}

#[test]
fn test_recursive_inner_deopt_and_monkey_patch_soundness() {
    let src = r#"
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

def pow2_rec(n):
    if n <= 0:
        return 1
    return 2 * pow2_rec(n - 1)

# 1. Fast specialized i64 path
print(fib(0), fib(1), fib(10), fib(25))

# 2. Pure recursive overflow into arbitrary-precision BigInt (2**70 > i64::MAX)
print(pow2_rec(20))
print(pow2_rec(62))
print(pow2_rec(63))
print(pow2_rec(70))

# 3. Monkey-patching `fib` mid-run must bypass specialized `$inner` cleanly
orig_fib = fib
def patched_fib(n):
    return n * 100 + 7
globals()["fib"] = patched_fib
print(fib(10))
globals()["fib"] = orig_fib
print(fib(10))
"#;
    // Verify emitted LLVM IR of `fib$i64` uses register-only `$inner` with ZERO FFI in recursion!
    let ir_mod = frontend_to_ir("rec_inner_ir", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("frontend_to_ir failed: {e}"));
    let llvm_ir = pyc_codegen_llvm::emit_llvm_ir_ex(
        &ir_mod,
        "rec_inner_ir",
        "",
        &[],
        &LlvmStartupConfig::default(),
    );
    let mut in_fib_inner = false;
    let mut saw_fib_inner = false;
    for line in llvm_ir.lines() {
        if line.starts_with("; pyc-fn: fib$i64") {
            in_fib_inner = true;
            continue;
        }
        if in_fib_inner {
            if line.starts_with("define internal { i64, i1 }") && line.contains("_inner(") {
                saw_fib_inner = true;
            }
            assert!(
                !line.contains("@pyc_rt_global_fn_epoch"),
                "fib$i64_inner must not call pyc_rt_global_fn_epoch: {line}"
            );
            assert!(
                !line.contains("@pyc_rt_take_deopt"),
                "fib$i64_inner must not call pyc_rt_take_deopt: {line}"
            );
            assert!(
                !line.contains("@pyc_rt_signal_deopt"),
                "fib$i64_inner must not call pyc_rt_signal_deopt: {line}"
            );
            assert!(
                !line.contains("@pyc_rt_frame_enter"),
                "fib$i64_inner must not call pyc_rt_frame_enter: {line}"
            );
            if line == "}" {
                break;
            }
        }
    }
    assert!(
        saw_fib_inner,
        "expected register-only `define internal {{ i64, i1 }} @..._inner` for fib$i64"
    );

    assert_both_backends_match_cpython("recursive_inner_soundness", src);
}

#[test]
fn test_impure_caller_pure_callee_pinning_and_monkey_patch_soundness() {
    let src = r#"
import math

def eval_a(i, j):
    ij = i + j
    return 1.0 / (ij * (ij + 1) // 2 + i + 1)

def mul_av(n, u, out):
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += eval_a(i, j) * u[j]
        out[i] = s

def mul_atv(n, u, out):
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += eval_a(j, i) * u[j]
        out[i] = s

def run_spectral(n):
    u = [1.0] * n
    v = [0.0] * n
    tmp = [0.0] * n
    for _ in range(5):
        mul_av(n, u, tmp)
        mul_atv(n, tmp, v)
        mul_av(n, v, tmp)
        mul_atv(n, tmp, u)
    vbv = 0.0
    vv = 0.0
    for i in range(n):
        vbv += u[i] * v[i]
        vv += v[i] * v[i]
    return math.sqrt(vbv / vv)

# 1. Fast pinned-buffer path with inlined pure `eval_a`
print(round(run_spectral(30), 9))

# 2. Mixed-type non-f64 list fallback (must safely reject PinBuffer and run slow path!)
u_mix = [1, 2.5, 3, 4.5]
out_mix = [0, 0, 0, 0]
mul_av(4, u_mix, out_mix)
print([round(x, 6) for x in out_mix])

# 3. Monkey-patching `eval_a` mid-run must invalidate hoisted epoch guard and run slow path!
def custom_a(i, j):
    return 2.0 / (i + j + 1)
globals()["eval_a"] = custom_a
u2 = [1.0, 2.0, 3.0, 4.0]
out2 = [0.0] * 4
mul_av(4, u2, out2)
print([round(x, 6) for x in out2])
"#;
    // Verify emitted LLVM IR of `mul_av$i64_dyn_dyn` contains zero-FFI `fdiv double` + `ashr i64`!
    let ir_mod = frontend_to_ir("spec_pin_ir", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("frontend_to_ir failed: {e}"));
    let llvm_ir = pyc_codegen_llvm::emit_llvm_ir_ex(
        &ir_mod,
        "spec_pin_ir",
        "",
        &[],
        &LlvmStartupConfig::default(),
    );
    let mut in_mul_av = false;
    let mut saw_pin = false;
    let mut saw_fdiv = false;
    let mut saw_ashr = false;
    for line in llvm_ir.lines() {
        if line.starts_with("; pyc-fn: mul_av$i64_dyn_dyn") {
            in_mul_av = true;
            continue;
        }
        if in_mul_av {
            if line.contains("@pyc_rt_pin_buffer") {
                saw_pin = true;
            }
            if line.contains("= fdiv double") {
                saw_fdiv = true;
            }
            if line.contains("= ashr i64") {
                saw_ashr = true;
            }
            if line == "}" {
                break;
            }
        }
    }
    assert!(
        saw_pin,
        "mul_av$i64_dyn_dyn must pin homogeneous float buffers"
    );
    assert!(
        saw_fdiv,
        "mul_av$i64_dyn_dyn must emit native zero-FFI `fdiv double`"
    );
    assert!(
        saw_ashr,
        "mul_av$i64_dyn_dyn must strength-reduce `// 2` to `ashr i64`"
    );

    assert_both_backends_match_cpython("spectral_pin_soundness", src);
}

fn measure_min_ms(mut run_once: impl FnMut() -> String) -> (f64, String) {
    let mut best = f64::MAX;
    let mut last_out = String::new();
    for _ in 0..3 {
        let t0 = Instant::now();
        last_out = run_once();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
        }
    }
    (best, last_out)
}

#[test]
fn test_phase27_performance_targets_vs_cpython() {
    let dir = fresh_dir("perf_targets");

    // 1. fib(36): target >= 15.0x vs CPython 3.14
    let fib_src = r#"
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

print(fib(36))
"#;
    let fib_py = dir.join("fib36.py");
    fs::write(&fib_py, fib_src).unwrap_or_else(|e| panic!("write fib36: {e}"));
    let fib_exe = dir.join("fib36_llvm");
    let fib_rep = build_executable_from_bytes(
        "fib36",
        fib_src.as_bytes(),
        &fib_exe,
        AotOptions {
            backend: CodegenBackend::Llvm,
            source_path: Some(fib_py.clone()),
            ..AotOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("build fib36 failed: {e}"));

    let (cp_fib_ms, cp_fib_out) = measure_min_ms(|| {
        let (code, out, err) = run_cpython_file(&fib_py, &dir);
        assert_eq!(code, 0, "cpython fib36 failed: {err}");
        out
    });
    let (pyc_fib_ms, pyc_fib_out) = measure_min_ms(|| {
        let out = Command::new(&fib_rep.exe_path)
            .output()
            .unwrap_or_else(|e| panic!("run fib36 failed: {e}"));
        assert!(out.status.success(), "fib36 exe failed");
        String::from_utf8_lossy(&out.stdout).into_owned()
    });
    assert_eq!(pyc_fib_out, cp_fib_out, "fib(36) output mismatch");
    let fib_speedup = cp_fib_ms / pyc_fib_ms.max(0.01);

    // 2. spectral_norm(220): target >= 15.0x vs CPython 3.14
    let spec_src = r#"
import math

def eval_a(i, j):
    ij = i + j
    return 1.0 / (ij * (ij + 1) // 2 + i + 1)

def mul_av(n, u, out):
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += eval_a(i, j) * u[j]
        out[i] = s

def mul_atv(n, u, out):
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += eval_a(j, i) * u[j]
        out[i] = s

def spectral(n):
    u = [1.0] * n
    v = [0.0] * n
    tmp = [0.0] * n
    for _ in range(10):
        mul_av(n, u, tmp)
        mul_atv(n, tmp, v)
        mul_av(n, v, tmp)
        mul_atv(n, tmp, u)
    vbv = 0.0
    vv = 0.0
    for i in range(n):
        vbv += u[i] * v[i]
        vv += v[i] * v[i]
    return math.sqrt(vbv / vv)

print(round(spectral(220), 9))
"#;
    let spec_py = dir.join("spec220.py");
    fs::write(&spec_py, spec_src).unwrap_or_else(|e| panic!("write spec220: {e}"));
    let spec_exe = dir.join("spec220_llvm");
    let spec_rep = build_executable_from_bytes(
        "spec220",
        spec_src.as_bytes(),
        &spec_exe,
        AotOptions {
            backend: CodegenBackend::Llvm,
            source_path: Some(spec_py.clone()),
            ..AotOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("build spec220 failed: {e}"));

    let (cp_spec_ms, cp_spec_out) = measure_min_ms(|| {
        let (code, out, err) = run_cpython_file(&spec_py, &dir);
        assert_eq!(code, 0, "cpython spec220 failed: {err}");
        out
    });
    let (pyc_spec_ms, pyc_spec_out) = measure_min_ms(|| {
        let out = Command::new(&spec_rep.exe_path)
            .output()
            .unwrap_or_else(|e| panic!("run spec220 failed: {e}"));
        assert!(out.status.success(), "spec220 exe failed");
        String::from_utf8_lossy(&out.stdout).into_owned()
    });
    assert_eq!(
        pyc_spec_out, cp_spec_out,
        "spectral_norm(220) output mismatch"
    );
    let spec_speedup = cp_spec_ms / pyc_spec_ms.max(0.01);

    // 3. pgo_dispatch(1.5M) with PGO + LLVM -O3: target >= 3.0x vs CPython 3.14
    let pgo_src = r#"
def kernel(x, y):
    return x * 3 + y - 1

def dispatch_loop(fn, n):
    acc = 0
    for i in range(n):
        acc += fn(i & 255, i & 63)
    return acc

print(dispatch_loop(kernel, 1500000))
"#;
    let pgo_py = dir.join("pgo_disp.py");
    let pgo_prof = dir.join("pgo_disp.pycprof");
    fs::write(&pgo_py, pgo_src).unwrap_or_else(|e| panic!("write pgo_disp: {e}"));

    // Step 3a: Build instrumented binary and collect profile.
    let pgo_gen_exe = dir.join("pgo_disp_gen");
    let pgo_gen_rep = build_executable_from_bytes(
        "pgo_disp_gen",
        pgo_src.as_bytes(),
        &pgo_gen_exe,
        AotOptions {
            backend: CodegenBackend::Cranelift,
            source_path: Some(pgo_py.clone()),
            pgo_instrument: Some(pgo_prof.clone()),
            ..AotOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("build pgo_disp_gen failed: {e}"));
    let gen_out = Command::new(&pgo_gen_rep.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("run pgo_disp_gen failed: {e}"));
    assert!(gen_out.status.success(), "pgo_disp_gen failed");
    assert!(pgo_prof.exists(), "PGO profile was not generated");

    // Step 3b: Build PGO + LLVM -O3 binary and benchmark vs CPython 3.14.
    let pgo_opt_exe = dir.join("pgo_disp_llvm");
    let pgo_opt_rep = build_executable_from_bytes(
        "pgo_disp_opt",
        pgo_src.as_bytes(),
        &pgo_opt_exe,
        AotOptions {
            backend: CodegenBackend::Llvm,
            source_path: Some(pgo_py.clone()),
            pgo_use: Some(pgo_prof),
            ..AotOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("build pgo_disp_opt failed: {e}"));

    let (cp_pgo_ms, cp_pgo_out) = measure_min_ms(|| {
        let (code, out, err) = run_cpython_file(&pgo_py, &dir);
        assert_eq!(code, 0, "cpython pgo_disp failed: {err}");
        out
    });
    let (pyc_pgo_ms, pyc_pgo_out) = measure_min_ms(|| {
        let out = Command::new(&pgo_opt_rep.exe_path)
            .output()
            .unwrap_or_else(|e| panic!("run pgo_disp_opt failed: {e}"));
        assert!(out.status.success(), "pgo_disp_opt exe failed");
        String::from_utf8_lossy(&out.stdout).into_owned()
    });
    assert_eq!(
        pyc_pgo_out, cp_pgo_out,
        "pgo_dispatch(1.5M) output mismatch"
    );
    let pgo_speedup = cp_pgo_ms / pyc_pgo_ms.max(0.01);

    eprintln!(
        "[phase27] fib(36): CPython={cp_fib_ms:.1}ms pyc-llvm={pyc_fib_ms:.1}ms ({fib_speedup:.1}x)\n\
         [phase27] spectral_norm(220): CPython={cp_spec_ms:.1}ms pyc-llvm={pyc_spec_ms:.1}ms ({spec_speedup:.1}x)\n\
         [phase27] pgo_dispatch(1.5M): CPython={cp_pgo_ms:.1}ms pyc-pgo-llvm={pyc_pgo_ms:.1}ms ({pgo_speedup:.1}x)"
    );

    assert!(
        fib_speedup >= 15.0,
        "expected fib(36) >= 15.0x speedup, got {fib_speedup:.2}x (CPython {cp_fib_ms:.1}ms vs pyc {pyc_fib_ms:.1}ms)"
    );
    assert!(
        spec_speedup >= 15.0,
        "expected spectral_norm(220) >= 15.0x speedup, got {spec_speedup:.2}x (CPython {cp_spec_ms:.1}ms vs pyc {pyc_spec_ms:.1}ms)"
    );
    assert!(
        pgo_speedup >= 3.0,
        "expected pgo_dispatch(1.5M) >= 3.0x speedup, got {pgo_speedup:.2}x (CPython {cp_pgo_ms:.1}ms vs pyc {pyc_pgo_ms:.1}ms)"
    );

    let _ = fs::remove_dir_all(&dir);
}
