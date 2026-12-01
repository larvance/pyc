//! Phase 28 Grand Verification Suite (`pyc-codegen`) — General `while`-Loop Buffer Pinning,
//! Scalar Evolution (SCEV) Bounds & Overflow Proofs, O(1) Contiguous Slicing / Slice Assignment,
//! Loop-Body Temp Draining, and Macro-Benchmark Targets:
//! 1. Verifies in-place quicksort, iterative mergesort, binary search, two-pointer reversal,
//!    negative-index `while`-loop accesses, `IndexError` propagation, `i64::MIN`/`BigInt` overflow
//!    boundaries, and mid-loop list widening OSR deopt on BOTH Cranelift and LLVM vs CPython 3.14.
//! 2. Verifies O(1) contiguous slicing (`a[lo:hi]`, `a[:]`), negative/extended slices (`a[::-1]`,
//!    `a[8:1:-2]`), `tuple`/`bytes` slicing, homogeneous & widening slice assignment (`a[lo:hi] = b`,
//!    growing/shrinking/insertion/aliased self-assignment), extended slice assignment, and
//!    `ValueError` handling on BOTH Cranelift and LLVM vs CPython 3.14.
//! 3. Verifies structural IR guarantees: `fannkuch` pins its `list[i64]` buffers (`PinBuffer` +
//!    `BufLoadI64`/`BufStoreI64`) and `json_regex`'s `run_workload` emits loop back-edge
//!    `@pyc_rt_drain_temps()` despite control-flow splitting across `if m:`.
//! 4. Verifies measured LLVM `-O3` performance vs CPython 3.14: `fannkuch(9) >= 12.0x` and
//!    (under release runtime) `json_regex(2K) >= 1.5x`, with exact stdout parity.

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
    let dir = std::env::temp_dir().join(format!("pyc_phase28_{tag}_{}_{n}", std::process::id()));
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

fn measure_min_ms<F: FnMut() -> String>(mut f: F) -> (f64, String) {
    let mut best = f64::INFINITY;
    let mut out = String::new();
    for _ in 0..3 {
        let t0 = Instant::now();
        out = f();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
        }
    }
    (best, out)
}

const FANNKUCH_SRC: &str = r#"
def fannkuch(n):
    perm1 = list(range(n))
    perm = list(range(n))
    count = [0] * n
    r = n
    max_flips = 0
    checksum = 0
    perm_count = 0
    while True:
        while r != 1:
            count[r - 1] = r
            r -= 1
        for i in range(n):
            perm[i] = perm1[i]
        flips = 0
        k = perm[0]
        while k != 0:
            i = 0
            j = k
            while i < j:
                t = perm[i]
                perm[i] = perm[j]
                perm[j] = t
                i += 1
                j -= 1
            flips += 1
            k = perm[0]
        if flips > max_flips:
            max_flips = flips
        if (perm_count & 1) == 0:
            checksum += flips
        else:
            checksum -= flips
        while True:
            if r == n:
                return checksum, max_flips
            p0 = perm1[0]
            i = 0
            while i < r:
                perm1[i] = perm1[i + 1]
                i += 1
            perm1[r] = p0
            count[r] -= 1
            if count[r] > 0:
                break
            r += 1
        perm_count += 1

print(fannkuch(9))
"#;

const JSON_REGEX_SRC: &str = r#"
import json
import re

def run_workload(n):
    pat = re.compile(r"item_(\d+)")
    total = 0
    for i in range(n):
        rec = {"id": i, "tag": f"item_{i}", "vals": [i, i + 1, i + 2]}
        s = json.dumps(rec)
        back = json.loads(s)
        m = pat.search(back["tag"])
        if m:
            total += int(m.group(1)) + back["vals"][2]
    return total

print(run_workload(2000))
"#;

#[test]
fn test_while_loop_algorithms_negative_indexing_and_osr_soundness() {
    let src = r#"
def quicksort_inplace(a):
    stack = [(0, len(a) - 1)]
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        pivot = a[(lo + hi) // 2]
        i = lo
        j = hi
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                t = a[i]
                a[i] = a[j]
                a[j] = t
                i += 1
                j -= 1
        if lo < j:
            stack.append((lo, j))
        if i < hi:
            stack.append((i, hi))
    return a

def mergesort_iter(a):
    n = len(a)
    buf = [0] * n
    width = 1
    while width < n:
        left = 0
        while left < n:
            mid = left + width
            if mid > n:
                mid = n
            right = left + width * 2
            if right > n:
                right = n
            i = left
            j = mid
            k = left
            while i < mid and j < right:
                if a[i] <= a[j]:
                    buf[k] = a[i]
                    i += 1
                else:
                    buf[k] = a[j]
                    j += 1
                k += 1
            while i < mid:
                buf[k] = a[i]
                i += 1
                k += 1
            while j < right:
                buf[k] = a[j]
                j += 1
                k += 1
            left += width * 2
        i = 0
        while i < n:
            a[i] = buf[i]
            i += 1
        width *= 2
    return a

def binary_search(a, target):
    lo = 0
    hi = len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        v = a[mid]
        if v == target:
            return mid
        if v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

def reverse_and_neg_index(n):
    a = list(range(n))
    i = 0
    j = n - 1
    while i < j:
        t = a[i]
        a[i] = a[j]
        a[j] = t
        i += 1
        j -= 1
    # Negative-index reads & writes inside a while loop
    s = 0
    k = 0
    while k < n:
        s += a[-1 - k] * (k + 1)
        a[-1 - k] = a[-1 - k] + 10
        k += 1
    return s, a[:5], a[-5:]

def widen_mid_loop(n):
    a = list(range(n))
    i = 0
    while i < n:
        if i == 4:
            a[i] = "widened"
        elif i == 7:
            a[i] = (1 << 62) * 4 + 99
        else:
            a[i] = a[i] * 3
        i += 1
    return a

def min_i64_no_wrap():
    a = [-(1 << 63), (1 << 63) - 1]
    i = 0
    out = []
    while i < 2:
        x = a[i]
        out.append(x - 1)
        out.append(x + 1)
        i += 1
    return out

def oob_read(n):
    a = list(range(n))
    i = 0
    s = 0
    while i <= n:
        s += a[i]
        i += 1
    return s

def oob_neg_write(n):
    a = list(range(n))
    i = 1
    while i <= n + 1:
        a[-i] = i
        i += 1
    return a

data1 = [(i * 37 + 13) % 97 - 48 for i in range(60)]
data2 = list(data1)
s1 = quicksort_inplace(data1)
s2 = mergesort_iter(data2)
print(s1 == s2, s1[:10], s1[-10:])
print([binary_search(s1, q) for q in [-48, -1, 0, 17, 48, 999]])
print(reverse_and_neg_index(20))
print(widen_mid_loop(10))
print(min_i64_no_wrap())

try:
    oob_read(5)
    print("UNEXPECTED_OOB_READ")
except IndexError:
    print("CAUGHT_OOB_READ")

try:
    oob_neg_write(5)
    print("UNEXPECTED_OOB_WRITE")
except IndexError:
    print("CAUGHT_OOB_WRITE")
"#;
    assert_both_backends_match_cpython("while_algos_osr", src);
}

#[test]
fn test_contiguous_and_extended_slicing_and_slice_assignment() {
    let src = r#"
# 1. Contiguous and extended slicing across list[i64], list[f64], list[bool], tuple, bytes
ai = list(range(12))
af = [float(i) * 0.5 for i in range(10)]
ab = [i % 2 == 0 for i in range(10)]
tp = tuple(range(10))
bs = b"abcdefghij"

print(ai[:], ai[2:8], ai[-5:-1], ai[5:2], ai[-100:3], ai[9:100])
print(ai[::-1], ai[1:10:2], ai[10:1:-2], ai[::3], ai[::-3])
print(af[1:6], af[::-2])
print(ab[2:8], ab[::-1])
print(tp[2:7], tp[::-2], bs[1:8], bs[::-1])

# 2. Homogeneous slice assignment: same-len, grow, shrink, empty insert, delete, aliased self-slice
a = list(range(10))
a[2:5] = [20, 30, 40]
print("same:", a)
a[1:3] = [100, 101, 102, 103]
print("grow:", a)
a[3:8] = [9]
print("shrink:", a)
a[2:2] = [77, 88]
print("insert:", a)
a[5:2] = [999]
print("inv_insert:", a)
a[4:6] = []
print("del:", a)
a[1:5] = a[0:4]
print("alias:", a)
a[-3:-1] = [500, 501, 502]
print("neg:", a)

# 3. Float and bool homogeneous slice assignment + widening slice assignment
f = [0.0, 1.0, 2.0, 3.0, 4.0]
f[1:4] = [10.5, 20.5]
print("float:", f)
b = [True, False, True, False]
b[1:3] = [True, True, False]
print("bool:", b)
w = [1, 2, 3, 4, 5]
w[1:3] = ["x", "y", "z"]
print("widen:", w)

# 4. Extended slice assignment (positive and negative steps)
e = list(range(10))
e[0:10:2] = [10, 20, 30, 40, 50]
print("ext_pos:", e)
e[9:0:-2] = [90, 70, 50, 30, 10]
print("ext_neg:", e)

# 5. Error paths: step=0 and mismatched extended slice length
def bad_step0_get():
    return ai[::0]

def bad_step0_set():
    ai[::0] = [1]

def bad_ext_mismatch():
    e[0:6:2] = [1, 2]

for label, fn in [
    ("step0_get", bad_step0_get),
    ("step0_set", bad_step0_set),
    ("ext_mismatch", bad_ext_mismatch),
]:
    try:
        fn()
        print("UNEXPECTED", label)
    except ValueError:
        print("CAUGHT_VALUE_ERROR", label)
"#;
    assert_both_backends_match_cpython("slicing_and_slice_assign", src);
}

#[test]
fn test_fannkuch_ir_pinning_and_json_regex_loop_drain_ir() {
    // 1. Structural IR check for fannkuch: must pin list[i64] buffers and emit BufLoadI64/BufStoreI64!
    let fk_mod = frontend_to_ir(
        "fannkuch_ir",
        FANNKUCH_SRC.as_bytes(),
        AotOptions::default(),
    )
    .unwrap_or_else(|e| panic!("frontend_to_ir(fannkuch) failed: {e}"));
    let fk_llvm = pyc_codegen_llvm::emit_llvm_ir_ex(
        &fk_mod,
        "fannkuch_ir",
        "",
        &[],
        &LlvmStartupConfig::default(),
    );
    let pin_count = fk_llvm.matches("@pyc_rt_pin_buffer(").count();
    assert!(
        pin_count >= 3,
        "expected fannkuch to pin all 3 list[i64] arrays (perm, perm1, count), found {pin_count} pin calls"
    );
    let mut saw_buf_load = false;
    let mut saw_buf_store = false;
    for func in &fk_mod.functions {
        if func.name.starts_with("fannkuch") {
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if matches!(inst.op, pyc_ir::IrOp::BufLoadI64(_, _)) {
                        saw_buf_load = true;
                    }
                    if matches!(inst.op, pyc_ir::IrOp::BufStoreI64(_, _, _)) {
                        saw_buf_store = true;
                    }
                }
            }
        }
    }
    assert!(saw_buf_load, "expected BufLoadI64 in optimized fannkuch IR");
    assert!(
        saw_buf_store,
        "expected BufStoreI64 in optimized fannkuch IR"
    );

    // 2. Structural IR check for json_regex: run_workload loop back-edge MUST emit drain_temps!
    let jr_mod = frontend_to_ir(
        "json_regex_ir",
        JSON_REGEX_SRC.as_bytes(),
        AotOptions::default(),
    )
    .unwrap_or_else(|e| panic!("frontend_to_ir(json_regex) failed: {e}"));
    let jr_llvm = pyc_codegen_llvm::emit_llvm_ir_ex(
        &jr_mod,
        "json_regex_ir",
        "",
        &[],
        &LlvmStartupConfig::default(),
    );
    let mut in_run_workload = false;
    let mut saw_drain = false;
    for line in jr_llvm.lines() {
        if line.starts_with("; pyc-fn: run_workload") {
            in_run_workload = true;
            continue;
        }
        if in_run_workload {
            if line.contains("@pyc_rt_drain_temps()") {
                saw_drain = true;
            }
            if line == "}" {
                break;
            }
        }
    }
    assert!(
        saw_drain,
        "expected @pyc_rt_drain_temps() on loop back-edge inside json_regex run_workload"
    );

    // 3. Exact CPython 3.14 parity on BOTH Cranelift and LLVM for fannkuch(9) and json_regex(2K)!
    assert_both_backends_match_cpython("fannkuch_parity", FANNKUCH_SRC);
    assert_both_backends_match_cpython("json_regex_parity", JSON_REGEX_SRC);
}

#[test]
fn test_phase28_macro_benchmark_performance_gates() {
    let dir = fresh_dir("perf_gates");

    // 1. fannkuch(9): target >= 12.0x over CPython 3.14 on LLVM -O3
    let fk_py = dir.join("fannkuch9.py");
    fs::write(&fk_py, FANNKUCH_SRC).unwrap_or_else(|e| panic!("write fannkuch9: {e}"));
    let fk_exe = dir.join("fannkuch9_llvm");
    let fk_rep = build_executable_from_bytes(
        "fannkuch9",
        FANNKUCH_SRC.as_bytes(),
        &fk_exe,
        AotOptions {
            backend: CodegenBackend::Llvm,
            source_path: Some(fk_py.clone()),
            ..AotOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("build fannkuch9 failed: {e}"));

    let (cp_fk_ms, cp_fk_out) = measure_min_ms(|| {
        let (code, out, err) = run_cpython_file(&fk_py, &dir);
        assert_eq!(code, 0, "cpython fannkuch9 failed: {err}");
        out
    });
    let (pyc_fk_ms, pyc_fk_out) = measure_min_ms(|| {
        let out = Command::new(&fk_rep.exe_path)
            .output()
            .unwrap_or_else(|e| panic!("run fannkuch9 failed: {e}"));
        assert!(out.status.success(), "fannkuch9 exe failed");
        String::from_utf8_lossy(&out.stdout).into_owned()
    });
    assert_eq!(pyc_fk_out, cp_fk_out, "fannkuch(9) output mismatch");
    let fk_speedup = cp_fk_ms / pyc_fk_ms.max(0.01);

    // 2. json_regex(2K): exact parity always; >= 1.5x over CPython 3.14 under release runtime
    let jr_py = dir.join("json_regex2k.py");
    fs::write(&jr_py, JSON_REGEX_SRC).unwrap_or_else(|e| panic!("write json_regex2k: {e}"));
    let jr_exe = dir.join("json_regex2k_llvm");
    let jr_rep = build_executable_from_bytes(
        "json_regex2k",
        JSON_REGEX_SRC.as_bytes(),
        &jr_exe,
        AotOptions {
            backend: CodegenBackend::Llvm,
            source_path: Some(jr_py.clone()),
            ..AotOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("build json_regex2k failed: {e}"));

    let (cp_jr_ms, cp_jr_out) = measure_min_ms(|| {
        let (code, out, err) = run_cpython_file(&jr_py, &dir);
        assert_eq!(code, 0, "cpython json_regex2k failed: {err}");
        out
    });
    let (pyc_jr_ms, pyc_jr_out) = measure_min_ms(|| {
        let out = Command::new(&jr_rep.exe_path)
            .output()
            .unwrap_or_else(|e| panic!("run json_regex2k failed: {e}"));
        assert!(out.status.success(), "json_regex2k exe failed");
        String::from_utf8_lossy(&out.stdout).into_owned()
    });
    assert_eq!(pyc_jr_out, cp_jr_out, "json_regex(2K) output mismatch");
    let jr_speedup = cp_jr_ms / pyc_jr_ms.max(0.01);

    eprintln!(
        "[phase28] fannkuch(9): CPython={cp_fk_ms:.1}ms pyc-llvm={pyc_fk_ms:.1}ms ({fk_speedup:.1}x)\n\
         [phase28] json_regex(2K): CPython={cp_jr_ms:.1}ms pyc-llvm={pyc_jr_ms:.1}ms ({jr_speedup:.1}x)"
    );

    assert!(
        fk_speedup >= 12.0,
        "expected fannkuch(9) >= 12.0x speedup, got {fk_speedup:.2}x (CPython {cp_fk_ms:.1}ms vs pyc {pyc_fk_ms:.1}ms)"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        jr_speedup >= 1.5,
        "expected json_regex(2K) >= 1.5x speedup in release mode, got {jr_speedup:.2}x (CPython {cp_jr_ms:.1}ms vs pyc {pyc_jr_ms:.1}ms)"
    );

    let _ = fs::remove_dir_all(&dir);
}
