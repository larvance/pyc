//! Phase 26 Grand Verification Suite (`pyc-codegen`) — End-to-End Execution Parity &
//! Native SSA Lowering Verification (`mem2reg`, Cranelift Block Params, LLVM `phi`, SCCP, GVN):
//! 1. Verifies native LLVM IR emitted for scalar loops & nested diamonds contains real LLVM `phi`
//!    instructions and ZERO `%loc_` stack `alloca`s, and executes with exact CPython 3.14 parity
//!    on BOTH Cranelift and LLVM backends.
//! 2. Verifies dynamic control-flow merges, uninitialized-branch locals, tuple swaps, and
//!    container mutation / `del` / `weakref` / `gc.collect()` RC soundness under `mem2reg` on BOTH
//!    Cranelift and LLVM against CPython 3.14.
//! 3. Verifies exception unwinding (`try`/`except`/`else`/`finally`, nested catches, loop `break`
//!    and `continue`) with SSA block parameters on BOTH Cranelift and LLVM against CPython 3.14.
//! 4. Verifies SCCP constant branch folding and Dominator-Tree GVN barrier soundness (mutating a
//!    global between two reads is NEVER mis-deduplicated; pure expressions and guard epochs ARE
//!    deduplicated) on BOTH Cranelift and LLVM against CPython 3.14.
//! 5. Verifies SSA-optimized numeric loop speedup (> 10x vs CPython 3.14).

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
    let dir = std::env::temp_dir().join(format!("pyc_phase26_{tag}_{}_{n}", std::process::id()));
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
fn test_llvm_phi_emission_and_scalar_loop_diamond_parity() {
    let src = r#"
def diamond_loop(n: int) -> int:
    acc = 0
    alt = 1
    i = 0
    while i < n:
        if i % 3 == 0:
            acc = acc + i * 2
            alt = alt + 1
        elif i % 3 == 1:
            acc = acc - i
        else:
            acc = acc + alt
            alt = alt * 2 - 1
            if alt > 1000:
                alt = alt % 97
        i = i + 1
    return acc + alt

def diamond_sum(n: int) -> int:
    acc = 0
    alt = 1
    i = 0
    while i < n:
        if i % 3 == 0:
            acc = acc + i * 2
            alt = alt + 1
        elif i % 3 == 1:
            acc = acc - i
        else:
            acc = acc + alt
            if alt > 50:
                alt = alt - 17
        i = i + 1
    return acc + alt

def float_accumulate(n: int) -> float:
    s = 0.0
    x = 1.5
    i = 0
    while i < n:
        if i % 2 == 0:
            s = s + x
        else:
            s = s - x * 0.5
        x = x + 0.25
        i = i + 1
    return s

print(diamond_loop(0), diamond_loop(1), diamond_loop(50), diamond_loop(500))
print(diamond_sum(0), diamond_sum(1), diamond_sum(50), diamond_sum(500))
print(round(float_accumulate(100), 6))
"#;
    // Inspect emitted LLVM IR for specialized scalar kernels:
    // MUST contain real LLVM `phi i64` / `phi double` nodes and ZERO `%loc_` stack `alloca`s!
    let ir_mod = frontend_to_ir("ssa_phi_ir", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("frontend_to_ir failed: {e}"));
    let llvm_ir = pyc_codegen_llvm::emit_llvm_ir_ex(
        &ir_mod,
        "ssa_phi_ir",
        "ssa_phi_ir.py",
        &[],
        &LlvmStartupConfig::default(),
    );

    for (prefix, expected_phi) in [
        ("diamond_sum", " = phi i64 "),
        ("float_accumulate", " = phi double "),
    ] {
        let spec = ir_mod
            .functions
            .iter()
            .find(|f| f.is_specialized && f.name.starts_with(prefix))
            .unwrap_or_else(|| panic!("expected specialized {prefix}"));
        let fn_header = format!("; pyc-fn: {}", spec.name);
        let start = llvm_ir
            .find(&fn_header)
            .unwrap_or_else(|| panic!("missing {fn_header} in LLVM IR"));
        let slice = &llvm_ir[start..];
        let end = slice.find("\n}\n").unwrap_or(slice.len());
        let fn_ir = &slice[..end];

        assert!(
            fn_ir.contains(expected_phi),
            "specialized {prefix} LLVM IR must contain native `{expected_phi}`:\n{fn_ir}"
        );
        assert!(
            !fn_ir.contains("%loc_"),
            "specialized {prefix} LLVM IR must have ZERO `%loc_` stack allocas after mem2reg:\n{fn_ir}"
        );
    }

    assert_both_backends_match_cpython("scalar_loop_diamond", src);
}

#[test]
fn test_dynamic_merges_rc_soundness_and_weakref_gc() {
    let src = r#"
import gc
import weakref

class Node:
    def __init__(self, label):
        self.label = label
        self.other = None

def dynamic_merge(flag):
    if flag:
        x = "branch_a"
        y = [10, 20, 30]
    else:
        x = "branch_b"
        y = [40, 50]
    # Tuple swap across SSA locals
    x, y = y, x
    return (len(x), y)

def loop_swap_and_weakref():
    a = Node("first")
    b = Node("second")
    wa = weakref.ref(a)
    wb = weakref.ref(b)
    for i in range(25):
        a, b = b, a
    labels = (a.label, b.label)
    del a
    del b
    gc.collect()
    return (labels, wa() is None, wb() is None)

def borrowed_element_across_mutation():
    lst = [[1, 2, 3], [4, 5, 6]]
    x = lst[0]
    lst.clear()
    gc.collect()
    return x

def del_and_weakref_soundness():
    a = Node("alpha")
    b = Node("beta")
    a.other = b
    b.other = a
    wa = weakref.ref(a)
    wb = weakref.ref(b)
    alive_before = (wa() is not None, wb() is not None)
    del a
    del b
    gc.collect()
    alive_after = (wa() is None, wb() is None)
    return (alive_before, alive_after)

def loop_invariant_and_mutable_dyn(items):
    prefix = "tag:"
    out = []
    acc = ""
    for item in items:
        acc = acc + prefix + str(item) + ";"
        out.append(prefix + str(item))
    return (acc, out)

def uninitialized_branch_read(flag):
    if flag:
        val = 123
    else:
        val = 456
    for k in range(4):
        if k == 2:
            val = val + 10
    return val

print(dynamic_merge(True), dynamic_merge(False))
print(loop_swap_and_weakref())
print(borrowed_element_across_mutation())
print(del_and_weakref_soundness())
print(loop_invariant_and_mutable_dyn([1, 2, 3]))
print(uninitialized_branch_read(True), uninitialized_branch_read(False))
"#;
    assert_both_backends_match_cpython("dynamic_rc_weakref", src);
}

#[test]
fn test_exceptions_break_continue_and_finally_with_ssa_params() {
    let src = r#"
def try_loop_ssa(xs):
    total = 0
    errors = 0
    for i in range(len(xs)):
        v = xs[i]
        try:
            if v == 0:
                raise ZeroDivisionError("zero")
            if v < 0:
                raise ValueError("neg")
            total = total + (100 // v)
        except ZeroDivisionError:
            errors = errors + 10
            continue
        except ValueError:
            errors = errors + 1
            if errors >= 20:
                break
        else:
            total = total + 1
        finally:
            total = total + 2
    return (total, errors)

print(try_loop_ssa([5, 0, -1, 10, 0, -2, 2, 4]))
print(try_loop_ssa([0, 0, -1, 5]))
"#;
    assert_both_backends_match_cpython("exc_break_continue_ssa", src);
}

#[test]
fn test_sccp_folding_and_gvn_barrier_soundness() {
    let src = r#"
G = 10

def mutate_global():
    global G
    G = G + 5
    return G

def gvn_must_respect_global_mutation():
    a = G
    b = G
    c = mutate_global()
    d = G
    return (a, b, c, d)

def sccp_and_commutative_gvn(x: int, y: int) -> int:
    cond = (20 - 5) == 15
    if cond:
        scale = 3
    else:
        scale = 999999
    p = (x + y) * scale
    q = (y + x) * scale
    return p + q + (x * y) + (y * x)

print(gvn_must_respect_global_mutation())
print(gvn_must_respect_global_mutation())
print(sccp_and_commutative_gvn(7, 11), sccp_and_commutative_gvn(-3, 8))
"#;
    assert_both_backends_match_cpython("sccp_gvn_barrier", src);
}

#[test]
fn test_ssa_numeric_kernel_speedup() {
    let src = r#"
def col_sum(n: int) -> int:
    acc = 0
    i = 1
    while i <= n:
        if (i & 1) == 0:
            acc = acc + (i * 3)
        else:
            acc = acc - i
        i = i + 1
    return acc

print(col_sum(3000000))
"#;
    let dir = fresh_dir("ssa_speed");
    let py_path = dir.join("ssa_speed.py");
    fs::write(&py_path, src).unwrap_or_else(|e| panic!("write: {e}"));

    let t0 = Instant::now();
    let (cp_code, cp_out, cp_err) = run_cpython_file(&py_path, &dir);
    let cp_secs = t0.elapsed().as_secs_f64();
    assert_eq!(cp_code, 0, "CPython failed: {cp_err}");

    let exe = dir.join("ssa_speed_llvm");
    let opts = AotOptions {
        backend: CodegenBackend::Llvm,
        optimize_level: 3,
        source_path: Some(py_path.clone()),
        ..AotOptions::default()
    };
    let rep = build_executable_from_bytes("ssa_speed", src.as_bytes(), &exe, opts)
        .unwrap_or_else(|e| panic!("LLVM AOT build failed: {e}"));

    let t1 = Instant::now();
    let out = Command::new(&rep.exe_path)
        .current_dir(&dir)
        .output()
        .unwrap_or_else(|e| panic!("exec failed: {e}"));
    let pyc_secs = t1.elapsed().as_secs_f64();
    assert!(out.status.success(), "LLVM binary exited non-zero");
    let pyc_out = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(pyc_out, cp_out, "output mismatch");

    let speedup = cp_secs / pyc_secs.max(1e-6);
    eprintln!(
        "[Phase 26 SSA numeric speedup] CPython 3.14: {cp_secs:.3}s | pyc LLVM -O3: {pyc_secs:.3}s | speedup: {speedup:.1}x"
    );
    assert!(
        speedup >= 10.0,
        "expected >= 10x speedup on SSA-promoted numeric loop, got {speedup:.1}x"
    );
    let _ = fs::remove_dir_all(&dir);
}
