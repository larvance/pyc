//! Phase 25 Grand Verification Suite — Full Frame Introspection, Chained Exceptions,
//! `sys.settrace` / `sys.setprofile`, PEP 669 `sys.monitoring`, `traceback`, `inspect`,
//! and `warnings`:
//! 1. Chained exceptions (`raise B from A`, implicit `__context__`, `raise B from None`,
//!    bare `raise`, `exc.__traceback__`, `with_traceback`, `add_note`/`__notes__`,
//!    `sys.exc_info()`, `sys.exception()`, `traceback.format_exception`, uncaught stderr)
//!    against CPython 3.14 on both Cranelift and LLVM.
//! 2. Frame introspection (`sys._getframe`, `f_back`, `f_code.co_*`, `f_locals`, `f_globals`,
//!    `locals()`, `vars()`, `inspect.currentframe()`, `inspect.stack()`, `inspect.getframeinfo()`)
//!    against CPython 3.14 on both Cranelift and LLVM.
//! 3. Tracing & profiling (`sys.settrace` line stepping, `sys.setprofile`, PEP 669
//!    `sys.monitoring` `PY_START`/`LINE`/`PY_RETURN`/`CALL`/`RAISE`/`DISABLE`/`restart_events`)
//!    against CPython 3.14 on both Cranelift and LLVM.
//! 4. `warnings` (`warn`, `simplefilter`, `filterwarnings`, `catch_warnings(record=True)`,
//!    `action="error"`, `"ignore"`, `"once"`, `formatwarning`, standard Warning subclasses)
//!    against CPython 3.14 on both Cranelift and LLVM.
//! 5. Zero-overhead numeric guard: pure numeric kernels have `uses_tracing == false`,
//!    `uses_frame_introspection == false`, `frame_layout == None`, zero shadow-stack or
//!    tracing calls in emitted LLVM IR, and beat CPython 3.14 by > 10x.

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
    let dir = std::env::temp_dir().join(format!("pyc_phase25_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

/// Runs a `.py` file under `/usr/bin/python3.14` and returns `(exit_code, stdout, stderr)`.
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

/// Compiles `py_path` with `pyc` using `backend` and runs it, returning `(exit_code, stdout, stderr)`.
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

/// Strips PEP 657 column caret-underline lines (composed purely of spaces, `^`, `~`) emitted by
/// CPython 3.11+ inside traceback blocks so structural traceback formatting can be compared cleanly.
fn strip_caret_lines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for line in s.split_inclusive('\n') {
        let trimmed = line.trim();
        let is_caret = !trimmed.is_empty() && trimmed.chars().all(|c| c == '^' || c == '~');
        if !is_caret {
            out.push_str(line);
        }
    }
    out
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
            strip_caret_lines(&out),
            strip_caret_lines(&cp_out),
            "stdout mismatch on {tag} ({backend:?})\n--- pyc ---\n{out}\n--- cpython ---\n{cp_out}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chained_exceptions_and_traceback_parity() {
    let src = r#"
import sys
import traceback

def inner_boom():
    raise ValueError("root cause")

def middle_explicit():
    try:
        inner_boom()
    except ValueError as e:
        raise RuntimeError("wrapped explicit") from e

def middle_implicit():
    try:
        inner_boom()
    except ValueError:
        raise KeyError("missing_k")

def middle_suppressed():
    try:
        inner_boom()
    except ValueError:
        raise TypeError("clean error") from None

def middle_bare_reraise():
    try:
        inner_boom()
    except ValueError:
        raise

# 1. Explicit chaining (`raise B from A`)
try:
    middle_explicit()
except RuntimeError as exc:
    print("EXPLICIT:", type(exc).__name__, exc.args)
    print("EXPLICIT_CAUSE:", type(exc.__cause__).__name__, exc.__cause__.args)
    print("EXPLICIT_CTX:", type(exc.__context__).__name__, exc.__context__ is exc.__cause__)
    print("EXPLICIT_SUPPRESS:", exc.__suppress_context__)
    exc.add_note("note one")
    exc.add_note("note two")
    print("NOTES:", exc.__notes__)
    ei = sys.exc_info()
    print("EXC_INFO:", ei[0].__name__, ei[1] is exc, ei[2] is exc.__traceback__)
    print("SYS_EXC:", sys.exception() is exc)
    # Walk traceback linked list
    frames = []
    tb = exc.__traceback__
    while tb is not None:
        frames.append((tb.tb_frame.f_code.co_name, tb.tb_lineno))
        tb = tb.tb_next
    print("TB_WALK:", frames)
    print("FMT_EXPLICIT_BEGIN")
    print("".join(traceback.format_exception(exc)), end="")
    print("FMT_EXPLICIT_END")

# Outside except: sys.exc_info() / sys.exception() are cleared
print("OUTSIDE:", sys.exc_info(), sys.exception())

# 2. Implicit chaining (`__context__`)
try:
    middle_implicit()
except KeyError as exc:
    print("IMPLICIT:", type(exc).__name__, str(exc))
    print("IMPLICIT_CAUSE:", exc.__cause__)
    print("IMPLICIT_CTX:", type(exc.__context__).__name__, str(exc.__context__))
    print("IMPLICIT_SUPPRESS:", exc.__suppress_context__)
    print("FMT_IMPLICIT_BEGIN")
    print("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), end="")
    print("FMT_IMPLICIT_END")

# 3. Suppressed context (`raise B from None`)
try:
    middle_suppressed()
except TypeError as exc:
    print("SUPP:", type(exc).__name__, str(exc))
    print("SUPP_CAUSE:", exc.__cause__)
    print("SUPP_CTX:", type(exc.__context__).__name__)
    print("SUPP_FLAG:", exc.__suppress_context__)
    print("FMT_SUPP_BEGIN")
    print("".join(traceback.format_exception(exc)), end="")
    print("FMT_SUPP_END")

# 4. Bare re-raise preserves inner_boom frame
try:
    middle_bare_reraise()
except ValueError as exc:
    names = []
    tb = exc.__traceback__
    while tb is not None:
        names.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    print("BARE_FRAMES:", names)

# 5. Nested except restores outer sys.exc_info()
try:
    raise ValueError("outer")
except ValueError as outer_e:
    try:
        raise KeyError("inner")
    except KeyError as inner_e:
        print("NESTED_INNER:", type(sys.exception()).__name__, str(sys.exception()))
    print("NESTED_OUTER:", sys.exception() is outer_e, str(sys.exception()))

# 6. with_traceback & format_exception_only & extract_tb & format_exc
try:
    inner_boom()
except ValueError as orig:
    orig_tb = orig.__traceback__
    fresh = RuntimeError("borrowed").with_traceback(orig_tb)
    print("WITH_TB:", fresh.__traceback__ is orig_tb)
    print("ONLY:", traceback.format_exception_only(type(fresh), fresh))
    ex = traceback.extract_tb(orig_tb)
    print("EXTRACT:", [(f.name, f.lineno) for f in ex])
    fexc = traceback.format_exc()
    print("FORMAT_EXC_HAS_VAL:", "ValueError: root cause" in fexc)
"#;
    assert_both_backends_match_cpython("chained_exc", src);

    // Also verify uncaught chained exception formatting on stderr (exit code != 0)!
    let uncaught_src = r#"
def step1():
    raise ValueError("low level failure")

def step2():
    try:
        step1()
    except ValueError as err:
        e = RuntimeError("high level failure")
        e.add_note("context detail")
        raise e from err

step2()
"#;
    let dir = fresh_dir("uncaught_chain");
    let py_path = dir.join("uncaught_chain.py");
    fs::write(&py_path, uncaught_src)
        .unwrap_or_else(|e| panic!("write {}: {e}", py_path.display()));
    let (cp_code, _, cp_err) = run_cpython_file(&py_path, &dir);
    assert_ne!(cp_code, 0);

    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let (code, _, err) = run_aot_file("uncaught_chain", &py_path, &dir, backend);
        assert_ne!(code, 0, "expected non-zero exit code on {backend:?}");
        assert_eq!(
            strip_caret_lines(&err),
            strip_caret_lines(&cp_err),
            "uncaught chained stderr mismatch ({backend:?})\n--- pyc ---\n{err}\n--- cpython ---\n{cp_err}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_frame_introspection_and_inspect_parity() {
    let src = r#"
import sys
import inspect

GLOBAL_TAG = "top_secret"

def leaf(x, y):
    z = x + y
    f0 = sys._getframe(0)
    f1 = sys._getframe(1)
    f2 = sys._getframe(2)
    print("F0:", f0.f_code.co_name, f0.f_code.co_argcount, f0.f_lineno)
    print("F1:", f1.f_code.co_name, f1.f_back is f2, f2.f_code.co_name)
    print("F0_GLOBALS_TAG:", f0.f_globals["GLOBAL_TAG"])
    loc_keys = sorted(k for k in f0.f_locals.keys() if not k.startswith("f"))
    print("F0_LOCALS:", [(k, f0.f_locals[k]) for k in loc_keys])
    lbuiltin = locals()
    vbuiltin = vars()
    print("LOCALS_BUILTIN:", lbuiltin["x"], lbuiltin["y"], lbuiltin["z"])
    print("VARS_BUILTIN:", vbuiltin["x"], vbuiltin["y"], vbuiltin["z"])
    cf = inspect.currentframe()
    print("INSPECT_CF:", cf.f_code.co_name, cf.f_back.f_code.co_name)
    fi = inspect.getframeinfo(f1)
    print("FRAMEINFO:", fi.function, fi.lineno)
    st = inspect.stack()
    print("STACK_FUNCS:", [entry.function for entry in st])
    return z * 2

def middle(a):
    b = a + 10
    return leaf(a, b)

class Demo:
    """   Indented doc.
    Second line.
    """
    pass

print("RESULT:", middle(5))
print("PRED:", inspect.isfunction(leaf), inspect.isclass(Demo), inspect.ismodule(sys))
print("DOC:", repr(inspect.getdoc(Demo)))
print("MRO:", [c.__name__ for c in inspect.getmro(Demo)])
"#;
    assert_both_backends_match_cpython("frame_inspect", src);
}

#[test]
fn test_settrace_setprofile_and_pep669_monitoring_parity() {
    let src = r#"
import sys

def compute(n):
    total = 0
    for i in range(n):
        if i % 2 == 0:
            total = total + i
        else:
            total = total + 1
    return total

# 1. sys.settrace line stepping + call/return
trace_log = []
def tracer(frame, event, arg):
    name = frame.f_code.co_name
    if name == "compute":
        if event == "return":
            trace_log.append((event, name, arg))
        elif event == "line":
            trace_log.append((event, name, frame.f_lineno))
        else:
            trace_log.append((event, name))
    return tracer

print("GETTRACE_BEFORE:", sys.gettrace())
sys.settrace(tracer)
print("GETTRACE_SET:", sys.gettrace() is tracer)
res = compute(4)
sys.settrace(None)
print("GETTRACE_AFTER:", sys.gettrace())
print("COMPUTE_RES:", res)
print("TRACE_EVENTS:", trace_log)

# 2. sys.setprofile call/return
prof_log = []
def helper(k):
    return k * 3

def profiler(frame, event, arg):
    name = frame.f_code.co_name
    if name == "helper" and event in ("call", "return"):
        prof_log.append((event, name, arg if event == "return" else None))

sys.setprofile(profiler)
print("GETPROF_SET:", sys.getprofile() is profiler)
hv = helper(7)
sys.setprofile(None)
print("HELPER_RES:", hv)
print("PROF_EVENTS:", prof_log)

# 3. PEP 669 sys.monitoring
mon = sys.monitoring
tid = mon.DEBUGGER_ID
mon.use_tool_id(tid, "pyc_test_dbg")
print("TOOL_NAME:", mon.get_tool(tid))

mon_events = []
def on_start(code, offset):
    if code.co_name in ("target_a", "target_b"):
        mon_events.append(("PY_START", code.co_name))

def on_return(code, offset, retval):
    if code.co_name in ("target_a", "target_b"):
        mon_events.append(("PY_RETURN", code.co_name, retval))

def on_line(code, line_number):
    if code.co_name == "target_b":
        mon_events.append(("LINE", code.co_name, line_number))

def on_raise(code, offset, exc):
    if code.co_name == "target_err":
        mon_events.append(("RAISE", code.co_name, type(exc).__name__))

def on_call(code, offset, callable_obj, arg0):
    if code.co_name == "target_a":
        cname = getattr(callable_obj, "__name__", str(callable_obj))
        mon_events.append(("CALL", code.co_name, cname, arg0))

def target_b(v):
    x = v + 1
    return x * 2

def target_a(n):
    return target_b(n)

def target_err():
    try:
        raise ValueError("boom")
    except ValueError:
        return "caught"

ev_mask = (
    mon.events.PY_START
    | mon.events.PY_RETURN
    | mon.events.LINE
    | mon.events.RAISE
    | mon.events.CALL
)
mon.register_callback(tid, mon.events.PY_START, on_start)
mon.register_callback(tid, mon.events.PY_RETURN, on_return)
mon.register_callback(tid, mon.events.LINE, on_line)
mon.register_callback(tid, mon.events.RAISE, on_raise)
mon.register_callback(tid, mon.events.CALL, on_call)
mon.set_events(tid, ev_mask)
print("GET_EVENTS:", mon.get_events(tid) == ev_mask)

out_a = target_a(5)
out_e = target_err()

# Verify DISABLE suppresses subsequent events at a site until restart_events()
dis_hits = []
def on_start_once(code, offset):
    if code.co_name == "ping":
        dis_hits.append(code.co_name)
        return mon.DISABLE

def ping(k):
    return k + 1

mon.set_events(tid, mon.events.NO_EVENTS)
mon.register_callback(tid, mon.events.PY_START, on_start_once)
mon.set_events(tid, mon.events.PY_START)
p1 = ping(1)
p2 = ping(2)
mon.restart_events()
p3 = ping(3)
print("DISABLE_HITS:", dis_hits, p1, p2, p3)

mon.set_events(tid, mon.events.NO_EVENTS)
mon.free_tool_id(tid)
print("TOOL_AFTER_FREE:", mon.get_tool(tid))
print("MON_OUT:", out_a, out_e)
print("MON_EVENTS:", mon_events)
"#;
    assert_both_backends_match_cpython("trace_monitor", src);
}

#[test]
fn test_warnings_parity() {
    let src = r#"
import warnings

# 1. catch_warnings(record=True) with always / ignore / once
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    warnings.warn("first deprec", DeprecationWarning)
    warnings.warn("second runtime", RuntimeWarning)
    print("ALWAYS_LEN:", len(w))
    print("ALWAYS_ITEMS:", [(x.category.__name__, str(x.message)) for x in w])

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("ignore")
    warnings.warn("silenced", UserWarning)
    print("IGNORE_LEN:", len(w))

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("once")
    for _ in range(3):
        warnings.warn("only once", UserWarning)
    print("ONCE_LEN:", len(w), str(w[0].message))

# 2. action="error" raises the warning class as an exception
with warnings.catch_warnings(record=True):
    warnings.simplefilter("error", DeprecationWarning)
    try:
        warnings.warn("fatal deprec", DeprecationWarning)
    except DeprecationWarning as e:
        print("CAUGHT_WARN_ERR:", type(e).__name__, str(e))

# 3. filterwarnings regex matching on message and custom UserWarning subclass
class CustomWarning(UserWarning):
    pass

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    warnings.filterwarnings("ignore", message="skip.*")
    warnings.warn("skip this one", CustomWarning)
    warnings.warn("keep this one", CustomWarning)
    print("FILTER_ITEMS:", [(x.category.__name__, str(x.message)) for x in w])

# 4. formatwarning exact format
fmt = warnings.formatwarning("hello warn", UserWarning, "demo.py", 42, line="x = 1")
print("FORMATWARNING:", repr(fmt))
"#;
    assert_both_backends_match_cpython("warnings_mod", src);
}

#[test]
fn test_zero_overhead_numeric_guard() {
    let src = r#"
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

def hot_loop(n):
    acc = 0.0
    x = 0.0001
    i = 0
    while i < n:
        acc = acc + x * x - 0.5 * x
        x = x + 0.000001
        i = i + 1
    return acc

print(fib(30), round(hot_loop(5000000), 6))
"#;
    let opts = AotOptions {
        backend: CodegenBackend::Llvm,
        ..AotOptions::default()
    };
    let ir = frontend_to_ir("numeric_guard", src.as_bytes(), opts.clone())
        .unwrap_or_else(|e| panic!("frontend_to_ir failed: {e}"));
    assert!(
        !ir.uses_tracing,
        "pure numeric module must not set uses_tracing"
    );
    assert!(
        !ir.uses_frame_introspection,
        "pure numeric module must not set uses_frame_introspection"
    );
    assert!(!ir.trace_enabled, "trace_enabled must default to false");
    for f in &ir.functions {
        assert!(
            f.frame_layout.is_none(),
            "pure numeric function {} must not allocate FrameLayout",
            f.name
        );
    }

    // Verify emitted LLVM IR for specialized `fib$i` and `hot_loop$i` contains zero shadow-stack / tracing calls!
    let ll = pyc_codegen_llvm::emit_llvm_ir_ex(
        &ir,
        "numeric_guard.py",
        "",
        &[],
        &LlvmStartupConfig::default(),
    );
    for prefix in ["fib", "hot_loop"] {
        let spec = ir
            .functions
            .iter()
            .find(|f| f.is_specialized && f.name.starts_with(prefix))
            .unwrap_or_else(|| panic!("expected specialized {prefix} function"));
        let marker = format!("; pyc-fn: {}", spec.name);
        let start = ll
            .find(&marker)
            .unwrap_or_else(|| panic!("specialized fn {marker} missing in LLVM IR"));
        let end = ll[start..]
            .find("\n}\n")
            .unwrap_or_else(|| panic!("end of specialized fn {marker} missing"))
            + start
            + 3;
        let fn_ll = &ll[start..end];
        for forbidden in [
            "pyc_rt_tb_push",
            "pyc_rt_tb_set_line",
            "pyc_rt_tb_pop",
            "pyc_rt_tb_pop_ret",
            "pyc_rt_frame_set_local",
        ] {
            assert!(
                !fn_ll.contains(forbidden),
                "pure numeric specialized {prefix} must NOT call {forbidden}:\n{fn_ll}"
            );
        }
    }

    // Also run compiled binary and verify parity + zero-overhead speedup vs CPython 3.14.
    let dir = fresh_dir("numeric_guard");
    let py_path = dir.join("numeric_guard.py");
    fs::write(&py_path, src).unwrap_or_else(|e| panic!("write {}: {e}", py_path.display()));

    let t_cp = Instant::now();
    let (cp_code, cp_out, _) = run_cpython_file(&py_path, &dir);
    let cp_secs = t_cp.elapsed().as_secs_f64();
    assert_eq!(cp_code, 0);

    let exe = dir.join("prog_numeric_guard");
    let rep = build_executable_from_bytes("numeric_guard", src.as_bytes(), &exe, opts)
        .unwrap_or_else(|e| panic!("LLVM build failed: {e}"));
    let t_pyc = Instant::now();
    let out = Command::new(&rep.exe_path)
        .current_dir(&dir)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    let pyc_secs = t_pyc.elapsed().as_secs_f64();
    assert!(out.status.success());
    let pyc_out = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(pyc_out, cp_out);

    let speedup = cp_secs / pyc_secs.max(1e-6);
    eprintln!(
        "[phase25 numeric guard] fib(30)+hot_loop(5M): CPython={:.3}s, pyc-llvm={:.4}s ({:.1}x speedup)",
        cp_secs, pyc_secs, speedup
    );
    let min_speedup = if cfg!(debug_assertions) { 5.0 } else { 10.0 };
    assert!(
        speedup >= min_speedup,
        "expected >= {min_speedup:.1}x speedup on numeric guard, got {speedup:.2}x"
    );
    let _ = fs::remove_dir_all(&dir);
}
