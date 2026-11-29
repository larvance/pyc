//! Phase 18 Grand Verification Suite - Source-Level Extension Retargeter (`pyc-cc`):
//! 1. libclang dual-entry kernel extraction on a real CPython C-API extension: `PyArg_ParseTuple`
//!    marshaling is split from the pure-C kernels, the boxed `PyObject*` entry points keep working
//!    for dynamic callers, and the generated unboxed stub runs hot calls with ZERO `PyObject`
//!    entry (verified by the module's own entry counter and by the IR containing no dynamic call).
//! 2. HPy extension sources recompiled directly against the clean-room pyc headers, with the same
//!    dual-entry split for HPy entry points.
//! 3. Typed Cython (`.pyx`) compiled through the pyc frontend with unboxed scalar loops.
//!
//! All outputs are compared byte-for-byte with CPython 3.14.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_cc::{Abi, CompileRequest, compile_extension, translate_pyx};
use pyc_codegen::{AotOptions, CodegenBackend, frontend_to_ir};
use pyc_ir::{IrOp, NativeStubTable, detect_native_stubs};
use pyc_linker::{LinkOptions, build_project_executable};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase18_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython(dir: &Path, main_src: &str) -> (String, f64) {
    let main_py = dir.join("main.py");
    fs::write(&main_py, main_src).unwrap_or_else(|e| panic!("write main: {e}"));
    let t0 = Instant::now();
    let out = Command::new("/usr/bin/python3.14")
        .arg(&main_py)
        .current_dir(dir)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    let secs = t0.elapsed().as_secs_f64();
    assert!(
        out.status.success(),
        "CPython failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (String::from_utf8_lossy(&out.stdout).into_owned(), secs)
}

fn run_pyc(dir: &Path, main_src: &str, backend: CodegenBackend, tag: &str) -> (String, f64) {
    let main_py = dir.join("main.py");
    fs::write(&main_py, main_src).unwrap_or_else(|e| panic!("write main: {e}"));
    let exe = dir.join(format!("prog_{tag}"));
    let opts = LinkOptions {
        aot: AotOptions {
            backend,
            ..AotOptions::default()
        },
        search_paths: vec![dir.to_path_buf()],
        cache_dir: Some(dir.join(format!(".cache_{tag}"))),
        ..LinkOptions::default()
    };
    let rep = build_project_executable(&main_py, &exe, &opts)
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let t0 = Instant::now();
    let out = Command::new(&rep.exe_path)
        .current_dir(dir)
        .env("PYTHONPATH", dir)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    let secs = t0.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "compiled binary {tag} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, secs)
}

fn cpython_include() -> String {
    let out = Command::new("/usr/bin/python3.14")
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_path('include'))",
        ])
        .output()
        .unwrap_or_else(|e| panic!("python include: {e}"));
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

fn cc_shared(args: &[&str], out: &Path, src: &Path) {
    let res = Command::new("cc")
        .args(["-O2", "-shared", "-fPIC"])
        .args(args)
        .arg("-o")
        .arg(out)
        .arg(src)
        .arg("-lm")
        .output()
        .unwrap_or_else(|e| panic!("cc failed to start: {e}"));
    assert!(
        res.status.success(),
        "cc failed for {}:\n{}",
        src.display(),
        String::from_utf8_lossy(&res.stderr)
    );
}

const KERN_C: &str = r#"
#include <Python.h>

static PyObject *poly(PyObject *self, PyObject *args) {
    double x;
    int n;
    if (!PyArg_ParseTuple(args, "di", &x, &n)) return NULL;
    double acc = 0.0;
    for (int i = 0; i < n; i++) acc = acc * x + (double)i;
    return PyFloat_FromDouble(acc);
}

static PyObject *collatz(PyObject *self, PyObject *args) {
    long n;
    if (!PyArg_ParseTuple(args, "l", &n)) return NULL;
    long steps = 0;
    while (n != 1) {
        n = (n % 2 == 0) ? n / 2 : 3 * n + 1;
        steps++;
    }
    return PyLong_FromLong(steps);
}

static PyObject *mandel(PyObject *self, PyObject *args) {
    double cr, ci;
    int max_iter;
    if (!PyArg_ParseTuple(args, "ddi", &cr, &ci, &max_iter)) return NULL;
    double zr = 0.0, zi = 0.0;
    int it = 0;
    while (it < max_iter && zr * zr + zi * zi <= 4.0) {
        double t = zr * zr - zi * zi + cr;
        zi = 2.0 * zr * zi + ci;
        zr = t;
        it++;
    }
    return PyLong_FromLong(it);
}

static PyObject *safe_half(PyObject *self, PyObject *args) {
    double x;
    if (!PyArg_ParseTuple(args, "d", &x)) return NULL;
    if (x < 0) {
        PyErr_SetString(PyExc_ValueError, "negative");
        return NULL;
    }
    return PyFloat_FromDouble(x * 0.5);
}

static PyMethodDef Methods[] = {
    {"poly", poly, METH_VARARGS, NULL},
    {"collatz", (PyCFunction)collatz, METH_VARARGS, NULL},
    {"mandel", mandel, METH_VARARGS, NULL},
    {"safe_half", safe_half, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mod = { PyModuleDef_HEAD_INIT, "kern", NULL, -1, Methods };

PyMODINIT_FUNC PyInit_kern(void) { return PyModule_Create(&mod); }
"#;

const HOT_BODY: &str = r#"
def hot(n):
    t = 0.0
    c = 0
    for i in range(n):
        t += kern.poly(0.5, 8)
        c += kern.collatz(27 + (i & 7))
    return t, c

t, c = hot(1000000)
print("hot", round(t, 6), c)
print("mandel", kern.mandel(-0.5, 0.5, 200), kern.mandel(2.0, 2.0, 200), kern.mandel(0.0, 0.0, 50))
print("mixed", kern.poly(2, 3), kern.collatz(7))
try:
    bx.safe_half(-1.0)
except ValueError as e:
    print("ValueError", e)
print("half", bx.safe_half(5.0))
try:
    bx.poly("x", 1)
except TypeError:
    print("TypeError poly")
"#;

struct Dual {
    root: PathBuf,
    app: PathBuf,
    cpy: PathBuf,
}

fn build_kern() -> Dual {
    let root = fresh_dir("kern");
    let app = root.join("app");
    let cpy = root.join("cpy");
    fs::create_dir_all(&app).unwrap_or_else(|e| panic!("mkdir: {e}"));
    fs::create_dir_all(&cpy).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let c_path = root.join("kern.c");
    fs::write(&c_path, KERN_C).unwrap_or_else(|e| panic!("write kern.c: {e}"));
    // Baseline: the unmodified source built against CPython 3.14 headers.
    let inc = format!("-I{}", cpython_include());
    cc_shared(
        &[&inc],
        &cpy.join("kern.cpython-314-x86_64-linux-gnu.so"),
        &c_path,
    );
    // Retargeted: dual-entry extraction + pyc clean-room build.
    let out = compile_extension(&CompileRequest {
        source: c_path,
        out_dir: app.clone(),
        extract: true,
        ..CompileRequest::default()
    })
    .unwrap_or_else(|e| panic!("pyc cc failed: {e}"));
    assert_eq!(out.abi, Abi::CApi);
    let ex = out
        .extraction
        .as_ref()
        .unwrap_or_else(|| panic!("no extraction result"));
    let names: Vec<&str> = ex.entries.iter().map(|e| e.py_name.as_str()).collect();
    assert_eq!(names, vec!["poly", "collatz", "mandel"], "entries: {ex:?}");
    assert_eq!(ex.entries[0].signature(), "f64,i32->f64");
    assert_eq!(ex.entries[1].signature(), "i64->i64");
    assert_eq!(ex.entries[2].signature(), "f64,f64,i32->i64");
    assert_eq!(ex.skipped.len(), 1);
    assert_eq!(ex.skipped[0].name, "safe_half");
    assert!(ex.skipped[0].reason.contains("PyErr_SetString"));
    assert!(out.so_path.is_some() && out.stub_path.is_some());
    Dual { root, app, cpy }
}

fn with_import(import_line: &str) -> String {
    format!("{import_line}\n{HOT_BODY}")
}

#[test]
fn phase18_dual_entry_capi_extraction_zero_pyobject_hot_path() {
    let d = build_kern();

    let dynamic_src = with_import("import kern\nimport kern as bx");
    let fast_src = format!(
        "import kern_fast as kern\nimport kern as bx\n{HOT_BODY}\nprint(\"boxed\", kern.boxed_calls())\n"
    );

    let (expected, cpy_secs) = run_cpython(&d.cpy, &dynamic_src);
    assert!(expected.contains("ValueError negative"), "{expected}");

    // Dynamic callers keep working through the preserved `PyObject*` entry points.
    let (dyn_out, dyn_secs) = run_pyc(&d.app, &dynamic_src, CodegenBackend::Cranelift, "dyn");
    assert_eq!(dyn_out, expected, "dynamic dual-entry output mismatch");

    // Hot callers use the unboxed entries; the boxed-entry counter proves zero PyObject marshaling.
    let mut fast_secs = f64::MAX;
    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let tag = format!("fast_{backend:?}");
        let (fast_out, secs) = run_pyc(&d.app, &fast_src, backend, &tag);
        let expected_fast = format!("{expected}boxed ");
        let (body, counter) = fast_out
            .rsplit_once("boxed ")
            .unwrap_or_else(|| panic!("no counter line in {fast_out}"));
        // `safe_half` (not extractable, raises) and the `poly("x", 1)` TypeError probe go through
        // the boxed module `bx`; every hot kernel call must bypass the boxed entry.
        assert_eq!(
            format!("{body}boxed "),
            expected_fast,
            "{backend:?} fast output mismatch"
        );
        let boxed: u64 = counter.trim().parse().unwrap_or(u64::MAX);
        assert_eq!(
            boxed, 3,
            "{backend:?}: only the 3 deliberate bx.* probes may enter the boxed path"
        );
        fast_secs = fast_secs.min(secs);
    }

    // Mixed dual use in one process: dynamic calls hit the boxed counter, unboxed calls do not.
    let mixed_src = r#"
import kern
import kern_fast as fast

fast.reset_counters()
a = 0.0
b = 0.0
for i in range(1000):
    a += kern.poly(0.5, 6)
    b += fast.poly(0.5, 6)
print("equal", a == b)
print("boxed", fast.boxed_calls())
"#;
    let (mixed, _) = run_pyc(&d.app, mixed_src, CodegenBackend::Cranelift, "mixed");
    assert_eq!(mixed, "equal True\nboxed 1000\n", "dual-entry accounting");

    // IR proof: with the stub table the hot function contains native calls and no dynamic call.
    let stub_src =
        fs::read_to_string(d.app.join("kern_fast.py")).unwrap_or_else(|e| panic!("read stub: {e}"));
    let parsed = pyc_parser::parse_bytes(
        stub_src.as_bytes(),
        pyc_parser::ParseOptions::for_version(pyc_source::PythonVersion::Py314),
    );
    let sema = pyc_sema::analyze(&parsed.module, &parsed.interner);
    let mut table = NativeStubTable::default();
    table.insert_module(
        "kern_fast",
        detect_native_stubs(&parsed.module, &parsed.interner, &sema),
    );
    let ir = frontend_to_ir(
        "main",
        fast_src.as_bytes(),
        AotOptions {
            native_stubs: std::sync::Arc::new(table),
            ..AotOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("IR build failed: {e}"));
    let hot = ir
        .functions
        .iter()
        .find(|f| f.name.starts_with("hot"))
        .unwrap_or_else(|| panic!("hot function missing"));
    let ops: Vec<&IrOp> = hot
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|i| &i.op))
        .collect();
    let native = ops
        .iter()
        .filter(|o| matches!(o, IrOp::CallNative { .. }))
        .count();
    let dynamic = ops
        .iter()
        .filter(|o| matches!(o, IrOp::CallDyn { .. } | IrOp::CallDynEx { .. }))
        .count();
    assert_eq!(native, 2, "hot() must call both kernels natively");
    assert_eq!(dynamic, 0, "hot() must contain no dynamic calls");

    let _ = fs::remove_dir_all(&d.root);
    eprintln!(
        "[Phase 18 C-API dual-entry poly+collatz x1M] CPython C-ext: {cpy_secs:.4}s | pyc boxed entry: {dyn_secs:.4}s | pyc unboxed entry: {fast_secs:.4}s | speedup vs CPython: {:.1}x",
        cpy_secs / fast_secs.max(1e-6)
    );
    // Both sides run the identical native kernel code, so the gain is purely the removed
    // PyObject marshaling / call dispatch; collatz compute bounds it well below the Phase 17 FFI ratios.
    assert!(
        cpy_secs / fast_secs.max(1e-6) >= 3.0,
        "expected >= 3x over the CPython C extension, got {:.2}x",
        cpy_secs / fast_secs.max(1e-6)
    );
}

const HPY_C: &str = r#"
#include "hpy.h"

static HPy hyp2_impl(HPyContext *ctx, HPy self, const HPy *args, size_t nargs) {
    if (nargs != 2) {
        HPyErr_SetString(ctx, ctx->h_TypeError, "expected 2 args");
        return HPy_NULL;
    }
    double a = HPyFloat_AsDouble(ctx, args[0]);
    double b = HPyFloat_AsDouble(ctx, args[1]);
    if (HPyErr_Occurred(ctx)) return HPy_NULL;
    double r = a * a + b * b;
    return HPyFloat_FromDouble(ctx, r);
}

static HPy sumsq_impl(HPyContext *ctx, HPy self, HPy arg) {
    long long n = HPyLong_AsLongLong(ctx, arg);
    if (HPyErr_Occurred(ctx)) return HPy_NULL;
    long long total = 0;
    for (long long i = 0; i < n; i++) total += i * i;
    return HPyLong_FromLongLong(ctx, total);
}

static HPy checked_impl(HPyContext *ctx, HPy self, HPy arg) {
    long long n = HPyLong_AsLongLong(ctx, arg);
    if (HPyErr_Occurred(ctx)) return HPy_NULL;
    if (n < 0) {
        HPyErr_SetString(ctx, ctx->h_ValueError, "n must be >= 0");
        return HPy_NULL;
    }
    return HPyLong_FromLongLong(ctx, n + 1);
}

HPyDef_METH(hyp2_def, "hyp2", hyp2_impl, HPyFunc_VARARGS)
HPyDef_METH(sumsq_def, "sumsq", sumsq_impl, HPyFunc_O)
HPyDef_METH(checked_def, "checked", checked_impl, HPyFunc_O)

static HPyDef *Defines[] = { &hyp2_def, &sumsq_def, &checked_def, NULL };

static HPyModuleDef HpyKernModule = {
    .name = "hpyk",
    .doc = "HPy dual-entry kernels",
    .size = 0,
    .defines = Defines
};

HPy_MODINIT(hpyk, HpyKernModule)
"#;

#[test]
fn phase18_hpy_recompiled_against_pyc_headers_with_dual_entry() {
    let root = fresh_dir("hpy");
    let c_path = root.join("hpyk.c");
    fs::write(&c_path, HPY_C).unwrap_or_else(|e| panic!("write hpyk.c: {e}"));
    let out = compile_extension(&CompileRequest {
        source: c_path,
        out_dir: root.clone(),
        extract: true,
        ..CompileRequest::default()
    })
    .unwrap_or_else(|e| panic!("pyc cc (HPy) failed: {e}"));
    assert_eq!(out.abi, Abi::Hpy);
    let so = out.so_path.clone().unwrap_or_else(|| panic!("no .so"));
    assert!(so.to_string_lossy().ends_with("hpyk.hpy.so"));
    let ex = out
        .extraction
        .as_ref()
        .unwrap_or_else(|| panic!("no extraction"));
    let names: Vec<&str> = ex.entries.iter().map(|e| e.py_name.as_str()).collect();
    assert_eq!(names, vec!["hyp2", "sumsq"], "entries: {ex:?}");
    assert_eq!(ex.entries[0].signature(), "f64,f64->f64");
    assert_eq!(ex.entries[1].signature(), "i64->i64");
    assert!(ex.entries.iter().all(|e| e.abi == Abi::Hpy));
    assert_eq!(ex.skipped.len(), 1);
    assert_eq!(ex.skipped[0].name, "checked_impl");

    // Pure-Python reference of the kernels (no CPython HPy runtime is available here).
    let reference = r#"
class hpyk:
    @staticmethod
    def hyp2(a, b):
        return float(a) * float(a) + float(b) * float(b)
    @staticmethod
    def sumsq(n):
        t = 0
        for i in range(n):
            t += i * i
        return t
    @staticmethod
    def checked(n):
        if n < 0:
            raise ValueError("n must be >= 0")
        return n + 1

def run():
    t = 0.0
    s = 0
    for i in range(20000):
        t += hpyk.hyp2(1.5, i & 15)
        s += hpyk.sumsq(i & 31)
    print("hot", round(t, 6), s)
    print("one", hpyk.hyp2(3, 4), hpyk.sumsq(10))
    try:
        hpyk.checked(-1)
    except ValueError as e:
        print("ValueError", e)
    print("checked", hpyk.checked(41))

run()
"#;
    let pyc_body = |name: &str| {
        format!(
            r#"
import {name} as hpyk

def run():
    t = 0.0
    s = 0
    for i in range(20000):
        t += hpyk.hyp2(1.5, i & 15)
        s += hpyk.sumsq(i & 31)
    print("hot", round(t, 6), s)
    print("one", hpyk.hyp2(3, 4), hpyk.sumsq(10))
    try:
        hpyk.checked(-1)
    except ValueError as e:
        print("ValueError", e)
    print("checked", hpyk.checked(41))

run()
"#
        )
    };
    let ref_dir = root.join("ref");
    fs::create_dir_all(&ref_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
    let (expected, _) = run_cpython(&ref_dir, reference);
    // Boxed HPy entry points loaded by the pyc HPy runtime.
    let (dyn_out, _) = run_pyc(
        &root,
        &pyc_body("hpyk"),
        CodegenBackend::Cranelift,
        "hpy_dyn",
    );
    assert_eq!(dyn_out, expected, "HPy boxed entry output mismatch");
    // Extracted unboxed entries for the extractable kernels; `checked` stays boxed-only.
    let fast_body = pyc_body("hpyk_fast")
        .replace("hpyk.checked(-1)", "__import__('hpyk').checked(-1)")
        .replace("hpyk.checked(41)", "__import__('hpyk').checked(41)");
    let (fast_out, _) = run_pyc(&root, &fast_body, CodegenBackend::Llvm, "hpy_fast");
    assert_eq!(fast_out, expected, "HPy unboxed entry output mismatch");
    let _ = fs::remove_dir_all(&root);
}

const PYX_SRC: &str = r#"
# cython: boundscheck=False
cimport cython
from libc.math cimport sqrt

cdef double dot_kernel(double[:] a, double[:] b, int n):
    cdef double s = 0.0
    cdef int i
    for i in range(n):
        s += a[i] * b[i]
    return s

cpdef double norm(double[:] a, int n):
    return sqrt(dot_kernel(a, a, n))

@cython.boundscheck(False)
def integrate(double lo, double hi, int steps):
    cdef double h = (hi - lo) / steps
    cdef double acc = 0.0
    cdef double x
    cdef int i
    for i in range(steps):
        x = lo + (i + 0.5) * h
        acc += x * x
    return acc * h

def count_primes(int limit):
    cdef int n = 0, k, d
    cdef bint is_p
    for k in range(2, limit):
        is_p = True
        d = 2
        while d * d <= k:
            if k % d == 0:
                is_p = False
                break
            d += 1
        if is_p:
            n += 1
    return n

def scale_cast(int n):
    return <double>n / 3
"#;

const PYX_MAIN: &str = r#"
import cymod

print(cymod.integrate(0.0, 3.0, 2000000))
print(cymod.count_primes(40000))
a = [float(i % 7) for i in range(1000)]
print(cymod.norm(a, 1000))
print(cymod.scale_cast(10))
"#;

#[test]
fn phase18_typed_cython_pyx_compiles_through_pyc_ir() {
    let out = translate_pyx(PYX_SRC).unwrap_or_else(|e| panic!("pyx translation failed: {e}"));
    assert!(
        out.python.contains("def integrate(lo, hi, steps):"),
        "{}",
        out.python
    );
    assert!(out.python.contains("lo = float(lo)"), "{}", out.python);
    assert!(out.python.contains("steps = int(steps)"), "{}", out.python);
    assert!(
        out.python.contains("from math import sqrt"),
        "{}",
        out.python
    );
    assert!(out.python.contains("return float(n) / 3"), "{}", out.python);
    assert!(!out.python.contains("cdef"), "{}", out.python);
    assert_eq!(
        out.typed_functions,
        vec![
            "dot_kernel",
            "norm",
            "integrate",
            "count_primes",
            "scale_cast"
        ]
    );

    let dir = fresh_dir("pyx");
    fs::write(dir.join("cymod.py"), &out.python).unwrap_or_else(|e| panic!("write cymod: {e}"));
    // Baseline: CPython executing the same translated module in pure-Python mode.
    let (expected, cpy_secs) = run_cpython(&dir, PYX_MAIN);
    assert!(
        expected.starts_with("8.99999"),
        "unexpected integrate: {expected}"
    );
    let (clif, clif_secs) = run_pyc(&dir, PYX_MAIN, CodegenBackend::Cranelift, "pyx_clif");
    assert_eq!(clif, expected, "Cranelift Cython parity mismatch");
    let (llvm, llvm_secs) = run_pyc(&dir, PYX_MAIN, CodegenBackend::Llvm, "pyx_llvm");
    assert_eq!(llvm, expected, "LLVM Cython parity mismatch");
    let _ = fs::remove_dir_all(&dir);
    let best = clif_secs.min(llvm_secs);
    eprintln!(
        "[Phase 18 typed Cython kernels] CPython (translated .pyx): {cpy_secs:.4}s | pyc Cranelift: {clif_secs:.4}s | pyc LLVM: {llvm_secs:.4}s | speedup: {:.1}x",
        cpy_secs / best.max(1e-6)
    );
    assert!(
        cpy_secs / best.max(1e-6) >= 4.0,
        "expected >= 4x over CPython on typed Cython kernels, got {:.2}x",
        cpy_secs / best.max(1e-6)
    );
}

#[test]
fn phase18_unsupported_cython_constructs_are_rejected_with_line_numbers() {
    let cases = [
        ("cdef class Foo:\n    pass\n", "line 1"),
        ("def f(int n):\n    cdef int* p\n    return n\n", "line 2"),
        ("cdef extern from \"x.h\":\n    pass\n", "line 1"),
        (
            "def f(int n):\n    for i from 0 <= i < n:\n        pass\n",
            "line 2",
        ),
        ("cimport numpy as np\n", "line 1"),
    ];
    for (src, expect) in cases {
        let err = translate_pyx(src)
            .err()
            .unwrap_or_else(|| panic!("expected error for {src:?}"));
        assert!(
            err.contains(expect),
            "error {err:?} should mention {expect}"
        );
    }
}

const COERCE_SRC: &str = r#"
def integrate(lo, hi, steps):
    lo = float(lo)
    hi = float(hi)
    steps = int(steps)
    h = (hi - lo) / steps
    acc = 0.0
    for i in range(steps):
        x = lo + (i + 0.5) * h
        acc += x * x
    return acc * h

def flag(x):
    x = bool(x)
    return 1 if x else 0

def widen(n):
    n = float(n)
    return n / 4

print(integrate(0.0, 3.0, 200000))
print(integrate(0, 3, 200000))
print(integrate(1, 2.5, 1000))
print(integrate(True, 2, 10))
print(flag(0), flag(3), flag(0.0), flag(2.5), flag(True), flag(""), flag("x"), flag(None))
print(widen(7), widen(7.5), widen(True), widen("9"))
try:
    integrate("a", 1, 2)
except ValueError:
    print("ValueError")
try:
    integrate(0.0, 1.0, 0)
except ZeroDivisionError:
    print("ZeroDivisionError")
print(widen(2 ** 70))
"#;

const SHADOW_SRC: &str = r#"
def float(x):
    return 42

def f(a):
    a = float(a)
    return a + 1

print(f(1.5), f(2))
"#;

#[test]
fn phase18_builtin_coercion_folding_and_declared_param_guards() {
    // Semantics: every coercion edge case matches CPython on both backends, guard hit and miss.
    let dir = fresh_dir("coerce");
    let (expected, _) = run_cpython(&dir, COERCE_SRC);
    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let (got, _) = run_pyc(&dir, COERCE_SRC, backend, &format!("coerce_{backend:?}"));
        assert_eq!(got, expected, "{backend:?} coercion semantics mismatch");
    }
    // A module that rebinds `float` must keep calling the user definition.
    let (shadow_expected, _) = run_cpython(&dir, SHADOW_SRC);
    assert_eq!(shadow_expected, "43 43\n");
    let (shadow_got, _) = run_pyc(&dir, SHADOW_SRC, CodegenBackend::Cranelift, "shadow");
    assert_eq!(
        shadow_got, shadow_expected,
        "shadowed float must not be folded"
    );

    // IR: the declared-type clone exists and its hot loop contains no dynamic call.
    let ir = frontend_to_ir("main", COERCE_SRC.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("IR build failed: {e}"));
    let clone = ir
        .functions
        .iter()
        .find(|f| f.name.starts_with("integrate$decl_"))
        .unwrap_or_else(|| panic!("no declared-type clone of integrate"));
    let ops: Vec<&IrOp> = clone
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|i| &i.op))
        .collect();
    let dyn_cmp = ops
        .iter()
        .filter(|o| matches!(o, IrOp::DynCmp(..) | IrOp::DynTruthy(..)))
        .count();
    let dyn_arith = ops
        .iter()
        .filter(|o| matches!(o, IrOp::DynBinOp(..)))
        .count();
    let float_folds = ops
        .iter()
        .filter(|o| matches!(o, IrOp::IntToFloat(..)))
        .count();
    assert_eq!(
        dyn_cmp, 0,
        "declared-type clone must have no dynamic compares"
    );
    // Only the loop-invariant `(hi - lo) / steps` (steps stays a boxed int local) may remain dynamic.
    assert!(
        dyn_arith <= 1,
        "loop body must be unboxed, found {dyn_arith} dynamic binops"
    );
    assert!(float_folds >= 1, "float(i64) must fold to IntToFloat");
    let _ = fs::remove_dir_all(&dir);
}
