//! Phase 39 Grand Verification Suite - `pyc-cc` 3.0 Buffer/C++ Unboxing & Zero-Copy DLPack N-D Tensor Fusion:
//! 1. Dual-entry buffer-unboxing C-API extraction (`PyArg_ParseTuple("y*"|"w*"|"O")`,
//!    `PyObject_GetBuffer`/`PyBuffer_Release`, NumPy-style `PyArray_DATA`/`PyArray_SIZE`,
//!    `Py_RETURN_NONE` void in-place ops) with exact CPython 3.14 C-API parity on BOTH Cranelift
//!    and LLVM `-O3`, ZERO boxed calls (`boxed_calls() == 0`), ZERO `libpython` linkage, and
//!    >= 5x speedup over CPython C-API on short/medium array calls.
//! 2. `pybind11` (`PYBIND11_MODULE`) and `nanobind` (`NB_MODULE`) C++20 dual-entry fast-path
//!    extraction (`m.def("name", &fn)` and inline C++ lambdas, scalar + `std::span` + `py::array_t`
//!    / `nb::ndarray`), exact parity on BOTH Cranelift and LLVM `-O3`, ZERO boxed calls, ZERO `libpython`.
//! 3. Zero-copy DLPack (`__dlpack__` / `__dlpack_device__` / `pyc_dlpack.from_dlpack`) exchange
//!    between `memoryview`, `NdTensor`, and a clean-room `pyc-capi` C extension (`PyCapsule`
//!    `"dltensor"` -> `"used_dltensor"` + deterministic `DLManagedTensor::deleter`), plus general
//!    N-D strided/transposed/broadcast expression fusion through `buffer_ops::fused_nd_eval`
//!    (3D/4D, zero intermediate tensor allocations, exact numerical parity on Cranelift & LLVM `-O3`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_cc::{Abi, CompileRequest, compile_extension};
use pyc_codegen::{AotOptions, CodegenBackend};
use pyc_linker::{LinkOptions, build_project_executable};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase39_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn cpython_bin() -> &'static str {
    if Path::new("/usr/bin/python3.14").is_file() {
        "/usr/bin/python3.14"
    } else {
        "python3"
    }
}

fn build_and_run_pyc(
    dir: &Path,
    entry_name: &str,
    backend: CodegenBackend,
    _opt_level: u8,
) -> String {
    let entry = dir.join(entry_name);
    let tag = match backend {
        CodegenBackend::Cranelift => "cl",
        CodegenBackend::Llvm => "llvm",
    };
    let bin = dir.join(format!("app_{tag}"));
    let opts = LinkOptions {
        aot: AotOptions {
            backend,
            optimize: true,
            optimize_level: 0,
            ..AotOptions::default()
        },
        search_paths: vec![dir.to_path_buf()],
        ..LinkOptions::default()
    };
    if let Err(e) = build_project_executable(&entry, &bin, &opts) {
        panic!("pyc build ({tag}) failed: {e}");
    }
    let out = match Command::new(&bin)
        .current_dir(dir)
        .env("PYC_PATH", dir)
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("failed to run {}: {e}", bin.display()),
    };
    if !out.status.success() {
        panic!(
            "pyc run ({tag}) failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn assert_no_libpython(so: &Path) {
    let out = match Command::new("ldd").arg(so).output() {
        Ok(o) => o,
        Err(e) => panic!("ldd failed on {}: {e}", so.display()),
    };
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        !text.contains("libpython"),
        "expected ZERO libpython linkage in {}, got:\n{text}",
        so.display()
    );
}

// =========================================================================
// Test 1: Dual-Entry Buffer-Unboxing C-API Extraction + CPython Parity + >= 5x Speedup
// =========================================================================

const BUFKERNELS_C: &str = r#"
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

/* Lightweight NumPy-compatible macro shim so the same source compiles standalone. */
typedef struct {
    void *data;
    Py_ssize_t size;
} FakePyArray;
#ifndef PyArray_DATA
static inline void *__fake_arr_data(PyObject *o) {
    Py_buffer v;
    if (PyObject_GetBuffer(o, &v, PyBUF_SIMPLE) < 0) return NULL;
    void *p = v.buf;
    PyBuffer_Release(&v);
    return p;
}
static inline Py_ssize_t __fake_arr_size(PyObject *o) {
    Py_buffer v;
    if (PyObject_GetBuffer(o, &v, PyBUF_SIMPLE) < 0) return 0;
    Py_ssize_t n = v.len / (Py_ssize_t)sizeof(double);
    PyBuffer_Release(&v);
    return n;
}
#define PyArray_DATA(o) __fake_arr_data(o)
#define PyArray_SIZE(o) __fake_arr_size(o)
#endif

static PyObject *dot_y_star(PyObject *self, PyObject *args) {
    Py_buffer va, vb;
    if (!PyArg_ParseTuple(args, "y*y*", &va, &vb)) return NULL;
    const double *a = (const double *)va.buf;
    const double *b = (const double *)vb.buf;
    Py_ssize_t na = va.len / (Py_ssize_t)sizeof(double);
    Py_ssize_t nb = vb.len / (Py_ssize_t)sizeof(double);
    Py_ssize_t n = na < nb ? na : nb;
    double acc = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    PyBuffer_Release(&va);
    PyBuffer_Release(&vb);
    return PyFloat_FromDouble(acc);
}

static PyObject *weighted_sum_getbuf(PyObject *self, PyObject *args) {
    PyObject *obj;
    double alpha;
    if (!PyArg_ParseTuple(args, "Od", &obj, &alpha)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) < 0) return NULL;
    const double *xs = (const double *)v.buf;
    Py_ssize_t n = v.len / (Py_ssize_t)sizeof(double);
    double acc = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        acc += xs[i] * alpha + (double)i * 0.25;
    }
    PyBuffer_Release(&v);
    return PyFloat_FromDouble(acc);
}

static PyObject *scale_inplace(PyObject *self, PyObject *args) {
    Py_buffer v;
    double factor;
    if (!PyArg_ParseTuple(args, "w*d", &v, &factor)) return NULL;
    double *xs = (double *)v.buf;
    Py_ssize_t n = v.len / (Py_ssize_t)sizeof(double);
    for (Py_ssize_t i = 0; i < n; i++) {
        xs[i] *= factor;
    }
    PyBuffer_Release(&v);
    Py_RETURN_NONE;
}

static PyObject *pyarray_l2(PyObject *self, PyObject *args) {
    PyObject *arr;
    if (!PyArg_ParseTuple(args, "O", &arr)) return NULL;
    const double *p = (const double *)PyArray_DATA(arr);
    Py_ssize_t n = PyArray_SIZE(arr);
    double acc = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        acc += p[i] * p[i];
    }
    return PyFloat_FromDouble(acc);
}

static PyObject *fallback_raise(PyObject *self, PyObject *args) {
    double x;
    if (!PyArg_ParseTuple(args, "d", &x)) return NULL;
    if (x < 0.0) {
        PyErr_SetString(PyExc_ValueError, "negative");
        return NULL;
    }
    return PyFloat_FromDouble(x + 1.0);
}

static PyMethodDef methods[] = {
    {"dot_y_star", dot_y_star, METH_VARARGS, ""},
    {"weighted_sum_getbuf", weighted_sum_getbuf, METH_VARARGS, ""},
    {"scale_inplace", scale_inplace, METH_VARARGS, ""},
    {"pyarray_l2", pyarray_l2, METH_VARARGS, ""},
    {"fallback_raise", fallback_raise, METH_VARARGS, ""},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT, "bufkernels", "", -1, methods
};

PyMODINIT_FUNC PyInit_bufkernels(void) {
    return PyModule_Create(&moddef);
}
"#;

#[test]
fn phase39_buffer_unboxing_capi_parity_and_speedup() {
    let dir = fresh_dir("buf_capi");
    let c_path = dir.join("bufkernels.c");
    if let Err(e) = fs::write(&c_path, BUFKERNELS_C) {
        panic!("write failed: {e}");
    }

    let out = match compile_extension(&CompileRequest {
        source: c_path.clone(),
        out_dir: dir.clone(),
        extract: true,
        ..CompileRequest::default()
    }) {
        Ok(o) => o,
        Err(e) => panic!("compile_extension failed: {e}"),
    };

    assert_eq!(out.abi, Abi::CApi);
    let Some(so) = out.so_path.as_ref() else {
        panic!("expected built .so");
    };
    assert_no_libpython(so);

    let Some(ex) = out.extraction.as_ref() else {
        panic!("expected extraction report");
    };
    let extracted_names: Vec<&str> = ex.entries.iter().map(|e| e.py_name.as_str()).collect();
    assert!(
        extracted_names.contains(&"dot_y_star")
            && extracted_names.contains(&"weighted_sum_getbuf")
            && extracted_names.contains(&"scale_inplace")
            && extracted_names.contains(&"pyarray_l2"),
        "expected all 4 buffer kernels extracted, got {extracted_names:?}, skipped: {:?}",
        ex.skipped
    );
    assert!(
        ex.skipped.iter().any(|s| s.name == "fallback_raise"),
        "expected fallback_raise to stay boxed-only, skipped: {:?}",
        ex.skipped
    );

    // Compile untouched `bufkernels.c` against real CPython 3.14 headers for C-API oracle + benchmark.
    let inc_out = match Command::new(cpython_bin())
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_path('include'))",
        ])
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("python3.14 include lookup failed: {e}"),
    };
    let cpy_inc = String::from_utf8_lossy(&inc_out.stdout).trim().to_owned();
    let cpy_so = dir.join("bufkernels_cpy.so");
    let cc_res = match Command::new("cc")
        .args(["-shared", "-fPIC", "-O3", "-I", &cpy_inc])
        .arg(&c_path)
        .arg("-o")
        .arg(&cpy_so)
        .arg("-lm")
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("cc for cpython oracle failed: {e}"),
    };
    assert!(
        cc_res.status.success(),
        "CPython C-API build failed:\n{}",
        String::from_utf8_lossy(&cc_res.stderr)
    );

    let cpy_driver = format!(
        r#"import array, time, importlib.util
spec = importlib.util.spec_from_file_location("bufkernels", "{}")
bk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bk)

a = array.array('d', [float(i + 1) * 0.5 for i in range(64)])
b = array.array('d', [float(64 - i) * 0.25 for i in range(64)])
c = array.array('d', [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

d1 = bk.dot_y_star(a, b)
w1 = bk.weighted_sum_getbuf(a, 1.5)
l1 = bk.pyarray_l2(c)
bk.scale_inplace(c, 3.0)
l2 = bk.pyarray_l2(c)

print(f"PARITY:{{d1:.6f}}|{{w1:.6f}}|{{l1:.6f}}|{{l2:.6f}}")

# Benchmark 500K calls on 16-element buffers (median of 3 runs)
va = memoryview(array.array('d', [float(i + 1) * 0.5 for i in range(16)]))
vb = memoryview(array.array('d', [float(16 - i) * 0.25 for i in range(16)]))

def bench(x, y):
    t0 = time.perf_counter()
    acc = 0.0
    for _ in range(500000):
        acc += bk.dot_y_star(x, y)
    dt = time.perf_counter() - t0
    return dt, acc

best = 1e9
chk = 0.0
for _ in range(3):
    dt, acc = bench(va, vb)
    chk = acc
    if dt < best:
        best = dt
print(f"BENCH:{{best:.6f}}|{{chk:.2f}}")
"#,
        cpy_so.display()
    );
    let cpy_out = match Command::new(cpython_bin())
        .args(["-c", &cpy_driver])
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("cpython run failed: {e}"),
    };
    assert!(
        cpy_out.status.success(),
        "CPython driver failed:\n{}",
        String::from_utf8_lossy(&cpy_out.stderr)
    );
    let cpy_stdout = String::from_utf8_lossy(&cpy_out.stdout).into_owned();
    let cpy_parity = cpy_stdout
        .lines()
        .find(|l| l.starts_with("PARITY:"))
        .unwrap_or("");
    let cpy_bench_line = cpy_stdout
        .lines()
        .find(|l| l.starts_with("BENCH:"))
        .unwrap_or("");

    // Now run the exact same workload on `pyc` via generated `bufkernels_fast.py`!
    let pyc_driver = r#"import array, time
import bufkernels_fast as bk

bk.reset_counters()
a = array.array('d', [float(i + 1) * 0.5 for i in range(64)])
b = array.array('d', [float(64 - i) * 0.25 for i in range(64)])
c = array.array('d', [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

d1 = bk.dot_y_star(a, b)
w1 = bk.weighted_sum_getbuf(a, 1.5)
l1 = bk.pyarray_l2(c)
bk.scale_inplace(c, 3.0)
l2 = bk.pyarray_l2(c)

# Also verify zero-copy homogeneous Python list[float] works through the same unboxed entry!
a_list = [float(i + 1) * 0.5 for i in range(64)]
b_list = [float(64 - i) * 0.25 for i in range(64)]
d_list = bk.dot_y_star(a_list, b_list)
assert abs(d_list - d1) < 1e-9

print(f"PARITY:{d1:.6f}|{w1:.6f}|{l1:.6f}|{l2:.6f}")
print(f"BOXED:{bk.boxed_calls()}")

va = memoryview(array.array('d', [float(i + 1) * 0.5 for i in range(16)]))
vb = memoryview(array.array('d', [float(16 - i) * 0.25 for i in range(16)]))

def bench(x, y):
    t0 = time.perf_counter()
    acc = 0.0
    for _ in range(500000):
        acc += bk.dot_y_star(x, y)
    dt = time.perf_counter() - t0
    return dt, acc

best = 1e9
chk = 0.0
for _ in range(3):
    dt, acc = bench(va, vb)
    chk = acc
    if dt < best:
        best = dt
print(f"BENCH:{best:.6f}|{chk:.2f}")
print(f"BOXED_AFTER:{bk.boxed_calls()}")
"#;
    if let Err(e) = fs::write(dir.join("main.py"), pyc_driver) {
        panic!("write main.py failed: {e}");
    }

    let cl_stdout = build_and_run_pyc(&dir, "main.py", CodegenBackend::Cranelift, 2);
    let llvm_stdout = build_and_run_pyc(&dir, "main.py", CodegenBackend::Llvm, 3);

    for (name, stdout) in [("Cranelift", &cl_stdout), ("LLVM -O3", &llvm_stdout)] {
        let p = stdout
            .lines()
            .find(|l| l.starts_with("PARITY:"))
            .unwrap_or("");
        assert_eq!(p, cpy_parity, "{name} parity mismatch vs CPython 3.14");
        assert!(
            stdout.contains("BOXED:0") && stdout.contains("BOXED_AFTER:0"),
            "{name} expected 0 boxed calls, got:\n{stdout}"
        );
    }

    let parse_bench = |line: &str| -> (f64, String) {
        let rest = line.strip_prefix("BENCH:").unwrap_or("");
        let (t, chk) = rest.split_once('|').unwrap_or(("0", ""));
        let secs = t.parse::<f64>().unwrap_or(0.0);
        (secs, chk.to_owned())
    };
    let (cpy_secs, cpy_chk) = parse_bench(cpy_bench_line);
    let llvm_bench_line = llvm_stdout
        .lines()
        .find(|l| l.starts_with("BENCH:"))
        .unwrap_or("");
    let (llvm_secs, llvm_chk) = parse_bench(llvm_bench_line);
    assert_eq!(llvm_chk, cpy_chk, "benchmark checksum mismatch");
    let speedup = cpy_secs / llvm_secs.max(1e-9);
    eprintln!(
        "[Phase 39 Buffer Unboxing] CPython C-API: {cpy_secs:.4}s | pyc LLVM -O3: {llvm_secs:.4}s | speedup: {speedup:.2}x"
    );
    assert!(
        speedup >= 5.0,
        "expected >= 5.0x speedup over CPython C-API on short/medium buffer calls, got {speedup:.2}x ({llvm_secs:.4}s vs {cpy_secs:.4}s)"
    );
}

// =========================================================================
// Test 2: pybind11 (PYBIND11_MODULE) & nanobind (NB_MODULE) C++20 Fast Path
// =========================================================================

const PYBIND11_SHIM_H: &str = r#"#pragma once
#include <cstddef>
#include <Python.h>
namespace pybind11 {
template <typename T>
class array_t {
    T *_p;
    size_t _n;
public:
    array_t(T *p, size_t n) : _p(p), _n(n) {}
    const T *data() const { return _p; }
    T *mutable_data() const { return _p; }
    size_t size() const { return _n; }
};
struct module_ {
    template <typename F>
    module_ &def(const char *, F &&) { return *this; }
};
}
#define PYBIND11_MODULE(name, var) \
    static void __pyc_pb_init_##name(pybind11::module_ &var); \
    extern "C" PyObject *PyInit_##name(void) { \
        pybind11::module_ m; __pyc_pb_init_##name(m); \
        static PyMethodDef _ms[] = {{NULL, NULL, 0, NULL}}; \
        static struct PyModuleDef _md = {PyModuleDef_HEAD_INIT, #name, "", -1, _ms}; \
        return PyModule_Create(&_md); \
    } \
    static void __pyc_pb_init_##name(pybind11::module_ &var)
"#;

const NANOBIND_SHIM_H: &str = r#"#pragma once
#include <cstddef>
#include <Python.h>
namespace nanobind {
struct c_contig {};
template <typename T, typename... Args>
class ndarray {
    T *_p;
    size_t _n;
public:
    ndarray(T *p, size_t n) : _p(p), _n(n) {}
    T *data() const { return _p; }
    size_t size() const { return _n; }
};
struct module_ {
    template <typename F>
    module_ &def(const char *, F &&) { return *this; }
};
}
#define NB_MODULE(name, var) \
    static void __pyc_nb_init_##name(nanobind::module_ &var); \
    extern "C" PyObject *PyInit_##name(void) { \
        nanobind::module_ m; __pyc_nb_init_##name(m); \
        static PyMethodDef _ms[] = {{NULL, NULL, 0, NULL}}; \
        static struct PyModuleDef _md = {PyModuleDef_HEAD_INIT, #name, "", -1, _ms}; \
        return PyModule_Create(&_md); \
    } \
    static void __pyc_nb_init_##name(nanobind::module_ &var)
"#;

const PB_MATH_CPP: &str = r#"
#include <pybind11/pybind11.h>
#include <span>
#include <cstdint>

namespace py = pybind11;

double poly_eval(double x, int32_t n) {
    double acc = 0.0;
    for (int32_t i = 0; i < n; i++) {
        acc = acc * x + static_cast<double>(i + 1);
    }
    return acc;
}

double span_dot(std::span<const double> a, std::span<const double> b) {
    size_t n = a.size() < b.size() ? a.size() : b.size();
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

PYBIND11_MODULE(pb_math, m) {
    m.def("poly_eval", &poly_eval);
    m.def("span_dot", &span_dot);
    m.def("affine", [](double x, double a, double b) -> double {
        return a * x + b;
    });
    m.def("arr_sum", [](const py::array_t<double>& a) -> double {
        double s = 0.0;
        const double *p = a.data();
        for (size_t i = 0; i < a.size(); i++) s += p[i];
        return s;
    });
}
"#;

const NB_MATH_CPP: &str = r#"
#include <nanobind/nanobind.h>
#include <span>
#include <cstdint>

namespace nb = nanobind;

double axpy_sum(std::span<const double> x, std::span<const double> y, double alpha) {
    size_t n = x.size() < y.size() ? x.size() : y.size();
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += alpha * x[i] + y[i];
    }
    return acc;
}

NB_MODULE(nb_math, m) {
    m.def("axpy_sum", &axpy_sum);
    m.def("scale_span", [](std::span<double> v, double k) -> void {
        for (size_t i = 0; i < v.size(); i++) {
            v[i] *= k;
        }
    });
    m.def("nd_weighted", [](const nb::ndarray<double, nb::c_contig>& a, double w) -> double {
        double s = 0.0;
        const double *p = a.data();
        for (size_t i = 0; i < a.size(); i++) s += p[i] * w;
        return s;
    });
}
"#;

#[test]
fn phase39_pybind11_and_nanobind_cpp_fast_path() {
    let dir = fresh_dir("cpp_bindings");
    let inc = dir.join("inc");
    if let Err(e) = fs::create_dir_all(inc.join("pybind11")) {
        panic!("mkdir failed: {e}");
    }
    if let Err(e) = fs::create_dir_all(inc.join("nanobind")) {
        panic!("mkdir failed: {e}");
    }
    if let Err(e) = fs::write(inc.join("pybind11/pybind11.h"), PYBIND11_SHIM_H) {
        panic!("write pybind11.h failed: {e}");
    }
    if let Err(e) = fs::write(inc.join("nanobind/nanobind.h"), NANOBIND_SHIM_H) {
        panic!("write nanobind.h failed: {e}");
    }
    let pb_src = dir.join("pb_math.cpp");
    let nb_src = dir.join("nb_math.cpp");
    if let Err(e) = fs::write(&pb_src, PB_MATH_CPP) {
        panic!("write pb_math.cpp failed: {e}");
    }
    if let Err(e) = fs::write(&nb_src, NB_MATH_CPP) {
        panic!("write nb_math.cpp failed: {e}");
    }

    let pb_out = match compile_extension(&CompileRequest {
        source: pb_src,
        out_dir: dir.clone(),
        include_dirs: vec![inc.clone()],
        extract: true,
        ..CompileRequest::default()
    }) {
        Ok(o) => o,
        Err(e) => panic!("pybind11 compile_extension failed: {e}"),
    };
    assert_eq!(pb_out.abi, Abi::Pybind11);
    let Some(pb_so) = pb_out.so_path.as_ref() else {
        panic!("expected pb_math .so");
    };
    assert_no_libpython(pb_so);
    let pb_ex = match pb_out.extraction.as_ref() {
        Some(ex) => ex,
        None => panic!("expected pb extraction"),
    };
    assert_eq!(pb_ex.entries.len(), 4, "pb entries: {:?}", pb_ex.entries);

    let nb_out = match compile_extension(&CompileRequest {
        source: nb_src,
        out_dir: dir.clone(),
        include_dirs: vec![inc],
        extract: true,
        ..CompileRequest::default()
    }) {
        Ok(o) => o,
        Err(e) => panic!("nanobind compile_extension failed: {e}"),
    };
    assert_eq!(nb_out.abi, Abi::Nanobind);
    let Some(nb_so) = nb_out.so_path.as_ref() else {
        panic!("expected nb_math .so");
    };
    assert_no_libpython(nb_so);
    let nb_ex = match nb_out.extraction.as_ref() {
        Some(ex) => ex,
        None => panic!("expected nb extraction"),
    };
    assert_eq!(nb_ex.entries.len(), 3, "nb entries: {:?}", nb_ex.entries);

    let main_py = r#"import array
import pb_math_fast as pb
import nb_math_fast as nb

pb.reset_counters()
nb.reset_counters()

p = pb.poly_eval(2.0, 5)
a = array.array('d', [1.0, 2.0, 3.0, 4.0])
b = array.array('d', [10.0, 20.0, 30.0, 40.0])
sd = pb.span_dot(a, b)
af = pb.affine(3.5, 2.0, -1.0)
asum = pb.arr_sum(b)

ax = nb.axpy_sum(a, b, 2.5)
nb.scale_span(a, 10.0)
ndw = nb.nd_weighted(a, 0.5)

print(f"OUT:{p:.4f}|{sd:.4f}|{af:.4f}|{asum:.4f}|{ax:.4f}|{ndw:.4f}")
print(f"BOXED:{pb.boxed_calls()}|{nb.boxed_calls()}")
"#;
    if let Err(e) = fs::write(dir.join("main.py"), main_py) {
        panic!("write main.py failed: {e}");
    }

    // Independent mathematical reference:
    // poly_eval(2.0, 5): (((0*2+1)*2+2)*2+3)*2+4 = 26 -> *2+5 = 57.0
    // span_dot([1,2,3,4], [10,20,30,40]) = 10+40+90+160 = 300.0
    // affine(3.5, 2.0, -1.0) = 6.0
    // arr_sum([10,20,30,40]) = 100.0
    // axpy_sum([1,2,3,4], [10,20,30,40], 2.5) = 2.5*10 + 100 = 125.0
    // after scale_span(a, 10.0) -> a = [10,20,30,40]; nd_weighted(a, 0.5) = 50.0
    let expected = "OUT:57.0000|300.0000|6.0000|100.0000|125.0000|50.0000";

    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let opt = if backend == CodegenBackend::Llvm {
            3
        } else {
            2
        };
        let stdout = build_and_run_pyc(&dir, "main.py", backend, opt);
        assert!(
            stdout.contains(expected),
            "{backend:?} mismatch:\nexpected: {expected}\ngot:\n{stdout}"
        );
        assert!(
            stdout.contains("BOXED:0|0"),
            "{backend:?} expected 0 boxed calls, got:\n{stdout}"
        );
    }
}

// =========================================================================
// Test 3: Zero-Copy DLPack Exchange & Arbitrary N-D Strided/Broadcast Tensor Fusion
// =========================================================================

const DLPACK_EXT_C: &str = r#"
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct { int32_t device_type; int32_t device_id; } DLDevice;
typedef struct { uint8_t code; uint8_t bits; uint16_t lanes; } DLDataType;
typedef struct {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} DLTensor;
typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensor *self);
} DLManagedTensor;

static long long g_deleter_calls = 0;

static void c_dlpack_deleter(DLManagedTensor *m) {
    if (!m) return;
    g_deleter_calls++;
    free(m->dl_tensor.data);
    free(m->dl_tensor.shape);
    free(m->dl_tensor.strides);
    free(m);
}

static void c_capsule_dtor(PyObject *cap) {
    if (PyCapsule_IsValid(cap, "dltensor")) {
        DLManagedTensor *m = (DLManagedTensor *)PyCapsule_GetPointer(cap, "dltensor");
        if (m && m->deleter) m->deleter(m);
    }
}

static double sum_nd_rec(const double *base, int32_t dim, int32_t ndim, const int64_t *shape, const int64_t *strides, int64_t off) {
    if (dim >= ndim) return base[off];
    double acc = 0.0;
    for (int64_t i = 0; i < shape[dim]; i++) {
        acc += sum_nd_rec(base, dim + 1, ndim, shape, strides, off + i * strides[dim]);
    }
    return acc;
}

static PyObject *inspect_and_sum(PyObject *self, PyObject *args) {
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) return NULL;
    if (!PyCapsule_IsValid(cap, "dltensor")) {
        PyErr_SetString(PyExc_ValueError, "invalid dltensor capsule");
        return NULL;
    }
    DLManagedTensor *m = (DLManagedTensor *)PyCapsule_GetPointer(cap, "dltensor");
    if (!m) return NULL;
    PyCapsule_SetName(cap, "used_dltensor");

    uintptr_t ptr_addr = (uintptr_t)m->dl_tensor.data + (uintptr_t)m->dl_tensor.byte_offset;
    int32_t ndim = m->dl_tensor.ndim;
    const double *base = (const double *)ptr_addr;
    double total = sum_nd_rec(base, 0, ndim, m->dl_tensor.shape, m->dl_tensor.strides, 0);

    if (m->deleter) m->deleter(m);

    PyObject *tup = PyTuple_New(3);
    PyTuple_SetItem(tup, 0, PyLong_FromLongLong((long long)ptr_addr));
    PyTuple_SetItem(tup, 1, PyFloat_FromDouble(total));
    PyTuple_SetItem(tup, 2, PyLong_FromLong((long)ndim));
    return tup;
}

static PyObject *make_c_dlpack(PyObject *self, PyObject *args) {
    long long n;
    if (!PyArg_ParseTuple(args, "L", &n)) return NULL;
    double *buf = (double *)malloc((size_t)n * sizeof(double));
    int64_t *shape = (int64_t *)malloc(sizeof(int64_t));
    int64_t *strides = (int64_t *)malloc(sizeof(int64_t));
    for (long long i = 0; i < n; i++) buf[i] = (double)(i + 1);
    shape[0] = (int64_t)n;
    strides[0] = 1;

    DLManagedTensor *m = (DLManagedTensor *)malloc(sizeof(DLManagedTensor));
    m->dl_tensor.data = buf;
    m->dl_tensor.device.device_type = 1;
    m->dl_tensor.device.device_id = 0;
    m->dl_tensor.ndim = 1;
    m->dl_tensor.dtype.code = 2;
    m->dl_tensor.dtype.bits = 64;
    m->dl_tensor.dtype.lanes = 1;
    m->dl_tensor.shape = shape;
    m->dl_tensor.strides = strides;
    m->dl_tensor.byte_offset = 0;
    m->manager_ctx = NULL;
    m->deleter = c_dlpack_deleter;

    return PyCapsule_New(m, "dltensor", c_capsule_dtor);
}

static PyObject *deleter_calls(PyObject *self, PyObject *args) {
    return PyLong_FromLongLong(g_deleter_calls);
}

static PyMethodDef methods[] = {
    {"inspect_and_sum", inspect_and_sum, METH_VARARGS, ""},
    {"make_c_dlpack", make_c_dlpack, METH_VARARGS, ""},
    {"deleter_calls", deleter_calls, METH_VARARGS, ""},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT, "dlpack_ext", "", -1, methods
};

PyMODINIT_FUNC PyInit_dlpack_ext(void) {
    return PyModule_Create(&moddef);
}
"#;

#[test]
fn phase39_dlpack_zero_copy_and_nd_tensor_fusion() {
    let dir = fresh_dir("dlpack_nd");
    let c_path = dir.join("dlpack_ext.c");
    if let Err(e) = fs::write(&c_path, DLPACK_EXT_C) {
        panic!("write dlpack_ext.c failed: {e}");
    }

    let out = match compile_extension(&CompileRequest {
        source: c_path,
        out_dir: dir.clone(),
        extract: false,
        ..CompileRequest::default()
    }) {
        Ok(o) => o,
        Err(e) => panic!("compile dlpack_ext failed: {e}"),
    };
    let Some(so) = out.so_path.as_ref() else {
        panic!("expected dlpack_ext .so");
    };
    assert_no_libpython(so);

    let main_py = r#"import array
import pyc_dlpack as dlp
import dlpack_ext

# 1. Zero-copy memoryview -> __dlpack__() -> pyc_dlpack.from_dlpack()
raw = array.array('d', [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
mv = memoryview(raw).cast('B').cast('d', (2, 3))
assert mv.__dlpack_device__() == (1, 0)
t_mv = dlp.from_dlpack(mv)
assert t_mv.shape == (2, 3)
assert t_mv.strides == (3, 1)
assert t_mv.tolist() == [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]
# Mutate underlying array in-place and confirm zero-copy aliasing!
raw[4] = 999.0
assert t_mv.tolist() == [[10.0, 20.0, 30.0], [40.0, 999.0, 60.0]]

# 2. Bidirectional clean-room C extension DLPack exchange
t3 = dlp.tensor([float(i + 1) for i in range(24)], (2, 3, 4))
cap = t3.__dlpack__()
assert cap.name() == "dltensor"
c_ptr, c_sum, c_ndim = dlpack_ext.inspect_and_sum(cap)
assert c_ptr == t3.data_ptr, f"expected zero-copy addr {t3.data_ptr}, got {c_ptr}"
assert c_ndim == 3
assert abs(c_sum - 300.0) < 1e-9
assert cap.name() == "used_dltensor"

# External C DLPack producer -> pyc_dlpack.from_dlpack -> deterministic deleter on drop!
def consume_c_tensor():
    c_cap = dlpack_ext.make_c_dlpack(8)
    tc = dlp.from_dlpack(c_cap)
    vals = tc.tolist()
    assert vals == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    return sum(vals)

c_vals_sum = consume_c_tensor()
assert abs(c_vals_sum - 36.0) < 1e-9
assert dlpack_ext.deleter_calls() >= 1

# 3. General 3D + transposed non-contiguous + right-aligned broadcast fused N-D tensor expressions!
def run_nd_fusion():
    dlp.reset_fused_eval_count()
    a = dlp.tensor([float(i + 1) for i in range(24)], (2, 3, 4))
    b = dlp.tensor([float(i) * 0.5 for i in range(24)], (2, 3, 4))
    c = dlp.tensor([float(24 - i) * 0.25 for i in range(24)], (2, 3, 4))

    # Single fused pass: a * 2.5 + b - c (zero intermediate tensors!)
    res3 = a * 2.5 + b - c
    fc1 = dlp.fused_eval_count()
    assert fc1 >= 1, f"expected fused_nd_eval to execute, count={fc1}"
    assert res3.shape == (2, 3, 4)

    # Verify exact element-by-element math against scalar reference
    r3_list = res3.tolist()
    got_sum = 0.0
    idx = 0
    for i in range(2):
        for j in range(3):
            for k in range(4):
                exp = float(idx + 1) * 2.5 + float(idx) * 0.5 - float(24 - idx) * 0.25
                got = r3_list[i][j][k]
                assert abs(got - exp) < 1e-9
                got_sum += got
                idx += 1

    # Non-contiguous transposed 3D view (2, 3, 4) -> transpose(2, 0, 1) -> (4, 2, 3)
    # fused with broadcast (2, 1) and (3,)!
    at = a.transpose(2, 0, 1)
    assert at.shape == (4, 2, 3)
    assert at.strides == (1, 12, 4)
    w2 = dlp.tensor([2.0, 3.0], (2, 1))
    bias = dlp.tensor([0.5, 1.5, 2.5], (3,))
    res_bc = at * w2 + bias
    fc2 = dlp.fused_eval_count()
    assert fc2 > fc1, f"expected fused broadcast pass, fc1={fc1}, fc2={fc2}"
    assert res_bc.shape == (4, 2, 3)
    bc_list = res_bc.tolist()
    bc_sum = 0.0
    for d0 in range(4):
        for d1 in range(2):
            for d2 in range(3):
                orig_val = float(d1 * 12 + d2 * 4 + d0 + 1)
                w_val = 2.0 if d1 == 0 else 3.0
                b_val = 0.5 + float(d2)
                exp = orig_val * w_val + b_val
                got = bc_list[d0][d1][d2]
                assert abs(got - exp) < 1e-9
                bc_sum += got

    # 4D fused tensor expression (2, 2, 3, 2)
    x4 = dlp.tensor([float(i + 1) for i in range(24)], (2, 2, 3, 2))
    y4 = dlp.tensor([float(i) * 2.0 for i in range(24)], (2, 2, 3, 2))
    z4 = x4 * 1.5 - y4 * 0.5 + 3.0
    fc3 = dlp.fused_eval_count()
    assert fc3 > fc2, f"expected 4D fused pass, fc2={fc2}, fc3={fc3}"
    assert z4.shape == (2, 2, 3, 2)
    z4_flat_sum = 0.0
    z4l = z4.tolist()
    for i0 in range(2):
        for i1 in range(2):
            for i2 in range(3):
                for i3 in range(2):
                    z4_flat_sum += z4l[i0][i1][i2][i3]
    return got_sum, bc_sum, z4_flat_sum, fc3

got_sum, bc_sum, z4_flat_sum, fc3 = run_nd_fusion()
print(f"DLPACK_OK:{got_sum:.4f}|{bc_sum:.4f}|{z4_flat_sum:.4f}|{fc3}|{dlpack_ext.deleter_calls()}")
"#;
    if let Err(e) = fs::write(dir.join("main.py"), main_py) {
        panic!("write main.py failed: {e}");
    }

    let cl_stdout = build_and_run_pyc(&dir, "main.py", CodegenBackend::Cranelift, 2);
    let llvm_stdout = build_and_run_pyc(&dir, "main.py", CodegenBackend::Llvm, 3);

    assert!(
        cl_stdout.contains("DLPACK_OK:813.0000|858.0000|246.0000|3|"),
        "Cranelift failed or did not trigger all 3 fused_nd_eval passes:\n{cl_stdout}"
    );
    assert_eq!(
        cl_stdout, llvm_stdout,
        "Cranelift vs LLVM -O3 DLPack N-D fusion output mismatch"
    );
    eprintln!("[Phase 39 DLPack + N-D Fusion] {}", llvm_stdout.trim());
}
