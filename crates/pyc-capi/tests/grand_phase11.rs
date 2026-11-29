//! Phase 11 Grand Verification Suite (Clean-Room Native C-API — Zero `libpython`):
//! 1. Native HPy C extension (`HPyInit_*`) compiled against `include/pyc_capi/hpy.h` with `/proc/self/maps` asserting ZERO `libpython`.
//! 2. Clean-room Stable ABI (`abi3`) + Core C-API extension compiled against `include/pyc_capi/Python.h`
//!    (`PyTypeObject`, `tp_as_number`, `tp_as_sequence`, `tp_as_buffer`/`memoryview`, `tp_methods`,
//!    `PyArg_ParseTupleAndKeywords`, `Py_BuildValue`, callbacks, exceptions) with `/proc/self/maps` asserting ZERO `libpython`.
//! 3. Clean-room C++17 extension (`c++ -std=c++17`) + Phase 10 `_decimal` coexistence in the same executable (zero symbol collision).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase11_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn include_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(|p| p.join("include").join("pyc_capi"))
        .unwrap_or_else(|| PathBuf::from("include/pyc_capi"))
}

fn run_aot(tag: &str, src: &str, extra_pypath: Option<&Path>) -> String {
    let dir = fresh_dir(tag);
    let exe = dir.join("prog");
    let rep = build_executable_from_bytes(tag, src.as_bytes(), &exe, AotOptions::default())
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let mut cmd = Command::new(&rep.exe_path);
    if let Some(p) = extra_pypath {
        cmd.env("PYTHONPATH", p);
    }
    let out = cmd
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
fn phase11_native_hpy_extension_zero_libpython() {
    let ext_dir = fresh_dir("hpy_ext");
    let c_path = ext_dir.join("hpy_demo.c");
    let so_path = ext_dir.join("hpy_demo.hpy.so");

    let c_src = r#"
#include "hpy.h"

static HPy sum_and_scale_impl(HPyContext *ctx, HPy self, const HPy *args, size_t nargs) {
    (void)self;
    if (nargs < 3) {
        HPyErr_SetString(ctx, ctx->h_TypeError, "expected 3 args");
        return HPy_NULL;
    }
    long long a = HPyLong_AsLongLong(ctx, args[0]);
    long long b = HPyLong_AsLongLong(ctx, args[1]);
    long long s = HPyLong_AsLongLong(ctx, args[2]);
    if (HPyErr_Occurred(ctx)) return HPy_NULL;
    return HPyLong_FromLongLong(ctx, (a + b) * s);
}

static HPy squares_impl(HPyContext *ctx, HPy self, HPy arg) {
    (void)self;
    long long n = HPyLong_AsLongLong(ctx, arg);
    if (HPyErr_Occurred(ctx)) return HPy_NULL;
    if (n < 0) {
        HPyErr_SetString(ctx, ctx->h_ValueError, "n must be >= 0");
        return HPy_NULL;
    }
    HPy lst = HPyList_New(ctx, 0);
    for (long long i = 0; i < n; i++) {
        HPy sq = HPyLong_FromLongLong(ctx, i * i);
        HPyList_Append(ctx, lst, sq);
        HPy_Close(ctx, sq);
    }
    return lst;
}

static HPy call_py_impl(HPyContext *ctx, HPy self, const HPy *args, size_t nargs) {
    (void)self;
    if (nargs < 2) {
        HPyErr_SetString(ctx, ctx->h_TypeError, "expected (fn, x)");
        return HPy_NULL;
    }
    HPy items[1] = { args[1] };
    HPy tup = HPyTuple_FromArray(ctx, items, 1);
    HPy res = HPy_CallTupleDict(ctx, args[0], tup, HPy_NULL);
    HPy_Close(ctx, tup);
    return res;
}

static HPy greeting_impl(HPyContext *ctx, HPy self) {
    (void)self;
    return HPyUnicode_FromString(ctx, "hello from native HPy");
}

HPyDef_METH(sum_and_scale_def, "sum_and_scale", sum_and_scale_impl, HPyFunc_VARARGS)
HPyDef_METH(squares_def, "squares", squares_impl, HPyFunc_O)
HPyDef_METH(call_py_def, "call_py", call_py_impl, HPyFunc_VARARGS)
HPyDef_METH(greeting_def, "greeting", greeting_impl, HPyFunc_NOARGS)

static HPyDef *HpyDemoDefines[] = {
    &sum_and_scale_def,
    &squares_def,
    &call_py_def,
    &greeting_def,
    NULL
};

static HPyModuleDef HpyDemoModule = {
    .name = "hpy_demo",
    .doc = "Phase 11 clean-room native HPy extension",
    .size = 0,
    .defines = HpyDemoDefines
};

HPy_MODINIT(hpy_demo, HpyDemoModule)
"#;
    fs::write(&c_path, c_src).unwrap_or_else(|e| panic!("write hpy_demo.c: {e}"));

    let cc_out = Command::new("cc")
        .arg("-shared")
        .arg("-fPIC")
        .arg("-O2")
        .arg(format!("-I{}", include_dir().display()))
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cc: {e}"));
    assert!(
        cc_out.status.success(),
        "failed to compile hpy_demo:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let py_src = r#"
import hpy_demo

print("greet:", hpy_demo.greeting())
print("scale:", hpy_demo.sum_and_scale(4, 6, 7))
print("squares:", hpy_demo.squares(6))

def f(x):
    return x * 10 + 3

print("cb:", hpy_demo.call_py(f, 9))

try:
    hpy_demo.squares(-1)
except ValueError as e:
    print("err:", str(e))

with open("/proc/self/maps", "r") as fp:
    maps = fp.read()
print("has_libpython:", "libpython" in maps)
"#;

    let actual = run_aot("hpy_native", py_src, Some(&ext_dir));
    let _ = fs::remove_dir_all(&ext_dir);
    let expected = "\
greet: hello from native HPy
scale: 70
squares: [0, 1, 4, 9, 16, 25]
cb: 93
err: n must be >= 0
has_libpython: False
";
    assert_eq!(actual, expected, "Phase 11 native HPy output mismatch");
}

#[test]
fn phase11_clean_room_abi3_core_capi_and_custom_pytype_zero_libpython() {
    let ext_dir = fresh_dir("abi3_ext");
    let c_path = ext_dir.join("clean_cext.c");
    let so_path = ext_dir.join("clean_cext.pyc_capi.so");

    let c_src = r#"
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include <stdio.h>

typedef struct {
    PyObject_HEAD
    double coords[2];
} Vec2Obj;

static PyTypeObject Vec2Type;

static PyObject *vec2_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    (void)kwds;
    Vec2Obj *self = (Vec2Obj *)type->tp_alloc(type, 0);
    if (!self) return NULL;
    double x = 0.0, y = 0.0;
    if (!PyArg_ParseTuple(args, "dd", &x, &y)) {
        Py_DECREF(self);
        return NULL;
    }
    self->coords[0] = x;
    self->coords[1] = y;
    return (PyObject *)self;
}

static PyObject *vec2_str(PyObject *obj) {
    Vec2Obj *v = (Vec2Obj *)obj;
    char buf[64];
    snprintf(buf, sizeof(buf), "Vec2(%.1f, %.1f)", v->coords[0], v->coords[1]);
    return PyUnicode_FromString(buf);
}

static PyObject *vec2_add(PyObject *a, PyObject *b) {
    Vec2Obj *va = (Vec2Obj *)a;
    Vec2Obj *vb = (Vec2Obj *)b;
    Vec2Obj *out = (Vec2Obj *)Vec2Type.tp_alloc(&Vec2Type, 0);
    if (!out) return NULL;
    out->coords[0] = va->coords[0] + vb->coords[0];
    out->coords[1] = va->coords[1] + vb->coords[1];
    return (PyObject *)out;
}

static PyObject *vec2_neg(PyObject *a) {
    Vec2Obj *va = (Vec2Obj *)a;
    Vec2Obj *out = (Vec2Obj *)Vec2Type.tp_alloc(&Vec2Type, 0);
    if (!out) return NULL;
    out->coords[0] = -va->coords[0];
    out->coords[1] = -va->coords[1];
    return (PyObject *)out;
}

static Py_ssize_t vec2_len(PyObject *a) {
    (void)a;
    return 2;
}

static PyObject *vec2_item(PyObject *a, Py_ssize_t i) {
    Vec2Obj *va = (Vec2Obj *)a;
    if (i < 0 || i >= 2) {
        PyErr_SetString(PyExc_IndexError, "Vec2 index out of range");
        return NULL;
    }
    return PyFloat_FromDouble(va->coords[i]);
}

static int vec2_getbuffer(PyObject *exporter, Py_buffer *view, int flags) {
    Vec2Obj *v = (Vec2Obj *)exporter;
    int rc = PyBuffer_FillInfo(view, exporter, v->coords, sizeof(v->coords), 0, flags);
    if (rc == 0) {
        view->format = (char *)"d";
        view->itemsize = sizeof(double);
        view->ndim = 1;
        static Py_ssize_t shape[1] = {2};
        static Py_ssize_t strides[1] = {sizeof(double)};
        view->shape = shape;
        view->strides = strides;
    }
    return rc;
}

static PyObject *vec2_dot(PyObject *self, PyObject *args) {
    PyObject *other = NULL;
    if (!PyArg_ParseTuple(args, "O", &other)) return NULL;
    Vec2Obj *va = (Vec2Obj *)self;
    Vec2Obj *vb = (Vec2Obj *)other;
    return PyFloat_FromDouble(va->coords[0] * vb->coords[0] + va->coords[1] * vb->coords[1]);
}

static PyNumberMethods vec2_num = {
    .nb_add = vec2_add,
    .nb_negative = vec2_neg,
};

static PySequenceMethods vec2_seq = {
    .sq_length = vec2_len,
    .sq_item = vec2_item,
};

static PyBufferProcs vec2_buf = {
    .bf_getbuffer = vec2_getbuffer,
    .bf_releasebuffer = NULL,
};

static PyMethodDef vec2_methods[] = {
    {"dot", vec2_dot, METH_VARARGS, "dot product"},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject Vec2Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "clean_cext.Vec2",
    .tp_basicsize = sizeof(Vec2Obj),
    .tp_as_number = &vec2_num,
    .tp_as_sequence = &vec2_seq,
    .tp_str = vec2_str,
    .tp_as_buffer = &vec2_buf,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = vec2_methods,
    .tp_new = vec2_new,
};

static PyObject *kw_build(PyObject *self, PyObject *args, PyObject *kwds) {
    (void)self;
    static char *kwlist[] = {(char *)"name", (char *)"x", (char *)"scale", NULL};
    const char *name = NULL;
    long long x = 0;
    long long scale = 2;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "sL|L", kwlist, &name, &x, &scale)) {
        return NULL;
    }
    return Py_BuildValue("(s, L)", name, x * scale);
}

static PyMethodDef CleanMethods[] = {
    {"kw_build", (PyCFunction)kw_build, METH_VARARGS | METH_KEYWORDS, "parse kwargs + build tuple"},
    {NULL, NULL, 0, NULL}
};

static PyModuleDef CleanModule = {
    PyModuleDef_HEAD_INIT,
    "clean_cext",
    "Clean-room abi3 + core C-API module",
    -1,
    CleanMethods
};

PyMODINIT_FUNC PyInit_clean_cext(void) {
    if (PyType_Ready(&Vec2Type) < 0) return NULL;
    PyObject *m = PyModule_Create(&CleanModule);
    if (!m) return NULL;
    PyModule_AddIntConstant(m, "ANSWER", 42);
    PyModule_AddStringConstant(m, "ENGINE", "pyc-capi");
    Py_INCREF(&Vec2Type);
    PyModule_AddObject(m, "Vec2", (PyObject *)&Vec2Type);
    return m;
}
"#;
    fs::write(&c_path, c_src).unwrap_or_else(|e| panic!("write clean_cext.c: {e}"));

    let cc_out = Command::new("cc")
        .arg("-shared")
        .arg("-fPIC")
        .arg("-O2")
        .arg(format!("-I{}", include_dir().display()))
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cc: {e}"));
    assert!(
        cc_out.status.success(),
        "failed to compile clean_cext:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let py_src = r#"
import clean_cext

print("consts:", clean_cext.ANSWER, clean_cext.ENGINE)
print("kw:", clean_cext.kw_build("alpha", 7), clean_cext.kw_build("beta", 7, scale=5))

v1 = clean_cext.Vec2(3.0, 4.0)
v2 = clean_cext.Vec2(1.5, -2.0)
v3 = v1 + v2
print("vec:", str(v1), str(v3), str(-v2), len(v1), v1[0], v1[1], v1.dot(v2))

mv = memoryview(v1)
print("mv:", mv.format, mv.shape, mv.nbytes, mv.tolist())

with open("/proc/self/maps", "r") as fp:
    maps = fp.read()
print("has_libpython:", "libpython" in maps)
"#;

    let actual = run_aot("clean_abi3", py_src, Some(&ext_dir));
    let _ = fs::remove_dir_all(&ext_dir);
    let expected = "\
consts: 42 pyc-capi
kw: ('alpha', 14) ('beta', 35)
vec: Vec2(3.0, 4.0) Vec2(4.5, 2.0) Vec2(-1.5, 2.0) 2 3.0 4.0 -3.5
mv: d (2,) 16 [3.0, 4.0]
has_libpython: False
";
    assert_eq!(actual, expected, "Phase 11 clean-room abi3 output mismatch");
}

#[test]
fn phase11_cpp17_extension_and_phase10_coexistence() {
    let ext_dir = fresh_dir("cpp17_coexist");
    let cpp_path = ext_dir.join("cpp_ext.cpp");
    let so_path = ext_dir.join("cpp_ext.pyc_capi.so");

    let cpp_src = r#"
#include <Python.h>
#include <cmath>
#include <vector>

static PyObject *hypot_sum(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *seq = nullptr;
    if (!PyArg_ParseTuple(args, "O", &seq)) return nullptr;
    Py_ssize_t n = PyList_Size(seq);
    std::vector<double> xs;
    xs.reserve(static_cast<size_t>(n > 0 ? n : 0));
    for (Py_ssize_t i = 0; i < n; i++) {
        xs.push_back(PyFloat_AsDouble(PyList_GetItem(seq, i)));
    }
    double acc = 0.0;
    for (double v : xs) acc += v * v;
    return PyFloat_FromDouble(std::sqrt(acc));
}

static PyMethodDef CppMethods[] = {
    {"hypot_sum", hypot_sum, METH_VARARGS, "Euclidean norm"},
    {nullptr, nullptr, 0, nullptr}
};

static PyModuleDef CppModule = {
    PyModuleDef_HEAD_INIT,
    "cpp_ext",
    "C++17 clean-room pyc-capi extension",
    -1,
    CppMethods
};

PyMODINIT_FUNC PyInit_cpp_ext(void) {
    return PyModule_Create(&CppModule);
}
"#;
    fs::write(&cpp_path, cpp_src).unwrap_or_else(|e| panic!("write cpp_ext.cpp: {e}"));

    let cxx_out = Command::new("c++")
        .arg("-std=c++17")
        .arg("-shared")
        .arg("-fPIC")
        .arg("-O2")
        .arg(format!("-I{}", include_dir().display()))
        .arg(&cpp_path)
        .arg("-o")
        .arg(&so_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke c++: {e}"));
    assert!(
        cxx_out.status.success(),
        "failed to compile cpp_ext.cpp:\n{}",
        String::from_utf8_lossy(&cxx_out.stderr)
    );

    let py_src = r#"
import cpp_ext
import _decimal

print("cpp_norm:", cpp_ext.hypot_sum([3.0, 4.0, 12.0]))
d = _decimal.Decimal("10.25") + _decimal.Decimal("0.75")
print("phase10_decimal:", str(d))
"#;

    let actual = run_aot("cpp_coexist", py_src, Some(&ext_dir));
    let _ = fs::remove_dir_all(&ext_dir);
    let expected = "\
cpp_norm: 13.0
phase10_decimal: 11.00
";
    assert_eq!(
        actual, expected,
        "Phase 11 C++17 + Phase 10 coexistence mismatch"
    );
}
