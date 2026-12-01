//! Phase 30 Grand Verification Suite — Portable LLVM SIMD Vectorization, Multi-Dtype/2D Broadcast
//! Buffer Fusion, Single-Pass Reductions, Masked `where` Comprehensions, Parallel Multi-Module
//! Builds, and Fast Linker Auto-Detection.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{
    AotOptions, CodegenBackend, LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig,
    build_executable_from_bytes, detected_linker_name, emit_llvm_stage, frontend_to_ir,
};
use pyc_ir::IrOp;
use pyc_linker::{LinkOptions, build_project_executable, resolve_parallel_jobs};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase30_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython_timed(src: &str, cwd: &Path) -> (String, f64) {
    let t0 = Instant::now();
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .current_dir(cwd)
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

fn run_cpython_file_timed(file: &Path, cwd: &Path) -> (String, f64) {
    let t0 = Instant::now();
    let out = Command::new("/usr/bin/python3.14")
        .arg(file)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    let secs = t0.elapsed().as_secs_f64();
    assert!(
        out.status.success(),
        "CPython 3.14 failed on {}:\nstderr:\n{}",
        file.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    (String::from_utf8_lossy(&out.stdout).into_owned(), secs)
}

fn run_aot_with_opts(tag: &str, src: &str, cwd: &Path, opts: AotOptions) -> (String, f64) {
    let exe = cwd.join(format!("prog_{tag}"));
    let rep = build_executable_from_bytes(tag, src.as_bytes(), &exe, opts)
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let t0 = Instant::now();
    let out = Command::new(&rep.exe_path)
        .current_dir(cwd)
        .env("PYTHONPATH", cwd)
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

fn run_exe(exe: &Path, cwd: &Path) -> String {
    let out = Command::new(exe)
        .current_dir(cwd)
        .env("PYTHONPATH", cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "binary {} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        exe.display(),
        out.status.code()
    );
    stdout
}

/// Compiles a multi-dtype 1D & 2D broadcastable `Py_buffer` C extension against both CPython 3.14
/// headers (`ndbuf.cpython-314-*.so`) and clean-room `pyc_capi` headers (`ndbuf.pyc_capi.so`).
fn build_ndbuf_cext(dir: &Path) {
    let c_src = r#"
#include <Python.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef enum {
    DT_F64 = 0,
    DT_F32 = 1,
    DT_I64 = 2,
    DT_I32 = 3
} DtypeKind;

typedef struct {
    PyObject_HEAD
    DtypeKind dtype;
    int ndim;
    Py_ssize_t shape[2];
    Py_ssize_t strides[2];
    Py_ssize_t total;
    void *data;
} NdBuf;

static Py_ssize_t dtype_itemsize(DtypeKind dt) {
    switch (dt) {
        case DT_F64: return (Py_ssize_t)sizeof(double);
        case DT_F32: return (Py_ssize_t)sizeof(float);
        case DT_I64: return (Py_ssize_t)sizeof(int64_t);
        default:     return (Py_ssize_t)sizeof(int32_t);
    }
}

static const char *dtype_format(DtypeKind dt) {
    switch (dt) {
        case DT_F64: return "d";
        case DT_F32: return "f";
        case DT_I64: return "q";
        default:     return "i";
    }
}

static void NdBuf_dealloc(NdBuf *self) {
    free(self->data);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *NdBuf_alloc(PyTypeObject *tp, DtypeKind dt, int ndim, Py_ssize_t r, Py_ssize_t c) {
    NdBuf *self = (NdBuf *)tp->tp_alloc(tp, 0);
    if (!self) return NULL;
    self->dtype = dt;
    self->ndim = ndim;
    Py_ssize_t item = dtype_itemsize(dt);
    if (ndim == 1) {
        self->shape[0] = c;
        self->shape[1] = 0;
        self->strides[0] = item;
        self->strides[1] = 0;
        self->total = c;
    } else {
        self->shape[0] = r;
        self->shape[1] = c;
        self->strides[0] = c * item;
        self->strides[1] = item;
        self->total = r * c;
    }
    size_t nbytes = (size_t)(self->total > 0 ? self->total : 1) * (size_t)item;
    self->data = calloc(1, nbytes);
    return (PyObject *)self;
}

static double ndbuf_get_f64(const NdBuf *b, Py_ssize_t idx) {
    switch (b->dtype) {
        case DT_F64: return ((const double *)b->data)[idx];
        case DT_F32: return (double)((const float *)b->data)[idx];
        case DT_I64: return (double)((const int64_t *)b->data)[idx];
        default:     return (double)((const int32_t *)b->data)[idx];
    }
}

static int64_t ndbuf_get_i64(const NdBuf *b, Py_ssize_t idx) {
    switch (b->dtype) {
        case DT_I64: return ((const int64_t *)b->data)[idx];
        case DT_I32: return (int64_t)((const int32_t *)b->data)[idx];
        case DT_F64: return (int64_t)((const double *)b->data)[idx];
        default:     return (int64_t)((const float *)b->data)[idx];
    }
}

static void ndbuf_set_f64(NdBuf *b, Py_ssize_t idx, double v) {
    switch (b->dtype) {
        case DT_F64: ((double *)b->data)[idx] = v; break;
        case DT_F32: ((float *)b->data)[idx] = (float)v; break;
        case DT_I64: ((int64_t *)b->data)[idx] = (int64_t)v; break;
        default:     ((int32_t *)b->data)[idx] = (int32_t)v; break;
    }
}

static void ndbuf_set_i64(NdBuf *b, Py_ssize_t idx, int64_t v) {
    switch (b->dtype) {
        case DT_I64: ((int64_t *)b->data)[idx] = v; break;
        case DT_I32: ((int32_t *)b->data)[idx] = (int32_t)v; break;
        case DT_F64: ((double *)b->data)[idx] = (double)v; break;
        default:     ((float *)b->data)[idx] = (float)v; break;
    }
}

static int NdBuf_getbuffer(PyObject *obj, Py_buffer *view, int flags) {
    NdBuf *self = (NdBuf *)obj;
    (void)flags;
    Py_ssize_t item = dtype_itemsize(self->dtype);
    view->buf = self->data;
    view->obj = obj;
    Py_INCREF(obj);
    view->len = self->total * item;
    view->readonly = 0;
    view->itemsize = item;
    view->format = (char *)dtype_format(self->dtype);
    view->ndim = self->ndim;
    view->shape = self->shape;
    view->strides = self->strides;
    view->suboffsets = NULL;
    view->internal = NULL;
    return 0;
}

static PyBufferProcs NdBuf_as_buffer = { NdBuf_getbuffer, NULL };

static Py_ssize_t NdBuf_sq_length(PyObject *obj) {
    NdBuf *self = (NdBuf *)obj;
    return self->shape[0];
}

static PyObject *NdBuf_sq_item(PyObject *obj, Py_ssize_t i) {
    NdBuf *self = (NdBuf *)obj;
    if (i < 0 || i >= self->shape[0]) {
        PyErr_SetString(PyExc_IndexError, "NdBuf index out of range");
        return NULL;
    }
    if (self->ndim == 2) {
        Py_ssize_t cols = self->shape[1];
        PyObject *row = PyList_New(cols);
        if (!row) return NULL;
        for (Py_ssize_t c = 0; c < cols; c++) {
            Py_ssize_t idx = i * cols + c;
            PyObject *el = (self->dtype == DT_I64 || self->dtype == DT_I32)
                ? PyLong_FromLongLong(ndbuf_get_i64(self, idx))
                : PyFloat_FromDouble(ndbuf_get_f64(self, idx));
            PyList_SetItem(row, c, el);
        }
        return row;
    }
    if (self->dtype == DT_I64 || self->dtype == DT_I32) {
        return PyLong_FromLongLong(ndbuf_get_i64(self, i));
    }
    return PyFloat_FromDouble(ndbuf_get_f64(self, i));
}

static PySequenceMethods NdBuf_as_sequence = {
    .sq_length = NdBuf_sq_length,
    .sq_item = NdBuf_sq_item,
};

static PyObject *NdBuf_add(PyObject *a, PyObject *b);
static PyObject *NdBuf_sub(PyObject *a, PyObject *b);
static PyObject *NdBuf_mul(PyObject *a, PyObject *b);
static PyObject *NdBuf_truediv(PyObject *a, PyObject *b);
static PyObject *NdBuf_neg(PyObject *a);

static PyNumberMethods NdBuf_as_number = {
    .nb_add = NdBuf_add,
    .nb_subtract = NdBuf_sub,
    .nb_multiply = NdBuf_mul,
    .nb_negative = NdBuf_neg,
    .nb_true_divide = NdBuf_truediv,
};

static PyObject *NdBuf_empty_like(NdBuf *self, PyObject *args) {
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs == 2) {
        Py_ssize_t r = 0, c = 0;
        if (!PyArg_ParseTuple(args, "nn", &r, &c)) return NULL;
        return NdBuf_alloc(Py_TYPE(self), self->dtype, 2, r, c);
    }
    Py_ssize_t n = 0;
    if (!PyArg_ParseTuple(args, "n", &n)) return NULL;
    return NdBuf_alloc(Py_TYPE(self), self->dtype, 1, 1, n);
}

static PyObject *NdBuf_total_sum(NdBuf *self, PyObject *ignored) {
    (void)ignored;
    if (self->dtype == DT_I64 || self->dtype == DT_I32) {
        int64_t s = 0;
        for (Py_ssize_t i = 0; i < self->total; i++) s += ndbuf_get_i64(self, i);
        return PyLong_FromLongLong(s);
    }
    double s = 0.0;
    for (Py_ssize_t i = 0; i < self->total; i++) s += ndbuf_get_f64(self, i);
    return PyFloat_FromDouble(s);
}

static PyObject *NdBuf_shape_tuple(NdBuf *self, PyObject *ignored) {
    (void)ignored;
    if (self->ndim == 1) {
        PyObject *t = PyTuple_New(1);
        PyTuple_SetItem(t, 0, PyLong_FromLongLong((long long)self->shape[0]));
        return t;
    }
    PyObject *t = PyTuple_New(2);
    PyTuple_SetItem(t, 0, PyLong_FromLongLong((long long)self->shape[0]));
    PyTuple_SetItem(t, 1, PyLong_FromLongLong((long long)self->shape[1]));
    return t;
}

static PyMethodDef NdBuf_methods[] = {
    {"__pyc_empty_like__", (PyCFunction)NdBuf_empty_like, METH_VARARGS, NULL},
    {"total_sum", (PyCFunction)NdBuf_total_sum, METH_NOARGS, NULL},
    {"shape_tuple", (PyCFunction)NdBuf_shape_tuple, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject NdBufType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "ndbuf.NdBuf",
    .tp_basicsize = sizeof(NdBuf),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)NdBuf_dealloc,
    .tp_as_number = &NdBuf_as_number,
    .tp_as_sequence = &NdBuf_as_sequence,
    .tp_as_buffer = &NdBuf_as_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = NdBuf_methods,
};

static Py_ssize_t bcast_idx(const NdBuf *b, Py_ssize_t r, Py_ssize_t c) {
    if (b->ndim == 1) {
        return (b->shape[0] == 1) ? 0 : c;
    }
    Py_ssize_t br = (b->shape[0] == 1) ? 0 : r;
    Py_ssize_t bc = (b->shape[1] == 1) ? 0 : c;
    return br * b->shape[1] + bc;
}

static PyObject *NdBuf_binop(PyObject *a_obj, PyObject *b_obj, int kind) {
    NdBuf *va = (Py_TYPE(a_obj) == &NdBufType) ? (NdBuf *)a_obj : NULL;
    NdBuf *vb = (Py_TYPE(b_obj) == &NdBufType) ? (NdBuf *)b_obj : NULL;
    if (!va && !vb) {
        PyErr_SetString(PyExc_TypeError, "unsupported operand type for NdBuf");
        return NULL;
    }
    DtypeKind dt = va ? va->dtype : vb->dtype;
    int is_2d = (va && va->ndim == 2) || (vb && vb->ndim == 2);
    Py_ssize_t ar = va ? (va->ndim == 2 ? va->shape[0] : 1) : 1;
    Py_ssize_t ac = va ? (va->ndim == 2 ? va->shape[1] : va->shape[0]) : 1;
    Py_ssize_t br = vb ? (vb->ndim == 2 ? vb->shape[0] : 1) : 1;
    Py_ssize_t bc = vb ? (vb->ndim == 2 ? vb->shape[1] : vb->shape[0]) : 1;
    Py_ssize_t out_r = (ar > br) ? ar : br;
    Py_ssize_t out_c = (ac > bc) ? ac : bc;

    double sa_f = va ? 0.0 : PyFloat_AsDouble(a_obj);
    double sb_f = vb ? 0.0 : PyFloat_AsDouble(b_obj);
    int64_t sa_i = va ? 0 : (int64_t)sa_f;
    int64_t sb_i = vb ? 0 : (int64_t)sb_f;

    NdBuf *out = (NdBuf *)NdBuf_alloc(&NdBufType, dt, is_2d ? 2 : 1, out_r, out_c);
    if (!out) return NULL;
    for (Py_ssize_t r = 0; r < out_r; r++) {
        for (Py_ssize_t c = 0; c < out_c; c++) {
            Py_ssize_t oi = r * out_c + c;
            if (dt == DT_I64 || dt == DT_I32) {
                int64_t xa = va ? ndbuf_get_i64(va, bcast_idx(va, r, c)) : sa_i;
                int64_t xb = vb ? ndbuf_get_i64(vb, bcast_idx(vb, r, c)) : sb_i;
                int64_t rv = (kind == 0) ? (xa + xb)
                           : (kind == 1) ? (xa - xb)
                           : (kind == 2) ? (xa * xb)
                                         : (xa / xb);
                ndbuf_set_i64(out, oi, rv);
            } else {
                double xa = va ? ndbuf_get_f64(va, bcast_idx(va, r, c)) : sa_f;
                double xb = vb ? ndbuf_get_f64(vb, bcast_idx(vb, r, c)) : sb_f;
                double rv = (kind == 0) ? (xa + xb)
                          : (kind == 1) ? (xa - xb)
                          : (kind == 2) ? (xa * xb)
                                        : (xa / xb);
                ndbuf_set_f64(out, oi, rv);
            }
        }
    }
    return (PyObject *)out;
}

static PyObject *NdBuf_add(PyObject *a, PyObject *b) { return NdBuf_binop(a, b, 0); }
static PyObject *NdBuf_sub(PyObject *a, PyObject *b) { return NdBuf_binop(a, b, 1); }
static PyObject *NdBuf_mul(PyObject *a, PyObject *b) { return NdBuf_binop(a, b, 2); }
static PyObject *NdBuf_truediv(PyObject *a, PyObject *b) { return NdBuf_binop(a, b, 3); }

static PyObject *NdBuf_neg(PyObject *a) {
    NdBuf *va = (NdBuf *)a;
    NdBuf *out = (NdBuf *)NdBuf_alloc(
        &NdBufType,
        va->dtype,
        va->ndim,
        va->ndim == 2 ? va->shape[0] : 1,
        va->ndim == 2 ? va->shape[1] : va->shape[0]
    );
    if (!out) return NULL;
    for (Py_ssize_t i = 0; i < va->total; i++) {
        if (va->dtype == DT_I64 || va->dtype == DT_I32) {
            ndbuf_set_i64(out, i, -ndbuf_get_i64(va, i));
        } else {
            ndbuf_set_f64(out, i, -ndbuf_get_f64(va, i));
        }
    }
    return (PyObject *)out;
}

static DtypeKind parse_dtype(const char *s) {
    if (strcmp(s, "f32") == 0) return DT_F32;
    if (strcmp(s, "i64") == 0) return DT_I64;
    if (strcmp(s, "i32") == 0) return DT_I32;
    return DT_F64;
}

static PyObject *make_1d(PyObject *self, PyObject *args) {
    (void)self;
    const char *dts = "f64";
    Py_ssize_t n = 0;
    double base = 0.0, step = 1.0;
    if (!PyArg_ParseTuple(args, "sndd", &dts, &n, &base, &step)) return NULL;
    DtypeKind dt = parse_dtype(dts);
    NdBuf *b = (NdBuf *)NdBuf_alloc(&NdBufType, dt, 1, 1, n);
    if (!b) return NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        double v = base + (double)(i % 17) * step;
        if (dt == DT_I64 || dt == DT_I32) {
            ndbuf_set_i64(b, i, (int64_t)v);
        } else {
            ndbuf_set_f64(b, i, v);
        }
    }
    return (PyObject *)b;
}

static PyObject *make_2d(PyObject *self, PyObject *args) {
    (void)self;
    const char *dts = "f64";
    Py_ssize_t r = 0, c = 0;
    double base = 0.0, step = 1.0;
    if (!PyArg_ParseTuple(args, "snndd", &dts, &r, &c, &base, &step)) return NULL;
    DtypeKind dt = parse_dtype(dts);
    NdBuf *b = (NdBuf *)NdBuf_alloc(&NdBufType, dt, 2, r, c);
    if (!b) return NULL;
    for (Py_ssize_t i = 0; i < r * c; i++) {
        double v = base + (double)(i % 13) * step;
        if (dt == DT_I64 || dt == DT_I32) {
            ndbuf_set_i64(b, i, (int64_t)v);
        } else {
            ndbuf_set_f64(b, i, v);
        }
    }
    return (PyObject *)b;
}

static PyMethodDef ModMethods[] = {
    {"make_1d", make_1d, METH_VARARGS, NULL},
    {"make_2d", make_2d, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef ndbufmodule = {
    PyModuleDef_HEAD_INIT, "ndbuf", NULL, -1, ModMethods
};

PyMODINIT_FUNC PyInit_ndbuf(void) {
    if (PyType_Ready(&NdBufType) < 0) return NULL;
    PyObject *m = PyModule_Create(&ndbufmodule);
    if (!m) return NULL;
    Py_INCREF(&NdBufType);
    PyModule_AddObject(m, "NdBuf", (PyObject *)&NdBufType);
    return m;
}
"#;

    let c_path = dir.join("ndbuf.c");
    fs::write(&c_path, c_src).unwrap_or_else(|e| panic!("write ndbuf.c: {e}"));

    let py_inc = Command::new("/usr/bin/python3.14")
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_path('include'))",
        ])
        .output()
        .unwrap_or_else(|e| panic!("python include: {e}"));
    let py_inc_dir = String::from_utf8_lossy(&py_inc.stdout).trim().to_owned();
    let cpy_so = dir.join("ndbuf.cpython-314-x86_64-linux-gnu.so");
    let cc_cpy = Command::new("cc")
        .args(["-O3", "-shared", "-fPIC", "-I", &py_inc_dir])
        .arg(&c_path)
        .arg("-o")
        .arg(&cpy_so)
        .output()
        .unwrap_or_else(|e| panic!("cc cpy ndbuf: {e}"));
    assert!(
        cc_cpy.status.success(),
        "CPython ndbuf ext build failed:\n{}",
        String::from_utf8_lossy(&cc_cpy.stderr)
    );

    let ws_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let pyc_inc = ws_root.join("include").join("pyc_capi");
    let pyc_so = dir.join("ndbuf.pyc_capi.so");
    let cc_pyc = Command::new("cc")
        .args(["-O3", "-shared", "-fPIC", "-I"])
        .arg(&pyc_inc)
        .arg(&c_path)
        .arg("-o")
        .arg(&pyc_so)
        .output()
        .unwrap_or_else(|e| panic!("cc pyc ndbuf: {e}"));
    assert!(
        cc_pyc.status.success(),
        "pyc C-API ndbuf ext build failed:\n{}",
        String::from_utf8_lossy(&cc_pyc.stderr)
    );
}

#[test]
fn phase30_llvm_simd_metadata_and_vector_codegen_audit() {
    let src = r#"
def fused_f64_comp(a, b, n):
    return [a[i] * 2.5 + b[i] for i in range(n)]

def fused_i64_comp(a, b, n):
    return [a[i] * 3 + b[i] + 1 for i in range(n)]

def fused_xor_comp(a, b, n):
    return [a[i] ^ b[i] for i in range(n)]

def matmul_f64(a, b, n):
    c = [0.0] * (n * n)
    for i in range(n):
        row_off = i * n
        for k in range(n):
            aik = a[row_off + k]
            b_off = k * n
            for j in range(n):
                c[row_off + j] = c[row_off + j] + aik * b[b_off + j]
    return c

def inplace_add(a, b, n):
    for i in range(n):
        a[i] = a[i] + b[i]
    return a

xs = [1.0, 2.0, 3.0, 4.0]
ys = [0.5, 1.5, 2.5, 3.5]
ix = [1, 2, 3, 4]
iy = [10, 20, 30, 40]
print("f64:", fused_f64_comp(xs, ys, 4))
print("i64:", fused_i64_comp(ix, iy, 4))
print("xor:", fused_xor_comp(ix, iy, 4))
print("mm:", matmul_f64([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], 2))
# Aliasing soundness: inplace_add(same, same, n) MUST double every element cleanly!
same = [1.0, 2.0, 3.0, 4.0]
print("alias:", inplace_add(same, same, 4))
"#;

    let ir = frontend_to_ir("p30_simd_audit", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("IR build failed: {e}"));

    // Verify `BufAllocI64` + `BufStoreI64` emitted for integer comprehension.
    let has_alloc_i64 = ir.functions.iter().any(|f| {
        f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::BufAllocI64(_)))
        })
    });
    assert!(
        has_alloc_i64,
        "expected IrOp::BufAllocI64 for integer list comprehension"
    );

    let cfg = LlvmStartupConfig::default();
    let filter = LlvmFilterOptions::default();

    let lowered = emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        "p30_simd_audit.py",
        "",
        &[],
        true,
        &cfg,
        LlvmEmitStage::Lowered,
        &filter,
    )
    .unwrap_or_else(|e| panic!("emit lowered LLVM IR failed: {e}"));

    assert!(
        lowered.contains("!alias.scope"),
        "expected !alias.scope metadata in lowered LLVM IR"
    );
    assert!(
        lowered.contains("!noalias"),
        "expected !noalias metadata in lowered LLVM IR"
    );
    assert!(
        lowered.contains("pyc.buf.domain"),
        "expected pyc.buf.domain alias domain in lowered LLVM IR"
    );
    assert!(
        lowered.contains("llvm.loop.vectorize.enable"),
        "expected llvm.loop.vectorize.enable metadata in lowered LLVM IR"
    );
    assert!(
        lowered.contains("%pin_p_"),
        "expected hoisted %pin_p_ base pointer in lowered LLVM IR"
    );

    // Soundness check: `inplace_add` takes two arbitrary param buffers (`a`, `b`), so its
    // lowered LLVM IR must NOT assert `!noalias` between them.
    let inplace_ll = emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        "p30_simd_audit.py",
        "",
        &[],
        true,
        &cfg,
        LlvmEmitStage::Lowered,
        &LlvmFilterOptions {
            fn_filter: Some("inplace_add".to_owned()),
            strip_decls: true,
        },
    )
    .unwrap_or_else(|e| panic!("emit inplace_add lowered IR failed: {e}"));
    assert!(
        !inplace_ll.contains("!noalias"),
        "inplace_add(a, b) must NOT emit unsound !noalias between arbitrary param buffers:\n{inplace_ll}"
    );

    let opt_ll = emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        "p30_simd_audit.py",
        "",
        &[],
        true,
        &cfg,
        LlvmEmitStage::Optimized,
        &filter,
    )
    .unwrap_or_else(|e| panic!("emit optimized LLVM IR failed: {e}"));

    let has_f64_vec = opt_ll.contains("<4 x double>") || opt_ll.contains("<2 x double>");
    let has_i64_vec = opt_ll.contains("xor <4 x i64>") || opt_ll.contains("xor <2 x i64>");
    assert!(
        has_f64_vec,
        "expected LLVM -O3 vector <2/4 x double> in optimized IR"
    );
    assert!(
        has_i64_vec,
        "expected LLVM -O3 vector `xor <2/4 x i64>` in optimized IR"
    );

    let asm = emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        "p30_simd_audit.py",
        "",
        &[],
        true,
        &cfg,
        LlvmEmitStage::Assembly,
        &filter,
    )
    .unwrap_or_else(|e| panic!("emit LLVM assembly failed: {e}"));

    let has_fp_simd_asm = asm.contains("vmulpd")
        || asm.contains("vaddpd")
        || asm.contains("vfmadd")
        || asm.contains("mulpd")
        || asm.contains("addpd");
    let has_int_simd_asm = asm.contains("vxorps")
        || asm.contains("vxorpd")
        || asm.contains("vpxor")
        || asm.contains("xorps")
        || asm.contains("pxor")
        || asm.contains("vpaddq")
        || asm.contains("paddq");
    assert!(
        has_fp_simd_asm,
        "expected real packed double SIMD instructions (vmulpd/vaddpd/vfmadd/mulpd/addpd) in assembly"
    );
    assert!(
        has_int_simd_asm,
        "expected real packed i64 SIMD instructions (vxorps/vxorpd/vpxor/pxor/vpaddq/paddq) in default-sound assembly"
    );

    // Also verify `--fast-i64` emits packed integer arithmetic SIMD (`vpaddq`/`paddq`/`vpsllq`)!
    let ir_fast = frontend_to_ir(
        "p30_simd_fast_i64",
        src.as_bytes(),
        AotOptions {
            fast_i64: true,
            ..AotOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("fast_i64 IR build failed: {e}"));
    let asm_fast = emit_llvm_stage(
        &ir_fast,
        "pyc_main_",
        0,
        "p30_simd_fast_i64.py",
        "",
        &[],
        true,
        &cfg,
        LlvmEmitStage::Assembly,
        &filter,
    )
    .unwrap_or_else(|e| panic!("emit fast_i64 LLVM assembly failed: {e}"));
    assert!(
        asm_fast.contains("vpaddq") || asm_fast.contains("paddq"),
        "expected packed i64 arithmetic SIMD (vpaddq/paddq) in --fast-i64 assembly"
    );

    // Verify exact CPython 3.14 parity including `inplace_add(same, same, 4)` aliasing!
    let dir = fresh_dir("simd_audit");
    let (expected, _) = run_cpython_timed(src, &dir);
    let (clif_out, _) = run_aot_with_opts("simd_clif", src, &dir, AotOptions::default());
    let (llvm_out, _) = run_aot_with_opts(
        "simd_llvm",
        src,
        &dir,
        AotOptions {
            backend: CodegenBackend::Llvm,
            ..AotOptions::default()
        },
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(clif_out, expected, "Cranelift SIMD audit parity mismatch");
    assert_eq!(llvm_out, expected, "LLVM SIMD audit parity mismatch");
}

#[test]
fn phase30_multidtype_broadcast_mask_and_reduction_parity() {
    let dir = fresh_dir("parity");
    build_ndbuf_cext(&dir);

    let src = r#"
import array
import ndbuf

def eval_linear_2d(mat, vec):
    return mat * 2.0 + vec - 1.5

def eval_div_neg(a, b):
    return (-a + b) / 2.0

def eval_dot_norm(a, b):
    return (sum(a * b), sum(a * a), sum(a), min(a), max(a))

def eval_masks(a, b, x, y, n):
    m1 = [a[i] > 3.0 for i in range(n)]
    m2 = [a[i] >= b[i] for i in range(n)]
    w1 = [x[i] if a[i] > 3.0 else y[i] for i in range(n)]
    w2 = [x[i] if a[i] < b[i] else y[i] for i in range(n)]
    return (m1, m2, w1, w2)

def eval_int_masks(a, b, x, y, n):
    m1 = [a[i] > 5 for i in range(n)]
    w1 = [x[i] if a[i] >= b[i] else y[i] for i in range(n)]
    return (m1, w1)

def eval_local_shadow_sum(xs):
    def sum(v):
        return len(v) * 100
    return sum(xs)

# 1. Multi-dtype 1D & 2D broadcast Py_buffer fused expressions (`f64`, `f32`, `i64`, `i32`).
for dt in ("f64", "f32"):
    m = ndbuf.make_2d(dt, 4, 5, 1.0, 0.5)
    row = ndbuf.make_1d(dt, 5, 0.25, 0.25)
    col = ndbuf.make_2d(dt, 4, 1, 2.0, 1.0)
    r1 = eval_linear_2d(m, row)
    r2 = eval_linear_2d(m, col)
    v1 = ndbuf.make_1d(dt, 16, 1.0, 0.5)
    v2 = ndbuf.make_1d(dt, 16, 2.0, 0.25)
    r3 = eval_div_neg(v1, v2)
    red = eval_dot_norm(v1, v2)
    print(dt, r1.shape_tuple(), round(r1.total_sum(), 3), r2.shape_tuple(), round(r2.total_sum(), 3), round(r3.total_sum(), 3), round(red[0], 3), round(red[1], 3), round(red[2], 3), round(red[3], 3), round(red[4], 3))

for dt in ("i64", "i32"):
    m = ndbuf.make_2d(dt, 4, 5, 1.0, 2.0)
    row = ndbuf.make_1d(dt, 5, 3.0, 1.0)
    r1 = m * 3 + row - 2
    v1 = ndbuf.make_1d(dt, 16, 2.0, 3.0)
    v2 = ndbuf.make_1d(dt, 16, 5.0, 1.0)
    red = eval_dot_norm(v1, v2)
    print(dt, r1.shape_tuple(), r1.total_sum(), red)

# 2. List & array.array masks, ternary `where`, and single-pass reductions.
fl_a = [float(i) for i in range(10)]
fl_b = [5.0 - float(i) * 0.5 for i in range(10)]
fl_x = [float(i) * 10.0 for i in range(10)]
fl_y = [-float(i) for i in range(10)]
m1, m2, w1, w2 = eval_masks(fl_a, fl_b, fl_x, fl_y, 10)
print("fl_masks:", m1, m2, w1, w2)
print("fl_red:", sum(fl_a), min(fl_a), max(fl_a))

il_a = [i for i in range(10)]
il_b = [9 - i for i in range(10)]
il_x = [i * 100 for i in range(10)]
il_y = [-i * 10 for i in range(10)]
im1, iw1 = eval_int_masks(il_a, il_b, il_x, il_y, 10)
print("int_masks:", im1, iw1)
print("int_red:", sum(il_a), min(il_a), max(il_a))

arr_f32 = array.array("f", [1.0, 2.5, 4.0, 5.5, 0.5, 3.5])
arr_i32 = array.array("i", [10, -4, 7, 22, 0, 15])
print("arr_f32:", round(sum(arr_f32), 4), min(arr_f32), max(arr_f32))
print("arr_i32:", sum(arr_i32), min(arr_i32), max(arr_i32))

# 3. Soundness fallbacks: overflow, NaN/Inf, empty min(), local shadow, list*list TypeError, partial limit.
big = [1000000000000000000, 1000000000000000000, 1000000000000000000, 1000000000000000000, 1000000000000000000, 1000000000000000000, 1000000000000000000, 1000000000000000000, 1000000000000000000, 1000000000000000000]
print("bigint_sum:", sum(big))
inf_list = [float("inf"), 1.0, 2.0]
print("inf_sum:", sum(inf_list))
nan_list = [1.0, float("nan"), 2.0]
print("nan_sum:", sum(nan_list))
print("shadow_sum:", eval_local_shadow_sum(il_a))
try:
    min([])
except ValueError:
    print("empty_min_ok")
try:
    _ = sum(il_a * il_b)
except TypeError:
    print("list_mul_typeerror_ok")
print("partial_where:", eval_masks(fl_a, fl_b, fl_x, fl_y, 4)[2])
"#;

    // Verify all Phase 30 IR fusion ops are emitted in the optimized IR!
    let ir = frontend_to_ir("p30_parity", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("IR build failed: {e}"));
    let has_fused_eval = ir.functions.iter().any(|f| {
        f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::FusedBufEval { .. }))
        })
    });
    let has_fused_reduce = ir.functions.iter().any(|f| {
        f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::FusedBufReduce { .. }))
        })
    });
    let has_fused_where = ir.functions.iter().any(|f| {
        f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::FusedBufWhere { .. }))
        })
    });
    assert!(has_fused_eval, "expected IrOp::FusedBufEval in parity IR");
    assert!(
        has_fused_reduce,
        "expected IrOp::FusedBufReduce in parity IR"
    );
    assert!(has_fused_where, "expected IrOp::FusedBufWhere in parity IR");

    let (expected, _) = run_cpython_timed(src, &dir);
    let (clif_out, _) = run_aot_with_opts("p30_parity_clif", src, &dir, AotOptions::default());
    let (llvm_out, _) = run_aot_with_opts(
        "p30_parity_llvm",
        src,
        &dir,
        AotOptions {
            backend: CodegenBackend::Llvm,
            ..AotOptions::default()
        },
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(clif_out, expected, "Cranelift Phase 30 parity mismatch");
    assert_eq!(llvm_out, expected, "LLVM Phase 30 parity mismatch");
}

#[test]
fn phase30_simd_fusion_and_reduction_performance_gates() {
    let dir = fresh_dir("perf");
    build_ndbuf_cext(&dir);

    let src = r#"
import ndbuf

def bench_f64_i64_where_red(fa, fb, fx, fy, ia, ib, n):
    acc = 0.0
    iacc = 0
    for _ in range(8):
        fc = [fa[i] * 2.5 + fb[i] for i in range(n)]
        ic = [ia[i] * 3 + ib[i] + 1 for i in range(n)]
        wh = [fx[i] if fa[i] > 0.5 else fy[i] for i in range(n)]
        acc = acc + sum(fc) + sum(wh) + max(fc) - min(fc)
        iacc = iacc + sum(ic) + max(ic) - min(ic)
    return (round(acc, 2), iacc)

def bench_2d_bcast(mat, vec):
    tot = 0.0
    for _ in range(12):
        r = mat * 2.5 + vec - 0.5
        tot = tot + r.total_sum()
    return round(tot, 2)

n = 100000
fa = [(i % 100) * 0.01 for i in range(n)]
fb = [((i + 7) % 100) * 0.02 for i in range(n)]
fx = [(i % 50) * 0.1 for i in range(n)]
fy = [-((i % 50) * 0.05) for i in range(n)]
ia = [i % 1000 for i in range(n)]
ib = [(i * 7) % 1000 for i in range(n)]

r1 = bench_f64_i64_where_red(fa, fb, fx, fy, ia, ib, n)
m2d = ndbuf.make_2d("f64", 256, 256, 1.0, 0.25)
v1d = ndbuf.make_1d("f64", 256, 0.5, 0.125)
r2 = bench_2d_bcast(m2d, v1d)
v_a = ndbuf.make_1d("f64", 200000, 1.0, 0.01)
v_b = ndbuf.make_1d("f64", 200000, 0.5, 0.02)
dot_acc = 0.0
for _ in range(10):
    dot_acc = dot_acc + sum(v_a * v_b)
print("perf:", r1, r2, round(dot_acc, 2))
"#;

    let (expected, cpy_secs) = run_cpython_timed(src, &dir);
    let (clif_out, clif_secs) =
        run_aot_with_opts("p30_perf_clif", src, &dir, AotOptions::default());
    let (llvm_out, llvm_secs) = run_aot_with_opts(
        "p30_perf_llvm",
        src,
        &dir,
        AotOptions {
            backend: CodegenBackend::Llvm,
            ..AotOptions::default()
        },
    );
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(clif_out, expected, "Cranelift perf parity mismatch");
    assert_eq!(llvm_out, expected, "LLVM perf parity mismatch");

    let speedup = cpy_secs / llvm_secs.max(1e-6);
    eprintln!(
        "[Phase 30 SIMD + Where + Reductions + 2D Broadcast] CPython: {:.4}s | Cranelift: {:.4}s | LLVM -O3: {:.4}s | Speedup: {:.1}x",
        cpy_secs, clif_secs, llvm_secs, speedup
    );
    assert!(
        speedup >= 4.0,
        "expected >= 4.0x speedup on Phase 30 SIMD/reduction/broadcast benchmark, got {speedup:.2}x"
    );
}

#[test]
fn phase30_parallel_multimodule_build_cache_and_fast_linker() {
    // 1. Verify fast-linker detection returns a valid descriptor without failing when mold/lld are absent.
    let linker_name = detected_linker_name();
    assert!(
        matches!(linker_name, "mold" | "lld" | "default"),
        "unexpected detected_linker_name: {linker_name}"
    );
    let auto_jobs = resolve_parallel_jobs(None);
    assert!(auto_jobs >= 1, "expected >= 1 auto worker job");

    // 2. Build a 20-module package project (`pkg/mod_00.py` .. `pkg/mod_19.py` + `pkg/__init__.py` + `main.py`).
    let dir = fresh_dir("par20");
    let pkg_dir = dir.join("pkg");
    fs::create_dir_all(&pkg_dir).unwrap_or_else(|e| panic!("mkdir pkg: {e}"));
    fs::write(pkg_dir.join("__init__.py"), "PKG_TAG = 'phase30'\n")
        .unwrap_or_else(|e| panic!("write __init__.py: {e}"));

    let mut main_imports = String::from("import pkg\n");
    let mut main_calls = String::from("total = 0\n");
    for m in 0..20usize {
        let mod_name = format!("mod_{m:02}");
        let k = (m as i64) + 3;
        let mod_src = format!(
            "class Acc_{m:02}:\n\
             \x20   def __init__(self, base):\n\
             \x20       self.base = base\n\
             \x20   def run(self, n):\n\
             \x20       s = self.base\n\
             \x20       for i in range(n):\n\
             \x20           s = s + (i * {k}) % 97\n\
             \x20       return s\n\n\
             def compute_{m:02}(n):\n\
             \x20   a = Acc_{m:02}({m})\n\
             \x20   return a.run(n) + sum([i * 2 + {m} for i in range(n)])\n"
        );
        fs::write(pkg_dir.join(format!("{mod_name}.py")), mod_src)
            .unwrap_or_else(|e| panic!("write {mod_name}.py: {e}"));
        main_imports.push_str(&format!("from pkg import {mod_name}\n"));
        main_calls.push_str(&format!("total = total + {mod_name}.compute_{m:02}(40)\n"));
    }
    let main_src = format!("{main_imports}\n{main_calls}print(pkg.PKG_TAG, total)\n");
    let main_py = dir.join("main.py");
    fs::write(&main_py, &main_src).unwrap_or_else(|e| panic!("write main.py: {e}"));

    let (expected, _) = run_cpython_file_timed(&main_py, &dir);

    // 3. Cold serial (`jobs = Some(1)`) vs cold parallel (`jobs = None`) on Cranelift!
    let cache_clif_1 = dir.join("cache_clif_1");
    let exe_clif_1 = dir.join("exe_clif_1");
    let t0 = Instant::now();
    let rep_clif_1 = build_project_executable(
        &main_py,
        &exe_clif_1,
        &LinkOptions {
            cache_dir: Some(cache_clif_1),
            jobs: Some(1),
            ..LinkOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("serial Cranelift 20-mod build failed: {e}"));
    let clif_serial_secs = t0.elapsed().as_secs_f64();
    assert_eq!(rep_clif_1.sub_modules.len(), 21);
    assert_eq!(rep_clif_1.cache_hits, 0);
    assert_eq!(rep_clif_1.compiled_count, 22);
    assert_eq!(rep_clif_1.parallel_jobs, 1);
    assert_eq!(run_exe(&exe_clif_1, &dir), expected);

    let cache_shared = dir.join("cache_shared");
    let exe_clif_p = dir.join("exe_clif_p");
    let t1 = Instant::now();
    let rep_clif_p = build_project_executable(
        &main_py,
        &exe_clif_p,
        &LinkOptions {
            cache_dir: Some(cache_shared.clone()),
            jobs: None,
            ..LinkOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("parallel Cranelift 20-mod build failed: {e}"));
    let clif_par_secs = t1.elapsed().as_secs_f64();
    assert_eq!(rep_clif_p.sub_modules.len(), 21);
    assert_eq!(rep_clif_p.cache_hits, 0);
    assert_eq!(rep_clif_p.compiled_count, 22);
    assert_eq!(rep_clif_p.parallel_jobs, auto_jobs);
    assert_eq!(run_exe(&exe_clif_p, &dir), expected);

    // Warm incremental Cranelift rebuild -> 21/21 sub-module cache hits!
    let exe_clif_warm = dir.join("exe_clif_warm");
    let rep_clif_warm = build_project_executable(
        &main_py,
        &exe_clif_warm,
        &LinkOptions {
            cache_dir: Some(cache_shared.clone()),
            jobs: None,
            ..LinkOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("warm Cranelift 20-mod build failed: {e}"));
    assert_eq!(rep_clif_warm.cache_hits, 21);
    assert_eq!(rep_clif_warm.compiled_count, 1);
    assert_eq!(run_exe(&exe_clif_warm, &dir), expected);

    // 4. Cold serial (`jobs = Some(1)`) vs cold parallel (`jobs = None`) on LLVM `-O3`,
    //    sharing `cache_shared` with Cranelift to prove backend-tagged cache isolation!
    let cache_llvm_1 = dir.join("cache_llvm_1");
    let exe_llvm_1 = dir.join("exe_llvm_1");
    let llvm_aot = AotOptions {
        backend: CodegenBackend::Llvm,
        ..AotOptions::default()
    };
    let t2 = Instant::now();
    let rep_llvm_1 = build_project_executable(
        &main_py,
        &exe_llvm_1,
        &LinkOptions {
            aot: llvm_aot.clone(),
            cache_dir: Some(cache_llvm_1),
            jobs: Some(1),
            ..LinkOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("serial LLVM 20-mod build failed: {e}"));
    let llvm_serial_secs = t2.elapsed().as_secs_f64();
    assert_eq!(rep_llvm_1.cache_hits, 0);
    assert_eq!(run_exe(&exe_llvm_1, &dir), expected);

    let exe_llvm_p = dir.join("exe_llvm_p");
    let t3 = Instant::now();
    let rep_llvm_p = build_project_executable(
        &main_py,
        &exe_llvm_p,
        &LinkOptions {
            aot: llvm_aot.clone(),
            cache_dir: Some(cache_shared.clone()),
            jobs: None,
            ..LinkOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("parallel LLVM 20-mod build failed: {e}"));
    let llvm_par_secs = t3.elapsed().as_secs_f64();
    // Must compile fresh LLVM objects (zero collision with Cranelift entries in `cache_shared`)!
    assert_eq!(rep_llvm_p.cache_hits, 0);
    assert_eq!(rep_llvm_p.compiled_count, 22);
    assert_eq!(run_exe(&exe_llvm_p, &dir), expected);

    // Warm LLVM rebuild -> 21/21 sub-module cache hits!
    let exe_llvm_warm = dir.join("exe_llvm_warm");
    let rep_llvm_warm = build_project_executable(
        &main_py,
        &exe_llvm_warm,
        &LinkOptions {
            aot: llvm_aot,
            cache_dir: Some(cache_shared),
            jobs: None,
            ..LinkOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("warm LLVM 20-mod build failed: {e}"));
    assert_eq!(rep_llvm_warm.cache_hits, 21);
    assert_eq!(rep_llvm_warm.compiled_count, 1);
    assert_eq!(run_exe(&exe_llvm_warm, &dir), expected);

    let clif_speedup = clif_serial_secs / clif_par_secs.max(1e-6);
    let llvm_speedup = llvm_serial_secs / llvm_par_secs.max(1e-6);
    eprintln!(
        "[Phase 30 Parallel 20-Module Build (jobs={auto_jobs}, linker={linker_name})] Cranelift: {:.3}s -> {:.3}s ({:.2}x) | LLVM: {:.3}s -> {:.3}s ({:.2}x)",
        clif_serial_secs,
        clif_par_secs,
        clif_speedup,
        llvm_serial_secs,
        llvm_par_secs,
        llvm_speedup
    );
    if auto_jobs >= 2 {
        assert!(
            llvm_par_secs < llvm_serial_secs,
            "expected parallel LLVM 20-module build ({llvm_par_secs:.3}s) to beat serial ({llvm_serial_secs:.3}s)"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
