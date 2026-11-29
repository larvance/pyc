//! Phase 10 Grand Verification Suite ("It Just Works" Tier-1 C-API Bridge):
//! 1. Real unmodified CPython 3.14 `.cpython-314-x86_64-linux-gnu.so` extensions (`_decimal`, `_bz2`, `_sqlite3`, `array` + `memoryview`).
//! 2. Custom compiled CPython 3.14 C extension (`PyInit_*`, custom `PyTypeObject`, `PyBufferProcs` / `Py_buffer`,
//!    kwargs, bidirectional callbacks into `pyc` functions, bidirectional exception propagation).
//! 3. Zero static/DT_NEEDED `libpython` linkage verified via `ldd` (lazy on-demand `dlopen`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase10_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython(src: &str, extra_pypath: Option<&std::path::Path>) -> String {
    let mut cmd = Command::new("/usr/bin/python3.14");
    cmd.arg("-c").arg(src);
    if let Some(p) = extra_pypath {
        cmd.env("PYTHONPATH", p);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    assert!(
        out.status.success(),
        "CPython 3.14 failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_aot(tag: &str, src: &str, extra_pypath: Option<&std::path::Path>) -> String {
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
fn phase10_real_cpython_314_so_extensions_decimal_bz2_sqlite3_array() {
    let src = r#"
import _decimal
import _bz2
import _sqlite3
import array

# 1. Unmodified `_decimal.cpython-314-x86_64-linux-gnu.so`
Decimal = _decimal.Decimal
a = Decimal("12345678901234567890.125")
b = Decimal("0.875")
c = a + b
print("dec:", str(c), str(-b), a > b, a == b, c == Decimal("12345678901234567891.000"))
ctx1 = _decimal.getcontext()
ctx2 = _decimal.getcontext()
print("identity:", ctx1 is ctx2)

# 2. Unmodified `_bz2.cpython-314-x86_64-linux-gnu.so`
comp = _bz2.BZ2Compressor()
payload = b"pyc tier-1 c-api bridge " * 50
compressed = comp.compress(payload) + comp.flush()
decomp = _bz2.BZ2Decompressor()
restored = decomp.decompress(compressed)
print("bz2:", len(compressed) < len(payload), restored == payload)

# 3. Unmodified `_sqlite3.cpython-314-x86_64-linux-gnu.so`
conn = _sqlite3.connect(":memory:")
cur = conn.cursor()
cur.execute("CREATE TABLE items (id INTEGER, name TEXT, score REAL)")
cur.execute("INSERT INTO items VALUES (1, 'alpha', 9.5)")
cur.execute("INSERT INTO items VALUES (2, 'beta', 8.25)")
cur.execute("SELECT id, name, score FROM items ORDER BY id")
rows = cur.fetchall()
print("sqlite:", rows)
conn.close()

# 4. Unmodified `array` + Buffer Protocol (`Py_buffer` / `memoryview`)
arr = array.array("d", [1.5, 2.5, 3.5, 4.5])
mv = memoryview(arr)
print("mv:", mv.format, mv.itemsize, mv.ndim, mv.shape, mv.strides, mv.nbytes, len(mv), mv[2], mv.tolist())
"#;

    let expected = run_cpython(src, None);
    let actual = run_aot("real_so_exts", src, None);
    assert_eq!(actual, expected, "CPython 3.14 .so bridge mismatch");
}

#[test]
fn phase10_custom_compiled_cext_buffer_protocol_callbacks_and_exceptions() {
    let ext_dir = fresh_dir("custom_cext");
    let c_path = ext_dir.join("demo_cext.c");
    let so_path = ext_dir.join("demo_cext.cpython-314-x86_64-linux-gnu.so");

    let c_src = r#"
#define PY_SSIZE_T_CLEAN
#include <Python.h>

typedef struct {
    PyObject_HEAD
    double data[4];
} VecBufObject;

static int vecbuf_getbuffer(PyObject *exporter, Py_buffer *view, int flags) {
    VecBufObject *self = (VecBufObject *)exporter;
    int res = PyBuffer_FillInfo(view, exporter, self->data, sizeof(self->data), 0, flags);
    if (res == 0) {
        view->format = "d";
        view->itemsize = sizeof(double);
        view->ndim = 1;
        static Py_ssize_t shape[1] = {4};
        static Py_ssize_t strides[1] = {sizeof(double)};
        view->shape = shape;
        view->strides = strides;
    }
    return res;
}

static PyBufferProcs vecbuf_as_buffer = {
    .bf_getbuffer = vecbuf_getbuffer,
    .bf_releasebuffer = NULL,
};

static PyObject *vecbuf_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    VecBufObject *self = (VecBufObject *)type->tp_alloc(type, 0);
    if (!self) return NULL;
    double a = 0.0, b = 0.0, c = 0.0, d = 0.0;
    if (!PyArg_ParseTuple(args, "dddd", &a, &b, &c, &d)) {
        Py_DECREF(self);
        return NULL;
    }
    self->data[0] = a;
    self->data[1] = b;
    self->data[2] = c;
    self->data[3] = d;
    return (PyObject *)self;
}

static PyTypeObject VecBufType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "demo_cext.VecBuf",
    .tp_basicsize = sizeof(VecBufObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = vecbuf_new,
    .tp_as_buffer = &vecbuf_as_buffer,
};

static PyObject *scaled_sum(PyObject *self, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"a", "b", "scale", NULL};
    long long a = 0, b = 0, scale = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "LL|L", kwlist, &a, &b, &scale)) {
        return NULL;
    }
    return PyLong_FromLongLong((a + b) * scale);
}

static PyObject *apply_callback(PyObject *self, PyObject *args) {
    PyObject *cb = NULL;
    long long x = 0;
    if (!PyArg_ParseTuple(args, "OL", &cb, &x)) {
        return NULL;
    }
    PyObject *arg = PyLong_FromLongLong(x);
    PyObject *call_args = PyTuple_Pack(1, arg);
    Py_DECREF(arg);
    PyObject *res = PyObject_Call(cb, call_args, NULL);
    Py_DECREF(call_args);
    return res;
}

static PyObject *div_exact(PyObject *self, PyObject *args) {
    double a = 0.0, b = 0.0;
    if (!PyArg_ParseTuple(args, "dd", &a, &b)) {
        return NULL;
    }
    if (b == 0.0) {
        PyErr_SetString(PyExc_ZeroDivisionError, "c division by zero");
        return NULL;
    }
    return PyFloat_FromDouble(a / b);
}

static PyMethodDef DemoMethods[] = {
    {"scaled_sum", (PyCFunction)scaled_sum, METH_VARARGS | METH_KEYWORDS, "scaled sum"},
    {"apply_callback", apply_callback, METH_VARARGS, "invoke python callback"},
    {"div_exact", div_exact, METH_VARARGS, "divide or raise ZeroDivisionError"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef demomodule = {
    PyModuleDef_HEAD_INIT,
    "demo_cext",
    "Demo CPython 3.14 extension",
    -1,
    DemoMethods
};

PyMODINIT_FUNC PyInit_demo_cext(void) {
    if (PyType_Ready(&VecBufType) < 0) return NULL;
    PyObject *m = PyModule_Create(&demomodule);
    if (!m) return NULL;
    Py_INCREF(&VecBufType);
    PyModule_AddObject(m, "VecBuf", (PyObject *)&VecBufType);
    return m;
}
"#;
    fs::write(&c_path, c_src).unwrap_or_else(|e| panic!("write c file: {e}"));

    let cc_out = Command::new("cc")
        .arg("-shared")
        .arg("-fPIC")
        .arg("-O2")
        .arg("-I/usr/include/python3.14")
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cc: {e}"));
    assert!(
        cc_out.status.success(),
        "failed to compile demo_cext:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let py_src = r#"
import demo_cext

# 1. C kwargs + return value
print("kwargs:", demo_cext.scaled_sum(3, 4), demo_cext.scaled_sum(3, 4, scale=10))

# 2. Custom C `PyTypeObject` + `PyBufferProcs` -> `memoryview`
vb = demo_cext.VecBuf(1.25, 2.5, 3.75, 5.0)
mv = memoryview(vb)
print("buf:", mv.format, mv.shape, mv.nbytes, mv.tolist())

# 3. Bidirectional callback: C extension calling back into `pyc`-compiled Python function!
def triple_plus_one(n):
    return n * 3 + 1

print("cb_ok:", demo_cext.apply_callback(triple_plus_one, 14))

# 4. Bidirectional exception propagation (pyc -> C -> pyc AND C -> pyc)
def boom(n):
    raise ValueError(f"bad:{n}")

try:
    demo_cext.apply_callback(boom, 7)
except ValueError as e:
    print("cb_exc:", str(e))

try:
    demo_cext.div_exact(10.0, 0.0)
except ZeroDivisionError as e:
    print("c_exc:", str(e))
"#;

    let expected = run_cpython(py_src, Some(&ext_dir));
    let actual = run_aot("custom_cext", py_src, Some(&ext_dir));
    let _ = fs::remove_dir_all(&ext_dir);
    assert_eq!(
        actual, expected,
        "custom CPython 3.14 C-extension mismatch"
    );
}

#[test]
fn phase10_zero_dt_needed_libpython_dependency() {
    let dir = fresh_dir("ldd_check");
    let exe = dir.join("pure_prog");
    let rep = build_executable_from_bytes(
        "pure_prog",
        b"print(sum(range(100)))\n",
        &exe,
        AotOptions::default(),
    )
    .unwrap_or_else(|e| panic!("build failed: {e}"));

    let ldd = Command::new("ldd")
        .arg(&rep.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("ldd failed: {e}"));
    let ldd_out = String::from_utf8_lossy(&ldd.stdout);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        !ldd_out.contains("libpython"),
        "compiled binary must NOT have DT_NEEDED on libpython (lazy dlopen only):\n{ldd_out}"
    );
}
