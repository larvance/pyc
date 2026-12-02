//! Phase 36 Grand Verification Suite — Full C-API & HPy 0.9 Compatibility:
//! 1. Unmodified CPython 3.14 C-extension test suite parity (`xxlimited`, `xxlimited_35`,
//!    `_testmultiphase`, `_testsinglephase`, `_testbuffer` N-D strided/Fortran/negative-stride/cast
//!    `memoryview`, `_testlimitedcapi` vectorcall & weakref, `_datetime.datetime_CAPI` `PyCapsule`,
//!    pure-Python subclassing a C-extension type, and custom C-extension exception raising/catching)
//!    verified on BOTH Cranelift and LLVM `-O3` against `/usr/bin/python3.14`.
//! 2. Clean-room `abi3` (PEP 384 `PyType_FromSpec`, `PyMemberDef`, `PyGetSetDef`, `tp_call`,
//!    `tp_iter`/`tp_iternext`, `tp_richcompare`, `tp_hash`), PEP 489 multi-phase init
//!    (`PyModuleDef_Init`, `Py_mod_exec`, `PyModule_GetState`), PEP 590 vectorcall
//!    (`METH_FASTCALL`, `PyObject_Vectorcall`), `PyCapsule` (with destructor), `PyStructSequence`,
//!    `PyWeakref`, `PyByteArray`, `PyNumber_*`/`PySequence_*`/`PyMapping_*`/`PySet_*`,
//!    `PyErr_NewException`, `Py_BEGIN_ALLOW_THREADS`/`Py_END_ALLOW_THREADS`, and `PyMem_*`
//!    verified with ZERO `libpython` on BOTH Cranelift and LLVM `-O3`.
//! 3. Clean-room HPy 0.9 (`HPyType_FromSpec`, `HPy_New`, `HPy_AsStruct`, `HPyDef_SLOT`/`MEMBER`/`GETSET`,
//!    `HPyField`, `HPyGlobal`, `HPyTracker`, `HPy_mod_exec`, `HPy_tp_destroy`) verified with
//!    ZERO `libpython` on BOTH Cranelift and LLVM `-O3`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, CodegenBackend, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase36_{tag}_{}_{n}", std::process::id()));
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

fn run_aot_backend(
    tag: &str,
    src: &str,
    extra_pypath: Option<&Path>,
    backend: CodegenBackend,
) -> String {
    let dir = fresh_dir(tag);
    let exe = dir.join("prog");
    let opts = AotOptions {
        backend,
        optimize: true,
        optimize_level: 3,
        ..AotOptions::default()
    };
    let rep = build_executable_from_bytes(tag, src.as_bytes(), &exe, opts)
        .unwrap_or_else(|e| panic!("AOT build failed for {tag} ({backend:?}): {e}"));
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
        "compiled binary {tag} ({backend:?}) failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

fn run_cpython314(src: &str) -> String {
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke /usr/bin/python3.14: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "CPython 3.14 failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    stdout
}

#[test]
fn phase36_cpython_capi_test_extensions_parity() {
    let py_src = r#"
import weakref
import xxlimited
import xxlimited_35
import _testmultiphase
import _testsinglephase
import _testbuffer
import _testlimitedcapi
import _datetime

# 1. xxlimited + xxlimited_35 + custom C-extension exception + pure-Python subclassing
print("xxlimited.foo:", xxlimited.foo(3, 4))
x = xxlimited.new()
x.demo_attr = 99
print("xxo:", x.demo("ok"), x.demo_attr, isinstance(x, xxlimited.Xxo))
try:
    raise xxlimited.Error("boom36")
except xxlimited.Error as e:
    print("xxerr:", str(e))

class MySubStr(xxlimited.Str):
    def shout(self):
        return self.upper() + "!"

s = MySubStr("hello")
print("substr:", s.shout(), isinstance(s, xxlimited.Str), isinstance(s, MySubStr))
print("xx35.foo:", xxlimited_35.foo(10, 20))

# 2. _testmultiphase (PEP 489) + _testsinglephase
print("mp:", _testmultiphase.foo(6, 7), _testmultiphase.int_const, _testmultiphase.str_const)
ex = _testmultiphase.Example()
print("mp.ex:", ex.demo("hi"))
print("sp:", _testsinglephase.sum(11, 31), _testsinglephase.int_const, _testsinglephase.str_const)

# 3. _testbuffer: N-D strided, writable, Fortran order, negative-stride slice, cast
arr = _testbuffer.ndarray([1, 2, 3, 4, 5, 6], shape=[2, 3], format="i", flags=_testbuffer.ND_WRITABLE)
mv = memoryview(arr)
print("nd2:", mv.ndim, mv.shape, mv.strides, mv.c_contiguous, mv.f_contiguous, mv.tolist(), mv[1, 2])
mv[0, 1] = 20
print("nd2_mut:", mv.tolist())

arr_f = _testbuffer.ndarray([1, 2, 3, 4, 5, 6], shape=[2, 3], format="i", flags=_testbuffer.ND_FORTRAN)
mv_f = memoryview(arr_f)
print("ndf:", mv_f.shape, mv_f.strides, mv_f.c_contiguous, mv_f.f_contiguous, mv_f.tolist())

arr_rev = _testbuffer.ndarray([10, 20, 30, 40], shape=[4], format="i")
mv_rev = memoryview(arr_rev)[::-1]
print("ndrev:", mv_rev.shape, mv_rev.strides, mv_rev.tolist())

mv_b = memoryview(b"\x01\x00\x02\x00\x03\x00\x04\x00").cast("H", shape=[2, 2])
print("cast:", mv_b.shape, mv_b.tolist())

# 4. _testlimitedcapi vectorcall + weakref + _datetime PyCapsule
vc = _testlimitedcapi.LimitedVectorCallClass()
print("vc:", vc())
wobj = _testlimitedcapi.HeapCTypeWithRelativeWeakref()
wref = weakref.ref(wobj)
other = _testlimitedcapi.HeapCTypeWithRelativeWeakref()
print("wref:", wref() == wobj, wref() == other)
print("dt_cap:", repr(_datetime.datetime_CAPI).startswith('<capsule object "datetime.datetime_CAPI"'))
"#;

    let expected = run_cpython314(py_src);
    let cl_out = run_aot_backend("p36_cpy_cl", py_src, None, CodegenBackend::Cranelift);
    assert_eq!(
        cl_out, expected,
        "Phase 36 Cranelift CPython C-extension parity mismatch"
    );
    let llvm_out = run_aot_backend("p36_cpy_llvm", py_src, None, CodegenBackend::Llvm);
    assert_eq!(
        llvm_out, expected,
        "Phase 36 LLVM -O3 CPython C-extension parity mismatch"
    );
}

#[test]
fn phase36_clean_room_abi3_pep489_pep384_zero_libpython() {
    let ext_dir = fresh_dir("abi3_p36");
    let c_path = ext_dir.join("abi3_p36.c");
    let so_path = ext_dir.join("abi3_p36.pyc_capi.so");

    let c_src = r#"
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int exec_runs;
    int capsule_dtors;
    PyObject *custom_exc;
    PyTypeObject *pair_type;
} ModState;

static int g_cap_dtor_count = 0;

static void cap_dtor(PyObject *cap) {
    void *p = PyCapsule_GetPointer(cap, "abi3_p36.payload");
    if (p) {
        free(p);
    }
    g_cap_dtor_count++;
}

typedef struct {
    PyObject_HEAD
    long long x;
    double scale;
    long long limit;
    long long cursor;
} CounterObj;

static PyObject *counter_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    (void)kwds;
    CounterObj *self = (CounterObj *)PyType_GenericAlloc(type, 0);
    if (!self) return NULL;
    long long x = 0, limit = 3;
    double scale = 1.0;
    if (!PyArg_ParseTuple(args, "L|dL", &x, &scale, &limit)) {
        Py_DECREF(self);
        return NULL;
    }
    self->x = x;
    self->scale = scale;
    self->limit = limit;
    self->cursor = 0;
    return (PyObject *)self;
}

static PyObject *counter_repr(PyObject *obj) {
    CounterObj *c = (CounterObj *)obj;
    char buf[96];
    snprintf(buf, sizeof(buf), "Counter(x=%lld, scale=%.1f)", c->x, c->scale);
    return PyUnicode_FromString(buf);
}

static PyObject *counter_call(PyObject *obj, PyObject *args, PyObject *kw) {
    (void)kw;
    CounterObj *c = (CounterObj *)obj;
    long long delta = 0;
    if (!PyArg_ParseTuple(args, "L", &delta)) return NULL;
    c->x += delta;
    return PyLong_FromLongLong(c->x);
}

static PyObject *counter_iter(PyObject *obj) {
    CounterObj *c = (CounterObj *)obj;
    c->cursor = 0;
    Py_INCREF(obj);
    return obj;
}

static PyObject *counter_iternext(PyObject *obj) {
    CounterObj *c = (CounterObj *)obj;
    if (c->cursor >= c->limit) {
        return NULL;
    }
    long long v = c->x + c->cursor;
    c->cursor++;
    return PyLong_FromLongLong(v);
}

static PyObject *counter_richcmp(PyObject *a, PyObject *b, int op) {
    CounterObj *ca = (CounterObj *)a;
    CounterObj *cb = (CounterObj *)b;
    int r = 0;
    switch (op) {
        case Py_LT: r = ca->x < cb->x; break;
        case Py_LE: r = ca->x <= cb->x; break;
        case Py_EQ: r = ca->x == cb->x; break;
        case Py_NE: r = ca->x != cb->x; break;
        case Py_GT: r = ca->x > cb->x; break;
        case Py_GE: r = ca->x >= cb->x; break;
        default: Py_RETURN_NOTIMPLEMENTED;
    }
    return PyBool_FromLong(r);
}

static Py_ssize_t counter_hash(PyObject *obj) {
    CounterObj *c = (CounterObj *)obj;
    return (Py_ssize_t)(c->x * 31 + 7);
}

static PyObject *counter_get_scaled(PyObject *obj, void *closure) {
    (void)closure;
    CounterObj *c = (CounterObj *)obj;
    return PyFloat_FromDouble((double)c->x * c->scale);
}

static int counter_set_scaled(PyObject *obj, PyObject *val, void *closure) {
    (void)closure;
    CounterObj *c = (CounterObj *)obj;
    double v = PyFloat_AsDouble(val);
    if (PyErr_Occurred()) return -1;
    c->x = (long long)(v / c->scale);
    return 0;
}

static PyObject *counter_fast_add(PyObject *obj, PyObject *const *args, Py_ssize_t nargs) {
    CounterObj *c = (CounterObj *)obj;
    long long total = c->x;
    for (Py_ssize_t i = 0; i < nargs; i++) {
        total += PyLong_AsLongLong(args[i]);
        if (PyErr_Occurred()) return NULL;
    }
    return PyLong_FromLongLong(total);
}

static PyMemberDef counter_members[] = {
    {"x", T_LONGLONG, offsetof(CounterObj, x), 0, "counter x"},
    {"scale", T_DOUBLE, offsetof(CounterObj, scale), READONLY, "readonly scale"},
    {NULL, 0, 0, 0, NULL}
};

static PyGetSetDef counter_getset[] = {
    {"scaled", counter_get_scaled, counter_set_scaled, "x * scale", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyMethodDef counter_methods[] = {
    {"fast_add", (PyCFunction)counter_fast_add, METH_FASTCALL, "vectorcall add"},
    {NULL, NULL, 0, NULL}
};

static PyType_Slot counter_slots[] = {
    {Py_tp_new, (void *)counter_new},
    {Py_tp_repr, (void *)counter_repr},
    {Py_tp_call, (void *)counter_call},
    {Py_tp_iter, (void *)counter_iter},
    {Py_tp_iternext, (void *)counter_iternext},
    {Py_tp_richcompare, (void *)counter_richcmp},
    {Py_tp_hash, (void *)counter_hash},
    {Py_tp_members, (void *)counter_members},
    {Py_tp_getset, (void *)counter_getset},
    {Py_tp_methods, (void *)counter_methods},
    {0, NULL}
};

static PyType_Spec counter_spec = {
    "abi3_p36.Counter",
    sizeof(CounterObj),
    0,
    Py_TPFLAGS_DEFAULT,
    counter_slots
};

static PyStructSequence_Field pair_fields[] = {
    {"first", "first element"},
    {"second", "second element"},
    {NULL, NULL}
};

static PyStructSequence_Desc pair_desc = {
    "abi3_p36.Pair",
    "Pair struct sequence",
    pair_fields,
    2
};

static PyObject *mod_state_info(PyObject *m, PyObject *arg) {
    (void)arg;
    ModState *st = (ModState *)PyModule_GetState(m);
    const char *nm = PyModule_GetName(m);
    return Py_BuildValue("(si)", nm, st->exec_runs);
}

static PyObject *mod_vectorcall_demo(PyObject *m, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    (void)m;
    if (nargs < 2) {
        PyErr_SetString(PyExc_TypeError, "expected (fn, val)");
        return NULL;
    }
    PyObject *fn = args[0];
    PyObject *call_args[2] = { args[1], NULL };
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nkw == 1) {
        call_args[1] = args[nargs];
        return PyObject_Vectorcall(fn, call_args, 1, kwnames);
    }
    return PyObject_CallOneArg(fn, args[1]);
}

static PyObject *mod_make_capsule(PyObject *m, PyObject *arg) {
    (void)m;
    long long v = PyLong_AsLongLong(arg);
    if (PyErr_Occurred()) return NULL;
    long long *heap_v = (long long *)malloc(sizeof(long long));
    *heap_v = v;
    PyObject *cap = PyCapsule_New(heap_v, "abi3_p36.payload", cap_dtor);
    PyCapsule_SetContext(cap, (void *)(intptr_t)777);
    return cap;
}

static PyObject *mod_read_capsule(PyObject *m, PyObject *cap) {
    (void)m;
    if (!PyCapsule_IsValid(cap, "abi3_p36.payload")) {
        PyErr_SetString(PyExc_ValueError, "invalid capsule");
        return NULL;
    }
    long long *p = (long long *)PyCapsule_GetPointer(cap, "abi3_p36.payload");
    intptr_t ctx = (intptr_t)PyCapsule_GetContext(cap);
    return Py_BuildValue("(LL)", *p, (long long)ctx);
}

static PyObject *mod_cap_dtor_count(PyObject *m, PyObject *arg) {
    (void)m; (void)arg;
    return PyLong_FromLong(g_cap_dtor_count);
}

static PyObject *mod_make_pair(PyObject *m, PyObject *const *args, Py_ssize_t nargs) {
    ModState *st = (ModState *)PyModule_GetState(m);
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "need 2 args");
        return NULL;
    }
    PyObject *p = PyStructSequence_New(st->pair_type);
    Py_INCREF(args[0]);
    Py_INCREF(args[1]);
    PyStructSequence_SetItem(p, 0, args[0]);
    PyStructSequence_SetItem(p, 1, args[1]);
    return p;
}

static PyObject *mod_protocols_demo(PyObject *m, PyObject *const *args, Py_ssize_t nargs) {
    (void)m;
    if (nargs != 3) return NULL;
    PyObject *num = args[0];
    PyObject *seq = args[1];
    PyObject *mp = args[2];
    PyObject *neg = PyNumber_Negative(num);
    PyObject *ab = PyNumber_Absolute(neg);
    long long ab_v = PyLong_AsLongLong(ab);
    Py_DECREF(neg);
    Py_DECREF(ab);

    PyObject *tup = PySequence_Tuple(seq);
    Py_ssize_t tlen = PySequence_Size(tup);
    int has_k = PyMapping_HasKeyString(mp, "k");
    PyObject *kv = PyMapping_GetItemString(mp, "k");
    long long k_int = PyLong_AsLongLong(kv);
    Py_DECREF(tup);
    Py_DECREF(kv);

    PyObject *ba = PyByteArray_FromStringAndSize("abc", 3);
    PyByteArray_Resize(ba, 5);
    char *raw = PyByteArray_AsString(ba);
    raw[3] = 'd';
    raw[4] = 'e';
    Py_ssize_t ba_sz = PyByteArray_Size(ba);
    Py_DECREF(ba);

    PyObject *st = PySet_New(seq);
    PyObject *extra = PyLong_FromLong(99);
    PySet_Add(st, extra);
    int has99 = PySet_Contains(st, extra);
    Py_ssize_t ssz = PySet_Size(st);
    Py_DECREF(extra);
    Py_DECREF(st);

    long long bg_sum = 0;
    Py_BEGIN_ALLOW_THREADS
    long long *tmp = (long long *)PyMem_Malloc(4 * sizeof(long long));
    for (int i = 0; i < 4; i++) tmp[i] = (i + 1) * 10;
    for (int i = 0; i < 4; i++) bg_sum += tmp[i];
    PyMem_Free(tmp);
    Py_END_ALLOW_THREADS

    return Py_BuildValue("(LLiLLLLL)", ab_v, (long long)tlen, has_k, k_int, (long long)ba_sz, (long long)has99, (long long)ssz, bg_sum);
}

static PyObject *mod_weakref_demo(PyObject *m, PyObject *obj) {
    (void)m;
    PyObject *wr = PyWeakref_NewRef(obj, NULL);
    if (!wr) return NULL;
    PyObject *out = NULL;
    int rc = PyWeakref_GetRef(wr, &out);
    Py_DECREF(wr);
    if (rc == 1 && out != NULL) {
        int eq = PyObject_RichCompareBool(out, obj, Py_EQ);
        Py_DECREF(out);
        return Py_BuildValue("(ii)", rc, eq);
    }
    return Py_BuildValue("(ii)", rc, 0);
}

static PyObject *mod_raise_custom(PyObject *m, PyObject *arg) {
    (void)arg;
    ModState *st = (ModState *)PyModule_GetState(m);
    PyErr_SetString(st->custom_exc, "custom abi3 failure");
    return NULL;
}

static PyMethodDef mod_methods[] = {
    {"state_info", mod_state_info, METH_NOARGS, "module state info"},
    {"vcall", (PyCFunction)mod_vectorcall_demo, METH_FASTCALL | METH_KEYWORDS, "vectorcall demo"},
    {"make_capsule", mod_make_capsule, METH_O, "make capsule"},
    {"read_capsule", mod_read_capsule, METH_O, "read capsule"},
    {"cap_dtor_count", mod_cap_dtor_count, METH_NOARGS, "capsule dtor count"},
    {"make_pair", (PyCFunction)mod_make_pair, METH_FASTCALL, "make structseq"},
    {"protocols", (PyCFunction)mod_protocols_demo, METH_FASTCALL, "protocol apis"},
    {"weakref_demo", mod_weakref_demo, METH_O, "weakref apis"},
    {"raise_custom", mod_raise_custom, METH_NOARGS, "raise custom exc"},
    {NULL, NULL, 0, NULL}
};

static int mod_exec(PyObject *m) {
    ModState *st = (ModState *)PyModule_GetState(m);
    st->exec_runs = 1;
    PyObject *cty = PyType_FromSpec(&counter_spec);
    if (!cty) return -1;
    if (PyModule_AddObjectRef(m, "Counter", cty) < 0) return -1;
    st->custom_exc = PyErr_NewException("abi3_p36.Abi3Error", NULL, NULL);
    if (PyModule_AddObjectRef(m, "Abi3Error", st->custom_exc) < 0) return -1;
    st->pair_type = PyStructSequence_NewType(&pair_desc);
    return 0;
}

static PyModuleDef_Slot mod_slots[] = {
    {Py_mod_exec, (void *)mod_exec},
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, NULL}
};

static PyModuleDef abi3_p36_def = {
    PyModuleDef_HEAD_INIT,
    "abi3_p36",
    "Phase 36 clean-room abi3 PEP 489/384/590 test extension",
    sizeof(ModState),
    mod_methods,
    mod_slots,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit_abi3_p36(void) {
    return PyModuleDef_Init(&abi3_p36_def);
}
"#;
    fs::write(&c_path, c_src).unwrap_or_else(|e| panic!("write abi3_p36.c: {e}"));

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
        "failed to compile abi3_p36.c:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let py_src = r#"
import abi3_p36

print("state:", abi3_p36.state_info())
c = abi3_p36.Counter(10, 2.5, 4)
print("repr:", repr(c), "inst:", isinstance(c, abi3_p36.Counter))
print("members:", c.x, c.scale, c.scaled)
c.x = 20
print("after_x:", c.x, c.scaled)
c.scaled = 100.0
print("after_scaled:", c.x, c.scaled)
try:
    c.scale = 9.0
except AttributeError:
    print("readonly_ok: True")
print("call:", c(5), "fast_add:", c.fast_add(1, 2, 3))
print("iter:", list(c))
c2 = abi3_p36.Counter(50, 1.0, 2)
print("cmp:", c < c2, c == c, c != c2, hash(c) == 45 * 31 + 7)

def combine(a, mult=1):
    return a * mult + 1

print("vcall:", abi3_p36.vcall(combine, 7), abi3_p36.vcall(combine, 7, mult=4))

cap = abi3_p36.make_capsule(12345)
print("cap:", abi3_p36.read_capsule(cap))
del cap
print("cap_dtor:", abi3_p36.cap_dtor_count())

p = abi3_p36.make_pair("alpha", 42)
print("pair:", p.first, p.second, p[0], p[1], len(p), repr(p))
print("proto:", abi3_p36.protocols(17, [1, 2, 3], {"k": 88}))

class Box:
    pass
b = Box()
print("wref:", abi3_p36.weakref_demo(b))

try:
    abi3_p36.raise_custom()
except abi3_p36.Abi3Error as e:
    print("custom_exc:", str(e))

with open("/proc/self/maps", "r") as fp:
    maps = fp.read()
print("has_libpython:", "libpython" in maps)
"#;

    let expected = "\
state: ('abi3_p36', 1)
repr: Counter(x=10, scale=2.5) inst: True
members: 10 2.5 25.0
after_x: 20 50.0
after_scaled: 40 100.0
readonly_ok: True
call: 45 fast_add: 51
iter: [45, 46, 47, 48]
cmp: True True True True
vcall: 8 29
cap: (12345, 777)
cap_dtor: 1
pair: alpha 42 alpha 42 2 abi3_p36.Pair(first='alpha', second=42)
proto: (17, 3, 1, 88, 5, 1, 4, 100)
wref: (1, 1)
custom_exc: custom abi3 failure
has_libpython: False
";

    let cl_out = run_aot_backend(
        "p36_abi3_cl",
        py_src,
        Some(&ext_dir),
        CodegenBackend::Cranelift,
    );
    assert_eq!(
        cl_out, expected,
        "Phase 36 Cranelift clean-room abi3 mismatch"
    );
    let llvm_out = run_aot_backend(
        "p36_abi3_llvm",
        py_src,
        Some(&ext_dir),
        CodegenBackend::Llvm,
    );
    assert_eq!(
        llvm_out, expected,
        "Phase 36 LLVM -O3 clean-room abi3 mismatch"
    );
    let _ = fs::remove_dir_all(&ext_dir);
}

#[test]
fn phase36_clean_room_hpy09_types_fields_globals_tracker_zero_libpython() {
    let ext_dir = fresh_dir("hpy09_p36");
    let c_path = ext_dir.join("hpy09_p36.c");
    let so_path = ext_dir.join("hpy09_p36.hpy.so");

    let c_src = r#"
#include "hpy.h"
#include <stddef.h>
#include <stdio.h>

typedef struct {
    long long x;
    double factor;
    HPyField tag;
} PointObj;

HPyType_HELPERS(PointObj)

static HPyGlobal g_point_type = HPyGlobal_NULL;
static HPyGlobal g_label = HPyGlobal_NULL;
static int g_destroy_count = 0;

static void point_destroy(void *data) {
    (void)data;
    g_destroy_count++;
}

static HPy point_new(HPyContext *ctx, HPy cls, const HPy *args, ssize_t nargs, HPy kwnames) {
    (void)kwnames;
    PointObj *p = NULL;
    HPy h = HPy_New(ctx, cls, &p);
    if (HPy_IsNull(h)) return HPy_NULL;
    p->x = nargs >= 1 ? HPyLong_AsLongLong(ctx, args[0]) : 0;
    p->factor = nargs >= 2 ? HPyFloat_AsDouble(ctx, args[1]) : 1.0;
    p->tag = HPyField_NULL;
    if (nargs >= 3) {
        HPyField_Store(ctx, h, &p->tag, args[2]);
    }
    return h;
}

static HPy point_repr(HPyContext *ctx, HPy self) {
    PointObj *p = PointObj_AsStruct(ctx, self);
    char buf[96];
    snprintf(buf, sizeof(buf), "Point(x=%lld, factor=%.1f)", p->x, p->factor);
    return HPyUnicode_FromString(ctx, buf);
}

static HPy point_add(HPyContext *ctx, HPy a, HPy b) {
    PointObj *pa = PointObj_AsStruct(ctx, a);
    PointObj *pb = PointObj_AsStruct(ctx, b);
    HPy cls = HPyGlobal_Load(ctx, g_point_type);
    PointObj *out_p = NULL;
    HPy out = HPy_New(ctx, cls, &out_p);
    HPy_Close(ctx, cls);
    out_p->x = pa->x + pb->x;
    out_p->factor = pa->factor + pb->factor;
    out_p->tag = HPyField_NULL;
    return out;
}

static HPy point_richcmp(HPyContext *ctx, HPy a, HPy b, int op) {
    PointObj *pa = PointObj_AsStruct(ctx, a);
    PointObj *pb = PointObj_AsStruct(ctx, b);
    int r = 0;
    if (op == HPy_EQ) r = pa->x == pb->x;
    else if (op == HPy_LT) r = pa->x < pb->x;
    else if (op == HPy_NE) r = pa->x != pb->x;
    return HPyBool_FromBool(ctx, r);
}

static HPy point_get_tag(HPyContext *ctx, HPy self, void *closure) {
    (void)closure;
    PointObj *p = PointObj_AsStruct(ctx, self);
    if (HPyField_IsNull(p->tag)) return HPy_Dup(ctx, ctx->h_None);
    return HPyField_Load(ctx, self, p->tag);
}

static int point_set_tag(HPyContext *ctx, HPy self, HPy val, void *closure) {
    (void)closure;
    PointObj *p = PointObj_AsStruct(ctx, self);
    HPyField_Store(ctx, self, &p->tag, val);
    return 0;
}

static HPy point_weighted(HPyContext *ctx, HPy self) {
    PointObj *p = PointObj_AsStruct(ctx, self);
    return HPyFloat_FromDouble(ctx, (double)p->x * p->factor);
}

HPyDef_SLOT(pt_new_def, point_new, HPy_tp_new)
HPyDef_SLOT(pt_destroy_def, point_destroy, HPy_tp_destroy)
HPyDef_SLOT(pt_repr_def, point_repr, HPy_tp_repr)
HPyDef_SLOT(pt_add_def, point_add, HPy_nb_add)
HPyDef_SLOT(pt_rcmp_def, point_richcmp, HPy_tp_richcompare)
HPyDef_MEMBER(pt_x_def, "x", HPyMember_LONGLONG, offsetof(PointObj, x), 0)
HPyDef_MEMBER(pt_factor_def, "factor", HPyMember_DOUBLE, offsetof(PointObj, factor), 1)
HPyDef_GETSET(pt_tag_def, "tag", point_get_tag, point_set_tag, NULL)
HPyDef_METH(pt_weighted_def, "weighted", point_weighted, HPyFunc_NOARGS)

static HPyDef *PointDefines[] = {
    &pt_new_def,
    &pt_destroy_def,
    &pt_repr_def,
    &pt_add_def,
    &pt_rcmp_def,
    &pt_x_def,
    &pt_factor_def,
    &pt_tag_def,
    &pt_weighted_def,
    NULL
};

static HPyType_Spec PointSpec = {
    .name = "hpy09_p36.Point",
    .basicsize = sizeof(PointObj),
    .itemsize = 0,
    .flags = HPy_TPFLAGS_DEFAULT,
    .defines = PointDefines
};

static HPy get_label_impl(HPyContext *ctx, HPy self) {
    (void)self;
    return HPyGlobal_Load(ctx, g_label);
}

static HPy tracker_build_impl(HPyContext *ctx, HPy self, HPy arg) {
    (void)self;
    long long n = HPyLong_AsLongLong(ctx, arg);
    HPyTracker ht = HPyTracker_New(ctx, n);
    HPy lst = HPyList_New(ctx, 0);
    for (long long i = 0; i < n; i++) {
        HPy item = HPyLong_FromLongLong(ctx, (i + 1) * 10);
        HPyTracker_Add(ctx, ht, item);
        HPyList_Append(ctx, lst, item);
    }
    HPyTracker_Close(ctx, ht);
    return lst;
}

static HPy inspect_point_impl(HPyContext *ctx, HPy self, HPy pt) {
    (void)self;
    HPy cls = HPyGlobal_Load(ctx, g_point_type);
    int is_pt = HPy_TypeCheck(ctx, pt, cls);
    HPy has_x = HPyBool_FromBool(ctx, HPy_HasAttr_s(ctx, pt, "x"));
    HPy x_val = HPy_GetAttr_s(ctx, pt, "x");
    HPy r_val = HPy_Repr(ctx, pt);
    HPy items[4] = { HPyBool_FromBool(ctx, is_pt), has_x, x_val, r_val };
    HPy tup = HPyTuple_FromArray(ctx, items, 4);
    HPy_Close(ctx, cls);
    HPy_Close(ctx, has_x);
    HPy_Close(ctx, x_val);
    HPy_Close(ctx, r_val);
    return tup;
}

static HPy destroy_count_impl(HPyContext *ctx, HPy self) {
    (void)self;
    return HPyLong_FromLongLong(ctx, g_destroy_count);
}

static int mod_exec_impl(HPyContext *ctx, HPy m) {
    HPy pt_type = HPyType_FromSpec(ctx, &PointSpec, NULL);
    if (HPy_IsNull(pt_type)) return -1;
    HPyGlobal_Store(ctx, &g_point_type, pt_type);
    HPy_SetAttr_s(ctx, m, "Point", pt_type);
    HPy_Close(ctx, pt_type);

    HPy lbl = HPyUnicode_FromString(ctx, "hpy09-global-ok");
    HPyGlobal_Store(ctx, &g_label, lbl);
    HPy_Close(ctx, lbl);
    return 0;
}

HPyDef_METH(get_label_def, "get_label", get_label_impl, HPyFunc_NOARGS)
HPyDef_METH(tracker_build_def, "tracker_build", tracker_build_impl, HPyFunc_O)
HPyDef_METH(inspect_point_def, "inspect_point", inspect_point_impl, HPyFunc_O)
HPyDef_METH(destroy_count_def, "destroy_count", destroy_count_impl, HPyFunc_NOARGS)
HPyDef_SLOT(mod_exec_def, mod_exec_impl, HPy_mod_exec)

static HPyDef *ModDefines[] = {
    &get_label_def,
    &tracker_build_def,
    &inspect_point_def,
    &destroy_count_def,
    &mod_exec_def,
    NULL
};

static HPyModuleDef Hpy09Module = {
    .name = "hpy09_p36",
    .doc = "Phase 36 HPy 0.9 extension",
    .size = 0,
    .defines = ModDefines
};

HPy_MODINIT(hpy09_p36, Hpy09Module)
"#;
    fs::write(&c_path, c_src).unwrap_or_else(|e| panic!("write hpy09_p36.c: {e}"));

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
        "failed to compile hpy09_p36.c:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let py_src = r#"
import hpy09_p36

print("label:", hpy09_p36.get_label())
print("tracker:", hpy09_p36.tracker_build(4))

p1 = hpy09_p36.Point(4, 2.5, "origin")
p2 = hpy09_p36.Point(6, 1.5, "target")
p3 = p1 + p2
print("pts:", repr(p1), repr(p3), p1.weighted(), p1 < p2, p1 == p1)
print("tag:", p1.tag)
p1.tag = {"k": 123}
print("tag2:", p1.tag)
p1.x = 12
print("mut:", p1.x, p1.weighted())
try:
    p1.factor = 9.0
except AttributeError:
    print("readonly_ok: True")
print("inspect:", hpy09_p36.inspect_point(p1))
print("inst:", isinstance(p1, hpy09_p36.Point))
del p2
del p3
print("dtor_ge_2:", hpy09_p36.destroy_count() >= 2)

with open("/proc/self/maps", "r") as fp:
    maps = fp.read()
print("has_libpython:", "libpython" in maps)
"#;

    let expected = "\
label: hpy09-global-ok
tracker: [10, 20, 30, 40]
pts: Point(x=4, factor=2.5) Point(x=10, factor=4.0) 10.0 True True
tag: origin
tag2: {'k': 123}
mut: 12 30.0
readonly_ok: True
inspect: (True, True, 12, 'Point(x=12, factor=2.5)')
inst: True
dtor_ge_2: True
has_libpython: False
";

    let cl_out = run_aot_backend(
        "p36_hpy09_cl",
        py_src,
        Some(&ext_dir),
        CodegenBackend::Cranelift,
    );
    assert_eq!(cl_out, expected, "Phase 36 Cranelift HPy 0.9 mismatch");
    let llvm_out = run_aot_backend(
        "p36_hpy09_llvm",
        py_src,
        Some(&ext_dir),
        CodegenBackend::Llvm,
    );
    assert_eq!(llvm_out, expected, "Phase 36 LLVM -O3 HPy 0.9 mismatch");
    let _ = fs::remove_dir_all(&ext_dir);
}
