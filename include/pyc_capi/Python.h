/*
 * pyc Clean-Room Stable ABI (`abi3`) + Pinned-Header Core C-API (Phase 11).
 *
 * Allows standard CPython C/C++ extensions (including `abi3` modules,
 * custom `PyTypeObject` types with `tp_as_number`/`tp_as_sequence`/`tp_as_mapping`/
 * `tp_as_buffer`, `PyArg_ParseTupleAndKeywords`, `Py_BuildValue`, and `PyModule_Create2`)
 * to compile and run natively on `pyc-rt` with ZERO `libpython` dependency!
 */
#ifndef PYC_CAPI_PYTHON_H
#define PYC_CAPI_PYTHON_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PY_MAJOR_VERSION 3
#define PY_MINOR_VERSION 14
#define PY_MICRO_VERSION 0
#define PY_VERSION_HEX   0x030E00F0

typedef ssize_t Py_ssize_t;

struct _typeobject;

typedef struct _object {
    Py_ssize_t ob_refcnt;
    struct _typeobject *ob_type;
} PyObject;

typedef struct {
    PyObject ob_base;
    Py_ssize_t ob_size;
} PyVarObject;

#define PyObject_HEAD            PyObject ob_base;
#define PyObject_VAR_HEAD        PyVarObject ob_base;
#define PyObject_HEAD_INIT(type) { 1, (type) },
#define PyVarObject_HEAD_INIT(type, size) { { 1, (type) }, (size) },
#define Py_TYPE(ob)              (((PyObject *)(ob))->ob_type)
#define Py_REFCNT(ob)            (((PyObject *)(ob))->ob_refcnt)

typedef struct Py_buffer {
    void *buf;
    PyObject *obj;
    Py_ssize_t len;
    Py_ssize_t itemsize;
    int readonly;
    int ndim;
    char *format;
    Py_ssize_t *shape;
    Py_ssize_t *strides;
    Py_ssize_t *suboffsets;
    void *internal;
} Py_buffer;

#define PyBUF_SIMPLE       0x0000
#define PyBUF_WRITABLE     0x0001
#define PyBUF_FORMAT       0x0004
#define PyBUF_ND           0x0008
#define PyBUF_STRIDES      (0x0010 | PyBUF_ND)
#define PyBUF_FULL_RO      (PyBUF_STRIDES | PyBUF_FORMAT)
#define PyBUF_FULL         (PyBUF_FULL_RO | PyBUF_WRITABLE)

typedef PyObject *(*PyCFunction)(PyObject *, PyObject *);
typedef PyObject *(*PyCFunctionWithKeywords)(PyObject *, PyObject *, PyObject *);

#define METH_VARARGS  0x0001
#define METH_KEYWORDS 0x0002
#define METH_NOARGS   0x0004
#define METH_O        0x0008

typedef struct PyMethodDef {
    const char *ml_name;
    PyCFunction ml_meth;
    int ml_flags;
    const char *ml_doc;
} PyMethodDef;

typedef PyObject *(*unaryfunc)(PyObject *);
typedef PyObject *(*binaryfunc)(PyObject *, PyObject *);
typedef Py_ssize_t (*lenfunc)(PyObject *);
typedef PyObject *(*ssizeargfunc)(PyObject *, Py_ssize_t);
typedef int (*objobjargproc)(PyObject *, PyObject *, PyObject *);
typedef int (*getbufferproc)(PyObject *, Py_buffer *, int);
typedef void (*releasebufferproc)(PyObject *, Py_buffer *);
typedef void (*destructor)(PyObject *);
typedef PyObject *(*reprfunc)(PyObject *);
typedef PyObject *(*newfunc)(struct _typeobject *, PyObject *, PyObject *);
typedef int (*initproc)(PyObject *, PyObject *, PyObject *);
typedef PyObject *(*allocfunc)(struct _typeobject *, Py_ssize_t);
typedef void (*freefunc)(void *);

typedef struct {
    binaryfunc nb_add;
    binaryfunc nb_subtract;
    binaryfunc nb_multiply;
    binaryfunc nb_remainder;
    unaryfunc nb_negative;
    unaryfunc nb_positive;
    binaryfunc nb_true_divide;
    binaryfunc nb_floor_divide;
} PyNumberMethods;

typedef struct {
    lenfunc sq_length;
    ssizeargfunc sq_item;
} PySequenceMethods;

typedef struct {
    lenfunc mp_length;
    binaryfunc mp_subscript;
    objobjargproc mp_ass_subscript;
} PyMappingMethods;

typedef struct {
    getbufferproc bf_getbuffer;
    releasebufferproc bf_releasebuffer;
} PyBufferProcs;

#define Py_TPFLAGS_DEFAULT 0UL

typedef struct _typeobject {
    PyVarObject ob_base;
    const char *tp_name;
    Py_ssize_t tp_basicsize;
    Py_ssize_t tp_itemsize;
    destructor tp_dealloc;
    reprfunc tp_repr;
    PyNumberMethods *tp_as_number;
    PySequenceMethods *tp_as_sequence;
    PyMappingMethods *tp_as_mapping;
    reprfunc tp_str;
    PyBufferProcs *tp_as_buffer;
    unsigned long tp_flags;
    const char *tp_doc;
    PyMethodDef *tp_methods;
    initproc tp_init;
    allocfunc tp_alloc;
    newfunc tp_new;
    freefunc tp_free;
} PyTypeObject;

typedef struct PyModuleDef_Base {
    PyObject ob_base;
    PyObject *(*m_init)(void);
    Py_ssize_t m_index;
    PyObject *m_copy;
} PyModuleDef_Base;

#define PyModuleDef_HEAD_INIT { { 1, NULL }, NULL, 0, NULL }

typedef struct PyModuleDef {
    PyModuleDef_Base m_base;
    const char *m_name;
    const char *m_doc;
    Py_ssize_t m_size;
    PyMethodDef *m_methods;
} PyModuleDef;

/* Native ABI exports from `libpyc_runtime.so` (`crates/pyc-capi`) */
extern PyObject *pyc_Py_None(void);
extern PyObject *pyc_Py_True(void);
extern PyObject *pyc_Py_False(void);
extern PyObject *pyc_PyExc_Exception(void);
extern PyObject *pyc_PyExc_ValueError(void);
extern PyObject *pyc_PyExc_TypeError(void);
extern PyObject *pyc_PyExc_RuntimeError(void);
extern PyObject *pyc_PyExc_ZeroDivisionError(void);
extern PyObject *pyc_PyExc_IndexError(void);
extern PyObject *pyc_PyExc_KeyError(void);

extern void pyc_Py_IncRef(PyObject *o);
extern void pyc_Py_DecRef(PyObject *o);

extern PyObject *pyc_PyModule_Create2(PyModuleDef *def, int apiver);
extern int pyc_PyModule_AddObject(PyObject *m, const char *name, PyObject *val);
extern int pyc_PyModule_AddIntConstant(PyObject *m, const char *name, long val);
extern int pyc_PyModule_AddStringConstant(PyObject *m, const char *name, const char *val);

extern int pyc_PyType_Ready(PyTypeObject *ty);
extern PyObject *pyc_PyType_GenericAlloc(PyTypeObject *ty, Py_ssize_t nitems);
extern void pyc_PyObject_Free(void *p);

extern PyObject *pyc_PyLong_FromLong(long v);
extern PyObject *pyc_PyLong_FromLongLong(long long v);
extern long pyc_PyLong_AsLong(PyObject *o);
extern long long pyc_PyLong_AsLongLong(PyObject *o);

extern PyObject *pyc_PyFloat_FromDouble(double v);
extern double pyc_PyFloat_AsDouble(PyObject *o);

extern PyObject *pyc_PyBool_FromLong(long v);

extern PyObject *pyc_PyUnicode_FromString(const char *s);
extern PyObject *pyc_PyUnicode_FromStringAndSize(const char *s, Py_ssize_t len);
extern const char *pyc_PyUnicode_AsUTF8(PyObject *o);
extern const char *pyc_PyUnicode_AsUTF8AndSize(PyObject *o, Py_ssize_t *size);

extern PyObject *pyc_PyBytes_FromStringAndSize(const char *s, Py_ssize_t len);
extern int pyc_PyBytes_AsStringAndSize(PyObject *o, char **buf, Py_ssize_t *len);

extern PyObject *pyc_PyList_New(Py_ssize_t len);
extern Py_ssize_t pyc_PyList_Size(PyObject *lst);
extern PyObject *pyc_PyList_GetItem(PyObject *lst, Py_ssize_t idx);
extern int pyc_PyList_SetItem(PyObject *lst, Py_ssize_t idx, PyObject *item);
extern int pyc_PyList_Append(PyObject *lst, PyObject *item);

extern PyObject *pyc_PyTuple_New(Py_ssize_t len);
extern Py_ssize_t pyc_PyTuple_Size(PyObject *tup);
extern PyObject *pyc_PyTuple_GetItem(PyObject *tup, Py_ssize_t idx);
extern int pyc_PyTuple_SetItem(PyObject *tup, Py_ssize_t idx, PyObject *item);

extern PyObject *pyc_PyDict_New(void);
extern int pyc_PyDict_SetItemString(PyObject *d, const char *key, PyObject *val);
extern PyObject *pyc_PyDict_GetItemString(PyObject *d, const char *key);
extern Py_ssize_t pyc_PyDict_Size(PyObject *d);

extern PyObject *pyc_PyObject_Call(PyObject *callable, PyObject *args, PyObject *kw);
extern PyObject *pyc_PyObject_GetAttrString(PyObject *o, const char *name);
extern int pyc_PyObject_SetAttrString(PyObject *o, const char *name, PyObject *val);
extern PyObject *pyc_PyObject_Str(PyObject *o);
extern PyObject *pyc_PyObject_Repr(PyObject *o);
extern Py_ssize_t pyc_PyObject_Length(PyObject *o);

extern int pyc_PyBuffer_FillInfo(Py_buffer *view, PyObject *exporter, void *buf,
                                 Py_ssize_t len, int readonly, int flags);
extern int pyc_PyObject_GetBuffer(PyObject *exporter, Py_buffer *view, int flags);
extern void pyc_PyBuffer_Release(Py_buffer *view);

extern void pyc_PyErr_SetString(PyObject *exc_type, const char *msg);
extern PyObject *pyc_PyErr_Occurred(void);
extern void pyc_PyErr_Clear(void);

/* Standard CPython macro mappings -> zero-collision `pyc_Py*` symbols */
#define Py_None                  (pyc_Py_None())
#define Py_True                  (pyc_Py_True())
#define Py_False                 (pyc_Py_False())
#define PyExc_Exception          (pyc_PyExc_Exception())
#define PyExc_ValueError         (pyc_PyExc_ValueError())
#define PyExc_TypeError          (pyc_PyExc_TypeError())
#define PyExc_RuntimeError       (pyc_PyExc_RuntimeError())
#define PyExc_ZeroDivisionError  (pyc_PyExc_ZeroDivisionError())
#define PyExc_IndexError         (pyc_PyExc_IndexError())
#define PyExc_KeyError           (pyc_PyExc_KeyError())

#define Py_INCREF(o)             pyc_Py_IncRef((PyObject *)(o))
#define Py_DECREF(o)             pyc_Py_DecRef((PyObject *)(o))
#define Py_XINCREF(o)            do { if ((o) != NULL) pyc_Py_IncRef((PyObject *)(o)); } while (0)
#define Py_XDECREF(o)            do { if ((o) != NULL) pyc_Py_DecRef((PyObject *)(o)); } while (0)
#define Py_RETURN_NONE           do { PyObject *_r = Py_None; Py_INCREF(_r); return _r; } while (0)
#define Py_RETURN_TRUE           do { PyObject *_r = Py_True; Py_INCREF(_r); return _r; } while (0)
#define Py_RETURN_FALSE          do { PyObject *_r = Py_False; Py_INCREF(_r); return _r; } while (0)

#define PYTHON_API_VERSION 1013
#define PyModule_Create2          pyc_PyModule_Create2
#define PyModule_Create(def)      pyc_PyModule_Create2((def), PYTHON_API_VERSION)
#define PyModule_AddObject        pyc_PyModule_AddObject
#define PyModule_AddIntConstant   pyc_PyModule_AddIntConstant
#define PyModule_AddStringConstant pyc_PyModule_AddStringConstant

#define PyType_Ready              pyc_PyType_Ready
#define PyType_GenericAlloc       pyc_PyType_GenericAlloc
#define PyObject_Free             pyc_PyObject_Free

#define PyLong_FromLong           pyc_PyLong_FromLong
#define PyLong_FromLongLong       pyc_PyLong_FromLongLong
#define PyLong_AsLong             pyc_PyLong_AsLong
#define PyLong_AsLongLong         pyc_PyLong_AsLongLong
#define PyFloat_FromDouble        pyc_PyFloat_FromDouble
#define PyFloat_AsDouble          pyc_PyFloat_AsDouble
#define PyBool_FromLong           pyc_PyBool_FromLong
#define PyUnicode_FromString      pyc_PyUnicode_FromString
#define PyUnicode_FromStringAndSize pyc_PyUnicode_FromStringAndSize
#define PyUnicode_AsUTF8          pyc_PyUnicode_AsUTF8
#define PyUnicode_AsUTF8AndSize   pyc_PyUnicode_AsUTF8AndSize
#define PyBytes_FromStringAndSize pyc_PyBytes_FromStringAndSize
#define PyBytes_AsStringAndSize   pyc_PyBytes_AsStringAndSize
#define PyList_New                pyc_PyList_New
#define PyList_Size               pyc_PyList_Size
#define PyList_GetItem            pyc_PyList_GetItem
#define PyList_SetItem            pyc_PyList_SetItem
#define PyList_Append             pyc_PyList_Append
#define PyTuple_New               pyc_PyTuple_New
#define PyTuple_Size              pyc_PyTuple_Size
#define PyTuple_GetItem           pyc_PyTuple_GetItem
#define PyTuple_SetItem           pyc_PyTuple_SetItem
#define PyDict_New                pyc_PyDict_New
#define PyDict_SetItemString      pyc_PyDict_SetItemString
#define PyDict_GetItemString      pyc_PyDict_GetItemString
#define PyDict_Size               pyc_PyDict_Size
#define PyObject_Call             pyc_PyObject_Call
#define PyObject_GetAttrString    pyc_PyObject_GetAttrString
#define PyObject_SetAttrString    pyc_PyObject_SetAttrString
#define PyObject_Str              pyc_PyObject_Str
#define PyObject_Repr             pyc_PyObject_Repr
#define PyObject_Length           pyc_PyObject_Length
#define PyBuffer_FillInfo         pyc_PyBuffer_FillInfo
#define PyObject_GetBuffer        pyc_PyObject_GetBuffer
#define PyBuffer_Release          pyc_PyBuffer_Release
#define PyErr_SetString           pyc_PyErr_SetString
#define PyErr_Occurred            pyc_PyErr_Occurred
#define PyErr_Clear               pyc_PyErr_Clear

/* Standard C variadic helpers implemented inline in C99/C++17 */
static inline PyObject *PyTuple_Pack(Py_ssize_t n, ...) {
    PyObject *t = PyTuple_New(n);
    if (!t) return NULL;
    va_list ap;
    va_start(ap, n);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *o = va_arg(ap, PyObject *);
        Py_INCREF(o);
        PyTuple_SetItem(t, i, o);
    }
    va_end(ap);
    return t;
}

static inline int _pyc_parse_one(char fmt, PyObject *arg, va_list *ap) {
    switch (fmt) {
        case 'i': {
            int *out = va_arg(*ap, int *);
            long long v = PyLong_AsLongLong(arg);
            if (PyErr_Occurred()) return 0;
            *out = (int)v;
            return 1;
        }
        case 'l': {
            long *out = va_arg(*ap, long *);
            long v = PyLong_AsLong(arg);
            if (PyErr_Occurred()) return 0;
            *out = v;
            return 1;
        }
        case 'L':
        case 'n': {
            long long *out = va_arg(*ap, long long *);
            long long v = PyLong_AsLongLong(arg);
            if (PyErr_Occurred()) return 0;
            *out = v;
            return 1;
        }
        case 'd': {
            double *out = va_arg(*ap, double *);
            double v = PyFloat_AsDouble(arg);
            if (PyErr_Occurred()) return 0;
            *out = v;
            return 1;
        }
        case 'f': {
            float *out = va_arg(*ap, float *);
            double v = PyFloat_AsDouble(arg);
            if (PyErr_Occurred()) return 0;
            *out = (float)v;
            return 1;
        }
        case 's': {
            const char **out = va_arg(*ap, const char **);
            const char *s = PyUnicode_AsUTF8(arg);
            if (!s) return 0;
            *out = s;
            return 1;
        }
        case 'p': {
            int *out = va_arg(*ap, int *);
            long long v = PyLong_AsLongLong(arg);
            if (PyErr_Occurred()) { PyErr_Clear(); *out = 1; return 1; }
            *out = v != 0 ? 1 : 0;
            return 1;
        }
        case 'O': {
            PyObject **out = va_arg(*ap, PyObject **);
            *out = arg;
            return 1;
        }
        default:
            PyErr_SetString(PyExc_RuntimeError, "unsupported format code");
            return 0;
    }
}

static inline int _pyc_skip_va(char fmt, va_list *ap) {
    switch (fmt) {
        case 'i': case 'p': (void)va_arg(*ap, int *); return 1;
        case 'l': (void)va_arg(*ap, long *); return 1;
        case 'L': case 'n': (void)va_arg(*ap, long long *); return 1;
        case 'd': (void)va_arg(*ap, double *); return 1;
        case 'f': (void)va_arg(*ap, float *); return 1;
        case 's': (void)va_arg(*ap, const char **); return 1;
        case 'O': (void)va_arg(*ap, PyObject **); return 1;
        default: return 0;
    }
}

static inline int PyArg_ParseTupleAndKeywords(PyObject *args, PyObject *kw,
                                              const char *format, char *kwlist[], ...) {
    Py_ssize_t npos = args ? PyTuple_Size(args) : 0;
    int optional = 0;
    Py_ssize_t idx = 0;
    va_list ap;
    va_start(ap, kwlist);

    for (const char *p = format; *p != '\0'; p++) {
        if (*p == '|') { optional = 1; continue; }
        if (*p == ':' || *p == ';') break;
        PyObject *val = NULL;
        if (idx < npos) {
            val = PyTuple_GetItem(args, idx);
        } else if (kw && kwlist && kwlist[idx] != NULL) {
            val = PyDict_GetItemString(kw, kwlist[idx]);
        }
        if (val == NULL) {
            if (!optional) {
                PyErr_SetString(PyExc_TypeError, "missing required argument");
                va_end(ap);
                return 0;
            }
            _pyc_skip_va(*p, &ap);
        } else {
            if (!_pyc_parse_one(*p, val, &ap)) {
                va_end(ap);
                return 0;
            }
        }
        idx++;
    }
    va_end(ap);
    return 1;
}

static inline int PyArg_ParseTuple(PyObject *args, const char *format, ...) {
    Py_ssize_t npos = args ? PyTuple_Size(args) : 0;
    int optional = 0;
    Py_ssize_t idx = 0;
    va_list ap;
    va_start(ap, format);

    for (const char *p = format; *p != '\0'; p++) {
        if (*p == '|') { optional = 1; continue; }
        if (*p == ':' || *p == ';') break;
        if (idx >= npos) {
            if (!optional) {
                PyErr_SetString(PyExc_TypeError, "missing required argument");
                va_end(ap);
                return 0;
            }
            _pyc_skip_va(*p, &ap);
        } else {
            PyObject *val = PyTuple_GetItem(args, idx);
            if (!_pyc_parse_one(*p, val, &ap)) {
                va_end(ap);
                return 0;
            }
        }
        idx++;
    }
    va_end(ap);
    return 1;
}

static inline PyObject *_pyc_build_one(const char **fp, va_list *ap);

static inline PyObject *_pyc_build_seq(const char **fp, va_list *ap, char end_ch, int is_list) {
    PyObject *items[64];
    Py_ssize_t count = 0;
    while (**fp != '\0' && **fp != end_ch) {
        if (**fp == ',' || **fp == ' ') { (*fp)++; continue; }
        PyObject *it = _pyc_build_one(fp, ap);
        if (!it) return NULL;
        if (count < 64) items[count++] = it;
    }
    if (**fp == end_ch) (*fp)++;
    if (is_list) {
        PyObject *lst = PyList_New(count);
        for (Py_ssize_t i = 0; i < count; i++) PyList_SetItem(lst, i, items[i]);
        return lst;
    } else {
        PyObject *tup = PyTuple_New(count);
        for (Py_ssize_t i = 0; i < count; i++) PyTuple_SetItem(tup, i, items[i]);
        return tup;
    }
}

static inline PyObject *_pyc_build_one(const char **fp, va_list *ap) {
    char c = **fp;
    if (!c) return NULL;
    (*fp)++;
    switch (c) {
        case 'i': return PyLong_FromLongLong((long long)va_arg(*ap, int));
        case 'l': return PyLong_FromLong(va_arg(*ap, long));
        case 'L':
        case 'n': return PyLong_FromLongLong(va_arg(*ap, long long));
        case 'd':
        case 'f': return PyFloat_FromDouble(va_arg(*ap, double));
        case 's': {
            const char *s = va_arg(*ap, const char *);
            if (!s) { PyObject *n = Py_None; Py_INCREF(n); return n; }
            return PyUnicode_FromString(s);
        }
        case 'O': {
            PyObject *o = va_arg(*ap, PyObject *);
            if (!o) { PyObject *n = Py_None; Py_INCREF(n); return n; }
            Py_INCREF(o);
            return o;
        }
        case 'N': return va_arg(*ap, PyObject *);
        case '(': return _pyc_build_seq(fp, ap, ')', 0);
        case '[': return _pyc_build_seq(fp, ap, ']', 1);
        default: {
            PyObject *n = Py_None;
            Py_INCREF(n);
            return n;
        }
    }
}

static inline PyObject *Py_BuildValue(const char *format, ...) {
    if (!format || format[0] == '\0') {
        PyObject *n = Py_None;
        Py_INCREF(n);
        return n;
    }
    va_list ap;
    va_start(ap, format);
    const char *p = format;
    PyObject *first = _pyc_build_one(&p, &ap);
    if (*p == '\0') {
        va_end(ap);
        return first;
    }
    PyObject *items[64];
    Py_ssize_t count = 0;
    items[count++] = first;
    while (*p != '\0') {
        if (*p == ',' || *p == ' ') { p++; continue; }
        PyObject *next = _pyc_build_one(&p, &ap);
        if (!next) { va_end(ap); return NULL; }
        if (count < 64) items[count++] = next;
    }
    va_end(ap);
    PyObject *tup = PyTuple_New(count);
    for (Py_ssize_t i = 0; i < count; i++) PyTuple_SetItem(tup, i, items[i]);
    return tup;
}

/* Automatic native ABI marker so pyc loads this module directly with ZERO libpython! */
#ifdef __cplusplus
#define _PYC_EXTERN_C extern "C"
#else
#define _PYC_EXTERN_C
#endif

#define PyMODINIT_FUNC                                                 \
    _PYC_EXTERN_C __attribute__((visibility("default")))               \
    int pyc_capi_native_abi_version(void) { return 1; }                \
    _PYC_EXTERN_C __attribute__((visibility("default"))) PyObject *

#ifdef __cplusplus
}
#endif

#endif /* PYC_CAPI_PYTHON_H */
