/*
 * pyc Clean-Room Native HPy Header (Phase 11 — Zero libpython dependency).
 *
 * `HPy` handles carry 64-bit NaN-boxed `PyVal` bits directly, allowing
 * inline integers, floats, booleans, and None to cross the C/Rust boundary
 * with zero heap allocations.
 */
#ifndef PYC_CAPI_HPY_H
#define PYC_CAPI_HPY_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t _i;
} HPy;

#define HPy_NULL ((HPy){0ULL})
static inline int HPy_IsNull(HPy h) { return h._i == 0ULL; }

typedef struct _HPyContext_s HPyContext;

typedef enum {
    HPyFunc_VARARGS  = 1,
    HPyFunc_KEYWORDS = 2,
    HPyFunc_NOARGS   = 3,
    HPyFunc_O        = 4
} HPyFunc_Signature;

typedef HPy (*HPyFunc_noargs)(HPyContext *ctx, HPy self);
typedef HPy (*HPyFunc_o)(HPyContext *ctx, HPy self, HPy arg);
typedef HPy (*HPyFunc_varargs)(HPyContext *ctx, HPy self, const HPy *args, size_t nargs);
typedef HPy (*HPyFunc_keywords)(HPyContext *ctx, HPy self, const HPy *args, size_t nargs, HPy kwnames);

typedef enum {
    HPyDef_Kind_Meth = 1
} HPyDef_Kind;

typedef struct {
    const char *name;
    void *impl;
    HPyFunc_Signature signature;
    const char *doc;
} HPyMeth;

typedef struct {
    HPyDef_Kind kind;
    union {
        HPyMeth meth;
    };
} HPyDef;

typedef struct {
    const char *name;
    const char *doc;
    ssize_t size;
    HPyDef **defines;
} HPyModuleDef;

struct _HPyContext_s {
    int abi_version;
    HPy h_None;
    HPy h_True;
    HPy h_False;
    HPy h_ValueError;
    HPy h_TypeError;
    HPy h_RuntimeError;
    HPy h_ZeroDivisionError;
    HPy h_IndexError;
    HPy h_KeyError;

    HPy (*ctx_Dup)(HPyContext *ctx, HPy h);
    void (*ctx_Close)(HPyContext *ctx, HPy h);

    HPy (*ctx_Module_Create)(HPyContext *ctx, HPyModuleDef *def);

    HPy (*ctx_Long_FromLongLong)(HPyContext *ctx, long long v);
    long long (*ctx_Long_AsLongLong)(HPyContext *ctx, HPy h);
    HPy (*ctx_Float_FromDouble)(HPyContext *ctx, double v);
    double (*ctx_Float_AsDouble)(HPyContext *ctx, HPy h);

    HPy (*ctx_Unicode_FromString)(HPyContext *ctx, const char *utf8);
    const char *(*ctx_Unicode_AsUTF8AndSize)(HPyContext *ctx, HPy h, ssize_t *size);
    HPy (*ctx_Bytes_FromStringAndSize)(HPyContext *ctx, const char *v, ssize_t len);
    const char *(*ctx_Bytes_AsString)(HPyContext *ctx, HPy h);
    ssize_t (*ctx_Bytes_Size)(HPyContext *ctx, HPy h);

    HPy (*ctx_List_New)(HPyContext *ctx, ssize_t len);
    int (*ctx_List_Append)(HPyContext *ctx, HPy list, HPy item);
    HPy (*ctx_Tuple_FromArray)(HPyContext *ctx, const HPy *items, ssize_t n);
    HPy (*ctx_Dict_New)(HPyContext *ctx);

    ssize_t (*ctx_Length)(HPyContext *ctx, HPy h);
    HPy (*ctx_GetItem)(HPyContext *ctx, HPy obj, HPy key);
    HPy (*ctx_GetItem_i)(HPyContext *ctx, HPy obj, ssize_t idx);
    int (*ctx_SetItem)(HPyContext *ctx, HPy obj, HPy key, HPy val);
    int (*ctx_SetItem_s)(HPyContext *ctx, HPy obj, const char *key, HPy val);

    HPy (*ctx_Add)(HPyContext *ctx, HPy a, HPy b);
    HPy (*ctx_Subtract)(HPyContext *ctx, HPy a, HPy b);
    HPy (*ctx_Multiply)(HPyContext *ctx, HPy a, HPy b);
    HPy (*ctx_CallTupleDict)(HPyContext *ctx, HPy callable, HPy args, HPy kw);

    void (*ctx_Err_SetString)(HPyContext *ctx, HPy exc_type, const char *msg);
    int (*ctx_Err_Occurred)(HPyContext *ctx);
    void (*ctx_Err_Clear)(HPyContext *ctx);
};

/* Standard HPy ergonomic macros */
#define HPy_Dup(ctx, h)                     ((ctx)->ctx_Dup((ctx), (h)))
#define HPy_Close(ctx, h)                   ((ctx)->ctx_Close((ctx), (h)))
#define HPyModule_Create(ctx, def)          ((ctx)->ctx_Module_Create((ctx), (def)))
#define HPyLong_FromLongLong(ctx, v)        ((ctx)->ctx_Long_FromLongLong((ctx), (v)))
#define HPyLong_AsLongLong(ctx, h)          ((ctx)->ctx_Long_AsLongLong((ctx), (h)))
#define HPyFloat_FromDouble(ctx, v)         ((ctx)->ctx_Float_FromDouble((ctx), (v)))
#define HPyFloat_AsDouble(ctx, h)           ((ctx)->ctx_Float_AsDouble((ctx), (h)))
#define HPyUnicode_FromString(ctx, s)       ((ctx)->ctx_Unicode_FromString((ctx), (s)))
#define HPyUnicode_AsUTF8AndSize(ctx, h, n) ((ctx)->ctx_Unicode_AsUTF8AndSize((ctx), (h), (n)))
#define HPyBytes_FromStringAndSize(ctx,b,n) ((ctx)->ctx_Bytes_FromStringAndSize((ctx), (b), (n)))
#define HPyBytes_AsString(ctx, h)           ((ctx)->ctx_Bytes_AsString((ctx), (h)))
#define HPyBytes_Size(ctx, h)               ((ctx)->ctx_Bytes_Size((ctx), (h)))
#define HPyList_New(ctx, n)                 ((ctx)->ctx_List_New((ctx), (n)))
#define HPyList_Append(ctx, l, x)           ((ctx)->ctx_List_Append((ctx), (l), (x)))
#define HPyTuple_FromArray(ctx, xs, n)      ((ctx)->ctx_Tuple_FromArray((ctx), (xs), (n)))
#define HPyDict_New(ctx)                    ((ctx)->ctx_Dict_New((ctx)))
#define HPy_Length(ctx, h)                  ((ctx)->ctx_Length((ctx), (h)))
#define HPy_GetItem(ctx, o, k)              ((ctx)->ctx_GetItem((ctx), (o), (k)))
#define HPy_GetItem_i(ctx, o, i)            ((ctx)->ctx_GetItem_i((ctx), (o), (i)))
#define HPy_SetItem(ctx, o, k, v)           ((ctx)->ctx_SetItem((ctx), (o), (k), (v)))
#define HPy_SetItem_s(ctx, o, k, v)         ((ctx)->ctx_SetItem_s((ctx), (o), (k), (v)))
#define HPy_Add(ctx, a, b)                  ((ctx)->ctx_Add((ctx), (a), (b)))
#define HPy_Subtract(ctx, a, b)             ((ctx)->ctx_Subtract((ctx), (a), (b)))
#define HPy_Multiply(ctx, a, b)             ((ctx)->ctx_Multiply((ctx), (a), (b)))
#define HPy_CallTupleDict(ctx, f, a, k)     ((ctx)->ctx_CallTupleDict((ctx), (f), (a), (k)))
#define HPyErr_SetString(ctx, t, m)         ((ctx)->ctx_Err_SetString((ctx), (t), (m)))
#define HPyErr_Occurred(ctx)                ((ctx)->ctx_Err_Occurred((ctx)))
#define HPyErr_Clear(ctx)                   ((ctx)->ctx_Err_Clear((ctx)))

#define HPyDef_METH(cname, pyname, implfn, sig) \
    static HPyDef cname = {                     \
        HPyDef_Kind_Meth,                       \
        { { pyname, (void *)(implfn), sig, NULL } } \
    };

#define HPy_MODINIT(modname, moddef)                           \
    __attribute__((visibility("default")))                     \
    HPy HPyInit_##modname(HPyContext *ctx) {                   \
        return HPyModule_Create(ctx, &(moddef));               \
    }

#ifdef __cplusplus
}
#endif

#endif /* PYC_CAPI_HPY_H */
