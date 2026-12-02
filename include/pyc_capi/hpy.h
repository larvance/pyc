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

typedef struct {
    uint64_t _i;
} HPyField;

typedef struct {
    uint64_t _i;
} HPyGlobal;

typedef struct {
    size_t _i;
} HPyTracker;

#define HPy_NULL         ((HPy){0ULL})
#define HPyField_NULL    ((HPyField){0ULL})
#define HPyGlobal_NULL   ((HPyGlobal){0ULL})
static inline int HPy_IsNull(HPy h) { return h._i == 0ULL; }
static inline int HPyField_IsNull(HPyField f) { return f._i == 0ULL; }
static inline int HPyGlobal_IsNull(HPyGlobal g) { return g._i == 0ULL; }
static inline int HPyTracker_IsNull(HPyTracker t) { return t._i == 0; }

typedef struct _HPyContext_s HPyContext;

typedef enum {
    HPyFunc_VARARGS  = 1,
    HPyFunc_KEYWORDS = 2,
    HPyFunc_NOARGS   = 3,
    HPyFunc_O        = 4
} HPyFunc_Signature;

typedef enum {
    HPy_LT = 0,
    HPy_LE = 1,
    HPy_EQ = 2,
    HPy_NE = 3,
    HPy_GT = 4,
    HPy_GE = 5
} HPy_RichCmpOp;

typedef HPy (*HPyFunc_noargs)(HPyContext *ctx, HPy self);
typedef HPy (*HPyFunc_o)(HPyContext *ctx, HPy self, HPy arg);
typedef HPy (*HPyFunc_varargs)(HPyContext *ctx, HPy self, const HPy *args, size_t nargs);
typedef HPy (*HPyFunc_keywords)(HPyContext *ctx, HPy self, const HPy *args, size_t nargs, HPy kwnames);
typedef void (*HPyFunc_destroyfunc)(void *data);
typedef HPy (*HPyFunc_newfunc)(HPyContext *ctx, HPy cls, const HPy *args, ssize_t nargs, HPy kwnames);
typedef int (*HPyFunc_initproc)(HPyContext *ctx, HPy self, const HPy *args, ssize_t nargs, HPy kwnames);
typedef HPy (*HPyFunc_unaryfunc)(HPyContext *ctx, HPy self);
typedef HPy (*HPyFunc_binaryfunc)(HPyContext *ctx, HPy a, HPy b);
typedef HPy (*HPyFunc_richcmpfunc)(HPyContext *ctx, HPy a, HPy b, int op);
typedef ssize_t (*HPyFunc_hashfunc)(HPyContext *ctx, HPy self);
typedef ssize_t (*HPyFunc_lenfunc)(HPyContext *ctx, HPy self);
typedef HPy (*HPyFunc_ssizeargfunc)(HPyContext *ctx, HPy self, ssize_t idx);
typedef int (*HPyFunc_objobjargproc)(HPyContext *ctx, HPy self, HPy key, HPy val);
typedef HPy (*HPyFunc_getter)(HPyContext *ctx, HPy self, void *closure);
typedef int (*HPyFunc_setter)(HPyContext *ctx, HPy self, HPy value, void *closure);

typedef enum {
    HPyDef_Kind_Meth   = 1,
    HPyDef_Kind_Slot   = 2,
    HPyDef_Kind_Member = 3,
    HPyDef_Kind_GetSet = 4
} HPyDef_Kind;

typedef enum {
    HPy_mp_ass_subscript = 3,
    HPy_mp_length        = 4,
    HPy_mp_subscript     = 5,
    HPy_nb_add           = 7,
    HPy_nb_multiply      = 24,
    HPy_nb_negative      = 25,
    HPy_nb_subtract      = 31,
    HPy_sq_item          = 44,
    HPy_sq_length        = 45,
    HPy_tp_call          = 50,
    HPy_tp_hash          = 59,
    HPy_tp_init          = 60,
    HPy_tp_new           = 65,
    HPy_tp_repr          = 66,
    HPy_tp_richcompare   = 67,
    HPy_tp_str           = 70,
    HPy_tp_destroy       = 1000,
    HPy_mod_exec         = 2000
} HPySlot_Slot;

typedef enum {
    HPyMember_SHORT     = 0,
    HPyMember_INT       = 1,
    HPyMember_LONG      = 2,
    HPyMember_FLOAT     = 3,
    HPyMember_DOUBLE    = 4,
    HPyMember_STRING    = 5,
    HPyMember_OBJECT    = 6,
    HPyMember_CHAR      = 7,
    HPyMember_BYTE      = 8,
    HPyMember_UBYTE     = 9,
    HPyMember_USHORT    = 10,
    HPyMember_UINT      = 11,
    HPyMember_ULONG     = 12,
    HPyMember_BOOL      = 14,
    HPyMember_OBJECT_EX = 16,
    HPyMember_LONGLONG  = 17,
    HPyMember_ULONGLONG = 18,
    HPyMember_PYSSIZET  = 19
} HPyMember_FieldType;

typedef struct {
    const char *name;
    void *impl;
    HPyFunc_Signature signature;
    const char *doc;
} HPyMeth;

typedef struct {
    HPySlot_Slot slot;
    void *impl;
    void *cpy_trampoline;
} HPySlot;

typedef struct {
    const char *name;
    HPyMember_FieldType type;
    ssize_t offset;
    int readonly;
    const char *doc;
} HPyMember;

typedef struct {
    const char *name;
    void *getter_impl;
    void *setter_impl;
    const char *doc;
    void *closure;
} HPyGetSet;

typedef struct {
    HPyDef_Kind kind;
    union {
        HPyMeth meth;
        HPySlot slot;
        HPyMember member;
        HPyGetSet getset;
    };
} HPyDef;

typedef struct {
    const char *name;
    const char *doc;
    ssize_t size;
    HPyDef **defines;
} HPyModuleDef;

#define HPy_TPFLAGS_DEFAULT 0UL

typedef struct {
    const char *name;
    int basicsize;
    int itemsize;
    unsigned long flags;
    HPyDef **defines;
} HPyType_Spec;

typedef struct {
    int kind;
    HPy object;
} HPyType_SpecParam;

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

    /* Phase 36: HPy 0.9 slots */
    void (*ctx_Field_Store)(HPyContext *ctx, HPy target_obj, HPyField *pf, HPy h);
    HPy (*ctx_Field_Load)(HPyContext *ctx, HPy source_obj, HPyField source_field);
    void (*ctx_Global_Store)(HPyContext *ctx, HPyGlobal *global, HPy h);
    HPy (*ctx_Global_Load)(HPyContext *ctx, HPyGlobal global);
    HPyTracker (*ctx_Tracker_New)(HPyContext *ctx, ssize_t size);
    int (*ctx_Tracker_Add)(HPyContext *ctx, HPyTracker ht, HPy h);
    void (*ctx_Tracker_ForgetAll)(HPyContext *ctx, HPyTracker ht);
    void (*ctx_Tracker_Close)(HPyContext *ctx, HPyTracker ht);
    HPy (*ctx_Type_FromSpec)(HPyContext *ctx, HPyType_Spec *spec, HPyType_SpecParam *params);
    HPy (*ctx_New)(HPyContext *ctx, HPy h_type, void **data);
    void *(*ctx_AsStruct_Object)(HPyContext *ctx, HPy h);
    HPy (*ctx_GetAttr_s)(HPyContext *ctx, HPy obj, const char *name);
    int (*ctx_SetAttr_s)(HPyContext *ctx, HPy obj, const char *name, HPy val);
    int (*ctx_HasAttr_s)(HPyContext *ctx, HPy obj, const char *name);
    HPy (*ctx_Repr)(HPyContext *ctx, HPy obj);
    HPy (*ctx_Str)(HPyContext *ctx, HPy obj);
    int (*ctx_IsTrue)(HPyContext *ctx, HPy obj);
    int (*ctx_RichCompareBool)(HPyContext *ctx, HPy v, HPy w, int op);
    HPy (*ctx_Type)(HPyContext *ctx, HPy obj);
    int (*ctx_TypeCheck)(HPyContext *ctx, HPy obj, HPy tp);
    HPy (*ctx_Bool_FromBool)(HPyContext *ctx, int v);
};

/* Standard HPy 0.9 ergonomic macros */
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

#define HPyField_Store(ctx, tgt, pf, h)     ((ctx)->ctx_Field_Store((ctx), (tgt), (pf), (h)))
#define HPyField_Load(ctx, src, pf)         ((ctx)->ctx_Field_Load((ctx), (src), (pf)))
#define HPyGlobal_Store(ctx, g, h)          ((ctx)->ctx_Global_Store((ctx), (g), (h)))
#define HPyGlobal_Load(ctx, g)              ((ctx)->ctx_Global_Load((ctx), (g)))
#define HPyTracker_New(ctx, sz)             ((ctx)->ctx_Tracker_New((ctx), (sz)))
#define HPyTracker_Add(ctx, ht, h)          ((ctx)->ctx_Tracker_Add((ctx), (ht), (h)))
#define HPyTracker_ForgetAll(ctx, ht)       ((ctx)->ctx_Tracker_ForgetAll((ctx), (ht)))
#define HPyTracker_Close(ctx, ht)           ((ctx)->ctx_Tracker_Close((ctx), (ht)))
#define HPyType_FromSpec(ctx, sp, prm)      ((ctx)->ctx_Type_FromSpec((ctx), (sp), (prm)))
#define HPy_New(ctx, ty, data_ptr)          ((ctx)->ctx_New((ctx), (ty), (void **)(data_ptr)))
#define HPy_AsStruct_Object(ctx, h)         ((ctx)->ctx_AsStruct_Object((ctx), (h)))
#define HPy_GetAttr_s(ctx, o, n)            ((ctx)->ctx_GetAttr_s((ctx), (o), (n)))
#define HPy_SetAttr_s(ctx, o, n, v)         ((ctx)->ctx_SetAttr_s((ctx), (o), (n), (v)))
#define HPy_HasAttr_s(ctx, o, n)            ((ctx)->ctx_HasAttr_s((ctx), (o), (n)))
#define HPy_Repr(ctx, o)                    ((ctx)->ctx_Repr((ctx), (o)))
#define HPy_Str(ctx, o)                     ((ctx)->ctx_Str((ctx), (o)))
#define HPy_IsTrue(ctx, o)                  ((ctx)->ctx_IsTrue((ctx), (o)))
#define HPy_RichCompareBool(ctx, a, b, op)  ((ctx)->ctx_RichCompareBool((ctx), (a), (b), (op)))
#define HPy_Type(ctx, o)                    ((ctx)->ctx_Type((ctx), (o)))
#define HPy_TypeCheck(ctx, o, tp)           ((ctx)->ctx_TypeCheck((ctx), (o), (tp)))
#define HPyBool_FromBool(ctx, v)            ((ctx)->ctx_Bool_FromBool((ctx), (v)))

#define HPyType_HELPERS(STRUCT_TYPE) \
    static inline STRUCT_TYPE *STRUCT_TYPE##_AsStruct(HPyContext *ctx, HPy h) { \
        return (STRUCT_TYPE *)HPy_AsStruct_Object(ctx, h); \
    }

#define HPyDef_METH(cname, pyname, implfn, sig) \
    static HPyDef cname = {                     \
        .kind = HPyDef_Kind_Meth,               \
        .meth = { pyname, (void *)(implfn), sig, NULL } \
    };

#define HPyDef_SLOT(cname, implfn, slotid)      \
    static HPyDef cname = {                     \
        .kind = HPyDef_Kind_Slot,               \
        .slot = { slotid, (void *)(implfn), NULL } \
    };

#define HPyDef_MEMBER(cname, pyname, mtype, moffset, is_ro) \
    static HPyDef cname = {                                 \
        .kind = HPyDef_Kind_Member,                         \
        .member = { pyname, mtype, moffset, is_ro, NULL }   \
    };

#define HPyDef_GETSET(cname, pyname, gfn, sfn, clos)        \
    static HPyDef cname = {                                 \
        .kind = HPyDef_Kind_GetSet,                         \
        .getset = { pyname, (void *)(gfn), (void *)(sfn), NULL, (void *)(clos) } \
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
