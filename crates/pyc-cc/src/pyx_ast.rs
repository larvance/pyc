//! Phase 38 — Cython (`.pyx` / `.pxd`) Abstract Syntax Tree (`pyc-cc` 2.0).
//!
//! Represents full Cython declarations (`.pxd` + `.pyx`) so the hybrid backend can route
//! typed scalars, `cdef class`, 1D/2D typed memoryviews, `for ... from`, and `prange`
//! directly to native `pyc-ir` (`pyx_lower.rs`), while routing C structs, unions, enums,
//! typedefs, raw pointers, fixed C arrays, `sizeof`, and `cdef extern from` to clean-room
//! C99 + `__pyc_native__` shims (`pyx_c_shim.rs`).

use std::collections::{BTreeMap, BTreeSet};

/// A parsed Cython / C type annotation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PyxType {
    Void,
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    SizeT,
    PySsizeT,
    Object,
    /// Named C typedef, struct, union, enum, or `cdef class`.
    Named(String),
    /// Raw C pointer (`T*`, `const T*`).
    Pointer {
        inner: Box<PyxType>,
        is_const: bool,
    },
    /// Fixed-size C array (`double[64]`).
    FixedArray {
        elem: Box<PyxType>,
        len: usize,
    },
    /// Typed memoryview (`double[:]`, `double[:, :]`, `const float[::1]`).
    MemoryView {
        elem: Box<PyxType>,
        ndim: usize,
        c_contig: bool,
        is_const: bool,
    },
}

impl PyxType {
    /// Returns true if this type requires the C99 shim path (pointers, fixed arrays, or C structs/unions).
    pub fn requires_c_shim(
        &self,
        structs: &BTreeSet<String>,
        typedefs: &BTreeMap<String, PyxType>,
    ) -> bool {
        match self {
            PyxType::Pointer { .. } | PyxType::FixedArray { .. } => true,
            PyxType::Named(n) => {
                if structs.contains(n) {
                    return true;
                }
                if let Some(under) = typedefs.get(n) {
                    return under.requires_c_shim(structs, typedefs);
                }
                false
            }
            PyxType::MemoryView { elem, .. } => elem.requires_c_shim(structs, typedefs),
            _ => false,
        }
    }

    /// Resolves through any `ctypedef` chain.
    pub fn resolve<'a>(&'a self, typedefs: &'a BTreeMap<String, PyxType>) -> &'a PyxType {
        let mut cur = self;
        let mut depth = 0usize;
        while let PyxType::Named(n) = cur {
            if depth > 16 {
                break;
            }
            match typedefs.get(n) {
                Some(next) => {
                    cur = next;
                    depth += 1;
                }
                None => break,
            }
        }
        cur
    }

    /// Scalar coercion kind for the direct `pyc-ir` path.
    pub fn py_coercion(
        &self,
        typedefs: &BTreeMap<String, PyxType>,
        enums: &BTreeSet<String>,
    ) -> PyCoerce {
        match self.resolve(typedefs) {
            PyxType::F32 | PyxType::F64 => PyCoerce::Float,
            PyxType::Bool => PyCoerce::Bool,
            PyxType::I8
            | PyxType::I16
            | PyxType::I32
            | PyxType::I64
            | PyxType::U8
            | PyxType::U16
            | PyxType::U32
            | PyxType::U64
            | PyxType::SizeT
            | PyxType::PySsizeT => PyCoerce::Int,
            PyxType::Named(n) if enums.contains(n) => PyCoerce::Int,
            _ => PyCoerce::Plain,
        }
    }

    /// Python PEP 484 type annotation text for direct-IR codegen.
    pub fn py_annotation(
        &self,
        typedefs: &BTreeMap<String, PyxType>,
        enums: &BTreeSet<String>,
    ) -> &'static str {
        match self.py_coercion(typedefs, enums) {
            PyCoerce::Float => "float",
            PyCoerce::Int => "int",
            PyCoerce::Bool => "bool",
            PyCoerce::Plain => "object",
        }
    }

    /// C99 type spelling for the C99 native shim path.
    pub fn c99_spelling(&self) -> String {
        match self {
            PyxType::Void => "void".to_owned(),
            PyxType::Bool => "bool".to_owned(),
            PyxType::I8 => "int8_t".to_owned(),
            PyxType::I16 => "int16_t".to_owned(),
            PyxType::I32 => "int32_t".to_owned(),
            PyxType::I64 => "int64_t".to_owned(),
            PyxType::U8 => "uint8_t".to_owned(),
            PyxType::U16 => "uint16_t".to_owned(),
            PyxType::U32 => "uint32_t".to_owned(),
            PyxType::U64 => "uint64_t".to_owned(),
            PyxType::F32 => "float".to_owned(),
            PyxType::F64 => "double".to_owned(),
            PyxType::SizeT => "size_t".to_owned(),
            PyxType::PySsizeT => "int64_t".to_owned(),
            PyxType::Object => "void*".to_owned(),
            PyxType::Named(n) => n.clone(),
            PyxType::Pointer { inner, is_const } => {
                if *is_const {
                    format!("const {}*", inner.c99_spelling())
                } else {
                    format!("{}*", inner.c99_spelling())
                }
            }
            PyxType::FixedArray { elem, .. } => format!("{}*", elem.c99_spelling()),
            PyxType::MemoryView { elem, is_const, .. } => {
                if *is_const {
                    format!("const {}*", elem.c99_spelling())
                } else {
                    format!("{}*", elem.c99_spelling())
                }
            }
        }
    }

    /// Struct-format character used by `memoryview.cast(fmt)` for typed memoryviews.
    pub fn memoryview_fmt_char(
        &self,
        typedefs: &BTreeMap<String, PyxType>,
    ) -> Option<&'static str> {
        match self.resolve(typedefs) {
            PyxType::F64 => Some("d"),
            PyxType::F32 => Some("f"),
            PyxType::I64 | PyxType::PySsizeT => Some("q"),
            PyxType::I32 => Some("i"),
            PyxType::U8 => Some("B"),
            PyxType::I8 => Some("b"),
            _ => None,
        }
    }

    /// `__pyc_native__` ABI token for scalar or 1D buffer parameters/returns.
    pub fn native_abi_token(
        &self,
        is_return: bool,
        typedefs: &BTreeMap<String, PyxType>,
        enums: &BTreeSet<String>,
    ) -> Option<&'static str> {
        match self.resolve(typedefs) {
            PyxType::Void if is_return => Some("void"),
            PyxType::Bool => Some("bool"),
            PyxType::I8 => Some("i8"),
            PyxType::I16 => Some("i16"),
            PyxType::I32 => Some("i32"),
            PyxType::I64 | PyxType::PySsizeT => Some("i64"),
            PyxType::U8 => Some("u8"),
            PyxType::U16 => Some("u16"),
            PyxType::U32 => Some("u32"),
            PyxType::U64 | PyxType::SizeT => Some("u64"),
            PyxType::F32 => Some("f32"),
            PyxType::F64 => Some("f64"),
            PyxType::Named(n) if enums.contains(n) => Some("i64"),
            PyxType::Pointer { inner, .. } if !is_return => match inner.resolve(typedefs) {
                PyxType::F64 => Some("buf_f64"),
                PyxType::F32 => Some("buf_f32"),
                PyxType::I64 | PyxType::PySsizeT => Some("buf_i64"),
                PyxType::I32 => Some("buf_i32"),
                PyxType::U8 | PyxType::I8 => Some("buf_u8"),
                _ => Some("ptr"),
            },
            PyxType::Pointer { .. } => Some("ptr"),
            PyxType::MemoryView { elem, .. } if !is_return => match elem.resolve(typedefs) {
                PyxType::F64 => Some("buf_f64"),
                PyxType::F32 => Some("buf_f32"),
                PyxType::I64 | PyxType::PySsizeT => Some("buf_i64"),
                PyxType::I32 => Some("buf_i32"),
                PyxType::U8 | PyxType::I8 => Some("buf_u8"),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Scalar coercion kind for the direct `pyc-ir` lowering path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyCoerce {
    Float,
    Int,
    Bool,
    Plain,
}

impl PyCoerce {
    pub fn wrap_expr(self, expr: &str) -> String {
        match self {
            PyCoerce::Float => format!("float({expr})"),
            PyCoerce::Int => format!("int({expr})"),
            PyCoerce::Bool => format!("bool({expr})"),
            PyCoerce::Plain => expr.to_owned(),
        }
    }

    pub fn default_lit(self) -> &'static str {
        match self {
            PyCoerce::Float => "0.0",
            PyCoerce::Int => "0",
            PyCoerce::Bool => "False",
            PyCoerce::Plain => "None",
        }
    }
}

/// Cython compiler directives (`# cython: ...` or `@cython.*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyxDirectives {
    pub boundscheck: bool,
    pub wraparound: bool,
    pub cdivision: bool,
    pub nonecheck: bool,
    pub initializedcheck: bool,
}

impl Default for PyxDirectives {
    fn default() -> Self {
        Self {
            boundscheck: true,
            wraparound: true,
            cdivision: false,
            nonecheck: false,
            initializedcheck: true,
        }
    }
}

/// Function declaration kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuncKind {
    Def,
    Cpdef,
    Cdef,
}

/// Visibility of a `cdef class` attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldAccess {
    Private,
    ReadOnly,
    Public,
}

/// A typed parameter of a Cython function or method.
#[derive(Debug, Clone)]
pub struct PyxParam {
    pub ty: Option<PyxType>,
    pub name: String,
    pub default: Option<String>,
}

/// A `cdef` local variable declaration inside a function body.
#[derive(Debug, Clone)]
pub struct PyxLocalDecl {
    pub ty: PyxType,
    pub name: String,
    pub init: Option<String>,
    pub line: usize,
}

/// A statement inside a Cython function/method body.
#[derive(Debug, Clone)]
pub enum PyxStmt {
    /// `cdef <type> a = ..., b`
    CdefVars(Vec<PyxLocalDecl>),
    /// `for i from lo <= i < hi [by step]:`
    ForFrom {
        var: String,
        lower: String,
        lower_inclusive: bool,
        upper: String,
        upper_inclusive: bool,
        step: Option<String>,
        body: Vec<PyxStmt>,
        line: usize,
    },
    /// `for i in prange(start, stop, step, nogil=True, num_threads=...):`
    ForPrange {
        var: String,
        start: String,
        stop: String,
        step: Option<String>,
        nogil: bool,
        num_threads: Option<String>,
        schedule: Option<String>,
        body: Vec<PyxStmt>,
        line: usize,
    },
    /// `with nogil:` (or `with gil:`)
    WithNogil { body: Vec<PyxStmt>, line: usize },
    /// Generic indented compound header (`if ...:`, `for ...:`, `while ...:`, `elif ...:`, `else:`, `try:`, `except ...:`, `finally:`, `with ...:`)
    Compound {
        header: String,
        body: Vec<PyxStmt>,
        line: usize,
    },
    /// Single Python/Cython simple statement line (expressions, assignments, `return`, etc.).
    Simple { text: String, line: usize },
}

/// A `def`, `cpdef`, or `cdef` function or method definition.
#[derive(Debug, Clone)]
pub struct PyxFuncDef {
    pub kind: FuncKind,
    pub name: String,
    pub ret_ty: Option<PyxType>,
    pub params: Vec<PyxParam>,
    pub nogil: bool,
    pub noexcept: bool,
    pub directives: PyxDirectives,
    pub decorators: Vec<String>,
    pub body: Vec<PyxStmt>,
    pub line: usize,
}

/// A typed attribute on a `cdef class`.
#[derive(Debug, Clone)]
pub struct PyxClassField {
    pub ty: PyxType,
    pub name: String,
    pub access: FieldAccess,
    pub line: usize,
}

/// A `cdef class` extension type definition.
#[derive(Debug, Clone)]
pub struct PyxClassDef {
    pub name: String,
    pub base: Option<String>,
    pub fields: Vec<PyxClassField>,
    pub methods: Vec<PyxFuncDef>,
    pub line: usize,
}

/// A `cdef struct` or `cdef union` definition.
#[derive(Debug, Clone)]
pub struct PyxStructDef {
    pub name: String,
    pub is_union: bool,
    pub is_typedef: bool,
    pub fields: Vec<(PyxType, String)>,
    pub line: usize,
}

/// A `cdef enum` definition.
#[derive(Debug, Clone)]
pub struct PyxEnumDef {
    pub name: Option<String>,
    pub is_typedef: bool,
    pub variants: Vec<(String, Option<i64>)>,
    pub line: usize,
}

/// A `ctypedef <type> <alias>` definition.
#[derive(Debug, Clone)]
pub struct PyxTypedef {
    pub alias: String,
    pub target: PyxType,
    pub line: usize,
}

/// A C function prototype inside `cdef extern from "header.h":`.
#[derive(Debug, Clone)]
pub struct PyxExternFn {
    pub ret_ty: PyxType,
    pub name: String,
    pub params: Vec<PyxParam>,
    pub nogil: bool,
    pub line: usize,
}

/// A `cdef extern from "header.h":` block.
#[derive(Debug, Clone)]
pub struct PyxExternBlock {
    /// Header string, e.g. `"math.h"`, `"<math.h>"`, or `"custom.h"`.
    pub header: String,
    pub functions: Vec<PyxExternFn>,
    pub structs: Vec<PyxStructDef>,
    pub enums: Vec<PyxEnumDef>,
    pub typedefs: Vec<PyxTypedef>,
    /// Extern C constants (`double M_PI`, `int FOO`).
    pub constants: Vec<(PyxType, String)>,
    pub line: usize,
}

/// A `cimport` statement (`cimport foo [as bar]` or `from foo cimport a [as b]`).
#[derive(Debug, Clone)]
pub enum PyxCimport {
    Module {
        module: String,
        alias: Option<String>,
        line: usize,
    },
    From {
        module: String,
        names: Vec<(String, Option<String>)>,
        line: usize,
    },
}

/// Top-level item inside a `.pyx` or `.pxd` file.
#[derive(Debug, Clone)]
pub enum PyxItem {
    Cimport(PyxCimport),
    Typedef(PyxTypedef),
    Struct(PyxStructDef),
    Enum(PyxEnumDef),
    Extern(PyxExternBlock),
    Class(PyxClassDef),
    Func(PyxFuncDef),
    /// Plain top-level Python statement (`import ...`, `X = 1`, etc.).
    PyStmt(PyxStmt),
}

/// Complete parsed `.pyx` (merged with any resolved `.pxd` declarations).
#[derive(Debug, Clone, Default)]
pub struct PyxModule {
    pub directives: PyxDirectives,
    pub items: Vec<PyxItem>,
    /// Resolved `ctypedef` table across `.pxd` + `.pyx`.
    pub typedefs: BTreeMap<String, PyxType>,
    /// All known C struct/union names.
    pub structs: BTreeSet<String>,
    /// All known C enum type names.
    pub enums: BTreeSet<String>,
    /// All known `cdef class` names.
    pub ext_classes: BTreeSet<String>,
    /// All declared `cdef extern from` function names -> their prototypes & header.
    pub extern_fns: BTreeMap<String, (String, PyxExternFn)>,
    /// All `cdef extern from` constant names.
    pub extern_consts: BTreeSet<String>,
    /// True if `prange` was imported from `cython.parallel`.
    pub uses_prange: bool,
}

/// Compilation route selected automatically for each top-level function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweringRoute {
    /// Compiled directly through `pyc-ir` + `pyc-opt` (zero C compiler needed).
    DirectNativeIr,
    /// Compiled via clean-room C99 shim (`lib<mod>_pyx_shim.so`) + `__pyc_native__`.
    C99NativeShim,
}
