//! Phase 37 — Pure-Safe C++17/20 Binding & `extern "C"` Shim Generator (`pyc-bindgen` 2.0).
//!
//! Takes C++17/20 AST declarations extracted by [`crate::clang::parse_cpp_headers`] (plus optional
//! `.pyi` / Argument Clinic metadata from [`crate::stub_ingest`]) and emits:
//! 1. An `extern "C"` C++17/20 shim source (`<module>_shim.cpp`) compiled into a shared library
//!    (`lib<module>_shim.so`) linking the target C++ library.
//! 2. A `pyc`-native Python wrapper module calling the shim via direct unboxed `__pyc_native__`
//!    (`IrOp::CallNative`), with deterministic RAII `__del__`, `close()`, context managers,
//!    overload dispatch, POD struct properties, inheritance, namespaces, enums, and STL
//!    `std::string` / `std::string_view` / `std::vector<T>` / `std::span<T>` marshaling.
//! 3. An API-identical `ctypes` reference module targeting the same shim for CPython parity &
//!    apples-to-apples benchmarking.
//! 4. A rich `.pyi` stub with classes, properties, `@overload`s, enums, and docstrings.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::clang::{RawCppClass, RawCppFunction, RawCppMethod, RawType, parse_cpp_headers};
use crate::stub_ingest::{StubFuncMeta, StubMetadata, ingest_stub_file};
use crate::{BindgenOptions, NativeToken, SkippedFunction, resolve_library, sanitize_ident};

mod ctypes_pyi;
mod pyc_mod;
mod shim_cpp;

#[allow(unused_imports)]
use ctypes_pyi::*;
#[allow(unused_imports)]
use pyc_mod::*;
#[allow(unused_imports)]
use shim_cpp::*;
#[allow(unused_imports)]
pub use shim_cpp::{compile_cpp_shim, generate_cpp_bindings};

const KIND_FLOAT: i32 = 21;
const KIND_DOUBLE: i32 = 22;
const KIND_POINTER: i32 = 101;
const KIND_RECORD: i32 = 105;
const KIND_ENUM: i32 = 106;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VecElem {
    F64,
    F32,
    I64,
    I32,
    U8,
}

impl VecElem {
    fn cpp_type(self) -> &'static str {
        match self {
            VecElem::F64 => "double",
            VecElem::F32 => "float",
            VecElem::I64 => "int64_t",
            VecElem::I32 => "int32_t",
            VecElem::U8 => "uint8_t",
        }
    }

    fn tag(self) -> &'static str {
        match self {
            VecElem::F64 => "f64",
            VecElem::F32 => "f32",
            VecElem::I64 => "i64",
            VecElem::I32 => "i32",
            VecElem::U8 => "u8",
        }
    }

    fn buf_token(self) -> NativeToken {
        match self {
            VecElem::F64 => NativeToken::BufF64,
            VecElem::F32 => NativeToken::BufF32,
            VecElem::I64 => NativeToken::BufI64,
            VecElem::I32 => NativeToken::BufI32,
            VecElem::U8 => NativeToken::BufU8,
        }
    }

    fn elem_token(self) -> NativeToken {
        match self {
            VecElem::F64 => NativeToken::F64,
            VecElem::F32 => NativeToken::F32,
            VecElem::I64 => NativeToken::I64,
            VecElem::I32 => NativeToken::I32,
            VecElem::U8 => NativeToken::U8,
        }
    }

    fn py_elem_ann(self) -> &'static str {
        match self {
            VecElem::F64 | VecElem::F32 => "float",
            VecElem::I64 | VecElem::I32 | VecElem::U8 => "int",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrMode {
    StdStringVal,
    StdStringConstRef,
    StdStringView,
    ConstCharPtr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
enum ClassPass {
    ByVal,
    ByConstRef,
    ByMutRef,
    ByPtr,
    ByConstPtr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CppValType {
    Void,
    Scalar(NativeToken),
    Enum {
        cpp_qual: String,
    },
    Str(StrMode),
    StdVec {
        elem: VecElem,
        is_span: bool,
        is_const_elem: bool,
    },
    ClassObj {
        cpp_qual: String,
        py_name: String,
        pass: ClassPass,
    },
    RawBuf(NativeToken),
    RawPtr,
}

impl CppValType {
    fn py_annotation(&self, is_return: bool) -> String {
        match self {
            CppValType::Void => "None".to_owned(),
            CppValType::Scalar(tok) => tok.annotation(is_return).to_owned(),
            CppValType::Enum { .. } => "int".to_owned(),
            CppValType::Str(_) => {
                if is_return {
                    "str".to_owned()
                } else {
                    "str | bytes".to_owned()
                }
            }
            CppValType::StdVec { elem, .. } => {
                if is_return {
                    format!("list[{}]", elem.py_elem_ann())
                } else {
                    format!("_Buffer | list[{}]", elem.py_elem_ann())
                }
            }
            CppValType::ClassObj { py_name, pass, .. } => {
                if is_return && matches!(pass, ClassPass::ByPtr | ClassPass::ByConstPtr) {
                    format!("{py_name} | None")
                } else {
                    py_name.clone()
                }
            }
            CppValType::RawBuf(_) => "_Buffer".to_owned(),
            CppValType::RawPtr => "int | None".to_owned(),
        }
    }

    fn c_shim_ret_type(&self) -> &'static str {
        match self {
            CppValType::Void => "void",
            CppValType::Scalar(tok) => native_to_c_type(*tok),
            CppValType::Enum { .. } => "int64_t",
            CppValType::Str(_) => "const char*",
            CppValType::StdVec { .. } => "int64_t",
            CppValType::ClassObj { .. } | CppValType::RawPtr | CppValType::RawBuf(_) => "void*",
        }
    }

    fn native_ret_token(&self) -> NativeToken {
        match self {
            CppValType::Void => NativeToken::Void,
            CppValType::Scalar(tok) => *tok,
            CppValType::Enum { .. } => NativeToken::I64,
            CppValType::Str(_) => NativeToken::Cstr,
            CppValType::StdVec { .. } => NativeToken::I64,
            CppValType::ClassObj { .. } | CppValType::RawPtr | CppValType::RawBuf(_) => {
                NativeToken::Ptr
            }
        }
    }

    /// Returns the runtime Python type-check expression used in overload dispatch.
    fn py_type_check(&self, var: &str) -> String {
        match self {
            CppValType::ClassObj { py_name, .. } => format!("isinstance({var}, {py_name})"),
            CppValType::Str(_) => format!("isinstance({var}, (str, bytes))"),
            CppValType::StdVec { .. } | CppValType::RawBuf(_) => {
                format!(
                    "(isinstance({var}, (list, tuple, bytes, bytearray, memoryview)) or type({var}).__name__ == 'array')"
                )
            }
            CppValType::Scalar(NativeToken::Bool) => format!("isinstance({var}, bool)"),
            CppValType::Scalar(NativeToken::F32 | NativeToken::F64) => {
                format!("isinstance({var}, float)")
            }
            CppValType::Scalar(_) | CppValType::Enum { .. } => {
                format!("(isinstance({var}, int) and not isinstance({var}, bool))")
            }
            CppValType::RawPtr => format!("({var} is None or isinstance({var}, int))"),
            CppValType::Void => "True".to_owned(),
        }
    }

    /// Higher specificity rank is tested first when dispatching same-arity overloads.
    fn overload_rank(&self) -> u8 {
        match self {
            CppValType::ClassObj { .. } => 60,
            CppValType::Str(_) => 50,
            CppValType::StdVec { .. } | CppValType::RawBuf(_) => 45,
            CppValType::Scalar(NativeToken::Bool) => 40,
            CppValType::Scalar(NativeToken::F32 | NativeToken::F64) => 30,
            CppValType::Scalar(_) | CppValType::Enum { .. } => 20,
            CppValType::RawPtr => 10,
            CppValType::Void => 0,
        }
    }
}

fn native_to_c_type(tok: NativeToken) -> &'static str {
    match tok {
        NativeToken::Void => "void",
        NativeToken::Bool => "bool",
        NativeToken::I8 => "int8_t",
        NativeToken::I16 => "int16_t",
        NativeToken::I32 => "int32_t",
        NativeToken::I64 => "int64_t",
        NativeToken::U8 => "uint8_t",
        NativeToken::U16 => "uint16_t",
        NativeToken::U32 => "uint32_t",
        NativeToken::U64 => "uint64_t",
        NativeToken::F32 => "float",
        NativeToken::F64 => "double",
        NativeToken::Ptr => "void*",
        NativeToken::Cstr => "const char*",
        NativeToken::BufU8 => "uint8_t*",
        NativeToken::BufI32 => "int32_t*",
        NativeToken::BufI64 => "int64_t*",
        NativeToken::BufF32 => "float*",
        NativeToken::BufF64 => "double*",
    }
}

#[derive(Debug, Clone)]
struct BoundCppParam {
    name: String,
    ty: CppValType,
    default_expr: Option<String>,
}

#[derive(Debug, Clone)]
struct BoundCppCallable {
    shim_sym: String,
    cpp_call_target: String,
    is_static: bool,
    is_const: bool,
    params: Vec<BoundCppParam>,
    ret: CppValType,
    doc: Option<String>,
    return_ann_override: Option<String>,
}

#[derive(Debug, Clone)]
struct BoundCppField {
    py_name: String,
    cpp_name: String,
    ty: CppValType,
    is_const: bool,
    get_sym: String,
    set_sym: Option<String>,
}

#[derive(Debug, Clone)]
struct BoundCppClass {
    namespace: Vec<String>,
    py_name: String,
    cpp_qualified: String,
    base_py_name: Option<String>,
    is_abstract: bool,
    is_struct: bool,
    has_public_dtor: bool,
    drop_sym: String,
    ctors: Vec<BoundCppCallable>,
    methods: BTreeMap<String, Vec<BoundCppCallable>>,
    fields: Vec<BoundCppField>,
    doc: Option<String>,
}

#[derive(Debug, Clone)]
struct BoundCppEnum {
    namespace: Vec<String>,
    py_name: String,
    is_scoped: bool,
    variants: Vec<(String, i64)>,
}

/// Complete generated artifacts for C++17/20 binding generation (`pyc-bindgen` 2.0).
#[derive(Debug, Clone)]
pub struct GeneratedCppBindings {
    /// Bound class names.
    pub classes: Vec<String>,
    /// Bound enum names.
    pub enums: Vec<String>,
    /// Bound free/namespaced function names.
    pub functions: Vec<String>,
    /// Declarations skipped with human-readable reasons.
    pub skipped: Vec<SkippedFunction>,
    /// Non-fatal libclang diagnostics.
    pub warnings: Vec<String>,
    /// Generated `extern "C"` C++17/20 shim source code.
    pub shim_cpp_src: String,
    /// Path to the compiled shim `.so` (when `shim_out_dir` was set and compiled).
    pub shim_so_path: Option<PathBuf>,
    /// Generated `pyc`-native Python module source (`__pyc_native__` unboxed calls).
    pub pyc_module_src: String,
    /// Generated `ctypes` reference Python module source.
    pub ctypes_module_src: String,
    /// Generated `.pyi` type stub source.
    pub pyi_src: String,
}

fn strip_std_prefix(s: &str) -> String {
    s.replace("std::__cxx11::", "std::")
        .replace("std::__1::", "std::")
        .replace("class ", "")
        .replace("struct ", "")
        .trim()
        .to_owned()
}

fn classify_vec_elem(ty: &RawType) -> Option<VecElem> {
    match ty.kind {
        KIND_DOUBLE => Some(VecElem::F64),
        KIND_FLOAT => Some(VecElem::F32),
        _ => match crate::scalar_token(ty.kind, ty.size) {
            Some(NativeToken::I64) => Some(VecElem::I64),
            Some(NativeToken::I32) => Some(VecElem::I32),
            Some(NativeToken::U8) => Some(VecElem::U8),
            _ => None,
        },
    }
}

fn match_known_class(
    ty: &RawType,
    known_classes: &BTreeMap<String, String>,
) -> Option<(String, String)> {
    let candidates = [
        ty.record_qualified.as_deref(),
        Some(ty.canon_spelling.as_str()),
        Some(ty.spelling.as_str()),
    ];
    for c in candidates.into_iter().flatten() {
        let clean = strip_std_prefix(c)
            .trim_start_matches("const ")
            .trim_end_matches(" const")
            .trim()
            .to_owned();
        if let Some(py) = known_classes.get(&clean) {
            return Some((clean, py.clone()));
        }
    }
    None
}

fn classify_stl_record(ty: &RawType, is_ref_const: bool) -> Option<CppValType> {
    let clean = strip_std_prefix(&ty.canon_spelling);
    let clean_sp = strip_std_prefix(&ty.spelling);
    let check = |prefix: &str| {
        clean.starts_with(prefix)
            || clean.starts_with(&format!("const {prefix}"))
            || clean_sp.starts_with(prefix)
            || clean_sp.starts_with(&format!("const {prefix}"))
    };
    if check("std::basic_string<char") || check("std::string") && !check("std::string_view") {
        let mode = if is_ref_const {
            StrMode::StdStringConstRef
        } else {
            StrMode::StdStringVal
        };
        return Some(CppValType::Str(mode));
    }
    if check("std::basic_string_view<char") || check("std::string_view") {
        return Some(CppValType::Str(StrMode::StdStringView));
    }
    if check("std::vector<") {
        let elem = ty.template_args.first().and_then(classify_vec_elem)?;
        return Some(CppValType::StdVec {
            elem,
            is_span: false,
            is_const_elem: true,
        });
    }
    if check("std::span<") {
        let first = ty.template_args.first()?;
        let elem = classify_vec_elem(first)?;
        return Some(CppValType::StdVec {
            elem,
            is_span: true,
            is_const_elem: first.is_const,
        });
    }
    None
}

fn map_cpp_type(
    ty: &RawType,
    is_return: bool,
    known_classes: &BTreeMap<String, String>,
) -> Result<CppValType, String> {
    if ty.is_void() {
        return if is_return {
            Ok(CppValType::Void)
        } else {
            Err("void parameter".into())
        };
    }

    // Lvalue / rvalue references: `const T&`, `T&`
    if ty.is_lvalue_ref || ty.is_rvalue_ref {
        let inner = ty
            .ref_inner
            .as_deref()
            .ok_or_else(|| format!("unresolved reference `{}`", ty.spelling))?;
        if let Some(stl) = classify_stl_record(inner, inner.is_const) {
            if is_return && matches!(stl, CppValType::StdVec { .. }) {
                return Ok(stl);
            }
            return Ok(stl);
        }
        if let Some((cpp_qual, py_name)) = match_known_class(inner, known_classes) {
            let pass = if inner.is_const {
                ClassPass::ByConstRef
            } else {
                ClassPass::ByMutRef
            };
            return Ok(CppValType::ClassObj {
                cpp_qual,
                py_name,
                pass,
            });
        }
        return Err(format!("unsupported reference type `{}`", ty.spelling));
    }

    // Pointers: `const char*`, `Class*`, `const double*`, `void*`
    if ty.kind == KIND_POINTER {
        if let Some(pt) = ty.pointee.as_deref() {
            if let Some((cpp_qual, py_name)) = match_known_class(pt, known_classes) {
                let pass = if pt.is_const {
                    ClassPass::ByConstPtr
                } else {
                    ClassPass::ByPtr
                };
                return Ok(CppValType::ClassObj {
                    cpp_qual,
                    py_name,
                    pass,
                });
            }
            let tok = crate::pointer_token(pt, is_return);
            return match tok {
                NativeToken::Cstr => Ok(CppValType::Str(StrMode::ConstCharPtr)),
                NativeToken::Ptr => Ok(CppValType::RawPtr),
                buf_tok => Ok(CppValType::RawBuf(buf_tok)),
            };
        }
        return Ok(CppValType::RawPtr);
    }

    // Enum
    if ty.kind == KIND_ENUM {
        let qual = ty
            .record_qualified
            .clone()
            .unwrap_or_else(|| strip_std_prefix(&ty.canon_spelling));
        return Ok(CppValType::Enum { cpp_qual: qual });
    }

    // Records (STL string / string_view / vector / span or user class/struct)
    if ty.kind == KIND_RECORD {
        if let Some(stl) = classify_stl_record(ty, false) {
            return Ok(stl);
        }
        if let Some((cpp_qual, py_name)) = match_known_class(ty, known_classes) {
            return Ok(CppValType::ClassObj {
                cpp_qual,
                py_name,
                pass: ClassPass::ByVal,
            });
        }
        return Err(format!("unsupported C++ record type `{}`", ty.spelling));
    }

    // Primitive scalars
    if let Some(tok) = crate::scalar_token(ty.kind, ty.size) {
        return Ok(CppValType::Scalar(tok));
    }
    Err(format!(
        "unsupported C++ type `{}` (kind {})",
        ty.spelling, ty.kind
    ))
}

fn c_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    out.trim_matches('_').to_owned()
}

fn bind_cpp_params(
    raw_params: &[(String, RawType)],
    known_classes: &BTreeMap<String, String>,
    stub: Option<&StubFuncMeta>,
) -> Result<Vec<BoundCppParam>, String> {
    let mut params = Vec::new();
    for (i, (pname, pty)) in raw_params.iter().enumerate() {
        let ty =
            map_cpp_type(pty, false, known_classes).map_err(|e| format!("parameter {i}: {e}"))?;
        let stub_param = stub.and_then(|s| s.params.get(i));
        let base_name = stub_param
            .map(|sp| sp.name.as_str())
            .filter(|n| !n.is_empty())
            .unwrap_or(pname.as_str());
        let mut name = sanitize_ident(base_name, &format!("arg{i}"));
        while params.iter().any(|p: &BoundCppParam| p.name == name) {
            name.push('_');
        }
        let default_expr = stub_param.and_then(|sp| sp.default_expr.clone());
        params.push(BoundCppParam {
            name,
            ty,
            default_expr,
        });
    }
    Ok(params)
}

fn bind_cpp_method(
    cls_c_id: &str,
    cls_cpp: &str,
    cls_py: &str,
    m: &RawCppMethod,
    overload_idx: usize,
    known_classes: &BTreeMap<String, String>,
    stubs: &StubMetadata,
) -> Result<BoundCppCallable, String> {
    if m.variadic {
        return Err("variadic C++ method".into());
    }
    let stub = stubs
        .lookup(&format!("{cls_cpp}.{}", m.name))
        .or_else(|| stubs.lookup(&format!("{cls_py}.{}", m.name)));
    let ret = map_cpp_type(&m.ret, true, known_classes).map_err(|e| format!("return: {e}"))?;
    let params = bind_cpp_params(&m.params, known_classes, stub)?;
    let shim_sym = format!("__pyc_cpp_{cls_c_id}_m_{}_{overload_idx}", c_ident(&m.name));
    let doc = stub
        .and_then(|s| s.doc.clone())
        .or_else(|| (!m.doc.is_empty()).then(|| m.doc.clone()));
    Ok(BoundCppCallable {
        shim_sym,
        cpp_call_target: m.name.clone(),
        is_static: m.is_static,
        is_const: m.is_const,
        params,
        ret,
        doc,
        return_ann_override: stub.and_then(|s| s.return_annotation.clone()),
    })
}

fn bind_cpp_ctor(
    cls_c_id: &str,
    cls_cpp: &str,
    cls_py: &str,
    m: &RawCppMethod,
    overload_idx: usize,
    known_classes: &BTreeMap<String, String>,
    stubs: &StubMetadata,
) -> Result<BoundCppCallable, String> {
    if m.variadic {
        return Err("variadic C++ constructor".into());
    }
    let stub = stubs
        .lookup(&format!("{cls_cpp}.__init__"))
        .or_else(|| stubs.lookup(&format!("{cls_py}.__init__")));
    let params = bind_cpp_params(&m.params, known_classes, stub)?;
    let shim_sym = format!("__pyc_cpp_{cls_c_id}_new_{overload_idx}");
    Ok(BoundCppCallable {
        shim_sym,
        cpp_call_target: cls_cpp.to_owned(),
        is_static: true,
        is_const: false,
        params,
        ret: CppValType::ClassObj {
            cpp_qual: cls_cpp.to_owned(),
            py_name: cls_py.to_owned(),
            pass: ClassPass::ByVal,
        },
        doc: stub
            .and_then(|s| s.doc.clone())
            .or_else(|| (!m.doc.is_empty()).then(|| m.doc.clone())),
        return_ann_override: None,
    })
}

fn bind_cpp_free_fn(
    f: &RawCppFunction,
    overload_idx: usize,
    known_classes: &BTreeMap<String, String>,
    stubs: &StubMetadata,
) -> Result<BoundCppCallable, String> {
    if f.variadic {
        return Err("variadic C++ function".into());
    }
    let stub = stubs
        .lookup(&f.cpp_qualified)
        .or_else(|| stubs.lookup(&f.name));
    let ret = map_cpp_type(&f.ret, true, known_classes).map_err(|e| format!("return: {e}"))?;
    let params = bind_cpp_params(&f.params, known_classes, stub)?;
    let shim_sym = format!("__pyc_cpp_fn_{}_{overload_idx}", c_ident(&f.cpp_qualified));
    let doc = stub
        .and_then(|s| s.doc.clone())
        .or_else(|| (!f.doc.is_empty()).then(|| f.doc.clone()));
    Ok(BoundCppCallable {
        shim_sym,
        cpp_call_target: f.cpp_qualified.clone(),
        is_static: true,
        is_const: false,
        params,
        ret,
        doc,
        return_ann_override: stub.and_then(|s| s.return_annotation.clone()),
    })
}
