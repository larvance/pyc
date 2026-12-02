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

fn c_shim_param_list(has_self: bool, self_const: bool, params: &[BoundCppParam]) -> String {
    let mut parts: Vec<String> = Vec::new();
    if has_self {
        parts.push(if self_const {
            "const void* _self".to_owned()
        } else {
            "void* _self".to_owned()
        });
    }
    for (i, p) in params.iter().enumerate() {
        match &p.ty {
            CppValType::Scalar(tok) => parts.push(format!("{} _a{i}", native_to_c_type(*tok))),
            CppValType::Enum { .. } => parts.push(format!("int64_t _a{i}")),
            CppValType::Str(_) => parts.push(format!("const char* _a{i}")),
            CppValType::StdVec { elem, .. } => {
                parts.push(format!("const {}* _a{i}_ptr", elem.cpp_type()));
                parts.push(format!("int64_t _a{i}_len"));
            }
            CppValType::ClassObj { pass, .. } => {
                if matches!(
                    pass,
                    ClassPass::ByConstRef | ClassPass::ByConstPtr | ClassPass::ByVal
                ) {
                    parts.push(format!("const void* _a{i}"));
                } else {
                    parts.push(format!("void* _a{i}"));
                }
            }
            CppValType::RawBuf(tok) => parts.push(format!("{} _a{i}", native_to_c_type(*tok))),
            CppValType::RawPtr => parts.push(format!("void* _a{i}")),
            CppValType::Void => {}
        }
    }
    if parts.is_empty() {
        "void".to_owned()
    } else {
        parts.join(", ")
    }
}

fn c_shim_arg_expr(i: usize, p: &BoundCppParam) -> String {
    match &p.ty {
        CppValType::Scalar(_) | CppValType::RawBuf(_) | CppValType::RawPtr => format!("_a{i}"),
        CppValType::Enum { cpp_qual } => format!("static_cast<{cpp_qual}>(_a{i})"),
        CppValType::Str(StrMode::ConstCharPtr) => format!("_a{i}"),
        CppValType::Str(StrMode::StdStringView) => {
            format!("std::string_view(_a{i} ? _a{i} : \"\")")
        }
        CppValType::Str(StrMode::StdStringVal | StrMode::StdStringConstRef) => {
            format!("std::string(_a{i} ? _a{i} : \"\")")
        }
        CppValType::StdVec {
            elem,
            is_span,
            is_const_elem,
        } => {
            let ct = elem.cpp_type();
            if *is_span {
                if *is_const_elem {
                    format!("std::span<const {ct}>(_a{i}_ptr, static_cast<size_t>(_a{i}_len))")
                } else {
                    format!(
                        "std::span<{ct}>(const_cast<{ct}*>(_a{i}_ptr), static_cast<size_t>(_a{i}_len))"
                    )
                }
            } else {
                format!("std::vector<{ct}>(_a{i}_ptr, _a{i}_ptr + (_a{i}_len > 0 ? _a{i}_len : 0))")
            }
        }
        CppValType::ClassObj { cpp_qual, pass, .. } => match pass {
            ClassPass::ByVal | ClassPass::ByConstRef => {
                format!("*static_cast<const {cpp_qual}*>(_a{i})")
            }
            ClassPass::ByMutRef => format!("*static_cast<{cpp_qual}*>(_a{i})"),
            ClassPass::ByConstPtr => format!("static_cast<const {cpp_qual}*>(_a{i})"),
            ClassPass::ByPtr => format!("static_cast<{cpp_qual}*>(_a{i})"),
        },
        CppValType::Void => String::new(),
    }
}

fn emit_shim_return(out: &mut String, ret: &CppValType, call_expr: &str) {
    match ret {
        CppValType::Void => {
            let _ = writeln!(out, "    {call_expr};");
        }
        CppValType::Scalar(_) | CppValType::RawPtr | CppValType::RawBuf(_) => {
            let _ = writeln!(out, "    return {call_expr};");
        }
        CppValType::Enum { .. } => {
            let _ = writeln!(out, "    return static_cast<int64_t>({call_expr});");
        }
        CppValType::Str(StrMode::ConstCharPtr) => {
            let _ = writeln!(out, "    return {call_expr};");
        }
        CppValType::Str(
            StrMode::StdStringVal | StrMode::StdStringConstRef | StrMode::StdStringView,
        ) => {
            let _ = writeln!(out, "    __pyc_tls_str = std::string({call_expr});");
            let _ = writeln!(out, "    return __pyc_tls_str.c_str();");
        }
        CppValType::StdVec { elem, .. } => {
            let tag = elem.tag();
            let _ = writeln!(out, "    auto _v = {call_expr};");
            let _ = writeln!(out, "    __pyc_tls_vec_{tag}.assign(_v.begin(), _v.end());");
            let _ = writeln!(
                out,
                "    return static_cast<int64_t>(__pyc_tls_vec_{tag}.size());"
            );
        }
        CppValType::ClassObj { cpp_qual, pass, .. } => match pass {
            ClassPass::ByVal => {
                let _ = writeln!(
                    out,
                    "    return static_cast<void*>(new {cpp_qual}({call_expr}));"
                );
            }
            ClassPass::ByConstRef | ClassPass::ByMutRef => {
                let _ = writeln!(
                    out,
                    "    return const_cast<void*>(static_cast<const void*>(&({call_expr})));"
                );
            }
            ClassPass::ByPtr | ClassPass::ByConstPtr => {
                let _ = writeln!(
                    out,
                    "    return const_cast<void*>(static_cast<const void*>({call_expr}));"
                );
            }
        },
    }
}

fn emit_shim_cpp(
    headers: &[PathBuf],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) -> String {
    let mut out = String::new();
    out.push_str("// Generated by `pyc bindgen --c++` (Phase 37). Do not edit.\n");
    out.push_str("#include <cstddef>\n");
    out.push_str("#include <cstdint>\n");
    out.push_str("#include <string>\n");
    out.push_str("#include <string_view>\n");
    out.push_str("#include <vector>\n");
    out.push_str("#if __cplusplus >= 202002L\n#include <span>\n#endif\n");
    for h in headers {
        let canon = fs::canonicalize(h).unwrap_or_else(|_| h.clone());
        let _ = writeln!(out, "#include \"{}\"", canon.display());
    }
    out.push('\n');
    out.push_str("static thread_local std::string __pyc_tls_str;\n");
    for elem in [
        VecElem::F64,
        VecElem::F32,
        VecElem::I64,
        VecElem::I32,
        VecElem::U8,
    ] {
        let _ = writeln!(
            out,
            "static thread_local std::vector<{}> __pyc_tls_vec_{};",
            elem.cpp_type(),
            elem.tag()
        );
    }
    out.push_str("\nextern \"C\" {\n\n");

    // Thread-local vector return element accessors (unboxed direct CallNative reads)
    for elem in [
        VecElem::F64,
        VecElem::F32,
        VecElem::I64,
        VecElem::I32,
        VecElem::U8,
    ] {
        let ct = elem.cpp_type();
        let tag = elem.tag();
        let _ = writeln!(
            out,
            "__attribute__((visibility(\"default\"))) {ct} __pyc_tls_vec_{tag}_get(int64_t idx) {{\n    return __pyc_tls_vec_{tag}[static_cast<size_t>(idx)];\n}}\n"
        );
    }

    for cls in classes {
        // Destructor
        if cls.has_public_dtor {
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) void {}(void* _self) {{\n    delete static_cast<{}*>(_self);\n}}\n",
                cls.drop_sym, cls.cpp_qualified
            );
        } else {
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) void {}(void* _self) {{\n    (void)_self;\n}}\n",
                cls.drop_sym
            );
        }

        // Constructors
        for ctor in &cls.ctors {
            let plist = c_shim_param_list(false, false, &ctor.params);
            let args: Vec<String> = ctor
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| c_shim_arg_expr(i, p))
                .collect();
            let init_expr = if cls.is_struct && ctor.doc.as_deref() == Some("__pyc_pod_aggregate__")
            {
                format!("new {}{{{}}}", cls.cpp_qualified, args.join(", "))
            } else {
                format!("new {}({})", cls.cpp_qualified, args.join(", "))
            };
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) void* {}({plist}) {{\n    return static_cast<void*>({init_expr});\n}}\n",
                ctor.shim_sym
            );
        }

        // Public fields (getters & setters)
        for f in &cls.fields {
            let rty = f.ty.c_shim_ret_type();
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) {rty} {}(const void* _self) {{",
                f.get_sym
            );
            let field_expr = format!(
                "static_cast<const {}*>(_self)->{}",
                cls.cpp_qualified, f.cpp_name
            );
            emit_shim_return(&mut out, &f.ty, &field_expr);
            out.push_str("}\n\n");

            if let Some(set_sym) = &f.set_sym {
                let p = BoundCppParam {
                    name: "val".to_owned(),
                    ty: f.ty.clone(),
                    default_expr: None,
                };
                let plist = c_shim_param_list(true, false, std::slice::from_ref(&p));
                let rhs = c_shim_arg_expr(0, &p);
                let _ = writeln!(
                    out,
                    "__attribute__((visibility(\"default\"))) void {set_sym}({plist}) {{\n    static_cast<{}*>(_self)->{} = {rhs};\n}}\n",
                    cls.cpp_qualified, f.cpp_name
                );
            }
        }

        // Methods
        for overloads in cls.methods.values() {
            for m in overloads {
                let rty = m.ret.c_shim_ret_type();
                let plist = c_shim_param_list(!m.is_static, m.is_const, &m.params);
                let args: Vec<String> = m
                    .params
                    .iter()
                    .enumerate()
                    .map(|(i, p)| c_shim_arg_expr(i, p))
                    .collect();
                let call_expr = if m.is_static {
                    format!(
                        "{}::{}({})",
                        cls.cpp_qualified,
                        m.cpp_call_target,
                        args.join(", ")
                    )
                } else if m.is_const {
                    format!(
                        "static_cast<const {}*>(_self)->{}({})",
                        cls.cpp_qualified,
                        m.cpp_call_target,
                        args.join(", ")
                    )
                } else {
                    format!(
                        "static_cast<{}*>(_self)->{}({})",
                        cls.cpp_qualified,
                        m.cpp_call_target,
                        args.join(", ")
                    )
                };
                let _ = writeln!(
                    out,
                    "__attribute__((visibility(\"default\"))) {rty} {}({plist}) {{",
                    m.shim_sym
                );
                emit_shim_return(&mut out, &m.ret, &call_expr);
                out.push_str("}\n\n");
            }
        }
    }

    // Free / namespaced functions
    for overloads in free_fns.values() {
        for f in overloads {
            let rty = f.ret.c_shim_ret_type();
            let plist = c_shim_param_list(false, false, &f.params);
            let args: Vec<String> = f
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| c_shim_arg_expr(i, p))
                .collect();
            let call_expr = format!("{}({})", f.cpp_call_target, args.join(", "));
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) {rty} {}({plist}) {{",
                f.shim_sym
            );
            emit_shim_return(&mut out, &f.ret, &call_expr);
            out.push_str("}\n\n");
        }
    }

    out.push_str("} // extern \"C\"\n");
    out
}

fn native_sig_for_callable(has_self: bool, params: &[BoundCppParam], ret: &CppValType) -> String {
    let mut toks: Vec<&'static str> = Vec::new();
    if has_self {
        toks.push("ptr");
    }
    for p in params {
        match &p.ty {
            CppValType::Scalar(tok) => toks.push(tok.name()),
            CppValType::Enum { .. } => toks.push("i64"),
            CppValType::Str(_) => toks.push("cstr"),
            CppValType::StdVec { elem, .. } => {
                toks.push(elem.buf_token().name());
                toks.push("i64");
            }
            CppValType::ClassObj { .. } | CppValType::RawPtr => toks.push("ptr"),
            CppValType::RawBuf(tok) => toks.push(tok.name()),
            CppValType::Void => {}
        }
    }
    format!("{}->{}", toks.join(","), ret.native_ret_token().name())
}

fn py_native_arg_exprs(
    has_self: bool,
    params: &[BoundCppParam],
    var_names: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    if has_self {
        out.push("self._ptr".to_owned());
    }
    for (p, vname) in params.iter().zip(var_names.iter()) {
        match &p.ty {
            CppValType::ClassObj { .. } => out.push(format!("{vname}._ptr")),
            CppValType::StdVec { .. } => {
                out.push(vname.clone());
                out.push(format!("len({vname})"));
            }
            _ => out.push(vname.clone()),
        }
    }
    out
}

fn emit_pyc_return_expr(
    out: &mut String,
    indent: &str,
    shim_lit: &str,
    sym: &str,
    sig: &str,
    arg_exprs: &[String],
    ret: &CppValType,
) {
    let mut call = format!(
        "__pyc_native__({shim_lit}, {}, {}",
        crate::py_str_literal(sym),
        crate::py_str_literal(sig)
    );
    for a in arg_exprs {
        call.push_str(", ");
        call.push_str(a);
    }
    call.push(')');

    match ret {
        CppValType::Void => {
            let _ = writeln!(out, "{indent}{call}");
        }
        CppValType::Scalar(_)
        | CppValType::Enum { .. }
        | CppValType::Str(_)
        | CppValType::RawPtr
        | CppValType::RawBuf(_) => {
            let _ = writeln!(out, "{indent}return {call}");
        }
        CppValType::StdVec { elem, .. } => {
            let tag = elem.tag();
            let elem_tok = elem.elem_token().name();
            let _ = writeln!(out, "{indent}_n = {call}");
            let _ = writeln!(
                out,
                "{indent}return [__pyc_native__({shim_lit}, \"__pyc_tls_vec_{tag}_get\", \"i64->{elem_tok}\", _i) for _i in range(_n)]"
            );
        }
        CppValType::ClassObj { py_name, pass, .. } => {
            let owned = matches!(pass, ClassPass::ByVal);
            let owned_py = if owned { "True" } else { "False" };
            let _ = writeln!(out, "{indent}_p = {call}");
            if matches!(pass, ClassPass::ByPtr | ClassPass::ByConstPtr) {
                let _ = writeln!(
                    out,
                    "{indent}return None if not _p else {py_name}._from_ptr(_p, {owned_py})"
                );
            } else {
                let _ = writeln!(out, "{indent}return {py_name}._from_ptr(_p, {owned_py})");
            }
        }
    }
}

fn emit_pyc_overloaded_body(
    out: &mut String,
    indent: &str,
    shim_lit: &str,
    has_self: bool,
    overloads: &[BoundCppCallable],
    is_ctor: bool,
) {
    // Sort clones by arity then descending specificity rank.
    let mut sorted: Vec<&BoundCppCallable> = overloads.iter().collect();
    sorted.sort_by(|a, b| {
        let ra: u32 = a
            .params
            .iter()
            .map(|p| u32::from(p.ty.overload_rank()))
            .sum();
        let rb: u32 = b
            .params
            .iter()
            .map(|p| u32::from(p.ty.overload_rank()))
            .sum();
        a.params
            .len()
            .cmp(&b.params.len())
            .then_with(|| rb.cmp(&ra))
    });

    // Count how many overloads share each arity.
    let mut arity_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for ov in &sorted {
        *arity_counts.entry(ov.params.len()).or_insert(0) += 1;
    }

    let mut first_branch = true;
    for ov in &sorted {
        let k = ov.params.len();
        let kw = if first_branch { "if" } else { "elif" };
        first_branch = false;

        let shared = arity_counts.get(&k).copied().unwrap_or(1) > 1;
        let cond = if !shared {
            format!("len(_args) == {k}")
        } else {
            let mut checks = vec![format!("len(_args) == {k}")];
            for (idx, p) in ov.params.iter().enumerate() {
                checks.push(p.ty.py_type_check(&format!("_args[{idx}]")));
            }
            checks.join(" and ")
        };
        let _ = writeln!(out, "{indent}{kw} {cond}:");
        let vars: Vec<String> = (0..k).map(|idx| format!("_args[{idx}]")).collect();
        let sig = native_sig_for_callable(has_self, &ov.params, &ov.ret);
        let arg_exprs = py_native_arg_exprs(has_self, &ov.params, &vars);
        let inner = format!("{indent}    ");
        if is_ctor {
            let mut call = format!(
                "__pyc_native__({shim_lit}, {}, {}",
                crate::py_str_literal(&ov.shim_sym),
                crate::py_str_literal(&sig)
            );
            for a in &arg_exprs {
                call.push_str(", ");
                call.push_str(a);
            }
            call.push(')');
            let _ = writeln!(out, "{inner}self._ptr = {call}");
            let _ = writeln!(out, "{inner}self._owned = True");
            let _ = writeln!(out, "{inner}return");
        } else {
            emit_pyc_return_expr(
                out,
                &inner,
                shim_lit,
                &ov.shim_sym,
                &sig,
                &arg_exprs,
                &ov.ret,
            );
        }
    }
    // Second pass for int->float fallback when multiple overloads share an arity.
    for ov in &sorted {
        let k = ov.params.len();
        if arity_counts.get(&k).copied().unwrap_or(1) > 1
            && ov.params.iter().any(|p| {
                matches!(
                    p.ty,
                    CppValType::Scalar(NativeToken::F32 | NativeToken::F64)
                )
            })
        {
            let mut checks = vec![format!("len(_args) == {k}")];
            for (idx, p) in ov.params.iter().enumerate() {
                if matches!(
                    p.ty,
                    CppValType::Scalar(NativeToken::F32 | NativeToken::F64)
                ) {
                    checks.push(format!("isinstance(_args[{idx}], (int, float))"));
                } else {
                    checks.push(p.ty.py_type_check(&format!("_args[{idx}]")));
                }
            }
            let _ = writeln!(out, "{indent}elif {}:", checks.join(" and "));
            let vars: Vec<String> = (0..k).map(|idx| format!("_args[{idx}]")).collect();
            let sig = native_sig_for_callable(has_self, &ov.params, &ov.ret);
            let arg_exprs = py_native_arg_exprs(has_self, &ov.params, &vars);
            let inner = format!("{indent}    ");
            if is_ctor {
                let mut call = format!(
                    "__pyc_native__({shim_lit}, {}, {}",
                    crate::py_str_literal(&ov.shim_sym),
                    crate::py_str_literal(&sig)
                );
                for a in &arg_exprs {
                    call.push_str(", ");
                    call.push_str(a);
                }
                call.push(')');
                let _ = writeln!(out, "{inner}self._ptr = {call}");
                let _ = writeln!(out, "{inner}self._owned = True");
                let _ = writeln!(out, "{inner}return");
            } else {
                emit_pyc_return_expr(
                    out,
                    &inner,
                    shim_lit,
                    &ov.shim_sym,
                    &sig,
                    &arg_exprs,
                    &ov.ret,
                );
            }
        }
    }
    let _ = writeln!(out, "{indent}else:");
    let _ = writeln!(
        out,
        "{indent}    raise TypeError(\"no matching C++ overload for arguments\")"
    );
}

fn format_py_param_sig(params: &[BoundCppParam], include_self: bool) -> String {
    let mut parts = Vec::new();
    if include_self {
        parts.push("self".to_owned());
    }
    for p in params {
        if let Some(def) = &p.default_expr {
            parts.push(format!("{}={def}", p.name));
        } else {
            parts.push(p.name.clone());
        }
    }
    parts.join(", ")
}

fn emit_doc_line(out: &mut String, indent: &str, doc: Option<&str>) {
    if let Some(d) = doc
        && !d.trim().is_empty()
    {
        let escaped = d
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', " ");
        let _ = writeln!(out, "{indent}\"{escaped}\"");
    }
}

fn emit_pyc_cpp_module(
    module: &str,
    shim_lib: &str,
    enums: &[BoundCppEnum],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) -> String {
    let mut out = String::new();
    let shim_lit = crate::py_str_literal(shim_lib);
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen --c++` for module `{module}`. Do not edit."
    );
    let _ = writeln!(
        out,
        "# C++17/20 methods lower directly to unboxed `__pyc_native__` C ABI calls."
    );
    out.push('\n');

    // Enums
    for en in enums {
        let _ = writeln!(out, "class {}:", en.py_name);
        for (vname, val) in &en.variants {
            let _ = writeln!(out, "    {vname} = {val}");
        }
        out.push('\n');
        if !en.is_scoped {
            for (vname, val) in &en.variants {
                let _ = writeln!(out, "{vname} = {val}");
            }
            out.push('\n');
        }
    }

    // Classes (in topological base-before-derived order)
    for cls in classes {
        let base_clause = cls
            .base_py_name
            .as_deref()
            .map_or_else(String::new, |b| format!("({b})"));
        let _ = writeln!(out, "class {}{base_clause}:", cls.py_name);
        emit_doc_line(&mut out, "    ", cls.doc.as_deref());

        // `_from_ptr` helper for wrapping C++ returned handles / references
        let _ = writeln!(out, "    @classmethod");
        let _ = writeln!(out, "    def _from_ptr(cls, ptr, owned=True):");
        let _ = writeln!(out, "        obj = cls.__new__(cls)");
        let _ = writeln!(out, "        obj._ptr = ptr");
        let _ = writeln!(out, "        obj._owned = owned");
        let _ = writeln!(out, "        return obj\n");

        // `__init__`
        if cls.is_abstract || cls.ctors.is_empty() {
            let _ = writeln!(out, "    def __init__(self):");
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            let _ = writeln!(
                out,
                "        raise TypeError(\"C++ class '{}' cannot be directly instantiated\")\n",
                cls.cpp_qualified
            );
        } else if cls.ctors.len() == 1 {
            let c = &cls.ctors[0];
            let ps = format_py_param_sig(&c.params, true);
            let _ = writeln!(out, "    def __init__({ps}):");
            emit_doc_line(&mut out, "        ", c.doc.as_deref());
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            let sig = native_sig_for_callable(false, &c.params, &c.ret);
            let vars: Vec<String> = c.params.iter().map(|p| p.name.clone()).collect();
            let arg_exprs = py_native_arg_exprs(false, &c.params, &vars);
            let mut call = format!(
                "__pyc_native__({shim_lit}, {}, {}",
                crate::py_str_literal(&c.shim_sym),
                crate::py_str_literal(&sig)
            );
            for a in &arg_exprs {
                call.push_str(", ");
                call.push_str(a);
            }
            call.push(')');
            let _ = writeln!(out, "        self._ptr = {call}");
            let _ = writeln!(out, "        self._owned = True\n");
        } else {
            let _ = writeln!(out, "    def __init__(self, *_args):");
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            emit_pyc_overloaded_body(&mut out, "        ", &shim_lit, false, &cls.ctors, true);
            out.push('\n');
        }

        // RAII `close`, `__del__`, `__enter__`, `__exit__`
        let _ = writeln!(out, "    def close(self):");
        let _ = writeln!(out, "        if self._owned and self._ptr != 0:");
        let _ = writeln!(out, "            _p = self._ptr");
        let _ = writeln!(out, "            self._ptr = 0");
        let _ = writeln!(
            out,
            "            __pyc_native__({shim_lit}, {}, \"ptr->void\", _p)\n",
            crate::py_str_literal(&cls.drop_sym)
        );
        let _ = writeln!(out, "    def __del__(self):");
        let _ = writeln!(out, "        self.close()\n");
        let _ = writeln!(out, "    def __enter__(self):");
        let _ = writeln!(out, "        return self\n");
        let _ = writeln!(out, "    def __exit__(self, exc_type, exc_val, exc_tb):");
        let _ = writeln!(out, "        self.close()");
        let _ = writeln!(out, "        return False\n");

        // POD / public fields as `@property`
        for f in &cls.fields {
            let get_sig = format!("ptr->{}", f.ty.native_ret_token().name());
            let _ = writeln!(out, "    @property");
            let _ = writeln!(out, "    def {}(self):", f.py_name);
            emit_pyc_return_expr(
                &mut out,
                "        ",
                &shim_lit,
                &f.get_sym,
                &get_sig,
                &["self._ptr".to_owned()],
                &f.ty,
            );
            out.push('\n');
            if let Some(set_sym) = &f.set_sym {
                let p = BoundCppParam {
                    name: "val".to_owned(),
                    ty: f.ty.clone(),
                    default_expr: None,
                };
                let set_sig =
                    native_sig_for_callable(true, std::slice::from_ref(&p), &CppValType::Void);
                let arg_exprs = py_native_arg_exprs(true, &[p], &["val".to_owned()]);
                let _ = writeln!(out, "    @{}.setter", f.py_name);
                let _ = writeln!(out, "    def {}(self, val):", f.py_name);
                emit_pyc_return_expr(
                    &mut out,
                    "        ",
                    &shim_lit,
                    set_sym,
                    &set_sig,
                    &arg_exprs,
                    &CppValType::Void,
                );
                out.push('\n');
            }
        }

        // Methods
        for (mname, overloads) in &cls.methods {
            let all_static = overloads.iter().all(|m| m.is_static);
            if overloads.len() == 1 {
                let m = &overloads[0];
                if m.is_static {
                    let _ = writeln!(out, "    @staticmethod");
                }
                let ps = format_py_param_sig(&m.params, !m.is_static);
                let _ = writeln!(out, "    def {mname}({ps}):");
                emit_doc_line(&mut out, "        ", m.doc.as_deref());
                let sig = native_sig_for_callable(!m.is_static, &m.params, &m.ret);
                let vars: Vec<String> = m.params.iter().map(|p| p.name.clone()).collect();
                let arg_exprs = py_native_arg_exprs(!m.is_static, &m.params, &vars);
                emit_pyc_return_expr(
                    &mut out,
                    "        ",
                    &shim_lit,
                    &m.shim_sym,
                    &sig,
                    &arg_exprs,
                    &m.ret,
                );
                out.push('\n');
            } else {
                if all_static {
                    let _ = writeln!(out, "    @staticmethod");
                    let _ = writeln!(out, "    def {mname}(*_args):");
                } else {
                    let _ = writeln!(out, "    def {mname}(self, *_args):");
                }
                emit_pyc_overloaded_body(
                    &mut out,
                    "        ",
                    &shim_lit,
                    !all_static,
                    overloads,
                    false,
                );
                out.push('\n');
            }
        }
        out.push('\n');
    }

    // Free / namespaced functions
    let mut emitted_top_fns: BTreeSet<String> = BTreeSet::new();
    for ((ns, fname), overloads) in free_fns {
        let unique_name = if !emitted_top_fns.contains(fname) {
            fname.clone()
        } else {
            format!("{}_{fname}", ns.join("_"))
        };
        emitted_top_fns.insert(unique_name.clone());
        if overloads.len() == 1 {
            let f = &overloads[0];
            let ps = format_py_param_sig(&f.params, false);
            let _ = writeln!(out, "def {unique_name}({ps}):");
            emit_doc_line(&mut out, "    ", f.doc.as_deref());
            let sig = native_sig_for_callable(false, &f.params, &f.ret);
            let vars: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            let arg_exprs = py_native_arg_exprs(false, &f.params, &vars);
            emit_pyc_return_expr(
                &mut out,
                "    ",
                &shim_lit,
                &f.shim_sym,
                &sig,
                &arg_exprs,
                &f.ret,
            );
            out.push('\n');
        } else {
            let _ = writeln!(out, "def {unique_name}(*_args):");
            emit_pyc_overloaded_body(&mut out, "    ", &shim_lit, false, overloads, false);
            out.push('\n');
        }
    }

    // Emit namespace container classes (`geom.Mesh`, `geom.Vec3`, `math.clamp_val_double`, ...)
    emit_namespace_containers(&mut out, enums, classes, free_fns);
    out
}

fn emit_namespace_containers(
    out: &mut String,
    enums: &[BoundCppEnum],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) {
    // Collect top-level namespace names -> members `(attr_name, target_expr)`
    let mut ns_members: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for en in enums {
        if let Some(root) = en.namespace.first() {
            ns_members
                .entry(root.clone())
                .or_default()
                .push((en.py_name.clone(), en.py_name.clone()));
        }
    }
    for cls in classes {
        if let Some(root) = cls.namespace.first() {
            ns_members
                .entry(root.clone())
                .or_default()
                .push((cls.py_name.clone(), cls.py_name.clone()));
        }
    }
    let mut seen_fn_top: BTreeSet<String> = BTreeSet::new();
    for (ns, fname) in free_fns.keys() {
        let top = if !seen_fn_top.contains(fname) {
            fname.clone()
        } else {
            format!("{}_{fname}", ns.join("_"))
        };
        seen_fn_top.insert(top.clone());
        if let Some(root) = ns.first() {
            ns_members
                .entry(root.clone())
                .or_default()
                .push((fname.clone(), format!("staticmethod({top})")));
        }
    }

    for (ns_name, members) in ns_members {
        let clean_ns = sanitize_ident(&ns_name, "ns_");
        let _ = writeln!(out, "class {clean_ns}:");
        for (attr, target) in members {
            let _ = writeln!(out, "    {attr} = {target}");
        }
        out.push('\n');
    }
}

fn ctypes_type_for(ty: &CppValType, is_return: bool) -> &'static str {
    let tok = if is_return {
        ty.native_ret_token()
    } else {
        match ty {
            CppValType::Scalar(t) => *t,
            CppValType::Enum { .. } => NativeToken::I64,
            CppValType::Str(_) => NativeToken::Cstr,
            CppValType::RawBuf(t) => *t,
            _ => NativeToken::Ptr,
        }
    };
    match tok {
        NativeToken::Void => "None",
        NativeToken::Bool => "_ct.c_bool",
        NativeToken::I8 => "_ct.c_byte",
        NativeToken::I16 => "_ct.c_short",
        NativeToken::I32 => "_ct.c_int",
        NativeToken::I64 => "_ct.c_int64",
        NativeToken::U8 => "_ct.c_ubyte",
        NativeToken::U16 => "_ct.c_ushort",
        NativeToken::U32 => "_ct.c_uint",
        NativeToken::U64 => "_ct.c_uint64",
        NativeToken::F32 => "_ct.c_float",
        NativeToken::F64 => "_ct.c_double",
        NativeToken::Cstr => "_ct.c_char_p",
        _ => "_ct.c_void_p",
    }
}

fn ctypes_vec_elem_ct(elem: VecElem) -> &'static str {
    match elem {
        VecElem::F64 => "_ct.c_double",
        VecElem::F32 => "_ct.c_float",
        VecElem::I64 => "_ct.c_int64",
        VecElem::I32 => "_ct.c_int",
        VecElem::U8 => "_ct.c_ubyte",
    }
}

fn emit_ctypes_argtypes(has_self: bool, params: &[BoundCppParam]) -> String {
    let mut parts = Vec::new();
    if has_self {
        parts.push("_ct.c_void_p".to_owned());
    }
    for p in params {
        match &p.ty {
            CppValType::StdVec { .. } => {
                parts.push("_ct.c_void_p".to_owned());
                parts.push("_ct.c_int64".to_owned());
            }
            other => parts.push(ctypes_type_for(other, false).to_owned()),
        }
    }
    parts.join(", ")
}

fn ctypes_arg_exprs(has_self: bool, params: &[BoundCppParam], vars: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    if has_self {
        out.push("self._ptr".to_owned());
    }
    for (p, vname) in params.iter().zip(vars.iter()) {
        match &p.ty {
            CppValType::ClassObj { .. } => out.push(format!("{vname}._ptr")),
            CppValType::Str(_) => out.push(format!("_cstr({vname})")),
            CppValType::StdVec { elem, .. } => {
                out.push(format!("_buf({vname}, {})", ctypes_vec_elem_ct(*elem)));
                out.push(format!("len({vname})"));
            }
            CppValType::RawBuf(tok) => {
                let ct = match tok {
                    NativeToken::BufF64 => "_ct.c_double",
                    NativeToken::BufF32 => "_ct.c_float",
                    NativeToken::BufI64 => "_ct.c_int64",
                    NativeToken::BufI32 => "_ct.c_int",
                    _ => "_ct.c_ubyte",
                };
                out.push(format!("_buf({vname}, {ct})"));
            }
            _ => out.push(vname.clone()),
        }
    }
    out
}

fn emit_ctypes_return_expr(
    out: &mut String,
    indent: &str,
    fn_var: &str,
    arg_exprs: &[String],
    ret: &CppValType,
) {
    let call = format!("{fn_var}({})", arg_exprs.join(", "));
    match ret {
        CppValType::Void => {
            let _ = writeln!(out, "{indent}{call}");
        }
        CppValType::Scalar(_)
        | CppValType::Enum { .. }
        | CppValType::RawPtr
        | CppValType::RawBuf(_) => {
            let _ = writeln!(out, "{indent}return {call}");
        }
        CppValType::Str(_) => {
            let _ = writeln!(out, "{indent}_r = {call}");
            let _ = writeln!(
                out,
                "{indent}return _r.decode() if isinstance(_r, bytes) else (_r if _r is not None else \"\")"
            );
        }
        CppValType::StdVec { elem, .. } => {
            let tag = elem.tag();
            let _ = writeln!(out, "{indent}_n = {call}");
            let _ = writeln!(
                out,
                "{indent}return [_vec_get_{tag}(_i) for _i in range(_n)]"
            );
        }
        CppValType::ClassObj { py_name, pass, .. } => {
            let owned_py = if matches!(pass, ClassPass::ByVal) {
                "True"
            } else {
                "False"
            };
            let _ = writeln!(out, "{indent}_p = {call}");
            if matches!(pass, ClassPass::ByPtr | ClassPass::ByConstPtr) {
                let _ = writeln!(
                    out,
                    "{indent}return None if not _p else {py_name}._from_ptr(_p, {owned_py})"
                );
            } else {
                let _ = writeln!(out, "{indent}return {py_name}._from_ptr(_p, {owned_py})");
            }
        }
    }
}

fn emit_ctypes_cpp_module(
    module: &str,
    shim_lib: &str,
    enums: &[BoundCppEnum],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen --c++` for module `{module}` (ctypes reference). Do not edit."
    );
    out.push_str("import ctypes as _ct\n\n");
    let _ = writeln!(
        out,
        "_lib = _ct.CDLL({})\n",
        crate::py_str_literal(shim_lib)
    );
    out.push_str(
        "def _buf(obj, ct):\n\
         \x20   if obj is None:\n\
         \x20       return None\n\
         \x20   if isinstance(obj, bytes):\n\
         \x20       return _ct.create_string_buffer(obj, len(obj))\n\
         \x20   if isinstance(obj, list):\n\
         \x20       return (ct * len(obj))(*obj)\n\
         \x20   mv = memoryview(obj)\n\
         \x20   count = mv.nbytes // _ct.sizeof(ct)\n\
         \x20   if mv.readonly:\n\
         \x20       return (ct * count).from_buffer_copy(obj)\n\
         \x20   return (ct * count).from_buffer(obj)\n\n\
         def _cstr(obj):\n\
         \x20   return obj.encode() if isinstance(obj, str) else obj\n\n",
    );

    for elem in [
        VecElem::F64,
        VecElem::F32,
        VecElem::I64,
        VecElem::I32,
        VecElem::U8,
    ] {
        let tag = elem.tag();
        let ct = ctypes_vec_elem_ct(elem);
        let _ = writeln!(out, "_vec_get_{tag} = _lib.__pyc_tls_vec_{tag}_get");
        let _ = writeln!(out, "_vec_get_{tag}.argtypes = [_ct.c_int64]");
        let _ = writeln!(out, "_vec_get_{tag}.restype = {ct}");
    }
    out.push('\n');

    // Declare all shim C functions upfront
    let mut declare_fn = |sym: &str, has_self: bool, params: &[BoundCppParam], ret: &CppValType| {
        let _ = writeln!(out, "_f_{sym} = _lib.{sym}");
        let _ = writeln!(
            out,
            "_f_{sym}.argtypes = [{}]",
            emit_ctypes_argtypes(has_self, params)
        );
        let _ = writeln!(out, "_f_{sym}.restype = {}", ctypes_type_for(ret, true));
    };

    for cls in classes {
        declare_fn(&cls.drop_sym, true, &[], &CppValType::Void);
        for c in &cls.ctors {
            declare_fn(&c.shim_sym, false, &c.params, &c.ret);
        }
        for f in &cls.fields {
            declare_fn(&f.get_sym, true, &[], &f.ty);
            if let Some(ss) = &f.set_sym {
                let p = BoundCppParam {
                    name: "val".to_owned(),
                    ty: f.ty.clone(),
                    default_expr: None,
                };
                declare_fn(ss, true, &[p], &CppValType::Void);
            }
        }
        for ovs in cls.methods.values() {
            for m in ovs {
                declare_fn(&m.shim_sym, !m.is_static, &m.params, &m.ret);
            }
        }
    }
    for ovs in free_fns.values() {
        for f in ovs {
            declare_fn(&f.shim_sym, false, &f.params, &f.ret);
        }
    }
    out.push('\n');

    // Enums
    for en in enums {
        let _ = writeln!(out, "class {}:", en.py_name);
        for (vname, val) in &en.variants {
            let _ = writeln!(out, "    {vname} = {val}");
        }
        out.push('\n');
        if !en.is_scoped {
            for (vname, val) in &en.variants {
                let _ = writeln!(out, "{vname} = {val}");
            }
            out.push('\n');
        }
    }

    // Classes
    for cls in classes {
        let base_clause = cls
            .base_py_name
            .as_deref()
            .map_or_else(String::new, |b| format!("({b})"));
        let _ = writeln!(out, "class {}{base_clause}:", cls.py_name);
        let _ = writeln!(out, "    @classmethod");
        let _ = writeln!(out, "    def _from_ptr(cls, ptr, owned=True):");
        let _ = writeln!(out, "        obj = cls.__new__(cls)");
        let _ = writeln!(out, "        obj._ptr = ptr");
        let _ = writeln!(out, "        obj._owned = owned");
        let _ = writeln!(out, "        return obj\n");

        if cls.is_abstract || cls.ctors.is_empty() {
            let _ = writeln!(out, "    def __init__(self):");
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            let _ = writeln!(
                out,
                "        raise TypeError(\"C++ class '{}' cannot be directly instantiated\")\n",
                cls.cpp_qualified
            );
        } else if cls.ctors.len() == 1 {
            let c = &cls.ctors[0];
            let ps = format_py_param_sig(&c.params, true);
            let _ = writeln!(out, "    def __init__({ps}):");
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            let vars: Vec<String> = c.params.iter().map(|p| p.name.clone()).collect();
            let aexpr = ctypes_arg_exprs(false, &c.params, &vars);
            let _ = writeln!(
                out,
                "        self._ptr = _f_{}({})",
                c.shim_sym,
                aexpr.join(", ")
            );
            let _ = writeln!(out, "        self._owned = True\n");
        } else {
            let _ = writeln!(out, "    def __init__(self, *_args):");
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            emit_ctypes_overloaded_body(&mut out, "        ", false, &cls.ctors, true);
            out.push('\n');
        }

        let _ = writeln!(out, "    def close(self):");
        let _ = writeln!(out, "        if self._owned and self._ptr:");
        let _ = writeln!(out, "            _p = self._ptr");
        let _ = writeln!(out, "            self._ptr = 0");
        let _ = writeln!(out, "            _f_{}(_p)\n", cls.drop_sym);
        let _ = writeln!(out, "    def __del__(self):");
        let _ = writeln!(out, "        self.close()\n");
        let _ = writeln!(out, "    def __enter__(self):");
        let _ = writeln!(out, "        return self\n");
        let _ = writeln!(out, "    def __exit__(self, exc_type, exc_val, exc_tb):");
        let _ = writeln!(out, "        self.close()");
        let _ = writeln!(out, "        return False\n");

        for f in &cls.fields {
            let _ = writeln!(out, "    @property");
            let _ = writeln!(out, "    def {}(self):", f.py_name);
            emit_ctypes_return_expr(
                &mut out,
                "        ",
                &format!("_f_{}", f.get_sym),
                &["self._ptr".to_owned()],
                &f.ty,
            );
            out.push('\n');
            if let Some(ss) = &f.set_sym {
                let p = BoundCppParam {
                    name: "val".to_owned(),
                    ty: f.ty.clone(),
                    default_expr: None,
                };
                let aexpr = ctypes_arg_exprs(true, &[p], &["val".to_owned()]);
                let _ = writeln!(out, "    @{}.setter", f.py_name);
                let _ = writeln!(out, "    def {}(self, val):", f.py_name);
                emit_ctypes_return_expr(
                    &mut out,
                    "        ",
                    &format!("_f_{ss}"),
                    &aexpr,
                    &CppValType::Void,
                );
                out.push('\n');
            }
        }

        for (mname, overloads) in &cls.methods {
            let all_static = overloads.iter().all(|m| m.is_static);
            if overloads.len() == 1 {
                let m = &overloads[0];
                if m.is_static {
                    let _ = writeln!(out, "    @staticmethod");
                }
                let ps = format_py_param_sig(&m.params, !m.is_static);
                let _ = writeln!(out, "    def {mname}({ps}):");
                let vars: Vec<String> = m.params.iter().map(|p| p.name.clone()).collect();
                let aexpr = ctypes_arg_exprs(!m.is_static, &m.params, &vars);
                emit_ctypes_return_expr(
                    &mut out,
                    "        ",
                    &format!("_f_{}", m.shim_sym),
                    &aexpr,
                    &m.ret,
                );
                out.push('\n');
            } else {
                if all_static {
                    let _ = writeln!(out, "    @staticmethod");
                    let _ = writeln!(out, "    def {mname}(*_args):");
                } else {
                    let _ = writeln!(out, "    def {mname}(self, *_args):");
                }
                emit_ctypes_overloaded_body(&mut out, "        ", !all_static, overloads, false);
                out.push('\n');
            }
        }
        out.push('\n');
    }

    let mut emitted_top_fns: BTreeSet<String> = BTreeSet::new();
    for ((ns, fname), overloads) in free_fns {
        let unique_name = if !emitted_top_fns.contains(fname) {
            fname.clone()
        } else {
            format!("{}_{fname}", ns.join("_"))
        };
        emitted_top_fns.insert(unique_name.clone());
        if overloads.len() == 1 {
            let f = &overloads[0];
            let ps = format_py_param_sig(&f.params, false);
            let _ = writeln!(out, "def {unique_name}({ps}):");
            let vars: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            let aexpr = ctypes_arg_exprs(false, &f.params, &vars);
            emit_ctypes_return_expr(
                &mut out,
                "    ",
                &format!("_f_{}", f.shim_sym),
                &aexpr,
                &f.ret,
            );
            out.push('\n');
        } else {
            let _ = writeln!(out, "def {unique_name}(*_args):");
            emit_ctypes_overloaded_body(&mut out, "    ", false, overloads, false);
            out.push('\n');
        }
    }

    emit_namespace_containers(&mut out, enums, classes, free_fns);
    out
}

fn emit_ctypes_overloaded_body(
    out: &mut String,
    indent: &str,
    has_self: bool,
    overloads: &[BoundCppCallable],
    is_ctor: bool,
) {
    let mut sorted: Vec<&BoundCppCallable> = overloads.iter().collect();
    sorted.sort_by(|a, b| {
        let ra: u32 = a
            .params
            .iter()
            .map(|p| u32::from(p.ty.overload_rank()))
            .sum();
        let rb: u32 = b
            .params
            .iter()
            .map(|p| u32::from(p.ty.overload_rank()))
            .sum();
        a.params
            .len()
            .cmp(&b.params.len())
            .then_with(|| rb.cmp(&ra))
    });
    let mut arity_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for ov in &sorted {
        *arity_counts.entry(ov.params.len()).or_insert(0) += 1;
    }
    let mut first = true;
    for ov in &sorted {
        let k = ov.params.len();
        let kw = if first { "if" } else { "elif" };
        first = false;
        let shared = arity_counts.get(&k).copied().unwrap_or(1) > 1;
        let cond = if !shared {
            format!("len(_args) == {k}")
        } else {
            let mut checks = vec![format!("len(_args) == {k}")];
            for (idx, p) in ov.params.iter().enumerate() {
                checks.push(p.ty.py_type_check(&format!("_args[{idx}]")));
            }
            checks.join(" and ")
        };
        let _ = writeln!(out, "{indent}{kw} {cond}:");
        let vars: Vec<String> = (0..k).map(|idx| format!("_args[{idx}]")).collect();
        let aexpr = ctypes_arg_exprs(has_self, &ov.params, &vars);
        let inner = format!("{indent}    ");
        if is_ctor {
            let _ = writeln!(
                out,
                "{inner}self._ptr = _f_{}({})",
                ov.shim_sym,
                aexpr.join(", ")
            );
            let _ = writeln!(out, "{inner}self._owned = True");
            let _ = writeln!(out, "{inner}return");
        } else {
            emit_ctypes_return_expr(out, &inner, &format!("_f_{}", ov.shim_sym), &aexpr, &ov.ret);
        }
    }
    for ov in &sorted {
        let k = ov.params.len();
        if arity_counts.get(&k).copied().unwrap_or(1) > 1
            && ov.params.iter().any(|p| {
                matches!(
                    p.ty,
                    CppValType::Scalar(NativeToken::F32 | NativeToken::F64)
                )
            })
        {
            let mut checks = vec![format!("len(_args) == {k}")];
            for (idx, p) in ov.params.iter().enumerate() {
                if matches!(
                    p.ty,
                    CppValType::Scalar(NativeToken::F32 | NativeToken::F64)
                ) {
                    checks.push(format!("isinstance(_args[{idx}], (int, float))"));
                } else {
                    checks.push(p.ty.py_type_check(&format!("_args[{idx}]")));
                }
            }
            let _ = writeln!(out, "{indent}elif {}:", checks.join(" and "));
            let vars: Vec<String> = (0..k).map(|idx| format!("_args[{idx}]")).collect();
            let aexpr = ctypes_arg_exprs(has_self, &ov.params, &vars);
            let inner = format!("{indent}    ");
            if is_ctor {
                let _ = writeln!(
                    out,
                    "{inner}self._ptr = _f_{}({})",
                    ov.shim_sym,
                    aexpr.join(", ")
                );
                let _ = writeln!(out, "{inner}self._owned = True");
                let _ = writeln!(out, "{inner}return");
            } else {
                emit_ctypes_return_expr(
                    out,
                    &inner,
                    &format!("_f_{}", ov.shim_sym),
                    &aexpr,
                    &ov.ret,
                );
            }
        }
    }
    let _ = writeln!(out, "{indent}else:");
    let _ = writeln!(
        out,
        "{indent}    raise TypeError(\"no matching C++ overload for arguments\")"
    );
}

fn emit_cpp_pyi(
    module: &str,
    enums: &[BoundCppEnum],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen --c++` for module `{module}`. Do not edit."
    );
    out.push_str("import array\nfrom typing import overload\n\n");
    out.push_str("_Buffer = bytes | bytearray | memoryview | array.array | list\n\n");

    for en in enums {
        let _ = writeln!(out, "class {}:", en.py_name);
        for (vname, val) in &en.variants {
            let _ = writeln!(out, "    {vname}: int = {val}");
        }
        out.push('\n');
    }

    for cls in classes {
        let base_clause = cls
            .base_py_name
            .as_deref()
            .map_or_else(String::new, |b| format!("({b})"));
        let _ = writeln!(out, "class {}{base_clause}:", cls.py_name);
        emit_doc_line(&mut out, "    ", cls.doc.as_deref());
        let multi_ctor = cls.ctors.len() > 1;
        for c in &cls.ctors {
            if multi_ctor {
                let _ = writeln!(out, "    @overload");
            }
            let ps: Vec<String> = std::iter::once("self".to_owned())
                .chain(c.params.iter().map(|p| {
                    let ann = p.ty.py_annotation(false);
                    match &p.default_expr {
                        Some(d) => format!("{}: {ann} = {d}", p.name),
                        None => format!("{}: {ann}", p.name),
                    }
                }))
                .collect();
            let _ = writeln!(out, "    def __init__({}) -> None: ...", ps.join(", "));
        }
        let _ = writeln!(out, "    def close(self) -> None: ...");
        let _ = writeln!(out, "    def __enter__(self) -> {}: ...", cls.py_name);
        let _ = writeln!(
            out,
            "    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool: ..."
        );
        for f in &cls.fields {
            let ann = f.ty.py_annotation(true);
            let _ = writeln!(out, "    @property");
            let _ = writeln!(out, "    def {}(self) -> {ann}: ...", f.py_name);
            if !f.is_const {
                let _ = writeln!(out, "    @{}.setter", f.py_name);
                let _ = writeln!(out, "    def {}(self, val: {ann}) -> None: ...", f.py_name);
            }
        }
        for (mname, overloads) in &cls.methods {
            let multi = overloads.len() > 1;
            for m in overloads {
                if multi {
                    let _ = writeln!(out, "    @overload");
                }
                if m.is_static {
                    let _ = writeln!(out, "    @staticmethod");
                }
                let mut ps = Vec::new();
                if !m.is_static {
                    ps.push("self".to_owned());
                }
                for p in &m.params {
                    let ann = p.ty.py_annotation(false);
                    match &p.default_expr {
                        Some(d) => ps.push(format!("{}: {ann} = {d}", p.name)),
                        None => ps.push(format!("{}: {ann}", p.name)),
                    }
                }
                let ret_ann = m
                    .return_ann_override
                    .clone()
                    .unwrap_or_else(|| m.ret.py_annotation(true));
                let _ = writeln!(out, "    def {mname}({}) -> {ret_ann}: ...", ps.join(", "));
            }
        }
        out.push('\n');
    }

    for ((_, fname), overloads) in free_fns {
        let multi = overloads.len() > 1;
        for f in overloads {
            if multi {
                let _ = writeln!(out, "@overload");
            }
            let ps: Vec<String> = f
                .params
                .iter()
                .map(|p| {
                    let ann = p.ty.py_annotation(false);
                    match &p.default_expr {
                        Some(d) => format!("{}: {ann} = {d}", p.name),
                        None => format!("{}: {ann}", p.name),
                    }
                })
                .collect();
            let ret_ann = f
                .return_ann_override
                .clone()
                .unwrap_or_else(|| f.ret.py_annotation(true));
            let _ = writeln!(out, "def {fname}({}) -> {ret_ann}: ...", ps.join(", "));
        }
    }
    out
}

/// Topologically orders C++ classes so every base class precedes its derived classes.
fn sort_classes_topologically(raw: &[RawCppClass]) -> Vec<RawCppClass> {
    let mut remaining: Vec<RawCppClass> = raw.to_vec();
    let mut emitted: BTreeSet<String> = BTreeSet::new();
    let mut ordered: Vec<RawCppClass> = Vec::with_capacity(raw.len());
    let all_names: BTreeSet<String> = raw.iter().map(|c| c.cpp_qualified.clone()).collect();

    while !remaining.is_empty() {
        let mut progressed = false;
        let mut next = Vec::new();
        for cls in remaining {
            let bases_ready = cls
                .bases
                .iter()
                .all(|b| !all_names.contains(b) || emitted.contains(b));
            if bases_ready {
                emitted.insert(cls.cpp_qualified.clone());
                ordered.push(cls);
                progressed = true;
            } else {
                next.push(cls);
            }
        }
        if !progressed {
            ordered.extend(next);
            break;
        }
        remaining = next;
    }
    ordered
}

/// Compiles a generated `<module>_shim.cpp` into a shared library linking the target C++ library.
pub fn compile_cpp_shim(
    shim_cpp: &Path,
    out_so: &Path,
    opts: &BindgenOptions,
) -> Result<(), String> {
    let std_flag = format!("-std={}", opts.cpp_std.as_deref().unwrap_or("c++17"));
    let mut cmd = Command::new("c++");
    cmd.arg(&std_flag)
        .arg("-O3")
        .arg("-shared")
        .arg("-fPIC")
        .arg(shim_cpp)
        .arg("-o")
        .arg(out_so);
    for dir in &opts.include_dirs {
        cmd.arg(format!("-I{}", dir.display()));
    }
    for d in &opts.defines {
        cmd.arg(format!("-D{d}"));
    }
    if !opts.library.is_empty() {
        let lib_path = Path::new(&opts.library);
        if lib_path.is_file() {
            cmd.arg(lib_path);
            if let Some(parent) = lib_path.parent() {
                cmd.arg(format!("-Wl,-rpath,{}", parent.display()));
            }
        } else if opts.library.contains('/') || opts.library.contains(".so") {
            cmd.arg(&opts.library);
        } else {
            cmd.arg(format!("-l{}", opts.library));
        }
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to invoke c++ compiler for shim: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "c++ shim compilation failed (exit {:?}):\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

/// Generates full C++17/20 bindings (shim `.cpp`, optional compiled `.so`, `pyc` module,
/// `ctypes` reference module, and `.pyi` stub) for the configured headers.
pub fn generate_cpp_bindings(opts: &BindgenOptions) -> Result<GeneratedCppBindings, String> {
    if opts.headers.is_empty() {
        return Err("no header files given".into());
    }
    let module = sanitize_ident(&opts.module_name, "cpp_bindings");
    let std_name = opts.cpp_std.as_deref().unwrap_or("c++17");

    let mut clang_args: Vec<String> = vec!["-x".into(), "c++".into(), format!("-std={std_name}")];
    for dir in &opts.include_dirs {
        clang_args.push(format!("-I{}", dir.display()));
    }
    for d in &opts.defines {
        clang_args.push(format!("-D{d}"));
    }

    for h in &opts.headers {
        if !h.is_file() {
            return Err(format!("header not found: {}", h.display()));
        }
    }

    // Ingest optional `.pyi` and Argument Clinic metadata files.
    let mut stubs = StubMetadata::default();
    for sf in &opts.stub_files {
        stubs.merge(ingest_stub_file(sf)?);
    }

    let parsed = parse_cpp_headers(
        &opts.headers,
        &clang_args,
        opts.follow_includes,
        &opts.instantiations,
    )?;

    let ordered_raw = sort_classes_topologically(&parsed.classes);

    // Register every discovered class/struct/template so parameters and returns can reference them.
    let mut known_classes: BTreeMap<String, String> = BTreeMap::new();
    let mut used_py_names: BTreeSet<String> = BTreeSet::new();
    let mut py_name_for_qual: BTreeMap<String, String> = BTreeMap::new();
    for raw_cls in &ordered_raw {
        let mut py_name = sanitize_ident(&raw_cls.name, "CppClass");
        while used_py_names.contains(&py_name) {
            py_name.push('_');
        }
        used_py_names.insert(py_name.clone());
        known_classes.insert(raw_cls.cpp_qualified.clone(), py_name.clone());
        if !raw_cls.namespace.is_empty() {
            known_classes
                .entry(raw_cls.name.clone())
                .or_insert_with(|| py_name.clone());
        }
        py_name_for_qual.insert(raw_cls.cpp_qualified.clone(), py_name);
    }

    let mut skipped: Vec<SkippedFunction> = Vec::new();
    let mut bound_enums: Vec<BoundCppEnum> = Vec::new();
    for raw_en in &parsed.enums {
        let ename = if raw_en.name.is_empty() {
            "Enum".to_owned()
        } else {
            sanitize_ident(&raw_en.name, "Enum")
        };
        bound_enums.push(BoundCppEnum {
            namespace: raw_en.namespace.clone(),
            py_name: ename,
            is_scoped: raw_en.is_scoped,
            variants: raw_en.variants.clone(),
        });
    }

    let mut bound_classes: Vec<BoundCppClass> = Vec::new();
    for raw_cls in &ordered_raw {
        if !opts.only.is_empty()
            && !opts.only.contains(&raw_cls.name)
            && !opts.only.contains(&raw_cls.cpp_qualified)
        {
            continue;
        }
        let py_name = py_name_for_qual
            .get(&raw_cls.cpp_qualified)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&raw_cls.name, "CppClass"));
        let c_id = c_ident(&raw_cls.cpp_qualified);
        let drop_sym = format!("__pyc_cpp_{c_id}_drop");
        let base_py_name = raw_cls
            .bases
            .first()
            .and_then(|b| py_name_for_qual.get(b).cloned());

        // Bind public fields first so POD aggregate ctors know which fields are bindable.
        let mut fields: Vec<BoundCppField> = Vec::new();
        for rf in &raw_cls.fields {
            match map_cpp_type(&rf.ty, true, &known_classes) {
                Ok(ty) => {
                    let fpy = sanitize_ident(&rf.name, "field_");
                    let get_sym = format!("__pyc_cpp_{c_id}_get_{}", c_ident(&rf.name));
                    let set_sym = if rf.is_const {
                        None
                    } else {
                        Some(format!("__pyc_cpp_{c_id}_set_{}", c_ident(&rf.name)))
                    };
                    fields.push(BoundCppField {
                        py_name: fpy,
                        cpp_name: rf.name.clone(),
                        ty,
                        is_const: rf.is_const,
                        get_sym,
                        set_sym,
                    });
                }
                Err(reason) => skipped.push(SkippedFunction {
                    name: format!("{}::{}", raw_cls.cpp_qualified, rf.name),
                    reason,
                }),
            }
        }

        // Bind constructors
        let mut ctors: Vec<BoundCppCallable> = Vec::new();
        if !raw_cls.is_abstract {
            for (idx, rc) in raw_cls.constructors.iter().enumerate() {
                match bind_cpp_ctor(
                    &c_id,
                    &raw_cls.cpp_qualified,
                    &py_name,
                    rc,
                    idx,
                    &known_classes,
                    &stubs,
                ) {
                    Ok(c) => ctors.push(c),
                    Err(reason) => skipped.push(SkippedFunction {
                        name: format!("{}::{}", raw_cls.cpp_qualified, raw_cls.name),
                        reason,
                    }),
                }
            }
            if !raw_cls.has_user_ctor && ctors.is_empty() {
                // Default 0-arg constructor
                ctors.push(BoundCppCallable {
                    shim_sym: format!("__pyc_cpp_{c_id}_new_0"),
                    cpp_call_target: raw_cls.cpp_qualified.clone(),
                    is_static: true,
                    is_const: false,
                    params: Vec::new(),
                    ret: CppValType::ClassObj {
                        cpp_qual: raw_cls.cpp_qualified.clone(),
                        py_name: py_name.clone(),
                        pass: ClassPass::ByVal,
                    },
                    doc: None,
                    return_ann_override: None,
                });
                // POD aggregate constructor if struct has bindable public fields
                if raw_cls.is_struct
                    && !fields.is_empty()
                    && fields.len() == raw_cls.fields.len()
                    && raw_cls.bases.is_empty()
                {
                    let pod_params: Vec<BoundCppParam> = fields
                        .iter()
                        .map(|f| BoundCppParam {
                            name: f.py_name.clone(),
                            ty: f.ty.clone(),
                            default_expr: None,
                        })
                        .collect();
                    ctors.push(BoundCppCallable {
                        shim_sym: format!("__pyc_cpp_{c_id}_new_1"),
                        cpp_call_target: raw_cls.cpp_qualified.clone(),
                        is_static: true,
                        is_const: false,
                        params: pod_params,
                        ret: CppValType::ClassObj {
                            cpp_qual: raw_cls.cpp_qualified.clone(),
                            py_name: py_name.clone(),
                            pass: ClassPass::ByVal,
                        },
                        doc: Some("__pyc_pod_aggregate__".to_owned()),
                        return_ann_override: None,
                    });
                }
            }
        }

        // Bind public methods (grouping overloads by Python name)
        let mut methods: BTreeMap<String, Vec<BoundCppCallable>> = BTreeMap::new();
        for rm in &raw_cls.methods {
            let mkey = sanitize_ident(&rm.name, "method_");
            let ov_idx = methods.get(&mkey).map_or(0, Vec::len);
            match bind_cpp_method(
                &c_id,
                &raw_cls.cpp_qualified,
                &py_name,
                rm,
                ov_idx,
                &known_classes,
                &stubs,
            ) {
                Ok(bm) => methods.entry(mkey).or_default().push(bm),
                Err(reason) => skipped.push(SkippedFunction {
                    name: format!("{}::{}", raw_cls.cpp_qualified, rm.name),
                    reason,
                }),
            }
        }

        let doc = (!raw_cls.doc.is_empty()).then(|| raw_cls.doc.clone());
        bound_classes.push(BoundCppClass {
            namespace: raw_cls.namespace.clone(),
            py_name,
            cpp_qualified: raw_cls.cpp_qualified.clone(),
            base_py_name,
            is_abstract: raw_cls.is_abstract,
            is_struct: raw_cls.is_struct,
            has_public_dtor: raw_cls.has_public_dtor,
            drop_sym,
            ctors,
            methods,
            fields,
            doc,
        });
    }

    // Bind free / namespaced functions
    let mut free_fns: BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>> = BTreeMap::new();
    for rf in &parsed.functions {
        if !opts.only.is_empty()
            && !opts.only.contains(&rf.name)
            && !opts.only.contains(&rf.cpp_qualified)
        {
            continue;
        }
        if let Some(prefix) = &opts.prefix
            && !rf.name.starts_with(prefix.as_str())
        {
            continue;
        }
        let fkey = (rf.namespace.clone(), sanitize_ident(&rf.name, "fn_"));
        let ov_idx = free_fns.get(&fkey).map_or(0, Vec::len);
        match bind_cpp_free_fn(rf, ov_idx, &known_classes, &stubs) {
            Ok(bf) => free_fns.entry(fkey).or_default().push(bf),
            Err(reason) => skipped.push(SkippedFunction {
                name: rf.cpp_qualified.clone(),
                reason,
            }),
        }
    }

    if bound_classes.is_empty() && bound_enums.is_empty() && free_fns.is_empty() {
        let detail = if parsed.errors.is_empty() {
            "no bindable C++ classes, enums, or functions found".to_owned()
        } else {
            format!(
                "no bindable C++ declarations; clang errors: {}",
                parsed.errors.join("; ")
            )
        };
        return Err(detail);
    }

    let shim_cpp_src = emit_shim_cpp(&opts.headers, &bound_classes, &free_fns);

    // Compile the C++ shim `.so` automatically if `shim_out_dir` was supplied.
    let (shim_lib_spec, shim_so_path) = if let Some(dir) = &opts.shim_out_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create shim dir {}: {e}", dir.display()))?;
        let shim_cpp_path = dir.join(format!("{module}_shim.cpp"));
        let so_path = dir.join(format!("lib{module}_shim.so"));
        fs::write(&shim_cpp_path, &shim_cpp_src)
            .map_err(|e| format!("failed to write {}: {e}", shim_cpp_path.display()))?;
        compile_cpp_shim(&shim_cpp_path, &so_path, opts)?;
        let canon = fs::canonicalize(&so_path).unwrap_or_else(|_| so_path.clone());
        (canon.to_string_lossy().into_owned(), Some(canon))
    } else {
        (resolve_library(&format!("{module}_shim")), None)
    };

    let pyc_module_src = emit_pyc_cpp_module(
        &module,
        &shim_lib_spec,
        &bound_enums,
        &bound_classes,
        &free_fns,
    );
    let ctypes_module_src = emit_ctypes_cpp_module(
        &module,
        &shim_lib_spec,
        &bound_enums,
        &bound_classes,
        &free_fns,
    );
    let pyi_src = emit_cpp_pyi(&module, &bound_enums, &bound_classes, &free_fns);

    Ok(GeneratedCppBindings {
        classes: bound_classes.iter().map(|c| c.py_name.clone()).collect(),
        enums: bound_enums.iter().map(|e| e.py_name.clone()).collect(),
        functions: free_fns.keys().map(|(_, n)| n.clone()).collect(),
        skipped,
        warnings: parsed.errors,
        shim_cpp_src,
        shim_so_path,
        pyc_module_src,
        ctypes_module_src,
        pyi_src,
    })
}
