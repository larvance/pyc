//! `pyc-bindgen`: native C/C++ binding generator.
//!
//! Parses C (and `extern "C"` C++) headers with libclang and emits three artifacts per library:
//!
//! 1. a **pyc-native stub module** whose wrappers lower to the `__pyc_native__` compiler intrinsic
//!    (a direct unboxed call through the platform C ABI, with no libffi, no argument tuple and no
//!    boxing on the hot path),
//! 2. a **ctypes reference module** with identical names and semantics, usable by CPython for
//!    differential testing and as a portable fallback,
//! 3. a **`.pyi` type stub** describing the public surface.
//!
//! The signature token vocabulary shared with the compiler (`pyc_ir::NativeTy`) is:
//! `void bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 ptr cstr buf_u8 buf_i32 buf_i64 buf_f32
//! buf_f64`.

#![deny(unsafe_code)]

mod clang;
pub mod cpp_emit;
pub mod stub_ingest;

pub use clang::{AstFile, AstNode, RawTypeInfo, parse_function_definitions};
pub use cpp_emit::{GeneratedCppBindings, compile_cpp_shim, generate_cpp_bindings};
pub use stub_ingest::{
    StubFuncMeta, StubMetadata, StubParamMeta, ingest_stub_file, parse_clinic_str, parse_pyi_str,
};

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use clang::{RawFunction, RawType};

const KIND_BOOL: i32 = 3;
const KIND_CHAR_U: i32 = 4;
const KIND_UCHAR: i32 = 5;
const KIND_USHORT: i32 = 8;
const KIND_UINT: i32 = 9;
const KIND_ULONG: i32 = 10;
const KIND_ULONGLONG: i32 = 11;
const KIND_CHAR_S: i32 = 13;
const KIND_SCHAR: i32 = 14;
const KIND_SHORT: i32 = 16;
const KIND_INT: i32 = 17;
const KIND_LONG: i32 = 18;
const KIND_LONGLONG: i32 = 19;
const KIND_FLOAT: i32 = 21;
const KIND_DOUBLE: i32 = 22;
const KIND_POINTER: i32 = 101;
const KIND_ENUM: i32 = 106;

/// A native ABI token understood by the `__pyc_native__` intrinsic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeToken {
    /// No value.
    Void,
    /// C `_Bool` / `bool`.
    Bool,
    /// Signed 8-bit integer.
    I8,
    /// Signed 16-bit integer.
    I16,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer.
    U64,
    /// 32-bit float.
    F32,
    /// 64-bit float.
    F64,
    /// Opaque pointer carried as an integer address.
    Ptr,
    /// NUL-terminated string (`str`/`bytes` in, `str` out).
    Cstr,
    /// Contiguous byte buffer.
    BufU8,
    /// Contiguous 32-bit integer buffer.
    BufI32,
    /// Contiguous 64-bit integer buffer.
    BufI64,
    /// Contiguous `float` buffer.
    BufF32,
    /// Contiguous `double` buffer.
    BufF64,
}

impl NativeToken {
    /// The textual token used in `__pyc_native__` signatures.
    pub fn name(self) -> &'static str {
        match self {
            NativeToken::Void => "void",
            NativeToken::Bool => "bool",
            NativeToken::I8 => "i8",
            NativeToken::I16 => "i16",
            NativeToken::I32 => "i32",
            NativeToken::I64 => "i64",
            NativeToken::U8 => "u8",
            NativeToken::U16 => "u16",
            NativeToken::U32 => "u32",
            NativeToken::U64 => "u64",
            NativeToken::F32 => "f32",
            NativeToken::F64 => "f64",
            NativeToken::Ptr => "ptr",
            NativeToken::Cstr => "cstr",
            NativeToken::BufU8 => "buf_u8",
            NativeToken::BufI32 => "buf_i32",
            NativeToken::BufI64 => "buf_i64",
            NativeToken::BufF32 => "buf_f32",
            NativeToken::BufF64 => "buf_f64",
        }
    }

    fn ctypes(self) -> &'static str {
        match self {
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
            NativeToken::Ptr
            | NativeToken::BufU8
            | NativeToken::BufI32
            | NativeToken::BufI64
            | NativeToken::BufF32
            | NativeToken::BufF64 => "_ct.c_void_p",
            NativeToken::Cstr => "_ct.c_char_p",
        }
    }

    fn buffer_element(self) -> Option<&'static str> {
        match self {
            NativeToken::BufU8 => Some("_ct.c_ubyte"),
            NativeToken::BufI32 => Some("_ct.c_int"),
            NativeToken::BufI64 => Some("_ct.c_int64"),
            NativeToken::BufF32 => Some("_ct.c_float"),
            NativeToken::BufF64 => Some("_ct.c_double"),
            _ => None,
        }
    }

    pub(crate) fn annotation(self, is_return: bool) -> &'static str {
        match self {
            NativeToken::Void => "None",
            NativeToken::Bool => "bool",
            NativeToken::I8
            | NativeToken::I16
            | NativeToken::I32
            | NativeToken::I64
            | NativeToken::U8
            | NativeToken::U16
            | NativeToken::U32
            | NativeToken::U64 => "int",
            NativeToken::F32 | NativeToken::F64 => "float",
            NativeToken::Ptr => "int | None",
            NativeToken::Cstr if is_return => "str | None",
            NativeToken::Cstr => "str | bytes",
            NativeToken::BufU8
            | NativeToken::BufI32
            | NativeToken::BufI64
            | NativeToken::BufF32
            | NativeToken::BufF64 => "_Buffer",
        }
    }
}

/// One parameter of a bound function.
#[derive(Debug, Clone)]
pub struct BoundParam {
    /// Sanitized Python parameter name.
    pub name: String,
    /// Native ABI token.
    pub token: NativeToken,
    /// Optional default expression from `.pyi`/Clinic metadata.
    pub default_expr: Option<String>,
}

/// A C function that was successfully mapped to a native ABI signature.
#[derive(Debug, Clone)]
pub struct BoundFunction {
    /// Exported C symbol.
    pub symbol: String,
    /// Python-visible function name (keyword-safe).
    pub py_name: String,
    /// Parameters in declaration order.
    pub params: Vec<BoundParam>,
    /// Return token.
    pub ret: NativeToken,
    /// Original C declaration text (for comments).
    pub c_decl: String,
    /// Optional docstring enriched from `.pyi`/Clinic metadata.
    pub doc: Option<String>,
    /// Optional `(buf_param, len_param)` correlation pairs.
    pub buffer_len_pairs: Vec<(String, String)>,
}

impl BoundFunction {
    /// The `__pyc_native__` signature string, e.g. `i32,f64->f64`.
    pub fn signature(&self) -> String {
        let params: Vec<&str> = self.params.iter().map(|p| p.token.name()).collect();
        format!("{}->{}", params.join(","), self.ret.name())
    }
}

/// A declaration that could not be bound, with the reason.
#[derive(Debug, Clone)]
pub struct SkippedFunction {
    /// Declared name.
    pub name: String,
    /// Human-readable reason.
    pub reason: String,
}

/// Binding generation options.
#[derive(Debug, Clone, Default)]
pub struct BindgenOptions {
    /// Header files to parse.
    pub headers: Vec<PathBuf>,
    /// `-I` include directories.
    pub include_dirs: Vec<PathBuf>,
    /// `-D` macro definitions (`NAME` or `NAME=VALUE`).
    pub defines: Vec<String>,
    /// Shared library path or bare name (`z` becomes `libz.so`).
    pub library: String,
    /// Generated module name.
    pub module_name: String,
    /// Parse headers as C++ (`-x c++`).
    pub cplusplus: bool,
    /// Also bind declarations from headers included by the given headers (umbrella headers).
    pub follow_includes: bool,
    /// When non-empty, only these exact function/class names are bound.
    pub only: Vec<String>,
    /// When set, only functions whose name starts with this prefix are bound.
    pub prefix: Option<String>,
    /// Phase 37: C++ standard flag (e.g. `"c++17"`, `"c++20"`).
    pub cpp_std: Option<String>,
    /// Phase 37: Explicit C++ template instantiations (e.g. `"geom::RingBuf<double>"`).
    pub instantiations: Vec<String>,
    /// Phase 37: Optional `.pyi` or CPython Argument Clinic metadata files.
    pub stub_files: Vec<PathBuf>,
    /// Phase 37: Output directory for generated & compiled C++ shim `.cpp` / `.so`.
    pub shim_out_dir: Option<PathBuf>,
}

/// The generated binding artifacts.
#[derive(Debug, Clone)]
pub struct GeneratedBindings {
    /// Functions that were bound.
    pub functions: Vec<BoundFunction>,
    /// Declarations that were skipped.
    pub skipped: Vec<SkippedFunction>,
    /// Libclang error diagnostics that did not prevent generation.
    pub warnings: Vec<String>,
    /// Source of the pyc-native stub module.
    pub pyc_module_src: String,
    /// Source of the ctypes reference module.
    pub ctypes_module_src: String,
    /// Source of the `.pyi` stub.
    pub pyi_src: String,
}

/// Resolves a library spec to the string passed to `dlopen`.
pub fn resolve_library(spec: &str) -> String {
    if spec.contains('/') || spec.contains(".so") || spec.contains(".dylib") {
        spec.to_owned()
    } else {
        format!("lib{spec}.so")
    }
}

/// Maps a canonical libclang scalar (`CXTypeKind`, size in bytes) to its native ABI token.
pub fn scalar_token(kind: i32, size: i64) -> Option<NativeToken> {
    match kind {
        KIND_FLOAT => Some(NativeToken::F32),
        KIND_DOUBLE => Some(NativeToken::F64),
        KIND_BOOL => Some(NativeToken::Bool),
        _ => int_token(kind, size),
    }
}

fn int_token(kind: i32, size: i64) -> Option<NativeToken> {
    let signed = matches!(
        kind,
        KIND_CHAR_S | KIND_SCHAR | KIND_SHORT | KIND_INT | KIND_LONG | KIND_LONGLONG | KIND_ENUM
    );
    let unsigned = matches!(
        kind,
        KIND_CHAR_U | KIND_UCHAR | KIND_USHORT | KIND_UINT | KIND_ULONG | KIND_ULONGLONG
    );
    if !signed && !unsigned {
        return None;
    }
    Some(match (signed, size) {
        (true, 1) => NativeToken::I8,
        (true, 2) => NativeToken::I16,
        (true, 4) => NativeToken::I32,
        (true, 8) => NativeToken::I64,
        (false, 1) => NativeToken::U8,
        (false, 2) => NativeToken::U16,
        (false, 4) => NativeToken::U32,
        (false, 8) => NativeToken::U64,
        _ => return None,
    })
}

pub(crate) fn pointer_token(pointee: &RawType, is_return: bool) -> NativeToken {
    let size = pointee.size;
    match pointee.kind {
        k if k == KIND_CHAR_S || k == KIND_CHAR_U || k == KIND_SCHAR => {
            if pointee.is_const || is_return {
                NativeToken::Cstr
            } else {
                NativeToken::BufU8
            }
        }
        KIND_UCHAR if !is_return => NativeToken::BufU8,
        2 if !is_return && pointee.is_const => NativeToken::BufU8,
        KIND_FLOAT if !is_return => NativeToken::BufF32,
        KIND_DOUBLE if !is_return => NativeToken::BufF64,
        k if !is_return && int_token(k, size).is_some() && size == 4 => NativeToken::BufI32,
        k if !is_return && int_token(k, size).is_some() && size == 8 => NativeToken::BufI64,
        _ => NativeToken::Ptr,
    }
}

fn map_type(ty: &RawType, is_return: bool) -> Result<NativeToken, String> {
    if ty.is_void() {
        return if is_return {
            Ok(NativeToken::Void)
        } else {
            Err("void parameter".into())
        };
    }
    if ty.is_bool() || ty.kind == KIND_BOOL {
        return Ok(NativeToken::Bool);
    }
    match ty.kind {
        KIND_FLOAT => return Ok(NativeToken::F32),
        KIND_DOUBLE => return Ok(NativeToken::F64),
        KIND_POINTER => {
            return match ty.pointee.as_deref() {
                Some(p) => Ok(pointer_token(p, is_return)),
                None => Ok(NativeToken::Ptr),
            };
        }
        _ => {}
    }
    if let Some(tok) = int_token(ty.kind, ty.size) {
        return Ok(tok);
    }
    Err(format!(
        "unsupported type `{}` (kind {})",
        ty.spelling, ty.kind
    ))
}

const PY_KEYWORDS: &[&str] = &[
    "False",
    "None",
    "True",
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "class",
    "continue",
    "def",
    "del",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "from",
    "global",
    "if",
    "import",
    "in",
    "is",
    "lambda",
    "nonlocal",
    "not",
    "or",
    "pass",
    "raise",
    "return",
    "try",
    "while",
    "with",
    "yield",
    "match",
    "case",
    "type",
    "__pyc_native__",
];

pub(crate) fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let mut out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out = fallback.to_owned();
    }
    if out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    if PY_KEYWORDS.contains(&out.as_str()) {
        out.push('_');
    }
    out
}

fn c_decl_text(f: &RawFunction) -> String {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|(n, t)| {
            if n.is_empty() {
                t.spelling.clone()
            } else {
                format!("{} {n}", t.spelling)
            }
        })
        .collect();
    let list = if params.is_empty() {
        "void".to_owned()
    } else {
        params.join(", ")
    };
    format!("{} {}({list})", f.ret.spelling, f.name)
}

fn bind_function(f: &RawFunction, stubs: &StubMetadata) -> Result<BoundFunction, String> {
    if f.variadic {
        return Err("variadic functions cannot be called through a fixed ABI signature".into());
    }
    if !f.plain_symbol {
        return Err("C++ mangled symbol (declare it extern \"C\")".into());
    }
    let ret = map_type(&f.ret, true).map_err(|e| format!("return type: {e}"))?;
    let stub = stubs.lookup(&f.name);
    let mut params: Vec<BoundParam> = Vec::new();
    for (i, (pname, pty)) in f.params.iter().enumerate() {
        let token = map_type(pty, false).map_err(|e| format!("parameter {i}: {e}"))?;
        let sp = stub.and_then(|s| s.params.get(i));
        let raw_name = sp
            .map(|p| p.name.as_str())
            .filter(|n| !n.is_empty())
            .unwrap_or(pname.as_str());
        let mut name = sanitize_ident(raw_name, &format!("arg{i}"));
        while params.iter().any(|p| p.name == name) {
            name.push('_');
        }
        let default_expr = sp.and_then(|p| p.default_expr.clone());
        params.push(BoundParam {
            name,
            token,
            default_expr,
        });
    }
    let doc = stub.and_then(|s| s.doc.clone());
    let buffer_len_pairs = stub.map_or_else(Vec::new, |s| s.buffer_len_pairs.clone());
    Ok(BoundFunction {
        symbol: f.name.clone(),
        py_name: sanitize_ident(&f.name, "fn_"),
        params,
        ret,
        c_decl: c_decl_text(f),
        doc,
        buffer_len_pairs,
    })
}

pub(crate) fn py_str_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_c_param_list(f: &BoundFunction) -> String {
    f.params
        .iter()
        .map(|p| {
            let is_len_corr = f.buffer_len_pairs.iter().any(|(_, lp)| lp == &p.name);
            if let Some(def) = &p.default_expr {
                format!("{}={def}", p.name)
            } else if is_len_corr {
                format!("{}=None", p.name)
            } else {
                p.name.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn emit_pyc_module(module: &str, lib: &str, funcs: &[BoundFunction]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen` for module `{module}`. Do not edit."
    );
    let _ = writeln!(
        out,
        "# Native calls lower to unboxed C ABI calls via the `__pyc_native__` intrinsic."
    );
    let _ = writeln!(out);
    for f in funcs {
        let names: Vec<&str> = f.params.iter().map(|p| p.name.as_str()).collect();
        let _ = writeln!(out, "# C: {}", f.c_decl);
        let _ = writeln!(out, "def {}({}):", f.py_name, format_c_param_list(f));
        if let Some(doc) = &f.doc
            && !doc.trim().is_empty()
        {
            let esc = doc
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', " ");
            let _ = writeln!(out, "    \"{esc}\"");
        }
        for (bp, lp) in &f.buffer_len_pairs {
            let _ = writeln!(out, "    if {lp} is None:");
            let _ = writeln!(out, "        {lp} = len({bp})");
        }
        let mut call = format!(
            "__pyc_native__({}, {}, {}",
            py_str_literal(lib),
            py_str_literal(&f.symbol),
            py_str_literal(&f.signature())
        );
        for n in &names {
            call.push_str(", ");
            call.push_str(n);
        }
        call.push(')');
        let _ = writeln!(out, "    return {call}");
        let _ = writeln!(out);
    }
    out
}

fn emit_ctypes_module(module: &str, lib: &str, funcs: &[BoundFunction]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen` for module `{module}` (ctypes reference). Do not edit."
    );
    let _ = writeln!(out, "import ctypes as _ct");
    let _ = writeln!(out);
    let _ = writeln!(out, "_lib = _ct.CDLL({})", py_str_literal(lib));
    let _ = writeln!(out);
    out.push_str(
        "def _buf(obj, ct):\n\
         \x20   if obj is None:\n\
         \x20       return None\n\
         \x20   if isinstance(obj, bytes):\n\
         \x20       return _ct.create_string_buffer(obj, len(obj))\n\
         \x20   if isinstance(obj, list):\n\
         \x20       return (ct * len(obj))(*obj)\n\
         \x20   n = memoryview(obj)\n\
         \x20   count = n.nbytes // _ct.sizeof(ct)\n\
         \x20   if n.readonly:\n\
         \x20       return (ct * count).from_buffer_copy(obj)\n\
         \x20   return (ct * count).from_buffer(obj)\n\n\n\
         def _cstr(obj):\n\
         \x20   return obj.encode() if isinstance(obj, str) else obj\n\n\n",
    );
    for f in funcs {
        let raw = format!("_c_{}", f.py_name);
        let _ = writeln!(out, "{raw} = _lib.{}", f.symbol);
        let argtypes: Vec<&str> = f.params.iter().map(|p| p.token.ctypes()).collect();
        let _ = writeln!(out, "{raw}.argtypes = [{}]", argtypes.join(", "));
        let _ = writeln!(out, "{raw}.restype = {}", f.ret.token_ctypes_ret());
        let _ = writeln!(out);
        let _ = writeln!(out, "# C: {}", f.c_decl);
        let _ = writeln!(out, "def {}({}):", f.py_name, format_c_param_list(f));
        for (bp, lp) in &f.buffer_len_pairs {
            let _ = writeln!(out, "    if {lp} is None:");
            let _ = writeln!(out, "        {lp} = len({bp})");
        }
        let args: Vec<String> = f
            .params
            .iter()
            .map(|p| match p.token {
                NativeToken::Cstr => format!("_cstr({})", p.name),
                t => match t.buffer_element() {
                    Some(el) => format!("_buf({}, {el})", p.name),
                    None => p.name.clone(),
                },
            })
            .collect();
        let _ = writeln!(out, "    try:");
        if f.ret == NativeToken::Cstr {
            let _ = writeln!(out, "        r = {raw}({})", args.join(", "));
            let _ = writeln!(out, "        return r.decode() if r is not None else None");
        } else {
            let _ = writeln!(out, "        return {raw}({})", args.join(", "));
        }
        let _ = writeln!(out, "    except _ct.ArgumentError as e:");
        let _ = writeln!(out, "        raise TypeError(str(e)) from None");
        let _ = writeln!(out);
        let _ = writeln!(out);
    }
    out
}

impl NativeToken {
    fn token_ctypes_ret(self) -> &'static str {
        match self {
            NativeToken::Void => "None",
            other => other.ctypes(),
        }
    }
}

fn emit_pyi(module: &str, funcs: &[BoundFunction]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen` for module `{module}`. Do not edit."
    );
    let _ = writeln!(out, "import array");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "_Buffer = bytes | bytearray | memoryview | array.array | list"
    );
    let _ = writeln!(out);
    for f in funcs {
        let params: Vec<String> = f
            .params
            .iter()
            .map(|p| {
                let ann = p.token.annotation(false);
                if let Some(def) = &p.default_expr {
                    format!("{}: {ann} = {def}", p.name)
                } else {
                    format!("{}: {ann}", p.name)
                }
            })
            .collect();
        let _ = writeln!(
            out,
            "def {}({}) -> {}: ...",
            f.py_name,
            params.join(", "),
            f.ret.annotation(true)
        );
    }
    out
}

/// Generates bindings for the configured headers.
pub fn generate_bindings(opts: &BindgenOptions) -> Result<GeneratedBindings, String> {
    if opts.headers.is_empty() {
        return Err("no header files given".into());
    }
    if opts.library.is_empty() {
        return Err("no library given (use -l <lib>)".into());
    }
    let module = sanitize_ident(&opts.module_name, "bindings");
    let lib = resolve_library(&opts.library);

    let mut stubs = StubMetadata::default();
    for sf in &opts.stub_files {
        stubs.merge(ingest_stub_file(sf)?);
    }

    let mut args: Vec<String> = Vec::new();
    if opts.cplusplus {
        args.push("-x".into());
        args.push("c++".into());
    } else {
        args.push("-x".into());
        args.push("c".into());
    }
    for dir in &opts.include_dirs {
        args.push(format!("-I{}", dir.display()));
    }
    for d in &opts.defines {
        args.push(format!("-D{d}"));
    }

    let mut functions: Vec<BoundFunction> = Vec::new();
    let mut skipped: Vec<SkippedFunction> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    for header in &opts.headers {
        if !Path::new(header).is_file() {
            return Err(format!("header not found: {}", header.display()));
        }
        let parsed = clang::parse_header(header, &args, opts.follow_includes)?;
        warnings.extend(parsed.errors);
        for raw in &parsed.functions {
            if !opts.only.is_empty() && !opts.only.contains(&raw.name) {
                continue;
            }
            if let Some(prefix) = &opts.prefix
                && !raw.name.starts_with(prefix.as_str())
            {
                continue;
            }
            if functions.iter().any(|f| f.symbol == raw.name) {
                continue;
            }
            match bind_function(raw, &stubs) {
                Ok(f) => functions.push(f),
                Err(reason) => skipped.push(SkippedFunction {
                    name: raw.name.clone(),
                    reason,
                }),
            }
        }
    }
    if functions.is_empty() {
        let detail = if warnings.is_empty() {
            String::from("no bindable function declarations found")
        } else {
            format!(
                "no bindable functions; clang errors: {}",
                warnings.join("; ")
            )
        };
        return Err(detail);
    }
    // Python-visible names must be unique even after keyword sanitization.
    let mut seen: Vec<String> = Vec::new();
    for f in &mut functions {
        while seen.contains(&f.py_name) {
            f.py_name.push('_');
        }
        seen.push(f.py_name.clone());
    }
    let pyc_module_src = emit_pyc_module(&module, &lib, &functions);
    let ctypes_module_src = emit_ctypes_module(&module, &lib, &functions);
    let pyi_src = emit_pyi(&module, &functions);
    Ok(GeneratedBindings {
        functions,
        skipped,
        warnings,
        pyc_module_src,
        ctypes_module_src,
        pyi_src,
    })
}
