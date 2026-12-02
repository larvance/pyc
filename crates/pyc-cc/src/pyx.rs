//! Typed Cython (`.pyx`) frontend: translates the statically typed subset of Cython into plain
//! Python source that the pyc frontend lowers to `pyc-ir` and optimizes with unboxed scalar
//! kernels. No CPython C-API boilerplate (`PyObject*` argument unpacking, refcounting, module
//! init tables) is ever generated.
//!
//! Typed `cdef`/`cpdef`/`def` parameters and typed `cdef` locals become explicit `float(...)` /
//! `int(...)` / `bool(...)` coercions, which is exactly the type information pyc's inference and
//! unboxing passes need to turn numeric loops into register arithmetic.
//!
//! Supported: `cdef`/`cpdef`/`def` functions with scalar and object/memoryview parameters,
//! `cdef <scalar> a = x, b` locals, `<double>`/`<int>` casts, `from libc.math cimport ...`,
//! `cimport cython`, `@cython.*` decorators, `nogil`/`noexcept`/`except` suffixes, `with nogil:`.
//! Unsupported constructs (`cdef class`, `cdef struct`, `cdef extern`, `ctypedef`, pointers,
//! C arrays, `prange`, `for ... from`) are rejected with a line-numbered error rather than being
//! silently mistranslated.
//!
//! Semantic notes (documented deviations): C integer overflow wraps in Cython but promotes to a
//! big integer in pyc; `float` (single precision) is computed in double precision.

/// Output of [`translate_pyx`].
#[derive(Debug, Clone)]
pub struct PyxOutput {
    /// Generated Python source.
    pub python: String,
    /// Functions whose scalar parameters/locals received typed coercions.
    pub typed_functions: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Coerce {
    Float,
    Int,
    Bool,
    Plain,
}

const INT_WORDS: &[&str] = &[
    "unsigned",
    "signed",
    "short",
    "long",
    "int",
    "char",
    "size_t",
    "Py_ssize_t",
    "ssize_t",
    "int8_t",
    "int16_t",
    "int32_t",
    "int64_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "intptr_t",
    "uintptr_t",
];

fn classify_type(ty: &str) -> Result<Coerce, String> {
    let t = ty.trim();
    if t.contains('*') {
        return Err(format!("pointer type `{t}` is not supported"));
    }
    if t.contains('[') {
        // Typed memoryviews (`double[:]`) are plain buffer objects at run time; fixed C arrays
        // (`int[100]`) have no Python equivalent.
        let inside = &t[t.find('[').unwrap_or(0)..];
        if inside.chars().any(|c| c.is_ascii_digit()) {
            return Err(format!("fixed-size C array type `{t}` is not supported"));
        }
        return Ok(Coerce::Plain);
    }
    match t {
        "double" | "float" | "long double" => return Ok(Coerce::Float),
        "bint" => return Ok(Coerce::Bool),
        _ => {}
    }
    let words: Vec<&str> = t.split_whitespace().collect();
    if !words.is_empty() && words.iter().all(|w| INT_WORDS.contains(w)) {
        return Ok(Coerce::Int);
    }
    Ok(Coerce::Plain)
}

fn coerce_expr(c: Coerce, expr: &str) -> String {
    match c {
        Coerce::Float => format!("float({expr})"),
        Coerce::Int => format!("int({expr})"),
        Coerce::Bool => format!("bool({expr})"),
        Coerce::Plain => expr.to_owned(),
    }
}

fn default_for(c: Coerce) -> &'static str {
    match c {
        Coerce::Float => "0.0",
        Coerce::Int => "0",
        Coerce::Bool => "False",
        Coerce::Plain => "None",
    }
}

/// Splits `s` at top-level occurrences of `sep` (outside brackets and string literals).
fn split_top(s: &str, sep: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for c in s.chars() {
        if let Some(q) = quote {
            cur.push(c);
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => {
                quote = Some(c);
                cur.push(c);
            }
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(c);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(c);
            }
            c if c == sep && depth == 0 => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// Whitespace tokenization that keeps bracketed type suffixes (`double[:, ::1]`) together.
fn split_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '[' | '(' => {
                depth += 1;
                cur.push(c);
            }
            ']' | ')' => {
                depth -= 1;
                cur.push(c);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn balanced(s: &str) -> bool {
    let mut depth = 0i32;
    for c in s.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
    }
    depth <= 0
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parses one declarator (`type name [= init]`) into `(type, name, init)`.
fn parse_typed_item(item: &str) -> Result<(String, String, Option<String>), String> {
    let parts = split_top(item, '=');
    let (decl, init) = if parts.len() >= 2 && !parts[1].trim().is_empty() && !item.contains("==") {
        (
            parts[0].clone(),
            Some(parts[1..].join("=").trim().to_owned()),
        )
    } else {
        (item.to_owned(), None)
    };
    let tokens = split_tokens(decl.trim());
    let Some(name) = tokens.last() else {
        return Err("empty declaration".into());
    };
    if !is_ident(name) {
        return Err(format!("cannot parse declaration `{}`", item.trim()));
    }
    let ty = tokens[..tokens.len() - 1].join(" ");
    Ok((ty, name.clone(), init))
}

/// Rewrites `<double>x` style casts inside an expression line.
fn rewrite_casts(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '<'
            && (i == 0
                || !(chars[i - 1].is_ascii_alphanumeric()
                    || chars[i - 1] == '_'
                    || chars[i - 1] == ')'))
            && let Some(close) = chars[i + 1..].iter().position(|&c| c == '>')
        {
            let inner: String = chars[i + 1..i + 1 + close].iter().collect();
            let inner_t = inner.trim();
            let kind = if inner_t == "object" {
                Some(Coerce::Plain)
            } else {
                match classify_type(inner_t) {
                    Ok(Coerce::Plain) | Err(_) => None,
                    Ok(c) => Some(c),
                }
            };
            let known_word = inner_t == "object"
                || matches!(inner_t, "double" | "float" | "bint")
                || inner_t.split_whitespace().all(|w| INT_WORDS.contains(&w));
            if let (Some(c), true) = (kind, known_word) {
                let mut j = i + 1 + close + 1;
                while j < chars.len() && chars[j] == ' ' {
                    j += 1;
                }
                let start = j;
                if j < chars.len() && chars[j] == '(' {
                    j = skip_balanced(&chars, j);
                } else {
                    while j < chars.len()
                        && (chars[j].is_ascii_alphanumeric() || chars[j] == '_' || chars[j] == '.')
                    {
                        j += 1;
                    }
                }
                while j < chars.len() && (chars[j] == '(' || chars[j] == '[') {
                    j = skip_balanced(&chars, j);
                }
                if j > start {
                    let atom: String = chars[start..j].iter().collect();
                    out.push_str(&coerce_expr(c, &atom));
                    i = j;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn skip_balanced(chars: &[char], open: usize) -> usize {
    let mut depth = 0i32;
    let mut j = open;
    while j < chars.len() {
        match chars[j] {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth -= 1;
                if depth == 0 {
                    return j + 1;
                }
            }
            _ => {}
        }
        j += 1;
    }
    chars.len()
}

struct FnHeader {
    name: String,
    params: String,
}

fn parse_function_header(rest: &str) -> Result<FnHeader, String> {
    let open = rest.find('(').ok_or("function definition without `(`")?;
    let head = rest[..open].trim();
    let name = head
        .split_whitespace()
        .last()
        .ok_or("function definition without a name")?;
    if !is_ident(name) {
        return Err(format!("cannot parse function name `{name}`"));
    }
    let chars: Vec<char> = rest.chars().collect();
    let end = skip_balanced(&chars, rest[..open].chars().count());
    let params: String = chars[rest[..open].chars().count() + 1..end.saturating_sub(1)]
        .iter()
        .collect();
    Ok(FnHeader {
        name: name.to_owned(),
        params,
    })
}

/// Translates the typed-Cython subset in `src` into Python source.
pub fn translate_pyx(src: &str) -> Result<PyxOutput, String> {
    // Join continuation lines of function headers whose parentheses span several lines.
    let raw: Vec<&str> = src.lines().collect();
    let mut logical: Vec<(usize, String)> = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let line_no = i + 1;
        let mut text = raw[i].to_owned();
        let t = text.trim_start();
        if (t.starts_with("def ") || t.starts_with("cdef ") || t.starts_with("cpdef "))
            && !balanced(&text)
        {
            while !balanced(&text) && i + 1 < raw.len() {
                i += 1;
                text.push(' ');
                text.push_str(raw[i].trim());
            }
        }
        logical.push((line_no, text));
        i += 1;
    }

    let mut out = String::new();
    let mut typed_functions = Vec::new();
    for (line_no, line) in logical {
        let indent_len = line.len() - line.trim_start().len();
        let indent = &line[..indent_len];
        let content = line.trim();
        let err = |msg: String| format!("line {line_no}: {msg}");

        if content.is_empty() || content.starts_with('#') {
            out.push_str(&line);
            out.push('\n');
            continue;
        }
        if content.starts_with("@cython.")
            || content.starts_with("cimport cython")
            || content == "import cython"
            || content.starts_with("from cython cimport")
        {
            out.push('\n');
            continue;
        }
        if let Some(rest) = content.strip_prefix("from libc.math cimport ") {
            out.push_str(&format!("{indent}from math import {rest}\n"));
            continue;
        }
        if let Some(rest) = content.strip_prefix("from libc.stdlib cimport ") {
            let names: Vec<&str> = rest.split(',').map(str::trim).collect();
            if names.iter().all(|n| matches!(*n, "abs" | "labs")) {
                out.push('\n');
                continue;
            }
            return Err(err(format!("unsupported libc.stdlib cimport `{rest}`")));
        }
        if content.starts_with("cimport ") || content.contains(" cimport ") {
            return Err(err(format!("unsupported cimport `{content}`")));
        }
        for banned in [
            "cdef class",
            "cdef struct",
            "cdef extern",
            "cdef enum",
            "cdef union",
            "cdef packed",
            "ctypedef",
            "cdef inline class",
            "cdef public class",
        ] {
            if content.starts_with(banned) {
                return Err(err(format!(
                    "`{banned}` is not supported by the pyc Cython frontend"
                )));
            }
        }
        if content.starts_with("for ") && content.contains(" from ") && content.ends_with(':') {
            return Err(err(
                "`for ... from ...` loops are not supported; use `range`".into(),
            ));
        }
        if content.contains("prange(") {
            return Err(err("`prange` is not supported".into()));
        }
        if content.starts_with("with nogil") && content.ends_with(':') {
            out.push_str(&format!("{indent}if True:\n"));
            continue;
        }

        let (kind, rest) = if let Some(r) = content.strip_prefix("cpdef ") {
            ("cdef", Some(r))
        } else if let Some(r) = content.strip_prefix("cdef ") {
            ("cdef", Some(r))
        } else if let Some(r) = content.strip_prefix("def ") {
            ("def", Some(r))
        } else {
            ("stmt", None)
        };

        match (kind, rest) {
            ("cdef", Some(rest)) if rest.trim_end().ends_with(':') => {
                // cdef/cpdef function definition.
                let mut r = rest.trim();
                for q in ["inline ", "public ", "api ", "static "] {
                    while let Some(x) = r.strip_prefix(q) {
                        r = x.trim_start();
                    }
                }
                let header = parse_function_header(r).map_err(&err)?;
                emit_function(&mut out, indent, &header, &mut typed_functions, "").map_err(&err)?;
            }
            ("def", Some(rest)) => {
                let header = parse_function_header(rest.trim()).map_err(&err)?;
                emit_function(&mut out, indent, &header, &mut typed_functions, "").map_err(&err)?;
            }
            ("cdef", Some(rest)) => {
                // cdef variable declaration(s).
                let mut r = rest.trim();
                for q in ["volatile ", "const ", "public ", "readonly "] {
                    while let Some(x) = r.strip_prefix(q) {
                        r = x.trim_start();
                    }
                }
                let items = split_top(r, ',');
                let mut shared_type = String::new();
                let mut stmts: Vec<String> = Vec::new();
                for (n, item) in items.iter().enumerate() {
                    let (ty, name, init) = if n == 0 {
                        let (ty, name, init) = parse_typed_item(item).map_err(&err)?;
                        shared_type = ty.clone();
                        (ty, name, init)
                    } else {
                        // Later declarators reuse the first declarator's type.
                        let probe = format!("{shared_type} {}", item.trim());
                        parse_typed_item(&probe).map_err(&err)?
                    };
                    if ty.is_empty() {
                        return Err(err(format!("declaration `{}` has no type", item.trim())));
                    }
                    let c = classify_type(&ty).map_err(&err)?;
                    let init_expr = match init {
                        Some(e) => rewrite_casts(&e),
                        None => default_for(c).to_owned(),
                    };
                    let value = if c != Coerce::Plain && !init_expr.is_empty() {
                        coerce_expr(c, &init_expr)
                    } else {
                        init_expr
                    };
                    stmts.push(format!("{indent}{name} = {value}"));
                }
                for s in stmts {
                    out.push_str(&s);
                    out.push('\n');
                }
            }
            _ => {
                out.push_str(indent);
                out.push_str(&rewrite_casts(content));
                out.push('\n');
            }
        }
    }
    Ok(PyxOutput {
        python: out,
        typed_functions,
    })
}

fn emit_function(
    out: &mut String,
    indent: &str,
    header: &FnHeader,
    typed_functions: &mut Vec<String>,
    _extra: &str,
) -> Result<(), String> {
    let mut py_params: Vec<String> = Vec::new();
    let mut prologue: Vec<String> = Vec::new();
    for raw in split_top(&header.params, ',') {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        if item.starts_with('*') || item == "/" {
            py_params.push(item.to_owned());
            continue;
        }
        let (ty, name, default) = parse_typed_item(item)?;
        let coerce = if ty.is_empty() {
            Coerce::Plain
        } else {
            classify_type(&ty)?
        };
        match default {
            Some(d) => py_params.push(format!("{name}={}", rewrite_casts(&d))),
            None => py_params.push(name.clone()),
        }
        if coerce != Coerce::Plain {
            prologue.push(format!("{name} = {}", coerce_expr(coerce, &name)));
        }
    }
    out.push_str(&format!(
        "{indent}def {}({}):\n",
        header.name,
        py_params.join(", ")
    ));
    if !prologue.is_empty() {
        typed_functions.push(header.name.clone());
        for p in prologue {
            out.push_str(&format!("{indent}    {p}\n"));
        }
    }
    Ok(())
}

// =========================================================================
// Phase 38: Hybrid Complete Cython (`.pyx` / `.pxd`) Native Compiler
// =========================================================================

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use crate::pyx_ast::{FuncKind, PyxFuncDef, PyxItem, PyxStmt};
use crate::pyx_c_shim::{build_c_shim, compile_c99_shim, func_requires_c_shim};
use crate::pyx_lower::{DirectLowerCtx, lower_cdef_class, lower_cimport_py, lower_direct_func};
use crate::pyx_parser::parse_pyx_source;

/// Request for compiling a `.pyx` (plus optional `.pxd`) module via the Phase 38 hybrid backend.
#[derive(Debug, Clone)]
pub struct PyxCompileRequest {
    /// Path to the `.pyx` file (used for sibling `.pxd` auto-discovery and default module name).
    pub source_path: Option<PathBuf>,
    /// Optional explicit source text override (reads `source_path` when `None`).
    pub source_text: Option<String>,
    /// Output Python module name (defaults to `source_path` stem or `"cython_mod"`).
    pub module_name: Option<String>,
    /// Output directory where `<module>.py` (and `lib<module>_pyx_shim.so` if needed) are written.
    pub out_dir: PathBuf,
    /// Additional `.pxd` / C header include directories.
    pub include_dirs: Vec<PathBuf>,
    /// Preprocessor `-D` definitions forwarded to the C99 shim compiler.
    pub defines: Vec<String>,
    /// Additional libraries (`-lfoo` or `/path/to/libfoo.so`) linked into the C99 shim.
    pub libraries: Vec<String>,
    /// When `false`, writes `<module>_pyx_shim.c` without invoking `cc`.
    pub compile_c_shim: bool,
}

impl Default for PyxCompileRequest {
    fn default() -> Self {
        Self {
            source_path: None,
            source_text: None,
            module_name: None,
            out_dir: PathBuf::from("."),
            include_dirs: Vec::new(),
            defines: Vec::new(),
            libraries: Vec::new(),
            compile_c_shim: true,
        }
    }
}

/// Complete artifacts produced by [`compile_pyx`].
#[derive(Debug, Clone)]
pub struct PyxCompileOutput {
    /// Module name.
    pub module_name: String,
    /// Generated Python module source (`pyc`-native IR + `__pyc_native__` wrappers for C99 shims).
    pub python_src: String,
    /// Path to the written `<module>.py` file.
    pub python_path: PathBuf,
    /// Optional generated C99 shim source (only present when C-only constructs were used).
    pub c_shim_src: Option<String>,
    /// Path to the compiled `lib<module>_pyx_shim.so` (when C99 shim was generated and compiled).
    pub c_shim_so: Option<PathBuf>,
    /// Functions compiled directly through `pyc-ir`.
    pub direct_ir_functions: Vec<String>,
    /// Functions compiled through clean-room C99 + `__pyc_native__`.
    pub c_shim_functions: Vec<String>,
    /// `cdef class` extension types lowered directly to `__slots__` classes.
    pub cdef_classes: Vec<String>,
    /// `cdef struct` / `cdef union` names compiled in the C99 shim.
    pub cdef_structs: Vec<String>,
    /// `cdef enum` names compiled.
    pub cdef_enums: Vec<String>,
    /// Functions containing parallel `prange` loops.
    pub prange_functions: Vec<String>,
}

fn stmt_calls_any(stmts: &[PyxStmt], targets: &BTreeSet<String>) -> bool {
    let text_calls = |t: &str| {
        targets.iter().any(|name| {
            let pat = format!("{name}(");
            let mut rest = t;
            while let Some(pos) = rest.find(&pat) {
                let prev_ident = pos > 0
                    && rest
                        .as_bytes()
                        .get(pos - 1)
                        .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'.');
                if !prev_ident {
                    return true;
                }
                rest = &rest[pos + pat.len()..];
            }
            false
        })
    };
    for s in stmts {
        match s {
            PyxStmt::Simple { text, .. } => {
                if text_calls(text) {
                    return true;
                }
            }
            PyxStmt::CdefVars(ds) => {
                if ds.iter().any(|d| d.init.as_deref().is_some_and(text_calls)) {
                    return true;
                }
            }
            PyxStmt::Compound { header, body, .. } => {
                if text_calls(header) || stmt_calls_any(body, targets) {
                    return true;
                }
            }
            PyxStmt::ForFrom {
                lower,
                upper,
                step,
                body,
                ..
            } => {
                if text_calls(lower)
                    || text_calls(upper)
                    || step.as_deref().is_some_and(text_calls)
                    || stmt_calls_any(body, targets)
                {
                    return true;
                }
            }
            PyxStmt::ForPrange { body, .. } | PyxStmt::WithNogil { body, .. } => {
                if stmt_calls_any(body, targets) {
                    return true;
                }
            }
        }
    }
    false
}

fn py_lit(s: &str) -> String {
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

/// Compiles a `.pyx` (with automatic `.pxd` resolution) through the Phase 38 hybrid dual-path backend.
pub fn compile_pyx(req: &PyxCompileRequest) -> Result<PyxCompileOutput, String> {
    let src = match &req.source_text {
        Some(s) => s.clone(),
        None => {
            let p = req
                .source_path
                .as_ref()
                .ok_or_else(|| "compile_pyx requires source_path or source_text".to_owned())?;
            fs::read_to_string(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?
        }
    };

    let module_name = req
        .module_name
        .clone()
        .or_else(|| {
            req.source_path
                .as_ref()
                .and_then(|p| p.file_stem())
                .map(|s| s.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "cython_mod".to_owned());

    let mut search_paths = req.include_dirs.clone();
    if let Some(sp) = &req.source_path
        && let Some(parent) = sp.parent()
        && !search_paths.iter().any(|p| p == parent)
    {
        search_paths.push(parent.to_path_buf());
    }

    let parsed = parse_pyx_source(&src, req.source_path.as_deref(), &search_paths)?;

    // 1. Classify top-level functions into Direct Native IR vs C99 Native Shim.
    let all_funcs: Vec<&PyxFuncDef> = parsed
        .items
        .iter()
        .filter_map(|it| match it {
            PyxItem::Func(f) => Some(f),
            _ => None,
        })
        .collect();

    let mut c_fn_names: BTreeSet<String> = BTreeSet::new();
    for f in &all_funcs {
        if func_requires_c_shim(f, &parsed) {
            c_fn_names.insert(f.name.clone());
        }
    }
    // Fixed-point propagation: any caller of a `static` C99 `cdef` function also routes to C99.
    let mut changed = true;
    while changed {
        changed = false;
        let private_c_fns: BTreeSet<String> = all_funcs
            .iter()
            .filter(|f| f.kind == FuncKind::Cdef && c_fn_names.contains(&f.name))
            .map(|f| f.name.clone())
            .collect();
        if private_c_fns.is_empty() {
            break;
        }
        for f in &all_funcs {
            if !c_fn_names.contains(&f.name) && stmt_calls_any(&f.body, &private_c_fns) {
                c_fn_names.insert(f.name.clone());
                changed = true;
            }
        }
    }

    let c_funcs: Vec<&PyxFuncDef> = all_funcs
        .iter()
        .copied()
        .filter(|f| c_fn_names.contains(&f.name))
        .collect();

    fs::create_dir_all(&req.out_dir)
        .map_err(|e| format!("failed to create output dir {}: {e}", req.out_dir.display()))?;

    // 2. Build & compile C99 shim if any functions use C structs/pointers/arrays/externs.
    let (c_shim_src, c_shim_so, c_wrappers, c_shim_functions) = if !c_funcs.is_empty() {
        let artifacts = build_c_shim(&parsed, &c_funcs)?;
        let c_path = req.out_dir.join(format!("{module_name}_pyx_shim.c"));
        let so_path = req.out_dir.join(format!("lib{module_name}_pyx_shim.so"));
        fs::write(&c_path, &artifacts.c_src)
            .map_err(|e| format!("failed to write {}: {e}", c_path.display()))?;
        let compiled_so = if req.compile_c_shim {
            compile_c99_shim(
                &c_path,
                &so_path,
                &search_paths,
                &req.defines,
                &req.libraries,
            )?;
            Some(fs::canonicalize(&so_path).unwrap_or(so_path))
        } else {
            None
        };
        (
            Some(artifacts.c_src),
            compiled_so,
            artifacts.py_wrappers,
            artifacts.shim_functions,
        )
    } else {
        (None, None, Vec::new(), Vec::new())
    };

    // 3. Emit Python module combining direct-IR items, enum constants, and `__pyc_native__` wrappers.
    let mut ctx = DirectLowerCtx::default();
    let mut body_sections: Vec<String> = Vec::new();

    for item in &parsed.items {
        match item {
            PyxItem::Cimport(ci) => {
                if let Some(py_imp) = lower_cimport_py(ci) {
                    body_sections.push(format!("{py_imp}\n"));
                }
            }
            PyxItem::Enum(en) => {
                let mut s = String::new();
                let mut next_val = 0i64;
                for (vname, explicit) in &en.variants {
                    let v = explicit.unwrap_or(next_val);
                    let _ = writeln!(s, "{vname} = {v}");
                    next_val = v + 1;
                }
                if !s.is_empty() {
                    body_sections.push(s);
                }
            }
            PyxItem::Class(cls) => {
                let cls_py = lower_cdef_class(cls, &parsed, &mut ctx)?;
                body_sections.push(cls_py);
            }
            PyxItem::Func(f) => {
                if c_fn_names.contains(&f.name) {
                    if let Some(w) = c_wrappers.iter().find(|w| w.py_name == f.name) {
                        let lib_str = c_shim_so
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned())
                            .unwrap_or_else(|| format!("lib{module_name}_pyx_shim.so"));
                        let mut s = String::new();
                        let _ = writeln!(s, "def {}({}):", w.py_name, w.param_names.join(", "));
                        let mut call = format!(
                            "__pyc_native__({}, {}, {}",
                            py_lit(&lib_str),
                            py_lit(&w.c_symbol),
                            py_lit(&w.native_sig)
                        );
                        for pn in &w.param_names {
                            call.push_str(", ");
                            call.push_str(pn);
                        }
                        call.push(')');
                        if w.is_void {
                            let _ = writeln!(s, "    {call}");
                        } else {
                            let _ = writeln!(s, "    return {call}");
                        }
                        body_sections.push(s);
                    }
                } else {
                    let fn_py = lower_direct_func(f, &parsed, &mut ctx)?;
                    body_sections.push(fn_py);
                }
            }
            PyxItem::PyStmt(st) => {
                if let PyxStmt::Simple { text, .. } = st {
                    body_sections.push(format!("{text}\n"));
                } else if let PyxStmt::CdefVars(decls) = st {
                    let mut s = String::new();
                    for d in decls {
                        let c = d.ty.py_coercion(&parsed.typedefs, &parsed.enums);
                        let val = d
                            .init
                            .as_deref()
                            .map(|rhs| c.wrap_expr(rhs))
                            .unwrap_or_else(|| c.default_lit().to_owned());
                        let _ = writeln!(s, "{} = {val}", d.name);
                    }
                    body_sections.push(s);
                }
            }
            PyxItem::Typedef(_) | PyxItem::Struct(_) | PyxItem::Extern(_) => {}
        }
    }

    let mut python_src = String::new();
    let _ = writeln!(
        python_src,
        "# Generated by `pyc cc` 2.0 (Phase 38 hybrid Cython compiler) for `{module_name}`. Do not edit."
    );
    if ctx.need_os {
        python_src.push_str("import os as _pyc_os\n");
    }
    if ctx.need_threading {
        python_src.push_str("import threading as _pyc_threading\n");
    }
    python_src.push('\n');

    // Emit hoisted workers (`_pyc_prange_worker_*`, `_pyc_mv2d_*`) before user functions.
    for helper in &ctx.hoisted_helpers {
        python_src.push_str(helper);
        python_src.push('\n');
    }
    for sec in &body_sections {
        python_src.push_str(sec);
        python_src.push('\n');
    }

    let python_path = req.out_dir.join(format!("{module_name}.py"));
    fs::write(&python_path, &python_src)
        .map_err(|e| format!("failed to write {}: {e}", python_path.display()))?;

    Ok(PyxCompileOutput {
        module_name,
        python_src,
        python_path,
        c_shim_src,
        c_shim_so,
        direct_ir_functions: ctx.direct_functions,
        c_shim_functions,
        cdef_classes: ctx.cdef_classes,
        cdef_structs: parsed.structs.into_iter().collect(),
        cdef_enums: parsed.enums.into_iter().collect(),
        prange_functions: ctx.prange_functions,
    })
}
