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
