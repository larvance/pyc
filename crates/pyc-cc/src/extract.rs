//! Dual-entry kernel extraction for existing CPython C-API and HPy extensions.
//!
//! Many extension functions have the shape `unmarshal arguments -> pure C kernel -> box result`:
//!
//! ```c
//! static PyObject *poly(PyObject *self, PyObject *args) {
//!     double x; int n;
//!     if (!PyArg_ParseTuple(args, "di", &x, &n)) return NULL;
//!     double acc = 0.0;
//!     for (int i = 0; i < n; i++) acc = acc * x + i;
//!     return PyFloat_FromDouble(acc);
//! }
//! ```
//!
//! libclang provides the statement-level AST (with exact source extents). This module separates
//! the marshaling statements from the kernel and synthesizes an exported
//! `__pyc_unboxed_<fn>(double x, int n)` entry point holding only the kernel, while the original
//! `PyObject*` entry stays untouched for dynamic callers (CPython, `PyCFunction` tables, HPy
//! trampolines). A generated pyc stub module then calls the unboxed entry through the
//! `__pyc_native__` intrinsic, so hot calls allocate no `PyObject`s at all.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use pyc_bindgen::{AstNode, NativeToken, parse_function_definitions, scalar_token};

/// Extension ABI a function belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Abi {
    /// CPython C-API (`PyObject *fn(PyObject *self, PyObject *args)`).
    CApi,
    /// HPy (`HPy fn(HPyContext *ctx, HPy self, ...)`).
    Hpy,
}

/// One scalar parameter of an extracted kernel.
#[derive(Debug, Clone)]
pub struct KernelParam {
    /// C parameter name.
    pub name: String,
    /// C type spelling.
    pub c_type: String,
    /// Native ABI token.
    pub token: NativeToken,
}

/// A successfully extracted unboxed entry point.
#[derive(Debug, Clone)]
pub struct UnboxedEntry {
    /// C name of the original boxed entry point.
    pub c_name: String,
    /// Python-visible method name.
    pub py_name: String,
    /// Exported unboxed C symbol (`__pyc_unboxed_<c_name>`).
    pub symbol: String,
    /// Scalar parameters.
    pub params: Vec<KernelParam>,
    /// C return type spelling.
    pub ret_c_type: String,
    /// Native return token.
    pub ret: NativeToken,
    /// ABI of the original entry.
    pub abi: Abi,
}

impl UnboxedEntry {
    /// `__pyc_native__` signature (`f64,i32->f64`).
    pub fn signature(&self) -> String {
        let p: Vec<&str> = self.params.iter().map(|p| p.token.name()).collect();
        format!("{}->{}", p.join(","), self.ret.name())
    }
}

/// An extension entry point that could not be split, with the reason.
#[derive(Debug, Clone)]
pub struct SkippedKernel {
    /// C function name.
    pub name: String,
    /// Why it stays boxed-only.
    pub reason: String,
}

/// Options controlling extraction.
#[derive(Debug, Clone, Default)]
pub struct ExtractOptions {
    /// Extra `-I` include directories (the pyc C-API headers go here).
    pub include_dirs: Vec<PathBuf>,
    /// Extra `-D` definitions.
    pub defines: Vec<String>,
}

/// Result of [`extract_kernels`].
#[derive(Debug, Clone)]
pub struct Extraction {
    /// Entries with an unboxed fast path.
    pub entries: Vec<UnboxedEntry>,
    /// Entry points left boxed-only.
    pub skipped: Vec<SkippedKernel>,
    /// Rewritten dual-entry C source (original entry points preserved).
    pub dual_source: String,
    /// Clang error diagnostics (usually missing headers) that did not prevent extraction.
    pub warnings: Vec<String>,
}

// Call names are matched after stripping the `pyc_` prefix that the clean-room headers add via
// macros, and the HPy `ctx_*` member names that `HPy*_...(ctx, ...)` macros expand to.
const CAPI_AS: &[(&str, &str)] = &[
    ("PyFloat_AsDouble", "double"),
    ("PyLong_AsLong", "long"),
    ("PyLong_AsLongLong", "long long"),
    ("PyLong_AsSsize_t", "Py_ssize_t"),
];
const HPY_AS: &[(&str, &str)] = &[
    ("HPyFloat_AsDouble", "double"),
    ("HPyLong_AsLongLong", "long long"),
    ("ctx_Float_AsDouble", "double"),
    ("ctx_Long_AsLongLong", "long long"),
];
const FROM_CALLS: &[(&str, &str)] = &[
    ("PyFloat_FromDouble", "double"),
    ("PyLong_FromLong", "long"),
    ("PyLong_FromLongLong", "long long"),
    ("PyLong_FromSsize_t", "Py_ssize_t"),
    ("HPyFloat_FromDouble", "double"),
    ("HPyLong_FromLongLong", "long long"),
    ("ctx_Float_FromDouble", "double"),
    ("ctx_Long_FromLongLong", "long long"),
];
const GUARD_MARKERS: &[&str] = &[
    "PyArg_ParseTuple",
    "PyErr_Occurred",
    "HPyErr_Occurred",
    "nargs",
    "PyTuple_Size",
    "PyTuple_GET_SIZE",
];
const FORBIDDEN_IDENTS: &[&str] = &["args", "self", "ctx", "kwargs", "nargs", "arg", "kwnames"];

fn slice<'a>(src: &'a str, n: &AstNode) -> &'a str {
    src.get(n.start..n.end).unwrap_or("")
}

fn normalized(name: &str) -> &str {
    name.strip_prefix("pyc_").unwrap_or(name)
}

fn find_call<'a>(n: &'a AstNode, names: &[(&str, &str)]) -> Option<&'a AstNode> {
    if n.kind == "CallExpr" && names.iter().any(|(k, _)| *k == normalized(&n.spelling)) {
        return Some(n);
    }
    n.children.iter().find_map(|c| find_call(c, names))
}

fn identifiers(code: &str) -> Vec<String> {
    let bytes = code.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
        } else if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(String::from_utf8_lossy(&bytes[start..i]).into_owned());
        } else if b.is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.') {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

fn touches_python(code: &str) -> Option<String> {
    identifiers(code).into_iter().find(|id| {
        id.starts_with("Py")
            || id.starts_with("_Py")
            || id.starts_with("HPy")
            || id.starts_with("pyc_")
            || id.starts_with("ctx_")
            || FORBIDDEN_IDENTS.contains(&id.as_str())
    })
}

fn statement_text(src: &str, n: &AstNode) -> String {
    let t = slice(src, n).trim_end();
    if t.ends_with(';') || t.ends_with('}') {
        t.to_owned()
    } else {
        format!("{t};")
    }
}

struct VarInfo {
    name: String,
    c_type: String,
    token: Option<NativeToken>,
}

enum Item {
    Decl { names: Vec<String>, text: String },
    Stmt(String),
}

struct Kernel {
    params: Vec<KernelParam>,
    body: String,
    ret_type: String,
    ret_token: NativeToken,
    ret_expr: String,
}

/// Splits the argument list of the call expression covering `call` (macro-expansion safe).
fn call_args(src: &str, call: &AstNode) -> Vec<String> {
    let text = slice(src, call);
    let Some(open) = text.find('(') else {
        return Vec::new();
    };
    let Some(close) = text.rfind(')') else {
        return Vec::new();
    };
    if close <= open {
        return Vec::new();
    }
    let inner = &text[open + 1..close];
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for c in inner.chars() {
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
            ',' if depth == 0 => out.push(std::mem::take(&mut cur).trim().to_owned()),
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_owned());
    }
    out
}

fn param_index(arg_text: &str) -> Option<usize> {
    let t = arg_text.trim();
    if t == "arg" {
        return Some(0);
    }
    if (t.starts_with("PyTuple_GET_ITEM") || t.starts_with("PyTuple_GetItem")) && t.ends_with(')') {
        let comma = t.rfind(',')?;
        return t.get(comma + 1..t.len() - 1)?.trim().parse::<usize>().ok();
    }
    if let (Some(l), Some(r)) = (t.find('['), t.rfind(']')) {
        return t.get(l + 1..r)?.trim().parse::<usize>().ok();
    }
    t.parse::<usize>().ok()
}

fn var_info(v: &AstNode) -> Option<VarInfo> {
    let ty = v.ty.as_ref()?;
    if ty.is_pointer {
        return None;
    }
    Some(VarInfo {
        name: v.spelling.clone(),
        c_type: ty.spelling.clone(),
        token: scalar_token(ty.kind, ty.size),
    })
}

fn parse_format(fmt: &str) -> Result<Vec<char>, String> {
    let mut out = Vec::new();
    let body = fmt.split([':', ';']).next().unwrap_or("");
    for c in body.chars() {
        match c {
            '|' | '$' => {}
            'd' | 'f' | 'i' | 'l' | 'L' | 'n' | 'p' => out.push(c),
            other => return Err(format!("unsupported PyArg_ParseTuple format `{other}`")),
        }
    }
    Ok(out)
}

fn format_matches(code: char, tok: NativeToken) -> bool {
    match code {
        'd' => tok == NativeToken::F64,
        'f' => tok == NativeToken::F32,
        'i' | 'p' => matches!(tok, NativeToken::I32 | NativeToken::U32),
        'l' | 'L' | 'n' => matches!(tok, NativeToken::I64 | NativeToken::U64),
        _ => false,
    }
}

fn classify(f: &AstNode, src: &str, abi: Abi) -> Result<Kernel, String> {
    let Some(body) = f.children.iter().find(|c| c.kind == "CompoundStmt") else {
        return Err("no function body".into());
    };
    let as_table = match abi {
        Abi::CApi => CAPI_AS,
        Abi::Hpy => HPY_AS,
    };
    let mut items: Vec<Item> = Vec::new();
    let mut marshalled: BTreeMap<usize, KernelParam> = BTreeMap::new();
    let mut plain_vars: Vec<VarInfo> = Vec::new();
    let mut parse_fmt: Option<String> = None;
    let mut parse_targets: Vec<String> = Vec::new();
    let mut ret: Option<(String, NativeToken, String)> = None;
    let count = body.children.len();

    for (i, st) in body.children.iter().enumerate() {
        let last = i + 1 == count;
        match st.kind.as_str() {
            "DeclStmt" => {
                let vars: Vec<&AstNode> =
                    st.children.iter().filter(|c| c.kind == "VarDecl").collect();
                let mut marshal_count = 0usize;
                let mut names = Vec::new();
                for v in &vars {
                    let info = var_info(v)
                        .ok_or_else(|| format!("declaration `{}` is not a scalar", v.spelling))?;
                    names.push(info.name.clone());
                    if let Some(call) = find_call(v, as_table) {
                        let tok = info
                            .token
                            .ok_or_else(|| format!("unsupported type `{}`", info.c_type))?;
                        let call_arguments = call_args(src, call);
                        let arg_slot = usize::from(abi == Abi::Hpy);
                        let idx_text = call_arguments
                            .get(arg_slot)
                            .map(String::as_str)
                            .unwrap_or("");
                        let idx = param_index(idx_text).ok_or_else(|| {
                            format!("cannot determine argument index from `{idx_text}`")
                        })?;
                        marshalled.insert(
                            idx,
                            KernelParam {
                                name: info.name.clone(),
                                c_type: info.c_type.clone(),
                                token: tok,
                            },
                        );
                        marshal_count += 1;
                    } else {
                        plain_vars.push(info);
                    }
                }
                if marshal_count == vars.len() && marshal_count > 0 {
                    continue;
                }
                if marshal_count > 0 {
                    return Err("declaration mixes marshaled and plain variables".into());
                }
                items.push(Item::Decl {
                    names,
                    text: statement_text(src, st),
                });
            }
            "IfStmt" => {
                let cond = st.children.first().map(|c| slice(src, c)).unwrap_or("");
                if GUARD_MARKERS.iter().any(|m| cond.contains(m)) {
                    if cond.contains("PyArg_ParseTuple") {
                        let call = find_call(st, &[("PyArg_ParseTuple", "")])
                            .ok_or("malformed PyArg_ParseTuple guard")?;
                        let call_arguments = call_args(src, call);
                        let fmt_text = call_arguments.get(1).ok_or("missing format argument")?;
                        let fmt = fmt_text
                            .strip_prefix('"')
                            .and_then(|t| t.strip_suffix('"'))
                            .ok_or("format string is not a literal")?;
                        parse_fmt = Some(fmt.to_owned());
                        for out in call_arguments.iter().skip(2) {
                            let name = out.trim().trim_start_matches('&').trim();
                            if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                                || name.is_empty()
                            {
                                return Err(format!(
                                    "output argument `{out}` is not a plain variable"
                                ));
                            }
                            parse_targets.push(name.to_owned());
                        }
                    }
                } else {
                    items.push(Item::Stmt(statement_text(src, st)));
                }
            }
            "ReturnStmt" if last => {
                let call = find_call(st, FROM_CALLS)
                    .ok_or("final return does not box a scalar with a supported *_From* call")?;
                let c_type = FROM_CALLS
                    .iter()
                    .find(|(k, _)| *k == normalized(&call.spelling))
                    .map(|(_, t)| (*t).to_owned())
                    .ok_or("unsupported boxing call")?;
                let call_arguments = call_args(src, call);
                let arg_slot = usize::from(abi == Abi::Hpy);
                let arg = call_arguments
                    .get(arg_slot)
                    .ok_or("missing boxed expression")?;
                let tok = match c_type.as_str() {
                    "double" => NativeToken::F64,
                    _ => NativeToken::I64,
                };
                ret = Some((c_type, tok, arg.trim().to_owned()));
            }
            "ReturnStmt" => return Err("early return inside the entry point".into()),
            "NullStmt" => {}
            _ => items.push(Item::Stmt(statement_text(src, st))),
        }
    }

    let (ret_type, ret_token, ret_expr) =
        ret.ok_or("entry point does not end in a scalar boxing return")?;

    let params: Vec<KernelParam> = if let Some(fmt) = &parse_fmt {
        if !marshalled.is_empty() {
            return Err("mixes PyArg_ParseTuple with direct conversions".into());
        }
        let codes = parse_format(fmt)?;
        if codes.len() != parse_targets.len() {
            return Err("format arity does not match output arguments".into());
        }
        let mut out = Vec::new();
        for (code, name) in codes.iter().zip(&parse_targets) {
            let info = plain_vars
                .iter()
                .find(|v| &v.name == name)
                .ok_or_else(|| format!("output `{name}` has no scalar declaration"))?;
            let tok = info
                .token
                .ok_or_else(|| format!("unsupported type `{}`", info.c_type))?;
            if !format_matches(*code, tok) {
                return Err(format!(
                    "format `{code}` does not match declared type `{}`",
                    info.c_type
                ));
            }
            out.push(KernelParam {
                name: info.name.clone(),
                c_type: info.c_type.clone(),
                token: tok,
            });
        }
        out
    } else {
        for (expected, idx) in marshalled.keys().enumerate() {
            if expected != *idx {
                return Err("non-contiguous argument indexes".into());
            }
        }
        marshalled.into_values().collect()
    };

    let param_names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    let mut body_text = String::new();
    for item in &items {
        match item {
            Item::Decl { names, text } => {
                let hits = names
                    .iter()
                    .filter(|n| param_names.contains(&n.as_str()))
                    .count();
                if hits == names.len() {
                    continue;
                }
                if hits > 0 {
                    return Err("declaration mixes parameters and locals".into());
                }
                if let Some(bad) = touches_python(text) {
                    return Err(format!("kernel declaration touches `{bad}`"));
                }
                let _ = writeln!(body_text, "    {text}");
            }
            Item::Stmt(text) => {
                if let Some(bad) = touches_python(text) {
                    return Err(format!(
                        "kernel touches Python state (`{bad}`): raises or reads objects"
                    ));
                }
                let _ = writeln!(body_text, "    {text}");
            }
        }
    }
    if let Some(bad) = touches_python(&ret_expr) {
        return Err(format!("returned expression touches `{bad}`"));
    }
    Ok(Kernel {
        params,
        body: body_text,
        ret_type,
        ret_token,
        ret_expr,
    })
}

fn detect_abi(f: &AstNode) -> Option<Abi> {
    let ret = f.ty.as_ref()?.spelling.as_str();
    let first = f
        .children
        .iter()
        .find(|c| c.kind == "ParmDecl")
        .and_then(|p| p.ty.as_ref())
        .map(|t| t.spelling.as_str())?;
    if ret == "PyObject *" && first == "PyObject *" {
        Some(Abi::CApi)
    } else if ret == "HPy" && first == "HPyContext *" {
        Some(Abi::Hpy)
    } else {
        None
    }
}

/// Finds the Python-visible method name bound to `c_name` in a `PyMethodDef` table or an
/// `HPyDef_METH(...)` definition.
fn python_name(src: &str, c_name: &str) -> String {
    let bytes = src.as_bytes();
    let mut from = 0;
    while let Some(pos) = src[from..].find(c_name) {
        let at = from + pos;
        from = at + c_name.len();
        let before_ok =
            at == 0 || !(bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == b'_');
        let after_ok = bytes
            .get(at + c_name.len())
            .is_none_or(|b| !(b.is_ascii_alphanumeric() || *b == b'_'));
        if !before_ok || !after_ok {
            continue;
        }
        // Walk back over an optional `(PyCFunction)` style cast to the separating comma.
        let mut head = src[..at].trim_end();
        if let Some(inner) = head.strip_suffix(')')
            && let Some(open_paren) = inner.rfind('(')
        {
            head = head[..open_paren].trim_end();
        }
        let head = head.strip_suffix(',').map(str::trim_end);
        if let Some(h) = head
            && let Some(h) = h.strip_suffix('"')
            && let Some(open) = h.rfind('"')
        {
            let name = &h[open + 1..];
            if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return name.to_owned();
            }
        }
    }
    c_name.to_owned()
}

/// Splits every scalar-kernel extension entry point of `source` into boxed and unboxed entries.
pub fn extract_kernels(source: &Path, opts: &ExtractOptions) -> Result<Extraction, String> {
    let text =
        fs::read_to_string(source).map_err(|e| format!("cannot read {}: {e}", source.display()))?;
    let mut args: Vec<String> = vec!["-x".into(), "c".into()];
    for dir in &opts.include_dirs {
        args.push(format!("-I{}", dir.display()));
    }
    for d in &opts.defines {
        args.push(format!("-D{d}"));
    }
    let ast = parse_function_definitions(source, &args)?;

    let mut entries = Vec::new();
    let mut skipped = Vec::new();
    let mut inserts: Vec<(usize, String)> = Vec::new();
    let mut appended = String::new();
    let mut any_candidate = false;

    for f in &ast.functions {
        let Some(abi) = detect_abi(f) else {
            continue;
        };
        any_candidate = true;
        if let Some(body) = f.children.iter().find(|c| c.kind == "CompoundStmt") {
            inserts.push((body.start + 1, " __pyc_cc_boxed_calls_v++;".to_owned()));
        }
        match classify(f, &text, abi) {
            Ok(k) => {
                let symbol = format!("__pyc_unboxed_{}", f.spelling);
                let plist: Vec<String> = k
                    .params
                    .iter()
                    .map(|p| format!("{} {}", p.c_type, p.name))
                    .collect();
                let plist = if plist.is_empty() {
                    "void".to_owned()
                } else {
                    plist.join(", ")
                };
                let _ = writeln!(
                    appended,
                    "\n__attribute__((visibility(\"default\")))\n{} {symbol}({plist}) {{\n{}    return ({});\n}}",
                    k.ret_type, k.body, k.ret_expr
                );
                entries.push(UnboxedEntry {
                    c_name: f.spelling.clone(),
                    py_name: python_name(&text, &f.spelling),
                    symbol,
                    params: k.params,
                    ret_c_type: k.ret_type,
                    ret: k.ret_token,
                    abi,
                });
            }
            Err(reason) => skipped.push(SkippedKernel {
                name: f.spelling.clone(),
                reason,
            }),
        }
    }

    inserts.sort_by_key(|e| std::cmp::Reverse(e.0));
    let mut dual = text.clone();
    for (off, ins) in inserts {
        if dual.is_char_boundary(off) {
            dual.insert_str(off, &ins);
        }
    }
    if any_candidate {
        dual.insert_str(0, "static long long __pyc_cc_boxed_calls_v = 0;\n");
        dual.push_str(
            "\n__attribute__((visibility(\"default\")))\nlong long pyc_cc_boxed_calls(void) { return __pyc_cc_boxed_calls_v; }\n\
             __attribute__((visibility(\"default\")))\nvoid pyc_cc_reset_counters(void) { __pyc_cc_boxed_calls_v = 0; }\n",
        );
        dual.push_str(&appended);
    }
    Ok(Extraction {
        entries,
        skipped,
        dual_source: dual,
        warnings: ast.errors,
    })
}

/// Renders the pyc stub module exposing the unboxed fast entries (`__pyc_native__` wrappers) plus
/// `boxed_calls()` / `reset_counters()` introspection of the dual-entry counters.
pub fn render_fast_stub(module: &str, so_path: &str, entries: &[UnboxedEntry]) -> String {
    let lit = |s: &str| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by `pyc cc` for extension `{module}`: unboxed fast entries (no PyObject on the call path)."
    );
    let _ = writeln!(out);
    for e in entries {
        let names: Vec<&str> = e.params.iter().map(|p| p.name.as_str()).collect();
        let _ = writeln!(out, "def {}({}):", e.py_name, names.join(", "));
        let mut call = format!(
            "__pyc_native__({}, {}, {}",
            lit(so_path),
            lit(&e.symbol),
            lit(&e.signature())
        );
        for n in &names {
            call.push_str(", ");
            call.push_str(n);
        }
        call.push(')');
        let _ = writeln!(out, "    return {call}\n");
    }
    let _ = writeln!(
        out,
        "def boxed_calls():\n    return __pyc_native__({}, \"pyc_cc_boxed_calls\", \"->i64\")\n",
        lit(so_path)
    );
    let _ = writeln!(
        out,
        "def reset_counters():\n    return __pyc_native__({}, \"pyc_cc_reset_counters\", \"->void\")",
        lit(so_path)
    );
    out
}
