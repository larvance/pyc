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
    /// pybind11 C++ (`PYBIND11_MODULE(mod, m)`).
    Pybind11,
    /// nanobind C++ (`NB_MODULE(mod, m)`).
    Nanobind,
}

/// One parameter of an extracted unboxed kernel (scalar, contiguous buffer pointer, or derived length).
#[derive(Debug, Clone)]
pub struct KernelParam {
    /// C parameter name (e.g. `x`, `__buf_a`, `__len_a`).
    pub name: String,
    /// Python-visible parameter name (e.g. `x`, `a`).
    pub py_name: String,
    /// C type spelling.
    pub c_type: String,
    /// Native ABI token.
    pub token: NativeToken,
    /// When `true`, this parameter is NOT listed in the Python wrapper signature and is supplied
    /// automatically as `len(<py_name>)` in `__pyc_native__`.
    pub is_derived_len: bool,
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
    /// Unboxed native parameters (including any derived length parameters).
    pub params: Vec<KernelParam>,
    /// C return type spelling.
    pub ret_c_type: String,
    /// Native return token.
    pub ret: NativeToken,
    /// ABI of the original entry.
    pub abi: Abi,
}

impl UnboxedEntry {
    /// `__pyc_native__` signature (`f64,i32->f64` or `buf_f64,i64,f64->f64`).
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
    /// Rewritten dual-entry C/C++ source (original entry points preserved).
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
    "PyObject_GetBuffer",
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
        if id == "Py_ssize_t" {
            return false;
        }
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
    is_pointer: bool,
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
    Some(VarInfo {
        name: v.spelling.clone(),
        c_type: ty.spelling.clone(),
        token: if ty.is_pointer {
            None
        } else {
            scalar_token(ty.kind, ty.size)
        },
        is_pointer: ty.is_pointer,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FmtItem {
    Scalar(char),
    BufferRo,
    BufferRw,
    Object,
}

fn parse_format(fmt: &str) -> Result<Vec<FmtItem>, String> {
    let mut out = Vec::new();
    let body = fmt.split([':', ';']).next().unwrap_or("");
    let chars: Vec<char> = body.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '|' | '$' => i += 1,
            'd' | 'f' | 'i' | 'l' | 'L' | 'n' | 'p' => {
                out.push(FmtItem::Scalar(chars[i]));
                i += 1;
            }
            'y' | 's' if chars.get(i + 1) == Some(&'*') => {
                out.push(FmtItem::BufferRo);
                i += 2;
            }
            'w' if chars.get(i + 1) == Some(&'*') => {
                out.push(FmtItem::BufferRw);
                i += 2;
            }
            'O' => {
                out.push(FmtItem::Object);
                i += 1;
            }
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

fn infer_buf_elem_type(var_name: &str, body_text: &str) -> (&'static str, NativeToken) {
    let needle_dot = format!("{var_name}.buf");
    let needle_arr = format!("PyArray_DATA({var_name})");
    for line in body_text.lines() {
        if line.contains(&needle_dot) || line.contains(&needle_arr) {
            if line.contains("double") {
                return ("double", NativeToken::BufF64);
            }
            if line.contains("float") {
                return ("float", NativeToken::BufF32);
            }
            if line.contains("int64_t") || line.contains("long long") {
                return ("int64_t", NativeToken::BufI64);
            }
            if line.contains("int32_t") || line.contains("int *") || line.contains("int*)") {
                return ("int32_t", NativeToken::BufI32);
            }
            if line.contains("uint8_t") || line.contains("unsigned char") {
                return ("unsigned char", NativeToken::BufU8);
            }
        }
    }
    if body_text.contains("sizeof(double)") {
        ("double", NativeToken::BufF64)
    } else if body_text.contains("sizeof(float)") {
        ("float", NativeToken::BufF32)
    } else if body_text.contains("sizeof(int64_t)") || body_text.contains("sizeof(long long)") {
        ("int64_t", NativeToken::BufI64)
    } else if body_text.contains("sizeof(int32_t)") || body_text.contains("sizeof(int)") {
        ("int32_t", NativeToken::BufI32)
    } else {
        ("unsigned char", NativeToken::BufU8)
    }
}

fn rewrite_pyarray_macros(text: &str, arr_name: &str) -> String {
    let mut s = text.replace(
        &format!("PyArray_DATA({arr_name})"),
        &format!("((void *)__buf_{arr_name})"),
    );
    s = s.replace(
        &format!("PyArray_SIZE({arr_name})"),
        &format!("((Py_ssize_t)__len_{arr_name})"),
    );
    s = s.replace(
        &format!("PyArray_DIM({arr_name}, 0)"),
        &format!("((Py_ssize_t)__len_{arr_name})"),
    );
    s = s.replace(
        &format!("PyArray_DIM({arr_name},0)"),
        &format!("((Py_ssize_t)__len_{arr_name})"),
    );
    s
}

fn is_py_buffer_type(ty: &str) -> bool {
    let t = ty.trim();
    t == "Py_buffer" || t == "struct bufferinfo" || t == "Py_buffer *"
}

fn classify(f: &AstNode, src: &str, abi: Abi) -> Result<Kernel, String> {
    let Some(body) = f.children.iter().find(|c| c.kind == "CompoundStmt") else {
        return Err("no function body".into());
    };
    let as_table = match abi {
        Abi::CApi => CAPI_AS,
        Abi::Hpy => HPY_AS,
        Abi::Pybind11 | Abi::Nanobind => return Err("C++ module handled separately".into()),
    };
    let mut items: Vec<Item> = Vec::new();
    let mut marshalled: BTreeMap<usize, KernelParam> = BTreeMap::new();
    let mut plain_vars: Vec<VarInfo> = Vec::new();
    let mut buffer_vars: Vec<String> = Vec::new();
    let mut pyobj_vars: Vec<String> = Vec::new();
    let mut obj_to_buf: BTreeMap<String, (String, bool)> = BTreeMap::new();
    let mut parse_fmt: Option<String> = None;
    let mut parse_targets: Vec<String> = Vec::new();
    let mut ret: Option<(String, NativeToken, String)> = None;
    let count = body.children.len();

    for (i, st) in body.children.iter().enumerate() {
        let last = i + 1 == count;
        let raw_st = slice(src, st).trim();

        // Strip `PyBuffer_Release(&v);` and `Py_INCREF(Py_None);` marshaling cleanup.
        if raw_st.starts_with("PyBuffer_Release(")
            || raw_st.starts_with("pyc_PyBuffer_Release(")
            || (raw_st.contains("Py_INCREF") && raw_st.contains("Py_None"))
        {
            continue;
        }
        if last && (raw_st.contains("Py_RETURN_NONE") || raw_st == "return Py_None;") {
            ret = Some(("void".to_owned(), NativeToken::Void, String::new()));
            continue;
        }

        match st.kind.as_str() {
            "DeclStmt" => {
                let vars: Vec<&AstNode> =
                    st.children.iter().filter(|c| c.kind == "VarDecl").collect();
                let mut marshal_count = 0usize;
                let mut names = Vec::new();
                for v in &vars {
                    let info = var_info(v)
                        .ok_or_else(|| format!("declaration `{}` has unknown type", v.spelling))?;
                    names.push(info.name.clone());
                    if is_py_buffer_type(&info.c_type) {
                        buffer_vars.push(info.name.clone());
                    } else if info.c_type == "PyObject *" {
                        pyobj_vars.push(info.name.clone());
                    } else if let Some(call) = find_call(v, as_table) {
                        if info.is_pointer {
                            return Err(format!("declaration `{}` is not a scalar", info.name));
                        }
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
                                py_name: info.name.clone(),
                                c_type: info.c_type.clone(),
                                token: tok,
                                is_derived_len: false,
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
                    } else if cond.contains("PyObject_GetBuffer") {
                        let call = find_call(st, &[("PyObject_GetBuffer", "")])
                            .ok_or("malformed PyObject_GetBuffer guard")?;
                        let call_arguments = call_args(src, call);
                        if call_arguments.len() >= 2 {
                            let obj_name = call_arguments[0].trim().to_owned();
                            let buf_name = call_arguments[1]
                                .trim()
                                .trim_start_matches('&')
                                .trim()
                                .to_owned();
                            let writable = call_arguments
                                .get(2)
                                .is_some_and(|flags| flags.contains("WRITABLE"));
                            obj_to_buf.insert(obj_name, (buf_name, writable));
                        }
                    }
                } else {
                    items.push(Item::Stmt(statement_text(src, st)));
                }
            }
            "ReturnStmt" if last => {
                if raw_st.contains("Py_None") {
                    ret = Some(("void".to_owned(), NativeToken::Void, String::new()));
                } else {
                    let call = find_call(st, FROM_CALLS).ok_or(
                        "final return does not box a scalar with a supported *_From* call",
                    )?;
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
            }
            "ReturnStmt" => return Err("early return inside the entry point".into()),
            "NullStmt" => {}
            _ => items.push(Item::Stmt(statement_text(src, st))),
        }
    }

    let (ret_type, ret_token, ret_expr) =
        ret.ok_or("entry point does not end in a scalar boxing return or Py_RETURN_NONE")?;

    // Collect raw kernel text to infer buffer element types accurately.
    let mut raw_body = String::new();
    for item in &items {
        match item {
            Item::Decl { text, .. } | Item::Stmt(text) => {
                raw_body.push_str(text);
                raw_body.push('\n');
            }
        }
    }
    raw_body.push_str(&ret_expr);

    let mut stripped_decl_names: Vec<String> = Vec::new();
    let mut synth_buf_locals: Vec<(String, &'static str)> = Vec::new();
    let mut numpy_arr_vars: Vec<String> = Vec::new();

    let params: Vec<KernelParam> = if let Some(fmt) = &parse_fmt {
        if !marshalled.is_empty() {
            return Err("mixes PyArg_ParseTuple with direct conversions".into());
        }
        let codes = parse_format(fmt)?;
        if codes.len() != parse_targets.len() {
            return Err("format arity does not match output arguments".into());
        }
        let mut out = Vec::new();
        for (item, name) in codes.iter().zip(&parse_targets) {
            match *item {
                FmtItem::Scalar(code) => {
                    let info = plain_vars
                        .iter()
                        .find(|v| &v.name == name && !v.is_pointer)
                        .ok_or_else(|| format!("output `{name}` has no scalar declaration"))?;
                    let tok = info
                        .token
                        .ok_or_else(|| format!("unsupported type `{}`", info.c_type))?;
                    if !format_matches(code, tok) {
                        return Err(format!(
                            "format `{code}` does not match declared type `{}`",
                            info.c_type
                        ));
                    }
                    stripped_decl_names.push(info.name.clone());
                    out.push(KernelParam {
                        name: info.name.clone(),
                        py_name: info.name.clone(),
                        c_type: info.c_type.clone(),
                        token: tok,
                        is_derived_len: false,
                    });
                }
                FmtItem::BufferRo | FmtItem::BufferRw => {
                    if !buffer_vars.contains(name) {
                        return Err(format!("buffer output `{name}` is not a Py_buffer"));
                    }
                    let (elem_c, buf_tok) = infer_buf_elem_type(name, &raw_body);
                    let const_kw = if *item == FmtItem::BufferRo {
                        "const "
                    } else {
                        ""
                    };
                    stripped_decl_names.push(name.clone());
                    synth_buf_locals.push((name.clone(), elem_c));
                    out.push(KernelParam {
                        name: format!("__buf_{name}"),
                        py_name: name.clone(),
                        c_type: format!("{const_kw}{elem_c} *"),
                        token: buf_tok,
                        is_derived_len: false,
                    });
                    out.push(KernelParam {
                        name: format!("__len_{name}"),
                        py_name: name.clone(),
                        c_type: "long long".to_owned(),
                        token: NativeToken::I64,
                        is_derived_len: true,
                    });
                }
                FmtItem::Object => {
                    if !pyobj_vars.contains(name) {
                        return Err(format!("object output `{name}` is not a PyObject *"));
                    }
                    if let Some((buf_var, writable)) = obj_to_buf.get(name) {
                        if !buffer_vars.contains(buf_var) {
                            return Err(format!("buffer `{buf_var}` has no Py_buffer declaration"));
                        }
                        let (elem_c, buf_tok) = infer_buf_elem_type(buf_var, &raw_body);
                        let const_kw = if *writable { "" } else { "const " };
                        stripped_decl_names.push(name.clone());
                        stripped_decl_names.push(buf_var.clone());
                        synth_buf_locals.push((buf_var.clone(), elem_c));
                        out.push(KernelParam {
                            name: format!("__buf_{buf_var}"),
                            py_name: name.clone(),
                            c_type: format!("{const_kw}{elem_c} *"),
                            token: buf_tok,
                            is_derived_len: false,
                        });
                        out.push(KernelParam {
                            name: format!("__len_{buf_var}"),
                            py_name: name.clone(),
                            c_type: "long long".to_owned(),
                            token: NativeToken::I64,
                            is_derived_len: true,
                        });
                    } else if raw_body.contains(&format!("PyArray_DATA({name})")) {
                        let (elem_c, buf_tok) = infer_buf_elem_type(name, &raw_body);
                        stripped_decl_names.push(name.clone());
                        numpy_arr_vars.push(name.clone());
                        out.push(KernelParam {
                            name: format!("__buf_{name}"),
                            py_name: name.clone(),
                            c_type: format!("{elem_c} *"),
                            token: buf_tok,
                            is_derived_len: false,
                        });
                        out.push(KernelParam {
                            name: format!("__len_{name}"),
                            py_name: name.clone(),
                            c_type: "long long".to_owned(),
                            token: NativeToken::I64,
                            is_derived_len: true,
                        });
                    } else {
                        return Err(format!(
                            "object argument `{name}` is not unpacked into a Py_buffer or PyArray"
                        ));
                    }
                }
            }
        }
        out
    } else {
        for (expected, idx) in marshalled.keys().enumerate() {
            if expected != *idx {
                return Err("non-contiguous argument indexes".into());
            }
        }
        let collected: Vec<KernelParam> = marshalled.into_values().collect();
        for p in &collected {
            stripped_decl_names.push(p.name.clone());
        }
        collected
    };

    let mut body_text = String::new();
    for (buf_var, elem_c) in &synth_buf_locals {
        let _ = writeln!(
            body_text,
            "    struct {{ void *buf; Py_ssize_t len; Py_ssize_t itemsize; }} {buf_var} = {{ (void *)__buf_{buf_var}, (Py_ssize_t)(__len_{buf_var} * (long long)sizeof({elem_c})), (Py_ssize_t)sizeof({elem_c}) }};"
        );
    }

    let rewrite_all = |s: &str| -> String {
        let mut cur = s.to_owned();
        for arr in &numpy_arr_vars {
            cur = rewrite_pyarray_macros(&cur, arr);
        }
        cur
    };

    for item in &items {
        match item {
            Item::Decl { names, text } => {
                let hits = names
                    .iter()
                    .filter(|n| stripped_decl_names.contains(n))
                    .count();
                if hits == names.len() {
                    continue;
                }
                if hits > 0 {
                    return Err("declaration mixes parameters and locals".into());
                }
                let rewritten = rewrite_all(text);
                if let Some(bad) = touches_python(&rewritten) {
                    return Err(format!("kernel declaration touches `{bad}`"));
                }
                let _ = writeln!(body_text, "    {rewritten}");
            }
            Item::Stmt(text) => {
                let rewritten = rewrite_all(text);
                if let Some(bad) = touches_python(&rewritten) {
                    return Err(format!(
                        "kernel touches Python state (`{bad}`): raises or reads objects"
                    ));
                }
                let _ = writeln!(body_text, "    {rewritten}");
            }
        }
    }
    let final_ret_expr = rewrite_all(&ret_expr);
    if !final_ret_expr.is_empty()
        && let Some(bad) = touches_python(&final_ret_expr)
    {
        return Err(format!("returned expression touches `{bad}`"));
    }
    Ok(Kernel {
        params,
        body: body_text,
        ret_type,
        ret_token,
        ret_expr: final_ret_expr,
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

/// Splits every scalar- or buffer-kernel extension entry point of `source` into boxed and unboxed
/// entries (supports CPython C-API, HPy, `pybind11`, and `nanobind`).
pub fn extract_kernels(source: &Path, opts: &ExtractOptions) -> Result<Extraction, String> {
    let text =
        fs::read_to_string(source).map_err(|e| format!("cannot read {}: {e}", source.display()))?;
    if let Some((abi, _)) = crate::cpp_extract::detect_cpp_module(&text) {
        return crate::cpp_extract::extract_cpp_bindings(&text, abi);
    }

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
                if k.ret_token == NativeToken::Void {
                    let _ = writeln!(
                        appended,
                        "\n__attribute__((visibility(\"default\")))\nvoid {symbol}({plist}) {{\n{}}}",
                        k.body
                    );
                } else {
                    let _ = writeln!(
                        appended,
                        "\n__attribute__((visibility(\"default\")))\n{} {symbol}({plist}) {{\n{}    return ({});\n}}",
                        k.ret_type, k.body, k.ret_expr
                    );
                }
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
        let py_names: Vec<&str> = e
            .params
            .iter()
            .filter(|p| !p.is_derived_len)
            .map(|p| p.py_name.as_str())
            .collect();
        let _ = writeln!(out, "def {}({}):", e.py_name, py_names.join(", "));
        let mut call = format!(
            "__pyc_native__({}, {}, {}",
            lit(so_path),
            lit(&e.symbol),
            lit(&e.signature())
        );
        for p in &e.params {
            call.push_str(", ");
            if p.is_derived_len {
                let _ = write!(call, "len({})", p.py_name);
            } else {
                call.push_str(&p.py_name);
            }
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
