//! Phase 38 — Indentation-Aware Cython (`.pyx` / `.pxd`) Parser (`pyc-cc` 2.0).
//!
//! Parses Cython `.pxd` declaration files and `.pyx` implementation files into [`PyxModule`]
//! with line-numbered diagnostics and zero panics.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::pyx_ast::{
    FieldAccess, FuncKind, PyxCimport, PyxClassDef, PyxClassField, PyxDirectives, PyxEnumDef,
    PyxExternBlock, PyxExternFn, PyxFuncDef, PyxItem, PyxLocalDecl, PyxModule, PyxParam, PyxStmt,
    PyxStructDef, PyxType, PyxTypedef,
};

#[derive(Debug, Clone)]
struct SrcLine {
    lineno: usize,
    indent: usize,
    text: String,
}

fn preprocess_lines(src: &str) -> Vec<SrcLine> {
    let raw: Vec<&str> = src.lines().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let lineno = i + 1;
        let line = raw[i];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        // Keep `# cython:` directive comments; drop ordinary comment-only lines.
        if trimmed.starts_with('#') {
            if trimmed.starts_with("# cython:") || trimmed.starts_with("#cython:") {
                out.push(SrcLine {
                    lineno,
                    indent: count_indent(line),
                    text: trimmed.to_owned(),
                });
            }
            i += 1;
            continue;
        }
        let indent = count_indent(line);
        let mut combined = strip_inline_comment(line).trim_end().to_owned();
        // Join explicit `\` continuations and unbalanced `(` / `[` / `{` lines.
        while combined.ends_with('\\') || !is_brackets_balanced(&combined) {
            if combined.ends_with('\\') {
                combined.pop();
            }
            i += 1;
            if i >= raw.len() {
                break;
            }
            combined.push(' ');
            combined.push_str(strip_inline_comment(raw[i]).trim());
        }
        let clean = combined.trim().to_owned();
        if !clean.is_empty() {
            out.push(SrcLine {
                lineno,
                indent,
                text: clean,
            });
        }
        i += 1;
    }
    out
}

fn count_indent(line: &str) -> usize {
    let mut n = 0usize;
    for b in line.bytes() {
        match b {
            b' ' => n += 1,
            b'\t' => n += 4,
            _ => break,
        }
    }
    n
}

fn strip_inline_comment(s: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut prev_bs = false;
    for (idx, c) in s.char_indices() {
        if let Some(q) = quote {
            if prev_bs {
                prev_bs = false;
            } else if c == '\\' {
                prev_bs = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        if c == '"' || c == '\'' {
            quote = Some(c);
        } else if c == '#' {
            return &s[..idx];
        }
    }
    s
}

fn is_brackets_balanced(s: &str) -> bool {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut prev_bs = false;
    for c in s.chars() {
        if let Some(q) = quote {
            if prev_bs {
                prev_bs = false;
            } else if c == '\\' {
                prev_bs = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
    }
    depth <= 0
}

/// Splits `s` on `sep` at bracket/string nesting depth 0.
pub(crate) fn split_top_level(s: &str, sep: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut prev_bs = false;
    for c in s.chars() {
        if let Some(q) = quote {
            cur.push(c);
            if prev_bs {
                prev_bs = false;
            } else if c == '\\' {
                prev_bs = true;
            } else if c == q {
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

fn find_top_level_char(s: &str, needle: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut prev_bs = false;
    for (idx, c) in s.char_indices() {
        if let Some(q) = quote {
            if prev_bs {
                prev_bs = false;
            } else if c == '\\' {
                prev_bs = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ch if ch == needle && depth == 0 => return Some(idx),
            _ => {}
        }
    }
    None
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parses a Cython / C type string into [`PyxType`].
pub fn parse_pyx_type(raw: &str) -> Result<PyxType, String> {
    let mut s = raw.trim();
    if s.is_empty() {
        return Err("empty Cython type".into());
    }
    let mut is_const = false;
    if let Some(rest) = s.strip_prefix("const ") {
        is_const = true;
        s = rest.trim();
    }
    // Pointer suffix `T*`, `T**`
    if let Some(base) = s.strip_suffix('*') {
        let inner = parse_pyx_type(base.trim())?;
        return Ok(PyxType::Pointer {
            inner: Box::new(inner),
            is_const,
        });
    }
    // Bracket suffix: either memoryview `double[:, ::1]` or fixed array `double[64]`
    if let Some(lbr) = s.find('[')
        && s.ends_with(']')
    {
        let base_str = s[..lbr].trim();
        let inside = s[lbr + 1..s.len() - 1].trim();
        let elem = parse_pyx_type(base_str)?;
        if inside.contains(':') {
            let dims: Vec<&str> = inside.split(',').map(str::trim).collect();
            let c_contig = dims.last().is_some_and(|d| d.contains("::1"));
            return Ok(PyxType::MemoryView {
                elem: Box::new(elem),
                ndim: dims.len().max(1),
                c_contig,
                is_const,
            });
        }
        if let Ok(len) = inside.parse::<usize>() {
            return Ok(PyxType::FixedArray {
                elem: Box::new(elem),
                len,
            });
        }
        return Err(format!("unsupported bracketed Cython type `{raw}`"));
    }

    // Strip leading `struct ` / `union ` / `enum `
    for kw in ["struct ", "union ", "enum "] {
        if let Some(rest) = s.strip_prefix(kw) {
            let name = rest.trim();
            if is_ident(name) {
                return Ok(PyxType::Named(name.to_owned()));
            }
        }
    }

    let norm: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let ty = match norm.as_str() {
        "void" => PyxType::Void,
        "bint" | "bool" | "_Bool" => PyxType::Bool,
        "char" | "signed char" | "int8_t" => PyxType::I8,
        "unsigned char" | "uint8_t" => PyxType::U8,
        "short" | "short int" | "signed short" | "int16_t" => PyxType::I16,
        "unsigned short" | "unsigned short int" | "uint16_t" => PyxType::U16,
        "int" | "signed int" | "signed" | "int32_t" => PyxType::I32,
        "unsigned int" | "unsigned" | "uint32_t" => PyxType::U32,
        "long" | "long int" | "signed long" | "long long" | "long long int"
        | "signed long long" | "int64_t" | "intptr_t" => PyxType::I64,
        "unsigned long"
        | "unsigned long int"
        | "unsigned long long"
        | "unsigned long long int"
        | "uint64_t"
        | "uintptr_t" => PyxType::U64,
        "size_t" => PyxType::SizeT,
        "Py_ssize_t" | "ssize_t" => PyxType::PySsizeT,
        "float" => PyxType::F32,
        "double" | "long double" => PyxType::F64,
        "object" => PyxType::Object,
        other if is_ident(other) => PyxType::Named(other.to_owned()),
        other => return Err(format!("unrecognized Cython type `{other}`")),
    };
    Ok(ty)
}

/// Splits a C declarator `type [*...] name[N]` into `(PyxType, ident)`.
fn parse_typed_decl(raw: &str) -> Result<(PyxType, String), String> {
    let s = raw.trim();
    // Handle trailing fixed array on name: `double buf[64]`
    let (lhs, arr_len) = if let Some(lbr) = s.rfind('[')
        && s.ends_with(']')
    {
        let inside = s[lbr + 1..s.len() - 1].trim();
        if !inside.contains(':')
            && let Ok(n) = inside.parse::<usize>()
        {
            (s[..lbr].trim(), Some(n))
        } else {
            (s, None)
        }
    } else {
        (s, None)
    };

    // Split off trailing identifier (allowing `*name` without space, e.g., `double *p`).
    let mut end_ident = lhs.len();
    while end_ident > 0
        && lhs
            .as_bytes()
            .get(end_ident - 1)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
    {
        end_ident -= 1;
    }
    let name = &lhs[end_ident..];
    let ty_part = lhs[..end_ident].trim();
    if !is_ident(name) || ty_part.is_empty() {
        return Err(format!("cannot parse typed declaration `{raw}`"));
    }
    let mut ty = parse_pyx_type(ty_part)?;
    if let Some(n) = arr_len {
        ty = PyxType::FixedArray {
            elem: Box::new(ty),
            len: n,
        };
    }
    Ok((ty, name.to_owned()))
}

fn apply_directive_kv(dir: &mut PyxDirectives, key: &str, val: &str) {
    let flag = match val.trim() {
        "True" | "true" | "1" => true,
        "False" | "false" | "0" => false,
        _ => return,
    };
    match key.trim() {
        "boundscheck" => dir.boundscheck = flag,
        "wraparound" => dir.wraparound = flag,
        "cdivision" => dir.cdivision = flag,
        "nonecheck" => dir.nonecheck = flag,
        "initializedcheck" => dir.initializedcheck = flag,
        _ => {}
    }
}

fn parse_directive_decorator(line: &str, dir: &mut PyxDirectives) -> bool {
    let t = line.trim();
    let Some(rest) = t.strip_prefix("@cython.") else {
        return false;
    };
    if let Some(lp) = rest.find('(')
        && rest.ends_with(')')
    {
        let key = rest[..lp].trim();
        let val = rest[lp + 1..rest.len() - 1].trim();
        apply_directive_kv(dir, key, val);
        return true;
    }
    false
}

/// Parses a `.pyx` (or `.pxd`) source string into [`PyxModule`], automatically loading
/// sibling `.pxd` files and `cimport`ed `.pxd` modules from `search_paths`.
pub fn parse_pyx_source(
    src: &str,
    source_path: Option<&Path>,
    search_paths: &[PathBuf],
) -> Result<PyxModule, String> {
    let mut module = PyxModule::default();
    let mut loaded_pxds: BTreeSet<PathBuf> = BTreeSet::new();

    // Auto-load matching sibling `<stem>.pxd` if `source_path` is `<stem>.pyx`.
    if let Some(sp) = source_path
        && sp.extension().is_some_and(|e| e == "pyx")
    {
        let pxd = sp.with_extension("pxd");
        if pxd.is_file() {
            let canon = fs::canonicalize(&pxd).unwrap_or_else(|_| pxd.clone());
            if loaded_pxds.insert(canon) {
                let pxd_src = fs::read_to_string(&pxd)
                    .map_err(|e| format!("failed to read sibling {}: {e}", pxd.display()))?;
                parse_into_module(&pxd_src, true, search_paths, &mut loaded_pxds, &mut module)?;
            }
        }
    }

    let is_pxd = source_path.is_some_and(|p| p.extension().is_some_and(|e| e == "pxd"));
    parse_into_module(src, is_pxd, search_paths, &mut loaded_pxds, &mut module)?;
    Ok(module)
}

fn parse_into_module(
    src: &str,
    is_pxd: bool,
    search_paths: &[PathBuf],
    loaded_pxds: &mut BTreeSet<PathBuf>,
    module: &mut PyxModule,
) -> Result<(), String> {
    let lines = preprocess_lines(src);
    let mut idx = 0usize;
    let mut pending_decorators: Vec<String> = Vec::new();
    let mut pending_dir = module.directives;

    while idx < lines.len() {
        let cur = &lines[idx];
        let t = cur.text.as_str();

        // File-level `# cython: k=v, ...` directive comment
        if let Some(rest) = t
            .strip_prefix("# cython:")
            .or_else(|| t.strip_prefix("#cython:"))
        {
            for kv in rest.split(',') {
                if let Some((k, v)) = kv.split_once('=') {
                    apply_directive_kv(&mut module.directives, k, v);
                    apply_directive_kv(&mut pending_dir, k, v);
                }
            }
            idx += 1;
            continue;
        }

        // Decorators
        if t.starts_with('@') {
            if !parse_directive_decorator(t, &mut pending_dir) {
                pending_decorators.push(t.to_owned());
            }
            idx += 1;
            continue;
        }

        // `cimport ...` / `from ... cimport ...` / `from cython.parallel import prange`
        if t.starts_with("cimport ") || (t.starts_with("from ") && t.contains(" cimport ")) {
            let ci = parse_cimport(t, cur.lineno)?;
            resolve_cimport(&ci, search_paths, loaded_pxds, module)?;
            module.items.push(PyxItem::Cimport(ci));
            idx += 1;
            continue;
        }
        if t.starts_with("from cython.parallel import ") && t.contains("prange") {
            module.uses_prange = true;
            idx += 1;
            continue;
        }

        // `cdef extern from "...":`
        if t.starts_with("cdef extern from ") {
            let (blk, next_idx) = parse_extern_block(&lines, idx)?;
            register_extern_block(&blk, module);
            module.items.push(PyxItem::Extern(blk));
            idx = next_idx;
            continue;
        }

        // `cdef struct` / `ctypedef struct` / `cdef union` / `ctypedef union`
        if t.starts_with("cdef struct ")
            || t.starts_with("ctypedef struct ")
            || t.starts_with("cdef union ")
            || t.starts_with("ctypedef union ")
        {
            let (st, next_idx) = parse_struct_def(&lines, idx)?;
            module.structs.insert(st.name.clone());
            module.items.push(PyxItem::Struct(st));
            idx = next_idx;
            continue;
        }

        // `cdef enum` / `ctypedef enum`
        if t.starts_with("cdef enum") || t.starts_with("ctypedef enum") {
            let (en, next_idx) = parse_enum_def(&lines, idx)?;
            if let Some(n) = &en.name {
                module.enums.insert(n.clone());
            }
            module.items.push(PyxItem::Enum(en));
            idx = next_idx;
            continue;
        }

        // `ctypedef <type> <alias>`
        if let Some(rest) = t.strip_prefix("ctypedef ") {
            let (target, alias) =
                parse_typed_decl(rest).map_err(|e| format!("line {}: {e}", cur.lineno))?;
            module.typedefs.insert(alias.clone(), target.clone());
            module.items.push(PyxItem::Typedef(PyxTypedef {
                alias,
                target,
                line: cur.lineno,
            }));
            idx += 1;
            continue;
        }

        // `cdef class Name:`
        if t.starts_with("cdef class ") {
            let (cls, next_idx) = parse_cdef_class(&lines, idx, pending_dir)?;
            module.ext_classes.insert(cls.name.clone());
            // In `.pxd`, class declarations are merged if redefined in `.pyx`.
            if !is_pxd
                || !module
                    .items
                    .iter()
                    .any(|it| matches!(it, PyxItem::Class(c) if c.name == cls.name))
            {
                module.items.push(PyxItem::Class(cls));
            }
            pending_decorators.clear();
            pending_dir = module.directives;
            idx = next_idx;
            continue;
        }

        // `def` / `cpdef` / `cdef` function
        if is_func_header(t) {
            let (func, next_idx) = parse_func_def(
                &lines,
                idx,
                pending_dir,
                std::mem::take(&mut pending_decorators),
                is_pxd,
            )?;
            if !is_pxd || !func.body.is_empty() {
                module.items.push(PyxItem::Func(func));
            }
            pending_dir = module.directives;
            idx = next_idx;
            continue;
        }

        // Top-level `cdef <type> x = ...` global variable
        if t.starts_with("cdef ") && !t.ends_with(':') {
            let decls = parse_cdef_var_line(t, cur.lineno)?;
            module.items.push(PyxItem::PyStmt(PyxStmt::CdefVars(decls)));
            idx += 1;
            continue;
        }

        // Plain Python statement or compound block at module scope
        let (stmt, next_idx) = parse_stmt(&lines, idx)?;
        module.items.push(PyxItem::PyStmt(stmt));
        pending_decorators.clear();
        pending_dir = module.directives;
        idx = next_idx;
    }

    Ok(())
}

fn parse_cimport(line: &str, lineno: usize) -> Result<PyxCimport, String> {
    if let Some(rest) = line.strip_prefix("cimport ") {
        let rest = rest.trim();
        let (module, alias) = if let Some((m, a)) = rest.split_once(" as ") {
            (m.trim().to_owned(), Some(a.trim().to_owned()))
        } else {
            (rest.to_owned(), None)
        };
        return Ok(PyxCimport::Module {
            module,
            alias,
            line: lineno,
        });
    }
    if let Some(rest) = line.strip_prefix("from ")
        && let Some((mod_part, names_part)) = rest.split_once(" cimport ")
    {
        let names_clean = names_part
            .trim()
            .trim_start_matches('(')
            .trim_end_matches(')');
        let mut names = Vec::new();
        for item in names_clean.split(',') {
            let it = item.trim();
            if it.is_empty() {
                continue;
            }
            if let Some((n, a)) = it.split_once(" as ") {
                names.push((n.trim().to_owned(), Some(a.trim().to_owned())));
            } else {
                names.push((it.to_owned(), None));
            }
        }
        return Ok(PyxCimport::From {
            module: mod_part.trim().to_owned(),
            names,
            line: lineno,
        });
    }
    Err(format!("line {lineno}: invalid cimport `{line}`"))
}

fn resolve_cimport(
    ci: &PyxCimport,
    search_paths: &[PathBuf],
    loaded_pxds: &mut BTreeSet<PathBuf>,
    module: &mut PyxModule,
) -> Result<(), String> {
    let mod_name = match ci {
        PyxCimport::Module { module: m, .. } => m.as_str(),
        PyxCimport::From {
            module: m, names, ..
        } => {
            if m == "cython.parallel" && names.iter().any(|(n, _)| n == "prange") {
                module.uses_prange = true;
                return Ok(());
            }
            m.as_str()
        }
    };
    // Built-in Cython virtual cimport packages (`cython`, `libc.*`, `cpython.*`).
    if mod_name == "cython"
        || mod_name.starts_with("cython.")
        || mod_name.starts_with("libc.")
        || mod_name == "libc"
    {
        return Ok(());
    }
    // Search `search_paths` for `<mod_name>.pxd` (dotted paths mapped to `/`).
    let rel = format!("{}.pxd", mod_name.replace('.', "/"));
    for dir in search_paths {
        let candidate = dir.join(&rel);
        if candidate.is_file() {
            let canon = fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
            if loaded_pxds.insert(canon) {
                let pxd_src = fs::read_to_string(&candidate)
                    .map_err(|e| format!("failed to read {}: {e}", candidate.display()))?;
                parse_into_module(&pxd_src, true, search_paths, loaded_pxds, module)?;
            }
            return Ok(());
        }
    }
    Ok(())
}

fn register_extern_block(blk: &PyxExternBlock, module: &mut PyxModule) {
    for td in &blk.typedefs {
        module.typedefs.insert(td.alias.clone(), td.target.clone());
    }
    for st in &blk.structs {
        module.structs.insert(st.name.clone());
    }
    for en in &blk.enums {
        if let Some(n) = &en.name {
            module.enums.insert(n.clone());
        }
    }
    for f in &blk.functions {
        module
            .extern_fns
            .insert(f.name.clone(), (blk.header.clone(), f.clone()));
    }
    for (_, cname) in &blk.constants {
        module.extern_consts.insert(cname.clone());
    }
}

fn parse_extern_block(lines: &[SrcLine], start: usize) -> Result<(PyxExternBlock, usize), String> {
    let hdr_line = &lines[start];
    let after = hdr_line
        .text
        .strip_prefix("cdef extern from ")
        .ok_or_else(|| format!("line {}: malformed cdef extern", hdr_line.lineno))?;
    let header_raw = after
        .split(':')
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .to_owned();
    let base_indent = hdr_line.indent;
    let mut blk = PyxExternBlock {
        header: header_raw,
        functions: Vec::new(),
        structs: Vec::new(),
        enums: Vec::new(),
        typedefs: Vec::new(),
        constants: Vec::new(),
        line: hdr_line.lineno,
    };

    let mut idx = start + 1;
    while idx < lines.len() && lines[idx].indent > base_indent {
        let cur = &lines[idx];
        let t = cur.text.as_str();
        if t == "pass" {
            idx += 1;
            continue;
        }
        if t.starts_with("struct ")
            || t.starts_with("ctypedef struct ")
            || t.starts_with("cdef struct ")
            || t.starts_with("union ")
            || t.starts_with("ctypedef union ")
        {
            let (st, next_i) = parse_struct_def(lines, idx)?;
            blk.structs.push(st);
            idx = next_i;
            continue;
        }
        if t.starts_with("enum") || t.starts_with("ctypedef enum") || t.starts_with("cdef enum") {
            let (en, next_i) = parse_enum_def(lines, idx)?;
            blk.enums.push(en);
            idx = next_i;
            continue;
        }
        if let Some(rest) = t.strip_prefix("ctypedef ") {
            let (target, alias) =
                parse_typed_decl(rest).map_err(|e| format!("line {}: {e}", cur.lineno))?;
            blk.typedefs.push(PyxTypedef {
                alias,
                target,
                line: cur.lineno,
            });
            idx += 1;
            continue;
        }
        // Function prototype inside extern block: `double sin(double x) nogil`
        if let Some(lp) = t.find('(')
            && let Some(rp) = t.rfind(')')
        {
            let before = t[..lp].trim();
            let params_raw = &t[lp + 1..rp];
            let suffix = &t[rp + 1..];
            let (ret_ty, name) = parse_typed_decl(before)
                .map_err(|e| format!("line {}: extern fn: {e}", cur.lineno))?;
            let params = parse_params(params_raw, cur.lineno)?;
            blk.functions.push(PyxExternFn {
                ret_ty,
                name,
                params,
                nogil: suffix.contains("nogil"),
                line: cur.lineno,
            });
            idx += 1;
            continue;
        }
        // Extern C constant: `double M_PI`
        let clean = t.strip_prefix("const ").unwrap_or(t);
        if let Ok((ty, cname)) = parse_typed_decl(clean) {
            blk.constants.push((ty, cname));
        }
        idx += 1;
    }
    Ok((blk, idx))
}

fn parse_struct_def(lines: &[SrcLine], start: usize) -> Result<(PyxStructDef, usize), String> {
    let hdr = &lines[start];
    let t = hdr.text.trim_end_matches(':').trim();
    let is_typedef = t.starts_with("ctypedef ");
    let is_union = t.contains("union ");
    let name = t
        .split_whitespace()
        .last()
        .filter(|s| is_ident(s))
        .ok_or_else(|| {
            format!(
                "line {}: invalid struct/union header `{}`",
                hdr.lineno, hdr.text
            )
        })?
        .to_owned();
    let base_indent = hdr.indent;
    let mut fields = Vec::new();
    let mut idx = start + 1;
    while idx < lines.len() && lines[idx].indent > base_indent {
        let fl = &lines[idx];
        let ft = fl.text.as_str();
        if ft == "pass" {
            idx += 1;
            continue;
        }
        // Allow comma-separated fields of same type: `double x, y, z`
        let decls = parse_typed_var_list(ft, fl.lineno)?;
        for d in decls {
            fields.push((d.ty, d.name));
        }
        idx += 1;
    }
    Ok((
        PyxStructDef {
            name,
            is_union,
            is_typedef,
            fields,
            line: hdr.lineno,
        },
        idx,
    ))
}

fn parse_enum_def(lines: &[SrcLine], start: usize) -> Result<(PyxEnumDef, usize), String> {
    let hdr = &lines[start];
    let t = hdr.text.trim_end_matches(':').trim();
    let is_typedef = t.starts_with("ctypedef ");
    let after_enum = t.split("enum").nth(1).unwrap_or("").trim();
    let name = if after_enum.is_empty() {
        None
    } else if is_ident(after_enum) {
        Some(after_enum.to_owned())
    } else {
        return Err(format!(
            "line {}: invalid enum name `{after_enum}`",
            hdr.lineno
        ));
    };
    let base_indent = hdr.indent;
    let mut variants = Vec::new();
    let mut idx = start + 1;
    while idx < lines.len() && lines[idx].indent > base_indent {
        let vl = &lines[idx];
        for piece in vl.text.split(',') {
            let p = piece.trim();
            if p.is_empty() || p == "pass" {
                continue;
            }
            if let Some((k, v)) = p.split_once('=') {
                let val = parse_int_lit(v.trim()).map_err(|_| {
                    format!("line {}: invalid enum value `{}`", vl.lineno, v.trim())
                })?;
                variants.push((k.trim().to_owned(), Some(val)));
            } else if is_ident(p) {
                variants.push((p.to_owned(), None));
            }
        }
        idx += 1;
    }
    Ok((
        PyxEnumDef {
            name,
            is_typedef,
            variants,
            line: hdr.lineno,
        },
        idx,
    ))
}

fn parse_int_lit(s: &str) -> Result<i64, String> {
    let clean = s.trim().replace('_', "");
    if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        i64::from_str_radix(hex, 16).map_err(|e| e.to_string())
    } else {
        clean.parse::<i64>().map_err(|e| e.to_string())
    }
}

fn parse_cdef_class(
    lines: &[SrcLine],
    start: usize,
    mod_dir: PyxDirectives,
) -> Result<(PyxClassDef, usize), String> {
    let hdr = &lines[start];
    let rest = hdr
        .text
        .strip_prefix("cdef class ")
        .ok_or_else(|| format!("line {}: malformed cdef class", hdr.lineno))?
        .trim_end_matches(':')
        .trim();
    let (name, base) = if let Some(lp) = rest.find('(')
        && rest.ends_with(')')
    {
        let n = rest[..lp].trim().to_owned();
        let b = rest[lp + 1..rest.len() - 1].trim();
        (n, (!b.is_empty()).then(|| b.to_owned()))
    } else {
        (rest.to_owned(), None)
    };
    let base_indent = hdr.indent;
    let mut fields = Vec::new();
    let mut methods = Vec::new();
    let mut idx = start + 1;
    let mut pending_decorators = Vec::new();
    let mut pending_dir = mod_dir;

    while idx < lines.len() && lines[idx].indent > base_indent {
        let cur = &lines[idx];
        let t = cur.text.as_str();
        if t == "pass" {
            idx += 1;
            continue;
        }
        if t.starts_with('@') {
            if !parse_directive_decorator(t, &mut pending_dir) {
                pending_decorators.push(t.to_owned());
            }
            idx += 1;
            continue;
        }
        if is_func_header(t) {
            let (m, next_i) = parse_func_def(
                lines,
                idx,
                pending_dir,
                std::mem::take(&mut pending_decorators),
                false,
            )?;
            methods.push(m);
            pending_dir = mod_dir;
            idx = next_i;
            continue;
        }
        if let Some(after_cdef) = t.strip_prefix("cdef ") {
            let (access, rest) = if let Some(r) = after_cdef.strip_prefix("public ") {
                (FieldAccess::Public, r.trim())
            } else if let Some(r) = after_cdef.strip_prefix("readonly ") {
                (FieldAccess::ReadOnly, r.trim())
            } else {
                (FieldAccess::Private, after_cdef.trim())
            };
            let decls = parse_typed_var_list(rest, cur.lineno)?;
            for d in decls {
                fields.push(PyxClassField {
                    ty: d.ty,
                    name: d.name,
                    access,
                    line: cur.lineno,
                });
            }
            idx += 1;
            continue;
        }
        idx += 1;
    }

    Ok((
        PyxClassDef {
            name,
            base,
            fields,
            methods,
            line: hdr.lineno,
        },
        idx,
    ))
}

fn is_func_header(t: &str) -> bool {
    if t.starts_with("def ") || t.starts_with("cpdef ") {
        return true;
    }
    if let Some(rest) = t.strip_prefix("cdef ") {
        if rest.starts_with("class ")
            || rest.starts_with("struct ")
            || rest.starts_with("union ")
            || rest.starts_with("enum")
            || rest.starts_with("extern ")
        {
            return false;
        }
        // A `cdef` function has `(` and either ends with `:` or (in `.pxd`) has `)` with no `=` before `(`.
        if let Some(lp) = rest.find('(') {
            let before = &rest[..lp];
            if !before.contains('=') && rest.contains(')') {
                return true;
            }
        }
    }
    false
}

fn parse_func_def(
    lines: &[SrcLine],
    start: usize,
    directives: PyxDirectives,
    decorators: Vec<String>,
    is_pxd: bool,
) -> Result<(PyxFuncDef, usize), String> {
    let hdr = &lines[start];
    let t = hdr.text.as_str();
    let (kind, rest) = if let Some(r) = t.strip_prefix("cpdef ") {
        (FuncKind::Cpdef, r.trim())
    } else if let Some(r) = t.strip_prefix("cdef ") {
        (FuncKind::Cdef, r.trim())
    } else if let Some(r) = t.strip_prefix("def ") {
        (FuncKind::Def, r.trim())
    } else {
        return Err(format!("line {}: expected def/cpdef/cdef", hdr.lineno));
    };

    let lp = rest
        .find('(')
        .ok_or_else(|| format!("line {}: missing '(' in function header", hdr.lineno))?;
    let rp = rest
        .rfind(')')
        .ok_or_else(|| format!("line {}: missing ')' in function header", hdr.lineno))?;
    let before = rest[..lp].trim();
    let params_raw = &rest[lp + 1..rp];
    let suffix = rest[rp + 1..].trim_end_matches(':').trim();

    let (ret_ty, name) = if is_ident(before) {
        (None, before.to_owned())
    } else {
        let (rt, nm) = parse_typed_decl(before)
            .map_err(|e| format!("line {}: function header `{before}`: {e}", hdr.lineno))?;
        (Some(rt), nm)
    };

    let params = parse_params(params_raw, hdr.lineno)?;
    let nogil = suffix.contains("nogil");
    let noexcept = suffix.contains("noexcept");

    let base_indent = hdr.indent;
    let mut body = Vec::new();
    let mut idx = start + 1;
    if t.ends_with(':') || (!is_pxd && idx < lines.len() && lines[idx].indent > base_indent) {
        while idx < lines.len() && lines[idx].indent > base_indent {
            let (st, next_i) = parse_stmt(lines, idx)?;
            body.push(st);
            idx = next_i;
        }
    }

    Ok((
        PyxFuncDef {
            kind,
            name,
            ret_ty,
            params,
            nogil,
            noexcept,
            directives,
            decorators,
            body,
            line: hdr.lineno,
        },
        idx,
    ))
}

fn parse_params(raw: &str, lineno: usize) -> Result<Vec<PyxParam>, String> {
    let mut params = Vec::new();
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "void" {
        return Ok(params);
    }
    for piece in split_top_level(trimmed, ',') {
        let item = piece.trim();
        if item.is_empty() {
            continue;
        }
        let (decl, default) = if let Some(eq) = find_top_level_char(item, '=') {
            (item[..eq].trim(), Some(item[eq + 1..].trim().to_owned()))
        } else {
            (item, None)
        };
        if is_ident(decl) || decl.starts_with('*') {
            params.push(PyxParam {
                ty: None,
                name: decl.to_owned(),
                default,
            });
            continue;
        }
        // Python PEP 484 annotation `x: float`
        if let Some(col) = find_top_level_char(decl, ':')
            && !decl.contains('[')
        {
            let name = decl[..col].trim();
            let ann = decl[col + 1..].trim();
            if is_ident(name) {
                let ty = parse_pyx_type(ann).ok();
                params.push(PyxParam {
                    ty,
                    name: name.to_owned(),
                    default,
                });
                continue;
            }
        }
        let (ty, name) = parse_typed_decl(decl)
            .map_err(|e| format!("line {lineno}: parameter `{item}`: {e}"))?;
        params.push(PyxParam {
            ty: Some(ty),
            name,
            default,
        });
    }
    Ok(params)
}

fn parse_cdef_var_line(line: &str, lineno: usize) -> Result<Vec<PyxLocalDecl>, String> {
    let rest = line
        .strip_prefix("cdef ")
        .ok_or_else(|| format!("line {lineno}: expected `cdef`"))?
        .trim();
    parse_typed_var_list(rest, lineno)
}

/// Parses `double a = 1.0, b, c = 2.0` or `double *p = &x` or `double buf[64]`.
fn parse_typed_var_list(rest: &str, lineno: usize) -> Result<Vec<PyxLocalDecl>, String> {
    let items = split_top_level(rest, ',');
    if items.is_empty() {
        return Err(format!("line {lineno}: empty cdef declaration"));
    }
    let first = items[0].trim();
    let (first_decl, first_init) = if let Some(eq) = find_top_level_char(first, '=') {
        (first[..eq].trim(), Some(first[eq + 1..].trim().to_owned()))
    } else {
        (first, None)
    };
    let (base_ty, first_name) =
        parse_typed_decl(first_decl).map_err(|e| format!("line {lineno}: {e}"))?;
    let mut out = vec![PyxLocalDecl {
        ty: base_ty.clone(),
        name: first_name,
        init: first_init,
        line: lineno,
    }];
    // For additional comma-separated names (`cdef double a = 0.0, b = 1.0, c`), inherit base type
    // (preserving pointer `*p` when prefixed on subsequent names!).
    let base_elem = match &base_ty {
        PyxType::Pointer { inner, .. } => (**inner).clone(),
        PyxType::FixedArray { elem, .. } => (**elem).clone(),
        other => other.clone(),
    };
    for extra in &items[1..] {
        let e = extra.trim();
        if e.is_empty() {
            continue;
        }
        let (decl, init) = if let Some(eq) = find_top_level_char(e, '=') {
            (e[..eq].trim(), Some(e[eq + 1..].trim().to_owned()))
        } else {
            (e, None)
        };
        if let Some(ptr_name) = decl.strip_prefix('*') {
            let nm = ptr_name.trim();
            if !is_ident(nm) {
                return Err(format!("line {lineno}: invalid variable `{decl}`"));
            }
            out.push(PyxLocalDecl {
                ty: PyxType::Pointer {
                    inner: Box::new(base_elem.clone()),
                    is_const: false,
                },
                name: nm.to_owned(),
                init,
                line: lineno,
            });
        } else if is_ident(decl) {
            out.push(PyxLocalDecl {
                ty: base_ty.clone(),
                name: decl.to_owned(),
                init,
                line: lineno,
            });
        } else {
            let (ty, nm) = parse_typed_decl(decl).map_err(|err| format!("line {lineno}: {err}"))?;
            out.push(PyxLocalDecl {
                ty,
                name: nm,
                init,
                line: lineno,
            });
        }
    }
    Ok(out)
}

fn parse_stmt(lines: &[SrcLine], start: usize) -> Result<(PyxStmt, usize), String> {
    let cur = &lines[start];
    let t = cur.text.as_str();
    let base_indent = cur.indent;

    // `cdef <type> ...` local declaration
    if t.starts_with("cdef ") && !t.ends_with(':') {
        let decls = parse_cdef_var_line(t, cur.lineno)?;
        return Ok((PyxStmt::CdefVars(decls), start + 1));
    }

    // `with nogil:` / `with gil:`
    if t == "with nogil:" || t == "with gil:" {
        let (body, next_i) = parse_indented_block(lines, start + 1, base_indent)?;
        return Ok((
            PyxStmt::WithNogil {
                body,
                line: cur.lineno,
            },
            next_i,
        ));
    }

    // `for i from lo <= i < hi [by step]:`
    if t.starts_with("for ") && t.contains(" from ") && t.ends_with(':') {
        let (var, lower, lower_inc, upper, upper_inc, step) = parse_for_from_header(t, cur.lineno)?;
        let (body, next_i) = parse_indented_block(lines, start + 1, base_indent)?;
        return Ok((
            PyxStmt::ForFrom {
                var,
                lower,
                lower_inclusive: lower_inc,
                upper,
                upper_inclusive: upper_inc,
                step,
                body,
                line: cur.lineno,
            },
            next_i,
        ));
    }

    // `for i in prange(...):`
    if t.starts_with("for ") && t.contains(" in prange(") && t.ends_with(':') {
        let (var, start_e, stop_e, step_e, nogil, num_threads, schedule) =
            parse_prange_header(t, cur.lineno)?;
        let (body, next_i) = parse_indented_block(lines, start + 1, base_indent)?;
        return Ok((
            PyxStmt::ForPrange {
                var,
                start: start_e,
                stop: stop_e,
                step: step_e,
                nogil,
                num_threads,
                schedule,
                body,
                line: cur.lineno,
            },
            next_i,
        ));
    }

    // Compound Python block (`if ...:`, `for ...:`, `while ...:`, `elif ...:`, `else:`, `try:`, `except:`, `finally:`, `with ...:`)
    if t.ends_with(':') && start + 1 < lines.len() && lines[start + 1].indent > base_indent {
        let (body, next_i) = parse_indented_block(lines, start + 1, base_indent)?;
        return Ok((
            PyxStmt::Compound {
                header: t.to_owned(),
                body,
                line: cur.lineno,
            },
            next_i,
        ));
    }

    Ok((
        PyxStmt::Simple {
            text: t.to_owned(),
            line: cur.lineno,
        },
        start + 1,
    ))
}

fn parse_indented_block(
    lines: &[SrcLine],
    start: usize,
    parent_indent: usize,
) -> Result<(Vec<PyxStmt>, usize), String> {
    let mut body = Vec::new();
    let mut idx = start;
    while idx < lines.len() && lines[idx].indent > parent_indent {
        let (st, next_i) = parse_stmt(lines, idx)?;
        body.push(st);
        idx = next_i;
    }
    Ok((body, idx))
}

type ForFromParsed = (String, String, bool, String, bool, Option<String>);

fn parse_for_from_header(line: &str, lineno: usize) -> Result<ForFromParsed, String> {
    // Form: `for i from 0 <= i < n [by step]:`
    let inner = line
        .strip_prefix("for ")
        .and_then(|s| s.strip_suffix(':'))
        .ok_or_else(|| format!("line {lineno}: invalid for-from header"))?;
    let (var_part, rest) = inner
        .split_once(" from ")
        .ok_or_else(|| format!("line {lineno}: missing `from` in for-from loop"))?;
    let var = var_part.trim().to_owned();
    let (range_part, step) = if let Some((r, st)) = rest.split_once(" by ") {
        (r.trim(), Some(st.trim().to_owned()))
    } else {
        (rest.trim(), None)
    };

    // Split around `<var>` in `lo <= var < hi` or `lo < var <= hi`.
    let pat_le_l = format!("<= {var}");
    let pat_lt_l = format!("< {var}");
    let (lower, lower_inc, after_var) = if let Some(pos) = range_part.find(&pat_le_l) {
        (
            range_part[..pos].trim().to_owned(),
            true,
            range_part[pos + pat_le_l.len()..].trim(),
        )
    } else if let Some(pos) = range_part.find(&pat_lt_l) {
        (
            range_part[..pos].trim().to_owned(),
            false,
            range_part[pos + pat_lt_l.len()..].trim(),
        )
    } else {
        return Err(format!(
            "line {lineno}: cannot parse lower bound in `{line}`"
        ));
    };

    let (upper_inc, upper) = if let Some(u) = after_var.strip_prefix("<=") {
        (true, u.trim().to_owned())
    } else if let Some(u) = after_var.strip_prefix('<') {
        (false, u.trim().to_owned())
    } else {
        return Err(format!(
            "line {lineno}: cannot parse upper bound in `{line}`"
        ));
    };

    Ok((var, lower, lower_inc, upper, upper_inc, step))
}

type PrangeParsed = (
    String,
    String,
    String,
    Option<String>,
    bool,
    Option<String>,
    Option<String>,
);

fn parse_prange_header(line: &str, lineno: usize) -> Result<PrangeParsed, String> {
    let inner = line
        .strip_prefix("for ")
        .and_then(|s| s.strip_suffix(':'))
        .ok_or_else(|| format!("line {lineno}: invalid prange header"))?;
    let (var_part, call_part) = inner
        .split_once(" in prange(")
        .ok_or_else(|| format!("line {lineno}: invalid prange call"))?;
    let var = var_part.trim().to_owned();
    let args_str = call_part
        .strip_suffix(')')
        .ok_or_else(|| format!("line {lineno}: missing ')' in prange(...)"))?;

    let mut pos_args = Vec::new();
    let mut nogil = false;
    let mut num_threads = None;
    let mut schedule = None;

    for raw in split_top_level(args_str, ',') {
        let a = raw.trim();
        if a.is_empty() {
            continue;
        }
        if let Some(eq) = find_top_level_char(a, '=') {
            let k = a[..eq].trim();
            let v = a[eq + 1..].trim();
            match k {
                "nogil" => nogil = v == "True" || v == "1",
                "num_threads" => num_threads = Some(v.to_owned()),
                "schedule" => schedule = Some(v.trim_matches('\'').trim_matches('"').to_owned()),
                _ => {}
            }
        } else {
            pos_args.push(a.to_owned());
        }
    }

    let (start, stop, step) = match pos_args.len() {
        1 => ("0".to_owned(), pos_args[0].clone(), None),
        2 => (pos_args[0].clone(), pos_args[1].clone(), None),
        3 => (
            pos_args[0].clone(),
            pos_args[1].clone(),
            Some(pos_args[2].clone()),
        ),
        _ => {
            return Err(format!(
                "line {lineno}: prange expects 1..=3 positional arguments, got {}",
                pos_args.len()
            ));
        }
    };

    Ok((var, start, stop, step, nogil, num_threads, schedule))
}
