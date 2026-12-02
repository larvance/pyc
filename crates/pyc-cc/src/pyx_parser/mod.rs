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

mod defs;

#[allow(unused_imports)]
use defs::*;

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
