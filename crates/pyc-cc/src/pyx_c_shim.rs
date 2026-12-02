//! Phase 38 — Clean-Room C99 + `__pyc_native__` Dual-Entry Shim Path (`pyx_c_shim.rs`).
//!
//! Handles Cython functions and declarations requiring true C semantics:
//! - `cdef struct`, `cdef union`, `cdef enum`, `ctypedef`
//! - Raw C pointers (`double*`, `Point*`, `&x`, `p[i]`, Cython auto-deref `p.x` -> `p->x`)
//! - Fixed-size C arrays (`double buf[64]`) and `sizeof(...)`
//! - `cdef extern from "header.h":` / `cdef extern from "<math.h>":`
//!
//! Emits a standalone zero-`libpython` C99 shared library (`lib<module>_pyx_shim.so`) exporting
//! `__pyc_unboxed_<fn>` symbols called directly via `IrOp::CallNative` (`__pyc_native__`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use crate::pyx_ast::{
    FuncKind, PyxEnumDef, PyxExternBlock, PyxFuncDef, PyxItem, PyxLocalDecl, PyxModule, PyxStmt,
    PyxStructDef, PyxType, PyxTypedef,
};
use crate::pyx_parser::{parse_pyx_type, split_top_level};

/// Result of generating C99 shim code and matching `__pyc_native__` Python wrappers.
#[derive(Debug, Clone, Default)]
pub struct CShimArtifacts {
    /// Complete C99 source text (`<module>_pyx_shim.c`).
    pub c_src: String,
    /// Exported Python `__pyc_native__` wrapper specs: `(py_name, sym, sig, param_names, is_void)`.
    pub py_wrappers: Vec<CShimPyWrapper>,
    /// Names of all functions lowered through the C99 shim path.
    pub shim_functions: Vec<String>,
}

/// Metadata for generating a single Python `__pyc_native__` wrapper calling the C99 shim.
#[derive(Debug, Clone)]
pub struct CShimPyWrapper {
    pub py_name: String,
    pub c_symbol: String,
    pub native_sig: String,
    pub param_names: Vec<String>,
    pub is_void: bool,
}

/// Decides whether a top-level function requires the C99 native shim path.
pub fn func_requires_c_shim(func: &PyxFuncDef, module: &PyxModule) -> bool {
    if let Some(rt) = &func.ret_ty
        && rt.requires_c_shim(&module.structs, &module.typedefs)
    {
        return true;
    }
    for p in &func.params {
        if let Some(ty) = &p.ty
            && ty.requires_c_shim(&module.structs, &module.typedefs)
        {
            return true;
        }
    }
    stmts_require_c_shim(&func.body, module)
}

fn stmts_require_c_shim(stmts: &[PyxStmt], module: &PyxModule) -> bool {
    for s in stmts {
        match s {
            PyxStmt::CdefVars(ds) => {
                for d in ds {
                    if d.ty.requires_c_shim(&module.structs, &module.typedefs) {
                        return true;
                    }
                    if let Some(init) = &d.init
                        && expr_requires_c_shim(init, module)
                    {
                        return true;
                    }
                }
            }
            PyxStmt::Simple { text, .. } => {
                if expr_requires_c_shim(text, module) {
                    return true;
                }
            }
            PyxStmt::Compound { header, body, .. } => {
                if expr_requires_c_shim(header, module) || stmts_require_c_shim(body, module) {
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
                if expr_requires_c_shim(lower, module)
                    || expr_requires_c_shim(upper, module)
                    || step
                        .as_deref()
                        .is_some_and(|e| expr_requires_c_shim(e, module))
                    || stmts_require_c_shim(body, module)
                {
                    return true;
                }
            }
            PyxStmt::ForPrange { body, .. } | PyxStmt::WithNogil { body, .. } => {
                if stmts_require_c_shim(body, module) {
                    return true;
                }
            }
        }
    }
    false
}

fn expr_requires_c_shim(expr: &str, module: &PyxModule) -> bool {
    if expr.contains("sizeof(")
        || expr.contains("NULL")
        || expr.contains("->")
        || has_address_of_op(expr)
        || has_pointer_cast(expr)
    {
        return true;
    }
    for fn_name in module.extern_fns.keys() {
        if contains_ident_call(expr, fn_name) {
            return true;
        }
    }
    for cname in &module.extern_consts {
        if contains_word(expr, cname) {
            return true;
        }
    }
    false
}

fn has_address_of_op(s: &str) -> bool {
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'&' {
            let prev_amp = i > 0 && bytes[i - 1] == b'&';
            let next_amp = bytes.get(i + 1) == Some(&b'&');
            let next_eq = bytes.get(i + 1) == Some(&b'=');
            if prev_amp || next_amp || next_eq {
                continue;
            }
            // Unary `&x`: preceded by start, whitespace, `(`, `[`, `,`, `=`, `+`, `-`, `*`, `/`
            let prev_non_ws = bytes[..i].iter().rev().find(|c| !c.is_ascii_whitespace());
            let is_unary = matches!(
                prev_non_ws,
                None | Some(b'(' | b'[' | b',' | b'=' | b'+' | b'-' | b'*' | b'/' | b':')
            );
            let next_is_ident = bytes
                .get(i + 1)
                .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_');
            if is_unary && next_is_ident {
                return true;
            }
        }
    }
    false
}

fn has_pointer_cast(s: &str) -> bool {
    let mut rest = s;
    while let Some(lt) = rest.find('<') {
        let after = &rest[lt + 1..];
        if let Some(gt) = after.find('>') {
            let inner = &after[..gt];
            if inner.contains('*') && !inner.contains('\n') && inner.len() < 40 {
                return true;
            }
            rest = &after[gt + 1..];
        } else {
            break;
        }
    }
    false
}

fn contains_ident_call(s: &str, ident: &str) -> bool {
    let pat = format!("{ident}(");
    let mut rest = s;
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
}

fn contains_word(s: &str, word: &str) -> bool {
    let mut rest = s;
    while let Some(pos) = rest.find(word) {
        let prev_ok = pos == 0
            || !rest
                .as_bytes()
                .get(pos - 1)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        let next_ok = !rest
            .as_bytes()
            .get(pos + word.len())
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        if prev_ok && next_ok {
            return true;
        }
        rest = &rest[pos + word.len()..];
    }
    false
}

/// Generates the C99 shim source and Python wrapper metadata for all functions routed to C99.
pub fn build_c_shim(module: &PyxModule, c_funcs: &[&PyxFuncDef]) -> Result<CShimArtifacts, String> {
    let mut out = String::new();
    out.push_str(
        "/* Generated by `pyc cc` 2.0 (Phase 38 hybrid Cython C99 shim). Do not edit. */\n",
    );
    out.push_str("#include <math.h>\n");
    out.push_str("#include <stdbool.h>\n");
    out.push_str("#include <stddef.h>\n");
    out.push_str("#include <stdint.h>\n");
    out.push_str("#include <stdlib.h>\n");
    out.push_str("#include <string.h>\n");

    // Include any headers declared in `cdef extern from "..."` blocks.
    let mut included: BTreeSet<String> = BTreeSet::new();
    for item in &module.items {
        if let PyxItem::Extern(blk) = item {
            emit_extern_include(&mut out, blk, &mut included);
        }
    }
    out.push('\n');

    // Emit module-level `ctypedef`, `cdef enum`, `cdef struct`, `cdef union` definitions.
    for item in &module.items {
        match item {
            PyxItem::Typedef(td) => emit_c_typedef(&mut out, td),
            PyxItem::Enum(en) => emit_c_enum(&mut out, en),
            PyxItem::Struct(st) => emit_c_struct(&mut out, st),
            _ => {}
        }
    }

    // Forward-declare all C99 shim functions so mutual / helper `cdef` calls compile in any order.
    let mut c_fn_names: BTreeSet<String> = BTreeSet::new();
    for f in c_funcs {
        c_fn_names.insert(f.name.clone());
        let sig = c_func_signature(f, &f.name, false)?;
        let _ = writeln!(out, "static {sig};");
    }
    out.push('\n');

    // Emit definitions + exported `__pyc_unboxed_<name>` entry points for `def`/`cpdef` functions.
    let mut artifacts = CShimArtifacts::default();
    for f in c_funcs {
        artifacts.shim_functions.push(f.name.clone());
        emit_c_function_body(&mut out, f, module)?;

        if matches!(f.kind, FuncKind::Def | FuncKind::Cpdef) {
            let export_sym = format!("__pyc_unboxed_{}", f.name);
            let export_sig = c_func_signature(f, &export_sym, true)?;
            let ret_ty = f.ret_ty.clone().unwrap_or(PyxType::F64);
            let is_void = matches!(ret_ty.resolve(&module.typedefs), PyxType::Void);

            let mut native_param_toks = Vec::new();
            let mut param_names = Vec::new();
            let mut call_args = Vec::new();
            for p in &f.params {
                let pty = p.ty.as_ref().ok_or_else(|| {
                    format!(
                        "line {}: C99 shim function `{}` parameter `{}` requires a C type annotation",
                        f.line, f.name, p.name
                    )
                })?;
                let tok = pty
                    .native_abi_token(false, &module.typedefs, &module.enums)
                    .ok_or_else(|| {
                        format!(
                            "line {}: unsupported C99 shim parameter type for `{}` in `{}`",
                            f.line, p.name, f.name
                        )
                    })?;
                native_param_toks.push(tok);
                param_names.push(p.name.clone());
                call_args.push(p.name.clone());
            }
            let ret_tok = ret_ty
                .native_abi_token(true, &module.typedefs, &module.enums)
                .ok_or_else(|| {
                    format!(
                        "line {}: unsupported C99 shim return type in `{}`",
                        f.line, f.name
                    )
                })?;
            let native_sig = format!("{}->{ret_tok}", native_param_toks.join(","));

            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) {export_sig} {{"
            );
            if is_void {
                let _ = writeln!(out, "    {}({});", f.name, call_args.join(", "));
            } else {
                let _ = writeln!(out, "    return {}({});", f.name, call_args.join(", "));
            }
            out.push_str("}\n\n");

            artifacts.py_wrappers.push(CShimPyWrapper {
                py_name: f.name.clone(),
                c_symbol: export_sym,
                native_sig,
                param_names,
                is_void,
            });
        }
    }

    artifacts.c_src = out;
    Ok(artifacts)
}

fn emit_extern_include(out: &mut String, blk: &PyxExternBlock, included: &mut BTreeSet<String>) {
    let h = blk.header.trim();
    if h.is_empty() || h == "*" {
        return;
    }
    let formatted = if h.starts_with('<') && h.ends_with('>') {
        h.to_owned()
    } else if matches!(
        h,
        "math.h"
            | "stdlib.h"
            | "string.h"
            | "stdio.h"
            | "stdint.h"
            | "stddef.h"
            | "stdbool.h"
            | "limits.h"
            | "float.h"
            | "time.h"
    ) {
        format!("<{h}>")
    } else {
        format!("\"{h}\"")
    };
    if included.insert(formatted.clone()) {
        let _ = writeln!(out, "#include {formatted}");
    }
}

fn emit_c_typedef(out: &mut String, td: &PyxTypedef) {
    let _ = writeln!(out, "typedef {} {};", td.target.c99_spelling(), td.alias);
}

fn emit_c_enum(out: &mut String, en: &PyxEnumDef) {
    let kw = if en.is_typedef {
        "typedef enum"
    } else {
        "enum"
    };
    if let Some(name) = &en.name {
        let _ = writeln!(out, "{kw} {name} {{");
    } else {
        let _ = writeln!(out, "{kw} {{");
    }
    for (vname, val) in &en.variants {
        if let Some(v) = val {
            let _ = writeln!(out, "    {vname} = {v},");
        } else {
            let _ = writeln!(out, "    {vname},");
        }
    }
    if en.is_typedef {
        if let Some(name) = &en.name {
            let _ = writeln!(out, "}} {name};\n");
        } else {
            out.push_str("};\n\n");
        }
    } else {
        out.push_str("};\n\n");
    }
}

fn emit_c_struct(out: &mut String, st: &PyxStructDef) {
    let kind = if st.is_union { "union" } else { "struct" };
    // Always typedef structs/unions in C99 so Cython's bare `Point p` works just like C++.
    let _ = writeln!(out, "typedef {kind} {} {{", st.name);
    for (fty, fname) in &st.fields {
        match fty {
            PyxType::FixedArray { elem, len } => {
                let _ = writeln!(out, "    {} {fname}[{len}];", elem.c99_spelling());
            }
            other => {
                let _ = writeln!(out, "    {} {fname};", other.c99_spelling());
            }
        }
    }
    let _ = writeln!(out, "}} {};\n", st.name);
}

fn c_func_signature(f: &PyxFuncDef, sym_name: &str, is_export: bool) -> Result<String, String> {
    let ret = f
        .ret_ty
        .as_ref()
        .map(PyxType::c99_spelling)
        .unwrap_or_else(|| "double".to_owned());
    let mut parts = Vec::new();
    for p in &f.params {
        let pty = p.ty.as_ref().ok_or_else(|| {
            format!(
                "line {}: C99 function `{}` parameter `{}` needs a C type",
                f.line, f.name, p.name
            )
        })?;
        let cty = if is_export {
            // Exported `__pyc_unboxed_*` matches `__pyc_native__` ABI widths directly.
            pty.c99_spelling()
        } else {
            pty.c99_spelling()
        };
        parts.push(format!("{cty} {}", p.name));
    }
    let plist = if parts.is_empty() {
        "void".to_owned()
    } else {
        parts.join(", ")
    };
    Ok(format!("{ret} {sym_name}({plist})"))
}

fn emit_c_function_body(
    out: &mut String,
    f: &PyxFuncDef,
    module: &PyxModule,
) -> Result<(), String> {
    let sig = c_func_signature(f, &f.name, false)?;
    let _ = writeln!(out, "static {sig} {{");
    let mut ptr_vars: BTreeSet<String> = BTreeSet::new();
    let mut local_types: BTreeMap<String, PyxType> = BTreeMap::new();
    for p in &f.params {
        if let Some(ty) = &p.ty {
            if matches!(ty.resolve(&module.typedefs), PyxType::Pointer { .. }) {
                ptr_vars.insert(p.name.clone());
            }
            local_types.insert(p.name.clone(), ty.clone());
        }
    }
    emit_c_stmts(
        &f.body,
        "    ",
        &mut ptr_vars,
        &mut local_types,
        module,
        out,
    )?;
    out.push_str("}\n\n");
    Ok(())
}

fn emit_c_stmts(
    stmts: &[PyxStmt],
    indent: &str,
    ptr_vars: &mut BTreeSet<String>,
    local_types: &mut BTreeMap<String, PyxType>,
    module: &PyxModule,
    out: &mut String,
) -> Result<(), String> {
    for stmt in stmts {
        match stmt {
            PyxStmt::CdefVars(decls) => {
                for d in decls {
                    emit_c_local_decl(d, indent, ptr_vars, local_types, module, out);
                }
            }
            PyxStmt::WithNogil { body, .. } => {
                emit_c_stmts(body, indent, ptr_vars, local_types, module, out)?;
            }
            PyxStmt::ForFrom {
                var,
                lower,
                lower_inclusive,
                upper,
                upper_inclusive,
                step,
                body,
                ..
            } => {
                let lo = translate_c_expr(lower, ptr_vars);
                let hi = translate_c_expr(upper, ptr_vars);
                let init_expr = if *lower_inclusive {
                    lo
                } else {
                    format!("({lo}) + 1")
                };
                let cmp_op = if *upper_inclusive { "<=" } else { "<" };
                let step_expr = step
                    .as_deref()
                    .map(|s| format!("{var} += ({})", translate_c_expr(s, ptr_vars)))
                    .unwrap_or_else(|| format!("{var}++"));
                let decl_prefix = if local_types.contains_key(var) {
                    ""
                } else {
                    local_types.insert(var.clone(), PyxType::I64);
                    "int64_t "
                };
                let _ = writeln!(
                    out,
                    "{indent}for ({decl_prefix}{var} = {init_expr}; {var} {cmp_op} ({hi}); {step_expr}) {{"
                );
                let inner = format!("{indent}    ");
                emit_c_stmts(body, &inner, ptr_vars, local_types, module, out)?;
                let _ = writeln!(out, "{indent}}}");
            }
            PyxStmt::ForPrange {
                var,
                start,
                stop,
                step,
                body,
                ..
            } => {
                let s0 = translate_c_expr(start, ptr_vars);
                let s1 = translate_c_expr(stop, ptr_vars);
                let st = step
                    .as_deref()
                    .map(|s| format!("{var} += ({})", translate_c_expr(s, ptr_vars)))
                    .unwrap_or_else(|| format!("{var}++"));
                let decl_prefix = if local_types.contains_key(var) {
                    ""
                } else {
                    local_types.insert(var.clone(), PyxType::I64);
                    "int64_t "
                };
                let _ = writeln!(
                    out,
                    "{indent}for ({decl_prefix}{var} = {s0}; {var} < ({s1}); {st}) {{"
                );
                let inner = format!("{indent}    ");
                emit_c_stmts(body, &inner, ptr_vars, local_types, module, out)?;
                let _ = writeln!(out, "{indent}}}");
            }
            PyxStmt::Compound { header, body, line } => {
                emit_c_compound(
                    header,
                    body,
                    *line,
                    indent,
                    ptr_vars,
                    local_types,
                    module,
                    out,
                )?;
            }
            PyxStmt::Simple { text, .. } => {
                let t = text.trim();
                if t == "pass" || t.is_empty() {
                    continue;
                }
                if t == "break" || t == "continue" {
                    let _ = writeln!(out, "{indent}{t};");
                    continue;
                }
                if let Some(rest) = t.strip_prefix("return ") {
                    let expr = translate_c_expr(rest, ptr_vars);
                    let _ = writeln!(out, "{indent}return {expr};");
                    continue;
                }
                if t == "return" {
                    let _ = writeln!(out, "{indent}return;");
                    continue;
                }
                let expr = translate_c_expr(t, ptr_vars);
                let _ = writeln!(out, "{indent}{expr};");
            }
        }
    }
    Ok(())
}

fn emit_c_local_decl(
    d: &PyxLocalDecl,
    indent: &str,
    ptr_vars: &mut BTreeSet<String>,
    local_types: &mut BTreeMap<String, PyxType>,
    module: &PyxModule,
    out: &mut String,
) {
    if matches!(d.ty.resolve(&module.typedefs), PyxType::Pointer { .. }) {
        ptr_vars.insert(d.name.clone());
    }
    local_types.insert(d.name.clone(), d.ty.clone());

    match &d.ty {
        PyxType::FixedArray { elem, len } => {
            if let Some(init) = &d.init {
                let rhs = translate_c_expr(init, ptr_vars);
                let _ = writeln!(
                    out,
                    "{indent}{} {}[{len}] = {rhs};",
                    elem.c99_spelling(),
                    d.name
                );
            } else {
                let _ = writeln!(
                    out,
                    "{indent}{} {}[{len}] = {{0}};",
                    elem.c99_spelling(),
                    d.name
                );
            }
        }
        other => {
            let cty = other.c99_spelling();
            if let Some(init) = &d.init {
                let rhs = translate_c_expr(init, ptr_vars);
                let _ = writeln!(out, "{indent}{cty} {} = {rhs};", d.name);
            } else if matches!(other.resolve(&module.typedefs), PyxType::Named(n) if module.structs.contains(n))
            {
                let _ = writeln!(out, "{indent}{cty} {} = {{0}};", d.name);
            } else {
                let _ = writeln!(out, "{indent}{cty} {} = 0;", d.name);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_c_compound(
    header: &str,
    body: &[PyxStmt],
    line: usize,
    indent: &str,
    ptr_vars: &mut BTreeSet<String>,
    local_types: &mut BTreeMap<String, PyxType>,
    module: &PyxModule,
    out: &mut String,
) -> Result<(), String> {
    let h = header.trim().trim_end_matches(':').trim();
    if let Some(cond) = h.strip_prefix("if ") {
        let _ = writeln!(out, "{indent}if ({}) {{", translate_c_expr(cond, ptr_vars));
    } else if let Some(cond) = h.strip_prefix("elif ") {
        let _ = writeln!(
            out,
            "{indent}else if ({}) {{",
            translate_c_expr(cond, ptr_vars)
        );
    } else if h == "else" {
        let _ = writeln!(out, "{indent}else {{");
    } else if let Some(cond) = h.strip_prefix("while ") {
        let _ = writeln!(
            out,
            "{indent}while ({}) {{",
            translate_c_expr(cond, ptr_vars)
        );
    } else if let Some(rest) = h.strip_prefix("for ")
        && let Some((var_p, iter_p)) = rest.split_once(" in range(")
        && iter_p.ends_with(')')
    {
        let var = var_p.trim();
        let args = split_top_level(&iter_p[..iter_p.len() - 1], ',');
        let (s0, s1, st) = match args.len() {
            1 => (
                "0".to_owned(),
                translate_c_expr(&args[0], ptr_vars),
                "1".to_owned(),
            ),
            2 => (
                translate_c_expr(&args[0], ptr_vars),
                translate_c_expr(&args[1], ptr_vars),
                "1".to_owned(),
            ),
            3 => (
                translate_c_expr(&args[0], ptr_vars),
                translate_c_expr(&args[1], ptr_vars),
                translate_c_expr(&args[2], ptr_vars),
            ),
            _ => return Err(format!("line {line}: invalid range(...) in C99 shim")),
        };
        let decl_prefix = if local_types.contains_key(var) {
            ""
        } else {
            local_types.insert(var.to_owned(), PyxType::I64);
            "int64_t "
        };
        let step_expr = if st == "1" {
            format!("{var}++")
        } else {
            format!("{var} += ({st})")
        };
        let _ = writeln!(
            out,
            "{indent}for ({decl_prefix}{var} = {s0}; {var} < ({s1}); {step_expr}) {{"
        );
    } else {
        return Err(format!(
            "line {line}: unsupported C99 compound header `{header}`"
        ));
    }

    let inner = format!("{indent}    ");
    emit_c_stmts(body, &inner, ptr_vars, local_types, module, out)?;
    let _ = writeln!(out, "{indent}}}");
    Ok(())
}

/// Translates a Cython/Python scalar/pointer expression into valid C99 syntax.
fn translate_c_expr(expr: &str, ptr_vars: &BTreeSet<String>) -> String {
    let mut s = rewrite_c99_casts(expr);
    // Cython auto-deref: `p.field` -> `p->field` when `p` is a known pointer variable.
    for pv in ptr_vars {
        s = replace_ptr_dot(&s, pv);
    }
    // Python floor division `//` -> C `/` inside C99 kernels.
    s = s.replace("//", "/");
    // Word-level Python -> C99 replacements (`True`, `False`, `None`, `and`, `or`, `not`).
    s = replace_keywords_c99(&s);
    s
}

fn replace_ptr_dot(src: &str, ptr_var: &str) -> String {
    let pat = format!("{ptr_var}.");
    let mut out = String::with_capacity(src.len() + 8);
    let mut rest = src;
    while let Some(pos) = rest.find(&pat) {
        let prev_ok = pos == 0
            || !rest
                .as_bytes()
                .get(pos - 1)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        out.push_str(&rest[..pos]);
        if prev_ok {
            out.push_str(ptr_var);
            out.push_str("->");
        } else {
            out.push_str(&pat);
        }
        rest = &rest[pos + pat.len()..];
    }
    out.push_str(rest);
    out
}

fn replace_keywords_c99(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            quote = Some(b);
            out.push(b as char);
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let w = &src[start..i];
            match w {
                "True" => out.push_str("true"),
                "False" => out.push_str("false"),
                "None" => out.push_str("NULL"),
                "and" => out.push_str("&&"),
                "or" => out.push_str("||"),
                "not" => out.push('!'),
                _ => out.push_str(w),
            }
        } else {
            let ch = src[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn rewrite_c99_casts(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len() + 8);
    let mut i = 0usize;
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
            if !inner_t.is_empty()
                && !inner_t.contains('=')
                && let Ok(ty) = parse_pyx_type(inner_t)
            {
                let cty = ty.c99_spelling();
                let mut j = i + 1 + close + 1;
                while j < chars.len() && chars[j] == ' ' {
                    j += 1;
                }
                let start = j;
                if j < chars.len() && chars[j] == '(' {
                    let mut d = 0i32;
                    while j < chars.len() {
                        match chars[j] {
                            '(' => d += 1,
                            ')' => {
                                d -= 1;
                                if d == 0 {
                                    j += 1;
                                    break;
                                }
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                } else {
                    if j < chars.len() && chars[j] == '&' {
                        j += 1;
                    }
                    while j < chars.len()
                        && (chars[j].is_ascii_alphanumeric() || chars[j] == '_' || chars[j] == '.')
                    {
                        j += 1;
                    }
                    while j < chars.len() && (chars[j] == '(' || chars[j] == '[') {
                        let open = chars[j];
                        let close = if open == '(' { ')' } else { ']' };
                        let mut d = 0i32;
                        while j < chars.len() {
                            if chars[j] == open {
                                d += 1;
                            } else if chars[j] == close {
                                d -= 1;
                                if d == 0 {
                                    j += 1;
                                    break;
                                }
                            }
                            j += 1;
                        }
                    }
                }
                let operand: String = chars[start..j].iter().collect();
                if !operand.is_empty() {
                    let _ = write!(out, "(({cty})({operand}))");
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

/// Compiles a generated `<module>_pyx_shim.c` into `lib<module>_pyx_shim.so` with `cc -std=c99 -O3`.
pub fn compile_c99_shim(
    c_path: &Path,
    so_path: &Path,
    include_dirs: &[std::path::PathBuf],
    defines: &[String],
    libraries: &[String],
) -> Result<(), String> {
    let mut cmd = Command::new("cc");
    cmd.args(["-std=c99", "-O3", "-shared", "-fPIC"])
        .arg(c_path)
        .arg("-o")
        .arg(so_path);
    for dir in include_dirs {
        cmd.arg(format!("-I{}", dir.display()));
    }
    for d in defines {
        cmd.arg(format!("-D{d}"));
    }
    for lib in libraries {
        let lp = Path::new(lib);
        if lp.is_file() {
            cmd.arg(lp);
            if let Some(parent) = lp.parent() {
                cmd.arg(format!("-Wl,-rpath,{}", parent.display()));
            }
        } else {
            cmd.arg(format!("-l{lib}"));
        }
    }
    cmd.args(["-lm", "-pthread"]);
    let out = cmd
        .output()
        .map_err(|e| format!("failed to invoke C99 compiler for pyx shim: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "C99 pyx shim compilation failed (exit {:?}):\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}
