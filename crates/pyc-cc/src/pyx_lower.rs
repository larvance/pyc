//! Phase 38 — Direct Native `pyc-ir` Cython Lowering Path (`pyx_lower.rs`).
//!
//! Lowers typed Cython constructs that do NOT require raw C pointers or C structs directly
//! into typed Python source engineered for `pyc-ir` + `pyc-opt` unboxing, buffer pinning,
//! BCE, Phase 29 fast-slot `FastInstanceView` OOP, and Phase 24 free-threaded `prange` scaling:
//! - `cdef class` -> `__slots__` class with scalar annotations, `readonly` `@property`,
//!   `__cinit__`/`__init__`/`__dealloc__`
//! - 1D & 2D typed memoryviews (`double[:]`, `double[:, :]`, `const float[::1]`) -> zero-copy
//!   1D flat `memoryview.cast(fmt)` fast path with stride indexing + nested-list fallback
//! - `for i from lo <= i < hi [by step]:` -> unboxed `range(...)` loop
//! - `from cython.parallel import prange` -> Phase 24 free-threaded parallel workers with
//!   unboxed specialized chunk kernels and deterministic reduction merge.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::pyx_ast::{
    FieldAccess, PyCoerce, PyxCimport, PyxClassDef, PyxFuncDef, PyxLocalDecl, PyxModule, PyxStmt,
    PyxType,
};
use crate::pyx_parser::{parse_pyx_type, split_top_level};

/// Mutable context shared while emitting direct-IR Python code for a module.
#[derive(Debug, Default)]
pub struct DirectLowerCtx {
    pub prange_counter: usize,
    /// Hoisted helper functions (e.g. `_pyc_prange_worker_N`, `_<fn>_flat2d`) emitted before the caller.
    pub hoisted_helpers: Vec<String>,
    /// True if `import threading as _pyc_threading` must be emitted at module top.
    pub need_threading: bool,
    /// True if `import os as _pyc_os` must be emitted at module top.
    pub need_os: bool,
    /// Names of functions lowered via direct-IR path.
    pub direct_functions: Vec<String>,
    /// Names of functions containing `prange` loops.
    pub prange_functions: Vec<String>,
    /// Names of lowered `cdef class` types.
    pub cdef_classes: Vec<String>,
}

/// Lowers a `cimport` statement for the direct-IR Python output.
pub fn lower_cimport_py(ci: &PyxCimport) -> Option<String> {
    match ci {
        PyxCimport::Module { module, .. } => {
            if module == "cython" || module.starts_with("cython.") {
                None
            } else if module == "libc.math" {
                Some("import math".to_owned())
            } else {
                None
            }
        }
        PyxCimport::From { module, names, .. } => {
            if module == "libc.math" {
                let items: Vec<String> = names
                    .iter()
                    .map(|(n, a)| match a {
                        Some(al) => format!("{n} as {al}"),
                        None => n.clone(),
                    })
                    .collect();
                if items.is_empty() {
                    None
                } else {
                    Some(format!("from math import {}", items.join(", ")))
                }
            } else {
                None
            }
        }
    }
}

/// Lowers a `cdef class` directly into a fixed-layout `__slots__` Python class with scalar
/// annotations, `readonly` properties, `__cinit__`/`__init__`, and `__dealloc__` -> `__del__`.
pub fn lower_cdef_class(
    cls: &PyxClassDef,
    module: &PyxModule,
    ctx: &mut DirectLowerCtx,
) -> Result<String, String> {
    ctx.cdef_classes.push(cls.name.clone());
    let mut out = String::new();
    let base_clause = cls
        .base
        .as_deref()
        .map_or_else(String::new, |b| format!("({b})"));
    let _ = writeln!(out, "class {}{base_clause}:", cls.name);

    // Map `readonly` field names -> private backing slot `_pyc_ro_<name>`.
    let mut readonly_map: BTreeMap<String, String> = BTreeMap::new();
    let mut slot_names: Vec<String> = Vec::new();
    for f in &cls.fields {
        let slot = if f.access == FieldAccess::ReadOnly {
            let backing = format!("_pyc_ro_{}", f.name);
            readonly_map.insert(f.name.clone(), backing.clone());
            backing
        } else {
            f.name.clone()
        };
        slot_names.push(slot);
    }

    if !slot_names.is_empty() {
        let quoted: Vec<String> = slot_names.iter().map(|s| format!("\"{s}\"")).collect();
        let _ = writeln!(out, "    __slots__ = ({},)", quoted.join(", "));
    }

    // Emit `@property` getters for `readonly` fields so external mutation raises AttributeError.
    for f in &cls.fields {
        if let Some(backing) = readonly_map.get(&f.name) {
            let _ = writeln!(out, "    @property");
            let _ = writeln!(out, "    def {}(self):", f.name);
            let _ = writeln!(out, "        return self.{backing}");
            out.push('\n');
        }
    }

    let has_cinit = cls.methods.iter().any(|m| m.name == "__cinit__");
    let has_init = cls.methods.iter().any(|m| m.name == "__init__");

    // Default field initialization helper lines (Cython zero-initializes all `cdef` class fields).
    let mut zero_inits: Vec<String> = Vec::new();
    for f in &cls.fields {
        let slot = readonly_map
            .get(&f.name)
            .map(String::as_str)
            .unwrap_or(&f.name);
        let c = f.ty.py_coercion(&module.typedefs, &module.enums);
        zero_inits.push(format!("self.{slot} = {}", c.default_lit()));
    }

    if !has_cinit && !has_init && !zero_inits.is_empty() {
        let _ = writeln!(out, "    def __init__(self):");
        for z in &zero_inits {
            let _ = writeln!(out, "        {z}");
        }
        out.push('\n');
    }

    for m in &cls.methods {
        let emitted_name = if m.name == "__dealloc__" {
            "__del__".to_owned()
        } else if m.name == "__cinit__" && !has_init {
            "__init__".to_owned()
        } else {
            m.name.clone()
        };

        let mut prelude: Vec<String> = Vec::new();
        if m.name == "__cinit__" {
            prelude.extend(zero_inits.clone());
        } else if m.name == "__init__" && has_cinit {
            let fwd_args: Vec<String> = m.params.iter().skip(1).map(|p| p.name.clone()).collect();
            prelude.push(format!("self.__cinit__({})", fwd_args.join(", ")));
        } else if m.name == "__init__" && !has_cinit {
            prelude.extend(zero_inits.clone());
        }

        let mut method_clone = m.clone();
        method_clone.name = emitted_name;
        let method_py = lower_func_inner(
            &method_clone,
            module,
            ctx,
            "    ",
            Some(&readonly_map),
            &prelude,
            false,
        )?;
        out.push_str(&method_py);
        out.push('\n');
    }

    if cls.fields.is_empty() && cls.methods.is_empty() {
        let _ = writeln!(out, "    pass");
    }
    Ok(out)
}

/// Lowers a top-level direct-IR function (including 1D/2D memoryview fast paths and `prange`).
pub fn lower_direct_func(
    func: &PyxFuncDef,
    module: &PyxModule,
    ctx: &mut DirectLowerCtx,
) -> Result<String, String> {
    ctx.direct_functions.push(func.name.clone());
    // Check for 2D memoryview parameters (`double[:, :]`, `float[:, :]`, `int64_t[:, :]`, etc.).
    let mv2d_params: Vec<(String, &'static str)> = func
        .params
        .iter()
        .filter_map(|p| {
            let ty = p.ty.as_ref()?;
            if let PyxType::MemoryView { elem, ndim: 2, .. } = ty {
                let fmt = elem.memoryview_fmt_char(&module.typedefs)?;
                Some((p.name.clone(), fmt))
            } else {
                None
            }
        })
        .collect();

    if !mv2d_params.is_empty() {
        return lower_2d_memoryview_func(func, &mv2d_params, module, ctx);
    }

    lower_func_inner(func, module, ctx, "", None, &[], true)
}

/// Emits a dual-dispatch 2D memoryview function:
/// - Fast path: flat 1D zero-copy `memoryview.cast(fmt)` helper `_<fn>_flat2d(...)` with
///   `buf[i * cols + j]` stride indexing so `pyc-opt` pins raw `double*` + BCE + AVX2 SIMD!
/// - Fallback path: nested Python lists (`mv[i][j]`) when called with `list[list[float]]`.
fn lower_2d_memoryview_func(
    func: &PyxFuncDef,
    mv2d_params: &[(String, &'static str)],
    module: &PyxModule,
    ctx: &mut DirectLowerCtx,
) -> Result<String, String> {
    let helper_name = format!("_pyc_mv2d_{}", func.name);

    // 1. Build flat-2D helper function parameters: replace `a` with `a, _a_rows, _a_cols`.
    let mut helper_params: Vec<String> = Vec::new();
    let mut helper_coercions: Vec<String> = Vec::new();
    let mut mv2d_set: BTreeSet<String> = BTreeSet::new();
    for (nm, _) in mv2d_params {
        mv2d_set.insert(nm.clone());
    }

    for p in &func.params {
        if mv2d_set.contains(&p.name) {
            helper_params.push(p.name.clone());
            helper_params.push(format!("_{}_rows", p.name));
            helper_params.push(format!("_{}_cols", p.name));
            helper_coercions.push(format!("_{}_rows = int(_{}_rows)", p.name, p.name));
            helper_coercions.push(format!("_{}_cols = int(_{}_cols)", p.name, p.name));
        } else {
            helper_params.push(p.name.clone());
            if let Some(ty) = &p.ty {
                let c = ty.py_coercion(&module.typedefs, &module.enums);
                if c != PyCoerce::Plain {
                    helper_coercions.push(format!("{} = {}", p.name, c.wrap_expr(&p.name)));
                }
            }
        }
    }

    // Emit flat-2D helper body rewriting `a[i, j]` -> `a[(i) * _a_cols + (j)]` and `a.shape[0/1]`.
    let mut helper_src = String::new();
    let _ = writeln!(
        helper_src,
        "def {helper_name}({}):",
        helper_params.join(", ")
    );
    for c in &helper_coercions {
        let _ = writeln!(helper_src, "    {c}");
    }
    let mut scope_types = collect_param_types(func, module);
    emit_stmts(
        &func.body,
        module,
        ctx,
        "    ",
        None,
        &mut scope_types,
        &MvMode::Flat2D(&mv2d_set),
        &mut helper_src,
    )?;
    ctx.hoisted_helpers.push(helper_src);

    // 2. Emit outer wrapper dispatching C-contiguous 2D `memoryview` to `_pyc_mv2d_<fn>`
    //    and nested Python lists to the fallback path!
    let mut out = String::new();
    for dec in &func.decorators {
        let _ = writeln!(out, "{dec}");
    }
    let param_sig = format_func_params(func);
    let _ = writeln!(out, "def {}({param_sig}):", func.name);

    let checks: Vec<String> = mv2d_params
        .iter()
        .map(|(nm, _)| {
            format!("isinstance({nm}, memoryview) and {nm}.ndim == 2 and {nm}.c_contiguous")
        })
        .collect();
    let _ = writeln!(out, "    if {}:", checks.join(" and "));
    let mut call_args: Vec<String> = Vec::new();
    for p in &func.params {
        if let Some((_, fmt)) = mv2d_params.iter().find(|(nm, _)| nm == &p.name) {
            if *fmt == "B" {
                call_args.push(format!("{}.cast(\"B\")", p.name));
            } else {
                call_args.push(format!("{}.cast(\"B\").cast(\"{fmt}\")", p.name));
            }
            call_args.push(format!("{}.shape[0]", p.name));
            call_args.push(format!("{}.shape[1]", p.name));
        } else {
            call_args.push(p.name.clone());
        }
    }
    let _ = writeln!(
        out,
        "        return {helper_name}({})",
        call_args.join(", ")
    );

    // Fallback path for nested Python lists (`mv[i][j]`, `len(mv)`, `len(mv[0])`).
    for p in &func.params {
        if let Some(ty) = &p.ty {
            let c = ty.py_coercion(&module.typedefs, &module.enums);
            if c != PyCoerce::Plain {
                let _ = writeln!(out, "    {} = {}", p.name, c.wrap_expr(&p.name));
            }
        }
    }
    let mut fallback_types = collect_param_types(func, module);
    emit_stmts(
        &func.body,
        module,
        ctx,
        "    ",
        None,
        &mut fallback_types,
        &MvMode::NestedList(&mv2d_set),
        &mut out,
    )?;
    Ok(out)
}

enum MvMode<'a> {
    Standard1D(&'a BTreeSet<String>),
    Flat2D(&'a BTreeSet<String>),
    NestedList(&'a BTreeSet<String>),
}

fn collect_param_types(func: &PyxFuncDef, module: &PyxModule) -> BTreeMap<String, PyCoerce> {
    let mut map = BTreeMap::new();
    for p in &func.params {
        if let Some(ty) = &p.ty {
            map.insert(
                p.name.clone(),
                ty.py_coercion(&module.typedefs, &module.enums),
            );
        }
    }
    map
}

fn format_func_params(func: &PyxFuncDef) -> String {
    func.params
        .iter()
        .map(|p| match &p.default {
            Some(d) => format!("{}={d}", p.name),
            None => p.name.clone(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[allow(clippy::too_many_arguments)]
fn lower_func_inner(
    func: &PyxFuncDef,
    module: &PyxModule,
    ctx: &mut DirectLowerCtx,
    indent: &str,
    readonly_fields: Option<&BTreeMap<String, String>>,
    prelude: &[String],
    allow_prange_track: bool,
) -> Result<String, String> {
    let mut out = String::new();
    for dec in &func.decorators {
        let _ = writeln!(out, "{indent}{dec}");
    }
    let param_sig = format_func_params(func);
    let _ = writeln!(out, "{indent}def {}({param_sig}):", func.name);

    let body_indent = format!("{indent}    ");
    for line in prelude {
        let _ = writeln!(out, "{body_indent}{line}");
    }

    // Emit explicit scalar coercions on typed parameters (triggers Phase 18 declared-type unboxing!).
    let mut mv1d_names: BTreeSet<String> = BTreeSet::new();
    for p in &func.params {
        if let Some(ty) = &p.ty {
            if matches!(ty, PyxType::MemoryView { ndim: 1, .. }) {
                mv1d_names.insert(p.name.clone());
            }
            let c = ty.py_coercion(&module.typedefs, &module.enums);
            if c != PyCoerce::Plain {
                let _ = writeln!(out, "{body_indent}{} = {}", p.name, c.wrap_expr(&p.name));
            }
        }
    }

    let mut scope_types = collect_param_types(func, module);
    let prev_prange = ctx.prange_counter;
    if func.body.is_empty() {
        let _ = writeln!(out, "{body_indent}pass");
    } else {
        emit_stmts(
            &func.body,
            module,
            ctx,
            &body_indent,
            readonly_fields,
            &mut scope_types,
            &MvMode::Standard1D(&mv1d_names),
            &mut out,
        )?;
    }
    if allow_prange_track && ctx.prange_counter > prev_prange {
        ctx.prange_functions.push(func.name.clone());
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_stmts(
    stmts: &[PyxStmt],
    module: &PyxModule,
    ctx: &mut DirectLowerCtx,
    indent: &str,
    readonly_fields: Option<&BTreeMap<String, String>>,
    scope_types: &mut BTreeMap<String, PyCoerce>,
    mv_mode: &MvMode<'_>,
    out: &mut String,
) -> Result<(), String> {
    if stmts.is_empty() {
        let _ = writeln!(out, "{indent}pass");
        return Ok(());
    }
    for stmt in stmts {
        match stmt {
            PyxStmt::CdefVars(decls) => {
                for d in decls {
                    emit_local_decl(
                        d,
                        module,
                        indent,
                        readonly_fields,
                        scope_types,
                        mv_mode,
                        out,
                    );
                }
            }
            PyxStmt::WithNogil { body, .. } => {
                emit_stmts(
                    body,
                    module,
                    ctx,
                    indent,
                    readonly_fields,
                    scope_types,
                    mv_mode,
                    out,
                )?;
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
                let lo = rewrite_expr(lower, module, readonly_fields, mv_mode);
                let hi = rewrite_expr(upper, module, readonly_fields, mv_mode);
                let lo_expr = if *lower_inclusive {
                    format!("int({lo})")
                } else {
                    format!("int({lo}) + 1")
                };
                let hi_expr = if *upper_inclusive {
                    format!("int({hi}) + 1")
                } else {
                    format!("int({hi})")
                };
                scope_types.insert(var.clone(), PyCoerce::Int);
                if let Some(st) = step {
                    let st_r = rewrite_expr(st, module, readonly_fields, mv_mode);
                    let _ = writeln!(
                        out,
                        "{indent}for {var} in range({lo_expr}, {hi_expr}, int({st_r})):"
                    );
                } else {
                    let _ = writeln!(out, "{indent}for {var} in range({lo_expr}, {hi_expr}):");
                }
                let inner = format!("{indent}    ");
                emit_stmts(
                    body,
                    module,
                    ctx,
                    &inner,
                    readonly_fields,
                    scope_types,
                    mv_mode,
                    out,
                )?;
            }
            PyxStmt::ForPrange {
                var,
                start,
                stop,
                step,
                num_threads,
                body,
                ..
            } => {
                emit_prange_loop(
                    var,
                    start,
                    stop,
                    step.as_deref(),
                    num_threads.as_deref(),
                    body,
                    module,
                    ctx,
                    indent,
                    readonly_fields,
                    scope_types,
                    mv_mode,
                    out,
                )?;
            }
            PyxStmt::Compound { header, body, .. } => {
                let h = rewrite_expr(header, module, readonly_fields, mv_mode);
                let _ = writeln!(out, "{indent}{h}");
                let inner = format!("{indent}    ");
                emit_stmts(
                    body,
                    module,
                    ctx,
                    &inner,
                    readonly_fields,
                    scope_types,
                    mv_mode,
                    out,
                )?;
            }
            PyxStmt::Simple { text, .. } => {
                let rw = rewrite_expr(text, module, readonly_fields, mv_mode);
                let _ = writeln!(out, "{indent}{rw}");
            }
        }
    }
    Ok(())
}

fn emit_local_decl(
    d: &PyxLocalDecl,
    module: &PyxModule,
    indent: &str,
    readonly_fields: Option<&BTreeMap<String, String>>,
    scope_types: &mut BTreeMap<String, PyCoerce>,
    mv_mode: &MvMode<'_>,
    out: &mut String,
) {
    let coerce = d.ty.py_coercion(&module.typedefs, &module.enums);
    scope_types.insert(d.name.clone(), coerce);
    match &d.init {
        Some(init) => {
            let rhs = rewrite_expr(init, module, readonly_fields, mv_mode);
            let _ = writeln!(out, "{indent}{} = {}", d.name, coerce.wrap_expr(&rhs));
        }
        None => {
            let _ = writeln!(out, "{indent}{} = {}", d.name, coerce.default_lit());
        }
    }
}

/// Identifies parallel reduction variables (`acc += ...`, `acc -= ...`, `acc *= ...`) inside a
/// `prange` body, plus all referenced outer variables that must be captured by the worker.
#[derive(Debug, Clone)]
struct PrangeReduction {
    var: String,
    op: &'static str, // "+", "-", "*"
    coerce: PyCoerce,
}

fn detect_prange_reductions(
    body: &[PyxStmt],
    loop_var: &str,
    scope_types: &BTreeMap<String, PyCoerce>,
) -> Vec<PrangeReduction> {
    let mut local_decls: BTreeSet<String> = BTreeSet::new();
    local_decls.insert(loop_var.to_owned());
    collect_local_decls(body, &mut local_decls);

    let mut reds: BTreeMap<String, &'static str> = BTreeMap::new();
    scan_reductions(body, &local_decls, &mut reds);

    reds.into_iter()
        .map(|(var, op)| {
            let coerce = scope_types.get(&var).copied().unwrap_or(PyCoerce::Float);
            PrangeReduction { var, op, coerce }
        })
        .collect()
}

fn collect_local_decls(stmts: &[PyxStmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            PyxStmt::CdefVars(ds) => {
                for d in ds {
                    out.insert(d.name.clone());
                }
            }
            PyxStmt::ForFrom { var, body, .. } | PyxStmt::ForPrange { var, body, .. } => {
                out.insert(var.clone());
                collect_local_decls(body, out);
            }
            PyxStmt::WithNogil { body, .. } | PyxStmt::Compound { body, .. } => {
                collect_local_decls(body, out);
            }
            PyxStmt::Simple { .. } => {}
        }
    }
}

fn scan_reductions(
    stmts: &[PyxStmt],
    local_decls: &BTreeSet<String>,
    reds: &mut BTreeMap<String, &'static str>,
) {
    for s in stmts {
        match s {
            PyxStmt::Simple { text, .. } => {
                for (tok, op) in [("+=", "+"), ("-=", "-"), ("*=", "*")] {
                    if let Some((lhs, _)) = text.split_once(tok) {
                        let lhs = lhs.trim();
                        if is_plain_ident(lhs) && !local_decls.contains(lhs) {
                            reds.entry(lhs.to_owned()).or_insert(op);
                        }
                    }
                }
            }
            PyxStmt::ForFrom { body, .. }
            | PyxStmt::ForPrange { body, .. }
            | PyxStmt::WithNogil { body, .. }
            | PyxStmt::Compound { body, .. } => scan_reductions(body, local_decls, reds),
            PyxStmt::CdefVars(_) => {}
        }
    }
}

fn collect_used_idents(stmts: &[PyxStmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            PyxStmt::Simple { text, .. } => collect_idents_in_str(text, out),
            PyxStmt::CdefVars(ds) => {
                for d in ds {
                    if let Some(init) = &d.init {
                        collect_idents_in_str(init, out);
                    }
                }
            }
            PyxStmt::Compound { header, body, .. } => {
                collect_idents_in_str(header, out);
                collect_used_idents(body, out);
            }
            PyxStmt::ForFrom {
                lower,
                upper,
                step,
                body,
                ..
            } => {
                collect_idents_in_str(lower, out);
                collect_idents_in_str(upper, out);
                if let Some(st) = step {
                    collect_idents_in_str(st, out);
                }
                collect_used_idents(body, out);
            }
            PyxStmt::ForPrange {
                start,
                stop,
                step,
                body,
                ..
            } => {
                collect_idents_in_str(start, out);
                collect_idents_in_str(stop, out);
                if let Some(st) = step {
                    collect_idents_in_str(st, out);
                }
                collect_used_idents(body, out);
            }
            PyxStmt::WithNogil { body, .. } => collect_used_idents(body, out),
        }
    }
}

fn collect_idents_in_str(s: &str, out: &mut BTreeSet<String>) {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut in_str: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_str = Some(b);
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            let prev_is_dot = start > 0 && bytes[start - 1] == b'.';
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if !prev_is_dot {
                out.insert(s[start..i].to_owned());
            }
        } else {
            i += 1;
        }
    }
}

fn is_plain_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[allow(clippy::too_many_arguments)]
fn emit_prange_loop(
    var: &str,
    start: &str,
    stop: &str,
    step: Option<&str>,
    num_threads: Option<&str>,
    body: &[PyxStmt],
    module: &PyxModule,
    ctx: &mut DirectLowerCtx,
    indent: &str,
    readonly_fields: Option<&BTreeMap<String, String>>,
    scope_types: &mut BTreeMap<String, PyCoerce>,
    mv_mode: &MvMode<'_>,
    out: &mut String,
) -> Result<(), String> {
    ctx.need_threading = true;
    ctx.need_os = true;
    let wid = ctx.prange_counter;
    ctx.prange_counter += 1;
    let worker_name = format!("_pyc_prange_worker_{wid}");

    let reds = detect_prange_reductions(body, var, scope_types);
    let red_names: BTreeSet<String> = reds.iter().map(|r| r.var.clone()).collect();

    // Determine outer variables referenced by the prange body (excluding loop var, reductions, keywords).
    let mut used = BTreeSet::new();
    collect_used_idents(body, &mut used);
    let mut captured: Vec<(String, PyCoerce)> = Vec::new();
    for (sname, &sc) in scope_types.iter() {
        if sname != var && !red_names.contains(sname) && used.contains(sname) {
            captured.push((sname.clone(), sc));
        }
    }
    // Also capture any 2D flat shape helper variables if inside `Flat2D` mode.
    if let MvMode::Flat2D(mv2d_set) = mv_mode {
        for mv in *mv2d_set {
            if used.contains(mv) {
                for suffix in ["rows", "cols"] {
                    let sname = format!("_{mv}_{suffix}");
                    if !captured.iter().any(|(n, _)| n == &sname) {
                        captured.push((sname, PyCoerce::Int));
                    }
                }
            }
        }
    }

    // Build top-level unboxed parallel worker function!
    let mut wsrc = String::new();
    let mut wparams = vec![
        "_p_start".to_owned(),
        "_p_stop".to_owned(),
        "_p_step".to_owned(),
    ];
    for (cname, _) in &captured {
        wparams.push(cname.clone());
    }
    if !reds.is_empty() {
        wparams.push("_p_out".to_owned());
        wparams.push("_p_tid".to_owned());
    }
    let _ = writeln!(wsrc, "def {worker_name}({}):", wparams.join(", "));
    let _ = writeln!(wsrc, "    _p_start = int(_p_start)");
    let _ = writeln!(wsrc, "    _p_stop = int(_p_stop)");
    let _ = writeln!(wsrc, "    _p_step = int(_p_step)");
    for (cname, cc) in &captured {
        if *cc != PyCoerce::Plain {
            let _ = writeln!(wsrc, "    {cname} = {}", cc.wrap_expr(cname));
        }
    }
    if !reds.is_empty() {
        let _ = writeln!(wsrc, "    _p_tid = int(_p_tid)");
    }
    for r in &reds {
        let identity = match (r.op, r.coerce) {
            ("*", PyCoerce::Float) => "1.0",
            ("*", _) => "1",
            (_, PyCoerce::Float) => "0.0",
            (_, _) => "0",
        };
        let _ = writeln!(wsrc, "    {} = {identity}", r.var);
    }
    let _ = writeln!(wsrc, "    for {var} in range(_p_start, _p_stop, _p_step):");
    let mut worker_scope = scope_types.clone();
    worker_scope.insert(var.to_owned(), PyCoerce::Int);
    emit_stmts(
        body,
        module,
        ctx,
        "        ",
        readonly_fields,
        &mut worker_scope,
        mv_mode,
        &mut wsrc,
    )?;
    if reds.len() == 1 {
        let _ = writeln!(wsrc, "    _p_out[_p_tid] = {}", reds[0].var);
    } else if reds.len() > 1 {
        let tup: Vec<&str> = reds.iter().map(|r| r.var.as_str()).collect();
        let _ = writeln!(wsrc, "    _p_out[_p_tid] = ({})", tup.join(", "));
    }
    ctx.hoisted_helpers.push(wsrc);

    // Emit chunked multi-thread dispatch at the `prange` site!
    let start_e = rewrite_expr(start, module, readonly_fields, mv_mode);
    let stop_e = rewrite_expr(stop, module, readonly_fields, mv_mode);
    let step_e = step
        .map(|s| rewrite_expr(s, module, readonly_fields, mv_mode))
        .unwrap_or_else(|| "1".to_owned());
    let nt_e = num_threads
        .map(|nt| {
            format!(
                "int({})",
                rewrite_expr(nt, module, readonly_fields, mv_mode)
            )
        })
        .unwrap_or_else(|| "min(4, _pyc_os.cpu_count() or 1)".to_owned());

    let _ = writeln!(out, "{indent}_p_s0_{wid} = int({start_e})");
    let _ = writeln!(out, "{indent}_p_s1_{wid} = int({stop_e})");
    let _ = writeln!(out, "{indent}_p_st_{wid} = int({step_e})");
    let _ = writeln!(out, "{indent}_p_nt_{wid} = max(1, {nt_e})");
    let _ = writeln!(
        out,
        "{indent}_p_len_{wid} = max(0, (_p_s1_{wid} - _p_s0_{wid} + _p_st_{wid} - 1) // _p_st_{wid}) if _p_st_{wid} > 0 else max(0, (_p_s0_{wid} - _p_s1_{wid} - _p_st_{wid} - 1) // (-_p_st_{wid}))"
    );
    let _ = writeln!(
        out,
        "{indent}_p_nt_{wid} = min(_p_nt_{wid}, max(1, _p_len_{wid}))"
    );

    if !reds.is_empty() {
        let _ = writeln!(out, "{indent}_p_out_{wid} = [None] * _p_nt_{wid}");
    }
    let _ = writeln!(out, "{indent}_p_threads_{wid} = []");
    let _ = writeln!(out, "{indent}_p_base_{wid} = _p_len_{wid} // _p_nt_{wid}");
    let _ = writeln!(out, "{indent}_p_rem_{wid} = _p_len_{wid} % _p_nt_{wid}");

    // Launch worker threads `1.._p_nt` and run chunk `0` on the calling thread!
    let mut cap_arg_list: Vec<String> = captured.iter().map(|(n, _)| n.clone()).collect();
    if !reds.is_empty() {
        cap_arg_list.push(format!("_p_out_{wid}"));
    }
    let cap_str = if cap_arg_list.is_empty() {
        String::new()
    } else {
        format!(", {}", cap_arg_list.join(", "))
    };
    let tid_arg = if reds.is_empty() { "" } else { ", _p_t" };
    let tid0_arg = if reds.is_empty() { "" } else { ", 0" };

    let _ = writeln!(out, "{indent}for _p_t in range(1, _p_nt_{wid}):");
    let _ = writeln!(
        out,
        "{indent}    _p_c0 = _p_t * _p_base_{wid} + min(_p_t, _p_rem_{wid})"
    );
    let _ = writeln!(
        out,
        "{indent}    _p_c1 = (_p_t + 1) * _p_base_{wid} + min(_p_t + 1, _p_rem_{wid})"
    );
    let _ = writeln!(
        out,
        "{indent}    _p_th = _pyc_threading.Thread(target={worker_name}, args=(_p_s0_{wid} + _p_c0 * _p_st_{wid}, _p_s0_{wid} + _p_c1 * _p_st_{wid}, _p_st_{wid}{cap_str}{tid_arg}))"
    );
    let _ = writeln!(out, "{indent}    _p_th.start()");
    let _ = writeln!(out, "{indent}    _p_threads_{wid}.append(_p_th)");
    let _ = writeln!(
        out,
        "{indent}_p_c1_0_{wid} = _p_base_{wid} + (1 if _p_rem_{wid} > 0 else 0)"
    );
    let _ = writeln!(
        out,
        "{indent}{worker_name}(_p_s0_{wid}, _p_s0_{wid} + _p_c1_0_{wid} * _p_st_{wid}, _p_st_{wid}{cap_str}{tid0_arg})"
    );
    let _ = writeln!(out, "{indent}for _p_th in _p_threads_{wid}:");
    let _ = writeln!(out, "{indent}    _p_th.join()");

    // Deterministic reduction merge across chunks `0.._p_nt`.
    if reds.len() == 1 {
        let r = &reds[0];
        let merge_op = if r.op == "-" { "+" } else { r.op };
        let _ = writeln!(out, "{indent}for _p_t in range(_p_nt_{wid}):");
        let _ = writeln!(out, "{indent}    {} {merge_op}= _p_out_{wid}[_p_t]", r.var);
    } else if reds.len() > 1 {
        let _ = writeln!(out, "{indent}for _p_t in range(_p_nt_{wid}):");
        let _ = writeln!(out, "{indent}    _p_part = _p_out_{wid}[_p_t]");
        for (ri, r) in reds.iter().enumerate() {
            let merge_op = if r.op == "-" { "+" } else { r.op };
            let _ = writeln!(out, "{indent}    {} {merge_op}= _p_part[{ri}]", r.var);
        }
    }
    Ok(())
}

/// Rewrites Cython expressions for direct-IR Python output:
/// - `<double>x` / `<int>x` / `<bint>x` casts
/// - `self.ro_field` -> `self._pyc_ro_field` inside `cdef class` methods
/// - `mv.shape[0]` / `mv.shape[1]` and 2D `mv[i, j]` stride/list rewriting.
fn rewrite_expr(
    expr: &str,
    module: &PyxModule,
    readonly_fields: Option<&BTreeMap<String, String>>,
    mv_mode: &MvMode<'_>,
) -> String {
    let mut s = rewrite_c_casts(expr, module);
    if let Some(ro_map) = readonly_fields {
        for (orig, backing) in ro_map {
            let pat = format!("self.{orig}");
            let rep = format!("self.{backing}");
            s = replace_ident_attr(&s, &pat, &rep);
        }
    }
    match mv_mode {
        MvMode::Standard1D(set) => {
            for mv in *set {
                let pat = format!("{mv}.shape[0]");
                s = s.replace(&pat, &format!("len({mv})"));
            }
        }
        MvMode::Flat2D(set) => {
            for mv in *set {
                s = s.replace(&format!("{mv}.shape[0]"), &format!("_{mv}_rows"));
                s = s.replace(&format!("{mv}.shape[1]"), &format!("_{mv}_cols"));
                s = rewrite_2d_index(&s, mv, true);
            }
        }
        MvMode::NestedList(set) => {
            for mv in *set {
                s = s.replace(&format!("{mv}.shape[0]"), &format!("len({mv})"));
                s = s.replace(&format!("{mv}.shape[1]"), &format!("len({mv}[0])"));
                s = rewrite_2d_index(&s, mv, false);
            }
        }
    }
    s
}

fn replace_ident_attr(src: &str, pat: &str, rep: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(pos) = rest.find(pat) {
        let after = pos + pat.len();
        let next_is_ident = rest
            .as_bytes()
            .get(after)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        let prev_is_ident = pos > 0
            && rest
                .as_bytes()
                .get(pos - 1)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        out.push_str(&rest[..pos]);
        if !prev_is_ident && !next_is_ident {
            out.push_str(rep);
        } else {
            out.push_str(pat);
        }
        rest = &rest[after..];
    }
    out.push_str(rest);
    out
}

/// Rewrites `mv[row, col]` to either `mv[(row) * _mv_cols + (col)]` (flat 2D) or `mv[row][col]` (nested list).
fn rewrite_2d_index(src: &str, mv: &str, flat: bool) -> String {
    let needle = format!("{mv}[");
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if src[i..].starts_with(&needle)
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            let bracket_start = i + mv.len();
            if let Some(bracket_end) = find_matching_bracket(src, bracket_start) {
                let inside = &src[bracket_start + 1..bracket_end];
                let parts = split_top_level(inside, ',');
                if parts.len() == 2 {
                    let r = parts[0].trim();
                    let c = parts[1].trim();
                    if flat {
                        let _ = write!(out, "{mv}[({r}) * _{mv}_cols + ({c})]");
                    } else {
                        let _ = write!(out, "{mv}[{r}][{c}]");
                    }
                    i = bracket_end + 1;
                    continue;
                }
            }
        }
        let ch = src[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn find_matching_bracket(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (off, ch) in s[open_idx..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open_idx + off);
                }
            }
            _ => {}
        }
    }
    None
}

fn rewrite_c_casts(line: &str, module: &PyxModule) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len());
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
            if let Ok(ty) = parse_pyx_type(inner_t) {
                let coerce = ty.py_coercion(&module.typedefs, &module.enums);
                let is_known_cast = inner_t == "object" || coerce != PyCoerce::Plain;
                if is_known_cast {
                    let mut j = i + 1 + close + 1;
                    while j < chars.len() && chars[j] == ' ' {
                        j += 1;
                    }
                    let start = j;
                    if j < chars.len() && chars[j] == '(' {
                        j = skip_balanced_chars(&chars, j);
                    } else {
                        while j < chars.len()
                            && (chars[j].is_ascii_alphanumeric()
                                || chars[j] == '_'
                                || chars[j] == '.')
                        {
                            j += 1;
                        }
                    }
                    while j < chars.len() && (chars[j] == '(' || chars[j] == '[') {
                        j = skip_balanced_chars(&chars, j);
                    }
                    let operand: String = chars[start..j].iter().collect();
                    if !operand.is_empty() {
                        out.push_str(&coerce.wrap_expr(&operand));
                        i = j;
                        continue;
                    }
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn skip_balanced_chars(chars: &[char], open: usize) -> usize {
    let mut depth = 0i32;
    let mut i = open;
    while i < chars.len() {
        match chars[i] {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    i
}
