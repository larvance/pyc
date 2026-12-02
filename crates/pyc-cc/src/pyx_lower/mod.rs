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

mod prange;

#[allow(unused_imports)]
use prange::*;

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
