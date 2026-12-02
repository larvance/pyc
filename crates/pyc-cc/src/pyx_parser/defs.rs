//! Struct, enum, `cdef class`, function, parameter, statement, and `prange` parsers.

#[allow(unused_imports)]
use super::*;

pub(super) fn parse_struct_def(
    lines: &[SrcLine],
    start: usize,
) -> Result<(PyxStructDef, usize), String> {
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

pub(super) fn parse_enum_def(
    lines: &[SrcLine],
    start: usize,
) -> Result<(PyxEnumDef, usize), String> {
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

pub(super) fn parse_int_lit(s: &str) -> Result<i64, String> {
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

pub(super) fn parse_cdef_class(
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

pub(super) fn is_func_header(t: &str) -> bool {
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

pub(super) fn parse_func_def(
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

pub(super) fn parse_params(raw: &str, lineno: usize) -> Result<Vec<PyxParam>, String> {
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

pub(super) fn parse_cdef_var_line(line: &str, lineno: usize) -> Result<Vec<PyxLocalDecl>, String> {
    let rest = line
        .strip_prefix("cdef ")
        .ok_or_else(|| format!("line {lineno}: expected `cdef`"))?
        .trim();
    parse_typed_var_list(rest, lineno)
}

/// Parses `double a = 1.0, b, c = 2.0` or `double *p = &x` or `double buf[64]`.
pub(super) fn parse_typed_var_list(rest: &str, lineno: usize) -> Result<Vec<PyxLocalDecl>, String> {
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

pub(super) fn parse_stmt(lines: &[SrcLine], start: usize) -> Result<(PyxStmt, usize), String> {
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

pub(super) fn parse_indented_block(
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

pub(super) type ForFromParsed = (String, String, bool, String, bool, Option<String>);

pub(super) fn parse_for_from_header(line: &str, lineno: usize) -> Result<ForFromParsed, String> {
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

pub(super) type PrangeParsed = (
    String,
    String,
    String,
    Option<String>,
    bool,
    Option<String>,
    Option<String>,
);

pub(super) fn parse_prange_header(line: &str, lineno: usize) -> Result<PrangeParsed, String> {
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
