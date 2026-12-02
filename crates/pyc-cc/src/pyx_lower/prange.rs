//! `prange` parallel loop lowering, reduction analysis, and C expression/cast rewriting.

#[allow(unused_imports)]
use super::*;

/// Identifies parallel reduction variables (`acc += ...`, `acc -= ...`, `acc *= ...`) inside a
/// `prange` body, plus all referenced outer variables that must be captured by the worker.
#[derive(Debug, Clone)]
pub(super) struct PrangeReduction {
    pub(super) var: String,
    pub(super) op: &'static str, // "+", "-", "*"
    pub(super) coerce: PyCoerce,
}

pub(super) fn detect_prange_reductions(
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

pub(super) fn collect_local_decls(stmts: &[PyxStmt], out: &mut BTreeSet<String>) {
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

pub(super) fn scan_reductions(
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

pub(super) fn collect_used_idents(stmts: &[PyxStmt], out: &mut BTreeSet<String>) {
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

pub(super) fn collect_idents_in_str(s: &str, out: &mut BTreeSet<String>) {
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

pub(super) fn is_plain_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_prange_loop(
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
pub(super) fn rewrite_expr(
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

pub(super) fn replace_ident_attr(src: &str, pat: &str, rep: &str) -> String {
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
pub(super) fn rewrite_2d_index(src: &str, mv: &str, flat: bool) -> String {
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

pub(super) fn find_matching_bracket(s: &str, open_idx: usize) -> Option<usize> {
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

pub(super) fn rewrite_c_casts(line: &str, module: &PyxModule) -> String {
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

pub(super) fn skip_balanced_chars(chars: &[char], open: usize) -> usize {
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
