//! Native `pyc` Python wrapper module emitter for C++ classes and namespaces.

#[allow(unused_imports)]
use super::*;

pub(super) fn native_sig_for_callable(
    has_self: bool,
    params: &[BoundCppParam],
    ret: &CppValType,
) -> String {
    let mut toks: Vec<&'static str> = Vec::new();
    if has_self {
        toks.push("ptr");
    }
    for p in params {
        match &p.ty {
            CppValType::Scalar(tok) => toks.push(tok.name()),
            CppValType::Enum { .. } => toks.push("i64"),
            CppValType::Str(_) => toks.push("cstr"),
            CppValType::StdVec { elem, .. } => {
                toks.push(elem.buf_token().name());
                toks.push("i64");
            }
            CppValType::ClassObj { .. } | CppValType::RawPtr => toks.push("ptr"),
            CppValType::RawBuf(tok) => toks.push(tok.name()),
            CppValType::Void => {}
        }
    }
    format!("{}->{}", toks.join(","), ret.native_ret_token().name())
}

pub(super) fn py_native_arg_exprs(
    has_self: bool,
    params: &[BoundCppParam],
    var_names: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    if has_self {
        out.push("self._ptr".to_owned());
    }
    for (p, vname) in params.iter().zip(var_names.iter()) {
        match &p.ty {
            CppValType::ClassObj { .. } => out.push(format!("{vname}._ptr")),
            CppValType::StdVec { .. } => {
                out.push(vname.clone());
                out.push(format!("len({vname})"));
            }
            _ => out.push(vname.clone()),
        }
    }
    out
}

pub(super) fn emit_pyc_return_expr(
    out: &mut String,
    indent: &str,
    shim_lit: &str,
    sym: &str,
    sig: &str,
    arg_exprs: &[String],
    ret: &CppValType,
) {
    let mut call = format!(
        "__pyc_native__({shim_lit}, {}, {}",
        crate::py_str_literal(sym),
        crate::py_str_literal(sig)
    );
    for a in arg_exprs {
        call.push_str(", ");
        call.push_str(a);
    }
    call.push(')');

    match ret {
        CppValType::Void => {
            let _ = writeln!(out, "{indent}{call}");
        }
        CppValType::Scalar(_)
        | CppValType::Enum { .. }
        | CppValType::Str(_)
        | CppValType::RawPtr
        | CppValType::RawBuf(_) => {
            let _ = writeln!(out, "{indent}return {call}");
        }
        CppValType::StdVec { elem, .. } => {
            let tag = elem.tag();
            let elem_tok = elem.elem_token().name();
            let _ = writeln!(out, "{indent}_n = {call}");
            let _ = writeln!(
                out,
                "{indent}return [__pyc_native__({shim_lit}, \"__pyc_tls_vec_{tag}_get\", \"i64->{elem_tok}\", _i) for _i in range(_n)]"
            );
        }
        CppValType::ClassObj { py_name, pass, .. } => {
            let owned = matches!(pass, ClassPass::ByVal);
            let owned_py = if owned { "True" } else { "False" };
            let _ = writeln!(out, "{indent}_p = {call}");
            if matches!(pass, ClassPass::ByPtr | ClassPass::ByConstPtr) {
                let _ = writeln!(
                    out,
                    "{indent}return None if not _p else {py_name}._from_ptr(_p, {owned_py})"
                );
            } else {
                let _ = writeln!(out, "{indent}return {py_name}._from_ptr(_p, {owned_py})");
            }
        }
    }
}

pub(super) fn emit_pyc_overloaded_body(
    out: &mut String,
    indent: &str,
    shim_lit: &str,
    has_self: bool,
    overloads: &[BoundCppCallable],
    is_ctor: bool,
) {
    // Sort clones by arity then descending specificity rank.
    let mut sorted: Vec<&BoundCppCallable> = overloads.iter().collect();
    sorted.sort_by(|a, b| {
        let ra: u32 = a
            .params
            .iter()
            .map(|p| u32::from(p.ty.overload_rank()))
            .sum();
        let rb: u32 = b
            .params
            .iter()
            .map(|p| u32::from(p.ty.overload_rank()))
            .sum();
        a.params
            .len()
            .cmp(&b.params.len())
            .then_with(|| rb.cmp(&ra))
    });

    // Count how many overloads share each arity.
    let mut arity_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for ov in &sorted {
        *arity_counts.entry(ov.params.len()).or_insert(0) += 1;
    }

    let mut first_branch = true;
    for ov in &sorted {
        let k = ov.params.len();
        let kw = if first_branch { "if" } else { "elif" };
        first_branch = false;

        let shared = arity_counts.get(&k).copied().unwrap_or(1) > 1;
        let cond = if !shared {
            format!("len(_args) == {k}")
        } else {
            let mut checks = vec![format!("len(_args) == {k}")];
            for (idx, p) in ov.params.iter().enumerate() {
                checks.push(p.ty.py_type_check(&format!("_args[{idx}]")));
            }
            checks.join(" and ")
        };
        let _ = writeln!(out, "{indent}{kw} {cond}:");
        let vars: Vec<String> = (0..k).map(|idx| format!("_args[{idx}]")).collect();
        let sig = native_sig_for_callable(has_self, &ov.params, &ov.ret);
        let arg_exprs = py_native_arg_exprs(has_self, &ov.params, &vars);
        let inner = format!("{indent}    ");
        if is_ctor {
            let mut call = format!(
                "__pyc_native__({shim_lit}, {}, {}",
                crate::py_str_literal(&ov.shim_sym),
                crate::py_str_literal(&sig)
            );
            for a in &arg_exprs {
                call.push_str(", ");
                call.push_str(a);
            }
            call.push(')');
            let _ = writeln!(out, "{inner}self._ptr = {call}");
            let _ = writeln!(out, "{inner}self._owned = True");
            let _ = writeln!(out, "{inner}return");
        } else {
            emit_pyc_return_expr(
                out,
                &inner,
                shim_lit,
                &ov.shim_sym,
                &sig,
                &arg_exprs,
                &ov.ret,
            );
        }
    }
    // Second pass for int->float fallback when multiple overloads share an arity.
    for ov in &sorted {
        let k = ov.params.len();
        if arity_counts.get(&k).copied().unwrap_or(1) > 1
            && ov.params.iter().any(|p| {
                matches!(
                    p.ty,
                    CppValType::Scalar(NativeToken::F32 | NativeToken::F64)
                )
            })
        {
            let mut checks = vec![format!("len(_args) == {k}")];
            for (idx, p) in ov.params.iter().enumerate() {
                if matches!(
                    p.ty,
                    CppValType::Scalar(NativeToken::F32 | NativeToken::F64)
                ) {
                    checks.push(format!("isinstance(_args[{idx}], (int, float))"));
                } else {
                    checks.push(p.ty.py_type_check(&format!("_args[{idx}]")));
                }
            }
            let _ = writeln!(out, "{indent}elif {}:", checks.join(" and "));
            let vars: Vec<String> = (0..k).map(|idx| format!("_args[{idx}]")).collect();
            let sig = native_sig_for_callable(has_self, &ov.params, &ov.ret);
            let arg_exprs = py_native_arg_exprs(has_self, &ov.params, &vars);
            let inner = format!("{indent}    ");
            if is_ctor {
                let mut call = format!(
                    "__pyc_native__({shim_lit}, {}, {}",
                    crate::py_str_literal(&ov.shim_sym),
                    crate::py_str_literal(&sig)
                );
                for a in &arg_exprs {
                    call.push_str(", ");
                    call.push_str(a);
                }
                call.push(')');
                let _ = writeln!(out, "{inner}self._ptr = {call}");
                let _ = writeln!(out, "{inner}self._owned = True");
                let _ = writeln!(out, "{inner}return");
            } else {
                emit_pyc_return_expr(
                    out,
                    &inner,
                    shim_lit,
                    &ov.shim_sym,
                    &sig,
                    &arg_exprs,
                    &ov.ret,
                );
            }
        }
    }
    let _ = writeln!(out, "{indent}else:");
    let _ = writeln!(
        out,
        "{indent}    raise TypeError(\"no matching C++ overload for arguments\")"
    );
}

pub(super) fn format_py_param_sig(params: &[BoundCppParam], include_self: bool) -> String {
    let mut parts = Vec::new();
    if include_self {
        parts.push("self".to_owned());
    }
    for p in params {
        if let Some(def) = &p.default_expr {
            parts.push(format!("{}={def}", p.name));
        } else {
            parts.push(p.name.clone());
        }
    }
    parts.join(", ")
}

pub(super) fn emit_doc_line(out: &mut String, indent: &str, doc: Option<&str>) {
    if let Some(d) = doc
        && !d.trim().is_empty()
    {
        let escaped = d
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', " ");
        let _ = writeln!(out, "{indent}\"{escaped}\"");
    }
}

pub(super) fn emit_pyc_cpp_module(
    module: &str,
    shim_lib: &str,
    enums: &[BoundCppEnum],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) -> String {
    let mut out = String::new();
    let shim_lit = crate::py_str_literal(shim_lib);
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen --c++` for module `{module}`. Do not edit."
    );
    let _ = writeln!(
        out,
        "# C++17/20 methods lower directly to unboxed `__pyc_native__` C ABI calls."
    );
    out.push('\n');

    // Enums
    for en in enums {
        let _ = writeln!(out, "class {}:", en.py_name);
        for (vname, val) in &en.variants {
            let _ = writeln!(out, "    {vname} = {val}");
        }
        out.push('\n');
        if !en.is_scoped {
            for (vname, val) in &en.variants {
                let _ = writeln!(out, "{vname} = {val}");
            }
            out.push('\n');
        }
    }

    // Classes (in topological base-before-derived order)
    for cls in classes {
        let base_clause = cls
            .base_py_name
            .as_deref()
            .map_or_else(String::new, |b| format!("({b})"));
        let _ = writeln!(out, "class {}{base_clause}:", cls.py_name);
        emit_doc_line(&mut out, "    ", cls.doc.as_deref());

        // `_from_ptr` helper for wrapping C++ returned handles / references
        let _ = writeln!(out, "    @classmethod");
        let _ = writeln!(out, "    def _from_ptr(cls, ptr, owned=True):");
        let _ = writeln!(out, "        obj = cls.__new__(cls)");
        let _ = writeln!(out, "        obj._ptr = ptr");
        let _ = writeln!(out, "        obj._owned = owned");
        let _ = writeln!(out, "        return obj\n");

        // `__init__`
        if cls.is_abstract || cls.ctors.is_empty() {
            let _ = writeln!(out, "    def __init__(self):");
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            let _ = writeln!(
                out,
                "        raise TypeError(\"C++ class '{}' cannot be directly instantiated\")\n",
                cls.cpp_qualified
            );
        } else if cls.ctors.len() == 1 {
            let c = &cls.ctors[0];
            let ps = format_py_param_sig(&c.params, true);
            let _ = writeln!(out, "    def __init__({ps}):");
            emit_doc_line(&mut out, "        ", c.doc.as_deref());
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            let sig = native_sig_for_callable(false, &c.params, &c.ret);
            let vars: Vec<String> = c.params.iter().map(|p| p.name.clone()).collect();
            let arg_exprs = py_native_arg_exprs(false, &c.params, &vars);
            let mut call = format!(
                "__pyc_native__({shim_lit}, {}, {}",
                crate::py_str_literal(&c.shim_sym),
                crate::py_str_literal(&sig)
            );
            for a in &arg_exprs {
                call.push_str(", ");
                call.push_str(a);
            }
            call.push(')');
            let _ = writeln!(out, "        self._ptr = {call}");
            let _ = writeln!(out, "        self._owned = True\n");
        } else {
            let _ = writeln!(out, "    def __init__(self, *_args):");
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            emit_pyc_overloaded_body(&mut out, "        ", &shim_lit, false, &cls.ctors, true);
            out.push('\n');
        }

        // RAII `close`, `__del__`, `__enter__`, `__exit__`
        let _ = writeln!(out, "    def close(self):");
        let _ = writeln!(out, "        if self._owned and self._ptr != 0:");
        let _ = writeln!(out, "            _p = self._ptr");
        let _ = writeln!(out, "            self._ptr = 0");
        let _ = writeln!(
            out,
            "            __pyc_native__({shim_lit}, {}, \"ptr->void\", _p)\n",
            crate::py_str_literal(&cls.drop_sym)
        );
        let _ = writeln!(out, "    def __del__(self):");
        let _ = writeln!(out, "        self.close()\n");
        let _ = writeln!(out, "    def __enter__(self):");
        let _ = writeln!(out, "        return self\n");
        let _ = writeln!(out, "    def __exit__(self, exc_type, exc_val, exc_tb):");
        let _ = writeln!(out, "        self.close()");
        let _ = writeln!(out, "        return False\n");

        // POD / public fields as `@property`
        for f in &cls.fields {
            let get_sig = format!("ptr->{}", f.ty.native_ret_token().name());
            let _ = writeln!(out, "    @property");
            let _ = writeln!(out, "    def {}(self):", f.py_name);
            emit_pyc_return_expr(
                &mut out,
                "        ",
                &shim_lit,
                &f.get_sym,
                &get_sig,
                &["self._ptr".to_owned()],
                &f.ty,
            );
            out.push('\n');
            if let Some(set_sym) = &f.set_sym {
                let p = BoundCppParam {
                    name: "val".to_owned(),
                    ty: f.ty.clone(),
                    default_expr: None,
                };
                let set_sig =
                    native_sig_for_callable(true, std::slice::from_ref(&p), &CppValType::Void);
                let arg_exprs = py_native_arg_exprs(true, &[p], &["val".to_owned()]);
                let _ = writeln!(out, "    @{}.setter", f.py_name);
                let _ = writeln!(out, "    def {}(self, val):", f.py_name);
                emit_pyc_return_expr(
                    &mut out,
                    "        ",
                    &shim_lit,
                    set_sym,
                    &set_sig,
                    &arg_exprs,
                    &CppValType::Void,
                );
                out.push('\n');
            }
        }

        // Methods
        for (mname, overloads) in &cls.methods {
            let all_static = overloads.iter().all(|m| m.is_static);
            if overloads.len() == 1 {
                let m = &overloads[0];
                if m.is_static {
                    let _ = writeln!(out, "    @staticmethod");
                }
                let ps = format_py_param_sig(&m.params, !m.is_static);
                let _ = writeln!(out, "    def {mname}({ps}):");
                emit_doc_line(&mut out, "        ", m.doc.as_deref());
                let sig = native_sig_for_callable(!m.is_static, &m.params, &m.ret);
                let vars: Vec<String> = m.params.iter().map(|p| p.name.clone()).collect();
                let arg_exprs = py_native_arg_exprs(!m.is_static, &m.params, &vars);
                emit_pyc_return_expr(
                    &mut out,
                    "        ",
                    &shim_lit,
                    &m.shim_sym,
                    &sig,
                    &arg_exprs,
                    &m.ret,
                );
                out.push('\n');
            } else {
                if all_static {
                    let _ = writeln!(out, "    @staticmethod");
                    let _ = writeln!(out, "    def {mname}(*_args):");
                } else {
                    let _ = writeln!(out, "    def {mname}(self, *_args):");
                }
                emit_pyc_overloaded_body(
                    &mut out,
                    "        ",
                    &shim_lit,
                    !all_static,
                    overloads,
                    false,
                );
                out.push('\n');
            }
        }
        out.push('\n');
    }

    // Free / namespaced functions
    let mut emitted_top_fns: BTreeSet<String> = BTreeSet::new();
    for ((ns, fname), overloads) in free_fns {
        let unique_name = if !emitted_top_fns.contains(fname) {
            fname.clone()
        } else {
            format!("{}_{fname}", ns.join("_"))
        };
        emitted_top_fns.insert(unique_name.clone());
        if overloads.len() == 1 {
            let f = &overloads[0];
            let ps = format_py_param_sig(&f.params, false);
            let _ = writeln!(out, "def {unique_name}({ps}):");
            emit_doc_line(&mut out, "    ", f.doc.as_deref());
            let sig = native_sig_for_callable(false, &f.params, &f.ret);
            let vars: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            let arg_exprs = py_native_arg_exprs(false, &f.params, &vars);
            emit_pyc_return_expr(
                &mut out,
                "    ",
                &shim_lit,
                &f.shim_sym,
                &sig,
                &arg_exprs,
                &f.ret,
            );
            out.push('\n');
        } else {
            let _ = writeln!(out, "def {unique_name}(*_args):");
            emit_pyc_overloaded_body(&mut out, "    ", &shim_lit, false, overloads, false);
            out.push('\n');
        }
    }

    // Emit namespace container classes (`geom.Mesh`, `geom.Vec3`, `math.clamp_val_double`, ...)
    emit_namespace_containers(&mut out, enums, classes, free_fns);
    out
}

pub(super) fn emit_namespace_containers(
    out: &mut String,
    enums: &[BoundCppEnum],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) {
    // Collect top-level namespace names -> members `(attr_name, target_expr)`
    let mut ns_members: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for en in enums {
        if let Some(root) = en.namespace.first() {
            ns_members
                .entry(root.clone())
                .or_default()
                .push((en.py_name.clone(), en.py_name.clone()));
        }
    }
    for cls in classes {
        if let Some(root) = cls.namespace.first() {
            ns_members
                .entry(root.clone())
                .or_default()
                .push((cls.py_name.clone(), cls.py_name.clone()));
        }
    }
    let mut seen_fn_top: BTreeSet<String> = BTreeSet::new();
    for (ns, fname) in free_fns.keys() {
        let top = if !seen_fn_top.contains(fname) {
            fname.clone()
        } else {
            format!("{}_{fname}", ns.join("_"))
        };
        seen_fn_top.insert(top.clone());
        if let Some(root) = ns.first() {
            ns_members
                .entry(root.clone())
                .or_default()
                .push((fname.clone(), format!("staticmethod({top})")));
        }
    }

    for (ns_name, members) in ns_members {
        let clean_ns = sanitize_ident(&ns_name, "ns_");
        let _ = writeln!(out, "class {clean_ns}:");
        for (attr, target) in members {
            let _ = writeln!(out, "    {attr} = {target}");
        }
        out.push('\n');
    }
}
