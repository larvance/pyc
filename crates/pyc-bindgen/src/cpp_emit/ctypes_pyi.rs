//! CPython `ctypes` fallback module emitter and `.pyi` stub generator.

#[allow(unused_imports)]
use super::*;

pub(super) fn ctypes_type_for(ty: &CppValType, is_return: bool) -> &'static str {
    let tok = if is_return {
        ty.native_ret_token()
    } else {
        match ty {
            CppValType::Scalar(t) => *t,
            CppValType::Enum { .. } => NativeToken::I64,
            CppValType::Str(_) => NativeToken::Cstr,
            CppValType::RawBuf(t) => *t,
            _ => NativeToken::Ptr,
        }
    };
    match tok {
        NativeToken::Void => "None",
        NativeToken::Bool => "_ct.c_bool",
        NativeToken::I8 => "_ct.c_byte",
        NativeToken::I16 => "_ct.c_short",
        NativeToken::I32 => "_ct.c_int",
        NativeToken::I64 => "_ct.c_int64",
        NativeToken::U8 => "_ct.c_ubyte",
        NativeToken::U16 => "_ct.c_ushort",
        NativeToken::U32 => "_ct.c_uint",
        NativeToken::U64 => "_ct.c_uint64",
        NativeToken::F32 => "_ct.c_float",
        NativeToken::F64 => "_ct.c_double",
        NativeToken::Cstr => "_ct.c_char_p",
        _ => "_ct.c_void_p",
    }
}

pub(super) fn ctypes_vec_elem_ct(elem: VecElem) -> &'static str {
    match elem {
        VecElem::F64 => "_ct.c_double",
        VecElem::F32 => "_ct.c_float",
        VecElem::I64 => "_ct.c_int64",
        VecElem::I32 => "_ct.c_int",
        VecElem::U8 => "_ct.c_ubyte",
    }
}

pub(super) fn emit_ctypes_argtypes(has_self: bool, params: &[BoundCppParam]) -> String {
    let mut parts = Vec::new();
    if has_self {
        parts.push("_ct.c_void_p".to_owned());
    }
    for p in params {
        match &p.ty {
            CppValType::StdVec { .. } => {
                parts.push("_ct.c_void_p".to_owned());
                parts.push("_ct.c_int64".to_owned());
            }
            other => parts.push(ctypes_type_for(other, false).to_owned()),
        }
    }
    parts.join(", ")
}

pub(super) fn ctypes_arg_exprs(
    has_self: bool,
    params: &[BoundCppParam],
    vars: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    if has_self {
        out.push("self._ptr".to_owned());
    }
    for (p, vname) in params.iter().zip(vars.iter()) {
        match &p.ty {
            CppValType::ClassObj { .. } => out.push(format!("{vname}._ptr")),
            CppValType::Str(_) => out.push(format!("_cstr({vname})")),
            CppValType::StdVec { elem, .. } => {
                out.push(format!("_buf({vname}, {})", ctypes_vec_elem_ct(*elem)));
                out.push(format!("len({vname})"));
            }
            CppValType::RawBuf(tok) => {
                let ct = match tok {
                    NativeToken::BufF64 => "_ct.c_double",
                    NativeToken::BufF32 => "_ct.c_float",
                    NativeToken::BufI64 => "_ct.c_int64",
                    NativeToken::BufI32 => "_ct.c_int",
                    _ => "_ct.c_ubyte",
                };
                out.push(format!("_buf({vname}, {ct})"));
            }
            _ => out.push(vname.clone()),
        }
    }
    out
}

pub(super) fn emit_ctypes_return_expr(
    out: &mut String,
    indent: &str,
    fn_var: &str,
    arg_exprs: &[String],
    ret: &CppValType,
) {
    let call = format!("{fn_var}({})", arg_exprs.join(", "));
    match ret {
        CppValType::Void => {
            let _ = writeln!(out, "{indent}{call}");
        }
        CppValType::Scalar(_)
        | CppValType::Enum { .. }
        | CppValType::RawPtr
        | CppValType::RawBuf(_) => {
            let _ = writeln!(out, "{indent}return {call}");
        }
        CppValType::Str(_) => {
            let _ = writeln!(out, "{indent}_r = {call}");
            let _ = writeln!(
                out,
                "{indent}return _r.decode() if isinstance(_r, bytes) else (_r if _r is not None else \"\")"
            );
        }
        CppValType::StdVec { elem, .. } => {
            let tag = elem.tag();
            let _ = writeln!(out, "{indent}_n = {call}");
            let _ = writeln!(
                out,
                "{indent}return [_vec_get_{tag}(_i) for _i in range(_n)]"
            );
        }
        CppValType::ClassObj { py_name, pass, .. } => {
            let owned_py = if matches!(pass, ClassPass::ByVal) {
                "True"
            } else {
                "False"
            };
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

pub(super) fn emit_ctypes_cpp_module(
    module: &str,
    shim_lib: &str,
    enums: &[BoundCppEnum],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen --c++` for module `{module}` (ctypes reference). Do not edit."
    );
    out.push_str("import ctypes as _ct\n\n");
    let _ = writeln!(
        out,
        "_lib = _ct.CDLL({})\n",
        crate::py_str_literal(shim_lib)
    );
    out.push_str(
        "def _buf(obj, ct):\n\
         \x20   if obj is None:\n\
         \x20       return None\n\
         \x20   if isinstance(obj, bytes):\n\
         \x20       return _ct.create_string_buffer(obj, len(obj))\n\
         \x20   if isinstance(obj, list):\n\
         \x20       return (ct * len(obj))(*obj)\n\
         \x20   mv = memoryview(obj)\n\
         \x20   count = mv.nbytes // _ct.sizeof(ct)\n\
         \x20   if mv.readonly:\n\
         \x20       return (ct * count).from_buffer_copy(obj)\n\
         \x20   return (ct * count).from_buffer(obj)\n\n\
         def _cstr(obj):\n\
         \x20   return obj.encode() if isinstance(obj, str) else obj\n\n",
    );

    for elem in [
        VecElem::F64,
        VecElem::F32,
        VecElem::I64,
        VecElem::I32,
        VecElem::U8,
    ] {
        let tag = elem.tag();
        let ct = ctypes_vec_elem_ct(elem);
        let _ = writeln!(out, "_vec_get_{tag} = _lib.__pyc_tls_vec_{tag}_get");
        let _ = writeln!(out, "_vec_get_{tag}.argtypes = [_ct.c_int64]");
        let _ = writeln!(out, "_vec_get_{tag}.restype = {ct}");
    }
    out.push('\n');

    // Declare all shim C functions upfront
    let mut declare_fn = |sym: &str, has_self: bool, params: &[BoundCppParam], ret: &CppValType| {
        let _ = writeln!(out, "_f_{sym} = _lib.{sym}");
        let _ = writeln!(
            out,
            "_f_{sym}.argtypes = [{}]",
            emit_ctypes_argtypes(has_self, params)
        );
        let _ = writeln!(out, "_f_{sym}.restype = {}", ctypes_type_for(ret, true));
    };

    for cls in classes {
        declare_fn(&cls.drop_sym, true, &[], &CppValType::Void);
        for c in &cls.ctors {
            declare_fn(&c.shim_sym, false, &c.params, &c.ret);
        }
        for f in &cls.fields {
            declare_fn(&f.get_sym, true, &[], &f.ty);
            if let Some(ss) = &f.set_sym {
                let p = BoundCppParam {
                    name: "val".to_owned(),
                    ty: f.ty.clone(),
                    default_expr: None,
                };
                declare_fn(ss, true, &[p], &CppValType::Void);
            }
        }
        for ovs in cls.methods.values() {
            for m in ovs {
                declare_fn(&m.shim_sym, !m.is_static, &m.params, &m.ret);
            }
        }
    }
    for ovs in free_fns.values() {
        for f in ovs {
            declare_fn(&f.shim_sym, false, &f.params, &f.ret);
        }
    }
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

    // Classes
    for cls in classes {
        let base_clause = cls
            .base_py_name
            .as_deref()
            .map_or_else(String::new, |b| format!("({b})"));
        let _ = writeln!(out, "class {}{base_clause}:", cls.py_name);
        let _ = writeln!(out, "    @classmethod");
        let _ = writeln!(out, "    def _from_ptr(cls, ptr, owned=True):");
        let _ = writeln!(out, "        obj = cls.__new__(cls)");
        let _ = writeln!(out, "        obj._ptr = ptr");
        let _ = writeln!(out, "        obj._owned = owned");
        let _ = writeln!(out, "        return obj\n");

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
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            let vars: Vec<String> = c.params.iter().map(|p| p.name.clone()).collect();
            let aexpr = ctypes_arg_exprs(false, &c.params, &vars);
            let _ = writeln!(
                out,
                "        self._ptr = _f_{}({})",
                c.shim_sym,
                aexpr.join(", ")
            );
            let _ = writeln!(out, "        self._owned = True\n");
        } else {
            let _ = writeln!(out, "    def __init__(self, *_args):");
            let _ = writeln!(out, "        self._ptr = 0");
            let _ = writeln!(out, "        self._owned = False");
            emit_ctypes_overloaded_body(&mut out, "        ", false, &cls.ctors, true);
            out.push('\n');
        }

        let _ = writeln!(out, "    def close(self):");
        let _ = writeln!(out, "        if self._owned and self._ptr:");
        let _ = writeln!(out, "            _p = self._ptr");
        let _ = writeln!(out, "            self._ptr = 0");
        let _ = writeln!(out, "            _f_{}(_p)\n", cls.drop_sym);
        let _ = writeln!(out, "    def __del__(self):");
        let _ = writeln!(out, "        self.close()\n");
        let _ = writeln!(out, "    def __enter__(self):");
        let _ = writeln!(out, "        return self\n");
        let _ = writeln!(out, "    def __exit__(self, exc_type, exc_val, exc_tb):");
        let _ = writeln!(out, "        self.close()");
        let _ = writeln!(out, "        return False\n");

        for f in &cls.fields {
            let _ = writeln!(out, "    @property");
            let _ = writeln!(out, "    def {}(self):", f.py_name);
            emit_ctypes_return_expr(
                &mut out,
                "        ",
                &format!("_f_{}", f.get_sym),
                &["self._ptr".to_owned()],
                &f.ty,
            );
            out.push('\n');
            if let Some(ss) = &f.set_sym {
                let p = BoundCppParam {
                    name: "val".to_owned(),
                    ty: f.ty.clone(),
                    default_expr: None,
                };
                let aexpr = ctypes_arg_exprs(true, &[p], &["val".to_owned()]);
                let _ = writeln!(out, "    @{}.setter", f.py_name);
                let _ = writeln!(out, "    def {}(self, val):", f.py_name);
                emit_ctypes_return_expr(
                    &mut out,
                    "        ",
                    &format!("_f_{ss}"),
                    &aexpr,
                    &CppValType::Void,
                );
                out.push('\n');
            }
        }

        for (mname, overloads) in &cls.methods {
            let all_static = overloads.iter().all(|m| m.is_static);
            if overloads.len() == 1 {
                let m = &overloads[0];
                if m.is_static {
                    let _ = writeln!(out, "    @staticmethod");
                }
                let ps = format_py_param_sig(&m.params, !m.is_static);
                let _ = writeln!(out, "    def {mname}({ps}):");
                let vars: Vec<String> = m.params.iter().map(|p| p.name.clone()).collect();
                let aexpr = ctypes_arg_exprs(!m.is_static, &m.params, &vars);
                emit_ctypes_return_expr(
                    &mut out,
                    "        ",
                    &format!("_f_{}", m.shim_sym),
                    &aexpr,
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
                emit_ctypes_overloaded_body(&mut out, "        ", !all_static, overloads, false);
                out.push('\n');
            }
        }
        out.push('\n');
    }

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
            let vars: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            let aexpr = ctypes_arg_exprs(false, &f.params, &vars);
            emit_ctypes_return_expr(
                &mut out,
                "    ",
                &format!("_f_{}", f.shim_sym),
                &aexpr,
                &f.ret,
            );
            out.push('\n');
        } else {
            let _ = writeln!(out, "def {unique_name}(*_args):");
            emit_ctypes_overloaded_body(&mut out, "    ", false, overloads, false);
            out.push('\n');
        }
    }

    emit_namespace_containers(&mut out, enums, classes, free_fns);
    out
}

pub(super) fn emit_ctypes_overloaded_body(
    out: &mut String,
    indent: &str,
    has_self: bool,
    overloads: &[BoundCppCallable],
    is_ctor: bool,
) {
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
    let mut arity_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for ov in &sorted {
        *arity_counts.entry(ov.params.len()).or_insert(0) += 1;
    }
    let mut first = true;
    for ov in &sorted {
        let k = ov.params.len();
        let kw = if first { "if" } else { "elif" };
        first = false;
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
        let aexpr = ctypes_arg_exprs(has_self, &ov.params, &vars);
        let inner = format!("{indent}    ");
        if is_ctor {
            let _ = writeln!(
                out,
                "{inner}self._ptr = _f_{}({})",
                ov.shim_sym,
                aexpr.join(", ")
            );
            let _ = writeln!(out, "{inner}self._owned = True");
            let _ = writeln!(out, "{inner}return");
        } else {
            emit_ctypes_return_expr(out, &inner, &format!("_f_{}", ov.shim_sym), &aexpr, &ov.ret);
        }
    }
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
            let aexpr = ctypes_arg_exprs(has_self, &ov.params, &vars);
            let inner = format!("{indent}    ");
            if is_ctor {
                let _ = writeln!(
                    out,
                    "{inner}self._ptr = _f_{}({})",
                    ov.shim_sym,
                    aexpr.join(", ")
                );
                let _ = writeln!(out, "{inner}self._owned = True");
                let _ = writeln!(out, "{inner}return");
            } else {
                emit_ctypes_return_expr(
                    out,
                    &inner,
                    &format!("_f_{}", ov.shim_sym),
                    &aexpr,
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

pub(super) fn emit_cpp_pyi(
    module: &str,
    enums: &[BoundCppEnum],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by `pyc bindgen --c++` for module `{module}`. Do not edit."
    );
    out.push_str("import array\nfrom typing import overload\n\n");
    out.push_str("_Buffer = bytes | bytearray | memoryview | array.array | list\n\n");

    for en in enums {
        let _ = writeln!(out, "class {}:", en.py_name);
        for (vname, val) in &en.variants {
            let _ = writeln!(out, "    {vname}: int = {val}");
        }
        out.push('\n');
    }

    for cls in classes {
        let base_clause = cls
            .base_py_name
            .as_deref()
            .map_or_else(String::new, |b| format!("({b})"));
        let _ = writeln!(out, "class {}{base_clause}:", cls.py_name);
        emit_doc_line(&mut out, "    ", cls.doc.as_deref());
        let multi_ctor = cls.ctors.len() > 1;
        for c in &cls.ctors {
            if multi_ctor {
                let _ = writeln!(out, "    @overload");
            }
            let ps: Vec<String> = std::iter::once("self".to_owned())
                .chain(c.params.iter().map(|p| {
                    let ann = p.ty.py_annotation(false);
                    match &p.default_expr {
                        Some(d) => format!("{}: {ann} = {d}", p.name),
                        None => format!("{}: {ann}", p.name),
                    }
                }))
                .collect();
            let _ = writeln!(out, "    def __init__({}) -> None: ...", ps.join(", "));
        }
        let _ = writeln!(out, "    def close(self) -> None: ...");
        let _ = writeln!(out, "    def __enter__(self) -> {}: ...", cls.py_name);
        let _ = writeln!(
            out,
            "    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool: ..."
        );
        for f in &cls.fields {
            let ann = f.ty.py_annotation(true);
            let _ = writeln!(out, "    @property");
            let _ = writeln!(out, "    def {}(self) -> {ann}: ...", f.py_name);
            if !f.is_const {
                let _ = writeln!(out, "    @{}.setter", f.py_name);
                let _ = writeln!(out, "    def {}(self, val: {ann}) -> None: ...", f.py_name);
            }
        }
        for (mname, overloads) in &cls.methods {
            let multi = overloads.len() > 1;
            for m in overloads {
                if multi {
                    let _ = writeln!(out, "    @overload");
                }
                if m.is_static {
                    let _ = writeln!(out, "    @staticmethod");
                }
                let mut ps = Vec::new();
                if !m.is_static {
                    ps.push("self".to_owned());
                }
                for p in &m.params {
                    let ann = p.ty.py_annotation(false);
                    match &p.default_expr {
                        Some(d) => ps.push(format!("{}: {ann} = {d}", p.name)),
                        None => ps.push(format!("{}: {ann}", p.name)),
                    }
                }
                let ret_ann = m
                    .return_ann_override
                    .clone()
                    .unwrap_or_else(|| m.ret.py_annotation(true));
                let _ = writeln!(out, "    def {mname}({}) -> {ret_ann}: ...", ps.join(", "));
            }
        }
        out.push('\n');
    }

    for ((_, fname), overloads) in free_fns {
        let multi = overloads.len() > 1;
        for f in overloads {
            if multi {
                let _ = writeln!(out, "@overload");
            }
            let ps: Vec<String> = f
                .params
                .iter()
                .map(|p| {
                    let ann = p.ty.py_annotation(false);
                    match &p.default_expr {
                        Some(d) => format!("{}: {ann} = {d}", p.name),
                        None => format!("{}: {ann}", p.name),
                    }
                })
                .collect();
            let ret_ann = f
                .return_ann_override
                .clone()
                .unwrap_or_else(|| f.ret.py_annotation(true));
            let _ = writeln!(out, "def {fname}({}) -> {ret_ann}: ...", ps.join(", "));
        }
    }
    out
}
