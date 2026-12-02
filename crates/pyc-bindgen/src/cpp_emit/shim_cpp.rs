//! Extern-C C++ shim generator, topological class sorter, compiler, and driver.

#[allow(unused_imports)]
use super::*;

pub(super) fn c_shim_param_list(
    has_self: bool,
    self_const: bool,
    params: &[BoundCppParam],
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if has_self {
        parts.push(if self_const {
            "const void* _self".to_owned()
        } else {
            "void* _self".to_owned()
        });
    }
    for (i, p) in params.iter().enumerate() {
        match &p.ty {
            CppValType::Scalar(tok) => parts.push(format!("{} _a{i}", native_to_c_type(*tok))),
            CppValType::Enum { .. } => parts.push(format!("int64_t _a{i}")),
            CppValType::Str(_) => parts.push(format!("const char* _a{i}")),
            CppValType::StdVec { elem, .. } => {
                parts.push(format!("const {}* _a{i}_ptr", elem.cpp_type()));
                parts.push(format!("int64_t _a{i}_len"));
            }
            CppValType::ClassObj { pass, .. } => {
                if matches!(
                    pass,
                    ClassPass::ByConstRef | ClassPass::ByConstPtr | ClassPass::ByVal
                ) {
                    parts.push(format!("const void* _a{i}"));
                } else {
                    parts.push(format!("void* _a{i}"));
                }
            }
            CppValType::RawBuf(tok) => parts.push(format!("{} _a{i}", native_to_c_type(*tok))),
            CppValType::RawPtr => parts.push(format!("void* _a{i}")),
            CppValType::Void => {}
        }
    }
    if parts.is_empty() {
        "void".to_owned()
    } else {
        parts.join(", ")
    }
}

pub(super) fn c_shim_arg_expr(i: usize, p: &BoundCppParam) -> String {
    match &p.ty {
        CppValType::Scalar(_) | CppValType::RawBuf(_) | CppValType::RawPtr => format!("_a{i}"),
        CppValType::Enum { cpp_qual } => format!("static_cast<{cpp_qual}>(_a{i})"),
        CppValType::Str(StrMode::ConstCharPtr) => format!("_a{i}"),
        CppValType::Str(StrMode::StdStringView) => {
            format!("std::string_view(_a{i} ? _a{i} : \"\")")
        }
        CppValType::Str(StrMode::StdStringVal | StrMode::StdStringConstRef) => {
            format!("std::string(_a{i} ? _a{i} : \"\")")
        }
        CppValType::StdVec {
            elem,
            is_span,
            is_const_elem,
        } => {
            let ct = elem.cpp_type();
            if *is_span {
                if *is_const_elem {
                    format!("std::span<const {ct}>(_a{i}_ptr, static_cast<size_t>(_a{i}_len))")
                } else {
                    format!(
                        "std::span<{ct}>(const_cast<{ct}*>(_a{i}_ptr), static_cast<size_t>(_a{i}_len))"
                    )
                }
            } else {
                format!("std::vector<{ct}>(_a{i}_ptr, _a{i}_ptr + (_a{i}_len > 0 ? _a{i}_len : 0))")
            }
        }
        CppValType::ClassObj { cpp_qual, pass, .. } => match pass {
            ClassPass::ByVal | ClassPass::ByConstRef => {
                format!("*static_cast<const {cpp_qual}*>(_a{i})")
            }
            ClassPass::ByMutRef => format!("*static_cast<{cpp_qual}*>(_a{i})"),
            ClassPass::ByConstPtr => format!("static_cast<const {cpp_qual}*>(_a{i})"),
            ClassPass::ByPtr => format!("static_cast<{cpp_qual}*>(_a{i})"),
        },
        CppValType::Void => String::new(),
    }
}

pub(super) fn emit_shim_return(out: &mut String, ret: &CppValType, call_expr: &str) {
    match ret {
        CppValType::Void => {
            let _ = writeln!(out, "    {call_expr};");
        }
        CppValType::Scalar(_) | CppValType::RawPtr | CppValType::RawBuf(_) => {
            let _ = writeln!(out, "    return {call_expr};");
        }
        CppValType::Enum { .. } => {
            let _ = writeln!(out, "    return static_cast<int64_t>({call_expr});");
        }
        CppValType::Str(StrMode::ConstCharPtr) => {
            let _ = writeln!(out, "    return {call_expr};");
        }
        CppValType::Str(
            StrMode::StdStringVal | StrMode::StdStringConstRef | StrMode::StdStringView,
        ) => {
            let _ = writeln!(out, "    __pyc_tls_str = std::string({call_expr});");
            let _ = writeln!(out, "    return __pyc_tls_str.c_str();");
        }
        CppValType::StdVec { elem, .. } => {
            let tag = elem.tag();
            let _ = writeln!(out, "    auto _v = {call_expr};");
            let _ = writeln!(out, "    __pyc_tls_vec_{tag}.assign(_v.begin(), _v.end());");
            let _ = writeln!(
                out,
                "    return static_cast<int64_t>(__pyc_tls_vec_{tag}.size());"
            );
        }
        CppValType::ClassObj { cpp_qual, pass, .. } => match pass {
            ClassPass::ByVal => {
                let _ = writeln!(
                    out,
                    "    return static_cast<void*>(new {cpp_qual}({call_expr}));"
                );
            }
            ClassPass::ByConstRef | ClassPass::ByMutRef => {
                let _ = writeln!(
                    out,
                    "    return const_cast<void*>(static_cast<const void*>(&({call_expr})));"
                );
            }
            ClassPass::ByPtr | ClassPass::ByConstPtr => {
                let _ = writeln!(
                    out,
                    "    return const_cast<void*>(static_cast<const void*>({call_expr}));"
                );
            }
        },
    }
}

pub(super) fn emit_shim_cpp(
    headers: &[PathBuf],
    classes: &[BoundCppClass],
    free_fns: &BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>>,
) -> String {
    let mut out = String::new();
    out.push_str("// Generated by `pyc bindgen --c++` (Phase 37). Do not edit.\n");
    out.push_str("#include <cstddef>\n");
    out.push_str("#include <cstdint>\n");
    out.push_str("#include <string>\n");
    out.push_str("#include <string_view>\n");
    out.push_str("#include <vector>\n");
    out.push_str("#if __cplusplus >= 202002L\n#include <span>\n#endif\n");
    for h in headers {
        let canon = fs::canonicalize(h).unwrap_or_else(|_| h.clone());
        let _ = writeln!(out, "#include \"{}\"", canon.display());
    }
    out.push('\n');
    out.push_str("static thread_local std::string __pyc_tls_str;\n");
    for elem in [
        VecElem::F64,
        VecElem::F32,
        VecElem::I64,
        VecElem::I32,
        VecElem::U8,
    ] {
        let _ = writeln!(
            out,
            "static thread_local std::vector<{}> __pyc_tls_vec_{};",
            elem.cpp_type(),
            elem.tag()
        );
    }
    out.push_str("\nextern \"C\" {\n\n");

    // Thread-local vector return element accessors (unboxed direct CallNative reads)
    for elem in [
        VecElem::F64,
        VecElem::F32,
        VecElem::I64,
        VecElem::I32,
        VecElem::U8,
    ] {
        let ct = elem.cpp_type();
        let tag = elem.tag();
        let _ = writeln!(
            out,
            "__attribute__((visibility(\"default\"))) {ct} __pyc_tls_vec_{tag}_get(int64_t idx) {{\n    return __pyc_tls_vec_{tag}[static_cast<size_t>(idx)];\n}}\n"
        );
    }

    for cls in classes {
        // Destructor
        if cls.has_public_dtor {
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) void {}(void* _self) {{\n    delete static_cast<{}*>(_self);\n}}\n",
                cls.drop_sym, cls.cpp_qualified
            );
        } else {
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) void {}(void* _self) {{\n    (void)_self;\n}}\n",
                cls.drop_sym
            );
        }

        // Constructors
        for ctor in &cls.ctors {
            let plist = c_shim_param_list(false, false, &ctor.params);
            let args: Vec<String> = ctor
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| c_shim_arg_expr(i, p))
                .collect();
            let init_expr = if cls.is_struct && ctor.doc.as_deref() == Some("__pyc_pod_aggregate__")
            {
                format!("new {}{{{}}}", cls.cpp_qualified, args.join(", "))
            } else {
                format!("new {}({})", cls.cpp_qualified, args.join(", "))
            };
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) void* {}({plist}) {{\n    return static_cast<void*>({init_expr});\n}}\n",
                ctor.shim_sym
            );
        }

        // Public fields (getters & setters)
        for f in &cls.fields {
            let rty = f.ty.c_shim_ret_type();
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) {rty} {}(const void* _self) {{",
                f.get_sym
            );
            let field_expr = format!(
                "static_cast<const {}*>(_self)->{}",
                cls.cpp_qualified, f.cpp_name
            );
            emit_shim_return(&mut out, &f.ty, &field_expr);
            out.push_str("}\n\n");

            if let Some(set_sym) = &f.set_sym {
                let p = BoundCppParam {
                    name: "val".to_owned(),
                    ty: f.ty.clone(),
                    default_expr: None,
                };
                let plist = c_shim_param_list(true, false, std::slice::from_ref(&p));
                let rhs = c_shim_arg_expr(0, &p);
                let _ = writeln!(
                    out,
                    "__attribute__((visibility(\"default\"))) void {set_sym}({plist}) {{\n    static_cast<{}*>(_self)->{} = {rhs};\n}}\n",
                    cls.cpp_qualified, f.cpp_name
                );
            }
        }

        // Methods
        for overloads in cls.methods.values() {
            for m in overloads {
                let rty = m.ret.c_shim_ret_type();
                let plist = c_shim_param_list(!m.is_static, m.is_const, &m.params);
                let args: Vec<String> = m
                    .params
                    .iter()
                    .enumerate()
                    .map(|(i, p)| c_shim_arg_expr(i, p))
                    .collect();
                let call_expr = if m.is_static {
                    format!(
                        "{}::{}({})",
                        cls.cpp_qualified,
                        m.cpp_call_target,
                        args.join(", ")
                    )
                } else if m.is_const {
                    format!(
                        "static_cast<const {}*>(_self)->{}({})",
                        cls.cpp_qualified,
                        m.cpp_call_target,
                        args.join(", ")
                    )
                } else {
                    format!(
                        "static_cast<{}*>(_self)->{}({})",
                        cls.cpp_qualified,
                        m.cpp_call_target,
                        args.join(", ")
                    )
                };
                let _ = writeln!(
                    out,
                    "__attribute__((visibility(\"default\"))) {rty} {}({plist}) {{",
                    m.shim_sym
                );
                emit_shim_return(&mut out, &m.ret, &call_expr);
                out.push_str("}\n\n");
            }
        }
    }

    // Free / namespaced functions
    for overloads in free_fns.values() {
        for f in overloads {
            let rty = f.ret.c_shim_ret_type();
            let plist = c_shim_param_list(false, false, &f.params);
            let args: Vec<String> = f
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| c_shim_arg_expr(i, p))
                .collect();
            let call_expr = format!("{}({})", f.cpp_call_target, args.join(", "));
            let _ = writeln!(
                out,
                "__attribute__((visibility(\"default\"))) {rty} {}({plist}) {{",
                f.shim_sym
            );
            emit_shim_return(&mut out, &f.ret, &call_expr);
            out.push_str("}\n\n");
        }
    }

    out.push_str("} // extern \"C\"\n");
    out
}

/// Topologically orders C++ classes so every base class precedes its derived classes.
pub(super) fn sort_classes_topologically(raw: &[RawCppClass]) -> Vec<RawCppClass> {
    let mut remaining: Vec<RawCppClass> = raw.to_vec();
    let mut emitted: BTreeSet<String> = BTreeSet::new();
    let mut ordered: Vec<RawCppClass> = Vec::with_capacity(raw.len());
    let all_names: BTreeSet<String> = raw.iter().map(|c| c.cpp_qualified.clone()).collect();

    while !remaining.is_empty() {
        let mut progressed = false;
        let mut next = Vec::new();
        for cls in remaining {
            let bases_ready = cls
                .bases
                .iter()
                .all(|b| !all_names.contains(b) || emitted.contains(b));
            if bases_ready {
                emitted.insert(cls.cpp_qualified.clone());
                ordered.push(cls);
                progressed = true;
            } else {
                next.push(cls);
            }
        }
        if !progressed {
            ordered.extend(next);
            break;
        }
        remaining = next;
    }
    ordered
}

/// Compiles a generated `<module>_shim.cpp` into a shared library linking the target C++ library.
pub fn compile_cpp_shim(
    shim_cpp: &Path,
    out_so: &Path,
    opts: &BindgenOptions,
) -> Result<(), String> {
    let std_flag = format!("-std={}", opts.cpp_std.as_deref().unwrap_or("c++17"));
    let mut cmd = Command::new("c++");
    cmd.arg(&std_flag)
        .arg("-O3")
        .arg("-shared")
        .arg("-fPIC")
        .arg(shim_cpp)
        .arg("-o")
        .arg(out_so);
    for dir in &opts.include_dirs {
        cmd.arg(format!("-I{}", dir.display()));
    }
    for d in &opts.defines {
        cmd.arg(format!("-D{d}"));
    }
    if !opts.library.is_empty() {
        let lib_path = Path::new(&opts.library);
        if lib_path.is_file() {
            cmd.arg(lib_path);
            if let Some(parent) = lib_path.parent() {
                cmd.arg(format!("-Wl,-rpath,{}", parent.display()));
            }
        } else if opts.library.contains('/') || opts.library.contains(".so") {
            cmd.arg(&opts.library);
        } else {
            cmd.arg(format!("-l{}", opts.library));
        }
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to invoke c++ compiler for shim: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "c++ shim compilation failed (exit {:?}):\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

/// Generates full C++17/20 bindings (shim `.cpp`, optional compiled `.so`, `pyc` module,
/// `ctypes` reference module, and `.pyi` stub) for the configured headers.
pub fn generate_cpp_bindings(opts: &BindgenOptions) -> Result<GeneratedCppBindings, String> {
    if opts.headers.is_empty() {
        return Err("no header files given".into());
    }
    let module = sanitize_ident(&opts.module_name, "cpp_bindings");
    let std_name = opts.cpp_std.as_deref().unwrap_or("c++17");

    let mut clang_args: Vec<String> = vec!["-x".into(), "c++".into(), format!("-std={std_name}")];
    for dir in &opts.include_dirs {
        clang_args.push(format!("-I{}", dir.display()));
    }
    for d in &opts.defines {
        clang_args.push(format!("-D{d}"));
    }

    for h in &opts.headers {
        if !h.is_file() {
            return Err(format!("header not found: {}", h.display()));
        }
    }

    // Ingest optional `.pyi` and Argument Clinic metadata files.
    let mut stubs = StubMetadata::default();
    for sf in &opts.stub_files {
        stubs.merge(ingest_stub_file(sf)?);
    }

    let parsed = parse_cpp_headers(
        &opts.headers,
        &clang_args,
        opts.follow_includes,
        &opts.instantiations,
    )?;

    let ordered_raw = sort_classes_topologically(&parsed.classes);

    // Register every discovered class/struct/template so parameters and returns can reference them.
    let mut known_classes: BTreeMap<String, String> = BTreeMap::new();
    let mut used_py_names: BTreeSet<String> = BTreeSet::new();
    let mut py_name_for_qual: BTreeMap<String, String> = BTreeMap::new();
    for raw_cls in &ordered_raw {
        let mut py_name = sanitize_ident(&raw_cls.name, "CppClass");
        while used_py_names.contains(&py_name) {
            py_name.push('_');
        }
        used_py_names.insert(py_name.clone());
        known_classes.insert(raw_cls.cpp_qualified.clone(), py_name.clone());
        if !raw_cls.namespace.is_empty() {
            known_classes
                .entry(raw_cls.name.clone())
                .or_insert_with(|| py_name.clone());
        }
        py_name_for_qual.insert(raw_cls.cpp_qualified.clone(), py_name);
    }

    let mut skipped: Vec<SkippedFunction> = Vec::new();
    let mut bound_enums: Vec<BoundCppEnum> = Vec::new();
    for raw_en in &parsed.enums {
        let ename = if raw_en.name.is_empty() {
            "Enum".to_owned()
        } else {
            sanitize_ident(&raw_en.name, "Enum")
        };
        bound_enums.push(BoundCppEnum {
            namespace: raw_en.namespace.clone(),
            py_name: ename,
            is_scoped: raw_en.is_scoped,
            variants: raw_en.variants.clone(),
        });
    }

    let mut bound_classes: Vec<BoundCppClass> = Vec::new();
    for raw_cls in &ordered_raw {
        if !opts.only.is_empty()
            && !opts.only.contains(&raw_cls.name)
            && !opts.only.contains(&raw_cls.cpp_qualified)
        {
            continue;
        }
        let py_name = py_name_for_qual
            .get(&raw_cls.cpp_qualified)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&raw_cls.name, "CppClass"));
        let c_id = c_ident(&raw_cls.cpp_qualified);
        let drop_sym = format!("__pyc_cpp_{c_id}_drop");
        let base_py_name = raw_cls
            .bases
            .first()
            .and_then(|b| py_name_for_qual.get(b).cloned());

        // Bind public fields first so POD aggregate ctors know which fields are bindable.
        let mut fields: Vec<BoundCppField> = Vec::new();
        for rf in &raw_cls.fields {
            match map_cpp_type(&rf.ty, true, &known_classes) {
                Ok(ty) => {
                    let fpy = sanitize_ident(&rf.name, "field_");
                    let get_sym = format!("__pyc_cpp_{c_id}_get_{}", c_ident(&rf.name));
                    let set_sym = if rf.is_const {
                        None
                    } else {
                        Some(format!("__pyc_cpp_{c_id}_set_{}", c_ident(&rf.name)))
                    };
                    fields.push(BoundCppField {
                        py_name: fpy,
                        cpp_name: rf.name.clone(),
                        ty,
                        is_const: rf.is_const,
                        get_sym,
                        set_sym,
                    });
                }
                Err(reason) => skipped.push(SkippedFunction {
                    name: format!("{}::{}", raw_cls.cpp_qualified, rf.name),
                    reason,
                }),
            }
        }

        // Bind constructors
        let mut ctors: Vec<BoundCppCallable> = Vec::new();
        if !raw_cls.is_abstract {
            for (idx, rc) in raw_cls.constructors.iter().enumerate() {
                match bind_cpp_ctor(
                    &c_id,
                    &raw_cls.cpp_qualified,
                    &py_name,
                    rc,
                    idx,
                    &known_classes,
                    &stubs,
                ) {
                    Ok(c) => ctors.push(c),
                    Err(reason) => skipped.push(SkippedFunction {
                        name: format!("{}::{}", raw_cls.cpp_qualified, raw_cls.name),
                        reason,
                    }),
                }
            }
            if !raw_cls.has_user_ctor && ctors.is_empty() {
                // Default 0-arg constructor
                ctors.push(BoundCppCallable {
                    shim_sym: format!("__pyc_cpp_{c_id}_new_0"),
                    cpp_call_target: raw_cls.cpp_qualified.clone(),
                    is_static: true,
                    is_const: false,
                    params: Vec::new(),
                    ret: CppValType::ClassObj {
                        cpp_qual: raw_cls.cpp_qualified.clone(),
                        py_name: py_name.clone(),
                        pass: ClassPass::ByVal,
                    },
                    doc: None,
                    return_ann_override: None,
                });
                // POD aggregate constructor if struct has bindable public fields
                if raw_cls.is_struct
                    && !fields.is_empty()
                    && fields.len() == raw_cls.fields.len()
                    && raw_cls.bases.is_empty()
                {
                    let pod_params: Vec<BoundCppParam> = fields
                        .iter()
                        .map(|f| BoundCppParam {
                            name: f.py_name.clone(),
                            ty: f.ty.clone(),
                            default_expr: None,
                        })
                        .collect();
                    ctors.push(BoundCppCallable {
                        shim_sym: format!("__pyc_cpp_{c_id}_new_1"),
                        cpp_call_target: raw_cls.cpp_qualified.clone(),
                        is_static: true,
                        is_const: false,
                        params: pod_params,
                        ret: CppValType::ClassObj {
                            cpp_qual: raw_cls.cpp_qualified.clone(),
                            py_name: py_name.clone(),
                            pass: ClassPass::ByVal,
                        },
                        doc: Some("__pyc_pod_aggregate__".to_owned()),
                        return_ann_override: None,
                    });
                }
            }
        }

        // Bind public methods (grouping overloads by Python name)
        let mut methods: BTreeMap<String, Vec<BoundCppCallable>> = BTreeMap::new();
        for rm in &raw_cls.methods {
            let mkey = sanitize_ident(&rm.name, "method_");
            let ov_idx = methods.get(&mkey).map_or(0, Vec::len);
            match bind_cpp_method(
                &c_id,
                &raw_cls.cpp_qualified,
                &py_name,
                rm,
                ov_idx,
                &known_classes,
                &stubs,
            ) {
                Ok(bm) => methods.entry(mkey).or_default().push(bm),
                Err(reason) => skipped.push(SkippedFunction {
                    name: format!("{}::{}", raw_cls.cpp_qualified, rm.name),
                    reason,
                }),
            }
        }

        let doc = (!raw_cls.doc.is_empty()).then(|| raw_cls.doc.clone());
        bound_classes.push(BoundCppClass {
            namespace: raw_cls.namespace.clone(),
            py_name,
            cpp_qualified: raw_cls.cpp_qualified.clone(),
            base_py_name,
            is_abstract: raw_cls.is_abstract,
            is_struct: raw_cls.is_struct,
            has_public_dtor: raw_cls.has_public_dtor,
            drop_sym,
            ctors,
            methods,
            fields,
            doc,
        });
    }

    // Bind free / namespaced functions
    let mut free_fns: BTreeMap<(Vec<String>, String), Vec<BoundCppCallable>> = BTreeMap::new();
    for rf in &parsed.functions {
        if !opts.only.is_empty()
            && !opts.only.contains(&rf.name)
            && !opts.only.contains(&rf.cpp_qualified)
        {
            continue;
        }
        if let Some(prefix) = &opts.prefix
            && !rf.name.starts_with(prefix.as_str())
        {
            continue;
        }
        let fkey = (rf.namespace.clone(), sanitize_ident(&rf.name, "fn_"));
        let ov_idx = free_fns.get(&fkey).map_or(0, Vec::len);
        match bind_cpp_free_fn(rf, ov_idx, &known_classes, &stubs) {
            Ok(bf) => free_fns.entry(fkey).or_default().push(bf),
            Err(reason) => skipped.push(SkippedFunction {
                name: rf.cpp_qualified.clone(),
                reason,
            }),
        }
    }

    if bound_classes.is_empty() && bound_enums.is_empty() && free_fns.is_empty() {
        let detail = if parsed.errors.is_empty() {
            "no bindable C++ classes, enums, or functions found".to_owned()
        } else {
            format!(
                "no bindable C++ declarations; clang errors: {}",
                parsed.errors.join("; ")
            )
        };
        return Err(detail);
    }

    let shim_cpp_src = emit_shim_cpp(&opts.headers, &bound_classes, &free_fns);

    // Compile the C++ shim `.so` automatically if `shim_out_dir` was supplied.
    let (shim_lib_spec, shim_so_path) = if let Some(dir) = &opts.shim_out_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create shim dir {}: {e}", dir.display()))?;
        let shim_cpp_path = dir.join(format!("{module}_shim.cpp"));
        let so_path = dir.join(format!("lib{module}_shim.so"));
        fs::write(&shim_cpp_path, &shim_cpp_src)
            .map_err(|e| format!("failed to write {}: {e}", shim_cpp_path.display()))?;
        compile_cpp_shim(&shim_cpp_path, &so_path, opts)?;
        let canon = fs::canonicalize(&so_path).unwrap_or_else(|_| so_path.clone());
        (canon.to_string_lossy().into_owned(), Some(canon))
    } else {
        (resolve_library(&format!("{module}_shim")), None)
    };

    let pyc_module_src = emit_pyc_cpp_module(
        &module,
        &shim_lib_spec,
        &bound_enums,
        &bound_classes,
        &free_fns,
    );
    let ctypes_module_src = emit_ctypes_cpp_module(
        &module,
        &shim_lib_spec,
        &bound_enums,
        &bound_classes,
        &free_fns,
    );
    let pyi_src = emit_cpp_pyi(&module, &bound_enums, &bound_classes, &free_fns);

    Ok(GeneratedCppBindings {
        classes: bound_classes.iter().map(|c| c.py_name.clone()).collect(),
        enums: bound_enums.iter().map(|e| e.py_name.clone()).collect(),
        functions: free_fns.keys().map(|(_, n)| n.clone()).collect(),
        skipped,
        warnings: parsed.errors,
        shim_cpp_src,
        shim_so_path,
        pyc_module_src,
        ctypes_module_src,
        pyi_src,
    })
}
