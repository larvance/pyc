//! Multi-module AOT project build, content-hashed caching, and native executable linking.

#[allow(unused_imports)]
use super::*;

/// Discovers all local `.py` / package `__init__.py` dependencies reachable from `entry_file`,
/// compiles each sub-module with content-hashed `.pyc_cache/` object caching, compiles `__main__`,
/// and links everything into a standalone native executable at `output_exe`.
pub fn build_project_executable(
    entry_file: &Path,
    output_exe: &Path,
    options: &LinkOptions,
) -> Result<LinkReport, String> {
    let entry_abs = std::fs::canonicalize(entry_file).unwrap_or_else(|_| entry_file.to_path_buf());
    let entry_dir = entry_abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let isolated = options.startup_flags.isolated;
    let effective_entry_dir = if options.main_file_override.as_deref() == Some("") {
        None
    } else {
        Some(entry_dir.as_path())
    };
    let search_dirs = collect_search_paths(
        effective_entry_dir,
        &options.search_paths,
        options.venv_dir.as_deref(),
        isolated,
        false,
    );
    let stdlib_dirs: Vec<PathBuf> = if options.bundle_static {
        let p = PathBuf::from("/usr/lib/python3.14");
        if p.is_dir() { vec![p] } else { Vec::new() }
    } else {
        Vec::new()
    };

    let main_bytes = std::fs::read(&entry_abs)
        .map_err(|e| format!("failed to read entry '{}': {e}", entry_abs.display()))?;

    let main_parsed = parse_bytes(&main_bytes, ParseOptions::for_version(options.aot.version));
    if main_parsed.has_errors() {
        let msgs: Vec<String> = main_parsed
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.message.clone())
            .collect();
        return Err(format!(
            "syntax error(s) in '{}':\n{}",
            entry_abs.display(),
            msgs.join("\n")
        ));
    }

    // BFS over static import statements to discover all local/venv (and bundled pure-Python) modules.
    let mut visited: FxHashSet<String> = FxHashSet::default();
    let mut queue: VecDeque<String> = VecDeque::new();
    let mut discovered: Vec<DiscoveredModule> = Vec::new();

    let main_pkg_str = options.main_package.as_deref().unwrap_or("");
    if !main_pkg_str.is_empty() {
        enqueue_with_parents(main_pkg_str, &mut visited, &mut queue);
    }
    for extra in &options.extra_modules {
        enqueue_with_parents(extra, &mut visited, &mut queue);
    }
    for dep in extract_imports(&main_parsed.module, &main_parsed.interner, main_pkg_str) {
        enqueue_with_parents(&dep, &mut visited, &mut queue);
    }

    while let Some(mod_name) = queue.pop_front() {
        let found = find_local_module(&mod_name, &search_dirs).or_else(|| {
            if options.bundle_static && !is_native_runtime_module(&mod_name) {
                find_local_module(&mod_name, &stdlib_dirs)
            } else {
                None
            }
        });
        if let Some((path, is_pkg)) = found {
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("failed to read module '{}': {e}", path.display()))?;
            let package = if is_pkg {
                mod_name.clone()
            } else {
                mod_name
                    .rsplit_once('.')
                    .map(|(p, _)| p.to_owned())
                    .unwrap_or_default()
            };
            let parsed = parse_bytes(&bytes, ParseOptions::for_version(options.aot.version));
            if !parsed.has_errors() {
                for dep in extract_imports(&parsed.module, &parsed.interner, &package) {
                    enqueue_with_parents(&dep, &mut visited, &mut queue);
                }
            }
            discovered.push(DiscoveredModule {
                module_name: mod_name,
                file_path: path,
                package,
                source_bytes: bytes,
            });
        }
    }

    // Sort deterministically so `sym_prefix` & `func_id_offset` are stable across incremental builds!
    discovered.sort_by(|a, b| a.module_name.cmp(&b.module_name));

    let cache_dir = options
        .cache_dir
        .clone()
        .unwrap_or_else(|| entry_dir.join(".pyc_cache"));
    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("failed to create cache dir '{}': {e}", cache_dir.display()))?;

    // Project-wide native stub table: forwarding `__pyc_native__` wrappers (from `pyc bindgen`)
    // are resolved at every importing call site into direct unboxed native calls.
    let parallel_jobs = resolve_parallel_jobs(options.jobs);
    let stub_entries = par_map_results(&discovered, parallel_jobs, |_idx, dm| {
        let parsed = parse_bytes(
            &dm.source_bytes,
            ParseOptions::for_version(options.aot.version),
        );
        if parsed.has_errors() {
            return Ok(None);
        }
        let sema = analyze(&parsed.module, &parsed.interner);
        let funcs = detect_native_stubs(&parsed.module, &parsed.interner, &sema);
        let (cls_methods, cls_aliases) =
            detect_native_class_methods(&parsed.module, &parsed.interner, &sema);
        Ok(Some((
            dm.module_name.clone(),
            funcs,
            cls_methods,
            cls_aliases,
        )))
    })?;
    let mut stub_table = NativeStubTable::default();
    for (mod_name, funcs, cls_methods, cls_aliases) in stub_entries.into_iter().flatten() {
        stub_table.insert_module(&mod_name, funcs);
        stub_table.insert_class_methods(&mod_name, cls_methods);
        stub_table.insert_class_aliases(&mod_name, cls_aliases);
    }
    let stub_fingerprint = stub_table.fingerprint();
    let eff_opt_level = options
        .aot
        .optimize_level
        .max(options.startup_flags.optimize);
    let mut emit = options.emit;
    if options.aot.emit_clif {
        emit.clif = true;
    }
    let mut aot_options = options.aot.clone();
    aot_options.optimize_level = eff_opt_level;
    aot_options.native_stubs = Arc::new(stub_table);
    if emit.clif && aot_options.backend == CodegenBackend::Cranelift {
        aot_options.emit_clif = true;
    }

    let repro = aot_options.reproducible;
    let repro_entry_name = entry_abs
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "__main__.py".to_owned());

    let mut main_aot = aot_options.clone();
    main_aot.source_path = Some(match options.main_file_override.as_deref() {
        Some("") => PathBuf::from("<string>"),
        Some(custom) => PathBuf::from(custom),
        None if repro => PathBuf::from(&repro_entry_name),
        None => entry_abs.clone(),
    });
    let main_ir = frontend_to_ir("__main__", &main_bytes, main_aot)?;
    let base_func_offset: u32 = ((main_ir.functions.len() as u32) + 1024).max(4096);

    let need_sub_emit = emit.any();
    let backend_tag = match aot_options.backend {
        CodegenBackend::Cranelift => "cranelift",
        CodegenBackend::Llvm => "llvm",
    };
    let target_tag = aot_options.target_triple.as_deref().unwrap_or("native");

    struct SubCompileResult {
        spec: AotModuleSpec,
        obj_path: PathBuf,
        cache_hit: bool,
        emit_data: Option<(IrModule, Option<String>)>,
    }

    let sub_results = par_map_results(&discovered, parallel_jobs, |idx, dm| {
        let sym_prefix = format!("pyc_m{idx}_");
        let func_id_offset = base_func_offset.saturating_add((idx as u32).saturating_mul(4096));

        let key = hash_module_cache_key(
            &dm.module_name,
            &sym_prefix,
            func_id_offset,
            aot_options.optimize,
            eff_opt_level,
            aot_options.debug_info,
            &aot_options.opt_config,
            backend_tag,
            target_tag,
            &dm.source_bytes,
            &stub_fingerprint,
        );
        let obj_path = cache_dir.join(format!("{key}.o"));

        let canonical_sub_path = if repro {
            format!("{}.py", dm.module_name.replace('.', "/"))
        } else {
            dm.file_path.to_string_lossy().into_owned()
        };
        let spec = AotModuleSpec {
            module_name: dm.module_name.clone(),
            file_path: canonical_sub_path.clone(),
            package: dm.package.clone(),
            sym_prefix: sym_prefix.clone(),
            func_id_offset,
        };

        let static_checks_active =
            aot_options.opt_config.static_errors != pyc_codegen::StaticErrorMode::Off;
        if obj_path.is_file() && !need_sub_emit && !repro && !static_checks_active {
            return Ok(SubCompileResult {
                spec,
                obj_path,
                cache_hit: true,
                emit_data: None,
            });
        }

        let mut sub_aot = aot_options.clone();
        sub_aot.is_sub_module = true;
        sub_aot.source_path = Some(if repro {
            PathBuf::from(&canonical_sub_path)
        } else {
            dm.file_path.clone()
        });
        let sub_ir = frontend_to_ir(&dm.module_name, &dm.source_bytes, sub_aot)?;
        if sub_ir.functions.len() >= 4096 {
            return Err(format!(
                "module '{}' exceeds 4096 functions per AOT unit",
                dm.module_name
            ));
        }
        let compiled = compile_sub_module_object_with_backend(
            &sub_ir,
            &sym_prefix,
            func_id_offset,
            &aot_options,
            emit.clif,
        )?;
        write_file_atomic(&obj_path, &compiled.object_bytes)?;
        let emit_data = if need_sub_emit {
            Some((sub_ir, compiled.clif_ir))
        } else {
            None
        };
        Ok(SubCompileResult {
            spec,
            obj_path,
            cache_hit: false,
            emit_data,
        })
    })?;

    let mut sub_specs: Vec<AotModuleSpec> = Vec::with_capacity(sub_results.len());
    let mut sub_irs_for_emit: Vec<(AotModuleSpec, IrModule, Option<String>)> = Vec::new();
    let mut obj_paths: Vec<PathBuf> = Vec::with_capacity(sub_results.len() + 1);
    let mut cache_hits = 0usize;
    let mut compiled_count = 0usize;

    for res in sub_results {
        if res.cache_hit {
            cache_hits += 1;
        } else {
            compiled_count += 1;
        }
        if let Some((sub_ir, clif_ir)) = res.emit_data {
            sub_irs_for_emit.push((res.spec.clone(), sub_ir, clif_ir));
        }
        sub_specs.push(res.spec);
        obj_paths.push(res.obj_path);
    }

    // Compile `__main__` object (linking startup registration of all sub-modules, flags, and assets).
    let main_file_str = options.main_file_override.clone().unwrap_or_else(|| {
        if repro {
            repro_entry_name.clone()
        } else {
            entry_abs.to_string_lossy().into_owned()
        }
    });
    let eff_flags = RuntimeStartupFlags {
        optimize: eff_opt_level,
        isolated,
        unbuffered: options.startup_flags.unbuffered,
        frozen: options.startup_flags.frozen || options.bundle_static,
    };
    let encoded_pkg = match options.main_package.as_deref() {
        None => "",
        Some("") => "\0",
        Some(p) => p,
    };
    let mut sorted_assets = options.assets.clone();
    if repro {
        sorted_assets.sort_by(|a, b| a.name.cmp(&b.name));
    }
    let main_obj = compile_main_object_with_config(
        &main_ir,
        &main_file_str,
        encoded_pkg,
        &sub_specs,
        &aot_options,
        &eff_flags,
        &sorted_assets,
    )?;
    let main_obj_path = output_exe.with_extension("main.pyc.o");
    std::fs::write(&main_obj_path, &main_obj.object_bytes)
        .map_err(|e| format!("failed to write main object: {e}"))?;
    compiled_count += 1;

    // Emit requested compiler inspection artifacts (`--emit=ir,clif,llvm,llvm-opt,asm`).
    let mut emitted_files: Vec<PathBuf> = Vec::new();
    if emit.any() {
        let multi = !sub_specs.is_empty();
        let emit_dir = if multi {
            let d = append_suffix(output_exe, ".emit");
            std::fs::create_dir_all(&d)
                .map_err(|e| format!("failed to create emit dir '{}': {e}", d.display()))?;
            Some(d)
        } else {
            None
        };
        let path_for = |mod_stem: &str, ext: &str| -> PathBuf {
            if let Some(ref d) = emit_dir {
                d.join(format!("{mod_stem}.{ext}"))
            } else {
                append_suffix(output_exe, &format!(".{ext}"))
            }
        };

        let llvm_specs: Vec<LlvmSubModuleSpec> = sub_specs
            .iter()
            .map(|s| LlvmSubModuleSpec {
                module_name: s.module_name.clone(),
                file_path: s.file_path.clone(),
                package: s.package.clone(),
                sym_prefix: s.sym_prefix.clone(),
            })
            .collect();
        let llvm_cfg = LlvmStartupConfig {
            optimize: eff_flags.optimize,
            isolated: eff_flags.isolated,
            unbuffered: eff_flags.unbuffered,
            frozen: eff_flags.frozen,
            debug_info: aot_options.debug_info,
            assets: options
                .assets
                .iter()
                .map(|a| (a.name.clone(), a.bytes.clone()))
                .collect(),
            target_triple: aot_options.target_triple.clone(),
        };
        let no_filter = LlvmFilterOptions::default();

        if emit.ir {
            let p = path_for("__main__", "ir");
            std::fs::write(&p, dump_module(&main_ir))
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }
        if emit.clif {
            let clif_text = if aot_options.backend == CodegenBackend::Cranelift {
                main_obj.clif_ir.clone().unwrap_or_default()
            } else {
                compile_multi_main_object_ex(
                    &main_ir,
                    &main_file_str,
                    encoded_pkg,
                    &sub_specs,
                    true,
                    aot_options.debug_info,
                    &eff_flags,
                    &options.assets,
                )?
                .clif_ir
                .unwrap_or_default()
            };
            let p = path_for("__main__", "clif");
            std::fs::write(&p, clif_text)
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }
        if emit.llvm {
            let txt = emit_llvm_stage(
                &main_ir,
                "pyc_main_",
                0,
                &main_file_str,
                encoded_pkg,
                &llvm_specs,
                true,
                &llvm_cfg,
                LlvmEmitStage::Lowered,
                &no_filter,
            )?;
            let p = path_for("__main__", "ll");
            std::fs::write(&p, txt)
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }
        if emit.llvm_opt {
            let txt = emit_llvm_stage(
                &main_ir,
                "pyc_main_",
                0,
                &main_file_str,
                encoded_pkg,
                &llvm_specs,
                true,
                &llvm_cfg,
                LlvmEmitStage::Optimized,
                &no_filter,
            )?;
            let p = path_for("__main__", "opt.ll");
            std::fs::write(&p, txt)
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }
        if emit.asm {
            let txt = emit_llvm_stage(
                &main_ir,
                "pyc_main_",
                0,
                &main_file_str,
                encoded_pkg,
                &llvm_specs,
                true,
                &llvm_cfg,
                LlvmEmitStage::Assembly,
                &no_filter,
            )?;
            let p = path_for("__main__", "s");
            std::fs::write(&p, txt)
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }

        for (spec, sub_ir, sub_clif) in &sub_irs_for_emit {
            let stem = spec.module_name.replace('.', "_");
            if emit.ir {
                let p = path_for(&stem, "ir");
                std::fs::write(&p, dump_module(sub_ir))
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
            if emit.clif
                && let Some(clif) = sub_clif
            {
                let p = path_for(&stem, "clif");
                std::fs::write(&p, clif)
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
            if emit.llvm {
                let txt = emit_llvm_stage(
                    sub_ir,
                    &spec.sym_prefix,
                    spec.func_id_offset,
                    "",
                    "",
                    &[],
                    false,
                    &llvm_cfg,
                    LlvmEmitStage::Lowered,
                    &no_filter,
                )?;
                let p = path_for(&stem, "ll");
                std::fs::write(&p, txt)
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
            if emit.llvm_opt {
                let txt = emit_llvm_stage(
                    sub_ir,
                    &spec.sym_prefix,
                    spec.func_id_offset,
                    "",
                    "",
                    &[],
                    false,
                    &llvm_cfg,
                    LlvmEmitStage::Optimized,
                    &no_filter,
                )?;
                let p = path_for(&stem, "opt.ll");
                std::fs::write(&p, txt)
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
            if emit.asm {
                let txt = emit_llvm_stage(
                    sub_ir,
                    &spec.sym_prefix,
                    spec.func_id_offset,
                    "",
                    "",
                    &[],
                    false,
                    &llvm_cfg,
                    LlvmEmitStage::Assembly,
                    &no_filter,
                )?;
                let p = path_for(&stem, "s");
                std::fs::write(&p, txt)
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
        }
    }

    let mut all_objs: Vec<&Path> = Vec::with_capacity(obj_paths.len() + 1);
    all_objs.push(main_obj_path.as_path());
    for p in &obj_paths {
        all_objs.push(p.as_path());
    }

    let link_res = if options.bundle_static {
        let rt_archive = find_runtime_static_archive()?;
        link_objects_ex(&all_objs, &rt_archive, output_exe, true, repro)
    } else {
        let rt_lib = find_runtime_staticlib()?;
        link_objects_ex(&all_objs, &rt_lib, output_exe, false, repro)
    };
    let _ = std::fs::remove_file(&main_obj_path);
    link_res?;

    Ok(LinkReport {
        exe_path: output_exe.to_path_buf(),
        main_file: entry_abs,
        sub_modules: sub_specs.into_iter().map(|s| s.module_name).collect(),
        cache_hits,
        compiled_count,
        bundled_assets: options.assets.len(),
        emitted_files,
        parallel_jobs,
        linker_used: detected_linker_name().to_owned(),
    })
}
