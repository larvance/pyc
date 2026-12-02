//! PEP 451/420 path hook, `importlib.machinery`, `abc`, `util`, and `importlib`.

#[allow(unused_imports)]
use super::*;

pub(super) fn find_spec_in_search_paths(fullname: &str, search_paths: &[String]) -> Option<PyVal> {
    let leaf = fullname.rsplit('.').next().unwrap_or(fullname);
    let mut namespace_dirs: Vec<String> = Vec::new();
    let mut has_native_so = false;

    for raw_entry in search_paths {
        // 1. Custom `sys.path_hooks` if user registered any.
        if let Some(hooks_v) = get_sys_attr_if_loaded("path_hooks") {
            let hooks = collect_seq(hooks_v);
            if !hooks.is_empty() {
                let cache_v = get_sys_attr_if_loaded("path_importer_cache");
                let mut cached_finder: Option<PyVal> = None;
                if let Some(cv) = cache_v
                    && let Some(cid) = cv.as_obj()
                {
                    cached_finder = pyc_rt::arena::with_obj(cid, |o| match o {
                        PyObject::Dict(d) => d.get_str(raw_entry),
                        _ => None,
                    })
                    .flatten();
                }
                let finder = match cached_finder {
                    Some(f) if !f.is_none() => Some(f),
                    Some(_) => None,
                    None => {
                        let mut found_f = None;
                        for hook in hooks {
                            let res = ops::call_value(hook, &[py_str_val(raw_entry)], &[]);
                            if ops::has_exc() {
                                ops::clear_exc();
                                continue;
                            }
                            if !res.is_none() {
                                found_f = Some(res);
                                break;
                            }
                        }
                        if let Some(cv) = cache_v {
                            ops::py_dict_set(
                                cv,
                                py_str_val(raw_entry),
                                found_f.unwrap_or(PyVal::NONE),
                            );
                            if ops::has_exc() {
                                ops::clear_exc();
                            }
                        }
                        found_f
                    }
                };
                if let Some(f) = finder {
                    let fs_m = ops::py_getattr(f, "find_spec");
                    if !ops::has_exc() {
                        let spec = ops::call_value(fs_m, &[py_str_val(fullname), PyVal::NONE], &[]);
                        if ops::has_exc() {
                            return Some(PyVal::NONE);
                        }
                        if !spec.is_none() {
                            return Some(spec);
                        }
                    } else {
                        ops::clear_exc();
                    }
                }
            }
        }

        // 2. `.zip` / `.whl` archive entry on `sys.path` or `parent.__path__`!
        if let Some((archive, prefix)) = split_zip_archive_path(raw_entry)
            && let Ok(entries) = load_zip_cached(&archive)
        {
            let zi = make_zipimporter_obj(archive, prefix, entries);
            let fs_m = ops::py_getattr(zi, "find_spec");
            let spec = ops::call_value(fs_m, &[py_str_val(fullname)], &[]);
            if !ops::has_exc() && !spec.is_none() {
                return Some(spec);
            }
            if ops::has_exc() {
                ops::clear_exc();
            }
            continue;
        }

        // 3. Regular filesystem directory entry.
        let base = if raw_entry.is_empty() {
            PathBuf::from(".")
        } else {
            PathBuf::from(raw_entry)
        };
        if !base.is_dir() {
            continue;
        }

        let pkg_dir = base.join(leaf);
        let pkg_init = pkg_dir.join("__init__.py");
        if pkg_init.is_file() {
            let origin = pkg_init.to_string_lossy().into_owned();
            let loader = make_source_file_loader(fullname.to_owned(), origin.clone());
            return Some(make_module_spec(
                fullname.to_owned(),
                loader,
                Some(origin),
                Some(vec![pkg_dir.to_string_lossy().into_owned()]),
                true,
            ));
        }

        let mod_py = base.join(format!("{leaf}.py"));
        if mod_py.is_file() {
            let origin = mod_py.to_string_lossy().into_owned();
            let loader = make_source_file_loader(fullname.to_owned(), origin.clone());
            return Some(make_module_spec(
                fullname.to_owned(),
                loader,
                Some(origin),
                None,
                false,
            ));
        }

        // Check if a compiled C extension `.so` exists here so we never shadow it with a namespace dir!
        if let Ok(rd) = std::fs::read_dir(&base) {
            let so_prefix = format!("{leaf}.");
            let so_exact = format!("{leaf}.so");
            for entry in rd.flatten() {
                if let Some(fname) = entry.file_name().to_str()
                    && (fname == so_exact
                        || (fname.starts_with(&so_prefix) && fname.ends_with(".so")))
                {
                    has_native_so = true;
                }
            }
        }

        if pkg_dir.is_dir() {
            let dir_str = pkg_dir.to_string_lossy().into_owned();
            if !namespace_dirs.contains(&dir_str) {
                namespace_dirs.push(dir_str);
            }
        }
    }

    // 4. PEP 420 implicit multi-directory namespace package (only if no concrete .py/.so matched)!
    if !namespace_dirs.is_empty() && !has_native_so {
        let loader = make_namespace_loader(fullname.to_owned(), namespace_dirs.clone());
        return Some(make_module_spec(
            fullname.to_owned(),
            loader,
            None,
            Some(namespace_dirs),
            true,
        ));
    }

    None
}

/// Registered into `pyc_rt::hooks::register_importlib_path_hook` by `init_stdlib()`.
pub(crate) fn importlib_path_hook(fullname: &str, parent_path: Option<PyVal>) -> Option<PyVal> {
    let search_paths: Vec<String> = match parent_path {
        Some(pv) if !pv.is_none() => collect_seq(pv).into_iter().map(fmt::py_str).collect(),
        _ => current_sys_path(),
    };
    let spec = find_spec_in_search_paths(fullname, &search_paths)?;
    if ops::has_exc() {
        return Some(PyVal::NONE);
    }
    Some(load_module_from_spec(spec))
}

// =========================================================================
// `importlib`, `importlib.machinery`, `importlib.util`, `importlib.abc`
// =========================================================================

pub(crate) fn build_importlib_machinery_module() -> PyVal {
    let module_spec_ctor = make_fn("ModuleSpec", |args, kw| {
        let name = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .map_or_else(String::new, fmt::py_str);
        let loader = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "loader"))
            .unwrap_or(PyVal::NONE);
        let origin = kw_get(kw, "origin")
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let is_pkg = kw_get(kw, "is_package").is_some_and(ops::py_truthy);
        make_module_spec(name, loader, origin, None, is_pkg)
    });

    let source_loader_ctor = make_fn("SourceFileLoader", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let path = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        make_source_file_loader(name, path)
    });

    let ns_loader_ctor = make_fn("NamespaceLoader", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let paths = args
            .get(1)
            .map(|&v| collect_seq(v).into_iter().map(fmt::py_str).collect())
            .unwrap_or_default();
        make_namespace_loader(name, paths)
    });

    let path_finder = make_native_obj(
        "PathFinder",
        vec![
            (
                "find_spec".to_owned(),
                make_fn("find_spec", |args, _| {
                    let fullname = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
                    let path_arg = args.get(1).copied().filter(|v| !v.is_none());
                    let dirs: Vec<String> = match path_arg {
                        Some(p) => collect_seq(p).into_iter().map(fmt::py_str).collect(),
                        None => current_sys_path(),
                    };
                    find_spec_in_search_paths(&fullname, &dirs).unwrap_or(PyVal::NONE)
                }),
            ),
            (
                "invalidate_caches".to_owned(),
                make_fn("invalidate_caches", |_, _| PyVal::NONE),
            ),
        ],
    );

    let builtin_imp = make_native_obj(
        "BuiltinImporter",
        vec![(
            "find_spec".to_owned(),
            make_fn("find_spec", |_, _| PyVal::NONE),
        )],
    );
    let frozen_imp = make_native_obj(
        "FrozenImporter",
        vec![(
            "find_spec".to_owned(),
            make_fn("find_spec", |_, _| PyVal::NONE),
        )],
    );

    let file_finder_ctor = make_fn("FileFinder", |args, _| {
        let dir = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let d_find = dir.clone();
        make_native_obj(
            "FileFinder",
            vec![
                ("path".to_owned(), py_str_val(dir)),
                (
                    "find_spec".to_owned(),
                    make_fn("find_spec", move |cargs, _| {
                        let fullname = cargs.first().map_or_else(String::new, |&v| fmt::py_str(v));
                        find_spec_in_search_paths(&fullname, std::slice::from_ref(&d_find))
                            .unwrap_or(PyVal::NONE)
                    }),
                ),
            ],
        )
    });

    make_module(
        "importlib.machinery",
        vec![
            ("ModuleSpec".to_owned(), module_spec_ctor),
            ("SourceFileLoader".to_owned(), source_loader_ctor),
            ("NamespaceLoader".to_owned(), ns_loader_ctor),
            ("PathFinder".to_owned(), path_finder),
            ("FileFinder".to_owned(), file_finder_ctor),
            ("BuiltinImporter".to_owned(), builtin_imp),
            ("FrozenImporter".to_owned(), frozen_imp),
            (
                "SOURCE_SUFFIXES".to_owned(),
                py_list_val(vec![py_str_val(".py")]),
            ),
            (
                "EXTENSION_SUFFIXES".to_owned(),
                py_list_val(vec![py_str_val(".so")]),
            ),
            (
                "BYTECODE_SUFFIXES".to_owned(),
                py_list_val(vec![py_str_val(".pyc")]),
            ),
            (
                "all_suffixes".to_owned(),
                make_fn("all_suffixes", |_, _| {
                    py_list_val(vec![
                        py_str_val(".py"),
                        py_str_val(".pyc"),
                        py_str_val(".so"),
                    ])
                }),
            ),
        ],
    )
}

pub(crate) fn build_importlib_abc_module() -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

    let finder_cls =
        pyc_rt::object_model::build_class("Finder", &[obj_cls], py_dict_val(Vec::new()), &[]);

    let mpf_dict = py_dict_val(vec![
        (
            py_str_val("find_spec"),
            make_method_desc("find_spec", Arc::new(|_, _, _| PyVal::NONE)),
        ),
        (
            py_str_val("invalidate_caches"),
            make_method_desc("invalidate_caches", Arc::new(|_, _, _| PyVal::NONE)),
        ),
    ]);
    let mpf_cls = pyc_rt::object_model::build_class("MetaPathFinder", &[finder_cls], mpf_dict, &[]);

    let pef_dict = py_dict_val(vec![
        (
            py_str_val("find_spec"),
            make_method_desc("find_spec", Arc::new(|_, _, _| PyVal::NONE)),
        ),
        (
            py_str_val("invalidate_caches"),
            make_method_desc("invalidate_caches", Arc::new(|_, _, _| PyVal::NONE)),
        ),
    ]);
    let pef_cls =
        pyc_rt::object_model::build_class("PathEntryFinder", &[finder_cls], pef_dict, &[]);

    let loader_dict = py_dict_val(vec![
        (
            py_str_val("create_module"),
            make_method_desc("create_module", Arc::new(|_, _, _| PyVal::NONE)),
        ),
        (
            py_str_val("exec_module"),
            make_method_desc("exec_module", Arc::new(|_, _, _| PyVal::NONE)),
        ),
    ]);
    let loader_cls = pyc_rt::object_model::build_class("Loader", &[obj_cls], loader_dict, &[]);

    let inspect_cls = pyc_rt::object_model::build_class(
        "InspectLoader",
        &[loader_cls],
        py_dict_val(vec![(
            py_str_val("get_source"),
            make_method_desc("get_source", Arc::new(|_, _, _| PyVal::NONE)),
        )]),
        &[],
    );
    let exec_cls = pyc_rt::object_model::build_class(
        "ExecutionLoader",
        &[inspect_cls],
        py_dict_val(Vec::new()),
        &[],
    );
    let source_cls = pyc_rt::object_model::build_class(
        "SourceLoader",
        &[exec_cls],
        py_dict_val(Vec::new()),
        &[],
    );

    make_module(
        "importlib.abc",
        vec![
            ("Finder".to_owned(), finder_cls),
            ("MetaPathFinder".to_owned(), mpf_cls),
            ("PathEntryFinder".to_owned(), pef_cls),
            ("Loader".to_owned(), loader_cls),
            ("InspectLoader".to_owned(), inspect_cls),
            ("ExecutionLoader".to_owned(), exec_cls),
            ("SourceLoader".to_owned(), source_cls),
        ],
    )
}

pub(super) fn resolve_dotted_name(name: &str, package: Option<&str>) -> Result<String, String> {
    if !name.starts_with('.') {
        return Ok(name.to_owned());
    }
    let Some(pkg) = package.filter(|p| !p.is_empty()) else {
        return Err(format!(
            "the 'package' argument is required to perform a relative import for '{name}'"
        ));
    };
    let dots = name.bytes().take_while(|&b| b == b'.').count();
    let tail = &name[dots..];
    let parts: Vec<&str> = pkg.split('.').collect();
    let up = dots - 1;
    if up > parts.len() {
        return Err("attempted relative import beyond top-level package".to_owned());
    }
    let base = parts[..parts.len() - up].join(".");
    if base.is_empty() {
        Ok(tail.to_owned())
    } else if tail.is_empty() {
        Ok(base)
    } else {
        Ok(format!("{base}.{tail}"))
    }
}

pub(crate) fn build_importlib_util_module() -> PyVal {
    let resolve_name_fn = make_fn("resolve_name", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let pkg = args
            .get(1)
            .filter(|v| !v.is_none())
            .map(|&v| fmt::py_str(v));
        match resolve_dotted_name(&name, pkg.as_deref()) {
            Ok(s) => py_str_val(s),
            Err(e) => raise_exc("ImportError", e),
        }
    });

    let spec_from_loader_fn = make_fn("spec_from_loader", |args, kw| {
        let name = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .map_or_else(String::new, fmt::py_str);
        let loader = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "loader"))
            .unwrap_or(PyVal::NONE);
        let origin = kw_get(kw, "origin")
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let is_pkg = kw_get(kw, "is_package").is_some_and(ops::py_truthy);
        make_module_spec(name, loader, origin, None, is_pkg)
    });

    let spec_from_file_location_fn = make_fn("spec_from_file_location", |args, kw| {
        let name = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .map_or_else(String::new, fmt::py_str);
        let loc_v = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "location"))
            .unwrap_or(PyVal::NONE);
        let location = if loc_v.is_none() {
            None
        } else {
            Some(fmt::py_str(loc_v))
        };
        let loader_arg = kw_get(kw, "loader").filter(|v| !v.is_none());
        let loader = match (loader_arg, &location) {
            (Some(l), _) => l,
            (None, Some(loc)) => make_source_file_loader(name.clone(), loc.clone()),
            (None, None) => PyVal::NONE,
        };
        let explicit_sub = kw_get(kw, "submodule_search_locations");
        let (sub_locs, is_pkg) = match explicit_sub {
            Some(v) if !v.is_none() => (
                Some(collect_seq(v).into_iter().map(fmt::py_str).collect()),
                true,
            ),
            Some(_) => (None, false),
            None => {
                if let Some(ref loc) = location
                    && Path::new(loc)
                        .file_name()
                        .and_then(|f| f.to_str())
                        .is_some_and(|f| f == "__init__.py")
                {
                    let pdir = Path::new(loc)
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    (Some(vec![pdir]), true)
                } else {
                    (None, false)
                }
            }
        };
        make_module_spec(name, loader, location, sub_locs, is_pkg)
    });

    let module_from_spec_fn = make_fn("module_from_spec", |args, _| {
        let Some(&spec) = args.first() else {
            return raise_exc("TypeError", "module_from_spec() requires a ModuleSpec");
        };
        module_from_spec_rt(spec)
    });

    let find_spec_fn = make_fn("find_spec", |args, kw| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let pkg = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "package"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let fullname = match resolve_dotted_name(&name, pkg.as_deref()) {
            Ok(n) => n,
            Err(e) => return raise_exc("ImportError", e),
        };
        // 1. Check live `sys.modules` first.
        if let Some(mods) = get_sys_attr_if_loaded("modules")
            && let Some(mid) = mods.as_obj()
            && let Some(m) = pyc_rt::arena::with_obj(mid, |o| match o {
                PyObject::Dict(d) => d.get_str(&fullname),
                _ => None,
            })
            .flatten()
        {
            let sp = ops::py_getattr(m, "__spec__");
            if !ops::has_exc() && !sp.is_none() {
                return sp;
            }
            if ops::has_exc() {
                ops::clear_exc();
            }
            return make_module_spec(
                fullname,
                PyVal::NONE,
                Some("built-in".to_owned()),
                None,
                false,
            );
        }
        // 2. Check `sys.meta_path`.
        let parent_path = if let Some((parent_name, _)) = fullname.rsplit_once('.') {
            let pm = import_module_full(parent_name);
            if ops::has_exc() {
                ops::clear_exc();
                return PyVal::NONE;
            }
            let pp = ops::py_getattr(pm, "__path__");
            if ops::has_exc() {
                ops::clear_exc();
                None
            } else {
                Some(pp)
            }
        } else {
            None
        };
        if let Some(mp) = get_sys_attr_if_loaded("meta_path") {
            let path_v = parent_path.unwrap_or(PyVal::NONE);
            for finder in collect_seq(mp) {
                let fs = ops::py_getattr(finder, "find_spec");
                if ops::has_exc() {
                    ops::clear_exc();
                    continue;
                }
                let sp = ops::call_value(fs, &[py_str_val(&fullname), path_v, PyVal::NONE], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if !sp.is_none() {
                    return sp;
                }
            }
        }
        // 3. Search paths.
        let dirs: Vec<String> = match parent_path {
            Some(pv) => collect_seq(pv).into_iter().map(fmt::py_str).collect(),
            None => current_sys_path(),
        };
        find_spec_in_search_paths(&fullname, &dirs).unwrap_or(PyVal::NONE)
    });

    make_module(
        "importlib.util",
        vec![
            ("resolve_name".to_owned(), resolve_name_fn),
            ("spec_from_loader".to_owned(), spec_from_loader_fn),
            (
                "spec_from_file_location".to_owned(),
                spec_from_file_location_fn,
            ),
            ("module_from_spec".to_owned(), module_from_spec_fn),
            ("find_spec".to_owned(), find_spec_fn),
        ],
    )
}

pub(crate) fn build_importlib_module() -> PyVal {
    let import_module_fn = make_fn("import_module", |args, kw| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let pkg = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "package"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let fullname = match resolve_dotted_name(&name, pkg.as_deref()) {
            Ok(n) => n,
            Err(e) => return raise_exc("ImportError", e),
        };
        import_module_full(&fullname)
    });

    let reload_fn = make_fn("reload", |args, _| {
        let Some(&module) = args.first() else {
            return raise_exc("TypeError", "reload() argument must be a module");
        };
        let mname = {
            let nv = ops::py_getattr(module, "__name__");
            if ops::has_exc() {
                ops::clear_exc();
                return raise_exc("TypeError", "reload() argument must be a module");
            }
            fmt::py_str(nv)
        };
        let spec = ops::py_getattr(module, "__spec__");
        let spec = if ops::has_exc() {
            ops::clear_exc();
            PyVal::NONE
        } else {
            spec
        };
        if !spec.is_none() {
            let loader = ops::py_getattr(spec, "loader");
            if !ops::has_exc() && !loader.is_none() {
                let em = ops::py_getattr(loader, "exec_module");
                if !ops::has_exc() {
                    let _ = ops::call_value(em, &[module], &[]);
                    if ops::has_exc() {
                        return PyVal::NONE;
                    }
                    sync_sys_module_set(&mname, module);
                    return module;
                }
                ops::clear_exc();
            } else if ops::has_exc() {
                ops::clear_exc();
            }
        }
        // Fallback: re-read `__file__` on disk and exec into module in place.
        let fv = ops::py_getattr(module, "__file__");
        if !ops::has_exc() && !fv.is_none() {
            let fpath = fmt::py_str(fv);
            if Path::new(&fpath).is_file() {
                match std::fs::read_to_string(&fpath) {
                    Ok(src) => {
                        let _ = call_eval_hook(&src, EvalMode::Exec, module, module);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        sync_sys_module_set(&mname, module);
                        return module;
                    }
                    Err(e) => return raise_exc("ImportError", e.to_string()),
                }
            }
        } else if ops::has_exc() {
            ops::clear_exc();
        }
        module
    });

    let invalidate_caches_fn = make_fn("invalidate_caches", |_, _| {
        if let Ok(mut g) = zip_cache().lock() {
            g.clear();
        }
        if let Some(cache_v) = get_sys_attr_if_loaded("path_importer_cache") {
            let cm = ops::py_getattr(cache_v, "clear");
            if !ops::has_exc() {
                let _ = ops::call_value(cm, &[], &[]);
            } else {
                ops::clear_exc();
            }
        }
        PyVal::NONE
    });

    make_module(
        "importlib",
        vec![
            ("import_module".to_owned(), import_module_fn),
            ("reload".to_owned(), reload_fn),
            ("invalidate_caches".to_owned(), invalidate_caches_fn),
            ("machinery".to_owned(), build_importlib_machinery_module()),
            ("util".to_owned(), build_importlib_util_module()),
            ("abc".to_owned(), build_importlib_abc_module()),
            ("resources".to_owned(), build_importlib_resources_module()),
            ("metadata".to_owned(), build_importlib_metadata_module()),
            ("__path__".to_owned(), py_list_val(Vec::new())),
        ],
    )
}

// =========================================================================
// `importlib.resources` (Filesystem + `.zip` + `pyc_bundle` `Traversable`)
// =========================================================================
