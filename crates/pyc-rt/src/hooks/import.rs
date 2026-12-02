//! Module/sys attribute lookup and dynamic `import` / `from ... import` runtime hooks.

#[allow(unused_imports)]
use super::*;

pub(super) fn lookup_in_namespace(ns: PyVal, name: &str) -> Option<PyVal> {
    let ns = unwrap_module_dict(ns).unwrap_or(ns);
    let is_gview = ns.as_obj().is_some_and(|id| {
        crate::arena::with_obj(
            id,
            |o| matches!(o, PyObject::NativeObj { type_name, .. } if type_name == "GlobalsDict"),
        )
        .unwrap_or(false)
    });
    if is_gview {
        return with_rt(|rt| rt.globals.get(name).copied());
    }
    let id = ns.as_obj()?;
    crate::arena::with_obj(id, |o| match o {
        PyObject::Module { attrs, .. } => attrs.get(name),
        PyObject::Dict(d) => d.get_str(name),
        _ => None,
    })
    .flatten()
}

pub(super) fn store_in_namespace(ns: PyVal, name: &str, val: PyVal) {
    let ns = unwrap_module_dict(ns).unwrap_or(ns);
    let (is_dict, is_gview) = ns.as_obj().map_or((false, false), |id| {
        crate::arena::with_obj(id, |o| match o {
            PyObject::Dict(_) => (true, false),
            PyObject::NativeObj { type_name, .. } if type_name == "GlobalsDict" => (false, true),
            _ => (false, false),
        })
        .unwrap_or((false, false))
    });
    if is_gview {
        store_global_name(name, val);
        return;
    }
    if is_dict {
        let k = crate::heap::make_str(name);
        ops::py_dict_set(ns, k, val);
        crate::heap::bump_global_fn_epoch();
        return;
    }
    crate::arena::inc_ref_val(val);
    crate::heap::bump_epoch();
    let prev = ns.as_obj().and_then(|id| {
        crate::arena::with_obj_mut(id, |o| match o {
            PyObject::Module { attrs, .. } => attrs.set(name.to_owned(), val),
            _ => None,
        })
        .flatten()
    });
    if prev.is_some_and(|p| with_rt(|rt| is_callable_obj(rt, p))) {
        crate::heap::bump_global_fn_epoch();
    }
    let old = prev;
    if let Some(o) = old {
        dec_ref(o);
    }
}

pub(super) fn del_in_namespace(ns: PyVal, name: &str) -> bool {
    let ns = unwrap_module_dict(ns).unwrap_or(ns);
    let is_dict = ns.as_obj().is_some_and(|id| {
        crate::arena::with_obj(id, |o| matches!(o, PyObject::Dict(_))).unwrap_or(false)
    });
    if is_dict {
        let Some(did) = ns.as_obj() else {
            return false;
        };
        let k = crate::heap::make_str(name);
        return match crate::dict_storage::dict_remove(did, k) {
            Ok(Some(old)) => {
                crate::heap::bump_epoch();
                dec_ref(old);
                true
            }
            _ => false,
        };
    }
    let old = ns.as_obj().and_then(|id| {
        crate::arena::with_obj_mut(id, |o| match o {
            PyObject::Module { attrs, .. } => attrs.remove(name),
            _ => None,
        })
        .flatten()
    });
    if old.is_some() {
        crate::heap::bump_epoch();
    }
    if let Some(o) = old {
        dec_ref(o);
        true
    } else {
        false
    }
}

// =========================================================================
// Full PEP 451/420 `importlib`-Faithful Import Resolver
// =========================================================================

/// Synchronizes a module entry into both `rt.modules` and live `sys.modules` (if `sys` is loaded).
pub fn sync_sys_module_set(name: &str, mod_val: PyVal) {
    let (old_prev, sys_mods) = with_rt_mut(|rt| {
        let old = match rt.modules.insert(name.to_owned(), mod_val) {
            Some(prev) if prev != mod_val => {
                rt.inc_ref_val(mod_val);
                Some(prev)
            }
            Some(_) => None,
            None => {
                rt.inc_ref_val(mod_val);
                None
            }
        };
        (old, rt.modules.get("sys").copied())
    });
    if let Some(prev) = old_prev {
        dec_ref(prev);
    }
    if let Some(sys_m) = sys_mods
        && let Some(mods_dict) = lookup_in_namespace(sys_m, "modules")
    {
        let k = crate::heap::make_str(name);
        ops::py_dict_set(mods_dict, k, mod_val);
        if ops::has_exc() {
            ops::clear_exc();
        }
    }
}

/// Removes a module entry from both `rt.modules` and live `sys.modules` (if `sys` is loaded).
pub fn sync_sys_module_remove(name: &str) {
    let (removed, sys_mods) = with_rt_mut(|rt| {
        let rem = rt.modules.remove(name);
        let sm = rt.modules.get("sys").copied();
        (rem, sm)
    });
    if let Some(r) = removed {
        dec_ref(r);
    }
    if let Some(sys_m) = sys_mods
        && let Some(mods_dict) = lookup_in_namespace(sys_m, "modules")
        && let Some(did) = mods_dict.as_obj()
    {
        let k = crate::heap::make_str(name);
        let _ = crate::dict_storage::dict_remove(did, k);
    }
}

/// Returns an attribute from `sys` if the `sys` module is already initialized.
pub fn get_sys_attr_if_loaded(attr: &str) -> Option<PyVal> {
    let sys_m = with_rt(|rt| rt.modules.get("sys").copied())?;
    lookup_in_namespace(sys_m, attr)
}

/// Checks live `sys.modules` first (respecting user overrides and deletions), falling back to `rt.modules`.
pub(super) fn lookup_cached_module(name: &str) -> Option<Option<PyVal>> {
    if let Some(mods_dict) = get_sys_attr_if_loaded("modules")
        && let Some(did) = mods_dict.as_obj()
    {
        let found = crate::arena::with_obj(did, |o| match o {
            PyObject::Dict(d) => d.get_str(name),
            _ => None,
        })
        .flatten();
        if let Some(v) = found {
            if v.is_none() {
                // PEP 451: `sys.modules[name] = None` explicitly blocks import!
                return Some(None);
            }
            return Some(Some(v));
        }
        // Only fall back to `rt.modules` for `sys` itself so `sys` stays pinned while respecting
        // explicit `del sys.modules[name]` for other modules.
        if name == "sys" {
            return with_rt(|rt| rt.modules.get(name).copied()).map(Some);
        }
        return None;
    }
    with_rt(|rt| rt.modules.get(name).copied()).map(Some)
}

/// Creates a module object from a PEP 451 `ModuleSpec` without executing it (`importlib.util.module_from_spec`).
pub fn module_from_spec_rt(spec: PyVal) -> PyVal {
    let name_v = ops::py_getattr(spec, "name");
    let mod_name = if ops::has_exc() {
        ops::clear_exc();
        String::new()
    } else {
        fmt::py_str(name_v)
    };
    let loader = ops::py_getattr(spec, "loader");
    let loader = if ops::has_exc() {
        ops::clear_exc();
        PyVal::NONE
    } else {
        loader
    };
    let origin = ops::py_getattr(spec, "origin");
    let origin = if ops::has_exc() {
        ops::clear_exc();
        PyVal::NONE
    } else {
        origin
    };
    let sub_locs = ops::py_getattr(spec, "submodule_search_locations");
    let sub_locs = if ops::has_exc() {
        ops::clear_exc();
        PyVal::NONE
    } else {
        sub_locs
    };
    let parent_v = ops::py_getattr(spec, "parent");
    let pkg_name = if ops::has_exc() {
        ops::clear_exc();
        if !sub_locs.is_none() {
            mod_name.clone()
        } else {
            mod_name
                .rsplit_once('.')
                .map_or_else(String::new, |(p, _)| p.to_owned())
        }
    } else if parent_v.is_none() {
        String::new()
    } else {
        fmt::py_str(parent_v)
    };

    // Call `loader.create_module(spec)` if loader defines it.
    let mut module_val = PyVal::NONE;
    if !loader.is_none() {
        let cm = ops::py_getattr(loader, "create_module");
        if !ops::has_exc() {
            let res = ops::call_value(cm, &[spec], &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            module_val = res;
        } else {
            ops::clear_exc();
        }
    }

    if module_val.is_none() {
        let mod_name_clone = mod_name.clone();
        module_val = with_rt_mut(|rt| {
            let n_str = rt.make_str(mod_name_clone.clone());
            let p_str = rt.make_str(pkg_name.clone());
            let mut attrs = vec![
                ("__name__".to_owned(), n_str),
                ("__loader__".to_owned(), loader),
                ("__package__".to_owned(), p_str),
                ("__spec__".to_owned(), spec),
                ("__doc__".to_owned(), PyVal::NONE),
            ];
            if !origin.is_none() {
                attrs.push(("__file__".to_owned(), origin));
            }
            if !sub_locs.is_none() {
                attrs.push(("__path__".to_owned(), sub_locs));
            }
            rt.alloc(PyObject::Module {
                name: mod_name_clone,
                attrs: crate::dict_storage::OrderedAttrMap::from_vec(attrs),
            })
        });
    } else {
        // Initialize standard PEP 451 module attributes on custom module objects if absent.
        let ensure_attr = |k: &str, v: PyVal| {
            let existing = ops::py_getattr(module_val, k);
            if ops::has_exc() || existing.is_none() {
                if ops::has_exc() {
                    ops::clear_exc();
                }
                ops::py_setattr(module_val, k, v);
                if ops::has_exc() {
                    ops::clear_exc();
                }
            }
        };
        ensure_attr("__name__", crate::heap::make_str(&mod_name));
        ensure_attr("__loader__", loader);
        ensure_attr("__package__", crate::heap::make_str(&pkg_name));
        ensure_attr("__spec__", spec);
        if !origin.is_none() {
            ensure_attr("__file__", origin);
        }
        if !sub_locs.is_none() {
            ensure_attr("__path__", sub_locs);
        }
    }
    module_val
}

/// Executes a PEP 451 `ModuleSpec` into a freshly created or existing module and caches it in `sys.modules`.
pub fn load_module_from_spec(spec: PyVal) -> PyVal {
    let name_v = ops::py_getattr(spec, "name");
    let mod_name = if ops::has_exc() {
        ops::clear_exc();
        return crate::heap::raise_msg("ImportError", "ModuleSpec missing 'name'");
    } else {
        fmt::py_str(name_v)
    };
    let loader = ops::py_getattr(spec, "loader");
    let loader = if ops::has_exc() {
        ops::clear_exc();
        PyVal::NONE
    } else {
        loader
    };
    let module_val = module_from_spec_rt(spec);
    if ops::has_exc() {
        return PyVal::NONE;
    }
    sync_sys_module_set(&mod_name, module_val);
    if !loader.is_none() {
        let em = ops::py_getattr(loader, "exec_module");
        if !ops::has_exc() {
            let _ = ops::call_value(em, &[module_val], &[]);
            if ops::has_exc() {
                sync_sys_module_remove(&mod_name);
                return PyVal::NONE;
            }
        } else {
            ops::clear_exc();
            // Legacy PEP 302 fallback: `loader.load_module(name)`
            let lm = ops::py_getattr(loader, "load_module");
            if !ops::has_exc() {
                let res = ops::call_value(lm, &[crate::heap::make_str(&mod_name)], &[]);
                if ops::has_exc() {
                    sync_sys_module_remove(&mod_name);
                    return PyVal::NONE;
                }
                if !res.is_none() {
                    sync_sys_module_set(&mod_name, res);
                    return res;
                }
            } else {
                ops::clear_exc();
            }
        }
    }
    module_val
}

/// Resolves relative imports (leading dots), dotted packages, circular `sys.modules` caching,
/// PEP 451 `sys.meta_path` finders, AOT-linked modules, built-ins, `pyc-stdlib`,
/// PEP 420 namespace packages, `zipimport`, `pyc-jit` `.py` modules, and C extensions.
pub fn import_module_full(spec: &str) -> PyVal {
    let abs_name = match resolve_relative_name(spec) {
        Ok(n) => n,
        Err(msg) => return crate::heap::raise_msg("ImportError", msg),
    };

    // For dotted names (`pkg.sub.leaf`), import parent packages recursively first and attach child attribute!
    if let Some((parent_name, child_attr)) = abs_name.rsplit_once('.') {
        let parent_mod = import_module_full(parent_name);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let parent_path = lookup_in_namespace(parent_mod, "__path__");
        let child_mod = import_single_absolute_with_path(&abs_name, parent_path);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        // Bind `parent_mod.<child_attr> = child_mod` if not already set.
        if lookup_in_namespace(parent_mod, child_attr).is_none() {
            store_in_namespace(parent_mod, child_attr, child_mod);
        }
        return child_mod;
    }

    import_single_absolute_with_path(&abs_name, None)
}

pub(super) fn resolve_relative_name(spec: &str) -> Result<String, String> {
    let dots = spec.bytes().take_while(|&b| b == b'.').count();
    if dots == 0 {
        return Ok(spec.to_owned());
    }
    let tail = &spec[dots..];
    let pkg = current_package_name();
    if pkg.is_empty() {
        return Err("attempted relative import with no known parent package".to_owned());
    }
    let parts: Vec<&str> = pkg.split('.').collect();
    let up = dots - 1;
    if up > parts.len() {
        return Err("attempted relative import beyond top-level package".to_owned());
    }
    let base_parts = &parts[..parts.len() - up];
    if base_parts.is_empty() {
        if tail.is_empty() {
            return Err("attempted relative import beyond top-level package".to_owned());
        }
        return Ok(tail.to_owned());
    }
    let base = base_parts.join(".");
    if tail.is_empty() {
        Ok(base)
    } else {
        Ok(format!("{base}.{tail}"))
    }
}

pub(super) fn current_package_name() -> String {
    if let Some(frame) = current_globals_frame()
        && let Some(pkg_val) = lookup_in_namespace(frame, "__package__")
        && !pkg_val.is_none()
    {
        return fmt::py_str(pkg_val);
    }
    with_rt(|rt| {
        rt.globals
            .get("__package__")
            .copied()
            .filter(|v| !v.is_none())
            .and_then(|v| {
                v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.to_owned_string()),
                        _ => None,
                    }))
                    .flatten()
                })
            })
            .unwrap_or_default()
    })
}

pub(super) fn try_sys_meta_path(name: &str, parent_path: Option<PyVal>) -> Option<PyVal> {
    let meta_path = get_sys_attr_if_loaded("meta_path")?;
    let finders = meta_path
        .as_obj()
        .and_then(crate::heap::list_to_vals)
        .unwrap_or_default();
    if finders.is_empty() {
        return None;
    }
    let name_v = crate::heap::make_str(name);
    let path_v = parent_path.unwrap_or(PyVal::NONE);
    for finder in finders {
        let find_spec_m = ops::py_getattr(finder, "find_spec");
        if ops::has_exc() {
            ops::clear_exc();
            continue;
        }
        let spec = ops::call_value(find_spec_m, &[name_v, path_v, PyVal::NONE], &[]);
        if ops::has_exc() {
            return Some(PyVal::NONE);
        }
        if !spec.is_none() {
            return Some(load_module_from_spec(spec));
        }
    }
    None
}

pub(super) fn import_single_absolute_with_path(name: &str, parent_path: Option<PyVal>) -> PyVal {
    // 1. Live `sys.modules` / `rt.modules` cache hit (also breaks circular imports cleanly!).
    if let Some(cached_opt) = lookup_cached_module(name) {
        return match cached_opt {
            Some(cached) => cached,
            None => crate::heap::raise_msg(
                "ModuleNotFoundError",
                format!("import of {name} halted; None in sys.modules"),
            ),
        };
    }

    // 2. PEP 451 `sys.meta_path` custom finders (`finder.find_spec(fullname, path, target)`).
    if name != "sys"
        && let Some(m) = try_sys_meta_path(name, parent_path)
    {
        return m;
    }

    // 3. Registered AOT-compiled module linked into the binary.
    if let Some(rec) = with_rt(|rt| rt.aot_modules.get(name).cloned()) {
        let mod_val = with_rt_mut(|rt| {
            let n_str = rt.make_str(rec.name.clone());
            let f_str = rt.make_str(rec.file.clone());
            let p_str = rt.make_str(rec.package.clone());
            let mut attrs = vec![
                ("__name__".to_owned(), n_str),
                ("__file__".to_owned(), f_str),
                ("__package__".to_owned(), p_str),
            ];
            if rec.file.ends_with("__init__.py") {
                let dir_str = std::path::Path::new(&rec.file)
                    .parent()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let dir_val = rt.make_str(dir_str);
                let path_list = rt.make_list(vec![dir_val]);
                attrs.push(("__path__".to_owned(), path_list));
            }
            rt.alloc(PyObject::Module {
                name: rec.name.clone(),
                attrs: crate::dict_storage::OrderedAttrMap::from_vec(attrs),
            })
        });
        sync_sys_module_set(&rec.name, mod_val);

        push_globals_frame(mod_val);
        let _ = (rec.entry)();
        pop_globals_frame();

        if ops::has_exc() {
            sync_sys_module_remove(name);
            return PyVal::NONE;
        }
        return mod_val;
    }

    // 4. `pyc-stdlib` native Rust modules (allows overriding/extending built-ins like `sys`, `functools`, `time`!).
    if let Some(hook) = STDLIB_IMPORT_HOOK.get()
        && let Some(m) = hook(name)
    {
        if !ops::has_exc() {
            sync_sys_module_set(name, m);
        }
        return m;
    }

    // 5. Built-in core modules inside `pyc-rt` (`math`, `sys`, `time`, `gc`, `weakref`, `threading`, `_thread`, `queue`, `asyncio`, `contextvars`).
    if let Some(m) = builtins::try_import_core_module(name) {
        sync_sys_module_set(name, m);
        return m;
    }

    // 6. PEP 451/420 `sys.path_hooks`, `zipimport` (`.zip`/`.whl`), parent `__path__` search,
    //    and implicit multi-directory PEP 420 namespace packages!
    if let Some(hook) = IMPORTLIB_PATH_HOOK.get()
        && let Some(m) = hook(name, parent_path)
    {
        return m;
    }

    // 7. `pyc-jit` filesystem `.py` module loader (`sys.path`, `PYTHONPATH`, `/usr/lib/python3.14`).
    if let Some(hook) = JIT_IMPORT_HOOK.get()
        && let Some(m) = hook(name)
    {
        if !ops::has_exc() {
            sync_sys_module_set(name, m);
        }
        return m;
    }

    // 8. Phase 11 clean-room native C-API / HPy / `abi3` `.so` extension loader (zero libpython!).
    if let Some(hook) = NATIVE_CAPI_IMPORT_HOOK.get()
        && let Some(m) = hook(name)
    {
        if !ops::has_exc() {
            sync_sys_module_set(name, m);
        }
        return m;
    }

    // 9. Phase 10 Tier-1 CPython 3.14 C-API `.so` bridge loader.
    if let Some(hook) = EXT_IMPORT_HOOK.get()
        && let Some(m) = hook(name)
    {
        if !ops::has_exc() {
            sync_sys_module_set(name, m);
        }
        return m;
    }

    crate::heap::raise_msg("ModuleNotFoundError", format!("No module named '{name}'"))
}

/// Implements `from <mod_val> import <attr>` — checks attribute first, then tries submodule `<mod_name>.<attr>`!
pub fn import_from_attr(mod_val: PyVal, attr: &str) -> PyVal {
    if let Some(v) = lookup_in_namespace(mod_val, attr) {
        return v;
    }
    let mod_name = mod_val.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::Module { name, .. } => Some(name.clone()),
            _ => None,
        }))
        .flatten()
    });
    if let Some(mname) = mod_name {
        let sub_name = format!("{mname}.{attr}");
        let sub_mod = import_module_full(&sub_name);
        if !ops::has_exc() {
            store_in_namespace(mod_val, attr, sub_mod);
            return sub_mod;
        }
        ops::clear_exc();
        return crate::heap::raise_msg(
            "ImportError",
            format!("cannot import name '{attr}' from '{mname}'"),
        );
    }
    ops::py_getattr(mod_val, attr)
}

/// Implements `from <mod_val> import *` respecting `__all__` when defined.
pub fn import_star(mod_val: PyVal) {
    if let Some(all_val) = lookup_in_namespace(mod_val, "__all__") {
        let names = ops::collect_iterable(all_val);
        if ops::has_exc() {
            return;
        }
        for name_v in names {
            let name = fmt::py_str(name_v);
            let v = import_from_attr(mod_val, &name);
            if ops::has_exc() {
                return;
            }
            store_global_name(&name, v);
        }
        return;
    }

    let entries = mod_val
        .as_obj()
        .and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::Module { attrs, .. } => Some(attrs.to_vec()),
                _ => None,
            }))
            .flatten()
        })
        .unwrap_or_default();
    for (k, v) in entries {
        if !k.starts_with('_') {
            store_global_name(&k, v);
        }
    }
}
