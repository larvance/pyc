//! Phase 35 `importlib`, `types`, and `zipimport` Stdlib (100% pure safe Rust):
//! - `types`: `ModuleType`, `SimpleNamespace`, `MappingProxyType`, `FunctionType`, `MethodType`,
//!   `GenericAlias`, `UnionType`, `NoneType`.
//! - `zipimport`: `zipimporter`, `ZipImportError` backed by `archive_mod::read_zip_file_map`.
//! - `importlib`: `import_module`, `reload`, `invalidate_caches`, plus submodules:
//!   - `importlib.machinery`: `ModuleSpec`, `SourceFileLoader`, `NamespaceLoader`, `FileFinder`,
//!     `PathFinder`, `BuiltinImporter`, `FrozenImporter`, `SOURCE_SUFFIXES`, `EXTENSION_SUFFIXES`,
//!     `BYTECODE_SUFFIXES`, `all_suffixes`.
//!   - `importlib.util`: `spec_from_loader`, `spec_from_file_location`, `module_from_spec`,
//!     `find_spec`, `resolve_name`.
//!   - `importlib.abc`: real subclassable `Finder`, `MetaPathFinder`, `PathEntryFinder`, `Loader`,
//!     `InspectLoader`, `ExecutionLoader`, `SourceLoader`.
//!   - `importlib.resources`: `files()` returning `Traversable` over filesystem packages, `.zip`
//!     archives, and embedded `pyc_bundle` assets (`rt.bundled_assets`), plus `read_text`,
//!     `read_bytes`, `as_file`.
//!   - `importlib.metadata`: `Distribution`, `PathDistribution`, `EntryPoint`, `EntryPoints`,
//!     `PackageNotFoundError`, `distribution`, `distributions`, `version`, `metadata`, `files`,
//!     `requires`, `entry_points`, `packages_distributions`.
//! - `importlib_path_hook(fullname, parent_path)`: PEP 451 `sys.path_hooks`, `zipimport` on
//!   `sys.path`, multi-dir parent `__path__`, and PEP 420 implicit namespace packages.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, with_rt, with_rt_mut};
use pyc_rt::hooks::{
    EvalMode, call_eval_hook, get_sys_attr_if_loaded, import_module_full, load_module_from_spec,
    module_from_spec_rt, sync_sys_module_set,
};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::archive_mod::read_zip_file_map;
use crate::{
    KeepVal, as_i64, as_str_exact, collect_seq, ensure_exc_subclass, extract_payload, kw_get,
    make_fn, make_module, make_native_obj, make_native_obj_with, py_bytes_val, py_dict_val,
    py_int_val, py_list_val, py_str_val, py_tuple_val, raise_exc,
};

mod machinery;
mod metadata;
mod resources;

#[allow(unused_imports)]
use machinery::*;
pub(crate) use machinery::{
    build_importlib_abc_module, build_importlib_machinery_module, build_importlib_module,
    build_importlib_util_module, importlib_path_hook,
};
pub(crate) use metadata::build_importlib_metadata_module;
#[allow(unused_imports)]
use metadata::*;
pub(crate) use resources::build_importlib_resources_module;
#[allow(unused_imports)]
use resources::*;

type BoundMethodFn = Arc<dyn Fn(PyVal, &[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;

fn make_method_desc(mname: &'static str, f: BoundMethodFn) -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let get_fn = make_fn("__get__", move |args, _| {
        let inst = args.get(1).copied().unwrap_or(PyVal::NONE);
        if inst.is_none() {
            let fa = Arc::clone(&f);
            return make_fn(mname, move |cargs, ckw| {
                let Some(&self_v) = cargs.first() else {
                    return raise_exc("TypeError", "missing self argument");
                };
                fa(self_v, &cargs[1..], ckw)
            });
        }
        let fa = Arc::clone(&f);
        let inst_keep = KeepVal::new(inst);
        make_fn(mname, move |cargs, ckw| fa(inst_keep.val(), cargs, ckw))
    });
    let d_dict = py_dict_val(vec![(py_str_val("__get__"), get_fn)]);
    let d_cls = pyc_rt::object_model::build_class("_ImportlibMethodDesc", &[obj_cls], d_dict, &[]);
    pyc_rt::object_model::object_new(d_cls)
}

fn current_sys_path() -> Vec<String> {
    if let Some(p_val) = get_sys_attr_if_loaded("path") {
        return collect_seq(p_val).into_iter().map(fmt::py_str).collect();
    }
    with_rt(|rt| rt.sys_path.clone())
}

// =========================================================================
// Shared Zip Entry Cache (invalidated by `importlib.invalidate_caches()`)
// =========================================================================

type ZipEntryMap = Arc<HashMap<String, Vec<u8>>>;
type ZipCacheMap = HashMap<PathBuf, ZipEntryMap>;

static ZIP_CACHE: OnceLock<Mutex<ZipCacheMap>> = OnceLock::new();

fn zip_cache() -> &'static Mutex<ZipCacheMap> {
    ZIP_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn load_zip_cached(zip_path: &Path) -> Result<ZipEntryMap, String> {
    if let Ok(g) = zip_cache().lock()
        && let Some(cached) = g.get(zip_path)
    {
        return Ok(Arc::clone(cached));
    }
    let map = Arc::new(read_zip_file_map(zip_path)?);
    if let Ok(mut g) = zip_cache().lock() {
        g.insert(zip_path.to_path_buf(), Arc::clone(&map));
    }
    Ok(map)
}

/// Splits a path like `/tmp/pkg.zip/sub/dir` into `(PathBuf("/tmp/pkg.zip"), "sub/dir/")` if an
/// ancestor path component is an existing `.zip`/`.whl`/`.egg` archive file.
fn split_zip_archive_path(raw: &str) -> Option<(PathBuf, String)> {
    let p = Path::new(raw);
    if p.is_file() {
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        if matches!(ext.as_deref(), Some("zip" | "whl" | "egg")) {
            return Some((p.to_path_buf(), String::new()));
        }
        return None;
    }
    // Walk up ancestors to see if `raw` points inside a zip archive.
    let mut cur = p;
    let mut tail_parts: Vec<String> = Vec::new();
    while let Some(parent) = cur.parent() {
        if let Some(fname) = cur.file_name() {
            tail_parts.push(fname.to_string_lossy().into_owned());
        }
        if parent.is_file() {
            let ext = parent
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase);
            if matches!(ext.as_deref(), Some("zip" | "whl" | "egg")) {
                tail_parts.reverse();
                let mut prefix = tail_parts.join("/");
                if !prefix.is_empty() && !prefix.ends_with('/') {
                    prefix.push('/');
                }
                return Some((parent.to_path_buf(), prefix));
            }
        }
        cur = parent;
    }
    None
}

// =========================================================================
// `types` Module
// =========================================================================

pub(crate) fn build_types_module() -> PyVal {
    let module_type = make_fn("ModuleType", |args, kw| {
        let name = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .map_or_else(String::new, fmt::py_str);
        let doc = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "doc"))
            .unwrap_or(PyVal::NONE);
        with_rt_mut(|rt| {
            let n_str = rt.make_str(name.clone());
            let attrs = vec![
                ("__name__".to_owned(), n_str),
                ("__doc__".to_owned(), doc),
                ("__package__".to_owned(), PyVal::NONE),
                ("__loader__".to_owned(), PyVal::NONE),
                ("__spec__".to_owned(), PyVal::NONE),
            ];
            rt.alloc(PyObject::Module {
                name,
                attrs: pyc_rt::OrderedAttrMap::from_vec(attrs),
            })
        })
    });

    let simple_ns = make_fn("SimpleNamespace", |_args, kw| {
        let store: Arc<Mutex<Vec<(String, KeepVal)>>> = Arc::new(Mutex::new(
            kw.iter()
                .map(|(k, v)| (k.clone(), KeepVal::new(*v)))
                .collect(),
        ));
        let s1 = Arc::clone(&store);
        let getattr = make_fn("__getattr__", move |args, _| {
            let k = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            if k == "__dict__" {
                let pairs = s1
                    .lock()
                    .ok()
                    .map(|g| {
                        g.iter()
                            .map(|(ak, av)| (py_str_val(ak.clone()), av.val()))
                            .collect()
                    })
                    .unwrap_or_default();
                return py_dict_val(pairs);
            }
            s1.lock()
                .ok()
                .and_then(|g| g.iter().find(|(ak, _)| ak == &k).map(|(_, av)| av.val()))
                .unwrap_or_else(|| {
                    raise_exc(
                        "AttributeError",
                        format!("'types.SimpleNamespace' object has no attribute '{k}'"),
                    )
                })
        });
        let s2 = Arc::clone(&store);
        let setattr = make_fn("__setattr__", move |args, _| {
            if args.len() >= 2 {
                let k = fmt::py_str(args[0]);
                let v = KeepVal::new(args[1]);
                if let Ok(mut g) = s2.lock() {
                    if let Some((_, ev)) = g.iter_mut().find(|(ak, _)| ak == &k) {
                        *ev = v;
                    } else {
                        g.push((k, v));
                    }
                }
            }
            PyVal::NONE
        });
        let s3 = Arc::clone(&store);
        let delattr = make_fn("__delattr__", move |args, _| {
            let k = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            if let Ok(mut g) = s3.lock()
                && let Some(idx) = g.iter().position(|(ak, _)| ak == &k)
            {
                g.remove(idx);
                return PyVal::NONE;
            }
            raise_exc(
                "AttributeError",
                format!("'types.SimpleNamespace' object has no attribute '{k}'"),
            )
        });
        let s4 = Arc::clone(&store);
        let repr_fn = make_fn("__repr__", move |_, _| {
            let items: Vec<String> = s4
                .lock()
                .ok()
                .map(|g| {
                    g.iter()
                        .map(|(k, v)| format!("{k}={}", fmt::py_repr(v.val())))
                        .collect()
                })
                .unwrap_or_default();
            py_str_val(format!("namespace({})", items.join(", ")))
        });
        let s5 = Arc::clone(&store);
        let eq_fn = make_fn("__eq__", move |args, _| {
            let Some(&other) = args.first() else {
                return PyVal::FALSE;
            };
            let Some(ost) = extract_payload::<Arc<Mutex<Vec<(String, KeepVal)>>>>(other) else {
                return PyVal::FALSE;
            };
            let a = s5.lock().ok().map(|g| g.clone()).unwrap_or_default();
            let b = ost.lock().ok().map(|g| g.clone()).unwrap_or_default();
            if a.len() != b.len() {
                return PyVal::FALSE;
            }
            for (k, v) in &a {
                match b.iter().find(|(bk, _)| bk == k) {
                    Some((_, bv)) if ops::py_eq(v.val(), bv.val()) => {}
                    _ => return PyVal::FALSE,
                }
            }
            PyVal::TRUE
        });
        make_native_obj_with(
            "SimpleNamespace",
            vec![
                ("__getattr__".to_owned(), getattr),
                ("__setattr__".to_owned(), setattr),
                ("__delattr__".to_owned(), delattr),
                ("__repr__".to_owned(), repr_fn),
                ("__eq__".to_owned(), eq_fn),
            ],
            store,
        )
    });

    let mapping_proxy = make_fn("MappingProxyType", |args, _| {
        let Some(&m) = args.first() else {
            return raise_exc("TypeError", "MappingProxyType() requires a mapping");
        };
        let mk = KeepVal::new(m);
        let m1 = mk.clone();
        let getitem = make_fn("__getitem__", move |cargs, _| {
            let k = cargs.first().copied().unwrap_or(PyVal::NONE);
            ops::py_getitem(m1.val(), k)
        });
        let setitem = make_fn("__setitem__", |_, _| {
            raise_exc(
                "TypeError",
                "'mappingproxy' object does not support item assignment",
            )
        });
        let m2 = mk.clone();
        let contains = make_fn("__contains__", move |cargs, _| {
            let k = cargs.first().copied().unwrap_or(PyVal::NONE);
            PyVal::from_bool(ops::py_contains(k, m2.val()))
        });
        let m3 = mk.clone();
        let len_fn = make_fn("__len__", move |_, _| {
            py_int_val(ops::py_len(m3.val()).unwrap_or(0))
        });
        let m4 = mk.clone();
        let iter_fn = make_fn("__iter__", move |_, _| ops::py_get_iter(m4.val()));
        let m5 = mk.clone();
        let get_fn = make_fn("get", move |cargs, _| {
            let gm = ops::py_getattr(m5.val(), "get");
            if ops::has_exc() {
                return PyVal::NONE;
            }
            ops::call_value(gm, cargs, &[])
        });
        let m6 = mk.clone();
        let keys_fn = make_fn("keys", move |_, _| {
            let km = ops::py_getattr(m6.val(), "keys");
            ops::call_value(km, &[], &[])
        });
        let m7 = mk.clone();
        let items_fn = make_fn("items", move |_, _| {
            let im = ops::py_getattr(m7.val(), "items");
            ops::call_value(im, &[], &[])
        });
        let m8 = mk.clone();
        let values_fn = make_fn("values", move |_, _| {
            let vm = ops::py_getattr(m8.val(), "values");
            ops::call_value(vm, &[], &[])
        });
        let m9 = mk;
        let copy_fn = make_fn("copy", move |_, _| {
            let cm = ops::py_getattr(m9.val(), "copy");
            ops::call_value(cm, &[], &[])
        });
        make_native_obj(
            "mappingproxy",
            vec![
                ("__getitem__".to_owned(), getitem),
                ("__setitem__".to_owned(), setitem),
                ("__contains__".to_owned(), contains),
                ("__len__".to_owned(), len_fn),
                ("__iter__".to_owned(), iter_fn),
                ("get".to_owned(), get_fn),
                ("keys".to_owned(), keys_fn),
                ("items".to_owned(), items_fn),
                ("values".to_owned(), values_fn),
                ("copy".to_owned(), copy_fn),
            ],
        )
    });

    let generic_alias_ctor = make_fn("GenericAlias", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "GenericAlias requires (origin, args)");
        }
        pyc_rt::ops::make_generic_alias(args[0], args[1])
    });

    let none_type = with_rt(|rt| rt.type_of(PyVal::NONE));
    let fn_type = with_rt(|rt| rt.type_of(module_type));

    make_module(
        "types",
        vec![
            ("ModuleType".to_owned(), module_type),
            ("SimpleNamespace".to_owned(), simple_ns),
            ("MappingProxyType".to_owned(), mapping_proxy),
            ("GenericAlias".to_owned(), generic_alias_ctor),
            ("NoneType".to_owned(), none_type),
            ("FunctionType".to_owned(), fn_type),
            ("MethodType".to_owned(), fn_type),
        ],
    )
}

// =========================================================================
// `importlib.machinery` (`ModuleSpec`, `SourceFileLoader`, `NamespaceLoader`)
// =========================================================================

pub(crate) fn make_module_spec(
    name: String,
    loader: PyVal,
    origin: Option<String>,
    sub_locs: Option<Vec<String>>,
    is_package: bool,
) -> PyVal {
    let sub_val = match sub_locs {
        Some(dirs) => py_list_val(dirs.into_iter().map(py_str_val).collect()),
        None if is_package => py_list_val(Vec::new()),
        None => PyVal::NONE,
    };
    let parent = if !sub_val.is_none() {
        name.clone()
    } else {
        name.rsplit_once('.')
            .map_or_else(String::new, |(p, _)| p.to_owned())
    };
    let has_loc = origin.is_some();
    let origin_v = origin
        .as_ref()
        .map_or(PyVal::NONE, |o| py_str_val(o.clone()));
    let repr_s = format!(
        "ModuleSpec(name='{}', loader={}, origin={})",
        name,
        fmt::py_repr(loader),
        origin
            .as_ref()
            .map_or_else(|| "None".to_owned(), |o| format!("'{o}'"))
    );

    let store: Arc<Mutex<Vec<(String, KeepVal)>>> = Arc::new(Mutex::new(vec![
        ("name".to_owned(), KeepVal::new(py_str_val(name))),
        ("loader".to_owned(), KeepVal::new(loader)),
        ("origin".to_owned(), KeepVal::new(origin_v)),
        ("loader_state".to_owned(), KeepVal::new(PyVal::NONE)),
        (
            "submodule_search_locations".to_owned(),
            KeepVal::new(sub_val),
        ),
        ("parent".to_owned(), KeepVal::new(py_str_val(parent))),
        ("cached".to_owned(), KeepVal::new(PyVal::NONE)),
        (
            "has_location".to_owned(),
            KeepVal::new(PyVal::from_bool(has_loc)),
        ),
    ]));
    let s1 = Arc::clone(&store);
    let getattr = make_fn("__getattr__", move |args, _| {
        let k = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        s1.lock()
            .ok()
            .and_then(|g| g.iter().find(|(ak, _)| ak == &k).map(|(_, av)| av.val()))
            .unwrap_or_else(|| {
                raise_exc(
                    "AttributeError",
                    format!("'ModuleSpec' object has no attribute '{k}'"),
                )
            })
    });
    let s2 = Arc::clone(&store);
    let setattr = make_fn("__setattr__", move |args, _| {
        if args.len() >= 2 {
            let k = fmt::py_str(args[0]);
            let v = KeepVal::new(args[1]);
            if let Ok(mut g) = s2.lock() {
                if let Some((_, ev)) = g.iter_mut().find(|(ak, _)| ak == &k) {
                    *ev = v;
                } else {
                    g.push((k, v));
                }
            }
        }
        PyVal::NONE
    });
    make_native_obj_with(
        "ModuleSpec",
        vec![
            ("__getattr__".to_owned(), getattr),
            ("__setattr__".to_owned(), setattr),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
            ),
        ],
        store,
    )
}

fn make_source_file_loader(fullname: String, path: String) -> PyVal {
    let p_exec = path.clone();
    let p_src = path.clone();
    let exec_module = make_fn("exec_module", move |args, _| {
        let Some(&module) = args.first() else {
            return raise_exc("TypeError", "exec_module() requires a module");
        };
        let src = match std::fs::read_to_string(&p_exec) {
            Ok(s) => s,
            Err(e) => return raise_exc("ImportError", format!("cannot read '{p_exec}': {e}")),
        };
        let _ = call_eval_hook(&src, EvalMode::Exec, module, module);
        PyVal::NONE
    });
    let get_source = make_fn("get_source", move |_, _| {
        match std::fs::read_to_string(&p_src) {
            Ok(s) => py_str_val(s),
            Err(e) => raise_exc("ImportError", e.to_string()),
        }
    });
    let get_data = make_fn("get_data", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match std::fs::read(&p) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("OSError", e.to_string()),
        }
    });
    make_native_obj(
        "SourceFileLoader",
        vec![
            ("name".to_owned(), py_str_val(fullname)),
            ("path".to_owned(), py_str_val(path)),
            (
                "create_module".to_owned(),
                make_fn("create_module", |_, _| PyVal::NONE),
            ),
            ("exec_module".to_owned(), exec_module),
            ("get_source".to_owned(), get_source),
            ("get_data".to_owned(), get_data),
        ],
    )
}

fn make_namespace_loader(name: String, paths: Vec<String>) -> PyVal {
    let path_list = py_list_val(paths.into_iter().map(py_str_val).collect());
    make_native_obj(
        "NamespaceLoader",
        vec![
            ("name".to_owned(), py_str_val(name)),
            ("_path".to_owned(), path_list),
            (
                "create_module".to_owned(),
                make_fn("create_module", |_, _| PyVal::NONE),
            ),
            (
                "exec_module".to_owned(),
                make_fn("exec_module", |_, _| PyVal::NONE),
            ),
            (
                "is_package".to_owned(),
                make_fn("is_package", |_, _| PyVal::TRUE),
            ),
        ],
    )
}

// =========================================================================
// `zipimport` Module (`zipimporter`, `ZipImportError`)
// =========================================================================

struct ZipImporterState {
    archive: PathBuf,
    prefix: String,
    entries: Arc<HashMap<String, Vec<u8>>>,
}

impl ZipImporterState {
    fn lookup_module(&self, fullname: &str) -> Option<(String, bool)> {
        let leaf = fullname.rsplit('.').next().unwrap_or(fullname);
        let rel_full = fullname.replace('.', "/");
        // Try both `prefix + leaf` (when prefix already has parent package path) and `prefix + rel_full`.
        let candidates = [
            (format!("{}{leaf}/__init__.py", self.prefix), true),
            (format!("{}{leaf}.py", self.prefix), false),
            (format!("{}{rel_full}/__init__.py", self.prefix), true),
            (format!("{}{rel_full}.py", self.prefix), false),
        ];
        for (key, is_pkg) in candidates {
            if self.entries.contains_key(&key) {
                return Some((key, is_pkg));
            }
        }
        None
    }
}

fn make_zipimporter_obj(
    archive: PathBuf,
    prefix: String,
    entries: Arc<HashMap<String, Vec<u8>>>,
) -> PyVal {
    let st = Arc::new(ZipImporterState {
        archive: archive.clone(),
        prefix: prefix.clone(),
        entries,
    });
    let self_holder: Arc<Mutex<Option<KeepVal>>> = Arc::new(Mutex::new(None));

    let s1 = Arc::clone(&st);
    let sh1 = Arc::clone(&self_holder);
    let find_spec = make_fn("find_spec", move |args, _| {
        let fullname = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let Some((entry_key, is_pkg)) = s1.lookup_module(&fullname) else {
            return PyVal::NONE;
        };
        let origin = format!("{}/{entry_key}", s1.archive.display());
        let sub_locs = if is_pkg {
            let pkg_dir = entry_key.trim_end_matches("/__init__.py");
            Some(vec![format!("{}/{pkg_dir}", s1.archive.display())])
        } else {
            None
        };
        let loader = sh1
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(KeepVal::val))
            .unwrap_or(PyVal::NONE);
        make_module_spec(fullname, loader, Some(origin), sub_locs, is_pkg)
    });

    let s2 = Arc::clone(&st);
    let exec_module = make_fn("exec_module", move |args, _| {
        let Some(&module) = args.first() else {
            return raise_exc("TypeError", "exec_module() requires a module");
        };
        let name_v = ops::py_getattr(module, "__name__");
        let fullname = fmt::py_str(name_v);
        let Some((entry_key, _)) = s2.lookup_module(&fullname) else {
            return raise_exc("ZipImportError", format!("can't find module '{fullname}'"));
        };
        let Some(raw) = s2.entries.get(&entry_key) else {
            return raise_exc("ZipImportError", format!("can't read '{entry_key}'"));
        };
        let src = String::from_utf8_lossy(raw).into_owned();
        let _ = call_eval_hook(&src, EvalMode::Exec, module, module);
        PyVal::NONE
    });

    let s3 = Arc::clone(&st);
    let get_source = make_fn("get_source", move |args, _| {
        let fullname = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let Some((entry_key, _)) = s3.lookup_module(&fullname) else {
            return raise_exc("ZipImportError", format!("can't find module '{fullname}'"));
        };
        match s3.entries.get(&entry_key) {
            Some(raw) => py_str_val(String::from_utf8_lossy(raw).into_owned()),
            None => PyVal::NONE,
        }
    });

    let s4 = Arc::clone(&st);
    let get_data = make_fn("get_data", move |args, _| {
        let pathname = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let arch_str = s4.archive.to_string_lossy();
        let rel = pathname
            .strip_prefix(arch_str.as_ref())
            .unwrap_or(&pathname)
            .trim_start_matches('/');
        match s4.entries.get(rel) {
            Some(raw) => py_bytes_val(raw.clone()),
            None => raise_exc("OSError", format!("cannot find '{pathname}' in archive")),
        }
    });

    let s5 = Arc::clone(&st);
    let is_pkg_fn = make_fn("is_package", move |args, _| {
        let fullname = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match s5.lookup_module(&fullname) {
            Some((_, is_pkg)) => PyVal::from_bool(is_pkg),
            None => raise_exc("ZipImportError", format!("can't find module '{fullname}'")),
        }
    });

    let sh2 = Arc::clone(&self_holder);
    let load_module = make_fn("load_module", move |args, _| {
        let fullname = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let loader = sh2
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(KeepVal::val))
            .unwrap_or(PyVal::NONE);
        let fs = ops::py_getattr(loader, "find_spec");
        let spec = ops::call_value(fs, &[py_str_val(&fullname)], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if spec.is_none() {
            return raise_exc("ZipImportError", format!("can't find module '{fullname}'"));
        }
        load_module_from_spec(spec)
    });

    let repr_s = format!("<zipimporter object \"{}/{prefix}\">", archive.display());
    let obj = make_native_obj_with(
        "zipimporter",
        vec![
            (
                "archive".to_owned(),
                py_str_val(archive.to_string_lossy().into_owned()),
            ),
            ("prefix".to_owned(), py_str_val(prefix)),
            ("find_spec".to_owned(), find_spec),
            (
                "create_module".to_owned(),
                make_fn("create_module", |_, _| PyVal::NONE),
            ),
            ("exec_module".to_owned(), exec_module),
            ("load_module".to_owned(), load_module),
            ("get_source".to_owned(), get_source),
            ("get_data".to_owned(), get_data),
            ("is_package".to_owned(), is_pkg_fn),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
            ),
        ],
        st,
    );
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(KeepVal::new(obj));
    }
    obj
}

pub(crate) fn build_zipimport_module() -> PyVal {
    let zip_err = ensure_exc_subclass("ZipImportError", "ImportError");
    let ctor = make_fn("zipimporter", |args, _| {
        let raw = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let Some((archive, prefix)) = split_zip_archive_path(&raw) else {
            return raise_exc("ZipImportError", format!("not a Zip file: '{raw}'"));
        };
        match load_zip_cached(&archive) {
            Ok(entries) => make_zipimporter_obj(archive, prefix, entries),
            Err(e) => raise_exc("ZipImportError", e),
        }
    });
    make_module(
        "zipimport",
        vec![
            ("ZipImportError".to_owned(), zip_err),
            ("zipimporter".to_owned(), ctor),
        ],
    )
}

// =========================================================================
// PEP 451/420 Path-Hooks, `zipimport`, Multi-Dir & Namespace Package Resolver
// =========================================================================
