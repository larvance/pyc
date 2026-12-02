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

fn find_spec_in_search_paths(fullname: &str, search_paths: &[String]) -> Option<PyVal> {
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

fn resolve_dotted_name(name: &str, package: Option<&str>) -> Result<String, String> {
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

#[derive(Clone)]
enum TraversableBacking {
    Fs(PathBuf),
    Zip {
        archive: PathBuf,
        inner: String, // e.g. "pkg/data" (no leading slash)
        entries: Arc<HashMap<String, Vec<u8>>>,
    },
    Bundle {
        prefix: String, // e.g. "pkg/data"
    },
}

impl TraversableBacking {
    fn name(&self) -> String {
        match self {
            Self::Fs(p) => p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            Self::Zip { inner, .. } => inner
                .trim_end_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or("")
                .to_owned(),
            Self::Bundle { prefix } => prefix
                .trim_end_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or("")
                .to_owned(),
        }
    }

    fn join(&self, segment: &str) -> Self {
        let seg = segment.trim_start_matches('/');
        match self {
            Self::Fs(p) => Self::Fs(p.join(seg)),
            Self::Zip {
                archive,
                inner,
                entries,
            } => {
                let next = if inner.is_empty() {
                    seg.to_owned()
                } else {
                    format!("{}/{seg}", inner.trim_end_matches('/'))
                };
                Self::Zip {
                    archive: archive.clone(),
                    inner: next,
                    entries: Arc::clone(entries),
                }
            }
            Self::Bundle { prefix } => {
                let next = if prefix.is_empty() {
                    seg.to_owned()
                } else {
                    format!("{}/{seg}", prefix.trim_end_matches('/'))
                };
                Self::Bundle { prefix: next }
            }
        }
    }

    fn is_file(&self) -> bool {
        match self {
            Self::Fs(p) => p.is_file(),
            Self::Zip { inner, entries, .. } => entries.contains_key(inner.trim_end_matches('/')),
            Self::Bundle { prefix } => with_rt(|rt| {
                let k = prefix.trim_end_matches('/');
                rt.bundled_assets.contains_key(k)
            }),
        }
    }

    fn is_dir(&self) -> bool {
        match self {
            Self::Fs(p) => p.is_dir(),
            Self::Zip { inner, entries, .. } => {
                let dir_pfx = if inner.is_empty() {
                    String::new()
                } else {
                    format!("{}/", inner.trim_end_matches('/'))
                };
                entries.keys().any(|k| k.starts_with(&dir_pfx))
            }
            Self::Bundle { prefix } => with_rt(|rt| {
                let dir_pfx = if prefix.is_empty() {
                    String::new()
                } else {
                    format!("{}/", prefix.trim_end_matches('/'))
                };
                rt.bundled_assets.keys().any(|k| k.starts_with(&dir_pfx))
            }),
        }
    }

    fn read_bytes(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::Fs(p) => std::fs::read(p).map_err(|e| e.to_string()),
            Self::Zip { inner, entries, .. } => entries
                .get(inner.trim_end_matches('/'))
                .cloned()
                .ok_or_else(|| format!("resource not found in zip: '{inner}'")),
            Self::Bundle { prefix } => with_rt(|rt| {
                let k = prefix.trim_end_matches('/');
                rt.bundled_assets
                    .get(k)
                    .cloned()
                    .or_else(|| {
                        let base = k.rsplit('/').next().unwrap_or(k);
                        rt.bundled_assets.get(base).cloned()
                    })
                    .ok_or_else(|| format!("bundled resource not found: '{k}'"))
            }),
        }
    }

    fn iterdir(&self) -> Vec<Self> {
        match self {
            Self::Fs(p) => {
                let mut out = Vec::new();
                if let Ok(rd) = std::fs::read_dir(p) {
                    let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                    paths.sort();
                    for cp in paths {
                        out.push(Self::Fs(cp));
                    }
                }
                out
            }
            Self::Zip {
                archive,
                inner,
                entries,
            } => {
                let dir_pfx = if inner.is_empty() {
                    String::new()
                } else {
                    format!("{}/", inner.trim_end_matches('/'))
                };
                let mut seen: Vec<String> = Vec::new();
                for k in entries.keys() {
                    if let Some(rest) = k.strip_prefix(&dir_pfx)
                        && !rest.is_empty()
                    {
                        let child = rest.split('/').next().unwrap_or("").to_owned();
                        if !child.is_empty() && !seen.contains(&child) {
                            seen.push(child);
                        }
                    }
                }
                seen.sort();
                seen.into_iter()
                    .map(|c| Self::Zip {
                        archive: archive.clone(),
                        inner: format!("{dir_pfx}{c}"),
                        entries: Arc::clone(entries),
                    })
                    .collect()
            }
            Self::Bundle { prefix } => {
                let dir_pfx = if prefix.is_empty() {
                    String::new()
                } else {
                    format!("{}/", prefix.trim_end_matches('/'))
                };
                let mut seen: Vec<String> = with_rt(|rt| {
                    let mut v = Vec::new();
                    for k in rt.bundled_assets.keys() {
                        if let Some(rest) = k.strip_prefix(&dir_pfx)
                            && !rest.is_empty()
                        {
                            let child = rest.split('/').next().unwrap_or("").to_owned();
                            if !child.is_empty() && !v.contains(&child) {
                                v.push(child);
                            }
                        }
                    }
                    v
                });
                seen.sort();
                seen.into_iter()
                    .map(|c| Self::Bundle {
                        prefix: format!("{dir_pfx}{c}"),
                    })
                    .collect()
            }
        }
    }

    fn display_str(&self) -> String {
        match self {
            Self::Fs(p) => p.to_string_lossy().into_owned(),
            Self::Zip { archive, inner, .. } => format!("{}/{inner}", archive.display()),
            Self::Bundle { prefix } => format!("pyc_bundle://{prefix}"),
        }
    }
}

fn make_traversable_obj(backing: TraversableBacking) -> PyVal {
    let b_name = backing.name();
    let b_disp = backing.display_str();
    let b1 = backing.clone();
    let joinpath = make_fn("joinpath", move |args, _| {
        let mut cur = b1.clone();
        for &a in args {
            cur = cur.join(&fmt::py_str(a));
        }
        make_traversable_obj(cur)
    });
    let b2 = backing.clone();
    let truediv = make_fn("__truediv__", move |args, _| {
        let seg = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        make_traversable_obj(b2.join(&seg))
    });
    let b3 = backing.clone();
    let is_file = make_fn("is_file", move |_, _| PyVal::from_bool(b3.is_file()));
    let b4 = backing.clone();
    let is_dir = make_fn("is_dir", move |_, _| PyVal::from_bool(b4.is_dir()));
    let b5 = backing.clone();
    let read_bytes = make_fn("read_bytes", move |_, _| match b5.read_bytes() {
        Ok(bs) => py_bytes_val(bs),
        Err(e) => raise_exc("FileNotFoundError", e),
    });
    let b6 = backing.clone();
    let read_text = make_fn("read_text", move |_, _| match b6.read_bytes() {
        Ok(bs) => py_str_val(String::from_utf8_lossy(&bs).into_owned()),
        Err(e) => raise_exc("FileNotFoundError", e),
    });
    let b7 = backing.clone();
    let iterdir = make_fn("iterdir", move |_, _| {
        let kids: Vec<PyVal> = b7.iterdir().into_iter().map(make_traversable_obj).collect();
        ops::py_get_iter(py_list_val(kids))
    });
    let b8 = backing.clone();
    let open_fn = make_fn("open", move |args, kw| {
        let mode = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .map_or_else(|| "r".to_owned(), fmt::py_str);
        let bytes = match b8.read_bytes() {
            Ok(bs) => bs,
            Err(e) => return raise_exc("FileNotFoundError", e),
        };
        let io_mod = import_module_full("io");
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if mode.contains('b') {
            let bio = ops::py_getattr(io_mod, "BytesIO");
            ops::call_value(bio, &[py_bytes_val(bytes)], &[])
        } else {
            let sio = ops::py_getattr(io_mod, "StringIO");
            ops::call_value(
                sio,
                &[py_str_val(String::from_utf8_lossy(&bytes).into_owned())],
                &[],
            )
        }
    });
    let disp_c = b_disp.clone();
    let disp_fs = b_disp.clone();
    make_native_obj_with(
        "Traversable",
        vec![
            ("name".to_owned(), py_str_val(b_name)),
            ("joinpath".to_owned(), joinpath),
            ("__truediv__".to_owned(), truediv),
            ("is_file".to_owned(), is_file),
            ("is_dir".to_owned(), is_dir),
            ("read_bytes".to_owned(), read_bytes),
            ("read_text".to_owned(), read_text),
            ("iterdir".to_owned(), iterdir),
            ("open".to_owned(), open_fn),
            (
                "__str__".to_owned(),
                make_fn("__str__", move |_, _| py_str_val(disp_c.clone())),
            ),
            (
                "__fspath__".to_owned(),
                make_fn("__fspath__", move |_, _| py_str_val(disp_fs.clone())),
            ),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| {
                    py_str_val(format!("Traversable('{b_disp}')"))
                }),
            ),
        ],
        backing,
    )
}

fn resolve_package_traversable(anchor: PyVal) -> Result<TraversableBacking, String> {
    let mod_val = if let Some(s) = as_str_exact(anchor) {
        // Check bundled assets prefix first if module not importable on disk.
        let m = import_module_full(&s);
        if ops::has_exc() {
            ops::clear_exc();
            let bundle_pfx = s.replace('.', "/");
            let has_bundled = with_rt(|rt| {
                rt.bundled_assets
                    .keys()
                    .any(|k| k == &bundle_pfx || k.starts_with(&format!("{bundle_pfx}/")))
            });
            if has_bundled {
                return Ok(TraversableBacking::Bundle { prefix: bundle_pfx });
            }
            return Err(format!("No module named '{s}'"));
        }
        m
    } else {
        anchor
    };

    let mod_name = {
        let nv = ops::py_getattr(mod_val, "__name__");
        if ops::has_exc() {
            ops::clear_exc();
            String::new()
        } else {
            fmt::py_str(nv)
        }
    };

    // 1. Check `__path__` (packages on filesystem or inside `.zip`).
    let path_v = ops::py_getattr(mod_val, "__path__");
    if !ops::has_exc() && !path_v.is_none() {
        let entries: Vec<String> = collect_seq(path_v).into_iter().map(fmt::py_str).collect();
        for e in &entries {
            if let Some((archive, prefix)) = split_zip_archive_path(e)
                && let Ok(zmap) = load_zip_cached(&archive)
            {
                return Ok(TraversableBacking::Zip {
                    archive,
                    inner: prefix.trim_end_matches('/').to_owned(),
                    entries: zmap,
                });
            }
            let p = PathBuf::from(e);
            if p.is_dir() {
                return Ok(TraversableBacking::Fs(p));
            }
        }
    } else if ops::has_exc() {
        ops::clear_exc();
    }

    // 2. Check `__file__` parent directory (or zip).
    let file_v = ops::py_getattr(mod_val, "__file__");
    if !ops::has_exc() && !file_v.is_none() {
        let fstr = fmt::py_str(file_v);
        if let Some((archive, prefix)) = split_zip_archive_path(&fstr)
            && let Ok(zmap) = load_zip_cached(&archive)
        {
            let dir = prefix
                .trim_end_matches('/')
                .rsplit_once('/')
                .map_or_else(String::new, |(d, _)| d.to_owned());
            return Ok(TraversableBacking::Zip {
                archive,
                inner: dir,
                entries: zmap,
            });
        }
        if let Some(parent) = Path::new(&fstr).parent()
            && parent.is_dir()
        {
            return Ok(TraversableBacking::Fs(parent.to_path_buf()));
        }
    } else if ops::has_exc() {
        ops::clear_exc();
    }

    // 3. Fallback: embedded `pyc_bundle` assets (`rt.bundled_assets`)!
    let bundle_pfx = mod_name.replace('.', "/");
    let has_bundle = with_rt(|rt| !rt.bundled_assets.is_empty());
    if has_bundle {
        let matched = with_rt(|rt| {
            rt.bundled_assets
                .keys()
                .any(|k| k.starts_with(&format!("{bundle_pfx}/")))
        });
        return Ok(TraversableBacking::Bundle {
            prefix: if matched { bundle_pfx } else { String::new() },
        });
    }

    Err(format!("cannot locate resources for '{mod_name}'"))
}

pub(crate) fn build_importlib_resources_module() -> PyVal {
    let files_fn = make_fn("files", |args, _| {
        let anchor = args.first().copied().unwrap_or(PyVal::NONE);
        match resolve_package_traversable(anchor) {
            Ok(backing) => make_traversable_obj(backing),
            Err(e) => raise_exc("ModuleNotFoundError", e),
        }
    });

    let read_bytes_fn = make_fn("read_bytes", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "read_bytes() requires (package, resource)");
        }
        let res_name = fmt::py_str(args[1]);
        match resolve_package_traversable(args[0]) {
            Ok(b) => match b.join(&res_name).read_bytes() {
                Ok(bs) => py_bytes_val(bs),
                Err(e) => raise_exc("FileNotFoundError", e),
            },
            Err(e) => raise_exc("ModuleNotFoundError", e),
        }
    });

    let read_text_fn = make_fn("read_text", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "read_text() requires (package, resource)");
        }
        let res_name = fmt::py_str(args[1]);
        match resolve_package_traversable(args[0]) {
            Ok(b) => match b.join(&res_name).read_bytes() {
                Ok(bs) => py_str_val(String::from_utf8_lossy(&bs).into_owned()),
                Err(e) => raise_exc("FileNotFoundError", e),
            },
            Err(e) => raise_exc("ModuleNotFoundError", e),
        }
    });

    let as_file_fn = make_fn("as_file", |args, _| {
        let Some(&trav) = args.first() else {
            return raise_exc("TypeError", "as_file() requires a Traversable");
        };
        let backing = extract_payload::<TraversableBacking>(trav).map(|b| (*b).clone());
        let tmp_created: Arc<Mutex<Option<PathBuf>>> = Arc::new(Mutex::new(None));
        let tc1 = Arc::clone(&tmp_created);
        let b_enter = backing.clone();
        let enter_fn = make_fn("__enter__", move |_, _| {
            let Some(ref b) = b_enter else {
                return raise_exc("TypeError", "expected Traversable");
            };
            let real_path = match b {
                TraversableBacking::Fs(p) => p.clone(),
                TraversableBacking::Zip { .. } | TraversableBacking::Bundle { .. } => {
                    let bytes = match b.read_bytes() {
                        Ok(bs) => bs,
                        Err(e) => return raise_exc("FileNotFoundError", e),
                    };
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_nanos());
                    let fname = b.name();
                    let tp = std::env::temp_dir().join(format!(
                        "pyc_res_{ts}_{}",
                        if fname.is_empty() { "resource" } else { &fname }
                    ));
                    if let Err(e) = std::fs::write(&tp, &bytes) {
                        return raise_exc("OSError", e.to_string());
                    }
                    if let Ok(mut g) = tc1.lock() {
                        *g = Some(tp.clone());
                    }
                    tp
                }
            };
            let pathlib = import_module_full("pathlib");
            if !ops::has_exc() {
                let path_cls = ops::py_getattr(pathlib, "Path");
                if !ops::has_exc() {
                    return ops::call_value(
                        path_cls,
                        &[py_str_val(real_path.to_string_lossy().into_owned())],
                        &[],
                    );
                }
                ops::clear_exc();
            } else {
                ops::clear_exc();
            }
            py_str_val(real_path.to_string_lossy().into_owned())
        });
        let tc2 = Arc::clone(&tmp_created);
        let exit_fn = make_fn("__exit__", move |_, _| {
            if let Ok(mut g) = tc2.lock()
                && let Some(tp) = g.take()
            {
                let _ = std::fs::remove_file(tp);
            }
            PyVal::FALSE
        });
        make_native_obj(
            "_AsFileContext",
            vec![
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        )
    });

    make_module(
        "importlib.resources",
        vec![
            ("files".to_owned(), files_fn),
            ("read_bytes".to_owned(), read_bytes_fn),
            ("read_text".to_owned(), read_text_fn),
            ("as_file".to_owned(), as_file_fn),
        ],
    )
}

// =========================================================================
// `importlib.metadata` (PEP 503 + `.dist-info` / `.egg-info` + EntryPoints)
// =========================================================================

fn normalize_dist_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_dash = false;
    for ch in name.chars() {
        if matches!(ch, '-' | '_' | '.') {
            if !prev_dash {
                out.push('-');
                prev_dash = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        }
    }
    out
}

#[derive(Clone)]
struct DistRecord {
    name: String,
    norm_name: String,
    version: String,
    metadata: Vec<(String, String)>,
    entry_points: Vec<(String, String, String)>, // (name, value, group)
    record_files: Vec<String>,
    top_level: Vec<String>,
}

fn parse_rfc822_headers(raw: &str) -> Vec<(String, String)> {
    let norm = raw.replace("\r\n", "\n");
    let hdr_section = norm.split_once("\n\n").map_or(norm.as_str(), |(h, _)| h);
    let mut out: Vec<(String, String)> = Vec::new();
    for line in hdr_section.lines() {
        if (line.starts_with(' ') || line.starts_with('\t')) && !out.is_empty() {
            if let Some(last) = out.last_mut() {
                last.1.push('\n');
                last.1.push_str(line.trim());
            }
        } else if let Some((k, v)) = line.split_once(':') {
            out.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }
    out
}

fn parse_entry_points_ini(raw: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut group = String::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with(';') {
            continue;
        }
        if t.starts_with('[') && t.ends_with(']') {
            group = t[1..t.len() - 1].trim().to_owned();
        } else if let Some((k, v)) = t.split_once('=') {
            out.push((k.trim().to_owned(), v.trim().to_owned(), group.clone()));
        }
    }
    out
}

fn scan_dist_info_dir(dir: &Path) -> Option<DistRecord> {
    let meta_path = if dir.join("METADATA").is_file() {
        dir.join("METADATA")
    } else if dir.join("PKG-INFO").is_file() {
        dir.join("PKG-INFO")
    } else {
        return None;
    };
    let meta_raw = std::fs::read_to_string(&meta_path).ok()?;
    let metadata = parse_rfc822_headers(&meta_raw);
    let name = metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("name"))
        .map(|(_, v)| v.clone())
        .or_else(|| {
            dir.file_name()
                .and_then(|f| f.to_str())
                .and_then(|s| s.split('-').next())
                .map(str::to_owned)
        })?;
    let version = metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("version"))
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    let entry_points = std::fs::read_to_string(dir.join("entry_points.txt"))
        .map(|s| parse_entry_points_ini(&s))
        .unwrap_or_default();
    let record_files = std::fs::read_to_string(dir.join("RECORD"))
        .map(|s| {
            s.lines()
                .filter_map(|l| l.split(',').next().map(str::trim))
                .filter(|f| !f.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let top_level = std::fs::read_to_string(dir.join("top_level.txt"))
        .map(|s| {
            s.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    Some(DistRecord {
        norm_name: normalize_dist_name(&name),
        name,
        version,
        metadata,
        entry_points,
        record_files,
        top_level,
    })
}

fn discover_distributions() -> Vec<DistRecord> {
    let mut dists = Vec::new();
    let mut seen_norm = Vec::new();
    for raw in current_sys_path() {
        let p = if raw.is_empty() {
            PathBuf::from(".")
        } else {
            PathBuf::from(&raw)
        };
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(&p) {
                let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                entries.sort();
                for sub in entries {
                    if let Some(fname) = sub.file_name().and_then(|f| f.to_str())
                        && (fname.ends_with(".dist-info") || fname.ends_with(".egg-info"))
                        && sub.is_dir()
                        && let Some(rec) = scan_dist_info_dir(&sub)
                        && !seen_norm.contains(&rec.norm_name)
                    {
                        seen_norm.push(rec.norm_name.clone());
                        dists.push(rec);
                    }
                }
            }
        } else if let Some((archive, _)) = split_zip_archive_path(&raw)
            && let Ok(zmap) = load_zip_cached(&archive)
        {
            // Support wheels/zips on sys.path containing `*.dist-info/METADATA`!
            let mut dist_prefixes: Vec<String> = zmap
                .keys()
                .filter_map(|k| {
                    let (dir, file) = k.rsplit_once('/')?;
                    if (dir.ends_with(".dist-info") || dir.ends_with(".egg-info"))
                        && (file == "METADATA" || file == "PKG-INFO")
                    {
                        Some(dir.to_owned())
                    } else {
                        None
                    }
                })
                .collect();
            dist_prefixes.sort();
            dist_prefixes.dedup();
            for dpfx in dist_prefixes {
                let meta_raw = zmap
                    .get(&format!("{dpfx}/METADATA"))
                    .or_else(|| zmap.get(&format!("{dpfx}/PKG-INFO")))
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                let metadata = parse_rfc822_headers(&meta_raw);
                let Some(name) = metadata
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("name"))
                    .map(|(_, v)| v.clone())
                else {
                    continue;
                };
                let norm_name = normalize_dist_name(&name);
                if seen_norm.contains(&norm_name) {
                    continue;
                }
                let version = metadata
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("version"))
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default();
                let entry_points = zmap
                    .get(&format!("{dpfx}/entry_points.txt"))
                    .map(|b| parse_entry_points_ini(&String::from_utf8_lossy(b)))
                    .unwrap_or_default();
                let record_files = zmap
                    .get(&format!("{dpfx}/RECORD"))
                    .map(|b| {
                        String::from_utf8_lossy(b)
                            .lines()
                            .filter_map(|l| l.split(',').next().map(str::trim))
                            .filter(|f| !f.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let top_level = zmap
                    .get(&format!("{dpfx}/top_level.txt"))
                    .map(|b| {
                        String::from_utf8_lossy(b)
                            .lines()
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                seen_norm.push(norm_name.clone());
                dists.push(DistRecord {
                    name,
                    norm_name,
                    version,
                    metadata,
                    entry_points,
                    record_files,
                    top_level,
                });
            }
        }
    }
    // Also discover `.dist-info` metadata embedded by `pyc bundle --venv` in `rt.bundled_assets`!
    let bundled: Vec<(String, Vec<u8>)> = with_rt(|rt| {
        rt.bundled_assets
            .iter()
            .filter(|(k, _)| k.contains(".dist-info/") || k.contains(".egg-info/"))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    });
    if !bundled.is_empty() {
        let bmap: std::collections::BTreeMap<String, Vec<u8>> = bundled.into_iter().collect();
        let mut dist_prefixes: Vec<String> = bmap
            .keys()
            .filter_map(|k| {
                let (dir, file) = k.rsplit_once('/')?;
                if (dir.ends_with(".dist-info") || dir.ends_with(".egg-info"))
                    && (file == "METADATA" || file == "PKG-INFO")
                {
                    Some(dir.to_owned())
                } else {
                    None
                }
            })
            .collect();
        dist_prefixes.sort();
        dist_prefixes.dedup();
        for dpfx in dist_prefixes {
            let meta_raw = bmap
                .get(&format!("{dpfx}/METADATA"))
                .or_else(|| bmap.get(&format!("{dpfx}/PKG-INFO")))
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default();
            let metadata = parse_rfc822_headers(&meta_raw);
            let Some(name) = metadata
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("name"))
                .map(|(_, v)| v.clone())
            else {
                continue;
            };
            let norm_name = normalize_dist_name(&name);
            if seen_norm.contains(&norm_name) {
                continue;
            }
            let version = metadata
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("version"))
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            let entry_points = bmap
                .get(&format!("{dpfx}/entry_points.txt"))
                .map(|b| parse_entry_points_ini(&String::from_utf8_lossy(b)))
                .unwrap_or_default();
            let record_files = bmap
                .get(&format!("{dpfx}/RECORD"))
                .map(|b| {
                    String::from_utf8_lossy(b)
                        .lines()
                        .filter_map(|l| l.split(',').next().map(str::trim))
                        .filter(|f| !f.is_empty())
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let top_level = bmap
                .get(&format!("{dpfx}/top_level.txt"))
                .map(|b| {
                    String::from_utf8_lossy(b)
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            seen_norm.push(norm_name.clone());
            dists.push(DistRecord {
                name,
                norm_name,
                version,
                metadata,
                entry_points,
                record_files,
                top_level,
            });
        }
    }
    dists
}

fn make_entry_point_obj(name: String, value: String, group: String) -> PyVal {
    let (module_name, attr_opt) = match value.split_once(':') {
        Some((m, a)) => (m.trim().to_owned(), Some(a.trim().to_owned())),
        None => (value.trim().to_owned(), None),
    };
    let m_load = module_name.clone();
    let a_load = attr_opt.clone();
    let load_fn = make_fn("load", move |_, _| {
        let mut obj = import_module_full(&m_load);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if let Some(ref attr_path) = a_load {
            for part in attr_path.split('.') {
                if part.is_empty() {
                    continue;
                }
                obj = ops::py_getattr(obj, part);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
        }
        obj
    });
    let repr_s = format!("EntryPoint(name='{name}', value='{value}', group='{group}')");
    let n_eq = name.clone();
    let v_eq = value.clone();
    let g_eq = group.clone();
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&o) = args.first() else {
            return PyVal::FALSE;
        };
        let on = ops::py_getattr(o, "name");
        let ov = ops::py_getattr(o, "value");
        let og = ops::py_getattr(o, "group");
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        PyVal::from_bool(
            fmt::py_str(on) == n_eq && fmt::py_str(ov) == v_eq && fmt::py_str(og) == g_eq,
        )
    });
    make_native_obj(
        "EntryPoint",
        vec![
            ("name".to_owned(), py_str_val(name)),
            ("value".to_owned(), py_str_val(value)),
            ("group".to_owned(), py_str_val(group)),
            ("module".to_owned(), py_str_val(module_name)),
            ("attr".to_owned(), attr_opt.map_or(PyVal::NONE, py_str_val)),
            ("load".to_owned(), load_fn),
            ("__eq__".to_owned(), eq_fn),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
            ),
        ],
    )
}

fn make_entry_points_collection(eps: Vec<(String, String, String)>) -> PyVal {
    let eps_arc = Arc::new(eps);
    let e1 = Arc::clone(&eps_arc);
    let select_fn = make_fn("select", move |_args, kw| {
        let want_group = kw_get(kw, "group").map(fmt::py_str);
        let want_name = kw_get(kw, "name").map(fmt::py_str);
        let want_value = kw_get(kw, "value").map(fmt::py_str);
        let filtered: Vec<(String, String, String)> = e1
            .iter()
            .filter(|(n, v, g)| {
                want_group.as_ref().is_none_or(|wg| wg == g)
                    && want_name.as_ref().is_none_or(|wn| wn == n)
                    && want_value.as_ref().is_none_or(|wv| wv == v)
            })
            .cloned()
            .collect();
        make_entry_points_collection(filtered)
    });
    let e2 = Arc::clone(&eps_arc);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let items: Vec<PyVal> = e2
            .iter()
            .map(|(n, v, g)| make_entry_point_obj(n.clone(), v.clone(), g.clone()))
            .collect();
        ops::py_get_iter(py_list_val(items))
    });
    let e3 = Arc::clone(&eps_arc);
    let len_fn = make_fn("__len__", move |_, _| py_int_val(e3.len() as i64));
    let e4 = Arc::clone(&eps_arc);
    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(&key) = args.first() else {
            return raise_exc("KeyError", "missing key");
        };
        if let Some(idx) = as_i64(key) {
            let r = if idx < 0 { e4.len() as i64 + idx } else { idx };
            if r >= 0 && (r as usize) < e4.len() {
                let (n, v, g) = &e4[r as usize];
                return make_entry_point_obj(n.clone(), v.clone(), g.clone());
            }
            return raise_exc("IndexError", "index out of range");
        }
        let kstr = fmt::py_str(key);
        if let Some((n, v, g)) = e4.iter().find(|(n, _, _)| n == &kstr) {
            return make_entry_point_obj(n.clone(), v.clone(), g.clone());
        }
        raise_exc("KeyError", format!("'{kstr}'"))
    });
    let mut groups: Vec<String> = eps_arc.iter().map(|(_, _, g)| g.clone()).collect();
    groups.sort();
    groups.dedup();
    let mut names: Vec<String> = eps_arc.iter().map(|(n, _, _)| n.clone()).collect();
    names.sort();
    names.dedup();
    make_native_obj(
        "EntryPoints",
        vec![
            ("select".to_owned(), select_fn),
            (
                "groups".to_owned(),
                py_tuple_val(groups.into_iter().map(py_str_val).collect()),
            ),
            (
                "names".to_owned(),
                py_tuple_val(names.into_iter().map(py_str_val).collect()),
            ),
            ("__iter__".to_owned(), iter_fn),
            ("__len__".to_owned(), len_fn),
            ("__getitem__".to_owned(), getitem_fn),
        ],
    )
}

fn make_package_metadata_obj(headers: Vec<(String, String)>) -> PyVal {
    let hdrs = Arc::new(headers);
    let h1 = Arc::clone(&hdrs);
    let getitem = make_fn("__getitem__", move |args, _| {
        let k = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        h1.iter()
            .find(|(ek, _)| ek.eq_ignore_ascii_case(&k))
            .map(|(_, v)| py_str_val(v.clone()))
            .unwrap_or_else(|| raise_exc("KeyError", format!("'{k}'")))
    });
    let h2 = Arc::clone(&hdrs);
    let get_fn = make_fn("get", move |args, _| {
        let k = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        h2.iter()
            .find(|(ek, _)| ek.eq_ignore_ascii_case(&k))
            .map_or(default, |(_, v)| py_str_val(v.clone()))
    });
    let h3 = Arc::clone(&hdrs);
    let get_all = make_fn("get_all", move |args, _| {
        let k = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        let vs: Vec<PyVal> = h3
            .iter()
            .filter(|(ek, _)| ek.eq_ignore_ascii_case(&k))
            .map(|(_, v)| py_str_val(v.clone()))
            .collect();
        if vs.is_empty() {
            default
        } else {
            py_list_val(vs)
        }
    });
    let h4 = Arc::clone(&hdrs);
    let contains = make_fn("__contains__", move |args, _| {
        let k = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        PyVal::from_bool(h4.iter().any(|(ek, _)| ek.eq_ignore_ascii_case(&k)))
    });
    let h5 = Arc::clone(&hdrs);
    let keys_fn = make_fn("keys", move |_, _| {
        py_list_val(h5.iter().map(|(k, _)| py_str_val(k.clone())).collect())
    });
    let h6 = Arc::clone(&hdrs);
    let items_fn = make_fn("items", move |_, _| {
        py_list_val(
            h6.iter()
                .map(|(k, v)| py_tuple_val(vec![py_str_val(k.clone()), py_str_val(v.clone())]))
                .collect(),
        )
    });
    let h7 = Arc::clone(&hdrs);
    let len_fn = make_fn("__len__", move |_, _| py_int_val(h7.len() as i64));
    make_native_obj(
        "PackageMetadata",
        vec![
            ("__getitem__".to_owned(), getitem),
            ("get".to_owned(), get_fn),
            ("get_all".to_owned(), get_all),
            ("__contains__".to_owned(), contains),
            ("keys".to_owned(), keys_fn),
            ("items".to_owned(), items_fn),
            ("__len__".to_owned(), len_fn),
        ],
    )
}

fn make_distribution_obj(rec: DistRecord) -> PyVal {
    let meta_obj = make_package_metadata_obj(rec.metadata.clone());
    let eps_obj = make_entry_points_collection(rec.entry_points.clone());
    let reqs: Vec<PyVal> = rec
        .metadata
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("requires-dist"))
        .map(|(_, v)| py_str_val(v.clone()))
        .collect();
    let reqs_val = if reqs.is_empty() {
        PyVal::NONE
    } else {
        py_list_val(reqs)
    };
    let files_val = if rec.record_files.is_empty() {
        PyVal::NONE
    } else {
        py_list_val(
            rec.record_files
                .iter()
                .map(|f| py_str_val(f.clone()))
                .collect(),
        )
    };
    make_native_obj(
        "PathDistribution",
        vec![
            ("name".to_owned(), py_str_val(rec.name)),
            ("version".to_owned(), py_str_val(rec.version)),
            ("metadata".to_owned(), meta_obj),
            ("entry_points".to_owned(), eps_obj),
            ("requires".to_owned(), reqs_val),
            ("files".to_owned(), files_val),
        ],
    )
}

fn find_dist_by_name(name: &str) -> Option<DistRecord> {
    let want = normalize_dist_name(name);
    discover_distributions()
        .into_iter()
        .find(|d| d.norm_name == want)
}

pub(crate) fn build_importlib_metadata_module() -> PyVal {
    let not_found = ensure_exc_subclass("PackageNotFoundError", "ModuleNotFoundError");

    let distribution_fn = make_fn("distribution", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match find_dist_by_name(&name) {
            Some(d) => make_distribution_obj(d),
            None => raise_exc(
                "PackageNotFoundError",
                format!("No package metadata was found for {name}"),
            ),
        }
    });

    let distributions_fn = make_fn("distributions", |_args, _| {
        let list: Vec<PyVal> = discover_distributions()
            .into_iter()
            .map(make_distribution_obj)
            .collect();
        ops::py_get_iter(py_list_val(list))
    });

    let version_fn = make_fn("version", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match find_dist_by_name(&name) {
            Some(d) => py_str_val(d.version),
            None => raise_exc(
                "PackageNotFoundError",
                format!("No package metadata was found for {name}"),
            ),
        }
    });

    let metadata_fn = make_fn("metadata", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match find_dist_by_name(&name) {
            Some(d) => make_package_metadata_obj(d.metadata),
            None => raise_exc(
                "PackageNotFoundError",
                format!("No package metadata was found for {name}"),
            ),
        }
    });

    let files_fn = make_fn("files", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match find_dist_by_name(&name) {
            Some(d) => {
                if d.record_files.is_empty() {
                    PyVal::NONE
                } else {
                    py_list_val(d.record_files.into_iter().map(py_str_val).collect())
                }
            }
            None => raise_exc(
                "PackageNotFoundError",
                format!("No package metadata was found for {name}"),
            ),
        }
    });

    let requires_fn = make_fn("requires", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match find_dist_by_name(&name) {
            Some(d) => {
                let reqs: Vec<PyVal> = d
                    .metadata
                    .iter()
                    .filter(|(k, _)| k.eq_ignore_ascii_case("requires-dist"))
                    .map(|(_, v)| py_str_val(v.clone()))
                    .collect();
                if reqs.is_empty() {
                    PyVal::NONE
                } else {
                    py_list_val(reqs)
                }
            }
            None => raise_exc(
                "PackageNotFoundError",
                format!("No package metadata was found for {name}"),
            ),
        }
    });

    let entry_points_fn = make_fn("entry_points", |_args, kw| {
        let mut all = Vec::new();
        for d in discover_distributions() {
            all.extend(d.entry_points);
        }
        let want_group = kw_get(kw, "group").map(fmt::py_str);
        let want_name = kw_get(kw, "name").map(fmt::py_str);
        let want_value = kw_get(kw, "value").map(fmt::py_str);
        let filtered: Vec<(String, String, String)> = all
            .into_iter()
            .filter(|(n, v, g)| {
                want_group.as_ref().is_none_or(|wg| wg == g)
                    && want_name.as_ref().is_none_or(|wn| wn == n)
                    && want_value.as_ref().is_none_or(|wv| wv == v)
            })
            .collect();
        make_entry_points_collection(filtered)
    });

    let packages_distributions_fn = make_fn("packages_distributions", |_, _| {
        let mut map: Vec<(String, Vec<String>)> = Vec::new();
        for d in discover_distributions() {
            for pkg in d.top_level {
                if let Some((_, list)) = map.iter_mut().find(|(k, _)| k == &pkg) {
                    if !list.contains(&d.name) {
                        list.push(d.name.clone());
                    }
                } else {
                    map.push((pkg, vec![d.name.clone()]));
                }
            }
        }
        py_dict_val(
            map.into_iter()
                .map(|(k, vs)| {
                    (
                        py_str_val(k),
                        py_list_val(vs.into_iter().map(py_str_val).collect()),
                    )
                })
                .collect(),
        )
    });

    let ep_ctor = make_fn("EntryPoint", |args, kw| {
        let name = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .map_or_else(String::new, fmt::py_str);
        let value = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "value"))
            .map_or_else(String::new, fmt::py_str);
        let group = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "group"))
            .map_or_else(String::new, fmt::py_str);
        make_entry_point_obj(name, value, group)
    });

    make_module(
        "importlib.metadata",
        vec![
            ("PackageNotFoundError".to_owned(), not_found),
            ("EntryPoint".to_owned(), ep_ctor),
            ("distribution".to_owned(), distribution_fn),
            ("distributions".to_owned(), distributions_fn),
            ("version".to_owned(), version_fn),
            ("metadata".to_owned(), metadata_fn),
            ("files".to_owned(), files_fn),
            ("requires".to_owned(), requires_fn),
            ("entry_points".to_owned(), entry_points_fn),
            (
                "packages_distributions".to_owned(),
                packages_distributions_fn,
            ),
        ],
    )
}
