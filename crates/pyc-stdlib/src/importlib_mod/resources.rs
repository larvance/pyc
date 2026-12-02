//! `importlib.resources` traversable package resource loader.

#[allow(unused_imports)]
use super::*;

#[derive(Clone)]
pub(super) enum TraversableBacking {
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
    pub(super) fn name(&self) -> String {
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

    pub(super) fn join(&self, segment: &str) -> Self {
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

    pub(super) fn is_file(&self) -> bool {
        match self {
            Self::Fs(p) => p.is_file(),
            Self::Zip { inner, entries, .. } => entries.contains_key(inner.trim_end_matches('/')),
            Self::Bundle { prefix } => with_rt(|rt| {
                let k = prefix.trim_end_matches('/');
                rt.bundled_assets.contains_key(k)
            }),
        }
    }

    pub(super) fn is_dir(&self) -> bool {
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

    pub(super) fn read_bytes(&self) -> Result<Vec<u8>, String> {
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

    pub(super) fn iterdir(&self) -> Vec<Self> {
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

    pub(super) fn display_str(&self) -> String {
        match self {
            Self::Fs(p) => p.to_string_lossy().into_owned(),
            Self::Zip { archive, inner, .. } => format!("{}/{inner}", archive.display()),
            Self::Bundle { prefix } => format!("pyc_bundle://{prefix}"),
        }
    }
}

pub(super) fn make_traversable_obj(backing: TraversableBacking) -> PyVal {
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

pub(super) fn resolve_package_traversable(anchor: PyVal) -> Result<TraversableBacking, String> {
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
