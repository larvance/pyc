//! `importlib.metadata` distribution and entry-point discovery.

#[allow(unused_imports)]
use super::*;

pub(super) fn normalize_dist_name(name: &str) -> String {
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
pub(super) struct DistRecord {
    pub(super) name: String,
    pub(super) norm_name: String,
    pub(super) version: String,
    pub(super) metadata: Vec<(String, String)>,
    pub(super) entry_points: Vec<(String, String, String)>, // (name, value, group)
    pub(super) record_files: Vec<String>,
    pub(super) top_level: Vec<String>,
}

pub(super) fn parse_rfc822_headers(raw: &str) -> Vec<(String, String)> {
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

pub(super) fn parse_entry_points_ini(raw: &str) -> Vec<(String, String, String)> {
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

pub(super) fn scan_dist_info_dir(dir: &Path) -> Option<DistRecord> {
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

pub(super) fn discover_distributions() -> Vec<DistRecord> {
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

pub(super) fn make_entry_point_obj(name: String, value: String, group: String) -> PyVal {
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

pub(super) fn make_entry_points_collection(eps: Vec<(String, String, String)>) -> PyVal {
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

pub(super) fn make_package_metadata_obj(headers: Vec<(String, String)>) -> PyVal {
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

pub(super) fn make_distribution_obj(rec: DistRecord) -> PyVal {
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

pub(super) fn find_dist_by_name(name: &str) -> Option<DistRecord> {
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
