//! PEP 405 virtual environment (`pyvenv.cfg`) and `site-packages` / `.pth` discovery.
//!
//! Shared between the runtime (`pyc-rt` `sys.path` / `sys.prefix`) and the compile-time driver
//! (`pyc-linker` / `pyc-cli`) so AOT builds and runtime dynamic imports see the exact same
//! virtual environment layout.

use std::fs;
use std::path::{Path, PathBuf};

/// Parsed metadata and resolved `site-packages` directories of a Python virtual environment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VenvInfo {
    /// Virtual environment root directory containing `pyvenv.cfg`.
    pub root: PathBuf,
    /// Optional `home = ...` directory from `pyvenv.cfg`.
    pub home: Option<PathBuf>,
    /// Value of `include-system-site-packages` (defaults to `false` per PEP 405).
    pub include_system_site_packages: bool,
    /// Ordered list of discovered `site-packages` directories plus valid `.pth` & PEP 660 entries.
    pub site_packages: Vec<PathBuf>,
    /// PEP 660 editable package mappings `(package_name, package_dir)` parsed from `__editable__.*.py`.
    pub editable_mappings: Vec<(String, PathBuf)>,
}

/// Discovers an active PEP 405 virtual environment.
///
/// Resolution order:
/// 1. `explicit` (e.g. CLI `--venv <dir>`)
/// 2. `PYC_VENV` environment variable
/// 3. `VIRTUAL_ENV` environment variable
/// 4. `<exe_dir>/pyvenv.cfg` or `<exe_dir>/../pyvenv.cfg` (standard PEP 405 executable lookup)
pub fn discover_venv(explicit: Option<&Path>) -> Option<VenvInfo> {
    if let Some(dir) = explicit
        && let Some(info) = inspect_venv_root(dir)
    {
        return Some(info);
    }
    for var in ["PYC_VENV", "VIRTUAL_ENV"] {
        if let Ok(val) = std::env::var(var)
            && !val.is_empty()
            && let Some(info) = inspect_venv_root(Path::new(&val))
        {
            return Some(info);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        if let Some(info) = inspect_venv_root(exe_dir) {
            return Some(info);
        }
        if let Some(parent) = exe_dir.parent()
            && let Some(info) = inspect_venv_root(parent)
        {
            return Some(info);
        }
    }
    None
}

/// Inspects a candidate directory for `pyvenv.cfg` and enumerates its `site-packages` + `.pth` paths.
pub fn inspect_venv_root(dir: &Path) -> Option<VenvInfo> {
    let cfg_path = dir.join("pyvenv.cfg");
    if !cfg_path.is_file() {
        return None;
    }
    let text = fs::read_to_string(&cfg_path).ok()?;
    let mut home: Option<PathBuf> = None;
    let mut include_system_site_packages = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "home" if !val.is_empty() => home = Some(PathBuf::from(val)),
            "include-system-site-packages" => {
                include_system_site_packages = val.eq_ignore_ascii_case("true");
            }
            _ => {}
        }
    }

    let root = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let (site_packages, editable_mappings) = collect_site_packages(&root);

    Some(VenvInfo {
        root,
        home,
        include_system_site_packages,
        site_packages,
        editable_mappings,
    })
}

fn collect_site_packages(root: &Path) -> (Vec<PathBuf>, Vec<(String, PathBuf)>) {
    let mut base_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_canon: Vec<PathBuf> = Vec::new();
    let mut editable_mappings: Vec<(String, PathBuf)> = Vec::new();

    let mut push_unique = |p: PathBuf, out: &mut Vec<PathBuf>| {
        if !p.is_dir() {
            return;
        }
        let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if !seen_canon.contains(&canon) {
            seen_canon.push(canon);
            out.push(p);
        }
    };

    // POSIX layout: <venv>/lib/pythonX.Y/site-packages and <venv>/lib64/pythonX.Y/site-packages.
    for lib_name in ["lib", "lib64"] {
        let lib_dir = root.join(lib_name);
        if let Ok(entries) = fs::read_dir(&lib_dir) {
            let mut py_dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("python"))
                })
                .collect();
            // Prefer python3.14 first, then reverse lexicographical (newest minor version first).
            py_dirs.sort_by(|a, b| {
                let an = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let bn = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let a_is_314 = an == "python3.14";
                let b_is_314 = bn == "python3.14";
                b_is_314.cmp(&a_is_314).then_with(|| bn.cmp(an))
            });
            for pyd in py_dirs {
                push_unique(pyd.join("site-packages"), &mut base_dirs);
                push_unique(pyd.join("dist-packages"), &mut base_dirs);
            }
        }
    }

    // Windows / alternate layout: <venv>/Lib/site-packages.
    push_unique(root.join("Lib").join("site-packages"), &mut base_dirs);

    // Expand `.pth` files inside each discovered `site-packages` (supporting PEP 660 editable hooks).
    let mut all_paths = base_dirs.clone();
    for sp in &base_dirs {
        expand_pth_files(sp, &mut all_paths, &mut seen_canon, &mut editable_mappings);
    }
    (all_paths, editable_mappings)
}

fn push_dir_if_new(resolved: PathBuf, out: &mut Vec<PathBuf>, seen_canon: &mut Vec<PathBuf>) {
    if !resolved.is_dir() {
        return;
    }
    let canon = fs::canonicalize(&resolved).unwrap_or_else(|_| resolved.clone());
    if !seen_canon.contains(&canon) {
        seen_canon.push(canon);
        out.push(resolved);
    }
}

/// Extracts single- or double-quoted string literals from a Python snippet.
fn extract_py_strings(s: &str) -> Vec<String> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\'' || b[i] == b'"' {
            let q = b[i];
            i += 1;
            let mut buf = String::new();
            while i < b.len() && b[i] != q {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 1;
                    match b[i] {
                        b'n' => buf.push('\n'),
                        b't' => buf.push('\t'),
                        b'r' => buf.push('\r'),
                        other => buf.push(other as char),
                    }
                } else {
                    buf.push(b[i] as char);
                }
                i += 1;
            }
            if i < b.len() {
                i += 1;
            }
            out.push(buf);
        } else {
            i += 1;
        }
    }
    out
}

/// Parses a PEP 660 `__editable__.*.py` hook file (setuptools `MAPPING = {...}`, hatchling/flit
/// `PATHS = [...]`, `sys.path.insert(...)`, `add_to_path(...)`) to extract editable source paths.
fn parse_editable_hook_file(
    hook_py: &Path,
    out: &mut Vec<PathBuf>,
    seen_canon: &mut Vec<PathBuf>,
    editable_mappings: &mut Vec<(String, PathBuf)>,
) {
    let Ok(text) = fs::read_to_string(hook_py) else {
        return;
    };

    // 1. Parse `MAPPING ... = { 'pkg': '/abs/path/to/pkg', ... }` (setuptools PEP 660).
    if let Some(mpos) = text.find("MAPPING")
        && let Some(open_rel) = text[mpos..].find('{')
        && let Some(close_rel) = text[mpos + open_rel..].find('}')
    {
        let dict_body = &text[mpos + open_rel + 1..mpos + open_rel + close_rel];
        for entry in dict_body.split(',') {
            let Some((k_part, v_part)) = entry.split_once(':') else {
                continue;
            };
            let ks = extract_py_strings(k_part);
            let vs = extract_py_strings(v_part);
            if let (Some(pkg), Some(val)) = (ks.first(), vs.first()) {
                let target = PathBuf::from(val);
                if target.exists() {
                    editable_mappings.push((pkg.clone(), target.clone()));
                    // If `<parent>/<pkg>` (or `<parent>/<pkg>.py`), adding `<parent>` makes
                    // both AOT discovery and runtime `import pkg` resolve cleanly!
                    if let Some(parent) = target.parent() {
                        push_dir_if_new(parent.to_path_buf(), out, seen_canon);
                    }
                }
            }
        }
    }

    // 2. Parse `PATHS = [...]`, `sys.path.insert(..., '...')`, `sys.path.append('...')`,
    //    `add_to_path('...')` (hatchling / flit / editables PEP 660).
    for line in text.lines() {
        let t = line.trim();
        if t.contains("sys.path.insert")
            || t.contains("sys.path.append")
            || t.contains("add_to_path")
            || t.starts_with("PATHS")
        {
            for cand in extract_py_strings(t) {
                let p = PathBuf::from(&cand);
                if p.is_dir() {
                    push_dir_if_new(p, out, seen_canon);
                }
            }
        }
    }
}

fn expand_pth_files(
    site_pkg: &Path,
    out: &mut Vec<PathBuf>,
    seen_canon: &mut Vec<PathBuf>,
    editable_mappings: &mut Vec<(String, PathBuf)>,
) {
    let Ok(entries) = fs::read_dir(site_pkg) else {
        return;
    };
    let mut pths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("pth"))
        .collect();
    pths.sort();

    for pth in pths {
        let Ok(content) = fs::read_to_string(&pth) else {
            continue;
        };
        for raw in content.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with("import ") || line.starts_with("import\t") {
                // PEP 660 editable `.pth` executable line, e.g.:
                // `import __editable___pkg_1_0_0_finder; __editable___pkg_1_0_0_finder.install()`
                let after_import = line["import".len()..].trim_start();
                let mod_name: String = after_import
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !mod_name.is_empty() {
                    let hook_py = site_pkg.join(format!("{mod_name}.py"));
                    if hook_py.is_file() {
                        parse_editable_hook_file(&hook_py, out, seen_canon, editable_mappings);
                    }
                }
                // Also support inline `import sys; sys.path.insert(0, '/path')` in `.pth` files.
                if line.contains("sys.path") {
                    for cand in extract_py_strings(line) {
                        let p = PathBuf::from(&cand);
                        if p.is_dir() {
                            push_dir_if_new(p, out, seen_canon);
                        }
                    }
                }
                continue;
            }
            let candidate = Path::new(line);
            let resolved = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                site_pkg.join(candidate)
            };
            push_dir_if_new(resolved, out, seen_canon);
        }
    }
}
