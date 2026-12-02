//! PEP 405 venv layout, `pyproject.toml`, wheel/editable install, and bundle asset collection.

#[allow(unused_imports)]
use super::*;

// =========================================================================
// PEP 405 Venv Creation, PEP 517/518 Inspection, PEP 427 Wheel & PEP 660 Editable Install
// =========================================================================

/// Minimal PEP 517/518 `pyproject.toml` metadata needed for packaging and editable installs.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PyProjectMeta {
    pub name: String,
    pub version: String,
    pub build_backend: Option<String>,
    pub requires: Vec<String>,
}

/// Parses `[project]` (`name`, `version`) and `[build-system]` (`build-backend`, `requires`)
/// from a PEP 517/518 `pyproject.toml` file.
pub fn read_pyproject_toml(path: &Path) -> Result<PyProjectMeta, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut meta = PyProjectMeta::default();
    let mut section = String::new();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_owned();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        let unquote = |s: &str| s.trim().trim_matches('"').trim_matches('\'').to_owned();
        match (section.as_str(), key) {
            ("project", "name") => meta.name = unquote(val),
            ("project", "version") => meta.version = unquote(val),
            ("build-system", "build-backend") => meta.build_backend = Some(unquote(val)),
            ("build-system", "requires") => {
                let inner = val.trim_start_matches('[').trim_end_matches(']');
                for item in inner.split(',') {
                    let s = unquote(item);
                    if !s.is_empty() {
                        meta.requires.push(s);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(meta)
}

/// Creates a standard PEP 405 virtual environment layout (`pyvenv.cfg`, `bin/`, `lib/python3.14/site-packages/`).
pub fn create_venv_layout(venv_dir: &Path, py_ver: PythonVersion) -> Result<PathBuf, String> {
    let site_pkg = venv_dir
        .join("lib")
        .join(format!("python3.{}", py_ver.minor()))
        .join("site-packages");
    let bin_dir = venv_dir.join("bin");
    fs::create_dir_all(&site_pkg)
        .map_err(|e| format!("failed to create {}: {e}", site_pkg.display()))?;
    fs::create_dir_all(&bin_dir)
        .map_err(|e| format!("failed to create {}: {e}", bin_dir.display()))?;
    let cfg = format!(
        "home = /usr/bin\ninclude-system-site-packages = false\nversion = 3.{}.0\n",
        py_ver.minor()
    );
    fs::write(venv_dir.join("pyvenv.cfg"), cfg)
        .map_err(|e| format!("failed to write pyvenv.cfg: {e}"))?;
    Ok(site_pkg)
}

/// Resolves the primary `site-packages` directory for a PEP 405 virtual environment.
pub fn venv_site_packages(venv_dir: &Path, py_ver: PythonVersion) -> Result<PathBuf, String> {
    if let Some(info) = pyc_rt::venv::inspect_venv_root(venv_dir)
        && let Some(first) = info.site_packages.first()
    {
        return Ok(first.clone());
    }
    create_venv_layout(venv_dir, py_ver)
}

/// Result of installing a wheel or editable distribution into a virtual environment.
#[derive(Clone, Debug)]
pub struct InstallReport {
    pub distribution: String,
    pub version: String,
    pub site_packages: PathBuf,
    pub files_written: usize,
    pub is_editable: bool,
}

pub(super) fn validate_rel_archive_path(name: &str) -> Result<&Path, String> {
    let p = Path::new(name);
    if p.is_absolute()
        || p.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!("unsafe wheel member path '{name}'"));
    }
    Ok(p)
}

/// Installs a PEP 427 `.whl` file into `venv_dir`, validating PEP 425 platform tags against the
/// current target (or `supported_override`).
pub fn install_wheel_into_venv(
    wheel_path: &Path,
    venv_dir: &Path,
    py_ver: PythonVersion,
    supported_override: Option<&[WheelTag]>,
) -> Result<InstallReport, String> {
    let fname = wheel_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("invalid wheel path: {}", wheel_path.display()))?;
    let parsed = parse_wheel_filename(fname)?;
    let default_tags = supported_wheel_tags(py_ver, host_arch(), host_os());
    let supported = supported_override.unwrap_or(&default_tags);
    if wheel_tag_rank(&parsed.tags, supported).is_none() {
        return Err(format!(
            "wheel '{fname}' is incompatible with target Python 3.{} ({}/{})",
            py_ver.minor(),
            host_os(),
            host_arch()
        ));
    }

    let bytes = fs::read(wheel_path)
        .map_err(|e| format!("cannot read wheel {}: {e}", wheel_path.display()))?;
    let entries = read_zip_archive(&bytes)?;

    // Also verify internal `.dist-info/WHEEL` Tag headers if present.
    let mut dist_info_dir: Option<String> = None;
    for (name, data) in &entries {
        if let Some((dir, file)) = name.rsplit_once('/')
            && dir.ends_with(".dist-info")
            && file == "WHEEL"
        {
            dist_info_dir = Some(dir.to_owned());
            let wheel_txt = String::from_utf8_lossy(data);
            let mut internal_tags = Vec::new();
            for line in wheel_txt.lines() {
                if let Some(rest) = line.strip_prefix("Tag:") {
                    let parts: Vec<&str> = rest.trim().split('-').collect();
                    if parts.len() == 3 {
                        internal_tags.push(WheelTag::new(parts[0], parts[1], parts[2]));
                    }
                }
            }
            if !internal_tags.is_empty() && wheel_tag_rank(&internal_tags, supported).is_none() {
                return Err(format!(
                    "wheel '{fname}' internal WHEEL tags are incompatible with this platform"
                ));
            }
        }
    }

    let site_packages = venv_site_packages(venv_dir, py_ver)?;
    let bin_dir = venv_dir.join("bin");
    let mut files_written = 0usize;

    for (name, data) in &entries {
        let _ = validate_rel_archive_path(name)?;
        // Handle PEP 427 `.data/{purelib,platlib,scripts}/...` scheme routing.
        let dest = if let Some((head, tail)) = name.split_once(".data/") {
            let _ = head;
            if let Some(rel) = tail.strip_prefix("purelib/") {
                site_packages.join(rel)
            } else if let Some(rel) = tail.strip_prefix("platlib/") {
                site_packages.join(rel)
            } else if let Some(rel) = tail.strip_prefix("scripts/") {
                let _ = fs::create_dir_all(&bin_dir);
                bin_dir.join(rel)
            } else {
                site_packages.join(name)
            }
        } else {
            site_packages.join(name)
        };
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        fs::write(&dest, data).map_err(|e| format!("failed to write {}: {e}", dest.display()))?;
        files_written += 1;
    }

    if let Some(di) = dist_info_dir {
        let _ = fs::write(site_packages.join(&di).join("INSTALLER"), "pyc\n");
    }

    Ok(InstallReport {
        distribution: parsed.distribution,
        version: parsed.version,
        site_packages,
        files_written,
        is_editable: false,
    })
}

/// Performs a PEP 660 editable install of a local Python project directory into `venv_dir`.
///
/// Generates standard `.dist-info/{METADATA,WHEEL,INSTALLER,direct_url.json}`, a PEP 660
/// `__editable___<norm>_<ver>_finder.py` implementing `MAPPING` + `MetaPathFinder`, and a
/// `<norm>.pth` importing and installing the editable finder so BOTH `pyc` and CPython 3.14
/// import the live source tree seamlessly!
pub fn install_editable_into_venv(
    project_dir: &Path,
    venv_dir: &Path,
    py_ver: PythonVersion,
) -> Result<InstallReport, String> {
    let proj_abs = fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf());
    let pyproject = proj_abs.join("pyproject.toml");
    let meta = if pyproject.is_file() {
        read_pyproject_toml(&pyproject)?
    } else {
        PyProjectMeta::default()
    };
    let dist_name = if !meta.name.is_empty() {
        meta.name
    } else {
        proj_abs
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("editable_pkg")
            .to_owned()
    };
    let version = if !meta.version.is_empty() {
        meta.version
    } else {
        "0.0.0".to_owned()
    };

    // Discover editable packages under `<proj>/src/` (preferred PEP 517 src-layout) or `<proj>/`.
    let src_root = if proj_abs.join("src").is_dir() {
        proj_abs.join("src")
    } else {
        proj_abs.clone()
    };
    let mut mappings: Vec<(String, PathBuf)> = Vec::new();
    if let Ok(rd) = fs::read_dir(&src_root) {
        let mut items: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        items.sort();
        for item in items {
            let Some(name) = item.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') || name == "tests" || name == "build" || name == "dist" {
                continue;
            }
            if item.is_dir() && item.join("__init__.py").is_file() {
                mappings.push((name.to_owned(), item));
            } else if item.is_file()
                && name.ends_with(".py")
                && name != "setup.py"
                && let Some(stem) = name.strip_suffix(".py")
            {
                mappings.push((stem.to_owned(), item));
            }
        }
    }
    if mappings.is_empty() {
        return Err(format!(
            "no importable Python packages or modules found in {}",
            src_root.display()
        ));
    }

    let site_packages = venv_site_packages(venv_dir, py_ver)?;
    let norm_seg = wheel_dist_segment(&dist_name);
    let ver_seg = version.replace('.', "_");
    let finder_mod = format!("__editable___{norm_seg}_{ver_seg}_finder");

    let mut map_entries = String::new();
    for (pkg, path) in &mappings {
        let p_esc = path
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('\'', "\\'");
        map_entries.push_str(&format!("    '{pkg}': '{p_esc}',\n"));
    }
    let src_esc = src_root
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('\'', "\\'");

    // PEP 660 finder compatible with BOTH CPython `site.py` AND `pyc` `venv.rs`!
    let finder_py = format!(
        r#"import sys
import os
from importlib.machinery import PathFinder

MAPPING = {{
{map_entries}}}

PATHS = ['{src_esc}']

def install():
    for p in PATHS:
        if p not in sys.path:
            sys.path.insert(0, p)
"#
    );
    let pth_content = format!("import {finder_mod}; {finder_mod}.install()\n");

    fs::write(site_packages.join(format!("{finder_mod}.py")), finder_py)
        .map_err(|e| format!("failed to write PEP 660 finder: {e}"))?;
    fs::write(
        site_packages.join(format!("__editable__.{norm_seg}-{version}.pth")),
        pth_content,
    )
    .map_err(|e| format!("failed to write PEP 660 .pth: {e}"))?;

    let dist_info = site_packages.join(format!("{norm_seg}-{version}.dist-info"));
    fs::create_dir_all(&dist_info)
        .map_err(|e| format!("failed to create {}: {e}", dist_info.display()))?;
    fs::write(
        dist_info.join("METADATA"),
        format!("Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n"),
    )
    .map_err(|e| format!("failed to write METADATA: {e}"))?;
    fs::write(
        dist_info.join("WHEEL"),
        "Wheel-Version: 1.0\nGenerator: pyc\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    )
    .map_err(|e| format!("failed to write WHEEL: {e}"))?;
    fs::write(dist_info.join("INSTALLER"), "pyc\n")
        .map_err(|e| format!("failed to write INSTALLER: {e}"))?;
    fs::write(
        dist_info.join("direct_url.json"),
        format!(
            "{{\"dir_info\": {{\"editable\": true}}, \"url\": \"file://{}\"}}\n",
            proj_abs.display()
        ),
    )
    .map_err(|e| format!("failed to write direct_url.json: {e}"))?;

    Ok(InstallReport {
        distribution: dist_name,
        version,
        site_packages,
        files_written: 6,
        is_editable: true,
    })
}

/// Lists installed distributions `(name, version)` inside a PEP 405 virtual environment.
pub fn list_venv_distributions(venv_dir: &Path) -> Vec<(String, String)> {
    let Some(info) = pyc_rt::venv::inspect_venv_root(venv_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = Vec::new();
    for sp in &info.site_packages {
        let Ok(rd) = fs::read_dir(sp) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !(fname.ends_with(".dist-info") || fname.ends_with(".egg-info")) || !p.is_dir() {
                continue;
            }
            let meta_path = if p.join("METADATA").is_file() {
                p.join("METADATA")
            } else {
                p.join("PKG-INFO")
            };
            let Ok(txt) = fs::read_to_string(&meta_path) else {
                continue;
            };
            let mut name = String::new();
            let mut version = String::new();
            for line in txt.lines() {
                if line.is_empty() {
                    break;
                }
                if let Some(rest) = line.strip_prefix("Name:") {
                    name = rest.trim().to_owned();
                } else if let Some(rest) = line.strip_prefix("Version:") {
                    version = rest.trim().to_owned();
                }
            }
            if !name.is_empty() {
                let norm = normalize_dist_name(&name);
                if !seen.contains(&norm) {
                    seen.push(norm);
                    out.push((name, version));
                }
            }
        }
    }
    out
}

/// Collects `.dist-info` metadata and native binary extensions (`.abi3.so`, `.pyc_capi.so`,
/// `.hpy.so`, `.cpython-*.so`) from a PEP 405 virtual environment so `pyc bundle --venv` produces
/// a self-contained single-file executable with working `importlib.metadata` and binary wheels.
pub fn collect_venv_bundle_assets(venv_dir: &Path) -> Vec<BundledAsset> {
    let Some(info) = pyc_rt::venv::inspect_venv_root(venv_dir) else {
        return Vec::new();
    };
    let mut assets = Vec::new();
    let mut seen_names = Vec::new();

    for sp in &info.site_packages {
        let Ok(rd) = fs::read_dir(sp) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for entry in entries {
            let Some(fname) = entry.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if entry.is_dir() && (fname.ends_with(".dist-info") || fname.ends_with(".egg-info")) {
                for mfile in [
                    "METADATA",
                    "PKG-INFO",
                    "entry_points.txt",
                    "RECORD",
                    "WHEEL",
                    "top_level.txt",
                ] {
                    let fp = entry.join(mfile);
                    if fp.is_file()
                        && let Ok(bytes) = fs::read(&fp)
                    {
                        let key = format!("{fname}/{mfile}");
                        if !seen_names.contains(&key) {
                            seen_names.push(key.clone());
                            assets.push(BundledAsset { name: key, bytes });
                        }
                    }
                }
            } else if entry.is_file()
                && (fname.ends_with(".abi3.so")
                    || fname.ends_with(".pyc_capi.so")
                    || fname.ends_with(".hpy.so")
                    || fname.contains(".cpython-"))
                && let Ok(bytes) = fs::read(&entry)
            {
                let key = format!("__pyc_ext__/{fname}");
                if !seen_names.contains(&key) {
                    seen_names.push(key.clone());
                    assets.push(BundledAsset { name: key, bytes });
                }
            } else if entry.is_dir() && !fname.starts_with('.') && !fname.ends_with(".dist-info") {
                // Also capture nested package binary extensions (e.g. `pkg/_native.abi3.so`).
                collect_nested_ext_assets(sp, &entry, &mut seen_names, &mut assets);
            }
        }
    }
    assets
}

pub(super) fn collect_nested_ext_assets(
    root: &Path,
    dir: &Path,
    seen: &mut Vec<String>,
    out: &mut Vec<BundledAsset>,
) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for entry in entries {
        if entry.is_dir() {
            let skip = entry
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "__pycache__" || n.starts_with('.'));
            if !skip {
                collect_nested_ext_assets(root, &entry, seen, out);
            }
        } else if entry.is_file()
            && let Some(fname) = entry.file_name().and_then(|n| n.to_str())
            && (fname.ends_with(".abi3.so")
                || fname.ends_with(".pyc_capi.so")
                || fname.ends_with(".hpy.so")
                || fname.contains(".cpython-"))
            && let Ok(rel) = entry.strip_prefix(root)
            && let Ok(bytes) = fs::read(&entry)
        {
            let key = format!("__pyc_ext__/{}", rel.to_string_lossy());
            if !seen.contains(&key) {
                seen.push(key.clone());
                out.push(BundledAsset { name: key, bytes });
            }
        }
    }
}
