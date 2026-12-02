//! Phase 40 — Real-World PyPI Wheel Ecosystem Compatibility Harness (`ecosystem.rs`).
//!
//! Scans `.pyc_corpus/wheels/` (git-ignored) for real PyPI `.whl` packages (e.g. `numpy`,
//! `scipy`, `pandas`, `requests`, `pydantic`, `fastapi`, `sqlalchemy`, `click`, `pytest`,
//! `pyyaml`), selects the highest-priority PEP 425 wheel per distribution, unpacks it into an
//! isolated PEP 405 virtual environment, compiles and runs smoke import + metadata verification
//! scripts under `pyc` (Cranelift and LLVM `-O3`), and renders a Markdown + JSON scorecard.
//!
//! 100% offline-safe when `.pyc_corpus/wheels/` is absent or empty.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{AotOptions, CodegenBackend};
use pyc_linker::packaging::{
    create_venv_layout, host_arch, host_os, install_wheel_into_venv, normalize_dist_name,
    parse_wheel_filename, select_best_wheel, supported_wheel_tags,
};
use pyc_linker::{LinkOptions, build_project_executable};
use pyc_source::PythonVersion;

static ECO_SEQ: AtomicU64 = AtomicU64::new(1);

/// Compatibility result for one wheel distribution evaluated in the ecosystem harness.
#[derive(Clone, Debug)]
pub struct WheelCompatResult {
    pub distribution: String,
    pub version: String,
    pub import_name: String,
    pub wheel_file: String,
    pub cranelift_ok: bool,
    pub llvm_ok: bool,
    pub elapsed_ms: f64,
    pub detail: Option<String>,
}

/// Aggregate result of running [`run_ecosystem_harness`].
#[derive(Clone, Debug)]
pub struct EcosystemReport {
    pub corpus_dir: PathBuf,
    pub corpus_present: bool,
    pub results: Vec<WheelCompatResult>,
}

impl EcosystemReport {
    pub fn passed_count(&self) -> usize {
        self.results
            .iter()
            .filter(|r| r.cranelift_ok && r.llvm_ok)
            .count()
    }

    pub fn failed_count(&self) -> usize {
        self.results.len().saturating_sub(self.passed_count())
    }
}

/// Maps well-known PyPI distribution names to their top-level Python import module name.
fn canonical_import_name(dist: &str) -> String {
    match normalize_dist_name(dist).as_str() {
        "pyyaml" => "yaml".to_owned(),
        "pillow" => "PIL".to_owned(),
        "scikit-learn" => "sklearn".to_owned(),
        "beautifulsoup4" => "bs4".to_owned(),
        "python-dateutil" => "dateutil".to_owned(),
        other => other.replace('-', "_"),
    }
}

/// Runs the Phase 40 ecosystem wheel compatibility harness against `wheels_dir`.
///
/// Offline-safe: when `wheels_dir` does not exist or has no `.whl` files, returns an empty report
/// with `corpus_present = false` and zero errors.
pub fn run_ecosystem_harness(wheels_dir: &Path) -> Result<EcosystemReport, String> {
    if !wheels_dir.is_dir() {
        return Ok(EcosystemReport {
            corpus_dir: wheels_dir.to_path_buf(),
            corpus_present: false,
            results: Vec::new(),
        });
    }

    let mut by_dist: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    let rd = fs::read_dir(wheels_dir)
        .map_err(|e| format!("failed to read {}: {e}", wheels_dir.display()))?;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension().and_then(|e| e.to_str()) == Some("whl")
            && let Some(fname) = p.file_name().and_then(|n| n.to_str())
            && let Ok(parsed) = parse_wheel_filename(fname)
        {
            by_dist
                .entry(normalize_dist_name(&parsed.distribution))
                .or_default()
                .push(p);
        }
    }

    if by_dist.is_empty() {
        return Ok(EcosystemReport {
            corpus_dir: wheels_dir.to_path_buf(),
            corpus_present: false,
            results: Vec::new(),
        });
    }

    let supported = supported_wheel_tags(PythonVersion::LATEST, host_arch(), host_os());
    let work_id = ECO_SEQ.fetch_add(1, Ordering::Relaxed);
    let work_root =
        std::env::temp_dir().join(format!("pyc_eco_harness_{}_{work_id}", std::process::id()));
    let _ = fs::remove_dir_all(&work_root);
    let venv_dir = work_root.join("venv");
    create_venv_layout(&venv_dir, PythonVersion::LATEST)?;

    // Install every best-matching wheel into the shared test venv so inter-wheel dependencies work.
    let mut installed: Vec<(String, String, String, String)> = Vec::new();
    let mut results: Vec<WheelCompatResult> = Vec::new();

    for (norm_dist, candidates) in &by_dist {
        let Some(best) = select_best_wheel(candidates, &supported) else {
            results.push(WheelCompatResult {
                distribution: norm_dist.clone(),
                version: String::new(),
                import_name: canonical_import_name(norm_dist),
                wheel_file: candidates
                    .first()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                cranelift_ok: false,
                llvm_ok: false,
                elapsed_ms: 0.0,
                detail: Some("no PEP 425 compatible wheel tag for host".into()),
            });
            continue;
        };
        let fname = best
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        match install_wheel_into_venv(best, &venv_dir, PythonVersion::LATEST, Some(&supported)) {
            Ok(rep) => {
                let imp = canonical_import_name(&rep.distribution);
                installed.push((rep.distribution, rep.version, imp, fname));
            }
            Err(e) => {
                results.push(WheelCompatResult {
                    distribution: norm_dist.clone(),
                    version: String::new(),
                    import_name: canonical_import_name(norm_dist),
                    wheel_file: fname,
                    cranelift_ok: false,
                    llvm_ok: false,
                    elapsed_ms: 0.0,
                    detail: Some(format!("install failed: {e}")),
                });
            }
        }
    }

    for (dist, ver, imp, fname) in installed {
        let t0 = Instant::now();
        let test_dir = work_root.join(format!("test_{imp}"));
        let _ = fs::create_dir_all(&test_dir);
        let entry = test_dir.join("smoke.py");
        let script = format!(
            "import importlib.metadata\nimport {imp}\nprint(importlib.metadata.version({dist:?}))\nprint(getattr({imp}, '__name__', {imp:?}))\n"
        );
        if let Err(e) = fs::write(&entry, script) {
            results.push(WheelCompatResult {
                distribution: dist,
                version: ver,
                import_name: imp,
                wheel_file: fname,
                cranelift_ok: false,
                llvm_ok: false,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: Some(format!("write failed: {e}")),
            });
            continue;
        }

        let mut cl_ok = false;
        let mut llvm_ok = false;
        let mut detail = None;

        for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
            let tag = match backend {
                CodegenBackend::Cranelift => "cl",
                CodegenBackend::Llvm => "llvm",
            };
            let exe = test_dir.join(format!("smoke_{tag}"));
            let opts = LinkOptions {
                aot: AotOptions {
                    backend,
                    ..AotOptions::default()
                },
                venv_dir: Some(venv_dir.clone()),
                ..LinkOptions::default()
            };
            match build_project_executable(&entry, &exe, &opts) {
                Ok(_) => match Command::new(&exe).env("VIRTUAL_ENV", &venv_dir).output() {
                    Ok(out) if out.status.success() => {
                        let stdout = String::from_utf8_lossy(&out.stdout);
                        if stdout.contains(&ver) {
                            if backend == CodegenBackend::Cranelift {
                                cl_ok = true;
                            } else {
                                llvm_ok = true;
                            }
                        } else {
                            detail = Some(format!("{tag} unexpected stdout: {}", stdout.trim()));
                        }
                    }
                    Ok(out) => {
                        detail = Some(format!(
                            "{tag} runtime error: {}",
                            String::from_utf8_lossy(&out.stderr).trim()
                        ));
                    }
                    Err(e) => detail = Some(format!("{tag} spawn error: {e}")),
                },
                Err(e) => detail = Some(format!("{tag} build error: {e}")),
            }
        }

        results.push(WheelCompatResult {
            distribution: dist,
            version: ver,
            import_name: imp,
            wheel_file: fname,
            cranelift_ok: cl_ok,
            llvm_ok,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail,
        });
    }

    let _ = fs::remove_dir_all(&work_root);
    Ok(EcosystemReport {
        corpus_dir: wheels_dir.to_path_buf(),
        corpus_present: true,
        results,
    })
}

/// Formats an [`EcosystemReport`] as a concise Markdown compatibility scorecard.
pub fn format_ecosystem_markdown(report: &EcosystemReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "## PyPI Wheel Ecosystem Compatibility Scorecard");
    let _ = writeln!(out);
    if !report.corpus_present {
        let _ = writeln!(
            out,
            "Offline-safe skip: no cached wheels found in `{}`.",
            report.corpus_dir.display()
        );
        return out;
    }
    let _ = writeln!(
        out,
        "| Distribution | Version | Import | Cranelift | LLVM -O3 | Time (ms) |"
    );
    let _ = writeln!(out, "|---|---|---|---|---|---:|");
    for r in &report.results {
        let cl = if r.cranelift_ok { "PASS" } else { "FAIL" };
        let ll = if r.llvm_ok { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "| `{}` | `{}` | `{}` | {} | {} | {:.1} |",
            r.distribution, r.version, r.import_name, cl, ll, r.elapsed_ms
        );
    }
    let _ = writeln!(
        out,
        "\nSummary: **{}/{}** wheel distributions passed both Cranelift and LLVM -O3.",
        report.passed_count(),
        report.results.len()
    );
    out
}
