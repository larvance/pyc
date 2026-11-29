//! Grand test: ingest every `.py` file across locally installed CPython 3.10-3.14 stdlibs.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use pyc_source::SourceText;

fn collect_py_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_py_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(path);
        }
    }
}

#[test]
fn ingest_all_local_cpython_stdlibs() {
    let roots = [
        "/usr/lib/python3.10",
        "/usr/lib/python3.12",
        "/usr/lib/python3.13",
        "/usr/lib/python3.14",
    ];
    let mut files = Vec::new();
    for root in roots {
        let p = Path::new(root);
        if p.is_dir() {
            collect_py_files(p, &mut files);
        }
    }
    if files.is_empty() {
        return;
    }

    let mut total_bytes = 0usize;
    let mut failures = Vec::new();
    for path in &files {
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        total_bytes += bytes.len();
        match SourceText::from_bytes(&bytes) {
            Ok(src) => {
                // Verify LineIndex consistency on every decoded file.
                let lc = src
                    .line_index()
                    .line_col(pyc_source::TextSize::from_usize_saturating(
                        src.as_str().len(),
                    ));
                assert!(lc.line >= 1);
            }
            Err(err) => {
                failures.push(format!("{}: {}", path.display(), err));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "failed to decode {} of {} stdlib files (total {} bytes):\n{}",
        failures.len(),
        files.len(),
        total_bytes,
        failures.join("\n")
    );
    assert!(
        files.len() >= 500,
        "expected local stdlib files, found {}",
        files.len()
    );
}
