//! Milestone 4 Grand Test:
//! Parses every `.py` file across local CPython 3.10, 3.12, 3.13, and 3.14 stdlibs (2,442 files)
//! asserting ZERO parse errors and ZERO panics, plus error-recovery & recursion-limit tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use pyc_parser::{ParseOptions, parse_bytes, parse_str};
use pyc_source::PythonVersion;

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
fn parse_all_local_cpython_stdlibs_zero_errors() {
    let corpora = [
        ("/usr/lib/python3.10", PythonVersion::Py310),
        ("/usr/lib/python3.12", PythonVersion::Py312),
        ("/usr/lib/python3.13", PythonVersion::Py313),
        ("/usr/lib/python3.14", PythonVersion::Py314),
    ];

    let mut total_files = 0usize;
    let mut failures = Vec::new();

    for (root, version) in corpora {
        let p = Path::new(root);
        if !p.is_dir() {
            continue;
        }
        let mut files = Vec::new();
        collect_py_files(p, &mut files);
        files.sort();

        for path in files {
            let path_str = path.to_string_lossy();
            if path_str.contains("badsyntax") || path_str.contains("bad_coding") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            total_files += 1;
            let parsed = parse_bytes(&bytes, ParseOptions::for_version(version));
            if parsed.has_errors() {
                let first_err = parsed.errors().next().unwrap();
                failures.push(format!(
                    "{} ({version}): {} error(s), first: {} at {:?}",
                    path.display(),
                    parsed.errors().count(),
                    first_err.message,
                    first_err.primary_span
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "parse failures in {} of {} stdlib files:\n{}",
        failures.len(),
        total_files,
        failures
            .iter()
            .take(30)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(total_files >= 500);
}

#[test]
fn error_recovery_and_bounded_recursion_never_panic() {
    // Deep parentheses exceed recursion cap gracefully without stack overflow.
    let deep = format!("{}1{}", "(".repeat(400), ")".repeat(400));
    let res = parse_str(&deep, ParseOptions::for_version(PythonVersion::Py314));
    assert!(res.has_errors());

    // Deep unary operators exceed recursion cap gracefully.
    let deep_not = format!("{}x", "not ".repeat(400));
    let res2 = parse_str(&deep_not, ParseOptions::for_version(PythonVersion::Py314));
    assert!(res2.has_errors());

    // Pathological soft-keyword backtracking input terminates in linear time.
    let patho = "match ".repeat(200);
    let res3 = parse_str(&patho, ParseOptions::for_version(PythonVersion::Py314));
    assert!(res3.has_errors());

    // Error recovery still parses statements after syntax error.
    let broken = "x = (1 + )\ny = 2\ndef ok():\n    return y\n";
    let res4 = parse_str(broken, ParseOptions::for_version(PythonVersion::Py314));
    assert!(res4.has_errors());
    if let pyc_ast::Mod::Module(m) = res4.module {
        assert!(
            m.body.len() >= 3,
            "expected recovery to preserve subsequent statements, got {}",
            m.body.len()
        );
    }
}
