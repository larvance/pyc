//! Automated workspace architecture & code-hygiene invariants.
//!
//! Enforces:
//! 1. Every `crates/*/src/**/*.rs` file stays within the `1,100 LOC` modularity ceiling.
//! 2. Pure-safe compiler and tooling crates contain zero `allow(unsafe_code)` escapes.
//! 3. `pyc-rt`'s memory-core modules (`arena`, `frame`, `heap`) preserve `#[deny(unsafe_code)]`
//!    with zero `allow(unsafe_code)` overrides inside them.
//! 4. Zero emoji codepoints appear anywhere in `crates/*/src/**/*.rs`.
//! 5. Codegen crates (`pyc-codegen`, `pyc-codegen-llvm`) reuse canonical NaN-boxing constants
//!    from `pyc-rt::val` instead of duplicating magic bitmasks.

use std::fs;
use std::path::{Path, PathBuf};

const MAX_SRC_FILE_LINES: usize = 1_100;

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match manifest_dir.parent().and_then(Path::parent) {
        Some(root) => root.to_path_buf(),
        None => panic!("expected crates/pyc-cli under workspace root"),
    }
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(err) => panic!("failed to read {}: {err}", dir.display()),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn all_crate_src_files(root: &Path) -> Vec<PathBuf> {
    let crates_dir = root.join("crates");
    let entries = match fs::read_dir(&crates_dir) {
        Ok(e) => e,
        Err(err) => panic!("failed to read {}: {err}", crates_dir.display()),
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let src_dir = entry.path().join("src");
        if src_dir.is_dir() {
            collect_rs_files(&src_dir, &mut files);
        }
    }
    files.sort();
    files
}

fn read_utf8(path: &Path) -> String {
    match fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) => panic!("failed to read {}: {err}", path.display()),
    }
}

#[test]
fn all_src_files_within_line_budget() {
    let root = workspace_root();
    let mut violations = Vec::new();

    for path in all_crate_src_files(&root) {
        let content = read_utf8(&path);
        let line_count = content.lines().count();
        if line_count > MAX_SRC_FILE_LINES {
            let rel = path.strip_prefix(&root).unwrap_or(&path);
            violations.push(format!("{} ({line_count} lines)", rel.display()));
        }
    }

    assert!(
        violations.is_empty(),
        "source files exceed the {MAX_SRC_FILE_LINES}-line modularity ceiling:\n  {}",
        violations.join("\n  ")
    );
}

#[test]
fn pure_safe_crates_and_rt_core_have_zero_unsafe_escapes() {
    let root = workspace_root();
    let pure_safe_crates = [
        "pyc-source",
        "pyc-diagnostics",
        "pyc-ast",
        "pyc-lexer",
        "pyc-parser",
        "pyc-sema",
        "pyc-ir",
        "pyc-pgo",
        "pyc-opt",
        "pyc-codegen",
        "pyc-codegen-llvm",
        "pyc-linker",
        "pyc-lsp",
        "pyc-cli",
        "pyc-cc",
    ];

    let mut violations = Vec::new();

    for krate in pure_safe_crates {
        let src_dir = root.join("crates").join(krate).join("src");
        let mut files = Vec::new();
        collect_rs_files(&src_dir, &mut files);
        for path in files {
            let content = read_utf8(&path);
            if content.contains("allow(unsafe_code)") {
                let rel = path.strip_prefix(&root).unwrap_or(&path);
                violations.push(format!(
                    "unexpected allow(unsafe_code) in {}",
                    rel.display()
                ));
            }
        }
    }

    // `pyc-bindgen` isolates dynamic libclang dlopen strictly inside `src/clang/`.
    let bindgen_src = root.join("crates/pyc-bindgen/src");
    let mut bindgen_files = Vec::new();
    collect_rs_files(&bindgen_src, &mut bindgen_files);
    for path in bindgen_files {
        let in_clang = path
            .strip_prefix(&bindgen_src)
            .is_ok_and(|rel| rel.starts_with("clang"));
        if !in_clang && read_utf8(&path).contains("allow(unsafe_code)") {
            let rel = path.strip_prefix(&root).unwrap_or(&path);
            violations.push(format!(
                "allow(unsafe_code) outside pyc-bindgen/src/clang/: {}",
                rel.display()
            ));
        }
    }

    // `pyc-rt`'s `arena`, `frame`, and `heap` modules must remain strictly `#[deny(unsafe_code)]`.
    let rt_lib = read_utf8(&root.join("crates/pyc-rt/src/lib.rs"));
    for core_mod in ["arena", "frame", "heap"] {
        let expected = format!("#[deny(unsafe_code)]\npub mod {core_mod};");
        if !rt_lib.contains(&expected) {
            violations.push(format!(
                "crates/pyc-rt/src/lib.rs missing `#[deny(unsafe_code)]` on `pub mod {core_mod};`"
            ));
        }
        let mod_dir = root.join("crates/pyc-rt/src").join(core_mod);
        let mut mod_files = Vec::new();
        collect_rs_files(&mod_dir, &mut mod_files);
        for path in mod_files {
            if read_utf8(&path).contains("allow(unsafe_code)") {
                let rel = path.strip_prefix(&root).unwrap_or(&path);
                violations.push(format!(
                    "allow(unsafe_code) inside pure-safe pyc-rt core: {}",
                    rel.display()
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "unsafe_code boundary violations:\n  {}",
        violations.join("\n  ")
    );
}

#[test]
fn zero_emojis_in_workspace_sources() {
    let root = workspace_root();
    let mut violations = Vec::new();

    for path in all_crate_src_files(&root) {
        let content = read_utf8(&path);
        for (idx, line) in content.lines().enumerate() {
            if line.chars().any(|ch| {
                let cp = ch as u32;
                (0x1F300..=0x1FAFF).contains(&cp) || (0x2600..=0x27BF).contains(&cp) || cp == 0xFE0F
            }) {
                let rel = path.strip_prefix(&root).unwrap_or(&path);
                violations.push(format!("{}:{}", rel.display(), idx + 1));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "emoji characters found in source files:\n  {}",
        violations.join("\n  ")
    );
}

#[test]
fn codegen_crates_do_not_hardcode_nan_boxing_magic_literals() {
    let root = workspace_root();
    let forbidden = [
        "-281474976710656",
        "-1688849860263936",
        "-1970324836974592",
        "-1970324836974591",
        "-1407374883553280",
        "-2251799813685248",
        "281474976710655",
        "9221120237041090560",
        "0xFFFF_0000_0000_0000",
        "0xFFFA_0000_0000_0000",
        "0xFFF9_0000_0000_0000",
        "0xFFF8_0000_0000_0000",
        "0x7FF8_0000_0000_0000",
        "0x0000_FFFF_FFFF_FFFF",
    ];

    let mut violations = Vec::new();
    for krate in ["pyc-codegen", "pyc-codegen-llvm"] {
        let mut files = Vec::new();
        collect_rs_files(&root.join("crates").join(krate).join("src"), &mut files);
        for path in files {
            let content = read_utf8(&path);
            for lit in forbidden {
                if content.contains(lit) {
                    let rel = path.strip_prefix(&root).unwrap_or(&path);
                    violations.push(format!("{} contains magic literal `{lit}`", rel.display()));
                }
            }
        }
    }

    assert!(
        violations.is_empty(),
        "hardcoded NaN-boxing literals found in codegen crates (import from pyc_rt::val instead):\n  {}",
        violations.join("\n  ")
    );
}
