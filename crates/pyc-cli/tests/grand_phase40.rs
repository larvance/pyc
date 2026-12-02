//! Phase 40 Grand Verification Suite — PyPI / `pip` / `uv` / Wheel Ecosystem Integration:
//! 1. PEP 425 tag negotiation (`cp314-cp314-manylinux_*`, `cp314-abi3-*`, `py3-none-any`),
//!    compressed multi-tag wheel selection, and pure-safe RFC 1951 `ZIP_DEFLATED` wheel unpacking
//!    against real CPython 3.14 `zipfile` deflated wheels.
//! 2. End-to-end PEP 517 pure-Python wheel + real compiled `abi3` binary wheel + PEP 660 editable
//!    install (`__editable__.*.py` `MAPPING` + `.pth` import hook) installed via `pyc pip` into a
//!    fresh PEP 405 venv, verified via `importlib.metadata` (versions + `entry_points`), executed
//!    with exact CPython 3.14 parity under `pyc --venv` (Cranelift & LLVM `-O3`) AND standalone
//!    isolated `pyc bundle --venv`, plus live PEP 660 editability verification.
//! 3. Offline-safe `.pyc_corpus/wheels/` ecosystem compatibility harness (`pyc-bench --ecosystem`):
//!    clean offline skip when absent + real multi-wheel Cranelift & LLVM `-O3` scorecard when populated.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_bench::{format_ecosystem_markdown, run_ecosystem_harness};
use pyc_linker::packaging::{
    WheelTag, parse_wheel_filename, read_zip_archive, select_best_wheel, supported_wheel_tags,
    wheel_tag_rank, write_zip_archive,
};
use pyc_source::PythonVersion;

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase40_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn cpython_bin() -> &'static str {
    if Path::new("/usr/bin/python3.14").is_file() {
        "/usr/bin/python3.14"
    } else {
        "python3"
    }
}

fn pyc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pyc-cli")
}

/// Builds a real `ZIP_DEFLATED` `.whl` file using CPython 3.14's `zipfile` module so our pure-safe
/// RFC 1951 DEFLATE reader is tested against real zlib-compressed wheels!
fn build_deflated_wheel_via_cpython(whl_path: &Path, src_tree: &Path) {
    let py = format!(
        r#"import os, zipfile
root = {root:?}
out = {out:?}
with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for base, dirs, files in os.walk(root):
        dirs.sort()
        files.sort()
        for f in files:
            full = os.path.join(base, f)
            rel = os.path.relpath(full, root).replace(os.sep, '/')
            zf.write(full, rel)
"#,
        root = src_tree.to_string_lossy(),
        out = whl_path.to_string_lossy(),
    );
    let out = match Command::new(cpython_bin()).args(["-c", &py]).output() {
        Ok(o) => o,
        Err(e) => panic!("failed to invoke cpython zipfile: {e}"),
    };
    assert!(
        out.status.success(),
        "zipfile build failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn phase40_pep425_tag_negotiation_and_deflate_zip_roundtrip() {
    let tags = supported_wheel_tags(PythonVersion::Py314, "x86_64", "linux");
    let cp314_native = WheelTag::new("cp314", "cp314", "manylinux_2_17_x86_64");
    let cp314_abi3 = WheelTag::new("cp314", "abi3", "manylinux_2_17_x86_64");
    let cp311_abi3 = WheelTag::new("cp311", "abi3", "manylinux2014_x86_64");
    let pure_py3 = WheelTag::new("py3", "none", "any");
    let win_tag = WheelTag::new("cp314", "cp314", "win_amd64");
    let mac_tag = WheelTag::new("cp314", "abi3", "macosx_14_0_arm64");

    let r_native = wheel_tag_rank(&[cp314_native], &tags);
    let r_abi3 = wheel_tag_rank(&[cp314_abi3], &tags);
    let r_abi3_old = wheel_tag_rank(&[cp311_abi3], &tags);
    let r_pure = wheel_tag_rank(&[pure_py3], &tags);
    assert!(r_native.is_some() && r_abi3.is_some() && r_abi3_old.is_some() && r_pure.is_some());
    assert!(r_native < r_abi3 && r_abi3 < r_abi3_old && r_abi3_old < r_pure);
    assert!(wheel_tag_rank(&[win_tag], &tags).is_none());
    assert!(wheel_tag_rank(&[mac_tag], &tags).is_none());

    // Compressed multi-tag wheel parsing and ranking selection.
    let parsed = match parse_wheel_filename(
        "fastmod-2.1.0-1-cp314-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    ) {
        Ok(p) => p,
        Err(e) => panic!("parse_wheel_filename failed: {e}"),
    };
    assert_eq!(parsed.distribution, "fastmod");
    assert_eq!(parsed.version, "2.1.0");
    assert_eq!(parsed.build_tag.as_deref(), Some("1"));
    assert_eq!(parsed.tags.len(), 2);

    let candidates = vec![
        PathBuf::from("/tmp/demo-1.0-cp314-cp314-win_amd64.whl"),
        PathBuf::from("/tmp/demo-1.0-py3-none-any.whl"),
        PathBuf::from("/tmp/demo-1.0-cp314-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"),
        PathBuf::from("/tmp/demo-1.0-cp314-cp314-manylinux_2_28_x86_64.whl"),
    ];
    let best = select_best_wheel(&candidates, &tags);
    assert_eq!(
        best.and_then(|p| p.file_name()).and_then(|n| n.to_str()),
        Some("demo-1.0-cp314-cp314-manylinux_2_28_x86_64.whl")
    );

    // Real RFC 1951 ZIP_DEFLATED wheel roundtrip vs CPython zipfile (tests dynamic Huffman!).
    let dir = fresh_dir("deflate");
    let tree = dir.join("tree");
    if let Err(e) = fs::create_dir_all(tree.join("pkg")) {
        panic!("mkdir failed: {e}");
    }
    let big_py = (0..200)
        .map(|i| format!("def fn_{i}(x):\n    return x * {i} + {}\n", i * 7 + 3))
        .collect::<String>();
    if let Err(e) = fs::write(tree.join("pkg/__init__.py"), &big_py) {
        panic!("write big_py failed: {e}");
    }
    let whl = dir.join("pkg-1.0-py3-none-any.whl");
    build_deflated_wheel_via_cpython(&whl, &tree);

    let raw_bytes = match fs::read(&whl) {
        Ok(b) => b,
        Err(e) => panic!("read wheel failed: {e}"),
    };
    let unpacked = match read_zip_archive(&raw_bytes) {
        Ok(u) => u,
        Err(e) => panic!("read_zip_archive failed on CPython ZIP_DEFLATED wheel: {e}"),
    };
    assert_eq!(
        unpacked.get("pkg/__init__.py").map(Vec::as_slice),
        Some(big_py.as_bytes())
    );

    // Stored writer roundtrip.
    let mut map = BTreeMap::new();
    map.insert("a/b.txt".to_owned(), b"hello world 12345".to_vec());
    let stored_bytes = write_zip_archive(&map);
    let reparsed = match read_zip_archive(&stored_bytes) {
        Ok(r) => r,
        Err(e) => panic!("stored roundtrip failed: {e}"),
    };
    assert_eq!(reparsed, map);
}

const FASTABI_C: &str = r#"
#define Py_LIMITED_API 0x030B0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyObject *fma_i64(PyObject *self, PyObject *args) {
    long long a, b, c;
    if (!PyArg_ParseTuple(args, "LLL", &a, &b, &c)) return NULL;
    return PyLong_FromLongLong(a * b + c);
}

static PyMethodDef methods[] = {
    {"fma_i64", fma_i64, METH_VARARGS, "Compute a * b + c using abi3"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT,
    "fastabi",
    "Phase 40 abi3 binary wheel test module",
    -1,
    methods
};

PyMODINIT_FUNC PyInit_fastabi(void) {
    return PyModule_Create(&moddef);
}
"#;

#[test]
fn phase40_pep517_wheel_abi3_binary_wheel_and_pep660_editable_end_to_end() {
    let dir = fresh_dir("e2e_venv");
    let venv_dir = dir.join("myvenv");

    // 1. Create fresh PEP 405 venv via `pyc pip venv`.
    let out = match Command::new(pyc_bin())
        .args(["pip", "venv", &venv_dir.to_string_lossy()])
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("pyc pip venv spawn failed: {e}"),
    };
    assert!(
        out.status.success(),
        "pyc pip venv failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Build a real ZIP_DEFLATED PEP 517 pure-Python wheel (`mymathpkg-1.2.3-py3-none-any.whl`).
    let pure_tree = dir.join("pure_tree");
    let pure_pkg = pure_tree.join("mymathpkg");
    let pure_di = pure_tree.join("mymathpkg-1.2.3.dist-info");
    if let Err(e) = fs::create_dir_all(&pure_pkg) {
        panic!("mkdir pure_pkg failed: {e}");
    }
    if let Err(e) = fs::create_dir_all(&pure_di) {
        panic!("mkdir pure_di failed: {e}");
    }
    if let Err(e) = fs::write(
        pure_pkg.join("__init__.py"),
        "def double_val(x):\n    return x * 2 + 1\n",
    ) {
        panic!("write pure pkg failed: {e}");
    }
    if let Err(e) = fs::write(
        pure_di.join("METADATA"),
        "Metadata-Version: 2.1\nName: mymathpkg\nVersion: 1.2.3\nSummary: Pure Python PEP 517 wheel\n",
    ) {
        panic!("write pure METADATA failed: {e}");
    }
    if let Err(e) = fs::write(
        pure_di.join("WHEEL"),
        "Wheel-Version: 1.0\nGenerator: pyc-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    ) {
        panic!("write pure WHEEL failed: {e}");
    }
    if let Err(e) = fs::write(
        pure_di.join("entry_points.txt"),
        "[mymath.plugins]\ndoubler = mymathpkg:double_val\n",
    ) {
        panic!("write entry_points.txt failed: {e}");
    }
    if let Err(e) = fs::write(
        pure_di.join("RECORD"),
        "mymathpkg/__init__.py,,\nmymathpkg-1.2.3.dist-info/METADATA,,\n",
    ) {
        panic!("write RECORD failed: {e}");
    }
    let pure_whl = dir.join("mymathpkg-1.2.3-py3-none-any.whl");
    build_deflated_wheel_via_cpython(&pure_whl, &pure_tree);

    // 3. Compile a REAL `abi3` binary C extension against CPython 3.14 headers and pack into a
    //    real ZIP_DEFLATED PEP 427 binary wheel (`fastabi-0.5.0-cp314-abi3-manylinux_2_17_x86_64.whl`).
    let inc_out = match Command::new(cpython_bin())
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_path('include'))",
        ])
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("sysconfig include failed: {e}"),
    };
    let cpy_inc = String::from_utf8_lossy(&inc_out.stdout).trim().to_owned();
    let c_src = dir.join("fastabi.c");
    if let Err(e) = fs::write(&c_src, FASTABI_C) {
        panic!("write fastabi.c failed: {e}");
    }
    let abi_tree = dir.join("abi_tree");
    let abi_di = abi_tree.join("fastabi-0.5.0.dist-info");
    if let Err(e) = fs::create_dir_all(&abi_di) {
        panic!("mkdir abi_di failed: {e}");
    }
    let abi_so = abi_tree.join("fastabi.abi3.so");
    let cc_out = match Command::new("cc")
        .args(["-shared", "-fPIC", "-O2", "-I", &cpy_inc])
        .arg(&c_src)
        .arg("-o")
        .arg(&abi_so)
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("cc abi3 build failed: {e}"),
    };
    assert!(
        cc_out.status.success(),
        "abi3 extension build failed:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    if let Err(e) = fs::write(
        abi_di.join("METADATA"),
        "Metadata-Version: 2.1\nName: fastabi\nVersion: 0.5.0\n",
    ) {
        panic!("write abi METADATA failed: {e}");
    }
    if let Err(e) = fs::write(
        abi_di.join("WHEEL"),
        "Wheel-Version: 1.0\nGenerator: pyc-test\nRoot-Is-Purelib: false\nTag: cp314-abi3-manylinux_2_17_x86_64\n",
    ) {
        panic!("write abi WHEEL failed: {e}");
    }
    if let Err(e) = fs::write(
        abi_di.join("RECORD"),
        "fastabi.abi3.so,,\nfastabi-0.5.0.dist-info/METADATA,,\n",
    ) {
        panic!("write abi RECORD failed: {e}");
    }
    let abi_whl = dir.join("fastabi-0.5.0-cp314-abi3-manylinux_2_17_x86_64.whl");
    build_deflated_wheel_via_cpython(&abi_whl, &abi_tree);

    // 4. Create a PEP 517/518 `src/`-layout project for PEP 660 editable install.
    let edit_proj = dir.join("editpkg_repo");
    let edit_pkg = edit_proj.join("src/editpkg");
    if let Err(e) = fs::create_dir_all(&edit_pkg) {
        panic!("mkdir edit_pkg failed: {e}");
    }
    if let Err(e) = fs::write(
        edit_proj.join("pyproject.toml"),
        "[build-system]\nrequires = [\"setuptools>=61\"]\nbuild-backend = \"setuptools.build_meta\"\n\n[project]\nname = \"editpkg\"\nversion = \"0.4.0\"\n",
    ) {
        panic!("write pyproject.toml failed: {e}");
    }
    if let Err(e) = fs::write(
        edit_pkg.join("__init__.py"),
        "TAG = 'rev1'\ndef greet(n):\n    return f'{TAG}:{n * 3}'\n",
    ) {
        panic!("write editpkg failed: {e}");
    }

    // 5. Install ALL THREE into the fresh venv via `pyc pip install`.
    let inst_out = match Command::new(pyc_bin())
        .args([
            "pip",
            "install",
            "--venv",
            &venv_dir.to_string_lossy(),
            &pure_whl.to_string_lossy(),
            &abi_whl.to_string_lossy(),
            "-e",
            &edit_proj.to_string_lossy(),
        ])
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("pyc pip install failed: {e}"),
    };
    assert!(
        inst_out.status.success(),
        "pyc pip install failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&inst_out.stdout),
        String::from_utf8_lossy(&inst_out.stderr)
    );

    // Verify `pyc pip list` & `pyc pip tags`.
    let list_out = match Command::new(pyc_bin())
        .args(["pip", "list", "--venv", &venv_dir.to_string_lossy()])
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("pyc pip list failed: {e}"),
    };
    let list_s = String::from_utf8_lossy(&list_out.stdout);
    assert!(
        list_s.contains("mymathpkg==1.2.3")
            && list_s.contains("fastabi==0.5.0")
            && list_s.contains("editpkg==0.4.0"),
        "unexpected `pyc pip list`:\n{list_s}"
    );

    let tags_out = match Command::new(pyc_bin()).args(["pip", "tags"]).output() {
        Ok(o) => o,
        Err(e) => panic!("pyc pip tags failed: {e}"),
    };
    let tags_s = String::from_utf8_lossy(&tags_out.stdout);
    assert!(
        tags_s.contains("cp314-abi3-manylinux_2_17_x86_64") && tags_s.contains("py3-none-any"),
        "unexpected `pyc pip tags`:\n{tags_s}"
    );

    // 6. Write application consuming ALL 3 packages + `importlib.metadata` + `EntryPoint.load()`.
    let app_py = dir.join("app.py");
    let app_src = r#"import importlib.metadata as md
import mymathpkg
import fastabi
import editpkg

v_pure = md.version("mymathpkg")
v_abi = md.version("fastabi")
v_edit = md.version("editpkg")
eps = [ep for ep in md.entry_points(group="mymath.plugins") if ep.name == "doubler"]
ep_fn = eps[0].load()

print(f"VERSIONS:{v_pure}|{v_abi}|{v_edit}")
print(f"PURE:{mymathpkg.double_val(10)}|{ep_fn(10)}")
print(f"ABI3:{fastabi.fma_i64(7, 6, 3)}")
print(f"EDIT:{editpkg.greet(5)}")
"#;
    if let Err(e) = fs::write(&app_py, app_src) {
        panic!("write app.py failed: {e}");
    }

    // 6a. CPython 3.14 oracle running against the exact same venv `site-packages` (executing PEP 660 `.pth`!).
    let site_pkg = venv_dir.join("lib/python3.14/site-packages");
    let cpy_cmd = format!(
        "import site, runpy; site.addsitedir({sp:?}); runpy.run_path({app:?}, run_name='__main__')",
        sp = site_pkg.to_string_lossy(),
        app = app_py.to_string_lossy(),
    );
    let cpy_out = match Command::new(cpython_bin()).args(["-c", &cpy_cmd]).output() {
        Ok(o) => o,
        Err(e) => panic!("cpython oracle failed: {e}"),
    };
    assert!(
        cpy_out.status.success(),
        "cpython oracle failed:\n{}",
        String::from_utf8_lossy(&cpy_out.stderr)
    );
    let expected = String::from_utf8_lossy(&cpy_out.stdout).into_owned();
    assert!(
        expected.contains("VERSIONS:1.2.3|0.5.0|0.4.0")
            && expected.contains("PURE:21|21")
            && expected.contains("ABI3:45")
            && expected.contains("EDIT:rev1:15"),
        "unexpected oracle output:\n{expected}"
    );

    // 6b. `pyc --venv <venv> app.py` (Cranelift drop-in Python CLI).
    let pyc_cl = match Command::new(pyc_bin())
        .args([
            "--venv",
            &venv_dir.to_string_lossy(),
            &app_py.to_string_lossy(),
        ])
        .env_remove("VIRTUAL_ENV")
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("pyc --venv run failed: {e}"),
    };
    assert!(
        pyc_cl.status.success(),
        "pyc --venv failed:\n{}",
        String::from_utf8_lossy(&pyc_cl.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&pyc_cl.stdout),
        expected,
        "pyc --venv (Cranelift) mismatch vs CPython 3.14"
    );

    // 6c. `pyc build --backend llvm --venv <venv> -o app_llvm app.py` + run (LLVM -O3).
    let llvm_bin = dir.join("app_llvm");
    let llvm_build = match Command::new(pyc_bin())
        .args([
            "build",
            "--backend",
            "llvm",
            "--venv",
            &venv_dir.to_string_lossy(),
            "-o",
            &llvm_bin.to_string_lossy(),
            &app_py.to_string_lossy(),
        ])
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("pyc build llvm failed: {e}"),
    };
    assert!(
        llvm_build.status.success(),
        "pyc build llvm failed:\n{}",
        String::from_utf8_lossy(&llvm_build.stderr)
    );
    let llvm_run = match Command::new(&llvm_bin)
        .env("VIRTUAL_ENV", &venv_dir)
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("app_llvm run failed: {e}"),
    };
    assert!(
        llvm_run.status.success(),
        "app_llvm run failed:\n{}",
        String::from_utf8_lossy(&llvm_run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&llvm_run.stdout),
        expected,
        "pyc build --backend llvm --venv mismatch vs CPython 3.14"
    );

    // 6d. `pyc bundle --venv <venv> -o app_bundle app.py`, executed from an isolated empty dir
    //     with VIRTUAL_ENV unset (proving bundled `.dist-info` + bundled `fastabi.abi3.so` + AOT modules!).
    let bundle_bin = dir.join("app_bundle");
    let bundle_build = match Command::new(pyc_bin())
        .args([
            "bundle",
            "--venv",
            &venv_dir.to_string_lossy(),
            "-o",
            &bundle_bin.to_string_lossy(),
            &app_py.to_string_lossy(),
        ])
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("pyc bundle failed: {e}"),
    };
    assert!(
        bundle_build.status.success(),
        "pyc bundle failed:\n{}",
        String::from_utf8_lossy(&bundle_build.stderr)
    );
    let isolated_cwd = fresh_dir("bundle_iso");
    let bundle_run = match Command::new(&bundle_bin)
        .current_dir(&isolated_cwd)
        .env_remove("VIRTUAL_ENV")
        .env_remove("PYC_VENV")
        .env_remove("PYTHONPATH")
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("app_bundle run failed: {e}"),
    };
    assert!(
        bundle_run.status.success(),
        "app_bundle run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bundle_run.stdout),
        String::from_utf8_lossy(&bundle_run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&bundle_run.stdout),
        expected,
        "standalone pyc bundle --venv output mismatch vs CPython 3.14"
    );

    // 7. Live PEP 660 editable check: modify `src/editpkg/__init__.py` in place without reinstalling!
    if let Err(e) = fs::write(
        edit_pkg.join("__init__.py"),
        "TAG = 'rev2_live'\ndef greet(n):\n    return f'{TAG}:{n * 4}'\n",
    ) {
        panic!("update editpkg failed: {e}");
    }
    let pyc_live = match Command::new(pyc_bin())
        .args([
            "--venv",
            &venv_dir.to_string_lossy(),
            &app_py.to_string_lossy(),
        ])
        .env_remove("VIRTUAL_ENV")
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("pyc live editable run failed: {e}"),
    };
    assert!(
        pyc_live.status.success(),
        "pyc live editable run failed:\n{}",
        String::from_utf8_lossy(&pyc_live.stderr)
    );
    assert!(
        String::from_utf8_lossy(&pyc_live.stdout).contains("EDIT:rev2_live:20"),
        "expected live PEP 660 edit to take effect, got:\n{}",
        String::from_utf8_lossy(&pyc_live.stdout)
    );
}

#[test]
fn phase40_offline_safe_corpus_ecosystem_harness() {
    // 1. Offline-safe skip when `.pyc_corpus/wheels/` does not exist.
    let missing = fresh_dir("missing_corpus").join("nonexistent_wheels");
    let rep_missing = match run_ecosystem_harness(&missing) {
        Ok(r) => r,
        Err(e) => panic!("offline ecosystem harness errored unexpectedly: {e}"),
    };
    assert!(!rep_missing.corpus_present);
    assert_eq!(rep_missing.failed_count(), 0);
    let md_missing = format_ecosystem_markdown(&rep_missing);
    assert!(
        md_missing.contains("Offline-safe skip"),
        "expected offline-safe skip note, got:\n{md_missing}"
    );

    // 2. Populated wheels directory -> verifies PEP 425 selection, unpack, Cranelift & LLVM -O3 smoke execution.
    let dir = fresh_dir("corpus_wheels");
    let wheels_dir = dir.join("wheels");
    if let Err(e) = fs::create_dir_all(&wheels_dir) {
        panic!("mkdir wheels_dir failed: {e}");
    }

    for (name, ver, code) in [
        ("alpha", "1.0.0", "VALUE = 42\n"),
        ("beta", "2.1.0", "import alpha\nVALUE = alpha.VALUE + 8\n"),
    ] {
        let tree = dir.join(format!("tree_{name}"));
        let pkg = tree.join(name);
        let di = tree.join(format!("{name}-{ver}.dist-info"));
        if let Err(e) = fs::create_dir_all(&pkg) {
            panic!("mkdir pkg failed: {e}");
        }
        if let Err(e) = fs::create_dir_all(&di) {
            panic!("mkdir di failed: {e}");
        }
        if let Err(e) = fs::write(pkg.join("__init__.py"), code) {
            panic!("write pkg failed: {e}");
        }
        if let Err(e) = fs::write(
            di.join("METADATA"),
            format!("Metadata-Version: 2.1\nName: {name}\nVersion: {ver}\n"),
        ) {
            panic!("write METADATA failed: {e}");
        }
        if let Err(e) = fs::write(
            di.join("WHEEL"),
            "Wheel-Version: 1.0\nGenerator: pyc-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        ) {
            panic!("write WHEEL failed: {e}");
        }
        let whl = wheels_dir.join(format!("{name}-{ver}-py3-none-any.whl"));
        build_deflated_wheel_via_cpython(&whl, &tree);
    }

    let rep = match run_ecosystem_harness(&wheels_dir) {
        Ok(r) => r,
        Err(e) => panic!("populated ecosystem harness failed: {e}"),
    };
    let md = format_ecosystem_markdown(&rep);
    eprintln!("[Phase 40 Ecosystem Scorecard]\n{md}");
    assert!(rep.corpus_present);
    assert_eq!(rep.results.len(), 2);
    assert_eq!(rep.passed_count(), 2, "failures:\n{md}");
    assert_eq!(rep.failed_count(), 0);
}
