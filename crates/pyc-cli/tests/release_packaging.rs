//! End-to-end verification of the staged release archive layout:
//!   `<stage>/bin/pyc` + `<stage>/lib/libpyc_runtime.{so,dylib,a,lib}`
//!
//! Runs completely outside the Cargo workspace (`current_dir = isolated_tmp`, `PYC_RT_LIB` and
//! `PYC_RT_STATIC_LIB` unset) and verifies both direct and symlinked invocation, exact `../lib/`
//! runtime resolution, `--opt-tier=2` execution, `--strict-types` diagnostics, LLVM `-O3` AOT
//! builds, and zero-shared-runtime `pyc bundle` executables.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn make_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pyc_release_pkg_{label}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        panic!("failed to create temp dir {}: {e}", dir.display());
    }
    dir
}

fn run_isolated(exe: &Path, cwd: &Path, args: &[&str]) -> Output {
    match Command::new(exe)
        .args(args)
        .current_dir(cwd)
        .env_remove("PYC_RT_LIB")
        .env_remove("PYC_RT_STATIC_LIB")
        .output()
    {
        Ok(o) => o,
        Err(e) => panic!("failed to run {} ({args:?}): {e}", exe.display()),
    }
}

fn find_built_runtime_file(filename: &str) -> PathBuf {
    let pyc_exe = PathBuf::from(env!("CARGO_BIN_EXE_pyc"));
    if let Some(dir) = pyc_exe.parent() {
        let same = dir.join(filename);
        if same.is_file() {
            return same;
        }
    }
    if let Some(ws) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        for profile in ["debug", "release"] {
            let cand = ws.join("target").join(profile).join(filename);
            if cand.is_file() {
                return cand;
            }
        }
    }
    panic!("could not locate built {filename} (run `cargo build -p pyc-runtime`)");
}

#[test]
fn staged_release_archive_works_standalone_and_via_symlink() {
    let host = pyc_sys::TargetSpec::host();
    let root = make_temp_dir("stage");
    let stage = root.join(format!("pyc-v0.1.0-{}", host.llvm_triple()));
    let bin_dir = stage.join("bin");
    let lib_dir = stage.join("lib");
    let work_dir = root.join("work");
    for d in [&bin_dir, &lib_dir, &work_dir] {
        if let Err(e) = std::fs::create_dir_all(d) {
            panic!("failed to create {}: {e}", d.display());
        }
    }

    // Stage `bin/pyc` and `lib/libpyc_runtime.*` matching the standalone release archive layout.
    let staged_pyc = bin_dir.join(format!("pyc{}", host.exe_ext()));
    if let Err(e) = std::fs::copy(env!("CARGO_BIN_EXE_pyc"), &staged_pyc) {
        panic!("failed to copy pyc binary: {e}");
    }

    let archive_name = host.runtime_lib_filename(true);
    let src_archive = find_built_runtime_file(&archive_name);
    if let Err(e) = std::fs::copy(&src_archive, lib_dir.join(&archive_name)) {
        panic!("failed to stage {archive_name}: {e}");
    }

    if host.os != pyc_sys::TargetOs::Windows {
        let shared_name = host.runtime_lib_filename(false);
        let src_shared = find_built_runtime_file(&shared_name);
        if let Err(e) = std::fs::copy(&src_shared, lib_dir.join(&shared_name)) {
            panic!("failed to stage {shared_name}: {e}");
        }
    }

    // 1. `--version` matches expected 0.1.0 release banner.
    let ver = run_isolated(&staged_pyc, &work_dir, &["--version"]);
    assert!(
        ver.status.success(),
        "pyc --version failed: {}",
        String::from_utf8_lossy(&ver.stderr)
    );
    let ver_out = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_out.contains("pyc 0.1.0"),
        "expected 'pyc 0.1.0' in version output, got: {ver_out}"
    );

    // 2. Write isolated test scripts inside `work_dir`.
    let ok_py = work_dir.join("hello.py");
    if let Err(e) = std::fs::write(
        &ok_py,
        "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\nprint(fib(10))\n",
    ) {
        panic!("failed to write hello.py: {e}");
    }
    let bad_py = work_dir.join("bad.py");
    if let Err(e) = std::fs::write(&bad_py, "x = 5\ny = 'hi'\nprint(y + x)\n") {
        panic!("failed to write bad.py: {e}");
    }

    // 3. `pyc check --strict-types` catches sure TypeError on exact line 3.
    let chk = run_isolated(
        &staged_pyc,
        &work_dir,
        &["check", "--strict-types", "bad.py"],
    );
    assert!(!chk.status.success(), "expected strict-types check to fail");
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(
        chk_err.contains("E4001") && chk_err.contains(":3:"),
        "expected E4001 at line 3, got:\n{chk_err}"
    );

    // 4. `pyc run --opt-tier=2` executes cleanly outside workspace.
    let run_out = run_isolated(&staged_pyc, &work_dir, &["run", "--opt-tier=2", "hello.py"]);
    assert!(
        run_out.status.success(),
        "staged pyc run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "55");

    // 5. `pyc build --opt-tier=2 --backend llvm` links against staged `../lib/` runtime.
    let app_name = format!("hello_app{}", host.exe_ext());
    let app_path = work_dir.join(&app_name);
    let build_out = run_isolated(
        &staged_pyc,
        &work_dir,
        &[
            "build",
            "--opt-tier=2",
            "--backend",
            "llvm",
            "hello.py",
            "-o",
            &app_name,
        ],
    );
    assert!(
        build_out.status.success(),
        "staged pyc build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let exec_app = match Command::new(&app_path).current_dir(&work_dir).output() {
        Ok(o) => o,
        Err(e) => panic!("failed to run built app: {e}"),
    };
    assert!(
        exec_app.status.success(),
        "built app failed: {}",
        String::from_utf8_lossy(&exec_app.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&exec_app.stdout).trim(), "55");

    // On Linux, verify `ldd` resolves `libpyc_runtime.so` directly from our staged `../lib/`!
    if host.os == pyc_sys::TargetOs::Linux
        && let Ok(ldd) = Command::new("ldd").arg(&app_path).output()
        && ldd.status.success()
    {
        let ldd_txt = String::from_utf8_lossy(&ldd.stdout);
        let expected_lib_dir = lib_dir.to_string_lossy();
        assert!(
            ldd_txt.contains(expected_lib_dir.as_ref()),
            "expected built app to resolve libpyc_runtime.so from staged {}, got:\n{ldd_txt}",
            lib_dir.display()
        );
    }

    // 6. `pyc bundle --opt-tier=2` builds a standalone static executable using staged `../lib/libpyc_runtime.a`.
    let bundle_name = format!("hello_bundle{}", host.exe_ext());
    let bundle_path = work_dir.join(&bundle_name);
    let bundle_out = run_isolated(
        &staged_pyc,
        &work_dir,
        &["bundle", "--opt-tier=2", "hello.py", "-o", &bundle_name],
    );
    assert!(
        bundle_out.status.success(),
        "staged pyc bundle failed: {}",
        String::from_utf8_lossy(&bundle_out.stderr)
    );
    let exec_bundle = match Command::new(&bundle_path).current_dir(&work_dir).output() {
        Ok(o) => o,
        Err(e) => panic!("failed to run bundled app: {e}"),
    };
    assert!(exec_bundle.status.success());
    assert_eq!(String::from_utf8_lossy(&exec_bundle.stdout).trim(), "55");
    if host.os == pyc_sys::TargetOs::Linux
        && let Ok(ldd) = Command::new("ldd").arg(&bundle_path).output()
        && ldd.status.success()
    {
        let ldd_txt = String::from_utf8_lossy(&ldd.stdout);
        assert!(
            !ldd_txt.contains("libpyc_runtime.so"),
            "bundled app must not depend on libpyc_runtime.so:\n{ldd_txt}"
        );
    }

    // 7. Unix symlink invocation (`<sym_dir>/pyc -> <stage>/bin/pyc`) also resolves `<stage>/lib/`!
    #[cfg(unix)]
    {
        let sym_dir = root.join("symlink_bin");
        if let Err(e) = std::fs::create_dir_all(&sym_dir) {
            panic!("failed to create symlink_bin: {e}");
        }
        let sym_pyc = sym_dir.join("pyc");
        if let Err(e) = std::os::unix::fs::symlink(&staged_pyc, &sym_pyc) {
            panic!("failed to create symlink: {e}");
        }
        let sym_run = run_isolated(&sym_pyc, &work_dir, &["run", "--opt-tier=2", "hello.py"]);
        assert!(
            sym_run.status.success(),
            "symlinked pyc run failed: {}",
            String::from_utf8_lossy(&sym_run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&sym_run.stdout).trim(), "55");
    }

    let _ = std::fs::remove_dir_all(&root);
}
