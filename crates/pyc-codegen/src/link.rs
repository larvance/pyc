//! Runtime library discovery, fast-linker selection (`mold` / `lld` / `cc`), and executable linking.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::{AotOptions, BuildReport, compile_main_object_with_backend, frontend_to_ir};

fn search_runtime_in_exe_dirs(exe_dirs: &[PathBuf], names: &[&str]) -> Option<PathBuf> {
    for dir in exe_dirs {
        let mut search_dirs: Vec<PathBuf> = vec![dir.clone()];
        if let Some(parent) = dir.parent() {
            search_dirs.push(parent.join("lib"));
            search_dirs.push(parent.join("lib64"));
            search_dirs.push(parent.to_path_buf());
        }
        for sdir in search_dirs {
            for &lib_name in names {
                let candidate = sdir.join(lib_name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn search_runtime_lib(names: &[&str], env_var: &str) -> Result<PathBuf, String> {
    // 1. Explicit override via env var.
    if let Ok(explicit) = std::env::var(env_var) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Ok(p);
        }
    }

    // 2. Relative to the running binary and its canonicalized symlink target:
    //    `<exe_dir>/`, `<exe_dir>/../lib/` (standard release tarball layout),
    //    `<exe_dir>/../lib64/`, and `<exe_dir>/../` (Cargo `target/*/deps/`).
    let mut exe_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(canon) = std::fs::canonicalize(&exe)
            && let Some(dir) = canon.parent()
        {
            exe_dirs.push(dir.to_path_buf());
        }
        if let Some(dir) = exe.parent()
            && !exe_dirs.iter().any(|existing| existing == dir)
        {
            exe_dirs.push(dir.to_path_buf());
        }
    }
    if let Some(found) = search_runtime_in_exe_dirs(&exe_dirs, names) {
        return Ok(found);
    }

    // 3. Local workspace target directories relative to cwd (and `CARGO_MANIFEST_DIR` in debug
    //    builds only so release binaries never embed the builder's filesystem path).
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    #[cfg(debug_assertions)]
    if let Some(ws) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        roots.push(ws.to_path_buf());
    }
    for root in roots {
        for profile in ["release", "debug"] {
            for &lib_name in names {
                let candidate = root.join("target").join(profile).join(lib_name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    Err(format!(
        "could not locate {} (expected in ../lib/ next to `pyc`, build with `cargo build -p pyc-runtime`, or set {env_var})",
        names.join(" or ")
    ))
}

/// Locates the host runtime library for standard AOT builds (`libpyc_runtime.so`/`.dylib` on
/// POSIX with static fallback; `pyc_runtime.lib` or `pyc_runtime.dll.lib` on Windows MSVC).
pub fn find_runtime_staticlib() -> Result<PathBuf, String> {
    let host = pyc_sys::TargetSpec::host();
    if host.os == pyc_sys::TargetOs::Windows {
        let archive = host.runtime_lib_filename(true);
        let names = [archive.as_str(), "pyc_runtime.dll.lib"];
        return search_runtime_lib(&names, "PYC_RT_LIB");
    }
    let shared = host.runtime_lib_filename(false);
    let archive = host.runtime_lib_filename(true);
    let names = [shared.as_str(), archive.as_str()];
    search_runtime_lib(&names, "PYC_RT_LIB")
}

/// Strictly locates the host static archive (`libpyc_runtime.a` / `pyc_runtime.lib`) for self-contained
/// `pyc bundle` binaries with zero shared runtime dependency.
pub fn find_runtime_static_archive() -> Result<PathBuf, String> {
    let host = pyc_sys::TargetSpec::host();
    let archive = host.runtime_lib_filename(true);
    let names = [archive.as_str()];
    search_runtime_lib(&names, "PYC_RT_STATIC_LIB")
}

fn find_exe_in_path(names: &[&str]) -> bool {
    let Ok(path_env) = std::env::var("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_env) {
        for &name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return true;
            }
        }
    }
    false
}

/// Detects the fastest available linker (`mold` -> `lld` -> `None` for system `cc` default).
/// Honors the `PYC_LINKER` environment override (`mold`, `lld`, `ld`/`default`/`bfd`).
pub fn detect_fast_linker() -> Option<&'static str> {
    if let Ok(raw) = std::env::var("PYC_LINKER") {
        let norm = raw.trim().to_ascii_lowercase();
        return match norm.as_str() {
            "mold" => Some("mold"),
            "lld" | "ld.lld" => Some("lld"),
            "ld" | "bfd" | "default" | "none" => None,
            _ => None,
        };
    }
    static DETECTED: OnceLock<Option<&'static str>> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        if find_exe_in_path(&["mold", "ld.mold"]) {
            Some("mold")
        } else if find_exe_in_path(&["ld.lld", "lld"]) {
            Some("lld")
        } else {
            None
        }
    })
}

/// Returns the human-readable linker selected by [`detect_fast_linker`] (`"mold"`, `"lld"`, or `"default"`).
pub fn detected_linker_name() -> &'static str {
    detect_fast_linker().unwrap_or("default")
}

/// Links one or more compiled native object files against the runtime library into a standalone executable.
pub fn link_objects(
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
) -> Result<(), String> {
    link_objects_with_options(object_paths, runtime_lib, output_exe, false)
}

fn invoke_windows_link(
    host: pyc_sys::TargetSpec,
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
    reproducible: bool,
) -> Result<(), String> {
    let mut plan = crate::windows::build_windows_link_plan(
        host,
        object_paths,
        runtime_lib,
        output_exe,
        export_dynamic,
        false,
        None,
        None,
    )?;
    if reproducible {
        plan.link_args.push("/BREPRO".to_owned());
    }
    let out = match Command::new(plan.linker_program)
        .args(&plan.link_args)
        .output()
    {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Command::new("lld-link")
            .args(&plan.link_args)
            .output()
            .map_err(|e2| {
                format!(
                    "failed to invoke Windows linker `{}` ({e}) or fallback `lld-link` ({e2})",
                    plan.linker_program
                )
            })?,
        Err(e) => {
            return Err(format!(
                "failed to invoke Windows linker `{}`: {e}",
                plan.linker_program
            ));
        }
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "Windows linker failed (status {}):\n{stdout}{stderr}",
            out.status
        ));
    }
    Ok(())
}

fn invoke_cc_link(
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
    reproducible: bool,
    fuse_ld: Option<&str>,
) -> Result<std::process::Output, String> {
    let host = pyc_sys::TargetSpec::host();
    let mut cmd = Command::new("cc");
    if let Some(ld) = fuse_ld {
        cmd.arg(format!("-fuse-ld={ld}"));
    }
    for p in object_paths {
        cmd.arg(p);
    }
    cmd.arg(runtime_lib);
    if runtime_lib
        .extension()
        .is_some_and(|e| e == host.shared_lib_ext())
        && let Some(parent) = runtime_lib.parent()
    {
        for flag in host.linker_rpath_flags(&parent.display().to_string()) {
            cmd.arg(flag);
        }
    }
    if export_dynamic {
        for flag in host.linker_export_dynamic_flags() {
            cmd.arg(flag);
        }
    }
    if reproducible && host.os == pyc_sys::TargetOs::Linux {
        cmd.arg("-Wl,--build-id=none");
    }
    cmd.arg("-o").arg(output_exe);
    match host.os {
        pyc_sys::TargetOs::Linux => {
            cmd.arg("-lm").arg("-lpthread").arg("-ldl");
        }
        pyc_sys::TargetOs::MacOs => {
            cmd.arg("-lm").arg("-lpthread");
        }
        pyc_sys::TargetOs::Windows => {}
    }
    cmd.output()
        .map_err(|e| format!("failed to invoke system linker `cc`: {e}"))
}

fn ad_hoc_codesign_macos_arm64(host: pyc_sys::TargetSpec, output_exe: &Path) {
    if host.os == pyc_sys::TargetOs::MacOs && host.arch == pyc_sys::TargetArch::AArch64 {
        let _ = Command::new("codesign")
            .args(["--force", "--sign", "-"])
            .arg(output_exe)
            .output();
    }
}

/// Links compiled object files with optional symbol export (`export_dynamic`) and optional
/// deterministic linking (`reproducible`: strips linker build-id variance).
pub fn link_objects_ex(
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
    reproducible: bool,
) -> Result<(), String> {
    let host = pyc_sys::TargetSpec::host();
    if host.os == pyc_sys::TargetOs::Windows {
        return invoke_windows_link(
            host,
            object_paths,
            runtime_lib,
            output_exe,
            export_dynamic,
            reproducible,
        );
    }
    if let Some(fast_ld) = detect_fast_linker() {
        let out = invoke_cc_link(
            object_paths,
            runtime_lib,
            output_exe,
            export_dynamic,
            reproducible,
            Some(fast_ld),
        )?;
        if out.status.success() {
            ad_hoc_codesign_macos_arm64(host, output_exe);
            return Ok(());
        }
        // Gracefully fall back to system default linker if `-fuse-ld=<fast_ld>` is unsupported by `cc`.
    }
    let out = invoke_cc_link(
        object_paths,
        runtime_lib,
        output_exe,
        export_dynamic,
        reproducible,
        None,
    )?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("linker failed (status {}):\n{stderr}", out.status));
    }
    ad_hoc_codesign_macos_arm64(host, output_exe);
    Ok(())
}

/// Links compiled ELF `.o` files with optional `-Wl,--export-dynamic` (for static bundled executables
/// that may still `dlopen` clean-room `pyc-capi` native extensions at runtime) and automatic
/// fast-linker selection (`mold` -> `lld` -> `cc` fallback).
pub fn link_objects_with_options(
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
) -> Result<(), String> {
    link_objects_ex(object_paths, runtime_lib, output_exe, export_dynamic, false)
}

/// Links compiled ELF object bytes against `libpyc_runtime.{so,a}` into a standalone native executable.
pub fn link_executable(
    object_bytes: &[u8],
    runtime_lib: &Path,
    output_exe: &Path,
) -> Result<(), String> {
    let obj_path = output_exe.with_extension("pyc.o");
    std::fs::write(&obj_path, object_bytes)
        .map_err(|e| format!("failed to write object file {}: {e}", obj_path.display()))?;
    let res = link_objects(&[obj_path.as_path()], runtime_lib, output_exe);
    let _ = std::fs::remove_file(&obj_path);
    res
}

/// End-to-end AOT compilation from Python source bytes to a standalone native ELF executable!
pub fn build_executable_from_bytes(
    module_name: &str,
    source_bytes: &[u8],
    output_exe: &Path,
    mut options: AotOptions,
) -> Result<BuildReport, String> {
    if options.reproducible
        && let Some(ref sp) = options.source_path
        && let Some(fname) = sp.file_name()
    {
        options.source_path = Some(PathBuf::from(fname));
    }
    let ir = frontend_to_ir(module_name, source_bytes, options.clone())?;
    let compiled = compile_main_object_with_backend(&ir, "", "", &[], &options)?;
    let rt_lib = find_runtime_staticlib()?;
    let obj_path = output_exe.with_extension("pyc.o");
    std::fs::write(&obj_path, &compiled.object_bytes)
        .map_err(|e| format!("failed to write object file {}: {e}", obj_path.display()))?;
    let res = link_objects_ex(
        &[obj_path.as_path()],
        &rt_lib,
        output_exe,
        false,
        options.reproducible,
    );
    let _ = std::fs::remove_file(&obj_path);
    res?;
    Ok(BuildReport {
        ir,
        clif_ir: compiled.clif_ir,
        exe_path: output_exe.to_path_buf(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_runtime_in_exe_dirs_supports_release_tarball_layout() {
        let root = std::env::temp_dir().join(format!("pyc_rt_search_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let bin_dir = root.join("bin");
        let lib_dir = root.join("lib");
        if let Err(e) = std::fs::create_dir_all(&bin_dir) {
            panic!("failed to create bin dir: {e}");
        }
        if let Err(e) = std::fs::create_dir_all(&lib_dir) {
            panic!("failed to create lib dir: {e}");
        }
        let shared = lib_dir.join("libpyc_runtime.so");
        let archive = lib_dir.join("libpyc_runtime.a");
        if let Err(e) = std::fs::write(&shared, b"stub-so") {
            panic!("failed to write stub so: {e}");
        }
        if let Err(e) = std::fs::write(&archive, b"stub-a") {
            panic!("failed to write stub a: {e}");
        }

        let got_shared = search_runtime_in_exe_dirs(
            std::slice::from_ref(&bin_dir),
            &["libpyc_runtime.so", "libpyc_runtime.a"],
        );
        assert_eq!(got_shared.as_deref(), Some(shared.as_path()));

        let got_archive =
            search_runtime_in_exe_dirs(std::slice::from_ref(&bin_dir), &["libpyc_runtime.a"]);
        assert_eq!(got_archive.as_deref(), Some(archive.as_path()));

        let _ = std::fs::remove_dir_all(&root);
    }
}
