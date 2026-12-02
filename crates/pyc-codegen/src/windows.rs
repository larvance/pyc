//! Phase 43 Windows Toolchain & Cross-Compilation Sysroot Support:
//! - Declarative Windows MSVC (`lld-link` / `link.exe`) linking plans for `x86_64` and `aarch64`,
//!   including `/DEBUG` + `.pdb` emission, `/DEF:` symbol exports for `pyc_runtime.dll` / `.pyd`,
//!   and Windows SDK / UCRT library paths.
//! - Pure-safe MSVC `.def` module-definition file generator.
//! - Unified `--sysroot <dir>` cross-compilation layout resolver across Linux `aarch64`, macOS SDK,
//!   and Windows MSVC (`xwin` / WinSDK).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use pyc_sys::{TargetArch, TargetOs, TargetSpec};

/// Declarative Windows MSVC (`lld-link` / `link.exe`) link invocation plan.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct WindowsLinkPlan {
    /// Target MSVC `/MACHINE:` value (`X64` or `ARM64`).
    pub machine: &'static str,
    /// Linker driver (`lld-link` on cross hosts or `link.exe` on native MSVC).
    pub linker_program: &'static str,
    /// Ordered linker arguments.
    pub link_args: Vec<String>,
    /// Optional PDB output path when `debug_info` is enabled.
    pub pdb_path: Option<PathBuf>,
}

/// Generates a Windows MSVC module-definition (`.def`) file exporting `exported_symbols`
/// from `library_name` (e.g., `pyc_runtime.dll` or a native `.pyd` extension).
pub fn generate_msvc_def_file(library_name: &str, exported_symbols: &[&str]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "LIBRARY {library_name}");
    let _ = writeln!(out, "EXPORTS");
    let mut sorted: Vec<&str> = exported_symbols.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    for sym in sorted {
        if !sym.trim().is_empty() {
            let _ = writeln!(out, "    {sym}");
        }
    }
    out
}

/// Constructs a complete Windows MSVC (`lld-link` / `link.exe`) linking plan for `target`.
#[allow(clippy::too_many_arguments)]
pub fn build_windows_link_plan(
    target: TargetSpec,
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
    debug_info: bool,
    sysroot: Option<&Path>,
    def_file: Option<&Path>,
) -> Result<WindowsLinkPlan, String> {
    if target.os != TargetOs::Windows {
        return Err(format!(
            "build_windows_link_plan requires a Windows target, got '{}'",
            target.llvm_triple()
        ));
    }

    let (machine, sdk_arch) = match target.arch {
        TargetArch::X86_64 => ("X64", "x64"),
        TargetArch::AArch64 => ("ARM64", "arm64"),
    };

    let linker_program = if cfg!(target_os = "windows") {
        "link.exe"
    } else {
        "lld-link"
    };

    let mut link_args = vec![
        "/NOLOGO".to_owned(),
        format!("/MACHINE:{machine}"),
        "/SUBSYSTEM:CONSOLE".to_owned(),
        format!("/OUT:{}", output_exe.display()),
    ];

    if let Some(root) = sysroot {
        link_args.push(format!("/LIBPATH:{}", root.join("lib").display()));
        link_args.push(format!(
            "/LIBPATH:{}",
            root.join("crt").join("lib").join(sdk_arch).display()
        ));
        link_args.push(format!(
            "/LIBPATH:{}",
            root.join("sdk")
                .join("lib")
                .join("ucrt")
                .join(sdk_arch)
                .display()
        ));
        link_args.push(format!(
            "/LIBPATH:{}",
            root.join("sdk")
                .join("lib")
                .join("um")
                .join(sdk_arch)
                .display()
        ));
    }

    let pdb_path = if debug_info {
        let pdb = output_exe.with_extension("pdb");
        link_args.push("/DEBUG".to_owned());
        link_args.push(format!("/PDB:{}", pdb.display()));
        Some(pdb)
    } else {
        None
    };

    if export_dynamic {
        if let Some(def) = def_file {
            link_args.push(format!("/DEF:{}", def.display()));
        } else {
            // Preserve export table even without an explicit .def file.
            link_args.push("/EXPORT:pyc_rt_init".to_owned());
        }
    }

    for p in object_paths {
        link_args.push(p.display().to_string());
    }
    link_args.push(runtime_lib.display().to_string());

    for sys_lib in [
        "ws2_32.lib",
        "bcrypt.lib",
        "userenv.lib",
        "advapi32.lib",
        "ntdll.lib",
        "kernel32.lib",
        "msvcrt.lib",
    ] {
        link_args.push(sys_lib.to_owned());
    }

    Ok(WindowsLinkPlan {
        machine,
        linker_program,
        link_args,
        pdb_path,
    })
}

/// Cross-compilation sysroot layout resolved from `--sysroot <dir>` for any target OS/arch.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct CrossSysrootPlan {
    pub target: TargetSpec,
    pub sysroot: PathBuf,
    pub clang_flags: Vec<String>,
    pub runtime_lib_candidates: Vec<PathBuf>,
}

/// Resolves compiler & linker sysroot flags and target runtime library search paths for `--sysroot`.
pub fn build_cross_sysroot_plan(target: TargetSpec, sysroot: &Path) -> CrossSysrootPlan {
    let mut clang_flags = vec![format!("--target={}", target.llvm_triple())];
    match target.os {
        TargetOs::Linux => {
            clang_flags.push(format!("--sysroot={}", sysroot.display()));
            clang_flags.push("-fuse-ld=lld".to_owned());
        }
        TargetOs::MacOs => {
            clang_flags.push("-isysroot".to_owned());
            clang_flags.push(sysroot.display().to_string());
        }
        TargetOs::Windows => {
            clang_flags.push(format!("/winsysroot:{}", sysroot.display()));
        }
    }

    let shared = target.runtime_lib_filename(false);
    let archive = target.runtime_lib_filename(true);
    let triple = target.llvm_triple();
    let runtime_lib_candidates = vec![
        sysroot.join("lib").join(&archive),
        sysroot.join("lib").join(&shared),
        sysroot.join(triple).join("lib").join(&archive),
        sysroot.join(triple).join("lib").join(&shared),
    ];

    CrossSysrootPlan {
        target,
        sysroot: sysroot.to_path_buf(),
        clang_flags,
        runtime_lib_candidates,
    }
}
