//! Phase 43 Grand Verification Test:
//! Windows (`x86_64-pc-windows-msvc` & `aarch64-pc-windows-msvc`) Support & Cross-Compilation Sysroots.
//!
//! Verifies:
//! 1. Cross-target COFF `.obj` emission across BOTH `x86_64-pc-windows-msvc` and
//!    `aarch64-pc-windows-msvc` on BOTH Cranelift and LLVM `-O3` (including genuine Windows
//!    CodeView `.debug$S` sections emitted by LLVM `-g -gcodeview`).
//! 2. Byte-for-byte CPython 3.14 parity for `import ntpath` (`splitroot`, `splitdrive`, `split`,
//!    `dirname`, `basename`, `join`, `normpath`, `normcase`, `splitext`, `isabs`, constants) on
//!    BOTH Cranelift and LLVM `-O3`.
//! 3. Windows MSVC `.def` export table generation, `lld-link`/`link.exe` plans (`/MACHINE:X64`,
//!    `/MACHINE:ARM64`, `/DEBUG`, `/PDB:`, `/DEF:`, `/LIBPATH:`), and multi-OS `--sysroot` layout.

use std::path::{Path, PathBuf};
use std::process::Command;

use object::{Architecture, BinaryFormat, Object, ObjectSection, ObjectSymbol};
use pyc_codegen::{
    AotOptions, CodegenBackend, build_cross_sysroot_plan, build_executable_from_bytes,
    build_windows_link_plan, compile_main_object_with_backend,
    compile_sub_module_object_with_backend, frontend_to_ir, generate_msvc_def_file,
};
use pyc_source::PythonVersion;
use pyc_sys::{ObjectFormat, TargetSpec};

fn make_temp_dir(label: &str) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(format!(
        "pyc_grand43_{label}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create temp dir {}: {e}", dir.display()))?;
    Ok(dir)
}

fn sample_win_source() -> &'static [u8] {
    b"\
def win_compute(n: int) -> int:
    total = 0
    for i in range(n):
        total += (i * 3) ^ (i >> 1)
    return total

print(win_compute(128))
"
}

fn verify_coff_object(
    bytes: &[u8],
    expected_arch: Architecture,
    expect_main: bool,
    expect_codeview: bool,
    label: &str,
) -> Result<usize, String> {
    let parsed = object::File::parse(bytes)
        .map_err(|e| format!("[{label}] failed to parse COFF object: {e}"))?;
    assert_eq!(
        parsed.format(),
        BinaryFormat::Coff,
        "[{label}] expected COFF format"
    );
    assert_eq!(
        parsed.architecture(),
        expected_arch,
        "[{label}] unexpected COFF architecture"
    );
    let text_sec = parsed
        .section_by_name(".text")
        .ok_or_else(|| format!("[{label}] missing .text section"))?;
    let text_data = text_sec
        .data()
        .map_err(|e| format!("[{label}] failed reading .text data: {e}"))?;
    assert!(!text_data.is_empty(), "[{label}] .text section is empty");

    let has_main = parsed
        .symbols()
        .any(|s| s.name().is_ok_and(|n| n == "main") && s.is_definition());
    if expect_main {
        assert!(has_main, "[{label}] missing defined `main` symbol");
    } else {
        assert!(!has_main, "[{label}] sub-module must not define `main`");
    }

    if expect_codeview {
        let has_cv = parsed
            .sections()
            .any(|s| s.name().is_ok_and(|n| n == ".debug$S" || n == ".debug$T"));
        assert!(
            has_cv,
            "[{label}] missing CodeView `.debug$S`/`.debug$T` section for LLVM -g on Windows"
        );
    }

    Ok(text_data.len())
}

#[test]
fn phase43_windows_coff_and_codeview_both_arches_and_backends() -> Result<(), String> {
    let py_src = sample_win_source();
    let src_path = PathBuf::from("win_demo.py");

    let targets = [
        ("x86_64-pc-windows-msvc", Architecture::X86_64),
        ("aarch64-pc-windows-msvc", Architecture::Aarch64),
    ];
    let backends = [
        ("cranelift", CodegenBackend::Cranelift, false),
        ("llvm", CodegenBackend::Llvm, true),
    ];

    for (triple, arch) in targets {
        for (bname, backend, expect_cv) in backends {
            let label = format!("{triple}/{bname}");
            let opts = AotOptions {
                backend,
                debug_info: true,
                source_path: Some(src_path.clone()),
                target_triple: Some(triple.to_owned()),
                ..AotOptions::default()
            };
            let ir = frontend_to_ir("win_demo", py_src, opts.clone())?;
            let main_obj = compile_main_object_with_backend(&ir, "win_demo.py", "", &[], &opts)?;
            let text_len = verify_coff_object(
                &main_obj.object_bytes,
                arch,
                true,
                expect_cv,
                &format!("{label}/main"),
            )?;

            let sub_obj = compile_sub_module_object_with_backend(&ir, "win_sub_", 0, &opts, false)?;
            verify_coff_object(
                &sub_obj.object_bytes,
                arch,
                false,
                expect_cv,
                &format!("{label}/sub"),
            )?;

            eprintln!(
                "[phase43] {label}: main={}B (.text={}B, codeview={expect_cv}), sub={}B",
                main_obj.object_bytes.len(),
                text_len,
                sub_obj.object_bytes.len()
            );
        }
    }

    Ok(())
}

#[test]
fn phase43_ntpath_cpython314_parity_both_backends() -> Result<(), String> {
    let py_src = br#"
import ntpath

print("CONSTS", ntpath.sep, ntpath.altsep, ntpath.extsep, ntpath.pathsep, ntpath.devnull, ntpath.curdir, ntpath.pardir)

paths = [
    r"C:\foo\bar",
    r"C:foo\bar",
    r"\\server\share\dir\file.txt",
    r"\\server\share",
    r"\\?\C:\dir",
    r"/a/b",
    r"\a\b",
    r"foo\bar",
    "",
]
for p in paths:
    print("SR", repr(p), repr(ntpath.splitroot(p)))
    print("SD", repr(p), repr(ntpath.splitdrive(p)))
    print("SP", repr(p), repr(ntpath.split(p)))
    print("DN", repr(p), repr(ntpath.dirname(p)), repr(ntpath.basename(p)))
    print("NP", repr(p), repr(ntpath.normpath(p)))
    print("NC", repr(p), repr(ntpath.normcase(p)))
    print("IA", repr(p), ntpath.isabs(p))

joins = [
    (r"C:\a", "b", "c.txt"),
    (r"C:\a", r"D:\b"),
    ("a", r"\b", "c"),
    ("C:", "a", "b"),
    (r"\\srv\sh", "dir", "f.py"),
    (r"a\b", r"c/d"),
]
for parts in joins:
    print("JN", repr(parts), repr(ntpath.join(*parts)))

norms = [
    r"C:\a\..\b\.\c",
    r"a\b\..\..\c",
    r"..\a\b",
    r"C:\..\..\a",
    r"a/b//c/",
    r"\\srv\sh\a\..\b",
    "",
    ".",
]
for p in norms:
    print("N2", repr(p), repr(ntpath.normpath(p)))

exts = [
    r"C:\Foo\Bar.Tar.Gz",
    r"C:\dir\.bashrc",
    r"C:\dir.v1\file",
    r"C:\a\..",
]
for p in exts:
    print("EX", repr(p), repr(ntpath.splitext(p)))
"#;

    let dir = make_temp_dir("ntpath_parity")?;
    let script = dir.join("test_ntpath.py");
    std::fs::write(&script, py_src)
        .map_err(|e| format!("failed to write ntpath test script: {e}"))?;

    let py_out = Command::new("/usr/bin/python3.14")
        .arg(&script)
        .output()
        .map_err(|e| format!("failed to run CPython 3.14: {e}"))?;
    assert!(
        py_out.status.success(),
        "CPython 3.14 failed: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );
    let expected = String::from_utf8_lossy(&py_out.stdout).into_owned();

    for (label, backend) in [
        ("cranelift", CodegenBackend::Cranelift),
        ("llvm", CodegenBackend::Llvm),
    ] {
        let exe = dir.join(format!("ntpath_{label}"));
        let opts = AotOptions {
            backend,
            source_path: Some(script.clone()),
            ..AotOptions::default()
        };
        build_executable_from_bytes("test_ntpath", py_src, &exe, opts)?;
        let out = Command::new(&exe)
            .output()
            .map_err(|e| format!("[{label}] failed to run ntpath exe: {e}"))?;
        assert!(
            out.status.success(),
            "[{label}] exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let got = String::from_utf8_lossy(&out.stdout);
        assert_eq!(
            got, expected,
            "[{label}] ntpath stdout mismatch vs CPython 3.14"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn phase43_windows_link_plan_def_and_cross_sysroots() -> Result<(), String> {
    let win_x64 = TargetSpec::parse("x86_64-pc-windows-msvc")?;
    let win_arm = TargetSpec::parse("aarch64-pc-windows-msvc")?;
    assert_eq!(win_x64.object_format(), ObjectFormat::Coff);
    assert_eq!(
        win_x64.python_ext_suffix(PythonVersion::Py314),
        ".cp314-win_amd64.pyd"
    );
    assert_eq!(
        win_arm.python_ext_suffix(PythonVersion::Py314),
        ".cp314-win_arm64.pyd"
    );
    assert_eq!(win_x64.python_abi3_suffix(), ".pyd");

    let def_text = generate_msvc_def_file(
        "pyc_runtime.dll",
        &[
            "pyc_rt_init",
            "pyc_PyModule_Create2",
            "pyc_rt_init",
            "pyc_PyLong_FromLong",
        ],
    );
    assert!(def_text.starts_with("LIBRARY pyc_runtime.dll\nEXPORTS\n"));
    assert_eq!(def_text.matches("pyc_rt_init").count(), 1);
    assert!(def_text.contains("    pyc_PyModule_Create2\n"));
    assert!(def_text.contains("    pyc_PyLong_FromLong\n"));

    let obj = Path::new("app.obj");
    let rt = Path::new("pyc_runtime.lib");
    let exe = Path::new("app.exe");
    let sysroot = Path::new("/opt/xwin");
    let def_p = Path::new("pyc_runtime.def");

    let plan_x64 = build_windows_link_plan(
        win_x64,
        &[obj],
        rt,
        exe,
        true,
        true,
        Some(sysroot),
        Some(def_p),
    )?;
    assert_eq!(plan_x64.machine, "X64");
    assert!(plan_x64.link_args.iter().any(|a| a == "/MACHINE:X64"));
    assert!(plan_x64.link_args.iter().any(|a| a == "/DEBUG"));
    assert!(plan_x64.link_args.iter().any(|a| a == "/PDB:app.pdb"));
    assert!(
        plan_x64
            .link_args
            .iter()
            .any(|a| a == "/DEF:pyc_runtime.def")
    );
    assert!(
        plan_x64
            .link_args
            .iter()
            .any(|a| a.contains("ucrt") && a.contains("x64"))
    );
    assert!(plan_x64.link_args.iter().any(|a| a == "ws2_32.lib"));
    assert!(plan_x64.link_args.iter().any(|a| a == "bcrypt.lib"));
    assert_eq!(plan_x64.pdb_path, Some(PathBuf::from("app.pdb")));

    let plan_arm =
        build_windows_link_plan(win_arm, &[obj], rt, exe, false, false, Some(sysroot), None)?;
    assert_eq!(plan_arm.machine, "ARM64");
    assert!(plan_arm.link_args.iter().any(|a| a == "/MACHINE:ARM64"));
    assert!(
        plan_arm
            .link_args
            .iter()
            .any(|a| a.contains("ucrt") && a.contains("arm64"))
    );
    assert!(plan_arm.pdb_path.is_none());

    // Reject non-Windows target cleanly.
    assert!(
        build_windows_link_plan(
            TargetSpec::LINUX_X86_64_GNU,
            &[obj],
            rt,
            exe,
            false,
            false,
            None,
            None,
        )
        .is_err()
    );

    // Cross-compilation sysroot plans for Linux aarch64, macOS arm64, and Windows x64.
    let linux_sr = build_cross_sysroot_plan(
        TargetSpec::LINUX_AARCH64_GNU,
        Path::new("/opt/sysroots/aarch64-linux"),
    );
    assert!(
        linux_sr
            .clang_flags
            .iter()
            .any(|f| f.starts_with("--sysroot="))
    );
    assert!(
        linux_sr
            .runtime_lib_candidates
            .iter()
            .any(|p| p.ends_with("libpyc_runtime.a"))
    );

    let mac_sr =
        build_cross_sysroot_plan(TargetSpec::MACOS_AARCH64, Path::new("/opt/MacOSX15.sdk"));
    assert!(mac_sr.clang_flags.windows(2).any(|w| w[0] == "-isysroot"));
    assert!(
        mac_sr
            .runtime_lib_candidates
            .iter()
            .any(|p| p.ends_with("libpyc_runtime.dylib"))
    );

    let win_sr = build_cross_sysroot_plan(win_x64, Path::new("/opt/xwin"));
    assert!(
        win_sr
            .clang_flags
            .iter()
            .any(|f| f.starts_with("/winsysroot:"))
    );
    assert!(
        win_sr
            .runtime_lib_candidates
            .iter()
            .any(|p| p.ends_with("pyc_runtime.lib"))
    );

    Ok(())
}
