//! Phase 41 Grand Verification Test:
//! `pyc-sys` Platform Abstraction Layer & Linux `aarch64` Cross-Target Verification.
//!
//! Verifies:
//! 1. Complete `pyc_sys::TargetSpec` metadata across all 8 Linux/macOS/Windows targets,
//!    portable RAII `DynamicLib` symbol loading, and ZERO hardcoded `"x86_64-unknown-linux-gnu"`
//!    triples remaining outside `pyc-sys` in compiler `src/` crates.
//! 2. Cross-target `aarch64-unknown-linux-gnu` ELF `.o` + DWARF v4 (`.debug_info`, `.debug_line`)
//!    emission on BOTH Cranelift and LLVM `-O3`, verified via `object::File::parse` and `readelf`.
//! 3. Genuine ARM64 assembly + NEON SIMD vectorization emitted by LLVM `-O3` for
//!    `aarch64-unknown-linux-gnu`, plus host `x86_64` execution parity regression on both backends.

use std::path::{Path, PathBuf};
use std::process::Command;

use object::{Architecture, BinaryFormat, Object, ObjectSection, ObjectSymbol};
use pyc_codegen::{
    AotOptions, CodegenBackend, LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig,
    build_executable_from_bytes, compile_main_object_with_backend,
    compile_sub_module_object_with_backend, emit_llvm_stage, frontend_to_ir,
};
use pyc_source::PythonVersion;
use pyc_sys::{DynamicLib, ObjectFormat, TargetArch, TargetOs, TargetSpec};

fn make_temp_dir(label: &str) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(format!(
        "pyc_grand41_{label}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create temp dir {}: {e}", dir.display()))?;
    Ok(dir)
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let p = entry.path();
        if p.is_dir() {
            collect_rs_files(&p, out)?;
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
    Ok(())
}

#[test]
fn phase41_pyc_sys_target_spec_and_no_hardcoded_triples() -> Result<(), String> {
    let host = TargetSpec::host();
    assert!(host.is_host(), "host target must report is_host() == true");
    assert_eq!(
        TargetSpec::resolve(None)?,
        host,
        "resolve(None) must match TargetSpec::host()"
    );

    // Verify all 8 canonical targets + aliases roundtrip cleanly.
    let all = TargetSpec::all_supported();
    assert_eq!(all.len(), 8, "expected 8 supported targets");
    for spec in all {
        let parsed = TargetSpec::parse(spec.llvm_triple())?;
        assert_eq!(
            parsed,
            *spec,
            "roundtrip mismatch for {}",
            spec.llvm_triple()
        );
    }

    let arm_linux = TargetSpec::parse("arm64-linux")?;
    assert_eq!(arm_linux.arch, TargetArch::AArch64);
    assert_eq!(arm_linux.os, TargetOs::Linux);
    assert_eq!(arm_linux.llvm_triple(), "aarch64-unknown-linux-gnu");
    assert_eq!(arm_linux.object_format(), ObjectFormat::Elf);
    assert_eq!(arm_linux.symbol_prefix(), "");
    assert_eq!(arm_linux.shared_lib_ext(), "so");
    assert_eq!(arm_linux.runtime_lib_filename(false), "libpyc_runtime.so");
    assert_eq!(arm_linux.runtime_lib_filename(true), "libpyc_runtime.a");
    assert_eq!(
        arm_linux.python_ext_suffix(PythonVersion::Py314),
        ".cpython-314-aarch64-linux-gnu.so"
    );
    assert_eq!(arm_linux.python_abi3_suffix(), ".abi3.so");

    let mac_arm = TargetSpec::parse("darwin-arm64")?;
    assert_eq!(mac_arm.llvm_triple(), "aarch64-apple-darwin");
    assert_eq!(mac_arm.object_format(), ObjectFormat::MachO);
    assert_eq!(mac_arm.symbol_prefix(), "_");
    assert_eq!(mac_arm.shared_lib_ext(), "dylib");
    assert_eq!(mac_arm.runtime_lib_filename(false), "libpyc_runtime.dylib");
    assert_eq!(
        mac_arm.python_ext_suffix(PythonVersion::Py314),
        ".cpython-314-darwin.so"
    );
    assert!(
        mac_arm
            .linker_export_dynamic_flags()
            .iter()
            .any(|f| f == "-Wl,-export_dynamic")
    );
    assert!(
        mac_arm
            .linker_rpath_flags("/opt/pyc")
            .iter()
            .any(|f| f.contains("@loader_path"))
    );

    let win64 = TargetSpec::parse("win64")?;
    assert_eq!(win64.llvm_triple(), "x86_64-pc-windows-msvc");
    assert_eq!(win64.object_format(), ObjectFormat::Coff);
    assert_eq!(win64.shared_lib_ext(), "dll");
    assert_eq!(win64.static_lib_ext(), "lib");
    assert_eq!(win64.exe_ext(), ".exe");
    assert_eq!(win64.obj_ext(), "obj");
    assert_eq!(win64.runtime_lib_filename(false), "pyc_runtime.dll");
    assert_eq!(win64.runtime_lib_filename(true), "pyc_runtime.lib");
    assert_eq!(
        win64.python_ext_suffix(PythonVersion::Py314),
        ".cp314-win_amd64.pyd"
    );

    assert!(TargetSpec::parse("riscv128-unknown-plan9").is_err());

    // Portable RAII DynamicLib test on host Linux (`libm.so.6`).
    #[cfg(target_os = "linux")]
    {
        let libm = DynamicLib::open("libm.so.6")?;
        assert_eq!(libm.name(), "libm.so.6");
        assert!(
            libm.symbol_raw("cos").is_some(),
            "expected 'cos' symbol in libm.so.6"
        );
        assert!(
            libm.symbol_raw("pyc_definitely_nonexistent_sym_41")
                .is_none(),
            "nonexistent symbol must return None"
        );
    }

    // Audit compiler crates: ZERO hardcoded `"x86_64-unknown-linux-gnu"` outside `pyc-sys`.
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| "could not resolve workspace root".to_owned())?;
    let audited_crates = [
        "pyc-codegen",
        "pyc-codegen-llvm",
        "pyc-linker",
        "pyc-ir",
        "pyc-opt",
        "pyc-cli",
        "pyc-cc",
        "pyc-bindgen",
    ];
    let mut rs_files = Vec::new();
    for krate in audited_crates {
        let src_dir = ws_root.join("crates").join(krate).join("src");
        if src_dir.is_dir() {
            collect_rs_files(&src_dir, &mut rs_files)?;
        }
    }
    let mut violations = Vec::new();
    for file in rs_files {
        let text = std::fs::read_to_string(&file)
            .map_err(|e| format!("failed to read {}: {e}", file.display()))?;
        if text.contains("x86_64-unknown-linux-gnu") {
            violations.push(file.display().to_string());
        }
    }
    assert!(
        violations.is_empty(),
        "hardcoded x86_64-unknown-linux-gnu found outside pyc-sys: {violations:?}"
    );

    Ok(())
}

#[test]
fn phase41_cross_emit_aarch64_elf_and_dwarf_both_backends() -> Result<(), String> {
    let py_src = b"\
def fib(n: int) -> int:
    if n <= 1:
        return n
    a = 0
    b = 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b

def dot_sum(n: int) -> float:
    acc = 0.0
    for i in range(n):
        acc += float(i) * 0.25
    return acc

print(fib(20), int(dot_sum(100)))
";
    let dir = make_temp_dir("aarch64_elf")?;
    let src_path = dir.join("arm_sample.py");
    std::fs::write(&src_path, py_src).map_err(|e| format!("failed to write sample source: {e}"))?;

    for (label, backend) in [
        ("cranelift", CodegenBackend::Cranelift),
        ("llvm", CodegenBackend::Llvm),
    ] {
        let opts = AotOptions {
            backend,
            debug_info: true,
            source_path: Some(src_path.clone()),
            target_triple: Some("aarch64-unknown-linux-gnu".to_owned()),
            ..AotOptions::default()
        };
        let ir = frontend_to_ir("arm_sample", py_src, opts.clone())?;

        // 1. Main executable object with DWARF v4 debug sections.
        let main_obj =
            compile_main_object_with_backend(&ir, &src_path.display().to_string(), "", &[], &opts)?;
        let parsed = object::File::parse(main_obj.object_bytes.as_slice())
            .map_err(|e| format!("[{label}] failed to parse aarch64 ELF object: {e}"))?;
        assert_eq!(
            parsed.format(),
            BinaryFormat::Elf,
            "[{label}] expected ELF format"
        );
        assert_eq!(
            parsed.architecture(),
            Architecture::Aarch64,
            "[{label}] expected AArch64 architecture"
        );
        let text_sec = parsed
            .section_by_name(".text")
            .ok_or_else(|| format!("[{label}] missing .text section"))?;
        let text_data = text_sec
            .data()
            .map_err(|e| format!("[{label}] failed reading .text data: {e}"))?;
        assert!(!text_data.is_empty(), "[{label}] .text section is empty");
        assert!(
            parsed.section_by_name(".debug_info").is_some(),
            "[{label}] missing .debug_info section for -g aarch64 object"
        );
        assert!(
            parsed.section_by_name(".debug_line").is_some(),
            "[{label}] missing .debug_line section for -g aarch64 object"
        );
        let has_main = parsed
            .symbols()
            .any(|s| s.name().is_ok_and(|n| n == "main") && s.is_definition());
        assert!(has_main, "[{label}] missing defined `main` symbol");

        // Verify with system `readelf` when available.
        let obj_path = dir.join(format!("arm_sample_{label}.o"));
        std::fs::write(&obj_path, &main_obj.object_bytes)
            .map_err(|e| format!("[{label}] failed to write object: {e}"))?;
        if Path::new("/usr/bin/readelf").is_file() {
            let hdr = Command::new("/usr/bin/readelf")
                .arg("-h")
                .arg(&obj_path)
                .output()
                .map_err(|e| format!("failed to run readelf -h: {e}"))?;
            assert!(hdr.status.success(), "[{label}] readelf -h failed");
            let hdr_out = String::from_utf8_lossy(&hdr.stdout);
            assert!(
                hdr_out.contains("AArch64"),
                "[{label}] readelf -h did not report AArch64:\n{hdr_out}"
            );
            let secs = Command::new("/usr/bin/readelf")
                .arg("-S")
                .arg(&obj_path)
                .output()
                .map_err(|e| format!("failed to run readelf -S: {e}"))?;
            assert!(secs.status.success(), "[{label}] readelf -S failed");
            let secs_out = String::from_utf8_lossy(&secs.stdout);
            assert!(
                secs_out.contains(".debug_info") && secs_out.contains(".debug_line"),
                "[{label}] readelf -S missing DWARF sections:\n{secs_out}"
            );
        }

        // 2. Sub-module object (`compile_sub_module_object_with_backend`).
        let sub_obj = compile_sub_module_object_with_backend(&ir, "sub_m_", 0, &opts, false)?;
        let parsed_sub = object::File::parse(sub_obj.object_bytes.as_slice())
            .map_err(|e| format!("[{label}] failed to parse aarch64 sub-module ELF: {e}"))?;
        assert_eq!(parsed_sub.format(), BinaryFormat::Elf);
        assert_eq!(parsed_sub.architecture(), Architecture::Aarch64);
        let sub_has_main = parsed_sub
            .symbols()
            .any(|s| s.name().is_ok_and(|n| n == "main") && s.is_definition());
        assert!(
            !sub_has_main,
            "[{label}] sub-module object must not define `main`"
        );

        eprintln!(
            "[phase41] aarch64-unknown-linux-gnu [{label}]: main={}B (.text={}B, DWARF OK), sub={}B",
            main_obj.object_bytes.len(),
            text_data.len(),
            sub_obj.object_bytes.len()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn phase41_aarch64_neon_simd_asm_and_host_regression() -> Result<(), String> {
    // Buffer loop designed to trigger LLVM -O3 NEON 128-bit vectorization on AArch64.
    let py_src = b"\
def neon_axpy(a, b, alpha: float, n: int) -> float:
    out = [0.0] * n
    for i in range(n):
        out[i] = a[i] * alpha + b[i]
    acc = 0.0
    for i in range(n):
        acc += out[i]
    return acc

def run_check() -> int:
    n = 256
    a = [float(i) * 0.5 for i in range(n)]
    b = [float(i) * 0.25 + 1.0 for i in range(n)]
    s = neon_axpy(a, b, 2.0, n)
    return int(s * 100.0)

print(run_check())
";

    let opts_arm = AotOptions {
        backend: CodegenBackend::Llvm,
        target_triple: Some("aarch64-unknown-linux-gnu".to_owned()),
        ..AotOptions::default()
    };
    let ir = frontend_to_ir("neon_kernel", py_src, opts_arm)?;
    let cfg = LlvmStartupConfig {
        target_triple: Some("aarch64-unknown-linux-gnu".to_owned()),
        ..LlvmStartupConfig::default()
    };
    let asm = emit_llvm_stage(
        &ir,
        "",
        0,
        "neon_kernel.py",
        "",
        &[],
        true,
        &cfg,
        LlvmEmitStage::Assembly,
        &LlvmFilterOptions::default(),
    )?;

    assert!(
        asm.contains("\tret\n") || asm.contains("\tret ") || asm.ends_with("\tret"),
        "expected AArch64 `ret` instruction in emitted assembly"
    );
    let has_arm_regs = asm.contains("x0") && (asm.contains("d0") || asm.contains("v0"));
    assert!(
        has_arm_regs,
        "expected AArch64 registers (x0 + d0/v0) in emitted assembly"
    );
    let has_neon = asm.contains(".2d")
        || asm.contains("fmla")
        || asm.contains("fmul\tv")
        || asm.contains("fadd\tv");
    assert!(
        has_neon,
        "expected ARM64 NEON SIMD vector instructions (.2d / fmla / fmul v / fadd v) in LLVM -O3 assembly"
    );
    eprintln!(
        "[phase41] aarch64 LLVM -O3 NEON assembly verified ({} bytes, has .2d={})",
        asm.len(),
        asm.contains(".2d")
    );

    // Host execution parity regression on BOTH Cranelift and LLVM `-O3` vs CPython 3.14.
    let dir = make_temp_dir("host_reg")?;
    let script_path = dir.join("neon_kernel.py");
    std::fs::write(&script_path, py_src)
        .map_err(|e| format!("failed to write host script: {e}"))?;

    let py_out = Command::new("/usr/bin/python3.14")
        .arg(&script_path)
        .output()
        .map_err(|e| format!("failed to invoke CPython 3.14: {e}"))?;
    assert!(py_out.status.success(), "CPython 3.14 failed");
    let expected = String::from_utf8_lossy(&py_out.stdout).into_owned();

    for (label, backend) in [
        ("cranelift", CodegenBackend::Cranelift),
        ("llvm", CodegenBackend::Llvm),
    ] {
        let exe = dir.join(format!("neon_{label}"));
        let opts = AotOptions {
            backend,
            source_path: Some(script_path.clone()),
            ..AotOptions::default()
        };
        build_executable_from_bytes("neon_kernel", py_src, &exe, opts)?;
        let run = Command::new(&exe)
            .output()
            .map_err(|e| format!("[{label}] failed to run host exe: {e}"))?;
        assert!(
            run.status.success(),
            "[{label}] exe exited with {}: {}",
            run.status,
            String::from_utf8_lossy(&run.stderr)
        );
        let got = String::from_utf8_lossy(&run.stdout);
        assert_eq!(got, expected, "[{label}] stdout mismatch vs CPython 3.14");
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
