//! Phase 42 Grand Verification Test:
//! macOS (`aarch64-apple-darwin` Apple Silicon & `x86_64-apple-darwin`) Support.
//!
//! Verifies:
//! 1. Cross-target Mach-O `.o` + `__DWARF` (`__debug_info`, `__debug_line`) emission for BOTH
//!    `aarch64-apple-darwin` and `x86_64-apple-darwin` across BOTH Cranelift and LLVM `-O3`.
//! 2. Pure-safe Apple Universal Fat Binary (`lipo` / `0xCAFEBABE`, 16 KiB page-aligned slices)
//!    roundtrip via `object::read::macho::MachOFatFile32::parse` + `object::File::parse`.
//! 3. Declarative macOS link / `dsymutil` / `install_name_tool` / ad-hoc `codesign` plans,
//!    Darwin `aarch64` assembly emission, and Homebrew/Framework `pyc-sys` discovery.

use std::path::{Path, PathBuf};

use object::macho::FatHeader;
use object::read::macho::{FatArch, MachOFatFile32};
use object::{Architecture, BinaryFormat, Object, ObjectSection, ObjectSymbol};
use pyc_codegen::{
    AotOptions, CodegenBackend, LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig,
    MACHO_FAT_MAGIC, build_macos_link_plan, compile_main_object_with_backend,
    compile_sub_module_object_with_backend, emit_llvm_stage, frontend_to_ir,
    write_macho_universal_fat,
};
use pyc_source::PythonVersion;
use pyc_sys::{ObjectFormat, TargetArch, TargetSpec};

fn sample_python_source() -> &'static [u8] {
    b"\
def mac_kernel(n: int) -> float:
    acc = 0.0
    for i in range(1, n + 1):
        acc += float(i) * 0.125
    return acc

def fib_iter(n: int) -> int:
    a = 0
    b = 1
    for _ in range(n):
        a, b = b, a + b
    return a

print(fib_iter(18), int(mac_kernel(64)))
"
}

fn verify_macho_object(
    bytes: &[u8],
    expected_arch: Architecture,
    expect_main: bool,
    expect_dwarf: bool,
    label: &str,
) -> Result<usize, String> {
    let parsed = object::File::parse(bytes)
        .map_err(|e| format!("[{label}] failed to parse Mach-O object: {e}"))?;
    assert_eq!(
        parsed.format(),
        BinaryFormat::MachO,
        "[{label}] expected Mach-O format"
    );
    assert_eq!(
        parsed.architecture(),
        expected_arch,
        "[{label}] unexpected Mach-O architecture"
    );

    let text_sec = parsed
        .section_by_name("__text")
        .ok_or_else(|| format!("[{label}] missing __text section"))?;
    let text_data = text_sec
        .data()
        .map_err(|e| format!("[{label}] failed to read __text data: {e}"))?;
    assert!(!text_data.is_empty(), "[{label}] __text section is empty");

    let has_main = parsed
        .symbols()
        .any(|s| s.name().is_ok_and(|n| n == "_main") && s.is_definition());
    if expect_main {
        assert!(has_main, "[{label}] missing defined `_main` symbol");
    } else {
        assert!(!has_main, "[{label}] sub-module must not define `_main`");
    }

    if expect_dwarf {
        let info_sec = parsed
            .section_by_name("__debug_info")
            .ok_or_else(|| format!("[{label}] missing Mach-O __debug_info section"))?;
        let line_sec = parsed
            .section_by_name("__debug_line")
            .ok_or_else(|| format!("[{label}] missing Mach-O __debug_line section"))?;
        let info_seg = info_sec
            .segment_name()
            .map_err(|e| format!("[{label}] segment_name error: {e}"))?;
        let line_seg = line_sec
            .segment_name()
            .map_err(|e| format!("[{label}] segment_name error: {e}"))?;
        assert_eq!(
            info_seg,
            Some("__DWARF"),
            "[{label}] __debug_info must reside in __DWARF segment"
        );
        assert_eq!(
            line_seg,
            Some("__DWARF"),
            "[{label}] __debug_line must reside in __DWARF segment"
        );
    }

    Ok(text_data.len())
}

#[test]
fn phase42_macos_macho_and_dwarf_both_arches_and_backends() -> Result<(), String> {
    let py_src = sample_python_source();
    let src_path = PathBuf::from("macos_demo.py");

    let targets = [
        ("aarch64-apple-darwin", Architecture::Aarch64),
        ("x86_64-apple-darwin", Architecture::X86_64),
    ];
    let backends = [
        ("cranelift", CodegenBackend::Cranelift),
        ("llvm", CodegenBackend::Llvm),
    ];

    for (triple, arch) in targets {
        for (bname, backend) in backends {
            let label = format!("{triple}/{bname}");
            let opts = AotOptions {
                backend,
                debug_info: true,
                source_path: Some(src_path.clone()),
                target_triple: Some(triple.to_owned()),
                ..AotOptions::default()
            };
            let ir = frontend_to_ir("macos_demo", py_src, opts.clone())?;
            let main_obj = compile_main_object_with_backend(&ir, "macos_demo.py", "", &[], &opts)?;
            let text_len = verify_macho_object(
                &main_obj.object_bytes,
                arch,
                true,
                true,
                &format!("{label}/main"),
            )?;

            let sub_obj = compile_sub_module_object_with_backend(&ir, "mac_sub_", 0, &opts, false)?;
            verify_macho_object(
                &sub_obj.object_bytes,
                arch,
                false,
                true,
                &format!("{label}/sub"),
            )?;

            eprintln!(
                "[phase42] {label}: main={}B (__text={}B, __DWARF OK), sub={}B",
                main_obj.object_bytes.len(),
                text_len,
                sub_obj.object_bytes.len()
            );
        }
    }

    Ok(())
}

#[test]
fn phase42_macho_universal_fat_binary_lipo_roundtrip() -> Result<(), String> {
    let py_src = sample_python_source();
    let src_path = PathBuf::from("universal_demo.py");

    for (bname, backend) in [
        ("cranelift", CodegenBackend::Cranelift),
        ("llvm", CodegenBackend::Llvm),
    ] {
        let mut opts_arm = AotOptions {
            backend,
            debug_info: true,
            source_path: Some(src_path.clone()),
            target_triple: Some("aarch64-apple-darwin".to_owned()),
            ..AotOptions::default()
        };
        let ir = frontend_to_ir("universal_demo", py_src, opts_arm.clone())?;
        let arm_obj =
            compile_main_object_with_backend(&ir, "universal_demo.py", "", &[], &opts_arm)?;

        opts_arm.target_triple = Some("x86_64-apple-darwin".to_owned());
        let x64_obj =
            compile_main_object_with_backend(&ir, "universal_demo.py", "", &[], &opts_arm)?;

        let fat_bytes = write_macho_universal_fat(&[
            (TargetArch::AArch64, arm_obj.object_bytes.as_slice()),
            (TargetArch::X86_64, x64_obj.object_bytes.as_slice()),
        ])?;

        assert!(fat_bytes.len() >= 8);
        let magic = u32::from_be_bytes([fat_bytes[0], fat_bytes[1], fat_bytes[2], fat_bytes[3]]);
        assert_eq!(
            magic, MACHO_FAT_MAGIC,
            "[{bname}] expected 0xCAFEBABE magic"
        );

        // Parse with `object::read::macho::MachOFatFile32` to guarantee standards compliance.
        let fat = MachOFatFile32::parse(fat_bytes.as_slice())
            .map_err(|e| format!("[{bname}] MachOFatFile32::parse failed: {e}"))?;
        let header: &FatHeader = fat.header();
        assert_eq!(header.nfat_arch.get(object::BigEndian), 2);

        let arches = fat.arches();
        assert_eq!(arches.len(), 2);
        let mut saw_arm64 = false;
        let mut saw_x86_64 = false;
        for entry in arches {
            let offset = entry.offset();
            assert_eq!(
                offset % 16_384,
                0,
                "[{bname}] fat slice offset {offset} must be 16 KiB aligned"
            );
            let slice_data = entry
                .data(fat_bytes.as_slice())
                .map_err(|e| format!("[{bname}] failed to extract fat slice: {e}"))?;
            let parsed_slice = object::File::parse(slice_data)
                .map_err(|e| format!("[{bname}] failed to parse extracted Mach-O slice: {e}"))?;
            assert_eq!(parsed_slice.format(), BinaryFormat::MachO);
            assert!(
                parsed_slice
                    .symbols()
                    .any(|s| s.name().is_ok_and(|n| n == "_main") && s.is_definition()),
                "[{bname}] fat slice missing `_main`"
            );
            match parsed_slice.architecture() {
                Architecture::Aarch64 => saw_arm64 = true,
                Architecture::X86_64 => saw_x86_64 = true,
                other => {
                    return Err(format!("[{bname}] unexpected slice arch {other:?}"));
                }
            }
        }
        assert!(
            saw_arm64 && saw_x86_64,
            "[{bname}] universal fat binary must contain both arm64 and x86_64 slices"
        );
        eprintln!(
            "[phase42] universal fat [{bname}]: {}B total (arm64={}B + x86_64={}B, 16KiB aligned)",
            fat_bytes.len(),
            arm_obj.object_bytes.len(),
            x64_obj.object_bytes.len()
        );
    }

    // Negative validation checks.
    assert!(write_macho_universal_fat(&[]).is_err());
    let fake_elf = b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    assert!(write_macho_universal_fat(&[(TargetArch::AArch64, fake_elf)]).is_err());

    Ok(())
}

#[test]
fn phase42_macos_toolchain_plans_and_darwin_arm64_asm() -> Result<(), String> {
    let arm_spec = TargetSpec::parse("arm64-apple-darwin")?;
    assert_eq!(arm_spec.object_format(), ObjectFormat::MachO);
    assert_eq!(arm_spec.symbol_prefix(), "_");
    assert_eq!(
        arm_spec.python_ext_suffix(PythonVersion::Py314),
        ".cpython-314-darwin.so"
    );
    assert!(
        arm_spec
            .sys_library_candidates("clang")
            .iter()
            .any(|p| p.contains("/opt/homebrew/opt/llvm/lib/libclang.dylib"))
    );
    assert!(
        arm_spec
            .sys_library_candidates("python")
            .iter()
            .any(|p| p.contains("Python.framework"))
    );

    let obj = Path::new("/tmp/app.o");
    let rt = Path::new("/opt/pyc/lib/libpyc_runtime.dylib");
    let exe = Path::new("/tmp/app_macos");
    let sdk = Path::new("/Library/Developer/CommandLineTools/SDKs/MacOSX15.sdk");

    let plan = build_macos_link_plan(arm_spec, &[obj], rt, exe, true, true, Some(sdk))?;
    assert_eq!(plan.arch_flag, "arm64");
    assert!(plan.link_args.windows(2).any(|w| w == ["-arch", "arm64"]));
    assert!(
        plan.link_args
            .windows(2)
            .any(|w| w[0] == "-isysroot" && w[1].contains("MacOSX15.sdk"))
    );
    assert!(plan.link_args.iter().any(|a| a == "-Wl,-export_dynamic"));
    assert!(
        plan.link_args
            .iter()
            .any(|a| a == "-Wl,-rpath,@loader_path")
    );
    assert!(plan.link_args.iter().any(|a| a == "CoreFoundation"));
    assert!(plan.link_args.iter().any(|a| a == "Security"));
    let dsym = plan
        .dsymutil_args
        .as_ref()
        .ok_or_else(|| "expected dsymutil_args when debug_info=true".to_owned())?;
    assert!(dsym.iter().any(|a| a.ends_with(".dSYM")));
    assert!(plan.install_name_args.iter().any(|a| a == "-add_rpath"));
    assert_eq!(
        plan.codesign_args,
        vec!["--force", "--sign", "-", "/tmp/app_macos"]
    );

    // Reject Linux target cleanly.
    assert!(
        build_macos_link_plan(
            TargetSpec::LINUX_X86_64_GNU,
            &[obj],
            rt,
            exe,
            false,
            false,
            None
        )
        .is_err()
    );

    // Emit Darwin arm64 assembly via LLVM -O3 and verify Mach-O directives & `_main:` label.
    let opts = AotOptions {
        backend: CodegenBackend::Llvm,
        target_triple: Some("aarch64-apple-darwin".to_owned()),
        ..AotOptions::default()
    };
    let ir = frontend_to_ir("darwin_asm", sample_python_source(), opts)?;
    let cfg = LlvmStartupConfig {
        target_triple: Some("aarch64-apple-darwin".to_owned()),
        ..LlvmStartupConfig::default()
    };
    let asm = emit_llvm_stage(
        &ir,
        "",
        0,
        "darwin_asm.py",
        "",
        &[],
        true,
        &cfg,
        LlvmEmitStage::Assembly,
        &LlvmFilterOptions::default(),
    )?;
    assert!(
        asm.contains("_main:"),
        "expected Mach-O `_main:` label in Darwin arm64 assembly"
    );
    assert!(
        asm.contains("__TEXT,__text"),
        "expected Mach-O `__TEXT,__text` section directive in Darwin arm64 assembly"
    );
    assert!(
        asm.contains("\tret\n") || asm.contains("\tret "),
        "expected ARM64 `ret` instruction in Darwin arm64 assembly"
    );

    Ok(())
}
