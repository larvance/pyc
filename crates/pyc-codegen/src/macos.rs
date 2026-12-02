//! Phase 42 macOS Toolchain Support:
//! - Pure-safe Mach-O Universal Fat Binary (`lipo` / `FAT_MAGIC = 0xCAFEBABE`) writer supporting
//!   `arm64` (Apple Silicon) + `x86_64` slices with 16 KiB page alignment.
//! - Declarative macOS link, `dsymutil`, `install_name_tool`, and ad-hoc `codesign` command plans.

use std::path::Path;

use pyc_sys::{TargetArch, TargetOs, TargetSpec};

/// Big-endian Mach-O universal fat header magic (`0xCAFEBABE`).
pub const MACHO_FAT_MAGIC: u32 = 0xCAFE_BABE;
/// Little-endian 64-bit Mach-O object/binary magic (`0xFEEDFACF`).
const MH_MAGIC_64: u32 = 0xFEED_FACF;
/// Mach-O `cputype` for 64-bit x86 (`CPU_TYPE_X86 | CPU_ARCH_ABI64`).
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
/// Mach-O `cpusubtype` for `x86_64` (`CPU_SUBTYPE_X86_64_ALL`).
const CPU_SUBTYPE_X86_64_ALL: u32 = 3;
/// Mach-O `cputype` for 64-bit ARM (`CPU_TYPE_ARM | CPU_ARCH_ABI64`).
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
/// Mach-O `cpusubtype` for `arm64` (`CPU_SUBTYPE_ARM64_ALL`).
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
/// Page alignment exponent (`2^14 = 16384`, required by Apple Silicon `arm64`).
const MACHO_FAT_ALIGN_POW2: u32 = 14;
const MACHO_FAT_ALIGN_BYTES: usize = 1usize << MACHO_FAT_ALIGN_POW2;

/// Combines one or more 64-bit Mach-O binary/object slices (`arm64` and/or `x86_64`) into a
/// standards-compliant Apple Universal Fat Mach-O container (`FAT_MAGIC = 0xCAFEBABE`,
/// 16 KiB aligned slices).
///
/// The resulting buffer is accepted directly by `lipo`, `otool`, `ld64`, macOS `dyld`, and
/// `object::read::macho::MachOFatFile32::parse`.
pub fn write_macho_universal_fat(slices: &[(TargetArch, &[u8])]) -> Result<Vec<u8>, String> {
    if slices.is_empty() {
        return Err("cannot create Mach-O universal binary from zero slices".to_owned());
    }

    let mut seen_x86 = false;
    let mut seen_arm = false;
    for &(arch, data) in slices {
        match arch {
            TargetArch::X86_64 => {
                if seen_x86 {
                    return Err("duplicate x86_64 slice in Mach-O universal binary".to_owned());
                }
                seen_x86 = true;
            }
            TargetArch::AArch64 => {
                if seen_arm {
                    return Err("duplicate arm64 slice in Mach-O universal binary".to_owned());
                }
                seen_arm = true;
            }
        }
        if data.len() < 4 {
            return Err(format!(
                "Mach-O slice for {} is truncated ({} bytes)",
                arch.as_str(),
                data.len()
            ));
        }
        let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if magic != MH_MAGIC_64 {
            return Err(format!(
                "slice for {} is not a 64-bit little-endian Mach-O file (magic=0x{magic:08x}, expected 0x{MH_MAGIC_64:08x})",
                arch.as_str()
            ));
        }
        if u32::try_from(data.len()).is_err() {
            return Err(format!(
                "Mach-O slice for {} exceeds 32-bit fat_arch size limit",
                arch.as_str()
            ));
        }
    }

    // Header: 8-byte `fat_header` + 20-byte `fat_arch` per slice (all big-endian per Mach-O spec).
    let header_len = 8usize + slices.len() * 20usize;
    let mut cursor = align_up(header_len, MACHO_FAT_ALIGN_BYTES);
    let mut offsets: Vec<u32> = Vec::with_capacity(slices.len());
    for &(_, data) in slices {
        let off = u32::try_from(cursor)
            .map_err(|_| "Mach-O universal binary offset exceeds 32-bit limit".to_owned())?;
        offsets.push(off);
        cursor = align_up(cursor + data.len(), MACHO_FAT_ALIGN_BYTES);
    }

    let total_size = offsets
        .last()
        .zip(slices.last())
        .map(|(&off, &(_, d))| off as usize + d.len())
        .unwrap_or(header_len);

    let mut out = Vec::with_capacity(total_size);
    // `fat_header`: magic (u32 BE), nfat_arch (u32 BE).
    out.extend_from_slice(&MACHO_FAT_MAGIC.to_be_bytes());
    out.extend_from_slice(&(slices.len() as u32).to_be_bytes());

    // `fat_arch` array: cputype, cpusubtype, offset, size, align (all u32 BE).
    for (&(arch, data), &off) in slices.iter().zip(offsets.iter()) {
        let (cputype, cpusubtype) = match arch {
            TargetArch::X86_64 => (CPU_TYPE_X86_64, CPU_SUBTYPE_X86_64_ALL),
            TargetArch::AArch64 => (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64_ALL),
        };
        out.extend_from_slice(&cputype.to_be_bytes());
        out.extend_from_slice(&cpusubtype.to_be_bytes());
        out.extend_from_slice(&off.to_be_bytes());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&MACHO_FAT_ALIGN_POW2.to_be_bytes());
    }

    // Emit zero-padded, page-aligned slices.
    for (&(_, data), &off) in slices.iter().zip(offsets.iter()) {
        let target_off = off as usize;
        if out.len() < target_off {
            out.resize(target_off, 0);
        }
        out.extend_from_slice(data);
    }

    Ok(out)
}

const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Declarative macOS link, debug bundle (`dsymutil`), rpath (`install_name_tool`), and ad-hoc
/// `codesign` command plan for an `arm64` or `x86_64` Darwin executable.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct MacOsLinkPlan {
    /// Target macOS architecture (`arm64` or `x86_64`).
    pub arch_flag: &'static str,
    /// Complete `clang` link arguments.
    pub link_args: Vec<String>,
    /// Optional `dsymutil` invocation when `-g` debug info is requested.
    pub dsymutil_args: Option<Vec<String>>,
    /// `install_name_tool` rpath normalization command.
    pub install_name_args: Vec<String>,
    /// Mandatory Apple Silicon ad-hoc `codesign` command (`codesign --force --sign -`).
    pub codesign_args: Vec<String>,
}

/// Constructs a complete macOS linking and post-processing plan for `target`.
pub fn build_macos_link_plan(
    target: TargetSpec,
    object_paths: &[&Path],
    runtime_lib: &Path,
    output_exe: &Path,
    export_dynamic: bool,
    debug_info: bool,
    sdk_sysroot: Option<&Path>,
) -> Result<MacOsLinkPlan, String> {
    if target.os != TargetOs::MacOs {
        return Err(format!(
            "build_macos_link_plan requires a macOS target, got '{}'",
            target.llvm_triple()
        ));
    }

    let arch_flag = match target.arch {
        TargetArch::AArch64 => "arm64",
        TargetArch::X86_64 => "x86_64",
    };

    let mut link_args = vec!["-arch".to_owned(), arch_flag.to_owned()];
    if let Some(sdk) = sdk_sysroot {
        link_args.push("-isysroot".to_owned());
        link_args.push(sdk.display().to_string());
    }
    for p in object_paths {
        link_args.push(p.display().to_string());
    }
    link_args.push(runtime_lib.display().to_string());

    if runtime_lib
        .extension()
        .is_some_and(|e| e == target.shared_lib_ext())
        && let Some(parent) = runtime_lib.parent()
    {
        link_args.extend(target.linker_rpath_flags(&parent.display().to_string()));
    } else {
        link_args.push("-Wl,-rpath,@loader_path".to_owned());
    }

    if export_dynamic {
        link_args.extend(target.linker_export_dynamic_flags());
    }
    link_args.push("-Wl,-dead_strip".to_owned());
    link_args.push("-framework".to_owned());
    link_args.push("CoreFoundation".to_owned());
    link_args.push("-framework".to_owned());
    link_args.push("Security".to_owned());
    link_args.push("-lm".to_owned());
    link_args.push("-lpthread".to_owned());
    link_args.push("-o".to_owned());
    link_args.push(output_exe.display().to_string());

    let out_str = output_exe.display().to_string();
    let dsymutil_args = if debug_info {
        Some(vec![
            out_str.clone(),
            "-o".to_owned(),
            format!("{out_str}.dSYM"),
        ])
    } else {
        None
    };

    let install_name_args = vec![
        "-add_rpath".to_owned(),
        "@loader_path".to_owned(),
        out_str.clone(),
    ];

    let codesign_args = vec![
        "--force".to_owned(),
        "--sign".to_owned(),
        "-".to_owned(),
        out_str,
    ];

    Ok(MacOsLinkPlan {
        arch_flag,
        link_args,
        dsymutil_args,
        install_name_args,
        codesign_args,
    })
}
