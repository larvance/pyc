//! Phase 41–43 Platform Abstraction Layer (`pyc-sys`).
//!
//! Centralizes all target architecture, OS, ABI, object format, linker flag, Python extension
//! suffix, system library discovery, and dynamic loader abstractions so the rest of the `pyc`
//! compiler workspace remains 100% platform-neutral with zero hardcoded target triples.

#![deny(unsafe_code)]

pub mod dynlib;

use std::fmt;

use pyc_source::PythonVersion;

pub use dynlib::DynamicLib;

/// Supported native CPU architectures.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum TargetArch {
    X86_64,
    AArch64,
}

impl TargetArch {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::AArch64 => "aarch64",
        }
    }

    pub const fn macos_arch_name(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::AArch64 => "arm64",
        }
    }

    pub const fn windows_arch_name(self) -> &'static str {
        match self {
            Self::X86_64 => "win_amd64",
            Self::AArch64 => "win_arm64",
        }
    }
}

/// Supported target operating systems.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum TargetOs {
    Linux,
    MacOs,
    Windows,
}

impl TargetOs {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::MacOs => "macos",
            Self::Windows => "windows",
        }
    }
}

/// Supported target ABI / C-runtime environments.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum TargetEnv {
    Gnu,
    Musl,
    MachO,
    Msvc,
}

/// Native relocatable object file format.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum ObjectFormat {
    Elf,
    MachO,
    Coff,
}

/// Complete cross-platform compilation target specification.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct TargetSpec {
    pub arch: TargetArch,
    pub os: TargetOs,
    pub env: TargetEnv,
}

impl TargetSpec {
    pub const LINUX_X86_64_GNU: Self = Self {
        arch: TargetArch::X86_64,
        os: TargetOs::Linux,
        env: TargetEnv::Gnu,
    };
    pub const LINUX_X86_64_MUSL: Self = Self {
        arch: TargetArch::X86_64,
        os: TargetOs::Linux,
        env: TargetEnv::Musl,
    };
    pub const LINUX_AARCH64_GNU: Self = Self {
        arch: TargetArch::AArch64,
        os: TargetOs::Linux,
        env: TargetEnv::Gnu,
    };
    pub const LINUX_AARCH64_MUSL: Self = Self {
        arch: TargetArch::AArch64,
        os: TargetOs::Linux,
        env: TargetEnv::Musl,
    };
    pub const MACOS_AARCH64: Self = Self {
        arch: TargetArch::AArch64,
        os: TargetOs::MacOs,
        env: TargetEnv::MachO,
    };
    pub const MACOS_X86_64: Self = Self {
        arch: TargetArch::X86_64,
        os: TargetOs::MacOs,
        env: TargetEnv::MachO,
    };
    pub const WINDOWS_X86_64_MSVC: Self = Self {
        arch: TargetArch::X86_64,
        os: TargetOs::Windows,
        env: TargetEnv::Msvc,
    };
    pub const WINDOWS_AARCH64_MSVC: Self = Self {
        arch: TargetArch::AArch64,
        os: TargetOs::Windows,
        env: TargetEnv::Msvc,
    };

    /// Detects the host compilation target via compile-time `cfg!`.
    pub const fn host() -> Self {
        let arch = if cfg!(target_arch = "aarch64") {
            TargetArch::AArch64
        } else {
            TargetArch::X86_64
        };
        if cfg!(target_os = "macos") {
            Self {
                arch,
                os: TargetOs::MacOs,
                env: TargetEnv::MachO,
            }
        } else if cfg!(target_os = "windows") {
            Self {
                arch,
                os: TargetOs::Windows,
                env: TargetEnv::Msvc,
            }
        } else if cfg!(target_env = "musl") {
            Self {
                arch,
                os: TargetOs::Linux,
                env: TargetEnv::Musl,
            }
        } else {
            Self {
                arch,
                os: TargetOs::Linux,
                env: TargetEnv::Gnu,
            }
        }
    }

    /// Parses canonical and common alias target triples (e.g. `aarch64-unknown-linux-gnu`,
    /// `arm64-apple-darwin`, `x86_64-pc-windows-msvc`, `linux-aarch64`, `macos-arm64`).
    pub fn parse(triple: &str) -> Result<Self, String> {
        let norm = triple.trim().to_ascii_lowercase();
        if norm.is_empty() || norm == "host" || norm == "native" {
            return Ok(Self::host());
        }
        match norm.as_str() {
            "x86_64-unknown-linux-gnu" | "x86_64-linux-gnu" | "linux-x86_64" | "linux-amd64" => {
                Ok(Self::LINUX_X86_64_GNU)
            }
            "x86_64-unknown-linux-musl" | "x86_64-linux-musl" => Ok(Self::LINUX_X86_64_MUSL),
            "aarch64-unknown-linux-gnu"
            | "aarch64-linux-gnu"
            | "arm64-unknown-linux-gnu"
            | "arm64-linux-gnu"
            | "arm64-linux"
            | "linux-aarch64"
            | "linux-arm64" => Ok(Self::LINUX_AARCH64_GNU),
            "aarch64-unknown-linux-musl" | "aarch64-linux-musl" | "arm64-linux-musl" => {
                Ok(Self::LINUX_AARCH64_MUSL)
            }
            "aarch64-apple-darwin"
            | "arm64-apple-darwin"
            | "macos-arm64"
            | "macos-aarch64"
            | "darwin-arm64" => Ok(Self::MACOS_AARCH64),
            "x86_64-apple-darwin" | "macos-x86_64" | "darwin-x86_64" => Ok(Self::MACOS_X86_64),
            "x86_64-pc-windows-msvc"
            | "x86_64-windows-msvc"
            | "x86_64-pc-windows-gnu"
            | "windows-x86_64"
            | "win-amd64"
            | "win64" => Ok(Self::WINDOWS_X86_64_MSVC),
            "aarch64-pc-windows-msvc"
            | "arm64-pc-windows-msvc"
            | "aarch64-windows-msvc"
            | "windows-aarch64"
            | "windows-arm64"
            | "win-arm64" => Ok(Self::WINDOWS_AARCH64_MSVC),
            _ => {
                // Accept versioned Darwin triples such as `aarch64-apple-darwin23.0.0`.
                if norm.starts_with("aarch64-apple-darwin")
                    || norm.starts_with("arm64-apple-darwin")
                {
                    Ok(Self::MACOS_AARCH64)
                } else if norm.starts_with("x86_64-apple-darwin") {
                    Ok(Self::MACOS_X86_64)
                } else {
                    Err(format!(
                        "unsupported target triple '{triple}' (supported: x86_64/aarch64 on linux-gnu, linux-musl, apple-darwin, pc-windows-msvc)"
                    ))
                }
            }
        }
    }

    /// Resolves an optional CLI `--target` string into a validated [`TargetSpec`].
    pub fn resolve(opt: Option<&str>) -> Result<Self, String> {
        match opt {
            Some(s) if !s.trim().is_empty() => Self::parse(s),
            _ => Ok(Self::host()),
        }
    }

    /// Returns `true` when this target matches the host machine.
    pub fn is_host(&self) -> bool {
        *self == Self::host()
    }

    /// Canonical LLVM target triple string.
    pub const fn llvm_triple(&self) -> &'static str {
        match (self.arch, self.os, self.env) {
            (TargetArch::X86_64, TargetOs::Linux, TargetEnv::Musl) => "x86_64-unknown-linux-musl",
            (TargetArch::X86_64, TargetOs::Linux, _) => "x86_64-unknown-linux-gnu",
            (TargetArch::AArch64, TargetOs::Linux, TargetEnv::Musl) => "aarch64-unknown-linux-musl",
            (TargetArch::AArch64, TargetOs::Linux, _) => "aarch64-unknown-linux-gnu",
            (TargetArch::AArch64, TargetOs::MacOs, _) => "aarch64-apple-darwin",
            (TargetArch::X86_64, TargetOs::MacOs, _) => "x86_64-apple-darwin",
            (TargetArch::X86_64, TargetOs::Windows, _) => "x86_64-pc-windows-msvc",
            (TargetArch::AArch64, TargetOs::Windows, _) => "aarch64-pc-windows-msvc",
        }
    }

    /// Canonical Cranelift `isa::lookup_by_name` triple string.
    pub const fn cranelift_triple(&self) -> &'static str {
        self.llvm_triple()
    }

    /// Native object file format emitted for this target.
    pub const fn object_format(&self) -> ObjectFormat {
        match self.os {
            TargetOs::Linux => ObjectFormat::Elf,
            TargetOs::MacOs => ObjectFormat::MachO,
            TargetOs::Windows => ObjectFormat::Coff,
        }
    }

    /// Leading C ABI symbol prefix (`"_"` on macOS Mach-O, empty on Linux ELF & Win64 COFF).
    pub const fn symbol_prefix(&self) -> &'static str {
        match self.os {
            TargetOs::MacOs => "_",
            TargetOs::Linux | TargetOs::Windows => "",
        }
    }

    /// Dynamic shared library extension without leading dot (`"so"`, `"dylib"`, `"dll"`).
    pub const fn shared_lib_ext(&self) -> &'static str {
        match self.os {
            TargetOs::Linux => "so",
            TargetOs::MacOs => "dylib",
            TargetOs::Windows => "dll",
        }
    }

    /// Dynamic shared library filename prefix (`"lib"` on POSIX, `""` on Windows).
    pub const fn shared_lib_prefix(&self) -> &'static str {
        match self.os {
            TargetOs::Linux | TargetOs::MacOs => "lib",
            TargetOs::Windows => "",
        }
    }

    /// Static archive extension without leading dot (`"a"` on POSIX, `"lib"` on Windows MSVC).
    pub const fn static_lib_ext(&self) -> &'static str {
        match self.os {
            TargetOs::Linux | TargetOs::MacOs => "a",
            TargetOs::Windows => "lib",
        }
    }

    /// Executable filename suffix (`""` on POSIX, `".exe"` on Windows).
    pub const fn exe_ext(&self) -> &'static str {
        match self.os {
            TargetOs::Linux | TargetOs::MacOs => "",
            TargetOs::Windows => ".exe",
        }
    }

    /// Relocatable object filename suffix (`"o"` on POSIX, `"obj"` on Windows MSVC).
    pub const fn obj_ext(&self) -> &'static str {
        match self.os {
            TargetOs::Linux | TargetOs::MacOs => "o",
            TargetOs::Windows => "obj",
        }
    }

    /// Default runtime archive filename (`libpyc_runtime.so` / `libpyc_runtime.dylib` / `pyc_runtime.dll` / `.a` / `.lib`).
    pub fn runtime_lib_filename(&self, static_archive: bool) -> String {
        if static_archive {
            match self.os {
                TargetOs::Windows => "pyc_runtime.lib".to_owned(),
                TargetOs::Linux | TargetOs::MacOs => "libpyc_runtime.a".to_owned(),
            }
        } else {
            format!(
                "{}pyc_runtime.{}",
                self.shared_lib_prefix(),
                self.shared_lib_ext()
            )
        }
    }

    /// CPython PEP 3149 native extension suffix for `ver` on this target.
    pub fn python_ext_suffix(&self, ver: PythonVersion) -> String {
        let m = ver.minor();
        match self.os {
            TargetOs::Linux => {
                let env_s = match self.env {
                    TargetEnv::Musl => "linux-musl",
                    _ => "linux-gnu",
                };
                format!(".cpython-3{m}-{}-{env_s}.so", self.arch.as_str())
            }
            TargetOs::MacOs => format!(".cpython-3{m}-darwin.so"),
            TargetOs::Windows => format!(".cp3{m}-{}.pyd", self.arch.windows_arch_name()),
        }
    }

    /// PEP 384 `abi3` extension suffix for this target.
    pub const fn python_abi3_suffix(&self) -> &'static str {
        match self.os {
            TargetOs::Linux | TargetOs::MacOs => ".abi3.so",
            TargetOs::Windows => ".pyd",
        }
    }

    /// Ordered native extension filename suffixes searched when importing a compiled extension.
    pub fn all_python_ext_suffixes(&self, ver: PythonVersion) -> Vec<String> {
        let ext = self.shared_lib_ext();
        let mut out = vec![
            format!(".pyc_capi.{ext}"),
            format!(".hpy.{ext}"),
            self.python_abi3_suffix().to_owned(),
            self.python_ext_suffix(ver),
        ];
        if self.os != TargetOs::Windows {
            out.push(".so".to_owned());
        }
        out
    }

    /// Linker flags required to export main-executable symbols for dynamic C extensions.
    pub fn linker_export_dynamic_flags(&self) -> Vec<String> {
        match self.os {
            TargetOs::Linux => vec!["-rdynamic".to_owned()],
            TargetOs::MacOs => vec!["-Wl,-export_dynamic".to_owned()],
            TargetOs::Windows => Vec::new(),
        }
    }

    /// Linker rpath flags for resolving shared libraries in `dir` alongside the binary.
    pub fn linker_rpath_flags(&self, dir: &str) -> Vec<String> {
        match self.os {
            TargetOs::Linux => vec![format!("-Wl,-rpath,{dir}")],
            TargetOs::MacOs => vec![
                format!("-Wl,-rpath,{dir}"),
                "-Wl,-rpath,@loader_path".to_owned(),
            ],
            TargetOs::Windows => Vec::new(),
        }
    }

    /// Portable candidate library filenames/paths for common system libraries (`clang`, `python`,
    /// `ffi`, `z`, `sqlite3`, `bz2`, `lzma`, `zstd`) across Linux, macOS/Homebrew, and Windows.
    pub fn sys_library_candidates(&self, lib: &str) -> Vec<String> {
        match (self.os, lib) {
            (TargetOs::Linux, "python") => vec![
                "libpython3.14.so.1.0".into(),
                "libpython3.14.so".into(),
                "libpython3.13.so.1.0".into(),
                "libpython3.12.so.1.0".into(),
            ],
            (TargetOs::MacOs, "python") => vec![
                "/opt/homebrew/Frameworks/Python.framework/Versions/3.14/Python".into(),
                "/Library/Frameworks/Python.framework/Versions/3.14/Python".into(),
                "libpython3.14.dylib".into(),
            ],
            (TargetOs::Windows, "python") => vec!["python314.dll".into(), "python3.dll".into()],
            (TargetOs::Linux, "clang") => vec![
                "libclang-18.so.1".into(),
                "libclang-19.so.1".into(),
                "libclang-17.so.1".into(),
                "libclang.so.1".into(),
                "libclang.so".into(),
            ],
            (TargetOs::MacOs, "clang") => vec![
                "/opt/homebrew/opt/llvm/lib/libclang.dylib".into(),
                "/usr/local/opt/llvm/lib/libclang.dylib".into(),
                "/Library/Developer/CommandLineTools/usr/lib/libclang.dylib".into(),
                "libclang.dylib".into(),
            ],
            (TargetOs::Windows, "clang") => vec![
                "libclang.dll".into(),
                r"C:\Program Files\LLVM\bin\libclang.dll".into(),
            ],
            (TargetOs::Linux, "ffi") => vec![
                "libffi.so.8".into(),
                "libffi.so.7".into(),
                "libffi.so".into(),
            ],
            (TargetOs::MacOs, "ffi") => vec!["libffi.dylib".into(), "/usr/lib/libffi.dylib".into()],
            (TargetOs::Windows, "ffi") => vec!["ffi-8.dll".into(), "libffi.dll".into()],
            (TargetOs::Linux, "z") => vec!["libz.so.1".into(), "libz.so".into()],
            (TargetOs::MacOs, "z") => vec!["libz.1.dylib".into(), "libz.dylib".into()],
            (TargetOs::Windows, "z") => vec!["zlib1.dll".into(), "zlib.dll".into()],
            (TargetOs::Linux, "sqlite3") => vec!["libsqlite3.so.0".into(), "libsqlite3.so".into()],
            (TargetOs::MacOs, "sqlite3") => vec!["libsqlite3.dylib".into()],
            (TargetOs::Windows, "sqlite3") => vec!["sqlite3.dll".into()],
            (TargetOs::Linux, other) => vec![format!("lib{other}.so")],
            (TargetOs::MacOs, other) => vec![format!("lib{other}.dylib")],
            (TargetOs::Windows, other) => vec![format!("{other}.dll")],
        }
    }

    /// All canonical target triples supported by `pyc` for cross-object emission.
    pub const fn all_supported() -> &'static [Self] {
        &[
            Self::LINUX_X86_64_GNU,
            Self::LINUX_X86_64_MUSL,
            Self::LINUX_AARCH64_GNU,
            Self::LINUX_AARCH64_MUSL,
            Self::MACOS_AARCH64,
            Self::MACOS_X86_64,
            Self::WINDOWS_X86_64_MSVC,
            Self::WINDOWS_AARCH64_MSVC,
        ]
    }
}

impl fmt::Display for TargetSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.llvm_triple())
    }
}
