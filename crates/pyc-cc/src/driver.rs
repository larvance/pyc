//! Native extension compile driver: recompiles CPython C-API and HPy extension sources directly
//! against the clean-room pyc headers (`include/pyc_capi`), producing `<mod>.pyc_capi.so` /
//! `<mod>.hpy.so` that the pyc runtime loads without `libpython`, and (optionally) the dual-entry
//! kernel split plus its pyc fast stub module.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::extract::{Abi, ExtractOptions, Extraction, extract_kernels, render_fast_stub};

/// What to build.
#[derive(Debug, Clone, Default)]
pub struct CompileRequest {
    /// C source of the extension.
    pub source: PathBuf,
    /// Output directory (created if missing).
    pub out_dir: PathBuf,
    /// Module name override (default: taken from `PyInit_<name>` / `HPyInit_<name>`).
    pub module: Option<String>,
    /// Extra `-I` directories.
    pub include_dirs: Vec<PathBuf>,
    /// Extra `-D` definitions.
    pub defines: Vec<String>,
    /// Run the dual-entry kernel extraction (default off for the plain retarget path).
    pub extract: bool,
    /// Skip invoking the C compiler (emit sources only).
    pub no_compile: bool,
}

/// Artifacts of [`compile_extension`].
#[derive(Debug, Clone)]
pub struct CompileOutput {
    /// Resolved module name.
    pub module: String,
    /// Detected ABI.
    pub abi: Abi,
    /// Compiled shared object, when compilation ran.
    pub so_path: Option<PathBuf>,
    /// The (possibly dual-entry) C source that was compiled.
    pub compiled_source: PathBuf,
    /// Generated pyc fast stub module (`<module>_fast.py`), when entries were extracted.
    pub stub_path: Option<PathBuf>,
    /// Extraction details when `extract` was requested.
    pub extraction: Option<Extraction>,
}

/// Locates `include/pyc_capi` (env override, ancestors of canonicalized exe/symlink, cwd, then
/// debug-only workspace fallback).
pub fn capi_include_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PYC_CAPI_INCLUDE") {
        let p = PathBuf::from(p);
        if p.join("Python.h").is_file() {
            return Some(p);
        }
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(canon) = std::fs::canonicalize(&exe) {
            roots.extend(canon.ancestors().map(Path::to_path_buf));
        }
        roots.extend(exe.ancestors().map(Path::to_path_buf));
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.extend(cwd.ancestors().map(Path::to_path_buf));
    }
    #[cfg(debug_assertions)]
    {
        roots.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
    }
    roots
        .into_iter()
        .map(|r| r.join("include").join("pyc_capi"))
        .find(|p| p.join("Python.h").is_file())
}

fn detect(src: &str) -> Result<(Abi, String), String> {
    if let Some((abi, name)) = crate::cpp_extract::detect_cpp_module(src) {
        return Ok((abi, name));
    }
    let find = |marker: &str| -> Option<String> {
        let at = src.find(marker)?;
        let rest = &src[at + marker.len()..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        (!name.is_empty()).then_some(name)
    };
    if let Some(n) = find("HPyInit_") {
        return Ok((Abi::Hpy, n));
    }
    if let Some(at) = src.find("HPy_MODINIT(") {
        let rest = src[at + "HPy_MODINIT(".len()..].trim_start();
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() {
            return Ok((Abi::Hpy, name));
        }
    }
    if let Some(n) = find("PyInit_") {
        return Ok((Abi::CApi, n));
    }
    Err("no PyInit_<name> / HPyInit_<name> / PYBIND11_MODULE / NB_MODULE entry point found".into())
}

/// Compiles an extension for pyc (and optionally splits unboxed kernels).
pub fn compile_extension(req: &CompileRequest) -> Result<CompileOutput, String> {
    let src = fs::read_to_string(&req.source)
        .map_err(|e| format!("cannot read {}: {e}", req.source.display()))?;
    let (abi, detected) = detect(&src)?;
    let module = req.module.clone().unwrap_or(detected);
    fs::create_dir_all(&req.out_dir)
        .map_err(|e| format!("cannot create {}: {e}", req.out_dir.display()))?;
    let inc = capi_include_dir().ok_or("cannot locate include/pyc_capi (set PYC_CAPI_INCLUDE)")?;
    let mut include_dirs = vec![inc];
    include_dirs.extend(req.include_dirs.iter().cloned());

    let is_cpp = matches!(abi, Abi::Pybind11 | Abi::Nanobind);
    let so_name = match abi {
        Abi::Hpy => format!("{module}.hpy.so"),
        Abi::CApi | Abi::Pybind11 | Abi::Nanobind => format!("{module}.pyc_capi.so"),
    };
    let so_path = req.out_dir.join(&so_name);

    let (compiled_source, extraction) = if req.extract {
        let ex = extract_kernels(
            &req.source,
            &ExtractOptions {
                include_dirs: include_dirs.clone(),
                defines: req.defines.clone(),
            },
        )?;
        let ext = if is_cpp { "cpp" } else { "c" };
        let dual = req.out_dir.join(format!("{module}_dual.{ext}"));
        fs::write(&dual, &ex.dual_source)
            .map_err(|e| format!("cannot write {}: {e}", dual.display()))?;
        (dual, Some(ex))
    } else {
        (req.source.clone(), None)
    };

    let mut built = None;
    if !req.no_compile {
        let compiler = if is_cpp { "c++" } else { "cc" };
        let mut cmd = Command::new(compiler);
        if is_cpp {
            cmd.arg("-std=c++20");
        }
        cmd.args(["-shared", "-fPIC", "-O3"]);
        for dir in &include_dirs {
            cmd.arg("-I").arg(dir);
        }
        for d in &req.defines {
            cmd.arg(format!("-D{d}"));
        }
        // The source's own directory serves `#include "local.h"`.
        if let Some(parent) = req.source.parent()
            && !parent.as_os_str().is_empty()
        {
            cmd.arg("-I").arg(parent);
        }
        cmd.arg("-o").arg(&so_path).arg(&compiled_source).arg("-lm");
        let out = cmd
            .output()
            .map_err(|e| format!("failed to run the compiler `{compiler}`: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "compilation failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        built = Some(so_path.clone());
    }

    let mut stub_path = None;
    if let (Some(ex), Some(so)) = (&extraction, &built)
        && !ex.entries.is_empty()
    {
        let abs = fs::canonicalize(so).unwrap_or_else(|_| so.clone());
        let stub = req.out_dir.join(format!("{module}_fast.py"));
        fs::write(
            &stub,
            render_fast_stub(&module, &abs.to_string_lossy(), &ex.entries),
        )
        .map_err(|e| format!("cannot write {}: {e}", stub.display()))?;
        stub_path = Some(stub);
    }

    Ok(CompileOutput {
        module,
        abi,
        so_path: built,
        compiled_source,
        stub_path,
        extraction,
    })
}
