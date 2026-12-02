//! Phase 9 + Phase 19 Multi-Module AOT Compiler, Venv/PYTHONPATH Resolver & Standalone Bundler (`pyc-linker`).
//!
//! Resolves local Python package/module import graphs (including relative imports, `__init__.py`
//! packages, circular imports, `PYTHONPATH`, and PEP 405 `pyvenv.cfg` `site-packages`), caches
//! compiled `.o` objects in `.pyc_cache/` keyed by content hash, optionally emits DWARF `-g`
//! debug sections, and links either against `libpyc_runtime.so` (fast dev builds) or strictly
//! against `libpyc_runtime.a` (`pyc bundle` self-contained single-file executables).

pub mod packaging;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use pyc_ast::{Mod, Stmt};
use pyc_codegen::{
    AotModuleSpec, AotOptions, BundledAsset, CodegenBackend, LlvmEmitStage, LlvmFilterOptions,
    LlvmStartupConfig, LlvmSubModuleSpec, RuntimeStartupFlags, compile_main_object_with_config,
    compile_multi_main_object_ex, compile_sub_module_object_with_backend, detected_linker_name,
    emit_llvm_stage, find_runtime_static_archive, find_runtime_staticlib, frontend_to_ir,
    link_objects_ex,
};
use pyc_ir::{
    IrModule, NativeStubTable, detect_native_class_methods, detect_native_stubs, dump_module,
};
use pyc_parser::{ParseOptions, parse_bytes};
use pyc_sema::analyze;
use pyc_source::Interner;
use rustc_hash::FxHashSet;

const CACHE_VERSION_TAG: &str = "pyc-aot-cache-v3";
static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Resolves the worker thread count from explicit `jobs`, `PYC_JOBS`, or host CPU count.
pub fn resolve_parallel_jobs(explicit: Option<usize>) -> usize {
    if let Some(j) = explicit {
        return j.max(1);
    }
    if let Ok(raw) = std::env::var("PYC_JOBS")
        && let Ok(parsed) = raw.trim().parse::<usize>()
    {
        return parsed.max(1);
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

/// Pure-safe deterministic parallel map over `items` using `std::thread::scope`.
/// Preserves exact input ordering and returns the first error in index order.
fn par_map_results<T, R, F>(items: &[T], max_jobs: usize, f: F) -> Result<Vec<R>, String>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> Result<R, String> + Sync,
{
    let total = items.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let workers = max_jobs.max(1).min(total);
    if workers <= 1 {
        let mut out = Vec::with_capacity(total);
        for (idx, item) in items.iter().enumerate() {
            out.push(f(idx, item)?);
        }
        return Ok(out);
    }

    let next_idx = AtomicUsize::new(0);
    let slots: Mutex<Vec<Option<Result<R, String>>>> =
        Mutex::new((0..total).map(|_| None).collect());

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next_ref = &next_idx;
            let slots_ref = &slots;
            let f_ref = &f;
            scope.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    let res = f_ref(idx, &items[idx]);
                    if let Ok(mut guard) = slots_ref.lock() {
                        guard[idx] = Some(res);
                    }
                }
            });
        }
    });

    let taken = slots
        .into_inner()
        .map_err(|_| "parallel worker pool mutex poisoned".to_owned())?;
    let mut out = Vec::with_capacity(total);
    for (idx, slot) in taken.into_iter().enumerate() {
        let res = slot.ok_or_else(|| format!("parallel worker missed item {idx}"))?;
        out.push(res?);
    }
    Ok(out)
}

/// Writes `bytes` to `target` atomically via a unique temporary sibling + `rename`, ensuring
/// concurrent builds sharing `.pyc_cache/` never observe partially written `.o` files.
fn write_file_atomic(target: &Path, bytes: &[u8]) -> Result<(), String> {
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut tmp_os = target.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{pid}.{seq}"));
    let tmp_path = PathBuf::from(tmp_os);
    std::fs::write(&tmp_path, bytes)
        .map_err(|e| format!("failed to write temp object '{}': {e}", tmp_path.display()))?;
    if let Err(e) = std::fs::rename(&tmp_path, target) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to commit cached object '{}': {e}",
            target.display()
        ));
    }
    Ok(())
}

/// Compiler inspection artifacts requested via `pyc build --emit=...`.
#[derive(Copy, Clone, Default, Eq, PartialEq, Debug)]
pub struct EmitKinds {
    /// Lowered & optimized `pyc-ir` SSA IR (`.ir`).
    pub ir: bool,
    /// Cranelift CLIF IR (`.clif`).
    pub clif: bool,
    /// Pre-Clang lowered textual LLVM 18 IR (`.ll`).
    pub llvm: bool,
    /// Post-Clang `-O3` optimized LLVM 18 IR (`.opt.ll`).
    pub llvm_opt: bool,
    /// Native target assembly via Clang `-O3 -S` (`.s`).
    pub asm: bool,
}

impl EmitKinds {
    /// Returns `true` if at least one inspection artifact is requested.
    pub fn any(self) -> bool {
        self.ir || self.clif || self.llvm || self.llvm_opt || self.asm
    }

    /// Parses a comma-separated `--emit` list (`ir,clif,llvm,llvm-opt,asm`) and merges into `self`.
    pub fn parse_into(&mut self, spec: &str) -> Result<(), String> {
        for part in spec.split(',') {
            match part.trim() {
                "" => {}
                "ir" => self.ir = true,
                "clif" => self.clif = true,
                "llvm" => self.llvm = true,
                "llvm-opt" => self.llvm_opt = true,
                "asm" => self.asm = true,
                other => {
                    return Err(format!(
                        "unknown --emit kind '{other}' (expected ir, clif, llvm, llvm-opt, asm)"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Configuration for multi-module AOT builds and standalone `pyc bundle` executables.
#[derive(Clone, Debug, Default)]
pub struct LinkOptions {
    pub aot: AotOptions,
    /// Additional search directories for AOT module resolution (beyond the entry script's dir).
    pub search_paths: Vec<PathBuf>,
    /// Optional incremental `.o` cache directory (defaults to `<entry_dir>/.pyc_cache`).
    pub cache_dir: Option<PathBuf>,
    /// Explicit `__package__` for `__main__` (`None` for scripts -> `None`; `Some("")` for top-level `-m` -> `""`; `Some("pkg")` for packages).
    pub main_package: Option<String>,
    /// When `true`, strictly links `libpyc_runtime.a` (ZERO `libpyc_runtime.so` dependency),
    /// sets `sys.frozen = True`, and bundles reachable pure-Python modules into the binary.
    pub bundle_static: bool,
    /// Extra module names explicitly bundled into the binary (e.g. dynamically imported modules).
    pub extra_modules: Vec<String>,
    /// Static data assets embedded into the binary (accessible via `import pyc_bundle`).
    pub assets: Vec<BundledAsset>,
    /// Runtime flags embedded into compiled `main()` (`-O`/`-OO`, `-I`, `-u`, `frozen`).
    pub startup_flags: RuntimeStartupFlags,
    /// Optional explicit PEP 405 virtual environment directory (`--venv <dir>`).
    pub venv_dir: Option<PathBuf>,
    /// Optional override for `__main__.__file__` (set to `Some("")` for `pyc -c` inline code so
    /// temporary file paths do not leak into `__file__` or `sys.path`).
    pub main_file_override: Option<String>,
    /// Optional inspection artifacts to emit alongside the compiled binary (`--emit=...`).
    pub emit: EmitKinds,
    /// Optional parallel compilation thread budget (`None` -> `PYC_JOBS` or host CPU count).
    pub jobs: Option<usize>,
}

/// Summary returned by [`build_project_executable`].
#[derive(Clone, Debug)]
pub struct LinkReport {
    pub exe_path: PathBuf,
    pub main_file: PathBuf,
    pub sub_modules: Vec<String>,
    pub cache_hits: usize,
    pub compiled_count: usize,
    pub bundled_assets: usize,
    pub emitted_files: Vec<PathBuf>,
    pub parallel_jobs: usize,
    pub linker_used: String,
}

/// Lowered IR for a single reachable AOT sub-module returned by [`lower_project_ir`].
#[derive(Clone, Debug)]
pub struct CompiledSubModuleIr {
    pub spec: AotModuleSpec,
    pub ir: IrModule,
}

/// Full lowered IR graph for a single-file or multi-module Python project.
#[derive(Clone, Debug)]
pub struct CompiledProjectIr {
    pub main_ir: IrModule,
    pub main_file: PathBuf,
    pub main_file_str: String,
    pub encoded_pkg: String,
    pub sub_modules: Vec<CompiledSubModuleIr>,
}

#[derive(Clone, Debug)]
struct DiscoveredModule {
    module_name: String,
    file_path: PathBuf,
    package: String,
    source_bytes: Vec<u8>,
}

/// Collects module search directories in CPython resolution order:
/// entry dir (unless isolated), explicit search paths, `PYTHONPATH` (unless isolated),
/// and PEP 405 `pyvenv.cfg` `site-packages` + `.pth` directories (unless isolated without `--venv`).
pub fn collect_search_paths(
    entry_dir: Option<&Path>,
    explicit_paths: &[PathBuf],
    venv_dir: Option<&Path>,
    isolated: bool,
    include_stdlib: bool,
) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };

    if !isolated && let Some(ed) = entry_dir {
        push(ed.to_path_buf());
    }
    for p in explicit_paths {
        push(p.clone());
    }
    if !isolated && let Ok(pp) = std::env::var("PYTHONPATH") {
        for part in pp.split(':').filter(|s| !s.is_empty()) {
            push(PathBuf::from(part));
        }
    }
    let venv = if isolated {
        venv_dir.and_then(pyc_rt::venv::inspect_venv_root)
    } else {
        pyc_rt::venv::discover_venv(venv_dir)
    };
    if let Some(info) = venv {
        for sp in info.site_packages {
            push(sp);
        }
        if info.include_system_site_packages {
            let sys_dist = PathBuf::from("/usr/lib/python3/dist-packages");
            if sys_dist.is_dir() {
                push(sys_dist);
            }
        }
    }
    if include_stdlib {
        let stdlib = PathBuf::from("/usr/lib/python3.14");
        if stdlib.is_dir() {
            push(stdlib);
        }
    }
    dirs
}

/// Resolves a module name for `pyc -m <mod>` execution into `(entry_file_path, __package__)`.
///
/// Packages resolve to `<pkg>/__main__.py` with `__package__ = "<pkg>"`, matching CPython.
pub fn resolve_module_entry(
    mod_name: &str,
    search_dirs: &[PathBuf],
) -> Result<(PathBuf, String), String> {
    if mod_name.is_empty() {
        return Err("empty module name for -m".to_owned());
    }
    let rel: PathBuf = mod_name.split('.').collect();
    for dir in search_dirs {
        let pkg_dir = dir.join(&rel);
        if pkg_dir.join("__init__.py").is_file() {
            let pkg_main = pkg_dir.join("__main__.py");
            if pkg_main.is_file() {
                return Ok((pkg_main, mod_name.to_owned()));
            }
            return Err(format!(
                "No module named {mod_name}.__main__; '{mod_name}' is a package and cannot be directly executed"
            ));
        }
        let mod_py = dir.join(&rel).with_extension("py");
        if mod_py.is_file() {
            let pkg = mod_name
                .rsplit_once('.')
                .map(|(p, _)| p.to_owned())
                .unwrap_or_default();
            return Ok((mod_py, pkg));
        }
    }
    Err(format!("No module named {mod_name}"))
}

/// Returns `true` for modules already provided natively by `pyc-rt` / `pyc-stdlib` (so bundling
/// does not pull in `/usr/lib/python3.14/<mod>.py` copies that would shadow native modules).
fn is_native_runtime_module(name: &str) -> bool {
    let top = name.split('.').next().unwrap_or(name);
    matches!(
        top,
        "builtins"
            | "sys"
            | "math"
            | "time"
            | "gc"
            | "weakref"
            | "threading"
            | "_thread"
            | "queue"
            | "asyncio"
            | "asyncio.subprocess"
            | "contextvars"
            | "pyc_bundle"
            | "io"
            | "_io"
            | "os"
            | "posix"
            | "posixpath"
            | "ntpath"
            | "pathlib"
            | "shutil"
            | "tempfile"
            | "collections"
            | "_collections"
            | "itertools"
            | "_itertools"
            | "functools"
            | "_functools"
            | "operator"
            | "_operator"
            | "bisect"
            | "_bisect"
            | "heapq"
            | "_heapq"
            | "json"
            | "_json"
            | "struct"
            | "_struct"
            | "base64"
            | "hashlib"
            | "_hashlib"
            | "random"
            | "_random"
            | "csv"
            | "string"
            | "copy"
            | "fractions"
            | "enum"
            | "dataclasses"
            | "re"
            | "_sre"
            | "socket"
            | "_socket"
            | "select"
            | "selectors"
            | "ssl"
            | "_ssl"
            | "subprocess"
            | "errno"
            | "platform"
            | "argparse"
            | "unittest"
            | "zlib"
            | "ctypes"
            | "_ctypes"
            | "array"
            | "pyc_dlpack"
            | "_decimal"
            | "decimal"
            | "warnings"
            | "_warnings"
            | "traceback"
            | "inspect"
            | "_bz2"
            | "bz2"
            | "_sqlite3"
            | "sqlite3"
            | "datetime"
            | "zoneinfo"
            | "_zoneinfo"
            | "calendar"
            | "gzip"
            | "lzma"
            | "_lzma"
            | "compression"
            | "zstd"
            | "zipfile"
            | "tarfile"
            | "pickle"
            | "_pickle"
            | "logging"
            | "concurrent"
            | "multiprocessing"
            | "abc"
            | "typing"
            | "http"
            | "urllib"
            | "email"
            | "xml"
            | "html"
            | "ipaddress"
            | "uuid"
            | "secrets"
            | "hmac"
            | "types"
            | "zipimport"
            | "importlib"
    )
}

/// Discovers all reachable local/venv modules and lowers `__main__` plus every sub-module into
/// verified (and optionally optimized) [`IrModule`]s without linking an executable.
pub fn lower_project_ir(
    entry_file: &Path,
    options: &LinkOptions,
) -> Result<CompiledProjectIr, String> {
    let entry_abs = std::fs::canonicalize(entry_file).unwrap_or_else(|_| entry_file.to_path_buf());
    let entry_dir = entry_abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let isolated = options.startup_flags.isolated;
    let effective_entry_dir = if options.main_file_override.as_deref() == Some("") {
        None
    } else {
        Some(entry_dir.as_path())
    };
    let search_dirs = collect_search_paths(
        effective_entry_dir,
        &options.search_paths,
        options.venv_dir.as_deref(),
        isolated,
        false,
    );
    let stdlib_dirs: Vec<PathBuf> = if options.bundle_static {
        let p = PathBuf::from("/usr/lib/python3.14");
        if p.is_dir() { vec![p] } else { Vec::new() }
    } else {
        Vec::new()
    };

    let main_bytes = std::fs::read(&entry_abs)
        .map_err(|e| format!("failed to read entry '{}': {e}", entry_abs.display()))?;

    let main_parsed = parse_bytes(&main_bytes, ParseOptions::for_version(options.aot.version));
    if main_parsed.has_errors() {
        let msgs: Vec<String> = main_parsed
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.message.clone())
            .collect();
        return Err(format!(
            "syntax error(s) in '{}':\n{}",
            entry_abs.display(),
            msgs.join("\n")
        ));
    }

    let mut visited: FxHashSet<String> = FxHashSet::default();
    let mut queue: VecDeque<String> = VecDeque::new();
    let mut discovered: Vec<DiscoveredModule> = Vec::new();

    let main_pkg_str = options.main_package.as_deref().unwrap_or("");
    if !main_pkg_str.is_empty() {
        enqueue_with_parents(main_pkg_str, &mut visited, &mut queue);
    }
    for extra in &options.extra_modules {
        enqueue_with_parents(extra, &mut visited, &mut queue);
    }
    for dep in extract_imports(&main_parsed.module, &main_parsed.interner, main_pkg_str) {
        enqueue_with_parents(&dep, &mut visited, &mut queue);
    }

    while let Some(mod_name) = queue.pop_front() {
        let found = find_local_module(&mod_name, &search_dirs).or_else(|| {
            if options.bundle_static && !is_native_runtime_module(&mod_name) {
                find_local_module(&mod_name, &stdlib_dirs)
            } else {
                None
            }
        });
        if let Some((path, is_pkg)) = found {
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("failed to read module '{}': {e}", path.display()))?;
            let package = if is_pkg {
                mod_name.clone()
            } else {
                mod_name
                    .rsplit_once('.')
                    .map(|(p, _)| p.to_owned())
                    .unwrap_or_default()
            };
            let parsed = parse_bytes(&bytes, ParseOptions::for_version(options.aot.version));
            if !parsed.has_errors() {
                for dep in extract_imports(&parsed.module, &parsed.interner, &package) {
                    enqueue_with_parents(&dep, &mut visited, &mut queue);
                }
            }
            discovered.push(DiscoveredModule {
                module_name: mod_name,
                file_path: path,
                package,
                source_bytes: bytes,
            });
        }
    }

    discovered.sort_by(|a, b| a.module_name.cmp(&b.module_name));

    let parallel_jobs = resolve_parallel_jobs(options.jobs);
    let stub_entries = par_map_results(&discovered, parallel_jobs, |_idx, dm| {
        let parsed = parse_bytes(
            &dm.source_bytes,
            ParseOptions::for_version(options.aot.version),
        );
        if parsed.has_errors() {
            return Ok(None);
        }
        let sema = analyze(&parsed.module, &parsed.interner);
        let funcs = detect_native_stubs(&parsed.module, &parsed.interner, &sema);
        let (cls_methods, cls_aliases) =
            detect_native_class_methods(&parsed.module, &parsed.interner, &sema);
        Ok(Some((
            dm.module_name.clone(),
            funcs,
            cls_methods,
            cls_aliases,
        )))
    })?;
    let mut stub_table = NativeStubTable::default();
    for (mod_name, funcs, cls_methods, cls_aliases) in stub_entries.into_iter().flatten() {
        stub_table.insert_module(&mod_name, funcs);
        stub_table.insert_class_methods(&mod_name, cls_methods);
        stub_table.insert_class_aliases(&mod_name, cls_aliases);
    }

    let eff_opt_level = options
        .aot
        .optimize_level
        .max(options.startup_flags.optimize);
    let mut aot_options = options.aot.clone();
    aot_options.optimize_level = eff_opt_level;
    aot_options.native_stubs = Arc::new(stub_table);

    let mut main_aot = aot_options.clone();
    main_aot.source_path = Some(match options.main_file_override.as_deref() {
        Some("") => PathBuf::from("<string>"),
        Some(custom) => PathBuf::from(custom),
        None => entry_abs.clone(),
    });
    let main_ir = frontend_to_ir("__main__", &main_bytes, main_aot)?;
    let base_func_offset: u32 = ((main_ir.functions.len() as u32) + 1024).max(4096);

    let sub_modules = par_map_results(&discovered, parallel_jobs, |idx, dm| {
        let sym_prefix = format!("pyc_m{idx}_");
        let func_id_offset = base_func_offset.saturating_add((idx as u32).saturating_mul(4096));

        let mut sub_aot = aot_options.clone();
        sub_aot.source_path = Some(dm.file_path.clone());
        let sub_ir = frontend_to_ir(&dm.module_name, &dm.source_bytes, sub_aot)?;
        Ok(CompiledSubModuleIr {
            spec: AotModuleSpec {
                module_name: dm.module_name.clone(),
                file_path: dm.file_path.to_string_lossy().into_owned(),
                package: dm.package.clone(),
                sym_prefix,
                func_id_offset,
            },
            ir: sub_ir,
        })
    })?;

    let main_file_str = options
        .main_file_override
        .clone()
        .unwrap_or_else(|| entry_abs.to_string_lossy().into_owned());
    let encoded_pkg = match options.main_package.as_deref() {
        None => String::new(),
        Some("") => "\0".to_owned(),
        Some(p) => p.to_owned(),
    };

    Ok(CompiledProjectIr {
        main_ir,
        main_file: entry_abs,
        main_file_str,
        encoded_pkg,
        sub_modules,
    })
}

fn append_suffix(base: &Path, suffix: &str) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Discovers all local `.py` / package `__init__.py` dependencies reachable from `entry_file`,
/// compiles each sub-module with content-hashed `.pyc_cache/` object caching, compiles `__main__`,
/// and links everything into a standalone native executable at `output_exe`.
pub fn build_project_executable(
    entry_file: &Path,
    output_exe: &Path,
    options: &LinkOptions,
) -> Result<LinkReport, String> {
    let entry_abs = std::fs::canonicalize(entry_file).unwrap_or_else(|_| entry_file.to_path_buf());
    let entry_dir = entry_abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let isolated = options.startup_flags.isolated;
    let effective_entry_dir = if options.main_file_override.as_deref() == Some("") {
        None
    } else {
        Some(entry_dir.as_path())
    };
    let search_dirs = collect_search_paths(
        effective_entry_dir,
        &options.search_paths,
        options.venv_dir.as_deref(),
        isolated,
        false,
    );
    let stdlib_dirs: Vec<PathBuf> = if options.bundle_static {
        let p = PathBuf::from("/usr/lib/python3.14");
        if p.is_dir() { vec![p] } else { Vec::new() }
    } else {
        Vec::new()
    };

    let main_bytes = std::fs::read(&entry_abs)
        .map_err(|e| format!("failed to read entry '{}': {e}", entry_abs.display()))?;

    let main_parsed = parse_bytes(&main_bytes, ParseOptions::for_version(options.aot.version));
    if main_parsed.has_errors() {
        let msgs: Vec<String> = main_parsed
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.message.clone())
            .collect();
        return Err(format!(
            "syntax error(s) in '{}':\n{}",
            entry_abs.display(),
            msgs.join("\n")
        ));
    }

    // BFS over static import statements to discover all local/venv (and bundled pure-Python) modules.
    let mut visited: FxHashSet<String> = FxHashSet::default();
    let mut queue: VecDeque<String> = VecDeque::new();
    let mut discovered: Vec<DiscoveredModule> = Vec::new();

    let main_pkg_str = options.main_package.as_deref().unwrap_or("");
    if !main_pkg_str.is_empty() {
        enqueue_with_parents(main_pkg_str, &mut visited, &mut queue);
    }
    for extra in &options.extra_modules {
        enqueue_with_parents(extra, &mut visited, &mut queue);
    }
    for dep in extract_imports(&main_parsed.module, &main_parsed.interner, main_pkg_str) {
        enqueue_with_parents(&dep, &mut visited, &mut queue);
    }

    while let Some(mod_name) = queue.pop_front() {
        let found = find_local_module(&mod_name, &search_dirs).or_else(|| {
            if options.bundle_static && !is_native_runtime_module(&mod_name) {
                find_local_module(&mod_name, &stdlib_dirs)
            } else {
                None
            }
        });
        if let Some((path, is_pkg)) = found {
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("failed to read module '{}': {e}", path.display()))?;
            let package = if is_pkg {
                mod_name.clone()
            } else {
                mod_name
                    .rsplit_once('.')
                    .map(|(p, _)| p.to_owned())
                    .unwrap_or_default()
            };
            let parsed = parse_bytes(&bytes, ParseOptions::for_version(options.aot.version));
            if !parsed.has_errors() {
                for dep in extract_imports(&parsed.module, &parsed.interner, &package) {
                    enqueue_with_parents(&dep, &mut visited, &mut queue);
                }
            }
            discovered.push(DiscoveredModule {
                module_name: mod_name,
                file_path: path,
                package,
                source_bytes: bytes,
            });
        }
    }

    // Sort deterministically so `sym_prefix` & `func_id_offset` are stable across incremental builds!
    discovered.sort_by(|a, b| a.module_name.cmp(&b.module_name));

    let cache_dir = options
        .cache_dir
        .clone()
        .unwrap_or_else(|| entry_dir.join(".pyc_cache"));
    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("failed to create cache dir '{}': {e}", cache_dir.display()))?;

    // Project-wide native stub table: forwarding `__pyc_native__` wrappers (from `pyc bindgen`)
    // are resolved at every importing call site into direct unboxed native calls.
    let parallel_jobs = resolve_parallel_jobs(options.jobs);
    let stub_entries = par_map_results(&discovered, parallel_jobs, |_idx, dm| {
        let parsed = parse_bytes(
            &dm.source_bytes,
            ParseOptions::for_version(options.aot.version),
        );
        if parsed.has_errors() {
            return Ok(None);
        }
        let sema = analyze(&parsed.module, &parsed.interner);
        let funcs = detect_native_stubs(&parsed.module, &parsed.interner, &sema);
        let (cls_methods, cls_aliases) =
            detect_native_class_methods(&parsed.module, &parsed.interner, &sema);
        Ok(Some((
            dm.module_name.clone(),
            funcs,
            cls_methods,
            cls_aliases,
        )))
    })?;
    let mut stub_table = NativeStubTable::default();
    for (mod_name, funcs, cls_methods, cls_aliases) in stub_entries.into_iter().flatten() {
        stub_table.insert_module(&mod_name, funcs);
        stub_table.insert_class_methods(&mod_name, cls_methods);
        stub_table.insert_class_aliases(&mod_name, cls_aliases);
    }
    let stub_fingerprint = stub_table.fingerprint();
    let eff_opt_level = options
        .aot
        .optimize_level
        .max(options.startup_flags.optimize);
    let mut emit = options.emit;
    if options.aot.emit_clif {
        emit.clif = true;
    }
    let mut aot_options = options.aot.clone();
    aot_options.optimize_level = eff_opt_level;
    aot_options.native_stubs = Arc::new(stub_table);
    if emit.clif && aot_options.backend == CodegenBackend::Cranelift {
        aot_options.emit_clif = true;
    }

    let repro = aot_options.reproducible;
    let repro_entry_name = entry_abs
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "__main__.py".to_owned());

    let mut main_aot = aot_options.clone();
    main_aot.source_path = Some(match options.main_file_override.as_deref() {
        Some("") => PathBuf::from("<string>"),
        Some(custom) => PathBuf::from(custom),
        None if repro => PathBuf::from(&repro_entry_name),
        None => entry_abs.clone(),
    });
    let main_ir = frontend_to_ir("__main__", &main_bytes, main_aot)?;
    let base_func_offset: u32 = ((main_ir.functions.len() as u32) + 1024).max(4096);

    let need_sub_emit = emit.any();
    let backend_tag = match aot_options.backend {
        CodegenBackend::Cranelift => "cranelift",
        CodegenBackend::Llvm => "llvm",
    };
    let target_tag = aot_options.target_triple.as_deref().unwrap_or("native");

    struct SubCompileResult {
        spec: AotModuleSpec,
        obj_path: PathBuf,
        cache_hit: bool,
        emit_data: Option<(IrModule, Option<String>)>,
    }

    let sub_results = par_map_results(&discovered, parallel_jobs, |idx, dm| {
        let sym_prefix = format!("pyc_m{idx}_");
        let func_id_offset = base_func_offset.saturating_add((idx as u32).saturating_mul(4096));

        let key = hash_module_cache_key(
            &dm.module_name,
            &sym_prefix,
            func_id_offset,
            aot_options.optimize,
            eff_opt_level,
            aot_options.debug_info,
            backend_tag,
            target_tag,
            &dm.source_bytes,
            &stub_fingerprint,
        );
        let obj_path = cache_dir.join(format!("{key}.o"));

        let canonical_sub_path = if repro {
            format!("{}.py", dm.module_name.replace('.', "/"))
        } else {
            dm.file_path.to_string_lossy().into_owned()
        };
        let spec = AotModuleSpec {
            module_name: dm.module_name.clone(),
            file_path: canonical_sub_path.clone(),
            package: dm.package.clone(),
            sym_prefix: sym_prefix.clone(),
            func_id_offset,
        };

        if obj_path.is_file() && !need_sub_emit && !repro {
            return Ok(SubCompileResult {
                spec,
                obj_path,
                cache_hit: true,
                emit_data: None,
            });
        }

        let mut sub_aot = aot_options.clone();
        sub_aot.source_path = Some(if repro {
            PathBuf::from(&canonical_sub_path)
        } else {
            dm.file_path.clone()
        });
        let sub_ir = frontend_to_ir(&dm.module_name, &dm.source_bytes, sub_aot)?;
        if sub_ir.functions.len() >= 4096 {
            return Err(format!(
                "module '{}' exceeds 4096 functions per AOT unit",
                dm.module_name
            ));
        }
        let compiled = compile_sub_module_object_with_backend(
            &sub_ir,
            &sym_prefix,
            func_id_offset,
            &aot_options,
            emit.clif,
        )?;
        write_file_atomic(&obj_path, &compiled.object_bytes)?;
        let emit_data = if need_sub_emit {
            Some((sub_ir, compiled.clif_ir))
        } else {
            None
        };
        Ok(SubCompileResult {
            spec,
            obj_path,
            cache_hit: false,
            emit_data,
        })
    })?;

    let mut sub_specs: Vec<AotModuleSpec> = Vec::with_capacity(sub_results.len());
    let mut sub_irs_for_emit: Vec<(AotModuleSpec, IrModule, Option<String>)> = Vec::new();
    let mut obj_paths: Vec<PathBuf> = Vec::with_capacity(sub_results.len() + 1);
    let mut cache_hits = 0usize;
    let mut compiled_count = 0usize;

    for res in sub_results {
        if res.cache_hit {
            cache_hits += 1;
        } else {
            compiled_count += 1;
        }
        if let Some((sub_ir, clif_ir)) = res.emit_data {
            sub_irs_for_emit.push((res.spec.clone(), sub_ir, clif_ir));
        }
        sub_specs.push(res.spec);
        obj_paths.push(res.obj_path);
    }

    // Compile `__main__` object (linking startup registration of all sub-modules, flags, and assets).
    let main_file_str = options.main_file_override.clone().unwrap_or_else(|| {
        if repro {
            repro_entry_name.clone()
        } else {
            entry_abs.to_string_lossy().into_owned()
        }
    });
    let eff_flags = RuntimeStartupFlags {
        optimize: eff_opt_level,
        isolated,
        unbuffered: options.startup_flags.unbuffered,
        frozen: options.startup_flags.frozen || options.bundle_static,
    };
    let encoded_pkg = match options.main_package.as_deref() {
        None => "",
        Some("") => "\0",
        Some(p) => p,
    };
    let mut sorted_assets = options.assets.clone();
    if repro {
        sorted_assets.sort_by(|a, b| a.name.cmp(&b.name));
    }
    let main_obj = compile_main_object_with_config(
        &main_ir,
        &main_file_str,
        encoded_pkg,
        &sub_specs,
        &aot_options,
        &eff_flags,
        &sorted_assets,
    )?;
    let main_obj_path = output_exe.with_extension("main.pyc.o");
    std::fs::write(&main_obj_path, &main_obj.object_bytes)
        .map_err(|e| format!("failed to write main object: {e}"))?;
    compiled_count += 1;

    // Emit requested compiler inspection artifacts (`--emit=ir,clif,llvm,llvm-opt,asm`).
    let mut emitted_files: Vec<PathBuf> = Vec::new();
    if emit.any() {
        let multi = !sub_specs.is_empty();
        let emit_dir = if multi {
            let d = append_suffix(output_exe, ".emit");
            std::fs::create_dir_all(&d)
                .map_err(|e| format!("failed to create emit dir '{}': {e}", d.display()))?;
            Some(d)
        } else {
            None
        };
        let path_for = |mod_stem: &str, ext: &str| -> PathBuf {
            if let Some(ref d) = emit_dir {
                d.join(format!("{mod_stem}.{ext}"))
            } else {
                append_suffix(output_exe, &format!(".{ext}"))
            }
        };

        let llvm_specs: Vec<LlvmSubModuleSpec> = sub_specs
            .iter()
            .map(|s| LlvmSubModuleSpec {
                module_name: s.module_name.clone(),
                file_path: s.file_path.clone(),
                package: s.package.clone(),
                sym_prefix: s.sym_prefix.clone(),
            })
            .collect();
        let llvm_cfg = LlvmStartupConfig {
            optimize: eff_flags.optimize,
            isolated: eff_flags.isolated,
            unbuffered: eff_flags.unbuffered,
            frozen: eff_flags.frozen,
            debug_info: aot_options.debug_info,
            assets: options
                .assets
                .iter()
                .map(|a| (a.name.clone(), a.bytes.clone()))
                .collect(),
            target_triple: aot_options.target_triple.clone(),
        };
        let no_filter = LlvmFilterOptions::default();

        if emit.ir {
            let p = path_for("__main__", "ir");
            std::fs::write(&p, dump_module(&main_ir))
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }
        if emit.clif {
            let clif_text = if aot_options.backend == CodegenBackend::Cranelift {
                main_obj.clif_ir.clone().unwrap_or_default()
            } else {
                compile_multi_main_object_ex(
                    &main_ir,
                    &main_file_str,
                    encoded_pkg,
                    &sub_specs,
                    true,
                    aot_options.debug_info,
                    &eff_flags,
                    &options.assets,
                )?
                .clif_ir
                .unwrap_or_default()
            };
            let p = path_for("__main__", "clif");
            std::fs::write(&p, clif_text)
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }
        if emit.llvm {
            let txt = emit_llvm_stage(
                &main_ir,
                "pyc_main_",
                0,
                &main_file_str,
                encoded_pkg,
                &llvm_specs,
                true,
                &llvm_cfg,
                LlvmEmitStage::Lowered,
                &no_filter,
            )?;
            let p = path_for("__main__", "ll");
            std::fs::write(&p, txt)
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }
        if emit.llvm_opt {
            let txt = emit_llvm_stage(
                &main_ir,
                "pyc_main_",
                0,
                &main_file_str,
                encoded_pkg,
                &llvm_specs,
                true,
                &llvm_cfg,
                LlvmEmitStage::Optimized,
                &no_filter,
            )?;
            let p = path_for("__main__", "opt.ll");
            std::fs::write(&p, txt)
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }
        if emit.asm {
            let txt = emit_llvm_stage(
                &main_ir,
                "pyc_main_",
                0,
                &main_file_str,
                encoded_pkg,
                &llvm_specs,
                true,
                &llvm_cfg,
                LlvmEmitStage::Assembly,
                &no_filter,
            )?;
            let p = path_for("__main__", "s");
            std::fs::write(&p, txt)
                .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
            emitted_files.push(p);
        }

        for (spec, sub_ir, sub_clif) in &sub_irs_for_emit {
            let stem = spec.module_name.replace('.', "_");
            if emit.ir {
                let p = path_for(&stem, "ir");
                std::fs::write(&p, dump_module(sub_ir))
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
            if emit.clif
                && let Some(clif) = sub_clif
            {
                let p = path_for(&stem, "clif");
                std::fs::write(&p, clif)
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
            if emit.llvm {
                let txt = emit_llvm_stage(
                    sub_ir,
                    &spec.sym_prefix,
                    spec.func_id_offset,
                    "",
                    "",
                    &[],
                    false,
                    &llvm_cfg,
                    LlvmEmitStage::Lowered,
                    &no_filter,
                )?;
                let p = path_for(&stem, "ll");
                std::fs::write(&p, txt)
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
            if emit.llvm_opt {
                let txt = emit_llvm_stage(
                    sub_ir,
                    &spec.sym_prefix,
                    spec.func_id_offset,
                    "",
                    "",
                    &[],
                    false,
                    &llvm_cfg,
                    LlvmEmitStage::Optimized,
                    &no_filter,
                )?;
                let p = path_for(&stem, "opt.ll");
                std::fs::write(&p, txt)
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
            if emit.asm {
                let txt = emit_llvm_stage(
                    sub_ir,
                    &spec.sym_prefix,
                    spec.func_id_offset,
                    "",
                    "",
                    &[],
                    false,
                    &llvm_cfg,
                    LlvmEmitStage::Assembly,
                    &no_filter,
                )?;
                let p = path_for(&stem, "s");
                std::fs::write(&p, txt)
                    .map_err(|e| format!("failed to write '{}': {e}", p.display()))?;
                emitted_files.push(p);
            }
        }
    }

    let mut all_objs: Vec<&Path> = Vec::with_capacity(obj_paths.len() + 1);
    all_objs.push(main_obj_path.as_path());
    for p in &obj_paths {
        all_objs.push(p.as_path());
    }

    let link_res = if options.bundle_static {
        let rt_archive = find_runtime_static_archive()?;
        link_objects_ex(&all_objs, &rt_archive, output_exe, true, repro)
    } else {
        let rt_lib = find_runtime_staticlib()?;
        link_objects_ex(&all_objs, &rt_lib, output_exe, false, repro)
    };
    let _ = std::fs::remove_file(&main_obj_path);
    link_res?;

    Ok(LinkReport {
        exe_path: output_exe.to_path_buf(),
        main_file: entry_abs,
        sub_modules: sub_specs.into_iter().map(|s| s.module_name).collect(),
        cache_hits,
        compiled_count,
        bundled_assets: options.assets.len(),
        emitted_files,
        parallel_jobs,
        linker_used: detected_linker_name().to_owned(),
    })
}

fn enqueue_with_parents(
    mod_name: &str,
    visited: &mut FxHashSet<String>,
    queue: &mut VecDeque<String>,
) {
    if mod_name.is_empty() {
        return;
    }
    // Enqueue all ancestor packages (`a`, `a.b`, `a.b.c`) so package `__init__.py` is always compiled.
    let parts: Vec<&str> = mod_name.split('.').collect();
    for end in 1..=parts.len() {
        let prefix = parts[..end].join(".");
        if visited.insert(prefix.clone()) {
            queue.push_back(prefix);
        }
    }
}

fn find_local_module(mod_name: &str, search_dirs: &[PathBuf]) -> Option<(PathBuf, bool)> {
    let rel: PathBuf = mod_name.split('.').collect();
    for dir in search_dirs {
        let pkg_init = dir.join(&rel).join("__init__.py");
        if pkg_init.is_file() {
            return Some((pkg_init, true));
        }
        let mod_py = dir.join(&rel).with_extension("py");
        if mod_py.is_file() {
            return Some((mod_py, false));
        }
    }
    None
}

fn resolve_relative_import(package: &str, level: u32, module: Option<&str>) -> Option<String> {
    if level == 0 {
        return module.map(str::to_owned);
    }
    if package.is_empty() {
        return None;
    }
    let parts: Vec<&str> = package.split('.').collect();
    let up = (level as usize).saturating_sub(1);
    if up > parts.len() {
        return None;
    }
    let base_parts = &parts[..parts.len() - up];
    match (base_parts.is_empty(), module) {
        (true, Some(m)) if !m.is_empty() => Some(m.to_owned()),
        (true, _) => None,
        (false, Some(m)) if !m.is_empty() => Some(format!("{}.{m}", base_parts.join("."))),
        (false, _) => Some(base_parts.join(".")),
    }
}

fn extract_imports(ast: &Mod, interner: &Interner, current_pkg: &str) -> Vec<String> {
    let mut out = Vec::new();
    match ast {
        Mod::Module(m) => walk_stmts(&m.body, interner, current_pkg, &mut out),
        Mod::Interactive(i) => walk_stmts(&i.body, interner, current_pkg, &mut out),
        Mod::Expression(_) | Mod::FunctionType(_) => {}
    }
    out
}

fn walk_stmts(stmts: &[Stmt], interner: &Interner, current_pkg: &str, out: &mut Vec<String>) {
    for stmt in stmts {
        match stmt {
            Stmt::Import(imp) => {
                for alias in &imp.names {
                    let name = interner.resolve(alias.name);
                    if !name.is_empty() {
                        out.push(name.to_owned());
                    }
                }
            }
            Stmt::ImportFrom(imp) => {
                let mod_str = imp.module.map(|m| interner.resolve(m));
                if let Some(base) = resolve_relative_import(current_pkg, imp.level, mod_str) {
                    out.push(base.clone());
                    for alias in &imp.names {
                        let attr = interner.resolve(alias.name);
                        if attr != "*" {
                            // Also probe `<base>.<attr>` in case `from pkg import submod` imports a submodule!
                            out.push(format!("{base}.{attr}"));
                        }
                    }
                }
            }
            Stmt::FunctionDef(f) => walk_stmts(&f.body, interner, current_pkg, out),
            Stmt::ClassDef(c) => walk_stmts(&c.body, interner, current_pkg, out),
            Stmt::If(i) => {
                walk_stmts(&i.body, interner, current_pkg, out);
                walk_stmts(&i.orelse, interner, current_pkg, out);
            }
            Stmt::For(f) => {
                walk_stmts(&f.body, interner, current_pkg, out);
                walk_stmts(&f.orelse, interner, current_pkg, out);
            }
            Stmt::While(w) => {
                walk_stmts(&w.body, interner, current_pkg, out);
                walk_stmts(&w.orelse, interner, current_pkg, out);
            }
            Stmt::With(w) => walk_stmts(&w.body, interner, current_pkg, out),
            Stmt::Try(t) => {
                walk_stmts(&t.body, interner, current_pkg, out);
                for h in &t.handlers {
                    walk_stmts(&h.body, interner, current_pkg, out);
                }
                walk_stmts(&t.orelse, interner, current_pkg, out);
                walk_stmts(&t.finalbody, interner, current_pkg, out);
            }
            Stmt::Match(m) => {
                for case in &m.cases {
                    walk_stmts(&case.body, interner, current_pkg, out);
                }
            }
            _ => {}
        }
    }
}

/// 128-bit double FNV-1a content hash for fast deterministic incremental `.o` cache keys.
#[allow(clippy::too_many_arguments)]
fn hash_module_cache_key(
    module_name: &str,
    sym_prefix: &str,
    func_id_offset: u32,
    optimize: bool,
    optimize_level: u8,
    debug_info: bool,
    backend_tag: &str,
    target_tag: &str,
    source_bytes: &[u8],
    stub_fingerprint: &str,
) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ u64::from(b.wrapping_add(31))).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    feed(CACHE_VERSION_TAG.as_bytes());
    feed(b"|");
    feed(module_name.as_bytes());
    feed(b"|");
    feed(sym_prefix.as_bytes());
    feed(b"|");
    feed(&func_id_offset.to_le_bytes());
    feed(&[u8::from(optimize), optimize_level, u8::from(debug_info)]);
    feed(b"|");
    feed(backend_tag.as_bytes());
    feed(b"|");
    feed(target_tag.as_bytes());
    feed(b"|");
    feed(source_bytes);
    feed(b"|");
    feed(stub_fingerprint.as_bytes());
    format!("{h1:016x}{h2:016x}")
}
