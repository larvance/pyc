//! Phase 15 Optional LLVM `-O3` Backend (`pyc-codegen-llvm`):
//! Pure-safe Rust textual LLVM 18 IR (`.ll`) emitter + `clang -O3 -march=native -c` object compiler.
//!
//! Exports the exact same C-ABI symbols (`pyc_main_*`, `pyc_thunk_*`, `main`) as Cranelift
//! `pyc-codegen`, linking seamlessly against `libpyc_runtime.{so,a}`, while unlocking full LLVM
//! `-O3` auto-vectorization (SSE4.2/AVX2), loop unrolling, GVN, LICM, and `!prof` PGO branch weights.

use std::fmt::Write as _;
use std::process::Command;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId,
    MathBinaryOp, MathUnaryOp, NativeTy, Terminator, UnaryOpKind, ValueId,
};
use pyc_rt::PyVal;
use pyc_rt::ops::{
    BINOP_ADD, BINOP_BITAND, BINOP_BITOR, BINOP_BITXOR, BINOP_DIV, BINOP_FLOORDIV, BINOP_LSHIFT,
    BINOP_MATMULT, BINOP_MOD, BINOP_MUL, BINOP_POW, BINOP_RSHIFT, BINOP_SUB, CMP_EQ, CMP_GT,
    CMP_GTE, CMP_IN, CMP_IS, CMP_ISNOT, CMP_LT, CMP_LTE, CMP_NOTEQ, CMP_NOTIN, UNARY_INVERT,
    UNARY_NEG, UNARY_NOT, UNARY_POS,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
static NEXT_LLVM_IC_SLOT: AtomicU32 = AtomicU32::new(8_192);
static NEXT_LLVM_SET_IC_SLOT: AtomicU32 = AtomicU32::new(24_576);

/// Compiled ELF object produced by the LLVM `-O3` backend.
#[derive(Clone, Debug)]
pub struct CompiledLlvmObject {
    pub object_bytes: Vec<u8>,
    pub llvm_ir: Option<String>,
}

/// Metadata for an AOT-linked sub-module registered at startup (mirrors `pyc_codegen::AotModuleSpec`).
#[derive(Clone, Debug)]
pub struct LlvmSubModuleSpec {
    pub module_name: String,
    pub file_path: String,
    pub package: String,
    pub sym_prefix: String,
}

/// Runtime startup flags, bundled assets, target triple, and debug-info option for LLVM AOT builds.
#[derive(Clone, Default, Debug)]
pub struct LlvmStartupConfig {
    pub optimize: u8,
    pub isolated: bool,
    pub unbuffered: bool,
    pub frozen: bool,
    pub debug_info: bool,
    pub assets: Vec<(String, Vec<u8>)>,
    /// Optional explicit LLVM target triple (defaults to `pyc_sys::TargetSpec::host()`).
    pub target_triple: Option<String>,
}

/// Output stage for [`emit_llvm_stage`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum LlvmEmitStage {
    /// Raw textual LLVM 18 IR emitted directly by `pyc-codegen-llvm` before Clang optimization.
    Lowered,
    /// Post-`clang -O3 -S -emit-llvm` optimized LLVM IR.
    Optimized,
    /// Native target assembly via `clang -O3 -S`.
    Assembly,
}

/// Filtering options for `pyc dump-llvm` inspection output.
#[derive(Clone, Default, Debug)]
pub struct LlvmFilterOptions {
    /// Optional Python function name or LLVM symbol name filter (`--fn <name>`).
    pub fn_filter: Option<String>,
    /// Omit `declare ...` runtime extern declarations (`--no-decls`).
    pub strip_decls: bool,
}

fn resolve_llvm_triple(target_triple: Option<&str>) -> String {
    match pyc_sys::TargetSpec::resolve(target_triple) {
        Ok(spec) => spec.llvm_triple().to_owned(),
        Err(_) => target_triple
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| pyc_sys::TargetSpec::host().llvm_triple().to_owned()),
    }
}

/// Emits complete LLVM 18 textual IR (`.ll`) for `ir_module` (with `main()` entry point).
pub fn emit_llvm_ir(
    ir_module: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
) -> String {
    emit_llvm_ir_ex(
        ir_module,
        main_file,
        main_pkg,
        sub_modules,
        &LlvmStartupConfig::default(),
    )
}

/// Emits complete LLVM 18 textual IR (`.ll`) with explicit startup flags, bundled assets, and DWARF debug info.
pub fn emit_llvm_ir_ex(
    ir_module: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
    config: &LlvmStartupConfig,
) -> String {
    let mut ctx = ModuleEmitter::new("pyc_main_");
    let triple = resolve_llvm_triple(config.target_triple.as_deref());
    let is_windows = pyc_sys::TargetSpec::resolve(config.target_triple.as_deref())
        .is_ok_and(|s| s.os == pyc_sys::TargetOs::Windows);
    if config.debug_info {
        let src_path = if !main_file.is_empty() {
            main_file
        } else {
            &ir_module.file_name
        };
        ctx.init_debug_info(src_path, is_windows);
    }
    ctx.emit_header_decls(sub_modules, &triple);

    // Emit every IR function.
    for func in &ir_module.functions {
        ctx.emit_function(func, ir_module, 0);
    }

    // Emit dynamic thunks for non-specialized `Dyn` functions.
    let mut thunk_entries: Vec<(u32, String)> = Vec::new();
    for func in &ir_module.functions {
        if !func.is_specialized
            && func.return_type == IrType::Dyn
            && func.param_types.iter().all(|&t| t == IrType::Dyn)
        {
            let thunk_sym = format!("{}thunk_{}", ctx.sym_prefix, func.id.0);
            ctx.emit_thunk(func, &thunk_sym);
            thunk_entries.push((func.id.0, thunk_sym));
        }
    }

    // Emit C `main()` startup + shutdown driver.
    let entry_sym = ctx.fn_sym(ir_module.entry);
    ctx.emit_main(
        &entry_sym,
        &thunk_entries,
        main_file,
        main_pkg,
        sub_modules,
        config,
    );

    ctx.finish()
}

/// Emits complete LLVM 18 textual IR (`.ll`) for an AOT sub-module (without `main()`).
pub fn emit_sub_module_llvm_ir(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    config: &LlvmStartupConfig,
) -> String {
    let mut ctx = ModuleEmitter::new(sym_prefix);
    let triple = resolve_llvm_triple(config.target_triple.as_deref());
    let is_windows = pyc_sys::TargetSpec::resolve(config.target_triple.as_deref())
        .is_ok_and(|s| s.os == pyc_sys::TargetOs::Windows);
    if config.debug_info {
        ctx.init_debug_info(&ir_module.file_name, is_windows);
    }
    ctx.emit_header_decls(&[], &triple);

    for func in &ir_module.functions {
        ctx.emit_function(func, ir_module, func_id_offset);
    }

    let mut thunk_entries: Vec<(u32, String)> = Vec::new();
    for func in &ir_module.functions {
        if !func.is_specialized
            && func.return_type == IrType::Dyn
            && func.param_types.iter().all(|&t| t == IrType::Dyn)
        {
            let thunk_sym = format!("{}thunk_{}", ctx.sym_prefix, func.id.0);
            ctx.emit_thunk(func, &thunk_sym);
            thunk_entries.push((func.id.0 + func_id_offset, thunk_sym));
        }
    }

    let _ = writeln!(
        ctx.body,
        "define void @{sym_prefix}register_thunks() {{\nentry:"
    );
    for (fid, tsym) in &thunk_entries {
        let _ = writeln!(
            ctx.body,
            "  call void @pyc_rt_register_fn(i32 {fid}, ptr @{tsym})"
        );
    }
    ctx.body.push_str("  ret void\n}\n\n");

    let entry_sym = ctx.fn_sym(ir_module.entry);
    let _ = writeln!(
        ctx.body,
        "define i64 @{sym_prefix}entry() {{\nentry:\n  %r = call i64 @{entry_sym}()\n  ret i64 %r\n}}\n"
    );

    ctx.finish()
}

/// Emits LLVM IR (`Lowered` / `Optimized`) or native target assembly (`Assembly`) for an IR module,
/// applying optional `--fn` function slicing and `--no-decls` filtering.
#[allow(clippy::too_many_arguments)]
pub fn emit_llvm_stage(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
    is_main: bool,
    config: &LlvmStartupConfig,
    stage: LlvmEmitStage,
    filter: &LlvmFilterOptions,
) -> Result<String, String> {
    let ll_text = if is_main {
        emit_llvm_ir_ex(ir_module, main_file, main_pkg, sub_modules, config)
    } else {
        emit_sub_module_llvm_ir(ir_module, sym_prefix, func_id_offset, config)
    };

    match stage {
        LlvmEmitStage::Lowered => Ok(filter_llvm_ir(
            &ll_text, ir_module, sym_prefix, is_main, filter,
        )),
        LlvmEmitStage::Optimized | LlvmEmitStage::Assembly => {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_dir = std::env::temp_dir();
            let ll_path = tmp_dir.join(format!("pyc_emit_{}_{seq}.ll", std::process::id()));
            let out_ext = if stage == LlvmEmitStage::Optimized {
                "opt.ll"
            } else {
                "s"
            };
            let out_path = tmp_dir.join(format!("pyc_emit_{}_{seq}.{out_ext}", std::process::id()));

            std::fs::write(&ll_path, &ll_text)
                .map_err(|e| format!("failed to write LLVM IR {}: {e}", ll_path.display()))?;

            let clang = std::env::var("PYC_CLANG").unwrap_or_else(|_| "clang".to_owned());
            let mut cmd = Command::new(&clang);
            cmd.arg("-O3").arg("-S").arg("-Wno-override-module");
            if stage == LlvmEmitStage::Optimized {
                cmd.arg("-emit-llvm");
            }
            if config.target_triple.is_some() {
                let triple = resolve_llvm_triple(config.target_triple.as_deref());
                cmd.arg(format!("--target={triple}"));
            } else {
                cmd.arg("-march=native");
            }
            if config.debug_info {
                cmd.arg("-g");
                if pyc_sys::TargetSpec::resolve(config.target_triple.as_deref())
                    .is_ok_and(|s| s.os == pyc_sys::TargetOs::Windows)
                {
                    cmd.arg("-gcodeview");
                }
            }
            let out = cmd
                .arg(&ll_path)
                .arg("-o")
                .arg(&out_path)
                .output()
                .map_err(|e| format!("failed to invoke `{clang}` for LLVM emission: {e}"))?;

            let _ = std::fs::remove_file(&ll_path);
            if !out.status.success() {
                let _ = std::fs::remove_file(&out_path);
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(format!(
                    "LLVM emission (`{clang} -O3 -S`) failed (status {}):\n{stderr}",
                    out.status
                ));
            }

            let emitted = std::fs::read_to_string(&out_path).map_err(|e| {
                format!(
                    "failed to read emitted LLVM output {}: {e}",
                    out_path.display()
                )
            })?;
            let _ = std::fs::remove_file(&out_path);

            if stage == LlvmEmitStage::Optimized {
                Ok(filter_llvm_ir(
                    &emitted, ir_module, sym_prefix, is_main, filter,
                ))
            } else {
                Ok(filter_assembly(
                    &emitted, ir_module, sym_prefix, is_main, filter,
                ))
            }
        }
    }
}

fn matching_symbols(
    ir_module: &IrModule,
    sym_prefix: &str,
    is_main: bool,
    pat: &str,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let prefix_dollar = format!("{pat}$");
    for f in &ir_module.functions {
        let sym = format!("{sym_prefix}fn_{}", f.id.0);
        let is_entry = f.id == ir_module.entry;
        let matches_name = f.name == pat
            || f.name.starts_with(&prefix_dollar)
            || sym == pat
            || (is_entry && (pat == "<module>" || pat == "__main__"));
        if matches_name {
            out.push((sym, f.name.clone()));
        }
    }
    if is_main && pat == "main" {
        out.push(("main".to_owned(), "main".to_owned()));
    }
    out
}

/// Filters textual LLVM IR according to `--fn` and `--no-decls`.
pub fn filter_llvm_ir(
    ll_text: &str,
    ir_module: &IrModule,
    sym_prefix: &str,
    is_main: bool,
    filter: &LlvmFilterOptions,
) -> String {
    if filter.fn_filter.is_none() && !filter.strip_decls {
        return ll_text.to_owned();
    }

    if let Some(ref pat) = filter.fn_filter {
        let targets = matching_symbols(ir_module, sym_prefix, is_main, pat);
        if targets.is_empty() {
            return format!(
                "; no functions matched '--fn {pat}' in module '{}'\n",
                ir_module.name
            );
        }
        let target_map: FxHashMap<&str, &str> = targets
            .iter()
            .map(|(s, n)| (s.as_str(), n.as_str()))
            .collect();

        let mut out = String::new();
        if !filter.strip_decls {
            for line in ll_text.lines() {
                if line.starts_with("; ") || line.starts_with("target ") {
                    out.push_str(line);
                    out.push('\n');
                } else if line.starts_with("define ") {
                    break;
                }
            }
            out.push('\n');
        }

        let mut found: FxHashSet<String> = FxHashSet::default();
        let mut lines = ll_text.lines().peekable();
        while let Some(line) = lines.next() {
            if line.starts_with("define ")
                && let Some(sym) = extract_llvm_define_sym(line)
                && let Some(&py_name) = target_map.get(sym)
            {
                found.insert(sym.to_owned());
                let _ = writeln!(out, "; pyc-fn: {py_name}");
                out.push_str(line);
                out.push('\n');
                for body_line in lines.by_ref() {
                    out.push_str(body_line);
                    out.push('\n');
                    if body_line.trim() == "}" {
                        break;
                    }
                }
                out.push('\n');
            }
        }
        for (sym, py_name) in &targets {
            if !found.contains(sym) {
                let _ = writeln!(
                    out,
                    "; note: '{py_name}' (@{sym}) was inlined or eliminated by LLVM -O3"
                );
            }
        }
        return out;
    }

    // `--no-decls` without `--fn`: strip `declare ` lines cleanly.
    let mut out = String::with_capacity(ll_text.len());
    for line in ll_text.lines() {
        if line.starts_with("declare ") {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn extract_llvm_define_sym(line: &str) -> Option<&str> {
    let at = line.find('@')?;
    let rest = &line[at + 1..];
    let end = rest.find('(')?;
    let raw = &rest[..end];
    Some(raw.trim_matches('"'))
}

/// Filters emitted target assembly according to `--fn`.
pub fn filter_assembly(
    asm_text: &str,
    ir_module: &IrModule,
    sym_prefix: &str,
    is_main: bool,
    filter: &LlvmFilterOptions,
) -> String {
    let Some(ref pat) = filter.fn_filter else {
        return asm_text.to_owned();
    };
    let targets = matching_symbols(ir_module, sym_prefix, is_main, pat);
    if targets.is_empty() {
        return format!(
            "# no functions matched '--fn {pat}' in module '{}'\n",
            ir_module.name
        );
    }
    let target_map: FxHashMap<&str, &str> = targets
        .iter()
        .map(|(s, n)| (s.as_str(), n.as_str()))
        .collect();

    let mut out = String::new();
    let mut found: FxHashSet<String> = FxHashSet::default();
    let mut lines = asm_text.lines().peekable();
    while let Some(line) = lines.next() {
        let code_part = line.split('#').next().unwrap_or(line).trim();
        if let Some(label) = code_part.strip_suffix(':')
            && !label.starts_with('.')
            && let Some(&py_name) = target_map.get(label)
        {
            found.insert(label.to_owned());
            let _ = writeln!(out, "# pyc-fn: {py_name}");
            out.push_str(line);
            out.push('\n');
            while let Some(&next_line) = lines.peek() {
                let nt = next_line.split('#').next().unwrap_or(next_line).trim();
                if nt.starts_with(".size ") || nt.starts_with(".cfi_endproc") {
                    if let Some(l) = lines.next() {
                        out.push_str(l);
                        out.push('\n');
                    }
                    if nt.starts_with(".size ") {
                        break;
                    }
                    continue;
                }
                if !nt.is_empty() && !nt.starts_with('.') && nt.ends_with(':') {
                    break;
                }
                if let Some(l) = lines.next() {
                    out.push_str(l);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
    }
    for (sym, py_name) in &targets {
        if !found.contains(sym) {
            let _ = writeln!(
                out,
                "# note: '{py_name}' ({sym}) was inlined or eliminated by LLVM -O3"
            );
        }
    }
    out
}

/// Compiles `ir_module` via textual LLVM IR -> `clang -O3 -march=native -c` -> native ELF `.o` bytes!
pub fn compile_ir_to_llvm_object(
    ir_module: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
    capture_ir: bool,
) -> Result<CompiledLlvmObject, String> {
    compile_ir_to_llvm_object_ex(
        ir_module,
        main_file,
        main_pkg,
        sub_modules,
        capture_ir,
        &LlvmStartupConfig::default(),
    )
}

/// Compiles `ir_module` via textual LLVM IR with explicit startup config and optional DWARF `-g` metadata.
pub fn compile_ir_to_llvm_object_ex(
    ir_module: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[LlvmSubModuleSpec],
    capture_ir: bool,
    config: &LlvmStartupConfig,
) -> Result<CompiledLlvmObject, String> {
    let ll_text = emit_llvm_ir_ex(ir_module, main_file, main_pkg, sub_modules, config);
    compile_ll_text_to_object(ll_text, capture_ir, config)
}

/// Compiles a sub-module (`without main()`) via textual LLVM IR -> `clang -O3 -c` -> native `.o` bytes.
pub fn compile_sub_module_llvm_object_ex(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    capture_ir: bool,
    config: &LlvmStartupConfig,
) -> Result<CompiledLlvmObject, String> {
    let ll_text = emit_sub_module_llvm_ir(ir_module, sym_prefix, func_id_offset, config);
    compile_ll_text_to_object(ll_text, capture_ir, config)
}

fn compile_ll_text_to_object(
    ll_text: String,
    capture_ir: bool,
    config: &LlvmStartupConfig,
) -> Result<CompiledLlvmObject, String> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir();
    let ll_path = tmp_dir.join(format!("pyc_llvm_{}_{seq}.ll", std::process::id()));
    let obj_path = tmp_dir.join(format!("pyc_llvm_{}_{seq}.o", std::process::id()));

    std::fs::write(&ll_path, &ll_text)
        .map_err(|e| format!("failed to write LLVM IR {}: {e}", ll_path.display()))?;

    let clang = std::env::var("PYC_CLANG").unwrap_or_else(|_| "clang".to_owned());
    let mut cmd = Command::new(&clang);
    cmd.arg("-O3").arg("-c").arg("-Wno-override-module");
    if config.target_triple.is_some() {
        let triple = resolve_llvm_triple(config.target_triple.as_deref());
        cmd.arg(format!("--target={triple}"));
    } else {
        cmd.arg("-march=native");
    }
    if config.debug_info {
        cmd.arg("-g");
        if pyc_sys::TargetSpec::resolve(config.target_triple.as_deref())
            .is_ok_and(|s| s.os == pyc_sys::TargetOs::Windows)
        {
            cmd.arg("-gcodeview");
        }
    }
    let out = cmd
        .arg(&ll_path)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .map_err(|e| format!("failed to invoke `{clang}` for --backend llvm: {e}"))?;

    let _ = std::fs::remove_file(&ll_path);
    if !out.status.success() {
        let _ = std::fs::remove_file(&obj_path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "LLVM backend (`{clang} -O3 -c`) failed (status {}):\n{stderr}",
            out.status
        ));
    }

    let object_bytes = std::fs::read(&obj_path)
        .map_err(|e| format!("failed to read LLVM object {}: {e}", obj_path.display()))?;
    let _ = std::fs::remove_file(&obj_path);

    Ok(CompiledLlvmObject {
        object_bytes,
        llvm_ir: if capture_ir { Some(ll_text) } else { None },
    })
}

struct DebugUnitIds {
    cu: usize,
    file: usize,
    sub_ty: usize,
    dwarf_ver: usize,
    dbg_ver: usize,
}

#[derive(Default)]
struct SimdHints {
    /// `ValueId`s produced directly by `IrOp::PinBuffer` (have hoisted `%pin_p_{v}` in their def block).
    pin_direct: FxHashSet<ValueId>,
    /// Pre-formatted LLVM alias metadata suffix (e.g. `, !alias.scope !12, !noalias !13`) keyed by `ptr: ValueId`.
    ptr_alias_md: FxHashMap<ValueId, String>,
    /// Back-edges `(from_bb, target_bb)` that should receive `, !llvm.loop !{md}`.
    vec_backedges: FxHashMap<(BlockId, BlockId), usize>,
}

struct ModuleEmitter {
    sym_prefix: String,
    globals: String,
    body: String,
    metadata: Vec<String>,
    str_pool: FxHashMap<Vec<u8>, (String, usize)>,
    next_str: u32,
    /// Writable function-pointer slot globals for `IrOp::CallNative` (`lib\0sym` -> `@pyc_nslot_N`).
    native_slots: FxHashMap<String, String>,
    /// Optional DWARF metadata root IDs when `-g` is enabled.
    debug: Option<DebugUnitIds>,
    /// Cached `!DILocation` metadata IDs keyed by `(subprogram_md_id, line)`.
    dbg_locs: FxHashMap<(usize, u32), usize>,
}

impl ModuleEmitter {
    fn new(sym_prefix: &str) -> Self {
        Self {
            sym_prefix: sym_prefix.to_owned(),
            globals: String::with_capacity(4096),
            body: String::with_capacity(16384),
            metadata: Vec::new(),
            str_pool: FxHashMap::default(),
            next_str: 0,
            native_slots: FxHashMap::default(),
            debug: None,
            dbg_locs: FxHashMap::default(),
        }
    }

    fn alloc_md(&mut self, rhs: String) -> usize {
        let id = self.metadata.len();
        self.metadata.push(format!("!{id} = {rhs}"));
        id
    }

    fn init_debug_info(&mut self, source_path: &str, is_windows: bool) {
        let p = std::path::Path::new(source_path);
        let dir = p
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map(|d| d.to_string_lossy().into_owned())
            .unwrap_or_else(|| ".".to_owned());
        let file_name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "<module>.py".to_owned());
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let file = self.alloc_md(format!(
            "!DIFile(filename: \"{}\", directory: \"{}\")",
            esc(&file_name),
            esc(&dir)
        ));
        let cu = self.alloc_md(format!(
            "distinct !DICompileUnit(language: DW_LANG_Python, file: !{file}, producer: \"pyc 0.1.0\", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)"
        ));
        let empty = self.alloc_md("!{}".to_owned());
        let sub_ty = self.alloc_md(format!("!DISubroutineType(types: !{empty})"));
        let dwarf_ver = if is_windows {
            self.alloc_md("!{i32 2, !\"CodeView\", i32 1}".to_owned())
        } else {
            self.alloc_md("!{i32 2, !\"Dwarf Version\", i32 4}".to_owned())
        };
        let dbg_ver = self.alloc_md("!{i32 2, !\"Debug Info Version\", i32 3}".to_owned());
        self.debug = Some(DebugUnitIds {
            cu,
            file,
            sub_ty,
            dwarf_ver,
            dbg_ver,
        });
    }

    fn alloc_subprogram_md(&mut self, name: &str, linkage_name: &str, line: u32) -> Option<usize> {
        let (cu, file, sub_ty) = {
            let d = self.debug.as_ref()?;
            (d.cu, d.file, d.sub_ty)
        };
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let ln = line.max(1);
        let sp = self.alloc_md(format!(
            "distinct !DISubprogram(name: \"{}\", linkageName: \"{}\", scope: !{file}, file: !{file}, line: {ln}, type: !{sub_ty}, scopeLine: {ln}, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !{cu})",
            esc(name),
            esc(linkage_name),
        ));
        Some(sp)
    }

    fn dbg_loc_md(&mut self, sp: usize, line: u32) -> usize {
        let ln = line.max(1);
        if let Some(&id) = self.dbg_locs.get(&(sp, ln)) {
            return id;
        }
        let id = self.alloc_md(format!("!DILocation(line: {ln}, column: 1, scope: !{sp})"));
        self.dbg_locs.insert((sp, ln), id);
        id
    }

    fn fn_sym(&self, id: FuncId) -> String {
        format!("{}fn_{}", self.sym_prefix, id.0)
    }

    fn intern_bytes(&mut self, bytes: &[u8]) -> (String, usize) {
        if let Some(existing) = self.str_pool.get(bytes) {
            return existing.clone();
        }
        let id = self.next_str;
        self.next_str = self.next_str.saturating_add(1);
        let sym = format!("@.str.{id}");
        let len = bytes.len();
        let alloc_len = len.max(1);
        let mut lit = String::with_capacity(alloc_len * 2);
        if bytes.is_empty() {
            lit.push_str("\\00");
        } else {
            for &b in bytes {
                if (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\\' {
                    lit.push(b as char);
                } else {
                    let _ = write!(lit, "\\{b:02X}");
                }
            }
        }
        let _ = writeln!(
            self.globals,
            "{sym} = private unnamed_addr constant [{alloc_len} x i8] c\"{lit}\", align 1"
        );
        let pair = (sym, len);
        self.str_pool.insert(bytes.to_vec(), pair.clone());
        pair
    }

    fn native_slot_sym(&mut self, lib: &str, sym: &str) -> String {
        let key = format!("{lib}\0{sym}");
        if let Some(existing) = self.native_slots.get(&key) {
            return existing.clone();
        }
        let name = format!("@{}nslot_{}", self.sym_prefix, self.native_slots.len());
        let _ = writeln!(self.globals, "{name} = internal global i64 0, align 8");
        self.native_slots.insert(key, name.clone());
        name
    }

    fn alloc_prof_md(&mut self, taken: u64, not_taken: u64) -> usize {
        let (mut t, mut f) = (taken.max(1), not_taken.max(1));
        while t > u64::from(u32::MAX / 2) || f > u64::from(u32::MAX / 2) {
            t = (t >> 1).max(1);
            f = (f >> 1).max(1);
        }
        let id = self.metadata.len();
        self.metadata.push(format!(
            "!{id} = !{{!\"branch_weights\", i32 {}, i32 {}}}",
            t as u32, f as u32
        ));
        id
    }

    fn alloc_distinct_self_md(&mut self, rest: &str) -> usize {
        let id = self.metadata.len();
        self.metadata
            .push(format!("!{id} = distinct !{{!{id}, {rest}}}"));
        id
    }

    fn alloc_loop_vec_md(&mut self) -> usize {
        let enable = self.alloc_md("!{!\"llvm.loop.vectorize.enable\", i1 true}".to_owned());
        self.alloc_distinct_self_md(&format!("!{enable}"))
    }

    fn emit_header_decls(&mut self, sub_modules: &[LlvmSubModuleSpec], target_triple: &str) {
        let _ = writeln!(
            self.globals,
            "; Generated by pyc-codegen-llvm (LLVM -O3 Backend)\nsource_filename = \"pyc_module\"\ntarget triple = \"{target_triple}\"\n"
        );
        self.globals.push_str(
            "declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)\n\
             declare { i64, i1 } @llvm.ssub.with.overflow.i64(i64, i64)\n\
             declare { i64, i1 } @llvm.smul.with.overflow.i64(i64, i64)\n\
             declare double @llvm.sqrt.f64(double)\n\
             declare double @llvm.sin.f64(double)\n\
             declare double @llvm.cos.f64(double)\n\
             declare double @llvm.exp.f64(double)\n\
             declare double @llvm.log.f64(double)\n\
             declare double @llvm.floor.f64(double)\n\
             declare double @llvm.ceil.f64(double)\n\
             declare double @llvm.fabs.f64(double)\n\
             declare double @llvm.pow.f64(double, double)\n\
             declare double @llvm.fma.f64(double, double, double)\n\
             declare void @pyc_rt_init()\n\
             declare void @pyc_runtime_init()\n\
             declare void @pyc_rt_register_fn(i32, ptr)\n\
             declare void @pyc_rt_register_aot_module(ptr, i64, ptr, i64, ptr, i64, ptr)\n\
             declare void @pyc_rt_set_main_meta(ptr, i64, ptr, i64)\n\
             declare void @pyc_rt_configure_flags(i8, i8, i8, i8)\n\
             declare void @pyc_rt_register_asset(ptr, i64, ptr, i64)\n\
             declare i32 @pyc_rt_finish()\n\
             declare void @pyc_rt_frame_enter()\n\
             declare void @pyc_rt_frame_exit(i64)\n\
             declare void @pyc_rt_drain_temps()\n\
             declare void @pyc_rt_store_local_rc(i64, i64)\n\
             declare void @pyc_rt_inc_ref(i64)\n\
             declare void @pyc_rt_dec_ref(i64)\n\
             declare i64 @pyc_rt_box_int(i64)\n\
             declare i64 @pyc_rt_unbox_int(i64)\n\
             declare i64 @pyc_rt_box_float(double)\n\
             declare double @pyc_rt_unbox_float(i64)\n\
             declare i64 @pyc_rt_box_bool(i8)\n\
             declare i8 @pyc_rt_unbox_bool(i64)\n\
             declare i64 @pyc_rt_const_bigint(ptr, i64)\n\
             declare i64 @pyc_rt_const_str(ptr, i64)\n\
             declare i64 @pyc_rt_const_bytes(ptr, i64)\n\
             declare i64 @pyc_rt_const_complex(double)\n\
             declare i64 @pyc_rt_int_floordiv(i64, i64)\n\
             declare i64 @pyc_rt_int_mod(i64, i64)\n\
             declare double @pyc_rt_float_div(double, double)\n\
             declare i64 @pyc_rt_dyn_binop(i8, i64, i64)\n\
             declare i64 @pyc_rt_dyn_inplace_binop(i8, i64, i64)\n\
             declare i64 @pyc_rt_dyn_unaryop(i8, i64)\n\
             declare i64 @pyc_rt_dyn_cmp(i8, i64, i64)\n\
             declare i8 @pyc_rt_dyn_truthy(i64)\n\
             declare i64 @pyc_rt_load_global(ptr, i64)\n\
             declare void @pyc_rt_store_global(ptr, i64, i64)\n\
             declare void @pyc_rt_del_global(ptr, i64)\n\
             declare i64 @pyc_rt_import_module(ptr, i64)\n\
             declare i64 @pyc_rt_import_from_attr(i64, ptr, i64)\n\
             declare void @pyc_rt_import_star(i64)\n\
             declare i64 @pyc_rt_make_cell(i64)\n\
             declare i64 @pyc_rt_load_cell(i64)\n\
             declare void @pyc_rt_store_cell(i64, i64)\n\
             declare i64 @pyc_rt_load_env(i32)\n\
             declare i64 @pyc_rt_make_func(i32, ptr, i64, i64, i64, i64, i64, i32, i32)\n\
             declare i64 @pyc_rt_call_dyn(i64, ptr, i32)\n\
             declare i64 @pyc_rt_call_dyn_ex(i64, i64, i64)\n\
             declare i64 @pyc_rt_make_list(ptr, i32)\n\
             declare i64 @pyc_rt_make_tuple(ptr, i32)\n\
             declare i64 @pyc_rt_make_set(ptr, i32)\n\
             declare i64 @pyc_rt_make_dict()\n\
             declare void @pyc_rt_list_append(i64, i64)\n\
             declare void @pyc_rt_list_extend(i64, i64)\n\
             declare void @pyc_rt_set_add(i64, i64)\n\
             declare void @pyc_rt_set_update(i64, i64)\n\
             declare void @pyc_rt_dict_set(i64, i64, i64)\n\
             declare void @pyc_rt_dict_update(i64, i64)\n\
             declare i64 @pyc_rt_getitem(i64, i64)\n\
             declare void @pyc_rt_setitem(i64, i64, i64)\n\
             declare void @pyc_rt_delitem(i64, i64)\n\
             declare i64 @pyc_rt_make_slice(i64, i64, i64)\n\
             declare i64 @pyc_rt_seq_len(i64)\n\
             declare i64 @pyc_rt_unpack_get(i64, i64)\n\
             declare i64 @pyc_rt_unpack_slice(i64, i64, i64)\n\
             declare i8 @pyc_rt_is_sequence(i64)\n\
             declare i8 @pyc_rt_is_mapping(i64)\n\
             declare i64 @pyc_rt_get_iter(i64)\n\
             declare i64 @pyc_rt_iter_next(i64)\n\
             declare i8 @pyc_rt_is_stop_iter(i64)\n\
             declare i64 @pyc_rt_prepare_class(ptr, i64, i64, i64)\n\
             declare i64 @pyc_rt_make_class(ptr, i64, i64, i64, i64)\n\
             declare void @pyc_rt_delattr(i64, ptr, i64)\n\
             declare i64 @pyc_rt_format_value(i64, i8, i64)\n\
             declare i64 @pyc_rt_str_concat(ptr, i32)\n\
             declare i8 @pyc_rt_check_exc()\n\
             declare i64 @pyc_rt_get_exc()\n\
             declare void @pyc_rt_clear_exc()\n\
             declare void @pyc_rt_raise(i8, i64)\n\
             declare void @pyc_rt_raise_from(i64, i64)\n\
             declare void @pyc_rt_push_handled_exc(i64)\n\
             declare void @pyc_rt_pop_handled_exc()\n\
             declare i8 @pyc_rt_exc_matches(i64, i64)\n\
             declare i64 @pyc_rt_exc_group_split(i64, i64)\n\
             declare void @pyc_rt_assert_fail(i8, i64)\n\
             declare i64 @pyc_rt_make_generator(i32, i8, ptr, i64, i32, ptr, i32)\n\
             declare i64 @pyc_rt_gen_get_state(i64)\n\
             declare void @pyc_rt_gen_set_state(i64, i64)\n\
             declare i64 @pyc_rt_gen_load_slot(i64, i32)\n\
             declare void @pyc_rt_gen_store_slot(i64, i32, i64)\n\
             declare i64 @pyc_rt_gen_finish(i64, i64)\n\
             declare i64 @pyc_rt_subiter_send(i64, i64)\n\
             declare i64 @pyc_rt_last_stop_value()\n\
             declare i64 @pyc_rt_get_awaitable(i64)\n\
             declare void @pyc_rt_signal_deopt()\n\
             declare i8 @pyc_rt_take_deopt()\n\
             declare i64 @pyc_rt_global_fn_epoch() readonly nounwind willreturn\n\
             declare i64 @pyc_rt_type_epoch() readonly nounwind willreturn\n\
             declare void @pyc_rt_tb_push(ptr, i64, ptr, i64, i32, i32)\n\
             declare void @pyc_rt_tb_set_line(i32)\n\
             declare void @pyc_rt_tb_pop()\n\
             declare void @pyc_rt_tb_pop_ret(i64)\n\
             declare void @pyc_rt_frame_set_local(ptr, i64, i64)\n\
             declare i64 @pyc_rt_i64_add_bigint(i64, i64)\n\
             declare i64 @pyc_rt_i64_sub_bigint(i64, i64)\n\
             declare i64 @pyc_rt_i64_mul_bigint(i64, i64)\n\
             declare i64 @pyc_rt_sum_init()\n\
             declare void @pyc_rt_sum_add_i64(i64, i64)\n\
             declare void @pyc_rt_sum_add_dyn(i64, i64)\n\
             declare i64 @pyc_rt_sum_finish(i64)\n\
             declare i64 @pyc_rt_getattr_ic(i64, ptr, i64, i32)\n\
             declare void @pyc_rt_setattr_ic(i64, ptr, i64, i64, i32)\n\
             declare i64 @pyc_rt_call_method_ic(i64, ptr, i64, ptr, i32, i32)\n\
             declare i64 @pyc_rt_pic_method_func_id(i64, ptr, i64, i32)\n\
             declare i64 @pyc_rt_pic_method_attrs(i64, ptr, i64, i32, ptr, i64, ptr)\n\
             declare i64 @pyc_rt_list_iter_next(i64, i64)\n\
             declare double @pyc_rt_libm_tan(double)\n\
             declare double @pyc_rt_libm_hypot(double, double)\n\
             declare i64 @pyc_rt_fast_len(i64)\n\
             declare i64 @pyc_rt_fast_ord(i64)\n\
             declare i64 @pyc_rt_fast_chr(i64)\n\
             declare i64 @pyc_rt_isinstance_builtin(i64, i8)\n\
             declare i8 @pyc_rt_try_list_append(i64, i64)\n\
             declare i64 @pyc_rt_pin_buffer(i64, i8, i8, ptr)\n\
             declare void @pyc_rt_pgo_init(ptr, i64)\n\
             declare void @pyc_rt_pgo_record_param(ptr, i64, i32, i64)\n\
             declare void @pyc_rt_pgo_record_branch(ptr, i64, i32, i8)\n\
             declare void @pyc_rt_pgo_record_call(ptr, i64, i32, i64)\n\
             declare i64 @pyc_rt_buf_alloc_f64(i64)\n\
             declare i64 @pyc_rt_buf_alloc_i64(i64)\n\
             declare i64 @pyc_rt_fused_dot_f64(i64, i64)\n\
             declare i64 @pyc_rt_fused_buf_eval(i8, i64, i64, i64, double, double, double, double)\n\
             declare i64 @pyc_rt_fused_buf_reduce(i8, i64, i64)\n\
             declare i64 @pyc_rt_fused_buf_where(i8, i64, i64, i64, i64, double, i64)\n\
             declare i64 @pyc_rt_native_resolve(ptr, i64, ptr, i64)\n\
             declare i64 @pyc_rt_native_arg_i64(i64)\n\
             declare double @pyc_rt_native_arg_f64(i64)\n\
             declare i64 @pyc_rt_native_arg_ptr(i64, i32)\n\
             declare i64 @pyc_rt_native_ret_cstr(i64)\n\n",
        );

        for spec in sub_modules {
            let _ = writeln!(
                self.globals,
                "declare void @{}register_thunks()",
                spec.sym_prefix
            );
            let _ = writeln!(self.globals, "declare i64 @{}entry()", spec.sym_prefix);
        }
        self.globals.push('\n');
    }

    fn emit_thunk(&mut self, ir_fn: &IrFunction, thunk_sym: &str) {
        let target_sym = self.fn_sym(ir_fn.id);
        let _ = writeln!(
            self.body,
            "define internal i64 @{thunk_sym}(ptr %args_ptr, i32 %argc) {{\nentry:"
        );
        let mut arg_list = Vec::with_capacity(ir_fn.param_types.len());
        for i in 0..ir_fn.param_types.len() {
            let _ = writeln!(
                self.body,
                "  %p{i} = getelementptr inbounds i64, ptr %args_ptr, i64 {i}\n  %a{i} = load i64, ptr %p{i}, align 8"
            );
            arg_list.push(format!("i64 %a{i}"));
        }
        let _ = writeln!(
            self.body,
            "  %r = call i64 @{target_sym}({})\n  ret i64 %r\n}}\n",
            arg_list.join(", ")
        );
    }

    fn emit_main(
        &mut self,
        entry_sym: &str,
        thunk_entries: &[(u32, String)],
        main_file: &str,
        main_pkg: &str,
        sub_modules: &[LlvmSubModuleSpec],
        config: &LlvmStartupConfig,
    ) {
        self.body.push_str("define i32 @main() {\nentry:\n");
        self.body.push_str("  call void @pyc_rt_init()\n");
        if config.optimize != 0 || config.isolated || config.unbuffered || config.frozen {
            let _ = writeln!(
                self.body,
                "  call void @pyc_rt_configure_flags(i8 {}, i8 {}, i8 {}, i8 {})",
                config.optimize,
                u8::from(config.isolated),
                u8::from(config.unbuffered),
                u8::from(config.frozen),
            );
        }
        self.body.push_str("  call void @pyc_runtime_init()\n");

        for (name, data) in &config.assets {
            let (np, nl) = self.intern_bytes(name.as_bytes());
            let (dp, dl) = self.intern_bytes(data);
            let _ = writeln!(
                self.body,
                "  call void @pyc_rt_register_asset(ptr {np}, i64 {nl}, ptr {dp}, i64 {dl})"
            );
        }

        if !main_file.is_empty() || !main_pkg.is_empty() {
            let (fp, fl) = self.intern_bytes(main_file.as_bytes());
            let (pp, pl) = self.intern_bytes(main_pkg.as_bytes());
            let _ = writeln!(
                self.body,
                "  call void @pyc_rt_set_main_meta(ptr {fp}, i64 {fl}, ptr {pp}, i64 {pl})"
            );
        }

        for (fid, tsym) in thunk_entries {
            let _ = writeln!(
                self.body,
                "  call void @pyc_rt_register_fn(i32 {fid}, ptr @{tsym})"
            );
        }

        for spec in sub_modules {
            let _ = writeln!(
                self.body,
                "  call void @{}register_thunks()",
                spec.sym_prefix
            );
            let (np, nl) = self.intern_bytes(spec.module_name.as_bytes());
            let (fp, fl) = self.intern_bytes(spec.file_path.as_bytes());
            let (pp, pl) = self.intern_bytes(spec.package.as_bytes());
            let _ = writeln!(
                self.body,
                "  call void @pyc_rt_register_aot_module(ptr {np}, i64 {nl}, ptr {fp}, i64 {fl}, ptr {pp}, i64 {pl}, ptr @{}entry)",
                spec.sym_prefix
            );
        }

        let _ = writeln!(self.body, "  %_m = call i64 @{entry_sym}()");
        self.body
            .push_str("  %code = call i32 @pyc_rt_finish()\n  ret i32 %code\n}\n");
    }

    fn tag_body_with_dbg(&mut self, start_byte: usize, loc_md: usize) {
        if start_byte >= self.body.len() {
            return;
        }
        let chunk = self.body[start_byte..].to_owned();
        self.body.truncate(start_byte);
        for line in chunk.split_inclusive('\n') {
            let trimmed = line.trim_end_matches('\n');
            let is_inst = trimmed.starts_with("  ")
                && !trimmed.starts_with("  ;")
                && !trimmed.contains(" = phi ")
                && !trimmed.contains("!dbg ");
            if is_inst {
                self.body.push_str(trimmed);
                let _ = writeln!(self.body, ", !dbg !{loc_md}");
            } else {
                self.body.push_str(line);
            }
        }
    }

    fn has_deopt_inner(ir_fn: &IrFunction, ir_module: &IrModule) -> bool {
        !ir_module.fast_i64
            && ir_fn.is_specialized
            && ir_fn.is_pure
            && ir_fn.deopt_fallback.is_some()
            && !ir_module.uses_tracing
            && !ir_module.trace_enabled
            && !ir_module.uses_frame_introspection
            && ir_fn.frame_layout.is_none()
    }

    fn compute_simd_hints(
        &mut self,
        ir_fn: &IrFunction,
        rpo: &[BlockId],
        rpo_pos: &FxHashMap<BlockId, usize>,
    ) -> SimdHints {
        let mut hints = SimdHints::default();

        // 1. Collect def_op, local stores, and uses across reachable blocks.
        let mut def_op: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
        let mut local_stores: FxHashMap<LocalId, Vec<ValueId>> = FxHashMap::default();
        let mut val_uses: FxHashMap<ValueId, Vec<&IrOp>> = FxHashMap::default();
        let mut pins: Vec<(ValueId, ValueId)> = Vec::new();
        let mut has_any_buf_op = false;

        for &bid in rpo {
            let bb = &ir_fn.blocks[bid.index()];
            for inst in &bb.insts {
                def_op.insert(inst.result, &inst.op);
                if let IrOp::StoreLocal(loc, sv) = inst.op {
                    local_stores.entry(loc).or_default().push(sv);
                }
                if let IrOp::PinBuffer { container, .. } = inst.op {
                    hints.pin_direct.insert(inst.result);
                    pins.push((inst.result, container));
                }
                if matches!(
                    inst.op,
                    IrOp::BufLoadBool(_, _)
                        | IrOp::BufLoadI64(_, _)
                        | IrOp::BufLoadF64(_, _)
                        | IrOp::BufLoadU8(_, _)
                        | IrOp::BufLoadI32(_, _)
                        | IrOp::BufLoadF32(_, _)
                        | IrOp::BufStoreBool(_, _, _)
                        | IrOp::BufStoreI64(_, _, _)
                        | IrOp::BufStoreF64(_, _, _)
                        | IrOp::BufStoreU8(_, _, _)
                        | IrOp::BufStoreI32(_, _, _)
                        | IrOp::BufStoreF32(_, _, _)
                ) {
                    has_any_buf_op = true;
                }
                for_each_op_val_llvm(&inst.op, |u| {
                    val_uses.entry(u).or_default().push(&inst.op);
                });
            }
        }

        if !has_any_buf_op {
            return hints;
        }

        // Helper: check if an SSA value is directly created by a fresh list/buffer allocation.
        let is_direct_fresh_alloc = |v: ValueId| -> bool {
            match def_op.get(&v).copied() {
                Some(IrOp::BufAllocF64(_) | IrOp::BufAllocI64(_) | IrOp::MakeList(_)) => true,
                Some(IrOp::DynBinOp(BinOpKind::Mul, a, b)) => {
                    matches!(def_op.get(a).copied(), Some(IrOp::MakeList(_)))
                        || matches!(def_op.get(b).copied(), Some(IrOp::MakeList(_)))
                }
                _ => false,
            }
        };

        // Helper: check that all uses of `v` stay strictly non-escaping (never aliased to another
        // container/local/call except optional single owner `owner_loc`).
        let is_non_escaping_val = |v: ValueId, owner_loc: Option<LocalId>| -> bool {
            val_uses.get(&v).is_none_or(|uses| {
                uses.iter().all(|op| match op {
                    IrOp::PinBuffer { container, .. } => *container == v,
                    IrOp::GetItem(cont, idx) => *cont == v && *idx != v,
                    IrOp::SetItem(cont, idx, val) => *cont == v && *idx != v && *val != v,
                    IrOp::ListAppend(cont, val) | IrOp::TryListAppend(cont, val) => {
                        *cont == v && *val != v
                    }
                    IrOp::FastLen(cont) | IrOp::SeqLen(cont) => *cont == v,
                    IrOp::StoreLocal(loc, _) => owner_loc == Some(*loc),
                    _ => false,
                })
            })
        };

        let local_loads_safe = |loc: LocalId| -> bool {
            let decl = &ir_fn.locals[loc.index()];
            if decl.is_param || decl.is_cell {
                return false;
            }
            rpo.iter().all(|&bid| {
                ir_fn.blocks[bid.index()].insts.iter().all(|inst| {
                    if matches!(inst.op, IrOp::LoadLocal(l) if l == loc) {
                        is_non_escaping_val(inst.result, Some(loc))
                    } else {
                        true
                    }
                })
            })
        };

        // Classify each `PinBuffer`'s container for provable freshness (soundness rule: never
        // emit `!noalias` between two arbitrary parameter buffers that could alias at runtime).
        #[derive(Copy, Clone, Eq, PartialEq)]
        enum FreshRoot {
            Local(LocalId),
            Val(ValueId),
        }

        let mut pin_roots: Vec<Option<FreshRoot>> = Vec::with_capacity(pins.len());
        for &(_, mut cont) in &pins {
            for _ in 0..4 {
                if let Some(IrOp::Copy(s)) = def_op.get(&cont).copied() {
                    cont = *s;
                } else {
                    break;
                }
            }
            let root = if is_direct_fresh_alloc(cont) {
                // Collect distinct locals this fresh value is stored into (at most one allowed).
                let mut stored_locs: Vec<LocalId> = Vec::new();
                if let Some(uses) = val_uses.get(&cont) {
                    for op in uses {
                        if let IrOp::StoreLocal(loc, _) = op
                            && !stored_locs.contains(loc)
                        {
                            stored_locs.push(*loc);
                        }
                    }
                }
                match stored_locs.as_slice() {
                    [] if is_non_escaping_val(cont, None) => Some(FreshRoot::Val(cont)),
                    [loc] if is_non_escaping_val(cont, Some(*loc)) && local_loads_safe(*loc) => {
                        Some(FreshRoot::Local(*loc))
                    }
                    _ => None,
                }
            } else if let Some(&IrOp::LoadLocal(loc)) = def_op.get(&cont).copied() {
                let stores = local_stores.get(&loc);
                let all_fresh = local_loads_safe(loc)
                    && stores.is_some_and(|svs| {
                        !svs.is_empty()
                            && svs.iter().all(|&sv| {
                                is_direct_fresh_alloc(sv) && is_non_escaping_val(sv, Some(loc))
                            })
                    });
                if all_fresh {
                    Some(FreshRoot::Local(loc))
                } else {
                    None
                }
            } else {
                None
            };
            pin_roots.push(root);
        }

        // 2. Emit `!alias.scope` + `!noalias` metadata for all provably disjoint pinned buffers.
        let has_disjoint_pair = (0..pins.len()).any(|i| {
            ((i + 1)..pins.len()).any(|j| {
                (pin_roots[i].is_some() || pin_roots[j].is_some()) && pin_roots[i] != pin_roots[j]
            })
        });
        if has_disjoint_pair {
            let domain_md = self.alloc_distinct_self_md("!\"pyc.buf.domain\"");
            let mut scope_mds: Vec<usize> = Vec::with_capacity(pins.len());
            for i in 0..pins.len() {
                let smd = self.alloc_distinct_self_md(&format!("!{domain_md}, !\"pyc.buf.{i}\""));
                scope_mds.push(smd);
            }
            let mut pin_suffix: FxHashMap<ValueId, String> = FxHashMap::default();
            for (i, &(pin_val, _)) in pins.iter().enumerate() {
                let mut others: Vec<String> = Vec::new();
                for (j, &smd_j) in scope_mds.iter().enumerate() {
                    if i != j
                        && (pin_roots[i].is_some() || pin_roots[j].is_some())
                        && pin_roots[i] != pin_roots[j]
                    {
                        others.push(format!("!{smd_j}"));
                    }
                }
                if !others.is_empty() {
                    let slist = self.alloc_md(format!("!{{!{}}}", scope_mds[i]));
                    let nalist = self.alloc_md(format!("!{{{}}}", others.join(", ")));
                    pin_suffix.insert(
                        pin_val,
                        format!(", !alias.scope !{slist}, !noalias !{nalist}"),
                    );
                }
            }
            // Propagate alias metadata from `PinBuffer` results through `Copy` and single-pin `LoadLocal`.
            let mut loc_to_pin: FxHashMap<LocalId, ValueId> = FxHashMap::default();
            for (&loc, svs) in &local_stores {
                if !svs.is_empty()
                    && svs.iter().all(|&sv| sv == svs[0])
                    && pin_suffix.contains_key(&svs[0])
                {
                    loc_to_pin.insert(loc, svs[0]);
                }
            }
            for (&pv, suf) in &pin_suffix {
                hints.ptr_alias_md.insert(pv, suf.clone());
            }
            for &bid in rpo {
                for inst in &ir_fn.blocks[bid.index()].insts {
                    match inst.op {
                        IrOp::Copy(s) => {
                            if let Some(suf) = hints.ptr_alias_md.get(&s).cloned() {
                                hints.ptr_alias_md.insert(inst.result, suf);
                            }
                        }
                        IrOp::LoadLocal(loc) => {
                            if let Some(&pv) = loc_to_pin.get(&loc)
                                && let Some(suf) = pin_suffix.get(&pv)
                            {
                                hints.ptr_alias_md.insert(inst.result, suf.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // 3. Emit `!llvm.loop` vectorization metadata on clean pinned-buffer loop back-edges.
        let mut preds: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        let mut backedges: Vec<(BlockId, BlockId)> = Vec::new();
        for (rpo_idx, &bid) in rpo.iter().enumerate() {
            let bb = &ir_fn.blocks[bid.index()];
            bb.terminator.for_each_succ(|succ| {
                preds.entry(succ).or_default().push(bid);
                if rpo_pos.get(&succ).is_some_and(|&tp| tp <= rpo_idx) {
                    backedges.push((bid, succ));
                }
            });
        }
        for (from_bb, header_bb) in backedges {
            let mut loop_bbs: FxHashSet<BlockId> = FxHashSet::default();
            loop_bbs.insert(header_bb);
            let mut work = Vec::new();
            if loop_bbs.insert(from_bb) {
                work.push(from_bb);
            }
            while let Some(c) = work.pop() {
                if let Some(ps) = preds.get(&c) {
                    for &p in ps {
                        if loop_bbs.insert(p) {
                            work.push(p);
                        }
                    }
                }
            }
            let mut has_buf_mem = false;
            let mut has_barrier = false;
            for &lb in &loop_bbs {
                for inst in &ir_fn.blocks[lb.index()].insts {
                    match inst.op {
                        IrOp::BufLoadBool(_, _)
                        | IrOp::BufLoadI64(_, _)
                        | IrOp::BufLoadF64(_, _)
                        | IrOp::BufLoadU8(_, _)
                        | IrOp::BufLoadI32(_, _)
                        | IrOp::BufLoadF32(_, _)
                        | IrOp::BufStoreBool(_, _, _)
                        | IrOp::BufStoreI64(_, _, _)
                        | IrOp::BufStoreF64(_, _, _)
                        | IrOp::BufStoreU8(_, _, _)
                        | IrOp::BufStoreI32(_, _, _)
                        | IrOp::BufStoreF32(_, _, _) => has_buf_mem = true,
                        IrOp::CallDyn { .. }
                        | IrOp::CallDynEx { .. }
                        | IrOp::CallMethod { .. }
                        | IrOp::CallDirect { .. }
                        | IrOp::CallNative { .. }
                        | IrOp::Raise(_)
                        | IrOp::RaiseFrom(_, _)
                        | IrOp::AssertFail(_) => {
                            has_barrier = true;
                            break;
                        }
                        _ => {}
                    }
                }
                if has_barrier {
                    break;
                }
            }
            if has_buf_mem && !has_barrier {
                let lmd = self.alloc_loop_vec_md();
                hints.vec_backedges.insert((from_bb, header_bb), lmd);
            }
        }

        hints
    }

    fn emit_function(&mut self, ir_fn: &IrFunction, ir_module: &IrModule, func_id_offset: u32) {
        let sym = self.fn_sym(ir_fn.id);
        let ret_ty = llvm_ty(ir_fn.return_type);
        let use_inner = Self::has_deopt_inner(ir_fn, ir_module);
        let body_sym = if use_inner {
            format!("{sym}_inner")
        } else {
            sym.clone()
        };
        let body_ret_ty = if use_inner {
            format!("{{ {ret_ty}, i1 }}")
        } else {
            ret_ty.to_owned()
        };
        let params: Vec<String> = ir_fn
            .param_types
            .iter()
            .enumerate()
            .map(|(i, &t)| format!("{} %arg_{i}", llvm_ty(t)))
            .collect();
        let disp_name = if ir_fn.id == ir_module.entry {
            "<module>"
        } else {
            ir_fn.name.split('$').next().unwrap_or(&ir_fn.name)
        };
        let decl_line = ir_fn.source_line.max(1);
        let sp_md = self.alloc_subprogram_md(disp_name, &body_sym, decl_line);
        let _ = writeln!(self.body, "; pyc-fn: {}", ir_fn.name);
        if let Some(sp) = sp_md {
            let _ = writeln!(
                self.body,
                "define internal {body_ret_ty} @{body_sym}({}) !dbg !{sp} {{\nentry:",
                params.join(", ")
            );
        } else {
            let _ = writeln!(
                self.body,
                "define internal {body_ret_ty} @{body_sym}({}) {{\nentry:",
                params.join(", ")
            );
        }

        // Track which local slots are actually still referenced after `mem2reg` SSA promotion.
        let mut used_locals: Vec<bool> = vec![false; ir_fn.locals.len()];
        for bb in &ir_fn.blocks {
            for inst in &bb.insts {
                match inst.op {
                    IrOp::LoadLocal(loc) | IrOp::StoreLocal(loc, _) => {
                        if let Some(slot) = used_locals.get_mut(loc.index()) {
                            *slot = true;
                        }
                    }
                    IrOp::PinBuffer { len_local, .. } => {
                        if let Some(slot) = used_locals.get_mut(len_local.index()) {
                            *slot = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        let rpo = reachable_rpo(ir_fn);
        let rpo_set: FxHashSet<BlockId> = rpo.iter().copied().collect();
        let rpo_pos: FxHashMap<BlockId, usize> =
            rpo.iter().enumerate().map(|(i, &b)| (b, i)).collect();

        // Build value type table across all reachable block params + instructions.
        let mut val_tys: FxHashMap<ValueId, IrType> = FxHashMap::default();
        for &bid in &rpo {
            let bb = &ir_fn.blocks[bid.index()];
            for &(pv, pty) in &bb.params {
                val_tys.insert(pv, pty);
            }
            for inst in &bb.insts {
                val_tys.insert(inst.result, inst.ty);
            }
        }

        let nonzero_floats = pyc_ir::compute_nonzero_floats(ir_fn);
        let uses_dyn = ir_fn.return_type == IrType::Dyn
            || ir_fn.param_types.contains(&IrType::Dyn)
            || ir_fn
                .locals
                .iter()
                .enumerate()
                .any(|(i, l)| used_locals[i] && l.ty == IrType::Dyn)
            || rpo.iter().any(|&bid| {
                let bb = &ir_fn.blocks[bid.index()];
                bb.params.iter().any(|&(_, t)| t == IrType::Dyn)
                    || bb.insts.iter().any(|inst| {
                        let is_pure_self_rec = matches!(
                            inst.op,
                            IrOp::CallDirect { func, .. } if func == ir_fn.id && ir_fn.is_pure
                        );
                        if is_pure_self_rec {
                            return false;
                        }
                        if let IrOp::CallDirect { func, .. } = inst.op {
                            let tf = &ir_module.functions[func.index()];
                            if tf.global_name.is_some()
                                || (!ir_module.fast_i64
                                    && tf.is_pure
                                    && tf.deopt_fallback.is_some())
                            {
                                return true;
                            }
                        }
                        inst.ty == IrType::Dyn
                            && !matches!(
                                inst.op,
                                IrOp::SetLine(_)
                                    | IrOp::ConstNone
                                    | IrOp::StoreLocal(_, _)
                                    | IrOp::BufStoreBool(_, _, _)
                                    | IrOp::BufStoreI64(_, _, _)
                                    | IrOp::BufStoreF64(_, _, _)
                                    | IrOp::BufStoreU8(_, _, _)
                                    | IrOp::BufStoreI32(_, _, _)
                                    | IrOp::BufStoreF32(_, _, _)
                                    | IrOp::PgoInit(_)
                                    | IrOp::PgoRecordParam { .. }
                                    | IrOp::PgoRecordBranch { .. }
                                    | IrOp::PgoRecordCall { .. }
                            )
                    })
            });
        let simd_hints = self.compute_simd_hints(ir_fn, &rpo, &rpo_pos);
        let fn_can_raise = ir_fn.blocks.iter().any(|bb| {
            bb.insts.iter().any(|i| {
                matches!(
                    i.op,
                    IrOp::Raise(_) | IrOp::RaiseFrom(_, _) | IrOp::AssertFail(_) | IrOp::CheckExc
                )
            })
        });
        let all_lines_live = ir_module.uses_tracing || ir_module.trace_enabled;
        let emit_tb = !ir_fn.is_specialized
            || fn_can_raise
            || all_lines_live
            || ir_module.uses_frame_introspection
            || ir_fn.frame_layout.is_some();
        let live_setlines = if emit_tb && !all_lines_live {
            compute_live_setlines(ir_fn, &nonzero_floats)
        } else {
            FxHashSet::default()
        };
        let (live_in, safe_drain_after) = if uses_dyn {
            pyc_ir::compute_dyn_liveness(ir_fn, &rpo, &val_tys)
        } else {
            (FxHashMap::default(), FxHashMap::default())
        };
        let backedge_may_alloc = if uses_dyn {
            let block_may_alloc: Vec<bool> = ir_fn
                .blocks
                .iter()
                .map(|bb| {
                    bb.insts.iter().any(|i| {
                        op_can_observe_line(&i.op, &nonzero_floats)
                            || matches!(
                                i.op,
                                IrOp::BoxInt(_)
                                    | IrOp::CheckedIntAdd(_, _)
                                    | IrOp::CheckedIntSub(_, _)
                                    | IrOp::CheckedIntMul(_, _)
                            )
                    })
                })
                .collect();
            pyc_ir::compute_backedge_loop_may_alloc(ir_fn, &rpo, &block_may_alloc)
        } else {
            FxHashSet::default()
        };

        // Pre-allocate only referenced local slots + reusable scratch stack arrays in `entry`!
        for (i, decl) in ir_fn.locals.iter().enumerate() {
            if !used_locals[i] {
                continue;
            }
            let lty = llvm_ty(decl.ty);
            let _ = writeln!(self.body, "  %loc_{i} = alloca {lty}, align 8");
            let init_val = default_llvm_val(decl.ty);
            let _ = writeln!(self.body, "  store {lty} {init_val}, ptr %loc_{i}, align 8");
        }
        // Stack slot for `PinBuffer` `out_len` pointer.
        let has_pin = ir_fn.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::PinBuffer { .. }))
        });
        if has_pin {
            self.body.push_str("  %pin_len_tmp = alloca i64, align 8\n");
        }
        let has_pic_preload = ir_fn.blocks.iter().any(|bb| {
            bb.insts.iter().any(|i| {
                matches!(i.op, IrOp::PicPreload(_))
                    || matches!(&i.op, IrOp::PicMethodId { preload_spec, .. } if !preload_spec.is_empty())
            })
        });
        if has_pic_preload {
            self.body
                .push_str("  %pic_preload = alloca [4 x i64], align 8\n");
        }
        // Max stack array length needed for MakeList / MakeTuple / CallDyn / MakeFunc / etc.
        let max_pack = compute_max_pack_len(ir_fn);
        if max_pack > 0 {
            let _ = writeln!(
                self.body,
                "  %pack_buf = alloca [{max_pack} x i64], align 8"
            );
        }

        let lazy_tb_line = emit_tb && !all_lines_live && !live_setlines.is_empty();
        if lazy_tb_line {
            let _ = writeln!(
                self.body,
                "  %tb_cur_line = alloca i32, align 4\n\
                 \x20 %tb_synced_line = alloca i32, align 4\n\
                 \x20 store i32 {decl_line}, ptr %tb_cur_line\n\
                 \x20 store i32 0, ptr %tb_synced_line"
            );
        }

        if emit_tb {
            let (fp, fl) = self.intern_bytes(ir_module.file_name.as_bytes());
            let (np, nl) = self.intern_bytes(disp_name.as_bytes());
            let _ = writeln!(
                self.body,
                "  call void @pyc_rt_tb_push(ptr {fp}, i64 {fl}, ptr {np}, i64 {nl}, i32 {}, i32 {})",
                decl_line,
                ir_fn.param_types.len()
            );
        }
        if uses_dyn {
            self.body.push_str("  call void @pyc_rt_frame_enter()\n");
        }

        let need_deopt = !ir_module.fast_i64
            && ir_fn.is_specialized
            && ir_fn.is_pure
            && ir_fn.deopt_fallback.is_some();

        // Map PGO branch weights by `BlockId`.
        let branch_wt_map: FxHashMap<BlockId, (u64, u64)> = ir_fn
            .branch_weights
            .iter()
            .map(|&(b, t, f)| (b, (t, f)))
            .collect();

        self.body.push_str("  br label %bb_0\n");

        let mut tmp_counter: u32 = 0;
        let mut need_dead_unreachable = false;
        let mut cur_line = decl_line;

        // Compute value use counts to fuse single-use `CallDirect -> Box*` (preserving exact BigInt fallback!).
        let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
        for &bid in &rpo {
            let bb = &ir_fn.blocks[bid.index()];
            for inst in &bb.insts {
                for_each_op_val_llvm(&inst.op, |u| {
                    *use_counts.entry(u).or_insert(0) += 1;
                });
            }
            bb.terminator.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }

        // Pass 1: emit each reachable block's instructions + terminator into its own buffer while
        // recording exact LLVM predecessor exit labels for every incoming `BasicBlock.params` edge!
        let saved_body = std::mem::take(&mut self.body);
        let mut emitted_blocks: Vec<(BlockId, String)> = Vec::with_capacity(rpo.len());
        let mut phi_incoming: FxHashMap<BlockId, Vec<(String, Vec<ValueId>)>> =
            FxHashMap::default();
        let mut trampolines = String::new();

        for (rpo_idx, &bid) in rpo.iter().enumerate() {
            let bb = &ir_fn.blocks[bid.index()];
            let drain_flags = safe_drain_after.get(&bid);
            self.body.clear();
            let mut block_line_synced = false;

            let mut inst_idx = 0usize;
            while inst_idx < bb.insts.len() {
                let inst = &bb.insts[inst_idx];
                if let IrOp::SetLine(ln) = inst.op {
                    if ln > 0 {
                        cur_line = ln;
                    }
                    if lazy_tb_line && live_setlines.contains(&inst.result) {
                        block_line_synced = false;
                    }
                } else if lazy_tb_line
                    && !block_line_synced
                    && op_can_observe_line(&inst.op, &nonzero_floats)
                {
                    let sync_before = self.body.len();
                    let sid = next_tmp(&mut tmp_counter);
                    let _ = writeln!(
                        self.body,
                        "  %tbl_cur_{sid} = load i32, ptr %tb_cur_line\n\
                         \x20 %tbl_syn_{sid} = load i32, ptr %tb_synced_line\n\
                         \x20 %tbl_ne_{sid} = icmp ne i32 %tbl_cur_{sid}, %tbl_syn_{sid}\n\
                         \x20 br i1 %tbl_ne_{sid}, label %tb_sync_do_{sid}, label %tb_sync_done_{sid}\n\
                         tb_sync_do_{sid}:\n\
                         \x20 store i32 %tbl_cur_{sid}, ptr %tb_synced_line\n\
                         \x20 call void @pyc_rt_tb_set_line(i32 %tbl_cur_{sid})\n\
                         \x20 br label %tb_sync_done_{sid}\n\
                         tb_sync_done_{sid}:"
                    );
                    if let Some(sp) = sp_md {
                        let loc = self.dbg_loc_md(sp, cur_line);
                        self.tag_body_with_dbg(sync_before, loc);
                    }
                    block_line_synced = true;
                }
                let before = self.body.len();
                // Fuse single-use `CallDirect` immediately followed by `BoxInt`/`BoxFloat`/`BoxBool`
                // so a BigInt deopt fallback returns full arbitrary-precision `PyVal` without truncation!
                if inst_idx + 1 < bb.insts.len()
                    && use_counts.get(&inst.result).copied().unwrap_or(0) == 1
                    && let IrOp::CallDirect { func, args } = &inst.op
                    && let Some(box_ty) = match bb.insts[inst_idx + 1].op {
                        IrOp::BoxInt(v) if v == inst.result => Some(IrType::Int64),
                        IrOp::BoxFloat(v) if v == inst.result => Some(IrType::Float64),
                        IrOp::BoxBool(v) if v == inst.result => Some(IrType::Bool),
                        _ => None,
                    }
                {
                    let boxed_res = format!("%v{}", bb.insts[inst_idx + 1].result.0);
                    self.emit_call_direct(
                        &boxed_res,
                        *func,
                        args,
                        inst.ty,
                        Some(box_ty),
                        ir_fn,
                        ir_module,
                        need_deopt,
                        &val_tys,
                        &mut tmp_counter,
                    );
                    if let Some(sp) = sp_md {
                        let loc = self.dbg_loc_md(sp, cur_line);
                        self.tag_body_with_dbg(before, loc);
                    }
                    inst_idx += 2;
                    continue;
                }

                self.emit_inst(
                    inst,
                    ir_fn,
                    ir_module,
                    func_id_offset,
                    need_deopt,
                    emit_tb,
                    all_lines_live,
                    &live_setlines,
                    &nonzero_floats,
                    &val_tys,
                    &simd_hints,
                    &mut tmp_counter,
                );
                // Deterministic temporary cleanup at statement boundaries where zero Dyn SSA regs are live!
                if uses_dyn
                    && drain_flags
                        .is_some_and(|flags| flags.get(inst_idx).copied().unwrap_or(false))
                {
                    let is_stmt_store = match &inst.op {
                        IrOp::StoreLocal(loc, _) => ir_fn.locals[loc.index()].ty == IrType::Dyn,
                        IrOp::StoreGlobal(_, _) | IrOp::DelGlobal(_) => true,
                        _ => false,
                    };
                    if is_stmt_store {
                        self.body.push_str("  call void @pyc_rt_drain_temps()\n");
                    }
                }
                if let Some(sp) = sp_md {
                    let loc = self.dbg_loc_md(sp, cur_line);
                    self.tag_body_with_dbg(before, loc);
                }
                inst_idx += 1;
            }

            // Determine the exact LLVM basic block label active right before the terminator
            // (instructions like BoxInt/IntAdd/CallDirect may have created internal sub-labels!).
            let exit_label = last_llvm_label(&self.body, bid);

            match &bb.terminator {
                Terminator::Jump(target, args) => {
                    let edge_carries_dyn =
                        args.iter().any(|&a| val_tys.get(&a) == Some(&IrType::Dyn));
                    let target_has_dyn_param = ir_fn
                        .blocks
                        .get(target.index())
                        .is_some_and(|tb| tb.params.iter().any(|&(_, t)| t == IrType::Dyn));
                    if uses_dyn
                        && backedge_may_alloc.contains(&(bid, *target))
                        && !edge_carries_dyn
                        && !target_has_dyn_param
                        && rpo_pos.get(target).is_some_and(|&tp| tp <= rpo_idx)
                        && live_in.get(target).is_some_and(FxHashSet::is_empty)
                    {
                        self.body.push_str("  call void @pyc_rt_drain_temps()\n");
                    }
                    if rpo_set.contains(target) {
                        if !args.is_empty() {
                            phi_incoming
                                .entry(*target)
                                .or_default()
                                .push((exit_label, args.clone()));
                        }
                        if let Some(&lmd) = simd_hints.vec_backedges.get(&(bid, *target)) {
                            let _ = writeln!(
                                self.body,
                                "  br label %bb_{}, !llvm.loop !{lmd}",
                                target.0
                            );
                        } else {
                            let _ = writeln!(self.body, "  br label %bb_{}", target.0);
                        }
                    } else {
                        self.body.push_str("  unreachable\n");
                    }
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    let cv = fmt_val(*cond, IrType::Bool, &val_tys);
                    let t_id = next_tmp(&mut tmp_counter);
                    let _ = writeln!(self.body, "  %t{t_id} = icmp ne i8 {cv}, 0");

                    let need_tramp =
                        then_bb == else_bb && !then_args.is_empty() && then_args != else_args;
                    let tb = if !rpo_set.contains(then_bb) {
                        need_dead_unreachable = true;
                        "%dead_unreachable".to_owned()
                    } else if need_tramp {
                        let lbl = format!("br_t_{}_{t_id}", bid.0);
                        let _ = writeln!(trampolines, "{lbl}:\n  br label %bb_{}", then_bb.0);
                        phi_incoming
                            .entry(*then_bb)
                            .or_default()
                            .push((lbl.clone(), then_args.clone()));
                        format!("%{lbl}")
                    } else {
                        if !then_args.is_empty() {
                            phi_incoming
                                .entry(*then_bb)
                                .or_default()
                                .push((exit_label.clone(), then_args.clone()));
                        }
                        format!("%bb_{}", then_bb.0)
                    };
                    let eb = if !rpo_set.contains(else_bb) {
                        need_dead_unreachable = true;
                        "%dead_unreachable".to_owned()
                    } else if need_tramp {
                        let lbl = format!("br_e_{}_{t_id}", bid.0);
                        let _ = writeln!(trampolines, "{lbl}:\n  br label %bb_{}", else_bb.0);
                        phi_incoming
                            .entry(*else_bb)
                            .or_default()
                            .push((lbl.clone(), else_args.clone()));
                        format!("%{lbl}")
                    } else {
                        if !else_args.is_empty() {
                            phi_incoming
                                .entry(*else_bb)
                                .or_default()
                                .push((exit_label, else_args.clone()));
                        }
                        format!("%bb_{}", else_bb.0)
                    };
                    let loop_md = simd_hints
                        .vec_backedges
                        .get(&(bid, *then_bb))
                        .or_else(|| simd_hints.vec_backedges.get(&(bid, *else_bb)))
                        .copied();
                    match (branch_wt_map.get(&bid), loop_md) {
                        (Some(&(tw, fw)), Some(lmd)) => {
                            let md_id = self.alloc_prof_md(tw, fw);
                            let _ = writeln!(
                                self.body,
                                "  br i1 %t{t_id}, label {tb}, label {eb}, !prof !{md_id}, !llvm.loop !{lmd}"
                            );
                        }
                        (Some(&(tw, fw)), None) => {
                            let md_id = self.alloc_prof_md(tw, fw);
                            let _ = writeln!(
                                self.body,
                                "  br i1 %t{t_id}, label {tb}, label {eb}, !prof !{md_id}"
                            );
                        }
                        (None, Some(lmd)) => {
                            let _ = writeln!(
                                self.body,
                                "  br i1 %t{t_id}, label {tb}, label {eb}, !llvm.loop !{lmd}"
                            );
                        }
                        (None, None) => {
                            let _ = writeln!(self.body, "  br i1 %t{t_id}, label {tb}, label {eb}");
                        }
                    }
                }
                Terminator::Return(rv) => {
                    let v = fmt_val(*rv, ir_fn.return_type, &val_tys);
                    if emit_tb {
                        let ret_boxed = match ir_fn.return_type {
                            IrType::Dyn => v.clone(),
                            IrType::Int64 => {
                                let tid = next_tmp(&mut tmp_counter);
                                let _ = writeln!(
                                    self.body,
                                    "  %rb_{tid} = call i64 @pyc_rt_box_int(i64 {v})"
                                );
                                format!("%rb_{tid}")
                            }
                            IrType::Float64 => {
                                let tid = next_tmp(&mut tmp_counter);
                                let _ = writeln!(
                                    self.body,
                                    "  %rb_{tid} = call i64 @pyc_rt_box_float(double {v})"
                                );
                                format!("%rb_{tid}")
                            }
                            IrType::Bool => {
                                let tid = next_tmp(&mut tmp_counter);
                                let _ = writeln!(
                                    self.body,
                                    "  %rb_{tid} = call i64 @pyc_rt_box_bool(i8 {v})"
                                );
                                format!("%rb_{tid}")
                            }
                        };
                        let _ =
                            writeln!(self.body, "  call void @pyc_rt_tb_pop_ret(i64 {ret_boxed})");
                    }
                    if uses_dyn {
                        if ir_fn.return_type == IrType::Dyn {
                            let tid = next_tmp(&mut tmp_counter);
                            let _ = writeln!(
                                self.body,
                                "  %ri_m_{tid} = and i64 {v}, -281474976710656\n\
                                 \x20 %ri_o_{tid} = icmp eq i64 %ri_m_{tid}, -1407374883553280\n\
                                 \x20 br i1 %ri_o_{tid}, label %ri_do_{tid}, label %ri_ok_{tid}\n\
                                 ri_do_{tid}:\n\
                                 \x20 call void @pyc_rt_inc_ref(i64 {v})\n\
                                 \x20 br label %ri_ok_{tid}\n\
                                 ri_ok_{tid}:"
                            );
                        }
                        for (li, decl) in ir_fn.locals.iter().enumerate() {
                            if used_locals[li] && decl.ty == IrType::Dyn {
                                let tid = next_tmp(&mut tmp_counter);
                                let _ = writeln!(
                                    self.body,
                                    "  %rl_{tid} = load i64, ptr %loc_{li}, align 8\n\
                                     \x20 %rd_m_{tid} = and i64 %rl_{tid}, -281474976710656\n\
                                     \x20 %rd_o_{tid} = icmp eq i64 %rd_m_{tid}, -1407374883553280\n\
                                     \x20 br i1 %rd_o_{tid}, label %rd_do_{tid}, label %rd_ok_{tid}\n\
                                     rd_do_{tid}:\n\
                                     \x20 call void @pyc_rt_dec_ref(i64 %rl_{tid})\n\
                                     \x20 br label %rd_ok_{tid}\n\
                                     rd_ok_{tid}:"
                                );
                            }
                        }
                        let exit_v = if ir_fn.return_type == IrType::Dyn {
                            v.clone()
                        } else {
                            PyVal::NONE.to_bits().to_string()
                        };
                        let _ = writeln!(self.body, "  call void @pyc_rt_frame_exit(i64 {exit_v})");
                    }
                    if use_inner {
                        let tid = next_tmp(&mut tmp_counter);
                        let _ = writeln!(
                            self.body,
                            "  %ri_{tid} = insertvalue {{ {ret_ty}, i1 }} {{ {ret_ty} undef, i1 false }}, {ret_ty} {v}, 0\n\
                             \x20 ret {{ {ret_ty}, i1 }} %ri_{tid}"
                        );
                    } else {
                        let _ = writeln!(self.body, "  ret {ret_ty} {v}");
                    }
                }
                Terminator::Unreachable => {
                    self.body.push_str("  unreachable\n");
                }
            }

            emitted_blocks.push((bid, std::mem::take(&mut self.body)));
        }

        // Pass 2: assemble blocks with native LLVM `phi` nodes at the top of each parameterized block!
        self.body = saved_body;
        for (bid, chunk) in emitted_blocks {
            let bb = &ir_fn.blocks[bid.index()];
            let _ = writeln!(self.body, "bb_{}:", bid.0);
            if !bb.params.is_empty() {
                let incoming = phi_incoming.get(&bid);
                for (pidx, &(pv, pty)) in bb.params.iter().enumerate() {
                    let lty = llvm_ty(pty);
                    let _ = write!(self.body, "  %v{} = phi {lty} ", pv.0);
                    if let Some(edges) = incoming {
                        for (eidx, (pred_lbl, args)) in edges.iter().enumerate() {
                            if eidx > 0 {
                                self.body.push_str(", ");
                            }
                            let arg_s = args
                                .get(pidx)
                                .map(|&a| fmt_val(a, pty, &val_tys))
                                .unwrap_or_else(|| default_llvm_val(pty));
                            let _ = write!(self.body, "[ {arg_s}, %{pred_lbl} ]");
                        }
                    }
                    self.body.push('\n');
                }
            }
            self.body.push_str(&chunk);
        }
        if !trampolines.is_empty() {
            self.body.push_str(&trampolines);
        }

        if need_dead_unreachable {
            self.body.push_str("dead_unreachable:\n  unreachable\n");
        }

        if need_deopt {
            self.body.push_str("deopt_bb:\n");
            if !use_inner {
                self.body.push_str("  call void @pyc_rt_signal_deopt()\n");
            }
            if uses_dyn {
                for (li, decl) in ir_fn.locals.iter().enumerate() {
                    if used_locals[li] && decl.ty == IrType::Dyn {
                        let tid = next_tmp(&mut tmp_counter);
                        let _ = writeln!(
                            self.body,
                            "  %dl_{tid} = load i64, ptr %loc_{li}, align 8\n\
                             \x20 call void @pyc_rt_dec_ref(i64 %dl_{tid})"
                        );
                    }
                }
                let none_bits = PyVal::NONE.to_bits();
                let _ = writeln!(self.body, "  call void @pyc_rt_frame_exit(i64 {none_bits})");
            }
            if emit_tb {
                self.body.push_str("  call void @pyc_rt_tb_pop()\n");
            }
            let dv = default_llvm_val(ir_fn.return_type);
            if use_inner {
                let _ = writeln!(
                    self.body,
                    "  ret {{ {ret_ty}, i1 }} {{ {ret_ty} {dv}, i1 true }}"
                );
            } else {
                let _ = writeln!(self.body, "  ret {ret_ty} {dv}");
            }
        }

        self.body.push_str("}\n\n");

        if use_inner {
            // Emit thin public wrapper `@{sym}` forwarding to `@{body_sym}` and setting the
            // runtime deopt flag only on the cold overflow path!
            let call_args: Vec<String> = ir_fn
                .param_types
                .iter()
                .enumerate()
                .map(|(i, &t)| format!("{} %arg_{i}", llvm_ty(t)))
                .collect();
            let dv = default_llvm_val(ir_fn.return_type);
            let _ = writeln!(
                self.body,
                "define internal {ret_ty} @{sym}({}) {{\n\
                 entry:\n\
                 \x20 %wr_r = call {{ {ret_ty}, i1 }} @{body_sym}({})\n\
                 \x20 %wr_v = extractvalue {{ {ret_ty}, i1 }} %wr_r, 0\n\
                 \x20 %wr_o = extractvalue {{ {ret_ty}, i1 }} %wr_r, 1\n\
                 \x20 br i1 %wr_o, label %wr_deopt, label %wr_ok\n\
                 wr_ok:\n\
                 \x20 ret {ret_ty} %wr_v\n\
                 wr_deopt:\n\
                 \x20 call void @pyc_rt_signal_deopt()\n\
                 \x20 ret {ret_ty} {dv}\n\
                 }}\n",
                params.join(", "),
                call_args.join(", ")
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_inst(
        &mut self,
        inst: &IrInst,
        ir_fn: &IrFunction,
        ir_module: &IrModule,
        func_id_offset: u32,
        need_deopt: bool,
        emit_tb: bool,
        all_lines_live: bool,
        live_setlines: &FxHashSet<ValueId>,
        nonzero_floats: &FxHashSet<ValueId>,
        val_tys: &FxHashMap<ValueId, IrType>,
        simd_hints: &SimdHints,
        tmp: &mut u32,
    ) {
        let r = format!("%v{}", inst.result.0);
        let none_bits = PyVal::NONE.to_bits() as i64;
        let get = |id: ValueId, expected: IrType| fmt_val(id, expected, val_tys);

        match &inst.op {
            IrOp::ConstInt(k) => {
                let _ = writeln!(self.body, "  {r} = add i64 0, {k}");
            }
            IrOp::ConstFloat(f) => {
                let hex = format_f64_hex(*f);
                let _ = writeln!(self.body, "  {r} = fadd double {hex}, 0x0000000000000000");
            }
            IrOp::ConstBool(b) => {
                let _ = writeln!(self.body, "  {r} = add i8 0, {}", i8::from(*b));
            }
            IrOp::ConstNone => {
                let _ = writeln!(self.body, "  {r} = add i64 0, {none_bits}");
            }
            IrOp::ConstBigInt(dec) => {
                let (p, l) = self.intern_bytes(dec.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_const_bigint(ptr {p}, i64 {l})"
                );
            }
            IrOp::ConstStr(s) => {
                let (p, l) = self.intern_bytes(s.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_const_str(ptr {p}, i64 {l})"
                );
            }
            IrOp::ConstBytes(bs) => {
                let (p, l) = self.intern_bytes(bs);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_const_bytes(ptr {p}, i64 {l})"
                );
            }
            IrOp::ConstComplex(im) => {
                let hex = format_f64_hex(*im);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_const_complex(double {hex})"
                );
            }
            IrOp::Param(idx) => {
                let lty = llvm_ty(inst.ty);
                match inst.ty {
                    IrType::Float64 => {
                        let _ = writeln!(
                            self.body,
                            "  {r} = fadd double %arg_{idx}, 0x0000000000000000"
                        );
                    }
                    _ => {
                        let _ = writeln!(self.body, "  {r} = add {lty} %arg_{idx}, 0");
                    }
                }
            }
            IrOp::Copy(src) => {
                let sv = get(*src, inst.ty);
                let lty = llvm_ty(inst.ty);
                match inst.ty {
                    IrType::Float64 => {
                        let _ = writeln!(self.body, "  {r} = fadd double {sv}, 0x0000000000000000");
                    }
                    _ => {
                        let _ = writeln!(self.body, "  {r} = add {lty} {sv}, 0");
                    }
                }
            }
            IrOp::SetLine(ln) => {
                if emit_tb && all_lines_live {
                    let _ = writeln!(self.body, "  call void @pyc_rt_tb_set_line(i32 {ln})");
                } else if emit_tb && live_setlines.contains(&inst.result) {
                    let _ = writeln!(self.body, "  store i32 {ln}, ptr %tb_cur_line");
                }
                let _ = writeln!(self.body, "  {r} = add i64 0, {none_bits}");
            }

            // --- Inline NaN-Boxing / Unboxing ---
            IrOp::BoxInt(a) => {
                let x = get(*a, IrType::Int64);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %bi_shl_{id} = shl i64 {x}, 16\n\
                     \x20 %bi_sext_{id} = ashr i64 %bi_shl_{id}, 16\n\
                     \x20 %bi_ok_{id} = icmp eq i64 %bi_sext_{id}, {x}\n\
                     \x20 br i1 %bi_ok_{id}, label %bi_fast_{id}, label %bi_slow_{id}\n\
                     bi_fast_{id}:\n\
                     \x20 %bi_pay_{id} = and i64 {x}, 281474976710655\n\
                     \x20 %bi_fv_{id} = or i64 %bi_pay_{id}, -1688849860263936\n\
                     \x20 br label %bi_done_{id}\n\
                     bi_slow_{id}:\n\
                     \x20 %bi_sv_{id} = call i64 @pyc_rt_box_int(i64 {x})\n\
                     \x20 br label %bi_done_{id}\n\
                     bi_done_{id}:\n\
                     \x20 {r} = phi i64 [ %bi_fv_{id}, %bi_fast_{id} ], [ %bi_sv_{id}, %bi_slow_{id} ]"
                );
            }
            IrOp::UnboxInt(a) => {
                let x = get(*a, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ui_m_{id} = and i64 {x}, -281474976710656\n\
                     \x20 %ui_ok_{id} = icmp eq i64 %ui_m_{id}, -1688849860263936\n\
                     \x20 br i1 %ui_ok_{id}, label %ui_fast_{id}, label %ui_slow_{id}\n\
                     ui_fast_{id}:\n\
                     \x20 %ui_shl_{id} = shl i64 {x}, 16\n\
                     \x20 %ui_fv_{id} = ashr i64 %ui_shl_{id}, 16\n\
                     \x20 br label %ui_done_{id}\n\
                     ui_slow_{id}:\n\
                     \x20 %ui_sv_{id} = call i64 @pyc_rt_unbox_int(i64 {x})\n\
                     \x20 br label %ui_done_{id}\n\
                     ui_done_{id}:\n\
                     \x20 {r} = phi i64 [ %ui_fv_{id}, %ui_fast_{id} ], [ %ui_sv_{id}, %ui_slow_{id} ]"
                );
            }
            IrOp::BoxFloat(a) => {
                let x = get(*a, IrType::Float64);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %bf_bits_{id} = bitcast double {x} to i64\n\
                     \x20 %bf_nan_{id} = fcmp uno double {x}, {x}\n\
                     \x20 {r} = select i1 %bf_nan_{id}, i64 9221120237041090560, i64 %bf_bits_{id}"
                );
            }
            IrOp::UnboxFloat(a) => {
                let x = get(*a, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %uf_m_{id} = and i64 {x}, -2251799813685248\n\
                     \x20 %uf_ok_{id} = icmp ne i64 %uf_m_{id}, -2251799813685248\n\
                     \x20 br i1 %uf_ok_{id}, label %uf_fast_{id}, label %uf_slow_{id}\n\
                     uf_fast_{id}:\n\
                     \x20 %uf_fv_{id} = bitcast i64 {x} to double\n\
                     \x20 br label %uf_done_{id}\n\
                     uf_slow_{id}:\n\
                     \x20 %uf_sv_{id} = call double @pyc_rt_unbox_float(i64 {x})\n\
                     \x20 br label %uf_done_{id}\n\
                     uf_done_{id}:\n\
                     \x20 {r} = phi double [ %uf_fv_{id}, %uf_fast_{id} ], [ %uf_sv_{id}, %uf_slow_{id} ]"
                );
            }
            IrOp::BoxBool(a) => {
                let x = get(*a, IrType::Bool);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %bb_nz_{id} = icmp ne i8 {x}, 0\n\
                     \x20 {r} = select i1 %bb_nz_{id}, i64 -1970324836974591, i64 -1970324836974592"
                );
            }
            IrOp::UnboxBool(a) => {
                let x = get(*a, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ub_m_{id} = and i64 {x}, -281474976710656\n\
                     \x20 %ub_ok_{id} = icmp eq i64 %ub_m_{id}, -1970324836974592\n\
                     \x20 br i1 %ub_ok_{id}, label %ub_fast_{id}, label %ub_slow_{id}\n\
                     ub_fast_{id}:\n\
                     \x20 %ub_b_{id} = and i64 {x}, 1\n\
                     \x20 %ub_fv_{id} = trunc i64 %ub_b_{id} to i8\n\
                     \x20 br label %ub_done_{id}\n\
                     ub_slow_{id}:\n\
                     \x20 %ub_sv_{id} = call i8 @pyc_rt_unbox_bool(i64 {x})\n\
                     \x20 br label %ub_done_{id}\n\
                     ub_done_{id}:\n\
                     \x20 {r} = phi i8 [ %ub_fv_{id}, %ub_fast_{id} ], [ %ub_sv_{id}, %ub_slow_{id} ]"
                );
            }
            IrOp::IntToFloat(a) => {
                let x = get(*a, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = sitofp i64 {x} to double");
            }

            // --- Native Unboxed Scalar Arithmetic ---
            IrOp::IntAdd(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                if need_deopt {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %oa_{id} = call {{ i64, i1 }} @llvm.sadd.with.overflow.i64(i64 {x}, i64 {y})\n\
                         \x20 {r} = extractvalue {{ i64, i1 }} %oa_{id}, 0\n\
                         \x20 %of_{id} = extractvalue {{ i64, i1 }} %oa_{id}, 1\n\
                         \x20 br i1 %of_{id}, label %deopt_bb, label %ok_{id}\n\
                         ok_{id}:"
                    );
                } else {
                    let _ = writeln!(self.body, "  {r} = add i64 {x}, {y}");
                }
            }
            IrOp::IntSub(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                if need_deopt {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %os_{id} = call {{ i64, i1 }} @llvm.ssub.with.overflow.i64(i64 {x}, i64 {y})\n\
                         \x20 {r} = extractvalue {{ i64, i1 }} %os_{id}, 0\n\
                         \x20 %of_{id} = extractvalue {{ i64, i1 }} %os_{id}, 1\n\
                         \x20 br i1 %of_{id}, label %deopt_bb, label %ok_{id}\n\
                         ok_{id}:"
                    );
                } else {
                    let _ = writeln!(self.body, "  {r} = sub i64 {x}, {y}");
                }
            }
            IrOp::IntMul(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                if need_deopt {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %om_{id} = call {{ i64, i1 }} @llvm.smul.with.overflow.i64(i64 {x}, i64 {y})\n\
                         \x20 {r} = extractvalue {{ i64, i1 }} %om_{id}, 0\n\
                         \x20 %of_{id} = extractvalue {{ i64, i1 }} %om_{id}, 1\n\
                         \x20 br i1 %of_{id}, label %deopt_bb, label %ok_{id}\n\
                         ok_{id}:"
                    );
                } else {
                    let _ = writeln!(self.body, "  {r} = mul i64 {x}, {y}");
                }
            }
            IrOp::IntFloorDiv(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_int_floordiv(i64 {x}, i64 {y})"
                );
            }
            IrOp::IntMod(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_int_mod(i64 {x}, i64 {y})"
                );
            }
            IrOp::IntBitAnd(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = and i64 {x}, {y}");
            }
            IrOp::IntBitOr(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = or i64 {x}, {y}");
            }
            IrOp::IntBitXor(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = xor i64 {x}, {y}");
            }
            IrOp::IntShl(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = shl i64 {x}, {y}");
            }
            IrOp::IntShr(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = ashr i64 {x}, {y}");
            }
            IrOp::IntNeg(a) => {
                let x = get(*a, IrType::Int64);
                if need_deopt {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %on_{id} = icmp eq i64 {x}, -9223372036854775808\n\
                         \x20 br i1 %on_{id}, label %deopt_bb, label %ok_{id}\n\
                         ok_{id}:\n\
                         \x20 {r} = sub i64 0, {x}"
                    );
                } else {
                    let _ = writeln!(self.body, "  {r} = sub i64 0, {x}");
                }
            }
            IrOp::IntInvert(a) => {
                let x = get(*a, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = xor i64 {x}, -1");
            }
            IrOp::IntCmp(kind, a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let cc = match kind {
                    CmpKind::Eq => "eq",
                    CmpKind::NotEq => "ne",
                    CmpKind::Lt => "slt",
                    CmpKind::LtE => "sle",
                    CmpKind::Gt => "sgt",
                    CmpKind::GtE => "sge",
                    _ => "eq",
                };
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ic_{id} = icmp {cc} i64 {x}, {y}\n  {r} = zext i1 %ic_{id} to i8"
                );
            }
            IrOp::FloatAdd(a, b) => {
                let (x, y) = (get(*a, IrType::Float64), get(*b, IrType::Float64));
                let _ = writeln!(self.body, "  {r} = fadd double {x}, {y}");
            }
            IrOp::FloatSub(a, b) => {
                let (x, y) = (get(*a, IrType::Float64), get(*b, IrType::Float64));
                let _ = writeln!(self.body, "  {r} = fsub double {x}, {y}");
            }
            IrOp::FloatMul(a, b) => {
                let (x, y) = (get(*a, IrType::Float64), get(*b, IrType::Float64));
                let _ = writeln!(self.body, "  {r} = fmul double {x}, {y}");
            }
            IrOp::FloatDiv(a, b) => {
                let (x, y) = (get(*a, IrType::Float64), get(*b, IrType::Float64));
                if nonzero_floats.contains(b) {
                    let _ = writeln!(self.body, "  {r} = fdiv double {x}, {y}");
                } else {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %fdz_{id} = fcmp oeq double {y}, 0x0000000000000000\n\
                         \x20 br i1 %fdz_{id}, label %fd_err_{id}, label %fd_ok_{id}\n\
                         fd_ok_{id}:\n\
                         \x20 %fdv_{id} = fdiv double {x}, {y}\n\
                         \x20 br label %fd_done_{id}\n\
                         fd_err_{id}:\n\
                         \x20 %fde_{id} = call double @pyc_rt_float_div(double {x}, double {y})\n\
                         \x20 br label %fd_done_{id}\n\
                         fd_done_{id}:\n\
                         \x20 {r} = phi double [ %fdv_{id}, %fd_ok_{id} ], [ %fde_{id}, %fd_err_{id} ]"
                    );
                }
            }
            IrOp::FloatNeg(a) => {
                let x = get(*a, IrType::Float64);
                let _ = writeln!(self.body, "  {r} = fneg double {x}");
            }
            IrOp::FloatSqrt(a) => {
                let x = get(*a, IrType::Float64);
                let _ = writeln!(self.body, "  {r} = call double @llvm.sqrt.f64(double {x})");
            }
            IrOp::FloatToInt(a) => {
                let x = get(*a, IrType::Float64);
                let _ = writeln!(self.body, "  {r} = fptosi double {x} to i64");
            }
            IrOp::FloatUnaryMath(op, a) => {
                let x = get(*a, IrType::Float64);
                let sym = match op {
                    MathUnaryOp::Sin => "@llvm.sin.f64",
                    MathUnaryOp::Cos => "@llvm.cos.f64",
                    MathUnaryOp::Tan => "@pyc_rt_libm_tan",
                    MathUnaryOp::Exp => "@llvm.exp.f64",
                    MathUnaryOp::Log => "@llvm.log.f64",
                    MathUnaryOp::Floor => "@llvm.floor.f64",
                    MathUnaryOp::Ceil => "@llvm.ceil.f64",
                    MathUnaryOp::Fabs => "@llvm.fabs.f64",
                };
                let _ = writeln!(self.body, "  {r} = call double {sym}(double {x})");
            }
            IrOp::FloatBinaryMath(op, a, b) => {
                let (x, y) = (get(*a, IrType::Float64), get(*b, IrType::Float64));
                let sym = match op {
                    MathBinaryOp::Hypot => "@pyc_rt_libm_hypot",
                    MathBinaryOp::Pow => "@llvm.pow.f64",
                };
                let _ = writeln!(
                    self.body,
                    "  {r} = call double {sym}(double {x}, double {y})"
                );
            }
            IrOp::FloatFma(a, b, c) => {
                let (x, y, z) = (
                    get(*a, IrType::Float64),
                    get(*b, IrType::Float64),
                    get(*c, IrType::Float64),
                );
                let _ = writeln!(
                    self.body,
                    "  {r} = call double @llvm.fma.f64(double {x}, double {y}, double {z})"
                );
            }
            IrOp::FastLen(a) => {
                let x = get(*a, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_fast_len(i64 {x})");
            }
            IrOp::FastOrd(a) => {
                let x = get(*a, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_fast_ord(i64 {x})");
            }
            IrOp::FastChr(a) => {
                let x = get(*a, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_fast_chr(i64 {x})");
            }
            IrOp::IsInstanceBuiltin(a, tag) => {
                let x = get(*a, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_isinstance_builtin(i64 {x}, i8 {tag})"
                );
            }
            IrOp::TryListAppend(list, item) => {
                let (l, v) = (get(*list, IrType::Dyn), get(*item, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i8 @pyc_rt_try_list_append(i64 {l}, i64 {v})"
                );
            }
            IrOp::CallMethod {
                obj,
                attr,
                args,
                ic_slot,
            } => {
                let slot = if *ic_slot != 0 {
                    *ic_slot
                } else {
                    NEXT_LLVM_IC_SLOT.fetch_add(1, Ordering::Relaxed)
                };
                let o = get(*obj, IrType::Dyn);
                let (np, nl) = self.intern_bytes(attr.as_bytes());
                let avals: Vec<String> = args.iter().map(|&a| get(a, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&avals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_call_method_ic(i64 {o}, ptr {np}, i64 {nl}, ptr {ptr}, i32 {len}, i32 {slot})"
                );
            }
            IrOp::PicMethodId {
                obj,
                attr,
                ic_slot,
                preload_spec,
            } => {
                let slot = if *ic_slot != 0 {
                    *ic_slot
                } else {
                    NEXT_LLVM_IC_SLOT.fetch_add(1, Ordering::Relaxed)
                };
                let o = get(*obj, IrType::Dyn);
                let (np, nl) = self.intern_bytes(attr.as_bytes());
                if preload_spec.is_empty() {
                    let _ = writeln!(
                        self.body,
                        "  {r} = call i64 @pyc_rt_pic_method_func_id(i64 {o}, ptr {np}, i64 {nl}, i32 {slot})"
                    );
                } else {
                    let (sp, sl) = self.intern_bytes(preload_spec.as_bytes());
                    let _ = writeln!(
                        self.body,
                        "  {r} = call i64 @pyc_rt_pic_method_attrs(i64 {o}, ptr {np}, i64 {nl}, i32 {slot}, ptr {sp}, i64 {sl}, ptr %pic_preload)"
                    );
                }
            }
            IrOp::PicPreload(k) => {
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %pp_{id} = getelementptr inbounds [4 x i64], ptr %pic_preload, i64 0, i64 {k}\n\
                     \x20 {r} = load i64, ptr %pp_{id}, align 8"
                );
            }
            IrOp::FloatCmp(kind, a, b) => {
                let (x, y) = (get(*a, IrType::Float64), get(*b, IrType::Float64));
                let cc = match kind {
                    CmpKind::Eq => "oeq",
                    CmpKind::NotEq => "une",
                    CmpKind::Lt => "olt",
                    CmpKind::LtE => "ole",
                    CmpKind::Gt => "ogt",
                    CmpKind::GtE => "oge",
                    _ => "oeq",
                };
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %fc_{id} = fcmp {cc} double {x}, {y}\n  {r} = zext i1 %fc_{id} to i8"
                );
            }
            IrOp::BoolNot(a) => {
                let x = get(*a, IrType::Bool);
                let _ = writeln!(self.body, "  {r} = xor i8 {x}, 1");
            }

            // --- Dynamic Ops ---
            IrOp::DynBinOp(kind, a, b) => {
                let code = encode_binop(*kind);
                let (x, y) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_dyn_binop(i8 {code}, i64 {x}, i64 {y})"
                );
            }
            IrOp::DynInplaceBinOp(kind, a, b) => {
                let code = encode_binop(*kind);
                let (x, y) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_dyn_inplace_binop(i8 {code}, i64 {x}, i64 {y})"
                );
            }
            IrOp::DynUnaryOp(kind, a) => {
                let code = encode_unaryop(*kind);
                let x = get(*a, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_dyn_unaryop(i8 {code}, i64 {x})"
                );
            }
            IrOp::DynCmp(kind, a, b) => {
                let code = encode_cmp(*kind);
                let (x, y) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_dyn_cmp(i8 {code}, i64 {x}, i64 {y})"
                );
            }
            IrOp::DynTruthy(a) => {
                let x = get(*a, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i8 @pyc_rt_dyn_truthy(i64 {x})");
            }

            // --- Locals, Globals, Imports, Cells ---
            IrOp::LoadLocal(loc) => {
                let lty = llvm_ty(ir_fn.locals[loc.index()].ty);
                let _ = writeln!(self.body, "  {r} = load {lty}, ptr %loc_{}, align 8", loc.0);
            }
            IrOp::StoreLocal(loc, v) => {
                let l_ir_ty = ir_fn.locals[loc.index()].ty;
                let lty = llvm_ty(l_ir_ty);
                let val = get(*v, l_ir_ty);
                if l_ir_ty == IrType::Dyn {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %old_{id} = load i64, ptr %loc_{}, align 8\n\
                         \x20 %rc_om_{id} = and i64 %old_{id}, -281474976710656\n\
                         \x20 %rc_oo_{id} = icmp eq i64 %rc_om_{id}, -1407374883553280\n\
                         \x20 %rc_nm_{id} = and i64 {val}, -281474976710656\n\
                         \x20 %rc_no_{id} = icmp eq i64 %rc_nm_{id}, -1407374883553280\n\
                         \x20 %rc_need_{id} = or i1 %rc_oo_{id}, %rc_no_{id}\n\
                         \x20 br i1 %rc_need_{id}, label %rc_slow_{id}, label %rc_done_{id}\n\
                         rc_slow_{id}:\n\
                         \x20 call void @pyc_rt_store_local_rc(i64 %old_{id}, i64 {val})\n\
                         \x20 br label %rc_done_{id}\n\
                         rc_done_{id}:",
                        loc.0
                    );
                }
                let _ = writeln!(
                    self.body,
                    "  store {lty} {val}, ptr %loc_{}, align 8\n  {r} = add i64 0, {none_bits}",
                    loc.0
                );
            }
            IrOp::LoadGlobal(name) => {
                let (p, l) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_load_global(ptr {p}, i64 {l})"
                );
            }
            IrOp::StoreGlobal(name, v) => {
                let (p, l) = self.intern_bytes(name.as_bytes());
                let val = get(*v, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_store_global(ptr {p}, i64 {l}, i64 {val})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::DelGlobal(name) => {
                let (p, l) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_del_global(ptr {p}, i64 {l})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::ImportModule(name) => {
                let (p, l) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_import_module(ptr {p}, i64 {l})"
                );
            }
            IrOp::ImportFromAttr(mv, attr) => {
                let m = get(*mv, IrType::Dyn);
                let (p, l) = self.intern_bytes(attr.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_import_from_attr(i64 {m}, ptr {p}, i64 {l})"
                );
            }
            IrOp::ImportStar(mv) => {
                let m = get(*mv, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_import_star(i64 {m})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::MakeCell(v) => {
                let val = get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_make_cell(i64 {val})");
            }
            IrOp::LoadCell(c) => {
                let cell = get(*c, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_load_cell(i64 {cell})");
            }
            IrOp::StoreCell(c, v) => {
                let (cell, val) = (get(*c, IrType::Dyn), get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_store_cell(i64 {cell}, i64 {val})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::LoadClosureEnv(idx) => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_load_env(i32 {idx})");
            }
            IrOp::MakeFunc {
                func,
                name,
                captures,
                defaults,
                kw_defaults,
                param_names,
                kwonly_count,
                has_vararg,
                has_kwarg,
            } => {
                let id = next_tmp(tmp);
                let global_fid = func.0.saturating_add(func_id_offset);
                let (np, nl) = self.intern_bytes(name.as_bytes());

                let cap_vals: Vec<String> = captures.iter().map(|&v| get(v, IrType::Dyn)).collect();
                let caps_list = self.emit_make_list_tmp(&cap_vals, tmp);

                let def_vals: Vec<String> = defaults.iter().map(|&v| get(v, IrType::Dyn)).collect();
                let defs_list = self.emit_make_list_tmp(&def_vals, tmp);

                let _ = writeln!(self.body, "  %mf_kw_{id} = call i64 @pyc_rt_make_dict()");
                for (kname, kv) in kw_defaults {
                    let kid = next_tmp(tmp);
                    let (kp, kl) = self.intern_bytes(kname.as_bytes());
                    let vv = get(*kv, IrType::Dyn);
                    let _ = writeln!(
                        self.body,
                        "  %mf_ks_{kid} = call i64 @pyc_rt_const_str(ptr {kp}, i64 {kl})\n\
                         \x20 call void @pyc_rt_dict_set(i64 %mf_kw_{id}, i64 %mf_ks_{kid}, i64 {vv})"
                    );
                }

                let mut pn_vals = Vec::with_capacity(param_names.len());
                for pn in param_names {
                    let pid = next_tmp(tmp);
                    let (pp, pl) = self.intern_bytes(pn.as_bytes());
                    let _ = writeln!(
                        self.body,
                        "  %mf_ps_{pid} = call i64 @pyc_rt_const_str(ptr {pp}, i64 {pl})"
                    );
                    pn_vals.push(format!("%mf_ps_{pid}"));
                }
                let pnames_list = self.emit_make_list_tmp(&pn_vals, tmp);
                let flags = u32::from(*has_vararg) | (u32::from(*has_kwarg) << 1);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_func(i32 {global_fid}, ptr {np}, i64 {nl}, i64 {caps_list}, i64 {defs_list}, i64 %mf_kw_{id}, i64 {pnames_list}, i32 {kwonly_count}, i32 {flags})"
                );
            }

            // --- Calls ---
            IrOp::CallDirect { func, args } => {
                self.emit_call_direct(
                    &r, *func, args, inst.ty, None, ir_fn, ir_module, need_deopt, val_tys, tmp,
                );
            }
            IrOp::CallDyn {
                callee,
                args,
                kw_names,
                kw_vals,
            } => {
                let c = get(*callee, IrType::Dyn);
                let avals: Vec<String> = args.iter().map(|&a| get(a, IrType::Dyn)).collect();
                if kw_names.is_empty() {
                    let (ptr, len) = self.emit_pack_u64(&avals, tmp);
                    let _ = writeln!(
                        self.body,
                        "  {r} = call i64 @pyc_rt_call_dyn(i64 {c}, ptr {ptr}, i32 {len})"
                    );
                } else {
                    let id = next_tmp(tmp);
                    let args_list = self.emit_make_list_tmp(&avals, tmp);
                    let _ = writeln!(self.body, "  %cd_kw_{id} = call i64 @pyc_rt_make_dict()");
                    for (kn, &kv) in kw_names.iter().zip(kw_vals.iter()) {
                        let kid = next_tmp(tmp);
                        let (kp, kl) = self.intern_bytes(kn.as_bytes());
                        let vv = get(kv, IrType::Dyn);
                        let _ = writeln!(
                            self.body,
                            "  %cd_ks_{kid} = call i64 @pyc_rt_const_str(ptr {kp}, i64 {kl})\n\
                             \x20 call void @pyc_rt_dict_set(i64 %cd_kw_{id}, i64 %cd_ks_{kid}, i64 {vv})"
                        );
                    }
                    let _ = writeln!(
                        self.body,
                        "  {r} = call i64 @pyc_rt_call_dyn_ex(i64 {c}, i64 {args_list}, i64 %cd_kw_{id})"
                    );
                }
            }
            IrOp::CallDynEx {
                callee,
                args_list,
                kwargs_dict,
            } => {
                let (c, a, k) = (
                    get(*callee, IrType::Dyn),
                    get(*args_list, IrType::Dyn),
                    get(*kwargs_dict, IrType::Dyn),
                );
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_call_dyn_ex(i64 {c}, i64 {a}, i64 {k})"
                );
            }

            // --- Containers & Slicing ---
            IrOp::MakeList(vs) => {
                let vals: Vec<String> = vs.iter().map(|&v| get(v, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_list(ptr {ptr}, i32 {len})"
                );
            }
            IrOp::MakeTuple(vs) => {
                let vals: Vec<String> = vs.iter().map(|&v| get(v, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_tuple(ptr {ptr}, i32 {len})"
                );
            }
            IrOp::MakeSet(vs) => {
                let vals: Vec<String> = vs.iter().map(|&v| get(v, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_set(ptr {ptr}, i32 {len})"
                );
            }
            IrOp::MakeDict(pairs) => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_make_dict()");
                for &(k, v) in pairs {
                    let (kv, vv) = (get(k, IrType::Dyn), get(v, IrType::Dyn));
                    let _ = writeln!(
                        self.body,
                        "  call void @pyc_rt_dict_set(i64 {r}, i64 {kv}, i64 {vv})"
                    );
                }
            }
            IrOp::ListAppend(l, v) => {
                let (a, b) = (get(*l, IrType::Dyn), get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_list_append(i64 {a}, i64 {b})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::ListExtend(l, v) => {
                let (a, b) = (get(*l, IrType::Dyn), get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_list_extend(i64 {a}, i64 {b})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::SetAdd(s, v) => {
                let (a, b) = (get(*s, IrType::Dyn), get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_set_add(i64 {a}, i64 {b})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::SetUpdate(s, v) => {
                let (a, b) = (get(*s, IrType::Dyn), get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_set_update(i64 {a}, i64 {b})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::DictSet(d, k, v) => {
                let (a, b, c) = (
                    get(*d, IrType::Dyn),
                    get(*k, IrType::Dyn),
                    get(*v, IrType::Dyn),
                );
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_dict_set(i64 {a}, i64 {b}, i64 {c})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::DictUpdate(d, v) => {
                let (a, b) = (get(*d, IrType::Dyn), get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_dict_update(i64 {a}, i64 {b})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::GetItem(a, i) => {
                let (x, y) = (get(*a, IrType::Dyn), get(*i, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_getitem(i64 {x}, i64 {y})"
                );
            }
            IrOp::SetItem(a, i, v) => {
                let (x, y, z) = (
                    get(*a, IrType::Dyn),
                    get(*i, IrType::Dyn),
                    get(*v, IrType::Dyn),
                );
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_setitem(i64 {x}, i64 {y}, i64 {z})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::DelItem(a, i) => {
                let (x, y) = (get(*a, IrType::Dyn), get(*i, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_delitem(i64 {x}, i64 {y})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::MakeSlice(a, b, c) => {
                let (x, y, z) = (
                    get(*a, IrType::Dyn),
                    get(*b, IrType::Dyn),
                    get(*c, IrType::Dyn),
                );
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_slice(i64 {x}, i64 {y}, i64 {z})"
                );
            }
            IrOp::SeqLen(v) => {
                let x = get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_seq_len(i64 {x})");
            }
            IrOp::UnpackGet(v, idx) => {
                let x = get(*v, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_unpack_get(i64 {x}, i64 {idx})"
                );
            }
            IrOp::UnpackSlice(v, lo, hi) => {
                let x = get(*v, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_unpack_slice(i64 {x}, i64 {lo}, i64 {hi})"
                );
            }
            IrOp::IsSequence(v) => {
                let x = get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i8 @pyc_rt_is_sequence(i64 {x})");
            }
            IrOp::IsMapping(v) => {
                let x = get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i8 @pyc_rt_is_mapping(i64 {x})");
            }
            IrOp::GetIter(v) => {
                let x = get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_get_iter(i64 {x})");
            }
            IrOp::IterNext(v) => {
                let x = get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_iter_next(i64 {x})");
            }
            IrOp::ListIterNext(lst, idx) => {
                let l = get(*lst, IrType::Dyn);
                let i = get(*idx, IrType::Int64);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_list_iter_next(i64 {l}, i64 {i})"
                );
            }
            IrOp::IsStopIter(v) => {
                let x = get(*v, IrType::Dyn);
                let id = next_tmp(tmp);
                let stop_bits = PyVal::STOP_ITER.to_bits() as i64;
                let _ = writeln!(
                    self.body,
                    "  %si_{id} = icmp eq i64 {x}, {stop_bits}\n\
                     \x20 {r} = zext i1 %si_{id} to i8"
                );
            }

            // --- Classes & Attributes ---
            IrOp::PrepareClass {
                name,
                bases,
                keywords,
            } => {
                let id = next_tmp(tmp);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let bvals: Vec<String> = bases.iter().map(|&v| get(v, IrType::Dyn)).collect();
                let bases_list = self.emit_make_list_tmp(&bvals, tmp);
                let _ = writeln!(self.body, "  %pc_kw_{id} = call i64 @pyc_rt_make_dict()");
                for (kn, kv) in keywords {
                    let kid = next_tmp(tmp);
                    let (kp, kl) = self.intern_bytes(kn.as_bytes());
                    let vv = get(*kv, IrType::Dyn);
                    let _ = writeln!(
                        self.body,
                        "  %pc_ks_{kid} = call i64 @pyc_rt_const_str(ptr {kp}, i64 {kl})\n\
                         \x20 call void @pyc_rt_dict_set(i64 %pc_kw_{id}, i64 %pc_ks_{kid}, i64 {vv})"
                    );
                }
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_prepare_class(ptr {np}, i64 {nl}, i64 {bases_list}, i64 %pc_kw_{id})"
                );
            }
            IrOp::MakeClass {
                name,
                bases,
                dict,
                keywords,
            } => {
                let id = next_tmp(tmp);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let bvals: Vec<String> = bases.iter().map(|&v| get(v, IrType::Dyn)).collect();
                let bases_list = self.emit_make_list_tmp(&bvals, tmp);
                let dv = get(*dict, IrType::Dyn);
                let _ = writeln!(self.body, "  %mc_kw_{id} = call i64 @pyc_rt_make_dict()");
                for (kn, kv) in keywords {
                    let kid = next_tmp(tmp);
                    let (kp, kl) = self.intern_bytes(kn.as_bytes());
                    let vv = get(*kv, IrType::Dyn);
                    let _ = writeln!(
                        self.body,
                        "  %mc_ks_{kid} = call i64 @pyc_rt_const_str(ptr {kp}, i64 {kl})\n\
                         \x20 call void @pyc_rt_dict_set(i64 %mc_kw_{id}, i64 %mc_ks_{kid}, i64 {vv})"
                    );
                }
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_class(ptr {np}, i64 {nl}, i64 {bases_list}, i64 {dv}, i64 %mc_kw_{id})"
                );
            }
            IrOp::GetAttr(obj, name) => {
                let slot = NEXT_LLVM_IC_SLOT.fetch_add(1, Ordering::Relaxed);
                let o = get(*obj, IrType::Dyn);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_getattr_ic(i64 {o}, ptr {np}, i64 {nl}, i32 {slot})"
                );
            }
            IrOp::SetAttr(obj, name, val) => {
                let slot = NEXT_LLVM_SET_IC_SLOT.fetch_add(1, Ordering::Relaxed);
                let (o, v) = (get(*obj, IrType::Dyn), get(*val, IrType::Dyn));
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_setattr_ic(i64 {o}, ptr {np}, i64 {nl}, i64 {v}, i32 {slot})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::DelAttr(obj, name) => {
                let o = get(*obj, IrType::Dyn);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_delattr(i64 {o}, ptr {np}, i64 {nl})\n  {r} = add i64 0, {none_bits}"
                );
            }

            // --- Formatting & Exceptions ---
            IrOp::FormatValue {
                value,
                conversion,
                spec,
            } => {
                let (v, sp) = (get(*value, IrType::Dyn), get(*spec, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_format_value(i64 {v}, i8 {conversion}, i64 {sp})"
                );
            }
            IrOp::StrConcat(parts) => {
                let vals: Vec<String> = parts.iter().map(|&v| get(v, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_str_concat(ptr {ptr}, i32 {len})"
                );
            }
            IrOp::CheckExc => {
                let _ = writeln!(self.body, "  {r} = call i8 @pyc_rt_check_exc()");
            }
            IrOp::GetExc => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_get_exc()");
            }
            IrOp::ClearExc => {
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_clear_exc()\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::Raise(opt) => {
                let (flag, val) = match opt {
                    Some(v) => (1i8, get(*v, IrType::Dyn)),
                    None => (0i8, none_bits.to_string()),
                };
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_raise(i8 {flag}, i64 {val})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::RaiseFrom(exc, cause) => {
                let (e, c) = (get(*exc, IrType::Dyn), get(*cause, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_raise_from(i64 {e}, i64 {c})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::PushHandledExc(exc) => {
                let e = get(*exc, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_push_handled_exc(i64 {e})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::PopHandledExc => {
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_pop_handled_exc()\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::FrameSetLocal(name, val) => {
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let vty = val_tys.get(val).copied().unwrap_or(IrType::Dyn);
                let raw = get(*val, vty);
                let boxed = match vty {
                    IrType::Dyn => raw,
                    IrType::Int64 => {
                        let id = next_tmp(tmp);
                        let _ = writeln!(
                            self.body,
                            "  %fsl_{id} = call i64 @pyc_rt_box_int(i64 {raw})"
                        );
                        format!("%fsl_{id}")
                    }
                    IrType::Float64 => {
                        let id = next_tmp(tmp);
                        let _ = writeln!(
                            self.body,
                            "  %fsl_{id} = call i64 @pyc_rt_box_float(double {raw})"
                        );
                        format!("%fsl_{id}")
                    }
                    IrType::Bool => {
                        let id = next_tmp(tmp);
                        let _ = writeln!(
                            self.body,
                            "  %fsl_{id} = call i64 @pyc_rt_box_bool(i8 {raw})"
                        );
                        format!("%fsl_{id}")
                    }
                };
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_frame_set_local(ptr {np}, i64 {nl}, i64 {boxed})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::ExcMatches(a, b) => {
                let (x, y) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i8 @pyc_rt_exc_matches(i64 {x}, i64 {y})"
                );
            }
            IrOp::ExcGroupSplit(a, b) => {
                let (x, y) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_exc_group_split(i64 {x}, i64 {y})"
                );
            }
            IrOp::AssertFail(opt) => {
                let (flag, val) = match opt {
                    Some(v) => (1i8, get(*v, IrType::Dyn)),
                    None => (0i8, none_bits.to_string()),
                };
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_assert_fail(i8 {flag}, i64 {val})\n  {r} = add i64 0, {none_bits}"
                );
            }

            // --- Generators & Coroutines ---
            IrOp::MakeGenerator {
                resume_func,
                kind,
                name,
                num_slots,
                init_args,
            } => {
                let global_fid = resume_func.0.saturating_add(func_id_offset);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let vals: Vec<String> = init_args.iter().map(|&a| get(a, IrType::Dyn)).collect();
                let (ap, al) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_generator(i32 {global_fid}, i8 {kind}, ptr {np}, i64 {nl}, i32 {num_slots}, ptr {ap}, i32 {al})"
                );
            }
            IrOp::GenGetState(g) => {
                let gv = get(*g, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_gen_get_state(i64 {gv})"
                );
            }
            IrOp::GenSetState(g, st) => {
                let gv = get(*g, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_gen_set_state(i64 {gv}, i64 {st})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::GenLoadSlot(g, idx) => {
                let gv = get(*g, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_gen_load_slot(i64 {gv}, i32 {idx})"
                );
            }
            IrOp::GenStoreSlot(g, idx, v) => {
                let (gv, vv) = (get(*g, IrType::Dyn), get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_gen_store_slot(i64 {gv}, i32 {idx}, i64 {vv})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::GenFinish(g, v) => {
                let (gv, vv) = (get(*g, IrType::Dyn), get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_gen_finish(i64 {gv}, i64 {vv})"
                );
            }
            IrOp::SubIterSend(a, b) => {
                let (x, y) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_subiter_send(i64 {x}, i64 {y})"
                );
            }
            IrOp::LastStopValue => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_last_stop_value()");
            }
            IrOp::GetAwaitable(v) => {
                let x = get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_get_awaitable(i64 {x})");
            }
            IrOp::GenSuspend { .. } => {
                let _ = writeln!(self.body, "  {r} = add i64 0, {none_bits}");
            }

            // --- Phase 12 Checked i64, Sum, Epochs ---
            IrOp::CheckedIntAdd(a, b) | IrOp::CheckedIntSub(a, b) | IrOp::CheckedIntMul(a, b) => {
                let (x, y) = (get(*a, IrType::Int64), get(*b, IrType::Int64));
                let (intr, big_fn) = match inst.op {
                    IrOp::CheckedIntAdd(_, _) => ("sadd", "pyc_rt_i64_add_bigint"),
                    IrOp::CheckedIntSub(_, _) => ("ssub", "pyc_rt_i64_sub_bigint"),
                    _ => ("smul", "pyc_rt_i64_mul_bigint"),
                };
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ci_t_{id} = call {{ i64, i1 }} @llvm.{intr}.with.overflow.i64(i64 {x}, i64 {y})\n\
                     \x20 %ci_v_{id} = extractvalue {{ i64, i1 }} %ci_t_{id}, 0\n\
                     \x20 %ci_o_{id} = extractvalue {{ i64, i1 }} %ci_t_{id}, 1\n\
                     \x20 br i1 %ci_o_{id}, label %ci_ovf_{id}, label %ci_ok_{id}\n\
                     ci_ok_{id}:\n\
                     \x20 %ci_shl_{id} = shl i64 %ci_v_{id}, 16\n\
                     \x20 %ci_sext_{id} = ashr i64 %ci_shl_{id}, 16\n\
                     \x20 %ci_fit_{id} = icmp eq i64 %ci_sext_{id}, %ci_v_{id}\n\
                     \x20 br i1 %ci_fit_{id}, label %ci_inl_{id}, label %ci_box_{id}\n\
                     ci_inl_{id}:\n\
                     \x20 %ci_pay_{id} = and i64 %ci_v_{id}, 281474976710655\n\
                     \x20 %ci_iv_{id} = or i64 %ci_pay_{id}, -1688849860263936\n\
                     \x20 br label %ci_done_{id}\n\
                     ci_box_{id}:\n\
                     \x20 %ci_bv_{id} = call i64 @pyc_rt_box_int(i64 %ci_v_{id})\n\
                     \x20 br label %ci_done_{id}\n\
                     ci_ovf_{id}:\n\
                     \x20 %ci_bg_{id} = call i64 @{big_fn}(i64 {x}, i64 {y})\n\
                     \x20 br label %ci_done_{id}\n\
                     ci_done_{id}:\n\
                     \x20 {r} = phi i64 [ %ci_iv_{id}, %ci_inl_{id} ], [ %ci_bv_{id}, %ci_box_{id} ], [ %ci_bg_{id}, %ci_ovf_{id} ]"
                );
            }
            IrOp::SumInit => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_sum_init()");
            }
            IrOp::SumAddI64(acc, val) => {
                let (a, v) = (get(*acc, IrType::Int64), get(*val, IrType::Int64));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_sum_add_i64(i64 {a}, i64 {v})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::SumAddDyn(acc, val) => {
                let (a, v) = (get(*acc, IrType::Int64), get(*val, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_sum_add_dyn(i64 {a}, i64 {v})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::SumFinish(acc) => {
                let a = get(*acc, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_sum_finish(i64 {a})");
            }
            IrOp::CheckGlobalEpoch => {
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ge_{id} = call i64 @pyc_rt_global_fn_epoch()\n\
                     \x20 %ge_c_{id} = icmp eq i64 %ge_{id}, 0\n\
                     \x20 {r} = zext i1 %ge_c_{id} to i8"
                );
            }
            IrOp::CheckTypeEpoch => {
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %te_{id} = call i64 @pyc_rt_type_epoch()\n\
                     \x20 %te_c_{id} = icmp eq i64 %te_{id}, 0\n\
                     \x20 {r} = zext i1 %te_c_{id} to i8"
                );
            }

            // --- Phase 14 & 30 Direct Pinned Buffer Ops (LLVM -O3 SIMD auto-vectorized!) ---
            IrOp::PinBuffer {
                container,
                kind,
                writable,
                len_local,
            } => {
                let c = get(*container, IrType::Dyn);
                let w = i8::from(*writable);
                let id = next_tmp(tmp);
                let pin_id = inst.result.0;
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_pin_buffer(i64 {c}, i8 {kind}, i8 {w}, ptr %pin_len_tmp)\n\
                     \x20 %pin_p_{pin_id} = inttoptr i64 {r} to ptr\n\
                     \x20 %pl_{id} = load i64, ptr %pin_len_tmp, align 8\n\
                     \x20 store i64 %pl_{id}, ptr %loc_{}, align 8",
                    len_local.0
                );
            }
            IrOp::BufLoadBool(ptr, idx) => {
                let (p, i) = (get(*ptr, IrType::Int64), get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %blp_{id} = inttoptr i64 {p} to ptr");
                    format!("%blp_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %blg_{id} = getelementptr inbounds i8, ptr {base_ptr}, i64 {i}\n\
                     \x20 %blv_{id} = load i8, ptr %blg_{id}, align 1{alias_md}\n\
                     \x20 %blc_{id} = icmp ne i8 %blv_{id}, 0\n\
                     \x20 {r} = zext i1 %blc_{id} to i8"
                );
            }
            IrOp::BufLoadI64(ptr, idx) => {
                let (p, i) = (get(*ptr, IrType::Int64), get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bip_{id} = inttoptr i64 {p} to ptr");
                    format!("%bip_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %big_{id} = getelementptr inbounds i64, ptr {base_ptr}, i64 {i}\n\
                     \x20 {r} = load i64, ptr %big_{id}, align 8{alias_md}"
                );
            }
            IrOp::BufLoadF64(ptr, idx) => {
                let (p, i) = (get(*ptr, IrType::Int64), get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bfp_{id} = inttoptr i64 {p} to ptr");
                    format!("%bfp_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bfg_{id} = getelementptr inbounds double, ptr {base_ptr}, i64 {i}\n\
                     \x20 {r} = load double, ptr %bfg_{id}, align 8{alias_md}"
                );
            }
            IrOp::BufLoadU8(ptr, idx) => {
                let (p, i) = (get(*ptr, IrType::Int64), get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bup_{id} = inttoptr i64 {p} to ptr");
                    format!("%bup_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bug_{id} = getelementptr inbounds i8, ptr {base_ptr}, i64 {i}\n\
                     \x20 %buv_{id} = load i8, ptr %bug_{id}, align 1{alias_md}\n\
                     \x20 {r} = zext i8 %buv_{id} to i64"
                );
            }
            IrOp::BufLoadI32(ptr, idx) => {
                let (p, i) = (get(*ptr, IrType::Int64), get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bi32p_{id} = inttoptr i64 {p} to ptr");
                    format!("%bi32p_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bi32g_{id} = getelementptr inbounds i32, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bi32v_{id} = load i32, ptr %bi32g_{id}, align 4{alias_md}\n\
                     \x20 {r} = sext i32 %bi32v_{id} to i64"
                );
            }
            IrOp::BufLoadF32(ptr, idx) => {
                let (p, i) = (get(*ptr, IrType::Int64), get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bf32p_{id} = inttoptr i64 {p} to ptr");
                    format!("%bf32p_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bf32g_{id} = getelementptr inbounds float, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bf32v_{id} = load float, ptr %bf32g_{id}, align 4{alias_md}\n\
                     \x20 {r} = fpext float %bf32v_{id} to double"
                );
            }
            IrOp::BufStoreBool(ptr, idx, val) => {
                let (p, i, v) = (
                    get(*ptr, IrType::Int64),
                    get(*idx, IrType::Int64),
                    get(*val, IrType::Bool),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsp_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsp_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsg_{id} = getelementptr inbounds i8, ptr {base_ptr}, i64 {i}\n\
                     \x20 store i8 {v}, ptr %bsg_{id}, align 1{alias_md}\n\
                     \x20 {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::BufStoreI64(ptr, idx, val) => {
                let (p, i, v) = (
                    get(*ptr, IrType::Int64),
                    get(*idx, IrType::Int64),
                    get(*val, IrType::Int64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsip_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsip_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsig_{id} = getelementptr inbounds i64, ptr {base_ptr}, i64 {i}\n\
                     \x20 store i64 {v}, ptr %bsig_{id}, align 8{alias_md}\n\
                     \x20 {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::BufStoreF64(ptr, idx, val) => {
                let (p, i, v) = (
                    get(*ptr, IrType::Int64),
                    get(*idx, IrType::Int64),
                    get(*val, IrType::Float64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsfp_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsfp_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsfg_{id} = getelementptr inbounds double, ptr {base_ptr}, i64 {i}\n\
                     \x20 store double {v}, ptr %bsfg_{id}, align 8{alias_md}\n\
                     \x20 {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::BufStoreU8(ptr, idx, val) => {
                let (p, i, v) = (
                    get(*ptr, IrType::Int64),
                    get(*idx, IrType::Int64),
                    get(*val, IrType::Int64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsup_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsup_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsug_{id} = getelementptr inbounds i8, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bsub_{id} = trunc i64 {v} to i8\n\
                     \x20 store i8 %bsub_{id}, ptr %bsug_{id}, align 1{alias_md}\n\
                     \x20 {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::BufStoreI32(ptr, idx, val) => {
                let (p, i, v) = (
                    get(*ptr, IrType::Int64),
                    get(*idx, IrType::Int64),
                    get(*val, IrType::Int64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsi32p_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsi32p_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsi32g_{id} = getelementptr inbounds i32, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bsi32v_{id} = trunc i64 {v} to i32\n\
                     \x20 store i32 %bsi32v_{id}, ptr %bsi32g_{id}, align 4{alias_md}\n\
                     \x20 {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::BufStoreF32(ptr, idx, val) => {
                let (p, i, v) = (
                    get(*ptr, IrType::Int64),
                    get(*idx, IrType::Int64),
                    get(*val, IrType::Float64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsf32p_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsf32p_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsf32g_{id} = getelementptr inbounds float, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bsf32v_{id} = fptrunc double {v} to float\n\
                     \x20 store float %bsf32v_{id}, ptr %bsf32g_{id}, align 4{alias_md}\n\
                     \x20 {r} = add i64 0, {none_bits}"
                );
            }

            // --- Phase 14/15 Inline Tag Guards & PGO Probes ---
            IrOp::IsInt(v) => {
                let x = get(*v, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ii_m_{id} = and i64 {x}, -281474976710656\n\
                     \x20 %ii_c_{id} = icmp eq i64 %ii_m_{id}, -1688849860263936\n\
                     \x20 {r} = zext i1 %ii_c_{id} to i8"
                );
            }
            IrOp::IsFloat(v) => {
                let x = get(*v, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %if_m_{id} = and i64 {x}, -2251799813685248\n\
                     \x20 %if_c_{id} = icmp ne i64 %if_m_{id}, -2251799813685248\n\
                     \x20 {r} = zext i1 %if_c_{id} to i8"
                );
            }
            IrOp::IsBool(v) => {
                let x = get(*v, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ib_m_{id} = and i64 {x}, -281474976710656\n\
                     \x20 %ib_c_{id} = icmp eq i64 %ib_m_{id}, -1970324836974592\n\
                     \x20 {r} = zext i1 %ib_c_{id} to i8"
                );
            }
            IrOp::ValEqBits(a, b) => {
                let (x, y) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ve_{id} = icmp eq i64 {x}, {y}\n  {r} = zext i1 %ve_{id} to i8"
                );
            }
            IrOp::PgoInit(path) => {
                let (p, l) = self.intern_bytes(path.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_pgo_init(ptr {p}, i64 {l})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::PgoRecordParam {
                fn_name,
                param_idx,
                val,
            } => {
                let (p, l) = self.intern_bytes(fn_name.as_bytes());
                let v = get(*val, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_pgo_record_param(ptr {p}, i64 {l}, i32 {param_idx}, i64 {v})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::PgoRecordBranch {
                fn_name,
                site_id,
                taken,
            } => {
                let (p, l) = self.intern_bytes(fn_name.as_bytes());
                let t = get(*taken, IrType::Bool);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_pgo_record_branch(ptr {p}, i64 {l}, i32 {site_id}, i8 {t})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::PgoRecordCall {
                fn_name,
                site_id,
                callee,
            } => {
                let (p, l) = self.intern_bytes(fn_name.as_bytes());
                let c = get(*callee, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_pgo_record_call(ptr {p}, i64 {l}, i32 {site_id}, i64 {c})\n  {r} = add i64 0, {none_bits}"
                );
            }
            IrOp::CallNative {
                lib,
                sym,
                params,
                ret,
                args,
            } => {
                let id = next_tmp(tmp);
                let nty = |t: NativeTy| -> &'static str {
                    match t {
                        NativeTy::Bool | NativeTy::I8 | NativeTy::U8 => "i8",
                        NativeTy::I16 | NativeTy::U16 => "i16",
                        NativeTy::I32 | NativeTy::U32 => "i32",
                        NativeTy::F32 => "float",
                        NativeTy::F64 => "double",
                        _ => "i64",
                    }
                };
                let mut need_exc_check = false;
                let mut typed_args: Vec<String> = Vec::with_capacity(args.len());
                for (i, &a) in args.iter().enumerate() {
                    let pty = params.get(i).copied().unwrap_or(NativeTy::I64);
                    let aty = val_tys.get(&a).copied().unwrap_or(IrType::Dyn);
                    let raw = get(a, aty);
                    // Emit boxed (`Dyn`) form lazily ONLY when a checked conversion helper needs it.
                    let emit_boxed = |body: &mut String| -> String {
                        match aty {
                            IrType::Dyn => raw.clone(),
                            IrType::Int64 => {
                                let _ = writeln!(
                                    body,
                                    "  %nb_{id}_{i} = call i64 @pyc_rt_box_int(i64 {raw})"
                                );
                                format!("%nb_{id}_{i}")
                            }
                            IrType::Float64 => {
                                let _ = writeln!(
                                    body,
                                    "  %nb_{id}_{i} = call i64 @pyc_rt_box_float(double {raw})"
                                );
                                format!("%nb_{id}_{i}")
                            }
                            _ => {
                                let _ = writeln!(
                                    body,
                                    "  %nb_{id}_{i} = call i64 @pyc_rt_box_bool(i8 {raw})"
                                );
                                format!("%nb_{id}_{i}")
                            }
                        }
                    };
                    if pty.is_int_class() {
                        let wide = match aty {
                            IrType::Int64 => raw.clone(),
                            IrType::Bool => {
                                let _ =
                                    writeln!(self.body, "  %nw_{id}_{i} = zext i8 {raw} to i64");
                                format!("%nw_{id}_{i}")
                            }
                            _ => {
                                need_exc_check = true;
                                let boxed = emit_boxed(&mut self.body);
                                let _ = writeln!(
                                    self.body,
                                    "  %nw_{id}_{i} = call i64 @pyc_rt_native_arg_i64(i64 {boxed})"
                                );
                                format!("%nw_{id}_{i}")
                            }
                        };
                        match pty {
                            NativeTy::Bool => {
                                let _ = writeln!(
                                    self.body,
                                    "  %nc_{id}_{i} = icmp ne i64 {wide}, 0\n  %na_{id}_{i} = zext i1 %nc_{id}_{i} to i8"
                                );
                                typed_args.push(format!("i8 zeroext %na_{id}_{i}"));
                            }
                            NativeTy::I8 | NativeTy::U8 => {
                                let _ =
                                    writeln!(self.body, "  %na_{id}_{i} = trunc i64 {wide} to i8");
                                let attr = if pty == NativeTy::I8 {
                                    "signext"
                                } else {
                                    "zeroext"
                                };
                                typed_args.push(format!("i8 {attr} %na_{id}_{i}"));
                            }
                            NativeTy::I16 | NativeTy::U16 => {
                                let _ =
                                    writeln!(self.body, "  %na_{id}_{i} = trunc i64 {wide} to i16");
                                let attr = if pty == NativeTy::I16 {
                                    "signext"
                                } else {
                                    "zeroext"
                                };
                                typed_args.push(format!("i16 {attr} %na_{id}_{i}"));
                            }
                            NativeTy::I32 | NativeTy::U32 => {
                                let _ =
                                    writeln!(self.body, "  %na_{id}_{i} = trunc i64 {wide} to i32");
                                typed_args.push(format!("i32 %na_{id}_{i}"));
                            }
                            _ => typed_args.push(format!("i64 {wide}")),
                        }
                    } else if matches!(pty, NativeTy::F32 | NativeTy::F64) {
                        let wide = match aty {
                            IrType::Float64 => raw.clone(),
                            IrType::Int64 => {
                                let _ = writeln!(
                                    self.body,
                                    "  %nw_{id}_{i} = sitofp i64 {raw} to double"
                                );
                                format!("%nw_{id}_{i}")
                            }
                            _ => {
                                need_exc_check = true;
                                let boxed = emit_boxed(&mut self.body);
                                let _ = writeln!(
                                    self.body,
                                    "  %nw_{id}_{i} = call double @pyc_rt_native_arg_f64(i64 {boxed})"
                                );
                                format!("%nw_{id}_{i}")
                            }
                        };
                        if pty == NativeTy::F32 {
                            let _ = writeln!(
                                self.body,
                                "  %na_{id}_{i} = fptrunc double {wide} to float"
                            );
                            typed_args.push(format!("float %na_{id}_{i}"));
                        } else {
                            typed_args.push(format!("double {wide}"));
                        }
                    } else {
                        need_exc_check = true;
                        let boxed = emit_boxed(&mut self.body);
                        let _ = writeln!(
                            self.body,
                            "  %na_{id}_{i} = call i64 @pyc_rt_native_arg_ptr(i64 {boxed}, i32 {})",
                            pty.code()
                        );
                        typed_args.push(format!("i64 %na_{id}_{i}"));
                    }
                }

                let res_llty = match ret.result_ir_type() {
                    IrType::Float64 => "double",
                    IrType::Bool => "i8",
                    _ => "i64",
                };
                let zero_res = match res_llty {
                    "double" => "0.0".to_owned(),
                    "i8" => "0".to_owned(),
                    _ => none_bits.to_string(),
                };
                let slot = self.native_slot_sym(lib, sym);
                let (lp, ll) = self.intern_bytes(lib.as_bytes());
                let (sp, sl) = self.intern_bytes(sym.as_bytes());
                if need_exc_check {
                    let _ = writeln!(
                        self.body,
                        "  %nx_{id} = call i8 @pyc_rt_check_exc()\n  %nxc_{id} = icmp ne i8 %nx_{id}, 0\n  br i1 %nxc_{id}, label %nat_skip_{id}, label %nat_call_{id}\nnat_call_{id}:"
                    );
                } else {
                    let _ = writeln!(self.body, "  br label %nat_call_{id}\nnat_call_{id}:");
                }
                let _ = writeln!(
                    self.body,
                    "  %nfp0_{id} = load i64, ptr {slot}, align 8\n  %nfpz_{id} = icmp eq i64 %nfp0_{id}, 0\n  br i1 %nfpz_{id}, label %nat_resolve_{id}, label %nat_have_{id}\nnat_resolve_{id}:\n  %nfp1_{id} = call i64 @pyc_rt_native_resolve(ptr {lp}, i64 {ll}, ptr {sp}, i64 {sl})\n  store i64 %nfp1_{id}, ptr {slot}, align 8\n  %nfp1z_{id} = icmp eq i64 %nfp1_{id}, 0\n  br i1 %nfp1z_{id}, label %nat_skip_{id}, label %nat_have_{id}\nnat_have_{id}:\n  %nfp_{id} = load i64, ptr {slot}, align 8\n  %nfpp_{id} = inttoptr i64 %nfp_{id} to ptr"
                );
                let call_ret_ty = match ret {
                    NativeTy::Void => "void",
                    NativeTy::CStr | NativeTy::Ptr => "i64",
                    other => nty(*other),
                };
                let arg_list = typed_args.join(", ");
                let (nres, has_val) = if *ret == NativeTy::Void {
                    let _ = writeln!(self.body, "  call void %nfpp_{id}({arg_list})");
                    (none_bits.to_string(), false)
                } else {
                    let _ = writeln!(
                        self.body,
                        "  %nraw_{id} = call {call_ret_ty} %nfpp_{id}({arg_list})"
                    );
                    (format!("%nraw_{id}"), true)
                };
                let conv = if !has_val {
                    none_bits.to_string()
                } else {
                    match ret {
                        NativeTy::Bool => {
                            let _ = writeln!(
                                self.body,
                                "  %nrz_{id} = icmp ne i8 {nres}, 0\n  %nrv_{id} = zext i1 %nrz_{id} to i8"
                            );
                            format!("%nrv_{id}")
                        }
                        NativeTy::I8 | NativeTy::I16 | NativeTy::I32 => {
                            let _ = writeln!(
                                self.body,
                                "  %nrv_{id} = sext {call_ret_ty} {nres} to i64"
                            );
                            format!("%nrv_{id}")
                        }
                        NativeTy::U8 | NativeTy::U16 | NativeTy::U32 => {
                            let _ = writeln!(
                                self.body,
                                "  %nrv_{id} = zext {call_ret_ty} {nres} to i64"
                            );
                            format!("%nrv_{id}")
                        }
                        NativeTy::F32 => {
                            let _ =
                                writeln!(self.body, "  %nrv_{id} = fpext float {nres} to double");
                            format!("%nrv_{id}")
                        }
                        NativeTy::CStr => {
                            let _ = writeln!(
                                self.body,
                                "  %nrv_{id} = call i64 @pyc_rt_native_ret_cstr(i64 {nres})"
                            );
                            format!("%nrv_{id}")
                        }
                        _ => nres,
                    }
                };
                let _ = writeln!(
                    self.body,
                    "  br label %nat_merge_{id}\nnat_skip_{id}:\n  br label %nat_merge_{id}\nnat_merge_{id}:\n  {r} = phi {res_llty} [ {conv}, %nat_have_{id} ], [ {zero_res}, %nat_skip_{id} ]"
                );
            }
            IrOp::BufAllocF64(len) => {
                let n = get(*len, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_buf_alloc_f64(i64 {n})");
            }
            IrOp::BufAllocI64(len) => {
                let n = get(*len, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_buf_alloc_i64(i64 {n})");
            }
            IrOp::FusedDotF64(a, b) => {
                let (x, y) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_fused_dot_f64(i64 {x}, i64 {y})"
                );
            }
            IrOp::FusedBufEval {
                op_tag,
                a,
                b,
                c,
                s0,
                s1,
                s2,
                bias,
            } => {
                let (va, vb, vc) = (
                    get(*a, IrType::Dyn),
                    get(*b, IrType::Dyn),
                    get(*c, IrType::Dyn),
                );
                let id = next_tmp(tmp);
                let hs0 = format_f64_hex(*s0);
                let hs1 = format_f64_hex(*s1);
                let hs2 = format_f64_hex(*s2);
                let hbias = format_f64_hex(*bias);
                let stop_bits = PyVal::STOP_ITER.to_bits() as i64;
                let _ = writeln!(
                    self.body,
                    "  br label %fb_chk_{id}\n\
                     fb_chk_{id}:\n\
                     \x20 %fb_m_{id} = and i64 {va}, -281474976710656\n\
                     \x20 %fb_o_{id} = icmp eq i64 %fb_m_{id}, -1407374883553280\n\
                     \x20 br i1 %fb_o_{id}, label %fb_call_{id}, label %fb_done_{id}\n\
                     fb_call_{id}:\n\
                     \x20 %fb_v_{id} = call i64 @pyc_rt_fused_buf_eval(i8 {op_tag}, i64 {va}, i64 {vb}, i64 {vc}, double {hs0}, double {hs1}, double {hs2}, double {hbias})\n\
                     \x20 br label %fb_done_{id}\n\
                     fb_done_{id}:\n\
                     \x20 {r} = phi i64 [ {stop_bits}, %fb_chk_{id} ], [ %fb_v_{id}, %fb_call_{id} ]"
                );
            }
            IrOp::FusedBufReduce { op_tag, a, b } => {
                let (va, vb) = (get(*a, IrType::Dyn), get(*b, IrType::Dyn));
                let id = next_tmp(tmp);
                let stop_bits = PyVal::STOP_ITER.to_bits() as i64;
                let _ = writeln!(
                    self.body,
                    "  br label %fr_chk_{id}\n\
                     fr_chk_{id}:\n\
                     \x20 %fr_m_{id} = and i64 {va}, -281474976710656\n\
                     \x20 %fr_o_{id} = icmp eq i64 %fr_m_{id}, -1407374883553280\n\
                     \x20 br i1 %fr_o_{id}, label %fr_call_{id}, label %fr_done_{id}\n\
                     fr_call_{id}:\n\
                     \x20 %fr_v_{id} = call i64 @pyc_rt_fused_buf_reduce(i8 {op_tag}, i64 {va}, i64 {vb})\n\
                     \x20 br label %fr_done_{id}\n\
                     fr_done_{id}:\n\
                     \x20 {r} = phi i64 [ {stop_bits}, %fr_chk_{id} ], [ %fr_v_{id}, %fr_call_{id} ]"
                );
            }
            IrOp::FusedBufWhere {
                cmp_tag,
                a,
                b,
                x,
                y,
                thresh,
                limit,
            } => {
                let (va, vb, vx, vy, vlim) = (
                    get(*a, IrType::Dyn),
                    get(*b, IrType::Dyn),
                    get(*x, IrType::Dyn),
                    get(*y, IrType::Dyn),
                    get(*limit, IrType::Int64),
                );
                let id = next_tmp(tmp);
                let hth = format_f64_hex(*thresh);
                let stop_bits = PyVal::STOP_ITER.to_bits() as i64;
                let _ = writeln!(
                    self.body,
                    "  br label %fw_chk_{id}\n\
                     fw_chk_{id}:\n\
                     \x20 %fw_m_{id} = and i64 {va}, -281474976710656\n\
                     \x20 %fw_o_{id} = icmp eq i64 %fw_m_{id}, -1407374883553280\n\
                     \x20 br i1 %fw_o_{id}, label %fw_call_{id}, label %fw_done_{id}\n\
                     fw_call_{id}:\n\
                     \x20 %fw_v_{id} = call i64 @pyc_rt_fused_buf_where(i8 {cmp_tag}, i64 {va}, i64 {vb}, i64 {vx}, i64 {vy}, double {hth}, i64 {vlim})\n\
                     \x20 br label %fw_done_{id}\n\
                     fw_done_{id}:\n\
                     \x20 {r} = phi i64 [ {stop_bits}, %fw_chk_{id} ], [ %fw_v_{id}, %fw_call_{id} ]"
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_call_direct(
        &mut self,
        res_name: &str,
        target: FuncId,
        args: &[ValueId],
        result_ty: IrType,
        fused_box: Option<IrType>,
        cur_fn: &IrFunction,
        ir_module: &IrModule,
        caller_has_deopt: bool,
        val_tys: &FxHashMap<ValueId, IrType>,
        tmp: &mut u32,
    ) {
        let callee = &ir_module.functions[target.index()];
        let sym = self.fn_sym(target);
        let ret_ty = llvm_ty(callee.return_type);
        let out_ir_ty = if fused_box.is_some() {
            IrType::Dyn
        } else {
            result_ty
        };
        let out_llvm_ty = llvm_ty(out_ir_ty);
        let mut typed_args = Vec::with_capacity(args.len());
        for (i, &a) in args.iter().enumerate() {
            let pty = callee.param_types.get(i).copied().unwrap_or(IrType::Dyn);
            let av = fmt_val(a, pty, val_tys);
            typed_args.push(format!("{} {av}", llvm_ty(pty)));
        }

        // Phase 27: Pure self-recursive calls (`fib$i64` calling `fib$i64`) skip redundant
        // `pyc_rt_global_fn_epoch()` because pure functions cannot mutate globals!
        let is_pure_self_rec = target == cur_fn.id && cur_fn.is_pure;
        let needs_epoch_guard = callee.global_name.is_some() && !is_pure_self_rec;
        let callee_has_inner = Self::has_deopt_inner(callee, ir_module);
        let callee_can_deopt = !ir_module.fast_i64
            && callee.is_specialized
            && callee.is_pure
            && callee.deopt_fallback.is_some();

        let id = next_tmp(tmp);

        // Fast path: direct pure self-recursive call inside `$inner` — ZERO FFI calls!
        if callee_has_inner && is_pure_self_rec && caller_has_deopt && fused_box.is_none() {
            let _ = writeln!(
                self.body,
                "  %sr_{id} = call {{ {ret_ty}, i1 }} @{sym}_inner({})\n\
                 \x20 {res_name} = extractvalue {{ {ret_ty}, i1 }} %sr_{id}, 0\n\
                 \x20 %sr_ov_{id} = extractvalue {{ {ret_ty}, i1 }} %sr_{id}, 1\n\
                 \x20 br i1 %sr_ov_{id}, label %deopt_bb, label %sr_ok_{id}\n\
                 sr_ok_{id}:",
                typed_args.join(", ")
            );
            return;
        }

        if !needs_epoch_guard && !callee_can_deopt {
            if let Some(bty) = fused_box {
                let _ = writeln!(
                    self.body,
                    "  %cd_raw_{id} = call {ret_ty} @{sym}({})",
                    typed_args.join(", ")
                );
                let bv = self.emit_box_for_slow(bty, &format!("%cd_raw_{id}"), tmp);
                let _ = writeln!(self.body, "  {res_name} = add i64 {bv}, 0");
            } else {
                let _ = writeln!(
                    self.body,
                    "  {res_name} = call {ret_ty} @{sym}({})",
                    typed_args.join(", ")
                );
            }
            return;
        }

        let emit_fast_inner_or_call =
            |this: &mut Self, id: u32, tmp: &mut u32| -> (String, Option<String>) {
                let _ = tmp;
                if callee_has_inner {
                    let _ = writeln!(
                        this.body,
                        "  %cd_ir_{id} = call {{ {ret_ty}, i1 }} @{sym}_inner({})\n\
                         \x20 %cd_fv_{id} = extractvalue {{ {ret_ty}, i1 }} %cd_ir_{id}, 0\n\
                         \x20 %cd_ov_{id} = extractvalue {{ {ret_ty}, i1 }} %cd_ir_{id}, 1",
                        typed_args.join(", ")
                    );
                    (format!("%cd_fv_{id}"), Some(format!("%cd_ov_{id}")))
                } else {
                    let _ = writeln!(
                        this.body,
                        "  %cd_fv_{id} = call {ret_ty} @{sym}({})",
                        typed_args.join(", ")
                    );
                    (format!("%cd_fv_{id}"), None)
                }
            };

        if needs_epoch_guard && let Some(ref gname) = callee.global_name {
            let (gp, gl) = self.intern_bytes(gname.as_bytes());
            let _ = writeln!(
                self.body,
                "  %ep_{id} = call i64 @pyc_rt_global_fn_epoch()\n\
                 \x20 %ep_ok_{id} = icmp eq i64 %ep_{id}, 0\n\
                 \x20 br i1 %ep_ok_{id}, label %cd_fast_{id}, label %cd_slow_{id}\n\
                 cd_fast_{id}:"
            );
            let (fast_raw, ov_flag) = emit_fast_inner_or_call(self, id, tmp);
            if callee_can_deopt {
                let fast_pred = self.emit_deopt_check(
                    &fast_raw,
                    ov_flag.as_deref(),
                    &format!("%cd_f_ok_{id}"),
                    callee,
                    args,
                    result_ty,
                    fused_box,
                    caller_has_deopt,
                    val_tys,
                    tmp,
                );
                let _ = writeln!(self.body, "  br label %cd_done_{id}\ncd_slow_{id}:");
                let mut boxed = Vec::with_capacity(args.len());
                for (i, &a) in args.iter().enumerate() {
                    let pty = callee.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                    let av = fmt_val(a, pty, val_tys);
                    boxed.push(self.emit_box_for_slow(pty, &av, tmp));
                }
                let (ap, al) = self.emit_pack_u64(&boxed, tmp);
                let _ = writeln!(
                    self.body,
                    "  %cd_gfn_{id} = call i64 @pyc_rt_load_global(ptr {gp}, i64 {gl})\n\
                     \x20 %cd_sr_{id} = call i64 @pyc_rt_call_dyn(i64 %cd_gfn_{id}, ptr {ap}, i32 {al})"
                );
                let slow_val = if fused_box.is_some() {
                    format!("%cd_sr_{id}")
                } else {
                    self.emit_unbox_for_slow(result_ty, &format!("%cd_sr_{id}"), tmp)
                };
                let _ = writeln!(
                    self.body,
                    "  br label %cd_done_{id}\n\
                     cd_done_{id}:\n\
                     \x20 {res_name} = phi {out_llvm_ty} [ %cd_f_ok_{id}, %{fast_pred} ], [ {slow_val}, %cd_slow_{id} ]"
                );
            } else {
                let fast_adapted = if let Some(bty) = fused_box {
                    self.emit_box_for_slow(bty, &fast_raw, tmp)
                } else {
                    fast_raw
                };
                let _ = writeln!(self.body, "  br label %cd_done_{id}\ncd_slow_{id}:");
                let mut boxed = Vec::with_capacity(args.len());
                for (i, &a) in args.iter().enumerate() {
                    let pty = callee.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                    let av = fmt_val(a, pty, val_tys);
                    boxed.push(self.emit_box_for_slow(pty, &av, tmp));
                }
                let (ap, al) = self.emit_pack_u64(&boxed, tmp);
                let _ = writeln!(
                    self.body,
                    "  %cd_gfn_{id} = call i64 @pyc_rt_load_global(ptr {gp}, i64 {gl})\n\
                     \x20 %cd_sr_{id} = call i64 @pyc_rt_call_dyn(i64 %cd_gfn_{id}, ptr {ap}, i32 {al})"
                );
                let slow_val = if fused_box.is_some() {
                    format!("%cd_sr_{id}")
                } else {
                    self.emit_unbox_for_slow(result_ty, &format!("%cd_sr_{id}"), tmp)
                };
                let _ = writeln!(
                    self.body,
                    "  br label %cd_done_{id}\n\
                     cd_done_{id}:\n\
                     \x20 {res_name} = phi {out_llvm_ty} [ {fast_adapted}, %cd_fast_{id} ], [ {slow_val}, %cd_slow_{id} ]"
                );
            }
        } else {
            // Only `callee_can_deopt` (no global epoch guard).
            let (fast_raw, ov_flag) = emit_fast_inner_or_call(self, id, tmp);
            let _ = self.emit_deopt_check(
                &fast_raw,
                ov_flag.as_deref(),
                res_name,
                callee,
                args,
                result_ty,
                fused_box,
                caller_has_deopt,
                val_tys,
                tmp,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_deopt_check(
        &mut self,
        fast_val: &str,
        ov_flag_i1: Option<&str>,
        out_name: &str,
        callee: &IrFunction,
        args: &[ValueId],
        result_ty: IrType,
        fused_box: Option<IrType>,
        caller_has_deopt: bool,
        val_tys: &FxHashMap<ValueId, IrType>,
        tmp: &mut u32,
    ) -> String {
        let id = next_tmp(tmp);
        let out_ir_ty = if fused_box.is_some() {
            IrType::Dyn
        } else {
            result_ty
        };
        let rty = llvm_ty(out_ir_ty);
        let cond_name = if let Some(ov) = ov_flag_i1 {
            ov.to_owned()
        } else {
            let _ = writeln!(
                self.body,
                "  %dt_{id} = call i8 @pyc_rt_take_deopt()\n\
                 \x20 %dc_{id} = icmp ne i8 %dt_{id}, 0"
            );
            format!("%dc_{id}")
        };
        if caller_has_deopt {
            let _ = writeln!(
                self.body,
                "  br i1 {cond_name}, label %deopt_bb, label %dok_{id}\n\
                 dok_{id}:"
            );
            if let Some(bty) = fused_box {
                let bv = self.emit_box_for_slow(bty, fast_val, tmp);
                let _ = writeln!(self.body, "  {out_name} = add i64 {bv}, 0");
            } else {
                match result_ty {
                    IrType::Float64 => {
                        let _ = writeln!(
                            self.body,
                            "  {out_name} = fadd double {fast_val}, 0x0000000000000000"
                        );
                    }
                    _ => {
                        let _ = writeln!(self.body, "  {out_name} = add {rty} {fast_val}, 0");
                    }
                }
            }
            format!("dok_{id}")
        } else if let Some(fb_id) = callee.deopt_fallback {
            let fb_sym = self.fn_sym(fb_id);
            let _ = writeln!(
                self.body,
                "  br i1 {cond_name}, label %dfb_{id}, label %dok_{id}\n\
                 dfb_{id}:"
            );
            let mut boxed = Vec::with_capacity(args.len());
            for (i, &a) in args.iter().enumerate() {
                let pty = callee.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                let av = fmt_val(a, pty, val_tys);
                let bv = self.emit_box_for_slow(pty, &av, tmp);
                boxed.push(format!("i64 {bv}"));
            }
            let _ = writeln!(
                self.body,
                "  %dfbr_{id} = call i64 @{fb_sym}({})",
                boxed.join(", ")
            );
            let fb_res = if fused_box.is_some() {
                format!("%dfbr_{id}")
            } else {
                self.emit_unbox_for_slow(result_ty, &format!("%dfbr_{id}"), tmp)
            };
            let _ = writeln!(self.body, "  br label %dm_{id}\ndok_{id}:");
            let fast_adapted = if let Some(bty) = fused_box {
                self.emit_box_for_slow(bty, fast_val, tmp)
            } else {
                fast_val.to_owned()
            };
            let _ = writeln!(
                self.body,
                "  br label %dm_{id}\n\
                 dm_{id}:\n\
                 \x20 {out_name} = phi {rty} [ {fast_adapted}, %dok_{id} ], [ {fb_res}, %dfb_{id} ]"
            );
            format!("dm_{id}")
        } else {
            format!("cd_fast_{id}")
        }
    }

    fn emit_box_for_slow(&mut self, ty: IrType, val: &str, tmp: &mut u32) -> String {
        let id = next_tmp(tmp);
        match ty {
            IrType::Dyn => val.to_owned(),
            IrType::Int64 => {
                let _ = writeln!(
                    self.body,
                    "  %sb_{id} = call i64 @pyc_rt_box_int(i64 {val})"
                );
                format!("%sb_{id}")
            }
            IrType::Float64 => {
                let _ = writeln!(
                    self.body,
                    "  %sb_{id} = call i64 @pyc_rt_box_float(double {val})"
                );
                format!("%sb_{id}")
            }
            IrType::Bool => {
                let _ = writeln!(
                    self.body,
                    "  %sb_{id} = call i64 @pyc_rt_box_bool(i8 {val})"
                );
                format!("%sb_{id}")
            }
        }
    }

    fn emit_unbox_for_slow(&mut self, ty: IrType, val: &str, tmp: &mut u32) -> String {
        let id = next_tmp(tmp);
        match ty {
            IrType::Dyn => val.to_owned(),
            IrType::Int64 => {
                let _ = writeln!(
                    self.body,
                    "  %su_{id} = call i64 @pyc_rt_unbox_int(i64 {val})"
                );
                format!("%su_{id}")
            }
            IrType::Float64 => {
                let _ = writeln!(
                    self.body,
                    "  %su_{id} = call double @pyc_rt_unbox_float(i64 {val})"
                );
                format!("%su_{id}")
            }
            IrType::Bool => {
                let _ = writeln!(
                    self.body,
                    "  %su_{id} = call i8 @pyc_rt_unbox_bool(i64 {val})"
                );
                format!("%su_{id}")
            }
        }
    }

    fn emit_pack_u64(&mut self, vals: &[String], tmp: &mut u32) -> (String, usize) {
        if vals.is_empty() {
            return ("null".to_owned(), 0);
        }
        for (i, v) in vals.iter().enumerate() {
            let id = next_tmp(tmp);
            let _ = writeln!(
                self.body,
                "  %pk_{id} = getelementptr inbounds i64, ptr %pack_buf, i64 {i}\n\
                 \x20 store i64 {v}, ptr %pk_{id}, align 8"
            );
        }
        ("%pack_buf".to_owned(), vals.len())
    }

    fn emit_make_list_tmp(&mut self, vals: &[String], tmp: &mut u32) -> String {
        let (ptr, len) = self.emit_pack_u64(vals, tmp);
        let id = next_tmp(tmp);
        let _ = writeln!(
            self.body,
            "  %ml_{id} = call i64 @pyc_rt_make_list(ptr {ptr}, i32 {len})"
        );
        format!("%ml_{id}")
    }

    fn finish(mut self) -> String {
        self.globals.push('\n');
        self.globals.push_str(&self.body);
        if let Some(d) = self.debug {
            let _ = writeln!(self.globals, "\n!llvm.dbg.cu = !{{!{}}}", d.cu);
            let _ = writeln!(
                self.globals,
                "!llvm.module.flags = !{{!{}, !{}}}",
                d.dwarf_ver, d.dbg_ver
            );
        }
        if !self.metadata.is_empty() {
            self.globals.push('\n');
            for md in &self.metadata {
                self.globals.push_str(md);
                self.globals.push('\n');
            }
        }
        self.globals
    }
}

fn next_tmp(c: &mut u32) -> u32 {
    let v = *c;
    *c = c.saturating_add(1);
    v
}

fn llvm_ty(ty: IrType) -> &'static str {
    match ty {
        IrType::Dyn | IrType::Int64 => "i64",
        IrType::Float64 => "double",
        IrType::Bool => "i8",
    }
}

fn default_llvm_val(ty: IrType) -> String {
    match ty {
        IrType::Dyn => (PyVal::NONE.to_bits() as i64).to_string(),
        IrType::Int64 | IrType::Bool => "0".to_owned(),
        IrType::Float64 => "0x0000000000000000".to_owned(),
    }
}

fn fmt_val(id: ValueId, expected: IrType, val_tys: &FxHashMap<ValueId, IrType>) -> String {
    if val_tys.contains_key(&id) {
        format!("%v{}", id.0)
    } else {
        default_llvm_val(expected)
    }
}

fn format_f64_hex(f: f64) -> String {
    format!("0x{:016X}", f.to_bits())
}

fn compute_max_pack_len(ir_fn: &IrFunction) -> usize {
    let mut m = 0usize;
    for bb in &ir_fn.blocks {
        for inst in &bb.insts {
            let n = match &inst.op {
                IrOp::MakeList(v) | IrOp::MakeTuple(v) | IrOp::MakeSet(v) | IrOp::StrConcat(v) => {
                    v.len()
                }
                IrOp::CallDyn { args, .. } | IrOp::CallMethod { args, .. } => args.len(),
                IrOp::CallDirect { func, args } => {
                    if *func == ir_fn.id && ir_fn.is_pure {
                        0
                    } else {
                        args.len()
                    }
                }
                IrOp::MakeFunc {
                    captures,
                    defaults,
                    param_names,
                    ..
                } => captures.len().max(defaults.len()).max(param_names.len()),
                IrOp::PrepareClass { bases, .. } | IrOp::MakeClass { bases, .. } => bases.len(),
                IrOp::MakeGenerator { init_args, .. } => init_args.len(),
                _ => 0,
            };
            m = m.max(n);
        }
    }
    m
}

/// Finds the final active LLVM basic-block label inside an emitted block chunk (accounting for
/// synthetic sub-labels like `ok_N:`, `bi_done_N:`, `ci_done_N:` created inside `emit_inst`).
fn last_llvm_label(chunk: &str, bid: BlockId) -> String {
    for line in chunk.lines().rev() {
        if !line.starts_with(' ')
            && !line.starts_with('\t')
            && !line.starts_with(';')
            && let Some(lbl) = line.strip_suffix(':')
            && !lbl.is_empty()
        {
            return lbl.to_owned();
        }
    }
    format!("bb_{}", bid.0)
}

fn reachable_rpo(func: &IrFunction) -> Vec<BlockId> {
    let mut visited = FxHashSet::default();
    let mut postorder = Vec::with_capacity(func.blocks.len());
    let mut stack: Vec<(BlockId, bool)> = vec![(BlockId(0), false)];
    while let Some((bid, expanded)) = stack.pop() {
        if expanded {
            postorder.push(bid);
            continue;
        }
        if !visited.insert(bid) {
            continue;
        }
        stack.push((bid, true));
        if let Some(bb) = func.blocks.get(bid.index()) {
            match &bb.terminator {
                Terminator::Jump(t, _) => {
                    if !visited.contains(t) {
                        stack.push((*t, false));
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if !visited.contains(else_bb) {
                        stack.push((*else_bb, false));
                    }
                    if !visited.contains(then_bb) {
                        stack.push((*then_bb, false));
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
    }
    postorder.reverse();
    postorder
}

fn compute_live_setlines(
    ir_fn: &IrFunction,
    nonzero_floats: &FxHashSet<ValueId>,
) -> FxHashSet<ValueId> {
    let n = ir_fn.blocks.len();
    let mut live_in = vec![false; n];
    let mut live_out = vec![false; n];
    loop {
        let mut changed = false;
        for bi in (0..n).rev() {
            let bb = &ir_fn.blocks[bi];
            let out = match &bb.terminator {
                Terminator::Jump(t, _) => live_in.get(t.index()).copied().unwrap_or(false),
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    live_in.get(then_bb.index()).copied().unwrap_or(false)
                        || live_in.get(else_bb.index()).copied().unwrap_or(false)
                }
                Terminator::Return(_) | Terminator::Unreachable => false,
            };
            live_out[bi] = out;
            let mut cur = out;
            for inst in bb.insts.iter().rev() {
                if matches!(inst.op, IrOp::SetLine(_)) {
                    cur = false;
                } else if op_can_observe_line(&inst.op, nonzero_floats) {
                    cur = true;
                }
            }
            if cur != live_in[bi] {
                live_in[bi] = cur;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut live_ids = FxHashSet::default();
    for (bi, bb) in ir_fn.blocks.iter().enumerate() {
        let mut cur = live_out[bi];
        for inst in bb.insts.iter().rev() {
            if matches!(inst.op, IrOp::SetLine(_)) {
                if cur {
                    live_ids.insert(inst.result);
                }
                cur = false;
            } else if op_can_observe_line(&inst.op, nonzero_floats) {
                cur = true;
            }
        }
    }
    live_ids
}

fn op_can_observe_line(op: &IrOp, nonzero_floats: &FxHashSet<ValueId>) -> bool {
    if let IrOp::FloatDiv(_, b) = op
        && nonzero_floats.contains(b)
    {
        return false;
    }
    !matches!(
        op,
        IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::ConstBigInt(_)
            | IrOp::ConstStr(_)
            | IrOp::ConstBytes(_)
            | IrOp::ConstComplex(_)
            | IrOp::Param(_)
            | IrOp::Copy(_)
            | IrOp::LoadLocal(_)
            | IrOp::StoreLocal(_, _)
            | IrOp::LoadClosureEnv(_)
            | IrOp::BoxInt(_)
            | IrOp::UnboxInt(_)
            | IrOp::BoxFloat(_)
            | IrOp::UnboxFloat(_)
            | IrOp::BoxBool(_)
            | IrOp::UnboxBool(_)
            | IrOp::IntToFloat(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::IntNeg(_)
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntShl(_, _)
            | IrOp::IntShr(_, _)
            | IrOp::IntInvert(_)
            | IrOp::IntCmp(_, _, _)
            | IrOp::FloatAdd(_, _)
            | IrOp::FloatSub(_, _)
            | IrOp::FloatMul(_, _)
            | IrOp::FloatNeg(_)
            | IrOp::FloatSqrt(_)
            | IrOp::FloatToInt(_)
            | IrOp::FloatUnaryMath(_, _)
            | IrOp::FloatBinaryMath(_, _, _)
            | IrOp::FloatFma(_, _, _)
            | IrOp::FloatCmp(_, _, _)
            | IrOp::BoolNot(_)
            | IrOp::CheckGlobalEpoch
            | IrOp::CheckTypeEpoch
            | IrOp::PinBuffer { .. }
            | IrOp::BufLoadBool(_, _)
            | IrOp::BufLoadI64(_, _)
            | IrOp::BufLoadF64(_, _)
            | IrOp::BufLoadU8(_, _)
            | IrOp::BufLoadI32(_, _)
            | IrOp::BufLoadF32(_, _)
            | IrOp::BufStoreBool(_, _, _)
            | IrOp::BufStoreI64(_, _, _)
            | IrOp::BufStoreF64(_, _, _)
            | IrOp::BufStoreU8(_, _, _)
            | IrOp::BufStoreI32(_, _, _)
            | IrOp::BufStoreF32(_, _, _)
            | IrOp::IsInt(_)
            | IrOp::IsFloat(_)
            | IrOp::IsBool(_)
            | IrOp::FastLen(_)
            | IrOp::FastOrd(_)
            | IrOp::IsInstanceBuiltin(_, _)
            | IrOp::PicMethodId { .. }
            | IrOp::PicPreload(_)
            | IrOp::ListIterNext(_, _)
            | IrOp::IsStopIter(_)
            | IrOp::TryListAppend(_, _)
            | IrOp::ValEqBits(_, _)
            | IrOp::PgoInit(_)
            | IrOp::PgoRecordParam { .. }
            | IrOp::PgoRecordBranch { .. }
            | IrOp::PgoRecordCall { .. }
            | IrOp::CheckedIntAdd(_, _)
            | IrOp::CheckedIntSub(_, _)
            | IrOp::CheckedIntMul(_, _)
            | IrOp::SetLine(_)
    )
}

fn encode_binop(k: BinOpKind) -> u8 {
    match k {
        BinOpKind::Add => BINOP_ADD,
        BinOpKind::Sub => BINOP_SUB,
        BinOpKind::Mul => BINOP_MUL,
        BinOpKind::Div => BINOP_DIV,
        BinOpKind::FloorDiv => BINOP_FLOORDIV,
        BinOpKind::Mod => BINOP_MOD,
        BinOpKind::Pow => BINOP_POW,
        BinOpKind::MatMult => BINOP_MATMULT,
        BinOpKind::BitAnd => BINOP_BITAND,
        BinOpKind::BitOr => BINOP_BITOR,
        BinOpKind::BitXor => BINOP_BITXOR,
        BinOpKind::LShift => BINOP_LSHIFT,
        BinOpKind::RShift => BINOP_RSHIFT,
    }
}

fn encode_unaryop(k: UnaryOpKind) -> u8 {
    match k {
        UnaryOpKind::Pos => UNARY_POS,
        UnaryOpKind::Neg => UNARY_NEG,
        UnaryOpKind::Invert => UNARY_INVERT,
        UnaryOpKind::Not => UNARY_NOT,
    }
}

fn encode_cmp(k: CmpKind) -> u8 {
    match k {
        CmpKind::Eq => CMP_EQ,
        CmpKind::NotEq => CMP_NOTEQ,
        CmpKind::Lt => CMP_LT,
        CmpKind::LtE => CMP_LTE,
        CmpKind::Gt => CMP_GT,
        CmpKind::GtE => CMP_GTE,
        CmpKind::Is => CMP_IS,
        CmpKind::IsNot => CMP_ISNOT,
        CmpKind::In => CMP_IN,
        CmpKind::NotIn => CMP_NOTIN,
    }
}

fn for_each_op_val_llvm(op: &IrOp, f: impl FnMut(ValueId)) {
    op.for_each_use(f);
}
