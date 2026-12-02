//! Public configuration types and target-triple resolution for `pyc-codegen-llvm`.

/// Compiled native object emitted by the LLVM backend.
#[derive(Clone, Debug)]
pub struct CompiledLlvmObject {
    pub object_bytes: Vec<u8>,
    /// Optional textual LLVM IR (`.ll`) captured for `--emit-llvm` inspection.
    pub llvm_ir: Option<String>,
}

/// Metadata describing an AOT sub-module registered at startup by `main()`.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct LlvmSubModuleSpec {
    pub module_name: String,
    pub file_path: String,
    pub package: String,
    pub sym_prefix: String,
}

/// Runtime startup flags, DWARF `-g` toggle, and embedded static assets for the LLVM backend.
#[derive(Clone, Default, Eq, PartialEq, Debug)]
pub struct LlvmStartupConfig {
    pub optimize: u8,
    pub isolated: bool,
    pub unbuffered: bool,
    pub frozen: bool,
    /// Emit LLVM `!DICompileUnit`/`!DISubprogram`/`!DILocation` DWARF or CodeView debug metadata.
    pub debug_info: bool,
    /// Embedded static assets `(name, bytes)` registered via `pyc_rt_register_asset`.
    pub assets: Vec<(String, Vec<u8>)>,
    /// Optional explicit target triple (`--target <triple>`). Defaults to host `pyc_sys::TargetSpec`.
    pub target_triple: Option<String>,
}

/// Inspection stage selectable via `pyc dump-llvm --stage lowered|opt|asm`.
#[derive(Copy, Clone, Default, Eq, PartialEq, Debug)]
pub enum LlvmEmitStage {
    /// Textual LLVM 18 IR directly lowered from `pyc-ir` (before Clang/LLVM `-O3`).
    #[default]
    Lowered,
    /// Post-`clang -O3 -S -emit-llvm` optimized LLVM IR (after LLVM inlining, LICM, SIMD, etc.).
    Optimized,
    /// Final target machine assembly (`clang -O3 -S`).
    Assembly,
}

/// Optional filtering applied to emitted LLVM IR or assembly (`--fn`, `--no-decls`).
#[derive(Clone, Default, Eq, PartialEq, Debug)]
pub struct LlvmFilterOptions {
    /// If set, emit only functions matching this Python name, specialization prefix, or IR symbol.
    pub fn_filter: Option<String>,
    /// If true, omit `declare ...` runtime prototypes from LLVM IR output.
    pub strip_decls: bool,
}

/// Normalizes an optional target triple via `pyc-sys`, falling back cleanly to the host target.
pub(crate) fn resolve_llvm_triple(target_triple: Option<&str>) -> String {
    match pyc_sys::TargetSpec::resolve(target_triple) {
        Ok(spec) => spec.llvm_triple().to_owned(),
        Err(_) => target_triple
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| pyc_sys::TargetSpec::host().llvm_triple().to_owned()),
    }
}
