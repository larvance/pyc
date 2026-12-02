//! Core LLVM module emitter state, DWARF debug metadata, interning, thunks, and `main()` entry.

pub(crate) mod clean;
mod func;
mod ops_buffer;
mod ops_containers;
mod ops_scalar;
mod ops_vars_calls;
mod prepass;
mod simd;

use std::fmt::Write as _;
use std::sync::atomic::AtomicU32;

use pyc_ir::{BlockId, FuncId, IrFunction, IrModule, IrType, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::config::{LlvmStartupConfig, LlvmSubModuleSpec};
use crate::decls::emit_module_header_and_decls;
use crate::helpers::fmt_val;

pub(super) static NEXT_LLVM_IC_SLOT: AtomicU32 = AtomicU32::new(8_192);
pub(super) static NEXT_LLVM_SET_IC_SLOT: AtomicU32 = AtomicU32::new(24_576);

pub(super) const NAN_QNAN_MASK: i64 = pyc_rt::val::QNAN_MASK as i64;
pub(super) const NAN_CANONICAL_NAN: i64 = pyc_rt::val::CANONICAL_NAN_BITS as i64;
pub(super) const NAN_PAYLOAD_MASK: i64 = pyc_rt::val::PAYLOAD_MASK as i64;
pub(super) const NAN_TAG_MASK: i64 = pyc_rt::val::TAG_MASK_BITS as i64;
pub(super) const NAN_TAG_BOOL: i64 = pyc_rt::val::TAG_BOOL_PREFIX as i64;
pub(super) const NAN_TAG_INT: i64 = pyc_rt::val::TAG_INT_PREFIX as i64;
pub(super) const NAN_TAG_OBJ: i64 = pyc_rt::val::TAG_OBJ_PREFIX as i64;
pub(super) const NAN_VAL_TRUE: i64 = pyc_rt::PyVal::TRUE.to_bits() as i64;
pub(super) const NAN_VAL_FALSE: i64 = pyc_rt::PyVal::FALSE.to_bits() as i64;

pub(super) struct DebugUnitIds {
    pub(super) cu: usize,
    pub(super) file: usize,
    pub(super) sub_ty: usize,
    pub(super) dwarf_ver: usize,
    pub(super) dbg_ver: usize,
}

#[derive(Default)]
pub(super) struct SimdHints {
    /// `ValueId`s produced directly by `IrOp::PinBuffer` (have hoisted `%pin_p_{v}` in their def block).
    pub(super) pin_direct: FxHashSet<ValueId>,
    /// Pre-formatted LLVM alias metadata suffix (e.g. `, !alias.scope !12, !noalias !13`) keyed by `ptr: ValueId`.
    pub(super) ptr_alias_md: FxHashMap<ValueId, String>,
    /// Back-edges `(from_bb, target_bb)` that should receive `, !llvm.loop !{md}`.
    pub(super) vec_backedges: FxHashMap<(BlockId, BlockId), usize>,
}

/// Shared per-function read-only context passed across instruction emitter submodules.
pub(super) struct InstEmitCtx<'a> {
    pub(super) ir_fn: &'a IrFunction,
    pub(super) ir_module: &'a IrModule,
    pub(super) func_id_offset: u32,
    pub(super) need_deopt: bool,
    pub(super) emit_tb: bool,
    pub(super) all_lines_live: bool,
    pub(super) emit_tb_cur_line_stores: bool,
    pub(super) live_setlines: &'a FxHashSet<ValueId>,
    pub(super) nonzero_floats: &'a FxHashSet<ValueId>,
    pub(super) val_tys: &'a FxHashMap<ValueId, IrType>,
    pub(super) imm_vals: &'a FxHashMap<ValueId, String>,
    pub(super) non_obj_vals: &'a FxHashSet<ValueId>,
    pub(super) simd_hints: &'a SimdHints,
}

impl InstEmitCtx<'_> {
    #[inline]
    pub(super) fn get(&self, id: ValueId, expected: IrType) -> String {
        fmt_val(id, expected, self.val_tys, self.imm_vals)
    }
}

pub(crate) struct ModuleEmitter {
    pub(crate) sym_prefix: String,
    pub(super) globals: String,
    pub(crate) body: String,
    pub(super) metadata: Vec<String>,
    str_pool: FxHashMap<Vec<u8>, (String, usize)>,
    next_str: u32,
    /// Writable function-pointer slot globals for `IrOp::CallNative` (`lib\0sym` -> `@pyc_nslot_N`).
    native_slots: FxHashMap<String, String>,
    /// Optional DWARF metadata root IDs when `-g` is enabled.
    pub(super) debug: Option<DebugUnitIds>,
    /// Cached `!DILocation` metadata IDs keyed by `(subprogram_md_id, line)`.
    dbg_locs: FxHashMap<(usize, u32), usize>,
}

impl ModuleEmitter {
    pub(crate) fn new(sym_prefix: &str) -> Self {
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

    pub(super) fn alloc_md(&mut self, rhs: String) -> usize {
        let id = self.metadata.len();
        self.metadata.push(format!("!{id} = {rhs}"));
        id
    }

    pub(crate) fn init_debug_info(&mut self, source_path: &str, is_windows: bool) {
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

    pub(super) fn alloc_subprogram_md(
        &mut self,
        name: &str,
        linkage_name: &str,
        line: u32,
    ) -> Option<usize> {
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

    pub(super) fn dbg_loc_md(&mut self, sp: usize, line: u32) -> usize {
        let ln = line.max(1);
        if let Some(&id) = self.dbg_locs.get(&(sp, ln)) {
            return id;
        }
        let id = self.alloc_md(format!("!DILocation(line: {ln}, column: 1, scope: !{sp})"));
        self.dbg_locs.insert((sp, ln), id);
        id
    }

    pub(crate) fn fn_sym(&self, id: FuncId) -> String {
        format!("{}fn_{}", self.sym_prefix, id.0)
    }

    pub(super) fn intern_bytes(&mut self, bytes: &[u8]) -> (String, usize) {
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

    pub(super) fn native_slot_sym(&mut self, lib: &str, sym: &str) -> String {
        let key = format!("{lib}\0{sym}");
        if let Some(existing) = self.native_slots.get(&key) {
            return existing.clone();
        }
        let name = format!("@{}nslot_{}", self.sym_prefix, self.native_slots.len());
        let _ = writeln!(self.globals, "{name} = internal global i64 0, align 8");
        self.native_slots.insert(key, name.clone());
        name
    }

    pub(super) fn alloc_prof_md(&mut self, taken: u64, not_taken: u64) -> usize {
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

    pub(super) fn alloc_distinct_self_md(&mut self, rest: &str) -> usize {
        let id = self.metadata.len();
        self.metadata
            .push(format!("!{id} = distinct !{{!{id}, {rest}}}"));
        id
    }

    pub(super) fn alloc_loop_vec_md(&mut self) -> usize {
        let enable = self.alloc_md("!{!\"llvm.loop.vectorize.enable\", i1 true}".to_owned());
        self.alloc_distinct_self_md(&format!("!{enable}"))
    }

    pub(crate) fn emit_thunk(&mut self, ir_fn: &IrFunction, thunk_sym: &str) {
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

    pub(crate) fn emit_main(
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

    pub(super) fn tag_body_with_dbg(&mut self, start_byte: usize, loc_md: usize) {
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

    pub(crate) fn finish(self, target_triple: &str, sub_modules: &[LlvmSubModuleSpec]) -> String {
        let mut out = emit_module_header_and_decls(target_triple, sub_modules, &self.body);
        if !self.globals.is_empty() {
            out.push_str(&self.globals);
            out.push('\n');
        }
        out.push_str(&self.body);
        if let Some(d) = self.debug {
            let _ = writeln!(out, "\n!llvm.dbg.cu = !{{!{}}}", d.cu);
            let _ = writeln!(
                out,
                "!llvm.module.flags = !{{!{}, !{}}}",
                d.dwarf_ver, d.dbg_ver
            );
        }
        if !self.metadata.is_empty() {
            out.push('\n');
            for md in &self.metadata {
                out.push_str(md);
                out.push('\n');
            }
        }
        out
    }
}
