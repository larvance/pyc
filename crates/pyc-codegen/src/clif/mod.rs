//! Pure-safe Cranelift AOT & JIT lowering: translates [`IrModule`] into native machine code
//! via any [`cranelift_module::Module`] (`ObjectModule` for AOT `.o`, `JITModule` for runtime `eval`/`exec`/import).

mod driver;
mod func;
mod ops_buffer;
mod ops_containers;
mod ops_scalar;
mod ops_vars_calls;
mod runtime_sigs;

use cranelift_codegen::ir::{
    AbiParam, Function, InstBuilder, StackSlotData, StackSlotKind, Type, Value, types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{DataDescription, DataId, FuncId as ClifFuncId, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use rustc_hash::FxHashMap;

use pyc_ir::{FuncId, IrFunction, IrModule, IrType, ValueId};
use pyc_rt::PyVal;

use self::driver::{compile_main, compile_thunk, lookup_val};
use self::func::{compile_deopt_inner_wrapper, compile_ir_function};
use self::runtime_sigs::RuntimeSymbols;

pub(super) fn clif_get(
    id: ValueId,
    val_map: &FxHashMap<ValueId, Value>,
    val_types: &FxHashMap<ValueId, IrType>,
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    let ty = val_types.get(&id).copied().unwrap_or(IrType::Dyn);
    lookup_val(id, ty, val_map, builder)
}

pub(super) fn clif_call_rt<M: Module>(
    fid: ClifFuncId,
    args: &[Value],
    obj_mod: &mut M,
    frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
    b: &mut FunctionBuilder<'_>,
) -> Value {
    let fref = *frefs
        .entry(fid)
        .or_insert_with(|| obj_mod.declare_func_in_func(fid, b.func));
    let call = b.ins().call(fref, args);
    let results = b.inst_results(call);
    if let Some(&first) = results.first() {
        first
    } else {
        b.ins().iconst(types::I64, PyVal::NONE.to_bits() as i64)
    }
}

pub(super) fn clif_bytes_ptr_len<M: Module>(
    bytes: &[u8],
    ptr_ty: Type,
    pool: &mut DataPool,
    obj_mod: &mut M,
    b: &mut FunctionBuilder<'_>,
) -> Result<(Value, Value), String> {
    let did = pool.intern(obj_mod, bytes)?;
    let gv = obj_mod.declare_data_in_func(did, b.func);
    let ptr = b.ins().symbol_value(ptr_ty, gv);
    let len = b.ins().iconst(ptr_ty, bytes.len() as i64);
    Ok((ptr, len))
}

pub(super) fn clif_pack_u64_stack(
    vals: &[Value],
    ptr_ty: Type,
    b: &mut FunctionBuilder<'_>,
) -> (Value, Value) {
    if vals.is_empty() {
        let null = b.ins().iconst(ptr_ty, 0);
        let zero = b.ins().iconst(types::I32, 0);
        return (null, zero);
    }
    let byte_size = u32::try_from(vals.len() * 8).unwrap_or(8);
    let slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        byte_size,
        3,
    ));
    for (i, &v) in vals.iter().enumerate() {
        let offset = i32::try_from(i * 8).unwrap_or(0);
        b.ins().stack_store(ptr_ty, v, slot, offset);
    }
    let addr = b.ins().stack_addr(ptr_ty, slot, 0);
    let len = b.ins().iconst(types::I32, vals.len() as i64);
    (addr, len)
}

/// Result of Cranelift AOT object compilation.
#[derive(Clone, Debug)]
pub struct CompiledObject {
    pub object_bytes: Vec<u8>,
    pub clif_ir: Option<String>,
}

/// Metadata describing an AOT-compiled sub-module linked into a multi-module executable.
#[derive(Clone, Debug)]
pub struct AotModuleSpec {
    pub module_name: String,
    pub file_path: String,
    pub package: String,
    pub sym_prefix: String,
    pub func_id_offset: u32,
}

/// Startup runtime flags embedded directly into compiled `main()`.
#[derive(Copy, Clone, Default, Eq, PartialEq, Debug)]
pub struct RuntimeStartupFlags {
    pub optimize: u8,
    pub isolated: bool,
    pub unbuffered: bool,
    pub frozen: bool,
}

/// Static asset embedded into a `pyc bundle` standalone executable.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct BundledAsset {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// Handles returned by [`compile_ir_into_module`] for both AOT and Cranelift JIT consumers.
#[derive(Clone, Debug)]
pub struct CompiledIrHandles {
    pub entry_clif_id: ClifFuncId,
    pub fn_ids: Vec<ClifFuncId>,
    /// Pairs of `(global_runtime_func_id, thunk_clif_func_id)` for dynamic registration.
    pub thunk_entries: Vec<(u32, ClifFuncId)>,
    pub clif_ir: Option<String>,
    /// Source-line records captured when `debug_info` is enabled (`-g`).
    pub debug_funcs: Vec<crate::dwarf::DebugFuncRecord>,
}

fn make_target_object_module(
    module_name: &str,
    target_triple: Option<&str>,
) -> Result<(ObjectModule, Type), String> {
    let spec = pyc_sys::TargetSpec::resolve(target_triple)?;
    if spec.os == pyc_sys::TargetOs::Windows && spec.arch == pyc_sys::TargetArch::AArch64 {
        return Err(
            "cranelift-object does not yet support AArch64 COFF relocations; use --backend llvm for aarch64-pc-windows-msvc".to_owned(),
        );
    }
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| format!("cranelift flag error: {e}"))?;
    let is_pic = if spec.os == pyc_sys::TargetOs::Windows {
        "false"
    } else {
        "true"
    };
    flag_builder
        .set("is_pic", is_pic)
        .map_err(|e| format!("cranelift flag error: {e}"))?;
    let isa_builder = if spec.is_host() {
        cranelift_native::builder().map_err(|e| format!("unsupported host ISA: {e}"))?
    } else {
        cranelift_codegen::isa::lookup_by_name(spec.cranelift_triple()).map_err(|e| {
            format!(
                "unsupported Cranelift cross-target '{}': {e}",
                spec.cranelift_triple()
            )
        })?
    };
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| format!("cranelift ISA finish error: {e}"))?;

    let ptr_ty = isa.pointer_type();
    let obj_builder = ObjectBuilder::new(
        isa,
        module_name.as_bytes(),
        cranelift_module::default_libcall_names(),
    )
    .map_err(|e| format!("object builder error: {e}"))?;
    Ok((ObjectModule::new(obj_builder), ptr_ty))
}

/// Lowers every function and dynamic thunk of `ir_module` into ANY Cranelift [`Module`]
/// (`ObjectModule` for AOT or `JITModule` for runtime `eval`/`exec`/dynamic `.py` import).
#[allow(clippy::too_many_arguments)]
pub fn compile_ir_into_module<M: Module>(
    ir_module: &IrModule,
    module: &mut M,
    sym_prefix: &str,
    func_id_offset: u32,
    entry_linkage: Linkage,
    thunk_linkage: Linkage,
    capture_clif: bool,
) -> Result<CompiledIrHandles, String> {
    compile_ir_into_module_ex(
        ir_module,
        module,
        sym_prefix,
        func_id_offset,
        entry_linkage,
        thunk_linkage,
        capture_clif,
        false,
    )
}

pub(super) fn has_deopt_inner(ir_fn: &IrFunction, ir_module: &IrModule) -> bool {
    !ir_module.fast_i64
        && ir_fn.is_specialized
        && ir_fn.is_pure
        && ir_fn.deopt_fallback.is_some()
        && !ir_module.uses_tracing
        && !ir_module.trace_enabled
        && !ir_module.uses_frame_introspection
        && ir_fn.frame_layout.is_none()
}

/// Lowers every function and dynamic thunk of `ir_module` into ANY Cranelift [`Module`],
/// optionally capturing Cranelift `MachSrcLoc` tables for DWARF `.debug_line` emission (`-g`).
#[allow(clippy::too_many_arguments)]
pub fn compile_ir_into_module_ex<M: Module>(
    ir_module: &IrModule,
    module: &mut M,
    sym_prefix: &str,
    func_id_offset: u32,
    entry_linkage: Linkage,
    thunk_linkage: Linkage,
    capture_clif: bool,
    debug_info: bool,
) -> Result<CompiledIrHandles, String> {
    let ptr_ty = module.isa().pointer_type();
    let rt = RuntimeSymbols::declare(module, ptr_ty)?;

    let liveness = ir_module
        .clean_codegen
        .then(|| compute_clif_fn_liveness(ir_module));

    let mut fn_ids: Vec<ClifFuncId> = Vec::with_capacity(ir_module.functions.len());
    let mut inner_fn_ids: FxHashMap<FuncId, ClifFuncId> = FxHashMap::default();
    let mut thunk_ids: FxHashMap<FuncId, ClifFuncId> = FxHashMap::default();
    let mut thunk_entries: Vec<(u32, ClifFuncId)> = Vec::new();

    for f in &ir_module.functions {
        let is_reachable = liveness
            .as_ref()
            .is_none_or(|(reach, _)| reach.contains(&f.id));
        let mut sig = module.make_signature();
        for &pt in &f.param_types {
            sig.params.push(AbiParam::new(ir_to_clif_type(pt)));
        }
        sig.returns
            .push(AbiParam::new(ir_to_clif_type(f.return_type)));
        let (sym_name, linkage) = if f.id == ir_module.entry {
            (format!("{sym_prefix}entry"), entry_linkage)
        } else if is_reachable {
            (format!("{sym_prefix}fn_{}", f.id.0), Linkage::Local)
        } else {
            (format!("{sym_prefix}dead_{}", f.id.0), Linkage::Import)
        };
        let fid = module
            .declare_function(&sym_name, linkage, &sig)
            .map_err(|e| format!("declare {sym_name}: {e}"))?;
        fn_ids.push(fid);

        if is_reachable && has_deopt_inner(f, ir_module) {
            let mut isig = module.make_signature();
            for &pt in &f.param_types {
                isig.params.push(AbiParam::new(ir_to_clif_type(pt)));
            }
            isig.returns
                .push(AbiParam::new(ir_to_clif_type(f.return_type)));
            isig.returns.push(AbiParam::new(types::I8));
            let iname = format!("{sym_prefix}fn_{}_inner", f.id.0);
            let ifid = module
                .declare_function(&iname, Linkage::Local, &isig)
                .map_err(|e| format!("declare {iname}: {e}"))?;
            inner_fn_ids.insert(f.id, ifid);
        }

        let need_thunk = liveness.as_ref().is_none_or(|(_, ind)| ind.contains(&f.id));
        if need_thunk && !f.is_specialized && f.id != ir_module.entry {
            let mut tsig = module.make_signature();
            tsig.params.push(AbiParam::new(ptr_ty));
            tsig.params.push(AbiParam::new(types::I32));
            tsig.returns.push(AbiParam::new(types::I64));
            let tname = format!("{sym_prefix}thunk_{}", f.id.0);
            let tid = module
                .declare_function(&tname, thunk_linkage, &tsig)
                .map_err(|e| format!("declare {tname}: {e}"))?;
            thunk_ids.insert(f.id, tid);
            thunk_entries.push((f.id.0.saturating_add(func_id_offset), tid));
        }
    }

    let mut data_pool = DataPool::new(sym_prefix);
    let mut clif_dump = capture_clif.then(String::new);
    let mut ctx = module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut debug_funcs = Vec::new();

    for f in &ir_module.functions {
        if let Some((ref reach, _)) = liveness
            && !reach.contains(&f.id)
        {
            continue;
        }
        if let Some(rec) = compile_ir_function(
            f,
            ir_module,
            &fn_ids,
            &inner_fn_ids,
            func_id_offset,
            &rt,
            ptr_ty,
            &mut data_pool,
            module,
            &mut ctx,
            &mut fb_ctx,
            clif_dump.as_mut(),
            debug_info,
        )? {
            debug_funcs.push(rec);
        }
        if let Some(&ifid) = inner_fn_ids.get(&f.id) {
            compile_deopt_inner_wrapper(
                f,
                fn_ids[f.id.index()],
                ifid,
                &rt,
                module,
                &mut ctx,
                &mut fb_ctx,
            )?;
        }
    }

    for f in &ir_module.functions {
        if let Some(&tid) = thunk_ids.get(&f.id) {
            compile_thunk(
                f,
                fn_ids[f.id.index()],
                tid,
                ptr_ty,
                module,
                &mut ctx,
                &mut fb_ctx,
            )?;
        }
    }

    Ok(CompiledIrHandles {
        entry_clif_id: fn_ids[ir_module.entry.index()],
        fn_ids,
        thunk_entries,
        clif_ir: clif_dump,
        debug_funcs,
    })
}

fn compute_clif_fn_liveness(
    ir_module: &IrModule,
) -> (rustc_hash::FxHashSet<FuncId>, rustc_hash::FxHashSet<FuncId>) {
    let mut reachable = rustc_hash::FxHashSet::default();
    let mut indirect = rustc_hash::FxHashSet::default();
    let mut work = Vec::new();
    if ir_module.entry.index() < ir_module.functions.len() {
        reachable.insert(ir_module.entry);
        work.push(ir_module.entry);
    }
    while let Some(fid) = work.pop() {
        let Some(func) = ir_module.functions.get(fid.index()) else {
            continue;
        };
        if let Some(fb) = func.deopt_fallback
            && fb.index() < ir_module.functions.len()
            && reachable.insert(fb)
        {
            work.push(fb);
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    pyc_ir::IrOp::CallDirect { func: target, .. } => {
                        if target.index() < ir_module.functions.len() && reachable.insert(*target) {
                            work.push(*target);
                        }
                    }
                    pyc_ir::IrOp::MakeFunc { func: target, .. } => {
                        if target.index() < ir_module.functions.len() {
                            indirect.insert(*target);
                            if reachable.insert(*target) {
                                work.push(*target);
                            }
                        }
                    }
                    pyc_ir::IrOp::MakeGenerator { resume_func, .. } => {
                        if resume_func.index() < ir_module.functions.len() {
                            indirect.insert(*resume_func);
                            if reachable.insert(*resume_func) {
                                work.push(*resume_func);
                            }
                        }
                    }
                    pyc_ir::IrOp::PicMethodId { preload_spec, .. } if !preload_spec.is_empty() => {
                        for entry in preload_spec.split(';') {
                            if let Some((fid_str, _)) = entry.split_once(':')
                                && let Ok(id) = fid_str.parse::<u32>()
                            {
                                let f = FuncId(id);
                                if f.index() < ir_module.functions.len() {
                                    indirect.insert(f);
                                    if reachable.insert(f) {
                                        work.push(f);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (reachable, indirect)
}

/// Compiles a single standalone Python module (`__main__`) to native host ELF object bytes.
pub fn compile_ir_to_object(
    ir_module: &IrModule,
    capture_clif: bool,
) -> Result<CompiledObject, String> {
    compile_multi_main_object(ir_module, "", "", &[], capture_clif)
}

/// Compiles a non-main Python sub-module into an incrementally cacheable `.o` file exporting
/// `{sym_prefix}entry() -> u64` and `{sym_prefix}register_thunks()`.
pub fn compile_sub_module_object(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    capture_clif: bool,
) -> Result<CompiledObject, String> {
    compile_sub_module_object_ex(ir_module, sym_prefix, func_id_offset, capture_clif, false)
}

/// Compiles a non-main Python sub-module into an ELF `.o` with optional DWARF `.debug_line` (`-g`).
pub fn compile_sub_module_object_ex(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    capture_clif: bool,
    debug_info: bool,
) -> Result<CompiledObject, String> {
    compile_sub_module_object_for_target(
        ir_module,
        sym_prefix,
        func_id_offset,
        capture_clif,
        debug_info,
        None,
    )
}

/// Compiles a non-main Python sub-module for an explicit target triple (defaults to host).
pub fn compile_sub_module_object_for_target(
    ir_module: &IrModule,
    sym_prefix: &str,
    func_id_offset: u32,
    capture_clif: bool,
    debug_info: bool,
    target_triple: Option<&str>,
) -> Result<CompiledObject, String> {
    let (mut obj_module, ptr_ty) = make_target_object_module(&ir_module.name, target_triple)?;
    let handles = compile_ir_into_module_ex(
        ir_module,
        &mut obj_module,
        sym_prefix,
        func_id_offset,
        Linkage::Export,
        Linkage::Local,
        capture_clif,
        debug_info,
    )?;
    let rt = RuntimeSymbols::declare(&mut obj_module, ptr_ty)?;
    let mut ctx = obj_module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();

    // Emit exported `{sym_prefix}register_thunks()` so `main()` can register all thunks in this `.o`.
    let reg_fn_name = format!("{sym_prefix}register_thunks");
    let sig = obj_module.make_signature();
    let reg_fn_id = obj_module
        .declare_function(&reg_fn_name, Linkage::Export, &sig)
        .map_err(|e| format!("declare {reg_fn_name}: {e}"))?;
    ctx.clear();
    ctx.func = Function::with_name_signature(
        cranelift_codegen::ir::UserFuncName::user(3, func_id_offset),
        sig,
    );
    let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
    let bb = builder.create_block();
    builder.switch_to_block(bb);
    builder.seal_block(bb);
    let reg_ref = obj_module.declare_func_in_func(rt.register_fn, builder.func);
    for &(global_fid, tid) in &handles.thunk_entries {
        let tref = obj_module.declare_func_in_func(tid, builder.func);
        let taddr = builder.ins().func_addr(ptr_ty, tref);
        let fid_v = builder.ins().iconst(types::I32, i64::from(global_fid));
        builder.ins().call(reg_ref, &[fid_v, taddr]);
    }
    builder.ins().return_(&[]);
    builder.finalize(obj_module.isa().frontend_config());
    obj_module
        .define_function(reg_fn_id, &mut ctx)
        .map_err(|e| format!("define {reg_fn_name}: {e:?}"))?;

    let mut product = obj_module.finish();
    if debug_info {
        crate::dwarf::emit_dwarf_sections(
            &mut product,
            &ir_module.file_name,
            &handles.debug_funcs,
        )?;
    }
    let object_bytes = product
        .emit()
        .map_err(|e| format!("object emit error: {e}"))?;
    Ok(CompiledObject {
        object_bytes,
        clif_ir: handles.clif_ir,
    })
}

/// Compiles `__main__` plus C `main()` startup glue registering all linked AOT sub-modules.
pub fn compile_multi_main_object(
    main_ir: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[AotModuleSpec],
    capture_clif: bool,
) -> Result<CompiledObject, String> {
    compile_multi_main_object_for_target(
        main_ir,
        main_file,
        main_pkg,
        sub_modules,
        capture_clif,
        false,
        &RuntimeStartupFlags::default(),
        &[],
        None,
    )
}

/// Compiles `__main__` plus C `main()` startup glue with optional DWARF `-g`, runtime flags, and bundled assets.
#[allow(clippy::too_many_arguments)]
pub fn compile_multi_main_object_ex(
    main_ir: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[AotModuleSpec],
    capture_clif: bool,
    debug_info: bool,
    flags: &RuntimeStartupFlags,
    assets: &[BundledAsset],
) -> Result<CompiledObject, String> {
    compile_multi_main_object_for_target(
        main_ir,
        main_file,
        main_pkg,
        sub_modules,
        capture_clif,
        debug_info,
        flags,
        assets,
        None,
    )
}

/// Compiles `__main__` plus C `main()` startup glue for an explicit target triple (defaults to host).
#[allow(clippy::too_many_arguments)]
pub fn compile_multi_main_object_for_target(
    main_ir: &IrModule,
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[AotModuleSpec],
    capture_clif: bool,
    debug_info: bool,
    flags: &RuntimeStartupFlags,
    assets: &[BundledAsset],
    target_triple: Option<&str>,
) -> Result<CompiledObject, String> {
    let (mut obj_module, ptr_ty) = make_target_object_module(&main_ir.name, target_triple)?;
    let handles = compile_ir_into_module_ex(
        main_ir,
        &mut obj_module,
        "pyc_main_",
        0,
        Linkage::Local,
        Linkage::Local,
        capture_clif,
        debug_info,
    )?;
    let rt = RuntimeSymbols::declare(&mut obj_module, ptr_ty)?;
    let mut data_pool = DataPool::new("pyc_main_meta_");
    let mut ctx = obj_module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();

    compile_main(
        handles.entry_clif_id,
        &handles.thunk_entries,
        main_file,
        main_pkg,
        sub_modules,
        flags,
        assets,
        &rt,
        ptr_ty,
        &mut data_pool,
        &mut obj_module,
        &mut ctx,
        &mut fb_ctx,
    )?;

    let mut product = obj_module.finish();
    if debug_info {
        let src_path = if !main_file.is_empty() {
            main_file
        } else {
            &main_ir.file_name
        };
        crate::dwarf::emit_dwarf_sections(&mut product, src_path, &handles.debug_funcs)?;
    }
    let object_bytes = product
        .emit()
        .map_err(|e| format!("ELF object emit error: {e}"))?;
    Ok(CompiledObject {
        object_bytes,
        clif_ir: handles.clif_ir,
    })
}

#[inline]
pub(super) fn ir_to_clif_type(ty: IrType) -> Type {
    match ty {
        IrType::Int64 | IrType::Dyn => types::I64,
        IrType::Float64 => types::F64,
        IrType::Bool => types::I8,
    }
}

/// Deduplicated `.rodata` static byte/string constant pool.
pub(super) struct DataPool {
    prefix: String,
    cache: FxHashMap<Vec<u8>, DataId>,
    /// Writable 8-byte function-pointer slots for `IrOp::CallNative` (`lib\0sym` -> slot).
    native_slots: FxHashMap<String, DataId>,
    counter: u32,
}

impl DataPool {
    pub(super) fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_owned(),
            cache: FxHashMap::default(),
            native_slots: FxHashMap::default(),
            counter: 0,
        }
    }

    /// Returns the writable zero-initialized function-pointer slot for `lib::sym`.
    pub(super) fn native_slot<M: Module>(
        &mut self,
        module: &mut M,
        lib: &str,
        sym: &str,
    ) -> Result<DataId, String> {
        let key = format!("{lib}\0{sym}");
        if let Some(&id) = self.native_slots.get(&key) {
            return Ok(id);
        }
        let name = format!("pyc_ns_{}{}", self.prefix, self.counter);
        self.counter = self.counter.saturating_add(1);
        let id = module
            .declare_data(&name, Linkage::Local, true, false)
            .map_err(|e| format!("declare native slot {name}: {e}"))?;
        let mut desc = DataDescription::new();
        desc.define_zeroinit(8);
        module
            .define_data(id, &desc)
            .map_err(|e| format!("define native slot {name}: {e}"))?;
        self.native_slots.insert(key, id);
        Ok(id)
    }

    pub(super) fn intern<M: Module>(
        &mut self,
        module: &mut M,
        bytes: &[u8],
    ) -> Result<DataId, String> {
        if let Some(&id) = self.cache.get(bytes) {
            return Ok(id);
        }
        let name = format!("pyc_d_{}{}", self.prefix, self.counter);
        self.counter = self.counter.saturating_add(1);
        let id = module
            .declare_data(&name, Linkage::Local, false, false)
            .map_err(|e| format!("declare data {name}: {e}"))?;
        let mut desc = DataDescription::new();
        // Cranelift requires non-empty data; empty slices get a single 0 byte (len passed is 0).
        if bytes.is_empty() {
            desc.define(Box::from([0u8]));
        } else {
            desc.define(bytes.to_vec().into_boxed_slice());
        }
        module
            .define_data(id, &desc)
            .map_err(|e| format!("define data {name}: {e}"))?;
        self.cache.insert(bytes.to_vec(), id);
        Ok(id)
    }
}
