//! Pure-safe Cranelift AOT & JIT lowering: translates [`IrModule`] into native machine code
//! via any [`cranelift_module::Module`] (`ObjectModule` for AOT `.o`, `JITModule` for runtime `eval`/`exec`/import).

use std::fmt::Write as _;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, Function, InstBuilder, MemFlagsData, Signature, StackSlotData, StackSlotKind,
    TrapCode, Type, Value, types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{DataDescription, DataId, FuncId as ClifFuncId, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, FuncId, IrFunction, IrModule, IrOp, IrType, MathBinaryOp,
    MathUnaryOp, NativeTy, Terminator, UnaryOpKind, ValueId,
};
use pyc_rt::PyVal;
use pyc_rt::ops::{
    BINOP_ADD, BINOP_BITAND, BINOP_BITOR, BINOP_BITXOR, BINOP_DIV, BINOP_FLOORDIV, BINOP_LSHIFT,
    BINOP_MATMULT, BINOP_MOD, BINOP_MUL, BINOP_POW, BINOP_RSHIFT, BINOP_SUB, CMP_EQ, CMP_GT,
    CMP_GTE, CMP_IN, CMP_IS, CMP_ISNOT, CMP_LT, CMP_LTE, CMP_NOTEQ, CMP_NOTIN, UNARY_INVERT,
    UNARY_NEG, UNARY_NOT, UNARY_POS,
};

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

    let mut fn_ids: Vec<ClifFuncId> = Vec::with_capacity(ir_module.functions.len());
    let mut inner_fn_ids: FxHashMap<FuncId, ClifFuncId> = FxHashMap::default();
    let mut thunk_ids: FxHashMap<FuncId, ClifFuncId> = FxHashMap::default();
    let mut thunk_entries: Vec<(u32, ClifFuncId)> = Vec::new();

    for f in &ir_module.functions {
        let mut sig = module.make_signature();
        for &pt in &f.param_types {
            sig.params.push(AbiParam::new(ir_to_clif_type(pt)));
        }
        sig.returns
            .push(AbiParam::new(ir_to_clif_type(f.return_type)));
        let (sym_name, linkage) = if f.id == ir_module.entry {
            (format!("{sym_prefix}entry"), entry_linkage)
        } else {
            (format!("{sym_prefix}fn_{}", f.id.0), Linkage::Local)
        };
        let fid = module
            .declare_function(&sym_name, linkage, &sig)
            .map_err(|e| format!("declare {sym_name}: {e}"))?;
        fn_ids.push(fid);

        if has_deopt_inner(f, ir_module) {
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

        if !f.is_specialized && f.id != ir_module.entry {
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
fn ir_to_clif_type(ty: IrType) -> Type {
    match ty {
        IrType::Int64 | IrType::Dyn => types::I64,
        IrType::Float64 => types::F64,
        IrType::Bool => types::I8,
    }
}

/// Deduplicated `.rodata` static byte/string constant pool.
struct DataPool {
    prefix: String,
    cache: FxHashMap<Vec<u8>, DataId>,
    /// Writable 8-byte function-pointer slots for `IrOp::CallNative` (`lib\0sym` -> slot).
    native_slots: FxHashMap<String, DataId>,
    counter: u32,
}

impl DataPool {
    fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_owned(),
            cache: FxHashMap::default(),
            native_slots: FxHashMap::default(),
            counter: 0,
        }
    }

    /// Returns the writable zero-initialized function-pointer slot for `lib::sym`.
    fn native_slot<M: Module>(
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

    fn intern<M: Module>(&mut self, module: &mut M, bytes: &[u8]) -> Result<DataId, String> {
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

/// Imported `pyc_rt_*` and `pyc_runtime_*` C-ABI runtime function handles.
struct RuntimeSymbols {
    init: ClifFuncId,
    runtime_extra_init: ClifFuncId,
    register_fn: ClifFuncId,
    register_aot_module: ClifFuncId,
    set_main_meta: ClifFuncId,
    configure_flags: ClifFuncId,
    register_asset: ClifFuncId,
    finish: ClifFuncId,
    frame_enter: ClifFuncId,
    frame_exit: ClifFuncId,
    drain_temps: ClifFuncId,
    store_local_rc: ClifFuncId,
    inc_ref: ClifFuncId,
    dec_ref: ClifFuncId,
    box_int: ClifFuncId,
    unbox_int: ClifFuncId,
    box_float: ClifFuncId,
    unbox_float: ClifFuncId,
    box_bool: ClifFuncId,
    unbox_bool: ClifFuncId,
    const_bigint: ClifFuncId,
    const_str: ClifFuncId,
    const_bytes: ClifFuncId,
    const_complex: ClifFuncId,
    int_floordiv: ClifFuncId,
    int_mod: ClifFuncId,
    float_div: ClifFuncId,
    dyn_binop: ClifFuncId,
    dyn_inplace_binop: ClifFuncId,
    dyn_unaryop: ClifFuncId,
    dyn_cmp: ClifFuncId,
    dyn_truthy: ClifFuncId,
    load_global: ClifFuncId,
    store_global: ClifFuncId,
    del_global: ClifFuncId,
    import_module: ClifFuncId,
    import_from_attr: ClifFuncId,
    import_star: ClifFuncId,
    make_cell: ClifFuncId,
    load_cell: ClifFuncId,
    store_cell: ClifFuncId,
    load_env: ClifFuncId,
    make_func: ClifFuncId,
    call_dyn: ClifFuncId,
    call_dyn_ex: ClifFuncId,
    make_list: ClifFuncId,
    make_tuple: ClifFuncId,
    make_set: ClifFuncId,
    make_dict: ClifFuncId,
    list_append: ClifFuncId,
    list_extend: ClifFuncId,
    set_add: ClifFuncId,
    set_update: ClifFuncId,
    dict_set: ClifFuncId,
    dict_update: ClifFuncId,
    getitem: ClifFuncId,
    setitem: ClifFuncId,
    delitem: ClifFuncId,
    make_slice: ClifFuncId,
    seq_len: ClifFuncId,
    unpack_get: ClifFuncId,
    unpack_slice: ClifFuncId,
    is_sequence: ClifFuncId,
    is_mapping: ClifFuncId,
    get_iter: ClifFuncId,
    iter_next: ClifFuncId,
    prepare_class: ClifFuncId,
    make_class: ClifFuncId,
    delattr: ClifFuncId,
    format_value: ClifFuncId,
    str_concat: ClifFuncId,
    check_exc: ClifFuncId,
    get_exc: ClifFuncId,
    clear_exc: ClifFuncId,
    raise: ClifFuncId,
    raise_from: ClifFuncId,
    push_handled_exc: ClifFuncId,
    pop_handled_exc: ClifFuncId,
    exc_matches: ClifFuncId,
    exc_group_split: ClifFuncId,
    assert_fail: ClifFuncId,
    make_generator: ClifFuncId,
    gen_get_state: ClifFuncId,
    gen_set_state: ClifFuncId,
    gen_load_slot: ClifFuncId,
    gen_store_slot: ClifFuncId,
    gen_finish: ClifFuncId,
    subiter_send: ClifFuncId,
    last_stop_value: ClifFuncId,
    get_awaitable: ClifFuncId,
    signal_deopt: ClifFuncId,
    take_deopt: ClifFuncId,
    global_fn_epoch: ClifFuncId,
    type_epoch: ClifFuncId,
    tb_push: ClifFuncId,
    tb_set_line: ClifFuncId,
    tb_pop: ClifFuncId,
    tb_pop_ret: ClifFuncId,
    frame_set_local: ClifFuncId,
    i64_add_bigint: ClifFuncId,
    i64_sub_bigint: ClifFuncId,
    i64_mul_bigint: ClifFuncId,
    sum_init: ClifFuncId,
    sum_add_i64: ClifFuncId,
    sum_add_dyn: ClifFuncId,
    sum_finish: ClifFuncId,
    getattr_ic: ClifFuncId,
    setattr_ic: ClifFuncId,
    call_method_ic: ClifFuncId,
    pic_method_func_id: ClifFuncId,
    pic_method_attrs: ClifFuncId,
    list_iter_next: ClifFuncId,
    libm_sin: ClifFuncId,
    libm_cos: ClifFuncId,
    libm_tan: ClifFuncId,
    libm_exp: ClifFuncId,
    libm_log: ClifFuncId,
    libm_hypot: ClifFuncId,
    libm_pow: ClifFuncId,
    libm_fma: ClifFuncId,
    fast_len: ClifFuncId,
    fast_ord: ClifFuncId,
    fast_chr: ClifFuncId,
    isinstance_builtin: ClifFuncId,
    try_list_append: ClifFuncId,
    pin_buffer: ClifFuncId,
    pgo_init: ClifFuncId,
    pgo_record_param: ClifFuncId,
    pgo_record_branch: ClifFuncId,
    pgo_record_call: ClifFuncId,
    buf_alloc_f64: ClifFuncId,
    buf_alloc_i64: ClifFuncId,
    fused_dot_f64: ClifFuncId,
    fused_buf_eval: ClifFuncId,
    fused_buf_reduce: ClifFuncId,
    fused_buf_where: ClifFuncId,
    native_resolve: ClifFuncId,
    native_arg_i64: ClifFuncId,
    native_arg_f64: ClifFuncId,
    native_arg_ptr: ClifFuncId,
    native_ret_cstr: ClifFuncId,
}

impl RuntimeSymbols {
    fn declare<M: Module>(m: &mut M, ptr: Type) -> Result<Self, String> {
        let mut decl =
            |name: &str, params: &[Type], ret: Option<Type>| -> Result<ClifFuncId, String> {
                let mut sig = m.make_signature();
                for &t in params {
                    sig.params.push(AbiParam::new(t));
                }
                if let Some(r) = ret {
                    sig.returns.push(AbiParam::new(r));
                }
                m.declare_function(name, Linkage::Import, &sig)
                    .map_err(|e| format!("import {name}: {e}"))
            };

        let i8t = types::I8;
        let i32t = types::I32;
        let i64t = types::I64;
        let f64t = types::F64;

        Ok(Self {
            init: decl("pyc_rt_init", &[], None)?,
            runtime_extra_init: decl("pyc_runtime_init", &[], None)?,
            register_fn: decl("pyc_rt_register_fn", &[i32t, ptr], None)?,
            register_aot_module: decl(
                "pyc_rt_register_aot_module",
                &[ptr, ptr, ptr, ptr, ptr, ptr, ptr],
                None,
            )?,
            set_main_meta: decl("pyc_rt_set_main_meta", &[ptr, ptr, ptr, ptr], None)?,
            configure_flags: decl("pyc_rt_configure_flags", &[i8t, i8t, i8t, i8t], None)?,
            register_asset: decl("pyc_rt_register_asset", &[ptr, ptr, ptr, ptr], None)?,
            finish: decl("pyc_rt_finish", &[], Some(i32t))?,
            frame_enter: decl("pyc_rt_frame_enter", &[], None)?,
            frame_exit: decl("pyc_rt_frame_exit", &[i64t], None)?,
            drain_temps: decl("pyc_rt_drain_temps", &[], None)?,
            store_local_rc: decl("pyc_rt_store_local_rc", &[i64t, i64t], None)?,
            inc_ref: decl("pyc_rt_inc_ref", &[i64t], None)?,
            dec_ref: decl("pyc_rt_dec_ref", &[i64t], None)?,
            box_int: decl("pyc_rt_box_int", &[i64t], Some(i64t))?,
            unbox_int: decl("pyc_rt_unbox_int", &[i64t], Some(i64t))?,
            box_float: decl("pyc_rt_box_float", &[f64t], Some(i64t))?,
            unbox_float: decl("pyc_rt_unbox_float", &[i64t], Some(f64t))?,
            box_bool: decl("pyc_rt_box_bool", &[i8t], Some(i64t))?,
            unbox_bool: decl("pyc_rt_unbox_bool", &[i64t], Some(i8t))?,
            const_bigint: decl("pyc_rt_const_bigint", &[ptr, ptr], Some(i64t))?,
            const_str: decl("pyc_rt_const_str", &[ptr, ptr], Some(i64t))?,
            const_bytes: decl("pyc_rt_const_bytes", &[ptr, ptr], Some(i64t))?,
            const_complex: decl("pyc_rt_const_complex", &[f64t], Some(i64t))?,
            int_floordiv: decl("pyc_rt_int_floordiv", &[i64t, i64t], Some(i64t))?,
            int_mod: decl("pyc_rt_int_mod", &[i64t, i64t], Some(i64t))?,
            float_div: decl("pyc_rt_float_div", &[f64t, f64t], Some(f64t))?,
            dyn_binop: decl("pyc_rt_dyn_binop", &[i8t, i64t, i64t], Some(i64t))?,
            dyn_inplace_binop: decl("pyc_rt_dyn_inplace_binop", &[i8t, i64t, i64t], Some(i64t))?,
            dyn_unaryop: decl("pyc_rt_dyn_unaryop", &[i8t, i64t], Some(i64t))?,
            dyn_cmp: decl("pyc_rt_dyn_cmp", &[i8t, i64t, i64t], Some(i64t))?,
            dyn_truthy: decl("pyc_rt_dyn_truthy", &[i64t], Some(i8t))?,
            load_global: decl("pyc_rt_load_global", &[ptr, ptr], Some(i64t))?,
            store_global: decl("pyc_rt_store_global", &[ptr, ptr, i64t], None)?,
            del_global: decl("pyc_rt_del_global", &[ptr, ptr], None)?,
            import_module: decl("pyc_rt_import_module", &[ptr, ptr], Some(i64t))?,
            import_from_attr: decl("pyc_rt_import_from_attr", &[i64t, ptr, ptr], Some(i64t))?,
            import_star: decl("pyc_rt_import_star", &[i64t], None)?,
            make_cell: decl("pyc_rt_make_cell", &[i64t], Some(i64t))?,
            load_cell: decl("pyc_rt_load_cell", &[i64t], Some(i64t))?,
            store_cell: decl("pyc_rt_store_cell", &[i64t, i64t], None)?,
            load_env: decl("pyc_rt_load_env", &[i32t], Some(i64t))?,
            make_func: decl(
                "pyc_rt_make_func",
                &[i32t, ptr, ptr, i64t, i64t, i64t, i64t, i32t, i32t],
                Some(i64t),
            )?,
            call_dyn: decl("pyc_rt_call_dyn", &[i64t, ptr, i32t], Some(i64t))?,
            call_dyn_ex: decl("pyc_rt_call_dyn_ex", &[i64t, i64t, i64t], Some(i64t))?,
            make_list: decl("pyc_rt_make_list", &[ptr, i32t], Some(i64t))?,
            make_tuple: decl("pyc_rt_make_tuple", &[ptr, i32t], Some(i64t))?,
            make_set: decl("pyc_rt_make_set", &[ptr, i32t], Some(i64t))?,
            make_dict: decl("pyc_rt_make_dict", &[], Some(i64t))?,
            list_append: decl("pyc_rt_list_append", &[i64t, i64t], None)?,
            list_extend: decl("pyc_rt_list_extend", &[i64t, i64t], None)?,
            set_add: decl("pyc_rt_set_add", &[i64t, i64t], None)?,
            set_update: decl("pyc_rt_set_update", &[i64t, i64t], None)?,
            dict_set: decl("pyc_rt_dict_set", &[i64t, i64t, i64t], None)?,
            dict_update: decl("pyc_rt_dict_update", &[i64t, i64t], None)?,
            getitem: decl("pyc_rt_getitem", &[i64t, i64t], Some(i64t))?,
            setitem: decl("pyc_rt_setitem", &[i64t, i64t, i64t], None)?,
            delitem: decl("pyc_rt_delitem", &[i64t, i64t], None)?,
            make_slice: decl("pyc_rt_make_slice", &[i64t, i64t, i64t], Some(i64t))?,
            seq_len: decl("pyc_rt_seq_len", &[i64t], Some(i64t))?,
            unpack_get: decl("pyc_rt_unpack_get", &[i64t, i64t], Some(i64t))?,
            unpack_slice: decl("pyc_rt_unpack_slice", &[i64t, i64t, i64t], Some(i64t))?,
            is_sequence: decl("pyc_rt_is_sequence", &[i64t], Some(i8t))?,
            is_mapping: decl("pyc_rt_is_mapping", &[i64t], Some(i8t))?,
            get_iter: decl("pyc_rt_get_iter", &[i64t], Some(i64t))?,
            iter_next: decl("pyc_rt_iter_next", &[i64t], Some(i64t))?,
            prepare_class: decl("pyc_rt_prepare_class", &[ptr, ptr, i64t, i64t], Some(i64t))?,
            make_class: decl(
                "pyc_rt_make_class",
                &[ptr, ptr, i64t, i64t, i64t],
                Some(i64t),
            )?,
            delattr: decl("pyc_rt_delattr", &[i64t, ptr, ptr], None)?,
            format_value: decl("pyc_rt_format_value", &[i64t, i8t, i64t], Some(i64t))?,
            str_concat: decl("pyc_rt_str_concat", &[ptr, i32t], Some(i64t))?,
            check_exc: decl("pyc_rt_check_exc", &[], Some(i8t))?,
            get_exc: decl("pyc_rt_get_exc", &[], Some(i64t))?,
            clear_exc: decl("pyc_rt_clear_exc", &[], None)?,
            raise: decl("pyc_rt_raise", &[i8t, i64t], None)?,
            raise_from: decl("pyc_rt_raise_from", &[i64t, i64t], None)?,
            push_handled_exc: decl("pyc_rt_push_handled_exc", &[i64t], None)?,
            pop_handled_exc: decl("pyc_rt_pop_handled_exc", &[], None)?,
            exc_matches: decl("pyc_rt_exc_matches", &[i64t, i64t], Some(i8t))?,
            exc_group_split: decl("pyc_rt_exc_group_split", &[i64t, i64t], Some(i64t))?,
            assert_fail: decl("pyc_rt_assert_fail", &[i8t, i64t], None)?,
            make_generator: decl(
                "pyc_rt_make_generator",
                &[i32t, i8t, ptr, ptr, i32t, ptr, i32t],
                Some(i64t),
            )?,
            gen_get_state: decl("pyc_rt_gen_get_state", &[i64t], Some(i64t))?,
            gen_set_state: decl("pyc_rt_gen_set_state", &[i64t, i64t], None)?,
            gen_load_slot: decl("pyc_rt_gen_load_slot", &[i64t, i32t], Some(i64t))?,
            gen_store_slot: decl("pyc_rt_gen_store_slot", &[i64t, i32t, i64t], None)?,
            gen_finish: decl("pyc_rt_gen_finish", &[i64t, i64t], Some(i64t))?,
            subiter_send: decl("pyc_rt_subiter_send", &[i64t, i64t], Some(i64t))?,
            last_stop_value: decl("pyc_rt_last_stop_value", &[], Some(i64t))?,
            get_awaitable: decl("pyc_rt_get_awaitable", &[i64t], Some(i64t))?,
            signal_deopt: decl("pyc_rt_signal_deopt", &[], None)?,
            take_deopt: decl("pyc_rt_take_deopt", &[], Some(i8t))?,
            global_fn_epoch: decl("pyc_rt_global_fn_epoch", &[], Some(i64t))?,
            type_epoch: decl("pyc_rt_type_epoch", &[], Some(i64t))?,
            tb_push: decl("pyc_rt_tb_push", &[ptr, ptr, ptr, ptr, i32t, i32t], None)?,
            tb_set_line: decl("pyc_rt_tb_set_line", &[i32t], None)?,
            tb_pop: decl("pyc_rt_tb_pop", &[], None)?,
            tb_pop_ret: decl("pyc_rt_tb_pop_ret", &[i64t], None)?,
            frame_set_local: decl("pyc_rt_frame_set_local", &[ptr, ptr, i64t], None)?,
            i64_add_bigint: decl("pyc_rt_i64_add_bigint", &[i64t, i64t], Some(i64t))?,
            i64_sub_bigint: decl("pyc_rt_i64_sub_bigint", &[i64t, i64t], Some(i64t))?,
            i64_mul_bigint: decl("pyc_rt_i64_mul_bigint", &[i64t, i64t], Some(i64t))?,
            sum_init: decl("pyc_rt_sum_init", &[], Some(i64t))?,
            sum_add_i64: decl("pyc_rt_sum_add_i64", &[i64t, i64t], None)?,
            sum_add_dyn: decl("pyc_rt_sum_add_dyn", &[i64t, i64t], None)?,
            sum_finish: decl("pyc_rt_sum_finish", &[i64t], Some(i64t))?,
            getattr_ic: decl("pyc_rt_getattr_ic", &[i64t, ptr, ptr, i32t], Some(i64t))?,
            setattr_ic: decl("pyc_rt_setattr_ic", &[i64t, ptr, ptr, i64t, i32t], None)?,
            call_method_ic: decl(
                "pyc_rt_call_method_ic",
                &[i64t, ptr, ptr, ptr, i32t, i32t],
                Some(i64t),
            )?,
            pic_method_func_id: decl(
                "pyc_rt_pic_method_func_id",
                &[i64t, ptr, ptr, i32t],
                Some(i64t),
            )?,
            pic_method_attrs: decl(
                "pyc_rt_pic_method_attrs",
                &[i64t, ptr, ptr, i32t, ptr, ptr, ptr],
                Some(i64t),
            )?,
            list_iter_next: decl("pyc_rt_list_iter_next", &[i64t, i64t], Some(i64t))?,
            libm_sin: decl("pyc_rt_libm_sin", &[f64t], Some(f64t))?,
            libm_cos: decl("pyc_rt_libm_cos", &[f64t], Some(f64t))?,
            libm_tan: decl("pyc_rt_libm_tan", &[f64t], Some(f64t))?,
            libm_exp: decl("pyc_rt_libm_exp", &[f64t], Some(f64t))?,
            libm_log: decl("pyc_rt_libm_log", &[f64t], Some(f64t))?,
            libm_hypot: decl("pyc_rt_libm_hypot", &[f64t, f64t], Some(f64t))?,
            libm_pow: decl("pyc_rt_libm_pow", &[f64t, f64t], Some(f64t))?,
            libm_fma: decl("pyc_rt_libm_fma", &[f64t, f64t, f64t], Some(f64t))?,
            fast_len: decl("pyc_rt_fast_len", &[i64t], Some(i64t))?,
            fast_ord: decl("pyc_rt_fast_ord", &[i64t], Some(i64t))?,
            fast_chr: decl("pyc_rt_fast_chr", &[i64t], Some(i64t))?,
            isinstance_builtin: decl("pyc_rt_isinstance_builtin", &[i64t, i8t], Some(i64t))?,
            try_list_append: decl("pyc_rt_try_list_append", &[i64t, i64t], Some(i8t))?,
            pin_buffer: decl("pyc_rt_pin_buffer", &[i64t, i8t, i8t, ptr], Some(i64t))?,
            pgo_init: decl("pyc_rt_pgo_init", &[ptr, ptr], None)?,
            pgo_record_param: decl("pyc_rt_pgo_record_param", &[ptr, ptr, i32t, i64t], None)?,
            pgo_record_branch: decl("pyc_rt_pgo_record_branch", &[ptr, ptr, i32t, i8t], None)?,
            pgo_record_call: decl("pyc_rt_pgo_record_call", &[ptr, ptr, i32t, i64t], None)?,
            buf_alloc_f64: decl("pyc_rt_buf_alloc_f64", &[i64t], Some(i64t))?,
            buf_alloc_i64: decl("pyc_rt_buf_alloc_i64", &[i64t], Some(i64t))?,
            fused_dot_f64: decl("pyc_rt_fused_dot_f64", &[i64t, i64t], Some(i64t))?,
            fused_buf_eval: decl(
                "pyc_rt_fused_buf_eval",
                &[i8t, i64t, i64t, i64t, f64t, f64t, f64t, f64t],
                Some(i64t),
            )?,
            fused_buf_reduce: decl("pyc_rt_fused_buf_reduce", &[i8t, i64t, i64t], Some(i64t))?,
            fused_buf_where: decl(
                "pyc_rt_fused_buf_where",
                &[i8t, i64t, i64t, i64t, i64t, f64t, i64t],
                Some(i64t),
            )?,
            native_resolve: decl("pyc_rt_native_resolve", &[ptr, ptr, ptr, ptr], Some(i64t))?,
            native_arg_i64: decl("pyc_rt_native_arg_i64", &[i64t], Some(i64t))?,
            native_arg_f64: decl("pyc_rt_native_arg_f64", &[i64t], Some(f64t))?,
            native_arg_ptr: decl("pyc_rt_native_arg_ptr", &[i64t, i32t], Some(i64t))?,
            native_ret_cstr: decl("pyc_rt_native_ret_cstr", &[i64t], Some(i64t))?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_ir_function<M: Module>(
    ir_fn: &IrFunction,
    ir_module: &IrModule,
    fn_ids: &[ClifFuncId],
    inner_fn_ids: &FxHashMap<FuncId, ClifFuncId>,
    func_id_offset: u32,
    rt: &RuntimeSymbols,
    ptr_ty: Type,
    data_pool: &mut DataPool,
    obj_module: &mut M,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_dump: Option<&mut String>,
    debug_info: bool,
) -> Result<Option<crate::dwarf::DebugFuncRecord>, String> {
    let use_inner = inner_fn_ids.contains_key(&ir_fn.id);
    ctx.clear();
    let mut sig = obj_module.make_signature();
    for &pt in &ir_fn.param_types {
        sig.params.push(AbiParam::new(ir_to_clif_type(pt)));
    }
    sig.returns
        .push(AbiParam::new(ir_to_clif_type(ir_fn.return_type)));
    if use_inner {
        sig.returns.push(AbiParam::new(types::I8));
    }
    ctx.func = Function::with_name_signature(
        cranelift_codegen::ir::UserFuncName::user(0, ir_fn.id.0),
        sig,
    );

    // Pre-intern all static strings/bytes needed by this function so we don't borrow `obj_module`
    // mutably while `FunctionBuilder` holds `&mut ctx.func` — actually we CAN pass `obj_module`
    // directly because `ctx` is separate from `obj_module`!
    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    if debug_info {
        builder.set_srcloc(cranelift_codegen::ir::SourceLoc::new(
            ir_fn.source_line.max(1),
        ));
    }

    let rpo = reachable_rpo(ir_fn);
    let mut clif_blocks: FxHashMap<BlockId, cranelift_codegen::ir::Block> = FxHashMap::default();
    let mut val_map: FxHashMap<ValueId, Value> = FxHashMap::default();
    let mut val_types: FxHashMap<ValueId, IrType> = FxHashMap::default();
    for &bid in &rpo {
        let cbb = builder.create_block();
        for &(pv, pty) in &ir_fn.blocks[bid.index()].params {
            let clif_v = builder.append_block_param(cbb, ir_to_clif_type(pty));
            val_map.insert(pv, clif_v);
            val_types.insert(pv, pty);
        }
        clif_blocks.insert(bid, cbb);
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

    // Declare Cranelift variables for every local slot.
    let mut local_vars: Vec<Variable> = Vec::with_capacity(ir_fn.locals.len());
    for decl in &ir_fn.locals {
        let var = builder.declare_var(ir_to_clif_type(decl.ty));
        local_vars.push(var);
    }

    // Pre-compute proven non-zero floats (constants + dominator-tree interval proofs) for native `fdiv`!
    let nonzero_floats = pyc_ir::compute_nonzero_floats(ir_fn);

    // Cache `FuncRef`s inside this function.
    let mut func_refs: FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef> = FxHashMap::default();
    for bb in &ir_fn.blocks {
        for inst in &bb.insts {
            val_types.insert(inst.result, inst.ty);
        }
    }

    // Pure scalar functions (no heap-Dyn values anywhere) skip RC frame bookkeeping completely!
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
                            || (!ir_module.fast_i64 && tf.is_pure && tf.deopt_fallback.is_some())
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

    let rpo_pos: FxHashMap<BlockId, usize> = rpo
        .iter()
        .enumerate()
        .map(|(idx, &bid)| (bid, idx))
        .collect();
    let (live_in, safe_drain_after) = if uses_dyn {
        pyc_ir::compute_dyn_liveness(ir_fn, &rpo, &val_types)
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

    // Compute value use counts to safely fuse single-use `CheckedInt* -> SumAddDyn` and `CallDirect -> Box*`.
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    for bb in &ir_fn.blocks {
        for inst in &bb.insts {
            for_each_op_val(&inst.op, |u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
    }

    // Pure specialized functions emit hardware overflow-checked i64 ops branching to a shared cold `deopt_bb`.
    let emit_ovf_deopt = !ir_module.fast_i64
        && ir_fn.is_specialized
        && ir_fn.is_pure
        && ir_fn.deopt_fallback.is_some();
    let deopt_bb = if emit_ovf_deopt {
        Some(builder.create_block())
    } else {
        None
    };

    // Emit shadow traceback frames on non-specialized functions AND any specialized function that can raise
    // (after `eliminate_redundant_check_exc`, pure numeric kernels like `fib$i` have zero `CheckExc`/`Raise` -> 0 overhead!).
    let fn_can_raise = ir_fn.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            matches!(
                inst.op,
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
    let live_setlines: FxHashSet<ValueId> = if emit_tb && !all_lines_live {
        compute_live_setlines(ir_fn, &nonzero_floats)
    } else {
        FxHashSet::default()
    };

    let call_void_rt = |fid: ClifFuncId,
                        args: &[Value],
                        obj_mod: &mut M,
                        frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                        b: &mut FunctionBuilder<'_>| {
        let fref = *frefs
            .entry(fid)
            .or_insert_with(|| obj_mod.declare_func_in_func(fid, b.func));
        b.ins().call(fref, args);
    };

    let has_pic_preload = ir_fn.blocks.iter().any(|bb| {
        bb.insts.iter().any(|i| {
            matches!(i.op, IrOp::PicPreload(_))
                || matches!(&i.op, IrOp::PicMethodId { preload_spec, .. } if !preload_spec.is_empty())
        })
    });
    let pic_preload_slot = has_pic_preload.then(|| {
        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 32, 3))
    });

    let mut fn_params: Vec<Value> = Vec::new();

    for (rpo_idx, &bid) in rpo.iter().enumerate() {
        let cbb = clif_blocks[&bid];
        builder.switch_to_block(cbb);

        if rpo_idx == 0 {
            builder.append_block_params_for_function_params(cbb);
            fn_params = builder.block_params(cbb).to_vec();
            if emit_tb {
                let disp_name = if ir_fn.name == "__main__" {
                    "<module>"
                } else {
                    ir_fn.name.split('$').next().unwrap_or(&ir_fn.name)
                };
                let f_did = data_pool.intern(obj_module, ir_module.file_name.as_bytes())?;
                let f_gv = obj_module.declare_data_in_func(f_did, builder.func);
                let fp = builder.ins().symbol_value(ptr_ty, f_gv);
                let fl = builder
                    .ins()
                    .iconst(ptr_ty, ir_module.file_name.len() as i64);
                let n_did = data_pool.intern(obj_module, disp_name.as_bytes())?;
                let n_gv = obj_module.declare_data_in_func(n_did, builder.func);
                let np = builder.ins().symbol_value(ptr_ty, n_gv);
                let nl = builder.ins().iconst(ptr_ty, disp_name.len() as i64);
                let ln = builder
                    .ins()
                    .iconst(types::I32, i64::from(ir_fn.source_line.max(1)));
                let argc = builder
                    .ins()
                    .iconst(types::I32, ir_fn.param_types.len() as i64);
                call_void_rt(
                    rt.tb_push,
                    &[fp, fl, np, nl, ln, argc],
                    obj_module,
                    &mut func_refs,
                    &mut builder,
                );
            }
            if uses_dyn {
                call_void_rt(
                    rt.frame_enter,
                    &[],
                    obj_module,
                    &mut func_refs,
                    &mut builder,
                );
            }
            // Initialize every local variable in entry block to a safe default so all CFG paths define it.
            let none_bits = builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64);
            let zero_i64 = builder.ins().iconst(types::I64, 0);
            let zero_f64 = builder.ins().f64const(0.0);
            let zero_i8 = builder.ins().iconst(types::I8, 0);
            for (decl, &var) in ir_fn.locals.iter().zip(local_vars.iter()) {
                let init = match decl.ty {
                    IrType::Dyn => none_bits,
                    IrType::Int64 => zero_i64,
                    IrType::Float64 => zero_f64,
                    IrType::Bool => zero_i8,
                };
                builder.def_var(var, init);
            }
        }

        let bb = &ir_fn.blocks[bid.index()];
        let drain_flags = safe_drain_after.get(&bid);

        let mut inst_idx = 0usize;
        while inst_idx < bb.insts.len() {
            let inst = &bb.insts[inst_idx];

            if let IrOp::SetLine(line) = inst.op {
                if debug_info && line > 0 {
                    builder.set_srcloc(cranelift_codegen::ir::SourceLoc::new(line));
                }
                if emit_tb && (all_lines_live || live_setlines.contains(&inst.result)) {
                    let ln = builder.ins().iconst(types::I32, i64::from(line));
                    call_void_rt(
                        rt.tb_set_line,
                        &[ln],
                        obj_module,
                        &mut func_refs,
                        &mut builder,
                    );
                }
                let none_v = builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64);
                val_map.insert(inst.result, none_v);
                inst_idx += 1;
                continue;
            }

            // Fusion 1: `SumAddDyn(acc, CheckedIntAdd/Sub/Mul(a, b))` -> zero-allocation hardware overflow-checked i128 sum!
            if use_counts.get(&inst.result) == Some(&1)
                && inst_idx + 1 < bb.insts.len()
                && let IrOp::SumAddDyn(acc_v, elem_v) = bb.insts[inst_idx + 1].op
                && elem_v == inst.result
                && matches!(
                    inst.op,
                    IrOp::CheckedIntAdd(_, _)
                        | IrOp::CheckedIntSub(_, _)
                        | IrOp::CheckedIntMul(_, _)
                )
            {
                let (a, b, kind_id) = match inst.op {
                    IrOp::CheckedIntAdd(a, b) => (a, b, 0u8),
                    IrOp::CheckedIntSub(a, b) => (a, b, 1u8),
                    IrOp::CheckedIntMul(a, b) => (a, b, 2u8),
                    _ => unreachable!(),
                };
                let x = lookup_val(a, IrType::Int64, &val_map, &mut builder);
                let y = lookup_val(b, IrType::Int64, &val_map, &mut builder);
                let acc = lookup_val(acc_v, IrType::Int64, &val_map, &mut builder);
                let (res_i64, ovf) = match kind_id {
                    0 => builder.ins().sadd_overflow(x, y),
                    1 => builder.ins().ssub_overflow(x, y),
                    _ => builder.ins().smul_overflow(x, y),
                };
                let ok_bb = builder.create_block();
                let ovf_bb = builder.create_block();
                let cont_bb = builder.create_block();
                builder.ins().brif(ovf, ovf_bb, &[], ok_bb, &[]);

                builder.switch_to_block(ok_bb);
                call_void_rt(
                    rt.sum_add_i64,
                    &[acc, res_i64],
                    obj_module,
                    &mut func_refs,
                    &mut builder,
                );
                builder.ins().jump(cont_bb, &[]);

                builder.switch_to_block(ovf_bb);
                let big_fn = match kind_id {
                    0 => rt.i64_add_bigint,
                    1 => rt.i64_sub_bigint,
                    _ => rt.i64_mul_bigint,
                };
                let big_ref = *func_refs
                    .entry(big_fn)
                    .or_insert_with(|| obj_module.declare_func_in_func(big_fn, builder.func));
                let big_call = builder.ins().call(big_ref, &[x, y]);
                let big_val = builder.inst_results(big_call)[0];
                call_void_rt(
                    rt.sum_add_dyn,
                    &[acc, big_val],
                    obj_module,
                    &mut func_refs,
                    &mut builder,
                );
                builder.ins().jump(cont_bb, &[]);

                builder.switch_to_block(cont_bb);
                let none_v = builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64);
                val_map.insert(inst.result, none_v);
                val_map.insert(bb.insts[inst_idx + 1].result, none_v);
                inst_idx += 2;
                continue;
            }

            // Fusion 2: `BoxInt/BoxFloat/BoxBool(CallDirect { func, args })` -> single Dyn call site supporting
            // both PEP 509 monkey-patching to arbitrary Python return types AND overflow BigInt deopt!
            if use_counts.get(&inst.result) == Some(&1)
                && inst_idx + 1 < bb.insts.len()
                && let IrOp::CallDirect { func, args } = &inst.op
                && let Some(box_ty) = match bb.insts[inst_idx + 1].op {
                    IrOp::BoxInt(v) if v == inst.result => Some(IrType::Int64),
                    IrOp::BoxFloat(v) if v == inst.result => Some(IrType::Float64),
                    IrOp::BoxBool(v) if v == inst.result => Some(IrType::Bool),
                    _ => None,
                }
            {
                let dyn_v = emit_call_direct(
                    *func,
                    args,
                    inst.ty,
                    Some(box_ty),
                    ir_fn.id,
                    deopt_bb,
                    &val_map,
                    ir_module,
                    fn_ids,
                    inner_fn_ids,
                    rt,
                    ptr_ty,
                    data_pool,
                    obj_module,
                    &mut func_refs,
                    &mut builder,
                )?;
                val_map.insert(bb.insts[inst_idx + 1].result, dyn_v);
                inst_idx += 2;
                continue;
            }

            let v = emit_inst(
                &inst.op,
                inst.ty,
                ir_fn,
                deopt_bb,
                &fn_params,
                &local_vars,
                &val_map,
                &val_types,
                &nonzero_floats,
                ir_module,
                fn_ids,
                inner_fn_ids,
                func_id_offset,
                rt,
                ptr_ty,
                data_pool,
                obj_module,
                &mut func_refs,
                pic_preload_slot,
                &mut builder,
            )?;
            val_map.insert(inst.result, v);

            // Deterministic temporary cleanup at statement boundaries where zero Dyn SSA regs are live!
            if uses_dyn
                && drain_flags.is_some_and(|flags| flags.get(inst_idx).copied().unwrap_or(false))
            {
                let is_stmt_store = match &inst.op {
                    IrOp::StoreLocal(loc, _) => ir_fn.locals[loc.index()].ty == IrType::Dyn,
                    IrOp::StoreGlobal(_, _) | IrOp::DelGlobal(_) => true,
                    _ => false,
                };
                if is_stmt_store {
                    call_void_rt(
                        rt.drain_temps,
                        &[],
                        obj_module,
                        &mut func_refs,
                        &mut builder,
                    );
                }
            }
            inst_idx += 1;
        }

        match &bb.terminator {
            Terminator::Jump(target, args) => {
                let edge_carries_dyn = args
                    .iter()
                    .any(|&a| val_types.get(&a) == Some(&IrType::Dyn));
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
                    call_void_rt(
                        rt.drain_temps,
                        &[],
                        obj_module,
                        &mut func_refs,
                        &mut builder,
                    );
                }
                if let Some(&tbb) = clif_blocks.get(target) {
                    let target_params = &ir_fn.blocks[target.index()].params;
                    let clif_args: Vec<cranelift_codegen::ir::BlockArg> = args
                        .iter()
                        .enumerate()
                        .map(|(i, &a)| {
                            let expected = target_params.get(i).map_or(IrType::Dyn, |&(_, t)| t);
                            lookup_val(a, expected, &val_map, &mut builder).into()
                        })
                        .collect();
                    builder.ins().jump(tbb, &clif_args);
                } else {
                    builder.ins().trap(TrapCode::unwrap_user(1));
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let cv = lookup_val(*cond, IrType::Bool, &val_map, &mut builder);
                match (clif_blocks.get(then_bb), clif_blocks.get(else_bb)) {
                    (Some(&tb), Some(&eb)) => {
                        let tp = &ir_fn.blocks[then_bb.index()].params;
                        let t_args: Vec<cranelift_codegen::ir::BlockArg> = then_args
                            .iter()
                            .enumerate()
                            .map(|(i, &a)| {
                                let expected = tp.get(i).map_or(IrType::Dyn, |&(_, t)| t);
                                lookup_val(a, expected, &val_map, &mut builder).into()
                            })
                            .collect();
                        let ep = &ir_fn.blocks[else_bb.index()].params;
                        let e_args: Vec<cranelift_codegen::ir::BlockArg> = else_args
                            .iter()
                            .enumerate()
                            .map(|(i, &a)| {
                                let expected = ep.get(i).map_or(IrType::Dyn, |&(_, t)| t);
                                lookup_val(a, expected, &val_map, &mut builder).into()
                            })
                            .collect();
                        builder.ins().brif(cv, tb, &t_args, eb, &e_args);
                    }
                    _ => {
                        builder.ins().trap(TrapCode::unwrap_user(1));
                    }
                }
            }
            Terminator::Return(rv) => {
                let v = lookup_val(*rv, ir_fn.return_type, &val_map, &mut builder);
                if emit_tb {
                    let ret_boxed = match ir_fn.return_type {
                        IrType::Dyn => v,
                        IrType::Int64 => {
                            let fref = *func_refs.entry(rt.box_int).or_insert_with(|| {
                                obj_module.declare_func_in_func(rt.box_int, builder.func)
                            });
                            let call = builder.ins().call(fref, &[v]);
                            builder.inst_results(call)[0]
                        }
                        IrType::Float64 => {
                            let fref = *func_refs.entry(rt.box_float).or_insert_with(|| {
                                obj_module.declare_func_in_func(rt.box_float, builder.func)
                            });
                            let call = builder.ins().call(fref, &[v]);
                            builder.inst_results(call)[0]
                        }
                        IrType::Bool => {
                            let fref = *func_refs.entry(rt.box_bool).or_insert_with(|| {
                                obj_module.declare_func_in_func(rt.box_bool, builder.func)
                            });
                            let call = builder.ins().call(fref, &[v]);
                            builder.inst_results(call)[0]
                        }
                    };
                    call_void_rt(
                        rt.tb_pop_ret,
                        &[ret_boxed],
                        obj_module,
                        &mut func_refs,
                        &mut builder,
                    );
                }
                if uses_dyn {
                    // 1. Pin return value BEFORE releasing locals (prevents freeing returned local).
                    if ir_fn.return_type == IrType::Dyn {
                        call_void_rt(rt.inc_ref, &[v], obj_module, &mut func_refs, &mut builder);
                    }
                    // 2. Release all live Dyn local slots owned by this frame.
                    for (li, (decl, &var)) in ir_fn.locals.iter().zip(local_vars.iter()).enumerate()
                    {
                        if used_locals[li] && decl.ty == IrType::Dyn {
                            let lv = builder.use_var(var);
                            call_void_rt(
                                rt.dec_ref,
                                &[lv],
                                obj_module,
                                &mut func_refs,
                                &mut builder,
                            );
                        }
                    }
                    // 3. Transfer pre-pinned return value to caller's temp pool & release frame temps.
                    let ret_dyn = if ir_fn.return_type == IrType::Dyn {
                        v
                    } else {
                        builder
                            .ins()
                            .iconst(types::I64, PyVal::NONE.to_bits() as i64)
                    };
                    call_void_rt(
                        rt.frame_exit,
                        &[ret_dyn],
                        obj_module,
                        &mut func_refs,
                        &mut builder,
                    );
                }
                if use_inner {
                    let zero_ov = builder.ins().iconst(types::I8, 0);
                    builder.ins().return_(&[v, zero_ov]);
                } else {
                    builder.ins().return_(&[v]);
                }
            }
            Terminator::Unreachable => {
                builder.ins().trap(TrapCode::unwrap_user(1));
            }
        }
    }

    // Populate the shared cold hardware-overflow deoptimization block if created.
    if let Some(dbb) = deopt_bb {
        builder.switch_to_block(dbb);
        if !use_inner {
            call_void_rt(
                rt.signal_deopt,
                &[],
                obj_module,
                &mut func_refs,
                &mut builder,
            );
        }
        if uses_dyn {
            let none_v = builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64);
            call_void_rt(
                rt.frame_exit,
                &[none_v],
                obj_module,
                &mut func_refs,
                &mut builder,
            );
        }
        if emit_tb {
            call_void_rt(rt.tb_pop, &[], obj_module, &mut func_refs, &mut builder);
        }
        let dummy = default_clif_val(ir_fn.return_type, &mut builder);
        if use_inner {
            let one_ov = builder.ins().iconst(types::I8, 1);
            builder.ins().return_(&[dummy, one_ov]);
        } else {
            builder.ins().return_(&[dummy]);
        }
    }

    builder.seal_all_blocks();
    builder.finalize(obj_module.isa().frontend_config());

    if let Some(dump) = clif_dump {
        let _ = writeln!(dump, "; {} (f{})", ir_fn.name, ir_fn.id.0);
        let _ = writeln!(dump, "{}", ctx.func.display());
    }

    let clif_id = inner_fn_ids
        .get(&ir_fn.id)
        .copied()
        .unwrap_or_else(|| fn_ids[ir_fn.id.index()]);
    obj_module
        .define_function(clif_id, ctx)
        .map_err(|e| format!("define fn {}: {e:?}", ir_fn.name))?;

    if debug_info && let Some(code) = ctx.compiled_code() {
        let code_size = code.buffer.total_size();
        let mut line_entries = Vec::new();
        for msl in code.buffer.get_srclocs_sorted() {
            let sl = if msl.loc.is_abs() {
                msl.loc.as_abs()
            } else {
                msl.loc.relocate(ctx.func.params.base_srcloc())
            };
            if !sl.is_default() {
                let ln = sl.bits();
                if ln > 0 {
                    line_entries.push((msl.start, ln));
                }
            }
        }
        let disp_name = if ir_fn.id == ir_module.entry {
            "<module>".to_owned()
        } else {
            ir_fn.name.clone()
        };
        return Ok(Some(crate::dwarf::DebugFuncRecord {
            clif_id,
            name: disp_name,
            decl_line: ir_fn.source_line.max(1),
            code_size,
            line_entries,
        }));
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn compile_deopt_inner_wrapper<M: Module>(
    ir_fn: &IrFunction,
    wrapper_id: ClifFuncId,
    inner_id: ClifFuncId,
    rt: &RuntimeSymbols,
    obj_module: &mut M,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
) -> Result<(), String> {
    ctx.clear();
    let mut sig = obj_module.make_signature();
    for &pt in &ir_fn.param_types {
        sig.params.push(AbiParam::new(ir_to_clif_type(pt)));
    }
    sig.returns
        .push(AbiParam::new(ir_to_clif_type(ir_fn.return_type)));
    ctx.func = Function::with_name_signature(
        cranelift_codegen::ir::UserFuncName::user(2, ir_fn.id.0),
        sig,
    );
    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    let params: Vec<Value> = builder.block_params(entry).to_vec();
    let inner_ref = obj_module.declare_func_in_func(inner_id, builder.func);
    let call = builder.ins().call(inner_ref, &params);
    let results = builder.inst_results(call);
    let ret_val = results[0];
    let ov_flag = results[1];

    let ok_bb = builder.create_block();
    let deopt_bb = builder.create_block();
    builder.ins().brif(ov_flag, deopt_bb, &[], ok_bb, &[]);

    builder.switch_to_block(ok_bb);
    builder.ins().return_(&[ret_val]);

    builder.switch_to_block(deopt_bb);
    let sig_ref = obj_module.declare_func_in_func(rt.signal_deopt, builder.func);
    builder.ins().call(sig_ref, &[]);
    let dummy = default_clif_val(ir_fn.return_type, &mut builder);
    builder.ins().return_(&[dummy]);

    builder.seal_all_blocks();
    builder.finalize(obj_module.isa().frontend_config());
    obj_module
        .define_function(wrapper_id, ctx)
        .map_err(|e| format!("define wrapper {}: {e:?}", ir_fn.name))
}

#[allow(clippy::too_many_arguments)]
fn emit_call_direct<M: Module>(
    func: FuncId,
    args: &[ValueId],
    result_ty: IrType,
    fused_box: Option<IrType>,
    cur_fn_id: FuncId,
    deopt_bb: Option<cranelift_codegen::ir::Block>,
    val_map: &FxHashMap<ValueId, Value>,
    ir_module: &IrModule,
    fn_ids: &[ClifFuncId],
    inner_fn_ids: &FxHashMap<FuncId, ClifFuncId>,
    rt: &RuntimeSymbols,
    ptr_ty: Type,
    data_pool: &mut DataPool,
    obj_module: &mut M,
    func_refs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
    builder: &mut FunctionBuilder<'_>,
) -> Result<Value, String> {
    let target_fn = &ir_module.functions[func.index()];
    let target_cfid = fn_ids[func.index()];
    let target_inner_cfid = inner_fn_ids.get(&func).copied();
    let arg_vals: Vec<Value> = args
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let expected_ty = target_fn.param_types.get(i).copied().unwrap_or(IrType::Dyn);
            lookup_val(a, expected_ty, val_map, builder)
        })
        .collect();

    let call_rt = |fid: ClifFuncId,
                   cargs: &[Value],
                   obj_mod: &mut M,
                   frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                   b: &mut FunctionBuilder<'_>|
     -> Value {
        let fref = *frefs
            .entry(fid)
            .or_insert_with(|| obj_mod.declare_func_in_func(fid, b.func));
        let call = b.ins().call(fref, cargs);
        b.inst_results(call)
            .first()
            .copied()
            .unwrap_or_else(|| b.ins().iconst(types::I64, PyVal::NONE.to_bits() as i64))
    };

    let box_scalar = |v: Value,
                      ty: IrType,
                      obj_mod: &mut M,
                      frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                      b: &mut FunctionBuilder<'_>|
     -> Value {
        match ty {
            IrType::Dyn => v,
            IrType::Int64 => call_rt(rt.box_int, &[v], obj_mod, frefs, b),
            IrType::Float64 => call_rt(rt.box_float, &[v], obj_mod, frefs, b),
            IrType::Bool => call_rt(rt.box_bool, &[v], obj_mod, frefs, b),
        }
    };

    let unbox_if_needed = |v: Value,
                           ty: IrType,
                           obj_mod: &mut M,
                           frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                           b: &mut FunctionBuilder<'_>|
     -> Value {
        match ty {
            IrType::Dyn => v,
            IrType::Int64 => call_rt(rt.unbox_int, &[v], obj_mod, frefs, b),
            IrType::Float64 => call_rt(rt.unbox_float, &[v], obj_mod, frefs, b),
            IrType::Bool => call_rt(rt.unbox_bool, &[v], obj_mod, frefs, b),
        }
    };

    let is_pure_self_rec = func == cur_fn_id && ir_module.functions[cur_fn_id.index()].is_pure;

    // Fast path: direct pure self-recursive call inside `$inner` — ZERO FFI calls!
    if is_pure_self_rec
        && fused_box.is_none()
        && let (Some(inner_cfid), Some(dbb)) = (target_inner_cfid, deopt_bb)
    {
        let fref = *func_refs
            .entry(inner_cfid)
            .or_insert_with(|| obj_module.declare_func_in_func(inner_cfid, builder.func));
        let call = builder.ins().call(fref, &arg_vals);
        let results = builder.inst_results(call);
        let raw_ret = results[0];
        let ov_flag = results[1];
        let ok_bb = builder.create_block();
        builder.ins().brif(ov_flag, dbb, &[], ok_bb, &[]);
        builder.switch_to_block(ok_bb);
        return Ok(raw_ret);
    }

    let need_epoch = target_fn.global_name.is_some() && !is_pure_self_rec;
    let need_deopt = !ir_module.fast_i64 && target_fn.is_pure && target_fn.deopt_fallback.is_some();

    if !need_epoch && !need_deopt {
        let fref = *func_refs
            .entry(target_cfid)
            .or_insert_with(|| obj_module.declare_func_in_func(target_cfid, builder.func));
        let call = builder.ins().call(fref, &arg_vals);
        let raw = builder
            .inst_results(call)
            .first()
            .copied()
            .unwrap_or_else(|| default_clif_val(result_ty, builder));
        return Ok(if let Some(bty) = fused_box {
            box_scalar(raw, bty, obj_module, func_refs, builder)
        } else {
            raw
        });
    }

    let out_ir_ty = if fused_box.is_some() {
        IrType::Dyn
    } else {
        result_ty
    };
    let merge_bb = builder.create_block();
    builder.append_block_param(merge_bb, ir_to_clif_type(out_ir_ty));

    if need_epoch && let Some(ref gname) = target_fn.global_name {
        let ep = call_rt(rt.global_fn_epoch, &[], obj_module, func_refs, builder);
        let patched = builder.ins().icmp_imm_s(IntCC::NotEqual, ep, 0);
        let patch_bb = builder.create_block();
        let fast_bb = builder.create_block();
        builder.ins().brif(patched, patch_bb, &[], fast_bb, &[]);

        builder.switch_to_block(patch_bb);
        if fused_box.is_none()
            && result_ty != IrType::Dyn
            && let Some(dbb) = deopt_bb
        {
            builder.ins().jump(dbb, &[]);
        } else {
            let boxed_args: Vec<Value> = arg_vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let pty = target_fn.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                    box_scalar(v, pty, obj_module, func_refs, builder)
                })
                .collect();
            let did = data_pool.intern(obj_module, gname.as_bytes())?;
            let gv = obj_module.declare_data_in_func(did, builder.func);
            let gp = builder.ins().symbol_value(ptr_ty, gv);
            let gl = builder.ins().iconst(ptr_ty, gname.len() as i64);
            let callee = call_rt(rt.load_global, &[gp, gl], obj_module, func_refs, builder);
            let (ap, al) = if boxed_args.is_empty() {
                (
                    builder.ins().iconst(ptr_ty, 0),
                    builder.ins().iconst(types::I32, 0),
                )
            } else {
                let byte_size = u32::try_from(boxed_args.len() * 8).unwrap_or(8);
                let slot = builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    byte_size,
                    3,
                ));
                for (i, &bv) in boxed_args.iter().enumerate() {
                    let off = i32::try_from(i * 8).unwrap_or(0);
                    builder.ins().stack_store(ptr_ty, bv, slot, off);
                }
                (
                    builder.ins().stack_addr(ptr_ty, slot, 0),
                    builder
                        .ins()
                        .iconst(types::I32, i64::try_from(boxed_args.len()).unwrap_or(0)),
                )
            };
            let dyn_res = call_rt(
                rt.call_dyn,
                &[callee, ap, al],
                obj_module,
                func_refs,
                builder,
            );
            let adapted = unbox_if_needed(dyn_res, out_ir_ty, obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[adapted.into()]);
        }

        builder.switch_to_block(fast_bb);
    }

    let (raw_ret, inner_ov) = if let Some(inner_cfid) = target_inner_cfid {
        let fref = *func_refs
            .entry(inner_cfid)
            .or_insert_with(|| obj_module.declare_func_in_func(inner_cfid, builder.func));
        let call = builder.ins().call(fref, &arg_vals);
        let results = builder.inst_results(call);
        (results[0], Some(results[1]))
    } else {
        let fref = *func_refs
            .entry(target_cfid)
            .or_insert_with(|| obj_module.declare_func_in_func(target_cfid, builder.func));
        let call = builder.ins().call(fref, &arg_vals);
        let raw = builder
            .inst_results(call)
            .first()
            .copied()
            .unwrap_or_else(|| default_clif_val(result_ty, builder));
        (raw, None)
    };

    if need_deopt {
        let deopted = match inner_ov {
            Some(ov) => ov,
            None => call_rt(rt.take_deopt, &[], obj_module, func_refs, builder),
        };
        if let Some(dbb) = deopt_bb {
            let ok_bb = builder.create_block();
            builder.ins().brif(deopted, dbb, &[], ok_bb, &[]);
            builder.switch_to_block(ok_bb);
        } else if let Some(orig_id) = target_fn.deopt_fallback {
            let fallback_bb = builder.create_block();
            let ok_bb = builder.create_block();
            builder.ins().brif(deopted, fallback_bb, &[], ok_bb, &[]);

            builder.switch_to_block(fallback_bb);
            let boxed_args: Vec<Value> = arg_vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let pty = target_fn.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                    box_scalar(v, pty, obj_module, func_refs, builder)
                })
                .collect();
            let orig_cfid = fn_ids[orig_id.index()];
            let orig_ref = *func_refs
                .entry(orig_cfid)
                .or_insert_with(|| obj_module.declare_func_in_func(orig_cfid, builder.func));
            let orig_call = builder.ins().call(orig_ref, &boxed_args);
            let orig_ret = builder
                .inst_results(orig_call)
                .first()
                .copied()
                .unwrap_or_else(|| {
                    builder
                        .ins()
                        .iconst(types::I64, PyVal::NONE.to_bits() as i64)
                });
            let adapted = unbox_if_needed(orig_ret, out_ir_ty, obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[adapted.into()]);

            builder.switch_to_block(ok_bb);
        }
    }

    let final_fast = if let Some(bty) = fused_box {
        box_scalar(raw_ret, bty, obj_module, func_refs, builder)
    } else {
        raw_ret
    };
    builder.ins().jump(merge_bb, &[final_fast.into()]);
    builder.switch_to_block(merge_bb);
    Ok(builder.block_params(merge_bb)[0])
}

#[allow(clippy::too_many_arguments)]
fn emit_inst<M: Module>(
    op: &IrOp,
    result_ty: IrType,
    ir_fn: &IrFunction,
    deopt_bb: Option<cranelift_codegen::ir::Block>,
    fn_params: &[Value],
    local_vars: &[Variable],
    val_map: &FxHashMap<ValueId, Value>,
    val_types: &FxHashMap<ValueId, IrType>,
    nonzero_floats: &FxHashSet<ValueId>,
    ir_module: &IrModule,
    fn_ids: &[ClifFuncId],
    inner_fn_ids: &FxHashMap<FuncId, ClifFuncId>,
    func_id_offset: u32,
    rt: &RuntimeSymbols,
    ptr_ty: Type,
    data_pool: &mut DataPool,
    obj_module: &mut M,
    func_refs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
    pic_preload_slot: Option<cranelift_codegen::ir::StackSlot>,
    builder: &mut FunctionBuilder<'_>,
) -> Result<Value, String> {
    let get = |id: ValueId, b: &mut FunctionBuilder<'_>| -> Value {
        let ty = val_types.get(&id).copied().unwrap_or(IrType::Dyn);
        lookup_val(id, ty, val_map, b)
    };

    let call_rt = |fid: ClifFuncId,
                   args: &[Value],
                   obj_mod: &mut M,
                   frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                   b: &mut FunctionBuilder<'_>|
     -> Value {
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
    };

    let get_bytes_ptr_len = |bytes: &[u8],
                             pool: &mut DataPool,
                             obj_mod: &mut M,
                             b: &mut FunctionBuilder<'_>|
     -> Result<(Value, Value), String> {
        let did = pool.intern(obj_mod, bytes)?;
        let gv = obj_mod.declare_data_in_func(did, b.func);
        let ptr = b.ins().symbol_value(ptr_ty, gv);
        let len = b.ins().iconst(ptr_ty, bytes.len() as i64);
        Ok((ptr, len))
    };

    let pack_u64_stack = |vals: &[Value], b: &mut FunctionBuilder<'_>| -> (Value, Value) {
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
    };

    let out = match op {
        IrOp::ConstInt(n) => builder.ins().iconst(types::I64, *n),
        IrOp::ConstFloat(f) => builder.ins().f64const(*f),
        IrOp::ConstBool(b) => builder.ins().iconst(types::I8, i64::from(*b)),
        IrOp::ConstNone => builder
            .ins()
            .iconst(types::I64, PyVal::NONE.to_bits() as i64),
        IrOp::ConstBigInt(s) => {
            let (p, l) = get_bytes_ptr_len(s.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.const_bigint, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ConstStr(s) => {
            let (p, l) = get_bytes_ptr_len(s.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.const_str, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ConstBytes(bs) => {
            let (p, l) = get_bytes_ptr_len(bs, data_pool, obj_module, builder)?;
            call_rt(rt.const_bytes, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ConstComplex(im) => {
            let v = builder.ins().f64const(*im);
            call_rt(rt.const_complex, &[v], obj_module, func_refs, builder)
        }

        IrOp::Param(idx) => fn_params
            .get(*idx as usize)
            .copied()
            .unwrap_or_else(|| default_clif_val(result_ty, builder)),
        IrOp::Copy(v) => get(*v, builder),

        IrOp::BoxInt(v) => {
            let a = get(*v, builder);
            // Fast 48-bit inline NaN-boxed integer: `(a << 16) >> 16 == a`.
            let shl = builder.ins().ishl_imm_u(a, 16);
            let sext = builder.ins().sshr_imm_u(shl, 16);
            let fits = builder.ins().icmp(IntCC::Equal, sext, a);
            let fast_bb = builder.create_block();
            let slow_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I64);
            builder.ins().brif(fits, fast_bb, &[], slow_bb, &[]);

            builder.switch_to_block(fast_bb);
            let payload_mask = builder.ins().iconst(types::I64, 0x0000_FFFF_FFFF_FFFF_i64);
            let payload = builder.ins().band(a, payload_mask);
            let tag = builder
                .ins()
                .iconst(types::I64, (0xFFFA_0000_0000_0000_u64) as i64);
            let boxed = builder.ins().bor(payload, tag);
            builder.ins().jump(merge_bb, &[boxed.into()]);

            builder.switch_to_block(slow_bb);
            let slow_v = call_rt(rt.box_int, &[a], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[slow_v.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::UnboxInt(v) => {
            let a = get(*v, builder);
            let mask = builder
                .ins()
                .iconst(types::I64, (0xFFFF_0000_0000_0000_u64) as i64);
            let masked = builder.ins().band(a, mask);
            let int_tag = builder
                .ins()
                .iconst(types::I64, (0xFFFA_0000_0000_0000_u64) as i64);
            let is_inline = builder.ins().icmp(IntCC::Equal, masked, int_tag);
            let fast_bb = builder.create_block();
            let slow_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I64);
            builder.ins().brif(is_inline, fast_bb, &[], slow_bb, &[]);

            builder.switch_to_block(fast_bb);
            let shl = builder.ins().ishl_imm_u(a, 16);
            let unboxed = builder.ins().sshr_imm_u(shl, 16);
            builder.ins().jump(merge_bb, &[unboxed.into()]);

            builder.switch_to_block(slow_bb);
            let slow_v = call_rt(rt.unbox_int, &[a], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[slow_v.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::BoxFloat(v) => {
            let a = get(*v, builder);
            let is_nan = builder.ins().fcmp(FloatCC::Unordered, a, a);
            let bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), a);
            let canon_nan = builder.ins().iconst(types::I64, 0x7FF8_0000_0000_0000_i64);
            builder.ins().select(is_nan, canon_nan, bits)
        }
        IrOp::UnboxFloat(v) => {
            let a = get(*v, builder);
            let qnan = builder
                .ins()
                .iconst(types::I64, (0xFFF8_0000_0000_0000_u64) as i64);
            let masked = builder.ins().band(a, qnan);
            let is_f = builder.ins().icmp(IntCC::NotEqual, masked, qnan);
            let fast_bb = builder.create_block();
            let slow_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::F64);
            builder.ins().brif(is_f, fast_bb, &[], slow_bb, &[]);

            builder.switch_to_block(fast_bb);
            let fv = builder.ins().bitcast(types::F64, MemFlagsData::new(), a);
            builder.ins().jump(merge_bb, &[fv.into()]);

            builder.switch_to_block(slow_bb);
            let slow_v = call_rt(rt.unbox_float, &[a], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[slow_v.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::BoxBool(v) => {
            let a = get(*v, builder);
            let tv = builder
                .ins()
                .iconst(types::I64, PyVal::TRUE.to_bits() as i64);
            let fv = builder
                .ins()
                .iconst(types::I64, PyVal::FALSE.to_bits() as i64);
            builder.ins().select(a, tv, fv)
        }
        IrOp::UnboxBool(v) => {
            let a = get(*v, builder);
            let mask = builder
                .ins()
                .iconst(types::I64, (0xFFFF_FFFF_FFFF_FFFE_u64) as i64);
            let masked = builder.ins().band(a, mask);
            let false_bits = builder
                .ins()
                .iconst(types::I64, PyVal::FALSE.to_bits() as i64);
            let is_bool = builder.ins().icmp(IntCC::Equal, masked, false_bits);
            let fast_bb = builder.create_block();
            let slow_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I8);
            builder.ins().brif(is_bool, fast_bb, &[], slow_bb, &[]);

            builder.switch_to_block(fast_bb);
            let bit = builder.ins().band_imm_u(a, 1);
            let b8 = builder.ins().ireduce(types::I8, bit);
            builder.ins().jump(merge_bb, &[b8.into()]);

            builder.switch_to_block(slow_bb);
            let slow_v = call_rt(rt.unbox_bool, &[a], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[slow_v.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::IntToFloat(v) => {
            let a = get(*v, builder);
            builder.ins().fcvt_from_sint(types::F64, a)
        }

        // --- Unboxed native scalar instructions (hardware overflow-checked -> cold deopt!) ---
        IrOp::IntAdd(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            if let Some(dbb) = deopt_bb {
                let (res, ovf) = builder.ins().sadd_overflow(x, y);
                let ok_bb = builder.create_block();
                builder.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                builder.switch_to_block(ok_bb);
                res
            } else {
                builder.ins().iadd(x, y)
            }
        }
        IrOp::IntSub(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            if let Some(dbb) = deopt_bb {
                let (res, ovf) = builder.ins().ssub_overflow(x, y);
                let ok_bb = builder.create_block();
                builder.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                builder.switch_to_block(ok_bb);
                res
            } else {
                builder.ins().isub(x, y)
            }
        }
        IrOp::IntMul(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            if let Some(dbb) = deopt_bb {
                let (res, ovf) = builder.ins().smul_overflow(x, y);
                let ok_bb = builder.create_block();
                builder.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                builder.switch_to_block(ok_bb);
                res
            } else {
                builder.ins().imul(x, y)
            }
        }
        IrOp::IntFloorDiv(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.int_floordiv, &[x, y], obj_module, func_refs, builder)
        }
        IrOp::IntMod(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.int_mod, &[x, y], obj_module, func_refs, builder)
        }
        IrOp::IntBitAnd(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().band(x, y)
        }
        IrOp::IntBitOr(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().bor(x, y)
        }
        IrOp::IntBitXor(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().bxor(x, y)
        }
        IrOp::IntShl(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().ishl(x, y)
        }
        IrOp::IntShr(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().sshr(x, y)
        }
        IrOp::IntNeg(a) => {
            let x = get(*a, builder);
            if let Some(dbb) = deopt_bb {
                let is_min = builder.ins().icmp_imm_s(IntCC::Equal, x, i64::MIN);
                let ok_bb = builder.create_block();
                builder.ins().brif(is_min, dbb, &[], ok_bb, &[]);
                builder.switch_to_block(ok_bb);
            }
            builder.ins().ineg(x)
        }
        IrOp::IntInvert(a) => {
            let x = get(*a, builder);
            builder.ins().bnot(x)
        }
        IrOp::IntCmp(kind, a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            let cc = match kind {
                CmpKind::Eq => IntCC::Equal,
                CmpKind::NotEq => IntCC::NotEqual,
                CmpKind::Lt => IntCC::SignedLessThan,
                CmpKind::LtE => IntCC::SignedLessThanOrEqual,
                CmpKind::Gt => IntCC::SignedGreaterThan,
                CmpKind::GtE => IntCC::SignedGreaterThanOrEqual,
                _ => IntCC::Equal,
            };
            builder.ins().icmp(cc, x, y)
        }

        IrOp::FloatAdd(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().fadd(x, y)
        }
        IrOp::FloatSub(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().fsub(x, y)
        }
        IrOp::FloatMul(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().fmul(x, y)
        }
        IrOp::FloatDiv(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            if nonzero_floats.contains(b) {
                builder.ins().fdiv(x, y)
            } else {
                // Fast-path native `fdiv` when `y != 0.0`; cold path calls `pyc_rt_float_div` to raise ZeroDivisionError!
                let zero = builder.ins().f64const(0.0);
                let is_zero = builder.ins().fcmp(FloatCC::Equal, y, zero);
                let err_bb = builder.create_block();
                let ok_bb = builder.create_block();
                let merge_bb = builder.create_block();
                builder.append_block_param(merge_bb, types::F64);
                builder.ins().brif(is_zero, err_bb, &[], ok_bb, &[]);

                builder.switch_to_block(err_bb);
                let err_v = call_rt(rt.float_div, &[x, y], obj_module, func_refs, builder);
                builder.ins().jump(merge_bb, &[err_v.into()]);

                builder.switch_to_block(ok_bb);
                let div_v = builder.ins().fdiv(x, y);
                builder.ins().jump(merge_bb, &[div_v.into()]);

                builder.switch_to_block(merge_bb);
                builder.block_params(merge_bb)[0]
            }
        }
        IrOp::FloatNeg(a) => {
            let x = get(*a, builder);
            builder.ins().fneg(x)
        }
        IrOp::FloatSqrt(a) => {
            let x = get(*a, builder);
            builder.ins().sqrt(x)
        }
        IrOp::FloatToInt(a) => {
            let x = get(*a, builder);
            builder.ins().fcvt_to_sint(types::I64, x)
        }
        IrOp::FloatUnaryMath(op, a) => {
            let x = get(*a, builder);
            match op {
                MathUnaryOp::Fabs => builder.ins().fabs(x),
                MathUnaryOp::Floor => builder.ins().floor(x),
                MathUnaryOp::Ceil => builder.ins().ceil(x),
                MathUnaryOp::Sin => call_rt(rt.libm_sin, &[x], obj_module, func_refs, builder),
                MathUnaryOp::Cos => call_rt(rt.libm_cos, &[x], obj_module, func_refs, builder),
                MathUnaryOp::Tan => call_rt(rt.libm_tan, &[x], obj_module, func_refs, builder),
                MathUnaryOp::Exp => call_rt(rt.libm_exp, &[x], obj_module, func_refs, builder),
                MathUnaryOp::Log => call_rt(rt.libm_log, &[x], obj_module, func_refs, builder),
            }
        }
        IrOp::FloatBinaryMath(op, a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            let callee = match op {
                MathBinaryOp::Hypot => rt.libm_hypot,
                MathBinaryOp::Pow => rt.libm_pow,
            };
            call_rt(callee, &[x, y], obj_module, func_refs, builder)
        }
        IrOp::FloatFma(a, b, c) => {
            let (x, y, z) = (get(*a, builder), get(*b, builder), get(*c, builder));
            call_rt(rt.libm_fma, &[x, y, z], obj_module, func_refs, builder)
        }
        IrOp::FastLen(a) => {
            let x = get(*a, builder);
            call_rt(rt.fast_len, &[x], obj_module, func_refs, builder)
        }
        IrOp::FastOrd(a) => {
            let x = get(*a, builder);
            call_rt(rt.fast_ord, &[x], obj_module, func_refs, builder)
        }
        IrOp::FastChr(a) => {
            let x = get(*a, builder);
            call_rt(rt.fast_chr, &[x], obj_module, func_refs, builder)
        }
        IrOp::IsInstanceBuiltin(a, tag) => {
            let x = get(*a, builder);
            let t = builder.ins().iconst(types::I8, i64::from(*tag));
            call_rt(
                rt.isinstance_builtin,
                &[x, t],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::TryListAppend(list, item) => {
            let (l, v) = (get(*list, builder), get(*item, builder));
            call_rt(rt.try_list_append, &[l, v], obj_module, func_refs, builder)
        }
        IrOp::CallMethod {
            obj,
            attr,
            args,
            ic_slot,
        } => {
            static NEXT_METHOD_IC_SLOT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(16_384);
            let slot_id = if *ic_slot != 0 {
                *ic_slot
            } else {
                NEXT_METHOD_IC_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            };
            let o = get(*obj, builder);
            let (np, nl) = get_bytes_ptr_len(attr.as_bytes(), data_pool, obj_module, builder)?;
            let arg_vals: Vec<Value> = args.iter().map(|&a| get(a, builder)).collect();
            let (ap, al) = pack_u64_stack(&arg_vals, builder);
            let sv = builder.ins().iconst(types::I32, i64::from(slot_id));
            call_rt(
                rt.call_method_ic,
                &[o, np, nl, ap, al, sv],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::PicMethodId {
            obj,
            attr,
            ic_slot,
            preload_spec,
        } => {
            static NEXT_PIC_PROBE_SLOT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(24_576);
            let slot_id = if *ic_slot != 0 {
                *ic_slot
            } else {
                NEXT_PIC_PROBE_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            };
            let o = get(*obj, builder);
            let (np, nl) = get_bytes_ptr_len(attr.as_bytes(), data_pool, obj_module, builder)?;
            let sv = builder.ins().iconst(types::I32, i64::from(slot_id));
            if preload_spec.is_empty() {
                call_rt(
                    rt.pic_method_func_id,
                    &[o, np, nl, sv],
                    obj_module,
                    func_refs,
                    builder,
                )
            } else {
                let (sp, sl) =
                    get_bytes_ptr_len(preload_spec.as_bytes(), data_pool, obj_module, builder)?;
                let out_addr = if let Some(ss) = pic_preload_slot {
                    builder.ins().stack_addr(ptr_ty, ss, 0)
                } else {
                    builder.ins().iconst(ptr_ty, 0)
                };
                call_rt(
                    rt.pic_method_attrs,
                    &[o, np, nl, sv, sp, sl, out_addr],
                    obj_module,
                    func_refs,
                    builder,
                )
            }
        }
        IrOp::PicPreload(k) => {
            if let Some(ss) = pic_preload_slot {
                let off = i32::from(*k) * 8;
                builder.ins().stack_load(ptr_ty, types::I64, ss, off)
            } else {
                builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64)
            }
        }
        IrOp::FloatCmp(kind, a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            let cc = match kind {
                CmpKind::Eq => FloatCC::Equal,
                CmpKind::NotEq => FloatCC::NotEqual,
                CmpKind::Lt => FloatCC::LessThan,
                CmpKind::LtE => FloatCC::LessThanOrEqual,
                CmpKind::Gt => FloatCC::GreaterThan,
                CmpKind::GtE => FloatCC::GreaterThanOrEqual,
                _ => FloatCC::Equal,
            };
            builder.ins().fcmp(cc, x, y)
        }
        IrOp::BoolNot(a) => {
            let x = get(*a, builder);
            builder.ins().bxor_imm_u(x, 1)
        }

        // --- Dynamic operations ---
        IrOp::DynBinOp(kind, a, b) => {
            let code = builder
                .ins()
                .iconst(types::I8, i64::from(encode_binop(*kind)));
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.dyn_binop, &[code, x, y], obj_module, func_refs, builder)
        }
        IrOp::DynInplaceBinOp(kind, a, b) => {
            let code = builder
                .ins()
                .iconst(types::I8, i64::from(encode_binop(*kind)));
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(
                rt.dyn_inplace_binop,
                &[code, x, y],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::DynUnaryOp(kind, a) => {
            let code = builder
                .ins()
                .iconst(types::I8, i64::from(encode_unaryop(*kind)));
            let x = get(*a, builder);
            call_rt(rt.dyn_unaryop, &[code, x], obj_module, func_refs, builder)
        }
        IrOp::DynCmp(kind, a, b) => {
            let code = builder
                .ins()
                .iconst(types::I8, i64::from(encode_cmp(*kind)));
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.dyn_cmp, &[code, x, y], obj_module, func_refs, builder)
        }
        IrOp::DynTruthy(a) => {
            let x = get(*a, builder);
            call_rt(rt.dyn_truthy, &[x], obj_module, func_refs, builder)
        }

        // --- Variables, Globals, Imports & Cells ---
        IrOp::LoadLocal(loc) => builder.use_var(local_vars[loc.index()]),
        IrOp::StoreLocal(loc, v) => {
            let val = get(*v, builder);
            if ir_fn.locals[loc.index()].ty == IrType::Dyn {
                let old = builder.use_var(local_vars[loc.index()]);
                let tag_mask = builder.ins().iconst(types::I64, -281_474_976_710_656_i64);
                let tag_obj = builder.ins().iconst(types::I64, -1_407_374_883_553_280_i64);
                let old_m = builder.ins().band(old, tag_mask);
                let old_is_obj = builder.ins().icmp(IntCC::Equal, old_m, tag_obj);
                let new_m = builder.ins().band(val, tag_mask);
                let new_is_obj = builder.ins().icmp(IntCC::Equal, new_m, tag_obj);
                let need_rc = builder.ins().bor(old_is_obj, new_is_obj);
                let slow_bb = builder.create_block();
                let done_bb = builder.create_block();
                builder.ins().brif(need_rc, slow_bb, &[], done_bb, &[]);
                builder.switch_to_block(slow_bb);
                builder.seal_block(slow_bb);
                call_rt(
                    rt.store_local_rc,
                    &[old, val],
                    obj_module,
                    func_refs,
                    builder,
                );
                builder.ins().jump(done_bb, &[]);
                builder.switch_to_block(done_bb);
                builder.seal_block(done_bb);
            }
            builder.def_var(local_vars[loc.index()], val);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::LoadGlobal(name) => {
            let (p, l) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.load_global, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::StoreGlobal(name, v) => {
            let (p, l) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let val = get(*v, builder);
            call_rt(
                rt.store_global,
                &[p, l, val],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::DelGlobal(name) => {
            let (p, l) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.del_global, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ImportModule(name) => {
            let (p, l) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.import_module, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ImportFromAttr(mod_val, attr) => {
            let mv = get(*mod_val, builder);
            let (p, l) = get_bytes_ptr_len(attr.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(
                rt.import_from_attr,
                &[mv, p, l],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::ImportStar(mod_val) => {
            let mv = get(*mod_val, builder);
            call_rt(rt.import_star, &[mv], obj_module, func_refs, builder)
        }
        IrOp::MakeCell(v) => {
            let val = get(*v, builder);
            call_rt(rt.make_cell, &[val], obj_module, func_refs, builder)
        }
        IrOp::LoadCell(c) => {
            let cell = get(*c, builder);
            call_rt(rt.load_cell, &[cell], obj_module, func_refs, builder)
        }
        IrOp::StoreCell(c, v) => {
            let (cell, val) = (get(*c, builder), get(*v, builder));
            call_rt(rt.store_cell, &[cell, val], obj_module, func_refs, builder)
        }
        IrOp::LoadClosureEnv(idx) => {
            let i = builder.ins().iconst(types::I32, i64::from(*idx));
            call_rt(rt.load_env, &[i], obj_module, func_refs, builder)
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
            let global_fid = func.0.saturating_add(func_id_offset);
            let fid_v = builder.ins().iconst(types::I32, i64::from(global_fid));
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;

            let cap_vals: Vec<Value> = captures.iter().map(|&v| get(v, builder)).collect();
            let (cp, cl) = pack_u64_stack(&cap_vals, builder);
            let caps_list = call_rt(rt.make_list, &[cp, cl], obj_module, func_refs, builder);

            let def_vals: Vec<Value> = defaults.iter().map(|&v| get(v, builder)).collect();
            let (dp, dl) = pack_u64_stack(&def_vals, builder);
            let defs_list = call_rt(rt.make_list, &[dp, dl], obj_module, func_refs, builder);

            let kw_dict = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
            for (kname, kv) in kw_defaults {
                let (kp, kl) = get_bytes_ptr_len(kname.as_bytes(), data_pool, obj_module, builder)?;
                let kstr = call_rt(rt.const_str, &[kp, kl], obj_module, func_refs, builder);
                let val = get(*kv, builder);
                call_rt(
                    rt.dict_set,
                    &[kw_dict, kstr, val],
                    obj_module,
                    func_refs,
                    builder,
                );
            }

            let mut pname_vals = Vec::with_capacity(param_names.len());
            for pn in param_names {
                let (pp, pl) = get_bytes_ptr_len(pn.as_bytes(), data_pool, obj_module, builder)?;
                let s = call_rt(rt.const_str, &[pp, pl], obj_module, func_refs, builder);
                pname_vals.push(s);
            }
            let (pnp, pnl) = pack_u64_stack(&pname_vals, builder);
            let pnames_list = call_rt(rt.make_list, &[pnp, pnl], obj_module, func_refs, builder);

            let kwc_v = builder.ins().iconst(types::I32, i64::from(*kwonly_count));
            let flags = u32::from(*has_vararg) | (u32::from(*has_kwarg) << 1);
            let flags_v = builder.ins().iconst(types::I32, i64::from(flags));

            call_rt(
                rt.make_func,
                &[
                    fid_v,
                    np,
                    nl,
                    caps_list,
                    defs_list,
                    kw_dict,
                    pnames_list,
                    kwc_v,
                    flags_v,
                ],
                obj_module,
                func_refs,
                builder,
            )
        }

        // --- Calls ---
        IrOp::CallDirect { func, args } => emit_call_direct(
            *func,
            args,
            result_ty,
            None,
            ir_fn.id,
            deopt_bb,
            val_map,
            ir_module,
            fn_ids,
            inner_fn_ids,
            rt,
            ptr_ty,
            data_pool,
            obj_module,
            func_refs,
            builder,
        )?,
        IrOp::CallDyn {
            callee,
            args,
            kw_names,
            kw_vals,
        } => {
            let c = get(*callee, builder);
            let arg_vals: Vec<Value> = args.iter().map(|&a| get(a, builder)).collect();
            if kw_names.is_empty() {
                let (ap, al) = pack_u64_stack(&arg_vals, builder);
                call_rt(rt.call_dyn, &[c, ap, al], obj_module, func_refs, builder)
            } else {
                let (ap, al) = pack_u64_stack(&arg_vals, builder);
                let args_list = call_rt(rt.make_list, &[ap, al], obj_module, func_refs, builder);
                let kw_dict = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
                for (kn, &kv) in kw_names.iter().zip(kw_vals.iter()) {
                    let (kp, kl) =
                        get_bytes_ptr_len(kn.as_bytes(), data_pool, obj_module, builder)?;
                    let kstr = call_rt(rt.const_str, &[kp, kl], obj_module, func_refs, builder);
                    let vv = get(kv, builder);
                    call_rt(
                        rt.dict_set,
                        &[kw_dict, kstr, vv],
                        obj_module,
                        func_refs,
                        builder,
                    );
                }
                call_rt(
                    rt.call_dyn_ex,
                    &[c, args_list, kw_dict],
                    obj_module,
                    func_refs,
                    builder,
                )
            }
        }
        IrOp::CallDynEx {
            callee,
            args_list,
            kwargs_dict,
        } => {
            let (c, a, k) = (
                get(*callee, builder),
                get(*args_list, builder),
                get(*kwargs_dict, builder),
            );
            call_rt(rt.call_dyn_ex, &[c, a, k], obj_module, func_refs, builder)
        }

        // --- Containers, Indexing, Slicing & Unpacking ---
        IrOp::MakeList(vs) => {
            let vals: Vec<Value> = vs.iter().map(|&v| get(v, builder)).collect();
            let (p, l) = pack_u64_stack(&vals, builder);
            call_rt(rt.make_list, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::MakeTuple(vs) => {
            let vals: Vec<Value> = vs.iter().map(|&v| get(v, builder)).collect();
            let (p, l) = pack_u64_stack(&vals, builder);
            call_rt(rt.make_tuple, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::MakeSet(vs) => {
            let vals: Vec<Value> = vs.iter().map(|&v| get(v, builder)).collect();
            let (p, l) = pack_u64_stack(&vals, builder);
            call_rt(rt.make_set, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::MakeDict(pairs) => {
            let d = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
            for &(k, v) in pairs {
                let (kv, vv) = (get(k, builder), get(v, builder));
                call_rt(rt.dict_set, &[d, kv, vv], obj_module, func_refs, builder);
            }
            d
        }
        IrOp::ListAppend(l, v) => {
            let (a, b) = (get(*l, builder), get(*v, builder));
            call_rt(rt.list_append, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::ListExtend(l, v) => {
            let (a, b) = (get(*l, builder), get(*v, builder));
            call_rt(rt.list_extend, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::SetAdd(s, v) => {
            let (a, b) = (get(*s, builder), get(*v, builder));
            call_rt(rt.set_add, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::SetUpdate(s, v) => {
            let (a, b) = (get(*s, builder), get(*v, builder));
            call_rt(rt.set_update, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::DictSet(d, k, v) => {
            let (a, b, c) = (get(*d, builder), get(*k, builder), get(*v, builder));
            call_rt(rt.dict_set, &[a, b, c], obj_module, func_refs, builder)
        }
        IrOp::DictUpdate(d, o) => {
            let (a, b) = (get(*d, builder), get(*o, builder));
            call_rt(rt.dict_update, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::GetItem(o, k) => {
            let (a, b) = (get(*o, builder), get(*k, builder));
            call_rt(rt.getitem, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::SetItem(o, k, v) => {
            let (a, b, c) = (get(*o, builder), get(*k, builder), get(*v, builder));
            call_rt(rt.setitem, &[a, b, c], obj_module, func_refs, builder)
        }
        IrOp::DelItem(o, k) => {
            let (a, b) = (get(*o, builder), get(*k, builder));
            call_rt(rt.delitem, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::MakeSlice(lo, hi, st) => {
            let (a, b, c) = (get(*lo, builder), get(*hi, builder), get(*st, builder));
            call_rt(rt.make_slice, &[a, b, c], obj_module, func_refs, builder)
        }
        IrOp::SeqLen(v) => {
            let a = get(*v, builder);
            call_rt(rt.seq_len, &[a], obj_module, func_refs, builder)
        }
        IrOp::UnpackGet(s, idx) => {
            let a = get(*s, builder);
            let i = builder.ins().iconst(types::I64, *idx);
            call_rt(rt.unpack_get, &[a, i], obj_module, func_refs, builder)
        }
        IrOp::UnpackSlice(s, before, after) => {
            let a = get(*s, builder);
            let b = builder.ins().iconst(types::I64, *before);
            let c = builder.ins().iconst(types::I64, *after);
            call_rt(rt.unpack_slice, &[a, b, c], obj_module, func_refs, builder)
        }
        IrOp::IsSequence(v) => {
            let a = get(*v, builder);
            call_rt(rt.is_sequence, &[a], obj_module, func_refs, builder)
        }
        IrOp::IsMapping(v) => {
            let a = get(*v, builder);
            call_rt(rt.is_mapping, &[a], obj_module, func_refs, builder)
        }

        // --- Iteration ---
        IrOp::GetIter(v) => {
            let a = get(*v, builder);
            call_rt(rt.get_iter, &[a], obj_module, func_refs, builder)
        }
        IrOp::IterNext(v) => {
            let a = get(*v, builder);
            call_rt(rt.iter_next, &[a], obj_module, func_refs, builder)
        }
        IrOp::ListIterNext(lst, idx) => {
            let l = get(*lst, builder);
            let i = get(*idx, builder);
            call_rt(rt.list_iter_next, &[l, i], obj_module, func_refs, builder)
        }
        IrOp::IsStopIter(v) => {
            let a = get(*v, builder);
            let stop_c = builder
                .ins()
                .iconst(types::I64, PyVal::STOP_ITER.to_bits() as i64);
            builder.ins().icmp(IntCC::Equal, a, stop_c)
        }

        // --- Classes & Attributes ---
        IrOp::PrepareClass {
            name,
            bases,
            keywords,
        } => {
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let bvals: Vec<Value> = bases.iter().map(|&v| get(v, builder)).collect();
            let (bp, bl) = pack_u64_stack(&bvals, builder);
            let bases_list = call_rt(rt.make_list, &[bp, bl], obj_module, func_refs, builder);
            let kw_dict = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
            for (kn, kv) in keywords {
                let (kp, kl) = get_bytes_ptr_len(kn.as_bytes(), data_pool, obj_module, builder)?;
                let kstr = call_rt(rt.const_str, &[kp, kl], obj_module, func_refs, builder);
                let vv = get(*kv, builder);
                call_rt(
                    rt.dict_set,
                    &[kw_dict, kstr, vv],
                    obj_module,
                    func_refs,
                    builder,
                );
            }
            call_rt(
                rt.prepare_class,
                &[np, nl, bases_list, kw_dict],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::MakeClass {
            name,
            bases,
            dict,
            keywords,
        } => {
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let bvals: Vec<Value> = bases.iter().map(|&v| get(v, builder)).collect();
            let (bp, bl) = pack_u64_stack(&bvals, builder);
            let bases_list = call_rt(rt.make_list, &[bp, bl], obj_module, func_refs, builder);
            let dv = get(*dict, builder);
            let kw_dict = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
            for (kn, kv) in keywords {
                let (kp, kl) = get_bytes_ptr_len(kn.as_bytes(), data_pool, obj_module, builder)?;
                let kstr = call_rt(rt.const_str, &[kp, kl], obj_module, func_refs, builder);
                let vv = get(*kv, builder);
                call_rt(
                    rt.dict_set,
                    &[kw_dict, kstr, vv],
                    obj_module,
                    func_refs,
                    builder,
                );
            }
            call_rt(
                rt.make_class,
                &[np, nl, bases_list, dv, kw_dict],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::GetAttr(obj, name) => {
            static NEXT_IC_SLOT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            let slot_id = NEXT_IC_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let o = get(*obj, builder);
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let sv = builder.ins().iconst(types::I32, i64::from(slot_id));
            call_rt(
                rt.getattr_ic,
                &[o, np, nl, sv],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::SetAttr(obj, name, val) => {
            static NEXT_SET_IC_SLOT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(16_384);
            let slot_id = NEXT_SET_IC_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (o, v) = (get(*obj, builder), get(*val, builder));
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let sv = builder.ins().iconst(types::I32, i64::from(slot_id));
            call_rt(
                rt.setattr_ic,
                &[o, np, nl, v, sv],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::DelAttr(obj, name) => {
            let o = get(*obj, builder);
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.delattr, &[o, np, nl], obj_module, func_refs, builder)
        }

        // --- String Formatting ---
        IrOp::FormatValue {
            value,
            conversion,
            spec,
        } => {
            let v = get(*value, builder);
            let conv = builder.ins().iconst(types::I8, i64::from(*conversion));
            let sp = get(*spec, builder);
            call_rt(
                rt.format_value,
                &[v, conv, sp],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::StrConcat(parts) => {
            let vals: Vec<Value> = parts.iter().map(|&v| get(v, builder)).collect();
            let (p, l) = pack_u64_stack(&vals, builder);
            call_rt(rt.str_concat, &[p, l], obj_module, func_refs, builder)
        }

        // --- Exceptions ---
        IrOp::CheckExc => call_rt(rt.check_exc, &[], obj_module, func_refs, builder),
        IrOp::GetExc => call_rt(rt.get_exc, &[], obj_module, func_refs, builder),
        IrOp::ClearExc => call_rt(rt.clear_exc, &[], obj_module, func_refs, builder),
        IrOp::Raise(opt) => {
            let (flag, val) = match opt {
                Some(v) => (builder.ins().iconst(types::I8, 1), get(*v, builder)),
                None => (
                    builder.ins().iconst(types::I8, 0),
                    builder
                        .ins()
                        .iconst(types::I64, PyVal::NONE.to_bits() as i64),
                ),
            };
            call_rt(rt.raise, &[flag, val], obj_module, func_refs, builder)
        }
        IrOp::RaiseFrom(exc, cause) => {
            let (e, c) = (get(*exc, builder), get(*cause, builder));
            call_rt(rt.raise_from, &[e, c], obj_module, func_refs, builder)
        }
        IrOp::PushHandledExc(exc) => {
            let e = get(*exc, builder);
            call_rt(rt.push_handled_exc, &[e], obj_module, func_refs, builder)
        }
        IrOp::PopHandledExc => call_rt(rt.pop_handled_exc, &[], obj_module, func_refs, builder),
        IrOp::FrameSetLocal(name, val) => {
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let raw = get(*val, builder);
            let vty = val_types.get(val).copied().unwrap_or(IrType::Dyn);
            let boxed = match vty {
                IrType::Dyn => raw,
                IrType::Int64 => call_rt(rt.box_int, &[raw], obj_module, func_refs, builder),
                IrType::Float64 => call_rt(rt.box_float, &[raw], obj_module, func_refs, builder),
                IrType::Bool => call_rt(rt.box_bool, &[raw], obj_module, func_refs, builder),
            };
            call_rt(
                rt.frame_set_local,
                &[np, nl, boxed],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::ExcMatches(exc, ty) => {
            let (a, b) = (get(*exc, builder), get(*ty, builder));
            call_rt(rt.exc_matches, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::ExcGroupSplit(exc, ty) => {
            let (a, b) = (get(*exc, builder), get(*ty, builder));
            call_rt(rt.exc_group_split, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::AssertFail(opt) => {
            let (flag, val) = match opt {
                Some(v) => (builder.ins().iconst(types::I8, 1), get(*v, builder)),
                None => (
                    builder.ins().iconst(types::I8, 0),
                    builder
                        .ins()
                        .iconst(types::I64, PyVal::NONE.to_bits() as i64),
                ),
            };
            call_rt(rt.assert_fail, &[flag, val], obj_module, func_refs, builder)
        }

        // --- Generators & Coroutines (Phase 8) ---
        IrOp::MakeGenerator {
            resume_func,
            kind,
            name,
            num_slots,
            init_args,
        } => {
            let global_fid = resume_func.0.saturating_add(func_id_offset);
            let fid_v = builder.ins().iconst(types::I32, i64::from(global_fid));
            let kind_v = builder.ins().iconst(types::I8, i64::from(*kind));
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let slots_v = builder.ins().iconst(types::I32, i64::from(*num_slots));
            let vals: Vec<Value> = init_args.iter().map(|&a| get(a, builder)).collect();
            let (ap, al) = pack_u64_stack(&vals, builder);
            call_rt(
                rt.make_generator,
                &[fid_v, kind_v, np, nl, slots_v, ap, al],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::GenGetState(g) => {
            let gv = get(*g, builder);
            call_rt(rt.gen_get_state, &[gv], obj_module, func_refs, builder)
        }
        IrOp::GenSetState(g, st) => {
            let gv = get(*g, builder);
            let sv = builder.ins().iconst(types::I64, *st);
            call_rt(rt.gen_set_state, &[gv, sv], obj_module, func_refs, builder)
        }
        IrOp::GenLoadSlot(g, idx) => {
            let gv = get(*g, builder);
            let iv = builder.ins().iconst(types::I32, i64::from(*idx));
            call_rt(rt.gen_load_slot, &[gv, iv], obj_module, func_refs, builder)
        }
        IrOp::GenStoreSlot(g, idx, v) => {
            let (gv, vv) = (get(*g, builder), get(*v, builder));
            let iv = builder.ins().iconst(types::I32, i64::from(*idx));
            call_rt(
                rt.gen_store_slot,
                &[gv, iv, vv],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::GenFinish(g, rv) => {
            let (gv, val) = (get(*g, builder), get(*rv, builder));
            call_rt(rt.gen_finish, &[gv, val], obj_module, func_refs, builder)
        }
        IrOp::SubIterSend(sub, sent) => {
            let (a, b) = (get(*sub, builder), get(*sent, builder));
            call_rt(rt.subiter_send, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::LastStopValue => call_rt(rt.last_stop_value, &[], obj_module, func_refs, builder),
        IrOp::GetAwaitable(v) => {
            let a = get(*v, builder);
            call_rt(rt.get_awaitable, &[a], obj_module, func_refs, builder)
        }
        IrOp::GenSuspend { .. } => {
            return Err("unsplit GenSuspend reached Cranelift codegen".to_owned());
        }
        IrOp::SetLine(line) => {
            let emit_line = !ir_fn.is_specialized
                || ir_module.uses_tracing
                || ir_module.trace_enabled
                || ir_module.uses_frame_introspection
                || ir_fn.frame_layout.is_some()
                || ir_fn.blocks.iter().any(|bb| {
                    bb.insts.iter().any(|inst| {
                        matches!(
                            inst.op,
                            IrOp::Raise(_)
                                | IrOp::RaiseFrom(_, _)
                                | IrOp::AssertFail(_)
                                | IrOp::CheckExc
                        )
                    })
                });
            if emit_line {
                let ln = builder.ins().iconst(types::I32, i64::from(*line));
                call_rt(rt.tb_set_line, &[ln], obj_module, func_refs, builder)
            } else {
                builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64)
            }
        }
        IrOp::CheckedIntAdd(a, b) | IrOp::CheckedIntSub(a, b) | IrOp::CheckedIntMul(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            let ((res, ovf), big_fn) = match op {
                IrOp::CheckedIntAdd(_, _) => (builder.ins().sadd_overflow(x, y), rt.i64_add_bigint),
                IrOp::CheckedIntSub(_, _) => (builder.ins().ssub_overflow(x, y), rt.i64_sub_bigint),
                _ => (builder.ins().smul_overflow(x, y), rt.i64_mul_bigint),
            };
            let ok_bb = builder.create_block();
            let ovf_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I64);
            builder.ins().brif(ovf, ovf_bb, &[], ok_bb, &[]);

            builder.switch_to_block(ok_bb);
            let shl = builder.ins().ishl_imm_u(res, 16);
            let sext = builder.ins().sshr_imm_u(shl, 16);
            let fits48 = builder.ins().icmp(IntCC::Equal, sext, res);
            let box_fast = builder.create_block();
            let box_slow = builder.create_block();
            builder.ins().brif(fits48, box_fast, &[], box_slow, &[]);

            builder.switch_to_block(box_fast);
            let payload_mask = builder.ins().iconst(types::I64, 0x0000_FFFF_FFFF_FFFF_i64);
            let payload = builder.ins().band(res, payload_mask);
            let tag = builder
                .ins()
                .iconst(types::I64, (0xFFFA_0000_0000_0000_u64) as i64);
            let boxed_inline = builder.ins().bor(payload, tag);
            builder.ins().jump(merge_bb, &[boxed_inline.into()]);

            builder.switch_to_block(box_slow);
            let boxed_slow = call_rt(rt.box_int, &[res], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[boxed_slow.into()]);

            builder.switch_to_block(ovf_bb);
            let big = call_rt(big_fn, &[x, y], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[big.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::SumInit => call_rt(rt.sum_init, &[], obj_module, func_refs, builder),
        IrOp::SumAddI64(acc, val) => {
            let (a, v) = (get(*acc, builder), get(*val, builder));
            call_rt(rt.sum_add_i64, &[a, v], obj_module, func_refs, builder)
        }
        IrOp::SumAddDyn(acc, val) => {
            let (a, v) = (get(*acc, builder), get(*val, builder));
            call_rt(rt.sum_add_dyn, &[a, v], obj_module, func_refs, builder)
        }
        IrOp::SumFinish(acc) => {
            let a = get(*acc, builder);
            call_rt(rt.sum_finish, &[a], obj_module, func_refs, builder)
        }
        IrOp::CheckGlobalEpoch => {
            let ep = call_rt(rt.global_fn_epoch, &[], obj_module, func_refs, builder);
            builder.ins().icmp_imm_s(IntCC::Equal, ep, 0)
        }
        IrOp::CheckTypeEpoch => {
            let ep = call_rt(rt.type_epoch, &[], obj_module, func_refs, builder);
            builder.ins().icmp_imm_s(IntCC::Equal, ep, 0)
        }
        IrOp::PinBuffer {
            container,
            kind,
            writable,
            len_local,
        } => {
            let c = get(*container, builder);
            let kv = builder.ins().iconst(types::I8, i64::from(*kind));
            let wv = builder.ins().iconst(types::I8, i64::from(*writable));
            let len_slot = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
            let len_addr = builder.ins().stack_addr(ptr_ty, len_slot, 0);
            let raw_ptr = call_rt(
                rt.pin_buffer,
                &[c, kv, wv, len_addr],
                obj_module,
                func_refs,
                builder,
            );
            let elem_len = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), len_addr, 0);
            if let Some(&lvar) = local_vars.get(len_local.index()) {
                builder.def_var(lvar, elem_len);
            }
            raw_ptr
        }
        IrOp::BufLoadBool(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let addr = builder.ins().iadd(p, i);
            let b = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), addr, 0);
            builder.ins().icmp_imm_s(IntCC::NotEqual, b, 0)
        }
        IrOp::BufLoadI64(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let off = builder.ins().ishl_imm_u(i, 3);
            let addr = builder.ins().iadd(p, off);
            builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), addr, 0)
        }
        IrOp::BufLoadF64(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let off = builder.ins().ishl_imm_u(i, 3);
            let addr = builder.ins().iadd(p, off);
            builder
                .ins()
                .load(types::F64, MemFlagsData::trusted(), addr, 0)
        }
        IrOp::BufLoadU8(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let addr = builder.ins().iadd(p, i);
            let b = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), addr, 0);
            builder.ins().uextend(types::I64, b)
        }
        IrOp::BufLoadI32(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let off = builder.ins().ishl_imm_u(i, 2);
            let addr = builder.ins().iadd(p, off);
            let v = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), addr, 0);
            builder.ins().sextend(types::I64, v)
        }
        IrOp::BufLoadF32(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let off = builder.ins().ishl_imm_u(i, 2);
            let addr = builder.ins().iadd(p, off);
            let v = builder
                .ins()
                .load(types::F32, MemFlagsData::trusted(), addr, 0);
            builder.ins().fpromote(types::F64, v)
        }
        IrOp::BufStoreBool(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let addr = builder.ins().iadd(p, i);
            builder.ins().store(MemFlagsData::trusted(), v, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreI64(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let off = builder.ins().ishl_imm_u(i, 3);
            let addr = builder.ins().iadd(p, off);
            builder.ins().store(MemFlagsData::trusted(), v, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreF64(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let off = builder.ins().ishl_imm_u(i, 3);
            let addr = builder.ins().iadd(p, off);
            builder.ins().store(MemFlagsData::trusted(), v, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreU8(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let addr = builder.ins().iadd(p, i);
            let b = builder.ins().ireduce(types::I8, v);
            builder.ins().store(MemFlagsData::trusted(), b, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreI32(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let off = builder.ins().ishl_imm_u(i, 2);
            let addr = builder.ins().iadd(p, off);
            let w = builder.ins().ireduce(types::I32, v);
            builder.ins().store(MemFlagsData::trusted(), w, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreF32(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let off = builder.ins().ishl_imm_u(i, 2);
            let addr = builder.ins().iadd(p, off);
            let f = builder.ins().fdemote(types::F32, v);
            builder.ins().store(MemFlagsData::trusted(), f, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::IsInt(val) => {
            let bits = get(*val, builder);
            let tag_mask = builder
                .ins()
                .iconst(types::I64, 0xFFFF_0000_0000_0000u64 as i64);
            let int_tag = builder
                .ins()
                .iconst(types::I64, 0xFFFA_0000_0000_0000u64 as i64);
            let masked = builder.ins().band(bits, tag_mask);
            builder.ins().icmp(IntCC::Equal, masked, int_tag)
        }
        IrOp::IsFloat(val) => {
            let bits = get(*val, builder);
            let qnan = builder
                .ins()
                .iconst(types::I64, 0xFFF8_0000_0000_0000u64 as i64);
            let masked = builder.ins().band(bits, qnan);
            builder.ins().icmp(IntCC::NotEqual, masked, qnan)
        }
        IrOp::IsBool(val) => {
            let bits = get(*val, builder);
            let tag_mask = builder
                .ins()
                .iconst(types::I64, 0xFFFF_0000_0000_0000u64 as i64);
            let bool_tag = builder
                .ins()
                .iconst(types::I64, 0xFFF9_0000_0000_0000u64 as i64);
            let masked = builder.ins().band(bits, tag_mask);
            builder.ins().icmp(IntCC::Equal, masked, bool_tag)
        }
        IrOp::ValEqBits(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().icmp(IntCC::Equal, x, y)
        }
        IrOp::PgoInit(path) => {
            let (p, l) = get_bytes_ptr_len(path.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.pgo_init, &[p, l], obj_module, func_refs, builder);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::PgoRecordParam {
            fn_name,
            param_idx,
            val,
        } => {
            let (p, l) = get_bytes_ptr_len(fn_name.as_bytes(), data_pool, obj_module, builder)?;
            let idx = builder.ins().iconst(types::I32, i64::from(*param_idx));
            let v = get(*val, builder);
            call_rt(
                rt.pgo_record_param,
                &[p, l, idx, v],
                obj_module,
                func_refs,
                builder,
            );
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::PgoRecordBranch {
            fn_name,
            site_id,
            taken,
        } => {
            let (p, l) = get_bytes_ptr_len(fn_name.as_bytes(), data_pool, obj_module, builder)?;
            let sid = builder.ins().iconst(types::I32, i64::from(*site_id));
            let t = get(*taken, builder);
            call_rt(
                rt.pgo_record_branch,
                &[p, l, sid, t],
                obj_module,
                func_refs,
                builder,
            );
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::PgoRecordCall {
            fn_name,
            site_id,
            callee,
        } => {
            let (p, l) = get_bytes_ptr_len(fn_name.as_bytes(), data_pool, obj_module, builder)?;
            let sid = builder.ins().iconst(types::I32, i64::from(*site_id));
            let c = get(*callee, builder);
            call_rt(
                rt.pgo_record_call,
                &[p, l, sid, c],
                obj_module,
                func_refs,
                builder,
            );
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufAllocF64(len) => {
            let n = get(*len, builder);
            call_rt(rt.buf_alloc_f64, &[n], obj_module, func_refs, builder)
        }
        IrOp::BufAllocI64(len) => {
            let n = get(*len, builder);
            call_rt(rt.buf_alloc_i64, &[n], obj_module, func_refs, builder)
        }
        IrOp::CallNative {
            lib,
            sym,
            params,
            ret,
            args,
        } => {
            let clif_ty = |t: NativeTy| -> Type {
                match t {
                    NativeTy::Bool | NativeTy::I8 | NativeTy::U8 => types::I8,
                    NativeTy::I16 | NativeTy::U16 => types::I16,
                    NativeTy::I32 | NativeTy::U32 => types::I32,
                    NativeTy::F32 => types::F32,
                    NativeTy::F64 => types::F64,
                    _ => types::I64,
                }
            };
            // 1. Convert every argument to its C ABI register value.
            let mut need_exc_check = false;
            let mut call_args: Vec<Value> = Vec::with_capacity(args.len());
            for (i, &a) in args.iter().enumerate() {
                let pty = params.get(i).copied().unwrap_or(NativeTy::I64);
                let aty = val_types.get(&a).copied().unwrap_or(IrType::Dyn);
                let raw = get(a, builder);
                // Boxes scalar-typed values so checked helpers can validate/convert them.
                let boxed =
                    |raw: Value,
                     aty: IrType,
                     obj_module: &mut M,
                     func_refs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                     builder: &mut FunctionBuilder<'_>|
                     -> Value {
                        match aty {
                            IrType::Int64 => {
                                call_rt(rt.box_int, &[raw], obj_module, func_refs, builder)
                            }
                            IrType::Float64 => {
                                call_rt(rt.box_float, &[raw], obj_module, func_refs, builder)
                            }
                            IrType::Bool => {
                                let wide = builder.ins().uextend(types::I64, raw);
                                call_rt(rt.box_bool, &[wide], obj_module, func_refs, builder)
                            }
                            IrType::Dyn => raw,
                        }
                    };
                let v = if pty.is_int_class() {
                    let wide = match aty {
                        IrType::Int64 => raw,
                        IrType::Bool => builder.ins().uextend(types::I64, raw),
                        _ => {
                            need_exc_check = true;
                            let bx = boxed(raw, aty, obj_module, func_refs, builder);
                            call_rt(rt.native_arg_i64, &[bx], obj_module, func_refs, builder)
                        }
                    };
                    match pty {
                        NativeTy::Bool => builder.ins().icmp_imm_s(IntCC::NotEqual, wide, 0),
                        NativeTy::I8 | NativeTy::U8 => builder.ins().ireduce(types::I8, wide),
                        NativeTy::I16 | NativeTy::U16 => builder.ins().ireduce(types::I16, wide),
                        NativeTy::I32 | NativeTy::U32 => builder.ins().ireduce(types::I32, wide),
                        _ => wide,
                    }
                } else if matches!(pty, NativeTy::F32 | NativeTy::F64) {
                    let wide = match aty {
                        IrType::Float64 => raw,
                        IrType::Int64 => builder.ins().fcvt_from_sint(types::F64, raw),
                        _ => {
                            need_exc_check = true;
                            let bx = boxed(raw, aty, obj_module, func_refs, builder);
                            call_rt(rt.native_arg_f64, &[bx], obj_module, func_refs, builder)
                        }
                    };
                    if pty == NativeTy::F32 {
                        builder.ins().fdemote(types::F32, wide)
                    } else {
                        wide
                    }
                } else {
                    need_exc_check = true;
                    let bx = boxed(raw, aty, obj_module, func_refs, builder);
                    let code = builder.ins().iconst(types::I32, i64::from(pty.code()));
                    call_rt(
                        rt.native_arg_ptr,
                        &[bx, code],
                        obj_module,
                        func_refs,
                        builder,
                    )
                };
                call_args.push(v);
            }

            let res_ty = match ret.result_ir_type() {
                IrType::Float64 => types::F64,
                IrType::Bool => types::I8,
                _ => types::I64,
            };
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, res_ty);
            let skip_bb = builder.create_block();
            let call_bb = builder.create_block();
            let have_bb = builder.create_block();
            builder.append_block_param(have_bb, types::I64);
            let resolve_bb = builder.create_block();

            // 2. Abort the call (leaving the pending `TypeError`) when any conversion failed.
            if need_exc_check {
                let pending = call_rt(rt.check_exc, &[], obj_module, func_refs, builder);
                builder.ins().brif(pending, skip_bb, &[], call_bb, &[]);
            } else {
                builder.ins().jump(call_bb, &[]);
            }

            // 3. Load the cached function pointer; resolve through `dlopen`/`dlsym` on first use.
            builder.switch_to_block(call_bb);
            let slot_id = data_pool.native_slot(obj_module, lib, sym)?;
            let slot_gv = obj_module.declare_data_in_func(slot_id, builder.func);
            let slot_addr = builder.ins().symbol_value(ptr_ty, slot_gv);
            let cached = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), slot_addr, 0);
            builder
                .ins()
                .brif(cached, have_bb, &[cached.into()], resolve_bb, &[]);

            builder.switch_to_block(resolve_bb);
            let (lp, ll) = get_bytes_ptr_len(lib.as_bytes(), data_pool, obj_module, builder)?;
            let (sp, sl) = get_bytes_ptr_len(sym.as_bytes(), data_pool, obj_module, builder)?;
            let resolved = call_rt(
                rt.native_resolve,
                &[lp, ll, sp, sl],
                obj_module,
                func_refs,
                builder,
            );
            let slot_addr2 = builder.ins().symbol_value(ptr_ty, slot_gv);
            builder
                .ins()
                .store(MemFlagsData::trusted(), resolved, slot_addr2, 0);
            builder
                .ins()
                .brif(resolved, have_bb, &[resolved.into()], skip_bb, &[]);

            // 4. Direct indirect call through the System V ABI with unboxed register arguments.
            builder.switch_to_block(have_bb);
            let fn_ptr = builder.block_params(have_bb)[0];
            let mut sig = Signature::new(builder.func.signature.call_conv);
            for &t in params {
                let ap = AbiParam::new(clif_ty(t));
                sig.params.push(match t {
                    NativeTy::I8 | NativeTy::I16 => ap.sext(),
                    NativeTy::U8 | NativeTy::U16 | NativeTy::Bool => ap.uext(),
                    _ => ap,
                });
            }
            if *ret != NativeTy::Void {
                let rty = match ret {
                    NativeTy::CStr | NativeTy::Ptr => types::I64,
                    other => clif_ty(*other),
                };
                sig.returns.push(AbiParam::new(rty));
            }
            let sig_ref = builder.import_signature(sig);
            let call = builder.ins().call_indirect(sig_ref, fn_ptr, &call_args);
            let raw_ret = builder.inst_results(call).first().copied();
            let native_result = match (ret, raw_ret) {
                (NativeTy::Void, _) | (_, None) => builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64),
                (NativeTy::Bool, Some(r)) => builder.ins().icmp_imm_s(IntCC::NotEqual, r, 0),
                (NativeTy::I8, Some(r)) => builder.ins().sextend(types::I64, r),
                (NativeTy::I16, Some(r)) => builder.ins().sextend(types::I64, r),
                (NativeTy::I32, Some(r)) => builder.ins().sextend(types::I64, r),
                (NativeTy::U8 | NativeTy::U16 | NativeTy::U32, Some(r)) => {
                    builder.ins().uextend(types::I64, r)
                }
                (NativeTy::F32, Some(r)) => builder.ins().fpromote(types::F64, r),
                (NativeTy::CStr, Some(r)) => {
                    call_rt(rt.native_ret_cstr, &[r], obj_module, func_refs, builder)
                }
                (_, Some(r)) => r,
            };
            builder.ins().jump(merge_bb, &[native_result.into()]);

            // 5. Failure path: neutral zero result (`CheckExc` observes the pending exception).
            builder.switch_to_block(skip_bb);
            let zero = if res_ty == types::F64 {
                builder.ins().f64const(0.0)
            } else if res_ty == types::I8 {
                builder.ins().iconst(types::I8, 0)
            } else {
                builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64)
            };
            builder.ins().jump(merge_bb, &[zero.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::FusedDotF64(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.fused_dot_f64, &[x, y], obj_module, func_refs, builder)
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
            let tv = builder.ins().iconst(types::I8, i64::from(*op_tag));
            let (va, vb, vc) = (get(*a, builder), get(*b, builder), get(*c, builder));
            let fs0 = builder.ins().f64const(*s0);
            let fs1 = builder.ins().f64const(*s1);
            let fs2 = builder.ins().f64const(*s2);
            let fb = builder.ins().f64const(*bias);
            call_rt(
                rt.fused_buf_eval,
                &[tv, va, vb, vc, fs0, fs1, fs2, fb],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::FusedBufReduce { op_tag, a, b } => {
            let tv = builder.ins().iconst(types::I8, i64::from(*op_tag));
            let (va, vb) = (get(*a, builder), get(*b, builder));
            call_rt(
                rt.fused_buf_reduce,
                &[tv, va, vb],
                obj_module,
                func_refs,
                builder,
            )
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
            let tv = builder.ins().iconst(types::I8, i64::from(*cmp_tag));
            let (va, vb, vx, vy, vlim) = (
                get(*a, builder),
                get(*b, builder),
                get(*x, builder),
                get(*y, builder),
                get(*limit, builder),
            );
            let fth = builder.ins().f64const(*thresh);
            call_rt(
                rt.fused_buf_where,
                &[tv, va, vb, vx, vy, fth, vlim],
                obj_module,
                func_refs,
                builder,
            )
        }
    };

    Ok(out)
}

fn compile_thunk<M: Module>(
    ir_fn: &IrFunction,
    target_fn: ClifFuncId,
    thunk_id: ClifFuncId,
    ptr_ty: Type,
    obj_module: &mut M,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
) -> Result<(), String> {
    ctx.clear();
    let mut sig = obj_module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I64));
    ctx.func = Function::with_name_signature(
        cranelift_codegen::ir::UserFuncName::user(1, ir_fn.id.0),
        sig,
    );

    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let bb = builder.create_block();
    builder.append_block_params_for_function_params(bb);
    builder.switch_to_block(bb);
    builder.seal_block(bb);

    let args_ptr = builder.block_params(bb)[0];
    let mut call_args = Vec::with_capacity(ir_fn.param_types.len());
    for i in 0..ir_fn.param_types.len() {
        let offset = i32::try_from(i * 8).unwrap_or(0);
        let v = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), args_ptr, offset);
        call_args.push(v);
    }

    let fref = obj_module.declare_func_in_func(target_fn, builder.func);
    let call = builder.ins().call(fref, &call_args);
    let ret = builder.inst_results(call)[0];
    builder.ins().return_(&[ret]);
    builder.finalize(obj_module.isa().frontend_config());

    obj_module
        .define_function(thunk_id, ctx)
        .map_err(|e| format!("define thunk {}: {e:?}", ir_fn.name))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compile_main(
    entry_fn: ClifFuncId,
    thunk_entries: &[(u32, ClifFuncId)],
    main_file: &str,
    main_pkg: &str,
    sub_modules: &[AotModuleSpec],
    flags: &RuntimeStartupFlags,
    assets: &[BundledAsset],
    rt: &RuntimeSymbols,
    ptr_ty: Type,
    data_pool: &mut DataPool,
    obj_module: &mut ObjectModule,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
) -> Result<(), String> {
    // Pre-declare external symbols for all AOT-linked sub-modules.
    let mut sub_decls: Vec<(&AotModuleSpec, ClifFuncId, ClifFuncId)> =
        Vec::with_capacity(sub_modules.len());
    for spec in sub_modules {
        let reg_name = format!("{}register_thunks", spec.sym_prefix);
        let reg_sig = obj_module.make_signature();
        let reg_id = obj_module
            .declare_function(&reg_name, Linkage::Import, &reg_sig)
            .map_err(|e| format!("import {reg_name}: {e}"))?;

        let entry_name = format!("{}entry", spec.sym_prefix);
        let mut entry_sig = obj_module.make_signature();
        entry_sig.returns.push(AbiParam::new(types::I64));
        let entry_id = obj_module
            .declare_function(&entry_name, Linkage::Import, &entry_sig)
            .map_err(|e| format!("import {entry_name}: {e}"))?;
        sub_decls.push((spec, reg_id, entry_id));
    }

    let mut sig = obj_module.make_signature();
    sig.returns.push(AbiParam::new(types::I32));
    let main_id = obj_module
        .declare_function("main", Linkage::Export, &sig)
        .map_err(|e| format!("declare main: {e}"))?;

    ctx.clear();
    ctx.func = Function::with_name_signature(cranelift_codegen::ir::UserFuncName::user(2, 0), sig);

    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let bb = builder.create_block();
    builder.switch_to_block(bb);
    builder.seal_block(bb);

    let intern_bytes = |bytes: &[u8],
                        pool: &mut DataPool,
                        om: &mut ObjectModule,
                        b: &mut FunctionBuilder<'_>|
     -> Result<(Value, Value), String> {
        let did = pool.intern(om, bytes)?;
        let gv = om.declare_data_in_func(did, b.func);
        let ptr = b.ins().symbol_value(ptr_ty, gv);
        let len = b.ins().iconst(ptr_ty, bytes.len() as i64);
        Ok((ptr, len))
    };

    // 1. Initialize core runtime (`pyc_rt_init`), apply startup flags, and initialize subsystems.
    let init_ref = obj_module.declare_func_in_func(rt.init, builder.func);
    builder.ins().call(init_ref, &[]);
    if flags.optimize != 0 || flags.isolated || flags.unbuffered || flags.frozen {
        let cfg_ref = obj_module.declare_func_in_func(rt.configure_flags, builder.func);
        let opt_v = builder.ins().iconst(types::I8, i64::from(flags.optimize));
        let iso_v = builder
            .ins()
            .iconst(types::I8, i64::from(u8::from(flags.isolated)));
        let unb_v = builder
            .ins()
            .iconst(types::I8, i64::from(u8::from(flags.unbuffered)));
        let frz_v = builder
            .ins()
            .iconst(types::I8, i64::from(u8::from(flags.frozen)));
        builder.ins().call(cfg_ref, &[opt_v, iso_v, unb_v, frz_v]);
    }
    let extra_init_ref = obj_module.declare_func_in_func(rt.runtime_extra_init, builder.func);
    builder.ins().call(extra_init_ref, &[]);

    // 1b. Register any static assets bundled via `pyc bundle`.
    if !assets.is_empty() {
        let asset_ref = obj_module.declare_func_in_func(rt.register_asset, builder.func);
        for asset in assets {
            let (np, nl) =
                intern_bytes(asset.name.as_bytes(), data_pool, obj_module, &mut builder)?;
            let (dp, dl) = intern_bytes(&asset.bytes, data_pool, obj_module, &mut builder)?;
            builder.ins().call(asset_ref, &[np, nl, dp, dl]);
        }
    }

    // 2. Set `__main__` metadata (`__file__`, `__package__`, script dir in `sys.path`).
    if !main_file.is_empty() || !main_pkg.is_empty() {
        let (fp, fl) = intern_bytes(main_file.as_bytes(), data_pool, obj_module, &mut builder)?;
        let (pp, pl) = intern_bytes(main_pkg.as_bytes(), data_pool, obj_module, &mut builder)?;
        let meta_ref = obj_module.declare_func_in_func(rt.set_main_meta, builder.func);
        builder.ins().call(meta_ref, &[fp, fl, pp, pl]);
    }

    // 3. Register `__main__` function thunks.
    let reg_ref = obj_module.declare_func_in_func(rt.register_fn, builder.func);
    for &(global_fid, tid) in thunk_entries {
        let tref = obj_module.declare_func_in_func(tid, builder.func);
        let taddr = builder.ins().func_addr(ptr_ty, tref);
        let fid_v = builder.ins().iconst(types::I32, i64::from(global_fid));
        builder.ins().call(reg_ref, &[fid_v, taddr]);
    }

    // 4. Register all AOT-linked sub-modules and their thunks.
    if !sub_decls.is_empty() {
        let reg_mod_ref = obj_module.declare_func_in_func(rt.register_aot_module, builder.func);
        for (spec, reg_id, entry_id) in sub_decls {
            let sub_reg_ref = obj_module.declare_func_in_func(reg_id, builder.func);
            builder.ins().call(sub_reg_ref, &[]);

            let (np, nl) = intern_bytes(
                spec.module_name.as_bytes(),
                data_pool,
                obj_module,
                &mut builder,
            )?;
            let (fp, fl) = intern_bytes(
                spec.file_path.as_bytes(),
                data_pool,
                obj_module,
                &mut builder,
            )?;
            let (pp, pl) =
                intern_bytes(spec.package.as_bytes(), data_pool, obj_module, &mut builder)?;
            let sub_entry_ref = obj_module.declare_func_in_func(entry_id, builder.func);
            let entry_addr = builder.ins().func_addr(ptr_ty, sub_entry_ref);
            builder
                .ins()
                .call(reg_mod_ref, &[np, nl, fp, fl, pp, pl, entry_addr]);
        }
    }

    // 5. Execute Python module `__main__`.
    let entry_ref = obj_module.declare_func_in_func(entry_fn, builder.func);
    builder.ins().call(entry_ref, &[]);

    // 6. Flush stdout / print unhandled exception and return exit code (0 or 1).
    let fin_ref = obj_module.declare_func_in_func(rt.finish, builder.func);
    let call = builder.ins().call(fin_ref, &[]);
    let exit_code = builder.inst_results(call)[0];
    builder.ins().return_(&[exit_code]);
    builder.finalize(obj_module.isa().frontend_config());

    obj_module
        .define_function(main_id, ctx)
        .map_err(|e| format!("define main: {e:?}"))?;
    Ok(())
}

fn lookup_val(
    id: ValueId,
    ty: IrType,
    val_map: &FxHashMap<ValueId, Value>,
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    val_map
        .get(&id)
        .copied()
        .unwrap_or_else(|| default_clif_val(ty, builder))
}

fn default_clif_val(ty: IrType, builder: &mut FunctionBuilder<'_>) -> Value {
    match ty {
        IrType::Dyn => builder
            .ins()
            .iconst(types::I64, PyVal::NONE.to_bits() as i64),
        IrType::Int64 => builder.ins().iconst(types::I64, 0),
        IrType::Float64 => builder.ins().f64const(0.0),
        IrType::Bool => builder.ins().iconst(types::I8, 0),
    }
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

fn for_each_op_val(op: &IrOp, f: impl FnMut(ValueId)) {
    op.for_each_use(f);
}

/// Backward liveness analysis for `IrOp::SetLine`: returns the set of `SetLine` result `ValueId`s
/// that can reach an exception-raising or call instruction before another `SetLine` or `Return`.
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
            | IrOp::PicPreload(_)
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
