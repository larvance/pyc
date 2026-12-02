//! Cranelift dynamic thunks, C `main()` driver, CFG/liveness utilities, and opcode encoders.

use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, Type, Value, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{FuncId as ClifFuncId, Linkage, Module};
use cranelift_object::ObjectModule;
use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrOp, IrType, Terminator, UnaryOpKind, ValueId,
};
use pyc_rt::PyVal;
use pyc_rt::ops::{
    BINOP_ADD, BINOP_BITAND, BINOP_BITOR, BINOP_BITXOR, BINOP_DIV, BINOP_FLOORDIV, BINOP_LSHIFT,
    BINOP_MATMULT, BINOP_MOD, BINOP_MUL, BINOP_POW, BINOP_RSHIFT, BINOP_SUB, CMP_EQ, CMP_GT,
    CMP_GTE, CMP_IN, CMP_IS, CMP_ISNOT, CMP_LT, CMP_LTE, CMP_NOTEQ, CMP_NOTIN, UNARY_INVERT,
    UNARY_NEG, UNARY_NOT, UNARY_POS,
};

use super::runtime_sigs::RuntimeSymbols;
use super::{AotModuleSpec, BundledAsset, DataPool, RuntimeStartupFlags};

pub(super) fn compile_thunk<M: Module>(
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
pub(super) fn compile_main(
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

pub(super) fn lookup_val(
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

pub(super) fn default_clif_val(ty: IrType, builder: &mut FunctionBuilder<'_>) -> Value {
    match ty {
        IrType::Dyn => builder
            .ins()
            .iconst(types::I64, PyVal::NONE.to_bits() as i64),
        IrType::Int64 => builder.ins().iconst(types::I64, 0),
        IrType::Float64 => builder.ins().f64const(0.0),
        IrType::Bool => builder.ins().iconst(types::I8, 0),
    }
}

pub(super) fn reachable_rpo(func: &IrFunction) -> Vec<BlockId> {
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

pub(super) fn encode_binop(k: BinOpKind) -> u8 {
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

pub(super) fn encode_unaryop(k: UnaryOpKind) -> u8 {
    match k {
        UnaryOpKind::Pos => UNARY_POS,
        UnaryOpKind::Neg => UNARY_NEG,
        UnaryOpKind::Invert => UNARY_INVERT,
        UnaryOpKind::Not => UNARY_NOT,
    }
}

pub(super) fn encode_cmp(k: CmpKind) -> u8 {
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

pub(super) fn for_each_op_val(op: &IrOp, f: impl FnMut(ValueId)) {
    op.for_each_use(f);
}

/// Backward liveness analysis for `IrOp::SetLine`: returns the set of `SetLine` result `ValueId`s
/// that can reach an exception-raising or call instruction before another `SetLine` or `Return`.
pub(super) fn compute_live_setlines(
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

pub(super) fn op_can_observe_line(op: &IrOp, nonzero_floats: &FxHashSet<ValueId>) -> bool {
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
