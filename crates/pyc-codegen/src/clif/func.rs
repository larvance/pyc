//! Per-function Cranelift IR compilation, prologue/epilogue, and deopt-inner wrappers.

use std::fmt::Write as _;

use cranelift_codegen::ir::{
    AbiParam, Function, InstBuilder, StackSlotData, StackSlotKind, TrapCode, Type, Value, types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{FuncId as ClifFuncId, Module};
use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, FuncId, IrFunction, IrModule, IrOp, IrType, Terminator, ValueId};
use pyc_rt::PyVal;

use super::driver::{
    compute_live_setlines, default_clif_val, for_each_op_val, lookup_val, op_can_observe_line,
    reachable_rpo,
};
use super::ops_scalar::emit_inst;
use super::ops_vars_calls::emit_call_direct;
use super::runtime_sigs::RuntimeSymbols;
use super::{DataPool, ir_to_clif_type};

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_ir_function<M: Module>(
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
pub(super) fn compile_deopt_inner_wrapper<M: Module>(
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
