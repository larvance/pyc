//! Bounded inter-procedural monomorphic function specialization (`MAX_SPECIALIZATIONS_PER_FN = 4`).
//!
//! Clones pure `CallDirect` callees for concrete unboxed `(Int64, Float64, Bool)` argument tuples,
//! rewrites matching direct and self-recursive call sites, and preserves 100% SSA validity at every
//! step using explicit `Box*`/`Unbox*` boundary adapters (which `unbox` + `passes` eliminate).

use rustc_hash::FxHashMap;

use pyc_ir::{FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, Terminator, ValueId};

use crate::type_infer::{FnTypeInfo, LatticeType, infer_function, infer_module};

/// Hard upper bound on specialized clones generated per original Python function.
pub const MAX_SPECIALIZATIONS_PER_FN: usize = 4;

/// Computes which functions in `module` are provably side-effect-free (safe for overflow-triggered deopt).
pub fn mark_pure_functions(module: &mut IrModule) {
    let n = module.functions.len();
    let mut impure = vec![false; n];
    for (idx, func) in module.functions.iter().enumerate() {
        if idx == module.entry.index() {
            impure[idx] = true;
            continue;
        }
        'scan: for bb in &func.blocks {
            for inst in &bb.insts {
                if op_has_side_effect(&inst.op) {
                    impure[idx] = true;
                    break 'scan;
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for idx in 0..n {
            if impure[idx] {
                continue;
            }
            'blocks: for bb in &module.functions[idx].blocks {
                for inst in &bb.insts {
                    if let IrOp::CallDirect { func: target, .. } = inst.op
                        && (target.index() >= n || impure[target.index()])
                    {
                        impure[idx] = true;
                        changed = true;
                        break 'blocks;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    for (idx, func) in module.functions.iter_mut().enumerate() {
        func.is_pure = !impure[idx];
    }
}

fn op_has_side_effect(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::StoreGlobal(_, _)
            | IrOp::DelGlobal(_)
            | IrOp::ImportModule(_)
            | IrOp::ImportFromAttr(_, _)
            | IrOp::ImportStar(_)
            | IrOp::StoreCell(_, _)
            | IrOp::CallDyn { .. }
            | IrOp::CallDynEx { .. }
            | IrOp::ListAppend(_, _)
            | IrOp::ListExtend(_, _)
            | IrOp::SetAdd(_, _)
            | IrOp::SetUpdate(_, _)
            | IrOp::DictSet(_, _, _)
            | IrOp::DictUpdate(_, _)
            | IrOp::SetItem(_, _, _)
            | IrOp::DelItem(_, _)
            | IrOp::SetAttr(_, _, _)
            | IrOp::DelAttr(_, _)
            | IrOp::PrepareClass { .. }
            | IrOp::MakeClass { .. }
            | IrOp::GenSuspend { .. }
            | IrOp::GenSetState(_, _)
            | IrOp::GenStoreSlot(_, _, _)
            | IrOp::GenFinish(_, _)
            | IrOp::SubIterSend(_, _)
            | IrOp::SumInit
            | IrOp::SumAddI64(_, _)
            | IrOp::SumAddDyn(_, _)
            | IrOp::SumFinish(_)
    )
}

/// Specializes `CallDirect` targets across `module` up to [`MAX_SPECIALIZATIONS_PER_FN`] per function.
pub fn specialize_module(module: &mut IrModule) {
    mark_pure_functions(module);
    let mut spec_map: FxHashMap<(FuncId, Vec<IrType>), FuncId> = FxHashMap::default();
    let mut spec_count: FxHashMap<FuncId, usize> = FxHashMap::default();
    // Remember which original FuncId a specialized clone came from so nested/recursive calls resolve cleanly.
    let mut origin_of: FxHashMap<FuncId, FuncId> = FxHashMap::default();

    for _round in 0..6 {
        let infos = infer_module(module);
        let mut known_returns: FxHashMap<FuncId, LatticeType> = FxHashMap::default();
        for (idx, info) in infos.iter().enumerate() {
            let fid = FuncId(u32::try_from(idx).unwrap_or(u32::MAX));
            let f = &module.functions[idx];
            if f.return_type != IrType::Dyn {
                known_returns.insert(fid, LatticeType::from_ir(f.return_type));
            } else {
                known_returns.insert(fid, info.return_type);
            }
        }

        // Collect specialization candidates `(caller_idx, orig_target, arg_sig)`.
        let mut candidates: Vec<(FuncId, Vec<IrType>)> = Vec::new();
        for (caller_idx, func) in module.functions.iter().enumerate() {
            let caller_info = &infos[caller_idx];
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let IrOp::CallDirect {
                        func: target_id,
                        args,
                    } = &inst.op
                    {
                        let orig_id = origin_of.get(target_id).copied().unwrap_or(*target_id);
                        if orig_id == module.entry {
                            continue;
                        }
                        let target = &module.functions[orig_id.index()];
                        if target.is_specialized || target.param_types.is_empty() {
                            continue;
                        }
                        if args.len() != target.param_types.len() {
                            continue;
                        }
                        let arg_sig: Vec<IrType> = args
                            .iter()
                            .map(|&a| caller_info.val_type(a).to_ir())
                            .collect();
                        if !arg_sig.iter().any(|&t| t != IrType::Dyn) {
                            continue;
                        }
                        if *target_id == orig_id {
                            candidates.push((orig_id, arg_sig));
                        }
                    }
                }
            }
        }

        let mut created_any = false;
        for (orig_id, arg_sig) in candidates {
            if spec_map.contains_key(&(orig_id, arg_sig.clone())) {
                continue;
            }
            let count = spec_count.get(&orig_id).copied().unwrap_or(0);
            if count >= MAX_SPECIALIZATIONS_PER_FN {
                continue;
            }
            let new_id = create_specialized_clone(module, orig_id, &arg_sig, &known_returns);
            spec_map.insert((orig_id, arg_sig), new_id);
            spec_count.insert(orig_id, count + 1);
            origin_of.insert(new_id, orig_id);
            created_any = true;
        }

        // Rewrite all matching `CallDirect` call sites across the module to use specialized clones.
        let infos_after = if created_any {
            infer_module(module)
        } else {
            infos
        };
        let mut rewrote_any = false;
        let fn_count = module.functions.len();
        for (caller_idx, caller_info) in infos_after.iter().enumerate().take(fn_count) {
            let rewrites = find_call_rewrites(
                &module.functions[caller_idx],
                caller_info,
                &spec_map,
                &origin_of,
                &module.functions,
            );
            if !rewrites.is_empty() {
                apply_call_rewrites(&mut module.functions[caller_idx], &rewrites);
                rewrote_any = true;
            }
        }

        if !created_any && !rewrote_any {
            break;
        }
    }
    mark_pure_functions(module);
}

fn create_specialized_clone(
    module: &mut IrModule,
    orig_id: FuncId,
    arg_sig: &[IrType],
    known_returns: &FxHashMap<FuncId, LatticeType>,
) -> FuncId {
    let new_id = FuncId(u32::try_from(module.functions.len()).unwrap_or(u32::MAX));
    let mut clone = module.functions[orig_id.index()].clone();
    clone.id = new_id;
    clone.is_specialized = true;
    clone.deopt_fallback = Some(orig_id);
    clone.name = format!("{}${}", clone.name, sig_suffix(arg_sig));
    clone.param_types = arg_sig.to_vec();

    // 1. Adapt `Param(i)` definitions in the clone so `Param(i)` produces `arg_sig[i]`
    //    and immediately boxes it back into the original `ValueId` (`Dyn`) to keep SSA intact.
    for bb in &mut clone.blocks {
        let old_insts = std::mem::take(&mut bb.insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + arg_sig.len());
        for inst in old_insts {
            if let IrOp::Param(idx) = inst.op
                && let Some(&pty) = arg_sig.get(idx as usize)
                && pty != IrType::Dyn
            {
                let raw = ValueId(clone.next_value);
                clone.next_value = clone.next_value.saturating_add(1);
                new_insts.push(IrInst {
                    result: raw,
                    ty: pty,
                    op: IrOp::Param(idx),
                });
                new_insts.push(IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: box_op(pty, raw),
                });
                continue;
            }
            new_insts.push(inst);
        }
        bb.insts = new_insts;
    }

    // 2. First pass inference on the clone to detect matching self-recursive calls (`orig_id` -> `new_id`)!
    let probe_info = infer_function(&clone, None, known_returns);
    let mut self_call_sites: Vec<(usize, usize)> = Vec::new();
    for (bb_idx, bb) in clone.blocks.iter().enumerate() {
        for (inst_idx, inst) in bb.insts.iter().enumerate() {
            if let IrOp::CallDirect {
                func: target_id,
                args,
            } = &inst.op
                && *target_id == orig_id
                && args.len() == arg_sig.len()
            {
                let call_sig: Vec<IrType> = args
                    .iter()
                    .map(|&a| probe_info.val_type(a).to_ir())
                    .collect();
                if call_sig == arg_sig {
                    self_call_sites.push((bb_idx, inst_idx));
                }
            }
        }
    }

    // Temporarily point matching self-recursive calls to `new_id` so `infer_function` computes
    // the exact recursive fixed-point return type (e.g. `fib(i64) -> i64`)!
    for &(bb_idx, inst_idx) in &self_call_sites {
        if let IrOp::CallDirect { func, .. } = &mut clone.blocks[bb_idx].insts[inst_idx].op {
            *func = new_id;
        }
    }
    let final_info = infer_function(&clone, None, known_returns);
    let mut spec_ret = final_info.return_type.to_ir();
    if !module.fast_i64 && !clone.is_pure && spec_ret == IrType::Int64 {
        spec_ret = IrType::Dyn;
    }
    clone.return_type = spec_ret;

    // 3. Rewrite self-recursive call sites to pass unboxed `arg_sig` arguments and box `spec_ret`.
    if !self_call_sites.is_empty() {
        let mut rewrites = Vec::with_capacity(self_call_sites.len());
        for (bb_idx, inst_idx) in self_call_sites {
            rewrites.push(CallRewrite {
                bb_idx,
                inst_idx,
                new_target: new_id,
                param_types: arg_sig.to_vec(),
                return_type: spec_ret,
            });
        }
        apply_call_rewrites(&mut clone, &rewrites);
    }

    // 4. Adapt `Terminator::Return(v)` blocks if `spec_ret != Dyn`.
    if spec_ret != IrType::Dyn {
        for bb in &mut clone.blocks {
            if final_info.unwind_blocks.contains(&bb.id) {
                // Replace unwind trampoline dummy `ConstNone` with typed zero constant.
                if let Some(first) = bb.insts.first_mut() {
                    first.ty = spec_ret;
                    first.op = zero_const_op(spec_ret);
                }
                continue;
            }
            if let Terminator::Return(ret_v) = bb.terminator {
                let unboxed = ValueId(clone.next_value);
                clone.next_value = clone.next_value.saturating_add(1);
                bb.insts.push(IrInst {
                    result: unboxed,
                    ty: spec_ret,
                    op: unbox_op(spec_ret, ret_v),
                });
                bb.terminator = Terminator::Return(unboxed);
            }
        }
    }

    module.functions.push(clone);
    new_id
}

struct CallRewrite {
    bb_idx: usize,
    inst_idx: usize,
    new_target: FuncId,
    param_types: Vec<IrType>,
    return_type: IrType,
}

fn find_call_rewrites(
    caller: &IrFunction,
    caller_info: &FnTypeInfo,
    spec_map: &FxHashMap<(FuncId, Vec<IrType>), FuncId>,
    origin_of: &FxHashMap<FuncId, FuncId>,
    all_fns: &[IrFunction],
) -> Vec<CallRewrite> {
    let mut out = Vec::new();
    for (bb_idx, bb) in caller.blocks.iter().enumerate() {
        for (inst_idx, inst) in bb.insts.iter().enumerate() {
            if let IrOp::CallDirect {
                func: target_id,
                args,
            } = &inst.op
            {
                // Only rewrite calls still pointing to the unspecialized original function.
                if origin_of.contains_key(target_id) {
                    continue;
                }
                let arg_sig: Vec<IrType> = args
                    .iter()
                    .map(|&a| caller_info.val_type(a).to_ir())
                    .collect();
                if let Some(&spec_id) = spec_map.get(&(*target_id, arg_sig)) {
                    let spec_fn = &all_fns[spec_id.index()];
                    out.push(CallRewrite {
                        bb_idx,
                        inst_idx,
                        new_target: spec_id,
                        param_types: spec_fn.param_types.clone(),
                        return_type: spec_fn.return_type,
                    });
                }
            }
        }
    }
    out
}

fn apply_call_rewrites(caller: &mut IrFunction, rewrites: &[CallRewrite]) {
    let mut by_bb: FxHashMap<usize, Vec<&CallRewrite>> = FxHashMap::default();
    for rw in rewrites {
        by_bb.entry(rw.bb_idx).or_default().push(rw);
    }

    for (bb_idx, rws) in by_bb {
        let mut by_inst: FxHashMap<usize, &CallRewrite> = FxHashMap::default();
        for rw in rws {
            by_inst.insert(rw.inst_idx, rw);
        }

        let old_insts = std::mem::take(&mut caller.blocks[bb_idx].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + by_inst.len() * 3);

        for (inst_idx, inst) in old_insts.into_iter().enumerate() {
            let Some(rw) = by_inst.get(&inst_idx) else {
                new_insts.push(inst);
                continue;
            };
            let IrOp::CallDirect { args, .. } = inst.op else {
                new_insts.push(inst);
                continue;
            };

            let mut adapted_args = Vec::with_capacity(args.len());
            for (a, &pty) in args.into_iter().zip(rw.param_types.iter()) {
                if pty == IrType::Dyn {
                    adapted_args.push(a);
                } else {
                    let unboxed = ValueId(caller.next_value);
                    caller.next_value = caller.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: unboxed,
                        ty: pty,
                        op: unbox_op(pty, a),
                    });
                    adapted_args.push(unboxed);
                }
            }

            if rw.return_type == IrType::Dyn {
                new_insts.push(IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: IrOp::CallDirect {
                        func: rw.new_target,
                        args: adapted_args,
                    },
                });
            } else {
                let raw_res = ValueId(caller.next_value);
                caller.next_value = caller.next_value.saturating_add(1);
                new_insts.push(IrInst {
                    result: raw_res,
                    ty: rw.return_type,
                    op: IrOp::CallDirect {
                        func: rw.new_target,
                        args: adapted_args,
                    },
                });
                new_insts.push(IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: box_op(rw.return_type, raw_res),
                });
            }
        }

        caller.blocks[bb_idx].insts = new_insts;
    }
}

#[inline]
pub(crate) fn box_op(ty: IrType, v: ValueId) -> IrOp {
    match ty {
        IrType::Int64 => IrOp::BoxInt(v),
        IrType::Float64 => IrOp::BoxFloat(v),
        IrType::Bool => IrOp::BoxBool(v),
        IrType::Dyn => IrOp::Copy(v),
    }
}

#[inline]
pub(crate) fn unbox_op(ty: IrType, v: ValueId) -> IrOp {
    match ty {
        IrType::Int64 => IrOp::UnboxInt(v),
        IrType::Float64 => IrOp::UnboxFloat(v),
        IrType::Bool => IrOp::UnboxBool(v),
        IrType::Dyn => IrOp::Copy(v),
    }
}

#[inline]
fn zero_const_op(ty: IrType) -> IrOp {
    match ty {
        IrType::Int64 => IrOp::ConstInt(0),
        IrType::Float64 => IrOp::ConstFloat(0.0),
        IrType::Bool => IrOp::ConstBool(false),
        IrType::Dyn => IrOp::ConstNone,
    }
}

fn sig_suffix(sig: &[IrType]) -> String {
    let mut s = String::new();
    for (i, t) in sig.iter().enumerate() {
        if i > 0 {
            s.push('_');
        }
        s.push_str(match t {
            IrType::Int64 => "i64",
            IrType::Float64 => "f64",
            IrType::Bool => "bool",
            IrType::Dyn => "dyn",
        });
    }
    s
}
