//! Phase 13 Small Function Inlining (`inline.rs`).
//!
//! Inlines small non-recursive `CallDirect` callees into their callers BEFORE specialization,
//! SROA, and unboxing. For top-level module functions (`global_name.is_some()`), wraps the
//! inlined body behind a fast `CheckGlobalEpoch` guard so Phase 12 runtime monkey-patching
//! (`globals()["f"] = ...`) remains 100% sound.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BlockId, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, Terminator, ValueId,
};

use crate::passes::visit_op_uses_mut_pub;

/// Default maximum IR instruction count for a callee to be eligible for inlining (Tier 1/2).
const MAX_INLINE_INSTS: usize = 64;
/// Maximum basic block count for a callee to be eligible for inlining.
const MAX_INLINE_BLOCKS: usize = 32;

/// Runs bounded small-function inlining across `module` with default Tier 1/2 budget (64 insts, 2 rounds).
pub fn inline_module(module: &mut IrModule) {
    inline_module_with_budget(module, MAX_INLINE_INSTS, 2);
}

/// Runs bounded small-function inlining across `module` with caller-configured instruction and round budgets.
pub fn inline_module_with_budget(module: &mut IrModule, max_insts: usize, max_rounds: usize) {
    crate::specialize::mark_pure_functions(module);
    for _round in 0..max_rounds {
        let mut any_inlined = false;
        let fn_count = module.functions.len();
        for caller_idx in 0..fn_count {
            let caller_id = FuncId(u32::try_from(caller_idx).unwrap_or(u32::MAX));
            // Find the first eligible `CallDirect` site in this caller (up to 6 sites per round).
            let mut sites_done = 0usize;
            while sites_done < 6 {
                let candidate =
                    find_inline_site(&module.functions[caller_idx], caller_id, module, max_insts);
                let Some((bb_idx, inst_idx, target_id)) = candidate else {
                    break;
                };
                let callee = module.functions[target_id.index()].clone();
                inline_at_site(&mut module.functions[caller_idx], bb_idx, inst_idx, &callee);
                any_inlined = true;
                sites_done += 1;
            }
        }
        if !any_inlined {
            break;
        }
    }
}

fn is_inline_eligible(
    caller_id: FuncId,
    callee: &IrFunction,
    module: &IrModule,
    max_insts: usize,
) -> bool {
    if callee.id == caller_id
        || callee.id == module.entry
        || callee.is_specialized
        || callee.no_inline
        || module.uses_tracing
        || module.uses_frame_introspection
        || module.trace_enabled
    {
        return false;
    }
    // Never inline one-shot class body functions (`__class_dict__`); SROA discovers classes via them.
    if callee.param_names.first().map(String::as_str) == Some("__class_dict__") {
        return false;
    }
    if callee.free_var_count != 0
        || callee.has_vararg
        || callee.has_kwarg
        || callee.kwonly_count != 0
    {
        return false;
    }
    if callee.blocks.is_empty() || callee.blocks.len() > MAX_INLINE_BLOCKS {
        return false;
    }
    let mut inst_count = 0usize;
    for bb in &callee.blocks {
        for inst in &bb.insts {
            inst_count += 1;
            if inst_count > max_insts {
                return false;
            }
            match &inst.op {
                // Do not inline recursive calls, generators, explicit raise/assert sites, or
                // functions containing calls (preserving exact Python traceback frames!).
                // Pure leaf helpers still inline bottom-up across rounds.
                IrOp::MakeGenerator { .. }
                | IrOp::GenSuspend { .. }
                | IrOp::GenGetState(_)
                | IrOp::Raise(_)
                | IrOp::RaiseFrom(_, _)
                | IrOp::RaiseStatic { .. }
                | IrOp::PushHandledExc(_)
                | IrOp::PopHandledExc
                | IrOp::FrameSetLocal(_, _)
                | IrOp::AssertFail(_)
                | IrOp::CallDirect { .. }
                | IrOp::CallDyn { .. } => return false,
                _ => {}
            }
        }
    }
    // Keep only non-raising small helpers so tracebacks and unwind blocks stay exact!
    callee.return_type == IrType::Dyn
}

fn find_inline_site(
    caller: &IrFunction,
    caller_id: FuncId,
    module: &IrModule,
    max_insts: usize,
) -> Option<(usize, usize, FuncId)> {
    // Avoid bloating already-huge callers.
    let caller_insts: usize = caller.blocks.iter().map(|b| b.insts.len()).sum();
    if caller_insts > 400 {
        return None;
    }
    let defer_pure_into_impure_loop = !caller.is_pure && caller_has_subscript_loop(caller);
    // Collect fallback blocks guarded by `CheckGlobalEpoch`/`CheckTypeEpoch` so we NEVER
    // recursively re-inline a guarded fallback `CallDirect`.
    let mut epoch_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut fallback_blocks: FxHashSet<BlockId> = FxHashSet::default();
    for bb in &caller.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::CheckGlobalEpoch | IrOp::CheckTypeEpoch) {
                epoch_vals.insert(inst.result);
            }
        }
        if let Terminator::Branch { cond, else_bb, .. } = bb.terminator
            && epoch_vals.contains(&cond)
        {
            fallback_blocks.insert(else_bb);
        }
    }

    for (bb_idx, bb) in caller.blocks.iter().enumerate() {
        if fallback_blocks.contains(&bb.id) {
            continue;
        }
        for (inst_idx, inst) in bb.insts.iter().enumerate() {
            if let IrOp::CallDirect {
                func: target_id,
                args,
            } = &inst.op
                && let Some(callee) = module.functions.get(target_id.index())
                && args.len() == callee.param_types.len()
                && inst.ty == callee.return_type
                && is_inline_eligible(caller_id, callee, module, max_insts)
                && !(caller_id == module.entry && has_loop(callee))
                && !(defer_pure_into_impure_loop && callee.is_pure)
            {
                return Some((bb_idx, inst_idx, *target_id));
            }
        }
    }
    None
}

fn caller_has_subscript_loop(func: &IrFunction) -> bool {
    if !has_loop(func) {
        return false;
    }
    func.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(i.op, IrOp::GetItem(_, _) | IrOp::SetItem(_, _, _)))
    })
}

fn has_loop(func: &IrFunction) -> bool {
    for bb in &func.blocks {
        match bb.terminator {
            Terminator::Jump(t, _) if t.0 <= bb.id.0 => return true,
            Terminator::Branch {
                then_bb, else_bb, ..
            } if then_bb.0 <= bb.id.0 || else_bb.0 <= bb.id.0 => return true,
            _ => {}
        }
    }
    false
}

fn reachable_blocks(func: &IrFunction) -> FxHashSet<BlockId> {
    let mut visited = FxHashSet::default();
    let mut stack = vec![BlockId(0)];
    while let Some(bid) = stack.pop() {
        if !visited.insert(bid) {
            continue;
        }
        if let Some(bb) = func.blocks.get(bid.index()) {
            match bb.terminator {
                Terminator::Jump(t, _) => stack.push(t),
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    stack.push(then_bb);
                    stack.push(else_bb);
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
    }
    visited
}

fn is_unwind_block(bb: &pyc_ir::BasicBlock) -> bool {
    bb.id == BlockId(1)
        && bb.insts.len() == 1
        && matches!(bb.insts[0].op, IrOp::ConstNone)
        && matches!(bb.terminator, Terminator::Return(v) if v == bb.insts[0].result)
}

/// Splices a cloned `callee` into `caller` at `(bb_idx, inst_idx)`.
/// If `callee.global_name.is_some()`, guards the inlined copy with `CheckGlobalEpoch`.
pub fn inline_at_site(
    caller: &mut IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    callee: &IrFunction,
) {
    let orig_inst = caller.blocks[bb_idx].insts[inst_idx].clone();
    let (call_args, orig_call_op) = match &orig_inst.op {
        IrOp::CallDirect { args, .. } => (args.clone(), orig_inst.op.clone()),
        _ => return,
    };

    // Split `caller.blocks[bb_idx]` into prefix (before `inst_idx`) and suffix (after `inst_idx`).
    let orig_term = std::mem::replace(
        &mut caller.blocks[bb_idx].terminator,
        Terminator::Unreachable,
    );
    let tail_insts = caller.blocks[bb_idx].insts.split_off(inst_idx + 1);
    let _removed_call = caller.blocks[bb_idx].insts.pop();

    // Detect if the call site is immediately followed by `CheckExc; branch exc_bb, next_bb`.
    let caller_exc_target = match (&tail_insts[..], &orig_term) {
        ([only], Terminator::Branch { cond, then_bb, .. })
            if matches!(only.op, IrOp::CheckExc) && *cond == only.result =>
        {
            Some(*then_bb)
        }
        _ => None,
    };

    let cont_bb = caller.new_block();
    let ret_slot = caller.new_local(
        format!("__inl_ret_{}", caller.locals.len()),
        orig_inst.ty,
        None,
        false,
        false,
    );

    // Clone callee locals into caller.
    let mut local_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for decl in &callee.locals {
        let new_loc = caller.new_local(
            format!("__inl_{}_{}", callee.name, decl.name),
            decl.ty,
            decl.annotated_ty,
            false,
            decl.is_cell,
        );
        local_map.insert(decl.id, new_loc);
    }

    // Only clone blocks reachable from `callee` entry (`BlockId(0)`).
    let reachable = reachable_blocks(callee);

    // Allocate fresh blocks in caller for every reachable callee block.
    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for cbb in &callee.blocks {
        if !reachable.contains(&cbb.id) {
            continue;
        }
        let nb = caller.new_block();
        bb_map.insert(cbb.id, nb);
    }

    // Allocate fresh ValueIds for every instruction in reachable callee blocks.
    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for cbb in &callee.blocks {
        if !reachable.contains(&cbb.id) {
            continue;
        }
        for ci in &cbb.insts {
            if let IrOp::Param(idx) = ci.op
                && let Some(&arg_v) = call_args.get(idx as usize)
            {
                val_map.insert(ci.result, arg_v);
                continue;
            }
            let nv = ValueId(caller.next_value);
            caller.next_value = caller.next_value.saturating_add(1);
            val_map.insert(ci.result, nv);
        }
    }

    // Populate cloned callee blocks.
    for cbb in &callee.blocks {
        if !reachable.contains(&cbb.id) {
            continue;
        }
        let target_bb = bb_map[&cbb.id];
        if is_unwind_block(cbb) {
            if let Some(exc_bb) = caller_exc_target {
                caller.blocks[target_bb.index()].terminator = Terminator::jump(exc_bb);
            } else {
                let none_v = caller.emit(target_bb, IrType::Dyn, IrOp::ConstNone);
                caller.blocks[target_bb.index()].terminator = Terminator::Return(none_v);
            }
            continue;
        }
        let mut new_insts = Vec::with_capacity(cbb.insts.len());
        for ci in &cbb.insts {
            if matches!(ci.op, IrOp::Param(_) | IrOp::SetLine(_)) {
                continue;
            }
            let mut op = ci.op.clone();
            visit_op_uses_mut_pub(&mut op, |v| {
                if let Some(&mapped) = val_map.get(v) {
                    *v = mapped;
                }
            });
            match &mut op {
                IrOp::LoadLocal(l) | IrOp::StoreLocal(l, _) => {
                    if let Some(&nl) = local_map.get(l) {
                        *l = nl;
                    }
                }
                _ => {}
            }
            new_insts.push(IrInst {
                result: val_map[&ci.result],
                ty: ci.ty,
                op,
            });
        }
        caller.blocks[target_bb.index()].insts = new_insts;

        let new_term = match cbb.terminator {
            Terminator::Jump(t, _) => Terminator::jump(bb_map[&t]),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => Terminator::Branch {
                cond: val_map.get(&cond).copied().unwrap_or(cond),
                then_bb: bb_map[&then_bb],
                else_bb: bb_map[&else_bb],
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
            Terminator::Return(rv) => {
                let mapped_rv = val_map.get(&rv).copied().unwrap_or(rv);
                caller.emit(
                    target_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(ret_slot, mapped_rv),
                );
                Terminator::jump(cont_bb)
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };
        caller.blocks[target_bb.index()].terminator = new_term;
    }

    let inlined_entry = bb_map[&BlockId(0)];
    let prefix_bb = BlockId(u32::try_from(bb_idx).unwrap_or(0));

    if callee.global_name.is_some() {
        // Guarded speculative inlining: if `GLOBAL_FN_EPOCH == 0`, jump to inlined body;
        // otherwise execute the original `CallDirect` (which handles monkey-patching!).
        let fallback_bb = caller.new_block();
        let fb_res = caller.emit(fallback_bb, orig_inst.ty, orig_call_op);
        caller.emit(fallback_bb, IrType::Dyn, IrOp::StoreLocal(ret_slot, fb_res));
        caller.terminate(fallback_bb, Terminator::jump(cont_bb));

        let clean = caller.emit(prefix_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
        caller.terminate(
            prefix_bb,
            Terminator::Branch {
                cond: clean,
                then_bb: inlined_entry,
                else_bb: fallback_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
    } else {
        caller.terminate(prefix_bb, Terminator::jump(inlined_entry));
    }

    // Continuation block loads `ret_slot` directly into the original `orig_inst.result` ValueId!
    caller.blocks[cont_bb.index()].insts.push(IrInst {
        result: orig_inst.result,
        ty: orig_inst.ty,
        op: IrOp::LoadLocal(ret_slot),
    });
    caller.blocks[cont_bb.index()].insts.extend(tail_insts);
    caller.blocks[cont_bb.index()].terminator = orig_term;
}
