//! Phase 8A of loop specialization: cloning loop blocks, fast local/accumulator rewriting,
//! and pinned buffer `GetItem` lowering.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BasicBlock, BinOpKind, BlockId, CmpKind, FuncId, IrFunction, IrInst, IrOp, IrType, LocalId,
    Terminator, ValueId,
};

use crate::passes::visit_op_uses_mut_pub;
use crate::scev::AccessBoundProof;

use super::analyze::LoopAnalysis;
use super::bounds::LoopBounds;
use super::clone_tail::{emit_fast_call_direct, emit_fast_setitem, finalize_fast_loop};
use super::helpers::{
    emit_buf_load_boxed, emit_buf_load_raw, emit_raw_i64_idx, emit_unbox_kind, kind_ir_type,
    push_inst,
};
use super::preheader::PreheaderPlan;
use super::{ContainerKey, NaturalLoop, SAFE_IDX_BOUND, block_succs};

pub(super) struct FastCloneEnv<'a> {
    pub(super) lp: &'a NaturalLoop,
    pub(super) analysis: &'a LoopAnalysis,
    pub(super) bounds: &'a LoopBounds,
    pub(super) pure_dim_bounded: bool,
    pub(super) val_map: &'a FxHashMap<ValueId, ValueId>,
    pub(super) orig_def_op: &'a FxHashMap<ValueId, IrOp>,
    pub(super) orig_def_ty: &'a FxHashMap<ValueId, IrType>,
    pub(super) cell_locals: &'a FxHashSet<LocalId>,
    pub(super) fast_raw_i64: &'a FxHashMap<ValueId, (ValueId, u8)>,
    pub(super) bb_map: &'a FxHashMap<BlockId, BlockId>,
}

impl FastCloneEnv<'_> {
    pub(super) fn resolve_orig_container(&self, mut v: ValueId) -> Option<ContainerKey> {
        for _ in 0..4 {
            let op = self.orig_def_op.get(&v)?;
            match op {
                IrOp::Copy(src) => v = *src,
                IrOp::LoadLocal(loc) => {
                    if !self.analysis.modified_locals.contains(loc)
                        && !self.cell_locals.contains(loc)
                    {
                        return Some(ContainerKey::Local(*loc));
                    }
                    return None;
                }
                _ => {
                    if !self.analysis.loop_defs.contains(&v) {
                        return Some(ContainerKey::Val(v));
                    }
                    return None;
                }
            }
        }
        None
    }

    pub(super) fn map_v(&self, v: ValueId) -> ValueId {
        self.val_map.get(&v).copied().unwrap_or(v)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn get_or_build_exit_target(
    func: &mut IrFunction,
    orig_target: BlockId,
    lp: &NaturalLoop,
    bb_map: &FxHashMap<BlockId, BlockId>,
    guarded_live_in: &[(LocalId, IrType)],
    priv_live_in_dyn: &[LocalId],
    live_in_map: &FxHashMap<LocalId, (LocalId, IrType)>,
    priv_local_map: &FxHashMap<LocalId, LocalId>,
    exit_trampolines: &mut FxHashMap<BlockId, BlockId>,
) -> BlockId {
    if let Some(&fb) = bb_map.get(&orig_target) {
        return fb;
    }
    if lp.body.contains(&orig_target) {
        return orig_target;
    }
    if guarded_live_in.is_empty() && priv_live_in_dyn.is_empty() {
        return orig_target;
    }
    *exit_trampolines.entry(orig_target).or_insert_with(|| {
        let tramp = func.new_block();
        for &(orig_loc, ty) in guarded_live_in {
            if let Some(&(fl, _)) = live_in_map.get(&orig_loc) {
                let raw = func.emit(tramp, ty, IrOp::LoadLocal(fl));
                let boxed = if ty == IrType::Int64 {
                    func.emit(tramp, IrType::Dyn, IrOp::BoxInt(raw))
                } else {
                    func.emit(tramp, IrType::Dyn, IrOp::BoxFloat(raw))
                };
                func.emit(tramp, IrType::Dyn, IrOp::StoreLocal(orig_loc, boxed));
            }
        }
        for &orig_loc in priv_live_in_dyn {
            if let Some(&fl) = priv_local_map.get(&orig_loc) {
                let val = func.emit(tramp, IrType::Dyn, IrOp::LoadLocal(fl));
                func.emit(tramp, IrType::Dyn, IrOp::StoreLocal(orig_loc, val));
            }
        }
        func.terminate(tramp, Terminator::jump(orig_target));
        tramp
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn clone_fast_loop(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    analysis: &LoopAnalysis,
    bounds: &LoopBounds,
    preheader: PreheaderPlan,
    all_fns: &[IrFunction],
    next_fn_id: &mut u32,
    noguard_clones: &mut FxHashMap<FuncId, FuncId>,
    new_fns: &mut Vec<IrFunction>,
) -> Option<BlockId> {
    let modified_locals = &analysis.modified_locals;
    let loop_defs = &analysis.loop_defs;
    let guarded_live_in = &analysis.guarded_live_in;
    let priv_live_in_dyn = &analysis.priv_live_in_dyn;
    let bounded_i64_locals = &analysis.bounded_i64_locals;

    let bce_proved = &bounds.bce_proved;
    let access_proofs = &bounds.access_proofs;
    let scev_safe_steps = &bounds.scev_safe_steps;
    let body_sorted = &bounds.body_sorted;
    let pin_locals = &bounds.pin_locals;
    let pin_int_map = &bounds.pin_int_map;
    let priv_local_map = &bounds.priv_local_map;
    let live_in_map = &bounds.live_in_map;

    let guard_entry = preheader.guard_entry;
    let cur_guard = preheader.cur_guard;
    let pure_dim_bounded = preheader.pure_dim_bounded;
    let folded_pos_loc = preheader.folded_pos_loc;

    // 8. Clone all blocks in `lp.body` into the fast loop!
    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &orig_b in body_sorted {
        let nb = func.new_block();
        bb_map.insert(orig_b, nb);
    }

    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &orig_b in body_sorted {
        let insts_len = func.blocks[orig_b.index()].insts.len();
        for ii in 0..insts_len {
            let old_res = func.blocks[orig_b.index()].insts[ii].result;
            let nv = ValueId(func.next_value);
            func.next_value = func.next_value.saturating_add(1);
            val_map.insert(old_res, nv);
        }
    }

    let orig_blocks_snap: Vec<(BlockId, BasicBlock)> = body_sorted
        .iter()
        .map(|&b| (b, func.blocks[b.index()].clone()))
        .collect();

    let mut orig_def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut orig_def_ty: FxHashMap<ValueId, IrType> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            orig_def_op.insert(inst.result, inst.op.clone());
            orig_def_ty.insert(inst.result, inst.ty);
        }
    }

    let cell_locals: FxHashSet<LocalId> = func
        .locals
        .iter()
        .filter(|d| d.is_cell)
        .map(|d| d.id)
        .collect();
    let resolve_orig_container = |mut v: ValueId| -> Option<ContainerKey> {
        for _ in 0..4 {
            let op = orig_def_op.get(&v)?;
            match op {
                IrOp::Copy(src) => v = *src,
                IrOp::LoadLocal(loc) => {
                    if !modified_locals.contains(loc) && !cell_locals.contains(loc) {
                        return Some(ContainerKey::Local(*loc));
                    }
                    return None;
                }
                _ => {
                    if !loop_defs.contains(&v) {
                        return Some(ContainerKey::Val(v));
                    }
                    return None;
                }
            }
        }
        None
    };

    let map_v = |v: ValueId, vmap: &FxHashMap<ValueId, ValueId>| -> ValueId {
        vmap.get(&v).copied().unwrap_or(v)
    };

    // Build exit trampoline cache: for any target outside `lp.body`, write back `guarded_live_in`
    // and `priv_live_in_dyn` locals!
    let mut exit_trampolines: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut safe_rank0_locals: FxHashSet<LocalId> = pin_int_map.keys().copied().collect();
    for decl in &func.locals {
        if decl.name.starts_with("__range_i_") && decl.ty == IrType::Int64 {
            safe_rank0_locals.insert(decl.id);
        }
    }
    // Also add loop-target locals (`i`, `j`, `k`) assigned strictly from a `__range_i_*` local.
    for (_, obb) in &orig_blocks_snap {
        for inst in &obb.insts {
            if let IrOp::StoreLocal(dst, src) = inst.op
                && let Some(IrOp::LoadLocal(src_loc)) = orig_def_op.get(&src)
                && safe_rank0_locals.contains(src_loc)
                && func.locals[dst.index()].ty == IrType::Int64
            {
                safe_rank0_locals.insert(dst);
            }
        }
    }

    // Track `Rank 0` (`[0, 10^9]`) and `Rank 1` (`[0, 10^18]`) locals/values inside fast loop.
    let mut fast_raw_i64: FxHashMap<ValueId, (ValueId, u8)> = FxHashMap::default();
    let mut fast_local_rank: FxHashMap<LocalId, u8> = FxHashMap::default();
    for &l in &safe_rank0_locals {
        fast_local_rank.insert(l, 0);
    }
    for &l in bounded_i64_locals {
        fast_local_rank.entry(l).or_insert(1);
    }

    // Forward-propagate active `SetLine` across CFG so every cold `slow_op_bb` gets the exact
    // Python source line (allowing `compute_live_setlines` to eliminate `SetLine` on the fast path!).
    let mut block_in_line: FxHashMap<BlockId, u32> = FxHashMap::default();
    {
        let mut block_out_line: FxHashMap<BlockId, u32> = FxHashMap::default();
        for _pass in 0..8 {
            let mut changed = false;
            for bb in &func.blocks {
                let mut cur = block_in_line.get(&bb.id).copied();
                for inst in &bb.insts {
                    if let IrOp::SetLine(ln) = inst.op {
                        cur = Some(ln);
                    }
                }
                if let Some(ln) = cur {
                    if block_out_line.insert(bb.id, ln) != Some(ln) {
                        changed = true;
                    }
                    for succ in block_succs(bb) {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            block_in_line.entry(succ)
                        {
                            e.insert(ln);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Populate cloned fast blocks!
    for (orig_b, obb) in orig_blocks_snap {
        let mut cur_fast_bb = bb_map[&orig_b];
        let mut cur_insts: Vec<IrInst> = Vec::with_capacity(obb.insts.len() + 8);
        let mut last_line: Option<u32> = block_in_line.get(&orig_b).copied();
        let mut fold_next_check_exc = false;

        // Determine if this block's terminator branches on a `CheckExc` to an unwind block.
        let term_exc_branch = match obb.terminator {
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => Some((cond, then_bb, else_bb)),
            _ => None,
        };

        for (i_idx, inst) in obb.insts.iter().enumerate() {
            let new_res = val_map[&inst.result];
            if let IrOp::SetLine(ln) = inst.op {
                last_line = Some(ln);
            }
            if fold_next_check_exc && matches!(inst.op, IrOp::CheckExc) {
                fold_next_check_exc = false;
                cur_insts.push(IrInst {
                    result: new_res,
                    ty: IrType::Bool,
                    op: IrOp::ConstBool(false),
                });
                continue;
            }
            fold_next_check_exc = false;

            // Check if next instruction is `CheckExc` guarding this op with an unwind target.
            let next_exc_unwind = obb.insts.get(i_idx + 1).and_then(|nxt| {
                if matches!(nxt.op, IrOp::CheckExc)
                    && let Some((cond, then_bb, _)) = term_exc_branch
                    && cond == nxt.result
                {
                    Some(then_bb)
                } else {
                    None
                }
            });

            match &inst.op {
                // Fold preheader-verified `__range_pos` to `ConstBool(true)`.
                IrOp::LoadLocal(loc) if folded_pos_loc == Some(*loc) => {
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Bool,
                        op: IrOp::ConstBool(true),
                    });
                    continue;
                }
                // Redirect loop-invariant guarded int local -> `BoxInt(LoadLocal(__pin_int))`!
                IrOp::LoadLocal(loc) if pin_int_map.contains_key(loc) => {
                    let pin_loc = pin_int_map[loc];
                    let raw = push_inst(
                        func,
                        &mut cur_insts,
                        IrType::Int64,
                        IrOp::LoadLocal(pin_loc),
                    );
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(raw),
                    });
                    fast_raw_i64.insert(new_res, (raw, 0));
                    continue;
                }
                // Redirect guarded live-in accumulator loads -> `Box*(LoadLocal(fast_loc))`!
                IrOp::LoadLocal(loc) if live_in_map.contains_key(loc) => {
                    let (fast_loc, ty) = live_in_map[loc];
                    let raw = push_inst(func, &mut cur_insts, ty, IrOp::LoadLocal(fast_loc));
                    let bop = if ty == IrType::Float64 {
                        IrOp::BoxFloat(raw)
                    } else {
                        IrOp::BoxInt(raw)
                    };
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: bop,
                    });
                    continue;
                }
                // Redirect guarded live-in accumulator stores -> `StoreLocal(fast_loc, Unbox*(v))`!
                IrOp::StoreLocal(loc, val) if live_in_map.contains_key(loc) => {
                    let (fast_loc, ty) = live_in_map[loc];
                    let mapped_val = map_v(*val, &val_map);
                    let raw = if ty == IrType::Float64 {
                        push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Float64,
                            IrOp::UnboxFloat(mapped_val),
                        )
                    } else {
                        push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::UnboxInt(mapped_val),
                        )
                    };
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::StoreLocal(fast_loc, raw),
                    });
                    continue;
                }
                // Redirect private loop-local loads/stores to private cloned local!
                IrOp::LoadLocal(loc) if priv_local_map.contains_key(loc) => {
                    let fl = priv_local_map[loc];
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: inst.ty,
                        op: IrOp::LoadLocal(fl),
                    });
                    if let Some(&rk) = fast_local_rank.get(loc) {
                        let raw =
                            push_inst(func, &mut cur_insts, IrType::Int64, IrOp::UnboxInt(new_res));
                        fast_raw_i64.insert(new_res, (raw, rk));
                    }
                    continue;
                }
                IrOp::StoreLocal(loc, val) if priv_local_map.contains_key(loc) => {
                    let fl = priv_local_map[loc];
                    let mapped_val = map_v(*val, &val_map);
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::StoreLocal(fl, mapped_val),
                    });
                    continue;
                }
                // Track rank-0 `i64` loads (`i`, `j`, `k`, `__range_i_*`) and small `ConstInt`s!
                IrOp::LoadLocal(loc)
                    if inst.ty == IrType::Int64 && safe_rank0_locals.contains(loc) =>
                {
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Int64,
                        op: IrOp::LoadLocal(*loc),
                    });
                    fast_raw_i64.insert(new_res, (new_res, 0));
                    continue;
                }
                IrOp::ConstInt(k) if (0..=SAFE_IDX_BOUND).contains(k) => {
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Int64,
                        op: IrOp::ConstInt(*k),
                    });
                    fast_raw_i64.insert(new_res, (new_res, 0));
                    continue;
                }
                IrOp::BoxInt(src) => {
                    let ms = map_v(*src, &val_map);
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(ms),
                    });
                    if let Some(&(raw, rk)) = fast_raw_i64.get(&ms) {
                        fast_raw_i64.insert(new_res, (raw, rk));
                    }
                    continue;
                }
                // Lower overflow-proven bounded integer arithmetic (`i * n`, `row_i + k`, `k * n + j`, `i * 7 + 3`)!
                IrOp::DynBinOp(BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul, a, b)
                | IrOp::CheckedIntAdd(a, b)
                | IrOp::CheckedIntSub(a, b)
                | IrOp::CheckedIntMul(a, b) => {
                    let kind = match inst.op {
                        IrOp::DynBinOp(k, _, _) => k,
                        IrOp::CheckedIntAdd(_, _) => BinOpKind::Add,
                        IrOp::CheckedIntSub(_, _) => BinOpKind::Sub,
                        _ => BinOpKind::Mul,
                    };
                    let ma = map_v(*a, &val_map);
                    let mb = map_v(*b, &val_map);
                    if let (Some(&(ra, rka)), Some(&(rb, rkb))) =
                        (fast_raw_i64.get(&ma), fast_raw_i64.get(&mb))
                    {
                        let out_rk = match kind {
                            BinOpKind::Mul if rka == 0 && rkb == 0 => Some(1u8),
                            BinOpKind::Add | BinOpKind::Sub if rka <= 1 && rkb == 0 => {
                                Some(rka.max(1) + 1)
                            }
                            BinOpKind::Add if rka == 0 && rkb <= 1 => Some(rkb.max(1) + 1),
                            _ => None,
                        };
                        if let Some(rk) = out_rk {
                            let iop = match kind {
                                BinOpKind::Add => IrOp::IntAdd(ra, rb),
                                BinOpKind::Sub => IrOp::IntSub(ra, rb),
                                _ => IrOp::IntMul(ra, rb),
                            };
                            let raw = push_inst(func, &mut cur_insts, IrType::Int64, iop);
                            cur_insts.push(IrInst {
                                result: new_res,
                                ty: IrType::Dyn,
                                op: IrOp::BoxInt(raw),
                            });
                            fast_raw_i64.insert(new_res, (raw, rk));
                            fold_next_check_exc = true;
                            continue;
                        }
                    }
                    // Phase 28: SCEV-proven overflow-free IV step (`i += 1` / `j -= 1` inside `while i < j:` / `while i < r:`)!
                    if let Some(&(_iv_loc, delta)) = scev_safe_steps.get(&(orig_b, i_idx)) {
                        let raw_a = if let Some(&(ri, _)) = fast_raw_i64.get(&ma) {
                            ri
                        } else {
                            emit_raw_i64_idx(
                                func,
                                &mut cur_insts,
                                ma,
                                *a,
                                &orig_def_op,
                                &orig_def_ty,
                                &val_map,
                            )
                        };
                        let dc = push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::ConstInt(delta.abs()),
                        );
                        let iop = if delta >= 0 {
                            IrOp::IntAdd(raw_a, dc)
                        } else {
                            IrOp::IntSub(raw_a, dc)
                        };
                        let raw = push_inst(func, &mut cur_insts, IrType::Int64, iop);
                        cur_insts.push(IrInst {
                            result: new_res,
                            ty: IrType::Dyn,
                            op: IrOp::BoxInt(raw),
                        });
                        fold_next_check_exc = true;
                        continue;
                    }
                }
                IrOp::DynInplaceBinOp(BinOpKind::Add | BinOpKind::Sub, a, _b)
                    if scev_safe_steps.contains_key(&(orig_b, i_idx)) =>
                {
                    let &(_iv_loc, delta) = &scev_safe_steps[&(orig_b, i_idx)];
                    let ma = map_v(*a, &val_map);
                    let raw_a = if let Some(&(ri, _)) = fast_raw_i64.get(&ma) {
                        ri
                    } else {
                        emit_raw_i64_idx(
                            func,
                            &mut cur_insts,
                            ma,
                            *a,
                            &orig_def_op,
                            &orig_def_ty,
                            &val_map,
                        )
                    };
                    let dc = push_inst(
                        func,
                        &mut cur_insts,
                        IrType::Int64,
                        IrOp::ConstInt(delta.abs()),
                    );
                    let iop = if delta >= 0 {
                        IrOp::IntAdd(raw_a, dc)
                    } else {
                        IrOp::IntSub(raw_a, dc)
                    };
                    let raw = push_inst(func, &mut cur_insts, IrType::Int64, iop);
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(raw),
                    });
                    fold_next_check_exc = true;
                    continue;
                }
                IrOp::GetItem(arr, idx) => {
                    if let Some(ckey) = resolve_orig_container(*arr)
                        && let Some(&(ptr_loc, len_loc, kind)) = pin_locals.get(&ckey)
                    {
                        let mapped_arr = map_v(*arr, &val_map);
                        let mapped_idx = map_v(*idx, &val_map);
                        let raw_idx = if let Some(&(ri, _)) = fast_raw_i64.get(&mapped_idx) {
                            ri
                        } else {
                            emit_raw_i64_idx(
                                func,
                                &mut cur_insts,
                                mapped_idx,
                                *idx,
                                &orig_def_op,
                                &orig_def_ty,
                                &val_map,
                            )
                        };
                        let ptr_v = push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::LoadLocal(ptr_loc),
                        );

                        let proof = access_proofs
                            .get(&(orig_b, i_idx))
                            .copied()
                            .unwrap_or(AccessBoundProof::Unknown);
                        let is_bce =
                            bce_proved.contains(&ckey) || proof == AccessBoundProof::ProvenInBounds;

                        if is_bce {
                            emit_buf_load_boxed(
                                func,
                                &mut cur_insts,
                                new_res,
                                kind,
                                ptr_v,
                                raw_idx,
                            );
                            fold_next_check_exc = true;
                            continue;
                        }

                        // Tier-1 Pinned Inline-Checked Access:
                        // - Tier-1b (`ProvenNonNeg`): single `raw_idx < len_v` check -> `BufLoad*`
                        // - Tier-1a (`Unknown`): inline negative wrap (`if idx < 0 { idx + len }`)
                        //   + `0 <= eff_idx < len_v` -> `BufLoad*` (cold `slow_op_bb` ONLY on OOB!)
                        let len_v = push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::LoadLocal(len_loc),
                        );

                        let fast_op_bb = func.new_block();
                        let slow_op_bb = func.new_block();
                        let cont_bb = func.new_block();
                        let slot_ty = kind_ir_type(kind);
                        let res_slot = func.new_local(
                            format!("__buf_res_{}", func.locals.len()),
                            slot_ty,
                            None,
                            false,
                            false,
                        );

                        let eff_idx_for_fast = if proof == AccessBoundProof::ProvenNonNeg {
                            let lt_len = push_inst(
                                func,
                                &mut cur_insts,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, raw_idx, len_v),
                            );
                            func.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
                            func.blocks[cur_fast_bb.index()].terminator =
                                Terminator::branch(lt_len, fast_op_bb, slow_op_bb);
                            raw_idx
                        } else {
                            let eff_slot = func.new_local(
                                format!("__eff_idx_{}", func.locals.len()),
                                IrType::Int64,
                                None,
                                false,
                                false,
                            );
                            let zero_v =
                                push_inst(func, &mut cur_insts, IrType::Int64, IrOp::ConstInt(0));
                            let is_neg = push_inst(
                                func,
                                &mut cur_insts,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, raw_idx, zero_v),
                            );
                            let pos_bb = func.new_block();
                            let neg_bb = func.new_block();
                            let chk_hi_bb = func.new_block();
                            func.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
                            func.blocks[cur_fast_bb.index()].terminator =
                                Terminator::branch(is_neg, neg_bb, pos_bb);

                            func.emit(pos_bb, IrType::Dyn, IrOp::StoreLocal(eff_slot, raw_idx));
                            func.terminate(pos_bb, Terminator::jump(chk_hi_bb));

                            let wrapped =
                                func.emit(neg_bb, IrType::Int64, IrOp::IntAdd(raw_idx, len_v));
                            func.emit(neg_bb, IrType::Dyn, IrOp::StoreLocal(eff_slot, wrapped));
                            let w_ge0 = func.emit(
                                neg_bb,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::GtE, wrapped, zero_v),
                            );
                            func.terminate(
                                neg_bb,
                                Terminator::branch(w_ge0, chk_hi_bb, slow_op_bb),
                            );

                            let eff_v =
                                func.emit(chk_hi_bb, IrType::Int64, IrOp::LoadLocal(eff_slot));
                            let lt_len = func.emit(
                                chk_hi_bb,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, eff_v, len_v),
                            );
                            func.terminate(
                                chk_hi_bb,
                                Terminator::branch(lt_len, fast_op_bb, slow_op_bb),
                            );
                            eff_v
                        };

                        // fast_op_bb: direct raw BufLoad* -> store unboxed scalar to typed `res_slot`!
                        let mut f_insts = Vec::with_capacity(2);
                        let raw_fv =
                            emit_buf_load_raw(func, &mut f_insts, kind, ptr_v, eff_idx_for_fast);
                        push_inst(
                            func,
                            &mut f_insts,
                            IrType::Dyn,
                            IrOp::StoreLocal(res_slot, raw_fv),
                        );
                        func.blocks[fast_op_bb.index()].insts = f_insts;
                        func.terminate(fast_op_bb, Terminator::jump(cont_bb));

                        // slow_op_bb: sunk SetLine + sunk BoxInt(raw_idx) + GetItem + CheckExc -> unwind + Unbox*!
                        if let Some(ln) = last_line {
                            func.emit(slow_op_bb, IrType::Dyn, IrOp::SetLine(ln));
                        }
                        let slow_idx = func.emit(slow_op_bb, IrType::Dyn, IrOp::BoxInt(raw_idx));
                        let sv =
                            func.emit(slow_op_bb, IrType::Dyn, IrOp::GetItem(mapped_arr, slow_idx));
                        let slow_store_bb = if let Some(ub) = next_exc_unwind {
                            let chk = func.emit(slow_op_bb, IrType::Bool, IrOp::CheckExc);
                            let unbox_bb = func.new_block();
                            let unwind_target = get_or_build_exit_target(
                                func,
                                ub,
                                lp,
                                &bb_map,
                                guarded_live_in,
                                priv_live_in_dyn,
                                live_in_map,
                                priv_local_map,
                                &mut exit_trampolines,
                            );
                            func.terminate(
                                slow_op_bb,
                                Terminator::Branch {
                                    cond: chk,
                                    then_bb: unwind_target,
                                    else_bb: unbox_bb,
                                    then_args: Vec::new(),
                                    else_args: Vec::new(),
                                },
                            );
                            fold_next_check_exc = true;
                            unbox_bb
                        } else {
                            slow_op_bb
                        };
                        let raw_sv = emit_unbox_kind(func, slow_store_bb, kind, sv);
                        func.emit(
                            slow_store_bb,
                            IrType::Dyn,
                            IrOp::StoreLocal(res_slot, raw_sv),
                        );
                        func.terminate(slow_store_bb, Terminator::jump(cont_bb));

                        // cont_bb: load typed scalar -> box -> `new_res` (enables full post-`unbox`!).
                        cur_fast_bb = cont_bb;
                        let loaded_raw =
                            push_inst(func, &mut cur_insts, slot_ty, IrOp::LoadLocal(res_slot));
                        let box_op = match slot_ty {
                            IrType::Bool => IrOp::BoxBool(loaded_raw),
                            IrType::Float64 => IrOp::BoxFloat(loaded_raw),
                            _ => IrOp::BoxInt(loaded_raw),
                        };
                        cur_insts.push(IrInst {
                            result: new_res,
                            ty: IrType::Dyn,
                            op: box_op,
                        });
                        continue;
                    }
                }
                IrOp::SetItem(arr, idx, val) => {
                    let env = FastCloneEnv {
                        lp,
                        analysis,
                        bounds,
                        pure_dim_bounded,
                        val_map: &val_map,
                        orig_def_op: &orig_def_op,
                        orig_def_ty: &orig_def_ty,
                        cell_locals: &cell_locals,
                        fast_raw_i64: &fast_raw_i64,
                        bb_map: &bb_map,
                    };
                    if emit_fast_setitem(
                        func,
                        &env,
                        orig_b,
                        i_idx,
                        *arr,
                        *idx,
                        *val,
                        new_res,
                        last_line,
                        term_exc_branch,
                        next_exc_unwind,
                        &mut cur_fast_bb,
                        &mut cur_insts,
                        &mut fold_next_check_exc,
                        &mut exit_trampolines,
                    ) {
                        continue;
                    }
                }
                IrOp::CallDirect {
                    func: target_id,
                    args,
                } => {
                    let env = FastCloneEnv {
                        lp,
                        analysis,
                        bounds,
                        pure_dim_bounded,
                        val_map: &val_map,
                        orig_def_op: &orig_def_op,
                        orig_def_ty: &orig_def_ty,
                        cell_locals: &cell_locals,
                        fast_raw_i64: &fast_raw_i64,
                        bb_map: &bb_map,
                    };
                    if emit_fast_call_direct(
                        func,
                        &env,
                        *target_id,
                        args,
                        inst.ty,
                        new_res,
                        all_fns,
                        next_fn_id,
                        noguard_clones,
                        new_fns,
                        &mut cur_fast_bb,
                        &mut cur_insts,
                    ) {
                        continue;
                    }
                }
                _ => {}
            }

            // Default: clone instruction with mapped ValueIds.
            let mut op = inst.op.clone();
            visit_op_uses_mut_pub(&mut op, |v| {
                if let Some(&mv) = val_map.get(v) {
                    *v = mv;
                }
            });
            cur_insts.push(IrInst {
                result: new_res,
                ty: inst.ty,
                op,
            });
        }

        func.blocks[cur_fast_bb.index()].insts = cur_insts;
        let mapped_term = match obb.terminator {
            Terminator::Jump(t, _) => Terminator::jump(get_or_build_exit_target(
                func,
                t,
                lp,
                &bb_map,
                guarded_live_in,
                priv_live_in_dyn,
                live_in_map,
                priv_local_map,
                &mut exit_trampolines,
            )),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => {
                let tb = get_or_build_exit_target(
                    func,
                    then_bb,
                    lp,
                    &bb_map,
                    guarded_live_in,
                    priv_live_in_dyn,
                    live_in_map,
                    priv_local_map,
                    &mut exit_trampolines,
                );
                let eb = get_or_build_exit_target(
                    func,
                    else_bb,
                    lp,
                    &bb_map,
                    guarded_live_in,
                    priv_live_in_dyn,
                    live_in_map,
                    priv_local_map,
                    &mut exit_trampolines,
                );
                Terminator::Branch {
                    cond: map_v(cond, &val_map),
                    then_bb: tb,
                    else_bb: eb,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                }
            }
            Terminator::Return(rv) => Terminator::Return(map_v(rv, &val_map)),
            Terminator::Unreachable => Terminator::Unreachable,
        };
        func.blocks[cur_fast_bb.index()].terminator = mapped_term;
    }

    finalize_fast_loop(
        func,
        lp,
        loop_defs,
        guard_entry,
        cur_guard,
        &bb_map,
        &exit_trampolines,
    )
}
