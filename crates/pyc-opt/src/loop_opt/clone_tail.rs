//! Phase 8B of loop specialization: pinned `SetItem` lowering, pure callee inlining /
//! `$noguard` redirection, preheader wiring, and SSA leak verification.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, CmpKind, FuncId, IrFunction, IrInst, IrOp, IrType, Terminator, ValueId};

use crate::passes::visit_op_uses_pub;
use crate::scev::AccessBoundProof;

use super::clone_body::{FastCloneEnv, get_or_build_exit_target};
use super::helpers::{
    can_inline_pure_callee_in_fast_loop, emit_buf_store, emit_raw_i64_idx, emit_raw_store_val,
    inline_pure_callee_in_fast_loop, push_inst,
};
use super::{BUF_KIND_I64, NaturalLoop, SAFE_IDX_BOUND};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_fast_setitem(
    func: &mut IrFunction,
    env: &FastCloneEnv<'_>,
    orig_b: BlockId,
    i_idx: usize,
    arr: ValueId,
    idx: ValueId,
    val: ValueId,
    new_res: ValueId,
    last_line: Option<u32>,
    term_exc_branch: Option<(ValueId, BlockId, BlockId)>,
    next_exc_unwind: Option<BlockId>,
    cur_fast_bb: &mut BlockId,
    cur_insts: &mut Vec<IrInst>,
    fold_next_check_exc: &mut bool,
    exit_trampolines: &mut FxHashMap<BlockId, BlockId>,
) -> bool {
    if let Some(ckey) = env.resolve_orig_container(arr)
        && let Some(&(ptr_loc, len_loc, kind)) = env.bounds.pin_locals.get(&ckey)
    {
        let mapped_arr = env.map_v(arr);
        let mapped_idx = env.map_v(idx);
        let mapped_val = env.map_v(val);
        let raw_idx = if let Some(&(ri, _)) = env.fast_raw_i64.get(&mapped_idx) {
            ri
        } else {
            emit_raw_i64_idx(
                func,
                cur_insts,
                mapped_idx,
                idx,
                env.orig_def_op,
                env.orig_def_ty,
                env.val_map,
            )
        };
        // Determine if storing into `BUF_KIND_I64` requires an inline `IsInt` guard
        // so a >48-bit BigInt / widened value safely triggers slow `SetItem` + OSR!
        let val_is_guaranteed_i64 = kind != BUF_KIND_I64
            || env.orig_def_ty.get(&val) == Some(&IrType::Int64)
            || matches!(
                env.orig_def_op.get(&val),
                Some(IrOp::BoxInt(_) | IrOp::ConstInt(_))
            )
            || matches!(
                env.orig_def_op.get(&val),
                Some(IrOp::GetItem(src_arr, _))
                    if env.resolve_orig_container(*src_arr)
                        .and_then(|sk| env.bounds.pin_locals.get(&sk))
                        .is_some_and(|&(_, _, skind)| skind == BUF_KIND_I64)
            );
        let ptr_v = push_inst(func, cur_insts, IrType::Int64, IrOp::LoadLocal(ptr_loc));

        let proof = env
            .bounds
            .access_proofs
            .get(&(orig_b, i_idx))
            .copied()
            .unwrap_or(AccessBoundProof::Unknown);
        let is_bce =
            env.bounds.bce_proved.contains(&ckey) || proof == AccessBoundProof::ProvenInBounds;

        if is_bce && val_is_guaranteed_i64 {
            let raw_val = emit_raw_store_val(
                func,
                cur_insts,
                kind,
                mapped_val,
                val,
                env.orig_def_op,
                env.orig_def_ty,
                env.val_map,
            );
            emit_buf_store(func, cur_insts, new_res, kind, ptr_v, raw_idx, raw_val);
            *fold_next_check_exc = true;
            return true;
        }

        // Tier-1 Pinned Inline-Checked Store (+ inline `IsInt` guard when storing
        // potentially-overflowing `Dyn` ints into `ListStorage::Int64`!).
        let len_v = push_inst(func, cur_insts, IrType::Int64, IrOp::LoadLocal(len_loc));
        let fast_op_bb = func.new_block();
        let slow_op_bb = func.new_block();
        let cont_bb = func.new_block();

        // If `!val_is_guaranteed_i64`, check `IsInt(mapped_val)` first; on failure
        // go to `slow_op_bb` so `SetItem` can widen storage and OSR-exit cleanly.
        if !val_is_guaranteed_i64 {
            let ok_val = push_inst(func, cur_insts, IrType::Bool, IrOp::IsInt(mapped_val));
            let idx_chk_bb = func.new_block();
            func.blocks[(*cur_fast_bb).index()].insts = std::mem::take(cur_insts);
            func.blocks[(*cur_fast_bb).index()].terminator =
                Terminator::branch(ok_val, idx_chk_bb, slow_op_bb);
            *cur_fast_bb = idx_chk_bb;
        }

        let eff_idx_for_fast = if is_bce {
            func.blocks[(*cur_fast_bb).index()].insts = std::mem::take(cur_insts);
            func.blocks[(*cur_fast_bb).index()].terminator = Terminator::jump(fast_op_bb);
            raw_idx
        } else if proof == AccessBoundProof::ProvenNonNeg {
            let lt_len = push_inst(
                func,
                cur_insts,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::Lt, raw_idx, len_v),
            );
            func.blocks[(*cur_fast_bb).index()].insts = std::mem::take(cur_insts);
            func.blocks[(*cur_fast_bb).index()].terminator =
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
            let zero_v = push_inst(func, cur_insts, IrType::Int64, IrOp::ConstInt(0));
            let is_neg = push_inst(
                func,
                cur_insts,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::Lt, raw_idx, zero_v),
            );
            let pos_bb = func.new_block();
            let neg_bb = func.new_block();
            let chk_hi_bb = func.new_block();
            func.blocks[(*cur_fast_bb).index()].insts = std::mem::take(cur_insts);
            func.blocks[(*cur_fast_bb).index()].terminator =
                Terminator::branch(is_neg, neg_bb, pos_bb);

            func.emit(pos_bb, IrType::Dyn, IrOp::StoreLocal(eff_slot, raw_idx));
            func.terminate(pos_bb, Terminator::jump(chk_hi_bb));

            let wrapped = func.emit(neg_bb, IrType::Int64, IrOp::IntAdd(raw_idx, len_v));
            func.emit(neg_bb, IrType::Dyn, IrOp::StoreLocal(eff_slot, wrapped));
            let w_ge0 = func.emit(
                neg_bb,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::GtE, wrapped, zero_v),
            );
            func.terminate(neg_bb, Terminator::branch(w_ge0, chk_hi_bb, slow_op_bb));

            let eff_v = func.emit(chk_hi_bb, IrType::Int64, IrOp::LoadLocal(eff_slot));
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

        let mut f_insts = Vec::with_capacity(3);
        let raw_val = emit_raw_store_val(
            func,
            &mut f_insts,
            kind,
            mapped_val,
            val,
            env.orig_def_op,
            env.orig_def_ty,
            env.val_map,
        );
        let dummy = ValueId(func.next_value);
        func.next_value = func.next_value.saturating_add(1);
        emit_buf_store(
            func,
            &mut f_insts,
            dummy,
            kind,
            ptr_v,
            eff_idx_for_fast,
            raw_val,
        );
        func.blocks[fast_op_bb.index()].insts = f_insts;
        func.terminate(fast_op_bb, Terminator::jump(cont_bb));

        if let Some(ln) = last_line {
            func.emit(slow_op_bb, IrType::Dyn, IrOp::SetLine(ln));
        }
        let slow_idx = func.emit(slow_op_bb, IrType::Dyn, IrOp::BoxInt(raw_idx));
        func.emit(
            slow_op_bb,
            IrType::Dyn,
            IrOp::SetItem(mapped_arr, slow_idx, mapped_val),
        );

        // After cold slow `SetItem`: OSR-exit directly to `next_orig_bb` instead of
        // re-pinning and merging back into `cont_bb`, keeping `ptr_loc`/`len_loc`
        // 100% loop-invariant across all inner loops.
        let slow_after_exc_bb = if let Some((_, _, next_orig_bb)) = term_exc_branch {
            let osr_bb = func.new_block();
            for &(orig_loc, ty) in &env.analysis.guarded_live_in {
                let (fast_loc, _) = env.bounds.live_in_map[&orig_loc];
                let rv = func.emit(osr_bb, ty, IrOp::LoadLocal(fast_loc));
                let boxed = if ty == IrType::Float64 {
                    func.emit(osr_bb, IrType::Dyn, IrOp::BoxFloat(rv))
                } else {
                    func.emit(osr_bb, IrType::Dyn, IrOp::BoxInt(rv))
                };
                func.emit(osr_bb, IrType::Dyn, IrOp::StoreLocal(orig_loc, boxed));
            }
            for (&orig_loc, &priv_loc) in &env.bounds.priv_local_map {
                let dv = func.emit(osr_bb, IrType::Dyn, IrOp::LoadLocal(priv_loc));
                func.emit(osr_bb, IrType::Dyn, IrOp::StoreLocal(orig_loc, dv));
            }
            func.terminate(osr_bb, Terminator::jump(next_orig_bb));
            osr_bb
        } else {
            cont_bb
        };

        if let Some(ub) = next_exc_unwind {
            let chk = func.emit(slow_op_bb, IrType::Bool, IrOp::CheckExc);
            let unwind_target = get_or_build_exit_target(
                func,
                ub,
                env.lp,
                env.bb_map,
                &env.analysis.guarded_live_in,
                &env.analysis.priv_live_in_dyn,
                &env.bounds.live_in_map,
                &env.bounds.priv_local_map,
                exit_trampolines,
            );
            func.terminate(
                slow_op_bb,
                Terminator::Branch {
                    cond: chk,
                    then_bb: unwind_target,
                    else_bb: slow_after_exc_bb,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            *fold_next_check_exc = true;
        } else {
            func.terminate(slow_op_bb, Terminator::jump(slow_after_exc_bb));
        }

        *cur_fast_bb = cont_bb;
        cur_insts.push(IrInst {
            result: new_res,
            ty: IrType::Dyn,
            op: IrOp::ConstNone,
        });
        return true;
    }

    false
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_fast_call_direct(
    func: &mut IrFunction,
    env: &FastCloneEnv<'_>,
    target_id: FuncId,
    args: &[ValueId],
    inst_ty: IrType,
    new_res: ValueId,
    all_fns: &[IrFunction],
    next_fn_id: &mut u32,
    noguard_clones: &mut FxHashMap<FuncId, FuncId>,
    new_fns: &mut Vec<IrFunction>,
    cur_fast_bb: &mut BlockId,
    cur_insts: &mut Vec<IrInst>,
) -> bool {
    if let Some(callee) = all_fns.get(target_id.index()) {
        let mapped_args: Vec<ValueId> = args.iter().map(|&a| env.map_v(a)).collect();
        // Compute proven `[0, SAFE_IDX_BOUND]` intervals for args from `env.bounds.zero_to_dim_all`.
        let arg_ranges: Vec<Option<(i128, i128)>> = args
            .iter()
            .map(|&orig_a| {
                if env.pure_dim_bounded {
                    let mut cur = orig_a;
                    for _ in 0..3 {
                        match env.orig_def_op.get(&cur) {
                            Some(IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s)) => {
                                cur = *s;
                            }
                            Some(IrOp::LoadLocal(l)) if env.bounds.zero_to_dim_all.contains(l) => {
                                return Some((0, SAFE_IDX_BOUND as i128));
                            }
                            Some(IrOp::ConstInt(k)) => {
                                return Some((*k as i128, *k as i128));
                            }
                            _ => break,
                        }
                    }
                }
                None
            })
            .collect();

        if can_inline_pure_callee_in_fast_loop(callee, &arg_ranges) {
            let cont_bb = inline_pure_callee_in_fast_loop(
                func,
                *cur_fast_bb,
                std::mem::take(cur_insts),
                callee,
                &mapped_args,
                new_res,
            );
            *cur_fast_bb = cont_bb;
            *cur_insts = std::mem::take(&mut func.blocks[(*cur_fast_bb).index()].insts);
            return true;
        }

        // Not statically inlineable: redirect to an epoch-free `$noguard` clone
        // since the loop preheader already verified `CheckGlobalEpoch == 0`.
        let call_target = if callee.global_name.is_some() {
            *noguard_clones.entry(target_id).or_insert_with(|| {
                let nid = FuncId(*next_fn_id);
                *next_fn_id = next_fn_id.saturating_add(1);
                let mut cloned = callee.clone();
                cloned.id = nid;
                cloned.name = format!("{}$noguard", callee.name);
                cloned.global_name = None;
                new_fns.push(cloned);
                nid
            })
        } else {
            target_id
        };
        cur_insts.push(IrInst {
            result: new_res,
            ty: inst_ty,
            op: IrOp::CallDirect {
                func: call_target,
                args: mapped_args,
            },
        });
        return true;
    }

    false
}

pub(super) fn finalize_fast_loop(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    loop_defs: &FxHashSet<ValueId>,
    guard_entry: BlockId,
    cur_guard: BlockId,
    bb_map: &FxHashMap<BlockId, BlockId>,
    exit_trampolines: &FxHashMap<BlockId, BlockId>,
) -> Option<BlockId> {
    // Connect final guard block -> fast loop header!
    let fast_header = bb_map[&lp.header];
    func.terminate(cur_guard, Terminator::jump(fast_header));

    // Redirect all external predecessors of `lp.header` -> `guard_entry`!
    for &pred in &lp.outside_preds {
        match &mut func.blocks[pred.index()].terminator {
            Terminator::Jump(t, _) => {
                if *t == lp.header {
                    *t = guard_entry;
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == lp.header {
                    *then_bb = guard_entry;
                }
                if *else_bb == lp.header {
                    *else_bb = guard_entry;
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    // Ensure no SSA value defined inside `lp.body` leaks directly out to an exit block.
    let mut leaked = false;
    let fast_set: FxHashSet<BlockId> = bb_map
        .values()
        .copied()
        .chain(exit_trampolines.values().copied())
        .collect();
    for bb in &func.blocks {
        if lp.body.contains(&bb.id) || fast_set.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            visit_op_uses_pub(&inst.op, |u| {
                if loop_defs.contains(&u) {
                    leaked = true;
                }
            });
        }
        match bb.terminator {
            Terminator::Branch { cond, .. } if loop_defs.contains(&cond) => leaked = true,
            Terminator::Return(rv) if loop_defs.contains(&rv) => leaked = true,
            _ => {}
        }
    }
    if leaked {
        for &pred in &lp.outside_preds {
            match &mut func.blocks[pred.index()].terminator {
                Terminator::Jump(t, _) => {
                    if *t == guard_entry {
                        *t = lp.header;
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if *then_bb == guard_entry {
                        *then_bb = lp.header;
                    }
                    if *else_bb == guard_entry {
                        *else_bb = lp.header;
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
        return None;
    }

    Some(lp.header)
}
