//! Phase 7 of loop specialization: preheader guard chain synthesis (`CheckGlobalEpoch`,
//! container pinning, invariant integer guards, live-in accumulator guards, and hoisted BCE).

use rustc_hash::FxHashSet;

use pyc_ir::{BlockId, CmpKind, IrFunction, IrOp, IrType, LocalId, Terminator};

use super::analyze::LoopAnalysis;
use super::bounds::LoopBounds;
use super::{ContainerKey, NaturalLoop, SAFE_IDX_BOUND};

pub(super) struct PreheaderPlan {
    pub(super) guard_entry: BlockId,
    pub(super) cur_guard: BlockId,
    pub(super) pure_dim_bounded: bool,
    pub(super) folded_pos_loc: Option<LocalId>,
}

pub(super) fn emit_preheader_guards(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    analysis: &LoopAnalysis,
    bounds: &mut LoopBounds,
) -> PreheaderPlan {
    let has_guarded_pure_call = analysis.has_guarded_pure_call;
    let final_containers = &analysis.final_containers;
    let guarded_live_in = &analysis.guarded_live_in;
    let priv_live_in_dyn = &analysis.priv_live_in_dyn;
    let inv_int_list = &analysis.inv_int_list;

    let range_info = &bounds.range_info;
    let bce_proved = &mut bounds.bce_proved;
    let bce_2d_proved = &bounds.bce_2d_proved;
    let bce_2d_dim = bounds.bce_2d_dim;
    let pure_call_dim_loc = bounds.pure_call_dim_loc;
    let scev_dim_checks = &bounds.scev_dim_checks;
    let pin_locals = &bounds.pin_locals;
    let pin_int_map = &bounds.pin_int_map;
    let priv_local_map = &bounds.priv_local_map;
    let live_in_map = &bounds.live_in_map;

    // 7. Build preheader guard chain (`guard_entry -> ... -> fast_header`, fallback -> `lp.header`).
    let guard_entry = func.new_block();
    let mut cur_guard = guard_entry;

    // 7.0. Phase 27: Hoist `CheckGlobalEpoch` ONCE into preheader if fast loop calls any
    //      global-bound pure specialized function (`eval_a$i64_i64`), guaranteeing monkey-patch soundness!
    if has_guarded_pure_call {
        let ep_ok = func.emit(cur_guard, IrType::Bool, IrOp::CheckGlobalEpoch);
        let next_bb = func.new_block();
        func.terminate(cur_guard, Terminator::branch(ep_ok, next_bb, lp.header));
        cur_guard = next_bb;
    }

    // 7.0b. If pure specialized callees take `zero_to_dim` counters, guard `0 <= dim <= SAFE_IDX_BOUND`
    //       once in preheader so overflow-free interval proofs hold on `dim`-bounded counters!
    let mut pure_dim_bounded = false;
    if let Some(dim_loc) = pure_call_dim_loc {
        if pin_int_map.contains_key(&dim_loc) {
            pure_dim_bounded = true;
        } else if func.locals[dim_loc.index()].ty == IrType::Int64 {
            let dim_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(dim_loc));
            let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
            let ge0 = func.emit(
                cur_guard,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::GtE, dim_v, zero),
            );
            let chk_hi = func.new_block();
            func.terminate(cur_guard, Terminator::branch(ge0, chk_hi, lp.header));
            cur_guard = chk_hi;

            let max_v = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(SAFE_IDX_BOUND));
            let le_max = func.emit(
                cur_guard,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::LtE, dim_v, max_v),
            );
            let next_bb = func.new_block();
            func.terminate(cur_guard, Terminator::branch(le_max, next_bb, lp.header));
            cur_guard = next_bb;
            pure_dim_bounded = true;
        }
    }

    // 7a. Pin every container.
    for &(ckey, writable, kind) in final_containers {
        let (ptr_loc, len_loc, _) = pin_locals[&ckey];
        let c_val = match ckey {
            ContainerKey::Local(loc) => func.emit(cur_guard, IrType::Dyn, IrOp::LoadLocal(loc)),
            ContainerKey::Val(v) => v,
        };
        let ptr_v = func.emit(
            cur_guard,
            IrType::Int64,
            IrOp::PinBuffer {
                container: c_val,
                kind,
                writable,
                len_local: len_loc,
            },
        );
        func.emit(cur_guard, IrType::Dyn, IrOp::StoreLocal(ptr_loc, ptr_v));
        let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
        let ok = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::NotEq, ptr_v, zero),
        );
        let next_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ok,
                then_bb: next_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = next_bb;
    }

    // 7b. Guard loop-invariant integer locals (`IsInt` + `0 <= val <= 10^9`).
    for &orig_loc in inv_int_list {
        let pin_loc = pin_int_map[&orig_loc];
        let dv = func.emit(cur_guard, IrType::Dyn, IrOp::LoadLocal(orig_loc));
        let is_i = func.emit(cur_guard, IrType::Bool, IrOp::IsInt(dv));
        let unbox_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: is_i,
                then_bb: unbox_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = unbox_bb;

        let raw = func.emit(cur_guard, IrType::Int64, IrOp::UnboxInt(dv));
        let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
        let ge0 = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, raw, zero),
        );
        let chk_hi = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ge0,
                then_bb: chk_hi,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = chk_hi;

        let max_v = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(SAFE_IDX_BOUND));
        let le_max = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::LtE, raw, max_v),
        );
        func.emit(cur_guard, IrType::Dyn, IrOp::StoreLocal(pin_loc, raw));
        let next_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: le_max,
                then_bb: next_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = next_bb;
    }

    // 7c. Guard live-in accumulators (`IsFloat` / `IsInt`) and unbox into typed fast locals.
    for &(orig_loc, ty) in guarded_live_in {
        let (fast_loc, _) = live_in_map[&orig_loc];
        let dv = func.emit(cur_guard, IrType::Dyn, IrOp::LoadLocal(orig_loc));
        let guard_op = if ty == IrType::Float64 {
            IrOp::IsFloat(dv)
        } else {
            IrOp::IsInt(dv)
        };
        let ok = func.emit(cur_guard, IrType::Bool, guard_op);
        let unbox_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ok,
                then_bb: unbox_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = unbox_bb;

        let unbox_op = if ty == IrType::Float64 {
            IrOp::UnboxFloat(dv)
        } else {
            IrOp::UnboxInt(dv)
        };
        let raw = func.emit(cur_guard, ty, unbox_op);
        func.emit(cur_guard, IrType::Dyn, IrOp::StoreLocal(fast_loc, raw));
    }

    // 7c2. Guard live-in `Int64`-hinted accumulators (`IsInt`) and copy into private `Dyn` locals
    //      via `BoxInt(UnboxInt(v))` (int-seeded for `checked_i64` with ZERO BigInt truncation!).
    for &orig_loc in priv_live_in_dyn {
        let priv_loc = priv_local_map[&orig_loc];
        let dv = func.emit(cur_guard, IrType::Dyn, IrOp::LoadLocal(orig_loc));
        let ok = func.emit(cur_guard, IrType::Bool, IrOp::IsInt(dv));
        let seed_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ok,
                then_bb: seed_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = seed_bb;
        let raw = func.emit(cur_guard, IrType::Int64, IrOp::UnboxInt(dv));
        let boxed = func.emit(cur_guard, IrType::Dyn, IrOp::BoxInt(raw));
        func.emit(cur_guard, IrType::Dyn, IrOp::StoreLocal(priv_loc, boxed));
    }

    // 7d. Hoisted Preheader BCE checks for 1D range-indexed containers!
    let mut folded_pos_loc: Option<LocalId> = None;
    if let Some(rinfo) = range_info
        && !bce_proved.is_empty()
    {
        if let Some(pos_loc) = rinfo.step_pos_loc {
            let pos_v = func.emit(cur_guard, IrType::Bool, IrOp::LoadLocal(pos_loc));
            let next_bb = func.new_block();
            func.terminate(
                cur_guard,
                Terminator::Branch {
                    cond: pos_v,
                    then_bb: next_bb,
                    else_bb: lp.header,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            cur_guard = next_bb;
            folded_pos_loc = Some(pos_loc);
        }

        let cur_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(rinfo.cur_loc));
        let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
        let ge0 = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, cur_v, zero),
        );
        let next_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ge0,
                then_bb: next_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = next_bb;

        let stop_i64_loc = pin_int_map
            .get(&rinfo.stop_loc)
            .copied()
            .unwrap_or(rinfo.stop_loc);
        let stop_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(stop_i64_loc));
        for &(ckey, _, _) in final_containers {
            if !bce_proved.contains(&ckey) {
                continue;
            }
            let (_, len_loc, _) = pin_locals[&ckey];
            let len_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(len_loc));
            let in_len = func.emit(
                cur_guard,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::LtE, stop_v, len_v),
            );
            let next_bb2 = func.new_block();
            func.terminate(
                cur_guard,
                Terminator::Branch {
                    cond: in_len,
                    then_bb: next_bb2,
                    else_bb: lp.header,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            cur_guard = next_bb2;
        }
    }

    // 7e. Hoisted Preheader 2D BCE checks (`0 <= dim <= 10^9` AND `dim * dim <= len`)!
    if let Some(dim_loc) = bce_2d_dim
        && !bce_2d_proved.is_empty()
    {
        let dim_i64_loc = pin_int_map.get(&dim_loc).copied().unwrap_or(dim_loc);
        let dim_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(dim_i64_loc));
        let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
        let ge0 = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, dim_v, zero),
        );
        let chk_hi = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ge0,
                then_bb: chk_hi,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = chk_hi;

        let max_v = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(SAFE_IDX_BOUND));
        let le_max = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::LtE, dim_v, max_v),
        );
        let chk_sq = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: le_max,
                then_bb: chk_sq,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = chk_sq;

        let sq_v = func.emit(cur_guard, IrType::Int64, IrOp::IntMul(dim_v, dim_v));
        for &(ckey, _, _) in final_containers {
            if !bce_2d_proved.contains(&ckey) {
                continue;
            }
            let (_, len_loc, _) = pin_locals[&ckey];
            let len_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(len_loc));
            let in_len = func.emit(
                cur_guard,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::LtE, sq_v, len_v),
            );
            let next_bb2 = func.new_block();
            func.terminate(
                cur_guard,
                Terminator::Branch {
                    cond: in_len,
                    then_bb: next_bb2,
                    else_bb: lp.header,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            cur_guard = next_bb2;
            bce_proved.insert(ckey);
        }
    }

    // 7f. Phase 28 SCEV Preheader `0 <= dim <= SAFE_IDX_BOUND` and `dim <= len(c)` checks!
    if !scev_dim_checks.is_empty() {
        let mut checked_dims: FxHashSet<LocalId> = pin_int_map.keys().copied().collect();
        for &(ckey, dim_loc) in scev_dim_checks {
            let dim_i64_loc = pin_int_map.get(&dim_loc).copied().unwrap_or(dim_loc);
            let dim_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(dim_i64_loc));
            if checked_dims.insert(dim_loc) {
                let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
                let ge0 = func.emit(
                    cur_guard,
                    IrType::Bool,
                    IrOp::IntCmp(CmpKind::GtE, dim_v, zero),
                );
                let chk_hi = func.new_block();
                func.terminate(cur_guard, Terminator::branch(ge0, chk_hi, lp.header));
                cur_guard = chk_hi;

                let max_v = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(SAFE_IDX_BOUND));
                let le_max = func.emit(
                    cur_guard,
                    IrType::Bool,
                    IrOp::IntCmp(CmpKind::LtE, dim_v, max_v),
                );
                let next_bb = func.new_block();
                func.terminate(cur_guard, Terminator::branch(le_max, next_bb, lp.header));
                cur_guard = next_bb;
            }
            if let Some(&(_, len_loc, _)) = pin_locals.get(&ckey) {
                let len_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(len_loc));
                let in_len = func.emit(
                    cur_guard,
                    IrType::Bool,
                    IrOp::IntCmp(CmpKind::LtE, dim_v, len_v),
                );
                let next_bb = func.new_block();
                func.terminate(cur_guard, Terminator::branch(in_len, next_bb, lp.header));
                cur_guard = next_bb;
            }
        }
    }

    PreheaderPlan {
        guard_entry,
        cur_guard,
        pure_dim_bounded,
        folded_pos_loc,
    }
}
