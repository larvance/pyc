//! Fused buffer reductions (`sum`, `min`, `max`, `dot`, `norm2`, `sum_sq_diff`).

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BinOpKind, BlockId, IrFunction, IrOp, IrType, Terminator, ValueId};

use crate::passes::visit_op_uses_pub;

use super::{
    FUSED_RED_DOT, FUSED_RED_EXT_MUL, FUSED_RED_MAX, FUSED_RED_MIN, FUSED_RED_NORM2, FUSED_RED_SUM,
};

pub(super) fn fuse_reductions(
    func: &mut IrFunction,
    info: &crate::type_infer::FnTypeInfo,
    defined_globals: &FxHashSet<String>,
) -> bool {
    let mut changed = false;
    for _round in 0..8 {
        if !try_fuse_one_reduction(func, info, defined_globals) {
            break;
        }
        changed = true;
    }
    changed
}

struct ReduceCandidate {
    start_bb: BlockId,
    start_ii: usize,
    call_bb: BlockId,
    call_res: ValueId,
    after_bb: BlockId,
    op_tag: u8,
    a: ValueId,
    b: Option<ValueId>,
}

fn try_fuse_one_reduction(
    func: &mut IrFunction,
    info: &crate::type_infer::FnTypeInfo,
    defined_globals: &FxHashSet<String>,
) -> bool {
    let mut use_count: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut def_loc: FxHashMap<ValueId, (BlockId, usize)> = FxHashMap::default();
    let mut def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut pred_count: FxHashMap<BlockId, u32> = FxHashMap::default();
    let mut skip_blocks: FxHashSet<BlockId> = FxHashSet::default();

    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            def_loc.insert(inst.result, (bb.id, ii));
            def_op.insert(inst.result, inst.op.clone());
            visit_op_uses_pub(&inst.op, |u| {
                *use_count.entry(u).or_insert(0) += 1;
            });
        }
        match &bb.terminator {
            Terminator::Jump(t, args) => {
                *pred_count.entry(*t).or_insert(0) += 1;
                for &a in args {
                    *use_count.entry(a).or_insert(0) += 1;
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                then_args,
                else_args,
            } => {
                *use_count.entry(*cond).or_insert(0) += 1;
                *pred_count.entry(*then_bb).or_insert(0) += 1;
                *pred_count.entry(*else_bb).or_insert(0) += 1;
                for &a in then_args.iter().chain(else_args.iter()) {
                    *use_count.entry(a).or_insert(0) += 1;
                }
            }
            Terminator::Return(v) => {
                *use_count.entry(*v).or_insert(0) += 1;
            }
            Terminator::Unreachable => {}
        }
    }

    // Skip blocks inside existing fused fallback branches so we never re-fuse them.
    {
        let mut stack: Vec<BlockId> = Vec::new();
        for bb in &func.blocks {
            let has_fused = bb.insts.iter().any(|i| {
                matches!(
                    i.op,
                    IrOp::FusedBufEval { .. }
                        | IrOp::FusedBufReduce { .. }
                        | IrOp::FusedBufWhere { .. }
                )
            });
            if has_fused {
                skip_blocks.insert(bb.id);
                if let Terminator::Branch {
                    then_bb, else_bb, ..
                } = bb.terminator
                {
                    let stop_bb = match func.blocks[else_bb.index()].terminator {
                        Terminator::Jump(t, _) => Some(t),
                        _ => None,
                    };
                    stack.push(then_bb);
                    while let Some(cur) = stack.pop() {
                        if Some(cur) == stop_bb || !skip_blocks.insert(cur) {
                            continue;
                        }
                        match func.blocks[cur.index()].terminator {
                            Terminator::Jump(t, _) => stack.push(t),
                            Terminator::Branch {
                                then_bb: tb,
                                else_bb: eb,
                                ..
                            } => {
                                if tb != BlockId(1) {
                                    stack.push(tb);
                                }
                                if eb != BlockId(1) {
                                    stack.push(eb);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    let mut candidate: Option<ReduceCandidate> = None;

    for bb in &func.blocks {
        if skip_blocks.contains(&bb.id) {
            continue;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                kw_vals,
            } = &inst.op
            else {
                continue;
            };
            if args.len() != 1 || !kw_names.is_empty() || !kw_vals.is_empty() {
                continue;
            }
            let Some(IrOp::LoadGlobal(name)) = def_op.get(callee) else {
                continue;
            };
            let base_tag = match name.as_str() {
                "sum" => FUSED_RED_SUM,
                "min" => FUSED_RED_MIN,
                "max" => FUSED_RED_MAX,
                _ => continue,
            };
            if defined_globals.contains(name.as_str()) {
                continue;
            }
            let arg = args[0];
            if info.val_types.get(&arg).is_some_and(|t| t.is_unboxed()) {
                continue;
            }

            // Require clean post-call transition (`[CheckExc] + Branch` or direct `Jump`).
            let rem = &bb.insts[ii + 1..];
            let after_bb = match (rem, &bb.terminator) {
                (
                    [chk],
                    Terminator::Branch {
                        cond,
                        else_bb,
                        else_args,
                        ..
                    },
                ) if matches!(chk.op, IrOp::CheckExc)
                    && *cond == chk.result
                    && else_args.is_empty() =>
                {
                    *else_bb
                }
                ([], Terminator::Jump(t, jargs)) if jargs.is_empty() => *t,
                _ => continue,
            };

            // Check `sum(x * y)` -> zero-intermediate `FUSED_RED_DOT` / `FUSED_RED_NORM2`!
            if base_tag == FUSED_RED_SUM
                && use_count.get(&arg).copied().unwrap_or(0) == 1
                && let Some(&IrOp::DynBinOp(BinOpKind::Mul, x, y)) = def_op.get(&arg)
                && !info.val_types.get(&x).is_some_and(|t| t.is_unboxed())
                && !info.val_types.get(&y).is_some_and(|t| t.is_unboxed())
                && let Some(&(mul_bb, mul_ii)) = def_loc.get(&arg)
                && !skip_blocks.contains(&mul_bb)
            {
                let is_pure_between = |op: &IrOp| {
                    matches!(
                        op,
                        IrOp::LoadLocal(_)
                            | IrOp::LoadGlobal(_)
                            | IrOp::Copy(_)
                            | IrOp::SetLine(_)
                            | IrOp::CheckExc
                    )
                };
                let chain_ok = if mul_bb == bb.id {
                    mul_ii < ii
                        && bb.insts[mul_ii + 1..ii]
                            .iter()
                            .all(|i| is_pure_between(&i.op))
                } else if pred_count.get(&bb.id).copied().unwrap_or(0) == 1 {
                    let mbb = &func.blocks[mul_bb.index()];
                    let m_edge_ok = match &mbb.terminator {
                        Terminator::Branch {
                            else_bb, else_args, ..
                        } => *else_bb == bb.id && else_args.is_empty(),
                        Terminator::Jump(t, jargs) => *t == bb.id && jargs.is_empty(),
                        _ => false,
                    };
                    m_edge_ok
                        && mbb.insts[mul_ii + 1..]
                            .iter()
                            .all(|i| is_pure_between(&i.op))
                        && bb.insts[..ii].iter().all(|i| is_pure_between(&i.op))
                } else {
                    false
                };
                if chain_ok {
                    let same_var = x == y
                        || matches!(
                            (def_op.get(&x), def_op.get(&y)),
                            (Some(IrOp::LoadLocal(lx)), Some(IrOp::LoadLocal(ly))) if lx == ly
                        );
                    let tag = if same_var {
                        FUSED_RED_NORM2 | FUSED_RED_EXT_MUL
                    } else {
                        FUSED_RED_DOT | FUSED_RED_EXT_MUL
                    };
                    candidate = Some(ReduceCandidate {
                        start_bb: mul_bb,
                        start_ii: mul_ii,
                        call_bb: bb.id,
                        call_res: inst.result,
                        after_bb,
                        op_tag: tag,
                        a: x,
                        b: Some(y),
                    });
                    break;
                }
            }

            // Direct 1-arg `sum(a)` / `min(a)` / `max(a)` reduction fusion.
            candidate = Some(ReduceCandidate {
                start_bb: bb.id,
                start_ii: ii,
                call_bb: bb.id,
                call_res: inst.result,
                after_bb,
                op_tag: base_tag,
                a: arg,
                b: None,
            });
            break;
        }
        if candidate.is_some() {
            break;
        }
    }

    let Some(cand) = candidate else {
        return false;
    };

    let fast_try_bb = func.new_block();
    let fast_ok_bb = func.new_block();
    let slow_entry_bb = func.new_block();
    let slow_ok_bb = func.new_block();
    let join_bb = func.new_block();

    // Split `start_bb` at `start_ii`: tail moves into `slow_entry_bb`.
    let tail = func.blocks[cand.start_bb.index()]
        .insts
        .split_off(cand.start_ii);
    let orig_term = std::mem::replace(
        &mut func.blocks[cand.start_bb.index()].terminator,
        Terminator::Unreachable,
    );
    func.blocks[slow_entry_bb.index()].insts = tail;
    func.blocks[slow_entry_bb.index()].terminator = orig_term;

    // `start_bb`: CheckGlobalEpoch -> fast_try_bb vs slow_entry_bb.
    let ep_ok = func.emit(cand.start_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
    func.terminate(
        cand.start_bb,
        Terminator::branch(ep_ok, fast_try_bb, slow_entry_bb),
    );

    // `fast_try_bb`: FusedBufReduce -> IsStopIter -> slow_entry_bb vs fast_ok_bb.
    let b_arg = cand
        .b
        .unwrap_or_else(|| func.emit(fast_try_bb, IrType::Dyn, IrOp::ConstNone));
    let fused_v = func.emit(
        fast_try_bb,
        IrType::Dyn,
        IrOp::FusedBufReduce {
            op_tag: cand.op_tag,
            a: cand.a,
            b: b_arg,
        },
    );
    let is_fb = func.emit(fast_try_bb, IrType::Bool, IrOp::IsStopIter(fused_v));
    func.terminate(
        fast_try_bb,
        Terminator::branch(is_fb, slow_entry_bb, fast_ok_bb),
    );

    // `fast_ok_bb` -> pass `fused_v` into `join_bb` SSA block param.
    func.terminate(fast_ok_bb, Terminator::Jump(join_bb, vec![fused_v]));

    // Rename slow call result and redirect its normal edge -> `slow_ok_bb`.
    let actual_call_bb = if cand.call_bb == cand.start_bb {
        slow_entry_bb
    } else {
        cand.call_bb
    };
    let slow_res = ValueId(func.next_value);
    func.next_value = func.next_value.saturating_add(1);
    for inst in &mut func.blocks[actual_call_bb.index()].insts {
        if inst.result == cand.call_res {
            inst.result = slow_res;
        }
    }
    match &mut func.blocks[actual_call_bb.index()].terminator {
        Terminator::Branch { else_bb, .. } if *else_bb == cand.after_bb => {
            *else_bb = slow_ok_bb;
        }
        Terminator::Jump(t, _) if *t == cand.after_bb => {
            *t = slow_ok_bb;
        }
        _ => return false,
    }

    // `slow_ok_bb` -> pass `slow_res` into `join_bb` SSA block param.
    func.terminate(slow_ok_bb, Terminator::Jump(join_bb, vec![slow_res]));

    // `join_bb` binds the original `call_res` SSA name via block parameter and jumps to `after_bb`.
    func.blocks[join_bb.index()]
        .params
        .push((cand.call_res, IrType::Dyn));
    func.terminate(join_bb, Terminator::jump(cand.after_bb));

    true
}

// =========================================================================
// 4. Phase 30 Masked Boolean & Ternary `where` Comprehension Fusion
// =========================================================================
