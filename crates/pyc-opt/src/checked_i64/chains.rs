//! Inline `IsInt`/`IsFloat` guarded fast-path splitting for chained dynamic integer/float ops.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId,
};

use crate::passes::visit_op_uses_mut_pub;

/// Pass 2: Lowers chained `CheckedInt*` consumers AND integer-seeded impure loop accumulators/
/// comparisons/pow2 mod & floordiv (`acc += rhs`, `flips > max_flips`, `perm_count % 2`,
/// `(lo + hi) // 2`) into inline `IsInt` + `UnboxInt` + native/checked fast paths bypassing
/// `pyc_rt_dyn_*` and `pyc_rt_check_exc`, while preserving exact `BigInt` overflow and `TypeError`
/// semantics on the cold `Dyn` fallback!
pub fn lower_checked_i64_chains(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    // Cap expansions per function to keep code size tightly bounded on large stdlib functions.
    let mut total_splits = 0usize;
    let max_splits = 40usize;

    for _round in 0..max_splits {
        let Some(site) = find_checked_chain_site(func) else {
            break;
        };
        apply_checked_chain_split(func, site);
        total_splits += 1;
    }

    total_splits > 0
}

#[derive(Copy, Clone, Debug)]
enum CheckedChainOp {
    Arith { is_inplace: bool, kind: BinOpKind },
    FloatArith { is_inplace: bool, kind: BinOpKind },
    Cmp(CmpKind),
    Pow2Mod { mask: i64 },
    Pow2FloorDiv { shift: i64 },
}

#[derive(Clone, Debug)]
struct CheckedChainSite {
    bb_idx: usize,
    inst_idx: usize,
    op_kind: CheckedChainOp,
    lhs: ValueId,
    rhs: ValueId,
    lhs_raw_i64: Option<ValueId>,
    rhs_raw_i64: Option<ValueId>,
    /// Optional `StoreLocal(slot, orig_res)` sitting between the op and `CheckExc` (as emitted by `coro_split`).
    tail_store: Option<LocalId>,
    /// If the remaining tail is `[StoreLocal?, CheckExc]` driving a `Branch`, record
    /// `(exc_bb, ok_bb, ok_args)` so the fast path skips `CheckExc` completely!
    tail_exc: Option<(BlockId, BlockId, Vec<ValueId>)>,
}

fn find_checked_chain_site(func: &IrFunction) -> Option<CheckedChainSite> {
    // 1. Collect `ConstInt`, `BoxInt(raw)`, `BoxFloat(raw)`, `CheckedInt*`, obviously non-int values,
    //    and int/float-seeded locals in O(N).
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut box_int_raw: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut box_float_raw: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut int_likely_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut float_likely_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut int_seeded_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut float_seeded_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut non_int_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut non_int_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut non_float_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut non_float_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut guard_vals: FxHashSet<ValueId> = FxHashSet::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::ConstInt(k) => {
                    const_ints.insert(inst.result, k);
                }
                IrOp::BoxInt(raw) => {
                    box_int_raw.insert(inst.result, raw);
                    int_likely_vals.insert(inst.result);
                    non_float_vals.insert(inst.result);
                }
                IrOp::BoxFloat(raw) => {
                    box_float_raw.insert(inst.result, raw);
                    float_likely_vals.insert(inst.result);
                    non_int_vals.insert(inst.result);
                }
                IrOp::CheckedIntAdd(_, _)
                | IrOp::CheckedIntSub(_, _)
                | IrOp::CheckedIntMul(_, _) => {
                    int_likely_vals.insert(inst.result);
                    non_float_vals.insert(inst.result);
                }
                IrOp::IsInt(_) | IrOp::IsFloat(_) => {
                    guard_vals.insert(inst.result);
                }
                IrOp::ConstStr(_)
                | IrOp::ConstBytes(_)
                | IrOp::ConstNone
                | IrOp::BoxBool(_)
                | IrOp::MakeList(_)
                | IrOp::MakeTuple(_)
                | IrOp::MakeDict(_)
                | IrOp::MakeSet(_)
                | IrOp::StrConcat(_) => {
                    non_int_vals.insert(inst.result);
                    non_float_vals.insert(inst.result);
                }
                _ => {}
            }
        }
    }

    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                if non_int_vals.contains(&val) {
                    non_int_locals.insert(loc);
                } else if box_int_raw.contains_key(&val) || int_likely_vals.contains(&val) {
                    int_seeded_locals.insert(loc);
                }
                if non_float_vals.contains(&val) {
                    non_float_locals.insert(loc);
                } else if box_float_raw.contains_key(&val) || float_likely_vals.contains(&val) {
                    float_seeded_locals.insert(loc);
                }
            }
        }
    }
    for loc in &non_int_locals {
        int_seeded_locals.remove(loc);
    }
    for loc in &non_float_locals {
        float_seeded_locals.remove(loc);
    }

    // Mark blocks that already belong to an `IsInt`/`IsFloat` slow fallback path so we never re-split them.
    let mut slow_blocks: FxHashSet<BlockId> = FxHashSet::default();
    for bb in &func.blocks {
        if let Terminator::Branch { cond, else_bb, .. } = bb.terminator
            && guard_vals.contains(&cond)
        {
            slow_blocks.insert(else_bb);
        }
    }

    // Propagate `int_likely_vals`, `float_likely_vals`, and seeded locals through `Copy`,
    // `LoadLocal`, `StoreLocal`, and block params.
    for _ in 0..4 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst.op {
                    IrOp::Copy(src) => {
                        if int_likely_vals.contains(&src) {
                            int_likely_vals.insert(inst.result);
                        }
                        if float_likely_vals.contains(&src) {
                            float_likely_vals.insert(inst.result);
                        }
                    }
                    IrOp::LoadLocal(loc) => {
                        if int_seeded_locals.contains(&loc) {
                            int_likely_vals.insert(inst.result);
                        }
                        if float_seeded_locals.contains(&loc) {
                            float_likely_vals.insert(inst.result);
                        }
                    }
                    IrOp::StoreLocal(loc, val) => {
                        if int_likely_vals.contains(&val) && !non_int_locals.contains(&loc) {
                            int_seeded_locals.insert(loc);
                        }
                        if float_likely_vals.contains(&val) && !non_float_locals.contains(&loc) {
                            float_seeded_locals.insert(loc);
                        }
                    }
                    _ => {}
                }
            }
            bb.terminator.for_each_edge(|target, args| {
                if let Some(tb) = func.blocks.get(target.index()) {
                    for (&(pv, pty), &arg) in tb.params.iter().zip(args.iter()) {
                        if pty == IrType::Dyn {
                            if int_likely_vals.contains(&arg) {
                                int_likely_vals.insert(pv);
                            }
                            if float_likely_vals.contains(&arg) {
                                float_likely_vals.insert(pv);
                            }
                        }
                    }
                }
            });
        }
    }

    let is_small_fn = func.blocks.len() <= 160;
    let mut scalar_candidate_vals: FxHashSet<ValueId> = FxHashSet::default();
    if is_small_fn {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if matches!(
                    inst.op,
                    IrOp::Param(_) | IrOp::GetAttr(_, _) | IrOp::PicPreload(_) | IrOp::LoadLocal(_)
                ) && !non_int_vals.contains(&inst.result)
                {
                    scalar_candidate_vals.insert(inst.result);
                }
            }
        }
    }

    // Find the first eligible integer-likely or float-likely op NOT in a slow block.
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if slow_blocks.contains(&bb.id) {
            continue;
        }
        for (inst_idx, inst) in bb.insts.iter().enumerate() {
            let (op_kind, lhs, rhs) = match inst.op {
                IrOp::DynBinOp(
                    k @ (BinOpKind::Add
                    | BinOpKind::Sub
                    | BinOpKind::Mul
                    | BinOpKind::BitXor
                    | BinOpKind::BitAnd
                    | BinOpKind::BitOr),
                    a,
                    b,
                ) => {
                    if matches!(k, BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul)
                        && (float_likely_vals.contains(&a) || float_likely_vals.contains(&b))
                        && !non_float_vals.contains(&a)
                        && !non_float_vals.contains(&b)
                    {
                        (
                            CheckedChainOp::FloatArith {
                                is_inplace: false,
                                kind: k,
                            },
                            a,
                            b,
                        )
                    } else {
                        (
                            CheckedChainOp::Arith {
                                is_inplace: false,
                                kind: k,
                            },
                            a,
                            b,
                        )
                    }
                }
                IrOp::DynInplaceBinOp(
                    k @ (BinOpKind::Add
                    | BinOpKind::Sub
                    | BinOpKind::Mul
                    | BinOpKind::BitXor
                    | BinOpKind::BitAnd
                    | BinOpKind::BitOr),
                    a,
                    b,
                ) => {
                    if matches!(k, BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul)
                        && (float_likely_vals.contains(&a) || float_likely_vals.contains(&b))
                        && !non_float_vals.contains(&a)
                        && !non_float_vals.contains(&b)
                    {
                        (
                            CheckedChainOp::FloatArith {
                                is_inplace: true,
                                kind: k,
                            },
                            a,
                            b,
                        )
                    } else {
                        (
                            CheckedChainOp::Arith {
                                is_inplace: true,
                                kind: k,
                            },
                            a,
                            b,
                        )
                    }
                }
                IrOp::DynCmp(
                    k @ (CmpKind::Eq
                    | CmpKind::NotEq
                    | CmpKind::Lt
                    | CmpKind::LtE
                    | CmpKind::Gt
                    | CmpKind::GtE),
                    a,
                    b,
                ) => (CheckedChainOp::Cmp(k), a, b),
                IrOp::DynBinOp(BinOpKind::Mod, a, b) => {
                    let Some(&raw_b) = box_int_raw.get(&b) else {
                        continue;
                    };
                    let Some(&d) = const_ints.get(&raw_b) else {
                        continue;
                    };
                    if d <= 0 || (d & (d - 1)) != 0 {
                        continue;
                    }
                    (CheckedChainOp::Pow2Mod { mask: d - 1 }, a, b)
                }
                IrOp::DynBinOp(BinOpKind::FloorDiv, a, b) => {
                    let Some(&raw_b) = box_int_raw.get(&b) else {
                        continue;
                    };
                    let Some(&d) = const_ints.get(&raw_b) else {
                        continue;
                    };
                    if d <= 1 || (d & (d - 1)) != 0 || d > (1i64 << 62) {
                        continue;
                    }
                    (
                        CheckedChainOp::Pow2FloorDiv {
                            shift: i64::from(d.trailing_zeros()),
                        },
                        a,
                        b,
                    )
                }
                _ => continue,
            };

            let (lhs_raw, rhs_raw) = if matches!(op_kind, CheckedChainOp::FloatArith { .. }) {
                (
                    box_float_raw.get(&lhs).copied(),
                    box_float_raw.get(&rhs).copied(),
                )
            } else {
                (
                    box_int_raw.get(&lhs).copied(),
                    box_int_raw.get(&rhs).copied(),
                )
            };
            let lhs_likely = int_likely_vals.contains(&lhs);
            let rhs_likely = int_likely_vals.contains(&rhs);

            let eligible = match op_kind {
                CheckedChainOp::FloatArith { .. } => true,
                CheckedChainOp::Arith { kind, .. } => {
                    (lhs_likely && rhs_likely)
                        || (lhs_likely && kind == BinOpKind::Add && !non_int_vals.contains(&rhs))
                        || (is_small_fn
                            && (lhs_likely || scalar_candidate_vals.contains(&lhs))
                            && (rhs_likely || scalar_candidate_vals.contains(&rhs))
                            && !non_int_vals.contains(&lhs)
                            && !non_int_vals.contains(&rhs))
                }
                CheckedChainOp::Cmp(_) => {
                    (lhs_likely && !non_int_vals.contains(&rhs))
                        || (rhs_likely && !non_int_vals.contains(&lhs))
                }
                CheckedChainOp::Pow2Mod { .. } | CheckedChainOp::Pow2FloorDiv { .. } => lhs_likely,
            };
            if !eligible {
                continue;
            }

            // Check if the rest of the block is `[CheckExc]` OR `[StoreLocal(slot, res), CheckExc]`
            // followed by `Branch(exc, err_bb, ok_bb)`.
            let (tail_store, chk_idx) = if inst_idx + 2 == bb.insts.len()
                && matches!(bb.insts[inst_idx + 1].op, IrOp::CheckExc)
            {
                (None, Some(inst_idx + 1))
            } else if inst_idx + 3 == bb.insts.len()
                && let IrOp::StoreLocal(slot, sv) = bb.insts[inst_idx + 1].op
                && sv == inst.result
                && matches!(bb.insts[inst_idx + 2].op, IrOp::CheckExc)
            {
                (Some(slot), Some(inst_idx + 2))
            } else {
                (None, None)
            };
            let tail_exc = if let Some(ci) = chk_idx
                && let Terminator::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } = &bb.terminator
                && *cond == bb.insts[ci].result
                && then_args.is_empty()
            {
                Some((*then_bb, *else_bb, else_args.clone()))
            } else {
                None
            };
            let tail_store = if tail_exc.is_some() { tail_store } else { None };

            return Some(CheckedChainSite {
                bb_idx,
                inst_idx,
                op_kind,
                lhs,
                rhs,
                lhs_raw_i64: lhs_raw,
                rhs_raw_i64: rhs_raw,
                tail_store,
                tail_exc,
            });
        }
    }

    None
}

fn apply_checked_chain_split(func: &mut IrFunction, site: CheckedChainSite) {
    let orig_bb_id = func.blocks[site.bb_idx].id;
    let orig_inst = func.blocks[site.bb_idx].insts[site.inst_idx].clone();
    let orig_res = orig_inst.result;

    // Fast non-splitting rewrite when BOTH operands are already `BoxInt`!
    if let (Some(ua), Some(ub)) = (site.lhs_raw_i64, site.rhs_raw_i64) {
        let mut repl: Vec<IrInst> = Vec::with_capacity(3);
        match site.op_kind {
            CheckedChainOp::Arith { kind, .. } => match kind {
                BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul => {
                    let cop = match kind {
                        BinOpKind::Add => IrOp::CheckedIntAdd(ua, ub),
                        BinOpKind::Sub => IrOp::CheckedIntSub(ua, ub),
                        _ => IrOp::CheckedIntMul(ua, ub),
                    };
                    repl.push(IrInst {
                        result: orig_res,
                        ty: IrType::Dyn,
                        op: cop,
                    });
                }
                BinOpKind::BitXor | BinOpKind::BitAnd | BinOpKind::BitOr => {
                    let raw = ValueId(func.next_value);
                    func.next_value = func.next_value.saturating_add(1);
                    let bop = match kind {
                        BinOpKind::BitXor => IrOp::IntBitXor(ua, ub),
                        BinOpKind::BitAnd => IrOp::IntBitAnd(ua, ub),
                        _ => IrOp::IntBitOr(ua, ub),
                    };
                    repl.push(IrInst {
                        result: raw,
                        ty: IrType::Int64,
                        op: bop,
                    });
                    repl.push(IrInst {
                        result: orig_res,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(raw),
                    });
                }
                _ => {}
            },
            CheckedChainOp::FloatArith { kind, .. } => {
                let raw = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                let fop = match kind {
                    BinOpKind::Add => IrOp::FloatAdd(ua, ub),
                    BinOpKind::Sub => IrOp::FloatSub(ua, ub),
                    _ => IrOp::FloatMul(ua, ub),
                };
                repl.push(IrInst {
                    result: raw,
                    ty: IrType::Float64,
                    op: fop,
                });
                repl.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxFloat(raw),
                });
            }
            CheckedChainOp::Cmp(ck) => {
                let raw = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                repl.push(IrInst {
                    result: raw,
                    ty: IrType::Bool,
                    op: IrOp::IntCmp(ck, ua, ub),
                });
                repl.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxBool(raw),
                });
            }
            CheckedChainOp::Pow2Mod { mask } => {
                let mv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                let raw = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                repl.push(IrInst {
                    result: mv,
                    ty: IrType::Int64,
                    op: IrOp::ConstInt(mask),
                });
                repl.push(IrInst {
                    result: raw,
                    ty: IrType::Int64,
                    op: IrOp::IntBitAnd(ua, mv),
                });
                repl.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxInt(raw),
                });
            }
            CheckedChainOp::Pow2FloorDiv { shift } => {
                let sv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                let raw = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                repl.push(IrInst {
                    result: sv,
                    ty: IrType::Int64,
                    op: IrOp::ConstInt(shift),
                });
                repl.push(IrInst {
                    result: raw,
                    ty: IrType::Int64,
                    op: IrOp::IntShr(ua, sv),
                });
                repl.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxInt(raw),
                });
            }
        }
        let saved_store = site
            .tail_store
            .map(|_| func.blocks[site.bb_idx].insts[site.inst_idx + 1].clone());
        let bb = &mut func.blocks[site.bb_idx];
        if let Some((_, ok_bb, ok_args)) = site.tail_exc {
            bb.insts.truncate(site.inst_idx);
            bb.insts.extend(repl);
            if let Some(st_inst) = saved_store {
                bb.insts.push(st_inst);
            }
            bb.terminator = Terminator::Jump(ok_bb, ok_args);
        } else {
            let tail = bb.insts.split_off(site.inst_idx + 1);
            bb.insts.pop();
            bb.insts.extend(repl);
            bb.insts.extend(tail);
        }
        return;
    }

    // Split instructions of `orig_bb` around `site.inst_idx`.
    let tail_insts: Vec<IrInst> = func.blocks[site.bb_idx].insts.split_off(site.inst_idx + 1);
    let _removed = func.blocks[site.bb_idx].insts.pop();
    let orig_term = func.blocks[site.bb_idx].terminator.clone();

    // Allocate blocks:
    //   orig_bb -> IsInt/IsFloat(lhs) [-> chk_rhs_bb -> IsInt/IsFloat(rhs)] -> fast_bb / slow_bb -> merge_bb(res_p)
    let is_float = matches!(site.op_kind, CheckedChainOp::FloatArith { .. });
    let fast_bb = func.new_block();
    let slow_bb = func.new_block();
    let merge_bb = func.new_block();
    let merged_val = func.add_block_param(merge_bb, IrType::Dyn);

    let mk_guard = |v: ValueId| {
        if is_float {
            IrOp::IsFloat(v)
        } else {
            IrOp::IsInt(v)
        }
    };

    // Build guard chain from `orig_bb`.
    match (site.lhs_raw_i64, site.rhs_raw_i64) {
        (None, None) => {
            let chk_rhs_bb = func.new_block();
            let is_l = func.emit(orig_bb_id, IrType::Bool, mk_guard(site.lhs));
            func.terminate(orig_bb_id, Terminator::branch(is_l, chk_rhs_bb, slow_bb));
            let is_r = func.emit(chk_rhs_bb, IrType::Bool, mk_guard(site.rhs));
            func.terminate(chk_rhs_bb, Terminator::branch(is_r, fast_bb, slow_bb));
        }
        (None, Some(_)) => {
            let is_l = func.emit(orig_bb_id, IrType::Bool, mk_guard(site.lhs));
            func.terminate(orig_bb_id, Terminator::branch(is_l, fast_bb, slow_bb));
        }
        (Some(_), None) => {
            let is_r = func.emit(orig_bb_id, IrType::Bool, mk_guard(site.rhs));
            func.terminate(orig_bb_id, Terminator::branch(is_r, fast_bb, slow_bb));
        }
        (Some(_), Some(_)) => {
            func.terminate(orig_bb_id, Terminator::jump(fast_bb));
        }
    }

    // Fast path: UnboxInt/UnboxFloat + native op -> merge_bb.
    let fast_res = match site.op_kind {
        CheckedChainOp::FloatArith { kind, .. } => {
            let fa = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Float64, IrOp::UnboxFloat(site.lhs)),
            };
            let fb = match site.rhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Float64, IrOp::UnboxFloat(site.rhs)),
            };
            let fop = match kind {
                BinOpKind::Add => IrOp::FloatAdd(fa, fb),
                BinOpKind::Sub => IrOp::FloatSub(fa, fb),
                _ => IrOp::FloatMul(fa, fb),
            };
            let raw = func.emit(fast_bb, IrType::Float64, fop);
            func.emit(fast_bb, IrType::Dyn, IrOp::BoxFloat(raw))
        }
        CheckedChainOp::Arith { kind, .. } => {
            let ua = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.lhs)),
            };
            let ub = match site.rhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.rhs)),
            };
            match kind {
                BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul => {
                    let checked_op = match kind {
                        BinOpKind::Add => IrOp::CheckedIntAdd(ua, ub),
                        BinOpKind::Sub => IrOp::CheckedIntSub(ua, ub),
                        _ => IrOp::CheckedIntMul(ua, ub),
                    };
                    func.emit(fast_bb, IrType::Dyn, checked_op)
                }
                BinOpKind::BitXor | BinOpKind::BitAnd | BinOpKind::BitOr => {
                    let bop = match kind {
                        BinOpKind::BitXor => IrOp::IntBitXor(ua, ub),
                        BinOpKind::BitAnd => IrOp::IntBitAnd(ua, ub),
                        _ => IrOp::IntBitOr(ua, ub),
                    };
                    let raw = func.emit(fast_bb, IrType::Int64, bop);
                    func.emit(fast_bb, IrType::Dyn, IrOp::BoxInt(raw))
                }
                _ => func.emit(fast_bb, IrType::Dyn, IrOp::ConstNone),
            }
        }
        CheckedChainOp::Cmp(ck) => {
            let ua = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.lhs)),
            };
            let ub = match site.rhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.rhs)),
            };
            let raw = func.emit(fast_bb, IrType::Bool, IrOp::IntCmp(ck, ua, ub));
            func.emit(fast_bb, IrType::Dyn, IrOp::BoxBool(raw))
        }
        CheckedChainOp::Pow2Mod { mask } => {
            let ua = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.lhs)),
            };
            let mv = func.emit(fast_bb, IrType::Int64, IrOp::ConstInt(mask));
            let raw = func.emit(fast_bb, IrType::Int64, IrOp::IntBitAnd(ua, mv));
            func.emit(fast_bb, IrType::Dyn, IrOp::BoxInt(raw))
        }
        CheckedChainOp::Pow2FloorDiv { shift } => {
            let ua = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.lhs)),
            };
            let sv = func.emit(fast_bb, IrType::Int64, IrOp::ConstInt(shift));
            let raw = func.emit(fast_bb, IrType::Int64, IrOp::IntShr(ua, sv));
            func.emit(fast_bb, IrType::Dyn, IrOp::BoxInt(raw))
        }
    };
    func.terminate(fast_bb, Terminator::Jump(merge_bb, vec![fast_res]));

    // Slow path: original dynamic op (+ `CheckExc` if `tail_exc` matched!).
    let slow_op = match site.op_kind {
        CheckedChainOp::Arith {
            is_inplace: true,
            kind,
        }
        | CheckedChainOp::FloatArith {
            is_inplace: true,
            kind,
        } => IrOp::DynInplaceBinOp(kind, site.lhs, site.rhs),
        CheckedChainOp::Arith {
            is_inplace: false,
            kind,
        }
        | CheckedChainOp::FloatArith {
            is_inplace: false,
            kind,
        } => IrOp::DynBinOp(kind, site.lhs, site.rhs),
        CheckedChainOp::Cmp(ck) => IrOp::DynCmp(ck, site.lhs, site.rhs),
        CheckedChainOp::Pow2Mod { .. } => IrOp::DynBinOp(BinOpKind::Mod, site.lhs, site.rhs),
        CheckedChainOp::Pow2FloorDiv { .. } => {
            IrOp::DynBinOp(BinOpKind::FloorDiv, site.lhs, site.rhs)
        }
    };
    let slow_res = func.emit(slow_bb, IrType::Dyn, slow_op);

    if let Some((exc_bb, ok_bb, ok_args)) = site.tail_exc {
        let slow_exc = func.emit(slow_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            slow_bb,
            Terminator::Branch {
                cond: slow_exc,
                then_bb: exc_bb,
                then_args: Vec::new(),
                else_bb: merge_bb,
                else_args: vec![slow_res],
            },
        );
        if site.tail_store.is_some()
            && let Some(st_inst) = tail_insts.into_iter().next()
        {
            func.blocks[merge_bb.index()].insts.push(st_inst);
        }
        // `merge_bb` jumps directly to `ok_bb(ok_args)` (rewriting `orig_res -> merged_val`).
        let mut new_ok_args = ok_args;
        for a in &mut new_ok_args {
            if *a == orig_res {
                *a = merged_val;
            }
        }
        func.terminate(merge_bb, Terminator::Jump(ok_bb, new_ok_args));
    } else {
        func.terminate(slow_bb, Terminator::Jump(merge_bb, vec![slow_res]));
        func.blocks[merge_bb.index()].insts = tail_insts;
        func.blocks[merge_bb.index()].terminator = orig_term;
        for (b, _, _) in &mut func.branch_weights {
            if *b == orig_bb_id {
                *b = merge_bb;
            }
        }
    }

    // Rewrite every remaining use of `orig_res` across the entire function to `merged_val`!
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            visit_op_uses_mut_pub(&mut inst.op, |u| {
                if *u == orig_res {
                    *u = merged_val;
                }
            });
        }
        bb.terminator
            .rewrite_uses(|u| if u == orig_res { merged_val } else { u });
    }
}
