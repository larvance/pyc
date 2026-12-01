//! Classical SSA & CFG optimization passes: copy propagation, box/unbox peephole elimination,
//! constant folding, dead code elimination, unreachable block pruning, and linear block merging.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BasicBlock, BlockId, CmpKind, IrFunction, IrModule, IrOp, Terminator, ValueId};

/// Runs intra-procedural SSA + CFG optimizations across every function in `module`.
pub fn optimize_all_functions(module: &mut IrModule) {
    for func in &mut module.functions {
        optimize_function(func);
    }
}

/// Runs copy propagation, box/unbox peepholes, constant folding, DCE, and CFG cleanup on `func`.
pub fn optimize_function(func: &mut IrFunction) {
    for _ in 0..3 {
        let mut changed = false;
        changed |= peephole_and_const_fold(func);
        changed |= copy_propagate(func);
        changed |= dce(func);
        changed |= cleanup_cfg(func);
        if !changed {
            break;
        }
    }
}

fn peephole_and_const_fold(func: &mut IrFunction) -> bool {
    let mut box_int_src: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut box_float_src: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut box_bool_src: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut const_floats: FxHashMap<ValueId, f64> = FxHashMap::default();
    let mut const_bools: FxHashMap<ValueId, bool> = FxHashMap::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::BoxInt(x) => {
                    box_int_src.insert(inst.result, x);
                }
                IrOp::BoxFloat(x) => {
                    box_float_src.insert(inst.result, x);
                }
                IrOp::BoxBool(x) => {
                    box_bool_src.insert(inst.result, x);
                }
                IrOp::ConstInt(k) => {
                    const_ints.insert(inst.result, k);
                }
                IrOp::ConstFloat(f) => {
                    const_floats.insert(inst.result, f);
                }
                IrOp::ConstBool(b) => {
                    const_bools.insert(inst.result, b);
                }
                _ => {}
            }
        }
    }

    let mut changed = false;

    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            let new_op = match inst.op {
                // Box/Unbox and scalar-tag peepholes.
                IrOp::UnboxInt(v) => box_int_src.get(&v).copied().map(IrOp::Copy),
                IrOp::UnboxFloat(v) => box_float_src.get(&v).copied().map(IrOp::Copy),
                IrOp::UnboxBool(v) => box_bool_src.get(&v).copied().map(IrOp::Copy),
                IrOp::IsInt(v) => {
                    if box_int_src.contains_key(&v) {
                        Some(IrOp::ConstBool(true))
                    } else if box_float_src.contains_key(&v) || box_bool_src.contains_key(&v) {
                        Some(IrOp::ConstBool(false))
                    } else {
                        None
                    }
                }
                IrOp::IsFloat(v) => {
                    if box_float_src.contains_key(&v) {
                        Some(IrOp::ConstBool(true))
                    } else if box_int_src.contains_key(&v) || box_bool_src.contains_key(&v) {
                        Some(IrOp::ConstBool(false))
                    } else {
                        None
                    }
                }
                IrOp::IsBool(v) => {
                    if box_bool_src.contains_key(&v) {
                        Some(IrOp::ConstBool(true))
                    } else if box_int_src.contains_key(&v) || box_float_src.contains_key(&v) {
                        Some(IrOp::ConstBool(false))
                    } else {
                        None
                    }
                }
                IrOp::SumAddDyn(acc, v) => box_int_src
                    .get(&v)
                    .copied()
                    .map(|raw| IrOp::SumAddI64(acc, raw)),

                // Native integer constant folding.
                IrOp::IntAdd(a, b) => const_ints
                    .get(&a)
                    .zip(const_ints.get(&b))
                    .and_then(|(&x, &y)| x.checked_add(y))
                    .map(IrOp::ConstInt),
                IrOp::IntSub(a, b) => const_ints
                    .get(&a)
                    .zip(const_ints.get(&b))
                    .and_then(|(&x, &y)| x.checked_sub(y))
                    .map(IrOp::ConstInt),
                IrOp::IntMul(a, b) => const_ints
                    .get(&a)
                    .zip(const_ints.get(&b))
                    .and_then(|(&x, &y)| x.checked_mul(y))
                    .map(IrOp::ConstInt),
                IrOp::IntBitAnd(a, b) => const_ints
                    .get(&a)
                    .zip(const_ints.get(&b))
                    .map(|(&x, &y)| IrOp::ConstInt(x & y)),
                IrOp::IntBitOr(a, b) => const_ints
                    .get(&a)
                    .zip(const_ints.get(&b))
                    .map(|(&x, &y)| IrOp::ConstInt(x | y)),
                IrOp::IntBitXor(a, b) => const_ints
                    .get(&a)
                    .zip(const_ints.get(&b))
                    .map(|(&x, &y)| IrOp::ConstInt(x ^ y)),
                IrOp::IntNeg(a) => const_ints
                    .get(&a)
                    .and_then(|&x| x.checked_neg())
                    .map(IrOp::ConstInt),
                IrOp::IntInvert(a) => const_ints.get(&a).map(|&x| IrOp::ConstInt(!x)),
                IrOp::IntCmp(kind, a, b) => const_ints
                    .get(&a)
                    .zip(const_ints.get(&b))
                    .and_then(|(&x, &y)| eval_int_cmp(kind, x, y))
                    .map(IrOp::ConstBool),
                IrOp::IntToFloat(a) => const_ints.get(&a).map(|&x| IrOp::ConstFloat(x as f64)),

                // Native float constant folding.
                IrOp::FloatAdd(a, b) => const_floats
                    .get(&a)
                    .zip(const_floats.get(&b))
                    .map(|(&x, &y)| IrOp::ConstFloat(x + y)),
                IrOp::FloatSub(a, b) => const_floats
                    .get(&a)
                    .zip(const_floats.get(&b))
                    .map(|(&x, &y)| IrOp::ConstFloat(x - y)),
                IrOp::FloatMul(a, b) => const_floats
                    .get(&a)
                    .zip(const_floats.get(&b))
                    .map(|(&x, &y)| IrOp::ConstFloat(x * y)),
                IrOp::FloatDiv(a, b) => const_floats
                    .get(&a)
                    .zip(const_floats.get(&b))
                    .and_then(|(&x, &y)| (y != 0.0).then_some(IrOp::ConstFloat(x / y))),
                IrOp::FloatNeg(a) => const_floats.get(&a).map(|&x| IrOp::ConstFloat(-x)),
                IrOp::FloatSqrt(a) => const_floats
                    .get(&a)
                    .and_then(|&x| (x >= 0.0).then_some(IrOp::ConstFloat(x.sqrt()))),
                IrOp::FloatCmp(kind, a, b) => const_floats
                    .get(&a)
                    .zip(const_floats.get(&b))
                    .and_then(|(&x, &y)| eval_float_cmp(kind, x, y))
                    .map(IrOp::ConstBool),

                // Native bool constant folding.
                IrOp::BoolNot(a) => const_bools.get(&a).map(|&b| IrOp::ConstBool(!b)),

                _ => None,
            };

            if let Some(folded) = new_op {
                match folded {
                    IrOp::ConstInt(k) => {
                        const_ints.insert(inst.result, k);
                    }
                    IrOp::ConstFloat(f) => {
                        const_floats.insert(inst.result, f);
                    }
                    IrOp::ConstBool(b) => {
                        const_bools.insert(inst.result, b);
                    }
                    _ => {}
                }
                inst.op = folded;
                changed = true;
            }
        }

        // Fold constant conditional branches (or identical-target/arg branches) into jumps!
        let folded_term = match &bb.terminator {
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                if let Some(&b) = const_bools.get(cond) {
                    if b {
                        Some(Terminator::Jump(*then_bb, then_args.clone()))
                    } else {
                        Some(Terminator::Jump(*else_bb, else_args.clone()))
                    }
                } else if then_bb == else_bb && then_args == else_args {
                    Some(Terminator::Jump(*then_bb, then_args.clone()))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(nt) = folded_term {
            bb.terminator = nt;
            changed = true;
        }
    }

    changed
}

fn copy_propagate(func: &mut IrFunction) -> bool {
    let mut copies: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::Copy(src) = inst.op {
                copies.insert(inst.result, src);
            }
        }
    }
    if copies.is_empty() {
        return false;
    }

    let resolve = |mut v: ValueId| -> ValueId {
        for _ in 0..32 {
            match copies.get(&v).copied() {
                Some(next) if next != v => v = next,
                _ => break,
            }
        }
        v
    };

    let mut changed = false;
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            visit_op_uses_mut(&mut inst.op, |v| {
                let r = resolve(*v);
                if r != *v {
                    *v = r;
                    changed = true;
                }
            });
        }
        bb.terminator.rewrite_uses(|v| {
            let r = resolve(v);
            if r != v {
                changed = true;
            }
            r
        });
    }

    changed
}

/// Removes unused block parameters and replaces trivial block parameters (where every incoming
/// reachable edge supplies the same single value `v` or self) across `func`.
pub(crate) fn simplify_block_params(func: &mut IrFunction) -> bool {
    let has_any_params = func.blocks.iter().any(|bb| !bb.params.is_empty());
    if !has_any_params {
        return false;
    }

    // Collect reachable blocks so unreachable edges do not prevent simplification.
    let mut reachable = FxHashSet::default();
    let mut worklist = vec![BlockId(0)];
    reachable.insert(BlockId(0));
    while let Some(bid) = worklist.pop() {
        if let Some(bb) = func.blocks.get(bid.index()) {
            bb.terminator.for_each_succ(|s| {
                if reachable.insert(s) {
                    worklist.push(s);
                }
            });
        }
    }

    // Gather non-self uses for every ValueId (ignoring self-forwarding edge args `bb_param[k] -> bb_param[k]`).
    let mut used_vals: FxHashSet<ValueId> = FxHashSet::default();
    // Gather incoming edge args per target block: incoming[target][param_idx] -> Vec<ValueId>.
    let mut incoming: FxHashMap<BlockId, Vec<Vec<ValueId>>> = FxHashMap::default();
    for bb in &func.blocks {
        if !reachable.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            visit_op_uses(&inst.op, |v| {
                used_vals.insert(v);
            });
        }
        match &bb.terminator {
            Terminator::Jump(t, args) => {
                let entry = incoming
                    .entry(*t)
                    .or_insert_with(|| vec![Vec::new(); args.len()]);
                let t_params = func.blocks.get(t.index()).map(|b| b.params.as_slice());
                for (k, &a) in args.iter().enumerate() {
                    if let Some(slot) = entry.get_mut(k) {
                        slot.push(a);
                    }
                    let is_self = t_params
                        .and_then(|ps| ps.get(k))
                        .is_some_and(|&(pv, _)| pv == a);
                    if !is_self {
                        used_vals.insert(a);
                    }
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                used_vals.insert(*cond);
                for (t, args) in [(*then_bb, then_args), (*else_bb, else_args)] {
                    let entry = incoming
                        .entry(t)
                        .or_insert_with(|| vec![Vec::new(); args.len()]);
                    let t_params = func.blocks.get(t.index()).map(|b| b.params.as_slice());
                    for (k, &a) in args.iter().enumerate() {
                        if let Some(slot) = entry.get_mut(k) {
                            slot.push(a);
                        }
                        let is_self = t_params
                            .and_then(|ps| ps.get(k))
                            .is_some_and(|&(pv, _)| pv == a);
                        if !is_self {
                            used_vals.insert(a);
                        }
                    }
                }
            }
            Terminator::Return(v) => {
                used_vals.insert(*v);
            }
            Terminator::Unreachable => {}
        }
    }

    let mut drop_indices: FxHashMap<BlockId, Vec<bool>> = FxHashMap::default();
    let mut replace_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();

    for bb in &func.blocks {
        if !reachable.contains(&bb.id) || bb.params.is_empty() {
            continue;
        }
        let mut keep = vec![true; bb.params.len()];
        let mut any_drop = false;
        let inc = incoming.get(&bb.id);
        for (k, &(pv, _)) in bb.params.iter().enumerate() {
            if !used_vals.contains(&pv) {
                keep[k] = false;
                any_drop = true;
                continue;
            }
            if let Some(arg_lists) = inc
                && let Some(vals) = arg_lists.get(k)
            {
                let mut unique: Option<ValueId> = None;
                let mut trivial = true;
                for &v in vals {
                    if v == pv {
                        continue;
                    }
                    match unique {
                        None => unique = Some(v),
                        Some(u) if u == v => {}
                        Some(_) => {
                            trivial = false;
                            break;
                        }
                    }
                }
                if trivial && let Some(same) = unique {
                    keep[k] = false;
                    any_drop = true;
                    replace_map.insert(pv, same);
                }
            }
        }
        if any_drop {
            drop_indices.insert(bb.id, keep);
        }
    }

    if drop_indices.is_empty() {
        return false;
    }

    let resolve = |mut v: ValueId| -> ValueId {
        for _ in 0..32 {
            match replace_map.get(&v).copied() {
                Some(next) if next != v => v = next,
                _ => break,
            }
        }
        v
    };

    for bb in &mut func.blocks {
        if let Some(keep) = drop_indices.get(&bb.id) {
            let mut idx = 0usize;
            bb.params.retain(|_| {
                let k = keep.get(idx).copied().unwrap_or(true);
                idx += 1;
                k
            });
        }
        if !replace_map.is_empty() {
            for inst in &mut bb.insts {
                visit_op_uses_mut(&mut inst.op, |v| {
                    *v = resolve(*v);
                });
            }
            bb.terminator.rewrite_uses(resolve);
        }
        match &mut bb.terminator {
            Terminator::Jump(t, args) => {
                if let Some(keep) = drop_indices.get(t) {
                    let mut idx = 0usize;
                    args.retain(|_| {
                        let k = keep.get(idx).copied().unwrap_or(true);
                        idx += 1;
                        k
                    });
                }
            }
            Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if let Some(keep) = drop_indices.get(then_bb) {
                    let mut idx = 0usize;
                    then_args.retain(|_| {
                        let k = keep.get(idx).copied().unwrap_or(true);
                        idx += 1;
                        k
                    });
                }
                if let Some(keep) = drop_indices.get(else_bb) {
                    let mut idx = 0usize;
                    else_args.retain(|_| {
                        let k = keep.get(idx).copied().unwrap_or(true);
                        idx += 1;
                        k
                    });
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    true
}

fn dce(func: &mut IrFunction) -> bool {
    let mut any_removed = false;

    for _ in 0..6 {
        let mut uses: FxHashSet<ValueId> = FxHashSet::default();
        for bb in &func.blocks {
            for inst in &bb.insts {
                visit_op_uses(&inst.op, |v| {
                    uses.insert(v);
                });
            }
            bb.terminator.for_each_use(|v| {
                uses.insert(v);
            });
        }

        let mut removed = false;
        for bb in &mut func.blocks {
            let before = bb.insts.len();
            bb.insts
                .retain(|inst| uses.contains(&inst.result) || !is_pure_op(&inst.op));
            if bb.insts.len() < before {
                removed = true;
            }
        }

        if simplify_block_params(func) {
            removed = true;
        }

        if removed {
            any_removed = true;
        } else {
            break;
        }
    }

    any_removed
}

fn cleanup_cfg(func: &mut IrFunction) -> bool {
    let orig_len = func.blocks.len();
    if orig_len <= 1 {
        return false;
    }

    // 1. Prune unreachable blocks via BFS from `BlockId(0)`.
    let mut reachable = FxHashSet::default();
    let mut worklist = vec![BlockId(0)];
    reachable.insert(BlockId(0));
    while let Some(bid) = worklist.pop() {
        let Some(bb) = func.blocks.get(bid.index()) else {
            continue;
        };
        bb.terminator.for_each_succ(|t| {
            if reachable.insert(t) {
                worklist.push(t);
            }
        });
    }

    let mut changed = reachable.len() < orig_len;

    // 2. Linear block merging: if `A` jumps unconditionally to `B` and `B` has exactly 1 predecessor
    //    (and `B != BlockId(0)` and `B != A`), lower `B.params` into `Copy(arg)` and merge `B` into `A`!
    let mut pred_counts: FxHashMap<BlockId, usize> = FxHashMap::default();
    for bb in &func.blocks {
        if !reachable.contains(&bb.id) {
            continue;
        }
        bb.terminator.for_each_succ(|t| {
            *pred_counts.entry(t).or_insert(0) += 1;
        });
    }

    let mut merged_away: FxHashSet<BlockId> = FxHashSet::default();
    for idx in 0..func.blocks.len() {
        let bid = BlockId(u32::try_from(idx).unwrap_or(u32::MAX));
        if !reachable.contains(&bid) || merged_away.contains(&bid) {
            continue;
        }
        loop {
            let next_info = match &func.blocks[idx].terminator {
                Terminator::Jump(next_id, args) => Some((*next_id, args.clone())),
                _ => None,
            };
            let Some((next_id, jump_args)) = next_info else {
                break;
            };
            if next_id == bid
                || next_id == BlockId(0)
                || !reachable.contains(&next_id)
                || merged_away.contains(&next_id)
                || pred_counts.get(&next_id).copied().unwrap_or(0) != 1
            {
                break;
            }
            let next_params = std::mem::take(&mut func.blocks[next_id.index()].params);
            let next_insts = std::mem::take(&mut func.blocks[next_id.index()].insts);
            let next_term = func.blocks[next_id.index()].terminator.clone();
            for ((pv, pty), arg) in next_params.into_iter().zip(jump_args) {
                func.blocks[idx].insts.push(pyc_ir::IrInst {
                    result: pv,
                    ty: pty,
                    op: IrOp::Copy(arg),
                });
            }
            func.blocks[idx].insts.extend(next_insts);
            func.blocks[idx].terminator = next_term;
            merged_away.insert(next_id);
            changed = true;
        }
    }

    if !changed {
        return false;
    }

    // 3. Compact live blocks into dense `0..new_len` BlockIds and remap all terminator edges.
    let mut old_to_new: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut new_blocks: Vec<BasicBlock> = Vec::with_capacity(reachable.len());
    for bb in std::mem::take(&mut func.blocks) {
        if reachable.contains(&bb.id) && !merged_away.contains(&bb.id) {
            let new_id = BlockId(u32::try_from(new_blocks.len()).unwrap_or(u32::MAX));
            old_to_new.insert(bb.id, new_id);
            new_blocks.push(BasicBlock {
                id: new_id,
                params: bb.params,
                insts: bb.insts,
                terminator: bb.terminator,
            });
        }
    }

    for bb in &mut new_blocks {
        bb.terminator
            .remap_blocks(|t| old_to_new.get(&t).copied().unwrap_or(t));
    }
    func.branch_weights.retain_mut(|(b, _, _)| {
        if let Some(&mapped) = old_to_new.get(b) {
            *b = mapped;
            true
        } else {
            false
        }
    });

    func.blocks = new_blocks;
    true
}

fn is_pure_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::ConstBigInt(_)
            | IrOp::ConstStr(_)
            | IrOp::ConstBytes(_)
            | IrOp::ConstComplex(_)
            | IrOp::Copy(_)
            | IrOp::BoxInt(_)
            | IrOp::BoxFloat(_)
            | IrOp::BoxBool(_)
            | IrOp::UnboxInt(_)
            | IrOp::UnboxFloat(_)
            | IrOp::UnboxBool(_)
            | IrOp::IntToFloat(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::CheckedIntAdd(_, _)
            | IrOp::CheckedIntSub(_, _)
            | IrOp::CheckedIntMul(_, _)
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntNeg(_)
            | IrOp::IntInvert(_)
            | IrOp::IntCmp(_, _, _)
            | IrOp::FloatAdd(_, _)
            | IrOp::FloatSub(_, _)
            | IrOp::FloatMul(_, _)
            | IrOp::FloatNeg(_)
            | IrOp::FloatSqrt(_)
            | IrOp::FloatCmp(_, _, _)
            | IrOp::BoolNot(_)
            | IrOp::DynTruthy(_)
            | IrOp::LoadLocal(_)
            | IrOp::IsStopIter(_)
            | IrOp::IsSequence(_)
            | IrOp::IsMapping(_)
            | IrOp::CheckExc
            | IrOp::CheckGlobalEpoch
            | IrOp::CheckTypeEpoch
            | IrOp::BufLoadBool(_, _)
            | IrOp::BufLoadI64(_, _)
            | IrOp::BufLoadF64(_, _)
            | IrOp::BufLoadU8(_, _)
            | IrOp::IsInt(_)
            | IrOp::IsFloat(_)
            | IrOp::IsBool(_)
            | IrOp::ValEqBits(_, _)
    )
}

fn eval_int_cmp(kind: CmpKind, x: i64, y: i64) -> Option<bool> {
    Some(match kind {
        CmpKind::Eq => x == y,
        CmpKind::NotEq => x != y,
        CmpKind::Lt => x < y,
        CmpKind::LtE => x <= y,
        CmpKind::Gt => x > y,
        CmpKind::GtE => x >= y,
        _ => return None,
    })
}

fn eval_float_cmp(kind: CmpKind, x: f64, y: f64) -> Option<bool> {
    Some(match kind {
        CmpKind::Eq => x == y,
        CmpKind::NotEq => x != y,
        CmpKind::Lt => x < y,
        CmpKind::LtE => x <= y,
        CmpKind::Gt => x > y,
        CmpKind::GtE => x >= y,
        _ => return None,
    })
}

pub(crate) fn visit_op_uses(op: &IrOp, mut f: impl FnMut(ValueId)) {
    match op {
        IrOp::Copy(v)
        | IrOp::BoxInt(v)
        | IrOp::BoxFloat(v)
        | IrOp::BoxBool(v)
        | IrOp::UnboxInt(v)
        | IrOp::UnboxFloat(v)
        | IrOp::UnboxBool(v)
        | IrOp::IntToFloat(v)
        | IrOp::IntNeg(v)
        | IrOp::IntInvert(v)
        | IrOp::FloatNeg(v)
        | IrOp::FloatSqrt(v)
        | IrOp::BoolNot(v)
        | IrOp::DynUnaryOp(_, v)
        | IrOp::DynTruthy(v)
        | IrOp::StoreLocal(_, v)
        | IrOp::StoreGlobal(_, v)
        | IrOp::MakeCell(v)
        | IrOp::LoadCell(v)
        | IrOp::SeqLen(v)
        | IrOp::UnpackGet(v, _)
        | IrOp::UnpackSlice(v, _, _)
        | IrOp::IsSequence(v)
        | IrOp::IsMapping(v)
        | IrOp::GetIter(v)
        | IrOp::IterNext(v)
        | IrOp::IsStopIter(v)
        | IrOp::GetAttr(v, _)
        | IrOp::DelAttr(v, _)
        | IrOp::ImportFromAttr(v, _)
        | IrOp::ImportStar(v)
        | IrOp::GenGetState(v)
        | IrOp::GenSetState(v, _)
        | IrOp::GenLoadSlot(v, _)
        | IrOp::GetAwaitable(v)
        | IrOp::SumFinish(v)
        | IrOp::GenSuspend { value: v, .. }
        | IrOp::Raise(Some(v))
        | IrOp::PushHandledExc(v)
        | IrOp::FrameSetLocal(_, v)
        | IrOp::AssertFail(Some(v)) => f(*v),

        IrOp::IntAdd(a, b)
        | IrOp::IntSub(a, b)
        | IrOp::IntMul(a, b)
        | IrOp::CheckedIntAdd(a, b)
        | IrOp::CheckedIntSub(a, b)
        | IrOp::CheckedIntMul(a, b)
        | IrOp::SumAddI64(a, b)
        | IrOp::SumAddDyn(a, b)
        | IrOp::IntFloorDiv(a, b)
        | IrOp::IntMod(a, b)
        | IrOp::IntBitAnd(a, b)
        | IrOp::IntBitOr(a, b)
        | IrOp::IntBitXor(a, b)
        | IrOp::IntShl(a, b)
        | IrOp::IntShr(a, b)
        | IrOp::IntCmp(_, a, b)
        | IrOp::FloatAdd(a, b)
        | IrOp::FloatSub(a, b)
        | IrOp::FloatMul(a, b)
        | IrOp::FloatDiv(a, b)
        | IrOp::FloatCmp(_, a, b)
        | IrOp::DynBinOp(_, a, b)
        | IrOp::DynInplaceBinOp(_, a, b)
        | IrOp::DynCmp(_, a, b)
        | IrOp::StoreCell(a, b)
        | IrOp::ListAppend(a, b)
        | IrOp::ListExtend(a, b)
        | IrOp::SetAdd(a, b)
        | IrOp::SetUpdate(a, b)
        | IrOp::DictUpdate(a, b)
        | IrOp::GetItem(a, b)
        | IrOp::DelItem(a, b)
        | IrOp::SetAttr(a, _, b)
        | IrOp::RaiseFrom(a, b)
        | IrOp::ExcMatches(a, b)
        | IrOp::ExcGroupSplit(a, b)
        | IrOp::GenStoreSlot(a, _, b)
        | IrOp::GenFinish(a, b)
        | IrOp::SubIterSend(a, b) => {
            f(*a);
            f(*b);
        }

        IrOp::DictSet(a, b, c)
        | IrOp::SetItem(a, b, c)
        | IrOp::MakeSlice(a, b, c)
        | IrOp::CallDynEx {
            callee: a,
            args_list: b,
            kwargs_dict: c,
        } => {
            f(*a);
            f(*b);
            f(*c);
        }

        IrOp::FormatValue { value, spec, .. } => {
            f(*value);
            f(*spec);
        }

        IrOp::CallDirect { args, .. }
        | IrOp::CallNative { args, .. }
        | IrOp::MakeGenerator {
            init_args: args, ..
        }
        | IrOp::MakeList(args)
        | IrOp::MakeTuple(args)
        | IrOp::MakeSet(args)
        | IrOp::StrConcat(args) => {
            for &v in args {
                f(v);
            }
        }

        IrOp::CallDyn {
            callee,
            args,
            kw_vals,
            ..
        } => {
            f(*callee);
            for &v in args {
                f(v);
            }
            for &v in kw_vals {
                f(v);
            }
        }

        IrOp::MakeFunc {
            captures,
            defaults,
            kw_defaults,
            ..
        } => {
            for &v in captures {
                f(v);
            }
            for &v in defaults {
                f(v);
            }
            for &(_, v) in kw_defaults {
                f(v);
            }
        }

        IrOp::MakeDict(pairs) => {
            for &(k, v) in pairs {
                f(k);
                f(v);
            }
        }

        IrOp::PrepareClass {
            bases, keywords, ..
        } => {
            for &b in bases {
                f(b);
            }
            for &(_, kv) in keywords {
                f(kv);
            }
        }

        IrOp::MakeClass {
            bases,
            dict,
            keywords,
            ..
        } => {
            for &b in bases {
                f(b);
            }
            f(*dict);
            for &(_, kv) in keywords {
                f(kv);
            }
        }

        IrOp::ConstInt(_)
        | IrOp::ConstFloat(_)
        | IrOp::ConstBool(_)
        | IrOp::ConstNone
        | IrOp::ConstBigInt(_)
        | IrOp::ConstStr(_)
        | IrOp::ConstBytes(_)
        | IrOp::ConstComplex(_)
        | IrOp::Param(_)
        | IrOp::LoadLocal(_)
        | IrOp::LoadGlobal(_)
        | IrOp::DelGlobal(_)
        | IrOp::ImportModule(_)
        | IrOp::LoadClosureEnv(_)
        | IrOp::CheckExc
        | IrOp::GetExc
        | IrOp::ClearExc
        | IrOp::PopHandledExc
        | IrOp::LastStopValue
        | IrOp::SetLine(_)
        | IrOp::SumInit
        | IrOp::CheckGlobalEpoch
        | IrOp::CheckTypeEpoch
        | IrOp::Raise(None)
        | IrOp::AssertFail(None)
        | IrOp::PgoInit(_) => {}

        IrOp::PinBuffer { container, .. }
        | IrOp::BufAllocF64(container)
        | IrOp::IsInt(container)
        | IrOp::IsFloat(container)
        | IrOp::IsBool(container)
        | IrOp::PgoRecordParam { val: container, .. }
        | IrOp::PgoRecordBranch {
            taken: container, ..
        }
        | IrOp::PgoRecordCall {
            callee: container, ..
        } => f(*container),
        IrOp::ValEqBits(a, b)
        | IrOp::FusedDotF64(a, b)
        | IrOp::BufLoadBool(a, b)
        | IrOp::BufLoadI64(a, b)
        | IrOp::BufLoadF64(a, b)
        | IrOp::BufLoadU8(a, b) => {
            f(*a);
            f(*b);
        }
        IrOp::FusedBufEval { a, b, c, .. }
        | IrOp::BufStoreBool(a, b, c)
        | IrOp::BufStoreI64(a, b, c)
        | IrOp::BufStoreF64(a, b, c)
        | IrOp::BufStoreU8(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
    }
}

pub(crate) fn visit_op_uses_mut(op: &mut IrOp, mut f: impl FnMut(&mut ValueId)) {
    match op {
        IrOp::Copy(v)
        | IrOp::BoxInt(v)
        | IrOp::BoxFloat(v)
        | IrOp::BoxBool(v)
        | IrOp::UnboxInt(v)
        | IrOp::UnboxFloat(v)
        | IrOp::UnboxBool(v)
        | IrOp::IntToFloat(v)
        | IrOp::IntNeg(v)
        | IrOp::IntInvert(v)
        | IrOp::FloatNeg(v)
        | IrOp::FloatSqrt(v)
        | IrOp::BoolNot(v)
        | IrOp::DynUnaryOp(_, v)
        | IrOp::DynTruthy(v)
        | IrOp::StoreLocal(_, v)
        | IrOp::StoreGlobal(_, v)
        | IrOp::MakeCell(v)
        | IrOp::LoadCell(v)
        | IrOp::SeqLen(v)
        | IrOp::UnpackGet(v, _)
        | IrOp::UnpackSlice(v, _, _)
        | IrOp::IsSequence(v)
        | IrOp::IsMapping(v)
        | IrOp::GetIter(v)
        | IrOp::IterNext(v)
        | IrOp::IsStopIter(v)
        | IrOp::GetAttr(v, _)
        | IrOp::DelAttr(v, _)
        | IrOp::ImportFromAttr(v, _)
        | IrOp::ImportStar(v)
        | IrOp::GenGetState(v)
        | IrOp::GenSetState(v, _)
        | IrOp::GenLoadSlot(v, _)
        | IrOp::GetAwaitable(v)
        | IrOp::SumFinish(v)
        | IrOp::GenSuspend { value: v, .. }
        | IrOp::Raise(Some(v))
        | IrOp::PushHandledExc(v)
        | IrOp::FrameSetLocal(_, v)
        | IrOp::AssertFail(Some(v)) => f(v),

        IrOp::IntAdd(a, b)
        | IrOp::IntSub(a, b)
        | IrOp::IntMul(a, b)
        | IrOp::CheckedIntAdd(a, b)
        | IrOp::CheckedIntSub(a, b)
        | IrOp::CheckedIntMul(a, b)
        | IrOp::SumAddI64(a, b)
        | IrOp::SumAddDyn(a, b)
        | IrOp::IntFloorDiv(a, b)
        | IrOp::IntMod(a, b)
        | IrOp::IntBitAnd(a, b)
        | IrOp::IntBitOr(a, b)
        | IrOp::IntBitXor(a, b)
        | IrOp::IntShl(a, b)
        | IrOp::IntShr(a, b)
        | IrOp::IntCmp(_, a, b)
        | IrOp::FloatAdd(a, b)
        | IrOp::FloatSub(a, b)
        | IrOp::FloatMul(a, b)
        | IrOp::FloatDiv(a, b)
        | IrOp::FloatCmp(_, a, b)
        | IrOp::DynBinOp(_, a, b)
        | IrOp::DynInplaceBinOp(_, a, b)
        | IrOp::DynCmp(_, a, b)
        | IrOp::StoreCell(a, b)
        | IrOp::ListAppend(a, b)
        | IrOp::ListExtend(a, b)
        | IrOp::SetAdd(a, b)
        | IrOp::SetUpdate(a, b)
        | IrOp::DictUpdate(a, b)
        | IrOp::GetItem(a, b)
        | IrOp::DelItem(a, b)
        | IrOp::SetAttr(a, _, b)
        | IrOp::RaiseFrom(a, b)
        | IrOp::ExcMatches(a, b)
        | IrOp::ExcGroupSplit(a, b)
        | IrOp::GenStoreSlot(a, _, b)
        | IrOp::GenFinish(a, b)
        | IrOp::SubIterSend(a, b) => {
            f(a);
            f(b);
        }

        IrOp::DictSet(a, b, c)
        | IrOp::SetItem(a, b, c)
        | IrOp::MakeSlice(a, b, c)
        | IrOp::CallDynEx {
            callee: a,
            args_list: b,
            kwargs_dict: c,
        } => {
            f(a);
            f(b);
            f(c);
        }

        IrOp::FormatValue { value, spec, .. } => {
            f(value);
            f(spec);
        }

        IrOp::CallDirect { args, .. }
        | IrOp::CallNative { args, .. }
        | IrOp::MakeGenerator {
            init_args: args, ..
        }
        | IrOp::MakeList(args)
        | IrOp::MakeTuple(args)
        | IrOp::MakeSet(args)
        | IrOp::StrConcat(args) => {
            for v in args {
                f(v);
            }
        }

        IrOp::CallDyn {
            callee,
            args,
            kw_vals,
            ..
        } => {
            f(callee);
            for v in args {
                f(v);
            }
            for v in kw_vals {
                f(v);
            }
        }

        IrOp::MakeFunc {
            captures,
            defaults,
            kw_defaults,
            ..
        } => {
            for v in captures {
                f(v);
            }
            for v in defaults {
                f(v);
            }
            for (_, v) in kw_defaults {
                f(v);
            }
        }

        IrOp::MakeDict(pairs) => {
            for (k, v) in pairs {
                f(k);
                f(v);
            }
        }

        IrOp::PrepareClass {
            bases, keywords, ..
        } => {
            for b in bases {
                f(b);
            }
            for (_, kv) in keywords {
                f(kv);
            }
        }

        IrOp::MakeClass {
            bases,
            dict,
            keywords,
            ..
        } => {
            for b in bases {
                f(b);
            }
            f(dict);
            for (_, kv) in keywords {
                f(kv);
            }
        }

        IrOp::ConstInt(_)
        | IrOp::ConstFloat(_)
        | IrOp::ConstBool(_)
        | IrOp::ConstNone
        | IrOp::ConstBigInt(_)
        | IrOp::ConstStr(_)
        | IrOp::ConstBytes(_)
        | IrOp::ConstComplex(_)
        | IrOp::Param(_)
        | IrOp::LoadLocal(_)
        | IrOp::LoadGlobal(_)
        | IrOp::DelGlobal(_)
        | IrOp::ImportModule(_)
        | IrOp::LoadClosureEnv(_)
        | IrOp::CheckExc
        | IrOp::GetExc
        | IrOp::ClearExc
        | IrOp::PopHandledExc
        | IrOp::LastStopValue
        | IrOp::SetLine(_)
        | IrOp::SumInit
        | IrOp::CheckGlobalEpoch
        | IrOp::CheckTypeEpoch
        | IrOp::Raise(None)
        | IrOp::AssertFail(None)
        | IrOp::PgoInit(_) => {}

        IrOp::PinBuffer { container, .. }
        | IrOp::BufAllocF64(container)
        | IrOp::IsInt(container)
        | IrOp::IsFloat(container)
        | IrOp::IsBool(container)
        | IrOp::PgoRecordParam { val: container, .. }
        | IrOp::PgoRecordBranch {
            taken: container, ..
        }
        | IrOp::PgoRecordCall {
            callee: container, ..
        } => f(container),
        IrOp::ValEqBits(a, b)
        | IrOp::FusedDotF64(a, b)
        | IrOp::BufLoadBool(a, b)
        | IrOp::BufLoadI64(a, b)
        | IrOp::BufLoadF64(a, b)
        | IrOp::BufLoadU8(a, b) => {
            f(a);
            f(b);
        }
        IrOp::FusedBufEval { a, b, c, .. }
        | IrOp::BufStoreBool(a, b, c)
        | IrOp::BufStoreI64(a, b, c)
        | IrOp::BufStoreF64(a, b, c)
        | IrOp::BufStoreU8(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
    }
}

pub(crate) fn visit_op_uses_pub(op: &IrOp, f: impl FnMut(ValueId)) {
    visit_op_uses(op, f);
}

pub(crate) fn visit_op_uses_mut_pub(op: &mut IrOp, f: impl FnMut(&mut ValueId)) {
    visit_op_uses_mut(op, f);
}
