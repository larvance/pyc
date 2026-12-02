//! Exact overflow-free interval proof for bounded additive loop accumulators.

use pyc_ir::{BlockId, IrFunction, IrOp, Terminator, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::mem2reg::DomTree;

use super::find_natural_loops;

/// Exact closed integer interval `[lo, hi]` used for overflow-free accumulator proofs.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct BoundInterval {
    lo: i128,
    hi: i128,
}

impl BoundInterval {
    const fn point(k: i64) -> Self {
        let v = k as i128;
        Self { lo: v, hi: v }
    }

    const fn new(lo: i128, hi: i128) -> Self {
        Self { lo, hi }
    }

    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    const fn neg(self) -> Option<Self> {
        let Some(lo) = self.hi.checked_neg() else {
            return None;
        };
        let Some(hi) = self.lo.checked_neg() else {
            return None;
        };
        Some(Self { lo, hi })
    }

    fn add(self, other: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_add(other.lo)?,
            hi: self.hi.checked_add(other.hi)?,
        })
    }
}

/// Proves that additive accumulator locals inside constant-bounded `range(N)` loops (e.g.
/// `x = 5; for i in range(10_000_000): x = x + 5 + i`) stay strictly within `[i64::MIN, i64::MAX]`
/// across all `0..=N` iterations and every intermediate sub-expression, adding them to
/// `safe_i64_locals` and their additive ops to `loc_counter_inc_vals`.
///
/// Multiplicative recurrences (`x = x * 5 + x`), unbounded loops, and nested loops are strictly
/// excluded so arbitrary-precision `BigInt` overflow semantics remain 100% exact.
pub(crate) fn prove_bounded_additive_accumulators(
    func: &IrFunction,
    safe_i64_locals: &mut FxHashSet<u32>,
    loc_counter_inc_vals: &mut FxHashMap<u32, Vec<ValueId>>,
) {
    use pyc_ir::{BinOpKind, CmpKind};

    const MAX_TRIP_BOUND: i128 = 1_000_000_000;
    const I64_MIN_128: i128 = i64::MIN as i128;
    const I64_MAX_128: i128 = i64::MAX as i128;

    if func.blocks.is_empty() {
        return;
    }
    let dom = DomTree::build(func);
    let loops = find_natural_loops(func, &dom);
    if loops.is_empty() {
        return;
    }

    // Compute per-block loop nesting depth and collect def_op / stores by local.
    let mut loop_depth: Vec<u32> = vec![0; func.blocks.len()];
    for (_, bbs) in &loops {
        for &b in bbs {
            loop_depth[b.index()] = loop_depth[b.index()].saturating_add(1);
        }
    }

    let mut def_op: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
    let mut stores_by_loc: FxHashMap<u32, Vec<(BlockId, ValueId)>> = FxHashMap::default();
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_op.insert(inst.result, &inst.op);
            if let IrOp::ConstInt(k) = inst.op {
                const_ints.insert(inst.result, k);
            }
            if let IrOp::StoreLocal(loc, val) = inst.op {
                stores_by_loc.entry(loc.0).or_default().push((bb.id, val));
            }
        }
    }

    let unwrap_const = |mut v: ValueId| -> Option<i64> {
        for _ in 0..6 {
            if let Some(&k) = const_ints.get(&v) {
                return Some(k);
            }
            match def_op.get(&v).copied() {
                Some(IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s)) => v = *s,
                Some(IrOp::LoadLocal(l)) => {
                    let st = stores_by_loc.get(&l.0)?;
                    if st.len() == 1 {
                        v = st[0].1;
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    };

    let unwrap_load_local = |mut v: ValueId| -> Option<u32> {
        for _ in 0..6 {
            match def_op.get(&v).copied() {
                Some(IrOp::LoadLocal(l)) => return Some(l.0),
                Some(IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s)) => v = *s,
                _ => return None,
            }
        }
        None
    };

    // Identify depth-1 natural loops with a provably constant-bounded `__range_i_*` counter.
    struct BoundedLoopInfo {
        bbs: FxHashSet<BlockId>,
        trip_count: i128,
        val_bounds: FxHashMap<ValueId, BoundInterval>,
    }

    let mut bounded_loops: Vec<BoundedLoopInfo> = Vec::new();
    for (header, bbs) in &loops {
        if loop_depth[header.index()] != 1 {
            continue;
        }
        // Extract `(lhs, rhs)` of the range-bound `<` comparison driving loop entry/exit:
        // handles both post-unbox `IntCmp(Lt, lhs, rhs)` directly in `header` AND pre-unbox
        // `DynCmp(Lt, lhs, rhs) -> CheckExc -> bb_truthy: DynTruthy -> Branch(in_loop, out_loop)`.
        let find_lt_cond = || -> Option<(ValueId, ValueId)> {
            let mut cur_bb = *header;
            for _hop in 0..2 {
                let Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                    ..
                } = func.blocks[cur_bb.index()].terminator
                else {
                    return None;
                };
                if bbs.contains(&then_bb) && !bbs.contains(&else_bb) {
                    let cmp_val = match def_op.get(&cond).copied() {
                        Some(IrOp::DynTruthy(inner)) => *inner,
                        _ => cond,
                    };
                    match def_op.get(&cmp_val).copied() {
                        Some(IrOp::IntCmp(CmpKind::Lt, l, r) | IrOp::DynCmp(CmpKind::Lt, l, r)) => {
                            return Some((*l, *r));
                        }
                        _ => return None,
                    }
                }
                // Pre-unbox `CheckExc` branch: `then_bb` is outside exception handler, `else_bb`
                // is the continuation block inside `bbs` holding `DynTruthy`.
                if matches!(def_op.get(&cond), Some(IrOp::CheckExc))
                    && !bbs.contains(&then_bb)
                    && bbs.contains(&else_bb)
                {
                    cur_bb = else_bb;
                } else {
                    return None;
                }
            }
            None
        };
        let Some((lhs, rhs)) = find_lt_cond() else {
            continue;
        };
        let Some(counter_loc) = unwrap_load_local(lhs) else {
            continue;
        };
        let is_range_counter = func
            .locals
            .get(counter_loc as usize)
            .is_some_and(|d| d.name.starts_with("__range_i_"));
        let Some(stop) = unwrap_const(rhs) else {
            continue;
        };
        if stop < 0 || (stop as i128) > MAX_TRIP_BOUND {
            continue;
        }

        // Verify counter_loc starts at constant `start >= 0` outside the loop and increments by
        // constant `step >= 1` inside the loop.
        let Some(c_stores) = stores_by_loc.get(&counter_loc) else {
            continue;
        };
        let mut init_start: Option<i64> = None;
        let mut step_val: Option<i64> = None;
        let mut inc_blocks: Vec<BlockId> = Vec::new();
        let mut counter_ok = true;
        for &(sbb, sval) in c_stores {
            if bbs.contains(&sbb) {
                let inc_ok = match def_op.get(&sval).copied() {
                    Some(
                        IrOp::IntAdd(a, b)
                        | IrOp::CheckedIntAdd(a, b)
                        | IrOp::DynBinOp(BinOpKind::Add, a, b)
                        | IrOp::DynInplaceBinOp(BinOpKind::Add, a, b),
                    ) => {
                        if unwrap_load_local(*a) == Some(counter_loc) {
                            unwrap_const(*b)
                        } else if unwrap_load_local(*b) == Some(counter_loc) {
                            unwrap_const(*a)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                match inc_ok {
                    Some(st) if st >= 1 => {
                        if let Some(prev) = step_val
                            && prev != st
                        {
                            counter_ok = false;
                            break;
                        }
                        step_val = Some(st);
                        inc_blocks.push(sbb);
                    }
                    _ => {
                        counter_ok = false;
                        break;
                    }
                }
            } else if let Some(k) = unwrap_const(sval)
                && k >= 0
            {
                init_start = Some(init_start.map_or(k, |p| p.min(k)));
            } else {
                counter_ok = false;
                break;
            }
        }
        let (Some(start), Some(step)) = (init_start, step_val) else {
            continue;
        };
        if !counter_ok {
            continue;
        }
        if !is_range_counter {
            // For general `while` counters, prove that every backedge latch to `header` is
            // dominated by an increment block so the counter strictly advances on every iteration.
            let backedge_latches: Vec<BlockId> = dom
                .preds
                .get(header.index())
                .map(|ps| ps.iter().copied().filter(|p| bbs.contains(p)).collect())
                .unwrap_or_default();
            let all_latches_inc = !backedge_latches.is_empty()
                && backedge_latches
                    .iter()
                    .all(|&latch| inc_blocks.iter().any(|&ibb| dom.dominates(ibb, latch)));
            if !all_latches_inc {
                continue;
            }
        }
        let span = (stop as i128).saturating_sub(start as i128).max(0);
        let trip_count = (span + (step as i128) - 1) / (step as i128);
        if trip_count > MAX_TRIP_BOUND {
            continue;
        }

        // Compute known intervals for constants, the range counter, and locals copied directly
        // from the counter (e.g. `i = __range_i_0` / `__gpriv_i`).
        let mut loc_bounds: FxHashMap<u32, BoundInterval> = FxHashMap::default();
        loc_bounds.insert(
            counter_loc,
            BoundInterval::new(start as i128, (stop as i128).max(start as i128)),
        );
        let mut val_bounds: FxHashMap<ValueId, BoundInterval> = FxHashMap::default();
        for (&v, &k) in &const_ints {
            val_bounds.insert(v, BoundInterval::point(k));
        }

        for _ in 0..4 {
            for bb in &func.blocks {
                for inst in &bb.insts {
                    let iv = match inst.op {
                        IrOp::ConstInt(k) => Some(BoundInterval::point(k)),
                        IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s) => {
                            val_bounds.get(&s).copied()
                        }
                        IrOp::LoadLocal(l) => loc_bounds.get(&l.0).copied(),
                        _ => None,
                    };
                    if let Some(b) = iv {
                        val_bounds.insert(inst.result, b);
                    }
                }
            }
            for (&loc_id, sts) in &stores_by_loc {
                if loc_id == counter_loc || sts.is_empty() {
                    continue;
                }
                let mut acc: Option<BoundInterval> = None;
                let mut ok = true;
                for &(_, sv) in sts {
                    if let Some(&b) = val_bounds.get(&sv) {
                        acc = Some(acc.map_or(b, |p| p.join(b)));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && let Some(b) = acc {
                    loc_bounds.insert(loc_id, b);
                }
            }
        }

        bounded_loops.push(BoundedLoopInfo {
            bbs: bbs.clone(),
            trip_count,
            val_bounds,
        });
    }

    if bounded_loops.is_empty() {
        return;
    }

    // Recursively flatten a pure additive chain rooted at `LoadLocal(target_loc)` into
    // `(per_iter_step_delta, prefix_min_overshoot, prefix_max_overshoot, chain_op_ids)`.
    fn decompose_additive_chain(
        v: ValueId,
        target_loc: u32,
        def_op: &FxHashMap<ValueId, &IrOp>,
        val_bounds: &FxHashMap<ValueId, BoundInterval>,
        depth: u32,
    ) -> Option<(BoundInterval, i128, i128, Vec<ValueId>)> {
        if depth > 16 {
            return None;
        }
        match def_op.get(&v).copied()? {
            IrOp::LoadLocal(l) if l.0 == target_loc => {
                Some((BoundInterval::new(0, 0), 0, 0, Vec::new()))
            }
            IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s) => {
                decompose_additive_chain(*s, target_loc, def_op, val_bounds, depth + 1)
            }
            IrOp::DynBinOp(kind @ (BinOpKind::Add | BinOpKind::Sub), a, b)
            | IrOp::DynInplaceBinOp(kind @ (BinOpKind::Add | BinOpKind::Sub), a, b) => {
                let try_side =
                    |rec_arg: ValueId,
                     delta_arg: ValueId,
                     is_sub: bool|
                     -> Option<(BoundInterval, i128, i128, Vec<ValueId>)> {
                        let delta_raw = val_bounds.get(&delta_arg).copied()?;
                        let delta = if is_sub { delta_raw.neg()? } else { delta_raw };
                        let (prev_step, prev_pmin, prev_pmax, mut ops) = decompose_additive_chain(
                            rec_arg,
                            target_loc,
                            def_op,
                            val_bounds,
                            depth + 1,
                        )?;
                        let next_step = prev_step.add(delta)?;
                        let pmin = prev_pmin.min(next_step.lo);
                        let pmax = prev_pmax.max(next_step.hi);
                        ops.push(v);
                        Some((next_step, pmin, pmax, ops))
                    };
                if *kind == BinOpKind::Add {
                    try_side(*a, *b, false).or_else(|| try_side(*b, *a, false))
                } else {
                    try_side(*a, *b, true)
                }
            }
            IrOp::IntAdd(a, b) | IrOp::CheckedIntAdd(a, b) => {
                let try_side =
                    |rec_arg: ValueId,
                     delta_arg: ValueId|
                     -> Option<(BoundInterval, i128, i128, Vec<ValueId>)> {
                        let delta = val_bounds.get(&delta_arg).copied()?;
                        let (prev_step, prev_pmin, prev_pmax, mut ops) = decompose_additive_chain(
                            rec_arg,
                            target_loc,
                            def_op,
                            val_bounds,
                            depth + 1,
                        )?;
                        let next_step = prev_step.add(delta)?;
                        let pmin = prev_pmin.min(next_step.lo);
                        let pmax = prev_pmax.max(next_step.hi);
                        ops.push(v);
                        Some((next_step, pmin, pmax, ops))
                    };
                try_side(*a, *b).or_else(|| try_side(*b, *a))
            }
            IrOp::IntSub(a, b) | IrOp::CheckedIntSub(a, b) => {
                let delta = val_bounds.get(b).copied()?.neg()?;
                let (prev_step, prev_pmin, prev_pmax, mut ops) =
                    decompose_additive_chain(*a, target_loc, def_op, val_bounds, depth + 1)?;
                let next_step = prev_step.add(delta)?;
                let pmin = prev_pmin.min(next_step.lo);
                let pmax = prev_pmax.max(next_step.hi);
                ops.push(v);
                Some((next_step, pmin, pmax, ops))
            }
            _ => None,
        }
    }

    for (&loc_id, sts) in &stores_by_loc {
        if safe_i64_locals.contains(&loc_id) || sts.len() < 2 {
            continue;
        }
        // Check if this local is updated inside exactly ONE bounded depth-1 loop.
        for bl in &bounded_loops {
            let mut init_iv: Option<BoundInterval> = None;
            let mut step_iv: Option<BoundInterval> = None;
            let mut worst_pmin: i128 = 0;
            let mut worst_pmax: i128 = 0;
            let mut chain_ops: Vec<ValueId> = Vec::new();
            let mut in_loop_updates = 0usize;
            let mut all_ok = true;

            for &(sbb, sval) in sts {
                if bl.bbs.contains(&sbb) {
                    if loop_depth[sbb.index()] != 1 {
                        all_ok = false;
                        break;
                    }
                    if let Some((st, pmin, pmax, ops)) =
                        decompose_additive_chain(sval, loc_id, &def_op, &bl.val_bounds, 0)
                    {
                        in_loop_updates += 1;
                        step_iv = Some(step_iv.map_or(st, |p| p.join(st)));
                        worst_pmin = worst_pmin.min(pmin);
                        worst_pmax = worst_pmax.max(pmax);
                        chain_ops.extend(ops);
                    } else {
                        all_ok = false;
                        break;
                    }
                } else {
                    if loop_depth[sbb.index()] != 0 {
                        all_ok = false;
                        break;
                    }
                    if let Some(&b) = bl.val_bounds.get(&sval) {
                        init_iv = Some(init_iv.map_or(b, |p| p.join(b)));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
            }

            // Require at most one additive update per iteration along each path (conservative:
            // multiply by `in_loop_updates` so even sequential `x += a; x += b` is sound!).
            let (Some(init), Some(step)) = (init_iv, step_iv) else {
                continue;
            };
            if !all_ok || in_loop_updates == 0 || chain_ops.is_empty() {
                continue;
            }
            let total_steps = bl.trip_count.saturating_mul(in_loop_updates as i128);
            let min_delta = total_steps.checked_mul(step.lo.min(0));
            let max_delta = total_steps.checked_mul(step.hi.max(0));
            let fits = match (min_delta, max_delta) {
                (Some(md), Some(xd)) => {
                    let lo_end = init.lo.checked_add(md);
                    let hi_end = init.hi.checked_add(xd);
                    match (lo_end, hi_end) {
                        (Some(lo), Some(hi)) => {
                            let lo_mid = lo.checked_add(worst_pmin.min(0));
                            let hi_mid = hi.checked_add(worst_pmax.max(0));
                            matches!(
                                (lo_mid, hi_mid),
                                (Some(lm), Some(hm))
                                    if lo >= I64_MIN_128
                                        && hi <= I64_MAX_128
                                        && lm >= I64_MIN_128
                                        && hm <= I64_MAX_128
                            )
                        }
                        _ => false,
                    }
                }
                _ => false,
            };
            if fits {
                safe_i64_locals.insert(loc_id);
                loc_counter_inc_vals.insert(loc_id, chain_ops);
                break;
            }
        }
    }
}
