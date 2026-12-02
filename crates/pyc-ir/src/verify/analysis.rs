//! Dataflow analyses over verified SSA IR: provably non-zero floats, dynamic liveness,
//! and back-edge loop allocation reachability.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{BlockId, CmpKind, IrFunction, IrOp, IrType, Terminator, ValueId};

use super::VerifyDom;

/// Computes the set of `IrType::Float64` SSA values in `func` that are mathematically guaranteed
/// to be finite and non-zero (`!= 0.0` and `!is_nan()`) at every use site dominated by their
/// definition, enabling zero-branch native `fdiv` emission in both Cranelift and LLVM backends.
pub fn compute_nonzero_floats(func: &IrFunction) -> FxHashSet<ValueId> {
    let mut nonzero: FxHashSet<ValueId> = FxHashSet::default();
    if func.blocks.is_empty() {
        return nonzero;
    }

    const I64_MIN_128: i128 = i64::MIN as i128;
    const I64_MAX_128: i128 = i64::MAX as i128;
    let fits_i64 = |lo: i128, hi: i128| -> bool { lo >= I64_MIN_128 && hi <= I64_MAX_128 };

    let dom = VerifyDom::build(func);

    // Pre-index constant ints, IntAdd defs, and IntCmp defs.
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut int_adds: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default();
    let mut int_cmps: FxHashMap<ValueId, (CmpKind, ValueId, ValueId)> = FxHashMap::default();
    for bb in &func.blocks {
        if !dom.reachable[bb.id.index()] {
            continue;
        }
        for inst in &bb.insts {
            match inst.op {
                IrOp::ConstInt(k) => {
                    const_ints.insert(inst.result, k);
                }
                IrOp::IntAdd(a, b) => {
                    int_adds.insert(inst.result, (a, b));
                }
                IrOp::IntCmp(kind, a, b) => {
                    int_cmps.insert(inst.result, (kind, a, b));
                }
                _ => {}
            }
        }
    }

    // Identify monotone non-negative induction block parameters: `pv = phi(init >= 0, pv + step > 0)`.
    // Maps `pv -> (header_block, min_init, max_step)`.
    let mut mono_ivs: FxHashMap<ValueId, (BlockId, i64, i64)> = FxHashMap::default();
    for bb in &func.blocks {
        if !dom.reachable[bb.id.index()] || bb.params.is_empty() {
            continue;
        }
        let hdr = bb.id;
        let preds = &dom.preds[hdr.index()];
        if preds.is_empty() {
            continue;
        }
        for (pidx, &(pv, pty)) in bb.params.iter().enumerate() {
            if pty != IrType::Int64 {
                continue;
            }
            let mut min_init: Option<i64> = None;
            let mut max_step: i64 = 0;
            let mut saw_back = false;
            let mut ok = true;
            for &pred in preds {
                let mut check_edge = |args: &[ValueId]| {
                    let Some(&arg) = args.get(pidx) else {
                        ok = false;
                        return;
                    };
                    if dom.dominates(hdr, pred) {
                        saw_back = true;
                        let step = int_adds.get(&arg).and_then(|&(x, y)| {
                            if x == pv {
                                const_ints.get(&y).copied()
                            } else if y == pv {
                                const_ints.get(&x).copied()
                            } else {
                                None
                            }
                        });
                        if let Some(s) = step
                            && s > 0
                            && s <= 1_000_000_000
                        {
                            max_step = max_step.max(s);
                        } else {
                            ok = false;
                        }
                    } else if let Some(&init) = const_ints.get(&arg)
                        && init >= 0
                    {
                        min_init = Some(min_init.map_or(init, |cur| cur.min(init)));
                    } else {
                        ok = false;
                    }
                };
                match &func.blocks[pred.index()].terminator {
                    Terminator::Jump(t, args) if *t == hdr => check_edge(args),
                    Terminator::Branch {
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                        ..
                    } => {
                        if *then_bb == hdr {
                            check_edge(then_args);
                        }
                        if *else_bb == hdr {
                            check_edge(else_args);
                        }
                    }
                    _ => {}
                }
                if !ok {
                    break;
                }
            }
            if ok
                && saw_back
                && let Some(init) = min_init
            {
                mono_ivs.insert(pv, (hdr, init, max_step));
            }
        }
    }

    // Iterative dominator-tree DFS with scoped `(lo, hi)` `i128` intervals.
    let mut intervals: FxHashMap<ValueId, (i128, i128)> = FxHashMap::default();
    let mut nonneg_floats: FxHashSet<ValueId> = FxHashSet::default();
    let mut pos_floats: FxHashSet<ValueId> = FxHashSet::default();

    enum Frame {
        Enter(BlockId),
        Restore(Vec<(ValueId, Option<(i128, i128)>)>),
    }

    let tighten = |intervals: &mut FxHashMap<ValueId, (i128, i128)>,
                   saved: &mut Vec<(ValueId, Option<(i128, i128)>)>,
                   v: ValueId,
                   new_lo: i128,
                   new_hi: i128| {
        let prev = intervals.get(&v).copied();
        let (cur_lo, cur_hi) = prev.unwrap_or((I64_MIN_128, I64_MAX_128));
        let lo = cur_lo.max(new_lo);
        let hi = cur_hi.min(new_hi);
        if lo <= hi && prev != Some((lo, hi)) {
            saved.push((v, prev));
            intervals.insert(v, (lo, hi));
        }
    };

    let mut stack: Vec<Frame> = vec![Frame::Enter(BlockId(0))];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Restore(entries) => {
                for (v, old) in entries.into_iter().rev() {
                    if let Some(iv) = old {
                        intervals.insert(v, iv);
                    } else {
                        intervals.remove(&v);
                    }
                }
            }
            Frame::Enter(bid) => {
                let mut saved: Vec<(ValueId, Option<(i128, i128)>)> = Vec::new();

                // Apply dominating single-predecessor branch guard constraints.
                if dom.preds[bid.index()].len() == 1 {
                    let p = dom.preds[bid.index()][0];
                    if let Terminator::Branch {
                        cond,
                        then_bb,
                        else_bb,
                        ..
                    } = func.blocks[p.index()].terminator
                        && then_bb != else_bb
                        && let Some(&(raw_kind, a, b)) = int_cmps.get(&cond)
                    {
                        let kind = if bid == then_bb {
                            Some(raw_kind)
                        } else if bid == else_bb {
                            match raw_kind {
                                CmpKind::Lt => Some(CmpKind::GtE),
                                CmpKind::LtE => Some(CmpKind::Gt),
                                CmpKind::Gt => Some(CmpKind::LtE),
                                CmpKind::GtE => Some(CmpKind::Lt),
                                CmpKind::Eq => Some(CmpKind::NotEq),
                                CmpKind::NotEq => Some(CmpKind::Eq),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(k) = kind {
                            let ra = intervals.get(&a).copied();
                            let rb = intervals.get(&b).copied();
                            match k {
                                CmpKind::Lt => {
                                    if let Some((_, bhi)) = rb {
                                        tighten(
                                            &mut intervals,
                                            &mut saved,
                                            a,
                                            I64_MIN_128,
                                            bhi - 1,
                                        );
                                    }
                                    if let Some((alo, _)) = ra {
                                        tighten(
                                            &mut intervals,
                                            &mut saved,
                                            b,
                                            alo + 1,
                                            I64_MAX_128,
                                        );
                                    }
                                }
                                CmpKind::LtE => {
                                    if let Some((_, bhi)) = rb {
                                        tighten(&mut intervals, &mut saved, a, I64_MIN_128, bhi);
                                    }
                                    if let Some((alo, _)) = ra {
                                        tighten(&mut intervals, &mut saved, b, alo, I64_MAX_128);
                                    }
                                }
                                CmpKind::Gt => {
                                    if let Some((blo, _)) = rb {
                                        tighten(
                                            &mut intervals,
                                            &mut saved,
                                            a,
                                            blo + 1,
                                            I64_MAX_128,
                                        );
                                    }
                                    if let Some((_, ahi)) = ra {
                                        tighten(
                                            &mut intervals,
                                            &mut saved,
                                            b,
                                            I64_MIN_128,
                                            ahi - 1,
                                        );
                                    }
                                }
                                CmpKind::GtE => {
                                    if let Some((blo, _)) = rb {
                                        tighten(&mut intervals, &mut saved, a, blo, I64_MAX_128);
                                    }
                                    if let Some((_, ahi)) = ra {
                                        tighten(&mut intervals, &mut saved, b, I64_MIN_128, ahi);
                                    }
                                }
                                CmpKind::Eq => {
                                    if let Some((blo, bhi)) = rb {
                                        tighten(&mut intervals, &mut saved, a, blo, bhi);
                                    }
                                    if let Some((alo, ahi)) = ra {
                                        tighten(&mut intervals, &mut saved, b, alo, ahi);
                                    }
                                }
                                _ => {}
                            }
                            // If `a` or `b` is a monotone non-negative loop IV of `p` with
                            // upper bound preventing `pv + step` wraparound, tighten its lower bound!
                            for cand in [a, b] {
                                if let Some(&(hdr, init, step)) = mono_ivs.get(&cand)
                                    && hdr == p
                                    && let Some((_, hi)) = intervals.get(&cand).copied()
                                    && hi <= I64_MAX_128 - i128::from(step)
                                {
                                    tighten(&mut intervals, &mut saved, cand, i128::from(init), hi);
                                }
                            }
                        }
                    }
                }

                // Walk instructions in `bid`, propagating intervals and non-zero floats.
                for inst in &func.blocks[bid.index()].insts {
                    let res = inst.result;
                    let new_iv = match inst.op {
                        IrOp::ConstInt(k) => Some((i128::from(k), i128::from(k))),
                        IrOp::Copy(x) => {
                            if nonzero.contains(&x) {
                                nonzero.insert(res);
                            }
                            if nonneg_floats.contains(&x) {
                                nonneg_floats.insert(res);
                            }
                            if pos_floats.contains(&x) {
                                pos_floats.insert(res);
                            }
                            intervals.get(&x).copied()
                        }
                        IrOp::IntAdd(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh))) => {
                                    let (lo, hi) = (al.saturating_add(bl), ah.saturating_add(bh));
                                    fits_i64(lo, hi).then_some((lo, hi))
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntSub(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh))) => {
                                    let (lo, hi) = (al.saturating_sub(bh), ah.saturating_sub(bl));
                                    fits_i64(lo, hi).then_some((lo, hi))
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntMul(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh))) => {
                                    let p1 = al.checked_mul(bl);
                                    let p2 = al.checked_mul(bh);
                                    let p3 = ah.checked_mul(bl);
                                    let p4 = ah.checked_mul(bh);
                                    if let (Some(c1), Some(c2), Some(c3), Some(c4)) =
                                        (p1, p2, p3, p4)
                                    {
                                        let lo = c1.min(c2).min(c3).min(c4);
                                        let hi = c1.max(c2).max(c3).max(c4);
                                        fits_i64(lo, hi).then_some((lo, hi))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntShr(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh)))
                                    if bl == bh && (0..63).contains(&bl) =>
                                {
                                    let s = bl as u32;
                                    Some((al >> s, ah >> s))
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntBitAnd(a, b) => {
                            if let Some((bl, bh)) = intervals.get(&b).copied()
                                && bl == bh
                                && bl >= 0
                            {
                                Some((0, bh))
                            } else if let Some((al, ah)) = intervals.get(&a).copied()
                                && al == ah
                                && al >= 0
                            {
                                Some((0, ah))
                            } else {
                                None
                            }
                        }
                        IrOp::IntFloorDiv(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh))) if bl == bh && bl > 0 => {
                                    Some((al.div_euclid(bl), ah.div_euclid(bl)))
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntMod(_, b) => {
                            if let Some((bl, bh)) = intervals.get(&b).copied()
                                && bl == bh
                                && bl > 0
                            {
                                Some((0, bl - 1))
                            } else {
                                None
                            }
                        }
                        IrOp::IntNeg(a) => intervals
                            .get(&a)
                            .copied()
                            .filter(|&(al, _)| al > I64_MIN_128)
                            .map(|(al, ah)| (-ah, -al)),
                        IrOp::ConstFloat(f) => {
                            if f.is_finite() {
                                if f > 0.0 {
                                    pos_floats.insert(res);
                                    nonneg_floats.insert(res);
                                    nonzero.insert(res);
                                } else if f == 0.0 {
                                    nonneg_floats.insert(res);
                                } else {
                                    nonzero.insert(res);
                                }
                            }
                            None
                        }
                        IrOp::IntToFloat(x) => {
                            if let Some((lo, hi)) = intervals.get(&x).copied() {
                                if lo >= 1 {
                                    pos_floats.insert(res);
                                    nonneg_floats.insert(res);
                                    nonzero.insert(res);
                                } else if lo >= 0 {
                                    nonneg_floats.insert(res);
                                } else if hi <= -1 {
                                    nonzero.insert(res);
                                }
                            }
                            None
                        }
                        IrOp::FloatNeg(x) => {
                            if nonzero.contains(&x) {
                                nonzero.insert(res);
                            }
                            None
                        }
                        IrOp::FloatAdd(a, b) => {
                            if (pos_floats.contains(&a) && nonneg_floats.contains(&b))
                                || (nonneg_floats.contains(&a) && pos_floats.contains(&b))
                            {
                                pos_floats.insert(res);
                                nonneg_floats.insert(res);
                                nonzero.insert(res);
                            } else if nonneg_floats.contains(&a) && nonneg_floats.contains(&b) {
                                nonneg_floats.insert(res);
                            }
                            None
                        }
                        _ => None,
                    };
                    if let Some((lo, hi)) = new_iv {
                        let prev = intervals.insert(res, (lo, hi));
                        saved.push((res, prev));
                    }
                }

                stack.push(Frame::Restore(saved));
                for &child in dom.children[bid.index()].iter().rev() {
                    stack.push(Frame::Enter(child));
                }
            }
        }
    }

    nonzero
}

/// Computes `Dyn` SSA value liveness and safe per-instruction temporary-drain positions.
///
/// Returns `(live_in_by_block, safe_drain_after_inst_by_block)` where `safe_drain_after[bb][i]`
/// is `true` iff no unpinned `Dyn` SSA register is live immediately after instruction `i` of `bb`.
/// Values stored into single-store non-cell `Dyn` locals (either in the defining block or in its
/// unique normal successor across a `CheckExc` guard, dominating every other use) are recognized
/// as `pinned_dyn` because the local slot owns a `+1` reference count until `frame_exit`.
pub fn compute_dyn_liveness(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    val_types: &FxHashMap<ValueId, IrType>,
) -> (
    FxHashMap<BlockId, FxHashSet<ValueId>>,
    FxHashMap<BlockId, Vec<bool>>,
) {
    let dom = VerifyDom::build(ir_fn);

    let mut store_counts = vec![0usize; ir_fn.locals.len()];
    let mut def_block: FxHashMap<ValueId, (BlockId, usize)> = FxHashMap::default();
    let mut pinned_dyn: FxHashSet<ValueId> = FxHashSet::default();
    let mut val_uses: FxHashMap<ValueId, Vec<(BlockId, usize)>> = FxHashMap::default();

    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        for (idx, inst) in bb.insts.iter().enumerate() {
            def_block.insert(inst.result, (bid, idx));
            match inst.op {
                IrOp::ConstNone | IrOp::BoxBool(_) | IrOp::BoxFloat(_) | IrOp::Param(_) => {
                    pinned_dyn.insert(inst.result);
                }
                IrOp::StoreLocal(loc, _) if loc.index() < store_counts.len() => {
                    store_counts[loc.index()] += 1;
                }
                _ => {}
            }
            inst.op.for_each_use(|u| {
                val_uses.entry(u).or_default().push((bid, idx));
            });
        }
        let term_pos = bb.insts.len();
        bb.terminator.for_each_use(|u| {
            val_uses.entry(u).or_default().push((bid, term_pos));
        });
    }

    let is_drain_barrier = |op: &IrOp| {
        matches!(
            op,
            IrOp::StoreLocal(_, _) | IrOp::StoreGlobal(_, _) | IrOp::DelGlobal(_)
        )
    };

    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        for (idx, inst) in bb.insts.iter().enumerate() {
            if let IrOp::StoreLocal(loc, val) = inst.op
                && loc.index() < ir_fn.locals.len()
                && !ir_fn.locals[loc.index()].is_cell
                && ir_fn.locals[loc.index()].ty == IrType::Dyn
                && store_counts[loc.index()] == 1
                && let Some(&(db, di)) = def_block.get(&val)
            {
                let safe_path = if db == bid {
                    di < idx
                        && !bb.insts[di + 1..idx]
                            .iter()
                            .any(|mid| is_drain_barrier(&mid.op))
                } else {
                    // Single-predecessor normal successor (e.g. `val = call(); CheckExc; br exc, bid; bid: StoreLocal(loc, val)`).
                    dom.preds.get(bid.index()).is_some_and(|ps| ps == &[db])
                        && !ir_fn.blocks[db.index()].insts[di + 1..]
                            .iter()
                            .any(|mid| is_drain_barrier(&mid.op))
                        && !bb.insts[..idx].iter().any(|mid| is_drain_barrier(&mid.op))
                };
                if safe_path {
                    let all_uses_dominated = val_uses.get(&val).is_none_or(|uses| {
                        uses.iter().all(|&(ub, ui)| {
                            if ub == bid {
                                ui >= idx
                            } else {
                                dom.dominates(bid, ub)
                            }
                        })
                    });
                    if all_uses_dominated {
                        pinned_dyn.insert(val);
                    }
                }
            }
        }
    }

    let is_dyn =
        |v: ValueId| val_types.get(&v).copied() == Some(IrType::Dyn) && !pinned_dyn.contains(&v);

    let mut block_uses: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut block_defs: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();

    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        let mut uses = FxHashSet::default();
        let mut defs = FxHashSet::default();
        for &(pv, pty) in &bb.params {
            if pty == IrType::Dyn {
                defs.insert(pv);
            }
        }
        for inst in &bb.insts {
            inst.op.for_each_use(|u| {
                if is_dyn(u) && !defs.contains(&u) {
                    uses.insert(u);
                }
            });
            if inst.ty == IrType::Dyn {
                defs.insert(inst.result);
            }
        }
        bb.terminator.for_each_use(|u| {
            if is_dyn(u) && !defs.contains(&u) {
                uses.insert(u);
            }
        });
        block_uses.insert(bid, uses);
        block_defs.insert(bid, defs);
    }

    let mut live_in: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut live_out: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    for &bid in rpo {
        live_in.insert(bid, FxHashSet::default());
        live_out.insert(bid, FxHashSet::default());
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &bid in rpo.iter().rev() {
            let bb = &ir_fn.blocks[bid.index()];
            let mut out = FxHashSet::default();
            bb.terminator.for_each_succ(|t| {
                if let Some(s) = live_in.get(&t) {
                    out.extend(s.iter().copied());
                }
            });

            let defs = &block_defs[&bid];
            let mut new_in = block_uses[&bid].clone();
            for &v in &out {
                if !defs.contains(&v) {
                    new_in.insert(v);
                }
            }

            if new_in != live_in[&bid] || out != live_out[&bid] {
                live_in.insert(bid, new_in);
                live_out.insert(bid, out);
                changed = true;
            }
        }
    }

    let mut safe_drain: FxHashMap<BlockId, Vec<bool>> = FxHashMap::default();
    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        let mut live = live_out[&bid].clone();
        bb.terminator.for_each_use(|u| {
            if is_dyn(u) {
                live.insert(u);
            }
        });
        let mut flags = vec![false; bb.insts.len()];
        for (i, inst) in bb.insts.iter().enumerate().rev() {
            flags[i] = live.is_empty();
            live.remove(&inst.result);
            inst.op.for_each_use(|u| {
                if is_dyn(u) {
                    live.insert(u);
                }
            });
        }
        safe_drain.insert(bid, flags);
    }

    (live_in, safe_drain)
}

/// Returns the set of `(backedge_bb, header_bb)` unconditional jump back-edges whose natural loop
/// body contains at least one block marked `true` in `block_may_alloc`.
///
/// This ensures loop-closing increment blocks (which themselves only execute `i += 1`) still drain
/// temporary objects allocated earlier in the same loop iteration (such as inside `if`/`else`
/// branches or loop body blocks), while keeping pure non-allocating numeric loops zero-FFI.
pub fn compute_backedge_loop_may_alloc(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    block_may_alloc: &[bool],
) -> FxHashSet<(BlockId, BlockId)> {
    let n = ir_fn.blocks.len();
    let mut rpo_pos: FxHashMap<BlockId, usize> = FxHashMap::default();
    for (idx, &bid) in rpo.iter().enumerate() {
        rpo_pos.insert(bid, idx);
    }
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for &bid in rpo {
        ir_fn.blocks[bid.index()].terminator.for_each_succ(|s| {
            if rpo_pos.contains_key(&s) && s.index() < n {
                preds[s.index()].push(bid);
            }
        });
    }

    let mut result: FxHashSet<(BlockId, BlockId)> = FxHashSet::default();
    for (rpo_idx, &bid) in rpo.iter().enumerate() {
        if let Terminator::Jump(target, _) = ir_fn.blocks[bid.index()].terminator
            && rpo_pos.get(&target).is_some_and(|&tp| tp <= rpo_idx)
        {
            let mut visited: FxHashSet<BlockId> = FxHashSet::default();
            visited.insert(target);
            let mut may_alloc = block_may_alloc
                .get(target.index())
                .copied()
                .unwrap_or(false);
            let mut worklist = Vec::new();
            if visited.insert(bid) {
                if block_may_alloc.get(bid.index()).copied().unwrap_or(false) {
                    may_alloc = true;
                }
                worklist.push(bid);
            }
            while !may_alloc && let Some(u) = worklist.pop() {
                for &p in &preds[u.index()] {
                    if visited.insert(p) {
                        if block_may_alloc.get(p.index()).copied().unwrap_or(false) {
                            may_alloc = true;
                            break;
                        }
                        worklist.push(p);
                    }
                }
            }
            if may_alloc {
                result.insert((bid, target));
            }
        }
    }
    result
}
