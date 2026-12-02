//! Operator-tree linear/bilinear/trilinear buffer fusion (`FusedBufEval`).

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, UnaryOpKind, ValueId,
};

use crate::passes::visit_op_uses_pub;

use super::{
    FUSED_OP_AFFINE, FUSED_OP_AXPBY, FUSED_OP_AXPBYPCZ, FUSED_OP_MUL_ADD, FUSED_OP_MUL_SUB,
};

#[derive(Clone, Debug)]
enum FusedPlan {
    /// `sum(terms[k].0 * terms[k].1) + bias` (1..=3 distinct buffer terms).
    Linear {
        terms: Vec<(ValueId, f64)>,
        bias: f64,
    },
    /// `a * b + c` or `a * b - c`.
    MulAddSub {
        a: ValueId,
        b: ValueId,
        c: ValueId,
        is_sub: bool,
    },
}

pub(super) fn fuse_operator_trees(
    func: &mut IrFunction,
    info: &crate::type_infer::FnTypeInfo,
) -> bool {
    let mut changed = false;
    for _round in 0..8 {
        if !try_fuse_one_operator_tree(func, info) {
            break;
        }
        changed = true;
    }
    changed
}

fn try_fuse_one_operator_tree(func: &mut IrFunction, info: &crate::type_infer::FnTypeInfo) -> bool {
    // Build use counts, def locations `(BlockId, inst_idx)`, constant float map, and predecessor counts.
    let mut use_count: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut def_loc: FxHashMap<ValueId, (BlockId, usize)> = FxHashMap::default();
    let mut def_inst: FxHashMap<ValueId, &IrInst> = FxHashMap::default();
    let mut const_f64: FxHashMap<ValueId, f64> = FxHashMap::default();
    let mut pred_count: FxHashMap<BlockId, u32> = FxHashMap::default();
    let mut already_fused_blocks: FxHashSet<BlockId> = FxHashSet::default();

    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            def_loc.insert(inst.result, (bb.id, ii));
            def_inst.insert(inst.result, inst);
            if matches!(
                inst.op,
                IrOp::FusedBufEval { .. }
                    | IrOp::FusedBufReduce { .. }
                    | IrOp::FusedBufWhere { .. }
            ) {
                already_fused_blocks.insert(bb.id);
            }
            visit_op_uses_pub(&inst.op, |u| {
                *use_count.entry(u).or_insert(0) += 1;
            });
            match inst.op {
                IrOp::ConstFloat(f) => {
                    const_f64.insert(inst.result, f);
                }
                IrOp::ConstInt(k) => {
                    const_f64.insert(inst.result, k as f64);
                }
                _ => {}
            }
        }
        match bb.terminator {
            Terminator::Jump(t, _) => {
                *pred_count.entry(t).or_insert(0) += 1;
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => {
                *use_count.entry(cond).or_insert(0) += 1;
                *pred_count.entry(then_bb).or_insert(0) += 1;
                *pred_count.entry(else_bb).or_insert(0) += 1;
            }
            Terminator::Return(v) => {
                *use_count.entry(v).or_insert(0) += 1;
            }
            Terminator::Unreachable => {}
        }
    }
    // Propagate float constants through BoxFloat / BoxInt / Copy.
    for _ in 0..2 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst.op {
                    IrOp::BoxFloat(s) | IrOp::BoxInt(s) | IrOp::Copy(s) => {
                        if let Some(&f) = const_f64.get(&s) {
                            const_f64.insert(inst.result, f);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Mark all blocks that are inside an existing fused fallback branch so we don't re-fuse them!
    let mut skip_blocks: FxHashSet<BlockId> = already_fused_blocks.clone();
    {
        let mut stack: Vec<BlockId> = Vec::new();
        for bb in &func.blocks {
            if bb.insts.iter().any(|i| {
                matches!(
                    i.op,
                    IrOp::FusedBufEval { .. }
                        | IrOp::FusedBufReduce { .. }
                        | IrOp::FusedBufWhere { .. }
                )
            }) && let Terminator::Branch {
                then_bb, else_bb, ..
            } = bb.terminator
            {
                // `then_bb` is the slow fallback chain (when `IsStopIter` is true), `else_bb` is fast merge!
                // Walk from `then_bb` until reaching `else_bb`'s successor merge block.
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
                            // Do not chase into shared unwind bb1.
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

    // Search for a maximal single-use `DynBinOp(Add|Sub|Mul|Div)` / `DynUnaryOp(Neg)` chain ending at `end_val`!
    // Each step in a Python expression is:
    //   `bb_k: ...; v_k = DynBinOp(...); chk = CheckExc; branch chk, unwind_bb, bb_{k+1}`
    // where intermediate blocks `bb_1..bb_m` have `pred_count == 1` and only pure loads/consts + 1 op!
    let mut candidate: Option<(BlockId, usize, BlockId, ValueId, FusedPlan, Vec<ValueId>)> = None;

    for bb in &func.blocks {
        if skip_blocks.contains(&bb.id) {
            continue;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            if !matches!(
                inst.op,
                IrOp::DynBinOp(
                    BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div,
                    _,
                    _
                ) | IrOp::DynUnaryOp(UnaryOpKind::Neg, _)
            ) {
                continue;
            }
            // Only fuse at the ROOT of a chain (either used by non-DynBinOp or used >1 times).
            let is_root =
                !is_consumed_by_fusible_binop(func, inst.result, &use_count, &skip_blocks);
            if !is_root {
                continue;
            }

            // Trace backwards through single-use `DynBinOp` operands residing in single-pred chain blocks!
            let mut chain_blocks: Vec<BlockId> = vec![bb.id];
            let mut op_count = 0u32;
            let Some(plan) = extract_fused_plan(
                inst.result,
                &def_inst,
                &def_loc,
                &use_count,
                &const_f64,
                &pred_count,
                &skip_blocks,
                &mut chain_blocks,
                &mut op_count,
            ) else {
                continue;
            };
            if op_count < 2 {
                continue;
            }

            // Find the earliest block `start_bb` in the chain (must dominate all chain blocks cleanly
            // via a linear `CheckExc` branch chain from `start_bb` -> ... -> `bb.id`!).
            let Some((start_bb, start_ii, after_bb)) =
                verify_linear_chain(func, &chain_blocks, bb.id, ii)
            else {
                continue;
            };

            // Collect all leaf operand values needed by `plan`, and ensure every leaf is defined
            // BEFORE `(start_bb, start_ii)` (dominates `start_bb`) OR is a simple `LoadLocal` we can
            // hoist into `start_bb`! Skip trees whose leaves are statically proven scalars.
            let leaves = plan_leaves(&plan);
            if leaves
                .iter()
                .any(|lv| info.val_types.get(lv).is_some_and(|t| t.is_unboxed()))
            {
                continue;
            }
            let mut leaf_locals: Vec<Option<LocalId>> = Vec::with_capacity(leaves.len());
            let mut all_avail = true;
            for &lv in &leaves {
                let Some(&(lb, lii)) = def_loc.get(&lv) else {
                    all_avail = false;
                    break;
                };
                if !chain_blocks.contains(&lb) || (lb == start_bb && lii < start_ii) {
                    leaf_locals.push(None);
                } else if let Some(li) = def_inst.get(&lv)
                    && let IrOp::LoadLocal(loc) = li.op
                {
                    // Safe to hoist `LoadLocal(loc)` before `start_ii` because chain blocks contain no `StoreLocal`!
                    leaf_locals.push(Some(loc));
                } else {
                    all_avail = false;
                    break;
                }
            }
            if !all_avail {
                continue;
            }

            // Record `(start_bb, start_ii, after_bb, end_val, plan, leaves)` and materialize!
            let _ = leaf_locals;
            candidate = Some((start_bb, start_ii, after_bb, inst.result, plan, leaves));
            break;
        }
        if candidate.is_some() {
            break;
        }
    }

    let Some((start_bb, start_ii, after_bb, end_val, plan, leaves)) = candidate else {
        return false;
    };

    // Resolve each leaf either directly (defined before `start_ii`) or via a fresh `LoadLocal` emitted in `start_bb`!
    let mut leaf_local_lookup: FxHashMap<ValueId, LocalId> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::LoadLocal(loc) = inst.op {
                leaf_local_lookup.insert(inst.result, loc);
            }
        }
    }
    let mut defined_before_start: FxHashSet<ValueId> = FxHashSet::default();
    {
        // All values defined outside the chain blocks or strictly before `start_ii` in `start_bb`.
        // Recompute chain block set from `start_bb` -> `after_bb`.
        let mut chain_set = FxHashSet::default();
        let mut cur = start_bb;
        loop {
            chain_set.insert(cur);
            if cur == after_bb {
                break;
            }
            match func.blocks[cur.index()].terminator {
                Terminator::Branch { else_bb, .. } => cur = else_bb,
                Terminator::Jump(t, _) => cur = t,
                _ => break,
            }
        }
        chain_set.remove(&after_bb);
        for bb in &func.blocks {
            if !chain_set.contains(&bb.id) {
                for inst in &bb.insts {
                    defined_before_start.insert(inst.result);
                }
            } else if bb.id == start_bb {
                for inst in bb.insts.iter().take(start_ii) {
                    defined_before_start.insert(inst.result);
                }
            }
        }
    }

    // Rewrite CFG:
    //   `start_bb`: prefix insts (< start_ii) + hoisted leaf LoadLocals + `FusedBufEval` + `IsStopIter`
    //               -> branch is_stop, `slow_entry_bb`, `fast_store_bb`
    //   `fast_store_bb`: StoreLocal(res_slot, fused) -> jump `merge_bb`
    //   `slow_entry_bb`: original insts (>= start_ii) & original terminator of `start_bb`
    //   `slow_store_bb`: StoreLocal(res_slot, end_val) -> jump `merge_bb`
    //   `merge_bb`: `end_val = LoadLocal(res_slot)` -> jump `after_bb`
    //   (original terminator at end of chain pointing to `after_bb` redirected to `slow_store_bb`!)

    let Some(end_bb) = func
        .blocks
        .iter()
        .find(|bb| bb.insts.iter().any(|i| i.result == end_val))
        .map(|bb| bb.id)
    else {
        return false;
    };

    let res_slot = func.new_local(
        format!("__fused_res_{}", func.locals.len()),
        IrType::Dyn,
        None,
        false,
        false,
    );

    let slow_entry_bb = func.new_block();
    let fast_store_bb = func.new_block();
    let slow_store_bb = func.new_block();
    let merge_bb = func.new_block();

    // Move tail of `start_bb` (`>= start_ii`) into `slow_entry_bb`.
    let tail_start = func.blocks[start_bb.index()].insts.split_off(start_ii);
    let orig_start_term = std::mem::replace(
        &mut func.blocks[start_bb.index()].terminator,
        Terminator::Unreachable,
    );
    func.blocks[slow_entry_bb.index()].insts = tail_start;
    func.blocks[slow_entry_bb.index()].terminator = orig_start_term;

    // Emit hoisted leaf values in `start_bb`.
    let mut leaf_mapped: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for lv in leaves {
        if defined_before_start.contains(&lv) {
            leaf_mapped.insert(lv, lv);
        } else if let Some(&loc) = leaf_local_lookup.get(&lv) {
            let nl = func.emit(start_bb, IrType::Dyn, IrOp::LoadLocal(loc));
            leaf_mapped.insert(lv, nl);
        } else {
            return false;
        }
    }

    let dummy_none = func.emit(start_bb, IrType::Dyn, IrOp::ConstNone);
    let fused_op = match plan {
        FusedPlan::Linear { terms, bias } => match terms.len() {
            1 => IrOp::FusedBufEval {
                op_tag: FUSED_OP_AFFINE,
                a: leaf_mapped[&terms[0].0],
                b: dummy_none,
                c: dummy_none,
                s0: terms[0].1,
                s1: 0.0,
                s2: 0.0,
                bias,
            },
            2 => IrOp::FusedBufEval {
                op_tag: FUSED_OP_AXPBY,
                a: leaf_mapped[&terms[0].0],
                b: leaf_mapped[&terms[1].0],
                c: dummy_none,
                s0: terms[0].1,
                s1: terms[1].1,
                s2: 0.0,
                bias,
            },
            3 => IrOp::FusedBufEval {
                op_tag: FUSED_OP_AXPBYPCZ,
                a: leaf_mapped[&terms[0].0],
                b: leaf_mapped[&terms[1].0],
                c: leaf_mapped[&terms[2].0],
                s0: terms[0].1,
                s1: terms[1].1,
                s2: terms[2].1,
                bias,
            },
            _ => return false,
        },
        FusedPlan::MulAddSub { a, b, c, is_sub } => IrOp::FusedBufEval {
            op_tag: if is_sub {
                FUSED_OP_MUL_SUB
            } else {
                FUSED_OP_MUL_ADD
            },
            a: leaf_mapped[&a],
            b: leaf_mapped[&b],
            c: leaf_mapped[&c],
            s0: 1.0,
            s1: 1.0,
            s2: 1.0,
            bias: 0.0,
        },
    };

    let fused_v = func.emit(start_bb, IrType::Dyn, fused_op);
    let is_fb = func.emit(start_bb, IrType::Bool, IrOp::IsStopIter(fused_v));
    func.terminate(
        start_bb,
        Terminator::Branch {
            cond: is_fb,
            then_bb: slow_entry_bb,
            else_bb: fast_store_bb,
            then_args: Vec::new(),
            else_args: Vec::new(),
        },
    );

    // `fast_store_bb` -> store `fused_v` into `res_slot` -> `merge_bb`!
    func.emit(
        fast_store_bb,
        IrType::Dyn,
        IrOp::StoreLocal(res_slot, fused_v),
    );
    func.terminate(fast_store_bb, Terminator::jump(merge_bb));

    // Rename `end_val`'s definition inside the slow chain (`actual_end_bb`) to a fresh `slow_end_v`
    // so `merge_bb` can define the original `end_val` SSA name via `LoadLocal(res_slot)`!
    let actual_end_bb = if end_bb == start_bb {
        slow_entry_bb
    } else {
        end_bb
    };
    let slow_end_v = ValueId(func.next_value);
    func.next_value = func.next_value.saturating_add(1);
    for inst in &mut func.blocks[actual_end_bb.index()].insts {
        if inst.result == end_val {
            inst.result = slow_end_v;
        }
    }

    // Redirect `actual_end_bb`'s non-unwind edge (`after_bb`) -> `slow_store_bb`!
    match &mut func.blocks[actual_end_bb.index()].terminator {
        Terminator::Branch { else_bb, .. } if *else_bb == after_bb => {
            *else_bb = slow_store_bb;
        }
        Terminator::Jump(t, _) if *t == after_bb => {
            *t = slow_store_bb;
        }
        _ => return false,
    }

    // `slow_store_bb`: store `slow_end_v` -> `res_slot`, jump `merge_bb`.
    func.emit(
        slow_store_bb,
        IrType::Dyn,
        IrOp::StoreLocal(res_slot, slow_end_v),
    );
    func.terminate(slow_store_bb, Terminator::jump(merge_bb));

    // `merge_bb`: restore `end_val = LoadLocal(res_slot)` and jump `after_bb`!
    func.blocks[merge_bb.index()].insts.push(IrInst {
        result: end_val,
        ty: IrType::Dyn,
        op: IrOp::LoadLocal(res_slot),
    });
    func.terminate(merge_bb, Terminator::jump(after_bb));

    true
}

fn is_consumed_by_fusible_binop(
    func: &IrFunction,
    v: ValueId,
    use_count: &FxHashMap<ValueId, u32>,
    skip_blocks: &FxHashSet<BlockId>,
) -> bool {
    if use_count.get(&v).copied().unwrap_or(0) != 1 {
        return false;
    }
    for bb in &func.blocks {
        if skip_blocks.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            match inst.op {
                IrOp::DynBinOp(
                    BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div,
                    a,
                    b,
                ) if a == v || b == v => return true,
                IrOp::DynUnaryOp(UnaryOpKind::Neg, a) if a == v => return true,
                _ => {}
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn extract_fused_plan(
    v: ValueId,
    def_inst: &FxHashMap<ValueId, &IrInst>,
    def_loc: &FxHashMap<ValueId, (BlockId, usize)>,
    use_count: &FxHashMap<ValueId, u32>,
    const_f64: &FxHashMap<ValueId, f64>,
    pred_count: &FxHashMap<BlockId, u32>,
    skip_blocks: &FxHashSet<BlockId>,
    chain_blocks: &mut Vec<BlockId>,
    op_count: &mut u32,
) -> Option<FusedPlan> {
    let inst = def_inst.get(&v)?;
    if let IrOp::DynBinOp(kind @ (BinOpKind::Add | BinOpKind::Sub), a, b) = inst.op {
        // Check `a * b +/- c` non-linear elementwise pattern first!
        let is_sub = kind == BinOpKind::Sub;
        if use_count.get(&a).copied().unwrap_or(0) == 1
            && let Some(da) = def_inst.get(&a)
            && let IrOp::DynBinOp(BinOpKind::Mul, ma, mb) = da.op
            && !const_f64.contains_key(&ma)
            && !const_f64.contains_key(&mb)
            && !const_f64.contains_key(&b)
            && let Some(&(ba, _)) = def_loc.get(&a)
            && !skip_blocks.contains(&ba)
        {
            if !chain_blocks.contains(&ba) {
                chain_blocks.push(ba);
            }
            *op_count = 2;
            return Some(FusedPlan::MulAddSub {
                a: ma,
                b: mb,
                c: b,
                is_sub,
            });
        }
    } else if !matches!(
        inst.op,
        IrOp::DynBinOp(BinOpKind::Mul | BinOpKind::Div, _, _)
            | IrOp::DynUnaryOp(UnaryOpKind::Neg, _)
    ) {
        return None;
    }

    // Otherwise recursively parse as a linear combination `sum(w_i * buf_i) + bias`!
    let mut terms: Vec<(ValueId, f64)> = Vec::new();
    let mut bias = 0.0f64;
    if !collect_linear(
        v,
        1.0,
        true,
        def_inst,
        def_loc,
        use_count,
        const_f64,
        pred_count,
        skip_blocks,
        chain_blocks,
        op_count,
        &mut terms,
        &mut bias,
    ) {
        return None;
    }

    // Coalesce duplicate buffer references (`a * 2.0 + a * 3.0 -> a * 5.0`).
    let mut merged: Vec<(ValueId, f64)> = Vec::new();
    for (bv, w) in terms {
        if let Some((_, existing_w)) = merged.iter_mut().find(|(id, _)| *id == bv) {
            *existing_w += w;
        } else {
            merged.push((bv, w));
        }
    }
    if merged.is_empty() || merged.len() > 3 {
        return None;
    }
    Some(FusedPlan::Linear {
        terms: merged,
        bias,
    })
}

#[allow(clippy::too_many_arguments)]
fn collect_linear(
    v: ValueId,
    scale: f64,
    is_root: bool,
    def_inst: &FxHashMap<ValueId, &IrInst>,
    def_loc: &FxHashMap<ValueId, (BlockId, usize)>,
    use_count: &FxHashMap<ValueId, u32>,
    const_f64: &FxHashMap<ValueId, f64>,
    pred_count: &FxHashMap<BlockId, u32>,
    skip_blocks: &FxHashSet<BlockId>,
    chain_blocks: &mut Vec<BlockId>,
    op_count: &mut u32,
    terms: &mut Vec<(ValueId, f64)>,
    bias: &mut f64,
) -> bool {
    if let Some(&c) = const_f64.get(&v) {
        *bias += scale * c;
        return true;
    }
    let can_expand = is_root || use_count.get(&v).copied().unwrap_or(0) == 1;
    if can_expand
        && let Some(inst) = def_inst.get(&v)
        && let Some(&(bid, _)) = def_loc.get(&v)
        && !skip_blocks.contains(&bid)
        && (is_root || pred_count.get(&bid).copied().unwrap_or(0) == 1 || bid == BlockId(0))
    {
        match inst.op {
            IrOp::DynBinOp(BinOpKind::Add, a, b) => {
                if !chain_blocks.contains(&bid) {
                    chain_blocks.push(bid);
                }
                *op_count += 1;
                return collect_linear(
                    a,
                    scale,
                    false,
                    def_inst,
                    def_loc,
                    use_count,
                    const_f64,
                    pred_count,
                    skip_blocks,
                    chain_blocks,
                    op_count,
                    terms,
                    bias,
                ) && collect_linear(
                    b,
                    scale,
                    false,
                    def_inst,
                    def_loc,
                    use_count,
                    const_f64,
                    pred_count,
                    skip_blocks,
                    chain_blocks,
                    op_count,
                    terms,
                    bias,
                );
            }
            IrOp::DynBinOp(BinOpKind::Sub, a, b) => {
                if !chain_blocks.contains(&bid) {
                    chain_blocks.push(bid);
                }
                *op_count += 1;
                return collect_linear(
                    a,
                    scale,
                    false,
                    def_inst,
                    def_loc,
                    use_count,
                    const_f64,
                    pred_count,
                    skip_blocks,
                    chain_blocks,
                    op_count,
                    terms,
                    bias,
                ) && collect_linear(
                    b,
                    -scale,
                    false,
                    def_inst,
                    def_loc,
                    use_count,
                    const_f64,
                    pred_count,
                    skip_blocks,
                    chain_blocks,
                    op_count,
                    terms,
                    bias,
                );
            }
            IrOp::DynBinOp(BinOpKind::Mul, a, b) => {
                if let Some(&k) = const_f64.get(&b) {
                    if !chain_blocks.contains(&bid) {
                        chain_blocks.push(bid);
                    }
                    *op_count += 1;
                    return collect_linear(
                        a,
                        scale * k,
                        false,
                        def_inst,
                        def_loc,
                        use_count,
                        const_f64,
                        pred_count,
                        skip_blocks,
                        chain_blocks,
                        op_count,
                        terms,
                        bias,
                    );
                }
                if let Some(&k) = const_f64.get(&a) {
                    if !chain_blocks.contains(&bid) {
                        chain_blocks.push(bid);
                    }
                    *op_count += 1;
                    return collect_linear(
                        b,
                        scale * k,
                        false,
                        def_inst,
                        def_loc,
                        use_count,
                        const_f64,
                        pred_count,
                        skip_blocks,
                        chain_blocks,
                        op_count,
                        terms,
                        bias,
                    );
                }
                return false;
            }
            IrOp::DynBinOp(BinOpKind::Div, a, b) => {
                if let Some(&k) = const_f64.get(&b)
                    && k != 0.0
                    && k.is_finite()
                {
                    if !chain_blocks.contains(&bid) {
                        chain_blocks.push(bid);
                    }
                    *op_count += 1;
                    return collect_linear(
                        a,
                        scale / k,
                        false,
                        def_inst,
                        def_loc,
                        use_count,
                        const_f64,
                        pred_count,
                        skip_blocks,
                        chain_blocks,
                        op_count,
                        terms,
                        bias,
                    );
                }
                return false;
            }
            IrOp::DynUnaryOp(UnaryOpKind::Neg, a) => {
                if !chain_blocks.contains(&bid) {
                    chain_blocks.push(bid);
                }
                *op_count += 1;
                return collect_linear(
                    a,
                    -scale,
                    false,
                    def_inst,
                    def_loc,
                    use_count,
                    const_f64,
                    pred_count,
                    skip_blocks,
                    chain_blocks,
                    op_count,
                    terms,
                    bias,
                );
            }
            _ => {}
        }
    }

    // Leaf buffer value!
    terms.push((v, scale));
    true
}

fn plan_leaves(plan: &FusedPlan) -> Vec<ValueId> {
    match plan {
        FusedPlan::Linear { terms, .. } => terms.iter().map(|(v, _)| *v).collect(),
        FusedPlan::MulAddSub { a, b, c, .. } => vec![*a, *b, *c],
    }
}

/// Verifies `chain_blocks` forms a pure linear `CheckExc` branch chain from `start_bb` to `end_bb`,
/// with NO side effects (`StoreLocal`, `StoreGlobal`, calls) inside the chain.
/// Returns `(start_bb, start_inst_idx, after_end_bb)`.
fn verify_linear_chain(
    func: &IrFunction,
    chain_blocks: &[BlockId],
    end_bb: BlockId,
    end_ii: usize,
) -> Option<(BlockId, usize, BlockId)> {
    let set: FxHashSet<BlockId> = chain_blocks.iter().copied().collect();

    // Find the unique entry block of `set` (the one whose predecessor is NOT in `set`).
    let mut succ_in_set: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut has_pred_in_set: FxHashSet<BlockId> = FxHashSet::default();

    for &bid in chain_blocks {
        if bid == end_bb {
            continue;
        }
        let bb = &func.blocks[bid.index()];
        match bb.terminator {
            Terminator::Branch {
                then_bb: _,
                else_bb,
                ..
            } if set.contains(&else_bb) => {
                succ_in_set.insert(bid, else_bb);
                has_pred_in_set.insert(else_bb);
            }
            Terminator::Jump(t, _) if set.contains(&t) => {
                succ_in_set.insert(bid, t);
                has_pred_in_set.insert(t);
            }
            _ => return None,
        }
    }

    let starts: Vec<BlockId> = chain_blocks
        .iter()
        .copied()
        .filter(|b| !has_pred_in_set.contains(b))
        .collect();
    if starts.len() != 1 {
        return None;
    }
    let start_bb = starts[0];

    // Walk linearly from `start_bb` to `end_bb` and ensure every block in `set` is visited and pure.
    let mut cur = start_bb;
    let mut visited = 0usize;
    loop {
        visited += 1;
        let bb = &func.blocks[cur.index()];
        let check_from = if cur == start_bb {
            // Find first DynBinOp or DynUnaryOp(Neg) in `start_bb`.
            bb.insts.iter().position(|i| {
                matches!(
                    i.op,
                    IrOp::DynBinOp(_, _, _) | IrOp::DynUnaryOp(UnaryOpKind::Neg, _)
                )
            })?
        } else {
            0
        };
        let check_to = if cur == end_bb {
            end_ii + 1
        } else {
            bb.insts.len()
        };
        for inst in &bb.insts[check_from..check_to] {
            match inst.op {
                IrOp::DynBinOp(_, _, _)
                | IrOp::DynUnaryOp(UnaryOpKind::Neg, _)
                | IrOp::CheckExc
                | IrOp::LoadLocal(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstInt(_)
                | IrOp::BoxFloat(_)
                | IrOp::BoxInt(_)
                | IrOp::Copy(_)
                | IrOp::SetLine(_) => {}
                _ => return None,
            }
        }
        if cur == end_bb {
            break;
        }
        cur = *succ_in_set.get(&cur)?;
    }
    if visited != set.len() {
        return None;
    }

    // Verify `end_bb` finishes right after `end_ii` (+ optional `CheckExc`) and transitions to `after_bb`.
    let ebb = &func.blocks[end_bb.index()];
    let rem = &ebb.insts[end_ii + 1..];
    let after_bb = match (rem, &ebb.terminator) {
        ([chk], Terminator::Branch { cond, else_bb, .. })
            if matches!(chk.op, IrOp::CheckExc) && *cond == chk.result =>
        {
            *else_bb
        }
        ([], Terminator::Jump(t, _)) => *t,
        _ => return None,
    };

    let start_ii = func.blocks[start_bb.index()].insts.iter().position(|i| {
        matches!(
            i.op,
            IrOp::DynBinOp(_, _, _) | IrOp::DynUnaryOp(UnaryOpKind::Neg, _)
        )
    })?;

    Some((start_bb, start_ii, after_bb))
}

// =========================================================================
// 2. List Comprehension Preallocated Buffer Fusion (`[a[i] * 2.0 + b[i] for i in range(n)]`)
// =========================================================================
