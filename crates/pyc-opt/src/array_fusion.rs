//! Phase 16 Zero-Copy Buffer Expression Fusion (`array_fusion.rs`).
//!
//! Eliminates temporary intermediate array allocations and `PyObject` dispatch overhead across:
//! 1. **Chained `Py_buffer` Operator DAG Fusion (`fuse_operator_trees`)**: recognizes multi-op
//!    arithmetic trees (`a * 2.0 + b`, `(a * 2.0 + b) * 0.5 - c`, `a * b + c`, `a * 2.0 + 1.5`)
//!    over `Py_buffer` array objects and emits a single guarded `IrOp::FusedBufEval` with 100%
//!    sound untouched fallback (`IsStopIter`) for non-buffer / polymorphic types.
//! 2. **List Comprehension Preallocated Buffer Fusion (`fuse_list_comprehensions`)**: recognizes
//!    `[expr(a[i], b[i], ...) for i in range(n)]` (`MakeList([])` + `ListAppend` loops) and
//!    lowers them directly into single-allocation `BufAllocF64(n)` + `PinBuffer` + unboxed
//!    `BufLoadF64`/`BufStoreF64` SIMD-vectorizable loops!

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, Terminator,
    UnaryOpKind, ValueId,
};

use crate::passes::visit_op_uses_pub;

const FUSED_OP_AFFINE: u8 = 0;
const FUSED_OP_AXPBY: u8 = 1;
const FUSED_OP_AXPBYPCZ: u8 = 2;
const FUSED_OP_MUL_ADD: u8 = 3;
const FUSED_OP_MUL_SUB: u8 = 4;

const FUSED_RED_SUM: u8 = 0;
const FUSED_RED_DOT: u8 = 1;
const FUSED_RED_MIN: u8 = 2;
const FUSED_RED_MAX: u8 = 3;
const FUSED_RED_NORM2: u8 = 4;
const FUSED_RED_EXT_MUL: u8 = 0x10;

const FUSED_CMP_GT: u8 = 0;
const FUSED_CMP_LT: u8 = 1;
const FUSED_CMP_GTE: u8 = 2;
const FUSED_CMP_LTE: u8 = 3;
const FUSED_CMP_EQ: u8 = 4;
const FUSED_CMP_NEQ: u8 = 5;
const FUSED_WHERE_BUF_RHS: u8 = 0x10;
const FUSED_WHERE_MASK_ONLY: u8 = 0x20;

const SAFE_COMP_LEN: i64 = 100_000_000;

/// Runs Phase 16 & Phase 30 zero-copy multi-dtype buffer expression, reduction, and comprehension
/// fusion across all functions in `module`.
pub fn fuse_arrays_module(module: &mut IrModule) -> bool {
    let mut defined_globals: FxHashSet<String> = FxHashSet::default();
    for f in &module.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrOp::StoreGlobal(ref name, _) = inst.op {
                    defined_globals.insert(name.clone());
                }
            }
        }
    }
    let infos = crate::type_infer::infer_module(module);
    let mut changed = false;
    for (idx, func) in module.functions.iter_mut().enumerate() {
        if fuse_reductions(func, &infos[idx], &defined_globals) {
            changed = true;
        }
        if fuse_operator_trees(func, &infos[idx]) {
            changed = true;
        }
        if func.id != module.entry && fuse_where_comprehensions(func) {
            changed = true;
        }
        if func.id != module.entry && fuse_list_comprehensions(func) {
            changed = true;
        }
    }
    changed
}

// =========================================================================
// 1. Chained `Py_buffer` Operator DAG Fusion (`a * 2.0 + b`, `(a * 2 + b) * 0.5 - c`, `a * b + c`)
// =========================================================================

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

fn fuse_operator_trees(func: &mut IrFunction, info: &crate::type_infer::FnTypeInfo) -> bool {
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

/// Detects `out = MakeList([]); for i in range(0, n): out.append(f64_expr(a[i], b[i], ...))`
/// and transforms `out = MakeList([])` + `ListAppend(out, val)` inside a guarded preallocated
/// fast path using `BufAllocF64(n)` + `PinBuffer` + `SetItem` (which `loop_opt` then compiles into
/// a zero-bounds-check `BufLoadF64` + `FloatMul`/`FloatAdd` + `BufStoreF64` SIMD loop!).
/// Matched `MakeList([])` + counted `ListAppend` loop eligible for preallocated fusion.
struct CompSite {
    pre_bb: BlockId,
    header_bb: BlockId,
    out_loc: LocalId,
    cur_loc: LocalId,
    stop_loc: LocalId,
    app_bb: BlockId,
    app_ii: usize,
    app_val: ValueId,
    alloc_is_i64: bool,
}

fn fuse_list_comprehensions(func: &mut IrFunction) -> bool {
    let mut changed = false;

    // Look for a block `pre_bb` that ends with:
    //   `ml = MakeList([]); StoreLocal(out_loc, ml); ... StoreLocal(__range_i, 0); StoreLocal(__range_stop, stop); jump header_bb`
    // where the loop at `header_bb` has ONE `ListAppend(LoadLocal(out_loc), val)` and NO other
    // modification to `out_loc`, and `val` is a float-like or int-like expression over `GetItem`s!
    let mut def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut def_ty: FxHashMap<ValueId, IrType> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_op.insert(inst.result, inst.op.clone());
            def_ty.insert(inst.result, inst.ty);
        }
    }

    let mut target_site: Option<CompSite> = None;

    for bb in &func.blocks {
        let Terminator::Jump(header_bb, _) = bb.terminator else {
            continue;
        };
        if header_bb == bb.id {
            continue;
        }
        // Check `bb` initializes an empty list `out_loc`, `__range_i = 0`, and `__range_stop = stop`.
        let mut empty_list_loc: Option<LocalId> = None;
        let mut range_i_loc: Option<LocalId> = None;
        let mut range_stop_loc: Option<LocalId> = None;
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                if let Some(IrOp::MakeList(items)) = def_op.get(&val)
                    && items.is_empty()
                {
                    empty_list_loc = Some(loc);
                }
                let lname = &func.locals[loc.index()].name;
                if lname.starts_with("__range_i_")
                    && matches!(def_op.get(&val), Some(IrOp::ConstInt(0)))
                {
                    range_i_loc = Some(loc);
                } else if lname.starts_with("__range_stop_") {
                    range_stop_loc = Some(loc);
                }
            }
        }
        let (Some(out_loc), Some(cur_loc), Some(stop_loc)) =
            (empty_list_loc, range_i_loc, range_stop_loc)
        else {
            continue;
        };
        if func.locals[out_loc.index()].is_cell {
            continue;
        }

        // Verify `header_bb` is a simple `cur < stop` loop with a single `ListAppend(LoadLocal(out_loc), val)`
        // in its loop body and NO nested loops or other calls!
        let hbb = &func.blocks[header_bb.index()];
        let has_lt = hbb.insts.iter().any(|i| {
            matches!(
                i.op,
                IrOp::IntCmp(CmpKind::Lt, _, _) | IrOp::DynCmp(CmpKind::Lt, _, _)
            )
        });
        if !has_lt {
            continue;
        }

        // Walk reachable blocks from `header_bb` that loop back to `header_bb`.
        let loop_blocks = collect_simple_loop_blocks(func, header_bb);
        if loop_blocks.is_empty() || loop_blocks.contains(&bb.id) {
            continue;
        }

        let mut append_site: Option<(BlockId, usize, ValueId)> = None;
        let mut valid = true;
        let mut has_getitem = false;
        let mut has_float_hint = false;
        let mut has_int_hint = false;

        for &lb in &loop_blocks {
            for (ii, inst) in func.blocks[lb.index()].insts.iter().enumerate() {
                match &inst.op {
                    IrOp::ListAppend(arr, val) => {
                        if matches!(def_op.get(arr), Some(IrOp::LoadLocal(l)) if *l == out_loc) {
                            if append_site.is_some() {
                                valid = false;
                                break;
                            }
                            append_site = Some((lb, ii, *val));
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    IrOp::GetItem(_, _) => has_getitem = true,
                    IrOp::ConstFloat(_)
                    | IrOp::BoxFloat(_)
                    | IrOp::FloatAdd(_, _)
                    | IrOp::FloatSub(_, _)
                    | IrOp::FloatMul(_, _)
                    | IrOp::FloatDiv(_, _)
                    | IrOp::FloatCmp(_, _, _) => {
                        has_float_hint = true;
                    }
                    IrOp::DynBinOp(
                        BinOpKind::BitXor
                        | BinOpKind::BitAnd
                        | BinOpKind::BitOr
                        | BinOpKind::FloorDiv
                        | BinOpKind::Mod,
                        _,
                        _,
                    ) => {
                        has_int_hint = true;
                    }
                    IrOp::DynBinOp(BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul, a, b)
                    | IrOp::DynCmp(_, a, b) => {
                        if matches!(def_op.get(a), Some(IrOp::BoxInt(_)))
                            || matches!(def_op.get(b), Some(IrOp::BoxInt(_)))
                        {
                            has_int_hint = true;
                        }
                    }
                    IrOp::StoreLocal(loc, _) if *loc == out_loc => {
                        valid = false;
                        break;
                    }
                    IrOp::CallDirect { .. }
                    | IrOp::CallDyn { .. }
                    | IrOp::CallDynEx { .. }
                    | IrOp::SetItem(_, _, _)
                    | IrOp::DelItem(_, _)
                    | IrOp::StoreGlobal(_, _)
                    | IrOp::PinBuffer { .. }
                    | IrOp::BufAllocF64(_)
                    | IrOp::BufAllocI64(_) => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !valid {
                break;
            }
        }

        if valid
            && has_getitem
            && (has_float_hint || has_int_hint)
            && let Some((app_bb, app_ii, app_val)) = append_site
        {
            target_site = Some(CompSite {
                pre_bb: bb.id,
                header_bb,
                out_loc,
                cur_loc,
                stop_loc,
                app_bb,
                app_ii,
                app_val,
                alloc_is_i64: !has_float_hint && has_int_hint,
            });
            break;
        }
    }

    if let Some(CompSite {
        pre_bb,
        header_bb,
        out_loc,
        cur_loc,
        stop_loc,
        app_bb,
        app_ii,
        app_val,
        alloc_is_i64,
    }) = target_site
    {
        // Rewrite into a guarded preallocated fast path:
        //   Preheader: check `stop` is `i64` (via `IsInt` if `Dyn`) and `0 <= stop <= SAFE_COMP_LEN`.
        //   Fast path: `out_loc = BufAllocF64/I64(stop)` -> jump to cloned fast loop where `ListAppend(out, val)`
        //              is replaced by `SetItem(out, BoxInt(LoadLocal(cur_loc)), val)`!
        //              (Then `loop_opt` immediately sees a pure `SetItem`/`GetItem` loop on `out_loc`
        //               and all input buffers, pins them ALL, proves 1D BCE, and emits 100% unboxed
        //               `BufLoad*` + arithmetic + `BufStore*` with ZERO FFI calls!)
        //   Slow path: untouched original `header_bb` (`MakeList([])` + `ListAppend`)!
        let loop_blocks = collect_simple_loop_blocks(func, header_bb);
        let mut body_sorted: Vec<BlockId> = loop_blocks.iter().copied().collect();
        body_sorted.sort_by_key(|b| b.0);

        let guard_bb = func.new_block();
        let mut cur_g = guard_bb;
        let stop_i64_v = if func.locals[stop_loc.index()].ty == IrType::Int64 {
            func.emit(cur_g, IrType::Int64, IrOp::LoadLocal(stop_loc))
        } else {
            let dv = func.emit(cur_g, IrType::Dyn, IrOp::LoadLocal(stop_loc));
            let is_i = func.emit(cur_g, IrType::Bool, IrOp::IsInt(dv));
            let ub = func.new_block();
            func.terminate(
                cur_g,
                Terminator::Branch {
                    cond: is_i,
                    then_bb: ub,
                    else_bb: header_bb,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            cur_g = ub;
            func.emit(cur_g, IrType::Int64, IrOp::UnboxInt(dv))
        };

        let z0 = func.emit(cur_g, IrType::Int64, IrOp::ConstInt(0));
        let ge0 = func.emit(
            cur_g,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, stop_i64_v, z0),
        );
        let chk_hi = func.new_block();
        func.terminate(
            cur_g,
            Terminator::Branch {
                cond: ge0,
                then_bb: chk_hi,
                else_bb: header_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_g = chk_hi;

        let max_v = func.emit(cur_g, IrType::Int64, IrOp::ConstInt(SAFE_COMP_LEN));
        let le_max = func.emit(
            cur_g,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::LtE, stop_i64_v, max_v),
        );
        let alloc_bb = func.new_block();
        func.terminate(
            cur_g,
            Terminator::Branch {
                cond: le_max,
                then_bb: alloc_bb,
                else_bb: header_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        // Pre-allocate homogeneous `ListStorage::{Float64,Int64}` ONCE!
        let alloc_op = if alloc_is_i64 {
            IrOp::BufAllocI64(stop_i64_v)
        } else {
            IrOp::BufAllocF64(stop_i64_v)
        };
        let buf = func.emit(alloc_bb, IrType::Dyn, alloc_op);
        func.emit(alloc_bb, IrType::Dyn, IrOp::StoreLocal(out_loc, buf));

        // Captured (closure cell) variables that the loop only reads are hoisted ONCE into plain
        // locals for the fast clone so `loop_opt` sees loop-invariant `GetItem(LoadLocal(..), i)`
        // operands. (`LoadCell` never raises; the original slow loop keeps per-iteration cell reads.)
        let loop_stores_cell = body_sorted.iter().any(|b| {
            func.blocks[b.index()]
                .insts
                .iter()
                .any(|i| matches!(i.op, IrOp::StoreCell(_, _)))
        });
        let mut cell_hoist: FxHashMap<LocalId, LocalId> = FxHashMap::default();
        if !loop_stores_cell {
            let mut cell_locs: Vec<LocalId> = Vec::new();
            for &b in &body_sorted {
                for inst in &func.blocks[b.index()].insts {
                    if let IrOp::LoadCell(x) = inst.op
                        && let Some(IrOp::LoadLocal(cl)) = def_op.get(&x)
                        && func.locals[cl.index()].is_cell
                        && !cell_locs.contains(cl)
                    {
                        cell_locs.push(*cl);
                    }
                }
            }
            for cl in cell_locs {
                let tmp = func.new_local(
                    format!("__fused_cell_{}", func.locals.len()),
                    IrType::Dyn,
                    None,
                    false,
                    false,
                );
                let cv = func.emit(alloc_bb, IrType::Dyn, IrOp::LoadLocal(cl));
                let lv = func.emit(alloc_bb, IrType::Dyn, IrOp::LoadCell(cv));
                func.emit(alloc_bb, IrType::Dyn, IrOp::StoreLocal(tmp, lv));
                cell_hoist.insert(cl, tmp);
            }
        }

        // Clone `loop_blocks`, rewriting ONLY `ListAppend(out, val)` -> `SetItem(out, BoxInt(cur_loc), val)`!
        let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
        for &orig_b in &body_sorted {
            bb_map.insert(orig_b, func.new_block());
        }
        let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for &orig_b in &body_sorted {
            for inst in &func.blocks[orig_b.index()].insts {
                let nv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                val_map.insert(inst.result, nv);
            }
        }

        let snap: Vec<(BlockId, pyc_ir::BasicBlock)> = body_sorted
            .iter()
            .map(|&b| (b, func.blocks[b.index()].clone()))
            .collect();

        for (orig_b, obb) in snap {
            let nb = bb_map[&orig_b];
            let mut new_insts = Vec::with_capacity(obb.insts.len() + 3);
            for (ii, inst) in obb.insts.iter().enumerate() {
                let new_res = val_map[&inst.result];
                if orig_b == app_bb && ii == app_ii {
                    let mapped_arr = if let IrOp::ListAppend(arr, _) = inst.op {
                        val_map.get(&arr).copied().unwrap_or(arr)
                    } else {
                        app_val
                    };
                    let mapped_val = val_map.get(&app_val).copied().unwrap_or(app_val);
                    let raw_i = ValueId(func.next_value);
                    func.next_value = func.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: raw_i,
                        ty: IrType::Int64,
                        op: IrOp::LoadLocal(cur_loc),
                    });
                    let box_i = ValueId(func.next_value);
                    func.next_value = func.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: box_i,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(raw_i),
                    });
                    new_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::SetItem(mapped_arr, box_i, mapped_val),
                    });
                    continue;
                }
                if let IrOp::LoadCell(x) = inst.op
                    && let Some(IrOp::LoadLocal(cl)) = def_op.get(&x)
                    && let Some(&tmp) = cell_hoist.get(cl)
                {
                    new_insts.push(IrInst {
                        result: new_res,
                        ty: inst.ty,
                        op: IrOp::LoadLocal(tmp),
                    });
                    continue;
                }
                let mut op = inst.op.clone();
                crate::passes::visit_op_uses_mut_pub(&mut op, |u| {
                    if let Some(&mu) = val_map.get(u) {
                        *u = mu;
                    }
                });
                new_insts.push(IrInst {
                    result: new_res,
                    ty: inst.ty,
                    op,
                });
            }
            func.blocks[nb.index()].insts = new_insts;
            func.blocks[nb.index()].terminator = match obb.terminator {
                Terminator::Jump(t, _) => Terminator::jump(bb_map.get(&t).copied().unwrap_or(t)),
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                    ..
                } => Terminator::Branch {
                    cond: val_map.get(&cond).copied().unwrap_or(cond),
                    then_bb: bb_map.get(&then_bb).copied().unwrap_or(then_bb),
                    else_bb: bb_map.get(&else_bb).copied().unwrap_or(else_bb),
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
                Terminator::Return(rv) => {
                    Terminator::Return(val_map.get(&rv).copied().unwrap_or(rv))
                }
                Terminator::Unreachable => Terminator::Unreachable,
            };
        }

        let fast_header = bb_map[&header_bb];
        func.terminate(alloc_bb, Terminator::jump(fast_header));
        func.terminate(pre_bb, Terminator::jump(guard_bb));
        changed = true;
    }

    changed
}

fn collect_simple_loop_blocks(func: &IrFunction, header: BlockId) -> FxHashSet<BlockId> {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for bb in &func.blocks {
        match bb.terminator {
            Terminator::Jump(t, _) if t.index() < n => preds[t.index()].push(bb.id),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb.index() < n {
                    preds[then_bb.index()].push(bb.id);
                }
                if else_bb.index() < n {
                    preds[else_bb.index()].push(bb.id);
                }
            }
            _ => {}
        }
    }
    // Find backedge predecessors of `header` that are reachable from `header` without leaving `bb0`.
    let mut reach = FxHashSet::default();
    let mut st = vec![header];
    reach.insert(header);
    while let Some(u) = st.pop() {
        match func.blocks[u.index()].terminator {
            Terminator::Jump(t, _) if t != BlockId(1) && reach.insert(t) => st.push(t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb != BlockId(1) && reach.insert(then_bb) {
                    st.push(then_bb);
                }
                if else_bb != BlockId(1) && reach.insert(else_bb) {
                    st.push(else_bb);
                }
            }
            _ => {}
        }
    }
    let tails: Vec<BlockId> = preds[header.index()]
        .iter()
        .copied()
        .filter(|p| reach.contains(p))
        .collect();
    if tails.is_empty() {
        return FxHashSet::default();
    }
    let mut body = FxHashSet::default();
    body.insert(header);
    let mut work = Vec::new();
    for t in tails {
        if body.insert(t) {
            work.push(t);
        }
    }
    while let Some(c) = work.pop() {
        for &p in &preds[c.index()] {
            if body.insert(p) {
                work.push(p);
            }
        }
    }
    body
}

// =========================================================================
// 3. Phase 30 Single-Pass Reduction Fusion (`sum`, `dot`, `norm2`, `min`, `max`)
// =========================================================================

fn fuse_reductions(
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

#[derive(Copy, Clone, Debug)]
enum ContainerSrc {
    Local(LocalId),
    Cell(LocalId),
}

struct WhereCompSite {
    pre_bb: BlockId,
    header_bb: BlockId,
    exit_bb: BlockId,
    out_loc: LocalId,
    stop_loc: LocalId,
    cmp_tag: u8,
    a_src: ContainerSrc,
    b_src: Option<ContainerSrc>,
    x_src: Option<ContainerSrc>,
    y_src: Option<ContainerSrc>,
    thresh: f64,
}

fn fuse_where_comprehensions(func: &mut IrFunction) -> bool {
    let mut changed = false;
    for _round in 0..8 {
        if !try_fuse_one_where_comprehension(func) {
            break;
        }
        changed = true;
    }
    changed
}

fn cmp_kind_to_tag(kind: CmpKind) -> Option<u8> {
    match kind {
        CmpKind::Gt => Some(FUSED_CMP_GT),
        CmpKind::Lt => Some(FUSED_CMP_LT),
        CmpKind::GtE => Some(FUSED_CMP_GTE),
        CmpKind::LtE => Some(FUSED_CMP_LTE),
        CmpKind::Eq => Some(FUSED_CMP_EQ),
        CmpKind::NotEq => Some(FUSED_CMP_NEQ),
        _ => None,
    }
}

fn flip_cmp_tag(tag: u8) -> u8 {
    match tag {
        FUSED_CMP_GT => FUSED_CMP_LT,
        FUSED_CMP_LT => FUSED_CMP_GT,
        FUSED_CMP_GTE => FUSED_CMP_LTE,
        FUSED_CMP_LTE => FUSED_CMP_GTE,
        other => other,
    }
}

fn emit_load_container(func: &mut IrFunction, bb: BlockId, src: ContainerSrc) -> ValueId {
    match src {
        ContainerSrc::Local(loc) => func.emit(bb, IrType::Dyn, IrOp::LoadLocal(loc)),
        ContainerSrc::Cell(cl) => {
            let cv = func.emit(bb, IrType::Dyn, IrOp::LoadLocal(cl));
            func.emit(bb, IrType::Dyn, IrOp::LoadCell(cv))
        }
    }
}

fn try_fuse_one_where_comprehension(func: &mut IrFunction) -> bool {
    let mut def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut const_f64: FxHashMap<ValueId, f64> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_op.insert(inst.result, inst.op.clone());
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
    }
    for _ in 0..2 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrOp::BoxFloat(s) | IrOp::BoxInt(s) | IrOp::Copy(s) = inst.op
                    && let Some(&f) = const_f64.get(&s)
                {
                    const_f64.insert(inst.result, f);
                }
            }
        }
    }

    let mut target: Option<WhereCompSite> = None;

    for bb in &func.blocks {
        let Terminator::Jump(header_bb, _) = bb.terminator else {
            continue;
        };
        if header_bb == bb.id {
            continue;
        }
        let mut empty_list_loc: Option<LocalId> = None;
        let mut range_i_loc: Option<LocalId> = None;
        let mut range_stop_loc: Option<LocalId> = None;
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                if let Some(IrOp::MakeList(items)) = def_op.get(&val)
                    && items.is_empty()
                {
                    empty_list_loc = Some(loc);
                }
                let lname = &func.locals[loc.index()].name;
                if lname.starts_with("__range_i_") {
                    let is_zero = match def_op.get(&val) {
                        Some(IrOp::ConstInt(0)) => true,
                        Some(IrOp::BoxInt(inner)) => {
                            matches!(def_op.get(inner), Some(IrOp::ConstInt(0)))
                        }
                        _ => false,
                    };
                    if is_zero {
                        range_i_loc = Some(loc);
                    }
                } else if lname.starts_with("__range_stop_") {
                    range_stop_loc = Some(loc);
                }
            }
        }
        let (Some(out_loc), Some(cur_loc), Some(stop_loc)) =
            (empty_list_loc, range_i_loc, range_stop_loc)
        else {
            continue;
        };
        if func.locals[out_loc.index()].is_cell {
            continue;
        }

        let loop_blocks = collect_simple_loop_blocks(func, header_bb);
        if loop_blocks.is_empty() || loop_blocks.contains(&bb.id) {
            continue;
        }
        // Identify exit block from `header_bb` (`IntCmp(Lt)` / `DynCmp(Lt)` branch leaving loop,
        // allowing one `CheckExc` hop `header_bb -> cmp_truthy_bb -> (body_bb, exit_bb)`).
        let hbb = &func.blocks[header_bb.index()];
        let has_lt = hbb.insts.iter().any(|i| {
            matches!(
                i.op,
                IrOp::IntCmp(CmpKind::Lt, _, _) | IrOp::DynCmp(CmpKind::Lt, _, _)
            )
        });
        if !has_lt {
            continue;
        }
        let check_term_exit = |b: BlockId| -> Option<BlockId> {
            let Terminator::Branch {
                then_bb,
                else_bb,
                else_args,
                ..
            } = &func.blocks[b.index()].terminator
            else {
                return None;
            };
            if loop_blocks.contains(then_bb)
                && !loop_blocks.contains(else_bb)
                && *else_bb != BlockId(1)
                && else_args.is_empty()
            {
                Some(*else_bb)
            } else {
                None
            }
        };
        let exit_bb = if let Some(ex) = check_term_exit(header_bb) {
            ex
        } else if let Terminator::Branch {
            then_bb, else_bb, ..
        } = hbb.terminator
            && then_bb == BlockId(1)
            && loop_blocks.contains(&else_bb)
            && let Some(ex) = check_term_exit(else_bb)
        {
            ex
        } else {
            continue;
        };

        // Scan loop body for side effects, stored locals, single ListAppend, and loop index var `i_loc`.
        let mut stored_in_loop: FxHashSet<LocalId> = FxHashSet::default();
        let mut stores_cell = false;
        let mut append_val: Option<ValueId> = None;
        let mut valid = true;
        let mut i_loc_cand: Option<LocalId> = None;

        for &lb in &loop_blocks {
            for inst in &func.blocks[lb.index()].insts {
                match &inst.op {
                    IrOp::StoreLocal(loc, val) => {
                        stored_in_loop.insert(*loc);
                        if *loc == out_loc {
                            valid = false;
                            break;
                        }
                        if *loc != cur_loc && *loc != stop_loc {
                            let is_from_cur = match def_op.get(val) {
                                Some(IrOp::LoadLocal(l)) if *l == cur_loc => true,
                                Some(IrOp::BoxInt(inner)) => {
                                    matches!(def_op.get(inner), Some(IrOp::LoadLocal(l)) if *l == cur_loc)
                                }
                                _ => false,
                            };
                            if is_from_cur {
                                i_loc_cand = Some(*loc);
                            }
                        }
                    }
                    IrOp::StoreCell(_, _) => {
                        stores_cell = true;
                    }
                    IrOp::ListAppend(arr, val) => {
                        if matches!(def_op.get(arr), Some(IrOp::LoadLocal(l)) if *l == out_loc)
                            && append_val.is_none()
                        {
                            append_val = Some(*val);
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    IrOp::CallDirect { .. }
                    | IrOp::CallDyn { .. }
                    | IrOp::CallDynEx { .. }
                    | IrOp::CallMethod { .. }
                    | IrOp::SetItem(_, _, _)
                    | IrOp::DelItem(_, _)
                    | IrOp::StoreGlobal(_, _)
                    | IrOp::PinBuffer { .. }
                    | IrOp::BufAllocF64(_)
                    | IrOp::BufAllocI64(_)
                    | IrOp::FusedBufWhere { .. } => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !valid {
                break;
            }
        }
        let Some(app_v) = append_val else {
            continue;
        };
        if !valid {
            continue;
        }

        // Verify loop index variables (`cur_loc`, `i_loc_cand`) are NOT read outside `loop_blocks`.
        let mut index_leaks = false;
        for obb in &func.blocks {
            if loop_blocks.contains(&obb.id) || obb.id == bb.id {
                continue;
            }
            for inst in &obb.insts {
                if let IrOp::LoadLocal(l) = inst.op
                    && (l == cur_loc || Some(l) == i_loc_cand)
                {
                    index_leaks = true;
                    break;
                }
            }
            if index_leaks {
                break;
            }
        }
        if index_leaks {
            continue;
        }

        let is_loop_idx = |v: ValueId| -> bool {
            let inner = match def_op.get(&v) {
                Some(IrOp::BoxInt(x) | IrOp::Copy(x)) => *x,
                _ => v,
            };
            matches!(def_op.get(&inner), Some(IrOp::LoadLocal(l)) if *l == cur_loc || Some(*l) == i_loc_cand)
        };

        let resolve_container = |v: ValueId| -> Option<ContainerSrc> {
            let v = match def_op.get(&v) {
                Some(IrOp::Copy(s)) => *s,
                _ => v,
            };
            match def_op.get(&v) {
                Some(IrOp::LoadLocal(loc))
                    if !stored_in_loop.contains(loc) && !func.locals[loc.index()].is_cell =>
                {
                    Some(ContainerSrc::Local(*loc))
                }
                Some(IrOp::LoadCell(cv)) if !stores_cell => {
                    if let Some(IrOp::LoadLocal(cl)) = def_op.get(cv)
                        && func.locals[cl.index()].is_cell
                        && !stored_in_loop.contains(cl)
                    {
                        Some(ContainerSrc::Cell(*cl))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        let resolve_indexed = |v: ValueId| -> Option<ContainerSrc> {
            let v = match def_op.get(&v) {
                Some(IrOp::Copy(s) | IrOp::UnboxFloat(s) | IrOp::UnboxInt(s)) => *s,
                _ => v,
            };
            let Some(&IrOp::GetItem(cont, idx)) = def_op.get(&v) else {
                return None;
            };
            if !is_loop_idx(idx) {
                return None;
            }
            resolve_container(cont)
        };

        let match_cmp_val = |v: ValueId| -> Option<(u8, ContainerSrc, Option<ContainerSrc>, f64)> {
            let inner = match def_op.get(&v) {
                Some(IrOp::BoxBool(x) | IrOp::Copy(x)) => *x,
                _ => v,
            };
            let (kind, lhs, rhs) = match def_op.get(&inner) {
                Some(
                    &(IrOp::DynCmp(k, a, b) | IrOp::FloatCmp(k, a, b) | IrOp::IntCmp(k, a, b)),
                ) => (k, a, b),
                _ => return None,
            };
            let base_tag = cmp_kind_to_tag(kind)?;
            if let Some(a_src) = resolve_indexed(lhs) {
                if let Some(b_src) = resolve_indexed(rhs) {
                    return Some((base_tag | FUSED_WHERE_BUF_RHS, a_src, Some(b_src), 0.0));
                }
                if let Some(&th) = const_f64.get(&rhs) {
                    return Some((base_tag, a_src, None, th));
                }
            } else if let Some(&th) = const_f64.get(&lhs)
                && let Some(a_src) = resolve_indexed(rhs)
            {
                return Some((flip_cmp_tag(base_tag), a_src, None, th));
            }
            None
        };

        // Case 1: Boolean mask comprehension `[a[i] <cmp> (b[i]|thresh) for i in range(n)]`!
        if let Some((tag, a_src, b_src, thresh)) = match_cmp_val(app_v) {
            target = Some(WhereCompSite {
                pre_bb: bb.id,
                header_bb,
                exit_bb,
                out_loc,
                stop_loc,
                cmp_tag: tag | FUSED_WHERE_MASK_ONLY,
                a_src,
                b_src,
                x_src: None,
                y_src: None,
                thresh,
            });
            break;
        }

        // Case 2: Ternary `where` comprehension `[x[i] if a[i] <cmp> (b[i]|thresh) else y[i] for i in range(n)]`!
        if let Some(&IrOp::LoadLocal(ifexp_loc)) = def_op.get(&app_v)
            && func.locals[ifexp_loc.index()].name.starts_with("__ifexp")
        {
            // Find the branch inside `loop_blocks` driven by `DynTruthy(cmp_val)` or `cmp_val`.
            let mut matched_ifexp = None;
            for &lb in &loop_blocks {
                if lb == header_bb {
                    continue;
                }
                if let Terminator::Branch {
                    cond,
                    then_bb: tb,
                    else_bb: eb,
                    ..
                } = func.blocks[lb.index()].terminator
                {
                    let cmp_v = match def_op.get(&cond) {
                        Some(&IrOp::DynTruthy(t)) => t,
                        _ => cond,
                    };
                    let Some((tag, a_src, b_src, thresh)) = match_cmp_val(cmp_v) else {
                        continue;
                    };
                    // Extract the value stored into `ifexp_loc` along `tb` and `eb` (allowing
                    // one `CheckExc` block split between `GetItem` and `StoreLocal(ifexp_loc)`).
                    let find_stored_getitem = |start: BlockId| -> Option<ContainerSrc> {
                        let mut cur = start;
                        for _ in 0..3 {
                            let cbb = &func.blocks[cur.index()];
                            for inst in &cbb.insts {
                                if let IrOp::StoreLocal(loc, sv) = inst.op
                                    && loc == ifexp_loc
                                {
                                    return resolve_indexed(sv);
                                }
                            }
                            match cbb.terminator {
                                Terminator::Branch {
                                    then_bb: utb,
                                    else_bb: neb,
                                    ..
                                } if utb == BlockId(1) && loop_blocks.contains(&neb) => {
                                    cur = neb;
                                }
                                Terminator::Jump(nt, _) if loop_blocks.contains(&nt) => {
                                    cur = nt;
                                }
                                _ => break,
                            }
                        }
                        None
                    };
                    if let (Some(x_src), Some(y_src)) =
                        (find_stored_getitem(tb), find_stored_getitem(eb))
                    {
                        matched_ifexp = Some((tag, a_src, b_src, x_src, y_src, thresh));
                        break;
                    }
                }
            }
            if let Some((tag, a_src, b_src, x_src, y_src, thresh)) = matched_ifexp {
                target = Some(WhereCompSite {
                    pre_bb: bb.id,
                    header_bb,
                    exit_bb,
                    out_loc,
                    stop_loc,
                    cmp_tag: tag,
                    a_src,
                    b_src,
                    x_src: Some(x_src),
                    y_src: Some(y_src),
                    thresh,
                });
                break;
            }
        }
    }

    let Some(site) = target else {
        return false;
    };

    // Materialize preheader guard -> `FusedBufWhere` -> `IsStopIter` -> `exit_bb` (fast) vs `header_bb` (slow)!
    let guard_bb = func.new_block();
    let mut cur_g = guard_bb;
    let stop_i64_v = if func.locals[site.stop_loc.index()].ty == IrType::Int64 {
        func.emit(cur_g, IrType::Int64, IrOp::LoadLocal(site.stop_loc))
    } else {
        let dv = func.emit(cur_g, IrType::Dyn, IrOp::LoadLocal(site.stop_loc));
        let is_i = func.emit(cur_g, IrType::Bool, IrOp::IsInt(dv));
        let ub = func.new_block();
        func.terminate(cur_g, Terminator::branch(is_i, ub, site.header_bb));
        cur_g = ub;
        func.emit(cur_g, IrType::Int64, IrOp::UnboxInt(dv))
    };

    let z0 = func.emit(cur_g, IrType::Int64, IrOp::ConstInt(0));
    let ge0 = func.emit(
        cur_g,
        IrType::Bool,
        IrOp::IntCmp(CmpKind::GtE, stop_i64_v, z0),
    );
    let chk_hi = func.new_block();
    func.terminate(cur_g, Terminator::branch(ge0, chk_hi, site.header_bb));
    cur_g = chk_hi;

    let max_v = func.emit(cur_g, IrType::Int64, IrOp::ConstInt(SAFE_COMP_LEN));
    let le_max = func.emit(
        cur_g,
        IrType::Bool,
        IrOp::IntCmp(CmpKind::LtE, stop_i64_v, max_v),
    );
    let eval_bb = func.new_block();
    func.terminate(cur_g, Terminator::branch(le_max, eval_bb, site.header_bb));

    let dummy_none = func.emit(eval_bb, IrType::Dyn, IrOp::ConstNone);
    let a_v = emit_load_container(func, eval_bb, site.a_src);
    let b_v = match site.b_src {
        Some(bs) => emit_load_container(func, eval_bb, bs),
        None => dummy_none,
    };
    let x_v = match site.x_src {
        Some(xs) => emit_load_container(func, eval_bb, xs),
        None => dummy_none,
    };
    let y_v = match site.y_src {
        Some(ys) => emit_load_container(func, eval_bb, ys),
        None => dummy_none,
    };
    let res_v = func.emit(
        eval_bb,
        IrType::Dyn,
        IrOp::FusedBufWhere {
            cmp_tag: site.cmp_tag,
            a: a_v,
            b: b_v,
            x: x_v,
            y: y_v,
            thresh: site.thresh,
            limit: stop_i64_v,
        },
    );
    let is_fb = func.emit(eval_bb, IrType::Bool, IrOp::IsStopIter(res_v));
    let fast_store_bb = func.new_block();
    func.terminate(
        eval_bb,
        Terminator::branch(is_fb, site.header_bb, fast_store_bb),
    );

    func.emit(
        fast_store_bb,
        IrType::Dyn,
        IrOp::StoreLocal(site.out_loc, res_v),
    );
    func.terminate(fast_store_bb, Terminator::jump(site.exit_bb));
    func.terminate(site.pre_bb, Terminator::jump(guard_bb));

    true
}
