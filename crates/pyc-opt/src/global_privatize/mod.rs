//! Module-level global variable privatization for pure primitive loops (`<module>`).
//!
//! In Python scripts, top-level code executes inside `<module>` where every variable (`x`, `i`,
//! ...) is a module global (`LoadGlobal` / `StoreGlobal`). Inside tight numerical loops that do
//! not invoke arbitrary Python code, repeatedly hitting the global dictionary prevents scalar
//! unboxing, checked-`i64` interval proofs, and SSA `mem2reg` promotion.
//!
//! This pass soundly privatizes globals inside single-entry natural loops of `<module>` when:
//! 1. The module does not use tracing or frame introspection (`sys.settrace` / `sys._getframe`).
//! 2. Every instruction inside the loop is free of arbitrary calls, imports, attribute/item
//!    hooks, global deletions, class/function definitions, or generator suspensions.
//! 3. Every live-in global accessed by the loop has a dominating pre-loop `StoreGlobal` with no
//!    intervening clobber on any path to the loop header.
//! 4. Every operand of any dynamic arithmetic/comparison/truthiness op inside the loop is
//!    provably a primitive (`int`/`float`/`bool`/`None`), preventing user dunders (`__add__`,
//!    `__bool__`, etc.) from observing or mutating module globals during loop execution.
//!
//! Privatized globals are initialized in a dedicated loop preheader, rewritten to synthetic
//! `LocalId`s inside the loop, and flushed back via `StoreGlobal` on EVERY exit edge (both normal
//! exits and exception unwind edges). Write-before-read loop locals (such as `for i in range(...)`)
//! are guarded by a 1-bit `Bool` written flag so 0-trip loops never clobber or fabricate globals.

pub mod analysis;
mod bounded_acc;
pub mod forward;

pub use analysis::{ConstGlobalVal, ModuleEnvAnalysis, analyze_module_env};
pub(crate) use bounded_acc::prove_bounded_additive_accumulators;
pub use forward::{
    compute_reachable_functions, eliminate_dead_main_stores, fold_proven_zero_epochs,
    forward_module_globals, propagate_const_globals_into_fns,
};

use std::collections::BTreeSet;

use pyc_ir::{
    BasicBlock, BlockId, IrFunction, IrInst, IrModule, IrOp, IrType, LocalDecl, LocalId,
    Terminator, ValueId,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::mem2reg::DomTree;

/// Privatizes module-level globals inside eligible primitive loops of `module.entry`.
/// Returns `true` if any loop was rewritten.
pub fn privatize_module_globals(module: &mut IrModule) -> bool {
    if module.uses_tracing || module.trace_enabled || module.uses_frame_introspection {
        return false;
    }
    let entry_idx = module.entry.index();
    let Some(func) = module.functions.get_mut(entry_idx) else {
        return false;
    };
    if func.blocks.is_empty() || func.frame_layout.is_some() {
        return false;
    }

    let mut any_changed = false;
    // Process up to 32 eligible loops in `<module>`, recomputing the dominator tree after each
    // rewrite so nested loops see exact updated CFG and preheader/exit blocks.
    for _round in 0..32 {
        if !try_privatize_one_loop(func) {
            break;
        }
        any_changed = true;
    }
    any_changed
}

#[derive(Clone)]
struct GlobalPlan {
    name: String,
    /// Dominating pre-loop value for live-in globals; `None` for loop-local write-before-read globals.
    init_val: Option<ValueId>,
    written_in_loop: bool,
}

fn try_privatize_one_loop(func: &mut IrFunction) -> bool {
    let dom = DomTree::build(func);
    let loops = find_natural_loops(func, &dom);
    if loops.is_empty() {
        return false;
    }

    for (header, loop_bbs) in loops {
        if let Some((preheader_preds, plans)) =
            analyze_loop_for_privatization(func, &dom, header, &loop_bbs)
        {
            apply_loop_privatization(func, header, &loop_bbs, &preheader_preds, &plans);
            return true;
        }
    }
    false
}

/// Discovers single-entry natural loops ordered innermost-first (smallest block set first).
pub(super) fn find_natural_loops(
    func: &IrFunction,
    dom: &DomTree,
) -> Vec<(BlockId, FxHashSet<BlockId>)> {
    let mut by_header: FxHashMap<BlockId, FxHashSet<BlockId>> = FxHashMap::default();
    for &bid in &dom.rpo {
        let bb = &func.blocks[bid.index()];
        bb.terminator.for_each_succ(|succ| {
            if dom.dominates(succ, bid) {
                let entry = by_header.entry(succ).or_default();
                entry.insert(succ);
                let mut work = Vec::new();
                if entry.insert(bid) {
                    work.push(bid);
                }
                while let Some(cur) = work.pop() {
                    if let Some(ps) = dom.preds.get(cur.index()) {
                        for &p in ps {
                            if entry.insert(p) {
                                work.push(p);
                            }
                        }
                    }
                }
            }
        });
    }

    let mut result: Vec<(BlockId, FxHashSet<BlockId>)> = by_header.into_iter().collect();
    result.sort_by(|(ha, sa), (hb, sb)| sa.len().cmp(&sb.len()).then_with(|| ha.0.cmp(&hb.0)));
    result
}

/// Checks whether an instruction inside a loop body cannot invoke arbitrary Python code or
/// indirectly read/write module globals (assuming dynamic scalar ops only receive primitives).
fn is_loop_safe_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::Copy(_)
            | IrOp::SetLine(_)
            | IrOp::LoadLocal(_)
            | IrOp::StoreLocal(_, _)
            | IrOp::LoadGlobal(_)
            | IrOp::StoreGlobal(_, _)
            | IrOp::BoxInt(_)
            | IrOp::UnboxInt(_)
            | IrOp::BoxFloat(_)
            | IrOp::UnboxFloat(_)
            | IrOp::BoxBool(_)
            | IrOp::UnboxBool(_)
            | IrOp::IntToFloat(_)
            | IrOp::FloatToInt(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::IntFloorDiv(_, _)
            | IrOp::IntMod(_, _)
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntShl(_, _)
            | IrOp::IntShr(_, _)
            | IrOp::IntNeg(_)
            | IrOp::IntInvert(_)
            | IrOp::IntCmp(_, _, _)
            | IrOp::FloatAdd(_, _)
            | IrOp::FloatSub(_, _)
            | IrOp::FloatMul(_, _)
            | IrOp::FloatDiv(_, _)
            | IrOp::FloatNeg(_)
            | IrOp::FloatSqrt(_)
            | IrOp::FloatUnaryMath(_, _)
            | IrOp::FloatBinaryMath(_, _, _)
            | IrOp::FloatFma(_, _, _)
            | IrOp::FloatCmp(_, _, _)
            | IrOp::BoolNot(_)
            | IrOp::CheckedIntAdd(_, _)
            | IrOp::CheckedIntSub(_, _)
            | IrOp::CheckedIntMul(_, _)
            | IrOp::IsInt(_)
            | IrOp::IsFloat(_)
            | IrOp::IsBool(_)
            | IrOp::ValEqBits(_, _)
            | IrOp::DynBinOp(_, _, _)
            | IrOp::DynInplaceBinOp(_, _, _)
            | IrOp::DynUnaryOp(_, _)
            | IrOp::DynCmp(_, _, _)
            | IrOp::DynTruthy(_)
            | IrOp::CheckExc
    )
}

/// Checks whether an instruction on a path between a dominating `StoreGlobal(target, v)` and the
/// loop header can possibly mutate or delete module global `target`.
fn op_may_clobber_global(op: &IrOp, target: &str) -> bool {
    match op {
        IrOp::StoreGlobal(name, _) | IrOp::DelGlobal(name) => name == target,
        IrOp::ConstInt(_)
        | IrOp::ConstFloat(_)
        | IrOp::ConstBool(_)
        | IrOp::ConstNone
        | IrOp::ConstBigInt(_)
        | IrOp::ConstStr(_)
        | IrOp::ConstBytes(_)
        | IrOp::ConstComplex(_)
        | IrOp::Copy(_)
        | IrOp::SetLine(_)
        | IrOp::LoadLocal(_)
        | IrOp::StoreLocal(_, _)
        | IrOp::LoadGlobal(_)
        | IrOp::BoxInt(_)
        | IrOp::UnboxInt(_)
        | IrOp::BoxFloat(_)
        | IrOp::UnboxFloat(_)
        | IrOp::BoxBool(_)
        | IrOp::UnboxBool(_)
        | IrOp::IntToFloat(_)
        | IrOp::FloatToInt(_)
        | IrOp::IntAdd(_, _)
        | IrOp::IntSub(_, _)
        | IrOp::IntMul(_, _)
        | IrOp::IntFloorDiv(_, _)
        | IrOp::IntMod(_, _)
        | IrOp::IntBitAnd(_, _)
        | IrOp::IntBitOr(_, _)
        | IrOp::IntBitXor(_, _)
        | IrOp::IntShl(_, _)
        | IrOp::IntShr(_, _)
        | IrOp::IntNeg(_)
        | IrOp::IntInvert(_)
        | IrOp::IntCmp(_, _, _)
        | IrOp::FloatAdd(_, _)
        | IrOp::FloatSub(_, _)
        | IrOp::FloatMul(_, _)
        | IrOp::FloatDiv(_, _)
        | IrOp::FloatNeg(_)
        | IrOp::FloatSqrt(_)
        | IrOp::FloatUnaryMath(_, _)
        | IrOp::FloatBinaryMath(_, _, _)
        | IrOp::FloatFma(_, _, _)
        | IrOp::FloatCmp(_, _, _)
        | IrOp::BoolNot(_)
        | IrOp::CheckedIntAdd(_, _)
        | IrOp::CheckedIntSub(_, _)
        | IrOp::CheckedIntMul(_, _)
        | IrOp::IsInt(_)
        | IrOp::IsFloat(_)
        | IrOp::IsBool(_)
        | IrOp::ValEqBits(_, _)
        | IrOp::MakeFunc { .. }
        | IrOp::MakeList(_)
        | IrOp::MakeTuple(_)
        | IrOp::MakeDict(_)
        | IrOp::MakeSlice(_, _, _)
        | IrOp::CheckExc
        | IrOp::ClearExc => false,
        _ => true,
    }
}

fn analyze_loop_for_privatization(
    func: &IrFunction,
    dom: &DomTree,
    header: BlockId,
    loop_bbs: &FxHashSet<BlockId>,
) -> Option<(Vec<BlockId>, Vec<GlobalPlan>)> {
    // 1. Require single-entry natural loop with at least one outside predecessor to `header`.
    let mut preheader_preds = Vec::new();
    for &bid in loop_bbs {
        if let Some(ps) = dom.preds.get(bid.index()) {
            for &p in ps {
                if !loop_bbs.contains(&p) {
                    if bid != header {
                        return None;
                    }
                    if !preheader_preds.contains(&p) {
                        preheader_preds.push(p);
                    }
                }
            }
        }
    }
    if preheader_preds.is_empty() {
        return None;
    }

    // 2. Verify loop body contains only safe ops and collect accessed global names.
    let mut globals: BTreeSet<String> = BTreeSet::new();
    let mut written_globals: FxHashSet<String> = FxHashSet::default();
    let mut loads_by_name: FxHashMap<String, Vec<(BlockId, usize)>> = FxHashMap::default();
    let mut stores_by_name: FxHashMap<String, Vec<(BlockId, usize, ValueId)>> =
        FxHashMap::default();

    for &bid in loop_bbs {
        let bb = &func.blocks[bid.index()];
        for (idx, inst) in bb.insts.iter().enumerate() {
            if !is_loop_safe_op(&inst.op) {
                return None;
            }
            match &inst.op {
                IrOp::LoadGlobal(name) => {
                    globals.insert(name.clone());
                    loads_by_name
                        .entry(name.clone())
                        .or_default()
                        .push((bid, idx));
                }
                IrOp::StoreGlobal(name, val) => {
                    globals.insert(name.clone());
                    written_globals.insert(name.clone());
                    stores_by_name
                        .entry(name.clone())
                        .or_default()
                        .push((bid, idx, *val));
                }
                _ => {}
            }
        }
    }
    if globals.is_empty() {
        return None;
    }

    // 3. Classify every accessed global as either loop-local write-before-read or live-in with
    //    a clean dominating pre-loop `StoreGlobal`.
    let mut plans = Vec::with_capacity(globals.len());
    for name in &globals {
        let loads = loads_by_name.get(name);
        let stores = stores_by_name.get(name);
        let is_write_before_read = is_loop_write_before_read(dom, header, loads, stores);
        let init_val = if is_write_before_read {
            None
        } else {
            let v = find_clean_dominating_global_store(func, dom, header, &preheader_preds, name)?;
            Some(v)
        };
        plans.push(GlobalPlan {
            name: name.clone(),
            init_val,
            written_in_loop: written_globals.contains(name),
        });
    }

    // 4. Prove every operand of any `DynBinOp` / `DynInplaceBinOp` / `DynUnaryOp` / `DynCmp` /
    //    `DynTruthy` inside `loop_bbs` is a primitive (`int`/`float`/`bool`/`None`), so no user
    //    dunder can ever inspect or mutate module globals during loop execution.
    if !all_loop_dyn_ops_primitive(func, loop_bbs, &plans, &stores_by_name) {
        return None;
    }

    Some((preheader_preds, plans))
}

/// Returns `true` iff every `LoadGlobal(name)` inside the loop is strictly preceded in the SAME
/// iteration by a `StoreGlobal(name, _)` (and `name` is never loaded in `header` before being
/// stored).
fn is_loop_write_before_read(
    dom: &DomTree,
    header: BlockId,
    loads: Option<&Vec<(BlockId, usize)>>,
    stores: Option<&Vec<(BlockId, usize, ValueId)>>,
) -> bool {
    let Some(stores) = stores else {
        return false;
    };
    if stores.is_empty() {
        return false;
    }
    let Some(loads) = loads else {
        // Written inside the loop, never read inside the loop.
        return true;
    };
    if loads.is_empty() {
        return true;
    }

    // Find any store `(sb, sidx)` in a non-header loop block with no earlier load in `sb` that
    // dominates every load in the loop.
    for &(sb, sidx, _) in stores {
        if sb == header {
            continue;
        }
        let load_before_store_in_sb = loads.iter().any(|&(lb, lidx)| lb == sb && lidx < sidx);
        if load_before_store_in_sb {
            continue;
        }
        let dominates_all_loads = loads.iter().all(|&(lb, lidx)| {
            if lb == sb {
                lidx > sidx
            } else {
                dom.dominates(sb, lb)
            }
        });
        if dominates_all_loads {
            return true;
        }
    }
    false
}

/// Finds a dominating `StoreGlobal(name, val)` before `header` with zero possible clobbers of
/// `name` on any path from that store to `header`.
fn find_clean_dominating_global_store(
    func: &IrFunction,
    dom: &DomTree,
    header: BlockId,
    preheader_preds: &[BlockId],
    name: &str,
) -> Option<ValueId> {
    // Walk strict immediate dominators upward from `header` to find the nearest `StoreGlobal(name, v)`.
    let mut cur = dom.idom.get(header.index()).copied().flatten();
    let mut found: Option<(BlockId, usize, ValueId)> = None;
    while let Some(b) = cur {
        let bb = &func.blocks[b.index()];
        for (idx, inst) in bb.insts.iter().enumerate().rev() {
            if let IrOp::StoreGlobal(n, v) = &inst.op
                && n == name
            {
                found = Some((b, idx, *v));
                break;
            }
        }
        if found.is_some() {
            break;
        }
        if b == BlockId(0) {
            break;
        }
        cur = dom.idom.get(b.index()).copied().flatten();
    }
    let (store_bb, store_idx, init_val) = found?;

    // Check tail of `store_bb` strictly after `store_idx`.
    for inst in &func.blocks[store_bb.index()].insts[(store_idx + 1)..] {
        if op_may_clobber_global(&inst.op, name) {
            return None;
        }
    }

    // Reverse BFS from `preheader_preds` stopping at `store_bb` to verify every intermediate block
    // on every path from `store_bb` to `header` is dominated by `store_bb` and cannot clobber `name`.
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut work: Vec<BlockId> = Vec::new();
    for &p in preheader_preds {
        if p != store_bb && visited.insert(p) {
            work.push(p);
        }
    }
    while let Some(b) = work.pop() {
        if !dom.dominates(store_bb, b) {
            return None;
        }
        for inst in &func.blocks[b.index()].insts {
            if op_may_clobber_global(&inst.op, name) {
                return None;
            }
        }
        if let Some(ps) = dom.preds.get(b.index()) {
            for &p in ps {
                if p != store_bb && visited.insert(p) {
                    work.push(p);
                }
            }
        }
    }

    Some(init_val)
}

/// Proves that every operand of every dynamic arithmetic/comparison/truthiness op inside
/// `loop_bbs` is a built-in primitive (`int`/`float`/`bool`/`None`).
///
/// Uses greatest-fixed-point taint propagation (monotone decreasing over the boolean lattice):
/// every non-primitive producer (`CallDyn`, `GetAttr`, `MakeList`, `ConstStr`, non-privatized
/// `LoadGlobal`, `Dyn` params/cells, etc.) starts tainted (`non_prim = true`), and taint flows
/// forward through `Copy`, `StoreLocal` -> `LoadLocal`, `StoreGlobal` -> `LoadGlobal`, block
/// params, and dynamic ops until convergence. Thus cyclic primitive recurrences (`i = i + 1`,
/// `x = x + 5 + i`) remain provably primitive while any user object (`Evil.__add__`) immediately
/// taints and rejects the loop.
fn all_loop_dyn_ops_primitive(
    func: &IrFunction,
    loop_bbs: &FxHashSet<BlockId>,
    plans: &[GlobalPlan],
    stores_by_name: &FxHashMap<String, Vec<(BlockId, usize, ValueId)>>,
) -> bool {
    let mut non_prim_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut non_prim_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut non_prim_globals: FxHashSet<&str> = FxHashSet::default();
    let mut local_stores: FxHashMap<LocalId, Vec<ValueId>> = FxHashMap::default();

    for decl in &func.locals {
        if decl.ty == IrType::Dyn && (decl.is_param || decl.is_cell) {
            non_prim_locals.insert(decl.id);
        }
    }

    // Seed definite non-primitive producers across the function.
    for bb in &func.blocks {
        let in_loop = loop_bbs.contains(&bb.id);
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, v) = inst.op {
                local_stores.entry(loc).or_default().push(v);
            }
            let always_prim = matches!(
                inst.op,
                IrOp::ConstInt(_)
                    | IrOp::ConstFloat(_)
                    | IrOp::ConstBool(_)
                    | IrOp::ConstNone
                    | IrOp::ConstBigInt(_)
                    | IrOp::BoxInt(_)
                    | IrOp::UnboxInt(_)
                    | IrOp::BoxFloat(_)
                    | IrOp::UnboxFloat(_)
                    | IrOp::BoxBool(_)
                    | IrOp::UnboxBool(_)
                    | IrOp::IntToFloat(_)
                    | IrOp::FloatToInt(_)
                    | IrOp::IntAdd(_, _)
                    | IrOp::IntSub(_, _)
                    | IrOp::IntMul(_, _)
                    | IrOp::IntFloorDiv(_, _)
                    | IrOp::IntMod(_, _)
                    | IrOp::IntBitAnd(_, _)
                    | IrOp::IntBitOr(_, _)
                    | IrOp::IntBitXor(_, _)
                    | IrOp::IntShl(_, _)
                    | IrOp::IntShr(_, _)
                    | IrOp::IntNeg(_)
                    | IrOp::IntInvert(_)
                    | IrOp::IntCmp(_, _, _)
                    | IrOp::FloatAdd(_, _)
                    | IrOp::FloatSub(_, _)
                    | IrOp::FloatMul(_, _)
                    | IrOp::FloatDiv(_, _)
                    | IrOp::FloatNeg(_)
                    | IrOp::FloatSqrt(_)
                    | IrOp::FloatUnaryMath(_, _)
                    | IrOp::FloatBinaryMath(_, _, _)
                    | IrOp::FloatFma(_, _, _)
                    | IrOp::FloatCmp(_, _, _)
                    | IrOp::BoolNot(_)
                    | IrOp::CheckedIntAdd(_, _)
                    | IrOp::CheckedIntSub(_, _)
                    | IrOp::CheckedIntMul(_, _)
                    | IrOp::IsInt(_)
                    | IrOp::IsFloat(_)
                    | IrOp::IsBool(_)
                    | IrOp::ValEqBits(_, _)
                    | IrOp::SeqLen(_)
                    | IrOp::FastLen(_)
                    | IrOp::FastOrd(_)
                    | IrOp::SetLine(_)
                    | IrOp::StoreLocal(_, _)
                    | IrOp::StoreGlobal(_, _)
                    | IrOp::CheckExc
            );
            let propagated = matches!(
                inst.op,
                IrOp::Copy(_)
                    | IrOp::LoadLocal(_)
                    | IrOp::DynBinOp(_, _, _)
                    | IrOp::DynInplaceBinOp(_, _, _)
                    | IrOp::DynUnaryOp(_, _)
                    | IrOp::DynCmp(_, _, _)
                    | IrOp::DynTruthy(_)
            ) || (in_loop
                && matches!(&inst.op, IrOp::LoadGlobal(n) if plans.iter().any(|p| p.name == *n)));

            if !always_prim && !propagated {
                non_prim_vals.insert(inst.result);
            }
        }
    }

    // Monotonically propagate non-primitive taint until fixed point.
    loop {
        let mut changed = false;

        for (&loc, vals) in &local_stores {
            if !non_prim_locals.contains(&loc)
                && vals.iter().any(|v| non_prim_vals.contains(v))
                && non_prim_locals.insert(loc)
            {
                changed = true;
            }
        }

        for plan in plans {
            if non_prim_globals.contains(plan.name.as_str()) {
                continue;
            }
            let init_bad = plan.init_val.is_some_and(|v| non_prim_vals.contains(&v));
            let store_bad = stores_by_name
                .get(&plan.name)
                .is_some_and(|svs| svs.iter().any(|&(_, _, v)| non_prim_vals.contains(&v)));
            if (init_bad || store_bad) && non_prim_globals.insert(plan.name.as_str()) {
                changed = true;
            }
        }

        for bb in &func.blocks {
            let in_loop = loop_bbs.contains(&bb.id);
            for inst in &bb.insts {
                if non_prim_vals.contains(&inst.result) {
                    continue;
                }
                let tainted = match &inst.op {
                    IrOp::Copy(s) => non_prim_vals.contains(s),
                    IrOp::LoadLocal(loc) => non_prim_locals.contains(loc),
                    IrOp::LoadGlobal(name) if in_loop => non_prim_globals.contains(name.as_str()),
                    IrOp::DynBinOp(_, a, b)
                    | IrOp::DynInplaceBinOp(_, a, b)
                    | IrOp::DynCmp(_, a, b) => {
                        non_prim_vals.contains(a) || non_prim_vals.contains(b)
                    }
                    IrOp::DynUnaryOp(_, a) | IrOp::DynTruthy(a) => non_prim_vals.contains(a),
                    _ => false,
                };
                if tainted && non_prim_vals.insert(inst.result) {
                    changed = true;
                }
            }
            bb.terminator.for_each_edge(|target, args| {
                if let Some(tb) = func.blocks.get(target.index()) {
                    for (&(pv, pty), &arg) in tb.params.iter().zip(args.iter()) {
                        if pty == IrType::Dyn
                            && non_prim_vals.contains(&arg)
                            && non_prim_vals.insert(pv)
                        {
                            changed = true;
                        }
                    }
                }
            });
        }

        if !changed {
            break;
        }
    }

    // Require every privatized global AND every operand of every dynamic op inside `loop_bbs`
    // to be strictly untainted (provably built-in primitive).
    if !non_prim_globals.is_empty() {
        return false;
    }
    for &bid in loop_bbs {
        for inst in &func.blocks[bid.index()].insts {
            match inst.op {
                IrOp::DynBinOp(_, a, b)
                | IrOp::DynInplaceBinOp(_, a, b)
                | IrOp::DynCmp(_, a, b) => {
                    if non_prim_vals.contains(&a) || non_prim_vals.contains(&b) {
                        return false;
                    }
                }
                IrOp::DynUnaryOp(_, a) | IrOp::DynTruthy(a) if non_prim_vals.contains(&a) => {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

fn alloc_val(func: &mut IrFunction) -> ValueId {
    let v = ValueId(func.next_value);
    func.next_value = func.next_value.saturating_add(1);
    v
}

fn alloc_local(func: &mut IrFunction, name: String, ty: IrType) -> LocalId {
    let id = LocalId(func.locals.len() as u32);
    func.locals.push(LocalDecl {
        id,
        name,
        ty,
        annotated_ty: None,
        is_param: false,
        is_cell: false,
    });
    id
}

fn alloc_block(func: &mut IrFunction) -> BlockId {
    let id = BlockId(func.blocks.len() as u32);
    func.blocks.push(BasicBlock {
        id,
        params: Vec::new(),
        insts: Vec::new(),
        terminator: Terminator::Unreachable,
    });
    id
}

fn apply_loop_privatization(
    func: &mut IrFunction,
    header: BlockId,
    loop_bbs: &FxHashSet<BlockId>,
    preheader_preds: &[BlockId],
    plans: &[GlobalPlan],
) {
    let tag = func.blocks.len();
    let mut g_locals: FxHashMap<String, (LocalId, Option<LocalId>)> = FxHashMap::default();
    let mut written_specs: Vec<(String, LocalId, Option<LocalId>)> = Vec::new();
    let mut preheader_insts: Vec<IrInst> = Vec::new();

    for plan in plans {
        let loc_g = alloc_local(func, format!("__gpriv_{}_{tag}", plan.name), IrType::Dyn);
        let written_loc = if plan.init_val.is_none() {
            let wl = alloc_local(func, format!("__gpriv_w_{}_{tag}", plan.name), IrType::Bool);
            let fval = alloc_val(func);
            preheader_insts.push(IrInst {
                result: fval,
                ty: IrType::Bool,
                op: IrOp::ConstBool(false),
            });
            let st_res = alloc_val(func);
            preheader_insts.push(IrInst {
                result: st_res,
                ty: IrType::Dyn,
                op: IrOp::StoreLocal(wl, fval),
            });
            Some(wl)
        } else {
            None
        };
        if let Some(iv) = plan.init_val {
            let st_res = alloc_val(func);
            preheader_insts.push(IrInst {
                result: st_res,
                ty: IrType::Dyn,
                op: IrOp::StoreLocal(loc_g, iv),
            });
        }
        g_locals.insert(plan.name.clone(), (loc_g, written_loc));
        if plan.written_in_loop {
            written_specs.push((plan.name.clone(), loc_g, written_loc));
        }
    }

    // 1. Insert preheader block on all outside -> `header` edges.
    let header_params = func.blocks[header.index()].params.clone();
    let preheader_bb = alloc_block(func);
    let preheader_params: Vec<(ValueId, IrType)> = header_params
        .iter()
        .map(|&(_, ty)| (alloc_val(func), ty))
        .collect();
    let forward_args: Vec<ValueId> = preheader_params.iter().map(|&(v, _)| v).collect();
    func.blocks[preheader_bb.index()].params = preheader_params;
    func.blocks[preheader_bb.index()].insts = preheader_insts;
    func.blocks[preheader_bb.index()].terminator = Terminator::Jump(header, forward_args);

    for &pred in preheader_preds {
        match &mut func.blocks[pred.index()].terminator {
            Terminator::Jump(t, _) if *t == header => {
                *t = preheader_bb;
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == header {
                    *then_bb = preheader_bb;
                }
                if *else_bb == header {
                    *else_bb = preheader_bb;
                }
            }
            _ => {}
        }
    }

    // 2. Rewrite `LoadGlobal` / `StoreGlobal` inside `loop_bbs` into `LoadLocal` / `StoreLocal`.
    let mut loop_bb_list: Vec<BlockId> = loop_bbs.iter().copied().collect();
    loop_bb_list.sort_by_key(|b| b.0);
    for bid in &loop_bb_list {
        let old_insts = std::mem::take(&mut func.blocks[bid.index()].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 4);
        for inst in old_insts {
            match &inst.op {
                IrOp::LoadGlobal(name) => {
                    if let Some(&(loc_g, _)) = g_locals.get(name) {
                        new_insts.push(IrInst {
                            result: inst.result,
                            ty: inst.ty,
                            op: IrOp::LoadLocal(loc_g),
                        });
                    } else {
                        new_insts.push(inst);
                    }
                }
                IrOp::StoreGlobal(name, val) => {
                    if let Some(&(loc_g, written_loc)) = g_locals.get(name) {
                        new_insts.push(IrInst {
                            result: inst.result,
                            ty: inst.ty,
                            op: IrOp::StoreLocal(loc_g, *val),
                        });
                        if let Some(wl) = written_loc {
                            let tval = alloc_val(func);
                            new_insts.push(IrInst {
                                result: tval,
                                ty: IrType::Bool,
                                op: IrOp::ConstBool(true),
                            });
                            let sres = alloc_val(func);
                            new_insts.push(IrInst {
                                result: sres,
                                ty: IrType::Dyn,
                                op: IrOp::StoreLocal(wl, tval),
                            });
                        }
                    } else {
                        new_insts.push(inst);
                    }
                }
                _ => new_insts.push(inst),
            }
        }
        func.blocks[bid.index()].insts = new_insts;
    }

    // 3. Emit write-back trampolines on EVERY exit edge leaving `loop_bbs` (both normal exits and
    //    exception unwind targets).
    if written_specs.is_empty() {
        return;
    }

    // Snapshot all exit edges first so mutating blocks does not disturb iteration.
    #[derive(Clone)]
    enum ExitArm {
        Jump(BlockId, BlockId, Vec<ValueId>),
        BranchThen(BlockId, BlockId, Vec<ValueId>),
        BranchElse(BlockId, BlockId, Vec<ValueId>),
    }
    let mut exit_arms: Vec<ExitArm> = Vec::new();
    for &bid in &loop_bb_list {
        match &func.blocks[bid.index()].terminator {
            Terminator::Jump(t, args) if !loop_bbs.contains(t) => {
                exit_arms.push(ExitArm::Jump(bid, *t, args.clone()));
            }
            Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if !loop_bbs.contains(then_bb) {
                    exit_arms.push(ExitArm::BranchThen(bid, *then_bb, then_args.clone()));
                }
                if !loop_bbs.contains(else_bb) {
                    exit_arms.push(ExitArm::BranchElse(bid, *else_bb, else_args.clone()));
                }
            }
            _ => {}
        }
    }

    for arm in exit_arms {
        let (src_bb, target_bb, edge_args, is_jump, is_then) = match arm {
            ExitArm::Jump(s, t, a) => (s, t, a, true, false),
            ExitArm::BranchThen(s, t, a) => (s, t, a, false, true),
            ExitArm::BranchElse(s, t, a) => (s, t, a, false, false),
        };
        let wb_entry = build_writeback_trampoline(func, &written_specs, target_bb, edge_args);
        match &mut func.blocks[src_bb.index()].terminator {
            Terminator::Jump(t, args) if is_jump => {
                *t = wb_entry;
                args.clear();
            }
            Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if is_then {
                    *then_bb = wb_entry;
                    then_args.clear();
                } else {
                    *else_bb = wb_entry;
                    else_args.clear();
                }
            }
            _ => {}
        }
    }
}

/// Builds a small write-back chain flushing all modified privatized globals back via `StoreGlobal`
/// (guarding loop-local write-before-read globals with their `Bool` written flag) and terminating
/// with `Jump(target_bb, edge_args)`.
fn build_writeback_trampoline(
    func: &mut IrFunction,
    written_specs: &[(String, LocalId, Option<LocalId>)],
    target_bb: BlockId,
    edge_args: Vec<ValueId>,
) -> BlockId {
    let entry_bb = alloc_block(func);
    let mut cur_bb = entry_bb;

    for (name, loc_g, written_loc) in written_specs {
        if let Some(wl) = *written_loc {
            let wflag = alloc_val(func);
            func.blocks[cur_bb.index()].insts.push(IrInst {
                result: wflag,
                ty: IrType::Bool,
                op: IrOp::LoadLocal(wl),
            });
            let do_bb = alloc_block(func);
            let next_bb = alloc_block(func);
            func.blocks[cur_bb.index()].terminator = Terminator::Branch {
                cond: wflag,
                then_bb: do_bb,
                then_args: Vec::new(),
                else_bb: next_bb,
                else_args: Vec::new(),
            };
            let lv = alloc_val(func);
            let sv = alloc_val(func);
            func.blocks[do_bb.index()].insts.push(IrInst {
                result: lv,
                ty: IrType::Dyn,
                op: IrOp::LoadLocal(*loc_g),
            });
            func.blocks[do_bb.index()].insts.push(IrInst {
                result: sv,
                ty: IrType::Dyn,
                op: IrOp::StoreGlobal(name.clone(), lv),
            });
            func.blocks[do_bb.index()].terminator = Terminator::Jump(next_bb, Vec::new());
            cur_bb = next_bb;
        } else {
            let lv = alloc_val(func);
            let sv = alloc_val(func);
            func.blocks[cur_bb.index()].insts.push(IrInst {
                result: lv,
                ty: IrType::Dyn,
                op: IrOp::LoadLocal(*loc_g),
            });
            func.blocks[cur_bb.index()].insts.push(IrInst {
                result: sv,
                ty: IrType::Dyn,
                op: IrOp::StoreGlobal(name.clone(), lv),
            });
        }
    }

    func.blocks[cur_bb.index()].terminator = Terminator::Jump(target_bb, edge_args);
    entry_bb
}
