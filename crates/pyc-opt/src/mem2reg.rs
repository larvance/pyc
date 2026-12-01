//! Phase 26 — True Pruned SSA Construction (`mem2reg`), Cranelift/MLIR-Style Block Parameters,
//! Sparse Conditional Constant Propagation (SCCP), and Dominator-Tree Global Value Numbering (GVN).
//!
//! Architecture:
//! 1. [`DomTree`]: Cooper-Harvey-Kennedy immediate dominators, O(1) DFS-interval dominance queries,
//!    dominance frontiers, and RPO back-edge detection.
//! 2. [`mem2reg_function`]: Pruned Cytron-Ferrante-Rosen-Wegman-Zadeck SSA construction promoting
//!    `LoadLocal` / `StoreLocal` into direct SSA values + `BasicBlock.params` + `Terminator` edge args:
//!    - All non-`PinBuffer` unboxed scalar locals (`Int64`, `Float64`, `Bool`): full promotion
//!      (100% of `LoadLocal` and `StoreLocal` eliminated, even across loops!).
//!    - Non-cell, non-loop-carried `Dyn` locals: 100% of `LoadLocal` promoted to SSA + block params;
//!      `StoreLocal` also deleted when RC-provably unnecessary (immediate non-heap values or never
//!      live across any draining/mutating instruction), and kept solely as an RC-pinning anchor
//!      otherwise so `gc.collect()`, `del`, and container mutations remain 100% sound.
//!    - Loop-carried `Dyn` locals: intra-block `LoadLocal` forwarding so loop back-edges continue
//!      draining temporary pools in O(1) memory.
//! 3. [`sccp_function`]: Wegman-Zadeck Sparse Conditional Constant Propagation across SSA values,
//!    `BasicBlock.params`, and executable CFG edges.
//! 4. [`gvn_function`]: Dominator-tree scoped Global Value Numbering eliminating redundant pure
//!    arithmetic, comparisons, tag checks, `BoxFloat`/`BoxBool`, and barrier-free duplicate
//!    `CheckGlobalEpoch` / `CheckTypeEpoch` / `LoadGlobal`.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, Terminator,
    ValueId,
};

use crate::passes::{self, visit_op_uses, visit_op_uses_mut};

/// Statistics returned by [`optimize_ssa_module`] for diagnostics and Phase 26 verification.
#[derive(Copy, Clone, Default, Debug)]
pub struct SsaOptStats {
    pub local_ops_before: usize,
    pub local_ops_after: usize,
    pub block_params_inserted: usize,
    pub sccp_folded: usize,
    pub gvn_eliminated: usize,
}

/// Runs pruned SSA construction (`mem2reg`), SCCP, and Dominator-Tree GVN across all functions
/// in `module`, returning aggregate optimization statistics.
pub fn optimize_ssa_module(module: &mut IrModule) -> SsaOptStats {
    let mut stats = SsaOptStats::default();
    for func in &mut module.functions {
        let s = optimize_ssa_function(func);
        stats.local_ops_before += s.local_ops_before;
        stats.local_ops_after += s.local_ops_after;
        stats.block_params_inserted += s.block_params_inserted;
        stats.sccp_folded += s.sccp_folded;
        stats.gvn_eliminated += s.gvn_eliminated;
    }
    stats
}

/// Counts all `LoadLocal` and `StoreLocal` instructions currently in `func`.
pub fn count_local_ops(func: &IrFunction) -> usize {
    func.blocks
        .iter()
        .map(|bb| {
            bb.insts
                .iter()
                .filter(|i| matches!(i.op, IrOp::LoadLocal(_) | IrOp::StoreLocal(_, _)))
                .count()
        })
        .sum()
}

/// Runs `mem2reg` + SCCP + GVN + SSA cleanup on a single [`IrFunction`].
pub fn optimize_ssa_function(func: &mut IrFunction) -> SsaOptStats {
    let mut stats = SsaOptStats {
        local_ops_before: count_local_ops(func),
        ..SsaOptStats::default()
    };
    if func.blocks.is_empty() {
        return stats;
    }

    // Ensure no unreachable dead blocks remain before dominator/SSA construction.
    passes::optimize_function(func);

    // 1. Pruned SSA construction (`mem2reg`).
    stats.block_params_inserted = mem2reg_function(func);
    passes::optimize_function(func);

    // 2. Sparse Conditional Constant Propagation (SCCP) + CFG pruning.
    let sccp_hits = sccp_function(func);
    stats.sccp_folded = sccp_hits;
    if sccp_hits > 0 {
        passes::optimize_function(func);
    }

    // 3. Dominator-Tree Global Value Numbering (GVN) + final copy/DCE/block-param cleanup.
    let gvn_hits = gvn_function(func);
    stats.gvn_eliminated = gvn_hits;
    if gvn_hits > 0 {
        passes::optimize_function(func);
    }

    stats.local_ops_after = count_local_ops(func);
    stats
}

// =========================================================================
// 1. Cooper-Harvey-Kennedy Dominator Tree & Dominance Frontiers
// =========================================================================

/// Dominator tree, dominance frontiers, and RPO back-edge analysis for an [`IrFunction`].
#[derive(Clone, Debug)]
pub struct DomTree {
    pub rpo: Vec<BlockId>,
    pub rpo_num: Vec<Option<usize>>,
    pub preds: Vec<Vec<BlockId>>,
    pub idom: Vec<Option<BlockId>>,
    pub children: Vec<Vec<BlockId>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
    pub dom_frontier: Vec<Vec<BlockId>>,
    pub has_back_edge: bool,
}

impl DomTree {
    /// Builds the dominator tree and dominance frontiers from entry block `BlockId(0)`.
    pub fn build(func: &IrFunction) -> Self {
        let n = func.blocks.len();
        let rpo = compute_rpo(func);
        let mut rpo_num = vec![None; n];
        for (pos, &bid) in rpo.iter().enumerate() {
            if bid.index() < n {
                rpo_num[bid.index()] = Some(pos);
            }
        }

        let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        let mut has_back_edge = false;
        for &bid in &rpo {
            let src_pos = rpo_num[bid.index()].unwrap_or(0);
            func.blocks[bid.index()].terminator.for_each_succ(|succ| {
                if succ.index() < n
                    && let Some(dst_pos) = rpo_num[succ.index()]
                {
                    preds[succ.index()].push(bid);
                    if dst_pos <= src_pos {
                        has_back_edge = true;
                    }
                }
            });
        }

        // Cooper-Harvey-Kennedy iterative dominator algorithm.
        let mut idom: Vec<Option<BlockId>> = vec![None; n];
        if n > 0 {
            idom[0] = Some(BlockId(0));
        }

        let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>]| -> BlockId {
            while b1 != b2 {
                let mut p1 = rpo_num[b1.index()].unwrap_or(0);
                let mut p2 = rpo_num[b2.index()].unwrap_or(0);
                while p1 > p2 {
                    b1 = idom[b1.index()].unwrap_or(BlockId(0));
                    p1 = rpo_num[b1.index()].unwrap_or(0);
                }
                while p2 > p1 {
                    b2 = idom[b2.index()].unwrap_or(BlockId(0));
                    p2 = rpo_num[b2.index()].unwrap_or(0);
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<BlockId> = None;
                for &p in &preds[b.index()] {
                    if idom[p.index()].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if new_idom.is_some() && idom[b.index()] != new_idom {
                    idom[b.index()] = new_idom;
                    changed = true;
                }
            }
        }

        let mut children: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            if let Some(d) = idom[b.index()]
                && d != b
            {
                children[d.index()].push(b);
            }
        }

        // Iterative DFS to compute Euler entry/exit times for O(1) dominance queries.
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        if n > 0 {
            let mut timer = 1u32;
            let mut stack: Vec<(BlockId, bool)> = vec![(BlockId(0), false)];
            while let Some((u, exit)) = stack.pop() {
                if exit {
                    tout[u.index()] = timer;
                    timer = timer.saturating_add(1);
                } else {
                    tin[u.index()] = timer;
                    timer = timer.saturating_add(1);
                    stack.push((u, true));
                    for &c in children[u.index()].iter().rev() {
                        stack.push((c, false));
                    }
                }
            }
        }

        // Dominance frontiers (Cooper-Harvey-Kennedy).
        let mut dom_frontier: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &b in &rpo {
            if preds[b.index()].len() < 2 {
                continue;
            }
            let Some(b_idom) = idom[b.index()] else {
                continue;
            };
            for &p in &preds[b.index()] {
                let mut runner = p;
                while runner != b_idom {
                    let df = &mut dom_frontier[runner.index()];
                    if !df.contains(&b) {
                        df.push(b);
                    }
                    let Some(next) = idom[runner.index()] else {
                        break;
                    };
                    if next == runner {
                        break;
                    }
                    runner = next;
                }
            }
        }

        Self {
            rpo,
            rpo_num,
            preds,
            idom,
            children,
            tin,
            tout,
            dom_frontier,
            has_back_edge,
        }
    }

    /// Returns `true` iff block `a` dominates block `b` (`a == b` is `true` for reachable blocks).
    #[inline]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let (ai, bi) = (a.index(), b.index());
        ai < self.tin.len()
            && bi < self.tin.len()
            && self.tin[ai] != 0
            && self.tin[bi] != 0
            && self.tin[ai] <= self.tin[bi]
            && self.tout[bi] <= self.tout[ai]
    }
}

fn compute_rpo(func: &IrFunction) -> Vec<BlockId> {
    let mut visited = FxHashSet::default();
    let mut postorder = Vec::with_capacity(func.blocks.len());
    if func.blocks.is_empty() {
        return postorder;
    }
    let mut stack: Vec<(BlockId, bool)> = vec![(BlockId(0), false)];
    while let Some((bid, expanded)) = stack.pop() {
        if expanded {
            postorder.push(bid);
            continue;
        }
        if !visited.insert(bid) {
            continue;
        }
        stack.push((bid, true));
        if let Some(bb) = func.blocks.get(bid.index()) {
            match &bb.terminator {
                Terminator::Jump(t, _) => {
                    if !visited.contains(t) {
                        stack.push((*t, false));
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if !visited.contains(else_bb) {
                        stack.push((*else_bb, false));
                    }
                    if !visited.contains(then_bb) {
                        stack.push((*then_bb, false));
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
    }
    postorder.reverse();
    postorder
}

// =========================================================================
// 2. Pruned SSA Construction (`mem2reg`)
// =========================================================================

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum PromoteMode {
    /// Do not touch this local (e.g. `PinBuffer.len_local` or `is_cell`).
    Keep,
    /// Forward `LoadLocal` within each basic block only (loop-carried `Dyn` local).
    BlockLocal,
    /// Full SSA promotion of all `LoadLocal` into values/block-params; keep `StoreLocal` as RC pin.
    ForwardLoads,
    /// Full SSA promotion: eliminate BOTH all `LoadLocal` AND all `StoreLocal`!
    Full,
}

fn is_guaranteed_immediate_dyn(op: &IrOp) -> bool {
    matches!(op, IrOp::ConstNone | IrOp::BoxBool(_) | IrOp::BoxFloat(_))
}

fn is_guaranteed_no_del_dyn(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::ConstNone
            | IrOp::BoxBool(_)
            | IrOp::BoxFloat(_)
            | IrOp::BoxInt(_)
            | IrOp::CheckedIntAdd(_, _)
            | IrOp::CheckedIntSub(_, _)
            | IrOp::CheckedIntMul(_, _)
            | IrOp::ConstStr(_)
            | IrOp::ConstBytes(_)
            | IrOp::ConstBigInt(_)
            | IrOp::ConstComplex(_)
            | IrOp::StrConcat(_)
            | IrOp::Param(_)
    )
}

fn compute_loop_blocks(func: &IrFunction, dom: &DomTree) -> Vec<bool> {
    let n = func.blocks.len();
    let mut in_loop = vec![false; n];
    for &src in &dom.rpo {
        let src_pos = dom.rpo_num[src.index()].unwrap_or(0);
        func.blocks[src.index()].terminator.for_each_succ(|hdr| {
            if hdr.index() >= n {
                return;
            }
            let Some(hdr_pos) = dom.rpo_num[hdr.index()] else {
                return;
            };
            if hdr_pos > src_pos {
                return;
            }
            // Back-edge `src -> hdr`: mark natural loop blocks (or RPO interval if irreducible).
            if dom.dominates(hdr, src) {
                in_loop[hdr.index()] = true;
                if src != hdr {
                    let mut wl = vec![src];
                    while let Some(b) = wl.pop() {
                        if !in_loop[b.index()] {
                            in_loop[b.index()] = true;
                            for &p in &dom.preds[b.index()] {
                                if !in_loop[p.index()] {
                                    wl.push(p);
                                }
                            }
                        }
                    }
                }
            } else {
                for &b in &dom.rpo[hdr_pos..=src_pos] {
                    in_loop[b.index()] = true;
                }
            }
        });
    }
    in_loop
}

fn op_may_drop_or_drain(op: &IrOp) -> bool {
    !matches!(
        op,
        IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::ConstBigInt(_)
            | IrOp::ConstStr(_)
            | IrOp::ConstBytes(_)
            | IrOp::ConstComplex(_)
            | IrOp::Param(_)
            | IrOp::Copy(_)
            | IrOp::LoadLocal(_)
            | IrOp::LoadClosureEnv(_)
            | IrOp::BoxInt(_)
            | IrOp::UnboxInt(_)
            | IrOp::BoxFloat(_)
            | IrOp::UnboxFloat(_)
            | IrOp::BoxBool(_)
            | IrOp::UnboxBool(_)
            | IrOp::IntToFloat(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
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
            | IrOp::FloatToInt(_)
            | IrOp::FloatUnaryMath(_, _)
            | IrOp::FloatBinaryMath(_, _, _)
            | IrOp::FloatFma(_, _, _)
            | IrOp::FloatCmp(_, _, _)
            | IrOp::BoolNot(_)
            | IrOp::CheckExc
            | IrOp::GetExc
            | IrOp::CheckGlobalEpoch
            | IrOp::CheckTypeEpoch
            | IrOp::IsInt(_)
            | IrOp::IsFloat(_)
            | IrOp::IsBool(_)
            | IrOp::FastLen(_)
            | IrOp::FastOrd(_)
            | IrOp::FastChr(_)
            | IrOp::IsInstanceBuiltin(_, _)
            | IrOp::PicMethodId { .. }
            | IrOp::PicPreload(_)
            | IrOp::ListIterNext(_, _)
            | IrOp::TryListAppend(_, _)
            | IrOp::ValEqBits(_, _)
            | IrOp::IsSequence(_)
            | IrOp::IsMapping(_)
            | IrOp::IsStopIter(_)
            | IrOp::SetLine(_)
            | IrOp::PinBuffer { .. }
            | IrOp::BufLoadBool(_, _)
            | IrOp::BufLoadI64(_, _)
            | IrOp::BufLoadF64(_, _)
            | IrOp::BufLoadU8(_, _)
            | IrOp::BufLoadI32(_, _)
            | IrOp::BufLoadF32(_, _)
            | IrOp::BufStoreBool(_, _, _)
            | IrOp::BufStoreI64(_, _, _)
            | IrOp::BufStoreF64(_, _, _)
            | IrOp::BufStoreU8(_, _, _)
            | IrOp::BufStoreI32(_, _, _)
            | IrOp::BufStoreF32(_, _, _)
            | IrOp::CheckedIntAdd(_, _)
            | IrOp::CheckedIntSub(_, _)
            | IrOp::CheckedIntMul(_, _)
            | IrOp::MakeList(_)
            | IrOp::MakeTuple(_)
            | IrOp::MakeSet(_)
            | IrOp::MakeDict(_)
            | IrOp::MakeSlice(_, _, _)
            | IrOp::StrConcat(_)
            | IrOp::PgoInit(_)
            | IrOp::PgoRecordParam { .. }
            | IrOp::PgoRecordBranch { .. }
            | IrOp::PgoRecordCall { .. }
    )
}

fn mem2reg_function(func: &mut IrFunction) -> usize {
    let num_locals = func.locals.len();
    let num_blocks = func.blocks.len();
    if num_locals == 0 || num_blocks == 0 {
        return 0;
    }

    let dom = DomTree::build(func);
    let in_loop_block = compute_loop_blocks(func, &dom);
    let mut def_ops: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut pin_len_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut def_blocks: Vec<Vec<BlockId>> = vec![Vec::new(); num_locals];
    let mut has_any_load = vec![false; num_locals];
    let mut has_any_store = vec![false; num_locals];
    let mut store_count = vec![0usize; num_locals];
    let mut def_in_loop = vec![false; num_locals];
    let mut only_immediate_stores = vec![true; num_locals];
    let mut only_no_del_stores = vec![true; num_locals];
    let mut only_primitive_stores = vec![true; num_locals];

    for &bid in &dom.rpo {
        for inst in &func.blocks[bid.index()].insts {
            def_ops.insert(inst.result, inst.op.clone());
            if let IrOp::PinBuffer { len_local, .. } = inst.op {
                pin_len_locals.insert(len_local);
            }
        }
    }

    // Compute per-block local `use_before_def` and `def` sets, plus def-block lists.
    let mut block_uses: Vec<FxHashSet<LocalId>> = vec![FxHashSet::default(); num_blocks];
    let mut block_defs: Vec<FxHashSet<LocalId>> = vec![FxHashSet::default(); num_blocks];
    for &bid in &dom.rpo {
        let bi = bid.index();
        let mut seen_def = FxHashSet::default();
        for inst in &func.blocks[bi].insts {
            match inst.op {
                IrOp::LoadLocal(loc) if loc.index() < num_locals => {
                    has_any_load[loc.index()] = true;
                    if !seen_def.contains(&loc) {
                        block_uses[bi].insert(loc);
                    }
                }
                IrOp::StoreLocal(loc, val) if loc.index() < num_locals => {
                    has_any_store[loc.index()] = true;
                    store_count[loc.index()] += 1;
                    if in_loop_block[bi] {
                        def_in_loop[loc.index()] = true;
                    }
                    seen_def.insert(loc);
                    block_defs[bi].insert(loc);
                    if !def_blocks[loc.index()].contains(&bid) {
                        def_blocks[loc.index()].push(bid);
                    }
                    let op_ref = def_ops.get(&val);
                    if !op_ref.is_some_and(is_guaranteed_immediate_dyn) {
                        only_immediate_stores[loc.index()] = false;
                    }
                    if !op_ref.is_some_and(is_guaranteed_no_del_dyn) {
                        only_no_del_stores[loc.index()] = false;
                    }
                    if !op_ref.is_some_and(|op| {
                        is_guaranteed_no_del_dyn(op) && !matches!(op, IrOp::Param(_))
                    }) {
                        only_primitive_stores[loc.index()] = false;
                    }
                }
                _ => {}
            }
        }
    }

    // Exact backward liveness of every LocalId across reachable blocks (for pruned SSA & RC safety).
    let mut live_in: Vec<FxHashSet<LocalId>> = vec![FxHashSet::default(); num_blocks];
    let mut live_out: Vec<FxHashSet<LocalId>> = vec![FxHashSet::default(); num_blocks];
    let mut liveness_changed = true;
    while liveness_changed {
        liveness_changed = false;
        for &bid in dom.rpo.iter().rev() {
            let bi = bid.index();
            let mut out = FxHashSet::default();
            func.blocks[bi].terminator.for_each_succ(|s| {
                if s.index() < num_blocks {
                    out.extend(live_in[s.index()].iter().copied());
                }
            });
            let mut new_in = block_uses[bi].clone();
            for &l in &out {
                if !block_defs[bi].contains(&l) {
                    new_in.insert(l);
                }
            }
            if new_in != live_in[bi] || out != live_out[bi] {
                live_in[bi] = new_in;
                live_out[bi] = out;
                liveness_changed = true;
            }
        }
    }

    // Identify locals live across any RPO back-edge AND locals live across any draining/mutating op.
    let mut live_across_backedge = vec![false; num_locals];
    for &bid in &dom.rpo {
        let src_pos = dom.rpo_num[bid.index()].unwrap_or(0);
        func.blocks[bid.index()].terminator.for_each_succ(|succ| {
            if succ.index() < num_blocks
                && let Some(dst_pos) = dom.rpo_num[succ.index()]
                && dst_pos <= src_pos
            {
                for &loc in &live_in[succ.index()] {
                    live_across_backedge[loc.index()] = true;
                }
            }
        });
    }

    // Compute which blocks have ANY observable/draining op reachable from their exit so
    // `StoreLocal` of a potential `__del__`-bearing object is never dropped before an observable
    // statement (preserving exact CPython `def scoped(): b = Res(); print(...)` exit-time `__del__`).
    let mut block_has_obs = vec![false; num_blocks];
    for &bid in &dom.rpo {
        let bi = bid.index();
        block_has_obs[bi] = func.blocks[bi].insts.iter().any(|i| {
            op_may_drop_or_drain(&i.op)
                || matches!(i.op, IrOp::StoreLocal(l, _) if l.index() < num_locals && func.locals[l.index()].ty == IrType::Dyn)
        });
    }
    let mut obs_after_bb = vec![false; num_blocks];
    let mut obs_changed = true;
    while obs_changed {
        obs_changed = false;
        for &bid in dom.rpo.iter().rev() {
            let bi = bid.index();
            let mut after = false;
            func.blocks[bi].terminator.for_each_succ(|s| {
                if s.index() < num_blocks && (block_has_obs[s.index()] || obs_after_bb[s.index()]) {
                    after = true;
                }
            });
            if after != obs_after_bb[bi] {
                obs_after_bb[bi] = after;
                obs_changed = true;
            }
        }
    }

    let mut live_across_hazard = vec![false; num_locals];
    let mut has_obs_after_store = vec![false; num_locals];
    for &bid in &dom.rpo {
        let bi = bid.index();
        let mut live = live_out[bi].clone();
        let mut seen_obs = obs_after_bb[bi];
        for inst in func.blocks[bi].insts.iter().rev() {
            match inst.op {
                IrOp::StoreLocal(loc, _) if loc.index() < num_locals => {
                    if seen_obs {
                        has_obs_after_store[loc.index()] = true;
                    }
                    live.remove(&loc);
                    if func.locals[loc.index()].ty == IrType::Dyn {
                        seen_obs = true;
                        // Only a Dyn StoreLocal that can overwrite a previously-populated slot
                        // holding a potentially `__del__`-bearing object can invoke `__del__`.
                        if !only_primitive_stores[loc.index()]
                            && (store_count[loc.index()] > 1 || def_in_loop[loc.index()])
                        {
                            for &other in &live {
                                live_across_hazard[other.index()] = true;
                            }
                        }
                    }
                }
                IrOp::LoadLocal(loc) if loc.index() < num_locals => {
                    live.insert(loc);
                }
                _ => {
                    if op_may_drop_or_drain(&inst.op) {
                        seen_obs = true;
                        for &l in &live {
                            live_across_hazard[l.index()] = true;
                        }
                    }
                }
            }
        }
    }

    // Classify every LocalId into its exact sound promotion mode.
    let mut modes = vec![PromoteMode::Keep; num_locals];
    let mut any_ssa_promoted = false;
    let mut any_block_local = false;

    for (li, decl) in func.locals.iter().enumerate() {
        let loc = LocalId(li as u32);
        if decl.is_cell || pin_len_locals.contains(&loc) {
            continue;
        }
        if !has_any_load[li] && !has_any_store[li] {
            continue;
        }
        match decl.ty {
            IrType::Int64 | IrType::Float64 | IrType::Bool => {
                modes[li] = PromoteMode::Full;
                any_ssa_promoted = true;
            }
            IrType::Dyn => {
                if only_immediate_stores[li] {
                    modes[li] = PromoteMode::Full;
                    any_ssa_promoted = true;
                } else if live_across_backedge[li] && def_in_loop[li] {
                    modes[li] = PromoteMode::BlockLocal;
                    any_block_local = true;
                } else if live_across_backedge[li] {
                    // Loop-invariant Dyn local (never modified inside any loop):
                    // StoreLocal before the loop pins it; all LoadLocals inside promote to SSA
                    // with zero loop-header block parameters!
                    modes[li] = PromoteMode::ForwardLoads;
                    any_ssa_promoted = true;
                } else if !live_across_hazard[li]
                    && (only_no_del_stores[li]
                        || (store_count[li] <= 1 && !def_in_loop[li] && !has_obs_after_store[li]))
                {
                    modes[li] = PromoteMode::Full;
                    any_ssa_promoted = true;
                } else {
                    modes[li] = PromoteMode::ForwardLoads;
                    any_ssa_promoted = true;
                }
            }
        }
    }

    // Upgrade non-anchor `Dyn` locals whose EVERY stored value is already strongly pinned for the
    // entire function (e.g. loop variables fed from SROA'd single-store pre-loop locals or `Param`s)
    // to `PromoteMode::Full`: overwriting such a local can never drop an object's refcount to zero,
    // never invoke `__del__`, and never invalidate weakrefs.
    if func.frame_layout.is_none() {
        let mut pin_anchor = vec![false; num_locals];
        for (li, decl) in func.locals.iter().enumerate() {
            if decl.ty == IrType::Dyn
                && !decl.is_cell
                && store_count[li] == 1
                && !def_in_loop[li]
                && !matches!(modes[li], PromoteMode::Full)
            {
                pin_anchor[li] = true;
            }
        }

        let mut pinned_vals: FxHashSet<ValueId> = FxHashSet::default();
        for &bid in &dom.rpo {
            for inst in &func.blocks[bid.index()].insts {
                match inst.op {
                    IrOp::Param(_) => {
                        pinned_vals.insert(inst.result);
                    }
                    IrOp::LoadLocal(loc) if loc.index() < num_locals && pin_anchor[loc.index()] => {
                        pinned_vals.insert(inst.result);
                    }
                    ref op if is_guaranteed_immediate_dyn(op) => {
                        pinned_vals.insert(inst.result);
                    }
                    _ => {}
                }
            }
        }

        // Collect incoming predecessor edge arguments per `(target_bb, param_idx)` for reachable blocks.
        let mut param_incoming: Vec<Vec<Vec<ValueId>>> = func
            .blocks
            .iter()
            .map(|bb| vec![Vec::new(); bb.params.len()])
            .collect();
        for &bid in &dom.rpo {
            let mut record_edge = |target: BlockId, args: &[ValueId]| {
                if let Some(slot_vecs) = param_incoming.get_mut(target.index()) {
                    for (pi, &arg) in args.iter().enumerate() {
                        if let Some(v) = slot_vecs.get_mut(pi) {
                            v.push(arg);
                        }
                    }
                }
            };
            match &func.blocks[bid.index()].terminator {
                Terminator::Jump(t, args) => record_edge(*t, args),
                Terminator::Branch {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    record_edge(*then_bb, then_args);
                    record_edge(*else_bb, else_args);
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }

        let mut pin_changed = true;
        while pin_changed {
            pin_changed = false;
            for &bid in &dom.rpo {
                let bi = bid.index();
                for (pi, &(pv, pty)) in func.blocks[bi].params.iter().enumerate() {
                    if pty == IrType::Dyn
                        && !pinned_vals.contains(&pv)
                        && !param_incoming[bi][pi].is_empty()
                        && param_incoming[bi][pi]
                            .iter()
                            .all(|&a| a == pv || pinned_vals.contains(&a))
                    {
                        pinned_vals.insert(pv);
                        pin_changed = true;
                    }
                }
                for inst in &func.blocks[bi].insts {
                    if let IrOp::Copy(src) = inst.op
                        && pinned_vals.contains(&src)
                        && pinned_vals.insert(inst.result)
                    {
                        pin_changed = true;
                    }
                }
            }
        }

        let mut only_pinned_stores = vec![true; num_locals];
        for &bid in &dom.rpo {
            for inst in &func.blocks[bid.index()].insts {
                if let IrOp::StoreLocal(loc, val) = inst.op
                    && loc.index() < num_locals
                    && !pinned_vals.contains(&val)
                {
                    only_pinned_stores[loc.index()] = false;
                }
            }
        }

        for (li, decl) in func.locals.iter().enumerate() {
            let loc = LocalId(li as u32);
            if decl.ty == IrType::Dyn
                && !decl.is_cell
                && !pin_len_locals.contains(&loc)
                && !pin_anchor[li]
                && has_any_store[li]
                && only_pinned_stores[li]
                && !live_in[0].contains(&loc)
                && modes[li] != PromoteMode::Full
            {
                modes[li] = PromoteMode::Full;
                any_ssa_promoted = true;
            }
        }
    }

    // Track `(block_id, store_inst_result, overwritten_val)` for any `Dyn` `StoreLocal`
    // overwriting a previous value that might still be used afterwards (e.g. `x, y = y, x`).
    let mut overwrite_candidates: Vec<(BlockId, ValueId, ValueId)> = Vec::new();

    // Intra-block LoadLocal forwarding for `BlockLocal` loop-carried `Dyn` locals.
    if any_block_local {
        for &bid in &dom.rpo {
            let bi = bid.index();
            let mut latest: FxHashMap<LocalId, ValueId> = FxHashMap::default();
            for inst in &mut func.blocks[bi].insts {
                match inst.op {
                    IrOp::StoreLocal(loc, v)
                        if loc.index() < num_locals
                            && modes[loc.index()] == PromoteMode::BlockLocal =>
                    {
                        if let Some(&prev) = latest.get(&loc)
                            && prev != v
                            && !def_ops.get(&prev).is_some_and(is_guaranteed_immediate_dyn)
                        {
                            overwrite_candidates.push((bid, inst.result, prev));
                        }
                        latest.insert(loc, v);
                    }
                    IrOp::LoadLocal(loc)
                        if loc.index() < num_locals
                            && modes[loc.index()] == PromoteMode::BlockLocal =>
                    {
                        if let Some(&prev) = latest.get(&loc) {
                            inst.op = IrOp::Copy(prev);
                        } else {
                            latest.insert(loc, inst.result);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !any_ssa_promoted {
        if !overwrite_candidates.is_empty() {
            pin_overwritten_live_dyn_values(func, &overwrite_candidates);
        }
        return 0;
    }

    // Step A: Pruned block-parameter placement at iterated dominance frontiers DF+(defs(loc)).
    // `block_param_locals[bi]` lists `(loc, param_val)` in the exact order appended to `bb.params`.
    let mut block_param_locals: Vec<Vec<(LocalId, ValueId)>> = vec![Vec::new(); num_blocks];
    let mut total_params_inserted = 0usize;

    for (li, &mode) in modes.iter().enumerate() {
        if !matches!(mode, PromoteMode::Full | PromoteMode::ForwardLoads) {
            continue;
        }
        let loc = LocalId(li as u32);
        let ty = func.locals[li].ty;
        let mut worklist: Vec<BlockId> = def_blocks[li].clone();
        let mut has_phi: FxHashSet<BlockId> = FxHashSet::default();
        let mut in_worklist: FxHashSet<BlockId> = worklist.iter().copied().collect();

        while let Some(b) = worklist.pop() {
            for &df_bb in &dom.dom_frontier[b.index()] {
                // Entry block bb0 can never take block parameters; pruned SSA skips dead merges!
                if df_bb == BlockId(0) || !live_in[df_bb.index()].contains(&loc) {
                    continue;
                }
                if has_phi.insert(df_bb) {
                    let pv = func.add_block_param(df_bb, ty);
                    block_param_locals[df_bb.index()].push((loc, pv));
                    total_params_inserted += 1;
                    if in_worklist.insert(df_bb) {
                        worklist.push(df_bb);
                    }
                }
            }
        }
    }

    // Step B: Dominator-tree preorder renaming walk!
    // Lazily materialize default constants at the top of `bb0` if any promoted local is read
    // along an uninitialized path (preserving exact `alloca + store default` semantics).
    let mut default_vals: FxHashMap<IrType, ValueId> = FxHashMap::default();
    let mut default_insts: Vec<IrInst> = Vec::new();
    let mut get_default = |ty: IrType, next_val: &mut u32| -> ValueId {
        if let Some(&v) = default_vals.get(&ty) {
            return v;
        }
        let v = ValueId(*next_val);
        *next_val = next_val.saturating_add(1);
        let op = match ty {
            IrType::Int64 => IrOp::ConstInt(0),
            IrType::Float64 => IrOp::ConstFloat(0.0),
            IrType::Bool => IrOp::ConstBool(false),
            IrType::Dyn => IrOp::ConstNone,
        };
        default_insts.push(IrInst { result: v, ty, op });
        default_vals.insert(ty, v);
        v
    };

    let mut stacks: Vec<Vec<ValueId>> = vec![Vec::new(); num_locals];
    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();

    // Explicit iterative dominator-tree DFS (stack-safe for deeply nested CFGs!).
    enum Frame {
        Enter(BlockId),
        Exit(Vec<(usize, usize)>),
    }
    let mut dfs: Vec<Frame> = vec![Frame::Enter(BlockId(0))];

    while let Some(frame) = dfs.pop() {
        match frame {
            Frame::Exit(saved_lens) => {
                for (li, old_len) in saved_lens {
                    stacks[li].truncate(old_len);
                }
            }
            Frame::Enter(bid) => {
                let bi = bid.index();
                let mut touched: Vec<(usize, usize)> = Vec::new();
                let mut push_def = |li: usize, val: ValueId, stacks: &mut [Vec<ValueId>]| {
                    let old_len = stacks[li].len();
                    touched.push((li, old_len));
                    stacks[li].push(val);
                };

                // 1. Bind block parameters belonging to promoted locals.
                for &(loc, pv) in &block_param_locals[bi] {
                    push_def(loc.index(), pv, &mut stacks);
                }

                // 2. Rewrite instructions in `bid`.
                let mut new_insts = Vec::with_capacity(func.blocks[bi].insts.len());
                for mut inst in std::mem::take(&mut func.blocks[bi].insts) {
                    // Rewrite any operands referencing earlier replaced LoadLocals.
                    visit_op_uses_mut(&mut inst.op, |u| {
                        if let Some(&r) = replacements.get(u) {
                            *u = r;
                        }
                    });
                    match inst.op {
                        IrOp::LoadLocal(loc)
                            if loc.index() < num_locals
                                && matches!(
                                    modes[loc.index()],
                                    PromoteMode::Full | PromoteMode::ForwardLoads
                                ) =>
                        {
                            let cur = match stacks[loc.index()].last().copied() {
                                Some(v) => v,
                                None => {
                                    get_default(func.locals[loc.index()].ty, &mut func.next_value)
                                }
                            };
                            replacements.insert(inst.result, cur);
                            // Drop the `LoadLocal` instruction completely!
                        }
                        IrOp::StoreLocal(loc, val)
                            if loc.index() < num_locals
                                && matches!(
                                    modes[loc.index()],
                                    PromoteMode::Full | PromoteMode::ForwardLoads
                                ) =>
                        {
                            if modes[loc.index()] == PromoteMode::ForwardLoads
                                && let Some(prev) = stacks[loc.index()].last().copied()
                                && prev != val
                                && !def_ops.get(&prev).is_some_and(is_guaranteed_immediate_dyn)
                                && !stacks.iter().enumerate().any(|(other_li, s)| {
                                    other_li != loc.index()
                                        && modes[other_li] == PromoteMode::ForwardLoads
                                        && s.last() == Some(&prev)
                                })
                            {
                                overwrite_candidates.push((bid, inst.result, prev));
                            }
                            push_def(loc.index(), val, &mut stacks);
                            if modes[loc.index()] == PromoteMode::ForwardLoads {
                                // Keep `StoreLocal` as RC-pinning anchor (its result is unused None).
                                new_insts.push(inst);
                            } else {
                                // `PromoteMode::Full`: delete `StoreLocal` (map its dummy result to ConstNone if ever read).
                                let dummy = get_default(IrType::Dyn, &mut func.next_value);
                                replacements.insert(inst.result, dummy);
                            }
                        }
                        _ => new_insts.push(inst),
                    }
                }
                func.blocks[bi].insts = new_insts;

                // 3. Rewrite terminator uses AND append edge arguments for every promoted param on successors!
                func.blocks[bi]
                    .terminator
                    .rewrite_uses(|u| replacements.get(&u).copied().unwrap_or(u));

                let local_tys: Vec<IrType> = func.locals.iter().map(|d| d.ty).collect();
                let mut fill_edge = |target: BlockId,
                                     edge_args: &mut Vec<ValueId>,
                                     next_val: &mut u32,
                                     stacks: &[Vec<ValueId>]| {
                    for &(loc, _) in &block_param_locals[target.index()] {
                        let v = match stacks[loc.index()].last().copied() {
                            Some(cur) => cur,
                            None => get_default(local_tys[loc.index()], next_val),
                        };
                        edge_args.push(v);
                    }
                };
                match &mut func.blocks[bi].terminator {
                    Terminator::Jump(t, args) => {
                        let target = *t;
                        fill_edge(target, args, &mut func.next_value, &stacks);
                    }
                    Terminator::Branch {
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                        ..
                    } => {
                        let (tb, eb) = (*then_bb, *else_bb);
                        fill_edge(tb, then_args, &mut func.next_value, &stacks);
                        fill_edge(eb, else_args, &mut func.next_value, &stacks);
                    }
                    Terminator::Return(_) | Terminator::Unreachable => {}
                }

                // Push Exit frame first, then dominator children in reverse order.
                dfs.push(Frame::Exit(touched));
                for &child in dom.children[bi].iter().rev() {
                    dfs.push(Frame::Enter(child));
                }
            }
        }
    }

    // Prepend any materialized default constants at the very top of `bb0`.
    if !default_insts.is_empty() {
        default_insts.append(&mut func.blocks[0].insts);
        func.blocks[0].insts = default_insts;
    }

    // Resolve any chained replacements in case a value was referenced before its defining block was visited.
    if !replacements.is_empty() {
        let resolve = |mut v: ValueId| -> ValueId {
            for _ in 0..32 {
                match replacements.get(&v).copied() {
                    Some(next) if next != v => v = next,
                    _ => break,
                }
            }
            v
        };
        for &bid in &dom.rpo {
            let bb = &mut func.blocks[bid.index()];
            for inst in &mut bb.insts {
                visit_op_uses_mut(&mut inst.op, |u| {
                    *u = resolve(*u);
                });
            }
            bb.terminator.rewrite_uses(resolve);
        }
        for (_, _, prev) in &mut overwrite_candidates {
            *prev = resolve(*prev);
        }
    }

    if !overwrite_candidates.is_empty() {
        pin_overwritten_live_dyn_values(func, &overwrite_candidates);
    }

    total_params_inserted
}

/// Inserts a short-lived RC-pinning `StoreLocal` around any `Dyn` `StoreLocal` that overwrites a
/// local slot whose previous SSA value `prev` is still used afterwards (e.g. `x, y = y, x`).
/// Immediately clears the pin slot back to `ConstNone` once `prev` is re-stored into another
/// `Dyn` local or after its final intra-block use, ensuring zero leaks and zero delayed `__del__`.
fn pin_overwritten_live_dyn_values(
    func: &mut IrFunction,
    candidates: &[(BlockId, ValueId, ValueId)],
) {
    // Group candidates by block while preserving instruction order.
    let mut by_block: FxHashMap<BlockId, Vec<(ValueId, ValueId)>> = FxHashMap::default();
    for &(bid, store_res, prev) in candidates {
        by_block.entry(bid).or_default().push((store_res, prev));
    }

    // Precompute which values are used in any OTHER block (outside a given block).
    let mut val_use_blocks: FxHashMap<ValueId, FxHashSet<BlockId>> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            visit_op_uses(&inst.op, |u| {
                val_use_blocks.entry(u).or_default().insert(bb.id);
            });
        }
        bb.terminator.for_each_use(|u| {
            val_use_blocks.entry(u).or_default().insert(bb.id);
        });
    }

    for (bid, entries) in by_block {
        let bi = bid.index();
        if bi >= func.blocks.len() {
            continue;
        }
        // Check which `(store_res, prev)` pairs actually have a use of `prev` AFTER `store_res`.
        let mut active: Vec<(usize, ValueId, Option<usize>)> = Vec::new();
        {
            let bb = &func.blocks[bi];
            for &(store_res, prev) in &entries {
                let Some(store_idx) = bb.insts.iter().position(|i| i.result == store_res) else {
                    continue;
                };
                let mut used_in_rest = false;
                let mut re_pinned_at: Option<usize> = None;
                let mut last_use_in_bb: Option<usize> = None;
                for (j, inst) in bb.insts.iter().enumerate().skip(store_idx + 1) {
                    let mut uses_prev = false;
                    visit_op_uses(&inst.op, |u| {
                        if u == prev {
                            uses_prev = true;
                        }
                    });
                    if uses_prev {
                        used_in_rest = true;
                        last_use_in_bb = Some(j);
                        if re_pinned_at.is_none()
                            && let IrOp::StoreLocal(other_loc, stored) = inst.op
                            && stored == prev
                            && func
                                .locals
                                .get(other_loc.index())
                                .is_some_and(|d| d.ty == IrType::Dyn)
                        {
                            re_pinned_at = Some(j);
                        }
                    }
                }
                let mut used_in_term = false;
                bb.terminator.for_each_use(|u| {
                    if u == prev {
                        used_in_term = true;
                    }
                });
                // Check if `prev` is used in any block reachable AFTER `bid` (via `bid`'s successors).
                let mut used_in_reachable_after = false;
                if let Some(use_bbs) = val_use_blocks.get(&prev)
                    && use_bbs.iter().any(|&b| b != bid)
                {
                    let mut seen_bbs: FxHashSet<BlockId> = FxHashSet::default();
                    let mut bfs: Vec<BlockId> = Vec::new();
                    bb.terminator.for_each_succ(|s| {
                        if seen_bbs.insert(s) {
                            bfs.push(s);
                        }
                    });
                    while let Some(cur) = bfs.pop() {
                        if cur != bid && use_bbs.contains(&cur) {
                            used_in_reachable_after = true;
                            break;
                        }
                        if let Some(cbb) = func.blocks.get(cur.index()) {
                            cbb.terminator.for_each_succ(|s| {
                                if seen_bbs.insert(s) {
                                    bfs.push(s);
                                }
                            });
                        }
                    }
                }

                if used_in_rest || used_in_term || used_in_reachable_after {
                    // Release pin immediately after `re_pinned_at` (if another Dyn local pins it),
                    // or after `last_use_in_bb` if `prev` never escapes this block!
                    let release_after = if let Some(rp) = re_pinned_at {
                        Some(rp)
                    } else if !used_in_term && !used_in_reachable_after {
                        last_use_in_bb
                    } else {
                        None
                    };
                    active.push((store_idx, prev, release_after));
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // Allocate one pin local per active overwrite in this block and rebuild `bb.insts`.
        let mut pin_before: FxHashMap<usize, Vec<(LocalId, ValueId)>> = FxHashMap::default();
        let mut clear_after: FxHashMap<usize, Vec<LocalId>> = FxHashMap::default();
        for (store_idx, prev, release_after) in active {
            let pin_id = LocalId(func.locals.len() as u32);
            func.locals.push(pyc_ir::LocalDecl {
                id: pin_id,
                name: format!("__rc_pin_{}", pin_id.0),
                ty: IrType::Dyn,
                is_param: false,
                is_cell: false,
                annotated_ty: None,
            });
            pin_before
                .entry(store_idx)
                .or_default()
                .push((pin_id, prev));
            if let Some(rel_idx) = release_after {
                clear_after.entry(rel_idx).or_default().push(pin_id);
            }
        }

        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + pin_before.len() * 2);
        for (idx, inst) in old_insts.into_iter().enumerate() {
            if let Some(pins) = pin_before.get(&idx) {
                for &(pin_id, prev) in pins {
                    let r = ValueId(func.next_value);
                    func.next_value = func.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: r,
                        ty: IrType::Dyn,
                        op: IrOp::StoreLocal(pin_id, prev),
                    });
                }
            }
            new_insts.push(inst);
            if let Some(clears) = clear_after.get(&idx) {
                let none_v = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                new_insts.push(IrInst {
                    result: none_v,
                    ty: IrType::Dyn,
                    op: IrOp::ConstNone,
                });
                for &pin_id in clears {
                    let r = ValueId(func.next_value);
                    func.next_value = func.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: r,
                        ty: IrType::Dyn,
                        op: IrOp::StoreLocal(pin_id, none_v),
                    });
                }
            }
        }
        func.blocks[bi].insts = new_insts;
    }
}

// =========================================================================
// 3. Sparse Conditional Constant Propagation (SCCP)
// =========================================================================

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum SccpVal {
    Top,
    Int(i64),
    Float(u64),
    Bool(bool),
    None,
    Bottom,
}

impl SccpVal {
    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (a, b) if a == b => a,
            _ => Self::Bottom,
        }
    }

    fn to_const_op(self, ty: IrType) -> Option<IrOp> {
        match (self, ty) {
            (Self::Int(k), IrType::Int64) => Some(IrOp::ConstInt(k)),
            (Self::Float(bits), IrType::Float64) => Some(IrOp::ConstFloat(f64::from_bits(bits))),
            (Self::Bool(b), IrType::Bool) => Some(IrOp::ConstBool(b)),
            (Self::None, IrType::Dyn) => Some(IrOp::ConstNone),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
enum EdgeKind {
    Jump,
    Then,
    Else,
}

fn sccp_function(func: &mut IrFunction) -> usize {
    let n = func.blocks.len();
    if n == 0 {
        return 0;
    }

    // Build reverse SSA use indices for sparse worklist updates.
    let mut inst_users: FxHashMap<ValueId, Vec<(BlockId, usize)>> = FxHashMap::default();
    let mut term_users: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    let mut val_tys: FxHashMap<ValueId, IrType> = FxHashMap::default();

    for bb in &func.blocks {
        for &(pv, pty) in &bb.params {
            val_tys.insert(pv, pty);
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            val_tys.insert(inst.result, inst.ty);
            visit_op_uses(&inst.op, |u| {
                inst_users.entry(u).or_default().push((bb.id, ii));
            });
        }
        bb.terminator.for_each_use(|u| {
            term_users.entry(u).or_default().push(bb.id);
        });
    }

    let mut lat: FxHashMap<ValueId, SccpVal> = FxHashMap::default();
    let mut exec_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut exec_edges: FxHashSet<(BlockId, EdgeKind, BlockId)> = FxHashSet::default();
    let mut incoming_exec: Vec<Vec<(BlockId, EdgeKind)>> = vec![Vec::new(); n];

    let mut cfg_wl: Vec<(Option<(BlockId, EdgeKind)>, BlockId)> = vec![(None, BlockId(0))];
    let mut ssa_wl: Vec<ValueId> = Vec::new();

    let eval_op = |op: &IrOp, lat: &FxHashMap<ValueId, SccpVal>| -> SccpVal {
        let get = |v: ValueId| lat.get(&v).copied().unwrap_or(SccpVal::Top);
        match op {
            IrOp::ConstInt(k) => SccpVal::Int(*k),
            IrOp::ConstFloat(f) => SccpVal::Float(f.to_bits()),
            IrOp::ConstBool(b) => SccpVal::Bool(*b),
            IrOp::ConstNone => SccpVal::None,
            IrOp::Copy(v) => get(*v),
            IrOp::IntNeg(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Int(x) => x.checked_neg().map_or(SccpVal::Bottom, SccpVal::Int),
                _ => SccpVal::Bottom,
            },
            IrOp::IntInvert(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Int(x) => SccpVal::Int(!x),
                _ => SccpVal::Bottom,
            },
            IrOp::IntToFloat(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Int(x) => SccpVal::Float((x as f64).to_bits()),
                _ => SccpVal::Bottom,
            },
            IrOp::IntAdd(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => {
                    x.checked_add(y).map_or(SccpVal::Bottom, SccpVal::Int)
                }
                _ => SccpVal::Top,
            },
            IrOp::IntSub(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => {
                    x.checked_sub(y).map_or(SccpVal::Bottom, SccpVal::Int)
                }
                _ => SccpVal::Top,
            },
            IrOp::IntMul(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => {
                    x.checked_mul(y).map_or(SccpVal::Bottom, SccpVal::Int)
                }
                _ => SccpVal::Top,
            },
            IrOp::IntBitAnd(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Int(0), _) | (_, SccpVal::Int(0)) => SccpVal::Int(0),
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => SccpVal::Int(x & y),
                _ => SccpVal::Top,
            },
            IrOp::IntBitOr(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => SccpVal::Int(x | y),
                _ => SccpVal::Top,
            },
            IrOp::IntBitXor(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => SccpVal::Int(x ^ y),
                _ => SccpVal::Top,
            },
            IrOp::IntCmp(kind, a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => {
                    sccp_int_cmp(*kind, x, y).map_or(SccpVal::Bottom, SccpVal::Bool)
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatNeg(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Float(bits) => SccpVal::Float((-f64::from_bits(bits)).to_bits()),
                _ => SccpVal::Bottom,
            },
            IrOp::FloatSqrt(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Float(bits) => {
                    let f = f64::from_bits(bits);
                    if f >= 0.0 {
                        SccpVal::Float(f.sqrt().to_bits())
                    } else {
                        SccpVal::Bottom
                    }
                }
                _ => SccpVal::Bottom,
            },
            IrOp::FloatAdd(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    SccpVal::Float((f64::from_bits(x) + f64::from_bits(y)).to_bits())
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatSub(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    SccpVal::Float((f64::from_bits(x) - f64::from_bits(y)).to_bits())
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatMul(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    SccpVal::Float((f64::from_bits(x) * f64::from_bits(y)).to_bits())
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatDiv(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    let yf = f64::from_bits(y);
                    if yf != 0.0 {
                        SccpVal::Float((f64::from_bits(x) / yf).to_bits())
                    } else {
                        SccpVal::Bottom
                    }
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatCmp(kind, a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    sccp_float_cmp(*kind, f64::from_bits(x), f64::from_bits(y))
                        .map_or(SccpVal::Bottom, SccpVal::Bool)
                }
                _ => SccpVal::Top,
            },
            IrOp::BoolNot(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Bool(b) => SccpVal::Bool(!b),
                _ => SccpVal::Bottom,
            },
            _ => SccpVal::Bottom,
        }
    };

    let eval_term = |bid: BlockId,
                     lat: &FxHashMap<ValueId, SccpVal>,
                     exec_edges: &mut FxHashSet<(BlockId, EdgeKind, BlockId)>,
                     cfg_wl: &mut Vec<(Option<(BlockId, EdgeKind)>, BlockId)>| {
        match &func.blocks[bid.index()].terminator {
            Terminator::Jump(t, _) => {
                if exec_edges.insert((bid, EdgeKind::Jump, *t)) {
                    cfg_wl.push((Some((bid, EdgeKind::Jump)), *t));
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => match lat.get(cond).copied().unwrap_or(SccpVal::Top) {
                SccpVal::Bool(true) => {
                    if exec_edges.insert((bid, EdgeKind::Then, *then_bb)) {
                        cfg_wl.push((Some((bid, EdgeKind::Then)), *then_bb));
                    }
                }
                SccpVal::Bool(false) => {
                    if exec_edges.insert((bid, EdgeKind::Else, *else_bb)) {
                        cfg_wl.push((Some((bid, EdgeKind::Else)), *else_bb));
                    }
                }
                SccpVal::Bottom => {
                    if exec_edges.insert((bid, EdgeKind::Then, *then_bb)) {
                        cfg_wl.push((Some((bid, EdgeKind::Then)), *then_bb));
                    }
                    if exec_edges.insert((bid, EdgeKind::Else, *else_bb)) {
                        cfg_wl.push((Some((bid, EdgeKind::Else)), *else_bb));
                    }
                }
                SccpVal::Top | SccpVal::Int(_) | SccpVal::Float(_) | SccpVal::None => {}
            },
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    };

    let update_block_params = |dst: BlockId,
                               incoming: &[(BlockId, EdgeKind)],
                               lat: &mut FxHashMap<ValueId, SccpVal>,
                               ssa_wl: &mut Vec<ValueId>| {
        let params = &func.blocks[dst.index()].params;
        for (pidx, &(pv, _)) in params.iter().enumerate() {
            let mut acc = SccpVal::Top;
            for &(src, ek) in incoming {
                let arg_opt = match (&func.blocks[src.index()].terminator, ek) {
                    (Terminator::Jump(_, args), EdgeKind::Jump) => args.get(pidx).copied(),
                    (Terminator::Branch { then_args, .. }, EdgeKind::Then) => {
                        then_args.get(pidx).copied()
                    }
                    (Terminator::Branch { else_args, .. }, EdgeKind::Else) => {
                        else_args.get(pidx).copied()
                    }
                    _ => None,
                };
                if let Some(arg) = arg_opt {
                    let av = lat.get(&arg).copied().unwrap_or(SccpVal::Top);
                    acc = acc.join(av);
                }
            }
            let prev = lat.get(&pv).copied().unwrap_or(SccpVal::Top);
            if acc != prev {
                lat.insert(pv, acc);
                ssa_wl.push(pv);
            }
        }
    };

    while !cfg_wl.is_empty() || !ssa_wl.is_empty() {
        while let Some((edge_src, dst)) = cfg_wl.pop() {
            if let Some(es) = edge_src {
                incoming_exec[dst.index()].push(es);
            }
            let first_visit = exec_blocks.insert(dst);
            update_block_params(dst, &incoming_exec[dst.index()], &mut lat, &mut ssa_wl);
            if first_visit {
                for inst in &func.blocks[dst.index()].insts {
                    let nv = eval_op(&inst.op, &lat);
                    let prev = lat.get(&inst.result).copied().unwrap_or(SccpVal::Top);
                    if nv != prev {
                        lat.insert(inst.result, nv);
                        ssa_wl.push(inst.result);
                    }
                }
                eval_term(dst, &lat, &mut exec_edges, &mut cfg_wl);
            }
        }

        while let Some(v) = ssa_wl.pop() {
            if let Some(users) = inst_users.get(&v) {
                for &(bid, ii) in users {
                    if !exec_blocks.contains(&bid) {
                        continue;
                    }
                    let inst = &func.blocks[bid.index()].insts[ii];
                    let nv = eval_op(&inst.op, &lat);
                    let prev = lat.get(&inst.result).copied().unwrap_or(SccpVal::Top);
                    if nv != prev {
                        lat.insert(inst.result, nv);
                        ssa_wl.push(inst.result);
                    }
                }
            }
            if let Some(tblocks) = term_users.get(&v) {
                for &bid in tblocks {
                    if !exec_blocks.contains(&bid) {
                        continue;
                    }
                    eval_term(bid, &lat, &mut exec_edges, &mut cfg_wl);
                    // Also re-evaluate target block params when an edge argument's lattice changes!
                    func.blocks[bid.index()].terminator.for_each_succ(|dst| {
                        if exec_blocks.contains(&dst) && !func.blocks[dst.index()].params.is_empty()
                        {
                            update_block_params(
                                dst,
                                &incoming_exec[dst.index()],
                                &mut lat,
                                &mut ssa_wl,
                            );
                        }
                    });
                }
            }
        }
    }

    // Rewrite constant pure instructions, constant block-param uses, and constant branches!
    let mut folded = 0usize;
    let mut const_param_repl: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut entry_consts: Vec<IrInst> = Vec::new();

    for bb in &func.blocks {
        if !exec_blocks.contains(&bb.id) {
            continue;
        }
        for &(pv, pty) in &bb.params {
            if let Some(&sv) = lat.get(&pv)
                && let Some(cop) = sv.to_const_op(pty)
            {
                let cv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                entry_consts.push(IrInst {
                    result: cv,
                    ty: pty,
                    op: cop,
                });
                const_param_repl.insert(pv, cv);
                folded += 1;
            }
        }
    }

    for bb in &mut func.blocks {
        let is_exec = exec_blocks.contains(&bb.id);
        for inst in &mut bb.insts {
            if !const_param_repl.is_empty() {
                visit_op_uses_mut(&mut inst.op, |u| {
                    if let Some(&c) = const_param_repl.get(u) {
                        *u = c;
                    }
                });
            }
            if is_exec
                && !matches!(
                    inst.op,
                    IrOp::ConstInt(_) | IrOp::ConstFloat(_) | IrOp::ConstBool(_) | IrOp::ConstNone
                )
                && is_sccp_rewritable(&inst.op)
                && let Some(&sv) = lat.get(&inst.result)
                && let Some(cop) = sv.to_const_op(inst.ty)
            {
                inst.op = cop;
                folded += 1;
            }
        }
        if !const_param_repl.is_empty() {
            bb.terminator
                .rewrite_uses(|u| const_param_repl.get(&u).copied().unwrap_or(u));
        }
        if !is_exec {
            continue;
        }
        let folded_br = match &bb.terminator {
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => match lat.get(cond).copied() {
                Some(SccpVal::Bool(true)) => Some(Terminator::Jump(*then_bb, then_args.clone())),
                Some(SccpVal::Bool(false)) => Some(Terminator::Jump(*else_bb, else_args.clone())),
                _ => None,
            },
            _ => None,
        };
        if let Some(nt) = folded_br {
            bb.terminator = nt;
            folded += 1;
        }
    }

    if !entry_consts.is_empty() {
        entry_consts.append(&mut func.blocks[0].insts);
        func.blocks[0].insts = entry_consts;
    }

    folded
}

fn is_sccp_rewritable(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Copy(_)
            | IrOp::IntNeg(_)
            | IrOp::IntInvert(_)
            | IrOp::IntToFloat(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntCmp(_, _, _)
            | IrOp::FloatNeg(_)
            | IrOp::FloatSqrt(_)
            | IrOp::FloatAdd(_, _)
            | IrOp::FloatSub(_, _)
            | IrOp::FloatMul(_, _)
            | IrOp::FloatDiv(_, _)
            | IrOp::FloatCmp(_, _, _)
            | IrOp::BoolNot(_)
    )
}

fn sccp_int_cmp(kind: CmpKind, x: i64, y: i64) -> Option<bool> {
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

fn sccp_float_cmp(kind: CmpKind, x: f64, y: f64) -> Option<bool> {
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

// =========================================================================
// 4. Dominator-Tree Global Value Numbering (GVN)
// =========================================================================

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
enum GvnExpr {
    ConstInt(i64),
    ConstFloat(u64),
    ConstBool(bool),
    ConstNone,
    IntBin(BinOpKind, ValueId, ValueId),
    IntNeg(ValueId),
    IntInvert(ValueId),
    IntToFloat(ValueId),
    IntCmp(CmpKind, ValueId, ValueId),
    FloatBin(BinOpKind, ValueId, ValueId),
    FloatNeg(ValueId),
    FloatSqrt(ValueId),
    FloatCmp(CmpKind, ValueId, ValueId),
    BoolNot(ValueId),
    BoxFloat(ValueId),
    BoxBool(ValueId),
    UnboxInt(ValueId),
    UnboxFloat(ValueId),
    UnboxBool(ValueId),
    IsInt(ValueId),
    IsFloat(ValueId),
    IsBool(ValueId),
    ValEqBits(ValueId, ValueId),
}

fn canonical_pair(a: ValueId, b: ValueId) -> (ValueId, ValueId) {
    if a.0 <= b.0 { (a, b) } else { (b, a) }
}

fn op_to_gvn_expr(op: &IrOp) -> Option<GvnExpr> {
    Some(match *op {
        IrOp::ConstInt(k) => GvnExpr::ConstInt(k),
        IrOp::ConstFloat(f) => GvnExpr::ConstFloat(f.to_bits()),
        IrOp::ConstBool(b) => GvnExpr::ConstBool(b),
        IrOp::ConstNone => GvnExpr::ConstNone,
        IrOp::IntAdd(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::Add, x, y)
        }
        IrOp::IntSub(a, b) => GvnExpr::IntBin(BinOpKind::Sub, a, b),
        IrOp::IntMul(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::Mul, x, y)
        }
        IrOp::IntBitAnd(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::BitAnd, x, y)
        }
        IrOp::IntBitOr(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::BitOr, x, y)
        }
        IrOp::IntBitXor(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::BitXor, x, y)
        }
        IrOp::IntShl(a, b) => GvnExpr::IntBin(BinOpKind::LShift, a, b),
        IrOp::IntShr(a, b) => GvnExpr::IntBin(BinOpKind::RShift, a, b),
        IrOp::IntNeg(a) => GvnExpr::IntNeg(a),
        IrOp::IntInvert(a) => GvnExpr::IntInvert(a),
        IrOp::IntToFloat(a) => GvnExpr::IntToFloat(a),
        IrOp::IntCmp(k, a, b) => {
            let (x, y) = if matches!(k, CmpKind::Eq | CmpKind::NotEq) {
                canonical_pair(a, b)
            } else {
                (a, b)
            };
            GvnExpr::IntCmp(k, x, y)
        }
        IrOp::FloatAdd(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::FloatBin(BinOpKind::Add, x, y)
        }
        IrOp::FloatSub(a, b) => GvnExpr::FloatBin(BinOpKind::Sub, a, b),
        IrOp::FloatMul(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::FloatBin(BinOpKind::Mul, x, y)
        }
        IrOp::FloatNeg(a) => GvnExpr::FloatNeg(a),
        IrOp::FloatSqrt(a) => GvnExpr::FloatSqrt(a),
        IrOp::FloatCmp(k, a, b) => {
            let (x, y) = if matches!(k, CmpKind::Eq | CmpKind::NotEq) {
                canonical_pair(a, b)
            } else {
                (a, b)
            };
            GvnExpr::FloatCmp(k, x, y)
        }
        IrOp::BoolNot(a) => GvnExpr::BoolNot(a),
        IrOp::BoxFloat(a) => GvnExpr::BoxFloat(a),
        IrOp::BoxBool(a) => GvnExpr::BoxBool(a),
        IrOp::UnboxInt(a) => GvnExpr::UnboxInt(a),
        IrOp::UnboxFloat(a) => GvnExpr::UnboxFloat(a),
        IrOp::UnboxBool(a) => GvnExpr::UnboxBool(a),
        IrOp::IsInt(a) => GvnExpr::IsInt(a),
        IrOp::IsFloat(a) => GvnExpr::IsFloat(a),
        IrOp::IsBool(a) => GvnExpr::IsBool(a),
        IrOp::ValEqBits(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::ValEqBits(x, y)
        }
        _ => return None,
    })
}

fn is_global_or_epoch_barrier(op: &IrOp) -> bool {
    op_may_drop_or_drain(op)
}

fn gvn_function(func: &mut IrFunction) -> usize {
    if func.blocks.is_empty() {
        return 0;
    }
    let dom = DomTree::build(func);
    let mut pure_table: FxHashMap<GvnExpr, ValueId> = FxHashMap::default();
    let mut vn: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut eliminated = 0usize;

    // Scoped global/epoch state inherited only across single-predecessor dominated edges.
    #[derive(Clone, Default)]
    struct BarrierState {
        globals: FxHashMap<String, ValueId>,
        global_epoch: Option<ValueId>,
        type_epoch: Option<ValueId>,
    }

    enum GvnFrame {
        Enter(BlockId, BarrierState),
        Exit { added_pure: Vec<GvnExpr> },
    }

    let mut stack: Vec<GvnFrame> = vec![GvnFrame::Enter(BlockId(0), BarrierState::default())];

    while let Some(frame) = stack.pop() {
        match frame {
            GvnFrame::Exit { added_pure } => {
                for key in added_pure {
                    pure_table.remove(&key);
                }
            }
            GvnFrame::Enter(bid, mut bstate) => {
                let bi = bid.index();
                // At any merge block or loop header (`preds.len() != 1`), invalidate global/epoch cache!
                if bid != BlockId(0) && dom.preds[bi].len() != 1 {
                    bstate = BarrierState::default();
                }

                let mut added_pure: Vec<GvnExpr> = Vec::new();
                // Also allow intra-block `BoxInt` deduplication (never across loop back-edges!).
                let mut local_box_int: FxHashMap<ValueId, ValueId> = FxHashMap::default();

                let resolve = |v: ValueId, vn: &FxHashMap<ValueId, ValueId>| -> ValueId {
                    vn.get(&v).copied().unwrap_or(v)
                };

                for inst in &mut func.blocks[bi].insts {
                    visit_op_uses_mut(&mut inst.op, |u| {
                        *u = resolve(*u, &vn);
                    });

                    if let IrOp::Copy(src) = inst.op {
                        vn.insert(inst.result, src);
                        continue;
                    }

                    if let IrOp::BoxInt(src) = inst.op {
                        if let Some(&existing) = local_box_int.get(&src) {
                            inst.op = IrOp::Copy(existing);
                            vn.insert(inst.result, existing);
                            eliminated += 1;
                        } else {
                            local_box_int.insert(src, inst.result);
                        }
                        continue;
                    }

                    if let Some(expr) = op_to_gvn_expr(&inst.op) {
                        if let Some(&existing) = pure_table.get(&expr) {
                            inst.op = IrOp::Copy(existing);
                            vn.insert(inst.result, existing);
                            eliminated += 1;
                        } else {
                            pure_table.insert(expr.clone(), inst.result);
                            added_pure.push(expr);
                        }
                        continue;
                    }

                    match &inst.op {
                        IrOp::CheckGlobalEpoch => {
                            if let Some(existing) = bstate.global_epoch {
                                inst.op = IrOp::Copy(existing);
                                vn.insert(inst.result, existing);
                                eliminated += 1;
                            } else {
                                bstate.global_epoch = Some(inst.result);
                            }
                        }
                        IrOp::CheckTypeEpoch => {
                            if let Some(existing) = bstate.type_epoch {
                                inst.op = IrOp::Copy(existing);
                                vn.insert(inst.result, existing);
                                eliminated += 1;
                            } else {
                                bstate.type_epoch = Some(inst.result);
                            }
                        }
                        IrOp::LoadGlobal(name) => {
                            if let Some(&existing) = bstate.globals.get(name) {
                                inst.op = IrOp::Copy(existing);
                                vn.insert(inst.result, existing);
                                eliminated += 1;
                            } else {
                                bstate.globals.insert(name.clone(), inst.result);
                            }
                        }
                        op => {
                            if is_global_or_epoch_barrier(op) {
                                bstate.globals.clear();
                                bstate.global_epoch = None;
                                bstate.type_epoch = None;
                                local_box_int.clear();
                            }
                        }
                    }
                }

                func.blocks[bi].terminator.rewrite_uses(|u| resolve(u, &vn));

                stack.push(GvnFrame::Exit { added_pure });
                for &child in dom.children[bi].iter().rev() {
                    let child_state = if dom.preds[child.index()].len() == 1
                        && dom.preds[child.index()][0] == bid
                    {
                        bstate.clone()
                    } else {
                        BarrierState::default()
                    };
                    stack.push(GvnFrame::Enter(child, child_state));
                }
            }
        }
    }

    eliminated
}
