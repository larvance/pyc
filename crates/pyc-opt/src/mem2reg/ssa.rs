//! Pruned Cytron-Ferrante-Rosen-Wegman-Zadeck SSA construction (`mem2reg`) with RC-safe Dyn pinning.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId};

use crate::passes::{visit_op_uses, visit_op_uses_mut};

use super::dom::DomTree;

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

pub(super) fn op_may_drop_or_drain(op: &IrOp) -> bool {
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

pub(super) fn mem2reg_function(func: &mut IrFunction) -> usize {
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
