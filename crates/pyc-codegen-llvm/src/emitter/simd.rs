//! SIMD alias-scope (`!alias.scope` / `!noalias`), loop vectorization metadata, and deopt-inner analysis.

use pyc_ir::{BinOpKind, BlockId, IrFunction, IrModule, IrOp, LocalId, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use super::{ModuleEmitter, SimdHints};

#[derive(Copy, Clone, Eq, PartialEq)]
enum FreshRoot {
    Local(LocalId),
    Val(ValueId),
}

impl ModuleEmitter {
    pub(super) fn has_deopt_inner(ir_fn: &IrFunction, ir_module: &IrModule) -> bool {
        !ir_module.fast_i64
            && ir_fn.is_specialized
            && ir_fn.is_pure
            && ir_fn.deopt_fallback.is_some()
            && !ir_module.uses_tracing
            && !ir_module.trace_enabled
            && !ir_module.uses_frame_introspection
            && ir_fn.frame_layout.is_none()
    }

    pub(super) fn compute_simd_hints(
        &mut self,
        ir_fn: &IrFunction,
        rpo: &[BlockId],
        rpo_pos: &FxHashMap<BlockId, usize>,
    ) -> SimdHints {
        let mut hints = SimdHints::default();

        // 1. Collect def_op, local stores, and uses across reachable blocks.
        let mut def_op: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
        let mut local_stores: FxHashMap<LocalId, Vec<ValueId>> = FxHashMap::default();
        let mut val_uses: FxHashMap<ValueId, Vec<&IrOp>> = FxHashMap::default();
        let mut pins: Vec<(ValueId, ValueId)> = Vec::new();
        let mut has_any_buf_op = false;

        for &bid in rpo {
            let bb = &ir_fn.blocks[bid.index()];
            for inst in &bb.insts {
                def_op.insert(inst.result, &inst.op);
                if let IrOp::StoreLocal(loc, sv) = inst.op {
                    local_stores.entry(loc).or_default().push(sv);
                }
                if let IrOp::PinBuffer { container, .. } = inst.op {
                    hints.pin_direct.insert(inst.result);
                    pins.push((inst.result, container));
                }
                if matches!(
                    inst.op,
                    IrOp::BufLoadBool(_, _)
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
                ) {
                    has_any_buf_op = true;
                }
                inst.op.for_each_use(|u| {
                    val_uses.entry(u).or_default().push(&inst.op);
                });
            }
        }

        if !has_any_buf_op {
            return hints;
        }

        // Helper: check if an SSA value is directly created by a fresh list/buffer allocation.
        let is_direct_fresh_alloc = |v: ValueId| -> bool {
            match def_op.get(&v).copied() {
                Some(IrOp::BufAllocF64(_) | IrOp::BufAllocI64(_) | IrOp::MakeList(_)) => true,
                Some(IrOp::DynBinOp(BinOpKind::Mul, a, b)) => {
                    matches!(def_op.get(a).copied(), Some(IrOp::MakeList(_)))
                        || matches!(def_op.get(b).copied(), Some(IrOp::MakeList(_)))
                }
                _ => false,
            }
        };

        // Helper: check that all uses of `v` stay strictly non-escaping (never aliased to another
        // container/local/call except optional single owner `owner_loc`).
        let is_non_escaping_val = |v: ValueId, owner_loc: Option<LocalId>| -> bool {
            val_uses.get(&v).is_none_or(|uses| {
                uses.iter().all(|op| match op {
                    IrOp::PinBuffer { container, .. } => *container == v,
                    IrOp::GetItem(cont, idx) => *cont == v && *idx != v,
                    IrOp::SetItem(cont, idx, val) => *cont == v && *idx != v && *val != v,
                    IrOp::ListAppend(cont, val) | IrOp::TryListAppend(cont, val) => {
                        *cont == v && *val != v
                    }
                    IrOp::FastLen(cont) | IrOp::SeqLen(cont) => *cont == v,
                    IrOp::StoreLocal(loc, _) => owner_loc == Some(*loc),
                    _ => false,
                })
            })
        };

        let local_loads_safe = |loc: LocalId| -> bool {
            let decl = &ir_fn.locals[loc.index()];
            if decl.is_param || decl.is_cell {
                return false;
            }
            rpo.iter().all(|&bid| {
                ir_fn.blocks[bid.index()].insts.iter().all(|inst| {
                    if matches!(inst.op, IrOp::LoadLocal(l) if l == loc) {
                        is_non_escaping_val(inst.result, Some(loc))
                    } else {
                        true
                    }
                })
            })
        };

        // Classify each `PinBuffer`'s container for provable freshness (soundness rule: never
        // emit `!noalias` between two arbitrary parameter buffers that could alias at runtime).
        let mut pin_roots: Vec<Option<FreshRoot>> = Vec::with_capacity(pins.len());
        for &(_, mut cont) in &pins {
            for _ in 0..4 {
                if let Some(IrOp::Copy(s)) = def_op.get(&cont).copied() {
                    cont = *s;
                } else {
                    break;
                }
            }
            let root = if is_direct_fresh_alloc(cont) {
                let mut stored_locs: Vec<LocalId> = Vec::new();
                if let Some(uses) = val_uses.get(&cont) {
                    for op in uses {
                        if let IrOp::StoreLocal(loc, _) = op
                            && !stored_locs.contains(loc)
                        {
                            stored_locs.push(*loc);
                        }
                    }
                }
                match stored_locs.as_slice() {
                    [] if is_non_escaping_val(cont, None) => Some(FreshRoot::Val(cont)),
                    [loc] if is_non_escaping_val(cont, Some(*loc)) && local_loads_safe(*loc) => {
                        Some(FreshRoot::Local(*loc))
                    }
                    _ => None,
                }
            } else if let Some(&IrOp::LoadLocal(loc)) = def_op.get(&cont).copied() {
                let stores = local_stores.get(&loc);
                let all_fresh = local_loads_safe(loc)
                    && stores.is_some_and(|svs| {
                        !svs.is_empty()
                            && svs.iter().all(|&sv| {
                                is_direct_fresh_alloc(sv) && is_non_escaping_val(sv, Some(loc))
                            })
                    });
                if all_fresh {
                    Some(FreshRoot::Local(loc))
                } else {
                    None
                }
            } else {
                None
            };
            pin_roots.push(root);
        }

        // 2. Emit `!alias.scope` + `!noalias` metadata for all provably disjoint pinned buffers.
        let has_disjoint_pair = (0..pins.len()).any(|i| {
            ((i + 1)..pins.len()).any(|j| {
                (pin_roots[i].is_some() || pin_roots[j].is_some()) && pin_roots[i] != pin_roots[j]
            })
        });
        if has_disjoint_pair {
            let domain_md = self.alloc_distinct_self_md("!\"pyc.buf.domain\"");
            let mut scope_mds: Vec<usize> = Vec::with_capacity(pins.len());
            for i in 0..pins.len() {
                let smd = self.alloc_distinct_self_md(&format!("!{domain_md}, !\"pyc.buf.{i}\""));
                scope_mds.push(smd);
            }
            let mut pin_suffix: FxHashMap<ValueId, String> = FxHashMap::default();
            for (i, &(pin_val, _)) in pins.iter().enumerate() {
                let mut others: Vec<String> = Vec::new();
                for (j, &smd_j) in scope_mds.iter().enumerate() {
                    if i != j
                        && (pin_roots[i].is_some() || pin_roots[j].is_some())
                        && pin_roots[i] != pin_roots[j]
                    {
                        others.push(format!("!{smd_j}"));
                    }
                }
                if !others.is_empty() {
                    let slist = self.alloc_md(format!("!{{!{}}}", scope_mds[i]));
                    let nalist = self.alloc_md(format!("!{{{}}}", others.join(", ")));
                    pin_suffix.insert(
                        pin_val,
                        format!(", !alias.scope !{slist}, !noalias !{nalist}"),
                    );
                }
            }
            // Propagate alias metadata from `PinBuffer` results through `Copy` and single-pin `LoadLocal`.
            let mut loc_to_pin: FxHashMap<LocalId, ValueId> = FxHashMap::default();
            for (&loc, svs) in &local_stores {
                if !svs.is_empty()
                    && svs.iter().all(|&sv| sv == svs[0])
                    && pin_suffix.contains_key(&svs[0])
                {
                    loc_to_pin.insert(loc, svs[0]);
                }
            }
            for (&pv, suf) in &pin_suffix {
                hints.ptr_alias_md.insert(pv, suf.clone());
            }
            for &bid in rpo {
                for inst in &ir_fn.blocks[bid.index()].insts {
                    match inst.op {
                        IrOp::Copy(s) => {
                            if let Some(suf) = hints.ptr_alias_md.get(&s).cloned() {
                                hints.ptr_alias_md.insert(inst.result, suf);
                            }
                        }
                        IrOp::LoadLocal(loc) => {
                            if let Some(&pv) = loc_to_pin.get(&loc)
                                && let Some(suf) = pin_suffix.get(&pv)
                            {
                                hints.ptr_alias_md.insert(inst.result, suf.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // 3. Emit `!llvm.loop` vectorization metadata on clean pinned-buffer loop back-edges.
        let mut preds: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        let mut backedges: Vec<(BlockId, BlockId)> = Vec::new();
        for (rpo_idx, &bid) in rpo.iter().enumerate() {
            let bb = &ir_fn.blocks[bid.index()];
            bb.terminator.for_each_succ(|succ| {
                preds.entry(succ).or_default().push(bid);
                if rpo_pos.get(&succ).is_some_and(|&tp| tp <= rpo_idx) {
                    backedges.push((bid, succ));
                }
            });
        }
        for (from_bb, header_bb) in backedges {
            let mut loop_bbs: FxHashSet<BlockId> = FxHashSet::default();
            loop_bbs.insert(header_bb);
            let mut work = Vec::new();
            if loop_bbs.insert(from_bb) {
                work.push(from_bb);
            }
            while let Some(c) = work.pop() {
                if let Some(ps) = preds.get(&c) {
                    for &p in ps {
                        if loop_bbs.insert(p) {
                            work.push(p);
                        }
                    }
                }
            }
            let mut has_buf_mem = false;
            let mut has_barrier = false;
            for &lb in &loop_bbs {
                for inst in &ir_fn.blocks[lb.index()].insts {
                    match inst.op {
                        IrOp::BufLoadBool(_, _)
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
                        | IrOp::BufStoreF32(_, _, _) => has_buf_mem = true,
                        IrOp::CallDyn { .. }
                        | IrOp::CallDynEx { .. }
                        | IrOp::CallMethod { .. }
                        | IrOp::CallDirect { .. }
                        | IrOp::CallNative { .. }
                        | IrOp::Raise(_)
                        | IrOp::RaiseFrom(_, _)
                        | IrOp::AssertFail(_) => {
                            has_barrier = true;
                            break;
                        }
                        _ => {}
                    }
                }
                if has_barrier {
                    break;
                }
            }
            if has_buf_mem && !has_barrier {
                let lmd = self.alloc_loop_vec_md();
                hints.vec_backedges.insert((from_bb, header_bb), lmd);
            }
        }

        hints
    }
}
