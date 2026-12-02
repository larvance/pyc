//! Fast `for x in list:` loop specialization using `ListIterNext` without heap iterator objects.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId};

use crate::passes::visit_op_uses_mut;

/// Zero-`ListIter` fast path for `for x in seq:` loops when `seq` is an exact built-in `list`
/// (`IsInstanceBuiltin(seq, 4) == 1`, rejecting user `list` subclasses with custom `__iter__`).
///
/// Eliminates per-loop heap `PyObject::ListIter` allocation and reclamation while preserving
/// 100% CPython-exact dynamic length checks (`FastLen` every iteration) and mutation semantics.
pub(super) fn optimize_list_iter_loops(func: &mut IrFunction) -> bool {
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut local_stores: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut local_loads: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); func.blocks.len()];
    let mut make_gen_vals: FxHashSet<ValueId> = FxHashSet::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
            match inst.op {
                IrOp::StoreLocal(loc, _) => *local_stores.entry(loc).or_insert(0) += 1,
                IrOp::LoadLocal(loc) => *local_loads.entry(loc).or_insert(0) += 1,
                IrOp::MakeGenerator { .. } => {
                    make_gen_vals.insert(inst.result);
                }
                _ => {}
            }
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
        bb.terminator.for_each_succ(|s| {
            if s.index() < preds.len() {
                preds[s.index()].push(bb.id);
            }
        });
    }

    struct ListIterSite {
        gi_bb: BlockId,
        gi_idx: usize,
        seq_val: ValueId,
        gi_exc_bb: BlockId,
        store_bb: BlockId,
        hdr_bb: BlockId,
        iter_loc: LocalId,
        orig_item: ValueId,
        next_exc_bb: BlockId,
        chk_bb: BlockId,
        done_bb: BlockId,
        body_bb: BlockId,
    }

    let mut sites: Vec<ListIterSite> = Vec::new();
    let mut claimed_hdrs: FxHashSet<BlockId> = FxHashSet::default();

    for bb in &func.blocks {
        if sites.len() >= 4 {
            break;
        }
        let len = bb.insts.len();
        if len < 2 {
            continue;
        }
        let gi_idx = len - 2;
        let IrOp::GetIter(seq_val) = bb.insts[gi_idx].op else {
            continue;
        };
        if make_gen_vals.contains(&seq_val) {
            continue;
        }
        if !matches!(bb.insts[len - 1].op, IrOp::CheckExc) {
            continue;
        }
        let it_val = bb.insts[gi_idx].result;
        if use_counts.get(&it_val).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Terminator::Branch {
            cond: gi_cond,
            then_bb: gi_exc_bb,
            then_args: gi_ta,
            else_bb: store_bb,
            else_args: gi_ea,
        } = &bb.terminator
        else {
            continue;
        };
        if *gi_cond != bb.insts[len - 1].result
            || !gi_ta.is_empty()
            || !gi_ea.is_empty()
            || preds[store_bb.index()].len() != 1
        {
            continue;
        }

        let sbb = &func.blocks[store_bb.index()];
        if sbb.insts.len() != 1 || !sbb.params.is_empty() {
            continue;
        }
        let IrOp::StoreLocal(iter_loc, st_v) = sbb.insts[0].op else {
            continue;
        };
        if st_v != it_val
            || local_stores.get(&iter_loc).copied().unwrap_or(0) != 1
            || local_loads.get(&iter_loc).copied().unwrap_or(0) != 1
        {
            continue;
        }
        let Terminator::Jump(hdr_bb, ref hj) = sbb.terminator else {
            continue;
        };
        if !hj.is_empty() || !claimed_hdrs.insert(hdr_bb) {
            continue;
        }

        let hbb = &func.blocks[hdr_bb.index()];
        if hbb.insts.len() != 3 || !hbb.params.is_empty() {
            continue;
        }
        let IrOp::LoadLocal(ld_loc) = hbb.insts[0].op else {
            continue;
        };
        if ld_loc != iter_loc {
            continue;
        }
        let IrOp::IterNext(nx_it) = hbb.insts[1].op else {
            continue;
        };
        if nx_it != hbb.insts[0].result || !matches!(hbb.insts[2].op, IrOp::CheckExc) {
            continue;
        }
        let orig_item = hbb.insts[1].result;
        let Terminator::Branch {
            cond: nx_cond,
            then_bb: next_exc_bb,
            then_args: nx_ta,
            else_bb: chk_bb,
            else_args: nx_ea,
        } = &hbb.terminator
        else {
            continue;
        };
        if *nx_cond != hbb.insts[2].result
            || !nx_ta.is_empty()
            || !nx_ea.is_empty()
            || preds[chk_bb.index()].len() != 1
        {
            continue;
        }

        let cbb = &func.blocks[chk_bb.index()];
        if cbb.insts.len() != 1 || !cbb.params.is_empty() {
            continue;
        }
        let IrOp::IsStopIter(si_v) = cbb.insts[0].op else {
            continue;
        };
        if si_v != orig_item {
            continue;
        }
        let Terminator::Branch {
            cond: si_cond,
            then_bb: done_bb,
            then_args: si_ta,
            else_bb: body_bb,
            else_args: si_ea,
        } = &cbb.terminator
        else {
            continue;
        };
        if *si_cond != cbb.insts[0].result
            || !si_ta.is_empty()
            || !si_ea.is_empty()
            || preds[body_bb.index()].len() != 1
        {
            continue;
        }

        sites.push(ListIterSite {
            gi_bb: bb.id,
            gi_idx,
            seq_val,
            gi_exc_bb: *gi_exc_bb,
            store_bb: *store_bb,
            hdr_bb,
            iter_loc,
            orig_item,
            next_exc_bb: *next_exc_bb,
            chk_bb: *chk_bb,
            done_bb: *done_bb,
            body_bb: *body_bb,
        });
    }

    if sites.is_empty() {
        return false;
    }

    // Identify non-escaping immutable small fixed-size lists/tuples (`1..=8` elements) whose
    // ONLY uses are `GetIter` (e.g. `nodes = [A(), B(), C(), D()]; for n in nodes:`).
    let mut make_seq_defs: FxHashMap<ValueId, (BlockId, usize, Vec<ValueId>)> =
        FxHashMap::default();
    let mut single_store_src: FxHashMap<LocalId, ValueId> = FxHashMap::default();
    let mut load_local_of: FxHashMap<ValueId, LocalId> = FxHashMap::default();
    let mut local_has_non_getiter_use: FxHashSet<LocalId> = FxHashSet::default();

    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match &inst.op {
                IrOp::MakeList(elems) | IrOp::MakeTuple(elems)
                    if !elems.is_empty() && elems.len() <= 8 =>
                {
                    make_seq_defs.insert(inst.result, (bb.id, ii, elems.clone()));
                }
                IrOp::StoreLocal(loc, val)
                    if local_stores.get(loc).copied().unwrap_or(0) == 1
                        && !func.locals[loc.index()].is_cell =>
                {
                    single_store_src.insert(*loc, *val);
                }
                IrOp::LoadLocal(loc) => {
                    load_local_of.insert(inst.result, *loc);
                }
                _ => {}
            }
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::GetIter(_) = inst.op {
                continue;
            }
            inst.op.for_each_use(|u| {
                if let Some(&loc) = load_local_of.get(&u) {
                    local_has_non_getiter_use.insert(loc);
                }
            });
        }
        bb.terminator.for_each_use(|u| {
            if let Some(&loc) = load_local_of.get(&u) {
                local_has_non_getiter_use.insert(loc);
            }
        });
    }

    // Map `(make_bb, make_idx)` -> allocated SROA element locals & pending store insertions.
    type PendingSroaInsert = (BlockId, usize, Vec<(LocalId, ValueId)>);
    let mut sroa_seq_locals: FxHashMap<(BlockId, usize), Vec<LocalId>> = FxHashMap::default();
    let mut pending_sroa_inserts: Vec<PendingSroaInsert> = Vec::new();

    for site in sites {
        // Check whether `site.seq_val` is a non-escaping small list/tuple (`1..=8` elements).
        let sroa_def: Option<(BlockId, usize, Vec<ValueId>)> = if let Some((mb, mi, elems)) =
            make_seq_defs.get(&site.seq_val)
            && use_counts.get(&site.seq_val).copied().unwrap_or(0) == 1
        {
            Some((*mb, *mi, elems.clone()))
        } else if let Some(&sloc) = load_local_of.get(&site.seq_val)
            && !local_has_non_getiter_use.contains(&sloc)
            && let Some(&src_val) = single_store_src.get(&sloc)
            && use_counts.get(&src_val).copied().unwrap_or(0) == 1
            && let Some((mb, mi, elems)) = make_seq_defs.get(&src_val)
        {
            Some((*mb, *mi, elems.clone()))
        } else {
            None
        };

        if let Some((make_bb, make_idx, elems)) = sroa_def {
            let el_locals = if let Some(existing) = sroa_seq_locals.get(&(make_bb, make_idx)) {
                existing.clone()
            } else {
                let tag = func.locals.len();
                let mut locs = Vec::with_capacity(elems.len());
                let mut pairs = Vec::with_capacity(elems.len());
                for (j, &ev) in elems.iter().enumerate() {
                    let el = func.new_local(
                        format!("__sroa_seq_{tag}_{j}"),
                        IrType::Dyn,
                        None,
                        false,
                        false,
                    );
                    locs.push(el);
                    pairs.push((el, ev));
                }
                sroa_seq_locals.insert((make_bb, make_idx), locs.clone());
                pending_sroa_inserts.push((make_bb, make_idx, pairs));
                locs
            };

            let tag = func.locals.len();
            let idx_loc = func.new_local(
                format!("__sroa_idx_{tag}"),
                IrType::Int64,
                None,
                false,
                false,
            );
            let dispatch_bb = func.new_block();
            let bridge_body_bb = func.new_block();

            // Replace `GetIter` + `CheckExc` in `gi_bb` with `idx_loc = 0; jump hdr_bb`.
            func.blocks[site.gi_bb.index()].insts.truncate(site.gi_idx);
            let z0 = func.emit(site.gi_bb, IrType::Int64, IrOp::ConstInt(0));
            func.emit(site.gi_bb, IrType::Dyn, IrOp::StoreLocal(idx_loc, z0));
            func.terminate(site.gi_bb, Terminator::jump(site.hdr_bb));

            // Header: `i < k ? dispatch_bb : done_bb` (ZERO FFI, ZERO heap allocation!).
            func.blocks[site.hdr_bb.index()].insts.clear();
            let ld_i = func.emit(site.hdr_bb, IrType::Int64, IrOp::LoadLocal(idx_loc));
            let c_len = func.emit(
                site.hdr_bb,
                IrType::Int64,
                IrOp::ConstInt(el_locals.len() as i64),
            );
            let in_rng = func.emit(
                site.hdr_bb,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::Lt, ld_i, c_len),
            );
            func.terminate(
                site.hdr_bb,
                Terminator::branch(in_rng, dispatch_bb, site.done_bb),
            );

            // Increment index and dispatch `i == 0..k-1` to load the pinned SROA element local.
            let step1 = func.emit(dispatch_bb, IrType::Int64, IrOp::ConstInt(1));
            let nxt_i = func.emit(dispatch_bb, IrType::Int64, IrOp::IntAdd(ld_i, step1));
            func.emit(dispatch_bb, IrType::Dyn, IrOp::StoreLocal(idx_loc, nxt_i));

            let mut cur_bb = dispatch_bb;
            for (j, &el_loc) in el_locals.iter().enumerate() {
                if j + 1 == el_locals.len() {
                    let v = func.emit(cur_bb, IrType::Dyn, IrOp::LoadLocal(el_loc));
                    func.terminate(cur_bb, Terminator::Jump(bridge_body_bb, vec![v]));
                } else {
                    let hit_bb = func.new_block();
                    let next_bb = func.new_block();
                    let cj = func.emit(cur_bb, IrType::Int64, IrOp::ConstInt(j as i64));
                    let eq = func.emit(cur_bb, IrType::Bool, IrOp::IntCmp(CmpKind::Eq, ld_i, cj));
                    func.terminate(cur_bb, Terminator::branch(eq, hit_bb, next_bb));
                    let v = func.emit(hit_bb, IrType::Dyn, IrOp::LoadLocal(el_loc));
                    func.terminate(hit_bb, Terminator::Jump(bridge_body_bb, vec![v]));
                    cur_bb = next_bb;
                }
            }

            let bridged_item = func.add_block_param(bridge_body_bb, IrType::Dyn);
            func.terminate(bridge_body_bb, Terminator::jump(site.body_bb));
            let _ = (
                site.gi_exc_bb,
                site.store_bb,
                site.iter_loc,
                site.next_exc_bb,
            );

            for (bi, bb) in func.blocks.iter_mut().enumerate() {
                let bid = BlockId(bi as u32);
                if bid == site.chk_bb {
                    continue;
                }
                for inst in &mut bb.insts {
                    visit_op_uses_mut(&mut inst.op, |u| {
                        if *u == site.orig_item {
                            *u = bridged_item;
                        }
                    });
                }
                bb.terminator
                    .rewrite_uses(|u| if u == site.orig_item { bridged_item } else { u });
            }
            continue;
        }

        let tag = func.locals.len();
        let seq_loc = func.new_local(format!("__li_seq_{tag}"), IrType::Dyn, None, false, false);
        let idx_loc = func.new_local(format!("__li_idx_{tag}"), IrType::Int64, None, false, false);
        let is_list_loc =
            func.new_local(format!("__li_ok_{tag}"), IrType::Bool, None, false, false);

        let list_init_bb = func.new_block();
        let slow_iter_bb = func.new_block();
        let fast_hdr_bb = func.new_block();
        let fast_step_bb = func.new_block();
        let slow_hdr_bb = func.new_block();
        let bridge_body_bb = func.new_block();

        // Save original `GetIter` + `CheckExc` and `hdr_bb` instructions.
        let orig_gi_insts: Vec<IrInst> =
            func.blocks[site.gi_bb.index()].insts.split_off(site.gi_idx);
        let orig_gi_term = func.blocks[site.gi_bb.index()].terminator.clone();
        let orig_hdr_insts = std::mem::take(&mut func.blocks[site.hdr_bb.index()].insts);
        let orig_hdr_term = func.blocks[site.hdr_bb.index()].terminator.clone();

        // Guard in `gi_bb`: exact built-in `list` (`IsInstanceBuiltin(seq, 4) == 1`).
        let is_list_i64 = func.emit(
            site.gi_bb,
            IrType::Int64,
            IrOp::IsInstanceBuiltin(site.seq_val, 4),
        );
        let c_one = func.emit(site.gi_bb, IrType::Int64, IrOp::ConstInt(1));
        let is_list = func.emit(
            site.gi_bb,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::Eq, is_list_i64, c_one),
        );
        func.terminate(
            site.gi_bb,
            Terminator::branch(is_list, list_init_bb, slow_iter_bb),
        );

        // Fast list init (ZERO `GetIter`, ZERO `ListIter` allocation!).
        func.emit(
            list_init_bb,
            IrType::Dyn,
            IrOp::StoreLocal(seq_loc, site.seq_val),
        );
        let z0 = func.emit(list_init_bb, IrType::Int64, IrOp::ConstInt(0));
        func.emit(list_init_bb, IrType::Dyn, IrOp::StoreLocal(idx_loc, z0));
        let f_true = func.emit(list_init_bb, IrType::Bool, IrOp::ConstBool(true));
        func.emit(
            list_init_bb,
            IrType::Dyn,
            IrOp::StoreLocal(is_list_loc, f_true),
        );
        func.terminate(list_init_bb, Terminator::jump(site.hdr_bb));

        // Slow non-list iterator init (reuses original `GetIter` + `store_bb`).
        let f_false = func.emit(slow_iter_bb, IrType::Bool, IrOp::ConstBool(false));
        func.emit(
            slow_iter_bb,
            IrType::Dyn,
            IrOp::StoreLocal(is_list_loc, f_false),
        );
        func.blocks[slow_iter_bb.index()]
            .insts
            .extend(orig_gi_insts);
        func.blocks[slow_iter_bb.index()].terminator = orig_gi_term;
        let _ = (
            site.gi_exc_bb,
            site.store_bb,
            site.iter_loc,
            site.next_exc_bb,
        );

        // Header dispatch: `is_list_loc ? fast_hdr_bb : slow_hdr_bb`.
        let fl = func.emit(site.hdr_bb, IrType::Bool, IrOp::LoadLocal(is_list_loc));
        func.terminate(
            site.hdr_bb,
            Terminator::branch(fl, fast_hdr_bb, slow_hdr_bb),
        );

        // Fast header: single-lock `ListIterNext(seq, idx)` + inline `IsStopIter(elem)`!
        let ld_seq = func.emit(fast_hdr_bb, IrType::Dyn, IrOp::LoadLocal(seq_loc));
        let ld_idx = func.emit(fast_hdr_bb, IrType::Int64, IrOp::LoadLocal(idx_loc));
        let elem = func.emit(fast_hdr_bb, IrType::Dyn, IrOp::ListIterNext(ld_seq, ld_idx));
        let is_done = func.emit(fast_hdr_bb, IrType::Bool, IrOp::IsStopIter(elem));
        func.terminate(
            fast_hdr_bb,
            Terminator::branch(is_done, site.done_bb, fast_step_bb),
        );

        let step1 = func.emit(fast_step_bb, IrType::Int64, IrOp::ConstInt(1));
        let nxt_i = func.emit(fast_step_bb, IrType::Int64, IrOp::IntAdd(ld_idx, step1));
        func.emit(fast_step_bb, IrType::Dyn, IrOp::StoreLocal(idx_loc, nxt_i));
        func.terminate(fast_step_bb, Terminator::Jump(bridge_body_bb, vec![elem]));

        // Slow header -> original `chk_bb` -> pass `site.orig_item` via SSA block param.
        func.blocks[slow_hdr_bb.index()].insts = orig_hdr_insts;
        func.blocks[slow_hdr_bb.index()].terminator = orig_hdr_term;

        let si_cond = func.blocks[site.chk_bb.index()].insts[0].result;
        func.terminate(
            site.chk_bb,
            Terminator::Branch {
                cond: si_cond,
                then_bb: site.done_bb,
                then_args: Vec::new(),
                else_bb: bridge_body_bb,
                else_args: vec![site.orig_item],
            },
        );

        // Bridge into original `body_bb` via SSA block parameter (zero extra `StoreLocal` RC!).
        let bridged_item = func.add_block_param(bridge_body_bb, IrType::Dyn);
        func.terminate(bridge_body_bb, Terminator::jump(site.body_bb));

        for (bi, bb) in func.blocks.iter_mut().enumerate() {
            let bid = BlockId(bi as u32);
            if bid == site.chk_bb {
                continue;
            }
            for inst in &mut bb.insts {
                visit_op_uses_mut(&mut inst.op, |u| {
                    if *u == site.orig_item {
                        *u = bridged_item;
                    }
                });
            }
            bb.terminator
                .rewrite_uses(|u| if u == site.orig_item { bridged_item } else { u });
        }
    }

    // Apply SROA `MakeList`/`MakeTuple` replacements in descending `(bb, idx)` order so indices stay valid.
    pending_sroa_inserts.sort_by_key(|a| std::cmp::Reverse((a.0.0, a.1)));
    for (make_bb, make_idx, pairs) in pending_sroa_inserts {
        if make_idx < func.blocks[make_bb.index()].insts.len() {
            func.blocks[make_bb.index()].insts[make_idx].op = IrOp::ConstNone;
            let mut stores = Vec::with_capacity(pairs.len());
            for (el_loc, ev) in pairs {
                let r = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                stores.push(IrInst {
                    result: r,
                    ty: IrType::Dyn,
                    op: IrOp::StoreLocal(el_loc, ev),
                });
            }
            func.blocks[make_bb.index()]
                .insts
                .splice((make_idx + 1)..(make_idx + 1), stores);
        }
    }

    true
}
