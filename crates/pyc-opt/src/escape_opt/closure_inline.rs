//! Local closure inlining and read-only cell elimination.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BlockId, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, Terminator, ValueId,
};

use crate::passes::visit_op_uses_mut;

use super::{MAX_CLOSURE_INLINE_BLOCKS, MAX_CLOSURE_INLINE_INSTS, is_escape_eligible_func};

pub(super) fn inline_closures_module(module: &mut IrModule) -> bool {
    let fns_snapshot = module.functions.clone();
    let entry_id = module.entry;
    let mut changed = false;

    for idx in 0..module.functions.len() {
        if module.functions[idx].id == entry_id || !is_escape_eligible_func(&module.functions[idx])
        {
            continue;
        }
        if inline_local_closures_in_fn(&mut module.functions[idx], &fns_snapshot) {
            changed = true;
        }
    }
    changed
}

fn is_inlineable_closure_callee(callee: &IrFunction, caller_id: FuncId) -> bool {
    if callee.id == caller_id
        || callee.blocks.is_empty()
        || callee.blocks.len() > MAX_CLOSURE_INLINE_BLOCKS
        || callee.has_vararg
        || callee.has_kwarg
        || callee.kwonly_count != 0
        || callee.return_type != IrType::Dyn
        || callee.frame_layout.is_some()
        || callee.no_inline
    {
        return false;
    }
    if callee.blocks.iter().any(|bb| !bb.params.is_empty()) {
        return false;
    }
    let total_insts: usize = callee.blocks.iter().map(|b| b.insts.len()).sum();
    if total_insts > MAX_CLOSURE_INLINE_INSTS {
        return false;
    }
    for bb in &callee.blocks {
        for inst in &bb.insts {
            if matches!(
                inst.op,
                IrOp::MakeGenerator { .. }
                    | IrOp::GenGetState(_)
                    | IrOp::GenSetState(_, _)
                    | IrOp::GenSuspend { .. }
                    | IrOp::FrameSetLocal(_, _)
                    | IrOp::PrepareClass { .. }
                    | IrOp::MakeClass { .. }
                    | IrOp::MakeFunc { .. }
            ) {
                return false;
            }
            // Reject direct self-recursion.
            if let IrOp::CallDirect { func, .. } = inst.op
                && func == callee.id
            {
                return false;
            }
            // Reject recursive call by name via LoadGlobal or LoadClosureEnv self-call.
            if let IrOp::LoadGlobal(ref g) = inst.op
                && g == &callee.name
            {
                return false;
            }
        }
    }
    true
}

fn inline_local_closures_in_fn(func: &mut IrFunction, all_fns: &[IrFunction]) -> bool {
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut store_counts: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut load_of_loc: FxHashMap<ValueId, LocalId> = FxHashMap::default();

    struct ClosureCandidate {
        make_val: ValueId,
        make_bb: BlockId,
        callee_id: FuncId,
        captures: Vec<ValueId>,
    }

    let mut make_funcs: FxHashMap<ValueId, (BlockId, FuncId, Vec<ValueId>)> = FxHashMap::default();
    let mut loc_to_make: FxHashMap<LocalId, ValueId> = FxHashMap::default();
    let mut meta_setattr_uses: FxHashMap<ValueId, u32> = FxHashMap::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
            match &inst.op {
                IrOp::MakeFunc {
                    func: fid,
                    captures,
                    defaults,
                    kw_defaults,
                    kwonly_count,
                    has_vararg,
                    has_kwarg,
                    ..
                } if defaults.is_empty()
                    && kw_defaults.is_empty()
                    && *kwonly_count == 0
                    && !*has_vararg
                    && !*has_kwarg =>
                {
                    make_funcs.insert(inst.result, (bb.id, *fid, captures.clone()));
                }
                IrOp::SetAttr(obj, attr, _)
                    if matches!(
                        attr.as_str(),
                        "__qualname__" | "__doc__" | "__annotations__"
                    ) =>
                {
                    *meta_setattr_uses.entry(*obj).or_insert(0) += 1;
                }
                IrOp::StoreLocal(loc, val) => {
                    *store_counts.entry(*loc).or_insert(0) += 1;
                    loc_to_make.insert(*loc, *val);
                }
                IrOp::LoadLocal(loc) => {
                    load_of_loc.insert(inst.result, *loc);
                }
                _ => {}
            }
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
    }

    let mut candidates: FxHashMap<LocalId, ClosureCandidate> = FxHashMap::default();
    for (loc, cnt) in store_counts {
        if cnt != 1 {
            continue;
        }
        if !func
            .locals
            .get(loc.index())
            .is_some_and(|d| !d.is_cell && d.ty == IrType::Dyn)
        {
            continue;
        }
        let Some(&make_val) = loc_to_make.get(&loc) else {
            continue;
        };
        let allowed_uses = 1 + meta_setattr_uses.get(&make_val).copied().unwrap_or(0);
        if use_counts.get(&make_val).copied().unwrap_or(0) != allowed_uses {
            continue;
        }
        let Some((make_bb, callee_id, captures)) = make_funcs.get(&make_val) else {
            continue;
        };
        // Require `MakeFunc` in entry block `bb0` so every captured value trivially dominates all calls.
        if *make_bb != BlockId(0) {
            continue;
        }
        let Some(callee) = all_fns.get(callee_id.index()) else {
            continue;
        };
        if !is_inlineable_closure_callee(callee, func.id) {
            continue;
        }
        if callee.free_var_count as usize != captures.len() {
            continue;
        }
        candidates.insert(
            loc,
            ClosureCandidate {
                make_val,
                make_bb: *make_bb,
                callee_id: *callee_id,
                captures: captures.clone(),
            },
        );
    }
    if candidates.is_empty() {
        return false;
    }

    // Verify every LoadLocal of a candidate local ONLY feeds a direct-arity CallDyn with CheckExc.
    let mut disqualified: FxHashSet<LocalId> = FxHashSet::default();
    let mut call_sites: Vec<(LocalId, BlockId, usize, Vec<ValueId>, BlockId, BlockId)> = Vec::new();

    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            let mut safe_callee: Option<ValueId> = None;
            if let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } = &inst.op
                && kw_names.is_empty()
                && let Some(&loc) = load_of_loc.get(callee)
                && let Some(cand) = candidates.get(&loc)
                && args.len() == all_fns[cand.callee_id.index()].param_types.len()
                && ii + 2 == bb.insts.len()
                && matches!(bb.insts[ii + 1].op, IrOp::CheckExc)
                && let Terminator::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } = &bb.terminator
                && *cond == bb.insts[ii + 1].result
                && then_args.is_empty()
                && else_args.is_empty()
            {
                safe_callee = Some(*callee);
                call_sites.push((loc, bb.id, ii, args.clone(), *then_bb, *else_bb));
            }
            inst.op.for_each_use(|u| {
                if let Some(&loc) = load_of_loc.get(&u)
                    && candidates.contains_key(&loc)
                    && safe_callee != Some(u)
                {
                    disqualified.insert(loc);
                }
            });
        }
        bb.terminator.for_each_use(|u| {
            if let Some(&loc) = load_of_loc.get(&u)
                && candidates.contains_key(&loc)
            {
                disqualified.insert(loc);
            }
        });
    }

    candidates.retain(|loc, _| !disqualified.contains(loc));
    call_sites.retain(|(loc, _, _, _, _, _)| candidates.contains_key(loc));
    if call_sites.is_empty() {
        return false;
    }

    // Inline each call site.
    for (loc, call_bb, call_idx, args, exc_bb, cont_bb) in &call_sites {
        let cand = &candidates[loc];
        let callee = &all_fns[cand.callee_id.index()];
        let _ = cand.make_bb;
        inline_closure_call_site(
            func,
            callee,
            &cand.captures,
            *call_bb,
            *call_idx,
            args,
            *exc_bb,
            *cont_bb,
        );
    }

    // Remove dead MakeFunc / metadata SetAttr / StoreLocal / LoadLocal for all completely-inlined closure locals.
    let dead_makes: FxHashSet<ValueId> = candidates.values().map(|c| c.make_val).collect();
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if dead_makes.contains(&inst.result) {
                inst.op = IrOp::ConstNone;
                continue;
            }
            match &inst.op {
                IrOp::SetAttr(obj, _, _) if dead_makes.contains(obj) => {
                    inst.op = IrOp::ConstNone;
                }
                IrOp::StoreLocal(loc, _) | IrOp::LoadLocal(loc) if candidates.contains_key(loc) => {
                    inst.op = IrOp::ConstNone;
                }
                _ => {}
            }
        }
    }

    // Bonus: eliminate read-only `MakeCell` locals whose cell is never mutated via `StoreCell`
    // and never escapes (after closure inlining!).
    eliminate_readonly_cells(func);

    true
}

#[allow(clippy::too_many_arguments)]
fn inline_closure_call_site(
    caller: &mut IrFunction,
    callee: &IrFunction,
    captures: &[ValueId],
    call_bb: BlockId,
    call_idx: usize,
    args: &[ValueId],
    exc_bb: BlockId,
    cont_bb: BlockId,
) {
    let orig_res = caller.blocks[call_bb.index()].insts[call_idx].result;
    caller.blocks[call_bb.index()].insts.truncate(call_idx);

    let ret_tag = caller.locals.len();
    let ret_loc = caller.new_local(
        format!("__clos_ret_{ret_tag}"),
        IrType::Dyn,
        None,
        false,
        false,
    );

    let mut loc_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for l in &callee.locals {
        let nl = caller.new_local(
            format!("__clos_{}_{}", callee.name, l.name),
            l.ty,
            None,
            l.is_cell,
            false,
        );
        loc_map.insert(l.id, nl);
    }

    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for bb in &callee.blocks {
        bb_map.insert(bb.id, caller.new_block());
    }
    let join_bb = caller.new_block();

    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            let nv = ValueId(caller.next_value);
            caller.next_value = caller.next_value.saturating_add(1);
            val_map.insert(inst.result, nv);
        }
    }

    let map_v = |v: ValueId| val_map.get(&v).copied().unwrap_or(v);

    for bb in &callee.blocks {
        let new_bb = bb_map[&bb.id];
        let mut new_insts = Vec::with_capacity(bb.insts.len() + 2);
        for inst in &bb.insts {
            let new_res = val_map[&inst.result];
            let new_op = match &inst.op {
                IrOp::Param(idx) => IrOp::Copy(args[*idx as usize]),
                IrOp::LoadClosureEnv(idx) => IrOp::Copy(captures[*idx as usize]),
                IrOp::LoadLocal(l) => IrOp::LoadLocal(loc_map[l]),
                IrOp::StoreLocal(l, v) => IrOp::StoreLocal(loc_map[l], map_v(*v)),
                other => {
                    let mut cloned = other.clone();
                    visit_op_uses_mut(&mut cloned, |u| *u = map_v(*u));
                    cloned
                }
            };
            new_insts.push(IrInst {
                result: new_res,
                ty: inst.ty,
                op: new_op,
            });
        }
        let term = match &bb.terminator {
            Terminator::Jump(t, _) => Terminator::jump(bb_map[t]),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => Terminator::branch(map_v(*cond), bb_map[then_bb], bb_map[else_bb]),
            Terminator::Return(rv) => {
                let st_id = ValueId(caller.next_value);
                caller.next_value = caller.next_value.saturating_add(1);
                new_insts.push(IrInst {
                    result: st_id,
                    ty: IrType::Dyn,
                    op: IrOp::StoreLocal(ret_loc, map_v(*rv)),
                });
                Terminator::jump(join_bb)
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };
        caller.blocks[new_bb.index()].insts = new_insts;
        caller.blocks[new_bb.index()].terminator = term;
    }

    caller.terminate(call_bb, Terminator::jump(bb_map[&BlockId(0)]));

    // Join block loads return value and checks for any exception raised inside the inlined closure.
    caller.blocks[join_bb.index()].insts.push(IrInst {
        result: orig_res,
        ty: IrType::Dyn,
        op: IrOp::LoadLocal(ret_loc),
    });
    let exc = caller.emit(join_bb, IrType::Bool, IrOp::CheckExc);
    caller.terminate(join_bb, Terminator::branch(exc, exc_bb, cont_bb));
}

/// Replaces single-store read-only `MakeCell(init)` locals whose cell is never mutated via
/// `StoreCell` and never escapes (after closure inlining) with direct copies of `init`.
fn eliminate_readonly_cells(func: &mut IrFunction) {
    let mut cell_init: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut cell_loc_store_count: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut cell_loc_val: FxHashMap<LocalId, ValueId> = FxHashMap::default();
    let mut load_of_loc: FxHashMap<ValueId, LocalId> = FxHashMap::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::MakeCell(init) => {
                    cell_init.insert(inst.result, init);
                }
                IrOp::StoreLocal(loc, val) => {
                    *cell_loc_store_count.entry(loc).or_insert(0) += 1;
                    cell_loc_val.insert(loc, val);
                }
                IrOp::LoadLocal(loc) => {
                    load_of_loc.insert(inst.result, loc);
                }
                _ => {}
            }
        }
    }

    // Track single-definition `MakeCell(init)` values (either used directly or via a single-store local).
    let mut val_to_init: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (&cell_v, &init_v) in &cell_init {
        val_to_init.insert(cell_v, init_v);
    }
    for (loc, cnt) in &cell_loc_store_count {
        if *cnt == 1
            && let Some(&cv) = cell_loc_val.get(loc)
            && let Some(&init_v) = cell_init.get(&cv)
        {
            for (&ld_v, &l) in &load_of_loc {
                if l == *loc {
                    val_to_init.insert(ld_v, init_v);
                }
            }
        }
    }
    if val_to_init.is_empty() {
        return;
    }

    // Check if any cell value escapes or is written via StoreCell.
    let mut escaped_inits: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let mut safe_u: Option<ValueId> = None;
            match inst.op {
                IrOp::LoadCell(c) | IrOp::Copy(c) if val_to_init.contains_key(&c) => {
                    safe_u = Some(c);
                }
                IrOp::StoreLocal(loc, c)
                    if cell_loc_store_count.get(&loc).copied().unwrap_or(0) == 1
                        && cell_init.contains_key(&c) =>
                {
                    safe_u = Some(c);
                }
                _ => {}
            }
            inst.op.for_each_use(|u| {
                if let Some(&init_v) = val_to_init.get(&u)
                    && safe_u != Some(u)
                {
                    escaped_inits.insert(init_v);
                }
            });
        }
        bb.terminator.for_each_use(|u| {
            if let Some(&init_v) = val_to_init.get(&u) {
                escaped_inits.insert(init_v);
            }
        });
    }

    val_to_init.retain(|_, init_v| !escaped_inits.contains(init_v));
    if val_to_init.is_empty() {
        return;
    }

    // Rewrite `LoadCell(c)` -> `Copy(init_v)` (when `Copy` chains to a cell, propagate once).
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if let IrOp::Copy(s) = inst.op
                && let Some(&init_v) = val_to_init.get(&s)
            {
                val_to_init.insert(inst.result, init_v);
            }
        }
    }
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if let IrOp::LoadCell(c) = inst.op
                && let Some(&init_v) = val_to_init.get(&c)
            {
                inst.op = IrOp::Copy(init_v);
            }
        }
    }
}

// =========================================================================
// 3. Non-Escaping Generator & `sum(gen)` Pipeline Fusion
// =========================================================================
