//! Extended container SROA, closure cell unboxing, and identical-return branch folding
//! (`--fcontainer-sroa`).
//!
//! 1. Scalar-replaces reads (`UnpackGet`, constant `GetItem`, `SeqLen`, `FastLen`, `IsSequence`,
//!    `DynTruthy`, `UnpackSlice`) of immutable `MakeTuple` and provably non-mutated `MakeList`
//!    literals — even across blocks with SSA block parameters or pending dead `StoreGlobal`s.
//! 2. Unboxes non-mutated closure cells (`MakeCell(v)` -> `LoadCell(c)` becomes `Copy(v)`).
//! 3. Collapses `Branch(_, bb_a, bb_b)` into `Jump(bb_a)` whenever both `bb_a` and `bb_b` are
//!    trivial side-effect-free blocks returning the exact same constant (e.g., `CheckExc` at the
//!    end of `<module>` where both normal and unwind paths execute `return None`).

use pyc_ir::{BlockId, IrFunction, IrModule, IrOp, IrType, Terminator, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::mem2reg::DomTree;

/// Runs extended container SROA and closure cell unboxing across `module`.
pub fn sroa_containers_and_cells(module: &mut IrModule, is_closed_main: bool) -> bool {
    if module.uses_tracing || module.trace_enabled {
        return false;
    }

    // Collect global names that are still loaded anywhere in the module so a `MakeList` stored
    // into a live global is treated conservatively as potentially mutated.
    let mut loaded_globals: FxHashSet<String> = FxHashSet::default();
    for func in &module.functions {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrOp::LoadGlobal(name) = &inst.op {
                    loaded_globals.insert(name.clone());
                }
            }
        }
    }

    // Precompute which functions write to their closure env slot `i` (`StoreCell(LoadClosureEnv(i), _)`).
    let fn_mutates_env_slot = compute_fn_mutated_env_slots(module);

    let mut changed = false;
    let entry_id = module.entry;
    for func in &mut module.functions {
        if func.blocks.is_empty() || is_coro_resume(func) {
            continue;
        }
        let allow_dead_global_list = is_closed_main && func.id == entry_id;
        if sroa_func_containers(func, &loaded_globals, allow_dead_global_list) {
            changed = true;
        }
        if unbox_immutable_cells(func, &fn_mutates_env_slot) {
            changed = true;
        }
    }
    changed
}

fn is_coro_resume(func: &IrFunction) -> bool {
    func.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(i.op, IrOp::GenGetState(_) | IrOp::GenSetState(_, _)))
    })
}

fn compute_fn_mutated_env_slots(module: &IrModule) -> Vec<FxHashSet<u32>> {
    let mut out = vec![FxHashSet::default(); module.functions.len()];
    for (fi, func) in module.functions.iter().enumerate() {
        let mut env_slot_of: FxHashMap<ValueId, u32> = FxHashMap::default();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst.op {
                    IrOp::LoadClosureEnv(slot) => {
                        env_slot_of.insert(inst.result, slot);
                    }
                    IrOp::Copy(s) => {
                        if let Some(&slot) = env_slot_of.get(&s) {
                            env_slot_of.insert(inst.result, slot);
                        }
                    }
                    _ => {}
                }
            }
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrOp::StoreCell(cell, _) = inst.op {
                    if let Some(&slot) = env_slot_of.get(&cell) {
                        out[fi].insert(slot);
                    } else {
                        // Conservative: unknown cell store could alias any env slot.
                        for s in 0..func.free_var_count {
                            out[fi].insert(s);
                        }
                    }
                }
            }
        }
    }
    out
}

fn resolve_const_int(mut v: ValueId, defs: &FxHashMap<ValueId, &IrOp>) -> Option<i64> {
    for _ in 0..6 {
        match defs.get(&v).copied()? {
            IrOp::ConstInt(k) => return Some(*k),
            IrOp::ConstBool(b) => return Some(if *b { 1 } else { 0 }),
            IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s) | IrOp::BoxBool(s) => v = *s,
            _ => return None,
        }
    }
    None
}

fn resolve_copy_root(mut v: ValueId, copy_of: &FxHashMap<ValueId, ValueId>) -> ValueId {
    for _ in 0..8 {
        if let Some(&next) = copy_of.get(&v)
            && next != v
        {
            v = next;
        } else {
            break;
        }
    }
    v
}

/// Scalar-replaces reads of `MakeTuple` (always immutable!) and non-mutated `MakeList` values.
fn sroa_func_containers(
    func: &mut IrFunction,
    loaded_globals: &FxHashSet<String>,
    allow_dead_global_list: bool,
) -> bool {
    let dom = DomTree::build(func);
    let mut def_bb: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    let mut copy_of: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut containers: FxHashMap<ValueId, (bool /*is_list*/, Vec<ValueId>)> = FxHashMap::default();

    for bb in &func.blocks {
        for &(pv, _) in &bb.params {
            def_bb.insert(pv, bb.id);
        }
        for inst in &bb.insts {
            def_bb.insert(inst.result, bb.id);
            match &inst.op {
                IrOp::Copy(s) => {
                    copy_of.insert(inst.result, *s);
                }
                IrOp::MakeTuple(elems) if elems.len() <= 16 => {
                    containers.insert(inst.result, (false, elems.clone()));
                }
                IrOp::MakeList(elems) if elems.len() <= 16 => {
                    containers.insert(inst.result, (true, elems.clone()));
                }
                _ => {}
            }
        }
    }
    if containers.is_empty() {
        return false;
    }

    // Track which `MakeList` values may be mutated or escape to unknown code.
    let mut mutated_lists: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let mark_if_list = |v: ValueId, mutated: &mut FxHashSet<ValueId>| {
                let root = resolve_copy_root(v, &copy_of);
                if containers.get(&root).is_some_and(|(is_list, _)| *is_list) {
                    mutated.insert(root);
                }
            };
            match &inst.op {
                IrOp::UnpackGet(_, _)
                | IrOp::UnpackSlice(_, _, _)
                | IrOp::GetItem(_, _)
                | IrOp::SeqLen(_)
                | IrOp::FastLen(_)
                | IrOp::IsSequence(_)
                | IrOp::DynTruthy(_)
                | IrOp::Copy(_) => {}
                IrOp::StoreGlobal(name, val) => {
                    if !allow_dead_global_list || loaded_globals.contains(name) {
                        mark_if_list(*val, &mut mutated_lists);
                    }
                }
                op => {
                    op.for_each_use(|u| mark_if_list(u, &mut mutated_lists));
                }
            }
        }
        bb.terminator.for_each_use(|u| {
            let root = resolve_copy_root(u, &copy_of);
            if containers.get(&root).is_some_and(|(is_list, _)| *is_list) {
                mutated_lists.insert(root);
            }
        });
    }

    // Build const-int lookup for GetItem indexing.
    let mut def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_op.insert(inst.result, inst.op.clone());
        }
    }
    let def_refs: FxHashMap<ValueId, &IrOp> = def_op.iter().map(|(&k, v)| (k, v)).collect();

    let mut rewrites: Vec<(BlockId, usize, IrOp)> = Vec::new();
    for bb in &func.blocks {
        for (idx, inst) in bb.insts.iter().enumerate() {
            let lookup_container = |v: ValueId| -> Option<&Vec<ValueId>> {
                let root = resolve_copy_root(v, &copy_of);
                let (is_list, elems) = containers.get(&root)?;
                if *is_list && mutated_lists.contains(&root) {
                    return None;
                }
                // Verify all element defs dominate this use block.
                if elems
                    .iter()
                    .all(|e| def_bb.get(e).is_some_and(|&dbb| dom.dominates(dbb, bb.id)))
                {
                    Some(elems)
                } else {
                    None
                }
            };

            match &inst.op {
                IrOp::UnpackGet(seq, i) => {
                    if let Some(elems) = lookup_container(*seq) {
                        let len = elems.len() as i64;
                        let r = if *i < 0 { len + *i } else { *i };
                        if r >= 0 && r < len && inst.ty == IrType::Dyn {
                            rewrites.push((bb.id, idx, IrOp::Copy(elems[r as usize])));
                        }
                    }
                }
                IrOp::GetItem(seq, idx_v) => {
                    if let Some(elems) = lookup_container(*seq)
                        && let Some(i) = resolve_const_int(*idx_v, &def_refs)
                    {
                        let len = elems.len() as i64;
                        let r = if i < 0 { len + i } else { i };
                        if r >= 0 && r < len && inst.ty == IrType::Dyn {
                            rewrites.push((bb.id, idx, IrOp::Copy(elems[r as usize])));
                        }
                    }
                }
                IrOp::SeqLen(seq) | IrOp::FastLen(seq) => {
                    if let Some(elems) = lookup_container(*seq)
                        && inst.ty == IrType::Int64
                    {
                        rewrites.push((bb.id, idx, IrOp::ConstInt(elems.len() as i64)));
                    }
                }
                IrOp::IsSequence(seq) => {
                    if lookup_container(*seq).is_some() && inst.ty == IrType::Bool {
                        rewrites.push((bb.id, idx, IrOp::ConstBool(true)));
                    }
                }
                IrOp::DynTruthy(seq) => {
                    if let Some(elems) = lookup_container(*seq)
                        && inst.ty == IrType::Bool
                    {
                        rewrites.push((bb.id, idx, IrOp::ConstBool(!elems.is_empty())));
                    }
                }
                IrOp::UnpackSlice(seq, head, tail) => {
                    if let Some(elems) = lookup_container(*seq)
                        && *head >= 0
                        && *tail >= 0
                        && inst.ty == IrType::Dyn
                    {
                        let h = *head as usize;
                        let t = *tail as usize;
                        if h.saturating_add(t) <= elems.len() {
                            let sliced = elems[h..elems.len() - t].to_vec();
                            rewrites.push((bb.id, idx, IrOp::MakeList(sliced)));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if rewrites.is_empty() {
        return false;
    }
    for (bid, idx, new_op) in rewrites {
        func.blocks[bid.index()].insts[idx].op = new_op;
    }
    true
}

/// Replaces `LoadCell(c)` with `Copy(init_v)` whenever `c = MakeCell(init_v)` is provably
/// immutable across `func` and any closures capturing `c`.
fn unbox_immutable_cells(func: &mut IrFunction, fn_mutates_env_slot: &[FxHashSet<u32>]) -> bool {
    let dom = DomTree::build(func);
    let mut def_bb: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    let mut copy_of: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut cells: FxHashMap<ValueId, ValueId> = FxHashMap::default();

    for bb in &func.blocks {
        for &(pv, _) in &bb.params {
            def_bb.insert(pv, bb.id);
        }
        for inst in &bb.insts {
            def_bb.insert(inst.result, bb.id);
            match inst.op {
                IrOp::Copy(s) => {
                    copy_of.insert(inst.result, s);
                }
                IrOp::MakeCell(init) => {
                    cells.insert(inst.result, init);
                }
                _ => {}
            }
        }
    }
    if cells.is_empty() {
        return false;
    }

    let mut mutable_cells: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::LoadCell(_) | IrOp::Copy(_) => {}
                IrOp::StoreCell(c, _) => {
                    let root = resolve_copy_root(*c, &copy_of);
                    if cells.contains_key(&root) {
                        mutable_cells.insert(root);
                    }
                }
                IrOp::MakeFunc {
                    func: target,
                    captures,
                    ..
                } => {
                    let mutated_slots = fn_mutates_env_slot.get(target.index());
                    for (slot, &cap) in captures.iter().enumerate() {
                        let root = resolve_copy_root(cap, &copy_of);
                        if cells.contains_key(&root)
                            && mutated_slots.is_none_or(|s| s.contains(&(slot as u32)))
                        {
                            mutable_cells.insert(root);
                        }
                    }
                }
                op => {
                    op.for_each_use(|u| {
                        let root = resolve_copy_root(u, &copy_of);
                        if cells.contains_key(&root) {
                            mutable_cells.insert(root);
                        }
                    });
                }
            }
        }
        bb.terminator.for_each_use(|u| {
            let root = resolve_copy_root(u, &copy_of);
            if cells.contains_key(&root) {
                mutable_cells.insert(root);
            }
        });
    }

    let mut changed = false;
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if let IrOp::LoadCell(c) = inst.op {
                let root = resolve_copy_root(c, &copy_of);
                if !mutable_cells.contains(&root)
                    && let Some(&init) = cells.get(&root)
                    && def_bb
                        .get(&init)
                        .is_some_and(|&dbb| dom.dominates(dbb, bb.id))
                {
                    inst.op = IrOp::Copy(init);
                    changed = true;
                }
            }
        }
    }
    changed
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum TrivialRetVal {
    None,
    Int(i64),
    Bool(bool),
    FloatBits(u64),
}

fn classify_trivial_return_block(
    func: &IrFunction,
    bid: BlockId,
    global_defs: &FxHashMap<ValueId, &IrOp>,
) -> Option<TrivialRetVal> {
    let bb = func.blocks.get(bid.index())?;
    if !bb.params.is_empty() {
        return None;
    }
    for inst in &bb.insts {
        if !matches!(
            inst.op,
            IrOp::ConstNone
                | IrOp::ConstInt(_)
                | IrOp::ConstBool(_)
                | IrOp::ConstFloat(_)
                | IrOp::BoxInt(_)
                | IrOp::BoxBool(_)
                | IrOp::BoxFloat(_)
                | IrOp::Copy(_)
        ) {
            return None;
        }
    }
    let Terminator::Return(mut v) = bb.terminator else {
        return None;
    };
    for _ in 0..6 {
        match global_defs.get(&v).copied()? {
            IrOp::ConstNone => return Some(TrivialRetVal::None),
            IrOp::ConstInt(k) => return Some(TrivialRetVal::Int(*k)),
            IrOp::ConstBool(b) => return Some(TrivialRetVal::Bool(*b)),
            IrOp::ConstFloat(f) => return Some(TrivialRetVal::FloatBits(f.to_bits())),
            IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::BoxBool(s) | IrOp::BoxFloat(s) => v = *s,
            _ => return None,
        }
    }
    None
}

/// Collapses `Branch { then_bb, else_bb }` -> `Jump(then_bb)` whenever both targets are trivial
/// side-effect-free blocks returning the exact same constant value (e.g., `CheckExc` right before
/// module exit where both normal and unwind paths execute `return None`).
pub fn collapse_identical_return_branches(module: &mut IrModule) -> bool {
    let mut any_changed = false;
    for func in &mut module.functions {
        if func.blocks.is_empty() {
            continue;
        }
        let mut defs: FxHashMap<ValueId, IrOp> = FxHashMap::default();
        for bb in &func.blocks {
            for inst in &bb.insts {
                defs.insert(inst.result, inst.op.clone());
            }
        }
        let def_refs: FxHashMap<ValueId, &IrOp> = defs.iter().map(|(&k, v)| (k, v)).collect();

        let mut rewrites: Vec<(usize, BlockId)> = Vec::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            if let Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } = &bb.terminator
                && *then_bb != *else_bb
                && then_args.is_empty()
                && else_args.is_empty()
                && let Some(rt1) = classify_trivial_return_block(func, *then_bb, &def_refs)
                && let Some(rt2) = classify_trivial_return_block(func, *else_bb, &def_refs)
                && rt1 == rt2
            {
                rewrites.push((bi, *then_bb));
            }
        }
        if !rewrites.is_empty() {
            for (bi, target) in rewrites {
                func.blocks[bi].terminator = Terminator::jump(target);
            }
            any_changed = true;
        }
    }
    any_changed
}
