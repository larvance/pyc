//! Non-escaping SSA tuple, local tuple, and fixed-size local list scalar replacement.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{IrFunction, IrInst, IrOp, IrType, LocalId, ValueId};

use super::MAX_SROA_ELEMS;

fn resolve_const_index(
    idx_val: ValueId,
    defs: &FxHashMap<ValueId, IrOp>,
    len: usize,
) -> Option<usize> {
    let mut cur = idx_val;
    for _ in 0..4 {
        match defs.get(&cur) {
            Some(IrOp::ConstInt(k)) => {
                let ilen = len as i64;
                let eff = if *k < 0 { *k + ilen } else { *k };
                if eff >= 0 && eff < ilen {
                    return Some(eff as usize);
                }
                return None;
            }
            Some(IrOp::BoxInt(inner) | IrOp::Copy(inner)) => cur = *inner,
            _ => return None,
        }
    }
    None
}

pub(super) fn eliminate_tuples_and_lists(func: &mut IrFunction) -> bool {
    let mut changed = false;
    // Fixed point (up to 3 rounds so nested non-escaping tuples collapse too).
    for _ in 0..3 {
        let mut round_changed = false;
        if eliminate_ssa_tuples(func) {
            round_changed = true;
        }
        if eliminate_local_tuples(func) {
            round_changed = true;
        }
        if eliminate_local_fixed_lists(func) {
            round_changed = true;
        }
        if !round_changed {
            break;
        }
        changed = true;
    }
    changed
}

/// Replaces direct SSA `t = MakeTuple([e0..ek])` values whose every use is `UnpackGet`,
/// constant-index `GetItem`, `SeqLen`, or `DynTruthy`.
fn eliminate_ssa_tuples(func: &mut IrFunction) -> bool {
    let mut defs: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut tuples: FxHashMap<ValueId, Vec<ValueId>> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, inst.op.clone());
            if let IrOp::MakeTuple(elems) = &inst.op
                && elems.len() <= MAX_SROA_ELEMS
            {
                tuples.insert(inst.result, elems.clone());
            }
        }
    }
    if tuples.is_empty() {
        return false;
    }

    let mut escaped: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let mut safe_targets: FxHashSet<ValueId> = FxHashSet::default();
            match &inst.op {
                IrOp::UnpackGet(t, idx) => {
                    if let Some(elems) = tuples.get(t)
                        && *idx >= 0
                        && (*idx as usize) < elems.len()
                    {
                        safe_targets.insert(*t);
                    }
                }
                IrOp::GetItem(t, idx_v) => {
                    if let Some(elems) = tuples.get(t)
                        && resolve_const_index(*idx_v, &defs, elems.len()).is_some()
                    {
                        safe_targets.insert(*t);
                    }
                }
                IrOp::SeqLen(t) | IrOp::DynTruthy(t) if tuples.contains_key(t) => {
                    safe_targets.insert(*t);
                }
                _ => {}
            }
            inst.op.for_each_use(|u| {
                if tuples.contains_key(&u) && !safe_targets.contains(&u) {
                    escaped.insert(u);
                }
            });
        }
        bb.terminator.for_each_use(|u| {
            if tuples.contains_key(&u) {
                escaped.insert(u);
            }
        });
    }

    let live_tuples: FxHashMap<ValueId, Vec<ValueId>> = tuples
        .into_iter()
        .filter(|(v, _)| !escaped.contains(v))
        .collect();
    if live_tuples.is_empty() {
        return false;
    }

    let mut changed = false;
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if live_tuples.contains_key(&inst.result) {
                inst.op = IrOp::ConstNone;
                changed = true;
                continue;
            }
            match &inst.op {
                IrOp::UnpackGet(t, idx) => {
                    if let Some(elems) = live_tuples.get(t)
                        && *idx >= 0
                        && (*idx as usize) < elems.len()
                    {
                        inst.op = IrOp::Copy(elems[*idx as usize]);
                        changed = true;
                    }
                }
                IrOp::GetItem(t, idx_v) => {
                    if let Some(elems) = live_tuples.get(t)
                        && let Some(eff) = resolve_const_index(*idx_v, &defs, elems.len())
                    {
                        inst.op = IrOp::Copy(elems[eff]);
                        changed = true;
                    }
                }
                IrOp::SeqLen(t) => {
                    if let Some(elems) = live_tuples.get(t) {
                        inst.op = IrOp::ConstInt(elems.len() as i64);
                        changed = true;
                    }
                }
                IrOp::DynTruthy(t) => {
                    if let Some(elems) = live_tuples.get(t) {
                        inst.op = IrOp::ConstBool(!elems.is_empty());
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }
    changed
}

/// Replaces non-cell `Dyn` locals whose every store is a `MakeTuple` of identical length `k <= 8`
/// and whose every load only flows into `UnpackGet`, constant-index `GetItem`, `SeqLen`, or
/// `DynTruthy` with `k` scalar locals.
fn eliminate_local_tuples(func: &mut IrFunction) -> bool {
    let mut defs: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, inst.op.clone());
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
    }

    // Track per-local tuple arity across all StoreLocal ops.
    let mut loc_arity: FxHashMap<LocalId, Option<usize>> = FxHashMap::default();
    let mut load_of_loc: FxHashMap<ValueId, LocalId> = FxHashMap::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::StoreLocal(loc, val) => {
                    let entry = loc_arity.entry(loc).or_insert(None);
                    if let Some(IrOp::MakeTuple(elems)) = defs.get(&val)
                        && !elems.is_empty()
                        && elems.len() <= MAX_SROA_ELEMS
                        && use_counts.get(&val).copied().unwrap_or(0) == 1
                    {
                        match *entry {
                            None => *entry = Some(elems.len()),
                            Some(k) if k == elems.len() => {}
                            _ => *entry = Some(usize::MAX),
                        }
                    } else {
                        *entry = Some(usize::MAX);
                    }
                }
                IrOp::LoadLocal(loc) => {
                    load_of_loc.insert(inst.result, loc);
                }
                _ => {}
            }
        }
    }

    // Filter to non-cell Dyn locals with valid uniform tuple arity.
    let mut candidate_arity: FxHashMap<LocalId, usize> = FxHashMap::default();
    for (loc, ar) in loc_arity {
        if let Some(k) = ar
            && (1..=MAX_SROA_ELEMS).contains(&k)
            && func
                .locals
                .get(loc.index())
                .is_some_and(|d| !d.is_cell && d.ty == IrType::Dyn)
        {
            candidate_arity.insert(loc, k);
        }
    }
    if candidate_arity.is_empty() {
        return false;
    }

    // Verify no LoadLocal result of a candidate escapes.
    let mut disqualified: FxHashSet<LocalId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let mut safe_loads: FxHashSet<ValueId> = FxHashSet::default();
            match &inst.op {
                IrOp::UnpackGet(v, idx) => {
                    if let Some(&loc) = load_of_loc.get(v)
                        && let Some(&k) = candidate_arity.get(&loc)
                        && *idx >= 0
                        && (*idx as usize) < k
                    {
                        safe_loads.insert(*v);
                    }
                }
                IrOp::GetItem(v, idx_v) => {
                    if let Some(&loc) = load_of_loc.get(v)
                        && let Some(&k) = candidate_arity.get(&loc)
                        && resolve_const_index(*idx_v, &defs, k).is_some()
                    {
                        safe_loads.insert(*v);
                    }
                }
                IrOp::SeqLen(v) | IrOp::DynTruthy(v) => {
                    if let Some(&loc) = load_of_loc.get(v)
                        && candidate_arity.contains_key(&loc)
                    {
                        safe_loads.insert(*v);
                    }
                }
                _ => {}
            }
            inst.op.for_each_use(|u| {
                if let Some(&loc) = load_of_loc.get(&u)
                    && candidate_arity.contains_key(&loc)
                    && !safe_loads.contains(&u)
                {
                    disqualified.insert(loc);
                }
            });
        }
        bb.terminator.for_each_use(|u| {
            if let Some(&loc) = load_of_loc.get(&u)
                && candidate_arity.contains_key(&loc)
            {
                disqualified.insert(loc);
            }
        });
    }

    candidate_arity.retain(|loc, _| !disqualified.contains(loc));
    if candidate_arity.is_empty() {
        return false;
    }

    // Allocate scalar replacement locals for each surviving tuple local.
    let mut slot_map: FxHashMap<LocalId, Vec<LocalId>> = FxHashMap::default();
    let mut locs_sorted: Vec<(LocalId, usize)> = candidate_arity.into_iter().collect();
    locs_sorted.sort_by_key(|(l, _)| l.0);
    for (loc, k) in locs_sorted {
        let base_name = func.locals[loc.index()].name.clone();
        let mut slots = Vec::with_capacity(k);
        for i in 0..k {
            let sl = func.new_local(
                format!("__tup_{base_name}_{i}"),
                IrType::Dyn,
                None,
                false,
                false,
            );
            slots.push(sl);
        }
        slot_map.insert(loc, slots);
    }

    // Collect `MakeTuple` value IDs that will be scalar-replaced so we clear them.
    let mut replaced_tuple_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op
                && slot_map.contains_key(&loc)
            {
                replaced_tuple_vals.insert(val);
            }
        }
    }

    // Rewrite blocks.
    for bb in &mut func.blocks {
        let old = std::mem::take(&mut bb.insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for inst in old {
            if replaced_tuple_vals.contains(&inst.result) {
                out.push(IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: IrOp::ConstNone,
                });
                continue;
            }
            match inst.op {
                IrOp::StoreLocal(loc, val) if slot_map.contains_key(&loc) => {
                    if let Some(IrOp::MakeTuple(elems)) = defs.get(&val) {
                        let slots = &slot_map[&loc];
                        for (&sl, &ev) in slots.iter().zip(elems.iter()) {
                            let sid = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            out.push(IrInst {
                                result: sid,
                                ty: IrType::Dyn,
                                op: IrOp::StoreLocal(sl, ev),
                            });
                        }
                    }
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Dyn,
                        op: IrOp::ConstNone,
                    });
                }
                IrOp::LoadLocal(loc) if slot_map.contains_key(&loc) => {
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Dyn,
                        op: IrOp::ConstNone,
                    });
                }
                IrOp::UnpackGet(v, idx)
                    if load_of_loc
                        .get(&v)
                        .is_some_and(|l| slot_map.contains_key(l)) =>
                {
                    let loc = load_of_loc[&v];
                    let sl = slot_map[&loc][idx as usize];
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Dyn,
                        op: IrOp::LoadLocal(sl),
                    });
                }
                IrOp::GetItem(v, idx_v)
                    if load_of_loc
                        .get(&v)
                        .is_some_and(|l| slot_map.contains_key(l)) =>
                {
                    let loc = load_of_loc[&v];
                    let slots = &slot_map[&loc];
                    if let Some(eff) = resolve_const_index(idx_v, &defs, slots.len()) {
                        out.push(IrInst {
                            result: inst.result,
                            ty: IrType::Dyn,
                            op: IrOp::LoadLocal(slots[eff]),
                        });
                    } else {
                        out.push(inst);
                    }
                }
                IrOp::SeqLen(v)
                    if load_of_loc
                        .get(&v)
                        .is_some_and(|l| slot_map.contains_key(l)) =>
                {
                    let loc = load_of_loc[&v];
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Int64,
                        op: IrOp::ConstInt(slot_map[&loc].len() as i64),
                    });
                }
                IrOp::DynTruthy(v)
                    if load_of_loc
                        .get(&v)
                        .is_some_and(|l| slot_map.contains_key(l)) =>
                {
                    let loc = load_of_loc[&v];
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Bool,
                        op: IrOp::ConstBool(!slot_map[&loc].is_empty()),
                    });
                }
                _ => out.push(inst),
            }
        }
        bb.insts = out;
    }

    true
}

/// Replaces single-store non-escaping small fixed-size lists (`buf = [e0..ek]`, `k <= 8`) whose
/// only uses are constant-index `GetItem`/`SetItem`, `SeqLen`, and `DynTruthy` with `k` scalar locals.
fn eliminate_local_fixed_lists(func: &mut IrFunction) -> bool {
    let mut defs: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut store_counts: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut store_val: FxHashMap<LocalId, ValueId> = FxHashMap::default();
    let mut load_of_loc: FxHashMap<ValueId, LocalId> = FxHashMap::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, inst.op.clone());
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
            match inst.op {
                IrOp::StoreLocal(loc, val) => {
                    *store_counts.entry(loc).or_insert(0) += 1;
                    store_val.insert(loc, val);
                }
                IrOp::LoadLocal(loc) => {
                    load_of_loc.insert(inst.result, loc);
                }
                _ => {}
            }
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
    }

    let mut candidates: FxHashMap<LocalId, (ValueId, usize)> = FxHashMap::default();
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
        let val = store_val[&loc];
        if use_counts.get(&val).copied().unwrap_or(0) == 1
            && let Some(IrOp::MakeList(elems)) = defs.get(&val)
            && !elems.is_empty()
            && elems.len() <= MAX_SROA_ELEMS
        {
            candidates.insert(loc, (val, elems.len()));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let mut disqualified: FxHashSet<LocalId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let mut safe_loads: FxHashSet<ValueId> = FxHashSet::default();
            match &inst.op {
                IrOp::GetItem(v, idx_v) | IrOp::SetItem(v, idx_v, _) => {
                    if let Some(&loc) = load_of_loc.get(v)
                        && let Some(&(_, k)) = candidates.get(&loc)
                        && resolve_const_index(*idx_v, &defs, k).is_some()
                    {
                        safe_loads.insert(*v);
                    }
                }
                IrOp::SeqLen(v) | IrOp::DynTruthy(v) => {
                    if let Some(&loc) = load_of_loc.get(v)
                        && candidates.contains_key(&loc)
                    {
                        safe_loads.insert(*v);
                    }
                }
                _ => {}
            }
            inst.op.for_each_use(|u| {
                if let Some(&loc) = load_of_loc.get(&u)
                    && candidates.contains_key(&loc)
                    && !safe_loads.contains(&u)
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
    if candidates.is_empty() {
        return false;
    }

    let mut slot_map: FxHashMap<LocalId, Vec<LocalId>> = FxHashMap::default();
    let mut replaced_list_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut sorted: Vec<(LocalId, ValueId, usize)> = candidates
        .into_iter()
        .map(|(l, (v, k))| (l, v, k))
        .collect();
    sorted.sort_by_key(|(l, _, _)| l.0);
    for (loc, list_val, k) in sorted {
        replaced_list_vals.insert(list_val);
        let base_name = func.locals[loc.index()].name.clone();
        let mut slots = Vec::with_capacity(k);
        for i in 0..k {
            slots.push(func.new_local(
                format!("__lst_{base_name}_{i}"),
                IrType::Dyn,
                None,
                false,
                false,
            ));
        }
        slot_map.insert(loc, slots);
    }

    for bb in &mut func.blocks {
        let old = std::mem::take(&mut bb.insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for inst in old {
            if replaced_list_vals.contains(&inst.result) {
                out.push(IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: IrOp::ConstNone,
                });
                continue;
            }
            match inst.op {
                IrOp::StoreLocal(loc, val) if slot_map.contains_key(&loc) => {
                    if let Some(IrOp::MakeList(elems)) = defs.get(&val) {
                        let slots = &slot_map[&loc];
                        for (&sl, &ev) in slots.iter().zip(elems.iter()) {
                            let sid = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            out.push(IrInst {
                                result: sid,
                                ty: IrType::Dyn,
                                op: IrOp::StoreLocal(sl, ev),
                            });
                        }
                    }
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Dyn,
                        op: IrOp::ConstNone,
                    });
                }
                IrOp::LoadLocal(loc) if slot_map.contains_key(&loc) => {
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Dyn,
                        op: IrOp::ConstNone,
                    });
                }
                IrOp::GetItem(v, idx_v)
                    if load_of_loc
                        .get(&v)
                        .is_some_and(|l| slot_map.contains_key(l)) =>
                {
                    let loc = load_of_loc[&v];
                    let slots = &slot_map[&loc];
                    if let Some(eff) = resolve_const_index(idx_v, &defs, slots.len()) {
                        out.push(IrInst {
                            result: inst.result,
                            ty: IrType::Dyn,
                            op: IrOp::LoadLocal(slots[eff]),
                        });
                    } else {
                        out.push(inst);
                    }
                }
                IrOp::SetItem(v, idx_v, nv)
                    if load_of_loc
                        .get(&v)
                        .is_some_and(|l| slot_map.contains_key(l)) =>
                {
                    let loc = load_of_loc[&v];
                    let slots = &slot_map[&loc];
                    if let Some(eff) = resolve_const_index(idx_v, &defs, slots.len()) {
                        out.push(IrInst {
                            result: inst.result,
                            ty: IrType::Dyn,
                            op: IrOp::StoreLocal(slots[eff], nv),
                        });
                    } else {
                        out.push(inst);
                    }
                }
                IrOp::SeqLen(v)
                    if load_of_loc
                        .get(&v)
                        .is_some_and(|l| slot_map.contains_key(l)) =>
                {
                    let loc = load_of_loc[&v];
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Int64,
                        op: IrOp::ConstInt(slot_map[&loc].len() as i64),
                    });
                }
                IrOp::DynTruthy(v)
                    if load_of_loc
                        .get(&v)
                        .is_some_and(|l| slot_map.contains_key(l)) =>
                {
                    let loc = load_of_loc[&v];
                    out.push(IrInst {
                        result: inst.result,
                        ty: IrType::Bool,
                        op: IrOp::ConstBool(!slot_map[&loc].is_empty()),
                    });
                }
                _ => out.push(inst),
            }
        }
        bb.insts = out;
    }

    true
}

// =========================================================================
// 2. Non-Escaping Local Closure / Nested Helper Elimination
// =========================================================================
