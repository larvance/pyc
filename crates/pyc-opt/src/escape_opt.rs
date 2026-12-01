//! Phase 29 Escape Elimination (`escape_opt`):
//! 1. **Non-Escaping Tuple & Small Fixed-List Scalar Replacement:** replaces non-escaping
//!    `MakeTuple`/`MakeList` values (both direct SSA and loop-reassigned locals, len <= 8) with
//!    scalar local slots so `unbox` + `mem2reg` promote them into CPU registers with zero allocation.
//! 2. **Non-Escaping Local Closure Elimination:** inlines non-escaping single-store local helper
//!    functions (`MakeFunc`) directly at their `CallDyn` sites, eliminating `PyFunc` and read-only
//!    `MakeCell` heap allocations.
//! 3. **Non-Escaping Generator & `sum(gen)` Fusion:** desugars unshadowed `sum(gen)` behind
//!    `CheckGlobalEpoch` and fuses non-escaping generator expressions (`MakeGenerator`) and
//!    top-level pure generator factories (`def gen(...): ... yield ...`) directly into their
//!    consumer loops in a fixed-point pass (collapsing multi-stage pipelines like
//!    `sum(f(x) for x in g(n))` with zero `PyObject::Generator` heap allocation).

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId,
    Terminator, ValueId,
};

use crate::passes::visit_op_uses_mut;

const MAX_SROA_ELEMS: usize = 8;
const MAX_CLOSURE_INLINE_INSTS: usize = 80;
const MAX_CLOSURE_INLINE_BLOCKS: usize = 24;
const MAX_GEN_FUSE_INSTS: usize = 160;
const MAX_GEN_FUSE_BLOCKS: usize = 40;

/// Runs all Phase 29 escape-elimination passes across `module`.
pub fn optimize_escapes_module(module: &mut IrModule) -> bool {
    let mut changed = false;

    // 1. Non-escaping generator & `sum(gen)` fusion (runs first so fused bodies expose their
    //    tuples/lists/closures to scalar replacement below!).
    if fuse_generators_module(module) {
        changed = true;
    }

    // 2. Non-escaping local closures (`def helper(...):` called locally without escaping).
    if inline_closures_module(module) {
        changed = true;
    }

    // 3. Non-escaping tuples and small fixed-size lists.
    for func in &mut module.functions {
        if is_escape_eligible_func(func) && eliminate_tuples_and_lists(func) {
            changed = true;
        }
    }

    // 4. Zero-`ListIter` fast path for `for x in list:` loops (guarded by exact built-in `list` tag).
    for func in &mut module.functions {
        if is_escape_eligible_func(func)
            && func.blocks.len() <= 80
            && optimize_list_iter_loops(func)
        {
            changed = true;
        }
    }

    changed
}

fn is_escape_eligible_func(f: &IrFunction) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    if f.param_names.first().map(String::as_str) == Some("__class_dict__") {
        return false;
    }
    if f.blocks.iter().any(|bb| !bb.params.is_empty()) {
        return false;
    }
    // Skip split generator resume state machines.
    for bb in &f.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::GenGetState(_) | IrOp::GenSetState(_, _)) {
                return false;
            }
        }
    }
    true
}

// =========================================================================
// 1. Non-Escaping Tuple & Small Fixed-List Scalar Replacement
// =========================================================================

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

fn eliminate_tuples_and_lists(func: &mut IrFunction) -> bool {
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

fn inline_closures_module(module: &mut IrModule) -> bool {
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

#[derive(Clone, Debug)]
struct GenFactory {
    resume_func: FuncId,
    num_slots: u32,
    param_count: usize,
    /// Maps each `init_args[i]` slot index to parameter index `Param(p)`.
    init_arg_params: Vec<usize>,
}

#[derive(Clone, Debug)]
struct ParsedResume {
    gen_param: ValueId,
    sent_param: ValueId,
    entry_bb: BlockId,
    /// Ordered list of `(state_id, resume_target_bb)` from the state dispatch chain.
    resume_states: Vec<(i64, BlockId)>,
    /// Blocks in the body (reachable from `entry_bb` and all `resume_target_bb`s, excluding dispatch).
    body_blocks: FxHashSet<BlockId>,
}

fn is_global_unshadowed(module: &IrModule, name: &str) -> bool {
    for f in &module.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::StoreGlobal(g, _) | IrOp::DelGlobal(g) if g == name => return false,
                    _ => {}
                }
            }
        }
    }
    true
}

fn discover_gen_factories(module: &IrModule) -> FxHashMap<String, GenFactory> {
    let entry = &module.functions[module.entry.index()];
    let mut make_fns: FxHashMap<ValueId, FuncId> = FxHashMap::default();
    let mut global_stores: FxHashMap<String, u32> = FxHashMap::default();
    let mut deleted: FxHashSet<String> = FxHashSet::default();
    let mut name_to_fid: FxHashMap<String, FuncId> = FxHashMap::default();

    for bb in &entry.blocks {
        for inst in &bb.insts {
            if let IrOp::MakeFunc {
                func,
                captures,
                defaults,
                kw_defaults,
                kwonly_count,
                has_vararg,
                has_kwarg,
                ..
            } = &inst.op
                && captures.is_empty()
                && defaults.is_empty()
                && kw_defaults.is_empty()
                && *kwonly_count == 0
                && !*has_vararg
                && !*has_kwarg
            {
                make_fns.insert(inst.result, *func);
            }
        }
    }

    for f in &module.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::StoreGlobal(name, val) => {
                        *global_stores.entry(name.clone()).or_insert(0) += 1;
                        if f.id == module.entry
                            && let Some(&fid) = make_fns.get(val)
                        {
                            name_to_fid.insert(name.clone(), fid);
                        }
                    }
                    IrOp::DelGlobal(name) => {
                        deleted.insert(name.clone());
                    }
                    _ => {}
                }
            }
        }
    }

    let mut out = FxHashMap::default();
    for (name, fid) in name_to_fid {
        if global_stores.get(&name).copied().unwrap_or(0) != 1 || deleted.contains(&name) {
            continue;
        }
        let factory_fn = &module.functions[fid.index()];
        if factory_fn.blocks.len() != 1 {
            continue;
        }
        let bb = &factory_fn.blocks[0];
        let Terminator::Return(ret_v) = bb.terminator else {
            continue;
        };
        let mut param_map: FxHashMap<ValueId, usize> = FxHashMap::default();
        let mut gen_spec: Option<(FuncId, u32, Vec<usize>)> = None;
        let mut clean = true;
        for inst in &bb.insts {
            match &inst.op {
                IrOp::Param(i) => {
                    param_map.insert(inst.result, *i as usize);
                }
                IrOp::MakeGenerator {
                    resume_func,
                    kind: 0,
                    num_slots,
                    init_args,
                    ..
                } if inst.result == ret_v => {
                    let mut mapped = Vec::with_capacity(init_args.len());
                    for a in init_args {
                        if let Some(&pi) = param_map.get(a) {
                            mapped.push(pi);
                        } else {
                            clean = false;
                            break;
                        }
                    }
                    if clean {
                        gen_spec = Some((*resume_func, *num_slots, mapped));
                    }
                }
                _ => {
                    clean = false;
                    break;
                }
            }
        }
        if clean
            && let Some((resume_func, num_slots, init_arg_params)) = gen_spec
            && let Some(rf) = module.functions.get(resume_func.index())
            && !resume_references_global(rf, &name)
            && parse_resume_func(rf).is_some()
        {
            out.insert(
                name,
                GenFactory {
                    resume_func,
                    num_slots,
                    param_count: factory_fn.param_types.len(),
                    init_arg_params,
                },
            );
        }
    }
    out
}

fn resume_references_global(rf: &IrFunction, name: &str) -> bool {
    for bb in &rf.blocks {
        for inst in &bb.insts {
            if let IrOp::LoadGlobal(g) = &inst.op
                && g == name
            {
                return true;
            }
        }
    }
    false
}

fn parse_resume_func(rf: &IrFunction) -> Option<ParsedResume> {
    if rf.blocks.is_empty() || rf.blocks.len() > MAX_GEN_FUSE_BLOCKS {
        return None;
    }
    if rf.blocks.iter().any(|bb| !bb.params.is_empty()) {
        return None;
    }
    let total_insts: usize = rf.blocks.iter().map(|b| b.insts.len()).sum();
    if total_insts > MAX_GEN_FUSE_INSTS {
        return None;
    }
    if rf.param_types.len() != 2 {
        return None;
    }

    // Parse bb0: Param(0), Param(1), GenGetState(gen), ConstInt(0), IntCmp(Eq, st, 0), Branch(eq, entry, next)
    let bb0 = &rf.blocks[0];
    let mut gen_param: Option<ValueId> = None;
    let mut sent_param: Option<ValueId> = None;
    let mut state_val: Option<ValueId> = None;
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut eq_state_val: FxHashMap<ValueId, i64> = FxHashMap::default();

    for inst in &bb0.insts {
        match inst.op {
            IrOp::Param(0) => gen_param = Some(inst.result),
            IrOp::Param(1) => sent_param = Some(inst.result),
            IrOp::GenGetState(g) if Some(g) == gen_param => state_val = Some(inst.result),
            IrOp::ConstInt(k) => {
                const_ints.insert(inst.result, k);
            }
            IrOp::IntCmp(CmpKind::Eq, a, b) => {
                if Some(a) == state_val
                    && let Some(&k) = const_ints.get(&b)
                {
                    eq_state_val.insert(inst.result, k);
                } else if Some(b) == state_val
                    && let Some(&k) = const_ints.get(&a)
                {
                    eq_state_val.insert(inst.result, k);
                }
            }
            _ => return None,
        }
    }
    let gen_param = gen_param?;
    let sent_param = sent_param?;
    let state_val = state_val?;

    let Terminator::Branch {
        cond,
        then_bb: entry_bb,
        else_bb: mut cur_disp,
        ..
    } = bb0.terminator
    else {
        return None;
    };
    if eq_state_val.get(&cond) != Some(&0) {
        return None;
    }

    // Walk dispatch chain (`state == S_k -> resume_bb_k`, ending at exhausted block).
    let mut dispatch_blocks: FxHashSet<BlockId> = FxHashSet::default();
    dispatch_blocks.insert(BlockId(0));
    let mut resume_states: Vec<(i64, BlockId)> = Vec::new();
    let mut visited_disp = 0usize;
    loop {
        if visited_disp > 16 || !dispatch_blocks.insert(cur_disp) {
            return None;
        }
        visited_disp += 1;
        let db = &rf.blocks[cur_disp.index()];
        // Check if this is the exhausted fallback block (`ConstNone; GenFinish; Return`).
        if matches!(db.terminator, Terminator::Return(_))
            && db
                .insts
                .iter()
                .any(|i| matches!(i.op, IrOp::GenFinish(_, _)))
        {
            break;
        }
        let mut local_consts: FxHashMap<ValueId, i64> = FxHashMap::default();
        let mut local_eq: FxHashMap<ValueId, i64> = FxHashMap::default();
        for inst in &db.insts {
            match inst.op {
                IrOp::ConstInt(k) => {
                    local_consts.insert(inst.result, k);
                }
                IrOp::IntCmp(CmpKind::Eq, a, b) => {
                    if a == state_val
                        && let Some(&k) = local_consts.get(&b)
                    {
                        local_eq.insert(inst.result, k);
                    } else if b == state_val
                        && let Some(&k) = local_consts.get(&a)
                    {
                        local_eq.insert(inst.result, k);
                    }
                }
                _ => return None,
            }
        }
        let Terminator::Branch {
            cond: dc,
            then_bb,
            else_bb,
            ..
        } = db.terminator
        else {
            return None;
        };
        let state_id = *local_eq.get(&dc)?;
        if state_id <= 0 {
            return None;
        }
        resume_states.push((state_id, then_bb));
        cur_disp = else_bb;
    }
    if resume_states.is_empty() {
        return None;
    }

    // Collect all body blocks reachable from `entry_bb` and every `resume_bb`.
    let mut body_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut worklist = vec![entry_bb];
    for &(_, rb) in &resume_states {
        worklist.push(rb);
    }
    while let Some(bid) = worklist.pop() {
        if dispatch_blocks.contains(&bid) || !body_blocks.insert(bid) {
            continue;
        }
        rf.blocks[bid.index()].terminator.for_each_succ(|s| {
            if !body_blocks.contains(&s) && !dispatch_blocks.contains(&s) {
                worklist.push(s);
            }
        });
    }

    let state_set: FxHashSet<i64> = resume_states.iter().map(|&(s, _)| s).collect();

    // Verify every instruction and every Return block in `body_blocks`.
    for &bid in &body_blocks {
        let bb = &rf.blocks[bid.index()];
        for inst in &bb.insts {
            if matches!(
                inst.op,
                IrOp::SubIterSend(_, _)
                    | IrOp::LastStopValue
                    | IrOp::GetAwaitable(_)
                    | IrOp::FrameSetLocal(_, _)
                    | IrOp::GenSuspend { .. }
            ) {
                return None;
            }
            // Verify `gen_param` never escapes to any non-generator op.
            let mut gen_ok = true;
            inst.op.for_each_use(|u| {
                if u == gen_param
                    && !matches!(
                        inst.op,
                        IrOp::GenLoadSlot(_, _)
                            | IrOp::GenStoreSlot(_, _, _)
                            | IrOp::GenSetState(_, _)
                            | IrOp::GenFinish(_, _)
                            | IrOp::GenGetState(_)
                    )
                {
                    gen_ok = false;
                }
            });
            if !gen_ok {
                return None;
            }
        }
        if let Terminator::Return(rv) = bb.terminator {
            if rv == gen_param {
                return None;
            }
            let last = bb.insts.last()?;
            match last.op {
                IrOp::GenSetState(g, st)
                    if g == gen_param && (st == -1 || state_set.contains(&st)) => {}
                IrOp::GenFinish(g, _) if g == gen_param && last.result == rv => {}
                _ => return None,
            }
        }
    }

    Some(ParsedResume {
        gen_param,
        sent_param,
        entry_bb,
        resume_states,
        body_blocks,
    })
}

fn fuse_generators_module(module: &mut IrModule) -> bool {
    let sum_clean = is_global_unshadowed(module, "sum");
    let factories = discover_gen_factories(module);
    let mut changed = false;

    for idx in 0..module.functions.len() {
        if !is_escape_eligible_func(&module.functions[idx]) {
            continue;
        }
        // Step A: Desugar `sum(gen_expr)` / `sum(gen_factory(...))` behind `CheckGlobalEpoch`.
        if sum_clean && desugar_sum_of_generator(&mut module.functions[idx], &factories) {
            changed = true;
        }
        // Step B: Fixed-point fusion of non-escaping generator loops (up to 4 pipeline stages).
        for _ in 0..4 {
            let fns_snapshot = module.functions.clone();
            if fuse_one_generator_loop(&mut module.functions[idx], &fns_snapshot, &factories) {
                changed = true;
            } else {
                break;
            }
        }
    }

    changed
}

/// Desugars 1-arg `sum(gen_val)` (where `gen_val` is `MakeGenerator` or a `CallDyn` to a known
/// generator factory) behind `CheckGlobalEpoch` into a standard `GetIter`/`IterNext` accumulator
/// loop so `fuse_one_generator_loop` can inline the generator pipeline directly.
fn desugar_sum_of_generator(
    func: &mut IrFunction,
    factories: &FxHashMap<String, GenFactory>,
) -> bool {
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

    struct ChainedFactory {
        call_bb: BlockId,
        call_idx: usize,
        call_global_val: ValueId,
        gen_name: String,
        call_args: Vec<ValueId>,
        get_iter_bb: BlockId,
        get_iter_val: ValueId,
    }

    struct SumSite {
        bb: BlockId,
        call_idx: usize,
        sum_global_val: ValueId,
        gen_arg: ValueId,
        inline_gen_idx: Option<usize>,
        chained_factory: Option<ChainedFactory>,
        exc_bb: BlockId,
        cont_bb: BlockId,
    }

    let n_blocks = func.blocks.len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n_blocks];
    for bb in &func.blocks {
        bb.terminator.for_each_succ(|s| {
            if s.index() < n_blocks && !preds[s.index()].contains(&bb.id) {
                preds[s.index()].push(bb.id);
            }
        });
    }

    let mut sites = Vec::new();
    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } = &inst.op
            else {
                continue;
            };
            if !kw_names.is_empty() || args.len() != 1 {
                continue;
            }
            if !matches!(defs.get(callee), Some(IrOp::LoadGlobal(g)) if g == "sum") {
                continue;
            }
            if ii + 2 != bb.insts.len() || !matches!(bb.insts[ii + 1].op, IrOp::CheckExc) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } = &bb.terminator
            else {
                continue;
            };
            if *cond != bb.insts[ii + 1].result || !then_args.is_empty() || !else_args.is_empty() {
                continue;
            }
            let gen_arg = args[0];
            let is_gen_expr = matches!(
                defs.get(&gen_arg),
                Some(IrOp::MakeGenerator { kind: 0, .. })
            );
            let is_gen_call = matches!(
                defs.get(&gen_arg),
                Some(IrOp::CallDyn { callee: c, kw_names: kw, .. })
                    if kw.is_empty()
                        && matches!(defs.get(c), Some(IrOp::LoadGlobal(g)) if factories.contains_key(g))
            );
            if !is_gen_expr && !is_gen_call {
                continue;
            }
            let inline_gen_idx = if is_gen_expr
                && use_counts.get(&gen_arg).copied().unwrap_or(0) == 1
                && ii > 0
                && bb.insts[ii - 1].result == gen_arg
            {
                Some(ii - 1)
            } else {
                None
            };

            // Detect chained `sum(expr for x in factory(args))`:
            //   call_bb:    v9 = CallDyn(LoadGlobal(gen_name), call_args); CheckExc -> exc / gi_bb
            //   gi_bb:      v11 = GetIter(v9); CheckExc -> exc / bb
            //   bb:         v13 = MakeGenerator { init_args: [v11] }; v14 = CallDyn(sum, [v13])
            let mut chained_factory: Option<ChainedFactory> = None;
            if inline_gen_idx == Some(0)
                && let Some(IrOp::MakeGenerator { init_args, .. }) = defs.get(&gen_arg)
                && init_args.len() == 1
                && preds[bb.id.index()].len() == 1
            {
                let v11 = init_args[0];
                let gi_bb = preds[bb.id.index()][0];
                let gbb = &func.blocks[gi_bb.index()];
                if use_counts.get(&v11).copied().unwrap_or(0) == 1
                    && gbb.insts.len() == 2
                    && gbb.insts[0].result == v11
                    && let IrOp::GetIter(v9) = gbb.insts[0].op
                    && matches!(gbb.insts[1].op, IrOp::CheckExc)
                    && use_counts.get(&v9).copied().unwrap_or(0) == 1
                    && preds[gi_bb.index()].len() == 1
                {
                    let cbb_id = preds[gi_bb.index()][0];
                    let cbb = &func.blocks[cbb_id.index()];
                    if cbb.insts.len() >= 2
                        && cbb.insts[cbb.insts.len() - 2].result == v9
                        && matches!(cbb.insts[cbb.insts.len() - 1].op, IrOp::CheckExc)
                        && let IrOp::CallDyn {
                            callee: fc,
                            args: fargs,
                            kw_names: fkw,
                            ..
                        } = &cbb.insts[cbb.insts.len() - 2].op
                        && fkw.is_empty()
                        && let Some(IrOp::LoadGlobal(gname)) = defs.get(fc)
                        && factories
                            .get(gname)
                            .is_some_and(|fac| fac.param_count == fargs.len())
                    {
                        chained_factory = Some(ChainedFactory {
                            call_bb: cbb_id,
                            call_idx: cbb.insts.len() - 2,
                            call_global_val: *fc,
                            gen_name: gname.clone(),
                            call_args: fargs.clone(),
                            get_iter_bb: gi_bb,
                            get_iter_val: v11,
                        });
                    }
                }
            }

            sites.push(SumSite {
                bb: bb.id,
                call_idx: ii,
                sum_global_val: *callee,
                gen_arg,
                inline_gen_idx,
                chained_factory,
                exc_bb: *then_bb,
                cont_bb: *else_bb,
            });
        }
    }
    if sites.is_empty() {
        return false;
    }

    let mut clear_globals: FxHashSet<ValueId> = FxHashSet::default();
    for s in &sites {
        if use_counts.get(&s.sum_global_val).copied().unwrap_or(0) == 1 {
            clear_globals.insert(s.sum_global_val);
        }
        if let Some(ref cf) = s.chained_factory
            && use_counts.get(&cf.call_global_val).copied().unwrap_or(0) == 1
        {
            clear_globals.insert(cf.call_global_val);
        }
    }

    for s in &sites {
        let orig_res = func.blocks[s.bb.index()].insts[s.call_idx].result;
        let inline_gen_op = s
            .inline_gen_idx
            .map(|gi| func.blocks[s.bb.index()].insts[gi].op.clone());

        let tag = func.locals.len();
        let res_loc = func.new_local(format!("__sum_res_{tag}"), IrType::Dyn, None, false, false);
        let acc_loc = func.new_local(format!("__sum_acc_{tag}"), IrType::Dyn, None, false, false);
        let acc_i64_loc = func.new_local(
            format!("__sum_i64_{tag}"),
            IrType::Int64,
            None,
            false,
            false,
        );
        let use_i64_loc = func.new_local(
            format!("__sum_use_i64_{tag}"),
            IrType::Bool,
            None,
            false,
            false,
        );
        let iter_loc = func.new_local(format!("__sum_iter_{tag}"), IrType::Dyn, None, false, false);

        let fast_bb = func.new_block();
        let store_iter_bb = func.new_block();
        let hdr_bb = func.new_block();
        let chk_stop_bb = func.new_block();
        let body_bb = func.new_block();
        let chk_item_bb = func.new_block();
        let chk_lo_bb = func.new_block();
        let chk_hi_bb = func.new_block();
        let i64_add_bb = func.new_block();
        let spill_bb = func.new_block();
        let dyn_add_bb = func.new_block();
        let store_acc_bb = func.new_block();
        let done_bb = func.new_block();
        let done_i64_bb = func.new_block();
        let done_dyn_bb = func.new_block();
        let fallback_bb = func.new_block();
        let fb_call_bb = func.new_block();
        let fb_ok_bb = func.new_block();
        let join_bb = func.new_block();

        let (guard_bb, fast_gen_bb, fast_gen_val, fb_gen_arg_override) =
            if let Some(ref cf) = s.chained_factory {
                // Hoist `CheckGlobalEpoch` all the way before `CallDyn(factory)`!
                func.blocks[cf.call_bb.index()].insts.truncate(cf.call_idx);
                func.blocks[cf.get_iter_bb.index()].insts.clear();
                func.blocks[cf.get_iter_bb.index()].terminator = Terminator::Unreachable;
                func.blocks[s.bb.index()].insts.clear();
                func.blocks[s.bb.index()].terminator = Terminator::Unreachable;

                // On fast path: rebuild `LoadGlobal(gen_name) -> CallDyn -> GetIter -> MakeGenerator`
                // with exclusive `use_count == 1` so both stages fuse cleanly!
                let fg_load_bb = fast_bb;
                let fg_call_bb = func.new_block();
                let fg_iter_bb = func.new_block();
                let fg_make_bb = func.new_block();

                let z_raw = func.emit(fg_load_bb, IrType::Int64, IrOp::ConstInt(0));
                func.emit(
                    fg_load_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(acc_i64_loc, z_raw),
                );
                let t_flag = func.emit(fg_load_bb, IrType::Bool, IrOp::ConstBool(true));
                func.emit(
                    fg_load_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(use_i64_loc, t_flag),
                );
                let fg_fn = func.emit(
                    fg_load_bb,
                    IrType::Dyn,
                    IrOp::LoadGlobal(cf.gen_name.clone()),
                );
                let exc_fg = func.emit(fg_load_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fg_load_bb, Terminator::branch(exc_fg, s.exc_bb, fg_call_bb));

                let fg_call = func.emit(
                    fg_call_bb,
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: fg_fn,
                        args: cf.call_args.clone(),
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                let exc_fc = func.emit(fg_call_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fg_call_bb, Terminator::branch(exc_fc, s.exc_bb, fg_iter_bb));

                let fg_it = func.emit(fg_iter_bb, IrType::Dyn, IrOp::GetIter(fg_call));
                let exc_fi = func.emit(fg_iter_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fg_iter_bb, Terminator::branch(exc_fi, s.exc_bb, fg_make_bb));

                let mut fast_gop = inline_gen_op.clone().unwrap_or(IrOp::ConstNone);
                visit_op_uses_mut(&mut fast_gop, |u| {
                    if *u == cf.get_iter_val {
                        *u = fg_it;
                    }
                });
                let fg_gen = func.emit(fg_make_bb, IrType::Dyn, fast_gop);

                // On fallback path: dynamically reload `gen_name`, call, `GetIter`, `MakeGenerator`, then `sum`!
                let fb_g2_bb = func.new_block();
                let fb_c2_bb = func.new_block();
                let fb_i2_bb = func.new_block();
                let fb_gen_fn = func.emit(
                    fallback_bb,
                    IrType::Dyn,
                    IrOp::LoadGlobal(cf.gen_name.clone()),
                );
                let exc_fbg = func.emit(fallback_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fallback_bb, Terminator::branch(exc_fbg, s.exc_bb, fb_g2_bb));

                let fb_gcall = func.emit(
                    fb_g2_bb,
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: fb_gen_fn,
                        args: cf.call_args.clone(),
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                let exc_fbc = func.emit(fb_g2_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fb_g2_bb, Terminator::branch(exc_fbc, s.exc_bb, fb_c2_bb));

                let fb_git = func.emit(fb_c2_bb, IrType::Dyn, IrOp::GetIter(fb_gcall));
                let exc_fbi = func.emit(fb_c2_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fb_c2_bb, Terminator::branch(exc_fbi, s.exc_bb, fb_i2_bb));

                let mut fb_gop = inline_gen_op.clone().unwrap_or(IrOp::ConstNone);
                visit_op_uses_mut(&mut fb_gop, |u| {
                    if *u == cf.get_iter_val {
                        *u = fb_git;
                    }
                });
                let fb_gen_v = func.emit(fb_i2_bb, IrType::Dyn, fb_gop);
                let sum_fn = func.emit(fb_i2_bb, IrType::Dyn, IrOp::LoadGlobal("sum".to_owned()));
                let exc_s = func.emit(fb_i2_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fb_i2_bb, Terminator::branch(exc_s, s.exc_bb, fb_call_bb));

                (cf.call_bb, fg_make_bb, fg_gen, Some((sum_fn, fb_gen_v)))
            } else {
                let trunc_at = s.inline_gen_idx.unwrap_or(s.call_idx);
                func.blocks[s.bb.index()].insts.truncate(trunc_at);

                let z_raw = func.emit(fast_bb, IrType::Int64, IrOp::ConstInt(0));
                func.emit(fast_bb, IrType::Dyn, IrOp::StoreLocal(acc_i64_loc, z_raw));
                let t_flag = func.emit(fast_bb, IrType::Bool, IrOp::ConstBool(true));
                func.emit(fast_bb, IrType::Dyn, IrOp::StoreLocal(use_i64_loc, t_flag));
                let fast_gen = if let Some(ref gop) = inline_gen_op {
                    func.emit(fast_bb, IrType::Dyn, gop.clone())
                } else {
                    s.gen_arg
                };
                (s.bb, fast_bb, fast_gen, None)
            };

        let ep_ok = func.emit(guard_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
        func.terminate(guard_bb, Terminator::branch(ep_ok, fast_bb, fallback_bb));

        // Fast consumer loop: `it = GetIter(fast_gen); ...`
        let it = func.emit(fast_gen_bb, IrType::Dyn, IrOp::GetIter(fast_gen_val));
        let exc_it = func.emit(fast_gen_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            fast_gen_bb,
            Terminator::branch(exc_it, s.exc_bb, store_iter_bb),
        );

        func.emit(store_iter_bb, IrType::Dyn, IrOp::StoreLocal(iter_loc, it));
        func.terminate(store_iter_bb, Terminator::jump(hdr_bb));

        let ld_it = func.emit(hdr_bb, IrType::Dyn, IrOp::LoadLocal(iter_loc));
        let item = func.emit(hdr_bb, IrType::Dyn, IrOp::IterNext(ld_it));
        let exc_nx = func.emit(hdr_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(hdr_bb, Terminator::branch(exc_nx, s.exc_bb, chk_stop_bb));

        let is_stop = func.emit(chk_stop_bb, IrType::Bool, IrOp::IsStopIter(item));
        func.terminate(chk_stop_bb, Terminator::branch(is_stop, done_bb, body_bb));

        // Fast unboxed `i64` accumulator (overflow-free up to +/- 2^62 since inline int <= 2^47),
        // spilling once to exact `Dyn` / `BigInt` / `float` on overflow or non-int items.
        let use_fast = func.emit(body_bb, IrType::Bool, IrOp::LoadLocal(use_i64_loc));
        func.terminate(
            body_bb,
            Terminator::branch(use_fast, chk_item_bb, dyn_add_bb),
        );

        let is_i = func.emit(chk_item_bb, IrType::Bool, IrOp::IsInt(item));
        func.terminate(chk_item_bb, Terminator::branch(is_i, chk_lo_bb, spill_bb));

        let cur_i64 = func.emit(chk_lo_bb, IrType::Int64, IrOp::LoadLocal(acc_i64_loc));
        let lo_lim = func.emit(chk_lo_bb, IrType::Int64, IrOp::ConstInt(-(1i64 << 62)));
        let ok_lo = func.emit(
            chk_lo_bb,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, cur_i64, lo_lim),
        );
        func.terminate(chk_lo_bb, Terminator::branch(ok_lo, chk_hi_bb, spill_bb));

        let hi_lim = func.emit(chk_hi_bb, IrType::Int64, IrOp::ConstInt(1i64 << 62));
        let ok_hi = func.emit(
            chk_hi_bb,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::LtE, cur_i64, hi_lim),
        );
        func.terminate(chk_hi_bb, Terminator::branch(ok_hi, i64_add_bb, spill_bb));

        let raw_item = func.emit(i64_add_bb, IrType::Int64, IrOp::UnboxInt(item));
        let nxt_i64 = func.emit(i64_add_bb, IrType::Int64, IrOp::IntAdd(cur_i64, raw_item));
        func.emit(
            i64_add_bb,
            IrType::Dyn,
            IrOp::StoreLocal(acc_i64_loc, nxt_i64),
        );
        func.terminate(i64_add_bb, Terminator::jump(hdr_bb));

        let sp_i64 = func.emit(spill_bb, IrType::Int64, IrOp::LoadLocal(acc_i64_loc));
        let sp_box = func.emit(spill_bb, IrType::Dyn, IrOp::BoxInt(sp_i64));
        func.emit(spill_bb, IrType::Dyn, IrOp::StoreLocal(acc_loc, sp_box));
        let f_flag = func.emit(spill_bb, IrType::Bool, IrOp::ConstBool(false));
        func.emit(spill_bb, IrType::Dyn, IrOp::StoreLocal(use_i64_loc, f_flag));
        func.terminate(spill_bb, Terminator::jump(dyn_add_bb));

        let cur_acc = func.emit(dyn_add_bb, IrType::Dyn, IrOp::LoadLocal(acc_loc));
        let nxt_acc = func.emit(
            dyn_add_bb,
            IrType::Dyn,
            IrOp::DynBinOp(BinOpKind::Add, cur_acc, item),
        );
        let exc_add = func.emit(dyn_add_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            dyn_add_bb,
            Terminator::branch(exc_add, s.exc_bb, store_acc_bb),
        );

        func.emit(
            store_acc_bb,
            IrType::Dyn,
            IrOp::StoreLocal(acc_loc, nxt_acc),
        );
        func.terminate(store_acc_bb, Terminator::jump(hdr_bb));

        let fin_use_i64 = func.emit(done_bb, IrType::Bool, IrOp::LoadLocal(use_i64_loc));
        func.terminate(
            done_bb,
            Terminator::branch(fin_use_i64, done_i64_bb, done_dyn_bb),
        );

        let fin_i64 = func.emit(done_i64_bb, IrType::Int64, IrOp::LoadLocal(acc_i64_loc));
        let fin_box = func.emit(done_i64_bb, IrType::Dyn, IrOp::BoxInt(fin_i64));
        func.emit(done_i64_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, fin_box));
        func.terminate(done_i64_bb, Terminator::jump(join_bb));

        let fin_acc = func.emit(done_dyn_bb, IrType::Dyn, IrOp::LoadLocal(acc_loc));
        func.emit(done_dyn_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, fin_acc));
        func.terminate(done_dyn_bb, Terminator::jump(join_bb));

        // Cold fallback: invoke real `sum(...)`.
        let (sum_fn_v, fb_gen_v) = if let Some((sf, fg)) = fb_gen_arg_override {
            (sf, fg)
        } else {
            let sum_fn = func.emit(fallback_bb, IrType::Dyn, IrOp::LoadGlobal("sum".to_owned()));
            let exc_g = func.emit(fallback_bb, IrType::Bool, IrOp::CheckExc);
            func.terminate(fallback_bb, Terminator::branch(exc_g, s.exc_bb, fb_call_bb));
            let fg = if let Some(gop) = inline_gen_op {
                func.emit(fb_call_bb, IrType::Dyn, gop)
            } else {
                s.gen_arg
            };
            (sum_fn, fg)
        };
        let fb_r = func.emit(
            fb_call_bb,
            IrType::Dyn,
            IrOp::CallDyn {
                callee: sum_fn_v,
                args: vec![fb_gen_v],
                kw_names: Vec::new(),
                kw_vals: Vec::new(),
            },
        );
        let exc_c = func.emit(fb_call_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(fb_call_bb, Terminator::branch(exc_c, s.exc_bb, fb_ok_bb));
        func.emit(fb_ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, fb_r));
        func.terminate(fb_ok_bb, Terminator::jump(join_bb));

        func.blocks[join_bb.index()].insts.push(IrInst {
            result: orig_res,
            ty: IrType::Dyn,
            op: IrOp::LoadLocal(res_loc),
        });
        func.terminate(join_bb, Terminator::jump(s.cont_bb));
    }

    // Clear dead `LoadGlobal("sum")` / `LoadGlobal(gen_name)` + trailing `CheckExc`.
    if !clear_globals.is_empty() {
        for bb in &mut func.blocks {
            let pop_exc = bb.insts.len() >= 2
                && clear_globals.contains(&bb.insts[bb.insts.len() - 2].result)
                && matches!(bb.insts[bb.insts.len() - 1].op, IrOp::CheckExc);
            for inst in &mut bb.insts {
                if clear_globals.contains(&inst.result) {
                    inst.op = IrOp::ConstNone;
                }
            }
            if pop_exc
                && let Some(last) = bb.insts.last()
                && let Terminator::Branch {
                    cond,
                    else_bb,
                    else_args,
                    ..
                } = &bb.terminator
                && *cond == last.result
            {
                let target = *else_bb;
                let args = else_args.clone();
                bb.insts.pop();
                bb.terminator = Terminator::Jump(target, args);
            }
        }
    }

    true
}

/// Finds and fuses ONE non-escaping generator loop (`GetIter` + `StoreLocal(iter_loc)` +
/// `IterNext` + `IsStopIter`) in `func`, returning `true` if a fusion occurred.
fn fuse_one_generator_loop(
    func: &mut IrFunction,
    all_fns: &[IrFunction],
    factories: &FxHashMap<String, GenFactory>,
) -> bool {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut store_counts: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut load_counts: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut defs: FxHashMap<ValueId, (BlockId, usize, IrOp)> = FxHashMap::default();

    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            defs.insert(inst.result, (bb.id, ii, inst.op.clone()));
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
            match inst.op {
                IrOp::StoreLocal(loc, _) => *store_counts.entry(loc).or_insert(0) += 1,
                IrOp::LoadLocal(loc) => *load_counts.entry(loc).or_insert(0) += 1,
                _ => {}
            }
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
        bb.terminator.for_each_succ(|s| {
            if s.index() < n && !preds[s.index()].contains(&bb.id) {
                preds[s.index()].push(bb.id);
            }
        });
    }

    enum GenSource {
        /// Direct inline `MakeGenerator { resume_func, num_slots, init_args }` right before `GetIter`.
        InlineGen {
            make_bb: BlockId,
            make_idx: usize,
            resume_func: FuncId,
            num_slots: u32,
            init_args: Vec<ValueId>,
        },
        /// Global call `CallDyn(LoadGlobal(name), args)` -> `GetIter` guarded by `CheckGlobalEpoch`.
        FactoryCall {
            call_bb: BlockId,
            call_idx: usize,
            call_global_val: ValueId,
            call_exc_bb: BlockId,
            factory: GenFactory,
            call_args: Vec<ValueId>,
        },
    }

    // Match consumer loop pattern (including 1-hop `slot_0 -> slot_1` forwarding and optional
    // `StoreLocal(item_slot, item)` emitted by a previously fused outer generator expression!):
    for bb_idx in 0..func.blocks.len() {
        let bb = &func.blocks[bb_idx];
        let get_iter_bb = bb.id;
        let len = bb.insts.len();
        if len < 2 {
            continue;
        }
        let gi_idx = len - 2;
        let IrOp::GetIter(gen_src) = bb.insts[gi_idx].op else {
            continue;
        };
        if !matches!(bb.insts[len - 1].op, IrOp::CheckExc) {
            continue;
        }
        let it_val = bb.insts[gi_idx].result;
        if use_counts.get(&it_val).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Terminator::Branch {
            cond: gi_cond,
            then_bb: iter_exc_bb,
            else_bb: mut store_bb,
            ..
        } = bb.terminator
        else {
            continue;
        };
        if gi_cond != bb.insts[len - 1].result || preds[store_bb.index()].len() != 1 {
            continue;
        }

        // Follow `store_bb`: either `StoreLocal(iter_loc, it); Jump(hdr_bb)` directly,
        // OR `StoreLocal(s0, it); Jump(copy_bb)` where `copy_bb` is `t = LoadLocal(s0); StoreLocal(iter_loc, t); Jump(hdr_bb)`.
        let sbb0 = &func.blocks[store_bb.index()];
        if sbb0.insts.len() != 1 {
            continue;
        }
        let IrOp::StoreLocal(mut iter_loc, st_v) = sbb0.insts[0].op else {
            continue;
        };
        if st_v != it_val {
            continue;
        }
        let Terminator::Jump(mut hdr_bb, ref jargs0) = sbb0.terminator else {
            continue;
        };
        if !jargs0.is_empty() || hdr_bb == store_bb {
            continue;
        }
        // Check 1-hop forwarding block from fused `<genexpr>` entry (`LoadLocal(slot_0); StoreLocal(slot_1, _); Jump(hdr)`).
        if store_counts.get(&iter_loc).copied().unwrap_or(0) == 1
            && load_counts.get(&iter_loc).copied().unwrap_or(0) == 1
            && preds[hdr_bb.index()].len() == 1
            && func.blocks[hdr_bb.index()].insts.len() == 2
            && let IrOp::LoadLocal(f_src) = func.blocks[hdr_bb.index()].insts[0].op
            && f_src == iter_loc
            && let IrOp::StoreLocal(f_dst, f_val) = func.blocks[hdr_bb.index()].insts[1].op
            && f_val == func.blocks[hdr_bb.index()].insts[0].result
            && let Terminator::Jump(next_hdr, ref jargs1) = func.blocks[hdr_bb.index()].terminator
            && jargs1.is_empty()
            && next_hdr != hdr_bb
        {
            store_bb = hdr_bb;
            iter_loc = f_dst;
            hdr_bb = next_hdr;
        }

        if store_counts.get(&iter_loc).copied().unwrap_or(0) != 1
            || load_counts.get(&iter_loc).copied().unwrap_or(0) != 1
            || !func
                .locals
                .get(iter_loc.index())
                .is_some_and(|d| !d.is_cell && d.ty == IrType::Dyn)
        {
            continue;
        }

        // Check `hdr_bb`:
        //   Form A (3 insts): `ld = LoadLocal(iter_loc); item = IterNext(ld); CheckExc`
        //   Form B (4 insts, from fused `<genexpr>`): `ld = LoadLocal(iter_loc); item = IterNext(ld); StoreLocal(item_slot, item); CheckExc`
        let hbb = &func.blocks[hdr_bb.index()];
        let (item_val, item_slot_opt, h_exc_res) = if hbb.insts.len() == 3
            && let IrOp::LoadLocal(ld_loc) = hbb.insts[0].op
            && ld_loc == iter_loc
            && let IrOp::IterNext(nx_arg) = hbb.insts[1].op
            && nx_arg == hbb.insts[0].result
            && matches!(hbb.insts[2].op, IrOp::CheckExc)
        {
            (hbb.insts[1].result, None, hbb.insts[2].result)
        } else if hbb.insts.len() == 4
            && let IrOp::LoadLocal(ld_loc) = hbb.insts[0].op
            && ld_loc == iter_loc
            && let IrOp::IterNext(nx_arg) = hbb.insts[1].op
            && nx_arg == hbb.insts[0].result
            && let IrOp::StoreLocal(islot, stv) = hbb.insts[2].op
            && stv == hbb.insts[1].result
            && matches!(hbb.insts[3].op, IrOp::CheckExc)
        {
            (hbb.insts[1].result, Some(islot), hbb.insts[3].result)
        } else {
            continue;
        };

        let Terminator::Branch {
            cond: h_cond,
            then_bb: next_exc_bb,
            else_bb: chk_bb,
            ..
        } = hbb.terminator
        else {
            continue;
        };
        if h_cond != h_exc_res || preds[chk_bb.index()].len() != 1 {
            continue;
        }

        // Check `chk_bb`:
        //   Form A (1 inst): `IsStopIter(item_val); Branch(stop, done_bb, body_bb)`
        //   Form B (2 insts): `v = LoadLocal(item_slot); IsStopIter(v); Branch(stop, done_bb, body_bb)`
        let cbb = &func.blocks[chk_bb.index()];
        let (chk_stop_res, done_bb, body_bb) = if item_slot_opt.is_none()
            && cbb.insts.len() == 1
            && let IrOp::IsStopIter(sv) = cbb.insts[0].op
            && sv == item_val
            && let Terminator::Branch {
                cond: c_cond,
                then_bb: d_bb,
                else_bb: b_bb,
                ..
            } = cbb.terminator
            && c_cond == cbb.insts[0].result
        {
            (cbb.insts[0].result, d_bb, b_bb)
        } else if let Some(islot) = item_slot_opt
            && cbb.insts.len() == 2
            && let IrOp::LoadLocal(cl) = cbb.insts[0].op
            && cl == islot
            && let IrOp::IsStopIter(sv) = cbb.insts[1].op
            && sv == cbb.insts[0].result
            && let Terminator::Branch {
                cond: c_cond,
                then_bb: d_bb,
                else_bb: b_bb,
                ..
            } = cbb.terminator
            && c_cond == cbb.insts[1].result
        {
            (cbb.insts[1].result, d_bb, b_bb)
        } else {
            continue;
        };
        let _ = chk_stop_res;

        // Identify `gen_src`! Must have ONLY 1 use (this `GetIter`)!
        if use_counts.get(&gen_src).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some((def_bb, def_idx, def_op)) = defs.get(&gen_src) else {
            continue;
        };
        let gen_source = match def_op {
            IrOp::MakeGenerator {
                resume_func,
                kind: 0,
                num_slots,
                init_args,
                ..
            } if *def_bb == bb.id && *def_idx + 1 == gi_idx => {
                if all_fns
                    .get(resume_func.index())
                    .and_then(parse_resume_func)
                    .is_none()
                {
                    continue;
                }
                GenSource::InlineGen {
                    make_bb: *def_bb,
                    make_idx: *def_idx,
                    resume_func: *resume_func,
                    num_slots: *num_slots,
                    init_args: init_args.clone(),
                }
            }
            IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } if kw_names.is_empty()
                && *def_bb != bb.id
                && preds[bb.id.index()].len() == 1
                && preds[bb.id.index()][0] == *def_bb =>
            {
                let dbb = &func.blocks[def_bb.index()];
                if gi_idx != 0
                    || *def_idx + 2 != dbb.insts.len()
                    || !matches!(dbb.insts[*def_idx + 1].op, IrOp::CheckExc)
                {
                    continue;
                }
                let Terminator::Branch {
                    cond: dc,
                    then_bb: call_exc_bb,
                    else_bb: call_cont,
                    ..
                } = dbb.terminator
                else {
                    continue;
                };
                if dc != dbb.insts[*def_idx + 1].result || call_cont != bb.id {
                    continue;
                }
                let Some((_, _, IrOp::LoadGlobal(gname))) = defs.get(callee) else {
                    continue;
                };
                let Some(factory) = factories.get(gname) else {
                    continue;
                };
                if args.len() != factory.param_count {
                    continue;
                }
                if all_fns
                    .get(factory.resume_func.index())
                    .and_then(parse_resume_func)
                    .is_none()
                {
                    continue;
                }
                GenSource::FactoryCall {
                    call_bb: *def_bb,
                    call_idx: *def_idx,
                    call_global_val: *callee,
                    call_exc_bb,
                    factory: factory.clone(),
                    call_args: args.clone(),
                }
            }
            _ => continue,
        };

        // Found an eligible generator loop! Perform the fusion!
        let _ = iter_exc_bb;
        let (resume_func_id, num_slots, init_args_vals) = match &gen_source {
            GenSource::InlineGen {
                resume_func,
                num_slots,
                init_args,
                ..
            } => (*resume_func, *num_slots, init_args.clone()),
            GenSource::FactoryCall {
                factory, call_args, ..
            } => {
                let mapped: Vec<ValueId> = factory
                    .init_arg_params
                    .iter()
                    .map(|&pi| call_args[pi])
                    .collect();
                (factory.resume_func, factory.num_slots, mapped)
            }
        };
        let resume_fn = &all_fns[resume_func_id.index()];
        let Some(parsed) = parse_resume_func(resume_fn) else {
            continue;
        };

        // Allocate private locals in `func` for generator slots and yielded item.
        let tag = func.locals.len();
        let slot_locals: Vec<LocalId> = (0..num_slots as usize)
            .map(|i| {
                func.new_local(
                    format!("__gen_slot_{tag}_{i}"),
                    IrType::Dyn,
                    None,
                    false,
                    false,
                )
            })
            .collect();
        // If Form B stored `item` into `item_slot`, write yielded values straight into `item_slot`!
        let yield_item_loc = item_slot_opt.unwrap_or_else(|| {
            func.new_local(format!("__gen_item_{tag}"), IrType::Dyn, None, false, false)
        });
        let multi_yield = parsed.resume_states.len() > 1;
        let state_loc = if multi_yield {
            Some(func.new_local(
                format!("__gen_state_{tag}"),
                IrType::Int64,
                None,
                false,
                false,
            ))
        } else {
            None
        };

        let yield_bridge_bb = if item_slot_opt.is_some() {
            // Consumer `body_bb` already reads from `item_slot` directly!
            body_bb
        } else {
            let b = func.new_block();
            let bridged_item = func.emit(b, IrType::Dyn, IrOp::LoadLocal(yield_item_loc));
            func.terminate(b, Terminator::jump(body_bb));
            for b_idx in 0..func.blocks.len() {
                let cur_bid = BlockId(b_idx as u32);
                if cur_bid == chk_bb {
                    continue;
                }
                for inst in &mut func.blocks[b_idx].insts {
                    visit_op_uses_mut(&mut inst.op, |u| {
                        if *u == item_val {
                            *u = bridged_item;
                        }
                    });
                }
                func.blocks[b_idx]
                    .terminator
                    .rewrite_uses(|u| if u == item_val { bridged_item } else { u });
            }
            b
        };

        // Clone `parsed.body_blocks` of `resume_fn` into `func`.
        let mut r_bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
        let mut sorted_body: Vec<BlockId> = parsed.body_blocks.iter().copied().collect();
        sorted_body.sort_by_key(|b| b.0);
        for &rb in &sorted_body {
            r_bb_map.insert(rb, func.new_block());
        }
        let mut r_val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for &rb in &sorted_body {
            for inst in &resume_fn.blocks[rb.index()].insts {
                let nv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                r_val_map.insert(inst.result, nv);
            }
        }
        let map_rv = |v: ValueId| -> ValueId { r_val_map.get(&v).copied().unwrap_or(v) };

        let none_sent_in_block = |out_insts: &mut Vec<IrInst>, caller_next: &mut u32| -> ValueId {
            let nv = ValueId(*caller_next);
            *caller_next = caller_next.saturating_add(1);
            out_insts.push(IrInst {
                result: nv,
                ty: IrType::Dyn,
                op: IrOp::ConstNone,
            });
            nv
        };

        for &rb in &sorted_body {
            let orig_bb = &resume_fn.blocks[rb.index()];
            let new_bb = r_bb_map[&rb];
            let mut out_insts = Vec::with_capacity(orig_bb.insts.len() + 3);
            let mut sent_local_val: Option<ValueId> = None;

            let is_yield_ret = matches!(orig_bb.terminator, Terminator::Return(_))
                && orig_bb.insts.last().is_some_and(
                    |i| matches!(i.op, IrOp::GenSetState(g, st) if g == parsed.gen_param && st > 0),
                );
            let is_exc_ret = matches!(orig_bb.terminator, Terminator::Return(_))
                && orig_bb.insts.last().is_some_and(
                    |i| matches!(i.op, IrOp::GenSetState(g, -1) if g == parsed.gen_param),
                );
            let is_finish_ret = matches!(orig_bb.terminator, Terminator::Return(_))
                && orig_bb.insts.last().is_some_and(
                    |i| matches!(i.op, IrOp::GenFinish(g, _) if g == parsed.gen_param),
                );

            let emit_count = if is_yield_ret || is_exc_ret || is_finish_ret {
                orig_bb.insts.len().saturating_sub(1)
            } else {
                orig_bb.insts.len()
            };

            for inst in &orig_bb.insts[..emit_count] {
                if matches!(inst.op, IrOp::SetLine(_)) {
                    continue;
                }
                let new_res = r_val_map[&inst.result];
                let new_op = match &inst.op {
                    IrOp::GenLoadSlot(g, slot) if *g == parsed.gen_param => {
                        IrOp::LoadLocal(slot_locals[*slot as usize])
                    }
                    IrOp::GenStoreSlot(g, slot, v) if *g == parsed.gen_param => {
                        let mv = if *v == parsed.sent_param {
                            *sent_local_val.get_or_insert_with(|| {
                                none_sent_in_block(&mut out_insts, &mut func.next_value)
                            })
                        } else {
                            map_rv(*v)
                        };
                        IrOp::StoreLocal(slot_locals[*slot as usize], mv)
                    }
                    other => {
                        let mut cloned = other.clone();
                        visit_op_uses_mut(&mut cloned, |u| {
                            if *u == parsed.sent_param {
                                *u = *sent_local_val.get_or_insert_with(|| {
                                    none_sent_in_block(&mut out_insts, &mut func.next_value)
                                });
                            } else {
                                *u = map_rv(*u);
                            }
                        });
                        cloned
                    }
                };
                out_insts.push(IrInst {
                    result: new_res,
                    ty: inst.ty,
                    op: new_op,
                });
            }

            let new_term = match orig_bb.terminator {
                Terminator::Jump(t, _) => Terminator::jump(r_bb_map[&t]),
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                    ..
                } => Terminator::branch(map_rv(cond), r_bb_map[&then_bb], r_bb_map[&else_bb]),
                Terminator::Return(rv) => {
                    if is_yield_ret {
                        let state_id = match orig_bb.insts.last().map(|i| &i.op) {
                            Some(IrOp::GenSetState(_, st)) => *st,
                            _ => 1,
                        };
                        if let Some(sloc) = state_loc {
                            let sv = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            out_insts.push(IrInst {
                                result: sv,
                                ty: IrType::Int64,
                                op: IrOp::ConstInt(state_id),
                            });
                            let st_id = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            out_insts.push(IrInst {
                                result: st_id,
                                ty: IrType::Dyn,
                                op: IrOp::StoreLocal(sloc, sv),
                            });
                        }
                        let yv = if rv == parsed.sent_param {
                            *sent_local_val.get_or_insert_with(|| {
                                none_sent_in_block(&mut out_insts, &mut func.next_value)
                            })
                        } else {
                            map_rv(rv)
                        };
                        let st_y = ValueId(func.next_value);
                        func.next_value = func.next_value.saturating_add(1);
                        out_insts.push(IrInst {
                            result: st_y,
                            ty: IrType::Dyn,
                            op: IrOp::StoreLocal(yield_item_loc, yv),
                        });
                        Terminator::jump(yield_bridge_bb)
                    } else if is_exc_ret {
                        Terminator::jump(next_exc_bb)
                    } else {
                        Terminator::jump(done_bb)
                    }
                }
                Terminator::Unreachable => Terminator::Unreachable,
            };
            func.blocks[new_bb.index()].insts = out_insts;
            func.blocks[new_bb.index()].terminator = new_term;
        }

        let fused_resume_bb = if !multi_yield {
            r_bb_map[&parsed.resume_states[0].1]
        } else {
            let sloc = state_loc.unwrap_or(LocalId(0));
            let disp_entry = func.new_block();
            let cur_st = func.emit(disp_entry, IrType::Int64, IrOp::LoadLocal(sloc));
            let mut cur_disp_bb = disp_entry;
            for (idx_s, &(st_id, target_rb)) in parsed.resume_states.iter().enumerate() {
                let target_cloned = r_bb_map[&target_rb];
                if idx_s + 1 == parsed.resume_states.len() {
                    func.terminate(cur_disp_bb, Terminator::jump(target_cloned));
                } else {
                    let c = func.emit(cur_disp_bb, IrType::Int64, IrOp::ConstInt(st_id));
                    let eq = func.emit(
                        cur_disp_bb,
                        IrType::Bool,
                        IrOp::IntCmp(CmpKind::Eq, cur_st, c),
                    );
                    let next_disp = func.new_block();
                    func.terminate(
                        cur_disp_bb,
                        Terminator::branch(eq, target_cloned, next_disp),
                    );
                    cur_disp_bb = next_disp;
                }
            }
            disp_entry
        };

        let cloned_entry_bb = r_bb_map[&parsed.entry_bb];

        match gen_source {
            GenSource::InlineGen {
                make_bb, make_idx, ..
            } => {
                func.blocks[make_bb.index()].insts.truncate(make_idx);
                for (slot_i, &arg_v) in init_args_vals.iter().enumerate() {
                    func.emit(
                        make_bb,
                        IrType::Dyn,
                        IrOp::StoreLocal(slot_locals[slot_i], arg_v),
                    );
                }
                func.terminate(make_bb, Terminator::jump(cloned_entry_bb));

                func.blocks[hdr_bb.index()].insts.clear();
                func.blocks[hdr_bb.index()].terminator = Terminator::jump(fused_resume_bb);
                func.blocks[store_bb.index()].insts.clear();
                func.blocks[store_bb.index()].terminator = Terminator::Unreachable;
                func.blocks[chk_bb.index()].insts.clear();
                func.blocks[chk_bb.index()].terminator = Terminator::Unreachable;
            }
            GenSource::FactoryCall {
                call_bb,
                call_idx,
                call_global_val,
                call_exc_bb,
                ..
            } => {
                let is_fused_loc = func.new_local(
                    format!("__gen_fused_{tag}"),
                    IrType::Bool,
                    None,
                    false,
                    false,
                );
                let slow_call_bb = func.new_block();
                let slow_hdr_bb = func.new_block();
                let fast_init_bb = func.new_block();

                let orig_call_insts: Vec<IrInst> = func.blocks[call_bb.index()]
                    .insts
                    .drain(call_idx..)
                    .collect();
                let orig_call_term = func.blocks[call_bb.index()].terminator.clone();
                let _ = call_exc_bb;
                let _ = call_global_val;

                func.blocks[slow_call_bb.index()].insts = orig_call_insts;
                func.blocks[slow_call_bb.index()].terminator = orig_call_term;

                let f_false = func.emit(store_bb, IrType::Bool, IrOp::ConstBool(false));
                func.emit(
                    store_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(is_fused_loc, f_false),
                );
                func.terminate(store_bb, Terminator::jump(slow_hdr_bb));

                let orig_hdr_insts = std::mem::take(&mut func.blocks[hdr_bb.index()].insts);
                let orig_hdr_term = func.blocks[hdr_bb.index()].terminator.clone();
                func.blocks[slow_hdr_bb.index()].insts = orig_hdr_insts;
                func.blocks[slow_hdr_bb.index()].terminator = orig_hdr_term;

                if item_slot_opt.is_none() {
                    let slow_yield_bb = func.new_block();
                    func.emit(
                        slow_yield_bb,
                        IrType::Dyn,
                        IrOp::StoreLocal(yield_item_loc, item_val),
                    );
                    func.terminate(slow_yield_bb, Terminator::jump(yield_bridge_bb));
                    func.blocks[chk_bb.index()].terminator = Terminator::branch(
                        func.blocks[chk_bb.index()].insts[0].result,
                        done_bb,
                        slow_yield_bb,
                    );
                }

                let fl = func.emit(hdr_bb, IrType::Bool, IrOp::LoadLocal(is_fused_loc));
                func.terminate(hdr_bb, Terminator::branch(fl, fused_resume_bb, slow_hdr_bb));

                let f_true = func.emit(fast_init_bb, IrType::Bool, IrOp::ConstBool(true));
                func.emit(
                    fast_init_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(is_fused_loc, f_true),
                );
                for (slot_i, &arg_v) in init_args_vals.iter().enumerate() {
                    func.emit(
                        fast_init_bb,
                        IrType::Dyn,
                        IrOp::StoreLocal(slot_locals[slot_i], arg_v),
                    );
                }
                func.terminate(fast_init_bb, Terminator::jump(cloned_entry_bb));

                let ep_ok = func.emit(call_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
                func.terminate(
                    call_bb,
                    Terminator::branch(ep_ok, fast_init_bb, slow_call_bb),
                );
                let _ = get_iter_bb;
            }
        }

        return true;
    }

    false
}

/// Zero-`ListIter` fast path for `for x in seq:` loops when `seq` is an exact built-in `list`
/// (`IsInstanceBuiltin(seq, 4) == 1`, rejecting user `list` subclasses with custom `__iter__`).
///
/// Eliminates per-loop heap `PyObject::ListIter` allocation and reclamation while preserving
/// 100% CPython-exact dynamic length checks (`FastLen` every iteration) and mutation semantics.
fn optimize_list_iter_loops(func: &mut IrFunction) -> bool {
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
