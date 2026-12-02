//! Scalar replacement of non-escaping value-class instances into flat per-field locals.

use pyc_ir::{IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::passes::visit_op_uses_pub;

use super::ValueClass;
use super::inline::infer_value_class_types;

/// Performs escape analysis and scalar replacement of non-escaping `ValueClass` allocations & locals!
pub(super) fn run_scalar_replacement(
    func: &mut IrFunction,
    classes: &FxHashMap<String, ValueClass>,
) -> bool {
    let (val_cls, loc_cls) = infer_value_class_types(func, classes);
    if val_cls.is_empty() {
        return false;
    }

    // Track dead `GetAttr(v, mname)` values left behind after devirtualization (0 uses).
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            visit_op_uses_pub(&inst.op, |u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        match bb.terminator {
            Terminator::Branch { cond, .. } => {
                *use_counts.entry(cond).or_insert(0) += 1;
            }
            Terminator::Return(rv) => {
                *use_counts.entry(rv).or_insert(0) += 1;
            }
            Terminator::Jump(_, _) | Terminator::Unreachable => {}
        }
    }

    // Escape analysis: mark any ValueId or LocalId that escapes into an unknown op, return, or call!
    let mut escaped_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut escaped_locs: FxHashSet<LocalId> = FxHashSet::default();

    for (loc, opt_cls) in &loc_cls {
        if opt_cls.is_none() {
            escaped_locs.insert(*loc);
        }
    }

    for bb in &func.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::GetAttr(obj, fname) => {
                    if let Some(cname) = val_cls.get(obj) {
                        let vc = &classes[cname];
                        if !vc.fields.iter().any(|f| f == fname) {
                            // Dead GetAttr (unused method fetch from devirt) does NOT cause escape!
                            if use_counts.get(&inst.result).copied().unwrap_or(0) > 0 {
                                escaped_vals.insert(*obj);
                            }
                        }
                    }
                }
                IrOp::SetAttr(obj, fname, val) => {
                    if val_cls.contains_key(val) {
                        escaped_vals.insert(*val);
                    }
                    if let Some(cname) = val_cls.get(obj) {
                        let vc = &classes[cname];
                        if !vc.fields.iter().any(|f| f == fname) {
                            escaped_vals.insert(*obj);
                        }
                    }
                }
                IrOp::StoreLocal(loc, val) => {
                    if let Some(cname) = val_cls.get(val) {
                        let loc_matches =
                            loc_cls.get(loc).and_then(|o| o.as_deref()) == Some(cname.as_str());
                        if !loc_matches {
                            escaped_vals.insert(*val);
                            escaped_locs.insert(*loc);
                        }
                    }
                }
                IrOp::LoadLocal(_) | IrOp::Copy(_) => {}
                other => {
                    visit_op_uses_pub(other, |u| {
                        if val_cls.contains_key(&u) {
                            escaped_vals.insert(u);
                        }
                    });
                }
            }
        }
        match bb.terminator {
            Terminator::Return(rv) | Terminator::Branch { cond: rv, .. } => {
                if val_cls.contains_key(&rv) {
                    escaped_vals.insert(rv);
                }
            }
            Terminator::Jump(_, _) | Terminator::Unreachable => {}
        }
    }

    // Propagate escapes backwards across Copy / LoadLocal / StoreLocal until fixed point!
    loop {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst.op {
                    IrOp::Copy(src) => {
                        if escaped_vals.contains(&inst.result) && escaped_vals.insert(src) {
                            changed = true;
                        }
                        if escaped_vals.contains(&src) && escaped_vals.insert(inst.result) {
                            changed = true;
                        }
                    }
                    IrOp::StoreLocal(loc, val) => {
                        if escaped_locs.contains(&loc) && escaped_vals.insert(val) {
                            changed = true;
                        }
                        if escaped_vals.contains(&val) && escaped_locs.insert(loc) {
                            changed = true;
                        }
                    }
                    IrOp::LoadLocal(loc) => {
                        if escaped_locs.contains(&loc) && escaped_vals.insert(inst.result) {
                            changed = true;
                        }
                        if escaped_vals.contains(&inst.result) && escaped_locs.insert(loc) {
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Collect non-escaping allocations and non-escaping locals!
    let mut global_cls_name: FxHashMap<ValueId, String> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::LoadGlobal(g) = &inst.op
                && classes.contains_key(g)
            {
                global_cls_name.insert(inst.result, g.clone());
            }
        }
    }

    let mut non_esc_ctors: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } = &inst.op
                && kw_names.is_empty()
                && !escaped_vals.contains(&inst.result)
                && let Some(cname) = global_cls_name.get(callee)
                && let Some(vc) = classes.get(cname)
                && args.len() == vc.fields.len()
            {
                non_esc_ctors.insert(inst.result);
            }
        }
    }
    if non_esc_ctors.is_empty() {
        return false;
    }

    // Allocate scalar local slots for every non-escaping LocalId and every non-escaping Ctor ValueId!
    let mut loc_field_slots: FxHashMap<LocalId, Vec<LocalId>> = FxHashMap::default();
    let loc_entries: Vec<(LocalId, String)> = loc_cls
        .iter()
        .filter_map(|(&l, o)| {
            if !escaped_locs.contains(&l) {
                o.clone().map(|c| (l, c))
            } else {
                None
            }
        })
        .collect();
    for (loc, cname) in loc_entries {
        let vc = &classes[&cname];
        let base_name = func.locals[loc.index()].name.clone();
        let slots: Vec<LocalId> = vc
            .fields
            .iter()
            .map(|f| {
                func.new_local(
                    format!("__sroa_{base_name}_{f}"),
                    IrType::Dyn,
                    None,
                    false,
                    false,
                )
            })
            .collect();
        loc_field_slots.insert(loc, slots);
    }

    // Map every non-escaping `ValueId` -> its backing `Vec<LocalId>` field slots!
    let mut val_field_slots: FxHashMap<ValueId, (String, Vec<LocalId>)> = FxHashMap::default();
    for &ctor_v in &non_esc_ctors {
        let cname = val_cls[&ctor_v].clone();
        let vc = &classes[&cname];
        let slots: Vec<LocalId> = vc
            .fields
            .iter()
            .map(|f| {
                func.new_local(
                    format!("__sroa_v{}_{f}", ctor_v.0),
                    IrType::Dyn,
                    None,
                    false,
                    false,
                )
            })
            .collect();
        val_field_slots.insert(ctor_v, (cname, slots));
    }

    // Propagate `val_field_slots` across `LoadLocal` and `Copy`.
    for _ in 0..6 {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                if val_field_slots.contains_key(&inst.result) || escaped_vals.contains(&inst.result)
                {
                    continue;
                }
                match inst.op {
                    IrOp::LoadLocal(loc) => {
                        if let Some(slots) = loc_field_slots.get(&loc)
                            && let Some(Some(cname)) = loc_cls.get(&loc)
                        {
                            val_field_slots.insert(inst.result, (cname.clone(), slots.clone()));
                            changed = true;
                        }
                    }
                    IrOp::Copy(src) => {
                        if let Some(entry) = val_field_slots.get(&src).cloned() {
                            val_field_slots.insert(inst.result, entry);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Identify redundant `LoadGlobal(cname)` instructions whose ONLY uses are `non_esc_ctors`.
    // Keep the first `LoadGlobal` per class (in entry/pre-loop blocks) to preserve `NameError`
    // if called before class definition, and eliminate all subsequent/in-loop dead `LoadGlobal`s!
    let mut ctor_callees_count: FxHashMap<ValueId, u32> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::CallDyn { callee, .. } = &inst.op
                && non_esc_ctors.contains(&inst.result)
            {
                *ctor_callees_count.entry(*callee).or_insert(0) += 1;
            }
        }
    }
    let mut kept_first_global: FxHashSet<String> = FxHashSet::default();
    let mut dead_cls_loads: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::LoadGlobal(g) = &inst.op
                && classes.contains_key(g)
                && ctor_callees_count.get(&inst.result).copied().unwrap_or(0)
                    == use_counts.get(&inst.result).copied().unwrap_or(0)
                && use_counts.get(&inst.result).copied().unwrap_or(0) > 0
            {
                if kept_first_global.insert(g.clone()) {
                    // Keep the very first LoadGlobal(g) to validate binding existence once.
                } else {
                    dead_cls_loads.insert(inst.result);
                }
            }
        }
    }

    // Rewrite every instruction in `func`!
    for bb in &mut func.blocks {
        let old = std::mem::take(&mut bb.insts);
        let mut new_insts = Vec::with_capacity(old.len() + 8);
        for inst in old {
            let res = inst.result;
            match &inst.op {
                IrOp::LoadGlobal(_) if dead_cls_loads.contains(&res) => {
                    new_insts.push(IrInst {
                        result: res,
                        ty: IrType::Dyn,
                        op: IrOp::ConstNone,
                    });
                }
                IrOp::CallDyn { args, .. } if non_esc_ctors.contains(&res) => {
                    if let Some((_, slots)) = val_field_slots.get(&res) {
                        for (&arg_v, &sl) in args.iter().zip(slots.iter()) {
                            let tmp = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            new_insts.push(IrInst {
                                result: tmp,
                                ty: IrType::Dyn,
                                op: IrOp::StoreLocal(sl, arg_v),
                            });
                        }
                    }
                    new_insts.push(IrInst {
                        result: res,
                        ty: IrType::Dyn,
                        op: IrOp::ConstNone,
                    });
                }
                IrOp::StoreLocal(loc, val) => {
                    if let (Some(dst_slots), Some((_, src_slots))) =
                        (loc_field_slots.get(loc), val_field_slots.get(val))
                    {
                        for (&src_s, &dst_s) in src_slots.iter().zip(dst_slots.iter()) {
                            let lv = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            new_insts.push(IrInst {
                                result: lv,
                                ty: IrType::Dyn,
                                op: IrOp::LoadLocal(src_s),
                            });
                            let sv = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            new_insts.push(IrInst {
                                result: sv,
                                ty: IrType::Dyn,
                                op: IrOp::StoreLocal(dst_s, lv),
                            });
                        }
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: IrOp::ConstNone,
                        });
                    } else {
                        new_insts.push(inst);
                    }
                }
                IrOp::LoadLocal(loc) if loc_field_slots.contains_key(loc) => {
                    new_insts.push(IrInst {
                        result: res,
                        ty: IrType::Dyn,
                        op: IrOp::ConstNone,
                    });
                }
                IrOp::GetAttr(obj, fname) => {
                    if let Some((cname, slots)) = val_field_slots.get(obj) {
                        let vc = &classes[cname];
                        if let Some(pos) = vc.fields.iter().position(|f| f == fname) {
                            new_insts.push(IrInst {
                                result: res,
                                ty: IrType::Dyn,
                                op: IrOp::LoadLocal(slots[pos]),
                            });
                            continue;
                        }
                        // Dead unused method GetAttr after devirtualization: replace with ConstNone!
                        if use_counts.get(&res).copied().unwrap_or(0) == 0 {
                            new_insts.push(IrInst {
                                result: res,
                                ty: IrType::Dyn,
                                op: IrOp::ConstNone,
                            });
                            continue;
                        }
                    }
                    new_insts.push(inst);
                }
                IrOp::SetAttr(obj, fname, val) => {
                    if let Some((cname, slots)) = val_field_slots.get(obj) {
                        let vc = &classes[cname];
                        if let Some(pos) = vc.fields.iter().position(|f| f == fname) {
                            new_insts.push(IrInst {
                                result: res,
                                ty: IrType::Dyn,
                                op: IrOp::StoreLocal(slots[pos], *val),
                            });
                            continue;
                        }
                    }
                    new_insts.push(inst);
                }
                _ => new_insts.push(inst),
            }
        }
        bb.insts = new_insts;
    }

    true
}
