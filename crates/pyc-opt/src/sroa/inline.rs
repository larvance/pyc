//! Value-class type inference, method devirtualization, and callee body splicing.

use pyc_ir::{
    BinOpKind, BlockId, FuncId, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::passes::visit_op_uses_mut_pub;

use super::ValueClass;
use super::replace::run_scalar_replacement;

pub(super) fn try_sroa_function(
    func: &mut IrFunction,
    classes: &FxHashMap<String, ValueClass>,
    all_fns: &[IrFunction],
    in_place_entry: bool,
) {
    // Quick pre-check: does `func` construct any discovered `ValueClass`?
    let has_ctor_call = func.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(&i.op, IrOp::LoadGlobal(g) if classes.contains_key(g)))
    });
    if !has_ctor_call {
        return;
    }

    // For `<module>` in-place SROA, verify every `LoadGlobal(cls)` for a discovered ValueClass
    // is dominated by its defining `StoreGlobal(cls, _)` so we never skip a NameError.
    if in_place_entry {
        let dom = crate::mem2reg::DomTree::build(func);
        let mut cls_store_pos: FxHashMap<&str, (BlockId, usize)> = FxHashMap::default();
        for bb in &func.blocks {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrOp::StoreGlobal(ref g, _) = inst.op
                    && classes.contains_key(g)
                {
                    cls_store_pos.insert(g.as_str(), (bb.id, ii));
                }
            }
        }
        for bb in &func.blocks {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrOp::LoadGlobal(ref g) = inst.op
                    && classes.contains_key(g)
                {
                    let Some(&(sbb, sii)) = cls_store_pos.get(g.as_str()) else {
                        return;
                    };
                    let dom_ok = if sbb == bb.id {
                        sii < ii
                    } else {
                        dom.dominates(sbb, bb.id)
                    };
                    if !dom_ok {
                        return;
                    }
                }
            }
        }
    }

    // Work on a speculative clone of `func`. Only commit guarded fast/slow split if SROA actually
    // eliminates at least one `ValueClass` heap allocation or devirtualizes at least one method!
    let mut fast = func.clone();
    let mut did_transform = false;

    // Step 1: Iterative devirtualization & inlining of value-class methods and binary dunders!
    for _round in 0..16 {
        let (val_cls, _loc_cls) = infer_value_class_types(&fast, classes);
        let site = find_devirt_site(&fast, &val_cls, classes);
        let Some((bb_idx, inst_idx, method_fid, arg_vals)) = site else {
            break;
        };
        let callee = &all_fns[method_fid.index()];
        splice_method_inline(&mut fast, bb_idx, inst_idx, callee, &arg_vals);
        did_transform = true;
    }

    // Step 2: Escape analysis & Scalar Replacement of non-escaping `ValueClass` allocations/locals!
    if run_scalar_replacement(&mut fast, classes) {
        did_transform = true;
    }

    if !did_transform {
        return;
    }

    if in_place_entry {
        *func = fast;
        return;
    }

    // Soundness guard: an entry-level `CheckGlobalEpoch && CheckTypeEpoch` check is ONLY valid
    // if `fast` cannot itself mutate globals or class attributes mid-function!
    let fast_mutates_world = fast.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            matches!(
                inst.op,
                IrOp::StoreGlobal(_, _)
                    | IrOp::DelGlobal(_)
                    | IrOp::MakeClass { .. }
                    | IrOp::SetAttr(_, _, _)
            )
        })
    });
    if fast_mutates_world {
        return;
    }

    // Commit guarded entry dispatch:
    //   entry_bb: if CheckGlobalEpoch && CheckTypeEpoch { goto fast_entry } else { goto orig_entry }
    // Keep all original blocks untouched as the slow fallback path!
    let orig_entry_offset = u32::try_from(fast.blocks.len()).unwrap_or(0);
    let orig_local_offset = u32::try_from(fast.locals.len()).unwrap_or(0);
    let orig_val_offset = fast.next_value;

    // Clone original locals with shifted IDs.
    let mut orig_local_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for decl in &func.locals {
        let nl = fast.new_local(
            format!("__slow_{}", decl.name),
            decl.ty,
            decl.annotated_ty,
            false,
            decl.is_cell,
        );
        orig_local_map.insert(decl.id, nl);
    }
    let _ = orig_local_offset;

    // Clone original blocks with shifted BlockIds & ValueIds.
    let mut orig_val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let nv = ValueId(fast.next_value);
            fast.next_value = fast.next_value.saturating_add(1);
            orig_val_map.insert(inst.result, nv);
        }
    }
    let _ = orig_val_offset;

    for bb in &func.blocks {
        let mut cloned = bb.clone();
        cloned.id = BlockId(bb.id.0 + orig_entry_offset);
        for inst in &mut cloned.insts {
            inst.result = orig_val_map[&inst.result];
            visit_op_uses_mut_pub(&mut inst.op, |v| {
                if let Some(&mv) = orig_val_map.get(v) {
                    *v = mv;
                }
            });
            match &mut inst.op {
                IrOp::LoadLocal(l) | IrOp::StoreLocal(l, _) => {
                    if let Some(&nl) = orig_local_map.get(l) {
                        *l = nl;
                    }
                }
                _ => {}
            }
        }
        cloned.terminator = match cloned.terminator {
            Terminator::Jump(t, _) => Terminator::jump(BlockId(t.0 + orig_entry_offset)),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => Terminator::Branch {
                cond: orig_val_map.get(&cond).copied().unwrap_or(cond),
                then_bb: BlockId(then_bb.0 + orig_entry_offset),
                else_bb: BlockId(else_bb.0 + orig_entry_offset),
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
            Terminator::Return(rv) => {
                Terminator::Return(orig_val_map.get(&rv).copied().unwrap_or(rv))
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };
        fast.blocks.push(cloned);
    }

    // Shift ALL blocks in `fast` by +2 so `BlockId(0)` is our epoch guard entry and `BlockId(1)` is `chk_t_bb`!
    let guard_shift = 2u32;
    let fast_entry_bb = BlockId(guard_shift);
    let orig_entry_bb = BlockId(orig_entry_offset + guard_shift);

    for bb in &mut fast.blocks {
        bb.id = BlockId(bb.id.0 + guard_shift);
        match &mut bb.terminator {
            Terminator::Jump(t, _) => *t = BlockId(t.0 + guard_shift),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                *then_bb = BlockId(then_bb.0 + guard_shift);
                *else_bb = BlockId(else_bb.0 + guard_shift);
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    let g_val = ValueId(fast.next_value);
    fast.next_value = fast.next_value.saturating_add(1);
    let t_val = ValueId(fast.next_value);
    fast.next_value = fast.next_value.saturating_add(1);

    let guard_bb0 = pyc_ir::BasicBlock {
        id: BlockId(0),
        params: Vec::new(),
        insts: vec![IrInst {
            result: g_val,
            ty: IrType::Bool,
            op: IrOp::CheckGlobalEpoch,
        }],
        terminator: Terminator::branch(g_val, BlockId(1), orig_entry_bb),
    };
    let guard_bb1 = pyc_ir::BasicBlock {
        id: BlockId(1),
        params: Vec::new(),
        insts: vec![IrInst {
            result: t_val,
            ty: IrType::Bool,
            op: IrOp::CheckTypeEpoch,
        }],
        terminator: Terminator::branch(t_val, fast_entry_bb, orig_entry_bb),
    };

    let mut final_blocks = Vec::with_capacity(fast.blocks.len() + 2);
    final_blocks.push(guard_bb0);
    final_blocks.push(guard_bb1);
    final_blocks.extend(fast.blocks);
    fast.blocks = final_blocks;

    *func = fast;
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LatticeCls {
    Unseen,
    Class(String),
    Unknown,
}

impl LatticeCls {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Unseen, x) | (x, Self::Unseen) => x.clone(),
            (Self::Class(a), Self::Class(b)) if a == b => Self::Class(a.clone()),
            _ => Self::Unknown,
        }
    }
}

/// Fixed-point intra-procedural class inference (`ValueId -> ValueClass name`, `LocalId -> ValueClass name`).
pub(super) fn infer_value_class_types(
    func: &IrFunction,
    classes: &FxHashMap<String, ValueClass>,
) -> (
    FxHashMap<ValueId, String>,
    FxHashMap<LocalId, Option<String>>,
) {
    let mut global_cls_name: FxHashMap<ValueId, String> = FxHashMap::default();
    let mut getattr_defs: FxHashMap<ValueId, (ValueId, String)> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::LoadGlobal(g) if classes.contains_key(g) => {
                    global_cls_name.insert(inst.result, g.clone());
                }
                IrOp::GetAttr(obj, name) => {
                    getattr_defs.insert(inst.result, (*obj, name.clone()));
                }
                _ => {}
            }
        }
    }

    let mut val_lat: FxHashMap<ValueId, LatticeCls> = FxHashMap::default();
    let mut loc_lat: FxHashMap<LocalId, LatticeCls> = FxHashMap::default();

    for decl in &func.locals {
        if decl.is_cell || decl.is_param {
            loc_lat.insert(decl.id, LatticeCls::Unknown);
        }
    }

    for _iter in 0..16 {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                let next_val: Option<LatticeCls> = match &inst.op {
                    IrOp::CallDyn {
                        callee,
                        args,
                        kw_names,
                        ..
                    } if kw_names.is_empty() => {
                        if let Some(cname) = global_cls_name.get(callee)
                            && let Some(vc) = classes.get(cname)
                            && args.len() == vc.fields.len()
                        {
                            Some(LatticeCls::Class(cname.clone()))
                        } else if let Some((recv, mname)) = getattr_defs.get(callee) {
                            match val_lat.get(recv).unwrap_or(&LatticeCls::Unseen) {
                                LatticeCls::Unseen => Some(LatticeCls::Unseen),
                                LatticeCls::Class(cname) => {
                                    if let Some(vc) = classes.get(cname)
                                        && let Some(rc) = vc.method_ret_cls.get(mname)
                                    {
                                        Some(LatticeCls::Class(rc.clone()))
                                    } else {
                                        Some(LatticeCls::Unknown)
                                    }
                                }
                                LatticeCls::Unknown => Some(LatticeCls::Unknown),
                            }
                        } else {
                            Some(LatticeCls::Unknown)
                        }
                    }
                    IrOp::DynBinOp(kind, lhs, _) => {
                        let dunder = match kind {
                            BinOpKind::Add => Some("__add__"),
                            BinOpKind::Sub => Some("__sub__"),
                            BinOpKind::Mul => Some("__mul__"),
                            _ => None,
                        };
                        if let Some(dname) = dunder {
                            match val_lat.get(lhs).unwrap_or(&LatticeCls::Unseen) {
                                LatticeCls::Unseen => Some(LatticeCls::Unseen),
                                LatticeCls::Class(cname) => {
                                    if let Some(vc) = classes.get(cname)
                                        && let Some(rc) = vc.method_ret_cls.get(dname)
                                    {
                                        Some(LatticeCls::Class(rc.clone()))
                                    } else {
                                        Some(LatticeCls::Unknown)
                                    }
                                }
                                LatticeCls::Unknown => Some(LatticeCls::Unknown),
                            }
                        } else {
                            Some(LatticeCls::Unknown)
                        }
                    }
                    IrOp::Copy(v) => Some(val_lat.get(v).cloned().unwrap_or(LatticeCls::Unseen)),
                    IrOp::LoadLocal(loc) => {
                        Some(loc_lat.get(loc).cloned().unwrap_or(LatticeCls::Unseen))
                    }
                    IrOp::StoreLocal(loc, v) => {
                        let rhs = val_lat.get(v).cloned().unwrap_or(LatticeCls::Unseen);
                        let cur = loc_lat.get(loc).cloned().unwrap_or(LatticeCls::Unseen);
                        let joined = cur.join(&rhs);
                        if joined != cur {
                            loc_lat.insert(*loc, joined);
                            changed = true;
                        }
                        None
                    }
                    _ => Some(LatticeCls::Unknown),
                };

                if let Some(nv) = next_val {
                    let cur = val_lat
                        .get(&inst.result)
                        .cloned()
                        .unwrap_or(LatticeCls::Unseen);
                    let joined = cur.join(&nv);
                    if joined != cur {
                        val_lat.insert(inst.result, joined);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut val_cls = FxHashMap::default();
    for (v, lat) in val_lat {
        if let LatticeCls::Class(c) = lat {
            val_cls.insert(v, c);
        }
    }
    let mut loc_cls = FxHashMap::default();
    for (l, lat) in loc_lat {
        match lat {
            LatticeCls::Class(c) => {
                loc_cls.insert(l, Some(c));
            }
            LatticeCls::Unknown => {
                loc_cls.insert(l, None);
            }
            LatticeCls::Unseen => {}
        }
    }
    (val_cls, loc_cls)
}

fn find_devirt_site(
    func: &IrFunction,
    val_cls: &FxHashMap<ValueId, String>,
    classes: &FxHashMap<String, ValueClass>,
) -> Option<(usize, usize, FuncId, Vec<ValueId>)> {
    let mut getattr_defs: FxHashMap<ValueId, (ValueId, String)> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::GetAttr(obj, name) = &inst.op {
                getattr_defs.insert(inst.result, (*obj, name.clone()));
            }
        }
    }

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        for (inst_idx, inst) in bb.insts.iter().enumerate() {
            match &inst.op {
                IrOp::CallDyn {
                    callee,
                    args,
                    kw_names,
                    ..
                } if kw_names.is_empty() => {
                    if let Some((recv, mname)) = getattr_defs.get(callee)
                        && let Some(cname) = val_cls.get(recv)
                        && let Some(vc) = classes.get(cname)
                        && let Some(&mfid) = vc.methods.get(mname)
                    {
                        let mut full_args = Vec::with_capacity(1 + args.len());
                        full_args.push(*recv);
                        full_args.extend(args.iter().copied());
                        return Some((bb_idx, inst_idx, mfid, full_args));
                    }
                }
                IrOp::DynBinOp(kind, lhs, rhs) => {
                    let dunder = match kind {
                        BinOpKind::Add => "__add__",
                        BinOpKind::Sub => "__sub__",
                        BinOpKind::Mul => "__mul__",
                        _ => continue,
                    };
                    if let Some(cname) = val_cls.get(lhs)
                        && let Some(vc) = classes.get(cname)
                        && let Some(&mfid) = vc.methods.get(dunder)
                    {
                        return Some((bb_idx, inst_idx, mfid, vec![*lhs, *rhs]));
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn splice_method_inline(
    caller: &mut IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    callee: &IrFunction,
    call_args: &[ValueId],
) {
    if call_args.len() != callee.param_types.len() {
        return;
    }
    let orig_inst = caller.blocks[bb_idx].insts[inst_idx].clone();
    let orig_term = std::mem::replace(
        &mut caller.blocks[bb_idx].terminator,
        Terminator::Unreachable,
    );
    let tail_insts = caller.blocks[bb_idx].insts.split_off(inst_idx + 1);
    let _removed = caller.blocks[bb_idx].insts.pop();

    let caller_exc_target = match (&tail_insts[..], &orig_term) {
        ([only], Terminator::Branch { cond, then_bb, .. })
            if matches!(only.op, IrOp::CheckExc) && *cond == only.result =>
        {
            Some(*then_bb)
        }
        _ => None,
    };

    let cont_bb = caller.new_block();
    let ret_slot = caller.new_local(
        format!("__sroa_mret_{}", caller.locals.len()),
        orig_inst.ty,
        None,
        false,
        false,
    );

    let mut local_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for decl in &callee.locals {
        let nl = caller.new_local(
            format!("__sroa_m_{}_{}", callee.name, decl.name),
            decl.ty,
            decl.annotated_ty,
            false,
            decl.is_cell,
        );
        local_map.insert(decl.id, nl);
    }

    // Collect reachable callee blocks.
    let mut reachable = FxHashSet::default();
    let mut stack = vec![BlockId(0)];
    while let Some(bid) = stack.pop() {
        if !reachable.insert(bid) {
            continue;
        }
        if let Some(bb) = callee.blocks.get(bid.index()) {
            match bb.terminator {
                Terminator::Jump(t, _) => stack.push(t),
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    stack.push(then_bb);
                    stack.push(else_bb);
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
    }

    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for cbb in &callee.blocks {
        if !reachable.contains(&cbb.id) {
            continue;
        }
        let nb = caller.new_block();
        bb_map.insert(cbb.id, nb);
    }

    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for cbb in &callee.blocks {
        if !reachable.contains(&cbb.id) {
            continue;
        }
        for ci in &cbb.insts {
            if let IrOp::Param(idx) = ci.op
                && let Some(&av) = call_args.get(idx as usize)
            {
                val_map.insert(ci.result, av);
                continue;
            }
            let nv = ValueId(caller.next_value);
            caller.next_value = caller.next_value.saturating_add(1);
            val_map.insert(ci.result, nv);
        }
    }

    for cbb in &callee.blocks {
        if !reachable.contains(&cbb.id) {
            continue;
        }
        let target_bb = bb_map[&cbb.id];
        let is_unwind = cbb.id == BlockId(1)
            && cbb.insts.len() == 1
            && matches!(cbb.insts[0].op, IrOp::ConstNone)
            && matches!(cbb.terminator, Terminator::Return(v) if v == cbb.insts[0].result);
        if is_unwind {
            if let Some(exc_bb) = caller_exc_target {
                caller.blocks[target_bb.index()].terminator = Terminator::jump(exc_bb);
            } else {
                let none_v = caller.emit(target_bb, IrType::Dyn, IrOp::ConstNone);
                caller.blocks[target_bb.index()].terminator = Terminator::Return(none_v);
            }
            continue;
        }
        let mut new_insts = Vec::with_capacity(cbb.insts.len());
        for ci in &cbb.insts {
            if matches!(ci.op, IrOp::Param(_) | IrOp::SetLine(_)) {
                continue;
            }
            let mut op = ci.op.clone();
            visit_op_uses_mut_pub(&mut op, |v| {
                if let Some(&mv) = val_map.get(v) {
                    *v = mv;
                }
            });
            match &mut op {
                IrOp::LoadLocal(l) | IrOp::StoreLocal(l, _) => {
                    if let Some(&nl) = local_map.get(l) {
                        *l = nl;
                    }
                }
                _ => {}
            }
            new_insts.push(IrInst {
                result: val_map[&ci.result],
                ty: ci.ty,
                op,
            });
        }
        caller.blocks[target_bb.index()].insts = new_insts;
        let new_term = match cbb.terminator {
            Terminator::Jump(t, _) => Terminator::jump(bb_map[&t]),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => Terminator::Branch {
                cond: val_map.get(&cond).copied().unwrap_or(cond),
                then_bb: bb_map[&then_bb],
                else_bb: bb_map[&else_bb],
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
            Terminator::Return(rv) => {
                let mrv = val_map.get(&rv).copied().unwrap_or(rv);
                caller.emit(target_bb, IrType::Dyn, IrOp::StoreLocal(ret_slot, mrv));
                Terminator::jump(cont_bb)
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };
        caller.blocks[target_bb.index()].terminator = new_term;
    }

    let prefix_bb = BlockId(u32::try_from(bb_idx).unwrap_or(0));
    caller.terminate(prefix_bb, Terminator::jump(bb_map[&BlockId(0)]));
    caller.blocks[cont_bb.index()].insts.push(IrInst {
        result: orig_inst.result,
        ty: orig_inst.ty,
        op: IrOp::LoadLocal(ret_slot),
    });
    caller.blocks[cont_bb.index()].insts.extend(tail_insts);
    caller.blocks[cont_bb.index()].terminator = orig_term;
}
