//! Phase 13 Intra-Procedural Escape Analysis & Scalar Replacement of Aggregates (SROA).
//!
//! Discovers pure Python value classes (`class Vec2: def __init__(self, x, y): self.x = x; self.y = y`
//! along with pure field-accessing methods and `__add__`/`__sub__`/`__mul__` dunders), devirtualizes
//! and inlines methods on non-escaping instances, and replaces heap-allocated `PyInstance` objects
//! completely with local scalar slots (`loc$x`, `loc$y`, ...) guarded by `CheckGlobalEpoch && CheckTypeEpoch`.
//!
//! Subsequent `unbox` + `passes` immediately promote those scalar slots to native `f64`/`i64` CPU
//! registers, yielding zero-allocation native machine code on hot OOP/physics/raytracer loops!

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, Terminator,
    ValueId,
};

use crate::passes::{visit_op_uses_mut_pub, visit_op_uses_pub};

/// Discovered pure Python value class eligible for guarded devirtualization and SROA.
#[derive(Clone, Debug)]
struct ValueClass {
    fields: Vec<String>,
    methods: FxHashMap<String, FuncId>,
    /// Return `ValueClass` name for methods that unconditionally return a freshly constructed `ValueClass`.
    method_ret_cls: FxHashMap<String, String>,
}

/// Runs guarded value-class devirtualization, method inlining, and SROA across `module`.
pub fn sroa_module(module: &mut IrModule) {
    let classes = discover_value_classes(module);
    if classes.is_empty() {
        return;
    }
    let entry_id = module.entry;
    let fns_snapshot = module.functions.clone();
    for func in &mut module.functions {
        if func.is_specialized || func.id == entry_id {
            continue;
        }
        try_sroa_function(func, &classes, &fns_snapshot);
    }
}

/// Analyzes `module` to find top-level pure value classes with a simple `self.f = arg` `__init__`.
fn discover_value_classes(module: &IrModule) -> FxHashMap<String, ValueClass> {
    let mut out = FxHashMap::default();
    let entry = &module.functions[module.entry.index()];

    // Track `body_dict -> class_body_fn`, `MakeClass -> (name, body_dict)`, and single StoreGlobal.
    let mut dict_body_fn: FxHashMap<ValueId, FuncId> = FxHashMap::default();
    let mut class_defs: FxHashMap<ValueId, (String, ValueId)> = FxHashMap::default();
    let mut global_stores: FxHashMap<String, u32> = FxHashMap::default();
    let mut global_class_val: FxHashMap<String, ValueId> = FxHashMap::default();

    for bb in &entry.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::CallDirect { func, args } if args.len() == 1 => {
                    dict_body_fn.insert(args[0], *func);
                }
                IrOp::MakeClass {
                    name, bases, dict, ..
                } if bases.is_empty() => {
                    class_defs.insert(inst.result, (name.clone(), *dict));
                }
                IrOp::StoreGlobal(gname, val) => {
                    *global_stores.entry(gname.clone()).or_insert(0) += 1;
                    if class_defs.contains_key(val) {
                        global_class_val.insert(gname.clone(), *val);
                    }
                }
                _ => {}
            }
        }
    }

    for (cls_name, cls_val) in global_class_val {
        if global_stores.get(&cls_name).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some((_, body_dict)) = class_defs.get(&cls_val) else {
            continue;
        };
        let Some(&body_fn_id) = dict_body_fn.get(body_dict) else {
            continue;
        };
        let body_fn = &module.functions[body_fn_id.index()];

        let mut str_consts: FxHashMap<ValueId, String> = FxHashMap::default();
        let mut func_vals: FxHashMap<ValueId, FuncId> = FxHashMap::default();
        let mut method_map: FxHashMap<String, FuncId> = FxHashMap::default();
        let mut has_disqualifying_hook = false;

        for bb in &body_fn.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::ConstStr(s) => {
                        str_consts.insert(inst.result, s.clone());
                    }
                    IrOp::MakeFunc {
                        func,
                        captures,
                        defaults,
                        kw_defaults,
                        kwonly_count,
                        has_vararg,
                        has_kwarg,
                        ..
                    } if captures.is_empty()
                        && defaults.is_empty()
                        && kw_defaults.is_empty()
                        && *kwonly_count == 0
                        && !*has_vararg
                        && !*has_kwarg =>
                    {
                        func_vals.insert(inst.result, *func);
                    }
                    IrOp::SetItem(d, k, v) | IrOp::DictSet(d, k, v) => {
                        let _ = d;
                        if let Some(mname) = str_consts.get(k) {
                            if matches!(
                                mname.as_str(),
                                "__new__"
                                    | "__getattribute__"
                                    | "__getattr__"
                                    | "__setattr__"
                                    | "__delattr__"
                                    | "__del__"
                            ) {
                                has_disqualifying_hook = true;
                            }
                            if let Some(&fid) = func_vals.get(v) {
                                method_map.insert(mname.clone(), fid);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if has_disqualifying_hook {
            continue;
        }
        let Some(&init_fid) = method_map.get("__init__") else {
            continue;
        };
        let Some(fields) = parse_simple_init(&module.functions[init_fid.index()]) else {
            continue;
        };
        if fields.is_empty() || fields.len() > 8 {
            continue;
        }

        let mut pure_methods = FxHashMap::default();
        for (mname, fid) in method_map {
            if mname == "__init__" {
                continue;
            }
            let mf = &module.functions[fid.index()];
            if is_inlinable_value_method(mf) {
                pure_methods.insert(mname, fid);
            }
        }

        out.insert(
            cls_name,
            ValueClass {
                fields,
                methods: pure_methods,
                method_ret_cls: FxHashMap::default(),
            },
        );
    }

    // Populate `method_ret_cls` for methods that always return a direct `ValueClass` constructor!
    let known_arities: FxHashMap<String, usize> = out
        .iter()
        .map(|(k, v)| (k.clone(), v.fields.len()))
        .collect();
    for vc in out.values_mut() {
        let mut ret_map = FxHashMap::default();
        for (mname, &fid) in &vc.methods {
            if let Some(ret_cls) =
                infer_method_return_class(&module.functions[fid.index()], &known_arities)
            {
                ret_map.insert(mname.clone(), ret_cls);
            }
        }
        vc.method_ret_cls = ret_map;
    }

    out
}

/// Checks if every non-unwind `Return(v)` in `mf` directly returns a freshly constructed `ValueClass`.
fn infer_method_return_class(
    mf: &IrFunction,
    known_arities: &FxHashMap<String, usize>,
) -> Option<String> {
    let mut global_cls: FxHashMap<ValueId, String> = FxHashMap::default();
    let mut ctor_cls: FxHashMap<ValueId, String> = FxHashMap::default();
    for bb in &mf.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::LoadGlobal(g) if known_arities.contains_key(g) => {
                    global_cls.insert(inst.result, g.clone());
                }
                IrOp::CallDyn {
                    callee,
                    args,
                    kw_names,
                    ..
                } if kw_names.is_empty() => {
                    if let Some(cname) = global_cls.get(callee)
                        && known_arities.get(cname).copied() == Some(args.len())
                    {
                        ctor_cls.insert(inst.result, cname.clone());
                    }
                }
                IrOp::Copy(src) => {
                    if let Some(c) = ctor_cls.get(src).cloned() {
                        ctor_cls.insert(inst.result, c);
                    }
                }
                _ => {}
            }
        }
    }
    let mut ret_cls: Option<String> = None;
    for bb in &mf.blocks {
        if bb.id == BlockId(1) {
            continue;
        }
        if let Terminator::Return(rv) = bb.terminator {
            let c = ctor_cls.get(&rv)?;
            match &ret_cls {
                None => ret_cls = Some(c.clone()),
                Some(prev) if prev == c => {}
                Some(_) => return None,
            }
        }
    }
    ret_cls
}

/// Checks that `__init__(self, p1, ..., pK)` simply assigns `self.<f_i> = p_i` (in order `1..=K`).
fn parse_simple_init(init_fn: &IrFunction) -> Option<Vec<String>> {
    let arity = init_fn.param_types.len();
    if arity < 2 || init_fn.blocks.is_empty() {
        return None;
    }
    let mut param_of_val: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut param_of_loc: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut field_for_param: Vec<Option<String>> = vec![None; arity - 1];

    // Walk reachable blocks starting at entry (skipping unwind trampoline `BlockId(1)`).
    let mut visited = FxHashSet::default();
    let mut stack = vec![BlockId(0)];
    while let Some(bid) = stack.pop() {
        if !visited.insert(bid) {
            continue;
        }
        let bb = &init_fn.blocks[bid.index()];
        for inst in &bb.insts {
            match &inst.op {
                IrOp::Param(idx) => {
                    param_of_val.insert(inst.result, *idx);
                }
                IrOp::Copy(v) => {
                    if let Some(&p) = param_of_val.get(v) {
                        param_of_val.insert(inst.result, p);
                    }
                }
                IrOp::StoreLocal(loc, v) => {
                    if let Some(&p) = param_of_val.get(v) {
                        param_of_loc.insert(*loc, p);
                    } else {
                        return None;
                    }
                }
                IrOp::LoadLocal(loc) => {
                    if let Some(&p) = param_of_loc.get(loc) {
                        param_of_val.insert(inst.result, p);
                    }
                }
                IrOp::SetAttr(obj, fname, val) => {
                    if param_of_val.get(obj).copied() != Some(0) {
                        return None;
                    }
                    let p_idx = param_of_val.get(val).copied()?;
                    if p_idx == 0 || (p_idx as usize) >= arity {
                        return None;
                    }
                    let slot = (p_idx - 1) as usize;
                    if field_for_param[slot].is_some() {
                        return None;
                    }
                    field_for_param[slot] = Some(fname.clone());
                }
                IrOp::CheckExc | IrOp::SetLine(_) | IrOp::ConstNone => {}
                _ => return None,
            }
        }
        match bb.terminator {
            Terminator::Jump(t, _) => stack.push(t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                // Only allow exception-check branches whose `then_bb` is the unwind block (`BlockId(1)`).
                if then_bb == BlockId(1) {
                    stack.push(else_bb);
                } else {
                    return None;
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    let mut fields = Vec::with_capacity(arity - 1);
    let mut seen = FxHashSet::default();
    for f in field_for_param {
        let name = f?;
        if !seen.insert(name.clone()) {
            return None;
        }
        fields.push(name);
    }
    Some(fields)
}

fn is_inlinable_value_method(mf: &IrFunction) -> bool {
    if mf.param_types.is_empty()
        || mf.free_var_count != 0
        || mf.has_vararg
        || mf.has_kwarg
        || mf.kwonly_count != 0
        || mf.blocks.is_empty()
        || mf.blocks.len() > 48
    {
        return false;
    }
    let mut count = 0usize;
    for bb in &mf.blocks {
        for inst in &bb.insts {
            count += 1;
            if count > 120 {
                return false;
            }
            if matches!(
                inst.op,
                IrOp::MakeGenerator { .. }
                    | IrOp::GenSuspend { .. }
                    | IrOp::GenGetState(_)
                    | IrOp::Raise(_)
                    | IrOp::RaiseFrom(_, _)
                    | IrOp::PushHandledExc(_)
                    | IrOp::PopHandledExc
                    | IrOp::FrameSetLocal(_, _)
                    | IrOp::AssertFail(_)
                    | IrOp::StoreGlobal(_, _)
                    | IrOp::DelGlobal(_)
            ) {
                return false;
            }
        }
    }
    true
}

fn try_sroa_function(
    func: &mut IrFunction,
    classes: &FxHashMap<String, ValueClass>,
    all_fns: &[IrFunction],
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
fn infer_value_class_types(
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

/// Performs escape analysis and scalar replacement of non-escaping `ValueClass` allocations & locals!
fn run_scalar_replacement(func: &mut IrFunction, classes: &FxHashMap<String, ValueClass>) -> bool {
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
