//! 4-way polymorphic inline cache (PIC) method devirtualization and attribute preloading.

use std::sync::atomic::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BlockId, CmpKind, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, Terminator,
    ValueId,
};

use crate::passes::visit_op_uses_mut_pub;

use super::{NEXT_EXPLICIT_PIC_SLOT, is_eligible_func};

fn is_inlineable_pic_method(callee: &IrFunction) -> bool {
    if callee.blocks.is_empty()
        || callee.blocks.len() > 16
        || callee.free_var_count != 0
        || callee.return_type != IrType::Dyn
        || callee.param_types.is_empty()
        || callee.param_types.iter().any(|&t| t != IrType::Dyn)
    {
        return false;
    }
    if callee.locals.iter().any(|l| l.is_cell) {
        return false;
    }
    // Reject methods with block params (rare before mem2reg) or too many instructions.
    let mut inst_count = 0usize;
    for bb in &callee.blocks {
        if !bb.params.is_empty() {
            return false;
        }
        inst_count += bb.insts.len();
        if inst_count > 40 {
            return false;
        }
        for inst in &bb.insts {
            match &inst.op {
                IrOp::LoadGlobal(name) if name == "super" || name == "__class__" => return false,
                IrOp::LoadClosureEnv(_)
                | IrOp::MakeFunc { .. }
                | IrOp::MakeClass { .. }
                | IrOp::PrepareClass { .. }
                | IrOp::MakeGenerator { .. }
                | IrOp::GenGetState(_)
                | IrOp::GenSetState(_, _)
                | IrOp::GenLoadSlot(_, _)
                | IrOp::GenStoreSlot(_, _, _)
                | IrOp::GenSuspend { .. }
                | IrOp::GenFinish(_, _)
                | IrOp::GetAwaitable(_)
                | IrOp::SubIterSend(_, _)
                | IrOp::ImportModule(_)
                | IrOp::ImportFromAttr(_, _)
                | IrOp::ImportStar(_)
                | IrOp::FrameSetLocal(_, _)
                | IrOp::PushHandledExc(_)
                | IrOp::PopHandledExc
                | IrOp::GetExc
                | IrOp::ClearExc
                | IrOp::ExcMatches(_, _)
                | IrOp::ExcGroupSplit(_, _)
                | IrOp::Raise(_)
                | IrOp::RaiseFrom(_, _)
                | IrOp::AssertFail(_) => return false,
                IrOp::CallDirect { func: fid, .. } if *fid == callee.id => return false,
                _ => {}
            }
        }
    }
    true
}

/// Discovers plain positional methods defined on classes in `module`, keyed by `(method_name, arity)`.
fn discover_pic_method_candidates(module: &IrModule) -> FxHashMap<(String, usize), Vec<FuncId>> {
    let mut by_key: FxHashMap<(String, usize), Vec<FuncId>> = FxHashMap::default();

    for f in &module.functions {
        if f.param_names.first().map(String::as_str) != Some("__class_dict__") {
            continue;
        }
        let mut make_fns: FxHashMap<ValueId, FuncId> = FxHashMap::default();
        let mut const_strs: FxHashMap<ValueId, String> = FxHashMap::default();
        let mut local_fn: FxHashMap<LocalId, FuncId> = FxHashMap::default();
        let mut load_fn: FxHashMap<ValueId, FuncId> = FxHashMap::default();
        let mut dict_val: Option<ValueId> = None;
        let mut dict_local: Option<LocalId> = None;

        for bb in &f.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::Param(0) => {
                        dict_val = Some(inst.result);
                    }
                    IrOp::StoreLocal(loc, v) => {
                        if dict_val == Some(*v) {
                            dict_local = Some(*loc);
                        }
                        if let Some(&fid) = make_fns.get(v) {
                            local_fn.insert(*loc, fid);
                        }
                    }
                    IrOp::LoadLocal(loc) => {
                        if let Some(&fid) = local_fn.get(loc) {
                            load_fn.insert(inst.result, fid);
                        }
                    }
                    IrOp::ConstStr(s) => {
                        const_strs.insert(inst.result, s.clone());
                    }
                    IrOp::MakeFunc {
                        func: fid,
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
                        make_fns.insert(inst.result, *fid);
                    }
                    IrOp::DictSet(d, k, v) | IrOp::SetItem(d, k, v) => {
                        let is_cls_dict = dict_val == Some(*d)
                            || dict_local.is_some_and(|dl| {
                                f.blocks.iter().any(|b| {
                                    b.insts.iter().any(|i| {
                                        i.result == *d
                                            && matches!(i.op, IrOp::LoadLocal(l) if l == dl)
                                    })
                                })
                            });
                        if is_cls_dict
                            && let Some(mname) = const_strs.get(k)
                            && let Some(&fid) = make_fns.get(v).or_else(|| load_fn.get(v))
                            && let Some(callee) = module.functions.get(fid.index())
                            && is_inlineable_pic_method(callee)
                        {
                            let entry = by_key
                                .entry((mname.clone(), callee.param_types.len()))
                                .or_default();
                            if !entry.contains(&fid) {
                                entry.push(fid);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    by_key
}

pub(super) fn devirt_polymorphic_methods_module(module: &mut IrModule) -> bool {
    let candidates = discover_pic_method_candidates(module);
    if candidates.is_empty() {
        return false;
    }

    let snapshot = module.functions.clone();
    let mut changed = false;

    for idx in 0..module.functions.len() {
        let func = &mut module.functions[idx];
        if !is_eligible_func(func) || func.blocks.len() > 80 {
            continue;
        }
        if devirt_polymorphic_methods_in_fn(func, &snapshot, &candidates) {
            changed = true;
        }
    }

    changed
}

fn devirt_polymorphic_methods_in_fn(
    func: &mut IrFunction,
    all_fns: &[IrFunction],
    candidates: &FxHashMap<(String, usize), Vec<FuncId>>,
) -> bool {
    struct DevirtSite {
        bb_idx: usize,
        inst_idx: usize,
        obj: ValueId,
        attr: String,
        args: Vec<ValueId>,
        exc_bb: BlockId,
        cont_bb: BlockId,
        targets: Vec<FuncId>,
    }

    let mut sites: Vec<DevirtSite> = Vec::new();
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if sites.len() >= 6 {
            break;
        }
        let len = bb.insts.len();
        if len < 2 {
            continue;
        }
        let call_idx = len - 2;
        let IrOp::CallMethod {
            obj,
            attr,
            args,
            ic_slot: 0,
        } = &bb.insts[call_idx].op
        else {
            continue;
        };
        if !matches!(bb.insts[len - 1].op, IrOp::CheckExc) {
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
        if *cond != bb.insts[len - 1].result || !then_args.is_empty() || !else_args.is_empty() {
            continue;
        }
        let arity = args.len() + 1;
        let Some(tlist) = candidates.get(&(attr.clone(), arity)) else {
            continue;
        };
        if tlist.is_empty() || tlist.len() > 4 || tlist.contains(&func.id) {
            continue;
        }
        sites.push(DevirtSite {
            bb_idx,
            inst_idx: call_idx,
            obj: *obj,
            attr: attr.clone(),
            args: args.clone(),
            exc_bb: *then_bb,
            cont_bb: *else_bb,
            targets: tlist.clone(),
        });
    }

    if sites.is_empty() {
        return false;
    }

    for site in sites {
        let orig_res = func.blocks[site.bb_idx].insts[site.inst_idx].result;
        let orig_bb = func.blocks[site.bb_idx].id;
        let shared_slot = NEXT_EXPLICIT_PIC_SLOT.fetch_add(1, Ordering::Relaxed);

        let join_bb = func.new_block();
        let join_res = func.add_block_param(join_bb, IrType::Dyn);
        let fallback_bb = func.new_block();
        let fb_ok_bb = func.new_block();

        let plans: Vec<PicPreloadPlan> = site
            .targets
            .iter()
            .map(|&fid| collect_pic_preload_plan(&all_fns[fid.index()]))
            .collect();
        let mut spec_parts: Vec<String> = Vec::new();
        for (&fid, plan) in site.targets.iter().zip(&plans) {
            if !plan.attrs.is_empty() {
                let mut entry = format!("{}:{}", fid.0, plan.attrs.join(","));
                if plan.scalars_only {
                    entry.push('!');
                }
                spec_parts.push(entry);
            }
        }
        let preload_spec = spec_parts.join(";");

        func.blocks[site.bb_idx].insts.truncate(site.inst_idx);
        let fid_val = func.emit(
            orig_bb,
            IrType::Int64,
            IrOp::PicMethodId {
                obj: site.obj,
                attr: site.attr.clone(),
                ic_slot: shared_slot,
                preload_spec,
            },
        );

        let mut full_args = Vec::with_capacity(site.args.len() + 1);
        full_args.push(site.obj);
        full_args.extend_from_slice(&site.args);

        let mut cur_chk_bb = orig_bb;
        for (ti, (&target_fid, plan)) in site.targets.iter().zip(&plans).enumerate() {
            let arm_bb = func.new_block();
            let next_chk_bb = if ti + 1 == site.targets.len() {
                fallback_bb
            } else {
                func.new_block()
            };
            let c_fid = func.emit(
                cur_chk_bb,
                IrType::Int64,
                IrOp::ConstInt(i64::from(target_fid.0)),
            );
            let eq = func.emit(
                cur_chk_bb,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::Eq, fid_val, c_fid),
            );
            func.terminate(cur_chk_bb, Terminator::branch(eq, arm_bb, next_chk_bb));

            inline_pic_method_arm(
                func,
                &all_fns[target_fid.index()],
                &full_args,
                plan,
                arm_bb,
                site.exc_bb,
                join_bb,
            );
            cur_chk_bb = next_chk_bb;
        }

        // Cold fallback: invokes `CallMethod` sharing `shared_slot` (populates the 4-way PIC on
        // cold misses and preserves 100% monkey-patch, instance-shadow, megamorphic, and tracing parity!).
        let fb_r = func.emit(
            fallback_bb,
            IrType::Dyn,
            IrOp::CallMethod {
                obj: site.obj,
                attr: site.attr,
                args: site.args,
                ic_slot: shared_slot,
            },
        );
        let fb_exc = func.emit(fallback_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            fallback_bb,
            Terminator::branch(fb_exc, site.exc_bb, fb_ok_bb),
        );
        func.terminate(fb_ok_bb, Terminator::Jump(join_bb, vec![fb_r]));

        func.blocks[join_bb.index()].insts.push(IrInst {
            result: orig_res,
            ty: IrType::Dyn,
            op: IrOp::Copy(join_res),
        });
        func.terminate(join_bb, Terminator::jump(site.cont_bb));
    }

    true
}

#[derive(Default)]
struct PicPreloadPlan {
    attrs: Vec<String>,
    scalars_only: bool,
    val_slot: FxHashMap<ValueId, u8>,
    elide_exc_blocks: FxHashSet<BlockId>,
}

/// Scans a tiny method's leading linear CFG chain to identify up to 4 `self.<attr>` reads that
/// can be preloaded in the same lock hold as `PicMethodId`, eliminating per-attribute `getattr_ic`
/// and `check_exc` calls while preserving 100% exact Python side-effect ordering.
fn collect_pic_preload_plan(callee: &IrFunction) -> PicPreloadPlan {
    let mut plan = PicPreloadPlan::default();
    if callee.blocks.is_empty() {
        return plan;
    }

    // Identify `self` (Param 0) and any single-store `self` local.
    let mut param_of_val: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut store_cnt: FxHashMap<LocalId, usize> = FxHashMap::default();
    let mut self_locals: FxHashSet<LocalId> = FxHashSet::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            if let IrOp::Param(pi) = inst.op {
                param_of_val.insert(inst.result, pi as usize);
            }
            if let IrOp::StoreLocal(loc, val) = inst.op {
                *store_cnt.entry(loc).or_insert(0) += 1;
                if param_of_val.get(&val) == Some(&0) {
                    self_locals.insert(loc);
                }
            }
        }
    }
    self_locals.retain(|loc| store_cnt.get(loc).copied().unwrap_or(0) == 1);

    let mut self_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::Param(0) => {
                    self_vals.insert(inst.result);
                }
                IrOp::LoadLocal(loc) if self_locals.contains(&loc) => {
                    self_vals.insert(inst.result);
                }
                _ => {}
            }
        }
    }

    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut pure_self_derived: FxHashSet<ValueId> = FxHashSet::default();
    let mut seen_self_op = false;
    let mut cur_bb = BlockId(0);

    while visited.insert(cur_bb) {
        let bb = &callee.blocks[cur_bb.index()];
        let mut stop = false;
        let mut last_preloaded_exc = false;
        let len = bb.insts.len();

        for (ii, inst) in bb.insts.iter().enumerate() {
            match &inst.op {
                IrOp::Param(_) | IrOp::SetLine(_) | IrOp::StoreLocal(_, _) | IrOp::LoadLocal(_) => {
                    if let IrOp::StoreLocal(l, v) = inst.op
                        && !self_locals.contains(&l)
                        && !param_of_val.contains_key(&v)
                    {
                        stop = true;
                        break;
                    }
                }
                IrOp::ConstInt(_) | IrOp::ConstFloat(_) | IrOp::ConstBool(_) | IrOp::ConstNone => {
                    pure_self_derived.insert(inst.result);
                }
                IrOp::BoxInt(a) | IrOp::BoxFloat(a) | IrOp::BoxBool(a) | IrOp::Copy(a) => {
                    if pure_self_derived.contains(a) {
                        pure_self_derived.insert(inst.result);
                    }
                }
                IrOp::GetAttr(obj, aname)
                    if self_vals.contains(obj)
                        && !aname.is_empty()
                        && !aname.contains([',', ';', ':', '!'])
                        && ii + 2 == len
                        && matches!(bb.insts[len - 1].op, IrOp::CheckExc) =>
                {
                    let slot = if let Some(pos) = plan.attrs.iter().position(|s| s == aname) {
                        pos as u8
                    } else if plan.attrs.len() < 4 {
                        let s = plan.attrs.len() as u8;
                        plan.attrs.push(aname.clone());
                        s
                    } else {
                        stop = true;
                        break;
                    };
                    if seen_self_op {
                        plan.scalars_only = true;
                    }
                    plan.val_slot.insert(inst.result, slot);
                    pure_self_derived.insert(inst.result);
                    plan.elide_exc_blocks.insert(cur_bb);
                    last_preloaded_exc = true;
                }
                IrOp::DynBinOp(_, a, b)
                    if pure_self_derived.contains(a) && pure_self_derived.contains(b) =>
                {
                    seen_self_op = true;
                    pure_self_derived.insert(inst.result);
                }
                IrOp::DynUnaryOp(_, a) if pure_self_derived.contains(a) => {
                    seen_self_op = true;
                    pure_self_derived.insert(inst.result);
                }
                IrOp::CheckExc if ii + 1 == len => {}
                _ => {
                    stop = true;
                    break;
                }
            }
        }

        if stop {
            break;
        }
        match bb.terminator {
            Terminator::Jump(next_bb, _) => cur_bb = next_bb,
            Terminator::Branch { cond, else_bb, .. }
                if last_preloaded_exc
                    || (len >= 1
                        && matches!(bb.insts[len - 1].op, IrOp::CheckExc)
                        && bb.insts[len - 1].result == cond) =>
            {
                cur_bb = else_bb;
            }
            _ => break,
        }
    }

    plan
}

/// Inlines `callee` into `arm_bb` for a compiled 4-way PIC arm, eliding single-store parameter
/// locals (`self`, `k`) directly to caller SSA values, lowering preloaded `GetAttr(self, ...)`
/// reads to zero-FFI `PicPreload(slot)`, and routing `CheckExc` unwinds to `exc_bb`.
#[allow(clippy::too_many_arguments)]
fn inline_pic_method_arm(
    caller: &mut IrFunction,
    callee: &IrFunction,
    call_args: &[ValueId],
    preload: &PicPreloadPlan,
    arm_bb: BlockId,
    exc_bb: BlockId,
    join_bb: BlockId,
) {
    // Detect single-store parameter locals (`StoreLocal(l, Param(p))` with no other stores to `l`)
    // so `self` / `k` never touch stack slots or refcounts inside the inlined hot path!
    let mut param_of_val: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut store_cnt: FxHashMap<LocalId, usize> = FxHashMap::default();
    let mut single_param_local: FxHashMap<LocalId, usize> = FxHashMap::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            if let IrOp::Param(pi) = inst.op {
                param_of_val.insert(inst.result, pi as usize);
            }
            if let IrOp::StoreLocal(loc, val) = inst.op {
                *store_cnt.entry(loc).or_insert(0) += 1;
                if let Some(&pi) = param_of_val.get(&val) {
                    single_param_local.insert(loc, pi);
                }
            }
        }
    }
    single_param_local.retain(|loc, _| store_cnt.get(loc).copied().unwrap_or(0) == 1);

    // Map remaining callee locals to fresh private caller locals.
    let tag = caller.locals.len();
    let mut loc_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for (li, decl) in callee.locals.iter().enumerate() {
        let old_l = LocalId(li as u32);
        if single_param_local.contains_key(&old_l) {
            continue;
        }
        let new_l = caller.new_local(format!("__pic_l_{tag}_{li}"), decl.ty, None, false, false);
        loc_map.insert(old_l, new_l);
    }

    // Identify callee exception-unwind blocks (`CheckExc` then-targets) so they route straight to `exc_bb`.
    let mut exc_check_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::CheckExc) {
                exc_check_vals.insert(inst.result);
            }
        }
    }

    // Allocate caller blocks for every callee block (`callee bb0` starts right inside `arm_bb`).
    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    bb_map.insert(BlockId(0), arm_bb);
    for bb in &callee.blocks {
        if bb.id != BlockId(0) {
            bb_map.insert(bb.id, caller.new_block());
        }
    }

    // Map all callee ValueIds to fresh caller ValueIds (or directly to `call_args[pi]`!).
    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::Param(pi) => {
                    val_map.insert(inst.result, call_args[pi as usize]);
                }
                IrOp::LoadLocal(loc) if single_param_local.contains_key(&loc) => {
                    let pi = single_param_local[&loc];
                    val_map.insert(inst.result, call_args[pi]);
                }
                _ => {
                    let nv = ValueId(caller.next_value);
                    caller.next_value = caller.next_value.saturating_add(1);
                    val_map.insert(inst.result, nv);
                }
            }
        }
    }

    for bb in &callee.blocks {
        let new_bb = bb_map[&bb.id];
        let elide_exc = preload.elide_exc_blocks.contains(&bb.id);
        let mut out_insts: Vec<IrInst> = Vec::with_capacity(bb.insts.len());
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst.op {
                IrOp::Param(_) | IrOp::SetLine(_) => continue,
                IrOp::StoreLocal(loc, _) | IrOp::LoadLocal(loc)
                    if single_param_local.contains_key(&loc) =>
                {
                    continue;
                }
                IrOp::CheckExc if elide_exc && ii + 1 == bb.insts.len() => continue,
                _ => {}
            }
            if let Some(&slot) = preload.val_slot.get(&inst.result) {
                out_insts.push(IrInst {
                    result: val_map[&inst.result],
                    ty: IrType::Dyn,
                    op: IrOp::PicPreload(slot),
                });
                continue;
            }
            let mut op = inst.op.clone();
            visit_op_uses_mut_pub(&mut op, |u| {
                if let Some(&mapped) = val_map.get(u) {
                    *u = mapped;
                }
            });
            match &mut op {
                IrOp::LoadLocal(l) | IrOp::StoreLocal(l, _) => {
                    if let Some(&ml) = loc_map.get(l) {
                        *l = ml;
                    }
                }
                _ => {}
            }
            out_insts.push(IrInst {
                result: val_map[&inst.result],
                ty: inst.ty,
                op,
            });
        }

        let new_term = match &bb.terminator {
            Terminator::Jump(t, _) => Terminator::jump(bb_map[t]),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => {
                if elide_exc && exc_check_vals.contains(cond) {
                    Terminator::jump(bb_map[else_bb])
                } else {
                    let mapped_cond = val_map.get(cond).copied().unwrap_or(*cond);
                    let mapped_then = if exc_check_vals.contains(cond) {
                        exc_bb
                    } else {
                        bb_map[then_bb]
                    };
                    Terminator::branch(mapped_cond, mapped_then, bb_map[else_bb])
                }
            }
            Terminator::Return(rv) => {
                let mapped_rv = val_map.get(rv).copied().unwrap_or(*rv);
                Terminator::Jump(join_bb, vec![mapped_rv])
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };

        caller.blocks[new_bb.index()].insts = out_insts;
        caller.blocks[new_bb.index()].terminator = new_term;
    }
}
