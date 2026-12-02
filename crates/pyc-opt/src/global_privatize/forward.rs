//! Whole-module global forwarding, lambda/function devirtualization, constant-global propagation,
//! epoch folding, and dead `<module>` `StoreGlobal` elimination (`--fglobal-opt`).

use pyc_ir::{BlockId, FuncId, IrInst, IrModule, IrOp, IrType, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::mem2reg::DomTree;

use super::analysis::{ConstGlobalVal, ModuleEnvAnalysis, is_pure_stdlib_module};

/// Computes the set of [`FuncId`]s reachable from `module.entry` via `CallDirect`, `MakeFunc`,
/// `MakeGenerator`, `deopt_fallback`, and `PicMethodId::preload_spec`.
pub fn compute_reachable_functions(module: &IrModule) -> FxHashSet<FuncId> {
    let mut visited: FxHashSet<FuncId> = FxHashSet::default();
    let mut work: Vec<FuncId> = Vec::new();
    if module.entry.index() < module.functions.len() {
        visited.insert(module.entry);
        work.push(module.entry);
    }

    while let Some(fid) = work.pop() {
        let Some(func) = module.functions.get(fid.index()) else {
            continue;
        };
        if let Some(fb) = func.deopt_fallback
            && fb.index() < module.functions.len()
            && visited.insert(fb)
        {
            work.push(fb);
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::CallDirect { func: callee, .. } | IrOp::MakeFunc { func: callee, .. } => {
                        if callee.index() < module.functions.len() && visited.insert(*callee) {
                            work.push(*callee);
                        }
                    }
                    IrOp::MakeGenerator { resume_func, .. } => {
                        if resume_func.index() < module.functions.len()
                            && visited.insert(*resume_func)
                        {
                            work.push(*resume_func);
                        }
                    }
                    IrOp::PicMethodId { preload_spec, .. } if !preload_spec.is_empty() => {
                        for entry in preload_spec.split(';') {
                            if let Some((fid_str, _)) = entry.split_once(':')
                                && let Ok(id) = fid_str.parse::<u32>()
                            {
                                let f = FuncId(id);
                                if f.index() < module.functions.len() && visited.insert(f) {
                                    work.push(f);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    visited
}

/// Performs sound CFG-wide forward dataflow in `<module>` to:
/// 1. Forward `StoreGlobal(k, v)` -> `LoadGlobal(k)` as `Copy(v)` whenever no intervening
///    instruction can clobber `k` and `def_bb(v)` dominates the load.
/// 2. Devirtualize `CallDyn { callee, args }` -> `CallDirect { func, args }` when `callee`
///    resolves to a capture-free, default-free, fixed-arity `MakeFunc` (including `f = lambda ...`).
///
/// Returns `true` if any instruction in `<module>` was rewritten.
pub fn forward_module_globals(module: &mut IrModule, env: &ModuleEnvAnalysis) -> bool {
    if module.uses_tracing
        || module.trace_enabled
        || module.uses_frame_introspection
        || env.has_dynamic_global_escape
    {
        return false;
    }
    let entry_idx = module.entry.index();
    let Some(entry_fn) = module.functions.get(entry_idx) else {
        return false;
    };
    if entry_fn.blocks.is_empty() || entry_fn.frame_layout.is_some() {
        return false;
    }

    // Precompute which functions are directly callable via `CallDirect` from a `CallDyn` site.
    // Maps `FuncId -> expected_arity` for capture-free, default-free, all-Dyn functions.
    let mut direct_callable_arity: FxHashMap<FuncId, usize> = FxHashMap::default();
    for f in &module.functions {
        if f.free_var_count == 0
            && f.kwonly_count == 0
            && !f.has_vararg
            && !f.has_kwarg
            && f.return_type == IrType::Dyn
            && f.param_types.iter().all(|t| *t == IrType::Dyn)
        {
            direct_callable_arity.insert(f.id, f.param_types.len());
        }
    }

    let entry_fn = &module.functions[entry_idx];
    let dom = DomTree::build(entry_fn);
    let bb_count = entry_fn.blocks.len();

    // Map each SSA ValueId to its defining block, plus record eligible MakeFunc values.
    let mut def_bb: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    let mut make_func_of: FxHashMap<ValueId, FuncId> = FxHashMap::default();
    let mut prim_vals: FxHashSet<ValueId> = FxHashSet::default();

    for bb in &entry_fn.blocks {
        for &(pv, pt) in &bb.params {
            def_bb.insert(pv, bb.id);
            if matches!(pt, IrType::Int64 | IrType::Float64 | IrType::Bool) {
                prim_vals.insert(pv);
            }
        }
        for inst in &bb.insts {
            def_bb.insert(inst.result, bb.id);
            if is_inherently_primitive_op(&inst.op) {
                prim_vals.insert(inst.result);
            }
            if let IrOp::MakeFunc {
                func: target,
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
                && direct_callable_arity.contains_key(target)
            {
                make_func_of.insert(inst.result, *target);
            }
        }
    }

    // Kildall forward must-dataflow over RPO.
    let mut in_map: Vec<Option<FxHashMap<String, ValueId>>> = vec![None; bb_count];
    let mut out_map: Vec<Option<FxHashMap<String, ValueId>>> = vec![None; bb_count];

    for _round in 0..16 {
        let mut changed = false;
        for &bid in &dom.rpo {
            let bi = bid.index();
            let new_in = if bi == 0 {
                FxHashMap::default()
            } else {
                intersect_preds(bid, &dom, &out_map, &def_bb)
            };

            let mut state = new_in.clone();
            let mut local_aliases: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            for inst in &entry_fn.blocks[bi].insts {
                transfer_inst(
                    inst,
                    bid,
                    env,
                    &dom,
                    &def_bb,
                    &make_func_of,
                    &direct_callable_arity,
                    &mut state,
                    &mut prim_vals,
                    &mut local_aliases,
                );
            }

            let in_changed = in_map[bi].as_ref() != Some(&new_in);
            let out_changed = out_map[bi].as_ref() != Some(&state);
            if in_changed {
                in_map[bi] = Some(new_in);
                changed = true;
            }
            if out_changed {
                out_map[bi] = Some(state);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Collect rewrites using the converged `in_map`.
    let mut load_rewrites: Vec<(BlockId, usize, ValueId)> = Vec::new();
    let mut call_rewrites: Vec<(BlockId, usize, FuncId, Vec<ValueId>)> = Vec::new();

    for &bid in &dom.rpo {
        let bi = bid.index();
        let Some(mut state) = in_map[bi].clone() else {
            continue;
        };
        let mut local_aliases: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for (idx, inst) in entry_fn.blocks[bi].insts.iter().enumerate() {
            match &inst.op {
                IrOp::LoadGlobal(name) => {
                    if let Some(&v) = state.get(name)
                        && def_bb.get(&v).is_some_and(|&dbb| dom.dominates(dbb, bid))
                    {
                        load_rewrites.push((bid, idx, v));
                        local_aliases.insert(inst.result, v);
                    }
                }
                IrOp::CallDyn {
                    callee,
                    args,
                    kw_names,
                    kw_vals,
                } if kw_names.is_empty() && kw_vals.is_empty() => {
                    let resolved = resolve_alias(*callee, &local_aliases);
                    if let Some(&fid) = make_func_of.get(&resolved)
                        && direct_callable_arity.get(&fid).copied() == Some(args.len())
                    {
                        call_rewrites.push((bid, idx, fid, args.clone()));
                    }
                }
                _ => {}
            }
            transfer_inst(
                inst,
                bid,
                env,
                &dom,
                &def_bb,
                &make_func_of,
                &direct_callable_arity,
                &mut state,
                &mut prim_vals,
                &mut local_aliases,
            );
        }
    }

    if load_rewrites.is_empty() && call_rewrites.is_empty() {
        return false;
    }

    let entry_mut = &mut module.functions[entry_idx];
    for (bid, idx, val) in load_rewrites {
        entry_mut.blocks[bid.index()].insts[idx].op = IrOp::Copy(val);
    }
    for (bid, idx, fid, args) in call_rewrites {
        entry_mut.blocks[bid.index()].insts[idx].op = IrOp::CallDirect { func: fid, args };
    }
    true
}

fn intersect_preds(
    bid: BlockId,
    dom: &DomTree,
    out_map: &[Option<FxHashMap<String, ValueId>>],
    def_bb: &FxHashMap<ValueId, BlockId>,
) -> FxHashMap<String, ValueId> {
    let Some(preds) = dom.preds.get(bid.index()) else {
        return FxHashMap::default();
    };
    let mut visited_preds = preds
        .iter()
        .filter_map(|p| out_map.get(p.index()).and_then(|o| o.as_ref()));
    let Some(first) = visited_preds.next() else {
        return FxHashMap::default();
    };
    let mut acc = first.clone();
    for other in visited_preds {
        acc.retain(|k, v| other.get(k) == Some(v));
        if acc.is_empty() {
            break;
        }
    }
    // Enforce strict SSA dominance for every surviving forwarded ValueId.
    acc.retain(|_, v| def_bb.get(v).is_some_and(|&dbb| dom.dominates(dbb, bid)));
    acc
}

fn resolve_alias(mut v: ValueId, aliases: &FxHashMap<ValueId, ValueId>) -> ValueId {
    for _ in 0..8 {
        if let Some(&next) = aliases.get(&v)
            && next != v
        {
            v = next;
        } else {
            break;
        }
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn transfer_inst(
    inst: &IrInst,
    bid: BlockId,
    env: &ModuleEnvAnalysis,
    dom: &DomTree,
    def_bb: &FxHashMap<ValueId, BlockId>,
    make_func_of: &FxHashMap<ValueId, FuncId>,
    direct_callable_arity: &FxHashMap<FuncId, usize>,
    state: &mut FxHashMap<String, ValueId>,
    prim_vals: &mut FxHashSet<ValueId>,
    local_aliases: &mut FxHashMap<ValueId, ValueId>,
) {
    match &inst.op {
        IrOp::StoreGlobal(name, val) => {
            let resolved = resolve_alias(*val, local_aliases);
            state.insert(name.clone(), resolved);
        }
        IrOp::DelGlobal(name) => {
            state.remove(name);
        }
        IrOp::LoadGlobal(name) => {
            if let Some(&v) = state.get(name)
                && def_bb.get(&v).is_some_and(|&dbb| dom.dominates(dbb, bid))
            {
                local_aliases.insert(inst.result, v);
                if prim_vals.contains(&v) {
                    prim_vals.insert(inst.result);
                }
            }
        }
        IrOp::Copy(src) => {
            let resolved = resolve_alias(*src, local_aliases);
            local_aliases.insert(inst.result, resolved);
            if prim_vals.contains(&resolved) {
                prim_vals.insert(inst.result);
            }
        }
        IrOp::DynBinOp(_, a, b) | IrOp::DynInplaceBinOp(_, a, b) | IrOp::DynCmp(_, a, b) => {
            let ra = resolve_alias(*a, local_aliases);
            let rb = resolve_alias(*b, local_aliases);
            if prim_vals.contains(&ra) && prim_vals.contains(&rb) {
                prim_vals.insert(inst.result);
            } else {
                state.clear();
            }
        }
        IrOp::DynUnaryOp(_, a) | IrOp::DynTruthy(a) => {
            let ra = resolve_alias(*a, local_aliases);
            if prim_vals.contains(&ra) {
                prim_vals.insert(inst.result);
            } else {
                state.clear();
            }
        }
        IrOp::FormatValue { value, spec, .. } => {
            let rv = resolve_alias(*value, local_aliases);
            let rs = resolve_alias(*spec, local_aliases);
            if prim_vals.contains(&rv) && prim_vals.contains(&rs) {
                prim_vals.insert(inst.result);
            } else {
                state.clear();
            }
        }
        IrOp::CallDirect { func: fid, .. } => {
            if env
                .fn_may_mutate_globals
                .get(fid.index())
                .copied()
                .unwrap_or(true)
            {
                state.clear();
            }
        }
        IrOp::CallDyn {
            callee,
            args,
            kw_names,
            kw_vals,
        } => {
            let resolved = resolve_alias(*callee, local_aliases);
            let pure_direct = kw_names.is_empty()
                && kw_vals.is_empty()
                && make_func_of.get(&resolved).is_some_and(|fid| {
                    direct_callable_arity.get(fid).copied() == Some(args.len())
                        && !env
                            .fn_may_mutate_globals
                            .get(fid.index())
                            .copied()
                            .unwrap_or(true)
                });
            if !pure_direct {
                state.clear();
            }
        }
        IrOp::FastPrint(args) => {
            let all_prim = env.is_closed_main
                && args
                    .iter()
                    .all(|a| prim_vals.contains(&resolve_alias(*a, local_aliases)));
            if !all_prim {
                state.clear();
            }
        }
        IrOp::ImportModule(m) => {
            if !is_pure_stdlib_module(m) {
                state.clear();
            }
        }
        op if is_global_preserving_op(op) => {}
        _ => {
            state.clear();
        }
    }
}

fn is_inherently_primitive_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::ConstBigInt(_)
            | IrOp::ConstStr(_)
            | IrOp::ConstBytes(_)
            | IrOp::ConstComplex(_)
            | IrOp::BoxInt(_)
            | IrOp::UnboxInt(_)
            | IrOp::BoxFloat(_)
            | IrOp::UnboxFloat(_)
            | IrOp::BoxBool(_)
            | IrOp::UnboxBool(_)
            | IrOp::IntToFloat(_)
            | IrOp::FloatToInt(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::IntFloorDiv(_, _)
            | IrOp::IntMod(_, _)
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntShl(_, _)
            | IrOp::IntShr(_, _)
            | IrOp::IntNeg(_)
            | IrOp::IntInvert(_)
            | IrOp::IntCmp(_, _, _)
            | IrOp::CheckedIntAdd(_, _)
            | IrOp::CheckedIntSub(_, _)
            | IrOp::CheckedIntMul(_, _)
            | IrOp::FloatAdd(_, _)
            | IrOp::FloatSub(_, _)
            | IrOp::FloatMul(_, _)
            | IrOp::FloatDiv(_, _)
            | IrOp::FloatNeg(_)
            | IrOp::FloatSqrt(_)
            | IrOp::FloatUnaryMath(_, _)
            | IrOp::FloatBinaryMath(_, _, _)
            | IrOp::FloatFma(_, _, _)
            | IrOp::FloatCmp(_, _, _)
            | IrOp::BoolNot(_)
            | IrOp::IsInt(_)
            | IrOp::IsFloat(_)
            | IrOp::IsBool(_)
            | IrOp::ValEqBits(_, _)
            | IrOp::CheckGlobalEpoch
            | IrOp::CheckTypeEpoch
            | IrOp::CheckExc
            | IrOp::StrConcat(_)
            | IrOp::FastLen(_)
            | IrOp::FastOrd(_)
            | IrOp::FastChr(_)
            | IrOp::IsInstanceBuiltin(_, _)
            | IrOp::SeqLen(_)
            | IrOp::IsSequence(_)
            | IrOp::IsMapping(_)
    )
}

/// Ops guaranteed never to read/write/delete module globals or execute arbitrary Python callbacks.
fn is_global_preserving_op(op: &IrOp) -> bool {
    is_inherently_primitive_op(op)
        || matches!(
            op,
            IrOp::SetLine(_)
                | IrOp::LoadLocal(_)
                | IrOp::StoreLocal(_, _)
                | IrOp::MakeFunc { .. }
                | IrOp::MakeGenerator { .. }
                | IrOp::MakeList(_)
                | IrOp::MakeTuple(_)
                | IrOp::MakeSlice(_, _, _)
                | IrOp::MakeCell(_)
                | IrOp::LoadCell(_)
                | IrOp::StoreCell(_, _)
                | IrOp::LoadClosureEnv(_)
                | IrOp::ListAppend(_, _)
                | IrOp::UnpackGet(_, _)
                | IrOp::UnpackSlice(_, _, _)
                | IrOp::GetExc
                | IrOp::ClearExc
                | IrOp::PushHandledExc(_)
                | IrOp::PopHandledExc
                | IrOp::ExcMatches(_, _)
                | IrOp::Raise(_)
                | IrOp::RaiseFrom(_, _)
                | IrOp::RaiseStatic { .. }
                | IrOp::AssertFail(_)
                | IrOp::PicPreload(_)
        )
}

/// Replaces `LoadGlobal(name)` inside non-entry functions with the compile-time constant from
/// `env.const_readonly_globals` (which has already been proven single-def and strictly dominating
/// every user call site in `<module>`).
pub fn propagate_const_globals_into_fns(module: &mut IrModule, env: &ModuleEnvAnalysis) -> bool {
    if !env.is_closed_main || env.const_readonly_globals.is_empty() {
        return false;
    }
    let entry_idx = module.entry.index();
    let mut any_changed = false;

    for (fi, func) in module.functions.iter_mut().enumerate() {
        if fi == entry_idx {
            continue;
        }
        let mut next_val = func.next_value;
        let mut fn_changed = false;

        for bb in &mut func.blocks {
            let has_match = bb.insts.iter().any(|inst| {
                matches!(&inst.op, IrOp::LoadGlobal(name) if env.const_readonly_globals.contains_key(name))
            });
            if !has_match {
                continue;
            }
            let old_insts = std::mem::take(&mut bb.insts);
            let mut new_insts = Vec::with_capacity(old_insts.len() + 4);
            for inst in old_insts {
                if let IrOp::LoadGlobal(ref name) = inst.op
                    && let Some(cval) = env.const_readonly_globals.get(name)
                {
                    fn_changed = true;
                    match cval {
                        ConstGlobalVal::Int(k) => {
                            let raw = ValueId(next_val);
                            next_val = next_val.saturating_add(1);
                            new_insts.push(IrInst {
                                result: raw,
                                ty: IrType::Int64,
                                op: IrOp::ConstInt(*k),
                            });
                            new_insts.push(IrInst {
                                result: inst.result,
                                ty: IrType::Dyn,
                                op: IrOp::BoxInt(raw),
                            });
                        }
                        ConstGlobalVal::FloatBits(bits) => {
                            let raw = ValueId(next_val);
                            next_val = next_val.saturating_add(1);
                            new_insts.push(IrInst {
                                result: raw,
                                ty: IrType::Float64,
                                op: IrOp::ConstFloat(f64::from_bits(*bits)),
                            });
                            new_insts.push(IrInst {
                                result: inst.result,
                                ty: IrType::Dyn,
                                op: IrOp::BoxFloat(raw),
                            });
                        }
                        ConstGlobalVal::Bool(b) => {
                            let raw = ValueId(next_val);
                            next_val = next_val.saturating_add(1);
                            new_insts.push(IrInst {
                                result: raw,
                                ty: IrType::Bool,
                                op: IrOp::ConstBool(*b),
                            });
                            new_insts.push(IrInst {
                                result: inst.result,
                                ty: IrType::Dyn,
                                op: IrOp::BoxBool(raw),
                            });
                        }
                        ConstGlobalVal::None => {
                            new_insts.push(IrInst {
                                result: inst.result,
                                ty: IrType::Dyn,
                                op: IrOp::ConstNone,
                            });
                        }
                        ConstGlobalVal::Str(s) => {
                            new_insts.push(IrInst {
                                result: inst.result,
                                ty: IrType::Dyn,
                                op: IrOp::ConstStr(s.clone()),
                            });
                        }
                        ConstGlobalVal::Bytes(b) => {
                            new_insts.push(IrInst {
                                result: inst.result,
                                ty: IrType::Dyn,
                                op: IrOp::ConstBytes(b.clone()),
                            });
                        }
                    }
                    continue;
                }
                new_insts.push(inst);
            }
            bb.insts = new_insts;
        }

        if fn_changed {
            func.next_value = next_val;
            any_changed = true;
        }
    }
    any_changed
}

/// Folds `CheckGlobalEpoch` (and `CheckTypeEpoch` when `type_epoch_provably_zero`) to
/// `ConstBool(true)` across all functions when `env.epoch_provably_zero` holds, and clears
/// `IrFunction::global_name` so backends emit direct calls without dead epoch-fallback blocks.
pub fn fold_proven_zero_epochs(module: &mut IrModule, env: &ModuleEnvAnalysis) -> bool {
    if !env.epoch_provably_zero {
        return false;
    }
    let mut changed = false;
    for func in &mut module.functions {
        if func.global_name.take().is_some() {
            changed = true;
        }
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                match inst.op {
                    IrOp::CheckGlobalEpoch => {
                        inst.op = IrOp::ConstBool(true);
                        changed = true;
                    }
                    IrOp::CheckTypeEpoch if env.type_epoch_provably_zero => {
                        inst.op = IrOp::ConstBool(true);
                        changed = true;
                    }
                    _ => {}
                }
            }
        }
    }
    changed
}

/// Eliminates dead `StoreGlobal(k, _)` instructions in `<module>` when `env.is_closed_main` is
/// true and zero reachable functions in `module` contain any `LoadGlobal(k)`, `DelGlobal(k)`,
/// or runtime epoch-guarded `global_name == Some(k)`.
pub fn eliminate_dead_main_stores(module: &mut IrModule, env: &ModuleEnvAnalysis) -> bool {
    if !env.is_closed_main {
        return false;
    }
    let reachable = compute_reachable_functions(module);
    let mut observed: FxHashSet<String> = FxHashSet::default();

    for fid in &reachable {
        let Some(func) = module.functions.get(fid.index()) else {
            continue;
        };
        if let Some(ref gname) = func.global_name {
            observed.insert(gname.clone());
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::LoadGlobal(name) | IrOp::DelGlobal(name) => {
                        observed.insert(name.clone());
                    }
                    _ => {}
                }
            }
        }
    }

    let entry_idx = module.entry.index();
    let Some(entry_fn) = module.functions.get_mut(entry_idx) else {
        return false;
    };
    let mut changed = false;
    for bb in &mut entry_fn.blocks {
        for inst in &mut bb.insts {
            if let IrOp::StoreGlobal(ref name, _) = inst.op
                && !observed.contains(name)
            {
                inst.op = IrOp::ConstNone;
                changed = true;
            }
        }
    }
    changed
}
