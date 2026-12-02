//! Local-slot promotion and unboxed native scalar lowering (`Int64`, `Float64`, `Bool`).

mod check_exc;
mod ops;

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrModule, IrOp, IrType, UnaryOpKind, ValueId,
};

use crate::specialize::box_op;
use crate::type_infer::{FnTypeInfo, LatticeType, coercion_callees, infer_module};

pub use self::check_exc::eliminate_redundant_check_exc;
pub(crate) use self::ops::compute_rpo;
use self::ops::{
    alloc_val, fold_coercion, get_or_unbox, try_unbox_binop, try_unbox_cmp, try_unbox_unaryop,
};

/// Unboxes local slots and scalar operations across every function in `module`.
pub fn unbox_module(module: &mut IrModule) {
    let fast_i64 = module.fast_i64;
    let infos = infer_module(module);
    for (func, info) in module.functions.iter_mut().zip(infos.iter()) {
        unbox_function(func, info, fast_i64);
    }
}

/// Computes which functions in `module` can possibly set `PENDING_EXC` at runtime,
/// then folds away `CheckExc` instructions in blocks where no prior instruction could have raised.
fn is_bounded_range_local(name: &str) -> bool {
    name.starts_with("__range_i_")
        || name.starts_with("__range_stop_")
        || name.starts_with("__range_step_")
        || name.starts_with("__sum_i_")
        || name.starts_with("__sum_stop_")
}

fn unbox_function(func: &mut IrFunction, info: &FnTypeInfo, fast_i64: bool) {
    let allow_raw_i64 =
        fast_i64 || (func.is_specialized && func.is_pure && func.deopt_fallback.is_some());

    // Pre-scan values assigned directly to bounded `range` / `sum` induction counters.
    let mut bounded_counter_vals: FxHashSet<ValueId> = FxHashSet::default();
    if !allow_raw_i64 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrOp::StoreLocal(loc, val) = inst.op
                    && let Some(decl) = func.locals.get(loc.index())
                    && (decl.name.starts_with("__range_i_") || decl.name.starts_with("__sum_i_"))
                {
                    bounded_counter_vals.insert(val);
                }
            }
        }
    }

    // Also detect:
    // (a) user loop-target locals (`for i in range(n):`) whose stores come from bounded range counters/consts,
    // (b) monotonic small-step counters (`count = 0; count = count + 1`, `p = 2; p = p + 1`) whose
    //     increments cannot overflow `i64` in any realistic execution,
    // (c) `__fast_*` / `__pin_int_*` locals guarded by `loop_opt` preheaders,
    // (d) locals whose EVERY store is already a guaranteed 64-bit integer (`BufLoadI64`, `BufLoadU8`,
    //     `SeqLen`, `LoadLocal(i64)`, SCEV-proven `IntAdd`/`IntSub`, or fixed-point copies thereof).
    let mut small_const_vals: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut load_local_of: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut safe_i64_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut bounded_init_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::ConstInt(k) => {
                    safe_i64_vals.insert(inst.result);
                    small_const_vals.insert(inst.result, k);
                    if k.unsigned_abs() <= 1_000_000_000_000 {
                        bounded_init_vals.insert(inst.result);
                    }
                }
                IrOp::LoadLocal(l) => {
                    load_local_of.insert(inst.result, l.0);
                    if let Some(d) = func.locals.get(l.index()) {
                        if is_bounded_range_local(&d.name) || d.name.starts_with("__pin_int_") {
                            safe_i64_vals.insert(inst.result);
                            bounded_init_vals.insert(inst.result);
                        } else if d.ty == IrType::Int64 {
                            safe_i64_vals.insert(inst.result);
                        }
                    }
                }
                IrOp::BufLoadI64(_, _)
                | IrOp::BufLoadU8(_, _)
                | IrOp::BufLoadI32(_, _)
                | IrOp::SeqLen(_)
                | IrOp::FastLen(_)
                | IrOp::FastOrd(_)
                | IrOp::FloatToInt(_)
                | IrOp::IsInstanceBuiltin(_, _)
                | IrOp::PicMethodId { .. }
                | IrOp::UnboxInt(_)
                | IrOp::IntAdd(_, _)
                | IrOp::IntSub(_, _)
                | IrOp::IntMul(_, _)
                | IrOp::IntFloorDiv(_, _)
                | IrOp::IntMod(_, _)
                | IrOp::IntNeg(_)
                | IrOp::IntInvert(_)
                | IrOp::IntBitAnd(_, _)
                | IrOp::IntBitOr(_, _)
                | IrOp::IntBitXor(_, _)
                | IrOp::IntShl(_, _)
                | IrOp::IntShr(_, _) => {
                    safe_i64_vals.insert(inst.result);
                }
                IrOp::BoxInt(src) | IrOp::Copy(src) => {
                    if safe_i64_vals.contains(&src) {
                        safe_i64_vals.insert(inst.result);
                    }
                    if bounded_init_vals.contains(&src) {
                        bounded_init_vals.insert(inst.result);
                    }
                    if let Some(&k) = small_const_vals.get(&src) {
                        small_const_vals.insert(inst.result, k);
                    }
                    if let Some(&l) = load_local_of.get(&src) {
                        load_local_of.insert(inst.result, l);
                    }
                }
                _ => {}
            }
        }
    }
    let mut def_op_map: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_op_map.insert(inst.result, &inst.op);
        }
    }

    // Collect every stored value per local once, then run a small fixed-point so locals
    // copied from already-safe i64 locals (e.g. `k = perm[0]; j = k; j -= 1`) promote too.
    let mut loc_stores: FxHashMap<u32, Vec<ValueId>> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                loc_stores.entry(loc.0).or_default().push(val);
            }
        }
    }

    let mut safe_i64_locals: FxHashSet<u32> = FxHashSet::default();
    let mut loc_counter_inc_vals: FxHashMap<u32, Vec<ValueId>> = FxHashMap::default();
    let mut fp_changed = true;
    while fp_changed {
        fp_changed = false;
        // Propagate newly proven safe locals through LoadLocal -> BoxInt/Copy.
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst.op {
                    IrOp::LoadLocal(l) if safe_i64_locals.contains(&l.0) => {
                        if safe_i64_vals.insert(inst.result) {
                            fp_changed = true;
                        }
                    }
                    IrOp::BoxInt(src) | IrOp::Copy(src)
                        if safe_i64_vals.contains(&src) && safe_i64_vals.insert(inst.result) =>
                    {
                        fp_changed = true;
                    }
                    _ => {}
                }
            }
        }

        for (&loc_id, stores) in &loc_stores {
            if safe_i64_locals.contains(&loc_id) || stores.is_empty() {
                continue;
            }
            let mut all_safe = true;
            let mut all_non_step_bounded = true;
            let mut inc_vals: Vec<ValueId> = Vec::new();
            let is_fast_dyn_acc = func
                .locals
                .get(loc_id as usize)
                .is_some_and(|d| d.name.starts_with("__fast_dyn_acc_"));
            for &val in stores {
                if safe_i64_vals.contains(&val) {
                    let is_guarded_inline_init = is_fast_dyn_acc
                        && matches!(
                            def_op_map.get(&val),
                            Some(IrOp::BoxInt(inner))
                                if matches!(def_op_map.get(inner), Some(IrOp::UnboxInt(_)))
                        );
                    if !bounded_init_vals.contains(&val) && !is_guarded_inline_init {
                        all_non_step_bounded = false;
                    }
                    continue;
                }
                // Check monotonic self-counter: `loc = loc +/- small_const` (|step| <= 1_000_000),
                // including 1-hop single-store temp locals created by coroutine/generator fusion.
                let (step_val, hop_tmp_loc) = match def_op_map.get(&val) {
                    Some(IrOp::LoadLocal(tmp))
                        if tmp.0 != loc_id
                            && loc_stores.get(&tmp.0).is_some_and(|s| s.len() == 1) =>
                    {
                        (loc_stores[&tmp.0][0], Some(tmp.0))
                    }
                    _ => (val, None),
                };
                let is_self_step = def_op_map.get(&step_val).is_some_and(|op| match op {
                    IrOp::DynBinOp(BinOpKind::Add | BinOpKind::Sub, a, b)
                    | IrOp::DynInplaceBinOp(BinOpKind::Add | BinOpKind::Sub, a, b)
                    | IrOp::IntAdd(a, b)
                    | IrOp::IntSub(a, b)
                    | IrOp::CheckedIntAdd(a, b)
                    | IrOp::CheckedIntSub(a, b) => {
                        let ab = load_local_of.get(a) == Some(&loc_id)
                            && small_const_vals
                                .get(b)
                                .is_some_and(|&k| k.unsigned_abs() <= 1_000_000);
                        let ba = matches!(
                            op,
                            IrOp::DynBinOp(BinOpKind::Add, _, _)
                                | IrOp::DynInplaceBinOp(BinOpKind::Add, _, _)
                                | IrOp::IntAdd(_, _)
                                | IrOp::CheckedIntAdd(_, _)
                        ) && load_local_of.get(b) == Some(&loc_id)
                            && small_const_vals
                                .get(a)
                                .is_some_and(|&k| k.unsigned_abs() <= 1_000_000);
                        ab || ba
                    }
                    _ => false,
                });
                if is_self_step {
                    inc_vals.push(step_val);
                    if let Some(tloc) = hop_tmp_loc {
                        inc_vals.push(val);
                        safe_i64_locals.insert(tloc);
                    }
                } else {
                    all_safe = false;
                    break;
                }
            }
            // Only accept unchecked DynBinOp self-steps when every non-step store is bounded
            // (small const / range counter), preventing `i64::MIN - 1` wrapping on arbitrary buffer elements.
            if all_safe && (inc_vals.is_empty() || all_non_step_bounded) {
                safe_i64_locals.insert(loc_id);
                if !inc_vals.is_empty() {
                    loc_counter_inc_vals.insert(loc_id, inc_vals);
                }
                fp_changed = true;
            }
        }
    }

    if !allow_raw_i64 {
        crate::global_privatize::prove_bounded_additive_accumulators(
            func,
            &mut safe_i64_locals,
            &mut loc_counter_inc_vals,
        );
    }

    // 1. Promote monomorphic un-captured `LocalDecl` slots from `Dyn` to native scalar `IrType`.
    let mut promoted_locals: FxHashMap<u32, IrType> = FxHashMap::default();
    for (idx, decl) in func.locals.iter_mut().enumerate() {
        if decl.is_cell || decl.ty != IrType::Dyn {
            continue;
        }
        let inferred = info
            .local_types
            .get(idx)
            .copied()
            .unwrap_or(LatticeType::Dyn);
        if inferred.is_unboxed() {
            let ty = inferred.to_ir();
            let is_safe_bounded_i64 = is_bounded_range_local(&decl.name)
                || decl.name.starts_with("__pin_int_")
                || decl.name.starts_with("__fast_i64_")
                || safe_i64_locals.contains(&decl.id.0);
            if ty == IrType::Int64 && !allow_raw_i64 && !is_safe_bounded_i64 {
                continue;
            }
            if ty == IrType::Int64
                && let Some(inc_vals) = loc_counter_inc_vals.get(&decl.id.0)
            {
                for &v in inc_vals {
                    bounded_counter_vals.insert(v);
                }
            }
            decl.ty = ty;
            promoted_locals.insert(decl.id.0, ty);
        }
    }

    // 2. Process basic blocks in Reverse Post-Order so every dominating definition populates
    //    `native_map` before its dominated uses!
    let rpo = compute_rpo(func);
    let coercions = coercion_callees(func);
    let mut native_map: FxHashMap<ValueId, (ValueId, IrType)> = FxHashMap::default();
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut const_floats: FxHashMap<ValueId, f64> = FxHashMap::default();

    for bb_id in rpo {
        let bb_idx = bb_id.index();
        let old_insts = std::mem::take(&mut func.blocks[bb_idx].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 8);

        for inst in old_insts {
            let res = inst.result;
            if let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } = &inst.op
                && kw_names.is_empty()
                && args.len() == 1
                && let Some(c) = coercions.get(callee).copied()
                && let Some(&(raw, ty)) = native_map.get(&args[0])
                && let Some((nraw, nty)) =
                    fold_coercion(c, raw, ty, &mut func.next_value, &mut new_insts)
            {
                new_insts.push(IrInst {
                    result: res,
                    ty: IrType::Dyn,
                    op: box_op(nty, nraw),
                });
                native_map.insert(res, (nraw, nty));
                continue;
            }
            match inst.op {
                IrOp::ConstInt(k) => {
                    const_ints.insert(res, k);
                    new_insts.push(inst);
                }
                IrOp::ConstFloat(f) => {
                    const_floats.insert(res, f);
                    new_insts.push(inst);
                }
                IrOp::BoxInt(raw) => {
                    native_map.insert(res, (raw, IrType::Int64));
                    if let Some(&k) = const_ints.get(&raw) {
                        const_ints.insert(res, k);
                    }
                    new_insts.push(inst);
                }
                IrOp::BoxFloat(raw) => {
                    native_map.insert(res, (raw, IrType::Float64));
                    if let Some(&f) = const_floats.get(&raw) {
                        const_floats.insert(res, f);
                    }
                    new_insts.push(inst);
                }
                IrOp::BoxBool(raw) => {
                    native_map.insert(res, (raw, IrType::Bool));
                    new_insts.push(inst);
                }
                IrOp::UnboxInt(src) => {
                    if let Some(&(nv, IrType::Int64)) = native_map.get(&src) {
                        if let Some(&k) = const_ints.get(&nv) {
                            const_ints.insert(res, k);
                        }
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Int64,
                            op: IrOp::Copy(nv),
                        });
                    } else {
                        new_insts.push(inst);
                    }
                }
                IrOp::UnboxFloat(src) => {
                    if let Some(&(nv, IrType::Float64)) = native_map.get(&src) {
                        if let Some(&f) = const_floats.get(&nv) {
                            const_floats.insert(res, f);
                        }
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Float64,
                            op: IrOp::Copy(nv),
                        });
                    } else {
                        new_insts.push(inst);
                    }
                }
                IrOp::UnboxBool(src) => {
                    if let Some(&(nv, IrType::Bool)) = native_map.get(&src) {
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Bool,
                            op: IrOp::Copy(nv),
                        });
                    } else {
                        new_insts.push(inst);
                    }
                }
                IrOp::Copy(src) => {
                    if let Some(&nat) = native_map.get(&src) {
                        native_map.insert(res, nat);
                    }
                    new_insts.push(inst);
                }
                IrOp::LoadLocal(loc) => {
                    if let Some(&pty) = promoted_locals.get(&loc.0) {
                        let raw = alloc_val(&mut func.next_value);
                        new_insts.push(IrInst {
                            result: raw,
                            ty: pty,
                            op: IrOp::LoadLocal(loc),
                        });
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: box_op(pty, raw),
                        });
                        native_map.insert(res, (raw, pty));
                    } else {
                        new_insts.push(inst);
                    }
                }
                IrOp::StoreLocal(loc, val) => {
                    if let Some(&pty) = promoted_locals.get(&loc.0) {
                        let nv = get_or_unbox(
                            val,
                            pty,
                            &native_map,
                            &mut func.next_value,
                            &mut new_insts,
                        );
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: IrOp::StoreLocal(loc, nv),
                        });
                    } else {
                        new_insts.push(inst);
                    }
                }
                IrOp::DynBinOp(kind, a, b) => {
                    let allow_raw_this = allow_raw_i64 || bounded_counter_vals.contains(&res);
                    if !allow_raw_this
                        && matches!(kind, BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul)
                        && let (Some(&(na, IrType::Int64)), Some(&(nb, IrType::Int64))) =
                            (native_map.get(&a), native_map.get(&b))
                    {
                        let op = match kind {
                            BinOpKind::Add => IrOp::CheckedIntAdd(na, nb),
                            BinOpKind::Sub => IrOp::CheckedIntSub(na, nb),
                            _ => IrOp::CheckedIntMul(na, nb),
                        };
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op,
                        });
                    } else if let Some((raw, rty)) = try_unbox_binop(
                        kind,
                        a,
                        b,
                        &native_map,
                        &const_ints,
                        &mut func.next_value,
                        &mut new_insts,
                    ) {
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: box_op(rty, raw),
                        });
                        native_map.insert(res, (raw, rty));
                    } else {
                        new_insts.push(IrInst {
                            result: res,
                            ty: inst.ty,
                            op: IrOp::DynBinOp(kind, a, b),
                        });
                    }
                }
                IrOp::DynInplaceBinOp(kind, a, b) => {
                    let allow_raw_this = allow_raw_i64 || bounded_counter_vals.contains(&res);
                    if !allow_raw_this
                        && matches!(kind, BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul)
                        && let (Some(&(na, IrType::Int64)), Some(&(nb, IrType::Int64))) =
                            (native_map.get(&a), native_map.get(&b))
                    {
                        let op = match kind {
                            BinOpKind::Add => IrOp::CheckedIntAdd(na, nb),
                            BinOpKind::Sub => IrOp::CheckedIntSub(na, nb),
                            _ => IrOp::CheckedIntMul(na, nb),
                        };
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op,
                        });
                    } else if let Some((raw, rty)) = try_unbox_binop(
                        kind,
                        a,
                        b,
                        &native_map,
                        &const_ints,
                        &mut func.next_value,
                        &mut new_insts,
                    ) {
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: box_op(rty, raw),
                        });
                        native_map.insert(res, (raw, rty));
                    } else {
                        new_insts.push(IrInst {
                            result: res,
                            ty: inst.ty,
                            op: IrOp::DynInplaceBinOp(kind, a, b),
                        });
                    }
                }
                IrOp::DynUnaryOp(kind, a) => {
                    if !allow_raw_i64
                        && kind == UnaryOpKind::Neg
                        && matches!(native_map.get(&a), Some(&(_, IrType::Int64)))
                    {
                        new_insts.push(IrInst {
                            result: res,
                            ty: inst.ty,
                            op: IrOp::DynUnaryOp(kind, a),
                        });
                    } else if let Some((raw, rty)) = try_unbox_unaryop(
                        kind,
                        a,
                        &native_map,
                        &mut func.next_value,
                        &mut new_insts,
                    ) {
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: box_op(rty, raw),
                        });
                        native_map.insert(res, (raw, rty));
                    } else {
                        new_insts.push(IrInst {
                            result: res,
                            ty: inst.ty,
                            op: IrOp::DynUnaryOp(kind, a),
                        });
                    }
                }
                IrOp::DynCmp(kind, a, b) => {
                    if let Some(raw_bool) = try_unbox_cmp(
                        kind,
                        a,
                        b,
                        &native_map,
                        &mut func.next_value,
                        &mut new_insts,
                    ) {
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: IrOp::BoxBool(raw_bool),
                        });
                        native_map.insert(res, (raw_bool, IrType::Bool));
                    } else {
                        new_insts.push(IrInst {
                            result: res,
                            ty: inst.ty,
                            op: IrOp::DynCmp(kind, a, b),
                        });
                    }
                }
                IrOp::DynTruthy(a) => match native_map.get(&a).copied() {
                    Some((nb, IrType::Bool)) => {
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Bool,
                            op: IrOp::Copy(nb),
                        });
                    }
                    Some((ni, IrType::Int64)) => {
                        let zero = alloc_val(&mut func.next_value);
                        new_insts.push(IrInst {
                            result: zero,
                            ty: IrType::Int64,
                            op: IrOp::ConstInt(0),
                        });
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Bool,
                            op: IrOp::IntCmp(CmpKind::NotEq, ni, zero),
                        });
                    }
                    Some((nf, IrType::Float64)) => {
                        let zero = alloc_val(&mut func.next_value);
                        new_insts.push(IrInst {
                            result: zero,
                            ty: IrType::Float64,
                            op: IrOp::ConstFloat(0.0),
                        });
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Bool,
                            op: IrOp::FloatCmp(CmpKind::NotEq, nf, zero),
                        });
                    }
                    _ => new_insts.push(IrInst {
                        result: res,
                        ty: IrType::Bool,
                        op: IrOp::DynTruthy(a),
                    }),
                },
                other => {
                    new_insts.push(IrInst {
                        result: res,
                        ty: inst.ty,
                        op: other,
                    });
                }
            }
        }

        func.blocks[bb_idx].insts = new_insts;
    }

    sink_single_pred_boxes(func);
}

/// Sinks pure boxing instructions (`BoxInt`/`BoxFloat`/`BoxBool`) from a dominating block `def_bb`
/// into a single target block `use_bb` whenever every use of the boxed value lives in `use_bb`
/// and `use_bb` is reached from `def_bb` along a single-predecessor chain (length <= 4).
/// This eliminates dead boxing on fast paths whose only boxed consumers are cold fallback blocks.
fn sink_single_pred_boxes(func: &mut IrFunction) {
    let n = func.blocks.len();
    if n < 2 {
        return;
    }
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for bb in &func.blocks {
        bb.terminator.for_each_succ(|s| {
            if s.index() < n && !preds[s.index()].contains(&bb.id) {
                preds[s.index()].push(bb.id);
            }
        });
    }

    // Map each ValueId -> Some(single_use_bb) or None (0 uses or >1 blocks).
    let mut use_bb_map: FxHashMap<ValueId, Option<BlockId>> = FxHashMap::default();
    let mut record_use = |v: ValueId, bid: BlockId| {
        use_bb_map
            .entry(v)
            .and_modify(|slot| {
                if *slot != Some(bid) {
                    *slot = None;
                }
            })
            .or_insert(Some(bid));
    };
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.op.for_each_use(|u| record_use(u, bb.id));
        }
        bb.terminator.for_each_use(|u| record_use(u, bb.id));
    }

    let is_single_pred_descendant = |anc: BlockId, start: BlockId| -> bool {
        let mut cur = start;
        for _ in 0..4 {
            let ps = &preds[cur.index()];
            if ps.len() != 1 {
                return false;
            }
            let p = ps[0];
            if p == anc {
                return true;
            }
            if p == start {
                return false;
            }
            cur = p;
        }
        false
    };

    let mut to_prepend: FxHashMap<BlockId, Vec<IrInst>> = FxHashMap::default();
    for bb_idx in 0..n {
        let def_bb = func.blocks[bb_idx].id;
        let old_insts = std::mem::take(&mut func.blocks[bb_idx].insts);
        let mut kept = Vec::with_capacity(old_insts.len());
        for inst in old_insts {
            if matches!(
                inst.op,
                IrOp::BoxInt(_) | IrOp::BoxFloat(_) | IrOp::BoxBool(_)
            ) && let Some(Some(target_bb)) = use_bb_map.get(&inst.result).copied()
                && target_bb != def_bb
                && is_single_pred_descendant(def_bb, target_bb)
            {
                to_prepend.entry(target_bb).or_default().push(inst);
            } else {
                kept.push(inst);
            }
        }
        func.blocks[bb_idx].insts = kept;
    }

    for (target_bb, mut sunk) in to_prepend {
        let existing = std::mem::take(&mut func.blocks[target_bb.index()].insts);
        sunk.extend(existing);
        func.blocks[target_bb.index()].insts = sunk;
    }
}
