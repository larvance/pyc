//! Local-slot promotion and unboxed native scalar lowering (`Int64`, `Float64`, `Bool`).
//!
//! Promotes monomorphic un-captured `LocalDecl` slots from `Dyn` to native scalar types, lowers
//! dynamic arithmetic/comparison/truthiness operations on proven scalar operands into unboxed
//! native SSA ops, and folds away proven-unreachable `CheckExc` checks.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrModule, IrOp, IrType, Terminator,
    UnaryOpKind, ValueId,
};

use crate::specialize::{box_op, unbox_op};
use crate::type_infer::{Coercion, coercion_callees};
use crate::type_infer::{FnTypeInfo, LatticeType, infer_module};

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
pub fn eliminate_redundant_check_exc(module: &mut IrModule) {
    // Fixed-point propagation of `can_raise` across direct call graph.
    let n = module.functions.len();
    let mut can_raise = vec![false; n];

    // Seed with intra-procedural raising ops (ignoring `CallDirect`).
    for (idx, func) in module.functions.iter().enumerate() {
        let const_ints = collect_const_ints(func);
        let const_floats = collect_const_floats(func);
        'outer: for bb in &func.blocks {
            for inst in &bb.insts {
                if !matches!(inst.op, IrOp::CallDirect { .. })
                    && op_may_raise(&inst.op, &const_ints, &const_floats)
                {
                    can_raise[idx] = true;
                    break 'outer;
                }
            }
        }
    }

    // Propagate through `CallDirect` edges.
    loop {
        let mut changed = false;
        for idx in 0..n {
            if can_raise[idx] {
                continue;
            }
            'blocks: for bb in &module.functions[idx].blocks {
                for inst in &bb.insts {
                    if let IrOp::CallDirect { func: target, .. } = inst.op
                        && target.index() < n
                        && can_raise[target.index()]
                    {
                        can_raise[idx] = true;
                        changed = true;
                        break 'blocks;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Now fold any `CheckExc` in a block where no preceding op in that block could have raised.
    // Note: in split coroutine/generator resume functions, `.throw()` / `.close()` can inject a
    // pending exception BEFORE entering a resume block, so keep entry `CheckExc` intact there!
    for func in &mut module.functions {
        let is_coro_resume = func.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|inst| matches!(inst.op, IrOp::GenGetState(_)))
        });
        let const_ints = collect_const_ints(func);
        let const_floats = collect_const_floats(func);
        for bb in &mut func.blocks {
            let mut may_have_raised = is_coro_resume;
            for inst in &mut bb.insts {
                match &inst.op {
                    IrOp::CheckExc => {
                        if !may_have_raised {
                            inst.op = IrOp::ConstBool(false);
                        }
                        may_have_raised = false;
                    }
                    IrOp::ClearExc => {
                        may_have_raised = false;
                    }
                    IrOp::CallDirect { func: target, .. } => {
                        if target.index() >= n || can_raise[target.index()] {
                            may_have_raised = true;
                        }
                    }
                    other => {
                        if op_may_raise(other, &const_ints, &const_floats) {
                            may_have_raised = true;
                        }
                    }
                }
            }
        }
    }
}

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

fn try_unbox_binop(
    kind: BinOpKind,
    a: ValueId,
    b: ValueId,
    native_map: &FxHashMap<ValueId, (ValueId, IrType)>,
    const_ints: &FxHashMap<ValueId, i64>,
    next_val: &mut u32,
    out: &mut Vec<IrInst>,
) -> Option<(ValueId, IrType)> {
    let (na, ta) = native_map.get(&a).copied()?;
    let (nb, tb) = native_map.get(&b).copied()?;

    match (kind, ta, tb) {
        (BinOpKind::Add, IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntAdd(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (BinOpKind::Sub, IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntSub(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (BinOpKind::Mul, IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntMul(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (BinOpKind::FloorDiv, IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntFloorDiv(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (BinOpKind::Mod, IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntMod(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (BinOpKind::BitAnd, IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntBitAnd(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (BinOpKind::BitOr, IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntBitOr(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (BinOpKind::BitXor, IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntBitXor(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (BinOpKind::RShift, IrType::Int64, IrType::Int64)
            if const_ints.get(&nb).is_some_and(|&s| (0..63).contains(&s)) =>
        {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntShr(na, nb),
            });
            Some((r, IrType::Int64))
        }
        (
            BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div,
            IrType::Float64 | IrType::Int64,
            IrType::Float64 | IrType::Int64,
        ) if kind == BinOpKind::Div || ta == IrType::Float64 || tb == IrType::Float64 => {
            let fa = ensure_float(na, ta, next_val, out);
            let fb = ensure_float(nb, tb, next_val, out);
            let r = alloc_val(next_val);
            let op = match kind {
                BinOpKind::Add => IrOp::FloatAdd(fa, fb),
                BinOpKind::Sub => IrOp::FloatSub(fa, fb),
                BinOpKind::Mul => IrOp::FloatMul(fa, fb),
                BinOpKind::Div => IrOp::FloatDiv(fa, fb),
                _ => return None,
            };
            out.push(IrInst {
                result: r,
                ty: IrType::Float64,
                op,
            });
            Some((r, IrType::Float64))
        }
        _ => None,
    }
}

fn try_unbox_unaryop(
    kind: UnaryOpKind,
    a: ValueId,
    native_map: &FxHashMap<ValueId, (ValueId, IrType)>,
    next_val: &mut u32,
    out: &mut Vec<IrInst>,
) -> Option<(ValueId, IrType)> {
    let (na, ta) = native_map.get(&a).copied()?;
    match (kind, ta) {
        (UnaryOpKind::Pos, IrType::Int64) => Some((na, IrType::Int64)),
        (UnaryOpKind::Pos, IrType::Float64) => Some((na, IrType::Float64)),
        (UnaryOpKind::Neg, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntNeg(na),
            });
            Some((r, IrType::Int64))
        }
        (UnaryOpKind::Invert, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Int64,
                op: IrOp::IntInvert(na),
            });
            Some((r, IrType::Int64))
        }
        (UnaryOpKind::Neg, IrType::Float64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Float64,
                op: IrOp::FloatNeg(na),
            });
            Some((r, IrType::Float64))
        }
        (UnaryOpKind::Not, IrType::Bool) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Bool,
                op: IrOp::BoolNot(na),
            });
            Some((r, IrType::Bool))
        }
        _ => None,
    }
}

fn try_unbox_cmp(
    kind: CmpKind,
    a: ValueId,
    b: ValueId,
    native_map: &FxHashMap<ValueId, (ValueId, IrType)>,
    next_val: &mut u32,
    out: &mut Vec<IrInst>,
) -> Option<ValueId> {
    if !matches!(
        kind,
        CmpKind::Eq | CmpKind::NotEq | CmpKind::Lt | CmpKind::LtE | CmpKind::Gt | CmpKind::GtE
    ) {
        return None;
    }
    let (na, ta) = native_map.get(&a).copied()?;
    let (nb, tb) = native_map.get(&b).copied()?;

    match (ta, tb) {
        (IrType::Int64, IrType::Int64) => {
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Bool,
                op: IrOp::IntCmp(kind, na, nb),
            });
            Some(r)
        }
        (IrType::Float64, IrType::Float64)
        | (IrType::Float64, IrType::Int64)
        | (IrType::Int64, IrType::Float64) => {
            let fa = ensure_float(na, ta, next_val, out);
            let fb = ensure_float(nb, tb, next_val, out);
            let r = alloc_val(next_val);
            out.push(IrInst {
                result: r,
                ty: IrType::Bool,
                op: IrOp::FloatCmp(kind, fa, fb),
            });
            Some(r)
        }
        _ => None,
    }
}

/// Folds `float(x)` / `int(x)` / `bool(x)` on an unboxed scalar into native conversion ops.
/// Returns the native `(value, type)` result, or `None` when the call needs the runtime.
fn fold_coercion(
    c: Coercion,
    raw: ValueId,
    ty: IrType,
    next_val: &mut u32,
    out: &mut Vec<IrInst>,
) -> Option<(ValueId, IrType)> {
    match (c, ty) {
        (Coercion::Float, IrType::Float64)
        | (Coercion::Int, IrType::Int64)
        | (Coercion::Bool, IrType::Bool) => Some((raw, ty)),
        (Coercion::Float, IrType::Int64) => {
            let f = alloc_val(next_val);
            out.push(IrInst {
                result: f,
                ty: IrType::Float64,
                op: IrOp::IntToFloat(raw),
            });
            Some((f, IrType::Float64))
        }
        (Coercion::Bool, IrType::Int64) => {
            let zero = alloc_val(next_val);
            out.push(IrInst {
                result: zero,
                ty: IrType::Int64,
                op: IrOp::ConstInt(0),
            });
            let b = alloc_val(next_val);
            out.push(IrInst {
                result: b,
                ty: IrType::Bool,
                op: IrOp::IntCmp(CmpKind::NotEq, raw, zero),
            });
            Some((b, IrType::Bool))
        }
        (Coercion::Bool, IrType::Float64) => {
            let zero = alloc_val(next_val);
            out.push(IrInst {
                result: zero,
                ty: IrType::Float64,
                op: IrOp::ConstFloat(0.0),
            });
            let b = alloc_val(next_val);
            out.push(IrInst {
                result: b,
                ty: IrType::Bool,
                op: IrOp::FloatCmp(CmpKind::NotEq, raw, zero),
            });
            Some((b, IrType::Bool))
        }
        _ => None,
    }
}

fn ensure_float(v: ValueId, ty: IrType, next_val: &mut u32, out: &mut Vec<IrInst>) -> ValueId {
    if ty == IrType::Float64 {
        v
    } else {
        let f = alloc_val(next_val);
        out.push(IrInst {
            result: f,
            ty: IrType::Float64,
            op: IrOp::IntToFloat(v),
        });
        f
    }
}

fn get_or_unbox(
    val: ValueId,
    expected: IrType,
    native_map: &FxHashMap<ValueId, (ValueId, IrType)>,
    next_val: &mut u32,
    out: &mut Vec<IrInst>,
) -> ValueId {
    if let Some(&(nv, ty)) = native_map.get(&val)
        && ty == expected
    {
        return nv;
    }
    let u = alloc_val(next_val);
    out.push(IrInst {
        result: u,
        ty: expected,
        op: unbox_op(expected, val),
    });
    u
}

#[inline]
fn alloc_val(next_val: &mut u32) -> ValueId {
    let v = ValueId(*next_val);
    *next_val = next_val.saturating_add(1);
    v
}

/// Computes Reverse Post-Order traversal of reachable blocks (plus any remaining blocks at end).
pub(crate) fn compute_rpo(func: &IrFunction) -> Vec<BlockId> {
    let mut visited = FxHashSet::default();
    let mut postorder = Vec::with_capacity(func.blocks.len());
    let mut stack: Vec<(BlockId, bool)> = vec![(BlockId(0), false)];

    while let Some((bb_id, expanded)) = stack.pop() {
        if expanded {
            postorder.push(bb_id);
            continue;
        }
        if !visited.insert(bb_id) {
            continue;
        }
        stack.push((bb_id, true));
        if let Some(bb) = func.blocks.get(bb_id.index()) {
            match bb.terminator {
                Terminator::Jump(t, _) => {
                    if !visited.contains(&t) {
                        stack.push((t, false));
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if !visited.contains(&else_bb) {
                        stack.push((else_bb, false));
                    }
                    if !visited.contains(&then_bb) {
                        stack.push((then_bb, false));
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
    }

    postorder.reverse();
    for bb in &func.blocks {
        if !visited.contains(&bb.id) {
            postorder.push(bb.id);
        }
    }
    postorder
}

fn collect_const_ints(func: &IrFunction) -> FxHashMap<ValueId, i64> {
    let mut map = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::ConstInt(k) = inst.op {
                map.insert(inst.result, k);
            }
        }
    }
    map
}

fn collect_const_floats(func: &IrFunction) -> FxHashMap<ValueId, f64> {
    let mut map = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::ConstFloat(f) = inst.op {
                map.insert(inst.result, f);
            }
        }
    }
    map
}

fn op_may_raise(
    op: &IrOp,
    const_ints: &FxHashMap<ValueId, i64>,
    const_floats: &FxHashMap<ValueId, f64>,
) -> bool {
    match op {
        IrOp::ConstInt(_)
        | IrOp::ConstFloat(_)
        | IrOp::ConstBool(_)
        | IrOp::ConstNone
        | IrOp::ConstBigInt(_)
        | IrOp::ConstStr(_)
        | IrOp::ConstBytes(_)
        | IrOp::ConstComplex(_)
        | IrOp::Param(_)
        | IrOp::Copy(_)
        | IrOp::BoxInt(_)
        | IrOp::BoxFloat(_)
        | IrOp::BoxBool(_)
        | IrOp::UnboxInt(_)
        | IrOp::UnboxFloat(_)
        | IrOp::UnboxBool(_)
        | IrOp::IntToFloat(_)
        | IrOp::IntAdd(_, _)
        | IrOp::IntSub(_, _)
        | IrOp::IntMul(_, _)
        | IrOp::IntBitAnd(_, _)
        | IrOp::IntBitOr(_, _)
        | IrOp::IntBitXor(_, _)
        | IrOp::IntShl(_, _)
        | IrOp::IntShr(_, _)
        | IrOp::IntNeg(_)
        | IrOp::IntInvert(_)
        | IrOp::IntCmp(_, _, _)
        | IrOp::FloatAdd(_, _)
        | IrOp::FloatSub(_, _)
        | IrOp::FloatMul(_, _)
        | IrOp::FloatNeg(_)
        | IrOp::FloatSqrt(_)
        | IrOp::FloatToInt(_)
        | IrOp::FloatUnaryMath(_, _)
        | IrOp::FloatBinaryMath(_, _, _)
        | IrOp::FloatFma(_, _, _)
        | IrOp::FloatCmp(_, _, _)
        | IrOp::BoolNot(_)
        | IrOp::DynTruthy(_)
        | IrOp::LoadLocal(_)
        | IrOp::StoreLocal(_, _)
        | IrOp::StoreGlobal(_, _)
        | IrOp::MakeCell(_)
        | IrOp::LoadCell(_)
        | IrOp::StoreCell(_, _)
        | IrOp::LoadClosureEnv(_)
        | IrOp::MakeFunc { .. }
        | IrOp::MakeList(_)
        | IrOp::MakeTuple(_)
        | IrOp::MakeSet(_)
        | IrOp::MakeDict(_)
        | IrOp::ListAppend(_, _)
        | IrOp::TryListAppend(_, _)
        | IrOp::MakeSlice(_, _, _)
        | IrOp::SeqLen(_)
        | IrOp::FastLen(_)
        | IrOp::FastOrd(_)
        | IrOp::FastChr(_)
        | IrOp::IsInstanceBuiltin(_, _)
        | IrOp::PicMethodId { .. }
        | IrOp::PicPreload(_)
        | IrOp::ListIterNext(_, _)
        | IrOp::IsSequence(_)
        | IrOp::IsMapping(_)
        | IrOp::IsStopIter(_)
        | IrOp::StrConcat(_)
        | IrOp::CheckExc
        | IrOp::GetExc
        | IrOp::ClearExc
        | IrOp::PushHandledExc(_)
        | IrOp::PopHandledExc
        | IrOp::FrameSetLocal(_, _)
        | IrOp::ExcMatches(_, _)
        | IrOp::MakeGenerator { .. }
        | IrOp::GenGetState(_)
        | IrOp::GenSetState(_, _)
        | IrOp::GenLoadSlot(_, _)
        | IrOp::GenStoreSlot(_, _, _)
        | IrOp::GenFinish(_, _)
        | IrOp::LastStopValue
        | IrOp::SetLine(_)
        | IrOp::CheckedIntAdd(_, _)
        | IrOp::CheckedIntSub(_, _)
        | IrOp::CheckedIntMul(_, _)
        | IrOp::SumInit
        | IrOp::SumAddI64(_, _)
        | IrOp::SumFinish(_)
        | IrOp::CheckGlobalEpoch
        | IrOp::CheckTypeEpoch
        | IrOp::PinBuffer { .. }
        | IrOp::BufLoadBool(_, _)
        | IrOp::BufLoadI64(_, _)
        | IrOp::BufLoadF64(_, _)
        | IrOp::BufLoadU8(_, _)
        | IrOp::BufLoadI32(_, _)
        | IrOp::BufLoadF32(_, _)
        | IrOp::BufStoreBool(_, _, _)
        | IrOp::BufStoreI64(_, _, _)
        | IrOp::BufStoreF64(_, _, _)
        | IrOp::BufStoreU8(_, _, _)
        | IrOp::BufStoreI32(_, _, _)
        | IrOp::BufStoreF32(_, _, _)
        | IrOp::IsInt(_)
        | IrOp::IsFloat(_)
        | IrOp::IsBool(_)
        | IrOp::ValEqBits(_, _)
        | IrOp::PgoInit(_)
        | IrOp::PgoRecordParam { .. }
        | IrOp::PgoRecordBranch { .. }
        | IrOp::PgoRecordCall { .. }
        | IrOp::BufAllocF64(_)
        | IrOp::BufAllocI64(_)
        | IrOp::FusedDotF64(_, _)
        | IrOp::FusedBufEval { .. }
        | IrOp::FusedBufReduce { .. }
        | IrOp::FusedBufWhere { .. } => false,

        IrOp::IntFloorDiv(_, b) | IrOp::IntMod(_, b) => !const_ints.get(b).is_some_and(|&k| k != 0),
        IrOp::FloatDiv(_, b) => !const_floats.get(b).is_some_and(|&f| f != 0.0),

        IrOp::DynBinOp(_, _, _)
        | IrOp::DynInplaceBinOp(_, _, _)
        | IrOp::DynUnaryOp(_, _)
        | IrOp::DynCmp(_, _, _)
        | IrOp::LoadGlobal(_)
        | IrOp::DelGlobal(_)
        | IrOp::ImportModule(_)
        | IrOp::ImportFromAttr(_, _)
        | IrOp::ImportStar(_)
        | IrOp::CallDirect { .. }
        | IrOp::CallNative { .. }
        | IrOp::CallDyn { .. }
        | IrOp::CallMethod { .. }
        | IrOp::CallDynEx { .. }
        | IrOp::ListExtend(_, _)
        | IrOp::SetAdd(_, _)
        | IrOp::SetUpdate(_, _)
        | IrOp::DictSet(_, _, _)
        | IrOp::DictUpdate(_, _)
        | IrOp::GetItem(_, _)
        | IrOp::SetItem(_, _, _)
        | IrOp::DelItem(_, _)
        | IrOp::UnpackGet(_, _)
        | IrOp::UnpackSlice(_, _, _)
        | IrOp::GetIter(_)
        | IrOp::IterNext(_)
        | IrOp::PrepareClass { .. }
        | IrOp::MakeClass { .. }
        | IrOp::GetAttr(_, _)
        | IrOp::SetAttr(_, _, _)
        | IrOp::DelAttr(_, _)
        | IrOp::FormatValue { .. }
        | IrOp::ExcGroupSplit(_, _)
        | IrOp::SubIterSend(_, _)
        | IrOp::GetAwaitable(_)
        | IrOp::GenSuspend { .. }
        | IrOp::SumAddDyn(_, _)
        | IrOp::Raise(_)
        | IrOp::RaiseFrom(_, _)
        | IrOp::AssertFail(_) => true,
    }
}
