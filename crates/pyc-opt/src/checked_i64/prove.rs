//! Static `i128` interval overflow-free proofs and bounded `DynBinOp`/`CheckedInt*` rewriting.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BinOpKind, CmpKind, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, ValueId};

use crate::specialize::box_op;

use super::{
    I64_MIN_128, IntRange, SAFE_IDX_BOUND, eval_bitand_range, eval_floordiv_range, eval_mod_range,
    eval_shr_range,
};

/// Pass 1: Proves overflow-free intervals for integer arithmetic in `func`, rewrites bounded
/// `CheckedInt*` / `DynBinOp` / `DynInplaceBinOp` / `DynCmp` to pure `Int*`, and eliminates
/// `CheckExc` after `FloatDiv(_, IntToFloat(d))` / `IntFloorDiv` / `IntMod` when `d != 0`.
pub fn prove_bounded_i64_ops(func: &mut IrFunction) -> bool {
    let mut ranges: FxHashMap<ValueId, IntRange> = FxHashMap::default();
    let mut native_i64: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut native_f64: FxHashMap<ValueId, ValueId> = FxHashMap::default();

    // Pre-identify bounded `range` stop locals (`__pin_int_*` guarded `<= SAFE_IDX_BOUND`, or
    // constant-stored `__range_stop_*` <= SAFE_IDX_BOUND) and zero-started `__range_i_*` counters.
    let mut bounded_stop_locals: FxHashMap<LocalId, i128> = FxHashMap::default();
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::ConstInt(k) = inst.op {
                const_ints.insert(inst.result, k);
            }
        }
    }
    for decl in &func.locals {
        if decl.name.starts_with("__pin_int_") && decl.ty == IrType::Int64 {
            bounded_stop_locals.insert(decl.id, SAFE_IDX_BOUND);
        }
    }
    let mut local_stores: FxHashMap<LocalId, Vec<ValueId>> = FxHashMap::default();
    let mut def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_op.insert(inst.result, inst.op.clone());
            if let IrOp::StoreLocal(loc, v) = inst.op {
                local_stores.entry(loc).or_default().push(v);
            }
        }
    }
    // Also inspect `loop_opt`'s preheader guards: if a block checks `a <= SAFE_IDX_BOUND`,
    // record `a` (SSA ValueId) AND any `LoadLocal(l)` / `StoreLocal(dst, a)` as `[0, SAFE_IDX_BOUND]`!
    let mut bounded_stop_vals: FxHashMap<ValueId, i128> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::IntCmp(CmpKind::LtE, a, b) = inst.op
                && const_ints.get(&b).copied() == Some(SAFE_IDX_BOUND as i64)
            {
                let mut cur = a;
                for _ in 0..8 {
                    bounded_stop_vals.insert(cur, SAFE_IDX_BOUND);
                    match def_op.get(&cur) {
                        Some(IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s)) => {
                            cur = *s;
                        }
                        Some(IrOp::LoadLocal(src)) => {
                            bounded_stop_locals.insert(*src, SAFE_IDX_BOUND);
                            if let Some(svs) = local_stores.get(src)
                                && svs.len() == 1
                            {
                                cur = svs[0];
                            } else {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                for inst2 in &bb.insts {
                    if let IrOp::StoreLocal(dst, v) = inst2.op
                        && v == a
                    {
                        bounded_stop_locals.insert(dst, SAFE_IDX_BOUND);
                    }
                }
            }
        }
    }
    // Helper unwrapping `Copy`/`BoxInt`/`UnboxInt`/`LoadLocal` (including single-store locals like `l0(n)`).
    let resolve_bound = |mut v: ValueId,
                         b_vals: &FxHashMap<ValueId, i128>,
                         b_locs: &FxHashMap<LocalId, i128>|
     -> Option<i128> {
        for _ in 0..6 {
            if let Some(&hi) = b_vals.get(&v) {
                return Some(hi);
            }
            match def_op.get(&v) {
                Some(IrOp::ConstInt(k)) if *k >= 0 && (*k as i128) <= SAFE_IDX_BOUND => {
                    return Some(*k as i128);
                }
                Some(IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s)) => {
                    v = *s;
                }
                Some(IrOp::LoadLocal(src)) => {
                    if let Some(&hi) = b_locs.get(src) {
                        return Some(hi);
                    }
                    if let Some(svs) = local_stores.get(src)
                        && svs.len() == 1
                    {
                        v = svs[0];
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    };

    // Propagate constant / `__pin_int_` / preheader-guarded stop bounds into `__range_stop_*` locals.
    for _ in 0..4 {
        for (loc, vals) in &local_stores {
            let mut max_hi: Option<i128> = None;
            let mut all_ok = !vals.is_empty();
            for &v in vals {
                if let Some(b) = resolve_bound(v, &bounded_stop_vals, &bounded_stop_locals) {
                    max_hi = Some(max_hi.map_or(b, |m| m.max(b)));
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok && let Some(hi) = max_hi {
                bounded_stop_locals.insert(*loc, hi);
            }
        }
    }

    // Identify `__range_i_*` counters (and user targets copied from them) bounded by `[0, stop]`.
    let mut bounded_locals: FxHashMap<LocalId, IntRange> = FxHashMap::default();
    for (&loc, &hi) in &bounded_stop_locals {
        bounded_locals.insert(loc, IntRange::new(0, hi));
    }
    let mut zero_inited_counters: FxHashSet<LocalId> = FxHashSet::default();
    for (loc, vals) in &local_stores {
        if func.locals[loc.index()].name.starts_with("__range_i_")
            && vals
                .iter()
                .any(|v| matches!(def_op.get(v), Some(IrOp::ConstInt(0))))
        {
            zero_inited_counters.insert(*loc);
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::IntCmp(CmpKind::Lt, a, b) = inst.op
                && let Some(IrOp::LoadLocal(cl)) = def_op.get(&a)
                && zero_inited_counters.contains(cl)
                && let Some(hi) = resolve_bound(b, &bounded_stop_vals, &bounded_stop_locals)
            {
                bounded_locals.insert(*cl, IntRange::new(0, hi));
            }
        }
    }

    // Fixed-point interval propagation across instructions and single-source/bounded locals.
    for _round in 0..4 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                let r = match inst.op {
                    IrOp::ConstInt(k) => Some(IntRange::point(k)),
                    IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s) => ranges.get(&s).copied(),
                    IrOp::LoadLocal(loc) => bounded_locals.get(&loc).copied(),
                    IrOp::IntAdd(a, b) | IrOp::CheckedIntAdd(a, b) => ranges
                        .get(&a)
                        .zip(ranges.get(&b))
                        .and_then(|(&ra, &rb)| ra.add(rb)),
                    IrOp::IntSub(a, b) | IrOp::CheckedIntSub(a, b) => ranges
                        .get(&a)
                        .zip(ranges.get(&b))
                        .and_then(|(&ra, &rb)| ra.sub(rb)),
                    IrOp::IntMul(a, b) | IrOp::CheckedIntMul(a, b) => ranges
                        .get(&a)
                        .zip(ranges.get(&b))
                        .and_then(|(&ra, &rb)| ra.mul(rb)),
                    IrOp::IntFloorDiv(a, b) => {
                        eval_floordiv_range(ranges.get(&a).copied(), ranges.get(&b).copied())
                    }
                    IrOp::IntMod(a, b) => {
                        eval_mod_range(ranges.get(&a).copied(), ranges.get(&b).copied())
                    }
                    IrOp::IntBitAnd(a, b) => {
                        eval_bitand_range(ranges.get(&a).copied(), ranges.get(&b).copied())
                    }
                    IrOp::IntShr(a, b) => {
                        eval_shr_range(ranges.get(&a).copied(), ranges.get(&b).copied())
                    }
                    IrOp::DynBinOp(kind, a, b) | IrOp::DynInplaceBinOp(kind, a, b) => {
                        let (ra, rb) = (ranges.get(&a).copied(), ranges.get(&b).copied());
                        match kind {
                            BinOpKind::Add => ra.zip(rb).and_then(|(x, y)| x.add(y)),
                            BinOpKind::Sub => ra.zip(rb).and_then(|(x, y)| x.sub(y)),
                            BinOpKind::Mul => ra.zip(rb).and_then(|(x, y)| x.mul(y)),
                            BinOpKind::FloorDiv => eval_floordiv_range(ra, rb),
                            BinOpKind::Mod => eval_mod_range(ra, rb),
                            BinOpKind::BitAnd => eval_bitand_range(ra, rb),
                            BinOpKind::RShift => eval_shr_range(ra, rb),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(iv) = r {
                    ranges.insert(inst.result, iv);
                }
            }
        }
        // Propagate into locals whose EVERY store has a proven bounded interval (and not already seeded
        // as a counter with a tighter loop-checked upper bound).
        for (loc, vals) in &local_stores {
            if zero_inited_counters.contains(loc) || vals.is_empty() {
                continue;
            }
            let mut acc: Option<IntRange> = None;
            let mut all_bounded = true;
            for &v in vals {
                if let Some(&iv) = ranges.get(&v)
                    && iv.fits_i64()
                {
                    acc = Some(acc.map_or(iv, |prev| prev.join(iv)));
                } else {
                    all_bounded = false;
                    break;
                }
            }
            if all_bounded && let Some(iv) = acc {
                bounded_locals.insert(*loc, iv);
            }
        }
    }

    // Track known raw i64/f64 values behind `BoxInt`/`BoxFloat`/`Copy`/`CheckedInt*` we rewrite!
    let mut changed = false;
    let mut nonzero_div_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut int_to_float_src: FxHashMap<ValueId, ValueId> = FxHashMap::default();

    for bb_idx in 0..func.blocks.len() {
        let old_insts = std::mem::take(&mut func.blocks[bb_idx].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 4);
        let mut last_was_safe_no_exc = false;

        for inst in old_insts {
            let res = inst.result;
            match inst.op {
                IrOp::BoxInt(raw) => {
                    native_i64.insert(res, raw);
                    if let Some(&iv) = ranges.get(&raw) {
                        ranges.insert(res, iv);
                    }
                    new_insts.push(inst);
                }
                IrOp::BoxFloat(raw) => {
                    native_f64.insert(res, raw);
                    new_insts.push(inst);
                }
                IrOp::BoxBool(_) => {
                    new_insts.push(inst);
                }
                IrOp::Copy(src) => {
                    if let Some(&raw) = native_i64.get(&src) {
                        native_i64.insert(res, raw);
                    }
                    if let Some(&raw) = native_f64.get(&src) {
                        native_f64.insert(res, raw);
                    }
                    if let Some(&s) = int_to_float_src.get(&src) {
                        int_to_float_src.insert(res, s);
                    }
                    new_insts.push(inst);
                }
                IrOp::IntToFloat(src) => {
                    int_to_float_src.insert(res, src);
                    if ranges.get(&src).is_some_and(|r| r.excludes_zero()) {
                        nonzero_div_vals.insert(res);
                    }
                    new_insts.push(inst);
                    last_was_safe_no_exc = false;
                }
                IrOp::CheckedIntAdd(a, b)
                | IrOp::CheckedIntSub(a, b)
                | IrOp::CheckedIntMul(a, b) => {
                    let out_iv = match (ranges.get(&a).copied(), ranges.get(&b).copied()) {
                        (Some(ra), Some(rb)) => match inst.op {
                            IrOp::CheckedIntAdd(_, _) => ra.add(rb),
                            IrOp::CheckedIntSub(_, _) => ra.sub(rb),
                            _ => ra.mul(rb),
                        },
                        _ => None,
                    };
                    if let Some(iv) = out_iv
                        && iv.fits_i64()
                    {
                        let raw = ValueId(func.next_value);
                        func.next_value = func.next_value.saturating_add(1);
                        let op = match inst.op {
                            IrOp::CheckedIntAdd(_, _) => IrOp::IntAdd(a, b),
                            IrOp::CheckedIntSub(_, _) => IrOp::IntSub(a, b),
                            _ => IrOp::IntMul(a, b),
                        };
                        new_insts.push(IrInst {
                            result: raw,
                            ty: IrType::Int64,
                            op,
                        });
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: IrOp::BoxInt(raw),
                        });
                        ranges.insert(raw, iv);
                        ranges.insert(res, iv);
                        native_i64.insert(res, raw);
                        changed = true;
                        last_was_safe_no_exc = true;
                    } else {
                        new_insts.push(inst);
                        last_was_safe_no_exc = false;
                    }
                }
                IrOp::DynBinOp(kind, a, b) | IrOp::DynInplaceBinOp(kind, a, b) => {
                    let rewritten = try_rewrite_bounded_dyn_binop(
                        res,
                        kind,
                        a,
                        b,
                        &native_i64,
                        &native_f64,
                        &ranges,
                        &mut func.next_value,
                        &mut new_insts,
                    );
                    if let Some((raw, rty, iv_opt, safe_no_exc)) = rewritten {
                        match rty {
                            IrType::Int64 => {
                                native_i64.insert(res, raw);
                                if let Some(iv) = iv_opt {
                                    ranges.insert(raw, iv);
                                    ranges.insert(res, iv);
                                }
                            }
                            IrType::Float64 => {
                                native_f64.insert(res, raw);
                            }
                            _ => {}
                        }
                        changed = true;
                        last_was_safe_no_exc = safe_no_exc;
                    } else {
                        new_insts.push(inst);
                        last_was_safe_no_exc = false;
                    }
                }
                IrOp::DynCmp(kind, a, b)
                    if matches!(
                        kind,
                        CmpKind::Eq
                            | CmpKind::NotEq
                            | CmpKind::Lt
                            | CmpKind::LtE
                            | CmpKind::Gt
                            | CmpKind::GtE
                    ) =>
                {
                    if let (Some(&na), Some(&nb)) = (native_i64.get(&a), native_i64.get(&b)) {
                        let raw = ValueId(func.next_value);
                        func.next_value = func.next_value.saturating_add(1);
                        new_insts.push(IrInst {
                            result: raw,
                            ty: IrType::Bool,
                            op: IrOp::IntCmp(kind, na, nb),
                        });
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Dyn,
                            op: IrOp::BoxBool(raw),
                        });
                        changed = true;
                        last_was_safe_no_exc = true;
                    } else {
                        new_insts.push(inst);
                        last_was_safe_no_exc = false;
                    }
                }
                IrOp::FloatDiv(_, b) => {
                    let provably_nonzero = nonzero_div_vals.contains(&b)
                        || int_to_float_src
                            .get(&b)
                            .and_then(|s| ranges.get(s))
                            .is_some_and(|r| r.excludes_zero());
                    new_insts.push(inst);
                    last_was_safe_no_exc = provably_nonzero;
                }
                IrOp::IntFloorDiv(a, b) => {
                    let b_const = ranges
                        .get(&b)
                        .copied()
                        .filter(|r| r.lo == r.hi)
                        .map(|r| r.lo);
                    if let Some(d) = b_const
                        && d > 0
                        && (d & (d - 1)) == 0
                        && d <= (1i128 << 62)
                    {
                        if d == 1 {
                            new_insts.push(IrInst {
                                result: res,
                                ty: IrType::Int64,
                                op: IrOp::Copy(a),
                            });
                        } else {
                            let shift = d.trailing_zeros() as i64;
                            let sv = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            new_insts.push(IrInst {
                                result: sv,
                                ty: IrType::Int64,
                                op: IrOp::ConstInt(shift),
                            });
                            ranges.insert(sv, IntRange::point(shift));
                            new_insts.push(IrInst {
                                result: res,
                                ty: IrType::Int64,
                                op: IrOp::IntShr(a, sv),
                            });
                        }
                        if let Some(ra) = ranges.get(&a).copied() {
                            ranges.insert(
                                res,
                                IntRange::new(ra.lo.div_euclid(d), ra.hi.div_euclid(d)),
                            );
                        }
                        changed = true;
                        last_was_safe_no_exc = true;
                    } else {
                        let provably_nonzero = ranges.get(&b).is_some_and(|r| r.excludes_zero());
                        new_insts.push(inst);
                        last_was_safe_no_exc = provably_nonzero;
                    }
                }
                IrOp::IntMod(a, b) => {
                    let b_const = ranges
                        .get(&b)
                        .copied()
                        .filter(|r| r.lo == r.hi)
                        .map(|r| r.lo);
                    if let Some(d) = b_const
                        && d > 0
                        && (d & (d - 1)) == 0
                        && d <= (1i128 << 62)
                    {
                        let mask = (d - 1) as i64;
                        let mv = ValueId(func.next_value);
                        func.next_value = func.next_value.saturating_add(1);
                        new_insts.push(IrInst {
                            result: mv,
                            ty: IrType::Int64,
                            op: IrOp::ConstInt(mask),
                        });
                        ranges.insert(mv, IntRange::point(mask));
                        new_insts.push(IrInst {
                            result: res,
                            ty: IrType::Int64,
                            op: IrOp::IntBitAnd(a, mv),
                        });
                        ranges.insert(res, IntRange::new(0, d - 1));
                        changed = true;
                        last_was_safe_no_exc = true;
                    } else {
                        let provably_nonzero = ranges.get(&b).is_some_and(|r| r.excludes_zero());
                        new_insts.push(inst);
                        last_was_safe_no_exc = provably_nonzero;
                    }
                }
                IrOp::CheckExc if last_was_safe_no_exc => {
                    new_insts.push(IrInst {
                        result: res,
                        ty: IrType::Bool,
                        op: IrOp::ConstBool(false),
                    });
                    changed = true;
                    last_was_safe_no_exc = false;
                }
                _ => {
                    new_insts.push(inst);
                    last_was_safe_no_exc = false;
                }
            }
        }
        func.blocks[bb_idx].insts = new_insts;
    }

    changed
}

/// Runs only the lightweight interval proof + strength-reduction pass across `module`
/// (ideal right after `mem2reg` once promoted SSA chains are exposed).
pub fn prove_bounded_module(module: &mut IrModule) -> bool {
    let mut changed = false;
    for func in &mut module.functions {
        if !func.blocks.is_empty() && prove_bounded_i64_ops(func) {
            changed = true;
        }
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn try_rewrite_bounded_dyn_binop(
    res: ValueId,
    kind: BinOpKind,
    a: ValueId,
    b: ValueId,
    native_i64: &FxHashMap<ValueId, ValueId>,
    native_f64: &FxHashMap<ValueId, ValueId>,
    ranges: &FxHashMap<ValueId, IntRange>,
    next_val: &mut u32,
    out: &mut Vec<IrInst>,
) -> Option<(ValueId, IrType, Option<IntRange>, bool)> {
    // Pure integer op on two known unboxed i64 values whose result provably fits in i64!
    if let (Some(&na), Some(&nb)) = (native_i64.get(&a), native_i64.get(&b)) {
        let ra = ranges.get(&na).copied().or_else(|| ranges.get(&a).copied());
        let rb = ranges.get(&nb).copied().or_else(|| ranges.get(&b).copied());
        match kind {
            BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul => {
                let iv = match (ra, rb) {
                    (Some(x), Some(y)) => match kind {
                        BinOpKind::Add => x.add(y),
                        BinOpKind::Sub => x.sub(y),
                        _ => x.mul(y),
                    },
                    _ => None,
                }?;
                if !iv.fits_i64() {
                    return None;
                }
                let raw = ValueId(*next_val);
                *next_val = next_val.saturating_add(1);
                let op = match kind {
                    BinOpKind::Add => IrOp::IntAdd(na, nb),
                    BinOpKind::Sub => IrOp::IntSub(na, nb),
                    _ => IrOp::IntMul(na, nb),
                };
                out.push(IrInst {
                    result: raw,
                    ty: IrType::Int64,
                    op,
                });
                out.push(IrInst {
                    result: res,
                    ty: IrType::Dyn,
                    op: box_op(IrType::Int64, raw),
                });
                return Some((raw, IrType::Int64, Some(iv), true));
            }
            BinOpKind::FloorDiv | BinOpKind::Mod => {
                let rb_iv = rb?;
                if !rb_iv.excludes_zero() {
                    return None;
                }
                // Guard against `i64::MIN // -1` overflow.
                if rb_iv.lo <= -1 && rb_iv.hi >= -1 {
                    let ra_iv = ra?;
                    if ra_iv.lo <= I64_MIN_128 {
                        return None;
                    }
                }
                let raw = ValueId(*next_val);
                *next_val = next_val.saturating_add(1);
                let op = if kind == BinOpKind::FloorDiv {
                    IrOp::IntFloorDiv(na, nb)
                } else {
                    IrOp::IntMod(na, nb)
                };
                out.push(IrInst {
                    result: raw,
                    ty: IrType::Int64,
                    op,
                });
                out.push(IrInst {
                    result: res,
                    ty: IrType::Dyn,
                    op: box_op(IrType::Int64, raw),
                });
                let out_iv = if kind == BinOpKind::FloorDiv {
                    eval_floordiv_range(ra, Some(rb_iv))
                } else {
                    eval_mod_range(ra, Some(rb_iv))
                };
                return Some((raw, IrType::Int64, out_iv, true));
            }
            BinOpKind::BitAnd | BinOpKind::BitOr | BinOpKind::BitXor => {
                let raw = ValueId(*next_val);
                *next_val = next_val.saturating_add(1);
                let op = match kind {
                    BinOpKind::BitAnd => IrOp::IntBitAnd(na, nb),
                    BinOpKind::BitOr => IrOp::IntBitOr(na, nb),
                    _ => IrOp::IntBitXor(na, nb),
                };
                out.push(IrInst {
                    result: raw,
                    ty: IrType::Int64,
                    op,
                });
                out.push(IrInst {
                    result: res,
                    ty: IrType::Dyn,
                    op: box_op(IrType::Int64, raw),
                });
                let out_iv = if kind == BinOpKind::BitAnd {
                    eval_bitand_range(ra, rb)
                } else {
                    None
                };
                return Some((raw, IrType::Int64, out_iv, true));
            }
            _ => {}
        }
    }

    // Float division by a known non-zero bounded `Int64` (e.g., `1.0 / (ij*(ij+1)//2 + i + 1)`).
    if kind == BinOpKind::Div
        && let Some(&nb) = native_i64.get(&b)
        && let Some(rb) = ranges.get(&nb).copied().or_else(|| ranges.get(&b).copied())
        && rb.excludes_zero()
    {
        let fa = if let Some(&nf) = native_f64.get(&a) {
            Some(nf)
        } else if let Some(&ni) = native_i64.get(&a) {
            let conv = ValueId(*next_val);
            *next_val = next_val.saturating_add(1);
            out.push(IrInst {
                result: conv,
                ty: IrType::Float64,
                op: IrOp::IntToFloat(ni),
            });
            Some(conv)
        } else {
            None
        };
        if let Some(fa) = fa {
            let fb = ValueId(*next_val);
            *next_val = next_val.saturating_add(1);
            out.push(IrInst {
                result: fb,
                ty: IrType::Float64,
                op: IrOp::IntToFloat(nb),
            });
            let raw = ValueId(*next_val);
            *next_val = next_val.saturating_add(1);
            out.push(IrInst {
                result: raw,
                ty: IrType::Float64,
                op: IrOp::FloatDiv(fa, fb),
            });
            out.push(IrInst {
                result: res,
                ty: IrType::Dyn,
                op: box_op(IrType::Float64, raw),
            });
            return Some((raw, IrType::Float64, None, true));
        }
    }

    None
}
