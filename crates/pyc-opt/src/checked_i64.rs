//! Phase 27 — Static Interval Overflow-Free Proof & Chained Checked-`i64` Fast Paths (`checked_i64.rs`).
//!
//! Eliminates runtime FFI calls on integer arithmetic inside impure functions (such as PGO-devirtualized
//! loops, container-mutating loops, and impure arithmetic chains) while preserving 100% exact Python
//! arbitrary-precision `BigInt` overflow and `TypeError`/`ZeroDivisionError` semantics:
//!
//! 1. [`prove_bounded_i64_ops`]: Propagates exact `i128` value intervals `[lo, hi]` across `ConstInt`,
//!    `IntBitAnd(_, mask)`, `IntMod(_, m)`, `IntFloorDiv`, `IntShr`, bounded `range` counters (guarded
//!    by `<= SAFE_IDX_BOUND` or constant stops), and bounded locals. Rewrites provably non-overflowing
//!    `CheckedInt*` and `DynBinOp`/`DynInplaceBinOp`/`DynCmp` directly to unboxed `Int*` + `Box*`, and
//!    eliminates redundant `CheckExc` after `FloatDiv(_, IntToFloat(d))` when `d`'s interval excludes `0`.
//! 2. [`lower_checked_i64_chains`]: For unbounded `DynBinOp`/`DynInplaceBinOp` (`Add | Sub | Mul`)
//!    consuming a `CheckedInt*` result or updating an integer-seeded accumulator local (`acc = 0;
//!    acc += rhs`), emits an inline `IsInt` + `UnboxInt` + `CheckedInt*` fast path bypassing both
//!    `pyc_rt_dyn_binop` and `pyc_rt_check_exc`, with a cold `Dyn` fallback merging via Phase 26
//!    `BasicBlock.params`.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, Terminator,
    ValueId,
};

use crate::passes::visit_op_uses_mut_pub;
use crate::specialize::box_op;

const I64_MIN_128: i128 = i64::MIN as i128;
const I64_MAX_128: i128 = i64::MAX as i128;

/// Upper bound matching `loop_opt::SAFE_IDX_BOUND` (`10^9`) for preheader-guarded loop stops.
const SAFE_IDX_BOUND: i128 = 1_000_000_000;

/// Runs both Phase 27 passes (static interval proof + chained checked-`i64` fast path) on `module`.
/// Returns `true` if any IR was rewritten.
pub fn optimize_checked_i64_module(module: &mut IrModule) -> bool {
    let mut changed = false;
    for func in &mut module.functions {
        if func.blocks.is_empty() {
            continue;
        }
        let c1 = prove_bounded_i64_ops(func);
        let c2 = lower_checked_i64_chains(func);
        let c3 = if c2 {
            prove_bounded_i64_ops(func)
        } else {
            false
        };
        if c1 || c2 || c3 {
            changed = true;
        }
    }
    changed
}

/// Exact closed integer interval `[lo, hi]` in `i128` arithmetic.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct IntRange {
    lo: i128,
    hi: i128,
}

impl IntRange {
    const fn point(k: i64) -> Self {
        let v = k as i128;
        Self { lo: v, hi: v }
    }

    const fn new(lo: i128, hi: i128) -> Self {
        Self { lo, hi }
    }

    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    const fn fits_i64(self) -> bool {
        self.lo >= I64_MIN_128 && self.hi <= I64_MAX_128
    }

    const fn excludes_zero(self) -> bool {
        self.lo > 0 || self.hi < 0
    }

    fn add(self, other: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_add(other.lo)?,
            hi: self.hi.checked_add(other.hi)?,
        })
    }

    fn sub(self, other: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_sub(other.hi)?,
            hi: self.hi.checked_sub(other.lo)?,
        })
    }

    fn mul(self, other: Self) -> Option<Self> {
        let p1 = self.lo.checked_mul(other.lo)?;
        let p2 = self.lo.checked_mul(other.hi)?;
        let p3 = self.hi.checked_mul(other.lo)?;
        let p4 = self.hi.checked_mul(other.hi)?;
        Some(Self {
            lo: p1.min(p2).min(p3).min(p4),
            hi: p1.max(p2).max(p3).max(p4),
        })
    }
}

/// Checks whether a pure specialized callee `callee` has all `IntAdd`/`IntSub`/`IntMul` operations
/// provably within `i64` range when given caller parameter intervals `param_ranges`.
pub fn is_callee_overflow_free_under_ranges(
    callee: &IrFunction,
    param_ranges: &[Option<(i128, i128)>],
) -> bool {
    let mut ranges: FxHashMap<ValueId, IntRange> = FxHashMap::default();
    let mut local_ranges: FxHashMap<LocalId, Option<IntRange>> = FxHashMap::default();

    for _round in 0..4 {
        for bb in &callee.blocks {
            for inst in &bb.insts {
                let r = match inst.op {
                    IrOp::Param(idx) => param_ranges
                        .get(idx as usize)
                        .and_then(|&o| o)
                        .map(|(lo, hi)| IntRange::new(lo, hi)),
                    IrOp::ConstInt(k) => Some(IntRange::point(k)),
                    IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s) => ranges.get(&s).copied(),
                    IrOp::LoadLocal(loc) => local_ranges.get(&loc).copied().flatten(),
                    IrOp::StoreLocal(loc, v) => {
                        let vr = ranges.get(&v).copied();
                        let entry = local_ranges.entry(loc).or_insert(vr);
                        *entry = match (*entry, vr) {
                            (Some(a), Some(b)) => Some(a.join(b)),
                            _ => None,
                        };
                        None
                    }
                    IrOp::IntAdd(a, b) => ranges
                        .get(&a)
                        .zip(ranges.get(&b))
                        .and_then(|(&ra, &rb)| ra.add(rb)),
                    IrOp::IntSub(a, b) => ranges
                        .get(&a)
                        .zip(ranges.get(&b))
                        .and_then(|(&ra, &rb)| ra.sub(rb)),
                    IrOp::IntMul(a, b) => ranges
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
                    _ => None,
                };
                if let Some(iv) = r {
                    ranges.insert(inst.result, iv);
                }
            }
        }
    }

    // Verify EVERY IntAdd/IntSub/IntMul/IntNeg in `callee` provably fits in `i64`!
    for bb in &callee.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::IntAdd(_, _) | IrOp::IntSub(_, _) | IrOp::IntMul(_, _) => {
                    if !ranges.get(&inst.result).is_some_and(|r| r.fits_i64()) {
                        return false;
                    }
                }
                IrOp::IntNeg(a)
                    if !ranges
                        .get(&a)
                        .is_some_and(|r| r.lo > I64_MIN_128 && r.hi <= I64_MAX_128) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

fn eval_floordiv_range(ra: Option<IntRange>, rb: Option<IntRange>) -> Option<IntRange> {
    let ra = ra?;
    let rb = rb?;
    if rb.lo == rb.hi && rb.lo > 0 {
        let d = rb.lo;
        Some(IntRange::new(ra.lo.div_euclid(d), ra.hi.div_euclid(d)))
    } else {
        None
    }
}

fn eval_mod_range(_ra: Option<IntRange>, rb: Option<IntRange>) -> Option<IntRange> {
    let rb = rb?;
    if rb.lo == rb.hi && rb.lo > 0 {
        Some(IntRange::new(0, rb.lo - 1))
    } else {
        None
    }
}

fn eval_bitand_range(ra: Option<IntRange>, rb: Option<IntRange>) -> Option<IntRange> {
    if let Some(b) = rb
        && b.lo >= 0
        && b.lo == b.hi
    {
        return Some(IntRange::new(0, b.hi));
    }
    if let Some(a) = ra
        && a.lo >= 0
        && a.lo == a.hi
    {
        return Some(IntRange::new(0, a.hi));
    }
    None
}

fn eval_shr_range(ra: Option<IntRange>, rb: Option<IntRange>) -> Option<IntRange> {
    let ra = ra?;
    let rb = rb?;
    if rb.lo == rb.hi && (0..63).contains(&rb.lo) {
        let s = rb.lo as u32;
        Some(IntRange::new(ra.lo >> s, ra.hi >> s))
    } else {
        None
    }
}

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

/// Pass 2: Lowers chained `CheckedInt*` consumers AND integer-seeded impure loop accumulators/
/// comparisons/pow2 mod & floordiv (`acc += rhs`, `flips > max_flips`, `perm_count % 2`,
/// `(lo + hi) // 2`) into inline `IsInt` + `UnboxInt` + native/checked fast paths bypassing
/// `pyc_rt_dyn_*` and `pyc_rt_check_exc`, while preserving exact `BigInt` overflow and `TypeError`
/// semantics on the cold `Dyn` fallback!
pub fn lower_checked_i64_chains(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    // Cap expansions per function to keep code size tightly bounded on large stdlib functions.
    let mut total_splits = 0usize;
    let max_splits = 40usize;

    for _round in 0..max_splits {
        let Some(site) = find_checked_chain_site(func) else {
            break;
        };
        apply_checked_chain_split(func, site);
        total_splits += 1;
    }

    total_splits > 0
}

#[derive(Copy, Clone, Debug)]
enum CheckedChainOp {
    Arith { is_inplace: bool, kind: BinOpKind },
    FloatArith { is_inplace: bool, kind: BinOpKind },
    Cmp(CmpKind),
    Pow2Mod { mask: i64 },
    Pow2FloorDiv { shift: i64 },
}

#[derive(Clone, Debug)]
struct CheckedChainSite {
    bb_idx: usize,
    inst_idx: usize,
    op_kind: CheckedChainOp,
    lhs: ValueId,
    rhs: ValueId,
    lhs_raw_i64: Option<ValueId>,
    rhs_raw_i64: Option<ValueId>,
    /// Optional `StoreLocal(slot, orig_res)` sitting between the op and `CheckExc` (as emitted by `coro_split`).
    tail_store: Option<LocalId>,
    /// If the remaining tail is `[StoreLocal?, CheckExc]` driving a `Branch`, record
    /// `(exc_bb, ok_bb, ok_args)` so the fast path skips `CheckExc` completely!
    tail_exc: Option<(BlockId, BlockId, Vec<ValueId>)>,
}

fn find_checked_chain_site(func: &IrFunction) -> Option<CheckedChainSite> {
    // 1. Collect `ConstInt`, `BoxInt(raw)`, `BoxFloat(raw)`, `CheckedInt*`, obviously non-int values,
    //    and int/float-seeded locals in O(N).
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut box_int_raw: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut box_float_raw: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut int_likely_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut float_likely_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut int_seeded_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut float_seeded_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut non_int_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut non_int_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut non_float_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut non_float_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut guard_vals: FxHashSet<ValueId> = FxHashSet::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::ConstInt(k) => {
                    const_ints.insert(inst.result, k);
                }
                IrOp::BoxInt(raw) => {
                    box_int_raw.insert(inst.result, raw);
                    int_likely_vals.insert(inst.result);
                    non_float_vals.insert(inst.result);
                }
                IrOp::BoxFloat(raw) => {
                    box_float_raw.insert(inst.result, raw);
                    float_likely_vals.insert(inst.result);
                    non_int_vals.insert(inst.result);
                }
                IrOp::CheckedIntAdd(_, _)
                | IrOp::CheckedIntSub(_, _)
                | IrOp::CheckedIntMul(_, _) => {
                    int_likely_vals.insert(inst.result);
                    non_float_vals.insert(inst.result);
                }
                IrOp::IsInt(_) | IrOp::IsFloat(_) => {
                    guard_vals.insert(inst.result);
                }
                IrOp::ConstStr(_)
                | IrOp::ConstBytes(_)
                | IrOp::ConstNone
                | IrOp::BoxBool(_)
                | IrOp::MakeList(_)
                | IrOp::MakeTuple(_)
                | IrOp::MakeDict(_)
                | IrOp::MakeSet(_)
                | IrOp::StrConcat(_) => {
                    non_int_vals.insert(inst.result);
                    non_float_vals.insert(inst.result);
                }
                _ => {}
            }
        }
    }

    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                if non_int_vals.contains(&val) {
                    non_int_locals.insert(loc);
                } else if box_int_raw.contains_key(&val) || int_likely_vals.contains(&val) {
                    int_seeded_locals.insert(loc);
                }
                if non_float_vals.contains(&val) {
                    non_float_locals.insert(loc);
                } else if box_float_raw.contains_key(&val) || float_likely_vals.contains(&val) {
                    float_seeded_locals.insert(loc);
                }
            }
        }
    }
    for loc in &non_int_locals {
        int_seeded_locals.remove(loc);
    }
    for loc in &non_float_locals {
        float_seeded_locals.remove(loc);
    }

    // Mark blocks that already belong to an `IsInt`/`IsFloat` slow fallback path so we never re-split them.
    let mut slow_blocks: FxHashSet<BlockId> = FxHashSet::default();
    for bb in &func.blocks {
        if let Terminator::Branch { cond, else_bb, .. } = bb.terminator
            && guard_vals.contains(&cond)
        {
            slow_blocks.insert(else_bb);
        }
    }

    // Propagate `int_likely_vals`, `float_likely_vals`, and seeded locals through `Copy`,
    // `LoadLocal`, `StoreLocal`, and block params.
    for _ in 0..4 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst.op {
                    IrOp::Copy(src) => {
                        if int_likely_vals.contains(&src) {
                            int_likely_vals.insert(inst.result);
                        }
                        if float_likely_vals.contains(&src) {
                            float_likely_vals.insert(inst.result);
                        }
                    }
                    IrOp::LoadLocal(loc) => {
                        if int_seeded_locals.contains(&loc) {
                            int_likely_vals.insert(inst.result);
                        }
                        if float_seeded_locals.contains(&loc) {
                            float_likely_vals.insert(inst.result);
                        }
                    }
                    IrOp::StoreLocal(loc, val) => {
                        if int_likely_vals.contains(&val) && !non_int_locals.contains(&loc) {
                            int_seeded_locals.insert(loc);
                        }
                        if float_likely_vals.contains(&val) && !non_float_locals.contains(&loc) {
                            float_seeded_locals.insert(loc);
                        }
                    }
                    _ => {}
                }
            }
            bb.terminator.for_each_edge(|target, args| {
                if let Some(tb) = func.blocks.get(target.index()) {
                    for (&(pv, pty), &arg) in tb.params.iter().zip(args.iter()) {
                        if pty == IrType::Dyn {
                            if int_likely_vals.contains(&arg) {
                                int_likely_vals.insert(pv);
                            }
                            if float_likely_vals.contains(&arg) {
                                float_likely_vals.insert(pv);
                            }
                        }
                    }
                }
            });
        }
    }

    let is_small_fn = func.blocks.len() <= 160;
    let mut scalar_candidate_vals: FxHashSet<ValueId> = FxHashSet::default();
    if is_small_fn {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if matches!(
                    inst.op,
                    IrOp::Param(_) | IrOp::GetAttr(_, _) | IrOp::PicPreload(_) | IrOp::LoadLocal(_)
                ) && !non_int_vals.contains(&inst.result)
                {
                    scalar_candidate_vals.insert(inst.result);
                }
            }
        }
    }

    // Find the first eligible integer-likely or float-likely op NOT in a slow block.
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if slow_blocks.contains(&bb.id) {
            continue;
        }
        for (inst_idx, inst) in bb.insts.iter().enumerate() {
            let (op_kind, lhs, rhs) = match inst.op {
                IrOp::DynBinOp(
                    k @ (BinOpKind::Add
                    | BinOpKind::Sub
                    | BinOpKind::Mul
                    | BinOpKind::BitXor
                    | BinOpKind::BitAnd
                    | BinOpKind::BitOr),
                    a,
                    b,
                ) => {
                    if matches!(k, BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul)
                        && (float_likely_vals.contains(&a) || float_likely_vals.contains(&b))
                        && !non_float_vals.contains(&a)
                        && !non_float_vals.contains(&b)
                    {
                        (
                            CheckedChainOp::FloatArith {
                                is_inplace: false,
                                kind: k,
                            },
                            a,
                            b,
                        )
                    } else {
                        (
                            CheckedChainOp::Arith {
                                is_inplace: false,
                                kind: k,
                            },
                            a,
                            b,
                        )
                    }
                }
                IrOp::DynInplaceBinOp(
                    k @ (BinOpKind::Add
                    | BinOpKind::Sub
                    | BinOpKind::Mul
                    | BinOpKind::BitXor
                    | BinOpKind::BitAnd
                    | BinOpKind::BitOr),
                    a,
                    b,
                ) => {
                    if matches!(k, BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul)
                        && (float_likely_vals.contains(&a) || float_likely_vals.contains(&b))
                        && !non_float_vals.contains(&a)
                        && !non_float_vals.contains(&b)
                    {
                        (
                            CheckedChainOp::FloatArith {
                                is_inplace: true,
                                kind: k,
                            },
                            a,
                            b,
                        )
                    } else {
                        (
                            CheckedChainOp::Arith {
                                is_inplace: true,
                                kind: k,
                            },
                            a,
                            b,
                        )
                    }
                }
                IrOp::DynCmp(
                    k @ (CmpKind::Eq
                    | CmpKind::NotEq
                    | CmpKind::Lt
                    | CmpKind::LtE
                    | CmpKind::Gt
                    | CmpKind::GtE),
                    a,
                    b,
                ) => (CheckedChainOp::Cmp(k), a, b),
                IrOp::DynBinOp(BinOpKind::Mod, a, b) => {
                    let Some(&raw_b) = box_int_raw.get(&b) else {
                        continue;
                    };
                    let Some(&d) = const_ints.get(&raw_b) else {
                        continue;
                    };
                    if d <= 0 || (d & (d - 1)) != 0 {
                        continue;
                    }
                    (CheckedChainOp::Pow2Mod { mask: d - 1 }, a, b)
                }
                IrOp::DynBinOp(BinOpKind::FloorDiv, a, b) => {
                    let Some(&raw_b) = box_int_raw.get(&b) else {
                        continue;
                    };
                    let Some(&d) = const_ints.get(&raw_b) else {
                        continue;
                    };
                    if d <= 1 || (d & (d - 1)) != 0 || d > (1i64 << 62) {
                        continue;
                    }
                    (
                        CheckedChainOp::Pow2FloorDiv {
                            shift: i64::from(d.trailing_zeros()),
                        },
                        a,
                        b,
                    )
                }
                _ => continue,
            };

            let (lhs_raw, rhs_raw) = if matches!(op_kind, CheckedChainOp::FloatArith { .. }) {
                (
                    box_float_raw.get(&lhs).copied(),
                    box_float_raw.get(&rhs).copied(),
                )
            } else {
                (
                    box_int_raw.get(&lhs).copied(),
                    box_int_raw.get(&rhs).copied(),
                )
            };
            let lhs_likely = int_likely_vals.contains(&lhs);
            let rhs_likely = int_likely_vals.contains(&rhs);

            let eligible = match op_kind {
                CheckedChainOp::FloatArith { .. } => true,
                CheckedChainOp::Arith { kind, .. } => {
                    (lhs_likely && rhs_likely)
                        || (lhs_likely && kind == BinOpKind::Add && !non_int_vals.contains(&rhs))
                        || (is_small_fn
                            && (lhs_likely || scalar_candidate_vals.contains(&lhs))
                            && (rhs_likely || scalar_candidate_vals.contains(&rhs))
                            && !non_int_vals.contains(&lhs)
                            && !non_int_vals.contains(&rhs))
                }
                CheckedChainOp::Cmp(_) => {
                    (lhs_likely && !non_int_vals.contains(&rhs))
                        || (rhs_likely && !non_int_vals.contains(&lhs))
                }
                CheckedChainOp::Pow2Mod { .. } | CheckedChainOp::Pow2FloorDiv { .. } => lhs_likely,
            };
            if !eligible {
                continue;
            }

            // Check if the rest of the block is `[CheckExc]` OR `[StoreLocal(slot, res), CheckExc]`
            // followed by `Branch(exc, err_bb, ok_bb)`.
            let (tail_store, chk_idx) = if inst_idx + 2 == bb.insts.len()
                && matches!(bb.insts[inst_idx + 1].op, IrOp::CheckExc)
            {
                (None, Some(inst_idx + 1))
            } else if inst_idx + 3 == bb.insts.len()
                && let IrOp::StoreLocal(slot, sv) = bb.insts[inst_idx + 1].op
                && sv == inst.result
                && matches!(bb.insts[inst_idx + 2].op, IrOp::CheckExc)
            {
                (Some(slot), Some(inst_idx + 2))
            } else {
                (None, None)
            };
            let tail_exc = if let Some(ci) = chk_idx
                && let Terminator::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } = &bb.terminator
                && *cond == bb.insts[ci].result
                && then_args.is_empty()
            {
                Some((*then_bb, *else_bb, else_args.clone()))
            } else {
                None
            };
            let tail_store = if tail_exc.is_some() { tail_store } else { None };

            return Some(CheckedChainSite {
                bb_idx,
                inst_idx,
                op_kind,
                lhs,
                rhs,
                lhs_raw_i64: lhs_raw,
                rhs_raw_i64: rhs_raw,
                tail_store,
                tail_exc,
            });
        }
    }

    None
}

fn apply_checked_chain_split(func: &mut IrFunction, site: CheckedChainSite) {
    let orig_bb_id = func.blocks[site.bb_idx].id;
    let orig_inst = func.blocks[site.bb_idx].insts[site.inst_idx].clone();
    let orig_res = orig_inst.result;

    // Fast non-splitting rewrite when BOTH operands are already `BoxInt`!
    if let (Some(ua), Some(ub)) = (site.lhs_raw_i64, site.rhs_raw_i64) {
        let mut repl: Vec<IrInst> = Vec::with_capacity(3);
        match site.op_kind {
            CheckedChainOp::Arith { kind, .. } => match kind {
                BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul => {
                    let cop = match kind {
                        BinOpKind::Add => IrOp::CheckedIntAdd(ua, ub),
                        BinOpKind::Sub => IrOp::CheckedIntSub(ua, ub),
                        _ => IrOp::CheckedIntMul(ua, ub),
                    };
                    repl.push(IrInst {
                        result: orig_res,
                        ty: IrType::Dyn,
                        op: cop,
                    });
                }
                BinOpKind::BitXor | BinOpKind::BitAnd | BinOpKind::BitOr => {
                    let raw = ValueId(func.next_value);
                    func.next_value = func.next_value.saturating_add(1);
                    let bop = match kind {
                        BinOpKind::BitXor => IrOp::IntBitXor(ua, ub),
                        BinOpKind::BitAnd => IrOp::IntBitAnd(ua, ub),
                        _ => IrOp::IntBitOr(ua, ub),
                    };
                    repl.push(IrInst {
                        result: raw,
                        ty: IrType::Int64,
                        op: bop,
                    });
                    repl.push(IrInst {
                        result: orig_res,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(raw),
                    });
                }
                _ => {}
            },
            CheckedChainOp::FloatArith { kind, .. } => {
                let raw = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                let fop = match kind {
                    BinOpKind::Add => IrOp::FloatAdd(ua, ub),
                    BinOpKind::Sub => IrOp::FloatSub(ua, ub),
                    _ => IrOp::FloatMul(ua, ub),
                };
                repl.push(IrInst {
                    result: raw,
                    ty: IrType::Float64,
                    op: fop,
                });
                repl.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxFloat(raw),
                });
            }
            CheckedChainOp::Cmp(ck) => {
                let raw = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                repl.push(IrInst {
                    result: raw,
                    ty: IrType::Bool,
                    op: IrOp::IntCmp(ck, ua, ub),
                });
                repl.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxBool(raw),
                });
            }
            CheckedChainOp::Pow2Mod { mask } => {
                let mv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                let raw = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                repl.push(IrInst {
                    result: mv,
                    ty: IrType::Int64,
                    op: IrOp::ConstInt(mask),
                });
                repl.push(IrInst {
                    result: raw,
                    ty: IrType::Int64,
                    op: IrOp::IntBitAnd(ua, mv),
                });
                repl.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxInt(raw),
                });
            }
            CheckedChainOp::Pow2FloorDiv { shift } => {
                let sv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                let raw = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                repl.push(IrInst {
                    result: sv,
                    ty: IrType::Int64,
                    op: IrOp::ConstInt(shift),
                });
                repl.push(IrInst {
                    result: raw,
                    ty: IrType::Int64,
                    op: IrOp::IntShr(ua, sv),
                });
                repl.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxInt(raw),
                });
            }
        }
        let saved_store = site
            .tail_store
            .map(|_| func.blocks[site.bb_idx].insts[site.inst_idx + 1].clone());
        let bb = &mut func.blocks[site.bb_idx];
        if let Some((_, ok_bb, ok_args)) = site.tail_exc {
            bb.insts.truncate(site.inst_idx);
            bb.insts.extend(repl);
            if let Some(st_inst) = saved_store {
                bb.insts.push(st_inst);
            }
            bb.terminator = Terminator::Jump(ok_bb, ok_args);
        } else {
            let tail = bb.insts.split_off(site.inst_idx + 1);
            bb.insts.pop();
            bb.insts.extend(repl);
            bb.insts.extend(tail);
        }
        return;
    }

    // Split instructions of `orig_bb` around `site.inst_idx`.
    let tail_insts: Vec<IrInst> = func.blocks[site.bb_idx].insts.split_off(site.inst_idx + 1);
    let _removed = func.blocks[site.bb_idx].insts.pop();
    let orig_term = func.blocks[site.bb_idx].terminator.clone();

    // Allocate blocks:
    //   orig_bb -> IsInt/IsFloat(lhs) [-> chk_rhs_bb -> IsInt/IsFloat(rhs)] -> fast_bb / slow_bb -> merge_bb(res_p)
    let is_float = matches!(site.op_kind, CheckedChainOp::FloatArith { .. });
    let fast_bb = func.new_block();
    let slow_bb = func.new_block();
    let merge_bb = func.new_block();
    let merged_val = func.add_block_param(merge_bb, IrType::Dyn);

    let mk_guard = |v: ValueId| {
        if is_float {
            IrOp::IsFloat(v)
        } else {
            IrOp::IsInt(v)
        }
    };

    // Build guard chain from `orig_bb`.
    match (site.lhs_raw_i64, site.rhs_raw_i64) {
        (None, None) => {
            let chk_rhs_bb = func.new_block();
            let is_l = func.emit(orig_bb_id, IrType::Bool, mk_guard(site.lhs));
            func.terminate(orig_bb_id, Terminator::branch(is_l, chk_rhs_bb, slow_bb));
            let is_r = func.emit(chk_rhs_bb, IrType::Bool, mk_guard(site.rhs));
            func.terminate(chk_rhs_bb, Terminator::branch(is_r, fast_bb, slow_bb));
        }
        (None, Some(_)) => {
            let is_l = func.emit(orig_bb_id, IrType::Bool, mk_guard(site.lhs));
            func.terminate(orig_bb_id, Terminator::branch(is_l, fast_bb, slow_bb));
        }
        (Some(_), None) => {
            let is_r = func.emit(orig_bb_id, IrType::Bool, mk_guard(site.rhs));
            func.terminate(orig_bb_id, Terminator::branch(is_r, fast_bb, slow_bb));
        }
        (Some(_), Some(_)) => {
            func.terminate(orig_bb_id, Terminator::jump(fast_bb));
        }
    }

    // Fast path: UnboxInt/UnboxFloat + native op -> merge_bb.
    let fast_res = match site.op_kind {
        CheckedChainOp::FloatArith { kind, .. } => {
            let fa = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Float64, IrOp::UnboxFloat(site.lhs)),
            };
            let fb = match site.rhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Float64, IrOp::UnboxFloat(site.rhs)),
            };
            let fop = match kind {
                BinOpKind::Add => IrOp::FloatAdd(fa, fb),
                BinOpKind::Sub => IrOp::FloatSub(fa, fb),
                _ => IrOp::FloatMul(fa, fb),
            };
            let raw = func.emit(fast_bb, IrType::Float64, fop);
            func.emit(fast_bb, IrType::Dyn, IrOp::BoxFloat(raw))
        }
        CheckedChainOp::Arith { kind, .. } => {
            let ua = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.lhs)),
            };
            let ub = match site.rhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.rhs)),
            };
            match kind {
                BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul => {
                    let checked_op = match kind {
                        BinOpKind::Add => IrOp::CheckedIntAdd(ua, ub),
                        BinOpKind::Sub => IrOp::CheckedIntSub(ua, ub),
                        _ => IrOp::CheckedIntMul(ua, ub),
                    };
                    func.emit(fast_bb, IrType::Dyn, checked_op)
                }
                BinOpKind::BitXor | BinOpKind::BitAnd | BinOpKind::BitOr => {
                    let bop = match kind {
                        BinOpKind::BitXor => IrOp::IntBitXor(ua, ub),
                        BinOpKind::BitAnd => IrOp::IntBitAnd(ua, ub),
                        _ => IrOp::IntBitOr(ua, ub),
                    };
                    let raw = func.emit(fast_bb, IrType::Int64, bop);
                    func.emit(fast_bb, IrType::Dyn, IrOp::BoxInt(raw))
                }
                _ => func.emit(fast_bb, IrType::Dyn, IrOp::ConstNone),
            }
        }
        CheckedChainOp::Cmp(ck) => {
            let ua = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.lhs)),
            };
            let ub = match site.rhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.rhs)),
            };
            let raw = func.emit(fast_bb, IrType::Bool, IrOp::IntCmp(ck, ua, ub));
            func.emit(fast_bb, IrType::Dyn, IrOp::BoxBool(raw))
        }
        CheckedChainOp::Pow2Mod { mask } => {
            let ua = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.lhs)),
            };
            let mv = func.emit(fast_bb, IrType::Int64, IrOp::ConstInt(mask));
            let raw = func.emit(fast_bb, IrType::Int64, IrOp::IntBitAnd(ua, mv));
            func.emit(fast_bb, IrType::Dyn, IrOp::BoxInt(raw))
        }
        CheckedChainOp::Pow2FloorDiv { shift } => {
            let ua = match site.lhs_raw_i64 {
                Some(raw) => raw,
                None => func.emit(fast_bb, IrType::Int64, IrOp::UnboxInt(site.lhs)),
            };
            let sv = func.emit(fast_bb, IrType::Int64, IrOp::ConstInt(shift));
            let raw = func.emit(fast_bb, IrType::Int64, IrOp::IntShr(ua, sv));
            func.emit(fast_bb, IrType::Dyn, IrOp::BoxInt(raw))
        }
    };
    func.terminate(fast_bb, Terminator::Jump(merge_bb, vec![fast_res]));

    // Slow path: original dynamic op (+ `CheckExc` if `tail_exc` matched!).
    let slow_op = match site.op_kind {
        CheckedChainOp::Arith {
            is_inplace: true,
            kind,
        }
        | CheckedChainOp::FloatArith {
            is_inplace: true,
            kind,
        } => IrOp::DynInplaceBinOp(kind, site.lhs, site.rhs),
        CheckedChainOp::Arith {
            is_inplace: false,
            kind,
        }
        | CheckedChainOp::FloatArith {
            is_inplace: false,
            kind,
        } => IrOp::DynBinOp(kind, site.lhs, site.rhs),
        CheckedChainOp::Cmp(ck) => IrOp::DynCmp(ck, site.lhs, site.rhs),
        CheckedChainOp::Pow2Mod { .. } => IrOp::DynBinOp(BinOpKind::Mod, site.lhs, site.rhs),
        CheckedChainOp::Pow2FloorDiv { .. } => {
            IrOp::DynBinOp(BinOpKind::FloorDiv, site.lhs, site.rhs)
        }
    };
    let slow_res = func.emit(slow_bb, IrType::Dyn, slow_op);

    if let Some((exc_bb, ok_bb, ok_args)) = site.tail_exc {
        let slow_exc = func.emit(slow_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            slow_bb,
            Terminator::Branch {
                cond: slow_exc,
                then_bb: exc_bb,
                then_args: Vec::new(),
                else_bb: merge_bb,
                else_args: vec![slow_res],
            },
        );
        if site.tail_store.is_some()
            && let Some(st_inst) = tail_insts.into_iter().next()
        {
            func.blocks[merge_bb.index()].insts.push(st_inst);
        }
        // `merge_bb` jumps directly to `ok_bb(ok_args)` (rewriting `orig_res -> merged_val`).
        let mut new_ok_args = ok_args;
        for a in &mut new_ok_args {
            if *a == orig_res {
                *a = merged_val;
            }
        }
        func.terminate(merge_bb, Terminator::Jump(ok_bb, new_ok_args));
    } else {
        func.terminate(slow_bb, Terminator::Jump(merge_bb, vec![slow_res]));
        func.blocks[merge_bb.index()].insts = tail_insts;
        func.blocks[merge_bb.index()].terminator = orig_term;
        for (b, _, _) in &mut func.branch_weights {
            if *b == orig_bb_id {
                *b = merge_bb;
            }
        }
    }

    // Rewrite every remaining use of `orig_res` across the entire function to `merged_val`!
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            visit_op_uses_mut_pub(&mut inst.op, |u| {
                if *u == orig_res {
                    *u = merged_val;
                }
            });
        }
        bb.terminator
            .rewrite_uses(|u| if u == orig_res { merged_val } else { u });
    }
}
