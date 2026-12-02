//! Phase 27 — Static Interval Overflow-Free Proof & Chained Checked-`i64` Fast Paths.

mod chains;
mod prove;

use rustc_hash::FxHashMap;

use pyc_ir::{IrFunction, IrModule, IrOp, LocalId, ValueId};

pub use self::chains::lower_checked_i64_chains;
pub use self::prove::{prove_bounded_i64_ops, prove_bounded_module};

pub(super) const I64_MIN_128: i128 = i64::MIN as i128;
pub(super) const I64_MAX_128: i128 = i64::MAX as i128;
pub(super) const SAFE_IDX_BOUND: i128 = 1_000_000_000;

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
pub(super) struct IntRange {
    pub(super) lo: i128,
    pub(super) hi: i128,
}

impl IntRange {
    pub(super) const fn point(k: i64) -> Self {
        let v = k as i128;
        Self { lo: v, hi: v }
    }

    pub(super) const fn new(lo: i128, hi: i128) -> Self {
        Self { lo, hi }
    }

    pub(super) fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    pub(super) const fn fits_i64(self) -> bool {
        self.lo >= I64_MIN_128 && self.hi <= I64_MAX_128
    }

    pub(super) const fn excludes_zero(self) -> bool {
        self.lo > 0 || self.hi < 0
    }

    pub(super) fn add(self, other: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_add(other.lo)?,
            hi: self.hi.checked_add(other.hi)?,
        })
    }

    pub(super) fn sub(self, other: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_sub(other.hi)?,
            hi: self.hi.checked_sub(other.lo)?,
        })
    }

    pub(super) fn mul(self, other: Self) -> Option<Self> {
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

pub(super) fn eval_floordiv_range(ra: Option<IntRange>, rb: Option<IntRange>) -> Option<IntRange> {
    let ra = ra?;
    let rb = rb?;
    if rb.lo == rb.hi && rb.lo > 0 {
        let d = rb.lo;
        Some(IntRange::new(ra.lo.div_euclid(d), ra.hi.div_euclid(d)))
    } else {
        None
    }
}

pub(super) fn eval_mod_range(_ra: Option<IntRange>, rb: Option<IntRange>) -> Option<IntRange> {
    let rb = rb?;
    if rb.lo == rb.hi && rb.lo > 0 {
        Some(IntRange::new(0, rb.lo - 1))
    } else {
        None
    }
}

pub(super) fn eval_bitand_range(ra: Option<IntRange>, rb: Option<IntRange>) -> Option<IntRange> {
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

pub(super) fn eval_shr_range(ra: Option<IntRange>, rb: Option<IntRange>) -> Option<IntRange> {
    let ra = ra?;
    let rb = rb?;
    if rb.lo == rb.hi && (0..63).contains(&rb.lo) {
        let s = rb.lo as u32;
        Some(IntRange::new(ra.lo >> s, ra.hi >> s))
    } else {
        None
    }
}
