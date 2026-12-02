//! Unboxed scalar binop/unaryop/cmp lowering, builtin coercion folding, and RPO traversal.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, Terminator, UnaryOpKind, ValueId,
};

use crate::specialize::unbox_op;
use crate::type_infer::Coercion;

pub(super) fn try_unbox_binop(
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

pub(super) fn try_unbox_unaryop(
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

pub(super) fn try_unbox_cmp(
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
pub(super) fn fold_coercion(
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

pub(super) fn get_or_unbox(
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
pub(super) fn alloc_val(next_val: &mut u32) -> ValueId {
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
