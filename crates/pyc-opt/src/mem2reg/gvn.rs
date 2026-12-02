//! Dominator-tree scoped Global Value Numbering (GVN) with global/epoch barrier soundness.

use rustc_hash::FxHashMap;

use pyc_ir::{BinOpKind, BlockId, CmpKind, IrFunction, IrOp, ValueId};

use crate::passes::visit_op_uses_mut;

use super::dom::DomTree;
use super::ssa::op_may_drop_or_drain;

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
enum GvnExpr {
    ConstInt(i64),
    ConstFloat(u64),
    ConstBool(bool),
    ConstNone,
    IntBin(BinOpKind, ValueId, ValueId),
    IntNeg(ValueId),
    IntInvert(ValueId),
    IntToFloat(ValueId),
    IntCmp(CmpKind, ValueId, ValueId),
    FloatBin(BinOpKind, ValueId, ValueId),
    FloatNeg(ValueId),
    FloatSqrt(ValueId),
    FloatCmp(CmpKind, ValueId, ValueId),
    BoolNot(ValueId),
    BoxFloat(ValueId),
    BoxBool(ValueId),
    UnboxInt(ValueId),
    UnboxFloat(ValueId),
    UnboxBool(ValueId),
    IsInt(ValueId),
    IsFloat(ValueId),
    IsBool(ValueId),
    ValEqBits(ValueId, ValueId),
}

fn canonical_pair(a: ValueId, b: ValueId) -> (ValueId, ValueId) {
    if a.0 <= b.0 { (a, b) } else { (b, a) }
}

fn op_to_gvn_expr(op: &IrOp) -> Option<GvnExpr> {
    Some(match *op {
        IrOp::ConstInt(k) => GvnExpr::ConstInt(k),
        IrOp::ConstFloat(f) => GvnExpr::ConstFloat(f.to_bits()),
        IrOp::ConstBool(b) => GvnExpr::ConstBool(b),
        IrOp::ConstNone => GvnExpr::ConstNone,
        IrOp::IntAdd(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::Add, x, y)
        }
        IrOp::IntSub(a, b) => GvnExpr::IntBin(BinOpKind::Sub, a, b),
        IrOp::IntMul(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::Mul, x, y)
        }
        IrOp::IntBitAnd(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::BitAnd, x, y)
        }
        IrOp::IntBitOr(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::BitOr, x, y)
        }
        IrOp::IntBitXor(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::IntBin(BinOpKind::BitXor, x, y)
        }
        IrOp::IntShl(a, b) => GvnExpr::IntBin(BinOpKind::LShift, a, b),
        IrOp::IntShr(a, b) => GvnExpr::IntBin(BinOpKind::RShift, a, b),
        IrOp::IntNeg(a) => GvnExpr::IntNeg(a),
        IrOp::IntInvert(a) => GvnExpr::IntInvert(a),
        IrOp::IntToFloat(a) => GvnExpr::IntToFloat(a),
        IrOp::IntCmp(k, a, b) => {
            let (x, y) = if matches!(k, CmpKind::Eq | CmpKind::NotEq) {
                canonical_pair(a, b)
            } else {
                (a, b)
            };
            GvnExpr::IntCmp(k, x, y)
        }
        IrOp::FloatAdd(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::FloatBin(BinOpKind::Add, x, y)
        }
        IrOp::FloatSub(a, b) => GvnExpr::FloatBin(BinOpKind::Sub, a, b),
        IrOp::FloatMul(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::FloatBin(BinOpKind::Mul, x, y)
        }
        IrOp::FloatNeg(a) => GvnExpr::FloatNeg(a),
        IrOp::FloatSqrt(a) => GvnExpr::FloatSqrt(a),
        IrOp::FloatCmp(k, a, b) => {
            let (x, y) = if matches!(k, CmpKind::Eq | CmpKind::NotEq) {
                canonical_pair(a, b)
            } else {
                (a, b)
            };
            GvnExpr::FloatCmp(k, x, y)
        }
        IrOp::BoolNot(a) => GvnExpr::BoolNot(a),
        IrOp::BoxFloat(a) => GvnExpr::BoxFloat(a),
        IrOp::BoxBool(a) => GvnExpr::BoxBool(a),
        IrOp::UnboxInt(a) => GvnExpr::UnboxInt(a),
        IrOp::UnboxFloat(a) => GvnExpr::UnboxFloat(a),
        IrOp::UnboxBool(a) => GvnExpr::UnboxBool(a),
        IrOp::IsInt(a) => GvnExpr::IsInt(a),
        IrOp::IsFloat(a) => GvnExpr::IsFloat(a),
        IrOp::IsBool(a) => GvnExpr::IsBool(a),
        IrOp::ValEqBits(a, b) => {
            let (x, y) = canonical_pair(a, b);
            GvnExpr::ValEqBits(x, y)
        }
        _ => return None,
    })
}

fn is_global_or_epoch_barrier(op: &IrOp) -> bool {
    op_may_drop_or_drain(op)
}

pub(super) fn gvn_function(func: &mut IrFunction) -> usize {
    if func.blocks.is_empty() {
        return 0;
    }
    let dom = DomTree::build(func);
    let mut pure_table: FxHashMap<GvnExpr, ValueId> = FxHashMap::default();
    let mut vn: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut eliminated = 0usize;

    // Scoped global/epoch state inherited only across single-predecessor dominated edges.
    #[derive(Clone, Default)]
    struct BarrierState {
        globals: FxHashMap<String, ValueId>,
        global_epoch: Option<ValueId>,
        type_epoch: Option<ValueId>,
    }

    enum GvnFrame {
        Enter(BlockId, BarrierState),
        Exit { added_pure: Vec<GvnExpr> },
    }

    let mut stack: Vec<GvnFrame> = vec![GvnFrame::Enter(BlockId(0), BarrierState::default())];

    while let Some(frame) = stack.pop() {
        match frame {
            GvnFrame::Exit { added_pure } => {
                for key in added_pure {
                    pure_table.remove(&key);
                }
            }
            GvnFrame::Enter(bid, mut bstate) => {
                let bi = bid.index();
                // At any merge block or loop header (`preds.len() != 1`), invalidate global/epoch cache!
                if bid != BlockId(0) && dom.preds[bi].len() != 1 {
                    bstate = BarrierState::default();
                }

                let mut added_pure: Vec<GvnExpr> = Vec::new();
                // Also allow intra-block `BoxInt` deduplication (never across loop back-edges!).
                let mut local_box_int: FxHashMap<ValueId, ValueId> = FxHashMap::default();

                let resolve = |v: ValueId, vn: &FxHashMap<ValueId, ValueId>| -> ValueId {
                    vn.get(&v).copied().unwrap_or(v)
                };

                for inst in &mut func.blocks[bi].insts {
                    visit_op_uses_mut(&mut inst.op, |u| {
                        *u = resolve(*u, &vn);
                    });

                    if let IrOp::Copy(src) = inst.op {
                        vn.insert(inst.result, src);
                        continue;
                    }

                    if let IrOp::BoxInt(src) = inst.op {
                        if let Some(&existing) = local_box_int.get(&src) {
                            inst.op = IrOp::Copy(existing);
                            vn.insert(inst.result, existing);
                            eliminated += 1;
                        } else {
                            local_box_int.insert(src, inst.result);
                        }
                        continue;
                    }

                    if let Some(expr) = op_to_gvn_expr(&inst.op) {
                        if let Some(&existing) = pure_table.get(&expr) {
                            inst.op = IrOp::Copy(existing);
                            vn.insert(inst.result, existing);
                            eliminated += 1;
                        } else {
                            pure_table.insert(expr.clone(), inst.result);
                            added_pure.push(expr);
                        }
                        continue;
                    }

                    match &inst.op {
                        IrOp::CheckGlobalEpoch => {
                            if let Some(existing) = bstate.global_epoch {
                                inst.op = IrOp::Copy(existing);
                                vn.insert(inst.result, existing);
                                eliminated += 1;
                            } else {
                                bstate.global_epoch = Some(inst.result);
                            }
                        }
                        IrOp::CheckTypeEpoch => {
                            if let Some(existing) = bstate.type_epoch {
                                inst.op = IrOp::Copy(existing);
                                vn.insert(inst.result, existing);
                                eliminated += 1;
                            } else {
                                bstate.type_epoch = Some(inst.result);
                            }
                        }
                        IrOp::LoadGlobal(name) => {
                            if let Some(&existing) = bstate.globals.get(name) {
                                inst.op = IrOp::Copy(existing);
                                vn.insert(inst.result, existing);
                                eliminated += 1;
                            } else {
                                bstate.globals.insert(name.clone(), inst.result);
                            }
                        }
                        op => {
                            if is_global_or_epoch_barrier(op) {
                                bstate.globals.clear();
                                bstate.global_epoch = None;
                                bstate.type_epoch = None;
                                local_box_int.clear();
                            }
                        }
                    }
                }

                func.blocks[bi].terminator.rewrite_uses(|u| resolve(u, &vn));

                stack.push(GvnFrame::Exit { added_pure });
                for &child in dom.children[bi].iter().rev() {
                    let child_state = if dom.preds[child.index()].len() == 1
                        && dom.preds[child.index()][0] == bid
                    {
                        bstate.clone()
                    } else {
                        BarrierState::default()
                    };
                    stack.push(GvnFrame::Enter(child, child_state));
                }
            }
        }
    }

    eliminated
}
