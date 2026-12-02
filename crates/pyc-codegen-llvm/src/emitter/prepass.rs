//! Pre-emission analyses for per-function LLVM IR emission:
//! - Immediate literal & compile-time NaN-boxed constant pre-seeding (`preseed_immediates`).
//! - CFG-wide same-line `tb_sync` must-dataflow for Tier 1 lazy traceback syncing (`compute_tb_synced_in`).

use pyc_ir::{BlockId, IrFunction, IrOp, IrType, ValueId};
use pyc_rt::val::PyVal;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::helpers::{format_f64_hex, op_can_observe_line};

pub(super) struct PreseededVals {
    pub(super) imm_vals: FxHashMap<ValueId, String>,
    pub(super) non_obj_vals: FxHashSet<ValueId>,
}

/// Returns `true` for side-effecting IR ops whose SSA result is always `PyVal::NONE` and does not
/// need a materialised `add i64 0, NONE` instruction in LLVM IR.
fn is_void_none_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::SetLine(_)
            | IrOp::StoreLocal(_, _)
            | IrOp::StoreGlobal(_, _)
            | IrOp::DelGlobal(_)
            | IrOp::ImportStar(_)
            | IrOp::StoreCell(_, _)
            | IrOp::ListAppend(_, _)
            | IrOp::ListExtend(_, _)
            | IrOp::SetAdd(_, _)
            | IrOp::SetUpdate(_, _)
            | IrOp::DictSet(_, _, _)
            | IrOp::DictUpdate(_, _)
            | IrOp::SetItem(_, _, _)
            | IrOp::DelItem(_, _)
            | IrOp::SetAttr(_, _, _)
            | IrOp::DelAttr(_, _)
            | IrOp::ClearExc
            | IrOp::Raise(_)
            | IrOp::RaiseFrom(_, _)
            | IrOp::RaiseStatic { .. }
            | IrOp::FastPrint(_)
            | IrOp::PushHandledExc(_)
            | IrOp::PopHandledExc
            | IrOp::FrameSetLocal(_, _)
            | IrOp::AssertFail(_)
            | IrOp::GenSetState(_, _)
            | IrOp::GenStoreSlot(_, _, _)
            | IrOp::GenSuspend { .. }
            | IrOp::SumAddI64(_, _)
            | IrOp::SumAddDyn(_, _)
            | IrOp::BufStoreBool(_, _, _)
            | IrOp::BufStoreI64(_, _, _)
            | IrOp::BufStoreF64(_, _, _)
            | IrOp::BufStoreU8(_, _, _)
            | IrOp::BufStoreI32(_, _, _)
            | IrOp::BufStoreF32(_, _, _)
            | IrOp::PgoInit(_)
            | IrOp::PgoRecordParam { .. }
            | IrOp::PgoRecordBranch { .. }
            | IrOp::PgoRecordCall { .. }
    )
}

/// Pre-seeds literal immediates, direct parameter aliases, `Copy` aliases, compile-time folded
/// NaN-boxed constants (`BoxInt`/`BoxBool`/`BoxFloat`), and void-effect `None` results in RPO
/// order so every downstream consumer (including back-edge `phi` operands) substitutes constants
/// directly without emitting redundant `add i64 0, K` instructions or constant boxing diamonds.
pub(super) fn preseed_immediates(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    val_tys: &FxHashMap<ValueId, IrType>,
) -> PreseededVals {
    let mut imm_vals: FxHashMap<ValueId, String> = FxHashMap::default();
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut const_bools: FxHashMap<ValueId, bool> = FxHashMap::default();
    let mut const_floats: FxHashMap<ValueId, f64> = FxHashMap::default();
    let mut non_obj_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut defined_regs: FxHashSet<ValueId> = FxHashSet::default();
    let none_str = (PyVal::NONE.to_bits() as i64).to_string();

    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        for &(pv, _) in &bb.params {
            defined_regs.insert(pv);
        }
        for inst in &bb.insts {
            let res = inst.result;
            match &inst.op {
                IrOp::ConstInt(k) => {
                    imm_vals.insert(res, k.to_string());
                    const_ints.insert(res, *k);
                }
                IrOp::ConstFloat(f) => {
                    imm_vals.insert(res, format_f64_hex(*f));
                    const_floats.insert(res, *f);
                }
                IrOp::ConstBool(b) => {
                    imm_vals.insert(res, i8::from(*b).to_string());
                    const_bools.insert(res, *b);
                }
                IrOp::ConstNone => {
                    imm_vals.insert(res, none_str.clone());
                    non_obj_vals.insert(res);
                }
                IrOp::Param(idx) => {
                    if ir_fn.param_types.get(*idx as usize) == Some(&inst.ty) {
                        imm_vals.insert(res, format!("%arg_{idx}"));
                    } else {
                        defined_regs.insert(res);
                    }
                }
                IrOp::Copy(src) => {
                    if val_tys.get(src) == Some(&inst.ty) {
                        if let Some(imm) = imm_vals.get(src).cloned() {
                            imm_vals.insert(res, imm);
                        } else if defined_regs.contains(src) {
                            imm_vals.insert(res, format!("%v{}", src.0));
                        } else {
                            defined_regs.insert(res);
                        }
                        if let Some(&k) = const_ints.get(src) {
                            const_ints.insert(res, k);
                        }
                        if let Some(&b) = const_bools.get(src) {
                            const_bools.insert(res, b);
                        }
                        if let Some(&f) = const_floats.get(src) {
                            const_floats.insert(res, f);
                        }
                        if non_obj_vals.contains(src) {
                            non_obj_vals.insert(res);
                        }
                    } else {
                        defined_regs.insert(res);
                    }
                }
                IrOp::BoxInt(a) => {
                    if let Some(&k) = const_ints.get(a)
                        && let Some(pv) = PyVal::try_from_inline_int(k)
                    {
                        imm_vals.insert(res, (pv.to_bits() as i64).to_string());
                        non_obj_vals.insert(res);
                    } else {
                        defined_regs.insert(res);
                    }
                }
                IrOp::BoxBool(a) => {
                    if let Some(&b) = const_bools.get(a) {
                        imm_vals.insert(res, (PyVal::from_bool(b).to_bits() as i64).to_string());
                        non_obj_vals.insert(res);
                    } else {
                        defined_regs.insert(res);
                        non_obj_vals.insert(res);
                    }
                }
                IrOp::BoxFloat(a) => {
                    if let Some(&f) = const_floats.get(a) {
                        imm_vals.insert(res, (PyVal::from_float(f).to_bits() as i64).to_string());
                        non_obj_vals.insert(res);
                    } else {
                        defined_regs.insert(res);
                        non_obj_vals.insert(res);
                    }
                }
                op if is_void_none_op(op) => {
                    imm_vals.insert(res, none_str.clone());
                    non_obj_vals.insert(res);
                }
                _ => {
                    defined_regs.insert(res);
                }
            }
        }
    }

    PreseededVals {
        imm_vals,
        non_obj_vals,
    }
}

/// Forward must-dataflow analysis computing whether `%tb_cur_line == %tb_synced_line` is
/// guaranteed on entry to each reachable block. Because `check_exc` splits every statement into
/// multiple basic blocks on the same source line, propagating the must-synced state across block
/// boundaries eliminates duplicate same-line `tb_sync` diamonds with zero semantic change.
pub(super) fn compute_tb_synced_in(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    live_setlines: &FxHashSet<ValueId>,
    nonzero_floats: &FxHashSet<ValueId>,
) -> FxHashMap<BlockId, bool> {
    let mut preds: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
    let rpo_set: FxHashSet<BlockId> = rpo.iter().copied().collect();
    for &bid in rpo {
        ir_fn.blocks[bid.index()].terminator.for_each_succ(|succ| {
            if rpo_set.contains(&succ) {
                preds.entry(succ).or_default().push(bid);
            }
        });
    }

    // Standard optimistic must-analysis initialization: `bb_0` starts unsynced (`false`),
    // all other reachable blocks start optimistic (`true`) and converge monotonically downward.
    let mut synced_in: FxHashMap<BlockId, bool> = FxHashMap::default();
    let mut synced_out: FxHashMap<BlockId, bool> = FxHashMap::default();
    for &bid in rpo {
        synced_in.insert(bid, bid != BlockId(0));
        synced_out.insert(bid, true);
    }

    loop {
        let mut changed = false;
        for &bid in rpo {
            let in_val = if bid == BlockId(0) {
                false
            } else if let Some(ps) = preds.get(&bid) {
                !ps.is_empty()
                    && ps
                        .iter()
                        .all(|p| synced_out.get(p).copied().unwrap_or(false))
            } else {
                false
            };
            if synced_in.get(&bid).copied() != Some(in_val) {
                synced_in.insert(bid, in_val);
                changed = true;
            }
            let mut cur = in_val;
            for inst in &ir_fn.blocks[bid.index()].insts {
                if matches!(inst.op, IrOp::SetLine(_)) {
                    if live_setlines.contains(&inst.result) {
                        cur = false;
                    }
                } else if !cur && op_can_observe_line(&inst.op, nonzero_floats) {
                    cur = true;
                }
            }
            if synced_out.get(&bid).copied() != Some(cur) {
                synced_out.insert(bid, cur);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    synced_in
}
