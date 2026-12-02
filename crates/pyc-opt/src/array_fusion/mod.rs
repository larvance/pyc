//! Phase 16 & 30 Zero-Copy Buffer Expression, Reduction, and Comprehension Fusion.

mod comp;
mod reduce;
mod tree;
mod where_comp;

use pyc_ir::{IrModule, IrOp};
use rustc_hash::FxHashSet;

use self::comp::fuse_list_comprehensions;
use self::reduce::fuse_reductions;
use self::tree::fuse_operator_trees;
use self::where_comp::fuse_where_comprehensions;

pub(super) const FUSED_OP_AFFINE: u8 = 0;
pub(super) const FUSED_OP_AXPBY: u8 = 1;
pub(super) const FUSED_OP_AXPBYPCZ: u8 = 2;
pub(super) const FUSED_OP_MUL_ADD: u8 = 3;
pub(super) const FUSED_OP_MUL_SUB: u8 = 4;

pub(super) const FUSED_RED_SUM: u8 = 0;
pub(super) const FUSED_RED_DOT: u8 = 1;
pub(super) const FUSED_RED_MIN: u8 = 2;
pub(super) const FUSED_RED_MAX: u8 = 3;
pub(super) const FUSED_RED_NORM2: u8 = 4;
pub(super) const FUSED_RED_EXT_MUL: u8 = 0x10;

pub(super) const FUSED_CMP_GT: u8 = 0;
pub(super) const FUSED_CMP_LT: u8 = 1;
pub(super) const FUSED_CMP_GTE: u8 = 2;
pub(super) const FUSED_CMP_LTE: u8 = 3;
pub(super) const FUSED_CMP_EQ: u8 = 4;
pub(super) const FUSED_CMP_NEQ: u8 = 5;
pub(super) const FUSED_WHERE_BUF_RHS: u8 = 0x10;
pub(super) const FUSED_WHERE_MASK_ONLY: u8 = 0x20;

pub(super) const SAFE_COMP_LEN: i64 = 100_000_000;

/// Runs Phase 16 & Phase 30 zero-copy multi-dtype buffer expression, reduction, and comprehension
/// fusion across all functions in `module`.
pub fn fuse_arrays_module(module: &mut IrModule) -> bool {
    let mut defined_globals: FxHashSet<String> = FxHashSet::default();
    for f in &module.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrOp::StoreGlobal(ref name, _) = inst.op {
                    defined_globals.insert(name.clone());
                }
            }
        }
    }
    let infos = crate::type_infer::infer_module(module);
    let mut changed = false;
    for (idx, func) in module.functions.iter_mut().enumerate() {
        if fuse_reductions(func, &infos[idx], &defined_globals) {
            changed = true;
        }
        if fuse_operator_trees(func, &infos[idx]) {
            changed = true;
        }
        if func.id != module.entry && fuse_where_comprehensions(func) {
            changed = true;
        }
        if func.id != module.entry && fuse_list_comprehensions(func) {
            changed = true;
        }
    }
    changed
}

// =========================================================================
// 1. Chained `Py_buffer` Operator DAG Fusion (`a * 2.0 + b`, `(a * 2 + b) * 0.5 - c`, `a * b + c`)
// =========================================================================
