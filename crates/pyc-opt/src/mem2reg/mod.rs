//! Phase 26 — True Pruned SSA Construction (`mem2reg`), Cranelift/MLIR-Style Block Parameters,
//! Sparse Conditional Constant Propagation (SCCP), and Dominator-Tree Global Value Numbering (GVN).

mod dom;
mod gvn;
mod sccp;
mod ssa;

use pyc_ir::{IrFunction, IrModule, IrOp};

use crate::passes;

pub use self::dom::DomTree;
use self::gvn::gvn_function;
use self::sccp::sccp_function;
use self::ssa::mem2reg_function;

/// Statistics returned by [`optimize_ssa_module`] for diagnostics and Phase 26 verification.
#[derive(Copy, Clone, Default, Debug)]
pub struct SsaOptStats {
    pub local_ops_before: usize,
    pub local_ops_after: usize,
    pub block_params_inserted: usize,
    pub sccp_folded: usize,
    pub gvn_eliminated: usize,
}

/// Runs pruned SSA construction (`mem2reg`), SCCP, and Dominator-Tree GVN across all functions
/// in `module`, returning aggregate optimization statistics.
pub fn optimize_ssa_module(module: &mut IrModule) -> SsaOptStats {
    let mut stats = SsaOptStats::default();
    for func in &mut module.functions {
        let s = optimize_ssa_function(func);
        stats.local_ops_before += s.local_ops_before;
        stats.local_ops_after += s.local_ops_after;
        stats.block_params_inserted += s.block_params_inserted;
        stats.sccp_folded += s.sccp_folded;
        stats.gvn_eliminated += s.gvn_eliminated;
    }
    stats
}

/// Counts all `LoadLocal` and `StoreLocal` instructions currently in `func`.
pub fn count_local_ops(func: &IrFunction) -> usize {
    func.blocks
        .iter()
        .map(|bb| {
            bb.insts
                .iter()
                .filter(|i| matches!(i.op, IrOp::LoadLocal(_) | IrOp::StoreLocal(_, _)))
                .count()
        })
        .sum()
}

/// Runs `mem2reg` + SCCP + GVN + SSA cleanup on a single [`IrFunction`].
pub fn optimize_ssa_function(func: &mut IrFunction) -> SsaOptStats {
    let mut stats = SsaOptStats {
        local_ops_before: count_local_ops(func),
        ..SsaOptStats::default()
    };
    if func.blocks.is_empty() {
        return stats;
    }

    // Ensure no unreachable dead blocks remain before dominator/SSA construction.
    passes::optimize_function(func);

    // 1. Pruned SSA construction (`mem2reg`).
    stats.block_params_inserted = mem2reg_function(func);
    passes::optimize_function(func);

    // 2. Sparse Conditional Constant Propagation (SCCP) + CFG pruning.
    let sccp_hits = sccp_function(func);
    stats.sccp_folded = sccp_hits;
    if sccp_hits > 0 {
        passes::optimize_function(func);
    }

    // 3. Dominator-Tree Global Value Numbering (GVN) + final copy/DCE/block-param cleanup.
    let gvn_hits = gvn_function(func);
    stats.gvn_eliminated = gvn_hits;
    if gvn_hits > 0 {
        passes::optimize_function(func);
    }

    stats.local_ops_after = count_local_ops(func);
    stats
}

// =========================================================================
// 1. Cooper-Harvey-Kennedy Dominator Tree & Dominance Frontiers
// =========================================================================
