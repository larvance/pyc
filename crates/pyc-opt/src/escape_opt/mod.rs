//! Phase 29 Escape Elimination: non-escaping tuple/list scalar replacement, closure inlining,
//! generator fusion, and fast list-iterator loop specialization.

mod closure_inline;
mod container_sroa;
mod gen_fuse;
mod gen_parse;
mod gen_sum;
mod list_iter;
mod list_sroa;

use pyc_ir::{IrFunction, IrModule, IrOp};

use self::closure_inline::inline_closures_module;
pub use self::container_sroa::{collapse_identical_return_branches, sroa_containers_and_cells};
use self::gen_sum::fuse_generators_module;
use self::list_iter::optimize_list_iter_loops;
use self::list_sroa::eliminate_tuples_and_lists;

pub(super) const MAX_SROA_ELEMS: usize = 8;
pub(super) const MAX_CLOSURE_INLINE_INSTS: usize = 80;
pub(super) const MAX_CLOSURE_INLINE_BLOCKS: usize = 24;
pub(super) const MAX_GEN_FUSE_INSTS: usize = 160;
pub(super) const MAX_GEN_FUSE_BLOCKS: usize = 40;

/// Runs all Phase 29 escape-elimination passes across `module`.
pub fn optimize_escapes_module(module: &mut IrModule) -> bool {
    let mut changed = false;

    // 1. Non-escaping generator & `sum(gen)` fusion (runs first so fused bodies expose their
    //    tuples/lists/closures to scalar replacement below!).
    if fuse_generators_module(module) {
        changed = true;
    }

    // 2. Non-escaping local closures (`def helper(...):` called locally without escaping).
    if inline_closures_module(module) {
        changed = true;
    }

    // 3. Non-escaping tuples and small fixed-size lists.
    for func in &mut module.functions {
        if is_escape_eligible_func(func) && eliminate_tuples_and_lists(func) {
            changed = true;
        }
    }

    // 4. Zero-`ListIter` fast path for `for x in list:` loops (guarded by exact built-in `list` tag).
    for func in &mut module.functions {
        if is_escape_eligible_func(func)
            && func.blocks.len() <= 80
            && optimize_list_iter_loops(func)
        {
            changed = true;
        }
    }

    changed
}

pub(super) fn is_escape_eligible_func(f: &IrFunction) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    if f.param_names.first().map(String::as_str) == Some("__class_dict__") {
        return false;
    }
    if f.blocks.iter().any(|bb| !bb.params.is_empty()) {
        return false;
    }
    // Skip split generator resume state machines.
    for bb in &f.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::GenGetState(_) | IrOp::GenSetState(_, _)) {
                return false;
            }
        }
    }
    true
}

// =========================================================================
// 1. Non-Escaping Tuple & Small Fixed-List Scalar Replacement
// =========================================================================
