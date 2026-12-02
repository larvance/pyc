//! Phase 4: Static type inference, bounded monomorphic specialization, scalar unboxing,
//! redundant exception-check elimination, and classical SSA/CFG optimizations (`pyc-opt`).

pub mod array_fusion;
pub mod checked_i64;
pub mod escape_opt;
pub mod global_privatize;
pub mod inline;
pub mod intrinsics_opt;
pub mod loop_opt;
pub mod math_opt;
pub mod mem2reg;
pub mod native_opt;
pub mod passes;
pub mod pgo_opt;
pub mod scev;
pub mod specialize;
pub mod sroa;
pub mod static_guard;
pub mod type_infer;
pub mod unbox;

use pyc_ir::IrModule;
use pyc_pgo::PgoProfile;

pub use mem2reg::SsaOptStats;
pub use specialize::MAX_SPECIALIZATIONS_PER_FN;
pub use type_infer::{FnTypeInfo, LatticeType, infer_function, infer_module};

/// Runs the full Phase 4 + Phase 13 + Phase 14 + Phase 26 + Phase 27 + Phase 29 optimization pipeline on `module`.
pub fn optimize_module(module: &mut IrModule) {
    optimize_module_with_pgo(module, None, None);
}

/// Runs the full optimization pipeline with optional Phase 15 PGO instrumentation (`instrument_path`)
/// or PGO-guided speculative specialization (`profile`), Phase 16 zero-copy buffer fusion,
/// Phase 26 pruned SSA construction (`mem2reg`), SCCP, and Dominator-Tree GVN, Phase 27
/// static interval overflow proofs + chained checked-`i64` fast paths, and Phase 29
/// escape elimination + builtin/math intrinsics + zero-`BoundMethod` `CallMethod` fusion.
pub fn optimize_module_with_pgo(
    module: &mut IrModule,
    instrument_path: Option<&str>,
    profile: Option<&PgoProfile>,
) {
    if let Some(path) = instrument_path {
        pgo_opt::instrument_module(module, path);
    } else if let Some(prof) = profile {
        pgo_opt::attach_branch_weights(module, prof);
        pgo_opt::apply_pgo_call_devirt(module, prof);
    }
    if module.uses_tracing || module.trace_enabled {
        // Keep exact Python frames, dynamic CALL dispatch, and statement line events.
        passes::optimize_all_functions(module);
        return;
    }
    inline::inline_module(module);
    sroa::sroa_module(module);
    if instrument_path.is_none() && escape_opt::optimize_escapes_module(module) {
        passes::optimize_all_functions(module);
    }
    if instrument_path.is_none() {
        static_guard::apply_static_param_guards(module);
    }
    specialize::specialize_module(module);
    if instrument_path.is_none()
        && let Some(prof) = profile
    {
        pgo_opt::apply_pgo_param_guards(module, prof);
    }
    if instrument_path.is_none() {
        math_opt::lower_math_intrinsics(module);
        intrinsics_opt::lower_intrinsics_module(module);
        global_privatize::privatize_module_globals(module);
    }
    unbox::unbox_module(module);
    passes::optimize_all_functions(module);
    unbox::eliminate_redundant_check_exc(module);
    passes::optimize_all_functions(module);
    if native_opt::strip_native_boxes_module(module) {
        passes::optimize_all_functions(module);
    }
    let fused = if instrument_path.is_none() {
        array_fusion::fuse_arrays_module(module)
    } else {
        false
    };
    if loop_opt::optimize_loops_module(module) || fused {
        unbox::unbox_module(module);
        passes::optimize_all_functions(module);
        unbox::eliminate_redundant_check_exc(module);
        passes::optimize_all_functions(module);
    }
    // Phase 27: Static interval overflow-free proof & chained checked-i64 fast paths.
    if checked_i64::optimize_checked_i64_module(module) {
        passes::optimize_all_functions(module);
        unbox::eliminate_redundant_check_exc(module);
        passes::optimize_all_functions(module);
    }
    // Phase 26: True pruned SSA construction (`mem2reg`), SCCP, and Dominator-Tree GVN.
    mem2reg::optimize_ssa_module(module);
    if checked_i64::prove_bounded_module(module) {
        passes::optimize_all_functions(module);
        unbox::eliminate_redundant_check_exc(module);
    }
    passes::optimize_all_functions(module);
}
