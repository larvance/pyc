//! Phase 4: Static type inference, bounded monomorphic specialization, scalar unboxing,
//! redundant exception-check elimination, and classical SSA/CFG optimizations (`pyc-opt`).

pub mod array_fusion;
pub mod checked_i64;
pub mod config;
pub mod const_eval;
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

pub use config::{OptConfig, OptTier, StaticDiagnostic, StaticErrorMode};
pub use mem2reg::SsaOptStats;
pub use specialize::MAX_SPECIALIZATIONS_PER_FN;
pub use type_infer::{FnTypeInfo, LatticeType, infer_function, infer_module};

/// Runs the default Tier 1 optimization pipeline on `module`.
pub fn optimize_module(module: &mut IrModule) {
    let _ = optimize_module_with_config(module, None, None, &OptConfig::default());
}

/// Runs the default Tier 1 optimization pipeline with optional Phase 15 PGO instrumentation
/// (`instrument_path`) or PGO-guided speculative specialization (`profile`).
pub fn optimize_module_with_pgo(
    module: &mut IrModule,
    instrument_path: Option<&str>,
    profile: Option<&PgoProfile>,
) {
    let _ = optimize_module_with_config(module, instrument_path, profile, &OptConfig::default());
}

/// Runs the configurable optimization and compile-time static-error-analysis pipeline on `module`.
///
/// - `OptTier::None` (`--opt-tier=0` / `--no-opt`): skips all optimization passes (still runs
///   read-only static error checking when `config.static_errors != StaticErrorMode::Off`).
/// - `OptTier::Default` (`--opt-tier=1`): preserves the exact standard `pyc` optimization pipeline.
/// - `OptTier::Aggressive` (`--opt-tier=2`) and `OptTier::Max` (`--opt-tier=3`), or individual
///   `--f*` toggles, activate the composable heuristic passes and clean backend lowering.
pub fn optimize_module_with_config(
    module: &mut IrModule,
    instrument_path: Option<&str>,
    profile: Option<&PgoProfile>,
    config: &OptConfig,
) -> Vec<StaticDiagnostic> {
    if config.fast_i64 {
        module.fast_i64 = true;
    }
    module.clean_codegen = config.clean_codegen;

    if config.tier == OptTier::None && !config.any_heuristics_enabled() {
        return if config.static_errors != StaticErrorMode::Off {
            const_eval::analyze_static_errors(module)
        } else {
            Vec::new()
        };
    }

    if let Some(path) = instrument_path {
        pgo_opt::instrument_module(module, path);
    } else if let Some(prof) = profile {
        pgo_opt::attach_branch_weights(module, prof);
        pgo_opt::apply_pgo_call_devirt(module, prof);
    }
    if module.uses_tracing || module.trace_enabled {
        // Keep exact Python frames, dynamic CALL dispatch, and statement line events.
        passes::optimize_all_functions(module);
        return if config.static_errors != StaticErrorMode::Off {
            const_eval::analyze_static_errors(module)
        } else {
            Vec::new()
        };
    }
    let mut env = if config.global_opt
        || config.const_eval
        || config.container_sroa
        || config.fast_builtins
    {
        Some(global_privatize::analyze_module_env(module))
    } else {
        None
    };

    // Run `<module>` value-class SROA BEFORE global forwarding deletes `LoadGlobal(ClassName)`.
    let entry_sroa_ok =
        config.container_sroa && env.as_ref().is_some_and(|e| e.type_epoch_provably_zero);
    if entry_sroa_ok {
        sroa::sroa_module_with_entry(module, true);
        passes::optimize_all_functions(module);
    }

    if config.global_opt
        && let Some(ref e) = env
    {
        let mut pre_changed = global_privatize::forward_module_globals(module, e);
        pre_changed |= global_privatize::propagate_const_globals_into_fns(module, e);
        if pre_changed {
            passes::optimize_all_functions(module);
            unbox::eliminate_redundant_check_exc(module);
            passes::optimize_all_functions(module);
        }
    }

    if config.const_eval {
        for _ in 0..2 {
            if !const_eval::eval_module_constants(module, env.as_ref()) {
                break;
            }
            passes::optimize_all_functions(module);
            unbox::eliminate_redundant_check_exc(module);
            passes::optimize_all_functions(module);
        }
    }

    if config.aggressive_inline {
        inline::inline_module_with_budget(module, 160, 4);
    } else {
        inline::inline_module(module);
    }
    sroa::sroa_module(module);
    if instrument_path.is_none() && escape_opt::optimize_escapes_module(module) {
        passes::optimize_all_functions(module);
    }
    if config.container_sroa {
        let is_closed = env.as_ref().is_some_and(|e| e.is_closed_main);
        if escape_opt::sroa_containers_and_cells(module, is_closed) {
            passes::optimize_all_functions(module);
            unbox::eliminate_redundant_check_exc(module);
            passes::optimize_all_functions(module);
        }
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
    let epoch_zero = env.as_ref().is_some_and(|e| e.epoch_provably_zero);
    if instrument_path.is_none() {
        math_opt::lower_math_intrinsics(module);
        intrinsics_opt::lower_intrinsics_module_with_config(
            module,
            config.fast_builtins,
            epoch_zero,
        );
        global_privatize::privatize_module_globals(module);
    }
    if config.global_opt
        && let Some(ref e) = env
        && global_privatize::fold_proven_zero_epochs(module, e)
    {
        passes::optimize_all_functions(module);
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

    if config.global_opt
        && let Some(ref mut e) = env
    {
        let post_env = global_privatize::analyze_module_env(module);
        e.fn_may_mutate_globals = post_env.fn_may_mutate_globals;
        let mut post_changed = global_privatize::forward_module_globals(module, e);
        post_changed |= global_privatize::fold_proven_zero_epochs(module, e);
        if post_changed {
            passes::optimize_all_functions(module);
            unbox::eliminate_redundant_check_exc(module);
            passes::optimize_all_functions(module);
        }
    }

    if config.container_sroa {
        let is_closed = env.as_ref().is_some_and(|e| e.is_closed_main);
        if escape_opt::sroa_containers_and_cells(module, is_closed) {
            passes::optimize_all_functions(module);
            unbox::eliminate_redundant_check_exc(module);
            passes::optimize_all_functions(module);
        }
    }

    if config.const_eval {
        for _ in 0..3 {
            if !const_eval::eval_module_constants(module, env.as_ref()) {
                break;
            }
            passes::optimize_all_functions(module);
            unbox::eliminate_redundant_check_exc(module);
            passes::optimize_all_functions(module);
        }
    }

    if config.fast_builtins && instrument_path.is_none() {
        // Second pass lowers only newly exposed direct `FastPrint` / const coercions without
        // re-lowering cold fallback blocks of earlier intrinsics.
        if intrinsics_opt::lower_post_const_fast_builtins(module, epoch_zero) {
            passes::optimize_all_functions(module);
            unbox::eliminate_redundant_check_exc(module);
            passes::optimize_all_functions(module);
        }
    }

    if config.global_opt
        && let Some(ref e) = env
    {
        for _ in 0..3 {
            if !global_privatize::eliminate_dead_main_stores(module, e) {
                break;
            }
            passes::optimize_all_functions(module);
        }
        if config.const_eval && const_eval::eval_module_constants(module, Some(e)) {
            passes::optimize_all_functions(module);
            unbox::eliminate_redundant_check_exc(module);
            passes::optimize_all_functions(module);
        }
    }

    if config.container_sroa || config.clean_codegen {
        for _ in 0..2 {
            if !escape_opt::collapse_identical_return_branches(module) {
                break;
            }
            passes::optimize_all_functions(module);
        }
    }

    if config.static_errors != StaticErrorMode::Off {
        const_eval::analyze_static_errors(module)
    } else {
        Vec::new()
    }
}
