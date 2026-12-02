//! Phase 13 Intra-Procedural Escape Analysis & Scalar Replacement of Aggregates (SROA).

mod discover;
mod inline;
mod replace;

use pyc_ir::{FuncId, IrModule};
use rustc_hash::FxHashMap;

use self::discover::discover_value_classes;
use self::inline::try_sroa_function;

/// Discovered pure Python value class eligible for guarded devirtualization and SROA.
#[derive(Clone, Debug)]
pub(super) struct ValueClass {
    pub(super) fields: Vec<String>,
    pub(super) methods: FxHashMap<String, FuncId>,
    /// Return `ValueClass` name for methods that unconditionally return a freshly constructed `ValueClass`.
    pub(super) method_ret_cls: FxHashMap<String, String>,
}

/// Runs guarded value-class devirtualization, method inlining, and SROA across `module`
/// (Tier 1 default: skips `<module>` entry function).
pub fn sroa_module(module: &mut IrModule) {
    sroa_module_with_entry(module, false);
}

/// Runs guarded value-class devirtualization, method inlining, and SROA across `module`.
/// When `include_entry_in_place` is true (only valid when `type_epoch_provably_zero`), also
/// applies in-place value-class SROA to `<module>` (`module.entry`).
pub fn sroa_module_with_entry(module: &mut IrModule, include_entry_in_place: bool) {
    let classes = discover_value_classes(module);
    if classes.is_empty() {
        return;
    }
    let entry_id = module.entry;
    let fns_snapshot = module.functions.clone();
    for func in &mut module.functions {
        if func.is_specialized {
            continue;
        }
        if func.id == entry_id {
            if include_entry_in_place {
                try_sroa_function(func, &classes, &fns_snapshot, true);
            }
            continue;
        }
        try_sroa_function(func, &classes, &fns_snapshot, false);
    }
}
