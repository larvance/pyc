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

/// Runs guarded value-class devirtualization, method inlining, and SROA across `module`.
pub fn sroa_module(module: &mut IrModule) {
    let classes = discover_value_classes(module);
    if classes.is_empty() {
        return;
    }
    let entry_id = module.entry;
    let fns_snapshot = module.functions.clone();
    for func in &mut module.functions {
        if func.is_specialized || func.id == entry_id {
            continue;
        }
        try_sroa_function(func, &classes, &fns_snapshot);
    }
}
