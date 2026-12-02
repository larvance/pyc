//! Phase 29: Epoch-guarded builtin/math intrinsic lowering, `CallMethod` fusion, and 4-way PIC devirtualization.

mod fast_builtins;
mod guarded;
mod methods;
mod pic;
mod rewrite;

use std::sync::atomic::AtomicU32;

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{IrFunction, IrModule, IrOp, ValueId};

use self::guarded::lower_guarded_intrinsics;
use self::methods::lower_method_calls;
use self::pic::devirt_polymorphic_methods_module;

pub(super) static NEXT_EXPLICIT_PIC_SLOT: AtomicU32 = AtomicU32::new(0x4000_0001);

/// Clean global bindings verified across the entire module.
pub(super) struct CleanGlobals {
    pub(super) has_clean_math: bool,
    /// `from math import <name>` clean module-level aliases (`local_global_name -> math_attr_name`).
    pub(super) math_imports: FxHashMap<String, String>,
    /// Unshadowed builtins never stored or deleted anywhere in the module.
    pub(super) clean_builtins: FxHashSet<String>,
    /// Enables Tier 2+ fast built-in intrinsics (`FastPrint`, N-arg `min`/`max`, const coercions).
    pub(super) fast_builtins: bool,
    /// True when `GLOBAL_FN_EPOCH` is proven `0`, allowing zero-fallback direct intrinsic emission.
    pub(super) epoch_provably_zero: bool,
}

/// Runs Tier 1 method-call fusion, guarded math/builtin intrinsic lowering, and 4-way
/// compiled PIC polymorphic method devirtualization/inlining across `module`.
pub fn lower_intrinsics_module(module: &mut IrModule) -> bool {
    lower_intrinsics_module_with_config(module, false, false)
}

/// Runs Phase 29 + optional Tier 2+ fast built-in intrinsic lowering across `module`.
pub fn lower_intrinsics_module_with_config(
    module: &mut IrModule,
    fast_builtins: bool,
    epoch_provably_zero: bool,
) -> bool {
    let clean = scan_clean_globals(module, fast_builtins, epoch_provably_zero);
    let mut changed = false;

    if fast_builtins
        && epoch_provably_zero
        && fast_builtins::fold_const_builtin_coercions(module, &clean)
    {
        changed = true;
    }

    for func in &mut module.functions {
        if !is_eligible_func(func) {
            continue;
        }
        if lower_guarded_intrinsics(func, &clean) {
            changed = true;
        }
        if lower_method_calls(func) {
            changed = true;
        }
    }

    if devirt_polymorphic_methods_module(module) {
        changed = true;
    }

    changed
}

/// Post-constant-folding pass: lowers only direct zero-fallback `FastPrint` and constant scalar
/// coercions (`int`/`float`/`str`/`bool`), never re-lowering existing intrinsic fallback blocks.
pub fn lower_post_const_fast_builtins(module: &mut IrModule, epoch_provably_zero: bool) -> bool {
    if !epoch_provably_zero {
        return false;
    }
    let clean = scan_clean_globals(module, true, true);
    let mut changed = fast_builtins::fold_const_builtin_coercions(module, &clean);
    for func in &mut module.functions {
        if is_eligible_func(func) && guarded::lower_direct_fast_prints(func, &clean) {
            changed = true;
        }
    }
    changed
}

pub(super) fn is_eligible_func(f: &IrFunction) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    if f.param_names.first().map(String::as_str) == Some("__class_dict__") {
        return false;
    }
    // Skip split generator resume state machines (their slots/yields have custom control flow).
    for bb in &f.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::GenGetState(_) | IrOp::GenSetState(_, _)) {
                return false;
            }
        }
    }
    true
}

fn scan_clean_globals(
    module: &IrModule,
    fast_builtins: bool,
    epoch_provably_zero: bool,
) -> CleanGlobals {
    let entry = &module.functions[module.entry.index()];
    let mut imported_math_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut math_from_vals: FxHashMap<ValueId, String> = FxHashMap::default();
    for bb in &entry.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::ImportModule(name) if name == "math" => {
                    imported_math_vals.insert(inst.result);
                }
                IrOp::Copy(src) if imported_math_vals.contains(src) => {
                    imported_math_vals.insert(inst.result);
                }
                IrOp::ImportFromAttr(m, attr) if imported_math_vals.contains(m) => {
                    math_from_vals.insert(inst.result, attr.clone());
                }
                IrOp::Copy(src) if math_from_vals.contains_key(src) => {
                    if let Some(a) = math_from_vals.get(src).cloned() {
                        math_from_vals.insert(inst.result, a);
                    }
                }
                _ => {}
            }
        }
    }

    let mut global_writes: FxHashMap<String, u32> = FxHashMap::default();
    let mut global_dels: FxHashSet<String> = FxHashSet::default();
    let mut math_clean_stores = 0usize;
    let mut math_dirty = false;
    let mut from_candidates: FxHashMap<String, String> = FxHashMap::default();
    let mut from_dirty: FxHashSet<String> = FxHashSet::default();

    for func in &module.functions {
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::StoreGlobal(name, val) => {
                        *global_writes.entry(name.clone()).or_insert(0) += 1;
                        if name == "math" {
                            if func.id == module.entry && imported_math_vals.contains(val) {
                                math_clean_stores += 1;
                            } else {
                                math_dirty = true;
                            }
                        } else if func.id == module.entry
                            && let Some(attr) = math_from_vals.get(val)
                        {
                            from_candidates.insert(name.clone(), attr.clone());
                        } else {
                            from_dirty.insert(name.clone());
                        }
                    }
                    IrOp::DelGlobal(name) => {
                        global_dels.insert(name.clone());
                        if name == "math" {
                            math_dirty = true;
                        }
                        from_dirty.insert(name.clone());
                    }
                    _ => {}
                }
            }
        }
    }

    let mut math_imports = FxHashMap::default();
    for (gname, attr) in from_candidates {
        if !from_dirty.contains(&gname)
            && !global_dels.contains(&gname)
            && global_writes.get(&gname).copied().unwrap_or(0) == 1
        {
            math_imports.insert(gname, attr);
        }
    }

    let builtin_names = [
        "abs",
        "min",
        "max",
        "len",
        "ord",
        "chr",
        "isinstance",
        "int",
        "float",
        "bool",
        "str",
        "list",
        "dict",
        "tuple",
        "bytes",
        "print",
    ];
    let mut clean_builtins = FxHashSet::default();
    for &b in &builtin_names {
        if b == "print" && !fast_builtins {
            continue;
        }
        if !global_writes.contains_key(b) && !global_dels.contains(b) {
            clean_builtins.insert(b.to_owned());
        }
    }

    CleanGlobals {
        has_clean_math: !math_dirty && math_clean_stores == 1,
        math_imports,
        clean_builtins,
        fast_builtins,
        epoch_provably_zero,
    }
}

// =========================================================================
// 1. Guarded `math.*` and Builtin Intrinsics
// =========================================================================
