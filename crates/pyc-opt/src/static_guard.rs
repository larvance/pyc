//! Declaration-driven entry guards for functions that coerce their own parameters.
//!
//! A function that starts with `p = float(p)` / `p = int(p)` / `p = bool(p)` (the shape produced for
//! Cython-style typed parameters, and written by hand in numeric Python) declares the scalar type
//! it computes in. This pass turns that declaration into the same guarded scalar clone that the
//! PGO pass builds from a profile: the original function gets `IsInt`/`IsFloat`/`IsBool` entry
//! guards that dispatch to a clone with unboxed parameters, and any guard failure falls through to
//! the untouched generic body, so semantics never change.

use rustc_hash::FxHashMap;

use pyc_ir::{IrFunction, IrModule, IrOp, IrType, LocalId, ValueId};

use crate::pgo_opt::{install_param_guard, param_guard_eligible};
use crate::type_infer::{Coercion, coercion_callees};

/// Installs declaration-driven parameter guards on every eligible function of `module`.
pub fn apply_static_param_guards(module: &mut IrModule) {
    let orig_count = module.functions.len();
    let entry_id = module.entry;
    for idx in 0..orig_count {
        let f = &module.functions[idx];
        if !f.builtin_coercions || !param_guard_eligible(f, entry_id) {
            continue;
        }
        let prefix = format!("{}$pgo_", f.name);
        if module.functions.iter().any(|g| g.name.starts_with(&prefix)) {
            continue;
        }
        let sig = declared_param_types(f);
        if sig.iter().all(|t| *t == IrType::Dyn) {
            continue;
        }
        install_param_guard(module, idx, &sig, "decl");
    }
}

/// Returns the declared scalar type of every parameter (`Dyn` when undeclared).
pub fn declared_param_types(f: &IrFunction) -> Vec<IrType> {
    let mut sig = f.param_types.clone();
    let coercions = coercion_callees(f);
    if coercions.is_empty() {
        return sig;
    }
    let mut defs: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, &inst.op);
        }
    }
    // Parameter index -> local slot holding it (`StoreLocal(loc, Param(i))`).
    let mut param_local: FxHashMap<u32, LocalId> = FxHashMap::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, v) = &inst.op
                && let Some(IrOp::Param(pi)) = defs.get(v).copied()
            {
                param_local.insert(*pi, *loc);
            }
        }
    }
    for bb in &f.blocks {
        for inst in &bb.insts {
            let IrOp::StoreLocal(loc, w) = &inst.op else {
                continue;
            };
            let Some(IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            }) = defs.get(w).copied()
            else {
                continue;
            };
            if !kw_names.is_empty() || args.len() != 1 {
                continue;
            }
            let Some(c) = coercions.get(callee).copied() else {
                continue;
            };
            let Some(IrOp::LoadLocal(src)) = defs.get(&args[0]).copied() else {
                continue;
            };
            if src != loc {
                continue;
            }
            let Some((&pi, _)) = param_local.iter().find(|(_, l)| *l == loc) else {
                continue;
            };
            let ty = match c {
                Coercion::Float => IrType::Float64,
                Coercion::Int => IrType::Int64,
                Coercion::Bool => IrType::Bool,
            };
            if let Some(slot) = sig.get_mut(pi as usize)
                && *slot == IrType::Dyn
            {
                *slot = ty;
            }
        }
    }
    sig
}
