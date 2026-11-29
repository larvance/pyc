//! Phase 17 native-call argument unboxing (`IrOp::CallNative`).
//!
//! `__pyc_native__` call sites are lowered with boxed (`Dyn`) arguments. Once Phase 4 specialization
//! and unboxing have proven a value is a scalar, the argument is still wrapped in `BoxInt` /
//! `BoxFloat` / `BoxBool`. This pass feeds the unboxed scalar straight into the native call so the
//! hot path performs ZERO boxing and no checked conversion helper call.

use rustc_hash::FxHashMap;

use pyc_ir::{IrFunction, IrModule, IrOp, ValueId};

/// Rewrites boxed scalar arguments of every `CallNative` to their unboxed source values.
/// Returns `true` when at least one argument changed.
pub fn strip_native_boxes_module(module: &mut IrModule) -> bool {
    let mut changed = false;
    for func in &mut module.functions {
        if strip_native_boxes(func) {
            changed = true;
        }
    }
    changed
}

fn strip_native_boxes(func: &mut IrFunction) -> bool {
    let mut unboxed_of: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut has_native = false;
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::BoxInt(x) | IrOp::BoxFloat(x) | IrOp::BoxBool(x) => {
                    unboxed_of.insert(inst.result, x);
                }
                IrOp::CallNative { .. } => has_native = true,
                _ => {}
            }
        }
    }
    if !has_native || unboxed_of.is_empty() {
        return false;
    }
    let mut changed = false;
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if let IrOp::CallNative { args, .. } = &mut inst.op {
                for a in args.iter_mut() {
                    if let Some(&inner) = unboxed_of.get(a) {
                        *a = inner;
                        changed = true;
                    }
                }
            }
        }
    }
    changed
}
