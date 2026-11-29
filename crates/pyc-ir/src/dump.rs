//! Human-readable MLIR/LLVM-style pretty printer for [`IrModule`].

use std::fmt::Write;

use crate::ir::{IrFunction, IrModule, Terminator};

/// Formats an [`IrModule`] as clean textual SSA IR.
pub fn dump_module(module: &IrModule) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "; pyc SSA IR module '{}'", module.name);
    for func in &module.functions {
        dump_function(func, &mut out);
        out.push('\n');
    }
    out
}

fn dump_function(func: &IrFunction, out: &mut String) {
    let tag = if func.is_specialized {
        " [specialized]"
    } else {
        ""
    };
    let _ = write!(out, "fn @{} (f{}){tag}(", func.name, func.id.0);
    for (i, ty) in func.param_types.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let pname = func.param_names.get(i).map(String::as_str).unwrap_or("_");
        let _ = write!(out, "{pname}: {ty}");
    }
    let _ = writeln!(out, ") -> {} {{", func.return_type);

    if !func.locals.is_empty() {
        out.push_str("  ; locals:");
        for loc in &func.locals {
            let cell = if loc.is_cell { " [cell]" } else { "" };
            let _ = write!(out, " l{}({}: {}{cell})", loc.id.0, loc.name, loc.ty);
        }
        out.push('\n');
    }

    for bb in &func.blocks {
        let _ = writeln!(out, "  bb{}:", bb.id.0);
        for inst in &bb.insts {
            let _ = writeln!(out, "    v{}: {} = {:?}", inst.result.0, inst.ty, inst.op);
        }
        match bb.terminator {
            Terminator::Jump(t) => {
                let _ = writeln!(out, "    jump bb{}", t.0);
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let _ = writeln!(
                    out,
                    "    branch v{}, bb{}, bb{}",
                    cond.0, then_bb.0, else_bb.0
                );
            }
            Terminator::Return(v) => {
                let _ = writeln!(out, "    return v{}", v.0);
            }
            Terminator::Unreachable => {
                out.push_str("    unreachable\n");
            }
        }
    }
    out.push_str("}\n");
}
