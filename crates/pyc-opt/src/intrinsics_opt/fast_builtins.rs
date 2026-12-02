//! Fast built-in scalar coercion folding (`int(c)`, `float(c)`, `str(c)`, `bool(c)`) behind
//! `CheckGlobalEpoch` guards (`--ffast-builtins`).

use pyc_ir::{BlockId, IrFunction, IrInst, IrModule, IrOp, IrType, Terminator, ValueId};
use rustc_hash::FxHashMap;

use crate::const_eval::infer_fn_abstract_vals;
use crate::const_eval::ops::{
    AbstractVal, ConstScalar, eval_format_value, eval_truthy, fits_inline_int,
};

use super::CleanGlobals;

/// Folds unshadowed 1-argument `int(c)` / `float(c)` / `str(c)` / `bool(c)` calls on compile-time
/// constant scalar/string arguments behind a `CheckGlobalEpoch` guard (which folds away when
/// `epoch_provably_zero` holds).
pub(super) fn fold_const_builtin_coercions(module: &mut IrModule, clean: &CleanGlobals) -> bool {
    let mut changed = false;
    for func in &mut module.functions {
        if !super::is_eligible_func(func) {
            continue;
        }
        if fold_func_coercions(func, clean) {
            changed = true;
        }
    }
    changed
}

fn eval_const_coercion(bname: &str, arg: &AbstractVal) -> Option<ConstScalar> {
    match bname {
        "int" => match arg {
            AbstractVal::Int(k) => Some(ConstScalar::Int(*k)),
            AbstractVal::Bool(b) => Some(ConstScalar::Int(if *b { 1 } else { 0 })),
            AbstractVal::Float(f) if f.is_finite() => {
                fits_inline_int(f.trunc() as i128).map(ConstScalar::Int)
            }
            AbstractVal::Str(s) => {
                let t = s.trim();
                if t.is_empty() || !t.is_ascii() {
                    return None;
                }
                let parsed = t.parse::<i128>().ok()?;
                fits_inline_int(parsed).map(ConstScalar::Int)
            }
            _ => None,
        },
        "float" => match arg {
            AbstractVal::Float(f) => Some(ConstScalar::Float(*f)),
            AbstractVal::Int(k) => Some(ConstScalar::Float(*k as f64)),
            AbstractVal::Bool(b) => Some(ConstScalar::Float(if *b { 1.0 } else { 0.0 })),
            AbstractVal::Str(s) => {
                let t = s.trim();
                if t.is_empty() || !t.is_ascii() {
                    return None;
                }
                let f = t.parse::<f64>().ok()?;
                f.is_finite().then_some(ConstScalar::Float(f))
            }
            _ => None,
        },
        "str" => {
            let empty_spec = AbstractVal::Str(String::new());
            eval_format_value(arg, 115, &empty_spec).map(ConstScalar::Str)
        }
        "bool" => eval_truthy(arg).map(ConstScalar::Bool),
        _ => None,
    }
}

struct CoercionSite {
    bb_idx: usize,
    inst_idx: usize,
    callee_val: ValueId,
    result_const: ConstScalar,
    cont_bb: BlockId,
}

fn fold_func_coercions(func: &mut IrFunction, clean: &CleanGlobals) -> bool {
    let vals = infer_fn_abstract_vals(func, None);
    let mut defs: FxHashMap<ValueId, String> = FxHashMap::default();
    let mut use_counts: FxHashMap<ValueId, usize> = FxHashMap::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::LoadGlobal(name) = &inst.op {
                defs.insert(inst.result, name.clone());
            }
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
    }

    let mut sites: Vec<CoercionSite> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } = &inst.op
            else {
                continue;
            };
            if !kw_names.is_empty() || args.len() != 1 || inst.ty != IrType::Dyn {
                continue;
            }
            let Some(bname) = defs.get(callee) else {
                continue;
            };
            if !matches!(bname.as_str(), "int" | "float" | "str" | "bool")
                || !clean.clean_builtins.contains(bname)
            {
                continue;
            }
            let Some(next_inst) = bb.insts.get(ii + 1) else {
                continue;
            };
            if !matches!(next_inst.op, IrOp::CheckExc) || ii + 2 != bb.insts.len() {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_args,
                else_bb,
                else_args,
                ..
            } = &bb.terminator
            else {
                continue;
            };
            if *cond != next_inst.result || !then_args.is_empty() || !else_args.is_empty() {
                continue;
            }
            let arg_av = vals.get(&args[0]).unwrap_or(&AbstractVal::Unknown);
            let Some(result_const) = eval_const_coercion(bname, arg_av) else {
                continue;
            };
            sites.push(CoercionSite {
                bb_idx: bi,
                inst_idx: ii,
                callee_val: *callee,
                result_const,
                cont_bb: *else_bb,
            });
        }
    }

    if sites.is_empty() {
        return false;
    }

    // Clear single-use `LoadGlobal(int|float|str|bool)` + its trailing CheckExc before rewriting.
    let single_use_callees: Vec<ValueId> = sites
        .iter()
        .filter(|s| use_counts.get(&s.callee_val).copied().unwrap_or(0) == 1)
        .map(|s| s.callee_val)
        .collect();
    if !single_use_callees.is_empty() {
        for bb in &mut func.blocks {
            let pop_trailing = bb.insts.len() >= 2
                && single_use_callees.contains(&bb.insts[bb.insts.len() - 2].result)
                && matches!(bb.insts[bb.insts.len() - 1].op, IrOp::CheckExc);
            for inst in &mut bb.insts {
                if single_use_callees.contains(&inst.result) {
                    inst.op = IrOp::ConstNone;
                }
            }
            if pop_trailing
                && let Some(last) = bb.insts.last()
                && let Terminator::Branch {
                    cond,
                    else_bb,
                    else_args,
                    ..
                } = &bb.terminator
                && *cond == last.result
            {
                let t = *else_bb;
                let a = else_args.clone();
                bb.insts.pop();
                bb.terminator = Terminator::Jump(t, a);
            }
        }
    }

    for site in sites {
        let call_bb = BlockId(site.bb_idx as u32);
        let orig_res = func.blocks[site.bb_idx].insts[site.inst_idx].result;
        func.blocks[site.bb_idx].insts.truncate(site.inst_idx);

        match site.result_const {
            ConstScalar::Int(k) => {
                let r = func.emit(call_bb, IrType::Int64, IrOp::ConstInt(k));
                func.blocks[site.bb_idx].insts.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxInt(r),
                });
            }
            ConstScalar::Float(f) => {
                let r = func.emit(call_bb, IrType::Float64, IrOp::ConstFloat(f));
                func.blocks[site.bb_idx].insts.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxFloat(r),
                });
            }
            ConstScalar::Bool(b) => {
                let r = func.emit(call_bb, IrType::Bool, IrOp::ConstBool(b));
                func.blocks[site.bb_idx].insts.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::BoxBool(r),
                });
            }
            ConstScalar::Str(s) => {
                func.blocks[site.bb_idx].insts.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::ConstStr(s),
                });
            }
            ConstScalar::Bytes(b) => {
                func.blocks[site.bb_idx].insts.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::ConstBytes(b),
                });
            }
            ConstScalar::NoneVal => {
                func.blocks[site.bb_idx].insts.push(IrInst {
                    result: orig_res,
                    ty: IrType::Dyn,
                    op: IrOp::ConstNone,
                });
            }
        }
        func.terminate(call_bb, Terminator::jump(site.cont_bb));
    }

    true
}
