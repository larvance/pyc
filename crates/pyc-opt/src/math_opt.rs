//! Sound speculative lowering of `math.sqrt(x)` to hardware `IrOp::FloatSqrt`.
//!
//! When the module entry imports the standard `math` module into global `"math"` and never rebinds
//! `"math"`, any non-entry function whose calls are restricted to `math.sqrt(x)` (no arbitrary
//! callbacks or global/attribute mutations that could invalidate `GLOBAL_FN_EPOCH` mid-call) gets
//! a `CheckGlobalEpoch`-guarded clone (`f$math`). Inside the clone:
//! - `math.sqrt(x)` for `f64` (or `i64` widened via `IntToFloat`) with `x >= 0.0` (or `NaN`)
//!   lowers directly to a single hardware `IrOp::FloatSqrt(x)` (`sqrtsd` / `@llvm.sqrt.f64`).
//! - Negative inputs (`x < 0.0`) or non-numeric objects (e.g. `Decimal`, custom `__float__`) fall
//!   back to the real `math.sqrt` dynamic call; if that call succeeds, CPython's `math.sqrt` is
//!   guaranteed to return a `float`, so the result unboxes cleanly to `Float64`.
//! - Any runtime monkey-patching of `math` or `math.sqrt` bumps `GLOBAL_FN_EPOCH`, sending callers
//!   through the untouched original function body.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, Terminator, ValueId};

use crate::passes::visit_op_uses_pub;

/// Lowers `math.sqrt(x)` calls in eligible functions behind a `CheckGlobalEpoch` entry guard.
pub fn lower_math_intrinsics(module: &mut IrModule) -> bool {
    if !module_has_clean_math_import(module) {
        return false;
    }

    let orig_count = module.functions.len();
    let entry_id = module.entry;
    let mut changed = false;

    for idx in 0..orig_count {
        let f = &module.functions[idx];
        if f.id == entry_id || !is_math_opt_eligible(f) {
            continue;
        }
        let sites = find_math_sqrt_sites(f);
        if sites.is_empty() {
            continue;
        }
        if !body_is_epoch_clean(f, &sites) {
            continue;
        }

        let fast_id = FuncId(u32::try_from(module.functions.len()).unwrap_or(u32::MAX));
        let mut fast_fn = f.clone();
        fast_fn.id = fast_id;
        fast_fn.name = format!("{}$math", f.name);
        fast_fn.global_name = None;
        fast_fn.is_specialized = true;
        fast_fn.deopt_fallback = None;

        if !rewrite_math_sqrt_sites(&mut fast_fn, &sites) {
            continue;
        }

        // Guard original function `idx` at entry with `CheckGlobalEpoch -> CallDirect(fast_id)`.
        install_epoch_entry_guard(&mut module.functions[idx], fast_id);
        module.functions.push(fast_fn);
        changed = true;
    }

    changed
}

fn module_has_clean_math_import(module: &IrModule) -> bool {
    let entry = &module.functions[module.entry.index()];
    let mut imported_math_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &entry.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::ImportModule(name) if name == "math" => {
                    imported_math_vals.insert(inst.result);
                }
                IrOp::Copy(src) if imported_math_vals.contains(src) => {
                    imported_math_vals.insert(inst.result);
                }
                _ => {}
            }
        }
    }

    let mut clean_stores = 0usize;
    for func in &module.functions {
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::StoreGlobal(name, val) if name == "math" => {
                        if func.id == module.entry && imported_math_vals.contains(val) {
                            clean_stores += 1;
                        } else {
                            return false;
                        }
                    }
                    IrOp::DelGlobal(name) if name == "math" => return false,
                    _ => {}
                }
            }
        }
    }
    clean_stores == 1
}

fn is_math_opt_eligible(f: &IrFunction) -> bool {
    if f.blocks.is_empty()
        || f.free_var_count != 0
        || f.has_vararg
        || f.has_kwarg
        || f.kwonly_count != 0
        || f.name.ends_with("$math")
    {
        return false;
    }
    if f.param_names.first().map(String::as_str) == Some("__class_dict__") {
        return false;
    }
    // `bb0` must not be targeted by a loop back-edge.
    let bb0_targeted = f.blocks.iter().any(|bb| match bb.terminator {
        Terminator::Jump(t, _) => t == BlockId(0),
        Terminator::Branch {
            then_bb, else_bb, ..
        } => then_bb == BlockId(0) || else_bb == BlockId(0),
        _ => false,
    });
    if bb0_targeted {
        return false;
    }
    // Skip generator/coroutine functions.
    for bb in &f.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::GenGetState(_) | IrOp::MakeGenerator { .. }) {
                return false;
            }
        }
    }
    true
}

#[derive(Copy, Clone, Debug)]
struct SqrtSite {
    bb_idx: usize,
    inst_idx: usize,
    arg: ValueId,
    mod_val: ValueId,
    fn_val: ValueId,
    exc_bb: BlockId,
}

fn find_math_sqrt_sites(f: &IrFunction) -> Vec<SqrtSite> {
    let mut defs: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, &inst.op);
        }
    }

    let mut sites = Vec::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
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
            if !kw_names.is_empty() || args.len() != 1 {
                continue;
            }
            let Some(IrOp::GetAttr(mod_val, attr)) = defs.get(callee).copied() else {
                continue;
            };
            if attr != "sqrt" {
                continue;
            }
            let Some(IrOp::LoadGlobal(gname)) = defs.get(mod_val).copied() else {
                continue;
            };
            if gname != "math" {
                continue;
            }
            // Expect standard `CheckExc` + `Branch { cond, then_bb: exc_bb, else_bb }` immediately following.
            let Some(next_inst) = bb.insts.get(ii + 1) else {
                continue;
            };
            if !matches!(next_inst.op, IrOp::CheckExc) {
                continue;
            }
            let Terminator::Branch { cond, then_bb, .. } = bb.terminator else {
                continue;
            };
            if cond != next_inst.result {
                continue;
            }
            sites.push(SqrtSite {
                bb_idx: bi,
                inst_idx: ii,
                arg: args[0],
                mod_val: *mod_val,
                fn_val: *callee,
                exc_bb: then_bb,
            });
        }
    }
    sites
}

fn body_is_epoch_clean(f: &IrFunction, sites: &[SqrtSite]) -> bool {
    let site_set: FxHashSet<(usize, usize)> =
        sites.iter().map(|s| (s.bb_idx, s.inst_idx)).collect();
    for (bi, bb) in f.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if site_set.contains(&(bi, ii)) {
                continue;
            }
            if matches!(
                inst.op,
                IrOp::CallDyn { .. }
                    | IrOp::CallDirect { .. }
                    | IrOp::CallNative { .. }
                    | IrOp::StoreGlobal(_, _)
                    | IrOp::DelGlobal(_)
                    | IrOp::SetAttr(_, _, _)
                    | IrOp::DelAttr(_, _)
                    | IrOp::ImportModule(_)
                    | IrOp::ImportFromAttr(_, _)
                    | IrOp::ImportStar(_)
                    | IrOp::MakeClass { .. }
            ) {
                return false;
            }
        }
    }
    true
}

fn rewrite_math_sqrt_sites(func: &mut IrFunction, sites: &[SqrtSite]) -> bool {
    // Count uses of each `fn_val` and `mod_val` before rewriting so we can safely clear dead
    // `LoadGlobal("math")` and `GetAttr(m, "sqrt")` ops inside the epoch-guarded clone.
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            visit_op_uses_pub(&inst.op, |u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        match bb.terminator {
            Terminator::Branch { cond, .. } => *use_counts.entry(cond).or_insert(0) += 1,
            Terminator::Return(v) => *use_counts.entry(v).or_insert(0) += 1,
            _ => {}
        }
    }

    let mut dead_fn_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut fn_uses_of_mod: FxHashMap<ValueId, u32> = FxHashMap::default();
    for s in sites {
        if use_counts.get(&s.fn_val).copied().unwrap_or(0) == 1 {
            dead_fn_vals.insert(s.fn_val);
            *fn_uses_of_mod.entry(s.mod_val).or_insert(0) += 1;
        }
    }
    let mut dead_mod_vals: FxHashSet<ValueId> = FxHashSet::default();
    for (mv, cleared) in fn_uses_of_mod {
        if use_counts.get(&mv).copied().unwrap_or(0) == cleared {
            dead_mod_vals.insert(mv);
        }
    }

    // Rewrite sites in reverse `(bb_idx, inst_idx)` order so earlier indices stay valid.
    let mut ordered = sites.to_vec();
    ordered.sort_by(|a, b| b.bb_idx.cmp(&a.bb_idx).then(b.inst_idx.cmp(&a.inst_idx)));

    for s in ordered {
        let orig_call = func.blocks[s.bb_idx].insts[s.inst_idx].clone();
        let orig_res = orig_call.result;
        let orig_term = func.blocks[s.bb_idx].terminator.clone();
        let tail_insts = func.blocks[s.bb_idx].insts.split_off(s.inst_idx + 1);
        func.blocks[s.bb_idx].insts.pop();

        let arg_slot = func.new_local(
            format!("__math_arg_{}", func.locals.len()),
            IrType::Float64,
            None,
            false,
            false,
        );
        let res_slot = func.new_local(
            format!("__math_sqrt_{}", func.locals.len()),
            IrType::Float64,
            None,
            false,
            false,
        );

        let float_bb = func.new_block();
        let chk_int_bb = func.new_block();
        let int_bb = func.new_block();
        let sqrt_bb = func.new_block();
        let slow_bb = func.new_block();
        let slow_attr_bb = func.new_block();
        let slow_call_bb = func.new_block();
        let slow_ok_bb = func.new_block();
        let cont_bb = func.new_block();

        let bi = BlockId(u32::try_from(s.bb_idx).unwrap_or(u32::MAX));
        let is_f = func.emit(bi, IrType::Bool, IrOp::IsFloat(s.arg));
        func.terminate(
            bi,
            Terminator::Branch {
                cond: is_f,
                then_bb: float_bb,
                else_bb: chk_int_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        let xf = func.emit(float_bb, IrType::Float64, IrOp::UnboxFloat(s.arg));
        func.emit(float_bb, IrType::Dyn, IrOp::StoreLocal(arg_slot, xf));
        let zf = func.emit(float_bb, IrType::Float64, IrOp::ConstFloat(0.0));
        let neg_f = func.emit(
            float_bb,
            IrType::Bool,
            IrOp::FloatCmp(pyc_ir::CmpKind::Lt, xf, zf),
        );
        func.terminate(
            float_bb,
            Terminator::Branch {
                cond: neg_f,
                then_bb: slow_bb,
                else_bb: sqrt_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        let is_i = func.emit(chk_int_bb, IrType::Bool, IrOp::IsInt(s.arg));
        func.terminate(
            chk_int_bb,
            Terminator::Branch {
                cond: is_i,
                then_bb: int_bb,
                else_bb: slow_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        let xi = func.emit(int_bb, IrType::Int64, IrOp::UnboxInt(s.arg));
        let xfi = func.emit(int_bb, IrType::Float64, IrOp::IntToFloat(xi));
        func.emit(int_bb, IrType::Dyn, IrOp::StoreLocal(arg_slot, xfi));
        let zi = func.emit(int_bb, IrType::Float64, IrOp::ConstFloat(0.0));
        let neg_i = func.emit(
            int_bb,
            IrType::Bool,
            IrOp::FloatCmp(pyc_ir::CmpKind::Lt, xfi, zi),
        );
        func.terminate(
            int_bb,
            Terminator::Branch {
                cond: neg_i,
                then_bb: slow_bb,
                else_bb: sqrt_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        let lx = func.emit(sqrt_bb, IrType::Float64, IrOp::LoadLocal(arg_slot));
        let sq = func.emit(sqrt_bb, IrType::Float64, IrOp::FloatSqrt(lx));
        func.emit(sqrt_bb, IrType::Dyn, IrOp::StoreLocal(res_slot, sq));
        func.terminate(sqrt_bb, Terminator::jump(cont_bb));

        // Cold fallback: invokes real `math.sqrt(arg)` for negative domain errors or custom `__float__`.
        let sm = func.emit(slow_bb, IrType::Dyn, IrOp::LoadGlobal("math".to_owned()));
        let exc1 = func.emit(slow_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            slow_bb,
            Terminator::Branch {
                cond: exc1,
                then_bb: s.exc_bb,
                else_bb: slow_attr_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        let sf = func.emit(
            slow_attr_bb,
            IrType::Dyn,
            IrOp::GetAttr(sm, "sqrt".to_owned()),
        );
        let exc2 = func.emit(slow_attr_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            slow_attr_bb,
            Terminator::Branch {
                cond: exc2,
                then_bb: s.exc_bb,
                else_bb: slow_call_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        let sr = func.emit(
            slow_call_bb,
            IrType::Dyn,
            IrOp::CallDyn {
                callee: sf,
                args: vec![s.arg],
                kw_names: Vec::new(),
                kw_vals: Vec::new(),
            },
        );
        let exc3 = func.emit(slow_call_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            slow_call_bb,
            Terminator::Branch {
                cond: exc3,
                then_bb: s.exc_bb,
                else_bb: slow_ok_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        let usr = func.emit(slow_ok_bb, IrType::Float64, IrOp::UnboxFloat(sr));
        func.emit(slow_ok_bb, IrType::Dyn, IrOp::StoreLocal(res_slot, usr));
        func.terminate(slow_ok_bb, Terminator::jump(cont_bb));

        // Continuation: load `f64` from `res_slot` and re-bind `orig_res` as `BoxFloat(rv)`.
        let rv = func.emit(cont_bb, IrType::Float64, IrOp::LoadLocal(res_slot));
        func.blocks[cont_bb.index()].insts.push(IrInst {
            result: orig_res,
            ty: IrType::Dyn,
            op: IrOp::BoxFloat(rv),
        });
        func.blocks[cont_bb.index()].insts.extend(tail_insts);
        func.blocks[cont_bb.index()].terminator = orig_term;
    }

    // Replace now-unused `GetAttr(math, "sqrt")` and `LoadGlobal("math")` in the epoch-clean clone
    // with `ConstNone` so subsequent `eliminate_redundant_check_exc` + DCE drop them from hot loops!
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if dead_fn_vals.contains(&inst.result) || dead_mod_vals.contains(&inst.result) {
                inst.op = IrOp::ConstNone;
            }
        }
    }

    true
}

fn install_epoch_entry_guard(orig: &mut IrFunction, fast_id: FuncId) {
    let split_at = orig.blocks[0]
        .insts
        .iter()
        .take_while(|i| matches!(i.op, IrOp::Param(_)))
        .count();
    let entry_params: Vec<ValueId> = orig.blocks[0].insts[..split_at]
        .iter()
        .map(|i| i.result)
        .collect();
    let orig_tail = orig.blocks[0].insts.split_off(split_at);
    let orig_term = std::mem::replace(&mut orig.blocks[0].terminator, Terminator::Unreachable);

    let fast_call_bb = orig.new_block();
    let fallback_bb = orig.new_block();

    orig.blocks[fallback_bb.index()].insts = orig_tail;
    orig.blocks[fallback_bb.index()].terminator = orig_term;

    let ret_ty = orig.return_type;
    let fast_res = orig.emit(
        fast_call_bb,
        ret_ty,
        IrOp::CallDirect {
            func: fast_id,
            args: entry_params,
        },
    );
    orig.terminate(fast_call_bb, Terminator::Return(fast_res));

    let ep = orig.emit(BlockId(0), IrType::Bool, IrOp::CheckGlobalEpoch);
    orig.terminate(
        BlockId(0),
        Terminator::Branch {
            cond: ep,
            then_bb: fast_call_bb,
            else_bb: fallback_bb,
            then_args: Vec::new(),
            else_args: Vec::new(),
        },
    );
}
