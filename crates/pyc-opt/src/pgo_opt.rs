//! Phase 15 Profile-Guided Optimization (`pgo_opt.rs`):
//! 1. `instrument_module`: inserts runtime `PgoInit`, `PgoRecordParam`, `PgoRecordBranch`,
//!    and `PgoRecordCall` hooks into pre-opt IR to generate `.pycprof` files.
//! 2. `apply_pgo_profile`: consumes a `.pycprof` profile to perform:
//!    - Guarded indirect `CallDyn` devirtualization (`CheckGlobalEpoch` + `ValEqBits` -> `CallDirect`),
//!    - Guarded speculative parameter-type specialization (`IsInt`/`IsFloat`/`IsBool` -> `f$pgo_*`),
//!    - Branch probability attachment (`IrFunction.branch_weights`) for LLVM `!prof` metadata.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BlockId, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, Terminator, ValueId,
};
use pyc_pgo::PgoProfile;

use crate::specialize::{box_op, unbox_op};

/// Inserts Phase 15 PGO instrumentation hooks into `module` (run BEFORE `optimize_module`).
pub fn instrument_module(module: &mut IrModule, output_path: &str) {
    let entry_id = module.entry;

    // 1. Emit `PgoInit(output_path)` at the very start of `__main__` (`bb0`).
    if let Some(entry_fn) = module.functions.get_mut(entry_id.index())
        && !entry_fn.blocks.is_empty()
    {
        let init_v = ValueId(entry_fn.next_value);
        entry_fn.next_value = entry_fn.next_value.saturating_add(1);
        entry_fn.blocks[0].insts.insert(
            0,
            IrInst {
                result: init_v,
                ty: IrType::Dyn,
                op: IrOp::PgoInit(output_path.to_owned()),
            },
        );
    }

    // 2. Instrument user functions with parameter, call-target, and branch probes.
    for func in &mut module.functions {
        if func.id == entry_id || func.is_specialized || func.blocks.is_empty() {
            continue;
        }
        if func.name.starts_with("class_") || func.name.starts_with('<') {
            continue;
        }
        let fn_name = func.name.clone();

        // 2a. Record every `Dyn` parameter right after its `Param(i)` instruction in `bb0`.
        {
            let mut next_val = func.next_value;
            let old_insts = std::mem::take(&mut func.blocks[0].insts);
            let mut new_insts = Vec::with_capacity(old_insts.len() + func.param_types.len());
            for inst in old_insts {
                let is_dyn_param = match inst.op {
                    IrOp::Param(idx) if inst.ty == IrType::Dyn => Some(idx),
                    _ => None,
                };
                let res = inst.result;
                new_insts.push(inst);
                if let Some(idx) = is_dyn_param {
                    let pv = ValueId(next_val);
                    next_val = next_val.saturating_add(1);
                    new_insts.push(IrInst {
                        result: pv,
                        ty: IrType::Dyn,
                        op: IrOp::PgoRecordParam {
                            fn_name: fn_name.clone(),
                            param_idx: idx,
                            val: res,
                        },
                    });
                }
            }
            func.blocks[0].insts = new_insts;
            func.next_value = next_val;
        }

        // Collect CheckExc results so we only instrument semantic user branches, not exception guards.
        let mut exc_vals: FxHashSet<ValueId> = FxHashSet::default();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if matches!(inst.op, IrOp::CheckExc) {
                    exc_vals.insert(inst.result);
                }
            }
        }

        // 2b. Record indirect `CallDyn` targets and non-CheckExc branch outcomes with stable site IDs.
        let mut call_site_id: u32 = 0;
        let mut branch_site_id: u32 = 0;
        let mut next_val = func.next_value;
        for bb in &mut func.blocks {
            let old_insts = std::mem::take(&mut bb.insts);
            let mut new_insts = Vec::with_capacity(old_insts.len() + 2);
            for inst in old_insts {
                if let IrOp::CallDyn {
                    callee,
                    ref kw_names,
                    ..
                } = inst.op
                    && kw_names.is_empty()
                {
                    let rv = ValueId(next_val);
                    next_val = next_val.saturating_add(1);
                    new_insts.push(IrInst {
                        result: rv,
                        ty: IrType::Dyn,
                        op: IrOp::PgoRecordCall {
                            fn_name: fn_name.clone(),
                            site_id: call_site_id,
                            callee,
                        },
                    });
                    call_site_id = call_site_id.saturating_add(1);
                }
                new_insts.push(inst);
            }
            if let Terminator::Branch { cond, .. } = bb.terminator
                && !exc_vals.contains(&cond)
            {
                let rv = ValueId(next_val);
                next_val = next_val.saturating_add(1);
                new_insts.push(IrInst {
                    result: rv,
                    ty: IrType::Dyn,
                    op: IrOp::PgoRecordBranch {
                        fn_name: fn_name.clone(),
                        site_id: branch_site_id,
                        taken: cond,
                    },
                });
                branch_site_id = branch_site_id.saturating_add(1);
            }
            bb.insts = new_insts;
        }
        func.next_value = next_val;
    }
}

/// Applies a loaded `.pycprof` profile to `module` (run BEFORE `optimize_module`):
/// 1. Attaches branch weights for backend layout / LLVM `!prof` metadata.
/// 2. Devirtualizes monomorphic hot `CallDyn` sites with `CheckGlobalEpoch` + `ValEqBits`.
/// 3. Emits guarded PGO-specialized twins (`f$pgo_*`) for functions with monomorphic scalar params.
pub fn apply_pgo_profile(module: &mut IrModule, profile: &PgoProfile) {
    attach_branch_weights(module, profile);
    apply_pgo_call_devirt(module, profile);
    apply_pgo_param_guards(module, profile);
}

pub fn attach_branch_weights(module: &mut IrModule, profile: &PgoProfile) {
    let entry_id = module.entry;
    for func in &mut module.functions {
        if func.id == entry_id || func.is_specialized {
            continue;
        }
        if func.name.starts_with("class_") || func.name.starts_with('<') {
            continue;
        }
        let mut exc_vals: FxHashSet<ValueId> = FxHashSet::default();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if matches!(inst.op, IrOp::CheckExc) {
                    exc_vals.insert(inst.result);
                }
            }
        }
        let mut site_id: u32 = 0;
        let mut weights: Vec<(BlockId, u64, u64)> = Vec::new();
        for bb in &func.blocks {
            if let Terminator::Branch { cond, .. } = bb.terminator
                && !exc_vals.contains(&cond)
            {
                if let Some(&(t, f)) = profile.branch_weights.get(&(func.name.clone(), site_id))
                    && (t > 0 || f > 0)
                {
                    weights.push((bb.id, t, f));
                }
                site_id = site_id.saturating_add(1);
            }
        }
        func.branch_weights = weights;
    }
}

pub fn apply_pgo_call_devirt(module: &mut IrModule, profile: &PgoProfile) {
    // Map top-level global function names -> (FuncId, arity) for safe devirtualization.
    let mut top_funcs: FxHashMap<String, (FuncId, usize)> = FxHashMap::default();
    for f in &module.functions {
        if f.id != module.entry
            && !f.is_specialized
            && f.free_var_count == 0
            && !f.has_vararg
            && !f.has_kwarg
            && f.kwonly_count == 0
            && let Some(ref gname) = f.global_name
        {
            top_funcs.insert(gname.clone(), (f.id, f.param_types.len()));
        }
    }
    if top_funcs.is_empty() {
        return;
    }

    let entry_id = module.entry;
    for func in &mut module.functions {
        if func.id == entry_id || func.is_specialized {
            continue;
        }
        if func.name.starts_with("class_") || func.name.starts_with('<') {
            continue;
        }
        let fn_name = func.name.clone();

        // Find matching `(block_idx, inst_idx, target_name, target_fid)` sites (up to 4 per function).
        let mut site_id: u32 = 0;
        let mut sites: Vec<(usize, usize, String, FuncId)> = Vec::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrOp::CallDyn {
                    args, kw_names, ..
                } = &inst.op
                    && kw_names.is_empty()
                {
                    if let Some(tname) = profile.dominant_call_target(&fn_name, site_id, 5, 0.90)
                        && let Some(&(tfid, arity)) = top_funcs.get(tname)
                        && arity == args.len()
                        && tfid != func.id
                    {
                        sites.push((bi, ii, tname.to_owned(), tfid));
                    }
                    site_id = site_id.saturating_add(1);
                }
            }
        }
        if sites.is_empty() {
            continue;
        }

        // Apply in reverse `(bi, ii)` order so earlier splits never invalidate later indices!
        sites.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        sites.truncate(4);

        // Hoist `LoadGlobal(target_name)` ONCE per unique target into function entry (`bb0`)!
        let mut hoisted_exp: FxHashMap<String, pyc_ir::LocalId> = FxHashMap::default();
        for (_, _, target_name, _) in &sites {
            if hoisted_exp.contains_key(target_name) {
                continue;
            }
            let exp_loc = func.new_local(
                format!("__pgo_exp_{}", func.locals.len()),
                IrType::Dyn,
                None,
                false,
                false,
            );
            hoisted_exp.insert(target_name.clone(), exp_loc);
        }

        for (bi, ii, target_name, target_fid) in &sites {
            let exp_loc = hoisted_exp[target_name];
            devirt_call_site(func, *bi, *ii, exp_loc, *target_fid);
        }

        // Now insert hoisted `LoadGlobal` initialization in `bb0` right after initial `Param` ops!
        let bb0_targeted = func.blocks.iter().any(|bb| match bb.terminator {
            Terminator::Jump(t) => t == BlockId(0),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => then_bb == BlockId(0) || else_bb == BlockId(0),
            _ => false,
        });
        if !bb0_targeted && !func.blocks.is_empty() {
            let split_at = func.blocks[0]
                .insts
                .iter()
                .take_while(|i| matches!(i.op, IrOp::Param(_)))
                .count();
            let orig_tail = func.blocks[0].insts.split_off(split_at);
            let orig_term =
                std::mem::replace(&mut func.blocks[0].terminator, Terminator::Unreachable);
            let cont_entry = func.new_block();
            func.blocks[cont_entry.index()].insts = orig_tail;
            func.blocks[cont_entry.index()].terminator = orig_term;

            let mut cur_bb = BlockId(0);
            let mut sorted_targets: Vec<(String, pyc_ir::LocalId)> =
                hoisted_exp.into_iter().collect();
            sorted_targets.sort_by_key(|(name, _)| name.clone());

            for (tname, exp_loc) in sorted_targets {
                let load_bb = func.new_block();
                let store_bb = func.new_block();
                let clear_bb = func.new_block();
                let next_bb = func.new_block();

                let ep_ok = func.emit(cur_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
                func.terminate(
                    cur_bb,
                    Terminator::Branch {
                        cond: ep_ok,
                        then_bb: load_bb,
                        else_bb: next_bb,
                    },
                );

                let gv = func.emit(load_bb, IrType::Dyn, IrOp::LoadGlobal(tname));
                let exc = func.emit(load_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(
                    load_bb,
                    Terminator::Branch {
                        cond: exc,
                        then_bb: clear_bb,
                        else_bb: store_bb,
                    },
                );

                func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(exp_loc, gv));
                func.terminate(store_bb, Terminator::Jump(next_bb));

                func.emit(clear_bb, IrType::Dyn, IrOp::ClearExc);
                func.terminate(clear_bb, Terminator::Jump(next_bb));

                cur_bb = next_bb;
            }
            func.terminate(cur_bb, Terminator::Jump(cont_entry));
        }
    }
}

fn devirt_call_site(
    func: &mut IrFunction,
    bi: usize,
    ii: usize,
    exp_loc: pyc_ir::LocalId,
    target_fid: FuncId,
) {
    let call_inst = func.blocks[bi].insts[ii].clone();
    let IrOp::CallDyn { callee, args, .. } = call_inst.op.clone() else {
        return;
    };
    let orig_res = call_inst.result;
    let orig_term = func.blocks[bi].terminator.clone();
    let tail_insts: Vec<IrInst> = func.blocks[bi].insts.split_off(ii + 1);
    func.blocks[bi].insts.pop(); // remove original CallDyn from `bi`

    let res_slot = func.new_local(
        format!("__pgo_call_{}", func.locals.len()),
        IrType::Dyn,
        None,
        false,
        false,
    );

    let chk_fn_bb = func.new_block();
    let fast_bb = func.new_block();
    let slow_bb = func.new_block();
    let cont_bb = func.new_block();

    // `bi`: CheckGlobalEpoch (1ns atomic read) -> compare `callee` identity bits with hoisted `exp_loc`!
    let ep_ok = func.emit(BlockId(bi as u32), IrType::Bool, IrOp::CheckGlobalEpoch);
    func.terminate(
        BlockId(bi as u32),
        Terminator::Branch {
            cond: ep_ok,
            then_bb: chk_fn_bb,
            else_bb: slow_bb,
        },
    );

    // `chk_fn_bb`: 1-cycle ValEqBits(callee, LoadLocal(exp_loc)) -> ZERO LoadGlobal inside loop!
    let expected = func.emit(chk_fn_bb, IrType::Dyn, IrOp::LoadLocal(exp_loc));
    let eq = func.emit(chk_fn_bb, IrType::Bool, IrOp::ValEqBits(callee, expected));
    func.terminate(
        chk_fn_bb,
        Terminator::Branch {
            cond: eq,
            then_bb: fast_bb,
            else_bb: slow_bb,
        },
    );

    // `fast_bb`: direct monomorphic call (inlined by `inline::inline_module` immediately after!)
    let fast_res = func.emit(
        fast_bb,
        IrType::Dyn,
        IrOp::CallDirect {
            func: target_fid,
            args: args.clone(),
        },
    );
    func.emit(fast_bb, IrType::Dyn, IrOp::StoreLocal(res_slot, fast_res));
    func.terminate(fast_bb, Terminator::Jump(cont_bb));

    // `slow_bb`: untouched dynamic fallback
    let slow_res = func.emit(slow_bb, IrType::Dyn, call_inst.op);
    func.emit(slow_bb, IrType::Dyn, IrOp::StoreLocal(res_slot, slow_res));
    func.terminate(slow_bb, Terminator::Jump(cont_bb));

    // `cont_bb`: restore `orig_res = LoadLocal(res_slot)` + original tail instructions & terminator.
    func.blocks[cont_bb.index()].insts.push(IrInst {
        result: orig_res,
        ty: IrType::Dyn,
        op: IrOp::LoadLocal(res_slot),
    });
    func.blocks[cont_bb.index()].insts.extend(tail_insts);
    func.blocks[cont_bb.index()].terminator = orig_term;
}

pub fn apply_pgo_param_guards(module: &mut IrModule, profile: &PgoProfile) {
    let orig_count = module.functions.len();
    let entry_id = module.entry;

    for idx in 0..orig_count {
        let f = &module.functions[idx];
        if !param_guard_eligible(f, entry_id) {
            continue;
        }

        // Query PGO profile for each `Dyn` parameter (`min_samples = 1` catches single-call hot-loop functions!).
        let mut pgo_sig: Vec<IrType> = f.param_types.clone();
        let mut any_specialized = false;
        for (pi, pty) in pgo_sig.iter_mut().enumerate() {
            if *pty != IrType::Dyn {
                continue;
            }
            if let Some(hist) = profile
                .param_types
                .get(&(f.name.clone(), u32::try_from(pi).unwrap_or(u32::MAX)))
                && let Some(dom_ty) = hist.dominant_scalar(1, 0.90)
            {
                *pty = dom_ty;
                any_specialized = true;
            }
        }
        if !any_specialized {
            continue;
        }

        install_param_guard(module, idx, &pgo_sig, "pgo");
    }
}

/// True when `f` can take an entry-guarded scalar clone (`IsInt`/`IsFloat`/`IsBool` dispatch).
pub(crate) fn param_guard_eligible(f: &IrFunction, entry_id: FuncId) -> bool {
    if f.id == entry_id
        || f.is_specialized
        || f.param_types.is_empty()
        || f.free_var_count > 0
        || f.blocks.is_empty()
    {
        return false;
    }
    if f.name.starts_with("class_") || f.name.starts_with('<') {
        return false;
    }
    // Only guard functions whose entry block `bb0` has no incoming backedge.
    let bb0_targeted = f.blocks.iter().any(|bb| match bb.terminator {
        Terminator::Jump(t) => t == BlockId(0),
        Terminator::Branch {
            then_bb, else_bb, ..
        } => then_bb == BlockId(0) || else_bb == BlockId(0),
        _ => false,
    });
    if bb0_targeted {
        return false;
    }
    // Skip generator / coroutine functions.
    !f.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(i.op, IrOp::GenSuspend { .. } | IrOp::GenGetState(_)))
    })
}

/// Clones `module.functions[idx]` with scalar parameter types `sig` (named `f$<tag>_<sig>`) and
/// wraps the original entry in `IsInt`/`IsFloat`/`IsBool` guards that dispatch to the clone, falling
/// through to the untouched generic body on any guard failure.
pub(crate) fn install_param_guard(module: &mut IrModule, idx: usize, pgo_sig: &[IrType], tag: &str) {
        // 1. Create PGO-specialized clone `f$pgo_<sig>` with native unboxed parameter types!
        let new_id = FuncId(u32::try_from(module.functions.len()).unwrap_or(u32::MAX));
        let mut clone = module.functions[idx].clone();
        clone.id = new_id;
        clone.is_specialized = true;
        // Use CheckedInt overflow fallback rather than re-entering guarded `orig_id` (avoids recursion loop).
        clone.deopt_fallback = None;
        clone.global_name = None;
        clone.name = format!("{}${}_{}", clone.name, tag, sig_suffix(pgo_sig));
        clone.param_types = pgo_sig.to_vec();

        for bb in &mut clone.blocks {
            let old_insts = std::mem::take(&mut bb.insts);
            let mut new_insts = Vec::with_capacity(old_insts.len() + pgo_sig.len());
            for inst in old_insts {
                if let IrOp::Param(pi) = inst.op
                    && let Some(&pty) = pgo_sig.get(pi as usize)
                    && pty != IrType::Dyn
                {
                    let raw = ValueId(clone.next_value);
                    clone.next_value = clone.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: raw,
                        ty: pty,
                        op: IrOp::Param(pi),
                    });
                    new_insts.push(IrInst {
                        result: inst.result,
                        ty: IrType::Dyn,
                        op: box_op(pty, raw),
                    });
                    continue;
                }
                new_insts.push(inst);
            }
            bb.insts = new_insts;
        }
        module.functions.push(clone);

        // 2. Wrap original `f`'s entry block with 2-cycle inline `IsInt`/`IsFloat`/`IsBool` guards
        //    dispatching directly to `new_id`, falling through cleanly to untouched `slow_entry`!
        let orig = &mut module.functions[idx];
        let old_bb0_insts = std::mem::take(&mut orig.blocks[0].insts);
        let old_bb0_term = std::mem::replace(&mut orig.blocks[0].terminator, Terminator::Unreachable);

        let slow_entry = orig.new_block();
        let n_params = orig.param_types.len();

        // Emit fresh `Param(i)` definitions in `bb0` so `Param` only ever lives in `bb0`!
        let mut entry_params: Vec<ValueId> = Vec::with_capacity(n_params);
        for pi in 0..n_params {
            let pty = orig.param_types[pi];
            let pv = orig.emit(BlockId(0), pty, IrOp::Param(u32::try_from(pi).unwrap_or(0)));
            entry_params.push(pv);
        }

        // Move `old_bb0_insts` into `slow_entry`, rewriting `Param(i)` -> `Copy(entry_params[i])`!
        let mut slow_insts = Vec::with_capacity(old_bb0_insts.len());
        for mut inst in old_bb0_insts {
            if let IrOp::Param(pi) = inst.op
                && let Some(&pv) = entry_params.get(pi as usize)
            {
                inst.op = IrOp::Copy(pv);
            }
            slow_insts.push(inst);
        }
        orig.blocks[slow_entry.index()].insts = slow_insts;
        orig.blocks[slow_entry.index()].terminator = old_bb0_term;

        // Build guard chain starting from `BlockId(0)`.
        let mut cur_bb = BlockId(0);
        for (pi, &target_ty) in pgo_sig.iter().enumerate() {
            if orig.param_types[pi] != IrType::Dyn || target_ty == IrType::Dyn {
                continue;
            }
            let guard_op = match target_ty {
                IrType::Int64 => IrOp::IsInt(entry_params[pi]),
                IrType::Float64 => IrOp::IsFloat(entry_params[pi]),
                IrType::Bool => IrOp::IsBool(entry_params[pi]),
                IrType::Dyn => continue,
            };
            let ok = orig.emit(cur_bb, IrType::Bool, guard_op);
            let next_bb = orig.new_block();
            orig.terminate(
                cur_bb,
                Terminator::Branch {
                    cond: ok,
                    then_bb: next_bb,
                    else_bb: slow_entry,
                },
            );
            cur_bb = next_bb;
        }

        // All guards passed! Unbox guarded params, call `new_id`, and return its result!
        let mut fast_args = Vec::with_capacity(n_params);
        for (pi, &target_ty) in pgo_sig.iter().enumerate() {
            if orig.param_types[pi] == IrType::Dyn && target_ty != IrType::Dyn {
                let raw = orig.emit(cur_bb, target_ty, unbox_op(target_ty, entry_params[pi]));
                fast_args.push(raw);
            } else {
                fast_args.push(entry_params[pi]);
            }
        }
        let ret_ty = orig.return_type;
        let res = orig.emit(
            cur_bb,
            ret_ty,
            IrOp::CallDirect {
                func: new_id,
                args: fast_args,
            },
        );
        orig.terminate(cur_bb, Terminator::Return(res));
}

fn sig_suffix(sig: &[IrType]) -> String {
    sig.iter()
        .map(|t| match t {
            IrType::Int64 => "i64",
            IrType::Float64 => "f64",
            IrType::Bool => "b",
            IrType::Dyn => "dyn",
        })
        .collect::<Vec<_>>()
        .join("_")
}
