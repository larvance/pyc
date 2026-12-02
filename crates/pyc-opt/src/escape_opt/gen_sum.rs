//! Generator fusion driver and `sum(gen(...))` direct desugaring.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrModule, IrOp, IrType, Terminator, ValueId,
};

use crate::passes::visit_op_uses_mut;

use super::gen_fuse::fuse_one_generator_loop;
use super::gen_parse::{GenFactory, discover_gen_factories, is_global_unshadowed};
use super::is_escape_eligible_func;

pub(super) fn fuse_generators_module(module: &mut IrModule) -> bool {
    let sum_clean = is_global_unshadowed(module, "sum");
    let factories = discover_gen_factories(module);
    let mut changed = false;

    for idx in 0..module.functions.len() {
        if !is_escape_eligible_func(&module.functions[idx]) {
            continue;
        }
        // Step A: Desugar `sum(gen_expr)` / `sum(gen_factory(...))` behind `CheckGlobalEpoch`.
        if sum_clean && desugar_sum_of_generator(&mut module.functions[idx], &factories) {
            changed = true;
        }
        // Step B: Fixed-point fusion of non-escaping generator loops (up to 4 pipeline stages).
        for _ in 0..4 {
            let fns_snapshot = module.functions.clone();
            if fuse_one_generator_loop(&mut module.functions[idx], &fns_snapshot, &factories) {
                changed = true;
            } else {
                break;
            }
        }
    }

    changed
}

/// Desugars 1-arg `sum(gen_val)` (where `gen_val` is `MakeGenerator` or a `CallDyn` to a known
/// generator factory) behind `CheckGlobalEpoch` into a standard `GetIter`/`IterNext` accumulator
/// loop so `fuse_one_generator_loop` can inline the generator pipeline directly.
fn desugar_sum_of_generator(
    func: &mut IrFunction,
    factories: &FxHashMap<String, GenFactory>,
) -> bool {
    let mut defs: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, inst.op.clone());
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
    }

    struct ChainedFactory {
        call_bb: BlockId,
        call_idx: usize,
        call_global_val: ValueId,
        gen_name: String,
        call_args: Vec<ValueId>,
        get_iter_bb: BlockId,
        get_iter_val: ValueId,
    }

    struct SumSite {
        bb: BlockId,
        call_idx: usize,
        sum_global_val: ValueId,
        gen_arg: ValueId,
        inline_gen_idx: Option<usize>,
        chained_factory: Option<ChainedFactory>,
        exc_bb: BlockId,
        cont_bb: BlockId,
    }

    let n_blocks = func.blocks.len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n_blocks];
    for bb in &func.blocks {
        bb.terminator.for_each_succ(|s| {
            if s.index() < n_blocks && !preds[s.index()].contains(&bb.id) {
                preds[s.index()].push(bb.id);
            }
        });
    }

    let mut sites = Vec::new();
    for bb in &func.blocks {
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
            if !matches!(defs.get(callee), Some(IrOp::LoadGlobal(g)) if g == "sum") {
                continue;
            }
            if ii + 2 != bb.insts.len() || !matches!(bb.insts[ii + 1].op, IrOp::CheckExc) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } = &bb.terminator
            else {
                continue;
            };
            if *cond != bb.insts[ii + 1].result || !then_args.is_empty() || !else_args.is_empty() {
                continue;
            }
            let gen_arg = args[0];
            let is_gen_expr = matches!(
                defs.get(&gen_arg),
                Some(IrOp::MakeGenerator { kind: 0, .. })
            );
            let is_gen_call = matches!(
                defs.get(&gen_arg),
                Some(IrOp::CallDyn { callee: c, kw_names: kw, .. })
                    if kw.is_empty()
                        && matches!(defs.get(c), Some(IrOp::LoadGlobal(g)) if factories.contains_key(g))
            );
            if !is_gen_expr && !is_gen_call {
                continue;
            }
            let inline_gen_idx = if is_gen_expr
                && use_counts.get(&gen_arg).copied().unwrap_or(0) == 1
                && ii > 0
                && bb.insts[ii - 1].result == gen_arg
            {
                Some(ii - 1)
            } else {
                None
            };

            // Detect chained `sum(expr for x in factory(args))`:
            //   call_bb:    v9 = CallDyn(LoadGlobal(gen_name), call_args); CheckExc -> exc / gi_bb
            //   gi_bb:      v11 = GetIter(v9); CheckExc -> exc / bb
            //   bb:         v13 = MakeGenerator { init_args: [v11] }; v14 = CallDyn(sum, [v13])
            let mut chained_factory: Option<ChainedFactory> = None;
            if inline_gen_idx == Some(0)
                && let Some(IrOp::MakeGenerator { init_args, .. }) = defs.get(&gen_arg)
                && init_args.len() == 1
                && preds[bb.id.index()].len() == 1
            {
                let v11 = init_args[0];
                let gi_bb = preds[bb.id.index()][0];
                let gbb = &func.blocks[gi_bb.index()];
                if use_counts.get(&v11).copied().unwrap_or(0) == 1
                    && gbb.insts.len() == 2
                    && gbb.insts[0].result == v11
                    && let IrOp::GetIter(v9) = gbb.insts[0].op
                    && matches!(gbb.insts[1].op, IrOp::CheckExc)
                    && use_counts.get(&v9).copied().unwrap_or(0) == 1
                    && preds[gi_bb.index()].len() == 1
                {
                    let cbb_id = preds[gi_bb.index()][0];
                    let cbb = &func.blocks[cbb_id.index()];
                    if cbb.insts.len() >= 2
                        && cbb.insts[cbb.insts.len() - 2].result == v9
                        && matches!(cbb.insts[cbb.insts.len() - 1].op, IrOp::CheckExc)
                        && let IrOp::CallDyn {
                            callee: fc,
                            args: fargs,
                            kw_names: fkw,
                            ..
                        } = &cbb.insts[cbb.insts.len() - 2].op
                        && fkw.is_empty()
                        && let Some(IrOp::LoadGlobal(gname)) = defs.get(fc)
                        && factories
                            .get(gname)
                            .is_some_and(|fac| fac.param_count == fargs.len())
                    {
                        chained_factory = Some(ChainedFactory {
                            call_bb: cbb_id,
                            call_idx: cbb.insts.len() - 2,
                            call_global_val: *fc,
                            gen_name: gname.clone(),
                            call_args: fargs.clone(),
                            get_iter_bb: gi_bb,
                            get_iter_val: v11,
                        });
                    }
                }
            }

            sites.push(SumSite {
                bb: bb.id,
                call_idx: ii,
                sum_global_val: *callee,
                gen_arg,
                inline_gen_idx,
                chained_factory,
                exc_bb: *then_bb,
                cont_bb: *else_bb,
            });
        }
    }
    if sites.is_empty() {
        return false;
    }

    let mut clear_globals: FxHashSet<ValueId> = FxHashSet::default();
    for s in &sites {
        if use_counts.get(&s.sum_global_val).copied().unwrap_or(0) == 1 {
            clear_globals.insert(s.sum_global_val);
        }
        if let Some(ref cf) = s.chained_factory
            && use_counts.get(&cf.call_global_val).copied().unwrap_or(0) == 1
        {
            clear_globals.insert(cf.call_global_val);
        }
    }

    for s in &sites {
        let orig_res = func.blocks[s.bb.index()].insts[s.call_idx].result;
        let inline_gen_op = s
            .inline_gen_idx
            .map(|gi| func.blocks[s.bb.index()].insts[gi].op.clone());

        let tag = func.locals.len();
        let res_loc = func.new_local(format!("__sum_res_{tag}"), IrType::Dyn, None, false, false);
        let acc_loc = func.new_local(format!("__sum_acc_{tag}"), IrType::Dyn, None, false, false);
        let acc_i64_loc = func.new_local(
            format!("__sum_i64_{tag}"),
            IrType::Int64,
            None,
            false,
            false,
        );
        let use_i64_loc = func.new_local(
            format!("__sum_use_i64_{tag}"),
            IrType::Bool,
            None,
            false,
            false,
        );
        let iter_loc = func.new_local(format!("__sum_iter_{tag}"), IrType::Dyn, None, false, false);

        let fast_bb = func.new_block();
        let store_iter_bb = func.new_block();
        let hdr_bb = func.new_block();
        let chk_stop_bb = func.new_block();
        let body_bb = func.new_block();
        let chk_item_bb = func.new_block();
        let chk_lo_bb = func.new_block();
        let chk_hi_bb = func.new_block();
        let i64_add_bb = func.new_block();
        let spill_bb = func.new_block();
        let dyn_add_bb = func.new_block();
        let store_acc_bb = func.new_block();
        let done_bb = func.new_block();
        let done_i64_bb = func.new_block();
        let done_dyn_bb = func.new_block();
        let fallback_bb = func.new_block();
        let fb_call_bb = func.new_block();
        let fb_ok_bb = func.new_block();
        let join_bb = func.new_block();

        let (guard_bb, fast_gen_bb, fast_gen_val, fb_gen_arg_override) =
            if let Some(ref cf) = s.chained_factory {
                // Hoist `CheckGlobalEpoch` all the way before `CallDyn(factory)`!
                func.blocks[cf.call_bb.index()].insts.truncate(cf.call_idx);
                func.blocks[cf.get_iter_bb.index()].insts.clear();
                func.blocks[cf.get_iter_bb.index()].terminator = Terminator::Unreachable;
                func.blocks[s.bb.index()].insts.clear();
                func.blocks[s.bb.index()].terminator = Terminator::Unreachable;

                // On fast path: rebuild `LoadGlobal(gen_name) -> CallDyn -> GetIter -> MakeGenerator`
                // with exclusive `use_count == 1` so both stages fuse cleanly!
                let fg_load_bb = fast_bb;
                let fg_call_bb = func.new_block();
                let fg_iter_bb = func.new_block();
                let fg_make_bb = func.new_block();

                let z_raw = func.emit(fg_load_bb, IrType::Int64, IrOp::ConstInt(0));
                func.emit(
                    fg_load_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(acc_i64_loc, z_raw),
                );
                let t_flag = func.emit(fg_load_bb, IrType::Bool, IrOp::ConstBool(true));
                func.emit(
                    fg_load_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(use_i64_loc, t_flag),
                );
                let fg_fn = func.emit(
                    fg_load_bb,
                    IrType::Dyn,
                    IrOp::LoadGlobal(cf.gen_name.clone()),
                );
                let exc_fg = func.emit(fg_load_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fg_load_bb, Terminator::branch(exc_fg, s.exc_bb, fg_call_bb));

                let fg_call = func.emit(
                    fg_call_bb,
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: fg_fn,
                        args: cf.call_args.clone(),
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                let exc_fc = func.emit(fg_call_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fg_call_bb, Terminator::branch(exc_fc, s.exc_bb, fg_iter_bb));

                let fg_it = func.emit(fg_iter_bb, IrType::Dyn, IrOp::GetIter(fg_call));
                let exc_fi = func.emit(fg_iter_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fg_iter_bb, Terminator::branch(exc_fi, s.exc_bb, fg_make_bb));

                let mut fast_gop = inline_gen_op.clone().unwrap_or(IrOp::ConstNone);
                visit_op_uses_mut(&mut fast_gop, |u| {
                    if *u == cf.get_iter_val {
                        *u = fg_it;
                    }
                });
                let fg_gen = func.emit(fg_make_bb, IrType::Dyn, fast_gop);

                // On fallback path: dynamically reload `gen_name`, call, `GetIter`, `MakeGenerator`, then `sum`!
                let fb_g2_bb = func.new_block();
                let fb_c2_bb = func.new_block();
                let fb_i2_bb = func.new_block();
                let fb_gen_fn = func.emit(
                    fallback_bb,
                    IrType::Dyn,
                    IrOp::LoadGlobal(cf.gen_name.clone()),
                );
                let exc_fbg = func.emit(fallback_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fallback_bb, Terminator::branch(exc_fbg, s.exc_bb, fb_g2_bb));

                let fb_gcall = func.emit(
                    fb_g2_bb,
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: fb_gen_fn,
                        args: cf.call_args.clone(),
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                let exc_fbc = func.emit(fb_g2_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fb_g2_bb, Terminator::branch(exc_fbc, s.exc_bb, fb_c2_bb));

                let fb_git = func.emit(fb_c2_bb, IrType::Dyn, IrOp::GetIter(fb_gcall));
                let exc_fbi = func.emit(fb_c2_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fb_c2_bb, Terminator::branch(exc_fbi, s.exc_bb, fb_i2_bb));

                let mut fb_gop = inline_gen_op.clone().unwrap_or(IrOp::ConstNone);
                visit_op_uses_mut(&mut fb_gop, |u| {
                    if *u == cf.get_iter_val {
                        *u = fb_git;
                    }
                });
                let fb_gen_v = func.emit(fb_i2_bb, IrType::Dyn, fb_gop);
                let sum_fn = func.emit(fb_i2_bb, IrType::Dyn, IrOp::LoadGlobal("sum".to_owned()));
                let exc_s = func.emit(fb_i2_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(fb_i2_bb, Terminator::branch(exc_s, s.exc_bb, fb_call_bb));

                (cf.call_bb, fg_make_bb, fg_gen, Some((sum_fn, fb_gen_v)))
            } else {
                let trunc_at = s.inline_gen_idx.unwrap_or(s.call_idx);
                func.blocks[s.bb.index()].insts.truncate(trunc_at);

                let z_raw = func.emit(fast_bb, IrType::Int64, IrOp::ConstInt(0));
                func.emit(fast_bb, IrType::Dyn, IrOp::StoreLocal(acc_i64_loc, z_raw));
                let t_flag = func.emit(fast_bb, IrType::Bool, IrOp::ConstBool(true));
                func.emit(fast_bb, IrType::Dyn, IrOp::StoreLocal(use_i64_loc, t_flag));
                let fast_gen = if let Some(ref gop) = inline_gen_op {
                    func.emit(fast_bb, IrType::Dyn, gop.clone())
                } else {
                    s.gen_arg
                };
                (s.bb, fast_bb, fast_gen, None)
            };

        let ep_ok = func.emit(guard_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
        func.terminate(guard_bb, Terminator::branch(ep_ok, fast_bb, fallback_bb));

        // Fast consumer loop: `it = GetIter(fast_gen); ...`
        let it = func.emit(fast_gen_bb, IrType::Dyn, IrOp::GetIter(fast_gen_val));
        let exc_it = func.emit(fast_gen_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            fast_gen_bb,
            Terminator::branch(exc_it, s.exc_bb, store_iter_bb),
        );

        func.emit(store_iter_bb, IrType::Dyn, IrOp::StoreLocal(iter_loc, it));
        func.terminate(store_iter_bb, Terminator::jump(hdr_bb));

        let ld_it = func.emit(hdr_bb, IrType::Dyn, IrOp::LoadLocal(iter_loc));
        let item = func.emit(hdr_bb, IrType::Dyn, IrOp::IterNext(ld_it));
        let exc_nx = func.emit(hdr_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(hdr_bb, Terminator::branch(exc_nx, s.exc_bb, chk_stop_bb));

        let is_stop = func.emit(chk_stop_bb, IrType::Bool, IrOp::IsStopIter(item));
        func.terminate(chk_stop_bb, Terminator::branch(is_stop, done_bb, body_bb));

        // Fast unboxed `i64` accumulator (overflow-free up to +/- 2^62 since inline int <= 2^47),
        // spilling once to exact `Dyn` / `BigInt` / `float` on overflow or non-int items.
        let use_fast = func.emit(body_bb, IrType::Bool, IrOp::LoadLocal(use_i64_loc));
        func.terminate(
            body_bb,
            Terminator::branch(use_fast, chk_item_bb, dyn_add_bb),
        );

        let is_i = func.emit(chk_item_bb, IrType::Bool, IrOp::IsInt(item));
        func.terminate(chk_item_bb, Terminator::branch(is_i, chk_lo_bb, spill_bb));

        let cur_i64 = func.emit(chk_lo_bb, IrType::Int64, IrOp::LoadLocal(acc_i64_loc));
        let lo_lim = func.emit(chk_lo_bb, IrType::Int64, IrOp::ConstInt(-(1i64 << 62)));
        let ok_lo = func.emit(
            chk_lo_bb,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, cur_i64, lo_lim),
        );
        func.terminate(chk_lo_bb, Terminator::branch(ok_lo, chk_hi_bb, spill_bb));

        let hi_lim = func.emit(chk_hi_bb, IrType::Int64, IrOp::ConstInt(1i64 << 62));
        let ok_hi = func.emit(
            chk_hi_bb,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::LtE, cur_i64, hi_lim),
        );
        func.terminate(chk_hi_bb, Terminator::branch(ok_hi, i64_add_bb, spill_bb));

        let raw_item = func.emit(i64_add_bb, IrType::Int64, IrOp::UnboxInt(item));
        let nxt_i64 = func.emit(i64_add_bb, IrType::Int64, IrOp::IntAdd(cur_i64, raw_item));
        func.emit(
            i64_add_bb,
            IrType::Dyn,
            IrOp::StoreLocal(acc_i64_loc, nxt_i64),
        );
        func.terminate(i64_add_bb, Terminator::jump(hdr_bb));

        let sp_i64 = func.emit(spill_bb, IrType::Int64, IrOp::LoadLocal(acc_i64_loc));
        let sp_box = func.emit(spill_bb, IrType::Dyn, IrOp::BoxInt(sp_i64));
        func.emit(spill_bb, IrType::Dyn, IrOp::StoreLocal(acc_loc, sp_box));
        let f_flag = func.emit(spill_bb, IrType::Bool, IrOp::ConstBool(false));
        func.emit(spill_bb, IrType::Dyn, IrOp::StoreLocal(use_i64_loc, f_flag));
        func.terminate(spill_bb, Terminator::jump(dyn_add_bb));

        let cur_acc = func.emit(dyn_add_bb, IrType::Dyn, IrOp::LoadLocal(acc_loc));
        let nxt_acc = func.emit(
            dyn_add_bb,
            IrType::Dyn,
            IrOp::DynBinOp(BinOpKind::Add, cur_acc, item),
        );
        let exc_add = func.emit(dyn_add_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            dyn_add_bb,
            Terminator::branch(exc_add, s.exc_bb, store_acc_bb),
        );

        func.emit(
            store_acc_bb,
            IrType::Dyn,
            IrOp::StoreLocal(acc_loc, nxt_acc),
        );
        func.terminate(store_acc_bb, Terminator::jump(hdr_bb));

        let fin_use_i64 = func.emit(done_bb, IrType::Bool, IrOp::LoadLocal(use_i64_loc));
        func.terminate(
            done_bb,
            Terminator::branch(fin_use_i64, done_i64_bb, done_dyn_bb),
        );

        let fin_i64 = func.emit(done_i64_bb, IrType::Int64, IrOp::LoadLocal(acc_i64_loc));
        let fin_box = func.emit(done_i64_bb, IrType::Dyn, IrOp::BoxInt(fin_i64));
        func.emit(done_i64_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, fin_box));
        func.terminate(done_i64_bb, Terminator::jump(join_bb));

        let fin_acc = func.emit(done_dyn_bb, IrType::Dyn, IrOp::LoadLocal(acc_loc));
        func.emit(done_dyn_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, fin_acc));
        func.terminate(done_dyn_bb, Terminator::jump(join_bb));

        // Cold fallback: invoke real `sum(...)`.
        let (sum_fn_v, fb_gen_v) = if let Some((sf, fg)) = fb_gen_arg_override {
            (sf, fg)
        } else {
            let sum_fn = func.emit(fallback_bb, IrType::Dyn, IrOp::LoadGlobal("sum".to_owned()));
            let exc_g = func.emit(fallback_bb, IrType::Bool, IrOp::CheckExc);
            func.terminate(fallback_bb, Terminator::branch(exc_g, s.exc_bb, fb_call_bb));
            let fg = if let Some(gop) = inline_gen_op {
                func.emit(fb_call_bb, IrType::Dyn, gop)
            } else {
                s.gen_arg
            };
            (sum_fn, fg)
        };
        let fb_r = func.emit(
            fb_call_bb,
            IrType::Dyn,
            IrOp::CallDyn {
                callee: sum_fn_v,
                args: vec![fb_gen_v],
                kw_names: Vec::new(),
                kw_vals: Vec::new(),
            },
        );
        let exc_c = func.emit(fb_call_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(fb_call_bb, Terminator::branch(exc_c, s.exc_bb, fb_ok_bb));
        func.emit(fb_ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, fb_r));
        func.terminate(fb_ok_bb, Terminator::jump(join_bb));

        func.blocks[join_bb.index()].insts.push(IrInst {
            result: orig_res,
            ty: IrType::Dyn,
            op: IrOp::LoadLocal(res_loc),
        });
        func.terminate(join_bb, Terminator::jump(s.cont_bb));
    }

    // Clear dead `LoadGlobal("sum")` / `LoadGlobal(gen_name)` + trailing `CheckExc`.
    if !clear_globals.is_empty() {
        for bb in &mut func.blocks {
            let pop_exc = bb.insts.len() >= 2
                && clear_globals.contains(&bb.insts[bb.insts.len() - 2].result)
                && matches!(bb.insts[bb.insts.len() - 1].op, IrOp::CheckExc);
            for inst in &mut bb.insts {
                if clear_globals.contains(&inst.result) {
                    inst.op = IrOp::ConstNone;
                }
            }
            if pop_exc
                && let Some(last) = bb.insts.last()
                && let Terminator::Branch {
                    cond,
                    else_bb,
                    else_args,
                    ..
                } = &bb.terminator
                && *cond == last.result
            {
                let target = *else_bb;
                let args = else_args.clone();
                bb.insts.pop();
                bb.terminator = Terminator::Jump(target, args);
            }
        }
    }

    true
}
