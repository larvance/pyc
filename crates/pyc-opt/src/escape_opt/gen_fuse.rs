//! Direct inline fusion of `for x in gen(...)` loops eliminating generator heap frames.

use rustc_hash::FxHashMap;

use pyc_ir::{
    BlockId, CmpKind, FuncId, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId,
};

use crate::passes::visit_op_uses_mut;

use super::gen_parse::{GenFactory, parse_resume_func};

/// Finds and fuses ONE non-escaping generator loop (`GetIter` + `StoreLocal(iter_loc)` +
/// `IterNext` + `IsStopIter`) in `func`, returning `true` if a fusion occurred.
pub(super) fn fuse_one_generator_loop(
    func: &mut IrFunction,
    all_fns: &[IrFunction],
    factories: &FxHashMap<String, GenFactory>,
) -> bool {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut store_counts: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut load_counts: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut defs: FxHashMap<ValueId, (BlockId, usize, IrOp)> = FxHashMap::default();

    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            defs.insert(inst.result, (bb.id, ii, inst.op.clone()));
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
            match inst.op {
                IrOp::StoreLocal(loc, _) => *store_counts.entry(loc).or_insert(0) += 1,
                IrOp::LoadLocal(loc) => *load_counts.entry(loc).or_insert(0) += 1,
                _ => {}
            }
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
        bb.terminator.for_each_succ(|s| {
            if s.index() < n && !preds[s.index()].contains(&bb.id) {
                preds[s.index()].push(bb.id);
            }
        });
    }

    enum GenSource {
        /// Direct inline `MakeGenerator { resume_func, num_slots, init_args }` right before `GetIter`.
        InlineGen {
            make_bb: BlockId,
            make_idx: usize,
            resume_func: FuncId,
            num_slots: u32,
            init_args: Vec<ValueId>,
        },
        /// Global call `CallDyn(LoadGlobal(name), args)` -> `GetIter` guarded by `CheckGlobalEpoch`.
        FactoryCall {
            call_bb: BlockId,
            call_idx: usize,
            call_global_val: ValueId,
            call_exc_bb: BlockId,
            factory: GenFactory,
            call_args: Vec<ValueId>,
        },
    }

    // Match consumer loop pattern (including 1-hop `slot_0 -> slot_1` forwarding and optional
    // `StoreLocal(item_slot, item)` emitted by a previously fused outer generator expression!):
    for bb_idx in 0..func.blocks.len() {
        let bb = &func.blocks[bb_idx];
        let get_iter_bb = bb.id;
        let len = bb.insts.len();
        if len < 2 {
            continue;
        }
        let gi_idx = len - 2;
        let IrOp::GetIter(gen_src) = bb.insts[gi_idx].op else {
            continue;
        };
        if !matches!(bb.insts[len - 1].op, IrOp::CheckExc) {
            continue;
        }
        let it_val = bb.insts[gi_idx].result;
        if use_counts.get(&it_val).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Terminator::Branch {
            cond: gi_cond,
            then_bb: iter_exc_bb,
            else_bb: mut store_bb,
            ..
        } = bb.terminator
        else {
            continue;
        };
        if gi_cond != bb.insts[len - 1].result || preds[store_bb.index()].len() != 1 {
            continue;
        }

        // Follow `store_bb`: either `StoreLocal(iter_loc, it); Jump(hdr_bb)` directly,
        // OR `StoreLocal(s0, it); Jump(copy_bb)` where `copy_bb` is `t = LoadLocal(s0); StoreLocal(iter_loc, t); Jump(hdr_bb)`.
        let sbb0 = &func.blocks[store_bb.index()];
        if sbb0.insts.len() != 1 {
            continue;
        }
        let IrOp::StoreLocal(mut iter_loc, st_v) = sbb0.insts[0].op else {
            continue;
        };
        if st_v != it_val {
            continue;
        }
        let Terminator::Jump(mut hdr_bb, ref jargs0) = sbb0.terminator else {
            continue;
        };
        if !jargs0.is_empty() || hdr_bb == store_bb {
            continue;
        }
        // Check 1-hop forwarding block from fused `<genexpr>` entry (`LoadLocal(slot_0); StoreLocal(slot_1, _); Jump(hdr)`).
        if store_counts.get(&iter_loc).copied().unwrap_or(0) == 1
            && load_counts.get(&iter_loc).copied().unwrap_or(0) == 1
            && preds[hdr_bb.index()].len() == 1
            && func.blocks[hdr_bb.index()].insts.len() == 2
            && let IrOp::LoadLocal(f_src) = func.blocks[hdr_bb.index()].insts[0].op
            && f_src == iter_loc
            && let IrOp::StoreLocal(f_dst, f_val) = func.blocks[hdr_bb.index()].insts[1].op
            && f_val == func.blocks[hdr_bb.index()].insts[0].result
            && let Terminator::Jump(next_hdr, ref jargs1) = func.blocks[hdr_bb.index()].terminator
            && jargs1.is_empty()
            && next_hdr != hdr_bb
        {
            store_bb = hdr_bb;
            iter_loc = f_dst;
            hdr_bb = next_hdr;
        }

        if store_counts.get(&iter_loc).copied().unwrap_or(0) != 1
            || load_counts.get(&iter_loc).copied().unwrap_or(0) != 1
            || !func
                .locals
                .get(iter_loc.index())
                .is_some_and(|d| !d.is_cell && d.ty == IrType::Dyn)
        {
            continue;
        }

        // Check `hdr_bb`:
        //   Form A (3 insts): `ld = LoadLocal(iter_loc); item = IterNext(ld); CheckExc`
        //   Form B (4 insts, from fused `<genexpr>`): `ld = LoadLocal(iter_loc); item = IterNext(ld); StoreLocal(item_slot, item); CheckExc`
        let hbb = &func.blocks[hdr_bb.index()];
        let (item_val, item_slot_opt, h_exc_res) = if hbb.insts.len() == 3
            && let IrOp::LoadLocal(ld_loc) = hbb.insts[0].op
            && ld_loc == iter_loc
            && let IrOp::IterNext(nx_arg) = hbb.insts[1].op
            && nx_arg == hbb.insts[0].result
            && matches!(hbb.insts[2].op, IrOp::CheckExc)
        {
            (hbb.insts[1].result, None, hbb.insts[2].result)
        } else if hbb.insts.len() == 4
            && let IrOp::LoadLocal(ld_loc) = hbb.insts[0].op
            && ld_loc == iter_loc
            && let IrOp::IterNext(nx_arg) = hbb.insts[1].op
            && nx_arg == hbb.insts[0].result
            && let IrOp::StoreLocal(islot, stv) = hbb.insts[2].op
            && stv == hbb.insts[1].result
            && matches!(hbb.insts[3].op, IrOp::CheckExc)
        {
            (hbb.insts[1].result, Some(islot), hbb.insts[3].result)
        } else {
            continue;
        };

        let Terminator::Branch {
            cond: h_cond,
            then_bb: next_exc_bb,
            else_bb: chk_bb,
            ..
        } = hbb.terminator
        else {
            continue;
        };
        if h_cond != h_exc_res || preds[chk_bb.index()].len() != 1 {
            continue;
        }

        // Check `chk_bb`:
        //   Form A (1 inst): `IsStopIter(item_val); Branch(stop, done_bb, body_bb)`
        //   Form B (2 insts): `v = LoadLocal(item_slot); IsStopIter(v); Branch(stop, done_bb, body_bb)`
        let cbb = &func.blocks[chk_bb.index()];
        let (chk_stop_res, done_bb, body_bb) = if item_slot_opt.is_none()
            && cbb.insts.len() == 1
            && let IrOp::IsStopIter(sv) = cbb.insts[0].op
            && sv == item_val
            && let Terminator::Branch {
                cond: c_cond,
                then_bb: d_bb,
                else_bb: b_bb,
                ..
            } = cbb.terminator
            && c_cond == cbb.insts[0].result
        {
            (cbb.insts[0].result, d_bb, b_bb)
        } else if let Some(islot) = item_slot_opt
            && cbb.insts.len() == 2
            && let IrOp::LoadLocal(cl) = cbb.insts[0].op
            && cl == islot
            && let IrOp::IsStopIter(sv) = cbb.insts[1].op
            && sv == cbb.insts[0].result
            && let Terminator::Branch {
                cond: c_cond,
                then_bb: d_bb,
                else_bb: b_bb,
                ..
            } = cbb.terminator
            && c_cond == cbb.insts[1].result
        {
            (cbb.insts[1].result, d_bb, b_bb)
        } else {
            continue;
        };
        let _ = chk_stop_res;

        // Identify `gen_src`! Must have ONLY 1 use (this `GetIter`)!
        if use_counts.get(&gen_src).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some((def_bb, def_idx, def_op)) = defs.get(&gen_src) else {
            continue;
        };
        let gen_source = match def_op {
            IrOp::MakeGenerator {
                resume_func,
                kind: 0,
                num_slots,
                init_args,
                ..
            } if *def_bb == bb.id && *def_idx + 1 == gi_idx => {
                if all_fns
                    .get(resume_func.index())
                    .and_then(parse_resume_func)
                    .is_none()
                {
                    continue;
                }
                GenSource::InlineGen {
                    make_bb: *def_bb,
                    make_idx: *def_idx,
                    resume_func: *resume_func,
                    num_slots: *num_slots,
                    init_args: init_args.clone(),
                }
            }
            IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } if kw_names.is_empty()
                && *def_bb != bb.id
                && preds[bb.id.index()].len() == 1
                && preds[bb.id.index()][0] == *def_bb =>
            {
                let dbb = &func.blocks[def_bb.index()];
                if gi_idx != 0
                    || *def_idx + 2 != dbb.insts.len()
                    || !matches!(dbb.insts[*def_idx + 1].op, IrOp::CheckExc)
                {
                    continue;
                }
                let Terminator::Branch {
                    cond: dc,
                    then_bb: call_exc_bb,
                    else_bb: call_cont,
                    ..
                } = dbb.terminator
                else {
                    continue;
                };
                if dc != dbb.insts[*def_idx + 1].result || call_cont != bb.id {
                    continue;
                }
                let Some((_, _, IrOp::LoadGlobal(gname))) = defs.get(callee) else {
                    continue;
                };
                let Some(factory) = factories.get(gname) else {
                    continue;
                };
                if args.len() != factory.param_count {
                    continue;
                }
                if all_fns
                    .get(factory.resume_func.index())
                    .and_then(parse_resume_func)
                    .is_none()
                {
                    continue;
                }
                GenSource::FactoryCall {
                    call_bb: *def_bb,
                    call_idx: *def_idx,
                    call_global_val: *callee,
                    call_exc_bb,
                    factory: factory.clone(),
                    call_args: args.clone(),
                }
            }
            _ => continue,
        };

        // Found an eligible generator loop! Perform the fusion!
        let _ = iter_exc_bb;
        let (resume_func_id, num_slots, init_args_vals) = match &gen_source {
            GenSource::InlineGen {
                resume_func,
                num_slots,
                init_args,
                ..
            } => (*resume_func, *num_slots, init_args.clone()),
            GenSource::FactoryCall {
                factory, call_args, ..
            } => {
                let mapped: Vec<ValueId> = factory
                    .init_arg_params
                    .iter()
                    .map(|&pi| call_args[pi])
                    .collect();
                (factory.resume_func, factory.num_slots, mapped)
            }
        };
        let resume_fn = &all_fns[resume_func_id.index()];
        let Some(parsed) = parse_resume_func(resume_fn) else {
            continue;
        };

        // Allocate private locals in `func` for generator slots and yielded item.
        let tag = func.locals.len();
        let slot_locals: Vec<LocalId> = (0..num_slots as usize)
            .map(|i| {
                func.new_local(
                    format!("__gen_slot_{tag}_{i}"),
                    IrType::Dyn,
                    None,
                    false,
                    false,
                )
            })
            .collect();
        // If Form B stored `item` into `item_slot`, write yielded values straight into `item_slot`!
        let yield_item_loc = item_slot_opt.unwrap_or_else(|| {
            func.new_local(format!("__gen_item_{tag}"), IrType::Dyn, None, false, false)
        });
        let multi_yield = parsed.resume_states.len() > 1;
        let state_loc = if multi_yield {
            Some(func.new_local(
                format!("__gen_state_{tag}"),
                IrType::Int64,
                None,
                false,
                false,
            ))
        } else {
            None
        };

        let yield_bridge_bb = if item_slot_opt.is_some() {
            // Consumer `body_bb` already reads from `item_slot` directly!
            body_bb
        } else {
            let b = func.new_block();
            let bridged_item = func.emit(b, IrType::Dyn, IrOp::LoadLocal(yield_item_loc));
            func.terminate(b, Terminator::jump(body_bb));
            for b_idx in 0..func.blocks.len() {
                let cur_bid = BlockId(b_idx as u32);
                if cur_bid == chk_bb {
                    continue;
                }
                for inst in &mut func.blocks[b_idx].insts {
                    visit_op_uses_mut(&mut inst.op, |u| {
                        if *u == item_val {
                            *u = bridged_item;
                        }
                    });
                }
                func.blocks[b_idx]
                    .terminator
                    .rewrite_uses(|u| if u == item_val { bridged_item } else { u });
            }
            b
        };

        // Clone `parsed.body_blocks` of `resume_fn` into `func`.
        let mut r_bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
        let mut sorted_body: Vec<BlockId> = parsed.body_blocks.iter().copied().collect();
        sorted_body.sort_by_key(|b| b.0);
        for &rb in &sorted_body {
            r_bb_map.insert(rb, func.new_block());
        }
        let mut r_val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for &rb in &sorted_body {
            for inst in &resume_fn.blocks[rb.index()].insts {
                let nv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                r_val_map.insert(inst.result, nv);
            }
        }
        let map_rv = |v: ValueId| -> ValueId { r_val_map.get(&v).copied().unwrap_or(v) };

        let none_sent_in_block = |out_insts: &mut Vec<IrInst>, caller_next: &mut u32| -> ValueId {
            let nv = ValueId(*caller_next);
            *caller_next = caller_next.saturating_add(1);
            out_insts.push(IrInst {
                result: nv,
                ty: IrType::Dyn,
                op: IrOp::ConstNone,
            });
            nv
        };

        for &rb in &sorted_body {
            let orig_bb = &resume_fn.blocks[rb.index()];
            let new_bb = r_bb_map[&rb];
            let mut out_insts = Vec::with_capacity(orig_bb.insts.len() + 3);
            let mut sent_local_val: Option<ValueId> = None;

            let is_yield_ret = matches!(orig_bb.terminator, Terminator::Return(_))
                && orig_bb.insts.last().is_some_and(
                    |i| matches!(i.op, IrOp::GenSetState(g, st) if g == parsed.gen_param && st > 0),
                );
            let is_exc_ret = matches!(orig_bb.terminator, Terminator::Return(_))
                && orig_bb.insts.last().is_some_and(
                    |i| matches!(i.op, IrOp::GenSetState(g, -1) if g == parsed.gen_param),
                );
            let is_finish_ret = matches!(orig_bb.terminator, Terminator::Return(_))
                && orig_bb.insts.last().is_some_and(
                    |i| matches!(i.op, IrOp::GenFinish(g, _) if g == parsed.gen_param),
                );

            let emit_count = if is_yield_ret || is_exc_ret || is_finish_ret {
                orig_bb.insts.len().saturating_sub(1)
            } else {
                orig_bb.insts.len()
            };

            for inst in &orig_bb.insts[..emit_count] {
                if matches!(inst.op, IrOp::SetLine(_)) {
                    continue;
                }
                let new_res = r_val_map[&inst.result];
                let new_op = match &inst.op {
                    IrOp::GenLoadSlot(g, slot) if *g == parsed.gen_param => {
                        IrOp::LoadLocal(slot_locals[*slot as usize])
                    }
                    IrOp::GenStoreSlot(g, slot, v) if *g == parsed.gen_param => {
                        let mv = if *v == parsed.sent_param {
                            *sent_local_val.get_or_insert_with(|| {
                                none_sent_in_block(&mut out_insts, &mut func.next_value)
                            })
                        } else {
                            map_rv(*v)
                        };
                        IrOp::StoreLocal(slot_locals[*slot as usize], mv)
                    }
                    other => {
                        let mut cloned = other.clone();
                        visit_op_uses_mut(&mut cloned, |u| {
                            if *u == parsed.sent_param {
                                *u = *sent_local_val.get_or_insert_with(|| {
                                    none_sent_in_block(&mut out_insts, &mut func.next_value)
                                });
                            } else {
                                *u = map_rv(*u);
                            }
                        });
                        cloned
                    }
                };
                out_insts.push(IrInst {
                    result: new_res,
                    ty: inst.ty,
                    op: new_op,
                });
            }

            let new_term = match orig_bb.terminator {
                Terminator::Jump(t, _) => Terminator::jump(r_bb_map[&t]),
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                    ..
                } => Terminator::branch(map_rv(cond), r_bb_map[&then_bb], r_bb_map[&else_bb]),
                Terminator::Return(rv) => {
                    if is_yield_ret {
                        let state_id = match orig_bb.insts.last().map(|i| &i.op) {
                            Some(IrOp::GenSetState(_, st)) => *st,
                            _ => 1,
                        };
                        if let Some(sloc) = state_loc {
                            let sv = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            out_insts.push(IrInst {
                                result: sv,
                                ty: IrType::Int64,
                                op: IrOp::ConstInt(state_id),
                            });
                            let st_id = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            out_insts.push(IrInst {
                                result: st_id,
                                ty: IrType::Dyn,
                                op: IrOp::StoreLocal(sloc, sv),
                            });
                        }
                        let yv = if rv == parsed.sent_param {
                            *sent_local_val.get_or_insert_with(|| {
                                none_sent_in_block(&mut out_insts, &mut func.next_value)
                            })
                        } else {
                            map_rv(rv)
                        };
                        let st_y = ValueId(func.next_value);
                        func.next_value = func.next_value.saturating_add(1);
                        out_insts.push(IrInst {
                            result: st_y,
                            ty: IrType::Dyn,
                            op: IrOp::StoreLocal(yield_item_loc, yv),
                        });
                        Terminator::jump(yield_bridge_bb)
                    } else if is_exc_ret {
                        Terminator::jump(next_exc_bb)
                    } else {
                        Terminator::jump(done_bb)
                    }
                }
                Terminator::Unreachable => Terminator::Unreachable,
            };
            func.blocks[new_bb.index()].insts = out_insts;
            func.blocks[new_bb.index()].terminator = new_term;
        }

        let fused_resume_bb = if !multi_yield {
            r_bb_map[&parsed.resume_states[0].1]
        } else {
            let sloc = state_loc.unwrap_or(LocalId(0));
            let disp_entry = func.new_block();
            let cur_st = func.emit(disp_entry, IrType::Int64, IrOp::LoadLocal(sloc));
            let mut cur_disp_bb = disp_entry;
            for (idx_s, &(st_id, target_rb)) in parsed.resume_states.iter().enumerate() {
                let target_cloned = r_bb_map[&target_rb];
                if idx_s + 1 == parsed.resume_states.len() {
                    func.terminate(cur_disp_bb, Terminator::jump(target_cloned));
                } else {
                    let c = func.emit(cur_disp_bb, IrType::Int64, IrOp::ConstInt(st_id));
                    let eq = func.emit(
                        cur_disp_bb,
                        IrType::Bool,
                        IrOp::IntCmp(CmpKind::Eq, cur_st, c),
                    );
                    let next_disp = func.new_block();
                    func.terminate(
                        cur_disp_bb,
                        Terminator::branch(eq, target_cloned, next_disp),
                    );
                    cur_disp_bb = next_disp;
                }
            }
            disp_entry
        };

        let cloned_entry_bb = r_bb_map[&parsed.entry_bb];

        match gen_source {
            GenSource::InlineGen {
                make_bb, make_idx, ..
            } => {
                func.blocks[make_bb.index()].insts.truncate(make_idx);
                for (slot_i, &arg_v) in init_args_vals.iter().enumerate() {
                    func.emit(
                        make_bb,
                        IrType::Dyn,
                        IrOp::StoreLocal(slot_locals[slot_i], arg_v),
                    );
                }
                func.terminate(make_bb, Terminator::jump(cloned_entry_bb));

                func.blocks[hdr_bb.index()].insts.clear();
                func.blocks[hdr_bb.index()].terminator = Terminator::jump(fused_resume_bb);
                func.blocks[store_bb.index()].insts.clear();
                func.blocks[store_bb.index()].terminator = Terminator::Unreachable;
                func.blocks[chk_bb.index()].insts.clear();
                func.blocks[chk_bb.index()].terminator = Terminator::Unreachable;
            }
            GenSource::FactoryCall {
                call_bb,
                call_idx,
                call_global_val,
                call_exc_bb,
                ..
            } => {
                let is_fused_loc = func.new_local(
                    format!("__gen_fused_{tag}"),
                    IrType::Bool,
                    None,
                    false,
                    false,
                );
                let slow_call_bb = func.new_block();
                let slow_hdr_bb = func.new_block();
                let fast_init_bb = func.new_block();

                let orig_call_insts: Vec<IrInst> = func.blocks[call_bb.index()]
                    .insts
                    .drain(call_idx..)
                    .collect();
                let orig_call_term = func.blocks[call_bb.index()].terminator.clone();
                let _ = call_exc_bb;
                let _ = call_global_val;

                func.blocks[slow_call_bb.index()].insts = orig_call_insts;
                func.blocks[slow_call_bb.index()].terminator = orig_call_term;

                let f_false = func.emit(store_bb, IrType::Bool, IrOp::ConstBool(false));
                func.emit(
                    store_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(is_fused_loc, f_false),
                );
                func.terminate(store_bb, Terminator::jump(slow_hdr_bb));

                let orig_hdr_insts = std::mem::take(&mut func.blocks[hdr_bb.index()].insts);
                let orig_hdr_term = func.blocks[hdr_bb.index()].terminator.clone();
                func.blocks[slow_hdr_bb.index()].insts = orig_hdr_insts;
                func.blocks[slow_hdr_bb.index()].terminator = orig_hdr_term;

                if item_slot_opt.is_none() {
                    let slow_yield_bb = func.new_block();
                    func.emit(
                        slow_yield_bb,
                        IrType::Dyn,
                        IrOp::StoreLocal(yield_item_loc, item_val),
                    );
                    func.terminate(slow_yield_bb, Terminator::jump(yield_bridge_bb));
                    func.blocks[chk_bb.index()].terminator = Terminator::branch(
                        func.blocks[chk_bb.index()].insts[0].result,
                        done_bb,
                        slow_yield_bb,
                    );
                }

                let fl = func.emit(hdr_bb, IrType::Bool, IrOp::LoadLocal(is_fused_loc));
                func.terminate(hdr_bb, Terminator::branch(fl, fused_resume_bb, slow_hdr_bb));

                let f_true = func.emit(fast_init_bb, IrType::Bool, IrOp::ConstBool(true));
                func.emit(
                    fast_init_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(is_fused_loc, f_true),
                );
                for (slot_i, &arg_v) in init_args_vals.iter().enumerate() {
                    func.emit(
                        fast_init_bb,
                        IrType::Dyn,
                        IrOp::StoreLocal(slot_locals[slot_i], arg_v),
                    );
                }
                func.terminate(fast_init_bb, Terminator::jump(cloned_entry_bb));

                let ep_ok = func.emit(call_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
                func.terminate(
                    call_bb,
                    Terminator::branch(ep_ok, fast_init_bb, slow_call_bb),
                );
                let _ = get_iter_bb;
            }
        }

        return true;
    }

    false
}
