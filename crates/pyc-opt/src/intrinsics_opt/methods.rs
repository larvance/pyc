//! Zero-`BoundMethod` `GetAttr + CallDyn` -> `CallMethod` fusion and fast `list.append` lowering.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId};

fn is_side_effect_free_arg_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::ConstStr(_)
            | IrOp::ConstBytes(_)
            | IrOp::Copy(_)
            | IrOp::LoadLocal(_)
            | IrOp::BoxInt(_)
            | IrOp::BoxFloat(_)
            | IrOp::BoxBool(_)
            | IrOp::UnboxInt(_)
            | IrOp::UnboxFloat(_)
            | IrOp::UnboxBool(_)
            | IrOp::IntToFloat(_)
            | IrOp::FloatToInt(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntShl(_, _)
            | IrOp::IntShr(_, _)
            | IrOp::IntNeg(_)
            | IrOp::IntInvert(_)
            | IrOp::IntCmp(_, _, _)
            | IrOp::FloatAdd(_, _)
            | IrOp::FloatSub(_, _)
            | IrOp::FloatMul(_, _)
            | IrOp::FloatNeg(_)
            | IrOp::FloatSqrt(_)
            | IrOp::FloatUnaryMath(_, _)
            | IrOp::FloatBinaryMath(_, _, _)
            | IrOp::FloatFma(_, _, _)
            | IrOp::FloatCmp(_, _, _)
            | IrOp::BoolNot(_)
            | IrOp::SetLine(_)
    )
}

fn find_proven_list_locals(func: &IrFunction) -> FxHashSet<LocalId> {
    let mut make_list_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::MakeList(_) => {
                    make_list_vals.insert(inst.result);
                }
                IrOp::Copy(s) if make_list_vals.contains(&s) => {
                    make_list_vals.insert(inst.result);
                }
                _ => {}
            }
        }
    }
    let mut total_stores: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut list_stores: FxHashMap<LocalId, u32> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                *total_stores.entry(loc).or_insert(0) += 1;
                if make_list_vals.contains(&val) {
                    *list_stores.entry(loc).or_insert(0) += 1;
                }
            }
        }
    }
    let mut out = FxHashSet::default();
    for (loc, total) in total_stores {
        if total > 0
            && list_stores.get(&loc).copied().unwrap_or(0) == total
            && func
                .locals
                .get(loc.index())
                .is_some_and(|d| !d.is_cell && d.ty == IrType::Dyn)
        {
            out.insert(loc);
        }
    }
    out
}

pub(super) fn lower_method_calls(func: &mut IrFunction) -> bool {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut defs: FxHashMap<ValueId, IrOp> = FxHashMap::default();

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
        bb.terminator.for_each_succ(|s| {
            if s.index() < n && !preds[s.index()].contains(&bb.id) {
                preds[s.index()].push(bb.id);
            }
        });
    }

    let proven_lists = find_proven_list_locals(func);

    struct MethodSite {
        attr_bb: BlockId,
        attr_inst_idx: usize,
        call_bb: BlockId,
        call_inst_idx: usize,
        obj: ValueId,
        attr: String,
        args: Vec<ValueId>,
        exc_bb: BlockId,
        cont_bb: BlockId,
        line: Option<u32>,
    }

    let mut sites = Vec::new();
    for bb in &func.blocks {
        let len = bb.insts.len();
        if len < 2 {
            continue;
        }
        let attr_idx = len - 2;
        let IrOp::GetAttr(obj, attr) = &bb.insts[attr_idx].op else {
            continue;
        };
        if !matches!(bb.insts[len - 1].op, IrOp::CheckExc) {
            continue;
        }
        let attr_res = bb.insts[attr_idx].result;
        if use_counts.get(&attr_res).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Terminator::Branch {
            cond,
            then_bb: attr_exc_bb,
            then_args,
            else_bb: call_bb,
            else_args,
        } = &bb.terminator
        else {
            continue;
        };
        if *cond != bb.insts[len - 1].result
            || !then_args.is_empty()
            || !else_args.is_empty()
            || *call_bb == bb.id
            || preds[call_bb.index()].len() != 1
        {
            continue;
        }
        // Check `call_bb` has only side-effect-free arg instructions leading to `CallDyn(attr_res, args)`.
        let cbb = &func.blocks[call_bb.index()];
        if !cbb.params.is_empty() {
            continue;
        }
        let mut found_call: Option<(usize, Vec<ValueId>)> = None;
        let mut pure_prefix = true;
        for (ci, cinst) in cbb.insts.iter().enumerate() {
            if let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } = &cinst.op
                && *callee == attr_res
            {
                if kw_names.is_empty() && args.len() <= 7 {
                    found_call = Some((ci, args.clone()));
                }
                break;
            }
            if !is_side_effect_free_arg_op(&cinst.op) {
                pure_prefix = false;
                break;
            }
        }
        let Some((call_idx, args)) = found_call else {
            continue;
        };
        if !pure_prefix {
            continue;
        }
        // Expect `CheckExc` + `Branch(exc, exc_bb, cont_bb)` immediately after `CallDyn`.
        if call_idx + 2 != cbb.insts.len() || !matches!(cbb.insts[call_idx + 1].op, IrOp::CheckExc)
        {
            continue;
        }
        let Terminator::Branch {
            cond: c_cond,
            then_bb: call_exc_bb,
            then_args: c_ta,
            else_bb: cont_bb,
            else_args: c_ea,
        } = &cbb.terminator
        else {
            continue;
        };
        if *c_cond != cbb.insts[call_idx + 1].result
            || *call_exc_bb != *attr_exc_bb
            || !c_ta.is_empty()
            || !c_ea.is_empty()
        {
            continue;
        }

        // Capture last `SetLine` in `attr_bb` for accurate fallback traceback lines.
        let mut last_ln = None;
        for inst in &bb.insts[..attr_idx] {
            if let IrOp::SetLine(ln) = inst.op {
                last_ln = Some(ln);
            }
        }

        sites.push(MethodSite {
            attr_bb: bb.id,
            attr_inst_idx: attr_idx,
            call_bb: *call_bb,
            call_inst_idx: call_idx,
            obj: *obj,
            attr: attr.clone(),
            args,
            exc_bb: *attr_exc_bb,
            cont_bb: *cont_bb,
            line: last_ln,
        });
    }

    if sites.is_empty() {
        return false;
    }

    let mut changed = false;
    for site in sites {
        if site.attr == "append" && site.args.len() == 1 {
            let is_known_list = matches!(defs.get(&site.obj), Some(IrOp::MakeList(_)))
                || matches!(
                    defs.get(&site.obj),
                    Some(IrOp::LoadLocal(loc)) if proven_lists.contains(loc)
                );
            let orig_call_res = func.blocks[site.call_bb.index()].insts[site.call_inst_idx].result;

            // Remove `GetAttr` + `CheckExc` from `attr_bb`, jumping straight into `call_bb`.
            func.blocks[site.attr_bb.index()]
                .insts
                .truncate(site.attr_inst_idx);
            func.blocks[site.attr_bb.index()].terminator = Terminator::jump(site.call_bb);

            if is_known_list {
                // Direct `IrOp::ListAppend(obj, item)` — zero `GetAttr`, zero `BoundMethod`, zero `CheckExc`!
                let cbb = &mut func.blocks[site.call_bb.index()];
                cbb.insts.truncate(site.call_inst_idx);
                cbb.insts.push(IrInst {
                    result: orig_call_res,
                    ty: IrType::Dyn,
                    op: IrOp::ListAppend(site.obj, site.args[0]),
                });
                cbb.terminator = Terminator::jump(site.cont_bb);
            } else {
                // Fast `TryListAppend(obj, item)` with cold dynamic fallback for custom `.append(...)`.
                let res_tag = func.locals.len();
                let res_loc = func.new_local(
                    format!("__append_res_{res_tag}"),
                    IrType::Dyn,
                    None,
                    false,
                    false,
                );
                let fast_ok_bb = func.new_block();
                let slow_bb = func.new_block();
                let slow_call_bb = func.new_block();
                let slow_ok_bb = func.new_block();
                let join_bb = func.new_block();

                func.blocks[site.call_bb.index()]
                    .insts
                    .truncate(site.call_inst_idx);
                let ok = func.emit(
                    site.call_bb,
                    IrType::Bool,
                    IrOp::TryListAppend(site.obj, site.args[0]),
                );
                func.terminate(site.call_bb, Terminator::branch(ok, fast_ok_bb, slow_bb));

                let none_v = func.emit(fast_ok_bb, IrType::Dyn, IrOp::ConstNone);
                func.emit(fast_ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, none_v));
                func.terminate(fast_ok_bb, Terminator::jump(join_bb));

                if let Some(ln) = site.line {
                    func.emit(slow_bb, IrType::Dyn, IrOp::SetLine(ln));
                }
                let m = func.emit(
                    slow_bb,
                    IrType::Dyn,
                    IrOp::GetAttr(site.obj, "append".to_owned()),
                );
                let exc1 = func.emit(slow_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(slow_bb, Terminator::branch(exc1, site.exc_bb, slow_call_bb));

                let sr = func.emit(
                    slow_call_bb,
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: m,
                        args: vec![site.args[0]],
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                let exc2 = func.emit(slow_call_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(
                    slow_call_bb,
                    Terminator::branch(exc2, site.exc_bb, slow_ok_bb),
                );
                func.emit(slow_ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, sr));
                func.terminate(slow_ok_bb, Terminator::jump(join_bb));

                func.blocks[join_bb.index()].insts.push(IrInst {
                    result: orig_call_res,
                    ty: IrType::Dyn,
                    op: IrOp::LoadLocal(res_loc),
                });
                func.terminate(join_bb, Terminator::jump(site.cont_bb));
            }
            changed = true;
        } else {
            // General zero-`BoundMethod` 4-way PIC `CallMethod`!
            func.blocks[site.attr_bb.index()]
                .insts
                .truncate(site.attr_inst_idx);
            func.blocks[site.attr_bb.index()].terminator = Terminator::jump(site.call_bb);
            func.blocks[site.call_bb.index()].insts[site.call_inst_idx].op = IrOp::CallMethod {
                obj: site.obj,
                attr: site.attr,
                args: site.args,
                ic_slot: 0,
            };
            changed = true;
        }
    }

    changed
}

// =========================================================================
// 3. Compiled 4-Way PIC Polymorphic Method Devirtualization & Inlining
// =========================================================================
