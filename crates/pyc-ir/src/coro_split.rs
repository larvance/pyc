//! Phase 8 SSA Coroutine & Generator State-Machine Splitting Pass (`coro_split`).
//!
//! Transforms any generator, lazy generator expression, or `async def` coroutine [`IrFunction`]
//! containing [`IrOp::GenSuspend`] points into a pure-SSA resumable state-machine step function
//! `(gen_obj: Dyn, sent_val: Dyn) -> Dyn` backed by heap-allocated `PyGenState::slots`.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{BlockId, CmpKind, FuncId, IrFunction, IrInst, IrOp, IrType, Terminator, ValueId};

/// Result of splitting a generator/coroutine body into a resumable step function.
#[derive(Debug)]
pub struct SplitCoroutine {
    pub resume_fn: IrFunction,
    /// Total number of `PyVal` state slots required on the heap generator object
    /// (`param_slots + local_slots + spilled_ssa_slots`), with `init_args` placed at `0..param_count`.
    pub num_slots: u32,
}

/// Transforms `body_fn` (which may contain `IrOp::GenSuspend` instructions and normal locals)
/// into a valid, SSA-verified resumable step function `resume_fn(gen: Dyn, sent: Dyn) -> Dyn`.
pub fn split_coroutine(
    mut body_fn: IrFunction,
    resume_fn_id: FuncId,
    orig_unwind_bb: BlockId,
) -> SplitCoroutine {
    let orig_param_count = u32::try_from(body_fn.param_types.len()).unwrap_or(0);
    let orig_free_count = body_fn.free_var_count;
    let init_slot_base = orig_param_count.saturating_add(orig_free_count);
    let local_count = u32::try_from(body_fn.locals.len()).unwrap_or(0);
    let mut next_slot = init_slot_base.saturating_add(local_count);

    // Reserve two special ValueIds for `resume_fn`'s entry parameters `(gen_val, sent_val)`.
    let gen_val = ValueId(body_fn.next_value);
    body_fn.next_value = body_fn.next_value.saturating_add(1);
    let sent_val = ValueId(body_fn.next_value);
    body_fn.next_value = body_fn.next_value.saturating_add(1);

    // 1. Rewrite `Param(i)`, `LoadClosureEnv(i)`, `LoadLocal(loc)`, and `StoreLocal(loc, v)`
    //    to use generator heap slots (`0..param_count` for params, `param_count..param_count+free_count`
    //    for captured closure cells, and `init_slot_base..` for locals).
    for bb in &mut body_fn.blocks {
        for inst in &mut bb.insts {
            match inst.op {
                IrOp::Param(idx) => {
                    inst.op = IrOp::GenLoadSlot(gen_val, idx);
                }
                IrOp::LoadClosureEnv(idx) => {
                    inst.op = IrOp::GenLoadSlot(gen_val, orig_param_count.saturating_add(idx));
                }
                IrOp::LoadLocal(loc) => {
                    inst.op = IrOp::GenLoadSlot(gen_val, init_slot_base.saturating_add(loc.0));
                }
                IrOp::StoreLocal(loc, v) => {
                    inst.op = IrOp::GenStoreSlot(gen_val, init_slot_base.saturating_add(loc.0), v);
                }
                _ => {}
            }
        }
    }

    // 2. Rewrite normal `Terminator::Return(rv)` (and `orig_unwind_bb`) BEFORE inserting suspend returns!
    for bb_idx in 0..body_fn.blocks.len() {
        let bid = BlockId(u32::try_from(bb_idx).unwrap_or(u32::MAX));
        if let Terminator::Return(rv) = body_fn.blocks[bb_idx].terminator {
            if bid == orig_unwind_bb {
                // Uncaught exception exiting generator: mark exhausted (`state = -1`) without overwriting `pending_exc`.
                let set_st = ValueId(body_fn.next_value);
                body_fn.next_value = body_fn.next_value.saturating_add(1);
                body_fn.blocks[bb_idx].insts.push(IrInst {
                    result: set_st,
                    ty: IrType::Dyn,
                    op: IrOp::GenSetState(gen_val, -1),
                });
            } else {
                // Normal `return rv` from generator/coroutine: record return value & mark exhausted!
                let fin_v = ValueId(body_fn.next_value);
                body_fn.next_value = body_fn.next_value.saturating_add(1);
                body_fn.blocks[bb_idx].insts.push(IrInst {
                    result: fin_v,
                    ty: IrType::Dyn,
                    op: IrOp::GenFinish(gen_val, rv),
                });
                body_fn.blocks[bb_idx].terminator = Terminator::Return(fin_v);
            }
        }
    }

    // 3. Split every basic block at every `IrOp::GenSuspend { value, exc_target }`!
    //    `resume_targets` maps `(state_id >= 1) -> resume_bb_id`.
    let mut resume_targets: Vec<(i64, BlockId)> = Vec::new();
    let mut bb_cursor = 0usize;
    while bb_cursor < body_fn.blocks.len() {
        let suspend_pos = body_fn.blocks[bb_cursor]
            .insts
            .iter()
            .position(|inst| matches!(inst.op, IrOp::GenSuspend { .. }));

        let Some(pos) = suspend_pos else {
            bb_cursor += 1;
            continue;
        };

        let tail_insts = body_fn.blocks[bb_cursor].insts.split_off(pos + 1);
        let suspend_inst = body_fn.blocks[bb_cursor].insts.pop();
        let orig_term = std::mem::replace(
            &mut body_fn.blocks[bb_cursor].terminator,
            Terminator::Unreachable,
        );

        let Some(IrInst {
            result: suspend_res,
            op:
                IrOp::GenSuspend {
                    value,
                    exc_target,
                    is_await,
                },
            ..
        }) = suspend_inst
        else {
            bb_cursor += 1;
            continue;
        };

        let k = i64::try_from(resume_targets.len() + 1).unwrap_or(1);
        let state_id = (k << 1) | i64::from(is_await);
        let resume_bb = body_fn.new_block();
        let cont_bb = body_fn.new_block();
        resume_targets.push((state_id, resume_bb));

        // Before block: save next resume state & return the yielded value!
        let set_st = ValueId(body_fn.next_value);
        body_fn.next_value = body_fn.next_value.saturating_add(1);
        body_fn.blocks[bb_cursor].insts.push(IrInst {
            result: set_st,
            ty: IrType::Dyn,
            op: IrOp::GenSetState(gen_val, state_id),
        });
        body_fn.blocks[bb_cursor].terminator = Terminator::Return(value);

        // Resume block: check if `.throw()` / `.close()` injected an exception -> jump to `exc_target`!
        let has_exc = ValueId(body_fn.next_value);
        body_fn.next_value = body_fn.next_value.saturating_add(1);
        body_fn.blocks[resume_bb.index()].insts.push(IrInst {
            result: has_exc,
            ty: IrType::Bool,
            op: IrOp::CheckExc,
        });
        body_fn.blocks[resume_bb.index()].terminator = Terminator::Branch {
            cond: has_exc,
            then_bb: exc_target,
            else_bb: cont_bb,
        };

        // Continuation block: bind `suspend_res = Copy(sent_val)` and execute remaining instructions!
        body_fn.blocks[cont_bb.index()].insts.push(IrInst {
            result: suspend_res,
            ty: IrType::Dyn,
            op: IrOp::Copy(sent_val),
        });
        body_fn.blocks[cont_bb.index()].insts.extend(tail_insts);
        body_fn.blocks[cont_bb.index()].terminator = orig_term;

        bb_cursor += 1;
    }

    // 4. Spill EVERY cross-block SSA ValueId (other than `gen_val` / `sent_val`) into generator slots
    //    so that jumping directly from `dispatch_bb` into ANY `resume_bb[k]` satisfies strict SSA dominance!
    let mut def_block: FxHashMap<ValueId, (usize, IrType)> = FxHashMap::default();
    for (bidx, bb) in body_fn.blocks.iter().enumerate() {
        for inst in &bb.insts {
            def_block.insert(inst.result, (bidx, inst.ty));
        }
    }

    let mut cross_block_vals: FxHashSet<ValueId> = FxHashSet::default();
    for (bidx, bb) in body_fn.blocks.iter().enumerate() {
        let mut check_use = |v: ValueId| {
            if v == gen_val || v == sent_val {
                return;
            }
            if let Some(&(db, _)) = def_block.get(&v)
                && db != bidx
            {
                cross_block_vals.insert(v);
            }
        };
        for inst in &bb.insts {
            visit_op_vals(&inst.op, &mut check_use);
        }
        match bb.terminator {
            Terminator::Branch { cond, .. } => check_use(cond),
            Terminator::Return(rv) => check_use(rv),
            Terminator::Jump(_) | Terminator::Unreachable => {}
        }
    }

    if !cross_block_vals.is_empty() {
        let mut spill_slot: FxHashMap<ValueId, (u32, IrType)> = FxHashMap::default();
        let mut sorted_vals: Vec<ValueId> = cross_block_vals.into_iter().collect();
        sorted_vals.sort_by_key(|v| v.0);
        for v in sorted_vals {
            let ty = def_block.get(&v).map_or(IrType::Dyn, |&(_, t)| t);
            spill_slot.insert(v, (next_slot, ty));
            next_slot = next_slot.saturating_add(1);
        }

        // Insert stores right after each spilled value's definition.
        for bb in &mut body_fn.blocks {
            let old_insts = std::mem::take(&mut bb.insts);
            let mut new_insts = Vec::with_capacity(old_insts.len());
            for inst in old_insts {
                let res = inst.result;
                new_insts.push(inst);
                if let Some(&(slot, ty)) = spill_slot.get(&res) {
                    let dyn_val = match ty {
                        IrType::Dyn => res,
                        IrType::Int64 => {
                            let b = ValueId(body_fn.next_value);
                            body_fn.next_value = body_fn.next_value.saturating_add(1);
                            new_insts.push(IrInst {
                                result: b,
                                ty: IrType::Dyn,
                                op: IrOp::BoxInt(res),
                            });
                            b
                        }
                        IrType::Float64 => {
                            let b = ValueId(body_fn.next_value);
                            body_fn.next_value = body_fn.next_value.saturating_add(1);
                            new_insts.push(IrInst {
                                result: b,
                                ty: IrType::Dyn,
                                op: IrOp::BoxFloat(res),
                            });
                            b
                        }
                        IrType::Bool => {
                            let b = ValueId(body_fn.next_value);
                            body_fn.next_value = body_fn.next_value.saturating_add(1);
                            new_insts.push(IrInst {
                                result: b,
                                ty: IrType::Dyn,
                                op: IrOp::BoxBool(res),
                            });
                            b
                        }
                    };
                    let st = ValueId(body_fn.next_value);
                    body_fn.next_value = body_fn.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: st,
                        ty: IrType::Dyn,
                        op: IrOp::GenStoreSlot(gen_val, slot, dyn_val),
                    });
                }
            }
            bb.insts = new_insts;
        }

        // Reload spilled values at the start of every block that uses them (outside their def block).
        for (bidx, bb) in body_fn.blocks.iter_mut().enumerate() {
            let mut needed: Vec<ValueId> = Vec::new();
            let mut record = |v: ValueId| {
                if spill_slot.contains_key(&v)
                    && def_block.get(&v).is_some_and(|&(db, _)| db != bidx)
                    && !needed.contains(&v)
                {
                    needed.push(v);
                }
            };
            for inst in &bb.insts {
                visit_op_vals(&inst.op, &mut record);
            }
            match bb.terminator {
                Terminator::Branch { cond, .. } => record(cond),
                Terminator::Return(rv) => record(rv),
                Terminator::Jump(_) | Terminator::Unreachable => {}
            }
            if needed.is_empty() {
                continue;
            }

            let mut remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            let mut preload = Vec::with_capacity(needed.len() * 2);
            for orig_v in needed {
                let (slot, ty) = spill_slot[&orig_v];
                let loaded = ValueId(body_fn.next_value);
                body_fn.next_value = body_fn.next_value.saturating_add(1);
                preload.push(IrInst {
                    result: loaded,
                    ty: IrType::Dyn,
                    op: IrOp::GenLoadSlot(gen_val, slot),
                });
                let typed = match ty {
                    IrType::Dyn => loaded,
                    IrType::Int64 => {
                        let u = ValueId(body_fn.next_value);
                        body_fn.next_value = body_fn.next_value.saturating_add(1);
                        preload.push(IrInst {
                            result: u,
                            ty: IrType::Int64,
                            op: IrOp::UnboxInt(loaded),
                        });
                        u
                    }
                    IrType::Float64 => {
                        let u = ValueId(body_fn.next_value);
                        body_fn.next_value = body_fn.next_value.saturating_add(1);
                        preload.push(IrInst {
                            result: u,
                            ty: IrType::Float64,
                            op: IrOp::UnboxFloat(loaded),
                        });
                        u
                    }
                    IrType::Bool => {
                        let u = ValueId(body_fn.next_value);
                        body_fn.next_value = body_fn.next_value.saturating_add(1);
                        preload.push(IrInst {
                            result: u,
                            ty: IrType::Bool,
                            op: IrOp::UnboxBool(loaded),
                        });
                        u
                    }
                };
                remap.insert(orig_v, typed);
            }

            for inst in &mut bb.insts {
                rewrite_op_vals(&mut inst.op, |v| {
                    if let Some(&r) = remap.get(v) {
                        *v = r;
                    }
                });
            }
            match &mut bb.terminator {
                Terminator::Branch { cond, .. } => {
                    if let Some(&r) = remap.get(cond) {
                        *cond = r;
                    }
                }
                Terminator::Return(rv) => {
                    if let Some(&r) = remap.get(rv) {
                        *rv = r;
                    }
                }
                Terminator::Jump(_) | Terminator::Unreachable => {}
            }

            preload.append(&mut bb.insts);
            bb.insts = preload;
        }
    }

    // 5. Build new `resume_fn` with block `0` = state dispatcher + shifted body blocks!
    let mut resume_fn = IrFunction {
        id: resume_fn_id,
        name: format!("{}$resume", body_fn.name),
        param_types: vec![IrType::Dyn, IrType::Dyn],
        param_names: vec!["__gen__".to_owned(), "__sent__".to_owned()],
        annotated_return: None,
        builtin_coercions: body_fn.builtin_coercions,
        return_type: IrType::Dyn,
        free_var_count: 0,
        kwonly_count: 0,
        has_vararg: false,
        has_kwarg: false,
        is_specialized: false,
        deopt_fallback: None,
        global_name: None,
        is_pure: false,
        source_line: body_fn.source_line,
        frame_layout: body_fn.frame_layout,
        no_inline: body_fn.no_inline,
        branch_weights: Vec::new(),
        locals: Vec::new(),
        blocks: Vec::new(),
        next_value: body_fn.next_value,
    };

    // Reserve block 0 (dispatch entry).
    let dispatch_bb = resume_fn.new_block();
    // Append all shifted body blocks starting at BlockId(1)!
    let shift = 1u32;
    let orig_entry_shifted = BlockId(shift);
    for mut bb in body_fn.blocks {
        bb.id = BlockId(bb.id.0 + shift);
        match &mut bb.terminator {
            Terminator::Jump(t) => t.0 += shift,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                then_bb.0 += shift;
                else_bb.0 += shift;
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
        resume_fn.blocks.push(bb);
    }

    // Exhausted fallback block: returns `GenFinish(gen_val, None)` (STOP_ITER).
    let exhausted_bb = resume_fn.new_block();
    let none_v = resume_fn.emit(exhausted_bb, IrType::Dyn, IrOp::ConstNone);
    let stop_v = resume_fn.emit(exhausted_bb, IrType::Dyn, IrOp::GenFinish(gen_val, none_v));
    resume_fn.terminate(exhausted_bb, Terminator::Return(stop_v));

    // Populate dispatch chain in block 0!
    resume_fn.blocks[dispatch_bb.index()].insts.push(IrInst {
        result: gen_val,
        ty: IrType::Dyn,
        op: IrOp::Param(0),
    });
    resume_fn.blocks[dispatch_bb.index()].insts.push(IrInst {
        result: sent_val,
        ty: IrType::Dyn,
        op: IrOp::Param(1),
    });
    let cur_state = resume_fn.emit(dispatch_bb, IrType::Int64, IrOp::GenGetState(gen_val));

    // Dispatch table: `0 -> orig_entry_shifted`, `1..=N -> resume_targets`!
    let mut cases: Vec<(i64, BlockId)> = Vec::with_capacity(resume_targets.len() + 1);
    cases.push((0, orig_entry_shifted));
    for (st, bid) in resume_targets {
        cases.push((st, BlockId(bid.0 + shift)));
    }

    let mut cur_check_bb = dispatch_bb;
    for (idx, &(state_num, target_bb)) in cases.iter().enumerate() {
        let state_const = resume_fn.emit(cur_check_bb, IrType::Int64, IrOp::ConstInt(state_num));
        let eq = resume_fn.emit(
            cur_check_bb,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::Eq, cur_state, state_const),
        );
        let next_check_bb = if idx + 1 < cases.len() {
            resume_fn.new_block()
        } else {
            exhausted_bb
        };
        resume_fn.terminate(
            cur_check_bb,
            Terminator::Branch {
                cond: eq,
                then_bb: target_bb,
                else_bb: next_check_bb,
            },
        );
        cur_check_bb = next_check_bb;
    }

    SplitCoroutine {
        resume_fn,
        num_slots: next_slot,
    }
}

fn visit_op_vals(op: &IrOp, f: &mut impl FnMut(ValueId)) {
    match op {
        IrOp::ConstInt(_)
        | IrOp::ConstFloat(_)
        | IrOp::ConstBool(_)
        | IrOp::ConstNone
        | IrOp::ConstBigInt(_)
        | IrOp::ConstStr(_)
        | IrOp::ConstBytes(_)
        | IrOp::ConstComplex(_)
        | IrOp::Param(_)
        | IrOp::LoadLocal(_)
        | IrOp::LoadGlobal(_)
        | IrOp::DelGlobal(_)
        | IrOp::ImportModule(_)
        | IrOp::LoadClosureEnv(_)
        | IrOp::CheckExc
        | IrOp::GetExc
        | IrOp::ClearExc
        | IrOp::PopHandledExc
        | IrOp::LastStopValue
        | IrOp::SetLine(_)
        | IrOp::SumInit
        | IrOp::CheckGlobalEpoch
        | IrOp::CheckTypeEpoch
        | IrOp::PgoInit(_) => {}

        IrOp::PinBuffer { container, .. }
        | IrOp::BufAllocF64(container)
        | IrOp::IsInt(container)
        | IrOp::IsFloat(container)
        | IrOp::IsBool(container)
        | IrOp::PgoRecordParam { val: container, .. }
        | IrOp::PgoRecordBranch {
            taken: container, ..
        }
        | IrOp::PgoRecordCall {
            callee: container, ..
        } => f(*container),
        IrOp::ValEqBits(a, b)
        | IrOp::FusedDotF64(a, b)
        | IrOp::BufLoadBool(a, b)
        | IrOp::BufLoadI64(a, b)
        | IrOp::BufLoadF64(a, b)
        | IrOp::BufLoadU8(a, b) => {
            f(*a);
            f(*b);
        }
        IrOp::FusedBufEval { a, b, c, .. }
        | IrOp::BufStoreBool(a, b, c)
        | IrOp::BufStoreI64(a, b, c)
        | IrOp::BufStoreF64(a, b, c)
        | IrOp::BufStoreU8(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }

        IrOp::Copy(a)
        | IrOp::BoxInt(a)
        | IrOp::UnboxInt(a)
        | IrOp::BoxFloat(a)
        | IrOp::UnboxFloat(a)
        | IrOp::BoxBool(a)
        | IrOp::UnboxBool(a)
        | IrOp::IntToFloat(a)
        | IrOp::IntNeg(a)
        | IrOp::IntInvert(a)
        | IrOp::FloatNeg(a)
        | IrOp::FloatSqrt(a)
        | IrOp::BoolNot(a)
        | IrOp::DynUnaryOp(_, a)
        | IrOp::DynTruthy(a)
        | IrOp::StoreLocal(_, a)
        | IrOp::StoreGlobal(_, a)
        | IrOp::MakeCell(a)
        | IrOp::LoadCell(a)
        | IrOp::SeqLen(a)
        | IrOp::UnpackGet(a, _)
        | IrOp::UnpackSlice(a, _, _)
        | IrOp::IsSequence(a)
        | IrOp::IsMapping(a)
        | IrOp::GetIter(a)
        | IrOp::IterNext(a)
        | IrOp::IsStopIter(a)
        | IrOp::GetAttr(a, _)
        | IrOp::DelAttr(a, _)
        | IrOp::ImportFromAttr(a, _)
        | IrOp::ImportStar(a)
        | IrOp::PushHandledExc(a)
        | IrOp::FrameSetLocal(_, a)
        | IrOp::GenGetState(a)
        | IrOp::GenSetState(a, _)
        | IrOp::GenLoadSlot(a, _)
        | IrOp::GetAwaitable(a)
        | IrOp::SumFinish(a)
        | IrOp::GenSuspend { value: a, .. } => f(*a),

        IrOp::IntAdd(a, b)
        | IrOp::IntSub(a, b)
        | IrOp::IntMul(a, b)
        | IrOp::CheckedIntAdd(a, b)
        | IrOp::CheckedIntSub(a, b)
        | IrOp::CheckedIntMul(a, b)
        | IrOp::SumAddI64(a, b)
        | IrOp::SumAddDyn(a, b)
        | IrOp::IntFloorDiv(a, b)
        | IrOp::IntMod(a, b)
        | IrOp::IntBitAnd(a, b)
        | IrOp::IntBitOr(a, b)
        | IrOp::IntBitXor(a, b)
        | IrOp::IntShl(a, b)
        | IrOp::IntShr(a, b)
        | IrOp::IntCmp(_, a, b)
        | IrOp::FloatAdd(a, b)
        | IrOp::FloatSub(a, b)
        | IrOp::FloatMul(a, b)
        | IrOp::FloatDiv(a, b)
        | IrOp::FloatCmp(_, a, b)
        | IrOp::DynBinOp(_, a, b)
        | IrOp::DynInplaceBinOp(_, a, b)
        | IrOp::DynCmp(_, a, b)
        | IrOp::StoreCell(a, b)
        | IrOp::ListAppend(a, b)
        | IrOp::ListExtend(a, b)
        | IrOp::SetAdd(a, b)
        | IrOp::SetUpdate(a, b)
        | IrOp::DictUpdate(a, b)
        | IrOp::GetItem(a, b)
        | IrOp::DelItem(a, b)
        | IrOp::SetAttr(a, _, b)
        | IrOp::RaiseFrom(a, b)
        | IrOp::ExcMatches(a, b)
        | IrOp::ExcGroupSplit(a, b)
        | IrOp::GenStoreSlot(a, _, b)
        | IrOp::GenFinish(a, b)
        | IrOp::SubIterSend(a, b) => {
            f(*a);
            f(*b);
        }

        IrOp::DictSet(a, b, c)
        | IrOp::SetItem(a, b, c)
        | IrOp::MakeSlice(a, b, c)
        | IrOp::CallDynEx {
            callee: a,
            args_list: b,
            kwargs_dict: c,
        } => {
            f(*a);
            f(*b);
            f(*c);
        }

        IrOp::FormatValue { value, spec, .. } => {
            f(*value);
            f(*spec);
        }

        IrOp::Raise(opt) | IrOp::AssertFail(opt) => {
            if let Some(v) = opt {
                f(*v);
            }
        }

        IrOp::MakeList(vs)
        | IrOp::MakeTuple(vs)
        | IrOp::MakeSet(vs)
        | IrOp::StrConcat(vs)
        | IrOp::CallDirect { args: vs, .. }
        | IrOp::CallNative { args: vs, .. }
        | IrOp::MakeGenerator { init_args: vs, .. } => {
            for &v in vs {
                f(v);
            }
        }

        IrOp::MakeDict(pairs) => {
            for &(k, v) in pairs {
                f(k);
                f(v);
            }
        }

        IrOp::MakeFunc {
            captures,
            defaults,
            kw_defaults,
            ..
        } => {
            for &v in captures {
                f(v);
            }
            for &v in defaults {
                f(v);
            }
            for &(_, v) in kw_defaults {
                f(v);
            }
        }

        IrOp::CallDyn {
            callee,
            args,
            kw_vals,
            ..
        } => {
            f(*callee);
            for &v in args {
                f(v);
            }
            for &v in kw_vals {
                f(v);
            }
        }

        IrOp::PrepareClass {
            bases, keywords, ..
        } => {
            for &b in bases {
                f(b);
            }
            for &(_, kv) in keywords {
                f(kv);
            }
        }

        IrOp::MakeClass {
            bases,
            dict,
            keywords,
            ..
        } => {
            for &b in bases {
                f(b);
            }
            f(*dict);
            for &(_, kv) in keywords {
                f(kv);
            }
        }
    }
}

fn rewrite_op_vals(op: &mut IrOp, mut f: impl FnMut(&mut ValueId)) {
    match op {
        IrOp::ConstInt(_)
        | IrOp::ConstFloat(_)
        | IrOp::ConstBool(_)
        | IrOp::ConstNone
        | IrOp::ConstBigInt(_)
        | IrOp::ConstStr(_)
        | IrOp::ConstBytes(_)
        | IrOp::ConstComplex(_)
        | IrOp::Param(_)
        | IrOp::LoadLocal(_)
        | IrOp::LoadGlobal(_)
        | IrOp::DelGlobal(_)
        | IrOp::ImportModule(_)
        | IrOp::LoadClosureEnv(_)
        | IrOp::CheckExc
        | IrOp::GetExc
        | IrOp::ClearExc
        | IrOp::PopHandledExc
        | IrOp::LastStopValue
        | IrOp::SetLine(_)
        | IrOp::SumInit
        | IrOp::CheckGlobalEpoch
        | IrOp::CheckTypeEpoch
        | IrOp::PgoInit(_) => {}

        IrOp::PinBuffer { container, .. }
        | IrOp::BufAllocF64(container)
        | IrOp::IsInt(container)
        | IrOp::IsFloat(container)
        | IrOp::IsBool(container)
        | IrOp::PgoRecordParam { val: container, .. }
        | IrOp::PgoRecordBranch {
            taken: container, ..
        }
        | IrOp::PgoRecordCall {
            callee: container, ..
        } => f(container),
        IrOp::ValEqBits(a, b)
        | IrOp::FusedDotF64(a, b)
        | IrOp::BufLoadBool(a, b)
        | IrOp::BufLoadI64(a, b)
        | IrOp::BufLoadF64(a, b)
        | IrOp::BufLoadU8(a, b) => {
            f(a);
            f(b);
        }
        IrOp::FusedBufEval { a, b, c, .. }
        | IrOp::BufStoreBool(a, b, c)
        | IrOp::BufStoreI64(a, b, c)
        | IrOp::BufStoreF64(a, b, c)
        | IrOp::BufStoreU8(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }

        IrOp::Copy(a)
        | IrOp::BoxInt(a)
        | IrOp::UnboxInt(a)
        | IrOp::BoxFloat(a)
        | IrOp::UnboxFloat(a)
        | IrOp::BoxBool(a)
        | IrOp::UnboxBool(a)
        | IrOp::IntToFloat(a)
        | IrOp::IntNeg(a)
        | IrOp::IntInvert(a)
        | IrOp::FloatNeg(a)
        | IrOp::FloatSqrt(a)
        | IrOp::BoolNot(a)
        | IrOp::DynUnaryOp(_, a)
        | IrOp::DynTruthy(a)
        | IrOp::StoreLocal(_, a)
        | IrOp::StoreGlobal(_, a)
        | IrOp::MakeCell(a)
        | IrOp::LoadCell(a)
        | IrOp::SeqLen(a)
        | IrOp::UnpackGet(a, _)
        | IrOp::UnpackSlice(a, _, _)
        | IrOp::IsSequence(a)
        | IrOp::IsMapping(a)
        | IrOp::GetIter(a)
        | IrOp::IterNext(a)
        | IrOp::IsStopIter(a)
        | IrOp::GetAttr(a, _)
        | IrOp::DelAttr(a, _)
        | IrOp::ImportFromAttr(a, _)
        | IrOp::ImportStar(a)
        | IrOp::PushHandledExc(a)
        | IrOp::FrameSetLocal(_, a)
        | IrOp::GenGetState(a)
        | IrOp::GenSetState(a, _)
        | IrOp::GenLoadSlot(a, _)
        | IrOp::GetAwaitable(a)
        | IrOp::SumFinish(a)
        | IrOp::GenSuspend { value: a, .. } => f(a),

        IrOp::IntAdd(a, b)
        | IrOp::IntSub(a, b)
        | IrOp::IntMul(a, b)
        | IrOp::CheckedIntAdd(a, b)
        | IrOp::CheckedIntSub(a, b)
        | IrOp::CheckedIntMul(a, b)
        | IrOp::SumAddI64(a, b)
        | IrOp::SumAddDyn(a, b)
        | IrOp::IntFloorDiv(a, b)
        | IrOp::IntMod(a, b)
        | IrOp::IntBitAnd(a, b)
        | IrOp::IntBitOr(a, b)
        | IrOp::IntBitXor(a, b)
        | IrOp::IntShl(a, b)
        | IrOp::IntShr(a, b)
        | IrOp::IntCmp(_, a, b)
        | IrOp::FloatAdd(a, b)
        | IrOp::FloatSub(a, b)
        | IrOp::FloatMul(a, b)
        | IrOp::FloatDiv(a, b)
        | IrOp::FloatCmp(_, a, b)
        | IrOp::DynBinOp(_, a, b)
        | IrOp::DynInplaceBinOp(_, a, b)
        | IrOp::DynCmp(_, a, b)
        | IrOp::StoreCell(a, b)
        | IrOp::ListAppend(a, b)
        | IrOp::ListExtend(a, b)
        | IrOp::SetAdd(a, b)
        | IrOp::SetUpdate(a, b)
        | IrOp::DictUpdate(a, b)
        | IrOp::GetItem(a, b)
        | IrOp::DelItem(a, b)
        | IrOp::SetAttr(a, _, b)
        | IrOp::RaiseFrom(a, b)
        | IrOp::ExcMatches(a, b)
        | IrOp::ExcGroupSplit(a, b)
        | IrOp::GenStoreSlot(a, _, b)
        | IrOp::GenFinish(a, b)
        | IrOp::SubIterSend(a, b) => {
            f(a);
            f(b);
        }

        IrOp::DictSet(a, b, c)
        | IrOp::SetItem(a, b, c)
        | IrOp::MakeSlice(a, b, c)
        | IrOp::CallDynEx {
            callee: a,
            args_list: b,
            kwargs_dict: c,
        } => {
            f(a);
            f(b);
            f(c);
        }

        IrOp::FormatValue { value, spec, .. } => {
            f(value);
            f(spec);
        }

        IrOp::Raise(opt) | IrOp::AssertFail(opt) => {
            if let Some(v) = opt {
                f(v);
            }
        }

        IrOp::MakeList(vs)
        | IrOp::MakeTuple(vs)
        | IrOp::MakeSet(vs)
        | IrOp::StrConcat(vs)
        | IrOp::CallDirect { args: vs, .. }
        | IrOp::CallNative { args: vs, .. }
        | IrOp::MakeGenerator { init_args: vs, .. } => {
            for v in vs {
                f(v);
            }
        }

        IrOp::MakeDict(pairs) => {
            for (k, v) in pairs {
                f(k);
                f(v);
            }
        }

        IrOp::MakeFunc {
            captures,
            defaults,
            kw_defaults,
            ..
        } => {
            for v in captures {
                f(v);
            }
            for v in defaults {
                f(v);
            }
            for (_, v) in kw_defaults {
                f(v);
            }
        }

        IrOp::CallDyn {
            callee,
            args,
            kw_vals,
            ..
        } => {
            f(callee);
            for v in args {
                f(v);
            }
            for v in kw_vals {
                f(v);
            }
        }

        IrOp::PrepareClass {
            bases, keywords, ..
        } => {
            for b in bases {
                f(b);
            }
            for (_, kv) in keywords {
                f(kv);
            }
        }

        IrOp::MakeClass {
            bases,
            dict,
            keywords,
            ..
        } => {
            for b in bases {
                f(b);
            }
            f(dict);
            for (_, kv) in keywords {
                f(kv);
            }
        }
    }
}
