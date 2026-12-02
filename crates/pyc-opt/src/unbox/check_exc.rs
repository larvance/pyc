//! Interprocedural exception-raising propagation and redundant `CheckExc` elimination.

use rustc_hash::FxHashMap;

use pyc_ir::{IrFunction, IrModule, IrOp, ValueId};

/// Computes which functions in `module` can possibly set `PENDING_EXC` at runtime,
/// then folds away `CheckExc` instructions in blocks where no prior instruction could have raised.
pub fn eliminate_redundant_check_exc(module: &mut IrModule) {
    // Fixed-point propagation of `can_raise` across direct call graph.
    let n = module.functions.len();
    let mut can_raise = vec![false; n];

    // Seed with intra-procedural raising ops (ignoring `CallDirect`).
    for (idx, func) in module.functions.iter().enumerate() {
        let const_ints = collect_const_ints(func);
        let const_floats = collect_const_floats(func);
        'outer: for bb in &func.blocks {
            for inst in &bb.insts {
                if !matches!(inst.op, IrOp::CallDirect { .. })
                    && op_may_raise(&inst.op, &const_ints, &const_floats)
                {
                    can_raise[idx] = true;
                    break 'outer;
                }
            }
        }
    }

    // Propagate through `CallDirect` edges.
    loop {
        let mut changed = false;
        for idx in 0..n {
            if can_raise[idx] {
                continue;
            }
            'blocks: for bb in &module.functions[idx].blocks {
                for inst in &bb.insts {
                    if let IrOp::CallDirect { func: target, .. } = inst.op
                        && target.index() < n
                        && can_raise[target.index()]
                    {
                        can_raise[idx] = true;
                        changed = true;
                        break 'blocks;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Now fold any `CheckExc` in a block where no preceding op in that block could have raised.
    // Note: in split coroutine/generator resume functions, `.throw()` / `.close()` can inject a
    // pending exception BEFORE entering a resume block, so keep entry `CheckExc` intact there!
    for func in &mut module.functions {
        let is_coro_resume = func.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|inst| matches!(inst.op, IrOp::GenGetState(_)))
        });
        let const_ints = collect_const_ints(func);
        let const_floats = collect_const_floats(func);
        for bb in &mut func.blocks {
            let mut may_have_raised = is_coro_resume;
            let mut definitely_raised = false;
            for inst in &mut bb.insts {
                match &inst.op {
                    IrOp::CheckExc => {
                        if definitely_raised {
                            inst.op = IrOp::ConstBool(true);
                        } else if !may_have_raised {
                            inst.op = IrOp::ConstBool(false);
                        }
                        may_have_raised = false;
                        definitely_raised = false;
                    }
                    IrOp::ClearExc => {
                        may_have_raised = false;
                        definitely_raised = false;
                    }
                    IrOp::RaiseStatic { .. } => {
                        may_have_raised = true;
                        definitely_raised = true;
                    }
                    IrOp::CallDirect { func: target, .. } => {
                        if target.index() >= n || can_raise[target.index()] {
                            may_have_raised = true;
                        }
                        definitely_raised = false;
                    }
                    other => {
                        if op_may_raise(other, &const_ints, &const_floats) {
                            may_have_raised = true;
                            definitely_raised = false;
                        }
                    }
                }
            }
        }
    }
}

fn collect_const_ints(func: &IrFunction) -> FxHashMap<ValueId, i64> {
    let mut map = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::ConstInt(k) = inst.op {
                map.insert(inst.result, k);
            }
        }
    }
    map
}

fn collect_const_floats(func: &IrFunction) -> FxHashMap<ValueId, f64> {
    let mut map = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::ConstFloat(f) = inst.op {
                map.insert(inst.result, f);
            }
        }
    }
    map
}

fn op_may_raise(
    op: &IrOp,
    const_ints: &FxHashMap<ValueId, i64>,
    const_floats: &FxHashMap<ValueId, f64>,
) -> bool {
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
        | IrOp::Copy(_)
        | IrOp::BoxInt(_)
        | IrOp::BoxFloat(_)
        | IrOp::BoxBool(_)
        | IrOp::UnboxInt(_)
        | IrOp::UnboxFloat(_)
        | IrOp::UnboxBool(_)
        | IrOp::IntToFloat(_)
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
        | IrOp::FloatToInt(_)
        | IrOp::FloatUnaryMath(_, _)
        | IrOp::FloatBinaryMath(_, _, _)
        | IrOp::FloatFma(_, _, _)
        | IrOp::FloatCmp(_, _, _)
        | IrOp::BoolNot(_)
        | IrOp::DynTruthy(_)
        | IrOp::LoadLocal(_)
        | IrOp::StoreLocal(_, _)
        | IrOp::StoreGlobal(_, _)
        | IrOp::MakeCell(_)
        | IrOp::LoadCell(_)
        | IrOp::StoreCell(_, _)
        | IrOp::LoadClosureEnv(_)
        | IrOp::MakeFunc { .. }
        | IrOp::MakeList(_)
        | IrOp::MakeTuple(_)
        | IrOp::MakeSet(_)
        | IrOp::MakeDict(_)
        | IrOp::ListAppend(_, _)
        | IrOp::TryListAppend(_, _)
        | IrOp::MakeSlice(_, _, _)
        | IrOp::SeqLen(_)
        | IrOp::FastLen(_)
        | IrOp::FastOrd(_)
        | IrOp::FastChr(_)
        | IrOp::IsInstanceBuiltin(_, _)
        | IrOp::PicMethodId { .. }
        | IrOp::PicPreload(_)
        | IrOp::ListIterNext(_, _)
        | IrOp::IsSequence(_)
        | IrOp::IsMapping(_)
        | IrOp::IsStopIter(_)
        | IrOp::StrConcat(_)
        | IrOp::CheckExc
        | IrOp::GetExc
        | IrOp::ClearExc
        | IrOp::PushHandledExc(_)
        | IrOp::PopHandledExc
        | IrOp::FrameSetLocal(_, _)
        | IrOp::ExcMatches(_, _)
        | IrOp::MakeGenerator { .. }
        | IrOp::GenGetState(_)
        | IrOp::GenSetState(_, _)
        | IrOp::GenLoadSlot(_, _)
        | IrOp::GenStoreSlot(_, _, _)
        | IrOp::GenFinish(_, _)
        | IrOp::LastStopValue
        | IrOp::SetLine(_)
        | IrOp::CheckedIntAdd(_, _)
        | IrOp::CheckedIntSub(_, _)
        | IrOp::CheckedIntMul(_, _)
        | IrOp::SumInit
        | IrOp::SumAddI64(_, _)
        | IrOp::SumFinish(_)
        | IrOp::CheckGlobalEpoch
        | IrOp::CheckTypeEpoch
        | IrOp::PinBuffer { .. }
        | IrOp::BufLoadBool(_, _)
        | IrOp::BufLoadI64(_, _)
        | IrOp::BufLoadF64(_, _)
        | IrOp::BufLoadU8(_, _)
        | IrOp::BufLoadI32(_, _)
        | IrOp::BufLoadF32(_, _)
        | IrOp::BufStoreBool(_, _, _)
        | IrOp::BufStoreI64(_, _, _)
        | IrOp::BufStoreF64(_, _, _)
        | IrOp::BufStoreU8(_, _, _)
        | IrOp::BufStoreI32(_, _, _)
        | IrOp::BufStoreF32(_, _, _)
        | IrOp::IsInt(_)
        | IrOp::IsFloat(_)
        | IrOp::IsBool(_)
        | IrOp::ValEqBits(_, _)
        | IrOp::PgoInit(_)
        | IrOp::PgoRecordParam { .. }
        | IrOp::PgoRecordBranch { .. }
        | IrOp::PgoRecordCall { .. }
        | IrOp::BufAllocF64(_)
        | IrOp::BufAllocI64(_)
        | IrOp::FusedDotF64(_, _)
        | IrOp::FusedBufEval { .. }
        | IrOp::FusedBufReduce { .. }
        | IrOp::FusedBufWhere { .. } => false,

        IrOp::IntFloorDiv(_, b) | IrOp::IntMod(_, b) => !const_ints.get(b).is_some_and(|&k| k != 0),
        IrOp::FloatDiv(_, b) => !const_floats.get(b).is_some_and(|&f| f != 0.0),

        IrOp::DynBinOp(_, _, _)
        | IrOp::DynInplaceBinOp(_, _, _)
        | IrOp::DynUnaryOp(_, _)
        | IrOp::DynCmp(_, _, _)
        | IrOp::LoadGlobal(_)
        | IrOp::DelGlobal(_)
        | IrOp::ImportModule(_)
        | IrOp::ImportFromAttr(_, _)
        | IrOp::ImportStar(_)
        | IrOp::CallDirect { .. }
        | IrOp::CallNative { .. }
        | IrOp::CallDyn { .. }
        | IrOp::CallMethod { .. }
        | IrOp::CallDynEx { .. }
        | IrOp::ListExtend(_, _)
        | IrOp::SetAdd(_, _)
        | IrOp::SetUpdate(_, _)
        | IrOp::DictSet(_, _, _)
        | IrOp::DictUpdate(_, _)
        | IrOp::GetItem(_, _)
        | IrOp::SetItem(_, _, _)
        | IrOp::DelItem(_, _)
        | IrOp::UnpackGet(_, _)
        | IrOp::UnpackSlice(_, _, _)
        | IrOp::GetIter(_)
        | IrOp::IterNext(_)
        | IrOp::PrepareClass { .. }
        | IrOp::MakeClass { .. }
        | IrOp::GetAttr(_, _)
        | IrOp::SetAttr(_, _, _)
        | IrOp::DelAttr(_, _)
        | IrOp::FormatValue { .. }
        | IrOp::ExcGroupSplit(_, _)
        | IrOp::SubIterSend(_, _)
        | IrOp::GetAwaitable(_)
        | IrOp::GenSuspend { .. }
        | IrOp::SumAddDyn(_, _)
        | IrOp::Raise(_)
        | IrOp::RaiseFrom(_, _)
        | IrOp::RaiseStatic { .. }
        | IrOp::FastPrint(_)
        | IrOp::AssertFail(_) => true,
    }
}
