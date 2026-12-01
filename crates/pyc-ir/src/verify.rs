//! Structural SSA IR verifier ensuring every module is well-formed before optimization and codegen.

use rustc_hash::FxHashMap;

use crate::ir::{IrFunction, IrModule, IrOp, IrType, Terminator, ValueId};

/// Verifies every function, basic block, value reference, local slot, and type invariant in `module`.
pub fn verify_module(module: &IrModule) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    if module.functions.is_empty() {
        errors.push("module has no functions".to_owned());
        return Err(errors);
    }
    if module.entry.index() >= module.functions.len() {
        errors.push(format!("invalid entry FuncId({})", module.entry.0));
    }

    for func in &module.functions {
        verify_function(func, module, &mut errors);
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn verify_function(func: &IrFunction, module: &IrModule, errors: &mut Vec<String>) {
    if func.blocks.is_empty() {
        errors.push(format!("fn {}: has zero basic blocks", func.name));
        return;
    }

    // Collect all defined ValueIds and their types.
    let mut val_types: FxHashMap<ValueId, IrType> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if val_types.insert(inst.result, inst.ty).is_some() {
                errors.push(format!(
                    "fn {}: duplicate SSA definition v{}",
                    func.name, inst.result.0
                ));
            }
        }
    }

    let fn_count = module.functions.len();
    let bb_count = func.blocks.len();
    let local_count = func.locals.len();

    let check_val =
        |v: ValueId, expected: Option<IrType>, ctx: &str, errs: &mut Vec<String>| match val_types
            .get(&v)
            .copied()
        {
            None => errs.push(format!(
                "fn {}: undefined value v{} in {ctx}",
                func.name, v.0
            )),
            Some(actual) => {
                if let Some(exp) = expected
                    && actual != exp
                {
                    errs.push(format!(
                        "fn {}: type mismatch for v{} in {ctx}: expected {exp}, got {actual}",
                        func.name, v.0
                    ));
                }
            }
        };

    for bb in &func.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::Copy(v) => check_val(*v, Some(inst.ty), "Copy", errors),
                IrOp::BoxInt(v) | IrOp::IntNeg(v) | IrOp::IntInvert(v) | IrOp::IntToFloat(v) => {
                    check_val(*v, Some(IrType::Int64), "int unary/box", errors);
                }
                IrOp::BoxFloat(v) | IrOp::FloatNeg(v) | IrOp::FloatSqrt(v) => {
                    check_val(*v, Some(IrType::Float64), "float unary/box", errors);
                }
                IrOp::BoxBool(v) | IrOp::BoolNot(v) => {
                    check_val(*v, Some(IrType::Bool), "bool op", errors);
                }
                IrOp::UnboxInt(v) | IrOp::UnboxFloat(v) | IrOp::UnboxBool(v) => {
                    check_val(*v, Some(IrType::Dyn), "unbox", errors);
                }
                IrOp::IntAdd(a, b)
                | IrOp::IntSub(a, b)
                | IrOp::IntMul(a, b)
                | IrOp::IntFloorDiv(a, b)
                | IrOp::IntMod(a, b)
                | IrOp::IntBitAnd(a, b)
                | IrOp::IntBitOr(a, b)
                | IrOp::IntBitXor(a, b)
                | IrOp::IntShl(a, b)
                | IrOp::IntShr(a, b)
                | IrOp::IntCmp(_, a, b) => {
                    check_val(*a, Some(IrType::Int64), "IntOp lhs", errors);
                    check_val(*b, Some(IrType::Int64), "IntOp rhs", errors);
                }
                IrOp::FloatAdd(a, b)
                | IrOp::FloatSub(a, b)
                | IrOp::FloatMul(a, b)
                | IrOp::FloatDiv(a, b)
                | IrOp::FloatCmp(_, a, b) => {
                    check_val(*a, Some(IrType::Float64), "FloatOp lhs", errors);
                    check_val(*b, Some(IrType::Float64), "FloatOp rhs", errors);
                }
                IrOp::DynBinOp(_, a, b)
                | IrOp::DynInplaceBinOp(_, a, b)
                | IrOp::DynCmp(_, a, b)
                | IrOp::ExcMatches(a, b) => {
                    check_val(*a, Some(IrType::Dyn), "DynBinOp lhs", errors);
                    check_val(*b, Some(IrType::Dyn), "DynBinOp rhs", errors);
                }
                IrOp::DynUnaryOp(_, v)
                | IrOp::DynTruthy(v)
                | IrOp::MakeCell(v)
                | IrOp::LoadCell(v)
                | IrOp::GetIter(v)
                | IrOp::IterNext(v)
                | IrOp::IsStopIter(v)
                | IrOp::SeqLen(v)
                | IrOp::UnpackGet(v, _)
                | IrOp::UnpackSlice(v, _, _)
                | IrOp::IsSequence(v)
                | IrOp::IsMapping(v)
                | IrOp::GetAttr(v, _)
                | IrOp::DelAttr(v, _)
                | IrOp::StoreGlobal(_, v) => {
                    check_val(*v, Some(IrType::Dyn), "Dyn unary", errors);
                }
                IrOp::StoreCell(c, v)
                | IrOp::ListAppend(c, v)
                | IrOp::ListExtend(c, v)
                | IrOp::SetAdd(c, v)
                | IrOp::SetUpdate(c, v)
                | IrOp::DictUpdate(c, v)
                | IrOp::GetItem(c, v)
                | IrOp::DelItem(c, v)
                | IrOp::SetAttr(c, _, v) => {
                    check_val(*c, Some(IrType::Dyn), "Dyn pair 0", errors);
                    check_val(*v, Some(IrType::Dyn), "Dyn pair 1", errors);
                }
                IrOp::DictSet(a, b, c)
                | IrOp::SetItem(a, b, c)
                | IrOp::MakeSlice(a, b, c)
                | IrOp::CallDynEx {
                    callee: a,
                    args_list: b,
                    kwargs_dict: c,
                } => {
                    check_val(*a, Some(IrType::Dyn), "Dyn triple 0", errors);
                    check_val(*b, Some(IrType::Dyn), "Dyn triple 1", errors);
                    check_val(*c, Some(IrType::Dyn), "Dyn triple 2", errors);
                }
                IrOp::LoadLocal(loc) => {
                    if loc.index() >= local_count {
                        errors.push(format!("fn {}: invalid LocalId({})", func.name, loc.0));
                    } else if func.locals[loc.index()].ty != inst.ty {
                        errors.push(format!(
                            "fn {}: LoadLocal(l{}) type mismatch: local is {}, inst is {}",
                            func.name,
                            loc.0,
                            func.locals[loc.index()].ty,
                            inst.ty
                        ));
                    }
                }
                IrOp::StoreLocal(loc, v) => {
                    if loc.index() >= local_count {
                        errors.push(format!("fn {}: invalid LocalId({})", func.name, loc.0));
                    } else {
                        check_val(*v, Some(func.locals[loc.index()].ty), "StoreLocal", errors);
                    }
                }
                IrOp::CallNative {
                    params, ret, args, ..
                } => {
                    if args.len() != params.len() {
                        errors.push(format!(
                            "fn {}: CallNative arity mismatch: expected {}, got {}",
                            func.name,
                            params.len(),
                            args.len()
                        ));
                    }
                    if inst.ty != ret.result_ir_type() {
                        errors.push(format!(
                            "fn {}: CallNative return type mismatch: expected {}, got {}",
                            func.name,
                            ret.result_ir_type(),
                            inst.ty
                        ));
                    }
                    for &a in args {
                        check_val(a, None, "CallNative arg", errors);
                    }
                }
                IrOp::CallDirect { func: target, args } => {
                    if target.index() >= fn_count {
                        errors.push(format!(
                            "fn {}: invalid CallDirect FuncId({})",
                            func.name, target.0
                        ));
                    } else {
                        let callee = &module.functions[target.index()];
                        if args.len() != callee.param_types.len() {
                            errors.push(format!(
                                "fn {}: CallDirect f{} arity mismatch: expected {}, got {}",
                                func.name,
                                target.0,
                                callee.param_types.len(),
                                args.len()
                            ));
                        }
                        if inst.ty != callee.return_type {
                            errors.push(format!(
                                "fn {}: CallDirect f{} return type mismatch: expected {}, got {}",
                                func.name, target.0, callee.return_type, inst.ty
                            ));
                        }
                        for (i, &a) in args.iter().enumerate() {
                            let exp = callee.param_types.get(i).copied();
                            check_val(a, exp, "CallDirect arg", errors);
                        }
                    }
                }
                IrOp::CallDyn {
                    callee,
                    args,
                    kw_vals,
                    ..
                } => {
                    check_val(*callee, Some(IrType::Dyn), "CallDyn callee", errors);
                    for &a in args {
                        check_val(a, Some(IrType::Dyn), "CallDyn arg", errors);
                    }
                    for &v in kw_vals {
                        check_val(v, Some(IrType::Dyn), "CallDyn kw", errors);
                    }
                }
                IrOp::MakeFunc {
                    func: target,
                    captures,
                    defaults,
                    kw_defaults,
                    ..
                } => {
                    if target.index() >= fn_count {
                        errors.push(format!(
                            "fn {}: invalid MakeFunc FuncId({})",
                            func.name, target.0
                        ));
                    }
                    for &c in captures {
                        check_val(c, Some(IrType::Dyn), "MakeFunc capture", errors);
                    }
                    for &d in defaults {
                        check_val(d, Some(IrType::Dyn), "MakeFunc default", errors);
                    }
                    for &(_, d) in kw_defaults {
                        check_val(d, Some(IrType::Dyn), "MakeFunc kw_default", errors);
                    }
                }
                IrOp::MakeList(vs)
                | IrOp::MakeTuple(vs)
                | IrOp::MakeSet(vs)
                | IrOp::StrConcat(vs) => {
                    for &v in vs {
                        check_val(v, Some(IrType::Dyn), "container elt", errors);
                    }
                }
                IrOp::MakeDict(pairs) => {
                    for &(k, v) in pairs {
                        check_val(k, Some(IrType::Dyn), "MakeDict key", errors);
                        check_val(v, Some(IrType::Dyn), "MakeDict val", errors);
                    }
                }
                IrOp::PrepareClass {
                    bases, keywords, ..
                } => {
                    for &b in bases {
                        check_val(b, Some(IrType::Dyn), "PrepareClass base", errors);
                    }
                    for &(_, kw) in keywords {
                        check_val(kw, Some(IrType::Dyn), "PrepareClass kw", errors);
                    }
                }
                IrOp::MakeClass {
                    bases,
                    dict,
                    keywords,
                    ..
                } => {
                    for &b in bases {
                        check_val(b, Some(IrType::Dyn), "MakeClass base", errors);
                    }
                    check_val(*dict, Some(IrType::Dyn), "MakeClass dict", errors);
                    for &(_, kw) in keywords {
                        check_val(kw, Some(IrType::Dyn), "MakeClass kw", errors);
                    }
                }
                IrOp::FormatValue { value, spec, .. } => {
                    check_val(*value, Some(IrType::Dyn), "FormatValue value", errors);
                    check_val(*spec, Some(IrType::Dyn), "FormatValue spec", errors);
                }
                IrOp::Raise(Some(v)) | IrOp::AssertFail(Some(v)) | IrOp::PushHandledExc(v) => {
                    check_val(*v, Some(IrType::Dyn), "Raise/Assert/PushHandledExc", errors);
                }
                IrOp::FrameSetLocal(_, v) => {
                    check_val(*v, None, "FrameSetLocal", errors);
                }
                IrOp::RaiseFrom(a, b)
                | IrOp::ExcGroupSplit(a, b)
                | IrOp::GenFinish(a, b)
                | IrOp::SubIterSend(a, b)
                | IrOp::GenStoreSlot(a, _, b) => {
                    check_val(*a, Some(IrType::Dyn), "gen/exc lhs", errors);
                    check_val(*b, Some(IrType::Dyn), "gen/exc rhs", errors);
                }
                IrOp::GenGetState(g)
                | IrOp::GenSetState(g, _)
                | IrOp::GenLoadSlot(g, _)
                | IrOp::GetAwaitable(g)
                | IrOp::ImportFromAttr(g, _)
                | IrOp::ImportStar(g) => {
                    check_val(*g, Some(IrType::Dyn), "gen/import unary", errors);
                }
                IrOp::MakeGenerator {
                    resume_func,
                    init_args,
                    ..
                } => {
                    if resume_func.index() >= module.functions.len() {
                        errors.push(format!(
                            "fn {} bb{}: MakeGenerator references invalid fn f{}",
                            func.name, bb.id.0, resume_func.0
                        ));
                    }
                    for &a in init_args {
                        check_val(a, Some(IrType::Dyn), "MakeGenerator arg", errors);
                    }
                }
                IrOp::GenSuspend { .. } => {
                    errors.push(format!(
                        "fn {} bb{}: unsplit GenSuspend reached IR verifier",
                        func.name, bb.id.0
                    ));
                }
                IrOp::CheckedIntAdd(a, b)
                | IrOp::CheckedIntSub(a, b)
                | IrOp::CheckedIntMul(a, b)
                | IrOp::SumAddI64(a, b) => {
                    check_val(*a, Some(IrType::Int64), "phase12 i64 lhs", errors);
                    check_val(*b, Some(IrType::Int64), "phase12 i64 rhs", errors);
                }
                IrOp::SumAddDyn(a, b) => {
                    check_val(*a, Some(IrType::Int64), "SumAddDyn acc", errors);
                    check_val(*b, Some(IrType::Dyn), "SumAddDyn val", errors);
                }
                IrOp::SumFinish(a) => {
                    check_val(*a, Some(IrType::Int64), "SumFinish acc", errors);
                }
                IrOp::ConstInt(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstBool(_)
                | IrOp::ConstNone
                | IrOp::ConstBigInt(_)
                | IrOp::ConstStr(_)
                | IrOp::ConstBytes(_)
                | IrOp::ConstComplex(_)
                | IrOp::Param(_)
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
                | IrOp::Raise(None)
                | IrOp::AssertFail(None) => {}

                IrOp::PinBuffer {
                    container,
                    len_local,
                    ..
                } => {
                    check_val(*container, Some(IrType::Dyn), "PinBuffer container", errors);
                    if len_local.index() >= func.locals.len() {
                        errors.push(format!(
                            "fn '{}' bb{}: PinBuffer len_local l{} out of bounds",
                            func.name, bb.id.0, len_local.0
                        ));
                    }
                }
                IrOp::IsInt(v) | IrOp::IsFloat(v) | IrOp::IsBool(v) => {
                    check_val(
                        *v,
                        Some(IrType::Dyn),
                        "IsInt/IsFloat/IsBool operand",
                        errors,
                    );
                }
                IrOp::ValEqBits(a, b) => {
                    check_val(*a, Some(IrType::Dyn), "ValEqBits lhs", errors);
                    check_val(*b, Some(IrType::Dyn), "ValEqBits rhs", errors);
                }
                IrOp::PgoInit(_) => {}
                IrOp::PgoRecordParam { val, .. } => {
                    check_val(*val, Some(IrType::Dyn), "PgoRecordParam val", errors);
                }
                IrOp::PgoRecordBranch { taken, .. } => {
                    check_val(*taken, Some(IrType::Bool), "PgoRecordBranch taken", errors);
                }
                IrOp::PgoRecordCall { callee, .. } => {
                    check_val(*callee, Some(IrType::Dyn), "PgoRecordCall callee", errors);
                }
                IrOp::BufAllocF64(n) => {
                    check_val(*n, Some(IrType::Int64), "BufAllocF64 len", errors);
                }
                IrOp::FusedDotF64(a, b) => {
                    check_val(*a, Some(IrType::Dyn), "FusedDotF64 a", errors);
                    check_val(*b, Some(IrType::Dyn), "FusedDotF64 b", errors);
                }
                IrOp::FusedBufEval { a, b, c, .. } => {
                    check_val(*a, Some(IrType::Dyn), "FusedBufEval a", errors);
                    check_val(*b, Some(IrType::Dyn), "FusedBufEval b", errors);
                    check_val(*c, Some(IrType::Dyn), "FusedBufEval c", errors);
                }
                IrOp::BufLoadBool(p, i)
                | IrOp::BufLoadI64(p, i)
                | IrOp::BufLoadF64(p, i)
                | IrOp::BufLoadU8(p, i) => {
                    check_val(*p, Some(IrType::Int64), "BufLoad ptr", errors);
                    check_val(*i, Some(IrType::Int64), "BufLoad idx", errors);
                }
                IrOp::BufStoreBool(p, i, v) => {
                    check_val(*p, Some(IrType::Int64), "BufStoreBool ptr", errors);
                    check_val(*i, Some(IrType::Int64), "BufStoreBool idx", errors);
                    check_val(*v, Some(IrType::Bool), "BufStoreBool val", errors);
                }
                IrOp::BufStoreI64(p, i, v) | IrOp::BufStoreU8(p, i, v) => {
                    check_val(*p, Some(IrType::Int64), "BufStoreI64 ptr", errors);
                    check_val(*i, Some(IrType::Int64), "BufStoreI64 idx", errors);
                    check_val(*v, Some(IrType::Int64), "BufStoreI64 val", errors);
                }
                IrOp::BufStoreF64(p, i, v) => {
                    check_val(*p, Some(IrType::Int64), "BufStoreF64 ptr", errors);
                    check_val(*i, Some(IrType::Int64), "BufStoreF64 idx", errors);
                    check_val(*v, Some(IrType::Float64), "BufStoreF64 val", errors);
                }
            }
        }

        match bb.terminator {
            Terminator::Jump(target) => {
                if target.index() >= bb_count {
                    errors.push(format!("fn {}: Jump to invalid bb{}", func.name, target.0));
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                check_val(cond, Some(IrType::Bool), "Branch cond", errors);
                if then_bb.index() >= bb_count {
                    errors.push(format!(
                        "fn {}: Branch to invalid then bb{}",
                        func.name, then_bb.0
                    ));
                }
                if else_bb.index() >= bb_count {
                    errors.push(format!(
                        "fn {}: Branch to invalid else bb{}",
                        func.name, else_bb.0
                    ));
                }
            }
            Terminator::Return(v) => {
                check_val(v, Some(func.return_type), "Return", errors);
            }
            Terminator::Unreachable => {}
        }
    }
}
