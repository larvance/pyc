//! Structural SSA IR verifier ensuring every module is well-formed before optimization and codegen.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{BlockId, CmpKind, IrFunction, IrModule, IrOp, IrType, Terminator, ValueId};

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

struct VerifyDom {
    reachable: Vec<bool>,
    preds: Vec<Vec<BlockId>>,
    children: Vec<Vec<BlockId>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl VerifyDom {
    fn build(func: &IrFunction) -> Self {
        let n = func.blocks.len();
        let mut reachable = vec![false; n];
        let mut visited = FxHashSet::default();
        let mut postorder = Vec::with_capacity(n);
        if n > 0 {
            let mut stack: Vec<(BlockId, bool)> = vec![(BlockId(0), false)];
            while let Some((bid, exp)) = stack.pop() {
                if exp {
                    postorder.push(bid);
                    continue;
                }
                if bid.index() >= n || !visited.insert(bid) {
                    continue;
                }
                reachable[bid.index()] = true;
                stack.push((bid, true));
                match &func.blocks[bid.index()].terminator {
                    Terminator::Jump(t, _) => {
                        if t.index() < n && !visited.contains(t) {
                            stack.push((*t, false));
                        }
                    }
                    Terminator::Branch {
                        then_bb, else_bb, ..
                    } => {
                        if else_bb.index() < n && !visited.contains(else_bb) {
                            stack.push((*else_bb, false));
                        }
                        if then_bb.index() < n && !visited.contains(then_bb) {
                            stack.push((*then_bb, false));
                        }
                    }
                    Terminator::Return(_) | Terminator::Unreachable => {}
                }
            }
        }
        postorder.reverse();
        let rpo = postorder;

        let mut rpo_num = vec![None; n];
        for (i, &bid) in rpo.iter().enumerate() {
            rpo_num[bid.index()] = Some(i);
        }
        let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &bid in &rpo {
            func.blocks[bid.index()].terminator.for_each_succ(|s| {
                if s.index() < n && reachable[s.index()] {
                    preds[s.index()].push(bid);
                }
            });
        }

        let mut idom: Vec<Option<BlockId>> = vec![None; n];
        if n > 0 {
            idom[0] = Some(BlockId(0));
        }
        let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>]| -> BlockId {
            while b1 != b2 {
                let mut p1 = rpo_num[b1.index()].unwrap_or(0);
                let mut p2 = rpo_num[b2.index()].unwrap_or(0);
                while p1 > p2 {
                    b1 = idom[b1.index()].unwrap_or(BlockId(0));
                    p1 = rpo_num[b1.index()].unwrap_or(0);
                }
                while p2 > p1 {
                    b2 = idom[b2.index()].unwrap_or(BlockId(0));
                    p2 = rpo_num[b2.index()].unwrap_or(0);
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<BlockId> = None;
                for &p in &preds[b.index()] {
                    if idom[p.index()].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if new_idom.is_some() && idom[b.index()] != new_idom {
                    idom[b.index()] = new_idom;
                    changed = true;
                }
            }
        }

        let mut children: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            if let Some(d) = idom[b.index()]
                && d != b
            {
                children[d.index()].push(b);
            }
        }
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        if n > 0 {
            let mut timer = 1u32;
            let mut dfs = vec![(BlockId(0), false)];
            while let Some((u, exit)) = dfs.pop() {
                if exit {
                    tout[u.index()] = timer;
                    timer = timer.saturating_add(1);
                } else {
                    tin[u.index()] = timer;
                    timer = timer.saturating_add(1);
                    dfs.push((u, true));
                    for &c in children[u.index()].iter().rev() {
                        dfs.push((c, false));
                    }
                }
            }
        }
        Self {
            reachable,
            preds,
            children,
            tin,
            tout,
        }
    }

    #[inline]
    fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let (ai, bi) = (a.index(), b.index());
        ai < self.tin.len()
            && bi < self.tin.len()
            && self.tin[ai] != 0
            && self.tin[bi] != 0
            && self.tin[ai] <= self.tin[bi]
            && self.tout[bi] <= self.tout[ai]
    }
}

fn verify_function(func: &IrFunction, module: &IrModule, errors: &mut Vec<String>) {
    if func.blocks.is_empty() {
        errors.push(format!("fn {}: has zero basic blocks", func.name));
        return;
    }

    let dom = VerifyDom::build(func);

    // Collect all defined ValueIds (block parameters + instruction results), types, and def locations.
    let mut val_types: FxHashMap<ValueId, IrType> = FxHashMap::default();
    let mut def_loc: FxHashMap<ValueId, (BlockId, usize)> = FxHashMap::default();
    if !func.blocks[0].params.is_empty() {
        errors.push(format!(
            "fn {}: entry block bb0 cannot have block parameters",
            func.name
        ));
    }
    for bb in &func.blocks {
        for &(pv, pty) in &bb.params {
            if val_types.insert(pv, pty).is_some() {
                errors.push(format!(
                    "fn {}: duplicate SSA definition v{} (block param of bb{})",
                    func.name, pv.0, bb.id.0
                ));
            }
            def_loc.insert(pv, (bb.id, 0));
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            if val_types.insert(inst.result, inst.ty).is_some() {
                errors.push(format!(
                    "fn {}: duplicate SSA definition v{}",
                    func.name, inst.result.0
                ));
            }
            def_loc.insert(inst.result, (bb.id, ii + 1));
        }
    }

    let fn_count = module.functions.len();
    let bb_count = func.blocks.len();
    let local_count = func.locals.len();

    let check_val_at = |use_bb: BlockId,
                        use_pos: usize,
                        v: ValueId,
                        expected: Option<IrType>,
                        ctx: &str,
                        errs: &mut Vec<String>| match val_types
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
            if use_bb.index() < dom.reachable.len()
                && dom.reachable[use_bb.index()]
                && let Some(&(def_bb, def_pos)) = def_loc.get(&v)
            {
                let valid = if def_bb == use_bb {
                    def_pos < use_pos
                } else {
                    dom.dominates(def_bb, use_bb)
                };
                if !valid {
                    errs.push(format!(
                        "fn {}: SSA dominance violation for v{} in bb{} ({ctx}): def in bb{} pos {} does not dominate use at pos {}",
                        func.name, v.0, use_bb.0, def_bb.0, def_pos, use_pos
                    ));
                }
            }
        }
    };

    for bb in &func.blocks {
        let cur_bb = bb.id;
        for (ii, inst) in bb.insts.iter().enumerate() {
            let cur_pos = ii + 1;
            let check_val =
                |v: ValueId, expected: Option<IrType>, ctx: &str, errs: &mut Vec<String>| {
                    check_val_at(cur_bb, cur_pos, v, expected, ctx, errs);
                };
            match &inst.op {
                IrOp::Copy(v) => check_val(*v, Some(inst.ty), "Copy", errors),
                IrOp::BoxInt(v) | IrOp::IntNeg(v) | IrOp::IntInvert(v) | IrOp::IntToFloat(v) => {
                    check_val(*v, Some(IrType::Int64), "int unary/box", errors);
                }
                IrOp::BoxFloat(v)
                | IrOp::FloatNeg(v)
                | IrOp::FloatSqrt(v)
                | IrOp::FloatToInt(v)
                | IrOp::FloatUnaryMath(_, v) => {
                    check_val(*v, Some(IrType::Float64), "float unary/box", errors);
                }
                IrOp::FastChr(v) => {
                    check_val(*v, Some(IrType::Int64), "FastChr arg", errors);
                }
                IrOp::FastLen(v) | IrOp::FastOrd(v) | IrOp::IsInstanceBuiltin(v, _) => {
                    check_val(*v, Some(IrType::Dyn), "fast builtin arg", errors);
                }
                IrOp::TryListAppend(a, b) => {
                    check_val(*a, Some(IrType::Dyn), "TryListAppend list", errors);
                    check_val(*b, Some(IrType::Dyn), "TryListAppend val", errors);
                }
                IrOp::CallMethod { obj, args, .. } => {
                    check_val(*obj, Some(IrType::Dyn), "CallMethod obj", errors);
                    for &a in args {
                        check_val(a, Some(IrType::Dyn), "CallMethod arg", errors);
                    }
                }
                IrOp::PicMethodId { obj, .. } => {
                    check_val(*obj, Some(IrType::Dyn), "PicMethodId obj", errors);
                    if inst.ty != IrType::Int64 {
                        errors.push(format!(
                            "fn {}: PicMethodId {:?} must have Int64 type",
                            func.name, inst.result
                        ));
                    }
                }
                IrOp::PicPreload(_) => {
                    if inst.ty != IrType::Dyn {
                        errors.push(format!(
                            "fn {}: PicPreload {:?} must have Dyn type",
                            func.name, inst.result
                        ));
                    }
                }
                IrOp::ListIterNext(lst, idx) => {
                    check_val(*lst, Some(IrType::Dyn), "ListIterNext list", errors);
                    check_val(*idx, Some(IrType::Int64), "ListIterNext idx", errors);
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
                | IrOp::FloatBinaryMath(_, a, b)
                | IrOp::FloatCmp(_, a, b) => {
                    check_val(*a, Some(IrType::Float64), "FloatOp lhs", errors);
                    check_val(*b, Some(IrType::Float64), "FloatOp rhs", errors);
                }
                IrOp::FloatFma(a, b, c) => {
                    check_val(*a, Some(IrType::Float64), "FloatFma a", errors);
                    check_val(*b, Some(IrType::Float64), "FloatFma b", errors);
                    check_val(*c, Some(IrType::Float64), "FloatFma c", errors);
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
                IrOp::BufAllocF64(n) | IrOp::BufAllocI64(n) => {
                    check_val(*n, Some(IrType::Int64), "BufAlloc len", errors);
                }
                IrOp::FusedDotF64(a, b) | IrOp::FusedBufReduce { a, b, .. } => {
                    check_val(*a, Some(IrType::Dyn), "FusedBufReduce a", errors);
                    check_val(*b, Some(IrType::Dyn), "FusedBufReduce b", errors);
                }
                IrOp::FusedBufEval { a, b, c, .. } => {
                    check_val(*a, Some(IrType::Dyn), "FusedBufEval a", errors);
                    check_val(*b, Some(IrType::Dyn), "FusedBufEval b", errors);
                    check_val(*c, Some(IrType::Dyn), "FusedBufEval c", errors);
                }
                IrOp::FusedBufWhere {
                    a, b, x, y, limit, ..
                } => {
                    check_val(*a, Some(IrType::Dyn), "FusedBufWhere a", errors);
                    check_val(*b, Some(IrType::Dyn), "FusedBufWhere b", errors);
                    check_val(*x, Some(IrType::Dyn), "FusedBufWhere x", errors);
                    check_val(*y, Some(IrType::Dyn), "FusedBufWhere y", errors);
                    check_val(*limit, Some(IrType::Int64), "FusedBufWhere limit", errors);
                }
                IrOp::BufLoadBool(p, i)
                | IrOp::BufLoadI64(p, i)
                | IrOp::BufLoadF64(p, i)
                | IrOp::BufLoadU8(p, i)
                | IrOp::BufLoadI32(p, i)
                | IrOp::BufLoadF32(p, i) => {
                    check_val(*p, Some(IrType::Int64), "BufLoad ptr", errors);
                    check_val(*i, Some(IrType::Int64), "BufLoad idx", errors);
                }
                IrOp::BufStoreBool(p, i, v) => {
                    check_val(*p, Some(IrType::Int64), "BufStoreBool ptr", errors);
                    check_val(*i, Some(IrType::Int64), "BufStoreBool idx", errors);
                    check_val(*v, Some(IrType::Bool), "BufStoreBool val", errors);
                }
                IrOp::BufStoreI64(p, i, v)
                | IrOp::BufStoreU8(p, i, v)
                | IrOp::BufStoreI32(p, i, v) => {
                    check_val(*p, Some(IrType::Int64), "BufStoreI64 ptr", errors);
                    check_val(*i, Some(IrType::Int64), "BufStoreI64 idx", errors);
                    check_val(*v, Some(IrType::Int64), "BufStoreI64 val", errors);
                }
                IrOp::BufStoreF64(p, i, v) | IrOp::BufStoreF32(p, i, v) => {
                    check_val(*p, Some(IrType::Int64), "BufStoreF64 ptr", errors);
                    check_val(*i, Some(IrType::Int64), "BufStoreF64 idx", errors);
                    check_val(*v, Some(IrType::Float64), "BufStoreF64 val", errors);
                }
            }
        }

        let term_pos = bb.insts.len() + 1;
        let check_val =
            |v: ValueId, expected: Option<IrType>, ctx: &str, errs: &mut Vec<String>| {
                check_val_at(cur_bb, term_pos, v, expected, ctx, errs);
            };
        let verify_edge = |target: crate::ir::BlockId,
                           args: &[ValueId],
                           edge_kind: &str,
                           errs: &mut Vec<String>| {
            if target.index() >= bb_count {
                errs.push(format!(
                    "fn {}: {edge_kind} to invalid bb{}",
                    func.name, target.0
                ));
                return;
            }
            let params = &func.blocks[target.index()].params;
            if args.len() != params.len() {
                errs.push(format!(
                    "fn {}: bb{} {edge_kind} to bb{} arg count mismatch: expected {}, got {}",
                    func.name,
                    bb.id.0,
                    target.0,
                    params.len(),
                    args.len()
                ));
            }
            for (idx, (&arg, &(_, pty))) in args.iter().zip(params.iter()).enumerate() {
                let ctx = format!("{edge_kind} edge arg #{idx} to bb{}", target.0);
                check_val(arg, Some(pty), &ctx, errs);
            }
        };

        match &bb.terminator {
            Terminator::Jump(target, args) => {
                verify_edge(*target, args, "Jump", errors);
            }
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                check_val(*cond, Some(IrType::Bool), "Branch cond", errors);
                verify_edge(*then_bb, then_args, "Branch then", errors);
                verify_edge(*else_bb, else_args, "Branch else", errors);
            }
            Terminator::Return(v) => {
                check_val(*v, Some(func.return_type), "Return", errors);
            }
            Terminator::Unreachable => {}
        }
    }
}

/// Computes the set of `IrType::Float64` SSA values in `func` that are mathematically guaranteed
/// to be finite and non-zero (`!= 0.0` and `!is_nan()`) at every use site dominated by their
/// definition, enabling zero-branch native `fdiv` emission in both Cranelift and LLVM backends.
pub fn compute_nonzero_floats(func: &IrFunction) -> FxHashSet<ValueId> {
    let mut nonzero: FxHashSet<ValueId> = FxHashSet::default();
    if func.blocks.is_empty() {
        return nonzero;
    }

    const I64_MIN_128: i128 = i64::MIN as i128;
    const I64_MAX_128: i128 = i64::MAX as i128;
    let fits_i64 = |lo: i128, hi: i128| -> bool { lo >= I64_MIN_128 && hi <= I64_MAX_128 };

    let dom = VerifyDom::build(func);

    // Pre-index constant ints, IntAdd defs, and IntCmp defs.
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut int_adds: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default();
    let mut int_cmps: FxHashMap<ValueId, (CmpKind, ValueId, ValueId)> = FxHashMap::default();
    for bb in &func.blocks {
        if !dom.reachable[bb.id.index()] {
            continue;
        }
        for inst in &bb.insts {
            match inst.op {
                IrOp::ConstInt(k) => {
                    const_ints.insert(inst.result, k);
                }
                IrOp::IntAdd(a, b) => {
                    int_adds.insert(inst.result, (a, b));
                }
                IrOp::IntCmp(kind, a, b) => {
                    int_cmps.insert(inst.result, (kind, a, b));
                }
                _ => {}
            }
        }
    }

    // Identify monotone non-negative induction block parameters: `pv = phi(init >= 0, pv + step > 0)`.
    // Maps `pv -> (header_block, min_init, max_step)`.
    let mut mono_ivs: FxHashMap<ValueId, (BlockId, i64, i64)> = FxHashMap::default();
    for bb in &func.blocks {
        if !dom.reachable[bb.id.index()] || bb.params.is_empty() {
            continue;
        }
        let hdr = bb.id;
        let preds = &dom.preds[hdr.index()];
        if preds.is_empty() {
            continue;
        }
        for (pidx, &(pv, pty)) in bb.params.iter().enumerate() {
            if pty != IrType::Int64 {
                continue;
            }
            let mut min_init: Option<i64> = None;
            let mut max_step: i64 = 0;
            let mut saw_back = false;
            let mut ok = true;
            for &pred in preds {
                let mut check_edge = |args: &[ValueId]| {
                    let Some(&arg) = args.get(pidx) else {
                        ok = false;
                        return;
                    };
                    if dom.dominates(hdr, pred) {
                        saw_back = true;
                        let step = int_adds.get(&arg).and_then(|&(x, y)| {
                            if x == pv {
                                const_ints.get(&y).copied()
                            } else if y == pv {
                                const_ints.get(&x).copied()
                            } else {
                                None
                            }
                        });
                        if let Some(s) = step
                            && s > 0
                            && s <= 1_000_000_000
                        {
                            max_step = max_step.max(s);
                        } else {
                            ok = false;
                        }
                    } else if let Some(&init) = const_ints.get(&arg)
                        && init >= 0
                    {
                        min_init = Some(min_init.map_or(init, |cur| cur.min(init)));
                    } else {
                        ok = false;
                    }
                };
                match &func.blocks[pred.index()].terminator {
                    Terminator::Jump(t, args) if *t == hdr => check_edge(args),
                    Terminator::Branch {
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                        ..
                    } => {
                        if *then_bb == hdr {
                            check_edge(then_args);
                        }
                        if *else_bb == hdr {
                            check_edge(else_args);
                        }
                    }
                    _ => {}
                }
                if !ok {
                    break;
                }
            }
            if ok
                && saw_back
                && let Some(init) = min_init
            {
                mono_ivs.insert(pv, (hdr, init, max_step));
            }
        }
    }

    // Iterative dominator-tree DFS with scoped `(lo, hi)` `i128` intervals.
    let mut intervals: FxHashMap<ValueId, (i128, i128)> = FxHashMap::default();
    let mut nonneg_floats: FxHashSet<ValueId> = FxHashSet::default();
    let mut pos_floats: FxHashSet<ValueId> = FxHashSet::default();

    enum Frame {
        Enter(BlockId),
        Restore(Vec<(ValueId, Option<(i128, i128)>)>),
    }

    let tighten = |intervals: &mut FxHashMap<ValueId, (i128, i128)>,
                   saved: &mut Vec<(ValueId, Option<(i128, i128)>)>,
                   v: ValueId,
                   new_lo: i128,
                   new_hi: i128| {
        let prev = intervals.get(&v).copied();
        let (cur_lo, cur_hi) = prev.unwrap_or((I64_MIN_128, I64_MAX_128));
        let lo = cur_lo.max(new_lo);
        let hi = cur_hi.min(new_hi);
        if lo <= hi && prev != Some((lo, hi)) {
            saved.push((v, prev));
            intervals.insert(v, (lo, hi));
        }
    };

    let mut stack: Vec<Frame> = vec![Frame::Enter(BlockId(0))];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Restore(entries) => {
                for (v, old) in entries.into_iter().rev() {
                    if let Some(iv) = old {
                        intervals.insert(v, iv);
                    } else {
                        intervals.remove(&v);
                    }
                }
            }
            Frame::Enter(bid) => {
                let mut saved: Vec<(ValueId, Option<(i128, i128)>)> = Vec::new();

                // Apply dominating single-predecessor branch guard constraints.
                if dom.preds[bid.index()].len() == 1 {
                    let p = dom.preds[bid.index()][0];
                    if let Terminator::Branch {
                        cond,
                        then_bb,
                        else_bb,
                        ..
                    } = func.blocks[p.index()].terminator
                        && then_bb != else_bb
                        && let Some(&(raw_kind, a, b)) = int_cmps.get(&cond)
                    {
                        let kind = if bid == then_bb {
                            Some(raw_kind)
                        } else if bid == else_bb {
                            match raw_kind {
                                CmpKind::Lt => Some(CmpKind::GtE),
                                CmpKind::LtE => Some(CmpKind::Gt),
                                CmpKind::Gt => Some(CmpKind::LtE),
                                CmpKind::GtE => Some(CmpKind::Lt),
                                CmpKind::Eq => Some(CmpKind::NotEq),
                                CmpKind::NotEq => Some(CmpKind::Eq),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(k) = kind {
                            let ra = intervals.get(&a).copied();
                            let rb = intervals.get(&b).copied();
                            match k {
                                CmpKind::Lt => {
                                    if let Some((_, bhi)) = rb {
                                        tighten(
                                            &mut intervals,
                                            &mut saved,
                                            a,
                                            I64_MIN_128,
                                            bhi - 1,
                                        );
                                    }
                                    if let Some((alo, _)) = ra {
                                        tighten(
                                            &mut intervals,
                                            &mut saved,
                                            b,
                                            alo + 1,
                                            I64_MAX_128,
                                        );
                                    }
                                }
                                CmpKind::LtE => {
                                    if let Some((_, bhi)) = rb {
                                        tighten(&mut intervals, &mut saved, a, I64_MIN_128, bhi);
                                    }
                                    if let Some((alo, _)) = ra {
                                        tighten(&mut intervals, &mut saved, b, alo, I64_MAX_128);
                                    }
                                }
                                CmpKind::Gt => {
                                    if let Some((blo, _)) = rb {
                                        tighten(
                                            &mut intervals,
                                            &mut saved,
                                            a,
                                            blo + 1,
                                            I64_MAX_128,
                                        );
                                    }
                                    if let Some((_, ahi)) = ra {
                                        tighten(
                                            &mut intervals,
                                            &mut saved,
                                            b,
                                            I64_MIN_128,
                                            ahi - 1,
                                        );
                                    }
                                }
                                CmpKind::GtE => {
                                    if let Some((blo, _)) = rb {
                                        tighten(&mut intervals, &mut saved, a, blo, I64_MAX_128);
                                    }
                                    if let Some((_, ahi)) = ra {
                                        tighten(&mut intervals, &mut saved, b, I64_MIN_128, ahi);
                                    }
                                }
                                CmpKind::Eq => {
                                    if let Some((blo, bhi)) = rb {
                                        tighten(&mut intervals, &mut saved, a, blo, bhi);
                                    }
                                    if let Some((alo, ahi)) = ra {
                                        tighten(&mut intervals, &mut saved, b, alo, ahi);
                                    }
                                }
                                _ => {}
                            }
                            // If `a` or `b` is a monotone non-negative loop IV of `p` with
                            // upper bound preventing `pv + step` wraparound, tighten its lower bound!
                            for cand in [a, b] {
                                if let Some(&(hdr, init, step)) = mono_ivs.get(&cand)
                                    && hdr == p
                                    && let Some((_, hi)) = intervals.get(&cand).copied()
                                    && hi <= I64_MAX_128 - i128::from(step)
                                {
                                    tighten(&mut intervals, &mut saved, cand, i128::from(init), hi);
                                }
                            }
                        }
                    }
                }

                // Walk instructions in `bid`, propagating intervals and non-zero floats.
                for inst in &func.blocks[bid.index()].insts {
                    let res = inst.result;
                    let new_iv = match inst.op {
                        IrOp::ConstInt(k) => Some((i128::from(k), i128::from(k))),
                        IrOp::Copy(x) => {
                            if nonzero.contains(&x) {
                                nonzero.insert(res);
                            }
                            if nonneg_floats.contains(&x) {
                                nonneg_floats.insert(res);
                            }
                            if pos_floats.contains(&x) {
                                pos_floats.insert(res);
                            }
                            intervals.get(&x).copied()
                        }
                        IrOp::IntAdd(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh))) => {
                                    let (lo, hi) = (al.saturating_add(bl), ah.saturating_add(bh));
                                    fits_i64(lo, hi).then_some((lo, hi))
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntSub(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh))) => {
                                    let (lo, hi) = (al.saturating_sub(bh), ah.saturating_sub(bl));
                                    fits_i64(lo, hi).then_some((lo, hi))
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntMul(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh))) => {
                                    let p1 = al.checked_mul(bl);
                                    let p2 = al.checked_mul(bh);
                                    let p3 = ah.checked_mul(bl);
                                    let p4 = ah.checked_mul(bh);
                                    if let (Some(c1), Some(c2), Some(c3), Some(c4)) =
                                        (p1, p2, p3, p4)
                                    {
                                        let lo = c1.min(c2).min(c3).min(c4);
                                        let hi = c1.max(c2).max(c3).max(c4);
                                        fits_i64(lo, hi).then_some((lo, hi))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntShr(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh)))
                                    if bl == bh && (0..63).contains(&bl) =>
                                {
                                    let s = bl as u32;
                                    Some((al >> s, ah >> s))
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntBitAnd(a, b) => {
                            if let Some((bl, bh)) = intervals.get(&b).copied()
                                && bl == bh
                                && bl >= 0
                            {
                                Some((0, bh))
                            } else if let Some((al, ah)) = intervals.get(&a).copied()
                                && al == ah
                                && al >= 0
                            {
                                Some((0, ah))
                            } else {
                                None
                            }
                        }
                        IrOp::IntFloorDiv(a, b) => {
                            match (intervals.get(&a).copied(), intervals.get(&b).copied()) {
                                (Some((al, ah)), Some((bl, bh))) if bl == bh && bl > 0 => {
                                    Some((al.div_euclid(bl), ah.div_euclid(bl)))
                                }
                                _ => None,
                            }
                        }
                        IrOp::IntMod(_, b) => {
                            if let Some((bl, bh)) = intervals.get(&b).copied()
                                && bl == bh
                                && bl > 0
                            {
                                Some((0, bl - 1))
                            } else {
                                None
                            }
                        }
                        IrOp::IntNeg(a) => intervals
                            .get(&a)
                            .copied()
                            .filter(|&(al, _)| al > I64_MIN_128)
                            .map(|(al, ah)| (-ah, -al)),
                        IrOp::ConstFloat(f) => {
                            if f.is_finite() {
                                if f > 0.0 {
                                    pos_floats.insert(res);
                                    nonneg_floats.insert(res);
                                    nonzero.insert(res);
                                } else if f == 0.0 {
                                    nonneg_floats.insert(res);
                                } else {
                                    nonzero.insert(res);
                                }
                            }
                            None
                        }
                        IrOp::IntToFloat(x) => {
                            if let Some((lo, hi)) = intervals.get(&x).copied() {
                                if lo >= 1 {
                                    pos_floats.insert(res);
                                    nonneg_floats.insert(res);
                                    nonzero.insert(res);
                                } else if lo >= 0 {
                                    nonneg_floats.insert(res);
                                } else if hi <= -1 {
                                    nonzero.insert(res);
                                }
                            }
                            None
                        }
                        IrOp::FloatNeg(x) => {
                            if nonzero.contains(&x) {
                                nonzero.insert(res);
                            }
                            None
                        }
                        IrOp::FloatAdd(a, b) => {
                            if (pos_floats.contains(&a) && nonneg_floats.contains(&b))
                                || (nonneg_floats.contains(&a) && pos_floats.contains(&b))
                            {
                                pos_floats.insert(res);
                                nonneg_floats.insert(res);
                                nonzero.insert(res);
                            } else if nonneg_floats.contains(&a) && nonneg_floats.contains(&b) {
                                nonneg_floats.insert(res);
                            }
                            None
                        }
                        _ => None,
                    };
                    if let Some((lo, hi)) = new_iv {
                        let prev = intervals.insert(res, (lo, hi));
                        saved.push((res, prev));
                    }
                }

                stack.push(Frame::Restore(saved));
                for &child in dom.children[bid.index()].iter().rev() {
                    stack.push(Frame::Enter(child));
                }
            }
        }
    }

    nonzero
}

/// Computes `Dyn` SSA value liveness and safe per-instruction temporary-drain positions.
///
/// Returns `(live_in_by_block, safe_drain_after_inst_by_block)` where `safe_drain_after[bb][i]`
/// is `true` iff no unpinned `Dyn` SSA register is live immediately after instruction `i` of `bb`.
/// Values stored into single-store non-cell `Dyn` locals (either in the defining block or in its
/// unique normal successor across a `CheckExc` guard, dominating every other use) are recognized
/// as `pinned_dyn` because the local slot owns a `+1` reference count until `frame_exit`.
pub fn compute_dyn_liveness(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    val_types: &FxHashMap<ValueId, IrType>,
) -> (
    FxHashMap<BlockId, FxHashSet<ValueId>>,
    FxHashMap<BlockId, Vec<bool>>,
) {
    let dom = VerifyDom::build(ir_fn);

    let mut store_counts = vec![0usize; ir_fn.locals.len()];
    let mut def_block: FxHashMap<ValueId, (BlockId, usize)> = FxHashMap::default();
    let mut pinned_dyn: FxHashSet<ValueId> = FxHashSet::default();
    let mut val_uses: FxHashMap<ValueId, Vec<(BlockId, usize)>> = FxHashMap::default();

    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        for (idx, inst) in bb.insts.iter().enumerate() {
            def_block.insert(inst.result, (bid, idx));
            match inst.op {
                IrOp::ConstNone | IrOp::BoxBool(_) | IrOp::BoxFloat(_) | IrOp::Param(_) => {
                    pinned_dyn.insert(inst.result);
                }
                IrOp::StoreLocal(loc, _) if loc.index() < store_counts.len() => {
                    store_counts[loc.index()] += 1;
                }
                _ => {}
            }
            inst.op.for_each_use(|u| {
                val_uses.entry(u).or_default().push((bid, idx));
            });
        }
        let term_pos = bb.insts.len();
        bb.terminator.for_each_use(|u| {
            val_uses.entry(u).or_default().push((bid, term_pos));
        });
    }

    let is_drain_barrier = |op: &IrOp| {
        matches!(
            op,
            IrOp::StoreLocal(_, _) | IrOp::StoreGlobal(_, _) | IrOp::DelGlobal(_)
        )
    };

    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        for (idx, inst) in bb.insts.iter().enumerate() {
            if let IrOp::StoreLocal(loc, val) = inst.op
                && loc.index() < ir_fn.locals.len()
                && !ir_fn.locals[loc.index()].is_cell
                && ir_fn.locals[loc.index()].ty == IrType::Dyn
                && store_counts[loc.index()] == 1
                && let Some(&(db, di)) = def_block.get(&val)
            {
                let safe_path = if db == bid {
                    di < idx
                        && !bb.insts[di + 1..idx]
                            .iter()
                            .any(|mid| is_drain_barrier(&mid.op))
                } else {
                    // Single-predecessor normal successor (e.g. `val = call(); CheckExc; br exc, bid; bid: StoreLocal(loc, val)`).
                    dom.preds.get(bid.index()).is_some_and(|ps| ps == &[db])
                        && !ir_fn.blocks[db.index()].insts[di + 1..]
                            .iter()
                            .any(|mid| is_drain_barrier(&mid.op))
                        && !bb.insts[..idx].iter().any(|mid| is_drain_barrier(&mid.op))
                };
                if safe_path {
                    let all_uses_dominated = val_uses.get(&val).is_none_or(|uses| {
                        uses.iter().all(|&(ub, ui)| {
                            if ub == bid {
                                ui >= idx
                            } else {
                                dom.dominates(bid, ub)
                            }
                        })
                    });
                    if all_uses_dominated {
                        pinned_dyn.insert(val);
                    }
                }
            }
        }
    }

    let is_dyn =
        |v: ValueId| val_types.get(&v).copied() == Some(IrType::Dyn) && !pinned_dyn.contains(&v);

    let mut block_uses: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut block_defs: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();

    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        let mut uses = FxHashSet::default();
        let mut defs = FxHashSet::default();
        for &(pv, pty) in &bb.params {
            if pty == IrType::Dyn {
                defs.insert(pv);
            }
        }
        for inst in &bb.insts {
            inst.op.for_each_use(|u| {
                if is_dyn(u) && !defs.contains(&u) {
                    uses.insert(u);
                }
            });
            if inst.ty == IrType::Dyn {
                defs.insert(inst.result);
            }
        }
        bb.terminator.for_each_use(|u| {
            if is_dyn(u) && !defs.contains(&u) {
                uses.insert(u);
            }
        });
        block_uses.insert(bid, uses);
        block_defs.insert(bid, defs);
    }

    let mut live_in: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut live_out: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    for &bid in rpo {
        live_in.insert(bid, FxHashSet::default());
        live_out.insert(bid, FxHashSet::default());
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &bid in rpo.iter().rev() {
            let bb = &ir_fn.blocks[bid.index()];
            let mut out = FxHashSet::default();
            bb.terminator.for_each_succ(|t| {
                if let Some(s) = live_in.get(&t) {
                    out.extend(s.iter().copied());
                }
            });

            let defs = &block_defs[&bid];
            let mut new_in = block_uses[&bid].clone();
            for &v in &out {
                if !defs.contains(&v) {
                    new_in.insert(v);
                }
            }

            if new_in != live_in[&bid] || out != live_out[&bid] {
                live_in.insert(bid, new_in);
                live_out.insert(bid, out);
                changed = true;
            }
        }
    }

    let mut safe_drain: FxHashMap<BlockId, Vec<bool>> = FxHashMap::default();
    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        let mut live = live_out[&bid].clone();
        bb.terminator.for_each_use(|u| {
            if is_dyn(u) {
                live.insert(u);
            }
        });
        let mut flags = vec![false; bb.insts.len()];
        for (i, inst) in bb.insts.iter().enumerate().rev() {
            flags[i] = live.is_empty();
            live.remove(&inst.result);
            inst.op.for_each_use(|u| {
                if is_dyn(u) {
                    live.insert(u);
                }
            });
        }
        safe_drain.insert(bid, flags);
    }

    (live_in, safe_drain)
}

/// Returns the set of `(backedge_bb, header_bb)` unconditional jump back-edges whose natural loop
/// body contains at least one block marked `true` in `block_may_alloc`.
///
/// This ensures loop-closing increment blocks (which themselves only execute `i += 1`) still drain
/// temporary objects allocated earlier in the same loop iteration (such as inside `if`/`else`
/// branches or loop body blocks), while keeping pure non-allocating numeric loops zero-FFI.
pub fn compute_backedge_loop_may_alloc(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    block_may_alloc: &[bool],
) -> FxHashSet<(BlockId, BlockId)> {
    let n = ir_fn.blocks.len();
    let mut rpo_pos: FxHashMap<BlockId, usize> = FxHashMap::default();
    for (idx, &bid) in rpo.iter().enumerate() {
        rpo_pos.insert(bid, idx);
    }
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for &bid in rpo {
        ir_fn.blocks[bid.index()].terminator.for_each_succ(|s| {
            if rpo_pos.contains_key(&s) && s.index() < n {
                preds[s.index()].push(bid);
            }
        });
    }

    let mut result: FxHashSet<(BlockId, BlockId)> = FxHashSet::default();
    for (rpo_idx, &bid) in rpo.iter().enumerate() {
        if let Terminator::Jump(target, _) = ir_fn.blocks[bid.index()].terminator
            && rpo_pos.get(&target).is_some_and(|&tp| tp <= rpo_idx)
        {
            let mut visited: FxHashSet<BlockId> = FxHashSet::default();
            visited.insert(target);
            let mut may_alloc = block_may_alloc
                .get(target.index())
                .copied()
                .unwrap_or(false);
            let mut worklist = Vec::new();
            if visited.insert(bid) {
                if block_may_alloc.get(bid.index()).copied().unwrap_or(false) {
                    may_alloc = true;
                }
                worklist.push(bid);
            }
            while !may_alloc && let Some(u) = worklist.pop() {
                for &p in &preds[u.index()] {
                    if visited.insert(p) {
                        if block_may_alloc.get(p.index()).copied().unwrap_or(false) {
                            may_alloc = true;
                            break;
                        }
                        worklist.push(p);
                    }
                }
            }
            if may_alloc {
                result.insert((bid, target));
            }
        }
    }
    result
}
