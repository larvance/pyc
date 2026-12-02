//! Structural SSA IR verifier ensuring every module is well-formed before optimization and codegen.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{BlockId, IrFunction, IrModule, IrOp, IrType, Terminator, ValueId};

mod analysis;

pub use self::analysis::{
    compute_backedge_loop_may_alloc, compute_dyn_liveness, compute_nonzero_floats,
};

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

pub(super) struct VerifyDom {
    pub(super) reachable: Vec<bool>,
    pub(super) preds: Vec<Vec<BlockId>>,
    pub(super) children: Vec<Vec<BlockId>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl VerifyDom {
    pub(super) fn build(func: &IrFunction) -> Self {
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
                IrOp::FastPrint(args) => {
                    for &a in args {
                        check_val(a, Some(IrType::Dyn), "FastPrint arg", errors);
                    }
                }
                IrOp::RaiseStatic { .. } => {}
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
