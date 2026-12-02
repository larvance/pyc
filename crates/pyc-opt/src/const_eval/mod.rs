//! Compile-time abstract constant evaluation (`--fconst-eval`) and zero-false-positive static
//! error diagnostics (`--static-errors=off|warn|error`).

pub mod diagnostics;
pub mod ops;

use pyc_ir::{BinOpKind, BlockId, IrFunction, IrInst, IrModule, IrOp, IrType, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::global_privatize::analysis::{ModuleEnvAnalysis, is_python_builtin_name};
use crate::mem2reg::DomTree;

use self::ops::{
    AbstractVal, ConstScalar, EvalOutcome, PyTypeTag, eval_binop, eval_cmp, eval_float_unary_math,
    eval_format_value, eval_str_getitem, eval_str_slice, eval_truthy, eval_unaryop,
    fits_inline_int,
};

pub use self::diagnostics::analyze_static_errors;

/// Computes conservative per-`ValueId` [`AbstractVal`]s for `func` by scanning reachable blocks
/// in RPO, tracking single-def / intra-block local values and literal container mutations.
pub(crate) fn infer_fn_abstract_vals(
    func: &IrFunction,
    global_aliases: Option<&FxHashMap<ValueId, ValueId>>,
) -> FxHashMap<ValueId, AbstractVal> {
    let mut vals: FxHashMap<ValueId, AbstractVal> = FxHashMap::default();
    if func.blocks.is_empty() {
        return vals;
    }

    // Track locals written only once outside loops, plus which literal containers get mutated.
    let mut stores_by_local: FxHashMap<u32, Vec<(BlockId, ValueId)>> = FxHashMap::default();
    let mut mutated_vals: FxHashSet<ValueId> = FxHashSet::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::StoreLocal(loc, v) => {
                    stores_by_local.entry(loc.0).or_default().push((bb.id, *v));
                }
                IrOp::ListAppend(c, _)
                | IrOp::TryListAppend(c, _)
                | IrOp::ListExtend(c, _)
                | IrOp::SetAdd(c, _)
                | IrOp::SetUpdate(c, _)
                | IrOp::DictSet(c, _, _)
                | IrOp::DictUpdate(c, _)
                | IrOp::SetItem(c, _, _)
                | IrOp::DelItem(c, _)
                | IrOp::SetAttr(c, _, _)
                | IrOp::DelAttr(c, _) => {
                    mutated_vals.insert(*c);
                }
                IrOp::CallMethod { obj, args, .. } => {
                    mutated_vals.insert(*obj);
                    for &a in args {
                        mutated_vals.insert(a);
                    }
                }
                IrOp::CallDyn { args, kw_vals, .. } => {
                    for &a in args {
                        mutated_vals.insert(a);
                    }
                    for &a in kw_vals {
                        mutated_vals.insert(a);
                    }
                }
                IrOp::CallDirect { args, .. } => {
                    for &a in args {
                        mutated_vals.insert(a);
                    }
                }
                IrOp::CallDynEx {
                    args_list,
                    kwargs_dict,
                    ..
                } => {
                    mutated_vals.insert(*args_list);
                    mutated_vals.insert(*kwargs_dict);
                }
                IrOp::StoreCell(_, v) => {
                    mutated_vals.insert(*v);
                }
                IrOp::StoreGlobal(_, v) if global_aliases.is_none() => {
                    mutated_vals.insert(*v);
                }
                _ => {}
            }
        }
    }

    // Propagate container mutations through Copy / StoreLocal / LoadLocal chains so we never
    // mistake a mutated list/dict for an unmutated literal!
    let mut alias_src: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::Copy(s) => {
                    alias_src.insert(inst.result, s);
                }
                IrOp::LoadLocal(loc) => {
                    if let Some(sts) = stores_by_local.get(&loc.0)
                        && sts.len() == 1
                    {
                        alias_src.insert(inst.result, sts[0].1);
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(ga) = global_aliases {
        for (&k, &v) in ga {
            alias_src.insert(k, v);
        }
    }
    for _ in 0..4 {
        let snapshot: Vec<ValueId> = mutated_vals.iter().copied().collect();
        let before = mutated_vals.len();
        for v in snapshot {
            if let Some(&src) = alias_src.get(&v) {
                mutated_vals.insert(src);
            }
        }
        if mutated_vals.len() == before {
            break;
        }
    }

    let dom = DomTree::build(func);
    // Compute loop blocks so single-store locals inside loops aren't blindly hoisted.
    let mut loop_bbs: FxHashSet<BlockId> = FxHashSet::default();
    for (_, bbs) in crate::global_privatize::find_natural_loops(func, &dom) {
        loop_bbs.extend(bbs);
    }

    // Seed block param types (unboxed params still have exact final PyTypeTag!).
    for bb in &func.blocks {
        for &(pv, pt) in &bb.params {
            let av = match pt {
                IrType::Int64 => AbstractVal::FinalType(PyTypeTag::Int),
                IrType::Float64 => AbstractVal::FinalType(PyTypeTag::Float),
                IrType::Bool => AbstractVal::FinalType(PyTypeTag::Bool),
                IrType::Dyn => AbstractVal::Unknown,
            };
            vals.insert(pv, av);
        }
    }

    // Two RPO passes allow single-def local propagation + chained constant folding.
    for _pass in 0..2 {
        for &bid in &dom.rpo {
            let bb = &func.blocks[bid.index()];
            let mut local_vals: FxHashMap<u32, AbstractVal> = FxHashMap::default();
            for inst in &bb.insts {
                if let Some(ga) = global_aliases
                    && let Some(&src) = ga.get(&inst.result)
                    && let Some(av) = vals.get(&src).cloned()
                {
                    vals.insert(inst.result, av);
                    continue;
                }
                let av = eval_inst_abstract(
                    inst,
                    &vals,
                    &local_vals,
                    &stores_by_local,
                    &loop_bbs,
                    &dom,
                    bid,
                    &mutated_vals,
                );
                if let IrOp::StoreLocal(loc, v) = inst.op {
                    let stored = vals.get(&v).cloned().unwrap_or(AbstractVal::Unknown);
                    local_vals.insert(loc.0, stored);
                }
                vals.insert(inst.result, av);
            }
        }
    }

    vals
}

#[allow(clippy::too_many_arguments)]
fn eval_inst_abstract(
    inst: &IrInst,
    vals: &FxHashMap<ValueId, AbstractVal>,
    local_vals: &FxHashMap<u32, AbstractVal>,
    stores_by_local: &FxHashMap<u32, Vec<(BlockId, ValueId)>>,
    loop_bbs: &FxHashSet<BlockId>,
    dom: &DomTree,
    cur_bb: BlockId,
    mutated_vals: &FxHashSet<ValueId>,
) -> AbstractVal {
    let get = |v: ValueId| -> &AbstractVal { vals.get(&v).unwrap_or(&AbstractVal::Unknown) };

    match &inst.op {
        IrOp::ConstInt(k) => AbstractVal::Int(*k),
        IrOp::ConstFloat(f) => AbstractVal::Float(*f),
        IrOp::ConstBool(b) => AbstractVal::Bool(*b),
        IrOp::ConstNone => AbstractVal::NoneVal,
        IrOp::ConstBigInt(_) => AbstractVal::FinalType(PyTypeTag::Int),
        IrOp::ConstStr(s) => AbstractVal::Str(s.clone()),
        IrOp::ConstBytes(b) => AbstractVal::Bytes(b.clone()),
        IrOp::Copy(s) => get(*s).clone(),
        IrOp::BoxInt(s) => match get(*s) {
            AbstractVal::Int(k) => AbstractVal::Int(*k),
            _ => AbstractVal::FinalType(PyTypeTag::Int),
        },
        IrOp::UnboxInt(s) => match get(*s) {
            AbstractVal::Int(k) => AbstractVal::Int(*k),
            AbstractVal::Bool(b) => AbstractVal::Int(if *b { 1 } else { 0 }),
            _ => AbstractVal::FinalType(PyTypeTag::Int),
        },
        IrOp::BoxFloat(s) | IrOp::UnboxFloat(s) => match get(*s) {
            AbstractVal::Float(f) => AbstractVal::Float(*f),
            _ => AbstractVal::FinalType(PyTypeTag::Float),
        },
        IrOp::BoxBool(s) | IrOp::UnboxBool(s) => match get(*s) {
            AbstractVal::Bool(b) => AbstractVal::Bool(*b),
            _ => AbstractVal::FinalType(PyTypeTag::Bool),
        },
        IrOp::IntToFloat(s) => match get(*s) {
            AbstractVal::Int(k) => AbstractVal::Float(*k as f64),
            AbstractVal::Bool(b) => AbstractVal::Float(if *b { 1.0 } else { 0.0 }),
            _ => AbstractVal::FinalType(PyTypeTag::Float),
        },
        IrOp::FloatToInt(s) => match get(*s) {
            AbstractVal::Float(f) if f.is_finite() => fits_inline_int(f.trunc() as i128)
                .map_or(AbstractVal::FinalType(PyTypeTag::Int), AbstractVal::Int),
            _ => AbstractVal::FinalType(PyTypeTag::Int),
        },
        IrOp::LoadLocal(loc) => {
            if let Some(av) = local_vals.get(&loc.0) {
                return av.clone();
            }
            if let Some(sts) = stores_by_local.get(&loc.0)
                && sts.len() == 1
                && !loop_bbs.contains(&sts[0].0)
                && dom.dominates(sts[0].0, cur_bb)
            {
                return get(sts[0].1).clone();
            }
            match inst.ty {
                IrType::Int64 => AbstractVal::FinalType(PyTypeTag::Int),
                IrType::Float64 => AbstractVal::FinalType(PyTypeTag::Float),
                IrType::Bool => AbstractVal::FinalType(PyTypeTag::Bool),
                IrType::Dyn => AbstractVal::Unknown,
            }
        }
        IrOp::MakeFunc { func: fid, .. } => AbstractVal::FinalType(PyTypeTag::Func(*fid)),
        IrOp::MakeTuple(elems) => AbstractVal::LiteralTuple(elems.clone()),
        IrOp::MakeList(elems) => AbstractVal::LiteralList {
            elems: elems.clone(),
            mutated: mutated_vals.contains(&inst.result),
        },
        IrOp::MakeSet(_) => AbstractVal::FinalType(PyTypeTag::Set),
        IrOp::MakeDict(pairs) => {
            let mut entries = Vec::with_capacity(pairs.len());
            let mut all_const = true;
            for &(k, v) in pairs {
                if let Some(ck) = get(k).as_const_key() {
                    if let Some((_, slot)) = entries.iter_mut().find(|(ek, _)| *ek == ck) {
                        *slot = v;
                    } else {
                        entries.push((ck, v));
                    }
                } else {
                    all_const = false;
                }
            }
            AbstractVal::LiteralDict {
                entries,
                all_keys_const: all_const,
                mutated: mutated_vals.contains(&inst.result),
            }
        }
        IrOp::MakeSlice(st, sp, step) => {
            let opt_i = |v: ValueId| -> Option<Option<i64>> {
                match get(v) {
                    AbstractVal::NoneVal => Some(None),
                    AbstractVal::Int(k) => Some(Some(*k)),
                    AbstractVal::Bool(b) => Some(Some(if *b { 1 } else { 0 })),
                    _ => None,
                }
            };
            if let (Some(a), Some(b), Some(c)) = (opt_i(*st), opt_i(*sp), opt_i(*step)) {
                AbstractVal::Slice(a, b, c)
            } else {
                AbstractVal::FinalType(PyTypeTag::Slice)
            }
        }
        IrOp::DynBinOp(kind, a, b) | IrOp::DynInplaceBinOp(kind, a, b) => {
            let la = get(*a);
            let rb = get(*b);
            match eval_binop(*kind, la, rb) {
                EvalOutcome::Const(c) => const_scalar_to_abstract(c),
                EvalOutcome::AlwaysRaises { .. } => AbstractVal::Unknown,
                EvalOutcome::Unknown => {
                    infer_binop_result_type(*kind, la.type_tag(), rb.type_tag())
                }
            }
        }
        IrOp::DynUnaryOp(kind, a) => match eval_unaryop(*kind, get(*a)) {
            EvalOutcome::Const(c) => const_scalar_to_abstract(c),
            EvalOutcome::AlwaysRaises { .. } => AbstractVal::Unknown,
            EvalOutcome::Unknown => match kind {
                pyc_ir::UnaryOpKind::Not => AbstractVal::FinalType(PyTypeTag::Bool),
                pyc_ir::UnaryOpKind::Invert => AbstractVal::FinalType(PyTypeTag::Int),
                pyc_ir::UnaryOpKind::Pos | pyc_ir::UnaryOpKind::Neg => match get(*a).type_tag() {
                    Some(PyTypeTag::Int | PyTypeTag::Bool) => {
                        AbstractVal::FinalType(PyTypeTag::Int)
                    }
                    Some(PyTypeTag::Float) => AbstractVal::FinalType(PyTypeTag::Float),
                    _ => AbstractVal::Unknown,
                },
            },
        },
        IrOp::DynCmp(kind, a, b) => match eval_cmp(*kind, get(*a), get(*b)) {
            EvalOutcome::Const(c) => const_scalar_to_abstract(c),
            EvalOutcome::AlwaysRaises { .. } => AbstractVal::Unknown,
            EvalOutcome::Unknown => AbstractVal::FinalType(PyTypeTag::Bool),
        },
        IrOp::DynTruthy(a) => match eval_truthy(get(*a)) {
            Some(b) => AbstractVal::Bool(b),
            None => AbstractVal::FinalType(PyTypeTag::Bool),
        },
        IrOp::FormatValue {
            value,
            conversion,
            spec,
        } => match eval_format_value(get(*value), *conversion, get(*spec)) {
            Some(s) => AbstractVal::Str(s),
            None => AbstractVal::FinalType(PyTypeTag::Str),
        },
        IrOp::StrConcat(parts) => {
            let mut out = String::new();
            let mut all_const = true;
            for &p in parts {
                if let AbstractVal::Str(s) = get(p) {
                    if out.len().saturating_add(s.len()) > ops::MAX_CONST_STR_BYTES {
                        all_const = false;
                        break;
                    }
                    out.push_str(s);
                } else {
                    all_const = false;
                    break;
                }
            }
            if all_const {
                AbstractVal::Str(out)
            } else {
                AbstractVal::FinalType(PyTypeTag::Str)
            }
        }
        IrOp::GetItem(obj, idx) => match (get(*obj), get(*idx)) {
            (AbstractVal::Str(s), idx_av) if idx_av.as_int_or_bool().is_some() => {
                if let Some(i) = idx_av.as_int_or_bool()
                    && let EvalOutcome::Const(c) = eval_str_getitem(s, i)
                {
                    const_scalar_to_abstract(c)
                } else {
                    AbstractVal::FinalType(PyTypeTag::Str)
                }
            }
            (AbstractVal::Str(s), AbstractVal::Slice(st, sp, step)) => {
                if let EvalOutcome::Const(c) = eval_str_slice(s, *st, *sp, *step) {
                    const_scalar_to_abstract(c)
                } else {
                    AbstractVal::FinalType(PyTypeTag::Str)
                }
            }
            (AbstractVal::LiteralTuple(elems), idx_av) => {
                if let Some(i) = idx_av.as_int_or_bool() {
                    let len = elems.len() as i64;
                    let r = if i < 0 { len + i } else { i };
                    if r >= 0 && r < len {
                        get(elems[r as usize]).clone()
                    } else {
                        AbstractVal::Unknown
                    }
                } else {
                    AbstractVal::Unknown
                }
            }
            (
                AbstractVal::LiteralDict {
                    entries, mutated, ..
                },
                idx_av,
            ) if !mutated => {
                if let Some(ck) = idx_av.as_const_key()
                    && let Some((_, vv)) = entries.iter().find(|(k, _)| *k == ck)
                {
                    get(*vv).clone()
                } else {
                    AbstractVal::Unknown
                }
            }
            _ => AbstractVal::Unknown,
        },
        IrOp::FastLen(v) | IrOp::SeqLen(v) => match get(*v) {
            AbstractVal::Str(s) => AbstractVal::Int(s.chars().count() as i64),
            AbstractVal::Bytes(b) => AbstractVal::Int(b.len() as i64),
            AbstractVal::LiteralTuple(elems) => AbstractVal::Int(elems.len() as i64),
            AbstractVal::LiteralList { elems, mutated } if !mutated => {
                AbstractVal::Int(elems.len() as i64)
            }
            AbstractVal::LiteralDict {
                entries,
                all_keys_const,
                mutated,
            } if !mutated && *all_keys_const => AbstractVal::Int(entries.len() as i64),
            _ => AbstractVal::FinalType(PyTypeTag::Int),
        },
        IrOp::FastOrd(v) => {
            if let AbstractVal::Str(s) = get(*v)
                && s.chars().count() == 1
                && let Some(ch) = s.chars().next()
            {
                AbstractVal::Int(i64::from(ch as u32))
            } else {
                AbstractVal::FinalType(PyTypeTag::Int)
            }
        }
        IrOp::FastChr(v) => {
            if let Some(k) = get(*v).as_int_or_bool()
                && (0..=0x10_FFFF).contains(&k)
                && let Some(ch) = char::from_u32(k as u32)
            {
                AbstractVal::Str(ch.to_string())
            } else {
                AbstractVal::FinalType(PyTypeTag::Str)
            }
        }
        IrOp::IntAdd(a, b) | IrOp::CheckedIntAdd(a, b) => {
            eval_unboxed_int(BinOpKind::Add, get(*a), get(*b))
        }
        IrOp::IntSub(a, b) | IrOp::CheckedIntSub(a, b) => {
            eval_unboxed_int(BinOpKind::Sub, get(*a), get(*b))
        }
        IrOp::IntMul(a, b) | IrOp::CheckedIntMul(a, b) => {
            eval_unboxed_int(BinOpKind::Mul, get(*a), get(*b))
        }
        IrOp::IntFloorDiv(a, b) => eval_unboxed_int(BinOpKind::FloorDiv, get(*a), get(*b)),
        IrOp::IntMod(a, b) => eval_unboxed_int(BinOpKind::Mod, get(*a), get(*b)),
        IrOp::IntBitAnd(a, b) => eval_unboxed_int(BinOpKind::BitAnd, get(*a), get(*b)),
        IrOp::IntBitOr(a, b) => eval_unboxed_int(BinOpKind::BitOr, get(*a), get(*b)),
        IrOp::IntBitXor(a, b) => eval_unboxed_int(BinOpKind::BitXor, get(*a), get(*b)),
        IrOp::IntShl(a, b) => eval_unboxed_int(BinOpKind::LShift, get(*a), get(*b)),
        IrOp::IntShr(a, b) => eval_unboxed_int(BinOpKind::RShift, get(*a), get(*b)),
        IrOp::IntNeg(a) => match get(*a) {
            AbstractVal::Int(k) => fits_inline_int(-(*k as i128))
                .map_or(AbstractVal::FinalType(PyTypeTag::Int), AbstractVal::Int),
            _ => AbstractVal::FinalType(PyTypeTag::Int),
        },
        IrOp::IntInvert(a) => match get(*a) {
            AbstractVal::Int(k) => AbstractVal::Int(!*k),
            _ => AbstractVal::FinalType(PyTypeTag::Int),
        },
        IrOp::IntCmp(kind, a, b) => match eval_cmp(*kind, get(*a), get(*b)) {
            EvalOutcome::Const(ConstScalar::Bool(res)) => AbstractVal::Bool(res),
            _ => AbstractVal::FinalType(PyTypeTag::Bool),
        },
        IrOp::FloatAdd(a, b) => eval_unboxed_float(BinOpKind::Add, get(*a), get(*b)),
        IrOp::FloatSub(a, b) => eval_unboxed_float(BinOpKind::Sub, get(*a), get(*b)),
        IrOp::FloatMul(a, b) => eval_unboxed_float(BinOpKind::Mul, get(*a), get(*b)),
        IrOp::FloatDiv(a, b) => eval_unboxed_float(BinOpKind::Div, get(*a), get(*b)),
        IrOp::FloatNeg(a) => match get(*a) {
            AbstractVal::Float(f) => AbstractVal::Float(-*f),
            _ => AbstractVal::FinalType(PyTypeTag::Float),
        },
        IrOp::FloatSqrt(a) => match get(*a) {
            AbstractVal::Float(f) if *f >= 0.0 && f.is_finite() => AbstractVal::Float(f.sqrt()),
            _ => AbstractVal::FinalType(PyTypeTag::Float),
        },
        IrOp::FloatUnaryMath(op, a) => match get(*a) {
            AbstractVal::Float(f) => eval_float_unary_math(*op, *f)
                .map_or(AbstractVal::FinalType(PyTypeTag::Float), AbstractVal::Float),
            _ => AbstractVal::FinalType(PyTypeTag::Float),
        },
        IrOp::FloatCmp(kind, a, b) => match eval_cmp(*kind, get(*a), get(*b)) {
            EvalOutcome::Const(ConstScalar::Bool(res)) => AbstractVal::Bool(res),
            _ => AbstractVal::FinalType(PyTypeTag::Bool),
        },
        IrOp::BoolNot(a) => match get(*a) {
            AbstractVal::Bool(b) => AbstractVal::Bool(!*b),
            _ => AbstractVal::FinalType(PyTypeTag::Bool),
        },
        IrOp::IsInt(_)
        | IrOp::IsFloat(_)
        | IrOp::IsBool(_)
        | IrOp::ValEqBits(_, _)
        | IrOp::IsSequence(_)
        | IrOp::IsMapping(_)
        | IrOp::IsInstanceBuiltin(_, _)
        | IrOp::CheckGlobalEpoch
        | IrOp::CheckTypeEpoch
        | IrOp::CheckExc => AbstractVal::FinalType(PyTypeTag::Bool),
        _ => match inst.ty {
            IrType::Int64 => AbstractVal::FinalType(PyTypeTag::Int),
            IrType::Float64 => AbstractVal::FinalType(PyTypeTag::Float),
            IrType::Bool => AbstractVal::FinalType(PyTypeTag::Bool),
            IrType::Dyn => AbstractVal::Unknown,
        },
    }
}

fn eval_unboxed_int(kind: BinOpKind, a: &AbstractVal, b: &AbstractVal) -> AbstractVal {
    if let (AbstractVal::Int(x), AbstractVal::Int(y)) = (a, b)
        && let EvalOutcome::Const(ConstScalar::Int(r)) =
            eval_binop(kind, &AbstractVal::Int(*x), &AbstractVal::Int(*y))
    {
        return AbstractVal::Int(r);
    }
    AbstractVal::FinalType(PyTypeTag::Int)
}

fn eval_unboxed_float(kind: BinOpKind, a: &AbstractVal, b: &AbstractVal) -> AbstractVal {
    if let (AbstractVal::Float(x), AbstractVal::Float(y)) = (a, b)
        && let EvalOutcome::Const(ConstScalar::Float(r)) =
            eval_binop(kind, &AbstractVal::Float(*x), &AbstractVal::Float(*y))
    {
        return AbstractVal::Float(r);
    }
    AbstractVal::FinalType(PyTypeTag::Float)
}

fn const_scalar_to_abstract(c: ConstScalar) -> AbstractVal {
    match c {
        ConstScalar::Int(k) => AbstractVal::Int(k),
        ConstScalar::Float(f) => AbstractVal::Float(f),
        ConstScalar::Bool(b) => AbstractVal::Bool(b),
        ConstScalar::Str(s) => AbstractVal::Str(s),
        ConstScalar::Bytes(b) => AbstractVal::Bytes(b),
        ConstScalar::NoneVal => AbstractVal::NoneVal,
    }
}

fn infer_binop_result_type(
    kind: BinOpKind,
    lt: Option<PyTypeTag>,
    rt: Option<PyTypeTag>,
) -> AbstractVal {
    let (Some(l), Some(r)) = (lt, rt) else {
        return AbstractVal::Unknown;
    };
    match kind {
        BinOpKind::Div if l.is_numeric() && r.is_numeric() => {
            AbstractVal::FinalType(PyTypeTag::Float)
        }
        BinOpKind::Add if l == PyTypeTag::Str && r == PyTypeTag::Str => {
            AbstractVal::FinalType(PyTypeTag::Str)
        }
        BinOpKind::Add if l == PyTypeTag::List && r == PyTypeTag::List => {
            AbstractVal::FinalType(PyTypeTag::List)
        }
        BinOpKind::Add if l == PyTypeTag::Tuple && r == PyTypeTag::Tuple => {
            AbstractVal::FinalType(PyTypeTag::Tuple)
        }
        BinOpKind::Mul
            if (l == PyTypeTag::Str && r.is_int_or_bool())
                || (l.is_int_or_bool() && r == PyTypeTag::Str) =>
        {
            AbstractVal::FinalType(PyTypeTag::Str)
        }
        _ if l.is_int_or_bool() && r.is_int_or_bool() => AbstractVal::FinalType(PyTypeTag::Int),
        _ if l.is_numeric() && r.is_numeric() => AbstractVal::FinalType(PyTypeTag::Float),
        _ => AbstractVal::Unknown,
    }
}

/// Folds compile-time constant Python operations, f-strings, string indexing/slicing, and
/// guaranteed built-in `TypeError`/`ZeroDivisionError`/`IndexError` raises across `module`.
/// Also eliminates unused `LoadGlobal(builtin)` in closed main modules (whose lookup can never
/// raise `NameError`).
pub fn eval_module_constants(module: &mut IrModule, env: Option<&ModuleEnvAnalysis>) -> bool {
    if module.uses_tracing || module.trace_enabled {
        return false;
    }
    let mut any_changed = false;
    for func in &mut module.functions {
        if eval_function_constants(func) {
            any_changed = true;
        }
    }
    if let Some(e) = env
        && e.is_closed_main
        && eliminate_unused_builtin_loads(module, e)
    {
        any_changed = true;
    }
    any_changed
}

fn eval_function_constants(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let vals = infer_fn_abstract_vals(func, None);
    let mut next_val = func.next_value;
    let mut changed = false;

    for bb in &mut func.blocks {
        let old_insts = std::mem::take(&mut bb.insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 4);
        let mut prev_always_raised = false;

        for inst in old_insts {
            if prev_always_raised && matches!(inst.op, IrOp::CheckExc) {
                new_insts.push(IrInst {
                    result: inst.result,
                    ty: IrType::Bool,
                    op: IrOp::ConstBool(true),
                });
                prev_always_raised = false;
                changed = true;
                continue;
            }
            prev_always_raised = false;

            if let Some(rewritten) = try_fold_inst(&inst, &vals, &mut next_val) {
                if rewritten
                    .last()
                    .is_some_and(|i| matches!(i.op, IrOp::RaiseStatic { .. }))
                {
                    prev_always_raised = true;
                }
                new_insts.extend(rewritten);
                changed = true;
            } else {
                new_insts.push(inst);
            }
        }
        bb.insts = new_insts;
    }

    if changed {
        func.next_value = next_val;
    }
    changed
}

fn emit_const_replacement(
    result: ValueId,
    ty: IrType,
    scalar: ConstScalar,
    next_val: &mut u32,
) -> Option<Vec<IrInst>> {
    match (ty, scalar) {
        (IrType::Int64, ConstScalar::Int(k)) => Some(vec![IrInst {
            result,
            ty: IrType::Int64,
            op: IrOp::ConstInt(k),
        }]),
        (IrType::Float64, ConstScalar::Float(f)) => Some(vec![IrInst {
            result,
            ty: IrType::Float64,
            op: IrOp::ConstFloat(f),
        }]),
        (IrType::Bool, ConstScalar::Bool(b)) => Some(vec![IrInst {
            result,
            ty: IrType::Bool,
            op: IrOp::ConstBool(b),
        }]),
        (IrType::Dyn, ConstScalar::Int(k)) => {
            let raw = ValueId(*next_val);
            *next_val = next_val.saturating_add(1);
            Some(vec![
                IrInst {
                    result: raw,
                    ty: IrType::Int64,
                    op: IrOp::ConstInt(k),
                },
                IrInst {
                    result,
                    ty: IrType::Dyn,
                    op: IrOp::BoxInt(raw),
                },
            ])
        }
        (IrType::Dyn, ConstScalar::Float(f)) => {
            let raw = ValueId(*next_val);
            *next_val = next_val.saturating_add(1);
            Some(vec![
                IrInst {
                    result: raw,
                    ty: IrType::Float64,
                    op: IrOp::ConstFloat(f),
                },
                IrInst {
                    result,
                    ty: IrType::Dyn,
                    op: IrOp::BoxFloat(raw),
                },
            ])
        }
        (IrType::Dyn, ConstScalar::Bool(b)) => {
            let raw = ValueId(*next_val);
            *next_val = next_val.saturating_add(1);
            Some(vec![
                IrInst {
                    result: raw,
                    ty: IrType::Bool,
                    op: IrOp::ConstBool(b),
                },
                IrInst {
                    result,
                    ty: IrType::Dyn,
                    op: IrOp::BoxBool(raw),
                },
            ])
        }
        (IrType::Dyn, ConstScalar::Str(s)) => Some(vec![IrInst {
            result,
            ty: IrType::Dyn,
            op: IrOp::ConstStr(s),
        }]),
        (IrType::Dyn, ConstScalar::Bytes(b)) => Some(vec![IrInst {
            result,
            ty: IrType::Dyn,
            op: IrOp::ConstBytes(b),
        }]),
        (IrType::Dyn, ConstScalar::NoneVal) => Some(vec![IrInst {
            result,
            ty: IrType::Dyn,
            op: IrOp::ConstNone,
        }]),
        _ => None,
    }
}

fn try_fold_inst(
    inst: &IrInst,
    vals: &FxHashMap<ValueId, AbstractVal>,
    next_val: &mut u32,
) -> Option<Vec<IrInst>> {
    let get = |v: ValueId| -> &AbstractVal { vals.get(&v).unwrap_or(&AbstractVal::Unknown) };

    match &inst.op {
        IrOp::DynBinOp(kind, a, b) | IrOp::DynInplaceBinOp(kind, a, b) => {
            match eval_binop(*kind, get(*a), get(*b)) {
                EvalOutcome::Const(c) => emit_const_replacement(inst.result, inst.ty, c, next_val),
                EvalOutcome::AlwaysRaises { exc_type, msg, .. } if inst.ty == IrType::Dyn => {
                    Some(vec![IrInst {
                        result: inst.result,
                        ty: IrType::Dyn,
                        op: IrOp::RaiseStatic {
                            exc_type: exc_type.to_owned(),
                            msg,
                        },
                    }])
                }
                _ => None,
            }
        }
        IrOp::DynUnaryOp(kind, a) => match eval_unaryop(*kind, get(*a)) {
            EvalOutcome::Const(c) => emit_const_replacement(inst.result, inst.ty, c, next_val),
            EvalOutcome::AlwaysRaises { exc_type, msg, .. } if inst.ty == IrType::Dyn => {
                Some(vec![IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: IrOp::RaiseStatic {
                        exc_type: exc_type.to_owned(),
                        msg,
                    },
                }])
            }
            _ => None,
        },
        IrOp::DynCmp(kind, a, b) => match eval_cmp(*kind, get(*a), get(*b)) {
            EvalOutcome::Const(c) => emit_const_replacement(inst.result, inst.ty, c, next_val),
            EvalOutcome::AlwaysRaises { exc_type, msg, .. } if inst.ty == IrType::Dyn => {
                Some(vec![IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: IrOp::RaiseStatic {
                        exc_type: exc_type.to_owned(),
                        msg,
                    },
                }])
            }
            _ => None,
        },
        IrOp::DynTruthy(a) => {
            let b = eval_truthy(get(*a))?;
            emit_const_replacement(inst.result, inst.ty, ConstScalar::Bool(b), next_val)
        }
        IrOp::FormatValue {
            value,
            conversion,
            spec,
        } => {
            let s = eval_format_value(get(*value), *conversion, get(*spec))?;
            emit_const_replacement(inst.result, inst.ty, ConstScalar::Str(s), next_val)
        }
        IrOp::StrConcat(parts) => {
            if parts.is_empty() {
                return emit_const_replacement(
                    inst.result,
                    inst.ty,
                    ConstScalar::Str(String::new()),
                    next_val,
                );
            }
            // Merge adjacent constant strings (and collapse completely if all parts are constant).
            let mut merged_insts: Vec<IrInst> = Vec::new();
            let mut new_parts: Vec<ValueId> = Vec::with_capacity(parts.len());
            let mut buf = String::new();
            let mut buf_count = 0usize;
            let mut buf_first_val = ValueId(0);
            let mut any_merged = false;

            let flush = |buf: &mut String,
                         buf_count: &mut usize,
                         first_val: ValueId,
                         new_parts: &mut Vec<ValueId>,
                         merged_insts: &mut Vec<IrInst>,
                         next_val: &mut u32,
                         any_merged: &mut bool| {
                if *buf_count == 0 {
                    return;
                }
                if *buf_count == 1 && !buf.is_empty() {
                    new_parts.push(first_val);
                } else if !buf.is_empty() {
                    let vid = ValueId(*next_val);
                    *next_val = next_val.saturating_add(1);
                    merged_insts.push(IrInst {
                        result: vid,
                        ty: IrType::Dyn,
                        op: IrOp::ConstStr(std::mem::take(buf)),
                    });
                    new_parts.push(vid);
                    *any_merged = true;
                } else {
                    *any_merged = true;
                }
                buf.clear();
                *buf_count = 0;
            };

            for &p in parts {
                if let AbstractVal::Str(s) = get(p)
                    && buf.len().saturating_add(s.len()) <= ops::MAX_CONST_STR_BYTES
                {
                    if buf_count == 0 {
                        buf_first_val = p;
                    }
                    buf.push_str(s);
                    buf_count += 1;
                    continue;
                }
                flush(
                    &mut buf,
                    &mut buf_count,
                    buf_first_val,
                    &mut new_parts,
                    &mut merged_insts,
                    next_val,
                    &mut any_merged,
                );
                new_parts.push(p);
            }
            if new_parts.is_empty() {
                return emit_const_replacement(
                    inst.result,
                    inst.ty,
                    ConstScalar::Str(buf),
                    next_val,
                );
            }
            flush(
                &mut buf,
                &mut buf_count,
                buf_first_val,
                &mut new_parts,
                &mut merged_insts,
                next_val,
                &mut any_merged,
            );
            if new_parts.len() == 1 && get(new_parts[0]).type_tag() == Some(PyTypeTag::Str) {
                merged_insts.push(IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: IrOp::Copy(new_parts[0]),
                });
                return Some(merged_insts);
            }
            if any_merged && new_parts.len() < parts.len() {
                merged_insts.push(IrInst {
                    result: inst.result,
                    ty: IrType::Dyn,
                    op: IrOp::StrConcat(new_parts),
                });
                return Some(merged_insts);
            }
            None
        }
        IrOp::GetItem(obj, idx) => match (get(*obj), get(*idx)) {
            (AbstractVal::Str(s), idx_av) if idx_av.as_int_or_bool().is_some() => {
                let i = idx_av.as_int_or_bool()?;
                match eval_str_getitem(s, i) {
                    EvalOutcome::Const(c) => {
                        emit_const_replacement(inst.result, inst.ty, c, next_val)
                    }
                    EvalOutcome::AlwaysRaises { exc_type, msg, .. } if inst.ty == IrType::Dyn => {
                        Some(vec![IrInst {
                            result: inst.result,
                            ty: IrType::Dyn,
                            op: IrOp::RaiseStatic {
                                exc_type: exc_type.to_owned(),
                                msg,
                            },
                        }])
                    }
                    _ => None,
                }
            }
            (AbstractVal::Str(s), AbstractVal::Slice(st, sp, step)) => {
                match eval_str_slice(s, *st, *sp, *step) {
                    EvalOutcome::Const(c) => {
                        emit_const_replacement(inst.result, inst.ty, c, next_val)
                    }
                    EvalOutcome::AlwaysRaises { exc_type, msg, .. } if inst.ty == IrType::Dyn => {
                        Some(vec![IrInst {
                            result: inst.result,
                            ty: IrType::Dyn,
                            op: IrOp::RaiseStatic {
                                exc_type: exc_type.to_owned(),
                                msg,
                            },
                        }])
                    }
                    _ => None,
                }
            }
            _ => None,
        },
        IrOp::FastLen(v) | IrOp::SeqLen(v) => {
            let n = match get(*v) {
                AbstractVal::Str(s) => Some(s.chars().count() as i64),
                AbstractVal::Bytes(b) => Some(b.len() as i64),
                AbstractVal::LiteralTuple(elems) => Some(elems.len() as i64),
                AbstractVal::LiteralList { elems, mutated } if !mutated => Some(elems.len() as i64),
                AbstractVal::LiteralDict {
                    entries,
                    all_keys_const,
                    mutated,
                } if !mutated && *all_keys_const => Some(entries.len() as i64),
                _ => None,
            }?;
            emit_const_replacement(inst.result, inst.ty, ConstScalar::Int(n), next_val)
        }
        IrOp::FastOrd(v) => {
            let AbstractVal::Str(s) = get(*v) else {
                return None;
            };
            if s.chars().count() == 1
                && let Some(ch) = s.chars().next()
            {
                emit_const_replacement(
                    inst.result,
                    inst.ty,
                    ConstScalar::Int(i64::from(ch as u32)),
                    next_val,
                )
            } else {
                None
            }
        }
        IrOp::FastChr(v) => {
            let k = get(*v).as_int_or_bool()?;
            if (0..=0x10_FFFF).contains(&k)
                && let Some(ch) = char::from_u32(k as u32)
            {
                emit_const_replacement(
                    inst.result,
                    inst.ty,
                    ConstScalar::Str(ch.to_string()),
                    next_val,
                )
            } else {
                None
            }
        }
        IrOp::FloatSqrt(a) => {
            let AbstractVal::Float(f) = get(*a) else {
                return None;
            };
            if *f >= 0.0 && f.is_finite() {
                emit_const_replacement(inst.result, inst.ty, ConstScalar::Float(f.sqrt()), next_val)
            } else {
                None
            }
        }
        IrOp::FloatUnaryMath(op, a) => {
            let AbstractVal::Float(f) = get(*a) else {
                return None;
            };
            let res = eval_float_unary_math(*op, *f)?;
            emit_const_replacement(inst.result, inst.ty, ConstScalar::Float(res), next_val)
        }
        IrOp::IntToFloat(a) => {
            let k = get(*a).as_int_or_bool()?;
            emit_const_replacement(inst.result, inst.ty, ConstScalar::Float(k as f64), next_val)
        }
        IrOp::IntCmp(kind, a, b) => match eval_cmp(*kind, get(*a), get(*b)) {
            EvalOutcome::Const(c) => emit_const_replacement(inst.result, inst.ty, c, next_val),
            _ => None,
        },
        IrOp::FloatCmp(kind, a, b) => match eval_cmp(*kind, get(*a), get(*b)) {
            EvalOutcome::Const(c) => emit_const_replacement(inst.result, inst.ty, c, next_val),
            _ => None,
        },
        _ => None,
    }
}

/// Replaces unused `LoadGlobal(builtin)` in closed main modules with `ConstNone` (and folds
/// their immediately paired `CheckExc` -> `ConstBool(false)`), since guaranteed-present Python
/// builtins can never raise `NameError`.
fn eliminate_unused_builtin_loads(module: &mut IrModule, env: &ModuleEnvAnalysis) -> bool {
    let mut changed = false;
    for func in &mut module.functions {
        let mut use_counts: FxHashMap<ValueId, usize> = FxHashMap::default();
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.op.for_each_use(|v| {
                    *use_counts.entry(v).or_insert(0) += 1;
                });
            }
            bb.terminator.for_each_use(|v| {
                *use_counts.entry(v).or_insert(0) += 1;
            });
        }
        for bb in &mut func.blocks {
            let mut prev_dropped = false;
            for inst in &mut bb.insts {
                if prev_dropped && matches!(inst.op, IrOp::CheckExc) {
                    inst.op = IrOp::ConstBool(false);
                    prev_dropped = false;
                    changed = true;
                    continue;
                }
                prev_dropped = false;
                if let IrOp::LoadGlobal(ref name) = inst.op
                    && use_counts.get(&inst.result).copied().unwrap_or(0) == 0
                    && is_python_builtin_name(name)
                    && !env.deleted_globals.contains(name)
                {
                    inst.op = IrOp::ConstNone;
                    prev_dropped = true;
                    changed = true;
                }
            }
        }
    }
    changed
}
