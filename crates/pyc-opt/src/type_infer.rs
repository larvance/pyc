//! Lattice-based fixed-point static type inference for [`IrFunction`] and [`IrModule`].

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, FuncId, IrFunction, IrModule, IrOp, IrType, LocalId, Terminator,
    UnaryOpKind, ValueId,
};

/// 5-point abstract type lattice (`Bot < {Int64, Float64, Bool} < Dyn`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum LatticeType {
    /// Unreached / unconstrained bottom element.
    Bot,
    /// Proven 64-bit signed integer.
    Int64,
    /// Proven IEEE-754 double-precision float.
    Float64,
    /// Proven boolean.
    Bool,
    /// Dynamic / polymorphic / arbitrary-precision Python value (`PyVal`).
    Dyn,
}

impl LatticeType {
    /// Converts a concrete [`IrType`] into its corresponding lattice element.
    #[inline]
    pub const fn from_ir(ty: IrType) -> Self {
        match ty {
            IrType::Int64 => Self::Int64,
            IrType::Float64 => Self::Float64,
            IrType::Bool => Self::Bool,
            IrType::Dyn => Self::Dyn,
        }
    }

    /// Converts a lattice element to a concrete [`IrType`], mapping `Bot` to `Dyn`.
    #[inline]
    pub const fn to_ir(self) -> IrType {
        match self {
            Self::Int64 => IrType::Int64,
            Self::Float64 => IrType::Float64,
            Self::Bool => IrType::Bool,
            Self::Bot | Self::Dyn => IrType::Dyn,
        }
    }

    /// Returns `true` if this is a concrete unboxed scalar type (`Int64`, `Float64`, or `Bool`).
    #[inline]
    pub const fn is_unboxed(self) -> bool {
        matches!(self, Self::Int64 | Self::Float64 | Self::Bool)
    }

    /// Least upper bound (join) in the flat type lattice.
    #[inline]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => x,
            (Self::Int64, Self::Int64) => Self::Int64,
            (Self::Float64, Self::Float64) => Self::Float64,
            (Self::Bool, Self::Bool) => Self::Bool,
            _ => Self::Dyn,
        }
    }
}

/// Result of fixed-point type inference on a single [`IrFunction`].
#[derive(Clone, Debug)]
pub struct FnTypeInfo {
    pub val_types: FxHashMap<ValueId, LatticeType>,
    pub local_types: Vec<LatticeType>,
    pub return_type: LatticeType,
    pub unwind_blocks: FxHashSet<BlockId>,
}

impl FnTypeInfo {
    #[inline]
    pub fn val_type(&self, v: ValueId) -> LatticeType {
        self.val_types.get(&v).copied().unwrap_or(LatticeType::Dyn)
    }
}

/// Identifies blocks that are solely exception-unwind trampolines (dummy `Return` reached only
/// via `CheckExc`, `Raise`, or `AssertFail`).
pub fn find_unwind_blocks(func: &IrFunction) -> FxHashSet<BlockId> {
    let mut check_exc_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut exc_edges: FxHashSet<(BlockId, BlockId)> = FxHashSet::default();
    let mut all_preds: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();

    for bb in &func.blocks {
        let mut ended_with_raise = false;
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::CheckExc) {
                check_exc_vals.insert(inst.result);
            }
            if matches!(
                inst.op,
                IrOp::Raise(_) | IrOp::RaiseFrom(_, _) | IrOp::AssertFail(_)
            ) {
                ended_with_raise = true;
            }
        }
        match bb.terminator {
            Terminator::Jump(t, _) => {
                all_preds.entry(t).or_default().push(bb.id);
                if ended_with_raise {
                    exc_edges.insert((bb.id, t));
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => {
                all_preds.entry(then_bb).or_default().push(bb.id);
                all_preds.entry(else_bb).or_default().push(bb.id);
                if check_exc_vals.contains(&cond) {
                    exc_edges.insert((bb.id, then_bb));
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    let mut unwind = FxHashSet::default();
    for bb in &func.blocks {
        if bb.id == BlockId(0) {
            continue;
        }
        let is_dummy_ret = bb.insts.len() == 1
            && matches!(
                bb.insts[0].op,
                IrOp::ConstNone | IrOp::ConstInt(0) | IrOp::ConstFloat(_) | IrOp::ConstBool(false)
            )
            && matches!(bb.terminator, Terminator::Return(v) if v == bb.insts[0].result);
        if !is_dummy_ret {
            continue;
        }
        let preds = all_preds.get(&bb.id);
        let only_exc_preds = match preds {
            None => true,
            Some(ps) => ps.iter().all(|&p| exc_edges.contains(&(p, bb.id))),
        };
        if only_exc_preds {
            unwind.insert(bb.id);
        }
    }
    unwind
}

/// Detects integer locals participating in multiplicative/exponential self-recurrences
/// (`x = x * y`, `x = x << y`, `x = x + x`) so they stay `Dyn` for arbitrary-precision `BigInt` safety.
fn find_bigint_growth_locals(func: &IrFunction) -> FxHashSet<LocalId> {
    // Map every ValueId to the set of LocalIds it directly or transitively reads (within its def chain).
    let mut def_map: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_map.insert(inst.result, &inst.op);
        }
    }

    let mut pinned = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                let mut visited = FxHashSet::default();
                if expr_grows_exponentially_from(val, loc, &def_map, &mut visited, false) {
                    pinned.insert(loc);
                }
            }
        }
    }
    pinned
}

fn expr_grows_exponentially_from(
    val: ValueId,
    target_loc: LocalId,
    def_map: &FxHashMap<ValueId, &IrOp>,
    visited: &mut FxHashSet<ValueId>,
    under_growth_op: bool,
) -> bool {
    if !visited.insert(val) {
        return false;
    }
    let Some(op) = def_map.get(&val) else {
        return false;
    };
    match op {
        IrOp::LoadLocal(l) => under_growth_op && *l == target_loc,
        IrOp::Copy(v)
        | IrOp::BoxInt(v)
        | IrOp::UnboxInt(v)
        | IrOp::IntNeg(v)
        | IrOp::DynUnaryOp(UnaryOpKind::Neg | UnaryOpKind::Pos, v) => {
            expr_grows_exponentially_from(*v, target_loc, def_map, visited, under_growth_op)
        }
        IrOp::DynBinOp(BinOpKind::Mul | BinOpKind::LShift | BinOpKind::Pow, a, b)
        | IrOp::DynInplaceBinOp(BinOpKind::Mul | BinOpKind::LShift | BinOpKind::Pow, a, b)
        | IrOp::IntMul(a, b)
        | IrOp::IntShl(a, b) => {
            expr_grows_exponentially_from(*a, target_loc, def_map, visited, true)
                || expr_grows_exponentially_from(*b, target_loc, def_map, visited, true)
        }
        IrOp::DynBinOp(BinOpKind::Add, a, b)
        | IrOp::DynInplaceBinOp(BinOpKind::Add, a, b)
        | IrOp::IntAdd(a, b) => {
            // `x = x + x` doubles `x` every iteration -> exponential growth!
            let mut va = FxHashSet::default();
            let mut vb = FxHashSet::default();
            let a_uses = expr_reads_local(*a, target_loc, def_map, &mut va);
            let b_uses = expr_reads_local(*b, target_loc, def_map, &mut vb);
            if a_uses && b_uses {
                return true;
            }
            expr_grows_exponentially_from(*a, target_loc, def_map, visited, under_growth_op)
                || expr_grows_exponentially_from(*b, target_loc, def_map, visited, under_growth_op)
        }
        IrOp::DynBinOp(BinOpKind::Sub, a, b)
        | IrOp::DynInplaceBinOp(BinOpKind::Sub, a, b)
        | IrOp::IntSub(a, b) => {
            expr_grows_exponentially_from(*a, target_loc, def_map, visited, under_growth_op)
                || expr_grows_exponentially_from(*b, target_loc, def_map, visited, under_growth_op)
        }
        _ => false,
    }
}

fn expr_reads_local(
    val: ValueId,
    target_loc: LocalId,
    def_map: &FxHashMap<ValueId, &IrOp>,
    visited: &mut FxHashSet<ValueId>,
) -> bool {
    if !visited.insert(val) {
        return false;
    }
    let Some(op) = def_map.get(&val) else {
        return false;
    };
    match op {
        IrOp::LoadLocal(l) => *l == target_loc,
        IrOp::Copy(v) | IrOp::BoxInt(v) | IrOp::UnboxInt(v) => {
            expr_reads_local(*v, target_loc, def_map, visited)
        }
        _ => false,
    }
}

/// Builtin scalar coercion callable recognised by the optimizer (`float(x)`, `int(x)`, `bool(x)`).
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Coercion {
    /// Builtin `float`.
    Float,
    /// Builtin `int`.
    Int,
    /// Builtin `bool`.
    Bool,
}

/// Maps every `LoadGlobal("float" | "int" | "bool")` result of `func` to its [`Coercion`], provided
/// the module never rebinds those names (`IrFunction::builtin_coercions`).
pub fn coercion_callees(func: &IrFunction) -> FxHashMap<ValueId, Coercion> {
    let mut out = FxHashMap::default();
    if !func.builtin_coercions {
        return out;
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::LoadGlobal(name) = &inst.op {
                let c = match name.as_str() {
                    "float" => Coercion::Float,
                    "int" => Coercion::Int,
                    "bool" => Coercion::Bool,
                    _ => continue,
                };
                out.insert(inst.result, c);
            }
        }
    }
    out
}

/// Result lattice type of `coercion(arg)` for a scalar argument; `Dyn` when it needs the runtime.
///
/// `float(Int64|Float64)`, `int(Int64)` and `bool(Bool|Int64|Float64)` are pure scalar conversions
/// with CPython semantics. `int(Float64)` can overflow the machine word or raise, so it stays dynamic.
pub fn coercion_result(c: Coercion, arg: LatticeType) -> LatticeType {
    match (c, arg) {
        (_, LatticeType::Bot) => LatticeType::Bot,
        (Coercion::Float, LatticeType::Int64 | LatticeType::Float64) => LatticeType::Float64,
        (Coercion::Int, LatticeType::Int64) => LatticeType::Int64,
        (Coercion::Bool, LatticeType::Bool | LatticeType::Int64 | LatticeType::Float64) => {
            LatticeType::Bool
        }
        _ => LatticeType::Dyn,
    }
}

/// Runs fixed-point type inference on a single [`IrFunction`] given optional explicit parameter
/// type assumptions (used during specialization probing) and known module return types.
pub fn infer_function(
    func: &IrFunction,
    param_overrides: Option<&[LatticeType]>,
    known_returns: &FxHashMap<FuncId, LatticeType>,
) -> FnTypeInfo {
    let unwind_blocks = find_unwind_blocks(func);
    let growth_locals = find_bigint_growth_locals(func);
    let coercions = coercion_callees(func);

    let mut local_types = vec![LatticeType::Bot; func.locals.len()];
    for (idx, decl) in func.locals.iter().enumerate() {
        if decl.is_cell {
            local_types[idx] = LatticeType::Dyn;
        } else if decl.ty != IrType::Dyn {
            local_types[idx] = LatticeType::from_ir(decl.ty);
        }
    }

    let mut val_types: FxHashMap<ValueId, LatticeType> = FxHashMap::default();
    let mut self_return = LatticeType::Bot;

    // Fixed-point iteration (lattice height is 2, so convergence is fast; cap at 24 iterations).
    for _ in 0..24 {
        let mut changed = false;
        let mut iter_return = LatticeType::Bot;

        for bb in &func.blocks {
            let is_unwind = unwind_blocks.contains(&bb.id);
            for inst in &bb.insts {
                let inferred = infer_op(
                    &inst.op,
                    func,
                    param_overrides,
                    &val_types,
                    &local_types,
                    known_returns,
                    self_return,
                    &coercions,
                );
                let prev = val_types
                    .get(&inst.result)
                    .copied()
                    .unwrap_or(LatticeType::Bot);
                let next = prev.join(inferred);
                if next != prev {
                    val_types.insert(inst.result, next);
                    changed = true;
                }

                if let IrOp::StoreLocal(loc, src) = inst.op {
                    let src_ty = val_types.get(&src).copied().unwrap_or(LatticeType::Bot);
                    let loc_idx = loc.index();
                    if loc_idx < local_types.len() {
                        let prev_l = local_types[loc_idx];
                        let mut next_l = prev_l.join(src_ty);
                        // Keep self-multiplicative integer locals as `Dyn` for exact BigInt arithmetic!
                        if growth_locals.contains(&loc) && next_l == LatticeType::Int64 {
                            next_l = LatticeType::Dyn;
                        }
                        if next_l != prev_l {
                            local_types[loc_idx] = next_l;
                            changed = true;
                        }
                    }
                }
            }

            if !is_unwind && let Terminator::Return(v) = bb.terminator {
                let rty = val_types.get(&v).copied().unwrap_or(LatticeType::Bot);
                iter_return = iter_return.join(rty);
            }
        }

        let next_ret = self_return.join(iter_return);
        if next_ret != self_return {
            self_return = next_ret;
            changed = true;
        }

        if !changed {
            break;
        }
    }

    // Any local that was never stored (`Bot`) defaults safely to `Dyn`.
    for lt in &mut local_types {
        if *lt == LatticeType::Bot {
            *lt = LatticeType::Dyn;
        }
    }
    if self_return == LatticeType::Bot {
        self_return = LatticeType::Dyn;
    }

    FnTypeInfo {
        val_types,
        local_types,
        return_type: self_return,
        unwind_blocks,
    }
}

/// Runs inter-procedural fixed-point return-type inference across all functions in `module`.
pub fn infer_module(module: &IrModule) -> Vec<FnTypeInfo> {
    let mut known_returns: FxHashMap<FuncId, LatticeType> = FxHashMap::default();
    for f in &module.functions {
        if f.return_type != IrType::Dyn {
            known_returns.insert(f.id, LatticeType::from_ir(f.return_type));
        }
    }

    let mut infos = Vec::new();
    for _ in 0..8 {
        let mut changed = false;
        infos.clear();
        for func in &module.functions {
            let info = infer_function(func, None, &known_returns);
            let prev = known_returns
                .get(&func.id)
                .copied()
                .unwrap_or(LatticeType::Bot);
            let next = if func.return_type != IrType::Dyn {
                LatticeType::from_ir(func.return_type)
            } else {
                prev.join(info.return_type)
            };
            if next != prev {
                known_returns.insert(func.id, next);
                changed = true;
            }
            infos.push(info);
        }
        if !changed {
            break;
        }
    }
    infos
}

#[allow(clippy::too_many_arguments)]
fn infer_op(
    op: &IrOp,
    func: &IrFunction,
    param_overrides: Option<&[LatticeType]>,
    val_types: &FxHashMap<ValueId, LatticeType>,
    local_types: &[LatticeType],
    known_returns: &FxHashMap<FuncId, LatticeType>,
    self_return: LatticeType,
    coercions: &FxHashMap<ValueId, Coercion>,
) -> LatticeType {
    let vt = |v: ValueId| val_types.get(&v).copied().unwrap_or(LatticeType::Bot);

    match op {
        IrOp::ConstInt(_)
        | IrOp::UnboxInt(_)
        | IrOp::IntAdd(_, _)
        | IrOp::IntSub(_, _)
        | IrOp::IntMul(_, _)
        | IrOp::IntFloorDiv(_, _)
        | IrOp::IntMod(_, _)
        | IrOp::IntBitAnd(_, _)
        | IrOp::IntBitOr(_, _)
        | IrOp::IntBitXor(_, _)
        | IrOp::IntShl(_, _)
        | IrOp::IntShr(_, _)
        | IrOp::IntNeg(_)
        | IrOp::IntInvert(_)
        | IrOp::SeqLen(_)
        | IrOp::FastLen(_)
        | IrOp::FastOrd(_)
        | IrOp::IsInstanceBuiltin(_, _)
        | IrOp::PicMethodId { .. }
        | IrOp::FloatToInt(_)
        | IrOp::GenGetState(_)
        | IrOp::SumInit => LatticeType::Int64,

        IrOp::ConstFloat(_)
        | IrOp::UnboxFloat(_)
        | IrOp::IntToFloat(_)
        | IrOp::FloatAdd(_, _)
        | IrOp::FloatSub(_, _)
        | IrOp::FloatMul(_, _)
        | IrOp::FloatDiv(_, _)
        | IrOp::FloatNeg(_)
        | IrOp::FloatSqrt(_)
        | IrOp::FloatUnaryMath(_, _)
        | IrOp::FloatBinaryMath(_, _, _)
        | IrOp::FloatFma(_, _, _) => LatticeType::Float64,

        IrOp::ConstBool(_)
        | IrOp::UnboxBool(_)
        | IrOp::BoolNot(_)
        | IrOp::IntCmp(_, _, _)
        | IrOp::FloatCmp(_, _, _)
        | IrOp::DynTruthy(_)
        | IrOp::IsStopIter(_)
        | IrOp::IsSequence(_)
        | IrOp::IsMapping(_)
        | IrOp::CheckExc
        | IrOp::CheckGlobalEpoch
        | IrOp::CheckTypeEpoch
        | IrOp::BufLoadBool(_, _)
        | IrOp::IsInt(_)
        | IrOp::IsFloat(_)
        | IrOp::IsBool(_)
        | IrOp::TryListAppend(_, _)
        | IrOp::ValEqBits(_, _)
        | IrOp::ExcMatches(_, _) => LatticeType::Bool,

        IrOp::PinBuffer { .. }
        | IrOp::BufLoadI64(_, _)
        | IrOp::BufLoadU8(_, _)
        | IrOp::BufLoadI32(_, _) => LatticeType::Int64,
        IrOp::BufLoadF64(_, _) | IrOp::BufLoadF32(_, _) => LatticeType::Float64,
        IrOp::BufStoreBool(_, _, _)
        | IrOp::BufStoreI64(_, _, _)
        | IrOp::BufStoreF64(_, _, _)
        | IrOp::BufStoreU8(_, _, _)
        | IrOp::BufStoreI32(_, _, _)
        | IrOp::BufStoreF32(_, _, _)
        | IrOp::PgoInit(_)
        | IrOp::PgoRecordParam { .. }
        | IrOp::PgoRecordBranch { .. }
        | IrOp::PgoRecordCall { .. }
        | IrOp::BufAllocF64(_)
        | IrOp::BufAllocI64(_)
        | IrOp::FusedDotF64(_, _)
        | IrOp::FusedBufEval { .. }
        | IrOp::FusedBufReduce { .. }
        | IrOp::FusedBufWhere { .. } => LatticeType::Dyn,

        IrOp::BoxInt(v) => {
            if vt(*v) == LatticeType::Bot {
                LatticeType::Bot
            } else {
                LatticeType::Int64
            }
        }
        IrOp::BoxFloat(v) => {
            if vt(*v) == LatticeType::Bot {
                LatticeType::Bot
            } else {
                LatticeType::Float64
            }
        }
        IrOp::BoxBool(v) => {
            if vt(*v) == LatticeType::Bot {
                LatticeType::Bot
            } else {
                LatticeType::Bool
            }
        }

        IrOp::Copy(v) => vt(*v),

        IrOp::Param(idx) => {
            let i = *idx as usize;
            if let Some(ov) = param_overrides
                && let Some(&t) = ov.get(i)
            {
                return t;
            }
            func.param_types
                .get(i)
                .map_or(LatticeType::Dyn, |&t| LatticeType::from_ir(t))
        }

        IrOp::LoadLocal(loc) => local_types
            .get(loc.index())
            .copied()
            .unwrap_or(LatticeType::Dyn),

        IrOp::DynBinOp(kind, a, b) | IrOp::DynInplaceBinOp(kind, a, b) => {
            infer_dyn_binop(*kind, vt(*a), vt(*b))
        }

        IrOp::DynUnaryOp(kind, a) => match (kind, vt(*a)) {
            (_, LatticeType::Bot) => LatticeType::Bot,
            (UnaryOpKind::Pos | UnaryOpKind::Neg | UnaryOpKind::Invert, LatticeType::Int64) => {
                LatticeType::Int64
            }
            (UnaryOpKind::Pos | UnaryOpKind::Neg, LatticeType::Float64) => LatticeType::Float64,
            (UnaryOpKind::Not, _) => LatticeType::Bool,
            _ => LatticeType::Dyn,
        },

        IrOp::DynCmp(kind, a, b) => match (kind, vt(*a), vt(*b)) {
            (_, LatticeType::Bot, _) | (_, _, LatticeType::Bot) => LatticeType::Bot,
            (
                CmpKind::Eq
                | CmpKind::NotEq
                | CmpKind::Lt
                | CmpKind::LtE
                | CmpKind::Gt
                | CmpKind::GtE,
                LatticeType::Int64 | LatticeType::Float64,
                LatticeType::Int64 | LatticeType::Float64,
            ) => LatticeType::Bool,
            (CmpKind::Is | CmpKind::IsNot, _, _) => LatticeType::Bool,
            _ => LatticeType::Dyn,
        },

        IrOp::CallNative { ret, .. } => match ret.result_ir_type() {
            IrType::Int64 => LatticeType::Int64,
            IrType::Float64 => LatticeType::Float64,
            IrType::Bool => LatticeType::Bool,
            _ => LatticeType::Dyn,
        },

        IrOp::CallDyn {
            callee,
            args,
            kw_names,
            ..
        } if kw_names.is_empty() && args.len() == 1 && coercions.contains_key(callee) => coercions
            .get(callee)
            .map_or(LatticeType::Dyn, |c| coercion_result(*c, vt(args[0]))),

        IrOp::CallDirect { func: target, .. } => {
            if *target == func.id {
                self_return
            } else {
                known_returns
                    .get(target)
                    .copied()
                    .unwrap_or(LatticeType::Dyn)
            }
        }

        _ => LatticeType::Dyn,
    }
}

fn infer_dyn_binop(kind: BinOpKind, a: LatticeType, b: LatticeType) -> LatticeType {
    if a == LatticeType::Bot || b == LatticeType::Bot {
        return LatticeType::Bot;
    }
    match kind {
        BinOpKind::Div => match (a, b) {
            (
                LatticeType::Int64 | LatticeType::Float64,
                LatticeType::Int64 | LatticeType::Float64,
            ) => LatticeType::Float64,
            _ => LatticeType::Dyn,
        },
        BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul => match (a, b) {
            (LatticeType::Int64, LatticeType::Int64) => LatticeType::Int64,
            (LatticeType::Float64, LatticeType::Float64)
            | (LatticeType::Float64, LatticeType::Int64)
            | (LatticeType::Int64, LatticeType::Float64) => LatticeType::Float64,
            _ => LatticeType::Dyn,
        },
        BinOpKind::FloorDiv
        | BinOpKind::Mod
        | BinOpKind::BitAnd
        | BinOpKind::BitOr
        | BinOpKind::BitXor
        | BinOpKind::LShift
        | BinOpKind::RShift => match (a, b) {
            (LatticeType::Int64, LatticeType::Int64) => LatticeType::Int64,
            _ => LatticeType::Dyn,
        },
        BinOpKind::Pow | BinOpKind::MatMult => LatticeType::Dyn,
    }
}
