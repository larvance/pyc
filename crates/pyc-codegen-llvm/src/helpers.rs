//! Shared pure helper functions for LLVM IR emission, CFG traversal, and opcode encoding.

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrOp, IrType, Terminator, UnaryOpKind, ValueId,
};
use pyc_rt::ops::{
    BINOP_ADD, BINOP_BITAND, BINOP_BITOR, BINOP_BITXOR, BINOP_DIV, BINOP_FLOORDIV, BINOP_LSHIFT,
    BINOP_MATMULT, BINOP_MOD, BINOP_MUL, BINOP_POW, BINOP_RSHIFT, BINOP_SUB, CMP_EQ, CMP_GT,
    CMP_GTE, CMP_IN, CMP_IS, CMP_ISNOT, CMP_LT, CMP_LTE, CMP_NOTEQ, CMP_NOTIN, UNARY_INVERT,
    UNARY_NEG, UNARY_NOT, UNARY_POS,
};
use pyc_rt::val::PyVal;
use rustc_hash::{FxHashMap, FxHashSet};

pub(crate) fn next_tmp(c: &mut u32) -> u32 {
    let v = *c;
    *c = c.saturating_add(1);
    v
}

pub(crate) fn llvm_ty(ty: IrType) -> &'static str {
    match ty {
        IrType::Dyn | IrType::Int64 => "i64",
        IrType::Float64 => "double",
        IrType::Bool => "i8",
    }
}

pub(crate) fn default_llvm_val(ty: IrType) -> String {
    match ty {
        IrType::Dyn => (PyVal::NONE.to_bits() as i64).to_string(),
        IrType::Int64 | IrType::Bool => "0".to_owned(),
        IrType::Float64 => "0x0000000000000000".to_owned(),
    }
}

pub(crate) fn fmt_val(
    id: ValueId,
    expected: IrType,
    val_tys: &FxHashMap<ValueId, IrType>,
    imm_vals: &FxHashMap<ValueId, String>,
) -> String {
    if let Some(imm) = imm_vals.get(&id)
        && val_tys.get(&id) == Some(&expected)
    {
        return imm.clone();
    }
    if val_tys.contains_key(&id) {
        format!("%v{}", id.0)
    } else {
        default_llvm_val(expected)
    }
}

pub(crate) fn format_f64_hex(f: f64) -> String {
    format!("0x{:016X}", f.to_bits())
}

pub(crate) fn compute_max_pack_len(ir_fn: &IrFunction, ir_module: &pyc_ir::IrModule) -> usize {
    let mut m = 0usize;
    for bb in &ir_fn.blocks {
        for inst in &bb.insts {
            let n = match &inst.op {
                IrOp::MakeList(v) | IrOp::MakeTuple(v) | IrOp::MakeSet(v) | IrOp::StrConcat(v) => {
                    v.len()
                }
                IrOp::FastPrint(v) if v.len() > 1 => v.len(),
                IrOp::CallDyn { args, .. } | IrOp::CallMethod { args, .. } => args.len(),
                IrOp::CallDirect { func, args } => {
                    let is_pure_self = *func == ir_fn.id && ir_fn.is_pure;
                    let needs_epoch_fallback = !ir_module.clean_codegen
                        || ir_module
                            .functions
                            .get(func.index())
                            .is_none_or(|tf| tf.global_name.is_some());
                    if is_pure_self || !needs_epoch_fallback {
                        0
                    } else {
                        args.len()
                    }
                }
                IrOp::MakeFunc {
                    captures,
                    defaults,
                    param_names,
                    ..
                } => captures.len().max(defaults.len()).max(param_names.len()),
                IrOp::PrepareClass { bases, .. } | IrOp::MakeClass { bases, .. } => bases.len(),
                IrOp::MakeGenerator { init_args, .. } => init_args.len(),
                _ => 0,
            };
            m = m.max(n);
        }
    }
    m
}

/// Finds the final active LLVM basic-block label inside an emitted block chunk (accounting for
/// synthetic sub-labels like `ok_N:`, `bi_done_N:`, `ci_done_N:` created inside instruction lowering).
pub(crate) fn last_llvm_label(chunk: &str, bid: BlockId) -> String {
    for line in chunk.lines().rev() {
        if !line.starts_with(' ')
            && !line.starts_with('\t')
            && !line.starts_with(';')
            && let Some(lbl) = line.strip_suffix(':')
            && !lbl.is_empty()
        {
            return lbl.to_owned();
        }
    }
    format!("bb_{}", bid.0)
}

pub(crate) fn reachable_rpo(func: &IrFunction) -> Vec<BlockId> {
    let mut visited = FxHashSet::default();
    let mut postorder = Vec::with_capacity(func.blocks.len());
    let mut stack: Vec<(BlockId, bool)> = vec![(BlockId(0), false)];
    while let Some((bid, expanded)) = stack.pop() {
        if expanded {
            postorder.push(bid);
            continue;
        }
        if !visited.insert(bid) {
            continue;
        }
        stack.push((bid, true));
        if let Some(bb) = func.blocks.get(bid.index()) {
            match &bb.terminator {
                Terminator::Jump(t, _) => {
                    if !visited.contains(t) {
                        stack.push((*t, false));
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if !visited.contains(else_bb) {
                        stack.push((*else_bb, false));
                    }
                    if !visited.contains(then_bb) {
                        stack.push((*then_bb, false));
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
    }
    postorder.reverse();
    postorder
}

pub(crate) fn compute_live_setlines(
    ir_fn: &IrFunction,
    nonzero_floats: &FxHashSet<ValueId>,
) -> FxHashSet<ValueId> {
    let n = ir_fn.blocks.len();
    let mut live_in = vec![false; n];
    let mut live_out = vec![false; n];
    loop {
        let mut changed = false;
        for bi in (0..n).rev() {
            let bb = &ir_fn.blocks[bi];
            let out = match &bb.terminator {
                Terminator::Jump(t, _) => live_in.get(t.index()).copied().unwrap_or(false),
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    live_in.get(then_bb.index()).copied().unwrap_or(false)
                        || live_in.get(else_bb.index()).copied().unwrap_or(false)
                }
                Terminator::Return(_) | Terminator::Unreachable => false,
            };
            live_out[bi] = out;
            let mut cur = out;
            for inst in bb.insts.iter().rev() {
                if matches!(inst.op, IrOp::SetLine(_)) {
                    cur = false;
                } else if op_can_observe_line(&inst.op, nonzero_floats) {
                    cur = true;
                }
            }
            if cur != live_in[bi] {
                live_in[bi] = cur;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut live_ids = FxHashSet::default();
    for (bi, bb) in ir_fn.blocks.iter().enumerate() {
        let mut cur = live_out[bi];
        for inst in bb.insts.iter().rev() {
            if matches!(inst.op, IrOp::SetLine(_)) {
                if cur {
                    live_ids.insert(inst.result);
                }
                cur = false;
            } else if op_can_observe_line(&inst.op, nonzero_floats) {
                cur = true;
            }
        }
    }
    live_ids
}

/// Returns `false` for pure register-only instructions that cannot allocate heap temporaries.
pub(crate) fn op_may_alloc_temp(op: &IrOp) -> bool {
    !matches!(
        op,
        IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::Param(_)
            | IrOp::Copy(_)
            | IrOp::SetLine(_)
            | IrOp::LoadLocal(_)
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
            | IrOp::CheckGlobalEpoch
            | IrOp::CheckTypeEpoch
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
            | IrOp::IsStopIter(_)
            | IrOp::CheckExc
    )
}

pub(crate) fn op_can_observe_line(op: &IrOp, nonzero_floats: &FxHashSet<ValueId>) -> bool {
    if let IrOp::FloatDiv(_, b) = op
        && nonzero_floats.contains(b)
    {
        return false;
    }
    !matches!(
        op,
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
            | IrOp::LoadLocal(_)
            | IrOp::StoreLocal(_, _)
            | IrOp::LoadClosureEnv(_)
            | IrOp::BoxInt(_)
            | IrOp::UnboxInt(_)
            | IrOp::BoxFloat(_)
            | IrOp::UnboxFloat(_)
            | IrOp::BoxBool(_)
            | IrOp::UnboxBool(_)
            | IrOp::IntToFloat(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::IntNeg(_)
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntShl(_, _)
            | IrOp::IntShr(_, _)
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
            | IrOp::FastLen(_)
            | IrOp::FastOrd(_)
            | IrOp::IsInstanceBuiltin(_, _)
            | IrOp::PicMethodId { .. }
            | IrOp::PicPreload(_)
            | IrOp::ListIterNext(_, _)
            | IrOp::IsStopIter(_)
            | IrOp::TryListAppend(_, _)
            | IrOp::ValEqBits(_, _)
            | IrOp::PgoInit(_)
            | IrOp::PgoRecordParam { .. }
            | IrOp::PgoRecordBranch { .. }
            | IrOp::PgoRecordCall { .. }
            | IrOp::CheckedIntAdd(_, _)
            | IrOp::CheckedIntSub(_, _)
            | IrOp::CheckedIntMul(_, _)
            | IrOp::SetLine(_)
    )
}

pub(crate) fn encode_binop(k: BinOpKind) -> u8 {
    match k {
        BinOpKind::Add => BINOP_ADD,
        BinOpKind::Sub => BINOP_SUB,
        BinOpKind::Mul => BINOP_MUL,
        BinOpKind::Div => BINOP_DIV,
        BinOpKind::FloorDiv => BINOP_FLOORDIV,
        BinOpKind::Mod => BINOP_MOD,
        BinOpKind::Pow => BINOP_POW,
        BinOpKind::MatMult => BINOP_MATMULT,
        BinOpKind::BitAnd => BINOP_BITAND,
        BinOpKind::BitOr => BINOP_BITOR,
        BinOpKind::BitXor => BINOP_BITXOR,
        BinOpKind::LShift => BINOP_LSHIFT,
        BinOpKind::RShift => BINOP_RSHIFT,
    }
}

pub(crate) fn encode_unaryop(k: UnaryOpKind) -> u8 {
    match k {
        UnaryOpKind::Pos => UNARY_POS,
        UnaryOpKind::Neg => UNARY_NEG,
        UnaryOpKind::Invert => UNARY_INVERT,
        UnaryOpKind::Not => UNARY_NOT,
    }
}

pub(crate) fn encode_cmp(k: CmpKind) -> u8 {
    match k {
        CmpKind::Eq => CMP_EQ,
        CmpKind::NotEq => CMP_NOTEQ,
        CmpKind::Lt => CMP_LT,
        CmpKind::LtE => CMP_LTE,
        CmpKind::Gt => CMP_GT,
        CmpKind::GtE => CMP_GTE,
        CmpKind::Is => CMP_IS,
        CmpKind::IsNot => CMP_ISNOT,
        CmpKind::In => CMP_IN,
        CmpKind::NotIn => CMP_NOTIN,
    }
}
