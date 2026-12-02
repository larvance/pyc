//! Shared loop-specialization helpers: scalar-kind inference, pinned buffer emitters,
//! range-bound detection, liveness analysis, and pure-callee loop inlining.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BasicBlock, BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator,
    ValueId,
};

use crate::passes::visit_op_uses_mut_pub;

use super::{
    BUF_KIND_BOOL, BUF_KIND_F32, BUF_KIND_F64, BUF_KIND_I32, BUF_KIND_I64, BUF_KIND_U8,
    ContainerKey, NaturalLoop, RangeLoopInfo, SAFE_IDX_BOUND, block_succs,
};

pub(super) fn kind_ir_type(kind: u8) -> IrType {
    match kind {
        BUF_KIND_BOOL => IrType::Bool,
        BUF_KIND_F64 => IrType::Float64,
        _ => IrType::Int64,
    }
}

pub(super) fn push_inst(
    func: &mut IrFunction,
    buf: &mut Vec<IrInst>,
    ty: IrType,
    op: IrOp,
) -> ValueId {
    let v = ValueId(func.next_value);
    func.next_value = func.next_value.saturating_add(1);
    buf.push(IrInst { result: v, ty, op });
    v
}

pub(super) fn emit_raw_i64_idx(
    func: &mut IrFunction,
    buf: &mut Vec<IrInst>,
    mapped_idx: ValueId,
    orig_idx: ValueId,
    orig_def_op: &FxHashMap<ValueId, IrOp>,
    orig_def_ty: &FxHashMap<ValueId, IrType>,
    val_map: &FxHashMap<ValueId, ValueId>,
) -> ValueId {
    if orig_def_ty.get(&orig_idx) == Some(&IrType::Int64) {
        return mapped_idx;
    }
    if let Some(IrOp::BoxInt(raw)) = orig_def_op.get(&orig_idx) {
        return val_map.get(raw).copied().unwrap_or(*raw);
    }
    push_inst(func, buf, IrType::Int64, IrOp::UnboxInt(mapped_idx))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_raw_store_val(
    func: &mut IrFunction,
    buf: &mut Vec<IrInst>,
    kind: u8,
    mapped_val: ValueId,
    orig_val: ValueId,
    orig_def_op: &FxHashMap<ValueId, IrOp>,
    orig_def_ty: &FxHashMap<ValueId, IrType>,
    val_map: &FxHashMap<ValueId, ValueId>,
) -> ValueId {
    match kind {
        BUF_KIND_BOOL => {
            if orig_def_ty.get(&orig_val) == Some(&IrType::Bool) {
                return mapped_val;
            }
            if let Some(IrOp::BoxBool(raw)) = orig_def_op.get(&orig_val) {
                return val_map.get(raw).copied().unwrap_or(*raw);
            }
            push_inst(func, buf, IrType::Bool, IrOp::UnboxBool(mapped_val))
        }
        BUF_KIND_I64 | BUF_KIND_U8 => {
            if orig_def_ty.get(&orig_val) == Some(&IrType::Int64) {
                return mapped_val;
            }
            if let Some(IrOp::BoxInt(raw)) = orig_def_op.get(&orig_val) {
                return val_map.get(raw).copied().unwrap_or(*raw);
            }
            push_inst(func, buf, IrType::Int64, IrOp::UnboxInt(mapped_val))
        }
        BUF_KIND_F64 => {
            if orig_def_ty.get(&orig_val) == Some(&IrType::Float64) {
                return mapped_val;
            }
            if let Some(IrOp::BoxFloat(raw)) = orig_def_op.get(&orig_val) {
                return val_map.get(raw).copied().unwrap_or(*raw);
            }
            push_inst(func, buf, IrType::Float64, IrOp::UnboxFloat(mapped_val))
        }
        _ => mapped_val,
    }
}

pub(super) fn emit_buf_load_raw(
    func: &mut IrFunction,
    buf: &mut Vec<IrInst>,
    kind: u8,
    ptr_v: ValueId,
    idx_v: ValueId,
) -> ValueId {
    match kind {
        BUF_KIND_BOOL => push_inst(func, buf, IrType::Bool, IrOp::BufLoadBool(ptr_v, idx_v)),
        BUF_KIND_I64 => push_inst(func, buf, IrType::Int64, IrOp::BufLoadI64(ptr_v, idx_v)),
        BUF_KIND_F64 => push_inst(func, buf, IrType::Float64, IrOp::BufLoadF64(ptr_v, idx_v)),
        BUF_KIND_I32 => push_inst(func, buf, IrType::Int64, IrOp::BufLoadI32(ptr_v, idx_v)),
        BUF_KIND_F32 => push_inst(func, buf, IrType::Float64, IrOp::BufLoadF32(ptr_v, idx_v)),
        _ => push_inst(func, buf, IrType::Int64, IrOp::BufLoadU8(ptr_v, idx_v)),
    }
}

pub(super) fn emit_unbox_kind(
    func: &mut IrFunction,
    bb: BlockId,
    kind: u8,
    dyn_val: ValueId,
) -> ValueId {
    match kind {
        BUF_KIND_BOOL => func.emit(bb, IrType::Bool, IrOp::UnboxBool(dyn_val)),
        BUF_KIND_F64 | BUF_KIND_F32 => func.emit(bb, IrType::Float64, IrOp::UnboxFloat(dyn_val)),
        _ => func.emit(bb, IrType::Int64, IrOp::UnboxInt(dyn_val)),
    }
}

pub(super) fn emit_buf_load_boxed(
    func: &mut IrFunction,
    buf: &mut Vec<IrInst>,
    out_res: ValueId,
    kind: u8,
    ptr_v: ValueId,
    idx_v: ValueId,
) {
    let raw = emit_buf_load_raw(func, buf, kind, ptr_v, idx_v);
    let box_op = match kind {
        BUF_KIND_BOOL => IrOp::BoxBool(raw),
        BUF_KIND_F64 | BUF_KIND_F32 => IrOp::BoxFloat(raw),
        _ => IrOp::BoxInt(raw),
    };
    buf.push(IrInst {
        result: out_res,
        ty: IrType::Dyn,
        op: box_op,
    });
}

pub(super) fn emit_buf_store(
    _func: &mut IrFunction,
    buf: &mut Vec<IrInst>,
    out_res: ValueId,
    kind: u8,
    ptr_v: ValueId,
    idx_v: ValueId,
    raw_val: ValueId,
) {
    let op = match kind {
        BUF_KIND_BOOL => IrOp::BufStoreBool(ptr_v, idx_v, raw_val),
        BUF_KIND_I64 => IrOp::BufStoreI64(ptr_v, idx_v, raw_val),
        BUF_KIND_F64 => IrOp::BufStoreF64(ptr_v, idx_v, raw_val),
        BUF_KIND_I32 => IrOp::BufStoreI32(ptr_v, idx_v, raw_val),
        BUF_KIND_F32 => IrOp::BufStoreF32(ptr_v, idx_v, raw_val),
        _ => IrOp::BufStoreU8(ptr_v, idx_v, raw_val),
    };
    buf.push(IrInst {
        result: out_res,
        ty: IrType::Dyn,
        op,
    });
}

pub(super) fn load_local_of(
    mut v: ValueId,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> Option<LocalId> {
    for _ in 0..4 {
        let inst = def_map.get(&v)?;
        match inst.op {
            IrOp::Copy(s) | IrOp::BoxInt(s) => v = s,
            IrOp::LoadLocal(loc) => return Some(loc),
            _ => return None,
        }
    }
    None
}

pub(super) fn const_i64_of(mut v: ValueId, def_map: &FxHashMap<ValueId, &IrInst>) -> Option<i64> {
    for _ in 0..4 {
        let inst = def_map.get(&v)?;
        match inst.op {
            IrOp::ConstInt(k) => return Some(k),
            IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s) => v = s,
            _ => return None,
        }
    }
    None
}

pub(super) fn is_range_or_int_val(
    v: ValueId,
    def_map: &FxHashMap<ValueId, &IrInst>,
    func: &IrFunction,
) -> bool {
    let Some(inst) = def_map.get(&v) else {
        return false;
    };
    if inst.ty == IrType::Int64 {
        return true;
    }
    match inst.op {
        IrOp::BoxInt(_) | IrOp::ConstInt(_) => true,
        IrOp::Copy(s) => is_range_or_int_val(s, def_map, func),
        IrOp::LoadLocal(loc) => func.locals[loc.index()].ty == IrType::Int64,
        _ => false,
    }
}

pub(super) fn is_int_like_expr<F>(
    v: ValueId,
    def_map: &FxHashMap<ValueId, &IrInst>,
    int_locals: &FxHashSet<LocalId>,
    i64_containers: &FxHashSet<ContainerKey>,
    resolve_container: &F,
    depth: u8,
) -> bool
where
    F: Fn(ValueId) -> Option<ContainerKey>,
{
    if depth == 0 {
        return false;
    }
    let Some(inst) = def_map.get(&v) else {
        return false;
    };
    if inst.ty == IrType::Int64 {
        return true;
    }
    match &inst.op {
        IrOp::BoxInt(_)
        | IrOp::ConstInt(_)
        | IrOp::SeqLen(_)
        | IrOp::CheckedIntAdd(_, _)
        | IrOp::CheckedIntSub(_, _)
        | IrOp::CheckedIntMul(_, _) => true,
        IrOp::Copy(s) | IrOp::DynUnaryOp(_, s) => is_int_like_expr(
            *s,
            def_map,
            int_locals,
            i64_containers,
            resolve_container,
            depth - 1,
        ),
        IrOp::LoadLocal(loc) => int_locals.contains(loc),
        IrOp::GetItem(arr, _) => {
            resolve_container(*arr).is_some_and(|k| i64_containers.contains(&k))
        }
        IrOp::CallDyn {
            callee, kw_names, ..
        } if kw_names.is_empty() => {
            matches!(
                def_map.get(callee).map(|i| &i.op),
                Some(IrOp::LoadGlobal(name)) if name == "len" || name == "int"
            )
        }
        IrOp::DynBinOp(
            BinOpKind::Add
            | BinOpKind::Sub
            | BinOpKind::Mul
            | BinOpKind::FloorDiv
            | BinOpKind::Mod
            | BinOpKind::BitAnd
            | BinOpKind::BitOr
            | BinOpKind::BitXor
            | BinOpKind::LShift
            | BinOpKind::RShift,
            a,
            b,
        )
        | IrOp::DynInplaceBinOp(
            BinOpKind::Add
            | BinOpKind::Sub
            | BinOpKind::Mul
            | BinOpKind::FloorDiv
            | BinOpKind::Mod
            | BinOpKind::BitAnd
            | BinOpKind::BitOr
            | BinOpKind::BitXor
            | BinOpKind::LShift
            | BinOpKind::RShift,
            a,
            b,
        ) => {
            is_int_like_expr(
                *a,
                def_map,
                int_locals,
                i64_containers,
                resolve_container,
                depth - 1,
            ) && is_int_like_expr(
                *b,
                def_map,
                int_locals,
                i64_containers,
                resolve_container,
                depth - 1,
            )
        }
        _ => false,
    }
}

pub(super) fn infer_direct_scalar_kind(
    v: ValueId,
    def_map: &FxHashMap<ValueId, &IrInst>,
    func: &IrFunction,
) -> Option<u8> {
    let inst = def_map.get(&v)?;
    match inst.ty {
        IrType::Bool => return Some(BUF_KIND_BOOL),
        IrType::Float64 => return Some(BUF_KIND_F64),
        IrType::Int64 => return Some(BUF_KIND_I64),
        IrType::Dyn => {}
    }
    match inst.op {
        IrOp::BoxBool(_) | IrOp::ConstBool(_) => Some(BUF_KIND_BOOL),
        IrOp::BoxFloat(_) | IrOp::ConstFloat(_) => Some(BUF_KIND_F64),
        IrOp::BoxInt(_)
        | IrOp::ConstInt(_)
        | IrOp::CheckedIntAdd(_, _)
        | IrOp::CheckedIntSub(_, _)
        | IrOp::CheckedIntMul(_, _) => Some(BUF_KIND_I64),
        IrOp::Copy(s) => infer_direct_scalar_kind(s, def_map, func),
        IrOp::LoadLocal(loc) => match func.locals[loc.index()].ty {
            IrType::Bool => Some(BUF_KIND_BOOL),
            IrType::Float64 => Some(BUF_KIND_F64),
            IrType::Int64 => Some(BUF_KIND_I64),
            IrType::Dyn => None,
        },
        _ => None,
    }
}

pub(super) fn infer_local_container_kind(
    func: &IrFunction,
    target_loc: LocalId,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> Option<u8> {
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op
                && loc == target_loc
                && let Some(def) = def_map.get(&val)
            {
                match &def.op {
                    IrOp::BufAllocF64(_) => return Some(BUF_KIND_F64),
                    IrOp::BufAllocI64(_) => return Some(BUF_KIND_I64),
                    IrOp::MakeList(items) if !items.is_empty() => {
                        return infer_direct_scalar_kind(items[0], def_map, func);
                    }
                    IrOp::DynBinOp(_, lhs, rhs) => {
                        for cand in [*lhs, *rhs] {
                            if let Some(d2) = def_map.get(&cand)
                                && let IrOp::MakeList(items) = &d2.op
                                && !items.is_empty()
                            {
                                return infer_direct_scalar_kind(items[0], def_map, func);
                            }
                        }
                    }
                    // Recognize `list(range(...))` -> `BUF_KIND_I64`!
                    IrOp::CallDyn {
                        callee,
                        args,
                        kw_names,
                        ..
                    } if kw_names.is_empty() && args.len() == 1 => {
                        if let Some(cdef) = def_map.get(callee)
                            && matches!(&cdef.op, IrOp::LoadGlobal(name) if name == "list")
                            && let Some(adef) = def_map.get(&args[0])
                            && let IrOp::CallDyn {
                                callee: inner_c, ..
                            } = &adef.op
                            && let Some(icdef) = def_map.get(inner_c)
                            && matches!(&icdef.op, IrOp::LoadGlobal(name) if name == "range")
                        {
                            return Some(BUF_KIND_I64);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    None
}

/// Computes locals that may be read on some path inside `lp.body` starting from `lp.header`
/// BEFORE being overwritten in `lp.body`.
pub(super) fn compute_loop_live_in(func: &IrFunction, lp: &NaturalLoop) -> FxHashSet<LocalId> {
    let mut live_in: FxHashMap<BlockId, FxHashSet<LocalId>> = FxHashMap::default();
    let mut live_out: FxHashMap<BlockId, FxHashSet<LocalId>> = FxHashMap::default();
    for &b in &lp.body {
        live_in.insert(b, FxHashSet::default());
        live_out.insert(b, FxHashSet::default());
    }

    loop {
        let mut changed = false;
        for &b in &lp.body {
            let mut out = FxHashSet::default();
            for s in block_succs(&func.blocks[b.index()]) {
                if let Some(sin) = live_in.get(&s) {
                    out.extend(sin.iter().copied());
                }
            }
            let mut cur = out.clone();
            for inst in func.blocks[b.index()].insts.iter().rev() {
                match inst.op {
                    IrOp::StoreLocal(l, _) => {
                        cur.remove(&l);
                    }
                    IrOp::LoadLocal(l) => {
                        cur.insert(l);
                    }
                    _ => {}
                }
            }
            if live_in.get(&b) != Some(&cur) || live_out.get(&b) != Some(&out) {
                live_in.insert(b, cur);
                live_out.insert(b, out);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    live_in.remove(&lp.header).unwrap_or_default()
}

/// Finds `Dyn` locals modified inside `lp.body` whose EVERY store is a bounded integer expression
/// (like `row_i = i * n` or inner `__range_stop_* = n`), safe to promote to `Int64` inside the fast loop.
pub(super) fn find_bounded_index_locals(
    func: &IrFunction,
    lp: &NaturalLoop,
    inv_ints: &FxHashSet<LocalId>,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> FxHashSet<LocalId> {
    let mut safe_base: FxHashSet<LocalId> = inv_ints.clone();
    for decl in &func.locals {
        if decl.ty == IrType::Int64 {
            safe_base.insert(decl.id);
        }
    }
    let mut res = FxHashSet::default();
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            if let IrOp::StoreLocal(loc, val) = inst.op
                && func.locals[loc.index()].ty == IrType::Dyn
                && is_bounded_idx_rhs(val, def_map, &safe_base)
            {
                res.insert(loc);
            }
        }
    }
    // Verify EVERY store to each candidate local in `lp.body` is bounded!
    res.retain(|&cand| {
        for &bid in &lp.body {
            for inst in &func.blocks[bid.index()].insts {
                if let IrOp::StoreLocal(loc, val) = inst.op
                    && loc == cand
                    && !is_bounded_idx_rhs(val, def_map, &safe_base)
                {
                    return false;
                }
            }
        }
        true
    });
    res
}

pub(super) fn is_bounded_idx_rhs(
    v: ValueId,
    def_map: &FxHashMap<ValueId, &IrInst>,
    safe_base: &FxHashSet<LocalId>,
) -> bool {
    let Some(inst) = def_map.get(&v) else {
        return false;
    };
    match inst.op {
        IrOp::Copy(s) | IrOp::BoxInt(s) => is_bounded_idx_rhs(s, def_map, safe_base),
        IrOp::ConstInt(k) => (0..=SAFE_IDX_BOUND).contains(&k),
        IrOp::LoadLocal(l) => safe_base.contains(&l),
        IrOp::DynBinOp(BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul, a, b) => {
            is_rank0_rhs(a, def_map, safe_base) && is_rank0_rhs(b, def_map, safe_base)
        }
        _ => false,
    }
}

pub(super) fn is_rank0_rhs(
    v: ValueId,
    def_map: &FxHashMap<ValueId, &IrInst>,
    safe_base: &FxHashSet<LocalId>,
) -> bool {
    let Some(inst) = def_map.get(&v) else {
        return false;
    };
    match inst.op {
        IrOp::Copy(s) | IrOp::BoxInt(s) => is_rank0_rhs(s, def_map, safe_base),
        IrOp::ConstInt(k) => (0..=SAFE_IDX_BOUND).contains(&k),
        IrOp::LoadLocal(l) => safe_base.contains(&l),
        _ => false,
    }
}

/// Detects clean `range` loops (1/2-arg positive step OR 3-arg variable step with `__range_pos_*`),
/// supporting both already-unboxed `__range_stop_*` AND preheader-guarded `Dyn` `__range_stop_*`,
/// plus collects user loop target locals (`i`, `j`) assigned strictly from `__range_i_*`.
pub(super) fn detect_range_loop_bounds(
    func: &IrFunction,
    lp: &NaturalLoop,
    inv_ints: &FxHashSet<LocalId>,
) -> Option<RangeLoopInfo> {
    let hbb = &func.blocks[lp.header.index()];
    let mut cmp_blocks: Vec<(&BasicBlock, Option<LocalId>)> = vec![(hbb, None)];

    // Check for 3-arg variable-step range header: `v = LoadLocal(__range_pos_*); branch v, pos_bb, neg_bb`.
    if let Terminator::Branch { cond, then_bb, .. } = hbb.terminator
        && lp.body.contains(&then_bb)
    {
        for inst in &hbb.insts {
            if inst.result == cond
                && let IrOp::LoadLocal(pos_loc) = inst.op
                && func.locals[pos_loc.index()].ty == IrType::Bool
                && func.locals[pos_loc.index()]
                    .name
                    .starts_with("__range_pos_")
            {
                cmp_blocks.push((&func.blocks[then_bb.index()], Some(pos_loc)));
            }
        }
    }

    let mut found: Option<(LocalId, LocalId, Option<LocalId>)> = None;
    for (cb, pos_loc) in cmp_blocks {
        let mut load_of: FxHashMap<ValueId, LocalId> = FxHashMap::default();
        for inst in &hbb.insts {
            match inst.op {
                IrOp::LoadLocal(l) => {
                    load_of.insert(inst.result, l);
                }
                IrOp::BoxInt(s) | IrOp::Copy(s) => {
                    if let Some(&l) = load_of.get(&s) {
                        load_of.insert(inst.result, l);
                    }
                }
                _ => {}
            }
        }
        for inst in &cb.insts {
            match inst.op {
                IrOp::LoadLocal(l) => {
                    load_of.insert(inst.result, l);
                }
                IrOp::BoxInt(s) | IrOp::Copy(s) => {
                    if let Some(&l) = load_of.get(&s) {
                        load_of.insert(inst.result, l);
                    }
                }
                IrOp::IntCmp(CmpKind::Lt, a, b) | IrOp::DynCmp(CmpKind::Lt, a, b) => {
                    if let (Some(&cl), Some(&sl)) = (load_of.get(&a), load_of.get(&b))
                        && func.locals[cl.index()].ty == IrType::Int64
                        && func.locals[cl.index()].name.starts_with("__range_i_")
                        && func.locals[sl.index()].name.starts_with("__range_stop_")
                        && (func.locals[sl.index()].ty == IrType::Int64 || inv_ints.contains(&sl))
                    {
                        found = Some((cl, sl, pos_loc));
                        break;
                    }
                }
                _ => {}
            }
        }
        if found.is_some() {
            break;
        }
    }

    let (cur_loc, stop_loc, step_pos_loc) = found?;

    // Verify `stop_loc` and `step_pos_loc` are never modified inside `lp.body`.
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            if let IrOp::StoreLocal(loc, _) = inst.op
                && (loc == stop_loc || step_pos_loc == Some(loc))
            {
                return None;
            }
        }
    }

    // Collect `target_locals`: `{ cur_loc }` plus any user loop var (`i`, `j`) whose ONLY store in
    // `lp.body` is directly `LoadLocal(cur_loc)`!
    let mut target_locals: FxHashSet<LocalId> = FxHashSet::default();
    target_locals.insert(cur_loc);

    let mut cur_loads: FxHashSet<ValueId> = FxHashSet::default();
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            match inst.op {
                IrOp::LoadLocal(l) if l == cur_loc => {
                    cur_loads.insert(inst.result);
                }
                IrOp::BoxInt(s) | IrOp::Copy(s) if cur_loads.contains(&s) => {
                    cur_loads.insert(inst.result);
                }
                _ => {}
            }
        }
    }
    let mut store_total: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut store_from_cur: FxHashMap<LocalId, u32> = FxHashMap::default();
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                *store_total.entry(loc).or_insert(0) += 1;
                if cur_loads.contains(&val) {
                    *store_from_cur.entry(loc).or_insert(0) += 1;
                }
            }
        }
    }
    for (loc, tot) in store_total {
        if tot > 0 && store_from_cur.get(&loc).copied().unwrap_or(0) == tot {
            target_locals.insert(loc);
        }
    }

    Some(RangeLoopInfo {
        cur_loc,
        stop_loc,
        step_pos_loc,
        target_locals,
    })
}

pub(super) fn is_direct_target_idx(
    mut idx: ValueId,
    targets: &FxHashSet<LocalId>,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> bool {
    for _ in 0..4 {
        let Some(inst) = def_map.get(&idx) else {
            return false;
        };
        match inst.op {
            IrOp::BoxInt(raw) | IrOp::Copy(raw) => idx = raw,
            IrOp::LoadLocal(loc) => return targets.contains(&loc),
            _ => return false,
        }
    }
    false
}

/// Checks whether a pure specialized scalar-returning callee can be safely inlined directly
/// into `loop_opt`'s fast loop without risking silent `i64` wrapping overflow!
pub(super) fn can_inline_pure_callee_in_fast_loop(
    callee: &IrFunction,
    arg_ranges: &[Option<(i128, i128)>],
) -> bool {
    if !callee.is_pure
        || !callee.is_specialized
        || callee.return_type == IrType::Dyn
        || callee.blocks.is_empty()
        || callee.blocks.len() > 16
        || callee.free_var_count != 0
    {
        return false;
    }
    let mut inst_count = 0usize;
    for bb in &callee.blocks {
        if !bb.params.is_empty() {
            return false;
        }
        for inst in &bb.insts {
            inst_count += 1;
            if inst_count > 48 {
                return false;
            }
            match &inst.op {
                IrOp::CallDirect { .. }
                | IrOp::CallDyn { .. }
                | IrOp::CallDynEx { .. }
                | IrOp::CallNative { .. }
                | IrOp::Raise(_)
                | IrOp::RaiseFrom(_, _)
                | IrOp::AssertFail(_)
                | IrOp::MakeGenerator { .. }
                | IrOp::GenSuspend { .. }
                | IrOp::PinBuffer { .. } => return false,
                _ => {}
            }
        }
    }
    crate::checked_i64::is_callee_overflow_free_under_ranges(callee, arg_ranges)
}

/// Inlines `callee` directly into `cur_fast_bb` of `caller`, returning the continuation block
/// whose first instruction binds `call_result` to the inlined return value!
pub(super) fn inline_pure_callee_in_fast_loop(
    caller: &mut IrFunction,
    cur_fast_bb: BlockId,
    mut cur_insts: Vec<IrInst>,
    callee: &IrFunction,
    mapped_args: &[ValueId],
    call_result: ValueId,
) -> BlockId {
    let cont_bb = caller.new_block();
    let ret_slot = caller.new_local(
        format!("__pin_inl_ret_{}", caller.locals.len()),
        callee.return_type,
        None,
        false,
        false,
    );

    // Remap callee locals to fresh locals in `caller`.
    let mut loc_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for decl in &callee.locals {
        let nl = caller.new_local(
            format!("__pin_inl_{}_{}", callee.name, decl.name),
            decl.ty,
            decl.annotated_ty,
            false,
            decl.is_cell,
        );
        loc_map.insert(decl.id, nl);
    }

    // Allocate fresh blocks for every block in `callee`.
    let mut cbb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for bb in &callee.blocks {
        let nb = caller.new_block();
        cbb_map.insert(bb.id, nb);
    }

    // Allocate fresh ValueIds for every instruction result in `callee`.
    let mut cval_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            let nv = ValueId(caller.next_value);
            caller.next_value = caller.next_value.saturating_add(1);
            cval_map.insert(inst.result, nv);
        }
    }

    // Finish `cur_fast_bb` by jumping into the cloned callee entry block.
    let callee_entry = cbb_map[&BlockId(0)];
    caller.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
    caller.blocks[cur_fast_bb.index()].terminator = Terminator::jump(callee_entry);

    // Clone every block of `callee`.
    for bb in &callee.blocks {
        let nb = cbb_map[&bb.id];
        let mut out_insts = Vec::with_capacity(bb.insts.len() + 2);
        for inst in &bb.insts {
            let nr = cval_map[&inst.result];
            if matches!(inst.op, IrOp::SetLine(_)) {
                out_insts.push(IrInst {
                    result: nr,
                    ty: IrType::Dyn,
                    op: IrOp::ConstNone,
                });
                continue;
            }
            if let IrOp::Param(idx) = inst.op {
                let arg_v = mapped_args.get(idx as usize).copied().unwrap_or(ValueId(0));
                out_insts.push(IrInst {
                    result: nr,
                    ty: inst.ty,
                    op: IrOp::Copy(arg_v),
                });
                continue;
            }
            let mut op = inst.op.clone();
            match &mut op {
                IrOp::LoadLocal(loc) | IrOp::StoreLocal(loc, _) => {
                    if let Some(&nl) = loc_map.get(loc) {
                        *loc = nl;
                    }
                }
                _ => {}
            }
            visit_op_uses_mut_pub(&mut op, |u| {
                if let Some(&nu) = cval_map.get(u) {
                    *u = nu;
                }
            });
            out_insts.push(IrInst {
                result: nr,
                ty: inst.ty,
                op,
            });
        }

        let term = match &bb.terminator {
            Terminator::Jump(t, _) => Terminator::jump(cbb_map.get(t).copied().unwrap_or(cont_bb)),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => Terminator::branch(
                cval_map.get(cond).copied().unwrap_or(*cond),
                cbb_map.get(then_bb).copied().unwrap_or(cont_bb),
                cbb_map.get(else_bb).copied().unwrap_or(cont_bb),
            ),
            Terminator::Return(rv) => {
                let mapped_rv = cval_map.get(rv).copied().unwrap_or(*rv);
                let store_r = ValueId(caller.next_value);
                caller.next_value = caller.next_value.saturating_add(1);
                out_insts.push(IrInst {
                    result: store_r,
                    ty: IrType::Dyn,
                    op: IrOp::StoreLocal(ret_slot, mapped_rv),
                });
                Terminator::jump(cont_bb)
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };
        caller.blocks[nb.index()].insts = out_insts;
        caller.blocks[nb.index()].terminator = term;
    }

    // Bind `call_result` at the top of `cont_bb`.
    caller.blocks[cont_bb.index()].insts.push(IrInst {
        result: call_result,
        ty: callee.return_type,
        op: IrOp::LoadLocal(ret_slot),
    });
    cont_bb
}
