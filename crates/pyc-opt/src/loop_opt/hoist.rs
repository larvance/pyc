//! Hoisting of native pinned-buffer `PinBuffer` and bounds guards across outer loops.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId};

use crate::passes::visit_op_uses_mut_pub;

use super::{
    BUF_KIND_F32, BUF_KIND_F64, BUF_KIND_I32, BUF_KIND_I64, BUF_KIND_U8, ContainerKey, NaturalLoop,
};

/// Phase 39: Loop-invariant `CallNative` buffer hoisting (`LICM`).
///
/// When a natural loop calls unboxed native buffer kernels (`IrOp::CallNative` with `Buf*`
/// parameters + `IrOp::SeqLen` length forwarding) on loop-invariant containers and performs no
/// Python mutations/calls that could resize or invalidate buffers, hoists `IrOp::PinBuffer` ONCE
/// into a guarded preheader and rewrites the cloned fast loop to pass raw `NativeTy::Ptr` +
/// hoisted `len_local` registers directly (zero runtime calls / zero arena locks per iteration).
/// Falls back cleanly to the 100% untouched original loop if any container fails `PinBuffer`.
pub(super) fn try_hoist_native_buf_loop(
    func: &mut IrFunction,
    lp: &NaturalLoop,
) -> Option<BlockId> {
    use pyc_ir::NativeTy;

    let buf_kind_of = |ty: NativeTy| -> Option<u8> {
        match ty {
            NativeTy::BufU8 => Some(BUF_KIND_U8),
            NativeTy::BufI32 => Some(BUF_KIND_I32),
            NativeTy::BufI64 => Some(BUF_KIND_I64),
            NativeTy::BufF32 => Some(BUF_KIND_F32),
            NativeTy::BufF64 => Some(BUF_KIND_F64),
            _ => None,
        }
    };

    let mut modified_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    let mut has_native_buf = false;

    for &bid in &lp.body {
        let bb = &func.blocks[bid.index()];
        if !bb.params.is_empty() {
            return None;
        }
        for inst in &bb.insts {
            loop_defs.insert(inst.result);
            match &inst.op {
                IrOp::StoreLocal(loc, _) => {
                    modified_locals.insert(*loc);
                }
                IrOp::CallNative { params, .. } => {
                    if params.iter().any(|&p| buf_kind_of(p).is_some()) {
                        has_native_buf = true;
                    }
                }
                IrOp::PinBuffer { .. }
                | IrOp::CallDyn { .. }
                | IrOp::CallDynEx { .. }
                | IrOp::CallDirect { .. }
                | IrOp::ListAppend(_, _)
                | IrOp::ListExtend(_, _)
                | IrOp::SetItem(_, _, _)
                | IrOp::DelItem(_, _)
                | IrOp::SetAttr(_, _, _)
                | IrOp::DelAttr(_, _)
                | IrOp::StoreGlobal(_, _)
                | IrOp::DelGlobal(_)
                | IrOp::MakeClass { .. }
                | IrOp::PrepareClass { .. }
                | IrOp::ImportModule(_)
                | IrOp::ImportFromAttr(_, _)
                | IrOp::ImportStar(_)
                | IrOp::StoreCell(_, _)
                | IrOp::MakeGenerator { .. }
                | IrOp::GenSuspend { .. }
                | IrOp::GenGetState(_)
                | IrOp::Raise(_)
                | IrOp::RaiseFrom(_, _)
                | IrOp::PushHandledExc(_)
                | IrOp::PopHandledExc
                | IrOp::FrameSetLocal(_, _)
                | IrOp::AssertFail(_) => return None,
                _ => {}
            }
        }
    }

    if !has_native_buf {
        return None;
    }

    let mut def_map: FxHashMap<ValueId, &IrInst> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_map.insert(inst.result, inst);
        }
    }

    let resolve_inv_container = |mut v: ValueId| -> Option<ContainerKey> {
        for _ in 0..4 {
            if !loop_defs.contains(&v) {
                if let Some(inst) = def_map.get(&v)
                    && let IrOp::LoadLocal(loc) = inst.op
                {
                    return (!modified_locals.contains(&loc)).then_some(ContainerKey::Local(loc));
                }
                return Some(ContainerKey::Val(v));
            }
            let inst = def_map.get(&v)?;
            match inst.op {
                IrOp::Copy(src) => v = src,
                IrOp::LoadLocal(loc) => {
                    return (!modified_locals.contains(&loc)).then_some(ContainerKey::Local(loc));
                }
                _ => return None,
            }
        }
        None
    };

    // Collect loop-invariant `(ContainerKey -> buf_kind)` across all `CallNative` sites in the loop.
    let mut containers: FxHashMap<ContainerKey, u8> = FxHashMap::default();
    let mut order: Vec<ContainerKey> = Vec::new();
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            if let IrOp::CallNative { params, args, .. } = &inst.op {
                for (&pty, &arg) in params.iter().zip(args.iter()) {
                    if let Some(kind) = buf_kind_of(pty)
                        && let Some(key) = resolve_inv_container(arg)
                    {
                        if let Some(&prev) = containers.get(&key) {
                            if prev != kind {
                                return None;
                            }
                        } else {
                            containers.insert(key, kind);
                            order.push(key);
                        }
                    }
                }
            }
        }
    }

    if order.is_empty() {
        return None;
    }

    // Pre-resolve original `ValueId -> ContainerKey` for every `CallNative` arg & `SeqLen` arg
    // before mutating `func`.
    let mut orig_val_key: FxHashMap<ValueId, ContainerKey> = FxHashMap::default();
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            match &inst.op {
                IrOp::CallNative { params, args, .. } => {
                    for (&pty, &arg) in params.iter().zip(args.iter()) {
                        if buf_kind_of(pty).is_some()
                            && let Some(key) = resolve_inv_container(arg)
                            && containers.contains_key(&key)
                        {
                            orig_val_key.insert(arg, key);
                        }
                    }
                }
                IrOp::SeqLen(v) => {
                    if let Some(key) = resolve_inv_container(*v)
                        && containers.contains_key(&key)
                    {
                        orig_val_key.insert(*v, key);
                    }
                }
                _ => {}
            }
        }
    }

    let body_sorted: Vec<BlockId> = {
        let mut v: Vec<BlockId> = lp.body.iter().copied().collect();
        v.sort_by_key(|b| b.0);
        v
    };

    // Allocate `(ptr_loc, len_loc)` for each hoisted container.
    let mut pin_locals: FxHashMap<ContainerKey, (LocalId, LocalId, u8)> = FxHashMap::default();
    for &ckey in &order {
        let kind = containers[&ckey];
        let tag = func.locals.len();
        let ptr_loc = func.new_local(
            format!("__npin_ptr_{tag}"),
            IrType::Int64,
            None,
            false,
            false,
        );
        let len_loc = func.new_local(
            format!("__npin_len_{tag}"),
            IrType::Int64,
            None,
            false,
            false,
        );
        pin_locals.insert(ckey, (ptr_loc, len_loc, kind));
    }

    // Build preheader guard chain (`guard_entry -> ... -> fast_header`, fallback -> `lp.header`).
    let guard_entry = func.new_block();
    let mut cur_guard = guard_entry;
    for &ckey in &order {
        let (ptr_loc, len_loc, kind) = pin_locals[&ckey];
        let c_val = match ckey {
            ContainerKey::Local(loc) => func.emit(cur_guard, IrType::Dyn, IrOp::LoadLocal(loc)),
            ContainerKey::Val(v) => v,
        };
        let ptr_v = func.emit(
            cur_guard,
            IrType::Int64,
            IrOp::PinBuffer {
                container: c_val,
                kind,
                writable: false,
                len_local: len_loc,
            },
        );
        func.emit(cur_guard, IrType::Dyn, IrOp::StoreLocal(ptr_loc, ptr_v));
        let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
        let ok = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::NotEq, ptr_v, zero),
        );
        let next_bb = func.new_block();
        func.terminate(cur_guard, Terminator::branch(ok, next_bb, lp.header));
        cur_guard = next_bb;
    }

    // Clone all blocks in `lp.body` into fresh fast-loop blocks.
    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &orig_bb in &body_sorted {
        let nb = func.new_block();
        bb_map.insert(orig_bb, nb);
        for inst in &func.blocks[orig_bb.index()].insts {
            let nv = ValueId(func.next_value);
            func.next_value = func.next_value.saturating_add(1);
            val_map.insert(inst.result, nv);
        }
    }

    let fast_header = bb_map[&lp.header];
    func.terminate(cur_guard, Terminator::jump(fast_header));

    for &orig_bb in &body_sorted {
        let nb = bb_map[&orig_bb];
        let orig_insts = func.blocks[orig_bb.index()].insts.clone();
        let orig_term = func.blocks[orig_bb.index()].terminator.clone();
        let mut out_insts: Vec<IrInst> = Vec::with_capacity(orig_insts.len() + 2);

        for inst in orig_insts {
            let nr = val_map[&inst.result];
            match inst.op {
                IrOp::SeqLen(orig_v) if orig_val_key.contains_key(&orig_v) => {
                    let key = orig_val_key[&orig_v];
                    let (_, len_loc, _) = pin_locals[&key];
                    out_insts.push(IrInst {
                        result: nr,
                        ty: IrType::Int64,
                        op: IrOp::LoadLocal(len_loc),
                    });
                }
                IrOp::CallNative {
                    lib,
                    sym,
                    mut params,
                    ret,
                    mut args,
                } => {
                    for (pty, arg) in params.iter_mut().zip(args.iter_mut()) {
                        let orig_arg = *arg;
                        if buf_kind_of(*pty).is_some()
                            && let Some(&key) = orig_val_key.get(&orig_arg)
                        {
                            let (ptr_loc, _, _) = pin_locals[&key];
                            let lv = ValueId(func.next_value);
                            func.next_value = func.next_value.saturating_add(1);
                            out_insts.push(IrInst {
                                result: lv,
                                ty: IrType::Int64,
                                op: IrOp::LoadLocal(ptr_loc),
                            });
                            *pty = NativeTy::Ptr;
                            *arg = lv;
                        } else if let Some(&mv) = val_map.get(&orig_arg) {
                            *arg = mv;
                        }
                    }
                    out_insts.push(IrInst {
                        result: nr,
                        ty: inst.ty,
                        op: IrOp::CallNative {
                            lib,
                            sym,
                            params,
                            ret,
                            args,
                        },
                    });
                }
                mut op => {
                    visit_op_uses_mut_pub(&mut op, |u| {
                        if let Some(&mv) = val_map.get(u) {
                            *u = mv;
                        }
                    });
                    out_insts.push(IrInst {
                        result: nr,
                        ty: inst.ty,
                        op,
                    });
                }
            }
        }

        let term = match orig_term {
            Terminator::Jump(t, args) => {
                let nt = bb_map.get(&t).copied().unwrap_or(t);
                let nargs = args
                    .into_iter()
                    .map(|v| val_map.get(&v).copied().unwrap_or(v))
                    .collect();
                Terminator::Jump(nt, nargs)
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                then_args,
                else_args,
            } => Terminator::Branch {
                cond: val_map.get(&cond).copied().unwrap_or(cond),
                then_bb: bb_map.get(&then_bb).copied().unwrap_or(then_bb),
                else_bb: bb_map.get(&else_bb).copied().unwrap_or(else_bb),
                then_args: then_args
                    .into_iter()
                    .map(|v| val_map.get(&v).copied().unwrap_or(v))
                    .collect(),
                else_args: else_args
                    .into_iter()
                    .map(|v| val_map.get(&v).copied().unwrap_or(v))
                    .collect(),
            },
            Terminator::Return(rv) => Terminator::Return(val_map.get(&rv).copied().unwrap_or(rv)),
            Terminator::Unreachable => Terminator::Unreachable,
        };
        func.blocks[nb.index()].insts = out_insts;
        func.blocks[nb.index()].terminator = term;
    }

    // Redirect all outside predecessors of `lp.header` to `guard_entry`.
    for &pred in &lp.outside_preds {
        match &mut func.blocks[pred.index()].terminator {
            Terminator::Jump(t, _) if *t == lp.header => *t = guard_entry,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == lp.header {
                    *then_bb = guard_entry;
                }
                if *else_bb == lp.header {
                    *else_bb = guard_entry;
                }
            }
            _ => {}
        }
    }

    Some(guard_entry)
}
