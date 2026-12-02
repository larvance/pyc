//! List comprehension fusion into single-pass `FusedBufEval` / preallocated buffer kernels.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId,
};

use super::SAFE_COMP_LEN;

/// Detects `out = MakeList([]); for i in range(0, n): out.append(f64_expr(a[i], b[i], ...))`
/// and transforms `out = MakeList([])` + `ListAppend(out, val)` inside a guarded preallocated
/// fast path using `BufAllocF64(n)` + `PinBuffer` + `SetItem` (which `loop_opt` then compiles into
/// a zero-bounds-check `BufLoadF64` + `FloatMul`/`FloatAdd` + `BufStoreF64` SIMD loop!).
/// Matched `MakeList([])` + counted `ListAppend` loop eligible for preallocated fusion.
struct CompSite {
    pre_bb: BlockId,
    header_bb: BlockId,
    out_loc: LocalId,
    cur_loc: LocalId,
    stop_loc: LocalId,
    app_bb: BlockId,
    app_ii: usize,
    app_val: ValueId,
    alloc_is_i64: bool,
}

pub(super) fn fuse_list_comprehensions(func: &mut IrFunction) -> bool {
    let mut changed = false;

    // Look for a block `pre_bb` that ends with:
    //   `ml = MakeList([]); StoreLocal(out_loc, ml); ... StoreLocal(__range_i, 0); StoreLocal(__range_stop, stop); jump header_bb`
    // where the loop at `header_bb` has ONE `ListAppend(LoadLocal(out_loc), val)` and NO other
    // modification to `out_loc`, and `val` is a float-like or int-like expression over `GetItem`s!
    let mut def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut def_ty: FxHashMap<ValueId, IrType> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_op.insert(inst.result, inst.op.clone());
            def_ty.insert(inst.result, inst.ty);
        }
    }

    let mut target_site: Option<CompSite> = None;

    for bb in &func.blocks {
        let Terminator::Jump(header_bb, _) = bb.terminator else {
            continue;
        };
        if header_bb == bb.id {
            continue;
        }
        // Check `bb` initializes an empty list `out_loc`, `__range_i = 0`, and `__range_stop = stop`.
        let mut empty_list_loc: Option<LocalId> = None;
        let mut range_i_loc: Option<LocalId> = None;
        let mut range_stop_loc: Option<LocalId> = None;
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                if let Some(IrOp::MakeList(items)) = def_op.get(&val)
                    && items.is_empty()
                {
                    empty_list_loc = Some(loc);
                }
                let lname = &func.locals[loc.index()].name;
                if lname.starts_with("__range_i_")
                    && matches!(def_op.get(&val), Some(IrOp::ConstInt(0)))
                {
                    range_i_loc = Some(loc);
                } else if lname.starts_with("__range_stop_") {
                    range_stop_loc = Some(loc);
                }
            }
        }
        let (Some(out_loc), Some(cur_loc), Some(stop_loc)) =
            (empty_list_loc, range_i_loc, range_stop_loc)
        else {
            continue;
        };
        if func.locals[out_loc.index()].is_cell {
            continue;
        }

        // Verify `header_bb` is a simple `cur < stop` loop with a single `ListAppend(LoadLocal(out_loc), val)`
        // in its loop body and NO nested loops or other calls!
        let hbb = &func.blocks[header_bb.index()];
        let has_lt = hbb.insts.iter().any(|i| {
            matches!(
                i.op,
                IrOp::IntCmp(CmpKind::Lt, _, _) | IrOp::DynCmp(CmpKind::Lt, _, _)
            )
        });
        if !has_lt {
            continue;
        }

        // Walk reachable blocks from `header_bb` that loop back to `header_bb`.
        let loop_blocks = collect_simple_loop_blocks(func, header_bb);
        if loop_blocks.is_empty() || loop_blocks.contains(&bb.id) {
            continue;
        }

        let mut append_site: Option<(BlockId, usize, ValueId)> = None;
        let mut valid = true;
        let mut has_getitem = false;
        let mut has_float_hint = false;
        let mut has_int_hint = false;

        for &lb in &loop_blocks {
            for (ii, inst) in func.blocks[lb.index()].insts.iter().enumerate() {
                match &inst.op {
                    IrOp::ListAppend(arr, val) => {
                        if matches!(def_op.get(arr), Some(IrOp::LoadLocal(l)) if *l == out_loc) {
                            if append_site.is_some() {
                                valid = false;
                                break;
                            }
                            append_site = Some((lb, ii, *val));
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    IrOp::GetItem(_, _) => has_getitem = true,
                    IrOp::ConstFloat(_)
                    | IrOp::BoxFloat(_)
                    | IrOp::FloatAdd(_, _)
                    | IrOp::FloatSub(_, _)
                    | IrOp::FloatMul(_, _)
                    | IrOp::FloatDiv(_, _)
                    | IrOp::FloatCmp(_, _, _) => {
                        has_float_hint = true;
                    }
                    IrOp::DynBinOp(
                        BinOpKind::BitXor
                        | BinOpKind::BitAnd
                        | BinOpKind::BitOr
                        | BinOpKind::FloorDiv
                        | BinOpKind::Mod,
                        _,
                        _,
                    ) => {
                        has_int_hint = true;
                    }
                    IrOp::DynBinOp(BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul, a, b)
                    | IrOp::DynCmp(_, a, b) => {
                        if matches!(def_op.get(a), Some(IrOp::BoxInt(_)))
                            || matches!(def_op.get(b), Some(IrOp::BoxInt(_)))
                        {
                            has_int_hint = true;
                        }
                    }
                    IrOp::StoreLocal(loc, _) if *loc == out_loc => {
                        valid = false;
                        break;
                    }
                    IrOp::CallDirect { .. }
                    | IrOp::CallDyn { .. }
                    | IrOp::CallDynEx { .. }
                    | IrOp::SetItem(_, _, _)
                    | IrOp::DelItem(_, _)
                    | IrOp::StoreGlobal(_, _)
                    | IrOp::PinBuffer { .. }
                    | IrOp::BufAllocF64(_)
                    | IrOp::BufAllocI64(_) => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !valid {
                break;
            }
        }

        if valid
            && has_getitem
            && (has_float_hint || has_int_hint)
            && let Some((app_bb, app_ii, app_val)) = append_site
        {
            target_site = Some(CompSite {
                pre_bb: bb.id,
                header_bb,
                out_loc,
                cur_loc,
                stop_loc,
                app_bb,
                app_ii,
                app_val,
                alloc_is_i64: !has_float_hint && has_int_hint,
            });
            break;
        }
    }

    if let Some(CompSite {
        pre_bb,
        header_bb,
        out_loc,
        cur_loc,
        stop_loc,
        app_bb,
        app_ii,
        app_val,
        alloc_is_i64,
    }) = target_site
    {
        // Rewrite into a guarded preallocated fast path:
        //   Preheader: check `stop` is `i64` (via `IsInt` if `Dyn`) and `0 <= stop <= SAFE_COMP_LEN`.
        //   Fast path: `out_loc = BufAllocF64/I64(stop)` -> jump to cloned fast loop where `ListAppend(out, val)`
        //              is replaced by `SetItem(out, BoxInt(LoadLocal(cur_loc)), val)`!
        //              (Then `loop_opt` immediately sees a pure `SetItem`/`GetItem` loop on `out_loc`
        //               and all input buffers, pins them ALL, proves 1D BCE, and emits 100% unboxed
        //               `BufLoad*` + arithmetic + `BufStore*` with ZERO FFI calls!)
        //   Slow path: untouched original `header_bb` (`MakeList([])` + `ListAppend`)!
        let loop_blocks = collect_simple_loop_blocks(func, header_bb);
        let mut body_sorted: Vec<BlockId> = loop_blocks.iter().copied().collect();
        body_sorted.sort_by_key(|b| b.0);

        let guard_bb = func.new_block();
        let mut cur_g = guard_bb;
        let stop_i64_v = if func.locals[stop_loc.index()].ty == IrType::Int64 {
            func.emit(cur_g, IrType::Int64, IrOp::LoadLocal(stop_loc))
        } else {
            let dv = func.emit(cur_g, IrType::Dyn, IrOp::LoadLocal(stop_loc));
            let is_i = func.emit(cur_g, IrType::Bool, IrOp::IsInt(dv));
            let ub = func.new_block();
            func.terminate(
                cur_g,
                Terminator::Branch {
                    cond: is_i,
                    then_bb: ub,
                    else_bb: header_bb,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            cur_g = ub;
            func.emit(cur_g, IrType::Int64, IrOp::UnboxInt(dv))
        };

        let z0 = func.emit(cur_g, IrType::Int64, IrOp::ConstInt(0));
        let ge0 = func.emit(
            cur_g,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, stop_i64_v, z0),
        );
        let chk_hi = func.new_block();
        func.terminate(
            cur_g,
            Terminator::Branch {
                cond: ge0,
                then_bb: chk_hi,
                else_bb: header_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_g = chk_hi;

        let max_v = func.emit(cur_g, IrType::Int64, IrOp::ConstInt(SAFE_COMP_LEN));
        let le_max = func.emit(
            cur_g,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::LtE, stop_i64_v, max_v),
        );
        let alloc_bb = func.new_block();
        func.terminate(
            cur_g,
            Terminator::Branch {
                cond: le_max,
                then_bb: alloc_bb,
                else_bb: header_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );

        // Pre-allocate homogeneous `ListStorage::{Float64,Int64}` ONCE!
        let alloc_op = if alloc_is_i64 {
            IrOp::BufAllocI64(stop_i64_v)
        } else {
            IrOp::BufAllocF64(stop_i64_v)
        };
        let buf = func.emit(alloc_bb, IrType::Dyn, alloc_op);
        func.emit(alloc_bb, IrType::Dyn, IrOp::StoreLocal(out_loc, buf));

        // Captured (closure cell) variables that the loop only reads are hoisted ONCE into plain
        // locals for the fast clone so `loop_opt` sees loop-invariant `GetItem(LoadLocal(..), i)`
        // operands. (`LoadCell` never raises; the original slow loop keeps per-iteration cell reads.)
        let loop_stores_cell = body_sorted.iter().any(|b| {
            func.blocks[b.index()]
                .insts
                .iter()
                .any(|i| matches!(i.op, IrOp::StoreCell(_, _)))
        });
        let mut cell_hoist: FxHashMap<LocalId, LocalId> = FxHashMap::default();
        if !loop_stores_cell {
            let mut cell_locs: Vec<LocalId> = Vec::new();
            for &b in &body_sorted {
                for inst in &func.blocks[b.index()].insts {
                    if let IrOp::LoadCell(x) = inst.op
                        && let Some(IrOp::LoadLocal(cl)) = def_op.get(&x)
                        && func.locals[cl.index()].is_cell
                        && !cell_locs.contains(cl)
                    {
                        cell_locs.push(*cl);
                    }
                }
            }
            for cl in cell_locs {
                let tmp = func.new_local(
                    format!("__fused_cell_{}", func.locals.len()),
                    IrType::Dyn,
                    None,
                    false,
                    false,
                );
                let cv = func.emit(alloc_bb, IrType::Dyn, IrOp::LoadLocal(cl));
                let lv = func.emit(alloc_bb, IrType::Dyn, IrOp::LoadCell(cv));
                func.emit(alloc_bb, IrType::Dyn, IrOp::StoreLocal(tmp, lv));
                cell_hoist.insert(cl, tmp);
            }
        }

        // Clone `loop_blocks`, rewriting ONLY `ListAppend(out, val)` -> `SetItem(out, BoxInt(cur_loc), val)`!
        let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
        for &orig_b in &body_sorted {
            bb_map.insert(orig_b, func.new_block());
        }
        let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for &orig_b in &body_sorted {
            for inst in &func.blocks[orig_b.index()].insts {
                let nv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                val_map.insert(inst.result, nv);
            }
        }

        let snap: Vec<(BlockId, pyc_ir::BasicBlock)> = body_sorted
            .iter()
            .map(|&b| (b, func.blocks[b.index()].clone()))
            .collect();

        for (orig_b, obb) in snap {
            let nb = bb_map[&orig_b];
            let mut new_insts = Vec::with_capacity(obb.insts.len() + 3);
            for (ii, inst) in obb.insts.iter().enumerate() {
                let new_res = val_map[&inst.result];
                if orig_b == app_bb && ii == app_ii {
                    let mapped_arr = if let IrOp::ListAppend(arr, _) = inst.op {
                        val_map.get(&arr).copied().unwrap_or(arr)
                    } else {
                        app_val
                    };
                    let mapped_val = val_map.get(&app_val).copied().unwrap_or(app_val);
                    let raw_i = ValueId(func.next_value);
                    func.next_value = func.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: raw_i,
                        ty: IrType::Int64,
                        op: IrOp::LoadLocal(cur_loc),
                    });
                    let box_i = ValueId(func.next_value);
                    func.next_value = func.next_value.saturating_add(1);
                    new_insts.push(IrInst {
                        result: box_i,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(raw_i),
                    });
                    new_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::SetItem(mapped_arr, box_i, mapped_val),
                    });
                    continue;
                }
                if let IrOp::LoadCell(x) = inst.op
                    && let Some(IrOp::LoadLocal(cl)) = def_op.get(&x)
                    && let Some(&tmp) = cell_hoist.get(cl)
                {
                    new_insts.push(IrInst {
                        result: new_res,
                        ty: inst.ty,
                        op: IrOp::LoadLocal(tmp),
                    });
                    continue;
                }
                let mut op = inst.op.clone();
                crate::passes::visit_op_uses_mut_pub(&mut op, |u| {
                    if let Some(&mu) = val_map.get(u) {
                        *u = mu;
                    }
                });
                new_insts.push(IrInst {
                    result: new_res,
                    ty: inst.ty,
                    op,
                });
            }
            func.blocks[nb.index()].insts = new_insts;
            func.blocks[nb.index()].terminator = match obb.terminator {
                Terminator::Jump(t, _) => Terminator::jump(bb_map.get(&t).copied().unwrap_or(t)),
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                    ..
                } => Terminator::Branch {
                    cond: val_map.get(&cond).copied().unwrap_or(cond),
                    then_bb: bb_map.get(&then_bb).copied().unwrap_or(then_bb),
                    else_bb: bb_map.get(&else_bb).copied().unwrap_or(else_bb),
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
                Terminator::Return(rv) => {
                    Terminator::Return(val_map.get(&rv).copied().unwrap_or(rv))
                }
                Terminator::Unreachable => Terminator::Unreachable,
            };
        }

        let fast_header = bb_map[&header_bb];
        func.terminate(alloc_bb, Terminator::jump(fast_header));
        func.terminate(pre_bb, Terminator::jump(guard_bb));
        changed = true;
    }

    changed
}

pub(super) fn collect_simple_loop_blocks(func: &IrFunction, header: BlockId) -> FxHashSet<BlockId> {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for bb in &func.blocks {
        match bb.terminator {
            Terminator::Jump(t, _) if t.index() < n => preds[t.index()].push(bb.id),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb.index() < n {
                    preds[then_bb.index()].push(bb.id);
                }
                if else_bb.index() < n {
                    preds[else_bb.index()].push(bb.id);
                }
            }
            _ => {}
        }
    }
    // Find backedge predecessors of `header` that are reachable from `header` without leaving `bb0`.
    let mut reach = FxHashSet::default();
    let mut st = vec![header];
    reach.insert(header);
    while let Some(u) = st.pop() {
        match func.blocks[u.index()].terminator {
            Terminator::Jump(t, _) if t != BlockId(1) && reach.insert(t) => st.push(t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb != BlockId(1) && reach.insert(then_bb) {
                    st.push(then_bb);
                }
                if else_bb != BlockId(1) && reach.insert(else_bb) {
                    st.push(else_bb);
                }
            }
            _ => {}
        }
    }
    let tails: Vec<BlockId> = preds[header.index()]
        .iter()
        .copied()
        .filter(|p| reach.contains(p))
        .collect();
    if tails.is_empty() {
        return FxHashSet::default();
    }
    let mut body = FxHashSet::default();
    body.insert(header);
    let mut work = Vec::new();
    for t in tails {
        if body.insert(t) {
            work.push(t);
        }
    }
    while let Some(c) = work.pop() {
        for &p in &preds[c.index()] {
            if body.insert(p) {
                work.push(p);
            }
        }
    }
    body
}

// =========================================================================
// 3. Phase 30 Single-Pass Reduction Fusion (`sum`, `dot`, `norm2`, `min`, `max`)
// =========================================================================
