//! Masked conditional (`where`) list comprehension fusion (`FusedBufWhere`).

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, CmpKind, IrFunction, IrOp, IrType, LocalId, Terminator, ValueId};

use super::comp::collect_simple_loop_blocks;
use super::{
    FUSED_CMP_EQ, FUSED_CMP_GT, FUSED_CMP_GTE, FUSED_CMP_LT, FUSED_CMP_LTE, FUSED_CMP_NEQ,
    FUSED_WHERE_BUF_RHS, FUSED_WHERE_MASK_ONLY, SAFE_COMP_LEN,
};

#[derive(Copy, Clone, Debug)]
enum ContainerSrc {
    Local(LocalId),
    Cell(LocalId),
}

struct WhereCompSite {
    pre_bb: BlockId,
    header_bb: BlockId,
    exit_bb: BlockId,
    out_loc: LocalId,
    stop_loc: LocalId,
    cmp_tag: u8,
    a_src: ContainerSrc,
    b_src: Option<ContainerSrc>,
    x_src: Option<ContainerSrc>,
    y_src: Option<ContainerSrc>,
    thresh: f64,
}

pub(super) fn fuse_where_comprehensions(func: &mut IrFunction) -> bool {
    let mut changed = false;
    for _round in 0..8 {
        if !try_fuse_one_where_comprehension(func) {
            break;
        }
        changed = true;
    }
    changed
}

fn cmp_kind_to_tag(kind: CmpKind) -> Option<u8> {
    match kind {
        CmpKind::Gt => Some(FUSED_CMP_GT),
        CmpKind::Lt => Some(FUSED_CMP_LT),
        CmpKind::GtE => Some(FUSED_CMP_GTE),
        CmpKind::LtE => Some(FUSED_CMP_LTE),
        CmpKind::Eq => Some(FUSED_CMP_EQ),
        CmpKind::NotEq => Some(FUSED_CMP_NEQ),
        _ => None,
    }
}

fn flip_cmp_tag(tag: u8) -> u8 {
    match tag {
        FUSED_CMP_GT => FUSED_CMP_LT,
        FUSED_CMP_LT => FUSED_CMP_GT,
        FUSED_CMP_GTE => FUSED_CMP_LTE,
        FUSED_CMP_LTE => FUSED_CMP_GTE,
        other => other,
    }
}

fn emit_load_container(func: &mut IrFunction, bb: BlockId, src: ContainerSrc) -> ValueId {
    match src {
        ContainerSrc::Local(loc) => func.emit(bb, IrType::Dyn, IrOp::LoadLocal(loc)),
        ContainerSrc::Cell(cl) => {
            let cv = func.emit(bb, IrType::Dyn, IrOp::LoadLocal(cl));
            func.emit(bb, IrType::Dyn, IrOp::LoadCell(cv))
        }
    }
}

fn try_fuse_one_where_comprehension(func: &mut IrFunction) -> bool {
    let mut def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut const_f64: FxHashMap<ValueId, f64> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_op.insert(inst.result, inst.op.clone());
            match inst.op {
                IrOp::ConstFloat(f) => {
                    const_f64.insert(inst.result, f);
                }
                IrOp::ConstInt(k) => {
                    const_f64.insert(inst.result, k as f64);
                }
                _ => {}
            }
        }
    }
    for _ in 0..2 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrOp::BoxFloat(s) | IrOp::BoxInt(s) | IrOp::Copy(s) = inst.op
                    && let Some(&f) = const_f64.get(&s)
                {
                    const_f64.insert(inst.result, f);
                }
            }
        }
    }

    let mut target: Option<WhereCompSite> = None;

    for bb in &func.blocks {
        let Terminator::Jump(header_bb, _) = bb.terminator else {
            continue;
        };
        if header_bb == bb.id {
            continue;
        }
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
                if lname.starts_with("__range_i_") {
                    let is_zero = match def_op.get(&val) {
                        Some(IrOp::ConstInt(0)) => true,
                        Some(IrOp::BoxInt(inner)) => {
                            matches!(def_op.get(inner), Some(IrOp::ConstInt(0)))
                        }
                        _ => false,
                    };
                    if is_zero {
                        range_i_loc = Some(loc);
                    }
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

        let loop_blocks = collect_simple_loop_blocks(func, header_bb);
        if loop_blocks.is_empty() || loop_blocks.contains(&bb.id) {
            continue;
        }
        // Identify exit block from `header_bb` (`IntCmp(Lt)` / `DynCmp(Lt)` branch leaving loop,
        // allowing one `CheckExc` hop `header_bb -> cmp_truthy_bb -> (body_bb, exit_bb)`).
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
        let check_term_exit = |b: BlockId| -> Option<BlockId> {
            let Terminator::Branch {
                then_bb,
                else_bb,
                else_args,
                ..
            } = &func.blocks[b.index()].terminator
            else {
                return None;
            };
            if loop_blocks.contains(then_bb)
                && !loop_blocks.contains(else_bb)
                && *else_bb != BlockId(1)
                && else_args.is_empty()
            {
                Some(*else_bb)
            } else {
                None
            }
        };
        let exit_bb = if let Some(ex) = check_term_exit(header_bb) {
            ex
        } else if let Terminator::Branch {
            then_bb, else_bb, ..
        } = hbb.terminator
            && then_bb == BlockId(1)
            && loop_blocks.contains(&else_bb)
            && let Some(ex) = check_term_exit(else_bb)
        {
            ex
        } else {
            continue;
        };

        // Scan loop body for side effects, stored locals, single ListAppend, and loop index var `i_loc`.
        let mut stored_in_loop: FxHashSet<LocalId> = FxHashSet::default();
        let mut stores_cell = false;
        let mut append_val: Option<ValueId> = None;
        let mut valid = true;
        let mut i_loc_cand: Option<LocalId> = None;

        for &lb in &loop_blocks {
            for inst in &func.blocks[lb.index()].insts {
                match &inst.op {
                    IrOp::StoreLocal(loc, val) => {
                        stored_in_loop.insert(*loc);
                        if *loc == out_loc {
                            valid = false;
                            break;
                        }
                        if *loc != cur_loc && *loc != stop_loc {
                            let is_from_cur = match def_op.get(val) {
                                Some(IrOp::LoadLocal(l)) if *l == cur_loc => true,
                                Some(IrOp::BoxInt(inner)) => {
                                    matches!(def_op.get(inner), Some(IrOp::LoadLocal(l)) if *l == cur_loc)
                                }
                                _ => false,
                            };
                            if is_from_cur {
                                i_loc_cand = Some(*loc);
                            }
                        }
                    }
                    IrOp::StoreCell(_, _) => {
                        stores_cell = true;
                    }
                    IrOp::ListAppend(arr, val) => {
                        if matches!(def_op.get(arr), Some(IrOp::LoadLocal(l)) if *l == out_loc)
                            && append_val.is_none()
                        {
                            append_val = Some(*val);
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    IrOp::CallDirect { .. }
                    | IrOp::CallDyn { .. }
                    | IrOp::CallDynEx { .. }
                    | IrOp::CallMethod { .. }
                    | IrOp::SetItem(_, _, _)
                    | IrOp::DelItem(_, _)
                    | IrOp::StoreGlobal(_, _)
                    | IrOp::PinBuffer { .. }
                    | IrOp::BufAllocF64(_)
                    | IrOp::BufAllocI64(_)
                    | IrOp::FusedBufWhere { .. } => {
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
        let Some(app_v) = append_val else {
            continue;
        };
        if !valid {
            continue;
        }

        // Verify loop index variables (`cur_loc`, `i_loc_cand`) are NOT read outside `loop_blocks`.
        let mut index_leaks = false;
        for obb in &func.blocks {
            if loop_blocks.contains(&obb.id) || obb.id == bb.id {
                continue;
            }
            for inst in &obb.insts {
                if let IrOp::LoadLocal(l) = inst.op
                    && (l == cur_loc || Some(l) == i_loc_cand)
                {
                    index_leaks = true;
                    break;
                }
            }
            if index_leaks {
                break;
            }
        }
        if index_leaks {
            continue;
        }

        let is_loop_idx = |v: ValueId| -> bool {
            let inner = match def_op.get(&v) {
                Some(IrOp::BoxInt(x) | IrOp::Copy(x)) => *x,
                _ => v,
            };
            matches!(def_op.get(&inner), Some(IrOp::LoadLocal(l)) if *l == cur_loc || Some(*l) == i_loc_cand)
        };

        let resolve_container = |v: ValueId| -> Option<ContainerSrc> {
            let v = match def_op.get(&v) {
                Some(IrOp::Copy(s)) => *s,
                _ => v,
            };
            match def_op.get(&v) {
                Some(IrOp::LoadLocal(loc))
                    if !stored_in_loop.contains(loc) && !func.locals[loc.index()].is_cell =>
                {
                    Some(ContainerSrc::Local(*loc))
                }
                Some(IrOp::LoadCell(cv)) if !stores_cell => {
                    if let Some(IrOp::LoadLocal(cl)) = def_op.get(cv)
                        && func.locals[cl.index()].is_cell
                        && !stored_in_loop.contains(cl)
                    {
                        Some(ContainerSrc::Cell(*cl))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        let resolve_indexed = |v: ValueId| -> Option<ContainerSrc> {
            let v = match def_op.get(&v) {
                Some(IrOp::Copy(s) | IrOp::UnboxFloat(s) | IrOp::UnboxInt(s)) => *s,
                _ => v,
            };
            let Some(&IrOp::GetItem(cont, idx)) = def_op.get(&v) else {
                return None;
            };
            if !is_loop_idx(idx) {
                return None;
            }
            resolve_container(cont)
        };

        let match_cmp_val = |v: ValueId| -> Option<(u8, ContainerSrc, Option<ContainerSrc>, f64)> {
            let inner = match def_op.get(&v) {
                Some(IrOp::BoxBool(x) | IrOp::Copy(x)) => *x,
                _ => v,
            };
            let (kind, lhs, rhs) = match def_op.get(&inner) {
                Some(
                    &(IrOp::DynCmp(k, a, b) | IrOp::FloatCmp(k, a, b) | IrOp::IntCmp(k, a, b)),
                ) => (k, a, b),
                _ => return None,
            };
            let base_tag = cmp_kind_to_tag(kind)?;
            if let Some(a_src) = resolve_indexed(lhs) {
                if let Some(b_src) = resolve_indexed(rhs) {
                    return Some((base_tag | FUSED_WHERE_BUF_RHS, a_src, Some(b_src), 0.0));
                }
                if let Some(&th) = const_f64.get(&rhs) {
                    return Some((base_tag, a_src, None, th));
                }
            } else if let Some(&th) = const_f64.get(&lhs)
                && let Some(a_src) = resolve_indexed(rhs)
            {
                return Some((flip_cmp_tag(base_tag), a_src, None, th));
            }
            None
        };

        // Case 1: Boolean mask comprehension `[a[i] <cmp> (b[i]|thresh) for i in range(n)]`!
        if let Some((tag, a_src, b_src, thresh)) = match_cmp_val(app_v) {
            target = Some(WhereCompSite {
                pre_bb: bb.id,
                header_bb,
                exit_bb,
                out_loc,
                stop_loc,
                cmp_tag: tag | FUSED_WHERE_MASK_ONLY,
                a_src,
                b_src,
                x_src: None,
                y_src: None,
                thresh,
            });
            break;
        }

        // Case 2: Ternary `where` comprehension `[x[i] if a[i] <cmp> (b[i]|thresh) else y[i] for i in range(n)]`!
        if let Some(&IrOp::LoadLocal(ifexp_loc)) = def_op.get(&app_v)
            && func.locals[ifexp_loc.index()].name.starts_with("__ifexp")
        {
            // Find the branch inside `loop_blocks` driven by `DynTruthy(cmp_val)` or `cmp_val`.
            let mut matched_ifexp = None;
            for &lb in &loop_blocks {
                if lb == header_bb {
                    continue;
                }
                if let Terminator::Branch {
                    cond,
                    then_bb: tb,
                    else_bb: eb,
                    ..
                } = func.blocks[lb.index()].terminator
                {
                    let cmp_v = match def_op.get(&cond) {
                        Some(&IrOp::DynTruthy(t)) => t,
                        _ => cond,
                    };
                    let Some((tag, a_src, b_src, thresh)) = match_cmp_val(cmp_v) else {
                        continue;
                    };
                    // Extract the value stored into `ifexp_loc` along `tb` and `eb` (allowing
                    // one `CheckExc` block split between `GetItem` and `StoreLocal(ifexp_loc)`).
                    let find_stored_getitem = |start: BlockId| -> Option<ContainerSrc> {
                        let mut cur = start;
                        for _ in 0..3 {
                            let cbb = &func.blocks[cur.index()];
                            for inst in &cbb.insts {
                                if let IrOp::StoreLocal(loc, sv) = inst.op
                                    && loc == ifexp_loc
                                {
                                    return resolve_indexed(sv);
                                }
                            }
                            match cbb.terminator {
                                Terminator::Branch {
                                    then_bb: utb,
                                    else_bb: neb,
                                    ..
                                } if utb == BlockId(1) && loop_blocks.contains(&neb) => {
                                    cur = neb;
                                }
                                Terminator::Jump(nt, _) if loop_blocks.contains(&nt) => {
                                    cur = nt;
                                }
                                _ => break,
                            }
                        }
                        None
                    };
                    if let (Some(x_src), Some(y_src)) =
                        (find_stored_getitem(tb), find_stored_getitem(eb))
                    {
                        matched_ifexp = Some((tag, a_src, b_src, x_src, y_src, thresh));
                        break;
                    }
                }
            }
            if let Some((tag, a_src, b_src, x_src, y_src, thresh)) = matched_ifexp {
                target = Some(WhereCompSite {
                    pre_bb: bb.id,
                    header_bb,
                    exit_bb,
                    out_loc,
                    stop_loc,
                    cmp_tag: tag,
                    a_src,
                    b_src,
                    x_src: Some(x_src),
                    y_src: Some(y_src),
                    thresh,
                });
                break;
            }
        }
    }

    let Some(site) = target else {
        return false;
    };

    // Materialize preheader guard -> `FusedBufWhere` -> `IsStopIter` -> `exit_bb` (fast) vs `header_bb` (slow)!
    let guard_bb = func.new_block();
    let mut cur_g = guard_bb;
    let stop_i64_v = if func.locals[site.stop_loc.index()].ty == IrType::Int64 {
        func.emit(cur_g, IrType::Int64, IrOp::LoadLocal(site.stop_loc))
    } else {
        let dv = func.emit(cur_g, IrType::Dyn, IrOp::LoadLocal(site.stop_loc));
        let is_i = func.emit(cur_g, IrType::Bool, IrOp::IsInt(dv));
        let ub = func.new_block();
        func.terminate(cur_g, Terminator::branch(is_i, ub, site.header_bb));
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
    func.terminate(cur_g, Terminator::branch(ge0, chk_hi, site.header_bb));
    cur_g = chk_hi;

    let max_v = func.emit(cur_g, IrType::Int64, IrOp::ConstInt(SAFE_COMP_LEN));
    let le_max = func.emit(
        cur_g,
        IrType::Bool,
        IrOp::IntCmp(CmpKind::LtE, stop_i64_v, max_v),
    );
    let eval_bb = func.new_block();
    func.terminate(cur_g, Terminator::branch(le_max, eval_bb, site.header_bb));

    let dummy_none = func.emit(eval_bb, IrType::Dyn, IrOp::ConstNone);
    let a_v = emit_load_container(func, eval_bb, site.a_src);
    let b_v = match site.b_src {
        Some(bs) => emit_load_container(func, eval_bb, bs),
        None => dummy_none,
    };
    let x_v = match site.x_src {
        Some(xs) => emit_load_container(func, eval_bb, xs),
        None => dummy_none,
    };
    let y_v = match site.y_src {
        Some(ys) => emit_load_container(func, eval_bb, ys),
        None => dummy_none,
    };
    let res_v = func.emit(
        eval_bb,
        IrType::Dyn,
        IrOp::FusedBufWhere {
            cmp_tag: site.cmp_tag,
            a: a_v,
            b: b_v,
            x: x_v,
            y: y_v,
            thresh: site.thresh,
            limit: stop_i64_v,
        },
    );
    let is_fb = func.emit(eval_bb, IrType::Bool, IrOp::IsStopIter(res_v));
    let fast_store_bb = func.new_block();
    func.terminate(
        eval_bb,
        Terminator::branch(is_fb, site.header_bb, fast_store_bb),
    );

    func.emit(
        fast_store_bb,
        IrType::Dyn,
        IrOp::StoreLocal(site.out_loc, res_v),
    );
    func.terminate(fast_store_bb, Terminator::jump(site.exit_bb));
    func.terminate(site.pre_bb, Terminator::jump(guard_bb));

    true
}
