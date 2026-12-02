//! Wegman-Zadeck Sparse Conditional Constant Propagation (SCCP) across SSA values and block params.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, Terminator, ValueId};

use crate::passes::{visit_op_uses, visit_op_uses_mut};

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum SccpVal {
    Top,
    Int(i64),
    Float(u64),
    Bool(bool),
    None,
    Bottom,
}

impl SccpVal {
    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (a, b) if a == b => a,
            _ => Self::Bottom,
        }
    }

    fn to_const_op(self, ty: IrType) -> Option<IrOp> {
        match (self, ty) {
            (Self::Int(k), IrType::Int64) => Some(IrOp::ConstInt(k)),
            (Self::Float(bits), IrType::Float64) => Some(IrOp::ConstFloat(f64::from_bits(bits))),
            (Self::Bool(b), IrType::Bool) => Some(IrOp::ConstBool(b)),
            (Self::None, IrType::Dyn) => Some(IrOp::ConstNone),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
enum EdgeKind {
    Jump,
    Then,
    Else,
}

pub(super) fn sccp_function(func: &mut IrFunction) -> usize {
    let n = func.blocks.len();
    if n == 0 {
        return 0;
    }

    // Build reverse SSA use indices for sparse worklist updates.
    let mut inst_users: FxHashMap<ValueId, Vec<(BlockId, usize)>> = FxHashMap::default();
    let mut term_users: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    let mut val_tys: FxHashMap<ValueId, IrType> = FxHashMap::default();

    for bb in &func.blocks {
        for &(pv, pty) in &bb.params {
            val_tys.insert(pv, pty);
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            val_tys.insert(inst.result, inst.ty);
            visit_op_uses(&inst.op, |u| {
                inst_users.entry(u).or_default().push((bb.id, ii));
            });
        }
        bb.terminator.for_each_use(|u| {
            term_users.entry(u).or_default().push(bb.id);
        });
    }

    let mut lat: FxHashMap<ValueId, SccpVal> = FxHashMap::default();
    let mut exec_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut exec_edges: FxHashSet<(BlockId, EdgeKind, BlockId)> = FxHashSet::default();
    let mut incoming_exec: Vec<Vec<(BlockId, EdgeKind)>> = vec![Vec::new(); n];

    let mut cfg_wl: Vec<(Option<(BlockId, EdgeKind)>, BlockId)> = vec![(None, BlockId(0))];
    let mut ssa_wl: Vec<ValueId> = Vec::new();

    let eval_op = |op: &IrOp, lat: &FxHashMap<ValueId, SccpVal>| -> SccpVal {
        let get = |v: ValueId| lat.get(&v).copied().unwrap_or(SccpVal::Top);
        match op {
            IrOp::ConstInt(k) => SccpVal::Int(*k),
            IrOp::ConstFloat(f) => SccpVal::Float(f.to_bits()),
            IrOp::ConstBool(b) => SccpVal::Bool(*b),
            IrOp::ConstNone => SccpVal::None,
            IrOp::Copy(v) => get(*v),
            IrOp::IntNeg(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Int(x) => x.checked_neg().map_or(SccpVal::Bottom, SccpVal::Int),
                _ => SccpVal::Bottom,
            },
            IrOp::IntInvert(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Int(x) => SccpVal::Int(!x),
                _ => SccpVal::Bottom,
            },
            IrOp::IntToFloat(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Int(x) => SccpVal::Float((x as f64).to_bits()),
                _ => SccpVal::Bottom,
            },
            IrOp::IntAdd(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => {
                    x.checked_add(y).map_or(SccpVal::Bottom, SccpVal::Int)
                }
                _ => SccpVal::Top,
            },
            IrOp::IntSub(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => {
                    x.checked_sub(y).map_or(SccpVal::Bottom, SccpVal::Int)
                }
                _ => SccpVal::Top,
            },
            IrOp::IntMul(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => {
                    x.checked_mul(y).map_or(SccpVal::Bottom, SccpVal::Int)
                }
                _ => SccpVal::Top,
            },
            IrOp::IntBitAnd(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Int(0), _) | (_, SccpVal::Int(0)) => SccpVal::Int(0),
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => SccpVal::Int(x & y),
                _ => SccpVal::Top,
            },
            IrOp::IntBitOr(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => SccpVal::Int(x | y),
                _ => SccpVal::Top,
            },
            IrOp::IntBitXor(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => SccpVal::Int(x ^ y),
                _ => SccpVal::Top,
            },
            IrOp::IntCmp(kind, a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Int(x), SccpVal::Int(y)) => {
                    sccp_int_cmp(*kind, x, y).map_or(SccpVal::Bottom, SccpVal::Bool)
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatNeg(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Float(bits) => SccpVal::Float((-f64::from_bits(bits)).to_bits()),
                _ => SccpVal::Bottom,
            },
            IrOp::FloatSqrt(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Float(bits) => {
                    let f = f64::from_bits(bits);
                    if f >= 0.0 {
                        SccpVal::Float(f.sqrt().to_bits())
                    } else {
                        SccpVal::Bottom
                    }
                }
                _ => SccpVal::Bottom,
            },
            IrOp::FloatAdd(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    SccpVal::Float((f64::from_bits(x) + f64::from_bits(y)).to_bits())
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatSub(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    SccpVal::Float((f64::from_bits(x) - f64::from_bits(y)).to_bits())
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatMul(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    SccpVal::Float((f64::from_bits(x) * f64::from_bits(y)).to_bits())
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatDiv(a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    let yf = f64::from_bits(y);
                    if yf != 0.0 {
                        SccpVal::Float((f64::from_bits(x) / yf).to_bits())
                    } else {
                        SccpVal::Bottom
                    }
                }
                _ => SccpVal::Top,
            },
            IrOp::FloatCmp(kind, a, b) => match (get(*a), get(*b)) {
                (SccpVal::Bottom, _) | (_, SccpVal::Bottom) => SccpVal::Bottom,
                (SccpVal::Float(x), SccpVal::Float(y)) => {
                    sccp_float_cmp(*kind, f64::from_bits(x), f64::from_bits(y))
                        .map_or(SccpVal::Bottom, SccpVal::Bool)
                }
                _ => SccpVal::Top,
            },
            IrOp::BoolNot(a) => match get(*a) {
                SccpVal::Top => SccpVal::Top,
                SccpVal::Bool(b) => SccpVal::Bool(!b),
                _ => SccpVal::Bottom,
            },
            _ => SccpVal::Bottom,
        }
    };

    let eval_term = |bid: BlockId,
                     lat: &FxHashMap<ValueId, SccpVal>,
                     exec_edges: &mut FxHashSet<(BlockId, EdgeKind, BlockId)>,
                     cfg_wl: &mut Vec<(Option<(BlockId, EdgeKind)>, BlockId)>| {
        match &func.blocks[bid.index()].terminator {
            Terminator::Jump(t, _) => {
                if exec_edges.insert((bid, EdgeKind::Jump, *t)) {
                    cfg_wl.push((Some((bid, EdgeKind::Jump)), *t));
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => match lat.get(cond).copied().unwrap_or(SccpVal::Top) {
                SccpVal::Bool(true) => {
                    if exec_edges.insert((bid, EdgeKind::Then, *then_bb)) {
                        cfg_wl.push((Some((bid, EdgeKind::Then)), *then_bb));
                    }
                }
                SccpVal::Bool(false) => {
                    if exec_edges.insert((bid, EdgeKind::Else, *else_bb)) {
                        cfg_wl.push((Some((bid, EdgeKind::Else)), *else_bb));
                    }
                }
                SccpVal::Bottom => {
                    if exec_edges.insert((bid, EdgeKind::Then, *then_bb)) {
                        cfg_wl.push((Some((bid, EdgeKind::Then)), *then_bb));
                    }
                    if exec_edges.insert((bid, EdgeKind::Else, *else_bb)) {
                        cfg_wl.push((Some((bid, EdgeKind::Else)), *else_bb));
                    }
                }
                SccpVal::Top | SccpVal::Int(_) | SccpVal::Float(_) | SccpVal::None => {}
            },
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    };

    let update_block_params = |dst: BlockId,
                               incoming: &[(BlockId, EdgeKind)],
                               lat: &mut FxHashMap<ValueId, SccpVal>,
                               ssa_wl: &mut Vec<ValueId>| {
        let params = &func.blocks[dst.index()].params;
        for (pidx, &(pv, _)) in params.iter().enumerate() {
            let mut acc = SccpVal::Top;
            for &(src, ek) in incoming {
                let arg_opt = match (&func.blocks[src.index()].terminator, ek) {
                    (Terminator::Jump(_, args), EdgeKind::Jump) => args.get(pidx).copied(),
                    (Terminator::Branch { then_args, .. }, EdgeKind::Then) => {
                        then_args.get(pidx).copied()
                    }
                    (Terminator::Branch { else_args, .. }, EdgeKind::Else) => {
                        else_args.get(pidx).copied()
                    }
                    _ => None,
                };
                if let Some(arg) = arg_opt {
                    let av = lat.get(&arg).copied().unwrap_or(SccpVal::Top);
                    acc = acc.join(av);
                }
            }
            let prev = lat.get(&pv).copied().unwrap_or(SccpVal::Top);
            if acc != prev {
                lat.insert(pv, acc);
                ssa_wl.push(pv);
            }
        }
    };

    while !cfg_wl.is_empty() || !ssa_wl.is_empty() {
        while let Some((edge_src, dst)) = cfg_wl.pop() {
            if let Some(es) = edge_src {
                incoming_exec[dst.index()].push(es);
            }
            let first_visit = exec_blocks.insert(dst);
            update_block_params(dst, &incoming_exec[dst.index()], &mut lat, &mut ssa_wl);
            if first_visit {
                for inst in &func.blocks[dst.index()].insts {
                    let nv = eval_op(&inst.op, &lat);
                    let prev = lat.get(&inst.result).copied().unwrap_or(SccpVal::Top);
                    if nv != prev {
                        lat.insert(inst.result, nv);
                        ssa_wl.push(inst.result);
                    }
                }
                eval_term(dst, &lat, &mut exec_edges, &mut cfg_wl);
            }
        }

        while let Some(v) = ssa_wl.pop() {
            if let Some(users) = inst_users.get(&v) {
                for &(bid, ii) in users {
                    if !exec_blocks.contains(&bid) {
                        continue;
                    }
                    let inst = &func.blocks[bid.index()].insts[ii];
                    let nv = eval_op(&inst.op, &lat);
                    let prev = lat.get(&inst.result).copied().unwrap_or(SccpVal::Top);
                    if nv != prev {
                        lat.insert(inst.result, nv);
                        ssa_wl.push(inst.result);
                    }
                }
            }
            if let Some(tblocks) = term_users.get(&v) {
                for &bid in tblocks {
                    if !exec_blocks.contains(&bid) {
                        continue;
                    }
                    eval_term(bid, &lat, &mut exec_edges, &mut cfg_wl);
                    // Also re-evaluate target block params when an edge argument's lattice changes!
                    func.blocks[bid.index()].terminator.for_each_succ(|dst| {
                        if exec_blocks.contains(&dst) && !func.blocks[dst.index()].params.is_empty()
                        {
                            update_block_params(
                                dst,
                                &incoming_exec[dst.index()],
                                &mut lat,
                                &mut ssa_wl,
                            );
                        }
                    });
                }
            }
        }
    }

    // Rewrite constant pure instructions, constant block-param uses, and constant branches!
    let mut folded = 0usize;
    let mut const_param_repl: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut entry_consts: Vec<IrInst> = Vec::new();

    for bb in &func.blocks {
        if !exec_blocks.contains(&bb.id) {
            continue;
        }
        for &(pv, pty) in &bb.params {
            if let Some(&sv) = lat.get(&pv)
                && let Some(cop) = sv.to_const_op(pty)
            {
                let cv = ValueId(func.next_value);
                func.next_value = func.next_value.saturating_add(1);
                entry_consts.push(IrInst {
                    result: cv,
                    ty: pty,
                    op: cop,
                });
                const_param_repl.insert(pv, cv);
                folded += 1;
            }
        }
    }

    for bb in &mut func.blocks {
        let is_exec = exec_blocks.contains(&bb.id);
        for inst in &mut bb.insts {
            if !const_param_repl.is_empty() {
                visit_op_uses_mut(&mut inst.op, |u| {
                    if let Some(&c) = const_param_repl.get(u) {
                        *u = c;
                    }
                });
            }
            if is_exec
                && !matches!(
                    inst.op,
                    IrOp::ConstInt(_) | IrOp::ConstFloat(_) | IrOp::ConstBool(_) | IrOp::ConstNone
                )
                && is_sccp_rewritable(&inst.op)
                && let Some(&sv) = lat.get(&inst.result)
                && let Some(cop) = sv.to_const_op(inst.ty)
            {
                inst.op = cop;
                folded += 1;
            }
        }
        if !const_param_repl.is_empty() {
            bb.terminator
                .rewrite_uses(|u| const_param_repl.get(&u).copied().unwrap_or(u));
        }
        if !is_exec {
            continue;
        }
        let folded_br = match &bb.terminator {
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => match lat.get(cond).copied() {
                Some(SccpVal::Bool(true)) => Some(Terminator::Jump(*then_bb, then_args.clone())),
                Some(SccpVal::Bool(false)) => Some(Terminator::Jump(*else_bb, else_args.clone())),
                _ => None,
            },
            _ => None,
        };
        if let Some(nt) = folded_br {
            bb.terminator = nt;
            folded += 1;
        }
    }

    if !entry_consts.is_empty() {
        entry_consts.append(&mut func.blocks[0].insts);
        func.blocks[0].insts = entry_consts;
    }

    folded
}

fn is_sccp_rewritable(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Copy(_)
            | IrOp::IntNeg(_)
            | IrOp::IntInvert(_)
            | IrOp::IntToFloat(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntCmp(_, _, _)
            | IrOp::FloatNeg(_)
            | IrOp::FloatSqrt(_)
            | IrOp::FloatAdd(_, _)
            | IrOp::FloatSub(_, _)
            | IrOp::FloatMul(_, _)
            | IrOp::FloatDiv(_, _)
            | IrOp::FloatCmp(_, _, _)
            | IrOp::BoolNot(_)
    )
}

fn sccp_int_cmp(kind: CmpKind, x: i64, y: i64) -> Option<bool> {
    Some(match kind {
        CmpKind::Eq => x == y,
        CmpKind::NotEq => x != y,
        CmpKind::Lt => x < y,
        CmpKind::LtE => x <= y,
        CmpKind::Gt => x > y,
        CmpKind::GtE => x >= y,
        _ => return None,
    })
}

fn sccp_float_cmp(kind: CmpKind, x: f64, y: f64) -> Option<bool> {
    Some(match kind {
        CmpKind::Eq => x == y,
        CmpKind::NotEq => x != y,
        CmpKind::Lt => x < y,
        CmpKind::LtE => x <= y,
        CmpKind::Gt => x > y,
        CmpKind::GtE => x >= y,
        _ => return None,
    })
}

// =========================================================================
// 4. Dominator-Tree Global Value Numbering (GVN)
// =========================================================================
