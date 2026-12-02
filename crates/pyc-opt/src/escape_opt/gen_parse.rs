//! Discovery and structural parsing of generator factories and split resume state machines.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, CmpKind, FuncId, IrFunction, IrModule, IrOp, Terminator, ValueId};

use super::{MAX_GEN_FUSE_BLOCKS, MAX_GEN_FUSE_INSTS};

#[derive(Clone, Debug)]
pub(super) struct GenFactory {
    pub(super) resume_func: FuncId,
    pub(super) num_slots: u32,
    pub(super) param_count: usize,
    /// Maps each `init_args[i]` slot index to parameter index `Param(p)`.
    pub(super) init_arg_params: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(super) struct ParsedResume {
    pub(super) gen_param: ValueId,
    pub(super) sent_param: ValueId,
    pub(super) entry_bb: BlockId,
    /// Ordered list of `(state_id, resume_target_bb)` from the state dispatch chain.
    pub(super) resume_states: Vec<(i64, BlockId)>,
    /// Blocks in the body (reachable from `entry_bb` and all `resume_target_bb`s, excluding dispatch).
    pub(super) body_blocks: FxHashSet<BlockId>,
}

pub(super) fn is_global_unshadowed(module: &IrModule, name: &str) -> bool {
    for f in &module.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::StoreGlobal(g, _) | IrOp::DelGlobal(g) if g == name => return false,
                    _ => {}
                }
            }
        }
    }
    true
}

pub(super) fn discover_gen_factories(module: &IrModule) -> FxHashMap<String, GenFactory> {
    let entry = &module.functions[module.entry.index()];
    let mut make_fns: FxHashMap<ValueId, FuncId> = FxHashMap::default();
    let mut global_stores: FxHashMap<String, u32> = FxHashMap::default();
    let mut deleted: FxHashSet<String> = FxHashSet::default();
    let mut name_to_fid: FxHashMap<String, FuncId> = FxHashMap::default();

    for bb in &entry.blocks {
        for inst in &bb.insts {
            if let IrOp::MakeFunc {
                func,
                captures,
                defaults,
                kw_defaults,
                kwonly_count,
                has_vararg,
                has_kwarg,
                ..
            } = &inst.op
                && captures.is_empty()
                && defaults.is_empty()
                && kw_defaults.is_empty()
                && *kwonly_count == 0
                && !*has_vararg
                && !*has_kwarg
            {
                make_fns.insert(inst.result, *func);
            }
        }
    }

    for f in &module.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::StoreGlobal(name, val) => {
                        *global_stores.entry(name.clone()).or_insert(0) += 1;
                        if f.id == module.entry
                            && let Some(&fid) = make_fns.get(val)
                        {
                            name_to_fid.insert(name.clone(), fid);
                        }
                    }
                    IrOp::DelGlobal(name) => {
                        deleted.insert(name.clone());
                    }
                    _ => {}
                }
            }
        }
    }

    let mut out = FxHashMap::default();
    for (name, fid) in name_to_fid {
        if global_stores.get(&name).copied().unwrap_or(0) != 1 || deleted.contains(&name) {
            continue;
        }
        let factory_fn = &module.functions[fid.index()];
        if factory_fn.blocks.len() != 1 {
            continue;
        }
        let bb = &factory_fn.blocks[0];
        let Terminator::Return(ret_v) = bb.terminator else {
            continue;
        };
        let mut param_map: FxHashMap<ValueId, usize> = FxHashMap::default();
        let mut gen_spec: Option<(FuncId, u32, Vec<usize>)> = None;
        let mut clean = true;
        for inst in &bb.insts {
            match &inst.op {
                IrOp::Param(i) => {
                    param_map.insert(inst.result, *i as usize);
                }
                IrOp::MakeGenerator {
                    resume_func,
                    kind: 0,
                    num_slots,
                    init_args,
                    ..
                } if inst.result == ret_v => {
                    let mut mapped = Vec::with_capacity(init_args.len());
                    for a in init_args {
                        if let Some(&pi) = param_map.get(a) {
                            mapped.push(pi);
                        } else {
                            clean = false;
                            break;
                        }
                    }
                    if clean {
                        gen_spec = Some((*resume_func, *num_slots, mapped));
                    }
                }
                _ => {
                    clean = false;
                    break;
                }
            }
        }
        if clean
            && let Some((resume_func, num_slots, init_arg_params)) = gen_spec
            && let Some(rf) = module.functions.get(resume_func.index())
            && !resume_references_global(rf, &name)
            && parse_resume_func(rf).is_some()
        {
            out.insert(
                name,
                GenFactory {
                    resume_func,
                    num_slots,
                    param_count: factory_fn.param_types.len(),
                    init_arg_params,
                },
            );
        }
    }
    out
}

fn resume_references_global(rf: &IrFunction, name: &str) -> bool {
    for bb in &rf.blocks {
        for inst in &bb.insts {
            if let IrOp::LoadGlobal(g) = &inst.op
                && g == name
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn parse_resume_func(rf: &IrFunction) -> Option<ParsedResume> {
    if rf.blocks.is_empty() || rf.blocks.len() > MAX_GEN_FUSE_BLOCKS {
        return None;
    }
    if rf.blocks.iter().any(|bb| !bb.params.is_empty()) {
        return None;
    }
    let total_insts: usize = rf.blocks.iter().map(|b| b.insts.len()).sum();
    if total_insts > MAX_GEN_FUSE_INSTS {
        return None;
    }
    if rf.param_types.len() != 2 {
        return None;
    }

    // Parse bb0: Param(0), Param(1), GenGetState(gen), ConstInt(0), IntCmp(Eq, st, 0), Branch(eq, entry, next)
    let bb0 = &rf.blocks[0];
    let mut gen_param: Option<ValueId> = None;
    let mut sent_param: Option<ValueId> = None;
    let mut state_val: Option<ValueId> = None;
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut eq_state_val: FxHashMap<ValueId, i64> = FxHashMap::default();

    for inst in &bb0.insts {
        match inst.op {
            IrOp::Param(0) => gen_param = Some(inst.result),
            IrOp::Param(1) => sent_param = Some(inst.result),
            IrOp::GenGetState(g) if Some(g) == gen_param => state_val = Some(inst.result),
            IrOp::ConstInt(k) => {
                const_ints.insert(inst.result, k);
            }
            IrOp::IntCmp(CmpKind::Eq, a, b) => {
                if Some(a) == state_val
                    && let Some(&k) = const_ints.get(&b)
                {
                    eq_state_val.insert(inst.result, k);
                } else if Some(b) == state_val
                    && let Some(&k) = const_ints.get(&a)
                {
                    eq_state_val.insert(inst.result, k);
                }
            }
            _ => return None,
        }
    }
    let gen_param = gen_param?;
    let sent_param = sent_param?;
    let state_val = state_val?;

    let Terminator::Branch {
        cond,
        then_bb: entry_bb,
        else_bb: mut cur_disp,
        ..
    } = bb0.terminator
    else {
        return None;
    };
    if eq_state_val.get(&cond) != Some(&0) {
        return None;
    }

    // Walk dispatch chain (`state == S_k -> resume_bb_k`, ending at exhausted block).
    let mut dispatch_blocks: FxHashSet<BlockId> = FxHashSet::default();
    dispatch_blocks.insert(BlockId(0));
    let mut resume_states: Vec<(i64, BlockId)> = Vec::new();
    let mut visited_disp = 0usize;
    loop {
        if visited_disp > 16 || !dispatch_blocks.insert(cur_disp) {
            return None;
        }
        visited_disp += 1;
        let db = &rf.blocks[cur_disp.index()];
        // Check if this is the exhausted fallback block (`ConstNone; GenFinish; Return`).
        if matches!(db.terminator, Terminator::Return(_))
            && db
                .insts
                .iter()
                .any(|i| matches!(i.op, IrOp::GenFinish(_, _)))
        {
            break;
        }
        let mut local_consts: FxHashMap<ValueId, i64> = FxHashMap::default();
        let mut local_eq: FxHashMap<ValueId, i64> = FxHashMap::default();
        for inst in &db.insts {
            match inst.op {
                IrOp::ConstInt(k) => {
                    local_consts.insert(inst.result, k);
                }
                IrOp::IntCmp(CmpKind::Eq, a, b) => {
                    if a == state_val
                        && let Some(&k) = local_consts.get(&b)
                    {
                        local_eq.insert(inst.result, k);
                    } else if b == state_val
                        && let Some(&k) = local_consts.get(&a)
                    {
                        local_eq.insert(inst.result, k);
                    }
                }
                _ => return None,
            }
        }
        let Terminator::Branch {
            cond: dc,
            then_bb,
            else_bb,
            ..
        } = db.terminator
        else {
            return None;
        };
        let state_id = *local_eq.get(&dc)?;
        if state_id <= 0 {
            return None;
        }
        resume_states.push((state_id, then_bb));
        cur_disp = else_bb;
    }
    if resume_states.is_empty() {
        return None;
    }

    // Collect all body blocks reachable from `entry_bb` and every `resume_bb`.
    let mut body_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut worklist = vec![entry_bb];
    for &(_, rb) in &resume_states {
        worklist.push(rb);
    }
    while let Some(bid) = worklist.pop() {
        if dispatch_blocks.contains(&bid) || !body_blocks.insert(bid) {
            continue;
        }
        rf.blocks[bid.index()].terminator.for_each_succ(|s| {
            if !body_blocks.contains(&s) && !dispatch_blocks.contains(&s) {
                worklist.push(s);
            }
        });
    }

    let state_set: FxHashSet<i64> = resume_states.iter().map(|&(s, _)| s).collect();

    // Verify every instruction and every Return block in `body_blocks`.
    for &bid in &body_blocks {
        let bb = &rf.blocks[bid.index()];
        for inst in &bb.insts {
            if matches!(
                inst.op,
                IrOp::SubIterSend(_, _)
                    | IrOp::LastStopValue
                    | IrOp::GetAwaitable(_)
                    | IrOp::FrameSetLocal(_, _)
                    | IrOp::GenSuspend { .. }
            ) {
                return None;
            }
            // Verify `gen_param` never escapes to any non-generator op.
            let mut gen_ok = true;
            inst.op.for_each_use(|u| {
                if u == gen_param
                    && !matches!(
                        inst.op,
                        IrOp::GenLoadSlot(_, _)
                            | IrOp::GenStoreSlot(_, _, _)
                            | IrOp::GenSetState(_, _)
                            | IrOp::GenFinish(_, _)
                            | IrOp::GenGetState(_)
                    )
                {
                    gen_ok = false;
                }
            });
            if !gen_ok {
                return None;
            }
        }
        if let Terminator::Return(rv) = bb.terminator {
            if rv == gen_param {
                return None;
            }
            let last = bb.insts.last()?;
            match last.op {
                IrOp::GenSetState(g, st)
                    if g == gen_param && (st == -1 || state_set.contains(&st)) => {}
                IrOp::GenFinish(g, _) if g == gen_param && last.result == rv => {}
                _ => return None,
            }
        }
    }

    Some(ParsedResume {
        gen_param,
        sent_param,
        entry_bb,
        resume_states,
        body_blocks,
    })
}
