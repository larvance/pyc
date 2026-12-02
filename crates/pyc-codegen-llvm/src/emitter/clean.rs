//! Tier 2+ clean LLVM codegen analyses (`--fclean-codegen`):
//! - 3-state static traceback line lattice (`Top` / `Known(u32)` / `Unknown`) eliminating
//!   `%tb_cur_line`/`%tb_synced_line` allocas and `tb_sync` diamonds whenever the active line is
//!   statically known (with `bb_0` initialized to `Known(decl_line)` matching `pyc_rt_tb_push`).
//! - Precise temporary-frame & `drain_temps` may-allocation dataflow.
//! - Provably non-raising leaf function detection for `tb_push`/`tb_pop_ret` elision.
//! - Reachable function & indirect thunk liveness for dead function/thunk pruning.

use pyc_ir::{BlockId, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::helpers::{op_can_observe_line, op_may_alloc_temp};

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum LineState {
    Top,
    Known(u32),
    Unknown,
}

impl LineState {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Known(a), Self::Known(b)) if a == b => Self::Known(a),
            _ => Self::Unknown,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct LinePair {
    cur: LineState,
    synced: LineState,
    /// True iff runtime `synced_line` is guaranteed equal to `cur_line` at this program point.
    eq: bool,
}

impl LinePair {
    const TOP: Self = Self {
        cur: LineState::Top,
        synced: LineState::Top,
        eq: true,
    };

    fn meet(self, other: Self) -> Self {
        if self == Self::TOP {
            return other;
        }
        if other == Self::TOP {
            return self;
        }
        Self {
            cur: self.cur.meet(other.cur),
            synced: self.synced.meet(other.synced),
            eq: self.eq && other.eq,
        }
    }
}

/// Exact per-instruction traceback line sync action computed by the 3-state static line lattice.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum LineSyncAction {
    /// Line is already guaranteed synced in the runtime; emit zero instructions.
    None,
    /// Emit a single straight-line `call void @pyc_rt_tb_set_line(i32 line)` (no branch!).
    Direct(u32),
    /// Active line is dynamically merged across paths; emit the `%tb_cur_line != %tb_synced_line` diamond.
    Dynamic,
}

/// Precomputed clean line-sync schedule for an [`IrFunction`].
pub(crate) struct CleanLinePlan {
    /// Whether ANY instruction in the function requires dynamic `%tb_cur_line`/`%tb_synced_line` allocas.
    pub(crate) needs_allocas: bool,
    /// Map `(BlockId, inst_idx) -> LineSyncAction` for every line-observing instruction.
    pub(crate) actions: FxHashMap<(BlockId, usize), LineSyncAction>,
}

/// Clean-mode refinement of `op_can_observe_line`: excludes non-raising heap/store/control ops
/// (`StoreGlobal`, container literals, `MakeFunc`, `MakeCell`, `StrConcat`, `CheckExc`, etc.)
/// that can never raise a Python exception or inspect the traceback line.
pub(crate) fn op_can_observe_line_clean(op: &IrOp, nonzero_floats: &FxHashSet<ValueId>) -> bool {
    if !op_can_observe_line(op, nonzero_floats) {
        return false;
    }
    !matches!(
        op,
        IrOp::StoreGlobal(_, _)
            | IrOp::MakeList(_)
            | IrOp::MakeTuple(_)
            | IrOp::MakeSlice(_, _, _)
            | IrOp::MakeCell(_)
            | IrOp::StoreCell(_, _)
            | IrOp::MakeFunc { .. }
            | IrOp::MakeGenerator { .. }
            | IrOp::ListAppend(_, _)
            | IrOp::StrConcat(_)
            | IrOp::IsSequence(_)
            | IrOp::IsMapping(_)
            | IrOp::CheckExc
            | IrOp::GetExc
            | IrOp::ClearExc
            | IrOp::PushHandledExc(_)
            | IrOp::PopHandledExc
            | IrOp::ExcMatches(_, _)
            | IrOp::GenGetState(_)
            | IrOp::GenSetState(_, _)
            | IrOp::GenLoadSlot(_, _)
            | IrOp::GenStoreSlot(_, _, _)
            | IrOp::GenFinish(_, _)
            | IrOp::LastStopValue
            | IrOp::SumInit
            | IrOp::SumAddI64(_, _)
            | IrOp::SumFinish(_)
            | IrOp::BufAllocF64(_)
            | IrOp::BufAllocI64(_)
            | IrOp::FrameSetLocal(_, _)
    ) && !matches!(op, IrOp::MakeDict(pairs) if pairs.is_empty())
        && !matches!(op, IrOp::MakeSet(elems) if elems.is_empty())
}

/// Solves the 3-state static line lattice over `rpo`, starting `bb_0` at
/// `(cur = Known(decl_line), synced = Known(decl_line), eq = true)` because `pyc_rt_tb_push`
/// initializes the runtime frame's current line to `decl_line`.
pub(crate) fn compute_clean_line_plan(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    decl_line: u32,
    nonzero_floats: &FxHashSet<ValueId>,
) -> CleanLinePlan {
    let rpo_set: FxHashSet<BlockId> = rpo.iter().copied().collect();
    let mut preds: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
    for &bid in rpo {
        ir_fn.blocks[bid.index()].terminator.for_each_succ(|succ| {
            if rpo_set.contains(&succ) {
                preds.entry(succ).or_default().push(bid);
            }
        });
    }

    let mut in_st: FxHashMap<BlockId, LinePair> = FxHashMap::default();
    let mut out_st: FxHashMap<BlockId, LinePair> = FxHashMap::default();
    let entry_init = LinePair {
        cur: LineState::Known(decl_line),
        synced: LineState::Known(decl_line),
        eq: true,
    };
    for &bid in rpo {
        in_st.insert(
            bid,
            if bid == BlockId(0) {
                entry_init
            } else {
                LinePair::TOP
            },
        );
        out_st.insert(bid, LinePair::TOP);
    }

    for _round in 0..32 {
        let mut changed = false;
        for &bid in rpo {
            let new_in = if bid == BlockId(0) {
                entry_init
            } else if let Some(ps) = preds.get(&bid) {
                let mut acc = LinePair::TOP;
                for p in ps {
                    acc = acc.meet(out_st.get(p).copied().unwrap_or(LinePair::TOP));
                }
                acc
            } else {
                entry_init
            };

            let mut st = new_in;
            for inst in &ir_fn.blocks[bid.index()].insts {
                step_line_pair(&mut st, &inst.op, nonzero_floats);
            }

            if in_st.get(&bid).copied() != Some(new_in) {
                in_st.insert(bid, new_in);
                changed = true;
            }
            if out_st.get(&bid).copied() != Some(st) {
                out_st.insert(bid, st);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut actions: FxHashMap<(BlockId, usize), LineSyncAction> = FxHashMap::default();
    let mut needs_allocas = false;

    for &bid in rpo {
        let mut st = in_st.get(&bid).copied().unwrap_or(entry_init);
        for (idx, inst) in ir_fn.blocks[bid.index()].insts.iter().enumerate() {
            if let IrOp::SetLine(ln) = inst.op {
                if ln > 0 {
                    st.cur = LineState::Known(ln);
                    st.eq = st.synced == LineState::Known(ln);
                }
                continue;
            }
            if op_can_observe_line_clean(&inst.op, nonzero_floats) {
                if st.eq {
                    actions.insert((bid, idx), LineSyncAction::None);
                } else if let LineState::Known(line) = st.cur {
                    actions.insert((bid, idx), LineSyncAction::Direct(line));
                    st.synced = LineState::Known(line);
                    st.eq = true;
                } else {
                    actions.insert((bid, idx), LineSyncAction::Dynamic);
                    needs_allocas = true;
                    st.synced = LineState::Unknown;
                    st.eq = true;
                }
            }
        }
    }

    CleanLinePlan {
        needs_allocas,
        actions,
    }
}

fn step_line_pair(st: &mut LinePair, op: &IrOp, nonzero_floats: &FxHashSet<ValueId>) {
    if let IrOp::SetLine(ln) = *op {
        if ln > 0 {
            st.cur = LineState::Known(ln);
            st.eq = st.synced == LineState::Known(ln);
        }
        return;
    }
    if op_can_observe_line_clean(op, nonzero_floats) && !st.eq {
        match st.cur {
            LineState::Known(line) => {
                st.synced = LineState::Known(line);
                st.eq = true;
            }
            LineState::Unknown | LineState::Top => {
                st.synced = LineState::Unknown;
                st.eq = true;
            }
        }
    }
}

/// Clean-mode check for whether an IR instruction can possibly push a heap temporary onto the
/// caller's runtime `temp_pool`.
pub(crate) fn op_may_alloc_temp_clean(
    inst: &IrInst,
    imm_vals: &FxHashMap<ValueId, String>,
    non_obj_vals: &FxHashSet<ValueId>,
    ir_fn: &IrFunction,
    ir_module: &IrModule,
) -> bool {
    if !op_may_alloc_temp(&inst.op) {
        return false;
    }
    match &inst.op {
        IrOp::StoreLocal(_, _)
        | IrOp::StoreGlobal(_, _)
        | IrOp::DelGlobal(_)
        | IrOp::BoxBool(_)
        | IrOp::BoxFloat(_)
        | IrOp::UnboxInt(_)
        | IrOp::UnboxFloat(_)
        | IrOp::UnboxBool(_)
        | IrOp::SeqLen(_)
        | IrOp::FastLen(_)
        | IrOp::FastOrd(_)
        | IrOp::IsSequence(_)
        | IrOp::IsMapping(_)
        | IrOp::IsInstanceBuiltin(_, _)
        | IrOp::ClearExc
        | IrOp::PopHandledExc
        | IrOp::ExcMatches(_, _)
        | IrOp::RaiseStatic { .. }
        | IrOp::AssertFail(_)
        | IrOp::FrameSetLocal(_, _)
        | IrOp::GenGetState(_)
        | IrOp::GenSetState(_, _)
        | IrOp::GenFinish(_, _)
        | IrOp::SumInit
        | IrOp::SumAddI64(_, _)
        | IrOp::PinBuffer { .. }
        | IrOp::PgoInit(_)
        | IrOp::PgoRecordParam { .. }
        | IrOp::PgoRecordBranch { .. }
        | IrOp::PgoRecordCall { .. } => false,
        IrOp::BoxInt(_) => !imm_vals.contains_key(&inst.result),
        IrOp::FastPrint(args) => !args.iter().all(|a| non_obj_vals.contains(a)),
        IrOp::CallDirect { func, .. } => {
            if *func == ir_fn.id && ir_fn.is_pure && ir_fn.return_type != IrType::Dyn {
                return false;
            }
            let Some(tf) = ir_module.functions.get(func.index()) else {
                return true;
            };
            // Pure unboxed call with no global-epoch fallback and no Dyn return cannot push to caller's temp_pool!
            !(tf.return_type != IrType::Dyn
                && tf.global_name.is_none()
                && !(!ir_module.fast_i64 && tf.is_pure && tf.deopt_fallback.is_some()))
        }
        _ => true,
    }
}

/// Forward may-dataflow tracking whether the runtime `temp_pool` could possibly hold any temporary
/// allocated since function entry or the previous `drain_temps`.
pub(crate) fn compute_may_have_temp_in(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    imm_vals: &FxHashMap<ValueId, String>,
    non_obj_vals: &FxHashSet<ValueId>,
    ir_module: &IrModule,
    safe_drain_after: &FxHashMap<BlockId, Vec<bool>>,
) -> (bool, FxHashMap<BlockId, bool>) {
    let rpo_set: FxHashSet<BlockId> = rpo.iter().copied().collect();
    let mut preds: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
    for &bid in rpo {
        ir_fn.blocks[bid.index()].terminator.for_each_succ(|succ| {
            if rpo_set.contains(&succ) {
                preds.entry(succ).or_default().push(bid);
            }
        });
    }

    let mut fn_may_alloc = false;
    for &bid in rpo {
        for inst in &ir_fn.blocks[bid.index()].insts {
            if op_may_alloc_temp_clean(inst, imm_vals, non_obj_vals, ir_fn, ir_module) {
                fn_may_alloc = true;
                break;
            }
        }
        if fn_may_alloc {
            break;
        }
    }
    if !fn_may_alloc {
        let zeros = rpo.iter().map(|&b| (b, false)).collect();
        return (false, zeros);
    }

    let mut in_may: FxHashMap<BlockId, bool> = rpo.iter().map(|&b| (b, false)).collect();
    let mut out_may: FxHashMap<BlockId, bool> = rpo.iter().map(|&b| (b, false)).collect();

    for _round in 0..32 {
        let mut changed = false;
        for &bid in rpo {
            let new_in = if bid == BlockId(0) {
                false
            } else {
                preds
                    .get(&bid)
                    .is_some_and(|ps| ps.iter().any(|p| out_may.get(p).copied().unwrap_or(false)))
            };
            let drain_flags = safe_drain_after.get(&bid);
            let mut cur = new_in;
            for (idx, inst) in ir_fn.blocks[bid.index()].insts.iter().enumerate() {
                if op_may_alloc_temp_clean(inst, imm_vals, non_obj_vals, ir_fn, ir_module) {
                    cur = true;
                }
                if cur
                    && drain_flags.is_some_and(|f| f.get(idx).copied().unwrap_or(false))
                    && match &inst.op {
                        IrOp::StoreLocal(loc, _) => ir_fn.locals[loc.index()].ty == IrType::Dyn,
                        IrOp::StoreGlobal(_, _) | IrOp::DelGlobal(_) => true,
                        _ => false,
                    }
                {
                    cur = false;
                }
            }
            if in_may.get(&bid).copied() != Some(new_in) {
                in_may.insert(bid, new_in);
                changed = true;
            }
            if out_may.get(&bid).copied() != Some(cur) {
                out_may.insert(bid, cur);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    (true, in_may)
}

/// Returns `true` if `ir_fn` could possibly raise an exception (directly or transitively through
/// any reachable call), used to safely elide `tb_push`/`tb_pop_ret` on provably non-raising leaves.
pub(crate) fn fn_may_raise_clean(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    nonzero_floats: &FxHashSet<ValueId>,
) -> bool {
    rpo.iter().any(|&bid| {
        ir_fn.blocks[bid.index()].insts.iter().any(|inst| {
            op_can_observe_line_clean(&inst.op, nonzero_floats)
                || matches!(
                    inst.op,
                    IrOp::Raise(_)
                        | IrOp::RaiseFrom(_, _)
                        | IrOp::RaiseStatic { .. }
                        | IrOp::AssertFail(_)
                        | IrOp::CheckExc
                )
        })
    })
}

/// Computes `(reachable_fns, indirect_thunk_fns)` for `ir_module`:
/// - `reachable_fns`: functions reachable from `ir_module.entry` via `CallDirect`, `MakeFunc`,
///   `MakeGenerator`, `deopt_fallback`, or `PicMethodId::preload_spec`.
/// - `indirect_thunk_fns`: subset of `reachable_fns` that may ever be dispatched dynamically via
///   `pyc_rt_register_fn` (`MakeFunc`, `MakeGenerator`, `PicMethodId::preload_spec`, or any
///   function with `global_name.is_some()` still present).
pub(crate) fn compute_module_fn_liveness(
    ir_module: &IrModule,
) -> (FxHashSet<FuncId>, FxHashSet<FuncId>) {
    let mut reachable: FxHashSet<FuncId> = FxHashSet::default();
    let mut indirect: FxHashSet<FuncId> = FxHashSet::default();
    let mut work: Vec<FuncId> = Vec::new();

    if ir_module.entry.index() < ir_module.functions.len() {
        reachable.insert(ir_module.entry);
        work.push(ir_module.entry);
    }

    while let Some(fid) = work.pop() {
        let Some(func) = ir_module.functions.get(fid.index()) else {
            continue;
        };
        if let Some(fb) = func.deopt_fallback
            && fb.index() < ir_module.functions.len()
            && reachable.insert(fb)
        {
            work.push(fb);
        }
        for bid in crate::helpers::reachable_rpo(func) {
            let bb = &func.blocks[bid.index()];
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::CallDirect { func: target, .. } => {
                        if target.index() < ir_module.functions.len() && reachable.insert(*target) {
                            work.push(*target);
                        }
                    }
                    IrOp::MakeFunc { func: target, .. } => {
                        if target.index() < ir_module.functions.len() {
                            indirect.insert(*target);
                            if reachable.insert(*target) {
                                work.push(*target);
                            }
                        }
                    }
                    IrOp::MakeGenerator { resume_func, .. } => {
                        if resume_func.index() < ir_module.functions.len() {
                            indirect.insert(*resume_func);
                            if reachable.insert(*resume_func) {
                                work.push(*resume_func);
                            }
                        }
                    }
                    IrOp::PicMethodId { preload_spec, .. } if !preload_spec.is_empty() => {
                        for entry in preload_spec.split(';') {
                            if let Some((fid_str, _)) = entry.split_once(':')
                                && let Ok(id) = fid_str.parse::<u32>()
                            {
                                let f = FuncId(id);
                                if f.index() < ir_module.functions.len() {
                                    indirect.insert(f);
                                    if reachable.insert(f) {
                                        work.push(f);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    (reachable, indirect)
}
