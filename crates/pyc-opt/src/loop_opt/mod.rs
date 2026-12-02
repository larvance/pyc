//! Phase 14 Loop-Invariant Code Motion (LICM), Bounds-Check Elimination (BCE), and
//! Adaptive Homogeneous Container / Zero-Copy Buffer Loop Specialization (`loop_opt.rs`).
//!
//! Discovers natural loops whose body accesses loop-invariant containers (`list[bool]`,
//! `list[int]`, `list[float]`, `bytes`, `memoryview`, `array.array`, `Py_buffer`) without
//! resizing or calling arbitrary Python code. Hoists `IrOp::PinBuffer` and `IsInt`/`IsFloat`
//! guards once into a preheader (LICM), proves 1D range bounds once when affine (BCE), clones a
//! fast direct-memory loop using private fast locals and `BufLoad*`/`BufStore*`, sinks cold
//! `SetLine` into fallback blocks, and preserves the exact untouched original loop whenever
//! runtime storage, types, or bounds do not match.

mod analyze;
mod bounds;
mod clone_body;
mod clone_tail;
mod helpers;
mod hoist;
mod preheader;

use self::analyze::analyze_loop_spec;
use self::bounds::analyze_loop_bounds;
use self::clone_body::clone_fast_loop;
use self::hoist::try_hoist_native_buf_loop;
use self::preheader::emit_preheader_guards;

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BasicBlock, BlockId, FuncId, IrFunction, IrModule, LocalId, Terminator, ValueId};

pub(super) const BUF_KIND_BOOL: u8 = 0;
pub(super) const BUF_KIND_I64: u8 = 1;
pub(super) const BUF_KIND_F64: u8 = 2;
pub(super) const BUF_KIND_U8: u8 = 3;
pub(super) const BUF_KIND_I32: u8 = 4;
pub(super) const BUF_KIND_F32: u8 = 5;

/// Upper bound (`10^9`) for preheader-guarded loop-invariant index integers so any single
/// `a * b +/- c` index calculation fits strictly within `[0, 10^18 + 10^9] < i64::MAX`.
pub(super) const SAFE_IDX_BOUND: i64 = 1_000_000_000;

/// Runs Phase 14 + Phase 27 loop container pinning, LICM, BCE, and pure-callee fast-loop inlining
/// across all functions in `module`.
/// Returns `true` if any loop was specialized (signaling `pyc-opt` to run a post-unbox/DCE pass).
pub fn optimize_loops_module(module: &mut IrModule) -> bool {
    let mut any_changed = false;
    let entry_id = module.entry;
    let orig_fns = module.functions.clone();
    let mut next_fn_id = u32::try_from(module.functions.len()).unwrap_or(u32::MAX);
    let mut noguard_clones: FxHashMap<FuncId, FuncId> = FxHashMap::default();
    let mut new_fns: Vec<IrFunction> = Vec::new();

    for func in &mut module.functions {
        // Avoid duplicating giant top-level scripts; specialize real functions & specialized twins.
        if func.id == entry_id {
            continue;
        }
        if optimize_loops_function(
            func,
            &orig_fns,
            &mut next_fn_id,
            &mut noguard_clones,
            &mut new_fns,
        ) {
            any_changed = true;
        }
    }
    if !new_fns.is_empty() {
        module.functions.extend(new_fns);
    }
    any_changed
}

/// Container identity: either a loop-invariant `LocalId` or a dominating `ValueId` defined outside the loop.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub(super) enum ContainerKey {
    Local(LocalId),
    Val(ValueId),
}

#[derive(Clone, Debug)]
pub(super) struct NaturalLoop {
    pub(super) header: BlockId,
    pub(super) body: FxHashSet<BlockId>,
    pub(super) outside_preds: Vec<BlockId>,
}

#[derive(Clone, Debug)]
pub(super) struct RangeLoopInfo {
    pub(super) cur_loc: LocalId,
    pub(super) stop_loc: LocalId,
    pub(super) step_pos_loc: Option<LocalId>,
    pub(super) target_locals: FxHashSet<LocalId>,
}

fn optimize_loops_function(
    func: &mut IrFunction,
    all_fns: &[IrFunction],
    next_fn_id: &mut u32,
    noguard_clones: &mut FxHashMap<FuncId, FuncId>,
    new_fns: &mut Vec<IrFunction>,
) -> bool {
    let mut changed = false;
    let mut already_guarded_blocks: FxHashSet<BlockId> = FxHashSet::default();

    for _round in 0..4 {
        let loops = find_natural_loops(func);
        // Sort outermost-first (largest body first) so nested matrix loops pin `a, b, c` ONCE outside `i`!
        let mut sorted = loops;
        sorted.sort_by_key(|a| std::cmp::Reverse(a.body.len()));

        let mut did_one = false;
        for lp in sorted {
            if already_guarded_blocks.contains(&lp.header) {
                continue;
            }
            if lp.outside_preds.is_empty() || lp.header == BlockId(0) {
                continue;
            }
            if try_specialize_loop(func, &lp, all_fns, next_fn_id, noguard_clones, new_fns)
                .is_some()
                || try_hoist_native_buf_loop(func, &lp).is_some()
            {
                already_guarded_blocks.extend(lp.body.iter().copied());
                changed = true;
                did_one = true;
                break;
            }
        }
        if !did_one {
            break;
        }
    }
    changed
}

/// Computes dominators and extracts all single-header natural loops.
fn find_natural_loops(func: &IrFunction) -> Vec<NaturalLoop> {
    let n = func.blocks.len();
    if n < 2 {
        return Vec::new();
    }

    let mut reachable = vec![false; n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for s in block_succs(&func.blocks[u]) {
            let si = s.index();
            if si < n {
                preds[si].push(u);
                if !reachable[si] {
                    reachable[si] = true;
                    stack.push(si);
                }
            }
        }
    }

    let all_reach: FxHashSet<usize> = (0..n).filter(|&i| reachable[i]).collect();
    let mut dom: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); n];
    dom[0].insert(0);
    for &b in &all_reach {
        if b != 0 {
            dom[b] = all_reach.clone();
        }
    }

    loop {
        let mut changed = false;
        for b in 1..n {
            if !reachable[b] {
                continue;
            }
            let rpreds: Vec<usize> = preds[b].iter().copied().filter(|&p| reachable[p]).collect();
            if rpreds.is_empty() {
                continue;
            }
            let mut new_dom = dom[rpreds[0]].clone();
            for &p in &rpreds[1..] {
                new_dom.retain(|x| dom[p].contains(x));
            }
            new_dom.insert(b);
            if new_dom != dom[b] {
                dom[b] = new_dom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut by_header: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for tail in 0..n {
        if !reachable[tail] {
            continue;
        }
        for succ in block_succs(&func.blocks[tail]) {
            let h = succ.index();
            if h < n && dom[tail].contains(&h) {
                by_header.entry(h).or_default().push(tail);
            }
        }
    }

    let mut out = Vec::new();
    for (h, tails) in by_header {
        let mut body = FxHashSet::default();
        body.insert(BlockId(u32::try_from(h).unwrap_or(0)));
        let mut work: Vec<usize> = Vec::new();
        for t in tails {
            let tid = BlockId(u32::try_from(t).unwrap_or(0));
            if body.insert(tid) {
                work.push(t);
            }
        }
        while let Some(cur) = work.pop() {
            for &p in &preds[cur] {
                if !reachable[p] {
                    continue;
                }
                let pid = BlockId(u32::try_from(p).unwrap_or(0));
                if body.insert(pid) {
                    work.push(p);
                }
            }
        }

        let outside_preds: Vec<BlockId> = preds[h]
            .iter()
            .copied()
            .filter(|&p| reachable[p] && !body.contains(&BlockId(u32::try_from(p).unwrap_or(0))))
            .map(|p| BlockId(u32::try_from(p).unwrap_or(0)))
            .collect();

        out.push(NaturalLoop {
            header: BlockId(u32::try_from(h).unwrap_or(0)),
            body,
            outside_preds,
        });
    }
    out
}

pub(super) fn block_succs(bb: &BasicBlock) -> Vec<BlockId> {
    match bb.terminator {
        Terminator::Jump(t, _) => vec![t],
        Terminator::Branch {
            then_bb, else_bb, ..
        } => vec![then_bb, else_bb],
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

/// Checks loop safety, discovers loop-invariant containers, invariant integer scalars,
/// live-in/private loop locals, proves optional 1D BCE bounds, and emits a guarded preheader
/// + cloned fast loop with untouched slow-loop fallback.
fn try_specialize_loop(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    all_fns: &[IrFunction],
    next_fn_id: &mut u32,
    noguard_clones: &mut FxHashMap<FuncId, FuncId>,
    new_fns: &mut Vec<IrFunction>,
) -> Option<BlockId> {
    let analysis = analyze_loop_spec(func, lp, all_fns)?;
    let mut bounds = analyze_loop_bounds(func, lp, &analysis)?;
    let preheader = emit_preheader_guards(func, lp, &analysis, &mut bounds);
    clone_fast_loop(
        func,
        lp,
        &analysis,
        &bounds,
        preheader,
        all_fns,
        next_fn_id,
        noguard_clones,
        new_fns,
    )
}
