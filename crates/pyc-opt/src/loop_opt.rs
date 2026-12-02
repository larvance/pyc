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

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BasicBlock, BinOpKind, BlockId, CmpKind, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType,
    LocalId, Terminator, ValueId,
};

use crate::passes::{visit_op_uses_mut_pub, visit_op_uses_pub};
use crate::scev::{AccessBoundProof, FunctionScev};

const BUF_KIND_BOOL: u8 = 0;
const BUF_KIND_I64: u8 = 1;
const BUF_KIND_F64: u8 = 2;
const BUF_KIND_U8: u8 = 3;
const BUF_KIND_I32: u8 = 4;
const BUF_KIND_F32: u8 = 5;

/// Upper bound (`10^9`) for preheader-guarded loop-invariant index integers so any single
/// `a * b +/- c` index calculation fits strictly within `[0, 10^18 + 10^9] < i64::MAX`.
const SAFE_IDX_BOUND: i64 = 1_000_000_000;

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
enum ContainerKey {
    Local(LocalId),
    Val(ValueId),
}

#[derive(Clone, Debug)]
struct NaturalLoop {
    header: BlockId,
    body: FxHashSet<BlockId>,
    outside_preds: Vec<BlockId>,
}

#[derive(Clone, Debug)]
struct RangeLoopInfo {
    cur_loc: LocalId,
    stop_loc: LocalId,
    step_pos_loc: Option<LocalId>,
    target_locals: FxHashSet<LocalId>,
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

fn block_succs(bb: &BasicBlock) -> Vec<BlockId> {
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
    // 1. Scan instructions in loop body for safety, modified locals, and GetItem/SetItem ops.
    let mut modified_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut read_locals: FxHashSet<LocalId> = FxHashSet::default();
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    let mut has_subscript = false;
    let mut has_pure_direct_call = false;
    let mut has_guarded_pure_call = false;

    for &bid in &lp.body {
        let bb = &func.blocks[bid.index()];
        for inst in &bb.insts {
            loop_defs.insert(inst.result);
            match &inst.op {
                IrOp::LoadLocal(loc) => {
                    read_locals.insert(*loc);
                }
                IrOp::StoreLocal(loc, _) => {
                    modified_locals.insert(*loc);
                }
                IrOp::GetItem(_, _) | IrOp::SetItem(_, _, _) => {
                    has_subscript = true;
                }
                // Already specialized loop -> do not re-specialize!
                IrOp::PinBuffer { .. }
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
                | IrOp::IsFloat(_) => return None,
                // Phase 27: Allow `CallDirect` to pure specialized scalar-returning callees
                // (provably cannot mutate containers or globals when `GLOBAL_FN_EPOCH == 0`).
                IrOp::CallDirect {
                    func: target_id, ..
                } => {
                    let callee = all_fns.get(target_id.index())?;
                    if callee.id == func.id
                        || !callee.is_pure
                        || !callee.is_specialized
                        || callee.return_type == IrType::Dyn
                    {
                        return None;
                    }
                    has_pure_direct_call = true;
                    if callee.global_name.is_some() {
                        has_guarded_pure_call = true;
                    }
                }
                // Disallow side-effecting calls, container mutations, or generators inside fast loop!
                IrOp::CallDyn { .. }
                | IrOp::CallDynEx { .. }
                | IrOp::ListAppend(_, _)
                | IrOp::ListExtend(_, _)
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

    if !has_subscript {
        return None;
    }

    // Build global def map across `func`.
    let mut def_map: FxHashMap<ValueId, &IrInst> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_map.insert(inst.result, inst);
        }
    }

    let resolve_container = |mut v: ValueId| -> Option<ContainerKey> {
        for _ in 0..4 {
            let inst = def_map.get(&v)?;
            match inst.op {
                IrOp::Copy(src) => v = src,
                IrOp::LoadLocal(loc) => {
                    if !modified_locals.contains(&loc) && !func.locals[loc.index()].is_cell {
                        return Some(ContainerKey::Local(loc));
                    }
                    return None;
                }
                _ => {
                    if !loop_defs.contains(&v) {
                        return Some(ContainerKey::Val(v));
                    }
                    return None;
                }
            }
        }
        None
    };

    // 2. Discover loop-invariant `Dyn` integer locals (`n`, outer `__range_stop_*`) used as range
    //    bounds or index arithmetic operands inside the loop!
    let mut invariant_int_locals: FxHashSet<LocalId> = FxHashSet::default();
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            match inst.op {
                IrOp::StoreLocal(dst, val)
                    if func.locals[dst.index()].name.starts_with("__range_stop_") =>
                {
                    if let Some(src_loc) = load_local_of(val, &def_map)
                        && !modified_locals.contains(&src_loc)
                        && !func.locals[src_loc.index()].is_cell
                        && func.locals[src_loc.index()].ty == IrType::Dyn
                    {
                        invariant_int_locals.insert(src_loc);
                    }
                }
                IrOp::DynCmp(
                    CmpKind::Lt
                    | CmpKind::LtE
                    | CmpKind::Gt
                    | CmpKind::GtE
                    | CmpKind::Eq
                    | CmpKind::NotEq,
                    a,
                    b,
                ) => {
                    if is_range_or_int_val(a, &def_map, func)
                        && let Some(loc) = load_local_of(b, &def_map)
                        && !modified_locals.contains(&loc)
                        && !func.locals[loc.index()].is_cell
                        && func.locals[loc.index()].ty == IrType::Dyn
                    {
                        invariant_int_locals.insert(loc);
                    }
                    if is_range_or_int_val(b, &def_map, func)
                        && let Some(loc) = load_local_of(a, &def_map)
                        && !modified_locals.contains(&loc)
                        && !func.locals[loc.index()].is_cell
                        && func.locals[loc.index()].ty == IrType::Dyn
                    {
                        invariant_int_locals.insert(loc);
                    }
                }
                IrOp::DynBinOp(BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul, a, b) => {
                    if is_range_or_int_val(a, &def_map, func)
                        && let Some(loc) = load_local_of(b, &def_map)
                        && !modified_locals.contains(&loc)
                        && !func.locals[loc.index()].is_cell
                        && func.locals[loc.index()].ty == IrType::Dyn
                    {
                        invariant_int_locals.insert(loc);
                    }
                    if is_range_or_int_val(b, &def_map, func)
                        && let Some(loc) = load_local_of(a, &def_map)
                        && !modified_locals.contains(&loc)
                        && !func.locals[loc.index()].is_cell
                        && func.locals[loc.index()].ty == IrType::Dyn
                    {
                        invariant_int_locals.insert(loc);
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Collect all containers & validate all index expressions.
    let mut containers: FxHashMap<ContainerKey, (bool, Option<u8>)> = FxHashMap::default();
    let mut getitem_res_to_key: FxHashMap<ValueId, ContainerKey> = FxHashMap::default();
    let mut setitem_val_to_key: Vec<(ValueId, ContainerKey)> = Vec::new();

    // Pre-detect integer-typed containers (e.g., `list(range(n))`, `[0] * n`) so `k = perm[0]`
    // and `j = k` are immediately recognized as integer-like index expressions in `while` loops!
    let mut pre_i64_containers: FxHashSet<ContainerKey> = FxHashSet::default();
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            let arr_opt = match inst.op {
                IrOp::GetItem(arr, _) | IrOp::SetItem(arr, _, _) => Some(arr),
                _ => None,
            };
            if let Some(arr) = arr_opt
                && let Some(ckey) = resolve_container(arr)
                && let ContainerKey::Local(cloc) = ckey
                && infer_local_container_kind(func, cloc, &def_map) == Some(BUF_KIND_I64)
            {
                pre_i64_containers.insert(ckey);
            }
        }
    }

    // Seed integer-like locals function-wide (catches pre-loop `r = n`, `lo = 0`, `hi = len(a) - 1`,
    // plus loop-body `k = perm[0]`, `j = k`, `mid = (lo + hi) // 2`, `row_i = i * n`).
    let mut int_like_locals: FxHashSet<LocalId> = invariant_int_locals.clone();
    for decl in &func.locals {
        if decl.ty == IrType::Int64 {
            int_like_locals.insert(decl.id);
        }
    }
    for _pass in 0..5 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrOp::StoreLocal(loc, val) = inst.op
                    && !func.locals[loc.index()].is_cell
                    && is_int_like_expr(
                        val,
                        &def_map,
                        &int_like_locals,
                        &pre_i64_containers,
                        &resolve_container,
                        5,
                    )
                {
                    int_like_locals.insert(loc);
                }
            }
        }
    }

    // Also include `Dyn` locals compared against an `int_like` expression inside `lp.body` (e.g.
    // `while i < n:` where `n` is a `Dyn` parameter in an unspecialized function).
    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            if let IrOp::DynCmp(
                CmpKind::Lt
                | CmpKind::LtE
                | CmpKind::Gt
                | CmpKind::GtE
                | CmpKind::Eq
                | CmpKind::NotEq,
                a,
                b,
            ) = inst.op
            {
                if is_int_like_expr(
                    a,
                    &def_map,
                    &int_like_locals,
                    &pre_i64_containers,
                    &resolve_container,
                    4,
                ) && let Some(loc) = load_local_of(b, &def_map)
                    && !modified_locals.contains(&loc)
                    && !func.locals[loc.index()].is_cell
                    && func.locals[loc.index()].ty == IrType::Dyn
                {
                    invariant_int_locals.insert(loc);
                    int_like_locals.insert(loc);
                }
                if is_int_like_expr(
                    b,
                    &def_map,
                    &int_like_locals,
                    &pre_i64_containers,
                    &resolve_container,
                    4,
                ) && let Some(loc) = load_local_of(a, &def_map)
                    && !modified_locals.contains(&loc)
                    && !func.locals[loc.index()].is_cell
                    && func.locals[loc.index()].ty == IrType::Dyn
                {
                    invariant_int_locals.insert(loc);
                    int_like_locals.insert(loc);
                }
            }
        }
    }

    for &bid in &lp.body {
        for inst in &func.blocks[bid.index()].insts {
            match inst.op {
                IrOp::GetItem(arr, idx) => {
                    let key = resolve_container(arr)?;
                    if !is_int_like_expr(
                        idx,
                        &def_map,
                        &int_like_locals,
                        &pre_i64_containers,
                        &resolve_container,
                        6,
                    ) {
                        return None;
                    }
                    containers.entry(key).or_insert((false, None));
                    getitem_res_to_key.insert(inst.result, key);
                }
                IrOp::SetItem(arr, idx, val) => {
                    let key = resolve_container(arr)?;
                    if !is_int_like_expr(
                        idx,
                        &def_map,
                        &int_like_locals,
                        &pre_i64_containers,
                        &resolve_container,
                        6,
                    ) {
                        return None;
                    }
                    let entry = containers.entry(key).or_insert((true, None));
                    entry.0 = true;
                    setitem_val_to_key.push((val, key));
                }
                _ => {}
            }
        }
    }

    if containers.is_empty() || containers.len() > 6 {
        return None;
    }
    // Never pin a container as an invariant int too!
    for key in containers.keys() {
        if let ContainerKey::Local(l) = *key {
            invariant_int_locals.remove(&l);
        }
    }

    // 4. Unified fixed-point scalar-kind inference across GetItem, SetItem, locals, and binops!
    let mut val_kind_hints: FxHashMap<ValueId, u8> = FxHashMap::default();
    let mut local_kind_hints: FxHashMap<LocalId, u8> = FxHashMap::default();

    for decl in &func.locals {
        match decl.ty {
            IrType::Bool => {
                local_kind_hints.insert(decl.id, BUF_KIND_BOOL);
            }
            IrType::Int64 => {
                local_kind_hints.insert(decl.id, BUF_KIND_I64);
            }
            IrType::Float64 => {
                local_kind_hints.insert(decl.id, BUF_KIND_F64);
            }
            IrType::Dyn => {}
        }
    }
    for &l in &invariant_int_locals {
        local_kind_hints.insert(l, BUF_KIND_I64);
    }

    // Seed from ALL scalar literals / typed instructions in `func` (including pre-loop `acc = 0.0`, `count = 0`!).
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(k) = infer_direct_scalar_kind(inst.result, &def_map, func) {
                val_kind_hints.insert(inst.result, k);
            } else if matches!(inst.op, IrOp::CallDirect { .. }) {
                match inst.ty {
                    IrType::Bool => {
                        val_kind_hints.insert(inst.result, BUF_KIND_BOOL);
                    }
                    IrType::Int64 => {
                        val_kind_hints.insert(inst.result, BUF_KIND_I64);
                    }
                    IrType::Float64 => {
                        val_kind_hints.insert(inst.result, BUF_KIND_F64);
                    }
                    IrType::Dyn => {}
                }
            }
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op
                && let Some(&k) = val_kind_hints.get(&val)
            {
                local_kind_hints.entry(loc).or_insert(k);
            }
        }
    }

    // Dependency graph: ValueId -> set of ContainerKeys whose GetItem flowed into this value.
    let mut val_to_containers: FxHashMap<ValueId, Vec<ContainerKey>> = FxHashMap::default();
    let mut local_to_containers: FxHashMap<LocalId, Vec<ContainerKey>> = FxHashMap::default();
    for (&res, &key) in &getitem_res_to_key {
        val_to_containers.entry(res).or_default().push(key);
    }

    for _pass in 0..5 {
        for &bid in &lp.body {
            for inst in &func.blocks[bid.index()].insts {
                match inst.op {
                    IrOp::LoadLocal(loc) => {
                        if let Some(&k) = local_kind_hints.get(&loc) {
                            val_kind_hints.entry(inst.result).or_insert(k);
                        }
                        if let Some(deps) = local_to_containers.get(&loc).cloned() {
                            val_to_containers
                                .entry(inst.result)
                                .or_default()
                                .extend(deps);
                        }
                    }
                    IrOp::Copy(src) => {
                        if let Some(&k) = val_kind_hints.get(&src) {
                            val_kind_hints.entry(inst.result).or_insert(k);
                        }
                        if let Some(deps) = val_to_containers.get(&src).cloned() {
                            val_to_containers
                                .entry(inst.result)
                                .or_default()
                                .extend(deps);
                        }
                    }
                    IrOp::DynTruthy(v) | IrOp::UnboxBool(v) => {
                        if let Some(&key) = getitem_res_to_key.get(&v)
                            && let Some((_, kslot)) = containers.get_mut(&key)
                            && kslot.is_none()
                        {
                            *kslot = Some(BUF_KIND_BOOL);
                        }
                    }
                    IrOp::UnboxFloat(v) => {
                        if let Some(keys) = val_to_containers.get(&v) {
                            for &key in keys {
                                if let Some((_, kslot)) = containers.get_mut(&key)
                                    && kslot.is_none()
                                {
                                    *kslot = Some(BUF_KIND_F64);
                                }
                            }
                        }
                    }
                    IrOp::UnboxInt(v) => {
                        if let Some(keys) = val_to_containers.get(&v) {
                            for &key in keys {
                                if let Some((_, kslot)) = containers.get_mut(&key)
                                    && kslot.is_none()
                                {
                                    *kslot = Some(BUF_KIND_I64);
                                }
                            }
                        }
                    }
                    IrOp::DynBinOp(op_kind, a, b) | IrOp::DynInplaceBinOp(op_kind, a, b) => {
                        let ka = val_kind_hints.get(&a).copied();
                        let kb = val_kind_hints.get(&b).copied();
                        let mut deps = Vec::new();
                        if let Some(da) = val_to_containers.get(&a) {
                            deps.extend_from_slice(da);
                        }
                        if let Some(db) = val_to_containers.get(&b) {
                            deps.extend_from_slice(db);
                        }
                        if !deps.is_empty() {
                            val_to_containers
                                .entry(inst.result)
                                .or_default()
                                .extend(deps.iter().copied());
                        }
                        let is_int_only_op = matches!(
                            op_kind,
                            BinOpKind::BitAnd
                                | BinOpKind::BitOr
                                | BinOpKind::BitXor
                                | BinOpKind::LShift
                                | BinOpKind::RShift
                        );
                        let inferred = match (ka, kb) {
                            (Some(BUF_KIND_F64), _) | (_, Some(BUF_KIND_F64)) => Some(BUF_KIND_F64),
                            (Some(BUF_KIND_I64), _) | (_, Some(BUF_KIND_I64)) => Some(BUF_KIND_I64),
                            _ if is_int_only_op => Some(BUF_KIND_I64),
                            _ => None,
                        };
                        if let Some(k) = inferred {
                            val_kind_hints.insert(inst.result, k);
                            for key in deps {
                                if let Some((_, kslot)) = containers.get_mut(&key)
                                    && kslot.is_none()
                                {
                                    *kslot = Some(k);
                                }
                            }
                        }
                    }
                    IrOp::StoreLocal(loc, v) => {
                        if let Some(&k) = val_kind_hints.get(&v) {
                            local_kind_hints.entry(loc).or_insert(k);
                        }
                        if let Some(deps) = val_to_containers.get(&v).cloned() {
                            local_to_containers
                                .entry(loc)
                                .or_default()
                                .extend(deps.iter().copied());
                            if let Some(&lk) = local_kind_hints.get(&loc) {
                                for key in deps {
                                    if let Some((_, kslot)) = containers.get_mut(&key)
                                        && kslot.is_none()
                                    {
                                        *kslot = Some(lk);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Propagate container kinds into GetItem results and from SetItem values!
        for (&res, &key) in &getitem_res_to_key {
            if let Some(&(_, Some(k))) = containers.get(&key) {
                val_kind_hints.entry(res).or_insert(k);
            }
        }
        for &(val, key) in &setitem_val_to_key {
            if let Some(&k) = val_kind_hints.get(&val) {
                if let Some((_, kslot)) = containers.get_mut(&key) {
                    match *kslot {
                        None => *kslot = Some(k),
                        Some(prev) if prev == k => {}
                        Some(_) => return None,
                    }
                }
            } else if let Some(&(_, Some(k))) = containers.get(&key) {
                val_kind_hints.insert(val, k);
            }
        }
    }

    // Check function-wide construction hints (`[True]*n`, `[0.0]*n`, `[0]*n`) for remaining unknowns.
    for (key, (_, kslot)) in &mut containers {
        if kslot.is_some() {
            continue;
        }
        if let ContainerKey::Local(loc) = *key {
            *kslot = infer_local_container_kind(func, loc, &def_map);
        }
    }

    let mut final_containers: Vec<(ContainerKey, bool, u8)> = Vec::new();
    for (key, (writable, kopt)) in containers {
        let kind = kopt?;
        final_containers.push((key, writable, kind));
    }
    final_containers.sort_by_key(|(k, _, _)| match *k {
        ContainerKey::Local(l) => (0u8, l.0),
        ContainerKey::Val(v) => (1u8, v.0),
    });

    // 5. Analyze liveness of `modified_locals` relative to `lp.body` so fast loop can privatize
    //    `Dyn` locals (eliminating slow-loop `Dyn` join poisoning in post-`loop_opt` `unbox`!).
    let mut read_outside_loop: FxHashSet<LocalId> = FxHashSet::default();
    for bb in &func.blocks {
        if lp.body.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            if let IrOp::LoadLocal(loc) = inst.op {
                read_outside_loop.insert(loc);
            }
        }
    }
    let live_in_locals = compute_loop_live_in(func, lp);

    // Classify `Dyn` modified locals into:
    // - `private_dyn_locals`: NOT live-in, NOT live-out (e.g., `s`, `row_i`, `v`, `i`, `j`, `k`, `t`).
    // - `guarded_live_in`: live-in `Float64` accumulators (`acc`, `total`, `vbv`, `vv`) — float never overflows to BigInt.
    // - `priv_live_in_dyn`: live-in `Int64`-hinted locals (`r`, `checksum`, `perm_count`, `max_flips`, `count`)
    //   privatized as `Dyn` (seeded via preheader `IsInt` + `BoxInt(UnboxInt(orig))` and copied back on exit)
    //   so post-`loop_opt` `unbox`/`checked_i64` optimizes them with ZERO 64-bit BigInt truncation risk!
    let mut private_dyn_locals: Vec<(LocalId, bool)> = Vec::new(); // (orig_loc, is_safe_i64)
    let mut guarded_live_in: Vec<(LocalId, IrType)> = Vec::new();
    let mut priv_live_in_dyn: Vec<LocalId> = Vec::new();

    // Detect `Dyn` locals in `lp.body` that only ever hold bounded index expressions (`row_i = i * n`).
    let bounded_i64_locals = find_bounded_index_locals(func, lp, &invariant_int_locals, &def_map);

    for &loc in &modified_locals {
        let decl = &func.locals[loc.index()];
        if decl.is_cell || decl.ty != IrType::Dyn {
            continue;
        }
        let is_in = live_in_locals.contains(&loc);
        let is_out = read_outside_loop.contains(&loc);
        if !is_in && !is_out {
            private_dyn_locals.push((loc, bounded_i64_locals.contains(&loc)));
        } else if is_in && let Some(&k) = local_kind_hints.get(&loc) {
            match k {
                BUF_KIND_F64 => guarded_live_in.push((loc, IrType::Float64)),
                BUF_KIND_I64 => priv_live_in_dyn.push(loc),
                _ => {}
            }
        }
    }
    private_dyn_locals.sort_by_key(|(l, _)| l.0);
    guarded_live_in.sort_by_key(|(l, _)| l.0);
    priv_live_in_dyn.sort_by_key(|l| l.0);

    let mut inv_int_list: Vec<LocalId> = invariant_int_locals.into_iter().collect();
    inv_int_list.sort_by_key(|l| l.0);
    let inv_int_set: FxHashSet<LocalId> = inv_int_list.iter().copied().collect();

    // 6. Detect 1D `range` loop bounds (including user target var `i`/`j` and 3-arg variable-step `range`!).
    let range_info = detect_range_loop_bounds(func, lp, &inv_int_set);

    let mut bce_proved: FxHashSet<ContainerKey> = FxHashSet::default();
    if let Some(ref rinfo) = range_info {
        for &(ckey, _, _) in &final_containers {
            let mut all_match = true;
            for &bid in &lp.body {
                for inst in &func.blocks[bid.index()].insts {
                    let idx_opt = match inst.op {
                        IrOp::GetItem(arr, idx) if resolve_container(arr) == Some(ckey) => {
                            Some(idx)
                        }
                        IrOp::SetItem(arr, idx, _) if resolve_container(arr) == Some(ckey) => {
                            Some(idx)
                        }
                        _ => None,
                    };
                    if let Some(idx) = idx_opt
                        && !is_direct_target_idx(idx, &rinfo.target_locals, &def_map)
                    {
                        all_match = false;
                        break;
                    }
                }
                if !all_match {
                    break;
                }
            }
            if all_match {
                bce_proved.insert(ckey);
            }
        }
    }

    // 6b. Detect 2D square-matrix affine indices (`u * dim + v` or `row_u + v` where `0 <= u, v < dim`)
    //     and nested 1D `zero_to_dim` indices (`for i in range(n): for j in range(n): ... u[j] ... out[i]`)!
    let mut bce_2d_proved: FxHashSet<ContainerKey> = FxHashSet::default();
    let mut bce_2d_dim: Option<LocalId> = None;
    let mut zero_to_dim_all: FxHashSet<LocalId> = FxHashSet::default();
    let mut pure_call_dim_loc: Option<LocalId> = None;
    if let Some(ref rinfo) = range_info
        && rinfo.step_pos_loc.is_none()
    {
        // Find the invariant `dim_loc` (or shared SSA `dim_src_val` / `dim_origin_local`)
        // copied into `rinfo.stop_loc` (e.g., `n` in `for i in range(n):`).
        let mut dim_loc = rinfo.stop_loc;
        let mut dim_src_val: Option<ValueId> = None;
        let mut dim_origin_local: Option<LocalId> = None;
        let unwrap_to_local = |mut v: ValueId| -> Option<LocalId> {
            for _ in 0..4 {
                match def_map.get(&v).map(|i| &i.op) {
                    Some(IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s)) => v = *s,
                    Some(IrOp::LoadLocal(l)) => return Some(*l),
                    _ => return None,
                }
            }
            None
        };
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrOp::StoreLocal(dst, val) = inst.op
                    && dst == rinfo.stop_loc
                {
                    dim_src_val = Some(val);
                    if let Some(src_l) = unwrap_to_local(val)
                        && !modified_locals.contains(&src_l)
                    {
                        dim_origin_local = Some(src_l);
                        if inv_int_set.contains(&src_l)
                            || func.locals[src_l.index()].ty == IrType::Int64
                        {
                            dim_loc = src_l;
                        }
                    }
                }
            }
        }
        if inv_int_set.contains(&dim_loc) || func.locals[dim_loc.index()].ty == IrType::Int64 {
            // Collect all `__range_i_*` loops inside `func` initialized to 0 and bounded by `dim_loc`!
            let mut dim_stops: FxHashSet<LocalId> = FxHashSet::default();
            dim_stops.insert(rinfo.stop_loc);
            dim_stops.insert(dim_loc);
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let IrOp::StoreLocal(dst, val) = inst.op
                        && func.locals[dst.index()].name.starts_with("__range_stop_")
                        && (load_local_of(val, &def_map) == Some(dim_loc)
                            || dim_src_val == Some(val)
                            || (dim_origin_local.is_some()
                                && unwrap_to_local(val) == dim_origin_local))
                    {
                        dim_stops.insert(dst);
                    }
                }
            }

            let mut zero_inited_range: FxHashSet<LocalId> = FxHashSet::default();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let IrOp::StoreLocal(dst, val) = inst.op
                        && func.locals[dst.index()].name.starts_with("__range_i_")
                        && let Some(d) = def_map.get(&val)
                        && matches!(d.op, IrOp::ConstInt(0))
                    {
                        zero_inited_range.insert(dst);
                    }
                }
            }

            let mut zero_to_dim: FxHashSet<LocalId> = FxHashSet::default();
            let matches_dim_val = |mut v: ValueId| -> bool {
                for _ in 0..4 {
                    if dim_src_val == Some(v) {
                        return true;
                    }
                    match def_map.get(&v).map(|i| &i.op) {
                        Some(IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s)) => v = *s,
                        Some(IrOp::LoadLocal(sl)) => {
                            return dim_stops.contains(sl) || dim_origin_local == Some(*sl);
                        }
                        _ => return false,
                    }
                }
                false
            };
            for bb in &func.blocks {
                let mut lmap: FxHashMap<ValueId, LocalId> = FxHashMap::default();
                for inst in &bb.insts {
                    match inst.op {
                        IrOp::LoadLocal(l) => {
                            lmap.insert(inst.result, l);
                        }
                        IrOp::BoxInt(s) | IrOp::Copy(s) => {
                            if let Some(&l) = lmap.get(&s) {
                                lmap.insert(inst.result, l);
                            }
                        }
                        IrOp::IntCmp(CmpKind::Lt, a, b) | IrOp::DynCmp(CmpKind::Lt, a, b) => {
                            if let Some(&cl) = lmap.get(&a)
                                && zero_inited_range.contains(&cl)
                                && (lmap.get(&b).is_some_and(|sl| dim_stops.contains(sl))
                                    || matches_dim_val(b))
                            {
                                zero_to_dim.insert(cl);
                            }
                        }
                        _ => {}
                    }
                }
            }
            // Add user loop-target locals (`i`, `j`, `k`) assigned strictly from `zero_to_dim`.
            let mut z_tot: FxHashMap<LocalId, u32> = FxHashMap::default();
            let mut z_ok: FxHashMap<LocalId, u32> = FxHashMap::default();
            for &bid in &lp.body {
                for inst in &func.blocks[bid.index()].insts {
                    if let IrOp::StoreLocal(dst, val) = inst.op {
                        *z_tot.entry(dst).or_insert(0) += 1;
                        if let Some(src_l) = load_local_of(val, &def_map)
                            && zero_to_dim.contains(&src_l)
                        {
                            *z_ok.entry(dst).or_insert(0) += 1;
                        }
                    }
                }
            }
            for (loc, tot) in z_tot {
                if tot > 0 && z_ok.get(&loc).copied().unwrap_or(0) == tot {
                    zero_to_dim.insert(loc);
                }
            }

            // Phase 27: Nested 1D BCE for any container indexed strictly by `zero_to_dim` counters!
            for &(ckey, _, _) in &final_containers {
                if bce_proved.contains(&ckey) {
                    continue;
                }
                let mut all_1d_dim = true;
                for &bid in &lp.body {
                    for inst in &func.blocks[bid.index()].insts {
                        let idx_opt = match inst.op {
                            IrOp::GetItem(arr, idx) if resolve_container(arr) == Some(ckey) => {
                                Some(idx)
                            }
                            IrOp::SetItem(arr, idx, _) if resolve_container(arr) == Some(ckey) => {
                                Some(idx)
                            }
                            _ => None,
                        };
                        if let Some(idx) = idx_opt
                            && !is_direct_target_idx(idx, &zero_to_dim, &def_map)
                        {
                            all_1d_dim = false;
                            break;
                        }
                    }
                    if !all_1d_dim {
                        break;
                    }
                }
                if all_1d_dim {
                    bce_proved.insert(ckey);
                }
            }

            if has_pure_direct_call {
                pure_call_dim_loc = Some(dim_loc);
            }
            zero_to_dim_all = zero_to_dim.clone();

            // Collect `row_stride` locals (`row_i = i * n`) whose ONLY store in `lp.body` is `u * dim_loc`.
            let is_mul_by_dim = |v: ValueId| -> bool {
                let Some(inst) = def_map.get(&v) else {
                    return false;
                };
                match inst.op {
                    IrOp::DynBinOp(BinOpKind::Mul, a, b)
                    | IrOp::IntMul(a, b)
                    | IrOp::CheckedIntMul(a, b) => {
                        let la = load_local_of(a, &def_map);
                        let lb = load_local_of(b, &def_map);
                        (la.is_some_and(|l| zero_to_dim.contains(&l)) && lb == Some(dim_loc))
                            || (lb.is_some_and(|l| zero_to_dim.contains(&l)) && la == Some(dim_loc))
                    }
                    _ => false,
                }
            };
            let mut row_tot: FxHashMap<LocalId, u32> = FxHashMap::default();
            let mut row_ok: FxHashMap<LocalId, u32> = FxHashMap::default();
            for &bid in &lp.body {
                for inst in &func.blocks[bid.index()].insts {
                    if let IrOp::StoreLocal(dst, val) = inst.op {
                        *row_tot.entry(dst).or_insert(0) += 1;
                        if is_mul_by_dim(val) {
                            *row_ok.entry(dst).or_insert(0) += 1;
                        }
                    }
                }
            }
            let mut row_locals: FxHashSet<LocalId> = FxHashSet::default();
            for (loc, tot) in row_tot {
                if tot > 0 && row_ok.get(&loc).copied().unwrap_or(0) == tot {
                    row_locals.insert(loc);
                }
            }

            let is_2d_idx = |mut v: ValueId| -> bool {
                for _ in 0..3 {
                    let Some(inst) = def_map.get(&v) else {
                        return false;
                    };
                    match inst.op {
                        IrOp::Copy(s) | IrOp::BoxInt(s) => v = s,
                        IrOp::DynBinOp(BinOpKind::Add, a, b)
                        | IrOp::IntAdd(a, b)
                        | IrOp::CheckedIntAdd(a, b) => {
                            let is_row = |x: ValueId| {
                                is_mul_by_dim(x)
                                    || load_local_of(x, &def_map)
                                        .is_some_and(|l| row_locals.contains(&l))
                            };
                            let is_col = |x: ValueId| {
                                load_local_of(x, &def_map).is_some_and(|l| zero_to_dim.contains(&l))
                            };
                            return (is_row(a) && is_col(b)) || (is_row(b) && is_col(a));
                        }
                        _ => return false,
                    }
                }
                false
            };

            for &(ckey, _, _) in &final_containers {
                if bce_proved.contains(&ckey) {
                    continue;
                }
                let mut all_2d = true;
                for &bid in &lp.body {
                    for inst in &func.blocks[bid.index()].insts {
                        let idx_opt = match inst.op {
                            IrOp::GetItem(arr, idx) if resolve_container(arr) == Some(ckey) => {
                                Some(idx)
                            }
                            IrOp::SetItem(arr, idx, _) if resolve_container(arr) == Some(ckey) => {
                                Some(idx)
                            }
                            _ => None,
                        };
                        if let Some(idx) = idx_opt
                            && !is_2d_idx(idx)
                        {
                            all_2d = false;
                            break;
                        }
                    }
                    if !all_2d {
                        break;
                    }
                }
                if all_2d {
                    bce_2d_proved.insert(ckey);
                    bce_2d_dim = Some(dim_loc);
                }
            }
        }
    }

    // 6c. Phase 28 Generalized Loop SCEV & Per-Access Bounds Proof (`for` AND `while` loops)!
    // Discover any invariant integer dim local (`n`, `__range_stop_*`) used as upper bound in
    // inner loops of `lp.body`, check `0 <= dim <= len(c)` in the preheader, and prove Tier-2 BCE
    // (`ProvenInBounds`) or Tier-1b (`ProvenNonNeg`) per-access + overflow-free SCEV IV steps!
    let scev = FunctionScev::analyze(func);
    let mut scev_nonneg_locals: FxHashSet<LocalId> = inv_int_set.clone();
    let mut scev_len_ge_by_container: FxHashMap<ContainerKey, FxHashSet<LocalId>> =
        FxHashMap::default();
    let mut scev_dim_checks: Vec<(ContainerKey, LocalId)> = Vec::new();
    {
        // Candidate invariant dim locals that can be checked `0 <= dim <= len(c)` in preheader:
        // include `inv_int_set` plus any invariant `IrType::Int64` local (like specialized `n: i64`).
        let mut cand_dims: Vec<LocalId> = inv_int_list.clone();
        for decl in &func.locals {
            if decl.ty == IrType::Int64
                && !modified_locals.contains(&decl.id)
                && !decl.is_cell
                && !cand_dims.contains(&decl.id)
                && read_locals.contains(&decl.id)
            {
                cand_dims.push(decl.id);
            }
        }
        // Also alias inner `__range_stop_*` locals assigned from a candidate dim local!
        let mut dim_aliases: FxHashMap<LocalId, LocalId> = FxHashMap::default();
        for &bid in &lp.body {
            for inst in &func.blocks[bid.index()].insts {
                if let IrOp::StoreLocal(dst, val) = inst.op
                    && func.locals[dst.index()].name.starts_with("__range_stop_")
                    && let Some(src_l) = load_local_of(val, &def_map)
                    && cand_dims.contains(&src_l)
                {
                    dim_aliases.insert(dst, src_l);
                }
            }
        }

        // Only emit preheader `0 <= dim <= len(c)` if `dim` (or an alias) actually bounds a loop
        // inside `lp.body` that indexes container `c` (so we never reject valid `n > len` loops that
        // don't access `c` up to `n`!).
        let mut needed_dim_checks: FxHashSet<(ContainerKey, LocalId)> = FxHashSet::default();
        for inner_lp in &scev.loops {
            if !lp.body.contains(&inner_lp.header) {
                continue;
            }
            if let Some(ref g) = inner_lp.guard
                && g.kind == CmpKind::Lt
                && let crate::scev::ScevExpr::Local(ub_loc) = g.rhs
            {
                let canonical_dim = dim_aliases.get(&ub_loc).copied().unwrap_or(ub_loc);
                if cand_dims.contains(&canonical_dim) {
                    for &ib in &inner_lp.body {
                        for inst in &func.blocks[ib.index()].insts {
                            let c_idx = match inst.op {
                                IrOp::GetItem(arr, idx) | IrOp::SetItem(arr, idx, _) => {
                                    resolve_container(arr).map(|ck| (ck, idx))
                                }
                                _ => None,
                            };
                            if let Some((ck, idx)) = c_idx
                                && load_local_of(idx, &def_map) == Some(g.lhs_local)
                            {
                                needed_dim_checks.insert((ck, canonical_dim));
                                scev_len_ge_by_container
                                    .entry(ck)
                                    .or_default()
                                    .insert(ub_loc);
                                scev_len_ge_by_container
                                    .entry(ck)
                                    .or_default()
                                    .insert(canonical_dim);
                                scev_nonneg_locals.insert(canonical_dim);
                                scev_nonneg_locals.insert(ub_loc);
                            }
                        }
                    }
                }
            }
        }
        for pair in needed_dim_checks {
            scev_dim_checks.push(pair);
        }
        scev_dim_checks.sort_by_key(|(ck, dl)| {
            (
                match *ck {
                    ContainerKey::Local(l) => (0u8, l.0),
                    ContainerKey::Val(v) => (1u8, v.0),
                },
                dl.0,
            )
        });
    }

    // Pre-compute per-access SCEV bounds proofs for every GetItem / SetItem in `lp.body`.
    let mut access_proofs: FxHashMap<(BlockId, usize), AccessBoundProof> = FxHashMap::default();
    let empty_loc_set: FxHashSet<LocalId> = FxHashSet::default();
    for &bid in &lp.body {
        for (i_idx, inst) in func.blocks[bid.index()].insts.iter().enumerate() {
            let c_idx = match inst.op {
                IrOp::GetItem(arr, idx) | IrOp::SetItem(arr, idx, _) => {
                    resolve_container(arr).map(|ck| (ck, idx))
                }
                _ => None,
            };
            if let Some((ck, idx)) = c_idx {
                let len_ge = scev_len_ge_by_container.get(&ck).unwrap_or(&empty_loc_set);
                let proof =
                    scev.prove_access_bound(bid, idx, &def_map, len_ge, &scev_nonneg_locals, false);
                if proof != AccessBoundProof::Unknown {
                    access_proofs.insert((bid, i_idx), proof);
                }
            }
        }
    }

    // Pre-compute overflow-free SCEV IV step updates (`i += 1`, `j -= 1`) inside `lp.body`!
    let mut scev_safe_steps: FxHashMap<(BlockId, usize), (LocalId, i64)> = FxHashMap::default();
    for &bid in &lp.body {
        for (i_idx, inst) in func.blocks[bid.index()].insts.iter().enumerate() {
            let step_cand = match inst.op {
                IrOp::DynBinOp(BinOpKind::Add, a, b)
                | IrOp::DynInplaceBinOp(BinOpKind::Add, a, b) => {
                    if let (Some(l), Some(c)) =
                        (load_local_of(a, &def_map), const_i64_of(b, &def_map))
                    {
                        Some((l, c))
                    } else {
                        None
                    }
                }
                IrOp::DynBinOp(BinOpKind::Sub, a, b)
                | IrOp::DynInplaceBinOp(BinOpKind::Sub, a, b) => {
                    if let (Some(l), Some(c)) =
                        (load_local_of(a, &def_map), const_i64_of(b, &def_map))
                    {
                        c.checked_neg().map(|neg| (l, neg))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((loc, delta)) = step_cand
                && local_kind_hints.get(&loc) == Some(&BUF_KIND_I64)
                && scev.is_bounded_iv_step(bid, loc, delta, &scev_nonneg_locals)
            {
                scev_safe_steps.insert((bid, i_idx), (loc, delta));
            }
        }
    }

    // End immutable borrow of `func` before mutating!
    let body_sorted: Vec<BlockId> = {
        let mut v: Vec<BlockId> = lp.body.iter().copied().collect();
        v.sort_by_key(|b| b.0);
        v
    };

    // Allocate pinned-pointer & length locals for each container (LICM storage).
    let mut pin_locals: FxHashMap<ContainerKey, (LocalId, LocalId, u8)> = FxHashMap::default();
    for &(ckey, _writable, kind) in &final_containers {
        let tag = func.locals.len();
        let ptr_loc = func.new_local(
            format!("__pin_ptr_{tag}"),
            IrType::Int64,
            None,
            false,
            false,
        );
        let len_loc = func.new_local(
            format!("__pin_len_{tag}"),
            IrType::Int64,
            None,
            false,
            false,
        );
        pin_locals.insert(ckey, (ptr_loc, len_loc, kind));
    }

    // Allocate `__pin_int_*` locals for guarded loop-invariant integer scalars (`n`, outer `__range_stop`).
    let mut pin_int_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for &orig_loc in &inv_int_list {
        let tag = func.locals.len();
        let pin_loc = func.new_local(
            format!("__pin_int_{tag}"),
            IrType::Int64,
            None,
            false,
            false,
        );
        pin_int_map.insert(orig_loc, pin_loc);
    }

    // Allocate private locals for `!live_in && !live_out` modified `Dyn` locals AND `priv_live_in_dyn`.
    let mut priv_local_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for &(orig_loc, is_safe_i64) in &private_dyn_locals {
        let tag = func.locals.len();
        let name = if is_safe_i64 {
            format!("__fast_i64_{tag}")
        } else {
            format!("__fast_loc_{tag}")
        };
        let fl = func.new_local(name, IrType::Dyn, None, false, false);
        priv_local_map.insert(orig_loc, fl);
    }
    for &orig_loc in &priv_live_in_dyn {
        let tag = func.locals.len();
        let fl = func.new_local(
            format!("__fast_dyn_acc_{tag}"),
            IrType::Dyn,
            None,
            false,
            false,
        );
        priv_local_map.insert(orig_loc, fl);
    }

    // Allocate typed fast locals for guarded live-in accumulators (`count`, `acc`, `total`).
    let mut live_in_map: FxHashMap<LocalId, (LocalId, IrType)> = FxHashMap::default();
    for &(orig_loc, ty) in &guarded_live_in {
        let tag = func.locals.len();
        let prefix = if ty == IrType::Int64 {
            "__fast_i64_acc_"
        } else {
            "__fast_f64_acc_"
        };
        let fl = func.new_local(format!("{prefix}{tag}"), ty, None, false, false);
        live_in_map.insert(orig_loc, (fl, ty));
    }

    // 7. Build preheader guard chain (`guard_entry -> ... -> fast_header`, fallback -> `lp.header`).
    let guard_entry = func.new_block();
    let mut cur_guard = guard_entry;

    // 7.0. Phase 27: Hoist `CheckGlobalEpoch` ONCE into preheader if fast loop calls any
    //      global-bound pure specialized function (`eval_a$i64_i64`), guaranteeing monkey-patch soundness!
    if has_guarded_pure_call {
        let ep_ok = func.emit(cur_guard, IrType::Bool, IrOp::CheckGlobalEpoch);
        let next_bb = func.new_block();
        func.terminate(cur_guard, Terminator::branch(ep_ok, next_bb, lp.header));
        cur_guard = next_bb;
    }

    // 7.0b. If pure specialized callees take `zero_to_dim` counters, guard `0 <= dim <= SAFE_IDX_BOUND`
    //       once in preheader so overflow-free interval proofs hold on `dim`-bounded counters!
    let mut pure_dim_bounded = false;
    if let Some(dim_loc) = pure_call_dim_loc {
        if pin_int_map.contains_key(&dim_loc) {
            pure_dim_bounded = true;
        } else if func.locals[dim_loc.index()].ty == IrType::Int64 {
            let dim_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(dim_loc));
            let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
            let ge0 = func.emit(
                cur_guard,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::GtE, dim_v, zero),
            );
            let chk_hi = func.new_block();
            func.terminate(cur_guard, Terminator::branch(ge0, chk_hi, lp.header));
            cur_guard = chk_hi;

            let max_v = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(SAFE_IDX_BOUND));
            let le_max = func.emit(
                cur_guard,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::LtE, dim_v, max_v),
            );
            let next_bb = func.new_block();
            func.terminate(cur_guard, Terminator::branch(le_max, next_bb, lp.header));
            cur_guard = next_bb;
            pure_dim_bounded = true;
        }
    }

    // 7a. Pin every container.
    for &(ckey, writable, kind) in &final_containers {
        let (ptr_loc, len_loc, _) = pin_locals[&ckey];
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
                writable,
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
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ok,
                then_bb: next_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = next_bb;
    }

    // 7b. Guard loop-invariant integer locals (`IsInt` + `0 <= val <= 10^9`).
    for &orig_loc in &inv_int_list {
        let pin_loc = pin_int_map[&orig_loc];
        let dv = func.emit(cur_guard, IrType::Dyn, IrOp::LoadLocal(orig_loc));
        let is_i = func.emit(cur_guard, IrType::Bool, IrOp::IsInt(dv));
        let unbox_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: is_i,
                then_bb: unbox_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = unbox_bb;

        let raw = func.emit(cur_guard, IrType::Int64, IrOp::UnboxInt(dv));
        let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
        let ge0 = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, raw, zero),
        );
        let chk_hi = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ge0,
                then_bb: chk_hi,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = chk_hi;

        let max_v = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(SAFE_IDX_BOUND));
        let le_max = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::LtE, raw, max_v),
        );
        func.emit(cur_guard, IrType::Dyn, IrOp::StoreLocal(pin_loc, raw));
        let next_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: le_max,
                then_bb: next_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = next_bb;
    }

    // 7c. Guard live-in accumulators (`IsFloat` / `IsInt`) and unbox into typed fast locals.
    for &(orig_loc, ty) in &guarded_live_in {
        let (fast_loc, _) = live_in_map[&orig_loc];
        let dv = func.emit(cur_guard, IrType::Dyn, IrOp::LoadLocal(orig_loc));
        let guard_op = if ty == IrType::Float64 {
            IrOp::IsFloat(dv)
        } else {
            IrOp::IsInt(dv)
        };
        let ok = func.emit(cur_guard, IrType::Bool, guard_op);
        let unbox_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ok,
                then_bb: unbox_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = unbox_bb;

        let unbox_op = if ty == IrType::Float64 {
            IrOp::UnboxFloat(dv)
        } else {
            IrOp::UnboxInt(dv)
        };
        let raw = func.emit(cur_guard, ty, unbox_op);
        func.emit(cur_guard, IrType::Dyn, IrOp::StoreLocal(fast_loc, raw));
    }

    // 7c2. Guard live-in `Int64`-hinted accumulators (`IsInt`) and copy into private `Dyn` locals
    //      via `BoxInt(UnboxInt(v))` (int-seeded for `checked_i64` with ZERO BigInt truncation!).
    for &orig_loc in &priv_live_in_dyn {
        let priv_loc = priv_local_map[&orig_loc];
        let dv = func.emit(cur_guard, IrType::Dyn, IrOp::LoadLocal(orig_loc));
        let ok = func.emit(cur_guard, IrType::Bool, IrOp::IsInt(dv));
        let seed_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ok,
                then_bb: seed_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = seed_bb;
        let raw = func.emit(cur_guard, IrType::Int64, IrOp::UnboxInt(dv));
        let boxed = func.emit(cur_guard, IrType::Dyn, IrOp::BoxInt(raw));
        func.emit(cur_guard, IrType::Dyn, IrOp::StoreLocal(priv_loc, boxed));
    }

    // 7d. Hoisted Preheader BCE checks for 1D range-indexed containers!
    let mut folded_pos_loc: Option<LocalId> = None;
    if let Some(ref rinfo) = range_info
        && !bce_proved.is_empty()
    {
        if let Some(pos_loc) = rinfo.step_pos_loc {
            let pos_v = func.emit(cur_guard, IrType::Bool, IrOp::LoadLocal(pos_loc));
            let next_bb = func.new_block();
            func.terminate(
                cur_guard,
                Terminator::Branch {
                    cond: pos_v,
                    then_bb: next_bb,
                    else_bb: lp.header,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            cur_guard = next_bb;
            folded_pos_loc = Some(pos_loc);
        }

        let cur_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(rinfo.cur_loc));
        let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
        let ge0 = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, cur_v, zero),
        );
        let next_bb = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ge0,
                then_bb: next_bb,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = next_bb;

        let stop_i64_loc = pin_int_map
            .get(&rinfo.stop_loc)
            .copied()
            .unwrap_or(rinfo.stop_loc);
        let stop_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(stop_i64_loc));
        for &(ckey, _, _) in &final_containers {
            if !bce_proved.contains(&ckey) {
                continue;
            }
            let (_, len_loc, _) = pin_locals[&ckey];
            let len_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(len_loc));
            let in_len = func.emit(
                cur_guard,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::LtE, stop_v, len_v),
            );
            let next_bb2 = func.new_block();
            func.terminate(
                cur_guard,
                Terminator::Branch {
                    cond: in_len,
                    then_bb: next_bb2,
                    else_bb: lp.header,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            cur_guard = next_bb2;
        }
    }

    // 7e. Hoisted Preheader 2D BCE checks (`0 <= dim <= 10^9` AND `dim * dim <= len`)!
    if let Some(dim_loc) = bce_2d_dim
        && !bce_2d_proved.is_empty()
    {
        let dim_i64_loc = pin_int_map.get(&dim_loc).copied().unwrap_or(dim_loc);
        let dim_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(dim_i64_loc));
        let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
        let ge0 = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::GtE, dim_v, zero),
        );
        let chk_hi = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: ge0,
                then_bb: chk_hi,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = chk_hi;

        let max_v = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(SAFE_IDX_BOUND));
        let le_max = func.emit(
            cur_guard,
            IrType::Bool,
            IrOp::IntCmp(CmpKind::LtE, dim_v, max_v),
        );
        let chk_sq = func.new_block();
        func.terminate(
            cur_guard,
            Terminator::Branch {
                cond: le_max,
                then_bb: chk_sq,
                else_bb: lp.header,
                then_args: Vec::new(),
                else_args: Vec::new(),
            },
        );
        cur_guard = chk_sq;

        let sq_v = func.emit(cur_guard, IrType::Int64, IrOp::IntMul(dim_v, dim_v));
        for &(ckey, _, _) in &final_containers {
            if !bce_2d_proved.contains(&ckey) {
                continue;
            }
            let (_, len_loc, _) = pin_locals[&ckey];
            let len_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(len_loc));
            let in_len = func.emit(
                cur_guard,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::LtE, sq_v, len_v),
            );
            let next_bb2 = func.new_block();
            func.terminate(
                cur_guard,
                Terminator::Branch {
                    cond: in_len,
                    then_bb: next_bb2,
                    else_bb: lp.header,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                },
            );
            cur_guard = next_bb2;
            bce_proved.insert(ckey);
        }
    }

    // 7f. Phase 28 SCEV Preheader `0 <= dim <= SAFE_IDX_BOUND` and `dim <= len(c)` checks!
    if !scev_dim_checks.is_empty() {
        let mut checked_dims: FxHashSet<LocalId> = pin_int_map.keys().copied().collect();
        for &(ckey, dim_loc) in &scev_dim_checks {
            let dim_i64_loc = pin_int_map.get(&dim_loc).copied().unwrap_or(dim_loc);
            let dim_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(dim_i64_loc));
            if checked_dims.insert(dim_loc) {
                let zero = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(0));
                let ge0 = func.emit(
                    cur_guard,
                    IrType::Bool,
                    IrOp::IntCmp(CmpKind::GtE, dim_v, zero),
                );
                let chk_hi = func.new_block();
                func.terminate(cur_guard, Terminator::branch(ge0, chk_hi, lp.header));
                cur_guard = chk_hi;

                let max_v = func.emit(cur_guard, IrType::Int64, IrOp::ConstInt(SAFE_IDX_BOUND));
                let le_max = func.emit(
                    cur_guard,
                    IrType::Bool,
                    IrOp::IntCmp(CmpKind::LtE, dim_v, max_v),
                );
                let next_bb = func.new_block();
                func.terminate(cur_guard, Terminator::branch(le_max, next_bb, lp.header));
                cur_guard = next_bb;
            }
            if let Some(&(_, len_loc, _)) = pin_locals.get(&ckey) {
                let len_v = func.emit(cur_guard, IrType::Int64, IrOp::LoadLocal(len_loc));
                let in_len = func.emit(
                    cur_guard,
                    IrType::Bool,
                    IrOp::IntCmp(CmpKind::LtE, dim_v, len_v),
                );
                let next_bb = func.new_block();
                func.terminate(cur_guard, Terminator::branch(in_len, next_bb, lp.header));
                cur_guard = next_bb;
            }
        }
    }

    // 8. Clone all blocks in `lp.body` into the fast loop!
    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &orig_b in &body_sorted {
        let nb = func.new_block();
        bb_map.insert(orig_b, nb);
    }

    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &orig_b in &body_sorted {
        let insts_len = func.blocks[orig_b.index()].insts.len();
        for ii in 0..insts_len {
            let old_res = func.blocks[orig_b.index()].insts[ii].result;
            let nv = ValueId(func.next_value);
            func.next_value = func.next_value.saturating_add(1);
            val_map.insert(old_res, nv);
        }
    }

    let orig_blocks_snap: Vec<(BlockId, BasicBlock)> = body_sorted
        .iter()
        .map(|&b| (b, func.blocks[b.index()].clone()))
        .collect();

    let mut orig_def_op: FxHashMap<ValueId, IrOp> = FxHashMap::default();
    let mut orig_def_ty: FxHashMap<ValueId, IrType> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            orig_def_op.insert(inst.result, inst.op.clone());
            orig_def_ty.insert(inst.result, inst.ty);
        }
    }

    let cell_locals: FxHashSet<LocalId> = func
        .locals
        .iter()
        .filter(|d| d.is_cell)
        .map(|d| d.id)
        .collect();
    let resolve_orig_container = |mut v: ValueId| -> Option<ContainerKey> {
        for _ in 0..4 {
            let op = orig_def_op.get(&v)?;
            match op {
                IrOp::Copy(src) => v = *src,
                IrOp::LoadLocal(loc) => {
                    if !modified_locals.contains(loc) && !cell_locals.contains(loc) {
                        return Some(ContainerKey::Local(*loc));
                    }
                    return None;
                }
                _ => {
                    if !loop_defs.contains(&v) {
                        return Some(ContainerKey::Val(v));
                    }
                    return None;
                }
            }
        }
        None
    };

    let map_v = |v: ValueId, vmap: &FxHashMap<ValueId, ValueId>| -> ValueId {
        vmap.get(&v).copied().unwrap_or(v)
    };

    // Build exit trampoline cache: for any target outside `lp.body`, write back `guarded_live_in`
    // and `priv_live_in_dyn` locals!
    let mut exit_trampolines: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut get_exit_target = |func: &mut IrFunction, orig_target: BlockId| -> BlockId {
        if let Some(&mapped) = bb_map.get(&orig_target) {
            return mapped;
        }
        if guarded_live_in.is_empty() && priv_live_in_dyn.is_empty() {
            return orig_target;
        }
        if let Some(&tramp) = exit_trampolines.get(&orig_target) {
            return tramp;
        }
        let tramp = func.new_block();
        for &(orig_loc, ty) in &guarded_live_in {
            let (fast_loc, _) = live_in_map[&orig_loc];
            let rv = func.emit(tramp, ty, IrOp::LoadLocal(fast_loc));
            let boxed = if ty == IrType::Float64 {
                func.emit(tramp, IrType::Dyn, IrOp::BoxFloat(rv))
            } else {
                func.emit(tramp, IrType::Dyn, IrOp::BoxInt(rv))
            };
            func.emit(tramp, IrType::Dyn, IrOp::StoreLocal(orig_loc, boxed));
        }
        for &orig_loc in &priv_live_in_dyn {
            let priv_loc = priv_local_map[&orig_loc];
            let dv = func.emit(tramp, IrType::Dyn, IrOp::LoadLocal(priv_loc));
            func.emit(tramp, IrType::Dyn, IrOp::StoreLocal(orig_loc, dv));
        }
        func.terminate(tramp, Terminator::jump(orig_target));
        exit_trampolines.insert(orig_target, tramp);
        tramp
    };

    // Determine which `Int64` locals are guaranteed bounded in `[0, SAFE_IDX_BOUND]` inside the fast loop
    // (for overflow-free `IntMul` / `IntAdd` index arithmetic like `row_i = i * n`, `k * n + j`).
    let mut safe_rank0_locals: FxHashSet<LocalId> = pin_int_map.keys().copied().collect();
    for decl in &func.locals {
        if decl.name.starts_with("__range_i_") && decl.ty == IrType::Int64 {
            safe_rank0_locals.insert(decl.id);
        }
    }
    // Also add loop-target locals (`i`, `j`, `k`) assigned strictly from a `__range_i_*` local.
    for (_, obb) in &orig_blocks_snap {
        for inst in &obb.insts {
            if let IrOp::StoreLocal(dst, src) = inst.op
                && let Some(IrOp::LoadLocal(src_loc)) = orig_def_op.get(&src)
                && safe_rank0_locals.contains(src_loc)
                && func.locals[dst.index()].ty == IrType::Int64
            {
                safe_rank0_locals.insert(dst);
            }
        }
    }

    // Track `Rank 0` (`[0, 10^9]`) and `Rank 1` (`[0, 10^18]`) locals/values inside fast loop.
    let mut fast_raw_i64: FxHashMap<ValueId, (ValueId, u8)> = FxHashMap::default();
    let mut fast_local_rank: FxHashMap<LocalId, u8> = FxHashMap::default();
    for &l in &safe_rank0_locals {
        fast_local_rank.insert(l, 0);
    }
    for &l in &bounded_i64_locals {
        fast_local_rank.entry(l).or_insert(1);
    }

    // Forward-propagate active `SetLine` across CFG so every cold `slow_op_bb` gets the exact
    // Python source line (allowing `compute_live_setlines` to eliminate `SetLine` on the fast path!).
    let mut block_in_line: FxHashMap<BlockId, u32> = FxHashMap::default();
    {
        let mut block_out_line: FxHashMap<BlockId, u32> = FxHashMap::default();
        for _pass in 0..8 {
            let mut changed = false;
            for bb in &func.blocks {
                let mut cur = block_in_line.get(&bb.id).copied();
                for inst in &bb.insts {
                    if let IrOp::SetLine(ln) = inst.op {
                        cur = Some(ln);
                    }
                }
                if let Some(ln) = cur {
                    if block_out_line.insert(bb.id, ln) != Some(ln) {
                        changed = true;
                    }
                    for succ in block_succs(bb) {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            block_in_line.entry(succ)
                        {
                            e.insert(ln);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Populate cloned fast blocks!
    for (orig_b, obb) in orig_blocks_snap {
        let mut cur_fast_bb = bb_map[&orig_b];
        let mut cur_insts: Vec<IrInst> = Vec::with_capacity(obb.insts.len() + 8);
        let mut last_line: Option<u32> = block_in_line.get(&orig_b).copied();
        let mut fold_next_check_exc = false;

        // Determine if this block's terminator branches on a `CheckExc` to an unwind block.
        let term_exc_branch = match obb.terminator {
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => Some((cond, then_bb, else_bb)),
            _ => None,
        };

        for (i_idx, inst) in obb.insts.iter().enumerate() {
            let new_res = val_map[&inst.result];
            if let IrOp::SetLine(ln) = inst.op {
                last_line = Some(ln);
            }
            if fold_next_check_exc && matches!(inst.op, IrOp::CheckExc) {
                fold_next_check_exc = false;
                cur_insts.push(IrInst {
                    result: new_res,
                    ty: IrType::Bool,
                    op: IrOp::ConstBool(false),
                });
                continue;
            }
            fold_next_check_exc = false;

            // Check if next instruction is `CheckExc` guarding this op with an unwind target.
            let next_exc_unwind = obb.insts.get(i_idx + 1).and_then(|nxt| {
                if matches!(nxt.op, IrOp::CheckExc)
                    && let Some((cond, then_bb, _)) = term_exc_branch
                    && cond == nxt.result
                {
                    Some(then_bb)
                } else {
                    None
                }
            });

            match &inst.op {
                // Fold preheader-verified `__range_pos` to `ConstBool(true)`.
                IrOp::LoadLocal(loc) if folded_pos_loc == Some(*loc) => {
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Bool,
                        op: IrOp::ConstBool(true),
                    });
                    continue;
                }
                // Redirect loop-invariant guarded int local -> `BoxInt(LoadLocal(__pin_int))`!
                IrOp::LoadLocal(loc) if pin_int_map.contains_key(loc) => {
                    let pin_loc = pin_int_map[loc];
                    let raw = push_inst(
                        func,
                        &mut cur_insts,
                        IrType::Int64,
                        IrOp::LoadLocal(pin_loc),
                    );
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(raw),
                    });
                    fast_raw_i64.insert(new_res, (raw, 0));
                    continue;
                }
                // Redirect guarded live-in accumulator loads -> `Box*(LoadLocal(fast_loc))`!
                IrOp::LoadLocal(loc) if live_in_map.contains_key(loc) => {
                    let (fast_loc, ty) = live_in_map[loc];
                    let raw = push_inst(func, &mut cur_insts, ty, IrOp::LoadLocal(fast_loc));
                    let bop = if ty == IrType::Float64 {
                        IrOp::BoxFloat(raw)
                    } else {
                        IrOp::BoxInt(raw)
                    };
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: bop,
                    });
                    continue;
                }
                // Redirect guarded live-in accumulator stores -> `StoreLocal(fast_loc, Unbox*(v))`!
                IrOp::StoreLocal(loc, val) if live_in_map.contains_key(loc) => {
                    let (fast_loc, ty) = live_in_map[loc];
                    let mapped_val = map_v(*val, &val_map);
                    let raw = if ty == IrType::Float64 {
                        push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Float64,
                            IrOp::UnboxFloat(mapped_val),
                        )
                    } else {
                        push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::UnboxInt(mapped_val),
                        )
                    };
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::StoreLocal(fast_loc, raw),
                    });
                    continue;
                }
                // Redirect private loop-local loads/stores to private cloned local!
                IrOp::LoadLocal(loc) if priv_local_map.contains_key(loc) => {
                    let fl = priv_local_map[loc];
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: inst.ty,
                        op: IrOp::LoadLocal(fl),
                    });
                    if let Some(&rk) = fast_local_rank.get(loc) {
                        let raw =
                            push_inst(func, &mut cur_insts, IrType::Int64, IrOp::UnboxInt(new_res));
                        fast_raw_i64.insert(new_res, (raw, rk));
                    }
                    continue;
                }
                IrOp::StoreLocal(loc, val) if priv_local_map.contains_key(loc) => {
                    let fl = priv_local_map[loc];
                    let mapped_val = map_v(*val, &val_map);
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::StoreLocal(fl, mapped_val),
                    });
                    continue;
                }
                // Track rank-0 `i64` loads (`i`, `j`, `k`, `__range_i_*`) and small `ConstInt`s!
                IrOp::LoadLocal(loc)
                    if inst.ty == IrType::Int64 && safe_rank0_locals.contains(loc) =>
                {
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Int64,
                        op: IrOp::LoadLocal(*loc),
                    });
                    fast_raw_i64.insert(new_res, (new_res, 0));
                    continue;
                }
                IrOp::ConstInt(k) if (0..=SAFE_IDX_BOUND).contains(k) => {
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Int64,
                        op: IrOp::ConstInt(*k),
                    });
                    fast_raw_i64.insert(new_res, (new_res, 0));
                    continue;
                }
                IrOp::BoxInt(src) => {
                    let ms = map_v(*src, &val_map);
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(ms),
                    });
                    if let Some(&(raw, rk)) = fast_raw_i64.get(&ms) {
                        fast_raw_i64.insert(new_res, (raw, rk));
                    }
                    continue;
                }
                // Lower overflow-proven bounded integer arithmetic (`i * n`, `row_i + k`, `k * n + j`, `i * 7 + 3`)!
                IrOp::DynBinOp(BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul, a, b)
                | IrOp::CheckedIntAdd(a, b)
                | IrOp::CheckedIntSub(a, b)
                | IrOp::CheckedIntMul(a, b) => {
                    let kind = match inst.op {
                        IrOp::DynBinOp(k, _, _) => k,
                        IrOp::CheckedIntAdd(_, _) => BinOpKind::Add,
                        IrOp::CheckedIntSub(_, _) => BinOpKind::Sub,
                        _ => BinOpKind::Mul,
                    };
                    let ma = map_v(*a, &val_map);
                    let mb = map_v(*b, &val_map);
                    if let (Some(&(ra, rka)), Some(&(rb, rkb))) =
                        (fast_raw_i64.get(&ma), fast_raw_i64.get(&mb))
                    {
                        let out_rk = match kind {
                            BinOpKind::Mul if rka == 0 && rkb == 0 => Some(1u8),
                            BinOpKind::Add | BinOpKind::Sub if rka <= 1 && rkb == 0 => {
                                Some(rka.max(1) + 1)
                            }
                            BinOpKind::Add if rka == 0 && rkb <= 1 => Some(rkb.max(1) + 1),
                            _ => None,
                        };
                        if let Some(rk) = out_rk {
                            let iop = match kind {
                                BinOpKind::Add => IrOp::IntAdd(ra, rb),
                                BinOpKind::Sub => IrOp::IntSub(ra, rb),
                                _ => IrOp::IntMul(ra, rb),
                            };
                            let raw = push_inst(func, &mut cur_insts, IrType::Int64, iop);
                            cur_insts.push(IrInst {
                                result: new_res,
                                ty: IrType::Dyn,
                                op: IrOp::BoxInt(raw),
                            });
                            fast_raw_i64.insert(new_res, (raw, rk));
                            fold_next_check_exc = true;
                            continue;
                        }
                    }
                    // Phase 28: SCEV-proven overflow-free IV step (`i += 1` / `j -= 1` inside `while i < j:` / `while i < r:`)!
                    if let Some(&(_iv_loc, delta)) = scev_safe_steps.get(&(orig_b, i_idx)) {
                        let raw_a = if let Some(&(ri, _)) = fast_raw_i64.get(&ma) {
                            ri
                        } else {
                            emit_raw_i64_idx(
                                func,
                                &mut cur_insts,
                                ma,
                                *a,
                                &orig_def_op,
                                &orig_def_ty,
                                &val_map,
                            )
                        };
                        let dc = push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::ConstInt(delta.abs()),
                        );
                        let iop = if delta >= 0 {
                            IrOp::IntAdd(raw_a, dc)
                        } else {
                            IrOp::IntSub(raw_a, dc)
                        };
                        let raw = push_inst(func, &mut cur_insts, IrType::Int64, iop);
                        cur_insts.push(IrInst {
                            result: new_res,
                            ty: IrType::Dyn,
                            op: IrOp::BoxInt(raw),
                        });
                        fold_next_check_exc = true;
                        continue;
                    }
                }
                IrOp::DynInplaceBinOp(BinOpKind::Add | BinOpKind::Sub, a, _b)
                    if scev_safe_steps.contains_key(&(orig_b, i_idx)) =>
                {
                    let &(_iv_loc, delta) = &scev_safe_steps[&(orig_b, i_idx)];
                    let ma = map_v(*a, &val_map);
                    let raw_a = if let Some(&(ri, _)) = fast_raw_i64.get(&ma) {
                        ri
                    } else {
                        emit_raw_i64_idx(
                            func,
                            &mut cur_insts,
                            ma,
                            *a,
                            &orig_def_op,
                            &orig_def_ty,
                            &val_map,
                        )
                    };
                    let dc = push_inst(
                        func,
                        &mut cur_insts,
                        IrType::Int64,
                        IrOp::ConstInt(delta.abs()),
                    );
                    let iop = if delta >= 0 {
                        IrOp::IntAdd(raw_a, dc)
                    } else {
                        IrOp::IntSub(raw_a, dc)
                    };
                    let raw = push_inst(func, &mut cur_insts, IrType::Int64, iop);
                    cur_insts.push(IrInst {
                        result: new_res,
                        ty: IrType::Dyn,
                        op: IrOp::BoxInt(raw),
                    });
                    fold_next_check_exc = true;
                    continue;
                }
                IrOp::GetItem(arr, idx) => {
                    if let Some(ckey) = resolve_orig_container(*arr)
                        && let Some(&(ptr_loc, len_loc, kind)) = pin_locals.get(&ckey)
                    {
                        let mapped_arr = map_v(*arr, &val_map);
                        let mapped_idx = map_v(*idx, &val_map);
                        let raw_idx = if let Some(&(ri, _)) = fast_raw_i64.get(&mapped_idx) {
                            ri
                        } else {
                            emit_raw_i64_idx(
                                func,
                                &mut cur_insts,
                                mapped_idx,
                                *idx,
                                &orig_def_op,
                                &orig_def_ty,
                                &val_map,
                            )
                        };
                        let ptr_v = push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::LoadLocal(ptr_loc),
                        );

                        let proof = access_proofs
                            .get(&(orig_b, i_idx))
                            .copied()
                            .unwrap_or(AccessBoundProof::Unknown);
                        let is_bce =
                            bce_proved.contains(&ckey) || proof == AccessBoundProof::ProvenInBounds;

                        if is_bce {
                            emit_buf_load_boxed(
                                func,
                                &mut cur_insts,
                                new_res,
                                kind,
                                ptr_v,
                                raw_idx,
                            );
                            fold_next_check_exc = true;
                            continue;
                        }

                        // Tier-1 Pinned Inline-Checked Access:
                        // - Tier-1b (`ProvenNonNeg`): single `raw_idx < len_v` check -> `BufLoad*`
                        // - Tier-1a (`Unknown`): inline negative wrap (`if idx < 0 { idx + len }`)
                        //   + `0 <= eff_idx < len_v` -> `BufLoad*` (cold `slow_op_bb` ONLY on OOB!)
                        let len_v = push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::LoadLocal(len_loc),
                        );

                        let fast_op_bb = func.new_block();
                        let slow_op_bb = func.new_block();
                        let cont_bb = func.new_block();
                        let slot_ty = kind_ir_type(kind);
                        let res_slot = func.new_local(
                            format!("__buf_res_{}", func.locals.len()),
                            slot_ty,
                            None,
                            false,
                            false,
                        );

                        let eff_idx_for_fast = if proof == AccessBoundProof::ProvenNonNeg {
                            let lt_len = push_inst(
                                func,
                                &mut cur_insts,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, raw_idx, len_v),
                            );
                            func.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
                            func.blocks[cur_fast_bb.index()].terminator =
                                Terminator::branch(lt_len, fast_op_bb, slow_op_bb);
                            raw_idx
                        } else {
                            let eff_slot = func.new_local(
                                format!("__eff_idx_{}", func.locals.len()),
                                IrType::Int64,
                                None,
                                false,
                                false,
                            );
                            let zero_v =
                                push_inst(func, &mut cur_insts, IrType::Int64, IrOp::ConstInt(0));
                            let is_neg = push_inst(
                                func,
                                &mut cur_insts,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, raw_idx, zero_v),
                            );
                            let pos_bb = func.new_block();
                            let neg_bb = func.new_block();
                            let chk_hi_bb = func.new_block();
                            func.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
                            func.blocks[cur_fast_bb.index()].terminator =
                                Terminator::branch(is_neg, neg_bb, pos_bb);

                            func.emit(pos_bb, IrType::Dyn, IrOp::StoreLocal(eff_slot, raw_idx));
                            func.terminate(pos_bb, Terminator::jump(chk_hi_bb));

                            let wrapped =
                                func.emit(neg_bb, IrType::Int64, IrOp::IntAdd(raw_idx, len_v));
                            func.emit(neg_bb, IrType::Dyn, IrOp::StoreLocal(eff_slot, wrapped));
                            let w_ge0 = func.emit(
                                neg_bb,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::GtE, wrapped, zero_v),
                            );
                            func.terminate(
                                neg_bb,
                                Terminator::branch(w_ge0, chk_hi_bb, slow_op_bb),
                            );

                            let eff_v =
                                func.emit(chk_hi_bb, IrType::Int64, IrOp::LoadLocal(eff_slot));
                            let lt_len = func.emit(
                                chk_hi_bb,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, eff_v, len_v),
                            );
                            func.terminate(
                                chk_hi_bb,
                                Terminator::branch(lt_len, fast_op_bb, slow_op_bb),
                            );
                            eff_v
                        };

                        // fast_op_bb: direct raw BufLoad* -> store unboxed scalar to typed `res_slot`!
                        let mut f_insts = Vec::with_capacity(2);
                        let raw_fv =
                            emit_buf_load_raw(func, &mut f_insts, kind, ptr_v, eff_idx_for_fast);
                        push_inst(
                            func,
                            &mut f_insts,
                            IrType::Dyn,
                            IrOp::StoreLocal(res_slot, raw_fv),
                        );
                        func.blocks[fast_op_bb.index()].insts = f_insts;
                        func.terminate(fast_op_bb, Terminator::jump(cont_bb));

                        // slow_op_bb: sunk SetLine + sunk BoxInt(raw_idx) + GetItem + CheckExc -> unwind + Unbox*!
                        if let Some(ln) = last_line {
                            func.emit(slow_op_bb, IrType::Dyn, IrOp::SetLine(ln));
                        }
                        let slow_idx = func.emit(slow_op_bb, IrType::Dyn, IrOp::BoxInt(raw_idx));
                        let sv =
                            func.emit(slow_op_bb, IrType::Dyn, IrOp::GetItem(mapped_arr, slow_idx));
                        let slow_store_bb = if let Some(ub) = next_exc_unwind {
                            let chk = func.emit(slow_op_bb, IrType::Bool, IrOp::CheckExc);
                            let unbox_bb = func.new_block();
                            let unwind_target = get_exit_target(func, ub);
                            func.terminate(
                                slow_op_bb,
                                Terminator::Branch {
                                    cond: chk,
                                    then_bb: unwind_target,
                                    else_bb: unbox_bb,
                                    then_args: Vec::new(),
                                    else_args: Vec::new(),
                                },
                            );
                            fold_next_check_exc = true;
                            unbox_bb
                        } else {
                            slow_op_bb
                        };
                        let raw_sv = emit_unbox_kind(func, slow_store_bb, kind, sv);
                        func.emit(
                            slow_store_bb,
                            IrType::Dyn,
                            IrOp::StoreLocal(res_slot, raw_sv),
                        );
                        func.terminate(slow_store_bb, Terminator::jump(cont_bb));

                        // cont_bb: load typed scalar -> box -> `new_res` (enables full post-`unbox`!).
                        cur_fast_bb = cont_bb;
                        let loaded_raw =
                            push_inst(func, &mut cur_insts, slot_ty, IrOp::LoadLocal(res_slot));
                        let box_op = match slot_ty {
                            IrType::Bool => IrOp::BoxBool(loaded_raw),
                            IrType::Float64 => IrOp::BoxFloat(loaded_raw),
                            _ => IrOp::BoxInt(loaded_raw),
                        };
                        cur_insts.push(IrInst {
                            result: new_res,
                            ty: IrType::Dyn,
                            op: box_op,
                        });
                        continue;
                    }
                }
                IrOp::SetItem(arr, idx, val) => {
                    if let Some(ckey) = resolve_orig_container(*arr)
                        && let Some(&(ptr_loc, len_loc, kind)) = pin_locals.get(&ckey)
                    {
                        let mapped_arr = map_v(*arr, &val_map);
                        let mapped_idx = map_v(*idx, &val_map);
                        let mapped_val = map_v(*val, &val_map);
                        let raw_idx = if let Some(&(ri, _)) = fast_raw_i64.get(&mapped_idx) {
                            ri
                        } else {
                            emit_raw_i64_idx(
                                func,
                                &mut cur_insts,
                                mapped_idx,
                                *idx,
                                &orig_def_op,
                                &orig_def_ty,
                                &val_map,
                            )
                        };
                        // Determine if storing into `BUF_KIND_I64` requires an inline `IsInt` guard
                        // so a >48-bit BigInt / widened value safely triggers slow `SetItem` + OSR!
                        let val_is_guaranteed_i64 = kind != BUF_KIND_I64
                            || orig_def_ty.get(val) == Some(&IrType::Int64)
                            || matches!(
                                orig_def_op.get(val),
                                Some(IrOp::BoxInt(_) | IrOp::ConstInt(_))
                            )
                            || matches!(
                                orig_def_op.get(val),
                                Some(IrOp::GetItem(src_arr, _))
                                    if resolve_orig_container(*src_arr)
                                        .and_then(|sk| pin_locals.get(&sk))
                                        .is_some_and(|&(_, _, skind)| skind == BUF_KIND_I64)
                            );
                        let ptr_v = push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::LoadLocal(ptr_loc),
                        );

                        let proof = access_proofs
                            .get(&(orig_b, i_idx))
                            .copied()
                            .unwrap_or(AccessBoundProof::Unknown);
                        let is_bce =
                            bce_proved.contains(&ckey) || proof == AccessBoundProof::ProvenInBounds;

                        if is_bce && val_is_guaranteed_i64 {
                            let raw_val = emit_raw_store_val(
                                func,
                                &mut cur_insts,
                                kind,
                                mapped_val,
                                *val,
                                &orig_def_op,
                                &orig_def_ty,
                                &val_map,
                            );
                            emit_buf_store(
                                func,
                                &mut cur_insts,
                                new_res,
                                kind,
                                ptr_v,
                                raw_idx,
                                raw_val,
                            );
                            fold_next_check_exc = true;
                            continue;
                        }

                        // Tier-1 Pinned Inline-Checked Store (+ inline `IsInt` guard when storing
                        // potentially-overflowing `Dyn` ints into `ListStorage::Int64`!).
                        let len_v = push_inst(
                            func,
                            &mut cur_insts,
                            IrType::Int64,
                            IrOp::LoadLocal(len_loc),
                        );
                        let fast_op_bb = func.new_block();
                        let slow_op_bb = func.new_block();
                        let cont_bb = func.new_block();

                        // If `!val_is_guaranteed_i64`, check `IsInt(mapped_val)` first; on failure
                        // go to `slow_op_bb` so `SetItem` can widen storage and OSR-exit cleanly.
                        if !val_is_guaranteed_i64 {
                            let ok_val = push_inst(
                                func,
                                &mut cur_insts,
                                IrType::Bool,
                                IrOp::IsInt(mapped_val),
                            );
                            let idx_chk_bb = func.new_block();
                            func.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
                            func.blocks[cur_fast_bb.index()].terminator =
                                Terminator::branch(ok_val, idx_chk_bb, slow_op_bb);
                            cur_fast_bb = idx_chk_bb;
                        }

                        let eff_idx_for_fast = if is_bce {
                            func.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
                            func.blocks[cur_fast_bb.index()].terminator =
                                Terminator::jump(fast_op_bb);
                            raw_idx
                        } else if proof == AccessBoundProof::ProvenNonNeg {
                            let lt_len = push_inst(
                                func,
                                &mut cur_insts,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, raw_idx, len_v),
                            );
                            func.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
                            func.blocks[cur_fast_bb.index()].terminator =
                                Terminator::branch(lt_len, fast_op_bb, slow_op_bb);
                            raw_idx
                        } else {
                            let eff_slot = func.new_local(
                                format!("__eff_idx_{}", func.locals.len()),
                                IrType::Int64,
                                None,
                                false,
                                false,
                            );
                            let zero_v =
                                push_inst(func, &mut cur_insts, IrType::Int64, IrOp::ConstInt(0));
                            let is_neg = push_inst(
                                func,
                                &mut cur_insts,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, raw_idx, zero_v),
                            );
                            let pos_bb = func.new_block();
                            let neg_bb = func.new_block();
                            let chk_hi_bb = func.new_block();
                            func.blocks[cur_fast_bb.index()].insts = std::mem::take(&mut cur_insts);
                            func.blocks[cur_fast_bb.index()].terminator =
                                Terminator::branch(is_neg, neg_bb, pos_bb);

                            func.emit(pos_bb, IrType::Dyn, IrOp::StoreLocal(eff_slot, raw_idx));
                            func.terminate(pos_bb, Terminator::jump(chk_hi_bb));

                            let wrapped =
                                func.emit(neg_bb, IrType::Int64, IrOp::IntAdd(raw_idx, len_v));
                            func.emit(neg_bb, IrType::Dyn, IrOp::StoreLocal(eff_slot, wrapped));
                            let w_ge0 = func.emit(
                                neg_bb,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::GtE, wrapped, zero_v),
                            );
                            func.terminate(
                                neg_bb,
                                Terminator::branch(w_ge0, chk_hi_bb, slow_op_bb),
                            );

                            let eff_v =
                                func.emit(chk_hi_bb, IrType::Int64, IrOp::LoadLocal(eff_slot));
                            let lt_len = func.emit(
                                chk_hi_bb,
                                IrType::Bool,
                                IrOp::IntCmp(CmpKind::Lt, eff_v, len_v),
                            );
                            func.terminate(
                                chk_hi_bb,
                                Terminator::branch(lt_len, fast_op_bb, slow_op_bb),
                            );
                            eff_v
                        };

                        let mut f_insts = Vec::with_capacity(3);
                        let raw_val = emit_raw_store_val(
                            func,
                            &mut f_insts,
                            kind,
                            mapped_val,
                            *val,
                            &orig_def_op,
                            &orig_def_ty,
                            &val_map,
                        );
                        let dummy = ValueId(func.next_value);
                        func.next_value = func.next_value.saturating_add(1);
                        emit_buf_store(
                            func,
                            &mut f_insts,
                            dummy,
                            kind,
                            ptr_v,
                            eff_idx_for_fast,
                            raw_val,
                        );
                        func.blocks[fast_op_bb.index()].insts = f_insts;
                        func.terminate(fast_op_bb, Terminator::jump(cont_bb));

                        if let Some(ln) = last_line {
                            func.emit(slow_op_bb, IrType::Dyn, IrOp::SetLine(ln));
                        }
                        let slow_idx = func.emit(slow_op_bb, IrType::Dyn, IrOp::BoxInt(raw_idx));
                        func.emit(
                            slow_op_bb,
                            IrType::Dyn,
                            IrOp::SetItem(mapped_arr, slow_idx, mapped_val),
                        );

                        // After cold slow `SetItem`: OSR-exit directly to `next_orig_bb` instead of
                        // re-pinning and merging back into `cont_bb`, keeping `ptr_loc`/`len_loc`
                        // 100% loop-invariant across all inner loops.
                        let slow_after_exc_bb = if let Some((_, _, next_orig_bb)) = term_exc_branch
                        {
                            let osr_bb = func.new_block();
                            for &(orig_loc, ty) in &guarded_live_in {
                                let (fast_loc, _) = live_in_map[&orig_loc];
                                let rv = func.emit(osr_bb, ty, IrOp::LoadLocal(fast_loc));
                                let boxed = if ty == IrType::Float64 {
                                    func.emit(osr_bb, IrType::Dyn, IrOp::BoxFloat(rv))
                                } else {
                                    func.emit(osr_bb, IrType::Dyn, IrOp::BoxInt(rv))
                                };
                                func.emit(osr_bb, IrType::Dyn, IrOp::StoreLocal(orig_loc, boxed));
                            }
                            for (&orig_loc, &priv_loc) in &priv_local_map {
                                let dv = func.emit(osr_bb, IrType::Dyn, IrOp::LoadLocal(priv_loc));
                                func.emit(osr_bb, IrType::Dyn, IrOp::StoreLocal(orig_loc, dv));
                            }
                            func.terminate(osr_bb, Terminator::jump(next_orig_bb));
                            osr_bb
                        } else {
                            cont_bb
                        };

                        if let Some(ub) = next_exc_unwind {
                            let chk = func.emit(slow_op_bb, IrType::Bool, IrOp::CheckExc);
                            let unwind_target = get_exit_target(func, ub);
                            func.terminate(
                                slow_op_bb,
                                Terminator::Branch {
                                    cond: chk,
                                    then_bb: unwind_target,
                                    else_bb: slow_after_exc_bb,
                                    then_args: Vec::new(),
                                    else_args: Vec::new(),
                                },
                            );
                            fold_next_check_exc = true;
                        } else {
                            func.terminate(slow_op_bb, Terminator::jump(slow_after_exc_bb));
                        }

                        cur_fast_bb = cont_bb;
                        cur_insts.push(IrInst {
                            result: new_res,
                            ty: IrType::Dyn,
                            op: IrOp::ConstNone,
                        });
                        continue;
                    }
                }
                IrOp::CallDirect {
                    func: target_id,
                    args,
                } => {
                    if let Some(callee) = all_fns.get(target_id.index()) {
                        let mapped_args: Vec<ValueId> =
                            args.iter().map(|&a| map_v(a, &val_map)).collect();
                        // Compute proven `[0, SAFE_IDX_BOUND]` intervals for args from `zero_to_dim_all`.
                        let arg_ranges: Vec<Option<(i128, i128)>> = args
                            .iter()
                            .map(|&orig_a| {
                                if pure_dim_bounded {
                                    let mut cur = orig_a;
                                    for _ in 0..3 {
                                        match orig_def_op.get(&cur) {
                                            Some(
                                                IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s),
                                            ) => {
                                                cur = *s;
                                            }
                                            Some(IrOp::LoadLocal(l))
                                                if zero_to_dim_all.contains(l) =>
                                            {
                                                return Some((0, SAFE_IDX_BOUND as i128));
                                            }
                                            Some(IrOp::ConstInt(k)) => {
                                                return Some((*k as i128, *k as i128));
                                            }
                                            _ => break,
                                        }
                                    }
                                }
                                None
                            })
                            .collect();

                        if can_inline_pure_callee_in_fast_loop(callee, &arg_ranges) {
                            let cont_bb = inline_pure_callee_in_fast_loop(
                                func,
                                cur_fast_bb,
                                std::mem::take(&mut cur_insts),
                                callee,
                                &mapped_args,
                                new_res,
                            );
                            cur_fast_bb = cont_bb;
                            cur_insts = std::mem::take(&mut func.blocks[cur_fast_bb.index()].insts);
                            continue;
                        }

                        // Not statically inlineable: redirect to an epoch-free `$noguard` clone
                        // since the loop preheader already verified `CheckGlobalEpoch == 0`.
                        let call_target = if callee.global_name.is_some() {
                            *noguard_clones.entry(*target_id).or_insert_with(|| {
                                let nid = FuncId(*next_fn_id);
                                *next_fn_id = next_fn_id.saturating_add(1);
                                let mut cloned = callee.clone();
                                cloned.id = nid;
                                cloned.name = format!("{}$noguard", callee.name);
                                cloned.global_name = None;
                                new_fns.push(cloned);
                                nid
                            })
                        } else {
                            *target_id
                        };
                        cur_insts.push(IrInst {
                            result: new_res,
                            ty: inst.ty,
                            op: IrOp::CallDirect {
                                func: call_target,
                                args: mapped_args,
                            },
                        });
                        continue;
                    }
                }
                _ => {}
            }

            // Default: clone instruction with mapped ValueIds.
            let mut op = inst.op.clone();
            visit_op_uses_mut_pub(&mut op, |v| {
                if let Some(&mv) = val_map.get(v) {
                    *v = mv;
                }
            });
            cur_insts.push(IrInst {
                result: new_res,
                ty: inst.ty,
                op,
            });
        }

        func.blocks[cur_fast_bb.index()].insts = cur_insts;
        let mapped_term = match obb.terminator {
            Terminator::Jump(t, _) => Terminator::jump(get_exit_target(func, t)),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => {
                let tb = get_exit_target(func, then_bb);
                let eb = get_exit_target(func, else_bb);
                Terminator::Branch {
                    cond: map_v(cond, &val_map),
                    then_bb: tb,
                    else_bb: eb,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                }
            }
            Terminator::Return(rv) => {
                // Before returning directly from inside a fast loop, flush any live-in accumulators?
                // (No need since return exits the whole function.)
                Terminator::Return(map_v(rv, &val_map))
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };
        func.blocks[cur_fast_bb.index()].terminator = mapped_term;
    }

    // Connect final guard block -> fast loop header!
    let fast_header = bb_map[&lp.header];
    func.terminate(cur_guard, Terminator::jump(fast_header));

    // Redirect all external predecessors of `lp.header` -> `guard_entry`!
    for &pred in &lp.outside_preds {
        match &mut func.blocks[pred.index()].terminator {
            Terminator::Jump(t, _) => {
                if *t == lp.header {
                    *t = guard_entry;
                }
            }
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
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    // Ensure no SSA value defined inside `lp.body` leaks directly out to an exit block.
    let mut leaked = false;
    let fast_set: FxHashSet<BlockId> = bb_map
        .values()
        .copied()
        .chain(exit_trampolines.values().copied())
        .collect();
    for bb in &func.blocks {
        if lp.body.contains(&bb.id) || fast_set.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            visit_op_uses_pub(&inst.op, |u| {
                if loop_defs.contains(&u) {
                    leaked = true;
                }
            });
        }
        match bb.terminator {
            Terminator::Branch { cond, .. } if loop_defs.contains(&cond) => leaked = true,
            Terminator::Return(rv) if loop_defs.contains(&rv) => leaked = true,
            _ => {}
        }
    }
    if leaked {
        for &pred in &lp.outside_preds {
            match &mut func.blocks[pred.index()].terminator {
                Terminator::Jump(t, _) => {
                    if *t == guard_entry {
                        *t = lp.header;
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if *then_bb == guard_entry {
                        *then_bb = lp.header;
                    }
                    if *else_bb == guard_entry {
                        *else_bb = lp.header;
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
        return None;
    }

    Some(lp.header)
}

fn kind_ir_type(kind: u8) -> IrType {
    match kind {
        BUF_KIND_BOOL => IrType::Bool,
        BUF_KIND_F64 => IrType::Float64,
        _ => IrType::Int64,
    }
}

fn push_inst(func: &mut IrFunction, buf: &mut Vec<IrInst>, ty: IrType, op: IrOp) -> ValueId {
    let v = ValueId(func.next_value);
    func.next_value = func.next_value.saturating_add(1);
    buf.push(IrInst { result: v, ty, op });
    v
}

fn emit_raw_i64_idx(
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
fn emit_raw_store_val(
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

fn emit_buf_load_raw(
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

fn emit_unbox_kind(func: &mut IrFunction, bb: BlockId, kind: u8, dyn_val: ValueId) -> ValueId {
    match kind {
        BUF_KIND_BOOL => func.emit(bb, IrType::Bool, IrOp::UnboxBool(dyn_val)),
        BUF_KIND_F64 | BUF_KIND_F32 => func.emit(bb, IrType::Float64, IrOp::UnboxFloat(dyn_val)),
        _ => func.emit(bb, IrType::Int64, IrOp::UnboxInt(dyn_val)),
    }
}

fn emit_buf_load_boxed(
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

fn emit_buf_store(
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

fn load_local_of(mut v: ValueId, def_map: &FxHashMap<ValueId, &IrInst>) -> Option<LocalId> {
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

fn const_i64_of(mut v: ValueId, def_map: &FxHashMap<ValueId, &IrInst>) -> Option<i64> {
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

fn is_range_or_int_val(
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

fn is_int_like_expr<F>(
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

fn infer_direct_scalar_kind(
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

fn infer_local_container_kind(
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
fn compute_loop_live_in(func: &IrFunction, lp: &NaturalLoop) -> FxHashSet<LocalId> {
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
fn find_bounded_index_locals(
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

fn is_bounded_idx_rhs(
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

fn is_rank0_rhs(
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
fn detect_range_loop_bounds(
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

fn is_direct_target_idx(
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
fn can_inline_pure_callee_in_fast_loop(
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
fn inline_pure_callee_in_fast_loop(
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

/// Phase 39: Loop-invariant `CallNative` buffer hoisting (`LICM`).
///
/// When a natural loop calls unboxed native buffer kernels (`IrOp::CallNative` with `Buf*`
/// parameters + `IrOp::SeqLen` length forwarding) on loop-invariant containers and performs no
/// Python mutations/calls that could resize or invalidate buffers, hoists `IrOp::PinBuffer` ONCE
/// into a guarded preheader and rewrites the cloned fast loop to pass raw `NativeTy::Ptr` +
/// hoisted `len_local` registers directly (zero runtime calls / zero arena locks per iteration).
/// Falls back cleanly to the 100% untouched original loop if any container fails `PinBuffer`.
fn try_hoist_native_buf_loop(func: &mut IrFunction, lp: &NaturalLoop) -> Option<BlockId> {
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
