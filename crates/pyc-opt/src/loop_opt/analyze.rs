//! Phases 1-5 of loop specialization: safety scan, invariant integer discovery, container
//! collection, unified fixed-point scalar-kind inference, and live-in accumulator analysis.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BinOpKind, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, ValueId};

use super::helpers::{
    compute_loop_live_in, find_bounded_index_locals, infer_direct_scalar_kind,
    infer_local_container_kind, is_int_like_expr, is_range_or_int_val, load_local_of,
};
use super::{BUF_KIND_BOOL, BUF_KIND_F64, BUF_KIND_I64, ContainerKey, NaturalLoop};

pub(super) struct LoopAnalysis {
    pub(super) modified_locals: FxHashSet<LocalId>,
    pub(super) read_locals: FxHashSet<LocalId>,
    pub(super) loop_defs: FxHashSet<ValueId>,
    pub(super) has_pure_direct_call: bool,
    pub(super) has_guarded_pure_call: bool,
    pub(super) local_kind_hints: FxHashMap<LocalId, u8>,
    pub(super) final_containers: Vec<(ContainerKey, bool, u8)>,
    pub(super) private_dyn_locals: Vec<(LocalId, bool)>,
    pub(super) guarded_live_in: Vec<(LocalId, IrType)>,
    pub(super) priv_live_in_dyn: Vec<LocalId>,
    pub(super) bounded_i64_locals: FxHashSet<LocalId>,
    pub(super) inv_int_list: Vec<LocalId>,
    pub(super) inv_int_set: FxHashSet<LocalId>,
}

pub(super) fn analyze_loop_spec(
    func: &IrFunction,
    lp: &NaturalLoop,
    all_fns: &[IrFunction],
) -> Option<LoopAnalysis> {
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

    Some(LoopAnalysis {
        modified_locals,
        read_locals,
        loop_defs,
        has_pure_direct_call,
        has_guarded_pure_call,
        local_kind_hints,
        final_containers,
        private_dyn_locals,
        guarded_live_in,
        priv_live_in_dyn,
        bounded_i64_locals,
        inv_int_list,
        inv_int_set,
    })
}
