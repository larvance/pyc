//! Phases 6-6c of loop specialization: 1D `range` BCE, 2D square-matrix affine BCE,
//! Phase 28 generalized SCEV per-access bounds proof, and fast local slot allocation.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, ValueId};

use crate::scev::{AccessBoundProof, FunctionScev};

use super::analyze::LoopAnalysis;
use super::helpers::{const_i64_of, detect_range_loop_bounds, is_direct_target_idx, load_local_of};
use super::{BUF_KIND_I64, ContainerKey, NaturalLoop, RangeLoopInfo};

pub(super) struct LoopBounds {
    pub(super) range_info: Option<RangeLoopInfo>,
    pub(super) bce_proved: FxHashSet<ContainerKey>,
    pub(super) bce_2d_proved: FxHashSet<ContainerKey>,
    pub(super) bce_2d_dim: Option<LocalId>,
    pub(super) zero_to_dim_all: FxHashSet<LocalId>,
    pub(super) pure_call_dim_loc: Option<LocalId>,
    pub(super) scev_dim_checks: Vec<(ContainerKey, LocalId)>,
    pub(super) access_proofs: FxHashMap<(BlockId, usize), AccessBoundProof>,
    pub(super) scev_safe_steps: FxHashMap<(BlockId, usize), (LocalId, i64)>,
    pub(super) body_sorted: Vec<BlockId>,
    pub(super) pin_locals: FxHashMap<ContainerKey, (LocalId, LocalId, u8)>,
    pub(super) pin_int_map: FxHashMap<LocalId, LocalId>,
    pub(super) priv_local_map: FxHashMap<LocalId, LocalId>,
    pub(super) live_in_map: FxHashMap<LocalId, (LocalId, IrType)>,
}

pub(super) fn analyze_loop_bounds(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    analysis: &LoopAnalysis,
) -> Option<LoopBounds> {
    let modified_locals = &analysis.modified_locals;
    let read_locals = &analysis.read_locals;
    let has_pure_direct_call = analysis.has_pure_direct_call;
    let local_kind_hints = &analysis.local_kind_hints;
    let final_containers = &analysis.final_containers;
    let private_dyn_locals = &analysis.private_dyn_locals;
    let guarded_live_in = &analysis.guarded_live_in;
    let priv_live_in_dyn = &analysis.priv_live_in_dyn;
    let inv_int_list = &analysis.inv_int_list;
    let inv_int_set = &analysis.inv_int_set;
    let loop_defs = &analysis.loop_defs;

    let mut def_map: FxHashMap<ValueId, IrInst> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            def_map.insert(inst.result, inst.clone());
        }
    }
    let def_ref_map: FxHashMap<ValueId, &IrInst> = def_map.iter().map(|(&k, v)| (k, v)).collect();
    let resolve_container = |mut v: ValueId| -> Option<ContainerKey> {
        for _ in 0..4 {
            let inst = def_ref_map.get(&v)?;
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
    // 6. Detect 1D `range` loop bounds (including user target var `i`/`j` and 3-arg variable-step `range`!).
    let range_info = detect_range_loop_bounds(func, lp, inv_int_set);

    let mut bce_proved: FxHashSet<ContainerKey> = FxHashSet::default();
    if let Some(ref rinfo) = range_info {
        for &(ckey, _, _) in final_containers {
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
                        && !is_direct_target_idx(idx, &rinfo.target_locals, &def_ref_map)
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
                match def_ref_map.get(&v).map(|i| &i.op) {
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
                        && (load_local_of(val, &def_ref_map) == Some(dim_loc)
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
                        && let Some(d) = def_ref_map.get(&val)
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
                    match def_ref_map.get(&v).map(|i| &i.op) {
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
                        if let Some(src_l) = load_local_of(val, &def_ref_map)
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
            for &(ckey, _, _) in final_containers {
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
                            && !is_direct_target_idx(idx, &zero_to_dim, &def_ref_map)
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
                let Some(inst) = def_ref_map.get(&v) else {
                    return false;
                };
                match inst.op {
                    IrOp::DynBinOp(BinOpKind::Mul, a, b)
                    | IrOp::IntMul(a, b)
                    | IrOp::CheckedIntMul(a, b) => {
                        let la = load_local_of(a, &def_ref_map);
                        let lb = load_local_of(b, &def_ref_map);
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
                    let Some(inst) = def_ref_map.get(&v) else {
                        return false;
                    };
                    match inst.op {
                        IrOp::Copy(s) | IrOp::BoxInt(s) => v = s,
                        IrOp::DynBinOp(BinOpKind::Add, a, b)
                        | IrOp::IntAdd(a, b)
                        | IrOp::CheckedIntAdd(a, b) => {
                            let is_row = |x: ValueId| {
                                is_mul_by_dim(x)
                                    || load_local_of(x, &def_ref_map)
                                        .is_some_and(|l| row_locals.contains(&l))
                            };
                            let is_col = |x: ValueId| {
                                load_local_of(x, &def_ref_map)
                                    .is_some_and(|l| zero_to_dim.contains(&l))
                            };
                            return (is_row(a) && is_col(b)) || (is_row(b) && is_col(a));
                        }
                        _ => return false,
                    }
                }
                false
            };

            for &(ckey, _, _) in final_containers {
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
                    && let Some(src_l) = load_local_of(val, &def_ref_map)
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
                                && load_local_of(idx, &def_ref_map) == Some(g.lhs_local)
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
                let proof = scev.prove_access_bound(
                    bid,
                    idx,
                    &def_ref_map,
                    len_ge,
                    &scev_nonneg_locals,
                    false,
                );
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
                    if let (Some(l), Some(c)) = (
                        load_local_of(a, &def_ref_map),
                        const_i64_of(b, &def_ref_map),
                    ) {
                        Some((l, c))
                    } else {
                        None
                    }
                }
                IrOp::DynBinOp(BinOpKind::Sub, a, b)
                | IrOp::DynInplaceBinOp(BinOpKind::Sub, a, b) => {
                    if let (Some(l), Some(c)) = (
                        load_local_of(a, &def_ref_map),
                        const_i64_of(b, &def_ref_map),
                    ) {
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
    for &(ckey, _writable, kind) in final_containers {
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
    for &orig_loc in inv_int_list {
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
    for &(orig_loc, is_safe_i64) in private_dyn_locals {
        let tag = func.locals.len();
        let name = if is_safe_i64 {
            format!("__fast_i64_{tag}")
        } else {
            format!("__fast_loc_{tag}")
        };
        let fl = func.new_local(name, IrType::Dyn, None, false, false);
        priv_local_map.insert(orig_loc, fl);
    }
    for &orig_loc in priv_live_in_dyn {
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
    for &(orig_loc, ty) in guarded_live_in {
        let tag = func.locals.len();
        let prefix = if ty == IrType::Int64 {
            "__fast_i64_acc_"
        } else {
            "__fast_f64_acc_"
        };
        let fl = func.new_local(format!("{prefix}{tag}"), ty, None, false, false);
        live_in_map.insert(orig_loc, (fl, ty));
    }

    Some(LoopBounds {
        range_info,
        bce_proved,
        bce_2d_proved,
        bce_2d_dim,
        zero_to_dim_all,
        pure_call_dim_loc,
        scev_dim_checks,
        access_proofs,
        scev_safe_steps,
        body_sorted,
        pin_locals,
        pin_int_map,
        priv_local_map,
        live_in_map,
    })
}
