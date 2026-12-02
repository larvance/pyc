//! Intrinsic call-site discovery and straight-line epoch-safe guard analysis.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, IrFunction, IrOp, IrType, MathBinaryOp, MathUnaryOp, Terminator, ValueId};

use super::CleanGlobals;
use super::rewrite::rewrite_single_intrinsic;

#[derive(Clone, Debug)]
pub(super) enum IntrinsicKind {
    MathUnary(MathUnaryOp),
    MathBinary(MathBinaryOp),
    MathFma,
    Abs,
    Min,
    Max,
    Len,
    Ord,
    Chr,
    Print,
    IsInstance { type_name: String, tag: u8 },
}

#[derive(Clone, Debug)]
pub(super) struct IntrinsicSite {
    pub(super) bb_idx: usize,
    pub(super) inst_idx: usize,
    pub(super) kind: IntrinsicKind,
    pub(super) args: Vec<ValueId>,
    /// Values whose definitions may be cleared if single-use (`LoadGlobal`, `GetAttr`).
    pub(super) callee_val: ValueId,
    pub(super) mod_val: Option<ValueId>,
    pub(super) type_global_val: Option<ValueId>,
    /// Original global/attr names needed to reconstruct the cold dynamic fallback.
    pub(super) fallback_global: String,
    pub(super) fallback_attr: Option<String>,
    pub(super) exc_bb: BlockId,
    pub(super) cont_bb: BlockId,
    pub(super) line: Option<u32>,
}

fn builtin_type_tag(name: &str) -> Option<u8> {
    Some(match name {
        "int" => 0,
        "float" => 1,
        "bool" => 2,
        "str" => 3,
        "list" => 4,
        "dict" => 5,
        "tuple" => 6,
        "bytes" => 7,
        _ => return None,
    })
}

fn match_math_attr(attr: &str, argc: usize) -> Option<IntrinsicKind> {
    match (attr, argc) {
        ("sin", 1) => Some(IntrinsicKind::MathUnary(MathUnaryOp::Sin)),
        ("cos", 1) => Some(IntrinsicKind::MathUnary(MathUnaryOp::Cos)),
        ("tan", 1) => Some(IntrinsicKind::MathUnary(MathUnaryOp::Tan)),
        ("exp", 1) => Some(IntrinsicKind::MathUnary(MathUnaryOp::Exp)),
        ("log", 1) => Some(IntrinsicKind::MathUnary(MathUnaryOp::Log)),
        ("floor", 1) => Some(IntrinsicKind::MathUnary(MathUnaryOp::Floor)),
        ("ceil", 1) => Some(IntrinsicKind::MathUnary(MathUnaryOp::Ceil)),
        ("fabs", 1) => Some(IntrinsicKind::MathUnary(MathUnaryOp::Fabs)),
        ("hypot", 2) => Some(IntrinsicKind::MathBinary(MathBinaryOp::Hypot)),
        ("pow", 2) => Some(IntrinsicKind::MathBinary(MathBinaryOp::Pow)),
        ("fma", 3) => Some(IntrinsicKind::MathFma),
        _ => None,
    }
}

fn find_intrinsic_sites(func: &IrFunction, clean: &CleanGlobals) -> Vec<IntrinsicSite> {
    let mut defs: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, &inst.op);
        }
    }

    let mut sites = Vec::new();
    let mut cur_line: Option<u32> = None;
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrOp::SetLine(ln) = inst.op {
                cur_line = Some(ln);
                continue;
            }
            let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } = &inst.op
            else {
                continue;
            };
            if !kw_names.is_empty() {
                continue;
            }
            // Expect trailing `CheckExc` + `Branch(exc, exc_bb, cont_bb)` with empty edge args.
            let Some(next_inst) = bb.insts.get(ii + 1) else {
                continue;
            };
            if !matches!(next_inst.op, IrOp::CheckExc) || ii + 2 != bb.insts.len() {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } = &bb.terminator
            else {
                continue;
            };
            if *cond != next_inst.result || !then_args.is_empty() || !else_args.is_empty() {
                continue;
            }

            // Pattern 1: `math.<attr>(args...)`
            if clean.has_clean_math
                && let Some(IrOp::GetAttr(mod_val, attr)) = defs.get(callee).copied()
                && let Some(IrOp::LoadGlobal(gname)) = defs.get(mod_val).copied()
                && gname == "math"
                && let Some(kind) = match_math_attr(attr, args.len())
            {
                sites.push(IntrinsicSite {
                    bb_idx: bi,
                    inst_idx: ii,
                    kind,
                    args: args.clone(),
                    callee_val: *callee,
                    mod_val: Some(*mod_val),
                    type_global_val: None,
                    fallback_global: "math".to_owned(),
                    fallback_attr: Some(attr.clone()),
                    exc_bb: *then_bb,
                    cont_bb: *else_bb,
                    line: cur_line,
                });
                continue;
            }

            // Pattern 2: `from math import <attr>` or unshadowed builtin `<name>(args...)`
            let Some(IrOp::LoadGlobal(gname)) = defs.get(callee).copied() else {
                continue;
            };

            if let Some(attr) = clean.math_imports.get(gname)
                && let Some(kind) = match_math_attr(attr, args.len())
            {
                sites.push(IntrinsicSite {
                    bb_idx: bi,
                    inst_idx: ii,
                    kind,
                    args: args.clone(),
                    callee_val: *callee,
                    mod_val: None,
                    type_global_val: None,
                    fallback_global: gname.clone(),
                    fallback_attr: None,
                    exc_bb: *then_bb,
                    cont_bb: *else_bb,
                    line: cur_line,
                });
                continue;
            }

            if !clean.clean_builtins.contains(gname) {
                continue;
            }

            let kind_opt = match (gname.as_str(), args.len()) {
                ("abs", 1) => Some((IntrinsicKind::Abs, None)),
                ("min", 2) => Some((IntrinsicKind::Min, None)),
                ("max", 2) => Some((IntrinsicKind::Max, None)),
                ("min", 3..=8) if clean.fast_builtins => Some((IntrinsicKind::Min, None)),
                ("max", 3..=8) if clean.fast_builtins => Some((IntrinsicKind::Max, None)),
                ("len", 1) => Some((IntrinsicKind::Len, None)),
                ("ord", 1) => Some((IntrinsicKind::Ord, None)),
                ("chr", 1) => Some((IntrinsicKind::Chr, None)),
                ("print", _) if clean.fast_builtins && clean.epoch_provably_zero => {
                    Some((IntrinsicKind::Print, None))
                }
                ("isinstance", 2) => {
                    if let Some(IrOp::LoadGlobal(tname)) = defs.get(&args[1]).copied()
                        && clean.clean_builtins.contains(tname)
                        && let Some(tag) = builtin_type_tag(tname)
                    {
                        Some((
                            IntrinsicKind::IsInstance {
                                type_name: tname.clone(),
                                tag,
                            },
                            Some(args[1]),
                        ))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((kind, type_global_val)) = kind_opt {
                sites.push(IntrinsicSite {
                    bb_idx: bi,
                    inst_idx: ii,
                    kind,
                    args: args.clone(),
                    callee_val: *callee,
                    mod_val: None,
                    type_global_val,
                    fallback_global: gname.clone(),
                    fallback_attr: None,
                    exc_bb: *then_bb,
                    cont_bb: *else_bb,
                    line: cur_line,
                });
            }
        }
    }
    sites
}

pub(super) fn lower_direct_fast_prints(func: &mut IrFunction, clean: &CleanGlobals) -> bool {
    let sites: Vec<IntrinsicSite> = find_intrinsic_sites(func, clean)
        .into_iter()
        .filter(|s| matches!(s.kind, IntrinsicKind::Print))
        .collect();
    if sites.is_empty() {
        return false;
    }
    apply_intrinsic_sites(func, sites, clean)
}

pub(super) fn lower_guarded_intrinsics(func: &mut IrFunction, clean: &CleanGlobals) -> bool {
    let sites = find_intrinsic_sites(func, clean);
    if sites.is_empty() {
        return false;
    }
    apply_intrinsic_sites(func, sites, clean)
}

fn apply_intrinsic_sites(
    func: &mut IrFunction,
    sites: Vec<IntrinsicSite>,
    clean: &CleanGlobals,
) -> bool {
    // Count uses of every value to know which `LoadGlobal` / `GetAttr` ops become dead once rewritten.
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
    }

    let mut clear_vals: FxHashSet<ValueId> = FxHashSet::default();
    for s in &sites {
        if use_counts.get(&s.callee_val).copied().unwrap_or(0) == 1 {
            clear_vals.insert(s.callee_val);
            if let Some(mv) = s.mod_val
                && use_counts.get(&mv).copied().unwrap_or(0) == 1
            {
                clear_vals.insert(mv);
            }
        }
        if let Some(tv) = s.type_global_val
            && use_counts.get(&tv).copied().unwrap_or(0) == 1
        {
            clear_vals.insert(tv);
        }
    }

    // Clear now-dead `LoadGlobal` / `GetAttr` (and their immediately following `CheckExc` branches)
    // BEFORE rewriting call sites so straight-line chains between consecutive intrinsics become
    // simple `Jump`s and the fast path executes ZERO global/attr FFI lookups!
    if !clear_vals.is_empty() {
        for bb in &mut func.blocks {
            let pop_trailing_exc = bb.insts.len() >= 2
                && clear_vals.contains(&bb.insts[bb.insts.len() - 2].result)
                && matches!(bb.insts[bb.insts.len() - 1].op, IrOp::CheckExc);
            for inst in &mut bb.insts {
                if clear_vals.contains(&inst.result) {
                    inst.op = IrOp::ConstNone;
                }
            }
            if pop_trailing_exc
                && let Some(last) = bb.insts.last()
                && let Terminator::Branch {
                    cond,
                    else_bb,
                    else_args,
                    ..
                } = &bb.terminator
                && *cond == last.result
            {
                let target = *else_bb;
                let args = else_args.clone();
                bb.insts.pop();
                bb.terminator = Terminator::Jump(target, args);
            }
        }
    }

    // Detect consecutive intrinsic call sites separated only by a single-predecessor chain of
    // non-barrier ops so they can share one `CheckGlobalEpoch` check (with cold fallback refresh).
    let mut pred_cnt = vec![0usize; func.blocks.len()];
    for bb in &func.blocks {
        bb.terminator.for_each_succ(|s| {
            if s.index() < pred_cnt.len() {
                pred_cnt[s.index()] += 1;
            }
        });
    }
    let mut reuse_flags = vec![false; sites.len()];
    if !clean.epoch_provably_zero {
        for si in 1..sites.len() {
            let target_bb = BlockId(sites[si].bb_idx as u32);
            if !matches!(sites[si - 1].kind, IntrinsicKind::Print)
                && is_straight_line_epoch_safe(
                    func,
                    &pred_cnt,
                    sites[si - 1].cont_bb,
                    target_bb,
                    sites[si].inst_idx,
                )
            {
                reuse_flags[si] = true;
            }
        }
    }
    let any_reuse = reuse_flags.iter().any(|&b| b);
    let epoch_loc = if any_reuse {
        let tag = func.locals.len();
        Some(func.new_local(
            format!("__intr_ep_ok_{tag}"),
            IrType::Bool,
            None,
            false,
            false,
        ))
    } else {
        None
    };

    // Rewrite each intrinsic call site cleanly.
    for (si, site) in sites.iter().enumerate() {
        let store_ep = epoch_loc.filter(|_| reuse_flags.get(si + 1).copied().unwrap_or(false));
        let load_ep = if reuse_flags[si] { epoch_loc } else { None };
        rewrite_single_intrinsic(func, site, load_ep, store_ep, clean.epoch_provably_zero);
    }

    // Eliminate `SetLine(ln)` on intrinsic-only fast paths when `ln` has ZERO remaining raising
    // ops before the next `SetLine` (every intrinsic `fallback_bb` already re-emits `SetLine(ln)`!).
    let intrinsic_lines: FxHashSet<u32> = sites.iter().filter_map(|s| s.line).collect();
    if !intrinsic_lines.is_empty() {
        let mut sinkable_setlines: Vec<(usize, usize)> = Vec::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrOp::SetLine(ln) = inst.op
                    && intrinsic_lines.contains(&ln)
                    && line_fast_path_cannot_raise(func, BlockId(bi as u32), ii + 1)
                {
                    sinkable_setlines.push((bi, ii));
                }
            }
        }
        for (bi, ii) in sinkable_setlines {
            func.blocks[bi].insts[ii].op = IrOp::ConstNone;
        }
    }

    true
}

/// Returns `true` iff `from_bb` reaches `(target_bb, target_inst_idx)` exclusively through a
/// single-predecessor `Jump` chain containing ZERO operations that can mutate global/module state.
fn is_straight_line_epoch_safe(
    func: &IrFunction,
    pred_cnt: &[usize],
    from_bb: BlockId,
    target_bb: BlockId,
    target_inst_idx: usize,
) -> bool {
    let mut cur = from_bb;
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    for _ in 0..16 {
        if !visited.insert(cur) {
            return false;
        }
        if cur != from_bb && pred_cnt.get(cur.index()).copied().unwrap_or(2) != 1 {
            return false;
        }
        let bb = &func.blocks[cur.index()];
        let limit = if cur == target_bb {
            target_inst_idx.min(bb.insts.len())
        } else {
            bb.insts.len()
        };
        for inst in &bb.insts[..limit] {
            match inst.op {
                IrOp::ConstNone
                | IrOp::ConstInt(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstBool(_)
                | IrOp::ConstStr(_)
                | IrOp::Copy(_)
                | IrOp::BoxInt(_)
                | IrOp::BoxFloat(_)
                | IrOp::BoxBool(_)
                | IrOp::UnboxInt(_)
                | IrOp::UnboxFloat(_)
                | IrOp::UnboxBool(_)
                | IrOp::IntToFloat(_)
                | IrOp::FloatToInt(_)
                | IrOp::IntAdd(_, _)
                | IrOp::IntSub(_, _)
                | IrOp::IntMul(_, _)
                | IrOp::IntCmp(_, _, _)
                | IrOp::FloatAdd(_, _)
                | IrOp::FloatSub(_, _)
                | IrOp::FloatMul(_, _)
                | IrOp::FloatNeg(_)
                | IrOp::FloatSqrt(_)
                | IrOp::FloatUnaryMath(_, _)
                | IrOp::FloatBinaryMath(_, _, _)
                | IrOp::FloatFma(_, _, _)
                | IrOp::FloatCmp(_, _, _)
                | IrOp::IsInt(_)
                | IrOp::IsFloat(_)
                | IrOp::IsBool(_)
                | IrOp::LoadLocal(_)
                | IrOp::StoreLocal(_, _)
                | IrOp::SetLine(_) => {}
                _ => return false,
            }
        }
        if cur == target_bb {
            return true;
        }
        match bb.terminator {
            Terminator::Jump(next_bb, ref args) if args.is_empty() => cur = next_bb,
            _ => return false,
        }
    }
    false
}

/// Returns `true` iff following non-raising fast-path instructions from `(start_bb, start_idx)`
/// reaches the next `SetLine` (or `Return` / `CheckGlobalEpoch` fast/slow split where `fallback_bb`
/// re-emits `SetLine`) without encountering any potentially raising instruction.
fn line_fast_path_cannot_raise(func: &IrFunction, start_bb: BlockId, start_idx: usize) -> bool {
    let mut cur_bb = start_bb;
    let mut cur_idx = start_idx;
    let mut steps = 0usize;
    while steps < 16 {
        steps += 1;
        let bb = &func.blocks[cur_bb.index()];
        for inst in &bb.insts[cur_idx..] {
            match inst.op {
                IrOp::SetLine(_) => return true,
                IrOp::CheckGlobalEpoch => {
                    // Right at the intrinsic epoch guard: its slow branch re-emits `SetLine(ln)`,
                    // and we only need to check the post-merge continuation!
                    // Keep conservative: only sink if the intrinsic is the whole statement (i.e.,
                    // we can verify the fast path up to the next SetLine/Return).
                    if let Terminator::Branch {
                        then_bb, else_bb, ..
                    } = bb.terminator
                    {
                        // Determine which arm is the fast arm (the one without `SetLine` / `LoadGlobal`).
                        let fast_arm = if func.blocks[then_bb.index()]
                            .insts
                            .iter()
                            .any(|i| matches!(i.op, IrOp::SetLine(_) | IrOp::LoadGlobal(_)))
                        {
                            else_bb
                        } else {
                            then_bb
                        };
                        return line_fast_path_to_next_stmt(func, fast_arm);
                    }
                    return false;
                }
                IrOp::ConstNone
                | IrOp::ConstInt(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstBool(_)
                | IrOp::Copy(_)
                | IrOp::BoxInt(_)
                | IrOp::BoxFloat(_)
                | IrOp::BoxBool(_)
                | IrOp::UnboxInt(_)
                | IrOp::UnboxFloat(_)
                | IrOp::UnboxBool(_)
                | IrOp::IntToFloat(_)
                | IrOp::FloatToInt(_)
                | IrOp::IntAdd(_, _)
                | IrOp::IntSub(_, _)
                | IrOp::IntMul(_, _)
                | IrOp::IntCmp(_, _, _)
                | IrOp::FloatAdd(_, _)
                | IrOp::FloatSub(_, _)
                | IrOp::FloatMul(_, _)
                | IrOp::FloatNeg(_)
                | IrOp::FloatCmp(_, _, _)
                | IrOp::FloatUnaryMath(_, _)
                | IrOp::FloatBinaryMath(_, _, _)
                | IrOp::FloatFma(_, _, _)
                | IrOp::IsInt(_)
                | IrOp::IsFloat(_)
                | IrOp::IsBool(_)
                | IrOp::LoadLocal(_)
                | IrOp::StoreLocal(_, _) => {}
                _ => return false,
            }
        }
        match bb.terminator {
            Terminator::Jump(next_bb, _) => {
                cur_bb = next_bb;
                cur_idx = 0;
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                let else_starts_line = matches!(
                    func.blocks[else_bb.index()].insts.first().map(|i| &i.op),
                    Some(IrOp::SetLine(_))
                );
                if else_starts_line {
                    return line_fast_path_to_next_stmt(func, then_bb);
                }
                return false;
            }
            Terminator::Return(_) => return true,
            _ => return false,
        }
    }
    false
}

/// Walks a bounded BFS from `entry_bb` (skipping `fallback_bb`s that start with `SetLine`)
/// verifying that every reachable path to the next `SetLine` or `Return` has zero raising ops.
fn line_fast_path_to_next_stmt(func: &IrFunction, entry_bb: BlockId) -> bool {
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut worklist = vec![entry_bb];
    while let Some(bid) = worklist.pop() {
        if !visited.insert(bid) {
            continue;
        }
        if visited.len() > 32 {
            return false;
        }
        let bb = &func.blocks[bid.index()];
        let mut hit_next_line = false;
        for inst in &bb.insts {
            match inst.op {
                IrOp::SetLine(_) => {
                    hit_next_line = true;
                    break;
                }
                IrOp::ConstNone
                | IrOp::ConstInt(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstBool(_)
                | IrOp::Copy(_)
                | IrOp::BoxInt(_)
                | IrOp::BoxFloat(_)
                | IrOp::BoxBool(_)
                | IrOp::UnboxInt(_)
                | IrOp::UnboxFloat(_)
                | IrOp::UnboxBool(_)
                | IrOp::IntToFloat(_)
                | IrOp::FloatToInt(_)
                | IrOp::IntAdd(_, _)
                | IrOp::IntSub(_, _)
                | IrOp::IntMul(_, _)
                | IrOp::IntCmp(_, _, _)
                | IrOp::FloatAdd(_, _)
                | IrOp::FloatSub(_, _)
                | IrOp::FloatMul(_, _)
                | IrOp::FloatNeg(_)
                | IrOp::FloatSqrt(_)
                | IrOp::FloatCmp(_, _, _)
                | IrOp::FloatUnaryMath(_, _)
                | IrOp::FloatBinaryMath(_, _, _)
                | IrOp::FloatFma(_, _, _)
                | IrOp::IsInt(_)
                | IrOp::IsFloat(_)
                | IrOp::IsBool(_)
                | IrOp::CheckGlobalEpoch
                | IrOp::LoadLocal(_)
                | IrOp::StoreLocal(_, _) => {}
                _ => return false,
            }
        }
        if hit_next_line {
            continue;
        }
        match bb.terminator {
            Terminator::Jump(t, _) => worklist.push(t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                worklist.push(then_bb);
                worklist.push(else_bb);
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    true
}
