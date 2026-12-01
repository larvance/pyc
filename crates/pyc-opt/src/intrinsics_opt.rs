//! Phase 29 Builtin & Math Intrinsics + Zero-`BoundMethod` `CallMethod` Fusion (`intrinsics_opt`).
//!
//! 1. **Zero-`BoundMethod` Method Dispatch & Fast `list.append`:**
//!    - Fuses single-use `GetAttr(obj, "append") + CallDyn([item])` into direct `IrOp::ListAppend`
//!      (when `obj` is a provably local `MakeList`) or `IrOp::TryListAppend` with cold fallback.
//!    - Fuses general single-use `GetAttr(obj, attr) + CallDyn(args)` (with pure arg setup and
//!      `args.len() <= 7`) into `IrOp::CallMethod`, backed by the runtime 4-way PIC + megamorphic
//!      hash table (`pyc_rt_call_method_ic`) with zero `BoundMethod` allocation.
//! 2. **`CheckGlobalEpoch`-Guarded `math.*` & Builtin Intrinsics:**
//!    - `math.{sin, cos, tan, exp, log, floor, ceil, fabs, fma, hypot, pow}` lowered to direct
//!      `FloatUnaryMath` / `FloatBinaryMath` / `FloatFma` / `FloatToInt` ops with CPython-exact
//!      finite/domain/overflow guards and cold dynamic fallback.
//!    - Unshadowed builtins `abs`, `min(a, b)`, `max(a, b)`, `len`, `ord`, `chr`, and
//!      `isinstance(x, int|float|bool|str|list|dict|tuple|bytes)` lowered to inline scalar checks
//!      or fast O(1) runtime probes (`FastLen`, `FastOrd`, `FastChr`, `IsInstanceBuiltin`),
//!      eliminating dead `LoadGlobal`/`GetAttr` on the fast path while preserving 100% monkey-patch,
//!      subclass, BigInt, and exception parity via the cold fallback block.

use std::sync::atomic::{AtomicU32, Ordering};

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BlockId, CmpKind, FuncId, IrFunction, IrInst, IrModule, IrOp, IrType, LocalId, MathBinaryOp,
    MathUnaryOp, Terminator, ValueId,
};

use crate::passes::visit_op_uses_mut_pub;

/// Clean global bindings verified across the entire module.
struct CleanGlobals {
    has_clean_math: bool,
    /// `from math import <name>` clean module-level aliases (`local_global_name -> math_attr_name`).
    math_imports: FxHashMap<String, String>,
    /// Unshadowed builtins never stored or deleted anywhere in the module.
    clean_builtins: FxHashSet<String>,
}

/// Runs Phase 29 method-call fusion, guarded math/builtin intrinsic lowering, and 4-way
/// compiled PIC polymorphic method devirtualization/inlining across `module`.
pub fn lower_intrinsics_module(module: &mut IrModule) -> bool {
    let clean = scan_clean_globals(module);
    let mut changed = false;

    for func in &mut module.functions {
        if !is_eligible_func(func) {
            continue;
        }
        if lower_guarded_intrinsics(func, &clean) {
            changed = true;
        }
        if lower_method_calls(func) {
            changed = true;
        }
    }

    if devirt_polymorphic_methods_module(module) {
        changed = true;
    }

    changed
}

fn is_eligible_func(f: &IrFunction) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    if f.param_names.first().map(String::as_str) == Some("__class_dict__") {
        return false;
    }
    // Skip split generator resume state machines (their slots/yields have custom control flow).
    for bb in &f.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::GenGetState(_) | IrOp::GenSetState(_, _)) {
                return false;
            }
        }
    }
    true
}

fn scan_clean_globals(module: &IrModule) -> CleanGlobals {
    let entry = &module.functions[module.entry.index()];
    let mut imported_math_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut math_from_vals: FxHashMap<ValueId, String> = FxHashMap::default();
    for bb in &entry.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::ImportModule(name) if name == "math" => {
                    imported_math_vals.insert(inst.result);
                }
                IrOp::Copy(src) if imported_math_vals.contains(src) => {
                    imported_math_vals.insert(inst.result);
                }
                IrOp::ImportFromAttr(m, attr) if imported_math_vals.contains(m) => {
                    math_from_vals.insert(inst.result, attr.clone());
                }
                IrOp::Copy(src) if math_from_vals.contains_key(src) => {
                    if let Some(a) = math_from_vals.get(src).cloned() {
                        math_from_vals.insert(inst.result, a);
                    }
                }
                _ => {}
            }
        }
    }

    let mut global_writes: FxHashMap<String, u32> = FxHashMap::default();
    let mut global_dels: FxHashSet<String> = FxHashSet::default();
    let mut math_clean_stores = 0usize;
    let mut math_dirty = false;
    let mut from_candidates: FxHashMap<String, String> = FxHashMap::default();
    let mut from_dirty: FxHashSet<String> = FxHashSet::default();

    for func in &module.functions {
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::StoreGlobal(name, val) => {
                        *global_writes.entry(name.clone()).or_insert(0) += 1;
                        if name == "math" {
                            if func.id == module.entry && imported_math_vals.contains(val) {
                                math_clean_stores += 1;
                            } else {
                                math_dirty = true;
                            }
                        } else if func.id == module.entry
                            && let Some(attr) = math_from_vals.get(val)
                        {
                            from_candidates.insert(name.clone(), attr.clone());
                        } else {
                            from_dirty.insert(name.clone());
                        }
                    }
                    IrOp::DelGlobal(name) => {
                        global_dels.insert(name.clone());
                        if name == "math" {
                            math_dirty = true;
                        }
                        from_dirty.insert(name.clone());
                    }
                    _ => {}
                }
            }
        }
    }

    let mut math_imports = FxHashMap::default();
    for (gname, attr) in from_candidates {
        if !from_dirty.contains(&gname)
            && !global_dels.contains(&gname)
            && global_writes.get(&gname).copied().unwrap_or(0) == 1
        {
            math_imports.insert(gname, attr);
        }
    }

    let builtin_names = [
        "abs",
        "min",
        "max",
        "len",
        "ord",
        "chr",
        "isinstance",
        "int",
        "float",
        "bool",
        "str",
        "list",
        "dict",
        "tuple",
        "bytes",
    ];
    let mut clean_builtins = FxHashSet::default();
    for &b in &builtin_names {
        if !global_writes.contains_key(b) && !global_dels.contains(b) {
            clean_builtins.insert(b.to_owned());
        }
    }

    CleanGlobals {
        has_clean_math: !math_dirty && math_clean_stores == 1,
        math_imports,
        clean_builtins,
    }
}

// =========================================================================
// 1. Guarded `math.*` and Builtin Intrinsics
// =========================================================================

#[derive(Clone, Debug)]
enum IntrinsicKind {
    MathUnary(MathUnaryOp),
    MathBinary(MathBinaryOp),
    MathFma,
    Abs,
    Min,
    Max,
    Len,
    Ord,
    Chr,
    IsInstance { type_name: String, tag: u8 },
}

#[derive(Clone, Debug)]
struct IntrinsicSite {
    bb_idx: usize,
    inst_idx: usize,
    kind: IntrinsicKind,
    args: Vec<ValueId>,
    /// Values whose definitions may be cleared if single-use (`LoadGlobal`, `GetAttr`).
    callee_val: ValueId,
    mod_val: Option<ValueId>,
    type_global_val: Option<ValueId>,
    /// Original global/attr names needed to reconstruct the cold dynamic fallback.
    fallback_global: String,
    fallback_attr: Option<String>,
    exc_bb: BlockId,
    cont_bb: BlockId,
    line: Option<u32>,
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
                ("len", 1) => Some((IntrinsicKind::Len, None)),
                ("ord", 1) => Some((IntrinsicKind::Ord, None)),
                ("chr", 1) => Some((IntrinsicKind::Chr, None)),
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

fn lower_guarded_intrinsics(func: &mut IrFunction, clean: &CleanGlobals) -> bool {
    let sites = find_intrinsic_sites(func, clean);
    if sites.is_empty() {
        return false;
    }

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
    for si in 1..sites.len() {
        let target_bb = BlockId(sites[si].bb_idx as u32);
        if is_straight_line_epoch_safe(
            func,
            &pred_cnt,
            sites[si - 1].cont_bb,
            target_bb,
            sites[si].inst_idx,
        ) {
            reuse_flags[si] = true;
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
        rewrite_single_intrinsic(func, site, load_ep, store_ep);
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

/// Emits a `Dyn -> Float64` conversion guard (`IsFloat -> UnboxFloat`, `IsInt -> IntToFloat(UnboxInt)`,
/// else jump to `fallback_bb`), storing the result into a freshly allocated `Float64` local slot
/// and returning `(ok_bb, f64_local)`.
fn emit_dyn_to_f64_guard(
    func: &mut IrFunction,
    entry_bb: BlockId,
    arg: ValueId,
    fallback_bb: BlockId,
) -> (BlockId, LocalId) {
    let slot_id = func.locals.len();
    let f_loc = func.new_local(
        format!("__intr_f64_{slot_id}"),
        IrType::Float64,
        None,
        false,
        false,
    );
    let is_f = func.emit(entry_bb, IrType::Bool, IrOp::IsFloat(arg));
    let f_bb = func.new_block();
    let chk_i_bb = func.new_block();
    let i_bb = func.new_block();
    let ok_bb = func.new_block();

    func.terminate(entry_bb, Terminator::branch(is_f, f_bb, chk_i_bb));

    let uf = func.emit(f_bb, IrType::Float64, IrOp::UnboxFloat(arg));
    func.emit(f_bb, IrType::Dyn, IrOp::StoreLocal(f_loc, uf));
    func.terminate(f_bb, Terminator::jump(ok_bb));

    let is_i = func.emit(chk_i_bb, IrType::Bool, IrOp::IsInt(arg));
    func.terminate(chk_i_bb, Terminator::branch(is_i, i_bb, fallback_bb));

    let ui = func.emit(i_bb, IrType::Int64, IrOp::UnboxInt(arg));
    let fi = func.emit(i_bb, IrType::Float64, IrOp::IntToFloat(ui));
    func.emit(i_bb, IrType::Dyn, IrOp::StoreLocal(f_loc, fi));
    func.terminate(i_bb, Terminator::jump(ok_bb));

    (ok_bb, f_loc)
}

/// Emits `(x - x) == 0.0` finiteness check (`true` iff `x` is neither `NaN` nor `+/-Inf`).
fn emit_is_finite_f64(func: &mut IrFunction, bb: BlockId, x: ValueId) -> ValueId {
    let diff = func.emit(bb, IrType::Float64, IrOp::FloatSub(x, x));
    let zero = func.emit(bb, IrType::Float64, IrOp::ConstFloat(0.0));
    func.emit(bb, IrType::Bool, IrOp::FloatCmp(CmpKind::Eq, diff, zero))
}

fn rewrite_single_intrinsic(
    func: &mut IrFunction,
    site: &IntrinsicSite,
    load_ep: Option<LocalId>,
    store_ep: Option<LocalId>,
) {
    let call_bb = BlockId(site.bb_idx as u32);
    let orig_res = func.blocks[site.bb_idx].insts[site.inst_idx].result;

    // Truncate `call_bb` right before the `CallDyn` instruction (removing `CallDyn` + `CheckExc`).
    func.blocks[site.bb_idx].insts.truncate(site.inst_idx);

    // Since every guarded intrinsic's fast path is non-raising and `fallback_bb` re-emits
    // `SetLine(ln)`, sink a redundant trailing `SetLine(ln)` off the hot path when no raising
    // op remains after it in `call_bb`.
    if let Some(ln) = site.line {
        let insts = &mut func.blocks[site.bb_idx].insts;
        let mut sink_pos: Option<usize> = None;
        for i in (0..insts.len()).rev() {
            match insts[i].op {
                IrOp::SetLine(l) if l == ln => {
                    sink_pos = Some(i);
                    break;
                }
                IrOp::ConstNone
                | IrOp::ConstInt(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstBool(_)
                | IrOp::BoxInt(_)
                | IrOp::BoxFloat(_)
                | IrOp::BoxBool(_)
                | IrOp::UnboxInt(_)
                | IrOp::UnboxFloat(_)
                | IrOp::IntToFloat(_)
                | IrOp::LoadLocal(_)
                | IrOp::Copy(_) => continue,
                _ => break,
            }
        }
        if let Some(pos) = sink_pos {
            insts[pos].op = IrOp::ConstNone;
        }
    }

    let res_tag = func.locals.len();
    let res_loc = func.new_local(
        format!("__intr_res_{res_tag}"),
        IrType::Dyn,
        None,
        false,
        false,
    );

    let fast_entry_bb = func.new_block();
    let fallback_bb = func.new_block();
    let join_bb = func.new_block();

    // Entry guard: reuse coalesced `epoch_loc` when straight-line dominated, else `CheckGlobalEpoch`.
    let ep_ok = if let Some(eloc) = load_ep {
        func.emit(call_bb, IrType::Bool, IrOp::LoadLocal(eloc))
    } else {
        let ep = func.emit(call_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
        if let Some(eloc) = store_ep {
            func.emit(call_bb, IrType::Dyn, IrOp::StoreLocal(eloc, ep));
        }
        ep
    };
    func.terminate(
        call_bb,
        Terminator::branch(ep_ok, fast_entry_bb, fallback_bb),
    );

    // Populate `join_bb` with the original `ValueId` result, then jump to `site.cont_bb`.
    func.blocks[join_bb.index()].insts.push(IrInst {
        result: orig_res,
        ty: IrType::Dyn,
        op: IrOp::LoadLocal(res_loc),
    });
    func.terminate(join_bb, Terminator::jump(site.cont_bb));

    // Populate cold `fallback_bb` reconstructing exact dynamic lookup + CallDyn + CheckExc.
    emit_intrinsic_fallback(func, fallback_bb, site, res_loc, join_bb, store_ep);

    // Emit the type-guarded fast path for this intrinsic.
    match &site.kind {
        IntrinsicKind::MathUnary(op) => {
            let (ok_bb, x_loc) =
                emit_dyn_to_f64_guard(func, fast_entry_bb, site.args[0], fallback_bb);
            let x = func.emit(ok_bb, IrType::Float64, IrOp::LoadLocal(x_loc));
            match op {
                MathUnaryOp::Fabs => {
                    let v = func.emit(ok_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let bv = func.emit(ok_bb, IrType::Dyn, IrOp::BoxFloat(v));
                    func.emit(ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(ok_bb, Terminator::jump(join_bb));
                }
                MathUnaryOp::Sin | MathUnaryOp::Cos | MathUnaryOp::Tan => {
                    let fin = emit_is_finite_f64(func, ok_bb, x);
                    let run_bb = func.new_block();
                    func.terminate(ok_bb, Terminator::branch(fin, run_bb, fallback_bb));
                    let v = func.emit(run_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let bv = func.emit(run_bb, IrType::Dyn, IrOp::BoxFloat(v));
                    func.emit(run_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(run_bb, Terminator::jump(join_bb));
                }
                MathUnaryOp::Exp => {
                    let fin = emit_is_finite_f64(func, ok_bb, x);
                    let chk_hi = func.new_block();
                    let run_bb = func.new_block();
                    func.terminate(ok_bb, Terminator::branch(fin, chk_hi, fallback_bb));
                    let hi = func.emit(chk_hi, IrType::Float64, IrOp::ConstFloat(709.78));
                    let in_rng =
                        func.emit(chk_hi, IrType::Bool, IrOp::FloatCmp(CmpKind::LtE, x, hi));
                    func.terminate(chk_hi, Terminator::branch(in_rng, run_bb, fallback_bb));
                    let v = func.emit(run_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let bv = func.emit(run_bb, IrType::Dyn, IrOp::BoxFloat(v));
                    func.emit(run_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(run_bb, Terminator::jump(join_bb));
                }
                MathUnaryOp::Log => {
                    let fin = emit_is_finite_f64(func, ok_bb, x);
                    let chk_pos = func.new_block();
                    let run_bb = func.new_block();
                    func.terminate(ok_bb, Terminator::branch(fin, chk_pos, fallback_bb));
                    let zero = func.emit(chk_pos, IrType::Float64, IrOp::ConstFloat(0.0));
                    let is_pos =
                        func.emit(chk_pos, IrType::Bool, IrOp::FloatCmp(CmpKind::Gt, x, zero));
                    func.terminate(chk_pos, Terminator::branch(is_pos, run_bb, fallback_bb));
                    let v = func.emit(run_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let bv = func.emit(run_bb, IrType::Dyn, IrOp::BoxFloat(v));
                    func.emit(run_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(run_bb, Terminator::jump(join_bb));
                }
                MathUnaryOp::Floor | MathUnaryOp::Ceil => {
                    // `fabs(x) < 2^47 - 1` guarantees finite AND exact fit in signed 48-bit int.
                    let ax = func.emit(
                        ok_bb,
                        IrType::Float64,
                        IrOp::FloatUnaryMath(MathUnaryOp::Fabs, x),
                    );
                    let lim = func.emit(
                        ok_bb,
                        IrType::Float64,
                        IrOp::ConstFloat(140_737_488_355_327.0),
                    );
                    let in_rng =
                        func.emit(ok_bb, IrType::Bool, IrOp::FloatCmp(CmpKind::Lt, ax, lim));
                    let run_bb = func.new_block();
                    func.terminate(ok_bb, Terminator::branch(in_rng, run_bb, fallback_bb));
                    let fv = func.emit(run_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let iv = func.emit(run_bb, IrType::Int64, IrOp::FloatToInt(fv));
                    let bv = func.emit(run_bb, IrType::Dyn, IrOp::BoxInt(iv));
                    func.emit(run_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(run_bb, Terminator::jump(join_bb));
                }
            }
        }
        IntrinsicKind::MathBinary(op) => {
            let (ok1, x_loc) =
                emit_dyn_to_f64_guard(func, fast_entry_bb, site.args[0], fallback_bb);
            let (ok2, y_loc) = emit_dyn_to_f64_guard(func, ok1, site.args[1], fallback_bb);
            let x = func.emit(ok2, IrType::Float64, IrOp::LoadLocal(x_loc));
            let y = func.emit(ok2, IrType::Float64, IrOp::LoadLocal(y_loc));
            let fx = emit_is_finite_f64(func, ok2, x);
            let chk_y = func.new_block();
            func.terminate(ok2, Terminator::branch(fx, chk_y, fallback_bb));
            let fy = emit_is_finite_f64(func, chk_y, y);
            let run_bb = func.new_block();
            if *op == MathBinaryOp::Pow {
                // Fast path for `x > 0.0` (avoids negative base domain errors and 0**neg errors).
                let chk_x_pos = func.new_block();
                func.terminate(chk_y, Terminator::branch(fy, chk_x_pos, fallback_bb));
                let zero = func.emit(chk_x_pos, IrType::Float64, IrOp::ConstFloat(0.0));
                let xpos = func.emit(
                    chk_x_pos,
                    IrType::Bool,
                    IrOp::FloatCmp(CmpKind::Gt, x, zero),
                );
                func.terminate(chk_x_pos, Terminator::branch(xpos, run_bb, fallback_bb));
            } else {
                func.terminate(chk_y, Terminator::branch(fy, run_bb, fallback_bb));
            }
            let r = func.emit(run_bb, IrType::Float64, IrOp::FloatBinaryMath(*op, x, y));
            let fr = emit_is_finite_f64(func, run_bb, r);
            let store_bb = func.new_block();
            func.terminate(run_bb, Terminator::branch(fr, store_bb, fallback_bb));
            let br = func.emit(store_bb, IrType::Dyn, IrOp::BoxFloat(r));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, br));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::MathFma => {
            let (ok1, x_loc) =
                emit_dyn_to_f64_guard(func, fast_entry_bb, site.args[0], fallback_bb);
            let (ok2, y_loc) = emit_dyn_to_f64_guard(func, ok1, site.args[1], fallback_bb);
            let (ok3, z_loc) = emit_dyn_to_f64_guard(func, ok2, site.args[2], fallback_bb);
            let x = func.emit(ok3, IrType::Float64, IrOp::LoadLocal(x_loc));
            let y = func.emit(ok3, IrType::Float64, IrOp::LoadLocal(y_loc));
            let z = func.emit(ok3, IrType::Float64, IrOp::LoadLocal(z_loc));
            let fx = emit_is_finite_f64(func, ok3, x);
            let chk_y = func.new_block();
            let chk_z = func.new_block();
            let run_bb = func.new_block();
            let store_bb = func.new_block();
            func.terminate(ok3, Terminator::branch(fx, chk_y, fallback_bb));
            let fy = emit_is_finite_f64(func, chk_y, y);
            func.terminate(chk_y, Terminator::branch(fy, chk_z, fallback_bb));
            let fz = emit_is_finite_f64(func, chk_z, z);
            func.terminate(chk_z, Terminator::branch(fz, run_bb, fallback_bb));
            let r = func.emit(run_bb, IrType::Float64, IrOp::FloatFma(x, y, z));
            let fr = emit_is_finite_f64(func, run_bb, r);
            func.terminate(run_bb, Terminator::branch(fr, store_bb, fallback_bb));
            let br = func.emit(store_bb, IrType::Dyn, IrOp::BoxFloat(r));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, br));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Abs => {
            let a = site.args[0];
            let is_i = func.emit(fast_entry_bb, IrType::Bool, IrOp::IsInt(a));
            let i_bb = func.new_block();
            let chk_f_bb = func.new_block();
            let f_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(is_i, i_bb, chk_f_bb));

            // Inline 48-bit int: `-i` can never overflow signed 64-bit `i64`!
            let raw = func.emit(i_bb, IrType::Int64, IrOp::UnboxInt(a));
            let zero = func.emit(i_bb, IrType::Int64, IrOp::ConstInt(0));
            let is_neg = func.emit(i_bb, IrType::Bool, IrOp::IntCmp(CmpKind::Lt, raw, zero));
            let neg_bb = func.new_block();
            let pos_bb = func.new_block();
            func.terminate(i_bb, Terminator::branch(is_neg, neg_bb, pos_bb));

            let nr = func.emit(neg_bb, IrType::Int64, IrOp::IntNeg(raw));
            let bnr = func.emit(neg_bb, IrType::Dyn, IrOp::BoxInt(nr));
            func.emit(neg_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bnr));
            func.terminate(neg_bb, Terminator::jump(join_bb));

            func.emit(pos_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, a));
            func.terminate(pos_bb, Terminator::jump(join_bb));

            let is_f = func.emit(chk_f_bb, IrType::Bool, IrOp::IsFloat(a));
            func.terminate(chk_f_bb, Terminator::branch(is_f, f_bb, fallback_bb));

            let rf = func.emit(f_bb, IrType::Float64, IrOp::UnboxFloat(a));
            let af = func.emit(
                f_bb,
                IrType::Float64,
                IrOp::FloatUnaryMath(MathUnaryOp::Fabs, rf),
            );
            let baf = func.emit(f_bb, IrType::Dyn, IrOp::BoxFloat(af));
            func.emit(f_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, baf));
            func.terminate(f_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Min | IntrinsicKind::Max => {
            let is_min = matches!(site.kind, IntrinsicKind::Min);
            let (a, b) = (site.args[0], site.args[1]);
            let cmp = if is_min { CmpKind::Lt } else { CmpKind::Gt };

            let ia = func.emit(fast_entry_bb, IrType::Bool, IrOp::IsInt(a));
            let chk_ib = func.new_block();
            let int_bb = func.new_block();
            let chk_fa = func.new_block();
            let chk_fb = func.new_block();
            let flt_bb = func.new_block();
            let pick_a = func.new_block();
            let pick_b = func.new_block();

            func.terminate(fast_entry_bb, Terminator::branch(ia, chk_ib, chk_fa));
            let ib = func.emit(chk_ib, IrType::Bool, IrOp::IsInt(b));
            func.terminate(chk_ib, Terminator::branch(ib, int_bb, fallback_bb));

            let ua = func.emit(int_bb, IrType::Int64, IrOp::UnboxInt(a));
            let ub = func.emit(int_bb, IrType::Int64, IrOp::UnboxInt(b));
            // `b < a` (min) / `b > a` (max): returns `a` on ties (CPython exact!).
            let take_b_i = func.emit(int_bb, IrType::Bool, IrOp::IntCmp(cmp, ub, ua));
            func.terminate(int_bb, Terminator::branch(take_b_i, pick_b, pick_a));

            let fa = func.emit(chk_fa, IrType::Bool, IrOp::IsFloat(a));
            func.terminate(chk_fa, Terminator::branch(fa, chk_fb, fallback_bb));
            let fb = func.emit(chk_fb, IrType::Bool, IrOp::IsFloat(b));
            func.terminate(chk_fb, Terminator::branch(fb, flt_bb, fallback_bb));

            let ufa = func.emit(flt_bb, IrType::Float64, IrOp::UnboxFloat(a));
            let ufb = func.emit(flt_bb, IrType::Float64, IrOp::UnboxFloat(b));
            // `fb < fa` / `fb > fa`: false on NaN or ties -> returns `a` (CPython exact!).
            let take_b_f = func.emit(flt_bb, IrType::Bool, IrOp::FloatCmp(cmp, ufb, ufa));
            func.terminate(flt_bb, Terminator::branch(take_b_f, pick_b, pick_a));

            func.emit(pick_a, IrType::Dyn, IrOp::StoreLocal(res_loc, a));
            func.terminate(pick_a, Terminator::jump(join_bb));

            func.emit(pick_b, IrType::Dyn, IrOp::StoreLocal(res_loc, b));
            func.terminate(pick_b, Terminator::jump(join_bb));
        }
        IntrinsicKind::Len => {
            let n = func.emit(fast_entry_bb, IrType::Int64, IrOp::FastLen(site.args[0]));
            let z = func.emit(fast_entry_bb, IrType::Int64, IrOp::ConstInt(0));
            let ok = func.emit(
                fast_entry_bb,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::GtE, n, z),
            );
            let store_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(ok, store_bb, fallback_bb));
            let bn = func.emit(store_bb, IrType::Dyn, IrOp::BoxInt(n));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bn));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Ord => {
            let cp = func.emit(fast_entry_bb, IrType::Int64, IrOp::FastOrd(site.args[0]));
            let z = func.emit(fast_entry_bb, IrType::Int64, IrOp::ConstInt(0));
            let ok = func.emit(
                fast_entry_bb,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::GtE, cp, z),
            );
            let store_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(ok, store_bb, fallback_bb));
            let bcp = func.emit(store_bb, IrType::Dyn, IrOp::BoxInt(cp));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bcp));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Chr => {
            let a = site.args[0];
            let is_i = func.emit(fast_entry_bb, IrType::Bool, IrOp::IsInt(a));
            let run_bb = func.new_block();
            let store_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(is_i, run_bb, fallback_bb));
            let raw = func.emit(run_bb, IrType::Int64, IrOp::UnboxInt(a));
            let s = func.emit(run_bb, IrType::Dyn, IrOp::FastChr(raw));
            let bad = func.emit(run_bb, IrType::Bool, IrOp::IsStopIter(s));
            func.terminate(run_bb, Terminator::branch(bad, fallback_bb, store_bb));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, s));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::IsInstance { tag, .. } => {
            let x = site.args[0];
            if *tag == 2 {
                // `bool` cannot be subclassed in Python: inline 2-instruction check!
                let b = func.emit(fast_entry_bb, IrType::Bool, IrOp::IsBool(x));
                let bb_val = func.emit(fast_entry_bb, IrType::Dyn, IrOp::BoxBool(b));
                func.emit(
                    fast_entry_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(res_loc, bb_val),
                );
                func.terminate(fast_entry_bb, Terminator::jump(join_bb));
            } else {
                let rc = func.emit(
                    fast_entry_bb,
                    IrType::Int64,
                    IrOp::IsInstanceBuiltin(x, *tag),
                );
                let z = func.emit(fast_entry_bb, IrType::Int64, IrOp::ConstInt(0));
                let known = func.emit(
                    fast_entry_bb,
                    IrType::Bool,
                    IrOp::IntCmp(CmpKind::GtE, rc, z),
                );
                let store_bb = func.new_block();
                func.terminate(
                    fast_entry_bb,
                    Terminator::branch(known, store_bb, fallback_bb),
                );
                let b = func.emit(store_bb, IrType::Bool, IrOp::IntCmp(CmpKind::NotEq, rc, z));
                let bv = func.emit(store_bb, IrType::Dyn, IrOp::BoxBool(b));
                func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                func.terminate(store_bb, Terminator::jump(join_bb));
            }
        }
    }
}

fn emit_intrinsic_fallback(
    func: &mut IrFunction,
    fallback_bb: BlockId,
    site: &IntrinsicSite,
    res_loc: LocalId,
    join_bb: BlockId,
    refresh_ep: Option<LocalId>,
) {
    if let Some(ln) = site.line {
        func.emit(fallback_bb, IrType::Dyn, IrOp::SetLine(ln));
    }
    let g = func.emit(
        fallback_bb,
        IrType::Dyn,
        IrOp::LoadGlobal(site.fallback_global.clone()),
    );
    let exc_g = func.emit(fallback_bb, IrType::Bool, IrOp::CheckExc);
    let after_g_bb = func.new_block();
    func.terminate(
        fallback_bb,
        Terminator::branch(exc_g, site.exc_bb, after_g_bb),
    );

    let (callee_bb, callee_val) = if let Some(ref attr) = site.fallback_attr {
        let f_val = func.emit(after_g_bb, IrType::Dyn, IrOp::GetAttr(g, attr.clone()));
        let exc_a = func.emit(after_g_bb, IrType::Bool, IrOp::CheckExc);
        let next_bb = func.new_block();
        func.terminate(after_g_bb, Terminator::branch(exc_a, site.exc_bb, next_bb));
        (next_bb, f_val)
    } else {
        (after_g_bb, g)
    };

    let (call_bb, call_args) = if let IntrinsicKind::IsInstance { ref type_name, .. } = site.kind {
        let tv = func.emit(callee_bb, IrType::Dyn, IrOp::LoadGlobal(type_name.clone()));
        let exc_t = func.emit(callee_bb, IrType::Bool, IrOp::CheckExc);
        let next_bb = func.new_block();
        func.terminate(callee_bb, Terminator::branch(exc_t, site.exc_bb, next_bb));
        (next_bb, vec![site.args[0], tv])
    } else {
        (callee_bb, site.args.clone())
    };

    let call_res = func.emit(
        call_bb,
        IrType::Dyn,
        IrOp::CallDyn {
            callee: callee_val,
            args: call_args,
            kw_names: Vec::new(),
            kw_vals: Vec::new(),
        },
    );
    let exc_c = func.emit(call_bb, IrType::Bool, IrOp::CheckExc);
    let ok_bb = func.new_block();
    func.terminate(call_bb, Terminator::branch(exc_c, site.exc_bb, ok_bb));
    func.emit(ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, call_res));
    if let Some(eloc) = refresh_ep {
        let refreshed = func.emit(ok_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
        func.emit(ok_bb, IrType::Dyn, IrOp::StoreLocal(eloc, refreshed));
    }
    func.terminate(ok_bb, Terminator::jump(join_bb));
}

// =========================================================================
// 2. `list.append` Fast Path & Zero-`BoundMethod` `CallMethod` Fusion
// =========================================================================

fn is_side_effect_free_arg_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::ConstStr(_)
            | IrOp::ConstBytes(_)
            | IrOp::Copy(_)
            | IrOp::LoadLocal(_)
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
            | IrOp::IntBitAnd(_, _)
            | IrOp::IntBitOr(_, _)
            | IrOp::IntBitXor(_, _)
            | IrOp::IntShl(_, _)
            | IrOp::IntShr(_, _)
            | IrOp::IntNeg(_)
            | IrOp::IntInvert(_)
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
            | IrOp::BoolNot(_)
            | IrOp::SetLine(_)
    )
}

fn find_proven_list_locals(func: &IrFunction) -> FxHashSet<LocalId> {
    let mut make_list_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::MakeList(_) => {
                    make_list_vals.insert(inst.result);
                }
                IrOp::Copy(s) if make_list_vals.contains(&s) => {
                    make_list_vals.insert(inst.result);
                }
                _ => {}
            }
        }
    }
    let mut total_stores: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut list_stores: FxHashMap<LocalId, u32> = FxHashMap::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                *total_stores.entry(loc).or_insert(0) += 1;
                if make_list_vals.contains(&val) {
                    *list_stores.entry(loc).or_insert(0) += 1;
                }
            }
        }
    }
    let mut out = FxHashSet::default();
    for (loc, total) in total_stores {
        if total > 0
            && list_stores.get(&loc).copied().unwrap_or(0) == total
            && func
                .locals
                .get(loc.index())
                .is_some_and(|d| !d.is_cell && d.ty == IrType::Dyn)
        {
            out.insert(loc);
        }
    }
    out
}

fn lower_method_calls(func: &mut IrFunction) -> bool {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut defs: FxHashMap<ValueId, IrOp> = FxHashMap::default();

    for bb in &func.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, inst.op.clone());
            inst.op.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        bb.terminator.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
        bb.terminator.for_each_succ(|s| {
            if s.index() < n && !preds[s.index()].contains(&bb.id) {
                preds[s.index()].push(bb.id);
            }
        });
    }

    let proven_lists = find_proven_list_locals(func);

    struct MethodSite {
        attr_bb: BlockId,
        attr_inst_idx: usize,
        call_bb: BlockId,
        call_inst_idx: usize,
        obj: ValueId,
        attr: String,
        args: Vec<ValueId>,
        exc_bb: BlockId,
        cont_bb: BlockId,
        line: Option<u32>,
    }

    let mut sites = Vec::new();
    for bb in &func.blocks {
        let len = bb.insts.len();
        if len < 2 {
            continue;
        }
        let attr_idx = len - 2;
        let IrOp::GetAttr(obj, attr) = &bb.insts[attr_idx].op else {
            continue;
        };
        if !matches!(bb.insts[len - 1].op, IrOp::CheckExc) {
            continue;
        }
        let attr_res = bb.insts[attr_idx].result;
        if use_counts.get(&attr_res).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Terminator::Branch {
            cond,
            then_bb: attr_exc_bb,
            then_args,
            else_bb: call_bb,
            else_args,
        } = &bb.terminator
        else {
            continue;
        };
        if *cond != bb.insts[len - 1].result
            || !then_args.is_empty()
            || !else_args.is_empty()
            || *call_bb == bb.id
            || preds[call_bb.index()].len() != 1
        {
            continue;
        }
        // Check `call_bb` has only side-effect-free arg instructions leading to `CallDyn(attr_res, args)`.
        let cbb = &func.blocks[call_bb.index()];
        if !cbb.params.is_empty() {
            continue;
        }
        let mut found_call: Option<(usize, Vec<ValueId>)> = None;
        let mut pure_prefix = true;
        for (ci, cinst) in cbb.insts.iter().enumerate() {
            if let IrOp::CallDyn {
                callee,
                args,
                kw_names,
                ..
            } = &cinst.op
                && *callee == attr_res
            {
                if kw_names.is_empty() && args.len() <= 7 {
                    found_call = Some((ci, args.clone()));
                }
                break;
            }
            if !is_side_effect_free_arg_op(&cinst.op) {
                pure_prefix = false;
                break;
            }
        }
        let Some((call_idx, args)) = found_call else {
            continue;
        };
        if !pure_prefix {
            continue;
        }
        // Expect `CheckExc` + `Branch(exc, exc_bb, cont_bb)` immediately after `CallDyn`.
        if call_idx + 2 != cbb.insts.len() || !matches!(cbb.insts[call_idx + 1].op, IrOp::CheckExc)
        {
            continue;
        }
        let Terminator::Branch {
            cond: c_cond,
            then_bb: call_exc_bb,
            then_args: c_ta,
            else_bb: cont_bb,
            else_args: c_ea,
        } = &cbb.terminator
        else {
            continue;
        };
        if *c_cond != cbb.insts[call_idx + 1].result
            || *call_exc_bb != *attr_exc_bb
            || !c_ta.is_empty()
            || !c_ea.is_empty()
        {
            continue;
        }

        // Capture last `SetLine` in `attr_bb` for accurate fallback traceback lines.
        let mut last_ln = None;
        for inst in &bb.insts[..attr_idx] {
            if let IrOp::SetLine(ln) = inst.op {
                last_ln = Some(ln);
            }
        }

        sites.push(MethodSite {
            attr_bb: bb.id,
            attr_inst_idx: attr_idx,
            call_bb: *call_bb,
            call_inst_idx: call_idx,
            obj: *obj,
            attr: attr.clone(),
            args,
            exc_bb: *attr_exc_bb,
            cont_bb: *cont_bb,
            line: last_ln,
        });
    }

    if sites.is_empty() {
        return false;
    }

    let mut changed = false;
    for site in sites {
        if site.attr == "append" && site.args.len() == 1 {
            let is_known_list = matches!(defs.get(&site.obj), Some(IrOp::MakeList(_)))
                || matches!(
                    defs.get(&site.obj),
                    Some(IrOp::LoadLocal(loc)) if proven_lists.contains(loc)
                );
            let orig_call_res = func.blocks[site.call_bb.index()].insts[site.call_inst_idx].result;

            // Remove `GetAttr` + `CheckExc` from `attr_bb`, jumping straight into `call_bb`.
            func.blocks[site.attr_bb.index()]
                .insts
                .truncate(site.attr_inst_idx);
            func.blocks[site.attr_bb.index()].terminator = Terminator::jump(site.call_bb);

            if is_known_list {
                // Direct `IrOp::ListAppend(obj, item)` — zero `GetAttr`, zero `BoundMethod`, zero `CheckExc`!
                let cbb = &mut func.blocks[site.call_bb.index()];
                cbb.insts.truncate(site.call_inst_idx);
                cbb.insts.push(IrInst {
                    result: orig_call_res,
                    ty: IrType::Dyn,
                    op: IrOp::ListAppend(site.obj, site.args[0]),
                });
                cbb.terminator = Terminator::jump(site.cont_bb);
            } else {
                // Fast `TryListAppend(obj, item)` with cold dynamic fallback for custom `.append(...)`.
                let res_tag = func.locals.len();
                let res_loc = func.new_local(
                    format!("__append_res_{res_tag}"),
                    IrType::Dyn,
                    None,
                    false,
                    false,
                );
                let fast_ok_bb = func.new_block();
                let slow_bb = func.new_block();
                let slow_call_bb = func.new_block();
                let slow_ok_bb = func.new_block();
                let join_bb = func.new_block();

                func.blocks[site.call_bb.index()]
                    .insts
                    .truncate(site.call_inst_idx);
                let ok = func.emit(
                    site.call_bb,
                    IrType::Bool,
                    IrOp::TryListAppend(site.obj, site.args[0]),
                );
                func.terminate(site.call_bb, Terminator::branch(ok, fast_ok_bb, slow_bb));

                let none_v = func.emit(fast_ok_bb, IrType::Dyn, IrOp::ConstNone);
                func.emit(fast_ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, none_v));
                func.terminate(fast_ok_bb, Terminator::jump(join_bb));

                if let Some(ln) = site.line {
                    func.emit(slow_bb, IrType::Dyn, IrOp::SetLine(ln));
                }
                let m = func.emit(
                    slow_bb,
                    IrType::Dyn,
                    IrOp::GetAttr(site.obj, "append".to_owned()),
                );
                let exc1 = func.emit(slow_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(slow_bb, Terminator::branch(exc1, site.exc_bb, slow_call_bb));

                let sr = func.emit(
                    slow_call_bb,
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: m,
                        args: vec![site.args[0]],
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                let exc2 = func.emit(slow_call_bb, IrType::Bool, IrOp::CheckExc);
                func.terminate(
                    slow_call_bb,
                    Terminator::branch(exc2, site.exc_bb, slow_ok_bb),
                );
                func.emit(slow_ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, sr));
                func.terminate(slow_ok_bb, Terminator::jump(join_bb));

                func.blocks[join_bb.index()].insts.push(IrInst {
                    result: orig_call_res,
                    ty: IrType::Dyn,
                    op: IrOp::LoadLocal(res_loc),
                });
                func.terminate(join_bb, Terminator::jump(site.cont_bb));
            }
            changed = true;
        } else {
            // General zero-`BoundMethod` 4-way PIC `CallMethod`!
            func.blocks[site.attr_bb.index()]
                .insts
                .truncate(site.attr_inst_idx);
            func.blocks[site.attr_bb.index()].terminator = Terminator::jump(site.call_bb);
            func.blocks[site.call_bb.index()].insts[site.call_inst_idx].op = IrOp::CallMethod {
                obj: site.obj,
                attr: site.attr,
                args: site.args,
                ic_slot: 0,
            };
            changed = true;
        }
    }

    changed
}

// =========================================================================
// 3. Compiled 4-Way PIC Polymorphic Method Devirtualization & Inlining
// =========================================================================

static NEXT_EXPLICIT_PIC_SLOT: AtomicU32 = AtomicU32::new(0x4000_0001);

fn is_inlineable_pic_method(callee: &IrFunction) -> bool {
    if callee.blocks.is_empty()
        || callee.blocks.len() > 16
        || callee.free_var_count != 0
        || callee.return_type != IrType::Dyn
        || callee.param_types.is_empty()
        || callee.param_types.iter().any(|&t| t != IrType::Dyn)
    {
        return false;
    }
    if callee.locals.iter().any(|l| l.is_cell) {
        return false;
    }
    // Reject methods with block params (rare before mem2reg) or too many instructions.
    let mut inst_count = 0usize;
    for bb in &callee.blocks {
        if !bb.params.is_empty() {
            return false;
        }
        inst_count += bb.insts.len();
        if inst_count > 40 {
            return false;
        }
        for inst in &bb.insts {
            match &inst.op {
                IrOp::LoadGlobal(name) if name == "super" || name == "__class__" => return false,
                IrOp::LoadClosureEnv(_)
                | IrOp::MakeFunc { .. }
                | IrOp::MakeClass { .. }
                | IrOp::PrepareClass { .. }
                | IrOp::MakeGenerator { .. }
                | IrOp::GenGetState(_)
                | IrOp::GenSetState(_, _)
                | IrOp::GenLoadSlot(_, _)
                | IrOp::GenStoreSlot(_, _, _)
                | IrOp::GenSuspend { .. }
                | IrOp::GenFinish(_, _)
                | IrOp::GetAwaitable(_)
                | IrOp::SubIterSend(_, _)
                | IrOp::ImportModule(_)
                | IrOp::ImportFromAttr(_, _)
                | IrOp::ImportStar(_)
                | IrOp::FrameSetLocal(_, _)
                | IrOp::PushHandledExc(_)
                | IrOp::PopHandledExc
                | IrOp::GetExc
                | IrOp::ClearExc
                | IrOp::ExcMatches(_, _)
                | IrOp::ExcGroupSplit(_, _)
                | IrOp::Raise(_)
                | IrOp::RaiseFrom(_, _)
                | IrOp::AssertFail(_) => return false,
                IrOp::CallDirect { func: fid, .. } if *fid == callee.id => return false,
                _ => {}
            }
        }
    }
    true
}

/// Discovers plain positional methods defined on classes in `module`, keyed by `(method_name, arity)`.
fn discover_pic_method_candidates(module: &IrModule) -> FxHashMap<(String, usize), Vec<FuncId>> {
    let mut by_key: FxHashMap<(String, usize), Vec<FuncId>> = FxHashMap::default();

    for f in &module.functions {
        if f.param_names.first().map(String::as_str) != Some("__class_dict__") {
            continue;
        }
        let mut make_fns: FxHashMap<ValueId, FuncId> = FxHashMap::default();
        let mut const_strs: FxHashMap<ValueId, String> = FxHashMap::default();
        let mut local_fn: FxHashMap<LocalId, FuncId> = FxHashMap::default();
        let mut load_fn: FxHashMap<ValueId, FuncId> = FxHashMap::default();
        let mut dict_val: Option<ValueId> = None;
        let mut dict_local: Option<LocalId> = None;

        for bb in &f.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::Param(0) => {
                        dict_val = Some(inst.result);
                    }
                    IrOp::StoreLocal(loc, v) => {
                        if dict_val == Some(*v) {
                            dict_local = Some(*loc);
                        }
                        if let Some(&fid) = make_fns.get(v) {
                            local_fn.insert(*loc, fid);
                        }
                    }
                    IrOp::LoadLocal(loc) => {
                        if let Some(&fid) = local_fn.get(loc) {
                            load_fn.insert(inst.result, fid);
                        }
                    }
                    IrOp::ConstStr(s) => {
                        const_strs.insert(inst.result, s.clone());
                    }
                    IrOp::MakeFunc {
                        func: fid,
                        captures,
                        defaults,
                        kw_defaults,
                        kwonly_count,
                        has_vararg,
                        has_kwarg,
                        ..
                    } if captures.is_empty()
                        && defaults.is_empty()
                        && kw_defaults.is_empty()
                        && *kwonly_count == 0
                        && !*has_vararg
                        && !*has_kwarg =>
                    {
                        make_fns.insert(inst.result, *fid);
                    }
                    IrOp::DictSet(d, k, v) | IrOp::SetItem(d, k, v) => {
                        let is_cls_dict = dict_val == Some(*d)
                            || dict_local.is_some_and(|dl| {
                                f.blocks.iter().any(|b| {
                                    b.insts.iter().any(|i| {
                                        i.result == *d
                                            && matches!(i.op, IrOp::LoadLocal(l) if l == dl)
                                    })
                                })
                            });
                        if is_cls_dict
                            && let Some(mname) = const_strs.get(k)
                            && let Some(&fid) = make_fns.get(v).or_else(|| load_fn.get(v))
                            && let Some(callee) = module.functions.get(fid.index())
                            && is_inlineable_pic_method(callee)
                        {
                            let entry = by_key
                                .entry((mname.clone(), callee.param_types.len()))
                                .or_default();
                            if !entry.contains(&fid) {
                                entry.push(fid);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    by_key
}

fn devirt_polymorphic_methods_module(module: &mut IrModule) -> bool {
    let candidates = discover_pic_method_candidates(module);
    if candidates.is_empty() {
        return false;
    }

    let snapshot = module.functions.clone();
    let mut changed = false;

    for idx in 0..module.functions.len() {
        let func = &mut module.functions[idx];
        if !is_eligible_func(func) || func.blocks.len() > 80 {
            continue;
        }
        if devirt_polymorphic_methods_in_fn(func, &snapshot, &candidates) {
            changed = true;
        }
    }

    changed
}

fn devirt_polymorphic_methods_in_fn(
    func: &mut IrFunction,
    all_fns: &[IrFunction],
    candidates: &FxHashMap<(String, usize), Vec<FuncId>>,
) -> bool {
    struct DevirtSite {
        bb_idx: usize,
        inst_idx: usize,
        obj: ValueId,
        attr: String,
        args: Vec<ValueId>,
        exc_bb: BlockId,
        cont_bb: BlockId,
        targets: Vec<FuncId>,
    }

    let mut sites: Vec<DevirtSite> = Vec::new();
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if sites.len() >= 6 {
            break;
        }
        let len = bb.insts.len();
        if len < 2 {
            continue;
        }
        let call_idx = len - 2;
        let IrOp::CallMethod {
            obj,
            attr,
            args,
            ic_slot: 0,
        } = &bb.insts[call_idx].op
        else {
            continue;
        };
        if !matches!(bb.insts[len - 1].op, IrOp::CheckExc) {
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
        if *cond != bb.insts[len - 1].result || !then_args.is_empty() || !else_args.is_empty() {
            continue;
        }
        let arity = args.len() + 1;
        let Some(tlist) = candidates.get(&(attr.clone(), arity)) else {
            continue;
        };
        if tlist.is_empty() || tlist.len() > 4 || tlist.contains(&func.id) {
            continue;
        }
        sites.push(DevirtSite {
            bb_idx,
            inst_idx: call_idx,
            obj: *obj,
            attr: attr.clone(),
            args: args.clone(),
            exc_bb: *then_bb,
            cont_bb: *else_bb,
            targets: tlist.clone(),
        });
    }

    if sites.is_empty() {
        return false;
    }

    for site in sites {
        let orig_res = func.blocks[site.bb_idx].insts[site.inst_idx].result;
        let orig_bb = func.blocks[site.bb_idx].id;
        let shared_slot = NEXT_EXPLICIT_PIC_SLOT.fetch_add(1, Ordering::Relaxed);

        let join_bb = func.new_block();
        let join_res = func.add_block_param(join_bb, IrType::Dyn);
        let fallback_bb = func.new_block();
        let fb_ok_bb = func.new_block();

        let plans: Vec<PicPreloadPlan> = site
            .targets
            .iter()
            .map(|&fid| collect_pic_preload_plan(&all_fns[fid.index()]))
            .collect();
        let mut spec_parts: Vec<String> = Vec::new();
        for (&fid, plan) in site.targets.iter().zip(&plans) {
            if !plan.attrs.is_empty() {
                let mut entry = format!("{}:{}", fid.0, plan.attrs.join(","));
                if plan.scalars_only {
                    entry.push('!');
                }
                spec_parts.push(entry);
            }
        }
        let preload_spec = spec_parts.join(";");

        func.blocks[site.bb_idx].insts.truncate(site.inst_idx);
        let fid_val = func.emit(
            orig_bb,
            IrType::Int64,
            IrOp::PicMethodId {
                obj: site.obj,
                attr: site.attr.clone(),
                ic_slot: shared_slot,
                preload_spec,
            },
        );

        let mut full_args = Vec::with_capacity(site.args.len() + 1);
        full_args.push(site.obj);
        full_args.extend_from_slice(&site.args);

        let mut cur_chk_bb = orig_bb;
        for (ti, (&target_fid, plan)) in site.targets.iter().zip(&plans).enumerate() {
            let arm_bb = func.new_block();
            let next_chk_bb = if ti + 1 == site.targets.len() {
                fallback_bb
            } else {
                func.new_block()
            };
            let c_fid = func.emit(
                cur_chk_bb,
                IrType::Int64,
                IrOp::ConstInt(i64::from(target_fid.0)),
            );
            let eq = func.emit(
                cur_chk_bb,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::Eq, fid_val, c_fid),
            );
            func.terminate(cur_chk_bb, Terminator::branch(eq, arm_bb, next_chk_bb));

            inline_pic_method_arm(
                func,
                &all_fns[target_fid.index()],
                &full_args,
                plan,
                arm_bb,
                site.exc_bb,
                join_bb,
            );
            cur_chk_bb = next_chk_bb;
        }

        // Cold fallback: invokes `CallMethod` sharing `shared_slot` (populates the 4-way PIC on
        // cold misses and preserves 100% monkey-patch, instance-shadow, megamorphic, and tracing parity!).
        let fb_r = func.emit(
            fallback_bb,
            IrType::Dyn,
            IrOp::CallMethod {
                obj: site.obj,
                attr: site.attr,
                args: site.args,
                ic_slot: shared_slot,
            },
        );
        let fb_exc = func.emit(fallback_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(
            fallback_bb,
            Terminator::branch(fb_exc, site.exc_bb, fb_ok_bb),
        );
        func.terminate(fb_ok_bb, Terminator::Jump(join_bb, vec![fb_r]));

        func.blocks[join_bb.index()].insts.push(IrInst {
            result: orig_res,
            ty: IrType::Dyn,
            op: IrOp::Copy(join_res),
        });
        func.terminate(join_bb, Terminator::jump(site.cont_bb));
    }

    true
}

#[derive(Default)]
struct PicPreloadPlan {
    attrs: Vec<String>,
    scalars_only: bool,
    val_slot: FxHashMap<ValueId, u8>,
    elide_exc_blocks: FxHashSet<BlockId>,
}

/// Scans a tiny method's leading linear CFG chain to identify up to 4 `self.<attr>` reads that
/// can be preloaded in the same lock hold as `PicMethodId`, eliminating per-attribute `getattr_ic`
/// and `check_exc` calls while preserving 100% exact Python side-effect ordering.
fn collect_pic_preload_plan(callee: &IrFunction) -> PicPreloadPlan {
    let mut plan = PicPreloadPlan::default();
    if callee.blocks.is_empty() {
        return plan;
    }

    // Identify `self` (Param 0) and any single-store `self` local.
    let mut param_of_val: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut store_cnt: FxHashMap<LocalId, usize> = FxHashMap::default();
    let mut self_locals: FxHashSet<LocalId> = FxHashSet::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            if let IrOp::Param(pi) = inst.op {
                param_of_val.insert(inst.result, pi as usize);
            }
            if let IrOp::StoreLocal(loc, val) = inst.op {
                *store_cnt.entry(loc).or_insert(0) += 1;
                if param_of_val.get(&val) == Some(&0) {
                    self_locals.insert(loc);
                }
            }
        }
    }
    self_locals.retain(|loc| store_cnt.get(loc).copied().unwrap_or(0) == 1);

    let mut self_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::Param(0) => {
                    self_vals.insert(inst.result);
                }
                IrOp::LoadLocal(loc) if self_locals.contains(&loc) => {
                    self_vals.insert(inst.result);
                }
                _ => {}
            }
        }
    }

    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut pure_self_derived: FxHashSet<ValueId> = FxHashSet::default();
    let mut seen_self_op = false;
    let mut cur_bb = BlockId(0);

    while visited.insert(cur_bb) {
        let bb = &callee.blocks[cur_bb.index()];
        let mut stop = false;
        let mut last_preloaded_exc = false;
        let len = bb.insts.len();

        for (ii, inst) in bb.insts.iter().enumerate() {
            match &inst.op {
                IrOp::Param(_) | IrOp::SetLine(_) | IrOp::StoreLocal(_, _) | IrOp::LoadLocal(_) => {
                    if let IrOp::StoreLocal(l, v) = inst.op
                        && !self_locals.contains(&l)
                        && !param_of_val.contains_key(&v)
                    {
                        stop = true;
                        break;
                    }
                }
                IrOp::ConstInt(_) | IrOp::ConstFloat(_) | IrOp::ConstBool(_) | IrOp::ConstNone => {
                    pure_self_derived.insert(inst.result);
                }
                IrOp::BoxInt(a) | IrOp::BoxFloat(a) | IrOp::BoxBool(a) | IrOp::Copy(a) => {
                    if pure_self_derived.contains(a) {
                        pure_self_derived.insert(inst.result);
                    }
                }
                IrOp::GetAttr(obj, aname)
                    if self_vals.contains(obj)
                        && !aname.is_empty()
                        && !aname.contains([',', ';', ':', '!'])
                        && ii + 2 == len
                        && matches!(bb.insts[len - 1].op, IrOp::CheckExc) =>
                {
                    let slot = if let Some(pos) = plan.attrs.iter().position(|s| s == aname) {
                        pos as u8
                    } else if plan.attrs.len() < 4 {
                        let s = plan.attrs.len() as u8;
                        plan.attrs.push(aname.clone());
                        s
                    } else {
                        stop = true;
                        break;
                    };
                    if seen_self_op {
                        plan.scalars_only = true;
                    }
                    plan.val_slot.insert(inst.result, slot);
                    pure_self_derived.insert(inst.result);
                    plan.elide_exc_blocks.insert(cur_bb);
                    last_preloaded_exc = true;
                }
                IrOp::DynBinOp(_, a, b)
                    if pure_self_derived.contains(a) && pure_self_derived.contains(b) =>
                {
                    seen_self_op = true;
                    pure_self_derived.insert(inst.result);
                }
                IrOp::DynUnaryOp(_, a) if pure_self_derived.contains(a) => {
                    seen_self_op = true;
                    pure_self_derived.insert(inst.result);
                }
                IrOp::CheckExc if ii + 1 == len => {}
                _ => {
                    stop = true;
                    break;
                }
            }
        }

        if stop {
            break;
        }
        match bb.terminator {
            Terminator::Jump(next_bb, _) => cur_bb = next_bb,
            Terminator::Branch { cond, else_bb, .. }
                if last_preloaded_exc
                    || (len >= 1
                        && matches!(bb.insts[len - 1].op, IrOp::CheckExc)
                        && bb.insts[len - 1].result == cond) =>
            {
                cur_bb = else_bb;
            }
            _ => break,
        }
    }

    plan
}

/// Inlines `callee` into `arm_bb` for a compiled 4-way PIC arm, eliding single-store parameter
/// locals (`self`, `k`) directly to caller SSA values, lowering preloaded `GetAttr(self, ...)`
/// reads to zero-FFI `PicPreload(slot)`, and routing `CheckExc` unwinds to `exc_bb`.
#[allow(clippy::too_many_arguments)]
fn inline_pic_method_arm(
    caller: &mut IrFunction,
    callee: &IrFunction,
    call_args: &[ValueId],
    preload: &PicPreloadPlan,
    arm_bb: BlockId,
    exc_bb: BlockId,
    join_bb: BlockId,
) {
    // Detect single-store parameter locals (`StoreLocal(l, Param(p))` with no other stores to `l`)
    // so `self` / `k` never touch stack slots or refcounts inside the inlined hot path!
    let mut param_of_val: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut store_cnt: FxHashMap<LocalId, usize> = FxHashMap::default();
    let mut single_param_local: FxHashMap<LocalId, usize> = FxHashMap::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            if let IrOp::Param(pi) = inst.op {
                param_of_val.insert(inst.result, pi as usize);
            }
            if let IrOp::StoreLocal(loc, val) = inst.op {
                *store_cnt.entry(loc).or_insert(0) += 1;
                if let Some(&pi) = param_of_val.get(&val) {
                    single_param_local.insert(loc, pi);
                }
            }
        }
    }
    single_param_local.retain(|loc, _| store_cnt.get(loc).copied().unwrap_or(0) == 1);

    // Map remaining callee locals to fresh private caller locals.
    let tag = caller.locals.len();
    let mut loc_map: FxHashMap<LocalId, LocalId> = FxHashMap::default();
    for (li, decl) in callee.locals.iter().enumerate() {
        let old_l = LocalId(li as u32);
        if single_param_local.contains_key(&old_l) {
            continue;
        }
        let new_l = caller.new_local(format!("__pic_l_{tag}_{li}"), decl.ty, None, false, false);
        loc_map.insert(old_l, new_l);
    }

    // Identify callee exception-unwind blocks (`CheckExc` then-targets) so they route straight to `exc_bb`.
    let mut exc_check_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, IrOp::CheckExc) {
                exc_check_vals.insert(inst.result);
            }
        }
    }

    // Allocate caller blocks for every callee block (`callee bb0` starts right inside `arm_bb`).
    let mut bb_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    bb_map.insert(BlockId(0), arm_bb);
    for bb in &callee.blocks {
        if bb.id != BlockId(0) {
            bb_map.insert(bb.id, caller.new_block());
        }
    }

    // Map all callee ValueIds to fresh caller ValueIds (or directly to `call_args[pi]`!).
    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for bb in &callee.blocks {
        for inst in &bb.insts {
            match inst.op {
                IrOp::Param(pi) => {
                    val_map.insert(inst.result, call_args[pi as usize]);
                }
                IrOp::LoadLocal(loc) if single_param_local.contains_key(&loc) => {
                    let pi = single_param_local[&loc];
                    val_map.insert(inst.result, call_args[pi]);
                }
                _ => {
                    let nv = ValueId(caller.next_value);
                    caller.next_value = caller.next_value.saturating_add(1);
                    val_map.insert(inst.result, nv);
                }
            }
        }
    }

    for bb in &callee.blocks {
        let new_bb = bb_map[&bb.id];
        let elide_exc = preload.elide_exc_blocks.contains(&bb.id);
        let mut out_insts: Vec<IrInst> = Vec::with_capacity(bb.insts.len());
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst.op {
                IrOp::Param(_) | IrOp::SetLine(_) => continue,
                IrOp::StoreLocal(loc, _) | IrOp::LoadLocal(loc)
                    if single_param_local.contains_key(&loc) =>
                {
                    continue;
                }
                IrOp::CheckExc if elide_exc && ii + 1 == bb.insts.len() => continue,
                _ => {}
            }
            if let Some(&slot) = preload.val_slot.get(&inst.result) {
                out_insts.push(IrInst {
                    result: val_map[&inst.result],
                    ty: IrType::Dyn,
                    op: IrOp::PicPreload(slot),
                });
                continue;
            }
            let mut op = inst.op.clone();
            visit_op_uses_mut_pub(&mut op, |u| {
                if let Some(&mapped) = val_map.get(u) {
                    *u = mapped;
                }
            });
            match &mut op {
                IrOp::LoadLocal(l) | IrOp::StoreLocal(l, _) => {
                    if let Some(&ml) = loc_map.get(l) {
                        *l = ml;
                    }
                }
                _ => {}
            }
            out_insts.push(IrInst {
                result: val_map[&inst.result],
                ty: inst.ty,
                op,
            });
        }

        let new_term = match &bb.terminator {
            Terminator::Jump(t, _) => Terminator::jump(bb_map[t]),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => {
                if elide_exc && exc_check_vals.contains(cond) {
                    Terminator::jump(bb_map[else_bb])
                } else {
                    let mapped_cond = val_map.get(cond).copied().unwrap_or(*cond);
                    let mapped_then = if exc_check_vals.contains(cond) {
                        exc_bb
                    } else {
                        bb_map[then_bb]
                    };
                    Terminator::branch(mapped_cond, mapped_then, bb_map[else_bb])
                }
            }
            Terminator::Return(rv) => {
                let mapped_rv = val_map.get(rv).copied().unwrap_or(*rv);
                Terminator::Jump(join_bb, vec![mapped_rv])
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };

        caller.blocks[new_bb.index()].insts = out_insts;
        caller.blocks[new_bb.index()].terminator = new_term;
    }
}
