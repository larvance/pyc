//! Zero-false-positive compile-time sure error analyzer (`--static-errors=off|warn|error`).
//!
//! Runs read-only on an [`IrModule`] at ANY optimization tier (`--opt-tier=0..3`) and emits
//! [`StaticDiagnostic`] entries ONLY for mathematically proven uncaught built-in Python errors:
//! - `4001`: Incompatible final built-in operand types (`TypeError`)
//! - `4002`: Invalid call / subscript / iteration / `len()` on final built-in (`TypeError`)
//! - `4003`: Static argument count mismatch on known function or fixed-arity builtin (`TypeError`)
//! - `4004`: Guaranteed division or modulo by zero (`ZeroDivisionError`)
//! - `4005`: Guaranteed out-of-bounds index (`IndexError`) or missing literal dict key (`KeyError`)
//! - `4006`: Guaranteed undefined closed-world module global (`NameError`)
//!
//! Soundness & zero-false-positive guarantees:
//! 1. Never flags any operation with an `Unknown` (dynamic / user-class) operand.
//! 2. Never flags code inside statically unreachable branches (e.g. `if False:`).
//! 3. Never flags errors whose exception edge is caught by an enclosing `try/except` handler.

use pyc_ir::{BlockId, FuncId, IrFunction, IrModule, IrOp, Terminator, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::config::StaticDiagnostic;
use crate::global_privatize::analysis::{
    ModuleEnvAnalysis, analyze_module_env, is_python_builtin_name,
};
use crate::mem2reg::DomTree;

use super::infer_fn_abstract_vals;
use super::ops::{
    AbstractVal, EvalOutcome, PyTypeTag, eval_binop, eval_cmp, eval_str_getitem, eval_str_slice,
    eval_truthy, eval_unaryop,
};

/// Analyzes `module` read-only and returns all mathematically proven uncaught compile-time errors.
pub fn analyze_static_errors(module: &IrModule) -> Vec<StaticDiagnostic> {
    let env = analyze_module_env(module);
    let mut diags: Vec<StaticDiagnostic> = Vec::new();
    let mut seen: FxHashSet<(u16, u32, String, String)> = FxHashSet::default();

    // Compute read-only global forwarding & definitely-deleted globals for `<module>` so
    // Tier 0 / Tier 1 `--strict-types` gets exact module-level type & NameError precision without
    // mutating IR.
    let (entry_global_aliases, entry_def_deleted, entry_global_name_of_val) =
        compute_entry_readonly_globals(module, &env);

    // Precompute known exact-arity functions for E4003 checks.
    let mut fn_fixed_arity: FxHashMap<FuncId, (String, usize)> = FxHashMap::default();
    for f in &module.functions {
        if f.kwonly_count == 0 && !f.has_vararg && !f.has_kwarg {
            fn_fixed_arity.insert(f.id, (f.name.clone(), f.param_types.len()));
        }
    }

    let reachable_fns = crate::global_privatize::compute_reachable_functions(module);

    for (fi, func) in module.functions.iter().enumerate() {
        let fid = FuncId(fi as u32);
        if !reachable_fns.contains(&fid) || func.blocks.is_empty() {
            continue;
        }
        let is_entry = fi == module.entry.index();
        let aliases = if is_entry {
            Some(&entry_global_aliases)
        } else {
            None
        };
        let vals = infer_fn_abstract_vals(func, aliases);

        // Compute reachable blocks pruning statically known-false branches (e.g. `if False:`).
        let reachable_bbs = compute_pruned_reachable_blocks(func, &vals);
        let dom = DomTree::build(func);

        // Track MakeFunc default counts so functions with default params aren't falsely flagged.
        let mut fn_has_defaults: FxHashSet<FuncId> = FxHashSet::default();
        let mut load_global_name: FxHashMap<ValueId, String> = FxHashMap::default();
        if is_entry {
            for (&vid, name) in &entry_global_name_of_val {
                load_global_name.insert(vid, name.clone());
            }
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::MakeFunc {
                        func: target,
                        defaults,
                        kw_defaults,
                        ..
                    } if !defaults.is_empty() || !kw_defaults.is_empty() => {
                        fn_has_defaults.insert(*target);
                    }
                    IrOp::LoadGlobal(name) => {
                        load_global_name.insert(inst.result, name.clone());
                    }
                    _ => {}
                }
            }
        }

        // Precompute which blocks are exception catch handlers (`try/except`).
        let catch_bbs = compute_catch_handler_blocks(func);

        // Propagate active `SetLine` across CFG blocks in RPO order so ops inside
        // `CheckExc`-split continuation blocks report their exact source line.
        let mut block_preds: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        for &bid in &dom.rpo {
            if !reachable_bbs.contains(&bid) {
                continue;
            }
            func.blocks[bid.index()].terminator.for_each_succ(|succ| {
                if reachable_bbs.contains(&succ) {
                    block_preds.entry(succ).or_default().push(bid);
                }
            });
        }
        let mut block_line_out: FxHashMap<BlockId, u32> = FxHashMap::default();
        let default_line = func.source_line.max(1);

        for &bid in &dom.rpo {
            if !reachable_bbs.contains(&bid) {
                continue;
            }
            let bb = &func.blocks[bid.index()];
            let mut cur_line = if bid == BlockId(0) {
                default_line
            } else {
                let pred_lines: Vec<u32> = block_preds
                    .get(&bid)
                    .into_iter()
                    .flatten()
                    .filter_map(|p| block_line_out.get(p).copied())
                    .collect();
                if let Some(&first) = pred_lines.first()
                    && pred_lines.iter().all(|&l| l == first)
                {
                    first
                } else {
                    dom.idom
                        .get(bid.index())
                        .copied()
                        .flatten()
                        .and_then(|d| block_line_out.get(&d).copied())
                        .or_else(|| pred_lines.first().copied())
                        .unwrap_or(default_line)
                }
            };
            let unconditional = dom.dominates(bid, BlockId(0)) || bid == BlockId(0);

            for (idx, inst) in bb.insts.iter().enumerate() {
                if let IrOp::SetLine(l) = inst.op {
                    cur_line = l.max(1);
                    continue;
                }

                // Skip any op whose exception edge goes to a `try/except` catch handler!
                if is_inst_exc_caught(func, bid, idx, &catch_bbs) {
                    continue;
                }

                let mut push_diag = |code: u16, exc_type: &str, msg: String| {
                    let key = (code, cur_line, func.name.clone(), msg.clone());
                    if seen.insert(key) {
                        diags.push(StaticDiagnostic {
                            code,
                            exc_type: exc_type.to_owned(),
                            message: msg,
                            line: cur_line,
                            func_name: func.name.clone(),
                            unconditional,
                        });
                    }
                };

                let get =
                    |v: ValueId| -> &AbstractVal { vals.get(&v).unwrap_or(&AbstractVal::Unknown) };

                match &inst.op {
                    IrOp::RaiseStatic { exc_type, msg } => {
                        let code = match exc_type.as_str() {
                            "ZeroDivisionError" => 4004,
                            "IndexError" | "KeyError" | "ValueError" => 4005,
                            "NameError" => 4006,
                            _ => 4001,
                        };
                        push_diag(code, exc_type, msg.clone());
                    }
                    IrOp::IntFloorDiv(_, b) | IrOp::IntMod(_, b) => {
                        if matches!(get(*b), AbstractVal::Int(0) | AbstractVal::Bool(false)) {
                            push_diag(
                                4004,
                                "ZeroDivisionError",
                                "integer division or modulo by zero".to_owned(),
                            );
                        }
                    }
                    IrOp::FloatDiv(_, b) => {
                        if matches!(get(*b), AbstractVal::Float(f) if *f == 0.0) {
                            push_diag(
                                4004,
                                "ZeroDivisionError",
                                "float division by zero".to_owned(),
                            );
                        }
                    }
                    IrOp::DynBinOp(kind, a, b) | IrOp::DynInplaceBinOp(kind, a, b) => {
                        if let EvalOutcome::AlwaysRaises {
                            code,
                            exc_type,
                            msg,
                        } = eval_binop(*kind, get(*a), get(*b))
                        {
                            push_diag(code, exc_type, msg);
                        }
                    }
                    IrOp::DynUnaryOp(kind, a) => {
                        if let EvalOutcome::AlwaysRaises {
                            code,
                            exc_type,
                            msg,
                        } = eval_unaryop(*kind, get(*a))
                        {
                            push_diag(code, exc_type, msg);
                        }
                    }
                    IrOp::DynCmp(kind, a, b) => {
                        if let EvalOutcome::AlwaysRaises {
                            code,
                            exc_type,
                            msg,
                        } = eval_cmp(*kind, get(*a), get(*b))
                        {
                            push_diag(code, exc_type, msg);
                        }
                    }
                    IrOp::GetItem(obj, idx_v) => {
                        check_getitem_static(get(*obj), get(*idx_v), &mut push_diag);
                    }
                    IrOp::GetIter(obj) => {
                        if let Some(t) = get(*obj).type_tag()
                            && !t.is_iterable()
                        {
                            push_diag(
                                4002,
                                "TypeError",
                                format!("'{}' object is not iterable", t.py_name()),
                            );
                        }
                    }
                    IrOp::FastLen(obj) => {
                        if let Some(t) = get(*obj).type_tag()
                            && !t.is_sized()
                        {
                            push_diag(
                                4002,
                                "TypeError",
                                format!("object of type '{}' has no len()", t.py_name()),
                            );
                        }
                    }
                    IrOp::CallDyn {
                        callee,
                        args,
                        kw_names,
                        kw_vals,
                    } => {
                        if let Some(t) = get(*callee).type_tag() {
                            if !t.is_callable() {
                                push_diag(
                                    4002,
                                    "TypeError",
                                    format!("'{}' object is not callable", t.py_name()),
                                );
                            } else if let PyTypeTag::Func(target_fid) = t
                                && kw_names.is_empty()
                                && kw_vals.is_empty()
                                && !fn_has_defaults.contains(&target_fid)
                                && let Some((fname, expected)) = fn_fixed_arity.get(&target_fid)
                                && args.len() != *expected
                            {
                                push_diag(
                                    4003,
                                    "TypeError",
                                    format!(
                                        "{fname}() takes {expected} positional argument(s) but {} were given",
                                        args.len()
                                    ),
                                );
                            }
                        } else if let Some(bname) = load_global_name.get(callee)
                            && !env.written_globals.contains(bname)
                            && !env.has_dynamic_global_escape
                            && kw_names.is_empty()
                            && kw_vals.is_empty()
                        {
                            check_fixed_builtin_call(bname, args, get, &mut push_diag);
                        }
                    }
                    IrOp::LoadGlobal(name) if is_entry && env.is_closed_main => {
                        let definitely_deleted = entry_def_deleted.contains(&(bid, idx));
                        let never_defined = !env.written_globals.contains(name)
                            && !is_known_global_builtin_or_exc(name);
                        if definitely_deleted || never_defined {
                            push_diag(4006, "NameError", format!("name '{name}' is not defined"));
                        }
                    }
                    _ => {}
                }
            }
            block_line_out.insert(bid, cur_line);
        }
    }

    diags
}

fn check_getitem_static(
    obj: &AbstractVal,
    idx: &AbstractVal,
    push_diag: &mut impl FnMut(u16, &str, String),
) {
    let Some(ot) = obj.type_tag() else {
        return;
    };
    if !ot.is_subscriptable() {
        push_diag(
            4002,
            "TypeError",
            format!("'{}' object is not subscriptable", ot.py_name()),
        );
        return;
    }
    match (obj, idx) {
        (AbstractVal::Str(s), idx_av) if idx_av.as_int_or_bool().is_some() => {
            if let Some(i) = idx_av.as_int_or_bool()
                && let EvalOutcome::AlwaysRaises {
                    code,
                    exc_type,
                    msg,
                } = eval_str_getitem(s, i)
            {
                push_diag(code, exc_type, msg);
            }
        }
        (AbstractVal::Str(s), AbstractVal::Slice(st, sp, step)) => {
            if let EvalOutcome::AlwaysRaises {
                code,
                exc_type,
                msg,
            } = eval_str_slice(s, *st, *sp, *step)
            {
                push_diag(code, exc_type, msg);
            }
        }
        (AbstractVal::LiteralTuple(elems), idx_av) => {
            if let Some(i) = idx_av.as_int_or_bool() {
                let len = elems.len() as i64;
                let r = if i < 0 { len + i } else { i };
                if r < 0 || r >= len {
                    push_diag(4005, "IndexError", "tuple index out of range".to_owned());
                }
            }
        }
        (AbstractVal::LiteralList { elems, mutated }, idx_av) if !mutated => {
            if let Some(i) = idx_av.as_int_or_bool() {
                let len = elems.len() as i64;
                let r = if i < 0 { len + i } else { i };
                if r < 0 || r >= len {
                    push_diag(4005, "IndexError", "list index out of range".to_owned());
                }
            }
        }
        (
            AbstractVal::LiteralDict {
                entries,
                all_keys_const,
                mutated,
            },
            idx_av,
        ) if !mutated && *all_keys_const => {
            if let Some(ck) = idx_av.as_const_key()
                && !entries.iter().any(|(k, _)| *k == ck)
            {
                let key_repr = match ck {
                    super::ops::ConstKey::Int(k) => k.to_string(),
                    super::ops::ConstKey::Str(s) => format!("'{s}'"),
                    super::ops::ConstKey::None => "None".to_owned(),
                };
                push_diag(4005, "KeyError", key_repr);
            }
        }
        _ => {}
    }
}

fn check_fixed_builtin_call<'a>(
    bname: &str,
    args: &[ValueId],
    get: impl Fn(ValueId) -> &'a AbstractVal,
    push_diag: &mut impl FnMut(u16, &str, String),
) {
    if matches!(bname, "len" | "ord" | "chr" | "abs") && args.len() != 1 {
        push_diag(
            4003,
            "TypeError",
            format!(
                "{bname}() takes exactly one argument ({} given)",
                args.len()
            ),
        );
        return;
    }
    if bname == "len"
        && let Some(&arg0) = args.first()
        && let Some(t) = get(arg0).type_tag()
        && !t.is_sized()
    {
        push_diag(
            4002,
            "TypeError",
            format!("object of type '{}' has no len()", t.py_name()),
        );
    }
}

/// Computes blocks reachable from `BlockId(0)` while pruning branches with statically constant
/// `Bool` conditions (`if False:`).
fn compute_pruned_reachable_blocks(
    func: &IrFunction,
    vals: &FxHashMap<ValueId, AbstractVal>,
) -> FxHashSet<BlockId> {
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut work = vec![BlockId(0)];
    visited.insert(BlockId(0));

    while let Some(bid) = work.pop() {
        let Some(bb) = func.blocks.get(bid.index()) else {
            continue;
        };
        match bb.terminator {
            Terminator::Jump(t, _) => {
                if visited.insert(t) {
                    work.push(t);
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => {
                let const_cond = vals.get(&cond).and_then(eval_truthy);
                match const_cond {
                    Some(true) => {
                        if visited.insert(then_bb) {
                            work.push(then_bb);
                        }
                    }
                    Some(false) => {
                        if visited.insert(else_bb) {
                            work.push(else_bb);
                        }
                    }
                    None => {
                        if visited.insert(then_bb) {
                            work.push(then_bb);
                        }
                        if visited.insert(else_bb) {
                            work.push(else_bb);
                        }
                    }
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    visited
}

/// Identifies blocks that belong to exception-handling (`try/except`) dispatch paths.
fn compute_catch_handler_blocks(func: &IrFunction) -> FxHashSet<BlockId> {
    let mut direct_catch: FxHashSet<BlockId> = FxHashSet::default();
    for bb in &func.blocks {
        if bb.insts.iter().any(|i| {
            matches!(
                i.op,
                IrOp::GetExc | IrOp::ExcMatches(_, _) | IrOp::PushHandledExc(_) | IrOp::ClearExc
            )
        }) {
            direct_catch.insert(bb.id);
        }
    }
    // Include trivial trampoline blocks that jump unconditionally to a direct catch block.
    let mut catch = direct_catch;
    for _ in 0..4 {
        let before = catch.len();
        for bb in &func.blocks {
            if catch.contains(&bb.id) {
                continue;
            }
            if let Terminator::Jump(t, _) = bb.terminator
                && catch.contains(&t)
            {
                catch.insert(bb.id);
            }
        }
        if catch.len() == before {
            break;
        }
    }
    catch
}

/// Returns `true` iff an exception raised at `(bid, idx)` is dispatched to a `try/except` handler.
fn is_inst_exc_caught(
    func: &IrFunction,
    bid: BlockId,
    idx: usize,
    catch_bbs: &FxHashSet<BlockId>,
) -> bool {
    let bb = &func.blocks[bid.index()];
    // Look ahead in the same block for either a paired `CheckExc` or an inlined/merged `GetExc`
    // catch handler (which happens after `RaiseStatic` + `Jump(handler)` block merging).
    let mut check_val: Option<ValueId> = None;
    for inst in bb.insts.iter().skip(idx + 1) {
        if matches!(
            inst.op,
            IrOp::GetExc | IrOp::ExcMatches(_, _) | IrOp::PushHandledExc(_) | IrOp::ClearExc
        ) {
            return true;
        }
        if matches!(inst.op, IrOp::CheckExc) {
            check_val = Some(inst.result);
            break;
        }
        if !matches!(
            inst.op,
            IrOp::Copy(_)
                | IrOp::SetLine(_)
                | IrOp::ConstBool(_)
                | IrOp::ConstNone
                | IrOp::StoreLocal(_, _)
                | IrOp::LoadLocal(_)
        ) {
            break;
        }
    }
    match bb.terminator {
        Terminator::Branch { cond, then_bb, .. } => {
            if check_val == Some(cond) {
                return catch_bbs.contains(&then_bb);
            }
            if matches!(bb.insts[idx].op, IrOp::RaiseStatic { .. }) {
                return catch_bbs.contains(&then_bb);
            }
            false
        }
        Terminator::Jump(target, _) => {
            matches!(bb.insts[idx].op, IrOp::RaiseStatic { .. }) && catch_bbs.contains(&target)
        }
        _ => false,
    }
}

type EntryGlobalInfo = (
    FxHashMap<ValueId, ValueId>,
    FxHashSet<(BlockId, usize)>,
    FxHashMap<ValueId, String>,
);

/// Read-only `<module>` global value & deletion tracking so Tier 0/1 `--strict-types` resolves
/// `x = 5; y = "hello"; print(y + x)` and `x = 5; del x; print(x)` identically to Tier 2.
fn compute_entry_readonly_globals(module: &IrModule, env: &ModuleEnvAnalysis) -> EntryGlobalInfo {
    let mut aliases: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut def_deleted: FxHashSet<(BlockId, usize)> = FxHashSet::default();
    let mut name_of_load: FxHashMap<ValueId, String> = FxHashMap::default();

    if env.has_dynamic_global_escape {
        return (aliases, def_deleted, name_of_load);
    }
    let Some(entry_fn) = module.functions.get(module.entry.index()) else {
        return (aliases, def_deleted, name_of_load);
    };
    if entry_fn.blocks.is_empty() {
        return (aliases, def_deleted, name_of_load);
    }

    let has_any_class = module.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::MakeClass { .. }))
        })
    });
    let dom = DomTree::build(entry_fn);
    let bb_count = entry_fn.blocks.len();

    #[derive(Clone, Eq, PartialEq)]
    enum GlobalSlot {
        Bound(ValueId),
        Deleted,
    }

    let mut in_state: Vec<Option<FxHashMap<String, GlobalSlot>>> = vec![None; bb_count];
    let mut out_state: Vec<Option<FxHashMap<String, GlobalSlot>>> = vec![None; bb_count];

    for _round in 0..12 {
        let mut changed = false;
        for &bid in &dom.rpo {
            let bi = bid.index();
            let new_in = if bi == 0 {
                FxHashMap::default()
            } else {
                let preds = dom.preds.get(bi).map(Vec::as_slice).unwrap_or(&[]);
                let mut visited = preds
                    .iter()
                    .filter_map(|p| out_state.get(p.index()).and_then(|o| o.as_ref()));
                if let Some(first) = visited.next() {
                    let mut acc = first.clone();
                    for other in visited {
                        acc.retain(|k, v| other.get(k) == Some(v));
                    }
                    acc
                } else {
                    FxHashMap::default()
                }
            };
            let mut st = new_in.clone();
            for inst in &entry_fn.blocks[bi].insts {
                match &inst.op {
                    IrOp::StoreGlobal(k, v) => {
                        st.insert(k.clone(), GlobalSlot::Bound(*v));
                    }
                    IrOp::DelGlobal(k) => {
                        st.insert(k.clone(), GlobalSlot::Deleted);
                    }
                    IrOp::DynBinOp(_, _, _)
                    | IrOp::DynInplaceBinOp(_, _, _)
                    | IrOp::DynUnaryOp(_, _)
                    | IrOp::DynCmp(_, _, _)
                    | IrOp::DynTruthy(_)
                    | IrOp::FormatValue { .. }
                        if has_any_class =>
                    {
                        st.clear();
                    }
                    IrOp::CallDyn { .. }
                    | IrOp::CallDynEx { .. }
                    | IrOp::CallMethod { .. }
                    | IrOp::CallDirect { .. }
                    | IrOp::MakeClass { .. }
                    | IrOp::PrepareClass { .. }
                    | IrOp::ImportStar(_)
                    | IrOp::ImportModule(_)
                    | IrOp::SetItem(_, _, _)
                    | IrOp::SetAttr(_, _, _) => {
                        st.clear();
                    }
                    _ => {}
                }
            }
            if in_state[bi].as_ref() != Some(&new_in) {
                in_state[bi] = Some(new_in);
                changed = true;
            }
            if out_state[bi].as_ref() != Some(&st) {
                out_state[bi] = Some(st);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for &bid in &dom.rpo {
        let Some(mut st) = in_state[bid.index()].clone() else {
            continue;
        };
        for (idx, inst) in entry_fn.blocks[bid.index()].insts.iter().enumerate() {
            match &inst.op {
                IrOp::LoadGlobal(k) => {
                    name_of_load.insert(inst.result, k.clone());
                    match st.get(k) {
                        Some(GlobalSlot::Bound(v)) => {
                            aliases.insert(inst.result, *v);
                        }
                        Some(GlobalSlot::Deleted) => {
                            def_deleted.insert((bid, idx));
                        }
                        None => {}
                    }
                }
                IrOp::StoreGlobal(k, v) => {
                    st.insert(k.clone(), GlobalSlot::Bound(*v));
                }
                IrOp::DelGlobal(k) => {
                    st.insert(k.clone(), GlobalSlot::Deleted);
                }
                IrOp::DynBinOp(_, _, _)
                | IrOp::DynInplaceBinOp(_, _, _)
                | IrOp::DynUnaryOp(_, _)
                | IrOp::DynCmp(_, _, _)
                | IrOp::DynTruthy(_)
                | IrOp::FormatValue { .. }
                    if has_any_class =>
                {
                    st.clear();
                }
                IrOp::CallDyn { .. }
                | IrOp::CallDynEx { .. }
                | IrOp::CallMethod { .. }
                | IrOp::CallDirect { .. }
                | IrOp::MakeClass { .. }
                | IrOp::PrepareClass { .. }
                | IrOp::ImportStar(_)
                | IrOp::ImportModule(_)
                | IrOp::SetItem(_, _, _)
                | IrOp::SetAttr(_, _, _) => {
                    st.clear();
                }
                _ => {}
            }
        }
    }

    (aliases, def_deleted, name_of_load)
}

fn is_known_global_builtin_or_exc(name: &str) -> bool {
    is_python_builtin_name(name)
        || matches!(
            name,
            "True"
                | "False"
                | "None"
                | "Ellipsis"
                | "NotImplemented"
                | "__name__"
                | "__file__"
                | "__doc__"
                | "__package__"
                | "__spec__"
                | "__annotations__"
                | "__builtins__"
                | "__debug__"
                | "__loader__"
                | "__cached__"
                | "BaseException"
                | "BaseExceptionGroup"
                | "Exception"
                | "ExceptionGroup"
                | "ArithmeticError"
                | "AssertionError"
                | "AttributeError"
                | "BlockingIOError"
                | "BrokenPipeError"
                | "BufferError"
                | "BytesWarning"
                | "ChildProcessError"
                | "ConnectionAbortedError"
                | "ConnectionError"
                | "ConnectionRefusedError"
                | "ConnectionResetError"
                | "DeprecationWarning"
                | "EOFError"
                | "EncodingWarning"
                | "EnvironmentError"
                | "FileExistsError"
                | "FileNotFoundError"
                | "FloatingPointError"
                | "FutureWarning"
                | "GeneratorExit"
                | "IOError"
                | "ImportError"
                | "ImportWarning"
                | "IndentationError"
                | "IndexError"
                | "InterruptedError"
                | "IsADirectoryError"
                | "KeyError"
                | "KeyboardInterrupt"
                | "LookupError"
                | "MemoryError"
                | "ModuleNotFoundError"
                | "NameError"
                | "NotADirectoryError"
                | "NotImplementedError"
                | "OSError"
                | "OverflowError"
                | "PendingDeprecationWarning"
                | "PermissionError"
                | "ProcessLookupError"
                | "PythonFinalizationError"
                | "RecursionError"
                | "ReferenceError"
                | "ResourceWarning"
                | "RuntimeError"
                | "RuntimeWarning"
                | "StopAsyncIteration"
                | "StopIteration"
                | "SyntaxError"
                | "SyntaxWarning"
                | "SystemError"
                | "SystemExit"
                | "TabError"
                | "TimeoutError"
                | "TypeError"
                | "UnboundLocalError"
                | "UnicodeDecodeError"
                | "UnicodeEncodeError"
                | "UnicodeError"
                | "UnicodeTranslateError"
                | "UnicodeWarning"
                | "UserWarning"
                | "ValueError"
                | "Warning"
                | "ZeroDivisionError"
                | "exit"
                | "quit"
                | "copyright"
                | "credits"
                | "license"
        )
}
