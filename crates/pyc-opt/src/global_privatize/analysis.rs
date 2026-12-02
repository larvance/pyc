//! Whole-module global environment, epoch, and constant-global soundness analysis (`--fglobal-opt`).
//!
//! Computes exact conservative facts about an [`IrModule`]:
//! - `is_closed_main`: entry script is not an imported sub-module and never exposes or mutates
//!   its module namespace dynamically (`globals()`, `vars()`, `dir()`, `locals()` in `<module>`,
//!   `eval()`, `exec()`, `ImportStar`, or non-pure external module imports).
//! - `epoch_provably_zero`: proves that `pyc-rt`'s `GLOBAL_FN_EPOCH` watchpoint can never be
//!   bumped during execution of the module, allowing `CheckGlobalEpoch` to fold to `true`.
//! - `type_epoch_provably_zero`: proves `TYPE_EPOCH` can never be bumped (no class `SetAttr`/`DelAttr`).
//! - `const_readonly_globals`: top-level globals assigned a compile-time constant scalar/str/bytes
//!   exactly once in `<module>` strictly dominating every user-code call, never deleted or rebound.
//! - `single_def_funcs`: top-level `MakeFunc` bindings (both `def` and `f = lambda ...`) assigned
//!   at most once outside any loop.

use pyc_ir::{BlockId, FuncId, IrFunction, IrModule, IrOp, IrType, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::mem2reg::DomTree;

/// Compile-time constant value stored into a read-only module global.
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum ConstGlobalVal {
    Int(i64),
    FloatBits(u64),
    Bool(bool),
    None,
    Str(String),
    Bytes(Vec<u8>),
}

/// Whole-module global namespace and epoch soundness facts.
#[derive(Clone, Debug, Default)]
pub struct ModuleEnvAnalysis {
    /// True iff `<module>` is a closed standalone entry script whose global dictionary cannot
    /// escape to external importers, `globals()`, `eval()`, `exec()`, or arbitrary modules.
    pub is_closed_main: bool,
    /// True iff `pyc_rt`'s `GLOBAL_FN_EPOCH` is mathematically guaranteed to stay `0`.
    pub epoch_provably_zero: bool,
    /// True iff `pyc_rt`'s `TYPE_EPOCH` is mathematically guaranteed to stay `0`.
    pub type_epoch_provably_zero: bool,
    /// True if any function uses `globals`/`vars`/`dir`/`eval`/`exec`/`ImportStar`/non-pure import.
    pub has_dynamic_global_escape: bool,
    /// Read-only constant globals guaranteed defined before any user function executes.
    pub const_readonly_globals: FxHashMap<String, ConstGlobalVal>,
    /// Global names that are written (`StoreGlobal`) anywhere in the module.
    pub written_globals: FxHashSet<String>,
    /// Global names that are deleted (`DelGlobal`) anywhere in the module.
    pub deleted_globals: FxHashSet<String>,
    /// Per-function summary: `true` if calling `FuncId` may mutate or delete any module global.
    pub fn_may_mutate_globals: Vec<bool>,
}

/// Pure standard-library modules whose `import <name>` cannot inspect or mutate `__main__`.
pub(crate) fn is_pure_stdlib_module(name: &str) -> bool {
    matches!(
        name,
        "math"
            | "cmath"
            | "operator"
            | "functools"
            | "itertools"
            | "collections"
            | "heapq"
            | "bisect"
            | "string"
            | "re"
            | "json"
            | "numbers"
            | "decimal"
            | "fractions"
            | "statistics"
            | "typing"
            | "dataclasses"
            | "enum"
            | "abc"
    )
}

/// Built-in names that expose or dynamically mutate module globals / frames when loaded.
pub(crate) fn is_global_escape_builtin(name: &str, in_entry_module: bool) -> bool {
    matches!(
        name,
        "eval" | "exec" | "globals" | "vars" | "dir" | "compile" | "__import__" | "breakpoint"
    ) || (in_entry_module && name == "locals")
}

/// Built-in names checked for shadowing (preventing `epoch_provably_zero` if assigned globally).
pub(crate) fn is_python_builtin_name(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "aiter"
            | "all"
            | "anext"
            | "any"
            | "ascii"
            | "bin"
            | "bool"
            | "breakpoint"
            | "bytearray"
            | "bytes"
            | "callable"
            | "chr"
            | "classmethod"
            | "compile"
            | "complex"
            | "delattr"
            | "dict"
            | "dir"
            | "divmod"
            | "enumerate"
            | "eval"
            | "exec"
            | "filter"
            | "float"
            | "format"
            | "frozenset"
            | "getattr"
            | "globals"
            | "hasattr"
            | "hash"
            | "help"
            | "hex"
            | "id"
            | "input"
            | "int"
            | "isinstance"
            | "issubclass"
            | "iter"
            | "len"
            | "list"
            | "locals"
            | "map"
            | "max"
            | "memoryview"
            | "min"
            | "next"
            | "object"
            | "oct"
            | "open"
            | "ord"
            | "pow"
            | "print"
            | "property"
            | "range"
            | "repr"
            | "reversed"
            | "round"
            | "set"
            | "setattr"
            | "slice"
            | "sorted"
            | "staticmethod"
            | "str"
            | "sum"
            | "super"
            | "tuple"
            | "type"
            | "vars"
            | "zip"
            | "__import__"
    )
}

/// Analyzes `module` to compute whole-module global environment and epoch invariants.
pub fn analyze_module_env(module: &IrModule) -> ModuleEnvAnalysis {
    let mut env = ModuleEnvAnalysis {
        fn_may_mutate_globals: vec![false; module.functions.len()],
        ..ModuleEnvAnalysis::default()
    };

    let entry_idx = module.entry.index();
    let mut has_any_import = false;
    let mut has_any_setattr_or_delattr = false;
    let mut has_non_self_setattr_or_delattr = false;
    let mut has_setattr_builtin_load = false;
    let mut has_shadowed_builtin = false;

    // Count global stores per name across all functions to detect multi-def or in-loop stores.
    let mut store_count: FxHashMap<String, usize> = FxHashMap::default();
    let mut store_in_non_entry: FxHashSet<String> = FxHashSet::default();
    let mut store_in_entry_loop: FxHashSet<String> = FxHashSet::default();
    let mut non_primitive_store: FxHashSet<String> = FxHashSet::default();

    // Compute loop membership in `<module>` once.
    let entry_loop_bbs: FxHashSet<BlockId> = module
        .functions
        .get(entry_idx)
        .filter(|f| !f.blocks.is_empty())
        .map(|f| {
            let dom = DomTree::build(f);
            let mut set = FxHashSet::default();
            for (_, bbs) in super::find_natural_loops(f, &dom) {
                set.extend(bbs);
            }
            set
        })
        .unwrap_or_default();

    let has_any_class = module.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::MakeClass { .. }))
        })
    });

    for (fi, func) in module.functions.iter().enumerate() {
        let is_entry = fi == entry_idx;
        if func.frame_layout.is_some() {
            env.has_dynamic_global_escape = true;
        }
        // Build quick value -> op map for this function to classify StoreGlobal RHS and SetAttr target.
        let mut def_op: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
        for bb in &func.blocks {
            for inst in &bb.insts {
                def_op.insert(inst.result, &inst.op);
            }
        }
        let self_param_local: Option<u32> = if !is_entry
            && func
                .locals
                .first()
                .is_some_and(|l| l.is_param && l.name == "self")
        {
            Some(0)
        } else {
            None
        };

        for bb in &func.blocks {
            let in_entry_loop = is_entry && entry_loop_bbs.contains(&bb.id);
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::ImportStar(_) => {
                        env.has_dynamic_global_escape = true;
                        has_any_import = true;
                    }
                    IrOp::ImportModule(m) => {
                        has_any_import = true;
                        if !is_pure_stdlib_module(m) {
                            env.has_dynamic_global_escape = true;
                        }
                    }
                    IrOp::LoadGlobal(name) => {
                        if is_global_escape_builtin(name, is_entry) {
                            env.has_dynamic_global_escape = true;
                        }
                        if matches!(name.as_str(), "setattr" | "delattr") {
                            has_setattr_builtin_load = true;
                        }
                    }
                    IrOp::StoreGlobal(name, val) => {
                        env.written_globals.insert(name.clone());
                        *store_count.entry(name.clone()).or_insert(0) += 1;
                        if !is_entry {
                            store_in_non_entry.insert(name.clone());
                        }
                        if in_entry_loop {
                            store_in_entry_loop.insert(name.clone());
                        }
                        if is_python_builtin_name(name) {
                            has_shadowed_builtin = true;
                        }
                        if !is_non_callable_val(*val, &def_op, !has_any_class, 0) {
                            non_primitive_store.insert(name.clone());
                        }
                    }
                    IrOp::DelGlobal(name) => {
                        env.deleted_globals.insert(name.clone());
                    }
                    IrOp::SetAttr(obj, _, _) => {
                        has_any_setattr_or_delattr = true;
                        let on_self = self_param_local
                            .is_some_and(|sid| is_load_of_local(*obj, sid, &def_op));
                        if !on_self {
                            has_non_self_setattr_or_delattr = true;
                        }
                    }
                    IrOp::DelAttr(_, _) => {
                        has_any_setattr_or_delattr = true;
                        has_non_self_setattr_or_delattr = true;
                    }
                    _ => {}
                }
            }
        }
    }

    env.is_closed_main = !module.is_sub_module
        && !module.uses_tracing
        && !module.trace_enabled
        && !module.uses_frame_introspection
        && !env.has_dynamic_global_escape;

    // A global can cause `bump_global_fn_epoch()` on `StoreGlobal` only if an already-present
    // callable global is overwritten (i.e. stored > 1 time, stored in a loop, or stored inside a
    // non-entry function that may be called repeatedly) while its stored value might be callable.
    let any_callable_overwrite_risk = non_primitive_store.iter().any(|name| {
        store_count.get(name).copied().unwrap_or(0) > 1
            || store_in_non_entry.contains(name)
            || store_in_entry_loop.contains(name)
    });

    env.epoch_provably_zero = env.is_closed_main
        && env.deleted_globals.is_empty()
        && !has_shadowed_builtin
        && !any_callable_overwrite_risk
        && !(has_any_import && has_any_setattr_or_delattr)
        && !has_setattr_builtin_load;

    env.type_epoch_provably_zero = env.epoch_provably_zero && !has_non_self_setattr_or_delattr;

    // Compute per-function transitive `fn_may_mutate_globals`.
    compute_fn_global_mutation(module, &mut env);

    // Discover single-def read-only constant globals in `<module>` that strictly dominate every
    // user-code call site in `<module>`.
    if env.is_closed_main
        && let Some(entry_fn) = module.functions.get(entry_idx)
        && !entry_fn.blocks.is_empty()
    {
        collect_const_readonly_globals(
            entry_fn,
            &store_count,
            &store_in_non_entry,
            &store_in_entry_loop,
            &env.deleted_globals,
            &mut env.const_readonly_globals,
        );
    }

    env
}

fn is_load_of_local(mut v: ValueId, target_loc: u32, def_op: &FxHashMap<ValueId, &IrOp>) -> bool {
    for _ in 0..4 {
        match def_op.get(&v).copied() {
            Some(IrOp::LoadLocal(l)) => return l.0 == target_loc,
            Some(IrOp::Copy(s)) => v = *s,
            _ => return false,
        }
    }
    false
}

/// Returns `true` if `v` is provably a non-callable Python object (so overwriting a global
/// holding `v` can never trip `is_callable_obj(rt, prev)` in `store_global_name`).
fn is_non_callable_val(
    v: ValueId,
    def_op: &FxHashMap<ValueId, &IrOp>,
    no_user_classes: bool,
    depth: u8,
) -> bool {
    if depth > 4 {
        return false;
    }
    match def_op.get(&v).copied() {
        Some(IrOp::Copy(s)) => is_non_callable_val(*s, def_op, no_user_classes, depth + 1),
        Some(IrOp::UnpackGet(seq, _)) => match def_op.get(seq).copied() {
            Some(IrOp::MakeTuple(elems) | IrOp::MakeList(elems)) => elems
                .iter()
                .all(|e| is_non_callable_val(*e, def_op, no_user_classes, depth + 1)),
            _ => false,
        },
        Some(
            IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::ConstNone
            | IrOp::ConstBigInt(_)
            | IrOp::ConstStr(_)
            | IrOp::ConstBytes(_)
            | IrOp::ConstComplex(_)
            | IrOp::BoxInt(_)
            | IrOp::BoxFloat(_)
            | IrOp::BoxBool(_)
            | IrOp::IntAdd(_, _)
            | IrOp::IntSub(_, _)
            | IrOp::IntMul(_, _)
            | IrOp::IntFloorDiv(_, _)
            | IrOp::IntMod(_, _)
            | IrOp::CheckedIntAdd(_, _)
            | IrOp::CheckedIntSub(_, _)
            | IrOp::CheckedIntMul(_, _)
            | IrOp::FloatAdd(_, _)
            | IrOp::FloatSub(_, _)
            | IrOp::FloatMul(_, _)
            | IrOp::FloatDiv(_, _)
            | IrOp::MakeList(_)
            | IrOp::MakeTuple(_)
            | IrOp::MakeSet(_)
            | IrOp::MakeDict(_)
            | IrOp::MakeSlice(_, _, _)
            | IrOp::UnpackSlice(_, _, _)
            | IrOp::StrConcat(_)
            | IrOp::FormatValue { .. }
            | IrOp::FastLen(_)
            | IrOp::FastOrd(_)
            | IrOp::FastChr(_)
            | IrOp::SeqLen(_)
            | IrOp::IsSequence(_)
            | IrOp::IsMapping(_)
            | IrOp::IsInstanceBuiltin(_, _),
        ) => true,
        Some(
            IrOp::DynBinOp(_, _, _)
            | IrOp::DynInplaceBinOp(_, _, _)
            | IrOp::DynUnaryOp(_, _)
            | IrOp::DynCmp(_, _, _)
            | IrOp::DynTruthy(_),
        ) if no_user_classes => true,
        _ => false,
    }
}

fn compute_fn_global_mutation(module: &IrModule, env: &mut ModuleEnvAnalysis) {
    let n = module.functions.len();
    let mut direct_edges: Vec<Vec<FuncId>> = vec![Vec::new(); n];

    for (fi, func) in module.functions.iter().enumerate() {
        let mut mutates = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::StoreGlobal(_, _)
                    | IrOp::DelGlobal(_)
                    | IrOp::ImportStar(_)
                    | IrOp::CallDyn { .. }
                    | IrOp::CallDynEx { .. }
                    | IrOp::CallMethod { .. }
                    | IrOp::PrepareClass { .. }
                    | IrOp::MakeClass { .. }
                    | IrOp::GetAttr(_, _)
                    | IrOp::SetAttr(_, _, _)
                    | IrOp::DelAttr(_, _)
                    | IrOp::GetItem(_, _)
                    | IrOp::SetItem(_, _, _)
                    | IrOp::DelItem(_, _)
                    | IrOp::GetIter(_)
                    | IrOp::IterNext(_)
                    | IrOp::DynBinOp(_, _, _)
                    | IrOp::DynInplaceBinOp(_, _, _)
                    | IrOp::DynUnaryOp(_, _)
                    | IrOp::DynCmp(_, _, _)
                    | IrOp::DynTruthy(_)
                    | IrOp::FormatValue { .. }
                    | IrOp::SubIterSend(_, _)
                    | IrOp::GetAwaitable(_)
                    | IrOp::GenSuspend { .. }
                    | IrOp::SumAddDyn(_, _) => {
                        // Conservative: any dynamic hook or global write may mutate globals.
                        if !matches!(inst.op, IrOp::DynBinOp(_, _, _) | IrOp::DynCmp(_, _, _))
                            || !func.is_pure
                        {
                            mutates = true;
                        }
                    }
                    IrOp::ImportModule(m) if !is_pure_stdlib_module(m) => {
                        mutates = true;
                    }
                    IrOp::CallDirect { func: callee, .. } => {
                        direct_edges[fi].push(*callee);
                    }
                    _ => {}
                }
            }
        }
        env.fn_may_mutate_globals[fi] = mutates;
    }

    // Propagate along CallDirect edges to fixpoint.
    for _ in 0..n.min(32) {
        let mut changed = false;
        for (fi, callees) in direct_edges.iter().enumerate() {
            if env.fn_may_mutate_globals[fi] {
                continue;
            }
            for &callee in callees {
                if env
                    .fn_may_mutate_globals
                    .get(callee.index())
                    .copied()
                    .unwrap_or(true)
                {
                    env.fn_may_mutate_globals[fi] = true;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

fn extract_const_global_val(
    mut v: ValueId,
    def_op: &FxHashMap<ValueId, &IrOp>,
) -> Option<ConstGlobalVal> {
    for _ in 0..6 {
        match def_op.get(&v).copied()? {
            IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::BoxFloat(s) | IrOp::BoxBool(s) => v = *s,
            IrOp::ConstInt(k) => return Some(ConstGlobalVal::Int(*k)),
            IrOp::ConstFloat(f) => return Some(ConstGlobalVal::FloatBits(f.to_bits())),
            IrOp::ConstBool(b) => return Some(ConstGlobalVal::Bool(*b)),
            IrOp::ConstNone => return Some(ConstGlobalVal::None),
            IrOp::ConstStr(s) => return Some(ConstGlobalVal::Str(s.clone())),
            IrOp::ConstBytes(b) => return Some(ConstGlobalVal::Bytes(b.clone())),
            _ => return None,
        }
    }
    None
}

fn collect_const_readonly_globals(
    entry_fn: &IrFunction,
    store_count: &FxHashMap<String, usize>,
    store_in_non_entry: &FxHashSet<String>,
    store_in_entry_loop: &FxHashSet<String>,
    deleted_globals: &FxHashSet<String>,
    out: &mut FxHashMap<String, ConstGlobalVal>,
) {
    let dom = DomTree::build(entry_fn);
    let mut def_op: FxHashMap<ValueId, &IrOp> = FxHashMap::default();
    let mut def_ty: FxHashMap<ValueId, IrType> = FxHashMap::default();
    for bb in &entry_fn.blocks {
        for &(pv, pt) in &bb.params {
            def_ty.insert(pv, pt);
        }
        for inst in &bb.insts {
            def_op.insert(inst.result, &inst.op);
            def_ty.insert(inst.result, inst.ty);
        }
    }

    // Collect every instruction position in `<module>` that could invoke any user function.
    let mut user_call_sites: Vec<(BlockId, usize)> = Vec::new();
    let mut candidate_stores: Vec<(String, ConstGlobalVal, BlockId, usize)> = Vec::new();

    for bb in &entry_fn.blocks {
        for (idx, inst) in bb.insts.iter().enumerate() {
            match &inst.op {
                IrOp::StoreGlobal(name, val) => {
                    if store_count.get(name).copied() == Some(1)
                        && !store_in_non_entry.contains(name)
                        && !store_in_entry_loop.contains(name)
                        && !deleted_globals.contains(name)
                        && let Some(cval) = extract_const_global_val(*val, &def_op)
                    {
                        candidate_stores.push((name.clone(), cval, bb.id, idx));
                    }
                }
                IrOp::CallDirect { .. }
                | IrOp::CallDyn { .. }
                | IrOp::CallDynEx { .. }
                | IrOp::CallMethod { .. }
                | IrOp::PrepareClass { .. }
                | IrOp::MakeClass { .. }
                | IrOp::GetAttr(_, _)
                | IrOp::SetAttr(_, _, _)
                | IrOp::DelAttr(_, _)
                | IrOp::GetItem(_, _)
                | IrOp::SetItem(_, _, _)
                | IrOp::DelItem(_, _)
                | IrOp::GetIter(_)
                | IrOp::IterNext(_)
                | IrOp::FastPrint(_)
                | IrOp::DynBinOp(_, _, _)
                | IrOp::DynInplaceBinOp(_, _, _)
                | IrOp::DynUnaryOp(_, _)
                | IrOp::DynCmp(_, _, _)
                | IrOp::DynTruthy(_)
                | IrOp::FormatValue { .. } => {
                    user_call_sites.push((bb.id, idx));
                }
                _ => {}
            }
        }
    }

    for (name, cval, store_bb, store_idx) in candidate_stores {
        // Soundness: every potential user-code execution in `<module>` must be strictly dominated
        // by this `StoreGlobal(name, cval)`, guaranteeing no function can ever observe `NameError`.
        let dominates_all_calls = user_call_sites.iter().all(|&(cbb, cidx)| {
            if cbb == store_bb {
                store_idx < cidx
            } else {
                dom.dominates(store_bb, cbb)
            }
        });
        if dominates_all_calls {
            out.insert(name, cval);
        }
    }
}
