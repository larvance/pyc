//! Discovery of simple fixed-layout value classes and inlinable value-class methods.

use pyc_ir::{BlockId, FuncId, IrFunction, IrModule, IrOp, LocalId, Terminator, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

use super::ValueClass;

/// Analyzes `module` to find top-level pure value classes with a simple `self.f = arg` `__init__`.
pub(super) fn discover_value_classes(module: &IrModule) -> FxHashMap<String, ValueClass> {
    let mut out = FxHashMap::default();
    let entry = &module.functions[module.entry.index()];

    // Track `body_dict -> class_body_fn`, `MakeClass -> (name, body_dict)`, and single StoreGlobal.
    let mut dict_body_fn: FxHashMap<ValueId, FuncId> = FxHashMap::default();
    let mut class_defs: FxHashMap<ValueId, (String, ValueId)> = FxHashMap::default();
    let mut global_stores: FxHashMap<String, u32> = FxHashMap::default();
    let mut global_class_val: FxHashMap<String, ValueId> = FxHashMap::default();

    for bb in &entry.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::CallDirect { func, args } if args.len() == 1 => {
                    dict_body_fn.insert(args[0], *func);
                }
                IrOp::MakeClass {
                    name, bases, dict, ..
                } if bases.is_empty() => {
                    class_defs.insert(inst.result, (name.clone(), *dict));
                }
                IrOp::StoreGlobal(gname, val) => {
                    *global_stores.entry(gname.clone()).or_insert(0) += 1;
                    if class_defs.contains_key(val) {
                        global_class_val.insert(gname.clone(), *val);
                    }
                }
                _ => {}
            }
        }
    }

    for (cls_name, cls_val) in global_class_val {
        if global_stores.get(&cls_name).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some((_, body_dict)) = class_defs.get(&cls_val) else {
            continue;
        };
        let Some(&body_fn_id) = dict_body_fn.get(body_dict) else {
            continue;
        };
        let body_fn = &module.functions[body_fn_id.index()];

        let mut str_consts: FxHashMap<ValueId, String> = FxHashMap::default();
        let mut func_vals: FxHashMap<ValueId, FuncId> = FxHashMap::default();
        let mut method_map: FxHashMap<String, FuncId> = FxHashMap::default();
        let mut has_disqualifying_hook = false;

        for bb in &body_fn.blocks {
            for inst in &bb.insts {
                match &inst.op {
                    IrOp::ConstStr(s) => {
                        str_consts.insert(inst.result, s.clone());
                    }
                    IrOp::MakeFunc {
                        func,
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
                        func_vals.insert(inst.result, *func);
                    }
                    IrOp::SetItem(d, k, v) | IrOp::DictSet(d, k, v) => {
                        let _ = d;
                        if let Some(mname) = str_consts.get(k) {
                            if matches!(
                                mname.as_str(),
                                "__new__"
                                    | "__getattribute__"
                                    | "__getattr__"
                                    | "__setattr__"
                                    | "__delattr__"
                                    | "__del__"
                            ) {
                                has_disqualifying_hook = true;
                            }
                            if let Some(&fid) = func_vals.get(v) {
                                method_map.insert(mname.clone(), fid);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if has_disqualifying_hook {
            continue;
        }
        let Some(&init_fid) = method_map.get("__init__") else {
            continue;
        };
        let Some(fields) = parse_simple_init(&module.functions[init_fid.index()]) else {
            continue;
        };
        if fields.is_empty() || fields.len() > 8 {
            continue;
        }

        let mut pure_methods = FxHashMap::default();
        for (mname, fid) in method_map {
            if mname == "__init__" {
                continue;
            }
            let mf = &module.functions[fid.index()];
            if is_inlinable_value_method(mf) {
                pure_methods.insert(mname, fid);
            }
        }

        out.insert(
            cls_name,
            ValueClass {
                fields,
                methods: pure_methods,
                method_ret_cls: FxHashMap::default(),
            },
        );
    }

    // Populate `method_ret_cls` for methods that always return a direct `ValueClass` constructor!
    let known_arities: FxHashMap<String, usize> = out
        .iter()
        .map(|(k, v)| (k.clone(), v.fields.len()))
        .collect();
    for vc in out.values_mut() {
        let mut ret_map = FxHashMap::default();
        for (mname, &fid) in &vc.methods {
            if let Some(ret_cls) =
                infer_method_return_class(&module.functions[fid.index()], &known_arities)
            {
                ret_map.insert(mname.clone(), ret_cls);
            }
        }
        vc.method_ret_cls = ret_map;
    }

    out
}

/// Checks if every non-unwind `Return(v)` in `mf` directly returns a freshly constructed `ValueClass`.
fn infer_method_return_class(
    mf: &IrFunction,
    known_arities: &FxHashMap<String, usize>,
) -> Option<String> {
    let mut global_cls: FxHashMap<ValueId, String> = FxHashMap::default();
    let mut ctor_cls: FxHashMap<ValueId, String> = FxHashMap::default();
    for bb in &mf.blocks {
        for inst in &bb.insts {
            match &inst.op {
                IrOp::LoadGlobal(g) if known_arities.contains_key(g) => {
                    global_cls.insert(inst.result, g.clone());
                }
                IrOp::CallDyn {
                    callee,
                    args,
                    kw_names,
                    ..
                } if kw_names.is_empty() => {
                    if let Some(cname) = global_cls.get(callee)
                        && known_arities.get(cname).copied() == Some(args.len())
                    {
                        ctor_cls.insert(inst.result, cname.clone());
                    }
                }
                IrOp::Copy(src) => {
                    if let Some(c) = ctor_cls.get(src).cloned() {
                        ctor_cls.insert(inst.result, c);
                    }
                }
                _ => {}
            }
        }
    }
    let mut ret_cls: Option<String> = None;
    for bb in &mf.blocks {
        if bb.id == BlockId(1) {
            continue;
        }
        if let Terminator::Return(rv) = bb.terminator {
            let c = ctor_cls.get(&rv)?;
            match &ret_cls {
                None => ret_cls = Some(c.clone()),
                Some(prev) if prev == c => {}
                Some(_) => return None,
            }
        }
    }
    ret_cls
}

/// Checks that `__init__(self, p1, ..., pK)` simply assigns `self.<f_i> = p_i` (in order `1..=K`).
fn parse_simple_init(init_fn: &IrFunction) -> Option<Vec<String>> {
    let arity = init_fn.param_types.len();
    if arity < 2 || init_fn.blocks.is_empty() {
        return None;
    }
    let mut param_of_val: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut param_of_loc: FxHashMap<LocalId, u32> = FxHashMap::default();
    let mut field_for_param: Vec<Option<String>> = vec![None; arity - 1];

    // Walk reachable blocks starting at entry (skipping unwind trampoline `BlockId(1)`).
    let mut visited = FxHashSet::default();
    let mut stack = vec![BlockId(0)];
    while let Some(bid) = stack.pop() {
        if !visited.insert(bid) {
            continue;
        }
        let bb = &init_fn.blocks[bid.index()];
        for inst in &bb.insts {
            match &inst.op {
                IrOp::Param(idx) => {
                    param_of_val.insert(inst.result, *idx);
                }
                IrOp::Copy(v) => {
                    if let Some(&p) = param_of_val.get(v) {
                        param_of_val.insert(inst.result, p);
                    }
                }
                IrOp::StoreLocal(loc, v) => {
                    if let Some(&p) = param_of_val.get(v) {
                        param_of_loc.insert(*loc, p);
                    } else {
                        return None;
                    }
                }
                IrOp::LoadLocal(loc) => {
                    if let Some(&p) = param_of_loc.get(loc) {
                        param_of_val.insert(inst.result, p);
                    }
                }
                IrOp::SetAttr(obj, fname, val) => {
                    if param_of_val.get(obj).copied() != Some(0) {
                        return None;
                    }
                    let p_idx = param_of_val.get(val).copied()?;
                    if p_idx == 0 || (p_idx as usize) >= arity {
                        return None;
                    }
                    let slot = (p_idx - 1) as usize;
                    if field_for_param[slot].is_some() {
                        return None;
                    }
                    field_for_param[slot] = Some(fname.clone());
                }
                IrOp::CheckExc | IrOp::SetLine(_) | IrOp::ConstNone => {}
                _ => return None,
            }
        }
        match bb.terminator {
            Terminator::Jump(t, _) => stack.push(t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                // Only allow exception-check branches whose `then_bb` is the unwind block (`BlockId(1)`).
                if then_bb == BlockId(1) {
                    stack.push(else_bb);
                } else {
                    return None;
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    let mut fields = Vec::with_capacity(arity - 1);
    let mut seen = FxHashSet::default();
    for f in field_for_param {
        let name = f?;
        if !seen.insert(name.clone()) {
            return None;
        }
        fields.push(name);
    }
    Some(fields)
}

pub(super) fn is_inlinable_value_method(mf: &IrFunction) -> bool {
    if mf.param_types.is_empty()
        || mf.free_var_count != 0
        || mf.has_vararg
        || mf.has_kwarg
        || mf.kwonly_count != 0
        || mf.blocks.is_empty()
        || mf.blocks.len() > 48
    {
        return false;
    }
    let mut count = 0usize;
    for bb in &mf.blocks {
        for inst in &bb.insts {
            count += 1;
            if count > 120 {
                return false;
            }
            if matches!(
                inst.op,
                IrOp::MakeGenerator { .. }
                    | IrOp::GenSuspend { .. }
                    | IrOp::GenGetState(_)
                    | IrOp::Raise(_)
                    | IrOp::RaiseFrom(_, _)
                    | IrOp::PushHandledExc(_)
                    | IrOp::PopHandledExc
                    | IrOp::FrameSetLocal(_, _)
                    | IrOp::AssertFail(_)
                    | IrOp::StoreGlobal(_, _)
                    | IrOp::DelGlobal(_)
            ) {
                return false;
            }
        }
    }
    true
}
