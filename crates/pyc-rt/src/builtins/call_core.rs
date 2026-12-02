//! Iteration, attribute/introspection, descriptor, object/type, asyncio, and eval/exec built-ins.

#[allow(unused_imports)]
use super::*;

pub(super) fn call_builtin_core(id: BuiltinId, args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    match id {
        BuiltinId::Enumerate => {
            let Some(&src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "enumerate() missing iterable");
            };
            let start = args
                .get(1)
                .and_then(|&v| crate::heap::as_i64(v))
                .or_else(|| {
                    kw.iter()
                        .find(|(k, _)| k == "start")
                        .and_then(|(_, v)| crate::heap::as_i64(*v))
                })
                .unwrap_or(0);
            let inner = ops::py_get_iter(src);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let Some(iid) = inner.as_obj() else {
                return PyVal::NONE;
            };
            crate::heap::alloc(PyObject::Iterator(PyIter::Enumerate {
                inner: iid,
                count: start,
            }))
        }
        BuiltinId::Zip => {
            let mut inners = Vec::with_capacity(args.len());
            for &a in args {
                let it = ops::py_get_iter(a);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(id) = it.as_obj() {
                    inners.push(id);
                }
            }
            crate::heap::alloc(PyObject::Iterator(PyIter::Zip { inners }))
        }
        BuiltinId::Sorted => {
            let Some(&src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "sorted() missing iterable");
            };
            let key_fn = kw.iter().find(|(k, _)| k == "key").map(|(_, v)| *v);
            let reverse = kw
                .iter()
                .find(|(k, _)| k == "reverse")
                .is_some_and(|(_, v)| ops::py_truthy(*v));
            let items = ops::collect_iterable(src);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let sorted = sort_py_items(items, key_fn, reverse);
            crate::heap::make_list(sorted)
        }
        BuiltinId::Reversed => {
            let Some(&src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "reversed() missing sequence");
            };
            let dunder = (|| {
                if let Some(oid) = src.as_obj()
                    && let Some(PyObject::Instance(inst)) = &crate::arena::snap(oid)
                {
                    return crate::heap::class_lookup_arena(inst.class, "__reversed__");
                }
                None
            })();
            if let Some(m) = dunder {
                return ops::call_value(m, &[src], &[]);
            }
            let dict_rev = (|| {
                let oid = src.as_obj()?;
                let (did, kind) = match &crate::arena::snap(oid) {
                    Some(PyObject::Dict(_)) => (oid, DictViewKind::Keys),
                    Some(PyObject::DictView { dict_id, kind }) => (*dict_id, *kind),
                    _ => return None,
                };
                let (len, sv) = match &crate::arena::snap(did) {
                    Some(PyObject::Dict(d)) => (d.entries.len(), d.size_version),
                    _ => return None,
                };
                Some(crate::heap::alloc(PyObject::Iterator(PyIter::DictIter {
                    dict_id: did,
                    next_idx: len,
                    kind,
                    expected_size_version: sv,
                    reverse: true,
                })))
            })();
            if let Some(it) = dict_rev {
                return it;
            }
            let mut items = ops::collect_iterable(src);
            items.reverse();
            crate::heap::alloc(PyObject::Iterator(PyIter::Seq { items, pos: 0 }))
        }
        BuiltinId::Any => {
            let Some(&src) = args.first() else {
                return PyVal::FALSE;
            };
            let it = ops::py_get_iter(src);
            loop {
                let v = ops::py_iter_next(it);
                if ops::has_exc() || v.is_stop_iter() {
                    return PyVal::FALSE;
                }
                if ops::py_truthy(v) {
                    return PyVal::TRUE;
                }
            }
        }
        BuiltinId::All => {
            let Some(&src) = args.first() else {
                return PyVal::TRUE;
            };
            let it = ops::py_get_iter(src);
            loop {
                let v = ops::py_iter_next(it);
                if ops::has_exc() || v.is_stop_iter() {
                    return PyVal::TRUE;
                }
                if !ops::py_truthy(v) {
                    return PyVal::FALSE;
                }
            }
        }
        BuiltinId::Map => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "map() requires at least 2 args");
            }
            let func = args[0];
            let mut inners = Vec::with_capacity(args.len() - 1);
            for &a in &args[1..] {
                let it = ops::py_get_iter(a);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(id) = it.as_obj() {
                    inners.push(id);
                }
            }
            crate::heap::alloc(PyObject::Iterator(PyIter::Map { func, inners }))
        }
        BuiltinId::Filter => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "filter() requires 2 args");
            }
            let func = if args[0].is_none() {
                None
            } else {
                Some(args[0])
            };
            let it = ops::py_get_iter(args[1]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let Some(inner) = it.as_obj() else {
                return PyVal::NONE;
            };
            crate::heap::alloc(PyObject::Iterator(PyIter::Filter { func, inner }))
        }
        BuiltinId::Pow => {
            if args.len() == 2 {
                ops::py_binop(ops::BINOP_POW, args[0], args[1])
            } else if args.len() == 3 {
                (|| {
                    let (Some(a), Some(b), Some(m)) = (
                        crate::heap::as_bigint(args[0]),
                        crate::heap::as_bigint(args[1]),
                        crate::heap::as_bigint(args[2]),
                    ) else {
                        return crate::heap::raise_msg("TypeError", "pow() 3-arg requires ints");
                    };
                    if m.is_zero() {
                        return crate::heap::raise_msg(
                            "ValueError",
                            "pow() 3rd argument cannot be 0",
                        );
                    }
                    crate::heap::make_bigint(a.modpow(&b, &m))
                })()
            } else {
                crate::heap::raise_msg("TypeError", "pow() expected 2 or 3 args")
            }
        }
        BuiltinId::DivMod => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "divmod() expected 2 args");
            }
            let q = ops::py_binop(ops::BINOP_FLOORDIV, args[0], args[1]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let r = ops::py_binop(ops::BINOP_MOD, args[0], args[1]);
            crate::heap::alloc(PyObject::Tuple(vec![q, r]))
        }
        BuiltinId::Round => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "round() missing argument");
            };
            let ndigits = args
                .get(1)
                .filter(|v| !v.is_none())
                .and_then(|&d| crate::heap::as_i64(d));
            let Some(f) = crate::heap::as_f64(v) else {
                return crate::heap::raise_msg("TypeError", "round() requires number");
            };
            if let Some(nd) = ndigits {
                let scale = 10f64.powi(nd as i32);
                let r = (f * scale).round_ties_even() / scale;
                if v.is_float() {
                    PyVal::from_float(r)
                } else {
                    crate::heap::make_int(r as i64)
                }
            } else {
                let r = f.round_ties_even() as i64;
                crate::heap::make_int(r)
            }
        }
        BuiltinId::Hex => {
            let Some(bi) = args.first().and_then(|&v| crate::heap::as_bigint(v)) else {
                return crate::heap::raise_msg("TypeError", "hex() requires int");
            };
            let s = if bi.is_negative() {
                format!("-0x{:x}", -bi)
            } else {
                format!("0x{bi:x}")
            };
            crate::heap::make_str(s)
        }
        BuiltinId::Bin => {
            let Some(bi) = args.first().and_then(|&v| crate::heap::as_bigint(v)) else {
                return crate::heap::raise_msg("TypeError", "bin() requires int");
            };
            let s = if bi.is_negative() {
                format!("-0b{:b}", -bi)
            } else {
                format!("0b{bi:b}")
            };
            crate::heap::make_str(s)
        }
        BuiltinId::Oct => {
            let Some(bi) = args.first().and_then(|&v| crate::heap::as_bigint(v)) else {
                return crate::heap::raise_msg("TypeError", "oct() requires int");
            };
            let s = if bi.is_negative() {
                format!("-0o{:o}", -bi)
            } else {
                format!("0o{bi:o}")
            };
            crate::heap::make_str(s)
        }
        BuiltinId::Hash => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "hash() takes exactly one argument");
            };
            match dict_storage::py_hash_u64(v) {
                Some(h) => crate::heap::make_int(h as i64),
                None => PyVal::NONE,
            }
        }
        BuiltinId::Id => {
            let bits = args.first().map_or(0, |v| v.to_bits());
            crate::heap::make_int((bits & 0x7FFF_FFFF_FFFF) as i64)
        }
        BuiltinId::GetAttr => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "getattr expected 2 or 3 args");
            }
            let name = fmt::py_str(args[1]);
            let v = ops::py_getattr(args[0], &name);
            if ops::has_exc()
                && let Some(&default) = args.get(2)
            {
                ops::clear_exc();
                return default;
            }
            v
        }
        BuiltinId::SetAttr => {
            if args.len() < 3 {
                return crate::heap::raise_msg("TypeError", "setattr expected 3 args");
            }
            let name = fmt::py_str(args[1]);
            ops::py_setattr(args[0], &name, args[2]);
            PyVal::NONE
        }
        BuiltinId::HasAttr => {
            if args.len() < 2 {
                return PyVal::FALSE;
            }
            let name = fmt::py_str(args[1]);
            let _ = ops::py_getattr(args[0], &name);
            if ops::has_exc() {
                ops::clear_exc();
                PyVal::FALSE
            } else {
                PyVal::TRUE
            }
        }
        BuiltinId::Callable => {
            let Some(&v) = args.first() else {
                return PyVal::FALSE;
            };
            let ok = v.as_obj().is_some_and(|id| match &crate::arena::snap(id) {
                Some(PyObject::Func(_))
                | Some(PyObject::BuiltinFn(_))
                | Some(PyObject::BoundMethod { .. })
                | Some(PyObject::BuiltinMethod { .. })
                | Some(PyObject::Class(_))
                | Some(PyObject::WeakRef { .. }) => true,
                Some(PyObject::Instance(inst)) => {
                    crate::heap::class_lookup_arena(inst.class, "__call__").is_some()
                }
                _ => false,
            });
            PyVal::from_bool(ok)
        }
        BuiltinId::Iter => match args.first() {
            Some(&v) => ops::py_get_iter(v),
            None => crate::heap::raise_msg("TypeError", "iter() expected at least 1 arg"),
        },
        BuiltinId::Next => {
            let Some(&it) = args.first() else {
                return crate::heap::raise_msg("TypeError", "next() expected 1 or 2 args");
            };
            coro::set_last_stop_value(PyVal::NONE);
            let v = ops::py_iter_next(it);
            if v.is_stop_iter() {
                if let Some(&default) = args.get(1) {
                    return default;
                }
                return coro::raise_stop_iteration(coro::last_stop_value());
            }
            v
        }
        // Phase 7: Complete Object Model builtins
        BuiltinId::Property => {
            let get_opt = |idx: usize, key: &str| -> Option<PyVal> {
                args.get(idx)
                    .copied()
                    .or_else(|| kw.iter().find(|(k, _)| k == key).map(|(_, v)| *v))
                    .filter(|v| !v.is_none())
            };
            let fget = get_opt(0, "fget");
            let fset = get_opt(1, "fset");
            let fdel = get_opt(2, "fdel");
            let doc = get_opt(3, "doc");
            crate::heap::alloc(PyObject::Property {
                fget,
                fset,
                fdel,
                doc,
            })
        }
        BuiltinId::ClassMethod => {
            let Some(&f) = args.first() else {
                return crate::heap::raise_msg("TypeError", "classmethod expected 1 argument");
            };
            crate::heap::alloc(PyObject::ClassMethod(f))
        }
        BuiltinId::StaticMethod => {
            let Some(&f) = args.first() else {
                return crate::heap::raise_msg("TypeError", "staticmethod expected 1 argument");
            };
            crate::heap::alloc(PyObject::StaticMethod(f))
        }
        BuiltinId::Super => object_model::make_super(args),
        BuiltinId::DelAttr => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "delattr expected 2 arguments");
            }
            let name = fmt::py_str(args[1]);
            ops::py_delattr(args[0], &name);
            PyVal::NONE
        }
        BuiltinId::Vars => {
            let Some(&obj) = args.first() else {
                return crate::frame::materialize_current_locals();
            };
            ops::py_getattr(obj, "__dict__")
        }
        BuiltinId::Dir => {
            let Some(&obj) = args.first() else {
                let mut names: Vec<String> = with_rt(|rt| rt.globals.keys().cloned().collect());
                names.sort();
                return {
                    let vals: Vec<PyVal> = names.into_iter().map(crate::heap::make_str).collect();
                    crate::heap::make_list(vals)
                };
            };
            let mut names: Vec<String> = with_rt(|rt| {
                let mut set: Vec<String> = Vec::new();
                let mut push_uniq = |s: &str| {
                    if !set.iter().any(|x| x == s) {
                        set.push(s.to_owned());
                    }
                };
                if let Some(id) = obj.as_obj() {
                    match &crate::arena::snap(id) {
                        Some(PyObject::Instance(inst)) => {
                            for k in
                                &crate::heap::with_shapes(|sh| sh.names(inst.shape_id).to_vec())
                            {
                                push_uniq(k);
                            }
                            for m in rt.class_mro(inst.class) {
                                if let Some(cid) = m.as_obj()
                                    && let Some(PyObject::Class(c)) = &crate::arena::snap(cid)
                                {
                                    for (k, _) in c.attrs.as_slice() {
                                        push_uniq(k);
                                    }
                                }
                            }
                        }
                        Some(PyObject::Class(_)) => {
                            for m in rt.class_mro(obj) {
                                if let Some(cid) = m.as_obj()
                                    && let Some(PyObject::Class(c)) = &crate::arena::snap(cid)
                                {
                                    for (k, _) in c.attrs.as_slice() {
                                        push_uniq(k);
                                    }
                                }
                            }
                        }
                        Some(PyObject::Module { attrs, .. }) => {
                            for (k, _) in attrs.as_slice() {
                                push_uniq(k);
                            }
                        }
                        _ => {}
                    }
                }
                set
            });
            names.sort();
            {
                let vals: Vec<PyVal> = names.into_iter().map(crate::heap::make_str).collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinId::Format => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "format() takes 1 or 2 arguments");
            };
            let spec = args.get(1).map_or_else(String::new, |&s| fmt::py_str(s));
            let formatted = fmt::apply_format_spec(v, &spec);
            crate::heap::make_str(formatted)
        }
        BuiltinId::ObjectNew => {
            let Some(&cls) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "object.__new__(): not enough arguments",
                );
            };
            object_model::object_new(cls)
        }
        BuiltinId::ObjectSetAttr => {
            if args.len() != 3 {
                return crate::heap::raise_msg(
                    "TypeError",
                    "object.__setattr__() takes exactly 3 arguments",
                );
            }
            let name = fmt::py_str(args[1]);
            object_model::object_setattr(args[0], &name, args[2]);
            PyVal::NONE
        }
        BuiltinId::TypeNew => {
            if args.len() < 4 {
                return crate::heap::raise_msg(
                    "TypeError",
                    "type.__new__() takes 4 arguments (mcs, name, bases, dict)",
                );
            }
            let mcs = args[0];
            let name = fmt::py_str(args[1]);
            let bases = ops::collect_iterable(args[2]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            object_model::create_class_from_type(mcs, &name, &bases, args[3], kw)
        }
        BuiltinId::TypeCall => {
            let Some(&cls) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "type.__call__() requires a class argument",
                );
            };
            ops::type_call_default(cls, &args[1..], kw)
        }
        BuiltinId::AsyncioRun => coro::asyncio_run(args),
        BuiltinId::AsyncioSleep => coro::asyncio_sleep(args),
        BuiltinId::AsyncioGather => coro::asyncio_gather(args),
        BuiltinId::AsyncioCreateTask => coro::asyncio_create_task(args),
        BuiltinId::ContextVarNew => coro::contextvar_new(args, kw),
        BuiltinId::ContextNew => coro::context_new(),
        BuiltinId::CopyContext => coro::copy_context(),
        BuiltinId::Eval => {
            let Some(&code_or_src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "eval expected at least 1 argument");
            };
            let src = extract_eval_source(code_or_src);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let globals = args.get(1).copied().unwrap_or(PyVal::NONE);
            let locals = args.get(2).copied().unwrap_or(PyVal::NONE);
            crate::hooks::call_eval_hook(&src, crate::hooks::EvalMode::Eval, globals, locals)
        }
        BuiltinId::Exec => {
            let Some(&code_or_src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "exec expected at least 1 argument");
            };
            let src = extract_eval_source(code_or_src);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let globals = args.get(1).copied().unwrap_or(PyVal::NONE);
            let locals = args.get(2).copied().unwrap_or(PyVal::NONE);
            let _ =
                crate::hooks::call_eval_hook(&src, crate::hooks::EvalMode::Exec, globals, locals);
            PyVal::NONE
        }
        BuiltinId::Compile => {
            if args.len() < 3 {
                return crate::heap::raise_msg(
                    "TypeError",
                    "compile() requires source, filename, and mode",
                );
            }
            let source = fmt::py_str(args[0]);
            let filename = fmt::py_str(args[1]);
            let mode = fmt::py_str(args[2]);
            if !matches!(mode.as_str(), "exec" | "eval" | "single") {
                return crate::heap::raise_msg(
                    "ValueError",
                    "compile() mode must be 'exec', 'eval' or 'single'",
                );
            }
            crate::heap::alloc(PyObject::CompiledCode {
                source,
                filename,
                mode,
            })
        }
        BuiltinId::Globals => crate::hooks::live_globals_view(),
        BuiltinId::Locals => crate::frame::materialize_current_locals(),
        BuiltinId::Open => crate::hooks::call_open(args, kw),
        BuiltinId::BuiltinImport => {
            let Some(&name_v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "__import__() missing argument 'name'");
            };
            let name = fmt::py_str(name_v);
            crate::hooks::import_module_full(&name)
        }
        BuiltinId::MemoryView => crate::hooks::call_memoryview(args, kw),
        BuiltinId::SysIntern => {
            let Some(&val) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "sys.intern() takes exactly 1 argument",
                );
            };
            with_rt_mut(|rt| match rt.intern_str(val) {
                Some(interned) => interned,
                None => rt.raise_msg("TypeError", "intern() argument must be str"),
            })
        }
        _ => PyVal::NONE,
    }
}

fn extract_eval_source(val: PyVal) -> String {
    let compiled = val.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::CompiledCode { source, .. } => Some(source.clone()),
            PyObject::Str(s) => Some(s.to_owned_string()),
            _ => None,
        }))
        .flatten()
    });
    if let Some(s) = compiled {
        return s;
    }
    {
        crate::heap::raise_msg("TypeError", "arg 1 must be a string, bytes or code object");
    };
    String::new()
}

pub(super) fn sort_py_items(items: Vec<PyVal>, key_fn: Option<PyVal>, reverse: bool) -> Vec<PyVal> {
    let mut keyed: Vec<(PyVal, PyVal)> = Vec::with_capacity(items.len());
    for item in items {
        let k = match key_fn {
            Some(kf) if !kf.is_none() => ops::call_value(kf, &[item], &[]),
            _ => item,
        };
        if ops::has_exc() {
            return Vec::new();
        }
        keyed.push((item, k));
    }
    keyed.sort_by(|a, b| {
        let ord = ops::py_order(a.1, b.1).unwrap_or(Ordering::Equal);
        if reverse { ord.reverse() } else { ord }
    });
    keyed.into_iter().map(|(item, _)| item).collect()
}
