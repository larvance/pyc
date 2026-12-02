//! `py_setattr`, `py_delattr`, `type_call_default`, and compiled/dynamic call dispatch.

#[allow(unused_imports)]
use super::*;

/// Attribute write (`setattr(obj, name, val)`).
pub fn py_setattr(obj: PyVal, name: &str, val: PyVal) {
    let (is_inst, native_setter) = (|| {
        let Some(id) = obj.as_obj() else {
            return (None, None);
        };
        crate::arena::with_obj(id, |o| match o {
            PyObject::Instance(_) => (Some(id), None),
            PyObject::NativeObj { attrs, .. } => (
                None,
                attrs
                    .iter()
                    .find(|(k, _)| k == "__setattr__")
                    .map(|(_, m)| *m),
            ),
            _ => (None, None),
        })
        .unwrap_or((None, None))
    })();
    if let Some(oid) = is_inst {
        object_model::instance_setattr(obj, oid, name, val);
        return;
    }
    if let Some(setter) = native_setter {
        let k = crate::heap::make_str(name);
        let _ = call_value(setter, &[k, val], &[]);
        return;
    }

    let str_val_if_meta = if matches!(name, "__qualname__" | "__doc__" | "__name__") {
        if val.is_none() {
            None
        } else {
            Some(fmt::py_str(val))
        }
    } else {
        None
    };

    let Some(oid) = obj.as_obj() else {
        crate::heap::raise_msg("AttributeError", "cannot set attribute on primitive object");
        return;
    };
    let mut old_val = None;
    let mut stored = false;
    let mut bumped_class = false;
    let supported = crate::arena::with_obj_mut(oid, |o| match o {
        PyObject::Class(cls) => {
            if name == "__doc__" {
                cls.doc = str_val_if_meta;
            } else if name == "__qualname__"
                && let Some(s) = str_val_if_meta
            {
                cls.qualname = s;
            }
            old_val = cls.attrs.set(name.to_owned(), val);
            stored = true;
            bumped_class = true;
            crate::heap::bump_type_epoch();
            true
        }
        PyObject::Func(pf) => {
            match name {
                "__qualname__" => {
                    if let Some(s) = str_val_if_meta {
                        pf.qualname = s;
                    }
                }
                "__doc__" => {
                    pf.doc = str_val_if_meta;
                }
                "__name__" => {
                    if let Some(s) = str_val_if_meta {
                        pf.name = s;
                    }
                }
                _ => {
                    if let Some((_, slot)) = pf.attrs.iter_mut().find(|(k, _)| k == name) {
                        old_val = Some(std::mem::replace(slot, val));
                    } else {
                        pf.attrs.push((name.to_owned(), val));
                    }
                    stored = true;
                }
            }
            true
        }
        PyObject::Module { attrs, .. } => {
            old_val = attrs.set(name.to_owned(), val);
            stored = true;
            bumped_class = true;
            crate::heap::bump_global_fn_epoch();
            true
        }
        PyObject::NativeObj { attrs, .. } => {
            if let Some((_, slot)) = attrs.iter_mut().find(|(k, _)| k == name) {
                old_val = Some(std::mem::replace(slot, val));
            } else {
                attrs.push((name.to_owned(), val));
            }
            stored = true;
            true
        }
        _ => false,
    })
    .unwrap_or(false);
    if !supported {
        // Phase 25: writable Exception, Frame, and Traceback attributes (validated outside per-object write lock).
        let is_tb_or_none = val.is_none()
            || val.as_obj().is_some_and(|vid| {
                crate::arena::with_obj(vid, |o| matches!(o, PyObject::Traceback(_)))
                    .unwrap_or(false)
            });
        let is_exc_or_none = val.is_none()
            || val.as_obj().is_some_and(|vid| {
                crate::arena::with_obj(vid, |o| matches!(o, PyObject::Exception(_)))
                    .unwrap_or(false)
            });
        let mut type_err: Option<&'static str> = None;
        let mut live_trace_sync: Option<(usize, Option<PyVal>)> = None;
        let mut extra_dec: Vec<ObjId> = Vec::new();
        let handled = crate::arena::with_obj_mut(oid, |o| match o {
            PyObject::Exception(exc) => match name {
                "__traceback__" => {
                    if !is_tb_or_none {
                        type_err = Some("__traceback__ must be a traceback or None");
                    } else {
                        old_val = exc.traceback.take();
                        for s in exc.tb_frames.drain(..) {
                            if let Some(gid) = s.globals.and_then(PyVal::as_obj) {
                                extra_dec.push(gid);
                            }
                            for (_, lv) in s.locals {
                                if let Some(lid) = lv.as_obj() {
                                    extra_dec.push(lid);
                                }
                            }
                        }
                        if !val.is_none() {
                            exc.traceback = Some(val);
                            stored = true;
                        }
                    }
                    true
                }
                "__cause__" => {
                    if !is_exc_or_none {
                        type_err =
                            Some("exception cause must be None or derive from BaseException");
                    } else {
                        old_val = exc.cause.take();
                        if !val.is_none() {
                            exc.cause = Some(val);
                            stored = true;
                        }
                        exc.suppress_context = true;
                    }
                    true
                }
                "__context__" => {
                    if !is_exc_or_none {
                        type_err =
                            Some("exception context must be None or derive from BaseException");
                    } else {
                        old_val = exc.context.take();
                        if !val.is_none() {
                            exc.context = Some(val);
                            stored = true;
                        }
                    }
                    true
                }
                "__suppress_context__" => {
                    if let Some(b) = val.as_bool() {
                        exc.suppress_context = b;
                    } else {
                        type_err = Some("__suppress_context__ must be a bool");
                    }
                    true
                }
                "__notes__" => {
                    old_val = exc.notes.replace(val);
                    stored = true;
                    true
                }
                _ => {
                    if let Some((_, slot)) = exc.extra_attrs.iter_mut().find(|(k, _)| k == name) {
                        old_val = Some(std::mem::replace(slot, val));
                    } else {
                        exc.extra_attrs.push((name.to_owned(), val));
                    }
                    stored = true;
                    true
                }
            },
            PyObject::Frame(fr) => match name {
                "f_trace" => {
                    old_val = fr.trace.take();
                    let new_tr = if val.is_none() {
                        None
                    } else {
                        stored = true;
                        Some(val)
                    };
                    fr.trace = new_tr;
                    if let Some(depth) = fr.live_depth {
                        live_trace_sync = Some((depth, new_tr));
                    }
                    true
                }
                "f_trace_lines" => {
                    fr.trace_lines = val.as_bool().unwrap_or(true);
                    true
                }
                "f_trace_opcodes" => {
                    fr.trace_opcodes = val.as_bool().unwrap_or(false);
                    true
                }
                _ => false,
            },
            PyObject::Traceback(tb) => match name {
                "tb_next" => {
                    if !is_tb_or_none {
                        type_err = Some("expected traceback object or None");
                    } else {
                        old_val = tb.next.take();
                        if !val.is_none() {
                            tb.next = Some(val);
                            stored = true;
                        }
                    }
                    true
                }
                _ => false,
            },
            _ => false,
        })
        .unwrap_or(false);
        if !extra_dec.is_empty() {
            crate::heap::dec_ref_many(extra_dec);
        }
        if let Some((depth, tr)) = live_trace_sync {
            crate::frame::sync_live_frame_trace(depth, tr);
        }
        if let Some(msg) = type_err {
            crate::heap::raise_msg("TypeError", msg);
            return;
        }
        if !handled {
            crate::heap::raise_msg(
                "AttributeError",
                "object does not support attribute assignment",
            );
        }
    }
    if stored {
        crate::arena::inc_ref_val(val);
    }
    if bumped_class {
        crate::heap::bump_epoch();
    }
    if let Some(old) = old_val {
        dec_ref(old);
    }
}

/// Attribute delete (`delattr(obj, name)`).
pub fn py_delattr(obj: PyVal, name: &str) {
    let is_inst = obj.as_obj().filter(|&id| {
        crate::arena::with_obj(id, |o| matches!(o, PyObject::Instance(_))).unwrap_or(false)
    });
    if let Some(oid) = is_inst {
        object_model::instance_delattr(obj, oid, name);
        return;
    }

    let Some(oid) = obj.as_obj() else {
        crate::heap::raise_msg("AttributeError", "cannot delete attribute");
        return;
    };
    let removed = crate::arena::with_obj_mut(oid, |o| match o {
        PyObject::Class(cls) => {
            let old = cls.attrs.remove(name);
            if old.is_some() {
                crate::heap::bump_epoch();
                crate::heap::bump_type_epoch();
            }
            old
        }
        PyObject::Func(pf) => pf
            .attrs
            .iter()
            .position(|(k, _)| k == name)
            .map(|pos| pf.attrs.remove(pos).1),
        PyObject::Module { attrs, .. } => {
            let old = attrs.remove(name);
            if old.is_some() {
                crate::heap::bump_epoch();
                crate::heap::bump_global_fn_epoch();
            }
            old
        }
        PyObject::NativeObj { attrs, .. } => attrs
            .iter()
            .position(|(k, _)| k == name)
            .map(|pos| attrs.remove(pos).1),
        _ => None,
    })
    .flatten();
    match removed {
        Some(old) => dec_ref(old),
        None => {
            crate::heap::raise_msg(
                "AttributeError",
                format!("object has no attribute '{name}'"),
            );
        }
    }
}

/// Standard `type.__call__(cls, *pos_args, **kw_args)` instantiation (`__new__` then `__init__`).
pub fn type_call_default(cls: PyVal, pos_args: &[PyVal], kw_args: &[(String, PyVal)]) -> PyVal {
    let (name, builtin_type, is_exception) = cls
        .as_obj()
        .and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::Class(c) => Some((c.name.clone(), c.builtin_type, c.is_exception)),
                _ => None,
            }))
            .flatten()
        })
        .unwrap_or_else(|| (String::new(), None, false));

    if is_exception {
        let is_exc_group = with_rt(|rt| {
            rt.exc_classes
                .get("BaseExceptionGroup")
                .is_some_and(|&bg| rt.is_subclass(cls, bg))
        });
        if is_exc_group {
            return coro::construct_exception_group(cls, &name, pos_args);
        }
        let inst = crate::heap::alloc(PyObject::Exception(PyException::new(
            cls,
            name,
            pos_args.to_vec(),
            None,
        )));
        if let Some(init) = crate::heap::class_lookup_arena(cls, "__init__") {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(inst);
            full.extend_from_slice(pos_args);
            let _ = call_value_inner(init, &full, kw_args, false);
            if has_exc() {
                return PyVal::NONE;
            }
        }
        return inst;
    }
    if let Some(bt) = builtin_type {
        return builtins::call_builtin_type(bt, pos_args, kw_args);
    }

    // Check PEP 3119 `__abstractmethods__` before instantiating user class.
    if let Some(ab_val) = cls.as_obj().and_then(|cid| {
        crate::arena::with_obj(cid, |o| match o {
            PyObject::Class(c) => c.attrs.get("__abstractmethods__"),
            _ => None,
        })
        .flatten()
    }) {
        let items = collect_iterable(ab_val);
        if has_exc() {
            clear_exc();
        } else if !items.is_empty() {
            let mut names: Vec<String> = items.iter().map(|&v| fmt::py_str(v)).collect();
            names.sort();
            let joined = names
                .iter()
                .map(|s| format!("'{s}'"))
                .collect::<Vec<_>>()
                .join(", ");
            let noun = if names.len() == 1 {
                "method"
            } else {
                "methods"
            };
            return crate::heap::raise_msg(
                "TypeError",
                format!(
                    "Can't instantiate abstract class {name} without an implementation for abstract {noun} {joined}"
                ),
            );
        }
    }

    // 1. Look up custom `__new__` along MRO (stopping before built-in `object.__new__` unless overridden).
    let custom_new = (|| {
        let new_fn = crate::heap::class_lookup_arena(cls, "__new__")?;
        let is_default_obj_new = new_fn.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| {
                matches!(o, PyObject::BuiltinFn(crate::heap::BuiltinId::ObjectNew))
            })
            .unwrap_or(false)
        });
        if is_default_obj_new {
            None
        } else {
            Some(new_fn)
        }
    })();

    let inst = if let Some(new_fn) = custom_new {
        // `__new__` is implicitly a staticmethod receiving `(cls, *args, **kw)`!
        let fn_to_call = (|| {
            if let Some(id) = new_fn.as_obj()
                && let Some(PyObject::StaticMethod(inner)) = &crate::arena::snap(id)
            {
                return *inner;
            }
            new_fn
        })();
        let mut full = Vec::with_capacity(pos_args.len() + 1);
        full.push(cls);
        full.extend_from_slice(pos_args);
        let res = call_value(fn_to_call, &full, kw_args);
        if has_exc() {
            return PyVal::NONE;
        }
        res
    } else {
        crate::heap::alloc(PyObject::Instance(PyInstance::new(cls)))
    };

    // 2. Python rule: invoke `__init__` ONLY if `isinstance(inst, cls)`!
    let should_init = with_rt(|rt| {
        let ity = rt.type_of(inst);
        rt.is_subclass(ity, cls)
    });
    if should_init {
        let init_fn = with_rt(|rt| {
            let ity = rt.type_of(inst);
            rt.class_lookup(ity, "__init__")
        });
        if let Some(init) = init_fn {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(inst);
            full.extend_from_slice(pos_args);
            let _ = call_value(init, &full, kw_args);
            if has_exc() {
                return PyVal::NONE;
            }
        }
    }
    inst
}

/// Re-entrancy-safe dynamic call on ANY Python callable (`func`, `builtin`, `method`, `class`, `weakref`, `instance.__call__`).
pub fn call_value(callee: PyVal, pos_args: &[PyVal], kw_args: &[(String, PyVal)]) -> PyVal {
    call_value_inner(callee, pos_args, kw_args, true)
}

pub(super) fn call_value_inner(
    callee: PyVal,
    pos_args: &[PyVal],
    kw_args: &[(String, PyVal)],
    fire_monitoring: bool,
) -> PyVal {
    if fire_monitoring && crate::frame::TRACE_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        crate::frame::on_call_event(callee, pos_args);
    }
    enum Target {
        Builtin(crate::heap::BuiltinId),
        BuiltinMethod(PyVal, BuiltinMethodKind),
        BoundMethod(PyVal, PyVal),
        NativeFn(crate::hooks::NativeCallback),
        NativeObjCall(PyVal),
        WeakRef,
        Func(Box<PyFunc>, Option<CompiledThunk>),
        /// Plain positional-only call of a compiled function: arguments are already bound into a
        /// stack buffer, so no `PyFunc` clone or slot vectors are needed.
        FastFunc(Box<FastCall>),
        Class {
            meta_call: Option<PyVal>,
        },
        InstanceCall(PyVal),
        NotCallable,
    }

    let target = with_rt(|rt| {
        let Some(cid) = callee.as_obj() else {
            return Target::NotCallable;
        };
        match &crate::arena::snap(cid) {
            Some(PyObject::BuiltinFn(id)) => Target::Builtin(*id),
            Some(PyObject::BuiltinMethod { receiver, kind }) => {
                Target::BuiltinMethod(*receiver, *kind)
            }
            Some(PyObject::BoundMethod { receiver, func }) => Target::BoundMethod(*receiver, *func),
            Some(PyObject::NativeFn { func, .. }) => Target::NativeFn(func.0.clone()),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__call__")
                .map_or(Target::NotCallable, |(_, m)| Target::NativeObjCall(*m)),
            Some(PyObject::WeakRef { .. }) => Target::WeakRef,
            Some(PyObject::Func(f)) => {
                let thunk = rt.thunks.get(&f.func_id).copied();
                if let Some(t) = thunk
                    && let Some(fast) = FastCall::bind(f, t, pos_args, kw_args)
                {
                    return Target::FastFunc(Box::new(fast));
                }
                Target::Func(Box::new(f.clone()), thunk)
            }
            Some(PyObject::Class(c)) => {
                let type_cls = rt
                    .type_classes
                    .get(&BuiltinType::Type)
                    .copied()
                    .unwrap_or(PyVal::NONE);
                let meta_call = if !c.metaclass.is_none() && c.metaclass != type_cls {
                    rt.class_lookup(c.metaclass, "__call__").filter(|mc| {
                        !mc.as_obj().is_some_and(|mid| {
                            crate::arena::with_obj(mid, |o| {
                                matches!(o, PyObject::BuiltinFn(crate::heap::BuiltinId::TypeCall))
                            })
                            .unwrap_or(false)
                        })
                    })
                } else {
                    None
                };
                Target::Class { meta_call }
            }
            Some(PyObject::Instance(inst)) => match rt.class_lookup(inst.class, "__call__") {
                Some(m) => Target::InstanceCall(m),
                None => Target::NotCallable,
            },
            _ => Target::NotCallable,
        }
    });

    match target {
        Target::Builtin(id) => builtins::call_builtin(id, pos_args, kw_args),
        Target::BuiltinMethod(recv, kind) => {
            builtins::call_builtin_method(recv, kind, pos_args, kw_args)
        }
        Target::NativeFn(cb) => (cb)(pos_args, kw_args),
        Target::NativeObjCall(m) => call_value_inner(m, pos_args, kw_args, false),
        Target::WeakRef => gc::deref_weakref(callee),
        Target::BoundMethod(recv, func) => {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(recv);
            full.extend_from_slice(pos_args);
            call_value_inner(func, &full, kw_args, false)
        }
        Target::InstanceCall(method) => {
            let mut full = Vec::with_capacity(pos_args.len() + 1);
            full.push(callee);
            full.extend_from_slice(pos_args);
            call_value_inner(method, &full, kw_args, false)
        }
        Target::Class { meta_call } => {
            if let Some(mc) = meta_call {
                let mut full = Vec::with_capacity(pos_args.len() + 1);
                full.push(callee);
                full.extend_from_slice(pos_args);
                return call_value_inner(mc, &full, kw_args, false);
            }
            type_call_default(callee, pos_args, kw_args)
        }
        Target::FastFunc(fast) => fast.invoke(),
        Target::Func(py_fn, Some(thunk)) => invoke_compiled_func(&py_fn, thunk, pos_args, kw_args),
        Target::Func(_, None) => {
            crate::heap::raise_msg("RuntimeError", "compiled function thunk not registered")
        }
        Target::NotCallable => crate::heap::raise_msg("TypeError", "object is not callable"),
    }
}

/// Maximum parameter count handled by the allocation-free [`FastCall`] binder.
pub(super) const FAST_CALL_MAX_ARGS: usize = 8;

/// A fully bound plain positional call (no keywords, `*args`, `**kwargs`, or keyword-only
/// parameters), prepared while the runtime is borrowed so invocation needs no further lookups.
pub(super) struct FastCall {
    pub(super) thunk: CompiledThunk,
    pub(super) module_globals: Option<PyVal>,
    pub(super) captures: Vec<PyVal>,
    pub(super) defining_class: Option<PyVal>,
    pub(super) argc: usize,
    pub(super) args: [u64; FAST_CALL_MAX_ARGS],
}

impl FastCall {
    pub(super) fn bind(
        f: &PyFunc,
        thunk: CompiledThunk,
        pos_args: &[PyVal],
        kw_args: &[(String, PyVal)],
    ) -> Option<FastCall> {
        let total = f.param_names.len();
        if !kw_args.is_empty()
            || f.has_vararg
            || f.has_kwarg
            || f.kwonly_count != 0
            || total > FAST_CALL_MAX_ARGS
            || pos_args.len() > total
            || pos_args.len() + f.defaults.len() < total
        {
            return None;
        }
        let mut args = [0u64; FAST_CALL_MAX_ARGS];
        for (slot, v) in args.iter_mut().zip(pos_args) {
            *slot = v.to_bits();
        }
        let def_start = total - f.defaults.len();
        for (i, slot) in args.iter_mut().enumerate().take(total).skip(pos_args.len()) {
            *slot = f.defaults.get(i - def_start)?.to_bits();
        }
        Some(FastCall {
            thunk,
            module_globals: f.module_globals,
            captures: f.captures.clone(),
            defining_class: f.defining_class,
            argc: total,
            args,
        })
    }

    pub(super) fn invoke(self) -> PyVal {
        let first_bound = (self.argc > 0).then(|| PyVal::from_bits(self.args[0]));
        crate::hooks::push_globals_frame_opt(self.module_globals);
        with_thread_mut(|ts| {
            ts.env_stack.push(self.captures);
            ts.call_stack.push((self.defining_class, first_bound));
        });
        let ret_bits = (self.thunk)(self.args.as_ptr(), self.argc as u32);
        with_thread_mut(|ts| {
            ts.call_stack.pop();
            ts.env_stack.pop();
        });
        crate::hooks::pop_globals_frame();
        PyVal::from_bits(ret_bits)
    }
}

/// Binds Python positional, keyword, default, kwonly, `*args`, and `**kwargs` arguments into the
/// canonical slot order `[pos..., kwonly..., vararg?, kwarg?]` and invokes `thunk` re-entrantly!
pub(super) fn invoke_compiled_func(
    py_fn: &PyFunc,
    thunk: CompiledThunk,
    pos_args: &[PyVal],
    kw_args: &[(String, PyVal)],
) -> PyVal {
    let total_slots = py_fn.param_names.len();
    let vararg_slots = usize::from(py_fn.has_vararg);
    let kwarg_slots = usize::from(py_fn.has_kwarg);
    let kwonly_count = py_fn.kwonly_count as usize;
    let pos_count = total_slots.saturating_sub(vararg_slots + kwarg_slots + kwonly_count);

    let mut slots: Vec<Option<PyVal>> = vec![None; total_slots];
    let mut extra_pos: Vec<PyVal> = Vec::new();
    let mut extra_kw: Vec<(String, PyVal)> = Vec::new();

    // 1. Bind positional arguments.
    for (i, &val) in pos_args.iter().enumerate() {
        if i < pos_count {
            slots[i] = Some(val);
        } else if py_fn.has_vararg {
            extra_pos.push(val);
        } else {
            return crate::heap::raise_msg(
                "TypeError",
                format!(
                    "{}() takes {} positional argument(s) but {} were given",
                    py_fn.name,
                    pos_count,
                    pos_args.len()
                ),
            );
        }
    }

    // 2. Bind keyword arguments.
    let named_end = pos_count + kwonly_count;
    for (k, v) in kw_args {
        if let Some(idx) = py_fn.param_names[..named_end].iter().position(|p| p == k) {
            if slots[idx].is_some() {
                return crate::heap::raise_msg(
                    "TypeError",
                    format!("{}() got multiple values for argument '{k}'", py_fn.name),
                );
            }
            slots[idx] = Some(*v);
        } else if py_fn.has_kwarg {
            extra_kw.push((k.clone(), *v));
        } else {
            return crate::heap::raise_msg(
                "TypeError",
                format!("{}() got an unexpected keyword argument '{k}'", py_fn.name),
            );
        }
    }

    // 3. Fill positional defaults (right-aligned to `pos_count`).
    let def_start = pos_count.saturating_sub(py_fn.defaults.len());
    for (i, &dval) in py_fn.defaults.iter().enumerate() {
        let slot_idx = def_start + i;
        if slot_idx < pos_count && slots[slot_idx].is_none() {
            slots[slot_idx] = Some(dval);
        }
    }

    // 4. Fill keyword-only defaults.
    for (kname, dval) in &py_fn.kw_defaults {
        if let Some(idx) = py_fn.param_names[pos_count..named_end]
            .iter()
            .position(|p| p == kname)
        {
            let abs_idx = pos_count + idx;
            if slots[abs_idx].is_none() {
                slots[abs_idx] = Some(*dval);
            }
        }
    }

    // 5. Pack `*args` tuple and `**kwargs` dict into trailing slots.
    let mut cursor = named_end;
    if py_fn.has_vararg {
        let tup = crate::heap::alloc(PyObject::Tuple(extra_pos));
        if cursor < total_slots {
            slots[cursor] = Some(tup);
        }
        cursor += 1;
    }
    if py_fn.has_kwarg {
        let dict = crate::heap::make_str_dict(&extra_kw);
        if cursor < total_slots {
            slots[cursor] = Some(dict);
        }
    }

    // 6. Verify all required parameters are bound.
    let first_bound = slots.first().and_then(|s| *s);
    let mut raw_args: Vec<u64> = Vec::with_capacity(total_slots);
    for (i, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(v) => raw_args.push(v.to_bits()),
            None => {
                let pname = py_fn.param_names.get(i).map(String::as_str).unwrap_or("?");
                return crate::heap::raise_msg(
                    "TypeError",
                    format!("{}() missing required argument: '{pname}'", py_fn.name),
                );
            }
        }
    }

    // 7. Push closure environment, defining module globals, & method call frame,
    //    then invoke compiled thunk WITHOUT holding any lock!
    crate::hooks::push_globals_frame_opt(py_fn.module_globals);
    with_thread_mut(|ts| {
        ts.env_stack.push(py_fn.captures.clone());
        ts.call_stack.push((py_fn.defining_class, first_bound));
    });
    let ret_bits = thunk(
        raw_args.as_ptr(),
        u32::try_from(raw_args.len()).unwrap_or(0),
    );
    with_thread_mut(|ts| {
        ts.call_stack.pop();
        ts.env_stack.pop();
    });
    crate::hooks::pop_globals_frame();
    PyVal::from_bits(ret_bits)
}
