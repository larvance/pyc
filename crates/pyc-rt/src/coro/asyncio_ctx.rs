//! Built-in asyncio task/runner helpers and PEP 567 `ContextVar` / `Context` storage.

#[allow(unused_imports)]
use super::*;

/// Implements `asyncio.sleep(delay)`.
pub fn asyncio_sleep(args: &[PyVal]) -> PyVal {
    let delay = args
        .first()
        .and_then(|&v| crate::heap::as_f64(v))
        .unwrap_or(0.0)
        .max(0.0);
    let wake_at = Instant::now() + Duration::from_secs_f64(delay);
    crate::heap::alloc(PyObject::AsyncSleep {
        wake_at,
        done: false,
    })
}

/// Implements `asyncio.create_task(coro)`.
pub fn asyncio_create_task(args: &[PyVal]) -> PyVal {
    let Some(&coro) = args.first() else {
        return crate::heap::raise_msg("TypeError", "create_task() missing 1 required argument");
    };
    let tid = spawn_task_internal(coro);
    PyVal::from_obj(tid)
}

/// Implements `asyncio.gather(*aws)`.
pub fn asyncio_gather(args: &[PyVal]) -> PyVal {
    let mut task_ids = Vec::with_capacity(args.len());
    for &aw in args {
        let existing_task = aw.as_obj().filter(|&id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::AsyncTask(_))).unwrap_or(false)
        });
        if let Some(tid) = existing_task {
            task_ids.push(tid);
        } else {
            task_ids.push(spawn_task_internal(aw));
        }
    }
    crate::heap::alloc(PyObject::AsyncGather(task_ids))
}

/// Implements `asyncio.run(main_coro)`: drives the cooperative round-robin event loop to completion.
pub fn asyncio_run(args: &[PyVal]) -> PyVal {
    let Some(&main_coro) = args.first() else {
        return crate::heap::raise_msg("TypeError", "run() missing 1 required argument");
    };

    let saved_tasks = with_thread_mut(|ts| std::mem::take(&mut ts.event_loop_tasks));
    let root_tid = spawn_task_internal(main_coro);

    loop {
        let (root_done, root_res, root_exc) = (crate::arena::with_obj(root_tid, |__o| match __o {
            PyObject::AsyncTask(t) => (t.done, t.result, t.exc),
            _ => (true, PyVal::NONE, None),
        }))
        .unwrap_or((true, PyVal::NONE, None));
        if root_done {
            // Release loop references to tasks before returning.
            let cleanup =
                with_thread_mut(|ts| std::mem::replace(&mut ts.event_loop_tasks, saved_tasks));
            for tid in cleanup {
                dec_ref(PyVal::from_obj(tid));
            }
            if let Some(e) = root_exc {
                inc_ref(e);
                set_thread_exc(Some(e));
                return PyVal::NONE;
            }
            return root_res;
        }

        // Snapshot current task list and find the first runnable task.
        let now = Instant::now();
        let queue = with_thread(|ts| ts.event_loop_tasks.clone());
        let mut chosen: Option<(usize, ObjId)> = None;
        let mut earliest_wake: Option<Instant> = None;

        for (idx, &tid) in queue.iter().enumerate() {
            let status = (|| {
                let Some(PyObject::AsyncTask(t)) = &crate::arena::snap(tid) else {
                    return (true, None, false);
                };
                if t.done {
                    return (true, None, false);
                }
                let dep_done = match t.waiting_on {
                    Some(dep) => crate::arena::with_obj(dep, |__o| match __o {
                        PyObject::AsyncTask(dt) => dt.done,
                        _ => true,
                    })
                    .unwrap_or(true),
                    None => true,
                };
                if !dep_done {
                    return (false, None, false);
                }
                if let Some(w) = t.wake_at
                    && w > now
                {
                    return (false, Some(w), false);
                }
                (false, None, true)
            })();
            if status.2 {
                chosen = Some((idx, tid));
                break;
            }
            if let Some(w) = status.1 {
                earliest_wake = Some(match earliest_wake {
                    Some(cur) => cur.min(w),
                    None => w,
                });
            }
        }

        let Some((pos, tid)) = chosen else {
            if let Some(wake) = earliest_wake {
                let now2 = Instant::now();
                if wake > now2 {
                    std::thread::sleep(wake - now2);
                }
                continue;
            }
            // No runnable or sleeping tasks left -> prevent infinite spin.
            let cleanup =
                with_thread_mut(|ts| std::mem::replace(&mut ts.event_loop_tasks, saved_tasks));
            for t in cleanup {
                dec_ref(PyVal::from_obj(t));
            }
            return crate::heap::raise_msg("RuntimeError", "asyncio deadlock: no runnable tasks");
        };

        // Rotate chosen task to back of ready queue for fair round-robin scheduling!
        with_thread_mut(|ts| {
            if pos < ts.event_loop_tasks.len() && ts.event_loop_tasks[pos] == tid {
                ts.event_loop_tasks.remove(pos);
                ts.event_loop_tasks.push(tid);
            }
        });

        // Swap task's PEP 567 ContextVar snapshot into the thread while stepping this task.
        let (coro, task_ctx) = crate::arena::with_obj_mut(tid, |o| match o {
            PyObject::AsyncTask(t) => {
                t.wake_at = None;
                t.waiting_on = None;
                (t.coro, std::mem::take(&mut t.context))
            }
            _ => (PyVal::NONE, Vec::new()),
        })
        .unwrap_or((PyVal::NONE, Vec::new()));

        let saved_ctx = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, task_ctx));
        let step = step_task_coro(coro);
        let updated_ctx = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, saved_ctx));

        match step {
            GenStep::Yielded(tok, _) => {
                let (wake, dep) = (|| {
                    let Some(id) = tok.as_obj() else {
                        return (None, None);
                    };
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::AsyncSleep { wake_at, .. } => (Some(*wake_at), None),
                        PyObject::AsyncTask(_) => (None, Some(id)),
                        _ => (None, None),
                    }))
                    .unwrap_or((None, None))
                })();
                let _ = crate::arena::with_obj_mut(tid, |o| {
                    if let PyObject::AsyncTask(t) = o {
                        t.context = updated_ctx;
                        t.wake_at = wake;
                        t.waiting_on = dep;
                    }
                });
            }
            GenStep::Finished(ret) => {
                crate::arena::inc_ref_val(ret);
                let _ = crate::arena::with_obj_mut(tid, |o| {
                    if let PyObject::AsyncTask(t) = o {
                        t.context = updated_ctx;
                        t.done = true;
                        t.result = ret;
                    }
                });
            }
            GenStep::Raised => {
                let exc = ops::get_exc();
                crate::arena::inc_ref_val(exc);
                ops::clear_exc();
                let _ = crate::arena::with_obj_mut(tid, |o| {
                    if let PyObject::AsyncTask(t) = o {
                        t.context = updated_ctx;
                        t.done = true;
                        t.exc = Some(exc);
                    }
                });
            }
        }
    }
}

pub(super) fn step_task_coro(coro: PyVal) -> GenStep {
    step_coro_with_exc(coro, None)
}

/// Steps any Python coroutine, generator, or custom awaitable iterator, optionally injecting `exc`
/// (e.g. `CancelledError` from `Task.cancel()`). Used by `pyc-stdlib`'s event-driven `asyncio`.
pub fn step_coro_with_exc(coro: PyVal, exc: Option<PyVal>) -> GenStep {
    let is_gen = coro.as_obj().is_some_and(|id| {
        crate::arena::with_obj(id, |o| matches!(o, PyObject::Generator(_))).unwrap_or(false)
    });
    if is_gen {
        return gen_step_raw(coro, PyVal::NONE, exc);
    }
    if let Some(e) = exc {
        inc_ref(e);
        set_thread_exc(Some(e));
    }
    let v = subiter_send(coro, PyVal::NONE);
    if ops::has_exc() {
        GenStep::Raised
    } else if v.is_stop_iter() {
        GenStep::Finished(last_stop_value())
    } else {
        GenStep::Yielded(v, 0)
    }
}

/// Implements `Task.done()` and `Task.result()`.
pub fn task_done(tid: ObjId) -> PyVal {
    let d = crate::arena::with_obj(tid, |__o| match __o {
        PyObject::AsyncTask(t) => t.done,
        _ => true,
    })
    .unwrap_or(true);
    PyVal::from_bool(d)
}

pub fn task_result(tid: ObjId) -> PyVal {
    let (done, res, exc) = (crate::arena::with_obj(tid, |__o| match __o {
        PyObject::AsyncTask(t) => (t.done, t.result, t.exc),
        _ => (true, PyVal::NONE, None),
    }))
    .unwrap_or((true, PyVal::NONE, None));
    if !done {
        return crate::heap::raise_msg("RuntimeError", "Result is not set.");
    }
    if let Some(e) = exc {
        inc_ref(e);
        set_thread_exc(Some(e));
        return PyVal::NONE;
    }
    res
}

// =========================================================================
// PEP 654 `ExceptionGroup` & `BaseExceptionGroup`
// =========================================================================

/// Constructs an `ExceptionGroup(message, exceptions)` or `BaseExceptionGroup(message, exceptions)`.
pub fn construct_exception_group(cls: PyVal, type_name: &str, pos_args: &[PyVal]) -> PyVal {
    if pos_args.len() != 2 {
        return crate::heap::raise_msg(
            "TypeError",
            format!(
                "{type_name}() takes exactly 2 arguments ({} given)",
                pos_args.len()
            ),
        );
    }
    let msg = pos_args[0];
    let excs = ops::collect_iterable(pos_args[1]);
    if ops::has_exc() {
        return PyVal::NONE;
    }
    if excs.is_empty() {
        return crate::heap::raise_msg(
            "ValueError",
            "second argument (exceptions) must be a non-empty sequence",
        );
    }
    {
        let tup = crate::heap::alloc(PyObject::Tuple(excs.clone()));
        crate::heap::alloc(PyObject::Exception(PyException::new(
            cls,
            type_name.to_owned(),
            vec![msg, tup],
            Some(excs),
        )))
    }
}

/// Recursively splits an `ExceptionGroup` or plain exception against `condition` (type or tuple of types),
/// returning a 2-tuple `(matched_or_none, rest_or_none)` per PEP 654!
pub fn exc_group_split(exc: PyVal, cond: PyVal) -> PyVal {
    let (matched, rest) = split_recursive(exc, cond, true);
    if ops::has_exc() {
        return PyVal::NONE;
    }
    crate::heap::alloc(PyObject::Tuple(vec![matched, rest]))
}

/// Implements `eg.split(condition)` method directly on an `ExceptionGroup`.
pub fn exc_group_method_split(eg: PyVal, args: &[PyVal]) -> PyVal {
    let Some(&cond) = args.first() else {
        return crate::heap::raise_msg("TypeError", "split() takes exactly 1 argument");
    };
    let (matched, rest) = split_recursive(eg, cond, false);
    if ops::has_exc() {
        return PyVal::NONE;
    }
    crate::heap::alloc(PyObject::Tuple(vec![matched, rest]))
}

/// Implements `eg.subgroup(condition)` method directly on an `ExceptionGroup`.
pub fn exc_group_method_subgroup(eg: PyVal, args: &[PyVal]) -> PyVal {
    let Some(&cond) = args.first() else {
        return crate::heap::raise_msg("TypeError", "subgroup() takes exactly 1 argument");
    };
    let (matched, _) = split_recursive(eg, cond, false);
    if ops::has_exc() {
        return PyVal::NONE;
    }
    matched
}

pub(super) fn split_recursive(exc: PyVal, cond: PyVal, wrap_plain: bool) -> (PyVal, PyVal) {
    let info = exc.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::Exception(e) => Some((
                e.class,
                e.type_name.clone(),
                e.args.first().copied().unwrap_or(PyVal::NONE),
                e.exceptions.clone(),
            )),
            _ => None,
        }))
        .flatten()
    });

    let Some((cls, tname, msg, maybe_excs)) = info else {
        return (PyVal::NONE, exc);
    };

    // Plain (non-group) exception.
    let Some(sub_excs) = maybe_excs else {
        if ops::exc_matches(exc, cond) {
            if wrap_plain {
                let eg = with_rt(|rt| {
                    let eg_cls = rt.exc_classes.get("ExceptionGroup").copied().unwrap_or(cls);
                    let empty_msg = rt.make_str("");
                    let tup = rt.alloc(PyObject::Tuple(vec![exc]));
                    rt.alloc(PyObject::Exception(PyException::new(
                        eg_cls,
                        "ExceptionGroup".to_owned(),
                        vec![empty_msg, tup],
                        Some(vec![exc]),
                    )))
                });
                return (eg, PyVal::NONE);
            }
            return (exc, PyVal::NONE);
        }
        return (PyVal::NONE, exc);
    };

    // If the group itself matches `cond`, the entire group matches!
    if ops::exc_matches(exc, cond) {
        return (exc, PyVal::NONE);
    }

    let mut matched_list = Vec::new();
    let mut rest_list = Vec::new();
    for sub in sub_excs {
        let (m, r) = split_recursive(sub, cond, false);
        if ops::has_exc() {
            return (PyVal::NONE, PyVal::NONE);
        }
        if !m.is_none() {
            matched_list.push(m);
        }
        if !r.is_none() {
            rest_list.push(r);
        }
    }

    let make_derived = |items: Vec<PyVal>| -> PyVal {
        if items.is_empty() {
            return PyVal::NONE;
        }
        {
            let tup = crate::heap::alloc(PyObject::Tuple(items.clone()));
            crate::heap::alloc(PyObject::Exception(PyException::new(
                cls,
                tname.clone(),
                vec![msg, tup],
                Some(items),
            )))
        }
    };

    (make_derived(matched_list), make_derived(rest_list))
}

// =========================================================================
// PEP 567 `contextvars` Module
// =========================================================================

/// Implements `contextvars.ContextVar(name, *, default=...)`.
pub fn contextvar_new(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let Some(&name_val) = args.first() else {
        return crate::heap::raise_msg(
            "TypeError",
            "ContextVar() missing required 'name' argument",
        );
    };
    let name = fmt::py_str(name_val);
    let default = kw.iter().find(|(k, _)| k == "default").map(|(_, v)| *v);
    let id = NEXT_CTXVAR_ID.fetch_add(1, Ordering::Relaxed);
    crate::heap::alloc(PyObject::ContextVar { id, name, default })
}

/// Implements `var.get([default])`.
pub fn contextvar_get(vid: ObjId, args: &[PyVal]) -> PyVal {
    let (var_id, name, var_default) = (crate::arena::with_obj(vid, |__o| match __o {
        PyObject::ContextVar { id, name, default } => (*id, name.clone(), *default),
        _ => (0, String::new(), None),
    }))
    .unwrap_or((0, String::new(), None));
    if let Some(found) = with_thread(|ts| {
        ts.context_vars
            .iter()
            .find(|&&(k, _)| k == var_id)
            .map(|&(_, v)| v)
    }) {
        return found;
    }
    if let Some(&arg_default) = args.first() {
        return arg_default;
    }
    if let Some(d) = var_default {
        return d;
    }
    crate::heap::raise_msg("LookupError", format!("<ContextVar name='{name}'>"))
}

/// Implements `var.set(value) -> Token`.
pub fn contextvar_set(vid: ObjId, args: &[PyVal]) -> PyVal {
    let Some(&new_val) = args.first() else {
        return crate::heap::raise_msg("TypeError", "set() takes exactly 1 argument");
    };
    let var_id = (crate::arena::with_obj(vid, |__o| match __o {
        PyObject::ContextVar { id, .. } => *id,
        _ => 0,
    }))
    .unwrap_or(0);
    inc_ref(new_val);
    let old_val = with_thread_mut(|ts| {
        if let Some((_, slot)) = ts.context_vars.iter_mut().find(|(k, _)| *k == var_id) {
            Some(std::mem::replace(slot, new_val))
        } else {
            ts.context_vars.push((var_id, new_val));
            None
        }
    });
    crate::heap::alloc(PyObject::ContextToken {
        var_id,
        old_val,
        used: false,
    })
}

/// Implements `var.reset(token)`.
pub fn contextvar_reset(vid: ObjId, args: &[PyVal]) -> PyVal {
    let Some(&tok_val) = args.first() else {
        return crate::heap::raise_msg("TypeError", "reset() takes exactly 1 argument");
    };
    let var_id = (crate::arena::with_obj(vid, |__o| match __o {
        PyObject::ContextVar { id, .. } => *id,
        _ => 0,
    }))
    .unwrap_or(0);
    let tok_info = (|| {
        let Some(tid) = tok_val.as_obj() else {
            return Err("expected a Token instance");
        };
        crate::arena::with_obj_mut(tid, |o| {
            let PyObject::ContextToken {
                var_id: t_var,
                old_val,
                used,
            } = o
            else {
                return Err("expected a Token instance");
            };
            if *t_var != var_id {
                return Err("Token was created by a different ContextVar");
            }
            if *used {
                return Err("Token has already been used once");
            }
            *used = true;
            Ok(*old_val)
        })
        .unwrap_or(Err("expected a Token instance"))
    })();
    let old_val = match tok_info {
        Ok(v) => v,
        Err(msg) => return crate::heap::raise_msg("ValueError", msg),
    };
    if let Some(ov) = old_val {
        inc_ref(ov);
    }
    let replaced = with_thread_mut(|ts| {
        if let Some(pos) = ts.context_vars.iter().position(|&(k, _)| k == var_id) {
            if let Some(ov) = old_val {
                Some(std::mem::replace(&mut ts.context_vars[pos].1, ov))
            } else {
                Some(ts.context_vars.remove(pos).1)
            }
        } else {
            if let Some(ov) = old_val {
                ts.context_vars.push((var_id, ov));
            }
            None
        }
    });
    if let Some(r) = replaced {
        dec_ref(r);
    }
    PyVal::NONE
}

/// Implements `contextvars.Context()`.
pub fn context_new() -> PyVal {
    crate::heap::alloc(PyObject::Context(Vec::new()))
}

/// Implements `contextvars.copy_context()`.
pub fn copy_context() -> PyVal {
    let snap = with_thread(|ts| ts.context_vars.clone());
    crate::heap::alloc(PyObject::Context(snap))
}

/// Implements `ctx.run(callable, *args, **kwargs)`.
pub fn context_run(cid: ObjId, args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let Some(&callee) = args.first() else {
        return crate::heap::raise_msg("TypeError", "run() missing required 'callable' argument");
    };
    let ctx_map = (crate::arena::with_obj(cid, |__o| match __o {
        PyObject::Context(m) => m.clone(),
        _ => Vec::new(),
    }))
    .unwrap_or(Vec::new());
    let prev = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, ctx_map));
    let res = ops::call_value(callee, &args[1..], kw);
    let updated = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, prev));

    // Persist any mutations made during `ctx.run(...)` back into `ctx` with balanced RC.
    for &(_, v) in &updated {
        crate::arena::inc_ref_val(v);
    }
    let old_entries = crate::arena::with_obj_mut(cid, |o| {
        if let PyObject::Context(m) = o {
            std::mem::replace(m, updated)
        } else {
            Vec::new()
        }
    })
    .unwrap_or_default();
    for (_, v) in old_entries {
        dec_ref(v);
    }
    res
}

/// Implements `ctx.copy()`.
pub fn context_copy(cid: ObjId) -> PyVal {
    let entries = (crate::arena::with_obj(cid, |__o| match __o {
        PyObject::Context(m) => m.clone(),
        _ => Vec::new(),
    }))
    .unwrap_or(Vec::new());
    crate::heap::alloc(PyObject::Context(entries))
}

/// Implements `ctx.get(var[, default])`.
pub fn context_get(cid: ObjId, args: &[PyVal]) -> PyVal {
    let Some(&var_val) = args.first() else {
        return crate::heap::raise_msg("TypeError", "get() takes at least 1 argument");
    };
    let default = args.get(1).copied().unwrap_or(PyVal::NONE);
    (|| {
        let var_id = var_val.as_obj().and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::ContextVar { id: vid, .. } => Some(*vid),
                _ => None,
            }))
            .flatten()
        });
        if let Some(vid) = var_id
            && let Some(PyObject::Context(m)) = &crate::arena::snap(cid)
            && let Some(&(_, v)) = m.iter().find(|&&(k, _)| k == vid)
        {
            return v;
        }
        default
    })()
}
