//! Phase 8 Runtime: Resumable Generators, Coroutines (`async`/`await`), Async Generators,
//! cooperative `asyncio` event loop, PEP 654 `ExceptionGroup` / `except*`, and PEP 567 `contextvars`.

mod asyncio_ctx;

#[allow(unused_imports)]
use crate::fmt;
#[allow(unused_imports)]
use crate::heap::{
    PyAsyncTask, PyException, PyGenKind, PyGenState, PyObject, dec_ref, inc_ref, set_thread_exc,
    with_rt, with_thread, with_thread_mut,
};
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::val::{ObjId, PyVal};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicU64, Ordering};
#[allow(unused_imports)]
use std::time::{Duration, Instant};

pub use self::asyncio_ctx::{
    asyncio_create_task, asyncio_gather, asyncio_run, asyncio_sleep, construct_exception_group,
    context_copy, context_get, context_new, context_run, contextvar_get, contextvar_new,
    contextvar_reset, contextvar_set, copy_context, exc_group_method_split,
    exc_group_method_subgroup, exc_group_split, step_coro_with_exc, task_done, task_result,
};
#[allow(unused_imports)]
use self::asyncio_ctx::{split_recursive, step_task_coro};

static NEXT_CTXVAR_ID: AtomicU64 = AtomicU64::new(1);

// =========================================================================
// Generator & Coroutine State Machine Operations
// =========================================================================

/// Allocates a new heap-pinned generator, coroutine, or async generator.
pub fn make_generator(
    resume_func_id: u32,
    kind: u8,
    name: String,
    num_slots: u32,
    init_args: Vec<PyVal>,
) -> PyVal {
    let gen_kind = match kind {
        1 => PyGenKind::Coroutine,
        2 => PyGenKind::AsyncGen,
        _ => PyGenKind::Generator,
    };
    let slot_len = (num_slots as usize).max(init_args.len());
    let mut slots = vec![PyVal::NONE; slot_len];
    for (i, v) in init_args.into_iter().enumerate() {
        slots[i] = v;
    }
    let module_globals = crate::hooks::current_globals_frame();
    crate::heap::alloc(PyObject::Generator(PyGenState {
        kind: gen_kind,
        resume_func_id,
        name,
        state: 0,
        running: false,
        slots,
        return_val: PyVal::NONE,
        module_globals,
    }))
}

/// Reads the current dispatch state of generator `gen_val`.
pub fn gen_get_state(gen_val: PyVal) -> i64 {
    gen_val
        .as_obj()
        .and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::Generator(g) => Some(g.state),
                _ => None,
            }))
            .flatten()
        })
        .unwrap_or(-1)
}

/// Updates the dispatch state of generator `gen_val`.
pub fn gen_set_state(gen_val: PyVal, state: i64) {
    if let Some(id) = gen_val.as_obj() {
        let _ = crate::arena::with_obj_mut(id, |o| {
            if let PyObject::Generator(g) = o {
                g.state = state;
            }
        });
    }
}

/// Loads saved state slot `idx` from generator `gen_val`.
pub fn gen_load_slot(gen_val: PyVal, idx: u32) -> PyVal {
    gen_val
        .as_obj()
        .and_then(|id| {
            crate::arena::with_obj(id, |o| match o {
                PyObject::Generator(g) => g.slots.get(idx as usize).copied(),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or(PyVal::NONE)
}

/// Stores `val` into generator state slot `idx` with balanced reference counting.
pub fn gen_store_slot(gen_val: PyVal, idx: u32, val: PyVal) {
    crate::arena::inc_ref_val(val);
    let old = gen_val.as_obj().and_then(|id| {
        crate::arena::with_obj_mut(id, |o| {
            if let PyObject::Generator(g) = o {
                let i = idx as usize;
                if i >= g.slots.len() {
                    g.slots.resize(i + 1, PyVal::NONE);
                }
                return Some(std::mem::replace(&mut g.slots[i], val));
            }
            None
        })
        .flatten()
    });
    if let Some(o) = old {
        dec_ref(o);
    }
}

/// Marks generator `gen_val` exhausted (`state = -1`), saves `ret_val`, and returns `STOP_ITER`.
pub fn gen_finish(gen_val: PyVal, ret_val: PyVal) -> PyVal {
    crate::arena::inc_ref_val(ret_val);
    let old = gen_val.as_obj().and_then(|id| {
        crate::arena::with_obj_mut(id, |o| {
            if let PyObject::Generator(g) = o {
                g.state = -1;
                return Some(std::mem::replace(&mut g.return_val, ret_val));
            }
            None
        })
        .flatten()
    });
    if let Some(o) = old {
        dec_ref(o);
    }
    PyVal::STOP_ITER
}

/// Outcome of a single step of a resumable generator/coroutine state machine.
#[derive(Debug)]
pub enum GenStep {
    /// Suspended at a `yield` or `await` point with `(yielded_val, saved_state_id)`.
    Yielded(PyVal, i64),
    /// Completed normally with `return ret_val` (or already exhausted).
    Finished(PyVal),
    /// Raised an uncaught exception (now stored in calling thread's `pending_exc`).
    Raised,
}

/// Executes one step of `gen_val`, optionally injecting `injected_exc` at the current suspend point.
pub fn gen_step_raw(gen_val: PyVal, sent: PyVal, injected_exc: Option<PyVal>) -> GenStep {
    let Some(gid) = gen_val.as_obj() else {
        {
            crate::heap::raise_msg("TypeError", "object is not a generator");
        };
        return GenStep::Raised;
    };

    enum Prep {
        Run(crate::heap::CompiledThunk, Option<PyVal>),
        AlreadyFinished,
        RaiseUnstarted(PyVal),
        Err,
    }

    let prep = (|| {
        let Some((state, running, resume_fn_id, mod_globals)) =
            crate::arena::with_obj(gid, |o| match o {
                PyObject::Generator(g) => {
                    Some((g.state, g.running, g.resume_func_id, g.module_globals))
                }
                _ => None,
            })
            .flatten()
        else {
            crate::heap::raise_msg("TypeError", "object is not a generator");
            return Prep::Err;
        };
        if running {
            crate::heap::raise_msg("ValueError", "generator already executing");
            return Prep::Err;
        }
        if state < 0 {
            if let Some(exc) = injected_exc {
                crate::arena::inc_ref_val(exc);
                set_thread_exc(Some(exc));
                return Prep::Err;
            }
            return Prep::AlreadyFinished;
        }
        if state == 0 {
            if let Some(exc) = injected_exc {
                let _ = crate::arena::with_obj_mut(gid, |o| {
                    if let PyObject::Generator(g) = o {
                        g.state = -1;
                    }
                });
                return Prep::RaiseUnstarted(exc);
            }
            if !sent.is_none() {
                crate::heap::raise_msg(
                    "TypeError",
                    "can't send non-None value to a just-started generator",
                );
                return Prep::Err;
            }
        }
        let Some(thunk) = with_rt(|rt| rt.thunks.get(&resume_fn_id).copied()) else {
            crate::heap::raise_msg("RuntimeError", "missing compiled generator resume thunk");
            return Prep::Err;
        };
        let _ = crate::arena::with_obj_mut(gid, |o| {
            if let PyObject::Generator(g) = o {
                g.running = true;
            }
        });
        Prep::Run(thunk, mod_globals)
    })();

    match prep {
        Prep::Err => GenStep::Raised,
        Prep::AlreadyFinished => GenStep::Finished(PyVal::NONE),
        Prep::RaiseUnstarted(exc) => {
            inc_ref(exc);
            set_thread_exc(Some(exc));
            GenStep::Raised
        }
        Prep::Run(thunk, mod_globals) => {
            if let Some(exc) = injected_exc {
                inc_ref(exc);
                set_thread_exc(Some(exc));
            }
            crate::hooks::push_globals_frame_opt(mod_globals);
            let args = [gen_val.to_bits(), sent.to_bits()];
            let raw = thunk(args.as_ptr(), 2);
            crate::hooks::pop_globals_frame();
            let res = PyVal::from_bits(raw);
            let raised = ops::has_exc();
            let (new_state, ret_val) = crate::arena::with_obj_mut(gid, |o| {
                if let PyObject::Generator(g) = o {
                    g.running = false;
                    if raised {
                        g.state = -1;
                    }
                    return (g.state, g.return_val);
                }
                (-1, PyVal::NONE)
            })
            .unwrap_or((-1, PyVal::NONE));

            if raised {
                GenStep::Raised
            } else if res.is_stop_iter() {
                GenStep::Finished(ret_val)
            } else {
                GenStep::Yielded(res, new_state)
            }
        }
    }
}

/// Raises a `StopIteration` carrying `ret_val` as `.value` (and `.args`).
pub fn raise_stop_iteration(ret_val: PyVal) -> PyVal {
    with_rt(|rt| {
        let cls = rt
            .exc_classes
            .get("StopIteration")
            .copied()
            .unwrap_or(PyVal::NONE);
        let args = if ret_val.is_none() {
            Vec::new()
        } else {
            vec![ret_val]
        };
        let exc = rt.alloc(PyObject::Exception(PyException::new(
            cls,
            "StopIteration".to_owned(),
            args,
            None,
        )));
        rt.inc_ref_val(exc);
        set_thread_exc(Some(exc));
    });
    PyVal::NONE
}

/// Advances generator `gen_val` for `next()` / `for` loops, returning `STOP_ITER` on finish.
pub fn gen_next_for_iter(gen_val: PyVal) -> PyVal {
    match gen_step_raw(gen_val, PyVal::NONE, None) {
        GenStep::Yielded(v, _) => v,
        GenStep::Finished(ret) => {
            set_last_stop_value(ret);
            PyVal::STOP_ITER
        }
        GenStep::Raised => PyVal::NONE,
    }
}

/// Implements `gen.send(value)`.
pub fn gen_send(gen_val: PyVal, sent: PyVal) -> PyVal {
    match gen_step_raw(gen_val, sent, None) {
        GenStep::Yielded(v, _) => v,
        GenStep::Finished(ret) => {
            set_last_stop_value(ret);
            raise_stop_iteration(ret)
        }
        GenStep::Raised => PyVal::NONE,
    }
}

/// Implements `gen.throw(typ[, val[, tb]])`.
pub fn gen_throw(gen_val: PyVal, args: &[PyVal]) -> PyVal {
    let Some(&first) = args.first() else {
        return crate::heap::raise_msg("TypeError", "throw() takes at least 1 argument");
    };
    let exc_inst = materialize_exception(first, args.get(1).copied());
    if ops::has_exc() {
        return PyVal::NONE;
    }
    match gen_step_raw(gen_val, PyVal::NONE, Some(exc_inst)) {
        GenStep::Yielded(v, _) => v,
        GenStep::Finished(ret) => {
            set_last_stop_value(ret);
            raise_stop_iteration(ret)
        }
        GenStep::Raised => PyVal::NONE,
    }
}

/// Implements `gen.close()`.
pub fn gen_close(gen_val: PyVal) -> PyVal {
    let state = gen_get_state(gen_val);
    if state <= 0 {
        gen_set_state(gen_val, -1);
        return PyVal::NONE;
    }
    let gen_exit = with_rt(|rt| {
        let cls = rt
            .exc_classes
            .get("GeneratorExit")
            .copied()
            .unwrap_or(PyVal::NONE);
        rt.alloc(PyObject::Exception(PyException::new(
            cls,
            "GeneratorExit".to_owned(),
            Vec::new(),
            None,
        )))
    });
    match gen_step_raw(gen_val, PyVal::NONE, Some(gen_exit)) {
        GenStep::Yielded(_, _) => {
            crate::heap::raise_msg("RuntimeError", "generator ignored GeneratorExit")
        }
        GenStep::Finished(_) => PyVal::NONE,
        GenStep::Raised => {
            let cur = ops::get_exc();
            let (ge_cls, si_cls) = with_rt(|rt| {
                (
                    rt.exc_classes.get("GeneratorExit").copied(),
                    rt.exc_classes.get("StopIteration").copied(),
                )
            });
            let suppress = ge_cls.is_some_and(|c| ops::exc_matches(cur, c))
                || si_cls.is_some_and(|c| ops::exc_matches(cur, c));
            if suppress {
                ops::clear_exc();
            }
            PyVal::NONE
        }
    }
}

fn materialize_exception(typ_or_inst: PyVal, val: Option<PyVal>) -> PyVal {
    let is_exc_inst = typ_or_inst.as_obj().is_some_and(|id| {
        crate::arena::with_obj(id, |o| matches!(o, PyObject::Exception(_))).unwrap_or(false)
    });
    if is_exc_inst {
        return typ_or_inst;
    }
    let is_cls = typ_or_inst.as_obj().is_some_and(|id| {
        crate::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
    });
    if is_cls {
        if let Some(v) = val
            && !v.is_none()
        {
            let v_is_exc = v.as_obj().is_some_and(|id| {
                crate::arena::with_obj(id, |o| matches!(o, PyObject::Exception(_))).unwrap_or(false)
            });
            if v_is_exc {
                return v;
            }
            return ops::call_value(typ_or_inst, &[v], &[]);
        }
        return ops::call_value(typ_or_inst, &[], &[]);
    }
    crate::heap::raise_msg(
        "TypeError",
        "exceptions must be classes or instances deriving from BaseException",
    )
}

/// Stores the `StopIteration.value` from the most recently exhausted sub-generator/awaitable.
#[inline]
pub fn set_last_stop_value(val: PyVal) {
    with_thread_mut(|ts| {
        ts.last_stop_value = val;
    });
}

/// Reads the `StopIteration.value` from the most recently exhausted sub-generator/awaitable.
#[inline]
pub fn last_stop_value() -> PyVal {
    with_thread(|ts| ts.last_stop_value)
}

/// Converts `val` into an awaitable iterator for `await val` (PEP 492).
pub fn get_awaitable(val: PyVal) -> PyVal {
    enum AwaitKind {
        Direct,
        CustomAwait(PyVal),
        CustomNativeAwait(PyVal),
        NotAwaitable,
    }
    let kind = (|| {
        let Some(id) = val.as_obj() else {
            return AwaitKind::NotAwaitable;
        };
        match &crate::arena::snap(id) {
            Some(PyObject::Generator(g)) if g.kind == PyGenKind::Coroutine => AwaitKind::Direct,
            Some(PyObject::AsyncGenANext(_))
            | Some(PyObject::AsyncSleep { .. })
            | Some(PyObject::AsyncTask(_))
            | Some(PyObject::AsyncGather(_)) => AwaitKind::Direct,
            Some(PyObject::Instance(inst)) => {
                match crate::heap::class_lookup_arena(inst.class, "__await__") {
                    Some(m) => AwaitKind::CustomAwait(m),
                    None => AwaitKind::NotAwaitable,
                }
            }
            Some(PyObject::NativeObj { attrs, .. }) => {
                match attrs.iter().find(|(k, _)| k == "__await__") {
                    Some((_, m)) => AwaitKind::CustomNativeAwait(*m),
                    None => AwaitKind::NotAwaitable,
                }
            }
            _ => AwaitKind::NotAwaitable,
        }
    })();

    match kind {
        AwaitKind::Direct => val,
        AwaitKind::CustomAwait(m) => {
            let res = ops::call_value(m, &[val], &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            ops::py_get_iter(res)
        }
        AwaitKind::CustomNativeAwait(m) => {
            let res = ops::call_value(m, &[], &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            ops::py_get_iter(res)
        }
        AwaitKind::NotAwaitable => {
            crate::heap::raise_msg("TypeError", "object can't be used in 'await' expression")
        }
    }
}

/// Steps a `yield from` / `await` sub-iterator (forwarding `.send()`, `.throw()`, and `.close()`).
pub fn subiter_send(sub: PyVal, sent: PyVal) -> PyVal {
    // 1. Check if outer generator received an injected exception via `.throw()` or `.close()`.
    if ops::has_exc() {
        let exc = ops::get_exc();
        inc_ref(exc);
        ops::clear_exc();

        let sub_is_gen = sub.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Generator(_))).unwrap_or(false)
        });
        if sub_is_gen {
            let ge_cls = with_rt(|rt| rt.exc_classes.get("GeneratorExit").copied());
            let is_gen_exit = ge_cls.is_some_and(|c| ops::exc_matches(exc, c));
            if is_gen_exit {
                let _ = gen_close(sub);
                if !ops::has_exc() {
                    set_thread_exc(Some(exc));
                } else {
                    dec_ref(exc);
                }
                return PyVal::NONE;
            }
            let res = match gen_step_raw(sub, PyVal::NONE, Some(exc)) {
                GenStep::Yielded(v, _) => v,
                GenStep::Finished(ret) => {
                    set_last_stop_value(ret);
                    PyVal::STOP_ITER
                }
                GenStep::Raised => PyVal::NONE,
            };
            dec_ref(exc);
            return res;
        }

        // Check if `sub` (or its wrapped `PyIter::Custom` target) exposes a native `.throw(exc)` hook.
        let custom_throw: Option<PyVal> = sub.as_obj().and_then(|id| {
            let target = crate::arena::with_obj(id, |o| match o {
                PyObject::Iterator(crate::heap::PyIter::Custom(inner)) => Some(*inner),
                PyObject::NativeObj { .. } => Some(sub),
                _ => None,
            })
            .flatten()?;
            let tid = target.as_obj()?;
            crate::arena::with_obj(tid, |o| match o {
                PyObject::NativeObj { attrs, .. } => {
                    attrs.iter().find(|(k, _)| k == "throw").map(|(_, m)| *m)
                }
                _ => None,
            })
            .flatten()
        });
        if let Some(throw_m) = custom_throw {
            let res = ops::call_value(throw_m, &[exc], &[]);
            dec_ref(exc);
            return res;
        }

        // Plain iterator or non-generator awaitable: re-arm exception so outer unwinds.
        set_thread_exc(Some(exc));
        return PyVal::NONE;
    }

    // 2. Normal step: dispatch by sub-iterator kind.
    enum SubKind {
        Gen,
        AsyncGenANext(PyVal),
        Sleep { done: bool },
        Task(ObjId),
        Gather(Vec<ObjId>),
        Other,
    }

    let kind = (|| {
        let Some(id) = sub.as_obj() else {
            return SubKind::Other;
        };
        crate::arena::with_obj_mut(id, |o| match o {
            PyObject::Generator(_) => SubKind::Gen,
            PyObject::AsyncGenANext(agen) => SubKind::AsyncGenANext(*agen),
            PyObject::AsyncSleep { done, .. } => {
                let was_done = *done;
                if !was_done {
                    *done = true;
                }
                SubKind::Sleep { done: was_done }
            }
            PyObject::AsyncTask(_) => SubKind::Task(id),
            PyObject::AsyncGather(ids) => SubKind::Gather(ids.clone()),
            _ => SubKind::Other,
        })
        .unwrap_or(SubKind::Other)
    })();

    match kind {
        SubKind::Gen => match gen_step_raw(sub, sent, None) {
            GenStep::Yielded(v, _) => v,
            GenStep::Finished(ret) => {
                set_last_stop_value(ret);
                PyVal::STOP_ITER
            }
            GenStep::Raised => PyVal::NONE,
        },
        SubKind::AsyncGenANext(agen) => match gen_step_raw(agen, sent, None) {
            GenStep::Yielded(v, state_id) => {
                if (state_id & 1) == 1 {
                    // Async generator paused at an inner `await`: bubble token up to event loop!
                    v
                } else {
                    // Async generator paused at `yield v`: complete `await agen.__anext__()` with `v`!
                    set_last_stop_value(v);
                    PyVal::STOP_ITER
                }
            }
            GenStep::Finished(_) => {
                {
                    crate::heap::raise_msg("StopAsyncIteration", "");
                };
                PyVal::NONE
            }
            GenStep::Raised => PyVal::NONE,
        },
        SubKind::Sleep { done } => {
            if done {
                set_last_stop_value(PyVal::NONE);
                PyVal::STOP_ITER
            } else {
                sub
            }
        }
        SubKind::Task(tid) => {
            let (done, result, exc) = (crate::arena::with_obj(tid, |__o| match __o {
                PyObject::AsyncTask(t) => (t.done, t.result, t.exc),
                _ => (true, PyVal::NONE, None),
            }))
            .unwrap_or((true, PyVal::NONE, None));
            if !done {
                return sub;
            }
            if let Some(e) = exc {
                inc_ref(e);
                set_thread_exc(Some(e));
                return PyVal::NONE;
            }
            set_last_stop_value(result);
            PyVal::STOP_ITER
        }
        SubKind::Gather(task_ids) => {
            let mut results = Vec::with_capacity(task_ids.len());
            for &tid in &task_ids {
                let (done, result, exc) = (crate::arena::with_obj(tid, |__o| match __o {
                    PyObject::AsyncTask(t) => (t.done, t.result, t.exc),
                    _ => (true, PyVal::NONE, None),
                }))
                .unwrap_or((true, PyVal::NONE, None));
                if let Some(e) = exc {
                    inc_ref(e);
                    set_thread_exc(Some(e));
                    return PyVal::NONE;
                }
                if !done {
                    return PyVal::from_obj(tid);
                }
                results.push(result);
            }
            let list = crate::heap::make_list(results);
            set_last_stop_value(list);
            PyVal::STOP_ITER
        }
        SubKind::Other => {
            set_last_stop_value(PyVal::NONE);
            ops::py_iter_next(sub)
        }
    }
}

/// Creates the `__anext__()` awaitable for an async generator object.
pub fn async_gen_anext(agen: PyVal) -> PyVal {
    crate::heap::alloc(PyObject::AsyncGenANext(agen))
}

// =========================================================================
// Cooperative `asyncio` Event Loop
// =========================================================================

fn spawn_task_internal(coro: PyVal) -> ObjId {
    let ctx_snap = with_thread(|ts| ts.context_vars.clone());
    let task_val = crate::heap::alloc(PyObject::AsyncTask(Box::new(PyAsyncTask {
        coro,
        done: false,
        result: PyVal::NONE,
        exc: None,
        wake_at: None,
        waiting_on: None,
        context: ctx_snap,
    })));
    let tid = task_val.as_obj().unwrap_or(ObjId(0));
    inc_ref(task_val);
    with_thread_mut(|ts| {
        ts.event_loop_tasks.push(tid);
    });
    tid
}
