//! Phase 8 Runtime: Resumable Generators, Coroutines (`async`/`await`), Async Generators,
//! cooperative `asyncio` event loop, PEP 654 `ExceptionGroup` / `except*`, and PEP 567 `contextvars`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::fmt;
use crate::heap::{
    PyAsyncTask, PyException, PyGenKind, PyGenState, PyObject, dec_ref, inc_ref, set_thread_exc,
    with_rt, with_thread, with_thread_mut,
};
use crate::ops;
use crate::val::{ObjId, PyVal};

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

fn step_task_coro(coro: PyVal) -> GenStep {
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

fn split_recursive(exc: PyVal, cond: PyVal, wrap_plain: bool) -> (PyVal, PyVal) {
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
