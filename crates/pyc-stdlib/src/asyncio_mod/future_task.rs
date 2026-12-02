//! Asyncio `Future` and `Task` state machines and Python wrappers.

#[allow(unused_imports)]
use super::*;

#[derive(Clone)]
pub(super) enum FutureStatus {
    Pending,
    Finished(PyVal),
    Failed(PyVal),
    Cancelled(Option<String>),
}

pub(super) struct FutureInner {
    pub(super) status: FutureStatus,
    pub(super) done_callbacks: Vec<PyVal>,
    pub(super) rust_waiters: Vec<LoopOnceFn>,
    pub(super) self_val: PyVal,
    pub(super) on_cancel: Option<CancelHookFn>,
    pub(super) task_cancel_delegate: Option<TaskCancelFn>,
}

pub(super) struct FutureState {
    pub(super) loop_state: Arc<LoopState>,
    pub(super) inner: Mutex<FutureInner>,
}

pub(super) struct FutureHandle(pub(super) Arc<FutureState>);
pub(super) struct FutureWaitToken(pub(super) Arc<FutureState>);
pub(super) struct YieldOnceToken;

impl FutureState {
    pub(super) fn new(loop_state: Arc<LoopState>) -> Arc<Self> {
        Arc::new(Self {
            loop_state,
            inner: Mutex::new(FutureInner {
                status: FutureStatus::Pending,
                done_callbacks: Vec::new(),
                rust_waiters: Vec::new(),
                self_val: PyVal::NONE,
                on_cancel: None,
                task_cancel_delegate: None,
            }),
        })
    }

    pub(super) fn set_self_val(&self, v: PyVal) {
        if let Ok(mut g) = self.inner.lock() {
            g.self_val = v;
        }
    }

    pub(super) fn self_val(&self) -> PyVal {
        self.inner
            .lock()
            .ok()
            .map(|g| g.self_val)
            .unwrap_or(PyVal::NONE)
    }

    pub(super) fn set_on_cancel<F>(&self, f: F)
    where
        F: Fn(Option<&str>) + Send + Sync + 'static,
    {
        if let Ok(mut g) = self.inner.lock() {
            g.on_cancel = Some(Arc::new(f));
        }
    }

    pub(super) fn set_task_cancel_delegate<F>(&self, f: F)
    where
        F: Fn(Option<String>) -> bool + Send + Sync + 'static,
    {
        if let Ok(mut g) = self.inner.lock() {
            g.task_cancel_delegate = Some(Arc::new(f));
        }
    }

    pub(super) fn is_done(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .map(|g| !matches!(g.status, FutureStatus::Pending))
            .unwrap_or(true)
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .map(|g| matches!(g.status, FutureStatus::Cancelled(_)))
            .unwrap_or(false)
    }

    pub(super) fn finish_with(&self, new_status: FutureStatus) -> bool {
        let (cbs, waiters, self_val) = {
            let Ok(mut g) = self.inner.lock() else {
                return false;
            };
            if !matches!(g.status, FutureStatus::Pending) {
                return false;
            }
            match &new_status {
                FutureStatus::Finished(v) | FutureStatus::Failed(v) => {
                    pin(*v);
                }
                _ => {}
            }
            g.status = new_status;
            (
                std::mem::take(&mut g.done_callbacks),
                std::mem::take(&mut g.rust_waiters),
                g.self_val,
            )
        };
        for w in waiters {
            self.loop_state.schedule_ready(ReadyItem::RustFn {
                func: w,
                cancelled: Arc::new(AtomicBool::new(false)),
            });
        }
        for cb in cbs {
            self.loop_state.schedule_ready(ReadyItem::PyCallback {
                func: cb,
                args: vec![self_val],
                cancelled: Arc::new(AtomicBool::new(false)),
            });
        }
        self.loop_state.reactor.wake();
        true
    }

    pub(super) fn set_result(&self, val: PyVal) -> Result<(), &'static str> {
        if self.finish_with(FutureStatus::Finished(val)) {
            Ok(())
        } else {
            Err("invalid state")
        }
    }

    pub(super) fn set_exception(&self, exc: PyVal) -> Result<(), &'static str> {
        if self.finish_with(FutureStatus::Failed(exc)) {
            Ok(())
        } else {
            Err("invalid state")
        }
    }

    pub(super) fn cancel(&self, msg: Option<String>) -> bool {
        let delegate = self
            .inner
            .lock()
            .ok()
            .and_then(|g| g.task_cancel_delegate.clone());
        if let Some(d) = delegate {
            return d(msg);
        }
        let hook = self.inner.lock().ok().and_then(|g| g.on_cancel.clone());
        if !self.finish_with(FutureStatus::Cancelled(msg.clone())) {
            return false;
        }
        if let Some(h) = hook {
            h(msg.as_deref());
        }
        true
    }

    pub(super) fn add_rust_waiter<F>(&self, f: F)
    where
        F: FnOnce(&Arc<LoopState>) + Send + 'static,
    {
        let already_done = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if matches!(g.status, FutureStatus::Pending) {
                g.rust_waiters.push(Box::new(f));
                return;
            }
            true
        };
        if already_done {
            self.loop_state.schedule_ready(ReadyItem::RustFn {
                func: Box::new(f),
                cancelled: Arc::new(AtomicBool::new(false)),
            });
        }
    }

    pub(super) fn add_done_callback(&self, cb: PyVal) {
        pin(cb);
        let done_self = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if matches!(g.status, FutureStatus::Pending) {
                g.done_callbacks.push(cb);
                None
            } else {
                Some(g.self_val)
            }
        };
        if let Some(sv) = done_self {
            self.loop_state.schedule_ready(ReadyItem::PyCallback {
                func: cb,
                args: vec![sv],
                cancelled: Arc::new(AtomicBool::new(false)),
            });
        }
    }

    pub(super) fn remove_done_callback(&self, cb: PyVal) -> usize {
        let Ok(mut g) = self.inner.lock() else {
            return 0;
        };
        let before = g.done_callbacks.len();
        g.done_callbacks.retain(|&x| x.to_bits() != cb.to_bits());
        before - g.done_callbacks.len()
    }

    pub(super) fn get_result_or_raise(&self) -> PyVal {
        let st = self
            .inner
            .lock()
            .ok()
            .map(|g| g.status.clone())
            .unwrap_or(FutureStatus::Pending);
        match st {
            FutureStatus::Pending => {
                let _ = ensure_exc_subclass("InvalidStateError", "Exception");
                raise_exc("InvalidStateError", "Result is not set.")
            }
            FutureStatus::Finished(v) => v,
            FutureStatus::Failed(exc) => {
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
            FutureStatus::Cancelled(msg) => {
                let exc = make_cancelled_exc(msg.as_deref());
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
        }
    }

    pub(super) fn get_exception_or_raise(&self) -> PyVal {
        let st = self
            .inner
            .lock()
            .ok()
            .map(|g| g.status.clone())
            .unwrap_or(FutureStatus::Pending);
        match st {
            FutureStatus::Pending => {
                let _ = ensure_exc_subclass("InvalidStateError", "Exception");
                raise_exc("InvalidStateError", "Exception is not set.")
            }
            FutureStatus::Finished(_) => PyVal::NONE,
            FutureStatus::Failed(exc) => exc,
            FutureStatus::Cancelled(msg) => {
                let exc = make_cancelled_exc(msg.as_deref());
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
        }
    }

    pub(super) fn status_snapshot(&self) -> FutureStatus {
        self.inner
            .lock()
            .ok()
            .map(|g| g.status.clone())
            .unwrap_or(FutureStatus::Pending)
    }
}

/// Builds the `__await__()` iterator for any `Future` or `Task`.
pub(super) fn make_future_await_iter(fut: Arc<FutureState>) -> PyVal {
    let f_next = Arc::clone(&fut);
    let next_fn = make_fn("__next__", move |_, _| {
        match f_next.status_snapshot() {
            FutureStatus::Pending => {
                // Yield a wait token so the driving Task registers a waiter on `f_next`.
                make_native_obj_with(
                    "_FutureWaitToken",
                    Vec::new(),
                    FutureWaitToken(Arc::clone(&f_next)),
                )
            }
            FutureStatus::Finished(v) => {
                coro::set_last_stop_value(v);
                PyVal::STOP_ITER
            }
            FutureStatus::Failed(exc) => {
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
            FutureStatus::Cancelled(msg) => {
                let exc = make_cancelled_exc(msg.as_deref());
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
        }
    });

    let throw_fn = make_fn("throw", move |args, _| {
        if let Some(&exc) = args.first() {
            inc_ref(exc);
            set_thread_exc(Some(exc));
        }
        PyVal::NONE
    });

    let self_holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sh = Arc::clone(&self_holder);
    let iter_fn = make_fn("__iter__", move |_, _| {
        sh.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let iter_obj = make_native_obj(
        "_FutureIter",
        vec![
            ("__iter__".to_owned(), iter_fn),
            ("__next__".to_owned(), next_fn),
            ("throw".to_owned(), throw_fn),
        ],
    );
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(iter_obj);
    }
    iter_obj
}

pub(super) fn wrap_future_obj(fut: Arc<FutureState>) -> PyVal {
    let f = Arc::clone(&fut);
    let done_fn = make_fn("done", move |_, _| PyVal::from_bool(f.is_done()));

    let f = Arc::clone(&fut);
    let cancelled_fn = make_fn("cancelled", move |_, _| PyVal::from_bool(f.is_cancelled()));

    let f = Arc::clone(&fut);
    let result_fn = make_fn("result", move |_, _| f.get_result_or_raise());

    let f = Arc::clone(&fut);
    let exception_fn = make_fn("exception", move |_, _| f.get_exception_or_raise());

    let f = Arc::clone(&fut);
    let set_result_fn = make_fn("set_result", move |args, _| {
        let val = args.first().copied().unwrap_or(PyVal::NONE);
        if let Err(msg) = f.set_result(val) {
            let _ = ensure_exc_subclass("InvalidStateError", "Exception");
            return raise_exc("InvalidStateError", msg);
        }
        PyVal::NONE
    });

    let f = Arc::clone(&fut);
    let set_exception_fn = make_fn("set_exception", move |args, _| {
        let Some(&arg) = args.first() else {
            return raise_exc("TypeError", "set_exception() missing 1 required argument");
        };
        let exc = materialize_exc(arg);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if let Err(msg) = f.set_exception(exc) {
            let _ = ensure_exc_subclass("InvalidStateError", "Exception");
            return raise_exc("InvalidStateError", msg);
        }
        PyVal::NONE
    });

    let f = Arc::clone(&fut);
    let cancel_fn = make_fn("cancel", move |args, kw| {
        let msg = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "msg"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        PyVal::from_bool(f.cancel(msg))
    });

    let f = Arc::clone(&fut);
    let add_cb_fn = make_fn("add_done_callback", move |args, _| {
        let Some(&cb) = args.first() else {
            return raise_exc("TypeError", "add_done_callback() missing callback");
        };
        f.add_done_callback(cb);
        PyVal::NONE
    });

    let f = Arc::clone(&fut);
    let rem_cb_fn = make_fn("remove_done_callback", move |args, _| {
        let Some(&cb) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(f.remove_done_callback(cb) as i64)
    });

    let f = Arc::clone(&fut);
    let get_loop_fn = make_fn("get_loop", move |_, _| {
        wrap_loop_obj(Arc::clone(&f.loop_state))
    });

    let f = Arc::clone(&fut);
    let await_fn = make_fn("__await__", move |_, _| {
        make_future_await_iter(Arc::clone(&f))
    });

    let f = Arc::clone(&fut);
    let iter_fn = make_fn("__iter__", move |_, _| {
        make_future_await_iter(Arc::clone(&f))
    });

    let obj = make_native_obj_with(
        "Future",
        vec![
            ("done".to_owned(), done_fn),
            ("cancelled".to_owned(), cancelled_fn),
            ("result".to_owned(), result_fn),
            ("exception".to_owned(), exception_fn),
            ("set_result".to_owned(), set_result_fn),
            ("set_exception".to_owned(), set_exception_fn),
            ("cancel".to_owned(), cancel_fn),
            ("add_done_callback".to_owned(), add_cb_fn),
            ("remove_done_callback".to_owned(), rem_cb_fn),
            ("get_loop".to_owned(), get_loop_fn),
            ("__await__".to_owned(), await_fn),
            ("__iter__".to_owned(), iter_fn),
        ],
        FutureHandle(Arc::clone(&fut)),
    );
    fut.set_self_val(obj);
    obj
}

pub(super) fn materialize_exc(arg: PyVal) -> PyVal {
    let is_exc = arg.as_obj().is_some_and(|id| {
        pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Exception(_))).unwrap_or(false)
    });
    if is_exc {
        return arg;
    }
    let is_cls = arg.as_obj().is_some_and(|id| {
        pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
    });
    if is_cls {
        return ops::call_value(arg, &[], &[]);
    }
    raise_exc(
        "TypeError",
        "exception must be an Exception class or instance",
    )
}

// =========================================================================
// `Task` (Coroutine Driver with PEP 567 `contextvars` & `CancelledError`)
// =========================================================================

pub(super) struct TaskInner {
    pub(super) name: String,
    pub(super) coro: PyVal,
    pub(super) context: Vec<(u64, PyVal)>,
    pub(super) fut_waiter: Option<Arc<FutureState>>,
    pub(super) must_cancel: bool,
    pub(super) cancel_msg: Option<String>,
    pub(super) num_cancels_requested: usize,
    pub(super) scheduled: bool,
}

pub(super) struct TaskState {
    pub(super) future: Arc<FutureState>,
    pub(super) inner: Mutex<TaskInner>,
}

pub(super) struct TaskHandle(pub(super) Arc<TaskState>);

impl TaskState {
    pub(super) fn spawn(
        loop_state: Arc<LoopState>,
        coro_in: PyVal,
        name: Option<String>,
    ) -> Arc<Self> {
        let coro = coro::get_awaitable(coro_in);
        pin(coro);
        let ctx_snap = with_thread(|ts| ts.context_vars.clone());
        for &(_, v) in &ctx_snap {
            pin(v);
        }
        let id = TASK_ID_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let task_name = name.unwrap_or_else(|| format!("Task-{id}"));
        let fut = FutureState::new(Arc::clone(&loop_state));
        let task = Arc::new(Self {
            future: fut,
            inner: Mutex::new(TaskInner {
                name: task_name,
                coro,
                context: ctx_snap,
                fut_waiter: None,
                must_cancel: false,
                cancel_msg: None,
                num_cancels_requested: 0,
                scheduled: true,
            }),
        });
        let weak_task = Arc::downgrade(&task);
        task.future.set_task_cancel_delegate(move |msg| {
            weak_task.upgrade().is_some_and(|t| t.cancel(msg))
        });
        loop_state.register_task(&task);
        loop_state.schedule_ready(ReadyItem::StepTask(Arc::clone(&task)));
        task
    }

    pub(super) fn cancel(self: &Arc<Self>, msg: Option<String>) -> bool {
        if self.future.is_done() {
            return false;
        }
        let waiter_opt = {
            let Ok(mut g) = self.inner.lock() else {
                return false;
            };
            g.num_cancels_requested += 1;
            g.cancel_msg = msg.clone();
            g.fut_waiter.clone()
        };
        if let Some(waiter) = waiter_opt
            && waiter.cancel(msg.clone())
        {
            return true;
        }
        // Not awaiting a cancellable future (or waiter already completed): mark must_cancel.
        let need_schedule = {
            let Ok(mut g) = self.inner.lock() else {
                return false;
            };
            g.must_cancel = true;
            if !g.scheduled && g.fut_waiter.is_none() {
                g.scheduled = true;
                true
            } else {
                false
            }
        };
        if need_schedule {
            self.future
                .loop_state
                .schedule_ready(ReadyItem::StepTask(Arc::clone(self)));
        }
        true
    }

    pub(super) fn step(self: &Arc<Self>, loop_state: &Arc<LoopState>) {
        if self.future.is_done() {
            return;
        }
        let (coro, task_ctx, injected_exc) = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            g.scheduled = false;
            g.fut_waiter = None;
            let exc = if g.must_cancel {
                g.must_cancel = false;
                Some(make_cancelled_exc(g.cancel_msg.as_deref()))
            } else {
                None
            };
            (g.coro, std::mem::take(&mut g.context), exc)
        };

        let prev_task = loop_state
            .current_task
            .lock()
            .ok()
            .and_then(|mut cur| cur.replace(Arc::clone(self)));
        let saved_ctx = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, task_ctx));

        let res = coro::step_coro_with_exc(coro, injected_exc);

        let updated_ctx = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, saved_ctx));
        if let Ok(mut cur) = loop_state.current_task.lock() {
            *cur = prev_task;
        }
        if let Ok(mut g) = self.inner.lock() {
            g.context = updated_ctx;
        }

        match res {
            GenStep::Finished(val) => {
                let _ = self.future.finish_with(FutureStatus::Finished(val));
            }
            GenStep::Raised => {
                let exc = take_pending_exc();
                if is_cancelled_error(exc) {
                    let msg = fmt::py_str(exc);
                    let opt = if msg.is_empty() { None } else { Some(msg) };
                    dec_ref(exc);
                    let _ = self.future.finish_with(FutureStatus::Cancelled(opt));
                } else {
                    let _ = self.future.finish_with(FutureStatus::Failed(exc));
                    dec_ref(exc);
                }
            }
            GenStep::Yielded(tok, _) => {
                // 1. Awaited a `Future` or `Task` (via `FutureWaitToken`)!
                if let Some(wait_tok) = extract_payload::<FutureWaitToken>(tok) {
                    let awaited = Arc::clone(&wait_tok.0);
                    let cancel_now = {
                        let Ok(mut g) = self.inner.lock() else {
                            return;
                        };
                        if g.must_cancel {
                            g.must_cancel = false;
                            let m = g.cancel_msg.clone();
                            g.fut_waiter = Some(Arc::clone(&awaited));
                            Some(m)
                        } else {
                            g.fut_waiter = Some(Arc::clone(&awaited));
                            None
                        }
                    };
                    let task_c = Arc::clone(self);
                    awaited.add_rust_waiter(move |lp| {
                        let should_sched = if let Ok(mut g) = task_c.inner.lock() {
                            g.fut_waiter = None;
                            if !g.scheduled {
                                g.scheduled = true;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if should_sched {
                            lp.schedule_ready(ReadyItem::StepTask(task_c));
                        }
                    });
                    if let Some(m) = cancel_now {
                        let _ = awaited.cancel(m);
                    }
                    return;
                }

                // 2. Yielded `YieldOnceToken` (`await asyncio.sleep(0)`) or bare `None`:
                // Schedule onto end of `ready` queue for exact 1-turn CPython interleaving!
                if extract_payload::<YieldOnceToken>(tok).is_some() || tok.is_none() {
                    if let Ok(mut g) = self.inner.lock() {
                        g.scheduled = true;
                    }
                    loop_state.schedule_ready(ReadyItem::StepTask(Arc::clone(self)));
                    return;
                }

                // 3. Legacy `PyObject::AsyncSleep` fallback (if any external code yields one).
                if let Some(id) = tok.as_obj() {
                    let legacy_wake = pyc_rt::arena::with_obj(id, |o| match o {
                        PyObject::AsyncSleep { wake_at, .. } => Some(*wake_at),
                        _ => None,
                    })
                    .flatten();
                    if let Some(when) = legacy_wake {
                        let task_c = Arc::clone(self);
                        loop_state.schedule_timer_item(
                            when,
                            ReadyItem::StepTask(task_c),
                            Arc::new(AtomicBool::new(false)),
                        );
                        return;
                    }
                }

                // Any other yielded value: schedule next turn.
                if let Ok(mut g) = self.inner.lock() {
                    g.scheduled = true;
                }
                loop_state.schedule_ready(ReadyItem::StepTask(Arc::clone(self)));
            }
        }
    }
}

pub(super) fn wrap_task_obj(task: Arc<TaskState>) -> PyVal {
    let fut = Arc::clone(&task.future);

    let f = Arc::clone(&fut);
    let done_fn = make_fn("done", move |_, _| PyVal::from_bool(f.is_done()));

    let f = Arc::clone(&fut);
    let cancelled_fn = make_fn("cancelled", move |_, _| PyVal::from_bool(f.is_cancelled()));

    let f = Arc::clone(&fut);
    let result_fn = make_fn("result", move |_, _| f.get_result_or_raise());

    let f = Arc::clone(&fut);
    let exception_fn = make_fn("exception", move |_, _| f.get_exception_or_raise());

    let t = Arc::clone(&task);
    let cancel_fn = make_fn("cancel", move |args, kw| {
        let msg = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "msg"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        PyVal::from_bool(t.cancel(msg))
    });

    let t = Arc::clone(&task);
    let cancelling_fn = make_fn("cancelling", move |_, _| {
        let n = t
            .inner
            .lock()
            .ok()
            .map(|g| g.num_cancels_requested)
            .unwrap_or(0);
        py_int_val(n as i64)
    });

    let t = Arc::clone(&task);
    let uncancel_fn = make_fn("uncancel", move |_, _| {
        let n = t
            .inner
            .lock()
            .ok()
            .map(|mut g| {
                if g.num_cancels_requested > 0 {
                    g.num_cancels_requested -= 1;
                }
                g.num_cancels_requested
            })
            .unwrap_or(0);
        py_int_val(n as i64)
    });

    let t = Arc::clone(&task);
    let get_name_fn = make_fn("get_name", move |_, _| {
        let s = t
            .inner
            .lock()
            .ok()
            .map(|g| g.name.clone())
            .unwrap_or_default();
        py_str_val(s)
    });

    let t = Arc::clone(&task);
    let set_name_fn = make_fn("set_name", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = t.inner.lock()
        {
            g.name = fmt::py_str(v);
        }
        PyVal::NONE
    });

    let t = Arc::clone(&task);
    let get_coro_fn = make_fn("get_coro", move |_, _| {
        t.inner.lock().ok().map(|g| g.coro).unwrap_or(PyVal::NONE)
    });

    let f = Arc::clone(&fut);
    let add_cb_fn = make_fn("add_done_callback", move |args, _| {
        if let Some(&cb) = args.first() {
            f.add_done_callback(cb);
        }
        PyVal::NONE
    });

    let f = Arc::clone(&fut);
    let rem_cb_fn = make_fn("remove_done_callback", move |args, _| {
        let Some(&cb) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(f.remove_done_callback(cb) as i64)
    });

    let f = Arc::clone(&fut);
    let get_loop_fn = make_fn("get_loop", move |_, _| {
        wrap_loop_obj(Arc::clone(&f.loop_state))
    });

    let f = Arc::clone(&fut);
    let await_fn = make_fn("__await__", move |_, _| {
        make_future_await_iter(Arc::clone(&f))
    });

    let f = Arc::clone(&fut);
    let iter_fn = make_fn("__iter__", move |_, _| {
        make_future_await_iter(Arc::clone(&f))
    });

    let obj = make_native_obj_with(
        "Task",
        vec![
            ("done".to_owned(), done_fn),
            ("cancelled".to_owned(), cancelled_fn),
            ("result".to_owned(), result_fn),
            ("exception".to_owned(), exception_fn),
            ("cancel".to_owned(), cancel_fn),
            ("cancelling".to_owned(), cancelling_fn),
            ("uncancel".to_owned(), uncancel_fn),
            ("get_name".to_owned(), get_name_fn),
            ("set_name".to_owned(), set_name_fn),
            ("get_coro".to_owned(), get_coro_fn),
            ("add_done_callback".to_owned(), add_cb_fn),
            ("remove_done_callback".to_owned(), rem_cb_fn),
            ("get_loop".to_owned(), get_loop_fn),
            ("__await__".to_owned(), await_fn),
            ("__iter__".to_owned(), iter_fn),
        ],
        TaskHandle(Arc::clone(&task)),
    );
    fut.set_self_val(obj);
    obj
}

pub(super) fn extract_future(v: PyVal) -> Option<Arc<FutureState>> {
    if let Some(fh) = extract_payload::<FutureHandle>(v) {
        return Some(Arc::clone(&fh.0));
    }
    if let Some(th) = extract_payload::<TaskHandle>(v) {
        return Some(Arc::clone(&th.0.future));
    }
    None
}

pub(super) fn ensure_future_in(
    loop_state: &Arc<LoopState>,
    aw: PyVal,
) -> Result<(Arc<FutureState>, PyVal), PyVal> {
    if let Some(fut) = extract_future(aw) {
        return Ok((fut, aw));
    }
    let task = TaskState::spawn(Arc::clone(loop_state), aw, None);
    if ops::has_exc() {
        return Err(PyVal::NONE);
    }
    let obj = wrap_task_obj(Arc::clone(&task));
    Ok((Arc::clone(&task.future), obj))
}

/// Builds an awaitable that immediately resolves to `val` without yielding.
pub(super) fn make_ready_awaitable(val: PyVal) -> PyVal {
    pin(val);
    let next_fn = make_fn("__next__", move |_, _| {
        coro::set_last_stop_value(val);
        PyVal::STOP_ITER
    });
    let holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let h = Arc::clone(&holder);
    let iter_fn = make_fn("__iter__", move |_, _| {
        h.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });
    let iter_obj = make_native_obj(
        "_ReadyAwaitIter",
        vec![
            ("__iter__".to_owned(), iter_fn),
            ("__next__".to_owned(), next_fn),
        ],
    );
    if let Ok(mut g) = holder.lock() {
        *g = Some(iter_obj);
    }
    let await_fn = make_fn("__await__", move |_, _| iter_obj);
    make_native_obj("_ReadyAwaitable", vec![("__await__".to_owned(), await_fn)])
}

/// Builds a 1-turn `asyncio.sleep(0, result)` awaitable matching CPython `__sleep0()`.
pub(super) fn make_sleep_zero_awaitable(result: PyVal) -> PyVal {
    pin(result);
    let yielded = Arc::new(AtomicBool::new(false));
    let y = Arc::clone(&yielded);
    let next_fn = make_fn("__next__", move |_, _| {
        if !y.swap(true, AtomicOrdering::AcqRel) {
            make_native_obj_with("_YieldOnceToken", Vec::new(), YieldOnceToken)
        } else {
            coro::set_last_stop_value(result);
            PyVal::STOP_ITER
        }
    });
    let throw_fn = make_fn("throw", move |args, _| {
        if let Some(&exc) = args.first() {
            inc_ref(exc);
            set_thread_exc(Some(exc));
        }
        PyVal::NONE
    });
    let holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let h = Arc::clone(&holder);
    let iter_fn = make_fn("__iter__", move |_, _| {
        h.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });
    let iter_obj = make_native_obj(
        "_SleepZeroIter",
        vec![
            ("__iter__".to_owned(), iter_fn),
            ("__next__".to_owned(), next_fn),
            ("throw".to_owned(), throw_fn),
        ],
    );
    if let Ok(mut g) = holder.lock() {
        *g = Some(iter_obj);
    }
    let await_fn = make_fn("__await__", move |_, _| iter_obj);
    make_native_obj("_SleepZero", vec![("__await__".to_owned(), await_fn)])
}

// =========================================================================
// `Handle` & `TimerHandle`
// =========================================================================
