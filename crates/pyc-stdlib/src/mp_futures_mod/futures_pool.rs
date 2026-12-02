//! `Future` state machine and `ThreadPoolExecutor`.

#[allow(unused_imports)]
use super::*;

pub(super) fn take_pending_exc() -> PyVal {
    let exc = ops::get_exc();
    pin(exc);
    ops::clear_exc();
    exc
}

// =========================================================================
// concurrent.futures
// =========================================================================

#[derive(Copy, Clone, Eq, PartialEq)]
pub(super) enum FutStatus {
    Pending,
    Running,
    Cancelled,
    Finished,
}

pub(super) struct FutureInner {
    pub(super) status: FutStatus,
    pub(super) result: Option<PyVal>,
    pub(super) exc: Option<PyVal>,
    pub(super) callbacks: Vec<PyVal>,
    pub(super) self_val: Option<PyVal>,
}

impl Drop for FutureInner {
    fn drop(&mut self) {
        if let Some(v) = self.result.take() {
            dec_ref(v);
        }
        if let Some(e) = self.exc.take() {
            dec_ref(e);
        }
        for cb in self.callbacks.drain(..) {
            dec_ref(cb);
        }
    }
}

pub(super) struct FutureHandle {
    pub(super) state: Mutex<FutureInner>,
    pub(super) cv: Condvar,
}

impl FutureHandle {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(FutureInner {
                status: FutStatus::Pending,
                result: None,
                exc: None,
                callbacks: Vec::new(),
                self_val: None,
            }),
            cv: Condvar::new(),
        })
    }

    pub(super) fn try_set_running(&self) -> bool {
        let Ok(mut g) = self.state.lock() else {
            return false;
        };
        if g.status != FutStatus::Pending {
            return false;
        }
        g.status = FutStatus::Running;
        true
    }

    pub(super) fn finish_with(&self, res: Option<PyVal>, exc: Option<PyVal>) {
        let (cbs, self_v) = {
            let Ok(mut g) = self.state.lock() else {
                return;
            };
            if matches!(g.status, FutStatus::Finished | FutStatus::Cancelled) {
                return;
            }
            if let Some(v) = res {
                inc_ref(v);
                g.result = Some(v);
            }
            if let Some(e) = exc {
                inc_ref(e);
                g.exc = Some(e);
            }
            g.status = FutStatus::Finished;
            self.cv.notify_all();
            let cbs = std::mem::take(&mut g.callbacks);
            (cbs, g.self_val.unwrap_or(PyVal::NONE))
        };
        for cb in cbs {
            let _ = ops::call_value(cb, &[self_v], &[]);
            if ops::has_exc() {
                ops::clear_exc();
            }
            dec_ref(cb);
        }
    }

    pub(super) fn wait_done(&self, timeout: Option<Duration>) -> bool {
        let _blk = BlockingScope::enter();
        let Ok(mut g) = self.state.lock() else {
            return true;
        };
        let deadline = timeout.map(|d| Instant::now() + d);
        while !matches!(g.status, FutStatus::Finished | FutStatus::Cancelled) {
            match deadline {
                None => {
                    g = match self.cv.wait(g) {
                        Ok(guard) => guard,
                        Err(_) => return true,
                    };
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return false;
                    }
                    match self.cv.wait_timeout(g, dl - now) {
                        Ok((guard, _)) => g = guard,
                        Err(_) => return true,
                    }
                }
            }
        }
        true
    }

    pub(super) fn is_done(&self) -> bool {
        self.state
            .lock()
            .is_ok_and(|g| matches!(g.status, FutStatus::Finished | FutStatus::Cancelled))
    }
}

pub(super) fn wrap_future(h: Arc<FutureHandle>) -> PyVal {
    let h_cancel = Arc::clone(&h);
    let h_cancelled = Arc::clone(&h);
    let h_running = Arc::clone(&h);
    let h_done = Arc::clone(&h);
    let h_result = Arc::clone(&h);
    let h_exc = Arc::clone(&h);
    let h_set_res = Arc::clone(&h);
    let h_set_exc = Arc::clone(&h);
    let h_cb = Arc::clone(&h);

    let obj = make_native_obj_with(
        "Future",
        vec![
            (
                "cancel".to_owned(),
                make_fn("Future.cancel", move |_, _| {
                    let (ok, cbs, self_v) = {
                        let Ok(mut g) = h_cancel.state.lock() else {
                            return PyVal::FALSE;
                        };
                        if g.status == FutStatus::Pending {
                            g.status = FutStatus::Cancelled;
                            h_cancel.cv.notify_all();
                            (
                                true,
                                std::mem::take(&mut g.callbacks),
                                g.self_val.unwrap_or(PyVal::NONE),
                            )
                        } else {
                            (false, Vec::new(), PyVal::NONE)
                        }
                    };
                    for cb in cbs {
                        let _ = ops::call_value(cb, &[self_v], &[]);
                        if ops::has_exc() {
                            ops::clear_exc();
                        }
                        dec_ref(cb);
                    }
                    PyVal::from_bool(ok)
                }),
            ),
            (
                "cancelled".to_owned(),
                make_fn("Future.cancelled", move |_, _| {
                    PyVal::from_bool(
                        h_cancelled
                            .state
                            .lock()
                            .is_ok_and(|g| g.status == FutStatus::Cancelled),
                    )
                }),
            ),
            (
                "running".to_owned(),
                make_fn("Future.running", move |_, _| {
                    PyVal::from_bool(
                        h_running
                            .state
                            .lock()
                            .is_ok_and(|g| g.status == FutStatus::Running),
                    )
                }),
            ),
            (
                "done".to_owned(),
                make_fn("Future.done", move |_, _| {
                    PyVal::from_bool(h_done.is_done())
                }),
            ),
            (
                "result".to_owned(),
                make_fn("Future.result", move |args, kw| {
                    let timeout = args
                        .first()
                        .copied()
                        .or_else(|| kw_get(kw, "timeout"))
                        .filter(|v| !v.is_none())
                        .and_then(as_f64)
                        .map(|s| Duration::from_secs_f64(s.max(0.0)));
                    if !h_result.wait_done(timeout) {
                        return raise_exc("TimeoutError", "Future timed out");
                    }
                    let Ok(g) = h_result.state.lock() else {
                        return raise_exc("RuntimeError", "future lock poisoned");
                    };
                    if g.status == FutStatus::Cancelled {
                        return raise_exc("CancelledError", "Future was cancelled");
                    }
                    if let Some(exc) = g.exc {
                        inc_ref(exc);
                        set_thread_exc(Some(exc));
                        return PyVal::NONE;
                    }
                    g.result.unwrap_or(PyVal::NONE)
                }),
            ),
            (
                "exception".to_owned(),
                make_fn("Future.exception", move |args, kw| {
                    let timeout = args
                        .first()
                        .copied()
                        .or_else(|| kw_get(kw, "timeout"))
                        .filter(|v| !v.is_none())
                        .and_then(as_f64)
                        .map(|s| Duration::from_secs_f64(s.max(0.0)));
                    if !h_exc.wait_done(timeout) {
                        return raise_exc("TimeoutError", "Future timed out");
                    }
                    let Ok(g) = h_exc.state.lock() else {
                        return PyVal::NONE;
                    };
                    if g.status == FutStatus::Cancelled {
                        return raise_exc("CancelledError", "Future was cancelled");
                    }
                    g.exc.unwrap_or(PyVal::NONE)
                }),
            ),
            (
                "set_result".to_owned(),
                make_fn("Future.set_result", move |args, _| {
                    let val = args.first().copied().unwrap_or(PyVal::NONE);
                    h_set_res.finish_with(Some(val), None);
                    PyVal::NONE
                }),
            ),
            (
                "set_exception".to_owned(),
                make_fn("Future.set_exception", move |args, _| {
                    let exc = args.first().copied().unwrap_or(PyVal::NONE);
                    h_set_exc.finish_with(None, Some(exc));
                    PyVal::NONE
                }),
            ),
            (
                "add_done_callback".to_owned(),
                make_fn("Future.add_done_callback", move |args, _| {
                    let Some(&cb) = args.first() else {
                        return raise_exc("TypeError", "add_done_callback() missing callback");
                    };
                    let invoke_now = {
                        let Ok(mut g) = h_cb.state.lock() else {
                            return PyVal::NONE;
                        };
                        if matches!(g.status, FutStatus::Finished | FutStatus::Cancelled) {
                            Some(g.self_val.unwrap_or(PyVal::NONE))
                        } else {
                            inc_ref(cb);
                            g.callbacks.push(cb);
                            None
                        }
                    };
                    if let Some(self_v) = invoke_now {
                        let _ = ops::call_value(cb, &[self_v], &[]);
                        if ops::has_exc() {
                            ops::clear_exc();
                        }
                    }
                    PyVal::NONE
                }),
            ),
        ],
        Arc::clone(&h),
    );
    if let Ok(mut g) = h.state.lock() {
        g.self_val = Some(obj);
    }
    obj
}

pub(super) struct ThreadTask {
    pub(super) func: PyVal,
    pub(super) args: Vec<PyVal>,
    pub(super) kwargs: Vec<(String, PyVal)>,
    pub(super) fut: Arc<FutureHandle>,
}

impl Drop for ThreadTask {
    fn drop(&mut self) {
        dec_ref(self.func);
        for v in self.args.drain(..) {
            dec_ref(v);
        }
        for (_, v) in self.kwargs.drain(..) {
            dec_ref(v);
        }
    }
}

pub(super) struct ThreadPoolInner {
    pub(super) queue: Mutex<(VecDeque<ThreadTask>, bool)>,
    pub(super) cv: Condvar,
    pub(super) threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    pub(super) shutdown: AtomicBool,
}

impl ThreadPoolInner {
    pub(super) fn new(max_workers: usize) -> Arc<Self> {
        pyc_rt::arena::mark_multi_threaded();
        let pool = Arc::new(Self {
            queue: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
            threads: Mutex::new(Vec::with_capacity(max_workers)),
            shutdown: AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(max_workers);
        for _ in 0..max_workers {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                let _tg = PythonThreadGuard::enter();
                frame_enter();
                loop {
                    let task = {
                        let _blk = BlockingScope::enter();
                        let Ok(mut g) = p.queue.lock() else {
                            break;
                        };
                        loop {
                            if let Some(t) = g.0.pop_front() {
                                break Some(t);
                            }
                            if g.1 {
                                break None;
                            }
                            g = match p.cv.wait(g) {
                                Ok(guard) => guard,
                                Err(_) => break None,
                            };
                        }
                    };
                    let Some(t) = task else {
                        break;
                    };
                    if !t.fut.try_set_running() {
                        continue;
                    }
                    let res = ops::call_value(t.func, &t.args, &t.kwargs);
                    if ops::has_exc() {
                        let exc = take_pending_exc();
                        t.fut.finish_with(None, Some(exc));
                        dec_ref(exc);
                    } else {
                        t.fut.finish_with(Some(res), None);
                    }
                }
                frame_exit(PyVal::NONE);
            }));
        }
        if let Ok(mut th) = pool.threads.lock() {
            *th = handles;
        }
        pool
    }

    pub(super) fn submit(
        &self,
        func: PyVal,
        args: &[PyVal],
        kwargs: &[(String, PyVal)],
    ) -> Result<PyVal, String> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err("cannot schedule new futures after shutdown".to_owned());
        }
        inc_ref(func);
        for &a in args {
            inc_ref(a);
        }
        for (_, v) in kwargs {
            inc_ref(*v);
        }
        let fut = FutureHandle::new();
        let fut_val = wrap_future(Arc::clone(&fut));
        let task = ThreadTask {
            func,
            args: args.to_vec(),
            kwargs: kwargs.to_vec(),
            fut,
        };
        if let Ok(mut g) = self.queue.lock() {
            if g.1 {
                return Err("cannot schedule new futures after shutdown".to_owned());
            }
            g.0.push_back(task);
            self.cv.notify_one();
        }
        Ok(fut_val)
    }

    pub(super) fn shutdown_pool(&self, wait: bool, cancel_futures: bool) {
        self.shutdown.store(true, Ordering::Release);
        let cancelled: Vec<Arc<FutureHandle>> = {
            let Ok(mut g) = self.queue.lock() else {
                return;
            };
            g.1 = true;
            let mut out = Vec::new();
            if cancel_futures {
                while let Some(t) = g.0.pop_front() {
                    out.push(Arc::clone(&t.fut));
                }
            }
            self.cv.notify_all();
            out
        };
        for f in cancelled {
            let (cbs, self_v) = {
                let Ok(mut fg) = f.state.lock() else {
                    continue;
                };
                if fg.status == FutStatus::Pending {
                    fg.status = FutStatus::Cancelled;
                    f.cv.notify_all();
                    (
                        std::mem::take(&mut fg.callbacks),
                        fg.self_val.unwrap_or(PyVal::NONE),
                    )
                } else {
                    (Vec::new(), PyVal::NONE)
                }
            };
            for cb in cbs {
                let _ = ops::call_value(cb, &[self_v], &[]);
                if ops::has_exc() {
                    ops::clear_exc();
                }
                dec_ref(cb);
            }
        }
        if wait {
            let handles = {
                let Ok(mut th) = self.threads.lock() else {
                    return;
                };
                std::mem::take(&mut *th)
            };
            let _blk = BlockingScope::enter();
            for jh in handles {
                let _ = jh.join();
            }
        }
    }
}
