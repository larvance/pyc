//! Asyncio synchronization primitives (`Queue`, `Lock`, `Event`, `Semaphore`).

#[allow(unused_imports)]
use super::*;

pub(super) fn make_asyncio_queue(maxsize: usize) -> PyVal {
    struct QueueInner {
        maxsize: usize,
        items: VecDeque<PyVal>,
        getters: VecDeque<Arc<FutureState>>,
        putters: VecDeque<(PyVal, Arc<FutureState>)>,
        unfinished: usize,
        join_waiters: Vec<Arc<FutureState>>,
    }

    let q = Arc::new(Mutex::new(QueueInner {
        maxsize,
        items: VecDeque::new(),
        getters: VecDeque::new(),
        putters: VecDeque::new(),
        unfinished: 0,
        join_waiters: Vec::new(),
    }));

    let q_c = Arc::clone(&q);
    let qsize_fn = make_fn("qsize", move |_, _| {
        let n = q_c.lock().ok().map(|g| g.items.len()).unwrap_or(0);
        py_int_val(n as i64)
    });

    let q_c = Arc::clone(&q);
    let empty_fn = make_fn("empty", move |_, _| {
        PyVal::from_bool(q_c.lock().ok().map(|g| g.items.is_empty()).unwrap_or(true))
    });

    let q_c = Arc::clone(&q);
    let full_fn = make_fn("full", move |_, _| {
        let f = q_c
            .lock()
            .ok()
            .map(|g| g.maxsize > 0 && g.items.len() >= g.maxsize)
            .unwrap_or(false);
        PyVal::from_bool(f)
    });

    let q_c = Arc::clone(&q);
    let put_nowait_fn = make_fn("put_nowait", move |args, _| {
        let Some(&item) = args.first() else {
            return raise_exc("TypeError", "put_nowait() missing 1 required argument");
        };
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        if g.maxsize > 0 && g.items.len() >= g.maxsize {
            let _ = ensure_exc_subclass("QueueFull", "Exception");
            return raise_exc("QueueFull", "");
        }
        pin(item);
        g.unfinished += 1;
        while let Some(getter) = g.getters.pop_front() {
            if !getter.is_done() {
                drop(g);
                let _ = getter.set_result(item);
                return PyVal::NONE;
            }
        }
        g.items.push_back(item);
        PyVal::NONE
    });

    let q_c = Arc::clone(&q);
    let put_fn = make_fn("put", move |args, _| {
        let Some(&item) = args.first() else {
            return raise_exc("TypeError", "put() missing 1 required argument");
        };
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        pin(item);
        // Fast path: deliver directly to a waiting getter or push if space available.
        while let Some(getter) = g.getters.pop_front() {
            if !getter.is_done() {
                g.unfinished += 1;
                drop(g);
                let _ = getter.set_result(item);
                return make_ready_awaitable(PyVal::NONE);
            }
        }
        if g.maxsize == 0 || g.items.len() < g.maxsize {
            g.items.push_back(item);
            g.unfinished += 1;
            return make_ready_awaitable(PyVal::NONE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.putters.push_back((item, fut));
        fut_obj
    });

    let q_c = Arc::clone(&q);
    let get_nowait_fn = make_fn("get_nowait", move |_, _| {
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        let Some(item) = g.items.pop_front() else {
            let _ = ensure_exc_subclass("QueueEmpty", "Exception");
            return raise_exc("QueueEmpty", "");
        };
        // Wake one blocked putter if any.
        let mut wake_putter: Option<Arc<FutureState>> = None;
        while let Some((p_item, p_fut)) = g.putters.pop_front() {
            if !p_fut.is_done() {
                g.items.push_back(p_item);
                g.unfinished += 1;
                wake_putter = Some(p_fut);
                break;
            }
        }
        drop(g);
        if let Some(pf) = wake_putter {
            let _ = pf.set_result(PyVal::NONE);
        }
        item
    });

    let q_c = Arc::clone(&q);
    let get_fn = make_fn("get", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        if let Some(item) = g.items.pop_front() {
            let mut wake_putter: Option<Arc<FutureState>> = None;
            while let Some((p_item, p_fut)) = g.putters.pop_front() {
                if !p_fut.is_done() {
                    g.items.push_back(p_item);
                    g.unfinished += 1;
                    wake_putter = Some(p_fut);
                    break;
                }
            }
            drop(g);
            if let Some(pf) = wake_putter {
                let _ = pf.set_result(PyVal::NONE);
            }
            return make_ready_awaitable(item);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.getters.push_back(fut);
        fut_obj
    });

    let q_c = Arc::clone(&q);
    let task_done_fn = make_fn("task_done", move |_, _| {
        let waiters = {
            let Ok(mut g) = q_c.lock() else {
                return raise_exc("RuntimeError", "Queue lock poisoned");
            };
            if g.unfinished == 0 {
                return raise_exc("ValueError", "task_done() called too many times");
            }
            g.unfinished -= 1;
            if g.unfinished == 0 {
                std::mem::take(&mut g.join_waiters)
            } else {
                Vec::new()
            }
        };
        for w in waiters {
            let _ = w.set_result(PyVal::NONE);
        }
        PyVal::NONE
    });

    let q_c = Arc::clone(&q);
    let join_fn = make_fn("join", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        if g.unfinished == 0 {
            return make_ready_awaitable(PyVal::NONE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.join_waiters.push(fut);
        fut_obj
    });

    let q_c = Arc::clone(&q);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        if name == "maxsize" {
            return py_int_val(q_c.lock().ok().map(|g| g.maxsize as i64).unwrap_or(0));
        }
        raise_exc(
            "AttributeError",
            format!("'Queue' object has no attribute '{name}'"),
        )
    });

    make_native_obj(
        "Queue",
        vec![
            ("qsize".to_owned(), qsize_fn),
            ("empty".to_owned(), empty_fn),
            ("full".to_owned(), full_fn),
            ("put".to_owned(), put_fn),
            ("put_nowait".to_owned(), put_nowait_fn),
            ("get".to_owned(), get_fn),
            ("get_nowait".to_owned(), get_nowait_fn),
            ("task_done".to_owned(), task_done_fn),
            ("join".to_owned(), join_fn),
            ("__getattr__".to_owned(), getattr_fn),
        ],
    )
}

pub(super) fn make_asyncio_lock() -> PyVal {
    struct LockInner {
        locked: bool,
        waiters: VecDeque<Arc<FutureState>>,
    }
    let st = Arc::new(Mutex::new(LockInner {
        locked: false,
        waiters: VecDeque::new(),
    }));

    let s = Arc::clone(&st);
    let locked_fn = make_fn("locked", move |_, _| {
        PyVal::from_bool(s.lock().ok().map(|g| g.locked).unwrap_or(false))
    });

    let s = Arc::clone(&st);
    let acquire_fn = make_fn("acquire", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "Lock poisoned");
        };
        if !g.locked {
            g.locked = true;
            return make_ready_awaitable(PyVal::TRUE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.waiters.push_back(fut);
        fut_obj
    });

    let s = Arc::clone(&st);
    let release_fn = make_fn("release", move |_, _| {
        let wake = {
            let Ok(mut g) = s.lock() else {
                return raise_exc("RuntimeError", "Lock poisoned");
            };
            if !g.locked {
                return raise_exc("RuntimeError", "Lock is not acquired.");
            }
            let mut next = None;
            while let Some(w) = g.waiters.pop_front() {
                if !w.is_done() {
                    next = Some(w);
                    break;
                }
            }
            if next.is_none() {
                g.locked = false;
            }
            next
        };
        if let Some(w) = wake {
            let _ = w.set_result(PyVal::TRUE);
        }
        PyVal::NONE
    });

    let acq_c = acquire_fn;
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let aw = ops::call_value(acq_c, &[], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        // Return a Future/awaitable resolving to None once acquired.
        if let Some(f) = extract_future(aw) {
            let out = FutureState::new(Arc::clone(&f.loop_state));
            let out_obj = wrap_future_obj(Arc::clone(&out));
            let out_c = Arc::clone(&out);
            let f_c = Arc::clone(&f);
            f.add_rust_waiter(move |_| match f_c.status_snapshot() {
                FutureStatus::Finished(_) => {
                    let _ = out_c.set_result(PyVal::NONE);
                }
                FutureStatus::Failed(e) => {
                    let _ = out_c.set_exception(e);
                }
                FutureStatus::Cancelled(m) => {
                    let _ = out_c.cancel(m);
                }
                FutureStatus::Pending => {}
            });
            out_obj
        } else {
            make_ready_awaitable(PyVal::NONE)
        }
    });

    let rel_c = release_fn;
    let aexit_fn = make_fn("__aexit__", move |_, _| {
        let _ = ops::call_value(rel_c, &[], &[]);
        make_ready_awaitable(PyVal::FALSE)
    });

    make_native_obj(
        "Lock",
        vec![
            ("locked".to_owned(), locked_fn),
            ("acquire".to_owned(), acquire_fn),
            ("release".to_owned(), release_fn),
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
        ],
    )
}

pub(super) fn make_asyncio_event() -> PyVal {
    struct EventInner {
        flag: bool,
        waiters: Vec<Arc<FutureState>>,
    }
    let st = Arc::new(Mutex::new(EventInner {
        flag: false,
        waiters: Vec::new(),
    }));

    let s = Arc::clone(&st);
    let is_set_fn = make_fn("is_set", move |_, _| {
        PyVal::from_bool(s.lock().ok().map(|g| g.flag).unwrap_or(false))
    });

    let s = Arc::clone(&st);
    let set_fn = make_fn("set", move |_, _| {
        let waiters = {
            let Ok(mut g) = s.lock() else {
                return PyVal::NONE;
            };
            if g.flag {
                return PyVal::NONE;
            }
            g.flag = true;
            std::mem::take(&mut g.waiters)
        };
        for w in waiters {
            let _ = w.set_result(PyVal::TRUE);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let clear_fn = make_fn("clear", move |_, _| {
        if let Ok(mut g) = s.lock() {
            g.flag = false;
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let wait_fn = make_fn("wait", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "Event poisoned");
        };
        if g.flag {
            return make_ready_awaitable(PyVal::TRUE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.waiters.push(fut);
        fut_obj
    });

    make_native_obj(
        "Event",
        vec![
            ("is_set".to_owned(), is_set_fn),
            ("set".to_owned(), set_fn),
            ("clear".to_owned(), clear_fn),
            ("wait".to_owned(), wait_fn),
        ],
    )
}

pub(super) fn make_asyncio_semaphore(initial: i64, bound: Option<i64>) -> PyVal {
    if initial < 0 {
        return raise_exc("ValueError", "Semaphore initial value must be >= 0");
    }
    struct SemInner {
        value: i64,
        bound: Option<i64>,
        waiters: VecDeque<Arc<FutureState>>,
    }
    let st = Arc::new(Mutex::new(SemInner {
        value: initial,
        bound,
        waiters: VecDeque::new(),
    }));

    let s = Arc::clone(&st);
    let locked_fn = make_fn("locked", move |_, _| {
        PyVal::from_bool(s.lock().ok().map(|g| g.value == 0).unwrap_or(true))
    });

    let s = Arc::clone(&st);
    let acquire_fn = make_fn("acquire", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "Semaphore poisoned");
        };
        if g.value > 0 {
            g.value -= 1;
            return make_ready_awaitable(PyVal::TRUE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.waiters.push_back(fut);
        fut_obj
    });

    let s = Arc::clone(&st);
    let release_fn = make_fn("release", move |_, _| {
        let wake = {
            let Ok(mut g) = s.lock() else {
                return raise_exc("RuntimeError", "Semaphore poisoned");
            };
            let mut next = None;
            while let Some(w) = g.waiters.pop_front() {
                if !w.is_done() {
                    next = Some(w);
                    break;
                }
            }
            if next.is_none() {
                if let Some(b) = g.bound
                    && g.value >= b
                {
                    return raise_exc("ValueError", "BoundedSemaphore released too many times");
                }
                g.value += 1;
            }
            next
        };
        if let Some(w) = wake {
            let _ = w.set_result(PyVal::TRUE);
        }
        PyVal::NONE
    });

    let acq_c = acquire_fn;
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let aw = ops::call_value(acq_c, &[], &[]);
        if let Some(f) = extract_future(aw) {
            let out = FutureState::new(Arc::clone(&f.loop_state));
            let out_obj = wrap_future_obj(Arc::clone(&out));
            let out_c = Arc::clone(&out);
            let f_c = Arc::clone(&f);
            f.add_rust_waiter(move |_| match f_c.status_snapshot() {
                FutureStatus::Finished(_) => {
                    let _ = out_c.set_result(PyVal::NONE);
                }
                FutureStatus::Failed(e) => {
                    let _ = out_c.set_exception(e);
                }
                FutureStatus::Cancelled(m) => {
                    let _ = out_c.cancel(m);
                }
                FutureStatus::Pending => {}
            });
            out_obj
        } else {
            make_ready_awaitable(PyVal::NONE)
        }
    });

    let rel_c = release_fn;
    let aexit_fn = make_fn("__aexit__", move |_, _| {
        let _ = ops::call_value(rel_c, &[], &[]);
        make_ready_awaitable(PyVal::FALSE)
    });

    make_native_obj(
        if bound.is_some() {
            "BoundedSemaphore"
        } else {
            "Semaphore"
        },
        vec![
            ("locked".to_owned(), locked_fn),
            ("acquire".to_owned(), acquire_fn),
            ("release".to_owned(), release_fn),
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
        ],
    )
}

// =========================================================================
// Event-Driven Non-Blocking TCP & `rustls` TLS Streams (`StreamReader`/`StreamWriter`/`Server`)
// =========================================================================
