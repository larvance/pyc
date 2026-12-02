//! `gather`, `wait_for`, `wait`, `shield`, `timeout`, and `TaskGroup`.

#[allow(unused_imports)]
use super::*;

pub(super) fn asyncio_gather_impl(
    lp: &Arc<LoopState>,
    aws: &[PyVal],
    return_exceptions: bool,
) -> PyVal {
    let outer = FutureState::new(Arc::clone(lp));
    let outer_obj = wrap_future_obj(Arc::clone(&outer));
    if aws.is_empty() {
        let _ = outer.set_result(py_list_val(Vec::new()));
        return outer_obj;
    }

    let mut children: Vec<Arc<FutureState>> = Vec::with_capacity(aws.len());
    for &aw in aws {
        match ensure_future_in(lp, aw) {
            Ok((f, _)) => children.push(f),
            Err(e) => return e,
        }
    }

    let n = children.len();
    let results = Arc::new(Mutex::new(vec![PyVal::NONE; n]));
    let remaining = Arc::new(AtomicUsize::new(n));

    let children_cancel = children.clone();
    outer.set_on_cancel(move |msg| {
        for ch in &children_cancel {
            let _ = ch.cancel(msg.map(str::to_owned));
        }
    });

    for (idx, ch) in children.into_iter().enumerate() {
        let ch_c = Arc::clone(&ch);
        let out_c = Arc::clone(&outer);
        let res_c = Arc::clone(&results);
        let rem_c = Arc::clone(&remaining);
        ch.add_rust_waiter(move |_| {
            if out_c.is_done() {
                return;
            }
            match ch_c.status_snapshot() {
                FutureStatus::Finished(v) => {
                    pin(v);
                    if let Ok(mut g) = res_c.lock() {
                        g[idx] = v;
                    }
                }
                FutureStatus::Failed(exc) => {
                    if return_exceptions {
                        pin(exc);
                        if let Ok(mut g) = res_c.lock() {
                            g[idx] = exc;
                        }
                    } else {
                        let _ = out_c.set_exception(exc);
                        return;
                    }
                }
                FutureStatus::Cancelled(msg) => {
                    if return_exceptions {
                        let ce = make_cancelled_exc(msg.as_deref());
                        pin(ce);
                        if let Ok(mut g) = res_c.lock() {
                            g[idx] = ce;
                        }
                    } else {
                        let _ = out_c.cancel(msg);
                        return;
                    }
                }
                FutureStatus::Pending => return,
            }
            if rem_c.fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
                let items = res_c.lock().ok().map(|g| g.clone()).unwrap_or_default();
                let _ = out_c.set_result(py_list_val(items));
            }
        });
    }

    outer_obj
}

pub(super) fn asyncio_wait_for_impl(lp: &Arc<LoopState>, aw: PyVal, timeout: Option<f64>) -> PyVal {
    let (inner, _) = match ensure_future_in(lp, aw) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let Some(t) = timeout else {
        return inner.self_val();
    };

    let outer = FutureState::new(Arc::clone(lp));
    let outer_obj = wrap_future_obj(Arc::clone(&outer));
    let timed_out = Arc::new(AtomicBool::new(false));

    if t <= 0.0 {
        if inner.is_done() {
            copy_future_outcome(&inner, &outer);
            return outer_obj;
        }
        timed_out.store(true, AtomicOrdering::Release);
        let _ = inner.cancel(None);
    }

    let timer_cancel = if t > 0.0 {
        let in_c = Arc::clone(&inner);
        let to_c = Arc::clone(&timed_out);
        let out_c = Arc::clone(&outer);
        Some(
            lp.schedule_rust_after(Duration::from_secs_f64(t), move |_| {
                if !out_c.is_done() && !in_c.is_done() {
                    to_c.store(true, AtomicOrdering::Release);
                    let _ = in_c.cancel(None);
                }
            }),
        )
    } else {
        None
    };

    let in_cancel = Arc::clone(&inner);
    let tc_cancel = timer_cancel.clone();
    outer.set_on_cancel(move |msg| {
        if let Some(ref tc) = tc_cancel {
            tc.store(true, AtomicOrdering::Release);
        }
        let _ = in_cancel.cancel(msg.map(str::to_owned));
    });

    let in_w = Arc::clone(&inner);
    let out_w = Arc::clone(&outer);
    let to_w = Arc::clone(&timed_out);
    inner.add_rust_waiter(move |_| {
        if let Some(ref tc) = timer_cancel {
            tc.store(true, AtomicOrdering::Release);
        }
        if out_w.is_done() {
            return;
        }
        if to_w.load(AtomicOrdering::Acquire) {
            let _ = out_w.set_exception(make_exc_instance("TimeoutError", ""));
        } else {
            copy_future_outcome(&in_w, &out_w);
        }
    });

    outer_obj
}

pub(super) fn copy_future_outcome(src: &FutureState, dst: &FutureState) {
    match src.status_snapshot() {
        FutureStatus::Finished(v) => {
            let _ = dst.set_result(v);
        }
        FutureStatus::Failed(e) => {
            let _ = dst.set_exception(e);
        }
        FutureStatus::Cancelled(m) => {
            let _ = dst.cancel(m);
        }
        FutureStatus::Pending => {}
    }
}

pub(super) fn asyncio_wait_impl(
    lp: &Arc<LoopState>,
    fs_val: PyVal,
    timeout: Option<f64>,
    return_when: &str,
) -> PyVal {
    let raw_items = collect_seq(fs_val);
    if ops::has_exc() {
        return PyVal::NONE;
    }
    if raw_items.is_empty() {
        return raise_exc("ValueError", "Set of Tasks/Futures is empty.");
    }
    let mut futs: Vec<(Arc<FutureState>, PyVal)> = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        let Some(f) = extract_future(item) else {
            return raise_exc(
                "TypeError",
                "Passing coroutines to asyncio.wait() is forbidden, use tasks explicitly.",
            );
        };
        futs.push((f, item));
    }

    let outer = FutureState::new(Arc::clone(lp));
    let outer_obj = wrap_future_obj(Arc::clone(&outer));
    let mode = return_when.to_owned();

    let finish_wait = |futs_list: &[(Arc<FutureState>, PyVal)], out: &Arc<FutureState>| {
        if out.is_done() {
            return;
        }
        let mut done_items = Vec::new();
        let mut pending_items = Vec::new();
        for (f, pv) in futs_list {
            if f.is_done() {
                done_items.push(*pv);
            } else {
                pending_items.push(*pv);
            }
        }
        let done_set = pyc_rt::dict_storage::alloc_set_from_items(done_items);
        let pend_set = pyc_rt::dict_storage::alloc_set_from_items(pending_items);
        let _ = out.set_result(py_tuple_val(vec![done_set, pend_set]));
    };

    let should_finish = |futs_list: &[(Arc<FutureState>, PyVal)], m: &str| -> bool {
        match m {
            FIRST_COMPLETED => futs_list.iter().any(|(f, _)| f.is_done()),
            FIRST_EXCEPTION => {
                futs_list
                    .iter()
                    .any(|(f, _)| matches!(f.status_snapshot(), FutureStatus::Failed(_)))
                    || futs_list.iter().all(|(f, _)| f.is_done())
            }
            _ => futs_list.iter().all(|(f, _)| f.is_done()),
        }
    };

    if should_finish(&futs, &mode) || timeout.is_some_and(|t| t <= 0.0) {
        finish_wait(&futs, &outer);
        return outer_obj;
    }

    let futs_arc = Arc::new(futs);
    let timer_cancel = timeout.map(|t| {
        let fa = Arc::clone(&futs_arc);
        let out_c = Arc::clone(&outer);
        lp.schedule_rust_after(Duration::from_secs_f64(t), move |_| {
            finish_wait(&fa, &out_c);
        })
    });

    for (f, _) in futs_arc.iter() {
        let fa = Arc::clone(&futs_arc);
        let out_c = Arc::clone(&outer);
        let m_c = mode.clone();
        let tc = timer_cancel.clone();
        f.add_rust_waiter(move |_| {
            if out_c.is_done() {
                return;
            }
            if should_finish(&fa, &m_c) {
                if let Some(ref c) = tc {
                    c.store(true, AtomicOrdering::Release);
                }
                finish_wait(&fa, &out_c);
            }
        });
    }

    outer_obj
}

pub(super) fn asyncio_shield_impl(lp: &Arc<LoopState>, arg: PyVal) -> PyVal {
    let (inner, _) = match ensure_future_in(lp, arg) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let outer = FutureState::new(Arc::clone(lp));
    let outer_obj = wrap_future_obj(Arc::clone(&outer));
    // Notice: cancelling `outer` does NOT cancel `inner`!
    let in_c = Arc::clone(&inner);
    let out_c = Arc::clone(&outer);
    inner.add_rust_waiter(move |_| {
        if !out_c.is_done() {
            copy_future_outcome(&in_c, &out_c);
        }
    });
    outer_obj
}

pub(super) fn make_timeout_ctx(delay: Option<f64>) -> PyVal {
    struct TimeoutState {
        delay: Option<f64>,
        expired: AtomicBool,
        timer_cancel: Mutex<Option<Arc<AtomicBool>>>,
        task: Mutex<Option<Arc<TaskState>>>,
    }
    let st = Arc::new(TimeoutState {
        delay,
        expired: AtomicBool::new(false),
        timer_cancel: Mutex::new(None),
        task: Mutex::new(None),
    });
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let s = Arc::clone(&st);
    let sr = Arc::clone(&self_ref);
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let cur_task = lp.get_current_task();
        if let Ok(mut tg) = s.task.lock() {
            *tg = cur_task.clone();
        }
        if let Some(d) = s.delay {
            let s_c = Arc::clone(&s);
            let tc = lp.schedule_rust_after(Duration::from_secs_f64(d.max(0.0)), move |_| {
                s_c.expired.store(true, AtomicOrdering::Release);
                if let Some(ref t) = cur_task {
                    let _ = t.cancel(None);
                }
            });
            if let Ok(mut g) = s.timer_cancel.lock() {
                *g = Some(tc);
            }
        }
        let me = sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        make_ready_awaitable(me)
    });

    let s = Arc::clone(&st);
    let aexit_fn = make_fn("__aexit__", move |args, _| {
        if let Ok(mut g) = s.timer_cancel.lock()
            && let Some(tc) = g.take()
        {
            tc.store(true, AtomicOrdering::Release);
        }
        let exc_val = args.get(1).copied().unwrap_or(PyVal::NONE);
        if s.expired.load(AtomicOrdering::Acquire)
            && !exc_val.is_none()
            && is_cancelled_error(exc_val)
        {
            if let Ok(tg) = s.task.lock()
                && let Some(ref t) = *tg
                && let Ok(mut ti) = t.inner.lock()
                && ti.num_cancels_requested > 0
            {
                ti.num_cancels_requested -= 1;
            }
            let _ = raise_exc("TimeoutError", "");
            return PyVal::NONE;
        }
        make_ready_awaitable(PyVal::FALSE)
    });

    let s = Arc::clone(&st);
    let expired_fn = make_fn("expired", move |_, _| {
        PyVal::from_bool(s.expired.load(AtomicOrdering::Acquire))
    });

    let obj = make_native_obj(
        "Timeout",
        vec![
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
            ("expired".to_owned(), expired_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// `TaskGroup` (PEP 654 `ExceptionGroup` + Automatic Sibling Cancellation)
// =========================================================================

pub(super) struct TaskGroupInner {
    pub(super) entered: bool,
    pub(super) exiting: bool,
    pub(super) exited: bool,
    pub(super) aborting: bool,
    pub(super) parent_cancel_requested: bool,
    pub(super) parent_task: Option<Arc<TaskState>>,
    pub(super) loop_state: Option<Arc<LoopState>>,
    pub(super) tasks: Vec<Arc<TaskState>>,
    pub(super) errors: Vec<PyVal>,
    pub(super) exit_waiter: Option<Arc<FutureState>>,
}

pub(super) struct TaskGroupState {
    pub(super) inner: Mutex<TaskGroupInner>,
}

impl TaskGroupState {
    pub(super) fn abort_all(&self) {
        let (to_cancel, parent_to_cancel) = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if g.aborting {
                return;
            }
            g.aborting = true;
            let tasks: Vec<Arc<TaskState>> = g
                .tasks
                .iter()
                .filter(|t| !t.future.is_done())
                .cloned()
                .collect();
            let parent = if !g.exiting && !g.parent_cancel_requested {
                g.parent_cancel_requested = true;
                g.parent_task.clone()
            } else {
                None
            };
            (tasks, parent)
        };
        for t in to_cancel {
            let _ = t.cancel(None);
        }
        if let Some(pt) = parent_to_cancel {
            let _ = pt.cancel(None);
        }
    }

    pub(super) fn check_exit_complete(&self) {
        let waiter_opt = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if g.tasks.iter().all(|t| t.future.is_done()) {
                g.exit_waiter.take()
            } else {
                None
            }
        };
        if let Some(waiter) = waiter_opt {
            self.finalize_exit_future(&waiter);
        }
    }

    pub(super) fn finalize_exit_future(&self, waiter: &Arc<FutureState>) {
        let errors = {
            let Ok(mut g) = self.inner.lock() else {
                let _ = waiter.set_result(PyVal::FALSE);
                return;
            };
            g.exited = true;
            std::mem::take(&mut g.errors)
        };
        if errors.is_empty() {
            let _ = waiter.set_result(PyVal::FALSE);
            return;
        }
        let eg_cls = with_rt(|rt| {
            rt.exc_classes
                .get("ExceptionGroup")
                .copied()
                .unwrap_or(PyVal::NONE)
        });
        let msg = py_str_val("unhandled errors in a TaskGroup");
        let list = py_list_val(errors);
        let eg = coro::construct_exception_group(eg_cls, "ExceptionGroup", &[msg, list]);
        if ops::has_exc() {
            let e = take_pending_exc();
            let _ = waiter.set_exception(e);
            dec_ref(e);
        } else {
            let _ = waiter.set_exception(eg);
        }
    }
}

pub(super) fn make_task_group() -> PyVal {
    let tg = Arc::new(TaskGroupState {
        inner: Mutex::new(TaskGroupInner {
            entered: false,
            exiting: false,
            exited: false,
            aborting: false,
            parent_cancel_requested: false,
            parent_task: None,
            loop_state: None,
            tasks: Vec::new(),
            errors: Vec::new(),
            exit_waiter: None,
        }),
    });
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let st = Arc::clone(&tg);
    let sr = Arc::clone(&self_ref);
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        {
            let Ok(mut g) = st.inner.lock() else {
                return raise_exc("RuntimeError", "TaskGroup lock poisoned");
            };
            if g.entered {
                return raise_exc("RuntimeError", "TaskGroup has already been entered");
            }
            g.entered = true;
            g.parent_task = lp.get_current_task();
            g.loop_state = Some(lp);
        }
        let me = sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        make_ready_awaitable(me)
    });

    let st = Arc::clone(&tg);
    let create_task_fn = make_fn("create_task", move |args, kw| {
        let Some(&coro) = args.first() else {
            return raise_exc("TypeError", "create_task() missing 1 required argument");
        };
        let name = kw_get(kw, "name").filter(|v| !v.is_none()).map(fmt::py_str);
        let lp = {
            let Ok(g) = st.inner.lock() else {
                return raise_exc("RuntimeError", "TaskGroup lock poisoned");
            };
            if !g.entered {
                return raise_exc("RuntimeError", "TaskGroup has not been entered");
            }
            if g.exited {
                return raise_exc("RuntimeError", "TaskGroup is finished");
            }
            match g.loop_state.as_ref() {
                Some(l) => Arc::clone(l),
                None => return raise_exc("RuntimeError", "no running event loop"),
            }
        };
        let task = TaskState::spawn(lp, coro, name);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let task_obj = wrap_task_obj(Arc::clone(&task));
        if let Ok(mut g) = st.inner.lock() {
            g.tasks.push(Arc::clone(&task));
        }

        let st_c = Arc::clone(&st);
        let t_c = Arc::clone(&task);
        task.future.add_rust_waiter(move |_| {
            if let FutureStatus::Failed(exc) = t_c.future.status_snapshot() {
                pin(exc);
                if let Ok(mut g) = st_c.inner.lock() {
                    g.errors.push(exc);
                }
                st_c.abort_all();
            }
            st_c.check_exit_complete();
        });
        task_obj
    });

    let st = Arc::clone(&tg);
    let aexit_fn = make_fn("__aexit__", move |args, _| {
        let exc_val = args.get(1).copied().unwrap_or(PyVal::NONE);
        let (lp, need_abort, all_done, propagate_body_cancel) = {
            let Ok(mut g) = st.inner.lock() else {
                return raise_exc("RuntimeError", "TaskGroup lock poisoned");
            };
            g.exiting = true;
            let mut propagate_cancel = false;
            let mut need_abort = false;
            if !exc_val.is_none() {
                if is_cancelled_error(exc_val) {
                    if g.parent_cancel_requested {
                        // Internal abort cancellation caused by a failing child task; uncancel parent.
                        if let Some(ref pt) = g.parent_task
                            && let Ok(mut ti) = pt.inner.lock()
                            && ti.num_cancels_requested > 0
                        {
                            ti.num_cancels_requested -= 1;
                        }
                    } else {
                        propagate_cancel = true;
                    }
                    need_abort = true;
                } else {
                    pin(exc_val);
                    g.errors.push(exc_val);
                    need_abort = true;
                }
            }
            let all_done = g.tasks.iter().all(|t| t.future.is_done());
            let lp = match g
                .loop_state
                .clone()
                .or_else(current_running_loop)
                .or_else(|| LoopState::new().ok())
            {
                Some(l) => l,
                None => return raise_exc("RuntimeError", "no running event loop"),
            };
            (lp, need_abort, all_done, propagate_cancel)
        };

        if need_abort {
            st.abort_all();
        }

        let waiter = FutureState::new(lp);
        let waiter_obj = wrap_future_obj(Arc::clone(&waiter));

        if all_done {
            if propagate_body_cancel {
                let has_errs = st
                    .inner
                    .lock()
                    .ok()
                    .map(|g| !g.errors.is_empty())
                    .unwrap_or(false);
                if !has_errs {
                    let _ = waiter.set_result(PyVal::FALSE);
                    return waiter_obj;
                }
            }
            st.finalize_exit_future(&waiter);
            return waiter_obj;
        }

        if let Ok(mut g) = st.inner.lock() {
            g.exit_waiter = Some(Arc::clone(&waiter));
        }
        // Re-check immediately in case tasks completed concurrently while aborting.
        st.check_exit_complete();
        waiter_obj
    });

    let obj = make_native_obj(
        "TaskGroup",
        vec![
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
            ("create_task".to_owned(), create_task_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// Async Synchronization Primitives (`Queue`, `Lock`, `Event`, `Semaphore`)
// =========================================================================
