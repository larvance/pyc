//! `ProcessPoolExecutor`, worker loop, and `concurrent.futures` builder.

#[allow(unused_imports)]
use super::*;

pub(super) struct ProcTask {
    pub(super) payload: Vec<u8>,
    pub(super) fut: Arc<FutureHandle>,
}

pub(super) struct ProcWorkerInfo {
    pub(super) pid: i32,
    pub(super) req_tx: i32,
    pub(super) res_rx: i32,
}

pub(super) struct ProcessPoolInner {
    pub(super) max_workers: usize,
    pub(super) queue: Mutex<(VecDeque<ProcTask>, bool)>,
    pub(super) cv: Condvar,
    pub(super) started: Mutex<bool>,
    pub(super) workers: Mutex<Vec<ProcWorkerInfo>>,
    pub(super) io_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    pub(super) shutdown: AtomicBool,
}

impl ProcessPoolInner {
    pub(super) fn new(max_workers: usize) -> Arc<Self> {
        Arc::new(Self {
            max_workers,
            queue: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
            started: Mutex::new(false),
            workers: Mutex::new(Vec::new()),
            io_threads: Mutex::new(Vec::new()),
            shutdown: AtomicBool::new(false),
        })
    }

    pub(super) fn ensure_started(self: &Arc<Self>) -> Result<(), String> {
        let Ok(mut st) = self.started.lock() else {
            return Err("process pool lock poisoned".to_owned());
        };
        if *st {
            return Ok(());
        }
        // Step 1: Fork all N OS worker processes BEFORE spawning any coordinator threads!
        let mut spawned = Vec::with_capacity(self.max_workers);
        for _ in 0..self.max_workers {
            let (req_rx, req_tx) = os_ipc::create_pipe().map_err(|e| e.to_string())?;
            let (res_rx, res_tx) = os_ipc::create_pipe().map_err(|e| e.to_string())?;
            match os_ipc::fork_process() {
                Ok(0) => {
                    // Child OS worker process: close parent ends + previously spawned parent FDs.
                    os_ipc::close_fd(req_tx);
                    os_ipc::close_fd(res_rx);
                    for prev in &spawned {
                        let w: &ProcWorkerInfo = prev;
                        os_ipc::close_fd(w.req_tx);
                        os_ipc::close_fd(w.res_rx);
                    }
                    worker_child_loop(req_rx, res_tx);
                }
                Ok(pid) => {
                    os_ipc::close_fd(req_rx);
                    os_ipc::close_fd(res_tx);
                    spawned.push(ProcWorkerInfo {
                        pid,
                        req_tx,
                        res_rx,
                    });
                }
                Err(e) => {
                    os_ipc::close_fd(req_rx);
                    os_ipc::close_fd(req_tx);
                    os_ipc::close_fd(res_rx);
                    os_ipc::close_fd(res_tx);
                    return Err(format!("fork failed: {e}"));
                }
            }
        }
        // Step 2: Spawn 1 lightweight I/O coordinator thread per worker process.
        pyc_rt::arena::mark_multi_threaded();
        let mut threads = Vec::with_capacity(spawned.len());
        for w in &spawned {
            let pool = Arc::clone(self);
            let req_tx = w.req_tx;
            let res_rx = w.res_rx;
            threads.push(std::thread::spawn(move || {
                let _tg = PythonThreadGuard::enter();
                frame_enter();
                loop {
                    let task = {
                        let _blk = BlockingScope::enter();
                        let Ok(mut g) = pool.queue.lock() else {
                            break;
                        };
                        loop {
                            if let Some(t) = g.0.pop_front() {
                                break Some(t);
                            }
                            if g.1 {
                                break None;
                            }
                            g = match pool.cv.wait(g) {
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
                    let reply = {
                        let _blk = BlockingScope::enter();
                        if let Err(e) = os_ipc::write_frame(req_tx, &t.payload) {
                            Err(format!("worker pipe write error: {e}"))
                        } else {
                            match os_ipc::read_frame(res_rx) {
                                Ok(Some(frame)) => Ok(frame),
                                Ok(None) => Err("worker process exited unexpectedly".to_owned()),
                                Err(e) => Err(format!("worker pipe read error: {e}")),
                            }
                        }
                    };
                    match reply {
                        Ok(frame) if !frame.is_empty() => {
                            let tag = frame[0];
                            let body = &frame[1..];
                            if tag == 0 {
                                match pickle_loads_bytes(body) {
                                    Ok(val) => t.fut.finish_with(Some(val), None),
                                    Err(e) => {
                                        let exc = make_exc_instance("UnpicklingError", e);
                                        t.fut.finish_with(None, Some(exc));
                                    }
                                }
                            } else {
                                let (ekind, emsg) = match pickle_loads_bytes(body) {
                                    Ok(tup) => {
                                        let items = collect_seq(tup);
                                        let k = items.first().map_or_else(
                                            || "RuntimeError".to_owned(),
                                            |&v| fmt::py_str(v),
                                        );
                                        let m = items
                                            .get(1)
                                            .map_or_else(String::new, |&v| fmt::py_str(v));
                                        (k, m)
                                    }
                                    Err(e) => ("RuntimeError".to_owned(), e),
                                };
                                let exc = make_exc_instance(&ekind, emsg);
                                t.fut.finish_with(None, Some(exc));
                            }
                        }
                        Ok(_) => {
                            let exc =
                                make_exc_instance("BrokenExecutor", "empty reply from worker");
                            t.fut.finish_with(None, Some(exc));
                        }
                        Err(e) => {
                            let exc = make_exc_instance("BrokenExecutor", e);
                            t.fut.finish_with(None, Some(exc));
                        }
                    }
                }
                frame_exit(PyVal::NONE);
            }));
        }
        if let Ok(mut ws) = self.workers.lock() {
            *ws = spawned;
        }
        if let Ok(mut ts) = self.io_threads.lock() {
            *ts = threads;
        }
        *st = true;
        Ok(())
    }

    pub(super) fn submit(
        self: &Arc<Self>,
        func: PyVal,
        args: &[PyVal],
        kwargs: &[(String, PyVal)],
    ) -> Result<PyVal, String> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err("cannot schedule new futures after shutdown".to_owned());
        }
        self.ensure_started()?;
        let args_tup = py_tuple_val(args.to_vec());
        let kw_dict = py_dict_val(
            kwargs
                .iter()
                .map(|(k, v)| (py_str_val(k.clone()), *v))
                .collect(),
        );
        let envelope = py_tuple_val(vec![func, args_tup, kw_dict]);
        let payload = pickle_dumps_bytes(envelope)?;
        let fut = FutureHandle::new();
        let fut_val = wrap_future(Arc::clone(&fut));
        if let Ok(mut g) = self.queue.lock() {
            g.0.push_back(ProcTask { payload, fut });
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
                    out.push(t.fut);
                }
            }
            self.cv.notify_all();
            out
        };
        for f in cancelled {
            if let Ok(mut fg) = f.state.lock()
                && fg.status == FutStatus::Pending
            {
                fg.status = FutStatus::Cancelled;
                f.cv.notify_all();
            }
        }
        if wait {
            let threads = {
                let Ok(mut ts) = self.io_threads.lock() else {
                    return;
                };
                std::mem::take(&mut *ts)
            };
            let workers = {
                let Ok(mut ws) = self.workers.lock() else {
                    return;
                };
                std::mem::take(&mut *ws)
            };
            let _blk = BlockingScope::enter();
            for jh in threads {
                let _ = jh.join();
            }
            for w in workers {
                os_ipc::close_fd(w.req_tx);
                os_ipc::close_fd(w.res_rx);
                let _ = os_ipc::waitpid_blocking(w.pid);
            }
        }
    }
}

pub(super) fn worker_child_loop(req_rx: i32, res_tx: i32) -> ! {
    while let Ok(Some(frame)) = os_ipc::read_frame(req_rx) {
        let reply = match pickle_loads_bytes(&frame) {
            Ok(env) => {
                let parts = collect_seq(env);
                if parts.len() >= 3 {
                    let func = parts[0];
                    let args = collect_seq(parts[1]);
                    let mut kw = Vec::new();
                    if let Some(did) = parts[2].as_obj() {
                        let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                            PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                            _ => Vec::new(),
                        })
                        .unwrap_or_default();
                        for (k, v) in pairs {
                            kw.push((fmt::py_str(k), v));
                        }
                    }
                    let ret = ops::call_value(func, &args, &kw);
                    if ops::has_exc() {
                        let exc = take_pending_exc();
                        let (ekind, emsg) = exc
                            .as_obj()
                            .and_then(|id| {
                                pyc_rt::arena::with_obj(id, |o| match o {
                                    PyObject::Exception(e) => {
                                        Some((e.type_name.clone(), fmt::py_str(exc)))
                                    }
                                    _ => None,
                                })
                                .flatten()
                            })
                            .unwrap_or_else(|| ("RuntimeError".to_owned(), fmt::py_str(exc)));
                        dec_ref(exc);
                        let mut out = vec![1u8];
                        if let Ok(b) = pickle_dumps_bytes(py_tuple_val(vec![
                            py_str_val(ekind),
                            py_str_val(emsg),
                        ])) {
                            out.extend_from_slice(&b);
                        }
                        out
                    } else {
                        match pickle_dumps_bytes(ret) {
                            Ok(b) => {
                                let mut out = Vec::with_capacity(1 + b.len());
                                out.push(0u8);
                                out.extend_from_slice(&b);
                                out
                            }
                            Err(e) => {
                                let mut out = vec![1u8];
                                if let Ok(b) = pickle_dumps_bytes(py_tuple_val(vec![
                                    py_str_val("PicklingError"),
                                    py_str_val(e),
                                ])) {
                                    out.extend_from_slice(&b);
                                }
                                out
                            }
                        }
                    }
                } else {
                    vec![1u8]
                }
            }
            Err(e) => {
                let mut out = vec![1u8];
                if let Ok(b) = pickle_dumps_bytes(py_tuple_val(vec![
                    py_str_val("UnpicklingError"),
                    py_str_val(e),
                ])) {
                    out.extend_from_slice(&b);
                }
                out
            }
        };
        if os_ipc::write_frame(res_tx, &reply).is_err() {
            break;
        }
    }
    os_ipc::close_fd(req_rx);
    os_ipc::close_fd(res_tx);
    os_ipc::exit_child(0)
}

pub(super) fn make_executor_map(submit_fn: PyVal) -> PyVal {
    make_fn("Executor.map", move |args, kw| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "map() missing required argument 'fn'");
        };
        let timeout = kw_get(kw, "timeout")
            .filter(|v| !v.is_none())
            .and_then(as_f64);
        let iterables: Vec<Vec<PyVal>> = args[1..].iter().map(|&it| collect_seq(it)).collect();
        if iterables.is_empty() {
            return py_list_val(Vec::new());
        }
        let n = iterables.iter().map(Vec::len).min().unwrap_or(0);
        let mut futs = Vec::with_capacity(n);
        for i in 0..n {
            let mut call_args = Vec::with_capacity(1 + iterables.len());
            call_args.push(func);
            for seq in &iterables {
                call_args.push(seq[i]);
            }
            let f = ops::call_value(submit_fn, &call_args, &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            futs.push(f);
        }
        let mut results = Vec::with_capacity(n);
        for f in futs {
            let res_m = ops::py_getattr(f, "result");
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let r = if let Some(t) = timeout {
                ops::call_value(res_m, &[PyVal::from_float(t)], &[])
            } else {
                ops::call_value(res_m, &[], &[])
            };
            if ops::has_exc() {
                return PyVal::NONE;
            }
            results.push(r);
        }
        py_list_val(results)
    })
}

pub(crate) fn build_concurrent_futures_module() -> PyVal {
    let cancel_err = ensure_exc_subclass("CancelledError", "Exception");
    let timeout_err = ensure_exc_subclass("TimeoutError", "OSError");
    let broken_err = ensure_exc_subclass("BrokenExecutor", "RuntimeError");
    let invalid_err = ensure_exc_subclass("InvalidStateError", "Exception");

    let future_ctor = make_fn("Future", |_, _| wrap_future(FutureHandle::new()));

    let thread_pool_ctor = make_fn("ThreadPoolExecutor", |args, kw| {
        let default_n = std::thread::available_parallelism()
            .map(|n| n.get().min(32))
            .unwrap_or(4);
        let max_workers = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "max_workers"))
            .filter(|v| !v.is_none())
            .and_then(as_i64)
            .map_or(default_n, |n| n.max(1) as usize);
        let pool = ThreadPoolInner::new(max_workers);
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

        let p_sub = Arc::clone(&pool);
        let submit_fn = make_fn("ThreadPoolExecutor.submit", move |sargs, skw| {
            let Some(&func) = sargs.first() else {
                return raise_exc("TypeError", "submit() missing callable");
            };
            match p_sub.submit(func, &sargs[1..], skw) {
                Ok(f) => f,
                Err(e) => raise_exc("RuntimeError", e),
            }
        });
        let map_fn = make_executor_map(submit_fn);
        let p_sd = Arc::clone(&pool);
        let shutdown_fn = make_fn("ThreadPoolExecutor.shutdown", move |sargs, skw| {
            let wait = sargs
                .first()
                .copied()
                .or_else(|| kw_get(skw, "wait"))
                .is_none_or(ops::py_truthy);
            let cancel_f = kw_get(skw, "cancel_futures").is_some_and(ops::py_truthy);
            p_sd.shutdown_pool(wait, cancel_f);
            PyVal::NONE
        });
        let sr_en = Arc::clone(&self_ref);
        let enter_fn = make_fn("__enter__", move |_, _| {
            sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
        });
        let p_ex = Arc::clone(&pool);
        let exit_fn = make_fn("__exit__", move |_, _| {
            p_ex.shutdown_pool(true, false);
            PyVal::FALSE
        });
        let obj = make_native_obj(
            "ThreadPoolExecutor",
            vec![
                ("submit".to_owned(), submit_fn),
                ("map".to_owned(), map_fn),
                ("shutdown".to_owned(), shutdown_fn),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    let process_pool_ctor = make_fn("ProcessPoolExecutor", |args, kw| {
        let default_n = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(2);
        let max_workers = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "max_workers"))
            .filter(|v| !v.is_none())
            .and_then(as_i64)
            .map_or(default_n, |n| n.max(1) as usize);
        let pool = ProcessPoolInner::new(max_workers);
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

        let p_sub = Arc::clone(&pool);
        let submit_fn = make_fn("ProcessPoolExecutor.submit", move |sargs, skw| {
            let Some(&func) = sargs.first() else {
                return raise_exc("TypeError", "submit() missing callable");
            };
            match p_sub.submit(func, &sargs[1..], skw) {
                Ok(f) => f,
                Err(e) => raise_exc("RuntimeError", e),
            }
        });
        let map_fn = make_executor_map(submit_fn);
        let p_sd = Arc::clone(&pool);
        let shutdown_fn = make_fn("ProcessPoolExecutor.shutdown", move |sargs, skw| {
            let wait = sargs
                .first()
                .copied()
                .or_else(|| kw_get(skw, "wait"))
                .is_none_or(ops::py_truthy);
            let cancel_f = kw_get(skw, "cancel_futures").is_some_and(ops::py_truthy);
            p_sd.shutdown_pool(wait, cancel_f);
            PyVal::NONE
        });
        let sr_en = Arc::clone(&self_ref);
        let enter_fn = make_fn("__enter__", move |_, _| {
            sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
        });
        let p_ex = Arc::clone(&pool);
        let exit_fn = make_fn("__exit__", move |_, _| {
            p_ex.shutdown_pool(true, false);
            PyVal::FALSE
        });
        let obj = make_native_obj(
            "ProcessPoolExecutor",
            vec![
                ("submit".to_owned(), submit_fn),
                ("map".to_owned(), map_fn),
                ("shutdown".to_owned(), shutdown_fn),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    let as_completed_fn = make_fn("as_completed", |args, kw| {
        let Some(&fs_val) = args.first() else {
            return raise_exc("TypeError", "as_completed() missing fs");
        };
        let timeout = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "timeout"))
            .filter(|v| !v.is_none())
            .and_then(as_f64)
            .map(|s| Duration::from_secs_f64(s.max(0.0)));
        let deadline = timeout.map(|d| Instant::now() + d);
        let mut pending: Vec<(PyVal, Arc<FutureHandle>)> = Vec::new();
        for f in collect_seq(fs_val) {
            if let Some(h) = extract_payload::<Arc<FutureHandle>>(f) {
                pending.push((f, (*h).clone()));
            }
        }
        let mut finished = Vec::with_capacity(pending.len());
        while !pending.is_empty() {
            let mut progressed = false;
            let mut i = 0;
            while i < pending.len() {
                if pending[i].1.is_done() {
                    let (fv, _) = pending.remove(i);
                    finished.push(fv);
                    progressed = true;
                } else {
                    i += 1;
                }
            }
            if !progressed && !pending.is_empty() {
                if let Some(dl) = deadline
                    && Instant::now() >= dl
                {
                    return raise_exc("TimeoutError", "futures unfinished before timeout");
                }
                let _blk = BlockingScope::enter();
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        py_list_val(finished)
    });

    let wait_fn = make_fn("wait", |args, kw| {
        let Some(&fs_val) = args.first() else {
            return raise_exc("TypeError", "wait() missing fs");
        };
        let timeout = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "timeout"))
            .filter(|v| !v.is_none())
            .and_then(as_f64)
            .map(|s| Duration::from_secs_f64(s.max(0.0)));
        let return_when = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "return_when"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "ALL_COMPLETED".to_owned());
        let deadline = timeout.map(|d| Instant::now() + d);
        let all: Vec<(PyVal, Arc<FutureHandle>)> = collect_seq(fs_val)
            .into_iter()
            .filter_map(|f| extract_payload::<Arc<FutureHandle>>(f).map(|h| (f, (*h).clone())))
            .collect();

        loop {
            let done_cnt = all.iter().filter(|(_, h)| h.is_done()).count();
            let exc_cnt = all
                .iter()
                .filter(|(_, h)| h.state.lock().is_ok_and(|g| g.exc.is_some()))
                .count();
            let satisfied = match return_when.as_str() {
                "FIRST_COMPLETED" => done_cnt > 0 || all.is_empty(),
                "FIRST_EXCEPTION" => exc_cnt > 0 || done_cnt == all.len(),
                _ => done_cnt == all.len(),
            };
            if satisfied {
                break;
            }
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                break;
            }
            let _blk = BlockingScope::enter();
            std::thread::sleep(Duration::from_millis(1));
        }

        let mut done_v = Vec::new();
        let mut not_done_v = Vec::new();
        for (fv, h) in all {
            if h.is_done() {
                done_v.push(fv);
            } else {
                not_done_v.push(fv);
            }
        }
        let done_set = pyc_rt::dict_storage::alloc_set_from_items(done_v);
        let not_done_set = pyc_rt::dict_storage::alloc_set_from_items(not_done_v);
        let tup = py_tuple_val(vec![done_set, not_done_set]);
        make_native_obj(
            "DoneAndNotDoneFutures",
            vec![
                ("done".to_owned(), done_set),
                ("not_done".to_owned(), not_done_set),
                (
                    "__iter__".to_owned(),
                    make_fn("__iter__", move |_, _| ops::py_get_iter(tup)),
                ),
                (
                    "__getitem__".to_owned(),
                    make_fn("__getitem__", move |gargs, _| {
                        ops::py_getitem(tup, gargs.first().copied().unwrap_or(PyVal::NONE))
                    }),
                ),
                (
                    "__len__".to_owned(),
                    make_fn("__len__", |_, _| py_int_val(2)),
                ),
            ],
        )
    });

    make_module(
        "concurrent.futures",
        vec![
            ("Future".to_owned(), future_ctor),
            ("ThreadPoolExecutor".to_owned(), thread_pool_ctor),
            ("ProcessPoolExecutor".to_owned(), process_pool_ctor),
            ("as_completed".to_owned(), as_completed_fn),
            ("wait".to_owned(), wait_fn),
            ("ALL_COMPLETED".to_owned(), py_str_val("ALL_COMPLETED")),
            ("FIRST_COMPLETED".to_owned(), py_str_val("FIRST_COMPLETED")),
            ("FIRST_EXCEPTION".to_owned(), py_str_val("FIRST_EXCEPTION")),
            ("CancelledError".to_owned(), cancel_err),
            ("TimeoutError".to_owned(), timeout_err),
            ("BrokenExecutor".to_owned(), broken_err),
            ("InvalidStateError".to_owned(), invalid_err),
        ],
    )
}

pub(crate) fn build_concurrent_pkg_module() -> PyVal {
    let futures_mod = build_concurrent_futures_module();
    make_module("concurrent", vec![("futures".to_owned(), futures_mod)])
}

// =========================================================================
// multiprocessing & multiprocessing.shared_memory
// =========================================================================
