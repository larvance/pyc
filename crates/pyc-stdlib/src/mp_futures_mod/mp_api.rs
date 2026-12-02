//! `multiprocessing` module builder.

#[allow(unused_imports)]
use super::*;

pub(crate) fn build_multiprocessing_module() -> PyVal {
    let start_method = Arc::new(Mutex::new("fork".to_owned()));

    let process_ctor = make_fn("Process", |args, kw| {
        let target = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "target"))
            .unwrap_or(PyVal::NONE);
        let name = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .filter(|v| !v.is_none())
            .and_then(as_str_exact)
            .unwrap_or_else(|| format!("Process-{}", PROC_SEQ.fetch_add(1, Ordering::Relaxed)));
        let pargs = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "args"))
            .filter(|v| !v.is_none())
            .map(collect_seq)
            .unwrap_or_default();
        let mut pkw = Vec::new();
        if let Some(kv) = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "kwargs"))
            .filter(|v| !v.is_none())
            && let Some(did) = kv.as_obj()
        {
            let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
            for (k, v) in pairs {
                inc_ref(v);
                pkw.push((fmt::py_str(k), v));
            }
        }
        let daemon = kw_get(kw, "daemon").is_some_and(ops::py_truthy);
        inc_ref(target);
        for &a in &pargs {
            inc_ref(a);
        }
        let st = Arc::new(Mutex::new(ProcessState {
            name,
            target,
            args: pargs,
            kwargs: pkw,
            pid: None,
            exitcode: None,
            daemon,
        }));

        let s_start = Arc::clone(&st);
        let s_join = Arc::clone(&st);
        let s_alive = Arc::clone(&st);
        let s_term = Arc::clone(&st);
        let s_kill = Arc::clone(&st);
        let s_ga = Arc::clone(&st);
        let s_sa = Arc::clone(&st);

        make_native_obj(
            "Process",
            vec![
                (
                    "start".to_owned(),
                    make_fn("Process.start", move |_, _| {
                        let (target, pargs, pkw) = {
                            let Ok(g) = s_start.lock() else {
                                return raise_exc("RuntimeError", "process lock poisoned");
                            };
                            if g.pid.is_some() {
                                return raise_exc("AssertionError", "cannot start a process twice");
                            }
                            (g.target, g.args.clone(), g.kwargs.clone())
                        };
                        match os_ipc::fork_process() {
                            Ok(0) => {
                                if !target.is_none() {
                                    let _ = ops::call_value(target, &pargs, &pkw);
                                    if ops::has_exc() {
                                        let exc = take_pending_exc();
                                        eprintln!("Process exception: {}", fmt::py_str(exc));
                                        os_ipc::exit_child(1);
                                    }
                                }
                                os_ipc::exit_child(0);
                            }
                            Ok(pid) => {
                                if let Ok(mut g) = s_start.lock() {
                                    g.pid = Some(pid);
                                }
                                PyVal::NONE
                            }
                            Err(e) => py_io_err(&e),
                        }
                    }),
                ),
                (
                    "join".to_owned(),
                    make_fn("Process.join", move |args, kw| {
                        let timeout = args
                            .first()
                            .copied()
                            .or_else(|| kw_get(kw, "timeout"))
                            .filter(|v| !v.is_none())
                            .and_then(as_f64);
                        let pid = match s_join.lock() {
                            Ok(g) => {
                                if g.exitcode.is_some() {
                                    return PyVal::NONE;
                                }
                                match g.pid {
                                    Some(p) => p,
                                    None => {
                                        return raise_exc(
                                            "AssertionError",
                                            "can only join a started process",
                                        );
                                    }
                                }
                            }
                            Err(_) => return PyVal::NONE,
                        };
                        let code = if let Some(t) = timeout {
                            let dl = Instant::now() + Duration::from_secs_f64(t.max(0.0));
                            loop {
                                if let Some(c) = os_ipc::waitpid_nonblocking(pid) {
                                    break Some(c);
                                }
                                if Instant::now() >= dl {
                                    break None;
                                }
                                let _blk = BlockingScope::enter();
                                std::thread::sleep(Duration::from_millis(2));
                            }
                        } else {
                            let _blk = BlockingScope::enter();
                            os_ipc::waitpid_blocking(pid)
                        };
                        if let Some(c) = code
                            && let Ok(mut g) = s_join.lock()
                        {
                            g.exitcode = Some(c);
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "is_alive".to_owned(),
                    make_fn("Process.is_alive", move |_, _| {
                        let Ok(mut g) = s_alive.lock() else {
                            return PyVal::FALSE;
                        };
                        if g.exitcode.is_some() {
                            return PyVal::FALSE;
                        }
                        let Some(pid) = g.pid else {
                            return PyVal::FALSE;
                        };
                        if let Some(c) = os_ipc::waitpid_nonblocking(pid) {
                            g.exitcode = Some(c);
                            PyVal::FALSE
                        } else {
                            PyVal::TRUE
                        }
                    }),
                ),
                (
                    "terminate".to_owned(),
                    make_fn("Process.terminate", move |_, _| {
                        if let Ok(g) = s_term.lock()
                            && let Some(pid) = g.pid
                            && g.exitcode.is_none()
                        {
                            os_ipc::kill_pid(pid, libc::SIGTERM);
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "kill".to_owned(),
                    make_fn("Process.kill", move |_, _| {
                        if let Ok(g) = s_kill.lock()
                            && let Some(pid) = g.pid
                            && g.exitcode.is_none()
                        {
                            os_ipc::kill_pid(pid, libc::SIGKILL);
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "__getattr__".to_owned(),
                    make_fn("Process.__getattr__", move |gargs, _| {
                        let attr = gargs
                            .first()
                            .and_then(|&v| as_str_exact(v))
                            .unwrap_or_default();
                        let Ok(g) = s_ga.lock() else {
                            return raise_exc("AttributeError", attr);
                        };
                        match attr.as_str() {
                            "name" => py_str_val(g.name.clone()),
                            "pid" => g.pid.map_or(PyVal::NONE, |p| py_int_val(i64::from(p))),
                            "exitcode" => {
                                g.exitcode.map_or(PyVal::NONE, |c| py_int_val(i64::from(c)))
                            }
                            "daemon" => PyVal::from_bool(g.daemon),
                            _ => raise_exc(
                                "AttributeError",
                                format!("'Process' object has no attribute '{attr}'"),
                            ),
                        }
                    }),
                ),
                (
                    "__setattr__".to_owned(),
                    make_fn("Process.__setattr__", move |sargs, _| {
                        let attr = sargs
                            .first()
                            .and_then(|&v| as_str_exact(v))
                            .unwrap_or_default();
                        let val = sargs.get(1).copied().unwrap_or(PyVal::NONE);
                        if let Ok(mut g) = s_sa.lock() {
                            match attr.as_str() {
                                "name" => g.name = fmt::py_str(val),
                                "daemon" => g.daemon = ops::py_truthy(val),
                                _ => {}
                            }
                        }
                        PyVal::NONE
                    }),
                ),
            ],
        )
    });

    let pipe_fn = make_fn("Pipe", |_, _| match os_ipc::create_socketpair() {
        Ok((a, b)) => py_tuple_val(vec![wrap_pipe_conn(a), wrap_pipe_conn(b)]),
        Err(e) => py_io_err(&e),
    });

    let queue_ctor = make_fn("Queue", |_, _| {
        let (rx, tx) = match os_ipc::create_pipe() {
            Ok(pair) => pair,
            Err(e) => return py_io_err(&e),
        };
        let rx_h = Arc::new(ConnFd { fd: Mutex::new(rx) });
        let tx_h = Arc::new(ConnFd { fd: Mutex::new(tx) });
        let tx_put = Arc::clone(&tx_h);
        let rx_get = Arc::clone(&rx_h);
        let rx_empty = Arc::clone(&rx_h);
        let rx_close = Arc::clone(&rx_h);
        let tx_close = Arc::clone(&tx_h);

        make_native_obj(
            "Queue",
            vec![
                (
                    "put".to_owned(),
                    make_fn("Queue.put", move |args, _| {
                        let obj = args.first().copied().unwrap_or(PyVal::NONE);
                        let bytes = match pickle_dumps_bytes(obj) {
                            Ok(b) => b,
                            Err(e) => return raise_exc("PicklingError", e),
                        };
                        let Ok(g) = tx_put.fd.lock() else {
                            return raise_exc("OSError", "queue closed");
                        };
                        if *g < 0 {
                            return raise_exc("ValueError", "queue is closed");
                        }
                        let _blk = BlockingScope::enter();
                        match os_ipc::write_frame(*g, &bytes) {
                            Ok(()) => PyVal::NONE,
                            Err(e) => py_io_err(&e),
                        }
                    }),
                ),
                (
                    "get".to_owned(),
                    make_fn("Queue.get", move |args, kw| {
                        let block = args
                            .first()
                            .copied()
                            .or_else(|| kw_get(kw, "block"))
                            .is_none_or(ops::py_truthy);
                        let timeout = args
                            .get(1)
                            .copied()
                            .or_else(|| kw_get(kw, "timeout"))
                            .filter(|v| !v.is_none())
                            .and_then(as_f64);
                        let cur_fd = rx_get.fd.lock().map(|g| *g).unwrap_or(-1);
                        if cur_fd < 0 {
                            return raise_exc("ValueError", "queue is closed");
                        }
                        let ms = if !block {
                            0
                        } else if let Some(t) = timeout {
                            (t.max(0.0) * 1000.0) as i32
                        } else {
                            -1
                        };
                        if ms >= 0 {
                            let _blk = BlockingScope::enter();
                            if !os_ipc::poll_readable(cur_fd, ms) {
                                return raise_exc("Empty", "queue is empty");
                            }
                        }
                        let raw = {
                            let _blk = BlockingScope::enter();
                            os_ipc::read_frame(cur_fd)
                        };
                        match raw {
                            Ok(Some(b)) => match pickle_loads_bytes(&b) {
                                Ok(v) => v,
                                Err(e) => raise_exc("UnpicklingError", e),
                            },
                            Ok(None) => raise_exc("Empty", "queue closed"),
                            Err(e) => py_io_err(&e),
                        }
                    }),
                ),
                (
                    "empty".to_owned(),
                    make_fn("Queue.empty", move |_, _| {
                        let cur_fd = rx_empty.fd.lock().map(|g| *g).unwrap_or(-1);
                        if cur_fd < 0 {
                            return PyVal::TRUE;
                        }
                        PyVal::from_bool(!os_ipc::poll_readable(cur_fd, 0))
                    }),
                ),
                (
                    "close".to_owned(),
                    make_fn("Queue.close", move |_, _| {
                        if let Ok(mut g) = rx_close.fd.lock()
                            && *g >= 0
                        {
                            os_ipc::close_fd(*g);
                            *g = -1;
                        }
                        if let Ok(mut g) = tx_close.fd.lock()
                            && *g >= 0
                        {
                            os_ipc::close_fd(*g);
                            *g = -1;
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "join_thread".to_owned(),
                    make_fn("Queue.join_thread", |_, _| PyVal::NONE),
                ),
            ],
        )
    });

    let value_ctor = make_fn("Value", |args, _| {
        let tc = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_else(|| "i".to_owned());
        let init = args.get(1).copied().unwrap_or(py_int_val(0));
        let reg = match os_ipc::SharedRegion::new_anonymous(8) {
            Ok(r) => Arc::new(Mutex::new(r)),
            Err(e) => return py_io_err(&e),
        };
        let is_float = matches!(tc.as_str(), "f" | "d");
        {
            if let Ok(g) = reg.lock() {
                if is_float {
                    let f = as_f64(init).unwrap_or(0.0);
                    let _ = g.write_bytes(0, &f.to_ne_bytes());
                } else {
                    let n = as_i64(init).unwrap_or(0);
                    let _ = g.write_bytes(0, &n.to_ne_bytes());
                }
            }
        }
        let r_ga = Arc::clone(&reg);
        let r_sa = Arc::clone(&reg);
        make_native_obj(
            "Synchronized",
            vec![
                (
                    "__getattr__".to_owned(),
                    make_fn("Value.__getattr__", move |gargs, _| {
                        let attr = gargs
                            .first()
                            .and_then(|&v| as_str_exact(v))
                            .unwrap_or_default();
                        if attr != "value" {
                            return raise_exc("AttributeError", attr);
                        }
                        let mut buf = [0u8; 8];
                        if let Ok(g) = r_ga.lock() {
                            let _ = g.read_bytes(0, &mut buf);
                        }
                        if is_float {
                            PyVal::from_float(f64::from_ne_bytes(buf))
                        } else {
                            py_int_val(i64::from_ne_bytes(buf))
                        }
                    }),
                ),
                (
                    "__setattr__".to_owned(),
                    make_fn("Value.__setattr__", move |sargs, _| {
                        let attr = sargs
                            .first()
                            .and_then(|&v| as_str_exact(v))
                            .unwrap_or_default();
                        let val = sargs.get(1).copied().unwrap_or(PyVal::NONE);
                        if attr != "value" {
                            return raise_exc("AttributeError", attr);
                        }
                        if let Ok(g) = r_sa.lock() {
                            if is_float {
                                let _ = g.write_bytes(0, &as_f64(val).unwrap_or(0.0).to_ne_bytes());
                            } else {
                                let _ = g.write_bytes(0, &as_i64(val).unwrap_or(0).to_ne_bytes());
                            }
                        }
                        PyVal::NONE
                    }),
                ),
            ],
        )
    });

    let array_ctor = make_fn("Array", |args, _| {
        let tc = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_else(|| "i".to_owned());
        let is_float = matches!(tc.as_str(), "f" | "d");
        let init_arg = args.get(1).copied().unwrap_or(py_int_val(0));
        let (len, init_vals): (usize, Vec<PyVal>) = if let Some(n) = as_i64(init_arg) {
            (n.max(0) as usize, Vec::new())
        } else {
            let seq = collect_seq(init_arg);
            (seq.len(), seq)
        };
        let reg = match os_ipc::SharedRegion::new_anonymous(len.max(1) * 8) {
            Ok(r) => Arc::new(Mutex::new(r)),
            Err(e) => return py_io_err(&e),
        };
        if let Ok(g) = reg.lock() {
            for (i, &v) in init_vals.iter().enumerate() {
                if is_float {
                    let _ = g.write_bytes(i * 8, &as_f64(v).unwrap_or(0.0).to_ne_bytes());
                } else {
                    let _ = g.write_bytes(i * 8, &as_i64(v).unwrap_or(0).to_ne_bytes());
                }
            }
        }
        let r_get = Arc::clone(&reg);
        let r_set = Arc::clone(&reg);
        let r_iter = Arc::clone(&reg);
        make_native_obj(
            "SynchronizedArray",
            vec![
                (
                    "__len__".to_owned(),
                    make_fn("__len__", move |_, _| py_int_val(len as i64)),
                ),
                (
                    "__getitem__".to_owned(),
                    make_fn("__getitem__", move |gargs, _| {
                        let key = gargs.first().copied().unwrap_or(PyVal::NONE);
                        let Some(mut idx) = as_i64(key) else {
                            return raise_exc("TypeError", "Array index must be int");
                        };
                        if idx < 0 {
                            idx += len as i64;
                        }
                        if idx < 0 || idx >= len as i64 {
                            return raise_exc("IndexError", "Array index out of range");
                        }
                        let mut buf = [0u8; 8];
                        if let Ok(g) = r_get.lock() {
                            let _ = g.read_bytes((idx as usize) * 8, &mut buf);
                        }
                        if is_float {
                            PyVal::from_float(f64::from_ne_bytes(buf))
                        } else {
                            py_int_val(i64::from_ne_bytes(buf))
                        }
                    }),
                ),
                (
                    "__setitem__".to_owned(),
                    make_fn("__setitem__", move |sargs, _| {
                        let key = sargs.first().copied().unwrap_or(PyVal::NONE);
                        let val = sargs.get(1).copied().unwrap_or(PyVal::NONE);
                        let Some(mut idx) = as_i64(key) else {
                            return raise_exc("TypeError", "Array index must be int");
                        };
                        if idx < 0 {
                            idx += len as i64;
                        }
                        if idx < 0 || idx >= len as i64 {
                            return raise_exc("IndexError", "Array index out of range");
                        }
                        if let Ok(g) = r_set.lock() {
                            if is_float {
                                let _ = g.write_bytes(
                                    (idx as usize) * 8,
                                    &as_f64(val).unwrap_or(0.0).to_ne_bytes(),
                                );
                            } else {
                                let _ = g.write_bytes(
                                    (idx as usize) * 8,
                                    &as_i64(val).unwrap_or(0).to_ne_bytes(),
                                );
                            }
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "__iter__".to_owned(),
                    make_fn("__iter__", move |_, _| {
                        let mut vals = Vec::with_capacity(len);
                        if let Ok(g) = r_iter.lock() {
                            for i in 0..len {
                                let mut buf = [0u8; 8];
                                let _ = g.read_bytes(i * 8, &mut buf);
                                vals.push(if is_float {
                                    PyVal::from_float(f64::from_ne_bytes(buf))
                                } else {
                                    py_int_val(i64::from_ne_bytes(buf))
                                });
                            }
                        }
                        ops::py_get_iter(py_list_val(vals))
                    }),
                ),
            ],
        )
    });

    let pool_ctor = make_fn("Pool", |args, kw| {
        let default_n = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(2);
        let procs = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "processes"))
            .filter(|v| !v.is_none())
            .and_then(as_i64)
            .map_or(default_n, |n| n.max(1) as usize);
        let pool = ProcessPoolInner::new(procs);
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

        let p_apply = Arc::clone(&pool);
        let apply_fn = make_fn("Pool.apply", move |aargs, akw| {
            let Some(&func) = aargs.first() else {
                return raise_exc("TypeError", "apply() missing func");
            };
            let fargs = aargs
                .get(1)
                .copied()
                .or_else(|| kw_get(akw, "args"))
                .map(collect_seq)
                .unwrap_or_default();
            match p_apply.submit(func, &fargs, &[]) {
                Ok(fut) => {
                    let rm = ops::py_getattr(fut, "result");
                    ops::call_value(rm, &[], &[])
                }
                Err(e) => raise_exc("RuntimeError", e),
            }
        });
        let p_map = Arc::clone(&pool);
        let map_fn = make_fn("Pool.map", move |margs, _| {
            let Some(&func) = margs.first() else {
                return raise_exc("TypeError", "map() missing func");
            };
            let items = margs.get(1).copied().map(collect_seq).unwrap_or_default();
            let mut futs = Vec::with_capacity(items.len());
            for item in items {
                match p_map.submit(func, &[item], &[]) {
                    Ok(f) => futs.push(f),
                    Err(e) => return raise_exc("RuntimeError", e),
                }
            }
            let mut out = Vec::with_capacity(futs.len());
            for f in futs {
                let rm = ops::py_getattr(f, "result");
                let r = ops::call_value(rm, &[], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                out.push(r);
            }
            py_list_val(out)
        });
        let p_star = Arc::clone(&pool);
        let starmap_fn = make_fn("Pool.starmap", move |margs, _| {
            let Some(&func) = margs.first() else {
                return raise_exc("TypeError", "starmap() missing func");
            };
            let items = margs.get(1).copied().map(collect_seq).unwrap_or_default();
            let mut futs = Vec::with_capacity(items.len());
            for item in items {
                let row = collect_seq(item);
                match p_star.submit(func, &row, &[]) {
                    Ok(f) => futs.push(f),
                    Err(e) => return raise_exc("RuntimeError", e),
                }
            }
            let mut out = Vec::with_capacity(futs.len());
            for f in futs {
                let rm = ops::py_getattr(f, "result");
                let r = ops::call_value(rm, &[], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                out.push(r);
            }
            py_list_val(out)
        });
        let p_close = Arc::clone(&pool);
        let p_join = Arc::clone(&pool);
        let p_term = Arc::clone(&pool);
        let sr_en = Arc::clone(&self_ref);
        let p_ex = Arc::clone(&pool);

        let obj = make_native_obj(
            "Pool",
            vec![
                ("apply".to_owned(), apply_fn),
                ("map".to_owned(), map_fn),
                ("starmap".to_owned(), starmap_fn),
                (
                    "close".to_owned(),
                    make_fn("Pool.close", move |_, _| {
                        p_close.shutdown_pool(false, false);
                        PyVal::NONE
                    }),
                ),
                (
                    "join".to_owned(),
                    make_fn("Pool.join", move |_, _| {
                        p_join.shutdown_pool(true, false);
                        PyVal::NONE
                    }),
                ),
                (
                    "terminate".to_owned(),
                    make_fn("Pool.terminate", move |_, _| {
                        p_term.shutdown_pool(true, true);
                        PyVal::NONE
                    }),
                ),
                (
                    "__enter__".to_owned(),
                    make_fn("__enter__", move |_, _| {
                        sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                    }),
                ),
                (
                    "__exit__".to_owned(),
                    make_fn("__exit__", move |_, _| {
                        p_ex.shutdown_pool(true, false);
                        PyVal::FALSE
                    }),
                ),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    let lock_ctor = make_fn("Lock", |_, _| {
        let th = pyc_rt::hooks::import_module_full("threading");
        let lk = ops::py_getattr(th, "Lock");
        ops::call_value(lk, &[], &[])
    });
    let event_ctor = make_fn("Event", |_, _| {
        let th = pyc_rt::hooks::import_module_full("threading");
        let ev = ops::py_getattr(th, "Event");
        ops::call_value(ev, &[], &[])
    });
    let manager_ctor = make_fn("Manager", |_, _| {
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
        let sr_en = Arc::clone(&self_ref);
        let obj = make_native_obj(
            "SyncManager",
            vec![
                (
                    "dict".to_owned(),
                    make_fn("Manager.dict", |_, _| py_dict_val(Vec::new())),
                ),
                (
                    "list".to_owned(),
                    make_fn("Manager.list", |_, _| py_list_val(Vec::new())),
                ),
                (
                    "shutdown".to_owned(),
                    make_fn("Manager.shutdown", |_, _| PyVal::NONE),
                ),
                (
                    "__enter__".to_owned(),
                    make_fn("__enter__", move |_, _| {
                        sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                    }),
                ),
                (
                    "__exit__".to_owned(),
                    make_fn("__exit__", |_, _| PyVal::FALSE),
                ),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    let cpu_count_fn = make_fn("cpu_count", |_, _| {
        py_int_val(
            std::thread::available_parallelism()
                .map(|n| n.get() as i64)
                .unwrap_or(1),
        )
    });
    let cur_proc_fn = make_fn("current_process", |_, _| {
        make_native_obj(
            "Process",
            vec![
                ("name".to_owned(), py_str_val("MainProcess")),
                (
                    "pid".to_owned(),
                    py_int_val(i64::from(os_ipc::current_pid())),
                ),
                ("daemon".to_owned(), PyVal::FALSE),
            ],
        )
    });
    let sm_get = Arc::clone(&start_method);
    let get_sm_fn = make_fn("get_start_method", move |_, _| {
        py_str_val(
            sm_get
                .lock()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "fork".to_owned()),
        )
    });
    let sm_set = Arc::clone(&start_method);
    let set_sm_fn = make_fn("set_start_method", move |args, _| {
        if let Some(m) = args.first().and_then(|&v| as_str_exact(v))
            && let Ok(mut g) = sm_set.lock()
        {
            *g = m;
        }
        PyVal::NONE
    });

    let shm_mod = build_shared_memory_module();
    let mp_mod_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let mp_ctx = Arc::clone(&mp_mod_ref);
    let get_context_fn = make_fn("get_context", move |_, _| {
        mp_ctx.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let m = make_module(
        "multiprocessing",
        vec![
            ("Process".to_owned(), process_ctor),
            ("Pipe".to_owned(), pipe_fn),
            ("Queue".to_owned(), queue_ctor),
            ("Pool".to_owned(), pool_ctor),
            ("Value".to_owned(), value_ctor),
            ("Array".to_owned(), array_ctor),
            ("Lock".to_owned(), lock_ctor),
            ("RLock".to_owned(), lock_ctor),
            ("Event".to_owned(), event_ctor),
            ("Manager".to_owned(), manager_ctor),
            ("cpu_count".to_owned(), cpu_count_fn),
            ("current_process".to_owned(), cur_proc_fn),
            ("get_start_method".to_owned(), get_sm_fn),
            ("set_start_method".to_owned(), set_sm_fn),
            ("get_context".to_owned(), get_context_fn),
            ("shared_memory".to_owned(), shm_mod),
        ],
    );
    if let Ok(mut g) = mp_mod_ref.lock() {
        *g = Some(m);
    }
    m
}
