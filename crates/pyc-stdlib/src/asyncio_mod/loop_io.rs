//! Event loop Python object wrapper, async socket I/O, and thread offloading.

#[allow(unused_imports)]
use super::*;

pub(super) fn wrap_handle_obj(cancelled: Arc<AtomicBool>, when_secs: Option<f64>) -> PyVal {
    let c = Arc::clone(&cancelled);
    let cancel_fn = make_fn("cancel", move |_, _| {
        c.store(true, AtomicOrdering::Release);
        PyVal::NONE
    });
    let c = Arc::clone(&cancelled);
    let cancelled_fn = make_fn("cancelled", move |_, _| {
        PyVal::from_bool(c.load(AtomicOrdering::Acquire))
    });
    let mut attrs = vec![
        ("cancel".to_owned(), cancel_fn),
        ("cancelled".to_owned(), cancelled_fn),
    ];
    if let Some(w) = when_secs {
        let when_fn = make_fn("when", move |_, _| PyVal::from_float(w));
        attrs.push(("when".to_owned(), when_fn));
        make_native_obj("TimerHandle", attrs)
    } else {
        make_native_obj("Handle", attrs)
    }
}

// =========================================================================
// `EventLoop` Python Wrapper
// =========================================================================

pub(super) fn wrap_loop_obj(lp: Arc<LoopState>) -> PyVal {
    let l = Arc::clone(&lp);
    let run_until_fn = make_fn("run_until_complete", move |args, _| {
        let Some(&aw) = args.first() else {
            return raise_exc(
                "TypeError",
                "run_until_complete() missing 1 required positional argument",
            );
        };
        let (fut, _) = match ensure_future_in(&l, aw) {
            Ok(p) => p,
            Err(e) => return e,
        };
        l.run_until_complete(&fut)
    });

    let l = Arc::clone(&lp);
    let run_forever_fn = make_fn("run_forever", move |_, _| {
        if let Err(e) = l.run_forever() {
            return raise_exc("RuntimeError", e);
        }
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let stop_fn = make_fn("stop", move |_, _| {
        if let Ok(mut d) = l.data.lock() {
            d.stopping = true;
        }
        l.reactor.wake();
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let is_running_fn = make_fn("is_running", move |_, _| {
        PyVal::from_bool(l.data.lock().ok().map(|d| d.running).unwrap_or(false))
    });

    let l = Arc::clone(&lp);
    let is_closed_fn = make_fn("is_closed", move |_, _| {
        PyVal::from_bool(l.data.lock().ok().map(|d| d.closed).unwrap_or(true))
    });

    let l = Arc::clone(&lp);
    let close_fn = make_fn("close", move |_, _| {
        l.close();
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let time_fn = make_fn("time", move |_, _| PyVal::from_float(l.time_secs()));

    let l = Arc::clone(&lp);
    let create_future_fn = make_fn("create_future", move |_, _| {
        wrap_future_obj(FutureState::new(Arc::clone(&l)))
    });

    let l = Arc::clone(&lp);
    let create_task_fn = make_fn("create_task", move |args, kw| {
        let Some(&coro) = args.first() else {
            return raise_exc("TypeError", "create_task() missing 1 required argument");
        };
        let name = kw_get(kw, "name").filter(|v| !v.is_none()).map(fmt::py_str);
        let task = TaskState::spawn(Arc::clone(&l), coro, name);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        wrap_task_obj(task)
    });

    let l = Arc::clone(&lp);
    let call_soon_fn = make_fn("call_soon", move |args, _| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "call_soon() missing callback");
        };
        let cb_args: Vec<PyVal> = args[1..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        l.schedule_ready(ReadyItem::PyCallback {
            func,
            args: cb_args,
            cancelled: Arc::clone(&cancelled),
        });
        wrap_handle_obj(cancelled, None)
    });

    let l = Arc::clone(&lp);
    let call_soon_ts_fn = make_fn("call_soon_threadsafe", move |args, _| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "call_soon_threadsafe() missing callback");
        };
        let cb_args: Vec<PyVal> = args[1..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        l.schedule_ready_and_wake(ReadyItem::PyCallback {
            func,
            args: cb_args,
            cancelled: Arc::clone(&cancelled),
        });
        wrap_handle_obj(cancelled, None)
    });

    let l = Arc::clone(&lp);
    let call_later_fn = make_fn("call_later", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "call_later() requires delay and callback");
        }
        let delay = as_f64(args[0]).unwrap_or(0.0).max(0.0);
        let func = args[1];
        let cb_args: Vec<PyVal> = args[2..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        let when = Instant::now() + Duration::from_secs_f64(delay);
        let when_secs = l.time_secs() + delay;
        let cancelled = Arc::new(AtomicBool::new(false));
        l.schedule_timer_item(
            when,
            ReadyItem::PyCallback {
                func,
                args: cb_args,
                cancelled: Arc::clone(&cancelled),
            },
            Arc::clone(&cancelled),
        );
        wrap_handle_obj(cancelled, Some(when_secs))
    });

    let l = Arc::clone(&lp);
    let call_at_fn = make_fn("call_at", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "call_at() requires when and callback");
        }
        let when_secs = as_f64(args[0]).unwrap_or(0.0);
        let delay = (when_secs - l.time_secs()).max(0.0);
        let func = args[1];
        let cb_args: Vec<PyVal> = args[2..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        let when = Instant::now() + Duration::from_secs_f64(delay);
        let cancelled = Arc::new(AtomicBool::new(false));
        l.schedule_timer_item(
            when,
            ReadyItem::PyCallback {
                func,
                args: cb_args,
                cancelled: Arc::clone(&cancelled),
            },
            Arc::clone(&cancelled),
        );
        wrap_handle_obj(cancelled, Some(when_secs))
    });

    let l = Arc::clone(&lp);
    let add_reader_fn = make_fn("add_reader", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "add_reader() requires fd and callback");
        }
        let fd = match fileobj_to_fd(args[0]) {
            Ok(fd) => fd,
            Err(e) => return raise_exc("ValueError", e),
        };
        let func = args[1];
        let cb_args: Vec<PyVal> = args[2..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        l.set_reader(fd, FdCallback::Py(func, cb_args));
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let remove_reader_fn = make_fn("remove_reader", move |args, _| {
        let Some(&fobj) = args.first() else {
            return PyVal::FALSE;
        };
        let Ok(fd) = fileobj_to_fd(fobj) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(l.remove_reader(fd))
    });

    let l = Arc::clone(&lp);
    let add_writer_fn = make_fn("add_writer", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "add_writer() requires fd and callback");
        }
        let fd = match fileobj_to_fd(args[0]) {
            Ok(fd) => fd,
            Err(e) => return raise_exc("ValueError", e),
        };
        let func = args[1];
        let cb_args: Vec<PyVal> = args[2..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        l.set_writer(fd, FdCallback::Py(func, cb_args));
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let remove_writer_fn = make_fn("remove_writer", move |args, _| {
        let Some(&fobj) = args.first() else {
            return PyVal::FALSE;
        };
        let Ok(fd) = fileobj_to_fd(fobj) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(l.remove_writer(fd))
    });

    let l = Arc::clone(&lp);
    let sock_recv_fn = make_fn("sock_recv", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sock_recv() requires sock and nbytes");
        }
        loop_sock_recv(&l, args[0], as_i64(args[1]).unwrap_or(4096).max(1) as usize)
    });

    let l = Arc::clone(&lp);
    let sock_sendall_fn = make_fn("sock_sendall", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sock_sendall() requires sock and data");
        }
        let Some(data) = as_bytes_exact(args[1]) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        loop_sock_sendall(&l, args[0], data)
    });

    let l = Arc::clone(&lp);
    let sock_connect_fn = make_fn("sock_connect", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sock_connect() requires sock and address");
        }
        loop_sock_connect(&l, args[0], args[1])
    });

    let l = Arc::clone(&lp);
    let sock_accept_fn = make_fn("sock_accept", move |args, _| {
        let Some(&sock_val) = args.first() else {
            return raise_exc("TypeError", "sock_accept() requires sock");
        };
        loop_sock_accept(&l, sock_val)
    });

    let l = Arc::clone(&lp);
    let run_in_exec_fn = make_fn("run_in_executor", move |args, _| {
        if args.len() < 2 {
            return raise_exc(
                "TypeError",
                "run_in_executor() requires executor and func arguments",
            );
        }
        let func = args[1];
        let f_args: Vec<PyVal> = args[2..].to_vec();
        spawn_in_worker_thread(&l, func, f_args, Vec::new())
    });

    let shutdown_ag_fn = make_fn("shutdown_asyncgens", |_, _| {
        make_ready_awaitable(PyVal::NONE)
    });
    let shutdown_exec_fn = make_fn("shutdown_default_executor", |_, _| {
        make_ready_awaitable(PyVal::NONE)
    });

    make_native_obj_with(
        "EventLoop",
        vec![
            ("run_until_complete".to_owned(), run_until_fn),
            ("run_forever".to_owned(), run_forever_fn),
            ("stop".to_owned(), stop_fn),
            ("is_running".to_owned(), is_running_fn),
            ("is_closed".to_owned(), is_closed_fn),
            ("close".to_owned(), close_fn),
            ("time".to_owned(), time_fn),
            ("create_future".to_owned(), create_future_fn),
            ("create_task".to_owned(), create_task_fn),
            ("call_soon".to_owned(), call_soon_fn),
            ("call_soon_threadsafe".to_owned(), call_soon_ts_fn),
            ("call_later".to_owned(), call_later_fn),
            ("call_at".to_owned(), call_at_fn),
            ("add_reader".to_owned(), add_reader_fn),
            ("remove_reader".to_owned(), remove_reader_fn),
            ("add_writer".to_owned(), add_writer_fn),
            ("remove_writer".to_owned(), remove_writer_fn),
            ("sock_recv".to_owned(), sock_recv_fn),
            ("sock_sendall".to_owned(), sock_sendall_fn),
            ("sock_connect".to_owned(), sock_connect_fn),
            ("sock_accept".to_owned(), sock_accept_fn),
            ("run_in_executor".to_owned(), run_in_exec_fn),
            ("shutdown_asyncgens".to_owned(), shutdown_ag_fn),
            ("shutdown_default_executor".to_owned(), shutdown_exec_fn),
        ],
        LoopHandle(lp),
    )
}

// =========================================================================
// Low-Level Event-Driven Socket Ops (`loop.sock_*`)
// =========================================================================

pub(super) fn sock_raw_fd(sock_val: PyVal) -> Option<i32> {
    fileobj_to_fd(sock_val).ok().filter(|&fd| fd >= 0)
}

pub(super) fn loop_sock_recv(lp: &Arc<LoopState>, sock_val: PyVal, nbytes: usize) -> PyVal {
    let Some(sock) = extract_socket_handle(sock_val) else {
        return raise_exc("TypeError", "expected socket object");
    };
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    let try_once = move |s: &Arc<Mutex<SockInner>>| -> io::Result<Vec<u8>> {
        let mut g = s
            .lock()
            .map_err(|_| io::Error::other("socket lock poisoned"))?;
        let mut buf = vec![0u8; nbytes];
        let n = match &mut *g {
            SockInner::TcpStream(st) => {
                let _ = st.set_nonblocking(true);
                st.read(&mut buf)?
            }
            #[cfg(unix)]
            SockInner::UnixStream(st) => {
                let _ = st.set_nonblocking(true);
                st.read(&mut buf)?
            }
            _ => return Err(io::Error::other("socket is not connected")),
        };
        buf.truncate(n);
        Ok(buf)
    };

    match try_once(&sock) {
        Ok(b) => {
            let _ = fut.set_result(py_bytes_val(b));
            return fut_obj;
        }
        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
        Err(e) => {
            let _ = fut.set_exception(make_exc_instance("OSError", e.to_string()));
            return fut_obj;
        }
    }

    let Some(fd) = sock_raw_fd(sock_val) else {
        let _ = fut.set_exception(make_exc_instance("OSError", "invalid socket fd"));
        return fut_obj;
    };
    let f_c = Arc::clone(&fut);
    let s_c = Arc::clone(&sock);
    let lp_c = Arc::clone(lp);
    fut.set_on_cancel(move |_| {
        lp_c.remove_reader(fd);
    });
    lp.set_reader(
        fd,
        FdCallback::Rust(Arc::new(move |lp_now| {
            if f_c.is_done() {
                lp_now.remove_reader(fd);
                return;
            }
            match try_once(&s_c) {
                Ok(b) => {
                    lp_now.remove_reader(fd);
                    let _ = f_c.set_result(py_bytes_val(b));
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => {
                    lp_now.remove_reader(fd);
                    let _ = f_c.set_exception(make_exc_instance("OSError", e.to_string()));
                }
            }
        })),
    );
    fut_obj
}

pub(super) fn loop_sock_sendall(lp: &Arc<LoopState>, sock_val: PyVal, data: Vec<u8>) -> PyVal {
    let Some(sock) = extract_socket_handle(sock_val) else {
        return raise_exc("TypeError", "expected socket object");
    };
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));
    if data.is_empty() {
        let _ = fut.set_result(PyVal::NONE);
        return fut_obj;
    }
    let state = Arc::new(Mutex::new((data, 0usize)));

    let try_step =
        |s: &Arc<Mutex<SockInner>>, st: &Arc<Mutex<(Vec<u8>, usize)>>| -> io::Result<bool> {
            let mut guard = st
                .lock()
                .map_err(|_| io::Error::other("write buffer poisoned"))?;
            let mut sg = s
                .lock()
                .map_err(|_| io::Error::other("socket lock poisoned"))?;
            while guard.1 < guard.0.len() {
                let slice = &guard.0[guard.1..];
                let n = match &mut *sg {
                    SockInner::TcpStream(stream) => {
                        let _ = stream.set_nonblocking(true);
                        stream.write(slice)?
                    }
                    #[cfg(unix)]
                    SockInner::UnixStream(stream) => {
                        let _ = stream.set_nonblocking(true);
                        stream.write(slice)?
                    }
                    _ => return Err(io::Error::other("socket is not connected")),
                };
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "socket write zero",
                    ));
                }
                guard.1 += n;
            }
            Ok(true)
        };

    match try_step(&sock, &state) {
        Ok(true) => {
            let _ = fut.set_result(PyVal::NONE);
            return fut_obj;
        }
        Ok(false) => {}
        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
        Err(e) => {
            let _ = fut.set_exception(make_exc_instance("OSError", e.to_string()));
            return fut_obj;
        }
    }

    let Some(fd) = sock_raw_fd(sock_val) else {
        let _ = fut.set_exception(make_exc_instance("OSError", "invalid socket fd"));
        return fut_obj;
    };
    let f_c = Arc::clone(&fut);
    let s_c = Arc::clone(&sock);
    let st_c = Arc::clone(&state);
    let lp_c = Arc::clone(lp);
    fut.set_on_cancel(move |_| {
        lp_c.remove_writer(fd);
    });
    lp.set_writer(
        fd,
        FdCallback::Rust(Arc::new(move |lp_now| {
            if f_c.is_done() {
                lp_now.remove_writer(fd);
                return;
            }
            match try_step(&s_c, &st_c) {
                Ok(true) => {
                    lp_now.remove_writer(fd);
                    let _ = f_c.set_result(PyVal::NONE);
                }
                Ok(false) => {}
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => {
                    lp_now.remove_writer(fd);
                    let _ = f_c.set_exception(make_exc_instance("OSError", e.to_string()));
                }
            }
        })),
    );
    fut_obj
}

pub(super) fn loop_sock_connect(lp: &Arc<LoopState>, sock_val: PyVal, addr_val: PyVal) -> PyVal {
    let Some(sock) = extract_socket_handle(sock_val) else {
        return raise_exc("TypeError", "expected socket object");
    };
    let items = collect_seq(addr_val);
    if items.len() < 2 {
        return raise_exc("TypeError", "address must be a (host, port) tuple");
    }
    let host = fmt::py_str(items[0]);
    let port = as_i64(items[1]).unwrap_or(0) as u16;
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    let lp_c = Arc::clone(lp);
    let f_c = Arc::clone(&fut);
    let s_c = Arc::clone(&sock);
    std::thread::spawn(move || {
        let host_r = if host.is_empty() {
            "127.0.0.1".to_owned()
        } else {
            host
        };
        let res = TcpStream::connect((host_r.as_str(), port));
        lp_c.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        lp_c.schedule_rust_from_thread(move |_| match res {
            Ok(stream) => {
                let _ = stream.set_nonblocking(true);
                if let Ok(mut g) = s_c.lock() {
                    *g = SockInner::TcpStream(stream);
                }
                let _ = f_c.set_result(PyVal::NONE);
            }
            Err(e) => {
                let _ = f_c.set_exception(make_exc_instance("OSError", e.to_string()));
            }
        });
    });
    fut_obj
}

pub(super) fn loop_sock_accept(lp: &Arc<LoopState>, sock_val: PyVal) -> PyVal {
    let Some(sock) = extract_socket_handle(sock_val) else {
        return raise_exc("TypeError", "expected socket object");
    };
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    let try_acc = |s: &Arc<Mutex<SockInner>>| -> io::Result<(TcpStream, SocketAddr)> {
        let g = s
            .lock()
            .map_err(|_| io::Error::other("socket lock poisoned"))?;
        match &*g {
            SockInner::TcpListener(l) => {
                let _ = l.set_nonblocking(true);
                l.accept()
            }
            _ => Err(io::Error::other("socket is not listening")),
        }
    };

    match try_acc(&sock) {
        Ok((stream, addr)) => {
            let _ = stream.set_nonblocking(true);
            let pair = py_tuple_val(vec![
                wrap_tcp_stream(stream),
                py_tuple_val(vec![
                    py_str_val(addr.ip().to_string()),
                    py_int_val(i64::from(addr.port())),
                ]),
            ]);
            let _ = fut.set_result(pair);
            return fut_obj;
        }
        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
        Err(e) => {
            let _ = fut.set_exception(make_exc_instance("OSError", e.to_string()));
            return fut_obj;
        }
    }

    let Some(fd) = sock_raw_fd(sock_val) else {
        let _ = fut.set_exception(make_exc_instance("OSError", "invalid listening socket fd"));
        return fut_obj;
    };
    let f_c = Arc::clone(&fut);
    let s_c = Arc::clone(&sock);
    let lp_c = Arc::clone(lp);
    fut.set_on_cancel(move |_| {
        lp_c.remove_reader(fd);
    });
    lp.set_reader(
        fd,
        FdCallback::Rust(Arc::new(move |lp_now| {
            if f_c.is_done() {
                lp_now.remove_reader(fd);
                return;
            }
            match try_acc(&s_c) {
                Ok((stream, addr)) => {
                    lp_now.remove_reader(fd);
                    let _ = stream.set_nonblocking(true);
                    let pair = py_tuple_val(vec![
                        wrap_tcp_stream(stream),
                        py_tuple_val(vec![
                            py_str_val(addr.ip().to_string()),
                            py_int_val(i64::from(addr.port())),
                        ]),
                    ]);
                    let _ = f_c.set_result(pair);
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => {
                    lp_now.remove_reader(fd);
                    let _ = f_c.set_exception(make_exc_instance("OSError", e.to_string()));
                }
            }
        })),
    );
    fut_obj
}

// =========================================================================
// Thread Offloading (`to_thread`, `run_in_executor`)
// =========================================================================

pub(super) fn spawn_in_worker_thread(
    lp: &Arc<LoopState>,
    func: PyVal,
    pos_args: Vec<PyVal>,
    kw_args: Vec<(String, PyVal)>,
) -> PyVal {
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    pin(func);
    for &a in &pos_args {
        pin(a);
    }
    for &(_, v) in &kw_args {
        pin(v);
    }
    let mod_globals = pyc_rt::hooks::current_globals_frame();
    let ctx_snap = with_thread(|ts| ts.context_vars.clone());
    for &(_, v) in &ctx_snap {
        pin(v);
    }

    pyc_rt::arena::mark_multi_threaded();
    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    let lp_c = Arc::clone(lp);
    let f_c = Arc::clone(&fut);

    std::thread::spawn(move || {
        let _thread_guard = PythonThreadGuard::enter();
        frame_enter();
        pyc_rt::hooks::push_globals_frame_opt(mod_globals);
        let prev_ctx = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, ctx_snap));

        let res = ops::call_value(func, &pos_args, &kw_args);
        let outcome = if ops::has_exc() {
            Err(take_pending_exc())
        } else {
            pin(res);
            Ok(res)
        };

        let _ = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, prev_ctx));
        pyc_rt::hooks::pop_globals_frame();
        frame_exit(PyVal::NONE);

        dec_ref(func);
        for a in pos_args {
            dec_ref(a);
        }
        for (_, v) in kw_args {
            dec_ref(v);
        }

        lp_c.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        lp_c.schedule_rust_from_thread(move |_| match outcome {
            Ok(val) => {
                let _ = f_c.set_result(val);
            }
            Err(exc) => {
                let _ = f_c.set_exception(exc);
            }
        });
    });

    fut_obj
}

// =========================================================================
// High-Level Combinators (`gather`, `wait_for`, `wait`, `shield`, `timeout`, `TaskGroup`)
// =========================================================================
