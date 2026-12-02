//! Async TCP/TLS `Server` (`start_server`) and async subprocess pipes.

#[allow(unused_imports)]
use super::*;

pub(super) struct ServerInner {
    pub(super) listeners: Vec<(TcpListener, i32, PyVal)>,
    pub(super) serving: bool,
    pub(super) closed: bool,
    pub(super) client_cb: PyVal,
    pub(super) ssl_ctx: Option<Arc<Mutex<SslContextState>>>,
    pub(super) limit: usize,
    pub(super) close_waiters: Vec<Arc<FutureState>>,
}

pub(super) struct ServerState {
    pub(super) loop_state: Arc<LoopState>,
    pub(super) inner: Mutex<ServerInner>,
}

impl ServerState {
    pub(super) fn start_accepting(self: &Arc<Self>) {
        let fds_and_listeners: Vec<i32> = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if g.closed || g.serving {
                return;
            }
            g.serving = true;
            g.listeners.iter().map(|(_, fd, _)| *fd).collect()
        };
        for (idx, fd) in fds_and_listeners.into_iter().enumerate() {
            if fd < 0 {
                continue;
            }
            let srv = Arc::clone(self);
            self.loop_state.set_reader(
                fd,
                FdCallback::Rust(Arc::new(move |lp| {
                    srv.on_accept_ready(lp, idx);
                })),
            );
        }
    }

    pub(super) fn on_accept_ready(self: &Arc<Self>, lp: &Arc<LoopState>, idx: usize) {
        let (accepted_streams, client_cb, ssl_ctx, limit) = {
            let Ok(g) = self.inner.lock() else {
                return;
            };
            if g.closed || !g.serving {
                return;
            }
            let Some((listener, _, _)) = g.listeners.get(idx) else {
                return;
            };
            let mut batch = Vec::new();
            loop {
                match listener.accept() {
                    Ok((stream, _addr)) => batch.push(stream),
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
            (batch, g.client_cb, g.ssl_ctx.clone(), g.limit)
        };

        for stream in accepted_streams {
            let tls_conn = if let Some(ref ctx_arc) = ssl_ctx {
                let Ok(cg) = ctx_arc.lock() else {
                    continue;
                };
                match build_server_tls_conn(&cg) {
                    Ok(c) => Some(Connection::Server(c)),
                    Err(_) => continue,
                }
            } else {
                None
            };
            let Ok(transport) = AsyncTransport::new(Arc::clone(lp), stream, tls_conn, limit) else {
                continue;
            };
            let is_tls = transport
                .inner
                .lock()
                .ok()
                .map(|g| g.handshaking)
                .unwrap_or(false);
            if is_tls {
                let hs_fut = FutureState::new(Arc::clone(lp));
                if let Ok(mut g) = transport.inner.lock() {
                    g.handshake_fut = Some(Arc::clone(&hs_fut));
                }
                let t_c = Arc::clone(&transport);
                let hs_c = Arc::clone(&hs_fut);
                let cb = client_cb;
                hs_fut.add_rust_waiter(move |lp_now| {
                    if matches!(hs_c.status_snapshot(), FutureStatus::Finished(_)) {
                        dispatch_server_client(lp_now, cb, t_c);
                    }
                });
                transport.drive_io();
            } else {
                dispatch_server_client(lp, client_cb, transport);
            }
        }
    }

    pub(super) fn close(&self) {
        let (fds, waiters) = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if g.closed {
                return;
            }
            g.closed = true;
            g.serving = false;
            let fds: Vec<i32> = g.listeners.iter().map(|(_, fd, _)| *fd).collect();
            g.listeners.clear();
            (fds, std::mem::take(&mut g.close_waiters))
        };
        for fd in fds {
            if fd >= 0 {
                self.loop_state.remove_fd_all(fd);
            }
        }
        for w in waiters {
            let _ = w.set_result(PyVal::NONE);
        }
    }
}

pub(super) fn dispatch_server_client(
    lp: &Arc<LoopState>,
    client_cb: PyVal,
    transport: Arc<AsyncTransport>,
) {
    let (reader, writer) = make_stream_reader_writer(Arc::clone(&transport));
    transport.drive_io();
    let res = ops::call_value(client_cb, &[reader, writer], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return;
    }
    // If `client_connected_cb` is an `async def` coroutine (or returns an awaitable), schedule as Task!
    if is_coroutine_or_awaitable(res) {
        let _ = TaskState::spawn(Arc::clone(lp), res, None);
    }
}

pub(super) fn is_coroutine_or_awaitable(v: PyVal) -> bool {
    let Some(id) = v.as_obj() else {
        return false;
    };
    pyc_rt::arena::with_obj(id, |o| match o {
        PyObject::Generator(g) => g.kind == pyc_rt::heap::PyGenKind::Coroutine,
        PyObject::NativeObj { attrs, .. } => attrs.iter().any(|(k, _)| k == "__await__"),
        PyObject::Instance(inst) => {
            pyc_rt::heap::class_lookup_arena(inst.class, "__await__").is_some()
        }
        _ => false,
    })
    .unwrap_or(false)
}

pub(super) fn asyncio_start_server_impl(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let lp = match require_running_loop() {
        Ok(l) => l,
        Err(e) => return e,
    };
    let Some(&client_cb) = args.first() else {
        return raise_exc(
            "TypeError",
            "start_server() missing required client_connected_cb",
        );
    };
    pin(client_cb);
    let host = args
        .get(1)
        .copied()
        .or_else(|| kw_get(kw, "host"))
        .filter(|v| !v.is_none())
        .map(fmt::py_str)
        .unwrap_or_else(|| "127.0.0.1".to_owned());
    let port = args
        .get(2)
        .copied()
        .or_else(|| kw_get(kw, "port"))
        .and_then(as_i64)
        .unwrap_or(0) as u16;
    let limit = kw_get(kw, "limit")
        .and_then(as_i64)
        .unwrap_or(65_536)
        .max(1024) as usize;
    let start_serving = kw_get(kw, "start_serving").is_none_or(ops::py_truthy);
    let ssl_ctx = match kw_get(kw, "ssl").filter(|v| !v.is_none()) {
        Some(sv) => match extract_ssl_context(sv) {
            Some(c) => Some(c),
            None => return raise_exc("TypeError", "server ssl argument must be an SSLContext"),
        },
        None => None,
    };

    let listener = match TcpListener::bind((host.as_str(), port)) {
        Ok(l) => l,
        Err(e) => return sock_io_err(&e),
    };
    if let Err(e) = listener.set_nonblocking(true) {
        return sock_io_err(&e);
    }
    #[cfg(unix)]
    let fd = listener.as_raw_fd();
    #[cfg(not(unix))]
    let fd = -1;
    let sock_py = match listener.try_clone() {
        Ok(cloned) => crate::sys_net_mod::wrap_tcp_listener(cloned),
        Err(_) => PyVal::NONE,
    };
    pin(sock_py);

    let srv = Arc::new(ServerState {
        loop_state: Arc::clone(&lp),
        inner: Mutex::new(ServerInner {
            listeners: vec![(listener, fd, sock_py)],
            serving: false,
            closed: false,
            client_cb,
            ssl_ctx,
            limit,
            close_waiters: Vec::new(),
        }),
    });

    if start_serving {
        srv.start_accepting();
    }

    let srv_obj = wrap_server_obj(srv);
    make_ready_awaitable(srv_obj)
}

pub(super) fn wrap_server_obj(srv: Arc<ServerState>) -> PyVal {
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let s = Arc::clone(&srv);
    let close_fn = make_fn("close", move |_, _| {
        s.close();
        PyVal::NONE
    });

    let s = Arc::clone(&srv);
    let is_serving_fn = make_fn("is_serving", move |_, _| {
        PyVal::from_bool(s.inner.lock().ok().map(|g| g.serving).unwrap_or(false))
    });

    let s = Arc::clone(&srv);
    let start_serving_fn = make_fn("start_serving", move |_, _| {
        s.start_accepting();
        make_ready_awaitable(PyVal::NONE)
    });

    let s = Arc::clone(&srv);
    let wait_closed_fn = make_fn("wait_closed", move |_, _| {
        let fut = {
            let Ok(mut g) = s.inner.lock() else {
                return make_ready_awaitable(PyVal::NONE);
            };
            if g.closed {
                return make_ready_awaitable(PyVal::NONE);
            }
            let f = FutureState::new(Arc::clone(&s.loop_state));
            g.close_waiters.push(Arc::clone(&f));
            f
        };
        wrap_future_obj(fut)
    });

    let s = Arc::clone(&srv);
    let serve_forever_fn = make_fn("serve_forever", move |_, _| {
        s.start_accepting();
        let fut = {
            let Ok(mut g) = s.inner.lock() else {
                return make_ready_awaitable(PyVal::NONE);
            };
            if g.closed {
                return make_ready_awaitable(PyVal::NONE);
            }
            let f = FutureState::new(Arc::clone(&s.loop_state));
            let s_c = Arc::clone(&s);
            f.set_on_cancel(move |_| s_c.close());
            g.close_waiters.push(Arc::clone(&f));
            f
        };
        wrap_future_obj(fut)
    });

    let sr = Arc::clone(&self_ref);
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let me = sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        make_ready_awaitable(me)
    });

    let s = Arc::clone(&srv);
    let aexit_fn = make_fn("__aexit__", move |_, _| {
        s.close();
        make_ready_awaitable(PyVal::FALSE)
    });

    let s = Arc::clone(&srv);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        if name == "sockets" {
            let socks: Vec<PyVal> = s
                .inner
                .lock()
                .ok()
                .map(|g| g.listeners.iter().map(|(_, _, pv)| *pv).collect())
                .unwrap_or_default();
            return py_tuple_val(socks);
        }
        raise_exc(
            "AttributeError",
            format!("'Server' object has no attribute '{name}'"),
        )
    });

    let obj = make_native_obj(
        "Server",
        vec![
            ("close".to_owned(), close_fn),
            ("is_serving".to_owned(), is_serving_fn),
            ("start_serving".to_owned(), start_serving_fn),
            ("serve_forever".to_owned(), serve_forever_fn),
            ("wait_closed".to_owned(), wait_closed_fn),
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
            ("__getattr__".to_owned(), getattr_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// Async Subprocesses (`create_subprocess_exec`, `create_subprocess_shell`)
// =========================================================================

pub(super) struct PipeReaderInner {
    pub(super) buf: Vec<u8>,
    pub(super) eof: bool,
    pub(super) pending_read: Option<PendingRead>,
}

pub(super) struct PipeReaderState {
    pub(super) loop_state: Arc<LoopState>,
    pub(super) inner: Mutex<PipeReaderInner>,
}

pub(super) fn spawn_pipe_reader<R: Read + Send + 'static>(
    lp: &Arc<LoopState>,
    mut pipe: R,
) -> (Arc<PipeReaderState>, PyVal) {
    let st = Arc::new(PipeReaderState {
        loop_state: Arc::clone(lp),
        inner: Mutex::new(PipeReaderInner {
            buf: Vec::new(),
            eof: false,
            pending_read: None,
        }),
    });

    let st_bg = Arc::clone(&st);
    let lp_bg = Arc::clone(lp);
    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    std::thread::spawn(move || {
        let mut tmp = [0u8; 8192];
        loop {
            match pipe.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let chunk = tmp[..n].to_vec();
                    let st_c = Arc::clone(&st_bg);
                    lp_bg.schedule_rust_from_thread(move |_| {
                        let resolved = {
                            let Ok(mut g) = st_c.inner.lock() else {
                                return;
                            };
                            g.buf.extend_from_slice(&chunk);
                            try_satisfy_pipe_read(&mut g)
                        };
                        if let Some((f, res)) = resolved {
                            match res {
                                Ok(v) => {
                                    let _ = f.set_result(v);
                                }
                                Err(e) => {
                                    let _ = f.set_exception(e);
                                }
                            }
                        }
                    });
                }
            }
        }
        lp_bg.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        let st_c = Arc::clone(&st_bg);
        lp_bg.schedule_rust_from_thread(move |_| {
            let resolved = {
                let Ok(mut g) = st_c.inner.lock() else {
                    return;
                };
                g.eof = true;
                try_satisfy_pipe_read(&mut g)
            };
            if let Some((f, res)) = resolved {
                match res {
                    Ok(v) => {
                        let _ = f.set_result(v);
                    }
                    Err(e) => {
                        let _ = f.set_exception(e);
                    }
                }
            }
        });
    });

    let obj = wrap_pipe_stream_reader(Arc::clone(&st));
    (st, obj)
}

pub(super) fn try_satisfy_pipe_read(
    g: &mut PipeReaderInner,
) -> Option<(Arc<FutureState>, Result<PyVal, PyVal>)> {
    let pr = g.pending_read.take()?;
    if pr.future.is_done() {
        return None;
    }
    match &pr.kind {
        ReadRequestKind::Any(n) => {
            if !g.buf.is_empty() {
                let take = (*n).min(g.buf.len());
                let out: Vec<u8> = g.buf.drain(..take).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                Some((pr.future, Ok(py_bytes_val(Vec::new()))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::All => {
            if g.eof {
                let out = std::mem::take(&mut g.buf);
                Some((pr.future, Ok(py_bytes_val(out))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::Exactly(n) => {
            let need = *n;
            if g.buf.len() >= need {
                let out: Vec<u8> = g.buf.drain(..need).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                let partial = std::mem::take(&mut g.buf);
                Some((
                    pr.future,
                    Err(make_incomplete_read_exc(&partial, Some(need))),
                ))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::Until(sep) => {
            if let Some(pos) = find_subslice(&g.buf, sep) {
                let end = pos + sep.len();
                let out: Vec<u8> = g.buf.drain(..end).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                let partial = std::mem::take(&mut g.buf);
                Some((pr.future, Ok(py_bytes_val(partial))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
    }
}

pub(super) fn submit_pipe_read(st: &Arc<PipeReaderState>, kind: ReadRequestKind) -> PyVal {
    let fut = FutureState::new(Arc::clone(&st.loop_state));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));
    let immediate = {
        let Ok(mut g) = st.inner.lock() else {
            return raise_exc("RuntimeError", "pipe reader lock poisoned");
        };
        g.pending_read = Some(PendingRead {
            kind,
            future: Arc::clone(&fut),
        });
        try_satisfy_pipe_read(&mut g)
    };
    if let Some((f, res)) = immediate {
        match res {
            Ok(v) => {
                let _ = f.set_result(v);
            }
            Err(e) => {
                let _ = f.set_exception(e);
            }
        }
    }
    fut_obj
}

pub(super) fn wrap_pipe_stream_reader(st: Arc<PipeReaderState>) -> PyVal {
    let s = Arc::clone(&st);
    let read_fn = make_fn("read", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(-1);
        if n == 0 {
            return make_ready_awaitable(py_bytes_val(Vec::new()));
        }
        submit_pipe_read(
            &s,
            if n < 0 {
                ReadRequestKind::All
            } else {
                ReadRequestKind::Any(n as usize)
            },
        )
    });

    let s = Arc::clone(&st);
    let readline_fn = make_fn("readline", move |_, _| {
        submit_pipe_read(&s, ReadRequestKind::Until(b"\n".to_vec()))
    });

    let s = Arc::clone(&st);
    let readexactly_fn = make_fn("readexactly", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(0).max(0) as usize;
        submit_pipe_read(&s, ReadRequestKind::Exactly(n))
    });

    let s = Arc::clone(&st);
    let at_eof_fn = make_fn("at_eof", move |_, _| {
        let e = s
            .inner
            .lock()
            .ok()
            .map(|g| g.eof && g.buf.is_empty())
            .unwrap_or(true);
        PyVal::from_bool(e)
    });

    make_native_obj(
        "StreamReader",
        vec![
            ("read".to_owned(), read_fn),
            ("readline".to_owned(), readline_fn),
            ("readexactly".to_owned(), readexactly_fn),
            ("at_eof".to_owned(), at_eof_fn),
        ],
    )
}

pub(super) fn wrap_pipe_stdin_writer(stdin_slot: Arc<Mutex<Option<ChildStdin>>>) -> PyVal {
    let s = Arc::clone(&stdin_slot);
    let write_fn = make_fn("write", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        if let Ok(mut g) = s.lock()
            && let Some(ref mut sin) = *g
            && let Err(e) = sin.write_all(&data)
        {
            return py_io_err(&e);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&stdin_slot);
    let drain_fn = make_fn("drain", move |_, _| {
        if let Ok(mut g) = s.lock()
            && let Some(ref mut sin) = *g
        {
            let _ = sin.flush();
        }
        make_ready_awaitable(PyVal::NONE)
    });

    let s = Arc::clone(&stdin_slot);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = s.lock() {
            *g = None;
        }
        PyVal::NONE
    });

    let s = Arc::clone(&stdin_slot);
    let write_eof_fn = make_fn("write_eof", move |_, _| {
        if let Ok(mut g) = s.lock() {
            *g = None;
        }
        PyVal::NONE
    });

    let wait_closed_fn = make_fn("wait_closed", |_, _| make_ready_awaitable(PyVal::NONE));

    make_native_obj(
        "StreamWriter",
        vec![
            ("write".to_owned(), write_fn),
            ("drain".to_owned(), drain_fn),
            ("write_eof".to_owned(), write_eof_fn),
            ("close".to_owned(), close_fn),
            ("wait_closed".to_owned(), wait_closed_fn),
        ],
    )
}

pub(super) fn spawn_async_process(
    lp: &Arc<LoopState>,
    mut cmd: Command,
    kw: &[(String, PyVal)],
) -> PyVal {
    let stdin_spec = kw_get(kw, "stdin").and_then(as_i64);
    let stdout_spec = kw_get(kw, "stdout").and_then(as_i64);
    let stderr_spec = kw_get(kw, "stderr").and_then(as_i64);

    match stdin_spec {
        Some(SUBPROC_PIPE) => {
            cmd.stdin(Stdio::piped());
        }
        Some(SUBPROC_DEVNULL) => {
            cmd.stdin(Stdio::null());
        }
        _ => {
            cmd.stdin(Stdio::inherit());
        }
    }
    match stdout_spec {
        Some(SUBPROC_PIPE) => {
            cmd.stdout(Stdio::piped());
        }
        Some(SUBPROC_DEVNULL) => {
            cmd.stdout(Stdio::null());
        }
        _ => {
            cmd.stdout(Stdio::inherit());
        }
    }
    match stderr_spec {
        Some(SUBPROC_PIPE) => {
            cmd.stderr(Stdio::piped());
        }
        Some(SUBPROC_DEVNULL) => {
            cmd.stderr(Stdio::null());
        }
        _ => {
            cmd.stderr(Stdio::inherit());
        }
    }

    if let Some(cwd_v) = kw_get(kw, "cwd").filter(|v| !v.is_none()) {
        cmd.current_dir(fmt::py_str(cwd_v));
    }

    let mut child: Child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return py_io_err(&e),
    };
    let pid = i64::from(child.id());

    let stdin_slot = Arc::new(Mutex::new(child.stdin.take()));
    let stdin_py = if stdin_slot.lock().ok().is_some_and(|g| g.is_some()) {
        wrap_pipe_stdin_writer(Arc::clone(&stdin_slot))
    } else {
        PyVal::NONE
    };
    let (stdout_st, stdout_py) = match child.stdout.take() {
        Some(p) => {
            let (s, o) = spawn_pipe_reader(lp, p);
            (Some(s), o)
        }
        None => (None, PyVal::NONE),
    };
    let (stderr_st, stderr_py) = match child.stderr.take() {
        Some(p) => {
            let (s, o) = spawn_pipe_reader(lp, p);
            (Some(s), o)
        }
        None => (None, PyVal::NONE),
    };

    let returncode = Arc::new(Mutex::new(None::<i64>));
    let exit_fut = FutureState::new(Arc::clone(lp));
    let child_arc = Arc::new(Mutex::new(Some(child)));

    // Dedicated waiter thread reaps child exit without blocking the event loop!
    let rc_bg = Arc::clone(&returncode);
    let ef_bg = Arc::clone(&exit_fut);
    let lp_bg = Arc::clone(lp);
    let child_bg = Arc::clone(&child_arc);
    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    std::thread::spawn(move || {
        let code = loop {
            let poll_res = child_bg.lock().ok().and_then(|mut g| {
                let ch = g.as_mut()?;
                ch.try_wait().ok().flatten()
            });
            if let Some(status) = poll_res {
                break i64::from(status.code().unwrap_or(-1));
            }
            if child_bg.lock().ok().is_none_or(|g| g.is_none()) {
                break -1;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        if let Ok(mut g) = rc_bg.lock() {
            *g = Some(code);
        }
        lp_bg.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        lp_bg.schedule_rust_from_thread(move |_| {
            let _ = ef_bg.set_result(py_int_val(code));
        });
    });

    let ef = Arc::clone(&exit_fut);
    let wait_fn = make_fn("wait", move |_, _| wrap_future_obj(Arc::clone(&ef)));

    let lp_c = Arc::clone(lp);
    let sin_c = Arc::clone(&stdin_slot);
    let sout_c = stdout_st.clone();
    let serr_c = stderr_st.clone();
    let ef_c = Arc::clone(&exit_fut);
    let communicate_fn = make_fn("communicate", move |args, _| {
        if let Some(&inp) = args.first()
            && !inp.is_none()
        {
            let Some(bytes) = as_bytes_exact(inp) else {
                return raise_exc("TypeError", "input must be bytes");
            };
            if let Ok(mut g) = sin_c.lock()
                && let Some(ref mut sin) = *g
            {
                let _ = sin.write_all(&bytes);
                let _ = sin.flush();
            }
        }
        if let Ok(mut g) = sin_c.lock() {
            *g = None;
        }
        let mut futs: Vec<Arc<FutureState>> = vec![Arc::clone(&ef_c)];
        let out_fut = sout_c.as_ref().and_then(|st| {
            let v = submit_pipe_read(st, ReadRequestKind::All);
            extract_future(v)
        });
        let err_fut = serr_c.as_ref().and_then(|st| {
            let v = submit_pipe_read(st, ReadRequestKind::All);
            extract_future(v)
        });
        if let Some(ref f) = out_fut {
            futs.push(Arc::clone(f));
        }
        if let Some(ref f) = err_fut {
            futs.push(Arc::clone(f));
        }
        let done_fut = FutureState::new(Arc::clone(&lp_c));
        let done_obj = wrap_future_obj(Arc::clone(&done_fut));
        let rem = Arc::new(AtomicUsize::new(futs.len()));
        for f in futs {
            let r_c = Arc::clone(&rem);
            let d_c = Arc::clone(&done_fut);
            let of_c = out_fut.clone();
            let ef2_c = err_fut.clone();
            f.add_rust_waiter(move |_| {
                if r_c.fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
                    let out_v = of_c
                        .as_ref()
                        .map(|x| match x.status_snapshot() {
                            FutureStatus::Finished(v) => v,
                            _ => PyVal::NONE,
                        })
                        .unwrap_or(PyVal::NONE);
                    let err_v = ef2_c
                        .as_ref()
                        .map(|x| match x.status_snapshot() {
                            FutureStatus::Finished(v) => v,
                            _ => PyVal::NONE,
                        })
                        .unwrap_or(PyVal::NONE);
                    let _ = d_c.set_result(py_tuple_val(vec![out_v, err_v]));
                }
            });
        }
        done_obj
    });

    let ch_k = Arc::clone(&child_arc);
    let kill_fn = make_fn("kill", move |_, _| {
        if let Ok(mut g) = ch_k.lock()
            && let Some(ref mut ch) = *g
        {
            let _ = ch.kill();
        }
        PyVal::NONE
    });

    let ch_t = Arc::clone(&child_arc);
    let terminate_fn = make_fn("terminate", move |_, _| {
        if let Ok(mut g) = ch_t.lock()
            && let Some(ref mut ch) = *g
        {
            let _ = ch.kill();
        }
        PyVal::NONE
    });

    let rc_attr = Arc::clone(&returncode);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        match name.as_str() {
            "returncode" => match rc_attr.lock().ok().and_then(|g| *g) {
                Some(c) => py_int_val(c),
                None => PyVal::NONE,
            },
            _ => raise_exc(
                "AttributeError",
                format!("'Process' object has no attribute '{name}'"),
            ),
        }
    });

    let proc_obj = make_native_obj(
        "Process",
        vec![
            ("pid".to_owned(), py_int_val(pid)),
            ("stdin".to_owned(), stdin_py),
            ("stdout".to_owned(), stdout_py),
            ("stderr".to_owned(), stderr_py),
            ("wait".to_owned(), wait_fn),
            ("communicate".to_owned(), communicate_fn),
            ("kill".to_owned(), kill_fn),
            ("terminate".to_owned(), terminate_fn),
            ("__getattr__".to_owned(), getattr_fn),
        ],
    );
    make_ready_awaitable(proc_obj)
}

// =========================================================================
// Public Module Builders (`asyncio` and `asyncio.subprocess`)
// =========================================================================
