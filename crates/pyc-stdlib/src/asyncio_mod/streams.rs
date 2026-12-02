//! Async TCP/TLS transport, `StreamReader`, `StreamWriter`, and `open_connection`.

#[allow(unused_imports)]
use super::*;

pub(super) enum ReadRequestKind {
    Any(usize),
    All,
    Exactly(usize),
    Until(Vec<u8>),
}

pub(super) struct PendingRead {
    pub(super) kind: ReadRequestKind,
    pub(super) future: Arc<FutureState>,
}

pub(super) struct AsyncTransportInner {
    pub(super) stream: Option<TcpStream>,
    pub(super) fd: i32,
    pub(super) tls: Option<Connection>,
    pub(super) handshaking: bool,
    pub(super) handshake_fut: Option<Arc<FutureState>>,
    pub(super) read_buf: Vec<u8>,
    pub(super) write_buf: Vec<u8>,
    pub(super) eof: bool,
    pub(super) write_eof_requested: bool,
    pub(super) write_eof_sent: bool,
    pub(super) closing: bool,
    pub(super) closed: bool,
    pub(super) limit: usize,
    pub(super) read_err: Option<PyVal>,
    pub(super) pending_read: Option<PendingRead>,
    pub(super) drain_waiters: Vec<Arc<FutureState>>,
    pub(super) close_waiters: Vec<Arc<FutureState>>,
    pub(super) local_addr: Option<SocketAddr>,
    pub(super) peer_addr: Option<SocketAddr>,
}

pub(super) struct AsyncTransport {
    pub(super) loop_state: Arc<LoopState>,
    pub(super) inner: Mutex<AsyncTransportInner>,
}

impl AsyncTransport {
    pub(super) fn new(
        loop_state: Arc<LoopState>,
        stream: TcpStream,
        tls: Option<Connection>,
        limit: usize,
    ) -> io::Result<Arc<Self>> {
        stream.set_nonblocking(true)?;
        #[cfg(unix)]
        let fd = stream.as_raw_fd();
        #[cfg(not(unix))]
        let fd = -1;
        let local_addr = stream.local_addr().ok();
        let peer_addr = stream.peer_addr().ok();
        let handshaking = tls.is_some();
        Ok(Arc::new(Self {
            loop_state,
            inner: Mutex::new(AsyncTransportInner {
                stream: Some(stream),
                fd,
                tls,
                handshaking,
                handshake_fut: None,
                read_buf: Vec::new(),
                write_buf: Vec::new(),
                eof: false,
                write_eof_requested: false,
                write_eof_sent: false,
                closing: false,
                closed: false,
                limit: limit.max(1024),
                read_err: None,
                pending_read: None,
                drain_waiters: Vec::new(),
                close_waiters: Vec::new(),
                local_addr,
                peer_addr,
            }),
        }))
    }

    pub(super) fn drive_io(self: &Arc<Self>) {
        enum Action {
            ResolveHandshake(Arc<FutureState>, Result<(), PyVal>),
            ResolveDrains(Vec<Arc<FutureState>>, Result<(), PyVal>),
            ResolveCloses(Vec<Arc<FutureState>>),
            SatisfyRead(Arc<FutureState>, Result<PyVal, PyVal>),
        }
        let mut actions: Vec<Action> = Vec::new();
        let fd_interest: Option<(i32, bool, bool)>;

        {
            let Ok(mut guard) = self.inner.lock() else {
                return;
            };
            let g = &mut *guard;
            if g.closed {
                return;
            }
            let fd = g.fd;
            let mut fatal_err: Option<PyVal> = None;

            // 1. Move plaintext `write_buf` into `rustls` writer if TLS is active & handshaken.
            if !g.handshaking
                && !g.write_buf.is_empty()
                && let Some(ref mut tls) = g.tls
            {
                let to_write = std::mem::take(&mut g.write_buf);
                let _ = tls.writer().write_all(&to_write);
            }

            // 2. Drive socket reads & writes (TLS or plaintext).
            let has_tls = g.tls.is_some();
            if has_tls {
                let mut stream_opt = g.stream.take();
                if let (Some(stream), Some(tls)) = (stream_opt.as_mut(), g.tls.as_mut()) {
                    // Flush outgoing TLS records.
                    while tls.wants_write() {
                        match tls.write_tls(stream) {
                            Ok(0) => break,
                            Ok(_) => {}
                            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                            Err(e) => {
                                fatal_err = Some(make_tls_or_io_exc(&e));
                                break;
                            }
                        }
                    }
                    // Read incoming TLS records and process packets.
                    if fatal_err.is_none() && !g.eof {
                        loop {
                            match tls.read_tls(stream) {
                                Ok(0) => {
                                    g.eof = true;
                                    break;
                                }
                                Ok(_) => match tls.process_new_packets() {
                                    Ok(io_state) => {
                                        if io_state.peer_has_closed() {
                                            g.eof = true;
                                        }
                                        let mut tmp = [0u8; 8192];
                                        loop {
                                            match tls.reader().read(&mut tmp) {
                                                Ok(0) => break,
                                                Ok(n) => g.read_buf.extend_from_slice(&tmp[..n]),
                                                Err(ref e)
                                                    if e.kind() == io::ErrorKind::WouldBlock =>
                                                {
                                                    break;
                                                }
                                                Err(ref e)
                                                    if e.kind() == io::ErrorKind::UnexpectedEof =>
                                                {
                                                    g.eof = true;
                                                    break;
                                                }
                                                Err(e) => {
                                                    fatal_err = Some(make_tls_or_io_exc(&e));
                                                    break;
                                                }
                                            }
                                        }
                                        if fatal_err.is_some() || g.eof {
                                            break;
                                        }
                                    }
                                    Err(tls_err) => {
                                        // Flush any TLS alert generated by `process_new_packets`.
                                        while tls.wants_write() {
                                            if tls.write_tls(stream).is_err() {
                                                break;
                                            }
                                        }
                                        let io_err =
                                            io::Error::new(io::ErrorKind::InvalidData, tls_err);
                                        fatal_err = Some(make_tls_or_io_exc(&io_err));
                                        break;
                                    }
                                },
                                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                                Err(e) => {
                                    fatal_err = Some(make_tls_or_io_exc(&e));
                                    break;
                                }
                            }
                        }
                    }
                    // Flush any newly generated handshake/app TLS packets!
                    if fatal_err.is_none() {
                        while tls.wants_write() {
                            match tls.write_tls(stream) {
                                Ok(0) => break,
                                Ok(_) => {}
                                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                                Err(e) => {
                                    fatal_err = Some(make_tls_or_io_exc(&e));
                                    break;
                                }
                            }
                        }
                    }
                    // Check handshake completion.
                    if fatal_err.is_none() && g.handshaking && !tls.is_handshaking() {
                        g.handshaking = false;
                        if let Some(hf) = g.handshake_fut.take() {
                            actions.push(Action::ResolveHandshake(hf, Ok(())));
                        }
                        if !g.write_buf.is_empty() {
                            let to_write = std::mem::take(&mut g.write_buf);
                            let _ = tls.writer().write_all(&to_write);
                            while tls.wants_write() {
                                match tls.write_tls(stream) {
                                    Ok(0) => break,
                                    Ok(_) => {}
                                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                                    Err(_) => break,
                                }
                            }
                        }
                    } else if g.handshaking && g.eof && fatal_err.is_none() {
                        let e = io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "EOF occurred during TLS handshake",
                        );
                        fatal_err = Some(make_tls_or_io_exc(&e));
                    }
                    // Handle graceful write_eof / close_notify once flushed.
                    if fatal_err.is_none()
                        && g.write_eof_requested
                        && !g.write_eof_sent
                        && g.write_buf.is_empty()
                        && !tls.wants_write()
                    {
                        tls.send_close_notify();
                        while tls.wants_write() {
                            if tls.write_tls(stream).is_err() {
                                break;
                            }
                        }
                        let _ = stream.shutdown(Shutdown::Write);
                        g.write_eof_sent = true;
                    }
                }
                g.stream = stream_opt;
            } else {
                // Plaintext TCP stream I/O.
                let mut stream_opt = g.stream.take();
                if let Some(stream) = stream_opt.as_mut() {
                    while !g.write_buf.is_empty() {
                        match stream.write(&g.write_buf) {
                            Ok(0) => {
                                fatal_err =
                                    Some(make_exc_instance("BrokenPipeError", "write zero"));
                                break;
                            }
                            Ok(n) => {
                                g.write_buf.drain(..n);
                            }
                            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                            Err(e) => {
                                fatal_err = Some(make_io_exc(&e));
                                break;
                            }
                        }
                    }
                    if fatal_err.is_none()
                        && g.write_eof_requested
                        && !g.write_eof_sent
                        && g.write_buf.is_empty()
                    {
                        let _ = stream.shutdown(Shutdown::Write);
                        g.write_eof_sent = true;
                    }
                    if fatal_err.is_none() && !g.eof && !g.closing {
                        let mut tmp = [0u8; 8192];
                        loop {
                            match stream.read(&mut tmp) {
                                Ok(0) => {
                                    g.eof = true;
                                    break;
                                }
                                Ok(n) => {
                                    g.read_buf.extend_from_slice(&tmp[..n]);
                                    if g.read_buf.len() >= g.limit * 4 {
                                        break;
                                    }
                                }
                                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                                Err(e) => {
                                    fatal_err = Some(make_io_exc(&e));
                                    break;
                                }
                            }
                        }
                    }
                }
                g.stream = stream_opt;
            }

            // 3. Propagate fatal error if encountered.
            if let Some(exc) = fatal_err {
                pin(exc);
                g.read_err = Some(exc);
                g.eof = true;
                g.closed = true;
                if let Some(hf) = g.handshake_fut.take() {
                    actions.push(Action::ResolveHandshake(hf, Err(exc)));
                }
                let drains = std::mem::take(&mut g.drain_waiters);
                if !drains.is_empty() {
                    actions.push(Action::ResolveDrains(drains, Err(exc)));
                }
                if let Some(pr) = g.pending_read.take() {
                    actions.push(Action::SatisfyRead(pr.future, Err(exc)));
                }
                let closes = std::mem::take(&mut g.close_waiters);
                if !closes.is_empty() {
                    actions.push(Action::ResolveCloses(closes));
                }
                g.stream = None;
                fd_interest = Some((fd, false, false));
            } else {
                // 4. Resolve drain waiters if write buffers are empty.
                let tls_wants_write = g.tls.as_ref().is_some_and(|c| c.wants_write());
                if g.write_buf.is_empty() && !tls_wants_write {
                    let drains = std::mem::take(&mut g.drain_waiters);
                    if !drains.is_empty() {
                        actions.push(Action::ResolveDrains(drains, Ok(())));
                    }
                    if g.closing {
                        if let Some(ref mut tls) = g.tls
                            && !g.write_eof_sent
                        {
                            tls.send_close_notify();
                            if let Some(ref mut s) = g.stream {
                                while tls.wants_write() {
                                    if tls.write_tls(s).is_err() {
                                        break;
                                    }
                                }
                            }
                            g.write_eof_sent = true;
                        }
                        if let Some(ref s) = g.stream {
                            let _ = s.shutdown(Shutdown::Both);
                        }
                        g.stream = None;
                        g.closed = true;
                        g.eof = true;
                        let closes = std::mem::take(&mut g.close_waiters);
                        if !closes.is_empty() {
                            actions.push(Action::ResolveCloses(closes));
                        }
                    }
                }

                // 5. Try satisfying any pending `StreamReader` request.
                if let Some(res) = try_satisfy_read_locked(g) {
                    actions.push(Action::SatisfyRead(res.0, res.1));
                }

                // 6. Compute exact `OsReactor` interest mask.
                if g.closed {
                    fd_interest = Some((fd, false, false));
                } else {
                    let want_r = !g.eof
                        && !g.closing
                        && (g.handshaking
                            || g.pending_read.is_some()
                            || g.read_buf.len() < g.limit * 2);
                    let want_w = !g.write_buf.is_empty() || tls_wants_write;
                    fd_interest = Some((fd, want_r, want_w));
                }
            }
        }

        // Apply FD interest updates outside transport mutex.
        if let Some((fd, want_r, want_w)) = fd_interest
            && fd >= 0
        {
            if want_r {
                let t = Arc::clone(self);
                self.loop_state
                    .set_reader(fd, FdCallback::Rust(Arc::new(move |_| t.drive_io())));
            } else {
                self.loop_state.remove_reader(fd);
            }
            if want_w {
                let t = Arc::clone(self);
                self.loop_state
                    .set_writer(fd, FdCallback::Rust(Arc::new(move |_| t.drive_io())));
            } else {
                self.loop_state.remove_writer(fd);
            }
        }

        // Fire future resolutions outside transport mutex.
        for act in actions {
            match act {
                Action::ResolveHandshake(f, Ok(())) => {
                    let _ = f.set_result(PyVal::NONE);
                }
                Action::ResolveHandshake(f, Err(e)) => {
                    let _ = f.set_exception(e);
                }
                Action::ResolveDrains(list, Ok(())) => {
                    for f in list {
                        let _ = f.set_result(PyVal::NONE);
                    }
                }
                Action::ResolveDrains(list, Err(e)) => {
                    for f in list {
                        let _ = f.set_exception(e);
                    }
                }
                Action::ResolveCloses(list) => {
                    for f in list {
                        let _ = f.set_result(PyVal::NONE);
                    }
                }
                Action::SatisfyRead(f, Ok(val)) => {
                    let _ = f.set_result(val);
                }
                Action::SatisfyRead(f, Err(e)) => {
                    let _ = f.set_exception(e);
                }
            }
        }
    }
}

pub(super) fn make_io_exc(e: &io::Error) -> PyVal {
    let kind = match e.kind() {
        io::ErrorKind::TimedOut => "TimeoutError",
        io::ErrorKind::BrokenPipe => "BrokenPipeError",
        io::ErrorKind::ConnectionReset => "ConnectionResetError",
        io::ErrorKind::ConnectionRefused => "ConnectionRefusedError",
        io::ErrorKind::ConnectionAborted => "ConnectionAbortedError",
        _ => "OSError",
    };
    make_exc_instance(kind, e.to_string())
}

pub(super) fn make_tls_or_io_exc(e: &io::Error) -> PyVal {
    let _ = raise_rustls_io_error(e);
    take_pending_exc()
}

pub(super) fn try_satisfy_read_locked(
    g: &mut AsyncTransportInner,
) -> Option<(Arc<FutureState>, Result<PyVal, PyVal>)> {
    let pr = g.pending_read.take()?;
    if pr.future.is_done() {
        return None;
    }
    if let Some(err) = g.read_err
        && g.read_buf.is_empty()
    {
        return Some((pr.future, Err(err)));
    }
    match &pr.kind {
        ReadRequestKind::Any(n) => {
            if !g.read_buf.is_empty() {
                let take = (*n).min(g.read_buf.len());
                let out: Vec<u8> = g.read_buf.drain(..take).collect();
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
                let out = std::mem::take(&mut g.read_buf);
                Some((pr.future, Ok(py_bytes_val(out))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::Exactly(n) => {
            let need = *n;
            if g.read_buf.len() >= need {
                let out: Vec<u8> = g.read_buf.drain(..need).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                let partial = std::mem::take(&mut g.read_buf);
                let exc = make_incomplete_read_exc(&partial, Some(need));
                Some((pr.future, Err(exc)))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::Until(sep) => {
            if let Some(pos) = find_subslice(&g.read_buf, sep) {
                let end = pos + sep.len();
                if end > g.limit && sep.len() == 1 {
                    let _ = g.read_buf.drain(..end);
                    let exc = make_limit_overrun_exc(
                        "Separator is found, but chunk is longer than limit",
                        end,
                    );
                    return Some((pr.future, Err(exc)));
                }
                let out: Vec<u8> = g.read_buf.drain(..end).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                let partial = std::mem::take(&mut g.read_buf);
                if sep.as_slice() == b"\n" {
                    // `readline()` returns partial bytes without raising on EOF.
                    Some((pr.future, Ok(py_bytes_val(partial))))
                } else {
                    let exc = make_incomplete_read_exc(&partial, None);
                    Some((pr.future, Err(exc)))
                }
            } else if g.read_buf.len() > g.limit * 4 {
                let consumed = g.read_buf.len();
                let exc = make_limit_overrun_exc(
                    "Separator is not found, and chunk exceed the limit",
                    consumed,
                );
                Some((pr.future, Err(exc)))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
    }
}

pub(super) fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

pub(super) fn make_stream_reader_writer(transport: Arc<AsyncTransport>) -> (PyVal, PyVal) {
    let reader = wrap_stream_reader(Arc::clone(&transport));
    let writer = wrap_stream_writer(transport);
    (reader, writer)
}

pub(super) fn submit_read_request(transport: &Arc<AsyncTransport>, kind: ReadRequestKind) -> PyVal {
    let fut = FutureState::new(Arc::clone(&transport.loop_state));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    // Check immediately if already satisfiable (or install `pending_read`).
    let immediate = {
        let Ok(mut g) = transport.inner.lock() else {
            return raise_exc("RuntimeError", "StreamReader lock poisoned");
        };
        g.pending_read = Some(PendingRead {
            kind,
            future: Arc::clone(&fut),
        });
        try_satisfy_read_locked(&mut g)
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
        return fut_obj;
    }
    transport.drive_io();
    fut_obj
}

pub(super) fn wrap_stream_reader(transport: Arc<AsyncTransport>) -> PyVal {
    let t = Arc::clone(&transport);
    let read_fn = make_fn("read", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(-1);
        if n == 0 {
            return make_ready_awaitable(py_bytes_val(Vec::new()));
        }
        let kind = if n < 0 {
            ReadRequestKind::All
        } else {
            ReadRequestKind::Any(n as usize)
        };
        submit_read_request(&t, kind)
    });

    let t = Arc::clone(&transport);
    let readline_fn = make_fn("readline", move |_, _| {
        submit_read_request(&t, ReadRequestKind::Until(b"\n".to_vec()))
    });

    let t = Arc::clone(&transport);
    let readexactly_fn = make_fn("readexactly", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
        if n < 0 {
            return raise_exc("ValueError", "readexactly size can not be less than zero");
        }
        if n == 0 {
            return make_ready_awaitable(py_bytes_val(Vec::new()));
        }
        submit_read_request(&t, ReadRequestKind::Exactly(n as usize))
    });

    let t = Arc::clone(&transport);
    let readuntil_fn = make_fn("readuntil", move |args, kw| {
        let sep_val = args.first().copied().or_else(|| kw_get(kw, "separator"));
        let sep = match sep_val {
            Some(v) => match as_bytes_exact(v) {
                Some(b) => b,
                None => return raise_exc("TypeError", "separator must be bytes"),
            },
            None => b"\n".to_vec(),
        };
        if sep.is_empty() {
            return raise_exc("ValueError", "Separator should be at least one-byte string");
        }
        // Note: `readuntil(b"\n")` should raise IncompleteReadError on EOF without `\n`.
        // Handle non-empty sep via `Until`, checking empty partial carefully if needed.
        submit_read_request(&t, ReadRequestKind::Until(sep))
    });

    let t = Arc::clone(&transport);
    let at_eof_fn = make_fn("at_eof", move |_, _| {
        let eof = t
            .inner
            .lock()
            .ok()
            .map(|g| g.eof && g.read_buf.is_empty())
            .unwrap_or(true);
        PyVal::from_bool(eof)
    });

    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sr = Arc::clone(&self_ref);
    let aiter_fn = make_fn("__aiter__", move |_, _| {
        sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let t = Arc::clone(&transport);
    let anext_fn = make_fn("__anext__", move |_, _| {
        let line_aw = submit_read_request(&t, ReadRequestKind::Until(b"\n".to_vec()));
        let Some(f) = extract_future(line_aw) else {
            return line_aw;
        };
        let out = FutureState::new(Arc::clone(&f.loop_state));
        let out_obj = wrap_future_obj(Arc::clone(&out));
        let f_c = Arc::clone(&f);
        let out_c = Arc::clone(&out);
        f.add_rust_waiter(move |_| match f_c.status_snapshot() {
            FutureStatus::Finished(v) => {
                if as_bytes_exact(v).is_some_and(|b| b.is_empty()) {
                    let _ = out_c.set_exception(make_exc_instance("StopAsyncIteration", ""));
                } else {
                    let _ = out_c.set_result(v);
                }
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
    });

    let obj = make_native_obj(
        "StreamReader",
        vec![
            ("read".to_owned(), read_fn),
            ("readline".to_owned(), readline_fn),
            ("readexactly".to_owned(), readexactly_fn),
            ("readuntil".to_owned(), readuntil_fn),
            ("at_eof".to_owned(), at_eof_fn),
            ("__aiter__".to_owned(), aiter_fn),
            ("__anext__".to_owned(), anext_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

pub(super) fn wrap_stream_writer(transport: Arc<AsyncTransport>) -> PyVal {
    let t = Arc::clone(&transport);
    let write_fn = make_fn("write", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        if let Ok(mut g) = t.inner.lock() {
            if g.closed {
                return raise_exc("ConnectionResetError", "Cannot write to closing transport");
            }
            g.write_buf.extend_from_slice(&data);
        }
        t.drive_io();
        PyVal::NONE
    });

    let t = Arc::clone(&transport);
    let writelines_fn = make_fn("writelines", move |args, _| {
        let Some(&seq) = args.first() else {
            return raise_exc("TypeError", "writelines() missing 1 required argument");
        };
        let items = collect_seq(seq);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if let Ok(mut g) = t.inner.lock() {
            for item in items {
                let Some(b) = as_bytes_exact(item) else {
                    return raise_exc("TypeError", "a bytes-like object is required");
                };
                g.write_buf.extend_from_slice(&b);
            }
        }
        t.drive_io();
        PyVal::NONE
    });

    let t = Arc::clone(&transport);
    let drain_fn = make_fn("drain", move |_, _| {
        t.drive_io();
        let fut = {
            let Ok(mut g) = t.inner.lock() else {
                return make_ready_awaitable(PyVal::NONE);
            };
            let tls_wants_write = g.tls.as_ref().is_some_and(|c| c.wants_write());
            if g.closed || (g.write_buf.is_empty() && !tls_wants_write) {
                return make_ready_awaitable(PyVal::NONE);
            }
            let f = FutureState::new(Arc::clone(&t.loop_state));
            g.drain_waiters.push(Arc::clone(&f));
            f
        };
        wrap_future_obj(fut)
    });

    let t = Arc::clone(&transport);
    let write_eof_fn = make_fn("write_eof", move |_, _| {
        if let Ok(mut g) = t.inner.lock() {
            g.write_eof_requested = true;
        }
        t.drive_io();
        PyVal::NONE
    });

    let can_write_eof_fn = make_fn("can_write_eof", |_, _| PyVal::TRUE);

    let t = Arc::clone(&transport);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = t.inner.lock() {
            g.closing = true;
        }
        t.drive_io();
        PyVal::NONE
    });

    let t = Arc::clone(&transport);
    let is_closing_fn = make_fn("is_closing", move |_, _| {
        let c = t
            .inner
            .lock()
            .ok()
            .map(|g| g.closing || g.closed)
            .unwrap_or(true);
        PyVal::from_bool(c)
    });

    let t = Arc::clone(&transport);
    let wait_closed_fn = make_fn("wait_closed", move |_, _| {
        t.drive_io();
        let fut = {
            let Ok(mut g) = t.inner.lock() else {
                return make_ready_awaitable(PyVal::NONE);
            };
            if g.closed {
                return make_ready_awaitable(PyVal::NONE);
            }
            let f = FutureState::new(Arc::clone(&t.loop_state));
            g.close_waiters.push(Arc::clone(&f));
            f
        };
        wrap_future_obj(fut)
    });

    let t = Arc::clone(&transport);
    let get_extra_fn = make_fn("get_extra_info", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        let Ok(g) = t.inner.lock() else {
            return default;
        };
        match name.as_str() {
            "sockname" => match g.local_addr {
                Some(a) => py_tuple_val(vec![
                    py_str_val(a.ip().to_string()),
                    py_int_val(i64::from(a.port())),
                ]),
                None => default,
            },
            "peername" => match g.peer_addr {
                Some(a) => py_tuple_val(vec![
                    py_str_val(a.ip().to_string()),
                    py_int_val(i64::from(a.port())),
                ]),
                None => default,
            },
            "cipher" => g.tls.as_ref().map_or(default, tls_cipher_tuple),
            "peercert" => g
                .tls
                .as_ref()
                .map_or(default, |c| tls_peercert_val(c, false)),
            "ssl_object" => {
                if g.tls.is_none() {
                    return default;
                }
                let t2 = Arc::clone(&t);
                let version_fn = make_fn("version", move |_, _| {
                    let v = t2
                        .inner
                        .lock()
                        .ok()
                        .and_then(|gg| gg.tls.as_ref().and_then(tls_version_str));
                    match v {
                        Some(s) => py_str_val(s),
                        None => PyVal::NONE,
                    }
                });
                let t2 = Arc::clone(&t);
                let alpn_fn = make_fn("selected_alpn_protocol", move |_, _| {
                    t2.inner
                        .lock()
                        .ok()
                        .and_then(|gg| gg.tls.as_ref().map(tls_alpn_str))
                        .unwrap_or(PyVal::NONE)
                });
                let t2 = Arc::clone(&t);
                let cipher_fn = make_fn("cipher", move |_, _| {
                    t2.inner
                        .lock()
                        .ok()
                        .and_then(|gg| gg.tls.as_ref().map(tls_cipher_tuple))
                        .unwrap_or(PyVal::NONE)
                });
                make_native_obj(
                    "SSLObject",
                    vec![
                        ("version".to_owned(), version_fn),
                        ("selected_alpn_protocol".to_owned(), alpn_fn),
                        ("cipher".to_owned(), cipher_fn),
                    ],
                )
            }
            _ => default,
        }
    });

    make_native_obj(
        "StreamWriter",
        vec![
            ("write".to_owned(), write_fn),
            ("writelines".to_owned(), writelines_fn),
            ("drain".to_owned(), drain_fn),
            ("write_eof".to_owned(), write_eof_fn),
            ("can_write_eof".to_owned(), can_write_eof_fn),
            ("close".to_owned(), close_fn),
            ("is_closing".to_owned(), is_closing_fn),
            ("wait_closed".to_owned(), wait_closed_fn),
            ("get_extra_info".to_owned(), get_extra_fn),
        ],
    )
}

pub(super) fn asyncio_open_connection_impl(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let lp = match require_running_loop() {
        Ok(l) => l,
        Err(e) => return e,
    };
    let host = args
        .first()
        .copied()
        .or_else(|| kw_get(kw, "host"))
        .filter(|v| !v.is_none())
        .map(fmt::py_str)
        .unwrap_or_else(|| "127.0.0.1".to_owned());
    let port = args
        .get(1)
        .copied()
        .or_else(|| kw_get(kw, "port"))
        .and_then(as_i64)
        .unwrap_or(0) as u16;
    let limit = kw_get(kw, "limit")
        .and_then(as_i64)
        .unwrap_or(65_536)
        .max(1024) as usize;
    let ssl_val = kw_get(kw, "ssl").filter(|v| !v.is_none());
    let server_hostname = kw_get(kw, "server_hostname")
        .filter(|v| !v.is_none())
        .map(fmt::py_str)
        .unwrap_or_else(|| host.clone());

    let tls_conn = if let Some(sv) = ssl_val {
        if let Some(flag) = sv.as_bool() {
            if !flag {
                None
            } else {
                // `ssl=True` -> default client TLS context with webpki-roots.
                let mut st = SslContextState {
                    protocol: crate::ssl_mod::PROTOCOL_TLS_CLIENT,
                    verify_mode: crate::ssl_mod::CERT_REQUIRED,
                    check_hostname: true,
                    options: 0,
                    roots: rustls::RootCertStore::empty(),
                    cert_chain: Vec::new(),
                    private_key: None,
                    alpn_protocols: Vec::new(),
                };
                st.roots
                    .extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
                match build_client_tls_conn(&st, Some(&server_hostname)) {
                    Ok(c) => Some(Connection::Client(c)),
                    Err(e) => return raise_exc("SSLError", e),
                }
            }
        } else if let Some(ctx_arc) = extract_ssl_context(sv) {
            let Ok(cg) = ctx_arc.lock() else {
                return raise_exc("RuntimeError", "SSLContext lock poisoned");
            };
            match build_client_tls_conn(&cg, Some(&server_hostname)) {
                Ok(c) => Some(Connection::Client(c)),
                Err(e) => return raise_exc("SSLError", e),
            }
        } else {
            return raise_exc(
                "TypeError",
                "ssl argument must be bool, None, or SSLContext",
            );
        }
    } else {
        None
    };

    let fut = FutureState::new(Arc::clone(&lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    // Resolve and initiate TCP connect off the loop thread (avoiding blocking DNS or SYN),
    // then hand the non-blocking TcpStream back to the event loop reactor for TLS + I/O!
    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    let lp_c = Arc::clone(&lp);
    let f_c = Arc::clone(&fut);
    std::thread::spawn(move || {
        let resolved: io::Result<TcpStream> = (|| {
            let addrs: Vec<SocketAddr> = (host.as_str(), port).to_socket_addrs()?.collect();
            let mut last_err = None;
            for addr in addrs {
                match TcpStream::connect(addr) {
                    Ok(s) => return Ok(s),
                    Err(e) => last_err = Some(e),
                }
            }
            Err(last_err.unwrap_or_else(|| io::Error::other("could not resolve address")))
        })();
        lp_c.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        lp_c.schedule_rust_from_thread(move |lp_now| match resolved {
            Ok(stream) => match AsyncTransport::new(Arc::clone(lp_now), stream, tls_conn, limit) {
                Ok(transport) => {
                    let is_tls = transport
                        .inner
                        .lock()
                        .ok()
                        .map(|g| g.handshaking)
                        .unwrap_or(false);
                    if is_tls {
                        let hs_fut = FutureState::new(Arc::clone(lp_now));
                        if let Ok(mut g) = transport.inner.lock() {
                            g.handshake_fut = Some(Arc::clone(&hs_fut));
                        }
                        let t_c = Arc::clone(&transport);
                        let f_done = Arc::clone(&f_c);
                        let hs_c = Arc::clone(&hs_fut);
                        hs_fut.add_rust_waiter(move |_| match hs_c.status_snapshot() {
                            FutureStatus::Finished(_) => {
                                let (r, w) = make_stream_reader_writer(t_c);
                                let _ = f_done.set_result(py_tuple_val(vec![r, w]));
                            }
                            FutureStatus::Failed(e) => {
                                let _ = f_done.set_exception(e);
                            }
                            FutureStatus::Cancelled(m) => {
                                let _ = f_done.cancel(m);
                            }
                            FutureStatus::Pending => {}
                        });
                        transport.drive_io();
                    } else {
                        let (r, w) = make_stream_reader_writer(Arc::clone(&transport));
                        transport.drive_io();
                        let _ = f_c.set_result(py_tuple_val(vec![r, w]));
                    }
                }
                Err(e) => {
                    let _ = f_c.set_exception(make_io_exc(&e));
                }
            },
            Err(e) => {
                let _ = f_c.set_exception(make_io_exc(&e));
            }
        });
    });

    fut_obj
}
