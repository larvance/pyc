//! `http.server` (`HTTPServer`, `ThreadingHTTPServer`, request handlers).

#[allow(unused_imports)]
use super::*;

pub(super) struct HandlerWireState {
    pub(super) stream: TcpStream,
    pub(super) pending_status: Option<(i64, String)>,
    pub(super) pending_headers: Vec<(String, String)>,
    pub(super) headers_sent: bool,
    pub(super) response_has_length_or_chunked: bool,
    pub(super) response_connection_close: bool,
}

pub(super) fn make_rfile_obj(body_bytes: Vec<u8>) -> PyVal {
    let state = Arc::new(Mutex::new((body_bytes, 0usize)));
    let s1 = Arc::clone(&state);
    let read_fn = make_fn("read", move |args, _| {
        let amt = args
            .first()
            .and_then(|&v| if v.is_none() { None } else { as_i64(v) });
        let Ok(mut st) = s1.lock() else {
            return py_bytes_val(Vec::new());
        };
        let end = match amt {
            Some(n) if n >= 0 => (st.1 + n as usize).min(st.0.len()),
            _ => st.0.len(),
        };
        let out = st.0[st.1..end].to_vec();
        st.1 = end;
        py_bytes_val(out)
    });
    let s2 = Arc::clone(&state);
    let readline_fn = make_fn("readline", move |_, _| {
        let Ok(mut st) = s2.lock() else {
            return py_bytes_val(Vec::new());
        };
        if st.1 >= st.0.len() {
            return py_bytes_val(Vec::new());
        }
        let rem = &st.0[st.1..];
        let take = rem
            .iter()
            .position(|&b| b == b'\n')
            .map_or(rem.len(), |i| i + 1);
        let out = st.0[st.1..st.1 + take].to_vec();
        st.1 += take;
        py_bytes_val(out)
    });
    make_native_obj(
        "_SocketRFile",
        vec![
            ("read".to_owned(), read_fn),
            ("readline".to_owned(), readline_fn),
            ("close".to_owned(), make_fn("close", |_, _| PyVal::NONE)),
        ],
    )
}

pub(super) fn make_wfile_obj(wire: Arc<Mutex<HandlerWireState>>) -> PyVal {
    let w1 = Arc::clone(&wire);
    let write_fn = make_fn("write", move |args, _| {
        let Some(&dv) = args.first() else {
            return py_int_val(0);
        };
        let data = as_bytes_exact(dv)
            .or_else(|| as_str_exact(dv).map(String::into_bytes))
            .unwrap_or_else(|| fmt::py_str(dv).into_bytes());
        let len = data.len() as i64;
        if let Ok(mut st) = w1.lock() {
            let _blk = BlockingScope::enter();
            if let Err(e) = st.stream.write_all(&data) {
                return raise_exc("BrokenPipeError", e.to_string());
            }
            let _ = st.stream.flush();
        }
        py_int_val(len)
    });
    let w2 = Arc::clone(&wire);
    let flush_fn = make_fn("flush", move |_, _| {
        if let Ok(mut st) = w2.lock() {
            let _blk = BlockingScope::enter();
            let _ = st.stream.flush();
        }
        PyVal::NONE
    });
    make_native_obj(
        "_SocketWFile",
        vec![
            ("write".to_owned(), write_fn),
            ("flush".to_owned(), flush_fn),
            ("close".to_owned(), make_fn("close", |_, _| PyVal::NONE)),
        ],
    )
}

pub(super) struct WirePayload(pub(super) Arc<Mutex<HandlerWireState>>);

pub(super) fn build_base_http_request_handler_class() -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

    let init_fn = make_method_desc("__init__", Arc::new(|_self_v, _args, _kw| PyVal::NONE));

    let send_response = make_method_desc(
        "send_response",
        Arc::new(|self_v, args, _| {
            let code = args.first().and_then(|&v| as_i64(v)).unwrap_or(200);
            let msg = args
                .get(1)
                .filter(|v| !v.is_none())
                .map_or_else(|| status_phrase(code).to_owned(), |&v| fmt::py_str(v));
            let wire_obj = ops::py_getattr(self_v, "_wire");
            if ops::has_exc() {
                ops::clear_exc();
                return PyVal::NONE;
            }
            if let Some(wp) = extract_payload::<WirePayload>(wire_obj)
                && let Ok(mut st) = wp.0.lock()
            {
                st.pending_status = Some((code, msg));
                st.pending_headers
                    .push(("Server".to_owned(), "pyc-http/1.0".to_owned()));
            }
            PyVal::NONE
        }),
    );

    let send_response_only = make_method_desc(
        "send_response_only",
        Arc::new(|self_v, args, _| {
            let code = args.first().and_then(|&v| as_i64(v)).unwrap_or(200);
            let msg = args
                .get(1)
                .filter(|v| !v.is_none())
                .map_or_else(|| status_phrase(code).to_owned(), |&v| fmt::py_str(v));
            let wire_obj = ops::py_getattr(self_v, "_wire");
            if ops::has_exc() {
                ops::clear_exc();
                return PyVal::NONE;
            }
            if let Some(wp) = extract_payload::<WirePayload>(wire_obj)
                && let Ok(mut st) = wp.0.lock()
            {
                st.pending_status = Some((code, msg));
            }
            PyVal::NONE
        }),
    );

    let send_header = make_method_desc(
        "send_header",
        Arc::new(|self_v, args, _| {
            if args.len() >= 2 {
                let k = fmt::py_str(args[0]);
                let v = fmt::py_str(args[1]);
                let wire_obj = ops::py_getattr(self_v, "_wire");
                if ops::has_exc() {
                    ops::clear_exc();
                    return PyVal::NONE;
                }
                if let Some(wp) = extract_payload::<WirePayload>(wire_obj)
                    && let Ok(mut st) = wp.0.lock()
                {
                    if k.eq_ignore_ascii_case("content-length")
                        || (k.eq_ignore_ascii_case("transfer-encoding")
                            && v.to_ascii_lowercase().contains("chunked"))
                    {
                        st.response_has_length_or_chunked = true;
                    }
                    if k.eq_ignore_ascii_case("connection")
                        && v.to_ascii_lowercase().contains("close")
                    {
                        st.response_connection_close = true;
                    }
                    st.pending_headers.push((k, v));
                }
            }
            PyVal::NONE
        }),
    );

    let end_headers = make_method_desc(
        "end_headers",
        Arc::new(|self_v, _args, _| {
            let proto = ops::py_getattr(self_v, "protocol_version");
            let proto_s = if ops::has_exc() {
                ops::clear_exc();
                "HTTP/1.0".to_owned()
            } else {
                fmt::py_str(proto)
            };
            let wire_obj = ops::py_getattr(self_v, "_wire");
            if ops::has_exc() {
                ops::clear_exc();
                return PyVal::NONE;
            }
            if let Some(wp) = extract_payload::<WirePayload>(wire_obj)
                && let Ok(mut st) = wp.0.lock()
                && !st.headers_sent
            {
                let (code, msg) = st
                    .pending_status
                    .take()
                    .unwrap_or_else(|| (200, "OK".to_owned()));
                let mut buf = format!("{proto_s} {code} {msg}\r\n");
                for (k, v) in st.pending_headers.drain(..) {
                    buf.push_str(&format!("{k}: {v}\r\n"));
                }
                buf.push_str("\r\n");
                st.headers_sent = true;
                let _blk = BlockingScope::enter();
                let _ = st.stream.write_all(buf.as_bytes());
                let _ = st.stream.flush();
            }
            PyVal::NONE
        }),
    );

    let send_error = make_method_desc(
        "send_error",
        Arc::new(|self_v, args, _| {
            let code = args.first().and_then(|&v| as_i64(v)).unwrap_or(500);
            let msg = args
                .get(1)
                .filter(|v| !v.is_none())
                .map_or_else(|| status_phrase(code).to_owned(), |&v| fmt::py_str(v));
            let body = format!("{code} {msg}\n").into_bytes();
            let sr = ops::py_getattr(self_v, "send_response");
            if !ops::has_exc() {
                let _ = ops::call_value(sr, &[py_int_val(code), py_str_val(msg)], &[]);
            } else {
                ops::clear_exc();
            }
            let sh = ops::py_getattr(self_v, "send_header");
            if !ops::has_exc() {
                let _ = ops::call_value(
                    sh,
                    &[py_str_val("Content-Type"), py_str_val("text/plain")],
                    &[],
                );
                let _ = ops::call_value(
                    sh,
                    &[
                        py_str_val("Content-Length"),
                        py_str_val(body.len().to_string()),
                    ],
                    &[],
                );
            } else {
                ops::clear_exc();
            }
            let eh = ops::py_getattr(self_v, "end_headers");
            if !ops::has_exc() {
                let _ = ops::call_value(eh, &[], &[]);
            } else {
                ops::clear_exc();
            }
            let wf = ops::py_getattr(self_v, "wfile");
            if !ops::has_exc() {
                let wm = ops::py_getattr(wf, "write");
                if !ops::has_exc() {
                    let _ = ops::call_value(wm, &[py_bytes_val(body)], &[]);
                }
            }
            if ops::has_exc() {
                ops::clear_exc();
            }
            PyVal::NONE
        }),
    );

    let log_message = make_method_desc("log_message", Arc::new(|_self_v, _args, _kw| PyVal::NONE));

    let cls_dict = py_dict_val(
        vec![
            ("__init__".to_owned(), init_fn),
            ("protocol_version".to_owned(), py_str_val("HTTP/1.0")),
            ("server_version".to_owned(), py_str_val("BaseHTTP/0.6")),
            ("send_response".to_owned(), send_response),
            ("send_response_only".to_owned(), send_response_only),
            ("send_header".to_owned(), send_header),
            ("end_headers".to_owned(), end_headers),
            ("send_error".to_owned(), send_error),
            ("log_message".to_owned(), log_message),
        ]
        .into_iter()
        .map(|(k, v)| (py_str_val(k), v))
        .collect(),
    );

    pyc_rt::object_model::build_class("BaseHTTPRequestHandler", &[obj_cls], cls_dict, &[])
}

pub(super) fn build_simple_http_request_handler_class(base_cls: PyVal) -> PyVal {
    let do_get = make_method_desc(
        "do_GET",
        Arc::new(|self_v, _, _| {
            let raw_path = ops::py_getattr(self_v, "path");
            let path_str = if ops::has_exc() {
                ops::clear_exc();
                "/".to_owned()
            } else {
                fmt::py_str(raw_path)
            };
            let clean = path_str
                .split('?')
                .next()
                .unwrap_or("/")
                .trim_start_matches('/');
            let base_dir = ops::py_getattr(self_v, "directory");
            let root = if ops::has_exc() {
                ops::clear_exc();
                std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
            } else {
                std::path::PathBuf::from(fmt::py_str(base_dir))
            };
            let target = root.join(clean);
            let data = if target.is_file() {
                std::fs::read(&target).ok()
            } else if target.is_dir() {
                let idx = target.join("index.html");
                if idx.is_file() {
                    std::fs::read(&idx).ok()
                } else {
                    Some(b"<html><body>Directory listing</body></html>".to_vec())
                }
            } else {
                None
            };
            if let Some(bytes) = data {
                let sr = ops::py_getattr(self_v, "send_response");
                let _ = ops::call_value(sr, &[py_int_val(200)], &[]);
                let sh = ops::py_getattr(self_v, "send_header");
                let _ = ops::call_value(
                    sh,
                    &[
                        py_str_val("Content-Length"),
                        py_str_val(bytes.len().to_string()),
                    ],
                    &[],
                );
                let eh = ops::py_getattr(self_v, "end_headers");
                let _ = ops::call_value(eh, &[], &[]);
                let wf = ops::py_getattr(self_v, "wfile");
                let wm = ops::py_getattr(wf, "write");
                let _ = ops::call_value(wm, &[py_bytes_val(bytes)], &[]);
            } else {
                let se = ops::py_getattr(self_v, "send_error");
                let _ = ops::call_value(se, &[py_int_val(404), py_str_val("File not found")], &[]);
            }
            if ops::has_exc() {
                ops::clear_exc();
            }
            PyVal::NONE
        }),
    );

    let cls_dict = py_dict_val(vec![(py_str_val("do_GET"), do_get)]);
    pyc_rt::object_model::build_class("SimpleHTTPRequestHandler", &[base_cls], cls_dict, &[])
}

pub(super) fn serve_client_connection(
    stream: TcpStream,
    peer: SocketAddr,
    handler_cls: PyVal,
    server_obj: PyVal,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let Ok(read_clone) = stream.try_clone() else {
        return;
    };
    let mut bconn = BufferedConn::new(HttpTransport::Plain(read_clone));

    loop {
        let req_line_bytes = match bconn.read_line_crlf() {
            Ok(Some(l)) if !l.is_empty() => l,
            _ => break,
        };
        let req_line = String::from_utf8_lossy(&req_line_bytes)
            .trim_end_matches(&['\r', '\n'][..])
            .to_owned();
        if req_line.is_empty() {
            continue;
        }
        let mut parts = req_line.split_whitespace();
        let command = parts.next().unwrap_or("GET").to_owned();
        let path = parts.next().unwrap_or("/").to_owned();
        let req_version = parts.next().unwrap_or("HTTP/1.0").to_owned();

        let mut headers = Vec::new();
        while let Ok(Some(hline)) = bconn.read_line_crlf() {
            if hline == b"\r\n" || hline == b"\n" {
                break;
            }
            let ls = String::from_utf8_lossy(&hline)
                .trim_end_matches(&['\r', '\n'][..])
                .to_owned();
            if let Some((k, v)) = ls.split_once(':') {
                headers.push((k.trim().to_owned(), v.trim().to_owned()));
            }
        }

        let content_len = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, v)| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let is_chunked = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding"))
            .is_some_and(|(_, v)| v.to_ascii_lowercase().contains("chunked"));
        let body = if is_chunked {
            bconn.read_chunked().unwrap_or_default()
        } else if content_len > 0 {
            bconn.read_exact_len(content_len).unwrap_or_default()
        } else {
            Vec::new()
        };

        let req_conn_hdr = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("connection"))
            .map(|(_, v)| v.to_ascii_lowercase())
            .unwrap_or_default();

        let Ok(write_clone) = stream.try_clone() else {
            break;
        };
        let wire = Arc::new(Mutex::new(HandlerWireState {
            stream: write_clone,
            pending_status: None,
            pending_headers: Vec::new(),
            headers_sent: false,
            response_has_length_or_chunked: false,
            response_connection_close: false,
        }));
        let wire_obj =
            make_native_obj_with("_HandlerWire", Vec::new(), WirePayload(Arc::clone(&wire)));

        let handler = pyc_rt::object_model::object_new(handler_cls);
        if ops::has_exc() {
            ops::clear_exc();
            break;
        }
        ops::py_setattr(handler, "command", py_str_val(command.clone()));
        ops::py_setattr(handler, "path", py_str_val(path));
        ops::py_setattr(handler, "request_version", py_str_val(req_version.clone()));
        ops::py_setattr(handler, "headers", make_http_message(headers));
        ops::py_setattr(handler, "rfile", make_rfile_obj(body));
        ops::py_setattr(handler, "wfile", make_wfile_obj(Arc::clone(&wire)));
        ops::py_setattr(
            handler,
            "client_address",
            py_tuple_val(vec![
                py_str_val(peer.ip().to_string()),
                py_int_val(i64::from(peer.port())),
            ]),
        );
        ops::py_setattr(handler, "server", server_obj);
        ops::py_setattr(handler, "_wire", wire_obj);

        let method_name = format!("do_{command}");
        let m = ops::py_getattr(handler, &method_name);
        if ops::has_exc() {
            ops::clear_exc();
            let se = ops::py_getattr(handler, "send_error");
            if !ops::has_exc() {
                let _ = ops::call_value(
                    se,
                    &[
                        py_int_val(501),
                        py_str_val(format!("Unsupported method ({command})")),
                    ],
                    &[],
                );
            }
            if ops::has_exc() {
                ops::clear_exc();
            }
        } else {
            let _ = ops::call_value(m, &[], &[]);
            if ops::has_exc() {
                ops::clear_exc();
            }
        }

        // Keep-alive check: if handler speaks HTTP/1.1, request is not `Connection: close`, and
        // response declared Content-Length or chunked framing without `Connection: close`, loop!
        let handler_proto = ops::py_getattr(handler, "protocol_version");
        let handler_is_11 = if ops::has_exc() {
            ops::clear_exc();
            false
        } else {
            fmt::py_str(handler_proto).starts_with("HTTP/1.1")
        };
        let keep_alive = wire.lock().ok().is_some_and(|st| {
            handler_is_11
                && req_version == "HTTP/1.1"
                && !req_conn_hdr.contains("close")
                && !st.response_connection_close
                && st.response_has_length_or_chunked
        });
        if !keep_alive {
            break;
        }
    }
}

pub(super) struct HttpServerState {
    pub(super) listener: Mutex<Option<TcpListener>>,
    pub(super) handler_cls: KeepVal,
    pub(super) threaded: bool,
    pub(super) shutdown_flag: AtomicBool,
    pub(super) serving_state: (Mutex<bool>, Condvar),
}

pub(super) fn make_http_server(args: &[PyVal], _kw: &[(String, PyVal)], threaded: bool) -> PyVal {
    let Some(&addr_val) = args.first() else {
        return raise_exc(
            "TypeError",
            "HTTPServer requires (server_address, RequestHandlerClass)",
        );
    };
    let Some(&handler_cls) = args.get(1) else {
        return raise_exc("TypeError", "HTTPServer requires RequestHandlerClass");
    };
    let addr_parts = collect_seq(addr_val);
    if addr_parts.len() != 2 {
        return raise_exc("TypeError", "server_address must be a (host, port) tuple");
    }
    let host = fmt::py_str(addr_parts[0]);
    let bind_host = if host.is_empty() {
        "0.0.0.0".to_owned()
    } else {
        host
    };
    let port = as_i64(addr_parts[1]).unwrap_or(0) as u16;

    let listener = match TcpListener::bind((bind_host.as_str(), port)) {
        Ok(l) => l,
        Err(e) => return raise_exc("OSError", e.to_string()),
    };
    let local_addr = match listener.local_addr() {
        Ok(a) => a,
        Err(e) => return raise_exc("OSError", e.to_string()),
    };
    let _ = listener.set_nonblocking(true);

    let state = Arc::new(HttpServerState {
        listener: Mutex::new(Some(listener)),
        handler_cls: KeepVal::new(handler_cls),
        threaded,
        shutdown_flag: AtomicBool::new(false),
        serving_state: (Mutex::new(false), Condvar::new()),
    });

    let self_holder: Arc<Mutex<Option<KeepVal>>> = Arc::new(Mutex::new(None));

    let s_hreq = Arc::clone(&state);
    let sh_hreq = Arc::clone(&self_holder);
    let handle_request_fn = make_fn("handle_request", move |_, _| {
        let server_v = sh_hreq
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(KeepVal::val))
            .unwrap_or(PyVal::NONE);
        let accepted = {
            let _blk = BlockingScope::enter();
            loop {
                let try_acc = s_hreq
                    .listener
                    .lock()
                    .ok()
                    .and_then(|g| g.as_ref().map(TcpListener::accept));
                match try_acc {
                    Some(Ok((stream, peer))) => {
                        let _ = stream.set_nonblocking(false);
                        break Some((stream, peer));
                    }
                    Some(Err(ref e)) if e.kind() == io::ErrorKind::WouldBlock => {
                        if s_hreq.shutdown_flag.load(Ordering::Acquire) {
                            break None;
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    _ => break None,
                }
            }
        };
        if let Some((stream, peer)) = accepted {
            serve_client_connection(stream, peer, s_hreq.handler_cls.val(), server_v);
        }
        PyVal::NONE
    });

    let s_serve = Arc::clone(&state);
    let sh_serve = Arc::clone(&self_holder);
    let serve_forever_fn = make_fn("serve_forever", move |_, _| {
        s_serve.shutdown_flag.store(false, Ordering::Release);
        if let Ok(mut g) = s_serve.serving_state.0.lock() {
            *g = true;
        }
        let server_v = sh_serve
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(KeepVal::val))
            .unwrap_or(PyVal::NONE);
        let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::new();
        loop {
            if s_serve.shutdown_flag.load(Ordering::Acquire) {
                break;
            }
            let accepted = {
                let _blk = BlockingScope::enter();
                let try_acc = s_serve
                    .listener
                    .lock()
                    .ok()
                    .and_then(|g| g.as_ref().map(TcpListener::accept));
                match try_acc {
                    Some(Ok((stream, peer))) => {
                        let _ = stream.set_nonblocking(false);
                        Some((stream, peer))
                    }
                    Some(Err(ref e)) if e.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                        None
                    }
                    _ => break,
                }
            };
            if let Some((stream, peer)) = accepted {
                if s_serve.threaded {
                    let hcls_k = s_serve.handler_cls.clone();
                    let srv_k = KeepVal::new(server_v);
                    if let Ok(jh) = std::thread::Builder::new()
                        .name("pyc-http-worker".to_owned())
                        .spawn(move || {
                            let _tg = PythonThreadGuard::enter();
                            frame_enter();
                            serve_client_connection(stream, peer, hcls_k.val(), srv_k.val());
                            frame_exit(PyVal::NONE);
                        })
                    {
                        workers.push(jh);
                    }
                } else {
                    serve_client_connection(stream, peer, s_serve.handler_cls.val(), server_v);
                }
            }
            // Reap completed worker threads to keep handle count bounded.
            workers.retain(|h| !h.is_finished());
        }
        {
            let _blk = BlockingScope::enter();
            for jh in workers {
                let _ = jh.join();
            }
        }
        if let Ok(mut g) = s_serve.serving_state.0.lock() {
            *g = false;
            s_serve.serving_state.1.notify_all();
        }
        PyVal::NONE
    });

    let s_shut = Arc::clone(&state);
    let shutdown_fn = make_fn("shutdown", move |_, _| {
        s_shut.shutdown_flag.store(true, Ordering::Release);
        let _blk = BlockingScope::enter();
        if let Ok(mut g) = s_shut.serving_state.0.lock() {
            while *g {
                match s_shut
                    .serving_state
                    .1
                    .wait_timeout(g, Duration::from_secs(5))
                {
                    Ok((guard, res)) => {
                        g = guard;
                        if res.timed_out() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        PyVal::NONE
    });

    let s_close = Arc::clone(&state);
    let server_close_fn = make_fn("server_close", move |_, _| {
        s_close.shutdown_flag.store(true, Ordering::Release);
        if let Ok(mut g) = s_close.listener.lock() {
            *g = None;
        }
        PyVal::NONE
    });

    let sh_enter = Arc::clone(&self_holder);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sh_enter
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(KeepVal::val))
            .unwrap_or(PyVal::NONE)
    });
    let s_exit = Arc::clone(&state);
    let exit_fn = make_fn("__exit__", move |_, _| {
        s_exit.shutdown_flag.store(true, Ordering::Release);
        if let Ok(mut g) = s_exit.listener.lock() {
            *g = None;
        }
        PyVal::FALSE
    });

    let srv_addr = py_tuple_val(vec![
        py_str_val(local_addr.ip().to_string()),
        py_int_val(i64::from(local_addr.port())),
    ]);

    let obj = make_native_obj(
        if threaded {
            "ThreadingHTTPServer"
        } else {
            "HTTPServer"
        },
        vec![
            ("server_address".to_owned(), srv_addr),
            (
                "server_name".to_owned(),
                py_str_val(local_addr.ip().to_string()),
            ),
            (
                "server_port".to_owned(),
                py_int_val(i64::from(local_addr.port())),
            ),
            ("handle_request".to_owned(), handle_request_fn),
            ("serve_forever".to_owned(), serve_forever_fn),
            ("shutdown".to_owned(), shutdown_fn),
            ("server_close".to_owned(), server_close_fn),
            ("__enter__".to_owned(), enter_fn),
            ("__exit__".to_owned(), exit_fn),
        ],
    );
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(KeepVal::new(obj));
    }
    obj
}

pub(crate) fn build_http_server_module() -> PyVal {
    let base_handler = build_base_http_request_handler_class();
    let simple_handler = build_simple_http_request_handler_class(base_handler);
    make_module(
        "http.server",
        vec![
            ("BaseHTTPRequestHandler".to_owned(), base_handler),
            ("SimpleHTTPRequestHandler".to_owned(), simple_handler),
            (
                "HTTPServer".to_owned(),
                make_fn("HTTPServer", |args, kw| make_http_server(args, kw, false)),
            ),
            (
                "ThreadingHTTPServer".to_owned(),
                make_fn("ThreadingHTTPServer", |args, kw| {
                    make_http_server(args, kw, true)
                }),
            ),
        ],
    )
}

// =========================================================================
// `urllib`, `urllib.parse`, `urllib.error`, `urllib.request`
// =========================================================================
