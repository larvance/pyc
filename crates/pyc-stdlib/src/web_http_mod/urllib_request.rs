//! `urllib.error` and `urllib.request`.

#[allow(unused_imports)]
use super::*;

pub(crate) fn build_urllib_error_module() -> PyVal {
    let url_err = ensure_exc_subclass("URLError", "OSError");
    let http_err = ensure_exc_subclass("HTTPError", "URLError");
    let content_too_short = ensure_exc_subclass("ContentTooShortError", "URLError");
    make_module(
        "urllib.error",
        vec![
            ("URLError".to_owned(), url_err),
            ("HTTPError".to_owned(), http_err),
            ("ContentTooShortError".to_owned(), content_too_short),
        ],
    )
}

pub(super) fn raise_url_error(reason: impl Into<String>) -> PyVal {
    let _ = ensure_exc_subclass("URLError", "OSError");
    let r = reason.into();
    let exc = make_exc_instance("URLError", format!("<urlopen error {r}>"));
    ops::py_setattr(exc, "reason", py_str_val(r));
    ops::raise_val(Some(exc));
    PyVal::NONE
}

pub(super) fn raise_http_error(url: String, resp: ParsedHttpResponse) -> PyVal {
    let _ = ensure_exc_subclass("URLError", "OSError");
    let _ = ensure_exc_subclass("HTTPError", "URLError");
    let msg = format!("HTTP Error {}: {}", resp.status, resp.reason);
    let exc = make_exc_instance("HTTPError", msg);
    let hdrs = make_http_message(resp.headers);
    let hdrs_k = KeepVal::new(hdrs);
    let body_bytes = resp.body;
    let body_arc = Arc::new(Mutex::new((body_bytes, 0usize)));
    let b1 = Arc::clone(&body_arc);
    let read_fn = make_fn("read", move |args, _| {
        let amt = args
            .first()
            .and_then(|&v| if v.is_none() { None } else { as_i64(v) });
        let Ok(mut st) = b1.lock() else {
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
    let code = resp.status;
    let url_c = url.clone();
    let hdrs_info = hdrs_k.clone();
    ops::py_setattr(exc, "code", py_int_val(code));
    ops::py_setattr(exc, "status", py_int_val(code));
    ops::py_setattr(exc, "reason", py_str_val(resp.reason.clone()));
    ops::py_setattr(exc, "msg", py_str_val(resp.reason));
    ops::py_setattr(exc, "url", py_str_val(url));
    ops::py_setattr(exc, "headers", hdrs_k.val());
    ops::py_setattr(exc, "hdrs", hdrs_k.val());
    ops::py_setattr(exc, "read", read_fn);
    ops::py_setattr(
        exc,
        "getcode",
        make_fn("getcode", move |_, _| py_int_val(code)),
    );
    ops::py_setattr(
        exc,
        "geturl",
        make_fn("geturl", move |_, _| py_str_val(url_c.clone())),
    );
    ops::py_setattr(exc, "info", make_fn("info", move |_, _| hdrs_info.val()));
    ops::py_setattr(exc, "close", make_fn("close", |_, _| PyVal::NONE));
    ops::raise_val(Some(exc));
    PyVal::NONE
}

pub(super) struct RequestState {
    pub(super) full_url: String,
    pub(super) data: Option<Vec<u8>>,
    pub(super) headers: Mutex<Vec<(String, String)>>,
    pub(super) method: Option<String>,
}

pub(super) fn make_request_obj(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let url = args.first().map_or_else(
        || kw_get(kw, "url").map_or_else(String::new, fmt::py_str),
        |&v| fmt::py_str(v),
    );
    let data_val = args
        .get(1)
        .copied()
        .or_else(|| kw_get(kw, "data"))
        .unwrap_or(PyVal::NONE);
    let hdrs_val = args
        .get(2)
        .copied()
        .or_else(|| kw_get(kw, "headers"))
        .unwrap_or(PyVal::NONE);
    let method = kw_get(kw, "method")
        .or_else(|| args.get(5).copied())
        .filter(|v| !v.is_none())
        .map(fmt::py_str);

    let data = pyval_to_body_bytes(data_val);
    let headers = pyval_to_header_pairs(hdrs_val);
    let st = Arc::new(RequestState {
        full_url: url.clone(),
        data: data.clone(),
        headers: Mutex::new(headers),
        method: method.clone(),
    });

    let s1 = Arc::clone(&st);
    let add_header = make_fn("add_header", move |args, _| {
        if args.len() >= 2
            && let Ok(mut g) = s1.headers.lock()
        {
            g.push((fmt::py_str(args[0]), fmt::py_str(args[1])));
        }
        PyVal::NONE
    });
    let s2 = Arc::clone(&st);
    let get_header = make_fn("get_header", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        s2.headers
            .lock()
            .ok()
            .and_then(|g| {
                g.iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                    .map(|(_, v)| py_str_val(v.clone()))
            })
            .unwrap_or(default)
    });
    let s3 = Arc::clone(&st);
    let get_method = make_fn("get_method", move |_, _| {
        let m = s3.method.clone().unwrap_or_else(|| {
            if s3.data.is_some() {
                "POST".to_owned()
            } else {
                "GET".to_owned()
            }
        });
        py_str_val(m)
    });
    let s4 = Arc::clone(&st);
    let header_items = make_fn("header_items", move |_, _| {
        let list = s4
            .headers
            .lock()
            .ok()
            .map(|g| {
                g.iter()
                    .map(|(k, v)| py_tuple_val(vec![py_str_val(k.clone()), py_str_val(v.clone())]))
                    .collect()
            })
            .unwrap_or_default();
        py_list_val(list)
    });
    let parsed = split_url_parts(&url, "", true, true);
    let eff_method = method.unwrap_or_else(|| {
        if data.is_some() {
            "POST".to_owned()
        } else {
            "GET".to_owned()
        }
    });

    make_native_obj_with(
        "Request",
        vec![
            ("full_url".to_owned(), py_str_val(url)),
            ("type".to_owned(), py_str_val(parsed.scheme)),
            ("host".to_owned(), py_str_val(parsed.netloc)),
            ("data".to_owned(), data.map_or(PyVal::NONE, py_bytes_val)),
            ("method".to_owned(), py_str_val(eff_method)),
            ("add_header".to_owned(), add_header),
            ("get_header".to_owned(), get_header),
            ("get_method".to_owned(), get_method),
            ("header_items".to_owned(), header_items),
        ],
        st,
    )
}

pub(super) fn perform_urlopen(
    url_or_req: PyVal,
    data_override: PyVal,
    timeout: Option<Duration>,
    ssl_ctx: Option<PyVal>,
) -> PyVal {
    let (mut cur_url, mut method, mut body, mut headers) =
        if let Some(req) = extract_payload::<Arc<RequestState>>(url_or_req) {
            let hdrs = req
                .headers
                .lock()
                .ok()
                .map(|g| g.clone())
                .unwrap_or_default();
            let b = if !data_override.is_none() {
                pyval_to_body_bytes(data_override)
            } else {
                req.data.clone()
            };
            let m = req.method.clone().unwrap_or_else(|| {
                if b.is_some() {
                    "POST".to_owned()
                } else {
                    "GET".to_owned()
                }
            });
            (req.full_url.clone(), m, b, hdrs)
        } else {
            let u = fmt::py_str(url_or_req);
            let b = pyval_to_body_bytes(data_override);
            let m = if b.is_some() {
                "POST".to_owned()
            } else {
                "GET".to_owned()
            };
            (u, m, b, Vec::new())
        };

    if !headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("user-agent"))
    {
        headers.push(("User-Agent".to_owned(), "Python-urllib/3.14".to_owned()));
    }

    for _hop in 0..10 {
        let parsed = split_url_parts(&cur_url, "", true, false);
        match parsed.scheme.as_str() {
            "file" => {
                let decoded_path =
                    String::from_utf8_lossy(&percent_unquote_to_bytes(&parsed.path, false))
                        .into_owned();
                match std::fs::read(&decoded_path) {
                    Ok(bytes) => {
                        let resp = ParsedHttpResponse {
                            version: 11,
                            status: 200,
                            reason: "OK".to_owned(),
                            headers: vec![("Content-Length".to_owned(), bytes.len().to_string())],
                            body: bytes,
                            will_close: true,
                        };
                        return make_http_response_obj(resp, Some(cur_url));
                    }
                    Err(e) => return raise_url_error(e.to_string()),
                }
            }
            "http" | "https" => {
                let is_https = parsed.scheme == "https";
                let def_port = if is_https { 443u16 } else { 80u16 };
                let (_, _, host_opt, port_opt) = netloc_components(&parsed.netloc);
                let Some(host) = host_opt else {
                    return raise_url_error(format!("invalid URL: {cur_url}"));
                };
                let port = port_opt.map_or(def_port, |p| p as u16);
                let mut req_target = if parsed.path.is_empty() {
                    "/".to_owned()
                } else {
                    parsed.path.clone()
                };
                if !parsed.query.is_empty() {
                    req_target.push('?');
                    req_target.push_str(&parsed.query);
                }
                let mut st = HttpConnState {
                    host,
                    port,
                    is_https,
                    timeout,
                    ssl_ctx: ssl_ctx.map(KeepVal::new),
                    conn: None,
                    pending_method: None,
                    pending_url: None,
                    pending_headers: Vec::new(),
                    last_method: method.clone(),
                };
                if let Err((_, em)) =
                    st.send_full_request(&method, &req_target, body.as_deref(), &headers)
                {
                    return raise_url_error(em);
                }
                let Some(ref mut conn) = st.conn else {
                    return raise_url_error("connection closed unexpectedly");
                };
                let resp = match read_http_response(conn, &method) {
                    Ok(r) => r,
                    Err((_, em)) => return raise_url_error(em),
                };
                if matches!(resp.status, 301 | 302 | 303 | 307 | 308)
                    && let Some((_, loc)) = resp
                        .headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("location"))
                {
                    cur_url = rfc3986_urljoin(&cur_url, loc);
                    if matches!(resp.status, 301..=303) && method != "HEAD" {
                        method = "GET".to_owned();
                        body = None;
                        headers.retain(|(k, _)| {
                            !k.eq_ignore_ascii_case("content-length")
                                && !k.eq_ignore_ascii_case("content-type")
                        });
                    }
                    continue;
                }
                if resp.status >= 400 {
                    return raise_http_error(cur_url, resp);
                }
                return make_http_response_obj(resp, Some(cur_url));
            }
            other => {
                return raise_url_error(format!("unknown url type: '{other}'"));
            }
        }
    }
    raise_url_error("too many HTTP redirects")
}

pub(crate) fn build_urllib_request_module() -> PyVal {
    let urlopen_fn = make_fn("urlopen", |args, kw| {
        let Some(&target) = args.first() else {
            return raise_exc("TypeError", "urlopen() missing required argument 'url'");
        };
        let data = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "data"))
            .unwrap_or(PyVal::NONE);
        let timeout = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "timeout"))
            .and_then(|v| if v.is_none() { None } else { as_f64(v) })
            .filter(|&t| t > 0.0)
            .map(Duration::from_secs_f64);
        let ctx = kw_get(kw, "context").filter(|v| !v.is_none());
        perform_urlopen(target, data, timeout, ctx)
    });

    let urlretrieve_fn = make_fn("urlretrieve", |args, kw| {
        let Some(&target) = args.first() else {
            return raise_exc("TypeError", "urlretrieve() requires a url");
        };
        let filename = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "filename"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| {
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos());
                std::env::temp_dir()
                    .join(format!("pyc_urlretrieve_{ts}"))
                    .to_string_lossy()
                    .into_owned()
            });
        let resp = perform_urlopen(target, PyVal::NONE, None, None);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let read_m = ops::py_getattr(resp, "read");
        let data_v = ops::call_value(read_m, &[], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let bytes = as_bytes_exact(data_v).unwrap_or_default();
        if let Err(e) = std::fs::write(Path::new(&filename), &bytes) {
            return raise_exc("OSError", e.to_string());
        }
        let hdrs = ops::py_getattr(resp, "headers");
        py_tuple_val(vec![py_str_val(filename), hdrs])
    });

    let build_opener_fn = make_fn("build_opener", |_args, _| {
        make_native_obj(
            "OpenerDirector",
            vec![(
                "open".to_owned(),
                make_fn("open", |args, kw| {
                    let Some(&target) = args.first() else {
                        return raise_exc("TypeError", "open() missing url");
                    };
                    let data = args
                        .get(1)
                        .copied()
                        .or_else(|| kw_get(kw, "data"))
                        .unwrap_or(PyVal::NONE);
                    let timeout = args
                        .get(2)
                        .copied()
                        .or_else(|| kw_get(kw, "timeout"))
                        .and_then(|v| if v.is_none() { None } else { as_f64(v) })
                        .filter(|&t| t > 0.0)
                        .map(Duration::from_secs_f64);
                    perform_urlopen(target, data, timeout, None)
                }),
            )],
        )
    });

    make_module(
        "urllib.request",
        vec![
            ("Request".to_owned(), make_fn("Request", make_request_obj)),
            ("urlopen".to_owned(), urlopen_fn),
            ("urlretrieve".to_owned(), urlretrieve_fn),
            ("build_opener".to_owned(), build_opener_fn),
            (
                "install_opener".to_owned(),
                make_fn("install_opener", |_, _| PyVal::NONE),
            ),
            (
                "HTTPHandler".to_owned(),
                make_fn("HTTPHandler", |_, _| {
                    make_native_obj("HTTPHandler", Vec::new())
                }),
            ),
            (
                "HTTPSHandler".to_owned(),
                make_fn("HTTPSHandler", |_, _| {
                    make_native_obj("HTTPSHandler", Vec::new())
                }),
            ),
            (
                "HTTPRedirectHandler".to_owned(),
                make_fn("HTTPRedirectHandler", |_, _| {
                    make_native_obj("HTTPRedirectHandler", Vec::new())
                }),
            ),
        ],
    )
}
