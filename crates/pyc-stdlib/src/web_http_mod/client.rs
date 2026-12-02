//! HTTP/1.1 transport, wire codec, and `http.client`.

#[allow(unused_imports)]
use super::*;

pub(super) enum HttpTransport {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl HttpTransport {
    pub(super) fn read_bytes(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let _blk = BlockingScope::enter();
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }

    pub(super) fn write_all_bytes(&mut self, data: &[u8]) -> io::Result<()> {
        let _blk = BlockingScope::enter();
        match self {
            Self::Plain(s) => {
                s.write_all(data)?;
                s.flush()
            }
            Self::Tls(s) => {
                s.write_all(data)?;
                s.flush()
            }
        }
    }
}

pub(super) struct BufferedConn {
    pub(super) transport: HttpTransport,
    pub(super) buf: Vec<u8>,
    pub(super) pos: usize,
}

impl BufferedConn {
    pub(super) fn new(transport: HttpTransport) -> Self {
        Self {
            transport,
            buf: Vec::new(),
            pos: 0,
        }
    }

    pub(super) fn fill(&mut self) -> io::Result<usize> {
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        let mut tmp = [0u8; 8192];
        let n = self.transport.read_bytes(&mut tmp)?;
        if n > 0 {
            self.buf.extend_from_slice(&tmp[..n]);
        }
        Ok(n)
    }

    pub(super) fn read_line_crlf(&mut self) -> io::Result<Option<Vec<u8>>> {
        loop {
            if let Some(rel) = self.buf[self.pos..].iter().position(|&b| b == b'\n') {
                let end = self.pos + rel + 1;
                let line = self.buf[self.pos..end].to_vec();
                self.pos = end;
                return Ok(Some(line));
            }
            let n = self.fill()?;
            if n == 0 {
                if self.pos < self.buf.len() {
                    let line = self.buf[self.pos..].to_vec();
                    self.pos = self.buf.len();
                    return Ok(Some(line));
                }
                return Ok(None);
            }
        }
    }

    pub(super) fn read_exact_len(&mut self, count: usize) -> io::Result<Vec<u8>> {
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let avail = self.buf.len() - self.pos;
            if avail > 0 {
                let take = avail.min(count - out.len());
                out.extend_from_slice(&self.buf[self.pos..self.pos + take]);
                self.pos += take;
            } else {
                let n = self.fill()?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("incomplete read ({} of {count} bytes)", out.len()),
                    ));
                }
            }
        }
        Ok(out)
    }

    pub(super) fn read_to_eof(&mut self) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        if self.pos < self.buf.len() {
            out.extend_from_slice(&self.buf[self.pos..]);
            self.pos = self.buf.len();
        }
        loop {
            let mut tmp = [0u8; 8192];
            match self.transport.read_bytes(&mut tmp) {
                Ok(0) => break,
                Ok(n) => out.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    pub(super) fn read_chunked(&mut self) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        loop {
            let Some(line) = self.read_line_crlf()? else {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in chunk size",
                ));
            };
            let line_str = String::from_utf8_lossy(&line);
            let hex_part = line_str.split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid chunk size: '{hex_part}'"),
                )
            })?;
            if chunk_len == 0 {
                // Consume trailer headers up to blank line.
                while let Some(tline) = self.read_line_crlf()? {
                    if tline == b"\r\n" || tline == b"\n" {
                        break;
                    }
                }
                break;
            }
            let chunk = self.read_exact_len(chunk_len)?;
            out.extend_from_slice(&chunk);
            // Consume trailing CRLF after chunk payload.
            let _ = self.read_line_crlf()?;
        }
        Ok(out)
    }
}

pub(super) fn parse_host_port(host: &str, default_port: u16) -> (String, u16) {
    if host.starts_with('[')
        && let Some(end) = host.find(']')
    {
        let h = host[1..end].to_owned();
        let rest = &host[end + 1..];
        if let Some(p_str) = rest.strip_prefix(':')
            && let Ok(p) = p_str.parse::<u16>()
        {
            return (h, p);
        }
        return (h, default_port);
    }
    if let Some((h, p_str)) = host.rsplit_once(':')
        && !h.contains(':')
        && let Ok(p) = p_str.parse::<u16>()
    {
        return (h.to_owned(), p);
    }
    (host.to_owned(), default_port)
}

pub(super) fn connect_http_transport(
    host: &str,
    port: u16,
    is_https: bool,
    timeout: Option<Duration>,
    ssl_ctx: Option<PyVal>,
) -> Result<HttpTransport, (String, String)> {
    let addr_str = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let addrs: Vec<SocketAddr> = {
        let _blk = BlockingScope::enter();
        addr_str
            .to_socket_addrs()
            .map_err(|e| {
                (
                    "OSError".to_owned(),
                    format!("address resolution failed for {addr_str}: {e}"),
                )
            })?
            .collect()
    };
    let Some(&sock_addr) = addrs.first() else {
        return Err((
            "OSError".to_owned(),
            format!("no addresses resolved for {addr_str}"),
        ));
    };
    let stream = {
        let _blk = BlockingScope::enter();
        if let Some(t) = timeout {
            TcpStream::connect_timeout(&sock_addr, t)
        } else {
            TcpStream::connect(sock_addr)
        }
    }
    .map_err(|e| ("ConnectionRefusedError".to_owned(), e.to_string()))?;
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_write_timeout(timeout);
    if !is_https {
        return Ok(HttpTransport::Plain(stream));
    }
    let tls_conn = if let Some(ctx_val) = ssl_ctx
        && let Some(ctx_arc) = extract_ssl_context(ctx_val)
    {
        let guard = ctx_arc
            .lock()
            .map_err(|_| ("SSLError".to_owned(), "SSLContext lock poisoned".to_owned()))?;
        build_client_tls_conn(&guard, Some(host)).map_err(|e| ("SSLError".to_owned(), e))?
    } else {
        let def = default_client_ssl_state();
        build_client_tls_conn(&def, Some(host)).map_err(|e| ("SSLError".to_owned(), e))?
    };
    let mut tls_stream = StreamOwned::new(tls_conn, stream);
    {
        let _blk = BlockingScope::enter();
        let _ = tls_stream.flush();
    }
    Ok(HttpTransport::Tls(Box::new(tls_stream)))
}

pub(super) struct ParsedHttpResponse {
    pub(super) version: i64,
    pub(super) status: i64,
    pub(super) reason: String,
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
    pub(super) will_close: bool,
}

pub(super) fn read_http_response(
    conn: &mut BufferedConn,
    method: &str,
) -> Result<ParsedHttpResponse, (String, String)> {
    let Some(status_line_bytes) = conn
        .read_line_crlf()
        .map_err(|e| ("RemoteDisconnected".to_owned(), e.to_string()))?
    else {
        return Err((
            "RemoteDisconnected".to_owned(),
            "Remote end closed connection without response".to_owned(),
        ));
    };
    let status_line = String::from_utf8_lossy(&status_line_bytes)
        .trim_end_matches(&['\r', '\n'][..])
        .to_owned();
    let mut parts = status_line.splitn(3, ' ');
    let ver_str = parts.next().unwrap_or("");
    let code_str = parts.next().unwrap_or("");
    let reason = parts.next().unwrap_or("").to_owned();
    if !ver_str.starts_with("HTTP/") {
        return Err(("BadStatusLine".to_owned(), status_line));
    }
    let version = if ver_str == "HTTP/1.0" { 10 } else { 11 };
    let status = code_str
        .parse::<i64>()
        .map_err(|_| ("BadStatusLine".to_owned(), status_line.clone()))?;

    let mut headers: Vec<(String, String)> = Vec::new();
    while let Some(line_bytes) = conn
        .read_line_crlf()
        .map_err(|e| ("HTTPException".to_owned(), e.to_string()))?
    {
        if line_bytes == b"\r\n" || line_bytes == b"\n" {
            break;
        }
        let line = String::from_utf8_lossy(&line_bytes)
            .trim_end_matches(&['\r', '\n'][..])
            .to_owned();
        if (line.starts_with(' ') || line.starts_with('\t')) && !headers.is_empty() {
            if let Some(last) = headers.last_mut() {
                last.1.push(' ');
                last.1.push_str(line.trim());
            }
        } else if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }

    let find_hdr = |name: &str| -> Option<String> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
    };
    let conn_hdr = find_hdr("connection")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut will_close = if version == 10 {
        !conn_hdr.contains("keep-alive")
    } else {
        conn_hdr.contains("close")
    };

    let no_body = method.eq_ignore_ascii_case("HEAD")
        || (100..200).contains(&status)
        || status == 204
        || status == 304;

    let body = if no_body {
        Vec::new()
    } else if let Some(te) = find_hdr("transfer-encoding")
        && te.to_ascii_lowercase().contains("chunked")
    {
        conn.read_chunked()
            .map_err(|e| ("IncompleteRead".to_owned(), e.to_string()))?
    } else if let Some(cl_str) = find_hdr("content-length")
        && let Ok(cl) = cl_str.trim().parse::<usize>()
    {
        conn.read_exact_len(cl)
            .map_err(|e| ("IncompleteRead".to_owned(), e.to_string()))?
    } else {
        will_close = true;
        conn.read_to_eof()
            .map_err(|e| ("IncompleteRead".to_owned(), e.to_string()))?
    };

    Ok(ParsedHttpResponse {
        version,
        status,
        reason,
        headers,
        body,
        will_close,
    })
}

pub(super) struct HttpResponseBody {
    pub(super) data: Vec<u8>,
    pub(super) pos: usize,
    pub(super) closed: bool,
}

pub(super) fn make_http_response_obj(resp: ParsedHttpResponse, url: Option<String>) -> PyVal {
    let hdr_msg = make_http_message(resp.headers.clone());
    let hdr_keep = KeepVal::new(hdr_msg);
    let headers_pairs = resp.headers.clone();
    let body_state = Arc::new(Mutex::new(HttpResponseBody {
        data: resp.body,
        pos: 0,
        closed: false,
    }));

    let b1 = Arc::clone(&body_state);
    let read_fn = make_fn("read", move |args, _| {
        let amt = args
            .first()
            .and_then(|&v| if v.is_none() { None } else { as_i64(v) });
        let Ok(mut st) = b1.lock() else {
            return py_bytes_val(Vec::new());
        };
        if st.closed || st.pos >= st.data.len() {
            return py_bytes_val(Vec::new());
        }
        let end = match amt {
            Some(n) if n >= 0 => (st.pos + n as usize).min(st.data.len()),
            _ => st.data.len(),
        };
        let chunk = st.data[st.pos..end].to_vec();
        st.pos = end;
        py_bytes_val(chunk)
    });

    let b2 = Arc::clone(&body_state);
    let readline_fn = make_fn("readline", move |args, _| {
        let limit = args.first().and_then(|&v| as_i64(v));
        let Ok(mut st) = b2.lock() else {
            return py_bytes_val(Vec::new());
        };
        if st.closed || st.pos >= st.data.len() {
            return py_bytes_val(Vec::new());
        }
        let rem = &st.data[st.pos..];
        let mut take = rem
            .iter()
            .position(|&b| b == b'\n')
            .map_or(rem.len(), |i| i + 1);
        if let Some(lim) = limit
            && lim >= 0
        {
            take = take.min(lim as usize);
        }
        let line = st.data[st.pos..st.pos + take].to_vec();
        st.pos += take;
        py_bytes_val(line)
    });

    let b3 = Arc::clone(&body_state);
    let readlines_fn = make_fn("readlines", move |_, _| {
        let Ok(mut st) = b3.lock() else {
            return py_list_val(Vec::new());
        };
        let mut lines = Vec::new();
        while !st.closed && st.pos < st.data.len() {
            let rem = &st.data[st.pos..];
            let take = rem
                .iter()
                .position(|&b| b == b'\n')
                .map_or(rem.len(), |i| i + 1);
            lines.push(py_bytes_val(st.data[st.pos..st.pos + take].to_vec()));
            st.pos += take;
        }
        py_list_val(lines)
    });

    let b4 = Arc::clone(&body_state);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut st) = b4.lock() {
            st.closed = true;
        }
        PyVal::NONE
    });

    let hp1 = headers_pairs.clone();
    let getheader_fn = make_fn("getheader", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        let vals: Vec<&str> = hp1
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(&key))
            .map(|(_, v)| v.as_str())
            .collect();
        if vals.is_empty() {
            default
        } else {
            py_str_val(vals.join(", "))
        }
    });

    let hp2 = headers_pairs;
    let getheaders_fn = make_fn("getheaders", move |_, _| {
        let list = hp2
            .iter()
            .map(|(k, v)| py_tuple_val(vec![py_str_val(k.clone()), py_str_val(v.clone())]))
            .collect();
        py_list_val(list)
    });

    let status_code = resp.status;
    let url_str = url.unwrap_or_default();
    let url_str_c = url_str.clone();
    let hk_info = hdr_keep.clone();

    let self_holder: Arc<Mutex<Option<KeepVal>>> = Arc::new(Mutex::new(None));
    let sh_enter = Arc::clone(&self_holder);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sh_enter
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(KeepVal::val))
            .unwrap_or(PyVal::NONE)
    });
    let b5 = Arc::clone(&body_state);
    let exit_fn = make_fn("__exit__", move |_, _| {
        if let Ok(mut st) = b5.lock() {
            st.closed = true;
        }
        PyVal::FALSE
    });

    let b6 = Arc::clone(&body_state);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let Ok(mut st) = b6.lock() else {
            return ops::py_get_iter(py_list_val(Vec::new()));
        };
        let mut lines = Vec::new();
        while !st.closed && st.pos < st.data.len() {
            let rem = &st.data[st.pos..];
            let take = rem
                .iter()
                .position(|&b| b == b'\n')
                .map_or(rem.len(), |i| i + 1);
            lines.push(py_bytes_val(st.data[st.pos..st.pos + take].to_vec()));
            st.pos += take;
        }
        ops::py_get_iter(py_list_val(lines))
    });

    let obj = make_native_obj(
        "HTTPResponse",
        vec![
            ("status".to_owned(), py_int_val(resp.status)),
            ("code".to_owned(), py_int_val(resp.status)),
            ("reason".to_owned(), py_str_val(resp.reason)),
            ("version".to_owned(), py_int_val(resp.version)),
            ("headers".to_owned(), hdr_keep.val()),
            ("msg".to_owned(), hdr_keep.val()),
            ("url".to_owned(), py_str_val(url_str)),
            ("will_close".to_owned(), PyVal::from_bool(resp.will_close)),
            ("read".to_owned(), read_fn),
            ("readline".to_owned(), readline_fn),
            ("readlines".to_owned(), readlines_fn),
            ("close".to_owned(), close_fn),
            ("getheader".to_owned(), getheader_fn),
            ("getheaders".to_owned(), getheaders_fn),
            (
                "getcode".to_owned(),
                make_fn("getcode", move |_, _| py_int_val(status_code)),
            ),
            (
                "geturl".to_owned(),
                make_fn("geturl", move |_, _| py_str_val(url_str_c.clone())),
            ),
            (
                "info".to_owned(),
                make_fn("info", move |_, _| hk_info.val()),
            ),
            ("__enter__".to_owned(), enter_fn),
            ("__exit__".to_owned(), exit_fn),
            ("__iter__".to_owned(), iter_fn),
        ],
    );
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(KeepVal::new(obj));
    }
    obj
}

pub(super) struct HttpConnState {
    pub(super) host: String,
    pub(super) port: u16,
    pub(super) is_https: bool,
    pub(super) timeout: Option<Duration>,
    pub(super) ssl_ctx: Option<KeepVal>,
    pub(super) conn: Option<BufferedConn>,
    pub(super) pending_method: Option<String>,
    pub(super) pending_url: Option<String>,
    pub(super) pending_headers: Vec<(String, String)>,
    pub(super) last_method: String,
}

impl HttpConnState {
    pub(super) fn ensure_connected(&mut self) -> Result<&mut BufferedConn, (String, String)> {
        if self.conn.is_none() {
            let ctx = self.ssl_ctx.as_ref().map(KeepVal::val);
            let t =
                connect_http_transport(&self.host, self.port, self.is_https, self.timeout, ctx)?;
            self.conn = Some(BufferedConn::new(t));
        }
        self.conn.as_mut().ok_or_else(|| {
            (
                "HTTPException".to_owned(),
                "connection unavailable".to_owned(),
            )
        })
    }

    pub(super) fn host_header(&self) -> String {
        let def_port = if self.is_https { 443 } else { 80 };
        if self.port == def_port {
            self.host.clone()
        } else if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    pub(super) fn send_full_request(
        &mut self,
        method: &str,
        url: &str,
        body: Option<&[u8]>,
        headers: &[(String, String)],
    ) -> Result<(), (String, String)> {
        let req_path = if url.is_empty() { "/" } else { url };
        let mut raw = format!("{method} {req_path} HTTP/1.1\r\n");
        let has_hdr = |name: &str| headers.iter().any(|(k, _)| k.eq_ignore_ascii_case(name));
        if !has_hdr("host") {
            raw.push_str(&format!("Host: {}\r\n", self.host_header()));
        }
        if !has_hdr("accept-encoding") {
            raw.push_str("Accept-Encoding: identity\r\n");
        }
        if let Some(b) = body
            && !has_hdr("content-length")
            && !has_hdr("transfer-encoding")
        {
            raw.push_str(&format!("Content-Length: {}\r\n", b.len()));
        }
        for (k, v) in headers {
            raw.push_str(&format!("{k}: {v}\r\n"));
        }
        raw.push_str("\r\n");
        let mut wire = raw.into_bytes();
        if let Some(b) = body {
            wire.extend_from_slice(b);
        }

        // Try once on existing keep-alive socket; if broken pipe/reset, reconnect transparently once.
        let had_existing = self.conn.is_some();
        let conn = self.ensure_connected()?;
        if let Err(e) = conn.transport.write_all_bytes(&wire) {
            if had_existing {
                self.conn = None;
                let conn2 = self.ensure_connected()?;
                conn2
                    .transport
                    .write_all_bytes(&wire)
                    .map_err(|e2| ("OSError".to_owned(), e2.to_string()))?;
            } else {
                return Err(("OSError".to_owned(), e.to_string()));
            }
        }
        self.last_method = method.to_owned();
        Ok(())
    }
}

pub(super) fn pyval_to_body_bytes(v: PyVal) -> Option<Vec<u8>> {
    if v.is_none() {
        return None;
    }
    if let Some(b) = as_bytes_exact(v) {
        return Some(b);
    }
    if let Some(s) = as_str_exact(v) {
        return Some(s.into_bytes());
    }
    // File-like object with `.read()`
    let read_m = ops::py_getattr(v, "read");
    if !ops::has_exc() {
        let res = ops::call_value(read_m, &[], &[]);
        if !ops::has_exc() {
            if let Some(b) = as_bytes_exact(res) {
                return Some(b);
            }
            if let Some(s) = as_str_exact(res) {
                return Some(s.into_bytes());
            }
        }
    } else {
        ops::clear_exc();
    }
    Some(fmt::py_str(v).into_bytes())
}

pub(super) fn pyval_to_header_pairs(v: PyVal) -> Vec<(String, String)> {
    if v.is_none() {
        return Vec::new();
    }
    if let Some(id) = v.as_obj()
        && let Some(pairs) = pyc_rt::arena::with_obj(id, |o| match o {
            PyObject::Dict(d) => Some(d.pairs_vec()),
            _ => None,
        })
        .flatten()
    {
        return pairs
            .into_iter()
            .map(|(k, val)| (fmt::py_str(k), fmt::py_str(val)))
            .collect();
    }
    let items_m = ops::py_getattr(v, "items");
    if !ops::has_exc() {
        let res = ops::call_value(items_m, &[], &[]);
        if !ops::has_exc() {
            return collect_seq(res)
                .into_iter()
                .filter_map(|p| {
                    let kv = collect_seq(p);
                    if kv.len() == 2 {
                        Some((fmt::py_str(kv[0]), fmt::py_str(kv[1])))
                    } else {
                        None
                    }
                })
                .collect();
        }
    } else {
        ops::clear_exc();
    }
    Vec::new()
}

pub(super) fn make_http_connection(
    args: &[PyVal],
    kw: &[(String, PyVal)],
    is_https: bool,
) -> PyVal {
    let default_port = if is_https { 443u16 } else { 80u16 };
    let host_raw = args
        .first()
        .or_else(|| kw_get(kw, "host").as_ref().map(|_| &PyVal::NONE))
        .map_or_else(
            || kw_get(kw, "host").map_or_else(String::new, fmt::py_str),
            |&v| {
                if v.is_none() {
                    kw_get(kw, "host").map_or_else(String::new, fmt::py_str)
                } else {
                    fmt::py_str(v)
                }
            },
        );
    let (host, parsed_port) = parse_host_port(&host_raw, default_port);
    let explicit_port = args
        .get(1)
        .copied()
        .or_else(|| kw_get(kw, "port"))
        .and_then(|v| if v.is_none() { None } else { as_i64(v) });
    let port = explicit_port.map_or(parsed_port, |p| p as u16);
    let timeout = args
        .get(2)
        .copied()
        .or_else(|| kw_get(kw, "timeout"))
        .and_then(|v| if v.is_none() { None } else { as_f64(v) })
        .filter(|&t| t > 0.0)
        .map(Duration::from_secs_f64);
    let ssl_ctx = kw_get(kw, "context")
        .filter(|v| !v.is_none())
        .map(KeepVal::new);

    let state = Arc::new(Mutex::new(HttpConnState {
        host: host.clone(),
        port,
        is_https,
        timeout,
        ssl_ctx,
        conn: None,
        pending_method: None,
        pending_url: None,
        pending_headers: Vec::new(),
        last_method: "GET".to_owned(),
    }));

    let s_conn = Arc::clone(&state);
    let connect_fn = make_fn("connect", move |_, _| {
        let Ok(mut st) = s_conn.lock() else {
            return raise_exc("HTTPException", "connection lock poisoned");
        };
        if let Err((ek, em)) = st.ensure_connected() {
            return raise_exc(&ek, em);
        }
        PyVal::NONE
    });

    let s_close = Arc::clone(&state);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut st) = s_close.lock() {
            st.conn = None;
        }
        PyVal::NONE
    });

    let s_putreq = Arc::clone(&state);
    let putrequest_fn = make_fn("putrequest", move |args, _| {
        let method = args
            .first()
            .map_or_else(|| "GET".to_owned(), |&v| fmt::py_str(v));
        let url = args
            .get(1)
            .map_or_else(|| "/".to_owned(), |&v| fmt::py_str(v));
        if let Ok(mut st) = s_putreq.lock() {
            st.pending_method = Some(method);
            st.pending_url = Some(url);
            st.pending_headers.clear();
        }
        PyVal::NONE
    });

    let s_puthdr = Arc::clone(&state);
    let putheader_fn = make_fn("putheader", move |args, _| {
        if let Some(&hk) = args.first() {
            let k = fmt::py_str(hk);
            let vals: Vec<String> = args[1..].iter().map(|&v| fmt::py_str(v)).collect();
            if let Ok(mut st) = s_puthdr.lock() {
                st.pending_headers.push((k, vals.join("\r\n\t")));
            }
        }
        PyVal::NONE
    });

    let s_endhdr = Arc::clone(&state);
    let endheaders_fn = make_fn("endheaders", move |args, kw| {
        let body_val = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "message_body"))
            .unwrap_or(PyVal::NONE);
        let body = pyval_to_body_bytes(body_val);
        let Ok(mut st) = s_endhdr.lock() else {
            return raise_exc("HTTPException", "connection lock poisoned");
        };
        let method = st.pending_method.take().unwrap_or_else(|| "GET".to_owned());
        let url = st.pending_url.take().unwrap_or_else(|| "/".to_owned());
        let hdrs = std::mem::take(&mut st.pending_headers);
        if let Err((ek, em)) = st.send_full_request(&method, &url, body.as_deref(), &hdrs) {
            return raise_exc(&ek, em);
        }
        PyVal::NONE
    });

    let s_send = Arc::clone(&state);
    let send_fn = make_fn("send", move |args, _| {
        let Some(&dv) = args.first() else {
            return PyVal::NONE;
        };
        let Some(bytes) = pyval_to_body_bytes(dv) else {
            return PyVal::NONE;
        };
        let Ok(mut st) = s_send.lock() else {
            return raise_exc("HTTPException", "connection lock poisoned");
        };
        match st.ensure_connected() {
            Ok(c) => {
                if let Err(e) = c.transport.write_all_bytes(&bytes) {
                    return raise_exc("OSError", e.to_string());
                }
            }
            Err((ek, em)) => return raise_exc(&ek, em),
        }
        PyVal::NONE
    });

    let s_req = Arc::clone(&state);
    let request_fn = make_fn("request", move |args, kw| {
        let method = args
            .first()
            .map_or_else(|| "GET".to_owned(), |&v| fmt::py_str(v));
        let url = args
            .get(1)
            .map_or_else(|| "/".to_owned(), |&v| fmt::py_str(v));
        let body_val = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "body"))
            .unwrap_or(PyVal::NONE);
        let hdrs_val = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "headers"))
            .unwrap_or(PyVal::NONE);
        let body = pyval_to_body_bytes(body_val);
        let hdrs = pyval_to_header_pairs(hdrs_val);
        let Ok(mut st) = s_req.lock() else {
            return raise_exc("HTTPException", "connection lock poisoned");
        };
        if let Err((ek, em)) = st.send_full_request(&method, &url, body.as_deref(), &hdrs) {
            return raise_exc(&ek, em);
        }
        PyVal::NONE
    });

    let s_resp = Arc::clone(&state);
    let getresponse_fn = make_fn("getresponse", move |_, _| {
        let Ok(mut st) = s_resp.lock() else {
            return raise_exc("HTTPException", "connection lock poisoned");
        };
        let method = st.last_method.clone();
        let Some(ref mut conn) = st.conn else {
            return raise_exc("ResponseNotReady", "Request-sent");
        };
        match read_http_response(conn, &method) {
            Ok(resp) => {
                let close_now = resp.will_close;
                if close_now {
                    st.conn = None;
                }
                make_http_response_obj(resp, None)
            }
            Err((ek, em)) => {
                st.conn = None;
                raise_exc(&ek, em)
            }
        }
    });

    make_native_obj(
        if is_https {
            "HTTPSConnection"
        } else {
            "HTTPConnection"
        },
        vec![
            ("host".to_owned(), py_str_val(host)),
            ("port".to_owned(), py_int_val(i64::from(port))),
            ("connect".to_owned(), connect_fn),
            ("close".to_owned(), close_fn),
            ("putrequest".to_owned(), putrequest_fn),
            ("putheader".to_owned(), putheader_fn),
            ("endheaders".to_owned(), endheaders_fn),
            ("send".to_owned(), send_fn),
            ("request".to_owned(), request_fn),
            ("getresponse".to_owned(), getresponse_fn),
        ],
    )
}

pub(crate) fn build_http_client_module() -> PyVal {
    let http_exc = ensure_exc_subclass("HTTPException", "Exception");
    let not_conn = ensure_exc_subclass("NotConnected", "HTTPException");
    let inv_url = ensure_exc_subclass("InvalidURL", "HTTPException");
    let bad_status = ensure_exc_subclass("BadStatusLine", "HTTPException");
    let remote_disc = ensure_exc_subclass("RemoteDisconnected", "BadStatusLine");
    let inc_read = ensure_exc_subclass("IncompleteRead", "HTTPException");
    let resp_not_ready = ensure_exc_subclass("ResponseNotReady", "HTTPException");

    let responses_pairs: Vec<(PyVal, PyVal)> = HTTP_STATUSES
        .iter()
        .map(|&(code, _, phrase)| (py_int_val(code), py_str_val(phrase)))
        .collect();
    let responses_dict = py_dict_val(responses_pairs);

    let mut attrs = vec![
        ("HTTP_PORT".to_owned(), py_int_val(80)),
        ("HTTPS_PORT".to_owned(), py_int_val(443)),
        ("HTTPException".to_owned(), http_exc),
        ("NotConnected".to_owned(), not_conn),
        ("InvalidURL".to_owned(), inv_url),
        ("BadStatusLine".to_owned(), bad_status),
        ("RemoteDisconnected".to_owned(), remote_disc),
        ("IncompleteRead".to_owned(), inc_read),
        ("ResponseNotReady".to_owned(), resp_not_ready),
        ("responses".to_owned(), responses_dict),
        (
            "HTTPConnection".to_owned(),
            make_fn("HTTPConnection", |args, kw| {
                make_http_connection(args, kw, false)
            }),
        ),
        (
            "HTTPSConnection".to_owned(),
            make_fn("HTTPSConnection", |args, kw| {
                make_http_connection(args, kw, true)
            }),
        ),
        (
            "HTTPMessage".to_owned(),
            make_fn("HTTPMessage", |_, _| make_http_message(Vec::new())),
        ),
    ];
    for &(code, name, _) in HTTP_STATUSES {
        attrs.push((name.to_owned(), py_int_val(code)));
    }
    make_module("http.client", attrs)
}

// =========================================================================
// `http.server` (`HTTPServer`, `ThreadingHTTPServer`, `BaseHTTPRequestHandler`)
// =========================================================================
