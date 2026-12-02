//! Phase 35 Web & HTTP Protocol Stdlib (100% pure safe Rust):
//! - `http`: `HTTPStatus`
//! - `http.client`: `HTTPConnection`, `HTTPSConnection` (`rustls` via `ssl_mod`), `HTTPResponse`,
//!   `HTTPMessage`, HTTP/1.1 keep-alive connection reuse, chunked transfer-encoding decoder,
//!   `HTTPException` hierarchy, `responses`.
//! - `http.server`: `HTTPServer`, `ThreadingHTTPServer`, subclassable `BaseHTTPRequestHandler`,
//!   `SimpleHTTPRequestHandler`.
//! - `urllib`, `urllib.parse`, `urllib.error`, `urllib.request`: RFC 3986 URL parsing/quoting/joining,
//!   `URLError`/`HTTPError`, `Request`, `urlopen` (`http://`, `https://`, `file://`, redirects,
//!   4xx/5xx `HTTPError`), `urlretrieve`, `build_opener`, `install_opener`.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use rustls::{ClientConnection, StreamOwned};

use pyc_rt::arena::{BlockingScope, PythonThreadGuard};
use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, frame_enter, frame_exit, with_rt};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::ssl_mod::{build_client_tls_conn, default_client_ssl_state, extract_ssl_context};
use crate::{
    KeepVal, as_bytes_exact, as_f64, as_i64, as_str_exact, collect_seq, ensure_exc_subclass,
    extract_payload, kw_get, make_exc_instance, make_fn, make_module, make_native_obj,
    make_native_obj_with, py_bytes_val, py_dict_val, py_int_val, py_list_val, py_str_val,
    py_tuple_val, raise_exc,
};

type BoundMethodFn = Arc<dyn Fn(PyVal, &[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;

fn make_method_desc(mname: &'static str, f: BoundMethodFn) -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let get_fn = make_fn("__get__", move |args, _| {
        let inst = args.get(1).copied().unwrap_or(PyVal::NONE);
        if inst.is_none() {
            let fa = Arc::clone(&f);
            return make_fn(mname, move |cargs, ckw| {
                let Some(&self_v) = cargs.first() else {
                    return raise_exc("TypeError", "missing self argument");
                };
                fa(self_v, &cargs[1..], ckw)
            });
        }
        let fa = Arc::clone(&f);
        let inst_keep = KeepVal::new(inst);
        make_fn(mname, move |cargs, ckw| fa(inst_keep.val(), cargs, ckw))
    });
    let d_dict = py_dict_val(vec![(py_str_val("__get__"), get_fn)]);
    let d_cls = pyc_rt::object_model::build_class("_HttpMethodDesc", &[obj_cls], d_dict, &[]);
    pyc_rt::object_model::object_new(d_cls)
}

// =========================================================================
// HTTP Status Table & `http` Module
// =========================================================================

const HTTP_STATUSES: &[(i64, &str, &str)] = &[
    (100, "CONTINUE", "Continue"),
    (101, "SWITCHING_PROTOCOLS", "Switching Protocols"),
    (200, "OK", "OK"),
    (201, "CREATED", "Created"),
    (202, "ACCEPTED", "Accepted"),
    (
        203,
        "NON_AUTHORITATIVE_INFORMATION",
        "Non-Authoritative Information",
    ),
    (204, "NO_CONTENT", "No Content"),
    (205, "RESET_CONTENT", "Reset Content"),
    (206, "PARTIAL_CONTENT", "Partial Content"),
    (300, "MULTIPLE_CHOICES", "Multiple Choices"),
    (301, "MOVED_PERMANENTLY", "Moved Permanently"),
    (302, "FOUND", "Found"),
    (303, "SEE_OTHER", "See Other"),
    (304, "NOT_MODIFIED", "Not Modified"),
    (307, "TEMPORARY_REDIRECT", "Temporary Redirect"),
    (308, "PERMANENT_REDIRECT", "Permanent Redirect"),
    (400, "BAD_REQUEST", "Bad Request"),
    (401, "UNAUTHORIZED", "Unauthorized"),
    (403, "FORBIDDEN", "Forbidden"),
    (404, "NOT_FOUND", "Not Found"),
    (405, "METHOD_NOT_ALLOWED", "Method Not Allowed"),
    (406, "NOT_ACCEPTABLE", "Not Acceptable"),
    (408, "REQUEST_TIMEOUT", "Request Timeout"),
    (409, "CONFLICT", "Conflict"),
    (410, "GONE", "Gone"),
    (411, "LENGTH_REQUIRED", "Length Required"),
    (412, "PRECONDITION_FAILED", "Precondition Failed"),
    (413, "CONTENT_TOO_LARGE", "Content Too Large"),
    (414, "URI_TOO_LONG", "URI Too Long"),
    (415, "UNSUPPORTED_MEDIA_TYPE", "Unsupported Media Type"),
    (418, "IM_A_TEAPOT", "I'm a Teapot"),
    (422, "UNPROCESSABLE_CONTENT", "Unprocessable Content"),
    (429, "TOO_MANY_REQUESTS", "Too Many Requests"),
    (500, "INTERNAL_SERVER_ERROR", "Internal Server Error"),
    (501, "NOT_IMPLEMENTED", "Not Implemented"),
    (502, "BAD_GATEWAY", "Bad Gateway"),
    (503, "SERVICE_UNAVAILABLE", "Service Unavailable"),
    (504, "GATEWAY_TIMEOUT", "Gateway Timeout"),
    (
        505,
        "HTTP_VERSION_NOT_SUPPORTED",
        "HTTP Version Not Supported",
    ),
];

pub(crate) fn status_phrase(code: i64) -> &'static str {
    HTTP_STATUSES
        .iter()
        .find(|(c, _, _)| *c == code)
        .map_or("Unknown", |(_, _, phrase)| *phrase)
}

fn make_http_status_member(code: i64, name: &str, phrase: &str) -> PyVal {
    let name_s = name.to_owned();
    let phrase_s = phrase.to_owned();
    let repr_s = format!("<HTTPStatus.{name}: {code}>");
    let str_s = code.to_string();
    make_native_obj(
        "HTTPStatus",
        vec![
            ("value".to_owned(), py_int_val(code)),
            ("name".to_owned(), py_str_val(name_s)),
            ("phrase".to_owned(), py_str_val(phrase_s.clone())),
            ("description".to_owned(), py_str_val(phrase_s)),
            (
                "is_informational".to_owned(),
                PyVal::from_bool((100..200).contains(&code)),
            ),
            (
                "is_success".to_owned(),
                PyVal::from_bool((200..300).contains(&code)),
            ),
            (
                "is_redirection".to_owned(),
                PyVal::from_bool((300..400).contains(&code)),
            ),
            (
                "is_client_error".to_owned(),
                PyVal::from_bool((400..500).contains(&code)),
            ),
            (
                "is_server_error".to_owned(),
                PyVal::from_bool((500..600).contains(&code)),
            ),
            (
                "__int__".to_owned(),
                make_fn("__int__", move |_, _| py_int_val(code)),
            ),
            (
                "__index__".to_owned(),
                make_fn("__index__", move |_, _| py_int_val(code)),
            ),
            (
                "__eq__".to_owned(),
                make_fn("__eq__", move |args, _| {
                    let Some(&other) = args.first() else {
                        return PyVal::FALSE;
                    };
                    if let Some(n) = as_i64(other) {
                        return PyVal::from_bool(n == code);
                    }
                    let v = ops::py_getattr(other, "value");
                    if ops::has_exc() {
                        ops::clear_exc();
                        return PyVal::FALSE;
                    }
                    PyVal::from_bool(as_i64(v) == Some(code))
                }),
            ),
            (
                "__hash__".to_owned(),
                make_fn("__hash__", move |_, _| py_int_val(code)),
            ),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
            ),
            (
                "__str__".to_owned(),
                make_fn("__str__", move |_, _| py_str_val(str_s.clone())),
            ),
        ],
    )
}

pub(crate) fn build_http_module() -> PyVal {
    let mut status_attrs: Vec<(String, PyVal)> = Vec::new();
    for &(code, name, phrase) in HTTP_STATUSES {
        status_attrs.push((name.to_owned(), make_http_status_member(code, name, phrase)));
    }
    status_attrs.push((
        "__call__".to_owned(),
        make_fn("HTTPStatus", |args, _| {
            let Some(code) = args.first().and_then(|&v| as_i64(v)) else {
                return raise_exc("ValueError", "HTTPStatus requires an integer code");
            };
            if let Some(&(c, name, phrase)) = HTTP_STATUSES.iter().find(|(c, _, _)| *c == code) {
                make_http_status_member(c, name, phrase)
            } else {
                raise_exc("ValueError", format!("{code} is not a valid HTTPStatus"))
            }
        }),
    ));
    let http_status = make_native_obj("EnumType", status_attrs);
    make_module(
        "http",
        vec![
            ("HTTPStatus".to_owned(), http_status),
            ("__path__".to_owned(), py_list_val(Vec::new())),
        ],
    )
}

// =========================================================================
// HTTP Headers (`HTTPMessage`)
// =========================================================================

pub(crate) struct HttpHeadersState {
    pub(crate) entries: Mutex<Vec<(String, String)>>,
}

impl HttpHeadersState {
    pub(crate) fn new(entries: Vec<(String, String)>) -> Self {
        Self {
            entries: Mutex::new(entries),
        }
    }

    pub(crate) fn get_first(&self, key: &str) -> Option<String> {
        let lower = key.to_ascii_lowercase();
        let g = self.entries.lock().ok()?;
        g.iter()
            .find(|(k, _)| k.to_ascii_lowercase() == lower)
            .map(|(_, v)| v.clone())
    }

    pub(crate) fn get_all(&self, key: &str) -> Vec<String> {
        let lower = key.to_ascii_lowercase();
        self.entries
            .lock()
            .ok()
            .map(|g| {
                g.iter()
                    .filter(|(k, _)| k.to_ascii_lowercase() == lower)
                    .map(|(_, v)| v.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub(crate) fn snapshot(&self) -> Vec<(String, String)> {
        self.entries
            .lock()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

pub(crate) fn make_http_message(entries: Vec<(String, String)>) -> PyVal {
    let state = Arc::new(HttpHeadersState::new(entries));
    let s1 = Arc::clone(&state);
    let getitem = make_fn("__getitem__", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        s1.get_first(&key).map_or(PyVal::NONE, py_str_val)
    });
    let s2 = Arc::clone(&state);
    let setitem = make_fn("__setitem__", move |args, _| {
        if args.len() >= 2 {
            let k = fmt::py_str(args[0]);
            let v = fmt::py_str(args[1]);
            if let Ok(mut g) = s2.entries.lock() {
                g.push((k, v));
            }
        }
        PyVal::NONE
    });
    let s3 = Arc::clone(&state);
    let delitem = make_fn("__delitem__", move |args, _| {
        if let Some(&kv) = args.first() {
            let lower = fmt::py_str(kv).to_ascii_lowercase();
            if let Ok(mut g) = s3.entries.lock() {
                g.retain(|(k, _)| k.to_ascii_lowercase() != lower);
            }
        }
        PyVal::NONE
    });
    let s4 = Arc::clone(&state);
    let contains = make_fn("__contains__", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        PyVal::from_bool(s4.get_first(&key).is_some())
    });
    let s5 = Arc::clone(&state);
    let get_fn = make_fn("get", move |args, kw| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        s5.get_first(&key).map_or(default, py_str_val)
    });
    let s6 = Arc::clone(&state);
    let get_all_fn = make_fn("get_all", move |args, kw| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        let vals = s6.get_all(&key);
        if vals.is_empty() {
            default
        } else {
            py_list_val(vals.into_iter().map(py_str_val).collect())
        }
    });
    let s7 = Arc::clone(&state);
    let items_fn = make_fn("items", move |_, _| {
        let ps = s7
            .snapshot()
            .into_iter()
            .map(|(k, v)| py_tuple_val(vec![py_str_val(k), py_str_val(v)]))
            .collect();
        py_list_val(ps)
    });
    let s8 = Arc::clone(&state);
    let keys_fn = make_fn("keys", move |_, _| {
        let ks = s8
            .snapshot()
            .into_iter()
            .map(|(k, _)| py_str_val(k))
            .collect();
        py_list_val(ks)
    });
    let s9 = Arc::clone(&state);
    let values_fn = make_fn("values", move |_, _| {
        let vs = s9
            .snapshot()
            .into_iter()
            .map(|(_, v)| py_str_val(v))
            .collect();
        py_list_val(vs)
    });
    let s10 = Arc::clone(&state);
    let len_fn = make_fn("__len__", move |_, _| {
        py_int_val(s10.snapshot().len() as i64)
    });
    let s11 = Arc::clone(&state);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let ks: Vec<PyVal> = s11
            .snapshot()
            .into_iter()
            .map(|(k, _)| py_str_val(k))
            .collect();
        ops::py_get_iter(py_list_val(ks))
    });
    let s12 = Arc::clone(&state);
    let get_ct = make_fn("get_content_type", move |_, _| {
        let ct = s12
            .get_first("content-type")
            .unwrap_or_else(|| "text/plain".to_owned());
        let main = ct
            .split(';')
            .next()
            .unwrap_or("text/plain")
            .trim()
            .to_ascii_lowercase();
        py_str_val(main)
    });
    let s13 = Arc::clone(&state);
    let get_cs = make_fn("get_content_charset", move |args, kw| {
        let default = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        if let Some(ct) = s13.get_first("content-type") {
            for part in ct.split(';').skip(1) {
                if let Some((k, v)) = part.split_once('=')
                    && k.trim().eq_ignore_ascii_case("charset")
                {
                    let cleaned = v
                        .trim()
                        .trim_matches('"')
                        .trim_matches('\'')
                        .to_ascii_lowercase();
                    return py_str_val(cleaned);
                }
            }
        }
        default
    });
    let s14 = Arc::clone(&state);
    let str_fn = make_fn("__str__", move |_, _| {
        let mut out = String::new();
        for (k, v) in s14.snapshot() {
            out.push_str(&k);
            out.push_str(": ");
            out.push_str(&v);
            out.push('\n');
        }
        py_str_val(out)
    });

    make_native_obj_with(
        "HTTPMessage",
        vec![
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("__delitem__".to_owned(), delitem),
            ("__contains__".to_owned(), contains),
            ("get".to_owned(), get_fn),
            ("get_all".to_owned(), get_all_fn),
            ("items".to_owned(), items_fn),
            ("keys".to_owned(), keys_fn),
            ("values".to_owned(), values_fn),
            ("__len__".to_owned(), len_fn),
            ("__iter__".to_owned(), iter_fn),
            ("get_content_type".to_owned(), get_ct),
            ("get_content_charset".to_owned(), get_cs),
            ("__str__".to_owned(), str_fn),
        ],
        state,
    )
}

// =========================================================================
// HTTP/1.1 Transport & Wire Codec (`http.client`)
// =========================================================================

enum HttpTransport {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl HttpTransport {
    fn read_bytes(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let _blk = BlockingScope::enter();
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }

    fn write_all_bytes(&mut self, data: &[u8]) -> io::Result<()> {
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

struct BufferedConn {
    transport: HttpTransport,
    buf: Vec<u8>,
    pos: usize,
}

impl BufferedConn {
    fn new(transport: HttpTransport) -> Self {
        Self {
            transport,
            buf: Vec::new(),
            pos: 0,
        }
    }

    fn fill(&mut self) -> io::Result<usize> {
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

    fn read_line_crlf(&mut self) -> io::Result<Option<Vec<u8>>> {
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

    fn read_exact_len(&mut self, count: usize) -> io::Result<Vec<u8>> {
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

    fn read_to_eof(&mut self) -> io::Result<Vec<u8>> {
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

    fn read_chunked(&mut self) -> io::Result<Vec<u8>> {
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

fn parse_host_port(host: &str, default_port: u16) -> (String, u16) {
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

fn connect_http_transport(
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

struct ParsedHttpResponse {
    version: i64,
    status: i64,
    reason: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    will_close: bool,
}

fn read_http_response(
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

struct HttpResponseBody {
    data: Vec<u8>,
    pos: usize,
    closed: bool,
}

fn make_http_response_obj(resp: ParsedHttpResponse, url: Option<String>) -> PyVal {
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

struct HttpConnState {
    host: String,
    port: u16,
    is_https: bool,
    timeout: Option<Duration>,
    ssl_ctx: Option<KeepVal>,
    conn: Option<BufferedConn>,
    pending_method: Option<String>,
    pending_url: Option<String>,
    pending_headers: Vec<(String, String)>,
    last_method: String,
}

impl HttpConnState {
    fn ensure_connected(&mut self) -> Result<&mut BufferedConn, (String, String)> {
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

    fn host_header(&self) -> String {
        let def_port = if self.is_https { 443 } else { 80 };
        if self.port == def_port {
            self.host.clone()
        } else if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    fn send_full_request(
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

fn pyval_to_body_bytes(v: PyVal) -> Option<Vec<u8>> {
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

fn pyval_to_header_pairs(v: PyVal) -> Vec<(String, String)> {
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

fn make_http_connection(args: &[PyVal], kw: &[(String, PyVal)], is_https: bool) -> PyVal {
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

struct HandlerWireState {
    stream: TcpStream,
    pending_status: Option<(i64, String)>,
    pending_headers: Vec<(String, String)>,
    headers_sent: bool,
    response_has_length_or_chunked: bool,
    response_connection_close: bool,
}

fn make_rfile_obj(body_bytes: Vec<u8>) -> PyVal {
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

fn make_wfile_obj(wire: Arc<Mutex<HandlerWireState>>) -> PyVal {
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

struct WirePayload(Arc<Mutex<HandlerWireState>>);

fn build_base_http_request_handler_class() -> PyVal {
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

fn build_simple_http_request_handler_class(base_cls: PyVal) -> PyVal {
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

fn serve_client_connection(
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

struct HttpServerState {
    listener: Mutex<Option<TcpListener>>,
    handler_cls: KeepVal,
    threaded: bool,
    shutdown_flag: AtomicBool,
    serving_state: (Mutex<bool>, Condvar),
}

fn make_http_server(args: &[PyVal], _kw: &[(String, PyVal)], threaded: bool) -> PyVal {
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

pub(crate) fn build_urllib_pkg_module() -> PyVal {
    make_module(
        "urllib",
        vec![("__path__".to_owned(), py_list_val(Vec::new()))],
    )
}

#[derive(Clone, Debug)]
struct ParsedUrl {
    scheme: String,
    netloc: String,
    path: String,
    params: String,
    query: String,
    fragment: String,
}

fn split_url_parts(
    url: &str,
    default_scheme: &str,
    allow_fragments: bool,
    parse_params: bool,
) -> ParsedUrl {
    let mut rest = url;
    let mut scheme = default_scheme.to_ascii_lowercase();
    if let Some(colon) = rest.find(':') {
        let cand = &rest[..colon];
        if !cand.is_empty()
            && cand.as_bytes()[0].is_ascii_alphabetic()
            && cand
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        {
            scheme = cand.to_ascii_lowercase();
            rest = &rest[colon + 1..];
        }
    }
    let mut fragment = String::new();
    if allow_fragments && let Some((before, frag)) = rest.split_once('#') {
        fragment = frag.to_owned();
        rest = before;
    }
    let mut query = String::new();
    if let Some((before, q)) = rest.split_once('?') {
        query = q.to_owned();
        rest = before;
    }
    let mut netloc = String::new();
    if let Some(after_slashes) = rest.strip_prefix("//") {
        let end = after_slashes.find('/').unwrap_or(after_slashes.len());
        netloc = after_slashes[..end].to_owned();
        rest = &after_slashes[end..];
    }
    let mut params = String::new();
    let path = if parse_params && let Some((p, prm)) = rest.split_once(';') {
        params = prm.to_owned();
        p.to_owned()
    } else {
        rest.to_owned()
    };
    ParsedUrl {
        scheme,
        netloc,
        path,
        params,
        query,
        fragment,
    }
}

fn netloc_components(
    netloc: &str,
) -> (Option<String>, Option<String>, Option<String>, Option<i64>) {
    let (userinfo, hostport) = match netloc.rsplit_once('@') {
        Some((u, h)) => (Some(u), h),
        None => (None, netloc),
    };
    let (username, password) = match userinfo {
        Some(u) => match u.split_once(':') {
            Some((usr, pwd)) => (Some(usr.to_owned()), Some(pwd.to_owned())),
            None => (Some(u.to_owned()), None),
        },
        None => (None, None),
    };
    if hostport.is_empty() {
        return (username, password, None, None);
    }
    if hostport.starts_with('[')
        && let Some(end) = hostport.find(']')
    {
        let h = hostport[1..end].to_ascii_lowercase();
        let port = hostport[end + 1..]
            .strip_prefix(':')
            .and_then(|p| p.parse::<i64>().ok());
        return (username, password, Some(h), port);
    }
    if let Some((h, p_str)) = hostport.rsplit_once(':')
        && !h.contains(':')
    {
        let port = p_str.parse::<i64>().ok();
        let host = if h.is_empty() {
            None
        } else {
            Some(h.to_ascii_lowercase())
        };
        return (username, password, host, port);
    }
    (
        username,
        password,
        Some(hostport.to_ascii_lowercase()),
        None,
    )
}

fn unparse_url_parts(u: &ParsedUrl, include_params: bool) -> String {
    let mut out = String::new();
    if !u.scheme.is_empty() {
        out.push_str(&u.scheme);
        out.push(':');
    }
    if !u.netloc.is_empty()
        || (!u.scheme.is_empty() && u.path.starts_with('/') && u.scheme == "file")
    {
        out.push_str("//");
        out.push_str(&u.netloc);
    }
    out.push_str(&u.path);
    if include_params && !u.params.is_empty() {
        out.push(';');
        out.push_str(&u.params);
    }
    if !u.query.is_empty() {
        out.push('?');
        out.push_str(&u.query);
    }
    if !u.fragment.is_empty() {
        out.push('#');
        out.push_str(&u.fragment);
    }
    out
}

fn make_parse_result(u: ParsedUrl, is_split: bool) -> PyVal {
    let (user, pass, host, port) = netloc_components(&u.netloc);
    let url_full = unparse_url_parts(&u, !is_split);
    let fields: Vec<PyVal> = if is_split {
        vec![
            py_str_val(u.scheme.clone()),
            py_str_val(u.netloc.clone()),
            py_str_val(u.path.clone()),
            py_str_val(u.query.clone()),
            py_str_val(u.fragment.clone()),
        ]
    } else {
        vec![
            py_str_val(u.scheme.clone()),
            py_str_val(u.netloc.clone()),
            py_str_val(u.path.clone()),
            py_str_val(u.params.clone()),
            py_str_val(u.query.clone()),
            py_str_val(u.fragment.clone()),
        ]
    };
    let fields_keep: Vec<KeepVal> = fields.iter().map(|&v| KeepVal::new(v)).collect();
    let len = fields.len();
    let fk1 = fields_keep.clone();
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(idx) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "indices must be integers");
        };
        let r = if idx < 0 { len as i64 + idx } else { idx };
        if r >= 0 && (r as usize) < len {
            fk1[r as usize].val()
        } else {
            raise_exc("IndexError", "tuple index out of range")
        }
    });
    let fk2 = fields_keep.clone();
    let iter_fn = make_fn("__iter__", move |_, _| {
        let vs: Vec<PyVal> = fk2.iter().map(KeepVal::val).collect();
        ops::py_get_iter(py_tuple_val(vs))
    });
    let fk3 = fields_keep;
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        let mine: Vec<PyVal> = fk3.iter().map(KeepVal::val).collect();
        let theirs = collect_seq(other);
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        if mine.len() != theirs.len() {
            return PyVal::FALSE;
        }
        PyVal::from_bool(
            mine.iter()
                .zip(theirs.iter())
                .all(|(&a, &b)| ops::py_eq(a, b)),
        )
    });
    let url_for_geturl = url_full.clone();
    let repr_s = if is_split {
        format!(
            "SplitResult(scheme='{}', netloc='{}', path='{}', query='{}', fragment='{}')",
            u.scheme, u.netloc, u.path, u.query, u.fragment
        )
    } else {
        format!(
            "ParseResult(scheme='{}', netloc='{}', path='{}', params='{}', query='{}', fragment='{}')",
            u.scheme, u.netloc, u.path, u.params, u.query, u.fragment
        )
    };
    let mut attrs = vec![
        ("scheme".to_owned(), py_str_val(u.scheme)),
        ("netloc".to_owned(), py_str_val(u.netloc)),
        ("path".to_owned(), py_str_val(u.path)),
        ("query".to_owned(), py_str_val(u.query)),
        ("fragment".to_owned(), py_str_val(u.fragment)),
        ("username".to_owned(), user.map_or(PyVal::NONE, py_str_val)),
        ("password".to_owned(), pass.map_or(PyVal::NONE, py_str_val)),
        ("hostname".to_owned(), host.map_or(PyVal::NONE, py_str_val)),
        ("port".to_owned(), port.map_or(PyVal::NONE, py_int_val)),
        (
            "geturl".to_owned(),
            make_fn("geturl", move |_, _| py_str_val(url_for_geturl.clone())),
        ),
        ("__getitem__".to_owned(), getitem),
        (
            "__len__".to_owned(),
            make_fn("__len__", move |_, _| py_int_val(len as i64)),
        ),
        ("__iter__".to_owned(), iter_fn),
        ("__eq__".to_owned(), eq_fn),
        (
            "__repr__".to_owned(),
            make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
        ),
    ];
    if !is_split {
        attrs.push(("params".to_owned(), py_str_val(u.params)));
    }
    make_native_obj(
        if is_split {
            "SplitResult"
        } else {
            "ParseResult"
        },
        attrs,
    )
}

fn percent_quote_bytes(data: &[u8], safe: &[u8], plus_for_space: bool) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(data.len());
    for &b in data {
        let is_unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~');
        if is_unreserved || safe.contains(&b) {
            out.push(b as char);
        } else if plus_for_space && b == b' ' {
            out.push('+');
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_unquote_to_bytes(s: &str, plus_as_space: bool) -> Vec<u8> {
    let raw = s.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%'
            && i + 2 < raw.len()
            && let (Some(hi), Some(lo)) = (hex_val(raw[i + 1]), hex_val(raw[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        if plus_as_space && raw[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(raw[i]);
        }
        i += 1;
    }
    out
}

fn normalize_url_path(path: &str) -> String {
    let leading_slash = path.starts_with('/');
    let trailing_slash = path.ends_with('/')
        || path.ends_with("/.")
        || path.ends_with("/..")
        || path == "."
        || path == "..";
    let mut segs: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                let _ = segs.pop();
            }
            other => segs.push(other),
        }
    }
    let mut res = String::new();
    if leading_slash {
        res.push('/');
    }
    res.push_str(&segs.join("/"));
    if trailing_slash && !res.ends_with('/') {
        res.push('/');
    }
    res
}

fn rfc3986_urljoin(base: &str, url: &str) -> String {
    if url.is_empty() {
        return base.to_owned();
    }
    if base.is_empty() {
        return url.to_owned();
    }
    let b = split_url_parts(base, "", true, true);
    let r = split_url_parts(url, "", true, true);
    if !r.scheme.is_empty() && r.scheme != b.scheme {
        return url.to_owned();
    }
    let scheme = if r.scheme.is_empty() {
        b.scheme
    } else {
        r.scheme
    };
    if !r.netloc.is_empty() {
        return unparse_url_parts(
            &ParsedUrl {
                scheme,
                netloc: r.netloc,
                path: normalize_url_path(&r.path),
                params: r.params,
                query: r.query,
                fragment: r.fragment,
            },
            true,
        );
    }
    let (path, params, query) = if r.path.is_empty() && r.params.is_empty() {
        if r.query.is_empty() {
            (b.path, b.params, b.query)
        } else {
            (b.path, b.params, r.query)
        }
    } else if r.path.starts_with('/') {
        (normalize_url_path(&r.path), r.params, r.query)
    } else {
        let base_dir = match b.path.rfind('/') {
            Some(idx) => &b.path[..=idx],
            None => "/",
        };
        let merged = format!("{base_dir}{}", r.path);
        (normalize_url_path(&merged), r.params, r.query)
    };
    unparse_url_parts(
        &ParsedUrl {
            scheme,
            netloc: b.netloc,
            path,
            params,
            query,
            fragment: r.fragment,
        },
        true,
    )
}

pub(crate) fn build_urllib_parse_module() -> PyVal {
    let urlparse_fn = make_fn("urlparse", |args, kw| {
        let url = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let scheme = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "scheme"))
            .map_or_else(String::new, fmt::py_str);
        let allow_frag = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "allow_fragments"))
            .is_none_or(ops::py_truthy);
        make_parse_result(split_url_parts(&url, &scheme, allow_frag, true), false)
    });

    let urlsplit_fn = make_fn("urlsplit", |args, kw| {
        let url = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let scheme = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "scheme"))
            .map_or_else(String::new, fmt::py_str);
        let allow_frag = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "allow_fragments"))
            .is_none_or(ops::py_truthy);
        make_parse_result(split_url_parts(&url, &scheme, allow_frag, false), true)
    });

    let urlunparse_fn = make_fn("urlunparse", |args, _| {
        let Some(&comp) = args.first() else {
            return raise_exc("TypeError", "urlunparse requires a 6-item sequence");
        };
        let items = collect_seq(comp);
        if items.len() != 6 {
            return raise_exc("ValueError", "urlunparse requires 6 components");
        }
        let u = ParsedUrl {
            scheme: fmt::py_str(items[0]),
            netloc: fmt::py_str(items[1]),
            path: fmt::py_str(items[2]),
            params: fmt::py_str(items[3]),
            query: fmt::py_str(items[4]),
            fragment: fmt::py_str(items[5]),
        };
        py_str_val(unparse_url_parts(&u, true))
    });

    let urlunsplit_fn = make_fn("urlunsplit", |args, _| {
        let Some(&comp) = args.first() else {
            return raise_exc("TypeError", "urlunsplit requires a 5-item sequence");
        };
        let items = collect_seq(comp);
        if items.len() != 5 {
            return raise_exc("ValueError", "urlunsplit requires 5 components");
        }
        let u = ParsedUrl {
            scheme: fmt::py_str(items[0]),
            netloc: fmt::py_str(items[1]),
            path: fmt::py_str(items[2]),
            params: String::new(),
            query: fmt::py_str(items[3]),
            fragment: fmt::py_str(items[4]),
        };
        py_str_val(unparse_url_parts(&u, false))
    });

    let urljoin_fn = make_fn("urljoin", |args, _| {
        let base = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let url = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(rfc3986_urljoin(&base, &url))
    });

    let urldefrag_fn = make_fn("urldefrag", |args, _| {
        let url = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let (u, f) = match url.split_once('#') {
            Some((a, b)) => (a.to_owned(), b.to_owned()),
            None => (url, String::new()),
        };
        py_tuple_val(vec![py_str_val(u), py_str_val(f)])
    });

    let quote_fn = make_fn("quote", |args, kw| {
        let Some(&v) = args.first() else {
            return py_str_val("");
        };
        let bytes = as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes());
        let safe = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "safe"))
            .map_or_else(|| "/".to_owned(), fmt::py_str);
        py_str_val(percent_quote_bytes(&bytes, safe.as_bytes(), false))
    });

    let quote_plus_fn = make_fn("quote_plus", |args, kw| {
        let Some(&v) = args.first() else {
            return py_str_val("");
        };
        let bytes = as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes());
        let safe = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "safe"))
            .map_or_else(String::new, fmt::py_str);
        py_str_val(percent_quote_bytes(&bytes, safe.as_bytes(), true))
    });

    let unquote_fn = make_fn("unquote", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let bs = percent_unquote_to_bytes(&s, false);
        py_str_val(String::from_utf8_lossy(&bs).into_owned())
    });

    let unquote_plus_fn = make_fn("unquote_plus", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let bs = percent_unquote_to_bytes(&s, true);
        py_str_val(String::from_utf8_lossy(&bs).into_owned())
    });

    let quote_from_bytes_fn = make_fn("quote_from_bytes", |args, kw| {
        let bytes = args
            .first()
            .and_then(|&v| as_bytes_exact(v))
            .unwrap_or_default();
        let safe = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "safe"))
            .map_or_else(|| "/".to_owned(), fmt::py_str);
        py_str_val(percent_quote_bytes(&bytes, safe.as_bytes(), false))
    });

    let unquote_to_bytes_fn = make_fn("unquote_to_bytes", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| {
            as_bytes_exact(v)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_else(|| fmt::py_str(v))
        });
        py_bytes_val(percent_unquote_to_bytes(&s, false))
    });

    let urlencode_fn = make_fn("urlencode", |args, kw| {
        let Some(&query) = args.first() else {
            return py_str_val("");
        };
        let doseq = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "doseq"))
            .is_some_and(ops::py_truthy);
        let safe = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "safe"))
            .map_or_else(String::new, fmt::py_str);
        let raw_pairs: Vec<(PyVal, PyVal)> = if let Some(id) = query.as_obj()
            && let Some(ps) = pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Dict(d) => Some(d.pairs_vec()),
                _ => None,
            })
            .flatten()
        {
            ps
        } else {
            collect_seq(query)
                .into_iter()
                .filter_map(|p| {
                    let kv = collect_seq(p);
                    if kv.len() == 2 {
                        Some((kv[0], kv[1]))
                    } else {
                        None
                    }
                })
                .collect()
        };
        let mut encoded = Vec::new();
        for (k, v) in raw_pairs {
            let ks = percent_quote_bytes(fmt::py_str(k).as_bytes(), safe.as_bytes(), true);
            let is_seq = doseq
                && v.as_obj().is_some_and(|id| {
                    pyc_rt::arena::with_obj(id, |o| {
                        matches!(o, PyObject::List(_) | PyObject::Tuple(_))
                    })
                    .unwrap_or(false)
                });
            if is_seq {
                for item in collect_seq(v) {
                    let vs =
                        percent_quote_bytes(fmt::py_str(item).as_bytes(), safe.as_bytes(), true);
                    encoded.push(format!("{ks}={vs}"));
                }
            } else {
                let vs = percent_quote_bytes(fmt::py_str(v).as_bytes(), safe.as_bytes(), true);
                encoded.push(format!("{ks}={vs}"));
            }
        }
        py_str_val(encoded.join("&"))
    });

    let parse_qsl_fn = make_fn("parse_qsl", |args, kw| {
        let qs = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let keep_blank = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "keep_blank_values"))
            .is_some_and(ops::py_truthy);
        let mut out = Vec::new();
        for part in qs.split('&') {
            if part.is_empty() {
                continue;
            }
            let (k_raw, v_raw, has_eq) = match part.split_once('=') {
                Some((k, v)) => (k, v, true),
                None => (part, "", false),
            };
            if !has_eq && !keep_blank {
                continue;
            }
            if v_raw.is_empty() && !keep_blank {
                continue;
            }
            let k = String::from_utf8_lossy(&percent_unquote_to_bytes(k_raw, true)).into_owned();
            let v = String::from_utf8_lossy(&percent_unquote_to_bytes(v_raw, true)).into_owned();
            out.push(py_tuple_val(vec![py_str_val(k), py_str_val(v)]));
        }
        py_list_val(out)
    });

    let parse_qs_fn = make_fn("parse_qs", |args, kw| {
        let qs = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let keep_blank = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "keep_blank_values"))
            .is_some_and(ops::py_truthy);
        let mut map: Vec<(String, Vec<String>)> = Vec::new();
        for part in qs.split('&') {
            if part.is_empty() {
                continue;
            }
            let (k_raw, v_raw, has_eq) = match part.split_once('=') {
                Some((k, v)) => (k, v, true),
                None => (part, "", false),
            };
            if (!has_eq || v_raw.is_empty()) && !keep_blank {
                continue;
            }
            let k = String::from_utf8_lossy(&percent_unquote_to_bytes(k_raw, true)).into_owned();
            let v = String::from_utf8_lossy(&percent_unquote_to_bytes(v_raw, true)).into_owned();
            if let Some((_, list)) = map.iter_mut().find(|(ek, _)| ek == &k) {
                list.push(v);
            } else {
                map.push((k, vec![v]));
            }
        }
        let pairs: Vec<(PyVal, PyVal)> = map
            .into_iter()
            .map(|(k, vs)| {
                (
                    py_str_val(k),
                    py_list_val(vs.into_iter().map(py_str_val).collect()),
                )
            })
            .collect();
        py_dict_val(pairs)
    });

    make_module(
        "urllib.parse",
        vec![
            ("urlparse".to_owned(), urlparse_fn),
            ("urlsplit".to_owned(), urlsplit_fn),
            ("urlunparse".to_owned(), urlunparse_fn),
            ("urlunsplit".to_owned(), urlunsplit_fn),
            ("urljoin".to_owned(), urljoin_fn),
            ("urldefrag".to_owned(), urldefrag_fn),
            ("quote".to_owned(), quote_fn),
            ("quote_plus".to_owned(), quote_plus_fn),
            ("unquote".to_owned(), unquote_fn),
            ("unquote_plus".to_owned(), unquote_plus_fn),
            ("quote_from_bytes".to_owned(), quote_from_bytes_fn),
            ("unquote_to_bytes".to_owned(), unquote_to_bytes_fn),
            ("urlencode".to_owned(), urlencode_fn),
            ("parse_qs".to_owned(), parse_qs_fn),
            ("parse_qsl".to_owned(), parse_qsl_fn),
        ],
    )
}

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

fn raise_url_error(reason: impl Into<String>) -> PyVal {
    let _ = ensure_exc_subclass("URLError", "OSError");
    let r = reason.into();
    let exc = make_exc_instance("URLError", format!("<urlopen error {r}>"));
    ops::py_setattr(exc, "reason", py_str_val(r));
    ops::raise_val(Some(exc));
    PyVal::NONE
}

fn raise_http_error(url: String, resp: ParsedHttpResponse) -> PyVal {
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

struct RequestState {
    full_url: String,
    data: Option<Vec<u8>>,
    headers: Mutex<Vec<(String, String)>>,
    method: Option<String>,
}

fn make_request_obj(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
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

fn perform_urlopen(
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
