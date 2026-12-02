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

mod client;
mod server;
mod urllib_parse;
mod urllib_request;

pub(crate) use client::build_http_client_module;
#[allow(unused_imports)]
use client::*;
pub(crate) use server::build_http_server_module;
#[allow(unused_imports)]
use server::*;
#[allow(unused_imports)]
use urllib_parse::*;
pub(crate) use urllib_parse::{build_urllib_parse_module, build_urllib_pkg_module};
#[allow(unused_imports)]
use urllib_request::*;
pub(crate) use urllib_request::{build_urllib_error_module, build_urllib_request_module};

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
