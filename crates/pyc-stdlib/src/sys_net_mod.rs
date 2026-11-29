//! `socket`, `subprocess`, `errno`, `platform`, `argparse`, and `unittest`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, with_rt};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_f64, as_i64, collect_seq, kw_get, make_fn, make_module, make_native_obj,
    py_bytes_val, py_int_val, py_io_err, py_str_val, py_tuple_val, raise_exc,
};

// =========================================================================
// socket (TCP & UDP real OS sockets)
// =========================================================================

const AF_INET: i64 = 2;
const SOCK_STREAM: i64 = 1;
const SOCK_DGRAM: i64 = 2;
const SOL_SOCKET: i64 = 1;
const SO_REUSEADDR: i64 = 2;

enum SockInner {
    Unbound { sock_type: i64 },
    TcpListener(TcpListener),
    TcpStream(TcpStream),
    Udp(UdpSocket),
    Closed,
}

fn parse_sockaddr(v: PyVal) -> Result<(String, u16), String> {
    let items = collect_seq(v);
    if items.len() != 2 {
        return Err("address must be a (host, port) 2-tuple".to_owned());
    }
    let mut host = fmt::py_str(items[0]);
    if host.is_empty() {
        host = "0.0.0.0".to_owned();
    }
    let port = as_i64(items[1]).unwrap_or(0) as u16;
    Ok((host, port))
}

fn wrap_socket(inner: SockInner) -> PyVal {
    let st = Arc::new(Mutex::new(inner));
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let s = Arc::clone(&st);
    let bind_fn = make_fn("bind", move |args, _| {
        let Some(&addr) = args.first() else {
            return raise_exc("TypeError", "bind() requires address tuple");
        };
        let (host, port) = match parse_sockaddr(addr) {
            Ok(p) => p,
            Err(e) => return raise_exc("TypeError", e),
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "socket lock poisoned");
        };
        let stype = match *g {
            SockInner::Unbound { sock_type } => sock_type,
            _ => return raise_exc("OSError", "socket already bound"),
        };
        if stype == SOCK_DGRAM {
            match UdpSocket::bind((host.as_str(), port)) {
                Ok(u) => *g = SockInner::Udp(u),
                Err(e) => return py_io_err(&e),
            }
        } else {
            match TcpListener::bind((host.as_str(), port)) {
                Ok(l) => *g = SockInner::TcpListener(l),
                Err(e) => return py_io_err(&e),
            }
        }
        PyVal::NONE
    });

    let listen_fn = make_fn("listen", |_, _| PyVal::NONE);

    let s = Arc::clone(&st);
    let accept_fn = make_fn("accept", move |_, _| {
        // Clone listener handle so we don't hold the mutex while blocking in `accept()`!
        let listener = {
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "socket lock poisoned");
            };
            match &*g {
                SockInner::TcpListener(l) => l.try_clone(),
                _ => return raise_exc("OSError", "socket is not listening"),
            }
        };
        match listener.and_then(|l| l.accept()) {
            Ok((stream, addr)) => {
                let conn = wrap_socket(SockInner::TcpStream(stream));
                let addr_tup = py_tuple_val(vec![
                    py_str_val(addr.ip().to_string()),
                    py_int_val(i64::from(addr.port())),
                ]);
                py_tuple_val(vec![conn, addr_tup])
            }
            Err(e) => py_io_err(&e),
        }
    });

    let s = Arc::clone(&st);
    let connect_fn = make_fn("connect", move |args, _| {
        let Some(&addr) = args.first() else {
            return raise_exc("TypeError", "connect() requires address tuple");
        };
        let (host, port) = match parse_sockaddr(addr) {
            Ok(p) => p,
            Err(e) => return raise_exc("TypeError", e),
        };
        match TcpStream::connect((host.as_str(), port)) {
            Ok(stream) => {
                if let Ok(mut g) = s.lock() {
                    *g = SockInner::TcpStream(stream);
                }
                PyVal::NONE
            }
            Err(e) => py_io_err(&e),
        }
    });

    let s = Arc::clone(&st);
    let send_fn = make_fn("send", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "socket lock poisoned");
        };
        match &mut *g {
            SockInner::TcpStream(stream) => match stream.write(&data) {
                Ok(n) => py_int_val(n as i64),
                Err(e) => py_io_err(&e),
            },
            _ => raise_exc("OSError", "socket is not connected"),
        }
    });

    let s = Arc::clone(&st);
    let sendall_fn = make_fn("sendall", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "socket lock poisoned");
        };
        match &mut *g {
            SockInner::TcpStream(stream) => match stream.write_all(&data) {
                Ok(()) => PyVal::NONE,
                Err(e) => py_io_err(&e),
            },
            _ => raise_exc("OSError", "socket is not connected"),
        }
    });

    let s = Arc::clone(&st);
    let recv_fn = make_fn("recv", move |args, _| {
        let bufsize = args.first().and_then(|&v| as_i64(v)).unwrap_or(4096).max(1) as usize;
        let stream_res = {
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "socket lock poisoned");
            };
            match &*g {
                SockInner::TcpStream(st) => st.try_clone(),
                _ => return raise_exc("OSError", "socket is not connected"),
            }
        };
        let mut stream = match stream_res {
            Ok(s) => s,
            Err(e) => return py_io_err(&e),
        };
        let mut buf = vec![0u8; bufsize];
        match stream.read(&mut buf) {
            Ok(n) => {
                buf.truncate(n);
                py_bytes_val(buf)
            }
            Err(e) => py_io_err(&e),
        }
    });

    let s = Arc::clone(&st);
    let getsockname_fn = make_fn("getsockname", move |_, _| {
        let Ok(g) = s.lock() else {
            return raise_exc("RuntimeError", "socket lock poisoned");
        };
        let res = match &*g {
            SockInner::TcpListener(l) => l.local_addr(),
            SockInner::TcpStream(st) => st.local_addr(),
            SockInner::Udp(u) => u.local_addr(),
            _ => return raise_exc("OSError", "socket not bound"),
        };
        match res {
            Ok(a) => py_tuple_val(vec![
                py_str_val(a.ip().to_string()),
                py_int_val(i64::from(a.port())),
            ]),
            Err(e) => py_io_err(&e),
        }
    });

    let s = Arc::clone(&st);
    let settimeout_fn = make_fn("settimeout", move |args, _| {
        let dur = args
            .first()
            .filter(|v| !v.is_none())
            .and_then(|&v| as_f64(v))
            .map(|secs| Duration::from_secs_f64(secs.max(0.0)));
        if let Ok(g) = s.lock()
            && let SockInner::TcpStream(stream) = &*g
        {
            let _ = stream.set_read_timeout(dur);
            let _ = stream.set_write_timeout(dur);
        }
        PyVal::NONE
    });

    let setsockopt_fn = make_fn("setsockopt", |_, _| PyVal::NONE);

    let s = Arc::clone(&st);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = s.lock() {
            *g = SockInner::Closed;
        }
        PyVal::NONE
    });

    let sr = Arc::clone(&self_ref);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let s = Arc::clone(&st);
    let exit_fn = make_fn("__exit__", move |_, _| {
        if let Ok(mut g) = s.lock() {
            *g = SockInner::Closed;
        }
        PyVal::FALSE
    });

    let obj = make_native_obj(
        "socket",
        vec![
            ("bind".to_owned(), bind_fn),
            ("listen".to_owned(), listen_fn),
            ("accept".to_owned(), accept_fn),
            ("connect".to_owned(), connect_fn),
            ("send".to_owned(), send_fn),
            ("sendall".to_owned(), sendall_fn),
            ("recv".to_owned(), recv_fn),
            ("getsockname".to_owned(), getsockname_fn),
            ("settimeout".to_owned(), settimeout_fn),
            ("setsockopt".to_owned(), setsockopt_fn),
            ("close".to_owned(), close_fn),
            ("__enter__".to_owned(), enter_fn),
            ("__exit__".to_owned(), exit_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

pub(crate) fn build_socket_module(name: &str) -> PyVal {
    let socket_ctor = make_fn("socket", |args, _| {
        let sock_type = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(SOCK_STREAM);
        wrap_socket(SockInner::Unbound { sock_type })
    });
    let create_conn = make_fn("create_connection", |args, _| {
        let Some(&addr) = args.first() else {
            return raise_exc("TypeError", "create_connection() requires address");
        };
        let (host, port) = match parse_sockaddr(addr) {
            Ok(p) => p,
            Err(e) => return raise_exc("TypeError", e),
        };
        match TcpStream::connect((host.as_str(), port)) {
            Ok(s) => wrap_socket(SockInner::TcpStream(s)),
            Err(e) => py_io_err(&e),
        }
    });
    make_module(
        name,
        vec![
            ("AF_INET".to_owned(), py_int_val(AF_INET)),
            ("SOCK_STREAM".to_owned(), py_int_val(SOCK_STREAM)),
            ("SOCK_DGRAM".to_owned(), py_int_val(SOCK_DGRAM)),
            ("SOL_SOCKET".to_owned(), py_int_val(SOL_SOCKET)),
            ("SO_REUSEADDR".to_owned(), py_int_val(SO_REUSEADDR)),
            ("socket".to_owned(), socket_ctor),
            ("create_connection".to_owned(), create_conn),
        ],
    )
}

// =========================================================================
// subprocess
// =========================================================================

const PIPE: i64 = -1;
const STDOUT_CONST: i64 = -2;
const DEVNULL: i64 = -3;

pub(crate) fn build_subprocess_module() -> PyVal {
    let run_fn = make_fn("run", |args, kw| {
        let Some(&cmd_arg) = args.first() else {
            return raise_exc("TypeError", "run() missing args");
        };
        let shell = kw_get(kw, "shell").is_some_and(ops::py_truthy);
        let capture = kw_get(kw, "capture_output").is_some_and(ops::py_truthy);
        let text = kw_get(kw, "text").is_some_and(ops::py_truthy)
            || kw_get(kw, "universal_newlines").is_some_and(ops::py_truthy);
        let check = kw_get(kw, "check").is_some_and(ops::py_truthy);
        let stdout_opt = kw_get(kw, "stdout").and_then(as_i64);
        let stderr_opt = kw_get(kw, "stderr").and_then(as_i64);

        let is_str = with_rt(|_rt| {
            cmd_arg.as_obj().is_some_and(|id| {
                pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Str(_))).unwrap_or(false)
            })
        });

        let mut cmd = if shell {
            let mut c = Command::new("/bin/sh");
            c.arg("-c").arg(fmt::py_str(cmd_arg));
            c
        } else if is_str {
            Command::new(fmt::py_str(cmd_arg))
        } else {
            let argv: Vec<String> = collect_seq(cmd_arg).into_iter().map(fmt::py_str).collect();
            let Some((prog, rest)) = argv.split_first() else {
                return raise_exc("ValueError", "empty command list");
            };
            let mut c = Command::new(prog);
            c.args(rest);
            c
        };

        if let Some(cwd_v) = kw_get(kw, "cwd")
            && !cwd_v.is_none()
        {
            cmd.current_dir(fmt::py_str(cwd_v));
        }

        let want_out = capture || stdout_opt == Some(PIPE);
        let want_err = capture || stderr_opt == Some(PIPE);
        if want_out {
            cmd.stdout(Stdio::piped());
        } else if stdout_opt == Some(DEVNULL) {
            cmd.stdout(Stdio::null());
        }
        if want_err {
            cmd.stderr(Stdio::piped());
        } else if stderr_opt == Some(DEVNULL) {
            cmd.stderr(Stdio::null());
        }

        let output = match cmd.output() {
            Ok(o) => o,
            Err(e) => return py_io_err(&e),
        };
        let rc = i64::from(output.status.code().unwrap_or(-1));
        if check && rc != 0 {
            return raise_exc(
                "RuntimeError",
                format!("Command returned non-zero exit status {rc}"),
            );
        }
        let out_v = if want_out {
            if text {
                py_str_val(String::from_utf8_lossy(&output.stdout).into_owned())
            } else {
                py_bytes_val(output.stdout)
            }
        } else {
            PyVal::NONE
        };
        let err_v = if want_err {
            if text {
                py_str_val(String::from_utf8_lossy(&output.stderr).into_owned())
            } else {
                py_bytes_val(output.stderr)
            }
        } else {
            PyVal::NONE
        };
        make_native_obj(
            "CompletedProcess",
            vec![
                ("args".to_owned(), cmd_arg),
                ("returncode".to_owned(), py_int_val(rc)),
                ("stdout".to_owned(), out_v),
                ("stderr".to_owned(), err_v),
            ],
        )
    });

    let check_output_fn = make_fn("check_output", move |args, kw| {
        let mut full_kw = kw.to_vec();
        full_kw.push(("capture_output".to_owned(), PyVal::TRUE));
        full_kw.push(("check".to_owned(), PyVal::TRUE));
        let cp = ops::call_value(run_fn, args, &full_kw);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        ops::py_getattr(cp, "stdout")
    });

    let call_fn = make_fn("call", move |args, kw| {
        let cp = ops::call_value(run_fn, args, kw);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        ops::py_getattr(cp, "returncode")
    });

    make_module(
        "subprocess",
        vec![
            ("PIPE".to_owned(), py_int_val(PIPE)),
            ("STDOUT".to_owned(), py_int_val(STDOUT_CONST)),
            ("DEVNULL".to_owned(), py_int_val(DEVNULL)),
            ("run".to_owned(), run_fn),
            ("check_output".to_owned(), check_output_fn),
            ("call".to_owned(), call_fn),
        ],
    )
}

// =========================================================================
// errno, platform, argparse, unittest
// =========================================================================

pub(crate) fn build_errno_module() -> PyVal {
    make_module(
        "errno",
        vec![
            ("EPERM".to_owned(), py_int_val(1)),
            ("ENOENT".to_owned(), py_int_val(2)),
            ("EINTR".to_owned(), py_int_val(4)),
            ("EIO".to_owned(), py_int_val(5)),
            ("EAGAIN".to_owned(), py_int_val(11)),
            ("EACCES".to_owned(), py_int_val(13)),
            ("EEXIST".to_owned(), py_int_val(17)),
            ("EISDIR".to_owned(), py_int_val(21)),
            ("EINVAL".to_owned(), py_int_val(22)),
            ("EPIPE".to_owned(), py_int_val(32)),
        ],
    )
}

pub(crate) fn build_platform_module() -> PyVal {
    make_module(
        "platform",
        vec![
            (
                "system".to_owned(),
                make_fn("system", |_, _| py_str_val("Linux")),
            ),
            (
                "machine".to_owned(),
                make_fn("machine", |_, _| py_str_val(std::env::consts::ARCH)),
            ),
            (
                "python_version".to_owned(),
                make_fn("python_version", |_, _| py_str_val("3.14.0")),
            ),
            (
                "python_implementation".to_owned(),
                make_fn("python_implementation", |_, _| py_str_val("pyc")),
            ),
        ],
    )
}

pub(crate) fn build_argparse_module() -> PyVal {
    let parser_ctor = make_fn("ArgumentParser", |_, _| {
        #[derive(Clone)]
        struct ArgSpec {
            flag: String,
            dest: String,
            default: PyVal,
            is_flag: bool,
        }
        let specs: Arc<Mutex<Vec<ArgSpec>>> = Arc::new(Mutex::new(Vec::new()));

        let s1 = Arc::clone(&specs);
        let add_arg = make_fn("add_argument", move |args, kw| {
            let flag = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let dest = kw_get(kw, "dest").map_or_else(
                || flag.trim_start_matches('-').replace('-', "_"),
                fmt::py_str,
            );
            let action = kw_get(kw, "action").map(fmt::py_str);
            let is_flag = matches!(action.as_deref(), Some("store_true" | "store_false"));
            let default = kw_get(kw, "default").unwrap_or_else(|| {
                if action.as_deref() == Some("store_true") {
                    PyVal::FALSE
                } else if action.as_deref() == Some("store_false") {
                    PyVal::TRUE
                } else {
                    PyVal::NONE
                }
            });
            if let Ok(mut g) = s1.lock() {
                g.push(ArgSpec {
                    flag,
                    dest,
                    default,
                    is_flag,
                });
            }
            PyVal::NONE
        });

        let s2 = Arc::clone(&specs);
        let parse_args = make_fn("parse_args", move |args, _| {
            let argv: Vec<String> = if let Some(&a) = args.first()
                && !a.is_none()
            {
                collect_seq(a).into_iter().map(fmt::py_str).collect()
            } else {
                std::env::args().skip(1).collect()
            };
            let specs_snap = s2.lock().map_or_else(|_| Vec::new(), |g| g.clone());
            let mut ns: Vec<(String, PyVal)> = specs_snap
                .iter()
                .map(|sp| (sp.dest.clone(), sp.default))
                .collect();
            let mut pos_idx = 0usize;
            let mut i = 0usize;
            while i < argv.len() {
                let tok = &argv[i];
                if tok.starts_with('-') {
                    if let Some(sp) = specs_snap.iter().find(|x| x.flag == *tok) {
                        if sp.is_flag {
                            if let Some((_, slot)) = ns.iter_mut().find(|(k, _)| k == &sp.dest) {
                                *slot = PyVal::TRUE;
                            }
                            i += 1;
                        } else if let Some(val_s) = argv.get(i + 1) {
                            if let Some((_, slot)) = ns.iter_mut().find(|(k, _)| k == &sp.dest) {
                                *slot = py_str_val(val_s.clone());
                            }
                            i += 2;
                        } else {
                            i += 1;
                        }
                    } else {
                        i += 1;
                    }
                } else {
                    if let Some(sp) = specs_snap
                        .iter()
                        .filter(|x| !x.flag.starts_with('-'))
                        .nth(pos_idx)
                    {
                        if let Some((_, slot)) = ns.iter_mut().find(|(k, _)| k == &sp.dest) {
                            *slot = py_str_val(tok.clone());
                        }
                        pos_idx += 1;
                    }
                    i += 1;
                }
            }
            make_native_obj("Namespace", ns)
        });

        make_native_obj(
            "ArgumentParser",
            vec![
                ("add_argument".to_owned(), add_arg),
                ("parse_args".to_owned(), parse_args),
            ],
        )
    });
    make_module("argparse", vec![("ArgumentParser".to_owned(), parser_ctor)])
}

pub(crate) fn build_unittest_module() -> PyVal {
    let obj_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::Object)
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    let tc_dict = crate::py_dict_val(vec![
        (
            py_str_val("assertEqual"),
            make_fn("assertEqual", |a, _| {
                if a.len() >= 2 && !ops::py_eq(a[0], a[1]) {
                    return raise_exc(
                        "AssertionError",
                        format!("{} != {}", fmt::py_repr(a[0]), fmt::py_repr(a[1])),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertNotEqual"),
            make_fn("assertNotEqual", |a, _| {
                if a.len() >= 2 && ops::py_eq(a[0], a[1]) {
                    return raise_exc(
                        "AssertionError",
                        format!("{} == {}", fmt::py_repr(a[0]), fmt::py_repr(a[1])),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertTrue"),
            make_fn("assertTrue", |a, _| {
                if !a.is_empty() && !ops::py_truthy(a[0]) {
                    return raise_exc("AssertionError", "False is not true");
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertFalse"),
            make_fn("assertFalse", |a, _| {
                if !a.is_empty() && ops::py_truthy(a[0]) {
                    return raise_exc("AssertionError", "True is not false");
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertIn"),
            make_fn("assertIn", |a, _| {
                if a.len() >= 2 && !ops::py_contains(a[0], a[1]) {
                    return raise_exc(
                        "AssertionError",
                        format!("{} not found in {}", fmt::py_repr(a[0]), fmt::py_repr(a[1])),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertNotIn"),
            make_fn("assertNotIn", |a, _| {
                if a.len() >= 2 && ops::py_contains(a[0], a[1]) {
                    return raise_exc(
                        "AssertionError",
                        format!(
                            "{} unexpectedly found in {}",
                            fmt::py_repr(a[0]),
                            fmt::py_repr(a[1])
                        ),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertIs"),
            make_fn("assertIs", |a, _| {
                if a.len() >= 2 && a[0] != a[1] {
                    return raise_exc(
                        "AssertionError",
                        format!("{} is not {}", fmt::py_repr(a[0]), fmt::py_repr(a[1])),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertIsNot"),
            make_fn("assertIsNot", |a, _| {
                if a.len() >= 2 && a[0] == a[1] {
                    return raise_exc(
                        "AssertionError",
                        format!("unexpectedly identical: {}", fmt::py_repr(a[0])),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertIsNone"),
            make_fn("assertIsNone", |a, _| {
                if !a.is_empty() && !a[0].is_none() {
                    return raise_exc(
                        "AssertionError",
                        format!("{} is not None", fmt::py_repr(a[0])),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertIsNotNone"),
            make_fn("assertIsNotNone", |a, _| {
                if !a.is_empty() && a[0].is_none() {
                    return raise_exc("AssertionError", "unexpectedly None");
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertAlmostEqual"),
            make_fn("assertAlmostEqual", |a, kw| {
                if a.len() >= 2
                    && let (Some(x), Some(y)) = (as_f64(a[0]), as_f64(a[1]))
                {
                    let places = a
                        .get(2)
                        .copied()
                        .or_else(|| kw_get(kw, "places"))
                        .and_then(as_i64)
                        .unwrap_or(7)
                        .clamp(0, 15) as i32;
                    let tol = 0.5 * 10.0_f64.powi(-places);
                    if (x - y).abs() >= tol {
                        return raise_exc(
                            "AssertionError",
                            format!("{x} != {y} within {places} places"),
                        );
                    }
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("assertRaises"),
            make_fn("assertRaises", |a, _| {
                let expected = a.first().copied().unwrap_or(PyVal::NONE);
                let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
                let sr_enter = Arc::clone(&self_ref);
                let enter_fn = make_fn("__enter__", move |_, _| {
                    sr_enter.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                });
                let sr_exit = Arc::clone(&self_ref);
                let exit_fn = make_fn("__exit__", move |eargs, _| {
                    let exc_type = eargs.first().copied().unwrap_or(PyVal::NONE);
                    let exc_val = eargs.get(1).copied().unwrap_or(PyVal::NONE);
                    if exc_type.is_none() {
                        return raise_exc(
                            "AssertionError",
                            format!("{} not raised", fmt::py_repr(expected)),
                        );
                    }
                    let matched = ops::exc_matches(exc_val, expected)
                        || pyc_rt::heap::is_subclass_arena(exc_type, expected);
                    if matched {
                        if let Some(ctx) = sr_exit.lock().ok().and_then(|g| *g) {
                            ops::py_setattr(ctx, "exception", exc_val);
                        }
                        PyVal::TRUE
                    } else {
                        PyVal::FALSE
                    }
                });
                let ctx = make_native_obj(
                    "_AssertRaisesContext",
                    vec![
                        ("exception".to_owned(), PyVal::NONE),
                        ("__enter__".to_owned(), enter_fn),
                        ("__exit__".to_owned(), exit_fn),
                    ],
                );
                if let Ok(mut g) = self_ref.lock() {
                    *g = Some(ctx);
                }
                ctx
            }),
        ),
    ]);
    let tc_cls = pyc_rt::object_model::build_class("TestCase", &[obj_cls], tc_dict, &[]);
    make_module("unittest", vec![("TestCase".to_owned(), tc_cls)])
}
