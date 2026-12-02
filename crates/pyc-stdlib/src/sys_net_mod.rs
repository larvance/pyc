//! `socket`, `subprocess`, `errno`, `platform`, `argparse`, and `unittest`.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, UdpSocket};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, with_rt};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_f64, as_i64, collect_seq, extract_payload, kw_get, make_fn, make_module,
    make_native_obj, make_native_obj_with, py_bytes_val, py_int_val, py_io_err, py_str_val,
    py_tuple_val, raise_exc,
};

// =========================================================================
// socket (TCP, UDP & Unix socketpair real OS sockets)
// =========================================================================

const AF_UNIX: i64 = 1;
const AF_INET: i64 = 2;
const AF_INET6: i64 = 10;
const SOCK_STREAM: i64 = 1;
const SOCK_DGRAM: i64 = 2;
const SOL_SOCKET: i64 = 1;
const SO_REUSEADDR: i64 = 2;
const SO_KEEPALIVE: i64 = 9;
const SO_REUSEPORT: i64 = 15;
const IPPROTO_TCP: i64 = 6;
const TCP_NODELAY: i64 = 1;
const SHUT_RD: i64 = 0;
const SHUT_WR: i64 = 1;
const SHUT_RDWR: i64 = 2;

pub(crate) enum SockInner {
    Unbound {
        sock_type: i64,
        nonblocking: bool,
        timeout: Option<Duration>,
    },
    TcpListener(TcpListener),
    TcpStream(TcpStream),
    Udp(UdpSocket),
    #[cfg(unix)]
    UnixStream(UnixStream),
    Closed,
}

impl SockInner {
    #[cfg(unix)]
    pub(crate) fn raw_fd(&self) -> Option<i32> {
        match self {
            Self::TcpListener(l) => Some(l.as_raw_fd()),
            Self::TcpStream(s) => Some(s.as_raw_fd()),
            Self::Udp(u) => Some(u.as_raw_fd()),
            Self::UnixStream(u) => Some(u.as_raw_fd()),
            Self::Unbound { .. } | Self::Closed => None,
        }
    }

    pub(crate) fn set_nonblocking(&mut self, nb: bool) -> std::io::Result<()> {
        match self {
            Self::Unbound { nonblocking, .. } => {
                *nonblocking = nb;
                Ok(())
            }
            Self::TcpListener(l) => l.set_nonblocking(nb),
            Self::TcpStream(s) => s.set_nonblocking(nb),
            Self::Udp(u) => u.set_nonblocking(nb),
            #[cfg(unix)]
            Self::UnixStream(u) => u.set_nonblocking(nb),
            Self::Closed => Err(std::io::Error::other("socket is closed")),
        }
    }
}

pub(crate) struct SocketHandle(pub(crate) Arc<Mutex<SockInner>>);

pub(crate) fn extract_socket_handle(v: PyVal) -> Option<Arc<Mutex<SockInner>>> {
    extract_payload::<SocketHandle>(v).map(|h| Arc::clone(&h.0))
}

pub(crate) fn wrap_tcp_stream(s: TcpStream) -> PyVal {
    wrap_socket(SockInner::TcpStream(s))
}

pub(crate) fn wrap_tcp_listener(l: TcpListener) -> PyVal {
    wrap_socket(SockInner::TcpListener(l))
}

pub(crate) fn sock_io_err(e: &std::io::Error) -> PyVal {
    if e.kind() == std::io::ErrorKind::WouldBlock {
        return raise_exc("BlockingIOError", e.to_string());
    }
    py_io_err(e)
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
    let blocking_flag = Arc::new(Mutex::new(true));
    let timeout_val = Arc::new(Mutex::new(None::<f64>));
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
        let (stype, nb, tmo) = match *g {
            SockInner::Unbound {
                sock_type,
                nonblocking,
                timeout,
            } => (sock_type, nonblocking, timeout),
            _ => return raise_exc("OSError", "socket already bound"),
        };
        if stype == SOCK_DGRAM {
            match UdpSocket::bind((host.as_str(), port)) {
                Ok(u) => {
                    let _ = u.set_nonblocking(nb);
                    let _ = u.set_read_timeout(tmo);
                    let _ = u.set_write_timeout(tmo);
                    *g = SockInner::Udp(u);
                }
                Err(e) => return sock_io_err(&e),
            }
        } else {
            match TcpListener::bind((host.as_str(), port)) {
                Ok(l) => {
                    let _ = l.set_nonblocking(nb);
                    *g = SockInner::TcpListener(l);
                }
                Err(e) => return sock_io_err(&e),
            }
        }
        PyVal::NONE
    });

    let listen_fn = make_fn("listen", |_, _| PyVal::NONE);

    let s = Arc::clone(&st);
    let accept_fn = make_fn("accept", move |_, _| {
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
            Err(e) => sock_io_err(&e),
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
        let (nb, tmo) = s
            .lock()
            .ok()
            .map(|g| match *g {
                SockInner::Unbound {
                    nonblocking,
                    timeout,
                    ..
                } => (nonblocking, timeout),
                _ => (false, None),
            })
            .unwrap_or((false, None));
        match TcpStream::connect((host.as_str(), port)) {
            Ok(stream) => {
                let _ = stream.set_nonblocking(nb);
                let _ = stream.set_read_timeout(tmo);
                let _ = stream.set_write_timeout(tmo);
                if let Ok(mut g) = s.lock() {
                    *g = SockInner::TcpStream(stream);
                }
                PyVal::NONE
            }
            Err(e) => sock_io_err(&e),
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
                Err(e) => sock_io_err(&e),
            },
            #[cfg(unix)]
            SockInner::UnixStream(stream) => match stream.write(&data) {
                Ok(n) => py_int_val(n as i64),
                Err(e) => sock_io_err(&e),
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
                Err(e) => sock_io_err(&e),
            },
            #[cfg(unix)]
            SockInner::UnixStream(stream) => match stream.write_all(&data) {
                Ok(()) => PyVal::NONE,
                Err(e) => sock_io_err(&e),
            },
            _ => raise_exc("OSError", "socket is not connected"),
        }
    });

    let s = Arc::clone(&st);
    let recv_fn = make_fn("recv", move |args, _| {
        let bufsize = args.first().and_then(|&v| as_i64(v)).unwrap_or(4096).max(1) as usize;
        enum RecvTarget {
            Tcp(TcpStream),
            #[cfg(unix)]
            Unix(UnixStream),
            Udp(UdpSocket),
        }
        let target = {
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "socket lock poisoned");
            };
            match &*g {
                SockInner::TcpStream(st) => st.try_clone().map(RecvTarget::Tcp),
                #[cfg(unix)]
                SockInner::UnixStream(st) => st.try_clone().map(RecvTarget::Unix),
                SockInner::Udp(u) => u.try_clone().map(RecvTarget::Udp),
                _ => return raise_exc("OSError", "socket is not connected"),
            }
        };
        let mut buf = vec![0u8; bufsize];
        let res = match target {
            Ok(RecvTarget::Tcp(mut st)) => st.read(&mut buf),
            #[cfg(unix)]
            Ok(RecvTarget::Unix(mut st)) => st.read(&mut buf),
            Ok(RecvTarget::Udp(u)) => u.recv(&mut buf),
            Err(e) => return sock_io_err(&e),
        };
        match res {
            Ok(n) => {
                buf.truncate(n);
                py_bytes_val(buf)
            }
            Err(e) => sock_io_err(&e),
        }
    });

    let s = Arc::clone(&st);
    let sendto_fn = make_fn("sendto", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let Some(&addr) = args.get(1) else {
            return raise_exc("TypeError", "sendto() requires address");
        };
        let (host, port) = match parse_sockaddr(addr) {
            Ok(p) => p,
            Err(e) => return raise_exc("TypeError", e),
        };
        let Ok(g) = s.lock() else {
            return raise_exc("RuntimeError", "socket lock poisoned");
        };
        match &*g {
            SockInner::Udp(u) => match u.send_to(&data, (host.as_str(), port)) {
                Ok(n) => py_int_val(n as i64),
                Err(e) => sock_io_err(&e),
            },
            _ => raise_exc("OSError", "sendto() requires a UDP socket"),
        }
    });

    let s = Arc::clone(&st);
    let recvfrom_fn = make_fn("recvfrom", move |args, _| {
        let bufsize = args.first().and_then(|&v| as_i64(v)).unwrap_or(4096).max(1) as usize;
        let udp = {
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "socket lock poisoned");
            };
            match &*g {
                SockInner::Udp(u) => u.try_clone(),
                _ => return raise_exc("OSError", "recvfrom() requires a UDP socket"),
            }
        };
        let mut buf = vec![0u8; bufsize];
        match udp.and_then(|u| u.recv_from(&mut buf)) {
            Ok((n, addr)) => {
                buf.truncate(n);
                py_tuple_val(vec![
                    py_bytes_val(buf),
                    py_tuple_val(vec![
                        py_str_val(addr.ip().to_string()),
                        py_int_val(i64::from(addr.port())),
                    ]),
                ])
            }
            Err(e) => sock_io_err(&e),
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
            Err(e) => sock_io_err(&e),
        }
    });

    let s = Arc::clone(&st);
    let getpeername_fn = make_fn("getpeername", move |_, _| {
        let Ok(g) = s.lock() else {
            return raise_exc("RuntimeError", "socket lock poisoned");
        };
        let res = match &*g {
            SockInner::TcpStream(st) => st.peer_addr(),
            SockInner::Udp(u) => u.peer_addr(),
            _ => return raise_exc("OSError", "socket is not connected"),
        };
        match res {
            Ok(a) => py_tuple_val(vec![
                py_str_val(a.ip().to_string()),
                py_int_val(i64::from(a.port())),
            ]),
            Err(e) => sock_io_err(&e),
        }
    });

    let s = Arc::clone(&st);
    let fileno_fn = make_fn("fileno", move |_, _| {
        let Ok(g) = s.lock() else {
            return py_int_val(-1);
        };
        #[cfg(unix)]
        {
            py_int_val(i64::from(g.raw_fd().unwrap_or(-1)))
        }
        #[cfg(not(unix))]
        {
            let _ = &*g;
            py_int_val(-1)
        }
    });

    let s = Arc::clone(&st);
    let bf = Arc::clone(&blocking_flag);
    let tv = Arc::clone(&timeout_val);
    let setblocking_fn = make_fn("setblocking", move |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "setblocking() takes exactly 1 argument");
        };
        let blocking = ops::py_truthy(v);
        if let Ok(mut b) = bf.lock() {
            *b = blocking;
        }
        if let Ok(mut t) = tv.lock() {
            *t = if blocking { None } else { Some(0.0) };
        }
        if let Ok(mut g) = s.lock()
            && let Err(e) = g.set_nonblocking(!blocking)
        {
            return sock_io_err(&e);
        }
        PyVal::NONE
    });

    let bf = Arc::clone(&blocking_flag);
    let getblocking_fn = make_fn("getblocking", move |_, _| {
        PyVal::from_bool(bf.lock().ok().map(|b| *b).unwrap_or(true))
    });

    let s = Arc::clone(&st);
    let bf = Arc::clone(&blocking_flag);
    let tv = Arc::clone(&timeout_val);
    let settimeout_fn = make_fn("settimeout", move |args, _| {
        let secs_opt = args
            .first()
            .filter(|v| !v.is_none())
            .and_then(|&v| as_f64(v));
        if let Ok(mut t) = tv.lock() {
            *t = secs_opt;
        }
        if let Some(secs) = secs_opt
            && secs == 0.0
        {
            if let Ok(mut b) = bf.lock() {
                *b = false;
            }
            if let Ok(mut g) = s.lock() {
                let _ = g.set_nonblocking(true);
            }
            return PyVal::NONE;
        }
        if let Ok(mut b) = bf.lock() {
            *b = true;
        }
        let dur = secs_opt.map(|secs| Duration::from_secs_f64(secs.max(0.0)));
        if let Ok(mut g) = s.lock() {
            let _ = g.set_nonblocking(false);
            match &mut *g {
                SockInner::Unbound { timeout, .. } => *timeout = dur,
                SockInner::TcpStream(stream) => {
                    let _ = stream.set_read_timeout(dur);
                    let _ = stream.set_write_timeout(dur);
                }
                SockInner::Udp(u) => {
                    let _ = u.set_read_timeout(dur);
                    let _ = u.set_write_timeout(dur);
                }
                #[cfg(unix)]
                SockInner::UnixStream(u) => {
                    let _ = u.set_read_timeout(dur);
                    let _ = u.set_write_timeout(dur);
                }
                _ => {}
            }
        }
        PyVal::NONE
    });

    let tv = Arc::clone(&timeout_val);
    let gettimeout_fn = make_fn("gettimeout", move |_, _| {
        match tv.lock().ok().and_then(|t| *t) {
            Some(secs) => PyVal::from_float(secs),
            None => PyVal::NONE,
        }
    });

    let s = Arc::clone(&st);
    let setsockopt_fn = make_fn("setsockopt", move |args, _| {
        if args.len() >= 3 {
            let level = as_i64(args[0]).unwrap_or(0);
            let opt = as_i64(args[1]).unwrap_or(0);
            let val = as_i64(args[2]).unwrap_or(0);
            if level == IPPROTO_TCP
                && opt == TCP_NODELAY
                && let Ok(g) = s.lock()
                && let SockInner::TcpStream(stream) = &*g
            {
                let _ = stream.set_nodelay(val != 0);
            }
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let shutdown_fn = make_fn("shutdown", move |args, _| {
        let how = args.first().and_then(|&v| as_i64(v)).unwrap_or(SHUT_RDWR);
        let mode = match how {
            SHUT_RD => Shutdown::Read,
            SHUT_WR => Shutdown::Write,
            _ => Shutdown::Both,
        };
        let Ok(g) = s.lock() else {
            return raise_exc("RuntimeError", "socket lock poisoned");
        };
        let res = match &*g {
            SockInner::TcpStream(st) => st.shutdown(mode),
            #[cfg(unix)]
            SockInner::UnixStream(st) => st.shutdown(mode),
            _ => return PyVal::NONE,
        };
        if let Err(e) = res {
            return sock_io_err(&e);
        }
        PyVal::NONE
    });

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

    let obj = make_native_obj_with(
        "socket",
        vec![
            ("bind".to_owned(), bind_fn),
            ("listen".to_owned(), listen_fn),
            ("accept".to_owned(), accept_fn),
            ("connect".to_owned(), connect_fn),
            ("send".to_owned(), send_fn),
            ("sendall".to_owned(), sendall_fn),
            ("recv".to_owned(), recv_fn),
            ("sendto".to_owned(), sendto_fn),
            ("recvfrom".to_owned(), recvfrom_fn),
            ("getsockname".to_owned(), getsockname_fn),
            ("getpeername".to_owned(), getpeername_fn),
            ("fileno".to_owned(), fileno_fn),
            ("setblocking".to_owned(), setblocking_fn),
            ("getblocking".to_owned(), getblocking_fn),
            ("settimeout".to_owned(), settimeout_fn),
            ("gettimeout".to_owned(), gettimeout_fn),
            ("setsockopt".to_owned(), setsockopt_fn),
            ("shutdown".to_owned(), shutdown_fn),
            ("close".to_owned(), close_fn),
            ("__enter__".to_owned(), enter_fn),
            ("__exit__".to_owned(), exit_fn),
        ],
        SocketHandle(st),
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

pub(crate) fn build_socket_module(name: &str) -> PyVal {
    let socket_ctor = make_fn("socket", |args, _| {
        let sock_type = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(SOCK_STREAM);
        wrap_socket(SockInner::Unbound {
            sock_type,
            nonblocking: false,
            timeout: None,
        })
    });
    let create_conn = make_fn("create_connection", |args, kw| {
        let Some(&addr) = args.first() else {
            return raise_exc("TypeError", "create_connection() requires address");
        };
        let (host, port) = match parse_sockaddr(addr) {
            Ok(p) => p,
            Err(e) => return raise_exc("TypeError", e),
        };
        let timeout_opt = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "timeout"))
            .filter(|v| !v.is_none())
            .and_then(as_f64);
        match TcpStream::connect((host.as_str(), port)) {
            Ok(s) => {
                if let Some(secs) = timeout_opt {
                    let dur = Some(Duration::from_secs_f64(secs.max(0.0)));
                    let _ = s.set_read_timeout(dur);
                    let _ = s.set_write_timeout(dur);
                }
                wrap_socket(SockInner::TcpStream(s))
            }
            Err(e) => sock_io_err(&e),
        }
    });
    let socketpair_fn = make_fn("socketpair", |_args, _| {
        #[cfg(unix)]
        {
            match UnixStream::pair() {
                Ok((a, b)) => py_tuple_val(vec![
                    wrap_socket(SockInner::UnixStream(a)),
                    wrap_socket(SockInner::UnixStream(b)),
                ]),
                Err(e) => sock_io_err(&e),
            }
        }
        #[cfg(not(unix))]
        {
            raise_exc("OSError", "socketpair() not supported on this platform")
        }
    });
    let err_cls = with_rt(|rt| {
        rt.exc_classes
            .get("OSError")
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    let tmo_cls = with_rt(|rt| {
        rt.exc_classes
            .get("TimeoutError")
            .copied()
            .unwrap_or(err_cls)
    });
    make_module(
        name,
        vec![
            ("AF_UNIX".to_owned(), py_int_val(AF_UNIX)),
            ("AF_INET".to_owned(), py_int_val(AF_INET)),
            ("AF_INET6".to_owned(), py_int_val(AF_INET6)),
            ("SOCK_STREAM".to_owned(), py_int_val(SOCK_STREAM)),
            ("SOCK_DGRAM".to_owned(), py_int_val(SOCK_DGRAM)),
            ("SOL_SOCKET".to_owned(), py_int_val(SOL_SOCKET)),
            ("SO_REUSEADDR".to_owned(), py_int_val(SO_REUSEADDR)),
            ("SO_KEEPALIVE".to_owned(), py_int_val(SO_KEEPALIVE)),
            ("SO_REUSEPORT".to_owned(), py_int_val(SO_REUSEPORT)),
            ("IPPROTO_TCP".to_owned(), py_int_val(IPPROTO_TCP)),
            ("TCP_NODELAY".to_owned(), py_int_val(TCP_NODELAY)),
            ("SHUT_RD".to_owned(), py_int_val(SHUT_RD)),
            ("SHUT_WR".to_owned(), py_int_val(SHUT_WR)),
            ("SHUT_RDWR".to_owned(), py_int_val(SHUT_RDWR)),
            ("error".to_owned(), err_cls),
            ("timeout".to_owned(), tmo_cls),
            ("socket".to_owned(), socket_ctor),
            ("create_connection".to_owned(), create_conn),
            ("socketpair".to_owned(), socketpair_fn),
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
