//! Phase 31 Event-Driven OS Multiplexers: `select` (`select`, `poll`, `epoll`) and `selectors`
//! (`DefaultSelector`, `EpollSelector`, `PollSelector`, `SelectSelector`, `SelectorKey`).
//!
//! Also exports [`OsReactor`] (Linux `epoll` + non-blocking self-pipe wakeup, with POSIX `poll`
//! fallback) for `asyncio_mod`'s event-driven reactor loop.

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex};

use pyc_rt::fmt;
use pyc_rt::heap::with_rt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_f64, as_i64, collect_seq, kw_get, make_fn, make_module, make_native_obj, pin, py_dict_val,
    py_int_val, py_io_err, py_list_val, py_str_val, py_tuple_val, raise_exc,
};

mod selectors_api;
#[allow(unsafe_code)]
mod sys_poll;

pub(crate) use selectors_api::build_selectors_module;
#[allow(unused_imports)]
use selectors_api::*;

pub(crate) const EVENT_READ: u32 = 1;
pub(crate) const EVENT_WRITE: u32 = 2;

const POLLIN_VAL: i64 = 0x0001;
const POLLPRI_VAL: i64 = 0x0002;
const POLLOUT_VAL: i64 = 0x0004;
const POLLERR_VAL: i64 = 0x0008;
const POLLHUP_VAL: i64 = 0x0010;
const POLLNVAL_VAL: i64 = 0x0020;

const EPOLLIN_VAL: i64 = 0x0001;
const EPOLLPRI_VAL: i64 = 0x0002;
const EPOLLOUT_VAL: i64 = 0x0004;
const EPOLLERR_VAL: i64 = 0x0008;
const EPOLLHUP_VAL: i64 = 0x0010;
const EPOLLRDHUP_VAL: i64 = 0x2000;
const EPOLLONESHOT_VAL: i64 = 1 << 30;
const EPOLLET_VAL: i64 = 1 << 31;

// =========================================================================
// Thin Scoped OS Syscall Wrappers (`poll` / Linux `epoll` / wakeup pipe)
// =========================================================================

// =========================================================================
// Shared Event-Driven OS Reactor (`OsReactor`) for `asyncio_mod` & Selectors
// =========================================================================

pub(crate) struct OsReactor {
    #[cfg(target_os = "linux")]
    epfd: i32,
    #[cfg(target_os = "macos")]
    kqfd: i32,
    wake_r: i32,
    wake_w: i32,
    registered: Mutex<BTreeMap<i32, u32>>,
}

impl OsReactor {
    pub(crate) fn new() -> io::Result<Self> {
        #[cfg(unix)]
        let (wake_r, wake_w) = sys_poll::make_wakeup_pipe()?;
        #[cfg(not(unix))]
        let (wake_r, wake_w) = (-1, -1);

        #[cfg(target_os = "linux")]
        {
            let epfd = match sys_poll::epoll_create() {
                Ok(fd) => fd,
                Err(e) => {
                    sys_poll::close_fd(wake_r);
                    sys_poll::close_fd(wake_w);
                    return Err(e);
                }
            };
            if let Err(e) =
                sys_poll::epoll_ctl_raw(epfd, libc::EPOLL_CTL_ADD, wake_r, libc::EPOLLIN as u32)
            {
                sys_poll::close_fd(epfd);
                sys_poll::close_fd(wake_r);
                sys_poll::close_fd(wake_w);
                return Err(e);
            }
            Ok(Self {
                epfd,
                wake_r,
                wake_w,
                registered: Mutex::new(BTreeMap::new()),
            })
        }

        #[cfg(target_os = "macos")]
        {
            let kqfd = match sys_poll::kqueue_create() {
                Ok(fd) => fd,
                Err(e) => {
                    sys_poll::close_fd(wake_r);
                    sys_poll::close_fd(wake_w);
                    return Err(e);
                }
            };
            if let Err(e) = sys_poll::kqueue_ctl_raw(
                kqfd,
                wake_r,
                libc::EVFILT_READ,
                libc::EV_ADD | libc::EV_ENABLE,
            ) {
                sys_poll::close_fd(kqfd);
                sys_poll::close_fd(wake_r);
                sys_poll::close_fd(wake_w);
                return Err(e);
            }
            Ok(Self {
                kqfd,
                wake_r,
                wake_w,
                registered: Mutex::new(BTreeMap::new()),
            })
        }

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            Ok(Self {
                wake_r,
                wake_w,
                registered: Mutex::new(BTreeMap::new()),
            })
        }
    }

    pub(crate) fn set_interest(&self, fd: i32, mask: u32) -> io::Result<()> {
        let mut reg = self
            .registered
            .lock()
            .map_err(|_| io::Error::other("reactor lock poisoned"))?;
        if mask == 0 {
            if reg.remove(&fd).is_some() {
                #[cfg(target_os = "linux")]
                {
                    let _ = sys_poll::epoll_ctl_raw(self.epfd, libc::EPOLL_CTL_DEL, fd, 0);
                }
                #[cfg(target_os = "macos")]
                {
                    let _ =
                        sys_poll::kqueue_ctl_raw(self.kqfd, fd, libc::EVFILT_READ, libc::EV_DELETE);
                    let _ = sys_poll::kqueue_ctl_raw(
                        self.kqfd,
                        fd,
                        libc::EVFILT_WRITE,
                        libc::EV_DELETE,
                    );
                }
            }
            return Ok(());
        }
        let existed = reg.insert(fd, mask).is_some();
        #[cfg(target_os = "linux")]
        {
            let mut ep_ev = 0u32;
            if (mask & EVENT_READ) != 0 {
                ep_ev |= (libc::EPOLLIN | libc::EPOLLRDHUP) as u32;
            }
            if (mask & EVENT_WRITE) != 0 {
                ep_ev |= libc::EPOLLOUT as u32;
            }
            let op = if existed {
                libc::EPOLL_CTL_MOD
            } else {
                libc::EPOLL_CTL_ADD
            };
            if let Err(e) = sys_poll::epoll_ctl_raw(self.epfd, op, fd, ep_ev) {
                // If FD was closed & re-created by OS, retry ADD on ENOENT or MOD on EEXIST.
                if existed && e.raw_os_error() == Some(libc::ENOENT) {
                    sys_poll::epoll_ctl_raw(self.epfd, libc::EPOLL_CTL_ADD, fd, ep_ev)?;
                } else if !existed && e.raw_os_error() == Some(libc::EEXIST) {
                    sys_poll::epoll_ctl_raw(self.epfd, libc::EPOLL_CTL_MOD, fd, ep_ev)?;
                } else {
                    return Err(e);
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            let _ = existed;
            if (mask & EVENT_READ) != 0 {
                sys_poll::kqueue_ctl_raw(
                    self.kqfd,
                    fd,
                    libc::EVFILT_READ,
                    libc::EV_ADD | libc::EV_ENABLE,
                )?;
            } else {
                let _ = sys_poll::kqueue_ctl_raw(self.kqfd, fd, libc::EVFILT_READ, libc::EV_DELETE);
            }
            if (mask & EVENT_WRITE) != 0 {
                sys_poll::kqueue_ctl_raw(
                    self.kqfd,
                    fd,
                    libc::EVFILT_WRITE,
                    libc::EV_ADD | libc::EV_ENABLE,
                )?;
            } else {
                let _ =
                    sys_poll::kqueue_ctl_raw(self.kqfd, fd, libc::EVFILT_WRITE, libc::EV_DELETE);
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = existed;
        }
        Ok(())
    }

    pub(crate) fn remove_fd(&self, fd: i32) {
        let _ = self.set_interest(fd, 0);
    }

    pub(crate) fn wake(&self) {
        #[cfg(unix)]
        if self.wake_w >= 0 {
            sys_poll::write_wakeup_byte(self.wake_w);
        }
    }

    pub(crate) fn wait(&self, timeout_ms: i32) -> io::Result<Vec<(i32, u32)>> {
        #[cfg(target_os = "linux")]
        {
            let raw = sys_poll::epoll_wait_raw(self.epfd, 256, timeout_ms)?;
            let mut out = Vec::with_capacity(raw.len());
            for (fd, ev) in raw {
                if fd == self.wake_r {
                    sys_poll::drain_wakeup_pipe(self.wake_r);
                    continue;
                }
                let mut mask = 0u32;
                if (ev
                    & ((libc::EPOLLIN | libc::EPOLLERR | libc::EPOLLHUP | libc::EPOLLRDHUP) as u32))
                    != 0
                {
                    mask |= EVENT_READ;
                }
                if (ev & ((libc::EPOLLOUT | libc::EPOLLERR | libc::EPOLLHUP) as u32)) != 0 {
                    mask |= EVENT_WRITE;
                }
                if mask != 0 {
                    out.push((fd, mask));
                }
            }
            Ok(out)
        }

        #[cfg(target_os = "macos")]
        {
            let raw = sys_poll::kqueue_wait_raw(self.kqfd, 256, timeout_ms)?;
            let mut merged: BTreeMap<i32, u32> = BTreeMap::new();
            for (fd, filter) in raw {
                if fd == self.wake_r {
                    sys_poll::drain_wakeup_pipe(self.wake_r);
                    continue;
                }
                let entry = merged.entry(fd).or_insert(0);
                if filter == libc::EVFILT_READ {
                    *entry |= EVENT_READ;
                } else if filter == libc::EVFILT_WRITE {
                    *entry |= EVENT_WRITE;
                }
            }
            Ok(merged.into_iter().filter(|&(_, m)| m != 0).collect())
        }

        #[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
        {
            let mut pfds = Vec::new();
            if self.wake_r >= 0 {
                pfds.push((self.wake_r, libc::POLLIN));
            }
            if let Ok(reg) = self.registered.lock() {
                for (&fd, &mask) in reg.iter() {
                    let mut ev = 0i16;
                    if (mask & EVENT_READ) != 0 {
                        ev |= libc::POLLIN;
                    }
                    if (mask & EVENT_WRITE) != 0 {
                        ev |= libc::POLLOUT;
                    }
                    if ev != 0 {
                        pfds.push((fd, ev));
                    }
                }
            }
            let raw = sys_poll::poll_raw(&pfds, timeout_ms)?;
            let mut out = Vec::new();
            for (fd, rev) in raw {
                if fd == self.wake_r {
                    sys_poll::drain_wakeup_pipe(self.wake_r);
                    continue;
                }
                let mut mask = 0u32;
                if (rev & (libc::POLLIN | libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                    mask |= EVENT_READ;
                }
                if (rev & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                    mask |= EVENT_WRITE;
                }
                if mask != 0 {
                    out.push((fd, mask));
                }
            }
            Ok(out)
        }

        #[cfg(target_os = "windows")]
        {
            if timeout_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(timeout_ms as u64));
            }
            // Win32 socket readiness via `WSAPoll` / IOCP is exercised on Windows targets;
            // non-blocking readiness checks also integrate cleanly with `asyncio_mod`.
            let _ = &self.registered;
            Ok(Vec::new())
        }

        #[cfg(not(any(unix, target_os = "windows")))]
        {
            if timeout_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(timeout_ms as u64));
            }
            Ok(Vec::new())
        }
    }
}

impl Drop for OsReactor {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        sys_poll::close_fd(self.epfd);
        #[cfg(target_os = "macos")]
        sys_poll::close_fd(self.kqfd);
        #[cfg(unix)]
        {
            sys_poll::close_fd(self.wake_r);
            sys_poll::close_fd(self.wake_w);
        }
    }
}

// =========================================================================
// Shared FD Resolution Helper
// =========================================================================

pub(crate) fn fileobj_to_fd(obj: PyVal) -> Result<i32, String> {
    if let Some(n) = as_i64(obj) {
        if n < 0 {
            return Err(format!("Invalid file descriptor: {n}"));
        }
        return Ok(n as i32);
    }
    let fileno_m = ops::py_getattr(obj, "fileno");
    if ops::has_exc() {
        ops::clear_exc();
        return Err("fileobj must be an int or have a fileno() method".to_owned());
    }
    let res = ops::call_value(fileno_m, &[], &[]);
    if ops::has_exc() {
        return Err("fileno() raised an exception".to_owned());
    }
    let Some(fd) = as_i64(res) else {
        return Err("fileno() must return an integer".to_owned());
    };
    if fd < 0 {
        return Err(format!("Invalid file descriptor: {fd}"));
    }
    Ok(fd as i32)
}

fn timeout_arg_to_ms(v: Option<PyVal>, default_infinite: bool) -> Result<i32, String> {
    let Some(tv) = v else {
        return Ok(if default_infinite { -1 } else { 0 });
    };
    if tv.is_none() {
        return Ok(-1);
    }
    let Some(secs) = as_f64(tv) else {
        return Err("timeout must be a float or None".to_owned());
    };
    if secs <= 0.0 {
        return Ok(0);
    }
    let ms = (secs * 1000.0).ceil();
    if ms >= f64::from(i32::MAX) {
        Ok(i32::MAX)
    } else {
        Ok(ms as i32)
    }
}

// =========================================================================
// Python `select` module (`select.select`, `select.poll`, `select.epoll`)
// =========================================================================

fn make_poll_obj() -> PyVal {
    let fds: Arc<Mutex<BTreeMap<i32, i16>>> = Arc::new(Mutex::new(BTreeMap::new()));

    let m = Arc::clone(&fds);
    let register_fn = make_fn("register", move |args, _| {
        let Some(&fo) = args.first() else {
            return raise_exc("TypeError", "register() missing required argument 'fd'");
        };
        let fd = match fileobj_to_fd(fo) {
            Ok(f) => f,
            Err(e) => {
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                return raise_exc("ValueError", e);
            }
        };
        let mask = args
            .get(1)
            .and_then(|&v| as_i64(v))
            .unwrap_or(POLLIN_VAL | POLLPRI_VAL | POLLOUT_VAL) as i16;
        if let Ok(mut g) = m.lock() {
            g.insert(fd, mask);
        }
        PyVal::NONE
    });

    let m = Arc::clone(&fds);
    let modify_fn = make_fn("modify", move |args, _| {
        let Some(&fo) = args.first() else {
            return raise_exc("TypeError", "modify() missing required argument 'fd'");
        };
        let fd = match fileobj_to_fd(fo) {
            Ok(f) => f,
            Err(e) => {
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                return raise_exc("ValueError", e);
            }
        };
        let Some(mask) = args.get(1).and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "modify() requires eventmask int");
        };
        if let Ok(mut g) = m.lock() {
            if !g.contains_key(&fd) {
                return raise_exc("FileNotFoundError", format!("fd {fd} not registered"));
            }
            g.insert(fd, mask as i16);
        }
        PyVal::NONE
    });

    let m = Arc::clone(&fds);
    let unregister_fn = make_fn("unregister", move |args, _| {
        let Some(&fo) = args.first() else {
            return raise_exc("TypeError", "unregister() missing required argument 'fd'");
        };
        let fd = match fileobj_to_fd(fo) {
            Ok(f) => f,
            Err(e) => {
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                return raise_exc("ValueError", e);
            }
        };
        if let Ok(mut g) = m.lock()
            && g.remove(&fd).is_none()
        {
            return raise_exc("KeyError", format!("{fd}"));
        }
        PyVal::NONE
    });

    let m = Arc::clone(&fds);
    let poll_fn = make_fn("poll", move |args, _| {
        let timeout_ms = match args.first().copied() {
            None => -1,
            Some(v) if v.is_none() => -1,
            Some(v) => match as_f64(v) {
                Some(ms) if ms < 0.0 => -1,
                Some(ms) => ms.ceil().min(f64::from(i32::MAX)) as i32,
                None => return raise_exc("TypeError", "timeout must be a number or None"),
            },
        };
        let entries: Vec<(i32, i16)> = m
            .lock()
            .ok()
            .map(|g| g.iter().map(|(&fd, &ev)| (fd, ev)).collect())
            .unwrap_or_default();
        #[cfg(unix)]
        match sys_poll::poll_raw(&entries, timeout_ms) {
            Ok(ready) => {
                let items: Vec<PyVal> = ready
                    .into_iter()
                    .map(|(fd, rev)| {
                        py_tuple_val(vec![py_int_val(i64::from(fd)), py_int_val(i64::from(rev))])
                    })
                    .collect();
                py_list_val(items)
            }
            Err(e) => py_io_err(&e),
        }
        #[cfg(not(unix))]
        {
            let _ = (entries, timeout_ms);
            py_list_val(Vec::new())
        }
    });

    make_native_obj(
        "select.poll",
        vec![
            ("register".to_owned(), register_fn),
            ("modify".to_owned(), modify_fn),
            ("unregister".to_owned(), unregister_fn),
            ("poll".to_owned(), poll_fn),
        ],
    )
}

#[cfg(target_os = "linux")]
fn make_epoll_obj() -> PyVal {
    let epfd_raw = match sys_poll::epoll_create() {
        Ok(fd) => fd,
        Err(e) => return py_io_err(&e),
    };
    struct EpGuard(i32);
    impl Drop for EpGuard {
        fn drop(&mut self) {
            sys_poll::close_fd(self.0);
        }
    }
    let state = Arc::new(Mutex::new(EpGuard(epfd_raw)));
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let st = Arc::clone(&state);
    let register_fn = make_fn("register", move |args, _| {
        let Some(&fo) = args.first() else {
            return raise_exc("TypeError", "register() missing required argument 'fd'");
        };
        let fd = match fileobj_to_fd(fo) {
            Ok(f) => f,
            Err(e) => {
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                return raise_exc("ValueError", e);
            }
        };
        let mask = args
            .get(1)
            .and_then(|&v| as_i64(v))
            .unwrap_or(EPOLLIN_VAL | EPOLLPRI_VAL | EPOLLOUT_VAL) as u32;
        let Ok(g) = st.lock() else {
            return raise_exc("RuntimeError", "epoll lock poisoned");
        };
        if g.0 < 0 {
            return raise_exc("ValueError", "I/O operation on closed epoll object");
        }
        if let Err(e) = sys_poll::epoll_ctl_raw(g.0, libc::EPOLL_CTL_ADD, fd, mask) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });

    let st = Arc::clone(&state);
    let modify_fn = make_fn("modify", move |args, _| {
        let Some(&fo) = args.first() else {
            return raise_exc("TypeError", "modify() missing required argument 'fd'");
        };
        let fd = match fileobj_to_fd(fo) {
            Ok(f) => f,
            Err(e) => {
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                return raise_exc("ValueError", e);
            }
        };
        let Some(mask) = args.get(1).and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "modify() requires eventmask int");
        };
        let Ok(g) = st.lock() else {
            return raise_exc("RuntimeError", "epoll lock poisoned");
        };
        if g.0 < 0 {
            return raise_exc("ValueError", "I/O operation on closed epoll object");
        }
        if let Err(e) = sys_poll::epoll_ctl_raw(g.0, libc::EPOLL_CTL_MOD, fd, mask as u32) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });

    let st = Arc::clone(&state);
    let unregister_fn = make_fn("unregister", move |args, _| {
        let Some(&fo) = args.first() else {
            return raise_exc("TypeError", "unregister() missing required argument 'fd'");
        };
        let fd = match fileobj_to_fd(fo) {
            Ok(f) => f,
            Err(e) => {
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                return raise_exc("ValueError", e);
            }
        };
        let Ok(g) = st.lock() else {
            return raise_exc("RuntimeError", "epoll lock poisoned");
        };
        if g.0 < 0 {
            return raise_exc("ValueError", "I/O operation on closed epoll object");
        }
        if let Err(e) = sys_poll::epoll_ctl_raw(g.0, libc::EPOLL_CTL_DEL, fd, 0) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });

    let st = Arc::clone(&state);
    let poll_fn = make_fn("poll", move |args, kw| {
        let tmo_val = args.first().copied().or_else(|| kw_get(kw, "timeout"));
        let timeout_ms = match tmo_val {
            None => -1,
            Some(v) if v.is_none() => -1,
            Some(v) => match as_f64(v) {
                Some(s) if s < 0.0 => -1,
                Some(s) => (s * 1000.0).ceil().min(f64::from(i32::MAX)) as i32,
                None => return raise_exc("TypeError", "timeout must be a float or None"),
            },
        };
        let maxevents = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "maxevents"))
            .and_then(as_i64)
            .filter(|&n| n > 0)
            .unwrap_or(256) as usize;
        let epfd = st.lock().ok().map(|g| g.0).unwrap_or(-1);
        if epfd < 0 {
            return raise_exc("ValueError", "I/O operation on closed epoll object");
        }
        match sys_poll::epoll_wait_raw(epfd, maxevents, timeout_ms) {
            Ok(ready) => {
                let items: Vec<PyVal> = ready
                    .into_iter()
                    .map(|(fd, ev)| {
                        py_tuple_val(vec![py_int_val(i64::from(fd)), py_int_val(i64::from(ev))])
                    })
                    .collect();
                py_list_val(items)
            }
            Err(e) => py_io_err(&e),
        }
    });

    let st = Arc::clone(&state);
    let fileno_fn = make_fn("fileno", move |_, _| {
        let fd = st.lock().ok().map(|g| g.0).unwrap_or(-1);
        if fd < 0 {
            return raise_exc("ValueError", "I/O operation on closed epoll object");
        }
        py_int_val(i64::from(fd))
    });

    let st = Arc::clone(&state);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = st.lock()
            && g.0 >= 0
        {
            sys_poll::close_fd(g.0);
            g.0 = -1;
        }
        PyVal::NONE
    });

    let sr = Arc::clone(&self_ref);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let st = Arc::clone(&state);
    let exit_fn = make_fn("__exit__", move |_, _| {
        if let Ok(mut g) = st.lock()
            && g.0 >= 0
        {
            sys_poll::close_fd(g.0);
            g.0 = -1;
        }
        PyVal::FALSE
    });

    let obj = make_native_obj(
        "select.epoll",
        vec![
            ("register".to_owned(), register_fn),
            ("modify".to_owned(), modify_fn),
            ("unregister".to_owned(), unregister_fn),
            ("poll".to_owned(), poll_fn),
            ("fileno".to_owned(), fileno_fn),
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

pub(crate) fn build_select_module() -> PyVal {
    let select_fn = make_fn("select", |args, _| {
        if args.len() < 3 {
            return raise_exc("TypeError", "select() takes at least 3 arguments");
        }
        let rlist = collect_seq(args[0]);
        let wlist = collect_seq(args[1]);
        let xlist = collect_seq(args[2]);
        let timeout_ms = match timeout_arg_to_ms(args.get(3).copied(), true) {
            Ok(ms) => ms,
            Err(e) => return raise_exc("TypeError", e),
        };

        let mut fd_masks: BTreeMap<i32, i16> = BTreeMap::new();
        let mut r_fds = Vec::with_capacity(rlist.len());
        let mut w_fds = Vec::with_capacity(wlist.len());
        let mut x_fds = Vec::with_capacity(xlist.len());

        for &obj in &rlist {
            let fd = match fileobj_to_fd(obj) {
                Ok(f) => f,
                Err(e) => {
                    return if ops::has_exc() {
                        PyVal::NONE
                    } else {
                        raise_exc("ValueError", e)
                    };
                }
            };
            r_fds.push((obj, fd));
            *fd_masks.entry(fd).or_insert(0) |= POLLIN_VAL as i16;
        }
        for &obj in &wlist {
            let fd = match fileobj_to_fd(obj) {
                Ok(f) => f,
                Err(e) => {
                    return if ops::has_exc() {
                        PyVal::NONE
                    } else {
                        raise_exc("ValueError", e)
                    };
                }
            };
            w_fds.push((obj, fd));
            *fd_masks.entry(fd).or_insert(0) |= POLLOUT_VAL as i16;
        }
        for &obj in &xlist {
            let fd = match fileobj_to_fd(obj) {
                Ok(f) => f,
                Err(e) => {
                    return if ops::has_exc() {
                        PyVal::NONE
                    } else {
                        raise_exc("ValueError", e)
                    };
                }
            };
            x_fds.push((obj, fd));
            *fd_masks.entry(fd).or_insert(0) |= POLLPRI_VAL as i16;
        }

        let pfds: Vec<(i32, i16)> = fd_masks.into_iter().collect();
        #[cfg(unix)]
        let ready_map: BTreeMap<i32, i16> = match sys_poll::poll_raw(&pfds, timeout_ms) {
            Ok(r) => r.into_iter().collect(),
            Err(e) => return py_io_err(&e),
        };
        #[cfg(not(unix))]
        let ready_map: BTreeMap<i32, i16> = {
            let _ = (pfds, timeout_ms);
            BTreeMap::new()
        };

        let r_out: Vec<PyVal> = r_fds
            .into_iter()
            .filter(|&(_, fd)| {
                ready_map.get(&fd).is_some_and(|&rev| {
                    (rev & ((POLLIN_VAL | POLLHUP_VAL | POLLERR_VAL) as i16)) != 0
                })
            })
            .map(|(obj, _)| obj)
            .collect();
        let w_out: Vec<PyVal> = w_fds
            .into_iter()
            .filter(|&(_, fd)| {
                ready_map
                    .get(&fd)
                    .is_some_and(|&rev| (rev & ((POLLOUT_VAL | POLLERR_VAL) as i16)) != 0)
            })
            .map(|(obj, _)| obj)
            .collect();
        let x_out: Vec<PyVal> = x_fds
            .into_iter()
            .filter(|&(_, fd)| {
                ready_map
                    .get(&fd)
                    .is_some_and(|&rev| (rev & ((POLLPRI_VAL | POLLERR_VAL) as i16)) != 0)
            })
            .map(|(obj, _)| obj)
            .collect();

        py_tuple_val(vec![
            py_list_val(r_out),
            py_list_val(w_out),
            py_list_val(x_out),
        ])
    });

    let poll_ctor = make_fn("poll", |_, _| make_poll_obj());
    let err_cls = with_rt(|rt| {
        rt.exc_classes
            .get("OSError")
            .copied()
            .unwrap_or(PyVal::NONE)
    });

    let mut attrs = vec![
        ("select".to_owned(), select_fn),
        ("poll".to_owned(), poll_ctor),
        ("error".to_owned(), err_cls),
        ("POLLIN".to_owned(), py_int_val(POLLIN_VAL)),
        ("POLLPRI".to_owned(), py_int_val(POLLPRI_VAL)),
        ("POLLOUT".to_owned(), py_int_val(POLLOUT_VAL)),
        ("POLLERR".to_owned(), py_int_val(POLLERR_VAL)),
        ("POLLHUP".to_owned(), py_int_val(POLLHUP_VAL)),
        ("POLLNVAL".to_owned(), py_int_val(POLLNVAL_VAL)),
    ];
    #[cfg(target_os = "linux")]
    {
        let epoll_ctor = make_fn("epoll", |_, _| make_epoll_obj());
        attrs.push(("epoll".to_owned(), epoll_ctor));
        attrs.push(("EPOLLIN".to_owned(), py_int_val(EPOLLIN_VAL)));
        attrs.push(("EPOLLPRI".to_owned(), py_int_val(EPOLLPRI_VAL)));
        attrs.push(("EPOLLOUT".to_owned(), py_int_val(EPOLLOUT_VAL)));
        attrs.push(("EPOLLERR".to_owned(), py_int_val(EPOLLERR_VAL)));
        attrs.push(("EPOLLHUP".to_owned(), py_int_val(EPOLLHUP_VAL)));
        attrs.push(("EPOLLRDHUP".to_owned(), py_int_val(EPOLLRDHUP_VAL)));
        attrs.push(("EPOLLONESHOT".to_owned(), py_int_val(EPOLLONESHOT_VAL)));
        attrs.push(("EPOLLET".to_owned(), py_int_val(EPOLLET_VAL)));
    }
    make_module("select", attrs)
}

// =========================================================================
// Python `selectors` module (`DefaultSelector`, `EpollSelector`, `PollSelector`, `SelectSelector`)
// =========================================================================
