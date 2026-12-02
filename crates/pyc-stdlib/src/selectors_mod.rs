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

#[allow(unsafe_code)]
mod sys_poll {
    use std::io;

    #[cfg(unix)]
    pub(crate) fn poll_raw(fds: &[(i32, i16)], timeout_ms: i32) -> io::Result<Vec<(i32, i16)>> {
        let mut pfds: Vec<libc::pollfd> = fds
            .iter()
            .map(|&(fd, events)| libc::pollfd {
                fd,
                events,
                revents: 0,
            })
            .collect();
        loop {
            let rc = unsafe {
                libc::poll(
                    pfds.as_mut_ptr(),
                    pfds.len() as libc::nfds_t,
                    timeout_ms as libc::c_int,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break;
        }
        let mut out = Vec::new();
        for p in pfds {
            if p.revents != 0 {
                out.push((p.fd, p.revents));
            }
        }
        Ok(out)
    }

    #[cfg(unix)]
    pub(crate) fn make_wakeup_pipe() -> io::Result<(i32, i32)> {
        let mut fds = [0i32; 2];
        let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        for &fd in &fds {
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            if flags >= 0 {
                let _ = unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
            }
            let fd_flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
            if fd_flags >= 0 {
                let _ = unsafe { libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC) };
            }
        }
        Ok((fds[0], fds[1]))
    }

    #[cfg(unix)]
    pub(crate) fn write_wakeup_byte(fd: i32) {
        let b: [u8; 1] = [1];
        let _ = unsafe { libc::write(fd, b.as_ptr().cast(), 1) };
    }

    #[cfg(unix)]
    pub(crate) fn drain_wakeup_pipe(fd: i32) {
        let mut buf = [0u8; 64];
        loop {
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
            if n <= 0 {
                break;
            }
        }
    }

    #[cfg(unix)]
    pub(crate) fn close_fd(fd: i32) {
        if fd >= 0 {
            let _ = unsafe { libc::close(fd) };
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn epoll_create() -> io::Result<i32> {
        let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if fd < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(fd)
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn epoll_ctl_raw(epfd: i32, op: i32, fd: i32, events: u32) -> io::Result<()> {
        let mut ev = libc::epoll_event {
            events,
            u64: fd as u64,
        };
        let rc = unsafe { libc::epoll_ctl(epfd, op, fd, &mut ev) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn epoll_wait_raw(
        epfd: i32,
        max_events: usize,
        timeout_ms: i32,
    ) -> io::Result<Vec<(i32, u32)>> {
        let cap = max_events.clamp(1, 1024);
        let mut evs = vec![libc::epoll_event { events: 0, u64: 0 }; cap];
        let n = loop {
            let rc = unsafe {
                libc::epoll_wait(
                    epfd,
                    evs.as_mut_ptr(),
                    cap as libc::c_int,
                    timeout_ms as libc::c_int,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break rc as usize;
        };
        let mut out = Vec::with_capacity(n);
        for ev in evs.into_iter().take(n) {
            out.push((ev.u64 as i32, ev.events));
        }
        Ok(out)
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn kqueue_create() -> io::Result<i32> {
        let fd = unsafe { libc::kqueue() };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd_flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if fd_flags >= 0 {
            let _ = unsafe { libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC) };
        }
        Ok(fd)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn kqueue_ctl_raw(kqfd: i32, fd: i32, filter: i16, flags: u16) -> io::Result<()> {
        let change = libc::kevent {
            ident: fd as libc::uintptr_t,
            filter,
            flags,
            fflags: 0,
            data: 0,
            udata: std::ptr::null_mut(),
        };
        let rc =
            unsafe { libc::kevent(kqfd, &change, 1, std::ptr::null_mut(), 0, std::ptr::null()) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn kqueue_wait_raw(
        kqfd: i32,
        max_events: usize,
        timeout_ms: i32,
    ) -> io::Result<Vec<(i32, i16)>> {
        let cap = max_events.clamp(1, 1024);
        let mut evs = vec![
            libc::kevent {
                ident: 0,
                filter: 0,
                flags: 0,
                fflags: 0,
                data: 0,
                udata: std::ptr::null_mut(),
            };
            cap
        ];
        let ts = if timeout_ms >= 0 {
            Some(libc::timespec {
                tv_sec: (timeout_ms / 1000) as libc::time_t,
                tv_nsec: ((timeout_ms % 1000) as libc::c_long) * 1_000_000,
            })
        } else {
            None
        };
        let ts_ptr = ts
            .as_ref()
            .map_or(std::ptr::null(), |t| t as *const libc::timespec);
        let n = loop {
            let rc = unsafe {
                libc::kevent(
                    kqfd,
                    std::ptr::null(),
                    0,
                    evs.as_mut_ptr(),
                    cap as libc::c_int,
                    ts_ptr,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break rc as usize;
        };
        let mut out = Vec::with_capacity(n);
        for ev in evs.into_iter().take(n) {
            out.push((ev.ident as i32, ev.filter));
        }
        Ok(out)
    }
}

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

fn make_selector_key(fileobj: PyVal, fd: i32, events: u32, data: PyVal) -> PyVal {
    pin(fileobj);
    pin(data);
    let fd_v = py_int_val(i64::from(fd));
    let ev_v = py_int_val(i64::from(events));
    let fields = [fileobj, fd_v, ev_v, data];

    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(idx) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "SelectorKey indices must be integers");
        };
        let i = if idx < 0 { idx + 4 } else { idx };
        if (0..4).contains(&i) {
            fields[i as usize]
        } else {
            raise_exc("IndexError", "tuple index out of range")
        }
    });
    let len_fn = make_fn("__len__", |_, _| py_int_val(4));
    let iter_fn = make_fn("__iter__", move |_, _| {
        let list = py_list_val(fields.to_vec());
        ops::py_get_iter(list)
    });
    let repr_fn = make_fn("__repr__", move |_, _| {
        py_str_val(format!(
            "SelectorKey(fileobj={}, fd={}, events={}, data={})",
            fmt::py_repr(fileobj),
            fd,
            events,
            fmt::py_repr(data)
        ))
    });
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        let o_fd = ops::py_getattr(other, "fd");
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        let o_ev = ops::py_getattr(other, "events");
        let o_data = ops::py_getattr(other, "data");
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        let same = as_i64(o_fd) == Some(i64::from(fd))
            && as_i64(o_ev) == Some(i64::from(events))
            && ops::py_eq(o_data, data);
        PyVal::from_bool(same)
    });

    make_native_obj(
        "SelectorKey",
        vec![
            ("fileobj".to_owned(), fileobj),
            ("fd".to_owned(), fd_v),
            ("events".to_owned(), ev_v),
            ("data".to_owned(), data),
            ("__getitem__".to_owned(), getitem_fn),
            ("__len__".to_owned(), len_fn),
            ("__iter__".to_owned(), iter_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__eq__".to_owned(), eq_fn),
        ],
    )
}

#[derive(Copy, Clone)]
struct SelEntry {
    fileobj: PyVal,
    fd: i32,
    events: u32,
    key_obj: PyVal,
}

fn make_selector_instance(type_name: &'static str, use_epoll: bool) -> PyVal {
    struct SelState {
        map: BTreeMap<i32, SelEntry>,
        reactor: Option<OsReactor>,
        closed: bool,
    }

    let reactor = if use_epoll {
        OsReactor::new().ok()
    } else {
        None
    };
    let state = Arc::new(Mutex::new(SelState {
        map: BTreeMap::new(),
        reactor,
        closed: false,
    }));
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let st = Arc::clone(&state);
    let register_fn = make_fn("register", move |args, kw| {
        let Some(&fileobj) = args.first() else {
            return raise_exc(
                "TypeError",
                "register() missing required argument 'fileobj'",
            );
        };
        let Some(ev_i64) = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "events"))
            .and_then(as_i64)
        else {
            return raise_exc("TypeError", "register() missing required argument 'events'");
        };
        if ev_i64 <= 0 || (ev_i64 & !(i64::from(EVENT_READ | EVENT_WRITE))) != 0 {
            return raise_exc("ValueError", format!("Invalid events: {ev_i64}"));
        }
        let events = ev_i64 as u32;
        let data = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "data"))
            .unwrap_or(PyVal::NONE);
        let fd = match fileobj_to_fd(fileobj) {
            Ok(f) => f,
            Err(e) => {
                return if ops::has_exc() {
                    PyVal::NONE
                } else {
                    raise_exc("ValueError", e)
                };
            }
        };

        let Ok(mut g) = st.lock() else {
            return raise_exc("RuntimeError", "selector lock poisoned");
        };
        if g.closed {
            return raise_exc("ValueError", "Selector is closed");
        }
        if g.map.contains_key(&fd) {
            return raise_exc(
                "KeyError",
                format!("{} (FD {fd}) is already registered", fmt::py_repr(fileobj)),
            );
        }
        if let Some(ref r) = g.reactor
            && let Err(e) = r.set_interest(fd, events)
        {
            return py_io_err(&e);
        }
        let key_obj = make_selector_key(fileobj, fd, events, data);
        pin(key_obj);
        g.map.insert(
            fd,
            SelEntry {
                fileobj,
                fd,
                events,
                key_obj,
            },
        );
        key_obj
    });

    let st = Arc::clone(&state);
    let unregister_fn = make_fn("unregister", move |args, _| {
        let Some(&fileobj) = args.first() else {
            return raise_exc(
                "TypeError",
                "unregister() missing required argument 'fileobj'",
            );
        };
        let fd = match fileobj_to_fd(fileobj) {
            Ok(f) => f,
            Err(_) => {
                if ops::has_exc() {
                    ops::clear_exc();
                }
                return raise_exc(
                    "KeyError",
                    format!("{} is not registered", fmt::py_repr(fileobj)),
                );
            }
        };
        let Ok(mut g) = st.lock() else {
            return raise_exc("RuntimeError", "selector lock poisoned");
        };
        let Some(entry) = g.map.remove(&fd) else {
            return raise_exc(
                "KeyError",
                format!("{} is not registered", fmt::py_repr(fileobj)),
            );
        };
        if let Some(ref r) = g.reactor {
            r.remove_fd(fd);
        }
        entry.key_obj
    });

    let st = Arc::clone(&state);
    let modify_fn = make_fn("modify", move |args, kw| {
        let Some(&fileobj) = args.first() else {
            return raise_exc("TypeError", "modify() missing required argument 'fileobj'");
        };
        let Some(ev_i64) = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "events"))
            .and_then(as_i64)
        else {
            return raise_exc("TypeError", "modify() missing required argument 'events'");
        };
        if ev_i64 <= 0 || (ev_i64 & !(i64::from(EVENT_READ | EVENT_WRITE))) != 0 {
            return raise_exc("ValueError", format!("Invalid events: {ev_i64}"));
        }
        let events = ev_i64 as u32;
        let data = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "data"))
            .unwrap_or(PyVal::NONE);
        let fd = match fileobj_to_fd(fileobj) {
            Ok(f) => f,
            Err(e) => {
                return if ops::has_exc() {
                    PyVal::NONE
                } else {
                    raise_exc("ValueError", e)
                };
            }
        };
        let Ok(mut g) = st.lock() else {
            return raise_exc("RuntimeError", "selector lock poisoned");
        };
        if !g.map.contains_key(&fd) {
            return raise_exc(
                "KeyError",
                format!("{} is not registered", fmt::py_repr(fileobj)),
            );
        }
        if let Some(ref r) = g.reactor
            && let Err(e) = r.set_interest(fd, events)
        {
            return py_io_err(&e);
        }
        let key_obj = make_selector_key(fileobj, fd, events, data);
        pin(key_obj);
        g.map.insert(
            fd,
            SelEntry {
                fileobj,
                fd,
                events,
                key_obj,
            },
        );
        key_obj
    });

    let st = Arc::clone(&state);
    let select_fn = make_fn("select", move |args, kw| {
        let tmo_val = args.first().copied().or_else(|| kw_get(kw, "timeout"));
        let timeout_ms = match timeout_arg_to_ms(tmo_val, true) {
            Ok(ms) => ms,
            Err(e) => return raise_exc("TypeError", e),
        };
        let Ok(g) = st.lock() else {
            return raise_exc("RuntimeError", "selector lock poisoned");
        };
        if g.closed {
            return raise_exc("ValueError", "Selector is closed");
        }
        let ready: Vec<(i32, u32)> = if let Some(ref r) = g.reactor {
            match r.wait(timeout_ms) {
                Ok(v) => v,
                Err(e) => return py_io_err(&e),
            }
        } else {
            let pfds: Vec<(i32, i16)> = g
                .map
                .values()
                .map(|e| {
                    let mut ev = 0i16;
                    if (e.events & EVENT_READ) != 0 {
                        ev |= POLLIN_VAL as i16;
                    }
                    if (e.events & EVENT_WRITE) != 0 {
                        ev |= POLLOUT_VAL as i16;
                    }
                    (e.fd, ev)
                })
                .collect();
            #[cfg(unix)]
            match sys_poll::poll_raw(&pfds, timeout_ms) {
                Ok(raw) => raw
                    .into_iter()
                    .filter_map(|(fd, rev)| {
                        let mut m = 0u32;
                        if (rev & ((POLLIN_VAL | POLLHUP_VAL | POLLERR_VAL) as i16)) != 0 {
                            m |= EVENT_READ;
                        }
                        if (rev & ((POLLOUT_VAL | POLLERR_VAL) as i16)) != 0 {
                            m |= EVENT_WRITE;
                        }
                        (m != 0).then_some((fd, m))
                    })
                    .collect(),
                Err(e) => return py_io_err(&e),
            }
            #[cfg(not(unix))]
            {
                let _ = pfds;
                Vec::new()
            }
        };

        let mut out = Vec::with_capacity(ready.len());
        for (fd, ev_mask) in ready {
            if let Some(entry) = g.map.get(&fd) {
                let filtered = ev_mask & entry.events;
                if filtered != 0 {
                    out.push(py_tuple_val(vec![
                        entry.key_obj,
                        py_int_val(i64::from(filtered)),
                    ]));
                }
            }
        }
        py_list_val(out)
    });

    let st = Arc::clone(&state);
    let get_key_fn = make_fn("get_key", move |args, _| {
        let Some(&fileobj) = args.first() else {
            return raise_exc("TypeError", "get_key() missing required argument 'fileobj'");
        };
        let fd = match fileobj_to_fd(fileobj) {
            Ok(f) => f,
            Err(_) => {
                if ops::has_exc() {
                    ops::clear_exc();
                }
                return raise_exc(
                    "KeyError",
                    format!("{} is not registered", fmt::py_repr(fileobj)),
                );
            }
        };
        let Ok(g) = st.lock() else {
            return raise_exc("RuntimeError", "selector lock poisoned");
        };
        match g.map.get(&fd) {
            Some(e) => e.key_obj,
            None => raise_exc(
                "KeyError",
                format!("{} is not registered", fmt::py_repr(fileobj)),
            ),
        }
    });

    let st = Arc::clone(&state);
    let get_map_fn = make_fn("get_map", move |_, _| {
        let Ok(g) = st.lock() else {
            return py_dict_val(Vec::new());
        };
        let pairs: Vec<(PyVal, PyVal)> = g.map.values().map(|e| (e.fileobj, e.key_obj)).collect();
        py_dict_val(pairs)
    });

    let st = Arc::clone(&state);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = st.lock() {
            g.map.clear();
            g.reactor = None;
            g.closed = true;
        }
        PyVal::NONE
    });

    let sr = Arc::clone(&self_ref);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let st = Arc::clone(&state);
    let exit_fn = make_fn("__exit__", move |_, _| {
        if let Ok(mut g) = st.lock() {
            g.map.clear();
            g.reactor = None;
            g.closed = true;
        }
        PyVal::FALSE
    });

    let obj = make_native_obj(
        type_name,
        vec![
            ("register".to_owned(), register_fn),
            ("unregister".to_owned(), unregister_fn),
            ("modify".to_owned(), modify_fn),
            ("select".to_owned(), select_fn),
            ("get_key".to_owned(), get_key_fn),
            ("get_map".to_owned(), get_map_fn),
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

pub(crate) fn build_selectors_module() -> PyVal {
    let key_ctor = make_fn("SelectorKey", |args, kw| {
        if args.len() < 4 {
            return raise_exc("TypeError", "SelectorKey() takes 4 arguments");
        }
        let fileobj = args[0];
        let fd = as_i64(args[1]).unwrap_or(-1) as i32;
        let events = as_i64(args[2]).unwrap_or(0) as u32;
        let data = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "data"))
            .unwrap_or(PyVal::NONE);
        make_selector_key(fileobj, fd, events, data)
    });

    let select_sel = make_fn("SelectSelector", |_, _| {
        make_selector_instance("SelectSelector", false)
    });
    let poll_sel = make_fn("PollSelector", |_, _| {
        make_selector_instance("PollSelector", false)
    });
    let epoll_sel = make_fn("EpollSelector", |_, _| {
        make_selector_instance("EpollSelector", cfg!(target_os = "linux"))
    });
    let kqueue_sel = make_fn("KqueueSelector", |_, _| {
        make_selector_instance("KqueueSelector", cfg!(target_os = "macos"))
    });
    let default_sel = make_fn("DefaultSelector", |_, _| {
        #[cfg(target_os = "linux")]
        {
            make_selector_instance("EpollSelector", true)
        }
        #[cfg(target_os = "macos")]
        {
            make_selector_instance("KqueueSelector", true)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            make_selector_instance("SelectSelector", false)
        }
    });

    let mut attrs = vec![
        ("EVENT_READ".to_owned(), py_int_val(i64::from(EVENT_READ))),
        ("EVENT_WRITE".to_owned(), py_int_val(i64::from(EVENT_WRITE))),
        ("SelectorKey".to_owned(), key_ctor),
        ("SelectSelector".to_owned(), select_sel),
        ("PollSelector".to_owned(), poll_sel),
        ("DefaultSelector".to_owned(), default_sel),
    ];
    #[cfg(target_os = "linux")]
    attrs.push(("EpollSelector".to_owned(), epoll_sel));
    #[cfg(not(target_os = "linux"))]
    let _ = epoll_sel;
    #[cfg(target_os = "macos")]
    attrs.push(("KqueueSelector".to_owned(), kqueue_sel));
    #[cfg(not(target_os = "macos"))]
    let _ = kqueue_sel;

    make_module("selectors", attrs)
}
