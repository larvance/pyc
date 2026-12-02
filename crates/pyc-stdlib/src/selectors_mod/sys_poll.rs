//! Low-level FFI/OS shim submodule `sys_poll`.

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
    let rc = unsafe { libc::kevent(kqfd, &change, 1, std::ptr::null_mut(), 0, std::ptr::null()) };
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
