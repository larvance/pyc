//! Phase 34 Concurrency Stdlib: `concurrent`, `concurrent.futures` (`ThreadPoolExecutor`,
//! `ProcessPoolExecutor`, `Future`, `as_completed`, `wait`), `multiprocessing` (`Process`,
//! `Queue`, `Pipe`, `Pool`, `Value`, `Array`, `Lock`, `RLock`, `Event`, `Semaphore`, `Manager`),
//! and `multiprocessing.shared_memory` (`SharedMemory`).
//!
//! All POSIX syscalls (`fork`, `pipe`, `socketpair`, `poll`, `waitpid`, `mmap`, `shm_open`) are
//! strictly isolated inside `mod os_ipc`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use pyc_rt::arena::{BlockingScope, PythonThreadGuard};
use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, dec_ref, frame_enter, frame_exit, inc_ref, set_thread_exc};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::pickle_logging_mod::{pickle_dumps_bytes, pickle_loads_bytes};
use crate::{
    as_bytes_exact, as_f64, as_i64, as_str_exact, collect_seq, ensure_exc_subclass,
    extract_payload, kw_get, make_exc_instance, make_fn, make_module, make_native_obj,
    make_native_obj_with, pin, py_bytes_val, py_dict_val, py_int_val, py_io_err, py_list_val,
    py_str_val, py_tuple_val, raise_exc,
};

#[allow(unsafe_code)]
mod os_ipc {
    use std::ffi::CString;
    use std::io;
    use std::ptr;

    pub(super) fn create_pipe() -> io::Result<(i32, i32)> {
        let mut fds = [0i32; 2];
        let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((fds[0], fds[1]))
    }

    pub(super) fn create_socketpair() -> io::Result<(i32, i32)> {
        let mut fds = [0i32; 2];
        let rc = unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((fds[0], fds[1]))
    }

    pub(super) fn close_fd(fd: i32) {
        if fd >= 0 {
            unsafe {
                libc::close(fd);
            }
        }
    }

    pub(super) fn write_all_fd(fd: i32, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            let n = unsafe { libc::write(fd, data.as_ptr().cast::<libc::c_void>(), data.len()) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::WriteZero, "short write"));
            }
            data = &data[n as usize..];
        }
        Ok(())
    }

    pub(super) fn read_exact_or_eof(fd: i32, buf: &mut [u8]) -> io::Result<bool> {
        let mut off = 0usize;
        while off < buf.len() {
            let n = unsafe {
                libc::read(
                    fd,
                    buf[off..].as_mut_ptr().cast::<libc::c_void>(),
                    buf.len() - off,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                if off == 0 {
                    return Ok(false);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated IPC frame",
                ));
            }
            off += n as usize;
        }
        Ok(true)
    }

    pub(super) fn write_frame(fd: i32, payload: &[u8]) -> io::Result<()> {
        let len_bytes = (payload.len() as u32).to_le_bytes();
        write_all_fd(fd, &len_bytes)?;
        write_all_fd(fd, payload)
    }

    pub(super) fn read_frame(fd: i32) -> io::Result<Option<Vec<u8>>> {
        let mut hdr = [0u8; 4];
        if !read_exact_or_eof(fd, &mut hdr)? {
            return Ok(None);
        }
        let len = u32::from_le_bytes(hdr) as usize;
        let mut buf = vec![0u8; len];
        if len > 0 && !read_exact_or_eof(fd, &mut buf)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "EOF mid IPC frame",
            ));
        }
        Ok(Some(buf))
    }

    pub(super) fn poll_readable(fd: i32, timeout_ms: i32) -> bool {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
            if rc < 0 {
                if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return false;
            }
            return rc > 0 && (pfd.revents & (libc::POLLIN | libc::POLLHUP)) != 0;
        }
    }

    pub(super) fn flush_stdio() {
        unsafe {
            libc::fflush(ptr::null_mut());
        }
    }

    pub(super) fn fork_process() -> io::Result<i32> {
        flush_stdio();
        let pid = unsafe { libc::fork() };
        if pid < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(pid)
    }

    pub(super) fn exit_child(code: i32) -> ! {
        flush_stdio();
        unsafe {
            libc::_exit(code);
        }
    }

    pub(super) fn waitpid_blocking(pid: i32) -> Option<i32> {
        let mut status: i32 = 0;
        loop {
            let rc = unsafe { libc::waitpid(pid, &mut status, 0) };
            if rc < 0 {
                if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return None;
            }
            return Some(decode_wait_status(status));
        }
    }

    pub(super) fn waitpid_nonblocking(pid: i32) -> Option<i32> {
        let mut status: i32 = 0;
        let rc = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if rc > 0 {
            Some(decode_wait_status(status))
        } else {
            None
        }
    }

    fn decode_wait_status(status: i32) -> i32 {
        if libc::WIFEXITED(status) {
            libc::WEXITSTATUS(status)
        } else if libc::WIFSIGNALED(status) {
            -libc::WTERMSIG(status)
        } else {
            0
        }
    }

    pub(super) fn kill_pid(pid: i32, sig: i32) {
        if pid > 0 {
            unsafe {
                libc::kill(pid, sig);
            }
        }
    }

    pub(super) fn current_pid() -> i32 {
        unsafe { libc::getpid() }
    }

    /// Cross-process shared memory region backed by `MAP_SHARED` `mmap` (anonymous or POSIX `shm_open`).
    pub(super) struct SharedRegion {
        ptr: *mut u8,
        len: usize,
        shm_name: Option<String>,
    }

    unsafe impl Send for SharedRegion {}
    unsafe impl Sync for SharedRegion {}

    impl SharedRegion {
        pub(super) fn new_anonymous(len: usize) -> io::Result<Self> {
            let alloc_len = len.max(1);
            let p = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    alloc_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: p.cast::<u8>(),
                len: alloc_len,
                shm_name: None,
            })
        }

        pub(super) fn open_posix_shm(name: &str, create: bool, size: usize) -> io::Result<Self> {
            let full_name = if name.starts_with('/') {
                name.to_owned()
            } else {
                format!("/{name}")
            };
            let cname = CString::new(full_name.as_str())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in shm name"))?;
            let flags = if create {
                libc::O_CREAT | libc::O_EXCL | libc::O_RDWR
            } else {
                libc::O_RDWR
            };
            let fd = unsafe { libc::shm_open(cname.as_ptr(), flags, 0o600) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let map_len = if create {
                let sz = size.max(1);
                if unsafe { libc::ftruncate(fd, sz as libc::off_t) } != 0 {
                    let err = io::Error::last_os_error();
                    close_fd(fd);
                    unsafe {
                        libc::shm_unlink(cname.as_ptr());
                    }
                    return Err(err);
                }
                sz
            } else {
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                if unsafe { libc::fstat(fd, &mut st) } != 0 {
                    let err = io::Error::last_os_error();
                    close_fd(fd);
                    return Err(err);
                }
                (st.st_size.max(1)) as usize
            };
            let p = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            close_fd(fd);
            if p == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                if create {
                    unsafe {
                        libc::shm_unlink(cname.as_ptr());
                    }
                }
                return Err(err);
            }
            Ok(Self {
                ptr: p.cast::<u8>(),
                len: map_len,
                shm_name: Some(full_name),
            })
        }

        pub(super) fn len(&self) -> usize {
            self.len
        }

        pub(super) fn read_bytes(&self, offset: usize, out: &mut [u8]) -> bool {
            if self.ptr.is_null() || offset.saturating_add(out.len()) > self.len {
                return false;
            }
            unsafe {
                ptr::copy_nonoverlapping(self.ptr.add(offset), out.as_mut_ptr(), out.len());
            }
            true
        }

        pub(super) fn write_bytes(&self, offset: usize, src: &[u8]) -> bool {
            if self.ptr.is_null() || offset.saturating_add(src.len()) > self.len {
                return false;
            }
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
            }
            true
        }

        pub(super) fn close(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    libc::munmap(self.ptr.cast::<libc::c_void>(), self.len);
                }
                self.ptr = ptr::null_mut();
            }
        }

        pub(super) fn unlink(&self) -> io::Result<()> {
            if let Some(ref nm) = self.shm_name {
                let cname = CString::new(nm.as_str())
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in shm name"))?;
                let rc = unsafe { libc::shm_unlink(cname.as_ptr()) };
                if rc != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        }
    }

    impl Drop for SharedRegion {
        fn drop(&mut self) {
            self.close();
        }
    }
}

// =========================================================================
// Shared Pending Exception Helper (RC-Safe)
// =========================================================================

fn take_pending_exc() -> PyVal {
    let exc = ops::get_exc();
    pin(exc);
    ops::clear_exc();
    exc
}

// =========================================================================
// concurrent.futures
// =========================================================================

#[derive(Copy, Clone, Eq, PartialEq)]
enum FutStatus {
    Pending,
    Running,
    Cancelled,
    Finished,
}

struct FutureInner {
    status: FutStatus,
    result: Option<PyVal>,
    exc: Option<PyVal>,
    callbacks: Vec<PyVal>,
    self_val: Option<PyVal>,
}

impl Drop for FutureInner {
    fn drop(&mut self) {
        if let Some(v) = self.result.take() {
            dec_ref(v);
        }
        if let Some(e) = self.exc.take() {
            dec_ref(e);
        }
        for cb in self.callbacks.drain(..) {
            dec_ref(cb);
        }
    }
}

struct FutureHandle {
    state: Mutex<FutureInner>,
    cv: Condvar,
}

impl FutureHandle {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(FutureInner {
                status: FutStatus::Pending,
                result: None,
                exc: None,
                callbacks: Vec::new(),
                self_val: None,
            }),
            cv: Condvar::new(),
        })
    }

    fn try_set_running(&self) -> bool {
        let Ok(mut g) = self.state.lock() else {
            return false;
        };
        if g.status != FutStatus::Pending {
            return false;
        }
        g.status = FutStatus::Running;
        true
    }

    fn finish_with(&self, res: Option<PyVal>, exc: Option<PyVal>) {
        let (cbs, self_v) = {
            let Ok(mut g) = self.state.lock() else {
                return;
            };
            if matches!(g.status, FutStatus::Finished | FutStatus::Cancelled) {
                return;
            }
            if let Some(v) = res {
                inc_ref(v);
                g.result = Some(v);
            }
            if let Some(e) = exc {
                inc_ref(e);
                g.exc = Some(e);
            }
            g.status = FutStatus::Finished;
            self.cv.notify_all();
            let cbs = std::mem::take(&mut g.callbacks);
            (cbs, g.self_val.unwrap_or(PyVal::NONE))
        };
        for cb in cbs {
            let _ = ops::call_value(cb, &[self_v], &[]);
            if ops::has_exc() {
                ops::clear_exc();
            }
            dec_ref(cb);
        }
    }

    fn wait_done(&self, timeout: Option<Duration>) -> bool {
        let _blk = BlockingScope::enter();
        let Ok(mut g) = self.state.lock() else {
            return true;
        };
        let deadline = timeout.map(|d| Instant::now() + d);
        while !matches!(g.status, FutStatus::Finished | FutStatus::Cancelled) {
            match deadline {
                None => {
                    g = match self.cv.wait(g) {
                        Ok(guard) => guard,
                        Err(_) => return true,
                    };
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return false;
                    }
                    match self.cv.wait_timeout(g, dl - now) {
                        Ok((guard, _)) => g = guard,
                        Err(_) => return true,
                    }
                }
            }
        }
        true
    }

    fn is_done(&self) -> bool {
        self.state
            .lock()
            .is_ok_and(|g| matches!(g.status, FutStatus::Finished | FutStatus::Cancelled))
    }
}

fn wrap_future(h: Arc<FutureHandle>) -> PyVal {
    let h_cancel = Arc::clone(&h);
    let h_cancelled = Arc::clone(&h);
    let h_running = Arc::clone(&h);
    let h_done = Arc::clone(&h);
    let h_result = Arc::clone(&h);
    let h_exc = Arc::clone(&h);
    let h_set_res = Arc::clone(&h);
    let h_set_exc = Arc::clone(&h);
    let h_cb = Arc::clone(&h);

    let obj = make_native_obj_with(
        "Future",
        vec![
            (
                "cancel".to_owned(),
                make_fn("Future.cancel", move |_, _| {
                    let (ok, cbs, self_v) = {
                        let Ok(mut g) = h_cancel.state.lock() else {
                            return PyVal::FALSE;
                        };
                        if g.status == FutStatus::Pending {
                            g.status = FutStatus::Cancelled;
                            h_cancel.cv.notify_all();
                            (
                                true,
                                std::mem::take(&mut g.callbacks),
                                g.self_val.unwrap_or(PyVal::NONE),
                            )
                        } else {
                            (false, Vec::new(), PyVal::NONE)
                        }
                    };
                    for cb in cbs {
                        let _ = ops::call_value(cb, &[self_v], &[]);
                        if ops::has_exc() {
                            ops::clear_exc();
                        }
                        dec_ref(cb);
                    }
                    PyVal::from_bool(ok)
                }),
            ),
            (
                "cancelled".to_owned(),
                make_fn("Future.cancelled", move |_, _| {
                    PyVal::from_bool(
                        h_cancelled
                            .state
                            .lock()
                            .is_ok_and(|g| g.status == FutStatus::Cancelled),
                    )
                }),
            ),
            (
                "running".to_owned(),
                make_fn("Future.running", move |_, _| {
                    PyVal::from_bool(
                        h_running
                            .state
                            .lock()
                            .is_ok_and(|g| g.status == FutStatus::Running),
                    )
                }),
            ),
            (
                "done".to_owned(),
                make_fn("Future.done", move |_, _| {
                    PyVal::from_bool(h_done.is_done())
                }),
            ),
            (
                "result".to_owned(),
                make_fn("Future.result", move |args, kw| {
                    let timeout = args
                        .first()
                        .copied()
                        .or_else(|| kw_get(kw, "timeout"))
                        .filter(|v| !v.is_none())
                        .and_then(as_f64)
                        .map(|s| Duration::from_secs_f64(s.max(0.0)));
                    if !h_result.wait_done(timeout) {
                        return raise_exc("TimeoutError", "Future timed out");
                    }
                    let Ok(g) = h_result.state.lock() else {
                        return raise_exc("RuntimeError", "future lock poisoned");
                    };
                    if g.status == FutStatus::Cancelled {
                        return raise_exc("CancelledError", "Future was cancelled");
                    }
                    if let Some(exc) = g.exc {
                        inc_ref(exc);
                        set_thread_exc(Some(exc));
                        return PyVal::NONE;
                    }
                    g.result.unwrap_or(PyVal::NONE)
                }),
            ),
            (
                "exception".to_owned(),
                make_fn("Future.exception", move |args, kw| {
                    let timeout = args
                        .first()
                        .copied()
                        .or_else(|| kw_get(kw, "timeout"))
                        .filter(|v| !v.is_none())
                        .and_then(as_f64)
                        .map(|s| Duration::from_secs_f64(s.max(0.0)));
                    if !h_exc.wait_done(timeout) {
                        return raise_exc("TimeoutError", "Future timed out");
                    }
                    let Ok(g) = h_exc.state.lock() else {
                        return PyVal::NONE;
                    };
                    if g.status == FutStatus::Cancelled {
                        return raise_exc("CancelledError", "Future was cancelled");
                    }
                    g.exc.unwrap_or(PyVal::NONE)
                }),
            ),
            (
                "set_result".to_owned(),
                make_fn("Future.set_result", move |args, _| {
                    let val = args.first().copied().unwrap_or(PyVal::NONE);
                    h_set_res.finish_with(Some(val), None);
                    PyVal::NONE
                }),
            ),
            (
                "set_exception".to_owned(),
                make_fn("Future.set_exception", move |args, _| {
                    let exc = args.first().copied().unwrap_or(PyVal::NONE);
                    h_set_exc.finish_with(None, Some(exc));
                    PyVal::NONE
                }),
            ),
            (
                "add_done_callback".to_owned(),
                make_fn("Future.add_done_callback", move |args, _| {
                    let Some(&cb) = args.first() else {
                        return raise_exc("TypeError", "add_done_callback() missing callback");
                    };
                    let invoke_now = {
                        let Ok(mut g) = h_cb.state.lock() else {
                            return PyVal::NONE;
                        };
                        if matches!(g.status, FutStatus::Finished | FutStatus::Cancelled) {
                            Some(g.self_val.unwrap_or(PyVal::NONE))
                        } else {
                            inc_ref(cb);
                            g.callbacks.push(cb);
                            None
                        }
                    };
                    if let Some(self_v) = invoke_now {
                        let _ = ops::call_value(cb, &[self_v], &[]);
                        if ops::has_exc() {
                            ops::clear_exc();
                        }
                    }
                    PyVal::NONE
                }),
            ),
        ],
        Arc::clone(&h),
    );
    if let Ok(mut g) = h.state.lock() {
        g.self_val = Some(obj);
    }
    obj
}

struct ThreadTask {
    func: PyVal,
    args: Vec<PyVal>,
    kwargs: Vec<(String, PyVal)>,
    fut: Arc<FutureHandle>,
}

impl Drop for ThreadTask {
    fn drop(&mut self) {
        dec_ref(self.func);
        for v in self.args.drain(..) {
            dec_ref(v);
        }
        for (_, v) in self.kwargs.drain(..) {
            dec_ref(v);
        }
    }
}

struct ThreadPoolInner {
    queue: Mutex<(VecDeque<ThreadTask>, bool)>,
    cv: Condvar,
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    shutdown: AtomicBool,
}

impl ThreadPoolInner {
    fn new(max_workers: usize) -> Arc<Self> {
        pyc_rt::arena::mark_multi_threaded();
        let pool = Arc::new(Self {
            queue: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
            threads: Mutex::new(Vec::with_capacity(max_workers)),
            shutdown: AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(max_workers);
        for _ in 0..max_workers {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                let _tg = PythonThreadGuard::enter();
                frame_enter();
                loop {
                    let task = {
                        let _blk = BlockingScope::enter();
                        let Ok(mut g) = p.queue.lock() else {
                            break;
                        };
                        loop {
                            if let Some(t) = g.0.pop_front() {
                                break Some(t);
                            }
                            if g.1 {
                                break None;
                            }
                            g = match p.cv.wait(g) {
                                Ok(guard) => guard,
                                Err(_) => break None,
                            };
                        }
                    };
                    let Some(t) = task else {
                        break;
                    };
                    if !t.fut.try_set_running() {
                        continue;
                    }
                    let res = ops::call_value(t.func, &t.args, &t.kwargs);
                    if ops::has_exc() {
                        let exc = take_pending_exc();
                        t.fut.finish_with(None, Some(exc));
                        dec_ref(exc);
                    } else {
                        t.fut.finish_with(Some(res), None);
                    }
                }
                frame_exit(PyVal::NONE);
            }));
        }
        if let Ok(mut th) = pool.threads.lock() {
            *th = handles;
        }
        pool
    }

    fn submit(
        &self,
        func: PyVal,
        args: &[PyVal],
        kwargs: &[(String, PyVal)],
    ) -> Result<PyVal, String> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err("cannot schedule new futures after shutdown".to_owned());
        }
        inc_ref(func);
        for &a in args {
            inc_ref(a);
        }
        for (_, v) in kwargs {
            inc_ref(*v);
        }
        let fut = FutureHandle::new();
        let fut_val = wrap_future(Arc::clone(&fut));
        let task = ThreadTask {
            func,
            args: args.to_vec(),
            kwargs: kwargs.to_vec(),
            fut,
        };
        if let Ok(mut g) = self.queue.lock() {
            if g.1 {
                return Err("cannot schedule new futures after shutdown".to_owned());
            }
            g.0.push_back(task);
            self.cv.notify_one();
        }
        Ok(fut_val)
    }

    fn shutdown_pool(&self, wait: bool, cancel_futures: bool) {
        self.shutdown.store(true, Ordering::Release);
        let cancelled: Vec<Arc<FutureHandle>> = {
            let Ok(mut g) = self.queue.lock() else {
                return;
            };
            g.1 = true;
            let mut out = Vec::new();
            if cancel_futures {
                while let Some(t) = g.0.pop_front() {
                    out.push(Arc::clone(&t.fut));
                }
            }
            self.cv.notify_all();
            out
        };
        for f in cancelled {
            let (cbs, self_v) = {
                let Ok(mut fg) = f.state.lock() else {
                    continue;
                };
                if fg.status == FutStatus::Pending {
                    fg.status = FutStatus::Cancelled;
                    f.cv.notify_all();
                    (
                        std::mem::take(&mut fg.callbacks),
                        fg.self_val.unwrap_or(PyVal::NONE),
                    )
                } else {
                    (Vec::new(), PyVal::NONE)
                }
            };
            for cb in cbs {
                let _ = ops::call_value(cb, &[self_v], &[]);
                if ops::has_exc() {
                    ops::clear_exc();
                }
                dec_ref(cb);
            }
        }
        if wait {
            let handles = {
                let Ok(mut th) = self.threads.lock() else {
                    return;
                };
                std::mem::take(&mut *th)
            };
            let _blk = BlockingScope::enter();
            for jh in handles {
                let _ = jh.join();
            }
        }
    }
}

struct ProcTask {
    payload: Vec<u8>,
    fut: Arc<FutureHandle>,
}

struct ProcWorkerInfo {
    pid: i32,
    req_tx: i32,
    res_rx: i32,
}

struct ProcessPoolInner {
    max_workers: usize,
    queue: Mutex<(VecDeque<ProcTask>, bool)>,
    cv: Condvar,
    started: Mutex<bool>,
    workers: Mutex<Vec<ProcWorkerInfo>>,
    io_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    shutdown: AtomicBool,
}

impl ProcessPoolInner {
    fn new(max_workers: usize) -> Arc<Self> {
        Arc::new(Self {
            max_workers,
            queue: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
            started: Mutex::new(false),
            workers: Mutex::new(Vec::new()),
            io_threads: Mutex::new(Vec::new()),
            shutdown: AtomicBool::new(false),
        })
    }

    fn ensure_started(self: &Arc<Self>) -> Result<(), String> {
        let Ok(mut st) = self.started.lock() else {
            return Err("process pool lock poisoned".to_owned());
        };
        if *st {
            return Ok(());
        }
        // Step 1: Fork all N OS worker processes BEFORE spawning any coordinator threads!
        let mut spawned = Vec::with_capacity(self.max_workers);
        for _ in 0..self.max_workers {
            let (req_rx, req_tx) = os_ipc::create_pipe().map_err(|e| e.to_string())?;
            let (res_rx, res_tx) = os_ipc::create_pipe().map_err(|e| e.to_string())?;
            match os_ipc::fork_process() {
                Ok(0) => {
                    // Child OS worker process: close parent ends + previously spawned parent FDs.
                    os_ipc::close_fd(req_tx);
                    os_ipc::close_fd(res_rx);
                    for prev in &spawned {
                        let w: &ProcWorkerInfo = prev;
                        os_ipc::close_fd(w.req_tx);
                        os_ipc::close_fd(w.res_rx);
                    }
                    worker_child_loop(req_rx, res_tx);
                }
                Ok(pid) => {
                    os_ipc::close_fd(req_rx);
                    os_ipc::close_fd(res_tx);
                    spawned.push(ProcWorkerInfo {
                        pid,
                        req_tx,
                        res_rx,
                    });
                }
                Err(e) => {
                    os_ipc::close_fd(req_rx);
                    os_ipc::close_fd(req_tx);
                    os_ipc::close_fd(res_rx);
                    os_ipc::close_fd(res_tx);
                    return Err(format!("fork failed: {e}"));
                }
            }
        }
        // Step 2: Spawn 1 lightweight I/O coordinator thread per worker process.
        pyc_rt::arena::mark_multi_threaded();
        let mut threads = Vec::with_capacity(spawned.len());
        for w in &spawned {
            let pool = Arc::clone(self);
            let req_tx = w.req_tx;
            let res_rx = w.res_rx;
            threads.push(std::thread::spawn(move || {
                let _tg = PythonThreadGuard::enter();
                frame_enter();
                loop {
                    let task = {
                        let _blk = BlockingScope::enter();
                        let Ok(mut g) = pool.queue.lock() else {
                            break;
                        };
                        loop {
                            if let Some(t) = g.0.pop_front() {
                                break Some(t);
                            }
                            if g.1 {
                                break None;
                            }
                            g = match pool.cv.wait(g) {
                                Ok(guard) => guard,
                                Err(_) => break None,
                            };
                        }
                    };
                    let Some(t) = task else {
                        break;
                    };
                    if !t.fut.try_set_running() {
                        continue;
                    }
                    let reply = {
                        let _blk = BlockingScope::enter();
                        if let Err(e) = os_ipc::write_frame(req_tx, &t.payload) {
                            Err(format!("worker pipe write error: {e}"))
                        } else {
                            match os_ipc::read_frame(res_rx) {
                                Ok(Some(frame)) => Ok(frame),
                                Ok(None) => Err("worker process exited unexpectedly".to_owned()),
                                Err(e) => Err(format!("worker pipe read error: {e}")),
                            }
                        }
                    };
                    match reply {
                        Ok(frame) if !frame.is_empty() => {
                            let tag = frame[0];
                            let body = &frame[1..];
                            if tag == 0 {
                                match pickle_loads_bytes(body) {
                                    Ok(val) => t.fut.finish_with(Some(val), None),
                                    Err(e) => {
                                        let exc = make_exc_instance("UnpicklingError", e);
                                        t.fut.finish_with(None, Some(exc));
                                    }
                                }
                            } else {
                                let (ekind, emsg) = match pickle_loads_bytes(body) {
                                    Ok(tup) => {
                                        let items = collect_seq(tup);
                                        let k = items.first().map_or_else(
                                            || "RuntimeError".to_owned(),
                                            |&v| fmt::py_str(v),
                                        );
                                        let m = items
                                            .get(1)
                                            .map_or_else(String::new, |&v| fmt::py_str(v));
                                        (k, m)
                                    }
                                    Err(e) => ("RuntimeError".to_owned(), e),
                                };
                                let exc = make_exc_instance(&ekind, emsg);
                                t.fut.finish_with(None, Some(exc));
                            }
                        }
                        Ok(_) => {
                            let exc =
                                make_exc_instance("BrokenExecutor", "empty reply from worker");
                            t.fut.finish_with(None, Some(exc));
                        }
                        Err(e) => {
                            let exc = make_exc_instance("BrokenExecutor", e);
                            t.fut.finish_with(None, Some(exc));
                        }
                    }
                }
                frame_exit(PyVal::NONE);
            }));
        }
        if let Ok(mut ws) = self.workers.lock() {
            *ws = spawned;
        }
        if let Ok(mut ts) = self.io_threads.lock() {
            *ts = threads;
        }
        *st = true;
        Ok(())
    }

    fn submit(
        self: &Arc<Self>,
        func: PyVal,
        args: &[PyVal],
        kwargs: &[(String, PyVal)],
    ) -> Result<PyVal, String> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err("cannot schedule new futures after shutdown".to_owned());
        }
        self.ensure_started()?;
        let args_tup = py_tuple_val(args.to_vec());
        let kw_dict = py_dict_val(
            kwargs
                .iter()
                .map(|(k, v)| (py_str_val(k.clone()), *v))
                .collect(),
        );
        let envelope = py_tuple_val(vec![func, args_tup, kw_dict]);
        let payload = pickle_dumps_bytes(envelope)?;
        let fut = FutureHandle::new();
        let fut_val = wrap_future(Arc::clone(&fut));
        if let Ok(mut g) = self.queue.lock() {
            g.0.push_back(ProcTask { payload, fut });
            self.cv.notify_one();
        }
        Ok(fut_val)
    }

    fn shutdown_pool(&self, wait: bool, cancel_futures: bool) {
        self.shutdown.store(true, Ordering::Release);
        let cancelled: Vec<Arc<FutureHandle>> = {
            let Ok(mut g) = self.queue.lock() else {
                return;
            };
            g.1 = true;
            let mut out = Vec::new();
            if cancel_futures {
                while let Some(t) = g.0.pop_front() {
                    out.push(t.fut);
                }
            }
            self.cv.notify_all();
            out
        };
        for f in cancelled {
            if let Ok(mut fg) = f.state.lock()
                && fg.status == FutStatus::Pending
            {
                fg.status = FutStatus::Cancelled;
                f.cv.notify_all();
            }
        }
        if wait {
            let threads = {
                let Ok(mut ts) = self.io_threads.lock() else {
                    return;
                };
                std::mem::take(&mut *ts)
            };
            let workers = {
                let Ok(mut ws) = self.workers.lock() else {
                    return;
                };
                std::mem::take(&mut *ws)
            };
            let _blk = BlockingScope::enter();
            for jh in threads {
                let _ = jh.join();
            }
            for w in workers {
                os_ipc::close_fd(w.req_tx);
                os_ipc::close_fd(w.res_rx);
                let _ = os_ipc::waitpid_blocking(w.pid);
            }
        }
    }
}

fn worker_child_loop(req_rx: i32, res_tx: i32) -> ! {
    while let Ok(Some(frame)) = os_ipc::read_frame(req_rx) {
        let reply = match pickle_loads_bytes(&frame) {
            Ok(env) => {
                let parts = collect_seq(env);
                if parts.len() >= 3 {
                    let func = parts[0];
                    let args = collect_seq(parts[1]);
                    let mut kw = Vec::new();
                    if let Some(did) = parts[2].as_obj() {
                        let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                            PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                            _ => Vec::new(),
                        })
                        .unwrap_or_default();
                        for (k, v) in pairs {
                            kw.push((fmt::py_str(k), v));
                        }
                    }
                    let ret = ops::call_value(func, &args, &kw);
                    if ops::has_exc() {
                        let exc = take_pending_exc();
                        let (ekind, emsg) = exc
                            .as_obj()
                            .and_then(|id| {
                                pyc_rt::arena::with_obj(id, |o| match o {
                                    PyObject::Exception(e) => {
                                        Some((e.type_name.clone(), fmt::py_str(exc)))
                                    }
                                    _ => None,
                                })
                                .flatten()
                            })
                            .unwrap_or_else(|| ("RuntimeError".to_owned(), fmt::py_str(exc)));
                        dec_ref(exc);
                        let mut out = vec![1u8];
                        if let Ok(b) = pickle_dumps_bytes(py_tuple_val(vec![
                            py_str_val(ekind),
                            py_str_val(emsg),
                        ])) {
                            out.extend_from_slice(&b);
                        }
                        out
                    } else {
                        match pickle_dumps_bytes(ret) {
                            Ok(b) => {
                                let mut out = Vec::with_capacity(1 + b.len());
                                out.push(0u8);
                                out.extend_from_slice(&b);
                                out
                            }
                            Err(e) => {
                                let mut out = vec![1u8];
                                if let Ok(b) = pickle_dumps_bytes(py_tuple_val(vec![
                                    py_str_val("PicklingError"),
                                    py_str_val(e),
                                ])) {
                                    out.extend_from_slice(&b);
                                }
                                out
                            }
                        }
                    }
                } else {
                    vec![1u8]
                }
            }
            Err(e) => {
                let mut out = vec![1u8];
                if let Ok(b) = pickle_dumps_bytes(py_tuple_val(vec![
                    py_str_val("UnpicklingError"),
                    py_str_val(e),
                ])) {
                    out.extend_from_slice(&b);
                }
                out
            }
        };
        if os_ipc::write_frame(res_tx, &reply).is_err() {
            break;
        }
    }
    os_ipc::close_fd(req_rx);
    os_ipc::close_fd(res_tx);
    os_ipc::exit_child(0)
}

fn make_executor_map(submit_fn: PyVal) -> PyVal {
    make_fn("Executor.map", move |args, kw| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "map() missing required argument 'fn'");
        };
        let timeout = kw_get(kw, "timeout")
            .filter(|v| !v.is_none())
            .and_then(as_f64);
        let iterables: Vec<Vec<PyVal>> = args[1..].iter().map(|&it| collect_seq(it)).collect();
        if iterables.is_empty() {
            return py_list_val(Vec::new());
        }
        let n = iterables.iter().map(Vec::len).min().unwrap_or(0);
        let mut futs = Vec::with_capacity(n);
        for i in 0..n {
            let mut call_args = Vec::with_capacity(1 + iterables.len());
            call_args.push(func);
            for seq in &iterables {
                call_args.push(seq[i]);
            }
            let f = ops::call_value(submit_fn, &call_args, &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            futs.push(f);
        }
        let mut results = Vec::with_capacity(n);
        for f in futs {
            let res_m = ops::py_getattr(f, "result");
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let r = if let Some(t) = timeout {
                ops::call_value(res_m, &[PyVal::from_float(t)], &[])
            } else {
                ops::call_value(res_m, &[], &[])
            };
            if ops::has_exc() {
                return PyVal::NONE;
            }
            results.push(r);
        }
        py_list_val(results)
    })
}

pub(crate) fn build_concurrent_futures_module() -> PyVal {
    let cancel_err = ensure_exc_subclass("CancelledError", "Exception");
    let timeout_err = ensure_exc_subclass("TimeoutError", "OSError");
    let broken_err = ensure_exc_subclass("BrokenExecutor", "RuntimeError");
    let invalid_err = ensure_exc_subclass("InvalidStateError", "Exception");

    let future_ctor = make_fn("Future", |_, _| wrap_future(FutureHandle::new()));

    let thread_pool_ctor = make_fn("ThreadPoolExecutor", |args, kw| {
        let default_n = std::thread::available_parallelism()
            .map(|n| n.get().min(32))
            .unwrap_or(4);
        let max_workers = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "max_workers"))
            .filter(|v| !v.is_none())
            .and_then(as_i64)
            .map_or(default_n, |n| n.max(1) as usize);
        let pool = ThreadPoolInner::new(max_workers);
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

        let p_sub = Arc::clone(&pool);
        let submit_fn = make_fn("ThreadPoolExecutor.submit", move |sargs, skw| {
            let Some(&func) = sargs.first() else {
                return raise_exc("TypeError", "submit() missing callable");
            };
            match p_sub.submit(func, &sargs[1..], skw) {
                Ok(f) => f,
                Err(e) => raise_exc("RuntimeError", e),
            }
        });
        let map_fn = make_executor_map(submit_fn);
        let p_sd = Arc::clone(&pool);
        let shutdown_fn = make_fn("ThreadPoolExecutor.shutdown", move |sargs, skw| {
            let wait = sargs
                .first()
                .copied()
                .or_else(|| kw_get(skw, "wait"))
                .is_none_or(ops::py_truthy);
            let cancel_f = kw_get(skw, "cancel_futures").is_some_and(ops::py_truthy);
            p_sd.shutdown_pool(wait, cancel_f);
            PyVal::NONE
        });
        let sr_en = Arc::clone(&self_ref);
        let enter_fn = make_fn("__enter__", move |_, _| {
            sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
        });
        let p_ex = Arc::clone(&pool);
        let exit_fn = make_fn("__exit__", move |_, _| {
            p_ex.shutdown_pool(true, false);
            PyVal::FALSE
        });
        let obj = make_native_obj(
            "ThreadPoolExecutor",
            vec![
                ("submit".to_owned(), submit_fn),
                ("map".to_owned(), map_fn),
                ("shutdown".to_owned(), shutdown_fn),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    let process_pool_ctor = make_fn("ProcessPoolExecutor", |args, kw| {
        let default_n = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(2);
        let max_workers = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "max_workers"))
            .filter(|v| !v.is_none())
            .and_then(as_i64)
            .map_or(default_n, |n| n.max(1) as usize);
        let pool = ProcessPoolInner::new(max_workers);
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

        let p_sub = Arc::clone(&pool);
        let submit_fn = make_fn("ProcessPoolExecutor.submit", move |sargs, skw| {
            let Some(&func) = sargs.first() else {
                return raise_exc("TypeError", "submit() missing callable");
            };
            match p_sub.submit(func, &sargs[1..], skw) {
                Ok(f) => f,
                Err(e) => raise_exc("RuntimeError", e),
            }
        });
        let map_fn = make_executor_map(submit_fn);
        let p_sd = Arc::clone(&pool);
        let shutdown_fn = make_fn("ProcessPoolExecutor.shutdown", move |sargs, skw| {
            let wait = sargs
                .first()
                .copied()
                .or_else(|| kw_get(skw, "wait"))
                .is_none_or(ops::py_truthy);
            let cancel_f = kw_get(skw, "cancel_futures").is_some_and(ops::py_truthy);
            p_sd.shutdown_pool(wait, cancel_f);
            PyVal::NONE
        });
        let sr_en = Arc::clone(&self_ref);
        let enter_fn = make_fn("__enter__", move |_, _| {
            sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
        });
        let p_ex = Arc::clone(&pool);
        let exit_fn = make_fn("__exit__", move |_, _| {
            p_ex.shutdown_pool(true, false);
            PyVal::FALSE
        });
        let obj = make_native_obj(
            "ProcessPoolExecutor",
            vec![
                ("submit".to_owned(), submit_fn),
                ("map".to_owned(), map_fn),
                ("shutdown".to_owned(), shutdown_fn),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    let as_completed_fn = make_fn("as_completed", |args, kw| {
        let Some(&fs_val) = args.first() else {
            return raise_exc("TypeError", "as_completed() missing fs");
        };
        let timeout = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "timeout"))
            .filter(|v| !v.is_none())
            .and_then(as_f64)
            .map(|s| Duration::from_secs_f64(s.max(0.0)));
        let deadline = timeout.map(|d| Instant::now() + d);
        let mut pending: Vec<(PyVal, Arc<FutureHandle>)> = Vec::new();
        for f in collect_seq(fs_val) {
            if let Some(h) = extract_payload::<Arc<FutureHandle>>(f) {
                pending.push((f, (*h).clone()));
            }
        }
        let mut finished = Vec::with_capacity(pending.len());
        while !pending.is_empty() {
            let mut progressed = false;
            let mut i = 0;
            while i < pending.len() {
                if pending[i].1.is_done() {
                    let (fv, _) = pending.remove(i);
                    finished.push(fv);
                    progressed = true;
                } else {
                    i += 1;
                }
            }
            if !progressed && !pending.is_empty() {
                if let Some(dl) = deadline
                    && Instant::now() >= dl
                {
                    return raise_exc("TimeoutError", "futures unfinished before timeout");
                }
                let _blk = BlockingScope::enter();
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        py_list_val(finished)
    });

    let wait_fn = make_fn("wait", |args, kw| {
        let Some(&fs_val) = args.first() else {
            return raise_exc("TypeError", "wait() missing fs");
        };
        let timeout = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "timeout"))
            .filter(|v| !v.is_none())
            .and_then(as_f64)
            .map(|s| Duration::from_secs_f64(s.max(0.0)));
        let return_when = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "return_when"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "ALL_COMPLETED".to_owned());
        let deadline = timeout.map(|d| Instant::now() + d);
        let all: Vec<(PyVal, Arc<FutureHandle>)> = collect_seq(fs_val)
            .into_iter()
            .filter_map(|f| extract_payload::<Arc<FutureHandle>>(f).map(|h| (f, (*h).clone())))
            .collect();

        loop {
            let done_cnt = all.iter().filter(|(_, h)| h.is_done()).count();
            let exc_cnt = all
                .iter()
                .filter(|(_, h)| h.state.lock().is_ok_and(|g| g.exc.is_some()))
                .count();
            let satisfied = match return_when.as_str() {
                "FIRST_COMPLETED" => done_cnt > 0 || all.is_empty(),
                "FIRST_EXCEPTION" => exc_cnt > 0 || done_cnt == all.len(),
                _ => done_cnt == all.len(),
            };
            if satisfied {
                break;
            }
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                break;
            }
            let _blk = BlockingScope::enter();
            std::thread::sleep(Duration::from_millis(1));
        }

        let mut done_v = Vec::new();
        let mut not_done_v = Vec::new();
        for (fv, h) in all {
            if h.is_done() {
                done_v.push(fv);
            } else {
                not_done_v.push(fv);
            }
        }
        let done_set = pyc_rt::dict_storage::alloc_set_from_items(done_v);
        let not_done_set = pyc_rt::dict_storage::alloc_set_from_items(not_done_v);
        let tup = py_tuple_val(vec![done_set, not_done_set]);
        make_native_obj(
            "DoneAndNotDoneFutures",
            vec![
                ("done".to_owned(), done_set),
                ("not_done".to_owned(), not_done_set),
                (
                    "__iter__".to_owned(),
                    make_fn("__iter__", move |_, _| ops::py_get_iter(tup)),
                ),
                (
                    "__getitem__".to_owned(),
                    make_fn("__getitem__", move |gargs, _| {
                        ops::py_getitem(tup, gargs.first().copied().unwrap_or(PyVal::NONE))
                    }),
                ),
                (
                    "__len__".to_owned(),
                    make_fn("__len__", |_, _| py_int_val(2)),
                ),
            ],
        )
    });

    make_module(
        "concurrent.futures",
        vec![
            ("Future".to_owned(), future_ctor),
            ("ThreadPoolExecutor".to_owned(), thread_pool_ctor),
            ("ProcessPoolExecutor".to_owned(), process_pool_ctor),
            ("as_completed".to_owned(), as_completed_fn),
            ("wait".to_owned(), wait_fn),
            ("ALL_COMPLETED".to_owned(), py_str_val("ALL_COMPLETED")),
            ("FIRST_COMPLETED".to_owned(), py_str_val("FIRST_COMPLETED")),
            ("FIRST_EXCEPTION".to_owned(), py_str_val("FIRST_EXCEPTION")),
            ("CancelledError".to_owned(), cancel_err),
            ("TimeoutError".to_owned(), timeout_err),
            ("BrokenExecutor".to_owned(), broken_err),
            ("InvalidStateError".to_owned(), invalid_err),
        ],
    )
}

pub(crate) fn build_concurrent_pkg_module() -> PyVal {
    let futures_mod = build_concurrent_futures_module();
    make_module("concurrent", vec![("futures".to_owned(), futures_mod)])
}

// =========================================================================
// multiprocessing & multiprocessing.shared_memory
// =========================================================================

struct ConnFd {
    fd: Mutex<i32>,
}

impl Drop for ConnFd {
    fn drop(&mut self) {
        if let Ok(mut g) = self.fd.lock()
            && *g >= 0
        {
            os_ipc::close_fd(*g);
            *g = -1;
        }
    }
}

fn wrap_pipe_conn(fd: i32) -> PyVal {
    let h = Arc::new(ConnFd { fd: Mutex::new(fd) });
    let h_send = Arc::clone(&h);
    let h_recv = Arc::clone(&h);
    let h_sb = Arc::clone(&h);
    let h_rb = Arc::clone(&h);
    let h_poll = Arc::clone(&h);
    let h_close = Arc::clone(&h);
    let h_fn = Arc::clone(&h);
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sr_en = Arc::clone(&self_ref);
    let h_ex = Arc::clone(&h);

    let obj = make_native_obj(
        "Connection",
        vec![
            (
                "send".to_owned(),
                make_fn("Connection.send", move |args, _| {
                    let obj = args.first().copied().unwrap_or(PyVal::NONE);
                    let bytes = match pickle_dumps_bytes(obj) {
                        Ok(b) => b,
                        Err(e) => return raise_exc("PicklingError", e),
                    };
                    let cur_fd = h_send.fd.lock().map(|g| *g).unwrap_or(-1);
                    if cur_fd < 0 {
                        return raise_exc("OSError", "handle is closed");
                    }
                    let _blk = BlockingScope::enter();
                    match os_ipc::write_frame(cur_fd, &bytes) {
                        Ok(()) => PyVal::NONE,
                        Err(e) => py_io_err(&e),
                    }
                }),
            ),
            (
                "recv".to_owned(),
                make_fn("Connection.recv", move |_, _| {
                    let cur_fd = h_recv.fd.lock().map(|g| *g).unwrap_or(-1);
                    if cur_fd < 0 {
                        return raise_exc("OSError", "handle is closed");
                    }
                    let raw = {
                        let _blk = BlockingScope::enter();
                        os_ipc::read_frame(cur_fd)
                    };
                    match raw {
                        Ok(Some(b)) => match pickle_loads_bytes(&b) {
                            Ok(v) => v,
                            Err(e) => raise_exc("UnpicklingError", e),
                        },
                        Ok(None) => raise_exc("EOFError", ""),
                        Err(e) => py_io_err(&e),
                    }
                }),
            ),
            (
                "send_bytes".to_owned(),
                make_fn("Connection.send_bytes", move |args, _| {
                    let Some(b) = args.first().and_then(|&v| as_bytes_exact(v)) else {
                        return raise_exc("TypeError", "send_bytes() requires bytes");
                    };
                    let cur_fd = h_sb.fd.lock().map(|g| *g).unwrap_or(-1);
                    if cur_fd < 0 {
                        return raise_exc("OSError", "handle is closed");
                    }
                    let _blk = BlockingScope::enter();
                    match os_ipc::write_frame(cur_fd, &b) {
                        Ok(()) => PyVal::NONE,
                        Err(e) => py_io_err(&e),
                    }
                }),
            ),
            (
                "recv_bytes".to_owned(),
                make_fn("Connection.recv_bytes", move |_, _| {
                    let cur_fd = h_rb.fd.lock().map(|g| *g).unwrap_or(-1);
                    if cur_fd < 0 {
                        return raise_exc("OSError", "handle is closed");
                    }
                    let raw = {
                        let _blk = BlockingScope::enter();
                        os_ipc::read_frame(cur_fd)
                    };
                    match raw {
                        Ok(Some(b)) => py_bytes_val(b),
                        Ok(None) => raise_exc("EOFError", ""),
                        Err(e) => py_io_err(&e),
                    }
                }),
            ),
            (
                "poll".to_owned(),
                make_fn("Connection.poll", move |args, _| {
                    let cur_fd = h_poll.fd.lock().map(|g| *g).unwrap_or(-1);
                    if cur_fd < 0 {
                        return PyVal::FALSE;
                    }
                    let ms = match args.first().copied() {
                        None => 0,
                        Some(v) if v.is_none() => -1,
                        Some(v) => (as_f64(v).unwrap_or(0.0).max(0.0) * 1000.0) as i32,
                    };
                    let _blk = BlockingScope::enter();
                    PyVal::from_bool(os_ipc::poll_readable(cur_fd, ms))
                }),
            ),
            (
                "fileno".to_owned(),
                make_fn("Connection.fileno", move |_, _| {
                    py_int_val(i64::from(h_fn.fd.lock().map(|g| *g).unwrap_or(-1)))
                }),
            ),
            (
                "close".to_owned(),
                make_fn("Connection.close", move |_, _| {
                    if let Ok(mut g) = h_close.fd.lock()
                        && *g >= 0
                    {
                        os_ipc::close_fd(*g);
                        *g = -1;
                    }
                    PyVal::NONE
                }),
            ),
            (
                "__enter__".to_owned(),
                make_fn("__enter__", move |_, _| {
                    sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                }),
            ),
            (
                "__exit__".to_owned(),
                make_fn("__exit__", move |_, _| {
                    if let Ok(mut g) = h_ex.fd.lock()
                        && *g >= 0
                    {
                        os_ipc::close_fd(*g);
                        *g = -1;
                    }
                    PyVal::FALSE
                }),
            ),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

struct ProcessState {
    name: String,
    target: PyVal,
    args: Vec<PyVal>,
    kwargs: Vec<(String, PyVal)>,
    pid: Option<i32>,
    exitcode: Option<i32>,
    daemon: bool,
}

impl Drop for ProcessState {
    fn drop(&mut self) {
        dec_ref(self.target);
        for v in self.args.drain(..) {
            dec_ref(v);
        }
        for (_, v) in self.kwargs.drain(..) {
            dec_ref(v);
        }
    }
}

static PROC_SEQ: AtomicU64 = AtomicU64::new(1);
static SHM_SEQ: AtomicU64 = AtomicU64::new(1);

fn make_shared_buf_view(region: Arc<Mutex<os_ipc::SharedRegion>>) -> PyVal {
    let r_len = Arc::clone(&region);
    let r_get = Arc::clone(&region);
    let r_set = Arc::clone(&region);
    let r_bytes = Arc::clone(&region);

    make_native_obj(
        "memoryview",
        vec![
            (
                "__len__".to_owned(),
                make_fn("__len__", move |_, _| {
                    py_int_val(r_len.lock().map(|g| g.len() as i64).unwrap_or(0))
                }),
            ),
            (
                "__getitem__".to_owned(),
                make_fn("__getitem__", move |args, _| {
                    let key = args.first().copied().unwrap_or(PyVal::NONE);
                    let Ok(g) = r_get.lock() else {
                        return raise_exc("ValueError", "shared memory closed");
                    };
                    let total = g.len() as i64;
                    if let Some(mut idx) = as_i64(key) {
                        if idx < 0 {
                            idx += total;
                        }
                        if idx < 0 || idx >= total {
                            return raise_exc("IndexError", "index out of range");
                        }
                        let mut b = [0u8; 1];
                        if !g.read_bytes(idx as usize, &mut b) {
                            return raise_exc("ValueError", "shared memory closed");
                        }
                        return py_int_val(i64::from(b[0]));
                    }
                    if let Some(sid) = key.as_obj() {
                        let sl = pyc_rt::arena::with_obj(sid, |o| match o {
                            PyObject::Slice { start, stop, step } => Some((*start, *stop, *step)),
                            _ => None,
                        })
                        .flatten();
                        if let Some((start, stop, step)) = sl {
                            let st = step.unwrap_or(1);
                            if st != 1 {
                                return raise_exc("ValueError", "slice step must be 1");
                            }
                            let lo = start.map_or(0, |s| {
                                if s < 0 {
                                    (total + s).max(0)
                                } else {
                                    s.min(total)
                                }
                            }) as usize;
                            let hi = stop.map_or(total, |e| {
                                if e < 0 {
                                    (total + e).max(0)
                                } else {
                                    e.min(total)
                                }
                            }) as usize;
                            if hi <= lo {
                                return py_bytes_val(Vec::new());
                            }
                            let mut out = vec![0u8; hi - lo];
                            if !g.read_bytes(lo, &mut out) {
                                return raise_exc("ValueError", "shared memory closed");
                            }
                            return py_bytes_val(out);
                        }
                    }
                    raise_exc("TypeError", "invalid index for SharedMemory.buf")
                }),
            ),
            (
                "__setitem__".to_owned(),
                make_fn("__setitem__", move |args, _| {
                    let key = args.first().copied().unwrap_or(PyVal::NONE);
                    let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                    let Ok(g) = r_set.lock() else {
                        return raise_exc("ValueError", "shared memory closed");
                    };
                    let total = g.len() as i64;
                    if let Some(mut idx) = as_i64(key) {
                        if idx < 0 {
                            idx += total;
                        }
                        if idx < 0 || idx >= total {
                            return raise_exc("IndexError", "index out of range");
                        }
                        let byte = as_i64(val).unwrap_or(0) as u8;
                        if !g.write_bytes(idx as usize, &[byte]) {
                            return raise_exc("ValueError", "shared memory closed");
                        }
                        return PyVal::NONE;
                    }
                    if let Some(sid) = key.as_obj() {
                        let sl = pyc_rt::arena::with_obj(sid, |o| match o {
                            PyObject::Slice { start, stop, step } => Some((*start, *stop, *step)),
                            _ => None,
                        })
                        .flatten();
                        if let Some((start, stop, step)) = sl {
                            let st = step.unwrap_or(1);
                            if st != 1 {
                                return raise_exc("ValueError", "slice step must be 1");
                            }
                            let Some(src) = as_bytes_exact(val) else {
                                return raise_exc("TypeError", "slice assignment requires bytes");
                            };
                            let lo = start.map_or(0, |s| {
                                if s < 0 {
                                    (total + s).max(0)
                                } else {
                                    s.min(total)
                                }
                            }) as usize;
                            let hi = stop.map_or(total, |e| {
                                if e < 0 {
                                    (total + e).max(0)
                                } else {
                                    e.min(total)
                                }
                            }) as usize;
                            if src.len() != hi.saturating_sub(lo) {
                                return raise_exc(
                                    "ValueError",
                                    "cannot modify size of memoryview object",
                                );
                            }
                            if !g.write_bytes(lo, &src) {
                                return raise_exc("ValueError", "shared memory closed");
                            }
                            return PyVal::NONE;
                        }
                    }
                    raise_exc("TypeError", "invalid index for SharedMemory.buf")
                }),
            ),
            (
                "tobytes".to_owned(),
                make_fn("memoryview.tobytes", move |_, _| {
                    let Ok(g) = r_bytes.lock() else {
                        return py_bytes_val(Vec::new());
                    };
                    let mut out = vec![0u8; g.len()];
                    let _ = g.read_bytes(0, &mut out);
                    py_bytes_val(out)
                }),
            ),
        ],
    )
}

pub(crate) fn build_shared_memory_module() -> PyVal {
    let shm_ctor = make_fn("SharedMemory", |args, kw| {
        let name_arg = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .filter(|v| !v.is_none())
            .and_then(as_str_exact);
        let create = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "create"))
            .is_some_and(ops::py_truthy);
        let size = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "size"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let name = name_arg.unwrap_or_else(|| {
            let seq = SHM_SEQ.fetch_add(1, Ordering::Relaxed);
            format!("pyc_shm_{}_{seq}", os_ipc::current_pid())
        });
        let reg = match os_ipc::SharedRegion::open_posix_shm(&name, create, size) {
            Ok(r) => Arc::new(Mutex::new(r)),
            Err(e) => return py_io_err(&e),
        };
        let actual_size = reg.lock().map(|g| g.len() as i64).unwrap_or(size as i64);
        let buf_view = make_shared_buf_view(Arc::clone(&reg));
        let r_close = Arc::clone(&reg);
        let r_unlink = Arc::clone(&reg);
        make_native_obj(
            "SharedMemory",
            vec![
                ("name".to_owned(), py_str_val(name.trim_start_matches('/'))),
                ("size".to_owned(), py_int_val(actual_size)),
                ("buf".to_owned(), buf_view),
                (
                    "close".to_owned(),
                    make_fn("SharedMemory.close", move |_, _| {
                        if let Ok(mut g) = r_close.lock() {
                            g.close();
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "unlink".to_owned(),
                    make_fn("SharedMemory.unlink", move |_, _| {
                        if let Ok(g) = r_unlink.lock()
                            && let Err(e) = g.unlink()
                        {
                            return py_io_err(&e);
                        }
                        PyVal::NONE
                    }),
                ),
            ],
        )
    });
    make_module(
        "multiprocessing.shared_memory",
        vec![("SharedMemory".to_owned(), shm_ctor)],
    )
}

pub(crate) fn build_multiprocessing_module() -> PyVal {
    let start_method = Arc::new(Mutex::new("fork".to_owned()));

    let process_ctor = make_fn("Process", |args, kw| {
        let target = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "target"))
            .unwrap_or(PyVal::NONE);
        let name = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .filter(|v| !v.is_none())
            .and_then(as_str_exact)
            .unwrap_or_else(|| format!("Process-{}", PROC_SEQ.fetch_add(1, Ordering::Relaxed)));
        let pargs = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "args"))
            .filter(|v| !v.is_none())
            .map(collect_seq)
            .unwrap_or_default();
        let mut pkw = Vec::new();
        if let Some(kv) = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "kwargs"))
            .filter(|v| !v.is_none())
            && let Some(did) = kv.as_obj()
        {
            let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
            for (k, v) in pairs {
                inc_ref(v);
                pkw.push((fmt::py_str(k), v));
            }
        }
        let daemon = kw_get(kw, "daemon").is_some_and(ops::py_truthy);
        inc_ref(target);
        for &a in &pargs {
            inc_ref(a);
        }
        let st = Arc::new(Mutex::new(ProcessState {
            name,
            target,
            args: pargs,
            kwargs: pkw,
            pid: None,
            exitcode: None,
            daemon,
        }));

        let s_start = Arc::clone(&st);
        let s_join = Arc::clone(&st);
        let s_alive = Arc::clone(&st);
        let s_term = Arc::clone(&st);
        let s_kill = Arc::clone(&st);
        let s_ga = Arc::clone(&st);
        let s_sa = Arc::clone(&st);

        make_native_obj(
            "Process",
            vec![
                (
                    "start".to_owned(),
                    make_fn("Process.start", move |_, _| {
                        let (target, pargs, pkw) = {
                            let Ok(g) = s_start.lock() else {
                                return raise_exc("RuntimeError", "process lock poisoned");
                            };
                            if g.pid.is_some() {
                                return raise_exc("AssertionError", "cannot start a process twice");
                            }
                            (g.target, g.args.clone(), g.kwargs.clone())
                        };
                        match os_ipc::fork_process() {
                            Ok(0) => {
                                if !target.is_none() {
                                    let _ = ops::call_value(target, &pargs, &pkw);
                                    if ops::has_exc() {
                                        let exc = take_pending_exc();
                                        eprintln!("Process exception: {}", fmt::py_str(exc));
                                        os_ipc::exit_child(1);
                                    }
                                }
                                os_ipc::exit_child(0);
                            }
                            Ok(pid) => {
                                if let Ok(mut g) = s_start.lock() {
                                    g.pid = Some(pid);
                                }
                                PyVal::NONE
                            }
                            Err(e) => py_io_err(&e),
                        }
                    }),
                ),
                (
                    "join".to_owned(),
                    make_fn("Process.join", move |args, kw| {
                        let timeout = args
                            .first()
                            .copied()
                            .or_else(|| kw_get(kw, "timeout"))
                            .filter(|v| !v.is_none())
                            .and_then(as_f64);
                        let pid = match s_join.lock() {
                            Ok(g) => {
                                if g.exitcode.is_some() {
                                    return PyVal::NONE;
                                }
                                match g.pid {
                                    Some(p) => p,
                                    None => {
                                        return raise_exc(
                                            "AssertionError",
                                            "can only join a started process",
                                        );
                                    }
                                }
                            }
                            Err(_) => return PyVal::NONE,
                        };
                        let code = if let Some(t) = timeout {
                            let dl = Instant::now() + Duration::from_secs_f64(t.max(0.0));
                            loop {
                                if let Some(c) = os_ipc::waitpid_nonblocking(pid) {
                                    break Some(c);
                                }
                                if Instant::now() >= dl {
                                    break None;
                                }
                                let _blk = BlockingScope::enter();
                                std::thread::sleep(Duration::from_millis(2));
                            }
                        } else {
                            let _blk = BlockingScope::enter();
                            os_ipc::waitpid_blocking(pid)
                        };
                        if let Some(c) = code
                            && let Ok(mut g) = s_join.lock()
                        {
                            g.exitcode = Some(c);
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "is_alive".to_owned(),
                    make_fn("Process.is_alive", move |_, _| {
                        let Ok(mut g) = s_alive.lock() else {
                            return PyVal::FALSE;
                        };
                        if g.exitcode.is_some() {
                            return PyVal::FALSE;
                        }
                        let Some(pid) = g.pid else {
                            return PyVal::FALSE;
                        };
                        if let Some(c) = os_ipc::waitpid_nonblocking(pid) {
                            g.exitcode = Some(c);
                            PyVal::FALSE
                        } else {
                            PyVal::TRUE
                        }
                    }),
                ),
                (
                    "terminate".to_owned(),
                    make_fn("Process.terminate", move |_, _| {
                        if let Ok(g) = s_term.lock()
                            && let Some(pid) = g.pid
                            && g.exitcode.is_none()
                        {
                            os_ipc::kill_pid(pid, libc::SIGTERM);
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "kill".to_owned(),
                    make_fn("Process.kill", move |_, _| {
                        if let Ok(g) = s_kill.lock()
                            && let Some(pid) = g.pid
                            && g.exitcode.is_none()
                        {
                            os_ipc::kill_pid(pid, libc::SIGKILL);
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "__getattr__".to_owned(),
                    make_fn("Process.__getattr__", move |gargs, _| {
                        let attr = gargs
                            .first()
                            .and_then(|&v| as_str_exact(v))
                            .unwrap_or_default();
                        let Ok(g) = s_ga.lock() else {
                            return raise_exc("AttributeError", attr);
                        };
                        match attr.as_str() {
                            "name" => py_str_val(g.name.clone()),
                            "pid" => g.pid.map_or(PyVal::NONE, |p| py_int_val(i64::from(p))),
                            "exitcode" => {
                                g.exitcode.map_or(PyVal::NONE, |c| py_int_val(i64::from(c)))
                            }
                            "daemon" => PyVal::from_bool(g.daemon),
                            _ => raise_exc(
                                "AttributeError",
                                format!("'Process' object has no attribute '{attr}'"),
                            ),
                        }
                    }),
                ),
                (
                    "__setattr__".to_owned(),
                    make_fn("Process.__setattr__", move |sargs, _| {
                        let attr = sargs
                            .first()
                            .and_then(|&v| as_str_exact(v))
                            .unwrap_or_default();
                        let val = sargs.get(1).copied().unwrap_or(PyVal::NONE);
                        if let Ok(mut g) = s_sa.lock() {
                            match attr.as_str() {
                                "name" => g.name = fmt::py_str(val),
                                "daemon" => g.daemon = ops::py_truthy(val),
                                _ => {}
                            }
                        }
                        PyVal::NONE
                    }),
                ),
            ],
        )
    });

    let pipe_fn = make_fn("Pipe", |_, _| match os_ipc::create_socketpair() {
        Ok((a, b)) => py_tuple_val(vec![wrap_pipe_conn(a), wrap_pipe_conn(b)]),
        Err(e) => py_io_err(&e),
    });

    let queue_ctor = make_fn("Queue", |_, _| {
        let (rx, tx) = match os_ipc::create_pipe() {
            Ok(pair) => pair,
            Err(e) => return py_io_err(&e),
        };
        let rx_h = Arc::new(ConnFd { fd: Mutex::new(rx) });
        let tx_h = Arc::new(ConnFd { fd: Mutex::new(tx) });
        let tx_put = Arc::clone(&tx_h);
        let rx_get = Arc::clone(&rx_h);
        let rx_empty = Arc::clone(&rx_h);
        let rx_close = Arc::clone(&rx_h);
        let tx_close = Arc::clone(&tx_h);

        make_native_obj(
            "Queue",
            vec![
                (
                    "put".to_owned(),
                    make_fn("Queue.put", move |args, _| {
                        let obj = args.first().copied().unwrap_or(PyVal::NONE);
                        let bytes = match pickle_dumps_bytes(obj) {
                            Ok(b) => b,
                            Err(e) => return raise_exc("PicklingError", e),
                        };
                        let Ok(g) = tx_put.fd.lock() else {
                            return raise_exc("OSError", "queue closed");
                        };
                        if *g < 0 {
                            return raise_exc("ValueError", "queue is closed");
                        }
                        let _blk = BlockingScope::enter();
                        match os_ipc::write_frame(*g, &bytes) {
                            Ok(()) => PyVal::NONE,
                            Err(e) => py_io_err(&e),
                        }
                    }),
                ),
                (
                    "get".to_owned(),
                    make_fn("Queue.get", move |args, kw| {
                        let block = args
                            .first()
                            .copied()
                            .or_else(|| kw_get(kw, "block"))
                            .is_none_or(ops::py_truthy);
                        let timeout = args
                            .get(1)
                            .copied()
                            .or_else(|| kw_get(kw, "timeout"))
                            .filter(|v| !v.is_none())
                            .and_then(as_f64);
                        let cur_fd = rx_get.fd.lock().map(|g| *g).unwrap_or(-1);
                        if cur_fd < 0 {
                            return raise_exc("ValueError", "queue is closed");
                        }
                        let ms = if !block {
                            0
                        } else if let Some(t) = timeout {
                            (t.max(0.0) * 1000.0) as i32
                        } else {
                            -1
                        };
                        if ms >= 0 {
                            let _blk = BlockingScope::enter();
                            if !os_ipc::poll_readable(cur_fd, ms) {
                                return raise_exc("Empty", "queue is empty");
                            }
                        }
                        let raw = {
                            let _blk = BlockingScope::enter();
                            os_ipc::read_frame(cur_fd)
                        };
                        match raw {
                            Ok(Some(b)) => match pickle_loads_bytes(&b) {
                                Ok(v) => v,
                                Err(e) => raise_exc("UnpicklingError", e),
                            },
                            Ok(None) => raise_exc("Empty", "queue closed"),
                            Err(e) => py_io_err(&e),
                        }
                    }),
                ),
                (
                    "empty".to_owned(),
                    make_fn("Queue.empty", move |_, _| {
                        let cur_fd = rx_empty.fd.lock().map(|g| *g).unwrap_or(-1);
                        if cur_fd < 0 {
                            return PyVal::TRUE;
                        }
                        PyVal::from_bool(!os_ipc::poll_readable(cur_fd, 0))
                    }),
                ),
                (
                    "close".to_owned(),
                    make_fn("Queue.close", move |_, _| {
                        if let Ok(mut g) = rx_close.fd.lock()
                            && *g >= 0
                        {
                            os_ipc::close_fd(*g);
                            *g = -1;
                        }
                        if let Ok(mut g) = tx_close.fd.lock()
                            && *g >= 0
                        {
                            os_ipc::close_fd(*g);
                            *g = -1;
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "join_thread".to_owned(),
                    make_fn("Queue.join_thread", |_, _| PyVal::NONE),
                ),
            ],
        )
    });

    let value_ctor = make_fn("Value", |args, _| {
        let tc = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_else(|| "i".to_owned());
        let init = args.get(1).copied().unwrap_or(py_int_val(0));
        let reg = match os_ipc::SharedRegion::new_anonymous(8) {
            Ok(r) => Arc::new(Mutex::new(r)),
            Err(e) => return py_io_err(&e),
        };
        let is_float = matches!(tc.as_str(), "f" | "d");
        {
            if let Ok(g) = reg.lock() {
                if is_float {
                    let f = as_f64(init).unwrap_or(0.0);
                    let _ = g.write_bytes(0, &f.to_ne_bytes());
                } else {
                    let n = as_i64(init).unwrap_or(0);
                    let _ = g.write_bytes(0, &n.to_ne_bytes());
                }
            }
        }
        let r_ga = Arc::clone(&reg);
        let r_sa = Arc::clone(&reg);
        make_native_obj(
            "Synchronized",
            vec![
                (
                    "__getattr__".to_owned(),
                    make_fn("Value.__getattr__", move |gargs, _| {
                        let attr = gargs
                            .first()
                            .and_then(|&v| as_str_exact(v))
                            .unwrap_or_default();
                        if attr != "value" {
                            return raise_exc("AttributeError", attr);
                        }
                        let mut buf = [0u8; 8];
                        if let Ok(g) = r_ga.lock() {
                            let _ = g.read_bytes(0, &mut buf);
                        }
                        if is_float {
                            PyVal::from_float(f64::from_ne_bytes(buf))
                        } else {
                            py_int_val(i64::from_ne_bytes(buf))
                        }
                    }),
                ),
                (
                    "__setattr__".to_owned(),
                    make_fn("Value.__setattr__", move |sargs, _| {
                        let attr = sargs
                            .first()
                            .and_then(|&v| as_str_exact(v))
                            .unwrap_or_default();
                        let val = sargs.get(1).copied().unwrap_or(PyVal::NONE);
                        if attr != "value" {
                            return raise_exc("AttributeError", attr);
                        }
                        if let Ok(g) = r_sa.lock() {
                            if is_float {
                                let _ = g.write_bytes(0, &as_f64(val).unwrap_or(0.0).to_ne_bytes());
                            } else {
                                let _ = g.write_bytes(0, &as_i64(val).unwrap_or(0).to_ne_bytes());
                            }
                        }
                        PyVal::NONE
                    }),
                ),
            ],
        )
    });

    let array_ctor = make_fn("Array", |args, _| {
        let tc = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_else(|| "i".to_owned());
        let is_float = matches!(tc.as_str(), "f" | "d");
        let init_arg = args.get(1).copied().unwrap_or(py_int_val(0));
        let (len, init_vals): (usize, Vec<PyVal>) = if let Some(n) = as_i64(init_arg) {
            (n.max(0) as usize, Vec::new())
        } else {
            let seq = collect_seq(init_arg);
            (seq.len(), seq)
        };
        let reg = match os_ipc::SharedRegion::new_anonymous(len.max(1) * 8) {
            Ok(r) => Arc::new(Mutex::new(r)),
            Err(e) => return py_io_err(&e),
        };
        if let Ok(g) = reg.lock() {
            for (i, &v) in init_vals.iter().enumerate() {
                if is_float {
                    let _ = g.write_bytes(i * 8, &as_f64(v).unwrap_or(0.0).to_ne_bytes());
                } else {
                    let _ = g.write_bytes(i * 8, &as_i64(v).unwrap_or(0).to_ne_bytes());
                }
            }
        }
        let r_get = Arc::clone(&reg);
        let r_set = Arc::clone(&reg);
        let r_iter = Arc::clone(&reg);
        make_native_obj(
            "SynchronizedArray",
            vec![
                (
                    "__len__".to_owned(),
                    make_fn("__len__", move |_, _| py_int_val(len as i64)),
                ),
                (
                    "__getitem__".to_owned(),
                    make_fn("__getitem__", move |gargs, _| {
                        let key = gargs.first().copied().unwrap_or(PyVal::NONE);
                        let Some(mut idx) = as_i64(key) else {
                            return raise_exc("TypeError", "Array index must be int");
                        };
                        if idx < 0 {
                            idx += len as i64;
                        }
                        if idx < 0 || idx >= len as i64 {
                            return raise_exc("IndexError", "Array index out of range");
                        }
                        let mut buf = [0u8; 8];
                        if let Ok(g) = r_get.lock() {
                            let _ = g.read_bytes((idx as usize) * 8, &mut buf);
                        }
                        if is_float {
                            PyVal::from_float(f64::from_ne_bytes(buf))
                        } else {
                            py_int_val(i64::from_ne_bytes(buf))
                        }
                    }),
                ),
                (
                    "__setitem__".to_owned(),
                    make_fn("__setitem__", move |sargs, _| {
                        let key = sargs.first().copied().unwrap_or(PyVal::NONE);
                        let val = sargs.get(1).copied().unwrap_or(PyVal::NONE);
                        let Some(mut idx) = as_i64(key) else {
                            return raise_exc("TypeError", "Array index must be int");
                        };
                        if idx < 0 {
                            idx += len as i64;
                        }
                        if idx < 0 || idx >= len as i64 {
                            return raise_exc("IndexError", "Array index out of range");
                        }
                        if let Ok(g) = r_set.lock() {
                            if is_float {
                                let _ = g.write_bytes(
                                    (idx as usize) * 8,
                                    &as_f64(val).unwrap_or(0.0).to_ne_bytes(),
                                );
                            } else {
                                let _ = g.write_bytes(
                                    (idx as usize) * 8,
                                    &as_i64(val).unwrap_or(0).to_ne_bytes(),
                                );
                            }
                        }
                        PyVal::NONE
                    }),
                ),
                (
                    "__iter__".to_owned(),
                    make_fn("__iter__", move |_, _| {
                        let mut vals = Vec::with_capacity(len);
                        if let Ok(g) = r_iter.lock() {
                            for i in 0..len {
                                let mut buf = [0u8; 8];
                                let _ = g.read_bytes(i * 8, &mut buf);
                                vals.push(if is_float {
                                    PyVal::from_float(f64::from_ne_bytes(buf))
                                } else {
                                    py_int_val(i64::from_ne_bytes(buf))
                                });
                            }
                        }
                        ops::py_get_iter(py_list_val(vals))
                    }),
                ),
            ],
        )
    });

    let pool_ctor = make_fn("Pool", |args, kw| {
        let default_n = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(2);
        let procs = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "processes"))
            .filter(|v| !v.is_none())
            .and_then(as_i64)
            .map_or(default_n, |n| n.max(1) as usize);
        let pool = ProcessPoolInner::new(procs);
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

        let p_apply = Arc::clone(&pool);
        let apply_fn = make_fn("Pool.apply", move |aargs, akw| {
            let Some(&func) = aargs.first() else {
                return raise_exc("TypeError", "apply() missing func");
            };
            let fargs = aargs
                .get(1)
                .copied()
                .or_else(|| kw_get(akw, "args"))
                .map(collect_seq)
                .unwrap_or_default();
            match p_apply.submit(func, &fargs, &[]) {
                Ok(fut) => {
                    let rm = ops::py_getattr(fut, "result");
                    ops::call_value(rm, &[], &[])
                }
                Err(e) => raise_exc("RuntimeError", e),
            }
        });
        let p_map = Arc::clone(&pool);
        let map_fn = make_fn("Pool.map", move |margs, _| {
            let Some(&func) = margs.first() else {
                return raise_exc("TypeError", "map() missing func");
            };
            let items = margs.get(1).copied().map(collect_seq).unwrap_or_default();
            let mut futs = Vec::with_capacity(items.len());
            for item in items {
                match p_map.submit(func, &[item], &[]) {
                    Ok(f) => futs.push(f),
                    Err(e) => return raise_exc("RuntimeError", e),
                }
            }
            let mut out = Vec::with_capacity(futs.len());
            for f in futs {
                let rm = ops::py_getattr(f, "result");
                let r = ops::call_value(rm, &[], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                out.push(r);
            }
            py_list_val(out)
        });
        let p_star = Arc::clone(&pool);
        let starmap_fn = make_fn("Pool.starmap", move |margs, _| {
            let Some(&func) = margs.first() else {
                return raise_exc("TypeError", "starmap() missing func");
            };
            let items = margs.get(1).copied().map(collect_seq).unwrap_or_default();
            let mut futs = Vec::with_capacity(items.len());
            for item in items {
                let row = collect_seq(item);
                match p_star.submit(func, &row, &[]) {
                    Ok(f) => futs.push(f),
                    Err(e) => return raise_exc("RuntimeError", e),
                }
            }
            let mut out = Vec::with_capacity(futs.len());
            for f in futs {
                let rm = ops::py_getattr(f, "result");
                let r = ops::call_value(rm, &[], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                out.push(r);
            }
            py_list_val(out)
        });
        let p_close = Arc::clone(&pool);
        let p_join = Arc::clone(&pool);
        let p_term = Arc::clone(&pool);
        let sr_en = Arc::clone(&self_ref);
        let p_ex = Arc::clone(&pool);

        let obj = make_native_obj(
            "Pool",
            vec![
                ("apply".to_owned(), apply_fn),
                ("map".to_owned(), map_fn),
                ("starmap".to_owned(), starmap_fn),
                (
                    "close".to_owned(),
                    make_fn("Pool.close", move |_, _| {
                        p_close.shutdown_pool(false, false);
                        PyVal::NONE
                    }),
                ),
                (
                    "join".to_owned(),
                    make_fn("Pool.join", move |_, _| {
                        p_join.shutdown_pool(true, false);
                        PyVal::NONE
                    }),
                ),
                (
                    "terminate".to_owned(),
                    make_fn("Pool.terminate", move |_, _| {
                        p_term.shutdown_pool(true, true);
                        PyVal::NONE
                    }),
                ),
                (
                    "__enter__".to_owned(),
                    make_fn("__enter__", move |_, _| {
                        sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                    }),
                ),
                (
                    "__exit__".to_owned(),
                    make_fn("__exit__", move |_, _| {
                        p_ex.shutdown_pool(true, false);
                        PyVal::FALSE
                    }),
                ),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    let lock_ctor = make_fn("Lock", |_, _| {
        let th = pyc_rt::hooks::import_module_full("threading");
        let lk = ops::py_getattr(th, "Lock");
        ops::call_value(lk, &[], &[])
    });
    let event_ctor = make_fn("Event", |_, _| {
        let th = pyc_rt::hooks::import_module_full("threading");
        let ev = ops::py_getattr(th, "Event");
        ops::call_value(ev, &[], &[])
    });
    let manager_ctor = make_fn("Manager", |_, _| {
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
        let sr_en = Arc::clone(&self_ref);
        let obj = make_native_obj(
            "SyncManager",
            vec![
                (
                    "dict".to_owned(),
                    make_fn("Manager.dict", |_, _| py_dict_val(Vec::new())),
                ),
                (
                    "list".to_owned(),
                    make_fn("Manager.list", |_, _| py_list_val(Vec::new())),
                ),
                (
                    "shutdown".to_owned(),
                    make_fn("Manager.shutdown", |_, _| PyVal::NONE),
                ),
                (
                    "__enter__".to_owned(),
                    make_fn("__enter__", move |_, _| {
                        sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                    }),
                ),
                (
                    "__exit__".to_owned(),
                    make_fn("__exit__", |_, _| PyVal::FALSE),
                ),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    let cpu_count_fn = make_fn("cpu_count", |_, _| {
        py_int_val(
            std::thread::available_parallelism()
                .map(|n| n.get() as i64)
                .unwrap_or(1),
        )
    });
    let cur_proc_fn = make_fn("current_process", |_, _| {
        make_native_obj(
            "Process",
            vec![
                ("name".to_owned(), py_str_val("MainProcess")),
                (
                    "pid".to_owned(),
                    py_int_val(i64::from(os_ipc::current_pid())),
                ),
                ("daemon".to_owned(), PyVal::FALSE),
            ],
        )
    });
    let sm_get = Arc::clone(&start_method);
    let get_sm_fn = make_fn("get_start_method", move |_, _| {
        py_str_val(
            sm_get
                .lock()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "fork".to_owned()),
        )
    });
    let sm_set = Arc::clone(&start_method);
    let set_sm_fn = make_fn("set_start_method", move |args, _| {
        if let Some(m) = args.first().and_then(|&v| as_str_exact(v))
            && let Ok(mut g) = sm_set.lock()
        {
            *g = m;
        }
        PyVal::NONE
    });

    let shm_mod = build_shared_memory_module();
    let mp_mod_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let mp_ctx = Arc::clone(&mp_mod_ref);
    let get_context_fn = make_fn("get_context", move |_, _| {
        mp_ctx.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let m = make_module(
        "multiprocessing",
        vec![
            ("Process".to_owned(), process_ctor),
            ("Pipe".to_owned(), pipe_fn),
            ("Queue".to_owned(), queue_ctor),
            ("Pool".to_owned(), pool_ctor),
            ("Value".to_owned(), value_ctor),
            ("Array".to_owned(), array_ctor),
            ("Lock".to_owned(), lock_ctor),
            ("RLock".to_owned(), lock_ctor),
            ("Event".to_owned(), event_ctor),
            ("Manager".to_owned(), manager_ctor),
            ("cpu_count".to_owned(), cpu_count_fn),
            ("current_process".to_owned(), cur_proc_fn),
            ("get_start_method".to_owned(), get_sm_fn),
            ("set_start_method".to_owned(), set_sm_fn),
            ("get_context".to_owned(), get_context_fn),
            ("shared_memory".to_owned(), shm_mod),
        ],
    );
    if let Ok(mut g) = mp_mod_ref.lock() {
        *g = Some(m);
    }
    m
}
