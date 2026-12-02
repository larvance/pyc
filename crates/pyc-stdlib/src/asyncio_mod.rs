//! Phase 31 Event-Driven `asyncio` Standard Library Module (100% pure safe Rust).
//!
//! Backed by [`crate::selectors_mod::OsReactor`] (Linux `epoll` + self-pipe wakeup, POSIX `poll`
//! fallback) and [`crate::ssl_mod`] (`rustls` non-blocking TLS). Provides full `EventLoop`,
//! `Future`, `Task`, `TaskGroup` (PEP 654 `ExceptionGroup`), `wait_for`, `wait`, `shield`,
//! `timeout`, `gather`, `sleep`, `Queue`, `Lock`, `Event`, `Semaphore`, `BoundedSemaphore`,
//! `to_thread` / `run_in_executor`, event-driven TCP/TLS `open_connection` / `start_server` /
//! `StreamReader` / `StreamWriter` / `Server`, and `create_subprocess_exec` /
//! `create_subprocess_shell`.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustls::Connection;

use pyc_rt::arena::{BlockingScope, PythonThreadGuard};
use pyc_rt::coro::{self, GenStep};
use pyc_rt::fmt;
use pyc_rt::heap::{
    PyObject, dec_ref, frame_enter, frame_exit, inc_ref, set_thread_exc, with_rt, with_thread,
    with_thread_mut,
};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::selectors_mod::{EVENT_READ, EVENT_WRITE, OsReactor, fileobj_to_fd};
use crate::ssl_mod::{
    SslContextState, build_client_tls_conn, build_server_tls_conn, extract_ssl_context,
    raise_rustls_io_error, tls_alpn_str, tls_cipher_tuple, tls_peercert_val, tls_version_str,
};
use crate::sys_net_mod::{SockInner, extract_socket_handle, sock_io_err, wrap_tcp_stream};
use crate::{
    as_bytes_exact, as_f64, as_i64, as_str_exact, collect_seq, ensure_exc_subclass,
    extract_payload, kw_get, make_exc_instance, make_fn, make_module, make_native_obj,
    make_native_obj_with, pin, py_bytes_val, py_int_val, py_io_err, py_list_val, py_str_val,
    py_tuple_val, raise_exc,
};

const FIRST_COMPLETED: &str = "FIRST_COMPLETED";
const FIRST_EXCEPTION: &str = "FIRST_EXCEPTION";
const ALL_COMPLETED: &str = "ALL_COMPLETED";

const SUBPROC_PIPE: i64 = -1;
const SUBPROC_STDOUT: i64 = -2;
const SUBPROC_DEVNULL: i64 = -3;

static TASK_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static ACTIVE_LOOPS: RefCell<Vec<Arc<LoopState>>> = const { RefCell::new(Vec::new()) };
    static DEFAULT_LOOP: RefCell<Option<Arc<LoopState>>> = const { RefCell::new(None) };
}

// =========================================================================
// Exception Registration Helpers
// =========================================================================

struct AsyncioExcs {
    cancelled: PyVal,
    invalid_state: PyVal,
    timeout: PyVal,
    incomplete_read: PyVal,
    limit_overrun: PyVal,
    queue_empty: PyVal,
    queue_full: PyVal,
    sendfile_unavail: PyVal,
}

fn ensure_asyncio_exceptions() -> AsyncioExcs {
    let cancelled = ensure_exc_subclass("CancelledError", "BaseException");
    let invalid_state = ensure_exc_subclass("InvalidStateError", "Exception");
    let timeout = with_rt(|rt| {
        rt.exc_classes
            .get("TimeoutError")
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    let incomplete_read = ensure_exc_subclass("IncompleteReadError", "EOFError");
    let limit_overrun = ensure_exc_subclass("LimitOverrunError", "Exception");
    let queue_empty = ensure_exc_subclass("QueueEmpty", "Exception");
    let queue_full = ensure_exc_subclass("QueueFull", "Exception");
    let sendfile_unavail = ensure_exc_subclass("SendfileNotAvailableError", "RuntimeError");
    AsyncioExcs {
        cancelled,
        invalid_state,
        timeout,
        incomplete_read,
        limit_overrun,
        queue_empty,
        queue_full,
        sendfile_unavail,
    }
}

fn is_cancelled_error(exc: PyVal) -> bool {
    let cls = ensure_exc_subclass("CancelledError", "BaseException");
    ops::exc_matches(exc, cls)
}

/// Captures the active thread's pending exception with an owned reference BEFORE clearing it
/// (preventing premature refcount drop when `pending_exc` held the sole reference).
#[inline]
fn take_pending_exc() -> PyVal {
    let exc = ops::get_exc();
    pin(exc);
    ops::clear_exc();
    exc
}

fn make_cancelled_exc(msg: Option<&str>) -> PyVal {
    let _ = ensure_exc_subclass("CancelledError", "BaseException");
    make_exc_instance("CancelledError", msg.unwrap_or(""))
}

fn make_incomplete_read_exc(partial: &[u8], expected: Option<usize>) -> PyVal {
    let _ = ensure_exc_subclass("IncompleteReadError", "EOFError");
    let msg = match expected {
        Some(exp) => format!(
            "{} bytes read on a total of {} expected bytes",
            partial.len(),
            exp
        ),
        None => format!(
            "{} bytes read on a total of undefined expected bytes",
            partial.len()
        ),
    };
    let exc = make_exc_instance("IncompleteReadError", msg);
    ops::py_setattr(exc, "partial", py_bytes_val(partial.to_vec()));
    let exp_val = match expected {
        Some(n) => py_int_val(n as i64),
        None => PyVal::NONE,
    };
    ops::py_setattr(exc, "expected", exp_val);
    exc
}

fn make_limit_overrun_exc(msg: &str, consumed: usize) -> PyVal {
    let _ = ensure_exc_subclass("LimitOverrunError", "Exception");
    let exc = make_exc_instance("LimitOverrunError", msg);
    ops::py_setattr(exc, "consumed", py_int_val(consumed as i64));
    exc
}

// =========================================================================
// Event-Driven Reactor Loop State
// =========================================================================

type LoopOnceFn = Box<dyn FnOnce(&Arc<LoopState>) + Send>;
type LoopSharedFn = Arc<dyn Fn(&Arc<LoopState>) + Send + Sync>;
type CancelHookFn = Arc<dyn Fn(Option<&str>) + Send + Sync>;
type TaskCancelFn = Arc<dyn Fn(Option<String>) -> bool + Send + Sync>;

enum ReadyItem {
    PyCallback {
        func: PyVal,
        args: Vec<PyVal>,
        cancelled: Arc<AtomicBool>,
    },
    StepTask(Arc<TaskState>),
    RustFn {
        func: LoopOnceFn,
        cancelled: Arc<AtomicBool>,
    },
}

struct TimerEntry {
    when: Instant,
    seq: u64,
    cancelled: Arc<AtomicBool>,
    item: ReadyItem,
}

impl PartialEq for TimerEntry {
    fn eq(&self, other: &Self) -> bool {
        self.when == other.when && self.seq == other.seq
    }
}
impl Eq for TimerEntry {}

impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimerEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap in `BinaryHeap`.
        other
            .when
            .cmp(&self.when)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

#[derive(Clone)]
enum FdCallback {
    Py(PyVal, Vec<PyVal>),
    Rust(LoopSharedFn),
}

struct LoopData {
    closed: bool,
    running: bool,
    stopping: bool,
    ready: VecDeque<ReadyItem>,
    timers: BinaryHeap<TimerEntry>,
    fd_readers: BTreeMap<i32, FdCallback>,
    fd_writers: BTreeMap<i32, FdCallback>,
    all_tasks: Vec<Arc<TaskState>>,
    next_seq: u64,
}

struct LoopState {
    epoch: Instant,
    reactor: OsReactor,
    data: Mutex<LoopData>,
    current_task: Mutex<Option<Arc<TaskState>>>,
    active_bg_workers: AtomicUsize,
}

struct LoopHandle(Arc<LoopState>);

impl LoopState {
    fn new() -> io::Result<Arc<Self>> {
        let reactor = OsReactor::new()?;
        Ok(Arc::new(Self {
            epoch: Instant::now(),
            reactor,
            data: Mutex::new(LoopData {
                closed: false,
                running: false,
                stopping: false,
                ready: VecDeque::new(),
                timers: BinaryHeap::new(),
                fd_readers: BTreeMap::new(),
                fd_writers: BTreeMap::new(),
                all_tasks: Vec::new(),
                next_seq: 1,
            }),
            current_task: Mutex::new(None),
            active_bg_workers: AtomicUsize::new(0),
        }))
    }

    fn time_secs(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64()
    }

    fn schedule_ready(&self, item: ReadyItem) {
        if let Ok(mut d) = self.data.lock()
            && !d.closed
        {
            d.ready.push_back(item);
        }
    }

    fn schedule_ready_and_wake(&self, item: ReadyItem) {
        self.schedule_ready(item);
        self.reactor.wake();
    }

    fn schedule_rust_from_thread<F>(&self, f: F)
    where
        F: FnOnce(&Arc<LoopState>) + Send + 'static,
    {
        self.schedule_ready_and_wake(ReadyItem::RustFn {
            func: Box::new(f),
            cancelled: Arc::new(AtomicBool::new(false)),
        });
    }

    fn schedule_timer_item(&self, when: Instant, item: ReadyItem, cancelled: Arc<AtomicBool>) {
        if let Ok(mut d) = self.data.lock() {
            if d.closed {
                return;
            }
            let seq = d.next_seq;
            d.next_seq = d.next_seq.wrapping_add(1);
            d.timers.push(TimerEntry {
                when,
                seq,
                cancelled,
                item,
            });
        }
        self.reactor.wake();
    }

    fn schedule_rust_after<F>(&self, delay: Duration, f: F) -> Arc<AtomicBool>
    where
        F: FnOnce(&Arc<LoopState>) + Send + 'static,
    {
        let cancelled = Arc::new(AtomicBool::new(false));
        let when = Instant::now() + delay;
        self.schedule_timer_item(
            when,
            ReadyItem::RustFn {
                func: Box::new(f),
                cancelled: Arc::clone(&cancelled),
            },
            Arc::clone(&cancelled),
        );
        cancelled
    }

    fn update_fd_interest(&self, fd: i32, has_r: bool, has_w: bool) {
        let mut mask = 0u32;
        if has_r {
            mask |= EVENT_READ;
        }
        if has_w {
            mask |= EVENT_WRITE;
        }
        let _ = self.reactor.set_interest(fd, mask);
    }

    fn set_reader(&self, fd: i32, cb: FdCallback) {
        let has_w = if let Ok(mut d) = self.data.lock() {
            d.fd_readers.insert(fd, cb);
            d.fd_writers.contains_key(&fd)
        } else {
            return;
        };
        self.update_fd_interest(fd, true, has_w);
    }

    fn remove_reader(&self, fd: i32) -> bool {
        let (removed, has_w) = if let Ok(mut d) = self.data.lock() {
            let r = d.fd_readers.remove(&fd).is_some();
            (r, d.fd_writers.contains_key(&fd))
        } else {
            return false;
        };
        if removed {
            self.update_fd_interest(fd, false, has_w);
        }
        removed
    }

    fn set_writer(&self, fd: i32, cb: FdCallback) {
        let has_r = if let Ok(mut d) = self.data.lock() {
            d.fd_writers.insert(fd, cb);
            d.fd_readers.contains_key(&fd)
        } else {
            return;
        };
        self.update_fd_interest(fd, has_r, true);
    }

    fn remove_writer(&self, fd: i32) -> bool {
        let (removed, has_r) = if let Ok(mut d) = self.data.lock() {
            let r = d.fd_writers.remove(&fd).is_some();
            (r, d.fd_readers.contains_key(&fd))
        } else {
            return false;
        };
        if removed {
            self.update_fd_interest(fd, has_r, false);
        }
        removed
    }

    fn remove_fd_all(&self, fd: i32) {
        if let Ok(mut d) = self.data.lock() {
            d.fd_readers.remove(&fd);
            d.fd_writers.remove(&fd);
        }
        self.reactor.remove_fd(fd);
    }

    fn register_task(&self, task: &Arc<TaskState>) {
        if let Ok(mut d) = self.data.lock() {
            d.all_tasks.retain(|t| !t.future.is_done());
            d.all_tasks.push(Arc::clone(task));
        }
    }

    fn pending_tasks(&self) -> Vec<Arc<TaskState>> {
        if let Ok(mut d) = self.data.lock() {
            d.all_tasks.retain(|t| !t.future.is_done());
            d.all_tasks.clone()
        } else {
            Vec::new()
        }
    }

    fn get_current_task(&self) -> Option<Arc<TaskState>> {
        self.current_task.lock().ok().and_then(|g| g.clone())
    }

    fn close(&self) {
        if let Ok(mut d) = self.data.lock() {
            if d.closed {
                return;
            }
            d.closed = true;
            d.stopping = true;
            let fds: Vec<i32> = d
                .fd_readers
                .keys()
                .chain(d.fd_writers.keys())
                .copied()
                .collect();
            d.fd_readers.clear();
            d.fd_writers.clear();
            d.ready.clear();
            d.timers.clear();
            d.all_tasks.clear();
            drop(d);
            for fd in fds {
                self.reactor.remove_fd(fd);
            }
        }
    }

    /// Runs a single reactor turn: drain due timers -> wait on `OsReactor` (`epoll`/`poll`)
    /// with exact timeout (zero busy-wait) -> fire ready I/O callbacks -> execute one fair batch
    /// of ready callbacks/tasks. Returns `false` if no work remains at all (idle/stopped).
    fn run_once(self: &Arc<Self>, wait_if_idle: bool) -> bool {
        let now = Instant::now();
        let timeout_ms: i32 = {
            let Ok(mut d) = self.data.lock() else {
                return false;
            };
            while let Some(top) = d.timers.peek() {
                if top.cancelled.load(AtomicOrdering::Acquire) {
                    let _ = d.timers.pop();
                    continue;
                }
                if top.when <= now {
                    if let Some(entry) = d.timers.pop() {
                        d.ready.push_back(entry.item);
                    }
                } else {
                    break;
                }
            }
            if !d.ready.is_empty() || d.stopping {
                0
            } else if let Some(top) = d.timers.peek() {
                let dur = top.when.saturating_duration_since(now);
                let ms = (dur.as_nanos().saturating_add(999_999) / 1_000_000).clamp(1, 60_000);
                ms as i32
            } else if !d.fd_readers.is_empty()
                || !d.fd_writers.is_empty()
                || self.active_bg_workers.load(AtomicOrdering::Acquire) > 0
            {
                5_000
            } else if wait_if_idle {
                // Nothing scheduled, no FDs, no timers, no background workers.
                return false;
            } else {
                return false;
            }
        };

        // Poll the OS reactor; detach from STW GC while blocked in `epoll_wait`/`poll`!
        let events = {
            let _blk = if timeout_ms > 0 {
                Some(BlockingScope::enter())
            } else {
                None
            };
            self.reactor.wait(timeout_ms).unwrap_or_default()
        };

        // Enqueue triggered FD callbacks.
        if !events.is_empty() {
            let mut to_run: Vec<FdCallback> = Vec::new();
            if let Ok(d) = self.data.lock() {
                for (fd, mask) in events {
                    if (mask & EVENT_READ) != 0
                        && let Some(cb) = d.fd_readers.get(&fd)
                    {
                        to_run.push(cb.clone());
                    }
                    if (mask & EVENT_WRITE) != 0
                        && let Some(cb) = d.fd_writers.get(&fd)
                    {
                        to_run.push(cb.clone());
                    }
                }
            }
            for cb in to_run {
                match cb {
                    FdCallback::Py(func, args) => {
                        self.schedule_ready(ReadyItem::PyCallback {
                            func,
                            args,
                            cancelled: Arc::new(AtomicBool::new(false)),
                        });
                    }
                    FdCallback::Rust(f) => {
                        self.schedule_ready(ReadyItem::RustFn {
                            func: Box::new(move |lp| f(lp)),
                            cancelled: Arc::new(AtomicBool::new(false)),
                        });
                    }
                }
            }
        }

        // Drain any timers that became due during `reactor.wait`.
        let now2 = Instant::now();
        let batch: Vec<ReadyItem> = {
            let Ok(mut d) = self.data.lock() else {
                return false;
            };
            while let Some(top) = d.timers.peek() {
                if top.cancelled.load(AtomicOrdering::Acquire) {
                    let _ = d.timers.pop();
                    continue;
                }
                if top.when <= now2 {
                    if let Some(entry) = d.timers.pop() {
                        d.ready.push_back(entry.item);
                    }
                } else {
                    break;
                }
            }
            let n = d.ready.len();
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                if let Some(item) = d.ready.pop_front() {
                    v.push(item);
                }
            }
            v
        };

        for item in batch {
            match item {
                ReadyItem::PyCallback {
                    func,
                    args,
                    cancelled,
                } => {
                    if !cancelled.load(AtomicOrdering::Acquire) {
                        let _ = ops::call_value(func, &args, &[]);
                        if ops::has_exc() {
                            // Unhandled callback exception does not crash loop turn; clear.
                            ops::clear_exc();
                        }
                    }
                }
                ReadyItem::StepTask(task) => {
                    task.step(self);
                }
                ReadyItem::RustFn { func, cancelled } => {
                    if !cancelled.load(AtomicOrdering::Acquire) {
                        func(self);
                        if ops::has_exc() {
                            ops::clear_exc();
                        }
                    }
                }
            }
        }
        true
    }

    fn run_forever(self: &Arc<Self>) -> Result<(), String> {
        {
            let Ok(mut d) = self.data.lock() else {
                return Err("event loop lock poisoned".to_owned());
            };
            if d.closed {
                return Err("Event loop is closed".to_owned());
            }
            if d.running {
                return Err("This event loop is already running".to_owned());
            }
            d.running = true;
            d.stopping = false;
        }
        ACTIVE_LOOPS.with(|st| st.borrow_mut().push(Arc::clone(self)));

        loop {
            let stopping = self.data.lock().ok().map(|d| d.stopping).unwrap_or(true);
            if stopping {
                break;
            }
            if !self.run_once(true) {
                // Idle forever until `stop()` unless nothing can ever wake it; break cleanly.
                let stopping2 = self.data.lock().ok().map(|d| d.stopping).unwrap_or(true);
                if stopping2 {
                    break;
                }
                let _blk = BlockingScope::enter();
                let _ = self.reactor.wait(100);
            }
        }

        ACTIVE_LOOPS.with(|st| {
            let _ = st.borrow_mut().pop();
        });
        if let Ok(mut d) = self.data.lock() {
            d.running = false;
            d.stopping = false;
        }
        Ok(())
    }

    fn run_until_complete(self: &Arc<Self>, fut: &Arc<FutureState>) -> PyVal {
        {
            let Ok(mut d) = self.data.lock() else {
                return raise_exc("RuntimeError", "event loop lock poisoned");
            };
            if d.closed {
                return raise_exc("RuntimeError", "Event loop is closed");
            }
            if d.running {
                return raise_exc("RuntimeError", "This event loop is already running");
            }
            d.running = true;
            d.stopping = false;
        }
        ACTIVE_LOOPS.with(|st| st.borrow_mut().push(Arc::clone(self)));

        let mut stopped_early = false;
        while !fut.is_done() {
            let stopping = self.data.lock().ok().map(|d| d.stopping).unwrap_or(true);
            if stopping {
                stopped_early = true;
                break;
            }
            if !self.run_once(true) {
                if !fut.is_done() {
                    stopped_early = true;
                }
                break;
            }
        }

        ACTIVE_LOOPS.with(|st| {
            let _ = st.borrow_mut().pop();
        });
        if let Ok(mut d) = self.data.lock() {
            d.running = false;
            d.stopping = false;
        }

        if stopped_early && !fut.is_done() {
            return raise_exc(
                "RuntimeError",
                "Event loop stopped before Future completed.",
            );
        }
        fut.get_result_or_raise()
    }
}

fn current_running_loop() -> Option<Arc<LoopState>> {
    ACTIVE_LOOPS.with(|st| st.borrow().last().cloned())
}

fn get_or_create_event_loop() -> Result<Arc<LoopState>, String> {
    if let Some(lp) = current_running_loop() {
        return Ok(lp);
    }
    DEFAULT_LOOP.with(|slot| {
        if let Some(existing) = slot.borrow().as_ref() {
            let is_closed = existing.data.lock().ok().map(|d| d.closed).unwrap_or(true);
            if !is_closed {
                return Ok(Arc::clone(existing));
            }
        }
        let lp = LoopState::new().map_err(|e| format!("failed to initialize event loop: {e}"))?;
        *slot.borrow_mut() = Some(Arc::clone(&lp));
        Ok(lp)
    })
}

fn require_running_loop() -> Result<Arc<LoopState>, PyVal> {
    current_running_loop().ok_or_else(|| raise_exc("RuntimeError", "no running event loop"))
}

// =========================================================================
// First-Class `Future` & `Task`
// =========================================================================

#[derive(Clone)]
enum FutureStatus {
    Pending,
    Finished(PyVal),
    Failed(PyVal),
    Cancelled(Option<String>),
}

struct FutureInner {
    status: FutureStatus,
    done_callbacks: Vec<PyVal>,
    rust_waiters: Vec<LoopOnceFn>,
    self_val: PyVal,
    on_cancel: Option<CancelHookFn>,
    task_cancel_delegate: Option<TaskCancelFn>,
}

struct FutureState {
    loop_state: Arc<LoopState>,
    inner: Mutex<FutureInner>,
}

struct FutureHandle(Arc<FutureState>);
struct FutureWaitToken(Arc<FutureState>);
struct YieldOnceToken;

impl FutureState {
    fn new(loop_state: Arc<LoopState>) -> Arc<Self> {
        Arc::new(Self {
            loop_state,
            inner: Mutex::new(FutureInner {
                status: FutureStatus::Pending,
                done_callbacks: Vec::new(),
                rust_waiters: Vec::new(),
                self_val: PyVal::NONE,
                on_cancel: None,
                task_cancel_delegate: None,
            }),
        })
    }

    fn set_self_val(&self, v: PyVal) {
        if let Ok(mut g) = self.inner.lock() {
            g.self_val = v;
        }
    }

    fn self_val(&self) -> PyVal {
        self.inner
            .lock()
            .ok()
            .map(|g| g.self_val)
            .unwrap_or(PyVal::NONE)
    }

    fn set_on_cancel<F>(&self, f: F)
    where
        F: Fn(Option<&str>) + Send + Sync + 'static,
    {
        if let Ok(mut g) = self.inner.lock() {
            g.on_cancel = Some(Arc::new(f));
        }
    }

    fn set_task_cancel_delegate<F>(&self, f: F)
    where
        F: Fn(Option<String>) -> bool + Send + Sync + 'static,
    {
        if let Ok(mut g) = self.inner.lock() {
            g.task_cancel_delegate = Some(Arc::new(f));
        }
    }

    fn is_done(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .map(|g| !matches!(g.status, FutureStatus::Pending))
            .unwrap_or(true)
    }

    fn is_cancelled(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .map(|g| matches!(g.status, FutureStatus::Cancelled(_)))
            .unwrap_or(false)
    }

    fn finish_with(&self, new_status: FutureStatus) -> bool {
        let (cbs, waiters, self_val) = {
            let Ok(mut g) = self.inner.lock() else {
                return false;
            };
            if !matches!(g.status, FutureStatus::Pending) {
                return false;
            }
            match &new_status {
                FutureStatus::Finished(v) | FutureStatus::Failed(v) => {
                    pin(*v);
                }
                _ => {}
            }
            g.status = new_status;
            (
                std::mem::take(&mut g.done_callbacks),
                std::mem::take(&mut g.rust_waiters),
                g.self_val,
            )
        };
        for w in waiters {
            self.loop_state.schedule_ready(ReadyItem::RustFn {
                func: w,
                cancelled: Arc::new(AtomicBool::new(false)),
            });
        }
        for cb in cbs {
            self.loop_state.schedule_ready(ReadyItem::PyCallback {
                func: cb,
                args: vec![self_val],
                cancelled: Arc::new(AtomicBool::new(false)),
            });
        }
        self.loop_state.reactor.wake();
        true
    }

    fn set_result(&self, val: PyVal) -> Result<(), &'static str> {
        if self.finish_with(FutureStatus::Finished(val)) {
            Ok(())
        } else {
            Err("invalid state")
        }
    }

    fn set_exception(&self, exc: PyVal) -> Result<(), &'static str> {
        if self.finish_with(FutureStatus::Failed(exc)) {
            Ok(())
        } else {
            Err("invalid state")
        }
    }

    fn cancel(&self, msg: Option<String>) -> bool {
        let delegate = self
            .inner
            .lock()
            .ok()
            .and_then(|g| g.task_cancel_delegate.clone());
        if let Some(d) = delegate {
            return d(msg);
        }
        let hook = self.inner.lock().ok().and_then(|g| g.on_cancel.clone());
        if !self.finish_with(FutureStatus::Cancelled(msg.clone())) {
            return false;
        }
        if let Some(h) = hook {
            h(msg.as_deref());
        }
        true
    }

    fn add_rust_waiter<F>(&self, f: F)
    where
        F: FnOnce(&Arc<LoopState>) + Send + 'static,
    {
        let already_done = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if matches!(g.status, FutureStatus::Pending) {
                g.rust_waiters.push(Box::new(f));
                return;
            }
            true
        };
        if already_done {
            self.loop_state.schedule_ready(ReadyItem::RustFn {
                func: Box::new(f),
                cancelled: Arc::new(AtomicBool::new(false)),
            });
        }
    }

    fn add_done_callback(&self, cb: PyVal) {
        pin(cb);
        let done_self = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if matches!(g.status, FutureStatus::Pending) {
                g.done_callbacks.push(cb);
                None
            } else {
                Some(g.self_val)
            }
        };
        if let Some(sv) = done_self {
            self.loop_state.schedule_ready(ReadyItem::PyCallback {
                func: cb,
                args: vec![sv],
                cancelled: Arc::new(AtomicBool::new(false)),
            });
        }
    }

    fn remove_done_callback(&self, cb: PyVal) -> usize {
        let Ok(mut g) = self.inner.lock() else {
            return 0;
        };
        let before = g.done_callbacks.len();
        g.done_callbacks.retain(|&x| x.to_bits() != cb.to_bits());
        before - g.done_callbacks.len()
    }

    fn get_result_or_raise(&self) -> PyVal {
        let st = self
            .inner
            .lock()
            .ok()
            .map(|g| g.status.clone())
            .unwrap_or(FutureStatus::Pending);
        match st {
            FutureStatus::Pending => {
                let _ = ensure_exc_subclass("InvalidStateError", "Exception");
                raise_exc("InvalidStateError", "Result is not set.")
            }
            FutureStatus::Finished(v) => v,
            FutureStatus::Failed(exc) => {
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
            FutureStatus::Cancelled(msg) => {
                let exc = make_cancelled_exc(msg.as_deref());
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
        }
    }

    fn get_exception_or_raise(&self) -> PyVal {
        let st = self
            .inner
            .lock()
            .ok()
            .map(|g| g.status.clone())
            .unwrap_or(FutureStatus::Pending);
        match st {
            FutureStatus::Pending => {
                let _ = ensure_exc_subclass("InvalidStateError", "Exception");
                raise_exc("InvalidStateError", "Exception is not set.")
            }
            FutureStatus::Finished(_) => PyVal::NONE,
            FutureStatus::Failed(exc) => exc,
            FutureStatus::Cancelled(msg) => {
                let exc = make_cancelled_exc(msg.as_deref());
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
        }
    }

    fn status_snapshot(&self) -> FutureStatus {
        self.inner
            .lock()
            .ok()
            .map(|g| g.status.clone())
            .unwrap_or(FutureStatus::Pending)
    }
}

/// Builds the `__await__()` iterator for any `Future` or `Task`.
fn make_future_await_iter(fut: Arc<FutureState>) -> PyVal {
    let f_next = Arc::clone(&fut);
    let next_fn = make_fn("__next__", move |_, _| {
        match f_next.status_snapshot() {
            FutureStatus::Pending => {
                // Yield a wait token so the driving Task registers a waiter on `f_next`.
                make_native_obj_with(
                    "_FutureWaitToken",
                    Vec::new(),
                    FutureWaitToken(Arc::clone(&f_next)),
                )
            }
            FutureStatus::Finished(v) => {
                coro::set_last_stop_value(v);
                PyVal::STOP_ITER
            }
            FutureStatus::Failed(exc) => {
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
            FutureStatus::Cancelled(msg) => {
                let exc = make_cancelled_exc(msg.as_deref());
                inc_ref(exc);
                set_thread_exc(Some(exc));
                PyVal::NONE
            }
        }
    });

    let throw_fn = make_fn("throw", move |args, _| {
        if let Some(&exc) = args.first() {
            inc_ref(exc);
            set_thread_exc(Some(exc));
        }
        PyVal::NONE
    });

    let self_holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sh = Arc::clone(&self_holder);
    let iter_fn = make_fn("__iter__", move |_, _| {
        sh.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let iter_obj = make_native_obj(
        "_FutureIter",
        vec![
            ("__iter__".to_owned(), iter_fn),
            ("__next__".to_owned(), next_fn),
            ("throw".to_owned(), throw_fn),
        ],
    );
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(iter_obj);
    }
    iter_obj
}

fn wrap_future_obj(fut: Arc<FutureState>) -> PyVal {
    let f = Arc::clone(&fut);
    let done_fn = make_fn("done", move |_, _| PyVal::from_bool(f.is_done()));

    let f = Arc::clone(&fut);
    let cancelled_fn = make_fn("cancelled", move |_, _| PyVal::from_bool(f.is_cancelled()));

    let f = Arc::clone(&fut);
    let result_fn = make_fn("result", move |_, _| f.get_result_or_raise());

    let f = Arc::clone(&fut);
    let exception_fn = make_fn("exception", move |_, _| f.get_exception_or_raise());

    let f = Arc::clone(&fut);
    let set_result_fn = make_fn("set_result", move |args, _| {
        let val = args.first().copied().unwrap_or(PyVal::NONE);
        if let Err(msg) = f.set_result(val) {
            let _ = ensure_exc_subclass("InvalidStateError", "Exception");
            return raise_exc("InvalidStateError", msg);
        }
        PyVal::NONE
    });

    let f = Arc::clone(&fut);
    let set_exception_fn = make_fn("set_exception", move |args, _| {
        let Some(&arg) = args.first() else {
            return raise_exc("TypeError", "set_exception() missing 1 required argument");
        };
        let exc = materialize_exc(arg);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if let Err(msg) = f.set_exception(exc) {
            let _ = ensure_exc_subclass("InvalidStateError", "Exception");
            return raise_exc("InvalidStateError", msg);
        }
        PyVal::NONE
    });

    let f = Arc::clone(&fut);
    let cancel_fn = make_fn("cancel", move |args, kw| {
        let msg = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "msg"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        PyVal::from_bool(f.cancel(msg))
    });

    let f = Arc::clone(&fut);
    let add_cb_fn = make_fn("add_done_callback", move |args, _| {
        let Some(&cb) = args.first() else {
            return raise_exc("TypeError", "add_done_callback() missing callback");
        };
        f.add_done_callback(cb);
        PyVal::NONE
    });

    let f = Arc::clone(&fut);
    let rem_cb_fn = make_fn("remove_done_callback", move |args, _| {
        let Some(&cb) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(f.remove_done_callback(cb) as i64)
    });

    let f = Arc::clone(&fut);
    let get_loop_fn = make_fn("get_loop", move |_, _| {
        wrap_loop_obj(Arc::clone(&f.loop_state))
    });

    let f = Arc::clone(&fut);
    let await_fn = make_fn("__await__", move |_, _| {
        make_future_await_iter(Arc::clone(&f))
    });

    let f = Arc::clone(&fut);
    let iter_fn = make_fn("__iter__", move |_, _| {
        make_future_await_iter(Arc::clone(&f))
    });

    let obj = make_native_obj_with(
        "Future",
        vec![
            ("done".to_owned(), done_fn),
            ("cancelled".to_owned(), cancelled_fn),
            ("result".to_owned(), result_fn),
            ("exception".to_owned(), exception_fn),
            ("set_result".to_owned(), set_result_fn),
            ("set_exception".to_owned(), set_exception_fn),
            ("cancel".to_owned(), cancel_fn),
            ("add_done_callback".to_owned(), add_cb_fn),
            ("remove_done_callback".to_owned(), rem_cb_fn),
            ("get_loop".to_owned(), get_loop_fn),
            ("__await__".to_owned(), await_fn),
            ("__iter__".to_owned(), iter_fn),
        ],
        FutureHandle(Arc::clone(&fut)),
    );
    fut.set_self_val(obj);
    obj
}

fn materialize_exc(arg: PyVal) -> PyVal {
    let is_exc = arg.as_obj().is_some_and(|id| {
        pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Exception(_))).unwrap_or(false)
    });
    if is_exc {
        return arg;
    }
    let is_cls = arg.as_obj().is_some_and(|id| {
        pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
    });
    if is_cls {
        return ops::call_value(arg, &[], &[]);
    }
    raise_exc(
        "TypeError",
        "exception must be an Exception class or instance",
    )
}

// =========================================================================
// `Task` (Coroutine Driver with PEP 567 `contextvars` & `CancelledError`)
// =========================================================================

struct TaskInner {
    name: String,
    coro: PyVal,
    context: Vec<(u64, PyVal)>,
    fut_waiter: Option<Arc<FutureState>>,
    must_cancel: bool,
    cancel_msg: Option<String>,
    num_cancels_requested: usize,
    scheduled: bool,
}

struct TaskState {
    future: Arc<FutureState>,
    inner: Mutex<TaskInner>,
}

struct TaskHandle(Arc<TaskState>);

impl TaskState {
    fn spawn(loop_state: Arc<LoopState>, coro_in: PyVal, name: Option<String>) -> Arc<Self> {
        let coro = coro::get_awaitable(coro_in);
        pin(coro);
        let ctx_snap = with_thread(|ts| ts.context_vars.clone());
        for &(_, v) in &ctx_snap {
            pin(v);
        }
        let id = TASK_ID_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let task_name = name.unwrap_or_else(|| format!("Task-{id}"));
        let fut = FutureState::new(Arc::clone(&loop_state));
        let task = Arc::new(Self {
            future: fut,
            inner: Mutex::new(TaskInner {
                name: task_name,
                coro,
                context: ctx_snap,
                fut_waiter: None,
                must_cancel: false,
                cancel_msg: None,
                num_cancels_requested: 0,
                scheduled: true,
            }),
        });
        let weak_task = Arc::downgrade(&task);
        task.future.set_task_cancel_delegate(move |msg| {
            weak_task.upgrade().is_some_and(|t| t.cancel(msg))
        });
        loop_state.register_task(&task);
        loop_state.schedule_ready(ReadyItem::StepTask(Arc::clone(&task)));
        task
    }

    fn cancel(self: &Arc<Self>, msg: Option<String>) -> bool {
        if self.future.is_done() {
            return false;
        }
        let waiter_opt = {
            let Ok(mut g) = self.inner.lock() else {
                return false;
            };
            g.num_cancels_requested += 1;
            g.cancel_msg = msg.clone();
            g.fut_waiter.clone()
        };
        if let Some(waiter) = waiter_opt
            && waiter.cancel(msg.clone())
        {
            return true;
        }
        // Not awaiting a cancellable future (or waiter already completed): mark must_cancel.
        let need_schedule = {
            let Ok(mut g) = self.inner.lock() else {
                return false;
            };
            g.must_cancel = true;
            if !g.scheduled && g.fut_waiter.is_none() {
                g.scheduled = true;
                true
            } else {
                false
            }
        };
        if need_schedule {
            self.future
                .loop_state
                .schedule_ready(ReadyItem::StepTask(Arc::clone(self)));
        }
        true
    }

    fn step(self: &Arc<Self>, loop_state: &Arc<LoopState>) {
        if self.future.is_done() {
            return;
        }
        let (coro, task_ctx, injected_exc) = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            g.scheduled = false;
            g.fut_waiter = None;
            let exc = if g.must_cancel {
                g.must_cancel = false;
                Some(make_cancelled_exc(g.cancel_msg.as_deref()))
            } else {
                None
            };
            (g.coro, std::mem::take(&mut g.context), exc)
        };

        let prev_task = loop_state
            .current_task
            .lock()
            .ok()
            .and_then(|mut cur| cur.replace(Arc::clone(self)));
        let saved_ctx = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, task_ctx));

        let res = coro::step_coro_with_exc(coro, injected_exc);

        let updated_ctx = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, saved_ctx));
        if let Ok(mut cur) = loop_state.current_task.lock() {
            *cur = prev_task;
        }
        if let Ok(mut g) = self.inner.lock() {
            g.context = updated_ctx;
        }

        match res {
            GenStep::Finished(val) => {
                let _ = self.future.finish_with(FutureStatus::Finished(val));
            }
            GenStep::Raised => {
                let exc = take_pending_exc();
                if is_cancelled_error(exc) {
                    let msg = fmt::py_str(exc);
                    let opt = if msg.is_empty() { None } else { Some(msg) };
                    dec_ref(exc);
                    let _ = self.future.finish_with(FutureStatus::Cancelled(opt));
                } else {
                    let _ = self.future.finish_with(FutureStatus::Failed(exc));
                    dec_ref(exc);
                }
            }
            GenStep::Yielded(tok, _) => {
                // 1. Awaited a `Future` or `Task` (via `FutureWaitToken`)!
                if let Some(wait_tok) = extract_payload::<FutureWaitToken>(tok) {
                    let awaited = Arc::clone(&wait_tok.0);
                    let cancel_now = {
                        let Ok(mut g) = self.inner.lock() else {
                            return;
                        };
                        if g.must_cancel {
                            g.must_cancel = false;
                            let m = g.cancel_msg.clone();
                            g.fut_waiter = Some(Arc::clone(&awaited));
                            Some(m)
                        } else {
                            g.fut_waiter = Some(Arc::clone(&awaited));
                            None
                        }
                    };
                    let task_c = Arc::clone(self);
                    awaited.add_rust_waiter(move |lp| {
                        let should_sched = if let Ok(mut g) = task_c.inner.lock() {
                            g.fut_waiter = None;
                            if !g.scheduled {
                                g.scheduled = true;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if should_sched {
                            lp.schedule_ready(ReadyItem::StepTask(task_c));
                        }
                    });
                    if let Some(m) = cancel_now {
                        let _ = awaited.cancel(m);
                    }
                    return;
                }

                // 2. Yielded `YieldOnceToken` (`await asyncio.sleep(0)`) or bare `None`:
                // Schedule onto end of `ready` queue for exact 1-turn CPython interleaving!
                if extract_payload::<YieldOnceToken>(tok).is_some() || tok.is_none() {
                    if let Ok(mut g) = self.inner.lock() {
                        g.scheduled = true;
                    }
                    loop_state.schedule_ready(ReadyItem::StepTask(Arc::clone(self)));
                    return;
                }

                // 3. Legacy `PyObject::AsyncSleep` fallback (if any external code yields one).
                if let Some(id) = tok.as_obj() {
                    let legacy_wake = pyc_rt::arena::with_obj(id, |o| match o {
                        PyObject::AsyncSleep { wake_at, .. } => Some(*wake_at),
                        _ => None,
                    })
                    .flatten();
                    if let Some(when) = legacy_wake {
                        let task_c = Arc::clone(self);
                        loop_state.schedule_timer_item(
                            when,
                            ReadyItem::StepTask(task_c),
                            Arc::new(AtomicBool::new(false)),
                        );
                        return;
                    }
                }

                // Any other yielded value: schedule next turn.
                if let Ok(mut g) = self.inner.lock() {
                    g.scheduled = true;
                }
                loop_state.schedule_ready(ReadyItem::StepTask(Arc::clone(self)));
            }
        }
    }
}

fn wrap_task_obj(task: Arc<TaskState>) -> PyVal {
    let fut = Arc::clone(&task.future);

    let f = Arc::clone(&fut);
    let done_fn = make_fn("done", move |_, _| PyVal::from_bool(f.is_done()));

    let f = Arc::clone(&fut);
    let cancelled_fn = make_fn("cancelled", move |_, _| PyVal::from_bool(f.is_cancelled()));

    let f = Arc::clone(&fut);
    let result_fn = make_fn("result", move |_, _| f.get_result_or_raise());

    let f = Arc::clone(&fut);
    let exception_fn = make_fn("exception", move |_, _| f.get_exception_or_raise());

    let t = Arc::clone(&task);
    let cancel_fn = make_fn("cancel", move |args, kw| {
        let msg = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "msg"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        PyVal::from_bool(t.cancel(msg))
    });

    let t = Arc::clone(&task);
    let cancelling_fn = make_fn("cancelling", move |_, _| {
        let n = t
            .inner
            .lock()
            .ok()
            .map(|g| g.num_cancels_requested)
            .unwrap_or(0);
        py_int_val(n as i64)
    });

    let t = Arc::clone(&task);
    let uncancel_fn = make_fn("uncancel", move |_, _| {
        let n = t
            .inner
            .lock()
            .ok()
            .map(|mut g| {
                if g.num_cancels_requested > 0 {
                    g.num_cancels_requested -= 1;
                }
                g.num_cancels_requested
            })
            .unwrap_or(0);
        py_int_val(n as i64)
    });

    let t = Arc::clone(&task);
    let get_name_fn = make_fn("get_name", move |_, _| {
        let s = t
            .inner
            .lock()
            .ok()
            .map(|g| g.name.clone())
            .unwrap_or_default();
        py_str_val(s)
    });

    let t = Arc::clone(&task);
    let set_name_fn = make_fn("set_name", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = t.inner.lock()
        {
            g.name = fmt::py_str(v);
        }
        PyVal::NONE
    });

    let t = Arc::clone(&task);
    let get_coro_fn = make_fn("get_coro", move |_, _| {
        t.inner.lock().ok().map(|g| g.coro).unwrap_or(PyVal::NONE)
    });

    let f = Arc::clone(&fut);
    let add_cb_fn = make_fn("add_done_callback", move |args, _| {
        if let Some(&cb) = args.first() {
            f.add_done_callback(cb);
        }
        PyVal::NONE
    });

    let f = Arc::clone(&fut);
    let rem_cb_fn = make_fn("remove_done_callback", move |args, _| {
        let Some(&cb) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(f.remove_done_callback(cb) as i64)
    });

    let f = Arc::clone(&fut);
    let get_loop_fn = make_fn("get_loop", move |_, _| {
        wrap_loop_obj(Arc::clone(&f.loop_state))
    });

    let f = Arc::clone(&fut);
    let await_fn = make_fn("__await__", move |_, _| {
        make_future_await_iter(Arc::clone(&f))
    });

    let f = Arc::clone(&fut);
    let iter_fn = make_fn("__iter__", move |_, _| {
        make_future_await_iter(Arc::clone(&f))
    });

    let obj = make_native_obj_with(
        "Task",
        vec![
            ("done".to_owned(), done_fn),
            ("cancelled".to_owned(), cancelled_fn),
            ("result".to_owned(), result_fn),
            ("exception".to_owned(), exception_fn),
            ("cancel".to_owned(), cancel_fn),
            ("cancelling".to_owned(), cancelling_fn),
            ("uncancel".to_owned(), uncancel_fn),
            ("get_name".to_owned(), get_name_fn),
            ("set_name".to_owned(), set_name_fn),
            ("get_coro".to_owned(), get_coro_fn),
            ("add_done_callback".to_owned(), add_cb_fn),
            ("remove_done_callback".to_owned(), rem_cb_fn),
            ("get_loop".to_owned(), get_loop_fn),
            ("__await__".to_owned(), await_fn),
            ("__iter__".to_owned(), iter_fn),
        ],
        TaskHandle(Arc::clone(&task)),
    );
    fut.set_self_val(obj);
    obj
}

fn extract_future(v: PyVal) -> Option<Arc<FutureState>> {
    if let Some(fh) = extract_payload::<FutureHandle>(v) {
        return Some(Arc::clone(&fh.0));
    }
    if let Some(th) = extract_payload::<TaskHandle>(v) {
        return Some(Arc::clone(&th.0.future));
    }
    None
}

fn ensure_future_in(
    loop_state: &Arc<LoopState>,
    aw: PyVal,
) -> Result<(Arc<FutureState>, PyVal), PyVal> {
    if let Some(fut) = extract_future(aw) {
        return Ok((fut, aw));
    }
    let task = TaskState::spawn(Arc::clone(loop_state), aw, None);
    if ops::has_exc() {
        return Err(PyVal::NONE);
    }
    let obj = wrap_task_obj(Arc::clone(&task));
    Ok((Arc::clone(&task.future), obj))
}

/// Builds an awaitable that immediately resolves to `val` without yielding.
fn make_ready_awaitable(val: PyVal) -> PyVal {
    pin(val);
    let next_fn = make_fn("__next__", move |_, _| {
        coro::set_last_stop_value(val);
        PyVal::STOP_ITER
    });
    let holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let h = Arc::clone(&holder);
    let iter_fn = make_fn("__iter__", move |_, _| {
        h.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });
    let iter_obj = make_native_obj(
        "_ReadyAwaitIter",
        vec![
            ("__iter__".to_owned(), iter_fn),
            ("__next__".to_owned(), next_fn),
        ],
    );
    if let Ok(mut g) = holder.lock() {
        *g = Some(iter_obj);
    }
    let await_fn = make_fn("__await__", move |_, _| iter_obj);
    make_native_obj("_ReadyAwaitable", vec![("__await__".to_owned(), await_fn)])
}

/// Builds a 1-turn `asyncio.sleep(0, result)` awaitable matching CPython `__sleep0()`.
fn make_sleep_zero_awaitable(result: PyVal) -> PyVal {
    pin(result);
    let yielded = Arc::new(AtomicBool::new(false));
    let y = Arc::clone(&yielded);
    let next_fn = make_fn("__next__", move |_, _| {
        if !y.swap(true, AtomicOrdering::AcqRel) {
            make_native_obj_with("_YieldOnceToken", Vec::new(), YieldOnceToken)
        } else {
            coro::set_last_stop_value(result);
            PyVal::STOP_ITER
        }
    });
    let throw_fn = make_fn("throw", move |args, _| {
        if let Some(&exc) = args.first() {
            inc_ref(exc);
            set_thread_exc(Some(exc));
        }
        PyVal::NONE
    });
    let holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let h = Arc::clone(&holder);
    let iter_fn = make_fn("__iter__", move |_, _| {
        h.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });
    let iter_obj = make_native_obj(
        "_SleepZeroIter",
        vec![
            ("__iter__".to_owned(), iter_fn),
            ("__next__".to_owned(), next_fn),
            ("throw".to_owned(), throw_fn),
        ],
    );
    if let Ok(mut g) = holder.lock() {
        *g = Some(iter_obj);
    }
    let await_fn = make_fn("__await__", move |_, _| iter_obj);
    make_native_obj("_SleepZero", vec![("__await__".to_owned(), await_fn)])
}

// =========================================================================
// `Handle` & `TimerHandle`
// =========================================================================

fn wrap_handle_obj(cancelled: Arc<AtomicBool>, when_secs: Option<f64>) -> PyVal {
    let c = Arc::clone(&cancelled);
    let cancel_fn = make_fn("cancel", move |_, _| {
        c.store(true, AtomicOrdering::Release);
        PyVal::NONE
    });
    let c = Arc::clone(&cancelled);
    let cancelled_fn = make_fn("cancelled", move |_, _| {
        PyVal::from_bool(c.load(AtomicOrdering::Acquire))
    });
    let mut attrs = vec![
        ("cancel".to_owned(), cancel_fn),
        ("cancelled".to_owned(), cancelled_fn),
    ];
    if let Some(w) = when_secs {
        let when_fn = make_fn("when", move |_, _| PyVal::from_float(w));
        attrs.push(("when".to_owned(), when_fn));
        make_native_obj("TimerHandle", attrs)
    } else {
        make_native_obj("Handle", attrs)
    }
}

// =========================================================================
// `EventLoop` Python Wrapper
// =========================================================================

fn wrap_loop_obj(lp: Arc<LoopState>) -> PyVal {
    let l = Arc::clone(&lp);
    let run_until_fn = make_fn("run_until_complete", move |args, _| {
        let Some(&aw) = args.first() else {
            return raise_exc(
                "TypeError",
                "run_until_complete() missing 1 required positional argument",
            );
        };
        let (fut, _) = match ensure_future_in(&l, aw) {
            Ok(p) => p,
            Err(e) => return e,
        };
        l.run_until_complete(&fut)
    });

    let l = Arc::clone(&lp);
    let run_forever_fn = make_fn("run_forever", move |_, _| {
        if let Err(e) = l.run_forever() {
            return raise_exc("RuntimeError", e);
        }
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let stop_fn = make_fn("stop", move |_, _| {
        if let Ok(mut d) = l.data.lock() {
            d.stopping = true;
        }
        l.reactor.wake();
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let is_running_fn = make_fn("is_running", move |_, _| {
        PyVal::from_bool(l.data.lock().ok().map(|d| d.running).unwrap_or(false))
    });

    let l = Arc::clone(&lp);
    let is_closed_fn = make_fn("is_closed", move |_, _| {
        PyVal::from_bool(l.data.lock().ok().map(|d| d.closed).unwrap_or(true))
    });

    let l = Arc::clone(&lp);
    let close_fn = make_fn("close", move |_, _| {
        l.close();
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let time_fn = make_fn("time", move |_, _| PyVal::from_float(l.time_secs()));

    let l = Arc::clone(&lp);
    let create_future_fn = make_fn("create_future", move |_, _| {
        wrap_future_obj(FutureState::new(Arc::clone(&l)))
    });

    let l = Arc::clone(&lp);
    let create_task_fn = make_fn("create_task", move |args, kw| {
        let Some(&coro) = args.first() else {
            return raise_exc("TypeError", "create_task() missing 1 required argument");
        };
        let name = kw_get(kw, "name").filter(|v| !v.is_none()).map(fmt::py_str);
        let task = TaskState::spawn(Arc::clone(&l), coro, name);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        wrap_task_obj(task)
    });

    let l = Arc::clone(&lp);
    let call_soon_fn = make_fn("call_soon", move |args, _| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "call_soon() missing callback");
        };
        let cb_args: Vec<PyVal> = args[1..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        l.schedule_ready(ReadyItem::PyCallback {
            func,
            args: cb_args,
            cancelled: Arc::clone(&cancelled),
        });
        wrap_handle_obj(cancelled, None)
    });

    let l = Arc::clone(&lp);
    let call_soon_ts_fn = make_fn("call_soon_threadsafe", move |args, _| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "call_soon_threadsafe() missing callback");
        };
        let cb_args: Vec<PyVal> = args[1..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        l.schedule_ready_and_wake(ReadyItem::PyCallback {
            func,
            args: cb_args,
            cancelled: Arc::clone(&cancelled),
        });
        wrap_handle_obj(cancelled, None)
    });

    let l = Arc::clone(&lp);
    let call_later_fn = make_fn("call_later", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "call_later() requires delay and callback");
        }
        let delay = as_f64(args[0]).unwrap_or(0.0).max(0.0);
        let func = args[1];
        let cb_args: Vec<PyVal> = args[2..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        let when = Instant::now() + Duration::from_secs_f64(delay);
        let when_secs = l.time_secs() + delay;
        let cancelled = Arc::new(AtomicBool::new(false));
        l.schedule_timer_item(
            when,
            ReadyItem::PyCallback {
                func,
                args: cb_args,
                cancelled: Arc::clone(&cancelled),
            },
            Arc::clone(&cancelled),
        );
        wrap_handle_obj(cancelled, Some(when_secs))
    });

    let l = Arc::clone(&lp);
    let call_at_fn = make_fn("call_at", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "call_at() requires when and callback");
        }
        let when_secs = as_f64(args[0]).unwrap_or(0.0);
        let delay = (when_secs - l.time_secs()).max(0.0);
        let func = args[1];
        let cb_args: Vec<PyVal> = args[2..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        let when = Instant::now() + Duration::from_secs_f64(delay);
        let cancelled = Arc::new(AtomicBool::new(false));
        l.schedule_timer_item(
            when,
            ReadyItem::PyCallback {
                func,
                args: cb_args,
                cancelled: Arc::clone(&cancelled),
            },
            Arc::clone(&cancelled),
        );
        wrap_handle_obj(cancelled, Some(when_secs))
    });

    let l = Arc::clone(&lp);
    let add_reader_fn = make_fn("add_reader", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "add_reader() requires fd and callback");
        }
        let fd = match fileobj_to_fd(args[0]) {
            Ok(fd) => fd,
            Err(e) => return raise_exc("ValueError", e),
        };
        let func = args[1];
        let cb_args: Vec<PyVal> = args[2..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        l.set_reader(fd, FdCallback::Py(func, cb_args));
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let remove_reader_fn = make_fn("remove_reader", move |args, _| {
        let Some(&fobj) = args.first() else {
            return PyVal::FALSE;
        };
        let Ok(fd) = fileobj_to_fd(fobj) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(l.remove_reader(fd))
    });

    let l = Arc::clone(&lp);
    let add_writer_fn = make_fn("add_writer", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "add_writer() requires fd and callback");
        }
        let fd = match fileobj_to_fd(args[0]) {
            Ok(fd) => fd,
            Err(e) => return raise_exc("ValueError", e),
        };
        let func = args[1];
        let cb_args: Vec<PyVal> = args[2..].to_vec();
        pin(func);
        for &a in &cb_args {
            pin(a);
        }
        l.set_writer(fd, FdCallback::Py(func, cb_args));
        PyVal::NONE
    });

    let l = Arc::clone(&lp);
    let remove_writer_fn = make_fn("remove_writer", move |args, _| {
        let Some(&fobj) = args.first() else {
            return PyVal::FALSE;
        };
        let Ok(fd) = fileobj_to_fd(fobj) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(l.remove_writer(fd))
    });

    let l = Arc::clone(&lp);
    let sock_recv_fn = make_fn("sock_recv", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sock_recv() requires sock and nbytes");
        }
        loop_sock_recv(&l, args[0], as_i64(args[1]).unwrap_or(4096).max(1) as usize)
    });

    let l = Arc::clone(&lp);
    let sock_sendall_fn = make_fn("sock_sendall", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sock_sendall() requires sock and data");
        }
        let Some(data) = as_bytes_exact(args[1]) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        loop_sock_sendall(&l, args[0], data)
    });

    let l = Arc::clone(&lp);
    let sock_connect_fn = make_fn("sock_connect", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sock_connect() requires sock and address");
        }
        loop_sock_connect(&l, args[0], args[1])
    });

    let l = Arc::clone(&lp);
    let sock_accept_fn = make_fn("sock_accept", move |args, _| {
        let Some(&sock_val) = args.first() else {
            return raise_exc("TypeError", "sock_accept() requires sock");
        };
        loop_sock_accept(&l, sock_val)
    });

    let l = Arc::clone(&lp);
    let run_in_exec_fn = make_fn("run_in_executor", move |args, _| {
        if args.len() < 2 {
            return raise_exc(
                "TypeError",
                "run_in_executor() requires executor and func arguments",
            );
        }
        let func = args[1];
        let f_args: Vec<PyVal> = args[2..].to_vec();
        spawn_in_worker_thread(&l, func, f_args, Vec::new())
    });

    let shutdown_ag_fn = make_fn("shutdown_asyncgens", |_, _| {
        make_ready_awaitable(PyVal::NONE)
    });
    let shutdown_exec_fn = make_fn("shutdown_default_executor", |_, _| {
        make_ready_awaitable(PyVal::NONE)
    });

    make_native_obj_with(
        "EventLoop",
        vec![
            ("run_until_complete".to_owned(), run_until_fn),
            ("run_forever".to_owned(), run_forever_fn),
            ("stop".to_owned(), stop_fn),
            ("is_running".to_owned(), is_running_fn),
            ("is_closed".to_owned(), is_closed_fn),
            ("close".to_owned(), close_fn),
            ("time".to_owned(), time_fn),
            ("create_future".to_owned(), create_future_fn),
            ("create_task".to_owned(), create_task_fn),
            ("call_soon".to_owned(), call_soon_fn),
            ("call_soon_threadsafe".to_owned(), call_soon_ts_fn),
            ("call_later".to_owned(), call_later_fn),
            ("call_at".to_owned(), call_at_fn),
            ("add_reader".to_owned(), add_reader_fn),
            ("remove_reader".to_owned(), remove_reader_fn),
            ("add_writer".to_owned(), add_writer_fn),
            ("remove_writer".to_owned(), remove_writer_fn),
            ("sock_recv".to_owned(), sock_recv_fn),
            ("sock_sendall".to_owned(), sock_sendall_fn),
            ("sock_connect".to_owned(), sock_connect_fn),
            ("sock_accept".to_owned(), sock_accept_fn),
            ("run_in_executor".to_owned(), run_in_exec_fn),
            ("shutdown_asyncgens".to_owned(), shutdown_ag_fn),
            ("shutdown_default_executor".to_owned(), shutdown_exec_fn),
        ],
        LoopHandle(lp),
    )
}

// =========================================================================
// Low-Level Event-Driven Socket Ops (`loop.sock_*`)
// =========================================================================

fn sock_raw_fd(sock_val: PyVal) -> Option<i32> {
    fileobj_to_fd(sock_val).ok().filter(|&fd| fd >= 0)
}

fn loop_sock_recv(lp: &Arc<LoopState>, sock_val: PyVal, nbytes: usize) -> PyVal {
    let Some(sock) = extract_socket_handle(sock_val) else {
        return raise_exc("TypeError", "expected socket object");
    };
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    let try_once = move |s: &Arc<Mutex<SockInner>>| -> io::Result<Vec<u8>> {
        let mut g = s
            .lock()
            .map_err(|_| io::Error::other("socket lock poisoned"))?;
        let mut buf = vec![0u8; nbytes];
        let n = match &mut *g {
            SockInner::TcpStream(st) => {
                let _ = st.set_nonblocking(true);
                st.read(&mut buf)?
            }
            #[cfg(unix)]
            SockInner::UnixStream(st) => {
                let _ = st.set_nonblocking(true);
                st.read(&mut buf)?
            }
            _ => return Err(io::Error::other("socket is not connected")),
        };
        buf.truncate(n);
        Ok(buf)
    };

    match try_once(&sock) {
        Ok(b) => {
            let _ = fut.set_result(py_bytes_val(b));
            return fut_obj;
        }
        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
        Err(e) => {
            let _ = fut.set_exception(make_exc_instance("OSError", e.to_string()));
            return fut_obj;
        }
    }

    let Some(fd) = sock_raw_fd(sock_val) else {
        let _ = fut.set_exception(make_exc_instance("OSError", "invalid socket fd"));
        return fut_obj;
    };
    let f_c = Arc::clone(&fut);
    let s_c = Arc::clone(&sock);
    let lp_c = Arc::clone(lp);
    fut.set_on_cancel(move |_| {
        lp_c.remove_reader(fd);
    });
    lp.set_reader(
        fd,
        FdCallback::Rust(Arc::new(move |lp_now| {
            if f_c.is_done() {
                lp_now.remove_reader(fd);
                return;
            }
            match try_once(&s_c) {
                Ok(b) => {
                    lp_now.remove_reader(fd);
                    let _ = f_c.set_result(py_bytes_val(b));
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => {
                    lp_now.remove_reader(fd);
                    let _ = f_c.set_exception(make_exc_instance("OSError", e.to_string()));
                }
            }
        })),
    );
    fut_obj
}

fn loop_sock_sendall(lp: &Arc<LoopState>, sock_val: PyVal, data: Vec<u8>) -> PyVal {
    let Some(sock) = extract_socket_handle(sock_val) else {
        return raise_exc("TypeError", "expected socket object");
    };
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));
    if data.is_empty() {
        let _ = fut.set_result(PyVal::NONE);
        return fut_obj;
    }
    let state = Arc::new(Mutex::new((data, 0usize)));

    let try_step =
        |s: &Arc<Mutex<SockInner>>, st: &Arc<Mutex<(Vec<u8>, usize)>>| -> io::Result<bool> {
            let mut guard = st
                .lock()
                .map_err(|_| io::Error::other("write buffer poisoned"))?;
            let mut sg = s
                .lock()
                .map_err(|_| io::Error::other("socket lock poisoned"))?;
            while guard.1 < guard.0.len() {
                let slice = &guard.0[guard.1..];
                let n = match &mut *sg {
                    SockInner::TcpStream(stream) => {
                        let _ = stream.set_nonblocking(true);
                        stream.write(slice)?
                    }
                    #[cfg(unix)]
                    SockInner::UnixStream(stream) => {
                        let _ = stream.set_nonblocking(true);
                        stream.write(slice)?
                    }
                    _ => return Err(io::Error::other("socket is not connected")),
                };
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "socket write zero",
                    ));
                }
                guard.1 += n;
            }
            Ok(true)
        };

    match try_step(&sock, &state) {
        Ok(true) => {
            let _ = fut.set_result(PyVal::NONE);
            return fut_obj;
        }
        Ok(false) => {}
        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
        Err(e) => {
            let _ = fut.set_exception(make_exc_instance("OSError", e.to_string()));
            return fut_obj;
        }
    }

    let Some(fd) = sock_raw_fd(sock_val) else {
        let _ = fut.set_exception(make_exc_instance("OSError", "invalid socket fd"));
        return fut_obj;
    };
    let f_c = Arc::clone(&fut);
    let s_c = Arc::clone(&sock);
    let st_c = Arc::clone(&state);
    let lp_c = Arc::clone(lp);
    fut.set_on_cancel(move |_| {
        lp_c.remove_writer(fd);
    });
    lp.set_writer(
        fd,
        FdCallback::Rust(Arc::new(move |lp_now| {
            if f_c.is_done() {
                lp_now.remove_writer(fd);
                return;
            }
            match try_step(&s_c, &st_c) {
                Ok(true) => {
                    lp_now.remove_writer(fd);
                    let _ = f_c.set_result(PyVal::NONE);
                }
                Ok(false) => {}
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => {
                    lp_now.remove_writer(fd);
                    let _ = f_c.set_exception(make_exc_instance("OSError", e.to_string()));
                }
            }
        })),
    );
    fut_obj
}

fn loop_sock_connect(lp: &Arc<LoopState>, sock_val: PyVal, addr_val: PyVal) -> PyVal {
    let Some(sock) = extract_socket_handle(sock_val) else {
        return raise_exc("TypeError", "expected socket object");
    };
    let items = collect_seq(addr_val);
    if items.len() < 2 {
        return raise_exc("TypeError", "address must be a (host, port) tuple");
    }
    let host = fmt::py_str(items[0]);
    let port = as_i64(items[1]).unwrap_or(0) as u16;
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    let lp_c = Arc::clone(lp);
    let f_c = Arc::clone(&fut);
    let s_c = Arc::clone(&sock);
    std::thread::spawn(move || {
        let host_r = if host.is_empty() {
            "127.0.0.1".to_owned()
        } else {
            host
        };
        let res = TcpStream::connect((host_r.as_str(), port));
        lp_c.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        lp_c.schedule_rust_from_thread(move |_| match res {
            Ok(stream) => {
                let _ = stream.set_nonblocking(true);
                if let Ok(mut g) = s_c.lock() {
                    *g = SockInner::TcpStream(stream);
                }
                let _ = f_c.set_result(PyVal::NONE);
            }
            Err(e) => {
                let _ = f_c.set_exception(make_exc_instance("OSError", e.to_string()));
            }
        });
    });
    fut_obj
}

fn loop_sock_accept(lp: &Arc<LoopState>, sock_val: PyVal) -> PyVal {
    let Some(sock) = extract_socket_handle(sock_val) else {
        return raise_exc("TypeError", "expected socket object");
    };
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    let try_acc = |s: &Arc<Mutex<SockInner>>| -> io::Result<(TcpStream, SocketAddr)> {
        let g = s
            .lock()
            .map_err(|_| io::Error::other("socket lock poisoned"))?;
        match &*g {
            SockInner::TcpListener(l) => {
                let _ = l.set_nonblocking(true);
                l.accept()
            }
            _ => Err(io::Error::other("socket is not listening")),
        }
    };

    match try_acc(&sock) {
        Ok((stream, addr)) => {
            let _ = stream.set_nonblocking(true);
            let pair = py_tuple_val(vec![
                wrap_tcp_stream(stream),
                py_tuple_val(vec![
                    py_str_val(addr.ip().to_string()),
                    py_int_val(i64::from(addr.port())),
                ]),
            ]);
            let _ = fut.set_result(pair);
            return fut_obj;
        }
        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
        Err(e) => {
            let _ = fut.set_exception(make_exc_instance("OSError", e.to_string()));
            return fut_obj;
        }
    }

    let Some(fd) = sock_raw_fd(sock_val) else {
        let _ = fut.set_exception(make_exc_instance("OSError", "invalid listening socket fd"));
        return fut_obj;
    };
    let f_c = Arc::clone(&fut);
    let s_c = Arc::clone(&sock);
    let lp_c = Arc::clone(lp);
    fut.set_on_cancel(move |_| {
        lp_c.remove_reader(fd);
    });
    lp.set_reader(
        fd,
        FdCallback::Rust(Arc::new(move |lp_now| {
            if f_c.is_done() {
                lp_now.remove_reader(fd);
                return;
            }
            match try_acc(&s_c) {
                Ok((stream, addr)) => {
                    lp_now.remove_reader(fd);
                    let _ = stream.set_nonblocking(true);
                    let pair = py_tuple_val(vec![
                        wrap_tcp_stream(stream),
                        py_tuple_val(vec![
                            py_str_val(addr.ip().to_string()),
                            py_int_val(i64::from(addr.port())),
                        ]),
                    ]);
                    let _ = f_c.set_result(pair);
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => {
                    lp_now.remove_reader(fd);
                    let _ = f_c.set_exception(make_exc_instance("OSError", e.to_string()));
                }
            }
        })),
    );
    fut_obj
}

// =========================================================================
// Thread Offloading (`to_thread`, `run_in_executor`)
// =========================================================================

fn spawn_in_worker_thread(
    lp: &Arc<LoopState>,
    func: PyVal,
    pos_args: Vec<PyVal>,
    kw_args: Vec<(String, PyVal)>,
) -> PyVal {
    let fut = FutureState::new(Arc::clone(lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    pin(func);
    for &a in &pos_args {
        pin(a);
    }
    for &(_, v) in &kw_args {
        pin(v);
    }
    let mod_globals = pyc_rt::hooks::current_globals_frame();
    let ctx_snap = with_thread(|ts| ts.context_vars.clone());
    for &(_, v) in &ctx_snap {
        pin(v);
    }

    pyc_rt::arena::mark_multi_threaded();
    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    let lp_c = Arc::clone(lp);
    let f_c = Arc::clone(&fut);

    std::thread::spawn(move || {
        let _thread_guard = PythonThreadGuard::enter();
        frame_enter();
        pyc_rt::hooks::push_globals_frame_opt(mod_globals);
        let prev_ctx = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, ctx_snap));

        let res = ops::call_value(func, &pos_args, &kw_args);
        let outcome = if ops::has_exc() {
            Err(take_pending_exc())
        } else {
            pin(res);
            Ok(res)
        };

        let _ = with_thread_mut(|ts| std::mem::replace(&mut ts.context_vars, prev_ctx));
        pyc_rt::hooks::pop_globals_frame();
        frame_exit(PyVal::NONE);

        dec_ref(func);
        for a in pos_args {
            dec_ref(a);
        }
        for (_, v) in kw_args {
            dec_ref(v);
        }

        lp_c.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        lp_c.schedule_rust_from_thread(move |_| match outcome {
            Ok(val) => {
                let _ = f_c.set_result(val);
            }
            Err(exc) => {
                let _ = f_c.set_exception(exc);
            }
        });
    });

    fut_obj
}

// =========================================================================
// High-Level Combinators (`gather`, `wait_for`, `wait`, `shield`, `timeout`, `TaskGroup`)
// =========================================================================

fn asyncio_gather_impl(lp: &Arc<LoopState>, aws: &[PyVal], return_exceptions: bool) -> PyVal {
    let outer = FutureState::new(Arc::clone(lp));
    let outer_obj = wrap_future_obj(Arc::clone(&outer));
    if aws.is_empty() {
        let _ = outer.set_result(py_list_val(Vec::new()));
        return outer_obj;
    }

    let mut children: Vec<Arc<FutureState>> = Vec::with_capacity(aws.len());
    for &aw in aws {
        match ensure_future_in(lp, aw) {
            Ok((f, _)) => children.push(f),
            Err(e) => return e,
        }
    }

    let n = children.len();
    let results = Arc::new(Mutex::new(vec![PyVal::NONE; n]));
    let remaining = Arc::new(AtomicUsize::new(n));

    let children_cancel = children.clone();
    outer.set_on_cancel(move |msg| {
        for ch in &children_cancel {
            let _ = ch.cancel(msg.map(str::to_owned));
        }
    });

    for (idx, ch) in children.into_iter().enumerate() {
        let ch_c = Arc::clone(&ch);
        let out_c = Arc::clone(&outer);
        let res_c = Arc::clone(&results);
        let rem_c = Arc::clone(&remaining);
        ch.add_rust_waiter(move |_| {
            if out_c.is_done() {
                return;
            }
            match ch_c.status_snapshot() {
                FutureStatus::Finished(v) => {
                    pin(v);
                    if let Ok(mut g) = res_c.lock() {
                        g[idx] = v;
                    }
                }
                FutureStatus::Failed(exc) => {
                    if return_exceptions {
                        pin(exc);
                        if let Ok(mut g) = res_c.lock() {
                            g[idx] = exc;
                        }
                    } else {
                        let _ = out_c.set_exception(exc);
                        return;
                    }
                }
                FutureStatus::Cancelled(msg) => {
                    if return_exceptions {
                        let ce = make_cancelled_exc(msg.as_deref());
                        pin(ce);
                        if let Ok(mut g) = res_c.lock() {
                            g[idx] = ce;
                        }
                    } else {
                        let _ = out_c.cancel(msg);
                        return;
                    }
                }
                FutureStatus::Pending => return,
            }
            if rem_c.fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
                let items = res_c.lock().ok().map(|g| g.clone()).unwrap_or_default();
                let _ = out_c.set_result(py_list_val(items));
            }
        });
    }

    outer_obj
}

fn asyncio_wait_for_impl(lp: &Arc<LoopState>, aw: PyVal, timeout: Option<f64>) -> PyVal {
    let (inner, _) = match ensure_future_in(lp, aw) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let Some(t) = timeout else {
        return inner.self_val();
    };

    let outer = FutureState::new(Arc::clone(lp));
    let outer_obj = wrap_future_obj(Arc::clone(&outer));
    let timed_out = Arc::new(AtomicBool::new(false));

    if t <= 0.0 {
        if inner.is_done() {
            copy_future_outcome(&inner, &outer);
            return outer_obj;
        }
        timed_out.store(true, AtomicOrdering::Release);
        let _ = inner.cancel(None);
    }

    let timer_cancel = if t > 0.0 {
        let in_c = Arc::clone(&inner);
        let to_c = Arc::clone(&timed_out);
        let out_c = Arc::clone(&outer);
        Some(
            lp.schedule_rust_after(Duration::from_secs_f64(t), move |_| {
                if !out_c.is_done() && !in_c.is_done() {
                    to_c.store(true, AtomicOrdering::Release);
                    let _ = in_c.cancel(None);
                }
            }),
        )
    } else {
        None
    };

    let in_cancel = Arc::clone(&inner);
    let tc_cancel = timer_cancel.clone();
    outer.set_on_cancel(move |msg| {
        if let Some(ref tc) = tc_cancel {
            tc.store(true, AtomicOrdering::Release);
        }
        let _ = in_cancel.cancel(msg.map(str::to_owned));
    });

    let in_w = Arc::clone(&inner);
    let out_w = Arc::clone(&outer);
    let to_w = Arc::clone(&timed_out);
    inner.add_rust_waiter(move |_| {
        if let Some(ref tc) = timer_cancel {
            tc.store(true, AtomicOrdering::Release);
        }
        if out_w.is_done() {
            return;
        }
        if to_w.load(AtomicOrdering::Acquire) {
            let _ = out_w.set_exception(make_exc_instance("TimeoutError", ""));
        } else {
            copy_future_outcome(&in_w, &out_w);
        }
    });

    outer_obj
}

fn copy_future_outcome(src: &FutureState, dst: &FutureState) {
    match src.status_snapshot() {
        FutureStatus::Finished(v) => {
            let _ = dst.set_result(v);
        }
        FutureStatus::Failed(e) => {
            let _ = dst.set_exception(e);
        }
        FutureStatus::Cancelled(m) => {
            let _ = dst.cancel(m);
        }
        FutureStatus::Pending => {}
    }
}

fn asyncio_wait_impl(
    lp: &Arc<LoopState>,
    fs_val: PyVal,
    timeout: Option<f64>,
    return_when: &str,
) -> PyVal {
    let raw_items = collect_seq(fs_val);
    if ops::has_exc() {
        return PyVal::NONE;
    }
    if raw_items.is_empty() {
        return raise_exc("ValueError", "Set of Tasks/Futures is empty.");
    }
    let mut futs: Vec<(Arc<FutureState>, PyVal)> = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        let Some(f) = extract_future(item) else {
            return raise_exc(
                "TypeError",
                "Passing coroutines to asyncio.wait() is forbidden, use tasks explicitly.",
            );
        };
        futs.push((f, item));
    }

    let outer = FutureState::new(Arc::clone(lp));
    let outer_obj = wrap_future_obj(Arc::clone(&outer));
    let mode = return_when.to_owned();

    let finish_wait = |futs_list: &[(Arc<FutureState>, PyVal)], out: &Arc<FutureState>| {
        if out.is_done() {
            return;
        }
        let mut done_items = Vec::new();
        let mut pending_items = Vec::new();
        for (f, pv) in futs_list {
            if f.is_done() {
                done_items.push(*pv);
            } else {
                pending_items.push(*pv);
            }
        }
        let done_set = pyc_rt::dict_storage::alloc_set_from_items(done_items);
        let pend_set = pyc_rt::dict_storage::alloc_set_from_items(pending_items);
        let _ = out.set_result(py_tuple_val(vec![done_set, pend_set]));
    };

    let should_finish = |futs_list: &[(Arc<FutureState>, PyVal)], m: &str| -> bool {
        match m {
            FIRST_COMPLETED => futs_list.iter().any(|(f, _)| f.is_done()),
            FIRST_EXCEPTION => {
                futs_list
                    .iter()
                    .any(|(f, _)| matches!(f.status_snapshot(), FutureStatus::Failed(_)))
                    || futs_list.iter().all(|(f, _)| f.is_done())
            }
            _ => futs_list.iter().all(|(f, _)| f.is_done()),
        }
    };

    if should_finish(&futs, &mode) || timeout.is_some_and(|t| t <= 0.0) {
        finish_wait(&futs, &outer);
        return outer_obj;
    }

    let futs_arc = Arc::new(futs);
    let timer_cancel = timeout.map(|t| {
        let fa = Arc::clone(&futs_arc);
        let out_c = Arc::clone(&outer);
        lp.schedule_rust_after(Duration::from_secs_f64(t), move |_| {
            finish_wait(&fa, &out_c);
        })
    });

    for (f, _) in futs_arc.iter() {
        let fa = Arc::clone(&futs_arc);
        let out_c = Arc::clone(&outer);
        let m_c = mode.clone();
        let tc = timer_cancel.clone();
        f.add_rust_waiter(move |_| {
            if out_c.is_done() {
                return;
            }
            if should_finish(&fa, &m_c) {
                if let Some(ref c) = tc {
                    c.store(true, AtomicOrdering::Release);
                }
                finish_wait(&fa, &out_c);
            }
        });
    }

    outer_obj
}

fn asyncio_shield_impl(lp: &Arc<LoopState>, arg: PyVal) -> PyVal {
    let (inner, _) = match ensure_future_in(lp, arg) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let outer = FutureState::new(Arc::clone(lp));
    let outer_obj = wrap_future_obj(Arc::clone(&outer));
    // Notice: cancelling `outer` does NOT cancel `inner`!
    let in_c = Arc::clone(&inner);
    let out_c = Arc::clone(&outer);
    inner.add_rust_waiter(move |_| {
        if !out_c.is_done() {
            copy_future_outcome(&in_c, &out_c);
        }
    });
    outer_obj
}

fn make_timeout_ctx(delay: Option<f64>) -> PyVal {
    struct TimeoutState {
        delay: Option<f64>,
        expired: AtomicBool,
        timer_cancel: Mutex<Option<Arc<AtomicBool>>>,
        task: Mutex<Option<Arc<TaskState>>>,
    }
    let st = Arc::new(TimeoutState {
        delay,
        expired: AtomicBool::new(false),
        timer_cancel: Mutex::new(None),
        task: Mutex::new(None),
    });
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let s = Arc::clone(&st);
    let sr = Arc::clone(&self_ref);
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let cur_task = lp.get_current_task();
        if let Ok(mut tg) = s.task.lock() {
            *tg = cur_task.clone();
        }
        if let Some(d) = s.delay {
            let s_c = Arc::clone(&s);
            let tc = lp.schedule_rust_after(Duration::from_secs_f64(d.max(0.0)), move |_| {
                s_c.expired.store(true, AtomicOrdering::Release);
                if let Some(ref t) = cur_task {
                    let _ = t.cancel(None);
                }
            });
            if let Ok(mut g) = s.timer_cancel.lock() {
                *g = Some(tc);
            }
        }
        let me = sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        make_ready_awaitable(me)
    });

    let s = Arc::clone(&st);
    let aexit_fn = make_fn("__aexit__", move |args, _| {
        if let Ok(mut g) = s.timer_cancel.lock()
            && let Some(tc) = g.take()
        {
            tc.store(true, AtomicOrdering::Release);
        }
        let exc_val = args.get(1).copied().unwrap_or(PyVal::NONE);
        if s.expired.load(AtomicOrdering::Acquire)
            && !exc_val.is_none()
            && is_cancelled_error(exc_val)
        {
            if let Ok(tg) = s.task.lock()
                && let Some(ref t) = *tg
                && let Ok(mut ti) = t.inner.lock()
                && ti.num_cancels_requested > 0
            {
                ti.num_cancels_requested -= 1;
            }
            let _ = raise_exc("TimeoutError", "");
            return PyVal::NONE;
        }
        make_ready_awaitable(PyVal::FALSE)
    });

    let s = Arc::clone(&st);
    let expired_fn = make_fn("expired", move |_, _| {
        PyVal::from_bool(s.expired.load(AtomicOrdering::Acquire))
    });

    let obj = make_native_obj(
        "Timeout",
        vec![
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
            ("expired".to_owned(), expired_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// `TaskGroup` (PEP 654 `ExceptionGroup` + Automatic Sibling Cancellation)
// =========================================================================

struct TaskGroupInner {
    entered: bool,
    exiting: bool,
    exited: bool,
    aborting: bool,
    parent_cancel_requested: bool,
    parent_task: Option<Arc<TaskState>>,
    loop_state: Option<Arc<LoopState>>,
    tasks: Vec<Arc<TaskState>>,
    errors: Vec<PyVal>,
    exit_waiter: Option<Arc<FutureState>>,
}

struct TaskGroupState {
    inner: Mutex<TaskGroupInner>,
}

impl TaskGroupState {
    fn abort_all(&self) {
        let (to_cancel, parent_to_cancel) = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if g.aborting {
                return;
            }
            g.aborting = true;
            let tasks: Vec<Arc<TaskState>> = g
                .tasks
                .iter()
                .filter(|t| !t.future.is_done())
                .cloned()
                .collect();
            let parent = if !g.exiting && !g.parent_cancel_requested {
                g.parent_cancel_requested = true;
                g.parent_task.clone()
            } else {
                None
            };
            (tasks, parent)
        };
        for t in to_cancel {
            let _ = t.cancel(None);
        }
        if let Some(pt) = parent_to_cancel {
            let _ = pt.cancel(None);
        }
    }

    fn check_exit_complete(&self) {
        let waiter_opt = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if g.tasks.iter().all(|t| t.future.is_done()) {
                g.exit_waiter.take()
            } else {
                None
            }
        };
        if let Some(waiter) = waiter_opt {
            self.finalize_exit_future(&waiter);
        }
    }

    fn finalize_exit_future(&self, waiter: &Arc<FutureState>) {
        let errors = {
            let Ok(mut g) = self.inner.lock() else {
                let _ = waiter.set_result(PyVal::FALSE);
                return;
            };
            g.exited = true;
            std::mem::take(&mut g.errors)
        };
        if errors.is_empty() {
            let _ = waiter.set_result(PyVal::FALSE);
            return;
        }
        let eg_cls = with_rt(|rt| {
            rt.exc_classes
                .get("ExceptionGroup")
                .copied()
                .unwrap_or(PyVal::NONE)
        });
        let msg = py_str_val("unhandled errors in a TaskGroup");
        let list = py_list_val(errors);
        let eg = coro::construct_exception_group(eg_cls, "ExceptionGroup", &[msg, list]);
        if ops::has_exc() {
            let e = take_pending_exc();
            let _ = waiter.set_exception(e);
            dec_ref(e);
        } else {
            let _ = waiter.set_exception(eg);
        }
    }
}

fn make_task_group() -> PyVal {
    let tg = Arc::new(TaskGroupState {
        inner: Mutex::new(TaskGroupInner {
            entered: false,
            exiting: false,
            exited: false,
            aborting: false,
            parent_cancel_requested: false,
            parent_task: None,
            loop_state: None,
            tasks: Vec::new(),
            errors: Vec::new(),
            exit_waiter: None,
        }),
    });
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let st = Arc::clone(&tg);
    let sr = Arc::clone(&self_ref);
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        {
            let Ok(mut g) = st.inner.lock() else {
                return raise_exc("RuntimeError", "TaskGroup lock poisoned");
            };
            if g.entered {
                return raise_exc("RuntimeError", "TaskGroup has already been entered");
            }
            g.entered = true;
            g.parent_task = lp.get_current_task();
            g.loop_state = Some(lp);
        }
        let me = sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        make_ready_awaitable(me)
    });

    let st = Arc::clone(&tg);
    let create_task_fn = make_fn("create_task", move |args, kw| {
        let Some(&coro) = args.first() else {
            return raise_exc("TypeError", "create_task() missing 1 required argument");
        };
        let name = kw_get(kw, "name").filter(|v| !v.is_none()).map(fmt::py_str);
        let lp = {
            let Ok(g) = st.inner.lock() else {
                return raise_exc("RuntimeError", "TaskGroup lock poisoned");
            };
            if !g.entered {
                return raise_exc("RuntimeError", "TaskGroup has not been entered");
            }
            if g.exited {
                return raise_exc("RuntimeError", "TaskGroup is finished");
            }
            match g.loop_state.as_ref() {
                Some(l) => Arc::clone(l),
                None => return raise_exc("RuntimeError", "no running event loop"),
            }
        };
        let task = TaskState::spawn(lp, coro, name);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let task_obj = wrap_task_obj(Arc::clone(&task));
        if let Ok(mut g) = st.inner.lock() {
            g.tasks.push(Arc::clone(&task));
        }

        let st_c = Arc::clone(&st);
        let t_c = Arc::clone(&task);
        task.future.add_rust_waiter(move |_| {
            if let FutureStatus::Failed(exc) = t_c.future.status_snapshot() {
                pin(exc);
                if let Ok(mut g) = st_c.inner.lock() {
                    g.errors.push(exc);
                }
                st_c.abort_all();
            }
            st_c.check_exit_complete();
        });
        task_obj
    });

    let st = Arc::clone(&tg);
    let aexit_fn = make_fn("__aexit__", move |args, _| {
        let exc_val = args.get(1).copied().unwrap_or(PyVal::NONE);
        let (lp, need_abort, all_done, propagate_body_cancel) = {
            let Ok(mut g) = st.inner.lock() else {
                return raise_exc("RuntimeError", "TaskGroup lock poisoned");
            };
            g.exiting = true;
            let mut propagate_cancel = false;
            let mut need_abort = false;
            if !exc_val.is_none() {
                if is_cancelled_error(exc_val) {
                    if g.parent_cancel_requested {
                        // Internal abort cancellation caused by a failing child task; uncancel parent.
                        if let Some(ref pt) = g.parent_task
                            && let Ok(mut ti) = pt.inner.lock()
                            && ti.num_cancels_requested > 0
                        {
                            ti.num_cancels_requested -= 1;
                        }
                    } else {
                        propagate_cancel = true;
                    }
                    need_abort = true;
                } else {
                    pin(exc_val);
                    g.errors.push(exc_val);
                    need_abort = true;
                }
            }
            let all_done = g.tasks.iter().all(|t| t.future.is_done());
            let lp = match g
                .loop_state
                .clone()
                .or_else(current_running_loop)
                .or_else(|| LoopState::new().ok())
            {
                Some(l) => l,
                None => return raise_exc("RuntimeError", "no running event loop"),
            };
            (lp, need_abort, all_done, propagate_cancel)
        };

        if need_abort {
            st.abort_all();
        }

        let waiter = FutureState::new(lp);
        let waiter_obj = wrap_future_obj(Arc::clone(&waiter));

        if all_done {
            if propagate_body_cancel {
                let has_errs = st
                    .inner
                    .lock()
                    .ok()
                    .map(|g| !g.errors.is_empty())
                    .unwrap_or(false);
                if !has_errs {
                    let _ = waiter.set_result(PyVal::FALSE);
                    return waiter_obj;
                }
            }
            st.finalize_exit_future(&waiter);
            return waiter_obj;
        }

        if let Ok(mut g) = st.inner.lock() {
            g.exit_waiter = Some(Arc::clone(&waiter));
        }
        // Re-check immediately in case tasks completed concurrently while aborting.
        st.check_exit_complete();
        waiter_obj
    });

    let obj = make_native_obj(
        "TaskGroup",
        vec![
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
            ("create_task".to_owned(), create_task_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// Async Synchronization Primitives (`Queue`, `Lock`, `Event`, `Semaphore`)
// =========================================================================

fn make_asyncio_queue(maxsize: usize) -> PyVal {
    struct QueueInner {
        maxsize: usize,
        items: VecDeque<PyVal>,
        getters: VecDeque<Arc<FutureState>>,
        putters: VecDeque<(PyVal, Arc<FutureState>)>,
        unfinished: usize,
        join_waiters: Vec<Arc<FutureState>>,
    }

    let q = Arc::new(Mutex::new(QueueInner {
        maxsize,
        items: VecDeque::new(),
        getters: VecDeque::new(),
        putters: VecDeque::new(),
        unfinished: 0,
        join_waiters: Vec::new(),
    }));

    let q_c = Arc::clone(&q);
    let qsize_fn = make_fn("qsize", move |_, _| {
        let n = q_c.lock().ok().map(|g| g.items.len()).unwrap_or(0);
        py_int_val(n as i64)
    });

    let q_c = Arc::clone(&q);
    let empty_fn = make_fn("empty", move |_, _| {
        PyVal::from_bool(q_c.lock().ok().map(|g| g.items.is_empty()).unwrap_or(true))
    });

    let q_c = Arc::clone(&q);
    let full_fn = make_fn("full", move |_, _| {
        let f = q_c
            .lock()
            .ok()
            .map(|g| g.maxsize > 0 && g.items.len() >= g.maxsize)
            .unwrap_or(false);
        PyVal::from_bool(f)
    });

    let q_c = Arc::clone(&q);
    let put_nowait_fn = make_fn("put_nowait", move |args, _| {
        let Some(&item) = args.first() else {
            return raise_exc("TypeError", "put_nowait() missing 1 required argument");
        };
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        if g.maxsize > 0 && g.items.len() >= g.maxsize {
            let _ = ensure_exc_subclass("QueueFull", "Exception");
            return raise_exc("QueueFull", "");
        }
        pin(item);
        g.unfinished += 1;
        while let Some(getter) = g.getters.pop_front() {
            if !getter.is_done() {
                drop(g);
                let _ = getter.set_result(item);
                return PyVal::NONE;
            }
        }
        g.items.push_back(item);
        PyVal::NONE
    });

    let q_c = Arc::clone(&q);
    let put_fn = make_fn("put", move |args, _| {
        let Some(&item) = args.first() else {
            return raise_exc("TypeError", "put() missing 1 required argument");
        };
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        pin(item);
        // Fast path: deliver directly to a waiting getter or push if space available.
        while let Some(getter) = g.getters.pop_front() {
            if !getter.is_done() {
                g.unfinished += 1;
                drop(g);
                let _ = getter.set_result(item);
                return make_ready_awaitable(PyVal::NONE);
            }
        }
        if g.maxsize == 0 || g.items.len() < g.maxsize {
            g.items.push_back(item);
            g.unfinished += 1;
            return make_ready_awaitable(PyVal::NONE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.putters.push_back((item, fut));
        fut_obj
    });

    let q_c = Arc::clone(&q);
    let get_nowait_fn = make_fn("get_nowait", move |_, _| {
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        let Some(item) = g.items.pop_front() else {
            let _ = ensure_exc_subclass("QueueEmpty", "Exception");
            return raise_exc("QueueEmpty", "");
        };
        // Wake one blocked putter if any.
        let mut wake_putter: Option<Arc<FutureState>> = None;
        while let Some((p_item, p_fut)) = g.putters.pop_front() {
            if !p_fut.is_done() {
                g.items.push_back(p_item);
                g.unfinished += 1;
                wake_putter = Some(p_fut);
                break;
            }
        }
        drop(g);
        if let Some(pf) = wake_putter {
            let _ = pf.set_result(PyVal::NONE);
        }
        item
    });

    let q_c = Arc::clone(&q);
    let get_fn = make_fn("get", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        if let Some(item) = g.items.pop_front() {
            let mut wake_putter: Option<Arc<FutureState>> = None;
            while let Some((p_item, p_fut)) = g.putters.pop_front() {
                if !p_fut.is_done() {
                    g.items.push_back(p_item);
                    g.unfinished += 1;
                    wake_putter = Some(p_fut);
                    break;
                }
            }
            drop(g);
            if let Some(pf) = wake_putter {
                let _ = pf.set_result(PyVal::NONE);
            }
            return make_ready_awaitable(item);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.getters.push_back(fut);
        fut_obj
    });

    let q_c = Arc::clone(&q);
    let task_done_fn = make_fn("task_done", move |_, _| {
        let waiters = {
            let Ok(mut g) = q_c.lock() else {
                return raise_exc("RuntimeError", "Queue lock poisoned");
            };
            if g.unfinished == 0 {
                return raise_exc("ValueError", "task_done() called too many times");
            }
            g.unfinished -= 1;
            if g.unfinished == 0 {
                std::mem::take(&mut g.join_waiters)
            } else {
                Vec::new()
            }
        };
        for w in waiters {
            let _ = w.set_result(PyVal::NONE);
        }
        PyVal::NONE
    });

    let q_c = Arc::clone(&q);
    let join_fn = make_fn("join", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = q_c.lock() else {
            return raise_exc("RuntimeError", "Queue lock poisoned");
        };
        if g.unfinished == 0 {
            return make_ready_awaitable(PyVal::NONE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.join_waiters.push(fut);
        fut_obj
    });

    let q_c = Arc::clone(&q);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        if name == "maxsize" {
            return py_int_val(q_c.lock().ok().map(|g| g.maxsize as i64).unwrap_or(0));
        }
        raise_exc(
            "AttributeError",
            format!("'Queue' object has no attribute '{name}'"),
        )
    });

    make_native_obj(
        "Queue",
        vec![
            ("qsize".to_owned(), qsize_fn),
            ("empty".to_owned(), empty_fn),
            ("full".to_owned(), full_fn),
            ("put".to_owned(), put_fn),
            ("put_nowait".to_owned(), put_nowait_fn),
            ("get".to_owned(), get_fn),
            ("get_nowait".to_owned(), get_nowait_fn),
            ("task_done".to_owned(), task_done_fn),
            ("join".to_owned(), join_fn),
            ("__getattr__".to_owned(), getattr_fn),
        ],
    )
}

fn make_asyncio_lock() -> PyVal {
    struct LockInner {
        locked: bool,
        waiters: VecDeque<Arc<FutureState>>,
    }
    let st = Arc::new(Mutex::new(LockInner {
        locked: false,
        waiters: VecDeque::new(),
    }));

    let s = Arc::clone(&st);
    let locked_fn = make_fn("locked", move |_, _| {
        PyVal::from_bool(s.lock().ok().map(|g| g.locked).unwrap_or(false))
    });

    let s = Arc::clone(&st);
    let acquire_fn = make_fn("acquire", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "Lock poisoned");
        };
        if !g.locked {
            g.locked = true;
            return make_ready_awaitable(PyVal::TRUE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.waiters.push_back(fut);
        fut_obj
    });

    let s = Arc::clone(&st);
    let release_fn = make_fn("release", move |_, _| {
        let wake = {
            let Ok(mut g) = s.lock() else {
                return raise_exc("RuntimeError", "Lock poisoned");
            };
            if !g.locked {
                return raise_exc("RuntimeError", "Lock is not acquired.");
            }
            let mut next = None;
            while let Some(w) = g.waiters.pop_front() {
                if !w.is_done() {
                    next = Some(w);
                    break;
                }
            }
            if next.is_none() {
                g.locked = false;
            }
            next
        };
        if let Some(w) = wake {
            let _ = w.set_result(PyVal::TRUE);
        }
        PyVal::NONE
    });

    let acq_c = acquire_fn;
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let aw = ops::call_value(acq_c, &[], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        // Return a Future/awaitable resolving to None once acquired.
        if let Some(f) = extract_future(aw) {
            let out = FutureState::new(Arc::clone(&f.loop_state));
            let out_obj = wrap_future_obj(Arc::clone(&out));
            let out_c = Arc::clone(&out);
            let f_c = Arc::clone(&f);
            f.add_rust_waiter(move |_| match f_c.status_snapshot() {
                FutureStatus::Finished(_) => {
                    let _ = out_c.set_result(PyVal::NONE);
                }
                FutureStatus::Failed(e) => {
                    let _ = out_c.set_exception(e);
                }
                FutureStatus::Cancelled(m) => {
                    let _ = out_c.cancel(m);
                }
                FutureStatus::Pending => {}
            });
            out_obj
        } else {
            make_ready_awaitable(PyVal::NONE)
        }
    });

    let rel_c = release_fn;
    let aexit_fn = make_fn("__aexit__", move |_, _| {
        let _ = ops::call_value(rel_c, &[], &[]);
        make_ready_awaitable(PyVal::FALSE)
    });

    make_native_obj(
        "Lock",
        vec![
            ("locked".to_owned(), locked_fn),
            ("acquire".to_owned(), acquire_fn),
            ("release".to_owned(), release_fn),
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
        ],
    )
}

fn make_asyncio_event() -> PyVal {
    struct EventInner {
        flag: bool,
        waiters: Vec<Arc<FutureState>>,
    }
    let st = Arc::new(Mutex::new(EventInner {
        flag: false,
        waiters: Vec::new(),
    }));

    let s = Arc::clone(&st);
    let is_set_fn = make_fn("is_set", move |_, _| {
        PyVal::from_bool(s.lock().ok().map(|g| g.flag).unwrap_or(false))
    });

    let s = Arc::clone(&st);
    let set_fn = make_fn("set", move |_, _| {
        let waiters = {
            let Ok(mut g) = s.lock() else {
                return PyVal::NONE;
            };
            if g.flag {
                return PyVal::NONE;
            }
            g.flag = true;
            std::mem::take(&mut g.waiters)
        };
        for w in waiters {
            let _ = w.set_result(PyVal::TRUE);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let clear_fn = make_fn("clear", move |_, _| {
        if let Ok(mut g) = s.lock() {
            g.flag = false;
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let wait_fn = make_fn("wait", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "Event poisoned");
        };
        if g.flag {
            return make_ready_awaitable(PyVal::TRUE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.waiters.push(fut);
        fut_obj
    });

    make_native_obj(
        "Event",
        vec![
            ("is_set".to_owned(), is_set_fn),
            ("set".to_owned(), set_fn),
            ("clear".to_owned(), clear_fn),
            ("wait".to_owned(), wait_fn),
        ],
    )
}

fn make_asyncio_semaphore(initial: i64, bound: Option<i64>) -> PyVal {
    if initial < 0 {
        return raise_exc("ValueError", "Semaphore initial value must be >= 0");
    }
    struct SemInner {
        value: i64,
        bound: Option<i64>,
        waiters: VecDeque<Arc<FutureState>>,
    }
    let st = Arc::new(Mutex::new(SemInner {
        value: initial,
        bound,
        waiters: VecDeque::new(),
    }));

    let s = Arc::clone(&st);
    let locked_fn = make_fn("locked", move |_, _| {
        PyVal::from_bool(s.lock().ok().map(|g| g.value == 0).unwrap_or(true))
    });

    let s = Arc::clone(&st);
    let acquire_fn = make_fn("acquire", move |_, _| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "Semaphore poisoned");
        };
        if g.value > 0 {
            g.value -= 1;
            return make_ready_awaitable(PyVal::TRUE);
        }
        let fut = FutureState::new(lp);
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        g.waiters.push_back(fut);
        fut_obj
    });

    let s = Arc::clone(&st);
    let release_fn = make_fn("release", move |_, _| {
        let wake = {
            let Ok(mut g) = s.lock() else {
                return raise_exc("RuntimeError", "Semaphore poisoned");
            };
            let mut next = None;
            while let Some(w) = g.waiters.pop_front() {
                if !w.is_done() {
                    next = Some(w);
                    break;
                }
            }
            if next.is_none() {
                if let Some(b) = g.bound
                    && g.value >= b
                {
                    return raise_exc("ValueError", "BoundedSemaphore released too many times");
                }
                g.value += 1;
            }
            next
        };
        if let Some(w) = wake {
            let _ = w.set_result(PyVal::TRUE);
        }
        PyVal::NONE
    });

    let acq_c = acquire_fn;
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let aw = ops::call_value(acq_c, &[], &[]);
        if let Some(f) = extract_future(aw) {
            let out = FutureState::new(Arc::clone(&f.loop_state));
            let out_obj = wrap_future_obj(Arc::clone(&out));
            let out_c = Arc::clone(&out);
            let f_c = Arc::clone(&f);
            f.add_rust_waiter(move |_| match f_c.status_snapshot() {
                FutureStatus::Finished(_) => {
                    let _ = out_c.set_result(PyVal::NONE);
                }
                FutureStatus::Failed(e) => {
                    let _ = out_c.set_exception(e);
                }
                FutureStatus::Cancelled(m) => {
                    let _ = out_c.cancel(m);
                }
                FutureStatus::Pending => {}
            });
            out_obj
        } else {
            make_ready_awaitable(PyVal::NONE)
        }
    });

    let rel_c = release_fn;
    let aexit_fn = make_fn("__aexit__", move |_, _| {
        let _ = ops::call_value(rel_c, &[], &[]);
        make_ready_awaitable(PyVal::FALSE)
    });

    make_native_obj(
        if bound.is_some() {
            "BoundedSemaphore"
        } else {
            "Semaphore"
        },
        vec![
            ("locked".to_owned(), locked_fn),
            ("acquire".to_owned(), acquire_fn),
            ("release".to_owned(), release_fn),
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
        ],
    )
}

// =========================================================================
// Event-Driven Non-Blocking TCP & `rustls` TLS Streams (`StreamReader`/`StreamWriter`/`Server`)
// =========================================================================

enum ReadRequestKind {
    Any(usize),
    All,
    Exactly(usize),
    Until(Vec<u8>),
}

struct PendingRead {
    kind: ReadRequestKind,
    future: Arc<FutureState>,
}

struct AsyncTransportInner {
    stream: Option<TcpStream>,
    fd: i32,
    tls: Option<Connection>,
    handshaking: bool,
    handshake_fut: Option<Arc<FutureState>>,
    read_buf: Vec<u8>,
    write_buf: Vec<u8>,
    eof: bool,
    write_eof_requested: bool,
    write_eof_sent: bool,
    closing: bool,
    closed: bool,
    limit: usize,
    read_err: Option<PyVal>,
    pending_read: Option<PendingRead>,
    drain_waiters: Vec<Arc<FutureState>>,
    close_waiters: Vec<Arc<FutureState>>,
    local_addr: Option<SocketAddr>,
    peer_addr: Option<SocketAddr>,
}

struct AsyncTransport {
    loop_state: Arc<LoopState>,
    inner: Mutex<AsyncTransportInner>,
}

impl AsyncTransport {
    fn new(
        loop_state: Arc<LoopState>,
        stream: TcpStream,
        tls: Option<Connection>,
        limit: usize,
    ) -> io::Result<Arc<Self>> {
        stream.set_nonblocking(true)?;
        #[cfg(unix)]
        let fd = stream.as_raw_fd();
        #[cfg(not(unix))]
        let fd = -1;
        let local_addr = stream.local_addr().ok();
        let peer_addr = stream.peer_addr().ok();
        let handshaking = tls.is_some();
        Ok(Arc::new(Self {
            loop_state,
            inner: Mutex::new(AsyncTransportInner {
                stream: Some(stream),
                fd,
                tls,
                handshaking,
                handshake_fut: None,
                read_buf: Vec::new(),
                write_buf: Vec::new(),
                eof: false,
                write_eof_requested: false,
                write_eof_sent: false,
                closing: false,
                closed: false,
                limit: limit.max(1024),
                read_err: None,
                pending_read: None,
                drain_waiters: Vec::new(),
                close_waiters: Vec::new(),
                local_addr,
                peer_addr,
            }),
        }))
    }

    fn drive_io(self: &Arc<Self>) {
        enum Action {
            ResolveHandshake(Arc<FutureState>, Result<(), PyVal>),
            ResolveDrains(Vec<Arc<FutureState>>, Result<(), PyVal>),
            ResolveCloses(Vec<Arc<FutureState>>),
            SatisfyRead(Arc<FutureState>, Result<PyVal, PyVal>),
        }
        let mut actions: Vec<Action> = Vec::new();
        let fd_interest: Option<(i32, bool, bool)>;

        {
            let Ok(mut guard) = self.inner.lock() else {
                return;
            };
            let g = &mut *guard;
            if g.closed {
                return;
            }
            let fd = g.fd;
            let mut fatal_err: Option<PyVal> = None;

            // 1. Move plaintext `write_buf` into `rustls` writer if TLS is active & handshaken.
            if !g.handshaking
                && !g.write_buf.is_empty()
                && let Some(ref mut tls) = g.tls
            {
                let to_write = std::mem::take(&mut g.write_buf);
                let _ = tls.writer().write_all(&to_write);
            }

            // 2. Drive socket reads & writes (TLS or plaintext).
            let has_tls = g.tls.is_some();
            if has_tls {
                let mut stream_opt = g.stream.take();
                if let (Some(stream), Some(tls)) = (stream_opt.as_mut(), g.tls.as_mut()) {
                    // Flush outgoing TLS records.
                    while tls.wants_write() {
                        match tls.write_tls(stream) {
                            Ok(0) => break,
                            Ok(_) => {}
                            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                            Err(e) => {
                                fatal_err = Some(make_tls_or_io_exc(&e));
                                break;
                            }
                        }
                    }
                    // Read incoming TLS records and process packets.
                    if fatal_err.is_none() && !g.eof {
                        loop {
                            match tls.read_tls(stream) {
                                Ok(0) => {
                                    g.eof = true;
                                    break;
                                }
                                Ok(_) => match tls.process_new_packets() {
                                    Ok(io_state) => {
                                        if io_state.peer_has_closed() {
                                            g.eof = true;
                                        }
                                        let mut tmp = [0u8; 8192];
                                        loop {
                                            match tls.reader().read(&mut tmp) {
                                                Ok(0) => break,
                                                Ok(n) => g.read_buf.extend_from_slice(&tmp[..n]),
                                                Err(ref e)
                                                    if e.kind() == io::ErrorKind::WouldBlock =>
                                                {
                                                    break;
                                                }
                                                Err(ref e)
                                                    if e.kind() == io::ErrorKind::UnexpectedEof =>
                                                {
                                                    g.eof = true;
                                                    break;
                                                }
                                                Err(e) => {
                                                    fatal_err = Some(make_tls_or_io_exc(&e));
                                                    break;
                                                }
                                            }
                                        }
                                        if fatal_err.is_some() || g.eof {
                                            break;
                                        }
                                    }
                                    Err(tls_err) => {
                                        // Flush any TLS alert generated by `process_new_packets`.
                                        while tls.wants_write() {
                                            if tls.write_tls(stream).is_err() {
                                                break;
                                            }
                                        }
                                        let io_err =
                                            io::Error::new(io::ErrorKind::InvalidData, tls_err);
                                        fatal_err = Some(make_tls_or_io_exc(&io_err));
                                        break;
                                    }
                                },
                                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                                Err(e) => {
                                    fatal_err = Some(make_tls_or_io_exc(&e));
                                    break;
                                }
                            }
                        }
                    }
                    // Flush any newly generated handshake/app TLS packets!
                    if fatal_err.is_none() {
                        while tls.wants_write() {
                            match tls.write_tls(stream) {
                                Ok(0) => break,
                                Ok(_) => {}
                                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                                Err(e) => {
                                    fatal_err = Some(make_tls_or_io_exc(&e));
                                    break;
                                }
                            }
                        }
                    }
                    // Check handshake completion.
                    if fatal_err.is_none() && g.handshaking && !tls.is_handshaking() {
                        g.handshaking = false;
                        if let Some(hf) = g.handshake_fut.take() {
                            actions.push(Action::ResolveHandshake(hf, Ok(())));
                        }
                        if !g.write_buf.is_empty() {
                            let to_write = std::mem::take(&mut g.write_buf);
                            let _ = tls.writer().write_all(&to_write);
                            while tls.wants_write() {
                                match tls.write_tls(stream) {
                                    Ok(0) => break,
                                    Ok(_) => {}
                                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                                    Err(_) => break,
                                }
                            }
                        }
                    } else if g.handshaking && g.eof && fatal_err.is_none() {
                        let e = io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "EOF occurred during TLS handshake",
                        );
                        fatal_err = Some(make_tls_or_io_exc(&e));
                    }
                    // Handle graceful write_eof / close_notify once flushed.
                    if fatal_err.is_none()
                        && g.write_eof_requested
                        && !g.write_eof_sent
                        && g.write_buf.is_empty()
                        && !tls.wants_write()
                    {
                        tls.send_close_notify();
                        while tls.wants_write() {
                            if tls.write_tls(stream).is_err() {
                                break;
                            }
                        }
                        let _ = stream.shutdown(Shutdown::Write);
                        g.write_eof_sent = true;
                    }
                }
                g.stream = stream_opt;
            } else {
                // Plaintext TCP stream I/O.
                let mut stream_opt = g.stream.take();
                if let Some(stream) = stream_opt.as_mut() {
                    while !g.write_buf.is_empty() {
                        match stream.write(&g.write_buf) {
                            Ok(0) => {
                                fatal_err =
                                    Some(make_exc_instance("BrokenPipeError", "write zero"));
                                break;
                            }
                            Ok(n) => {
                                g.write_buf.drain(..n);
                            }
                            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                            Err(e) => {
                                fatal_err = Some(make_io_exc(&e));
                                break;
                            }
                        }
                    }
                    if fatal_err.is_none()
                        && g.write_eof_requested
                        && !g.write_eof_sent
                        && g.write_buf.is_empty()
                    {
                        let _ = stream.shutdown(Shutdown::Write);
                        g.write_eof_sent = true;
                    }
                    if fatal_err.is_none() && !g.eof && !g.closing {
                        let mut tmp = [0u8; 8192];
                        loop {
                            match stream.read(&mut tmp) {
                                Ok(0) => {
                                    g.eof = true;
                                    break;
                                }
                                Ok(n) => {
                                    g.read_buf.extend_from_slice(&tmp[..n]);
                                    if g.read_buf.len() >= g.limit * 4 {
                                        break;
                                    }
                                }
                                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                                Err(e) => {
                                    fatal_err = Some(make_io_exc(&e));
                                    break;
                                }
                            }
                        }
                    }
                }
                g.stream = stream_opt;
            }

            // 3. Propagate fatal error if encountered.
            if let Some(exc) = fatal_err {
                pin(exc);
                g.read_err = Some(exc);
                g.eof = true;
                g.closed = true;
                if let Some(hf) = g.handshake_fut.take() {
                    actions.push(Action::ResolveHandshake(hf, Err(exc)));
                }
                let drains = std::mem::take(&mut g.drain_waiters);
                if !drains.is_empty() {
                    actions.push(Action::ResolveDrains(drains, Err(exc)));
                }
                if let Some(pr) = g.pending_read.take() {
                    actions.push(Action::SatisfyRead(pr.future, Err(exc)));
                }
                let closes = std::mem::take(&mut g.close_waiters);
                if !closes.is_empty() {
                    actions.push(Action::ResolveCloses(closes));
                }
                g.stream = None;
                fd_interest = Some((fd, false, false));
            } else {
                // 4. Resolve drain waiters if write buffers are empty.
                let tls_wants_write = g.tls.as_ref().is_some_and(|c| c.wants_write());
                if g.write_buf.is_empty() && !tls_wants_write {
                    let drains = std::mem::take(&mut g.drain_waiters);
                    if !drains.is_empty() {
                        actions.push(Action::ResolveDrains(drains, Ok(())));
                    }
                    if g.closing {
                        if let Some(ref mut tls) = g.tls
                            && !g.write_eof_sent
                        {
                            tls.send_close_notify();
                            if let Some(ref mut s) = g.stream {
                                while tls.wants_write() {
                                    if tls.write_tls(s).is_err() {
                                        break;
                                    }
                                }
                            }
                            g.write_eof_sent = true;
                        }
                        if let Some(ref s) = g.stream {
                            let _ = s.shutdown(Shutdown::Both);
                        }
                        g.stream = None;
                        g.closed = true;
                        g.eof = true;
                        let closes = std::mem::take(&mut g.close_waiters);
                        if !closes.is_empty() {
                            actions.push(Action::ResolveCloses(closes));
                        }
                    }
                }

                // 5. Try satisfying any pending `StreamReader` request.
                if let Some(res) = try_satisfy_read_locked(g) {
                    actions.push(Action::SatisfyRead(res.0, res.1));
                }

                // 6. Compute exact `OsReactor` interest mask.
                if g.closed {
                    fd_interest = Some((fd, false, false));
                } else {
                    let want_r = !g.eof
                        && !g.closing
                        && (g.handshaking
                            || g.pending_read.is_some()
                            || g.read_buf.len() < g.limit * 2);
                    let want_w = !g.write_buf.is_empty() || tls_wants_write;
                    fd_interest = Some((fd, want_r, want_w));
                }
            }
        }

        // Apply FD interest updates outside transport mutex.
        if let Some((fd, want_r, want_w)) = fd_interest
            && fd >= 0
        {
            if want_r {
                let t = Arc::clone(self);
                self.loop_state
                    .set_reader(fd, FdCallback::Rust(Arc::new(move |_| t.drive_io())));
            } else {
                self.loop_state.remove_reader(fd);
            }
            if want_w {
                let t = Arc::clone(self);
                self.loop_state
                    .set_writer(fd, FdCallback::Rust(Arc::new(move |_| t.drive_io())));
            } else {
                self.loop_state.remove_writer(fd);
            }
        }

        // Fire future resolutions outside transport mutex.
        for act in actions {
            match act {
                Action::ResolveHandshake(f, Ok(())) => {
                    let _ = f.set_result(PyVal::NONE);
                }
                Action::ResolveHandshake(f, Err(e)) => {
                    let _ = f.set_exception(e);
                }
                Action::ResolveDrains(list, Ok(())) => {
                    for f in list {
                        let _ = f.set_result(PyVal::NONE);
                    }
                }
                Action::ResolveDrains(list, Err(e)) => {
                    for f in list {
                        let _ = f.set_exception(e);
                    }
                }
                Action::ResolveCloses(list) => {
                    for f in list {
                        let _ = f.set_result(PyVal::NONE);
                    }
                }
                Action::SatisfyRead(f, Ok(val)) => {
                    let _ = f.set_result(val);
                }
                Action::SatisfyRead(f, Err(e)) => {
                    let _ = f.set_exception(e);
                }
            }
        }
    }
}

fn make_io_exc(e: &io::Error) -> PyVal {
    let kind = match e.kind() {
        io::ErrorKind::TimedOut => "TimeoutError",
        io::ErrorKind::BrokenPipe => "BrokenPipeError",
        io::ErrorKind::ConnectionReset => "ConnectionResetError",
        io::ErrorKind::ConnectionRefused => "ConnectionRefusedError",
        io::ErrorKind::ConnectionAborted => "ConnectionAbortedError",
        _ => "OSError",
    };
    make_exc_instance(kind, e.to_string())
}

fn make_tls_or_io_exc(e: &io::Error) -> PyVal {
    let _ = raise_rustls_io_error(e);
    take_pending_exc()
}

fn try_satisfy_read_locked(
    g: &mut AsyncTransportInner,
) -> Option<(Arc<FutureState>, Result<PyVal, PyVal>)> {
    let pr = g.pending_read.take()?;
    if pr.future.is_done() {
        return None;
    }
    if let Some(err) = g.read_err
        && g.read_buf.is_empty()
    {
        return Some((pr.future, Err(err)));
    }
    match &pr.kind {
        ReadRequestKind::Any(n) => {
            if !g.read_buf.is_empty() {
                let take = (*n).min(g.read_buf.len());
                let out: Vec<u8> = g.read_buf.drain(..take).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                Some((pr.future, Ok(py_bytes_val(Vec::new()))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::All => {
            if g.eof {
                let out = std::mem::take(&mut g.read_buf);
                Some((pr.future, Ok(py_bytes_val(out))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::Exactly(n) => {
            let need = *n;
            if g.read_buf.len() >= need {
                let out: Vec<u8> = g.read_buf.drain(..need).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                let partial = std::mem::take(&mut g.read_buf);
                let exc = make_incomplete_read_exc(&partial, Some(need));
                Some((pr.future, Err(exc)))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::Until(sep) => {
            if let Some(pos) = find_subslice(&g.read_buf, sep) {
                let end = pos + sep.len();
                if end > g.limit && sep.len() == 1 {
                    let _ = g.read_buf.drain(..end);
                    let exc = make_limit_overrun_exc(
                        "Separator is found, but chunk is longer than limit",
                        end,
                    );
                    return Some((pr.future, Err(exc)));
                }
                let out: Vec<u8> = g.read_buf.drain(..end).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                let partial = std::mem::take(&mut g.read_buf);
                if sep.as_slice() == b"\n" {
                    // `readline()` returns partial bytes without raising on EOF.
                    Some((pr.future, Ok(py_bytes_val(partial))))
                } else {
                    let exc = make_incomplete_read_exc(&partial, None);
                    Some((pr.future, Err(exc)))
                }
            } else if g.read_buf.len() > g.limit * 4 {
                let consumed = g.read_buf.len();
                let exc = make_limit_overrun_exc(
                    "Separator is not found, and chunk exceed the limit",
                    consumed,
                );
                Some((pr.future, Err(exc)))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn make_stream_reader_writer(transport: Arc<AsyncTransport>) -> (PyVal, PyVal) {
    let reader = wrap_stream_reader(Arc::clone(&transport));
    let writer = wrap_stream_writer(transport);
    (reader, writer)
}

fn submit_read_request(transport: &Arc<AsyncTransport>, kind: ReadRequestKind) -> PyVal {
    let fut = FutureState::new(Arc::clone(&transport.loop_state));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    // Check immediately if already satisfiable (or install `pending_read`).
    let immediate = {
        let Ok(mut g) = transport.inner.lock() else {
            return raise_exc("RuntimeError", "StreamReader lock poisoned");
        };
        g.pending_read = Some(PendingRead {
            kind,
            future: Arc::clone(&fut),
        });
        try_satisfy_read_locked(&mut g)
    };
    if let Some((f, res)) = immediate {
        match res {
            Ok(v) => {
                let _ = f.set_result(v);
            }
            Err(e) => {
                let _ = f.set_exception(e);
            }
        }
        return fut_obj;
    }
    transport.drive_io();
    fut_obj
}

fn wrap_stream_reader(transport: Arc<AsyncTransport>) -> PyVal {
    let t = Arc::clone(&transport);
    let read_fn = make_fn("read", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(-1);
        if n == 0 {
            return make_ready_awaitable(py_bytes_val(Vec::new()));
        }
        let kind = if n < 0 {
            ReadRequestKind::All
        } else {
            ReadRequestKind::Any(n as usize)
        };
        submit_read_request(&t, kind)
    });

    let t = Arc::clone(&transport);
    let readline_fn = make_fn("readline", move |_, _| {
        submit_read_request(&t, ReadRequestKind::Until(b"\n".to_vec()))
    });

    let t = Arc::clone(&transport);
    let readexactly_fn = make_fn("readexactly", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
        if n < 0 {
            return raise_exc("ValueError", "readexactly size can not be less than zero");
        }
        if n == 0 {
            return make_ready_awaitable(py_bytes_val(Vec::new()));
        }
        submit_read_request(&t, ReadRequestKind::Exactly(n as usize))
    });

    let t = Arc::clone(&transport);
    let readuntil_fn = make_fn("readuntil", move |args, kw| {
        let sep_val = args.first().copied().or_else(|| kw_get(kw, "separator"));
        let sep = match sep_val {
            Some(v) => match as_bytes_exact(v) {
                Some(b) => b,
                None => return raise_exc("TypeError", "separator must be bytes"),
            },
            None => b"\n".to_vec(),
        };
        if sep.is_empty() {
            return raise_exc("ValueError", "Separator should be at least one-byte string");
        }
        // Note: `readuntil(b"\n")` should raise IncompleteReadError on EOF without `\n`.
        // Handle non-empty sep via `Until`, checking empty partial carefully if needed.
        submit_read_request(&t, ReadRequestKind::Until(sep))
    });

    let t = Arc::clone(&transport);
    let at_eof_fn = make_fn("at_eof", move |_, _| {
        let eof = t
            .inner
            .lock()
            .ok()
            .map(|g| g.eof && g.read_buf.is_empty())
            .unwrap_or(true);
        PyVal::from_bool(eof)
    });

    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sr = Arc::clone(&self_ref);
    let aiter_fn = make_fn("__aiter__", move |_, _| {
        sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let t = Arc::clone(&transport);
    let anext_fn = make_fn("__anext__", move |_, _| {
        let line_aw = submit_read_request(&t, ReadRequestKind::Until(b"\n".to_vec()));
        let Some(f) = extract_future(line_aw) else {
            return line_aw;
        };
        let out = FutureState::new(Arc::clone(&f.loop_state));
        let out_obj = wrap_future_obj(Arc::clone(&out));
        let f_c = Arc::clone(&f);
        let out_c = Arc::clone(&out);
        f.add_rust_waiter(move |_| match f_c.status_snapshot() {
            FutureStatus::Finished(v) => {
                if as_bytes_exact(v).is_some_and(|b| b.is_empty()) {
                    let _ = out_c.set_exception(make_exc_instance("StopAsyncIteration", ""));
                } else {
                    let _ = out_c.set_result(v);
                }
            }
            FutureStatus::Failed(e) => {
                let _ = out_c.set_exception(e);
            }
            FutureStatus::Cancelled(m) => {
                let _ = out_c.cancel(m);
            }
            FutureStatus::Pending => {}
        });
        out_obj
    });

    let obj = make_native_obj(
        "StreamReader",
        vec![
            ("read".to_owned(), read_fn),
            ("readline".to_owned(), readline_fn),
            ("readexactly".to_owned(), readexactly_fn),
            ("readuntil".to_owned(), readuntil_fn),
            ("at_eof".to_owned(), at_eof_fn),
            ("__aiter__".to_owned(), aiter_fn),
            ("__anext__".to_owned(), anext_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

fn wrap_stream_writer(transport: Arc<AsyncTransport>) -> PyVal {
    let t = Arc::clone(&transport);
    let write_fn = make_fn("write", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        if let Ok(mut g) = t.inner.lock() {
            if g.closed {
                return raise_exc("ConnectionResetError", "Cannot write to closing transport");
            }
            g.write_buf.extend_from_slice(&data);
        }
        t.drive_io();
        PyVal::NONE
    });

    let t = Arc::clone(&transport);
    let writelines_fn = make_fn("writelines", move |args, _| {
        let Some(&seq) = args.first() else {
            return raise_exc("TypeError", "writelines() missing 1 required argument");
        };
        let items = collect_seq(seq);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if let Ok(mut g) = t.inner.lock() {
            for item in items {
                let Some(b) = as_bytes_exact(item) else {
                    return raise_exc("TypeError", "a bytes-like object is required");
                };
                g.write_buf.extend_from_slice(&b);
            }
        }
        t.drive_io();
        PyVal::NONE
    });

    let t = Arc::clone(&transport);
    let drain_fn = make_fn("drain", move |_, _| {
        t.drive_io();
        let fut = {
            let Ok(mut g) = t.inner.lock() else {
                return make_ready_awaitable(PyVal::NONE);
            };
            let tls_wants_write = g.tls.as_ref().is_some_and(|c| c.wants_write());
            if g.closed || (g.write_buf.is_empty() && !tls_wants_write) {
                return make_ready_awaitable(PyVal::NONE);
            }
            let f = FutureState::new(Arc::clone(&t.loop_state));
            g.drain_waiters.push(Arc::clone(&f));
            f
        };
        wrap_future_obj(fut)
    });

    let t = Arc::clone(&transport);
    let write_eof_fn = make_fn("write_eof", move |_, _| {
        if let Ok(mut g) = t.inner.lock() {
            g.write_eof_requested = true;
        }
        t.drive_io();
        PyVal::NONE
    });

    let can_write_eof_fn = make_fn("can_write_eof", |_, _| PyVal::TRUE);

    let t = Arc::clone(&transport);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = t.inner.lock() {
            g.closing = true;
        }
        t.drive_io();
        PyVal::NONE
    });

    let t = Arc::clone(&transport);
    let is_closing_fn = make_fn("is_closing", move |_, _| {
        let c = t
            .inner
            .lock()
            .ok()
            .map(|g| g.closing || g.closed)
            .unwrap_or(true);
        PyVal::from_bool(c)
    });

    let t = Arc::clone(&transport);
    let wait_closed_fn = make_fn("wait_closed", move |_, _| {
        t.drive_io();
        let fut = {
            let Ok(mut g) = t.inner.lock() else {
                return make_ready_awaitable(PyVal::NONE);
            };
            if g.closed {
                return make_ready_awaitable(PyVal::NONE);
            }
            let f = FutureState::new(Arc::clone(&t.loop_state));
            g.close_waiters.push(Arc::clone(&f));
            f
        };
        wrap_future_obj(fut)
    });

    let t = Arc::clone(&transport);
    let get_extra_fn = make_fn("get_extra_info", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        let Ok(g) = t.inner.lock() else {
            return default;
        };
        match name.as_str() {
            "sockname" => match g.local_addr {
                Some(a) => py_tuple_val(vec![
                    py_str_val(a.ip().to_string()),
                    py_int_val(i64::from(a.port())),
                ]),
                None => default,
            },
            "peername" => match g.peer_addr {
                Some(a) => py_tuple_val(vec![
                    py_str_val(a.ip().to_string()),
                    py_int_val(i64::from(a.port())),
                ]),
                None => default,
            },
            "cipher" => g.tls.as_ref().map_or(default, tls_cipher_tuple),
            "peercert" => g
                .tls
                .as_ref()
                .map_or(default, |c| tls_peercert_val(c, false)),
            "ssl_object" => {
                if g.tls.is_none() {
                    return default;
                }
                let t2 = Arc::clone(&t);
                let version_fn = make_fn("version", move |_, _| {
                    let v = t2
                        .inner
                        .lock()
                        .ok()
                        .and_then(|gg| gg.tls.as_ref().and_then(tls_version_str));
                    match v {
                        Some(s) => py_str_val(s),
                        None => PyVal::NONE,
                    }
                });
                let t2 = Arc::clone(&t);
                let alpn_fn = make_fn("selected_alpn_protocol", move |_, _| {
                    t2.inner
                        .lock()
                        .ok()
                        .and_then(|gg| gg.tls.as_ref().map(tls_alpn_str))
                        .unwrap_or(PyVal::NONE)
                });
                let t2 = Arc::clone(&t);
                let cipher_fn = make_fn("cipher", move |_, _| {
                    t2.inner
                        .lock()
                        .ok()
                        .and_then(|gg| gg.tls.as_ref().map(tls_cipher_tuple))
                        .unwrap_or(PyVal::NONE)
                });
                make_native_obj(
                    "SSLObject",
                    vec![
                        ("version".to_owned(), version_fn),
                        ("selected_alpn_protocol".to_owned(), alpn_fn),
                        ("cipher".to_owned(), cipher_fn),
                    ],
                )
            }
            _ => default,
        }
    });

    make_native_obj(
        "StreamWriter",
        vec![
            ("write".to_owned(), write_fn),
            ("writelines".to_owned(), writelines_fn),
            ("drain".to_owned(), drain_fn),
            ("write_eof".to_owned(), write_eof_fn),
            ("can_write_eof".to_owned(), can_write_eof_fn),
            ("close".to_owned(), close_fn),
            ("is_closing".to_owned(), is_closing_fn),
            ("wait_closed".to_owned(), wait_closed_fn),
            ("get_extra_info".to_owned(), get_extra_fn),
        ],
    )
}

fn asyncio_open_connection_impl(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let lp = match require_running_loop() {
        Ok(l) => l,
        Err(e) => return e,
    };
    let host = args
        .first()
        .copied()
        .or_else(|| kw_get(kw, "host"))
        .filter(|v| !v.is_none())
        .map(fmt::py_str)
        .unwrap_or_else(|| "127.0.0.1".to_owned());
    let port = args
        .get(1)
        .copied()
        .or_else(|| kw_get(kw, "port"))
        .and_then(as_i64)
        .unwrap_or(0) as u16;
    let limit = kw_get(kw, "limit")
        .and_then(as_i64)
        .unwrap_or(65_536)
        .max(1024) as usize;
    let ssl_val = kw_get(kw, "ssl").filter(|v| !v.is_none());
    let server_hostname = kw_get(kw, "server_hostname")
        .filter(|v| !v.is_none())
        .map(fmt::py_str)
        .unwrap_or_else(|| host.clone());

    let tls_conn = if let Some(sv) = ssl_val {
        if let Some(flag) = sv.as_bool() {
            if !flag {
                None
            } else {
                // `ssl=True` -> default client TLS context with webpki-roots.
                let mut st = SslContextState {
                    protocol: crate::ssl_mod::PROTOCOL_TLS_CLIENT,
                    verify_mode: crate::ssl_mod::CERT_REQUIRED,
                    check_hostname: true,
                    options: 0,
                    roots: rustls::RootCertStore::empty(),
                    cert_chain: Vec::new(),
                    private_key: None,
                    alpn_protocols: Vec::new(),
                };
                st.roots
                    .extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
                match build_client_tls_conn(&st, Some(&server_hostname)) {
                    Ok(c) => Some(Connection::Client(c)),
                    Err(e) => return raise_exc("SSLError", e),
                }
            }
        } else if let Some(ctx_arc) = extract_ssl_context(sv) {
            let Ok(cg) = ctx_arc.lock() else {
                return raise_exc("RuntimeError", "SSLContext lock poisoned");
            };
            match build_client_tls_conn(&cg, Some(&server_hostname)) {
                Ok(c) => Some(Connection::Client(c)),
                Err(e) => return raise_exc("SSLError", e),
            }
        } else {
            return raise_exc(
                "TypeError",
                "ssl argument must be bool, None, or SSLContext",
            );
        }
    } else {
        None
    };

    let fut = FutureState::new(Arc::clone(&lp));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));

    // Resolve and initiate TCP connect off the loop thread (avoiding blocking DNS or SYN),
    // then hand the non-blocking TcpStream back to the event loop reactor for TLS + I/O!
    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    let lp_c = Arc::clone(&lp);
    let f_c = Arc::clone(&fut);
    std::thread::spawn(move || {
        let resolved: io::Result<TcpStream> = (|| {
            let addrs: Vec<SocketAddr> = (host.as_str(), port).to_socket_addrs()?.collect();
            let mut last_err = None;
            for addr in addrs {
                match TcpStream::connect(addr) {
                    Ok(s) => return Ok(s),
                    Err(e) => last_err = Some(e),
                }
            }
            Err(last_err.unwrap_or_else(|| io::Error::other("could not resolve address")))
        })();
        lp_c.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        lp_c.schedule_rust_from_thread(move |lp_now| match resolved {
            Ok(stream) => match AsyncTransport::new(Arc::clone(lp_now), stream, tls_conn, limit) {
                Ok(transport) => {
                    let is_tls = transport
                        .inner
                        .lock()
                        .ok()
                        .map(|g| g.handshaking)
                        .unwrap_or(false);
                    if is_tls {
                        let hs_fut = FutureState::new(Arc::clone(lp_now));
                        if let Ok(mut g) = transport.inner.lock() {
                            g.handshake_fut = Some(Arc::clone(&hs_fut));
                        }
                        let t_c = Arc::clone(&transport);
                        let f_done = Arc::clone(&f_c);
                        let hs_c = Arc::clone(&hs_fut);
                        hs_fut.add_rust_waiter(move |_| match hs_c.status_snapshot() {
                            FutureStatus::Finished(_) => {
                                let (r, w) = make_stream_reader_writer(t_c);
                                let _ = f_done.set_result(py_tuple_val(vec![r, w]));
                            }
                            FutureStatus::Failed(e) => {
                                let _ = f_done.set_exception(e);
                            }
                            FutureStatus::Cancelled(m) => {
                                let _ = f_done.cancel(m);
                            }
                            FutureStatus::Pending => {}
                        });
                        transport.drive_io();
                    } else {
                        let (r, w) = make_stream_reader_writer(Arc::clone(&transport));
                        transport.drive_io();
                        let _ = f_c.set_result(py_tuple_val(vec![r, w]));
                    }
                }
                Err(e) => {
                    let _ = f_c.set_exception(make_io_exc(&e));
                }
            },
            Err(e) => {
                let _ = f_c.set_exception(make_io_exc(&e));
            }
        });
    });

    fut_obj
}

struct ServerInner {
    listeners: Vec<(TcpListener, i32, PyVal)>,
    serving: bool,
    closed: bool,
    client_cb: PyVal,
    ssl_ctx: Option<Arc<Mutex<SslContextState>>>,
    limit: usize,
    close_waiters: Vec<Arc<FutureState>>,
}

struct ServerState {
    loop_state: Arc<LoopState>,
    inner: Mutex<ServerInner>,
}

impl ServerState {
    fn start_accepting(self: &Arc<Self>) {
        let fds_and_listeners: Vec<i32> = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if g.closed || g.serving {
                return;
            }
            g.serving = true;
            g.listeners.iter().map(|(_, fd, _)| *fd).collect()
        };
        for (idx, fd) in fds_and_listeners.into_iter().enumerate() {
            if fd < 0 {
                continue;
            }
            let srv = Arc::clone(self);
            self.loop_state.set_reader(
                fd,
                FdCallback::Rust(Arc::new(move |lp| {
                    srv.on_accept_ready(lp, idx);
                })),
            );
        }
    }

    fn on_accept_ready(self: &Arc<Self>, lp: &Arc<LoopState>, idx: usize) {
        let (accepted_streams, client_cb, ssl_ctx, limit) = {
            let Ok(g) = self.inner.lock() else {
                return;
            };
            if g.closed || !g.serving {
                return;
            }
            let Some((listener, _, _)) = g.listeners.get(idx) else {
                return;
            };
            let mut batch = Vec::new();
            loop {
                match listener.accept() {
                    Ok((stream, _addr)) => batch.push(stream),
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
            (batch, g.client_cb, g.ssl_ctx.clone(), g.limit)
        };

        for stream in accepted_streams {
            let tls_conn = if let Some(ref ctx_arc) = ssl_ctx {
                let Ok(cg) = ctx_arc.lock() else {
                    continue;
                };
                match build_server_tls_conn(&cg) {
                    Ok(c) => Some(Connection::Server(c)),
                    Err(_) => continue,
                }
            } else {
                None
            };
            let Ok(transport) = AsyncTransport::new(Arc::clone(lp), stream, tls_conn, limit) else {
                continue;
            };
            let is_tls = transport
                .inner
                .lock()
                .ok()
                .map(|g| g.handshaking)
                .unwrap_or(false);
            if is_tls {
                let hs_fut = FutureState::new(Arc::clone(lp));
                if let Ok(mut g) = transport.inner.lock() {
                    g.handshake_fut = Some(Arc::clone(&hs_fut));
                }
                let t_c = Arc::clone(&transport);
                let hs_c = Arc::clone(&hs_fut);
                let cb = client_cb;
                hs_fut.add_rust_waiter(move |lp_now| {
                    if matches!(hs_c.status_snapshot(), FutureStatus::Finished(_)) {
                        dispatch_server_client(lp_now, cb, t_c);
                    }
                });
                transport.drive_io();
            } else {
                dispatch_server_client(lp, client_cb, transport);
            }
        }
    }

    fn close(&self) {
        let (fds, waiters) = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            if g.closed {
                return;
            }
            g.closed = true;
            g.serving = false;
            let fds: Vec<i32> = g.listeners.iter().map(|(_, fd, _)| *fd).collect();
            g.listeners.clear();
            (fds, std::mem::take(&mut g.close_waiters))
        };
        for fd in fds {
            if fd >= 0 {
                self.loop_state.remove_fd_all(fd);
            }
        }
        for w in waiters {
            let _ = w.set_result(PyVal::NONE);
        }
    }
}

fn dispatch_server_client(lp: &Arc<LoopState>, client_cb: PyVal, transport: Arc<AsyncTransport>) {
    let (reader, writer) = make_stream_reader_writer(Arc::clone(&transport));
    transport.drive_io();
    let res = ops::call_value(client_cb, &[reader, writer], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return;
    }
    // If `client_connected_cb` is an `async def` coroutine (or returns an awaitable), schedule as Task!
    if is_coroutine_or_awaitable(res) {
        let _ = TaskState::spawn(Arc::clone(lp), res, None);
    }
}

fn is_coroutine_or_awaitable(v: PyVal) -> bool {
    let Some(id) = v.as_obj() else {
        return false;
    };
    pyc_rt::arena::with_obj(id, |o| match o {
        PyObject::Generator(g) => g.kind == pyc_rt::heap::PyGenKind::Coroutine,
        PyObject::NativeObj { attrs, .. } => attrs.iter().any(|(k, _)| k == "__await__"),
        PyObject::Instance(inst) => {
            pyc_rt::heap::class_lookup_arena(inst.class, "__await__").is_some()
        }
        _ => false,
    })
    .unwrap_or(false)
}

fn asyncio_start_server_impl(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let lp = match require_running_loop() {
        Ok(l) => l,
        Err(e) => return e,
    };
    let Some(&client_cb) = args.first() else {
        return raise_exc(
            "TypeError",
            "start_server() missing required client_connected_cb",
        );
    };
    pin(client_cb);
    let host = args
        .get(1)
        .copied()
        .or_else(|| kw_get(kw, "host"))
        .filter(|v| !v.is_none())
        .map(fmt::py_str)
        .unwrap_or_else(|| "127.0.0.1".to_owned());
    let port = args
        .get(2)
        .copied()
        .or_else(|| kw_get(kw, "port"))
        .and_then(as_i64)
        .unwrap_or(0) as u16;
    let limit = kw_get(kw, "limit")
        .and_then(as_i64)
        .unwrap_or(65_536)
        .max(1024) as usize;
    let start_serving = kw_get(kw, "start_serving").is_none_or(ops::py_truthy);
    let ssl_ctx = match kw_get(kw, "ssl").filter(|v| !v.is_none()) {
        Some(sv) => match extract_ssl_context(sv) {
            Some(c) => Some(c),
            None => return raise_exc("TypeError", "server ssl argument must be an SSLContext"),
        },
        None => None,
    };

    let listener = match TcpListener::bind((host.as_str(), port)) {
        Ok(l) => l,
        Err(e) => return sock_io_err(&e),
    };
    if let Err(e) = listener.set_nonblocking(true) {
        return sock_io_err(&e);
    }
    #[cfg(unix)]
    let fd = listener.as_raw_fd();
    #[cfg(not(unix))]
    let fd = -1;
    let sock_py = match listener.try_clone() {
        Ok(cloned) => crate::sys_net_mod::wrap_tcp_listener(cloned),
        Err(_) => PyVal::NONE,
    };
    pin(sock_py);

    let srv = Arc::new(ServerState {
        loop_state: Arc::clone(&lp),
        inner: Mutex::new(ServerInner {
            listeners: vec![(listener, fd, sock_py)],
            serving: false,
            closed: false,
            client_cb,
            ssl_ctx,
            limit,
            close_waiters: Vec::new(),
        }),
    });

    if start_serving {
        srv.start_accepting();
    }

    let srv_obj = wrap_server_obj(srv);
    make_ready_awaitable(srv_obj)
}

fn wrap_server_obj(srv: Arc<ServerState>) -> PyVal {
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let s = Arc::clone(&srv);
    let close_fn = make_fn("close", move |_, _| {
        s.close();
        PyVal::NONE
    });

    let s = Arc::clone(&srv);
    let is_serving_fn = make_fn("is_serving", move |_, _| {
        PyVal::from_bool(s.inner.lock().ok().map(|g| g.serving).unwrap_or(false))
    });

    let s = Arc::clone(&srv);
    let start_serving_fn = make_fn("start_serving", move |_, _| {
        s.start_accepting();
        make_ready_awaitable(PyVal::NONE)
    });

    let s = Arc::clone(&srv);
    let wait_closed_fn = make_fn("wait_closed", move |_, _| {
        let fut = {
            let Ok(mut g) = s.inner.lock() else {
                return make_ready_awaitable(PyVal::NONE);
            };
            if g.closed {
                return make_ready_awaitable(PyVal::NONE);
            }
            let f = FutureState::new(Arc::clone(&s.loop_state));
            g.close_waiters.push(Arc::clone(&f));
            f
        };
        wrap_future_obj(fut)
    });

    let s = Arc::clone(&srv);
    let serve_forever_fn = make_fn("serve_forever", move |_, _| {
        s.start_accepting();
        let fut = {
            let Ok(mut g) = s.inner.lock() else {
                return make_ready_awaitable(PyVal::NONE);
            };
            if g.closed {
                return make_ready_awaitable(PyVal::NONE);
            }
            let f = FutureState::new(Arc::clone(&s.loop_state));
            let s_c = Arc::clone(&s);
            f.set_on_cancel(move |_| s_c.close());
            g.close_waiters.push(Arc::clone(&f));
            f
        };
        wrap_future_obj(fut)
    });

    let sr = Arc::clone(&self_ref);
    let aenter_fn = make_fn("__aenter__", move |_, _| {
        let me = sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        make_ready_awaitable(me)
    });

    let s = Arc::clone(&srv);
    let aexit_fn = make_fn("__aexit__", move |_, _| {
        s.close();
        make_ready_awaitable(PyVal::FALSE)
    });

    let s = Arc::clone(&srv);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        if name == "sockets" {
            let socks: Vec<PyVal> = s
                .inner
                .lock()
                .ok()
                .map(|g| g.listeners.iter().map(|(_, _, pv)| *pv).collect())
                .unwrap_or_default();
            return py_tuple_val(socks);
        }
        raise_exc(
            "AttributeError",
            format!("'Server' object has no attribute '{name}'"),
        )
    });

    let obj = make_native_obj(
        "Server",
        vec![
            ("close".to_owned(), close_fn),
            ("is_serving".to_owned(), is_serving_fn),
            ("start_serving".to_owned(), start_serving_fn),
            ("serve_forever".to_owned(), serve_forever_fn),
            ("wait_closed".to_owned(), wait_closed_fn),
            ("__aenter__".to_owned(), aenter_fn),
            ("__aexit__".to_owned(), aexit_fn),
            ("__getattr__".to_owned(), getattr_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// Async Subprocesses (`create_subprocess_exec`, `create_subprocess_shell`)
// =========================================================================

struct PipeReaderInner {
    buf: Vec<u8>,
    eof: bool,
    pending_read: Option<PendingRead>,
}

struct PipeReaderState {
    loop_state: Arc<LoopState>,
    inner: Mutex<PipeReaderInner>,
}

fn spawn_pipe_reader<R: Read + Send + 'static>(
    lp: &Arc<LoopState>,
    mut pipe: R,
) -> (Arc<PipeReaderState>, PyVal) {
    let st = Arc::new(PipeReaderState {
        loop_state: Arc::clone(lp),
        inner: Mutex::new(PipeReaderInner {
            buf: Vec::new(),
            eof: false,
            pending_read: None,
        }),
    });

    let st_bg = Arc::clone(&st);
    let lp_bg = Arc::clone(lp);
    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    std::thread::spawn(move || {
        let mut tmp = [0u8; 8192];
        loop {
            match pipe.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let chunk = tmp[..n].to_vec();
                    let st_c = Arc::clone(&st_bg);
                    lp_bg.schedule_rust_from_thread(move |_| {
                        let resolved = {
                            let Ok(mut g) = st_c.inner.lock() else {
                                return;
                            };
                            g.buf.extend_from_slice(&chunk);
                            try_satisfy_pipe_read(&mut g)
                        };
                        if let Some((f, res)) = resolved {
                            match res {
                                Ok(v) => {
                                    let _ = f.set_result(v);
                                }
                                Err(e) => {
                                    let _ = f.set_exception(e);
                                }
                            }
                        }
                    });
                }
            }
        }
        lp_bg.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        let st_c = Arc::clone(&st_bg);
        lp_bg.schedule_rust_from_thread(move |_| {
            let resolved = {
                let Ok(mut g) = st_c.inner.lock() else {
                    return;
                };
                g.eof = true;
                try_satisfy_pipe_read(&mut g)
            };
            if let Some((f, res)) = resolved {
                match res {
                    Ok(v) => {
                        let _ = f.set_result(v);
                    }
                    Err(e) => {
                        let _ = f.set_exception(e);
                    }
                }
            }
        });
    });

    let obj = wrap_pipe_stream_reader(Arc::clone(&st));
    (st, obj)
}

fn try_satisfy_pipe_read(
    g: &mut PipeReaderInner,
) -> Option<(Arc<FutureState>, Result<PyVal, PyVal>)> {
    let pr = g.pending_read.take()?;
    if pr.future.is_done() {
        return None;
    }
    match &pr.kind {
        ReadRequestKind::Any(n) => {
            if !g.buf.is_empty() {
                let take = (*n).min(g.buf.len());
                let out: Vec<u8> = g.buf.drain(..take).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                Some((pr.future, Ok(py_bytes_val(Vec::new()))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::All => {
            if g.eof {
                let out = std::mem::take(&mut g.buf);
                Some((pr.future, Ok(py_bytes_val(out))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::Exactly(n) => {
            let need = *n;
            if g.buf.len() >= need {
                let out: Vec<u8> = g.buf.drain(..need).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                let partial = std::mem::take(&mut g.buf);
                Some((
                    pr.future,
                    Err(make_incomplete_read_exc(&partial, Some(need))),
                ))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
        ReadRequestKind::Until(sep) => {
            if let Some(pos) = find_subslice(&g.buf, sep) {
                let end = pos + sep.len();
                let out: Vec<u8> = g.buf.drain(..end).collect();
                Some((pr.future, Ok(py_bytes_val(out))))
            } else if g.eof {
                let partial = std::mem::take(&mut g.buf);
                Some((pr.future, Ok(py_bytes_val(partial))))
            } else {
                g.pending_read = Some(pr);
                None
            }
        }
    }
}

fn submit_pipe_read(st: &Arc<PipeReaderState>, kind: ReadRequestKind) -> PyVal {
    let fut = FutureState::new(Arc::clone(&st.loop_state));
    let fut_obj = wrap_future_obj(Arc::clone(&fut));
    let immediate = {
        let Ok(mut g) = st.inner.lock() else {
            return raise_exc("RuntimeError", "pipe reader lock poisoned");
        };
        g.pending_read = Some(PendingRead {
            kind,
            future: Arc::clone(&fut),
        });
        try_satisfy_pipe_read(&mut g)
    };
    if let Some((f, res)) = immediate {
        match res {
            Ok(v) => {
                let _ = f.set_result(v);
            }
            Err(e) => {
                let _ = f.set_exception(e);
            }
        }
    }
    fut_obj
}

fn wrap_pipe_stream_reader(st: Arc<PipeReaderState>) -> PyVal {
    let s = Arc::clone(&st);
    let read_fn = make_fn("read", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(-1);
        if n == 0 {
            return make_ready_awaitable(py_bytes_val(Vec::new()));
        }
        submit_pipe_read(
            &s,
            if n < 0 {
                ReadRequestKind::All
            } else {
                ReadRequestKind::Any(n as usize)
            },
        )
    });

    let s = Arc::clone(&st);
    let readline_fn = make_fn("readline", move |_, _| {
        submit_pipe_read(&s, ReadRequestKind::Until(b"\n".to_vec()))
    });

    let s = Arc::clone(&st);
    let readexactly_fn = make_fn("readexactly", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(0).max(0) as usize;
        submit_pipe_read(&s, ReadRequestKind::Exactly(n))
    });

    let s = Arc::clone(&st);
    let at_eof_fn = make_fn("at_eof", move |_, _| {
        let e = s
            .inner
            .lock()
            .ok()
            .map(|g| g.eof && g.buf.is_empty())
            .unwrap_or(true);
        PyVal::from_bool(e)
    });

    make_native_obj(
        "StreamReader",
        vec![
            ("read".to_owned(), read_fn),
            ("readline".to_owned(), readline_fn),
            ("readexactly".to_owned(), readexactly_fn),
            ("at_eof".to_owned(), at_eof_fn),
        ],
    )
}

fn wrap_pipe_stdin_writer(stdin_slot: Arc<Mutex<Option<ChildStdin>>>) -> PyVal {
    let s = Arc::clone(&stdin_slot);
    let write_fn = make_fn("write", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        if let Ok(mut g) = s.lock()
            && let Some(ref mut sin) = *g
            && let Err(e) = sin.write_all(&data)
        {
            return py_io_err(&e);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&stdin_slot);
    let drain_fn = make_fn("drain", move |_, _| {
        if let Ok(mut g) = s.lock()
            && let Some(ref mut sin) = *g
        {
            let _ = sin.flush();
        }
        make_ready_awaitable(PyVal::NONE)
    });

    let s = Arc::clone(&stdin_slot);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = s.lock() {
            *g = None;
        }
        PyVal::NONE
    });

    let s = Arc::clone(&stdin_slot);
    let write_eof_fn = make_fn("write_eof", move |_, _| {
        if let Ok(mut g) = s.lock() {
            *g = None;
        }
        PyVal::NONE
    });

    let wait_closed_fn = make_fn("wait_closed", |_, _| make_ready_awaitable(PyVal::NONE));

    make_native_obj(
        "StreamWriter",
        vec![
            ("write".to_owned(), write_fn),
            ("drain".to_owned(), drain_fn),
            ("write_eof".to_owned(), write_eof_fn),
            ("close".to_owned(), close_fn),
            ("wait_closed".to_owned(), wait_closed_fn),
        ],
    )
}

fn spawn_async_process(lp: &Arc<LoopState>, mut cmd: Command, kw: &[(String, PyVal)]) -> PyVal {
    let stdin_spec = kw_get(kw, "stdin").and_then(as_i64);
    let stdout_spec = kw_get(kw, "stdout").and_then(as_i64);
    let stderr_spec = kw_get(kw, "stderr").and_then(as_i64);

    match stdin_spec {
        Some(SUBPROC_PIPE) => {
            cmd.stdin(Stdio::piped());
        }
        Some(SUBPROC_DEVNULL) => {
            cmd.stdin(Stdio::null());
        }
        _ => {
            cmd.stdin(Stdio::inherit());
        }
    }
    match stdout_spec {
        Some(SUBPROC_PIPE) => {
            cmd.stdout(Stdio::piped());
        }
        Some(SUBPROC_DEVNULL) => {
            cmd.stdout(Stdio::null());
        }
        _ => {
            cmd.stdout(Stdio::inherit());
        }
    }
    match stderr_spec {
        Some(SUBPROC_PIPE) => {
            cmd.stderr(Stdio::piped());
        }
        Some(SUBPROC_DEVNULL) => {
            cmd.stderr(Stdio::null());
        }
        _ => {
            cmd.stderr(Stdio::inherit());
        }
    }

    if let Some(cwd_v) = kw_get(kw, "cwd").filter(|v| !v.is_none()) {
        cmd.current_dir(fmt::py_str(cwd_v));
    }

    let mut child: Child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return py_io_err(&e),
    };
    let pid = i64::from(child.id());

    let stdin_slot = Arc::new(Mutex::new(child.stdin.take()));
    let stdin_py = if stdin_slot.lock().ok().is_some_and(|g| g.is_some()) {
        wrap_pipe_stdin_writer(Arc::clone(&stdin_slot))
    } else {
        PyVal::NONE
    };
    let (stdout_st, stdout_py) = match child.stdout.take() {
        Some(p) => {
            let (s, o) = spawn_pipe_reader(lp, p);
            (Some(s), o)
        }
        None => (None, PyVal::NONE),
    };
    let (stderr_st, stderr_py) = match child.stderr.take() {
        Some(p) => {
            let (s, o) = spawn_pipe_reader(lp, p);
            (Some(s), o)
        }
        None => (None, PyVal::NONE),
    };

    let returncode = Arc::new(Mutex::new(None::<i64>));
    let exit_fut = FutureState::new(Arc::clone(lp));
    let child_arc = Arc::new(Mutex::new(Some(child)));

    // Dedicated waiter thread reaps child exit without blocking the event loop!
    let rc_bg = Arc::clone(&returncode);
    let ef_bg = Arc::clone(&exit_fut);
    let lp_bg = Arc::clone(lp);
    let child_bg = Arc::clone(&child_arc);
    lp.active_bg_workers.fetch_add(1, AtomicOrdering::AcqRel);
    std::thread::spawn(move || {
        let code = loop {
            let poll_res = child_bg.lock().ok().and_then(|mut g| {
                let ch = g.as_mut()?;
                ch.try_wait().ok().flatten()
            });
            if let Some(status) = poll_res {
                break i64::from(status.code().unwrap_or(-1));
            }
            if child_bg.lock().ok().is_none_or(|g| g.is_none()) {
                break -1;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        if let Ok(mut g) = rc_bg.lock() {
            *g = Some(code);
        }
        lp_bg.active_bg_workers.fetch_sub(1, AtomicOrdering::AcqRel);
        lp_bg.schedule_rust_from_thread(move |_| {
            let _ = ef_bg.set_result(py_int_val(code));
        });
    });

    let ef = Arc::clone(&exit_fut);
    let wait_fn = make_fn("wait", move |_, _| wrap_future_obj(Arc::clone(&ef)));

    let lp_c = Arc::clone(lp);
    let sin_c = Arc::clone(&stdin_slot);
    let sout_c = stdout_st.clone();
    let serr_c = stderr_st.clone();
    let ef_c = Arc::clone(&exit_fut);
    let communicate_fn = make_fn("communicate", move |args, _| {
        if let Some(&inp) = args.first()
            && !inp.is_none()
        {
            let Some(bytes) = as_bytes_exact(inp) else {
                return raise_exc("TypeError", "input must be bytes");
            };
            if let Ok(mut g) = sin_c.lock()
                && let Some(ref mut sin) = *g
            {
                let _ = sin.write_all(&bytes);
                let _ = sin.flush();
            }
        }
        if let Ok(mut g) = sin_c.lock() {
            *g = None;
        }
        let mut futs: Vec<Arc<FutureState>> = vec![Arc::clone(&ef_c)];
        let out_fut = sout_c.as_ref().and_then(|st| {
            let v = submit_pipe_read(st, ReadRequestKind::All);
            extract_future(v)
        });
        let err_fut = serr_c.as_ref().and_then(|st| {
            let v = submit_pipe_read(st, ReadRequestKind::All);
            extract_future(v)
        });
        if let Some(ref f) = out_fut {
            futs.push(Arc::clone(f));
        }
        if let Some(ref f) = err_fut {
            futs.push(Arc::clone(f));
        }
        let done_fut = FutureState::new(Arc::clone(&lp_c));
        let done_obj = wrap_future_obj(Arc::clone(&done_fut));
        let rem = Arc::new(AtomicUsize::new(futs.len()));
        for f in futs {
            let r_c = Arc::clone(&rem);
            let d_c = Arc::clone(&done_fut);
            let of_c = out_fut.clone();
            let ef2_c = err_fut.clone();
            f.add_rust_waiter(move |_| {
                if r_c.fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
                    let out_v = of_c
                        .as_ref()
                        .map(|x| match x.status_snapshot() {
                            FutureStatus::Finished(v) => v,
                            _ => PyVal::NONE,
                        })
                        .unwrap_or(PyVal::NONE);
                    let err_v = ef2_c
                        .as_ref()
                        .map(|x| match x.status_snapshot() {
                            FutureStatus::Finished(v) => v,
                            _ => PyVal::NONE,
                        })
                        .unwrap_or(PyVal::NONE);
                    let _ = d_c.set_result(py_tuple_val(vec![out_v, err_v]));
                }
            });
        }
        done_obj
    });

    let ch_k = Arc::clone(&child_arc);
    let kill_fn = make_fn("kill", move |_, _| {
        if let Ok(mut g) = ch_k.lock()
            && let Some(ref mut ch) = *g
        {
            let _ = ch.kill();
        }
        PyVal::NONE
    });

    let ch_t = Arc::clone(&child_arc);
    let terminate_fn = make_fn("terminate", move |_, _| {
        if let Ok(mut g) = ch_t.lock()
            && let Some(ref mut ch) = *g
        {
            let _ = ch.kill();
        }
        PyVal::NONE
    });

    let rc_attr = Arc::clone(&returncode);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        match name.as_str() {
            "returncode" => match rc_attr.lock().ok().and_then(|g| *g) {
                Some(c) => py_int_val(c),
                None => PyVal::NONE,
            },
            _ => raise_exc(
                "AttributeError",
                format!("'Process' object has no attribute '{name}'"),
            ),
        }
    });

    let proc_obj = make_native_obj(
        "Process",
        vec![
            ("pid".to_owned(), py_int_val(pid)),
            ("stdin".to_owned(), stdin_py),
            ("stdout".to_owned(), stdout_py),
            ("stderr".to_owned(), stderr_py),
            ("wait".to_owned(), wait_fn),
            ("communicate".to_owned(), communicate_fn),
            ("kill".to_owned(), kill_fn),
            ("terminate".to_owned(), terminate_fn),
            ("__getattr__".to_owned(), getattr_fn),
        ],
    );
    make_ready_awaitable(proc_obj)
}

// =========================================================================
// Public Module Builders (`asyncio` and `asyncio.subprocess`)
// =========================================================================

pub(crate) fn build_asyncio_subprocess_module() -> PyVal {
    make_module(
        "asyncio.subprocess",
        vec![
            ("PIPE".to_owned(), py_int_val(SUBPROC_PIPE)),
            ("STDOUT".to_owned(), py_int_val(SUBPROC_STDOUT)),
            ("DEVNULL".to_owned(), py_int_val(SUBPROC_DEVNULL)),
        ],
    )
}

pub(crate) fn build_asyncio_module() -> PyVal {
    let excs = ensure_asyncio_exceptions();
    let subproc_mod = build_asyncio_subprocess_module();

    let run_fn = make_fn("run", |args, _| {
        let Some(&main_coro) = args.first() else {
            return raise_exc("TypeError", "run() missing 1 required positional argument");
        };
        if current_running_loop().is_some() {
            return raise_exc(
                "RuntimeError",
                "asyncio.run() cannot be called from a running event loop",
            );
        }
        let lp = match LoopState::new() {
            Ok(l) => l,
            Err(e) => return py_io_err(&e),
        };
        let task = TaskState::spawn(Arc::clone(&lp), main_coro, None);
        if ops::has_exc() {
            lp.close();
            return PyVal::NONE;
        }
        let _ = wrap_task_obj(Arc::clone(&task));
        let res = lp.run_until_complete(&task.future);
        // Cancel any lingering background tasks on loop shutdown.
        let leftover = lp.pending_tasks();
        for t in leftover {
            let _ = t.cancel(None);
        }
        lp.close();
        res
    });

    let sleep_fn = make_fn("sleep", |args, kw| {
        let delay = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "delay"))
            .and_then(as_f64)
            .unwrap_or(0.0);
        let result = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "result"))
            .unwrap_or(PyVal::NONE);
        if delay <= 0.0 {
            return make_sleep_zero_awaitable(result);
        }
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let fut = FutureState::new(Arc::clone(&lp));
        let fut_obj = wrap_future_obj(Arc::clone(&fut));
        pin(result);
        let f_c = Arc::clone(&fut);
        let tc = lp.schedule_rust_after(Duration::from_secs_f64(delay), move |_| {
            let _ = f_c.set_result(result);
        });
        fut.set_on_cancel(move |_| {
            tc.store(true, AtomicOrdering::Release);
        });
        fut_obj
    });

    let create_task_fn = make_fn("create_task", |args, kw| {
        let Some(&coro) = args.first() else {
            return raise_exc("TypeError", "create_task() missing 1 required argument");
        };
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let name = kw_get(kw, "name").filter(|v| !v.is_none()).map(fmt::py_str);
        let task = TaskState::spawn(lp, coro, name);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        wrap_task_obj(task)
    });

    let ensure_future_fn = make_fn("ensure_future", |args, kw| {
        let Some(&aw) = args.first() else {
            return raise_exc("TypeError", "ensure_future() missing 1 required argument");
        };
        let lp = if let Some(lv) = kw_get(kw, "loop").filter(|v| !v.is_none())
            && let Some(lh) = extract_payload::<LoopHandle>(lv)
        {
            Arc::clone(&lh.0)
        } else {
            match get_or_create_event_loop() {
                Ok(l) => l,
                Err(e) => return raise_exc("RuntimeError", e),
            }
        };
        match ensure_future_in(&lp, aw) {
            Ok((_, obj)) => obj,
            Err(e) => e,
        }
    });

    let gather_fn = make_fn("gather", |args, kw| {
        let lp = match get_or_create_event_loop() {
            Ok(l) => l,
            Err(e) => return raise_exc("RuntimeError", e),
        };
        let ret_exc = kw_get(kw, "return_exceptions").is_some_and(ops::py_truthy);
        asyncio_gather_impl(&lp, args, ret_exc)
    });

    let wait_for_fn = make_fn("wait_for", |args, kw| {
        let Some(&aw) = args.first() else {
            return raise_exc("TypeError", "wait_for() missing required argument 'fut'");
        };
        let timeout = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "timeout"))
            .filter(|v| !v.is_none())
            .and_then(as_f64);
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        asyncio_wait_for_impl(&lp, aw, timeout)
    });

    let wait_fn = make_fn("wait", |args, kw| {
        let Some(&fs) = args.first() else {
            return raise_exc("TypeError", "wait() missing required argument 'fs'");
        };
        let timeout = kw_get(kw, "timeout")
            .filter(|v| !v.is_none())
            .and_then(as_f64);
        let return_when = kw_get(kw, "return_when")
            .and_then(as_str_exact)
            .unwrap_or_else(|| ALL_COMPLETED.to_owned());
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        asyncio_wait_impl(&lp, fs, timeout, &return_when)
    });

    let shield_fn = make_fn("shield", |args, _| {
        let Some(&arg) = args.first() else {
            return raise_exc("TypeError", "shield() missing 1 required argument");
        };
        let lp = match get_or_create_event_loop() {
            Ok(l) => l,
            Err(e) => return raise_exc("RuntimeError", e),
        };
        asyncio_shield_impl(&lp, arg)
    });

    let timeout_fn = make_fn("timeout", |args, _| {
        let delay = args
            .first()
            .filter(|v| !v.is_none())
            .and_then(|&v| as_f64(v));
        make_timeout_ctx(delay)
    });

    let to_thread_fn = make_fn("to_thread", |args, kw| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "to_thread() missing required argument 'func'");
        };
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        spawn_in_worker_thread(&lp, func, args[1..].to_vec(), kw.to_vec())
    });

    let get_running_loop_fn = make_fn("get_running_loop", |_, _| match require_running_loop() {
        Ok(l) => wrap_loop_obj(l),
        Err(e) => e,
    });

    let get_event_loop_fn = make_fn("get_event_loop", |_, _| match get_or_create_event_loop() {
        Ok(l) => wrap_loop_obj(l),
        Err(e) => raise_exc("RuntimeError", e),
    });

    let new_event_loop_fn = make_fn("new_event_loop", |_, _| match LoopState::new() {
        Ok(l) => wrap_loop_obj(l),
        Err(e) => py_io_err(&e),
    });

    let set_event_loop_fn = make_fn("set_event_loop", |args, _| {
        let Some(&v) = args.first() else {
            return PyVal::NONE;
        };
        if v.is_none() {
            DEFAULT_LOOP.with(|slot| *slot.borrow_mut() = None);
        } else if let Some(lh) = extract_payload::<LoopHandle>(v) {
            DEFAULT_LOOP.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&lh.0)));
        }
        PyVal::NONE
    });

    let current_task_fn = make_fn("current_task", |args, _| {
        let lp = if let Some(&lv) = args.first()
            && !lv.is_none()
            && let Some(lh) = extract_payload::<LoopHandle>(lv)
        {
            Arc::clone(&lh.0)
        } else {
            match require_running_loop() {
                Ok(l) => l,
                Err(e) => return e,
            }
        };
        lp.get_current_task()
            .map(|t| t.future.self_val())
            .unwrap_or(PyVal::NONE)
    });

    let all_tasks_fn = make_fn("all_tasks", |args, _| {
        let lp = if let Some(&lv) = args.first()
            && !lv.is_none()
            && let Some(lh) = extract_payload::<LoopHandle>(lv)
        {
            Arc::clone(&lh.0)
        } else {
            match require_running_loop() {
                Ok(l) => l,
                Err(e) => return e,
            }
        };
        let items: Vec<PyVal> = lp
            .pending_tasks()
            .into_iter()
            .map(|t| t.future.self_val())
            .filter(|v| !v.is_none())
            .collect();
        pyc_rt::dict_storage::alloc_set_from_items(items)
    });

    let isfuture_fn = make_fn("isfuture", |args, _| {
        PyVal::from_bool(args.first().and_then(|&v| extract_future(v)).is_some())
    });

    let iscoroutine_fn = make_fn("iscoroutine", |args, _| {
        let b = args
            .first()
            .and_then(|v| v.as_obj())
            .is_some_and(|id| {
                pyc_rt::arena::with_obj(id, |o| {
                    matches!(o, PyObject::Generator(g) if g.kind == pyc_rt::heap::PyGenKind::Coroutine)
                })
                .unwrap_or(false)
            });
        PyVal::from_bool(b)
    });

    let future_ctor = make_fn("Future", |_, kw| {
        let lp = if let Some(lv) = kw_get(kw, "loop").filter(|v| !v.is_none())
            && let Some(lh) = extract_payload::<LoopHandle>(lv)
        {
            Arc::clone(&lh.0)
        } else {
            match get_or_create_event_loop() {
                Ok(l) => l,
                Err(e) => return raise_exc("RuntimeError", e),
            }
        };
        wrap_future_obj(FutureState::new(lp))
    });

    let task_group_ctor = make_fn("TaskGroup", |_, _| make_task_group());

    let queue_ctor = make_fn("Queue", |args, kw| {
        let maxsize = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "maxsize"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        make_asyncio_queue(maxsize)
    });

    let lock_ctor = make_fn("Lock", |_, _| make_asyncio_lock());
    let event_ctor = make_fn("Event", |_, _| make_asyncio_event());
    let sem_ctor = make_fn("Semaphore", |args, kw| {
        let val = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "value"))
            .and_then(as_i64)
            .unwrap_or(1);
        make_asyncio_semaphore(val, None)
    });
    let bsem_ctor = make_fn("BoundedSemaphore", |args, kw| {
        let val = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "value"))
            .and_then(as_i64)
            .unwrap_or(1);
        make_asyncio_semaphore(val, Some(val))
    });

    let open_conn_fn = make_fn("open_connection", asyncio_open_connection_impl);
    let start_srv_fn = make_fn("start_server", asyncio_start_server_impl);

    let subproc_exec_fn = make_fn("create_subprocess_exec", |args, kw| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Some(&prog) = args.first() else {
            return raise_exc(
                "TypeError",
                "create_subprocess_exec() missing required program argument",
            );
        };
        let mut cmd = Command::new(fmt::py_str(prog));
        for &a in &args[1..] {
            cmd.arg(fmt::py_str(a));
        }
        spawn_async_process(&lp, cmd, kw)
    });

    let subproc_shell_fn = make_fn("create_subprocess_shell", |args, kw| {
        let lp = match require_running_loop() {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Some(&cmd_v) = args.first() else {
            return raise_exc(
                "TypeError",
                "create_subprocess_shell() missing required cmd argument",
            );
        };
        let cmd_str = fmt::py_str(cmd_v);
        #[cfg(unix)]
        let cmd = {
            let mut c = Command::new("/bin/sh");
            c.arg("-c").arg(cmd_str);
            c
        };
        #[cfg(not(unix))]
        let cmd = {
            let mut c = Command::new("cmd");
            c.arg("/C").arg(cmd_str);
            c
        };
        spawn_async_process(&lp, cmd, kw)
    });

    make_module(
        "asyncio",
        vec![
            ("run".to_owned(), run_fn),
            ("sleep".to_owned(), sleep_fn),
            ("create_task".to_owned(), create_task_fn),
            ("ensure_future".to_owned(), ensure_future_fn),
            ("gather".to_owned(), gather_fn),
            ("wait_for".to_owned(), wait_for_fn),
            ("wait".to_owned(), wait_fn),
            ("shield".to_owned(), shield_fn),
            ("timeout".to_owned(), timeout_fn),
            ("to_thread".to_owned(), to_thread_fn),
            ("get_running_loop".to_owned(), get_running_loop_fn),
            ("get_event_loop".to_owned(), get_event_loop_fn),
            ("new_event_loop".to_owned(), new_event_loop_fn),
            ("set_event_loop".to_owned(), set_event_loop_fn),
            ("current_task".to_owned(), current_task_fn),
            ("all_tasks".to_owned(), all_tasks_fn),
            ("isfuture".to_owned(), isfuture_fn),
            ("iscoroutine".to_owned(), iscoroutine_fn),
            ("Future".to_owned(), future_ctor),
            ("TaskGroup".to_owned(), task_group_ctor),
            ("Queue".to_owned(), queue_ctor),
            ("Lock".to_owned(), lock_ctor),
            ("Event".to_owned(), event_ctor),
            ("Semaphore".to_owned(), sem_ctor),
            ("BoundedSemaphore".to_owned(), bsem_ctor),
            ("open_connection".to_owned(), open_conn_fn),
            ("start_server".to_owned(), start_srv_fn),
            ("create_subprocess_exec".to_owned(), subproc_exec_fn),
            ("create_subprocess_shell".to_owned(), subproc_shell_fn),
            ("subprocess".to_owned(), subproc_mod),
            ("FIRST_COMPLETED".to_owned(), py_str_val(FIRST_COMPLETED)),
            ("FIRST_EXCEPTION".to_owned(), py_str_val(FIRST_EXCEPTION)),
            ("ALL_COMPLETED".to_owned(), py_str_val(ALL_COMPLETED)),
            ("CancelledError".to_owned(), excs.cancelled),
            ("InvalidStateError".to_owned(), excs.invalid_state),
            ("TimeoutError".to_owned(), excs.timeout),
            ("IncompleteReadError".to_owned(), excs.incomplete_read),
            ("LimitOverrunError".to_owned(), excs.limit_overrun),
            ("QueueEmpty".to_owned(), excs.queue_empty),
            ("QueueFull".to_owned(), excs.queue_full),
            (
                "SendfileNotAvailableError".to_owned(),
                excs.sendfile_unavail,
            ),
        ],
    )
}
