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

mod combinators;
mod event_loop;
mod future_task;
mod loop_io;
mod server_subproc;
mod streams;
mod sync_prims;

#[allow(unused_imports)]
use combinators::*;
#[allow(unused_imports)]
use event_loop::*;
#[allow(unused_imports)]
use future_task::*;
#[allow(unused_imports)]
use loop_io::*;
#[allow(unused_imports)]
use server_subproc::*;
#[allow(unused_imports)]
use streams::*;
#[allow(unused_imports)]
use sync_prims::*;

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
