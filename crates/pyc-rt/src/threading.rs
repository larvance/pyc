//! Phase 6 & Phase 24 Free-Threaded Multi-Threading primitives (`threading`, `_thread`, `queue`)
//! backed by real OS threads with zero global-lock contention and STW safepoint registration.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::arena::{self, BlockingScope, PythonThreadGuard};
use crate::heap::{
    PyEventState, PyLockState, PyObject, PyQueueState, PyThreadState, alloc, current_tid, dec_ref,
    frame_enter, frame_exit, inc_ref, make_int, raise_msg,
};
use crate::ops;
use crate::val::{ObjId, PyVal};

/// Constructs a `threading.Thread(target=..., args=..., kwargs=..., name=...)`.
pub fn make_thread(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let target = kw
        .iter()
        .find(|(k, _)| k == "target")
        .map(|(_, v)| *v)
        .or_else(|| args.get(1).copied())
        .unwrap_or(PyVal::NONE);
    let args_val = kw
        .iter()
        .find(|(k, _)| k == "args")
        .map(|(_, v)| *v)
        .or_else(|| args.get(3).copied());
    let kwargs_val = kw
        .iter()
        .find(|(k, _)| k == "kwargs")
        .map(|(_, v)| *v)
        .or_else(|| args.get(4).copied());
    let name = kw
        .iter()
        .find(|(k, _)| k == "name")
        .map(|(_, v)| crate::fmt::py_str(*v))
        .unwrap_or_else(|| "Thread".to_owned());

    let call_args = match args_val {
        Some(v) if !v.is_none() => ops::collect_iterable(v),
        _ => Vec::new(),
    };
    let call_kwargs: Vec<(String, PyVal)> = match kwargs_val {
        Some(v) if !v.is_none() => {
            let raw_pairs = v
                .as_obj()
                .and_then(|id| {
                    arena::with_obj(id, |obj| match obj {
                        PyObject::Dict(d) => Some(d.pairs_vec()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_default();
            raw_pairs
                .into_iter()
                .map(|(k, val)| (crate::fmt::py_str(k), val))
                .collect()
        }
        _ => Vec::new(),
    };

    let state = Arc::new(PyThreadState {
        name,
        target,
        args: call_args,
        kwargs: call_kwargs,
        started: AtomicBool::new(false),
        alive: AtomicBool::new(false),
        handle: Mutex::new(None),
    });

    alloc(PyObject::Thread(state))
}

/// Starts a `threading.Thread` on a real OS thread (`std::thread::spawn`).
pub fn thread_start(recv_id: ObjId) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Thread(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    let Some(st) = state else {
        return PyVal::NONE;
    };
    if st.started.swap(true, Ordering::SeqCst) {
        return raise_msg("RuntimeError", "threads can only be started once");
    }

    // Retain references to target & arguments for the lifetime of the spawned OS thread.
    inc_ref(st.target);
    for &a in &st.args {
        inc_ref(a);
    }
    for &(_, v) in &st.kwargs {
        inc_ref(v);
    }
    st.alive.store(true, Ordering::SeqCst);

    crate::arena::mark_multi_threaded();
    let st_clone = Arc::clone(&st);
    let handle = std::thread::spawn(move || {
        let _thread_guard = PythonThreadGuard::enter();
        frame_enter();
        if !st_clone.target.is_none() {
            let _ = ops::call_value(st_clone.target, &st_clone.args, &st_clone.kwargs);
        }
        frame_exit(PyVal::NONE);
        dec_ref(st_clone.target);
        for &a in &st_clone.args {
            dec_ref(a);
        }
        for &(_, v) in &st_clone.kwargs {
            dec_ref(v);
        }
        st_clone.alive.store(false, Ordering::SeqCst);
    });

    if let Ok(mut guard) = st.handle.lock() {
        *guard = Some(handle);
    }
    PyVal::NONE
}

/// Joins a started `threading.Thread`, blocking until it finishes (detaching from STW GC while waiting).
pub fn thread_join(recv_id: ObjId) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Thread(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    if let Some(st) = state {
        let handle = st.handle.lock().ok().and_then(|mut g| g.take());
        if let Some(h) = handle {
            let _blocking = BlockingScope::enter();
            let _ = h.join();
        }
    }
    PyVal::NONE
}

pub fn thread_is_alive(recv_id: ObjId) -> PyVal {
    let alive = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Thread(st) => st.alive.load(Ordering::SeqCst),
        _ => false,
    })
    .unwrap_or(false);
    PyVal::from_bool(alive)
}

/// Constructs a `threading.Lock()` or `threading.RLock()`.
pub fn make_lock(reentrant: bool) -> PyVal {
    let st = Arc::new(PyLockState {
        reentrant,
        inner: Mutex::new((None, 0)),
        cv: Condvar::new(),
    });
    alloc(PyObject::Lock(st))
}

pub fn lock_acquire(recv_id: ObjId, blocking: bool) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Lock(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    let Some(st) = state else {
        return PyVal::FALSE;
    };
    let tid = current_tid();
    let mut guard = arena::lock_mutex(&st.inner);
    loop {
        match *guard {
            (None, _) => {
                *guard = (Some(tid), 1);
                return PyVal::TRUE;
            }
            (Some(owner), count) if st.reentrant && owner == tid => {
                *guard = (Some(tid), count.saturating_add(1));
                return PyVal::TRUE;
            }
            _ => {
                if !blocking {
                    return PyVal::FALSE;
                }
                let _blocking = BlockingScope::enter();
                guard = match st.cv.wait(guard) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
        }
    }
}

pub fn lock_release(recv_id: ObjId) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Lock(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    let Some(st) = state else {
        return PyVal::NONE;
    };
    let mut guard = arena::lock_mutex(&st.inner);
    if guard.1 == 0 {
        drop(guard);
        return raise_msg("RuntimeError", "release unlocked lock");
    }
    guard.1 -= 1;
    if guard.1 == 0 {
        guard.0 = None;
        st.cv.notify_one();
    }
    PyVal::NONE
}

/// Constructs a `threading.Event()`.
pub fn make_event() -> PyVal {
    let st = Arc::new(PyEventState {
        flag: Mutex::new(false),
        cv: Condvar::new(),
    });
    alloc(PyObject::Event(st))
}

pub fn event_set(recv_id: ObjId) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Event(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    if let Some(st) = state {
        *arena::lock_mutex(&st.flag) = true;
        st.cv.notify_all();
    }
    PyVal::NONE
}

pub fn event_clear(recv_id: ObjId) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Event(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    if let Some(st) = state {
        *arena::lock_mutex(&st.flag) = false;
    }
    PyVal::NONE
}

pub fn event_is_set(recv_id: ObjId) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Event(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    let set = state.is_some_and(|st| *arena::lock_mutex(&st.flag));
    PyVal::from_bool(set)
}

pub fn event_wait(recv_id: ObjId, timeout_secs: Option<f64>) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Event(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    let Some(st) = state else {
        return PyVal::FALSE;
    };
    let mut guard = arena::lock_mutex(&st.flag);
    if *guard {
        return PyVal::TRUE;
    }
    let _blocking = BlockingScope::enter();
    match timeout_secs {
        Some(secs) => {
            let dur = Duration::from_secs_f64(secs.max(0.0));
            let res = st.cv.wait_timeout_while(guard, dur, |f| !*f);
            let is_set = match res {
                Ok((g, _)) => *g,
                Err(p) => *p.into_inner().0,
            };
            PyVal::from_bool(is_set)
        }
        None => {
            while !*guard {
                guard = match st.cv.wait(guard) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
            PyVal::TRUE
        }
    }
}

/// Constructs a thread-safe `queue.Queue()`.
pub fn make_queue() -> PyVal {
    let st = Arc::new(PyQueueState {
        items: Mutex::new(VecDeque::new()),
        cv: Condvar::new(),
    });
    alloc(PyObject::Queue(st))
}

pub fn queue_put(recv_id: ObjId, val: PyVal) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Queue(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    if let Some(st) = state {
        inc_ref(val);
        arena::lock_mutex(&st.items).push_back(val);
        st.cv.notify_one();
    }
    PyVal::NONE
}

pub fn queue_get(recv_id: ObjId, block: bool) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Queue(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    let Some(st) = state else {
        return PyVal::NONE;
    };
    let mut q = arena::lock_mutex(&st.items);
    loop {
        if let Some(v) = q.pop_front() {
            drop(q);
            // Ownership transferred to current frame temp pool (so pop decrements queue's ref cleanly).
            if let Some(id) = v.as_obj()
                && crate::heap::has_active_temp_frame()
            {
                crate::heap::push_temp_root(id);
            }
            return v;
        }
        if !block {
            drop(q);
            return raise_msg("RuntimeError", "queue is empty");
        }
        let _blocking = BlockingScope::enter();
        q = match st.cv.wait(q) {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
    }
}

pub fn queue_empty(recv_id: ObjId) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Queue(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    let empty = state.is_none_or(|st| arena::lock_mutex(&st.items).is_empty());
    PyVal::from_bool(empty)
}

pub fn queue_qsize(recv_id: ObjId) -> PyVal {
    let state = arena::with_obj(recv_id, |obj| match obj {
        PyObject::Queue(st) => Some(Arc::clone(st)),
        _ => None,
    })
    .flatten();
    let len = state.map_or(0, |st| arena::lock_mutex(&st.items).len() as i64);
    make_int(len)
}
