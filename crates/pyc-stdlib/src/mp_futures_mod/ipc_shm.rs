//! Pipe connections, process state, and `multiprocessing.shared_memory`.

#[allow(unused_imports)]
use super::*;

pub(super) struct ConnFd {
    pub(super) fd: Mutex<i32>,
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

pub(super) fn wrap_pipe_conn(fd: i32) -> PyVal {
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

pub(super) struct ProcessState {
    pub(super) name: String,
    pub(super) target: PyVal,
    pub(super) args: Vec<PyVal>,
    pub(super) kwargs: Vec<(String, PyVal)>,
    pub(super) pid: Option<i32>,
    pub(super) exitcode: Option<i32>,
    pub(super) daemon: bool,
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

pub(super) static PROC_SEQ: AtomicU64 = AtomicU64::new(1);
pub(super) static SHM_SEQ: AtomicU64 = AtomicU64::new(1);

pub(super) fn make_shared_buf_view(region: Arc<Mutex<os_ipc::SharedRegion>>) -> PyVal {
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
