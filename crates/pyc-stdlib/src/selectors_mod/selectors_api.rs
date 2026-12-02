//! `selectors` (`DefaultSelector`, `PollSelector`, `EpollSelector`) module.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_selector_key(fileobj: PyVal, fd: i32, events: u32, data: PyVal) -> PyVal {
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
pub(super) struct SelEntry {
    pub(super) fileobj: PyVal,
    pub(super) fd: i32,
    pub(super) events: u32,
    pub(super) key_obj: PyVal,
}

pub(super) fn make_selector_instance(type_name: &'static str, use_epoll: bool) -> PyVal {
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
