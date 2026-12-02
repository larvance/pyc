//! PEP 669 `sys.monitoring` module construction and callback registration.

#[allow(unused_imports)]
use super::*;

/// Syncs a mutation to `frame.f_trace` back to the owning thread's live shadow stack frame.
pub fn sync_live_frame_trace(live_depth: usize, new_trace: Option<PyVal>) {
    if let Some(t) = new_trace {
        inc_ref(t);
    }
    let old = with_thread_mut(|ts| {
        ts.tb_stack
            .get_mut(live_depth)
            .and_then(|f| std::mem::replace(&mut f.local_trace, new_trace))
    });
    if let Some(o) = old {
        dec_ref(o);
    }
}

// =========================================================================
// `sys` Functions (`_getframe`, `exc_info`, `exception`, `settrace`, `setprofile`)
// =========================================================================

pub(super) fn make_native_fn<F>(name: &str, f: F) -> PyVal
where
    F: Fn(&[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync + 'static,
{
    alloc(PyObject::NativeFn {
        name: name.to_owned(),
        func: NativeFnWrapper(Arc::new(f)),
    })
}

pub fn build_sys_getframe_fn() -> PyVal {
    make_native_fn("_getframe", |args, _| {
        let depth = match args.first() {
            None => 0i64,
            Some(&v) => match crate::heap::as_i64(v) {
                Some(n) => n,
                None => return raise_msg("TypeError", "an integer is required"),
            },
        };
        if depth < 0 {
            return raise_msg("ValueError", "call stack is not deep enough");
        }
        match materialize_frame_at(depth as usize) {
            Some(fr) => fr,
            None => raise_msg("ValueError", "call stack is not deep enough"),
        }
    })
}

pub fn build_sys_exc_info_fn() -> PyVal {
    make_native_fn("exc_info", |_, _| {
        let active = with_thread(|ts| ts.handled_exc_stack.last().copied());
        match active {
            Some(exc) => {
                let cls = with_rt(|rt| rt.type_of(exc));
                let tb = get_or_materialize_exc_traceback(exc);
                alloc(PyObject::Tuple(vec![cls, exc, tb]))
            }
            None => alloc(PyObject::Tuple(vec![PyVal::NONE, PyVal::NONE, PyVal::NONE])),
        }
    })
}

pub fn build_sys_exception_fn() -> PyVal {
    make_native_fn("exception", |_, _| {
        with_thread(|ts| ts.handled_exc_stack.last().copied()).unwrap_or(PyVal::NONE)
    })
}

pub fn build_sys_settrace_fn() -> PyVal {
    make_native_fn("settrace", |args, _| {
        let Some(&func) = args.first() else {
            return raise_msg(
                "TypeError",
                "settrace() takes exactly one argument (0 given)",
            );
        };
        let new_fn = if func.is_none() { None } else { Some(func) };
        if let Some(f) = new_fn {
            inc_ref(f);
        }
        let (prev, delta) = with_thread_mut(|ts| {
            let had = ts.trace_fn.is_some();
            let has = new_fn.is_some();
            let prev = std::mem::replace(&mut ts.trace_fn, new_fn);
            // If disabling, also clear local_trace on existing stack frames.
            if !has {
                for fr in &mut ts.tb_stack {
                    if let Some(lt) = fr.local_trace.take() {
                        dec_ref(lt);
                    }
                }
            }
            (prev, (had, has))
        });
        if let Some(p) = prev {
            dec_ref(p);
        }
        match delta {
            (false, true) => {
                ACTIVE_THREAD_HOOKS.fetch_add(1, Ordering::AcqRel);
            }
            (true, false) => {
                let _ =
                    ACTIVE_THREAD_HOOKS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                        Some(c.saturating_sub(1))
                    });
            }
            _ => {}
        }
        refresh_trace_active();
        PyVal::NONE
    })
}

pub fn build_sys_gettrace_fn() -> PyVal {
    make_native_fn("gettrace", |_, _| {
        with_thread(|ts| ts.trace_fn).unwrap_or(PyVal::NONE)
    })
}

pub fn build_sys_setprofile_fn() -> PyVal {
    make_native_fn("setprofile", |args, _| {
        let Some(&func) = args.first() else {
            return raise_msg(
                "TypeError",
                "setprofile() takes exactly one argument (0 given)",
            );
        };
        let new_fn = if func.is_none() { None } else { Some(func) };
        if let Some(f) = new_fn {
            inc_ref(f);
        }
        let (prev, delta) = with_thread_mut(|ts| {
            let had = ts.profile_fn.is_some();
            let has = new_fn.is_some();
            let prev = std::mem::replace(&mut ts.profile_fn, new_fn);
            (prev, (had, has))
        });
        if let Some(p) = prev {
            dec_ref(p);
        }
        match delta {
            (false, true) => {
                ACTIVE_THREAD_HOOKS.fetch_add(1, Ordering::AcqRel);
            }
            (true, false) => {
                let _ =
                    ACTIVE_THREAD_HOOKS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                        Some(c.saturating_sub(1))
                    });
            }
            _ => {}
        }
        refresh_trace_active();
        PyVal::NONE
    })
}

pub fn build_sys_getprofile_fn() -> PyVal {
    make_native_fn("getprofile", |_, _| {
        with_thread(|ts| ts.profile_fn).unwrap_or(PyVal::NONE)
    })
}

// =========================================================================
// PEP 669 `sys.monitoring` Module Builder
// =========================================================================

pub(super) fn get_or_create_missing_sentinel() -> PyVal {
    let st = lock_mutex(monitoring_state());
    if let Some(v) = st.missing_sentinel {
        return v;
    }
    drop(st);
    let obj = alloc(PyObject::NativeObj {
        type_name: "sys.monitoring.MISSING".to_owned(),
        attrs: Vec::new(),
        payload: NativePayload(Arc::new(())),
    });
    if let Some(id) = obj.as_obj() {
        arena::mark_immortal(id);
    }
    let mut st = lock_mutex(monitoring_state());
    *st.missing_sentinel.get_or_insert(obj)
}

pub(super) fn get_or_create_disable_sentinel() -> PyVal {
    let st = lock_mutex(monitoring_state());
    if let Some(v) = st.disable_sentinel {
        return v;
    }
    drop(st);
    let obj = alloc(PyObject::NativeObj {
        type_name: "sys.monitoring.DISABLE".to_owned(),
        attrs: Vec::new(),
        payload: NativePayload(Arc::new(())),
    });
    if let Some(id) = obj.as_obj() {
        arena::mark_immortal(id);
    }
    let mut st = lock_mutex(monitoring_state());
    *st.disable_sentinel.get_or_insert(obj)
}

pub(super) fn parse_tool_id(v: PyVal) -> Result<usize, PyVal> {
    let Some(n) = crate::heap::as_i64(v) else {
        return Err(raise_msg("TypeError", "tool_id must be an integer"));
    };
    if !(0..MAX_TOOLS as i64).contains(&n) {
        return Err(raise_msg(
            "ValueError",
            format!("tool_id {n} is out of range (0..5)"),
        ));
    }
    Ok(n as usize)
}

pub fn build_sys_monitoring_module() -> PyVal {
    let missing = get_or_create_missing_sentinel();
    let disable = get_or_create_disable_sentinel();

    let events_obj = alloc(PyObject::NativeObj {
        type_name: "sys.monitoring.events".to_owned(),
        attrs: vec![
            ("NO_EVENTS".to_owned(), make_int(i64::from(MON_NO_EVENTS))),
            ("PY_START".to_owned(), make_int(i64::from(MON_PY_START))),
            ("PY_RESUME".to_owned(), make_int(i64::from(MON_PY_RESUME))),
            ("PY_RETURN".to_owned(), make_int(i64::from(MON_PY_RETURN))),
            ("PY_YIELD".to_owned(), make_int(i64::from(MON_PY_YIELD))),
            ("CALL".to_owned(), make_int(i64::from(MON_CALL))),
            ("LINE".to_owned(), make_int(i64::from(MON_LINE))),
            (
                "INSTRUCTION".to_owned(),
                make_int(i64::from(MON_INSTRUCTION)),
            ),
            ("JUMP".to_owned(), make_int(i64::from(MON_JUMP))),
            (
                "BRANCH_LEFT".to_owned(),
                make_int(i64::from(MON_BRANCH_LEFT)),
            ),
            (
                "BRANCH_RIGHT".to_owned(),
                make_int(i64::from(MON_BRANCH_RIGHT)),
            ),
            (
                "STOP_ITERATION".to_owned(),
                make_int(i64::from(MON_STOP_ITERATION)),
            ),
            ("RAISE".to_owned(), make_int(i64::from(MON_RAISE))),
            (
                "EXCEPTION_HANDLED".to_owned(),
                make_int(i64::from(MON_EXCEPTION_HANDLED)),
            ),
            ("PY_UNWIND".to_owned(), make_int(i64::from(MON_PY_UNWIND))),
            ("PY_THROW".to_owned(), make_int(i64::from(MON_PY_THROW))),
            ("RERAISE".to_owned(), make_int(i64::from(MON_RERAISE))),
            ("C_RETURN".to_owned(), make_int(i64::from(MON_C_RETURN))),
            ("C_RAISE".to_owned(), make_int(i64::from(MON_C_RAISE))),
            ("BRANCH".to_owned(), make_int(i64::from(MON_BRANCH))),
        ],
        payload: NativePayload(Arc::new(())),
    });

    let use_tool_id = make_native_fn("use_tool_id", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "use_tool_id() missing tool_id");
        };
        let Some(&name_v) = args.get(1) else {
            return raise_msg("TypeError", "use_tool_id() missing name");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let name = fmt::py_str(name_v);
        let mut st = lock_mutex(monitoring_state());
        if st.tools[tid].name.is_some() {
            return raise_msg("ValueError", format!("tool {tid} is already in use"));
        }
        st.tools[tid].name = Some(name);
        PyVal::NONE
    });

    let free_tool_id = make_native_fn("free_tool_id", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "free_tool_id() missing tool_id");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let old_cbs: Vec<ObjId> = {
            let mut st = lock_mutex(monitoring_state());
            let cbs = st.tools[tid]
                .callbacks
                .drain()
                .filter_map(|(_, v)| v.as_obj())
                .collect();
            st.tools[tid].name = None;
            st.tools[tid].global_events = 0;
            st.tools[tid].local_events.clear();
            st.disabled_sites.retain(|&(t, _, _, _)| t != tid);
            cbs
        };
        if !old_cbs.is_empty() {
            dec_ref_many(old_cbs);
        }
        refresh_trace_active();
        PyVal::NONE
    });

    let clear_tool_id = make_native_fn("clear_tool_id", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "clear_tool_id() missing tool_id");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let old_cbs: Vec<ObjId> = {
            let mut st = lock_mutex(monitoring_state());
            let cbs = st.tools[tid]
                .callbacks
                .drain()
                .filter_map(|(_, v)| v.as_obj())
                .collect();
            st.tools[tid].global_events = 0;
            st.tools[tid].local_events.clear();
            st.disabled_sites.retain(|&(t, _, _, _)| t != tid);
            cbs
        };
        if !old_cbs.is_empty() {
            dec_ref_many(old_cbs);
        }
        refresh_trace_active();
        PyVal::NONE
    });

    let get_tool = make_native_fn("get_tool", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "get_tool() missing tool_id");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let name = lock_mutex(monitoring_state()).tools[tid].name.clone();
        match name {
            Some(s) => make_str(s),
            None => PyVal::NONE,
        }
    });

    let get_events = make_native_fn("get_events", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "get_events() missing tool_id");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let ev = lock_mutex(monitoring_state()).tools[tid].global_events;
        make_int(i64::from(ev))
    });

    let set_events = make_native_fn("set_events", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "set_events() missing tool_id");
        };
        let Some(&ev_v) = args.get(1) else {
            return raise_msg("TypeError", "set_events() missing event_set");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let Some(ev_i) = crate::heap::as_i64(ev_v) else {
            return raise_msg("TypeError", "event_set must be an integer");
        };
        {
            let mut st = lock_mutex(monitoring_state());
            st.tools[tid].global_events = ev_i as u32;
        }
        refresh_trace_active();
        PyVal::NONE
    });

    let get_local_events = make_native_fn("get_local_events", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "get_local_events() missing tool_id");
        };
        let Some(&code_v) = args.get(1) else {
            return raise_msg("TypeError", "get_local_events() missing code");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let Some(cid) = code_v.as_obj() else {
            return make_int(0);
        };
        let ev = lock_mutex(monitoring_state()).tools[tid]
            .local_events
            .get(&cid)
            .copied()
            .unwrap_or(0);
        make_int(i64::from(ev))
    });

    let set_local_events = make_native_fn("set_local_events", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "set_local_events() missing tool_id");
        };
        let Some(&code_v) = args.get(1) else {
            return raise_msg("TypeError", "set_local_events() missing code");
        };
        let Some(&ev_v) = args.get(2) else {
            return raise_msg("TypeError", "set_local_events() missing event_set");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let Some(cid) = code_v.as_obj() else {
            return raise_msg("TypeError", "expected code object");
        };
        let Some(ev_i) = crate::heap::as_i64(ev_v) else {
            return raise_msg("TypeError", "event_set must be an integer");
        };
        {
            let mut st = lock_mutex(monitoring_state());
            if ev_i == 0 {
                st.tools[tid].local_events.remove(&cid);
            } else {
                st.tools[tid].local_events.insert(cid, ev_i as u32);
            }
        }
        refresh_trace_active();
        PyVal::NONE
    });

    let register_callback = make_native_fn("register_callback", |args, _| {
        let Some(&tid_v) = args.first() else {
            return raise_msg("TypeError", "register_callback() missing tool_id");
        };
        let Some(&ev_v) = args.get(1) else {
            return raise_msg("TypeError", "register_callback() missing event");
        };
        let Some(&func_v) = args.get(2) else {
            return raise_msg("TypeError", "register_callback() missing func");
        };
        let tid = match parse_tool_id(tid_v) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let Some(ev_i) = crate::heap::as_i64(ev_v) else {
            return raise_msg("TypeError", "event must be an integer");
        };
        let ev_bit = ev_i as u32;
        if !func_v.is_none() {
            inc_ref(func_v);
        }
        let prev = {
            let mut st = lock_mutex(monitoring_state());
            if func_v.is_none() {
                st.tools[tid].callbacks.remove(&ev_bit)
            } else {
                st.tools[tid].callbacks.insert(ev_bit, func_v)
            }
        };
        if let Some(p) = prev {
            // Transfer ownership to caller (return value) without dropping prematurely.
            inc_ref(p);
            dec_ref(p);
            p
        } else {
            PyVal::NONE
        }
    });

    let restart_events = make_native_fn("restart_events", |_, _| {
        let mut st = lock_mutex(monitoring_state());
        st.disabled_sites.clear();
        PyVal::NONE
    });

    let attrs = vec![
        ("__name__".to_owned(), make_str("sys.monitoring")),
        ("DEBUGGER_ID".to_owned(), make_int(0)),
        ("COVERAGE_ID".to_owned(), make_int(1)),
        ("PROFILER_ID".to_owned(), make_int(2)),
        ("OPTIMIZER_ID".to_owned(), make_int(5)),
        ("MISSING".to_owned(), missing),
        ("DISABLE".to_owned(), disable),
        ("events".to_owned(), events_obj),
        ("use_tool_id".to_owned(), use_tool_id),
        ("free_tool_id".to_owned(), free_tool_id),
        ("clear_tool_id".to_owned(), clear_tool_id),
        ("get_tool".to_owned(), get_tool),
        ("get_events".to_owned(), get_events),
        ("set_events".to_owned(), set_events),
        ("get_local_events".to_owned(), get_local_events),
        ("set_local_events".to_owned(), set_local_events),
        ("register_callback".to_owned(), register_callback),
        ("restart_events".to_owned(), restart_events),
    ];
    alloc(PyObject::Module {
        name: "sys.monitoring".to_owned(),
        attrs: OrderedAttrMap::from_vec(attrs),
    })
}
