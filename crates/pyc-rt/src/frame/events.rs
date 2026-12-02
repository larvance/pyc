//! Tracing, profiling, and PEP 669 `sys.monitoring` event dispatchers.

#[allow(unused_imports)]
use super::*;

pub fn apply_tb_limit<T>(mut entries: Vec<T>, limit: Option<isize>) -> Vec<T> {
    if let Some(lim) = limit {
        if lim == 0 {
            entries.clear();
        } else if lim > 0 {
            entries.truncate(lim as usize);
        } else {
            let keep = lim.unsigned_abs();
            if entries.len() > keep {
                entries = entries.split_off(entries.len() - keep);
            }
        }
    }
    entries
}

/// Formats a single exception's summary line(s) including PEP 678 `__notes__`.
pub fn format_exception_only_lines(exc_val: PyVal) -> Vec<String> {
    let (tname, notes_val) = exc_val
        .as_obj()
        .and_then(|id| {
            arena::with_obj(id, |o| match o {
                PyObject::Exception(e) => Some((e.type_name.clone(), e.notes)),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| ("Exception".to_owned(), None));

    let msg = fmt::py_str(exc_val);
    let mut lines = Vec::new();
    if msg.is_empty() {
        lines.push(format!("{tname}\n"));
    } else {
        lines.push(format!("{tname}: {msg}\n"));
    }
    if let Some(nv) = notes_val
        && let Some(nid) = nv.as_obj()
        && let Some(items) = crate::heap::list_to_vals(nid)
    {
        for item in items {
            let note = fmt::py_str(item);
            lines.push(format!("{note}\n"));
        }
    }
    lines
}

/// Formats a full CPython 3.14-compatible exception traceback (including recursive `__cause__`
/// and `__context__` chains with cycle detection, source line snippets, and `__notes__`).
pub fn format_exception_chain(
    exc_val: PyVal,
    tb_override: Option<PyVal>,
    limit: Option<isize>,
    chain: bool,
) -> Vec<String> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    format_exception_chain_rec(exc_val, tb_override, limit, chain, &mut seen, &mut out);
    out
}

pub(super) fn format_exception_chain_rec(
    exc_val: PyVal,
    tb_override: Option<PyVal>,
    limit: Option<isize>,
    chain: bool,
    seen: &mut FxHashSet<ObjId>,
    out: &mut Vec<String>,
) {
    if let Some(id) = exc_val.as_obj()
        && !seen.insert(id)
    {
        return;
    }

    if chain
        && let Some(id) = exc_val.as_obj()
        && let Some((cause, context, suppress)) = arena::with_obj(id, |o| match o {
            PyObject::Exception(e) => Some((e.cause, e.context, e.suppress_context)),
            _ => None,
        })
        .flatten()
    {
        if let Some(c) = cause {
            if c.as_obj().is_some_and(|cid| !seen.contains(&cid)) {
                format_exception_chain_rec(c, None, limit, true, seen, out);
                out.push(
                    "\nThe above exception was the direct cause of the following exception:\n\n"
                        .to_owned(),
                );
            }
        } else if !suppress
            && let Some(ctx) = context
            && ctx.as_obj().is_some_and(|cid| !seen.contains(&cid))
        {
            format_exception_chain_rec(ctx, None, limit, true, seen, out);
            out.push(
                "\nDuring handling of the above exception, another exception occurred:\n\n"
                    .to_owned(),
            );
        }
    }

    let tb_val = match tb_override {
        Some(v) => v,
        None => get_or_materialize_exc_traceback(exc_val),
    };
    let entries = extract_tb_entries(tb_val, limit);
    if !entries.is_empty() {
        out.push("Traceback (most recent call last):\n".to_owned());
        for (file, lineno, func) in &entries {
            let mut s = format!("  File \"{file}\", line {lineno}, in {func}\n");
            if let Some(src_line) = read_source_line(file, *lineno) {
                s.push_str(&format!("    {src_line}\n"));
            }
            out.push(s);
        }
    }
    out.extend(format_exception_only_lines(exc_val));
}

// =========================================================================
// Safe Hook Invocation Helper (Re-entrancy + Lock-Depth + Temp-Frame Guarded)
// =========================================================================

pub(super) fn invoke_hook_safe(callee: PyVal, args: &[PyVal]) -> Option<PyVal> {
    if !arena::lock_depth_zero() {
        return None;
    }
    let already_in = with_thread_mut(|ts| {
        if ts.in_trace_hook {
            true
        } else {
            ts.in_trace_hook = true;
            false
        }
    });
    if already_in {
        return None;
    }
    let saved_exc = with_thread_mut(|ts| ts.pending_exc.take());
    frame_enter();
    let res = ops::call_value(callee, args, &[]);
    let hook_raised = with_thread(|ts| ts.pending_exc.is_some());
    if !hook_raised {
        inc_ref(res);
    }
    frame_exit(PyVal::NONE);
    with_thread_mut(|ts| {
        if !hook_raised {
            ts.pending_exc = saved_exc;
        }
        ts.in_trace_hook = false;
    });
    if hook_raised { None } else { Some(res) }
}

pub(super) fn dispatch_monitoring_event(
    event_bit: u32,
    code: PyVal,
    offset: i32,
    extra_args: &[PyVal],
) {
    let Some(code_id) = code.as_obj() else {
        return;
    };
    let (to_call, disable_val): (Vec<(usize, PyVal)>, Option<PyVal>) = {
        let st = lock_mutex(monitoring_state());
        let mut list = Vec::new();
        for (tid, tool) in st.tools.iter().enumerate() {
            let active_mask =
                tool.global_events | tool.local_events.get(&code_id).copied().unwrap_or(0);
            if (active_mask & event_bit) == 0 {
                continue;
            }
            if st
                .disabled_sites
                .contains(&(tid, event_bit, code_id, offset))
            {
                continue;
            }
            if let Some(&cb) = tool.callbacks.get(&event_bit) {
                inc_ref(cb);
                list.push((tid, cb));
            }
        }
        (list, st.disable_sentinel)
    };
    if to_call.is_empty() {
        return;
    }
    let mut call_args = Vec::with_capacity(2 + extra_args.len());
    call_args.push(code);
    call_args.push(make_int(i64::from(offset)));
    call_args.extend_from_slice(extra_args);
    for (tid, cb) in to_call {
        if let Some(res) = invoke_hook_safe(cb, &call_args) {
            if disable_val.is_some_and(|d| d == res) {
                let mut st = lock_mutex(monitoring_state());
                st.disabled_sites.insert((tid, event_bit, code_id, offset));
            }
            dec_ref(res);
        }
        dec_ref(cb);
    }
}

// =========================================================================
// Shadow-Stack Hooks (Called from ffi.rs / ops.rs)
// =========================================================================

/// Pushes a shadow-stack frame at function/module entry and fires `'call'` / `PY_START`
/// hooks when [`TRACE_ACTIVE`] is set.
#[inline]
pub fn on_tb_push(file: TbName, func: TbName, first_line: u32, argcount: u32) {
    let is_module = func == TB_NAME_MODULE;
    let fl = first_line.max(1);
    let cur_globals = with_thread_mut(|ts| {
        let cur_globals = ts.globals_stack.last().copied().flatten();
        let fid = ts.next_frame_id;
        ts.next_frame_id = fid.wrapping_add(1).max(1);
        ts.tb_stack.push(TracebackFrame {
            file,
            func,
            first_line: fl,
            line: fl,
            last_traced_line: 0,
            lasti: 0,
            argcount,
            is_module,
            globals: cur_globals,
            locals: Vec::new(),
            local_trace: None,
            code_obj: None,
            frame_id: fid,
            frame_obj: None,
        });
        cur_globals
    });
    if let Some(g) = cur_globals {
        arena::inc_ref_val(g);
    }

    if !TRACE_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    on_tb_push_slow();
}

#[cold]
pub(super) fn on_tb_push_slow() {
    let (in_hook, trace_fn, profile_fn, code_info) = with_thread(|ts| {
        if ts.in_trace_hook {
            return (true, None, None, None);
        }
        let info = ts
            .tb_stack
            .last()
            .map(|f| (f.file.to_arc(), f.func.to_arc(), f.first_line, f.argcount));
        (false, ts.trace_fn, ts.profile_fn, info)
    });
    if in_hook {
        return;
    }
    let Some((file, func, first_line, argcount)) = code_info else {
        return;
    };

    // 1. PEP 669 `PY_START(code, offset)`
    let code = get_or_create_code_obj(&file, &func, first_line, argcount, Vec::new());
    with_thread_mut(|ts| {
        if let Some(top) = ts.tb_stack.last_mut() {
            top.code_obj = Some(code);
        }
    });
    dispatch_monitoring_event(MON_PY_START, code, 0, &[]);

    // 2. Legacy `sys.settrace`: call(frame, 'call', None) -> store returned local trace fn.
    if let Some(tf) = trace_fn
        && let Some(frame) = materialize_top_frame_for_trace()
    {
        let ev = make_str("call");
        if let Some(ret) = invoke_hook_safe(tf, &[frame, ev, PyVal::NONE]) {
            if !ret.is_none() {
                with_thread_mut(|ts| {
                    if let Some(top) = ts.tb_stack.last_mut() {
                        top.local_trace = Some(ret);
                    }
                });
            } else {
                dec_ref(ret);
            }
        }
    }

    // 3. Legacy `sys.setprofile`: prof(frame, 'call', None)
    if let Some(pf) = profile_fn
        && let Some(frame) = materialize_top_frame_for_trace()
    {
        let ev = make_str("call");
        if let Some(ret) = invoke_hook_safe(pf, &[frame, ev, PyVal::NONE]) {
            dec_ref(ret);
        }
    }
}

/// Updates the current shadow-stack frame's line number and fires `'line'` / `LINE` hooks
/// when [`TRACE_ACTIVE`] is set.
#[inline]
pub fn on_tb_set_line(line: u32) {
    let changed = with_thread_mut(|ts| {
        if let Some(top) = ts.tb_stack.last_mut() {
            top.line = line;
            top.lasti = top.lasti.saturating_add(2);
            if !TRACE_ACTIVE.load(Ordering::Relaxed) || ts.in_trace_hook {
                return false;
            }
            if top.last_traced_line != line {
                top.last_traced_line = line;
                return true;
            }
        }
        false
    });
    if !changed {
        return;
    }
    on_tb_set_line_slow(line);
}

#[cold]
pub(super) fn on_tb_set_line_slow(line: u32) {
    let info = with_thread(|ts| {
        if ts.in_trace_hook {
            return None;
        }
        ts.tb_stack.last().map(|f| {
            (
                f.file.to_arc(),
                f.func.to_arc(),
                f.first_line,
                f.argcount,
                f.local_trace,
                f.code_obj,
            )
        })
    });
    let Some((file, func, first_line, argcount, local_trace, code_opt)) = info else {
        return;
    };

    // 1. PEP 669 `LINE(code, line_number)` — note: 2nd arg is `line`, NOT offset!
    let code = code_opt
        .unwrap_or_else(|| get_or_create_code_obj(&file, &func, first_line, argcount, Vec::new()));
    dispatch_monitoring_event(MON_LINE, code, line as i32, &[]);

    // 2. Legacy `sys.settrace` local trace function: local_trace(frame, 'line', None)
    if let Some(lt) = local_trace
        && let Some(frame) = materialize_top_frame_for_trace()
    {
        let ev = make_str("line");
        if let Some(ret) = invoke_hook_safe(lt, &[frame, ev, PyVal::NONE]) {
            if !ret.is_none() {
                let old = with_thread_mut(|ts| {
                    ts.tb_stack
                        .last_mut()
                        .and_then(|top| top.local_trace.replace(ret))
                });
                if let Some(o) = old {
                    dec_ref(o);
                }
            } else {
                dec_ref(ret);
            }
        }
    }
}

/// Pops the current shadow-stack frame on function return (or unwind) and fires `'return'` /
/// `PY_RETURN` / `PY_UNWIND` hooks when [`TRACE_ACTIVE`] is set.
#[inline]
pub fn on_tb_pop_ret(ret_val: PyVal) {
    if !TRACE_ACTIVE.load(Ordering::Relaxed) {
        let slow_frame = with_thread_mut(|ts| {
            if ts.pending_exc.is_some() {
                return Err(ts.pending_exc);
            }
            if let Some(frame) = ts.tb_stack.pop() {
                if frame.frame_obj.is_none()
                    && frame.globals.is_none()
                    && frame.local_trace.is_none()
                    && frame.locals.is_empty()
                {
                    return Ok(None);
                }
                return Ok(Some(frame));
            }
            Ok(None)
        });
        match slow_frame {
            Ok(None) => return,
            Ok(Some(frame)) => {
                cleanup_popped_frame(frame);
                return;
            }
            Err(Some(exc)) => {
                attach_unwinding_frame(exc);
                if let Some(frame) = with_thread_mut(|ts| ts.tb_stack.pop()) {
                    cleanup_popped_frame(frame);
                }
                return;
            }
            Err(None) => {}
        }
    }
    if let Some(exc) = with_thread(|ts| ts.pending_exc) {
        attach_unwinding_frame(exc);
    }
    if TRACE_ACTIVE.load(Ordering::Relaxed) {
        on_tb_pop_slow(ret_val);
    }
    if let Some(frame) = with_thread_mut(|ts| ts.tb_stack.pop()) {
        cleanup_popped_frame(frame);
    }
}

#[cold]
pub(super) fn cleanup_popped_frame(frame: TracebackFrame) {
    let mut to_dec: Vec<ObjId> = Vec::new();
    if let Some(fv) = frame.frame_obj {
        let final_locals = if !frame.is_module && !frame.locals.is_empty() {
            let g = resolve_frame_globals(frame.globals);
            let loc = materialize_locals_dict(false, g, &frame.locals);
            inc_ref(loc);
            Some(loc)
        } else {
            None
        };
        if let Some(fid) = fv.as_obj() {
            arena::with_obj_mut(fid, |o| {
                if let PyObject::Frame(fr) = o {
                    fr.lineno = i64::from(frame.line.max(1));
                    fr.lasti = i64::from(frame.lasti);
                    fr.frame_id = 0;
                    fr.live_depth = None;
                    if let Some(loc) = final_locals {
                        let old = std::mem::replace(&mut fr.locals, loc);
                        if let Some(oid) = old.as_obj() {
                            to_dec.push(oid);
                        }
                    }
                }
            });
            to_dec.push(fid);
        } else if let Some(loc) = final_locals
            && let Some(lid) = loc.as_obj()
        {
            to_dec.push(lid);
        }
    }
    if let Some(gid) = frame.globals.and_then(PyVal::as_obj) {
        to_dec.push(gid);
    }
    if let Some(ltid) = frame.local_trace.and_then(PyVal::as_obj) {
        to_dec.push(ltid);
    }
    for (_, lv) in frame.locals {
        if let Some(lid) = lv.as_obj() {
            to_dec.push(lid);
        }
    }
    if !to_dec.is_empty() {
        dec_ref_many(to_dec);
    }
}

#[cold]
pub(super) fn on_tb_pop_slow(ret_val: PyVal) {
    let info = with_thread(|ts| {
        if ts.in_trace_hook {
            return None;
        }
        let exc = ts.pending_exc;
        ts.tb_stack.last().map(|f| {
            (
                f.file.to_arc(),
                f.func.to_arc(),
                f.first_line,
                f.lasti,
                f.argcount,
                f.local_trace,
                ts.profile_fn,
                f.code_obj,
                exc,
            )
        })
    });
    let Some((file, func, first_line, lasti, argcount, local_trace, profile_fn, code_opt, exc)) =
        info
    else {
        return;
    };

    let code = code_opt
        .unwrap_or_else(|| get_or_create_code_obj(&file, &func, first_line, argcount, Vec::new()));

    if let Some(exc_val) = exc {
        // Exception unwind path
        dispatch_monitoring_event(MON_PY_UNWIND, code, lasti, &[exc_val]);
        if let Some(lt) = local_trace
            && let Some(frame) = materialize_top_frame_for_trace()
        {
            let ev = make_str("return");
            if let Some(r) = invoke_hook_safe(lt, &[frame, ev, PyVal::NONE]) {
                dec_ref(r);
            }
        }
        if let Some(pf) = profile_fn
            && let Some(frame) = materialize_top_frame_for_trace()
        {
            let ev = make_str("return");
            if let Some(r) = invoke_hook_safe(pf, &[frame, ev, PyVal::NONE]) {
                dec_ref(r);
            }
        }
    } else {
        // Normal return path
        dispatch_monitoring_event(MON_PY_RETURN, code, lasti, &[ret_val]);
        if let Some(lt) = local_trace
            && let Some(frame) = materialize_top_frame_for_trace()
        {
            let ev = make_str("return");
            if let Some(r) = invoke_hook_safe(lt, &[frame, ev, ret_val]) {
                dec_ref(r);
            }
        }
        if let Some(pf) = profile_fn
            && let Some(frame) = materialize_top_frame_for_trace()
        {
            let ev = make_str("return");
            if let Some(r) = invoke_hook_safe(pf, &[frame, ev, ret_val]) {
                dec_ref(r);
            }
        }
    }
}

/// Fires `'exception'` (`sys.settrace`) and `RAISE` (`sys.monitoring`) when an exception is raised.
#[inline]
pub fn on_raise_event(exc_val: PyVal) {
    if !TRACE_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    on_raise_event_slow(exc_val);
}

#[cold]
pub(super) fn on_raise_event_slow(exc_val: PyVal) {
    let info = with_thread(|ts| {
        if ts.in_trace_hook {
            return None;
        }
        ts.tb_stack.last().map(|f| {
            (
                f.file.to_arc(),
                f.func.to_arc(),
                f.first_line,
                f.lasti,
                f.argcount,
                f.local_trace,
                f.code_obj,
            )
        })
    });
    let Some((file, func, first_line, lasti, argcount, local_trace, code_opt)) = info else {
        return;
    };
    let code = code_opt
        .unwrap_or_else(|| get_or_create_code_obj(&file, &func, first_line, argcount, Vec::new()));
    dispatch_monitoring_event(MON_RAISE, code, lasti, &[exc_val]);

    if let Some(lt) = local_trace
        && let Some(frame) = materialize_top_frame_for_trace()
    {
        let exc_type = with_rt(|rt| rt.type_of(exc_val));
        let tb = get_or_materialize_exc_traceback(exc_val);
        let arg = alloc(PyObject::Tuple(vec![exc_type, exc_val, tb]));
        let ev = make_str("exception");
        if let Some(ret) = invoke_hook_safe(lt, &[frame, ev, arg]) {
            if !ret.is_none() {
                let old = with_thread_mut(|ts| {
                    ts.tb_stack
                        .last_mut()
                        .and_then(|top| top.local_trace.replace(ret))
                });
                if let Some(o) = old {
                    dec_ref(o);
                }
            } else {
                dec_ref(ret);
            }
        }
    }
}

/// Fires PEP 669 `CALL(code, offset, callable, arg0)` before invoking a callable.
#[inline]
pub fn on_call_event(callee: PyVal, args: &[PyVal]) {
    if !TRACE_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    on_call_event_slow(callee, args);
}

#[cold]
pub(super) fn on_call_event_slow(callee: PyVal, args: &[PyVal]) {
    let info = with_thread(|ts| {
        if ts.in_trace_hook {
            return None;
        }
        ts.tb_stack.last().map(|f| {
            (
                f.file.to_arc(),
                f.func.to_arc(),
                f.first_line,
                f.lasti,
                f.argcount,
                f.code_obj,
            )
        })
    });
    let Some((file, func, first_line, lasti, argcount, code_opt)) = info else {
        return;
    };
    let missing = get_or_create_missing_sentinel();
    let arg0 = args.first().copied().unwrap_or(missing);
    let code = code_opt
        .unwrap_or_else(|| get_or_create_code_obj(&file, &func, first_line, argcount, Vec::new()));
    dispatch_monitoring_event(MON_CALL, code, lasti, &[callee, arg0]);
}

/// Records or updates a named user local variable on the current shadow-stack frame
/// (emitted ONLY for functions with `FrameLayout` metadata!).
pub fn frame_set_local(name: Arc<str>, val: PyVal) {
    let old_opt = with_thread_mut(|ts| {
        let top = ts.tb_stack.last_mut()?;
        for (k, slot) in &mut top.locals {
            if k.as_ref() == name.as_ref() {
                let old = *slot;
                *slot = val;
                return Some((old, true));
            }
        }
        top.locals.push((name, val));
        Some((PyVal::NONE, false))
    });
    if let Some((old, existed)) = old_opt {
        if existed {
            store_local_rc(old, val);
        } else {
            inc_ref(val);
        }
    }
}
