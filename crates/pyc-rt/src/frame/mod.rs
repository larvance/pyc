//! Phase 25 Pure-Safe Frame Introspection, Lazy `Frame` & `Traceback` Objects,
//! Chained Exception Formatting, `sys.settrace`/`sys.setprofile`, and PEP 669 `sys.monitoring`.

mod events;
mod monitoring;

#[allow(unused_imports)]
use crate::arena::{self, lock_mutex, read_rw, write_rw};
#[allow(unused_imports)]
use crate::dict_storage::OrderedAttrMap;
#[allow(unused_imports)]
use crate::fmt;
#[allow(unused_imports)]
use crate::heap::{
    NativeFnWrapper, NativePayload, PyException, PyFrame, PyObject, PyTraceback, TB_NAME_MODULE,
    TbName, TracebackFrame, TracebackFrameSnapshot, alloc, dec_ref, dec_ref_many, frame_enter,
    frame_exit, inc_ref, make_dict_empty, make_int, make_str, raise_msg, store_local_rc, with_rt,
    with_thread, with_thread_mut,
};
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::val::{ObjId, PyVal};
#[allow(unused_imports)]
use rustc_hash::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex, OnceLock, RwLock};

pub use self::events::{
    apply_tb_limit, format_exception_chain, format_exception_only_lines, frame_set_local,
    on_call_event, on_raise_event, on_tb_pop_ret, on_tb_push, on_tb_set_line,
};
#[allow(unused_imports)]
use self::events::{
    cleanup_popped_frame, dispatch_monitoring_event, format_exception_chain_rec, invoke_hook_safe,
    on_call_event_slow, on_raise_event_slow, on_tb_pop_slow, on_tb_push_slow, on_tb_set_line_slow,
};
pub use self::monitoring::{
    build_sys_exc_info_fn, build_sys_exception_fn, build_sys_getframe_fn, build_sys_getprofile_fn,
    build_sys_gettrace_fn, build_sys_monitoring_module, build_sys_setprofile_fn,
    build_sys_settrace_fn, sync_live_frame_trace,
};
#[allow(unused_imports)]
use self::monitoring::{
    get_or_create_disable_sentinel, get_or_create_missing_sentinel, make_native_fn, parse_tool_id,
};

/// Global fast-path gate: `false` whenever no thread has `sys.settrace` / `sys.setprofile`
/// installed and no PEP 669 `sys.monitoring` events are active.
pub static TRACE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Count of active thread-level `settrace` / `setprofile` registrations across all threads.
static ACTIVE_THREAD_HOOKS: AtomicUsize = AtomicUsize::new(0);

// =========================================================================
// PEP 669 Event Bitmasks (Exact CPython 3.14 Values)
// =========================================================================

pub const MON_NO_EVENTS: u32 = 0;
pub const MON_PY_START: u32 = 1;
pub const MON_PY_RESUME: u32 = 2;
pub const MON_PY_RETURN: u32 = 4;
pub const MON_PY_YIELD: u32 = 8;
pub const MON_CALL: u32 = 16;
pub const MON_LINE: u32 = 32;
pub const MON_INSTRUCTION: u32 = 64;
pub const MON_JUMP: u32 = 128;
pub const MON_BRANCH_LEFT: u32 = 256;
pub const MON_BRANCH_RIGHT: u32 = 512;
pub const MON_STOP_ITERATION: u32 = 1024;
pub const MON_RAISE: u32 = 2048;
pub const MON_EXCEPTION_HANDLED: u32 = 4096;
pub const MON_PY_UNWIND: u32 = 8192;
pub const MON_PY_THROW: u32 = 16384;
pub const MON_RERAISE: u32 = 32768;
pub const MON_C_RETURN: u32 = 65536;
pub const MON_C_RAISE: u32 = 131072;
pub const MON_BRANCH: u32 = 262144;

const MAX_TOOLS: usize = 6;

// =========================================================================
// PEP 669 Global Monitoring Registry & Canonical Code Object Cache
// =========================================================================

#[derive(Default)]
struct ToolState {
    pub(super) name: Option<String>,
    pub(super) global_events: u32,
    pub(super) local_events: FxHashMap<ObjId, u32>,
    pub(super) callbacks: FxHashMap<u32, PyVal>,
}

struct MonitoringState {
    pub(super) tools: [ToolState; MAX_TOOLS],
    pub(super) disabled_sites: FxHashSet<(usize, u32, ObjId, i32)>,
    pub(super) missing_sentinel: Option<PyVal>,
    pub(super) disable_sentinel: Option<PyVal>,
}

impl MonitoringState {
    pub(super) fn new() -> Self {
        Self {
            tools: std::array::from_fn(|_| ToolState::default()),
            disabled_sites: FxHashSet::default(),
            missing_sentinel: None,
            disable_sentinel: None,
        }
    }

    pub(super) fn any_events_enabled(&self) -> bool {
        self.tools
            .iter()
            .any(|t| t.global_events != 0 || t.local_events.values().any(|&e| e != 0))
    }
}

static MONITORING: OnceLock<Mutex<MonitoringState>> = OnceLock::new();

fn monitoring_state() -> &'static Mutex<MonitoringState> {
    MONITORING.get_or_init(|| Mutex::new(MonitoringState::new()))
}

type CodeCacheKey = (String, String, u32);
static CODE_CACHE: OnceLock<RwLock<FxHashMap<CodeCacheKey, PyVal>>> = OnceLock::new();

fn code_cache() -> &'static RwLock<FxHashMap<CodeCacheKey, PyVal>> {
    CODE_CACHE.get_or_init(|| RwLock::new(FxHashMap::default()))
}

/// Resets global monitoring and code-object cache state (used by `reset_runtime()` in unit tests).
pub fn reset_frame_state() {
    ACTIVE_THREAD_HOOKS.store(0, Ordering::Release);
    TRACE_ACTIVE.store(false, Ordering::Release);
    if let Some(m) = MONITORING.get() {
        let mut st = lock_mutex(m);
        *st = MonitoringState::new();
    }
    if let Some(c) = CODE_CACHE.get() {
        let mut guard = write_rw(c);
        guard.clear();
    }
}

fn refresh_trace_active() {
    let thread_active = ACTIVE_THREAD_HOOKS.load(Ordering::Acquire) > 0;
    let mon_active = MONITORING
        .get()
        .is_some_and(|m| lock_mutex(m).any_events_enabled());
    TRACE_ACTIVE.store(thread_active || mon_active, Ordering::Release);
}

/// Returns or creates the canonical immortal `PyObject::CodeObj` for `(file, func, first_line)`.
pub fn get_or_create_code_obj(
    file: &str,
    func: &str,
    first_line: u32,
    argcount: u32,
    varnames: Vec<String>,
) -> PyVal {
    let key = (file.to_owned(), func.to_owned(), first_line.max(1));
    {
        let cache = read_rw(code_cache());
        if let Some(&v) = cache.get(&key) {
            return v;
        }
    }
    let obj = alloc(PyObject::CodeObj {
        name: func.to_owned(),
        qualname: func.to_owned(),
        filename: file.to_owned(),
        firstlineno: i64::from(first_line.max(1)),
        argcount: i64::from(argcount),
        varnames,
    });
    if let Some(id) = obj.as_obj() {
        arena::mark_immortal(id);
    }
    let mut cache = write_rw(code_cache());
    *cache.entry(key).or_insert(obj)
}

// =========================================================================
// Helper: Globals / Builtins / Locals Dict Materialization
// =========================================================================

fn resolve_frame_globals(globals_opt: Option<PyVal>) -> PyVal {
    match globals_opt {
        Some(g) => {
            // If `g` is a Module, expose its `__dict__` (or module attrs dict); if already a Dict, return it.
            let is_dict = g
                .as_obj()
                .and_then(|id| arena::with_obj(id, |o| matches!(o, PyObject::Dict(_))))
                .unwrap_or(false);
            if is_dict {
                return g;
            }
            if let Some(id) = g.as_obj()
                && let Some(entries) = arena::with_obj(id, |o| match o {
                    PyObject::Module { attrs, .. } => Some(attrs.to_vec()),
                    _ => None,
                })
                .flatten()
            {
                return crate::heap::make_str_dict(&entries);
            }
            crate::hooks::current_globals_dict()
        }
        None => crate::hooks::current_globals_dict(),
    }
}

fn materialize_builtins_dict() -> PyVal {
    let entries: Vec<(String, PyVal)> =
        with_rt(|rt| rt.builtins.iter().map(|(k, &v)| (k.clone(), v)).collect());
    crate::heap::make_str_dict(&entries)
}

fn unwrap_cell(val: PyVal) -> PyVal {
    if let Some(id) = val.as_obj()
        && let Some(inner) = arena::with_obj(id, |o| match o {
            PyObject::Cell(inner) => Some(*inner),
            _ => None,
        })
        .flatten()
    {
        return inner;
    }
    val
}

fn materialize_locals_dict(
    is_module: bool,
    globals_dict: PyVal,
    locals: &[(Arc<str>, PyVal)],
) -> PyVal {
    if is_module {
        return globals_dict;
    }
    if locals.is_empty() {
        return make_dict_empty();
    }
    let pairs: Vec<(PyVal, PyVal)> = locals
        .iter()
        .map(|(k, v)| (make_str(k.as_ref()), unwrap_cell(*v)))
        .collect();
    crate::dict_storage::alloc_dict_from_pairs(pairs)
}

/// Materializes `locals()` for the calling Python frame:
/// - At module scope (`<module>` or empty shadow stack): returns the module's globals dict.
/// - Inside a function frame: returns a dict of the frame's live local variables.
pub fn materialize_current_locals() -> PyVal {
    let snap = with_thread(|ts| {
        ts.tb_stack
            .last()
            .map(|f| (f.is_module, f.globals, f.locals.clone()))
    });
    match snap {
        None => crate::hooks::current_globals_dict(),
        Some((true, globals_opt, _)) => resolve_frame_globals(globals_opt),
        Some((false, globals_opt, locals)) => {
            let g = resolve_frame_globals(globals_opt);
            materialize_locals_dict(false, g, &locals)
        }
    }
}

// =========================================================================
// Lazy PyFrame & PyTraceback Materialization
// =========================================================================

fn alloc_frame_from_snapshot(
    snap: &TracebackFrameSnapshot,
    back: Option<PyVal>,
    live_depth: Option<usize>,
    frame_id: u64,
    trace: Option<PyVal>,
) -> PyVal {
    let varnames: Vec<String> = snap.locals.iter().map(|(k, _)| k.to_string()).collect();
    let code = get_or_create_code_obj(
        &snap.file,
        &snap.func,
        snap.first_line,
        snap.argcount,
        varnames,
    );
    let globals = resolve_frame_globals(snap.globals);
    let locals = materialize_locals_dict(snap.is_module, globals, &snap.locals);
    let builtins = materialize_builtins_dict();
    alloc(PyObject::Frame(PyFrame {
        code,
        globals,
        locals,
        builtins,
        back,
        lineno: i64::from(snap.line.max(1)),
        lasti: i64::from(snap.lasti),
        trace,
        trace_lines: true,
        trace_opcodes: false,
        live_depth,
        frame_id,
    }))
}

/// Returns the live line number of a currently active shadow-stack frame by `frame_id`.
#[inline]
pub fn live_frame_lineno(frame_id: u64) -> Option<i64> {
    with_thread(|ts| {
        ts.tb_stack
            .iter()
            .rev()
            .find(|f| f.frame_id == frame_id)
            .map(|f| i64::from(f.line.max(1)))
    })
}

/// Returns the live bytecode offset of a currently active shadow-stack frame by `frame_id`.
#[inline]
pub fn live_frame_lasti(frame_id: u64) -> Option<i64> {
    with_thread(|ts| {
        ts.tb_stack
            .iter()
            .rev()
            .find(|f| f.frame_id == frame_id)
            .map(|f| i64::from(f.lasti))
    })
}

/// Returns the live `f_trace` of a currently active shadow-stack frame by `frame_id`.
#[inline]
pub fn live_frame_trace(frame_id: u64) -> Option<Option<PyVal>> {
    with_thread(|ts| {
        ts.tb_stack
            .iter()
            .rev()
            .find(|f| f.frame_id == frame_id)
            .map(|f| f.local_trace)
    })
}

/// Returns a fresh live `f_locals` dict for an active shadow-stack frame by `frame_id`.
pub fn live_frame_locals(frame_id: u64) -> Option<PyVal> {
    let info = with_thread(|ts| {
        ts.tb_stack
            .iter()
            .rev()
            .find(|f| f.frame_id == frame_id)
            .map(|f| (f.is_module, f.globals, f.locals.clone()))
    })?;
    let (is_module, globals_opt, locals) = info;
    let g = resolve_frame_globals(globals_opt);
    Some(materialize_locals_dict(is_module, g, &locals))
}

/// Materializes (or reuses cached) `PyObject::Frame` chain from the calling thread's live shadow
/// stack at `depth` frames above the top (`depth = 0` is the current Python frame).
/// Preserves CPython frame identity (`f1.f_back is f2`, `sys._getframe(0) is inspect.currentframe()`).
/// Returns `None` if `depth >= tb_stack.len()`.
pub fn materialize_frame_at(depth: usize) -> Option<PyVal> {
    let target_idx = with_thread(|ts| {
        let len = ts.tb_stack.len();
        if depth >= len {
            None
        } else {
            Some(len - 1 - depth)
        }
    })?;
    let mut back: Option<PyVal> = None;
    for idx in 0..=target_idx {
        let existing_or_snap = with_thread(|ts| {
            let f = ts.tb_stack.get(idx)?;
            if let Some(cached) = f.frame_obj {
                return Some((Some(cached), None));
            }
            let snap = TracebackFrameSnapshot {
                file: f.file.to_arc(),
                func: f.func.to_arc(),
                first_line: f.first_line,
                line: f.line,
                lasti: f.lasti,
                argcount: f.argcount,
                is_module: f.is_module,
                globals: f.globals,
                locals: f.locals.clone(),
            };
            Some((None, Some((snap, f.local_trace, f.frame_id))))
        });
        let Some((cached, snap_opt)) = existing_or_snap else {
            break;
        };
        if let Some(fr) = cached {
            back = Some(fr);
        } else if let Some((snap, local_trace, fid)) = snap_opt {
            let fr = alloc_frame_from_snapshot(&snap, back, Some(idx), fid, local_trace);
            inc_ref(fr);
            let stored = with_thread_mut(|ts| {
                if let Some(f) = ts.tb_stack.get_mut(idx)
                    && f.frame_id == fid
                    && f.frame_obj.is_none()
                {
                    f.frame_obj = Some(fr);
                    true
                } else {
                    false
                }
            });
            if !stored {
                dec_ref(fr);
            }
            back = Some(fr);
        }
    }
    back
}

/// Materializes a single lightweight `PyObject::Frame` for the current top of `tb_stack`
/// (reusing the cached live frame object so `f_back` and `f_lineno` stay live).
fn materialize_top_frame_for_trace() -> Option<PyVal> {
    materialize_frame_at(0)
}

/// Materializes a linked list of `PyObject::Traceback` objects (outermost -> innermost)
/// from captured `TracebackFrameSnapshot`s.
pub fn materialize_traceback_from_snapshots(frames: &[TracebackFrameSnapshot]) -> Option<PyVal> {
    if frames.is_empty() {
        return None;
    }
    // First construct the `f_back` chain of Frame objects (outermost -> innermost).
    let mut frame_vals = Vec::with_capacity(frames.len());
    let mut back: Option<PyVal> = None;
    for snap in frames {
        let fr = alloc_frame_from_snapshot(snap, back, None, 0, None);
        frame_vals.push(fr);
        back = Some(fr);
    }
    // Now construct the `tb_next` chain from innermost -> outermost so head is outermost!
    let mut next_tb: Option<PyVal> = None;
    for (snap, &fr) in frames.iter().zip(frame_vals.iter()).rev() {
        let tb = alloc(PyObject::Traceback(PyTraceback {
            frame: fr,
            lineno: i64::from(snap.line.max(1)),
            lasti: i64::from(snap.lasti),
            next: next_tb,
        }));
        next_tb = Some(tb);
    }
    next_tb
}

/// Returns `exc.__traceback__` (lazily materializing and caching it on `exc` if needed).
pub fn get_or_materialize_exc_traceback(exc_val: PyVal) -> PyVal {
    let Some(id) = exc_val.as_obj() else {
        return PyVal::NONE;
    };
    let existing = arena::with_obj(id, |o| match o {
        PyObject::Exception(e) => Some((e.traceback, e.tb_frames.clone())),
        _ => None,
    })
    .flatten();
    let Some((cached, snaps)) = existing else {
        return PyVal::NONE;
    };
    if let Some(tb) = cached {
        return tb;
    }
    if snaps.is_empty() {
        return PyVal::NONE;
    }
    let Some(tb) = materialize_traceback_from_snapshots(&snaps) else {
        return PyVal::NONE;
    };
    inc_ref(tb);
    arena::with_obj_mut(id, |o| {
        if let PyObject::Exception(e) = o
            && e.traceback.is_none()
        {
            e.traceback = Some(tb);
        }
    });
    tb
}

// =========================================================================
// Exception Metadata Population & Chained Exception Formatting
// =========================================================================

/// Returns `true` if `candidate` already appears in `start`'s `__context__` chain (cycle guard).
pub fn exc_in_context_chain(start: PyVal, candidate: PyVal) -> bool {
    let mut cur = Some(start);
    let mut seen: FxHashSet<ObjId> = FxHashSet::default();
    while let Some(v) = cur {
        if v == candidate {
            return true;
        }
        let Some(id) = v.as_obj() else {
            break;
        };
        if !seen.insert(id) {
            break;
        }
        cur = arena::with_obj(id, |o| match o {
            PyObject::Exception(e) => e.context,
            _ => None,
        })
        .flatten();
    }
    false
}

/// Populates a newly created `PyException` with the raising (topmost) shadow-stack frame
/// and implicit `__context__` (if raised inside an active `except` handler). Outer frames are
/// prepended as the exception unwinds (matching CPython's `PyTraceBack_Here` exact semantics).
pub fn populate_new_exception_meta(pe: &mut PyException) {
    let (top_snap, base_depth, active_ctx) = with_thread(|ts| {
        let len = ts.tb_stack.len();
        let (snap, depth) = match ts.tb_stack.last() {
            Some(top) => (Some(top.snapshot()), Some(len - 1)),
            None => (None, None),
        };
        let active_ctx = ts.handled_exc_stack.last().copied();
        (snap, depth, active_ctx)
    });
    if let Some(snap) = top_snap {
        pe.tb_frames = vec![snap];
        pe.tb_base_depth = base_depth;
    }
    if let Some(ctx) = active_ctx {
        inc_ref(ctx);
        pe.context = Some(ctx);
    }
}

/// Prepends the current shadow-stack frame onto `exc_val`'s traceback chain if this frame is
/// strictly shallower than the outermost frame already recorded on `exc_val` (CPython-exact
/// unwind-time traceback construction so caught exceptions only contain frames from the
/// catching frame down to the raise site).
pub fn attach_unwinding_frame(exc_val: PyVal) {
    let Some(id) = exc_val.as_obj() else {
        return;
    };
    let cur_depth = with_thread(|ts| ts.tb_stack.len().checked_sub(1));
    let Some(depth) = cur_depth else {
        return;
    };
    let state = arena::with_obj(id, |o| match o {
        PyObject::Exception(e) => {
            let should_prepend = match e.tb_base_depth {
                Some(base) => depth < base,
                None => e.tb_frames.is_empty() && e.traceback.is_none(),
            };
            Some((should_prepend, e.traceback))
        }
        _ => None,
    })
    .flatten();
    let Some((true, existing_tb)) = state else {
        return;
    };
    let Some(snap) = with_thread(|ts| ts.tb_stack.get(depth).map(TracebackFrame::snapshot)) else {
        return;
    };
    // If `__traceback__` was already materialized earlier (e.g. bare re-raise after inspection),
    // allocate the new outer `PyTraceback` node outside `exc`'s write lock!
    let new_tb = existing_tb.map(|old_tb| {
        let fr = alloc_frame_from_snapshot(&snap, None, None, 0, None);
        let tb = alloc(PyObject::Traceback(PyTraceback {
            frame: fr,
            lineno: i64::from(snap.line.max(1)),
            lasti: i64::from(snap.lasti),
            next: Some(old_tb),
        }));
        inc_ref(tb);
        tb
    });
    arena::with_obj_mut(id, |o| {
        if let PyObject::Exception(e) = o {
            let ok = match e.tb_base_depth {
                Some(base) => depth < base,
                None => e.tb_frames.is_empty(),
            };
            if ok {
                e.tb_frames.insert(0, snap);
                e.tb_base_depth = Some(depth);
                if let Some(ntb) = new_tb {
                    e.traceback = Some(ntb);
                }
            }
        }
    });
}

/// Attaches traceback frames and implicit `__context__` to an existing exception object
/// being raised via `raise exc` / `raise exc from cause`.
pub fn attach_exception_on_raise(
    exc_val: PyVal,
    explicit_cause: Option<Option<PyVal>>,
    is_reraise: bool,
) {
    let Some(id) = exc_val.as_obj() else {
        return;
    };
    let need_snaps = !is_reraise
        && arena::with_obj(id, |o| {
            matches!(o, PyObject::Exception(e) if e.traceback.is_none() && e.tb_frames.is_empty())
        })
        .unwrap_or(false);
    let (top_snap, base_depth, active_ctx) = with_thread(|ts| {
        let len = ts.tb_stack.len();
        let (snap, depth) = if need_snaps {
            match ts.tb_stack.last() {
                Some(top) => (Some(top.snapshot()), Some(len - 1)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let active_ctx = ts.handled_exc_stack.last().copied();
        (snap, depth, active_ctx)
    });

    // Check cycle outside per-object write lock!
    let valid_ctx = active_ctx.filter(|&ctx| ctx != exc_val && !exc_in_context_chain(ctx, exc_val));

    let mut old_refs: Vec<ObjId> = Vec::new();
    arena::with_obj_mut(id, |o| {
        if let PyObject::Exception(e) = o {
            if let Some(snap) = top_snap {
                if e.traceback.is_none() && e.tb_frames.is_empty() {
                    e.tb_frames.push(snap);
                    e.tb_base_depth = base_depth;
                } else {
                    if let Some(gid) = snap.globals.and_then(PyVal::as_obj) {
                        old_refs.push(gid);
                    }
                    for (_, lv) in snap.locals {
                        if let Some(lid) = lv.as_obj() {
                            old_refs.push(lid);
                        }
                    }
                }
            }
            if let Some(cause_opt) = explicit_cause {
                if let Some(prev) = e.cause.take().and_then(PyVal::as_obj) {
                    old_refs.push(prev);
                }
                if let Some(c) = cause_opt {
                    arena::inc_ref_val(c);
                }
                e.cause = cause_opt;
                e.suppress_context = true;
            }
            if !is_reraise
                && e.context.is_none()
                && let Some(ctx) = valid_ctx
            {
                arena::inc_ref_val(ctx);
                e.context = Some(ctx);
            }
        }
    });
    if !old_refs.is_empty() {
        dec_ref_many(old_refs);
    }
}

/// Reads a single 1-based source line from disk if available (matching CPython's `linecache`).
pub fn read_source_line(filename: &str, lineno: i64) -> Option<String> {
    if lineno <= 0 || filename.is_empty() || filename.starts_with('<') {
        return None;
    }
    let content = std::fs::read_to_string(filename).ok()?;
    let idx = usize::try_from(lineno - 1).ok()?;
    let line = content.lines().nth(idx)?;
    let trimmed = line.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Extracts `(filename, lineno, func_name)` entries from a `PyObject::Traceback` chain.
pub fn extract_tb_entries(tb_val: PyVal, limit: Option<isize>) -> Vec<(String, i64, String)> {
    let mut entries = Vec::new();
    let mut cur = if tb_val.is_none() { None } else { Some(tb_val) };
    let mut seen = FxHashSet::default();
    while let Some(tv) = cur {
        let Some(tid) = tv.as_obj() else {
            break;
        };
        if !seen.insert(tid) {
            break;
        }
        let info = arena::with_obj(tid, |o| match o {
            PyObject::Traceback(tb) => Some((tb.frame, tb.lineno, tb.next)),
            _ => None,
        })
        .flatten();
        let Some((frame_val, lineno, next_tb)) = info else {
            break;
        };
        let (file, func) = frame_val
            .as_obj()
            .and_then(|fid| {
                arena::with_obj(fid, |o| match o {
                    PyObject::Frame(fr) => Some(fr.code),
                    _ => None,
                })
                .flatten()
            })
            .and_then(|code_val| {
                code_val.as_obj().and_then(|cid| {
                    arena::with_obj(cid, |o| match o {
                        PyObject::CodeObj { name, filename, .. } => {
                            Some((filename.clone(), name.clone()))
                        }
                        _ => None,
                    })
                    .flatten()
                })
            })
            .unwrap_or_else(|| ("<unknown>".to_owned(), "<module>".to_owned()));
        entries.push((file, lineno.max(1), func));
        cur = next_tb;
    }
    apply_tb_limit(entries, limit)
}
