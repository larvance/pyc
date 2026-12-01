//! Phase 25 Pure-Safe Frame Introspection, Lazy `Frame` & `Traceback` Objects,
//! Chained Exception Formatting, `sys.settrace`/`sys.setprofile`, and PEP 669 `sys.monitoring`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arena::{self, lock_mutex, read_rw, write_rw};
use crate::dict_storage::OrderedAttrMap;
use crate::fmt;
use crate::heap::{
    NativeFnWrapper, NativePayload, PyException, PyFrame, PyObject, PyTraceback, TB_NAME_MODULE,
    TbName, TracebackFrame, TracebackFrameSnapshot, alloc, dec_ref, dec_ref_many, frame_enter,
    frame_exit, inc_ref, make_dict_empty, make_int, make_str, raise_msg, store_local_rc, with_rt,
    with_thread, with_thread_mut,
};
use crate::ops;
use crate::val::{ObjId, PyVal};

// =========================================================================
// Fast-Path Global Gate (Zero Overhead When Inactive)
// =========================================================================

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
    name: Option<String>,
    global_events: u32,
    local_events: FxHashMap<ObjId, u32>,
    callbacks: FxHashMap<u32, PyVal>,
}

struct MonitoringState {
    tools: [ToolState; MAX_TOOLS],
    disabled_sites: FxHashSet<(usize, u32, ObjId, i32)>,
    missing_sentinel: Option<PyVal>,
    disable_sentinel: Option<PyVal>,
}

impl MonitoringState {
    fn new() -> Self {
        Self {
            tools: std::array::from_fn(|_| ToolState::default()),
            disabled_sites: FxHashSet::default(),
            missing_sentinel: None,
            disable_sentinel: None,
        }
    }

    fn any_events_enabled(&self) -> bool {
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

fn format_exception_chain_rec(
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

fn invoke_hook_safe(callee: PyVal, args: &[PyVal]) -> Option<PyVal> {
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

fn dispatch_monitoring_event(event_bit: u32, code: PyVal, offset: i32, extra_args: &[PyVal]) {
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
fn on_tb_push_slow() {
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
fn on_tb_set_line_slow(line: u32) {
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
fn cleanup_popped_frame(frame: TracebackFrame) {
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
fn on_tb_pop_slow(ret_val: PyVal) {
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
fn on_raise_event_slow(exc_val: PyVal) {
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
fn on_call_event_slow(callee: PyVal, args: &[PyVal]) {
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

fn make_native_fn<F>(name: &str, f: F) -> PyVal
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

fn get_or_create_missing_sentinel() -> PyVal {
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

fn get_or_create_disable_sentinel() -> PyVal {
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

fn parse_tool_id(v: PyVal) -> Result<usize, PyVal> {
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
