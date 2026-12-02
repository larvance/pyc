//! `ThreadLocalState`, exception/temp pools, and bundled native extension extraction.

#[allow(unused_imports)]
use super::*;

thread_local! {
    static THREAD_STATE: RefCell<ThreadLocalState> = RefCell::new(ThreadLocalState::new());
}

/// Returns the compact numeric ID of the calling OS thread (main thread = 0, workers = 1, 2, ...).
#[inline]
pub fn current_tid() -> u32 {
    THREAD_STATE.with(|ts| ts.borrow().tid)
}

#[inline]
pub fn with_thread<R>(f: impl FnOnce(&ThreadLocalState) -> R) -> R {
    THREAD_STATE.with(|ts| f(&ts.borrow()))
}

#[inline]
pub fn with_thread_mut<R>(f: impl FnOnce(&mut ThreadLocalState) -> R) -> R {
    THREAD_STATE.with(|ts| f(&mut ts.borrow_mut()))
}

/// Snapshots all live stack roots held by the calling thread (for stop-the-world safepoint GC).
pub fn snapshot_current_thread_roots() -> Vec<ObjId> {
    with_thread(|ts| {
        let mut roots = Vec::new();
        if let Some(exc) = ts.pending_exc
            && let Some(id) = exc.as_obj()
        {
            roots.push(id);
        }
        for &exc in &ts.handled_exc_stack {
            if let Some(id) = exc.as_obj() {
                roots.push(id);
            }
        }
        if let Some(tf) = ts.trace_fn
            && let Some(id) = tf.as_obj()
        {
            roots.push(id);
        }
        if let Some(pf) = ts.profile_fn
            && let Some(id) = pf.as_obj()
        {
            roots.push(id);
        }
        for tf in &ts.tb_stack {
            if let Some(g) = tf.globals.and_then(PyVal::as_obj) {
                roots.push(g);
            }
            if let Some(lt) = tf.local_trace.and_then(PyVal::as_obj) {
                roots.push(lt);
            }
            if let Some(co) = tf.code_obj.and_then(PyVal::as_obj) {
                roots.push(co);
            }
            if let Some(fo) = tf.frame_obj.and_then(PyVal::as_obj) {
                roots.push(fo);
            }
            for &(_, v) in &tf.locals {
                if let Some(id) = v.as_obj() {
                    roots.push(id);
                }
            }
        }
        for frame in &ts.env_stack {
            for &v in frame {
                if let Some(id) = v.as_obj() {
                    roots.push(id);
                }
            }
        }
        roots.extend_from_slice(&ts.temp_pool);
        for &(c, s) in &ts.call_stack {
            if let Some(id) = c.and_then(PyVal::as_obj) {
                roots.push(id);
            }
            if let Some(id) = s.and_then(PyVal::as_obj) {
                roots.push(id);
            }
        }
        for &(_, v) in &ts.context_vars {
            if let Some(id) = v.as_obj() {
                roots.push(id);
            }
        }
        roots.extend_from_slice(&ts.event_loop_tasks);
        roots
    })
}

#[inline]
pub fn set_thread_exc(exc: Option<PyVal>) {
    let old = with_thread_mut(|ts| {
        if exc.is_some() {
            if ts.captured_tb.is_empty() && !ts.tb_stack.is_empty() {
                ts.captured_tb = ts.tb_stack.clone();
            }
        } else {
            ts.captured_tb.clear();
        }
        std::mem::replace(&mut ts.pending_exc, exc)
    });
    let _ = old;
}

#[inline]
pub fn has_active_temp_frame() -> bool {
    with_thread(|ts| !ts.temp_marks.is_empty())
}

#[inline]
pub fn record_temp_alloc(id: ObjId) {
    push_temp_root(id);
}

#[inline]
pub fn push_temp_root(id: ObjId) {
    with_thread_mut(|ts| {
        if !ts.temp_marks.is_empty() {
            ts.temp_pool.push(id);
        }
    });
}

/// Runs `f` with concurrent shared read access (`RwLock::read`) to global [`RuntimeState`].
#[inline]
pub fn with_rt<R>(f: impl FnOnce(&RuntimeState) -> R) -> R {
    let _depth = crate::arena::LockDepthGuard::enter();
    let guard = crate::arena::read_rw(shared_rt());
    f(&guard)
}

/// Runs `f` with exclusive write access (`RwLock::write`) to global [`RuntimeState`].
#[inline]
pub fn with_rt_mut<R>(f: impl FnOnce(&mut RuntimeState) -> R) -> R {
    let _depth = crate::arena::LockDepthGuard::enter();
    let mut guard = crate::arena::write_rw(shared_rt());
    f(&mut guard)
}

/// Increments the atomic/biased reference count of `val` (zero global lock!).
#[inline]
pub fn inc_ref(val: PyVal) {
    crate::arena::inc_ref_val(val);
}

/// Decrements the reference count of `val`, invoking any `__del__` finalizers safely outside
/// locks and recycling freed slots into their home shard's `free_list` / `delayed_free`.
#[inline]
pub fn dec_ref(val: PyVal) {
    let Some(id) = val.as_obj() else {
        return;
    };
    if crate::arena::dec_ref_try_nonzero(id, current_tid()) {
        return;
    }
    dec_ref_many([id]);
}

/// Batch-decrements `ids` directly in [`crate::arena`] (zero global lock!) and runs any `__del__` finalizers.
pub fn dec_ref_many(ids: impl IntoIterator<Item = ObjId>) {
    let finalizers = crate::arena::dec_ref_ids_collect_finalizers(ids);
    run_finalizers(finalizers);
}

/// Executes pending `__del__` finalizers outside locks, then drops the temporary resurrection ref.
pub fn run_finalizers(finalizers: Vec<(PyVal, PyVal)>) {
    if finalizers.is_empty() {
        return;
    }
    let saved_exc = with_thread_mut(|ts| ts.pending_exc.take());
    for (inst, del_fn) in finalizers {
        let _ = crate::ops::call_value(del_fn, &[inst], &[]);
        with_thread_mut(|ts| {
            ts.pending_exc = None;
        });
        if let Some(id) = inst.as_obj() {
            let more = crate::arena::dec_ref_ids_collect_finalizers([id]);
            if !more.is_empty() {
                run_finalizers(more);
            }
        }
    }
    with_thread_mut(|ts| {
        ts.pending_exc = saved_exc;
    });
}

/// Enters a new frame-scoped temporary root pool (flat mark push: zero heap allocation!).
#[inline]
pub fn frame_enter() {
    with_thread_mut(|ts| {
        let mark = ts.temp_pool.len();
        ts.temp_marks.push(mark);
    });
}

/// Exits the active frame-scoped temp pool, transferring the caller's already-pinned
/// `ret_val` (+1 ref) into the parent frame's pool and releasing all temporaries allocated
/// during the exiting frame.
#[inline]
pub fn frame_exit(ret_val: PyVal) {
    let popped = with_thread_mut(|ts| {
        let mark = ts.temp_marks.pop().unwrap_or(0);
        let drained = if ts.temp_pool.len() > mark {
            ts.temp_pool.split_off(mark)
        } else {
            Vec::new()
        };
        if let Some(ret_id) = ret_val.as_obj()
            && !ts.temp_marks.is_empty()
        {
            ts.temp_pool.push(ret_id);
        }
        drained
    });
    if !popped.is_empty() {
        dec_ref_many(popped);
    }
    crate::arena::safepoint_poll();
}

/// Drains temporary roots accumulated in the current frame (safe at statement boundaries
/// and loop back-edges where zero `Dyn` SSA register values are live).
#[inline]
pub fn drain_current_temp_frame() {
    crate::arena::safepoint_poll();
    let drained = with_thread_mut(|ts| {
        if let Some(&mark) = ts.temp_marks.last()
            && ts.temp_pool.len() > mark
        {
            ts.temp_pool.split_off(mark)
        } else {
            Vec::new()
        }
    });
    if !drained.is_empty() {
        dec_ref_many(drained);
        if gc_is_enabled() && crate::arena::allocs_since_gc() >= 8_192 {
            let _ = crate::gc::gc_collect();
        }
    }
}

/// Updates a local variable slot (`old_val -> new_val`) with balanced RC (`inc_ref` first!).
#[inline]
pub fn store_local_rc(old_val: PyVal, new_val: PyVal) {
    if old_val == new_val {
        return;
    }
    if new_val.as_obj().is_some() {
        inc_ref(new_val);
    }
    if old_val.as_obj().is_some() {
        dec_ref(old_val);
    }
}

/// Initializes builtins, type objects, and standard exception classes (idempotent).
pub fn init_runtime() {
    crate::builtins::init_builtins();
}

/// Resets runtime state cleanly (used in single-threaded unit tests).
pub fn reset_runtime() {
    crate::arena::reset_arena();
    with_shapes_mut(|s| *s = crate::shape::ShapeTable::new());
    GC_ENABLED.store(true, Ordering::Release);
    GC_COLLECTIONS.store(0, Ordering::Release);
    GC_COLLECTED.store(0, Ordering::Release);
    NOT_IMPLEMENTED_BITS.store(0, Ordering::Release);
    with_rt_mut(|rt| {
        *rt = RuntimeState::new();
    });
    with_thread_mut(|ts| {
        ts.pending_exc = None;
        ts.handled_exc_stack.clear();
        ts.env_stack.clear();
        ts.temp_pool.clear();
        ts.temp_marks.clear();
        ts.call_stack.clear();
        ts.in_attr_hook.clear();
        ts.last_stop_value = PyVal::NONE;
        ts.context_vars.clear();
        ts.event_loop_tasks.clear();
        ts.globals_stack.clear();
        ts.tb_stack.clear();
        ts.captured_tb.clear();
        ts.trace_fn = None;
        ts.profile_fn = None;
        ts.in_trace_hook = false;
    });
    crate::frame::reset_frame_state();
    init_runtime();
}

/// Registers a compiled function thunk by its `FuncId`.
pub fn register_thunk(func_id: u32, thunk: CompiledThunk) {
    with_rt_mut(|rt| {
        rt.thunks.insert(func_id, thunk);
    });
}

/// Extracts any bundled native C/abi3 extension assets (`__pyc_ext__/<rel>`) embedded by
/// `pyc bundle --venv` into a per-process temporary directory once and returns that directory
/// so both `pyc-capi` and `pyc-capi-bridge` can `dlopen` them in standalone bundled binaries.
pub fn materialize_bundled_ext_dir() -> Option<std::path::PathBuf> {
    static EXT_DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    EXT_DIR
        .get_or_init(|| {
            let exts: Vec<(String, Vec<u8>)> = with_rt(|rt| {
                rt.bundled_assets
                    .iter()
                    .filter_map(|(k, v)| {
                        k.strip_prefix("__pyc_ext__/")
                            .map(|rel| (rel.to_owned(), v.clone()))
                    })
                    .collect()
            });
            if exts.is_empty() {
                return None;
            }
            let dir = std::env::temp_dir().join(format!("pyc_bundle_ext_{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            for (rel, bytes) in exts {
                let target = dir.join(&rel);
                if let Some(parent) = target.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&target, &bytes);
            }
            Some(dir)
        })
        .clone()
}
