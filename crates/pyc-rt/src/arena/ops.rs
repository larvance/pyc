//! Sharded arena operations, lock-depth guards, blocking scopes, and STW coordination.

#[allow(unused_imports)]
use super::*;

/// RAII marker incremented while the calling thread holds any arena/runtime lock.
#[derive(Debug)]
pub struct LockDepthGuard;

impl LockDepthGuard {
    #[inline]
    pub fn enter() -> Self {
        LOCK_DEPTH.with(|c| c.set(c.get() + 1));
        Self
    }
}

impl Drop for LockDepthGuard {
    #[inline]
    fn drop(&mut self) {
        LOCK_DEPTH.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

#[inline]
pub fn lock_depth_zero() -> bool {
    LOCK_DEPTH.with(|c| c.get() == 0)
}
pub(super) static GLOBAL_ALLOCS_SINCE_GC: AtomicU64 = AtomicU64::new(0);
pub(super) static RUNTIME_INITIALIZED: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn set_runtime_initialized(val: bool) {
    RUNTIME_INITIALIZED.store(val, Ordering::Release);
}

#[inline]
pub fn is_runtime_initialized() -> bool {
    RUNTIME_INITIALIZED.load(Ordering::Acquire)
}

#[inline]
pub fn allocs_since_gc() -> u64 {
    GLOBAL_ALLOCS_SINCE_GC.load(Ordering::Relaxed)
}

#[inline]
pub fn reset_allocs_since_gc() {
    GLOBAL_ALLOCS_SINCE_GC.store(0, Ordering::Relaxed);
}

#[inline]
pub fn home_shard_for_tid(tid: u32) -> u8 {
    (tid as usize % MAX_SHARDS) as u8
}

#[inline]
pub fn get_shard(shard_idx: usize) -> Option<&'static SlabShard> {
    SHARD_DIR.get(shard_idx)?.get().map(Box::as_ref)
}

#[inline]
pub fn get_or_init_shard(shard_idx: u8) -> &'static SlabShard {
    SHARD_DIR[shard_idx as usize]
        .get_or_init(|| Box::new(SlabShard::new(shard_idx)))
        .as_ref()
}

// =========================================================================
// Core Sharded Arena Operations (Zero Global Lock, Lock-Free Slot Lookup!)
// =========================================================================

/// Allocates a [`PyObject`] into the calling thread's home [`SlabShard`], increments
/// child refcounts atomically, and registers temporary ownership in the active frame pool.
pub fn alloc(obj: PyObject) -> PyVal {
    safepoint_poll();
    let tid = current_tid();
    let in_frame = has_active_temp_frame();
    let immortal = !in_frame && !is_runtime_initialized();
    alloc_with_flags(obj, tid, in_frame, immortal)
}

/// Allocates a permanently immortal [`PyObject`] into Shard 0 (used for builtins,
/// built-in types, single-ASCII-char string cache, and `sys.intern`).
pub fn alloc_immortal(obj: PyObject) -> PyVal {
    let tid = current_tid();
    alloc_with_flags(obj, tid, false, true)
}

pub(super) fn alloc_with_flags(obj: PyObject, tid: u32, in_frame: bool, immortal: bool) -> PyVal {
    // Collect child ObjIds BEFORE moving `obj` into the shard so child inc_refs happen cleanly.
    let mut children = Vec::new();
    visit_object_children(&obj, |child| {
        if let Some(cid) = child.as_obj() {
            children.push(cid);
        }
    });
    for cid in children {
        inc_ref_id(cid, tid);
    }

    let shard_idx = if immortal { 0 } else { home_shard_for_tid(tid) };
    let shard = get_or_init_shard(shard_idx);
    let id = shard.alloc_entry(obj, tid, immortal);
    if in_frame && !immortal {
        record_temp_alloc(id);
    }
    PyVal::from_obj(id)
}

/// Looks up a live `&'static ArenaSlot` in O(1) lock-free array indexing (zero locks, zero `Arc`).
#[inline(always)]
pub fn get_slot(id: ObjId) -> Option<&'static ArenaSlot> {
    let shard = get_shard(id.shard())?;
    shard.get_slot(id.slot())
}

/// Lock-free pure-safe snapshot of a `PyObject::Instance`'s shape, class, and first 4 slots
/// (ZERO `RwLock`, ZERO `lock cmpxchg`, pure 1-cycle loads on x86_64!).
#[inline(always)]
pub fn read_fast_instance_snap(id: ObjId) -> Option<FastInstanceSnap> {
    get_slot(id)?.fast_inst.try_read_snap()
}

/// Zero-copy lock-free accessor to a live slot's [`FastInstanceView`] seqlock header and slots.
#[inline(always)]
pub fn get_fast_instance_view(id: ObjId) -> Option<&'static FastInstanceView> {
    Some(&get_slot(id)?.fast_inst)
}

/// Runs `f(&PyObject)` with lock-free slot lookup and uncontended `try_read_with`, falling back
/// cleanly to rank-ordered `slot.read_with` under contention.
#[inline]
pub fn with_obj_fast<R>(id: ObjId, f: impl FnOnce(&PyObject) -> R) -> Option<R> {
    let slot = get_slot(id)?;
    match slot.try_read_with(f) {
        Ok(r) => r,
        Err(f) => slot.read_with(f),
    }
}

/// Runs `f(&mut PyObject)` with lock-free slot lookup and uncontended `try_write_with`, falling
/// back cleanly to rank-ordered `slot.write_with` under contention.
#[inline]
pub fn with_obj_mut_fast<R>(id: ObjId, f: impl FnOnce(&mut PyObject) -> R) -> Option<R> {
    let slot = get_slot(id)?;
    match slot.try_write_with(f) {
        Ok(r) => r,
        Err(f) => slot.write_with(f),
    }
}

/// Runs `f(&PyObject)` under the object's per-object read lock (zero global/shard lock).
#[inline]
pub fn with_obj<R>(id: ObjId, f: impl FnOnce(&PyObject) -> R) -> Option<R> {
    let slot = get_slot(id)?;
    slot.read_with(f)
}

/// Runs `f(&mut PyObject)` under the object's per-object exclusive [`CriticalSection`].
#[inline]
pub fn with_obj_mut<R>(id: ObjId, f: impl FnOnce(&mut PyObject) -> R) -> Option<R> {
    let slot = get_slot(id)?;
    slot.write_with(f)
}

/// Reads two objects simultaneously with canonical ascending `ObjId` lock ordering (deadlock-free).
pub fn with_two_objs<R>(
    id_a: ObjId,
    id_b: ObjId,
    f: impl FnOnce(&PyObject, &PyObject) -> R,
) -> Option<R> {
    if id_a == id_b {
        return with_obj(id_a, |obj| f(obj, obj));
    }
    let sa = get_slot(id_a)?;
    let sb = get_slot(id_b)?;
    if id_a < id_b {
        sa.read_with(|a| sb.read_with(|b| f(a, b)))?
    } else {
        sb.read_with(|b| sa.read_with(|a| f(a, b)))?
    }
}

/// Mutates two distinct objects simultaneously with canonical ascending `ObjId` lock ordering
/// (PEP 703 deadlock-free 2-object critical section). Returns `None` if `id_a == id_b`.
pub fn with_two_objs_mut<R>(
    id_a: ObjId,
    id_b: ObjId,
    f: impl FnOnce(&mut PyObject, &mut PyObject) -> R,
) -> Option<R> {
    if id_a == id_b {
        return None;
    }
    let sa = get_slot(id_a)?;
    let sb = get_slot(id_b)?;
    if id_a < id_b {
        sa.write_with(|a| sb.write_with(|b| f(a, b)))?
    } else {
        sb.write_with(|b| sa.write_with(|a| f(a, b)))?
    }
}

/// Increments the biased/shared reference count of `id` (zero locks, zero `Arc`, single-writer
/// biased store on owner thread).
#[inline]
pub fn inc_ref_id(id: ObjId, tid: u32) {
    if let Some(slot) = get_slot(id) {
        slot.header.inc_ref(tid);
    }
}

/// Fast non-reclaiming `dec_ref`: decrements `id`'s RC with zero locks and zero heap allocations
/// when RC stays `> 0` (returns `true` if handled, `false` if reclamation is needed).
#[inline]
pub fn dec_ref_try_nonzero(id: ObjId, tid: u32) -> bool {
    let Some(slot) = get_slot(id) else {
        return true;
    };
    slot.header.dec_ref_if_above_one(tid)
}

/// Increments the reference count of `v` if it is a heap object.
#[inline]
pub fn inc_ref_val(v: PyVal) {
    if let Some(id) = v.as_obj() {
        inc_ref_id(id, current_tid());
    }
}

/// Marks `id` permanently immortal (used by `sys.intern`).
pub fn mark_immortal(id: ObjId) {
    if let Some(slot) = get_slot(id) {
        slot.header.immortal.store(true, Ordering::Release);
    }
}

/// Marks long-lived code objects (`def` functions and classes bound at module or class scope)
/// permanently immortal so concurrent threads never contend on their reference-count cache lines.
pub fn immortalize_if_code(v: PyVal) {
    let Some(id) = v.as_obj() else {
        return;
    };
    let is_code =
        with_obj(id, |o| matches!(o, PyObject::Func(_) | PyObject::Class(_))).unwrap_or(false);
    if is_code {
        mark_immortal(id);
    }
}

/// Registers weakref `wid` on target object `target_id`.
pub fn register_weakref(target_id: ObjId, wid: ObjId) -> bool {
    let Some(slot) = get_slot(target_id) else {
        return false;
    };
    lock_mutex(&slot.header.weakrefs).push(wid);
    true
}

/// Decrements `initial` object IDs iteratively, immediately reclaiming acyclic rc=0 slots
/// back into their owning shards (with delayed cross-thread free queues) and returning any
/// `(instance_val, __del__ method)` pairs requiring PEP 442 finalizer invocation outside locks.
pub fn dec_ref_ids_collect_finalizers(
    initial: impl IntoIterator<Item = ObjId>,
) -> Vec<(PyVal, PyVal)> {
    let tid = current_tid();
    let my_shard = home_shard_for_tid(tid) as usize;
    let mut worklist: Vec<ObjId> = initial.into_iter().collect();
    let mut finalizers: Vec<(PyVal, PyVal)> = Vec::new();

    while let Some(id) = worklist.pop() {
        let Some(slot) = get_slot(id) else {
            continue;
        };
        if !slot.header.dec_ref(tid) {
            continue;
        }

        // Check for user Instance with an unrun `__del__` finalizer.
        let maybe_class = if !slot.header.finalizing.load(Ordering::Acquire) {
            slot.read_with(|obj| match obj {
                PyObject::Instance(inst) => Some(inst.class),
                _ => None,
            })
            .flatten()
        } else {
            None
        };
        if let Some(cls) = maybe_class
            && let Some(del_fn) = crate::heap::class_lookup_arena(cls, "__del__")
            && !slot.header.finalizing.swap(true, Ordering::AcqRel)
        {
            // Temporarily resurrect with rc=1 while `__del__(self)` executes.
            slot.header.ref_local.store(1, Ordering::Release);
            slot.header.ref_shared.store(0, Ordering::Release);
            finalizers.push((PyVal::from_obj(id), del_fn));
            continue;
        }

        // Reclaim slot back to its owning shard.
        let Some(shard) = get_shard(id.shard()) else {
            continue;
        };
        let Some((reclaimed_obj, tracked, weakrefs)) =
            shard.take_slot_for_reclaim(id.slot(), id.shard() == my_shard)
        else {
            continue;
        };
        if tracked {
            note_tracked_dealloc();
        }

        // Clear all registered weakrefs pointing to this reclaimed object.
        for wid in weakrefs {
            let _ = with_obj_mut(wid, |wobj| {
                if let PyObject::WeakRef { target } = wobj {
                    *target = None;
                }
            });
        }

        // Enqueue child references for iterative cascade decref.
        visit_object_children(&reclaimed_obj, |child| {
            if let Some(cid) = child.as_obj() {
                worklist.push(cid);
            }
        });
    }

    finalizers
}

/// Reclaims a specific unreachable object slot during stop-the-world cyclic GC.
/// Returns the object's direct child `ObjId`s for external decref propagation.
pub fn reclaim_slot_during_gc(id: ObjId) -> Option<Vec<ObjId>> {
    let my_shard = home_shard_for_tid(current_tid()) as usize;
    let shard = get_shard(id.shard())?;
    let (reclaimed_obj, tracked, weakrefs) =
        shard.take_slot_for_reclaim(id.slot(), id.shard() == my_shard)?;
    if tracked {
        note_tracked_dealloc();
    }

    for wid in weakrefs {
        let _ = with_obj_mut(wid, |wobj| {
            if let PyObject::WeakRef { target } = wobj {
                *target = None;
            }
        });
    }

    let mut children = Vec::new();
    visit_object_children(&reclaimed_obj, |child| {
        if let Some(cid) = child.as_obj() {
            children.push(cid);
        }
    });
    Some(children)
}

/// Snapshots all live `&'static ArenaSlot`s across every initialized shard (used by STW GC).
pub fn snapshot_all_live_slots() -> Vec<&'static ArenaSlot> {
    let mut all = Vec::new();
    for cell in &SHARD_DIR {
        if let Some(shard) = cell.get() {
            all.extend(shard.as_ref().snapshot_live_slots());
        }
    }
    all
}

/// Returns aggregate `(total_allocs, total_freed, live_objects)` across all active shards.
pub fn aggregate_stats() -> (u64, u64, u64) {
    let mut allocs = 0u64;
    let mut freed = 0u64;
    let mut live = 0u64;
    for cell in &SHARD_DIR {
        if let Some(shard) = cell.get() {
            allocs = allocs.saturating_add(shard.total_allocs.load(Ordering::Relaxed));
            freed = freed.saturating_add(shard.total_freed.load(Ordering::Relaxed));
            live = live.saturating_add(shard.live_objects.load(Ordering::Relaxed));
        }
    }
    (allocs, freed, live)
}

/// Returns `true` if `id` refers to a currently live object slot in the arena.
#[inline]
pub fn is_alive(id: ObjId) -> bool {
    get_slot(id).is_some()
}

/// Returns the total allocated slot capacity across all initialized shards (for `gc.get_stats`).
pub fn total_slot_capacity() -> usize {
    let mut total = 0usize;
    for cell in &SHARD_DIR {
        if let Some(shard) = cell.get() {
            total += shard.allocated_slots.load(Ordering::Relaxed);
        }
    }
    total
}

/// Returns the number of initialized shards currently active in the directory.
pub fn active_shard_count() -> usize {
    SHARD_DIR.iter().filter(|c| c.get().is_some()).count()
}

/// Resets every initialized shard (used only by single-threaded `reset_runtime()` in tests).
pub fn reset_arena() {
    for cell in &SHARD_DIR {
        if let Some(shard) = cell.get() {
            shard.clear_all();
        }
    }
    GLOBAL_ALLOC_SEQ.store(1, Ordering::Relaxed);
    GLOBAL_ALLOCS_SINCE_GC.store(0, Ordering::Relaxed);
    RUNTIME_INITIALIZED.store(false, Ordering::Release);
    MULTI_THREADED.store(false, Ordering::Release);
    ACTIVE_PYTHON_THREADS.store(1, Ordering::Release);
    PAUSED_PYTHON_THREADS.store(0, Ordering::Release);
    SAFEPOINT_REQUESTED.store(false, Ordering::Release);
    GC_ACTIVE.store(false, Ordering::Release);
    lock_mutex(stw_roots()).clear();
    lock_mutex(blocked_roots()).clear();
}

// =========================================================================
// Stop-The-World Safepoint Coordinator for Free-Threaded Cyclic GC
// =========================================================================

pub(super) static SAFEPOINT_REQUESTED: AtomicBool = AtomicBool::new(false);
pub(super) static GC_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Number of currently executing (non-blocked) Python threads (main thread starts at 1).
pub(super) static ACTIVE_PYTHON_THREADS: AtomicUsize = AtomicUsize::new(1);
pub(super) static PAUSED_PYTHON_THREADS: AtomicUsize = AtomicUsize::new(0);

pub(super) static STW_STATE: OnceLock<(Mutex<bool>, Condvar)> = OnceLock::new();
pub(super) static STW_ROOTS: OnceLock<Mutex<Vec<Vec<ObjId>>>> = OnceLock::new();
pub(super) static BLOCKED_ROOTS: OnceLock<Mutex<rustc_hash::FxHashMap<u32, Vec<ObjId>>>> =
    OnceLock::new();

pub(super) fn stw_pair() -> &'static (Mutex<bool>, Condvar) {
    STW_STATE.get_or_init(|| (Mutex::new(false), Condvar::new()))
}

pub(super) fn stw_roots() -> &'static Mutex<Vec<Vec<ObjId>>> {
    STW_ROOTS.get_or_init(|| Mutex::new(Vec::new()))
}

pub(super) fn blocked_roots() -> &'static Mutex<rustc_hash::FxHashMap<u32, Vec<ObjId>>> {
    BLOCKED_ROOTS.get_or_init(|| Mutex::new(rustc_hash::FxHashMap::default()))
}

/// Registers a newly spawned Python worker thread with the safepoint coordinator.
pub fn register_python_thread() {
    MULTI_THREADED.store(true, Ordering::Release);
    ACTIVE_PYTHON_THREADS.fetch_add(1, Ordering::AcqRel);
}

/// Unregisters a finishing Python worker thread from the safepoint coordinator.
pub fn unregister_python_thread() {
    ACTIVE_PYTHON_THREADS.fetch_sub(1, Ordering::AcqRel);
    let (_, cv) = stw_pair();
    cv.notify_all();
}

/// RAII guard for Python worker thread registration (ensures unregistration even on panic).
#[derive(Debug)]
pub struct PythonThreadGuard;

impl PythonThreadGuard {
    pub fn enter() -> Self {
        register_python_thread();
        Self
    }
}

impl Drop for PythonThreadGuard {
    fn drop(&mut self) {
        unregister_python_thread();
    }
}

/// RAII guard for blocking operations (`Lock.acquire`, `Event.wait`, `Queue.get`, `Thread.join`,
/// `time.sleep`): detaches the thread from the safepoint barrier so `gc.collect()` never waits
/// on a sleeping thread, publishes its stack roots, and re-attaches + polls safepoint on resume.
#[derive(Debug)]
pub struct BlockingScope {
    pub(super) tid: u32,
    pub(super) active: bool,
}

impl BlockingScope {
    pub fn enter() -> Self {
        let tid = current_tid();
        let roots = snapshot_current_thread_roots();
        if !roots.is_empty() {
            lock_mutex(blocked_roots()).insert(tid, roots);
        }
        ACTIVE_PYTHON_THREADS.fetch_sub(1, Ordering::AcqRel);
        let (_, cv) = stw_pair();
        cv.notify_all();
        Self { tid, active: true }
    }
}

impl Drop for BlockingScope {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            ACTIVE_PYTHON_THREADS.fetch_add(1, Ordering::AcqRel);
            safepoint_poll();
            lock_mutex(blocked_roots()).remove(&self.tid);
        }
    }
}

/// Ultra-fast inline safepoint poll executed on allocations & frame exits.
/// When GC is not active (99.9999% of calls), this is a single relaxed atomic load (< 1ns).
#[inline]
pub fn safepoint_poll() {
    if SAFEPOINT_REQUESTED.load(Ordering::Relaxed) {
        safepoint_slow_pause();
    }
}

#[cold]
pub(super) fn safepoint_slow_pause() {
    // Never pause the GC coordinator thread itself!
    if IS_GC_COORDINATOR.with(|c| c.get()) || !lock_depth_zero() {
        return;
    }
    let roots = snapshot_current_thread_roots();
    if !roots.is_empty() {
        lock_mutex(stw_roots()).push(roots);
    }
    let (lock, cv) = stw_pair();
    let mut paused_flag = lock_mutex(lock);
    PAUSED_PYTHON_THREADS.fetch_add(1, Ordering::AcqRel);
    cv.notify_all();
    while *paused_flag {
        paused_flag = match cv.wait(paused_flag) {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
    }
    PAUSED_PYTHON_THREADS.fetch_sub(1, Ordering::AcqRel);
}

thread_local! {
    static IS_GC_COORDINATOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// RAII Stop-The-World guard held exclusively by `gc.collect()` while scanning all shards.
#[derive(Debug)]
pub struct StwGuard {
    pub extra_thread_roots: Vec<ObjId>,
}

/// Acquires the Stop-The-World safepoint barrier, pauses all other active Python threads,
/// and collects their stack root snapshots. Returns `None` if another GC pass is already active
/// or if a non-safepoint native loop did not park within the bounded grace window.
pub fn begin_stw_gc() -> Option<StwGuard> {
    if GC_ACTIVE.swap(true, Ordering::AcqRel) {
        return None;
    }
    IS_GC_COORDINATOR.with(|c| c.set(true));

    let (lock, cv) = stw_pair();
    let mut all_parked = false;
    {
        let mut paused = lock_mutex(lock);
        *paused = true;
        SAFEPOINT_REQUESTED.store(true, Ordering::SeqCst);

        // Wait for all other active Python threads to reach a safepoint.
        let deadline = Instant::now() + Duration::from_millis(200);
        loop {
            let active = ACTIVE_PYTHON_THREADS.load(Ordering::Acquire);
            let target = active.saturating_sub(1);
            let parked = PAUSED_PYTHON_THREADS.load(Ordering::Acquire);
            if parked >= target {
                all_parked = true;
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let rem = deadline.saturating_duration_since(now);
            let res = cv.wait_timeout(paused, rem);
            paused = match res {
                Ok((g, _)) => g,
                Err(p) => p.into_inner().0,
            };
        }
        if !all_parked {
            *paused = false;
            SAFEPOINT_REQUESTED.store(false, Ordering::SeqCst);
            cv.notify_all();
        }
    }

    if !all_parked {
        IS_GC_COORDINATOR.with(|c| c.set(false));
        GC_ACTIVE.store(false, Ordering::Release);
        return None;
    }

    let mut extra_roots = Vec::new();
    let drained = std::mem::take(&mut *lock_mutex(stw_roots()));
    for mut chunk in drained {
        extra_roots.append(&mut chunk);
    }
    for roots in lock_mutex(blocked_roots()).values() {
        extra_roots.extend_from_slice(roots);
    }

    Some(StwGuard {
        extra_thread_roots: extra_roots,
    })
}

impl Drop for StwGuard {
    fn drop(&mut self) {
        let (lock, cv) = stw_pair();
        {
            let mut paused = lock_mutex(lock);
            *paused = false;
            SAFEPOINT_REQUESTED.store(false, Ordering::SeqCst);
            cv.notify_all();
        }
        IS_GC_COORDINATOR.with(|c| c.set(false));
        GC_ACTIVE.store(false, Ordering::Release);
    }
}

/// Clones object `id` out of the arena (cold-path snapshot read; hot paths use [`with_obj`]).
#[inline]
pub fn snap(id: ObjId) -> Option<PyObject> {
    with_obj(id, PyObject::clone)
}

/// Cheap classification snapshot: payload-heavy container variants (`Str`, `Bytes`, `Tuple`,
/// `List`, `Dict`, `Set`) are replaced by empty stubs of the same variant so attribute/method
/// dispatch never pays an O(n) deep clone; every other variant is cloned as in [`snap`].
#[inline]
pub fn shallow_snap(id: ObjId) -> Option<PyObject> {
    with_obj(id, |o| match o {
        PyObject::Str(_) => PyObject::Str(crate::str_storage::PyStr::empty()),
        PyObject::Bytes(_) => PyObject::Bytes(Vec::new()),
        PyObject::Tuple(_) => PyObject::Tuple(Vec::new()),
        PyObject::List(_) => PyObject::List(crate::list_storage::PyList::new()),
        PyObject::Dict(_) => PyObject::Dict(crate::dict_storage::PyDict::new()),
        PyObject::Set(_) => PyObject::Set(crate::dict_storage::PySet::new()),
        other => other.clone(),
    })
}
