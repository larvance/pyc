//! Phase 24 Pure-Safe Sharded Slab Arena (`#![deny(unsafe_code)]`), Per-Object Critical Sections,
//! Biased/Atomic Reference Counting, Delayed Cross-Thread Free Queues, and Stop-The-World
//! Safepoint Coordination for True Free-Threaded Parallel Scaling.
//!
//! Strict Lock Hierarchy (Deadlock-Free by Construction):
//! - Rank 1: `SafepointCoordinator` STW lock (only during `gc.collect()`)
//! - Rank 2: `SHARED_RUNTIME: RwLock<RuntimeState>` (global metadata: globals/modules/builtins)
//! - Rank 2.5: `SHAPES: RwLock<ShapeTable>` (hidden-class shape transitions)
//! - Rank 3: Per-object `ArenaData::Mutable(RwLock<PyObject>)` (ordered by ascending `ObjId` for 2-obj ops)
//! - Rank 4 (Leaf): `SlabShard::{slots, alloc_state}` (released immediately after `Arc<ArenaSlot>` lookup)

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard,
};
use std::time::{Duration, Instant};

use crate::heap::{
    PyObject, current_tid, has_active_temp_frame, is_gc_tracked, record_temp_alloc,
    snapshot_current_thread_roots, visit_object_children,
};
use crate::val::{MAX_SHARDS, ObjId, PyVal, SLOT_MASK};

// =========================================================================
// Poison-Recovering Lock Helpers (Zero `.unwrap()` / `.expect()`)
// =========================================================================

#[inline]
pub fn lock_mutex<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[inline]
pub fn read_rw<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    match rw.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[inline]
pub fn write_rw<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    match rw.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Per-object PEP 703-style critical section wrapper (`RwLock<T>` with poison recovery).
#[derive(Debug)]
pub struct CriticalSection<T> {
    inner: RwLock<T>,
}

impl<T> CriticalSection<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self {
            inner: RwLock::new(val),
        }
    }

    #[inline]
    pub fn read(&self) -> RwLockReadGuard<'_, T> {
        read_rw(&self.inner)
    }

    #[inline]
    pub fn write(&self) -> RwLockWriteGuard<'_, T> {
        write_rw(&self.inner)
    }
}

// =========================================================================
// Atomic Biased Object Header & Immutable/Mutable Payload Split
// =========================================================================

/// Lock-free biased/atomic reference-counting header embedded in every [`ArenaSlot`].
#[derive(Debug)]
pub struct AtomicObjHeader {
    pub owner_tid: u32,
    pub ref_local: AtomicI32,
    pub ref_shared: AtomicI32,
    pub immortal: AtomicBool,
    pub gc_tracked: bool,
    pub finalizing: AtomicBool,
    pub alloc_seq: u64,
    pub gc_refs: AtomicI32,
    pub weakrefs: Mutex<Vec<ObjId>>,
}

impl AtomicObjHeader {
    #[inline]
    fn new(owner_tid: u32, gc_tracked: bool, alloc_seq: u64, immortal: bool) -> Self {
        Self {
            owner_tid,
            ref_local: AtomicI32::new(1),
            ref_shared: AtomicI32::new(0),
            immortal: AtomicBool::new(immortal),
            gc_tracked,
            finalizing: AtomicBool::new(false),
            alloc_seq,
            gc_refs: AtomicI32::new(0),
            weakrefs: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    pub fn total_rc(&self) -> i32 {
        self.ref_local
            .load(Ordering::Acquire)
            .saturating_add(self.ref_shared.load(Ordering::Acquire))
    }

    #[inline]
    pub fn is_immortal(&self) -> bool {
        self.immortal.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn inc_ref(&self, tid: u32) {
        if self.is_immortal() {
            return;
        }
        if self.owner_tid == tid {
            self.ref_local.fetch_add(1, Ordering::Relaxed);
        } else {
            self.ref_shared.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Decrements the biased/atomic refcount and returns `true` iff total RC dropped to `<= 0`.
    #[inline]
    pub fn dec_ref(&self, tid: u32) -> bool {
        if self.is_immortal() {
            return false;
        }
        if self.owner_tid == tid {
            let prev = self.ref_local.load(Ordering::Relaxed);
            if prev > 0 {
                let old_local = self.ref_local.fetch_sub(1, Ordering::AcqRel);
                let new_local = old_local - 1;
                if new_local > 0 {
                    return false;
                }
                return new_local + self.ref_shared.load(Ordering::Acquire) <= 0;
            }
        }
        let old_shared = self.ref_shared.fetch_sub(1, Ordering::AcqRel);
        let new_shared = old_shared - 1;
        self.ref_local.load(Ordering::Acquire) + new_shared <= 0
    }
}

/// Returns `true` for strictly immutable Python objects whose payload never mutates after
/// allocation — enabling **zero-lock concurrent reads** across all CPU cores!
#[inline]
pub fn is_immutable_object(obj: &PyObject) -> bool {
    matches!(
        obj,
        PyObject::BigInt(_)
            | PyObject::Complex(_, _)
            | PyObject::Str(_)
            | PyObject::Bytes(_)
            | PyObject::Tuple(_)
            | PyObject::DictView { .. }
            | PyObject::Range { .. }
            | PyObject::Slice { .. }
            | PyObject::BuiltinFn(_)
            | PyObject::BuiltinMethod { .. }
            | PyObject::BoundMethod { .. }
            | PyObject::NativeFn { .. }
            | PyObject::Property { .. }
            | PyObject::ClassMethod(_)
            | PyObject::StaticMethod(_)
            | PyObject::Super { .. }
            | PyObject::NotImplemented
            | PyObject::CodeObj { .. }
            | PyObject::CompiledCode { .. }
            | PyObject::Thread(_)
            | PyObject::Lock(_)
            | PyObject::Event(_)
            | PyObject::Queue(_)
    )
}

/// Object payload inside an [`ArenaSlot`]: lock-free for immutable objects, per-object
/// [`CriticalSection`] for mutable containers and instances.
#[derive(Debug)]
pub enum ArenaData {
    Immutable(PyObject),
    Mutable(CriticalSection<PyObject>),
}

/// A single pinned heap object entry stored inside a [`SlabShard`].
#[derive(Debug)]
pub struct ArenaSlot {
    pub id: ObjId,
    pub alive: AtomicBool,
    pub header: AtomicObjHeader,
    pub data: ArenaData,
}

impl ArenaSlot {
    #[inline]
    pub fn read_with<R>(&self, f: impl FnOnce(&PyObject) -> R) -> R {
        match &self.data {
            ArenaData::Immutable(obj) => f(obj),
            ArenaData::Mutable(cs) => {
                let _depth = LockDepthGuard::enter();
                let guard = cs.read();
                f(&guard)
            }
        }
    }

    #[inline]
    pub fn write_with<R>(&self, f: impl FnOnce(&mut PyObject) -> R) -> Option<R> {
        match &self.data {
            ArenaData::Immutable(_) => None,
            ArenaData::Mutable(cs) => {
                let _depth = LockDepthGuard::enter();
                let mut guard = cs.write();
                Some(f(&mut guard))
            }
        }
    }
}

// =========================================================================
// Per-Thread Slab Shards & Lock-Free 256-Shard Directory
// =========================================================================

#[derive(Default, Debug)]
struct ShardAllocState {
    free_list: Vec<u32>,
    delayed_free: Vec<u32>,
}

/// Thread-local home shard in the 256-shard pure-safe slab directory.
#[derive(Debug)]
pub struct SlabShard {
    pub shard_idx: u8,
    slots: RwLock<Vec<Option<Arc<ArenaSlot>>>>,
    alloc_state: Mutex<ShardAllocState>,
    pub live_objects: AtomicU64,
    pub total_allocs: AtomicU64,
    pub total_freed: AtomicU64,
}

impl SlabShard {
    fn new(shard_idx: u8) -> Self {
        Self {
            shard_idx,
            slots: RwLock::new(Vec::with_capacity(256)),
            alloc_state: Mutex::new(ShardAllocState::default()),
            live_objects: AtomicU64::new(0),
            total_allocs: AtomicU64::new(0),
            total_freed: AtomicU64::new(0),
        }
    }

    #[inline]
    fn get_slot(&self, slot_idx: usize) -> Option<Arc<ArenaSlot>> {
        let guard = read_rw(&self.slots);
        let slot = guard.get(slot_idx)?.as_ref()?;
        if slot.alive.load(Ordering::Acquire) {
            Some(Arc::clone(slot))
        } else {
            None
        }
    }

    fn alloc_entry(&self, obj: PyObject, tid: u32, immortal: bool) -> ObjId {
        let tracked = is_gc_tracked(&obj);
        let seq = next_alloc_seq();
        let data = if is_immutable_object(&obj) {
            ArenaData::Immutable(obj)
        } else {
            ArenaData::Mutable(CriticalSection::new(obj))
        };

        // Drain any delayed cross-thread frees and pop a recycled slot under shard-local mutex.
        let recycled = {
            let mut st = lock_mutex(&self.alloc_state);
            if !st.delayed_free.is_empty() {
                let mut delayed = std::mem::take(&mut st.delayed_free);
                st.free_list.append(&mut delayed);
            }
            st.free_list.pop()
        };

        let id = if let Some(slot_u32) = recycled {
            let id = ObjId::from_parts(self.shard_idx, slot_u32);
            let entry = Arc::new(ArenaSlot {
                id,
                alive: AtomicBool::new(true),
                header: AtomicObjHeader::new(tid, tracked, seq, immortal),
                data,
            });
            let mut guard = write_rw(&self.slots);
            let idx = slot_u32 as usize;
            if idx < guard.len() {
                guard[idx] = Some(entry);
            } else {
                guard.push(Some(entry));
            }
            id
        } else {
            let mut guard = write_rw(&self.slots);
            let slot_u32 = (guard.len() as u32) & SLOT_MASK;
            let id = ObjId::from_parts(self.shard_idx, slot_u32);
            let entry = Arc::new(ArenaSlot {
                id,
                alive: AtomicBool::new(true),
                header: AtomicObjHeader::new(tid, tracked, seq, immortal),
                data,
            });
            guard.push(Some(entry));
            id
        };

        self.live_objects.fetch_add(1, Ordering::Relaxed);
        self.total_allocs.fetch_add(1, Ordering::Relaxed);
        if tracked {
            note_tracked_alloc();
        }
        id
    }

    fn take_slot_for_reclaim(&self, slot_idx: usize, same_shard: bool) -> Option<Arc<ArenaSlot>> {
        let taken = {
            let mut guard = write_rw(&self.slots);
            let slot_opt = guard.get_mut(slot_idx)?;
            if let Some(ref entry) = *slot_opt
                && !entry.alive.swap(false, Ordering::AcqRel)
            {
                return None;
            }
            slot_opt.take()
        };
        if taken.is_some() {
            let mut st = lock_mutex(&self.alloc_state);
            if same_shard {
                st.free_list.push(slot_idx as u32);
            } else {
                st.delayed_free.push(slot_idx as u32);
            }
            self.live_objects.fetch_sub(1, Ordering::Relaxed);
            self.total_freed.fetch_add(1, Ordering::Relaxed);
        }
        taken
    }

    fn clear_all(&self) {
        {
            let mut guard = write_rw(&self.slots);
            guard.clear();
        }
        {
            let mut st = lock_mutex(&self.alloc_state);
            st.free_list.clear();
            st.delayed_free.clear();
        }
        self.live_objects.store(0, Ordering::Relaxed);
        self.total_allocs.store(0, Ordering::Relaxed);
        self.total_freed.store(0, Ordering::Relaxed);
    }

    fn snapshot_live_slots(&self) -> Vec<Arc<ArenaSlot>> {
        let guard = read_rw(&self.slots);
        let mut out = Vec::new();
        for s in guard.iter().flatten() {
            if s.alive.load(Ordering::Acquire) {
                out.push(Arc::clone(s));
            }
        }
        out
    }
}

/// Lock-free 256-shard global directory (`[OnceLock<Arc<SlabShard>>; 256]`).
static SHARD_DIR: [OnceLock<Arc<SlabShard>>; MAX_SHARDS] = [const { OnceLock::new() }; MAX_SHARDS];
static GLOBAL_ALLOC_SEQ: AtomicU64 = AtomicU64::new(1);

const SEQ_BLOCK: u64 = 1024;
const ALLOC_BATCH: i32 = 64;

thread_local! {
    static SEQ_NEXT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SEQ_END: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static LOCAL_TRACKED_NET: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    /// Number of per-object / runtime locks currently held by this thread (safepoint parking is
    /// only legal at depth zero so a parked thread never blocks the stop-the-world collector).
    static LOCK_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Hands out monotonically increasing per-thread allocation sequence numbers in blocks of
/// [`SEQ_BLOCK`], keeping the shared counter off the per-allocation hot path.
#[inline]
fn next_alloc_seq() -> u64 {
    let cur = SEQ_NEXT.with(std::cell::Cell::get);
    if cur < SEQ_END.with(std::cell::Cell::get) {
        SEQ_NEXT.with(|c| c.set(cur + 1));
        return cur;
    }
    let base = GLOBAL_ALLOC_SEQ.fetch_add(SEQ_BLOCK, Ordering::Relaxed);
    SEQ_NEXT.with(|c| c.set(base + 1));
    SEQ_END.with(|c| c.set(base + SEQ_BLOCK));
    base
}

/// Counts one GC-tracked allocation, flushing net surviving count in batches (CPython semantics).
#[inline]
fn note_tracked_alloc() {
    let n = LOCAL_TRACKED_NET.with(|c| {
        let v = c.get() + 1;
        c.set(v);
        v
    });
    if n >= ALLOC_BATCH {
        LOCAL_TRACKED_NET.with(|c| c.set(0));
        GLOBAL_ALLOCS_SINCE_GC.fetch_add(ALLOC_BATCH as u64, Ordering::Relaxed);
    }
}

/// Accounts for one GC-tracked container freed deterministically by reference counting.
#[inline]
fn note_tracked_dealloc() {
    let n = LOCAL_TRACKED_NET.with(|c| {
        let v = c.get() - 1;
        c.set(v);
        v
    });
    if n <= -ALLOC_BATCH {
        LOCAL_TRACKED_NET.with(|c| c.set(0));
        let _ = GLOBAL_ALLOCS_SINCE_GC.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            Some(cur.saturating_sub(ALLOC_BATCH as u64))
        });
    }
}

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
static GLOBAL_ALLOCS_SINCE_GC: AtomicU64 = AtomicU64::new(0);
static RUNTIME_INITIALIZED: AtomicBool = AtomicBool::new(false);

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
pub fn get_shard(shard_idx: usize) -> Option<&'static Arc<SlabShard>> {
    SHARD_DIR.get(shard_idx)?.get()
}

#[inline]
pub fn get_or_init_shard(shard_idx: u8) -> &'static Arc<SlabShard> {
    SHARD_DIR[shard_idx as usize].get_or_init(|| Arc::new(SlabShard::new(shard_idx)))
}

// =========================================================================
// Core Sharded Arena Operations (Zero Global Lock!)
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

fn alloc_with_flags(obj: PyObject, tid: u32, in_frame: bool, immortal: bool) -> PyVal {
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

/// Looks up an [`Arc<ArenaSlot>`] in O(1) lock-free shard directory + leaf shard read.
#[inline]
pub fn get_slot(id: ObjId) -> Option<Arc<ArenaSlot>> {
    let shard = get_shard(id.shard())?;
    shard.get_slot(id.slot())
}

/// Runs `f(&PyObject)` with ZERO lock for immutable objects and a per-object read lock for mutable objects.
#[inline]
pub fn with_obj<R>(id: ObjId, f: impl FnOnce(&PyObject) -> R) -> Option<R> {
    let slot = get_slot(id)?;
    Some(slot.read_with(f))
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
        Some(sa.read_with(|a| sb.read_with(|b| f(a, b))))
    } else {
        Some(sb.read_with(|b| sa.read_with(|a| f(a, b))))
    }
}

/// Mutates two distinct objects simultaneously with canonical ascending `ObjId` lock ordering
/// (PEP 703 deadlock-free 2-object critical section). Returns `None` if `id_a == id_b` or immutable.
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

/// Atomically increments the biased/shared reference count of `id` (zero global lock).
#[inline]
pub fn inc_ref_id(id: ObjId, tid: u32) {
    if let Some(slot) = get_slot(id) {
        slot.header.inc_ref(tid);
    }
}

/// Atomically increments the reference count of `v` if it is a heap object.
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

/// Registers weakref `wid` on target object `tid_obj`.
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
        let Some(reclaimed) = shard.take_slot_for_reclaim(id.slot(), id.shard() == my_shard) else {
            continue;
        };
        if reclaimed.header.gc_tracked {
            note_tracked_dealloc();
        }

        // Clear all registered weakrefs pointing to this reclaimed object.
        let weakrefs = std::mem::take(&mut *lock_mutex(&reclaimed.header.weakrefs));
        for wid in weakrefs {
            let _ = with_obj_mut(wid, |wobj| {
                if let PyObject::WeakRef { target } = wobj {
                    *target = None;
                }
            });
        }

        // Enqueue child references for iterative cascade decref.
        reclaimed.read_with(|obj| {
            visit_object_children(obj, |child| {
                if let Some(cid) = child.as_obj() {
                    worklist.push(cid);
                }
            });
        });
    }

    finalizers
}

/// Reclaims a specific unreachable object slot during stop-the-world cyclic GC.
/// Returns the object's direct child `ObjId`s for external decref propagation.
pub fn reclaim_slot_during_gc(id: ObjId) -> Option<Vec<ObjId>> {
    let my_shard = home_shard_for_tid(current_tid()) as usize;
    let shard = get_shard(id.shard())?;
    let reclaimed = shard.take_slot_for_reclaim(id.slot(), id.shard() == my_shard)?;

    let weakrefs = std::mem::take(&mut *lock_mutex(&reclaimed.header.weakrefs));
    for wid in weakrefs {
        let _ = with_obj_mut(wid, |wobj| {
            if let PyObject::WeakRef { target } = wobj {
                *target = None;
            }
        });
    }

    let mut children = Vec::new();
    reclaimed.read_with(|obj| {
        visit_object_children(obj, |child| {
            if let Some(cid) = child.as_obj() {
                children.push(cid);
            }
        });
    });
    Some(children)
}

/// Snapshots all live [`Arc<ArenaSlot>`]s across every initialized shard (used by STW GC).
pub fn snapshot_all_live_slots() -> Vec<Arc<ArenaSlot>> {
    let mut all = Vec::new();
    for cell in &SHARD_DIR {
        if let Some(shard) = cell.get() {
            all.extend(shard.snapshot_live_slots());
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

/// Returns the total allocated slot vector capacity across all initialized shards (for `gc.get_stats`).
pub fn total_slot_capacity() -> usize {
    let mut total = 0usize;
    for cell in &SHARD_DIR {
        if let Some(shard) = cell.get() {
            total += read_rw(&shard.slots).len();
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

static SAFEPOINT_REQUESTED: AtomicBool = AtomicBool::new(false);
static GC_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Number of currently executing (non-blocked) Python threads (main thread starts at 1).
static ACTIVE_PYTHON_THREADS: AtomicUsize = AtomicUsize::new(1);
static PAUSED_PYTHON_THREADS: AtomicUsize = AtomicUsize::new(0);

static STW_STATE: OnceLock<(Mutex<bool>, Condvar)> = OnceLock::new();
static STW_ROOTS: OnceLock<Mutex<Vec<Vec<ObjId>>>> = OnceLock::new();
static BLOCKED_ROOTS: OnceLock<Mutex<rustc_hash::FxHashMap<u32, Vec<ObjId>>>> = OnceLock::new();

fn stw_pair() -> &'static (Mutex<bool>, Condvar) {
    STW_STATE.get_or_init(|| (Mutex::new(false), Condvar::new()))
}

fn stw_roots() -> &'static Mutex<Vec<Vec<ObjId>>> {
    STW_ROOTS.get_or_init(|| Mutex::new(Vec::new()))
}

fn blocked_roots() -> &'static Mutex<rustc_hash::FxHashMap<u32, Vec<ObjId>>> {
    BLOCKED_ROOTS.get_or_init(|| Mutex::new(rustc_hash::FxHashMap::default()))
}

/// Registers a newly spawned Python worker thread with the safepoint coordinator.
pub fn register_python_thread() {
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
    tid: u32,
    active: bool,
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
fn safepoint_slow_pause() {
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
