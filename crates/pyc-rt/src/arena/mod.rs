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

mod ops;

#[allow(unused_imports)]
use crate::heap::{
    PyObject, current_tid, has_active_temp_frame, is_gc_tracked, record_temp_alloc,
    snapshot_current_thread_roots, visit_object_children,
};
#[allow(unused_imports)]
use crate::val::{MAX_SHARDS, ObjId, PyVal, SLOT_MASK};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
#[allow(unused_imports)]
use std::time::{Duration, Instant};

#[allow(unused_imports)]
use self::ops::{
    ACTIVE_PYTHON_THREADS, BLOCKED_ROOTS, GC_ACTIVE, GLOBAL_ALLOCS_SINCE_GC, PAUSED_PYTHON_THREADS,
    RUNTIME_INITIALIZED, SAFEPOINT_REQUESTED, STW_ROOTS, STW_STATE, alloc_with_flags,
    blocked_roots, safepoint_slow_pause, stw_pair, stw_roots,
};
pub use self::ops::{
    BlockingScope, LockDepthGuard, PythonThreadGuard, StwGuard, active_shard_count,
    aggregate_stats, alloc, alloc_immortal, allocs_since_gc, begin_stw_gc,
    dec_ref_ids_collect_finalizers, dec_ref_try_nonzero, get_fast_instance_view, get_or_init_shard,
    get_shard, get_slot, home_shard_for_tid, immortalize_if_code, inc_ref_id, inc_ref_val,
    is_alive, is_runtime_initialized, lock_depth_zero, mark_immortal, read_fast_instance_snap,
    reclaim_slot_during_gc, register_python_thread, register_weakref, reset_allocs_since_gc,
    reset_arena, safepoint_poll, set_runtime_initialized, shallow_snap, snap,
    snapshot_all_live_slots, total_slot_capacity, unregister_python_thread, with_obj,
    with_obj_fast, with_obj_mut, with_obj_mut_fast, with_two_objs, with_two_objs_mut,
};

/// Flipped to `true` before the first worker Python thread spawns. While `false`, owner-thread
/// biased refcount decrements require zero `lock xadd` instructions.
static MULTI_THREADED: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn mark_multi_threaded() {
    MULTI_THREADED.store(true, Ordering::Release);
}

#[inline]
pub fn is_multi_threaded() -> bool {
    MULTI_THREADED.load(Ordering::Relaxed)
}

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
    pub(super) inner: RwLock<T>,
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

    #[inline]
    pub fn try_read(&self) -> Option<RwLockReadGuard<'_, T>> {
        match self.inner.try_read() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    #[inline]
    pub fn try_write(&self) -> Option<RwLockWriteGuard<'_, T>> {
        match self.inner.try_write() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }
}

// =========================================================================
// Atomic Biased Object Header & Lock-Free Chunked Arena Slots
// =========================================================================

/// Lock-free biased/atomic reference-counting header embedded in every [`ArenaSlot`].
#[derive(Debug)]
pub struct AtomicObjHeader {
    pub owner_tid: AtomicU32,
    pub ref_local: AtomicI32,
    pub ref_shared: AtomicI32,
    pub immortal: AtomicBool,
    pub gc_tracked: AtomicBool,
    pub finalizing: AtomicBool,
    pub alloc_seq: AtomicU64,
    pub gc_refs: AtomicI32,
    pub weakrefs: Mutex<Vec<ObjId>>,
}

impl AtomicObjHeader {
    #[inline]
    pub(super) fn new_empty() -> Self {
        Self {
            owner_tid: AtomicU32::new(0),
            ref_local: AtomicI32::new(0),
            ref_shared: AtomicI32::new(0),
            immortal: AtomicBool::new(false),
            gc_tracked: AtomicBool::new(false),
            finalizing: AtomicBool::new(false),
            alloc_seq: AtomicU64::new(0),
            gc_refs: AtomicI32::new(0),
            weakrefs: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    pub(super) fn init_for_alloc(
        &self,
        owner_tid: u32,
        gc_tracked: bool,
        alloc_seq: u64,
        immortal: bool,
    ) {
        self.owner_tid.store(owner_tid, Ordering::Relaxed);
        self.ref_local.store(1, Ordering::Relaxed);
        self.ref_shared.store(0, Ordering::Relaxed);
        self.immortal.store(immortal, Ordering::Relaxed);
        self.gc_tracked.store(gc_tracked, Ordering::Relaxed);
        self.finalizing.store(false, Ordering::Relaxed);
        self.alloc_seq.store(alloc_seq, Ordering::Relaxed);
        self.gc_refs.store(0, Ordering::Relaxed);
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
        if self.owner_tid.load(Ordering::Relaxed) == tid {
            // Single-writer biased increment: only the owning thread ever mutates `ref_local`.
            let cur = self.ref_local.load(Ordering::Relaxed);
            self.ref_local.store(cur.wrapping_add(1), Ordering::Relaxed);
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
        if self.owner_tid.load(Ordering::Relaxed) == tid {
            let prev = self.ref_local.load(Ordering::Relaxed);
            if !is_multi_threaded() {
                let new_local = prev - 1;
                self.ref_local.store(new_local, Ordering::Relaxed);
                return new_local + self.ref_shared.load(Ordering::Relaxed) <= 0;
            }
            if prev > 0 {
                let old_local = self.ref_local.fetch_sub(1, Ordering::AcqRel);
                let new_local = old_local - 1;
                if new_local > 0 && self.ref_shared.load(Ordering::Acquire) >= 0 {
                    return false;
                }
                return new_local + self.ref_shared.load(Ordering::Acquire) <= 0;
            }
        }
        let old_shared = self.ref_shared.fetch_sub(1, Ordering::AcqRel);
        let new_shared = old_shared - 1;
        self.ref_local.load(Ordering::Acquire) + new_shared <= 0
    }

    /// Fast-path decrement when the object is immortal or safely stays at RC > 0.
    /// Returns `true` iff handled without needing reclamation; returns `false` without mutating
    /// RC when reclamation or slow-path shared handling is needed.
    #[inline]
    pub fn dec_ref_if_above_one(&self, tid: u32) -> bool {
        if self.is_immortal() {
            return true;
        }
        if self.owner_tid.load(Ordering::Relaxed) == tid {
            let prev = self.ref_local.load(Ordering::Relaxed);
            if !is_multi_threaded() {
                if prev > 1 {
                    self.ref_local.store(prev - 1, Ordering::Relaxed);
                    return true;
                }
            } else if prev > 1 && self.ref_shared.load(Ordering::Acquire) >= 0 {
                let old_local = self.ref_local.fetch_sub(1, Ordering::AcqRel);
                if old_local - 1 + self.ref_shared.load(Ordering::Acquire) > 0 {
                    return true;
                }
                // Concurrent cross-thread drop brought total RC to 0; restore and take slow path.
                self.ref_local.fetch_add(1, Ordering::AcqRel);
                return false;
            }
        }
        false
    }
}

/// Returns `true` for strictly immutable Python objects whose payload never mutates after
/// allocation.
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

/// Lock-free pure-safe seqlock shadow of a `PyObject::Instance`'s shape, class, and first 4
/// attribute slots, allowing `getattr_ic` / `pic_method_attrs` / `call_method_ic` to read fields
/// with ZERO `RwLock` acquisitions and ZERO `lock` bus-lock instructions on x86_64!
#[derive(Debug)]
pub struct FastInstanceView {
    /// `0` = non-instance / disabled; odd = writer active; even `>= 2` = consistent snapshot.
    pub seq: AtomicU32,
    pub shape_id: AtomicU32,
    pub slot_len: AtomicU32,
    pub class_bits: AtomicU64,
    pub slots: [AtomicU64; 4],
}

/// Consistent lock-free snapshot of a `PyInstance`'s header and first 4 slots.
#[derive(Copy, Clone, Debug)]
pub struct FastInstanceSnap {
    pub shape_id: u32,
    pub slot_len: u32,
    pub class_bits: u64,
    pub slots: [u64; 4],
}

impl FastInstanceView {
    #[inline]
    pub(super) fn new_empty() -> Self {
        Self {
            seq: AtomicU32::new(0),
            shape_id: AtomicU32::new(0),
            slot_len: AtomicU32::new(0),
            class_bits: AtomicU64::new(0),
            slots: [const { AtomicU64::new(0) }; 4],
        }
    }

    /// Publishes an updated snapshot (MUST be called while holding `slot.data.write()`).
    #[inline]
    pub(super) fn publish(&self, obj: Option<&PyObject>) {
        match obj {
            Some(PyObject::Instance(inst)) => {
                let cur = self.seq.load(Ordering::Relaxed);
                let odd = if cur < 2 {
                    3
                } else {
                    (cur & !1).wrapping_add(1)
                };
                self.seq.store(odd, Ordering::Release);
                self.shape_id.store(inst.shape_id, Ordering::Relaxed);
                let n = inst.slots.len().min(4);
                self.slot_len.store(n as u32, Ordering::Relaxed);
                self.class_bits
                    .store(inst.class.to_bits(), Ordering::Relaxed);
                for (dst, &val) in self.slots.iter().zip(inst.slots.iter().take(4)) {
                    dst.store(val.to_bits(), Ordering::Relaxed);
                }
                let next_even = odd.wrapping_add(1);
                self.seq
                    .store(if next_even < 2 { 2 } else { next_even }, Ordering::Release);
            }
            _ => {
                if self.seq.load(Ordering::Relaxed) != 0 {
                    self.seq.store(0, Ordering::Release);
                }
            }
        }
    }

    /// Reads a consistent lock-free snapshot (zero locks, zero `lock cmpxchg` instructions!).
    /// Returns `None` if non-instance or if a concurrent writer modified the object mid-read.
    #[inline(always)]
    pub fn try_read_snap(&self) -> Option<FastInstanceSnap> {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 < 2 || (s1 & 1) != 0 {
            return None;
        }
        let shape_id = self.shape_id.load(Ordering::Relaxed);
        let slot_len = self.slot_len.load(Ordering::Relaxed);
        let class_bits = self.class_bits.load(Ordering::Relaxed);
        let slots = [
            self.slots[0].load(Ordering::Relaxed),
            self.slots[1].load(Ordering::Relaxed),
            self.slots[2].load(Ordering::Relaxed),
            self.slots[3].load(Ordering::Relaxed),
        ];
        std::sync::atomic::fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) == s1 {
            Some(FastInstanceSnap {
                shape_id,
                slot_len,
                class_bits,
                slots,
            })
        } else {
            None
        }
    }
}

/// A single pinned heap object entry stored directly inside a lock-free [`SlabShard`] chunk.
#[derive(Debug)]
pub struct ArenaSlot {
    pub id: ObjId,
    pub alive: AtomicBool,
    pub header: AtomicObjHeader,
    pub fast_inst: FastInstanceView,
    pub data: CriticalSection<Option<PyObject>>,
}

impl ArenaSlot {
    #[inline]
    pub(super) fn new_empty(id: ObjId) -> Self {
        Self {
            id,
            alive: AtomicBool::new(false),
            header: AtomicObjHeader::new_empty(),
            fast_inst: FastInstanceView::new_empty(),
            data: CriticalSection::new(None),
        }
    }

    #[inline]
    pub fn read_with<R>(&self, f: impl FnOnce(&PyObject) -> R) -> Option<R> {
        let _depth = LockDepthGuard::enter();
        let guard = self.data.read();
        guard.as_ref().map(f)
    }

    #[inline]
    pub fn write_with<R>(&self, f: impl FnOnce(&mut PyObject) -> R) -> Option<R> {
        let _depth = LockDepthGuard::enter();
        let mut guard = self.data.write();
        let res = guard.as_mut().map(f);
        if matches!(guard.as_ref(), Some(PyObject::Instance(_))) {
            self.fast_inst.publish(guard.as_ref());
        }
        res
    }

    /// Non-blocking read for leaf non-allocating closures (returns `Err(f)` only under contention).
    #[inline]
    pub fn try_read_with<R, F: FnOnce(&PyObject) -> R>(&self, f: F) -> Result<Option<R>, F> {
        match self.data.try_read() {
            Some(guard) => Ok(guard.as_ref().map(f)),
            None => Err(f),
        }
    }

    /// Non-blocking write for leaf non-allocating closures (returns `Err(f)` only under contention).
    #[inline]
    pub fn try_write_with<R, F: FnOnce(&mut PyObject) -> R>(&self, f: F) -> Result<Option<R>, F> {
        match self.data.try_write() {
            Some(mut guard) => {
                let res = guard.as_mut().map(f);
                if matches!(guard.as_ref(), Some(PyObject::Instance(_))) {
                    self.fast_inst.publish(guard.as_ref());
                }
                Ok(res)
            }
            None => Err(f),
        }
    }
}

// =========================================================================
// Per-Thread Lock-Free Chunked Slab Shards & 256-Shard Directory
// =========================================================================

const CHUNK_SHIFT: usize = 9;
const CHUNK_SIZE: usize = 1 << CHUNK_SHIFT; // 512 slots per chunk
const CHUNK_MASK: usize = CHUNK_SIZE - 1;
const MAX_CHUNKS: usize = 8192; // 4,194,304 slots/shard * 256 shards > 1B objects

#[derive(Default, Debug)]
struct ShardAllocState {
    next_slot: u32,
    free_list: Vec<u32>,
    delayed_free: Vec<u32>,
}

/// Thread-local home shard in the 256-shard pure-safe lock-free slab directory.
#[derive(Debug)]
pub struct SlabShard {
    pub shard_idx: u8,
    chunks: Box<[OnceLock<Box<[ArenaSlot]>>]>,
    alloc_state: Mutex<ShardAllocState>,
    pub allocated_slots: AtomicUsize,
    pub live_objects: AtomicU64,
    pub total_allocs: AtomicU64,
    pub total_freed: AtomicU64,
}

impl SlabShard {
    pub(super) fn new(shard_idx: u8) -> Self {
        let mut chunks = Vec::with_capacity(MAX_CHUNKS);
        for _ in 0..MAX_CHUNKS {
            chunks.push(OnceLock::new());
        }
        Self {
            shard_idx,
            chunks: chunks.into_boxed_slice(),
            alloc_state: Mutex::new(ShardAllocState::default()),
            allocated_slots: AtomicUsize::new(0),
            live_objects: AtomicU64::new(0),
            total_allocs: AtomicU64::new(0),
            total_freed: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(super) fn get_or_init_chunk(&self, chunk_idx: usize) -> &[ArenaSlot] {
        self.chunks[chunk_idx].get_or_init(|| {
            let base = (chunk_idx << CHUNK_SHIFT) as u32;
            let mut v = Vec::with_capacity(CHUNK_SIZE);
            for offset in 0..(CHUNK_SIZE as u32) {
                v.push(ArenaSlot::new_empty(ObjId::from_parts(
                    self.shard_idx,
                    (base + offset) & SLOT_MASK,
                )));
            }
            v.into_boxed_slice()
        })
    }

    /// Lock-free O(1) slot lookup (2 array loads + 1 atomic acquire, ZERO locks, ZERO `Arc`).
    #[inline]
    pub(super) fn get_slot(&self, slot_idx: usize) -> Option<&ArenaSlot> {
        let chunk = self.chunks.get(slot_idx >> CHUNK_SHIFT)?.get()?;
        let slot = &chunk[slot_idx & CHUNK_MASK];
        if slot.alive.load(Ordering::Acquire) {
            Some(slot)
        } else {
            None
        }
    }

    pub(super) fn alloc_entry(&self, obj: PyObject, tid: u32, immortal: bool) -> ObjId {
        let tracked = is_gc_tracked(&obj);
        let seq = next_alloc_seq();

        let slot_u32 = {
            let mut st = lock_mutex(&self.alloc_state);
            if !st.delayed_free.is_empty() {
                let mut delayed = std::mem::take(&mut st.delayed_free);
                st.free_list.append(&mut delayed);
            }
            if let Some(recycled) = st.free_list.pop() {
                recycled
            } else {
                let fresh = st.next_slot & SLOT_MASK;
                st.next_slot = st.next_slot.wrapping_add(1);
                self.allocated_slots
                    .store(st.next_slot as usize, Ordering::Release);
                fresh
            }
        };

        let slot_idx = slot_u32 as usize;
        let chunk = self.get_or_init_chunk(slot_idx >> CHUNK_SHIFT);
        let slot = &chunk[slot_idx & CHUNK_MASK];
        {
            let _depth = LockDepthGuard::enter();
            let mut guard = slot.data.write();
            *guard = Some(obj);
            slot.fast_inst.publish(guard.as_ref());
        }
        slot.header.init_for_alloc(tid, tracked, seq, immortal);
        slot.alive.store(true, Ordering::Release);

        self.live_objects.fetch_add(1, Ordering::Relaxed);
        self.total_allocs.fetch_add(1, Ordering::Relaxed);
        if tracked {
            note_tracked_alloc();
        }
        slot.id
    }

    pub(super) fn take_slot_for_reclaim(
        &self,
        slot_idx: usize,
        same_shard: bool,
    ) -> Option<(PyObject, bool, Vec<ObjId>)> {
        let chunk = self.chunks.get(slot_idx >> CHUNK_SHIFT)?.get()?;
        let slot = &chunk[slot_idx & CHUNK_MASK];
        if !slot.alive.swap(false, Ordering::AcqRel) {
            return None;
        }
        let obj = {
            let _depth = LockDepthGuard::enter();
            let mut guard = slot.data.write();
            slot.fast_inst.publish(None);
            guard.take()
        }?;
        let tracked = slot.header.gc_tracked.load(Ordering::Relaxed);
        let weakrefs = std::mem::take(&mut *lock_mutex(&slot.header.weakrefs));

        {
            let mut st = lock_mutex(&self.alloc_state);
            if same_shard {
                st.free_list.push(slot_idx as u32);
            } else {
                st.delayed_free.push(slot_idx as u32);
            }
        }
        self.live_objects.fetch_sub(1, Ordering::Relaxed);
        self.total_freed.fetch_add(1, Ordering::Relaxed);
        Some((obj, tracked, weakrefs))
    }

    pub(super) fn clear_all(&self) {
        let n = self.allocated_slots.swap(0, Ordering::AcqRel);
        let num_chunks = n.div_ceil(CHUNK_SIZE).min(MAX_CHUNKS);
        for chunk_cell in &self.chunks[..num_chunks] {
            if let Some(chunk) = chunk_cell.get() {
                for slot in chunk.iter() {
                    slot.alive.store(false, Ordering::Release);
                    slot.fast_inst.publish(None);
                    let _ = slot.data.write().take();
                    lock_mutex(&slot.header.weakrefs).clear();
                }
            }
        }
        {
            let mut st = lock_mutex(&self.alloc_state);
            st.next_slot = 0;
            st.free_list.clear();
            st.delayed_free.clear();
        }
        self.live_objects.store(0, Ordering::Relaxed);
        self.total_allocs.store(0, Ordering::Relaxed);
        self.total_freed.store(0, Ordering::Relaxed);
    }

    pub(super) fn snapshot_live_slots(&'static self) -> Vec<&'static ArenaSlot> {
        let n = self.allocated_slots.load(Ordering::Acquire);
        let num_chunks = n.div_ceil(CHUNK_SIZE).min(MAX_CHUNKS);
        let mut out = Vec::new();
        for chunk_cell in &self.chunks[..num_chunks] {
            if let Some(chunk) = chunk_cell.get() {
                for slot in chunk.iter() {
                    if slot.alive.load(Ordering::Acquire) {
                        out.push(slot);
                    }
                }
            }
        }
        out
    }
}

/// Lock-free 256-shard global directory (`[OnceLock<Box<SlabShard>>; 256]`).
static SHARD_DIR: [OnceLock<Box<SlabShard>>; MAX_SHARDS] = [const { OnceLock::new() }; MAX_SHARDS];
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
