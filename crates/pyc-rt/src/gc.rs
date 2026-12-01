//! Phase 6 & Phase 24 Free-Threaded Stop-The-World Trial-Deletion Cycle Collector (`gc` module)
//! and `weakref` support across sharded slab arenas.

use std::sync::atomic::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arena::{self, ArenaSlot};
use crate::heap::{
    PyObject, class_lookup_arena, current_tid, drain_current_temp_frame, raise_msg,
    record_gc_cycle, run_finalizers, snapshot_current_thread_roots, visit_object_children, with_rt,
};
use crate::val::{ObjId, PyVal};

/// Runs CPython's 3-step trial-deletion cycle collector with PEP 442 safe finalization and
/// Phase 24 Stop-The-World safepoint coordination, reclaiming unreachable reference cycles,
/// clearing weakrefs, and invoking `__del__` finalizers.
/// Returns the number of unreachable objects collected.
pub fn gc_collect() -> i64 {
    // First drain the calling thread's temporary root pool so acyclic temps drop to rc=0.
    drain_current_temp_frame();

    let mut total_collected = 0i64;
    // At most 2 passes: pass 1 invokes PEP 442 `__del__` finalizers on unreachable cycles
    // (while pinning all finalizing objects so none vanish mid-finalization); pass 2 reclaims
    // finalized cycles that were not resurrected by `__del__`.
    for _pass in 0..2 {
        let (collected, finalizers) = gc_collect_pass();
        total_collected += collected;
        if finalizers.is_empty() {
            break;
        }
        // Run all `__del__` finalizers in creation order outside STW/locks BEFORE
        // releasing their temporary pin references (PEP 442!).
        let saved_exc = crate::heap::with_thread_mut(|ts| ts.pending_exc.take());
        for &(inst, del_fn) in &finalizers {
            let _ = crate::ops::call_value(del_fn, &[inst], &[]);
            crate::heap::with_thread_mut(|ts| {
                ts.pending_exc = None;
            });
        }
        crate::heap::with_thread_mut(|ts| {
            ts.pending_exc = saved_exc;
        });

        // Release temporary PEP 442 pin references now that all `__del__` methods have returned.
        let pin_ids: Vec<ObjId> = finalizers
            .iter()
            .filter_map(|&(inst, _)| inst.as_obj())
            .collect();
        let more_finalizers = arena::dec_ref_ids_collect_finalizers(pin_ids);
        if !more_finalizers.is_empty() {
            run_finalizers(more_finalizers);
        }
    }

    total_collected
}

fn gc_collect_pass() -> (i64, Vec<(PyVal, PyVal)>) {
    // Acquire Stop-The-World safepoint barrier (pauses all other active Python threads).
    let Some(stw) = arena::begin_stw_gc() else {
        return (0i64, Vec::new());
    };

    // Snapshot calling thread's active stack roots plus all parked/blocked threads' roots.
    let mut thread_roots = snapshot_current_thread_roots();
    thread_roots.extend_from_slice(&stw.extra_thread_roots);

    // 1. Identify all alive tracked non-immortal objects across all 256 shards.
    let live_slots = arena::snapshot_all_live_slots();
    let mut tracked_map: FxHashMap<ObjId, &'static ArenaSlot> = FxHashMap::default();
    let mut tracked_list: Vec<ObjId> = Vec::new();
    for slot in live_slots {
        if slot.header.gc_tracked.load(Ordering::Relaxed)
            && !slot.header.immortal.load(Ordering::Acquire)
        {
            slot.header
                .gc_refs
                .store(slot.header.total_rc(), Ordering::Relaxed);
            let id = slot.id;
            tracked_list.push(id);
            tracked_map.insert(id, slot);
        }
    }

    if tracked_list.is_empty() {
        record_gc_cycle(0);
        arena::reset_allocs_since_gc();
        return (0i64, Vec::new());
    }

    // 2. Trial deletion: subtract internal references between tracked objects.
    let mut internal_edges: Vec<ObjId> = Vec::new();
    for &id in &tracked_list {
        if let Some(slot) = tracked_map.get(&id) {
            let _ = slot.read_with(|obj| {
                visit_object_children(obj, |child| {
                    if let Some(cid) = child.as_obj()
                        && tracked_map.contains_key(&cid)
                    {
                        internal_edges.push(cid);
                    }
                });
            });
        }
    }
    for cid in internal_edges {
        if let Some(slot) = tracked_map.get(&cid) {
            slot.header.gc_refs.fetch_sub(1, Ordering::Relaxed);
        }
    }

    // 3. Seed BFS reachability from every tracked object with `gc_refs > 0`
    //    plus explicit global/builtin/module/thread roots!
    let mut reachable: FxHashSet<ObjId> = FxHashSet::default();
    let mut worklist: Vec<ObjId> = Vec::new();
    let mut mark = |id: ObjId| {
        if tracked_map.contains_key(&id) && reachable.insert(id) {
            worklist.push(id);
        }
    };

    for &id in &tracked_list {
        if let Some(slot) = tracked_map.get(&id)
            && slot.header.gc_refs.load(Ordering::Relaxed) > 0
        {
            mark(id);
        }
    }

    let global_roots: Vec<ObjId> = with_rt(|rt| {
        rt.globals
            .values()
            .chain(rt.builtins.values())
            .chain(rt.modules.values())
            .chain(rt.exc_classes.values())
            .chain(rt.type_classes.values())
            .filter_map(|v| v.as_obj())
            .collect()
    });
    for id in global_roots {
        mark(id);
    }
    for id in thread_roots {
        mark(id);
    }

    while let Some(id) = worklist.pop() {
        let mut next_children = Vec::new();
        if let Some(slot) = tracked_map.get(&id) {
            let _ = slot.read_with(|obj| {
                visit_object_children(obj, |child| {
                    if let Some(cid) = child.as_obj() {
                        next_children.push(cid);
                    }
                });
            });
        }
        for cid in next_children {
            if tracked_map.contains_key(&cid) && reachable.insert(cid) {
                worklist.push(cid);
            }
        }
    }

    // 4. Identify unreachable cycles!
    let unreachable: Vec<ObjId> = tracked_list
        .into_iter()
        .filter(|id| !reachable.contains(id))
        .collect();
    let unreachable_set: FxHashSet<ObjId> = unreachable.iter().copied().collect();

    if unreachable.is_empty() {
        record_gc_cycle(0);
        arena::reset_allocs_since_gc();
        return (0i64, Vec::new());
    }

    // PEP 442: Collect all unrun `__del__` finalizers in unreachable cycles FIRST.
    let mut finalizing_entries: Vec<(u64, ObjId, PyVal)> = Vec::new();
    for &id in &unreachable {
        if let Some(slot) = tracked_map.get(&id)
            && !slot.header.finalizing.load(Ordering::Acquire)
        {
            let maybe_cls = slot
                .read_with(|obj| match obj {
                    PyObject::Instance(inst) => Some(inst.class),
                    _ => None,
                })
                .flatten();
            if let Some(cls) = maybe_cls
                && let Some(del_fn) = class_lookup_arena(cls, "__del__")
            {
                finalizing_entries.push((
                    slot.header.alloc_seq.load(Ordering::Relaxed),
                    id,
                    del_fn,
                ));
            }
        }
    }

    if !finalizing_entries.is_empty() {
        // Sort in creation order (matching CPython) and pin all unreachable objects
        // during finalization so `__del__` sees valid sibling state.
        finalizing_entries.sort_by_key(|&(seq, _, _)| seq);
        let tid = current_tid();
        let mut finalizers = Vec::with_capacity(finalizing_entries.len());
        for (_, id, del_fn) in finalizing_entries {
            if let Some(slot) = tracked_map.get(&id) {
                slot.header.finalizing.store(true, Ordering::Release);
                slot.header.inc_ref(tid);
                finalizers.push((PyVal::from_obj(id), del_fn));
            }
        }
        drop(stw);
        return (0i64, finalizers);
    }

    // Drop `tracked_map` strong `Arc` handles before reclaiming slots.
    drop(tracked_map);

    // Break cycles & reclaim all unreachable slots (all finalizers already executed).
    let mut external_decrefs: Vec<ObjId> = Vec::new();
    let mut collected = 0i64;
    for id in unreachable {
        if let Some(children) = arena::reclaim_slot_during_gc(id) {
            for cid in children {
                if !unreachable_set.contains(&cid) {
                    external_decrefs.push(cid);
                }
            }
            collected += 1;
        }
    }

    let mut extra_finalizers = Vec::new();
    if !external_decrefs.is_empty() {
        extra_finalizers = arena::dec_ref_ids_collect_finalizers(external_decrefs);
    }

    record_gc_cycle(collected as u64);
    arena::reset_allocs_since_gc();
    drop(stw);
    (collected, extra_finalizers)
}

/// Creates a `weakref.ref(obj)` referencing heap object `obj` (zero global lock).
pub fn make_weakref(target: PyVal) -> PyVal {
    let Some(tid) = target.as_obj() else {
        return raise_msg(
            "TypeError",
            "cannot create weak reference to primitive object",
        );
    };
    let wr = crate::heap::alloc(PyObject::WeakRef { target: Some(tid) });
    if let Some(wid) = wr.as_obj() {
        arena::register_weakref(tid, wid);
    }
    wr
}

/// Dereferences a `weakref.ref` callable, returning the target object or `None` if reclaimed
/// (zero global lock).
pub fn deref_weakref(wr: PyVal) -> PyVal {
    let Some(wid) = wr.as_obj() else {
        return PyVal::NONE;
    };
    let target = arena::with_obj(wid, |obj| match obj {
        PyObject::WeakRef { target } => *target,
        _ => None,
    })
    .flatten();
    if let Some(tid) = target
        && arena::is_alive(tid)
    {
        return PyVal::from_obj(tid);
    }
    PyVal::NONE
}
