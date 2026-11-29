//! Phase 6 Trial-Deletion Cycle Collector (`gc` module) and `weakref` support.

use rustc_hash::FxHashSet;

use crate::heap::{
    PyObject, drain_current_temp_frame, run_finalizers, visit_object_children, with_rt,
    with_rt_mut, with_thread,
};
use crate::val::{ObjId, PyVal};

/// Runs CPython's 3-step trial-deletion cycle collector with PEP 442 safe finalization,
/// reclaiming unreachable reference cycles, clearing weakrefs, and invoking `__del__` finalizers.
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
        // Run all `__del__` finalizers in creation order outside the runtime lock BEFORE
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
        let more_finalizers = with_rt_mut(|rt| rt.dec_ref_ids_collect_finalizers(pin_ids));
        if !more_finalizers.is_empty() {
            run_finalizers(more_finalizers);
        }
    }

    total_collected
}

fn gc_collect_pass() -> (i64, Vec<(PyVal, PyVal)>) {
    // Snapshot calling thread's active stack roots (`env_stack`, `pending_exc`, `temp_frames`).
    let thread_roots: Vec<ObjId> = with_thread(|ts| {
        let mut roots = Vec::new();
        if let Some(exc) = ts.pending_exc
            && let Some(id) = exc.as_obj()
        {
            roots.push(id);
        }
        for frame in &ts.env_stack {
            for &v in frame {
                if let Some(id) = v.as_obj() {
                    roots.push(id);
                }
            }
        }
        for frame in &ts.temp_frames {
            roots.extend_from_slice(frame);
        }
        roots
    });

    with_rt_mut(|rt| {
        if rt.gc_running {
            return (0i64, Vec::new());
        }
        rt.gc_running = true;

        // 1. Identify all alive tracked non-immortal objects.
        let mut tracked_set: FxHashSet<ObjId> = FxHashSet::default();
        let mut tracked_list: Vec<ObjId> = Vec::new();
        for (idx, slot) in rt.slots.iter_mut().enumerate() {
            if slot.alive && slot.header.gc_tracked && !slot.header.immortal {
                let id = ObjId(u32::try_from(idx).unwrap_or(u32::MAX));
                slot.header.gc_refs = slot.header.total_rc();
                tracked_set.insert(id);
                tracked_list.push(id);
            }
        }

        if tracked_list.is_empty() {
            rt.gc_collections = rt.gc_collections.saturating_add(1);
            rt.allocs_since_gc = 0;
            rt.gc_running = false;
            return (0i64, Vec::new());
        }

        // 2. Trial deletion: subtract internal references between tracked objects.
        let mut internal_edges: Vec<ObjId> = Vec::new();
        for &id in &tracked_list {
            if let Some(obj) = rt.slots[id.index()].obj.as_ref() {
                visit_object_children(obj, |child| {
                    if let Some(cid) = child.as_obj()
                        && tracked_set.contains(&cid)
                    {
                        internal_edges.push(cid);
                    }
                });
            }
        }
        for cid in internal_edges {
            rt.slots[cid.index()].header.gc_refs -= 1;
        }

        // 3. Seed BFS reachability from every tracked object with `gc_refs > 0`
        //    plus explicit global/builtin/module/thread roots!
        let mut reachable: FxHashSet<ObjId> = FxHashSet::default();
        let mut worklist: Vec<ObjId> = Vec::new();
        let mut mark = |id: ObjId| {
            if tracked_set.contains(&id) && reachable.insert(id) {
                worklist.push(id);
            }
        };

        for &id in &tracked_list {
            if rt.slots[id.index()].header.gc_refs > 0 {
                mark(id);
            }
        }
        for &v in rt
            .globals
            .values()
            .chain(rt.builtins.values())
            .chain(rt.modules.values())
            .chain(rt.exc_classes.values())
            .chain(rt.type_classes.values())
        {
            if let Some(id) = v.as_obj() {
                mark(id);
            }
        }
        for id in thread_roots {
            mark(id);
        }

        while let Some(id) = worklist.pop() {
            let mut next_children = Vec::new();
            if let Some(obj) = rt.slots[id.index()].obj.as_ref() {
                visit_object_children(obj, |child| {
                    if let Some(cid) = child.as_obj() {
                        next_children.push(cid);
                    }
                });
            }
            for cid in next_children {
                if tracked_set.contains(&cid) && reachable.insert(cid) {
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
            rt.gc_collections = rt.gc_collections.saturating_add(1);
            rt.allocs_since_gc = 0;
            rt.gc_running = false;
            return (0i64, Vec::new());
        }

        // PEP 442: Collect all unrun `__del__` finalizers in unreachable cycles FIRST.
        let mut finalizing_entries: Vec<(u64, ObjId, PyVal)> = Vec::new();
        for &id in &unreachable {
            let slot = &rt.slots[id.index()];
            if !slot.header.finalizing
                && let Some(PyObject::Instance(inst)) = slot.obj.as_ref()
                && let Some(del_fn) = rt.class_lookup(inst.class, "__del__")
            {
                finalizing_entries.push((slot.header.alloc_seq, id, del_fn));
            }
        }

        if !finalizing_entries.is_empty() {
            // Sort in creation order (matching CPython) and pin all unreachable objects
            // during finalization so `__del__` sees valid sibling state.
            finalizing_entries.sort_by_key(|&(seq, _, _)| seq);
            let mut finalizers = Vec::with_capacity(finalizing_entries.len());
            for (_, id, del_fn) in finalizing_entries {
                let slot = &mut rt.slots[id.index()];
                slot.header.finalizing = true;
                slot.header.ref_local = slot.header.ref_local.saturating_add(1);
                finalizers.push((PyVal::from_obj(id), del_fn));
            }
            rt.gc_running = false;
            return (0i64, finalizers);
        }

        // Break cycles & reclaim all unreachable slots (all finalizers already executed).
        let mut external_decrefs: Vec<ObjId> = Vec::new();
        let mut collected = 0i64;
        for id in unreachable {
            let weakrefs = std::mem::take(&mut rt.slots[id.index()].header.weakrefs);
            for wid in weakrefs {
                if let Some(PyObject::WeakRef { target }) = rt.get_mut(wid) {
                    *target = None;
                }
            }
            rt.slots[id.index()].alive = false;
            if let Some(obj) = rt.slots[id.index()].obj.take() {
                visit_object_children(&obj, |child| {
                    if let Some(cid) = child.as_obj()
                        && !unreachable_set.contains(&cid)
                    {
                        external_decrefs.push(cid);
                    }
                });
                rt.free_list.push(id.0);
                rt.live_objects = rt.live_objects.saturating_sub(1);
                rt.total_freed = rt.total_freed.saturating_add(1);
                collected += 1;
            }
        }

        let mut extra_finalizers = Vec::new();
        if !external_decrefs.is_empty() {
            extra_finalizers = rt.dec_ref_ids_collect_finalizers(external_decrefs);
        }

        rt.gc_collections = rt.gc_collections.saturating_add(1);
        rt.gc_collected = rt.gc_collected.saturating_add(collected as u64);
        rt.allocs_since_gc = 0;
        rt.gc_running = false;
        (collected, extra_finalizers)
    })
}

/// Creates a `weakref.ref(obj)` referencing heap object `obj`.
pub fn make_weakref(target: PyVal) -> PyVal {
    with_rt_mut(|rt| {
        let Some(tid) = target.as_obj() else {
            return rt.raise_msg(
                "TypeError",
                "cannot create weak reference to primitive object",
            );
        };
        let wr = rt.alloc(PyObject::WeakRef { target: Some(tid) });
        if let Some(wid) = wr.as_obj()
            && let Some(slot) = rt.slots.get_mut(tid.index())
            && slot.alive
        {
            slot.header.weakrefs.push(wid);
        }
        wr
    })
}

/// Dereferences a `weakref.ref` callable, returning the target object or `None` if reclaimed.
pub fn deref_weakref(wr: PyVal) -> PyVal {
    with_rt(|rt| {
        let Some(wid) = wr.as_obj() else {
            return PyVal::NONE;
        };
        if let Some(PyObject::WeakRef { target: Some(tid) }) = rt.get(wid)
            && rt.slots.get(tid.index()).is_some_and(|s| s.alive)
        {
            return PyVal::from_obj(*tid);
        }
        PyVal::NONE
    })
}
