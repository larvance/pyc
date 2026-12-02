//! Inline-cached `call_method_ic`, `getattr_ic`, and `setattr_ic` entry points.

#[allow(unused_imports)]
use super::*;

/// Zero-`BoundMethod` 4-way PIC + megamorphic method invocation (`obj.method(args...)`).
///
/// On a polymorphic/megamorphic hit for a plain positional compiled method, invokes the compiled
/// thunk directly with stack-packed `[obj, args...]` (zero heap allocation, zero global RT lock!).
/// Falls back cleanly to `getattr_ic` + `ops::call_value` for descriptors, builtins, tracing, or misses.
pub fn call_method_ic(obj: PyVal, name: &str, pos_args: &[PyVal], ic_slot: u32) -> PyVal {
    let tracing = crate::frame::TRACE_ACTIVE.load(Ordering::Relaxed);
    if !tracing
        && pos_args.len() < FAST_METHOD_MAX_ARGS
        && let Some(oid) = obj.as_obj()
    {
        let ep = get_type_epoch();
        let mut cached_nh = 0u64;
        let idx = if ic_slot != 0 {
            ic_slot_bucket(ic_slot)
        } else {
            cached_nh = hash_attr_name(name);
            ic_bucket(0, cached_nh)
        };

        let hit = ATTR_ICS.with(|ics| {
            let tbl = ics.borrow();
            let site = &tbl[idx];
            if !site_matches(site, name, ep, &mut cached_nh) {
                return GetHit::Miss;
            }
            if let Some(snap) = arena::read_fast_instance_snap(oid) {
                let sid = snap.shape_id;
                let cb = snap.class_bits;
                if site.len == PIC_MEGA {
                    return GetHit::MegaLookup(sid, cb);
                }
                let n = usize::from(site.len).min(PIC_WAYS);
                for w in &site.ways[..n] {
                    if w.shape_id == sid && w.class_bits == cb && w.kind == IC_INST_METHOD {
                        return GetHit::Method(*w);
                    }
                }
                return GetHit::Miss;
            }
            arena::with_obj_fast(oid, |o| {
                let PyObject::Instance(inst) = o else {
                    return GetHit::Miss;
                };
                let sid = inst.shape_id;
                let cb = inst.class.to_bits();
                if site.len == PIC_MEGA {
                    return GetHit::MegaLookup(sid, cb);
                }
                let n = usize::from(site.len).min(PIC_WAYS);
                for w in &site.ways[..n] {
                    if w.shape_id == sid && w.class_bits == cb && w.kind == IC_INST_METHOD {
                        return GetHit::Method(*w);
                    }
                }
                GetHit::Miss
            })
            .unwrap_or(GetHit::Miss)
        });

        let matched_way = match hit {
            GetHit::Method(w) => Some(w),
            GetHit::MegaLookup(sid, cb) => {
                let nh = if cached_nh != 0 {
                    cached_nh
                } else {
                    hash_attr_name(name)
                };
                lookup_mega(sid, cb, nh, ep, false).filter(|w| w.kind == IC_INST_METHOD)
            }
            _ => None,
        };

        if let Some(w) = matched_way
            && let Some(thunk) = w.fast_thunk
            && usize::from(w.fast_arity) == pos_args.len() + 1
        {
            let mut argv = [0u64; FAST_METHOD_MAX_ARGS];
            argv[0] = obj.to_bits();
            for (dst, src) in argv[1..].iter_mut().zip(pos_args) {
                *dst = src.to_bits();
            }
            let argc = (pos_args.len() + 1) as u32;
            if let Some(g) = w.fast_module_globals {
                arena::inc_ref_val(g);
            }
            let pushed_globals = with_thread_mut(|ts| {
                ts.call_stack.push((w.fast_defining_class, Some(obj)));
                if w.fast_module_globals.is_some() || !ts.globals_stack.is_empty() {
                    ts.globals_stack.push(w.fast_module_globals);
                    true
                } else {
                    false
                }
            });
            let ret_bits = thunk(argv.as_ptr(), argc);
            let popped_g = with_thread_mut(|ts| {
                ts.call_stack.pop();
                if pushed_globals {
                    ts.globals_stack.pop().flatten()
                } else {
                    None
                }
            });
            if let Some(g) = popped_g {
                dec_ref(g);
            }
            return PyVal::from_bits(ret_bits);
        }
    }

    // Fallback: resolve via `getattr_ic` (which populates the 4-way PIC / mega table) then call.
    let callee = getattr_ic(obj, name, ic_slot);
    if ops::has_exc() {
        return PyVal::NONE;
    }
    ops::call_value(callee, pos_args, &[])
}

#[derive(Copy, Clone)]
pub(super) enum SetHit {
    Replaced(PyVal),
    Transitioned,
    MegaLookup(u32, u64),
    Miss,
}

/// 4-way polymorphic shape-guarded `SetAttr` inline cache with megamorphic fallback (zero global lock on hit!).
pub fn setattr_ic(obj: PyVal, name: &str, val: PyVal, ic_slot: u32) {
    let ep = get_type_epoch();
    let mut cached_nh = 0u64;
    let idx = if ic_slot != 0 {
        ic_slot_bucket(ic_slot)
    } else {
        cached_nh = hash_attr_name(name);
        ic_bucket(0, cached_nh)
    };

    if let Some(oid) = obj.as_obj() {
        let hit = ATTR_ICS.with(|ics| {
            let tbl = ics.borrow();
            let site = &tbl[idx];
            if !site_matches(site, name, ep, &mut cached_nh) {
                return SetHit::Miss;
            }
            arena::with_obj_mut_fast(oid, |o| {
                let PyObject::Instance(inst) = o else {
                    return SetHit::Miss;
                };
                let sid = inst.shape_id;
                let cb = inst.class.to_bits();
                if site.len == PIC_MEGA {
                    return SetHit::MegaLookup(sid, cb);
                }
                let n = usize::from(site.len).min(PIC_WAYS);
                for w in &site.ways[..n] {
                    if w.shape_id == sid && w.class_bits == cb {
                        if w.kind == IC_INST_STORE && (w.slot_index as usize) < inst.slots.len() {
                            arena::inc_ref_val(val);
                            let old =
                                std::mem::replace(&mut inst.slots[w.slot_index as usize], val);
                            return SetHit::Replaced(old);
                        }
                        if w.kind == IC_INST_TRANSITION && inst.slots.len() == w.slot_index as usize
                        {
                            arena::inc_ref_val(val);
                            inst.shape_id = w.to_shape_id;
                            inst.slots.push(val);
                            return SetHit::Transitioned;
                        }
                    }
                }
                SetHit::Miss
            })
            .unwrap_or(SetHit::Miss)
        });

        match hit {
            SetHit::Replaced(old) => {
                dec_ref(old);
                return;
            }
            SetHit::Transitioned => return,
            SetHit::MegaLookup(sid, cb) => {
                let nh = if cached_nh != 0 {
                    cached_nh
                } else {
                    let h = hash_attr_name(name);
                    cached_nh = h;
                    h
                };
                if let Some(w) = lookup_mega(sid, cb, nh, ep, true) {
                    let mhit = arena::with_obj_mut_fast(oid, |o| {
                        let PyObject::Instance(inst) = o else {
                            return SetHit::Miss;
                        };
                        if inst.shape_id != sid || inst.class.to_bits() != cb {
                            return SetHit::Miss;
                        }
                        if w.kind == IC_INST_STORE && (w.slot_index as usize) < inst.slots.len() {
                            arena::inc_ref_val(val);
                            let old =
                                std::mem::replace(&mut inst.slots[w.slot_index as usize], val);
                            return SetHit::Replaced(old);
                        }
                        if w.kind == IC_INST_TRANSITION && inst.slots.len() == w.slot_index as usize
                        {
                            arena::inc_ref_val(val);
                            inst.shape_id = w.to_shape_id;
                            inst.slots.push(val);
                            return SetHit::Transitioned;
                        }
                        SetHit::Miss
                    })
                    .unwrap_or(SetHit::Miss);
                    match mhit {
                        SetHit::Replaced(old) => {
                            dec_ref(old);
                            return;
                        }
                        SetHit::Transitioned => return,
                        _ => {}
                    }
                }
            }
            SetHit::Miss => {}
        }
    }

    // Slow path: record pre-store shape, run full `py_setattr`, and populate PIC/mega if safe!
    let pre = obj.as_obj().and_then(|oid| {
        arena::with_obj_fast(oid, |o| match o {
            PyObject::Instance(inst) => Some((inst.shape_id, inst.class.to_bits())),
            _ => None,
        })
        .flatten()
    });

    ops::py_setattr(obj, name, val);

    if !ops::has_exc()
        && let (Some(oid), Some((from_shape, cls_bits))) = (obj.as_obj(), pre)
    {
        let post = arena::with_obj_fast(oid, |o| match o {
            PyObject::Instance(inst) => Some((inst.shape_id, inst.class, inst.slots.len())),
            _ => None,
        })
        .flatten();
        if let Some((cur_shape, cls, slots_len)) = post
            && cls.to_bits() == cls_bits
            && is_direct_slot_safe(cls, name)
            && !class_lookup_arena(cls, "__setattr__")
                .is_some_and(|v| !crate::object_model::is_builtin_object_setattr(v))
            && let Some(slot_idx) = with_shapes(|s| s.lookup(cur_shape, name))
        {
            let nh = if cached_nh != 0 {
                cached_nh
            } else {
                hash_attr_name(name)
            };
            if cur_shape == from_shape {
                record_pic_way(
                    ic_slot,
                    name,
                    nh,
                    ep,
                    true,
                    PicWay {
                        kind: IC_INST_STORE,
                        shape_id: from_shape,
                        slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                        class_bits: cls_bits,
                        ..PicWay::default()
                    },
                );
            } else if slot_idx + 1 == slots_len {
                record_pic_way(
                    ic_slot,
                    name,
                    nh,
                    ep,
                    true,
                    PicWay {
                        kind: IC_INST_TRANSITION,
                        shape_id: from_shape,
                        to_shape_id: cur_shape,
                        slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                        class_bits: cls_bits,
                        ..PicWay::default()
                    },
                );
            }
        }
    }
}
