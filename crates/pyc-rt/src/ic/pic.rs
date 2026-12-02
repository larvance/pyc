//! Polymorphic inline cache (PIC) method-ID probing and attribute preloading.

#[allow(unused_imports)]
use super::*;

pub(super) fn populate_get_ic(oid: crate::val::ObjId, name: &str, ic_slot: u32, nh: u64, ep: u64) {
    let inst_info = arena::with_obj_fast(oid, |o| match o {
        PyObject::Instance(inst) => Some((inst.shape_id, inst.class)),
        _ => None,
    })
    .flatten();
    if let Some((shape_id, cls)) = inst_info
        && is_direct_slot_safe(cls, name)
    {
        if let Some(slot_idx) = with_shapes(|s| s.lookup(shape_id, name)) {
            record_pic_way(
                ic_slot,
                name,
                nh,
                ep,
                false,
                PicWay {
                    kind: IC_INST_LOAD,
                    shape_id,
                    slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                    class_bits: cls.to_bits(),
                    ..PicWay::default()
                },
            );
        } else if let Some(cls_attr) = class_lookup_arena(cls, name) {
            if cls_attr.as_obj().is_some_and(|aid| {
                arena::with_obj_fast(aid, |o| matches!(o, PyObject::Func(_))).unwrap_or(false)
            }) {
                let (
                    fast_thunk,
                    fast_func_id,
                    fast_arity,
                    fast_module_globals,
                    fast_defining_class,
                ) = extract_fast_method_meta(cls_attr);
                record_pic_way(
                    ic_slot,
                    name,
                    nh,
                    ep,
                    false,
                    PicWay {
                        kind: IC_INST_METHOD,
                        fast_arity,
                        shape_id,
                        fast_func_id,
                        class_bits: cls.to_bits(),
                        cached_method: cls_attr,
                        fast_thunk,
                        fast_module_globals,
                        fast_defining_class,
                        ..PicWay::default()
                    },
                );
            } else if is_non_descriptor_class_attr(cls_attr) {
                record_pic_way(
                    ic_slot,
                    name,
                    nh,
                    ep,
                    false,
                    PicWay {
                        kind: IC_CLASS_CONST,
                        shape_id,
                        class_bits: cls.to_bits(),
                        cached_method: cls_attr,
                        ..PicWay::default()
                    },
                );
            }
        }
    }
}

#[derive(Copy, Clone)]
pub(super) enum PreloadHit {
    Ready(i64, u8),
    NeedsInit(u32, PyVal, u32, bool),
    MegaLookup(u32, u64),
    Miss,
}

/// Parses `"fid1:a,b;fid2:a,b,scale"` and returns the comma-separated attribute list for `target_fid`.
pub(super) fn find_preload_attrs_for_fid(attr_spec: &str, target_fid: u32) -> Option<&str> {
    for entry in attr_spec.split(';') {
        let Some((fid_str, attrs)) = entry.split_once(':') else {
            continue;
        };
        if fid_str.parse::<u32>().ok() == Some(target_fid) {
            return Some(attrs);
        }
    }
    None
}

/// Resolves and caches preloaded instance slots / class constants for `(shape_id, cls, target_fid)`
/// into the matching `PicWay`, returning the initialized `PicWay` metadata.
#[allow(clippy::too_many_arguments)]
pub(super) fn init_way_preload(
    ic_slot: u32,
    nh: u64,
    ep: u64,
    shape_id: u32,
    cls: PyVal,
    target_fid: u32,
    attr_spec: &str,
    is_mega: bool,
) -> (
    u8,
    u8,
    [u8; MAX_PRELOAD_ATTRS],
    [u32; MAX_PRELOAD_ATTRS],
    [PyVal; MAX_PRELOAD_ATTRS],
) {
    let mut kinds = [PRELOAD_KIND_NONE; MAX_PRELOAD_ATTRS];
    let mut slots = [0u32; MAX_PRELOAD_ATTRS];
    let mut consts = [PyVal::NONE; MAX_PRELOAD_ATTRS];
    let mut status = PRELOAD_READY;
    let mut count = 0u8;

    if let Some(raw_csv) = find_preload_attrs_for_fid(attr_spec, target_fid)
        && !raw_csv.is_empty()
    {
        let (attrs_csv, scalars_only) = match raw_csv.strip_suffix('!') {
            Some(stripped) => (stripped, true),
            None => (raw_csv, false),
        };
        if scalars_only {
            status = PRELOAD_READY_SCALARS;
        }
        for aname in attrs_csv.split(',') {
            if usize::from(count) >= MAX_PRELOAD_ATTRS {
                status = PRELOAD_INELIGIBLE;
                break;
            }
            if !is_direct_slot_safe(cls, aname) {
                status = PRELOAD_INELIGIBLE;
                break;
            }
            let k = usize::from(count);
            if let Some(sidx) = with_shapes(|s| s.lookup(shape_id, aname)) {
                kinds[k] = PRELOAD_KIND_SLOT;
                slots[k] = u32::try_from(sidx).unwrap_or(u32::MAX);
                count += 1;
            } else if let Some(cval) = class_lookup_arena(cls, aname)
                && is_non_descriptor_class_attr(cval)
            {
                if scalars_only && cval.as_obj().is_some() {
                    status = PRELOAD_INELIGIBLE;
                    break;
                }
                kinds[k] = PRELOAD_KIND_CONST;
                consts[k] = cval;
                count += 1;
            } else {
                status = PRELOAD_INELIGIBLE;
                break;
            }
        }
    }

    let cb = cls.to_bits();
    if is_mega {
        let midx = mega_bucket(shape_id, cb, nh, false);
        MEGA_IC_TABLE.with(|tbl| {
            let mut t = tbl.borrow_mut();
            let e = &mut t[midx];
            if e.type_epoch == ep
                && e.name_hash == nh
                && !e.is_store
                && e.way.shape_id == shape_id
                && e.way.class_bits == cb
            {
                e.way.preload_status = status;
                e.way.preload_len = count;
                e.way.preload_kind = kinds;
                e.way.preload_slot = slots;
                e.way.preload_const = consts;
            }
        });
    } else {
        let idx = ic_bucket(ic_slot, nh);
        ATTR_ICS.with(|ics| {
            let mut tbl = ics.borrow_mut();
            let site = &mut tbl[idx];
            if site.type_epoch == ep && site.name_hash == nh && site.len != PIC_MEGA {
                let n = usize::from(site.len).min(PIC_WAYS);
                for w in &mut site.ways[..n] {
                    if w.shape_id == shape_id && w.class_bits == cb {
                        w.preload_status = status;
                        w.preload_len = count;
                        w.preload_kind = kinds;
                        w.preload_slot = slots;
                        w.preload_const = consts;
                        break;
                    }
                }
            }
        });
    }

    (status, count, kinds, slots, consts)
}

#[cold]
#[inline(never)]
pub(super) fn root_preloaded_objs(out_vals: &[PyVal; MAX_PRELOAD_ATTRS], count: u8) {
    let n = usize::from(count).min(MAX_PRELOAD_ATTRS);
    for &v in &out_vals[..n] {
        if let Some(eid) = v.as_obj() {
            let tid = crate::heap::current_tid();
            arena::inc_ref_id(eid, tid);
            if crate::heap::has_active_temp_frame() {
                crate::heap::record_temp_alloc(eid);
            }
        }
    }
}

/// Probes the 4-way PIC + megamorphic IC table for `obj.<name>` and returns the cached compiled
/// method `func_id` (`>= 0`) for direct inlined / devirtualized dispatch, or `-1` on miss.
#[inline]
pub fn pic_method_func_id(obj: PyVal, name: &str, ic_slot: u32) -> i64 {
    let mut dummy = [PyVal::NONE; MAX_PRELOAD_ATTRS];
    pic_method_attrs(obj, name, ic_slot, "", &mut dummy)
}

/// Ultra-fast pure-safe lock-free L1 probe for `pyc_rt_pic_method_attrs`.
///
/// Returns `func_id >= 0` on hit, `-1` on definitive fallback (tracing / non-object / scalar guard
/// miss), or `-2` when the cold `ATTR_ICS` / `MEGA_IC_TABLE` path must run.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn try_pic_method_attrs_fast(
    obj: PyVal,
    name_ptr: usize,
    name_len: usize,
    ic_slot: u32,
    spec_ptr: usize,
    spec_len: usize,
    out_vals: &mut [PyVal; MAX_PRELOAD_ATTRS],
) -> i64 {
    if crate::frame::TRACE_ACTIVE.load(Ordering::Relaxed) {
        return -1;
    }
    let Some(oid) = obj.as_obj() else {
        return -1;
    };
    if ic_slot == 0 {
        return -2;
    }
    let Some(view) = arena::get_fast_instance_view(oid) else {
        return -2;
    };
    let vseq = view.seq.load(Ordering::Acquire);
    if vseq < 2 || (vseq & 1) != 0 {
        return -2;
    }
    let sid = view.shape_id.load(Ordering::Relaxed);
    let cb = view.class_bits.load(Ordering::Relaxed);
    let ep = get_type_epoch();

    let site = &FAST_PRELOAD_GLOBAL[l1_site_idx(ic_slot)];
    let sseq = site.seq.load(Ordering::Acquire);
    if sseq < 2
        || (sseq & 1) != 0
        || site.ic_slot.load(Ordering::Relaxed) != ic_slot
        || site.type_epoch.load(Ordering::Relaxed) != ep
        || site.name_ptr.load(Ordering::Relaxed) != name_ptr
        || site.name_len.load(Ordering::Relaxed) != name_len
        || site.spec_ptr.load(Ordering::Relaxed) != spec_ptr
        || site.spec_len.load(Ordering::Relaxed) != spec_len
    {
        return -2;
    }

    let h0 = l1_way_bucket(sid);
    let w0 = &site.ways[h0];
    let sf0 = w0.shape_and_fid.load(Ordering::Relaxed);
    let (way_idx, w, sf) = if (sf0 as u32) == sid && w0.class_bits.load(Ordering::Relaxed) == cb {
        (h0, w0, sf0)
    } else {
        let h1 = (h0 + 1) & L1_WAY_MASK;
        let w1 = &site.ways[h1];
        let sf1 = w1.shape_and_fid.load(Ordering::Relaxed);
        if (sf1 as u32) == sid && w1.class_bits.load(Ordering::Relaxed) == cb {
            (h1, w1, sf1)
        } else {
            return -2;
        }
    };

    let meta = w.meta.load(Ordering::Relaxed);
    let plen = (meta & 0x07) as usize;
    let min_slot_len = ((meta >> 4) & 0x07) as u32;
    if view.slot_len.load(Ordering::Relaxed) < min_slot_len {
        return -2;
    }

    let any_obj = if (meta & 0x08) != 0 {
        // 100% branchless 4-slot preload: zero `match plen`, zero jump table, zero bounds checks!
        let v0 = view.slots[((meta >> 8) & 3) as usize].load(Ordering::Relaxed);
        let v1 = view.slots[((meta >> 10) & 3) as usize].load(Ordering::Relaxed);
        let v2 = view.slots[((meta >> 12) & 3) as usize].load(Ordering::Relaxed);
        let v3 = view.slots[((meta >> 14) & 3) as usize].load(Ordering::Relaxed);
        out_vals[0] = PyVal::from_bits(v0);
        out_vals[1] = PyVal::from_bits(v1);
        out_vals[2] = PyVal::from_bits(v2);
        out_vals[3] = PyVal::from_bits(v3);
        let obj_bits = u64::from((v0 >> 48) == 0xFFFB)
            | (u64::from((v1 >> 48) == 0xFFFB) << 1)
            | (u64::from((v2 >> 48) == 0xFFFB) << 2)
            | (u64::from((v3 >> 48) == 0xFFFB) << 3);
        (obj_bits & ((meta >> 16) & 0x0F)) != 0
    } else {
        // Mixed slot + class-constant preload path.
        let mut obj_seen = false;
        let consts = &site.consts[way_idx];
        for (k, dst) in out_vals.iter_mut().take(plen).enumerate() {
            let desc = ((meta >> (24 + 8 * k)) & 0xFF) as u8;
            let bits = if (desc & 0x80) != 0 {
                consts[k].load(Ordering::Relaxed)
            } else {
                view.slots[(desc & 3) as usize].load(Ordering::Relaxed)
            };
            *dst = PyVal::from_bits(bits);
            obj_seen |= (bits >> 48) == 0xFFFB;
        }
        obj_seen
    };

    if arena::is_multi_threaded() {
        std::sync::atomic::fence(Ordering::Acquire);
    }
    if view.seq.load(Ordering::Relaxed) != vseq || site.seq.load(Ordering::Relaxed) != sseq {
        return -2;
    }
    if any_obj {
        if (meta & 0x80) != 0 {
            return -1;
        }
        root_preloaded_objs(out_vals, plen as u8);
    }
    i64::from((sf >> 32) as u32 as i32)
}

/// Fused 4-way PIC method dispatch + up to 4 instance/class attribute preloads in a single
/// lock-free slot lookup and zero-lazy-init L1 cache probe.
#[inline]
pub fn pic_method_attrs(
    obj: PyVal,
    name: &str,
    ic_slot: u32,
    attr_spec: &str,
    out_vals: &mut [PyVal; MAX_PRELOAD_ATTRS],
) -> i64 {
    let fast = try_pic_method_attrs_fast(
        obj,
        name.as_ptr() as usize,
        name.len(),
        ic_slot,
        attr_spec.as_ptr() as usize,
        attr_spec.len(),
        out_vals,
    );
    if fast != -2 {
        return fast;
    }
    pic_method_attrs_slow_pub(obj, name, ic_slot, attr_spec, out_vals)
}

/// Cold fallback entry for `pic_method_attrs` (called only on L1 miss / megamorphic / warmup).
#[cold]
#[inline(never)]
pub fn pic_method_attrs_slow_pub(
    obj: PyVal,
    name: &str,
    ic_slot: u32,
    attr_spec: &str,
    out_vals: &mut [PyVal; MAX_PRELOAD_ATTRS],
) -> i64 {
    if crate::frame::TRACE_ACTIVE.load(Ordering::Relaxed) {
        return -1;
    }
    let Some(oid) = obj.as_obj() else {
        return -1;
    };
    pic_method_attrs_slow(oid, name, ic_slot, attr_spec, get_type_epoch(), out_vals)
}

#[cold]
#[inline(never)]
pub(super) fn pic_method_attrs_slow(
    oid: crate::val::ObjId,
    name: &str,
    ic_slot: u32,
    attr_spec: &str,
    ep: u64,
    out_vals: &mut [PyVal; MAX_PRELOAD_ATTRS],
) -> i64 {
    let mut cached_nh = 0u64;
    let idx = if ic_slot != 0 {
        ic_slot_bucket(ic_slot)
    } else {
        cached_nh = hash_attr_name(name);
        ic_bucket(0, cached_nh)
    };
    let want_preload = !attr_spec.is_empty();
    let mut should_sync_l1 = false;

    let hit = ATTR_ICS.with(|ics| {
        let tbl = ics.borrow();
        let site = &tbl[idx];
        if !site_matches(site, name, ep, &mut cached_nh) {
            return PreloadHit::Miss;
        }
        // Pure-safe lock-free fast path (ZERO RwLock, ZERO lock cmpxchg!).
        if let Some(snap) = arena::read_fast_instance_snap(oid) {
            let sid = snap.shape_id;
            let cb = snap.class_bits;
            if site.len == PIC_MEGA {
                return PreloadHit::MegaLookup(sid, cb);
            }
            let n = usize::from(site.len).min(PIC_WAYS);
            for w in &site.ways[..n] {
                if w.shape_id == sid && w.class_bits == cb && w.kind == IC_INST_METHOD {
                    if w.fast_func_id == u32::MAX
                        || w.fast_thunk.is_none()
                        || w.fast_module_globals.is_some()
                    {
                        return PreloadHit::Miss;
                    }
                    if !want_preload {
                        should_sync_l1 = ic_slot != 0;
                        return PreloadHit::Ready(i64::from(w.fast_func_id), 0);
                    }
                    match w.preload_status {
                        PRELOAD_READY | PRELOAD_READY_SCALARS => {
                            let scalars_only = w.preload_status == PRELOAD_READY_SCALARS;
                            let plen = usize::from(w.preload_len).min(MAX_PRELOAD_ATTRS);
                            let mut all_inline = true;
                            let mut any_obj = false;
                            for (k, dst) in out_vals.iter_mut().enumerate().take(plen) {
                                let v = match w.preload_kind[k] {
                                    PRELOAD_KIND_SLOT => {
                                        let sidx = w.preload_slot[k];
                                        if sidx < snap.slot_len {
                                            PyVal::from_bits(snap.slots[sidx as usize])
                                        } else {
                                            all_inline = false;
                                            break;
                                        }
                                    }
                                    PRELOAD_KIND_CONST => w.preload_const[k],
                                    _ => return PreloadHit::Miss,
                                };
                                if v.as_obj().is_some() {
                                    if scalars_only {
                                        return PreloadHit::Miss;
                                    }
                                    any_obj = true;
                                }
                                *dst = v;
                            }
                            if all_inline {
                                should_sync_l1 = ic_slot != 0;
                                let root_cnt = if any_obj { w.preload_len } else { 0 };
                                return PreloadHit::Ready(i64::from(w.fast_func_id), root_cnt);
                            }
                        }
                        PRELOAD_UNINIT => {
                            return PreloadHit::NeedsInit(
                                sid,
                                PyVal::from_bits(cb),
                                w.fast_func_id,
                                false,
                            );
                        }
                        _ => return PreloadHit::Miss,
                    }
                    break;
                }
            }
        }
        arena::with_obj_fast(oid, |o| {
            let PyObject::Instance(inst) = o else {
                return PreloadHit::Miss;
            };
            let sid = inst.shape_id;
            let cb = inst.class.to_bits();
            if site.len == PIC_MEGA {
                return PreloadHit::MegaLookup(sid, cb);
            }
            let n = usize::from(site.len).min(PIC_WAYS);
            for w in &site.ways[..n] {
                if w.shape_id == sid && w.class_bits == cb && w.kind == IC_INST_METHOD {
                    if w.fast_func_id == u32::MAX
                        || w.fast_thunk.is_none()
                        || w.fast_module_globals.is_some()
                    {
                        return PreloadHit::Miss;
                    }
                    if !want_preload {
                        return PreloadHit::Ready(i64::from(w.fast_func_id), 0);
                    }
                    match w.preload_status {
                        PRELOAD_READY | PRELOAD_READY_SCALARS => {
                            let scalars_only = w.preload_status == PRELOAD_READY_SCALARS;
                            let plen = usize::from(w.preload_len).min(MAX_PRELOAD_ATTRS);
                            let mut any_obj = false;
                            for (k, dst) in out_vals.iter_mut().enumerate().take(plen) {
                                let v = match w.preload_kind[k] {
                                    PRELOAD_KIND_SLOT => {
                                        let Some(&sv) = inst.slots.get(w.preload_slot[k] as usize)
                                        else {
                                            return PreloadHit::Miss;
                                        };
                                        sv
                                    }
                                    PRELOAD_KIND_CONST => w.preload_const[k],
                                    _ => return PreloadHit::Miss,
                                };
                                if v.as_obj().is_some() {
                                    if scalars_only {
                                        return PreloadHit::Miss;
                                    }
                                    any_obj = true;
                                }
                                *dst = v;
                            }
                            let root_cnt = if any_obj { w.preload_len } else { 0 };
                            return PreloadHit::Ready(i64::from(w.fast_func_id), root_cnt);
                        }
                        PRELOAD_UNINIT => {
                            return PreloadHit::NeedsInit(sid, inst.class, w.fast_func_id, false);
                        }
                        _ => return PreloadHit::Miss,
                    }
                }
            }
            PreloadHit::Miss
        })
        .unwrap_or(PreloadHit::Miss)
    });

    if should_sync_l1 {
        ATTR_ICS.with(|ics| {
            let tbl = ics.borrow();
            sync_l1_from_site(ic_slot, name, attr_spec, &tbl[idx]);
        });
    }

    match hit {
        PreloadHit::Ready(fid, plen) => {
            if plen > 0 {
                root_preloaded_objs(out_vals, plen);
            }
            fid
        }
        PreloadHit::NeedsInit(sid, cls, fid, is_mega) => {
            let nh = if cached_nh != 0 {
                cached_nh
            } else {
                hash_attr_name(name)
            };
            let (status, plen, kinds, slots, consts) =
                init_way_preload(ic_slot, nh, ep, sid, cls, fid, attr_spec, is_mega);
            if !is_mega && ic_slot != 0 {
                ATTR_ICS.with(|ics| {
                    let tbl = ics.borrow();
                    sync_l1_from_site(ic_slot, name, attr_spec, &tbl[idx]);
                });
            }
            if status != PRELOAD_READY && status != PRELOAD_READY_SCALARS {
                return -1;
            }
            let scalars_only = status == PRELOAD_READY_SCALARS;
            let mut any_obj = false;
            let ok = arena::with_obj_fast(oid, |o| {
                let PyObject::Instance(inst) = o else {
                    return false;
                };
                if inst.shape_id != sid || inst.class.to_bits() != cls.to_bits() {
                    return false;
                }
                let n = usize::from(plen).min(MAX_PRELOAD_ATTRS);
                for k in 0..n {
                    let v = match kinds[k] {
                        PRELOAD_KIND_SLOT => {
                            let Some(&sv) = inst.slots.get(slots[k] as usize) else {
                                return false;
                            };
                            sv
                        }
                        PRELOAD_KIND_CONST => consts[k],
                        _ => return false,
                    };
                    if v.as_obj().is_some() {
                        if scalars_only {
                            return false;
                        }
                        any_obj = true;
                    }
                    out_vals[k] = v;
                }
                true
            })
            .unwrap_or(false);
            if ok {
                if any_obj && plen > 0 {
                    root_preloaded_objs(out_vals, plen);
                }
                i64::from(fid)
            } else {
                -1
            }
        }
        PreloadHit::MegaLookup(sid, cb) => {
            let nh = if cached_nh != 0 {
                cached_nh
            } else {
                hash_attr_name(name)
            };
            let Some(w) = lookup_mega(sid, cb, nh, ep, false).filter(|w| {
                w.kind == IC_INST_METHOD
                    && w.fast_func_id != u32::MAX
                    && w.fast_thunk.is_some()
                    && w.fast_module_globals.is_none()
            }) else {
                return -1;
            };
            if !want_preload {
                return i64::from(w.fast_func_id);
            }
            let (status, plen, kinds, slots, consts) = if w.preload_status == PRELOAD_UNINIT {
                let cls = PyVal::from_bits(cb);
                init_way_preload(ic_slot, nh, ep, sid, cls, w.fast_func_id, attr_spec, true)
            } else {
                (
                    w.preload_status,
                    w.preload_len,
                    w.preload_kind,
                    w.preload_slot,
                    w.preload_const,
                )
            };
            if status != PRELOAD_READY && status != PRELOAD_READY_SCALARS {
                return -1;
            }
            let scalars_only = status == PRELOAD_READY_SCALARS;
            let mut any_obj = false;
            let ok = arena::with_obj_fast(oid, |o| {
                let PyObject::Instance(inst) = o else {
                    return false;
                };
                if inst.shape_id != sid || inst.class.to_bits() != cb {
                    return false;
                }
                let n = usize::from(plen).min(MAX_PRELOAD_ATTRS);
                for k in 0..n {
                    let v = match kinds[k] {
                        PRELOAD_KIND_SLOT => {
                            let Some(&sv) = inst.slots.get(slots[k] as usize) else {
                                return false;
                            };
                            sv
                        }
                        PRELOAD_KIND_CONST => consts[k],
                        _ => return false,
                    };
                    if v.as_obj().is_some() {
                        if scalars_only {
                            return false;
                        }
                        any_obj = true;
                    }
                    out_vals[k] = v;
                }
                true
            })
            .unwrap_or(false);
            if ok {
                if any_obj && plen > 0 {
                    root_preloaded_objs(out_vals, plen);
                }
                i64::from(w.fast_func_id)
            } else {
                -1
            }
        }
        PreloadHit::Miss => -1,
    }
}
