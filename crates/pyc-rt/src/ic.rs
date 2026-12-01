//! Phase 13, Phase 24 & Phase 29 Free-Threaded 4-Way Polymorphic Inline Caches (`GetAttr`,
//! `SetAttr`, `CallMethod`) with Megamorphic Hash-Table Fallback (`MEGA_IC_TABLE`).
//!
//! Each compiled `GetAttr` / `SetAttr` / `CallMethod` site indexes into a lock-free thread-local
//! 4-way PIC table guarded by `(name_hash, shape_id, class_bits, TYPE_EPOCH)`. Sites seeing >4
//! distinct shapes/classes promote seamlessly to `PIC_MEGA` and probe the thread-local
//! `MEGA_IC_TABLE` keyed by `(shape_id, class_bits, name_hash, is_store)` in O(1), avoiding
//! cache thrashing on polymorphic and megamorphic OOP hierarchies. Fast paths acquire ONLY the
//! target object's per-object critical section (zero global lock!).

use std::cell::RefCell;
use std::sync::atomic::Ordering;

use crate::arena;
use crate::heap::{
    CompiledThunk, PyObject, alloc, class_lookup_arena, dec_ref, get_type_epoch, with_rt,
    with_shapes, with_thread_mut,
};
use crate::ops;
use crate::val::PyVal;

const IC_EMPTY: u8 = 0;
const IC_INST_LOAD: u8 = 1;
const IC_INST_METHOD: u8 = 2;
const IC_INST_STORE: u8 = 3;
const IC_INST_TRANSITION: u8 = 4;
const IC_CLASS_CONST: u8 = 5;

/// Maximum instance/class attributes preloaded alongside a 4-way PIC method dispatch.
pub const MAX_PRELOAD_ATTRS: usize = 4;
const PRELOAD_UNINIT: u8 = 0;
const PRELOAD_READY: u8 = 1;
const PRELOAD_INELIGIBLE: u8 = 2;
const PRELOAD_READY_SCALARS: u8 = 3;
const PRELOAD_KIND_NONE: u8 = 0;
const PRELOAD_KIND_SLOT: u8 = 1;
const PRELOAD_KIND_CONST: u8 = 2;

/// Number of inline polymorphic ways stored directly per call site before promoting to `MEGA_IC_TABLE`.
const PIC_WAYS: usize = 4;
/// Sentinel `PicSite::len` indicating this call site has transitioned to the megamorphic cache.
const PIC_MEGA: u8 = 5;

const IC_TABLE_SIZE: usize = 512;
const IC_TABLE_MASK: usize = IC_TABLE_SIZE - 1;

const MEGA_TABLE_SIZE: usize = 512;
const MEGA_TABLE_MASK: usize = MEGA_TABLE_SIZE - 1;

const FAST_METHOD_MAX_ARGS: usize = 8;

#[derive(Copy, Clone)]
struct PicWay {
    kind: u8,
    fast_arity: u8,
    preload_status: u8,
    preload_len: u8,
    shape_id: u32,
    to_shape_id: u32,
    slot_index: u32,
    fast_func_id: u32,
    class_bits: u64,
    cached_method: PyVal,
    fast_thunk: Option<CompiledThunk>,
    fast_module_globals: Option<PyVal>,
    fast_defining_class: Option<PyVal>,
    preload_kind: [u8; MAX_PRELOAD_ATTRS],
    preload_slot: [u32; MAX_PRELOAD_ATTRS],
    preload_const: [PyVal; MAX_PRELOAD_ATTRS],
}

impl Default for PicWay {
    fn default() -> Self {
        Self {
            kind: IC_EMPTY,
            fast_arity: 0,
            preload_status: PRELOAD_UNINIT,
            preload_len: 0,
            shape_id: 0,
            to_shape_id: 0,
            slot_index: 0,
            fast_func_id: u32::MAX,
            class_bits: 0,
            cached_method: PyVal::NONE,
            fast_thunk: None,
            fast_module_globals: None,
            fast_defining_class: None,
            preload_kind: [PRELOAD_KIND_NONE; MAX_PRELOAD_ATTRS],
            preload_slot: [0; MAX_PRELOAD_ATTRS],
            preload_const: [PyVal::NONE; MAX_PRELOAD_ATTRS],
        }
    }
}

#[derive(Copy, Clone, Default)]
struct PicSite {
    name_ptr: usize,
    name_len: usize,
    name_hash: u64,
    type_epoch: u64,
    len: u8,
    ways: [PicWay; PIC_WAYS],
}

#[derive(Copy, Clone, Default)]
struct MegaEntry {
    name_hash: u64,
    type_epoch: u64,
    is_store: bool,
    way: PicWay,
}

const L1_PRELOAD_SIZE: usize = 64;
const L1_PRELOAD_MASK: usize = L1_PRELOAD_SIZE - 1;
const L1_WAY_BUCKETS: usize = 16;
const L1_WAY_MASK: usize = L1_WAY_BUCKETS - 1;

#[inline(always)]
fn l1_site_idx(ic_slot: u32) -> usize {
    (ic_slot as usize) & L1_PRELOAD_MASK
}

#[inline(always)]
fn l1_way_bucket(shape_id: u32) -> usize {
    ((shape_id.wrapping_mul(0x9E37_79B9)) >> 28) as usize & L1_WAY_MASK
}

#[repr(C, align(32))]
struct AtomicFastPreloadWay {
    /// Low 32 bits = `shape_id`, high 32 bits = `func_id as u32`.
    shape_and_fid: std::sync::atomic::AtomicU64,
    class_bits: std::sync::atomic::AtomicU64,
    /// Packed preload descriptor:
    /// - bits `0..3`: `plen` (`0..=4`)
    /// - bit `3`: `fast_slots_only` (100% direct instance slots `< 4`)
    /// - bits `4..7`: `min_slot_len` (`0..=4`)
    /// - bit `7`: `scalars_only`
    /// - bits `8..16`: when `fast_slots_only`, 4 packed 2-bit slot indices `(s0 | s1<<2 | s2<<4 | s3<<6)`
    /// - bits `16..20`: `valid_mask = (1 << plen) - 1`
    /// - bits `24..56`: when `!fast_slots_only`, 4 bytes `(0..3 for slot, 0x80 for const)`
    meta: std::sync::atomic::AtomicU64,
}

impl AtomicFastPreloadWay {
    const fn empty() -> Self {
        Self {
            shape_and_fid: std::sync::atomic::AtomicU64::new(0),
            class_bits: std::sync::atomic::AtomicU64::new(0),
            meta: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

#[repr(C, align(1024))]
struct AtomicFastPreloadSite {
    /// Even & `>= 2` = published valid snapshot; odd = writer updating; `0` = empty.
    seq: std::sync::atomic::AtomicU32,
    ic_slot: std::sync::atomic::AtomicU32,
    type_epoch: std::sync::atomic::AtomicU64,
    name_ptr: std::sync::atomic::AtomicUsize,
    name_len: std::sync::atomic::AtomicUsize,
    spec_ptr: std::sync::atomic::AtomicUsize,
    spec_len: std::sync::atomic::AtomicUsize,
    ways: [AtomicFastPreloadWay; L1_WAY_BUCKETS],
    /// Cold constant values for any `!fast_slots_only` ways (kept off the hot `ways` cache lines).
    consts: [[std::sync::atomic::AtomicU64; MAX_PRELOAD_ATTRS]; L1_WAY_BUCKETS],
}

impl AtomicFastPreloadSite {
    const fn empty() -> Self {
        Self {
            seq: std::sync::atomic::AtomicU32::new(0),
            ic_slot: std::sync::atomic::AtomicU32::new(0),
            type_epoch: std::sync::atomic::AtomicU64::new(u64::MAX),
            name_ptr: std::sync::atomic::AtomicUsize::new(0),
            name_len: std::sync::atomic::AtomicUsize::new(0),
            spec_ptr: std::sync::atomic::AtomicUsize::new(0),
            spec_len: std::sync::atomic::AtomicUsize::new(0),
            ways: [const { AtomicFastPreloadWay::empty() }; L1_WAY_BUCKETS],
            consts: [const {
                [
                    std::sync::atomic::AtomicU64::new(0),
                    std::sync::atomic::AtomicU64::new(0),
                    std::sync::atomic::AtomicU64::new(0),
                    std::sync::atomic::AtomicU64::new(0),
                ]
            }; L1_WAY_BUCKETS],
        }
    }
}

type PackedL1Way = (u64, u64, u64, [u64; MAX_PRELOAD_ATTRS]);

/// Pure-safe lock-free power-of-2 global L1 4-way PIC cache (zero TLS, zero locks, O(1) direct hash).
static FAST_PRELOAD_GLOBAL: [AtomicFastPreloadSite; L1_PRELOAD_SIZE] =
    [const { AtomicFastPreloadSite::empty() }; L1_PRELOAD_SIZE];
static L1_WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    static ATTR_ICS: RefCell<Box<[PicSite]>> =
        RefCell::new(vec![PicSite::default(); IC_TABLE_SIZE].into_boxed_slice());
    static MEGA_IC_TABLE: RefCell<Box<[MegaEntry]>> =
        RefCell::new(vec![MegaEntry::default(); MEGA_TABLE_SIZE].into_boxed_slice());
}

#[cold]
#[inline(never)]
fn invalidate_l1(ic_slot: u32) {
    if ic_slot == 0 {
        return;
    }
    let site = &FAST_PRELOAD_GLOBAL[l1_site_idx(ic_slot)];
    if site.ic_slot.load(Ordering::Relaxed) != ic_slot {
        return;
    }
    let _guard = L1_WRITE_LOCK.lock();
    if site.ic_slot.load(Ordering::Relaxed) == ic_slot {
        let cur = site.seq.load(Ordering::Relaxed);
        let odd = cur.wrapping_add(1) | 1;
        site.seq.store(odd, Ordering::Release);
        site.ic_slot.store(0, Ordering::Relaxed);
        site.type_epoch.store(u64::MAX, Ordering::Relaxed);
        site.seq.store(0, Ordering::Release);
    }
}

#[cold]
#[inline(never)]
fn sync_l1_from_site(ic_slot: u32, name: &str, attr_spec: &str, site: &PicSite) {
    if ic_slot == 0 || site.len == 0 || site.len == PIC_MEGA {
        invalidate_l1(ic_slot);
        return;
    }
    let want_preload = !attr_spec.is_empty();
    let n = usize::from(site.len).min(PIC_WAYS);
    let mut table: [Option<PackedL1Way>; L1_WAY_BUCKETS] = [None; L1_WAY_BUCKETS];
    let mut inserted = 0usize;

    for w in &site.ways[..n] {
        if w.kind != IC_INST_METHOD
            || w.fast_func_id == u32::MAX
            || w.fast_thunk.is_none()
            || w.fast_module_globals.is_some()
        {
            continue;
        }
        let Ok(fid_i32) = i32::try_from(w.fast_func_id) else {
            continue;
        };
        let mut consts = [0u64; MAX_PRELOAD_ATTRS];
        let meta = if want_preload {
            if w.preload_status != PRELOAD_READY && w.preload_status != PRELOAD_READY_SCALARS {
                continue;
            }
            let plen = usize::from(w.preload_len).min(MAX_PRELOAD_ATTRS);
            let mut fits_fast_snap = true;
            let mut all_slots = true;
            let mut min_slot_len = 0u64;
            let mut packed_2bit = 0u64;
            let mut mixed_bytes = 0u64;
            for (k, c_dst) in consts.iter_mut().enumerate().take(plen) {
                match w.preload_kind[k] {
                    PRELOAD_KIND_SLOT => {
                        if w.preload_slot[k] >= 4 {
                            fits_fast_snap = false;
                            break;
                        }
                        let sidx = u64::from(w.preload_slot[k]);
                        packed_2bit |= (sidx & 3) << (2 * k);
                        mixed_bytes |= sidx << (8 * k);
                        min_slot_len = min_slot_len.max(sidx + 1);
                    }
                    PRELOAD_KIND_CONST => {
                        all_slots = false;
                        mixed_bytes |= 0x80u64 << (8 * k);
                        *c_dst = w.preload_const[k].to_bits();
                    }
                    _ => {
                        fits_fast_snap = false;
                        break;
                    }
                }
            }
            if !fits_fast_snap {
                continue;
            }
            let valid_mask = (1u64 << plen) - 1;
            let flags = (plen as u64)
                | if all_slots { 0x08 } else { 0 }
                | ((min_slot_len & 0x07) << 4)
                | if w.preload_status == PRELOAD_READY_SCALARS {
                    0x80
                } else {
                    0
                };
            flags | (packed_2bit << 8) | (valid_mask << 16) | (mixed_bytes << 24)
        } else {
            // `plen = 0`, `all_slots = true`, `min_slot_len = 0`, `valid_mask = 0`
            0x08
        };
        let sf = u64::from(w.shape_id) | (u64::from(fid_i32 as u32) << 32);
        let h0 = l1_way_bucket(w.shape_id);
        let h1 = (h0 + 1) & L1_WAY_MASK;
        if table[h0].is_none() {
            table[h0] = Some((sf, w.class_bits, meta, consts));
            inserted += 1;
        } else if table[h1].is_none() {
            table[h1] = Some((sf, w.class_bits, meta, consts));
            inserted += 1;
        }
    }

    let dst = &FAST_PRELOAD_GLOBAL[l1_site_idx(ic_slot)];
    let _guard = L1_WRITE_LOCK.lock();
    let cur = dst.seq.load(Ordering::Relaxed);
    let odd = cur.wrapping_add(1) | 1;
    dst.seq.store(odd, Ordering::Release);
    if inserted == 0 {
        if dst.ic_slot.load(Ordering::Relaxed) == ic_slot {
            dst.ic_slot.store(0, Ordering::Relaxed);
            dst.type_epoch.store(u64::MAX, Ordering::Relaxed);
            dst.seq.store(0, Ordering::Release);
        } else {
            let even = odd.wrapping_add(1);
            dst.seq
                .store(if even < 2 { 2 } else { even }, Ordering::Release);
        }
        return;
    }
    dst.ic_slot.store(ic_slot, Ordering::Relaxed);
    dst.type_epoch.store(site.type_epoch, Ordering::Relaxed);
    dst.name_ptr
        .store(name.as_ptr() as usize, Ordering::Relaxed);
    dst.name_len.store(name.len(), Ordering::Relaxed);
    dst.spec_ptr
        .store(attr_spec.as_ptr() as usize, Ordering::Relaxed);
    dst.spec_len.store(attr_spec.len(), Ordering::Relaxed);
    for (b, slot_opt) in table.iter().enumerate() {
        let dw = &dst.ways[b];
        if let Some((sf, cb, meta, consts)) = slot_opt {
            dw.shape_and_fid.store(*sf, Ordering::Relaxed);
            dw.class_bits.store(*cb, Ordering::Relaxed);
            dw.meta.store(*meta, Ordering::Relaxed);
            for (j, &c) in consts.iter().enumerate() {
                dst.consts[b][j].store(c, Ordering::Relaxed);
            }
        } else {
            dw.shape_and_fid.store(0, Ordering::Relaxed);
            dw.class_bits.store(0, Ordering::Relaxed);
            dw.meta.store(0, Ordering::Relaxed);
        }
    }
    let even = odd.wrapping_add(1);
    dst.seq
        .store(if even < 2 { 2 } else { even }, Ordering::Release);
}

#[inline]
fn hash_attr_name(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^ ((name.len() as u64) << 48)
}

#[inline]
fn ic_slot_bucket(slot: u32) -> usize {
    // Knuth multiplicative hash spreads sequential GetAttr/SetAttr slots and high-bit explicit
    // compiled PIC slots uniformly across all 4096 buckets with zero aliasing.
    ((slot.wrapping_mul(0x9E37_79B9) >> 20) as usize) & IC_TABLE_MASK
}

#[inline]
fn ic_bucket(slot: u32, name_hash: u64) -> usize {
    if slot != 0 {
        ic_slot_bucket(slot)
    } else {
        let mixed = (name_hash as u32) ^ ((name_hash >> 32) as u32);
        (mixed as usize) & IC_TABLE_MASK
    }
}

#[inline]
fn site_matches(site: &PicSite, name: &str, ep: u64, cached_hash: &mut u64) -> bool {
    if site.type_epoch != ep || site.len == 0 {
        return false;
    }
    if site.name_ptr == name.as_ptr() as usize && site.name_len == name.len() {
        return true;
    }
    let nh = if *cached_hash != 0 {
        *cached_hash
    } else {
        let h = hash_attr_name(name);
        *cached_hash = h;
        h
    };
    site.name_hash == nh
}

#[inline]
fn mega_bucket(shape_id: u32, class_bits: u64, name_hash: u64, is_store: bool) -> usize {
    let mut h = class_bits ^ name_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= u64::from(shape_id).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    if is_store {
        h ^= 0x517C_C1B7_2722_0A95;
    }
    ((h ^ (h >> 32)) as usize) & MEGA_TABLE_MASK
}

#[inline]
fn insert_mega(name_hash: u64, type_epoch: u64, is_store: bool, way: PicWay) {
    let idx = mega_bucket(way.shape_id, way.class_bits, name_hash, is_store);
    MEGA_IC_TABLE.with(|tbl| {
        tbl.borrow_mut()[idx] = MegaEntry {
            name_hash,
            type_epoch,
            is_store,
            way,
        };
    });
}

#[inline]
fn lookup_mega(
    shape_id: u32,
    class_bits: u64,
    name_hash: u64,
    type_epoch: u64,
    is_store: bool,
) -> Option<PicWay> {
    let idx = mega_bucket(shape_id, class_bits, name_hash, is_store);
    MEGA_IC_TABLE.with(|tbl| {
        let e = tbl.borrow()[idx];
        if e.way.kind != IC_EMPTY
            && e.type_epoch == type_epoch
            && e.name_hash == name_hash
            && e.is_store == is_store
            && e.way.shape_id == shape_id
            && e.way.class_bits == class_bits
        {
            Some(e.way)
        } else {
            None
        }
    })
}

/// Inserts `way` into the 4-way PIC for `(slot, name)`, promoting to `PIC_MEGA` and
/// migrating all existing ways into `MEGA_IC_TABLE` once a 5th distinct `(shape_id, class_bits)` arrives.
fn record_pic_way(
    slot: u32,
    name: &str,
    name_hash: u64,
    type_epoch: u64,
    is_store: bool,
    way: PicWay,
) {
    let idx = ic_bucket(slot, name_hash);
    let ptr = name.as_ptr() as usize;
    let nlen = name.len();
    invalidate_l1(slot);
    ATTR_ICS.with(|ics| {
        let mut table = ics.borrow_mut();
        let site = &mut table[idx];
        if site.name_hash != name_hash || site.type_epoch != type_epoch {
            site.name_ptr = ptr;
            site.name_len = nlen;
            site.name_hash = name_hash;
            site.type_epoch = type_epoch;
            site.len = 1;
            site.ways[0] = way;
            return;
        }
        site.name_ptr = ptr;
        site.name_len = nlen;
        if site.len == PIC_MEGA {
            insert_mega(name_hash, type_epoch, is_store, way);
            return;
        }
        let n = usize::from(site.len).min(PIC_WAYS);
        for existing in &mut site.ways[..n] {
            if existing.shape_id == way.shape_id && existing.class_bits == way.class_bits {
                *existing = way;
                return;
            }
        }
        if n < PIC_WAYS {
            site.ways[n] = way;
            site.len = (n + 1) as u8;
        } else {
            // Promote site to megamorphic and migrate all 4 inline ways + new entry.
            for &old_way in &site.ways {
                insert_mega(name_hash, type_epoch, is_store, old_way);
            }
            insert_mega(name_hash, type_epoch, is_store, way);
            site.len = PIC_MEGA;
        }
    });
}

/// Checks whether a class has any custom `__getattribute__`, `__getattr__`, or data descriptor for `name`
/// that would make a direct shape-slot fast path unsound (zero global lock).
fn is_direct_slot_safe(class_val: PyVal, name: &str) -> bool {
    if class_lookup_arena(class_val, "__getattribute__").is_some() {
        return false;
    }
    if let Some(cls_attr) = class_lookup_arena(class_val, name)
        && let Some(aid) = cls_attr.as_obj()
    {
        let desc_cls = arena::with_obj(aid, |obj| match obj {
            PyObject::Property { .. } => Some(None),
            PyObject::Instance(dinst) => Some(Some(dinst.class)),
            _ => None,
        })
        .flatten();
        match desc_cls {
            Some(None) => return false,
            Some(Some(dcls))
                if class_lookup_arena(dcls, "__set__").is_some()
                    || class_lookup_arena(dcls, "__delete__").is_some() =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

/// Returns `true` iff `val` is a plain non-descriptor value that can be returned verbatim as a
/// class attribute constant (no `__get__` binding protocol).
#[inline]
fn is_non_descriptor_class_attr(val: PyVal) -> bool {
    let Some(aid) = val.as_obj() else {
        return true;
    };
    arena::with_obj_fast(aid, |o| {
        matches!(
            o,
            PyObject::BigInt(_)
                | PyObject::Complex(_, _)
                | PyObject::Str(_)
                | PyObject::Bytes(_)
                | PyObject::Tuple(_)
                | PyObject::List(_)
                | PyObject::Dict(_)
                | PyObject::Set(_)
                | PyObject::Range { .. }
                | PyObject::Slice { .. }
                | PyObject::NotImplemented
        )
    })
    .unwrap_or(false)
}

/// Extracts fast direct-call metadata for a plain positional compiled method (`PyObject::Func`),
/// enabling zero-`BoundMethod`, zero-global-lock polymorphic method invocation via `call_method_ic`.
fn extract_fast_method_meta(
    func_val: PyVal,
) -> (Option<CompiledThunk>, u32, u8, Option<PyVal>, Option<PyVal>) {
    let Some(fid) = func_val.as_obj() else {
        return (None, u32::MAX, 0, None, None);
    };
    let meta = arena::with_obj_fast(fid, |o| match o {
        PyObject::Func(f)
            if f.captures.is_empty()
                && f.defaults.is_empty()
                && f.kw_defaults.is_empty()
                && !f.has_vararg
                && !f.has_kwarg
                && f.kwonly_count == 0
                && f.param_names.len() <= FAST_METHOD_MAX_ARGS =>
        {
            Some((
                f.func_id,
                f.param_names.len() as u8,
                f.module_globals,
                f.defining_class,
            ))
        }
        _ => None,
    })
    .flatten();
    let Some((func_id, arity, mod_globals, def_cls)) = meta else {
        return (None, u32::MAX, 0, None, None);
    };
    let thunk = with_rt(|rt| rt.thunks.get(&func_id).copied());
    (thunk, func_id, arity, mod_globals, def_cls)
}

#[derive(Copy, Clone)]
enum GetHit {
    Val(PyVal),
    Method(PicWay),
    MegaLookup(u32, u64),
    Miss,
}

/// 4-way polymorphic shape-guarded `GetAttr` inline cache with megamorphic fallback (zero global lock on hit!).
pub fn getattr_ic(obj: PyVal, name: &str, ic_slot: u32) -> PyVal {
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
                    if w.shape_id == sid && w.class_bits == cb {
                        if w.kind == IC_INST_LOAD && w.slot_index < snap.slot_len {
                            return GetHit::Val(PyVal::from_bits(
                                snap.slots[w.slot_index as usize],
                            ));
                        }
                        if w.kind == IC_CLASS_CONST {
                            return GetHit::Val(w.cached_method);
                        }
                        if w.kind == IC_INST_METHOD {
                            return GetHit::Method(*w);
                        }
                    }
                }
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
                    if w.shape_id == sid && w.class_bits == cb {
                        if w.kind == IC_INST_LOAD
                            && let Some(&val) = inst.slots.get(w.slot_index as usize)
                        {
                            return GetHit::Val(val);
                        }
                        if w.kind == IC_CLASS_CONST {
                            return GetHit::Val(w.cached_method);
                        }
                        if w.kind == IC_INST_METHOD {
                            return GetHit::Method(*w);
                        }
                    }
                }
                GetHit::Miss
            })
            .unwrap_or(GetHit::Miss)
        });

        match hit {
            GetHit::Val(val) => return val,
            GetHit::Method(w) => {
                return alloc(PyObject::BoundMethod {
                    receiver: obj,
                    func: w.cached_method,
                });
            }
            GetHit::MegaLookup(sid, cb) => {
                let nh = if cached_nh != 0 {
                    cached_nh
                } else {
                    let h = hash_attr_name(name);
                    cached_nh = h;
                    h
                };
                if let Some(w) = lookup_mega(sid, cb, nh, ep, false) {
                    if w.kind == IC_INST_LOAD {
                        let val = arena::with_obj_fast(oid, |o| match o {
                            PyObject::Instance(inst)
                                if inst.shape_id == sid && inst.class.to_bits() == cb =>
                            {
                                inst.slots.get(w.slot_index as usize).copied()
                            }
                            _ => None,
                        })
                        .flatten();
                        if let Some(v) = val {
                            return v;
                        }
                    } else if w.kind == IC_CLASS_CONST {
                        return w.cached_method;
                    } else if w.kind == IC_INST_METHOD {
                        return alloc(PyObject::BoundMethod {
                            receiver: obj,
                            func: w.cached_method,
                        });
                    }
                }
            }
            GetHit::Miss => {}
        }
    }

    // Slow path: full Python descriptor / MRO / `__getattr__` resolution, then populate PIC/mega if safe!
    let res = ops::py_getattr(obj, name);
    if !ops::has_exc()
        && let Some(oid) = obj.as_obj()
    {
        let nh = if cached_nh != 0 {
            cached_nh
        } else {
            hash_attr_name(name)
        };
        populate_get_ic(oid, name, ic_slot, nh, ep);
    }
    res
}

fn populate_get_ic(oid: crate::val::ObjId, name: &str, ic_slot: u32, nh: u64, ep: u64) {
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
enum PreloadHit {
    Ready(i64, u8),
    NeedsInit(u32, PyVal, u32, bool),
    MegaLookup(u32, u64),
    Miss,
}

/// Parses `"fid1:a,b;fid2:a,b,scale"` and returns the comma-separated attribute list for `target_fid`.
fn find_preload_attrs_for_fid(attr_spec: &str, target_fid: u32) -> Option<&str> {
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
fn init_way_preload(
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
fn root_preloaded_objs(out_vals: &[PyVal; MAX_PRELOAD_ATTRS], count: u8) {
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
fn pic_method_attrs_slow(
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
enum SetHit {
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
