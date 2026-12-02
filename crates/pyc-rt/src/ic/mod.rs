//! Phase 13, Phase 24 & Phase 29 Free-Threaded 4-Way Polymorphic Inline Caches (`GetAttr`,
//! `SetAttr`, `CallMethod`) with Megamorphic Hash-Table Fallback (`MEGA_IC_TABLE`).
//!
//! Each compiled `GetAttr` / `SetAttr` / `CallMethod` site indexes into a lock-free thread-local
//! 4-way PIC table guarded by `(name_hash, shape_id, class_bits, TYPE_EPOCH)`. Sites seeing >4
//! distinct shapes/classes promote seamlessly to `PIC_MEGA` and probe the thread-local
//! `MEGA_IC_TABLE` keyed by `(shape_id, class_bits, name_hash, is_store)` in O(1), avoiding
//! cache thrashing on polymorphic and megamorphic OOP hierarchies. Fast paths acquire ONLY the
//! target object's per-object critical section (zero global lock!).

mod dispatch;
mod pic;

#[allow(unused_imports)]
use crate::arena;
#[allow(unused_imports)]
use crate::heap::{
    CompiledThunk, PyObject, alloc, class_lookup_arena, dec_ref, get_type_epoch, with_rt,
    with_shapes, with_thread_mut,
};
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::val::PyVal;
#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;

#[allow(unused_imports)]
use self::dispatch::SetHit;
pub use self::dispatch::{call_method_ic, setattr_ic};
#[allow(unused_imports)]
use self::pic::{
    PreloadHit, find_preload_attrs_for_fid, init_way_preload, pic_method_attrs_slow,
    populate_get_ic, root_preloaded_objs,
};
pub use self::pic::{
    pic_method_attrs, pic_method_attrs_slow_pub, pic_method_func_id, try_pic_method_attrs_fast,
};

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
    pub(super) kind: u8,
    pub(super) fast_arity: u8,
    pub(super) preload_status: u8,
    pub(super) preload_len: u8,
    pub(super) shape_id: u32,
    pub(super) to_shape_id: u32,
    pub(super) slot_index: u32,
    pub(super) fast_func_id: u32,
    pub(super) class_bits: u64,
    pub(super) cached_method: PyVal,
    pub(super) fast_thunk: Option<CompiledThunk>,
    pub(super) fast_module_globals: Option<PyVal>,
    pub(super) fast_defining_class: Option<PyVal>,
    pub(super) preload_kind: [u8; MAX_PRELOAD_ATTRS],
    pub(super) preload_slot: [u32; MAX_PRELOAD_ATTRS],
    pub(super) preload_const: [PyVal; MAX_PRELOAD_ATTRS],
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
    pub(super) name_ptr: usize,
    pub(super) name_len: usize,
    pub(super) name_hash: u64,
    pub(super) type_epoch: u64,
    pub(super) len: u8,
    pub(super) ways: [PicWay; PIC_WAYS],
}

#[derive(Copy, Clone, Default)]
struct MegaEntry {
    pub(super) name_hash: u64,
    pub(super) type_epoch: u64,
    pub(super) is_store: bool,
    pub(super) way: PicWay,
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
    pub(super) shape_and_fid: std::sync::atomic::AtomicU64,
    pub(super) class_bits: std::sync::atomic::AtomicU64,
    /// Packed preload descriptor:
    /// - bits `0..3`: `plen` (`0..=4`)
    /// - bit `3`: `fast_slots_only` (100% direct instance slots `< 4`)
    /// - bits `4..7`: `min_slot_len` (`0..=4`)
    /// - bit `7`: `scalars_only`
    /// - bits `8..16`: when `fast_slots_only`, 4 packed 2-bit slot indices `(s0 | s1<<2 | s2<<4 | s3<<6)`
    /// - bits `16..20`: `valid_mask = (1 << plen) - 1`
    /// - bits `24..56`: when `!fast_slots_only`, 4 bytes `(0..3 for slot, 0x80 for const)`
    pub(super) meta: std::sync::atomic::AtomicU64,
}

impl AtomicFastPreloadWay {
    pub(super) const fn empty() -> Self {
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
    pub(super) seq: std::sync::atomic::AtomicU32,
    pub(super) ic_slot: std::sync::atomic::AtomicU32,
    pub(super) type_epoch: std::sync::atomic::AtomicU64,
    pub(super) name_ptr: std::sync::atomic::AtomicUsize,
    pub(super) name_len: std::sync::atomic::AtomicUsize,
    pub(super) spec_ptr: std::sync::atomic::AtomicUsize,
    pub(super) spec_len: std::sync::atomic::AtomicUsize,
    pub(super) ways: [AtomicFastPreloadWay; L1_WAY_BUCKETS],
    /// Cold constant values for any `!fast_slots_only` ways (kept off the hot `ways` cache lines).
    pub(super) consts: [[std::sync::atomic::AtomicU64; MAX_PRELOAD_ATTRS]; L1_WAY_BUCKETS],
}

impl AtomicFastPreloadSite {
    pub(super) const fn empty() -> Self {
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
