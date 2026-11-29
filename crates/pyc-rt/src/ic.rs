//! Phase 13 & Phase 24 Free-Threaded Monomorphic Inline Caches (`GetAttr`, `SetAttr`).
//!
//! Each compiled `GetAttr` / `SetAttr` site gets a compact `ic_slot: u32` indexing into a
//! lock-free thread-local IC table guarded by `(name_hash, shape_id, class_bits, TYPE_EPOCH)`.
//! Fast paths acquire ONLY the target object's per-object critical section (zero global lock!).

use std::cell::RefCell;

use crate::arena;
use crate::heap::{PyObject, alloc, class_lookup_arena, dec_ref, get_type_epoch, with_shapes};
use crate::ops;
use crate::val::PyVal;

const IC_EMPTY: u8 = 0;
const IC_INST_LOAD: u8 = 1;
const IC_INST_METHOD: u8 = 2;
const IC_INST_STORE: u8 = 3;
const IC_INST_TRANSITION: u8 = 4;

#[derive(Copy, Clone, Debug)]
struct AttrIc {
    kind: u8,
    shape_id: u32,
    to_shape_id: u32,
    slot_index: u32,
    type_epoch: u64,
    class_bits: u64,
    name_hash: u64,
    cached_method: PyVal,
}

impl Default for AttrIc {
    fn default() -> Self {
        Self {
            kind: IC_EMPTY,
            shape_id: 0,
            to_shape_id: 0,
            slot_index: 0,
            type_epoch: 0,
            class_bits: 0,
            name_hash: 0,
            cached_method: PyVal::NONE,
        }
    }
}

const IC_TABLE_SIZE: usize = 4096;
const IC_TABLE_MASK: usize = IC_TABLE_SIZE - 1;

thread_local! {
    static ATTR_ICS: RefCell<Box<[AttrIc; IC_TABLE_SIZE]>> =
        RefCell::new(Box::new([AttrIc::default(); IC_TABLE_SIZE]));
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
fn ic_bucket(slot: u32, name_hash: u64) -> usize {
    let mixed = slot.wrapping_mul(0x9E37_79B9) ^ (name_hash as u32) ^ ((name_hash >> 32) as u32);
    (mixed as usize) & IC_TABLE_MASK
}

#[inline]
fn get_ic(slot: u32, name_hash: u64) -> AttrIc {
    let idx = ic_bucket(slot, name_hash);
    ATTR_ICS.with(|ics| ics.borrow()[idx])
}

#[inline]
fn set_ic(slot: u32, name_hash: u64, entry: AttrIc) {
    let idx = ic_bucket(slot, name_hash);
    ATTR_ICS.with(|ics| {
        ics.borrow_mut()[idx] = entry;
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

/// Monomorphic shape-guarded `GetAttr` inline cache (zero global lock on hit!).
pub fn getattr_ic(obj: PyVal, name: &str, ic_slot: u32) -> PyVal {
    let ep = get_type_epoch();
    let nh = hash_attr_name(name);
    let ic = get_ic(ic_slot, nh);

    if let Some(oid) = obj.as_obj()
        && ic.name_hash == nh
        && ic.type_epoch == ep
    {
        // 1. Monomorphic data-slot fast path: single per-object read + direct Vec index!
        if ic.kind == IC_INST_LOAD {
            let hit = arena::with_obj(oid, |o| {
                if let PyObject::Instance(inst) = o
                    && inst.shape_id == ic.shape_id
                    && inst.class.to_bits() == ic.class_bits
                    && let Some(&val) = inst.slots.get(ic.slot_index as usize)
                {
                    return Some(val);
                }
                None
            })
            .flatten();
            if let Some(val) = hit {
                return val;
            }
        }

        // 2. Monomorphic method-binding fast path: skip MRO walk + allocate in thread's home shard!
        if ic.kind == IC_INST_METHOD {
            let matched = arena::with_obj(oid, |o| {
                matches!(
                    o,
                    PyObject::Instance(inst)
                        if inst.shape_id == ic.shape_id && inst.class.to_bits() == ic.class_bits
                )
            })
            .unwrap_or(false);
            if matched {
                return alloc(PyObject::BoundMethod {
                    receiver: obj,
                    func: ic.cached_method,
                });
            }
        }
    }

    // Slow path: full Python descriptor / MRO / `__getattr__` resolution, then populate IC if safe!
    let res = ops::py_getattr(obj, name);
    if !ops::has_exc()
        && let Some(oid) = obj.as_obj()
    {
        let inst_info = arena::with_obj(oid, |o| match o {
            PyObject::Instance(inst) => Some((inst.shape_id, inst.class)),
            _ => None,
        })
        .flatten();
        if let Some((shape_id, cls)) = inst_info
            && is_direct_slot_safe(cls, name)
        {
            if let Some(slot_idx) = with_shapes(|s| s.lookup(shape_id, name)) {
                set_ic(
                    ic_slot,
                    nh,
                    AttrIc {
                        kind: IC_INST_LOAD,
                        shape_id,
                        to_shape_id: 0,
                        slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                        type_epoch: ep,
                        class_bits: cls.to_bits(),
                        name_hash: nh,
                        cached_method: PyVal::NONE,
                    },
                );
            } else if let Some(cls_attr) = class_lookup_arena(cls, name)
                && cls_attr.as_obj().is_some_and(|aid| {
                    arena::with_obj(aid, |o| matches!(o, PyObject::Func(_))).unwrap_or(false)
                })
            {
                set_ic(
                    ic_slot,
                    nh,
                    AttrIc {
                        kind: IC_INST_METHOD,
                        shape_id,
                        to_shape_id: 0,
                        slot_index: 0,
                        type_epoch: ep,
                        class_bits: cls.to_bits(),
                        name_hash: nh,
                        cached_method: cls_attr,
                    },
                );
            }
        }
    }
    res
}

/// Monomorphic shape-guarded `SetAttr` inline cache (in-place overwrite & shape transition; zero global lock!).
pub fn setattr_ic(obj: PyVal, name: &str, val: PyVal, ic_slot: u32) {
    let ep = get_type_epoch();
    let nh = hash_attr_name(name);
    let ic = get_ic(ic_slot, nh);

    if let Some(oid) = obj.as_obj()
        && ic.name_hash == nh
        && ic.type_epoch == ep
    {
        if ic.kind == IC_INST_STORE {
            let hit = arena::with_obj_mut(oid, |o| {
                if let PyObject::Instance(inst) = o
                    && inst.shape_id == ic.shape_id
                    && inst.class.to_bits() == ic.class_bits
                    && (ic.slot_index as usize) < inst.slots.len()
                {
                    arena::inc_ref_val(val);
                    let old = std::mem::replace(&mut inst.slots[ic.slot_index as usize], val);
                    return Some(old);
                }
                None
            })
            .flatten();
            if let Some(old) = hit {
                dec_ref(old);
                return;
            }
        } else if ic.kind == IC_INST_TRANSITION {
            let hit = arena::with_obj_mut(oid, |o| {
                if let PyObject::Instance(inst) = o
                    && inst.shape_id == ic.shape_id
                    && inst.class.to_bits() == ic.class_bits
                    && inst.slots.len() == ic.slot_index as usize
                {
                    arena::inc_ref_val(val);
                    inst.shape_id = ic.to_shape_id;
                    inst.slots.push(val);
                    return true;
                }
                false
            })
            .unwrap_or(false);
            if hit {
                return;
            }
        }
    }

    // Slow path: record pre-store shape, run full `py_setattr`, and populate IC if safe!
    let pre = obj.as_obj().and_then(|oid| {
        arena::with_obj(oid, |o| match o {
            PyObject::Instance(inst) => Some((inst.shape_id, inst.class.to_bits())),
            _ => None,
        })
        .flatten()
    });

    ops::py_setattr(obj, name, val);

    if !ops::has_exc()
        && let (Some(oid), Some((from_shape, cls_bits))) = (obj.as_obj(), pre)
    {
        let post = arena::with_obj(oid, |o| match o {
            PyObject::Instance(inst) => Some((inst.shape_id, inst.class, inst.slots.len())),
            _ => None,
        })
        .flatten();
        if let Some((cur_shape, cls, slots_len)) = post
            && cls.to_bits() == cls_bits
            && is_direct_slot_safe(cls, name)
            && class_lookup_arena(cls, "__setattr__").is_none()
            && let Some(slot_idx) = with_shapes(|s| s.lookup(cur_shape, name))
        {
            if cur_shape == from_shape {
                set_ic(
                    ic_slot,
                    nh,
                    AttrIc {
                        kind: IC_INST_STORE,
                        shape_id: from_shape,
                        to_shape_id: 0,
                        slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                        type_epoch: ep,
                        class_bits: cls_bits,
                        name_hash: nh,
                        cached_method: PyVal::NONE,
                    },
                );
            } else if slot_idx + 1 == slots_len {
                set_ic(
                    ic_slot,
                    nh,
                    AttrIc {
                        kind: IC_INST_TRANSITION,
                        shape_id: from_shape,
                        to_shape_id: cur_shape,
                        slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                        type_epoch: ep,
                        class_bits: cls_bits,
                        name_hash: nh,
                        cached_method: PyVal::NONE,
                    },
                );
            }
        }
    }
}
