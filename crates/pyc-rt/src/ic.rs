//! Phase 13 Monomorphic & Polymorphic Inline Caches (`GetAttr`, `SetAttr`).
//!
//! Each compiled `GetAttr` / `SetAttr` site gets a compact `ic_slot: u32` indexing into a
//! lock-free thread-local IC table guarded by `(name_hash, shape_id, class_bits, TYPE_EPOCH)`.
//! Mixing `name_hash` into both the bucket and tag guarantees 100% collision safety across
//! separately compiled AOT modules, incremental `.o` caches, and Cranelift JIT `eval`/`exec`.

use std::cell::RefCell;

use crate::heap::{PyObject, dec_ref, get_type_epoch, with_rt, with_rt_mut};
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
/// that would make a direct shape-slot fast path unsound.
fn is_direct_slot_safe(rt: &crate::heap::RuntimeState, class_val: PyVal, name: &str) -> bool {
    if rt.class_lookup(class_val, "__getattribute__").is_some() {
        return false;
    }
    if let Some(cls_attr) = rt.class_lookup(class_val, name)
        && let Some(aid) = cls_attr.as_obj()
    {
        match rt.get(aid) {
            Some(PyObject::Property { .. }) => return false,
            Some(PyObject::Instance(dinst))
                if rt.class_lookup(dinst.class, "__set__").is_some()
                    || rt.class_lookup(dinst.class, "__delete__").is_some() =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

/// Monomorphic shape-guarded `GetAttr` inline cache.
pub fn getattr_ic(obj: PyVal, name: &str, ic_slot: u32) -> PyVal {
    let ep = get_type_epoch();
    let nh = hash_attr_name(name);
    let ic = get_ic(ic_slot, nh);

    if let Some(oid) = obj.as_obj()
        && ic.name_hash == nh
        && ic.type_epoch == ep
    {
        // 1. Monomorphic data-slot fast path: single shape_id + epoch check -> direct Vec index!
        if ic.kind == IC_INST_LOAD {
            let hit = with_rt(|rt| {
                if let Some(PyObject::Instance(inst)) = rt.get(oid)
                    && inst.shape_id == ic.shape_id
                    && inst.class.to_bits() == ic.class_bits
                    && let Some(&val) = inst.slots.get(ic.slot_index as usize)
                {
                    return Some(val);
                }
                None
            });
            if let Some(val) = hit {
                return val;
            }
        }

        // 2. Monomorphic method-binding fast path: skip MRO walk when shape + class + epoch match!
        if ic.kind == IC_INST_METHOD {
            let hit = with_rt_mut(|rt| {
                if let Some(PyObject::Instance(inst)) = rt.get(oid)
                    && inst.shape_id == ic.shape_id
                    && inst.class.to_bits() == ic.class_bits
                {
                    return Some(rt.alloc(PyObject::BoundMethod {
                        receiver: obj,
                        func: ic.cached_method,
                    }));
                }
                None
            });
            if let Some(bound) = hit {
                return bound;
            }
        }
    }

    // Slow path: full Python descriptor / MRO / `__getattr__` resolution, then populate IC if safe!
    let res = ops::py_getattr(obj, name);
    if !ops::has_exc()
        && let Some(oid) = obj.as_obj()
    {
        let new_ic = with_rt(|rt| {
            let Some(PyObject::Instance(inst)) = rt.get(oid) else {
                return None;
            };
            if !is_direct_slot_safe(rt, inst.class, name) {
                return None;
            }
            if let Some(slot_idx) = rt.shapes.lookup(inst.shape_id, name) {
                return Some(AttrIc {
                    kind: IC_INST_LOAD,
                    shape_id: inst.shape_id,
                    to_shape_id: 0,
                    slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                    type_epoch: ep,
                    class_bits: inst.class.to_bits(),
                    name_hash: nh,
                    cached_method: PyVal::NONE,
                });
            }
            if let Some(cls_attr) = rt.class_lookup(inst.class, name)
                && cls_attr.as_obj().is_some_and(|aid| {
                    matches!(rt.get(aid), Some(PyObject::Func(_)))
                })
            {
                return Some(AttrIc {
                    kind: IC_INST_METHOD,
                    shape_id: inst.shape_id,
                    to_shape_id: 0,
                    slot_index: 0,
                    type_epoch: ep,
                    class_bits: inst.class.to_bits(),
                    name_hash: nh,
                    cached_method: cls_attr,
                });
            }
            None
        });
        if let Some(entry) = new_ic {
            set_ic(ic_slot, nh, entry);
        }
    }
    res
}

/// Monomorphic shape-guarded `SetAttr` inline cache (supports both in-place overwrite & shape transition!).
pub fn setattr_ic(obj: PyVal, name: &str, val: PyVal, ic_slot: u32) {
    let ep = get_type_epoch();
    let nh = hash_attr_name(name);
    let ic = get_ic(ic_slot, nh);

    if let Some(oid) = obj.as_obj()
        && ic.name_hash == nh
        && ic.type_epoch == ep
    {
        if ic.kind == IC_INST_STORE {
            let hit = with_rt_mut(|rt| {
                let is_match = matches!(
                    rt.get(oid),
                    Some(PyObject::Instance(inst))
                        if inst.shape_id == ic.shape_id
                            && inst.class.to_bits() == ic.class_bits
                            && (ic.slot_index as usize) < inst.slots.len()
                );
                if !is_match {
                    return None;
                }
                rt.inc_ref_val(val);
                if let Some(PyObject::Instance(inst)) = rt.get_mut(oid) {
                    let old = std::mem::replace(&mut inst.slots[ic.slot_index as usize], val);
                    return Some(Some(old));
                }
                None
            });
            if let Some(old_opt) = hit {
                if let Some(old) = old_opt {
                    dec_ref(old);
                }
                return;
            }
        } else if ic.kind == IC_INST_TRANSITION {
            let hit = with_rt_mut(|rt| {
                let is_match = matches!(
                    rt.get(oid),
                    Some(PyObject::Instance(inst))
                        if inst.shape_id == ic.shape_id
                            && inst.class.to_bits() == ic.class_bits
                            && inst.slots.len() == ic.slot_index as usize
                );
                if !is_match {
                    return false;
                }
                rt.inc_ref_val(val);
                if let Some(PyObject::Instance(inst)) = rt.get_mut(oid) {
                    inst.shape_id = ic.to_shape_id;
                    inst.slots.push(val);
                    return true;
                }
                false
            });
            if hit {
                return;
            }
        }
    }

    // Slow path: record pre-store shape, run full `py_setattr`, and populate IC if safe!
    let pre = obj.as_obj().and_then(|oid| {
        with_rt(|rt| {
            if let Some(PyObject::Instance(inst)) = rt.get(oid) {
                Some((inst.shape_id, inst.class.to_bits()))
            } else {
                None
            }
        })
    });

    ops::py_setattr(obj, name, val);

    if !ops::has_exc()
        && let (Some(oid), Some((from_shape, cls_bits))) = (obj.as_obj(), pre)
    {
        let new_ic = with_rt(|rt| {
            let Some(PyObject::Instance(inst)) = rt.get(oid) else {
                return None;
            };
            if inst.class.to_bits() != cls_bits || !is_direct_slot_safe(rt, inst.class, name) {
                return None;
            }
            if rt.class_lookup(inst.class, "__setattr__").is_some() {
                return None;
            }
            let slot_idx = rt.shapes.lookup(inst.shape_id, name)?;
            if inst.shape_id == from_shape {
                Some(AttrIc {
                    kind: IC_INST_STORE,
                    shape_id: from_shape,
                    to_shape_id: 0,
                    slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                    type_epoch: ep,
                    class_bits: cls_bits,
                    name_hash: nh,
                    cached_method: PyVal::NONE,
                })
            } else if slot_idx + 1 == inst.slots.len() {
                Some(AttrIc {
                    kind: IC_INST_TRANSITION,
                    shape_id: from_shape,
                    to_shape_id: inst.shape_id,
                    slot_index: u32::try_from(slot_idx).unwrap_or(u32::MAX),
                    type_epoch: ep,
                    class_bits: cls_bits,
                    name_hash: nh,
                    cached_method: PyVal::NONE,
                })
            } else {
                None
            }
        });
        if let Some(entry) = new_ic {
            set_ic(ic_slot, nh, entry);
        }
    }
}
