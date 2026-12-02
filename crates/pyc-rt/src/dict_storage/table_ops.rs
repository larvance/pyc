//! Dictionary and set mutation, iteration, and view operations.

#[allow(unused_imports)]
use super::*;

/// O(1) dictionary insertion/update under only the dict's own critical section.
/// Returns `Ok(Some(old_val))` on replacement (caller must `dec_ref` it).
#[inline]
pub(crate) fn dict_set_in(
    did: ObjId,
    key: PyVal,
    val: PyVal,
) -> Result<Option<PyVal>, FastPathErr> {
    arena::with_obj_mut(did, |o| {
        let PyObject::Dict(d) = o else {
            return Err(FastPathErr::NotDict);
        };
        let h = match fast_hash(key) {
            FastHash::Hash(h) => h,
            FastHash::Unhashable(ty) => return Err(FastPathErr::Unhashable(ty)),
            FastHash::Slow => return Err(FastPathErr::Slow(None)),
        };
        let res = if key.as_obj().is_none() {
            match d.insert_inline(h, key, val) {
                Err(SlowPath) => d.insert_fast(h, key, val),
                ok => ok,
            }
        } else {
            d.insert_fast(h, key, val)
        };
        match res {
            Ok(DictInsertResult::Inserted) => {
                arena::inc_ref_val(key);
                arena::inc_ref_val(val);
                Ok(None)
            }
            Ok(DictInsertResult::Replaced(old)) => {
                arena::inc_ref_val(val);
                Ok(Some(old))
            }
            Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
        }
    })
    .unwrap_or(Err(FastPathErr::NotDict))
}

/// Finishes a `dict_set_in` call outside any container lock.
#[inline]
pub(crate) fn dict_set_finish(
    did: ObjId,
    key: PyVal,
    val: PyVal,
    fast: Result<Option<PyVal>, FastPathErr>,
) -> Result<(), PyExc> {
    match fast {
        Ok(Some(old)) => {
            if old.as_obj().is_some() {
                dec_ref(old);
            }
            Ok(())
        }
        Ok(None) | Err(FastPathErr::NotDict) => Ok(()),
        Err(FastPathErr::Unhashable(ty)) => {
            raise_msg("TypeError", format!("unhashable type: '{ty}'"));
            Err(PyExc)
        }
        Err(FastPathErr::Slow(known_hash)) => {
            let hash = match known_hash {
                Some(h) => h,
                None => py_hash_u64(key).ok_or(PyExc)?,
            };
            dict_set_slow(did, hash, key, val)
        }
    }
}

/// O(1) dictionary insertion/update (`d[key] = val`) with exact reference counting.
#[inline]
pub fn dict_set(did: ObjId, key: PyVal, val: PyVal) -> Result<(), PyExc> {
    let fast = dict_set_in(did, key, val);
    dict_set_finish(did, key, val, fast)
}

pub(super) fn dict_set_slow(did: ObjId, hash: u64, key: PyVal, val: PyVal) -> Result<(), PyExc> {
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<(usize, PyVal)>) = with_dict(did, |d| {
            if d.len == 0 || d.indices.is_empty() {
                return (d.version, Vec::new());
            }
            let mask = (d.indices.len() - 1) as u64;
            let mut i = hash & mask;
            let mut perturb = hash;
            let mut cands = Vec::new();
            loop {
                let slot = d.indices[i as usize];
                if slot == EMPTY_SLOT {
                    break;
                }
                if slot >= 0 {
                    let idx = slot as usize;
                    let e = &d.entries[idx];
                    if e.hash == hash
                        && let Some(ek) = e.key
                    {
                        cands.push((idx, ek));
                    }
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
            }
            (d.version, cands)
        });

        let mut matched_idx: Option<usize> = None;
        let mut mutated = false;
        for (idx, ek) in candidates {
            let eq = ek == key || ops::py_eq(ek, key);
            if ops::has_exc() {
                return Err(PyExc);
            }
            if dict_version_or(did, ver) != ver {
                mutated = true;
                break;
            }
            if eq {
                matched_idx = Some(idx);
                break;
            }
        }
        if mutated {
            continue;
        }

        let evicted = arena::with_obj_mut(did, |o| {
            let PyObject::Dict(d) = o else {
                return None;
            };
            if d.version != ver {
                return None;
            }
            if let Some(idx) = matched_idx {
                let old = std::mem::replace(&mut d.entries[idx].val, val);
                d.version = d.version.wrapping_add(1);
                arena::inc_ref_val(val);
                Some(Some(old))
            } else {
                d.insert_at_new_entry(hash, key, val);
                arena::inc_ref_val(key);
                arena::inc_ref_val(val);
                Some(None)
            }
        })
        .flatten();
        if let Some(maybe_old) = evicted {
            if let Some(old) = maybe_old {
                dec_ref(old);
            }
            return Ok(());
        }
    }
    Ok(())
}

/// O(1) dictionary removal under only the dict's own critical section.
#[inline]
pub(crate) fn dict_remove_in(
    did: ObjId,
    key: PyVal,
) -> Result<Option<(PyVal, PyVal)>, FastPathErr> {
    arena::with_obj_mut(did, |o| {
        let PyObject::Dict(d) = o else {
            return Err(FastPathErr::NotDict);
        };
        let h = match fast_hash(key) {
            FastHash::Hash(h) => h,
            FastHash::Unhashable(ty) => return Err(FastPathErr::Unhashable(ty)),
            FastHash::Slow => return Err(FastPathErr::Slow(None)),
        };
        if key.as_obj().is_none()
            && let Ok(removed) = d.remove_inline(h, key)
        {
            return Ok(removed);
        }
        match d.remove_fast(h, key) {
            Ok(removed) => Ok(removed),
            Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
        }
    })
    .unwrap_or(Err(FastPathErr::NotDict))
}

/// Finishes a `dict_remove_in` call outside any container lock.
#[inline]
pub(crate) fn dict_remove_finish(
    did: ObjId,
    key: PyVal,
    fast: Result<Option<(PyVal, PyVal)>, FastPathErr>,
) -> Result<Option<PyVal>, PyExc> {
    match fast {
        Ok(Some((ek, ev))) => {
            // Caller receives `ev` with the dict's +1 ownership ref transferred; release `ek`.
            if ek.as_obj().is_some() {
                dec_ref(ek);
            }
            Ok(Some(ev))
        }
        Ok(None) | Err(FastPathErr::NotDict) => Ok(None),
        Err(FastPathErr::Unhashable(ty)) => {
            raise_msg("TypeError", format!("unhashable type: '{ty}'"));
            Err(PyExc)
        }
        Err(FastPathErr::Slow(known_hash)) => {
            let hash = match known_hash {
                Some(h) => h,
                None => py_hash_u64(key).ok_or(PyExc)?,
            };
            dict_remove_slow(did, hash, key)
        }
    }
}

/// O(1) dictionary removal (`del d[key]` / `d.pop(key)`). Returns `Ok(Some(val))` if removed.
#[inline]
pub fn dict_remove(did: ObjId, key: PyVal) -> Result<Option<PyVal>, PyExc> {
    let fast = dict_remove_in(did, key);
    dict_remove_finish(did, key, fast)
}

pub(super) fn dict_remove_slow(did: ObjId, hash: u64, key: PyVal) -> Result<Option<PyVal>, PyExc> {
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<(usize, usize, PyVal)>) = with_dict(did, |d| {
            if d.len == 0 || d.indices.is_empty() {
                return (d.version, Vec::new());
            }
            let mask = (d.indices.len() - 1) as u64;
            let mut i = hash & mask;
            let mut perturb = hash;
            let mut cands = Vec::new();
            loop {
                let slot_idx = i as usize;
                let slot = d.indices[slot_idx];
                if slot == EMPTY_SLOT {
                    break;
                }
                if slot >= 0 {
                    let idx = slot as usize;
                    let e = &d.entries[idx];
                    if e.hash == hash
                        && let Some(ek) = e.key
                    {
                        cands.push((slot_idx, idx, ek));
                    }
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
            }
            (d.version, cands)
        });

        let mut matched: Option<(usize, usize)> = None;
        let mut mutated = false;
        for (slot_idx, idx, ek) in candidates {
            let eq = ek == key || ops::py_eq(ek, key);
            if ops::has_exc() {
                return Err(PyExc);
            }
            if dict_version_or(did, ver) != ver {
                mutated = true;
                break;
            }
            if eq {
                matched = Some((slot_idx, idx));
                break;
            }
        }
        if mutated {
            continue;
        }
        let Some((slot_idx, idx)) = matched else {
            return Ok(None);
        };
        let removed = arena::with_obj_mut(did, |o| {
            let PyObject::Dict(d) = o else {
                return None;
            };
            if d.version != ver {
                return None;
            }
            let ek = d.entries[idx].key.take()?;
            let ev = std::mem::replace(&mut d.entries[idx].val, PyVal::NONE);
            d.indices[slot_idx] = DUMMY_SLOT;
            d.len -= 1;
            d.version = d.version.wrapping_add(1);
            d.size_version = d.size_version.wrapping_add(1);
            Some((ek, ev))
        })
        .flatten();
        if let Some((ek, ev)) = removed {
            dec_ref(ek);
            return Ok(Some(ev));
        }
    }
    Ok(None)
}

/// O(1) dictionary membership test (`key in d`).
pub fn dict_contains(did: ObjId, key: PyVal) -> bool {
    dict_get(did, key).ok().flatten().is_some()
}

/// Lock-held O(1) set membership test on an already-borrowed `&PySet`.
#[inline]
pub(crate) fn set_contains_in(s: &PySet, key: PyVal) -> Result<bool, FastPathErr> {
    match fast_hash(key) {
        FastHash::Hash(h) => match s.contains_fast(h, key) {
            Ok(b) => Ok(b),
            Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
        },
        FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
        FastHash::Slow => Err(FastPathErr::Slow(None)),
    }
}

/// Finishes a `set_contains_in` call outside any container lock.
#[inline]
pub(crate) fn set_contains_finish(
    sid: ObjId,
    key: PyVal,
    fast: Result<bool, FastPathErr>,
) -> Result<bool, PyExc> {
    match fast {
        Ok(b) => Ok(b),
        Err(FastPathErr::NotDict) => Ok(false),
        Err(FastPathErr::Unhashable(ty)) => {
            raise_msg("TypeError", format!("unhashable type: '{ty}'"));
            Err(PyExc)
        }
        Err(FastPathErr::Slow(known_hash)) => {
            let hash = match known_hash {
                Some(h) => h,
                None => py_hash_u64(key).ok_or(PyExc)?,
            };
            set_contains_slow(sid, hash, key)
        }
    }
}

/// O(1) set membership test (`key in s`).
#[inline]
pub fn set_contains(sid: ObjId, key: PyVal) -> Result<bool, PyExc> {
    let fast = arena::with_obj(sid, |o| match o {
        PyObject::Set(s) => set_contains_in(s, key),
        _ => Err(FastPathErr::NotDict),
    })
    .unwrap_or(Err(FastPathErr::NotDict));
    set_contains_finish(sid, key, fast)
}

pub(super) fn set_contains_slow(sid: ObjId, hash: u64, key: PyVal) -> Result<bool, PyExc> {
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<PyVal>) = with_set(sid, |s| {
            if s.len == 0 || s.indices.is_empty() {
                return (s.version, Vec::new());
            }
            let mask = (s.indices.len() - 1) as u64;
            let mut i = hash & mask;
            let mut perturb = hash;
            let mut cands = Vec::new();
            loop {
                let slot = s.indices[i as usize];
                if slot == EMPTY_SLOT {
                    break;
                }
                if slot >= 0 {
                    let e = &s.entries[slot as usize];
                    if e.hash == hash
                        && let Some(ek) = e.key
                    {
                        cands.push(ek);
                    }
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
            }
            (s.version, cands)
        });
        for ek in candidates {
            if ek == key || ops::py_eq(ek, key) {
                if ops::has_exc() {
                    return Err(PyExc);
                }
                return Ok(true);
            }
            if ops::has_exc() {
                return Err(PyExc);
            }
            if set_version_or(sid, ver) != ver {
                break;
            }
        }
        if set_version_or(sid, ver) == ver {
            return Ok(false);
        }
    }
    Ok(false)
}

/// O(1) set insertion (`s.add(key)`).
pub fn set_add(sid: ObjId, key: PyVal) -> Result<(), PyExc> {
    let fast: Result<(), FastPathErr> = match fast_hash(key) {
        FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
        FastHash::Slow => Err(FastPathErr::Slow(None)),
        FastHash::Hash(h) => arena::with_obj_mut(sid, |o| {
            let PyObject::Set(s) = o else {
                return Err(FastPathErr::NotDict);
            };
            let res = if key.as_obj().is_none() {
                match s.insert_inline(h, key) {
                    Err(SlowPath) => s.insert_fast(h, key),
                    ok => ok,
                }
            } else {
                s.insert_fast(h, key)
            };
            match res {
                Ok(inserted) => {
                    if inserted {
                        arena::inc_ref_val(key);
                    }
                    Ok(())
                }
                Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
            }
        })
        .unwrap_or(Err(FastPathErr::NotDict)),
    };

    match fast {
        Ok(()) | Err(FastPathErr::NotDict) => Ok(()),
        Err(FastPathErr::Unhashable(ty)) => {
            raise_msg("TypeError", format!("unhashable type: '{ty}'"));
            Err(PyExc)
        }
        Err(FastPathErr::Slow(known_hash)) => {
            let hash = match known_hash {
                Some(h) => h,
                None => py_hash_u64(key).ok_or(PyExc)?,
            };
            if set_contains_slow(sid, hash, key)? {
                return Ok(());
            }
            let _ = arena::with_obj_mut(sid, |o| {
                if let PyObject::Set(s) = o {
                    s.insert_at_new_entry(hash, key);
                    arena::inc_ref_val(key);
                }
            });
            Ok(())
        }
    }
}

/// O(1) set removal (`s.remove(key)` / `s.discard(key)`). Returns `Ok(true)` if removed.
pub fn set_remove(sid: ObjId, key: PyVal) -> Result<bool, PyExc> {
    let fast: Result<Option<PyVal>, FastPathErr> = match fast_hash(key) {
        FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
        FastHash::Slow => Err(FastPathErr::Slow(None)),
        FastHash::Hash(h) => arena::with_obj_mut(sid, |o| {
            let PyObject::Set(s) = o else {
                return Err(FastPathErr::NotDict);
            };
            if key.as_obj().is_none()
                && let Ok(removed) = s.remove_inline(h, key)
            {
                return Ok(removed);
            }
            match s.remove_fast(h, key) {
                Ok(removed) => Ok(removed),
                Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
            }
        })
        .unwrap_or(Err(FastPathErr::NotDict)),
    };

    match fast {
        Ok(Some(ek)) => {
            if ek.as_obj().is_some() {
                dec_ref(ek);
            }
            Ok(true)
        }
        Ok(None) | Err(FastPathErr::NotDict) => Ok(false),
        Err(FastPathErr::Unhashable(ty)) => {
            raise_msg("TypeError", format!("unhashable type: '{ty}'"));
            Err(PyExc)
        }
        Err(FastPathErr::Slow(known_hash)) => {
            let hash = match known_hash {
                Some(h) => h,
                None => py_hash_u64(key).ok_or(PyExc)?,
            };
            set_remove_slow(sid, hash, key)
        }
    }
}

pub(super) fn set_remove_slow(sid: ObjId, hash: u64, key: PyVal) -> Result<bool, PyExc> {
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<(usize, usize, PyVal)>) = with_set(sid, |s| {
            if s.len == 0 || s.indices.is_empty() {
                return (s.version, Vec::new());
            }
            let mask = (s.indices.len() - 1) as u64;
            let mut i = hash & mask;
            let mut perturb = hash;
            let mut cands = Vec::new();
            loop {
                let slot_idx = i as usize;
                let slot = s.indices[slot_idx];
                if slot == EMPTY_SLOT {
                    break;
                }
                if slot >= 0 {
                    let idx = slot as usize;
                    let e = &s.entries[idx];
                    if e.hash == hash
                        && let Some(ek) = e.key
                    {
                        cands.push((slot_idx, idx, ek));
                    }
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
            }
            (s.version, cands)
        });
        let mut matched: Option<(usize, usize)> = None;
        let mut mutated = false;
        for (slot_idx, idx, ek) in candidates {
            let eq = ek == key || ops::py_eq(ek, key);
            if ops::has_exc() {
                return Err(PyExc);
            }
            if set_version_or(sid, ver) != ver {
                mutated = true;
                break;
            }
            if eq {
                matched = Some((slot_idx, idx));
                break;
            }
        }
        if mutated {
            continue;
        }
        let Some((slot_idx, idx)) = matched else {
            return Ok(false);
        };
        let removed = arena::with_obj_mut(sid, |o| {
            let PyObject::Set(s) = o else {
                return None;
            };
            if s.version != ver {
                return None;
            }
            let ek = s.entries[idx].key.take()?;
            s.indices[slot_idx] = DUMMY_SLOT;
            s.len -= 1;
            s.version = s.version.wrapping_add(1);
            s.size_version = s.size_version.wrapping_add(1);
            Some(ek)
        })
        .flatten();
        if let Some(ek) = removed {
            dec_ref(ek);
            return Ok(true);
        }
    }
    Ok(false)
}

/// Allocates a new `PyObject::Dict` populated from `items` (re-entrancy safe).
pub fn alloc_dict_from_pairs(pairs: Vec<(PyVal, PyVal)>) -> PyVal {
    let dict = crate::heap::alloc(PyObject::Dict(PyDict::with_capacity(pairs.len())));
    if let Some(did) = dict.as_obj() {
        for (k, v) in pairs {
            if dict_set(did, k, v).is_err() {
                return PyVal::NONE;
            }
        }
    }
    dict
}

/// Allocates a new `PyObject::Set` populated from `items` (re-entrancy safe).
pub fn alloc_set_from_items(items: Vec<PyVal>) -> PyVal {
    let set = crate::heap::alloc(PyObject::Set(PySet::with_capacity(items.len())));
    if let Some(sid) = set.as_obj() {
        for item in items {
            if set_add(sid, item).is_err() {
                return PyVal::NONE;
            }
        }
    }
    set
}

#[inline]
pub(super) fn dict_pairs_if_len(aid: ObjId, bid: ObjId) -> Option<Vec<(PyVal, PyVal)>> {
    let blen = arena::with_obj(bid, |o| match o {
        PyObject::Dict(b) => Some(b.len),
        _ => None,
    })
    .flatten()?;
    arena::with_obj(aid, |o| match o {
        PyObject::Dict(a) if a.len == blen => Some(a.pairs_vec()),
        _ => None,
    })
    .flatten()
}

#[inline]
pub(super) fn set_len_of(sid: ObjId) -> Option<usize> {
    arena::with_obj(sid, |o| match o {
        PyObject::Set(s) => Some(s.len),
        _ => None,
    })
    .flatten()
}

#[inline]
pub(super) fn set_items_of(sid: ObjId) -> Vec<PyVal> {
    arena::with_obj(sid, |o| match o {
        PyObject::Set(s) => s.items_vec(),
        _ => Vec::new(),
    })
    .unwrap_or_default()
}

/// O(N) dictionary equality (`d1 == d2`) using hash probing on `bid`.
pub fn dict_eq(aid: ObjId, bid: ObjId) -> bool {
    if aid == bid {
        return true;
    }
    let Some(pairs) = dict_pairs_if_len(aid, bid) else {
        return false;
    };
    for (k, v) in pairs {
        match dict_get(bid, k) {
            Ok(Some(bv)) => {
                if !ops::py_eq(v, bv) || ops::has_exc() {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}
