//! Phase 22 Compact Insertion-Ordered Hash Tables (`PyDict`, `PySet`, `DictView`)
//! and `O(1)` Declaration-Ordered Attribute Maps (`OrderedAttrMap`).
//!
//! Uses CPython 3.6+ / PEP 412 compact split-index open addressing:
//! - `indices`: power-of-two probe table (`EMPTY_SLOT = -1`, `DUMMY_SLOT = -2`, or `>= 0` index into `entries`)
//! - `entries`: dense insertion-ordered table caching each key's 64-bit hash so resizes never re-hash
//! - `size_version`: monotonic counter incremented on insert/delete/clear for exact
//!   `RuntimeError: dictionary changed size during iteration` detection
//! - Fast lock-held path for all built-in scalar/str/bytes/tuple keys (0 allocations, O(1))
//!   with seamless re-entrant fallback for custom `__hash__` / `__eq__` user objects.

mod attrs_hash;
mod cmp;
mod table_ops;

#[allow(unused_imports)]
use crate::arena;
#[allow(unused_imports)]
use crate::heap::{PyObject, dec_ref, raise_msg};
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::val::{ObjId, PyVal};
#[allow(unused_imports)]
use num_bigint::BigInt;
#[allow(unused_imports)]
use num_traits::ToPrimitive;
#[allow(unused_imports)]
use rustc_hash::FxHashMap;
#[allow(unused_imports)]
use std::ops::Deref;

pub use self::attrs_hash::{
    FastHash, OrderedAttrMap, dict_get, fast_hash, fast_key_eq, hash_bigint, hash_bytes, hash_f64,
    hash_i64, inline_fast_hash, inline_fast_key_eq, mix64, py_hash_u64,
};
pub(crate) use self::attrs_hash::{FastPathErr, dict_get_finish, dict_get_in};
#[allow(unused_imports)]
use self::attrs_hash::{
    dict_get_slow, dict_version_or, hash_result_to_u64, is_custom_eq_object, py_hash_slow,
    set_version_or, table_cap_for, with_dict, with_set,
};
pub use self::cmp::{
    dict_view_contains, materialize_as_set, set_binop, set_eq, set_isdisjoint_iter, set_issubset,
    set_like_cmp, set_like_eq,
};
pub use self::table_ops::{
    alloc_dict_from_pairs, alloc_set_from_items, dict_contains, dict_eq, dict_remove, dict_set,
    set_add, set_contains, set_remove,
};
#[allow(unused_imports)]
use self::table_ops::{
    dict_pairs_if_len, dict_remove_slow, dict_set_slow, set_contains_slow, set_items_of,
    set_len_of, set_remove_slow,
};
pub(crate) use self::table_ops::{
    dict_remove_finish, dict_remove_in, dict_set_finish, dict_set_in, set_contains_finish,
    set_contains_in,
};

/// Sentinel stored in `indices` for never-used probe slots.
pub const EMPTY_SLOT: i32 = -1;
/// Sentinel stored in `indices` for deleted (tombstoned) probe slots.
pub const DUMMY_SLOT: i32 = -2;

const MIN_TABLE_CAP: usize = 8;

/// Kind of live dictionary view returned by `dict.keys()`, `dict.values()`, `dict.items()`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum DictViewKind {
    Keys,
    Values,
    Items,
}

impl DictViewKind {
    #[inline]
    pub const fn type_name(self) -> &'static str {
        match self {
            Self::Keys => "dict_keys",
            Self::Values => "dict_values",
            Self::Items => "dict_items",
        }
    }
}

/// Single entry inside [`PyDict`]'s dense insertion-ordered array.
#[derive(Clone, Debug)]
pub struct DictEntry {
    pub hash: u64,
    /// `Some(k)` for live entries; `None` for deleted tombstones compacted on resize.
    pub key: Option<PyVal>,
    pub val: PyVal,
}

/// Marker returned by lock-held fast probes when a colliding entry requires slow Python `__eq__`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct SlowPath;

/// Marker returned by high-level dict/set ops when a Python exception has been raised on the thread.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct PyExc;

/// Result of a fast-path insertion into [`PyDict`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum DictInsertResult {
    Inserted,
    Replaced(PyVal),
}

/// Compact insertion-ordered open-addressed Python dictionary.
#[derive(Clone, Default, Debug)]
pub struct PyDict {
    pub indices: Vec<i32>,
    pub entries: Vec<DictEntry>,
    pub len: usize,
    pub used: usize,
    pub version: u64,
    pub size_version: u64,
}

impl PyDict {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(expected_items: usize) -> Self {
        if expected_items == 0 {
            return Self::new();
        }
        let cap = table_cap_for(expected_items);
        Self {
            indices: vec![EMPTY_SLOT; cap],
            entries: Vec::with_capacity(expected_items),
            len: 0,
            used: 0,
            version: 0,
            size_version: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Visits every live key and value for reference counting and cyclic GC.
    #[inline]
    pub fn visit_children(&self, mut f: impl FnMut(PyVal)) {
        for entry in &self.entries {
            if let Some(k) = entry.key {
                f(k);
                f(entry.val);
            }
        }
    }

    /// Iterates live `(key, value)` pairs in exact insertion order.
    #[inline]
    pub fn iter_pairs(&self) -> impl Iterator<Item = (PyVal, PyVal)> + '_ {
        self.entries
            .iter()
            .filter_map(|e| e.key.map(|k| (k, e.val)))
    }

    /// Iterates live keys in exact insertion order.
    #[inline]
    pub fn iter_keys(&self) -> impl Iterator<Item = PyVal> + '_ {
        self.entries.iter().filter_map(|e| e.key)
    }

    /// Iterates live values in exact insertion order.
    #[inline]
    pub fn iter_values(&self) -> impl Iterator<Item = PyVal> + '_ {
        self.entries.iter().filter_map(|e| e.key.map(|_| e.val))
    }

    /// Snapshots all live `(key, val)` pairs in insertion order.
    pub fn pairs_vec(&self) -> Vec<(PyVal, PyVal)> {
        let mut out = Vec::with_capacity(self.len);
        out.extend(self.iter_pairs());
        out
    }

    /// Snapshots all live keys in insertion order.
    pub fn keys_vec(&self) -> Vec<PyVal> {
        let mut out = Vec::with_capacity(self.len);
        out.extend(self.iter_keys());
        out
    }

    /// Snapshots all live values in insertion order.
    pub fn values_vec(&self) -> Vec<PyVal> {
        let mut out = Vec::with_capacity(self.len);
        out.extend(self.iter_values());
        out
    }

    /// Builds a `PyDict` from known fast-hashable `(key, val)` pairs (e.g. string-keyed dicts).
    pub fn from_fast_pairs(pairs: Vec<(PyVal, PyVal)>) -> Self {
        let mut d = Self::with_capacity(pairs.len());
        for (k, v) in pairs {
            if let FastHash::Hash(h) = fast_hash(k) {
                let _ = d.insert_fast(h, k, v);
            } else {
                // Fallback direct append for non-fast keys constructed internally.
                let h = mix64(k.to_bits());
                d.insert_hashed_unchecked(h, k, v);
            }
        }
        d
    }

    /// Inserts a known-unique `(hash, key, val)` without checking equality (internal helper).
    pub(super) fn insert_hashed_unchecked(&mut self, hash: u64, key: PyVal, val: PyVal) {
        self.ensure_capacity_for_insert();
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        loop {
            let slot = self.indices[i as usize];
            if slot == EMPTY_SLOT || slot == DUMMY_SLOT {
                let entry_idx = self.entries.len();
                self.entries.push(DictEntry {
                    hash,
                    key: Some(key),
                    val,
                });
                self.indices[i as usize] = entry_idx as i32;
                self.len += 1;
                if slot == EMPTY_SLOT {
                    self.used += 1;
                }
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return;
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// Zero-allocation O(1) lookup by `&str` key.
    pub fn get_str(&self, key: &str) -> Option<PyVal> {
        if self.len == 0 || self.indices.is_empty() {
            return None;
        }
        let hash = crate::str_storage::hash_str_bytes(key.as_bytes());
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        loop {
            let slot = self.indices[i as usize];
            if slot == EMPTY_SLOT {
                return None;
            }
            if slot >= 0 {
                let entry = &self.entries[slot as usize];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                    && let Some(oid) = ek.as_obj()
                    && arena::with_obj(oid, |o| matches!(o, PyObject::Str(s) if s == key))
                        .unwrap_or(false)
                {
                    return Some(entry.val);
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// Fast lock-held probe: returns `Ok(Some(entry_idx))` if found, `Ok(None)` if definitely
    /// absent, or `Err(SlowPath)` if a colliding entry requires slow Python `__eq__`.
    pub fn find_entry_fast(&self, hash: u64, key: PyVal) -> Result<Option<usize>, SlowPath> {
        if self.len == 0 || self.indices.is_empty() {
            return Ok(None);
        }
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        loop {
            let slot = self.indices[i as usize];
            if slot == EMPTY_SLOT {
                return Ok(None);
            }
            if slot >= 0 {
                let idx = slot as usize;
                let entry = &self.entries[idx];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match fast_key_eq(ek, key) {
                        Some(true) => return Ok(Some(idx)),
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// Fast lock-held insert/update. Returns `Err(SlowPath)` if a colliding entry requires slow `__eq__`.
    pub fn insert_fast(
        &mut self,
        hash: u64,
        key: PyVal,
        val: PyVal,
    ) -> Result<DictInsertResult, SlowPath> {
        self.ensure_capacity_for_insert();
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        let mut first_dummy: Option<usize> = None;

        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                let target_slot = first_dummy.unwrap_or(slot_idx);
                let entry_idx = self.entries.len();
                self.entries.push(DictEntry {
                    hash,
                    key: Some(key),
                    val,
                });
                self.indices[target_slot] = entry_idx as i32;
                self.len += 1;
                if first_dummy.is_none() {
                    self.used += 1;
                }
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return Ok(DictInsertResult::Inserted);
            }
            if slot == DUMMY_SLOT {
                if first_dummy.is_none() {
                    first_dummy = Some(slot_idx);
                }
            } else {
                let idx = slot as usize;
                let entry = &self.entries[idx];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match fast_key_eq(ek, key) {
                        Some(true) => {
                            let old = std::mem::replace(&mut self.entries[idx].val, val);
                            self.version = self.version.wrapping_add(1);
                            return Ok(DictInsertResult::Replaced(old));
                        }
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// Fast lock-held delete. Returns `Ok(Some((key, val)))` if deleted, `Ok(None)` if absent,
    /// or `Err(SlowPath)` if a colliding entry requires slow `__eq__`.
    pub fn remove_fast(
        &mut self,
        hash: u64,
        key: PyVal,
    ) -> Result<Option<(PyVal, PyVal)>, SlowPath> {
        if self.len == 0 || self.indices.is_empty() {
            return Ok(None);
        }
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                return Ok(None);
            }
            if slot >= 0 {
                let idx = slot as usize;
                let entry = &self.entries[idx];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match fast_key_eq(ek, key) {
                        Some(true) => {
                            let removed_val = self.entries[idx].val;
                            self.entries[idx].key = None;
                            self.entries[idx].val = PyVal::NONE;
                            self.indices[slot_idx] = DUMMY_SLOT;
                            self.len -= 1;
                            self.version = self.version.wrapping_add(1);
                            self.size_version = self.size_version.wrapping_add(1);
                            return Ok(Some((ek, removed_val)));
                        }
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// In-place fast insert/update for inline scalar keys (no `&RuntimeState` borrow required).
    /// Returns `Err(SlowPath)` only if a hash-colliding stored key is a heap object.
    #[inline]
    pub fn insert_inline(
        &mut self,
        hash: u64,
        key: PyVal,
        val: PyVal,
    ) -> Result<DictInsertResult, SlowPath> {
        self.ensure_capacity_for_insert();
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        let mut first_dummy: Option<usize> = None;

        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                let target_slot = first_dummy.unwrap_or(slot_idx);
                let entry_idx = self.entries.len();
                self.entries.push(DictEntry {
                    hash,
                    key: Some(key),
                    val,
                });
                self.indices[target_slot] = entry_idx as i32;
                self.len += 1;
                if first_dummy.is_none() {
                    self.used += 1;
                }
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return Ok(DictInsertResult::Inserted);
            }
            if slot == DUMMY_SLOT {
                if first_dummy.is_none() {
                    first_dummy = Some(slot_idx);
                }
            } else {
                let idx = slot as usize;
                let entry = &self.entries[idx];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match inline_fast_key_eq(ek, key) {
                        Some(true) => {
                            let old = std::mem::replace(&mut self.entries[idx].val, val);
                            self.version = self.version.wrapping_add(1);
                            return Ok(DictInsertResult::Replaced(old));
                        }
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// In-place fast remove for inline scalar keys (no `&RuntimeState` borrow required).
    #[inline]
    pub fn remove_inline(
        &mut self,
        hash: u64,
        key: PyVal,
    ) -> Result<Option<(PyVal, PyVal)>, SlowPath> {
        if self.len == 0 || self.indices.is_empty() {
            return Ok(None);
        }
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                return Ok(None);
            }
            if slot >= 0 {
                let idx = slot as usize;
                let entry = &self.entries[idx];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match inline_fast_key_eq(ek, key) {
                        Some(true) => {
                            let removed_val = self.entries[idx].val;
                            self.entries[idx].key = None;
                            self.entries[idx].val = PyVal::NONE;
                            self.indices[slot_idx] = DUMMY_SLOT;
                            self.len -= 1;
                            self.version = self.version.wrapping_add(1);
                            self.size_version = self.size_version.wrapping_add(1);
                            return Ok(Some((ek, removed_val)));
                        }
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// LIFO `dict.popitem()` (Python 3.7+ semantics).
    pub fn popitem(&mut self) -> Option<(PyVal, PyVal)> {
        while let Some(entry) = self.entries.pop() {
            if let Some(k) = entry.key {
                let popped_idx = self.entries.len() as i32;
                let mask = (self.indices.len() - 1) as u64;
                let mut i = entry.hash & mask;
                let mut perturb = entry.hash;
                loop {
                    let slot = self.indices[i as usize];
                    if slot == popped_idx {
                        self.indices[i as usize] = DUMMY_SLOT;
                        break;
                    }
                    if slot == EMPTY_SLOT {
                        break;
                    }
                    perturb >>= 5;
                    i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
                }
                self.len -= 1;
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return Some((k, entry.val));
            }
        }
        None
    }

    /// Clears all entries and returns evicted `(key, val)` pairs for caller `dec_ref`.
    pub fn clear(&mut self) -> Vec<(PyVal, PyVal)> {
        let evicted = self.pairs_vec();
        self.indices.clear();
        self.entries.clear();
        self.len = 0;
        self.used = 0;
        self.version = self.version.wrapping_add(1);
        if !evicted.is_empty() {
            self.size_version = self.size_version.wrapping_add(1);
        }
        evicted
    }

    pub(super) fn ensure_capacity_for_insert(&mut self) {
        if self.indices.is_empty() {
            self.indices = vec![EMPTY_SLOT; MIN_TABLE_CAP];
            return;
        }
        if (self.used + 1) * 3 >= self.indices.len() * 2 {
            let new_cap = table_cap_for(self.len + 1);
            self.rebuild(new_cap);
        }
    }

    /// Compacts tombstones and re-indexes all live entries without re-hashing keys.
    pub fn rebuild(&mut self, new_cap: usize) {
        let cap = new_cap.max(MIN_TABLE_CAP).next_power_of_two();
        let mut new_indices = vec![EMPTY_SLOT; cap];
        let mut new_entries = Vec::with_capacity(self.len);
        let mask = (cap - 1) as u64;

        for entry in self.entries.drain(..) {
            if entry.key.is_none() {
                continue;
            }
            let new_idx = new_entries.len();
            let mut i = entry.hash & mask;
            let mut perturb = entry.hash;
            loop {
                if new_indices[i as usize] == EMPTY_SLOT {
                    new_indices[i as usize] = new_idx as i32;
                    break;
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
            }
            new_entries.push(entry);
        }

        self.indices = new_indices;
        self.entries = new_entries;
        self.len = self.entries.len();
        self.used = self.len;
    }

    /// Inserts at a verified probe slot (used by slow-path re-entrant insert after `ops::py_eq`).
    pub(super) fn insert_at_new_entry(&mut self, hash: u64, key: PyVal, val: PyVal) {
        self.ensure_capacity_for_insert();
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        let mut first_dummy: Option<usize> = None;
        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                let target = first_dummy.unwrap_or(slot_idx);
                let entry_idx = self.entries.len();
                self.entries.push(DictEntry {
                    hash,
                    key: Some(key),
                    val,
                });
                self.indices[target] = entry_idx as i32;
                self.len += 1;
                if first_dummy.is_none() {
                    self.used += 1;
                }
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return;
            }
            if slot == DUMMY_SLOT && first_dummy.is_none() {
                first_dummy = Some(slot_idx);
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }
}

/// Single entry inside [`PySet`]'s dense table.
#[derive(Clone, Debug)]
pub struct SetEntry {
    pub hash: u64,
    pub key: Option<PyVal>,
}

/// Compact open-addressed Python set with cached 64-bit hashes and mutation detection.
#[derive(Clone, Default, Debug)]
pub struct PySet {
    pub indices: Vec<i32>,
    pub entries: Vec<SetEntry>,
    pub len: usize,
    pub used: usize,
    pub version: u64,
    pub size_version: u64,
}

impl PySet {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(expected_items: usize) -> Self {
        if expected_items == 0 {
            return Self::new();
        }
        let cap = table_cap_for(expected_items);
        Self {
            indices: vec![EMPTY_SLOT; cap],
            entries: Vec::with_capacity(expected_items),
            len: 0,
            used: 0,
            version: 0,
            size_version: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Visits every live set element for reference counting and cyclic GC.
    #[inline]
    pub fn visit_children(&self, mut f: impl FnMut(PyVal)) {
        for entry in &self.entries {
            if let Some(k) = entry.key {
                f(k);
            }
        }
    }

    #[inline]
    pub fn iter_items(&self) -> impl Iterator<Item = PyVal> + '_ {
        self.entries.iter().filter_map(|e| e.key)
    }

    pub fn items_vec(&self) -> Vec<PyVal> {
        let mut out = Vec::with_capacity(self.len);
        out.extend(self.iter_items());
        out
    }

    pub fn contains_fast(&self, hash: u64, key: PyVal) -> Result<bool, SlowPath> {
        if self.len == 0 || self.indices.is_empty() {
            return Ok(false);
        }
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        loop {
            let slot = self.indices[i as usize];
            if slot == EMPTY_SLOT {
                return Ok(false);
            }
            if slot >= 0 {
                let entry = &self.entries[slot as usize];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match fast_key_eq(ek, key) {
                        Some(true) => return Ok(true),
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// Returns `Ok(true)` if newly inserted, `Ok(false)` if already present, `Err(SlowPath)` on slow key.
    pub fn insert_fast(&mut self, hash: u64, key: PyVal) -> Result<bool, SlowPath> {
        self.ensure_capacity_for_insert();
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        let mut first_dummy: Option<usize> = None;
        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                let target = first_dummy.unwrap_or(slot_idx);
                let entry_idx = self.entries.len();
                self.entries.push(SetEntry {
                    hash,
                    key: Some(key),
                });
                self.indices[target] = entry_idx as i32;
                self.len += 1;
                if first_dummy.is_none() {
                    self.used += 1;
                }
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return Ok(true);
            }
            if slot == DUMMY_SLOT {
                if first_dummy.is_none() {
                    first_dummy = Some(slot_idx);
                }
            } else {
                let entry = &self.entries[slot as usize];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match fast_key_eq(ek, key) {
                        Some(true) => return Ok(false),
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    pub fn remove_fast(&mut self, hash: u64, key: PyVal) -> Result<Option<PyVal>, SlowPath> {
        if self.len == 0 || self.indices.is_empty() {
            return Ok(None);
        }
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                return Ok(None);
            }
            if slot >= 0 {
                let idx = slot as usize;
                let entry = &self.entries[idx];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match fast_key_eq(ek, key) {
                        Some(true) => {
                            self.entries[idx].key = None;
                            self.indices[slot_idx] = DUMMY_SLOT;
                            self.len -= 1;
                            self.version = self.version.wrapping_add(1);
                            self.size_version = self.size_version.wrapping_add(1);
                            return Ok(Some(ek));
                        }
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// In-place fast insert for inline scalar keys (no `&RuntimeState` borrow required).
    #[inline]
    pub fn insert_inline(&mut self, hash: u64, key: PyVal) -> Result<bool, SlowPath> {
        self.ensure_capacity_for_insert();
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        let mut first_dummy: Option<usize> = None;
        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                let target = first_dummy.unwrap_or(slot_idx);
                let entry_idx = self.entries.len();
                self.entries.push(SetEntry {
                    hash,
                    key: Some(key),
                });
                self.indices[target] = entry_idx as i32;
                self.len += 1;
                if first_dummy.is_none() {
                    self.used += 1;
                }
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return Ok(true);
            }
            if slot == DUMMY_SLOT {
                if first_dummy.is_none() {
                    first_dummy = Some(slot_idx);
                }
            } else {
                let entry = &self.entries[slot as usize];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match inline_fast_key_eq(ek, key) {
                        Some(true) => return Ok(false),
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// In-place fast remove for inline scalar keys (no `&RuntimeState` borrow required).
    #[inline]
    pub fn remove_inline(&mut self, hash: u64, key: PyVal) -> Result<Option<PyVal>, SlowPath> {
        if self.len == 0 || self.indices.is_empty() {
            return Ok(None);
        }
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                return Ok(None);
            }
            if slot >= 0 {
                let idx = slot as usize;
                let entry = &self.entries[idx];
                if entry.hash == hash
                    && let Some(ek) = entry.key
                {
                    match inline_fast_key_eq(ek, key) {
                        Some(true) => {
                            self.entries[idx].key = None;
                            self.indices[slot_idx] = DUMMY_SLOT;
                            self.len -= 1;
                            self.version = self.version.wrapping_add(1);
                            self.size_version = self.size_version.wrapping_add(1);
                            return Ok(Some(ek));
                        }
                        Some(false) => {}
                        None => return Err(SlowPath),
                    }
                }
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    pub fn pop(&mut self) -> Option<PyVal> {
        while let Some(entry) = self.entries.pop() {
            if let Some(k) = entry.key {
                let popped_idx = self.entries.len() as i32;
                let mask = (self.indices.len() - 1) as u64;
                let mut i = entry.hash & mask;
                let mut perturb = entry.hash;
                loop {
                    let slot = self.indices[i as usize];
                    if slot == popped_idx {
                        self.indices[i as usize] = DUMMY_SLOT;
                        break;
                    }
                    if slot == EMPTY_SLOT {
                        break;
                    }
                    perturb >>= 5;
                    i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
                }
                self.len -= 1;
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return Some(k);
            }
        }
        None
    }

    pub fn clear(&mut self) -> Vec<PyVal> {
        let evicted = self.items_vec();
        self.indices.clear();
        self.entries.clear();
        self.len = 0;
        self.used = 0;
        self.version = self.version.wrapping_add(1);
        if !evicted.is_empty() {
            self.size_version = self.size_version.wrapping_add(1);
        }
        evicted
    }

    pub(super) fn ensure_capacity_for_insert(&mut self) {
        if self.indices.is_empty() {
            self.indices = vec![EMPTY_SLOT; MIN_TABLE_CAP];
            return;
        }
        if (self.used + 1) * 3 >= self.indices.len() * 2 {
            let new_cap = table_cap_for(self.len + 1);
            self.rebuild(new_cap);
        }
    }

    pub fn rebuild(&mut self, new_cap: usize) {
        let cap = new_cap.max(MIN_TABLE_CAP).next_power_of_two();
        let mut new_indices = vec![EMPTY_SLOT; cap];
        let mut new_entries = Vec::with_capacity(self.len);
        let mask = (cap - 1) as u64;
        for entry in self.entries.drain(..) {
            if entry.key.is_none() {
                continue;
            }
            let new_idx = new_entries.len();
            let mut i = entry.hash & mask;
            let mut perturb = entry.hash;
            loop {
                if new_indices[i as usize] == EMPTY_SLOT {
                    new_indices[i as usize] = new_idx as i32;
                    break;
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
            }
            new_entries.push(entry);
        }
        self.indices = new_indices;
        self.entries = new_entries;
        self.len = self.entries.len();
        self.used = self.len;
    }

    pub(super) fn insert_at_new_entry(&mut self, hash: u64, key: PyVal) {
        self.ensure_capacity_for_insert();
        let mask = (self.indices.len() - 1) as u64;
        let mut i = hash & mask;
        let mut perturb = hash;
        let mut first_dummy: Option<usize> = None;
        loop {
            let slot_idx = i as usize;
            let slot = self.indices[slot_idx];
            if slot == EMPTY_SLOT {
                let target = first_dummy.unwrap_or(slot_idx);
                let entry_idx = self.entries.len();
                self.entries.push(SetEntry {
                    hash,
                    key: Some(key),
                });
                self.indices[target] = entry_idx as i32;
                self.len += 1;
                if first_dummy.is_none() {
                    self.used += 1;
                }
                self.version = self.version.wrapping_add(1);
                self.size_version = self.size_version.wrapping_add(1);
                return;
            }
            if slot == DUMMY_SLOT && first_dummy.is_none() {
                first_dummy = Some(slot_idx);
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }
}
