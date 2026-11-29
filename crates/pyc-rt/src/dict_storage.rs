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

use std::ops::Deref;

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use rustc_hash::FxHashMap;

use crate::heap::{PyObject, RuntimeState, dec_ref, with_rt, with_rt_mut};
use crate::ops;
use crate::val::{ObjId, PyVal};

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
        self.entries
            .iter()
            .filter_map(|e| e.key.map(|_| e.val))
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
    pub fn from_fast_pairs(rt: &RuntimeState, pairs: Vec<(PyVal, PyVal)>) -> Self {
        let mut d = Self::with_capacity(pairs.len());
        for (k, v) in pairs {
            if let FastHash::Hash(h) = fast_hash(rt, k) {
                let _ = d.insert_fast(rt, h, k, v);
            } else {
                // Fallback direct append for non-fast keys constructed internally.
                let h = mix64(k.to_bits());
                d.insert_hashed_unchecked(h, k, v);
            }
        }
        d
    }

    /// Inserts a known-unique `(hash, key, val)` without checking equality (internal helper).
    fn insert_hashed_unchecked(&mut self, hash: u64, key: PyVal, val: PyVal) {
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
    pub fn get_str(&self, rt: &RuntimeState, key: &str) -> Option<PyVal> {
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
                    && let Some(PyObject::Str(s)) = rt.get(oid)
                    && s == key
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
    pub fn find_entry_fast(
        &self,
        rt: &RuntimeState,
        hash: u64,
        key: PyVal,
    ) -> Result<Option<usize>, SlowPath> {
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
                    match fast_key_eq(rt, ek, key) {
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
        rt: &RuntimeState,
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
                    match fast_key_eq(rt, ek, key) {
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
        rt: &RuntimeState,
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
                    match fast_key_eq(rt, ek, key) {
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

    fn ensure_capacity_for_insert(&mut self) {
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
    fn insert_at_new_entry(&mut self, hash: u64, key: PyVal, val: PyVal) {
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

    pub fn contains_fast(&self, rt: &RuntimeState, hash: u64, key: PyVal) -> Result<bool, SlowPath> {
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
                    match fast_key_eq(rt, ek, key) {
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
    pub fn insert_fast(&mut self, rt: &RuntimeState, hash: u64, key: PyVal) -> Result<bool, SlowPath> {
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
                    match fast_key_eq(rt, ek, key) {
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

    pub fn remove_fast(
        &mut self,
        rt: &RuntimeState,
        hash: u64,
        key: PyVal,
    ) -> Result<Option<PyVal>, SlowPath> {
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
                    match fast_key_eq(rt, ek, key) {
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

    fn ensure_capacity_for_insert(&mut self) {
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

    fn insert_at_new_entry(&mut self, hash: u64, key: PyVal) {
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

/// Declaration-ordered string-to-`PyVal` map with `O(1)` lookup (used for `PyClass` & `Module` attrs).
#[derive(Clone, Default, Debug)]
pub struct OrderedAttrMap {
    entries: Vec<(String, PyVal)>,
    index: FxHashMap<String, usize>,
}

impl OrderedAttrMap {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_vec(pairs: Vec<(String, PyVal)>) -> Self {
        let mut map = Self {
            entries: Vec::with_capacity(pairs.len()),
            index: FxHashMap::with_capacity_and_hasher(pairs.len(), Default::default()),
        };
        for (k, v) in pairs {
            map.set(k, v);
        }
        map
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<PyVal> {
        self.index.get(key).map(|&idx| self.entries[idx].1)
    }

    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// Sets `key -> val`, returning the previous value if `key` already existed.
    pub fn set(&mut self, key: String, val: PyVal) -> Option<PyVal> {
        if let Some(&idx) = self.index.get(&key) {
            Some(std::mem::replace(&mut self.entries[idx].1, val))
        } else {
            let idx = self.entries.len();
            self.index.insert(key.clone(), idx);
            self.entries.push((key, val));
            None
        }
    }

    /// Removes `key` while preserving declaration order of remaining attributes.
    pub fn remove(&mut self, key: &str) -> Option<PyVal> {
        let idx = self.index.remove(key)?;
        let (_, old) = self.entries.remove(idx);
        for (i, (k, _)) in self.entries.iter().enumerate().skip(idx) {
            self.index.insert(k.clone(), i);
        }
        Some(old)
    }

    #[inline]
    pub fn as_slice(&self) -> &[(String, PyVal)] {
        &self.entries
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<(String, PyVal)> {
        self.entries.clone()
    }

    pub fn push_unchecked(&mut self, key: String, val: PyVal) {
        let _ = self.set(key, val);
    }
}

impl Deref for OrderedAttrMap {
    type Target = [(String, PyVal)];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

impl<'a> IntoIterator for &'a OrderedAttrMap {
    type Item = &'a (String, PyVal);
    type IntoIter = std::slice::Iter<'a, (String, PyVal)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

impl IntoIterator for OrderedAttrMap {
    type Item = (String, PyVal);
    type IntoIter = std::vec::IntoIter<(String, PyVal)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl From<Vec<(String, PyVal)>> for OrderedAttrMap {
    fn from(v: Vec<(String, PyVal)>) -> Self {
        Self::from_vec(v)
    }
}

// =========================================================================
// Deterministic CPython-Consistent Hashing & Fast Key Equality
// =========================================================================

#[inline]
fn table_cap_for(items: usize) -> usize {
    let needed = (items.saturating_mul(3) / 2).saturating_add(1);
    needed.max(MIN_TABLE_CAP).next_power_of_two()
}

/// Fast avalanche mixer (SplitMix64 finalizer).
#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast 64-bit byte-slice hash (FxHash-style 64-bit word folding + finalizer).
#[inline]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for c in chunks {
        let w = u64::from_le_bytes(*c);
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    for &b in rem {
        h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    mix64(h)
}

#[inline]
pub fn hash_i64(n: i64) -> u64 {
    mix64(n as u64)
}

#[inline]
pub fn hash_bigint(b: &BigInt) -> u64 {
    if let Some(n) = b.to_i64() {
        return hash_i64(n);
    }
    let (sign, digits) = b.to_bytes_le();
    let mut h = hash_bytes(&digits);
    if sign == num_bigint::Sign::Minus {
        h = mix64(!h);
    }
    h
}

#[inline]
pub fn hash_f64(f: f64) -> u64 {
    if f.is_nan() {
        return 0x7ff8_0000_0000_0001;
    }
    if f == 0.0 {
        return hash_i64(0);
    }
    // Preserve Python invariant: `1 == 1.0 == True` => `hash(1) == hash(1.0) == hash(True)`.
    if f.is_finite() && f.fract() == 0.0 {
        if f >= (i64::MIN as f64) && f < 9_223_372_036_854_775_808.0 {
            return hash_i64(f as i64);
        }
        // Large integral float: convert exact IEEE-754 mantissa * 2^exp into BigInt so
        // `hash(10**30) == hash(float(10**30))` holds whenever they compare equal.
        let bits = f.to_bits();
        let neg = (bits >> 63) != 0;
        let exp = ((bits >> 52) & 0x7ff) as i32 - 1023 - 52;
        let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
        if (0..=1024).contains(&exp) {
            let mut bi = BigInt::from(mantissa) << (exp as usize);
            if neg {
                bi = -bi;
            }
            return hash_bigint(&bi);
        }
    }
    mix64(f.to_bits() ^ 0x243f_6a88_85a3_08d3)
}

/// Result of attempting to hash a `PyVal` without releasing the runtime lock.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum FastHash {
    Hash(u64),
    Unhashable(&'static str),
    Slow,
}

/// Fast hash for non-heap inline values (`None`, `bool`, inline `int`, `float`).
#[inline]
pub fn inline_fast_hash(v: PyVal) -> Option<u64> {
    if v.as_obj().is_some() {
        return None;
    }
    if let Some(n) = v.as_inline_int() {
        return Some(hash_i64(n));
    }
    if let Some(b) = v.as_bool() {
        return Some(hash_i64(i64::from(b)));
    }
    if let Some(f) = v.as_float() {
        return Some(hash_f64(f));
    }
    if v.is_none() {
        return Some(0x9e37_79b9_7f4a_7c15);
    }
    Some(mix64(v.to_bits()))
}

/// Fast key equality for two non-heap inline values (returns `None` if either is a heap object).
#[inline]
pub fn inline_fast_key_eq(a: PyVal, b: PyVal) -> Option<bool> {
    if a == b {
        return Some(true);
    }
    if a.as_obj().is_some() || b.as_obj().is_some() {
        return None;
    }
    if a.is_none() || b.is_none() {
        return Some(false);
    }
    let a_int = a
        .as_inline_int()
        .or_else(|| a.as_bool().map(i64::from));
    let b_int = b
        .as_inline_int()
        .or_else(|| b.as_bool().map(i64::from));
    if let (Some(na), Some(nb)) = (a_int, b_int) {
        return Some(na == nb);
    }
    let a_f = a.as_float().or_else(|| a_int.map(|n| n as f64));
    let b_f = b.as_float().or_else(|| b_int.map(|n| n as f64));
    if let (Some(fa), Some(fb)) = (a_f, b_f) {
        if fa.is_nan() || fb.is_nan() {
            return Some(false);
        }
        return Some(fa == fb);
    }
    Some(false)
}

/// Computes a fast hash without calling user Python code when possible.
#[inline]
pub fn fast_hash(rt: &RuntimeState, v: PyVal) -> FastHash {
    if let Some(h) = inline_fast_hash(v) {
        return FastHash::Hash(h);
    }
    let Some(oid) = v.as_obj() else {
        return FastHash::Hash(mix64(v.to_bits()));
    };
    match rt.get(oid) {
        Some(PyObject::BigInt(b)) => FastHash::Hash(hash_bigint(b)),
        Some(PyObject::Complex(re, im)) => {
            if *im == 0.0 {
                FastHash::Hash(hash_f64(*re))
            } else {
                FastHash::Hash(mix64(hash_f64(*re) ^ hash_f64(*im).wrapping_mul(1_000_003)))
            }
        }
        Some(PyObject::Str(s)) => FastHash::Hash(s.cached_hash()),
        Some(PyObject::Bytes(b)) => FastHash::Hash(hash_bytes(b)),
        Some(PyObject::Tuple(elts)) => {
            let mut acc: u64 = 0x3456_789a_bcde_f012 ^ (elts.len() as u64);
            for &e in elts {
                match fast_hash(rt, e) {
                    FastHash::Hash(eh) => {
                        acc = mix64(acc.wrapping_mul(0x517c_c1b7_2722_0a95) ^ eh);
                    }
                    other => return other,
                }
            }
            FastHash::Hash(acc)
        }
        Some(PyObject::Range { start, stop, step }) => {
            let len = if (*step > 0 && *start < *stop) || (*step < 0 && *start > *stop) {
                if *step > 0 {
                    (*stop - *start - 1) / *step + 1
                } else {
                    (*start - *stop - 1) / (-*step) + 1
                }
            } else {
                0
            };
            let h = if len == 0 {
                hash_i64(0)
            } else if len == 1 {
                mix64(hash_i64(1) ^ hash_i64(*start))
            } else {
                mix64(hash_i64(len) ^ hash_i64(*start).rotate_left(17) ^ hash_i64(*step))
            };
            FastHash::Hash(h)
        }
        Some(PyObject::List(_)) => FastHash::Unhashable("list"),
        Some(PyObject::Dict(_)) => FastHash::Unhashable("dict"),
        Some(PyObject::Set(_)) => FastHash::Unhashable("set"),
        Some(PyObject::DictView { kind, .. }) => FastHash::Unhashable(kind.type_name()),
        Some(PyObject::Slice { .. }) => FastHash::Unhashable("slice"),
        Some(PyObject::Instance(_)) | Some(PyObject::NativeObj { .. }) => FastHash::Slow,
        _ => FastHash::Hash(mix64(oid.0 as u64)),
    }
}

/// Fast lock-held key equality (`Some(bool)` for built-in types, `None` when Python `__eq__` is needed).
pub fn fast_key_eq(rt: &RuntimeState, a: PyVal, b: PyVal) -> Option<bool> {
    // In Python dict/set keys, identity (`a is b`) always implies key match (even for `float('nan')`).
    if a == b {
        return Some(true);
    }
    // Check if either is a custom object that may override `__eq__`.
    if let Some(oa) = a.as_obj()
        && matches!(
            rt.get(oa),
            Some(PyObject::Instance(_) | PyObject::NativeObj { .. })
        )
    {
        return None;
    }
    if let Some(ob) = b.as_obj()
        && matches!(
            rt.get(ob),
            Some(PyObject::Instance(_) | PyObject::NativeObj { .. })
        )
    {
        return None;
    }

    // Fast numeric cross-type equality (`int` / `bool` / `float` / `BigInt`).
    if let (Some(na), Some(nb)) = (rt.as_i64(a), rt.as_i64(b)) {
        return Some(na == nb);
    }
    if !a.is_float()
        && !b.is_float()
        && let (Some(ia), Some(ib)) = (rt.as_bigint(a), rt.as_bigint(b))
    {
        return Some(ia == ib);
    }
    if (a.is_float() || b.is_float())
        && let (Some(fa), Some(fb)) = (rt.as_f64(a), rt.as_f64(b))
    {
        if fa.is_nan() || fb.is_nan() {
            return Some(false);
        }
        return Some(fa == fb);
    }
    if a.is_none() || b.is_none() {
        return Some(false);
    }
    let (Some(oa), Some(ob)) = (a.as_obj(), b.as_obj()) else {
        return Some(false);
    };
    match (rt.get(oa), rt.get(ob)) {
        (Some(PyObject::Str(sa)), Some(PyObject::Str(sb))) => Some(sa == sb),
        (Some(PyObject::Bytes(ba)), Some(PyObject::Bytes(bb))) => Some(ba == bb),
        (Some(PyObject::BigInt(ia)), Some(PyObject::BigInt(ib))) => Some(ia == ib),
        (Some(PyObject::Complex(ar, ai)), Some(PyObject::Complex(br, bi))) => {
            Some(*ar == *br && *ai == *bi)
        }
        (Some(PyObject::Tuple(ta)), Some(PyObject::Tuple(tb))) => {
            if ta.len() != tb.len() {
                return Some(false);
            }
            for (&ea, &eb) in ta.iter().zip(tb.iter()) {
                match fast_key_eq(rt, ea, eb) {
                    Some(true) => {}
                    Some(false) => return Some(false),
                    None => return None,
                }
            }
            Some(true)
        }
        _ => Some(false),
    }
}

/// Computes Python `hash(v)` (handling custom `__hash__`, `Tuple` of custom objects, and
/// `TypeError: unhashable type`). Returns `None` if an exception was set.
pub fn py_hash_u64(v: PyVal) -> Option<u64> {
    let fast = with_rt(|rt| fast_hash(rt, v));
    match fast {
        FastHash::Hash(h) => Some(h),
        FastHash::Unhashable(ty) => {
            with_rt_mut(|rt| rt.raise_msg("TypeError", format!("unhashable type: '{ty}'")));
            None
        }
        FastHash::Slow => py_hash_slow(v),
    }
}

fn py_hash_slow(v: PyVal) -> Option<u64> {
    // Recursive tuple containing custom objects.
    let tuple_elts = with_rt(|rt| {
        v.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Tuple(elts)) => Some(elts.clone()),
            _ => None,
        })
    });
    if let Some(elts) = tuple_elts {
        let mut acc: u64 = 0x3456_789a_bcde_f012 ^ (elts.len() as u64);
        for e in elts {
            let eh = py_hash_u64(e)?;
            acc = mix64(acc.wrapping_mul(0x517c_c1b7_2722_0a95) ^ eh);
        }
        return Some(acc);
    }

    // NativeObj with optional `__hash__`.
    let native_hash = with_rt(|rt| {
        v.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__hash__")
                .map(|(_, f)| *f),
            _ => None,
        })
    });
    if let Some(hfn) = native_hash {
        if hfn.is_none() {
            with_rt_mut(|rt| rt.raise_msg("TypeError", "unhashable type"));
            return None;
        }
        let res = ops::call_value(hfn, &[], &[]);
        if ops::has_exc() {
            return None;
        }
        return with_rt(|rt| {
            rt.as_i64(res)
                .map(|n| n as u64)
                .or_else(|| rt.as_bigint(res).map(|b| hash_bigint(&b)))
        });
    }

    // User Instance: walk MRO — if a class defines `__hash__` use it (`None` => unhashable);
    // if a class defines `__eq__` without `__hash__`, CPython marks it unhashable.
    enum InstHashPlan {
        Call(PyVal),
        Unhashable(String),
        Identity(u64),
    }
    let plan = with_rt(|rt| {
        let Some(oid) = v.as_obj() else {
            return InstHashPlan::Identity(mix64(v.to_bits()));
        };
        let Some(PyObject::Instance(inst)) = rt.get(oid) else {
            return InstHashPlan::Identity(mix64(oid.0 as u64));
        };
        let cname = inst
            .class
            .as_obj()
            .and_then(|cid| match rt.get(cid) {
                Some(PyObject::Class(c)) => Some(c.name.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "object".to_owned());

        let mro = rt.class_mro(inst.class);
        for cur in mro {
            if let Some(cid) = cur.as_obj()
                && let Some(PyObject::Class(mc)) = rt.get(cid)
            {
                if let Some(h) = mc.attrs.get("__hash__") {
                    if h.is_none() {
                        return InstHashPlan::Unhashable(cname);
                    }
                    return InstHashPlan::Call(h);
                }
                if let Some(eq_fn) = mc.attrs.get("__eq__")
                    && !eq_fn.is_none()
                {
                    return InstHashPlan::Unhashable(cname);
                }
            }
        }
        InstHashPlan::Identity(mix64(oid.0 as u64))
    });

    match plan {
        InstHashPlan::Identity(h) => Some(h),
        InstHashPlan::Unhashable(cname) => {
            with_rt_mut(|rt| rt.raise_msg("TypeError", format!("unhashable type: '{cname}'")));
            None
        }
        InstHashPlan::Call(hfn) => {
            let res = ops::call_value(hfn, &[v], &[]);
            if ops::has_exc() {
                return None;
            }
            let maybe_h = with_rt(|rt| {
                rt.as_i64(res)
                    .map(|n| n as u64)
                    .or_else(|| rt.as_bigint(res).map(|b| hash_bigint(&b)))
            });
            if let Some(h) = maybe_h {
                Some(h)
            } else {
                with_rt_mut(|rt| {
                    rt.raise_msg("TypeError", "__hash__ method should return an integer");
                });
                None
            }
        }
    }
}

// =========================================================================
// High-Level Re-Entrancy-Safe Dict & Set Operations (O(1) Fast Path + Slow Fallback)
// =========================================================================

#[derive(Copy, Clone)]
pub(crate) enum FastPathErr {
    NotDict,
    Unhashable(&'static str),
    Slow(Option<u64>),
}

/// Lock-held O(1) dictionary lookup on an already-fetched `&PyDict`.
#[inline]
pub(crate) fn dict_get_in_rt(
    rt: &RuntimeState,
    d: &PyDict,
    key: PyVal,
) -> Result<Option<PyVal>, FastPathErr> {
    match fast_hash(rt, key) {
        FastHash::Hash(h) => match d.find_entry_fast(rt, h, key) {
            Ok(Some(idx)) => Ok(Some(d.entries[idx].val)),
            Ok(None) => Ok(None),
            Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
        },
        FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
        FastHash::Slow => Err(FastPathErr::Slow(None)),
    }
}

/// Finishes a `dict_get_in_rt` call outside the runtime lock (handles `TypeError` / slow `__eq__`).
#[inline]
pub(crate) fn dict_get_finish(
    did: ObjId,
    key: PyVal,
    fast: Result<Option<PyVal>, FastPathErr>,
) -> Result<Option<PyVal>, PyExc> {
    match fast {
        Ok(res) => Ok(res),
        Err(FastPathErr::NotDict) => Ok(None),
        Err(FastPathErr::Unhashable(ty)) => {
            with_rt_mut(|rt| rt.raise_msg("TypeError", format!("unhashable type: '{ty}'")));
            Err(PyExc)
        }
        Err(FastPathErr::Slow(known_hash)) => {
            let hash = match known_hash {
                Some(h) => h,
                None => py_hash_u64(key).ok_or(PyExc)?,
            };
            dict_get_slow(did, hash, key)
        }
    }
}

/// O(1) dictionary lookup (`d.get(key)`). Returns `Ok(Some(val))`, `Ok(None)`, or `Err(PyExc)` on exception.
#[inline]
pub fn dict_get(did: ObjId, key: PyVal) -> Result<Option<PyVal>, PyExc> {
    let fast = with_rt(|rt| {
        let Some(PyObject::Dict(d)) = rt.get(did) else {
            return Err(FastPathErr::NotDict);
        };
        dict_get_in_rt(rt, d, key)
    });
    dict_get_finish(did, key, fast)
}

fn dict_get_slow(did: ObjId, hash: u64, key: PyVal) -> Result<Option<PyVal>, PyExc> {
    // Re-entrant probe loop: snapshot candidate `(ek, val)` matching `hash` and call `ops::py_eq` outside lock.
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<(PyVal, PyVal)>) = with_rt(|rt| {
            let Some(PyObject::Dict(d)) = rt.get(did) else {
                return (0, Vec::new());
            };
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
                    let e = &d.entries[slot as usize];
                    if e.hash == hash
                        && let Some(ek) = e.key
                    {
                        cands.push((ek, e.val));
                    }
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
            }
            (d.version, cands)
        });
        for (ek, ev) in candidates {
            if ek == key || ops::py_eq(ek, key) {
                if ops::has_exc() {
                    return Err(PyExc);
                }
                return Ok(Some(ev));
            }
            if ops::has_exc() {
                return Err(PyExc);
            }
            let cur_ver = with_rt(|rt| match rt.get(did) {
                Some(PyObject::Dict(d)) => d.version,
                _ => ver,
            });
            if cur_ver != ver {
                break; // Dict mutated during `__eq__`; restart probe cleanly.
            }
        }
        let cur_ver = with_rt(|rt| match rt.get(did) {
            Some(PyObject::Dict(d)) => d.version,
            _ => ver,
        });
        if cur_ver == ver {
            return Ok(None);
        }
    }
    Ok(None)
}

/// Lock-held O(1) dictionary insertion/update (`d[key] = val`), using an in-place fast path
/// for inline scalar keys without `std::mem::take`. Returns `Ok(Some(old_val))` on replacement.
#[inline]
pub(crate) fn dict_set_in_rt(
    rt: &mut RuntimeState,
    did: ObjId,
    key: PyVal,
    val: PyVal,
) -> Result<Option<PyVal>, FastPathErr> {
    if let Some(h) = inline_fast_hash(key) {
        let Some(PyObject::Dict(d)) = rt.get_mut(did) else {
            return Err(FastPathErr::NotDict);
        };
        match d.insert_inline(h, key, val) {
            Ok(DictInsertResult::Inserted) => {
                if val.as_obj().is_some() {
                    rt.inc_ref_val(val);
                }
                return Ok(None);
            }
            Ok(DictInsertResult::Replaced(old)) => {
                if val.as_obj().is_some() {
                    rt.inc_ref_val(val);
                }
                return Ok(Some(old));
            }
            Err(SlowPath) => {
                // Colliding stored key is a heap object (e.g. BigInt or custom __eq__); fall through.
            }
        }
    }
    let fh = fast_hash(rt, key);
    match fh {
        FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
        FastHash::Slow => Err(FastPathErr::Slow(None)),
        FastHash::Hash(h) => {
            let Some(mut d) = (match rt.get_mut(did) {
                Some(PyObject::Dict(d)) => Some(std::mem::take(d)),
                _ => None,
            }) else {
                return Err(FastPathErr::NotDict);
            };
            let res = d.insert_fast(rt, h, key, val);
            if let Some(PyObject::Dict(slot)) = rt.get_mut(did) {
                *slot = d;
            }
            match res {
                Ok(DictInsertResult::Inserted) => {
                    rt.inc_ref_val(key);
                    rt.inc_ref_val(val);
                    Ok(None)
                }
                Ok(DictInsertResult::Replaced(old)) => {
                    rt.inc_ref_val(val);
                    Ok(Some(old))
                }
                Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
            }
        }
    }
}

/// Finishes a `dict_set_in_rt` call outside the runtime lock.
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
            with_rt_mut(|rt| rt.raise_msg("TypeError", format!("unhashable type: '{ty}'")));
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
    let fast = with_rt_mut(|rt| dict_set_in_rt(rt, did, key, val));
    dict_set_finish(did, key, val, fast)
}

fn dict_set_slow(did: ObjId, hash: u64, key: PyVal, val: PyVal) -> Result<(), PyExc> {
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<(usize, PyVal)>) = with_rt(|rt| {
            let Some(PyObject::Dict(d)) = rt.get(did) else {
                return (0, Vec::new());
            };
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
            let cur_ver = with_rt(|rt| match rt.get(did) {
                Some(PyObject::Dict(d)) => d.version,
                _ => ver,
            });
            if cur_ver != ver {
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

        let evicted = with_rt_mut(|rt| {
            let Some(PyObject::Dict(d)) = rt.get_mut(did) else {
                return None;
            };
            if d.version != ver {
                return None;
            }
            if let Some(idx) = matched_idx {
                let old = std::mem::replace(&mut d.entries[idx].val, val);
                d.version = d.version.wrapping_add(1);
                rt.inc_ref_val(val);
                Some(Some(old))
            } else {
                d.insert_at_new_entry(hash, key, val);
                rt.inc_ref_val(key);
                rt.inc_ref_val(val);
                Some(None)
            }
        });
        if let Some(maybe_old) = evicted {
            if let Some(old) = maybe_old {
                dec_ref(old);
            }
            return Ok(());
        }
    }
    Ok(())
}

/// Lock-held O(1) dictionary removal (`del d[key]` / `d.pop(key)`).
#[inline]
pub(crate) fn dict_remove_in_rt(
    rt: &mut RuntimeState,
    did: ObjId,
    key: PyVal,
) -> Result<Option<(PyVal, PyVal)>, FastPathErr> {
    if let Some(h) = inline_fast_hash(key) {
        let Some(PyObject::Dict(d)) = rt.get_mut(did) else {
            return Err(FastPathErr::NotDict);
        };
        if let Ok(removed) = d.remove_inline(h, key) {
            return Ok(removed);
        }
    }
    let fh = fast_hash(rt, key);
    match fh {
        FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
        FastHash::Slow => Err(FastPathErr::Slow(None)),
        FastHash::Hash(h) => {
            let Some(mut d) = (match rt.get_mut(did) {
                Some(PyObject::Dict(d)) => Some(std::mem::take(d)),
                _ => None,
            }) else {
                return Err(FastPathErr::NotDict);
            };
            let res = d.remove_fast(rt, h, key);
            if let Some(PyObject::Dict(slot)) = rt.get_mut(did) {
                *slot = d;
            }
            match res {
                Ok(removed) => Ok(removed),
                Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
            }
        }
    }
}

/// Finishes a `dict_remove_in_rt` call outside the runtime lock.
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
            with_rt_mut(|rt| rt.raise_msg("TypeError", format!("unhashable type: '{ty}'")));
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
    let fast = with_rt_mut(|rt| dict_remove_in_rt(rt, did, key));
    dict_remove_finish(did, key, fast)
}

fn dict_remove_slow(did: ObjId, hash: u64, key: PyVal) -> Result<Option<PyVal>, PyExc> {
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<(usize, usize, PyVal)>) = with_rt(|rt| {
            let Some(PyObject::Dict(d)) = rt.get(did) else {
                return (0, Vec::new());
            };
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
            let cur_ver = with_rt(|rt| match rt.get(did) {
                Some(PyObject::Dict(d)) => d.version,
                _ => ver,
            });
            if cur_ver != ver {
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
        let removed = with_rt_mut(|rt| {
            let Some(PyObject::Dict(d)) = rt.get_mut(did) else {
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
        });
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

/// Lock-held O(1) set membership test on an already-fetched `&PySet`.
#[inline]
pub(crate) fn set_contains_in_rt(
    rt: &RuntimeState,
    s: &PySet,
    key: PyVal,
) -> Result<bool, FastPathErr> {
    match fast_hash(rt, key) {
        FastHash::Hash(h) => match s.contains_fast(rt, h, key) {
            Ok(b) => Ok(b),
            Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
        },
        FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
        FastHash::Slow => Err(FastPathErr::Slow(None)),
    }
}

/// Finishes a `set_contains_in_rt` call outside the runtime lock.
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
            with_rt_mut(|rt| rt.raise_msg("TypeError", format!("unhashable type: '{ty}'")));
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
    let fast = with_rt(|rt| {
        let Some(PyObject::Set(s)) = rt.get(sid) else {
            return Err(FastPathErr::NotDict);
        };
        set_contains_in_rt(rt, s, key)
    });
    set_contains_finish(sid, key, fast)
}

fn set_contains_slow(sid: ObjId, hash: u64, key: PyVal) -> Result<bool, PyExc> {
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<PyVal>) = with_rt(|rt| {
            let Some(PyObject::Set(s)) = rt.get(sid) else {
                return (0, Vec::new());
            };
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
            let cur_ver = with_rt(|rt| match rt.get(sid) {
                Some(PyObject::Set(s)) => s.version,
                _ => ver,
            });
            if cur_ver != ver {
                break;
            }
        }
        let cur_ver = with_rt(|rt| match rt.get(sid) {
            Some(PyObject::Set(s)) => s.version,
            _ => ver,
        });
        if cur_ver == ver {
            return Ok(false);
        }
    }
    Ok(false)
}

/// O(1) set insertion (`s.add(key)`).
pub fn set_add(sid: ObjId, key: PyVal) -> Result<(), PyExc> {
    let fast = with_rt_mut(|rt| {
        if let Some(h) = inline_fast_hash(key) {
            let Some(PyObject::Set(s)) = rt.get_mut(sid) else {
                return Err(FastPathErr::NotDict);
            };
            if s.insert_inline(h, key).is_ok() {
                return Ok(());
            }
        }
        let fh = fast_hash(rt, key);
        match fh {
            FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
            FastHash::Slow => Err(FastPathErr::Slow(None)),
            FastHash::Hash(h) => {
                let Some(mut s) = (match rt.get_mut(sid) {
                    Some(PyObject::Set(s)) => Some(std::mem::take(s)),
                    _ => None,
                }) else {
                    return Err(FastPathErr::NotDict);
                };
                let res = s.insert_fast(rt, h, key);
                if let Some(PyObject::Set(slot)) = rt.get_mut(sid) {
                    *slot = s;
                }
                match res {
                    Ok(inserted) => {
                        if inserted {
                            rt.inc_ref_val(key);
                        }
                        Ok(())
                    }
                    Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
                }
            }
        }
    });

    match fast {
        Ok(()) | Err(FastPathErr::NotDict) => Ok(()),
        Err(FastPathErr::Unhashable(ty)) => {
            with_rt_mut(|rt| rt.raise_msg("TypeError", format!("unhashable type: '{ty}'")));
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
            with_rt_mut(|rt| {
                if let Some(PyObject::Set(s)) = rt.get_mut(sid) {
                    s.insert_at_new_entry(hash, key);
                    rt.inc_ref_val(key);
                }
            });
            Ok(())
        }
    }
}

/// O(1) set removal (`s.remove(key)` / `s.discard(key)`). Returns `Ok(true)` if removed.
pub fn set_remove(sid: ObjId, key: PyVal) -> Result<bool, PyExc> {
    let fast = with_rt_mut(|rt| {
        if let Some(h) = inline_fast_hash(key) {
            let Some(PyObject::Set(s)) = rt.get_mut(sid) else {
                return Err(FastPathErr::NotDict);
            };
            if let Ok(removed) = s.remove_inline(h, key) {
                return Ok(removed);
            }
        }
        let fh = fast_hash(rt, key);
        match fh {
            FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
            FastHash::Slow => Err(FastPathErr::Slow(None)),
            FastHash::Hash(h) => {
                let Some(mut s) = (match rt.get_mut(sid) {
                    Some(PyObject::Set(s)) => Some(std::mem::take(s)),
                    _ => None,
                }) else {
                    return Err(FastPathErr::NotDict);
                };
                let res = s.remove_fast(rt, h, key);
                if let Some(PyObject::Set(slot)) = rt.get_mut(sid) {
                    *slot = s;
                }
                match res {
                    Ok(removed) => Ok(removed),
                    Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
                }
            }
        }
    });

    match fast {
        Ok(Some(ek)) => {
            if ek.as_obj().is_some() {
                dec_ref(ek);
            }
            Ok(true)
        }
        Ok(None) | Err(FastPathErr::NotDict) => Ok(false),
        Err(FastPathErr::Unhashable(ty)) => {
            with_rt_mut(|rt| rt.raise_msg("TypeError", format!("unhashable type: '{ty}'")));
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

fn set_remove_slow(sid: ObjId, hash: u64, key: PyVal) -> Result<bool, PyExc> {
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<(usize, usize, PyVal)>) = with_rt(|rt| {
            let Some(PyObject::Set(s)) = rt.get(sid) else {
                return (0, Vec::new());
            };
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
            let cur_ver = with_rt(|rt| match rt.get(sid) {
                Some(PyObject::Set(s)) => s.version,
                _ => ver,
            });
            if cur_ver != ver {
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
        let removed = with_rt_mut(|rt| {
            let Some(PyObject::Set(s)) = rt.get_mut(sid) else {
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
        });
        if let Some(ek) = removed {
            dec_ref(ek);
            return Ok(true);
        }
    }
    Ok(false)
}

/// Allocates a new `PyObject::Dict` populated from `items` (re-entrancy safe).
pub fn alloc_dict_from_pairs(pairs: Vec<(PyVal, PyVal)>) -> PyVal {
    let dict = with_rt_mut(|rt| rt.alloc(PyObject::Dict(PyDict::with_capacity(pairs.len()))));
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
    let set = with_rt_mut(|rt| rt.alloc(PyObject::Set(PySet::with_capacity(items.len()))));
    if let Some(sid) = set.as_obj() {
        for item in items {
            if set_add(sid, item).is_err() {
                return PyVal::NONE;
            }
        }
    }
    set
}

/// O(N) dictionary equality (`d1 == d2`) using hash probing on `bid`.
pub fn dict_eq(aid: ObjId, bid: ObjId) -> bool {
    if aid == bid {
        return true;
    }
    let pairs = with_rt(|rt| match (rt.get(aid), rt.get(bid)) {
        (Some(PyObject::Dict(a)), Some(PyObject::Dict(b))) if a.len == b.len => Some(a.pairs_vec()),
        _ => None,
    });
    let Some(pairs) = pairs else {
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

/// O(N) set equality (`s1 == s2`) using hash probing on `bid`.
pub fn set_eq(aid: ObjId, bid: ObjId) -> bool {
    if aid == bid {
        return true;
    }
    let items = with_rt(|rt| match (rt.get(aid), rt.get(bid)) {
        (Some(PyObject::Set(a)), Some(PyObject::Set(b))) if a.len == b.len => Some(a.items_vec()),
        _ => None,
    });
    let Some(items) = items else {
        return false;
    };
    for x in items {
        match set_contains(bid, x) {
            Ok(true) => {}
            _ => return false,
        }
    }
    true
}

/// O(N) subset check (`a <= b`) for two sets.
pub fn set_issubset(aid: ObjId, bid: ObjId) -> bool {
    if aid == bid {
        return true;
    }
    let items = with_rt(|rt| match (rt.get(aid), rt.get(bid)) {
        (Some(PyObject::Set(a)), Some(PyObject::Set(b))) if a.len <= b.len => Some(a.items_vec()),
        _ => None,
    });
    let Some(items) = items else {
        return false;
    };
    for x in items {
        match set_contains(bid, x) {
            Ok(true) => {}
            _ => return false,
        }
    }
    true
}

/// O(N) disjointness check (`s.isdisjoint(iterable)`).
pub fn set_isdisjoint_iter(sid: ObjId, other: PyVal) -> bool {
    let items = ops::collect_iterable(other);
    if ops::has_exc() {
        return false;
    }
    for x in items {
        match set_contains(sid, x) {
            Ok(true) => return false,
            Ok(false) => {}
            Err(PyExc) => return false,
        }
    }
    true
}

/// O(N) set algebra (`|`, `&`, `-`, `^`) between two `PySet` objects.
pub fn set_binop(op: u8, aid: ObjId, bid: ObjId) -> PyVal {
    match op {
        ops::BINOP_BITOR => {
            let mut out = with_rt(|rt| match rt.get(aid) {
                Some(PyObject::Set(a)) => a.clone(),
                _ => PySet::new(),
            });
            let _ = &mut out;
            let res = with_rt_mut(|rt| rt.alloc(PyObject::Set(out)));
            let b_items = with_rt(|rt| match rt.get(bid) {
                Some(PyObject::Set(b)) => b.items_vec(),
                _ => Vec::new(),
            });
            if let Some(rid) = res.as_obj() {
                for x in b_items {
                    if set_add(rid, x).is_err() {
                        return PyVal::NONE;
                    }
                }
            }
            res
        }
        ops::BINOP_BITAND => {
            let (small_id, big_id) = with_rt(|rt| {
                let la = match rt.get(aid) {
                    Some(PyObject::Set(a)) => a.len,
                    _ => 0,
                };
                let lb = match rt.get(bid) {
                    Some(PyObject::Set(b)) => b.len,
                    _ => 0,
                };
                if la <= lb { (aid, bid) } else { (bid, aid) }
            });
            let small_items = with_rt(|rt| match rt.get(small_id) {
                Some(PyObject::Set(s)) => s.items_vec(),
                _ => Vec::new(),
            });
            let res = with_rt_mut(|rt| rt.alloc(PyObject::Set(PySet::new())));
            if let Some(rid) = res.as_obj() {
                for x in small_items {
                    match set_contains(big_id, x) {
                        Ok(true) => {
                            if set_add(rid, x).is_err() {
                                return PyVal::NONE;
                            }
                        }
                        Ok(false) => {}
                        Err(PyExc) => return PyVal::NONE,
                    }
                }
            }
            res
        }
        ops::BINOP_SUB => {
            let a_items = with_rt(|rt| match rt.get(aid) {
                Some(PyObject::Set(a)) => a.items_vec(),
                _ => Vec::new(),
            });
            let res = with_rt_mut(|rt| rt.alloc(PyObject::Set(PySet::new())));
            if let Some(rid) = res.as_obj() {
                for x in a_items {
                    match set_contains(bid, x) {
                        Ok(false) => {
                            if set_add(rid, x).is_err() {
                                return PyVal::NONE;
                            }
                        }
                        Ok(true) => {}
                        Err(PyExc) => return PyVal::NONE,
                    }
                }
            }
            res
        }
        ops::BINOP_BITXOR => {
            let a_items = with_rt(|rt| match rt.get(aid) {
                Some(PyObject::Set(a)) => a.items_vec(),
                _ => Vec::new(),
            });
            let b_items = with_rt(|rt| match rt.get(bid) {
                Some(PyObject::Set(b)) => b.items_vec(),
                _ => Vec::new(),
            });
            let res = with_rt_mut(|rt| rt.alloc(PyObject::Set(PySet::new())));
            if let Some(rid) = res.as_obj() {
                for x in a_items {
                    match set_contains(bid, x) {
                        Ok(false) => {
                            if set_add(rid, x).is_err() {
                                return PyVal::NONE;
                            }
                        }
                        Ok(true) => {}
                        Err(PyExc) => return PyVal::NONE,
                    }
                }
                for y in b_items {
                    match set_contains(aid, y) {
                        Ok(false) => {
                            if set_add(rid, y).is_err() {
                                return PyVal::NONE;
                            }
                        }
                        Ok(true) => {}
                        Err(PyExc) => return PyVal::NONE,
                    }
                }
            }
            res
        }
        _ => PyVal::NONE,
    }
}

/// Checks membership (`needle in view`) on a live `PyObject::DictView`.
pub fn dict_view_contains(dict_id: ObjId, kind: DictViewKind, needle: PyVal) -> bool {
    match kind {
        DictViewKind::Keys => dict_get(dict_id, needle).ok().flatten().is_some(),
        DictViewKind::Values => {
            let vals = with_rt(|rt| match rt.get(dict_id) {
                Some(PyObject::Dict(d)) => d.values_vec(),
                _ => Vec::new(),
            });
            vals.into_iter().any(|v| ops::py_eq(needle, v))
        }
        DictViewKind::Items => {
            let kv = with_rt(|rt| {
                needle.as_obj().and_then(|nid| match rt.get(nid) {
                    Some(PyObject::Tuple(elts)) if elts.len() == 2 => Some((elts[0], elts[1])),
                    _ => None,
                })
            });
            let Some((k, v)) = kv else {
                return false;
            };
            match dict_get(dict_id, k) {
                Ok(Some(found)) => ops::py_eq(found, v),
                Ok(None) | Err(PyExc) => false,
            }
        }
    }
}

/// Materializes a set-like `DictView` (`Keys` or `Items`) or `Set` or arbitrary iterable into a `PySet`.
pub fn materialize_as_set(val: PyVal) -> Option<ObjId> {
    enum Source {
        ExistingSet(ObjId),
        DictKeys(ObjId),
        DictItems(ObjId),
        Iterable,
    }
    let src = with_rt(|rt| {
        let Some(oid) = val.as_obj() else {
            return Source::Iterable;
        };
        match rt.get(oid) {
            Some(PyObject::Set(_)) => Source::ExistingSet(oid),
            Some(PyObject::DictView {
                dict_id,
                kind: DictViewKind::Keys,
            }) => Source::DictKeys(*dict_id),
            Some(PyObject::DictView {
                dict_id,
                kind: DictViewKind::Items,
            }) => Source::DictItems(*dict_id),
            _ => Source::Iterable,
        }
    });
    match src {
        Source::ExistingSet(sid) => Some(sid),
        Source::DictKeys(did) => {
            let keys = with_rt(|rt| match rt.get(did) {
                Some(PyObject::Dict(d)) => d.keys_vec(),
                _ => Vec::new(),
            });
            let s = alloc_set_from_items(keys);
            if ops::has_exc() { None } else { s.as_obj() }
        }
        Source::DictItems(did) => {
            let pairs = with_rt(|rt| match rt.get(did) {
                Some(PyObject::Dict(d)) => d.pairs_vec(),
                _ => Vec::new(),
            });
            let tups: Vec<PyVal> = with_rt_mut(|rt| {
                pairs
                    .into_iter()
                    .map(|(k, v)| rt.alloc(PyObject::Tuple(vec![k, v])))
                    .collect()
            });
            let s = alloc_set_from_items(tups);
            if ops::has_exc() { None } else { s.as_obj() }
        }
        Source::Iterable => {
            let items = ops::collect_iterable(val);
            if ops::has_exc() {
                return None;
            }
            let s = alloc_set_from_items(items);
            if ops::has_exc() { None } else { s.as_obj() }
        }
    }
}

/// Set-like equality between a `DictView` (`Keys` or `Items`) and another set or `DictView`.
pub fn set_like_eq(a: PyVal, b: PyVal) -> bool {
    let (Some(sa), Some(sb)) = (materialize_as_set(a), materialize_as_set(b)) else {
        ops::clear_exc();
        return false;
    };
    set_eq(sa, sb)
}

/// Set-like comparison (`<`, `<=`, `>`, `>=`) for sets and `DictView` (`Keys`/`Items`).
pub fn set_like_cmp(op: u8, a: PyVal, b: PyVal) -> Option<bool> {
    let sa = materialize_as_set(a)?;
    let sb = materialize_as_set(b)?;
    let (la, lb) = with_rt(|rt| {
        let la = match rt.get(sa) {
            Some(PyObject::Set(s)) => s.len,
            _ => 0,
        };
        let lb = match rt.get(sb) {
            Some(PyObject::Set(s)) => s.len,
            _ => 0,
        };
        (la, lb)
    });
    Some(match op {
        ops::CMP_LTE => set_issubset(sa, sb),
        ops::CMP_LT => la < lb && set_issubset(sa, sb),
        ops::CMP_GTE => set_issubset(sb, sa),
        ops::CMP_GT => la > lb && set_issubset(sb, sa),
        _ => false,
    })
}

