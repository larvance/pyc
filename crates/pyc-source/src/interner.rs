//! Flat-arena, niche-optimized identifier interner with PEP 3131 NFKC normalization.
//!
//! Uses a single contiguous `String` arena + `Vec<u32>` end-offsets + open-addressed linear-probing
//! index table (zero per-symbol heap allocations, zero atomic refcounts, pure safe Rust, `Send + Sync`).

use std::num::NonZeroU32;

use unicode_normalization::UnicodeNormalization;

/// A 4-byte niche-optimized handle to an interned identifier (`Option<SymbolId>` is also 4 bytes).
///
/// Identifiers interned via [`Interner::intern_ident`] are guaranteed to be NFKC-normalized
/// per PEP 3131. Original raw source spelling remains accessible via `&source[node.range()]`.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct SymbolId(NonZeroU32);

impl SymbolId {
    #[inline]
    const fn from_index(index: usize) -> Option<Self> {
        if index >= u32::MAX as usize {
            return None;
        }
        match NonZeroU32::new((index as u32).saturating_add(1)) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    const fn to_index(self) -> usize {
        (self.0.get() - 1) as usize
    }

    /// Returns the raw non-zero 32-bit identifier index.
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0.get()
    }
}

const _: () = assert!(std::mem::size_of::<SymbolId>() == 4);
const _: () = assert!(std::mem::size_of::<Option<SymbolId>>() == 4);

/// Fast non-cryptographic 64-bit FxHash over byte slices.
#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut hash: u64 = 0;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let word = u64::from_ne_bytes(chunk);
        hash = (hash.rotate_left(5) ^ word).wrapping_mul(K);
    }
    for &b in rem {
        hash = (hash.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
    }
    hash
}

/// Flat-arena deduplicating string interner (`Send + Sync`, pure safe Rust).
#[derive(Clone, Debug)]
pub struct Interner {
    /// Contiguous UTF-8 storage for all interned symbols.
    buf: String,
    /// `starts[i]..starts[i + 1]` gives the byte slice of symbol index `i`.
    starts: Vec<u32>,
    /// Power-of-two open-addressed hash table storing `SymbolId::as_u32()` (`0` = empty slot).
    table: Vec<u32>,
}

impl Default for Interner {
    fn default() -> Self {
        Self::with_capacity(16)
    }
}

impl Interner {
    /// Creates an empty `Interner`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an `Interner` with pre-allocated capacity for `capacity` distinct symbols.
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(8);
        let table_len = cap.saturating_mul(2).next_power_of_two().max(16);
        let mut starts = Vec::with_capacity(cap + 1);
        starts.push(0);
        Self {
            buf: String::with_capacity(cap.saturating_mul(10)),
            starts,
            table: vec![0u32; table_len],
        }
    }

    /// Returns the number of distinct interned symbols.
    #[inline]
    pub fn len(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    /// Returns `true` if no symbols have been interned.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn slice_at_index(&self, idx: usize) -> &str {
        let start = self.starts.get(idx).copied().unwrap_or(0) as usize;
        let end = self.starts.get(idx + 1).copied().unwrap_or(0) as usize;
        self.buf.get(start..end).unwrap_or("")
    }

    fn grow_table(&mut self) {
        let new_len = self.table.len().saturating_mul(2).max(16);
        let mask = new_len - 1;
        let mut new_table = vec![0u32; new_len];
        let count = self.len();
        for idx in 0..count {
            let s = self.slice_at_index(idx);
            let mut slot = (hash_bytes(s.as_bytes()) as usize) & mask;
            while new_table[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            new_table[slot] = (idx as u32).saturating_add(1);
        }
        self.table = new_table;
    }

    /// Interns `text` verbatim without Unicode normalization.
    ///
    /// Performs zero heap allocations on hit and appends to the flat arena on miss.
    #[inline]
    pub fn intern(&mut self, text: &str) -> SymbolId {
        // Maintain load factor <= 0.5 for short O(1) probe chains.
        if self.len().saturating_mul(2) >= self.table.len() {
            self.grow_table();
        }
        let mask = self.table.len() - 1;
        let mut slot = (hash_bytes(text.as_bytes()) as usize) & mask;
        loop {
            let entry = self.table[slot];
            if entry == 0 {
                let idx = self.len();
                let id = SymbolId::from_index(idx).unwrap_or(SymbolId(NonZeroU32::MIN));
                self.buf.push_str(text);
                let end = u32::try_from(self.buf.len()).unwrap_or(u32::MAX);
                self.starts.push(end);
                self.table[slot] = id.as_u32();
                return id;
            }
            let idx = (entry - 1) as usize;
            if self.slice_at_index(idx) == text {
                return NonZeroU32::new(entry)
                    .map(SymbolId)
                    .unwrap_or(SymbolId(NonZeroU32::MIN));
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Interns a Python identifier, applying PEP 3131 NFKC normalization on non-ASCII inputs.
    ///
    /// Pure ASCII identifiers take a zero-normalization fast path.
    #[inline]
    pub fn intern_ident(&mut self, raw: &str) -> SymbolId {
        if raw.is_ascii() {
            return self.intern(raw);
        }
        let normalized: String = raw.nfkc().collect();
        self.intern(&normalized)
    }

    /// Resolves a [`SymbolId`] back to its interned `&str`.
    #[inline]
    pub fn resolve(&self, id: SymbolId) -> &str {
        self.slice_at_index(id.to_index())
    }

    /// Looks up `text` without inserting it.
    pub fn get(&self, text: &str) -> Option<SymbolId> {
        let mask = self.table.len().checked_sub(1)?;
        let mut slot = (hash_bytes(text.as_bytes()) as usize) & mask;
        loop {
            let entry = *self.table.get(slot)?;
            if entry == 0 {
                return None;
            }
            if self.slice_at_index((entry - 1) as usize) == text {
                return NonZeroU32::new(entry).map(SymbolId);
            }
            slot = (slot + 1) & mask;
        }
    }
}
