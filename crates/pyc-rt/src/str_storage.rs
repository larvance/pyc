//! Phase 23 High-Performance String Storage (`PyStr`):
//! - 7-bit ASCII O(1) byte-indexed fast path (zero UTF-8 scanning, zero-copy `&str`)
//! - Checkpointed UTF-8 representation (`O(1)` `char_len`, `O(1)` amortized indexing & slicing)
//! - Surrogate-preserving WTF-8 buffer (`U+DC80..=U+DCFF` for PEP 383 `surrogateescape` / `surrogatepass`)
//! - Lock-free lazily cached 64-bit hashes (`AtomicU64`) compatible with `PyDict::get_str`

use std::cmp::Ordering;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use crate::dict_storage::{hash_bytes, mix64};

/// Number of Unicode scalar values per byte-offset checkpoint in `StrBuf::Utf8`.
const CHECKPOINT_STRIDE: usize = 64;
/// Minimum character count before allocating a checkpoint table.
const CHECKPOINT_MIN_CHARS: usize = 128;

/// Computes the canonical cached hash for valid UTF-8 string bytes (never returns 0).
#[inline]
pub fn hash_str_bytes(bytes: &[u8]) -> u64 {
    let h = hash_bytes(bytes);
    if h == 0 { 1 } else { h }
}

/// Computes the canonical hash for a slice of Unicode code points (matching `hash_str_bytes`
/// whenever all code points are valid Rust `char`s!).
pub fn hash_codepoints(units: &[u32]) -> u64 {
    // Encode each code point in CESU/WTF-8 byte form so any pure-UTF-8 prefix matches `hash_bytes`
    // and lone surrogates hash deterministically and distinctly.
    let mut buf = Vec::with_capacity(units.len() * 3);
    for &cp in units {
        if let Some(ch) = char::from_u32(cp) {
            let mut tmp = [0u8; 4];
            buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        } else {
            // 3-byte WTF-8 encoding for surrogate `0xD800..=0xDFFF`.
            buf.push(0xE0 | ((cp >> 12) as u8 & 0x0F));
            buf.push(0x80 | ((cp >> 6) as u8 & 0x3F));
            buf.push(0x80 | (cp as u8 & 0x3F));
        }
    }
    let h = hash_bytes(&buf);
    let h = if h == 0 { 1 } else { h };
    // Mix tag bit only if surrogates exist (ensures WTF-8 with lone surrogate never collides with raw bytes)
    if units.iter().any(|&cp| (0xD800..=0xDFFF).contains(&cp)) {
        let tagged = mix64(h ^ 0x5555_5555_AAAA_AAAA);
        if tagged == 0 { 1 } else { tagged }
    } else {
        h
    }
}

/// Internal backing storage for a Python `str`.
#[derive(Clone, Debug)]
pub enum StrBuf {
    /// Pure 7-bit ASCII stored as `Box<str>`: 1 byte per char, `O(1)` indexing/slicing, zero-copy `&str`.
    Ascii(Box<str>),
    /// Non-ASCII valid UTF-8 with cached `char_len` and optional 64-char byte-offset checkpoints.
    Utf8 {
        data: Box<str>,
        char_len: usize,
        checkpoints: Option<Box<[u32]>>,
    },
    /// Surrogate-preserving code-point buffer (`0x0000..=0x10FFFF`, including lone surrogates
    /// `0xD800..=0xDFFF` used by `surrogateescape` and `surrogatepass`).
    Wtf8 {
        units: Box<[u32]>,
        lossy: Box<str>,
    },
}

/// High-performance immutable Python string with lazily cached 64-bit hash and interning metadata.
#[derive(Debug)]
pub struct PyStr {
    pub buf: StrBuf,
    /// Lazily computed 64-bit hash (`0` = uncomputed; actual hashes remap `0 -> 1`).
    pub hash: AtomicU64,
    /// True if interned via `sys.intern()` or the runtime ASCII single-char cache.
    pub interned: bool,
}

impl Clone for PyStr {
    fn clone(&self) -> Self {
        Self {
            buf: self.buf.clone(),
            hash: AtomicU64::new(self.hash.load(AtomicOrdering::Relaxed)),
            interned: self.interned,
        }
    }
}

impl Default for PyStr {
    fn default() -> Self {
        Self::empty()
    }
}

impl PyStr {
    /// Constructs an empty `PyStr`.
    #[inline]
    pub fn empty() -> Self {
        Self {
            buf: StrBuf::Ascii(String::new().into_boxed_str()),
            hash: AtomicU64::new(0),
            interned: false,
        }
    }

    /// Constructs a `PyStr` from an owned `String` (auto-detecting ASCII vs checkpointed UTF-8).
    #[inline]
    pub fn from_string(s: String) -> Self {
        if s.is_ascii() {
            return Self {
                buf: StrBuf::Ascii(s.into_boxed_str()),
                hash: AtomicU64::new(0),
                interned: false,
            };
        }
        Self::build_utf8(s.into_boxed_str())
    }

    /// Constructs a `PyStr` from a `&str`.
    #[inline]
    pub fn from_str_slice(s: &str) -> Self {
        if s.is_ascii() {
            return Self {
                buf: StrBuf::Ascii(s.into()),
                hash: AtomicU64::new(0),
                interned: false,
            };
        }
        Self::build_utf8(s.into())
    }

    /// Constructs a single-character `PyStr` from a valid Unicode scalar.
    #[inline]
    pub fn from_char(c: char) -> Self {
        let mut buf = [0u8; 4];
        let s = c.encode_utf8(&mut buf);
        Self::from_str_slice(s)
    }

    /// Constructs a single-codepoint `PyStr`, supporting lone surrogates (`0xD800..=0xDFFF`).
    pub fn from_codepoint(cp: u32) -> Self {
        if let Some(c) = char::from_u32(cp) {
            return Self::from_char(c);
        }
        Self::from_codepoints(vec![cp])
    }

    /// Constructs a `PyStr` from arbitrary Unicode code points (`0..=0x10FFFF`), promoting to
    /// `StrBuf::Ascii` or `StrBuf::Utf8` whenever no lone surrogates are present.
    pub fn from_codepoints(units: Vec<u32>) -> Self {
        let has_surrogate = units.iter().any(|&cp| (0xD800..=0xDFFF).contains(&cp));
        if !has_surrogate {
            let mut s = String::with_capacity(units.len());
            for cp in units {
                if let Some(c) = char::from_u32(cp) {
                    s.push(c);
                }
            }
            return Self::from_string(s);
        }
        let mut lossy = String::with_capacity(units.len());
        for &cp in &units {
            match char::from_u32(cp) {
                Some(c) => lossy.push(c),
                None => lossy.push('\u{FFFD}'),
            }
        }
        Self {
            buf: StrBuf::Wtf8 {
                units: units.into_boxed_slice(),
                lossy: lossy.into_boxed_str(),
            },
            hash: AtomicU64::new(0),
            interned: false,
        }
    }

    fn build_utf8(data: Box<str>) -> Self {
        let mut char_len = 0usize;
        let mut checkpoints: Vec<u32> = Vec::new();
        let can_checkpoint = data.len() <= u32::MAX as usize;
        for (byte_idx, _) in data.char_indices() {
            if can_checkpoint && char_len.is_multiple_of(CHECKPOINT_STRIDE) {
                checkpoints.push(byte_idx as u32);
            }
            char_len += 1;
        }
        let cp_box = if can_checkpoint && char_len >= CHECKPOINT_MIN_CHARS {
            Some(checkpoints.into_boxed_slice())
        } else {
            None
        };
        Self {
            buf: StrBuf::Utf8 {
                data,
                char_len,
                checkpoints: cp_box,
            },
            hash: AtomicU64::new(0),
            interned: false,
        }
    }

    /// Returns true if the string contains only 7-bit ASCII code points.
    #[inline]
    pub fn is_ascii(&self) -> bool {
        matches!(self.buf, StrBuf::Ascii(_))
    }

    /// Returns true if the string contains lone surrogates (`StrBuf::Wtf8`).
    #[inline]
    pub fn is_wtf8(&self) -> bool {
        matches!(self.buf, StrBuf::Wtf8 { .. })
    }

    /// Returns the number of Unicode code points in O(1) time.
    #[inline]
    pub fn char_len(&self) -> usize {
        match &self.buf {
            StrBuf::Ascii(s) => s.len(),
            StrBuf::Utf8 { char_len, .. } => *char_len,
            StrBuf::Wtf8 { units, .. } => units.len(),
        }
    }

    /// Returns true if the string has 0 code points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.char_len() == 0
    }

    /// Returns the UTF-8 string slice (exact for `Ascii`/`Utf8`, lossy fallback for `Wtf8`).
    #[inline]
    pub fn as_str(&self) -> &str {
        match &self.buf {
            StrBuf::Ascii(s) => s,
            StrBuf::Utf8 { data, .. } => data,
            StrBuf::Wtf8 { lossy, .. } => lossy,
        }
    }

    /// Returns the UTF-8 byte slice (exact for `Ascii`/`Utf8`, lossy fallback for `Wtf8`).
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.as_str().as_bytes()
    }

    /// Returns an owned `String` view (`as_str().to_owned()`).
    #[inline]
    pub fn to_owned_string(&self) -> String {
        self.as_str().to_owned()
    }

    /// Returns the lazily cached 64-bit hash (O(1) atomic load after first call).
    #[inline]
    pub fn cached_hash(&self) -> u64 {
        let cached = self.hash.load(AtomicOrdering::Relaxed);
        if cached != 0 {
            return cached;
        }
        let h = match &self.buf {
            StrBuf::Ascii(s) => hash_str_bytes(s.as_bytes()),
            StrBuf::Utf8 { data, .. } => hash_str_bytes(data.as_bytes()),
            StrBuf::Wtf8 { units, .. } => hash_codepoints(units),
        };
        self.hash.store(h, AtomicOrdering::Relaxed);
        h
    }

    /// Returns the single ASCII byte at `idx` if this string is pure ASCII and in bounds.
    #[inline]
    pub fn ascii_byte_at(&self, idx: usize) -> Option<u8> {
        match &self.buf {
            StrBuf::Ascii(s) => s.as_bytes().get(idx).copied(),
            _ => None,
        }
    }

    /// Returns the byte offset corresponding to `char_idx` (`0..=char_len`) for `Ascii`/`Utf8`.
    #[inline]
    pub fn byte_offset_of_char(&self, char_idx: usize) -> usize {
        match &self.buf {
            StrBuf::Ascii(s) => char_idx.min(s.len()),
            StrBuf::Utf8 {
                data,
                char_len,
                checkpoints,
            } => {
                if char_idx == 0 {
                    return 0;
                }
                if char_idx >= *char_len {
                    return data.len();
                }
                if let Some(cps) = checkpoints {
                    let bucket = char_idx / CHECKPOINT_STRIDE;
                    let rem = char_idx % CHECKPOINT_STRIDE;
                    let start_byte = cps[bucket] as usize;
                    if rem == 0 {
                        return start_byte;
                    }
                    let tail = &data[start_byte..];
                    match tail.char_indices().nth(rem) {
                        Some((off, _)) => start_byte + off,
                        None => data.len(),
                    }
                } else {
                    match data.char_indices().nth(char_idx) {
                        Some((off, _)) => off,
                        None => data.len(),
                    }
                }
            }
            StrBuf::Wtf8 { lossy, .. } => lossy
                .char_indices()
                .nth(char_idx)
                .map_or(lossy.len(), |(off, _)| off),
        }
    }

    /// Converts a valid UTF-8 byte offset to a character index (O(1) ASCII, O(log(N/64)) UTF-8).
    #[inline]
    pub fn char_offset_of_byte(&self, byte_pos: usize) -> usize {
        match &self.buf {
            StrBuf::Ascii(s) => byte_pos.min(s.len()),
            StrBuf::Utf8 {
                data,
                char_len,
                checkpoints,
            } => {
                if byte_pos == 0 {
                    return 0;
                }
                if byte_pos >= data.len() {
                    return *char_len;
                }
                if let Some(cps) = checkpoints {
                    let target = byte_pos as u32;
                    let bucket = match cps.binary_search(&target) {
                        Ok(i) => return i * CHECKPOINT_STRIDE,
                        Err(i) => i.saturating_sub(1),
                    };
                    let start_byte = cps[bucket] as usize;
                    bucket * CHECKPOINT_STRIDE + data[start_byte..byte_pos].chars().count()
                } else {
                    data[..byte_pos].chars().count()
                }
            }
            StrBuf::Wtf8 { lossy, .. } => {
                let end = byte_pos.min(lossy.len());
                lossy[..end].chars().count()
            }
        }
    }

    /// Returns the Unicode code point (`u32`) at `char_idx` in O(1) amortized time.
    #[inline]
    pub fn codepoint_at(&self, char_idx: usize) -> Option<u32> {
        match &self.buf {
            StrBuf::Ascii(s) => s.as_bytes().get(char_idx).map(|&b| u32::from(b)),
            StrBuf::Utf8 { data, char_len, .. } => {
                if char_idx >= *char_len {
                    return None;
                }
                let b = self.byte_offset_of_char(char_idx);
                data[b..].chars().next().map(|c| c as u32)
            }
            StrBuf::Wtf8 { units, .. } => units.get(char_idx).copied(),
        }
    }

    /// Returns a 1-codepoint `PyStr` at `char_idx` in O(1) amortized time.
    #[inline]
    pub fn index_str(&self, char_idx: usize) -> Option<PyStr> {
        match &self.buf {
            StrBuf::Ascii(s) => {
                if char_idx < s.len() {
                    Some(PyStr::from_str_slice(&s[char_idx..char_idx + 1]))
                } else {
                    None
                }
            }
            StrBuf::Utf8 { data, char_len, .. } => {
                if char_idx >= *char_len {
                    return None;
                }
                let b = self.byte_offset_of_char(char_idx);
                let ch = data[b..].chars().next()?;
                Some(PyStr::from_str_slice(&data[b..b + ch.len_utf8()]))
            }
            StrBuf::Wtf8 { units, .. } => units.get(char_idx).map(|&cp| PyStr::from_codepoint(cp)),
        }
    }

    /// Fast Python string slicing `s[start:stop:step]` with O(1) contiguous ASCII/UTF-8 slicing.
    pub fn slice_range(
        &self,
        start: Option<i64>,
        stop: Option<i64>,
        step: Option<i64>,
    ) -> Result<PyStr, &'static str> {
        let st = step.unwrap_or(1);
        if st == 0 {
            return Err("slice step cannot be zero");
        }
        let len = self.char_len() as i64;
        let clamp = |v: i64, lo: i64, hi: i64| -> i64 {
            let v = if v < 0 { v + len } else { v };
            v.clamp(lo, hi)
        };

        if st == 1 {
            let lo = start.map_or(0, |v| clamp(v, 0, len)) as usize;
            let hi = stop.map_or(len, |v| clamp(v, 0, len)) as usize;
            if lo >= hi {
                return Ok(PyStr::empty());
            }
            return Ok(match &self.buf {
                StrBuf::Ascii(s) => PyStr::from_str_slice(&s[lo..hi]),
                StrBuf::Utf8 { data, .. } => {
                    let b_lo = self.byte_offset_of_char(lo);
                    let b_hi = self.byte_offset_of_char(hi);
                    PyStr::from_str_slice(&data[b_lo..b_hi])
                }
                StrBuf::Wtf8 { units, .. } => PyStr::from_codepoints(units[lo..hi].to_vec()),
            });
        }

        if st > 0 {
            let lo = start.map_or(0, |v| clamp(v, 0, len));
            let hi = stop.map_or(len, |v| clamp(v, 0, len));
            if lo >= hi {
                return Ok(PyStr::empty());
            }
            let count = ((hi - lo - 1) / st + 1) as usize;
            match &self.buf {
                StrBuf::Ascii(s) => {
                    let bs = s.as_bytes();
                    let mut out = String::with_capacity(count);
                    let mut idx = lo;
                    while idx < hi {
                        out.push(bs[idx as usize] as char);
                        idx += st;
                    }
                    Ok(PyStr::from_string(out))
                }
                StrBuf::Utf8 { data, .. } => {
                    let b_lo = self.byte_offset_of_char(lo as usize);
                    let b_hi = self.byte_offset_of_char(hi as usize);
                    let mut out = String::with_capacity(count);
                    for (k, ch) in data[b_lo..b_hi].chars().enumerate() {
                        if (k as i64) % st == 0 {
                            out.push(ch);
                        }
                    }
                    Ok(PyStr::from_string(out))
                }
                StrBuf::Wtf8 { units, .. } => {
                    let mut out = Vec::with_capacity(count);
                    let mut idx = lo;
                    while idx < hi {
                        out.push(units[idx as usize]);
                        idx += st;
                    }
                    Ok(PyStr::from_codepoints(out))
                }
            }
        } else {
            let lo = start.map_or(len - 1, |v| clamp(v, -1, len - 1));
            let hi = stop.map_or(-1, |v| clamp(v, -1, len - 1));
            if lo <= hi {
                return Ok(PyStr::empty());
            }
            let abs_st = -st;
            let count = ((lo - hi - 1) / abs_st + 1) as usize;
            match &self.buf {
                StrBuf::Ascii(s) => {
                    let bs = s.as_bytes();
                    let mut out = String::with_capacity(count);
                    let mut idx = lo;
                    while idx > hi {
                        out.push(bs[idx as usize] as char);
                        idx += st;
                    }
                    Ok(PyStr::from_string(out))
                }
                StrBuf::Utf8 { data, .. } => {
                    let b_start = self.byte_offset_of_char((hi + 1) as usize);
                    let b_end = self.byte_offset_of_char((lo + 1) as usize);
                    let mut out = String::with_capacity(count);
                    for (k, ch) in data[b_start..b_end].chars().rev().enumerate() {
                        if (k as i64) % abs_st == 0 {
                            out.push(ch);
                        }
                    }
                    Ok(PyStr::from_string(out))
                }
                StrBuf::Wtf8 { units, .. } => {
                    let mut out = Vec::with_capacity(count);
                    let mut idx = lo;
                    while idx > hi {
                        out.push(units[idx as usize]);
                        idx += st;
                    }
                    Ok(PyStr::from_codepoints(out))
                }
            }
        }
    }

    /// Concatenates two `PyStr`s while preserving ASCII fast-path and WTF-8 surrogates.
    pub fn concat(&self, other: &Self) -> Self {
        if self.is_empty() {
            return other.clone();
        }
        if other.is_empty() {
            return self.clone();
        }
        match (&self.buf, &other.buf) {
            (StrBuf::Ascii(a), StrBuf::Ascii(b)) => {
                let mut out = String::with_capacity(a.len() + b.len());
                out.push_str(a);
                out.push_str(b);
                Self {
                    buf: StrBuf::Ascii(out.into_boxed_str()),
                    hash: AtomicU64::new(0),
                    interned: false,
                }
            }
            (StrBuf::Wtf8 { .. }, _) | (_, StrBuf::Wtf8 { .. }) => {
                let mut units = self.to_codepoints();
                units.extend(other.to_codepoints());
                Self::from_codepoints(units)
            }
            _ => {
                let a = self.as_str();
                let b = other.as_str();
                let mut out = String::with_capacity(a.len() + b.len());
                out.push_str(a);
                out.push_str(b);
                Self::from_string(out)
            }
        }
    }

    /// Repeats this `PyStr` `n` times while preserving ASCII and WTF-8 representations.
    pub fn repeat(&self, n: usize) -> Self {
        if n == 0 || self.is_empty() {
            return Self::empty();
        }
        if n == 1 {
            return self.clone();
        }
        match &self.buf {
            StrBuf::Ascii(s) => Self {
                buf: StrBuf::Ascii(s.repeat(n).into_boxed_str()),
                hash: AtomicU64::new(0),
                interned: false,
            },
            StrBuf::Utf8 { data, .. } => Self::from_string(data.repeat(n)),
            StrBuf::Wtf8 { units, .. } => {
                let mut out = Vec::with_capacity(units.len().saturating_mul(n));
                for _ in 0..n {
                    out.extend_from_slice(units);
                }
                Self::from_codepoints(out)
            }
        }
    }

    /// Collects all Unicode code points (including lone surrogates if `Wtf8`).
    pub fn to_codepoints(&self) -> Vec<u32> {
        match &self.buf {
            StrBuf::Ascii(s) => s.bytes().map(u32::from).collect(),
            StrBuf::Utf8 { data, char_len, .. } => {
                let mut out = Vec::with_capacity(*char_len);
                out.extend(data.chars().map(|c| c as u32));
                out
            }
            StrBuf::Wtf8 { units, .. } => units.to_vec(),
        }
    }

    /// Substring membership (`sub in self`) supporting ASCII, UTF-8, and WTF-8.
    pub fn contains_sub(&self, sub: &Self) -> bool {
        if sub.is_empty() {
            return true;
        }
        match (&self.buf, &sub.buf) {
            (StrBuf::Wtf8 { .. }, _) | (_, StrBuf::Wtf8 { .. }) => {
                let hay = self.to_codepoints();
                let ndl = sub.to_codepoints();
                hay.windows(ndl.len()).any(|w| w == ndl.as_slice())
            }
            _ => self.as_str().contains(sub.as_str()),
        }
    }

    /// Normalizes optional Python `[start, end]` slice bounds for string search methods.
    #[inline]
    pub fn clamp_search_bounds(&self, start: Option<i64>, end: Option<i64>) -> (usize, usize) {
        let len = self.char_len() as i64;
        let lo = start.map_or(0, |v| {
            let v = if v < 0 { v + len } else { v };
            v.clamp(0, len)
        }) as usize;
        let hi = end.map_or(len, |v| {
            let v = if v < 0 { v + len } else { v };
            v.clamp(0, len)
        }) as usize;
        (lo, hi)
    }

    /// `str.find(sub, start, end)` returning character index in O(1) checkpointed time.
    pub fn find_sub(&self, sub: &Self, start: Option<i64>, end: Option<i64>) -> Option<usize> {
        let (lo, hi) = self.clamp_search_bounds(start, end);
        if lo > hi {
            return None;
        }
        if sub.is_empty() {
            return Some(lo);
        }
        match (&self.buf, &sub.buf) {
            (StrBuf::Wtf8 { .. }, _) | (_, StrBuf::Wtf8 { .. }) => {
                let hay = self.to_codepoints();
                let ndl = sub.to_codepoints();
                let slice = &hay[lo..hi];
                slice
                    .windows(ndl.len())
                    .position(|w| w == ndl.as_slice())
                    .map(|pos| lo + pos)
            }
            _ => {
                let b_lo = self.byte_offset_of_char(lo);
                let b_hi = self.byte_offset_of_char(hi);
                let hay = &self.as_str()[b_lo..b_hi];
                hay.find(sub.as_str())
                    .map(|rel_b| self.char_offset_of_byte(b_lo + rel_b))
            }
        }
    }

    /// `str.rfind(sub, start, end)` returning character index.
    pub fn rfind_sub(&self, sub: &Self, start: Option<i64>, end: Option<i64>) -> Option<usize> {
        let (lo, hi) = self.clamp_search_bounds(start, end);
        if lo > hi {
            return None;
        }
        if sub.is_empty() {
            return Some(hi);
        }
        match (&self.buf, &sub.buf) {
            (StrBuf::Wtf8 { .. }, _) | (_, StrBuf::Wtf8 { .. }) => {
                let hay = self.to_codepoints();
                let ndl = sub.to_codepoints();
                let slice = &hay[lo..hi];
                slice
                    .windows(ndl.len())
                    .rposition(|w| w == ndl.as_slice())
                    .map(|pos| lo + pos)
            }
            _ => {
                let b_lo = self.byte_offset_of_char(lo);
                let b_hi = self.byte_offset_of_char(hi);
                let hay = &self.as_str()[b_lo..b_hi];
                hay.rfind(sub.as_str())
                    .map(|rel_b| self.char_offset_of_byte(b_lo + rel_b))
            }
        }
    }

    /// `str.count(sub, start, end)` counting non-overlapping occurrences.
    pub fn count_sub(&self, sub: &Self, start: Option<i64>, end: Option<i64>) -> usize {
        let (lo, hi) = self.clamp_search_bounds(start, end);
        if lo > hi {
            return 0;
        }
        if sub.is_empty() {
            return (hi - lo) + 1;
        }
        match (&self.buf, &sub.buf) {
            (StrBuf::Wtf8 { .. }, _) | (_, StrBuf::Wtf8 { .. }) => {
                let hay = self.to_codepoints();
                let ndl = sub.to_codepoints();
                let slice = &hay[lo..hi];
                let mut count = 0;
                let mut i = 0;
                while i + ndl.len() <= slice.len() {
                    if &slice[i..i + ndl.len()] == ndl.as_slice() {
                        count += 1;
                        i += ndl.len();
                    } else {
                        i += 1;
                    }
                }
                count
            }
            _ => {
                let b_lo = self.byte_offset_of_char(lo);
                let b_hi = self.byte_offset_of_char(hi);
                self.as_str()[b_lo..b_hi].matches(sub.as_str()).count()
            }
        }
    }

    /// CPython-exact `repr(s)` formatting, including `\udc80` surrogate escapes for `StrBuf::Wtf8`.
    pub fn repr_py(&self) -> String {
        let units = self.to_codepoints();
        let has_single = units.contains(&(b'\'' as u32));
        let has_double = units.contains(&(b'"' as u32));
        let quote = if has_single && !has_double { '"' } else { '\'' };
        let mut out = String::with_capacity(units.len() + 2);
        out.push(quote);
        for cp in units {
            match cp {
                0x5C => out.push_str("\\\\"),
                0x09 => out.push_str("\\t"),
                0x0A => out.push_str("\\n"),
                0x0D => out.push_str("\\r"),
                c if c == quote as u32 => {
                    out.push('\\');
                    out.push(quote);
                }
                0x00..=0x1F | 0x7F => {
                    use std::fmt::Write;
                    let _ = write!(out, "\\x{cp:02x}");
                }
                0xD800..=0xDFFF => {
                    use std::fmt::Write;
                    let _ = write!(out, "\\u{cp:04x}");
                }
                _ => {
                    if let Some(ch) = char::from_u32(cp) {
                        out.push(ch);
                    } else {
                        use std::fmt::Write;
                        let _ = write!(out, "\\U{cp:08x}");
                    }
                }
            }
        }
        out.push(quote);
        out
    }
}

impl PartialEq for PyStr {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // Fast cached-hash negative check if both hashes are already populated.
        let h1 = self.hash.load(AtomicOrdering::Relaxed);
        let h2 = other.hash.load(AtomicOrdering::Relaxed);
        if h1 != 0 && h2 != 0 && h1 != h2 {
            return false;
        }
        match (&self.buf, &other.buf) {
            (StrBuf::Ascii(a), StrBuf::Ascii(b)) => a == b,
            (StrBuf::Utf8 { data: a, .. }, StrBuf::Utf8 { data: b, .. }) => a == b,
            (StrBuf::Ascii(_), StrBuf::Utf8 { .. }) | (StrBuf::Utf8 { .. }, StrBuf::Ascii(_)) => {
                // `Utf8` always contains >= 1 non-ASCII scalar, so it can never equal pure `Ascii`.
                false
            }
            (StrBuf::Wtf8 { units: a, .. }, StrBuf::Wtf8 { units: b, .. }) => a == b,
            (StrBuf::Wtf8 { .. }, _) | (_, StrBuf::Wtf8 { .. }) => {
                // `Wtf8` always contains >= 1 lone surrogate, so it can never equal valid UTF-8/ASCII.
                false
            }
        }
    }
}

impl Eq for PyStr {}

impl PartialOrd for PyStr {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PyStr {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.buf, &other.buf) {
            (StrBuf::Wtf8 { .. }, _) | (_, StrBuf::Wtf8 { .. }) => {
                self.to_codepoints().cmp(&other.to_codepoints())
            }
            _ => self.as_str().cmp(other.as_str()),
        }
    }
}

impl PartialEq<str> for PyStr {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        !self.is_wtf8() && self.as_str() == other
    }
}

impl PartialEq<&str> for PyStr {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        !self.is_wtf8() && self.as_str() == *other
    }
}

impl PartialEq<String> for PyStr {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        !self.is_wtf8() && self.as_str() == other.as_str()
    }
}

impl fmt::Display for PyStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<String> for PyStr {
    #[inline]
    fn from(s: String) -> Self {
        Self::from_string(s)
    }
}

impl From<&str> for PyStr {
    #[inline]
    fn from(s: &str) -> Self {
        Self::from_str_slice(s)
    }
}
