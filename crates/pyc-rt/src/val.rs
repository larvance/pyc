//! IEEE-754 64-bit NaN-boxed dynamic Python value representation (`PyVal(u64)`).
//!
//! Layout:
//! - Unboxed `f64`: any bit pattern where `(bits & QNAN_MASK) != QNAN_MASK`.
//!   (Canonical `f64::NAN` is normalized to positive quiet NaN `0x7FF8_0000_0000_0000`.)
//! - Tagged values: `(bits & QNAN_MASK) == QNAN_MASK`, with 3-bit tag in bits `48..=50`
//!   and 48-bit payload in bits `0..=47`:
//!   - `TAG_NONE` (0): `None`
//!   - `TAG_BOOL` (1): `False` (0) / `True` (1)
//!   - `TAG_INT`  (2): sign-extended 48-bit inline signed integer (`-2^47..=2^47-1`)
//!   - `TAG_OBJ`  (3): 48-bit handle `ObjId(u32)` into safe `ObjectHeap`
//!   - `TAG_SENTINEL` (4): internal `STOP_ITER` sentinel

/// Negative quiet-NaN prefix (`sign=1`, `exp=0x7FF`, `quiet=1`).
pub const QNAN_MASK: u64 = 0xFFF8_0000_0000_0000;
/// Positive quiet-NaN canonical float NaN (never collides with `QNAN_MASK`).
pub const CANONICAL_NAN_BITS: u64 = 0x7FF8_0000_0000_0000;
/// Bit shift of the 3-bit NaN-boxing tag inside bits `48..=50`.
pub const TAG_SHIFT: u32 = 48;
const TAG_MASK: u64 = 0x7;
/// Mask covering the 48-bit inline NaN-boxing payload (`0x0000_FFFF_FFFF_FFFF`).
pub const PAYLOAD_MASK: u64 = (1u64 << 48) - 1;
/// Mask isolating the upper 16 NaN-boxing tag bits (`0xFFFF_0000_0000_0000`).
pub const TAG_MASK_BITS: u64 = 0xFFFF_0000_0000_0000;

const TAG_NONE: u64 = 0;
const TAG_BOOL: u64 = 1;
const TAG_INT: u64 = 2;
const TAG_OBJ: u64 = 3;
const TAG_SENTINEL: u64 = 4;
#[allow(dead_code)]
const TAG_FOREIGN: u64 = 5;

/// Upper-16-bit tag prefix for NaN-boxed `bool` (`0xFFF9_0000_0000_0000`).
pub const TAG_BOOL_PREFIX: u64 = QNAN_MASK | (TAG_BOOL << TAG_SHIFT);
/// Upper-16-bit tag prefix for NaN-boxed inline `int` (`0xFFFA_0000_0000_0000`).
pub const TAG_INT_PREFIX: u64 = QNAN_MASK | (TAG_INT << TAG_SHIFT);
/// Upper-16-bit tag prefix for NaN-boxed heap `ObjId` (`0xFFFB_0000_0000_0000`).
pub const TAG_OBJ_PREFIX: u64 = QNAN_MASK | (TAG_OBJ << TAG_SHIFT);

/// Minimum inline 48-bit signed integer (`-2^47`).
pub const INLINE_INT_MIN: i64 = -(1i64 << 47);
/// Maximum inline 48-bit signed integer (`2^47 - 1`).
pub const INLINE_INT_MAX: i64 = (1i64 << 47) - 1;

/// Maximum number of concurrent slab shards in the Phase 24 pure-safe sharded arena.
pub const MAX_SHARDS: usize = 256;
/// Bitmask for the 24-bit per-shard slot index (16,777,215 slots per shard = 4.29B total).
pub const SLOT_MASK: u32 = 0x00FF_FFFF;

/// Safe handle into the Phase 24 sharded `Arena`: packs `(shard: u8, slot: u24)` into 32 bits.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ObjId(pub u32);

impl ObjId {
    /// Constructs a sharded [`ObjId`] from `(shard_idx, slot_idx)`.
    #[inline]
    pub const fn from_parts(shard: u8, slot: u32) -> Self {
        Self(((shard as u32) << 24) | (slot & SLOT_MASK))
    }

    /// Returns the 8-bit shard index (`0..256`).
    #[inline]
    pub const fn shard(self) -> usize {
        (self.0 >> 24) as usize
    }

    /// Returns the 24-bit slot index within the owning shard.
    #[inline]
    pub const fn slot(self) -> usize {
        (self.0 & SLOT_MASK) as usize
    }

    /// Legacy flat slot accessor (returns the 24-bit slot index within the owning shard).
    #[inline]
    pub const fn index(self) -> usize {
        self.slot()
    }
}

/// 64-bit NaN-boxed Python value passed across the C ABI as `u64`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(transparent)]
pub struct PyVal(pub u64);

impl PyVal {
    /// Python `None`.
    pub const NONE: Self = Self(QNAN_MASK | (TAG_NONE << TAG_SHIFT));
    /// Python `False`.
    pub const FALSE: Self = Self(QNAN_MASK | (TAG_BOOL << TAG_SHIFT));
    /// Python `True`.
    pub const TRUE: Self = Self(QNAN_MASK | (TAG_BOOL << TAG_SHIFT) | 1);
    /// Internal iterator-exhaustion sentinel (never exposed to user Python code).
    pub const STOP_ITER: Self = Self(QNAN_MASK | (TAG_SENTINEL << TAG_SHIFT) | 1);

    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn to_bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        if b { Self::TRUE } else { Self::FALSE }
    }

    /// Packs a signed integer inline if it fits in 48 bits; returns `None` if it requires `BigInt`.
    #[inline]
    pub const fn try_from_inline_int(n: i64) -> Option<Self> {
        if n >= INLINE_INT_MIN && n <= INLINE_INT_MAX {
            let payload = (n as u64) & PAYLOAD_MASK;
            Some(Self(QNAN_MASK | (TAG_INT << TAG_SHIFT) | payload))
        } else {
            None
        }
    }

    /// Packs an IEEE-754 `f64` directly unboxed, canonicalizing any NaN so it never collides with tags.
    #[inline]
    pub fn from_float(f: f64) -> Self {
        if f.is_nan() {
            Self(CANONICAL_NAN_BITS)
        } else {
            Self(f.to_bits())
        }
    }

    /// Packs an [`ObjId`] heap handle.
    #[inline]
    pub const fn from_obj(id: ObjId) -> Self {
        Self(QNAN_MASK | (TAG_OBJ << TAG_SHIFT) | (id.0 as u64))
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        (self.0 & QNAN_MASK) != QNAN_MASK
    }

    #[inline]
    const fn tag(self) -> u64 {
        (self.0 >> TAG_SHIFT) & TAG_MASK
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == Self::NONE.0
    }

    #[inline]
    pub const fn is_stop_iter(self) -> bool {
        self.0 == Self::STOP_ITER.0
    }

    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        if !self.is_float() && self.tag() == TAG_BOOL {
            Some((self.0 & 1) != 0)
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_inline_int(self) -> Option<i64> {
        if !self.is_float() && self.tag() == TAG_INT {
            // Sign-extend 48-bit payload to 64 bits.
            let shifted = ((self.0 & PAYLOAD_MASK) << 16) as i64;
            Some(shifted >> 16)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_float(self) -> Option<f64> {
        if self.is_float() {
            Some(f64::from_bits(self.0))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_obj(self) -> Option<ObjId> {
        if !self.is_float() && self.tag() == TAG_OBJ {
            Some(ObjId((self.0 & 0xFFFF_FFFF) as u32))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_boxing_roundtrips_all_scalar_types() {
        assert!(PyVal::NONE.is_none());
        assert_eq!(PyVal::TRUE.as_bool(), Some(true));
        assert_eq!(PyVal::FALSE.as_bool(), Some(false));
        assert!(PyVal::STOP_ITER.is_stop_iter());

        for &n in &[0i64, 1, -1, 42, -42, INLINE_INT_MIN, INLINE_INT_MAX] {
            let v = PyVal::try_from_inline_int(n);
            assert!(v.is_some());
            assert_eq!(v.and_then(PyVal::as_inline_int), Some(n));
        }
        assert!(PyVal::try_from_inline_int(INLINE_INT_MAX + 1).is_none());
        assert!(PyVal::try_from_inline_int(INLINE_INT_MIN - 1).is_none());

        for &f in &[
            0.0f64,
            -0.0,
            1.5,
            -std::f64::consts::PI,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let v = PyVal::from_float(f);
            assert!(v.is_float());
            assert_eq!(v.as_float().map(f64::to_bits), Some(f.to_bits()));
        }
        let nan_v = PyVal::from_float(f64::NAN);
        assert!(nan_v.is_float());
        assert!(nan_v.as_float().is_some_and(f64::is_nan));

        let obj_v = PyVal::from_obj(ObjId(12345));
        assert_eq!(obj_v.as_obj(), Some(ObjId(12345)));
    }
}
