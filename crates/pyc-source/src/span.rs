//! Compact 32-bit UTF-8 byte offsets and spans.

use std::fmt;
use std::ops::{Add, AddAssign, Sub, SubAssign};

/// A 4-byte UTF-8 byte offset into a source buffer (supports files up to 4 GiB).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default, Debug)]
pub struct TextSize(u32);

impl TextSize {
    /// Offset 0.
    pub const ZERO: Self = Self(0);

    /// Maximum representable byte offset (`u32::MAX`).
    pub const MAX: Self = Self(u32::MAX);

    /// Creates a `TextSize` from a raw `u32`.
    #[inline]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Converts a `usize` to a `TextSize`, returning `None` if it exceeds `u32::MAX`.
    #[inline]
    pub fn try_from_usize(value: usize) -> Option<Self> {
        u32::try_from(value).ok().map(Self)
    }

    /// Converts a `usize` to a `TextSize`, saturating at `u32::MAX`.
    #[inline]
    pub fn from_usize_saturating(value: usize) -> Self {
        Self(u32::try_from(value).unwrap_or(u32::MAX))
    }

    /// Returns the raw `u32` byte offset.
    #[inline]
    pub const fn to_u32(self) -> u32 {
        self.0
    }

    /// Returns the byte offset as a `usize`.
    #[inline]
    pub const fn to_usize(self) -> usize {
        self.0 as usize
    }

    /// Checked addition.
    #[inline]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked subtraction.
    #[inline]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Saturating addition.
    #[inline]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }

    /// Saturating subtraction.
    #[inline]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl From<u32> for TextSize {
    #[inline]
    fn from(raw: u32) -> Self {
        Self(raw)
    }
}

impl From<TextSize> for u32 {
    #[inline]
    fn from(size: TextSize) -> Self {
        size.0
    }
}

impl From<TextSize> for usize {
    #[inline]
    fn from(size: TextSize) -> Self {
        size.0 as usize
    }
}

impl Add for TextSize {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0.saturating_add(rhs.0))
    }
}

impl AddAssign for TextSize {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = self.0.saturating_add(rhs.0);
    }
}

impl Sub for TextSize {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl SubAssign for TextSize {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = self.0.saturating_sub(rhs.0);
    }
}

impl fmt::Display for TextSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// An 8-byte half-open UTF-8 byte range `[start, end)` within a source file.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Default, Debug)]
pub struct TextRange {
    start: TextSize,
    end: TextSize,
}

impl TextRange {
    /// Empty range at offset 0.
    pub const ZERO: Self = Self {
        start: TextSize::ZERO,
        end: TextSize::ZERO,
    };

    /// Creates a new `TextRange`, clamping `end` to be at least `start` so it never panics.
    #[inline]
    pub const fn new(start: TextSize, end: TextSize) -> Self {
        let clamped_end = if end.0 < start.0 { start } else { end };
        Self {
            start,
            end: clamped_end,
        }
    }

    /// Creates an empty range `[offset, offset)`.
    #[inline]
    pub const fn empty(offset: TextSize) -> Self {
        Self {
            start: offset,
            end: offset,
        }
    }

    /// Creates a range starting at `offset` with byte length `len`.
    #[inline]
    pub const fn at(offset: TextSize, len: TextSize) -> Self {
        Self {
            start: offset,
            end: offset.saturating_add(len),
        }
    }

    /// Creates a range from `usize` bounds, saturating at `u32::MAX`.
    #[inline]
    pub fn from_usize(start: usize, end: usize) -> Self {
        Self::new(
            TextSize::from_usize_saturating(start),
            TextSize::from_usize_saturating(end),
        )
    }

    /// Inclusive start offset.
    #[inline]
    pub const fn start(self) -> TextSize {
        self.start
    }

    /// Exclusive end offset.
    #[inline]
    pub const fn end(self) -> TextSize {
        self.end
    }

    /// Byte length of the range.
    #[inline]
    pub const fn len(self) -> TextSize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when `start == end`.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start.0 == self.end.0
    }

    /// Returns the smallest `TextRange` covering both `self` and `other`.
    #[inline]
    pub const fn cover(self, other: Self) -> Self {
        let start = if self.start.0 <= other.start.0 {
            self.start
        } else {
            other.start
        };
        let end = if self.end.0 >= other.end.0 {
            self.end
        } else {
            other.end
        };
        Self { start, end }
    }

    /// Returns `true` if `offset` lies within `[start, end)`.
    #[inline]
    pub const fn contains(self, offset: TextSize) -> bool {
        offset.0 >= self.start.0 && offset.0 < self.end.0
    }

    /// Safely slices `source` using this range, returning `None` if out of bounds or not on char boundaries.
    #[inline]
    pub fn slice(self, source: &str) -> Option<&str> {
        source.get(self.start.to_usize()..self.end.to_usize())
    }
}

impl fmt::Display for TextRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.start, self.end)
    }
}

const _: () = assert!(std::mem::size_of::<TextSize>() == 4);
const _: () = assert!(std::mem::size_of::<TextRange>() == 8);
