//! Fast line-start index matching CPython's 1-based line and 0-based UTF-8 byte column offsets.

use crate::span::{TextRange, TextSize};

/// A 1-based line number and 0-based UTF-8 byte column offset (matches CPython `ast` attributes).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct LineCol {
    /// 1-based line number.
    pub line: u32,
    /// 0-based UTF-8 byte offset within the line.
    pub col: u32,
}

impl LineCol {
    /// Creates a new `LineCol`.
    #[inline]
    pub const fn new(line: u32, col: u32) -> Self {
        Self { line, col }
    }
}

/// Precomputed byte offsets of every line start in a UTF-8 source buffer.
///
/// Recognizes `\r\n`, `\n`, and bare `\r` identically to CPython's universal newline handling.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct LineIndex {
    line_starts: Vec<TextSize>,
    source_len: TextSize,
}

impl LineIndex {
    /// Builds a `LineIndex` in a single linear scan over `source`.
    pub fn new(source: &str) -> Self {
        let bytes = source.as_bytes();
        let mut line_starts = Vec::with_capacity((bytes.len() / 32).max(1) + 1);
        line_starts.push(TextSize::ZERO);

        let mut i = 0usize;
        while i < bytes.len() {
            match bytes.get(i).copied() {
                Some(b'\n') => {
                    i += 1;
                    line_starts.push(TextSize::from_usize_saturating(i));
                }
                Some(b'\r') => {
                    i += 1;
                    if bytes.get(i).copied() == Some(b'\n') {
                        i += 1;
                    }
                    line_starts.push(TextSize::from_usize_saturating(i));
                }
                _ => {
                    i += 1;
                }
            }
        }

        Self {
            line_starts,
            source_len: TextSize::from_usize_saturating(bytes.len()),
        }
    }

    /// Returns the total number of indexed lines (at least 1).
    #[inline]
    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    /// Maps a UTF-8 byte offset to a 1-based `line` and 0-based UTF-8 byte `col`.
    ///
    /// Offsets past the end of the source are clamped to `source_len`.
    #[inline]
    pub fn line_col(&self, offset: TextSize) -> LineCol {
        let clamped = if offset > self.source_len {
            self.source_len
        } else {
            offset
        };
        let idx = self
            .line_starts
            .partition_point(|&start| start <= clamped)
            .saturating_sub(1);
        let line_start = self
            .line_starts
            .get(idx)
            .copied()
            .unwrap_or(TextSize::ZERO);
        let line = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
        let col = clamped.saturating_sub(line_start).to_u32();
        LineCol { line, col }
    }

    /// Returns the byte range of 1-based `line`, excluding any trailing `\r` or `\n`.
    pub fn line_range(&self, line: u32, source: &str) -> Option<TextRange> {
        let idx = usize::try_from(line.checked_sub(1)?).ok()?;
        let start = *self.line_starts.get(idx)?;
        let mut end = self
            .line_starts
            .get(idx + 1)
            .copied()
            .unwrap_or(self.source_len);

        let bytes = source.as_bytes();
        let start_usize = start.to_usize();
        let mut end_usize = end.to_usize().min(bytes.len());
        if end_usize > start_usize && bytes.get(end_usize - 1).copied() == Some(b'\n') {
            end_usize -= 1;
        }
        if end_usize > start_usize && bytes.get(end_usize - 1).copied() == Some(b'\r') {
            end_usize -= 1;
        }
        end = TextSize::from_usize_saturating(end_usize);
        Some(TextRange::new(start, end))
    }

    /// Returns the text of 1-based `line` without trailing line endings.
    pub fn line_text<'a>(&self, line: u32, source: &'a str) -> Option<&'a str> {
        self.line_range(line, source)?.slice(source)
    }

    /// Returns the starting byte offset of 1-based `line`.
    pub fn line_start(&self, line: u32) -> Option<TextSize> {
        let idx = usize::try_from(line.checked_sub(1)?).ok()?;
        self.line_starts.get(idx).copied()
    }
}
