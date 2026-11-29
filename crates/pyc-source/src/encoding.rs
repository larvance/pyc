//! Source text ingestion: UTF-8 fast path, UTF-8 BOM, PEP 263 encoding cookies, and NUL detection.

use std::borrow::Cow;
use std::fmt;

use encoding_rs::Encoding;

use crate::line_index::LineIndex;
use crate::span::{TextRange, TextSize};

/// Whether the source was provided as an already-decoded `&str` or raw `&[u8]`.
///
/// Mirrors CPython's distinction between `ast.parse(str)` (no BOM stripping or PEP 263 decoding)
/// and `ast.parse(bytes)` (BOM + PEP 263 decoding).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum SourceInputKind {
    /// Already-decoded UTF-8 `&str`.
    Str,
    /// Raw byte buffer `&[u8]`.
    Bytes,
}

/// Detected source encoding.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub enum SourceEncoding {
    /// Standard UTF-8 without BOM.
    Utf8,
    /// UTF-8 with stripped leading BOM (`0xEF 0xBB 0xBF`).
    Utf8Bom,
    /// Explicit PEP 263 encoding name (normalized lowercase).
    Named(Box<str>),
}

impl SourceEncoding {
    /// Returns a human-readable encoding name.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Utf8 => "utf-8",
            Self::Utf8Bom => "utf-8-sig",
            Self::Named(name) => name,
        }
    }
}

/// Kind of error encountered during source ingestion/decoding.
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum SourceDecodeErrorKind {
    /// Source exceeded `u32::MAX` bytes.
    SourceTooLarge,
    /// Source contained an embedded NUL byte (`\0`).
    NullByte,
    /// UTF-8 BOM conflicted with a non-UTF-8 PEP 263 coding cookie.
    BomEncodingConflict { declared: String },
    /// PEP 263 coding cookie named an unknown or unsupported encoding.
    UnknownEncoding { name: String },
    /// Raw byte sequence was invalid under the active source encoding.
    InvalidBytes { encoding: String },
}

/// Failure during [`SourceText::from_str`] or [`SourceText::from_bytes`].
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct SourceDecodeError {
    /// Machine-readable error category.
    pub kind: SourceDecodeErrorKind,
    /// Approximate byte span of the error.
    pub range: TextRange,
    /// Human-readable error message.
    pub message: String,
}

impl fmt::Display for SourceDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SourceDecodeError {}

/// Validated, UTF-8-decoded Python source text with precomputed [`LineIndex`].
#[derive(Clone, Debug)]
pub struct SourceText<'a> {
    text: Cow<'a, str>,
    encoding: SourceEncoding,
    input_kind: SourceInputKind,
    line_index: LineIndex,
}

impl<'a> SourceText<'a> {
    /// Wraps an already-decoded `&str` with zero copies.
    ///
    /// Matches CPython `ast.parse(str)`: does NOT strip a leading `\u{FEFF}` BOM and does NOT
    /// interpret PEP 263 cookies, while rejecting embedded NUL bytes (`\0`).
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(source: &'a str) -> Result<Self, SourceDecodeError> {
        if TextSize::try_from_usize(source.len()).is_none() {
            return Err(SourceDecodeError {
                kind: SourceDecodeErrorKind::SourceTooLarge,
                range: TextRange::ZERO,
                message: "source exceeds maximum supported size of 4 GiB".to_owned(),
            });
        }

        check_no_nul(source.as_bytes())?;
        let line_index = LineIndex::new(source);
        Ok(Self {
            text: Cow::Borrowed(source),
            encoding: SourceEncoding::Utf8,
            input_kind: SourceInputKind::Str,
            line_index,
        })
    }

    /// Decodes a raw byte slice according to UTF-8 BOM and PEP 263 coding-cookie rules.
    ///
    /// Performs zero copies when the input is valid UTF-8 without a BOM (or with a BOM stripped
    /// via sub-slicing).
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, SourceDecodeError> {
        if TextSize::try_from_usize(bytes.len()).is_none() {
            return Err(SourceDecodeError {
                kind: SourceDecodeErrorKind::SourceTooLarge,
                range: TextRange::ZERO,
                message: "source exceeds maximum supported size of 4 GiB".to_owned(),
            });
        }

        let (had_bom, rest) = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            (true, &bytes[3..])
        } else {
            (false, bytes)
        };

        // Check for NUL bytes in raw input before PEP 263 scanning (matches CPython's
        // utf-8/single-byte tokenizer behavior).
        check_no_nul(rest)?;

        let cookie = find_pep263_encoding(rest);

        if had_bom {
            if let Some(ref declared) = cookie
                && !is_utf8_alias(declared)
            {
                return Err(SourceDecodeError {
                    kind: SourceDecodeErrorKind::BomEncodingConflict {
                        declared: declared.clone(),
                    },
                    range: TextRange::ZERO,
                    message: format!("encoding problem: {declared} with BOM"),
                });
            }

            let decoded = std::str::from_utf8(rest).map_err(|err| SourceDecodeError {
                kind: SourceDecodeErrorKind::InvalidBytes {
                    encoding: "utf-8".to_owned(),
                },
                range: TextRange::from_usize(
                    err.valid_up_to(),
                    err.valid_up_to().saturating_add(1),
                ),
                message: format!(
                    "Non-UTF-8 code starting with byte 0x{:02x} at byte offset {}",
                    rest.get(err.valid_up_to()).copied().unwrap_or(0),
                    err.valid_up_to()
                ),
            })?;

            let line_index = LineIndex::new(decoded);
            return Ok(Self {
                text: Cow::Borrowed(decoded),
                encoding: SourceEncoding::Utf8Bom,
                input_kind: SourceInputKind::Bytes,
                line_index,
            });
        }

        let Some(declared) = cookie else {
            // Default PEP 3120 encoding is UTF-8.
            let decoded = std::str::from_utf8(rest).map_err(|err| SourceDecodeError {
                kind: SourceDecodeErrorKind::InvalidBytes {
                    encoding: "utf-8".to_owned(),
                },
                range: TextRange::from_usize(
                    err.valid_up_to(),
                    err.valid_up_to().saturating_add(1),
                ),
                message: format!(
                    "Non-UTF-8 code starting with byte 0x{:02x} at byte offset {}",
                    rest.get(err.valid_up_to()).copied().unwrap_or(0),
                    err.valid_up_to()
                ),
            })?;

            let line_index = LineIndex::new(decoded);
            return Ok(Self {
                text: Cow::Borrowed(decoded),
                encoding: SourceEncoding::Utf8,
                input_kind: SourceInputKind::Bytes,
                line_index,
            });
        };

        let normalized = normalize_encoding_name(&declared);

        if is_utf8_alias(&declared) {
            let decoded = std::str::from_utf8(rest).map_err(|err| SourceDecodeError {
                kind: SourceDecodeErrorKind::InvalidBytes {
                    encoding: declared.clone(),
                },
                range: TextRange::from_usize(
                    err.valid_up_to(),
                    err.valid_up_to().saturating_add(1),
                ),
                message: format!(
                    "invalid UTF-8 byte 0x{:02x} at byte offset {}",
                    rest.get(err.valid_up_to()).copied().unwrap_or(0),
                    err.valid_up_to()
                ),
            })?;

            let line_index = LineIndex::new(decoded);
            return Ok(Self {
                text: Cow::Borrowed(decoded),
                encoding: SourceEncoding::Named(normalized.into_boxed_str()),
                input_kind: SourceInputKind::Bytes,
                line_index,
            });
        }

        if is_ascii_alias(&normalized) {
            if let Some(pos) = rest.iter().position(|&b| b >= 0x80) {
                return Err(SourceDecodeError {
                    kind: SourceDecodeErrorKind::InvalidBytes { encoding: declared },
                    range: TextRange::from_usize(pos, pos.saturating_add(1)),
                    message: format!(
                        "encoding problem: non-ASCII byte 0x{:02x} at offset {pos}",
                        rest.get(pos).copied().unwrap_or(0)
                    ),
                });
            }
            let decoded = std::str::from_utf8(rest).map_err(|err| SourceDecodeError {
                kind: SourceDecodeErrorKind::InvalidBytes {
                    encoding: declared.clone(),
                },
                range: TextRange::from_usize(
                    err.valid_up_to(),
                    err.valid_up_to().saturating_add(1),
                ),
                message: "invalid ASCII sequence".to_owned(),
            })?;
            let line_index = LineIndex::new(decoded);
            return Ok(Self {
                text: Cow::Borrowed(decoded),
                encoding: SourceEncoding::Named(normalized.into_boxed_str()),
                input_kind: SourceInputKind::Bytes,
                line_index,
            });
        }

        if is_latin1_alias(&normalized) {
            // Exact Python ISO-8859-1 semantics: byte 0x00..=0xFF maps 1-to-1 to U+0000..=U+00FF.
            // Note: encoding_rs treats "iso-8859-1" as WHATWG windows-1252, which differs on 0x80..=0x9F.
            let mut decoded = String::with_capacity(rest.len());
            for &b in rest {
                decoded.push(b as char);
            }
            if TextSize::try_from_usize(decoded.len()).is_none() {
                return Err(SourceDecodeError {
                    kind: SourceDecodeErrorKind::SourceTooLarge,
                    range: TextRange::ZERO,
                    message: "decoded source exceeds maximum supported size of 4 GiB".to_owned(),
                });
            }
            check_no_nul(decoded.as_bytes())?;
            let line_index = LineIndex::new(&decoded);
            return Ok(Self {
                text: Cow::Owned(decoded),
                encoding: SourceEncoding::Named(normalized.into_boxed_str()),
                input_kind: SourceInputKind::Bytes,
                line_index,
            });
        }

        let Some(enc) = resolve_encoding_rs(&normalized) else {
            return Err(SourceDecodeError {
                kind: SourceDecodeErrorKind::UnknownEncoding {
                    name: declared.clone(),
                },
                range: TextRange::ZERO,
                message: format!("encoding problem: {declared}"),
            });
        };

        let (decoded_cow, had_errors) = enc.decode_without_bom_handling(rest);
        if had_errors {
            return Err(SourceDecodeError {
                kind: SourceDecodeErrorKind::InvalidBytes {
                    encoding: declared.clone(),
                },
                range: TextRange::ZERO,
                message: format!("encoding problem: invalid byte sequence for {declared}"),
            });
        }

        if TextSize::try_from_usize(decoded_cow.len()).is_none() {
            return Err(SourceDecodeError {
                kind: SourceDecodeErrorKind::SourceTooLarge,
                range: TextRange::ZERO,
                message: "decoded source exceeds maximum supported size of 4 GiB".to_owned(),
            });
        }

        check_no_nul(decoded_cow.as_bytes())?;
        let decoded_owned = decoded_cow.into_owned();
        let line_index = LineIndex::new(&decoded_owned);
        Ok(Self {
            text: Cow::Owned(decoded_owned),
            encoding: SourceEncoding::Named(normalized.into_boxed_str()),
            input_kind: SourceInputKind::Bytes,
            line_index,
        })
    }

    /// Returns the decoded UTF-8 source text.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Returns the detected source encoding.
    #[inline]
    pub fn encoding(&self) -> &SourceEncoding {
        &self.encoding
    }

    /// Returns whether this source came from `&str` or `&[u8]`.
    #[inline]
    pub fn input_kind(&self) -> SourceInputKind {
        self.input_kind
    }

    /// Returns the precomputed [`LineIndex`].
    #[inline]
    pub fn line_index(&self) -> &LineIndex {
        &self.line_index
    }
}

fn check_no_nul(bytes: &[u8]) -> Result<(), SourceDecodeError> {
    if let Some(pos) = bytes.iter().position(|&b| b == 0) {
        return Err(SourceDecodeError {
            kind: SourceDecodeErrorKind::NullByte,
            range: TextRange::from_usize(pos, pos.saturating_add(1)),
            message: "source code cannot contain null bytes".to_owned(),
        });
    }
    Ok(())
}

/// Scans line 1 (and line 2 iff line 1 is blank or comment-only) for a PEP 263 coding cookie.
///
/// Exact PEP 263 regex: `^[ \t\f]*#.*?coding[:=][ \t]*([-_.a-zA-Z0-9]+)`.
pub fn find_pep263_encoding(bytes: &[u8]) -> Option<String> {
    let (line1, rest) = split_first_line(bytes);
    if let Some(enc) = parse_coding_comment(line1) {
        return Some(enc);
    }
    if is_blank_or_comment_line(line1) {
        let (line2, _) = split_first_line(rest);
        return parse_coding_comment(line2);
    }
    None
}

fn split_first_line(bytes: &[u8]) -> (&[u8], &[u8]) {
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            return (&bytes[..i], &bytes[i + 1..]);
        }
        if b == b'\r' {
            let next = if bytes.get(i + 1).copied() == Some(b'\n') {
                i + 2
            } else {
                i + 1
            };
            return (&bytes[..i], &bytes[next..]);
        }
    }
    (bytes, &[])
}

fn is_blank_or_comment_line(line: &[u8]) -> bool {
    let mut i = 0;
    while let Some(&b) = line.get(i) {
        match b {
            b' ' | b'\t' | b'\x0c' => i += 1,
            b'#' => return true,
            _ => return false,
        }
    }
    true
}

fn parse_coding_comment(line: &[u8]) -> Option<String> {
    let mut i = 0;
    while let Some(&b) = line.get(i) {
        if matches!(b, b' ' | b'\t' | b'\x0c') {
            i += 1;
        } else {
            break;
        }
    }
    if line.get(i).copied() != Some(b'#') {
        return None;
    }
    i += 1;

    // Find "coding" followed by ':' or '=' anywhere in the comment body.
    while i + 7 <= line.len() {
        if line.get(i..i + 6) == Some(b"coding")
            && matches!(line.get(i + 6).copied(), Some(b':' | b'='))
        {
            let mut j = i + 7;
            while matches!(line.get(j).copied(), Some(b' ' | b'\t')) {
                j += 1;
            }
            let start = j;
            while let Some(&b) = line.get(j) {
                if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') {
                    j += 1;
                } else {
                    break;
                }
            }
            if j > start {
                let raw = line.get(start..j)?;
                return std::str::from_utf8(raw).ok().map(str::to_owned);
            }
        }
        i += 1;
    }
    None
}

fn normalize_encoding_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch == '_' {
            out.push('-');
        } else {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn is_utf8_alias(name: &str) -> bool {
    let norm = normalize_encoding_name(name);
    matches!(
        norm.as_str(),
        "utf-8" | "utf8" | "u8" | "utf" | "utf8-ucs2" | "utf8-ucs4" | "utf-8-sig"
    ) || norm.starts_with("utf-8-")
        || norm.starts_with("utf8-")
}

fn is_ascii_alias(normalized: &str) -> bool {
    matches!(normalized, "ascii" | "us-ascii" | "646")
}

fn is_latin1_alias(normalized: &str) -> bool {
    matches!(
        normalized,
        "latin-1" | "latin1" | "iso-8859-1" | "iso8859-1" | "8859" | "cp819" | "latin" | "l1"
    )
}

fn resolve_encoding_rs(normalized: &str) -> Option<&'static Encoding> {
    if let Some(enc) = Encoding::for_label(normalized.as_bytes()) {
        return Some(enc);
    }
    // Common Python codec aliases not directly in WHATWG label table.
    let alias = match normalized {
        "cp1250" => "windows-1250",
        "cp1251" => "windows-1251",
        "cp1252" => "windows-1252",
        "cp1253" => "windows-1253",
        "cp1254" => "windows-1254",
        "cp1255" => "windows-1255",
        "cp1256" => "windows-1256",
        "cp1257" => "windows-1257",
        "cp1258" => "windows-1258",
        "cp932" | "sjis" | "shift-jis" => "shift_jis",
        "cp936" | "gb2312" => "gbk",
        "cp949" | "euc-kr" => "euc-kr",
        "cp950" | "big5" => "big5",
        "mac-roman" | "macintosh" => "macintosh",
        _ => return None,
    };
    Encoding::for_label(alias.as_bytes())
}
