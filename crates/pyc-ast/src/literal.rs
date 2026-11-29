//! Lossless Python literal value representations and exact CPython `repr()` formatters.

use std::fmt;

use num_bigint::BigUint;

/// Lossless decoded Python `str` literal supporting lone UTF-16 surrogates (`\uD800`..=`\uDFFF`).
///
/// The fast path stores valid UTF-8 directly in `Utf8(Box<str>)`. Strings containing lone
/// surrogates (present in CPython's own test suite) fall back to `Wtf8(Box<[u8]>)`, encoding
/// each scalar or surrogate codepoint (`0x0000..=0x10FFFF`) as 1–4 UTF-8/WTF-8 bytes without
/// merging adjacent surrogate pairs (matching Python `str` semantics).
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub enum PyStr {
    /// Valid UTF-8 fast path.
    Utf8(Box<str>),
    /// Lossless WTF-8 byte buffer storing arbitrary Unicode codepoints including lone surrogates.
    Wtf8(Box<[u8]>),
}

impl Default for PyStr {
    fn default() -> Self {
        Self::Utf8(Box::from(""))
    }
}

impl PyStr {
    /// Empty string.
    pub fn empty() -> Self {
        Self::Utf8(Box::from(""))
    }

    /// Creates a `PyStr` from valid UTF-8.
    #[inline]
    pub fn from_utf8(s: impl Into<Box<str>>) -> Self {
        Self::Utf8(s.into())
    }

    /// Creates a `PyStr` from raw WTF-8 bytes (or UTF-8 if valid UTF-8).
    pub fn from_wtf8_bytes(bytes: Vec<u8>) -> Self {
        match String::from_utf8(bytes) {
            Ok(s) => Self::Utf8(s.into_boxed_str()),
            Err(err) => Self::Wtf8(err.into_bytes().into_boxed_slice()),
        }
    }

    /// Returns `&str` if this string contains no lone surrogates.
    #[inline]
    pub fn as_utf8(&self) -> Option<&str> {
        match self {
            Self::Utf8(s) => Some(s),
            Self::Wtf8(_) => None,
        }
    }

    /// Returns `true` if the string has zero codepoints.
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Utf8(s) => s.is_empty(),
            Self::Wtf8(b) => b.is_empty(),
        }
    }

    /// Returns the raw backing bytes (UTF-8 or WTF-8).
    #[inline]
    pub fn as_raw_bytes(&self) -> &[u8] {
        match self {
            Self::Utf8(s) => s.as_bytes(),
            Self::Wtf8(b) => b,
        }
    }

    /// Concatenates two `PyStr` values, staying on the `Utf8` fast path whenever possible.
    pub fn concat(parts: &[Self]) -> Self {
        let all_utf8 = parts.iter().all(|p| matches!(p, Self::Utf8(_)));
        if all_utf8 {
            let total_len: usize = parts.iter().map(|p| p.as_raw_bytes().len()).sum();
            let mut out = String::with_capacity(total_len);
            for p in parts {
                if let Self::Utf8(s) = p {
                    out.push_str(s);
                }
            }
            Self::Utf8(out.into_boxed_str())
        } else {
            let total_len: usize = parts.iter().map(|p| p.as_raw_bytes().len()).sum();
            let mut out = Vec::with_capacity(total_len);
            for p in parts {
                out.extend_from_slice(p.as_raw_bytes());
            }
            Self::Wtf8(out.into_boxed_slice())
        }
    }

    /// Iterates over every Unicode codepoint (`0x0000..=0x10FFFF`), including lone surrogates.
    pub fn codepoints(&self) -> Codepoints<'_> {
        Codepoints {
            bytes: self.as_raw_bytes(),
            pos: 0,
        }
    }
}

/// Builder for decoding Python string literals into [`PyStr`] without allocating WTF-8 unless needed.
#[derive(Clone, Debug, Default)]
pub struct PyStrBuilder {
    utf8: String,
    wtf8: Option<Vec<u8>>,
}

impl PyStrBuilder {
    /// Creates an empty builder with capacity hint `cap`.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            utf8: String::with_capacity(cap),
            wtf8: None,
        }
    }

    /// Appends a valid UTF-8 slice.
    #[inline]
    pub fn push_str(&mut self, s: &str) {
        if let Some(buf) = &mut self.wtf8 {
            buf.extend_from_slice(s.as_bytes());
        } else {
            self.utf8.push_str(s);
        }
    }

    /// Appends a valid Rust `char`.
    #[inline]
    pub fn push_char(&mut self, ch: char) {
        if let Some(buf) = &mut self.wtf8 {
            let mut tmp = [0u8; 4];
            let encoded = ch.encode_utf8(&mut tmp);
            buf.extend_from_slice(encoded.as_bytes());
        } else {
            self.utf8.push(ch);
        }
    }

    /// Appends an arbitrary Unicode codepoint `0x0000..=0x10FFFF`, including lone surrogates.
    pub fn push_codepoint(&mut self, cp: u32) {
        if let Some(ch) = char::from_u32(cp) {
            self.push_char(ch);
            return;
        }
        // Lone surrogate (0xD800..=0xDFFF): promote to WTF-8 and encode as 3 bytes.
        if (0xD800..=0xDFFF).contains(&cp) {
            let buf = self
                .wtf8
                .get_or_insert_with(|| std::mem::take(&mut self.utf8).into_bytes());
            buf.push(0xE0 | ((cp >> 12) as u8 & 0x0F));
            buf.push(0x80 | ((cp >> 6) as u8 & 0x3F));
            buf.push(0x80 | (cp as u8 & 0x3F));
        }
    }

    /// Finishes building the [`PyStr`].
    pub fn finish(self) -> PyStr {
        match self.wtf8 {
            Some(buf) => PyStr::Wtf8(buf.into_boxed_slice()),
            None => PyStr::Utf8(self.utf8.into_boxed_str()),
        }
    }
}

/// Iterator over Unicode codepoints (`u32`) in a [`PyStr`], including lone surrogates.
#[derive(Clone, Debug)]
pub struct Codepoints<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Iterator for Codepoints<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        let b0 = *self.bytes.get(self.pos)?;
        if b0 < 0x80 {
            self.pos += 1;
            return Some(u32::from(b0));
        }
        if b0 & 0xE0 == 0xC0 {
            let b1 = self.bytes.get(self.pos + 1).copied().unwrap_or(0);
            self.pos = (self.pos + 2).min(self.bytes.len());
            return Some((u32::from(b0 & 0x1F) << 6) | u32::from(b1 & 0x3F));
        }
        if b0 & 0xF0 == 0xE0 {
            let b1 = self.bytes.get(self.pos + 1).copied().unwrap_or(0);
            let b2 = self.bytes.get(self.pos + 2).copied().unwrap_or(0);
            self.pos = (self.pos + 3).min(self.bytes.len());
            return Some(
                (u32::from(b0 & 0x0F) << 12) | (u32::from(b1 & 0x3F) << 6) | u32::from(b2 & 0x3F),
            );
        }
        let b1 = self.bytes.get(self.pos + 1).copied().unwrap_or(0);
        let b2 = self.bytes.get(self.pos + 2).copied().unwrap_or(0);
        let b3 = self.bytes.get(self.pos + 3).copied().unwrap_or(0);
        self.pos = (self.pos + 4).min(self.bytes.len());
        Some(
            (u32::from(b0 & 0x07) << 18)
                | (u32::from(b1 & 0x3F) << 12)
                | (u32::from(b2 & 0x3F) << 6)
                | u32::from(b3 & 0x3F),
        )
    }
}

/// Non-negative Python integer literal value (negative signs are always `UnaryOp::USub`).
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub enum IntValue {
    /// Unboxed fast path for values `<= u64::MAX` (covers `2^63` for `-i64::MIN`).
    Small(u64),
    /// Arbitrary-precision slow path for values `> u64::MAX`.
    Big(Box<BigUint>),
}

impl IntValue {
    /// Zero integer literal.
    pub const ZERO: Self = Self::Small(0);

    /// Creates an `IntValue` from a `u64`.
    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self::Small(v)
    }

    /// Creates an `IntValue` from a `BigUint`, normalizing small values to [`IntValue::Small`].
    pub fn from_biguint(v: BigUint) -> Self {
        if let Ok(small) = u64::try_from(&v) {
            Self::Small(small)
        } else {
            Self::Big(Box::new(v))
        }
    }

    /// Returns `true` if the value is zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        match self {
            Self::Small(v) => *v == 0,
            Self::Big(v) => v.bits() == 0,
        }
    }
}

impl fmt::Display for IntValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Small(v) => write!(f, "{v}"),
            Self::Big(v) => write!(f, "{v}"),
        }
    }
}

/// Optional `Constant.kind` provenance tag for Python `u"..."` string literals.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub enum StringKind {
    /// Ordinary string literal (`Constant.kind = None`).
    #[default]
    None,
    /// `u"..."` / `U"..."` literal (`Constant.kind = 'u'`).
    Unicode,
}

/// F-string / t-string conversion flag (`!s`, `!r`, `!a`, or none).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
#[repr(i8)]
pub enum ConversionFlag {
    /// No conversion (`-1` in CPython AST).
    #[default]
    None = -1,
    /// `!s` (`115` = `ord('s')`).
    Str = 115,
    /// `!r` (`114` = `ord('r')`).
    Repr = 114,
    /// `!a` (`97` = `ord('a')`).
    Ascii = 97,
}

impl ConversionFlag {
    /// Returns CPython's integer representation (`-1`, `115`, `114`, or `97`).
    #[inline]
    pub const fn as_i8(self) -> i8 {
        self as i8
    }

    /// Parses a conversion byte (`b's'`, `b'r'`, `b'a'`).
    #[inline]
    pub const fn from_byte(b: u8) -> Option<Self> {
        match b {
            b's' => Some(Self::Str),
            b'r' => Some(Self::Repr),
            b'a' => Some(Self::Ascii),
            _ => None,
        }
    }
}

/// Formats a [`PyStr`] using Python's `repr(str)` rules for `ast.dump` parity.
pub fn format_py_str_repr(s: &PyStr) -> String {
    let mut has_single = false;
    let mut has_double = false;
    for cp in s.codepoints() {
        if cp == u32::from(b'\'') {
            has_single = true;
        } else if cp == u32::from(b'"') {
            has_double = true;
        }
    }
    let quote = if has_single && !has_double { '"' } else { '\'' };

    let mut out = String::with_capacity(s.as_raw_bytes().len() + 2);
    out.push(quote);
    for cp in s.codepoints() {
        match cp {
            0x5C => out.push_str("\\\\"),
            0x09 => out.push_str("\\t"),
            0x0A => out.push_str("\\n"),
            0x0D => out.push_str("\\r"),
            c if c == u32::from(quote as u8) => {
                out.push('\\');
                out.push(quote);
            }
            0x20..=0x7E => {
                if let Some(ch) = char::from_u32(cp) {
                    out.push(ch);
                }
            }
            0x00..=0x1F | 0x7F..=0x9F | 0xAD => {
                // ASCII control chars, C1 controls, soft hyphen -> \xHH
                use std::fmt::Write;
                let _ = write!(out, "\\x{cp:02x}");
            }
            0xD800..=0xDFFF => {
                // Lone surrogate -> \uHHHH
                use std::fmt::Write;
                let _ = write!(out, "\\u{cp:04x}");
            }
            _ => {
                if let Some(ch) = char::from_u32(cp) {
                    if is_py_printable(ch) {
                        out.push(ch);
                    } else if cp <= 0xFF {
                        use std::fmt::Write;
                        let _ = write!(out, "\\x{cp:02x}");
                    } else if cp <= 0xFFFF {
                        use std::fmt::Write;
                        let _ = write!(out, "\\u{cp:04x}");
                    } else {
                        use std::fmt::Write;
                        let _ = write!(out, "\\U{cp:08x}");
                    }
                }
            }
        }
    }
    out.push(quote);
    out
}

#[inline]
fn is_py_printable(ch: char) -> bool {
    pyc_source::is_py_printable(ch)
}

/// Formats a byte slice using exact Python `repr(bytes)` rules (`b'...'` / `b"..."`).
pub fn format_py_bytes_repr(bytes: &[u8]) -> String {
    let has_single = bytes.contains(&b'\'');
    let has_double = bytes.contains(&b'"');
    let quote = if has_single && !has_double {
        b'"'
    } else {
        b'\''
    };

    let mut out = String::with_capacity(bytes.len() + 3);
    out.push('b');
    out.push(quote as char);
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(quote as char);
            }
            0x20..=0x7E => out.push(b as char),
            _ => {
                use std::fmt::Write;
                let _ = write!(out, "\\x{b:02x}");
            }
        }
    }
    out.push(quote as char);
    out
}

/// Formats a `f64` using CPython's exact `float.__repr__` shortest-roundtrip conventions.
pub fn format_py_float_repr(value: f64) -> String {
    format_py_real(value, true)
}

/// Formats an imaginary literal `0 + imag*j` using CPython's exact `complex.__repr__` conventions.
pub fn format_py_complex_repr(imag: f64) -> String {
    let mut s = format_py_real(imag, false);
    s.push('j');
    s
}

fn format_py_real(value: f64, require_decimal_point: bool) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    let neg = value.is_sign_negative();
    let abs = value.abs();
    if abs.is_infinite() {
        return if neg {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if abs == 0.0 {
        let base = if require_decimal_point { "0.0" } else { "0" };
        return if neg {
            format!("-{base}")
        } else {
            base.to_owned()
        };
    }

    // Use Rust's shortest round-trip scientific notation (`format!("{abs:e}")`), then apply
    // CPython's exact threshold (fixed-point for 1e-4 <= abs < 1e16, scientific otherwise).
    let sci = format!("{abs:e}");
    let Some((mantissa_str, exp_str)) = sci.split_once('e') else {
        return sci;
    };
    let Ok(exp) = exp_str.parse::<i32>() else {
        return sci;
    };

    // Strip '.' from mantissa to obtain exact significant digit string.
    let mut digits = String::with_capacity(mantissa_str.len());
    for ch in mantissa_str.chars() {
        if ch != '.' {
            digits.push(ch);
        }
    }

    let mut out = String::with_capacity(digits.len() + 8);
    if neg {
        out.push('-');
    }

    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_digits = (exp + 1) as usize;
            if int_digits >= digits.len() {
                out.push_str(&digits);
                for _ in 0..(int_digits - digits.len()) {
                    out.push('0');
                }
                if require_decimal_point {
                    out.push_str(".0");
                }
            } else {
                out.push_str(&digits[..int_digits]);
                out.push('.');
                out.push_str(&digits[int_digits..]);
            }
        } else {
            out.push_str("0.");
            let leading_zeros = (-exp - 1) as usize;
            for _ in 0..leading_zeros {
                out.push('0');
            }
            out.push_str(&digits);
        }
    } else {
        // Scientific notation: first digit, optional '.' + remaining digits, 'e', sign, >=2 exp digits.
        let mut chars = digits.chars();
        if let Some(first) = chars.next() {
            out.push(first);
        }
        let rest: &str = chars.as_str();
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        use std::fmt::Write;
        if exp >= 0 {
            let _ = write!(out, "e+{exp:02}");
        } else {
            let abs_exp = exp.unsigned_abs();
            let _ = write!(out, "e-{abs_exp:02}");
        }
    }

    out
}
