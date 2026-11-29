//! Numeric literal parsing (`int`, `float`, `complex`) with CVE-2020-10735 digit-limit enforcement.

use num_bigint::BigUint;
use pyc_ast::IntValue;

/// Default CPython `sys.get_int_max_str_digits()` limit (4300 decimal digits).
pub const DEFAULT_INT_MAX_STR_DIGITS: usize = 4300;

/// Error decoding a numeric literal token.
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum NumberParseError {
    /// Decimal integer literal exceeded `int_max_str_digits`.
    ExceedsMaxDigits { digits: usize, limit: usize },
    /// Malformed numeric literal.
    InvalidLiteral,
}

/// Parses a lexed Python integer token (`decimal`, `0x...`, `0o...`, `0b...`) into [`IntValue`].
pub fn parse_int_literal(
    raw: &str,
    max_digits: Option<usize>,
) -> Result<IntValue, NumberParseError> {
    let bytes = raw.as_bytes();
    let (radix, body) = if bytes.len() >= 2 && bytes[0] == b'0' {
        match bytes[1] {
            b'x' | b'X' => (16u32, &raw[2..]),
            b'o' | b'O' => (8u32, &raw[2..]),
            b'b' | b'B' => (2u32, &raw[2..]),
            _ => (10u32, raw),
        }
    } else {
        (10u32, raw)
    };

    // Strip PEP 515 underscores only if present.
    let cleaned_owned: String;
    let digits_str = if body.as_bytes().contains(&b'_') {
        cleaned_owned = body
            .bytes()
            .filter(|&b| b != b'_')
            .map(char::from)
            .collect();
        cleaned_owned.as_str()
    } else {
        body
    };

    if digits_str.is_empty() {
        return Err(NumberParseError::InvalidLiteral);
    }

    // CPython's CVE-2020-10735 limit applies specifically to non-power-of-two (base 10) integer strings.
    if radix == 10
        && let Some(limit) = max_digits
        && digits_str.len() > limit
    {
        return Err(NumberParseError::ExceedsMaxDigits {
            digits: digits_str.len(),
            limit,
        });
    }

    // Fast path: fits directly in u64 without heap allocation.
    if let Ok(small) = u64::from_str_radix(digits_str, radix) {
        return Ok(IntValue::Small(small));
    }

    // Slow path: arbitrary-precision BigUint.
    BigUint::parse_bytes(digits_str.as_bytes(), radix)
        .map(IntValue::from_biguint)
        .ok_or(NumberParseError::InvalidLiteral)
}

/// Parses a lexed Python float literal (stripping `_`; overflow saturates to `+inf` matching CPython).
pub fn parse_float_literal(raw: &str) -> Result<f64, NumberParseError> {
    if !raw.as_bytes().contains(&b'_') {
        return raw
            .parse::<f64>()
            .map_err(|_| NumberParseError::InvalidLiteral);
    }
    let cleaned: String = raw.bytes().filter(|&b| b != b'_').map(char::from).collect();
    cleaned
        .parse::<f64>()
        .map_err(|_| NumberParseError::InvalidLiteral)
}

/// Parses a lexed Python imaginary literal (`...j` / `...J`) returning its imaginary component.
pub fn parse_complex_literal(raw: &str) -> Result<f64, NumberParseError> {
    let trimmed = raw
        .strip_suffix('j')
        .or_else(|| raw.strip_suffix('J'))
        .ok_or(NumberParseError::InvalidLiteral)?;
    parse_float_literal(trimmed)
}
