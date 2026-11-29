//! Python string, bytes, and f-string/t-string escape decoding and expression-text extraction.

use pyc_ast::{PyStr, PyStrBuilder};
use pyc_diagnostics::{Diagnostic, DiagnosticCode};
use pyc_source::{PythonVersion, TextRange};

use crate::token::TokenFlags;
use crate::unicode_names::lookup_unicode_name;

/// Decodes a complete string literal token (`&src[tok.range]`) into a lossless [`PyStr`].
pub fn decode_string_literal(
    raw_token: &str,
    flags: TokenFlags,
    range: TextRange,
    version: PythonVersion,
    diagnostics: &mut Vec<Diagnostic>,
) -> PyStr {
    let body = strip_string_delimiters(raw_token, flags);
    decode_str_body(
        body,
        flags.contains(TokenFlags::RAW),
        false,
        range,
        version,
        diagnostics,
    )
}

/// Decodes an `FStringMiddle` or `TStringMiddle` token body (already stripped of outer quotes).
pub fn decode_ftstring_middle(
    raw_body: &str,
    flags: TokenFlags,
    range: TextRange,
    version: PythonVersion,
    diagnostics: &mut Vec<Diagnostic>,
) -> PyStr {
    let unescape_braces = !flags.contains(TokenFlags::IN_FORMAT_SPEC);
    decode_str_body(
        raw_body,
        flags.contains(TokenFlags::RAW),
        unescape_braces,
        range,
        version,
        diagnostics,
    )
}

/// Decodes a complete bytes literal token (`&src[tok.range]`) into raw bytes.
pub fn decode_bytes_literal(
    raw_token: &str,
    flags: TokenFlags,
    range: TextRange,
    version: PythonVersion,
    diagnostics: &mut Vec<Diagnostic>,
) -> Box<[u8]> {
    let body = strip_string_delimiters(raw_token, flags);
    let is_raw = flags.contains(TokenFlags::RAW);
    let bytes = body.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());

    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x80 {
            diagnostics.push(Diagnostic::error(
                DiagnosticCode::SyntaxError,
                "bytes can only contain ASCII literal characters",
                range,
            ));
            // Skip entire UTF-8 char cleanly.
            i += 1;
            while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                i += 1;
            }
            continue;
        }
        if b == b'\r' {
            if bytes.get(i + 1).copied() == Some(b'\n') {
                i += 2;
            } else {
                i += 1;
            }
            out.push(b'\n');
            continue;
        }
        if !is_raw && b == b'\\' {
            i += 1;
            let Some(&esc) = bytes.get(i) else {
                out.push(b'\\');
                break;
            };
            match esc {
                b'\n' => {
                    i += 1;
                }
                b'\r' => {
                    i += 1;
                    if bytes.get(i).copied() == Some(b'\n') {
                        i += 1;
                    }
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 1;
                }
                b'\'' => {
                    out.push(b'\'');
                    i += 1;
                }
                b'"' => {
                    out.push(b'"');
                    i += 1;
                }
                b'a' => {
                    out.push(0x07);
                    i += 1;
                }
                b'b' => {
                    out.push(0x08);
                    i += 1;
                }
                b'f' => {
                    out.push(0x0C);
                    i += 1;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 1;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 1;
                }
                b't' => {
                    out.push(b'\t');
                    i += 1;
                }
                b'v' => {
                    out.push(0x0B);
                    i += 1;
                }
                b'0'..=b'7' => {
                    let mut val = u32::from(esc - b'0');
                    i += 1;
                    for _ in 0..2 {
                        if let Some(&d @ b'0'..=b'7') = bytes.get(i) {
                            val = (val << 3) | u32::from(d - b'0');
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    if val > 0o377 {
                        emit_invalid_escape_warning(
                            &format!("\\{val:03o}"),
                            range,
                            version,
                            diagnostics,
                        );
                    }
                    out.push((val & 0xFF) as u8);
                }
                b'x' => {
                    if let (Some(h1), Some(h2)) = (
                        bytes.get(i + 1).and_then(|&c| hex_val(c)),
                        bytes.get(i + 2).and_then(|&c| hex_val(c)),
                    ) {
                        out.push((h1 << 4) | h2);
                        i += 3;
                    } else {
                        diagnostics.push(Diagnostic::error(
                            DiagnosticCode::SyntaxError,
                            "(value error) invalid \\x escape",
                            range,
                        ));
                        i += 1;
                    }
                }
                other => {
                    emit_invalid_escape_warning(
                        &format!("\\{}", other as char),
                        range,
                        version,
                        diagnostics,
                    );
                    out.push(b'\\');
                    if other >= 0x80 {
                        diagnostics.push(Diagnostic::error(
                            DiagnosticCode::SyntaxError,
                            "bytes can only contain ASCII literal characters",
                            range,
                        ));
                        i += 1;
                        while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                            i += 1;
                        }
                    } else {
                        out.push(other);
                        i += 1;
                    }
                }
            }
            continue;
        }

        out.push(b);
        i += 1;
    }

    out.into_boxed_slice()
}

/// Strips prefix characters (`r`, `u`, `b`, etc.) and opening/closing quotes from a complete literal.
pub fn strip_string_delimiters(raw_token: &str, flags: TokenFlags) -> &str {
    let quote = flags.quote_byte();
    let qlen = flags.quote_len();
    let bytes = raw_token.as_bytes();
    let start = bytes
        .iter()
        .position(|&b| b == quote)
        .map(|pos| pos.saturating_add(qlen))
        .unwrap_or(0);
    let end = if bytes.len() >= start.saturating_add(qlen)
        && bytes[bytes.len() - qlen..].iter().all(|&b| b == quote)
    {
        bytes.len() - qlen
    } else {
        bytes.len()
    };
    raw_token.get(start..end).unwrap_or("")
}

fn decode_str_body(
    body: &str,
    is_raw: bool,
    unescape_braces: bool,
    range: TextRange,
    version: PythonVersion,
    diagnostics: &mut Vec<Diagnostic>,
) -> PyStr {
    // Fast path: no backslashes, no CR, and (if unescape_braces) no braces.
    let bytes = body.as_bytes();
    let needs_processing = bytes.iter().any(|&b| {
        b == b'\r' || (!is_raw && b == b'\\') || (unescape_braces && (b == b'{' || b == b'}'))
    });
    if !needs_processing {
        return PyStr::from_utf8(body);
    }

    let mut out = PyStrBuilder::with_capacity(body.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];

        if b == b'\r' {
            if bytes.get(i + 1).copied() == Some(b'\n') {
                i += 2;
            } else {
                i += 1;
            }
            out.push_char('\n');
            continue;
        }

        if unescape_braces && (b == b'{' || b == b'}') {
            if bytes.get(i + 1).copied() == Some(b) {
                out.push_char(b as char);
                i += 2;
                continue;
            }
            out.push_char(b as char);
            i += 1;
            continue;
        }

        if !is_raw && b == b'\\' {
            i += 1;
            let Some(&esc) = bytes.get(i) else {
                out.push_char('\\');
                break;
            };
            match esc {
                b'\n' => {
                    i += 1;
                }
                b'\r' => {
                    i += 1;
                    if bytes.get(i).copied() == Some(b'\n') {
                        i += 1;
                    }
                }
                b'\\' => {
                    out.push_char('\\');
                    i += 1;
                }
                b'\'' => {
                    out.push_char('\'');
                    i += 1;
                }
                b'"' => {
                    out.push_char('"');
                    i += 1;
                }
                b'a' => {
                    out.push_char('\x07');
                    i += 1;
                }
                b'b' => {
                    out.push_char('\x08');
                    i += 1;
                }
                b'f' => {
                    out.push_char('\x0C');
                    i += 1;
                }
                b'n' => {
                    out.push_char('\n');
                    i += 1;
                }
                b'r' => {
                    out.push_char('\r');
                    i += 1;
                }
                b't' => {
                    out.push_char('\t');
                    i += 1;
                }
                b'v' => {
                    out.push_char('\x0B');
                    i += 1;
                }
                b'0'..=b'7' => {
                    let mut val = u32::from(esc - b'0');
                    i += 1;
                    for _ in 0..2 {
                        if let Some(&d @ b'0'..=b'7') = bytes.get(i) {
                            val = (val << 3) | u32::from(d - b'0');
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    if val > 0o377 {
                        emit_invalid_escape_warning(
                            &format!("\\{val:03o}"),
                            range,
                            version,
                            diagnostics,
                        );
                    }
                    out.push_codepoint(val);
                }
                b'x' => {
                    if let Some(cp) = parse_hex_digits(bytes, i + 1, 2) {
                        out.push_codepoint(cp);
                        i += 3;
                    } else {
                        diagnostics.push(Diagnostic::error(
                            DiagnosticCode::SyntaxError,
                            "(unicode error) 'unicodeescape' codec can't decode bytes: truncated \\xXX escape",
                            range,
                        ));
                        i += 1;
                    }
                }
                b'u' => {
                    if let Some(cp) = parse_hex_digits(bytes, i + 1, 4) {
                        // Lone surrogates are valid in Python str literals (stored losslessly via WTF-8).
                        out.push_codepoint(cp);
                        i += 5;
                    } else {
                        diagnostics.push(Diagnostic::error(
                            DiagnosticCode::SyntaxError,
                            "(unicode error) 'unicodeescape' codec can't decode bytes: truncated \\uXXXX escape",
                            range,
                        ));
                        i += 1;
                    }
                }
                b'U' => {
                    if let Some(cp) = parse_hex_digits(bytes, i + 1, 8) {
                        if cp <= 0x10_FFFF {
                            out.push_codepoint(cp);
                        } else {
                            diagnostics.push(Diagnostic::error(
                                DiagnosticCode::SyntaxError,
                                "(unicode error) 'unicodeescape' codec can't decode bytes: illegal Unicode character",
                                range,
                            ));
                        }
                        i += 9;
                    } else {
                        diagnostics.push(Diagnostic::error(
                            DiagnosticCode::SyntaxError,
                            "(unicode error) 'unicodeescape' codec can't decode bytes: truncated \\UXXXXXXXX escape",
                            range,
                        ));
                        i += 1;
                    }
                }
                b'N' => {
                    if bytes.get(i + 1).copied() == Some(b'{') {
                        let name_start = i + 2;
                        if let Some(rel_end) = bytes[name_start..].iter().position(|&c| c == b'}') {
                            let name_end = name_start + rel_end;
                            let name = body.get(name_start..name_end).unwrap_or("");
                            if let Some(ch) = lookup_unicode_name(name) {
                                out.push_char(ch);
                            } else {
                                diagnostics.push(Diagnostic::error(
                                    DiagnosticCode::SyntaxError,
                                    format!(
                                        "(unicode error) 'unicodeescape' codec can't decode bytes: unknown Unicode character name '{name}'"
                                    ),
                                    range,
                                ));
                            }
                            i = name_end + 1;
                        } else {
                            diagnostics.push(Diagnostic::error(
                                DiagnosticCode::SyntaxError,
                                "(unicode error) 'unicodeescape' codec can't decode bytes: malformed \\N character escape",
                                range,
                            ));
                            i += 2;
                        }
                    } else {
                        diagnostics.push(Diagnostic::error(
                            DiagnosticCode::SyntaxError,
                            "(unicode error) 'unicodeescape' codec can't decode bytes: malformed \\N character escape",
                            range,
                        ));
                        i += 1;
                    }
                }
                _ => {
                    // Unrecognized escape sequence: emit warning (3.6+) and keep backslash + char.
                    let rest = body.get(i..).unwrap_or("");
                    if let Some(ch) = rest.chars().next() {
                        emit_invalid_escape_warning(
                            &format!("\\{ch}"),
                            range,
                            version,
                            diagnostics,
                        );
                        out.push_char('\\');
                        out.push_char(ch);
                        i += ch.len_utf8();
                    } else {
                        out.push_char('\\');
                        break;
                    }
                }
            }
            continue;
        }

        // Copy contiguous safe UTF-8 chunk in one push.
        let chunk_start = i;
        if b < 0x80 {
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                if c >= 0x80
                    || c == b'\r'
                    || (!is_raw && c == b'\\')
                    || (unescape_braces && (c == b'{' || c == b'}'))
                {
                    break;
                }
                i += 1;
            }
            if let Some(slice) = body.get(chunk_start..i) {
                out.push_str(slice);
            }
        } else {
            let rest = body.get(i..).unwrap_or("");
            if let Some(ch) = rest.chars().next() {
                out.push_char(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    out.finish()
}

/// Extracts f-string debug `=` or PEP 750 `Interpolation.str` expression text from `src[range]`.
///
/// Mirrors CPython's `extract_fstring_expr`: preserves all leading/trailing whitespace, normalizes
/// `\r\n` and `\r` to `\n`, and strips `# ...` comments outside string literals (leaving the
/// terminating `\n` intact).
pub fn extract_ftstring_expr_text(src: &str, range: TextRange) -> PyStr {
    let slice = range.slice(src).unwrap_or("");
    let bytes = slice.as_bytes();
    let mut out = String::with_capacity(slice.len());

    let mut i = 0usize;
    let mut in_quote: Option<(u8, usize)> = None;

    while i < bytes.len() {
        let b = bytes[i];

        if let Some((q, qlen)) = in_quote {
            if b == b'\\' && i + 1 < bytes.len() {
                // Copy escaped character verbatim (normalizing CR).
                out.push('\\');
                i += 1;
                if bytes[i] == b'\r' {
                    if bytes.get(i + 1).copied() == Some(b'\n') {
                        i += 2;
                    } else {
                        i += 1;
                    }
                    out.push('\n');
                } else {
                    let rest = slice.get(i..).unwrap_or("");
                    if let Some(ch) = rest.chars().next() {
                        out.push(ch);
                        i += ch.len_utf8();
                    }
                }
                continue;
            }
            if b == q && bytes.len() >= i + qlen && bytes[i..i + qlen].iter().all(|&c| c == q) {
                for _ in 0..qlen {
                    out.push(q as char);
                }
                i += qlen;
                in_quote = None;
                continue;
            }
            if b == b'\r' {
                if bytes.get(i + 1).copied() == Some(b'\n') {
                    i += 2;
                } else {
                    i += 1;
                }
                out.push('\n');
                continue;
            }
            let rest = slice.get(i..).unwrap_or("");
            if let Some(ch) = rest.chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
            continue;
        }

        if b == b'#' {
            // Strip comment up to (not including) newline.
            while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            continue;
        }

        if b == b'\'' || b == b'"' {
            let qlen =
                if bytes.get(i + 1).copied() == Some(b) && bytes.get(i + 2).copied() == Some(b) {
                    3
                } else {
                    1
                };
            for _ in 0..qlen {
                out.push(b as char);
            }
            i += qlen;
            in_quote = Some((b, qlen));
            continue;
        }

        if b == b'\r' {
            if bytes.get(i + 1).copied() == Some(b'\n') {
                i += 2;
            } else {
                i += 1;
            }
            out.push('\n');
            continue;
        }

        let rest = slice.get(i..).unwrap_or("");
        if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    PyStr::from_utf8(out)
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_hex_digits(bytes: &[u8], start: usize, count: usize) -> Option<u32> {
    let slice = bytes.get(start..start + count)?;
    let mut val = 0u32;
    for &b in slice {
        val = (val << 4) | u32::from(hex_val(b)?);
    }
    Some(val)
}

fn emit_invalid_escape_warning(
    seq: &str,
    range: TextRange,
    version: PythonVersion,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if version >= PythonVersion::Py312 {
        diagnostics.push(Diagnostic::syntax_warning(
            DiagnosticCode::InvalidEscapeSequence,
            format!("invalid escape sequence '{seq}'"),
            range,
        ));
    } else if version >= PythonVersion::Py36 {
        diagnostics.push(Diagnostic::deprecation_warning(
            DiagnosticCode::InvalidEscapeSequence,
            format!("invalid escape sequence '{seq}'"),
            range,
        ));
    }
}
