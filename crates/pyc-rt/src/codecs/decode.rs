//! Codec byte-to-string decoding and `unicode_escape` / `raw_unicode_escape` parsers.

#[allow(unused_imports)]
use super::*;

pub(super) fn decode_with_codec(
    data: &[u8],
    codec: BuiltinCodec,
    mode: ErrorMode,
    errors_name: &str,
) -> Option<PyStr> {
    let cname = codec.canonical_name();
    match codec {
        BuiltinCodec::Utf8 | BuiltinCodec::Utf8Sig => {
            let slice = if codec == BuiltinCodec::Utf8Sig && data.starts_with(&[0xEF, 0xBB, 0xBF]) {
                &data[3..]
            } else {
                data
            };
            if let Ok(valid) = std::str::from_utf8(slice) {
                return Some(PyStr::from_str_slice(valid));
            }
            let mut units: Vec<u32> = Vec::with_capacity(slice.len());
            let mut pos = 0;
            while pos < slice.len() {
                match std::str::from_utf8(&slice[pos..]) {
                    Ok(rest) => {
                        units.extend(rest.chars().map(|c| c as u32));
                        break;
                    }
                    Err(e) => {
                        let valid_len = e.valid_up_to();
                        if valid_len > 0
                            && let Ok(valid) = std::str::from_utf8(&slice[pos..pos + valid_len])
                        {
                            units.extend(valid.chars().map(|c| c as u32));
                        }
                        pos += valid_len;
                        // Check `surrogatepass` 3-byte WTF-8 surrogate sequence: ED A0..BF 80..BF.
                        if mode == ErrorMode::SurrogatePass
                            && pos + 3 <= slice.len()
                            && slice[pos] == 0xED
                            && (0xA0..=0xBF).contains(&slice[pos + 1])
                            && (0x80..=0xBF).contains(&slice[pos + 2])
                        {
                            let cp = ((u32::from(slice[pos] & 0x0F)) << 12)
                                | ((u32::from(slice[pos + 1] & 0x3F)) << 6)
                                | u32::from(slice[pos + 2] & 0x3F);
                            units.push(cp);
                            pos += 3;
                            continue;
                        }
                        let err_len = e.error_len().unwrap_or(slice.len() - pos).max(1);
                        let err_end = (pos + err_len).min(slice.len());
                        pos = handle_decode_err(
                            cname,
                            slice,
                            pos,
                            err_end,
                            "invalid continuation byte",
                            mode,
                            errors_name,
                            &mut units,
                        )?;
                    }
                }
            }
            Some(PyStr::from_codepoints(units))
        }
        BuiltinCodec::Ascii => {
            if data.is_ascii()
                && let Ok(s) = std::str::from_utf8(data)
            {
                return Some(PyStr::from_str_slice(s));
            }
            let mut units = Vec::with_capacity(data.len());
            let mut pos = 0;
            while pos < data.len() {
                let b = data[pos];
                if b < 0x80 {
                    units.push(u32::from(b));
                    pos += 1;
                } else {
                    pos = handle_decode_err(
                        "ascii",
                        data,
                        pos,
                        pos + 1,
                        "ordinal not in range(128)",
                        mode,
                        errors_name,
                        &mut units,
                    )?;
                }
            }
            Some(PyStr::from_codepoints(units))
        }
        BuiltinCodec::Latin1 => {
            if data.is_ascii()
                && let Ok(s) = std::str::from_utf8(data)
            {
                return Some(PyStr::from_str_slice(s));
            }
            let mut out = String::with_capacity(data.len() * 2);
            for &b in data {
                out.push(char::from(b));
            }
            Some(PyStr::from_string(out))
        }
        BuiltinCodec::Utf16 | BuiltinCodec::Utf16Le | BuiltinCodec::Utf16Be => {
            let (slice, le) = match codec {
                BuiltinCodec::Utf16Le => (data, true),
                BuiltinCodec::Utf16Be => (data, false),
                _ => {
                    if data.starts_with(&[0xFF, 0xFE]) {
                        (&data[2..], true)
                    } else if data.starts_with(&[0xFE, 0xFF]) {
                        (&data[2..], false)
                    } else {
                        (data, cfg!(target_endian = "little"))
                    }
                }
            };
            let mut units = Vec::with_capacity(slice.len() / 2);
            let mut pos = 0;
            while pos < slice.len() {
                if pos + 2 > slice.len() {
                    pos = handle_decode_err(
                        cname,
                        slice,
                        pos,
                        slice.len(),
                        "truncated data",
                        mode,
                        errors_name,
                        &mut units,
                    )?;
                    continue;
                }
                let u = if le {
                    u16::from_le_bytes([slice[pos], slice[pos + 1]])
                } else {
                    u16::from_be_bytes([slice[pos], slice[pos + 1]])
                };
                if (0xD800..=0xDBFF).contains(&u) {
                    if pos + 4 <= slice.len() {
                        let u2 = if le {
                            u16::from_le_bytes([slice[pos + 2], slice[pos + 3]])
                        } else {
                            u16::from_be_bytes([slice[pos + 2], slice[pos + 3]])
                        };
                        if (0xDC00..=0xDFFF).contains(&u2) {
                            let cp = 0x10000
                                + (((u32::from(u) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                            units.push(cp);
                            pos += 4;
                            continue;
                        }
                    }
                    if mode == ErrorMode::SurrogatePass {
                        units.push(u32::from(u));
                        pos += 2;
                    } else {
                        pos = handle_decode_err(
                            cname,
                            slice,
                            pos,
                            pos + 2,
                            "illegal encoding",
                            mode,
                            errors_name,
                            &mut units,
                        )?;
                    }
                } else if (0xDC00..=0xDFFF).contains(&u) {
                    if mode == ErrorMode::SurrogatePass {
                        units.push(u32::from(u));
                        pos += 2;
                    } else {
                        pos = handle_decode_err(
                            cname,
                            slice,
                            pos,
                            pos + 2,
                            "illegal encoding",
                            mode,
                            errors_name,
                            &mut units,
                        )?;
                    }
                } else {
                    units.push(u32::from(u));
                    pos += 2;
                }
            }
            Some(PyStr::from_codepoints(units))
        }
        BuiltinCodec::Utf32 | BuiltinCodec::Utf32Le | BuiltinCodec::Utf32Be => {
            let (slice, le) = match codec {
                BuiltinCodec::Utf32Le => (data, true),
                BuiltinCodec::Utf32Be => (data, false),
                _ => {
                    if data.starts_with(&[0xFF, 0xFE, 0x00, 0x00]) {
                        (&data[4..], true)
                    } else if data.starts_with(&[0x00, 0x00, 0xFE, 0xFF]) {
                        (&data[4..], false)
                    } else {
                        (data, cfg!(target_endian = "little"))
                    }
                }
            };
            let mut units = Vec::with_capacity(slice.len() / 4);
            let mut pos = 0;
            while pos < slice.len() {
                if pos + 4 > slice.len() {
                    pos = handle_decode_err(
                        cname,
                        slice,
                        pos,
                        slice.len(),
                        "truncated data",
                        mode,
                        errors_name,
                        &mut units,
                    )?;
                    continue;
                }
                let cp = if le {
                    u32::from_le_bytes([slice[pos], slice[pos + 1], slice[pos + 2], slice[pos + 3]])
                } else {
                    u32::from_be_bytes([slice[pos], slice[pos + 1], slice[pos + 2], slice[pos + 3]])
                };
                if cp > 0x10_FFFF
                    || ((0xD800..=0xDFFF).contains(&cp) && mode != ErrorMode::SurrogatePass)
                {
                    pos = handle_decode_err(
                        cname,
                        slice,
                        pos,
                        pos + 4,
                        "code point not in range(0x110000)",
                        mode,
                        errors_name,
                        &mut units,
                    )?;
                } else {
                    units.push(cp);
                    pos += 4;
                }
            }
            Some(PyStr::from_codepoints(units))
        }
        BuiltinCodec::RawUnicodeEscape => decode_unicode_escape(data, true, mode, errors_name),
        BuiltinCodec::UnicodeEscape => decode_unicode_escape(data, false, mode, errors_name),
        BuiltinCodec::EncodingRs(name, enc) => {
            let (cow, had_errors) = enc.decode_without_bom_handling(data);
            if !had_errors {
                return Some(PyStr::from_string(cow.into_owned()));
            }
            if mode == ErrorMode::Replace {
                return Some(PyStr::from_string(cow.into_owned()));
            }
            // Exact byte-stepping decoder for strict/ignore/surrogateescape/backslashreplace/custom.
            let mut units = Vec::with_capacity(data.len());
            let mut pos = 0;
            let mut decoder = enc.new_decoder_without_bom_handling();
            let mut tmp = String::with_capacity(16);
            while pos < data.len() {
                tmp.clear();
                let (res, read) =
                    decoder.decode_to_string_without_replacement(&data[pos..], &mut tmp, true);
                for ch in tmp.chars() {
                    units.push(ch as u32);
                }
                match res {
                    encoding_rs::DecoderResult::InputEmpty => {
                        pos += read;
                    }
                    encoding_rs::DecoderResult::OutputFull => {
                        pos += read;
                    }
                    encoding_rs::DecoderResult::Malformed(bad_len, _) => {
                        let bad_len = (bad_len as usize).max(1);
                        let err_start = (pos + read).saturating_sub(bad_len);
                        let err_end = (err_start + bad_len).min(data.len());
                        pos = handle_decode_err(
                            name,
                            data,
                            err_start,
                            err_end,
                            "illegal multibyte sequence",
                            mode,
                            errors_name,
                            &mut units,
                        )?;
                    }
                }
            }
            Some(PyStr::from_codepoints(units))
        }
    }
}

pub(super) fn parse_hex_n(data: &[u8], pos: usize, n: usize) -> Option<u32> {
    if pos + n > data.len() {
        return None;
    }
    let mut val = 0u32;
    for &b in &data[pos..pos + n] {
        let d = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'a'..=b'f' => u32::from(b - b'a') + 10,
            b'A'..=b'F' => u32::from(b - b'A') + 10,
            _ => return None,
        };
        val = (val << 4) | d;
    }
    Some(val)
}

pub(super) fn decode_unicode_escape(
    data: &[u8],
    raw: bool,
    mode: ErrorMode,
    errors_name: &str,
) -> Option<PyStr> {
    let cname = if raw {
        "raw-unicode-escape"
    } else {
        "unicode-escape"
    };
    let mut units = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        let b = data[i];
        if b != b'\\' {
            units.push(u32::from(b));
            i += 1;
            continue;
        }
        if raw {
            // In `raw_unicode_escape`, only an odd number of backslashes before `u`/`U` triggers escape.
            let bs_start = i;
            while i < data.len() && data[i] == b'\\' {
                i += 1;
            }
            let bs_count = i - bs_start;
            if bs_count % 2 == 1 && i < data.len() && (data[i] == b'u' || data[i] == b'U') {
                for _ in 0..(bs_count - 1) {
                    units.push(u32::from(b'\\'));
                }
                let need = if data[i] == b'u' { 4 } else { 8 };
                if let Some(cp) = parse_hex_n(data, i + 1, need)
                    && cp <= 0x10_FFFF
                {
                    units.push(cp);
                    i += 1 + need;
                } else {
                    let err_end = (i + 1 + need).min(data.len());
                    i = handle_decode_err(
                        cname,
                        data,
                        i - 1,
                        err_end,
                        "truncated \\uXXXX escape",
                        mode,
                        errors_name,
                        &mut units,
                    )?;
                }
            } else {
                for _ in 0..bs_count {
                    units.push(u32::from(b'\\'));
                }
            }
            continue;
        }
        // Standard `unicode_escape`:
        if i + 1 >= data.len() {
            i = handle_decode_err(
                cname,
                data,
                i,
                data.len(),
                "\\ at end of string",
                mode,
                errors_name,
                &mut units,
            )?;
            continue;
        }
        match data[i + 1] {
            b'\\' => {
                units.push(u32::from(b'\\'));
                i += 2;
            }
            b'\'' => {
                units.push(u32::from(b'\''));
                i += 2;
            }
            b'"' => {
                units.push(u32::from(b'"'));
                i += 2;
            }
            b'a' => {
                units.push(0x07);
                i += 2;
            }
            b'b' => {
                units.push(0x08);
                i += 2;
            }
            b'f' => {
                units.push(0x0C);
                i += 2;
            }
            b'n' => {
                units.push(0x0A);
                i += 2;
            }
            b'r' => {
                units.push(0x0D);
                i += 2;
            }
            b't' => {
                units.push(0x09);
                i += 2;
            }
            b'v' => {
                units.push(0x0B);
                i += 2;
            }
            b'\n' => {
                i += 2;
            }
            b'x' => {
                if let Some(cp) = parse_hex_n(data, i + 2, 2) {
                    units.push(cp);
                    i += 4;
                } else {
                    let err_end = (i + 4).min(data.len());
                    i = handle_decode_err(
                        cname,
                        data,
                        i,
                        err_end,
                        "truncated \\xXX escape",
                        mode,
                        errors_name,
                        &mut units,
                    )?;
                }
            }
            b'u' => {
                if let Some(cp) = parse_hex_n(data, i + 2, 4) {
                    units.push(cp);
                    i += 6;
                } else {
                    let err_end = (i + 6).min(data.len());
                    i = handle_decode_err(
                        cname,
                        data,
                        i,
                        err_end,
                        "truncated \\uXXXX escape",
                        mode,
                        errors_name,
                        &mut units,
                    )?;
                }
            }
            b'U' => {
                if let Some(cp) = parse_hex_n(data, i + 2, 8)
                    && cp <= 0x10_FFFF
                {
                    units.push(cp);
                    i += 10;
                } else {
                    let err_end = (i + 10).min(data.len());
                    i = handle_decode_err(
                        cname,
                        data,
                        i,
                        err_end,
                        "truncated \\UXXXXXXXX escape",
                        mode,
                        errors_name,
                        &mut units,
                    )?;
                }
            }
            b'0'..=b'7' => {
                let mut val = u32::from(data[i + 1] - b'0');
                let mut consumed = 2;
                while consumed < 4 && i + consumed < data.len() {
                    let d = data[i + consumed];
                    if (b'0'..=b'7').contains(&d) {
                        val = (val << 3) | u32::from(d - b'0');
                        consumed += 1;
                    } else {
                        break;
                    }
                }
                units.push(val & 0xFF);
                i += consumed;
            }
            other => {
                units.push(u32::from(b'\\'));
                units.push(u32::from(other));
                i += 2;
            }
        }
    }
    Some(PyStr::from_codepoints(units))
}
