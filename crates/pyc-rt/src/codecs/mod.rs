//! Phase 23 Pure-Safe Python Codecs Engine (`utf-8`, `utf-8-sig`, `ascii`, `latin-1`,
//! `utf-16`/`le`/`be`, `utf-32`/`le`/`be`, `cp1252`/`cp1250`/`cp1251`/`iso-8859-2`/`iso-8859-15`/
//! `koi8-r`/`shift_jis`/`euc_jp`/`gbk`/`big5`, `raw_unicode_escape`, `unicode_escape`) with full
//! PEP 383 `surrogateescape`, `surrogatepass`, `strict`, `ignore`, `replace`, `backslashreplace`,
//! `xmlcharrefreplace`, `namereplace`, and custom `codecs.register` / `codecs.register_error` hooks.

mod decode;

#[allow(unused_imports)]
use crate::heap::{PyObject, with_rt};
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::str_storage::PyStr;
#[allow(unused_imports)]
use encoding_rs::Encoding;
#[allow(unused_imports)]
use std::fmt::Write as _;

#[allow(unused_imports)]
use self::decode::{decode_unicode_escape, decode_with_codec, parse_hex_n};

/// Canonical codec identifier for all built-in text codecs.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum BuiltinCodec {
    Utf8,
    Utf8Sig,
    Ascii,
    Latin1,
    Utf16,
    Utf16Le,
    Utf16Be,
    Utf32,
    Utf32Le,
    Utf32Be,
    RawUnicodeEscape,
    UnicodeEscape,
    EncodingRs(&'static str, &'static Encoding),
}

impl BuiltinCodec {
    /// Canonical CPython encoding name returned by `codecs.lookup(name).name`.
    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Utf8 => "utf-8",
            Self::Utf8Sig => "utf-8-sig",
            Self::Ascii => "ascii",
            Self::Latin1 => "iso8859-1",
            Self::Utf16 => "utf-16",
            Self::Utf16Le => "utf-16-le",
            Self::Utf16Be => "utf-16-be",
            Self::Utf32 => "utf-32",
            Self::Utf32Le => "utf-32-le",
            Self::Utf32Be => "utf-32-be",
            Self::RawUnicodeEscape => "raw-unicode-escape",
            Self::UnicodeEscape => "unicode-escape",
            Self::EncodingRs(name, _) => name,
        }
    }
}

/// Normalizes an encoding name following CPython `encodings.normalize_encoding`.
pub fn normalize_encoding(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_punct = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' {
            if prev_punct && !out.is_empty() {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
            prev_punct = false;
        } else {
            prev_punct = true;
        }
    }
    out
}

/// Resolves an encoding name or alias to a built-in codec.
pub fn resolve_builtin_codec(name: &str) -> Option<BuiltinCodec> {
    let norm = normalize_encoding(name);
    match norm.as_str() {
        "utf_8" | "utf8" | "u8" | "utf" | "utf8_ucs4" | "utf8_ucs2" => Some(BuiltinCodec::Utf8),
        "utf_8_sig" | "utf8_sig" => Some(BuiltinCodec::Utf8Sig),
        "ascii" | "us_ascii" | "646" => Some(BuiltinCodec::Ascii),
        "latin_1" | "latin1" | "latin" | "l1" | "iso_8859_1" | "iso8859_1" | "8859" | "cp819" => {
            Some(BuiltinCodec::Latin1)
        }
        "utf_16" | "utf16" | "u16" => Some(BuiltinCodec::Utf16),
        "utf_16_le" | "utf16_le" | "utf_16le" | "utf16le" => Some(BuiltinCodec::Utf16Le),
        "utf_16_be" | "utf16_be" | "utf_16be" | "utf16be" => Some(BuiltinCodec::Utf16Be),
        "utf_32" | "utf32" | "u32" => Some(BuiltinCodec::Utf32),
        "utf_32_le" | "utf32_le" | "utf_32le" | "utf32le" => Some(BuiltinCodec::Utf32Le),
        "utf_32_be" | "utf32_be" | "utf_32be" | "utf32be" => Some(BuiltinCodec::Utf32Be),
        "raw_unicode_escape" => Some(BuiltinCodec::RawUnicodeEscape),
        "unicode_escape" => Some(BuiltinCodec::UnicodeEscape),
        "cp1252" | "windows_1252" | "1252" => Some(BuiltinCodec::EncodingRs(
            "cp1252",
            encoding_rs::WINDOWS_1252,
        )),
        "cp1250" | "windows_1250" | "1250" => Some(BuiltinCodec::EncodingRs(
            "cp1250",
            encoding_rs::WINDOWS_1250,
        )),
        "cp1251" | "windows_1251" | "1251" => Some(BuiltinCodec::EncodingRs(
            "cp1251",
            encoding_rs::WINDOWS_1251,
        )),
        "cp1254" | "windows_1254" | "1254" => Some(BuiltinCodec::EncodingRs(
            "cp1254",
            encoding_rs::WINDOWS_1254,
        )),
        "iso_8859_2" | "iso8859_2" | "latin_2" | "latin2" => Some(BuiltinCodec::EncodingRs(
            "iso8859-2",
            encoding_rs::ISO_8859_2,
        )),
        "iso_8859_15" | "iso8859_15" | "latin_9" | "latin9" => Some(BuiltinCodec::EncodingRs(
            "iso8859-15",
            encoding_rs::ISO_8859_15,
        )),
        "koi8_r" | "koi8r" => Some(BuiltinCodec::EncodingRs("koi8-r", encoding_rs::KOI8_R)),
        "shift_jis" | "shiftjis" | "sjis" | "cp932" => Some(BuiltinCodec::EncodingRs(
            "shift_jis",
            encoding_rs::SHIFT_JIS,
        )),
        "euc_jp" | "eucjp" => Some(BuiltinCodec::EncodingRs("euc_jp", encoding_rs::EUC_JP)),
        "gbk" | "cp936" | "gb2312" => Some(BuiltinCodec::EncodingRs("gbk", encoding_rs::GBK)),
        "gb18030" => Some(BuiltinCodec::EncodingRs("gb18030", encoding_rs::GB18030)),
        "big5" | "big5_tw" | "cp950" => Some(BuiltinCodec::EncodingRs("big5", encoding_rs::BIG5)),
        "euc_kr" | "euckr" | "cp949" => {
            Some(BuiltinCodec::EncodingRs("euc_kr", encoding_rs::EUC_KR))
        }
        _ => None,
    }
}

/// Built-in error handler mode.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum ErrorMode {
    Strict,
    Ignore,
    Replace,
    SurrogateEscape,
    SurrogatePass,
    BackslashReplace,
    XmlCharRefReplace,
    NameReplace,
    Custom,
}

fn classify_error_mode(errors: &str) -> Result<ErrorMode, String> {
    match errors {
        "strict" => Ok(ErrorMode::Strict),
        "ignore" => Ok(ErrorMode::Ignore),
        "replace" => Ok(ErrorMode::Replace),
        "surrogateescape" => Ok(ErrorMode::SurrogateEscape),
        "surrogatepass" => Ok(ErrorMode::SurrogatePass),
        "backslashreplace" => Ok(ErrorMode::BackslashReplace),
        "xmlcharrefreplace" => Ok(ErrorMode::XmlCharRefReplace),
        "namereplace" => Ok(ErrorMode::NameReplace),
        other => {
            let has_custom = with_rt(|rt| rt.custom_error_handlers.contains_key(other));
            if has_custom {
                Ok(ErrorMode::Custom)
            } else {
                Err(format!("unknown error handler name '{other}'"))
            }
        }
    }
}

/// Returns true if `name` is a known built-in or registered custom error handler.
pub fn is_known_error_handler(name: &str) -> bool {
    classify_error_mode(name).is_ok()
}

/// Encodes a `PyStr` into bytes using `encoding` and `errors`.
/// Raises `LookupError` / `UnicodeEncodeError` in the runtime on failure and returns `None`.
pub fn encode_pystr(s: &PyStr, encoding: &str, errors: &str) -> Option<Vec<u8>> {
    let codec = match resolve_builtin_codec(encoding) {
        Some(c) => c,
        None => {
            // Check custom registered search functions from `codecs.register(...)`.
            if let Some(res) = try_custom_codec_encode(s, encoding, errors) {
                return res;
            }
            {
                crate::heap::raise_msg("LookupError", format!("unknown encoding: {encoding}"));
            };
            return None;
        }
    };
    let mode = match classify_error_mode(errors) {
        Ok(m) => m,
        Err(msg) => {
            {
                crate::heap::raise_msg("LookupError", msg);
            };
            return None;
        }
    };
    encode_with_codec(s, codec, mode, errors)
}

/// Decodes raw bytes into a `PyStr` using `encoding` and `errors`.
/// Raises `LookupError` / `UnicodeDecodeError` in the runtime on failure and returns `None`.
pub fn decode_bytes(data: &[u8], encoding: &str, errors: &str) -> Option<PyStr> {
    let codec = match resolve_builtin_codec(encoding) {
        Some(c) => c,
        None => {
            if let Some(res) = try_custom_codec_decode(data, encoding, errors) {
                return res;
            }
            {
                crate::heap::raise_msg("LookupError", format!("unknown encoding: {encoding}"));
            };
            return None;
        }
    };
    let mode = match classify_error_mode(errors) {
        Ok(m) => m,
        Err(msg) => {
            {
                crate::heap::raise_msg("LookupError", msg);
            };
            return None;
        }
    };
    decode_with_codec(data, codec, mode, errors)
}

fn try_custom_codec_encode(s: &PyStr, encoding: &str, errors: &str) -> Option<Option<Vec<u8>>> {
    let search_fns = with_rt(|rt| rt.custom_codec_search.clone());
    if search_fns.is_empty() {
        return None;
    }
    let norm = normalize_encoding(encoding);
    let norm_val = crate::heap::make_str(norm);
    for sfn in search_fns {
        let ci = ops::call_value(sfn, &[norm_val], &[]);
        if ops::has_exc() {
            return Some(None);
        }
        if !ci.is_none() {
            let enc_fn = ops::py_getattr(ci, "encode");
            if ops::has_exc() {
                return Some(None);
            }
            let (sv, ev) = {
                let sv = crate::heap::alloc(PyObject::Str(s.clone()));
                let ev = crate::heap::make_str(errors);
                (sv, ev)
            };
            let tup = ops::call_value(enc_fn, &[sv, ev], &[]);
            if ops::has_exc() {
                return Some(None);
            }
            let first = ops::py_getitem(tup, crate::heap::make_int(0));
            if ops::has_exc() {
                return Some(None);
            }
            let bytes = first.as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Bytes(b) => Some(b.clone()),
                    _ => None,
                }))
                .flatten()
            });
            return Some(bytes);
        }
    }
    None
}

fn try_custom_codec_decode(data: &[u8], encoding: &str, errors: &str) -> Option<Option<PyStr>> {
    let search_fns = with_rt(|rt| rt.custom_codec_search.clone());
    if search_fns.is_empty() {
        return None;
    }
    let norm = normalize_encoding(encoding);
    let norm_val = crate::heap::make_str(norm);
    for sfn in search_fns {
        let ci = ops::call_value(sfn, &[norm_val], &[]);
        if ops::has_exc() {
            return Some(None);
        }
        if !ci.is_none() {
            let dec_fn = ops::py_getattr(ci, "decode");
            if ops::has_exc() {
                return Some(None);
            }
            let (bv, ev) = {
                let bv = crate::heap::alloc(PyObject::Bytes(data.to_vec()));
                let ev = crate::heap::make_str(errors);
                (bv, ev)
            };
            let tup = ops::call_value(dec_fn, &[bv, ev], &[]);
            if ops::has_exc() {
                return Some(None);
            }
            let first = ops::py_getitem(tup, crate::heap::make_int(0));
            if ops::has_exc() {
                return Some(None);
            }
            let ps = first.as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(ps) => Some(ps.clone()),
                    _ => None,
                }))
                .flatten()
            });
            return Some(ps);
        }
    }
    None
}

fn raise_encode_error(codec: &str, cp: u32, pos: usize, reason: &str) {
    {
        crate::heap::raise_msg(
            "UnicodeEncodeError",
            format!(
                "'{codec}' codec can't encode character '\\u{cp:04x}' in position {pos}: {reason}"
            ),
        );
    };
}

fn raise_decode_error(codec: &str, byte: u8, pos: usize, reason: &str) {
    {
        crate::heap::raise_msg(
            "UnicodeDecodeError",
            format!("'{codec}' codec can't decode byte 0x{byte:02x} in position {pos}: {reason}"),
        );
    };
}

/// Handles an unencodable Unicode code point `cp` at `pos` according to `mode`.
/// Returns `Some(next_pos)` after appending replacement bytes to `out`, or `None` if an exception was raised.
#[allow(clippy::too_many_arguments)]
fn handle_encode_err(
    codec_name: &str,
    s: &PyStr,
    cp: u32,
    pos: usize,
    reason: &str,
    mode: ErrorMode,
    errors_name: &str,
    out: &mut Vec<u8>,
) -> Option<usize> {
    match mode {
        ErrorMode::Strict => {
            raise_encode_error(codec_name, cp, pos, reason);
            None
        }
        ErrorMode::Ignore => Some(pos + 1),
        ErrorMode::Replace => {
            out.push(b'?');
            Some(pos + 1)
        }
        ErrorMode::SurrogateEscape => {
            if (0xDC80..=0xDCFF).contains(&cp) {
                out.push((cp - 0xDC00) as u8);
                Some(pos + 1)
            } else {
                raise_encode_error(codec_name, cp, pos, reason);
                None
            }
        }
        ErrorMode::SurrogatePass => {
            raise_encode_error(codec_name, cp, pos, reason);
            None
        }
        ErrorMode::BackslashReplace => {
            let mut tmp = String::new();
            if cp <= 0xFF {
                let _ = write!(tmp, "\\x{cp:02x}");
            } else if cp <= 0xFFFF {
                let _ = write!(tmp, "\\u{cp:04x}");
            } else {
                let _ = write!(tmp, "\\U{cp:08x}");
            }
            out.extend_from_slice(tmp.as_bytes());
            Some(pos + 1)
        }
        ErrorMode::XmlCharRefReplace => {
            let mut tmp = String::new();
            let _ = write!(tmp, "&#{cp};");
            out.extend_from_slice(tmp.as_bytes());
            Some(pos + 1)
        }
        ErrorMode::NameReplace => {
            let mut tmp = String::new();
            if cp <= 0xFFFF {
                let _ = write!(tmp, "\\u{cp:04x}");
            } else {
                let _ = write!(tmp, "\\U{cp:08x}");
            }
            out.extend_from_slice(tmp.as_bytes());
            Some(pos + 1)
        }
        ErrorMode::Custom => {
            let handler = with_rt(|rt| rt.custom_error_handlers.get(errors_name).copied())?;
            let exc = {
                let enc_v = crate::heap::make_str(codec_name);
                let obj_v = crate::heap::alloc(PyObject::Str(s.clone()));
                let st_v = crate::heap::make_int(pos as i64);
                let en_v = crate::heap::make_int((pos + 1) as i64);
                let rs_v = crate::heap::make_str(reason);
                crate::heap::alloc(PyObject::NativeObj {
                    type_name: "UnicodeEncodeError".to_owned(),
                    attrs: vec![
                        ("encoding".to_owned(), enc_v),
                        ("object".to_owned(), obj_v),
                        ("start".to_owned(), st_v),
                        ("end".to_owned(), en_v),
                        ("reason".to_owned(), rs_v),
                    ],
                    payload: crate::heap::NativePayload(std::sync::Arc::new(())),
                })
            };
            let res = ops::call_value(handler, &[exc], &[]);
            if ops::has_exc() {
                return None;
            }
            let repl = ops::py_getitem(res, crate::heap::make_int(0));
            let next_v = ops::py_getitem(res, crate::heap::make_int(1));
            if ops::has_exc() {
                return None;
            }
            (if let Some(id) = repl.as_obj()
                && let Some(__r) = crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(rs) => out.extend_from_slice(rs.as_bytes()),
                    PyObject::Bytes(rb) => out.extend_from_slice(rb),
                    _ => {}
                })
            {
                __r
            });
            let next_idx = crate::heap::as_i64(next_v).unwrap_or((pos + 1) as i64);
            Some(next_idx.max(0) as usize)
        }
    }
}

/// Handles an undecodable byte sequence `data[pos..err_end]` according to `mode`.
/// Returns `Some(next_byte_pos)` after pushing decoded codepoints into `out_units`.
#[allow(clippy::too_many_arguments)]
fn handle_decode_err(
    codec_name: &str,
    data: &[u8],
    pos: usize,
    err_end: usize,
    reason: &str,
    mode: ErrorMode,
    errors_name: &str,
    out_units: &mut Vec<u32>,
) -> Option<usize> {
    let bad_byte = data.get(pos).copied().unwrap_or(0);
    match mode {
        ErrorMode::Strict | ErrorMode::SurrogatePass => {
            raise_decode_error(codec_name, bad_byte, pos, reason);
            None
        }
        ErrorMode::Ignore => Some(err_end),
        ErrorMode::Replace => {
            out_units.push(0xFFFD);
            Some(err_end)
        }
        ErrorMode::SurrogateEscape => {
            for &b in &data[pos..err_end] {
                if b >= 0x80 {
                    out_units.push(0xDC00 + u32::from(b));
                } else {
                    raise_decode_error(codec_name, b, pos, reason);
                    return None;
                }
            }
            Some(err_end)
        }
        ErrorMode::BackslashReplace => {
            for &b in &data[pos..err_end] {
                let mut tmp = String::new();
                let _ = write!(tmp, "\\x{b:02x}");
                for ch in tmp.chars() {
                    out_units.push(ch as u32);
                }
            }
            Some(err_end)
        }
        ErrorMode::XmlCharRefReplace | ErrorMode::NameReplace => {
            raise_decode_error(codec_name, bad_byte, pos, reason);
            None
        }
        ErrorMode::Custom => {
            let handler = with_rt(|rt| rt.custom_error_handlers.get(errors_name).copied())?;
            let exc = {
                let enc_v = crate::heap::make_str(codec_name);
                let obj_v = crate::heap::alloc(PyObject::Bytes(data.to_vec()));
                let st_v = crate::heap::make_int(pos as i64);
                let en_v = crate::heap::make_int(err_end as i64);
                let rs_v = crate::heap::make_str(reason);
                crate::heap::alloc(PyObject::NativeObj {
                    type_name: "UnicodeDecodeError".to_owned(),
                    attrs: vec![
                        ("encoding".to_owned(), enc_v),
                        ("object".to_owned(), obj_v),
                        ("start".to_owned(), st_v),
                        ("end".to_owned(), en_v),
                        ("reason".to_owned(), rs_v),
                    ],
                    payload: crate::heap::NativePayload(std::sync::Arc::new(())),
                })
            };
            let res = ops::call_value(handler, &[exc], &[]);
            if ops::has_exc() {
                return None;
            }
            let repl = ops::py_getitem(res, crate::heap::make_int(0));
            let next_v = ops::py_getitem(res, crate::heap::make_int(1));
            if ops::has_exc() {
                return None;
            }
            (if let Some(id) = repl.as_obj()
                && let Some(PyObject::Str(rs)) = &crate::arena::snap(id)
            {
                out_units.extend(rs.to_codepoints());
            });
            let next_idx = crate::heap::as_i64(next_v).unwrap_or(err_end as i64);
            Some(next_idx.max(0) as usize)
        }
    }
}

fn encode_with_codec(
    s: &PyStr,
    codec: BuiltinCodec,
    mode: ErrorMode,
    errors_name: &str,
) -> Option<Vec<u8>> {
    let cname = codec.canonical_name();
    match codec {
        BuiltinCodec::Utf8 | BuiltinCodec::Utf8Sig => {
            if !s.is_wtf8() {
                let mut out = Vec::with_capacity(
                    s.as_bytes().len() + if codec == BuiltinCodec::Utf8Sig { 3 } else { 0 },
                );
                if codec == BuiltinCodec::Utf8Sig {
                    out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
                }
                out.extend_from_slice(s.as_bytes());
                return Some(out);
            }
            let units = s.to_codepoints();
            let mut out = Vec::with_capacity(units.len() * 2 + 3);
            if codec == BuiltinCodec::Utf8Sig {
                out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
            }
            let mut i = 0;
            while i < units.len() {
                let cp = units[i];
                if let Some(ch) = char::from_u32(cp) {
                    let mut tmp = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    i += 1;
                } else if mode == ErrorMode::SurrogatePass && (0xD800..=0xDFFF).contains(&cp) {
                    out.push(0xE0 | ((cp >> 12) as u8 & 0x0F));
                    out.push(0x80 | ((cp >> 6) as u8 & 0x3F));
                    out.push(0x80 | (cp as u8 & 0x3F));
                    i += 1;
                } else {
                    i = handle_encode_err(
                        cname,
                        s,
                        cp,
                        i,
                        "surrogates not allowed",
                        mode,
                        errors_name,
                        &mut out,
                    )?;
                }
            }
            Some(out)
        }
        BuiltinCodec::Ascii => {
            if s.is_ascii() {
                return Some(s.as_bytes().to_vec());
            }
            let units = s.to_codepoints();
            let mut out = Vec::with_capacity(units.len());
            let mut i = 0;
            while i < units.len() {
                let cp = units[i];
                if cp < 0x80 {
                    out.push(cp as u8);
                    i += 1;
                } else {
                    i = handle_encode_err(
                        "ascii",
                        s,
                        cp,
                        i,
                        "ordinal not in range(128)",
                        mode,
                        errors_name,
                        &mut out,
                    )?;
                }
            }
            Some(out)
        }
        BuiltinCodec::Latin1 => {
            if s.is_ascii() {
                return Some(s.as_bytes().to_vec());
            }
            let units = s.to_codepoints();
            let mut out = Vec::with_capacity(units.len());
            let mut i = 0;
            while i < units.len() {
                let cp = units[i];
                if cp <= 0xFF {
                    out.push(cp as u8);
                    i += 1;
                } else {
                    i = handle_encode_err(
                        "latin-1",
                        s,
                        cp,
                        i,
                        "ordinal not in range(256)",
                        mode,
                        errors_name,
                        &mut out,
                    )?;
                }
            }
            Some(out)
        }
        BuiltinCodec::Utf16 | BuiltinCodec::Utf16Le | BuiltinCodec::Utf16Be => {
            let le = match codec {
                BuiltinCodec::Utf16Be => false,
                BuiltinCodec::Utf16Le => true,
                _ => cfg!(target_endian = "little"),
            };
            let units = s.to_codepoints();
            let mut out = Vec::with_capacity(units.len() * 2 + 2);
            if codec == BuiltinCodec::Utf16 {
                let bom: u16 = 0xFEFF;
                out.extend_from_slice(&if le {
                    bom.to_le_bytes()
                } else {
                    bom.to_be_bytes()
                });
            }
            let push_u16 = |out: &mut Vec<u8>, u: u16| {
                out.extend_from_slice(&if le { u.to_le_bytes() } else { u.to_be_bytes() });
            };
            let mut i = 0;
            while i < units.len() {
                let cp = units[i];
                if (0xD800..=0xDFFF).contains(&cp) {
                    if mode == ErrorMode::SurrogatePass {
                        push_u16(&mut out, cp as u16);
                        i += 1;
                    } else {
                        let mut repl = Vec::new();
                        let next_i = handle_encode_err(
                            cname,
                            s,
                            cp,
                            i,
                            "surrogates not allowed",
                            mode,
                            errors_name,
                            &mut repl,
                        )?;
                        for b in repl {
                            push_u16(&mut out, u16::from(b));
                        }
                        i = next_i;
                    }
                } else if cp <= 0xFFFF {
                    push_u16(&mut out, cp as u16);
                    i += 1;
                } else {
                    let v = cp - 0x10000;
                    push_u16(&mut out, (0xD800 + (v >> 10)) as u16);
                    push_u16(&mut out, (0xDC00 + (v & 0x3FF)) as u16);
                    i += 1;
                }
            }
            Some(out)
        }
        BuiltinCodec::Utf32 | BuiltinCodec::Utf32Le | BuiltinCodec::Utf32Be => {
            let le = match codec {
                BuiltinCodec::Utf32Be => false,
                BuiltinCodec::Utf32Le => true,
                _ => cfg!(target_endian = "little"),
            };
            let units = s.to_codepoints();
            let mut out = Vec::with_capacity(units.len() * 4 + 4);
            if codec == BuiltinCodec::Utf32 {
                let bom: u32 = 0x0000_FEFF;
                out.extend_from_slice(&if le {
                    bom.to_le_bytes()
                } else {
                    bom.to_be_bytes()
                });
            }
            let push_u32 = |out: &mut Vec<u8>, u: u32| {
                out.extend_from_slice(&if le { u.to_le_bytes() } else { u.to_be_bytes() });
            };
            let mut i = 0;
            while i < units.len() {
                let cp = units[i];
                if (0xD800..=0xDFFF).contains(&cp) && mode != ErrorMode::SurrogatePass {
                    let mut repl = Vec::new();
                    let next_i = handle_encode_err(
                        cname,
                        s,
                        cp,
                        i,
                        "surrogates not allowed",
                        mode,
                        errors_name,
                        &mut repl,
                    )?;
                    for b in repl {
                        push_u32(&mut out, u32::from(b));
                    }
                    i = next_i;
                } else {
                    push_u32(&mut out, cp);
                    i += 1;
                }
            }
            Some(out)
        }
        BuiltinCodec::RawUnicodeEscape => {
            let units = s.to_codepoints();
            let mut out = Vec::with_capacity(units.len());
            for cp in units {
                if cp <= 0xFF {
                    out.push(cp as u8);
                } else if cp <= 0xFFFF {
                    let mut tmp = String::new();
                    let _ = write!(tmp, "\\u{cp:04x}");
                    out.extend_from_slice(tmp.as_bytes());
                } else {
                    let mut tmp = String::new();
                    let _ = write!(tmp, "\\U{cp:08x}");
                    out.extend_from_slice(tmp.as_bytes());
                }
            }
            Some(out)
        }
        BuiltinCodec::UnicodeEscape => {
            let units = s.to_codepoints();
            let mut out = Vec::with_capacity(units.len());
            for cp in units {
                match cp {
                    0x5C => out.extend_from_slice(b"\\\\"),
                    0x09 => out.extend_from_slice(b"\\t"),
                    0x0A => out.extend_from_slice(b"\\n"),
                    0x0D => out.extend_from_slice(b"\\r"),
                    0x20..=0x7E => out.push(cp as u8),
                    0x00..=0xFF => {
                        let mut tmp = String::new();
                        let _ = write!(tmp, "\\x{cp:02x}");
                        out.extend_from_slice(tmp.as_bytes());
                    }
                    0x0100..=0xFFFF => {
                        let mut tmp = String::new();
                        let _ = write!(tmp, "\\u{cp:04x}");
                        out.extend_from_slice(tmp.as_bytes());
                    }
                    _ => {
                        let mut tmp = String::new();
                        let _ = write!(tmp, "\\U{cp:08x}");
                        out.extend_from_slice(tmp.as_bytes());
                    }
                }
            }
            Some(out)
        }
        BuiltinCodec::EncodingRs(name, enc) => {
            // Fast path when valid UTF-8 and encoding succeeds with zero unmappable chars.
            if !s.is_wtf8() {
                let (cow, _, had_errors) = enc.encode(s.as_str());
                if !had_errors {
                    return Some(cow.into_owned());
                }
            }
            // Per-codepoint exact encoding with Python error handler semantics.
            let units = s.to_codepoints();
            let mut out = Vec::with_capacity(units.len());
            let mut i = 0;
            while i < units.len() {
                let cp = units[i];
                if let Some(ch) = char::from_u32(cp) {
                    let mut cbuf = [0u8; 4];
                    let cs = ch.encode_utf8(&mut cbuf);
                    let (cow, _, had_err) = enc.encode(cs);
                    if !had_err {
                        out.extend_from_slice(&cow);
                        i += 1;
                        continue;
                    }
                }
                i = handle_encode_err(
                    name,
                    s,
                    cp,
                    i,
                    "character maps to <undefined>",
                    mode,
                    errors_name,
                    &mut out,
                )?;
            }
            Some(out)
        }
    }
}
