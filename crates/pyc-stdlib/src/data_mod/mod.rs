//! `json`, `struct`, `base64`, `hashlib`, `random`, `csv`, `string`, `copy`, `fractions`, `enum`, `dataclasses`.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, with_rt, with_rt_mut};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_f64, as_i64, collect_seq, kw_get, make_fn, make_module, make_native_obj,
    py_bytes_val, py_dict_val, py_int_val, py_list_val, py_str_val, py_tuple_val, raise_exc,
};

// =========================================================================
// json (RFC 8259 parser & serializer)
// =========================================================================

mod hash_b64;
mod misc;

#[allow(unused_imports)]
use hash_b64::*;
pub(crate) use hash_b64::{
    B64_URL, b64_dec, b64_enc, build_base64_module, build_hashlib_module, compute_hash_bytes,
    md5_bytes, sha1_bytes,
};
#[allow(unused_imports)]
use misc::*;
pub(crate) use misc::{
    build_copy_module, build_csv_module, build_fractions_module, build_random_module,
    build_string_module,
};

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<PyVal, String> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err("Expecting value".to_owned());
        };
        match b {
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(PyVal::NONE)
                } else {
                    Err("Invalid token".to_owned())
                }
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(PyVal::TRUE)
                } else {
                    Err("Invalid token".to_owned())
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(PyVal::FALSE)
                } else {
                    Err("Invalid token".to_owned())
                }
            }
            b'"' => self.parse_str().map(py_str_val),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!("Unexpected character '{}'", b as char)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("Expected '\"'".to_owned());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("Unterminated escape".to_owned());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err("Invalid \\u escape".to_owned());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| "Invalid UTF-8 in \\u".to_owned())?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| "Invalid hex in \\u".to_owned())?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => return Err("Invalid escape".to_owned()),
                }
            } else {
                // Multi-byte UTF-8 slice handling.
                let start = self.pos - 1;
                let rem = std::str::from_utf8(&self.bytes[start..])
                    .map_err(|_| "Invalid UTF-8".to_owned())?;
                if let Some(ch) = rem.chars().next() {
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("Unterminated string".to_owned())
    }

    fn parse_array(&mut self) -> Result<PyVal, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(py_list_val(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(py_list_val(items));
                }
                _ => return Err("Expected ',' or ']'".to_owned()),
            }
        }
    }

    fn parse_object(&mut self) -> Result<PyVal, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut pairs = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(py_dict_val(pairs));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("Expected ':'".to_owned());
            }
            self.pos += 1;
            let v = self.parse_val()?;
            pairs.push((py_str_val(k), v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(py_dict_val(pairs));
                }
                _ => return Err("Expected ',' or '}'".to_owned()),
            }
        }
    }

    fn parse_number(&mut self) -> Result<PyVal, String> {
        let start = self.pos;
        let mut is_float = false;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid number".to_owned())?;
        if is_float {
            let f: f64 = s.parse().map_err(|_| "Invalid float".to_owned())?;
            Ok(PyVal::from_float(f))
        } else if let Ok(i) = s.parse::<i64>() {
            Ok(py_int_val(i))
        } else {
            let f: f64 = s.parse().map_err(|_| "Invalid int".to_owned())?;
            Ok(PyVal::from_float(f))
        }
    }
}

fn json_escape_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_dump_val(
    v: PyVal,
    indent: Option<usize>,
    depth: usize,
    sort_keys: bool,
    item_sep: &str,
    key_sep: &str,
    out: &mut String,
) -> Result<(), String> {
    if v.is_none() {
        out.push_str("null");
        return Ok(());
    }
    if let Some(b) = v.as_bool() {
        out.push_str(if b { "true" } else { "false" });
        return Ok(());
    }
    if let Some(i) = v.as_inline_int() {
        let _ = write!(out, "{i}");
        return Ok(());
    }
    if let Some(f) = v.as_float() {
        if f.is_nan() {
            out.push_str("NaN");
        } else if f.is_infinite() {
            out.push_str(if f > 0.0 { "Infinity" } else { "-Infinity" });
        } else {
            let s = format!("{f}");
            out.push_str(&s);
            if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                out.push_str(".0");
            }
        }
        return Ok(());
    }
    let kind = with_rt_mut(|rt| {
        let id = v.as_obj()?;
        if pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::List(_))).unwrap_or(false) {
            let xs = rt.list_to_vals(id).unwrap_or_default();
            return Some((2u8, None, xs, Vec::new()));
        }
        (pyc_rt::arena::with_obj(id, |__o| match __o {
            PyObject::BigInt(bi) => Some((0u8, Some(bi.to_string()), Vec::new(), Vec::new())),
            PyObject::Str(s) => Some((1u8, Some(s.to_owned_string()), Vec::new(), Vec::new())),
            PyObject::Tuple(xs) => Some((2u8, None, xs.clone(), Vec::new())),
            PyObject::Dict(d) => Some((3u8, None, Vec::new(), d.pairs_vec())),
            _ => None,
        }))
        .flatten()
    });
    match kind {
        Some((0, Some(s), _, _)) => {
            out.push_str(&s);
            Ok(())
        }
        Some((1, Some(s), _, _)) => {
            json_escape_str(&s, out);
            Ok(())
        }
        Some((2, _, xs, _)) => {
            if xs.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in xs.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..(depth + 1) * ind {
                        out.push(' ');
                    }
                }
                json_dump_val(*item, indent, depth + 1, sort_keys, item_sep, key_sep, out)?;
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..depth * ind {
                    out.push(' ');
                }
            }
            out.push(']');
            Ok(())
        }
        Some((3, _, _, mut ps)) => {
            if ps.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            if sort_keys {
                ps.sort_by_key(|(k, _)| fmt::py_str(*k));
            }
            out.push('{');
            for (i, (k, val)) in ps.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..(depth + 1) * ind {
                        out.push(' ');
                    }
                }
                let ks = fmt::py_str(*k);
                json_escape_str(&ks, out);
                out.push_str(key_sep);
                json_dump_val(*val, indent, depth + 1, sort_keys, item_sep, key_sep, out)?;
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..depth * ind {
                    out.push(' ');
                }
            }
            out.push('}');
            Ok(())
        }
        _ => Err("Object is not JSON serializable".to_owned()),
    }
}

pub(crate) fn build_json_module(name: &str) -> PyVal {
    let loads_fn = make_fn("loads", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "loads() missing string");
        };
        let s = if let Some(b) = as_bytes_exact(v) {
            String::from_utf8_lossy(&b).into_owned()
        } else {
            fmt::py_str(v)
        };
        let mut p = JsonParser::new(&s);
        match p.parse_val() {
            Ok(val) => {
                p.skip_ws();
                if p.pos != p.bytes.len() {
                    return raise_exc("ValueError", "Extra data in JSON");
                }
                val
            }
            Err(e) => raise_exc("ValueError", e),
        }
    });

    let dumps_fn = make_fn("dumps", |args, kw| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "dumps() missing obj");
        };
        let indent = kw_get(kw, "indent")
            .and_then(|iv| if iv.is_none() { None } else { as_i64(iv) })
            .map(|n| n.max(0) as usize);
        let sort_keys = kw_get(kw, "sort_keys").is_some_and(ops::py_truthy);
        let (item_sep, key_sep) = if let Some(sep_v) = kw_get(kw, "separators") {
            let parts = collect_seq(sep_v);
            if parts.len() == 2 {
                (fmt::py_str(parts[0]), fmt::py_str(parts[1]))
            } else {
                (", ".to_owned(), ": ".to_owned())
            }
        } else if indent.is_some() {
            (",".to_owned(), ": ".to_owned())
        } else {
            (", ".to_owned(), ": ".to_owned())
        };
        let mut out = String::new();
        match json_dump_val(v, indent, 0, sort_keys, &item_sep, &key_sep, &mut out) {
            Ok(()) => py_str_val(out),
            Err(e) => raise_exc("TypeError", e),
        }
    });

    let load_fn = make_fn("load", move |args, kw| {
        let Some(&fp) = args.first() else {
            return raise_exc("TypeError", "load() missing fp");
        };
        let read_m = ops::py_getattr(fp, "read");
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let text = ops::call_value(read_m, &[], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        ops::call_value(loads_fn, &[text], kw)
    });

    let dump_fn = make_fn("dump", move |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "dump() requires obj and fp");
        }
        let s = ops::call_value(dumps_fn, &[args[0]], kw);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let write_m = ops::py_getattr(args[1], "write");
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let _ = ops::call_value(write_m, &[s], &[]);
        PyVal::NONE
    });

    let err_cls = with_rt(|rt| {
        rt.exc_classes
            .get("ValueError")
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    make_module(
        name,
        vec![
            ("loads".to_owned(), loads_fn),
            ("dumps".to_owned(), dumps_fn),
            ("load".to_owned(), load_fn),
            ("dump".to_owned(), dump_fn),
            ("JSONDecodeError".to_owned(), err_cls),
        ],
    )
}

// =========================================================================
// struct
// =========================================================================

#[derive(Copy, Clone)]
enum Endian {
    Little,
    Big,
    Native,
}

fn parse_struct_fmt(fmt_str: &str) -> Result<(Endian, Vec<(usize, char)>), String> {
    let mut chars = fmt_str.chars().peekable();
    let endian = match chars.peek().copied() {
        Some('<') => {
            chars.next();
            Endian::Little
        }
        Some('>' | '!') => {
            chars.next();
            Endian::Big
        }
        Some('=' | '@') => {
            chars.next();
            Endian::Native
        }
        _ => Endian::Native,
    };
    let mut items = Vec::new();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        let mut count_str = String::new();
        while let Some(&d) = chars.peek()
            && d.is_ascii_digit()
        {
            count_str.push(d);
            chars.next();
        }
        let count: usize = if count_str.is_empty() {
            1
        } else {
            count_str.parse().unwrap_or(1)
        };
        let Some(code) = chars.next() else {
            return Err("bad struct format".to_owned());
        };
        items.push((count, code));
    }
    Ok((endian, items))
}

fn fmt_item_size(count: usize, code: char) -> Result<usize, String> {
    let unit = match code {
        'x' | 'c' | 'b' | 'B' | '?' | 's' | 'p' => 1,
        'h' | 'H' => 2,
        'i' | 'I' | 'f' => 4,
        'l' | 'L' | 'q' | 'Q' | 'd' => 8,
        _ => return Err(format!("bad char in struct format: '{code}'")),
    };
    Ok(count * unit)
}

pub(crate) fn build_struct_module(name: &str) -> PyVal {
    let calcsize_fn = make_fn("calcsize", |args, _| {
        let f = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match parse_struct_fmt(&f) {
            Ok((_, items)) => {
                let mut total = 0usize;
                for (c, ch) in items {
                    match fmt_item_size(c, ch) {
                        Ok(n) => total += n,
                        Err(e) => return raise_exc("ValueError", e),
                    }
                }
                py_int_val(total as i64)
            }
            Err(e) => raise_exc("ValueError", e),
        }
    });

    let pack_fn = make_fn("pack", |args, _| {
        let Some(&fval) = args.first() else {
            return raise_exc("TypeError", "pack() missing format");
        };
        let fstr = fmt::py_str(fval);
        let (endian, items) = match parse_struct_fmt(&fstr) {
            Ok(p) => p,
            Err(e) => return raise_exc("ValueError", e),
        };
        let vals = &args[1..];
        let mut vi = 0usize;
        let mut out = Vec::new();
        let is_big = matches!(endian, Endian::Big);

        for (count, code) in items {
            if code == 'x' {
                out.resize(out.len() + count, 0);
                continue;
            }
            if code == 's' {
                let Some(&v) = vals.get(vi) else {
                    return raise_exc("ValueError", "pack expected more arguments");
                };
                vi += 1;
                let mut bs = as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes());
                bs.resize(count, 0);
                out.extend_from_slice(&bs);
                continue;
            }
            for _ in 0..count {
                let Some(&v) = vals.get(vi) else {
                    return raise_exc("ValueError", "pack expected more arguments");
                };
                vi += 1;
                match code {
                    '?' => out.push(u8::from(ops::py_truthy(v))),
                    'b' => out.push((as_i64(v).unwrap_or(0) as i8) as u8),
                    'B' => out.push(as_i64(v).unwrap_or(0) as u8),
                    'h' => {
                        let n = as_i64(v).unwrap_or(0) as i16;
                        out.extend_from_slice(&if is_big {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        });
                    }
                    'H' => {
                        let n = as_i64(v).unwrap_or(0) as u16;
                        out.extend_from_slice(&if is_big {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        });
                    }
                    'i' => {
                        let n = as_i64(v).unwrap_or(0) as i32;
                        out.extend_from_slice(&if is_big {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        });
                    }
                    'I' => {
                        let n = as_i64(v).unwrap_or(0) as u32;
                        out.extend_from_slice(&if is_big {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        });
                    }
                    'l' | 'q' => {
                        let n = as_i64(v).unwrap_or(0);
                        out.extend_from_slice(&if is_big {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        });
                    }
                    'L' | 'Q' => {
                        let n = as_i64(v).unwrap_or(0) as u64;
                        out.extend_from_slice(&if is_big {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        });
                    }
                    'f' => {
                        let n = as_f64(v).unwrap_or(0.0) as f32;
                        out.extend_from_slice(&if is_big {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        });
                    }
                    'd' => {
                        let n = as_f64(v).unwrap_or(0.0);
                        out.extend_from_slice(&if is_big {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        });
                    }
                    _ => {
                        return raise_exc(
                            "ValueError",
                            format!("unsupported struct code '{code}'"),
                        );
                    }
                }
            }
        }
        py_bytes_val(out)
    });

    let unpack_fn = make_fn("unpack", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "unpack() requires format and buffer");
        }
        let fstr = fmt::py_str(args[0]);
        let Some(buf) = as_bytes_exact(args[1]) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let (endian, items) = match parse_struct_fmt(&fstr) {
            Ok(p) => p,
            Err(e) => return raise_exc("ValueError", e),
        };
        let is_big = matches!(endian, Endian::Big);
        let mut pos = 0usize;
        let mut out = Vec::new();
        for (count, code) in items {
            if code == 'x' {
                pos += count;
                continue;
            }
            if code == 's' {
                if pos + count > buf.len() {
                    return raise_exc("ValueError", "unpack requires a larger buffer");
                }
                out.push(py_bytes_val(buf[pos..pos + count].to_vec()));
                pos += count;
                continue;
            }
            for _ in 0..count {
                match code {
                    '?' => {
                        if pos >= buf.len() {
                            return raise_exc("ValueError", "buffer too small");
                        }
                        out.push(PyVal::from_bool(buf[pos] != 0));
                        pos += 1;
                    }
                    'b' => {
                        if pos >= buf.len() {
                            return raise_exc("ValueError", "buffer too small");
                        }
                        out.push(py_int_val(i64::from(buf[pos] as i8)));
                        pos += 1;
                    }
                    'B' => {
                        if pos >= buf.len() {
                            return raise_exc("ValueError", "buffer too small");
                        }
                        out.push(py_int_val(i64::from(buf[pos])));
                        pos += 1;
                    }
                    'h' | 'H' => {
                        let Some(sl) = buf.get(pos..pos + 2) else {
                            return raise_exc("ValueError", "buffer too small");
                        };
                        let arr: [u8; 2] = [sl[0], sl[1]];
                        let v = if code == 'h' {
                            i64::from(if is_big {
                                i16::from_be_bytes(arr)
                            } else {
                                i16::from_le_bytes(arr)
                            })
                        } else {
                            i64::from(if is_big {
                                u16::from_be_bytes(arr)
                            } else {
                                u16::from_le_bytes(arr)
                            })
                        };
                        out.push(py_int_val(v));
                        pos += 2;
                    }
                    'i' | 'I' | 'f' => {
                        let Some(sl) = buf.get(pos..pos + 4) else {
                            return raise_exc("ValueError", "buffer too small");
                        };
                        let arr: [u8; 4] = [sl[0], sl[1], sl[2], sl[3]];
                        let val = match code {
                            'i' => py_int_val(i64::from(if is_big {
                                i32::from_be_bytes(arr)
                            } else {
                                i32::from_le_bytes(arr)
                            })),
                            'I' => py_int_val(i64::from(if is_big {
                                u32::from_be_bytes(arr)
                            } else {
                                u32::from_le_bytes(arr)
                            })),
                            _ => PyVal::from_float(f64::from(if is_big {
                                f32::from_be_bytes(arr)
                            } else {
                                f32::from_le_bytes(arr)
                            })),
                        };
                        out.push(val);
                        pos += 4;
                    }
                    'l' | 'L' | 'q' | 'Q' | 'd' => {
                        let Some(sl) = buf.get(pos..pos + 8) else {
                            return raise_exc("ValueError", "buffer too small");
                        };
                        let arr: [u8; 8] = [sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]];
                        let val = match code {
                            'l' | 'q' => py_int_val(if is_big {
                                i64::from_be_bytes(arr)
                            } else {
                                i64::from_le_bytes(arr)
                            }),
                            'L' | 'Q' => py_int_val(
                                (if is_big {
                                    u64::from_be_bytes(arr)
                                } else {
                                    u64::from_le_bytes(arr)
                                }) as i64,
                            ),
                            _ => PyVal::from_float(if is_big {
                                f64::from_be_bytes(arr)
                            } else {
                                f64::from_le_bytes(arr)
                            }),
                        };
                        out.push(val);
                        pos += 8;
                    }
                    _ => {
                        return raise_exc(
                            "ValueError",
                            format!("unsupported struct code '{code}'"),
                        );
                    }
                }
            }
        }
        py_tuple_val(out)
    });

    make_module(
        name,
        vec![
            ("calcsize".to_owned(), calcsize_fn),
            ("pack".to_owned(), pack_fn),
            ("unpack".to_owned(), unpack_fn),
        ],
    )
}

// =========================================================================
// base64
// =========================================================================
