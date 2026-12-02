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

pub(crate) const B64_STD: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
pub(crate) const B64_URL: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub(crate) fn b64_enc(data: &[u8], table: &[u8; 64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(table[((n >> 18) & 63) as usize]);
        out.push(table[((n >> 12) & 63) as usize]);
        out.push(if chunk.len() > 1 {
            table[((n >> 6) & 63) as usize]
        } else {
            b'='
        });
        out.push(if chunk.len() > 2 {
            table[(n & 63) as usize]
        } else {
            b'='
        });
    }
    out
}

pub(crate) fn b64_dec(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut clean = Vec::with_capacity(data.len());
    for &b in data {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    let val_of = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some(u32::from(b - b'A')),
            b'a'..=b'z' => Some(u32::from(b - b'a' + 26)),
            b'0'..=b'9' => Some(u32::from(b - b'0' + 52)),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::new();
    for chunk in clean.chunks(4) {
        if chunk.len() < 2 {
            return Err("Incorrect padding".to_owned());
        }
        let v0 = val_of(chunk[0]).ok_or_else(|| "Invalid base64 char".to_owned())?;
        let v1 = val_of(chunk[1]).ok_or_else(|| "Invalid base64 char".to_owned())?;
        out.push(((v0 << 2) | (v1 >> 4)) as u8);
        if chunk.len() > 2 && chunk[2] != b'=' {
            let v2 = val_of(chunk[2]).ok_or_else(|| "Invalid base64 char".to_owned())?;
            out.push((((v1 & 0xF) << 4) | (v2 >> 2)) as u8);
            if chunk.len() > 3 && chunk[3] != b'=' {
                let v3 = val_of(chunk[3]).ok_or_else(|| "Invalid base64 char".to_owned())?;
                out.push((((v2 & 0x3) << 6) | v3) as u8);
            }
        }
    }
    Ok(out)
}

pub(crate) fn build_base64_module() -> PyVal {
    let b64encode = make_fn("b64encode", |a, _| {
        let Some(b) = a.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "bytes required");
        };
        py_bytes_val(b64_enc(&b, B64_STD))
    });
    let b64decode = make_fn("b64decode", |a, _| {
        let Some(&v) = a.first() else {
            return raise_exc("TypeError", "missing argument");
        };
        let raw = as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes());
        match b64_dec(&raw) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("ValueError", e),
        }
    });
    let url_enc = make_fn("urlsafe_b64encode", |a, _| {
        let Some(b) = a.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "bytes required");
        };
        py_bytes_val(b64_enc(&b, B64_URL))
    });
    make_module(
        "base64",
        vec![
            ("b64encode".to_owned(), b64encode),
            ("b64decode".to_owned(), b64decode),
            ("urlsafe_b64encode".to_owned(), url_enc),
            ("urlsafe_b64decode".to_owned(), b64decode),
        ],
    )
}

// =========================================================================
// hashlib (pure-safe FIPS-180 SHA-256, SHA-1, MD5)
// =========================================================================

pub(crate) fn sha256_bytes(data: &[u8]) -> Vec<u8> {
    sha256_core(
        data,
        [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ],
        32,
    )
}

pub(crate) fn sha224_bytes(data: &[u8]) -> Vec<u8> {
    sha256_core(
        data,
        [
            0xc1059ed8, 0x367cd507, 0x3070dd17, 0xf70e5939, 0xffc00b31, 0x68581511, 0x64f98fa7,
            0xbefa4fa4,
        ],
        28,
    )
}

fn sha256_core(data: &[u8], mut h: [u32; 8], out_len: usize) -> Vec<u8> {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = Vec::with_capacity(32);
    for word in h {
        out.extend_from_slice(&word.to_be_bytes());
    }
    out.truncate(out_len);
    out
}

pub(crate) fn sha512_bytes(data: &[u8]) -> Vec<u8> {
    sha512_core(
        data,
        [
            0x6a09e667f3bcc908,
            0xbb67ae8584caa73b,
            0x3c6ef372fe94f82b,
            0xa54ff53a5f1d36f1,
            0x510e527fade682d1,
            0x9b05688c2b3e6c1f,
            0x1f83d9abfb41bd6b,
            0x5be0cd19137e2179,
        ],
        64,
    )
}

pub(crate) fn sha384_bytes(data: &[u8]) -> Vec<u8> {
    sha512_core(
        data,
        [
            0xcbbb9d5dc1059ed8,
            0x629a292a367cd507,
            0x9159015a3070dd17,
            0x152fecd8f70e5939,
            0x67332667ffc00b31,
            0x8eb44a8768581511,
            0xdb0c2e0d64f98fa7,
            0x47b5481dbefa4fa4,
        ],
        48,
    )
}

fn sha512_core(data: &[u8], mut h: [u64; 8], out_len: usize) -> Vec<u8> {
    const K: [u64; 80] = [
        0x428a2f98d728ae22,
        0x7137449123ef65cd,
        0xb5c0fbcfec4d3b2f,
        0xe9b5dba58189dbbc,
        0x3956c25bf348b538,
        0x59f111f1b605d019,
        0x923f82a4af194f9b,
        0xab1c5ed5da6d8118,
        0xd807aa98a3030242,
        0x12835b0145706fbe,
        0x243185be4ee4b28c,
        0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f,
        0x80deb1fe3b1696b1,
        0x9bdc06a725c71235,
        0xc19bf174cf692694,
        0xe49b69c19ef14ad2,
        0xefbe4786384f25e3,
        0x0fc19dc68b8cd5b5,
        0x240ca1cc77ac9c65,
        0x2de92c6f592b0275,
        0x4a7484aa6ea6e483,
        0x5cb0a9dcbd41fbd4,
        0x76f988da831153b5,
        0x983e5152ee66dfab,
        0xa831c66d2db43210,
        0xb00327c898fb213f,
        0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2,
        0xd5a79147930aa725,
        0x06ca6351e003826f,
        0x142929670a0e6e70,
        0x27b70a8546d22ffc,
        0x2e1b21385c26c926,
        0x4d2c6dfc5ac42aed,
        0x53380d139d95b3df,
        0x650a73548baf63de,
        0x766a0abb3c77b2a8,
        0x81c2c92e47edaee6,
        0x92722c851482353b,
        0xa2bfe8a14cf10364,
        0xa81a664bbc423001,
        0xc24b8b70d0f89791,
        0xc76c51a30654be30,
        0xd192e819d6ef5218,
        0xd69906245565a910,
        0xf40e35855771202a,
        0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8,
        0x1e376c085141ab53,
        0x2748774cdf8eeb99,
        0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63,
        0x4ed8aa4ae3418acb,
        0x5b9cca4f7763e373,
        0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc,
        0x78a5636f43172f60,
        0x84c87814a1f0ab72,
        0x8cc702081a6439ec,
        0x90befffa23631e28,
        0xa4506cebde82bde9,
        0xbef9a3f7b2c67915,
        0xc67178f2e372532b,
        0xca273eceea26619c,
        0xd186b8c721c0c207,
        0xeada7dd6cde0eb1e,
        0xf57d4f7fee6ed178,
        0x06f067aa72176fba,
        0x0a637dc5a2c898a6,
        0x113f9804bef90dae,
        0x1b710b35131c471b,
        0x28db77f523047d84,
        0x32caab7b40c72493,
        0x3c9ebe0a15c9bebc,
        0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6,
        0x597f299cfc657e2a,
        0x5fcb6fab3ad6faec,
        0x6c44198c4a475817,
    ];
    let bit_len = (data.len() as u128) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 128 != 112 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<128>().0 {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                block[8 * i],
                block[8 * i + 1],
                block[8 * i + 2],
                block[8 * i + 3],
                block[8 * i + 4],
                block[8 * i + 5],
                block[8 * i + 6],
                block[8 * i + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = Vec::with_capacity(64);
    for word in h {
        out.extend_from_slice(&word.to_be_bytes());
    }
    out.truncate(out_len);
    out
}

pub(crate) fn sha1_bytes(data: &[u8]) -> Vec<u8> {
    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a827999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdcu32),
                _ => (b ^ c ^ d, 0xca62c1d6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = Vec::with_capacity(20);
    for word in h {
        out.extend_from_slice(&word.to_be_bytes());
    }
    out
}

pub(crate) fn md5_bytes(data: &[u8]) -> Vec<u8> {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let f = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(S[i]));
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = Vec::with_capacity(16);
    for w in [a0, b0, c0, d0] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(crate) fn compute_hash_bytes(algo: &str, data: &[u8]) -> Option<(Vec<u8>, usize)> {
    match algo.to_ascii_lowercase().replace('-', "").as_str() {
        "md5" => Some((md5_bytes(data), 64)),
        "sha1" => Some((sha1_bytes(data), 64)),
        "sha224" => Some((sha224_bytes(data), 64)),
        "sha256" => Some((sha256_bytes(data), 64)),
        "sha384" => Some((sha384_bytes(data), 128)),
        "sha512" => Some((sha512_bytes(data), 128)),
        _ => None,
    }
}

fn make_hash_obj(algo: &'static str, init: Vec<u8>) -> PyVal {
    let buf = Arc::new(Mutex::new(init));
    let digest_fn_raw = |a: &str, data: &[u8]| -> Vec<u8> {
        compute_hash_bytes(a, data)
            .map(|(d, _)| d)
            .unwrap_or_else(|| sha256_bytes(data))
    };
    let b1 = Arc::clone(&buf);
    let update = make_fn("update", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "Strings must be encoded before hashing");
        };
        if let Ok(mut g) = b1.lock() {
            g.extend_from_slice(&data);
        }
        PyVal::NONE
    });
    let b2 = Arc::clone(&buf);
    let digest = make_fn("digest", move |_, _| {
        let data = b2.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        py_bytes_val(digest_fn_raw(algo, &data))
    });
    let b3 = Arc::clone(&buf);
    let hexdigest = make_fn("hexdigest", move |_, _| {
        let data = b3.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        let d = digest_fn_raw(algo, &data);
        let mut s = String::with_capacity(d.len() * 2);
        for byte in d {
            let _ = write!(s, "{byte:02x}");
        }
        py_str_val(s)
    });
    let b4 = Arc::clone(&buf);
    let copy_fn = make_fn("copy", move |_, _| {
        let data = b4.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        make_hash_obj(algo, data)
    });
    let (dsize, bsize) = match algo {
        "md5" => (16, 64),
        "sha1" => (20, 64),
        "sha224" => (28, 64),
        "sha384" => (48, 128),
        "sha512" => (64, 128),
        _ => (32, 64),
    };
    make_native_obj(
        "HASH",
        vec![
            ("name".to_owned(), py_str_val(algo)),
            ("digest_size".to_owned(), py_int_val(dsize)),
            ("block_size".to_owned(), py_int_val(bsize)),
            ("update".to_owned(), update),
            ("digest".to_owned(), digest),
            ("hexdigest".to_owned(), hexdigest),
            ("copy".to_owned(), copy_fn),
        ],
    )
}

pub(crate) fn build_hashlib_module(name: &str) -> PyVal {
    let ctor = |algo: &'static str| {
        make_fn(algo, move |args, _| {
            let init = match args.first() {
                None => Vec::new(),
                Some(&v) => match as_bytes_exact(v) {
                    Some(b) => b,
                    None => {
                        return raise_exc("TypeError", "Strings must be encoded before hashing");
                    }
                },
            };
            make_hash_obj(algo, init)
        })
    };
    let new_fn = make_fn("new", |args, _| {
        let algo = args
            .first()
            .map_or_else(String::new, |&v| fmt::py_str(v))
            .to_lowercase()
            .replace('-', "");
        let init = args
            .get(1)
            .and_then(|&v| as_bytes_exact(v))
            .unwrap_or_default();
        match algo.as_str() {
            "md5" => make_hash_obj("md5", init),
            "sha1" => make_hash_obj("sha1", init),
            "sha224" => make_hash_obj("sha224", init),
            "sha256" => make_hash_obj("sha256", init),
            "sha384" => make_hash_obj("sha384", init),
            "sha512" => make_hash_obj("sha512", init),
            _ => raise_exc("ValueError", format!("unsupported hash type {algo}")),
        }
    });
    make_module(
        name,
        vec![
            ("md5".to_owned(), ctor("md5")),
            ("sha1".to_owned(), ctor("sha1")),
            ("sha224".to_owned(), ctor("sha224")),
            ("sha256".to_owned(), ctor("sha256")),
            ("sha384".to_owned(), ctor("sha384")),
            ("sha512".to_owned(), ctor("sha512")),
            ("new".to_owned(), new_fn),
        ],
    )
}

// =========================================================================
// random (deterministic seeded splitmix64/xoshiro PRNG)
// =========================================================================

struct Prng(u64);

impl Prng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

pub(crate) fn build_random_module(name: &str) -> PyVal {
    let state = Arc::new(Mutex::new(Prng(0x1234_5678_9abc_def0)));

    let s = Arc::clone(&state);
    let seed_fn = make_fn("seed", move |args, _| {
        let seed_v = match args.first() {
            Some(&v) if !v.is_none() => as_i64(v).map_or_else(
                || {
                    let st = fmt::py_str(v);
                    st.bytes().fold(0xcbf2_9ce4_8422_2325u64, |acc, b| {
                        (acc ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3)
                    })
                },
                |n| n as u64,
            ),
            _ => std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(42, |d| d.as_nanos() as u64),
        };
        if let Ok(mut g) = s.lock() {
            g.0 = seed_v;
        }
        PyVal::NONE
    });

    let s = Arc::clone(&state);
    let random_fn = make_fn("random", move |_, _| {
        let v = s.lock().map_or(0.0, |mut g| g.next_f64());
        PyVal::from_float(v)
    });

    let s = Arc::clone(&state);
    let randint_fn = make_fn("randint", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "randint() requires a and b");
        }
        let a = as_i64(args[0]).unwrap_or(0);
        let b = as_i64(args[1]).unwrap_or(0);
        if a > b {
            return raise_exc("ValueError", "empty range for randint()");
        }
        let span = (b - a) as u64 + 1;
        let r = s.lock().map_or(0, |mut g| g.next_u64() % span);
        py_int_val(a + r as i64)
    });

    let s = Arc::clone(&state);
    let uniform_fn = make_fn("uniform", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "uniform() requires a and b");
        }
        let a = as_f64(args[0]).unwrap_or(0.0);
        let b = as_f64(args[1]).unwrap_or(1.0);
        let u = s.lock().map_or(0.0, |mut g| g.next_f64());
        PyVal::from_float(a + (b - a) * u)
    });

    let s = Arc::clone(&state);
    let choice_fn = make_fn("choice", move |args, _| {
        let seq = args.first().map_or_else(Vec::new, |&a| collect_seq(a));
        if seq.is_empty() {
            return raise_exc("IndexError", "Cannot choose from an empty sequence");
        }
        let idx = s
            .lock()
            .map_or(0, |mut g| (g.next_u64() as usize) % seq.len());
        seq[idx]
    });

    let s = Arc::clone(&state);
    let shuffle_fn = make_fn("shuffle", move |args, _| {
        let Some(&lst) = args.first() else {
            return PyVal::NONE;
        };
        let Some(id) = lst.as_obj() else {
            return PyVal::NONE;
        };
        pyc_rt::heap::list_widen_dyn(id);
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PyObject::List(pl) = o
                && let pyc_rt::ListStorage::Dyn(xs) = &mut pl.storage
                && let Ok(mut g) = s.lock()
            {
                for i in (1..xs.len()).rev() {
                    let j = (g.next_u64() as usize) % (i + 1);
                    xs.swap(i, j);
                }
            }
        });
        PyVal::NONE
    });

    let s = Arc::clone(&state);
    let sample_fn = make_fn("sample", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sample() requires population and k");
        }
        let mut pool = collect_seq(args[0]);
        let k = as_i64(args[1]).unwrap_or(0).max(0) as usize;
        if k > pool.len() {
            return raise_exc("ValueError", "Sample larger than population");
        }
        let mut out = Vec::with_capacity(k);
        if let Ok(mut g) = s.lock() {
            for _ in 0..k {
                let idx = (g.next_u64() as usize) % pool.len();
                out.push(pool.swap_remove(idx));
            }
        }
        py_list_val(out)
    });

    make_module(
        name,
        vec![
            ("seed".to_owned(), seed_fn),
            ("random".to_owned(), random_fn),
            ("randint".to_owned(), randint_fn),
            ("uniform".to_owned(), uniform_fn),
            ("choice".to_owned(), choice_fn),
            ("shuffle".to_owned(), shuffle_fn),
            ("sample".to_owned(), sample_fn),
        ],
    )
}

// =========================================================================
// csv, string, copy, fractions, enum, dataclasses
// =========================================================================

pub(crate) fn build_csv_module() -> PyVal {
    let reader_fn = make_fn("reader", |args, kw| {
        let lines = args.first().map_or_else(Vec::new, |&a| collect_seq(a));
        let delim =
            kw_get(kw, "delimiter").map_or(',', |v| fmt::py_str(v).chars().next().unwrap_or(','));
        let mut rows = Vec::new();
        for lv in lines {
            let line = fmt::py_str(lv);
            let line = line.trim_end_matches(['\r', '\n']);
            let mut fields = Vec::new();
            let mut cur = String::new();
            let mut in_quotes = false;
            let chars: Vec<char> = line.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                let c = chars[i];
                if in_quotes {
                    if c == '"' {
                        if chars.get(i + 1) == Some(&'"') {
                            cur.push('"');
                            i += 2;
                            continue;
                        }
                        in_quotes = false;
                    } else {
                        cur.push(c);
                    }
                } else if c == '"' && cur.is_empty() {
                    in_quotes = true;
                } else if c == delim {
                    fields.push(py_str_val(std::mem::take(&mut cur)));
                } else {
                    cur.push(c);
                }
                i += 1;
            }
            fields.push(py_str_val(cur));
            rows.push(py_list_val(fields));
        }
        ops::py_get_iter(py_list_val(rows))
    });

    let writer_fn = make_fn("writer", |args, kw| {
        let fp = args.first().copied().unwrap_or(PyVal::NONE);
        let delim = kw_get(kw, "delimiter").map_or_else(|| ",".to_owned(), fmt::py_str);
        let d1 = delim.clone();
        let writerow = make_fn("writerow", move |wargs, _| {
            let items = wargs.first().map_or_else(Vec::new, |&a| collect_seq(a));
            let cells: Vec<String> = items
                .into_iter()
                .map(|x| {
                    let s = fmt::py_str(x);
                    if s.contains(&d1) || s.contains('"') || s.contains('\n') {
                        format!("\"{}\"", s.replace('"', "\"\""))
                    } else {
                        s
                    }
                })
                .collect();
            let line = format!("{}\r\n", cells.join(&d1));
            let wm = ops::py_getattr(fp, "write");
            ops::call_value(wm, &[py_str_val(line)], &[])
        });
        let writerows = make_fn("writerows", move |wargs, _| {
            for row in wargs.first().map_or_else(Vec::new, |&a| collect_seq(a)) {
                let _ = ops::call_value(writerow, &[row], &[]);
            }
            PyVal::NONE
        });
        make_native_obj(
            "writer",
            vec![
                ("writerow".to_owned(), writerow),
                ("writerows".to_owned(), writerows),
            ],
        )
    });

    make_module(
        "csv",
        vec![
            ("reader".to_owned(), reader_fn),
            ("writer".to_owned(), writer_fn),
        ],
    )
}

pub(crate) fn build_string_module() -> PyVal {
    let lower = "abcdefghijklmnopqrstuvwxyz";
    let upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let digits = "0123456789";
    let punct = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    let ws = " \t\n\r\x0b\x0c";
    make_module(
        "string",
        vec![
            ("ascii_lowercase".to_owned(), py_str_val(lower)),
            ("ascii_uppercase".to_owned(), py_str_val(upper)),
            (
                "ascii_letters".to_owned(),
                py_str_val(format!("{lower}{upper}")),
            ),
            ("digits".to_owned(), py_str_val(digits)),
            ("hexdigits".to_owned(), py_str_val("0123456789abcdefABCDEF")),
            ("octdigits".to_owned(), py_str_val("01234567")),
            ("punctuation".to_owned(), py_str_val(punct)),
            ("whitespace".to_owned(), py_str_val(ws)),
            (
                "printable".to_owned(),
                py_str_val(format!("{digits}{lower}{upper}{punct}{ws}")),
            ),
        ],
    )
}

fn deep_clone_val(v: PyVal) -> PyVal {
    enum Kind {
        Leaf,
        List(Vec<PyVal>),
        Tuple(Vec<PyVal>),
        Dict(Vec<(PyVal, PyVal)>),
        Set(Vec<PyVal>),
    }
    let k = with_rt_mut(|rt| {
        let Some(id) = v.as_obj() else {
            return Kind::Leaf;
        };
        if pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::List(_))).unwrap_or(false) {
            return Kind::List(rt.list_to_vals(id).unwrap_or_default());
        }
        (pyc_rt::arena::with_obj(id, |__o| match __o {
            PyObject::Tuple(xs) => Kind::Tuple(xs.clone()),
            PyObject::Dict(d) => Kind::Dict(d.pairs_vec()),
            PyObject::Set(s) => Kind::Set(s.items_vec()),
            _ => Kind::Leaf,
        }))
        .unwrap_or(Kind::Leaf)
    });
    match k {
        Kind::Leaf => v,
        Kind::List(xs) => py_list_val(xs.into_iter().map(deep_clone_val).collect()),
        Kind::Tuple(xs) => py_tuple_val(xs.into_iter().map(deep_clone_val).collect()),
        Kind::Dict(ps) => py_dict_val(
            ps.into_iter()
                .map(|(dk, dv)| (deep_clone_val(dk), deep_clone_val(dv)))
                .collect(),
        ),
        Kind::Set(xs) => {
            let cloned: Vec<PyVal> = xs.into_iter().map(deep_clone_val).collect();
            pyc_rt::dict_storage::alloc_set_from_items(cloned)
        }
    }
}

pub(crate) fn build_copy_module() -> PyVal {
    let copy_fn = make_fn("copy", |a, _| {
        let Some(&v) = a.first() else {
            return PyVal::NONE;
        };
        let Some(id) = v.as_obj() else { return v };
        match pyc_rt::arena::snap(id) {
            Some(PyObject::List(xs)) => pyc_rt::heap::alloc(PyObject::List(xs)),
            Some(PyObject::Dict(d)) => pyc_rt::heap::alloc(PyObject::Dict(d)),
            Some(PyObject::Set(s)) => pyc_rt::heap::alloc(PyObject::Set(s)),
            _ => v,
        }
    });
    let deepcopy_fn = make_fn("deepcopy", |a, _| {
        a.first().map_or(PyVal::NONE, |&v| deep_clone_val(v))
    });
    make_module(
        "copy",
        vec![
            ("copy".to_owned(), copy_fn),
            ("deepcopy".to_owned(), deepcopy_fn),
        ],
    )
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn make_fraction(mut num: i64, mut den: i64) -> PyVal {
    if den == 0 {
        return raise_exc("ZeroDivisionError", "Fraction(n, 0)");
    }
    if den < 0 {
        num = -num;
        den = -den;
    }
    let g = gcd_i64(num, den);
    num /= g;
    den /= g;

    let extract = |v: PyVal| -> Option<(i64, i64)> {
        if let Some(i) = as_i64(v) {
            return Some((i, 1));
        }
        let n = ops::py_getattr(v, "numerator");
        if ops::has_exc() {
            ops::clear_exc();
            return None;
        }
        let d = ops::py_getattr(v, "denominator");
        if ops::has_exc() {
            ops::clear_exc();
            return None;
        }
        Some((as_i64(n)?, as_i64(d)?))
    };

    let add = make_fn("__add__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return with_rt(|rt| rt.not_implemented);
        };
        make_fraction(num * od + on * den, den * od)
    });
    let sub = make_fn("__sub__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return with_rt(|rt| rt.not_implemented);
        };
        make_fraction(num * od - on * den, den * od)
    });
    let mul = make_fn("__mul__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return with_rt(|rt| rt.not_implemented);
        };
        make_fraction(num * on, den * od)
    });
    let div = make_fn("__truediv__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return with_rt(|rt| rt.not_implemented);
        };
        make_fraction(num * od, den * on)
    });
    let eq = make_fn("__eq__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(num * od == on * den)
    });
    let str_fn = make_fn("__str__", move |_, _| {
        if den == 1 {
            py_str_val(format!("{num}"))
        } else {
            py_str_val(format!("{num}/{den}"))
        }
    });
    let repr_fn = make_fn("__repr__", move |_, _| {
        py_str_val(format!("Fraction({num}, {den})"))
    });
    make_native_obj(
        "Fraction",
        vec![
            ("numerator".to_owned(), py_int_val(num)),
            ("denominator".to_owned(), py_int_val(den)),
            ("__add__".to_owned(), add),
            ("__sub__".to_owned(), sub),
            ("__mul__".to_owned(), mul),
            ("__truediv__".to_owned(), div),
            ("__eq__".to_owned(), eq),
            ("__str__".to_owned(), str_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
    )
}

pub(crate) fn build_fractions_module() -> PyVal {
    let frac = make_fn("Fraction", |args, _| {
        let num = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
        let den = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(1);
        make_fraction(num, den)
    });
    make_module("fractions", vec![("Fraction".to_owned(), frac)])
}
