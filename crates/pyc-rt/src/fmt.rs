//! CPython-exact `str()`, `repr()`, `ascii()`, float/bytes/string formatting,
//! and PEP 3101 format-specifier engine (`format(value, spec)`).

use std::fmt::Write;

use crate::heap::{PyObject, with_rt};
use crate::ops;
use crate::val::PyVal;

/// Formats any Python value via Python `str(val)` (calling `__str__` or `__repr__` on instances).
pub fn py_str(val: PyVal) -> String {
    // Check user class instance or NativeObj `__str__` / `__repr__` first (re-entrancy safe!).
    let dunder = with_rt(|rt| {
        let id = val.as_obj()?;
        match &crate::arena::snap(id) {
            Some(PyObject::Instance(inst)) => rt
                .class_lookup(inst.class, "__str__")
                .or_else(|| rt.class_lookup(inst.class, "__repr__")),
            Some(PyObject::NativeObj { attrs, .. }) => attrs
                .iter()
                .find(|(k, _)| k == "__str__")
                .or_else(|| attrs.iter().find(|(k, _)| k == "__repr__"))
                .map(|(_, v)| *v),
            _ => None,
        }
    });
    if let Some(method) = dunder {
        let is_native_obj = val.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::NativeObj { .. })).unwrap_or(false)
        });
        let res = if is_native_obj {
            ops::call_value(method, &[], &[])
        } else {
            ops::call_value(method, &[val], &[])
        };
        if !ops::has_exc()
            && let Some(s) = res.as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(s.to_owned_string()),
                    _ => None,
                }))
                .flatten()
            })
        {
            return s;
        }
    }

    // Fast path for Str: return unquoted contents directly.
    if let Some(s) = val.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::Str(s) => Some(s.to_owned_string()),
            _ => None,
        }))
        .flatten()
    }) {
        return s;
    }

    // Exception `str(e)`: mirrors CPython `BaseException.__str__`, `KeyError.__str__`, and `BaseExceptionGroup.__str__`.
    if let Some((tname, args, exc_count)) = val.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::Exception(e) => Some((
                e.type_name.clone(),
                e.args.clone(),
                e.exceptions.as_ref().map(Vec::len),
            )),
            _ => None,
        }))
        .flatten()
    }) {
        if let Some(n) = exc_count {
            let msg = args.first().map_or_else(String::new, |&a| py_str(a));
            let plural = if n == 1 { "" } else { "s" };
            return format!("{msg} ({n} sub-exception{plural})");
        }
        return match args.len() {
            0 => String::new(),
            1 if tname == "KeyError" => py_repr(args[0]),
            1 => py_str(args[0]),
            _ => {
                let tup = crate::heap::alloc(PyObject::Tuple(args));
                py_repr(tup)
            }
        };
    }

    py_repr(val)
}

/// Formats any Python value via Python `repr(val)` (calling `__repr__` on instances).
pub fn py_repr(val: PyVal) -> String {
    let dunder = (|| {
        let id = val.as_obj()?;
        match &crate::arena::snap(id) {
            Some(PyObject::Instance(inst)) => {
                crate::heap::class_lookup_arena(inst.class, "__repr__")
            }
            Some(PyObject::NativeObj { attrs, .. }) => {
                attrs.iter().find(|(k, _)| k == "__repr__").map(|(_, v)| *v)
            }
            _ => None,
        }
    })();
    if let Some(method) = dunder {
        let is_native_obj = val.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::NativeObj { .. })).unwrap_or(false)
        });
        let res = if is_native_obj {
            ops::call_value(method, &[], &[])
        } else {
            ops::call_value(method, &[val], &[])
        };
        if !ops::has_exc()
            && let Some(s) = res.as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(s.to_owned_string()),
                    _ => None,
                }))
                .flatten()
            })
        {
            return s;
        }
    }

    if val.is_none() {
        return "None".to_owned();
    }
    if let Some(b) = val.as_bool() {
        return if b {
            "True".to_owned()
        } else {
            "False".to_owned()
        };
    }
    if let Some(n) = val.as_inline_int() {
        return n.to_string();
    }
    if let Some(f) = val.as_float() {
        return format_py_float(f);
    }

    // Snapshot object data so recursive container `py_repr` calls never overlap `RefCell` borrows!
    enum Snapshot {
        BigInt(String),
        Complex(f64, f64),
        Str(crate::str_storage::PyStr),
        Bytes(Vec<u8>),
        List(Vec<PyVal>),
        RawIntList(Vec<i64>),
        Tuple(Vec<PyVal>),
        Dict(Vec<(PyVal, PyVal)>),
        Set(Vec<PyVal>),
        DictView(&'static str, Vec<PyVal>, Vec<(PyVal, PyVal)>),
        Range(i64, i64, i64),
        Slice(Option<i64>, Option<i64>, Option<i64>),
        Func(String),
        Class(String),
        Instance(String),
        Exception(String, Vec<PyVal>),
        Module(String),
        Code(String, String, i64),
        Frame(i64, u64),
        Traceback(u64),
        NotImplemented,
        Other,
    }

    let snap = (|| {
        let Some(id) = val.as_obj() else {
            return Snapshot::Other;
        };
        match &crate::arena::snap(id) {
            Some(PyObject::BigInt(bi)) => Snapshot::BigInt(bi.to_string()),
            Some(PyObject::Complex(r, i)) => Snapshot::Complex(*r, *i),
            Some(PyObject::Str(s)) => Snapshot::Str(s.clone()),
            Some(PyObject::Bytes(b)) => Snapshot::Bytes(b.clone()),
            Some(PyObject::List(pl)) => match pl.try_to_vals_inline() {
                Ok(xs) => Snapshot::List(xs),
                Err(raw) => Snapshot::RawIntList(raw),
            },
            Some(PyObject::Tuple(xs)) => Snapshot::Tuple(xs.clone()),
            Some(PyObject::Dict(d)) => Snapshot::Dict(d.pairs_vec()),
            Some(PyObject::Set(s)) => Snapshot::Set(s.items_vec()),
            Some(PyObject::DictView { dict_id, kind }) => {
                let kname = kind.type_name();
                match (kind, &crate::arena::snap(*dict_id)) {
                    (crate::dict_storage::DictViewKind::Keys, Some(PyObject::Dict(d))) => {
                        Snapshot::DictView(kname, d.keys_vec(), Vec::new())
                    }
                    (crate::dict_storage::DictViewKind::Values, Some(PyObject::Dict(d))) => {
                        Snapshot::DictView(kname, d.values_vec(), Vec::new())
                    }
                    (crate::dict_storage::DictViewKind::Items, Some(PyObject::Dict(d))) => {
                        Snapshot::DictView(kname, Vec::new(), d.pairs_vec())
                    }
                    _ => Snapshot::DictView(kname, Vec::new(), Vec::new()),
                }
            }
            Some(PyObject::Range { start, stop, step }) => Snapshot::Range(*start, *stop, *step),
            Some(PyObject::Slice { start, stop, step }) => Snapshot::Slice(*start, *stop, *step),
            Some(PyObject::Func(f)) => Snapshot::Func(f.name.clone()),
            Some(PyObject::NativeFn { name, .. }) => Snapshot::Func(name.clone()),
            Some(PyObject::NativeObj { type_name, .. }) => Snapshot::Instance(type_name.clone()),
            Some(PyObject::Class(c)) => Snapshot::Class(c.name.clone()),
            Some(PyObject::Instance(inst)) => {
                let cname = inst
                    .class
                    .as_obj()
                    .and_then(|cid| match &crate::arena::snap(cid) {
                        Some(PyObject::Class(c)) => Some(c.name.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "object".to_owned());
                Snapshot::Instance(cname)
            }
            Some(PyObject::Exception(e)) => {
                Snapshot::Exception(e.type_name.clone(), e.args.clone())
            }
            Some(PyObject::Module { name, .. }) => Snapshot::Module(name.clone()),
            Some(PyObject::CodeObj {
                name,
                filename,
                firstlineno,
                ..
            }) => Snapshot::Code(name.clone(), filename.clone(), *firstlineno),
            Some(PyObject::Frame(fr)) => Snapshot::Frame(fr.lineno, u64::from(id.0)),
            Some(PyObject::Traceback(_)) => Snapshot::Traceback(u64::from(id.0)),
            Some(PyObject::NotImplemented) => Snapshot::NotImplemented,
            _ => Snapshot::Other,
        }
    })();

    match snap {
        Snapshot::BigInt(s) => s,
        Snapshot::Complex(r, i) => format_py_complex(r, i),
        Snapshot::Str(s) => s.repr_py(),
        Snapshot::Bytes(b) => format_py_bytes_repr(&b),
        Snapshot::List(xs) => {
            let mut out = String::from("[");
            for (idx, x) in xs.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(*x));
            }
            out.push(']');
            out
        }
        Snapshot::RawIntList(xs) => {
            let mut out = String::from("[");
            for (idx, x) in xs.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&x.to_string());
            }
            out.push(']');
            out
        }
        Snapshot::Tuple(xs) => {
            let mut out = String::from("(");
            for (idx, x) in xs.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(*x));
            }
            if xs.len() == 1 {
                out.push(',');
            }
            out.push(')');
            out
        }
        Snapshot::Dict(pairs) => {
            let mut out = String::from("{");
            for (idx, (k, v)) in pairs.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(*k));
                out.push_str(": ");
                out.push_str(&py_repr(*v));
            }
            out.push('}');
            out
        }
        Snapshot::Set(xs) => {
            if xs.is_empty() {
                return "set()".to_owned();
            }
            let mut out = String::from("{");
            for (idx, x) in xs.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(*x));
            }
            out.push('}');
            out
        }
        Snapshot::DictView(name, items, pairs) => {
            let mut out = format!("{name}([");
            if !pairs.is_empty() {
                for (idx, (k, v)) in pairs.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    out.push('(');
                    out.push_str(&py_repr(*k));
                    out.push_str(", ");
                    out.push_str(&py_repr(*v));
                    out.push(')');
                }
            } else {
                for (idx, x) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&py_repr(*x));
                }
            }
            out.push_str("])");
            out
        }
        Snapshot::Range(start, stop, step) => {
            if step == 1 {
                format!("range({start}, {stop})")
            } else {
                format!("range({start}, {stop}, {step})")
            }
        }
        Snapshot::Slice(s, e, st) => {
            let f = |o: Option<i64>| match o {
                Some(v) => v.to_string(),
                None => "None".to_owned(),
            };
            format!("slice({}, {}, {})", f(s), f(e), f(st))
        }
        Snapshot::Func(name) => format!("<function {name}>"),
        Snapshot::Class(name) => format!("<class '{name}'>"),
        Snapshot::Instance(cname) => format!("<{cname} object>"),
        Snapshot::Exception(tname, args) => {
            let mut out = format!("{tname}(");
            for (idx, a) in args.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(*a));
            }
            out.push(')');
            out
        }
        Snapshot::Module(name) => format!("<module '{name}'>"),
        Snapshot::Code(name, file, line) => {
            format!("<code object {name} at 0x0, file \"{file}\", line {line}>")
        }
        Snapshot::Frame(line, raw) => format!("<frame at 0x{raw:x}, line {line}>"),
        Snapshot::Traceback(raw) => format!("<traceback at 0x{raw:x}>"),
        Snapshot::NotImplemented => "NotImplemented".to_owned(),
        Snapshot::Other => "<object>".to_owned(),
    }
}

/// Formats `ascii(val)` (like `repr()`, escaping non-ASCII codepoints).
pub fn py_ascii(val: PyVal) -> String {
    let r = py_repr(val);
    let mut out = String::with_capacity(r.len());
    for ch in r.chars() {
        let cp = ch as u32;
        if cp < 0x80 {
            out.push(ch);
        } else if cp <= 0xFF {
            let _ = write!(out, "\\x{cp:02x}");
        } else if cp <= 0xFFFF {
            let _ = write!(out, "\\u{cp:04x}");
        } else {
            let _ = write!(out, "\\U{cp:08x}");
        }
    }
    out
}

/// Formats `val` according to conversion flag (`-1` none, `115` `!s`, `114` `!r`, `97` `!a`) and `spec`.
pub fn py_format_value(val: PyVal, conversion: i8, spec: &str) -> String {
    let converted = match conversion {
        115 => {
            let s = py_str(val);
            crate::heap::make_str(s)
        }
        114 => {
            let s = py_repr(val);
            crate::heap::make_str(s)
        }
        97 => {
            let s = py_ascii(val);
            crate::heap::make_str(s)
        }
        _ => val,
    };
    apply_format_spec(converted, spec)
}

/// Applies PEP 3101 mini-language `[[fill]align][sign][#][0][width][,|_][.precision][type]`.
pub fn apply_format_spec(val: PyVal, spec: &str) -> String {
    // Check user-defined `__format__(self, spec)` first!
    let custom_fmt = (|| {
        if let Some(id) = val.as_obj()
            && let Some(PyObject::Instance(inst)) = &crate::arena::snap(id)
        {
            return crate::heap::class_lookup_arena(inst.class, "__format__");
        }
        None
    })();
    if let Some(fmt_fn) = custom_fmt {
        let spec_v = crate::heap::make_str(spec);
        let res = ops::call_value(fmt_fn, &[val, spec_v], &[]);
        if !ops::has_exc() {
            return py_str(res);
        }
        return String::new();
    }

    if spec.is_empty() {
        return py_str(val);
    }

    let chars: Vec<char> = spec.chars().collect();
    let mut pos = 0usize;

    // 1. Optional `[fill]align`
    let mut fill = ' ';
    let mut align: Option<char> = None;
    if pos + 1 < chars.len() && matches!(chars[pos + 1], '<' | '>' | '^' | '=') {
        fill = chars[pos];
        align = Some(chars[pos + 1]);
        pos += 2;
    } else if pos < chars.len() && matches!(chars[pos], '<' | '>' | '^' | '=') {
        align = Some(chars[pos]);
        pos += 1;
    }

    // 2. Optional sign (`+`, `-`, ` `)
    let mut sign: Option<char> = None;
    if pos < chars.len() && matches!(chars[pos], '+' | '-' | ' ') {
        sign = Some(chars[pos]);
        pos += 1;
    }

    // 3. Optional `#` alternate form
    let mut alt = false;
    if pos < chars.len() && chars[pos] == '#' {
        alt = true;
        pos += 1;
    }

    // 4. Optional `0` zero-padding
    let mut zero_pad = false;
    if pos < chars.len() && chars[pos] == '0' {
        zero_pad = true;
        pos += 1;
    }

    // 5. Optional width
    let mut width: usize = 0;
    while pos < chars.len() && chars[pos].is_ascii_digit() {
        width = width
            .saturating_mul(10)
            .saturating_add((chars[pos] as u8 - b'0') as usize);
        pos += 1;
    }

    // 6. Optional grouping (`,` or `_`)
    let mut grouping: Option<char> = None;
    if pos < chars.len() && matches!(chars[pos], ',' | '_') {
        grouping = Some(chars[pos]);
        pos += 1;
    }

    // 7. Optional `.precision`
    let mut precision: Option<usize> = None;
    if pos < chars.len() && chars[pos] == '.' {
        pos += 1;
        let mut p = 0usize;
        while pos < chars.len() && chars[pos].is_ascii_digit() {
            p = p
                .saturating_mul(10)
                .saturating_add((chars[pos] as u8 - b'0') as usize);
            pos += 1;
        }
        precision = Some(p);
    }

    // 8. Optional presentation type
    let ty = chars.get(pos).copied();

    let is_numeric = val.as_inline_int().is_some()
        || val.is_float()
        || val.as_bool().is_some()
        || val.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::BigInt(_))).unwrap_or(false)
        });

    let mut body = match ty {
        Some('d') => {
            let n = crate::heap::as_i64(val).unwrap_or(0);
            format_signed_int(n, 10, false, false, sign, grouping)
        }
        Some('x') => {
            let n = crate::heap::as_i64(val).unwrap_or(0);
            format_signed_int(n, 16, false, alt, sign, grouping)
        }
        Some('X') => {
            let n = crate::heap::as_i64(val).unwrap_or(0);
            format_signed_int(n, 16, true, alt, sign, grouping)
        }
        Some('o') => {
            let n = crate::heap::as_i64(val).unwrap_or(0);
            format_signed_int(n, 8, false, alt, sign, grouping)
        }
        Some('b') => {
            let n = crate::heap::as_i64(val).unwrap_or(0);
            format_signed_int(n, 2, false, alt, sign, grouping)
        }
        Some('f' | 'F') => {
            let f = crate::heap::as_f64(val).unwrap_or(0.0);
            let prec = precision.unwrap_or(6);
            let neg = f.is_sign_negative();
            let abs = f.abs();
            let raw = format!("{abs:.prec$}");
            let raw = if let Some(g) = grouping {
                insert_grouping_float(&raw, g)
            } else {
                raw
            };
            apply_sign(neg, sign, &raw)
        }
        Some('e' | 'E') => {
            let f = crate::heap::as_f64(val).unwrap_or(0.0);
            let prec = precision.unwrap_or(6);
            let neg = f.is_sign_negative();
            let abs = f.abs();
            let s = format!("{abs:.prec$e}");
            let s = normalize_sci_exp(&s, ty == Some('E'));
            apply_sign(neg, sign, &s)
        }
        Some('%') => {
            let f = crate::heap::as_f64(val).unwrap_or(0.0) * 100.0;
            let prec = precision.unwrap_or(6);
            let neg = f.is_sign_negative();
            let abs = f.abs();
            let raw = format!("{abs:.prec$}%");
            apply_sign(neg, sign, &raw)
        }
        Some('s') | None => {
            if is_numeric && (precision.is_some() || sign.is_some() || grouping.is_some()) {
                if let Some(n) = crate::heap::as_i64(val)
                    && !val.is_float()
                {
                    format_signed_int(n, 10, false, false, sign, grouping)
                } else {
                    let f = crate::heap::as_f64(val).unwrap_or(0.0);
                    let s = if let Some(p) = precision {
                        format!("{:.p$}", f.abs())
                    } else {
                        format_py_float(f.abs())
                    };
                    apply_sign(f.is_sign_negative(), sign, &s)
                }
            } else {
                let mut s = py_str(val);
                if let Some(p) = precision {
                    s = s.chars().take(p).collect();
                }
                s
            }
        }
        _ => py_str(val),
    };

    if zero_pad && align.is_none() && is_numeric {
        fill = '0';
        align = Some('=');
    }

    let char_len = body.chars().count();
    if width > char_len {
        let pad = width - char_len;
        let effective_align = align.unwrap_or(if is_numeric { '>' } else { '<' });
        body = match effective_align {
            '<' => format!("{body}{}", fill.to_string().repeat(pad)),
            '>' => format!("{}{body}", fill.to_string().repeat(pad)),
            '^' => {
                let left = pad / 2;
                let right = pad - left;
                format!(
                    "{}{body}{}",
                    fill.to_string().repeat(left),
                    fill.to_string().repeat(right)
                )
            }
            '=' => {
                // Pad after sign / base prefix (`-`, `+`, ` `, `0x`, `0b`, `0o`).
                let prefix_len = numeric_prefix_len(&body);
                let (pfx, rest) = body.split_at(prefix_len);
                format!("{pfx}{}{rest}", fill.to_string().repeat(pad))
            }
            _ => body,
        };
    }

    body
}

fn numeric_prefix_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut i = 0;
    if i < bytes.len() && matches!(bytes[i], b'+' | b'-' | b' ') {
        i += 1;
    }
    if i + 1 < bytes.len()
        && bytes[i] == b'0'
        && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
    {
        i += 2;
    }
    i
}

fn format_signed_int(
    n: i64,
    radix: u32,
    upper: bool,
    alt: bool,
    sign: Option<char>,
    grouping: Option<char>,
) -> String {
    let neg = n < 0;
    let abs = n.unsigned_abs();
    let mut digits = match radix {
        16 => {
            if upper {
                format!("{abs:X}")
            } else {
                format!("{abs:x}")
            }
        }
        8 => format!("{abs:o}"),
        2 => format!("{abs:b}"),
        _ => format!("{abs}"),
    };
    if let Some(g) = grouping {
        let step = if radix == 10 { 3 } else { 4 };
        digits = insert_grouping(&digits, step, g);
    }
    let prefix = if alt {
        match radix {
            16 => {
                if upper {
                    "0X"
                } else {
                    "0x"
                }
            }
            8 => "0o",
            2 => "0b",
            _ => "",
        }
    } else {
        ""
    };
    apply_sign(neg, sign, &format!("{prefix}{digits}"))
}

fn apply_sign(neg: bool, sign: Option<char>, body: &str) -> String {
    if neg {
        format!("-{body}")
    } else if let Some(s @ ('+' | ' ')) = sign {
        format!("{s}{body}")
    } else {
        body.to_owned()
    }
}

fn insert_grouping(digits: &str, step: usize, sep: char) -> String {
    let len = digits.len();
    if len <= step {
        return digits.to_owned();
    }
    let mut out = String::with_capacity(len + len / step);
    let first = len % step;
    if first > 0 {
        out.push_str(&digits[..first]);
        out.push(sep);
    }
    let mut i = first;
    while i < len {
        if i > first {
            out.push(sep);
        }
        out.push_str(&digits[i..i + step]);
        i += step;
    }
    out
}

fn insert_grouping_float(s: &str, sep: char) -> String {
    if let Some((int_part, frac_part)) = s.split_once('.') {
        format!("{}.{frac_part}", insert_grouping(int_part, 3, sep))
    } else {
        insert_grouping(s, 3, sep)
    }
}

fn normalize_sci_exp(s: &str, upper: bool) -> String {
    let Some((mant, exp_str)) = s.split_once('e') else {
        return s.to_owned();
    };
    let Ok(exp) = exp_str.parse::<i32>() else {
        return s.to_owned();
    };
    let e_ch = if upper { 'E' } else { 'e' };
    if exp >= 0 {
        format!("{mant}{e_ch}+{exp:02}")
    } else {
        format!("{mant}{e_ch}-{:02}", exp.unsigned_abs())
    }
}

/// CPython-exact `float.__repr__` shortest-roundtrip formatting.
pub fn format_py_float(value: f64) -> String {
    format_py_real(value, true)
}

fn format_py_complex(real: f64, imag: f64) -> String {
    if real == 0.0 && !real.is_sign_negative() {
        format!("{}j", format_py_real(imag, false))
    } else {
        let sign = if imag.is_sign_negative() { "-" } else { "+" };
        format!(
            "({}{sign}{}j)",
            format_py_real(real, false),
            format_py_real(imag.abs(), false)
        )
    }
}

fn format_py_real(value: f64, require_decimal: bool) -> String {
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
        let base = if require_decimal { "0.0" } else { "0" };
        return if neg {
            format!("-{base}")
        } else {
            base.to_owned()
        };
    }

    let sci = format!("{abs:e}");
    let Some((mantissa_str, exp_str)) = sci.split_once('e') else {
        return sci;
    };
    let Ok(exp) = exp_str.parse::<i32>() else {
        return sci;
    };
    let digits: String = mantissa_str.chars().filter(|&c| c != '.').collect();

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
                if require_decimal {
                    out.push_str(".0");
                }
            } else {
                out.push_str(&digits[..int_digits]);
                out.push('.');
                out.push_str(&digits[int_digits..]);
            }
        } else {
            out.push_str("0.");
            for _ in 0..((-exp - 1) as usize) {
                out.push('0');
            }
            out.push_str(&digits);
        }
    } else {
        let mut chars = digits.chars();
        if let Some(first) = chars.next() {
            out.push(first);
        }
        let rest = chars.as_str();
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        if exp >= 0 {
            let _ = write!(out, "e+{exp:02}");
        } else {
            let _ = write!(out, "e-{:02}", exp.unsigned_abs());
        }
    }
    out
}

/// Exact Python `repr(str)` formatter.
pub fn format_py_str_repr(s: &str) -> String {
    let has_single = s.contains('\'');
    let has_double = s.contains('"');
    let quote = if has_single && !has_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(quote);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7F => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Exact Python `repr(bytes)` formatter.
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
                let _ = write!(out, "\\x{b:02x}");
            }
        }
    }
    out.push(quote as char);
    out
}

/// CPython-compatible printf `%` string formatting (`fmt % arg` / `fmt % (a, b)` / `fmt % {'k': v}`).
pub fn py_printf_format(fmt_val: PyVal, rhs: PyVal) -> PyVal {
    let tmpl = fmt_val
        .as_obj()
        .and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::Str(s) => Some(s.to_owned_string()),
                _ => None,
            }))
            .flatten()
        })
        .unwrap_or_default();

    let (is_tuple, tuple_args, is_mapping) = if let Some(id) = rhs.as_obj() {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::Tuple(xs) => (true, xs.clone(), false),
            PyObject::Dict(_) => (false, Vec::new(), true),
            _ => (false, vec![rhs], false),
        }))
        .unwrap_or((false, vec![rhs], false))
    } else {
        (false, vec![rhs], false)
    };

    let bytes = tmpl.as_bytes();
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    let mut used_mapping = false;
    let mut out = String::with_capacity(tmpl.len() + 16);

    let next_pos_arg = |idx: &mut usize| -> Option<PyVal> {
        let v = tuple_args.get(*idx).copied()?;
        *idx += 1;
        Some(v)
    };

    while i < bytes.len() {
        if bytes[i] != b'%' {
            let ch = tmpl[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            return crate::heap::raise_msg("ValueError", "incomplete format");
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        // Optional mapping key `%(key)...`
        let map_key: Option<String> = if bytes[i] == b'(' {
            let start = i + 1;
            let mut depth = 1usize;
            let mut j = start;
            while j < bytes.len() && depth > 0 {
                if bytes[j] == b'(' {
                    depth += 1;
                } else if bytes[j] == b')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
            }
            if depth != 0 {
                return crate::heap::raise_msg("ValueError", "incomplete format key");
            }
            let key = tmpl[start..j].to_owned();
            i = j + 1;
            used_mapping = true;
            Some(key)
        } else {
            None
        };

        // Flags: `#`, `0`, `-`, ` `, `+`
        let mut alt = false;
        let mut zero_pad = false;
        let mut left_align = false;
        let mut space_sign = false;
        let mut plus_sign = false;
        while i < bytes.len() {
            match bytes[i] {
                b'#' => alt = true,
                b'0' => zero_pad = true,
                b'-' => left_align = true,
                b' ' => space_sign = true,
                b'+' => plus_sign = true,
                _ => break,
            }
            i += 1;
        }

        // Width
        let mut width: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            let Some(wv) = next_pos_arg(&mut arg_idx) else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "not enough arguments for format string",
                );
            };
            let w = crate::heap::as_i64(wv).unwrap_or(0);
            if w < 0 {
                left_align = true;
                width = Some((-w) as usize);
            } else {
                width = Some(w as usize);
            }
        } else {
            let wstart = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i > wstart {
                width = tmpl[wstart..i].parse::<usize>().ok();
            }
        }

        // Precision
        let mut prec: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                let Some(pv) = next_pos_arg(&mut arg_idx) else {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "not enough arguments for format string",
                    );
                };
                let p = crate::heap::as_i64(pv).unwrap_or(0);
                prec = Some(p.max(0) as usize);
            } else {
                let pstart = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                prec = Some(if i > pstart {
                    tmpl[pstart..i].parse::<usize>().unwrap_or(0)
                } else {
                    0
                });
            }
        }

        // Optional length modifier (`h`, `l`, `L`) — ignored in Python.
        if i < bytes.len() && matches!(bytes[i], b'h' | b'l' | b'L') {
            i += 1;
        }
        if i >= bytes.len() {
            return crate::heap::raise_msg("ValueError", "incomplete format");
        }
        let conv = bytes[i] as char;
        i += 1;

        let val = if let Some(ref k) = map_key {
            if !is_mapping {
                return crate::heap::raise_msg("TypeError", "format requires a mapping");
            }
            let kv = crate::heap::make_str(k.clone());
            let fetched = ops::py_getitem(rhs, kv);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            fetched
        } else {
            match next_pos_arg(&mut arg_idx) {
                Some(v) => v,
                None => {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "not enough arguments for format string",
                    );
                }
            }
        };

        // Translate to PEP 3101 format spec where appropriate for exact CPython alignment/sign/precision.
        let piece = match conv {
            's' | 'r' | 'a' => {
                let mut text = match conv {
                    's' => py_str(val),
                    'r' => py_repr(val),
                    _ => py_ascii(val),
                };
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(p) = prec {
                    text = text.chars().take(p).collect();
                }
                if let Some(w) = width {
                    let clen = text.chars().count();
                    if w > clen {
                        let pad = " ".repeat(w - clen);
                        if left_align {
                            format!("{text}{pad}")
                        } else {
                            format!("{pad}{text}")
                        }
                    } else {
                        text
                    }
                } else {
                    text
                }
            }
            'c' => {
                let ch = if let Some(n) = crate::heap::as_i64(val) {
                    char::from_u32(n as u32).unwrap_or('\u{FFFD}').to_string()
                } else {
                    let s = py_str(val);
                    if s.chars().count() != 1 {
                        return crate::heap::raise_msg("TypeError", "%c requires int or char");
                    }
                    s
                };
                if let Some(w) = width
                    && w > 1
                {
                    let pad = " ".repeat(w - 1);
                    if left_align {
                        format!("{ch}{pad}")
                    } else {
                        format!("{pad}{ch}")
                    }
                } else {
                    ch
                }
            }
            'd' | 'i' | 'u' | 'o' | 'x' | 'X' | 'f' | 'F' | 'e' | 'E' | 'g' | 'G' => {
                let mut spec = String::new();
                if left_align {
                    spec.push('<');
                }
                if plus_sign {
                    spec.push('+');
                } else if space_sign {
                    spec.push(' ');
                }
                if alt {
                    spec.push('#');
                }
                if zero_pad && !left_align {
                    spec.push('0');
                }
                if let Some(w) = width {
                    let _ = write!(spec, "{w}");
                }
                let is_int_conv = matches!(conv, 'd' | 'i' | 'u' | 'o' | 'x' | 'X');
                if !is_int_conv && let Some(p) = prec {
                    let _ = write!(spec, ".{p}");
                }
                let mapped_ty = match conv {
                    'i' | 'u' => 'd',
                    other => other,
                };
                spec.push(mapped_ty);
                let target = if is_int_conv {
                    // CPython `%d` truncates floats to int.
                    if let Some(f) = val.as_float() {
                        crate::heap::make_int(f.trunc() as i64)
                    } else {
                        val
                    }
                } else {
                    val
                };
                let formatted = apply_format_spec(target, &spec);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                formatted
            }
            other => {
                return crate::heap::raise_msg(
                    "ValueError",
                    format!("unsupported format character '{other}'"),
                );
            }
        };
        out.push_str(&piece);
    }

    if !used_mapping && is_tuple && arg_idx < tuple_args.len() {
        return crate::heap::raise_msg(
            "TypeError",
            "not all arguments converted during string formatting",
        );
    }
    crate::heap::make_str(out)
}
