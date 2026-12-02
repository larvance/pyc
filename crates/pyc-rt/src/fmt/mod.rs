//! CPython-exact `str()`, `repr()`, `ascii()`, float/bytes/string formatting,
//! and PEP 3101 format-specifier engine (`format(value, spec)`).

mod printf;

#[allow(unused_imports)]
use crate::heap::{PyObject, with_rt};
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::val::PyVal;
#[allow(unused_imports)]
use std::fmt::Write;

#[allow(unused_imports)]
use self::printf::{
    apply_sign, format_py_complex, format_py_real, insert_grouping, insert_grouping_float,
    normalize_sci_exp,
};
pub use self::printf::{
    format_py_bytes_repr, format_py_float, format_py_str_repr, py_printf_format,
};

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

/// Returns the Python type name (`"int"`, `"str"`, `"NoneType"`, etc.) for `val`.
pub fn py_type_name(val: PyVal) -> String {
    if val.is_none() {
        return "NoneType".to_owned();
    }
    if val.as_bool().is_some() {
        return "bool".to_owned();
    }
    if val.as_inline_int().is_some() {
        return "int".to_owned();
    }
    if val.is_float() {
        return "float".to_owned();
    }
    let Some(id) = val.as_obj() else {
        return "object".to_owned();
    };
    crate::arena::with_obj(id, |o| match o {
        PyObject::BigInt(_) => "int".to_owned(),
        PyObject::Str(_) => "str".to_owned(),
        PyObject::Bytes(_) => "bytes".to_owned(),
        PyObject::Complex(_, _) => "complex".to_owned(),
        PyObject::List(_) => "list".to_owned(),
        PyObject::Tuple(_) => "tuple".to_owned(),
        PyObject::Dict(_) => "dict".to_owned(),
        PyObject::Set(_) => "set".to_owned(),
        PyObject::Range { .. } => "range".to_owned(),
        PyObject::Slice { .. } => "slice".to_owned(),
        PyObject::Func(_) | PyObject::BuiltinFn(_) | PyObject::NativeFn { .. } => {
            "function".to_owned()
        }
        PyObject::Class(_) => "type".to_owned(),
        PyObject::Module { .. } => "module".to_owned(),
        PyObject::NativeObj { type_name, .. } => type_name.clone(),
        PyObject::Instance(inst) => inst
            .class
            .as_obj()
            .and_then(|cid| {
                crate::arena::with_obj(cid, |co| match co {
                    PyObject::Class(c) => c.name.clone(),
                    _ => "object".to_owned(),
                })
            })
            .unwrap_or_else(|| "object".to_owned()),
        _ => "object".to_owned(),
    })
    .unwrap_or_else(|| "object".to_owned())
}
