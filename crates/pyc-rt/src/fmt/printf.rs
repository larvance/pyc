//! Numeric formatting helpers, `str`/`bytes` repr escaping, and `%`-formatting.

#[allow(unused_imports)]
use super::*;

pub(super) fn apply_sign(neg: bool, sign: Option<char>, body: &str) -> String {
    if neg {
        format!("-{body}")
    } else if let Some(s @ ('+' | ' ')) = sign {
        format!("{s}{body}")
    } else {
        body.to_owned()
    }
}

pub(super) fn insert_grouping(digits: &str, step: usize, sep: char) -> String {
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

pub(super) fn insert_grouping_float(s: &str, sep: char) -> String {
    if let Some((int_part, frac_part)) = s.split_once('.') {
        format!("{}.{frac_part}", insert_grouping(int_part, 3, sep))
    } else {
        insert_grouping(s, 3, sep)
    }
}

pub(super) fn normalize_sci_exp(s: &str, upper: bool) -> String {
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

pub(super) fn format_py_complex(real: f64, imag: f64) -> String {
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

pub(super) fn format_py_real(value: f64, require_decimal: bool) -> String {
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
