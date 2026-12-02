//! Built-in `str` methods and string format engine.

#[allow(unused_imports)]
use super::*;
use crate::val::ObjId;

pub(super) fn call_str_method(
    recv: PyVal,
    rid: ObjId,
    kind: BuiltinMethodKind,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> PyVal {
    let get_pystr = || -> crate::str_storage::PyStr {
        (crate::arena::with_obj(rid, |__o| match __o {
            PyObject::Str(s) => s.clone(),
            _ => crate::str_storage::PyStr::empty(),
        }))
        .unwrap_or(crate::str_storage::PyStr::empty())
    };
    let get_str = || -> String {
        (crate::arena::with_obj(rid, |__o| match __o {
            PyObject::Str(s) => s.to_owned_string(),
            _ => String::new(),
        }))
        .unwrap_or(String::new())
    };
    let arg_pystr = |v: PyVal| -> crate::str_storage::PyStr {
        v.as_obj()
            .and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(s.clone()),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or_else(|| crate::str_storage::PyStr::from_string(fmt::py_str(v)))
    };

    match kind {
        // ---------------- str methods ----------------
        BuiltinMethodKind::StrUpper => {
            let s = get_str().to_uppercase();
            crate::heap::make_str(s)
        }
        BuiltinMethodKind::StrLower => {
            let s = get_str().to_lowercase();
            crate::heap::make_str(s)
        }
        BuiltinMethodKind::StrSwapCase => {
            let s = get_str();
            let mut out = String::with_capacity(s.len());
            for ch in s.chars() {
                if ch.is_uppercase() {
                    for lc in ch.to_lowercase() {
                        out.push(lc);
                    }
                } else if ch.is_lowercase() {
                    for uc in ch.to_uppercase() {
                        out.push(uc);
                    }
                } else {
                    out.push(ch);
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrCaseFold => {
            let s = get_str();
            let mut out = String::with_capacity(s.len());
            for ch in s.chars() {
                match ch {
                    '\u{00DF}' | '\u{1E9E}' => out.push_str("ss"),
                    _ => {
                        for lc in ch.to_lowercase() {
                            out.push(lc);
                        }
                    }
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrStrip => {
            let s = get_str();
            let res = match args.first().filter(|v| !v.is_none()) {
                Some(&chars_v) => {
                    let cs: Vec<char> = fmt::py_str(chars_v).chars().collect();
                    s.trim_matches(|c| cs.contains(&c)).to_owned()
                }
                None => s.trim().to_owned(),
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrLStrip => {
            let s = get_str();
            let res = match args.first().filter(|v| !v.is_none()) {
                Some(&chars_v) => {
                    let cs: Vec<char> = fmt::py_str(chars_v).chars().collect();
                    s.trim_start_matches(|c| cs.contains(&c)).to_owned()
                }
                None => s.trim_start().to_owned(),
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrRStrip => {
            let s = get_str();
            let res = match args.first().filter(|v| !v.is_none()) {
                Some(&chars_v) => {
                    let cs: Vec<char> = fmt::py_str(chars_v).chars().collect();
                    s.trim_end_matches(|c| cs.contains(&c)).to_owned()
                }
                None => s.trim_end().to_owned(),
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrSplit => {
            let s = get_str();
            let sep_arg = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "sep").map(|(_, v)| *v))
                .filter(|v| !v.is_none());
            let maxsplit = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "maxsplit").map(|(_, v)| *v))
                .and_then(crate::heap::as_i64)
                .unwrap_or(-1);
            let parts: Vec<String> = match sep_arg {
                Some(sep_v) => {
                    let sep = fmt::py_str(sep_v);
                    if sep.is_empty() {
                        return crate::heap::raise_msg("ValueError", "empty separator");
                    }
                    if maxsplit >= 0 {
                        s.splitn(maxsplit as usize + 1, &sep)
                            .map(str::to_owned)
                            .collect()
                    } else {
                        s.split(&sep).map(str::to_owned).collect()
                    }
                }
                None => {
                    if maxsplit < 0 {
                        s.split_whitespace().map(str::to_owned).collect()
                    } else {
                        let mut out = Vec::new();
                        let mut rest = s.trim_start();
                        for _ in 0..maxsplit {
                            if let Some(pos) = rest.find(char::is_whitespace) {
                                out.push(rest[..pos].to_owned());
                                rest = rest[pos..].trim_start();
                            } else {
                                break;
                            }
                        }
                        if !rest.is_empty() {
                            out.push(rest.to_owned());
                        }
                        out
                    }
                }
            };
            {
                let vals: Vec<PyVal> = parts.into_iter().map(crate::heap::make_str).collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinMethodKind::StrRSplit => {
            let s = get_str();
            let sep_arg = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "sep").map(|(_, v)| *v))
                .filter(|v| !v.is_none());
            let maxsplit = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "maxsplit").map(|(_, v)| *v))
                .and_then(crate::heap::as_i64)
                .unwrap_or(-1);
            let mut parts: Vec<String> = match sep_arg {
                Some(sep_v) => {
                    let sep = fmt::py_str(sep_v);
                    if sep.is_empty() {
                        return crate::heap::raise_msg("ValueError", "empty separator");
                    }
                    if maxsplit >= 0 {
                        s.rsplitn(maxsplit as usize + 1, &sep)
                            .map(str::to_owned)
                            .collect()
                    } else {
                        s.rsplit(&sep).map(str::to_owned).collect()
                    }
                }
                None => {
                    if maxsplit < 0 {
                        s.split_whitespace().rev().map(str::to_owned).collect()
                    } else {
                        let mut out = Vec::new();
                        let mut rest = s.trim_end();
                        for _ in 0..maxsplit {
                            if let Some(pos) = rest.rfind(char::is_whitespace) {
                                let ws_len = rest[pos..].chars().next().map_or(1, char::len_utf8);
                                out.push(rest[pos + ws_len..].to_owned());
                                rest = rest[..pos].trim_end();
                            } else {
                                break;
                            }
                        }
                        if !rest.is_empty() {
                            out.push(rest.to_owned());
                        }
                        out
                    }
                }
            };
            parts.reverse();
            {
                let vals: Vec<PyVal> = parts.into_iter().map(crate::heap::make_str).collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinMethodKind::StrSplitLines => {
            let s = get_str();
            let keepends = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "keepends").map(|(_, v)| *v))
                .is_some_and(ops::py_truthy);
            let mut lines: Vec<String> = Vec::new();
            let bytes = s.as_bytes();
            let mut i = 0;
            let mut start = 0;
            while i < bytes.len() {
                if bytes[i] == b'\r' {
                    let end = i;
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'\n' {
                        i += 1;
                    }
                    lines.push(if keepends {
                        s[start..i].to_owned()
                    } else {
                        s[start..end].to_owned()
                    });
                    start = i;
                } else if bytes[i] == b'\n' {
                    let end = i;
                    i += 1;
                    lines.push(if keepends {
                        s[start..i].to_owned()
                    } else {
                        s[start..end].to_owned()
                    });
                    start = i;
                } else {
                    i += 1;
                }
            }
            if start < bytes.len() {
                lines.push(s[start..].to_owned());
            }
            {
                let vals: Vec<PyVal> = lines.into_iter().map(crate::heap::make_str).collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinMethodKind::StrJoin => {
            let sep = get_pystr();
            let Some(&iter_v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "join() requires an iterable");
            };
            let items = ops::collect_iterable(iter_v);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let mut any_wtf8 = sep.is_wtf8();
            let mut parts: Vec<crate::str_storage::PyStr> = Vec::with_capacity(items.len());
            for item in items {
                let ps = item.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.clone()),
                        _ => None,
                    }))
                    .flatten()
                });
                match ps {
                    Some(p) => {
                        any_wtf8 |= p.is_wtf8();
                        parts.push(p);
                    }
                    None => {
                        return crate::heap::raise_msg(
                            "TypeError",
                            "sequence item: expected str instance",
                        );
                    }
                }
            }
            if any_wtf8 {
                let sep_u = sep.to_codepoints();
                let mut units = Vec::new();
                for (idx, p) in parts.iter().enumerate() {
                    if idx > 0 {
                        units.extend_from_slice(&sep_u);
                    }
                    units.extend(p.to_codepoints());
                }
                return crate::heap::make_pystr(crate::str_storage::PyStr::from_codepoints(units));
            }
            let total_len: usize = parts.iter().map(|p| p.as_str().len()).sum::<usize>()
                + sep
                    .as_str()
                    .len()
                    .saturating_mul(parts.len().saturating_sub(1));
            let mut out = String::with_capacity(total_len);
            for (idx, p) in parts.iter().enumerate() {
                if idx > 0 {
                    out.push_str(sep.as_str());
                }
                out.push_str(p.as_str());
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrReplace => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "replace() requires 2 args");
            }
            let s = get_str();
            let old = fmt::py_str(args[0]);
            let new = fmt::py_str(args[1]);
            let res = match args.get(2).and_then(|&v| crate::heap::as_i64(v)) {
                Some(cnt) if cnt >= 0 => s.replacen(&old, &new, cnt as usize),
                _ => s.replace(&old, &new),
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrStartsWith | BuiltinMethodKind::StrEndsWith => {
            let ps = get_pystr();
            let start = args.get(1).and_then(|&v| crate::heap::as_i64(v));
            let end = args.get(2).and_then(|&v| crate::heap::as_i64(v));
            let (lo, hi) = ps.clamp_search_bounds(start, end);
            if lo > hi {
                return PyVal::FALSE;
            }
            let slice = ps
                .slice_range(Some(lo as i64), Some(hi as i64), Some(1))
                .unwrap_or_default();
            let Some(&target) = args.first() else {
                return PyVal::FALSE;
            };
            let candidates: Vec<String> = if let Some(tid) = target.as_obj() {
                match &crate::arena::snap(tid) {
                    Some(PyObject::Tuple(elts)) => elts
                        .iter()
                        .filter_map(|&e| {
                            e.as_obj().and_then(|id| match &crate::arena::snap(id) {
                                Some(PyObject::Str(s)) => Some(s.to_owned_string()),
                                _ => None,
                            })
                        })
                        .collect(),
                    Some(PyObject::Str(s)) => vec![s.to_owned_string()],
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };
            let hay = slice.as_str();
            let matched = if kind == BuiltinMethodKind::StrStartsWith {
                candidates.iter().any(|p| hay.starts_with(p.as_str()))
            } else {
                candidates.iter().any(|p| hay.ends_with(p.as_str()))
            };
            PyVal::from_bool(matched)
        }
        BuiltinMethodKind::StrFind | BuiltinMethodKind::StrIndex => {
            let ps = get_pystr();
            let sub = args
                .first()
                .map_or_else(crate::str_storage::PyStr::empty, |&v| arg_pystr(v));
            let start = args.get(1).and_then(|&v| crate::heap::as_i64(v));
            let end = args.get(2).and_then(|&v| crate::heap::as_i64(v));
            if let Some(char_pos) = ps.find_sub(&sub, start, end) {
                crate::heap::make_int(char_pos as i64)
            } else if kind == BuiltinMethodKind::StrIndex {
                crate::heap::raise_msg("ValueError", "substring not found")
            } else {
                crate::heap::make_int(-1)
            }
        }
        BuiltinMethodKind::StrRFind | BuiltinMethodKind::StrRIndex => {
            let ps = get_pystr();
            let sub = args
                .first()
                .map_or_else(crate::str_storage::PyStr::empty, |&v| arg_pystr(v));
            let start = args.get(1).and_then(|&v| crate::heap::as_i64(v));
            let end = args.get(2).and_then(|&v| crate::heap::as_i64(v));
            if let Some(char_pos) = ps.rfind_sub(&sub, start, end) {
                crate::heap::make_int(char_pos as i64)
            } else if kind == BuiltinMethodKind::StrRIndex {
                crate::heap::raise_msg("ValueError", "substring not found")
            } else {
                crate::heap::make_int(-1)
            }
        }
        BuiltinMethodKind::StrCount => {
            let ps = get_pystr();
            let sub = args
                .first()
                .map_or_else(crate::str_storage::PyStr::empty, |&v| arg_pystr(v));
            let start = args.get(1).and_then(|&v| crate::heap::as_i64(v));
            let end = args.get(2).and_then(|&v| crate::heap::as_i64(v));
            crate::heap::make_int(ps.count_sub(&sub, start, end) as i64)
        }
        BuiltinMethodKind::StrIsDigit | BuiltinMethodKind::StrIsDecimal => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
        }
        BuiltinMethodKind::StrIsNumeric => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(char::is_numeric))
        }
        BuiltinMethodKind::StrIsAlpha => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(char::is_alphabetic))
        }
        BuiltinMethodKind::StrIsAlnum => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(char::is_alphanumeric))
        }
        BuiltinMethodKind::StrIsSpace => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(char::is_whitespace))
        }
        BuiltinMethodKind::StrIsAscii => {
            let ps = get_pystr();
            PyVal::from_bool(ps.is_ascii())
        }
        BuiltinMethodKind::StrIsIdentifier => {
            let s = get_str();
            let mut chars = s.chars();
            let ok = match chars.next() {
                Some(first) => {
                    (first == '_' || first.is_alphabetic())
                        && chars.all(|c| c == '_' || c.is_alphanumeric())
                }
                None => false,
            };
            PyVal::from_bool(ok)
        }
        BuiltinMethodKind::StrIsLower => {
            let s = get_str();
            let mut has_cased = false;
            let mut ok = true;
            for c in s.chars() {
                if c.is_uppercase() {
                    ok = false;
                    break;
                }
                if c.is_lowercase() {
                    has_cased = true;
                }
            }
            PyVal::from_bool(ok && has_cased)
        }
        BuiltinMethodKind::StrIsUpper => {
            let s = get_str();
            let mut has_cased = false;
            let mut ok = true;
            for c in s.chars() {
                if c.is_lowercase() {
                    ok = false;
                    break;
                }
                if c.is_uppercase() {
                    has_cased = true;
                }
            }
            PyVal::from_bool(ok && has_cased)
        }
        BuiltinMethodKind::StrIsTitle => {
            let s = get_str();
            let mut prev_cased = false;
            let mut has_cased = false;
            let mut ok = true;
            for c in s.chars() {
                if c.is_uppercase() {
                    if prev_cased {
                        ok = false;
                        break;
                    }
                    prev_cased = true;
                    has_cased = true;
                } else if c.is_lowercase() {
                    if !prev_cased {
                        ok = false;
                        break;
                    }
                    has_cased = true;
                } else {
                    prev_cased = false;
                }
            }
            PyVal::from_bool(ok && has_cased)
        }
        BuiltinMethodKind::StrIsPrintable => {
            let ps = get_pystr();
            if ps.is_wtf8() {
                return PyVal::FALSE;
            }
            let ok = ps
                .as_str()
                .chars()
                .all(|c| c == ' ' || (!c.is_control() && !c.is_whitespace()));
            PyVal::from_bool(ok)
        }
        BuiltinMethodKind::StrTitle => {
            let s = get_str();
            let mut out = String::with_capacity(s.len());
            let mut prev_cased = false;
            for ch in s.chars() {
                if ch.is_alphabetic() {
                    if prev_cased {
                        for lc in ch.to_lowercase() {
                            out.push(lc);
                        }
                    } else {
                        for uc in ch.to_uppercase() {
                            out.push(uc);
                        }
                    }
                    prev_cased = true;
                } else {
                    out.push(ch);
                    prev_cased = false;
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrCapitalize => {
            let s = get_str();
            let mut chars = s.chars();
            let mut out = String::with_capacity(s.len());
            if let Some(first) = chars.next() {
                for uc in first.to_uppercase() {
                    out.push(uc);
                }
                for rest in chars {
                    for lc in rest.to_lowercase() {
                        out.push(lc);
                    }
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrRemovePrefix => {
            let s = get_str();
            let pfx = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let res = s.strip_prefix(&pfx).unwrap_or(&s).to_owned();
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrRemoveSuffix => {
            let s = get_str();
            let sfx = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let res = s.strip_suffix(&sfx).unwrap_or(&s).to_owned();
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrPartition => {
            let s = get_str();
            let sep = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            if sep.is_empty() {
                return crate::heap::raise_msg("ValueError", "empty separator");
            }
            let (a, b, c) = match s.find(&sep) {
                Some(pos) => (
                    s[..pos].to_owned(),
                    sep.clone(),
                    s[pos + sep.len()..].to_owned(),
                ),
                None => (s, String::new(), String::new()),
            };
            {
                let va = crate::heap::make_str(a);
                let vb = crate::heap::make_str(b);
                let vc = crate::heap::make_str(c);
                crate::heap::alloc(PyObject::Tuple(vec![va, vb, vc]))
            }
        }
        BuiltinMethodKind::StrRPartition => {
            let s = get_str();
            let sep = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            if sep.is_empty() {
                return crate::heap::raise_msg("ValueError", "empty separator");
            }
            let (a, b, c) = match s.rfind(&sep) {
                Some(pos) => (
                    s[..pos].to_owned(),
                    sep.clone(),
                    s[pos + sep.len()..].to_owned(),
                ),
                None => (String::new(), String::new(), s),
            };
            {
                let va = crate::heap::make_str(a);
                let vb = crate::heap::make_str(b);
                let vc = crate::heap::make_str(c);
                crate::heap::alloc(PyObject::Tuple(vec![va, vb, vc]))
            }
        }
        BuiltinMethodKind::StrCenter
        | BuiltinMethodKind::StrLJust
        | BuiltinMethodKind::StrRJust => {
            let ps = get_pystr();
            let width = args
                .first()
                .and_then(|&v| crate::heap::as_i64(v))
                .unwrap_or(0)
                .max(0) as usize;
            let fill = match args.get(1) {
                Some(&fv) => {
                    let fs = fmt::py_str(fv);
                    let mut fc = fs.chars();
                    match (fc.next(), fc.next()) {
                        (Some(ch), None) => ch,
                        _ => {
                            return crate::heap::raise_msg(
                                "TypeError",
                                "The fill character must be exactly one character long",
                            );
                        }
                    }
                }
                None => ' ',
            };
            let len = ps.char_len();
            if width <= len {
                return recv;
            }
            let pad = width - len;
            let s = ps.as_str();
            let res = match kind {
                BuiltinMethodKind::StrLJust => {
                    let mut out = String::with_capacity(s.len() + pad * fill.len_utf8());
                    out.push_str(s);
                    for _ in 0..pad {
                        out.push(fill);
                    }
                    out
                }
                BuiltinMethodKind::StrRJust => {
                    let mut out = String::with_capacity(s.len() + pad * fill.len_utf8());
                    for _ in 0..pad {
                        out.push(fill);
                    }
                    out.push_str(s);
                    out
                }
                _ => {
                    // CPython center: extra pad char goes on left when width is odd and len is even.
                    let left = pad / 2 + usize::from(pad % 2 == 1 && width % 2 == 1);
                    let right = pad - left;
                    let mut out = String::with_capacity(s.len() + pad * fill.len_utf8());
                    for _ in 0..left {
                        out.push(fill);
                    }
                    out.push_str(s);
                    for _ in 0..right {
                        out.push(fill);
                    }
                    out
                }
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrZFill => {
            let ps = get_pystr();
            let width = args
                .first()
                .and_then(|&v| crate::heap::as_i64(v))
                .unwrap_or(0)
                .max(0) as usize;
            let len = ps.char_len();
            if width <= len {
                return recv;
            }
            let pad = width - len;
            let s = ps.as_str();
            let mut out = String::with_capacity(s.len() + pad);
            if let Some(rest) = s.strip_prefix('+').or_else(|| s.strip_prefix('-')) {
                out.push(s.as_bytes()[0] as char);
                for _ in 0..pad {
                    out.push('0');
                }
                out.push_str(rest);
            } else {
                for _ in 0..pad {
                    out.push('0');
                }
                out.push_str(s);
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrExpandTabs => {
            let s = get_str();
            let tabsize = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "tabsize").map(|(_, v)| *v))
                .and_then(crate::heap::as_i64)
                .unwrap_or(8);
            let mut out = String::with_capacity(s.len());
            let mut col = 0usize;
            for ch in s.chars() {
                if ch == '\t' {
                    if tabsize > 0 {
                        let ts = tabsize as usize;
                        let spaces = ts - (col % ts);
                        for _ in 0..spaces {
                            out.push(' ');
                        }
                        col += spaces;
                    }
                } else {
                    out.push(ch);
                    if ch == '\n' || ch == '\r' {
                        col = 0;
                    } else {
                        col += 1;
                    }
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrTranslate => {
            let Some(&table) = args.first() else {
                return crate::heap::raise_msg("TypeError", "translate() takes exactly 1 argument");
            };
            let cps = get_pystr().to_codepoints();
            let mut out_units: Vec<u32> = Vec::with_capacity(cps.len());
            for cp in cps {
                let kv = crate::heap::make_int(i64::from(cp));
                let mapped = ops::py_getitem(table, kv);
                if ops::has_exc() {
                    ops::clear_exc();
                    out_units.push(cp);
                    continue;
                }
                if mapped.is_none() {
                    continue; // Delete character
                }
                let replacement = if let Some(n) = crate::heap::as_i64(mapped) {
                    Some(vec![n as u32])
                } else if let Some(mid) = mapped.as_obj()
                    && let Some(PyObject::Str(ms)) = &crate::arena::snap(mid)
                {
                    Some(ms.to_codepoints())
                } else {
                    None
                };
                match replacement {
                    Some(us) => out_units.extend(us),
                    None => {
                        return crate::heap::raise_msg(
                            "TypeError",
                            "character mapping must return integer, None or str",
                        );
                    }
                }
            }
            crate::heap::make_pystr(crate::str_storage::PyStr::from_codepoints(out_units))
        }
        BuiltinMethodKind::StrFormat => {
            let tmpl = get_str();
            let formatted = simple_str_format(&tmpl, args, kw, None);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            crate::heap::make_str(formatted)
        }
        BuiltinMethodKind::StrFormatMap => {
            let tmpl = get_str();
            let Some(&mapping) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "format_map() takes exactly 1 argument",
                );
            };
            let formatted = simple_str_format(&tmpl, &[], &[], Some(mapping));
            if ops::has_exc() {
                return PyVal::NONE;
            }
            crate::heap::make_str(formatted)
        }
        BuiltinMethodKind::StrEncode => {
            let ps = get_pystr();
            let enc = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v))
                .map_or_else(|| "utf-8".to_owned(), fmt::py_str);
            let err = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
                .map_or_else(|| "strict".to_owned(), fmt::py_str);
            match crate::codecs::encode_pystr(&ps, &enc, &err) {
                Some(bs) => crate::heap::alloc(PyObject::Bytes(bs)),
                None => PyVal::NONE,
            }
        }
        _ => PyVal::NONE,
    }
}

fn simple_str_format(
    tmpl: &str,
    args: &[PyVal],
    kw: &[(String, PyVal)],
    mapping: Option<PyVal>,
) -> String {
    let mut out = String::with_capacity(tmpl.len());
    let chars: Vec<char> = tmpl.chars().collect();
    let mut i = 0usize;
    let mut auto_idx = 0usize;
    while i < chars.len() {
        if chars[i] == '{' {
            if i + 1 < chars.len() && chars[i + 1] == '{' {
                out.push('{');
                i += 2;
                continue;
            }
            // Scan balanced `{...}` supporting nested `{}` inside format_spec (e.g. `{x:>{w}}`).
            let mut depth = 1usize;
            let mut j = i + 1;
            while j < chars.len() && depth > 0 {
                if chars[j] == '{' {
                    depth += 1;
                } else if chars[j] == '}' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
            }
            if depth != 0 {
                crate::heap::raise_msg("ValueError", "Single '{' encountered in format string");
                return String::new();
            }
            let field: String = chars[i + 1..j].iter().collect();
            let (before_spec, raw_spec) = match field.split_once(':') {
                Some((n, s)) => (n, s),
                None => (field.as_str(), ""),
            };
            let (name_part, conv) = match before_spec.rsplit_once('!') {
                Some((n, c)) if matches!(c, "r" | "s" | "a") => (n, Some(c)),
                _ => (before_spec, None),
            };
            // Parse base field name plus optional `.attr` / `[index]` chain.
            let mut base_end = name_part.len();
            for (pos, ch) in name_part.char_indices() {
                if ch == '.' || ch == '[' {
                    base_end = pos;
                    break;
                }
            }
            let base_name = &name_part[..base_end];
            let mut val = if base_name.is_empty() {
                let v = args.get(auto_idx).copied().unwrap_or(PyVal::NONE);
                auto_idx += 1;
                v
            } else if let Ok(idx) = base_name.parse::<usize>() {
                args.get(idx).copied().unwrap_or(PyVal::NONE)
            } else if let Some(map_v) = mapping {
                let kv = crate::heap::make_str(base_name);
                let fetched = ops::py_getitem(map_v, kv);
                if ops::has_exc() {
                    return String::new();
                }
                fetched
            } else if let Some((_, v)) = kw.iter().find(|(k, _)| k == base_name) {
                *v
            } else {
                crate::heap::raise_msg("KeyError", format!("'{base_name}'"));
                return String::new();
            };

            // Follow `.attr` / `[key]` suffix operations.
            let mut rest = &name_part[base_end..];
            while !rest.is_empty() {
                if let Some(after_dot) = rest.strip_prefix('.') {
                    let end = after_dot.find(['.', '[']).unwrap_or(after_dot.len());
                    let attr = &after_dot[..end];
                    val = ops::py_getattr(val, attr);
                    if ops::has_exc() {
                        return String::new();
                    }
                    rest = &after_dot[end..];
                } else if let Some(after_lb) = rest.strip_prefix('[') {
                    let Some(rb) = after_lb.find(']') else {
                        break;
                    };
                    let key_s = &after_lb[..rb];
                    let kv = if let Ok(n) = key_s.parse::<i64>() {
                        crate::heap::make_int(n)
                    } else {
                        crate::heap::make_str(key_s)
                    };
                    val = ops::py_getitem(val, kv);
                    if ops::has_exc() {
                        return String::new();
                    }
                    rest = &after_lb[rb + 1..];
                } else {
                    break;
                }
            }

            // Apply `!s` / `!r` / `!a` conversion before format_spec.
            if let Some(c) = conv {
                let converted = match c {
                    "r" => fmt::py_repr(val),
                    "a" => fmt::py_ascii(val),
                    _ => fmt::py_str(val),
                };
                if ops::has_exc() {
                    return String::new();
                }
                val = crate::heap::make_str(converted);
            }

            // Recursively resolve nested `{...}` inside `raw_spec` if present.
            let spec_resolved = if raw_spec.contains('{') {
                simple_str_format(raw_spec, args, kw, mapping)
            } else {
                raw_spec.to_owned()
            };
            if ops::has_exc() {
                return String::new();
            }
            out.push_str(&fmt::apply_format_spec(val, &spec_resolved));
            i = j + 1;
            continue;
        } else if chars[i] == '}' && i + 1 < chars.len() && chars[i + 1] == '}' {
            out.push('}');
            i += 2;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}
