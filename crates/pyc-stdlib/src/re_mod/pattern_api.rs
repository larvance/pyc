//! `Pattern` methods, `re` module builder, and helper entrypoints.

#[allow(unused_imports)]
use super::*;

pub(super) fn do_sub(
    rx: &Arc<CompiledRegex>,
    pat_obj: PyVal,
    repl: PyVal,
    text: Arc<InputText>,
    count: usize,
) -> Result<(PyVal, usize), ()> {
    let callable = is_callable(repl);
    let units = text.units();
    let endpos = units.len();
    let mut out_units: Vec<u32> = Vec::with_capacity(units.len());
    let mut last = 0usize;
    let mut pos = 0usize;
    let mut n_subs = 0usize;

    while pos <= endpos {
        if count > 0 && n_subs >= count {
            break;
        }
        let Some(m) = rx.exec_search(units, pos, endpos) else {
            break;
        };
        let (ms, me) = m.groups[0].unwrap_or((pos, pos));
        out_units.extend_from_slice(&units[last..ms]);

        if callable {
            let m_obj = make_match_obj(Arc::clone(rx), pat_obj, Arc::clone(&text), 0, endpos, m);
            let res = ops::call_value(repl, &[m_obj], &[]);
            if ops::has_exc() {
                return Err(());
            }
            if rx.is_bytes {
                match as_bytes_exact(res) {
                    Some(b) => out_units.extend(b.into_iter().map(u32::from)),
                    None => {
                        let _ = raise_exc("TypeError", "replacement callable must return bytes");
                        return Err(());
                    }
                }
            } else {
                match as_str_exact(res) {
                    Some(s) => out_units.extend(s.chars().map(|c| c as u32)),
                    None => {
                        let _ = raise_exc("TypeError", "replacement callable must return str");
                        return Err(());
                    }
                }
            }
        } else {
            match expand_template(rx, &text, &m, repl) {
                Ok(rep) => out_units.extend_from_slice(&rep),
                Err(e) => {
                    let _ = raise_pattern_error(&e, Some(repl), None);
                    return Err(());
                }
            }
        }

        n_subs += 1;
        last = me;
        pos = if me == ms { me + 1 } else { me };
    }
    out_units.extend_from_slice(&units[last..]);
    Ok((units_to_pyval(&out_units, rx.is_bytes), n_subs))
}

pub(super) fn make_pattern_obj(rx: Arc<CompiledRegex>) -> PyVal {
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let r1 = Arc::clone(&rx);
    let sr1 = Arc::clone(&self_ref);
    let search_fn = make_fn("search", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "search() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r1.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let (pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        match r1.exec_search(text.units(), pos, endpos) {
            Some(m) => {
                let pat_obj = sr1.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
                make_match_obj(Arc::clone(&r1), pat_obj, text, pos, endpos, m)
            }
            None => PyVal::NONE,
        }
    });

    let r2 = Arc::clone(&rx);
    let sr2 = Arc::clone(&self_ref);
    let match_fn = make_fn("match", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "match() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r2.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let (pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        match r2.exec_match(text.units(), pos, endpos, false) {
            Some(m) => {
                let pat_obj = sr2.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
                make_match_obj(Arc::clone(&r2), pat_obj, text, pos, endpos, m)
            }
            None => PyVal::NONE,
        }
    });

    let r3 = Arc::clone(&rx);
    let sr3 = Arc::clone(&self_ref);
    let fullmatch_fn = make_fn("fullmatch", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc(
                "TypeError",
                "fullmatch() missing required argument 'string'",
            );
        };
        let text = match InputText::from_pyval(str_v, r3.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let (pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        match r3.exec_match(text.units(), pos, endpos, true) {
            Some(m) => {
                let pat_obj = sr3.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
                make_match_obj(Arc::clone(&r3), pat_obj, text, pos, endpos, m)
            }
            None => PyVal::NONE,
        }
    });

    let r4 = Arc::clone(&rx);
    let findall_fn = make_fn("findall", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "findall() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r4.is_bytes) {
            Ok(t) => t,
            Err(e) => return raise_exc("TypeError", e),
        };
        let (mut pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        let units = text.units();
        let mut out = Vec::new();
        while pos <= endpos {
            let Some(m) = r4.exec_search(units, pos, endpos) else {
                break;
            };
            let (ms, me) = m.groups[0].unwrap_or((pos, pos));
            if r4.num_groups == 0 {
                out.push(text.slice_pyval(ms, me));
            } else if r4.num_groups == 1 {
                let v = match m.groups[1] {
                    Some((a, b)) => text.slice_pyval(a, b),
                    None => text.empty_pyval(),
                };
                out.push(v);
            } else {
                let tup: Vec<PyVal> = m
                    .groups
                    .iter()
                    .skip(1)
                    .map(|opt| match opt {
                        Some((a, b)) => text.slice_pyval(*a, *b),
                        None => text.empty_pyval(),
                    })
                    .collect();
                out.push(py_tuple_val(tup));
            }
            pos = if me == ms { me + 1 } else { me };
        }
        py_list_val(out)
    });

    let r5 = Arc::clone(&rx);
    let sr5 = Arc::clone(&self_ref);
    let finditer_fn = make_fn("finditer", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "finditer() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r5.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let (mut pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        let pat_obj = sr5.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        let units = text.units();
        let mut out = Vec::new();
        while pos <= endpos {
            let Some(m) = r5.exec_search(units, pos, endpos) else {
                break;
            };
            let (ms, me) = m.groups[0].unwrap_or((pos, pos));
            out.push(make_match_obj(
                Arc::clone(&r5),
                pat_obj,
                Arc::clone(&text),
                0,
                endpos,
                m,
            ));
            pos = if me == ms { me + 1 } else { me };
        }
        ops::py_get_iter(py_list_val(out))
    });

    let r6 = Arc::clone(&rx);
    let sr6 = Arc::clone(&self_ref);
    let sub_fn = make_fn("sub", move |args, kw| {
        let Some(repl) = args.first().copied().or_else(|| kw_get(kw, "repl")) else {
            return raise_exc("TypeError", "sub() missing required argument 'repl'");
        };
        let Some(str_v) = args.get(1).copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "sub() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r6.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let count = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let pat_obj = sr6.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        match do_sub(&r6, pat_obj, repl, text, count) {
            Ok((res, _)) => res,
            Err(()) => PyVal::NONE,
        }
    });

    let r7 = Arc::clone(&rx);
    let sr7 = Arc::clone(&self_ref);
    let subn_fn = make_fn("subn", move |args, kw| {
        let Some(repl) = args.first().copied().or_else(|| kw_get(kw, "repl")) else {
            return raise_exc("TypeError", "subn() missing required argument 'repl'");
        };
        let Some(str_v) = args.get(1).copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "subn() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r7.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let count = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let pat_obj = sr7.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        match do_sub(&r7, pat_obj, repl, text, count) {
            Ok((res, n)) => py_tuple_val(vec![res, py_int_val(n as i64)]),
            Err(()) => PyVal::NONE,
        }
    });

    let r8 = Arc::clone(&rx);
    let split_fn = make_fn("split", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "split() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r8.is_bytes) {
            Ok(t) => t,
            Err(e) => return raise_exc("TypeError", e),
        };
        let maxsplit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "maxsplit"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let units = text.units();
        let endpos = units.len();
        let mut out = Vec::new();
        let mut last = 0usize;
        let mut pos = 0usize;
        let mut splits = 0usize;
        while pos <= endpos {
            if maxsplit > 0 && splits >= maxsplit {
                break;
            }
            let Some(m) = r8.exec_search(units, pos, endpos) else {
                break;
            };
            let (ms, me) = m.groups[0].unwrap_or((pos, pos));
            out.push(text.slice_pyval(last, ms));
            for opt in m.groups.iter().skip(1) {
                match opt {
                    Some((a, b)) => out.push(text.slice_pyval(*a, *b)),
                    None => out.push(PyVal::NONE),
                }
            }
            splits += 1;
            last = me;
            pos = if me == ms { me + 1 } else { me };
        }
        out.push(text.slice_pyval(last, endpos));
        py_list_val(out)
    });

    let pat_val = if rx.is_bytes {
        py_bytes_val(rx.raw_bytes.clone())
    } else {
        py_str_val(rx.raw_str.clone())
    };
    let groupindex_pairs: Vec<(PyVal, PyVal)> = rx
        .named_groups
        .iter()
        .map(|(k, v)| (py_str_val(k.clone()), py_int_val(*v as i64)))
        .collect();
    let groupindex = py_dict_val(groupindex_pairs);

    let obj = make_native_obj_with(
        "Pattern",
        vec![
            ("pattern".to_owned(), pat_val),
            ("flags".to_owned(), py_int_val(rx.flags)),
            ("groups".to_owned(), py_int_val(rx.num_groups as i64)),
            ("groupindex".to_owned(), groupindex),
            ("search".to_owned(), search_fn),
            ("match".to_owned(), match_fn),
            ("fullmatch".to_owned(), fullmatch_fn),
            ("findall".to_owned(), findall_fn),
            ("finditer".to_owned(), finditer_fn),
            ("sub".to_owned(), sub_fn),
            ("subn".to_owned(), subn_fn),
            ("split".to_owned(), split_fn),
        ],
        PatternHandle,
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

pub(super) fn compile_from_arg(pat_v: PyVal, flags: i64) -> PyVal {
    if extract_payload::<PatternHandle>(pat_v).is_some() {
        if flags != 0 {
            return raise_exc(
                "ValueError",
                "cannot process flags argument with a compiled pattern",
            );
        }
        return pat_v;
    }
    if let Some(s) = as_str_exact(pat_v) {
        let units: Vec<u32> = s.chars().map(|c| c as u32).collect();
        match compile_cached(false, s, Vec::new(), flags) {
            Ok(rx) => make_pattern_obj(rx),
            Err(e) => {
                if e.pos.is_none()
                    && (e.msg.contains("cannot use LOCALE") || e.msg.contains("ASCII and UNICODE"))
                {
                    raise_exc("ValueError", e.msg)
                } else {
                    raise_pattern_error(&e, Some(pat_v), Some(&units))
                }
            }
        }
    } else if let Some(b) = as_bytes_exact(pat_v) {
        let units: Vec<u32> = b.iter().map(|&x| u32::from(x)).collect();
        match compile_cached(true, String::new(), b, flags) {
            Ok(rx) => make_pattern_obj(rx),
            Err(e) => {
                if e.pos.is_none() && e.msg.contains("cannot use UNICODE") {
                    raise_exc("ValueError", e.msg)
                } else {
                    raise_pattern_error(&e, Some(pat_v), Some(&units))
                }
            }
        }
    } else {
        raise_exc(
            "TypeError",
            "first argument must be string or compiled pattern",
        )
    }
}

pub(super) fn is_escape_special(b: u8) -> bool {
    matches!(
        b,
        b'\t'
            | b'\n'
            | 0x0B
            | 0x0C
            | b'\r'
            | b' '
            | b'#'
            | b'$'
            | b'&'
            | b'('
            | b')'
            | b'*'
            | b'+'
            | b'-'
            | b'.'
            | b'?'
            | b'['
            | b'\\'
            | b']'
            | b'^'
            | b'{'
            | b'|'
            | b'}'
            | b'~'
    )
}

// =========================================================================
// Public Module Builder (`re` / `_sre`)
// =========================================================================

pub(crate) fn build_re_module(name: &str) -> PyVal {
    let err_cls = ensure_pattern_error_cls();

    let compile_fn = make_fn("compile", |args, kw| {
        let Some(&pat) = args.first() else {
            return raise_exc("TypeError", "compile() missing pattern");
        };
        let flags = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "flags"))
            .and_then(as_i64)
            .unwrap_or(0);
        compile_from_arg(pat, flags)
    });

    let fwd = |method: &'static str| {
        make_fn(method, move |args, kw| {
            if args.len() < 2 {
                return raise_exc("TypeError", format!("{method}() missing arguments"));
            }
            let flags = args
                .get(2)
                .copied()
                .or_else(|| kw_get(kw, "flags"))
                .and_then(as_i64)
                .unwrap_or(0);
            let p = compile_from_arg(args[0], flags);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let m = ops::py_getattr(p, method);
            ops::call_value(m, &[args[1]], &[])
        })
    };

    let sub_fn = make_fn("sub", |args, kw| {
        if args.len() < 3 {
            return raise_exc("TypeError", "sub() requires pattern, repl, string");
        }
        let flags = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "flags"))
            .and_then(as_i64)
            .unwrap_or(0);
        let p = compile_from_arg(args[0], flags);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let m = ops::py_getattr(p, "sub");
        let count = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], args[2], count], &[])
    });

    let subn_fn = make_fn("subn", |args, kw| {
        if args.len() < 3 {
            return raise_exc("TypeError", "subn() requires pattern, repl, string");
        }
        let flags = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "flags"))
            .and_then(as_i64)
            .unwrap_or(0);
        let p = compile_from_arg(args[0], flags);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let m = ops::py_getattr(p, "subn");
        let count = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], args[2], count], &[])
    });

    let split_fn = make_fn("split", |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "split() requires pattern and string");
        }
        let flags = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "flags"))
            .and_then(as_i64)
            .unwrap_or(0);
        let p = compile_from_arg(args[0], flags);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let m = ops::py_getattr(p, "split");
        let maxsplit = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "maxsplit"))
            .unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], maxsplit], &[])
    });

    let escape_fn = make_fn("escape", |args, _| {
        let Some(&arg) = args.first() else {
            return raise_exc(
                "TypeError",
                "escape() missing 1 required positional argument",
            );
        };
        if let Some(b) = as_bytes_exact(arg) {
            let mut out = Vec::with_capacity(b.len());
            for byte in b {
                if is_escape_special(byte) {
                    out.push(b'\\');
                }
                out.push(byte);
            }
            return py_bytes_val(out);
        }
        let s = as_str_exact(arg).unwrap_or_else(|| fmt::py_str(arg));
        let mut out = String::with_capacity(s.len());
        for c in s.chars() {
            if c.is_ascii() && is_escape_special(c as u8) {
                out.push('\\');
            }
            out.push(c);
        }
        py_str_val(out)
    });

    let purge_fn = make_fn("purge", |_, _| {
        if let Ok(mut cache) = regex_cache().lock() {
            cache.clear();
        }
        PyVal::NONE
    });

    let regex_flag_obj = make_native_obj(
        "RegexFlag",
        vec![
            ("NOFLAG".to_owned(), py_int_val(FLAG_NOFLAG)),
            ("ASCII".to_owned(), py_int_val(FLAG_ASCII)),
            ("A".to_owned(), py_int_val(FLAG_ASCII)),
            ("IGNORECASE".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("I".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("LOCALE".to_owned(), py_int_val(FLAG_LOCALE)),
            ("L".to_owned(), py_int_val(FLAG_LOCALE)),
            ("MULTILINE".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("M".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("DOTALL".to_owned(), py_int_val(FLAG_DOTALL)),
            ("S".to_owned(), py_int_val(FLAG_DOTALL)),
            ("UNICODE".to_owned(), py_int_val(FLAG_UNICODE)),
            ("U".to_owned(), py_int_val(FLAG_UNICODE)),
            ("VERBOSE".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("X".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("DEBUG".to_owned(), py_int_val(FLAG_DEBUG)),
        ],
    );

    make_module(
        name,
        vec![
            ("compile".to_owned(), compile_fn),
            ("search".to_owned(), fwd("search")),
            ("match".to_owned(), fwd("match")),
            ("fullmatch".to_owned(), fwd("fullmatch")),
            ("findall".to_owned(), fwd("findall")),
            ("finditer".to_owned(), fwd("finditer")),
            ("sub".to_owned(), sub_fn),
            ("subn".to_owned(), subn_fn),
            ("split".to_owned(), split_fn),
            ("escape".to_owned(), escape_fn),
            ("purge".to_owned(), purge_fn),
            ("error".to_owned(), err_cls),
            ("PatternError".to_owned(), err_cls),
            ("RegexFlag".to_owned(), regex_flag_obj),
            ("NOFLAG".to_owned(), py_int_val(FLAG_NOFLAG)),
            ("ASCII".to_owned(), py_int_val(FLAG_ASCII)),
            ("A".to_owned(), py_int_val(FLAG_ASCII)),
            ("IGNORECASE".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("I".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("LOCALE".to_owned(), py_int_val(FLAG_LOCALE)),
            ("L".to_owned(), py_int_val(FLAG_LOCALE)),
            ("MULTILINE".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("M".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("DOTALL".to_owned(), py_int_val(FLAG_DOTALL)),
            ("S".to_owned(), py_int_val(FLAG_DOTALL)),
            ("UNICODE".to_owned(), py_int_val(FLAG_UNICODE)),
            ("U".to_owned(), py_int_val(FLAG_UNICODE)),
            ("VERBOSE".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("X".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("DEBUG".to_owned(), py_int_val(FLAG_DEBUG)),
        ],
    )
}

/// Internal helper for `warnings.filterwarnings` (matches pattern at start of `text`, like `re.match`).
pub(crate) fn regex_match_prefix(pat: &str, text: &str, icase: bool) -> bool {
    if pat.is_empty() {
        return true;
    }
    let flags = if icase { FLAG_IGNORECASE } else { 0 };
    let Ok(rx) = compile_cached(false, pat.to_owned(), Vec::new(), flags) else {
        return false;
    };
    let units: Vec<u32> = text.chars().map(|c| c as u32).collect();
    rx.exec_match(&units, 0, units.len(), false).is_some()
}
