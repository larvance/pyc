//! Pattern cache, input decoding, template expansion, and `Match` objects.

#[allow(unused_imports)]
use super::*;

#[derive(Hash, PartialEq, Eq)]
pub(super) struct CacheKey {
    pub(super) is_bytes: bool,
    pub(super) data: Vec<u8>,
    pub(super) flags: i64,
}

pub(super) fn regex_cache() -> &'static Mutex<HashMap<CacheKey, Arc<CompiledRegex>>> {
    static CACHE: OnceLock<Mutex<HashMap<CacheKey, Arc<CompiledRegex>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn compile_cached(
    is_bytes: bool,
    raw_str: String,
    raw_bytes: Vec<u8>,
    flags: i64,
) -> Result<Arc<CompiledRegex>, RegexError> {
    let key_bytes = if is_bytes {
        raw_bytes.clone()
    } else {
        raw_str.as_bytes().to_vec()
    };
    let key = CacheKey {
        is_bytes,
        data: key_bytes,
        flags,
    };
    if let Ok(cache) = regex_cache().lock()
        && let Some(hit) = cache.get(&key)
    {
        return Ok(Arc::clone(hit));
    }
    let rx = CompiledRegex::compile(is_bytes, raw_str, raw_bytes, flags)?;
    if let Ok(mut cache) = regex_cache().lock() {
        if cache.len() >= MAX_CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(key, Arc::clone(&rx));
    }
    Ok(rx)
}

// =========================================================================
// Text Buffer Abstraction (`str` or `bytes` with exact indexing)
// =========================================================================

#[derive(Clone)]
pub(super) enum InputText {
    Str { orig: String, units: Vec<u32> },
    Bytes { orig: Vec<u8>, units: Vec<u32> },
}

impl InputText {
    pub(super) fn from_pyval(val: PyVal, expect_bytes: bool) -> Result<Self, String> {
        if expect_bytes {
            if let Some(b) = as_bytes_exact(val) {
                let units = b.iter().map(|&x| u32::from(x)).collect();
                Ok(Self::Bytes { orig: b, units })
            } else {
                Err("cannot use a bytes pattern on a string-like object".to_owned())
            }
        } else if let Some(s) = as_str_exact(val) {
            let units = s.chars().map(|c| c as u32).collect();
            Ok(Self::Str { orig: s, units })
        } else if as_bytes_exact(val).is_some() {
            Err("cannot use a string pattern on a bytes-like object".to_owned())
        } else {
            Err("expected string or bytes-like object".to_owned())
        }
    }

    pub(super) fn units(&self) -> &[u32] {
        match self {
            Self::Str { units, .. } | Self::Bytes { units, .. } => units,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.units().len()
    }

    pub(super) fn slice_pyval(&self, start: usize, end: usize) -> PyVal {
        match self {
            Self::Str { units, .. } => {
                let s: String = units[start..end]
                    .iter()
                    .filter_map(|&u| char::from_u32(u))
                    .collect();
                py_str_val(s)
            }
            Self::Bytes { orig, .. } => py_bytes_val(orig[start..end].to_vec()),
        }
    }

    pub(super) fn empty_pyval(&self) -> PyVal {
        match self {
            Self::Str { .. } => py_str_val(String::new()),
            Self::Bytes { .. } => py_bytes_val(Vec::new()),
        }
    }

    pub(super) fn orig_pyval(&self) -> PyVal {
        match self {
            Self::Str { orig, .. } => py_str_val(orig.clone()),
            Self::Bytes { orig, .. } => py_bytes_val(orig.clone()),
        }
    }
}

pub(super) fn clamp_pos_endpos(
    len: usize,
    pos_v: Option<PyVal>,
    endpos_v: Option<PyVal>,
) -> (usize, usize) {
    let pos = pos_v
        .and_then(as_i64)
        .map_or(0usize, |p| p.clamp(0, len as i64) as usize);
    let endpos = endpos_v
        .and_then(as_i64)
        .map_or(len, |e| e.clamp(0, len as i64) as usize);
    (pos, endpos)
}

// =========================================================================
// Replacement Template Expander (`expand`, `sub`, `subn`)
// =========================================================================

pub(super) fn expand_template(
    rx: &CompiledRegex,
    text: &InputText,
    m: &MatchData,
    tmpl_val: PyVal,
) -> Result<Vec<u32>, RegexError> {
    let tmpl_units: Vec<u32> = if rx.is_bytes {
        match as_bytes_exact(tmpl_val) {
            Some(b) => b.into_iter().map(u32::from).collect(),
            None => return Err(RegexError::plain("expected bytes replacement template")),
        }
    } else {
        match as_str_exact(tmpl_val) {
            Some(s) => s.chars().map(|c| c as u32).collect(),
            None => return Err(RegexError::plain("expected str replacement template")),
        }
    };

    let mut out = Vec::with_capacity(tmpl_units.len());
    let units = text.units();
    let mut i = 0usize;
    while i < tmpl_units.len() {
        let u = tmpl_units[i];
        if u != b'\\' as u32 {
            out.push(u);
            i += 1;
            continue;
        }
        let esc_pos = i;
        i += 1;
        if i >= tmpl_units.len() {
            return Err(RegexError::at("bad escape (end of pattern)", esc_pos));
        }
        let c = tmpl_units[i];
        i += 1;
        match c {
            x if x == b'a' as u32 => out.push(0x07),
            x if x == b'b' as u32 => out.push(0x08),
            x if x == b'f' as u32 => out.push(0x0C),
            x if x == b'n' as u32 => out.push(b'\n' as u32),
            x if x == b'r' as u32 => out.push(b'\r' as u32),
            x if x == b't' as u32 => out.push(b'\t' as u32),
            x if x == b'v' as u32 => out.push(0x0B),
            x if x == b'\\' as u32 => out.push(b'\\' as u32),
            x if x == b'g' as u32 => {
                if tmpl_units.get(i) != Some(&(b'<' as u32)) {
                    return Err(RegexError::at("missing <", i));
                }
                i += 1;
                let mut name = String::new();
                let mut closed = false;
                while i < tmpl_units.len() {
                    let ch = tmpl_units[i];
                    i += 1;
                    if ch == b'>' as u32 {
                        closed = true;
                        break;
                    }
                    if let Some(cc) = char::from_u32(ch) {
                        name.push(cc);
                    }
                }
                if !closed {
                    return Err(RegexError::at("unterminated group name", esc_pos));
                }
                if name.is_empty() {
                    return Err(RegexError::at("missing group name", esc_pos));
                }
                let gidx = if let Ok(n) = name.parse::<usize>() {
                    if n > rx.num_groups {
                        return Err(RegexError::at(
                            format!("invalid group reference {n}"),
                            esc_pos,
                        ));
                    }
                    n
                } else if let Some(&(_, idx)) = rx.named_groups.iter().find(|(n, _)| n == &name) {
                    idx
                } else {
                    return Err(RegexError::at(
                        format!("unknown group name '{name}'"),
                        esc_pos,
                    ));
                };
                if let Some((a, b)) = m.groups.get(gidx).copied().flatten() {
                    out.extend_from_slice(&units[a..b]);
                }
            }
            x if x == b'0' as u32 => {
                let mut v = 0u32;
                for _ in 0..2 {
                    if let Some(&d) = tmpl_units.get(i)
                        && d >= b'0' as u32
                        && d <= b'7' as u32
                    {
                        i += 1;
                        v = (v << 3) | (d - b'0' as u32);
                    } else {
                        break;
                    }
                }
                out.push(v);
            }
            x if x >= b'1' as u32 && x <= b'9' as u32 => {
                // 3-digit octal escape vs 1- or 2-digit group backreference.
                if let (Some(&d2), Some(&d3)) = (tmpl_units.get(i), tmpl_units.get(i + 1))
                    && x <= b'7' as u32
                    && d2 >= b'0' as u32
                    && d2 <= b'7' as u32
                    && d3 >= b'0' as u32
                    && d3 <= b'7' as u32
                {
                    let oct =
                        ((x - b'0' as u32) << 6) | ((d2 - b'0' as u32) << 3) | (d3 - b'0' as u32);
                    if oct > 0o377 {
                        return Err(RegexError::at(
                            "octal escape value outside of range 0-0o377",
                            esc_pos,
                        ));
                    }
                    i += 2;
                    out.push(oct);
                    continue;
                }
                let mut g = (x - b'0' as u32) as usize;
                if let Some(&d2) = tmpl_units.get(i)
                    && d2 >= b'0' as u32
                    && d2 <= b'9' as u32
                {
                    let cand = g * 10 + (d2 - b'0' as u32) as usize;
                    if cand <= rx.num_groups {
                        i += 1;
                        g = cand;
                    }
                }
                if g > rx.num_groups {
                    return Err(RegexError::at(
                        format!("invalid group reference {g}"),
                        esc_pos,
                    ));
                }
                if let Some((a, b)) = m.groups.get(g).copied().flatten() {
                    out.extend_from_slice(&units[a..b]);
                }
            }
            other => {
                if other < 128 && (other as u8).is_ascii_alphabetic() {
                    return Err(RegexError::at(
                        format!("bad escape \\{}", other as u8 as char),
                        esc_pos,
                    ));
                }
                out.push(other);
            }
        }
    }
    Ok(out)
}

pub(super) fn units_to_pyval(units: &[u32], is_bytes: bool) -> PyVal {
    if is_bytes {
        py_bytes_val(units.iter().map(|&u| u as u8).collect())
    } else {
        let s: String = units.iter().filter_map(|&u| char::from_u32(u)).collect();
        py_str_val(s)
    }
}

// =========================================================================
// Python `Match` & `Pattern` Object Builders
// =========================================================================

pub(super) fn make_match_obj(
    rx: Arc<CompiledRegex>,
    pat_obj: PyVal,
    text: Arc<InputText>,
    pos: usize,
    endpos: usize,
    m: MatchData,
) -> PyVal {
    let m_arc = Arc::new(m);
    pin(pat_obj);

    let r1 = Arc::clone(&rx);
    let t1 = Arc::clone(&text);
    let m1 = Arc::clone(&m_arc);
    let group_fn = make_fn("group", move |args, _| {
        let get_one = |k: PyVal| -> Result<PyVal, String> {
            let idx = r1.resolve_group_key(k)?;
            Ok(match m1.groups.get(idx).copied().flatten() {
                Some((a, b)) => t1.slice_pyval(a, b),
                None => PyVal::NONE,
            })
        };
        if args.is_empty() {
            match m1.groups.first().copied().flatten() {
                Some((a, b)) => t1.slice_pyval(a, b),
                None => PyVal::NONE,
            }
        } else if args.len() == 1 {
            match get_one(args[0]) {
                Ok(v) => v,
                Err(msg) => raise_exc("IndexError", msg),
            }
        } else {
            let mut out = Vec::with_capacity(args.len());
            for &a in args {
                match get_one(a) {
                    Ok(v) => out.push(v),
                    Err(msg) => return raise_exc("IndexError", msg),
                }
            }
            py_tuple_val(out)
        }
    });

    let r_gi = Arc::clone(&rx);
    let t_gi = Arc::clone(&text);
    let m_gi = Arc::clone(&m_arc);
    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(&key) = args.first() else {
            return raise_exc("TypeError", "missing group index");
        };
        let idx = match r_gi.resolve_group_key(key) {
            Ok(i) => i,
            Err(msg) => return raise_exc("IndexError", msg),
        };
        match m_gi.groups.get(idx).copied().flatten() {
            Some((a, b)) => t_gi.slice_pyval(a, b),
            None => PyVal::NONE,
        }
    });

    let t2 = Arc::clone(&text);
    let m2 = Arc::clone(&m_arc);
    let groups_fn = make_fn("groups", move |args, kw| {
        let default = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "default"))
            .unwrap_or(PyVal::NONE);
        let items: Vec<PyVal> = m2
            .groups
            .iter()
            .skip(1)
            .map(|opt| match opt {
                Some((a, b)) => t2.slice_pyval(*a, *b),
                None => default,
            })
            .collect();
        py_tuple_val(items)
    });

    let r3 = Arc::clone(&rx);
    let t3 = Arc::clone(&text);
    let m3 = Arc::clone(&m_arc);
    let groupdict_fn = make_fn("groupdict", move |args, kw| {
        let default = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "default"))
            .unwrap_or(PyVal::NONE);
        let pairs: Vec<(PyVal, PyVal)> = r3
            .named_groups
            .iter()
            .map(|(name, idx)| {
                let val = match m3.groups.get(*idx).copied().flatten() {
                    Some((a, b)) => t3.slice_pyval(a, b),
                    None => default,
                };
                (py_str_val(name.clone()), val)
            })
            .collect();
        py_dict_val(pairs)
    });

    let r4 = Arc::clone(&rx);
    let m4 = Arc::clone(&m_arc);
    let start_fn = make_fn("start", move |args, _| {
        let idx = match args.first() {
            Some(&k) => match r4.resolve_group_key(k) {
                Ok(i) => i,
                Err(msg) => return raise_exc("IndexError", msg),
            },
            None => 0,
        };
        py_int_val(
            m4.groups
                .get(idx)
                .copied()
                .flatten()
                .map_or(-1, |(a, _)| a as i64),
        )
    });

    let r5 = Arc::clone(&rx);
    let m5 = Arc::clone(&m_arc);
    let end_fn = make_fn("end", move |args, _| {
        let idx = match args.first() {
            Some(&k) => match r5.resolve_group_key(k) {
                Ok(i) => i,
                Err(msg) => return raise_exc("IndexError", msg),
            },
            None => 0,
        };
        py_int_val(
            m5.groups
                .get(idx)
                .copied()
                .flatten()
                .map_or(-1, |(_, b)| b as i64),
        )
    });

    let r6 = Arc::clone(&rx);
    let m6 = Arc::clone(&m_arc);
    let span_fn = make_fn("span", move |args, _| {
        let idx = match args.first() {
            Some(&k) => match r6.resolve_group_key(k) {
                Ok(i) => i,
                Err(msg) => return raise_exc("IndexError", msg),
            },
            None => 0,
        };
        let (a, b) = m6
            .groups
            .get(idx)
            .copied()
            .flatten()
            .map_or((-1i64, -1i64), |(s, e)| (s as i64, e as i64));
        py_tuple_val(vec![py_int_val(a), py_int_val(b)])
    });

    let r7 = Arc::clone(&rx);
    let t7 = Arc::clone(&text);
    let m7 = Arc::clone(&m_arc);
    let expand_fn = make_fn("expand", move |args, _| {
        let Some(&tmpl) = args.first() else {
            return raise_exc("TypeError", "expand() missing required argument 'template'");
        };
        match expand_template(&r7, &t7, &m7, tmpl) {
            Ok(out) => units_to_pyval(&out, r7.is_bytes),
            Err(e) => raise_pattern_error(&e, Some(tmpl), None),
        }
    });

    let bool_fn = make_fn("__bool__", |_, _| PyVal::TRUE);

    let lastindex_val = match m_arc.lastindex {
        Some(li) => py_int_val(li as i64),
        None => PyVal::NONE,
    };
    let lastgroup_val = match m_arc.lastindex.and_then(|li| rx.group_name_for_index(li)) {
        Some(name) => py_str_val(name),
        None => PyVal::NONE,
    };

    make_native_obj(
        "Match",
        vec![
            ("group".to_owned(), group_fn),
            ("__getitem__".to_owned(), getitem_fn),
            ("groups".to_owned(), groups_fn),
            ("groupdict".to_owned(), groupdict_fn),
            ("start".to_owned(), start_fn),
            ("end".to_owned(), end_fn),
            ("span".to_owned(), span_fn),
            ("expand".to_owned(), expand_fn),
            ("__bool__".to_owned(), bool_fn),
            ("pos".to_owned(), py_int_val(pos as i64)),
            ("endpos".to_owned(), py_int_val(endpos as i64)),
            ("lastindex".to_owned(), lastindex_val),
            ("lastgroup".to_owned(), lastgroup_val),
            ("re".to_owned(), pat_obj),
            ("string".to_owned(), text.orig_pyval()),
        ],
    )
}

pub(super) fn is_callable(v: PyVal) -> bool {
    let Some(id) = v.as_obj() else {
        return false;
    };
    pyc_rt::arena::with_obj(id, |o| {
        matches!(
            o,
            PyObject::Func(_)
                | PyObject::BuiltinFn(_)
                | PyObject::NativeFn { .. }
                | PyObject::BoundMethod { .. }
                | PyObject::Class(_)
        ) || matches!(o, PyObject::NativeObj { attrs, .. } if attrs.iter().any(|(k, _)| k == "__call__"))
            || matches!(o, PyObject::Instance(inst) if pyc_rt::heap::class_lookup_arena(inst.class, "__call__").is_some())
    })
    .unwrap_or(false)
}
