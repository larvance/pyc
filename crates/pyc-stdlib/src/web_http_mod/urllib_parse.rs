//! `urllib` package and `urllib.parse`.

#[allow(unused_imports)]
use super::*;

pub(crate) fn build_urllib_pkg_module() -> PyVal {
    make_module(
        "urllib",
        vec![("__path__".to_owned(), py_list_val(Vec::new()))],
    )
}

#[derive(Clone, Debug)]
pub(super) struct ParsedUrl {
    pub(super) scheme: String,
    pub(super) netloc: String,
    pub(super) path: String,
    pub(super) params: String,
    pub(super) query: String,
    pub(super) fragment: String,
}

pub(super) fn split_url_parts(
    url: &str,
    default_scheme: &str,
    allow_fragments: bool,
    parse_params: bool,
) -> ParsedUrl {
    let mut rest = url;
    let mut scheme = default_scheme.to_ascii_lowercase();
    if let Some(colon) = rest.find(':') {
        let cand = &rest[..colon];
        if !cand.is_empty()
            && cand.as_bytes()[0].is_ascii_alphabetic()
            && cand
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        {
            scheme = cand.to_ascii_lowercase();
            rest = &rest[colon + 1..];
        }
    }
    let mut fragment = String::new();
    if allow_fragments && let Some((before, frag)) = rest.split_once('#') {
        fragment = frag.to_owned();
        rest = before;
    }
    let mut query = String::new();
    if let Some((before, q)) = rest.split_once('?') {
        query = q.to_owned();
        rest = before;
    }
    let mut netloc = String::new();
    if let Some(after_slashes) = rest.strip_prefix("//") {
        let end = after_slashes.find('/').unwrap_or(after_slashes.len());
        netloc = after_slashes[..end].to_owned();
        rest = &after_slashes[end..];
    }
    let mut params = String::new();
    let path = if parse_params && let Some((p, prm)) = rest.split_once(';') {
        params = prm.to_owned();
        p.to_owned()
    } else {
        rest.to_owned()
    };
    ParsedUrl {
        scheme,
        netloc,
        path,
        params,
        query,
        fragment,
    }
}

pub(super) fn netloc_components(
    netloc: &str,
) -> (Option<String>, Option<String>, Option<String>, Option<i64>) {
    let (userinfo, hostport) = match netloc.rsplit_once('@') {
        Some((u, h)) => (Some(u), h),
        None => (None, netloc),
    };
    let (username, password) = match userinfo {
        Some(u) => match u.split_once(':') {
            Some((usr, pwd)) => (Some(usr.to_owned()), Some(pwd.to_owned())),
            None => (Some(u.to_owned()), None),
        },
        None => (None, None),
    };
    if hostport.is_empty() {
        return (username, password, None, None);
    }
    if hostport.starts_with('[')
        && let Some(end) = hostport.find(']')
    {
        let h = hostport[1..end].to_ascii_lowercase();
        let port = hostport[end + 1..]
            .strip_prefix(':')
            .and_then(|p| p.parse::<i64>().ok());
        return (username, password, Some(h), port);
    }
    if let Some((h, p_str)) = hostport.rsplit_once(':')
        && !h.contains(':')
    {
        let port = p_str.parse::<i64>().ok();
        let host = if h.is_empty() {
            None
        } else {
            Some(h.to_ascii_lowercase())
        };
        return (username, password, host, port);
    }
    (
        username,
        password,
        Some(hostport.to_ascii_lowercase()),
        None,
    )
}

pub(super) fn unparse_url_parts(u: &ParsedUrl, include_params: bool) -> String {
    let mut out = String::new();
    if !u.scheme.is_empty() {
        out.push_str(&u.scheme);
        out.push(':');
    }
    if !u.netloc.is_empty()
        || (!u.scheme.is_empty() && u.path.starts_with('/') && u.scheme == "file")
    {
        out.push_str("//");
        out.push_str(&u.netloc);
    }
    out.push_str(&u.path);
    if include_params && !u.params.is_empty() {
        out.push(';');
        out.push_str(&u.params);
    }
    if !u.query.is_empty() {
        out.push('?');
        out.push_str(&u.query);
    }
    if !u.fragment.is_empty() {
        out.push('#');
        out.push_str(&u.fragment);
    }
    out
}

pub(super) fn make_parse_result(u: ParsedUrl, is_split: bool) -> PyVal {
    let (user, pass, host, port) = netloc_components(&u.netloc);
    let url_full = unparse_url_parts(&u, !is_split);
    let fields: Vec<PyVal> = if is_split {
        vec![
            py_str_val(u.scheme.clone()),
            py_str_val(u.netloc.clone()),
            py_str_val(u.path.clone()),
            py_str_val(u.query.clone()),
            py_str_val(u.fragment.clone()),
        ]
    } else {
        vec![
            py_str_val(u.scheme.clone()),
            py_str_val(u.netloc.clone()),
            py_str_val(u.path.clone()),
            py_str_val(u.params.clone()),
            py_str_val(u.query.clone()),
            py_str_val(u.fragment.clone()),
        ]
    };
    let fields_keep: Vec<KeepVal> = fields.iter().map(|&v| KeepVal::new(v)).collect();
    let len = fields.len();
    let fk1 = fields_keep.clone();
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(idx) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "indices must be integers");
        };
        let r = if idx < 0 { len as i64 + idx } else { idx };
        if r >= 0 && (r as usize) < len {
            fk1[r as usize].val()
        } else {
            raise_exc("IndexError", "tuple index out of range")
        }
    });
    let fk2 = fields_keep.clone();
    let iter_fn = make_fn("__iter__", move |_, _| {
        let vs: Vec<PyVal> = fk2.iter().map(KeepVal::val).collect();
        ops::py_get_iter(py_tuple_val(vs))
    });
    let fk3 = fields_keep;
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        let mine: Vec<PyVal> = fk3.iter().map(KeepVal::val).collect();
        let theirs = collect_seq(other);
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        if mine.len() != theirs.len() {
            return PyVal::FALSE;
        }
        PyVal::from_bool(
            mine.iter()
                .zip(theirs.iter())
                .all(|(&a, &b)| ops::py_eq(a, b)),
        )
    });
    let url_for_geturl = url_full.clone();
    let repr_s = if is_split {
        format!(
            "SplitResult(scheme='{}', netloc='{}', path='{}', query='{}', fragment='{}')",
            u.scheme, u.netloc, u.path, u.query, u.fragment
        )
    } else {
        format!(
            "ParseResult(scheme='{}', netloc='{}', path='{}', params='{}', query='{}', fragment='{}')",
            u.scheme, u.netloc, u.path, u.params, u.query, u.fragment
        )
    };
    let mut attrs = vec![
        ("scheme".to_owned(), py_str_val(u.scheme)),
        ("netloc".to_owned(), py_str_val(u.netloc)),
        ("path".to_owned(), py_str_val(u.path)),
        ("query".to_owned(), py_str_val(u.query)),
        ("fragment".to_owned(), py_str_val(u.fragment)),
        ("username".to_owned(), user.map_or(PyVal::NONE, py_str_val)),
        ("password".to_owned(), pass.map_or(PyVal::NONE, py_str_val)),
        ("hostname".to_owned(), host.map_or(PyVal::NONE, py_str_val)),
        ("port".to_owned(), port.map_or(PyVal::NONE, py_int_val)),
        (
            "geturl".to_owned(),
            make_fn("geturl", move |_, _| py_str_val(url_for_geturl.clone())),
        ),
        ("__getitem__".to_owned(), getitem),
        (
            "__len__".to_owned(),
            make_fn("__len__", move |_, _| py_int_val(len as i64)),
        ),
        ("__iter__".to_owned(), iter_fn),
        ("__eq__".to_owned(), eq_fn),
        (
            "__repr__".to_owned(),
            make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
        ),
    ];
    if !is_split {
        attrs.push(("params".to_owned(), py_str_val(u.params)));
    }
    make_native_obj(
        if is_split {
            "SplitResult"
        } else {
            "ParseResult"
        },
        attrs,
    )
}

pub(super) fn percent_quote_bytes(data: &[u8], safe: &[u8], plus_for_space: bool) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(data.len());
    for &b in data {
        let is_unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~');
        if is_unreserved || safe.contains(&b) {
            out.push(b as char);
        } else if plus_for_space && b == b' ' {
            out.push('+');
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

pub(super) fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub(super) fn percent_unquote_to_bytes(s: &str, plus_as_space: bool) -> Vec<u8> {
    let raw = s.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%'
            && i + 2 < raw.len()
            && let (Some(hi), Some(lo)) = (hex_val(raw[i + 1]), hex_val(raw[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        if plus_as_space && raw[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(raw[i]);
        }
        i += 1;
    }
    out
}

pub(super) fn normalize_url_path(path: &str) -> String {
    let leading_slash = path.starts_with('/');
    let trailing_slash = path.ends_with('/')
        || path.ends_with("/.")
        || path.ends_with("/..")
        || path == "."
        || path == "..";
    let mut segs: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                let _ = segs.pop();
            }
            other => segs.push(other),
        }
    }
    let mut res = String::new();
    if leading_slash {
        res.push('/');
    }
    res.push_str(&segs.join("/"));
    if trailing_slash && !res.ends_with('/') {
        res.push('/');
    }
    res
}

pub(super) fn rfc3986_urljoin(base: &str, url: &str) -> String {
    if url.is_empty() {
        return base.to_owned();
    }
    if base.is_empty() {
        return url.to_owned();
    }
    let b = split_url_parts(base, "", true, true);
    let r = split_url_parts(url, "", true, true);
    if !r.scheme.is_empty() && r.scheme != b.scheme {
        return url.to_owned();
    }
    let scheme = if r.scheme.is_empty() {
        b.scheme
    } else {
        r.scheme
    };
    if !r.netloc.is_empty() {
        return unparse_url_parts(
            &ParsedUrl {
                scheme,
                netloc: r.netloc,
                path: normalize_url_path(&r.path),
                params: r.params,
                query: r.query,
                fragment: r.fragment,
            },
            true,
        );
    }
    let (path, params, query) = if r.path.is_empty() && r.params.is_empty() {
        if r.query.is_empty() {
            (b.path, b.params, b.query)
        } else {
            (b.path, b.params, r.query)
        }
    } else if r.path.starts_with('/') {
        (normalize_url_path(&r.path), r.params, r.query)
    } else {
        let base_dir = match b.path.rfind('/') {
            Some(idx) => &b.path[..=idx],
            None => "/",
        };
        let merged = format!("{base_dir}{}", r.path);
        (normalize_url_path(&merged), r.params, r.query)
    };
    unparse_url_parts(
        &ParsedUrl {
            scheme,
            netloc: b.netloc,
            path,
            params,
            query,
            fragment: r.fragment,
        },
        true,
    )
}

pub(crate) fn build_urllib_parse_module() -> PyVal {
    let urlparse_fn = make_fn("urlparse", |args, kw| {
        let url = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let scheme = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "scheme"))
            .map_or_else(String::new, fmt::py_str);
        let allow_frag = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "allow_fragments"))
            .is_none_or(ops::py_truthy);
        make_parse_result(split_url_parts(&url, &scheme, allow_frag, true), false)
    });

    let urlsplit_fn = make_fn("urlsplit", |args, kw| {
        let url = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let scheme = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "scheme"))
            .map_or_else(String::new, fmt::py_str);
        let allow_frag = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "allow_fragments"))
            .is_none_or(ops::py_truthy);
        make_parse_result(split_url_parts(&url, &scheme, allow_frag, false), true)
    });

    let urlunparse_fn = make_fn("urlunparse", |args, _| {
        let Some(&comp) = args.first() else {
            return raise_exc("TypeError", "urlunparse requires a 6-item sequence");
        };
        let items = collect_seq(comp);
        if items.len() != 6 {
            return raise_exc("ValueError", "urlunparse requires 6 components");
        }
        let u = ParsedUrl {
            scheme: fmt::py_str(items[0]),
            netloc: fmt::py_str(items[1]),
            path: fmt::py_str(items[2]),
            params: fmt::py_str(items[3]),
            query: fmt::py_str(items[4]),
            fragment: fmt::py_str(items[5]),
        };
        py_str_val(unparse_url_parts(&u, true))
    });

    let urlunsplit_fn = make_fn("urlunsplit", |args, _| {
        let Some(&comp) = args.first() else {
            return raise_exc("TypeError", "urlunsplit requires a 5-item sequence");
        };
        let items = collect_seq(comp);
        if items.len() != 5 {
            return raise_exc("ValueError", "urlunsplit requires 5 components");
        }
        let u = ParsedUrl {
            scheme: fmt::py_str(items[0]),
            netloc: fmt::py_str(items[1]),
            path: fmt::py_str(items[2]),
            params: String::new(),
            query: fmt::py_str(items[3]),
            fragment: fmt::py_str(items[4]),
        };
        py_str_val(unparse_url_parts(&u, false))
    });

    let urljoin_fn = make_fn("urljoin", |args, _| {
        let base = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let url = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(rfc3986_urljoin(&base, &url))
    });

    let urldefrag_fn = make_fn("urldefrag", |args, _| {
        let url = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let (u, f) = match url.split_once('#') {
            Some((a, b)) => (a.to_owned(), b.to_owned()),
            None => (url, String::new()),
        };
        py_tuple_val(vec![py_str_val(u), py_str_val(f)])
    });

    let quote_fn = make_fn("quote", |args, kw| {
        let Some(&v) = args.first() else {
            return py_str_val("");
        };
        let bytes = as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes());
        let safe = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "safe"))
            .map_or_else(|| "/".to_owned(), fmt::py_str);
        py_str_val(percent_quote_bytes(&bytes, safe.as_bytes(), false))
    });

    let quote_plus_fn = make_fn("quote_plus", |args, kw| {
        let Some(&v) = args.first() else {
            return py_str_val("");
        };
        let bytes = as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes());
        let safe = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "safe"))
            .map_or_else(String::new, fmt::py_str);
        py_str_val(percent_quote_bytes(&bytes, safe.as_bytes(), true))
    });

    let unquote_fn = make_fn("unquote", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let bs = percent_unquote_to_bytes(&s, false);
        py_str_val(String::from_utf8_lossy(&bs).into_owned())
    });

    let unquote_plus_fn = make_fn("unquote_plus", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let bs = percent_unquote_to_bytes(&s, true);
        py_str_val(String::from_utf8_lossy(&bs).into_owned())
    });

    let quote_from_bytes_fn = make_fn("quote_from_bytes", |args, kw| {
        let bytes = args
            .first()
            .and_then(|&v| as_bytes_exact(v))
            .unwrap_or_default();
        let safe = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "safe"))
            .map_or_else(|| "/".to_owned(), fmt::py_str);
        py_str_val(percent_quote_bytes(&bytes, safe.as_bytes(), false))
    });

    let unquote_to_bytes_fn = make_fn("unquote_to_bytes", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| {
            as_bytes_exact(v)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_else(|| fmt::py_str(v))
        });
        py_bytes_val(percent_unquote_to_bytes(&s, false))
    });

    let urlencode_fn = make_fn("urlencode", |args, kw| {
        let Some(&query) = args.first() else {
            return py_str_val("");
        };
        let doseq = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "doseq"))
            .is_some_and(ops::py_truthy);
        let safe = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "safe"))
            .map_or_else(String::new, fmt::py_str);
        let raw_pairs: Vec<(PyVal, PyVal)> = if let Some(id) = query.as_obj()
            && let Some(ps) = pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Dict(d) => Some(d.pairs_vec()),
                _ => None,
            })
            .flatten()
        {
            ps
        } else {
            collect_seq(query)
                .into_iter()
                .filter_map(|p| {
                    let kv = collect_seq(p);
                    if kv.len() == 2 {
                        Some((kv[0], kv[1]))
                    } else {
                        None
                    }
                })
                .collect()
        };
        let mut encoded = Vec::new();
        for (k, v) in raw_pairs {
            let ks = percent_quote_bytes(fmt::py_str(k).as_bytes(), safe.as_bytes(), true);
            let is_seq = doseq
                && v.as_obj().is_some_and(|id| {
                    pyc_rt::arena::with_obj(id, |o| {
                        matches!(o, PyObject::List(_) | PyObject::Tuple(_))
                    })
                    .unwrap_or(false)
                });
            if is_seq {
                for item in collect_seq(v) {
                    let vs =
                        percent_quote_bytes(fmt::py_str(item).as_bytes(), safe.as_bytes(), true);
                    encoded.push(format!("{ks}={vs}"));
                }
            } else {
                let vs = percent_quote_bytes(fmt::py_str(v).as_bytes(), safe.as_bytes(), true);
                encoded.push(format!("{ks}={vs}"));
            }
        }
        py_str_val(encoded.join("&"))
    });

    let parse_qsl_fn = make_fn("parse_qsl", |args, kw| {
        let qs = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let keep_blank = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "keep_blank_values"))
            .is_some_and(ops::py_truthy);
        let mut out = Vec::new();
        for part in qs.split('&') {
            if part.is_empty() {
                continue;
            }
            let (k_raw, v_raw, has_eq) = match part.split_once('=') {
                Some((k, v)) => (k, v, true),
                None => (part, "", false),
            };
            if !has_eq && !keep_blank {
                continue;
            }
            if v_raw.is_empty() && !keep_blank {
                continue;
            }
            let k = String::from_utf8_lossy(&percent_unquote_to_bytes(k_raw, true)).into_owned();
            let v = String::from_utf8_lossy(&percent_unquote_to_bytes(v_raw, true)).into_owned();
            out.push(py_tuple_val(vec![py_str_val(k), py_str_val(v)]));
        }
        py_list_val(out)
    });

    let parse_qs_fn = make_fn("parse_qs", |args, kw| {
        let qs = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let keep_blank = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "keep_blank_values"))
            .is_some_and(ops::py_truthy);
        let mut map: Vec<(String, Vec<String>)> = Vec::new();
        for part in qs.split('&') {
            if part.is_empty() {
                continue;
            }
            let (k_raw, v_raw, has_eq) = match part.split_once('=') {
                Some((k, v)) => (k, v, true),
                None => (part, "", false),
            };
            if (!has_eq || v_raw.is_empty()) && !keep_blank {
                continue;
            }
            let k = String::from_utf8_lossy(&percent_unquote_to_bytes(k_raw, true)).into_owned();
            let v = String::from_utf8_lossy(&percent_unquote_to_bytes(v_raw, true)).into_owned();
            if let Some((_, list)) = map.iter_mut().find(|(ek, _)| ek == &k) {
                list.push(v);
            } else {
                map.push((k, vec![v]));
            }
        }
        let pairs: Vec<(PyVal, PyVal)> = map
            .into_iter()
            .map(|(k, vs)| {
                (
                    py_str_val(k),
                    py_list_val(vs.into_iter().map(py_str_val).collect()),
                )
            })
            .collect();
        py_dict_val(pairs)
    });

    make_module(
        "urllib.parse",
        vec![
            ("urlparse".to_owned(), urlparse_fn),
            ("urlsplit".to_owned(), urlsplit_fn),
            ("urlunparse".to_owned(), urlunparse_fn),
            ("urlunsplit".to_owned(), urlunsplit_fn),
            ("urljoin".to_owned(), urljoin_fn),
            ("urldefrag".to_owned(), urldefrag_fn),
            ("quote".to_owned(), quote_fn),
            ("quote_plus".to_owned(), quote_plus_fn),
            ("unquote".to_owned(), unquote_fn),
            ("unquote_plus".to_owned(), unquote_plus_fn),
            ("quote_from_bytes".to_owned(), quote_from_bytes_fn),
            ("unquote_to_bytes".to_owned(), unquote_to_bytes_fn),
            ("urlencode".to_owned(), urlencode_fn),
            ("parse_qs".to_owned(), parse_qs_fn),
            ("parse_qsl".to_owned(), parse_qsl_fn),
        ],
    )
}
