//! `html`, `html.entities`, and `html.parser` modules.

#[allow(unused_imports)]
use super::*;

pub(super) fn lookup_html_entity(name: &str) -> Option<&'static str> {
    let trimmed = name.trim_end_matches(';');
    match trimmed {
        "amp" | "AMP" => Some("&"),
        "lt" | "LT" => Some("<"),
        "gt" | "GT" => Some(">"),
        "quot" | "QUOT" => Some("\""),
        "apos" => Some("'"),
        "nbsp" => Some("\u{00a0}"),
        "copy" | "COPY" => Some("\u{00a9}"),
        "reg" | "REG" => Some("\u{00ae}"),
        "trade" => Some("\u{2122}"),
        "mdash" => Some("\u{2014}"),
        "ndash" => Some("\u{2013}"),
        "hellip" => Some("\u{2026}"),
        "laquo" => Some("\u{00ab}"),
        "raquo" => Some("\u{00bb}"),
        "bull" => Some("\u{2022}"),
        "middot" => Some("\u{00b7}"),
        "euro" => Some("\u{20ac}"),
        "pound" => Some("\u{00a3}"),
        "yen" => Some("\u{00a5}"),
        "cent" => Some("\u{00a2}"),
        "deg" => Some("\u{00b0}"),
        "plusmn" => Some("\u{00b1}"),
        "times" => Some("\u{00d7}"),
        "divide" => Some("\u{00f7}"),
        "lsquo" => Some("\u{2018}"),
        "rsquo" => Some("\u{2019}"),
        "ldquo" => Some("\u{201c}"),
        "rdquo" => Some("\u{201d}"),
        _ => None,
    }
}

pub(super) fn html_escape_str(s: &str, quote: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if quote => out.push_str("&quot;"),
            '\'' if quote => out.push_str("&#x27;"),
            other => out.push(other),
        }
    }
    out
}

pub(super) fn html_unescape_str(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some(semi_rel) = bytes[i + 1..].iter().position(|&b| b == b';')
            && semi_rel > 0
            && semi_rel <= 32
        {
            let entity = &s[i + 1..i + 1 + semi_rel];
            if let Some(num_part) = entity.strip_prefix('#') {
                let cp_opt = if let Some(hex) = num_part
                    .strip_prefix('x')
                    .or_else(|| num_part.strip_prefix('X'))
                {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    num_part.parse::<u32>().ok()
                };
                if let Some(cp) = cp_opt
                    && let Some(c) = char::from_u32(cp)
                {
                    out.push(c);
                    i += semi_rel + 2;
                    continue;
                }
            } else if let Some(repl) = lookup_html_entity(entity) {
                out.push_str(repl);
                i += semi_rel + 2;
                continue;
            }
        }
        if let Some(ch) = s[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

pub(crate) fn build_html_module() -> PyVal {
    let esc = make_fn("escape", |args, kw| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let quote = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "quote"))
            .is_none_or(ops::py_truthy);
        py_str_val(html_escape_str(&s, quote))
    });
    let unesc = make_fn("unescape", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(html_unescape_str(&s))
    });
    make_module(
        "html",
        vec![
            ("escape".to_owned(), esc),
            ("unescape".to_owned(), unesc),
            ("__path__".to_owned(), py_list_val(Vec::new())),
        ],
    )
}

pub(crate) fn build_html_entities_module() -> PyVal {
    let entries: &[(&str, &str, u32)] = &[
        ("amp", "&", 38),
        ("lt", "<", 60),
        ("gt", ">", 62),
        ("quot", "\"", 34),
        ("apos", "'", 39),
        ("nbsp", "\u{00a0}", 160),
        ("copy", "\u{00a9}", 169),
        ("reg", "\u{00ae}", 174),
        ("mdash", "\u{2014}", 8212),
        ("ndash", "\u{2013}", 8211),
        ("euro", "\u{20ac}", 8364),
    ];
    let mut html5 = Vec::new();
    let mut n2c = Vec::new();
    let mut c2n = Vec::new();
    for &(name, ch, cp) in entries {
        html5.push((py_str_val(format!("{name};")), py_str_val(ch)));
        n2c.push((py_str_val(name), py_int_val(i64::from(cp))));
        c2n.push((py_int_val(i64::from(cp)), py_str_val(name)));
    }
    make_module(
        "html.entities",
        vec![
            ("html5".to_owned(), py_dict_val(html5)),
            ("name2codepoint".to_owned(), py_dict_val(n2c)),
            ("codepoint2name".to_owned(), py_dict_val(c2n)),
        ],
    )
}

pub(super) struct HtmlParserState {
    pub(super) buf: String,
    pub(super) lineno: usize,
    pub(super) offset: usize,
    pub(super) convert_charrefs: bool,
    pub(super) last_starttag_text: Option<String>,
}

pub(super) fn parse_html_attrs(raw: &str, convert_charrefs: bool) -> Vec<(String, Option<String>)> {
    let mut attrs = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'/' {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
            && bytes[i] != b'>'
        {
            i += 1;
        }
        if i == name_start {
            i += 1;
            continue;
        }
        let name = raw[name_start..i].to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let val = if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let vs = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                let s = raw[vs..i].to_owned();
                if i < bytes.len() {
                    i += 1;
                }
                s
            } else {
                let vs = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                    i += 1;
                }
                raw[vs..i].to_owned()
            };
            let decoded = if convert_charrefs {
                html_unescape_str(&val)
            } else {
                val
            };
            attrs.push((name, Some(decoded)));
        } else {
            attrs.push((name, None));
        }
    }
    attrs
}

pub(super) fn html_parser_ensure_state(
    self_v: PyVal,
    convert_charrefs: bool,
) -> Arc<Mutex<HtmlParserState>> {
    let existing = ops::py_getattr(self_v, "_html_state");
    if !ops::has_exc()
        && let Some(st) = extract_payload::<Arc<Mutex<HtmlParserState>>>(existing)
    {
        return Arc::clone(&st);
    }
    if ops::has_exc() {
        ops::clear_exc();
    }
    let st = Arc::new(Mutex::new(HtmlParserState {
        buf: String::new(),
        lineno: 1,
        offset: 0,
        convert_charrefs,
        last_starttag_text: None,
    }));
    let holder = make_native_obj_with("_HtmlParserState", Vec::new(), Arc::clone(&st));
    ops::py_setattr(self_v, "_html_state", holder);
    st
}

pub(super) fn html_call_cb(self_v: PyVal, method: &str, args: &[PyVal]) {
    let m = ops::py_getattr(self_v, method);
    if !ops::has_exc() {
        let _ = ops::call_value(m, args, &[]);
    } else {
        ops::clear_exc();
    }
}

pub(super) fn html_parser_process(
    self_v: PyVal,
    st_arc: &Arc<Mutex<HtmlParserState>>,
    end_of_input: bool,
) {
    let (data, convert_charrefs) = {
        let Ok(mut st) = st_arc.lock() else {
            return;
        };
        let d = std::mem::take(&mut st.buf);
        (d, st.convert_charrefs)
    };
    let bytes = data.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if ops::has_exc() {
            return;
        }
        if bytes[i] == b'<' {
            let rest = &data[i..];
            if let Some(after_open) = rest.strip_prefix("<!--") {
                if let Some(end_rel) = after_open.find("-->") {
                    let comment = &after_open[..end_rel];
                    html_call_cb(self_v, "handle_comment", &[py_str_val(comment)]);
                    i += 4 + end_rel + 3;
                    continue;
                } else if !end_of_input {
                    if let Ok(mut st) = st_arc.lock() {
                        st.buf = rest.to_owned();
                    }
                    return;
                }
            } else if rest.starts_with("<!") {
                if let Some(gt) = rest.find('>') {
                    let decl = &rest[2..gt];
                    html_call_cb(self_v, "handle_decl", &[py_str_val(decl)]);
                    i += gt + 1;
                    continue;
                } else if !end_of_input {
                    if let Ok(mut st) = st_arc.lock() {
                        st.buf = rest.to_owned();
                    }
                    return;
                }
            } else if rest.starts_with("<?") {
                if let Some(gt) = rest.find('>') {
                    let pi = &rest[2..gt];
                    html_call_cb(self_v, "handle_pi", &[py_str_val(pi)]);
                    i += gt + 1;
                    continue;
                }
            } else if rest.starts_with("</") {
                if let Some(gt) = rest.find('>') {
                    let tag = rest[2..gt].trim().to_ascii_lowercase();
                    html_call_cb(self_v, "handle_endtag", &[py_str_val(tag)]);
                    i += gt + 1;
                    continue;
                } else if !end_of_input {
                    if let Ok(mut st) = st_arc.lock() {
                        st.buf = rest.to_owned();
                    }
                    return;
                }
            } else if let Some(gt) = rest.find('>') {
                let raw_tag = &rest[..=gt];
                let inner = rest[1..gt].trim();
                let self_closing = inner.ends_with('/');
                let inner_clean = inner.trim_end_matches('/').trim();
                let (tag_raw, attr_raw) = match inner_clean.find(|c: char| c.is_ascii_whitespace())
                {
                    Some(sp) => (&inner_clean[..sp], &inner_clean[sp..]),
                    None => (inner_clean, ""),
                };
                if !tag_raw.is_empty() && tag_raw.as_bytes()[0].is_ascii_alphabetic() {
                    let tag = tag_raw.to_ascii_lowercase();
                    let attrs = parse_html_attrs(attr_raw, convert_charrefs);
                    let py_attrs = py_list_val(
                        attrs
                            .into_iter()
                            .map(|(k, v)| {
                                py_tuple_val(vec![py_str_val(k), v.map_or(PyVal::NONE, py_str_val)])
                            })
                            .collect(),
                    );
                    if let Ok(mut st) = st_arc.lock() {
                        st.last_starttag_text = Some(raw_tag.to_owned());
                    }
                    if self_closing {
                        html_call_cb(self_v, "handle_startendtag", &[py_str_val(tag), py_attrs]);
                    } else {
                        html_call_cb(self_v, "handle_starttag", &[py_str_val(tag), py_attrs]);
                    }
                    i += gt + 1;
                    continue;
                }
            } else if !end_of_input {
                if let Ok(mut st) = st_arc.lock() {
                    st.buf = rest.to_owned();
                }
                return;
            }
        }
        let next_lt = data[i + 1..]
            .find('<')
            .map_or(bytes.len(), |rel| i + 1 + rel);
        let text = &data[i..next_lt];
        let payload = if convert_charrefs {
            html_unescape_str(text)
        } else {
            text.to_owned()
        };
        if !payload.is_empty() {
            html_call_cb(self_v, "handle_data", &[py_str_val(payload)]);
        }
        if let Ok(mut st) = st_arc.lock() {
            let nl = text.bytes().filter(|&b| b == b'\n').count();
            st.lineno += nl;
            if let Some(last_nl) = text.rfind('\n') {
                st.offset = text.len() - last_nl - 1;
            } else {
                st.offset += text.len();
            }
        }
        i = next_lt;
    }
}

pub(crate) fn build_html_parser_module() -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

    let init_fn = make_method_desc(
        "__init__",
        Arc::new(|self_v, _args, kw| {
            let convert = kw_get(kw, "convert_charrefs").is_none_or(ops::py_truthy);
            let _ = html_parser_ensure_state(self_v, convert);
            PyVal::NONE
        }),
    );
    let reset_fn = make_method_desc(
        "reset",
        Arc::new(|self_v, _, _| {
            let st_arc = html_parser_ensure_state(self_v, true);
            if let Ok(mut st) = st_arc.lock() {
                st.buf.clear();
                st.lineno = 1;
                st.offset = 0;
                st.last_starttag_text = None;
            }
            PyVal::NONE
        }),
    );
    let feed_fn = make_method_desc(
        "feed",
        Arc::new(|self_v, args, _| {
            let chunk = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let st_arc = html_parser_ensure_state(self_v, true);
            if let Ok(mut st) = st_arc.lock() {
                st.buf.push_str(&chunk);
            }
            html_parser_process(self_v, &st_arc, false);
            PyVal::NONE
        }),
    );
    let close_fn = make_method_desc(
        "close",
        Arc::new(|self_v, _, _| {
            let st_arc = html_parser_ensure_state(self_v, true);
            html_parser_process(self_v, &st_arc, true);
            PyVal::NONE
        }),
    );
    let getpos_fn = make_method_desc(
        "getpos",
        Arc::new(|self_v, _, _| {
            let st_arc = html_parser_ensure_state(self_v, true);
            let (l, o) = st_arc
                .lock()
                .ok()
                .map_or((1, 0), |st| (st.lineno, st.offset));
            py_tuple_val(vec![py_int_val(l as i64), py_int_val(o as i64)])
        }),
    );
    let get_starttag_text_fn = make_method_desc(
        "get_starttag_text",
        Arc::new(|self_v, _, _| {
            let st_arc = html_parser_ensure_state(self_v, true);
            st_arc
                .lock()
                .ok()
                .and_then(|st| st.last_starttag_text.clone())
                .map_or(PyVal::NONE, py_str_val)
        }),
    );
    let noop = |name: &'static str| make_method_desc(name, Arc::new(|_, _, _| PyVal::NONE));

    let cls_dict = py_dict_val(vec![
        (py_str_val("__init__"), init_fn),
        (py_str_val("reset"), reset_fn),
        (py_str_val("feed"), feed_fn),
        (py_str_val("close"), close_fn),
        (py_str_val("getpos"), getpos_fn),
        (py_str_val("get_starttag_text"), get_starttag_text_fn),
        (py_str_val("handle_starttag"), noop("handle_starttag")),
        (py_str_val("handle_endtag"), noop("handle_endtag")),
        (py_str_val("handle_startendtag"), noop("handle_startendtag")),
        (py_str_val("handle_data"), noop("handle_data")),
        (py_str_val("handle_comment"), noop("handle_comment")),
        (py_str_val("handle_decl"), noop("handle_decl")),
        (py_str_val("handle_pi"), noop("handle_pi")),
        (py_str_val("handle_entityref"), noop("handle_entityref")),
        (py_str_val("handle_charref"), noop("handle_charref")),
    ]);
    let html_parser_cls =
        pyc_rt::object_model::build_class("HTMLParser", &[obj_cls], cls_dict, &[]);
    make_module(
        "html.parser",
        vec![("HTMLParser".to_owned(), html_parser_cls)],
    )
}

// =========================================================================
// `xml`, `xml.etree`, `xml.etree.ElementTree`
// =========================================================================
