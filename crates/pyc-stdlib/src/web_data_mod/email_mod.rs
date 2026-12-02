//! `email`, `email.message`, `email.parser`, `email.policy`, and `email.utils`.

#[allow(unused_imports)]
use super::*;

#[derive(Clone)]
pub(super) struct EmailMsgData {
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: String,
    pub(super) parts: Vec<Arc<Mutex<EmailMsgData>>>,
}

pub(super) type EmailNode = Arc<Mutex<EmailMsgData>>;

pub(super) fn decode_quoted_printable(input: &str) -> Vec<u8> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'=' {
            if i + 2 < bytes.len() && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                i += 3;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
                continue;
            }
            if i + 2 < bytes.len() {
                let h1 = (bytes[i + 1] as char).to_digit(16);
                let h2 = (bytes[i + 2] as char).to_digit(16);
                if let (Some(a), Some(b)) = (h1, h2) {
                    out.push(((a << 4) | b) as u8);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

pub(super) fn email_extract_param(header_val: &str, param: &str) -> Option<String> {
    for seg in header_val.split(';').skip(1) {
        if let Some((k, v)) = seg.split_once('=')
            && k.trim().eq_ignore_ascii_case(param)
        {
            return Some(v.trim().trim_matches('"').trim_matches('\'').to_owned());
        }
    }
    None
}

pub(super) fn parse_email_raw(raw: &str, headersonly: bool, unfold_headers: bool) -> EmailNode {
    let sep = if raw.contains("\r\n\r\n") {
        "\r\n\r\n"
    } else {
        "\n\n"
    };
    let line_ending = if raw.contains("\r\n") { "\r\n" } else { "\n" };
    let (hdr_part, body_part) = match raw.split_once(sep) {
        Some((h, b)) => (h, b),
        None => (raw, ""),
    };
    let mut headers: Vec<(String, String)> = Vec::new();
    for line in hdr_part.split(line_ending) {
        if (line.starts_with(' ') || line.starts_with('\t')) && !headers.is_empty() {
            if let Some(last) = headers.last_mut() {
                if unfold_headers {
                    last.1.push(' ');
                    last.1.push_str(line.trim());
                } else {
                    last.1.push_str(line_ending);
                    last.1.push_str(line);
                }
            }
        } else if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }

    if headersonly {
        return Arc::new(Mutex::new(EmailMsgData {
            headers,
            body: body_part.to_owned(),
            parts: Vec::new(),
        }));
    }

    let norm_body = body_part.replace("\r\n", "\n");
    let ct = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| v.clone());
    let mut parts = Vec::new();
    let mut final_body = norm_body.clone();
    if let Some(ref ct_val) = ct
        && ct_val.trim().to_ascii_lowercase().starts_with("multipart/")
        && let Some(boundary) = email_extract_param(ct_val, "boundary")
    {
        let delim = format!("--{boundary}");
        let end_delim = format!("--{boundary}--");
        let segments: Vec<&str> = norm_body.split(&delim).collect();
        if segments.len() > 1 {
            final_body.clear();
            for seg in segments.into_iter().skip(1) {
                if seg.starts_with("--") || seg.trim() == end_delim {
                    break;
                }
                let trimmed = seg.strip_prefix('\n').unwrap_or(seg);
                let trimmed = trimmed.strip_suffix('\n').unwrap_or(trimmed);
                parts.push(parse_email_raw(trimmed, false, unfold_headers));
            }
        }
    }
    Arc::new(Mutex::new(EmailMsgData {
        headers,
        body: final_body,
        parts,
    }))
}

pub(super) fn email_decode_payload_bytes(g: &EmailMsgData) -> Vec<u8> {
    let cte = g
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-transfer-encoding"))
        .map(|(_, v)| v.trim().to_ascii_lowercase())
        .unwrap_or_default();
    match cte.as_str() {
        "base64" => {
            let compact: String = g
                .body
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            b64_dec(compact.as_bytes()).unwrap_or_else(|_| g.body.as_bytes().to_vec())
        }
        "quoted-printable" => decode_quoted_printable(&g.body),
        _ => g.body.as_bytes().to_vec(),
    }
}

pub(super) fn make_email_msg_obj(node: EmailNode) -> PyVal {
    let n1 = Arc::clone(&node);
    let getitem = make_fn("__getitem__", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        n1.lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                    .map(|(_, v)| py_str_val(v.clone()))
            })
            .unwrap_or(PyVal::NONE)
    });

    let n2 = Arc::clone(&node);
    let setitem = make_fn("__setitem__", move |args, _| {
        if args.len() >= 2
            && let Ok(mut g) = n2.lock()
        {
            g.headers.push((fmt::py_str(args[0]), fmt::py_str(args[1])));
        }
        PyVal::NONE
    });

    let n3 = Arc::clone(&node);
    let contains = make_fn("__contains__", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let has = n3
            .lock()
            .ok()
            .is_some_and(|g| g.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case(&key)));
        PyVal::from_bool(has)
    });

    let n4 = Arc::clone(&node);
    let get_fn = make_fn("get", move |args, kw| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        n4.lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                    .map(|(_, v)| py_str_val(v.clone()))
            })
            .unwrap_or(default)
    });

    let n5 = Arc::clone(&node);
    let get_all = make_fn("get_all", move |args, kw| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        let vals: Vec<PyVal> = n5
            .lock()
            .ok()
            .map(|g| {
                g.headers
                    .iter()
                    .filter(|(k, _)| k.eq_ignore_ascii_case(&key))
                    .map(|(_, v)| py_str_val(v.clone()))
                    .collect()
            })
            .unwrap_or_default();
        if vals.is_empty() {
            default
        } else {
            py_list_val(vals)
        }
    });

    let n6 = Arc::clone(&node);
    let items_fn = make_fn("items", move |_, _| {
        let ps = n6
            .lock()
            .ok()
            .map(|g| {
                g.headers
                    .iter()
                    .map(|(k, v)| py_tuple_val(vec![py_str_val(k.clone()), py_str_val(v.clone())]))
                    .collect()
            })
            .unwrap_or_default();
        py_list_val(ps)
    });

    let n7 = Arc::clone(&node);
    let is_mp = make_fn("is_multipart", move |_, _| {
        let b = n7.lock().ok().is_some_and(|g| {
            !g.parts.is_empty()
                || g.headers.iter().any(|(k, v)| {
                    k.eq_ignore_ascii_case("content-type")
                        && v.trim().to_ascii_lowercase().starts_with("multipart/")
                })
        });
        PyVal::from_bool(b)
    });

    let n8 = Arc::clone(&node);
    let get_ct = make_fn("get_content_type", move |_, _| {
        let ct = n8
            .lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    .map(|(_, v)| {
                        v.split(';')
                            .next()
                            .unwrap_or("text/plain")
                            .trim()
                            .to_ascii_lowercase()
                    })
            })
            .unwrap_or_else(|| "text/plain".to_owned());
        py_str_val(ct)
    });

    let n9 = Arc::clone(&node);
    let get_maintype = make_fn("get_content_maintype", move |_, _| {
        let ct = n9
            .lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    .map(|(_, v)| {
                        v.split(';')
                            .next()
                            .unwrap_or("text/plain")
                            .trim()
                            .to_ascii_lowercase()
                    })
            })
            .unwrap_or_else(|| "text/plain".to_owned());
        py_str_val(ct.split('/').next().unwrap_or("text"))
    });

    let n10 = Arc::clone(&node);
    let get_subtype = make_fn("get_content_subtype", move |_, _| {
        let ct = n10
            .lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    .map(|(_, v)| {
                        v.split(';')
                            .next()
                            .unwrap_or("text/plain")
                            .trim()
                            .to_ascii_lowercase()
                    })
            })
            .unwrap_or_else(|| "text/plain".to_owned());
        py_str_val(ct.split('/').nth(1).unwrap_or("plain"))
    });

    let n11 = Arc::clone(&node);
    let get_charset = make_fn("get_content_charset", move |args, kw| {
        let default = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        n11.lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    .and_then(|(_, v)| email_extract_param(v, "charset"))
                    .map(|c| py_str_val(c.to_ascii_lowercase()))
            })
            .unwrap_or(default)
    });

    let n12 = Arc::clone(&node);
    let get_payload = make_fn("get_payload", move |args, kw| {
        let idx = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "i"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) });
        let decode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "decode"))
            .is_some_and(ops::py_truthy);
        let Ok(g) = n12.lock() else {
            return PyVal::NONE;
        };
        if !g.parts.is_empty() {
            if decode {
                return PyVal::NONE;
            }
            if let Some(i) = idx {
                let r = if i < 0 { g.parts.len() as i64 + i } else { i };
                if r >= 0 && (r as usize) < g.parts.len() {
                    return make_email_msg_obj(Arc::clone(&g.parts[r as usize]));
                }
                return raise_exc("IndexError", "list index out of range");
            }
            return py_list_val(g.parts.iter().cloned().map(make_email_msg_obj).collect());
        }
        if decode {
            py_bytes_val(email_decode_payload_bytes(&g))
        } else {
            py_str_val(g.body.clone())
        }
    });

    let n13 = Arc::clone(&node);
    let get_content = make_fn("get_content", move |_, _| {
        let Ok(g) = n13.lock() else {
            return py_str_val("");
        };
        let bytes = email_decode_payload_bytes(&g);
        let is_text = g
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .is_none_or(|(_, v)| v.trim().to_ascii_lowercase().starts_with("text/"));
        if is_text {
            py_str_val(String::from_utf8_lossy(&bytes).into_owned())
        } else {
            py_bytes_val(bytes)
        }
    });

    let n14 = Arc::clone(&node);
    let walk_fn = make_fn("walk", move |_, _| {
        fn collect_walk(n: &EmailNode, out: &mut Vec<PyVal>) {
            out.push(make_email_msg_obj(Arc::clone(n)));
            let kids = n.lock().ok().map(|g| g.parts.clone()).unwrap_or_default();
            for k in &kids {
                collect_walk(k, out);
            }
        }
        let mut out = Vec::new();
        collect_walk(&n14, &mut out);
        ops::py_get_iter(py_list_val(out))
    });

    let n15 = Arc::clone(&node);
    let set_content = make_fn("set_content", move |args, kw| {
        let content = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let subtype = kw_get(kw, "subtype").map_or_else(|| "plain".to_owned(), fmt::py_str);
        if let Ok(mut g) = n15.lock() {
            g.headers
                .retain(|(k, _)| !k.eq_ignore_ascii_case("content-type"));
            g.headers.push((
                "Content-Type".to_owned(),
                format!("text/{subtype}; charset=\"utf-8\""),
            ));
            g.body = content;
        }
        PyVal::NONE
    });

    let n16 = Arc::clone(&node);
    let as_string = make_fn("as_string", move |_, _| {
        let Ok(g) = n16.lock() else {
            return py_str_val("");
        };
        let mut out = String::new();
        for (k, v) in &g.headers {
            out.push_str(&format!("{k}: {v}\n"));
        }
        out.push('\n');
        out.push_str(&g.body);
        py_str_val(out)
    });

    make_native_obj_with(
        "EmailMessage",
        vec![
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("__contains__".to_owned(), contains),
            ("get".to_owned(), get_fn),
            ("get_all".to_owned(), get_all),
            ("items".to_owned(), items_fn),
            ("is_multipart".to_owned(), is_mp),
            ("get_content_type".to_owned(), get_ct),
            ("get_content_maintype".to_owned(), get_maintype),
            ("get_content_subtype".to_owned(), get_subtype),
            ("get_content_charset".to_owned(), get_charset),
            ("get_payload".to_owned(), get_payload),
            ("get_content".to_owned(), get_content),
            ("walk".to_owned(), walk_fn),
            ("set_content".to_owned(), set_content),
            ("as_string".to_owned(), as_string),
            ("__str__".to_owned(), as_string),
        ],
        node,
    )
}

pub(super) fn policy_unfolds(kw: &[(String, PyVal)]) -> bool {
    if let Some(pol) = kw_get(kw, "policy") {
        let u = ops::py_getattr(pol, "utf8");
        if ops::has_exc() {
            ops::clear_exc();
            return false;
        }
        return ops::py_truthy(u);
    }
    false
}

pub(crate) fn build_email_module() -> PyVal {
    let mfs = make_fn("message_from_string", |args, kw| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        make_email_msg_obj(parse_email_raw(&s, false, policy_unfolds(kw)))
    });
    let mfb = make_fn("message_from_bytes", |args, kw| {
        let s = args
            .first()
            .and_then(|&v| as_bytes_exact(v))
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        make_email_msg_obj(parse_email_raw(&s, false, policy_unfolds(kw)))
    });
    make_module(
        "email",
        vec![
            ("message_from_string".to_owned(), mfs),
            ("message_from_bytes".to_owned(), mfb),
            ("__path__".to_owned(), py_list_val(Vec::new())),
        ],
    )
}

pub(crate) fn build_email_message_module() -> PyVal {
    let ctor = make_fn("EmailMessage", |_, _| {
        make_email_msg_obj(Arc::new(Mutex::new(EmailMsgData {
            headers: Vec::new(),
            body: String::new(),
            parts: Vec::new(),
        })))
    });
    make_module(
        "email.message",
        vec![
            ("EmailMessage".to_owned(), ctor),
            ("Message".to_owned(), ctor),
        ],
    )
}

pub(crate) fn build_email_parser_module() -> PyVal {
    let mk_parser = |headersonly: bool, is_bytes: bool| {
        make_fn("Parser", move |_, ctor_kw| {
            let unfold = policy_unfolds(ctor_kw);
            let parsestr = make_fn("parsestr", move |args, kw| {
                let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
                let ho = args
                    .get(1)
                    .copied()
                    .or_else(|| kw_get(kw, "headersonly"))
                    .map_or(headersonly, ops::py_truthy);
                make_email_msg_obj(parse_email_raw(&s, ho, unfold))
            });
            let parsebytes = make_fn("parsebytes", move |args, kw| {
                let s = args
                    .first()
                    .and_then(|&v| as_bytes_exact(v))
                    .map(|b| String::from_utf8_lossy(&b).into_owned())
                    .unwrap_or_default();
                let ho = args
                    .get(1)
                    .copied()
                    .or_else(|| kw_get(kw, "headersonly"))
                    .map_or(headersonly, ops::py_truthy);
                make_email_msg_obj(parse_email_raw(&s, ho, unfold))
            });
            let mut attrs = vec![
                ("parsestr".to_owned(), parsestr),
                ("parsebytes".to_owned(), parsebytes),
            ];
            let parse_fp = make_fn("parse", move |args, _| {
                let Some(&fp) = args.first() else {
                    return raise_exc("TypeError", "parse() requires a file object");
                };
                let rm = ops::py_getattr(fp, "read");
                let raw = ops::call_value(rm, &[], &[]);
                let s = as_bytes_exact(raw)
                    .map(|b| String::from_utf8_lossy(&b).into_owned())
                    .unwrap_or_else(|| fmt::py_str(raw));
                make_email_msg_obj(parse_email_raw(&s, headersonly, unfold))
            });
            attrs.push(("parse".to_owned(), parse_fp));
            make_native_obj(if is_bytes { "BytesParser" } else { "Parser" }, attrs)
        })
    };
    make_module(
        "email.parser",
        vec![
            ("Parser".to_owned(), mk_parser(false, false)),
            ("HeaderParser".to_owned(), mk_parser(true, false)),
            ("BytesParser".to_owned(), mk_parser(false, true)),
            ("BytesHeaderParser".to_owned(), mk_parser(true, true)),
        ],
    )
}

pub(crate) fn build_email_policy_module() -> PyVal {
    let default_pol = make_native_obj("EmailPolicy", vec![("utf8".to_owned(), PyVal::TRUE)]);
    let compat_pol = make_native_obj("Compat32", vec![("utf8".to_owned(), PyVal::FALSE)]);
    make_module(
        "email.policy",
        vec![
            ("default".to_owned(), default_pol),
            ("compat32".to_owned(), compat_pol),
        ],
    )
}

pub(crate) fn build_email_utils_module() -> PyVal {
    let parseaddr = make_fn("parseaddr", |args, _| {
        let raw = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let trimmed = raw.trim();
        let (name, addr) = if let Some(lt) = trimmed.find('<')
            && let Some(gt) = trimmed[lt..].find('>')
        {
            let n = trimmed[..lt].trim().trim_matches('"').to_owned();
            let a = trimmed[lt + 1..lt + gt].trim().to_owned();
            (n, a)
        } else {
            (String::new(), trimmed.to_owned())
        };
        py_tuple_val(vec![py_str_val(name), py_str_val(addr)])
    });

    let formataddr = make_fn("formataddr", |args, _| {
        let Some(&pair) = args.first() else {
            return py_str_val("");
        };
        let items = collect_seq(pair);
        if items.len() != 2 {
            return raise_exc(
                "ValueError",
                "formataddr requires a (name, address) 2-tuple",
            );
        }
        let name = fmt::py_str(items[0]);
        let addr = fmt::py_str(items[1]);
        if name.is_empty() {
            py_str_val(addr)
        } else {
            py_str_val(format!("{name} <{addr}>"))
        }
    });

    let make_msgid = make_fn("make_msgid", |args, _| {
        let idstring = args
            .first()
            .filter(|v| !v.is_none())
            .map(|&v| format!(".{}", fmt::py_str(v)))
            .unwrap_or_default();
        let domain = args
            .get(1)
            .filter(|v| !v.is_none())
            .map_or_else(|| "localhost".to_owned(), |&v| fmt::py_str(v));
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_micros());
        let rnd = csprng_u64().unwrap_or(0);
        py_str_val(format!("<{ts}.{rnd}{idstring}@{domain}>"))
    });

    make_module(
        "email.utils",
        vec![
            ("parseaddr".to_owned(), parseaddr),
            ("formataddr".to_owned(), formataddr),
            ("make_msgid".to_owned(), make_msgid),
        ],
    )
}
