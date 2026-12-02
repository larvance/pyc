//! `xml`, `xml.etree`, and `xml.etree.ElementTree` object wrappers.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_xml_elem_obj(node: XmlNode) -> PyVal {
    let n_tag = Arc::clone(&node);
    let n_attrib = Arc::clone(&node);
    let n_text = Arc::clone(&node);
    let n_tail = Arc::clone(&node);
    let n_get = Arc::clone(&node);
    let n_set = Arc::clone(&node);
    let n_keys = Arc::clone(&node);
    let n_items = Arc::clone(&node);
    let n_append = Arc::clone(&node);
    let n_remove = Arc::clone(&node);
    let n_find = Arc::clone(&node);
    let n_findall = Arc::clone(&node);
    let n_findtext = Arc::clone(&node);
    let n_iter = Arc::clone(&node);
    let n_itertext = Arc::clone(&node);
    let n_len = Arc::clone(&node);
    let n_getitem = Arc::clone(&node);
    let n_pyiter = Arc::clone(&node);
    let n_getattr = Arc::clone(&node);
    let n_setattr = Arc::clone(&node);
    let n_repr = Arc::clone(&node);

    let get_fn = make_fn("get", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        n_get
            .lock()
            .ok()
            .and_then(|g| {
                g.attrib
                    .iter()
                    .find(|(k, _)| k == &key)
                    .map(|(_, v)| py_str_val(v.clone()))
            })
            .unwrap_or(default)
    });

    let set_fn = make_fn("set", move |args, _| {
        if args.len() >= 2 {
            let k = fmt::py_str(args[0]);
            let v = fmt::py_str(args[1]);
            if let Ok(mut g) = n_set.lock() {
                if let Some((_, ev)) = g.attrib.iter_mut().find(|(ek, _)| ek == &k) {
                    *ev = v;
                } else {
                    g.attrib.push((k, v));
                }
            }
        }
        PyVal::NONE
    });

    let keys_fn = make_fn("keys", move |_, _| {
        let ks = n_keys
            .lock()
            .ok()
            .map(|g| {
                g.attrib
                    .iter()
                    .map(|(k, _)| py_str_val(k.clone()))
                    .collect()
            })
            .unwrap_or_default();
        py_list_val(ks)
    });

    let items_fn = make_fn("items", move |_, _| {
        let ps = n_items
            .lock()
            .ok()
            .map(|g| {
                g.attrib
                    .iter()
                    .map(|(k, v)| py_tuple_val(vec![py_str_val(k.clone()), py_str_val(v.clone())]))
                    .collect()
            })
            .unwrap_or_default();
        py_list_val(ps)
    });

    let append_fn = make_fn("append", move |args, _| {
        if let Some(&cv) = args.first()
            && let Some(child) = extract_payload::<XmlNode>(cv)
            && let Ok(mut g) = n_append.lock()
        {
            g.children.push(Arc::clone(&child));
        }
        PyVal::NONE
    });

    let remove_fn = make_fn("remove", move |args, _| {
        if let Some(&cv) = args.first()
            && let Some(child) = extract_payload::<XmlNode>(cv)
            && let Ok(mut g) = n_remove.lock()
            && let Some(idx) = g.children.iter().position(|c| Arc::ptr_eq(c, &child))
        {
            g.children.remove(idx);
            return PyVal::NONE;
        }
        raise_exc("ValueError", "list.remove(x): x not in list")
    });

    let find_fn = make_fn("find", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let ns = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        xml_xpath_findall(&n_find, &path, &ns)
            .into_iter()
            .next()
            .map_or(PyVal::NONE, make_xml_elem_obj)
    });

    let findall_fn = make_fn("findall", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let ns = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        let found: Vec<PyVal> = xml_xpath_findall(&n_findall, &path, &ns)
            .into_iter()
            .map(make_xml_elem_obj)
            .collect();
        py_list_val(found)
    });

    let findtext_fn = make_fn("findtext", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "default"))
            .unwrap_or(PyVal::NONE);
        let ns = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        if let Some(node) = xml_xpath_findall(&n_findtext, &path, &ns)
            .into_iter()
            .next()
        {
            let txt = node
                .lock()
                .ok()
                .and_then(|g| g.text.clone())
                .unwrap_or_default();
            py_str_val(txt)
        } else {
            default
        }
    });

    let iter_fn = make_fn("iter", move |args, _| {
        let filter_tag = args
            .first()
            .filter(|v| !v.is_none())
            .map(|&v| fmt::py_str(v));
        let mut all = vec![Arc::clone(&n_iter)];
        xml_collect_descendants(&n_iter, &mut all);
        let out: Vec<PyVal> = all
            .into_iter()
            .filter(|n| match filter_tag {
                Some(ref t) if t != "*" => n.lock().ok().is_some_and(|g| &g.tag == t),
                _ => true,
            })
            .map(make_xml_elem_obj)
            .collect();
        ops::py_get_iter(py_list_val(out))
    });

    let itertext_fn = make_fn("itertext", move |_, _| {
        fn collect_txt(n: &XmlNode, out: &mut Vec<PyVal>) {
            let (txt, kids, tail) = n.lock().ok().map_or((None, Vec::new(), None), |g| {
                (g.text.clone(), g.children.clone(), g.tail.clone())
            });
            if let Some(t) = txt
                && !t.is_empty()
            {
                out.push(py_str_val(t));
            }
            for k in &kids {
                collect_txt(k, out);
            }
            if let Some(tl) = tail
                && !tl.is_empty()
            {
                out.push(py_str_val(tl));
            }
        }
        let mut out = Vec::new();
        collect_txt(&n_itertext, &mut out);
        ops::py_get_iter(py_list_val(out))
    });

    let len_fn = make_fn("__len__", move |_, _| {
        let len = n_len.lock().ok().map_or(0, |g| g.children.len());
        py_int_val(len as i64)
    });

    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(idx) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "Element indices must be integers");
        };
        let Ok(g) = n_getitem.lock() else {
            return raise_exc("IndexError", "child index out of range");
        };
        let r = if idx < 0 {
            g.children.len() as i64 + idx
        } else {
            idx
        };
        if r >= 0 && (r as usize) < g.children.len() {
            make_xml_elem_obj(Arc::clone(&g.children[r as usize]))
        } else {
            raise_exc("IndexError", "child index out of range")
        }
    });

    let pyiter_fn = make_fn("__iter__", move |_, _| {
        let kids: Vec<PyVal> = n_pyiter
            .lock()
            .ok()
            .map(|g| g.children.iter().cloned().map(make_xml_elem_obj).collect())
            .unwrap_or_default();
        ops::py_get_iter(py_list_val(kids))
    });

    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let Ok(g) = n_getattr.lock() else {
            return raise_exc("AttributeError", attr);
        };
        match attr.as_str() {
            "tag" => py_str_val(g.tag.clone()),
            "text" => g
                .text
                .as_ref()
                .map_or(PyVal::NONE, |t| py_str_val(t.clone())),
            "tail" => g
                .tail
                .as_ref()
                .map_or(PyVal::NONE, |t| py_str_val(t.clone())),
            "attrib" => py_dict_val(
                g.attrib
                    .iter()
                    .map(|(k, v)| (py_str_val(k.clone()), py_str_val(v.clone())))
                    .collect(),
            ),
            _ => raise_exc(
                "AttributeError",
                format!("'Element' object has no attribute '{attr}'"),
            ),
        }
    });

    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() >= 2 {
            let attr = fmt::py_str(args[0]);
            let val = args[1];
            if let Ok(mut g) = n_setattr.lock() {
                match attr.as_str() {
                    "tag" => g.tag = fmt::py_str(val),
                    "text" => {
                        g.text = if val.is_none() {
                            None
                        } else {
                            Some(fmt::py_str(val))
                        }
                    }
                    "tail" => {
                        g.tail = if val.is_none() {
                            None
                        } else {
                            Some(fmt::py_str(val))
                        }
                    }
                    _ => {}
                }
            }
        }
        PyVal::NONE
    });

    let repr_fn = make_fn("__repr__", move |_, _| {
        let tag = n_repr
            .lock()
            .ok()
            .map_or_else(String::new, |g| g.tag.clone());
        py_str_val(format!("<Element '{tag}'>"))
    });

    // Keep tag/text/tail/attrib synchronized via __getattr__ & __setattr__ (do not hardcode stale snapshots).
    let _ = (n_tag, n_attrib, n_text, n_tail);

    make_native_obj_with(
        "Element",
        vec![
            ("get".to_owned(), get_fn),
            ("set".to_owned(), set_fn),
            ("keys".to_owned(), keys_fn),
            ("items".to_owned(), items_fn),
            ("append".to_owned(), append_fn),
            ("remove".to_owned(), remove_fn),
            ("find".to_owned(), find_fn),
            ("findall".to_owned(), findall_fn),
            ("findtext".to_owned(), findtext_fn),
            ("iter".to_owned(), iter_fn),
            ("itertext".to_owned(), itertext_fn),
            ("__len__".to_owned(), len_fn),
            ("__getitem__".to_owned(), getitem_fn),
            ("__iter__".to_owned(), pyiter_fn),
            ("__getattr__".to_owned(), getattr_fn),
            ("__setattr__".to_owned(), setattr_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
        node,
    )
}

pub(super) fn make_element_tree_obj(root_opt: Option<XmlNode>) -> PyVal {
    let root_arc = Arc::new(Mutex::new(root_opt));
    let r1 = Arc::clone(&root_arc);
    let getroot = make_fn("getroot", move |_, _| {
        r1.lock()
            .ok()
            .and_then(|g| g.clone())
            .map_or(PyVal::NONE, make_xml_elem_obj)
    });
    let r2 = Arc::clone(&root_arc);
    let find_fn = make_fn("find", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let ns = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        let Some(root) = r2.lock().ok().and_then(|g| g.clone()) else {
            return PyVal::NONE;
        };
        xml_xpath_findall(&root, &path, &ns)
            .into_iter()
            .next()
            .map_or(PyVal::NONE, make_xml_elem_obj)
    });
    let r3 = Arc::clone(&root_arc);
    let findall_fn = make_fn("findall", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let ns = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        let Some(root) = r3.lock().ok().and_then(|g| g.clone()) else {
            return py_list_val(Vec::new());
        };
        py_list_val(
            xml_xpath_findall(&root, &path, &ns)
                .into_iter()
                .map(make_xml_elem_obj)
                .collect(),
        )
    });
    let r4 = Arc::clone(&root_arc);
    let write_fn = make_fn("write", move |args, kw| {
        let Some(&target) = args.first() else {
            return raise_exc("TypeError", "write() requires a file path or file object");
        };
        let xml_decl = kw_get(kw, "xml_declaration").is_some_and(ops::py_truthy);
        let Some(root) = r4.lock().ok().and_then(|g| g.clone()) else {
            return PyVal::NONE;
        };
        let mut s = String::new();
        if xml_decl {
            s.push_str("<?xml version='1.0' encoding='utf-8'?>\n");
        }
        s.push_str(&xml_tostring(&root));
        if let Some(path) = as_str_exact(target) {
            if let Err(e) = std::fs::write(&path, s.as_bytes()) {
                return raise_exc("OSError", e.to_string());
            }
        } else {
            let wm = ops::py_getattr(target, "write");
            if !ops::has_exc() {
                let _ = ops::call_value(wm, &[py_bytes_val(s.into_bytes())], &[]);
            }
        }
        PyVal::NONE
    });
    make_native_obj(
        "ElementTree",
        vec![
            ("getroot".to_owned(), getroot),
            ("find".to_owned(), find_fn),
            ("findall".to_owned(), findall_fn),
            ("write".to_owned(), write_fn),
        ],
    )
}

pub(crate) fn build_xml_pkg_module(name: &str) -> PyVal {
    make_module(name, vec![("__path__".to_owned(), py_list_val(Vec::new()))])
}

pub(crate) fn build_xml_etree_module() -> PyVal {
    let parse_err = ensure_exc_subclass("ParseError", "SyntaxError");

    let elem_ctor = make_fn("Element", |args, kw| {
        let tag = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let mut attrib = Vec::new();
        if let Some(&av) = args.get(1)
            && !av.is_none()
        {
            for (k, v) in extract_ns_dict(av) {
                attrib.push((k, v));
            }
        }
        for (k, v) in kw {
            attrib.push((k.clone(), fmt::py_str(*v)));
        }
        let node = Arc::new(Mutex::new(XmlElemInner {
            tag,
            attrib,
            text: None,
            tail: None,
            children: Vec::new(),
        }));
        make_xml_elem_obj(node)
    });

    let subelem_ctor = make_fn("SubElement", |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "SubElement() requires (parent, tag)");
        }
        let Some(parent) = extract_payload::<XmlNode>(args[0]) else {
            return raise_exc("TypeError", "expected an Element");
        };
        let tag = fmt::py_str(args[1]);
        let mut attrib = Vec::new();
        if let Some(&av) = args.get(2)
            && !av.is_none()
        {
            for (k, v) in extract_ns_dict(av) {
                attrib.push((k, v));
            }
        }
        for (k, v) in kw {
            attrib.push((k.clone(), fmt::py_str(*v)));
        }
        let child = Arc::new(Mutex::new(XmlElemInner {
            tag,
            attrib,
            text: None,
            tail: None,
            children: Vec::new(),
        }));
        if let Ok(mut g) = parent.lock() {
            g.children.push(Arc::clone(&child));
        }
        make_xml_elem_obj(child)
    });

    let fromstring_fn = make_fn("fromstring", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc(
                "TypeError",
                "fromstring() requires a text or bytes argument",
            );
        };
        let src = as_bytes_exact(v)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_else(|| fmt::py_str(v));
        match xml_parse_str(&src) {
            Ok(root) => make_xml_elem_obj(root),
            Err(e) => raise_exc("ParseError", e),
        }
    });

    let tostring_fn = make_fn("tostring", |args, kw| {
        let Some(node) = args.first().and_then(|&v| extract_payload::<XmlNode>(v)) else {
            return raise_exc("TypeError", "tostring() requires an Element");
        };
        let encoding = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "encoding"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| "us-ascii".to_owned());
        let xml = xml_tostring(&node);
        if encoding.eq_ignore_ascii_case("unicode") {
            py_str_val(xml)
        } else {
            py_bytes_val(xml.into_bytes())
        }
    });

    let parse_fn = make_fn("parse", |args, _| {
        let Some(&src_v) = args.first() else {
            return raise_exc("TypeError", "parse() requires a source path or file object");
        };
        let src = if let Some(path) = as_str_exact(src_v) {
            match std::fs::read_to_string(&path) {
                Ok(s) => s,
                Err(e) => return raise_exc("OSError", e.to_string()),
            }
        } else {
            let rm = ops::py_getattr(src_v, "read");
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let raw = ops::call_value(rm, &[], &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            as_bytes_exact(raw)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_else(|| fmt::py_str(raw))
        };
        match xml_parse_str(&src) {
            Ok(root) => make_element_tree_obj(Some(root)),
            Err(e) => raise_exc("ParseError", e),
        }
    });

    let et_ctor = make_fn("ElementTree", |args, _| {
        let root = args
            .first()
            .and_then(|&v| extract_payload::<XmlNode>(v))
            .map(|n| Arc::clone(&*n));
        make_element_tree_obj(root)
    });

    let reg_ns = make_fn("register_namespace", |args, _| {
        if args.len() >= 2 {
            let prefix = fmt::py_str(args[0]);
            let uri = fmt::py_str(args[1]);
            if let Ok(mut g) = xml_ns_registry().lock() {
                g.insert(uri, prefix);
            }
        }
        PyVal::NONE
    });

    make_module(
        "xml.etree.ElementTree",
        vec![
            ("ParseError".to_owned(), parse_err),
            ("Element".to_owned(), elem_ctor),
            ("SubElement".to_owned(), subelem_ctor),
            ("ElementTree".to_owned(), et_ctor),
            ("fromstring".to_owned(), fromstring_fn),
            ("XML".to_owned(), fromstring_fn),
            ("tostring".to_owned(), tostring_fn),
            ("parse".to_owned(), parse_fn),
            ("register_namespace".to_owned(), reg_ns),
        ],
    )
}

// =========================================================================
// `email`, `email.message`, `email.parser`, `email.policy`, `email.utils`
// =========================================================================
