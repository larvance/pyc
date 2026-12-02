//! XML parser, serializer, and XPath subset engine.

#[allow(unused_imports)]
use super::*;

pub(super) struct XmlElemInner {
    pub(super) tag: String,
    pub(super) attrib: Vec<(String, String)>,
    pub(super) text: Option<String>,
    pub(super) tail: Option<String>,
    pub(super) children: Vec<Arc<Mutex<XmlElemInner>>>,
}

pub(super) type XmlNode = Arc<Mutex<XmlElemInner>>;

pub(super) static XML_NS_REGISTRY: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();

pub(super) fn xml_ns_registry() -> &'static Mutex<HashMap<String, String>> {
    XML_NS_REGISTRY.get_or_init(|| {
        let mut m = HashMap::new();
        m.insert(
            "http://www.w3.org/XML/1998/namespace".to_owned(),
            "xml".to_owned(),
        );
        m.insert("http://www.w3.org/1999/xhtml".to_owned(), "html".to_owned());
        m.insert(
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#".to_owned(),
            "rdf".to_owned(),
        );
        m.insert(
            "http://schemas.xmlsoap.org/wsdl/".to_owned(),
            "wsdl".to_owned(),
        );
        Mutex::new(m)
    })
}

pub(super) fn xml_unescape(s: &str) -> String {
    html_unescape_str(s)
}

pub(super) fn xml_escape_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

pub(super) fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            other => out.push(other),
        }
    }
    out
}

pub(super) struct XmlParser<'a> {
    pub(super) src: &'a str,
    pub(super) pos: usize,
    pub(super) ns_stack: Vec<HashMap<String, String>>,
}

impl<'a> XmlParser<'a> {
    pub(super) fn new(src: &'a str) -> Self {
        let trimmed = src.strip_prefix('\u{feff}').unwrap_or(src);
        let mut root_ns = HashMap::new();
        root_ns.insert(
            "xml".to_owned(),
            "http://www.w3.org/XML/1998/namespace".to_owned(),
        );
        Self {
            src: trimmed,
            pos: 0,
            ns_stack: vec![root_ns],
        }
    }

    pub(super) fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    pub(super) fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    pub(super) fn resolve_ns(&self, prefix: &str) -> Option<String> {
        for frame in self.ns_stack.iter().rev() {
            if let Some(uri) = frame.get(prefix) {
                return Some(uri.clone());
            }
        }
        None
    }

    pub(super) fn expand_qname(&self, name: &str, is_attr: bool) -> String {
        if let Some((pfx, local)) = name.split_once(':') {
            if let Some(uri) = self.resolve_ns(pfx)
                && !uri.is_empty()
            {
                return format!("{{{uri}}}{local}");
            }
            return name.to_owned();
        }
        if !is_attr
            && let Some(uri) = self.resolve_ns("")
            && !uri.is_empty()
        {
            return format!("{{{uri}}}{name}");
        }
        name.to_owned()
    }

    pub(super) fn skip_prolog_misc(&mut self) -> Result<(), String> {
        loop {
            self.skip_ws();
            if self.rest().starts_with("<?") {
                let end = self
                    .rest()
                    .find("?>")
                    .ok_or_else(|| "unclosed processing instruction".to_owned())?;
                self.pos += end + 2;
            } else if self.rest().starts_with("<!--") {
                let end = self
                    .rest()
                    .find("-->")
                    .ok_or_else(|| "unclosed XML comment".to_owned())?;
                self.pos += end + 3;
            } else if self.rest().starts_with("<!DOCTYPE") {
                let end = self
                    .rest()
                    .find('>')
                    .ok_or_else(|| "unclosed DOCTYPE".to_owned())?;
                self.pos += end + 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn read_name(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_whitespace() || matches!(ch, '<' | '>' | '/' | '=' | '"' | '\'' | '?') {
                break;
            }
            self.pos += ch.len_utf8();
        }
        if self.pos == start {
            return Err(format!("expected XML name at byte {}", self.pos));
        }
        Ok(self.src[start..self.pos].to_owned())
    }

    pub(super) fn parse_element(&mut self) -> Result<XmlNode, String> {
        if !self.rest().starts_with('<') {
            return Err(format!("expected '<' at byte {}", self.pos));
        }
        self.pos += 1;
        let raw_tag = self.read_name()?;
        let mut raw_attrs: Vec<(String, String)> = Vec::new();
        let mut new_ns: HashMap<String, String> = HashMap::new();
        let mut self_closing = false;

        loop {
            self.skip_ws();
            if self.rest().starts_with("/>") {
                self.pos += 2;
                self_closing = true;
                break;
            }
            if self.rest().starts_with('>') {
                self.pos += 1;
                break;
            }
            if self.rest().is_empty() {
                return Err("unclosed start tag".to_owned());
            }
            let aname = self.read_name()?;
            self.skip_ws();
            if !self.rest().starts_with('=') {
                return Err(format!("expected '=' after attribute '{aname}'"));
            }
            self.pos += 1;
            self.skip_ws();
            let quote = self
                .rest()
                .chars()
                .next()
                .filter(|&c| c == '"' || c == '\'')
                .ok_or_else(|| format!("expected quoted value for attribute '{aname}'"))?;
            self.pos += 1;
            let vs = self.pos;
            let end_rel = self
                .rest()
                .find(quote)
                .ok_or_else(|| format!("unterminated attribute '{aname}'"))?;
            let aval = xml_unescape(&self.src[vs..vs + end_rel]);
            self.pos += end_rel + 1;

            if aname == "xmlns" {
                new_ns.insert(String::new(), aval);
            } else if let Some(pfx) = aname.strip_prefix("xmlns:") {
                new_ns.insert(pfx.to_owned(), aval);
            } else {
                raw_attrs.push((aname, aval));
            }
        }

        self.ns_stack.push(new_ns);
        let tag = self.expand_qname(&raw_tag, false);
        let attrib: Vec<(String, String)> = raw_attrs
            .into_iter()
            .map(|(k, v)| (self.expand_qname(&k, true), v))
            .collect();

        let mut text: Option<String> = None;
        let mut children: Vec<XmlNode> = Vec::new();

        if !self_closing {
            loop {
                if self.rest().is_empty() {
                    return Err(format!("unclosed element <{raw_tag}>"));
                }
                if self.rest().starts_with("</") {
                    self.pos += 2;
                    let close_raw = self.read_name()?;
                    self.skip_ws();
                    if !self.rest().starts_with('>') {
                        return Err(format!("expected '>' closing </{close_raw}>"));
                    }
                    self.pos += 1;
                    if close_raw != raw_tag {
                        return Err(format!(
                            "mismatched tag: expected </{raw_tag}>, got </{close_raw}>"
                        ));
                    }
                    break;
                }
                if self.rest().starts_with("<!--") {
                    let end = self
                        .rest()
                        .find("-->")
                        .ok_or_else(|| "unclosed comment".to_owned())?;
                    self.pos += end + 3;
                    continue;
                }
                if self.rest().starts_with("<?") {
                    let end = self
                        .rest()
                        .find("?>")
                        .ok_or_else(|| "unclosed PI".to_owned())?;
                    self.pos += end + 2;
                    continue;
                }
                if self.rest().starts_with("<![CDATA[") {
                    self.pos += 9;
                    let end = self
                        .rest()
                        .find("]]>")
                        .ok_or_else(|| "unclosed CDATA".to_owned())?;
                    let cdata = self.src[self.pos..self.pos + end].to_owned();
                    self.pos += end + 3;
                    Self::append_text(&mut text, &children, &cdata);
                    continue;
                }
                if self.rest().starts_with('<') {
                    let child = self.parse_element()?;
                    children.push(child);
                    continue;
                }
                let next_lt = self.rest().find('<').unwrap_or(self.rest().len());
                let chunk = xml_unescape(&self.src[self.pos..self.pos + next_lt]);
                self.pos += next_lt;
                Self::append_text(&mut text, &children, &chunk);
            }
        }

        let _ = self.ns_stack.pop();
        Ok(Arc::new(Mutex::new(XmlElemInner {
            tag,
            attrib,
            text,
            tail: None,
            children,
        })))
    }

    pub(super) fn append_text(text: &mut Option<String>, children: &[XmlNode], chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if let Some(last) = children.last() {
            if let Ok(mut g) = last.lock() {
                match g.tail {
                    Some(ref mut t) => t.push_str(chunk),
                    None => g.tail = Some(chunk.to_owned()),
                }
            }
        } else {
            match text {
                Some(t) => t.push_str(chunk),
                None => *text = Some(chunk.to_owned()),
            }
        }
    }
}

pub(super) fn xml_parse_str(src: &str) -> Result<XmlNode, String> {
    let mut p = XmlParser::new(src);
    p.skip_prolog_misc()?;
    let root = p.parse_element()?;
    p.skip_prolog_misc()?;
    if !p.rest().is_empty() {
        return Err("junk after document element".to_owned());
    }
    Ok(root)
}

pub(super) fn xml_collect_ns_uris(node: &XmlNode, uris: &mut Vec<String>) {
    let Ok(g) = node.lock() else {
        return;
    };
    let mut check = |name: &str| {
        if let Some(rest) = name.strip_prefix('{')
            && let Some((uri, _)) = rest.split_once('}')
            && !uris.iter().any(|u| u == uri)
        {
            uris.push(uri.to_owned());
        }
    };
    check(&g.tag);
    for (k, _) in &g.attrib {
        check(k);
    }
    let kids = g.children.clone();
    drop(g);
    for k in &kids {
        xml_collect_ns_uris(k, uris);
    }
}

pub(super) fn xml_serialize_node(
    node: &XmlNode,
    ns_map: &HashMap<String, String>,
    is_root: bool,
    out: &mut String,
) {
    let Ok(g) = node.lock() else {
        return;
    };
    let fmt_name = |name: &str| -> String {
        if let Some(rest) = name.strip_prefix('{')
            && let Some((uri, local)) = rest.split_once('}')
            && let Some(pfx) = ns_map.get(uri)
        {
            if pfx.is_empty() {
                return local.to_owned();
            }
            return format!("{pfx}:{local}");
        }
        name.to_owned()
    };
    let qtag = fmt_name(&g.tag);
    out.push('<');
    out.push_str(&qtag);
    if is_root {
        let mut ns_pairs: Vec<(&String, &String)> = ns_map.iter().collect();
        ns_pairs.sort_by(|a, b| a.1.cmp(b.1));
        for (uri, pfx) in ns_pairs {
            if pfx == "xml" {
                continue;
            }
            if pfx.is_empty() {
                out.push_str(&format!(" xmlns=\"{}\"", xml_escape_attr(uri)));
            } else {
                out.push_str(&format!(" xmlns:{pfx}=\"{}\"", xml_escape_attr(uri)));
            }
        }
    }
    for (k, v) in &g.attrib {
        out.push(' ');
        out.push_str(&fmt_name(k));
        out.push_str("=\"");
        out.push_str(&xml_escape_attr(v));
        out.push('"');
    }
    let kids = g.children.clone();
    let text = g.text.clone();
    let tail = g.tail.clone();
    drop(g);

    if text.is_none() && kids.is_empty() {
        out.push_str(" />");
    } else {
        out.push('>');
        if let Some(t) = text {
            out.push_str(&xml_escape_text(&t));
        }
        for child in &kids {
            xml_serialize_node(child, ns_map, false, out);
        }
        out.push_str("</");
        out.push_str(&qtag);
        out.push('>');
    }
    if let Some(tl) = tail {
        out.push_str(&xml_escape_text(&tl));
    }
}

pub(super) fn xml_tostring(node: &XmlNode) -> String {
    let mut uris = Vec::new();
    xml_collect_ns_uris(node, &mut uris);
    let mut ns_map: HashMap<String, String> = HashMap::new();
    let mut next_ns = 0usize;
    let reg = xml_ns_registry().lock().ok();
    for uri in uris {
        if let Some(ref r) = reg
            && let Some(pfx) = r.get(&uri)
        {
            ns_map.insert(uri, pfx.clone());
            continue;
        }
        ns_map.insert(uri, format!("ns{next_ns}"));
        next_ns += 1;
    }
    drop(reg);
    let mut out = String::new();
    xml_serialize_node(node, &ns_map, true, &mut out);
    out
}

pub(super) fn xml_expand_xpath_tag(tag: &str, namespaces: &HashMap<String, String>) -> String {
    if tag == "*" || tag.starts_with('{') {
        return tag.to_owned();
    }
    if let Some((pfx, local)) = tag.split_once(':') {
        if let Some(uri) = namespaces.get(pfx)
            && !uri.is_empty()
        {
            return format!("{{{uri}}}{local}");
        }
    } else if let Some(uri) = namespaces.get("")
        && !uri.is_empty()
    {
        return format!("{{{uri}}}{tag}");
    }
    tag.to_owned()
}

pub(super) fn xml_collect_descendants(node: &XmlNode, out: &mut Vec<XmlNode>) {
    let kids = node
        .lock()
        .ok()
        .map(|g| g.children.clone())
        .unwrap_or_default();
    for k in kids {
        out.push(Arc::clone(&k));
        xml_collect_descendants(&k, out);
    }
}

pub(super) fn xml_xpath_findall(
    root: &XmlNode,
    path: &str,
    namespaces: &HashMap<String, String>,
) -> Vec<XmlNode> {
    let mut current: Vec<XmlNode> = vec![Arc::clone(root)];
    let mut rem = path.trim();
    if rem == "." || rem.is_empty() {
        return current;
    }
    if rem.starts_with(".//") {
        rem = &rem[1..];
    } else if let Some(stripped) = rem.strip_prefix("./") {
        rem = stripped;
    }
    // Split path into steps preserving `//` recursive descent markers.
    let mut steps: Vec<(bool, String)> = Vec::new();
    let bytes = rem.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let mut recursive = false;
        if rem[i..].starts_with("//") {
            recursive = true;
            i += 2;
        } else if bytes[i] == b'/' {
            i += 1;
        }
        let start = i;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'{' => brace_depth += 1,
                b'}' => brace_depth = brace_depth.saturating_sub(1),
                b'/' if bracket_depth == 0 && brace_depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        let seg = &rem[start..i];
        if !seg.is_empty() {
            steps.push((recursive, seg.to_owned()));
        }
    }

    for (recursive, seg) in steps {
        if seg == "." {
            continue;
        }
        let (raw_tag, pred_opt) = match seg.split_once('[') {
            Some((t, rest)) => (t, rest.strip_suffix(']')),
            None => (seg.as_str(), None),
        };
        let want_tag = xml_expand_xpath_tag(raw_tag, namespaces);
        let mut next = Vec::new();
        for node in &current {
            let candidates = if recursive {
                let mut desc = Vec::new();
                xml_collect_descendants(node, &mut desc);
                desc
            } else {
                node.lock()
                    .ok()
                    .map(|g| g.children.clone())
                    .unwrap_or_default()
            };
            let mut matched: Vec<XmlNode> = candidates
                .into_iter()
                .filter(|c| {
                    c.lock()
                        .ok()
                        .is_some_and(|g| want_tag == "*" || g.tag == want_tag)
                })
                .collect();
            if let Some(pred) = pred_opt {
                if let Some(attr_expr) = pred.strip_prefix('@') {
                    if let Some((ak, av_raw)) = attr_expr.split_once('=') {
                        let av = av_raw.trim().trim_matches('\'').trim_matches('"');
                        let ak_exp = xml_expand_xpath_tag(ak.trim(), namespaces);
                        matched.retain(|c| {
                            c.lock().ok().is_some_and(|g| {
                                g.attrib.iter().any(|(k, v)| k == &ak_exp && v == av)
                            })
                        });
                    } else {
                        let ak_exp = xml_expand_xpath_tag(attr_expr.trim(), namespaces);
                        matched.retain(|c| {
                            c.lock()
                                .ok()
                                .is_some_and(|g| g.attrib.iter().any(|(k, _)| k == &ak_exp))
                        });
                    }
                } else if pred == "last()" {
                    if let Some(last) = matched.pop() {
                        matched = vec![last];
                    }
                } else if let Ok(idx1) = pred.parse::<usize>() {
                    if idx1 >= 1 && idx1 <= matched.len() {
                        let chosen = matched.swap_remove(idx1 - 1);
                        matched = vec![chosen];
                    } else {
                        matched.clear();
                    }
                } else if let Some((ctag, cval_raw)) = pred.split_once('=') {
                    let cval = cval_raw.trim().trim_matches('\'').trim_matches('"');
                    let ctag_exp = xml_expand_xpath_tag(ctag.trim(), namespaces);
                    matched.retain(|c| {
                        c.lock().ok().is_some_and(|g| {
                            g.children.iter().any(|ch| {
                                ch.lock().ok().is_some_and(|cg| {
                                    cg.tag == ctag_exp && cg.text.as_deref().unwrap_or("") == cval
                                })
                            })
                        })
                    });
                }
            }
            next.extend(matched);
        }
        current = next;
    }
    current
}

pub(super) fn extract_ns_dict(v: PyVal) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if v.is_none() {
        return map;
    }
    if let Some(id) = v.as_obj()
        && let Some(ps) = pyc_rt::arena::with_obj(id, |o| match o {
            PyObject::Dict(d) => Some(d.pairs_vec()),
            _ => None,
        })
        .flatten()
    {
        for (k, val) in ps {
            map.insert(fmt::py_str(k), fmt::py_str(val));
        }
    }
    map
}
