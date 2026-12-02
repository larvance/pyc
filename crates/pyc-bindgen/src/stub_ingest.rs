//! Pure-safe `.pyi` type stub and CPython Argument Clinic (`/*[clinic input]*/`) metadata parser.
//!
//! Enriches generated C and C++ bindings with human-authored parameter names, default values,
//! docstrings, type annotations, and `(buffer, length)` parameter correlations.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Metadata for a single parameter extracted from a `.pyi` stub or Argument Clinic block.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StubParamMeta {
    /// Python parameter name.
    pub name: String,
    /// Optional type annotation text (e.g. `"float"`, `"Sequence[float]"`).
    pub annotation: Option<String>,
    /// Optional default value expression (e.g. `"1.0"`, `"None"`).
    pub default_expr: Option<String>,
    /// True if this parameter appears before `/`.
    pub is_posonly: bool,
    /// True if this parameter appears after `*`.
    pub is_kwonly: bool,
}

/// Metadata for a single function or method extracted from a `.pyi` or Clinic source.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StubFuncMeta {
    /// Qualified name (`"func"` or `"Class.method"`).
    pub qualname: String,
    /// Optional docstring text.
    pub doc: Option<String>,
    /// Parameters in declaration order (excluding `self`/`cls` on methods).
    pub params: Vec<StubParamMeta>,
    /// Optional return type annotation.
    pub return_annotation: Option<String>,
    /// Optional `(buffer_param_name, length_param_name)` pairs discovered from `# pyc: buffer_len(a, b)`
    /// comments or Clinic `Py_buffer` / length conventions.
    pub buffer_len_pairs: Vec<(String, String)>,
}

/// Collection of ingested stub metadata keyed by qualified name (`fn` or `Class.method`).
#[derive(Debug, Clone, Default)]
pub struct StubMetadata {
    /// Map from qualified name to metadata.
    pub functions: BTreeMap<String, StubFuncMeta>,
}

impl StubMetadata {
    /// Looks up metadata by qualified name, falling back to unqualified leaf name when unambiguous.
    pub fn lookup(&self, qualname: &str) -> Option<&StubFuncMeta> {
        if let Some(m) = self.functions.get(qualname) {
            return Some(m);
        }
        // Try matching with C++ namespace prefix stripped (e.g. `geom::Mesh.volume` -> `Mesh.volume`)
        if let Some(tail) = qualname.rsplit("::").next()
            && let Some(m) = self.functions.get(tail)
        {
            return Some(m);
        }
        None
    }

    /// Merges another [`StubMetadata`] into `self` field-by-field so multi-source stubs
    /// (e.g. Argument Clinic docstrings + `.pyi` defaults and `# pyc: buffer_len` hints) compose.
    pub fn merge(&mut self, other: StubMetadata) {
        for (k, v) in other.functions {
            match self.functions.get_mut(&k) {
                Some(existing) => {
                    if let Some(d) = v.doc {
                        existing.doc = Some(d);
                    }
                    if let Some(r) = v.return_annotation {
                        existing.return_annotation = Some(r);
                    }
                    for pair in v.buffer_len_pairs {
                        if !existing.buffer_len_pairs.contains(&pair) {
                            existing.buffer_len_pairs.push(pair);
                        }
                    }
                    for (idx, p) in v.params.into_iter().enumerate() {
                        if let Some(ep) = existing.params.get_mut(idx) {
                            if !p.name.is_empty() {
                                ep.name = p.name;
                            }
                            if p.annotation.is_some() {
                                ep.annotation = p.annotation;
                            }
                            if p.default_expr.is_some() {
                                ep.default_expr = p.default_expr;
                            }
                            ep.is_posonly |= p.is_posonly;
                            ep.is_kwonly |= p.is_kwonly;
                        } else {
                            existing.params.push(p);
                        }
                    }
                }
                None => {
                    self.functions.insert(k, v);
                }
            }
        }
    }
}

/// Ingests a `.pyi` file or a C/C++ source containing `/*[clinic input]*/` blocks.
pub fn ingest_stub_file(path: &Path) -> Result<StubMetadata, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read stub file {}: {e}", path.display()))?;
    let mut meta = StubMetadata::default();
    let is_pyi = path.extension().and_then(|s| s.to_str()) == Some("pyi");
    if is_pyi {
        meta.merge(parse_pyi_str(&text));
    } else {
        meta.merge(parse_clinic_str(&text));
        // If no clinic blocks were present, also try `.pyi` syntax as a fallback.
        if meta.functions.is_empty() {
            meta.merge(parse_pyi_str(&text));
        }
    }
    Ok(meta)
}

/// Parses Python `.pyi` stub text into [`StubMetadata`].
pub fn parse_pyi_str(src: &str) -> StubMetadata {
    let mut meta = StubMetadata::default();
    let lines: Vec<&str> = src.lines().collect();
    let mut current_class: Option<(usize, String)> = None;
    let mut pending_buf_pairs: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        let raw = lines[i];
        let trimmed = raw.trim();
        let indent = raw.len().saturating_sub(raw.trim_start().len());

        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#") {
            let comment = rest.trim();
            if let Some(inner) = comment
                .strip_prefix("pyc: buffer_len(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
                if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
                    pending_buf_pairs.push((parts[0].to_owned(), parts[1].to_owned()));
                }
            }
            i += 1;
            continue;
        }

        if let Some((cls_indent, _)) = &current_class
            && indent <= *cls_indent
        {
            current_class = None;
        }

        if let Some(after_cls) = trimmed.strip_prefix("class ") {
            let cname = after_cls
                .split(['(', ':'])
                .next()
                .map(str::trim)
                .unwrap_or("");
            if !cname.is_empty() {
                current_class = Some((indent, cname.to_owned()));
            }
            pending_buf_pairs.clear();
            i += 1;
            continue;
        }

        if let Some(after_def) = trimmed.strip_prefix("def ") {
            // Accumulate multi-line signatures up to the closing `:`
            let mut sig_buf = after_def.to_owned();
            while !sig_header_complete(&sig_buf) && i + 1 < lines.len() {
                i += 1;
                sig_buf.push(' ');
                sig_buf.push_str(lines[i].trim());
            }
            if let Some(mut fm) = parse_pyi_def_header(&sig_buf) {
                if let Some((_, cls_name)) = &current_class {
                    fm.qualname = format!("{cls_name}.{}", fm.qualname);
                    if fm
                        .params
                        .first()
                        .is_some_and(|p| p.name == "self" || p.name == "cls")
                    {
                        fm.params.remove(0);
                    }
                }
                fm.buffer_len_pairs = std::mem::take(&mut pending_buf_pairs);
                // Check for a docstring on the immediately following indented line(s).
                if let Some((doc, next_i)) = extract_following_docstring(&lines, i + 1, indent) {
                    fm.doc = Some(doc);
                    i = next_i;
                } else {
                    i += 1;
                }
                meta.functions.insert(fm.qualname.clone(), fm);
                continue;
            }
            pending_buf_pairs.clear();
        }
        i += 1;
    }

    meta
}

fn sig_header_complete(sig: &str) -> bool {
    let mut depth = 0i32;
    let mut in_str: Option<char> = None;
    let mut prev_bs = false;
    for ch in sig.chars() {
        if let Some(q) = in_str {
            if prev_bs {
                prev_bs = false;
            } else if ch == '\\' {
                prev_bs = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_str = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ':' if depth == 0 => return true,
            _ => {}
        }
    }
    false
}

fn parse_pyi_def_header(after_def: &str) -> Option<StubFuncMeta> {
    let open = after_def.find('(')?;
    let name = after_def[..open].trim();
    if name.is_empty() {
        return None;
    }
    let rest = &after_def[open + 1..];
    let close = find_matching_paren(rest)?;
    let params_str = &rest[..close];
    let after_paren = rest[close + 1..].trim();

    let return_annotation = if let Some(arrow) = after_paren.strip_prefix("->") {
        let ann = arrow.split(':').next().map(str::trim).unwrap_or("");
        if ann.is_empty() {
            None
        } else {
            Some(ann.to_owned())
        }
    } else {
        None
    };

    let params = parse_pyi_params(params_str);
    Some(StubFuncMeta {
        qualname: name.to_owned(),
        doc: None,
        params,
        return_annotation,
        buffer_len_pairs: Vec::new(),
    })
}

fn find_matching_paren(s: &str) -> Option<usize> {
    let mut depth = 1i32;
    let mut in_str: Option<char> = None;
    let mut prev_bs = false;
    for (idx, ch) in s.char_indices() {
        if let Some(q) = in_str {
            if prev_bs {
                prev_bs = false;
            } else if ch == '\\' {
                prev_bs = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_str = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth -= 1;
                if depth == 0 && ch == ')' {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str: Option<char> = None;
    let mut prev_bs = false;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        if let Some(q) = in_str {
            if prev_bs {
                prev_bs = false;
            } else if ch == '\\' {
                prev_bs = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_str = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            c if c == sep && depth == 0 => {
                out.push(&s[start..idx]);
                start = idx + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn parse_pyi_params(params_str: &str) -> Vec<StubParamMeta> {
    let mut params: Vec<StubParamMeta> = Vec::new();
    let mut kwonly = false;
    for raw_item in split_top_level(params_str, ',') {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        if item == "/" {
            for p in &mut params {
                p.is_posonly = true;
            }
            continue;
        }
        if item == "*" {
            kwonly = true;
            continue;
        }
        if item.starts_with('*') {
            continue;
        }
        let eq_parts = split_top_level(item, '=');
        let (lhs, default_expr) = if eq_parts.len() >= 2 {
            let def = eq_parts[1..].join("=").trim().to_owned();
            (
                eq_parts[0].trim(),
                if def == "..." { None } else { Some(def) },
            )
        } else {
            (item, None)
        };
        let colon_parts = split_top_level(lhs, ':');
        let (name, annotation) = if colon_parts.len() >= 2 {
            let ann = colon_parts[1..].join(":").trim().to_owned();
            (colon_parts[0].trim(), Some(ann))
        } else {
            (lhs, None)
        };
        if !name.is_empty() {
            params.push(StubParamMeta {
                name: name.to_owned(),
                annotation,
                default_expr,
                is_posonly: false,
                is_kwonly: kwonly,
            });
        }
    }
    params
}

fn extract_following_docstring(
    lines: &[&str],
    start: usize,
    def_indent: usize,
) -> Option<(String, usize)> {
    let mut idx = start;
    while idx < lines.len() && lines[idx].trim().is_empty() {
        idx += 1;
    }
    if idx >= lines.len() {
        return None;
    }
    let line = lines[idx];
    let ind = line.len().saturating_sub(line.trim_start().len());
    if ind <= def_indent {
        return None;
    }
    let t = line.trim();
    let quote = if t.starts_with("\"\"\"") {
        "\"\"\""
    } else if t.starts_with("'''") {
        "'''"
    } else {
        return None;
    };
    let body = &t[3..];
    if let Some(end) = body.find(quote) {
        return Some((body[..end].trim().to_owned(), idx + 1));
    }
    let mut doc = String::from(body);
    idx += 1;
    while idx < lines.len() {
        let l = lines[idx].trim();
        if let Some(end) = l.find(quote) {
            if !doc.is_empty() && !l[..end].is_empty() {
                doc.push('\n');
            }
            doc.push_str(l[..end].trim());
            return Some((doc.trim().to_owned(), idx + 1));
        }
        if !doc.is_empty() {
            doc.push('\n');
        }
        doc.push_str(l);
        idx += 1;
    }
    Some((doc.trim().to_owned(), idx))
}

/// Parses CPython Argument Clinic (`/*[clinic input] ... [clinic start generated code]*/`) blocks.
pub fn parse_clinic_str(src: &str) -> StubMetadata {
    let mut meta = StubMetadata::default();
    let mut rest = src;

    while let Some(start_idx) = rest.find("/*[clinic input]") {
        let after_start = &rest[start_idx + "/*[clinic input]".len()..];
        let end_idx = after_start
            .find("[clinic start generated code]*/")
            .or_else(|| after_start.find("*/"))
            .unwrap_or(after_start.len());
        let block = &after_start[..end_idx];
        if let Some(fm) = parse_single_clinic_block(block) {
            meta.functions.insert(fm.qualname.clone(), fm);
        }
        rest = &after_start[end_idx..];
    }

    meta
}

fn parse_single_clinic_block(block: &str) -> Option<StubFuncMeta> {
    let mut lines = block.lines().peekable();
    let mut header_line = None;
    for l in lines.by_ref() {
        let t = l.trim();
        if t.is_empty() || t.starts_with("module ") || t.starts_with("class ") {
            continue;
        }
        header_line = Some(t);
        break;
    }
    let header = header_line?;
    // Header form: `mod.fn -> ret` or `mod.Class.method`
    let (raw_name, ret_ann) = if let Some((n, r)) = header.split_once("->") {
        (n.trim(), Some(r.trim().to_owned()))
    } else {
        (header.trim(), None)
    };
    // Strip leading module name if there are >= 2 dots or keep last 1-2 segments.
    let segs: Vec<&str> = raw_name.split('.').collect();
    let qualname = match segs.len() {
        0 => return None,
        1 => segs[0].to_owned(),
        2 => segs[1].to_owned(),
        _ => format!("{}.{}", segs[segs.len() - 2], segs[segs.len() - 1]),
    };

    let mut params: Vec<StubParamMeta> = Vec::new();
    let mut doc_lines: Vec<String> = Vec::new();
    let mut in_doc = false;
    let mut kwonly = false;
    let mut buf_pairs: Vec<(String, String)> = Vec::new();

    for l in lines {
        let t = l.trim();
        if !in_doc {
            if t.is_empty() {
                in_doc = true;
                continue;
            }
            if t == "/" {
                for p in &mut params {
                    p.is_posonly = true;
                }
                continue;
            }
            if t == "*" {
                kwonly = true;
                continue;
            }
            // Clinic param line: `name: type = default` (indented under header)
            if let Some((pname, rhs)) = t.split_once(':') {
                let pname = pname.trim();
                let (ann, def) = if let Some((a, d)) = rhs.split_once('=') {
                    (a.trim().to_owned(), Some(d.trim().to_owned()))
                } else {
                    (rhs.trim().to_owned(), None)
                };
                if ann.contains("buffer_len(")
                    && let Some(inner) = ann
                        .split("buffer_len(")
                        .nth(1)
                        .and_then(|s| s.split(')').next())
                {
                    buf_pairs.push((pname.to_owned(), inner.trim().to_owned()));
                }
                if !pname.is_empty() && !pname.contains(' ') {
                    params.push(StubParamMeta {
                        name: pname.to_owned(),
                        annotation: if ann.is_empty() { None } else { Some(ann) },
                        default_expr: def,
                        is_posonly: false,
                        is_kwonly: kwonly,
                    });
                }
            }
        } else {
            doc_lines.push(t.to_owned());
        }
    }

    let doc = {
        let joined = doc_lines.join("\n").trim().to_owned();
        if joined.is_empty() {
            None
        } else {
            Some(joined)
        }
    };

    Some(StubFuncMeta {
        qualname,
        doc,
        params,
        return_annotation: ret_ann,
        buffer_len_pairs: buf_pairs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pyi_and_clinic_metadata() {
        let pyi = r#"
# pyc: buffer_len(data, n)
def sum_buf(data: bytes, n: int = 0) -> float:
    """Sum buffer values."""
    ...

class Mesh:
    def scale(self, factor: float = 2.0) -> float:
        """Scale mesh volume."""
        ...
"#;
        let m = parse_pyi_str(pyi);
        let f = m.lookup("sum_buf");
        assert!(f.is_some());
        if let Some(f) = f {
            assert_eq!(f.doc.as_deref(), Some("Sum buffer values."));
            assert_eq!(f.params.len(), 2);
            assert_eq!(f.params[1].default_expr.as_deref(), Some("0"));
            assert_eq!(
                f.buffer_len_pairs,
                vec![("data".to_owned(), "n".to_owned())]
            );
        }
        let sc = m.lookup("geom::Mesh.scale");
        assert!(sc.is_some());
        if let Some(sc) = sc {
            assert_eq!(sc.params.len(), 1);
            assert_eq!(sc.params[0].name, "factor");
            assert_eq!(sc.params[0].default_expr.as_deref(), Some("2.0"));
        }

        let clinic = r#"
/*[clinic input]
geom.Mesh.volume -> float
    scale: double = 1.0

Return scaled mesh volume.
[clinic start generated code]*/
"#;
        let cm = parse_clinic_str(clinic);
        let vol = cm.lookup("Mesh.volume");
        assert!(vol.is_some());
        if let Some(vol) = vol {
            assert_eq!(vol.return_annotation.as_deref(), Some("float"));
            assert_eq!(vol.doc.as_deref(), Some("Return scaled mesh volume."));
            assert_eq!(vol.params.len(), 1);
            assert_eq!(vol.params[0].default_expr.as_deref(), Some("1.0"));
        }
    }
}
