//! Phase 39 `pyc-cc` 3.0 — `pybind11` (`PYBIND11_MODULE`) and `nanobind` (`NB_MODULE`)
//! C++ fast-path dual-entry extraction.
//!
//! Parses `m.def("name", &fn)` and `m.def("name", [](...) { ... })` registrations inside
//! `PYBIND11_MODULE` / `NB_MODULE` blocks, leaving the original module initialization untouched
//! for dynamic CPython/C-API callers while synthesizing exported `extern "C"` unboxed fast entries
//! (`__pyc_unboxed_<name>`) for scalar and contiguous buffer (`std::span`, `py::array_t`,
//! `nb::ndarray`) kernels.

use std::fmt::Write as _;

use pyc_bindgen::NativeToken;

use crate::extract::{Abi, Extraction, KernelParam, SkippedKernel, UnboxedEntry};

#[derive(Debug, Clone)]
enum CppParamKind {
    Scalar {
        c_type: String,
        token: NativeToken,
    },
    Span {
        elem_c: String,
        is_const: bool,
        token: NativeToken,
    },
    ArrayView {
        orig_type: String,
        elem_c: String,
        is_const: bool,
        token: NativeToken,
    },
}

#[derive(Debug, Clone)]
struct CppParam {
    name: String,
    raw_type: String,
    kind: CppParamKind,
}

#[derive(Debug, Clone)]
struct CppFnSig {
    name: String,
    ret_c: String,
    ret_tok: NativeToken,
    params: Vec<CppParam>,
}

/// Detects `PYBIND11_MODULE(mod, m)` or `NB_MODULE(mod, m)` and returns `(Abi, module_name)`.
pub fn detect_cpp_module(src: &str) -> Option<(Abi, String)> {
    for (macro_name, abi) in [
        ("PYBIND11_MODULE(", Abi::Pybind11),
        ("NB_MODULE(", Abi::Nanobind),
    ] {
        if let Some(at) = find_outside_comments_strings(src, macro_name) {
            let rest = &src[at + macro_name.len()..];
            let mod_name: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !mod_name.is_empty() {
                return Some((abi, mod_name));
            }
        }
    }
    None
}

fn find_outside_comments_strings(src: &str, needle: &str) -> Option<usize> {
    let b = src.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > b.len() {
        return None;
    }
    let mut i = 0;
    while i + nb.len() <= b.len() {
        if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        if b[i] == b'"' || b[i] == b'\'' {
            let q = b[i];
            i += 1;
            while i < b.len() && b[i] != q {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
            continue;
        }
        if &b[i..i + nb.len()] == nb {
            let prev_ok = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
            if prev_ok {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Finds the matching closing delimiter (`)`, `}`, `]`, `>`) starting at `open_pos` (which holds `open_ch`).
fn find_matching(src: &str, open_pos: usize, open_ch: u8, close_ch: u8) -> Option<usize> {
    let b = src.as_bytes();
    if b.get(open_pos) != Some(&open_ch) {
        return None;
    }
    let mut depth = 0i32;
    let mut i = open_pos;
    while i < b.len() {
        if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        if b[i] == b'"' || b[i] == b'\'' {
            let q = b[i];
            i += 1;
            while i < b.len() && b[i] != q {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
            continue;
        }
        if b[i] == open_ch {
            depth += 1;
        } else if b[i] == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Splits top-level comma-separated items respecting `()`, `{}`, `[]`, `<>`, and quotes.
fn split_top_level(s: &str) -> Vec<&str> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut paren = 0i32;
    let mut brace = 0i32;
    let mut bracket = 0i32;
    let mut angle = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'"' || b[i] == b'\'' {
            let q = b[i];
            i += 1;
            while i < b.len() && b[i] != q {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'(' => paren += 1,
            b')' => paren -= 1,
            b'{' => brace += 1,
            b'}' => brace -= 1,
            b'[' => bracket += 1,
            b']' => bracket -= 1,
            b'<' if paren == 0 && brace == 0 => angle += 1,
            b'>' if paren == 0 && brace == 0 && angle > 0 => angle -= 1,
            b',' if paren == 0 && brace == 0 && bracket == 0 && angle == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < s.len() {
        let tail = s[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_scalar_type(ty: &str) -> Option<(String, NativeToken)> {
    let t = normalize_ws(ty);
    let t = t.trim_start_matches("const ").trim();
    match t {
        "double" => Some(("double".into(), NativeToken::F64)),
        "float" => Some(("float".into(), NativeToken::F32)),
        "bool" => Some(("bool".into(), NativeToken::Bool)),
        "int" | "int32_t" | "std::int32_t" | "signed int" => {
            Some(("int32_t".into(), NativeToken::I32))
        }
        "unsigned int" | "uint32_t" | "std::uint32_t" => {
            Some(("uint32_t".into(), NativeToken::U32))
        }
        "long" | "long long" | "int64_t" | "std::int64_t" | "Py_ssize_t" | "ssize_t"
        | "ptrdiff_t" | "std::ptrdiff_t" => Some(("int64_t".into(), NativeToken::I64)),
        "unsigned long" | "unsigned long long" | "uint64_t" | "std::uint64_t" | "size_t"
        | "std::size_t" => Some(("uint64_t".into(), NativeToken::U64)),
        "void" => Some(("void".into(), NativeToken::Void)),
        _ => None,
    }
}

fn buf_token_for_elem(elem: &str) -> Option<(String, bool, NativeToken)> {
    let e = normalize_ws(elem);
    let is_const = e.starts_with("const ") || e.ends_with(" const");
    let base = e.strip_prefix("const ").unwrap_or(&e);
    let base = base.strip_suffix(" const").unwrap_or(base).trim();
    let (c_ty, tok) = match base {
        "double" => ("double", NativeToken::BufF64),
        "float" => ("float", NativeToken::BufF32),
        "int64_t" | "std::int64_t" | "long long" | "long" => ("int64_t", NativeToken::BufI64),
        "int32_t" | "std::int32_t" | "int" => ("int32_t", NativeToken::BufI32),
        "uint8_t" | "std::uint8_t" | "unsigned char" => ("uint8_t", NativeToken::BufU8),
        _ => return None,
    };
    Some((c_ty.to_owned(), is_const, tok))
}

fn parse_cpp_param(param_decl: &str, idx: usize) -> Result<CppParam, String> {
    let cleaned = param_decl.split('=').next().unwrap_or(param_decl).trim();
    if cleaned.is_empty() || cleaned == "void" {
        return Err("empty parameter".into());
    }
    // Split trailing identifier name from type (e.g. `std::span<const double> x` or `const py::array_t<double>& a`).
    let mut name_start = cleaned.len();
    for (i, ch) in cleaned.char_indices().rev() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            name_start = i;
        } else {
            break;
        }
    }
    let (ty_part, name_part) = if name_start < cleaned.len() && name_start > 0 {
        let candidate_ty = cleaned[..name_start].trim();
        let candidate_name = cleaned[name_start..].trim();
        if !candidate_ty.is_empty()
            && !matches!(
                candidate_name,
                "int" | "long" | "double" | "float" | "bool" | "char" | "unsigned" | "signed"
            )
        {
            (candidate_ty, candidate_name.to_owned())
        } else {
            (cleaned, format!("arg{idx}"))
        }
    } else {
        (cleaned, format!("arg{idx}"))
    };

    let raw_type = normalize_ws(ty_part);
    if let Some((c_type, token)) = parse_scalar_type(&raw_type) {
        if token == NativeToken::Void {
            return Err("void parameter".into());
        }
        return Ok(CppParam {
            name: name_part,
            raw_type,
            kind: CppParamKind::Scalar { c_type, token },
        });
    }

    // Check `std::span<T>` (with optional const/&).
    let stripped_ref = raw_type
        .trim_end_matches('&')
        .trim()
        .trim_start_matches("const ")
        .trim();
    if let Some(inner) = stripped_ref
        .strip_prefix("std::span<")
        .or_else(|| stripped_ref.strip_prefix("span<"))
        && let Some(inner) = inner.strip_suffix('>')
    {
        let elem = split_top_level(inner).first().copied().unwrap_or(inner);
        let (elem_c, is_const, token) =
            buf_token_for_elem(elem).ok_or_else(|| format!("unsupported span element `{elem}`"))?;
        return Ok(CppParam {
            name: name_part,
            raw_type,
            kind: CppParamKind::Span {
                elem_c,
                is_const,
                token,
            },
        });
    }

    // Check `py::array_t<T>`, `pybind11::array_t<T>`, `nb::ndarray<...>`, `nanobind::ndarray<...>`.
    for prefix in [
        "py::array_t<",
        "pybind11::array_t<",
        "nb::ndarray<",
        "nanobind::ndarray<",
    ] {
        if let Some(inner) = stripped_ref.strip_prefix(prefix)
            && let Some(inner) = inner.strip_suffix('>')
        {
            // Find the scalar element type among template parameters (e.g. `nb::ndarray<double, nb::c_contig>`).
            let mut found = None;
            for arg in split_top_level(inner) {
                if let Some(info) = buf_token_for_elem(arg) {
                    found = Some(info);
                    break;
                }
            }
            let (elem_c, is_const, token) =
                found.ok_or_else(|| format!("unsupported array/ndarray template `{raw_type}`"))?;
            let outer_const = is_const || raw_type.starts_with("const ");
            return Ok(CppParam {
                name: name_part,
                raw_type: raw_type.clone(),
                kind: CppParamKind::ArrayView {
                    orig_type: stripped_ref.to_owned(),
                    elem_c,
                    is_const: outer_const,
                    token,
                },
            });
        }
    }

    Err(format!("unsupported C++ parameter type `{raw_type}`"))
}

fn parse_cpp_params(plist: &str) -> Result<Vec<CppParam>, String> {
    let trimmed = plist.trim();
    if trimmed.is_empty() || trimmed == "void" {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for (idx, item) in split_top_level(trimmed).into_iter().enumerate() {
        out.push(parse_cpp_param(item, idx)?);
    }
    Ok(out)
}

/// Searches `src` for a C++ free function definition `<ret> [qual::]<fn_name>(<params>) { ... }`.
fn find_cpp_function_sig(src: &str, fn_name: &str) -> Option<CppFnSig> {
    let bare = fn_name.rsplit("::").next().unwrap_or(fn_name);
    let mut search_from = 0usize;
    let b = src.as_bytes();
    while let Some(rel) = src[search_from..].find(bare) {
        let pos = search_from + rel;
        search_from = pos + bare.len();
        let before_ok = pos == 0 || !(b[pos - 1].is_ascii_alphanumeric() || b[pos - 1] == b'_');
        if !before_ok {
            continue;
        }
        let after = pos + bare.len();
        let mut p = after;
        while p < b.len() && b[p].is_ascii_whitespace() {
            p += 1;
        }
        if b.get(p) != Some(&b'(') {
            continue;
        }
        let Some(close_paren) = find_matching(src, p, b'(', b')') else {
            continue;
        };
        let mut after_paren = close_paren + 1;
        while after_paren < b.len() && b[after_paren].is_ascii_whitespace() {
            after_paren += 1;
        }
        // Skip optional `noexcept` / `const`.
        let tail = &src[after_paren..];
        let mut brace_scan = after_paren;
        for kw in ["noexcept", "const"] {
            if let Some(rest) = tail.strip_prefix(kw) {
                brace_scan = after_paren + kw.len();
                while brace_scan < b.len() && b[brace_scan].is_ascii_whitespace() {
                    brace_scan += 1;
                }
                let _ = rest;
            }
        }
        // Must be followed by `{` (function definition, not call!).
        if b.get(brace_scan) != Some(&b'{') {
            continue;
        }
        // Extract return type immediately preceding `pos` on the same declaration header.
        let header_start = src[..pos].rfind([';', '}', '{', '\n']).map_or(0, |k| k + 1);
        let mut ret_str = src[header_start..pos].trim();
        for qual in ["static ", "inline ", "extern \"C\" ", "constexpr "] {
            while let Some(r) = ret_str.strip_prefix(qual) {
                ret_str = r.trim();
            }
        }
        if ret_str.is_empty() {
            continue;
        }
        let Some((ret_c, ret_tok)) = parse_scalar_type(ret_str) else {
            continue;
        };
        let params_src = &src[p + 1..close_paren];
        let Ok(params) = parse_cpp_params(params_src) else {
            continue;
        };
        return Some(CppFnSig {
            name: fn_name.to_owned(),
            ret_c,
            ret_tok,
            params,
        });
    }
    None
}

fn to_kernel_params(params: &[CppParam]) -> Vec<KernelParam> {
    let mut out = Vec::new();
    for p in params {
        match &p.kind {
            CppParamKind::Scalar { c_type, token } => {
                out.push(KernelParam {
                    name: p.name.clone(),
                    py_name: p.name.clone(),
                    c_type: c_type.clone(),
                    token: *token,
                    is_derived_len: false,
                });
            }
            CppParamKind::Span {
                elem_c,
                is_const,
                token,
            }
            | CppParamKind::ArrayView {
                elem_c,
                is_const,
                token,
                ..
            } => {
                let ptr_ty = if *is_const {
                    format!("const {elem_c} *")
                } else {
                    format!("{elem_c} *")
                };
                out.push(KernelParam {
                    name: format!("__buf_{}", p.name),
                    py_name: p.name.clone(),
                    c_type: ptr_ty,
                    token: *token,
                    is_derived_len: false,
                });
                out.push(KernelParam {
                    name: format!("__len_{}", p.name),
                    py_name: p.name.clone(),
                    c_type: "int64_t".to_owned(),
                    token: NativeToken::I64,
                    is_derived_len: true,
                });
            }
        }
    }
    out
}

fn c_param_list(params: &[KernelParam]) -> String {
    if params.is_empty() {
        return "void".to_owned();
    }
    params
        .iter()
        .map(|p| format!("{} {}", p.c_type, p.name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Extracts dual-entry `extern "C"` unboxed fast paths from a `pybind11` or `nanobind` C++ file.
pub fn extract_cpp_bindings(text: &str, abi: Abi) -> Result<Extraction, String> {
    let macro_name = match abi {
        Abi::Pybind11 => "PYBIND11_MODULE(",
        Abi::Nanobind => "NB_MODULE(",
        _ => return Err("not a pybind11/nanobind module".into()),
    };
    let Some(macro_pos) = find_outside_comments_strings(text, macro_name) else {
        return Err(format!("missing {macro_name} declaration"));
    };
    let open_paren = macro_pos + macro_name.len() - 1;
    let close_paren =
        find_matching(text, open_paren, b'(', b')').ok_or("unterminated module macro header")?;
    let header_args = split_top_level(&text[open_paren + 1..close_paren]);
    let mod_var = header_args
        .get(1)
        .copied()
        .ok_or("missing module parameter in module macro")?
        .trim();

    let mut brace_pos = close_paren + 1;
    let bytes = text.as_bytes();
    while brace_pos < bytes.len() && bytes[brace_pos].is_ascii_whitespace() {
        brace_pos += 1;
    }
    let body_close =
        find_matching(text, brace_pos, b'{', b'}').ok_or("unterminated module body")?;
    let mod_body = &text[brace_pos + 1..body_close];

    let def_needle = format!("{mod_var}.def(");
    let mut entries = Vec::new();
    let mut skipped = Vec::new();
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut appended = String::new();

    let mut cursor = 0usize;
    while let Some(rel) = find_outside_comments_strings(&mod_body[cursor..], &def_needle) {
        let abs_def = brace_pos + 1 + cursor + rel;
        let def_open = abs_def + def_needle.len() - 1;
        let Some(def_close) = find_matching(text, def_open, b'(', b')') else {
            break;
        };
        cursor = (def_close + 1).saturating_sub(brace_pos + 1);

        let args_slice = &text[def_open + 1..def_close];
        let args = split_top_level(args_slice);
        if args.len() < 2 {
            continue;
        }
        let raw_name = args[0].trim();
        let Some(py_name) = raw_name.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
            continue;
        };
        let target = args[1].trim();
        let target_offset_in_args = args_slice.find(target).unwrap_or(0);
        let target_abs_start = def_open + 1 + target_offset_in_args;
        let target_abs_end = target_abs_start + target.len();

        if target.starts_with('[') {
            // Inline C++ lambda: `[...](params) [-> Ret] { body }`
            let Some(l_paren) = target.find('(') else {
                skipped.push(SkippedKernel {
                    name: py_name.to_owned(),
                    reason: "lambda missing parameter list".into(),
                });
                continue;
            };
            let Some(r_paren) = find_matching(target, l_paren, b'(', b')') else {
                skipped.push(SkippedKernel {
                    name: py_name.to_owned(),
                    reason: "unterminated lambda parameter list".into(),
                });
                continue;
            };
            let Some(l_brace) = target[r_paren + 1..].find('{').map(|o| r_paren + 1 + o) else {
                skipped.push(SkippedKernel {
                    name: py_name.to_owned(),
                    reason: "lambda missing body".into(),
                });
                continue;
            };
            let Some(r_brace) = find_matching(target, l_brace, b'{', b'}') else {
                skipped.push(SkippedKernel {
                    name: py_name.to_owned(),
                    reason: "unterminated lambda body".into(),
                });
                continue;
            };

            let params = match parse_cpp_params(&target[l_paren + 1..r_paren]) {
                Ok(p) => p,
                Err(reason) => {
                    skipped.push(SkippedKernel {
                        name: py_name.to_owned(),
                        reason,
                    });
                    continue;
                }
            };
            let after_paren = target[r_paren + 1..l_brace].trim();
            let (ret_c, ret_tok) = if let Some(rt) = after_paren.strip_prefix("->") {
                match parse_scalar_type(rt.trim()) {
                    Some(pair) => pair,
                    None => {
                        skipped.push(SkippedKernel {
                            name: py_name.to_owned(),
                            reason: format!("unsupported lambda return type `{}`", rt.trim()),
                        });
                        continue;
                    }
                }
            } else {
                // Infer void if no `return <expr>;` exists, otherwise double.
                let lbody = &target[l_brace + 1..r_brace];
                if lbody.contains("return ") {
                    ("double".to_owned(), NativeToken::F64)
                } else {
                    ("void".to_owned(), NativeToken::Void)
                }
            };

            // Instrument boxed lambda entry with counter increment.
            let body_brace_abs = target_abs_start + l_brace + 1;
            edits.push((
                body_brace_abs,
                body_brace_abs,
                " __pyc_cc_boxed_calls_v++;".to_owned(),
            ));

            let kparams = to_kernel_params(&params);
            let plist = c_param_list(&kparams);
            let symbol = format!("__pyc_unboxed_{py_name}");
            let mut preamble = String::new();
            for p in &params {
                match &p.kind {
                    CppParamKind::Scalar { .. } => {}
                    CppParamKind::Span {
                        elem_c, is_const, ..
                    } => {
                        let c_kw = if *is_const { "const " } else { "" };
                        let _ = writeln!(
                            preamble,
                            "    std::span<{c_kw}{elem_c}> {0}(__buf_{0}, static_cast<size_t>(__len_{0}));",
                            p.name
                        );
                    }
                    CppParamKind::ArrayView {
                        elem_c, is_const, ..
                    } => {
                        let c_kw = if *is_const { "const " } else { "" };
                        let _ = writeln!(
                            preamble,
                            "    struct __pyc_view_{0} {{ {1}{2} *_p; size_t _n; {1}{2} *data() const {{ return _p; }} {1}{2} *mutable_data() const {{ return _p; }} size_t size() const {{ return _n; }} }}; __pyc_view_{0} {0}{{ __buf_{0}, static_cast<size_t>(__len_{0}) }};",
                            p.name, c_kw, elem_c
                        );
                    }
                }
            }
            let lbody = &target[l_brace + 1..r_brace];
            let _ = writeln!(
                appended,
                "\nextern \"C\" __attribute__((visibility(\"default\")))\n{ret_c} {symbol}({plist}) {{\n{preamble}{lbody}\n}}"
            );
            entries.push(UnboxedEntry {
                c_name: py_name.to_owned(),
                py_name: py_name.to_owned(),
                symbol,
                params: kparams,
                ret_c_type: ret_c,
                ret: ret_tok,
                abi,
            });
        } else {
            // Named function pointer `&cpp_fn` or `cpp_fn`.
            let fn_name = target.trim_start_matches('&').trim();
            if fn_name.is_empty()
                || !fn_name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
            {
                skipped.push(SkippedKernel {
                    name: py_name.to_owned(),
                    reason: format!("unsupported binding target `{target}`"),
                });
                continue;
            }
            let Some(sig) = find_cpp_function_sig(text, fn_name) else {
                skipped.push(SkippedKernel {
                    name: py_name.to_owned(),
                    reason: format!("could not resolve scalar/buffer signature of `{fn_name}`"),
                });
                continue;
            };

            // Wrap boxed binding in `m.def` so dynamic calls increment `__pyc_cc_boxed_calls_v`.
            let boxed_plist: String = sig
                .params
                .iter()
                .map(|p| format!("{} {}", p.raw_type, p.name))
                .collect::<Vec<_>>()
                .join(", ");
            let boxed_args: String = sig
                .params
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let boxed_wrapper = if sig.ret_tok == NativeToken::Void {
                format!(
                    "[]({boxed_plist}) {{ __pyc_cc_boxed_calls_v++; {fn_name}({boxed_args}); }}"
                )
            } else {
                format!(
                    "[]({boxed_plist}) -> {} {{ __pyc_cc_boxed_calls_v++; return {fn_name}({boxed_args}); }}",
                    sig.ret_c
                )
            };
            edits.push((target_abs_start, target_abs_end, boxed_wrapper));

            // Emit unboxed `extern "C"` wrapper calling `fn_name(...)` directly!
            let kparams = to_kernel_params(&sig.params);
            let plist = c_param_list(&kparams);
            let symbol = format!("__pyc_unboxed_{py_name}");
            let mut call_args = Vec::new();
            for p in &sig.params {
                match &p.kind {
                    CppParamKind::Scalar { .. } => call_args.push(p.name.clone()),
                    CppParamKind::Span {
                        elem_c, is_const, ..
                    } => {
                        let c_kw = if *is_const { "const " } else { "" };
                        call_args.push(format!(
                            "std::span<{c_kw}{elem_c}>(__buf_{}, static_cast<size_t>(__len_{}))",
                            p.name, p.name
                        ));
                    }
                    CppParamKind::ArrayView { orig_type, .. } => {
                        call_args.push(format!(
                            "{orig_type}(__buf_{}, static_cast<size_t>(__len_{}))",
                            p.name, p.name
                        ));
                    }
                }
            }
            let call_expr = format!("{}({})", sig.name, call_args.join(", "));
            if sig.ret_tok == NativeToken::Void {
                let _ = writeln!(
                    appended,
                    "\nextern \"C\" __attribute__((visibility(\"default\")))\nvoid {symbol}({plist}) {{\n    {call_expr};\n}}"
                );
            } else {
                let _ = writeln!(
                    appended,
                    "\nextern \"C\" __attribute__((visibility(\"default\")))\n{} {symbol}({plist}) {{\n    return ({call_expr});\n}}",
                    sig.ret_c
                );
            }
            entries.push(UnboxedEntry {
                c_name: sig.name,
                py_name: py_name.to_owned(),
                symbol,
                params: kparams,
                ret_c_type: sig.ret_c,
                ret: sig.ret_tok,
                abi,
            });
        }
    }

    // Apply edits from end to start so byte offsets stay valid.
    edits.sort_by_key(|e| std::cmp::Reverse(e.0));
    let mut dual = text.to_owned();
    for (start, end, repl) in edits {
        if start <= end && dual.is_char_boundary(start) && dual.is_char_boundary(end) {
            dual.replace_range(start..end, &repl);
        }
    }

    if !entries.is_empty() || !skipped.is_empty() {
        dual.insert_str(
            0,
            "#include <cstdint>\n#include <cstddef>\nstatic long long __pyc_cc_boxed_calls_v = 0;\n",
        );
        dual.push_str(
            "\nextern \"C\" __attribute__((visibility(\"default\")))\nlong long pyc_cc_boxed_calls(void) { return __pyc_cc_boxed_calls_v; }\n\
             extern \"C\" __attribute__((visibility(\"default\")))\nvoid pyc_cc_reset_counters(void) { __pyc_cc_boxed_calls_v = 0; }\n",
        );
        dual.push_str(&appended);
    }

    Ok(Extraction {
        entries,
        skipped,
        dual_source: dual,
        warnings: Vec::new(),
    })
}
