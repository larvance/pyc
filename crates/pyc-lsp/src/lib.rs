//! Phase 45 Pure-Safe Language Server Protocol (LSP) Server for `pyc` (`pyc-lsp`).
//!
//! Zero external JSON/LSP dependencies and `#![deny(unsafe_code)]`.
//! Provides:
//! - Live syntax & semantic diagnostics (`textDocument/publishDiagnostics`)
//! - Static type inference & unboxing specialization hover info (`textDocument/hover`)
//! - Optimization remark inlay hints (`textDocument/inlayHint`) showing unboxed vs boxed functions
//! - Document outline symbols (`textDocument/documentSymbol`)

#![deny(unsafe_code)]

use std::fmt::Write as _;
use std::io::{BufRead, Write};

use pyc_ast::{Mod, Stmt};
use pyc_ir::{IrType, lower_module};
use pyc_opt::optimize_module;
use pyc_parser::{ParseOptions, parse_bytes};
use pyc_sema::analyze;
use pyc_source::{LineIndex, PythonVersion};
use rustc_hash::FxHashMap;

/// 0-based LSP position (`line`, `character`).
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct LspPos {
    pub line: u32,
    pub character: u32,
}

/// 0-based LSP range.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct LspRange {
    pub start: LspPos,
    pub end: LspPos,
}

/// Diagnostic emitted by `pyc-parser` or `pyc-sema`.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct LspDiagnostic {
    pub range: LspRange,
    pub severity: u32,
    pub message: String,
}

/// Outline symbol extracted from the AST (`Function` or `Class`).
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct LspSymbol {
    pub name: String,
    /// LSP SymbolKind (`12` = Function, `5` = Class).
    pub kind: u32,
    pub range: LspRange,
    pub selection_range: LspRange,
    pub inferred_summary: Option<String>,
    pub is_unboxed: bool,
}

/// Complete live analysis snapshot for one open Python document.
#[derive(Clone, Debug)]
pub struct DocumentAnalysis {
    pub uri: String,
    pub text: String,
    pub diagnostics: Vec<LspDiagnostic>,
    pub symbols: Vec<LspSymbol>,
}

/// Analyzes a Python document via `pyc-parser` -> `pyc-sema` -> `pyc-ir` -> `pyc-opt`.
pub fn analyze_document(uri: &str, text: &str) -> DocumentAnalysis {
    let line_index = LineIndex::new(text);
    let parsed = parse_bytes(
        text.as_bytes(),
        ParseOptions {
            version: PythonVersion::Py314,
            ..ParseOptions::default()
        },
    );

    let to_range = |r: pyc_source::TextRange| -> LspRange {
        let s = line_index.line_col(r.start());
        let e = line_index.line_col(r.end());
        LspRange {
            start: LspPos {
                line: s.line.saturating_sub(1),
                character: s.col,
            },
            end: LspPos {
                line: e.line.saturating_sub(1),
                character: e.col,
            },
        }
    };

    let mut diagnostics: Vec<LspDiagnostic> = parsed
        .diagnostics
        .iter()
        .map(|d| LspDiagnostic {
            range: to_range(d.primary_span),
            severity: 1, // Error
            message: d.message.clone(),
        })
        .collect();

    let mut fn_remarks: FxHashMap<String, (String, bool)> = FxHashMap::default();
    if parsed.diagnostics.is_empty() {
        let sema = analyze(&parsed.module, &parsed.interner);
        for d in &sema.diagnostics {
            diagnostics.push(LspDiagnostic {
                range: to_range(d.primary_span),
                severity: 1,
                message: d.message.clone(),
            });
        }
        if sema.diagnostics.is_empty() {
            let mut ir = lower_module("lsp_doc", &parsed.module, &parsed.interner, &sema);
            optimize_module(&mut ir);
            for func in &ir.functions {
                if func.name == "<module>" {
                    continue;
                }
                let base_name = func
                    .name
                    .split('$')
                    .next()
                    .unwrap_or(func.name.as_str())
                    .to_owned();
                let params: Vec<&str> = func.param_types.iter().map(|t| ir_type_str(*t)).collect();
                let ret = ir_type_str(func.return_type);
                let has_unboxed = func.is_specialized
                    || func.return_type != IrType::Dyn
                    || func.param_types.iter().any(|&t| t != IrType::Dyn);
                let tag = if has_unboxed {
                    "unboxed/specialized"
                } else {
                    "boxed Dyn"
                };
                let summary = format!("({}) -> {} [{}]", params.join(", "), ret, tag);
                let replace = fn_remarks
                    .get(&base_name)
                    .is_none_or(|(_, prev_unboxed)| !*prev_unboxed && has_unboxed);
                if replace {
                    fn_remarks.insert(base_name, (summary, has_unboxed));
                }
            }
        }
    }

    let mut symbols = Vec::new();
    if let Mod::Module(m) = &parsed.module {
        collect_symbols(
            &m.body,
            &parsed.interner,
            &to_range,
            &fn_remarks,
            &mut symbols,
        );
    }

    DocumentAnalysis {
        uri: uri.to_owned(),
        text: text.to_owned(),
        diagnostics,
        symbols,
    }
}

fn ir_type_str(ty: IrType) -> &'static str {
    match ty {
        IrType::Int64 => "i64",
        IrType::Float64 => "f64",
        IrType::Bool => "bool",
        IrType::Dyn => "Dyn",
    }
}

fn collect_symbols(
    stmts: &[Stmt],
    interner: &pyc_source::Interner,
    to_range: &dyn Fn(pyc_source::TextRange) -> LspRange,
    fn_remarks: &FxHashMap<String, (String, bool)>,
    out: &mut Vec<LspSymbol>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDef(f) => {
                let name = interner.resolve(f.name).to_owned();
                let (inferred_summary, is_unboxed) = fn_remarks
                    .get(&name)
                    .map(|(s, u)| (Some(s.clone()), *u))
                    .unwrap_or((None, false));
                out.push(LspSymbol {
                    name,
                    kind: 12, // Function
                    range: to_range(f.range),
                    selection_range: to_range(f.name_range),
                    inferred_summary,
                    is_unboxed,
                });
            }
            Stmt::ClassDef(c) => {
                let name = interner.resolve(c.name).to_owned();
                out.push(LspSymbol {
                    name,
                    kind: 5, // Class
                    range: to_range(c.range),
                    selection_range: to_range(c.name_range),
                    inferred_summary: None,
                    is_unboxed: false,
                });
                collect_symbols(&c.body, interner, to_range, fn_remarks, out);
            }
            _ => {}
        }
    }
}

// =========================================================================
// Minimal Pure-Safe JSON Parser & Serializer (Zero External Dependencies)
// =========================================================================

#[derive(Clone, Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        if let Self::Obj(pairs) = self {
            pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }

    fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    fn as_i64(&self) -> Option<i64> {
        if let Self::Num(n) = self {
            Some(*n)
        } else {
            None
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        if let Self::Arr(a) = self {
            Some(a.as_slice())
        } else {
            None
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn parse(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err("unexpected end of JSON".to_owned());
        };
        match b {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => self.parse_lit(b"true", JsonVal::Bool(true)),
            b'f' => self.parse_lit(b"false", JsonVal::Bool(false)),
            b'n' => self.parse_lit(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            other => Err(format!(
                "unexpected JSON byte 0x{other:02x} at {}",
                self.pos
            )),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at {}", self.pos))
        }
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 number".to_owned())?;
        let n = s
            .parse::<i64>()
            .or_else(|_| s.parse::<f64>().map(|f| f as i64))
            .map_err(|_| format!("invalid JSON number '{s}'"))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("expected '\"'".to_owned());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err("unterminated escape".to_owned());
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err("short \\u escape".to_owned());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| "invalid \\u hex".to_owned())?;
                        let cp =
                            u32::from_str_radix(hex, 16).map_err(|_| "bad \\u hex".to_owned())?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid UTF-8 in string".to_owned())?;
                let Some(ch) = rest.chars().next() else {
                    break;
                };
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Ok(JsonVal::Arr(items));
            }
            items.push(self.parse()?);
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b',') {
                self.pos += 1;
            } else if self.bytes.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Ok(JsonVal::Arr(items));
            } else {
                return Err("expected ',' or ']' in JSON array".to_owned());
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut pairs = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Ok(JsonVal::Obj(pairs));
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err("expected ':' in JSON object".to_owned());
            }
            self.pos += 1;
            let val = self.parse()?;
            pairs.push((key, val));
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b',') {
                self.pos += 1;
            } else if self.bytes.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Ok(JsonVal::Obj(pairs));
            } else {
                return Err("expected ',' or '}' in JSON object".to_owned());
            }
        }
    }
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_id(id: Option<&JsonVal>) -> String {
    match id {
        Some(JsonVal::Num(n)) => n.to_string(),
        Some(JsonVal::Str(s)) => json_quote(s),
        _ => "null".to_owned(),
    }
}

fn format_range(r: LspRange) -> String {
    format!(
        "{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}}",
        r.start.line, r.start.character, r.end.line, r.end.character
    )
}

// =========================================================================
// Stateful LSP Server Engine & Stdio Transport
// =========================================================================

/// Stateful `pyc-lsp` language server handling JSON-RPC 2.0 requests and notifications.
#[derive(Default, Debug)]
pub struct LspServer {
    docs: FxHashMap<String, DocumentAnalysis>,
    shutdown_requested: bool,
    should_exit: bool,
}

impl LspServer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn should_exit(&self) -> bool {
        self.should_exit
    }

    pub fn document(&self, uri: &str) -> Option<&DocumentAnalysis> {
        self.docs.get(uri)
    }

    /// Processes a single JSON-RPC 2.0 message body and returns zero or more outbound JSON-RPC
    /// responses/notifications to emit to the client.
    pub fn handle_message(&mut self, body: &str) -> Result<Vec<String>, String> {
        let msg = JsonParser::new(body).parse()?;
        let method = msg.get("method").and_then(JsonVal::as_str).unwrap_or("");
        let id = msg.get("id");
        let params = msg.get("params");

        match method {
            "initialize" => {
                let resp = format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"capabilities\":{{\"textDocumentSync\":1,\"hoverProvider\":true,\"inlayHintProvider\":true,\"documentSymbolProvider\":true}},\"serverInfo\":{{\"name\":\"pyc-lsp\",\"version\":\"{}\"}}}}}}",
                    format_id(id),
                    env!("CARGO_PKG_VERSION")
                );
                Ok(vec![resp])
            }
            "initialized" => Ok(Vec::new()),
            "shutdown" => {
                self.shutdown_requested = true;
                Ok(vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":null}}",
                    format_id(id)
                )])
            }
            "exit" => {
                self.should_exit = true;
                Ok(Vec::new())
            }
            "textDocument/didOpen" => {
                let td = params.and_then(|p| p.get("textDocument"));
                let uri = td
                    .and_then(|t| t.get("uri"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let text = td
                    .and_then(|t| t.get("text"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let analysis = analyze_document(uri, text);
                let notif = render_publish_diagnostics(&analysis);
                self.docs.insert(uri.to_owned(), analysis);
                Ok(vec![notif])
            }
            "textDocument/didChange" => {
                let uri = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|t| t.get("uri"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let text = params
                    .and_then(|p| p.get("contentChanges"))
                    .and_then(JsonVal::as_arr)
                    .and_then(|arr| arr.last())
                    .and_then(|c| c.get("text"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let analysis = analyze_document(uri, text);
                let notif = render_publish_diagnostics(&analysis);
                self.docs.insert(uri.to_owned(), analysis);
                Ok(vec![notif])
            }
            "textDocument/didClose" => {
                if let Some(uri) = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|t| t.get("uri"))
                    .and_then(JsonVal::as_str)
                {
                    self.docs.remove(uri);
                }
                Ok(Vec::new())
            }
            "textDocument/hover" => {
                let uri = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|t| t.get("uri"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let line = params
                    .and_then(|p| p.get("position"))
                    .and_then(|pos| pos.get("line"))
                    .and_then(JsonVal::as_i64)
                    .unwrap_or(0) as u32;
                let result = self.render_hover(uri, line);
                Ok(vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{result}}}",
                    format_id(id)
                )])
            }
            "textDocument/inlayHint" => {
                let uri = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|t| t.get("uri"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let result = self.render_inlay_hints(uri);
                Ok(vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{result}}}",
                    format_id(id)
                )])
            }
            "textDocument/documentSymbol" => {
                let uri = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|t| t.get("uri"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let result = self.render_document_symbols(uri);
                Ok(vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{result}}}",
                    format_id(id)
                )])
            }
            _ => {
                if id.is_some() {
                    Ok(vec![format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":null}}",
                        format_id(id)
                    )])
                } else {
                    Ok(Vec::new())
                }
            }
        }
    }

    fn render_hover(&self, uri: &str, line: u32) -> String {
        let Some(doc) = self.docs.get(uri) else {
            return "null".to_owned();
        };
        let sym = doc
            .symbols
            .iter()
            .find(|s| s.selection_range.start.line == line)
            .or_else(|| {
                doc.symbols
                    .iter()
                    .find(|s| line >= s.range.start.line && line <= s.range.end.line)
            });
        let Some(sym) = sym else {
            return "null".to_owned();
        };
        let md = match &sym.inferred_summary {
            Some(summary) => format!("```python\ndef {}{}\n```", sym.name, summary),
            None if sym.kind == 5 => format!("```python\nclass {}\n```", sym.name),
            None => format!("```python\ndef {}(...)\n```", sym.name),
        };
        format!(
            "{{\"contents\":{{\"kind\":\"markdown\",\"value\":{}}},\"range\":{}}}",
            json_quote(&md),
            format_range(sym.selection_range)
        )
    }

    fn render_inlay_hints(&self, uri: &str) -> String {
        let Some(doc) = self.docs.get(uri) else {
            return "[]".to_owned();
        };
        let mut items = Vec::new();
        for sym in &doc.symbols {
            if let Some(ref summary) = sym.inferred_summary {
                items.push(format!(
                    "{{\"position\":{{\"line\":{},\"character\":{}}},\"label\":{},\"kind\":1,\"paddingLeft\":true}}",
                    sym.selection_range.end.line,
                    sym.selection_range.end.character,
                    json_quote(&format!(" /* pyc: {summary} */"))
                ));
            }
        }
        format!("[{}]", items.join(","))
    }

    fn render_document_symbols(&self, uri: &str) -> String {
        let Some(doc) = self.docs.get(uri) else {
            return "[]".to_owned();
        };
        let mut items = Vec::new();
        for sym in &doc.symbols {
            let detail = sym.inferred_summary.as_deref().unwrap_or("");
            items.push(format!(
                "{{\"name\":{},\"detail\":{},\"kind\":{},\"range\":{},\"selectionRange\":{}}}",
                json_quote(&sym.name),
                json_quote(detail),
                sym.kind,
                format_range(sym.range),
                format_range(sym.selection_range)
            ));
        }
        format!("[{}]", items.join(","))
    }
}

fn render_publish_diagnostics(doc: &DocumentAnalysis) -> String {
    let mut items = Vec::new();
    for d in &doc.diagnostics {
        items.push(format!(
            "{{\"range\":{},\"severity\":{},\"source\":\"pyc\",\"message\":{}}}",
            format_range(d.range),
            d.severity,
            json_quote(&d.message)
        ));
    }
    format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":{},\"diagnostics\":[{}]}}}}",
        json_quote(&doc.uri),
        items.join(",")
    )
}

/// Reads one `Content-Length`-framed LSP message from `reader`. Returns `Ok(None)` on clean EOF.
pub fn read_lsp_message<R: BufRead>(reader: &mut R) -> Result<Option<String>, String> {
    let mut content_len: Option<usize> = None;
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("LSP read error: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.eq_ignore_ascii_case("Content-Length")
        {
            let len = v
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid Content-Length '{v}': {e}"))?;
            content_len = Some(len);
        }
    }
    let Some(len) = content_len else {
        return Err("missing Content-Length header in LSP message".to_owned());
    };
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("failed reading {len}-byte LSP body: {e}"))?;
    String::from_utf8(buf)
        .map(Some)
        .map_err(|e| format!("invalid UTF-8 LSP body: {e}"))
}

/// Writes one `Content-Length`-framed LSP JSON-RPC message to `writer`.
pub fn write_lsp_message<W: Write>(writer: &mut W, body: &str) -> Result<(), String> {
    write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)
        .map_err(|e| format!("LSP write error: {e}"))?;
    writer.flush().map_err(|e| format!("LSP flush error: {e}"))
}

/// Runs the JSON-RPC 2.0 stdio LSP loop until `exit` or EOF.
pub fn run_stdio_loop<R: BufRead, W: Write>(reader: &mut R, writer: &mut W) -> Result<(), String> {
    let mut server = LspServer::new();
    while !server.should_exit() {
        let Some(body) = read_lsp_message(reader)? else {
            break;
        };
        let responses = server.handle_message(&body)?;
        for resp in responses {
            write_lsp_message(writer, &resp)?;
        }
    }
    Ok(())
}
