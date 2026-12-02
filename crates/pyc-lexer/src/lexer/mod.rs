//! Multi-version single-pass Python 3.0–3.14 tokenizer.
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`), bounded zero-alloc indentation stack (`MAXINDENT=100`),
//! bracket stack (`MAXLEVEL=200`), PEP 701/750 nested f-string/t-string stack (`MAXFSTRINGLEVEL=150`,
//! `MAX_EXPR_NESTING=2/3`), Python 3.5–3.6 contextual `async`/`await` state machine, PEP 3131
//! Unicode identifiers (raw keyword matching before NFKC), `TYPE_COMMENT`/`TYPE_IGNORE`, and
//! `verify_end_of_number`.

use pyc_diagnostics::{Diagnostic, DiagnosticCode};
use pyc_source::{AsyncKeywordMode, ParseMode, PythonVersion, TextRange, TextSize};

use crate::token::{Token, TokenFlags, TokenKind};

mod literals;
mod tokens;

#[allow(unused_imports)]
use literals::*;
#[allow(unused_imports)]
pub use literals::{is_python_ident_continue, is_python_ident_start};

/// CPython `MAXINDENT` limit.
pub const MAX_INDENT: usize = 100;
/// CPython `MAXLEVEL` open-bracket nesting limit.
pub const MAX_BRACKET_LEVEL: usize = 200;
/// CPython `MAXFSTRINGLEVEL` nested f-string/t-string literal limit.
pub const MAX_FSTRING_LEVEL: usize = 150;
/// CPython `TABSIZE`.
const TAB_SIZE: u32 = 8;

/// Result of tokenizing a Python source buffer.
#[derive(Clone, Debug)]
pub struct LexResult {
    /// Complete token stream ending with [`TokenKind::Eof`].
    pub tokens: Vec<Token>,
    /// All lexical errors and warnings accumulated without panicking.
    pub diagnostics: Vec<Diagnostic>,
}

/// Tokenizes decoded UTF-8 `source` for the given target `version`, `mode`, and `type_comments` flag.
pub fn tokenize(
    source: &str,
    version: PythonVersion,
    mode: ParseMode,
    type_comments: bool,
) -> LexResult {
    let mut lexer = Lexer::new(source, version, mode, type_comments);
    lexer.lex_all();
    LexResult {
        tokens: lexer.tokens,
        diagnostics: lexer.diagnostics,
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Default, Debug)]
struct IndentLevel {
    col: u32,
    alt_col: u32,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum BracketKind {
    Paren,
    Bracket,
    Brace,
}

impl BracketKind {
    const fn open_char(self) -> char {
        match self {
            Self::Paren => '(',
            Self::Bracket => '[',
            Self::Brace => '{',
        }
    }

    const fn close_char(self) -> char {
        match self {
            Self::Paren => ')',
            Self::Bracket => ']',
            Self::Brace => '}',
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct OpenBracket {
    kind: BracketKind,
    range: TextRange,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum FtKind {
    FString,
    TString,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum FtSubMode {
    Middle,
    Expr,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct FtStringMode {
    kind: FtKind,
    quote: u8,
    quote_size: u8,
    raw: bool,
    sub_mode: FtSubMode,
    /// Total nested `(`, `[`, `{` inside this f/t-string.
    bracket_depth: u32,
    /// Number of nested `{` expression scopes inside this f/t-string (`1..=MAX_EXPR_NESTING`).
    expr_nesting: u8,
    /// Saved `bracket_depth` at the opening `{` of each active expression level (0-indexed).
    expr_start_depths: [u32; 4],
    /// Whether the innermost active expression level is currently inside a `:format_spec`.
    in_format_spec: [bool; 4],
    /// Set to `true` after `!` conversion inside top-level `{...}` to detect pre-3.12 whitespace.
    after_conversion: bool,
    /// Span of the opening prefix+quote for unmatched-quote diagnostics.
    start_range: TextRange,
    /// Accumulated PEP 701 flags to attach to `FStringEnd` / `TStringEnd` for version gating.
    flags: TokenFlags,
}

impl FtStringMode {
    #[inline]
    fn current_in_format_spec(&self) -> bool {
        if self.expr_nesting == 0 {
            false
        } else {
            self.in_format_spec
                .get((self.expr_nesting - 1) as usize)
                .copied()
                .unwrap_or(false)
        }
    }

    #[inline]
    fn current_expr_start_depth(&self) -> u32 {
        if self.expr_nesting == 0 {
            0
        } else {
            self.expr_start_depths
                .get((self.expr_nesting - 1) as usize)
                .copied()
                .unwrap_or(0)
        }
    }

    #[inline]
    fn at_expr_top_level(&self) -> bool {
        self.sub_mode == FtSubMode::Expr
            && self.expr_nesting > 0
            && self.bracket_depth == self.current_expr_start_depth()
    }
}

/// Python 3.5–3.6 contextual `async`/`await` tokenizer state (`Parser/tokenizer.c`).
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct AsyncDefState {
    indent_depth: u8,
    seen_newline: bool,
}

struct Lexer<'src> {
    src: &'src str,
    bytes: &'src [u8],
    pos: usize,
    version: PythonVersion,
    mode: ParseMode,
    type_comments: bool,

    // Indentation state (zero-alloc fixed array, enforces MAXINDENT=100)
    at_bol: bool,
    seen_token_on_line: bool,
    indent_stack: [IndentLevel; MAX_INDENT + 1],
    indent_len: u8,
    pending_indents: i16,
    last_indent_range: TextRange,

    // Delimiter & PEP 701/750 stacks
    paren_stack: Vec<OpenBracket>,
    ft_stack: Vec<FtStringMode>,

    // Python 3.5-3.6 contextual async/await state
    async_def: Option<AsyncDefState>,

    // Outputs
    tokens: Vec<Token>,
    diagnostics: Vec<Diagnostic>,
}

impl<'src> Lexer<'src> {
    fn new(src: &'src str, version: PythonVersion, mode: ParseMode, type_comments: bool) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            version,
            mode,
            type_comments,
            at_bol: true,
            seen_token_on_line: false,
            indent_stack: [IndentLevel::default(); MAX_INDENT + 1],
            indent_len: 1,
            pending_indents: 0,
            last_indent_range: TextRange::ZERO,
            paren_stack: Vec::with_capacity(16),
            ft_stack: Vec::new(),
            async_def: None,
            tokens: Vec::with_capacity((src.len() / 5).max(16)),
            diagnostics: Vec::new(),
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    #[inline]
    fn range_from(&self, start: usize) -> TextRange {
        TextRange::from_usize(start, self.pos)
    }

    #[inline]
    fn in_ft_middle(&self) -> bool {
        self.ft_stack
            .last()
            .is_some_and(|m| m.sub_mode == FtSubMode::Middle)
    }

    #[inline]
    fn in_ft_expr(&self) -> bool {
        self.ft_stack
            .last()
            .is_some_and(|m| m.sub_mode == FtSubMode::Expr)
    }

    #[inline]
    fn implicit_line_joining(&self) -> bool {
        !self.paren_stack.is_empty() || !self.ft_stack.is_empty()
    }

    fn lex_all(&mut self) {
        loop {
            // 1. Emit queued INDENT / DEDENT tokens first.
            if self.pending_indents > 0 {
                self.pending_indents -= 1;
                self.tokens
                    .push(Token::new(TokenKind::Indent, self.last_indent_range));
                continue;
            }
            if self.pending_indents < 0 {
                self.pending_indents += 1;
                self.tokens
                    .push(Token::new(TokenKind::Dedent, self.last_indent_range));
                continue;
            }

            // 2. If inside an f-string / t-string middle (literal text or format spec), scan it.
            if self.in_ft_middle() {
                if !self.lex_ft_middle() {
                    break;
                }
                continue;
            }

            // 3. Beginning of physical line indentation processing (only when not inside brackets/ft-strings).
            if self.at_bol && !self.implicit_line_joining() {
                if !self.handle_bol_indentation() {
                    // Blank/comment-only line or EOF handled; re-check loop.
                    if self.pos >= self.bytes.len() && self.pending_indents == 0 {
                        break;
                    }
                    continue;
                }
                // Pending INDENT/DEDENT may have been queued; emit them before next token.
                if self.pending_indents != 0 {
                    continue;
                }
            }

            // 4. Skip horizontal whitespace and backslash line continuations.
            self.skip_whitespace_and_continuations();

            // 5. Check EOF.
            let Some(b) = self.peek() else {
                break;
            };

            // 6. Comments (`# ...`) including `TYPE_COMMENT` and `TYPE_IGNORE`.
            if b == b'#' {
                self.handle_comment();
                continue;
            }

            // 7. Newlines (`\n`, `\r\n`, `\r`).
            if b == b'\n' || b == b'\r' {
                self.handle_newline();
                continue;
            }

            // 8. Non-blank token reached: update 3.5-3.6 async_def scope exit if needed.
            if let Some(state) = self.async_def
                && state.seen_newline
                && !self.implicit_line_joining()
                && self.indent_len <= state.indent_depth
            {
                self.async_def = None;
            }

            // 9. Inside f-string/t-string expression mode: check `:` BEFORE `:=` at expr top-level!
            if self.in_ft_expr()
                && let Some(mode) = self.ft_stack.last()
                && mode.at_expr_top_level()
            {
                if b == b':' {
                    let start = self.pos;
                    self.pos += 1;
                    let tok_range = self.range_from(start);
                    if let Some(m) = self.ft_stack.last_mut() {
                        m.sub_mode = FtSubMode::Middle;
                        m.after_conversion = false;
                        if let Some(slot) = m.in_format_spec.get_mut((m.expr_nesting - 1) as usize)
                        {
                            *slot = true;
                        }
                    }
                    self.tokens.push(Token::new(TokenKind::Colon, tok_range));
                    self.seen_token_on_line = true;
                    continue;
                }
                if b == b'!' && self.peek_at(1) != Some(b'=') {
                    let start = self.pos;
                    self.pos += 1;
                    if let Some(m) = self.ft_stack.last_mut() {
                        m.after_conversion = true;
                    }
                    self.tokens
                        .push(Token::new(TokenKind::Exclamation, self.range_from(start)));
                    self.seen_token_on_line = true;
                    continue;
                }
            }

            // 10. Main 256-byte ASCII / Unicode dispatch.
            self.lex_token(b);
        }

        // Flush unclosed f-strings/t-strings and open brackets at EOF without panicking.
        self.finalize_eof();
    }

    fn finalize_eof(&mut self) {
        let eof_pos = TextSize::from_usize_saturating(self.bytes.len());
        let eof_range = TextRange::empty(eof_pos);

        while let Some(ft) = self.ft_stack.pop() {
            let label = if ft.kind == FtKind::TString {
                "t-string"
            } else {
                "f-string"
            };
            self.diagnostics.push(
                Diagnostic::error(
                    DiagnosticCode::LexError,
                    format!("unterminated {label} literal"),
                    ft.start_range,
                )
                .with_label(eof_range, "reached end of file here"),
            );
            let end_kind = if ft.kind == FtKind::TString {
                TokenKind::TStringEnd
            } else {
                TokenKind::FStringEnd
            };
            self.tokens
                .push(Token::with_flags(end_kind, ft.flags, eof_range));
        }

        if let Some(open) = self.paren_stack.last().copied() {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagnosticCode::SyntaxError,
                    format!("'{}' was never closed", open.kind.open_char()),
                    open.range,
                )
                .with_label(eof_range, "reached end of file here"),
            );
            self.paren_stack.clear();
        }

        // Ensure a trailing NEWLINE if the last line had tokens.
        if self.seen_token_on_line {
            self.tokens.push(Token::new(TokenKind::Newline, eof_range));
            self.seen_token_on_line = false;
        }

        // Emit remaining DEDENT tokens to unwind back to column 0.
        while self.indent_len > 1 {
            self.indent_len -= 1;
            self.tokens.push(Token::new(TokenKind::Dedent, eof_range));
        }

        self.tokens.push(Token::new(TokenKind::Eof, eof_range));
    }

    /// Scans leading whitespace on a physical line. Returns `true` if the line has code tokens,
    /// `false` if it was blank/comment-only or EOF.
    fn handle_bol_indentation(&mut self) -> bool {
        let line_start = self.pos;
        let mut col = 0u32;
        let mut alt_col = 0u32;
        let mut locked = false;

        while let Some(b) = self.peek() {
            match b {
                b' ' => {
                    if !locked {
                        col = col.saturating_add(1);
                        alt_col = alt_col.saturating_add(1);
                    }
                    self.pos += 1;
                }
                b'\t' => {
                    if !locked {
                        col = (col / TAB_SIZE + 1).saturating_mul(TAB_SIZE);
                        alt_col = alt_col.saturating_add(1);
                    }
                    self.pos += 1;
                }
                b'\x0c' => {
                    // Formfeed resets indentation columns to 0 (matching CPython lexer.c).
                    if !locked {
                        col = 0;
                        alt_col = 0;
                    }
                    self.pos += 1;
                }
                b'\\' => {
                    // Backslash continuation inside leading whitespace locks logical indent at first '\'.
                    if self.consume_line_continuation() {
                        locked = true;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }

        // Check for blank or comment-only line (no indentation change).
        match self.peek() {
            None => {
                self.at_bol = false;
                return false;
            }
            Some(b'\n') => {
                self.pos += 1;
                self.at_bol = true;
                return false;
            }
            Some(b'\r') => {
                self.pos += 1;
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
                self.at_bol = true;
                return false;
            }
            Some(b'#') => {
                if self.type_comments && self.is_non_ignore_type_comment_at(self.pos) {
                    // Non-ignore `# type: ...` on its own line participates in indentation
                    // (required for `def` body-first-line `TYPE_COMMENT` per PEP 484).
                } else {
                    self.handle_standalone_comment();
                    return false;
                }
            }
            Some(_) => {}
        }

        self.at_bol = false;
        let indent_range = self.range_from(line_start);
        self.last_indent_range = indent_range;

        // Eval / FuncType modes ignore leading indentation.
        if matches!(self.mode, ParseMode::Eval | ParseMode::FuncType) {
            return true;
        }

        let top_idx = (self.indent_len as usize).saturating_sub(1);
        let top = self.indent_stack[top_idx];

        if col == top.col {
            if alt_col != top.alt_col {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::TabError,
                    "inconsistent use of tabs and spaces in indentation",
                    indent_range,
                ));
            }
        } else if col > top.col {
            if alt_col <= top.alt_col {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::TabError,
                    "inconsistent use of tabs and spaces in indentation",
                    indent_range,
                ));
            }
            if (self.indent_len as usize) > MAX_INDENT {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::IndentationError,
                    "too many levels of indentation",
                    indent_range,
                ));
            } else {
                self.indent_stack[self.indent_len as usize] = IndentLevel { col, alt_col };
                self.indent_len += 1;
                self.pending_indents += 1;
            }
        } else {
            // Dedent: unwind stack until matching `col`.
            while self.indent_len > 1 && col < self.indent_stack[(self.indent_len - 1) as usize].col
            {
                self.indent_len -= 1;
                self.pending_indents -= 1;
            }
            let cur = self.indent_stack[(self.indent_len - 1) as usize];
            if col != cur.col {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::IndentationError,
                    "unindent does not match any outer indentation level",
                    indent_range,
                ));
            } else if alt_col != cur.alt_col {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::TabError,
                    "inconsistent use of tabs and spaces in indentation",
                    indent_range,
                ));
            }
        }

        true
    }

    fn consume_line_continuation(&mut self) -> bool {
        if self.peek() != Some(b'\\') {
            return false;
        }
        let bs_pos = self.pos;
        match self.peek_at(1) {
            Some(b'\n') => {
                self.pos += 2;
                self.mark_ft_backslash_and_newline(false);
                true
            }
            Some(b'\r') => {
                self.pos += 2;
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
                self.mark_ft_backslash_and_newline(false);
                true
            }
            _ => {
                // Invalid character after line continuation backslash.
                self.pos += 1;
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::LexError,
                    "unexpected character after line continuation character",
                    self.range_from(bs_pos),
                ));
                false
            }
        }
    }

    fn skip_whitespace_and_continuations(&mut self) {
        let mut skipped_ws = false;
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\x0c' => {
                    skipped_ws = true;
                    self.pos += 1;
                }
                b'\\' => {
                    if self.in_ft_expr()
                        && let Some(m) = self.ft_stack.last_mut()
                    {
                        m.flags.insert(TokenFlags::FSTRING_BACKSLASH_IN_EXPR);
                    }
                    if !self.consume_line_continuation() {
                        break;
                    }
                    skipped_ws = true;
                }
                _ => break,
            }
        }
        // Detect PEP 701 whitespace between `!conv` and `:`/`}` (pre-3.12 SyntaxError).
        if skipped_ws
            && let Some(m) = self.ft_stack.last_mut()
            && m.after_conversion
            && matches!(self.bytes.get(self.pos).copied(), Some(b':' | b'}'))
        {
            m.flags.insert(TokenFlags::FSTRING_SPACE_AFTER_CONV);
            m.after_conversion = false;
        }
    }

    fn handle_standalone_comment(&mut self) -> bool {
        let start = self.pos;
        self.scan_to_eol();
        let comment_end = self.pos;
        let emitted = if self.type_comments {
            self.maybe_emit_type_comment_or_ignore(start, comment_end, true)
        } else {
            false
        };
        // Consume the trailing line ending of the blank/comment line.
        if self.peek() == Some(b'\r') {
            self.pos += 1;
            if self.peek() == Some(b'\n') {
                self.pos += 1;
            }
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        self.at_bol = true;
        emitted
    }

    fn handle_comment(&mut self) {
        let start = self.pos;
        if let Some(m) = self.ft_stack.last_mut()
            && m.sub_mode == FtSubMode::Expr
        {
            m.flags.insert(TokenFlags::FSTRING_COMMENT_IN_EXPR);
        }
        self.scan_to_eol();
        let comment_end = self.pos;
        if self.type_comments {
            self.maybe_emit_type_comment_or_ignore(start, comment_end, false);
        }
    }

    /// Returns `true` if `self.bytes[pos..]` starts a `# type: ...` comment that is NOT `# type: ignore`.
    fn is_non_ignore_type_comment_at(&self, pos: usize) -> bool {
        let mut end = pos;
        while let Some(&b) = self.bytes.get(end) {
            if b == b'\n' || b == b'\r' {
                break;
            }
            end += 1;
        }
        let slice = &self.bytes[pos..end];
        if slice.first().copied() != Some(b'#') {
            return false;
        }
        let mut i = 1usize;
        while matches!(slice.get(i).copied(), Some(b' ' | b'\t')) {
            i += 1;
        }
        if slice.get(i..i + 4) != Some(b"type") {
            return false;
        }
        i += 4;
        while matches!(slice.get(i).copied(), Some(b' ' | b'\t')) {
            i += 1;
        }
        if slice.get(i).copied() != Some(b':') {
            return false;
        }
        i += 1;
        while matches!(slice.get(i).copied(), Some(b' ' | b'\t')) {
            i += 1;
        }
        let payload = &slice[i..];
        let is_ignore = payload.starts_with(b"ignore")
            && match payload.get(6).copied() {
                None => true,
                Some(next) => next < 128 && !next.is_ascii_alphanumeric(),
            };
        !is_ignore
    }

    /// Implements CPython's exact `TYPE_COMMENT` / `TYPE_IGNORE` matching (`lexer.c:672-724`).
    fn maybe_emit_type_comment_or_ignore(
        &mut self,
        start: usize,
        end: usize,
        standalone: bool,
    ) -> bool {
        let slice = &self.bytes[start..end];
        if slice.first().copied() != Some(b'#') {
            return false;
        }
        let mut i = 1usize;
        while matches!(slice.get(i).copied(), Some(b' ' | b'\t')) {
            i += 1;
        }
        if slice.get(i..i + 4) != Some(b"type") {
            return false;
        }
        i += 4;
        while matches!(slice.get(i).copied(), Some(b' ' | b'\t')) {
            i += 1;
        }
        if slice.get(i).copied() != Some(b':') {
            return false;
        }
        i += 1;
        while matches!(slice.get(i).copied(), Some(b' ' | b'\t')) {
            i += 1;
        }

        let payload_start = start + i;
        let payload = &self.bytes[payload_start..end];
        // CPython rule: TYPE_IGNORE iff starts with "ignore" followed by EOL/EOF or ASCII non-alnum.
        let is_ignore = payload.starts_with(b"ignore")
            && match payload.get(6).copied() {
                None => true,
                Some(next) => next < 128 && !next.is_ascii_alphanumeric(),
            };

        if is_ignore {
            let tag_start = payload_start + 6;
            self.tokens.push(Token::new(
                TokenKind::TypeIgnore,
                TextRange::from_usize(tag_start, end),
            ));
            return true;
        }

        if !standalone {
            self.tokens.push(Token::new(
                TokenKind::TypeComment,
                TextRange::from_usize(payload_start, end),
            ));
            self.seen_token_on_line = true;
            return true;
        }
        false
    }

    fn scan_to_eol(&mut self) {
        while let Some(b) = self.peek() {
            if b == b'\n' || b == b'\r' {
                break;
            }
            self.pos += 1;
        }
    }

    fn handle_newline(&mut self) {
        let start = self.pos;
        if self.peek() == Some(b'\r') {
            self.pos += 1;
            if self.peek() == Some(b'\n') {
                self.pos += 1;
            }
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
        }

        if self.in_ft_expr() {
            self.mark_ft_backslash_and_newline(true);
            return;
        }

        if !self.paren_stack.is_empty() {
            return;
        }

        if self.seen_token_on_line {
            self.tokens
                .push(Token::new(TokenKind::Newline, self.range_from(start)));
            self.seen_token_on_line = false;
            if let Some(state) = &mut self.async_def {
                state.seen_newline = true;
            }
        }
        self.at_bol = true;
    }

    fn mark_ft_backslash_and_newline(&mut self, is_raw_newline: bool) {
        if let Some(m) = self.ft_stack.last_mut()
            && m.sub_mode == FtSubMode::Expr
        {
            if is_raw_newline && m.quote_size == 1 {
                m.flags.insert(TokenFlags::FSTRING_NEWLINE_IN_SINGLE);
            }
            if !is_raw_newline {
                m.flags.insert(TokenFlags::FSTRING_BACKSLASH_IN_EXPR);
            }
        }
    }
}
