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

    fn lex_token(&mut self, b: u8) {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => self.lex_ident_or_string_prefix(),
            b'0'..=b'9' => self.lex_number(false),
            b'\'' | b'"' => self.lex_string_or_ft(self.pos, TokenFlags::EMPTY, None),
            b'.' => {
                if self.peek_at(1).is_some_and(|c| c.is_ascii_digit()) {
                    self.lex_number(true);
                } else if self.peek_at(1) == Some(b'.') && self.peek_at(2) == Some(b'.') {
                    let start = self.pos;
                    self.pos += 3;
                    self.push_tok(TokenKind::Ellipsis, start);
                } else {
                    let start = self.pos;
                    self.pos += 1;
                    self.push_tok(TokenKind::Dot, start);
                }
            }
            b'(' => self.lex_open_bracket(BracketKind::Paren, TokenKind::LParen),
            b'[' => self.lex_open_bracket(BracketKind::Bracket, TokenKind::LBracket),
            b'{' => self.lex_open_bracket(BracketKind::Brace, TokenKind::LBrace),
            b')' => self.lex_close_bracket(BracketKind::Paren, TokenKind::RParen),
            b']' => self.lex_close_bracket(BracketKind::Bracket, TokenKind::RBracket),
            b'}' => self.lex_close_brace(),
            b',' => self.single_char(TokenKind::Comma),
            b';' => self.single_char(TokenKind::Semi),
            b'~' => self.single_char(TokenKind::Tilde),
            b':' => {
                let start = self.pos;
                if self.peek_at(1) == Some(b'=') {
                    self.pos += 2;
                    self.push_tok(TokenKind::ColonEqual, start);
                } else {
                    self.pos += 1;
                    self.push_tok(TokenKind::Colon, start);
                }
            }
            b'=' => {
                let start = self.pos;
                if self.peek_at(1) == Some(b'=') {
                    self.pos += 2;
                    self.push_tok(TokenKind::EqEqual, start);
                } else {
                    self.pos += 1;
                    self.push_tok(TokenKind::Equal, start);
                }
            }
            b'!' => {
                let start = self.pos;
                if self.peek_at(1) == Some(b'=') {
                    self.pos += 2;
                    self.push_tok(TokenKind::NotEqual, start);
                } else {
                    self.pos += 1;
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::LexError,
                        "unexpected character '!'",
                        self.range_from(start),
                    ));
                    self.push_tok(TokenKind::Unknown, start);
                }
            }
            b'+' => self.two_char(b'=', TokenKind::PlusEqual, TokenKind::Plus),
            b'-' => {
                let start = self.pos;
                match self.peek_at(1) {
                    Some(b'=') => {
                        self.pos += 2;
                        self.push_tok(TokenKind::MinusEqual, start);
                    }
                    Some(b'>') => {
                        self.pos += 2;
                        self.push_tok(TokenKind::Arrow, start);
                    }
                    _ => {
                        self.pos += 1;
                        self.push_tok(TokenKind::Minus, start);
                    }
                }
            }
            b'*' => {
                let start = self.pos;
                match self.peek_at(1) {
                    Some(b'*') => {
                        if self.peek_at(2) == Some(b'=') {
                            self.pos += 3;
                            self.push_tok(TokenKind::DoubleStarEqual, start);
                        } else {
                            self.pos += 2;
                            self.push_tok(TokenKind::DoubleStar, start);
                        }
                    }
                    Some(b'=') => {
                        self.pos += 2;
                        self.push_tok(TokenKind::StarEqual, start);
                    }
                    _ => {
                        self.pos += 1;
                        self.push_tok(TokenKind::Star, start);
                    }
                }
            }
            b'/' => {
                let start = self.pos;
                match self.peek_at(1) {
                    Some(b'/') => {
                        if self.peek_at(2) == Some(b'=') {
                            self.pos += 3;
                            self.push_tok(TokenKind::DoubleSlashEqual, start);
                        } else {
                            self.pos += 2;
                            self.push_tok(TokenKind::DoubleSlash, start);
                        }
                    }
                    Some(b'=') => {
                        self.pos += 2;
                        self.push_tok(TokenKind::SlashEqual, start);
                    }
                    _ => {
                        self.pos += 1;
                        self.push_tok(TokenKind::Slash, start);
                    }
                }
            }
            b'%' => self.two_char(b'=', TokenKind::PercentEqual, TokenKind::Percent),
            b'@' => self.two_char(b'=', TokenKind::AtEqual, TokenKind::At),
            b'&' => self.two_char(b'=', TokenKind::BitAndEqual, TokenKind::BitAnd),
            b'|' => self.two_char(b'=', TokenKind::BitOrEqual, TokenKind::BitOr),
            b'^' => self.two_char(b'=', TokenKind::BitXorEqual, TokenKind::BitXor),
            b'<' => {
                let start = self.pos;
                match self.peek_at(1) {
                    Some(b'<') => {
                        if self.peek_at(2) == Some(b'=') {
                            self.pos += 3;
                            self.push_tok(TokenKind::LShiftEqual, start);
                        } else {
                            self.pos += 2;
                            self.push_tok(TokenKind::LShift, start);
                        }
                    }
                    Some(b'=') => {
                        self.pos += 2;
                        self.push_tok(TokenKind::LessEqual, start);
                    }
                    Some(b'>') => {
                        self.pos += 2;
                        self.push_tok(TokenKind::LtGt, start);
                    }
                    _ => {
                        self.pos += 1;
                        self.push_tok(TokenKind::Less, start);
                    }
                }
            }
            b'>' => {
                let start = self.pos;
                match self.peek_at(1) {
                    Some(b'>') => {
                        if self.peek_at(2) == Some(b'=') {
                            self.pos += 3;
                            self.push_tok(TokenKind::RShiftEqual, start);
                        } else {
                            self.pos += 2;
                            self.push_tok(TokenKind::RShift, start);
                        }
                    }
                    Some(b'=') => {
                        self.pos += 2;
                        self.push_tok(TokenKind::GreaterEqual, start);
                    }
                    _ => {
                        self.pos += 1;
                        self.push_tok(TokenKind::Greater, start);
                    }
                }
            }
            c if c >= 0x80 => self.lex_unicode_start(),
            _ => {
                let start = self.pos;
                self.pos += 1;
                let range = self.range_from(start);
                if b < 0x20 || b == 0x7F {
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::LexError,
                        format!("invalid non-printable character U+{:04X}", u32::from(b)),
                        range,
                    ));
                } else {
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::LexError,
                        format!("unexpected character '{}'", b as char),
                        range,
                    ));
                }
                self.push_tok(TokenKind::Unknown, start);
            }
        }
    }

    #[inline]
    fn single_char(&mut self, kind: TokenKind) {
        let start = self.pos;
        self.pos += 1;
        self.push_tok(kind, start);
    }

    #[inline]
    fn two_char(&mut self, second: u8, combined: TokenKind, single: TokenKind) {
        let start = self.pos;
        if self.peek_at(1) == Some(second) {
            self.pos += 2;
            self.push_tok(combined, start);
        } else {
            self.pos += 1;
            self.push_tok(single, start);
        }
    }

    #[inline]
    fn push_tok(&mut self, kind: TokenKind, start: usize) {
        self.tokens.push(Token::new(kind, self.range_from(start)));
        self.seen_token_on_line = true;
    }

    fn lex_open_bracket(&mut self, bkind: BracketKind, tkind: TokenKind) {
        let start = self.pos;
        self.pos += 1;
        let range = self.range_from(start);

        if let Some(m) = self.ft_stack.last_mut()
            && m.sub_mode == FtSubMode::Expr
        {
            m.bracket_depth = m.bracket_depth.saturating_add(1);
        }

        if self.paren_stack.len() >= MAX_BRACKET_LEVEL {
            self.diagnostics.push(Diagnostic::error(
                DiagnosticCode::LimitExceeded,
                "too many nested parentheses",
                range,
            ));
        } else {
            self.paren_stack.push(OpenBracket { kind: bkind, range });
        }

        self.tokens.push(Token::new(tkind, range));
        self.seen_token_on_line = true;
    }

    fn lex_close_bracket(&mut self, expected: BracketKind, tkind: TokenKind) {
        let start = self.pos;
        self.pos += 1;
        let range = self.range_from(start);

        if let Some(m) = self.ft_stack.last_mut()
            && m.sub_mode == FtSubMode::Expr
        {
            m.bracket_depth = m.bracket_depth.saturating_sub(1);
        }

        match self.paren_stack.last().copied() {
            Some(open) if open.kind == expected => {
                self.paren_stack.pop();
            }
            Some(open) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagnosticCode::SyntaxError,
                        format!(
                            "closing parenthesis '{}' does not match opening parenthesis '{}'",
                            expected.close_char(),
                            open.kind.open_char()
                        ),
                        range,
                    )
                    .with_label(open.range, "opening delimiter here"),
                );
            }
            None => {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::SyntaxError,
                    format!("unmatched '{}'", expected.close_char()),
                    range,
                ));
            }
        }

        self.tokens.push(Token::new(tkind, range));
        self.seen_token_on_line = true;
    }

    fn lex_close_brace(&mut self) {
        let start = self.pos;
        self.pos += 1;
        let range = self.range_from(start);

        // If closing the top-level `{` of an f-string / t-string interpolation, return to Middle!
        if let Some(m) = self.ft_stack.last_mut()
            && m.sub_mode == FtSubMode::Expr
        {
            if m.bracket_depth == m.current_expr_start_depth() {
                m.bracket_depth = m.bracket_depth.saturating_sub(1);
                m.expr_nesting = m.expr_nesting.saturating_sub(1);
                m.sub_mode = FtSubMode::Middle;
                m.after_conversion = false;
                if self
                    .paren_stack
                    .last()
                    .is_some_and(|o| o.kind == BracketKind::Brace)
                {
                    self.paren_stack.pop();
                }
                self.tokens.push(Token::new(TokenKind::RBrace, range));
                self.seen_token_on_line = true;
                return;
            }
            m.bracket_depth = m.bracket_depth.saturating_sub(1);
        }

        // Ordinary closing brace `}`.
        match self.paren_stack.last().copied() {
            Some(open) if open.kind == BracketKind::Brace => {
                self.paren_stack.pop();
            }
            Some(open) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagnosticCode::SyntaxError,
                        format!(
                            "closing parenthesis '}}' does not match opening parenthesis '{}'",
                            open.kind.open_char()
                        ),
                        range,
                    )
                    .with_label(open.range, "opening delimiter here"),
                );
            }
            None => {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::SyntaxError,
                    "unmatched '}'",
                    range,
                ));
            }
        }

        self.tokens.push(Token::new(TokenKind::RBrace, range));
        self.seen_token_on_line = true;
    }

    fn lex_ident_or_string_prefix(&mut self) {
        let start = self.pos;

        // Fast check for 1- or 2-char string prefix immediately followed by `'` or `"`.
        if let Some((prefix_len, flags, ft_kind)) = self.match_string_prefix() {
            self.pos += prefix_len;
            self.lex_string_or_ft(start, flags, ft_kind);
            return;
        }

        let mut non_ascii = false;
        self.pos += 1;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else if b >= 0x80 {
                let rest = &self.src[self.pos..];
                if let Some(ch) = rest.chars().next()
                    && is_python_ident_continue(ch)
                {
                    non_ascii = true;
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        let raw = &self.src[start..self.pos];
        let range = self.range_from(start);

        if non_ascii {
            // Keywords NEVER match after NFKC normalization; non-ASCII is always Name!
            self.tokens.push(Token::with_flags(
                TokenKind::Name,
                TokenFlags::NON_ASCII_IDENT,
                range,
            ));
            self.seen_token_on_line = true;
            return;
        }

        // Exact keyword lookup on raw ASCII slice.
        let kind = match TokenKind::keyword_from_str(raw) {
            Some(TokenKind::Async) => self.resolve_async_keyword(),
            Some(TokenKind::Await) => self.resolve_await_keyword(),
            Some(kw) => kw,
            None => TokenKind::Name,
        };

        self.tokens.push(Token::new(kind, range));
        self.seen_token_on_line = true;
    }

    fn lex_unicode_start(&mut self) {
        let start = self.pos;
        let rest = &self.src[self.pos..];
        let Some(ch) = rest.chars().next() else {
            return;
        };
        if is_python_ident_start(ch) {
            self.pos += ch.len_utf8();
            while let Some(b) = self.peek() {
                if b.is_ascii_alphanumeric() || b == b'_' {
                    self.pos += 1;
                } else if b >= 0x80 {
                    let tail = &self.src[self.pos..];
                    if let Some(c2) = tail.chars().next()
                        && is_python_ident_continue(c2)
                    {
                        self.pos += c2.len_utf8();
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            self.tokens.push(Token::with_flags(
                TokenKind::Name,
                TokenFlags::NON_ASCII_IDENT,
                self.range_from(start),
            ));
            self.seen_token_on_line = true;
            return;
        }

        self.pos += ch.len_utf8();
        let range = self.range_from(start);
        if is_non_printable_unicode(ch) {
            self.diagnostics.push(Diagnostic::error(
                DiagnosticCode::LexError,
                format!("invalid non-printable character U+{:04X}", ch as u32),
                range,
            ));
        } else {
            self.diagnostics.push(Diagnostic::error(
                DiagnosticCode::LexError,
                format!("invalid character '{ch}' (U+{:04X})", ch as u32),
                range,
            ));
        }
        self.tokens.push(Token::new(TokenKind::Unknown, range));
        self.seen_token_on_line = true;
    }

    fn resolve_async_keyword(&mut self) -> TokenKind {
        match self.version.async_keyword_mode() {
            AsyncKeywordMode::Identifier => TokenKind::Name,
            AsyncKeywordMode::HardKeyword => TokenKind::Async,
            AsyncKeywordMode::Contextual35_36 => {
                if self.async_def.is_some() {
                    return TokenKind::Async;
                }
                // Outside `async def`, `async` is a keyword ONLY if followed by `def`
                // (skipping horizontal whitespace and backslash line continuations).
                if self.lookahead_is_def_keyword() {
                    self.async_def = Some(AsyncDefState {
                        indent_depth: self.indent_len,
                        seen_newline: false,
                    });
                    TokenKind::Async
                } else {
                    TokenKind::Name
                }
            }
        }
    }

    fn resolve_await_keyword(&self) -> TokenKind {
        match self.version.async_keyword_mode() {
            AsyncKeywordMode::Identifier => TokenKind::Name,
            AsyncKeywordMode::HardKeyword => TokenKind::Await,
            AsyncKeywordMode::Contextual35_36 => {
                if self.async_def.is_some() {
                    TokenKind::Await
                } else {
                    TokenKind::Name
                }
            }
        }
    }

    /// Mirrors `v3.6.0/Parser/tokenizer.c` lookahead for `async def`.
    fn lookahead_is_def_keyword(&self) -> bool {
        let mut i = self.pos;
        while let Some(&b) = self.bytes.get(i) {
            match b {
                b' ' | b'\t' | b'\x0c' => i += 1,
                b'\\' => match self.bytes.get(i + 1).copied() {
                    Some(b'\n') => i += 2,
                    Some(b'\r') => {
                        i += 2;
                        if self.bytes.get(i).copied() == Some(b'\n') {
                            i += 1;
                        }
                    }
                    _ => return false,
                },
                _ => break,
            }
        }
        if self.bytes.get(i..i + 3) != Some(b"def") {
            return false;
        }
        match self.bytes.get(i + 3).copied() {
            None => true,
            Some(next) if next < 0x80 => !(next.is_ascii_alphanumeric() || next == b'_'),
            Some(_) => !self.src[i + 3..]
                .chars()
                .next()
                .is_some_and(is_python_ident_continue),
        }
    }

    fn match_string_prefix(&self) -> Option<(usize, TokenFlags, Option<FtKind>)> {
        let b0 = self.peek()?;
        let b1 = self.peek_at(1);
        let b2 = self.peek_at(2);

        // 1-char prefix: r, u, b, f, t (case-insensitive)
        if matches!(b1, Some(b'\'' | b'"')) {
            return match b0 {
                b'r' | b'R' => Some((1, TokenFlags::RAW, None)),
                b'u' | b'U' => Some((1, TokenFlags::UNICODE, None)),
                b'b' | b'B' => Some((1, TokenFlags::BYTES, None)),
                b'f' | b'F' => Some((1, TokenFlags::EMPTY, Some(FtKind::FString))),
                b't' | b'T' => Some((1, TokenFlags::EMPTY, Some(FtKind::TString))),
                _ => None,
            };
        }

        // 2-char prefix: br, rb, fr, rf, tr, rt (all case combinations)
        if matches!(b2, Some(b'\'' | b'"'))
            && let Some(c1) = b1
        {
            return match (b0.to_ascii_lowercase(), c1.to_ascii_lowercase()) {
                (b'b', b'r') => Some((2, TokenFlags::BYTES.union(TokenFlags::RAW), None)),
                (b'r', b'b') => Some((
                    2,
                    TokenFlags::BYTES
                        .union(TokenFlags::RAW)
                        .union(TokenFlags::RAW_BEFORE_BYTES),
                    None,
                )),
                (b'f', b'r') | (b'r', b'f') => Some((2, TokenFlags::RAW, Some(FtKind::FString))),
                (b't', b'r') | (b'r', b't') => Some((2, TokenFlags::RAW, Some(FtKind::TString))),
                _ => None,
            };
        }

        None
    }

    fn lex_string_or_ft(
        &mut self,
        token_start: usize,
        mut flags: TokenFlags,
        ft_kind: Option<FtKind>,
    ) {
        let quote = self.peek().unwrap_or(b'\'');
        if quote == b'"' {
            flags.insert(TokenFlags::DOUBLE_QUOTE);
        }
        let is_triple = self.peek_at(1) == Some(quote) && self.peek_at(2) == Some(quote);
        let quote_size = if is_triple {
            flags.insert(TokenFlags::TRIPLE);
            3u8
        } else {
            1u8
        };

        // Check PEP 701 quote reuse inside an enclosing f/t-string expression.
        if let Some(outer) = self.ft_stack.last_mut()
            && outer.sub_mode == FtSubMode::Expr
            && outer.quote == quote
            && outer.quote_size == quote_size
        {
            outer.flags.insert(TokenFlags::FSTRING_QUOTE_REUSE);
        }

        // Advance past opening quote(s).
        self.pos += quote_size as usize;

        // Version gating on `u""` and `rb""` prefixes.
        let open_range = self.range_from(token_start);
        if flags.contains(TokenFlags::UNICODE) && !self.version.supports_u_string_prefix() {
            self.diagnostics.push(Diagnostic::version_mismatch(
                "Unicode 'u' string prefix",
                PythonVersion::Py33,
                self.version,
                open_range,
            ));
        }
        if flags.contains(TokenFlags::RAW_BEFORE_BYTES) && !self.version.supports_rb_string_prefix()
        {
            self.diagnostics.push(Diagnostic::version_mismatch(
                "Raw bytes 'rb' string prefix",
                PythonVersion::Py33,
                self.version,
                open_range,
            ));
        }

        if let Some(kind) = ft_kind {
            if self.ft_stack.len() >= MAX_FSTRING_LEVEL {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::LimitExceeded,
                    "f-string: too many nested f-strings",
                    open_range,
                ));
            }
            let start_kind = if kind == FtKind::TString {
                TokenKind::TStringStart
            } else {
                TokenKind::FStringStart
            };
            self.tokens
                .push(Token::with_flags(start_kind, flags, open_range));
            self.seen_token_on_line = true;

            self.ft_stack.push(FtStringMode {
                kind,
                quote,
                quote_size,
                raw: flags.contains(TokenFlags::RAW),
                sub_mode: FtSubMode::Middle,
                bracket_depth: 0,
                expr_nesting: 0,
                expr_start_depths: [0; 4],
                in_format_spec: [false; 4],
                after_conversion: false,
                start_range: open_range,
                flags,
            });
            return;
        }

        // Ordinary string or bytes literal.
        let mut terminated = false;
        while let Some(b) = self.peek() {
            if b == b'\\' {
                if let Some(outer) = self.ft_stack.last_mut()
                    && outer.sub_mode == FtSubMode::Expr
                {
                    outer.flags.insert(TokenFlags::FSTRING_BACKSLASH_IN_EXPR);
                }
                // Skip escaped byte (including escaped quote or `\r\n`).
                self.pos += 1;
                if self.peek() == Some(b'\r') {
                    self.pos += 1;
                    if self.peek() == Some(b'\n') {
                        self.pos += 1;
                    }
                } else if let Some(next) = self.peek() {
                    if next < 0x80 {
                        self.pos += 1;
                    } else if let Some(ch) = self.src[self.pos..].chars().next() {
                        self.pos += ch.len_utf8();
                    }
                }
                continue;
            }
            if !is_triple && (b == b'\n' || b == b'\r') {
                break;
            }
            if b == quote {
                if !is_triple {
                    self.pos += 1;
                    terminated = true;
                    break;
                }
                if self.peek_at(1) == Some(quote) && self.peek_at(2) == Some(quote) {
                    self.pos += 3;
                    terminated = true;
                    break;
                }
            }
            self.pos += 1;
        }

        let range = self.range_from(token_start);
        if !terminated {
            let msg = if is_triple {
                "unterminated triple-quoted string literal"
            } else {
                "unterminated string literal"
            };
            self.diagnostics
                .push(Diagnostic::error(DiagnosticCode::LexError, msg, range));
        }

        let kind = if flags.contains(TokenFlags::BYTES) {
            TokenKind::Bytes
        } else {
            TokenKind::String
        };
        self.tokens.push(Token::with_flags(kind, flags, range));
        self.seen_token_on_line = true;
    }

    /// Scans the literal/format-spec middle portion of the active PEP 701/750 f-string or t-string.
    /// Returns `false` if EOF was reached while unterminated.
    fn lex_ft_middle(&mut self) -> bool {
        let Some(&mode) = self.ft_stack.last() else {
            return false;
        };
        let in_format_spec = mode.current_in_format_spec();
        let quote = mode.quote;
        let qlen = mode.quote_size as usize;
        let middle_kind = if mode.kind == FtKind::TString {
            TokenKind::TStringMiddle
        } else {
            TokenKind::FStringMiddle
        };
        let end_kind = if mode.kind == FtKind::TString {
            TokenKind::TStringEnd
        } else {
            TokenKind::FStringEnd
        };

        let mut base_flags = mode.flags;
        if in_format_spec {
            base_flags.insert(TokenFlags::IN_FORMAT_SPEC);
        }

        let start = self.pos;

        // 1. Check immediate closing quote (ONLY when not inside an open `{...}` format_spec).
        if !in_format_spec && self.matches_quote(quote, qlen) {
            self.pos += qlen;
            let end_range = self.range_from(start);
            let popped = self.ft_stack.pop();
            let end_flags = popped.map(|m| m.flags).unwrap_or(base_flags);
            self.tokens
                .push(Token::with_flags(end_kind, end_flags, end_range));
            self.seen_token_on_line = true;
            return true;
        }

        // 2. Scan middle content until `{`, `}`, closing quote, or invalid newline/EOF.
        let mut in_unicode_name = false;

        while let Some(b) = self.peek() {
            if in_unicode_name {
                if b == b'}' {
                    in_unicode_name = false;
                    self.pos += 1;
                    continue;
                }
                if b == b'\n' || b == b'\r' {
                    in_unicode_name = false;
                    // Fall through to normal newline handling below.
                } else {
                    self.pos += 1;
                    continue;
                }
            }

            // Closing quote terminates the f/t-string (or fails if inside format_spec!).
            if self.matches_quote(quote, qlen) {
                if in_format_spec {
                    // Format spec ended prematurely before `}`!
                    if self.pos > start {
                        self.tokens.push(Token::with_flags(
                            middle_kind,
                            base_flags,
                            self.range_from(start),
                        ));
                    }
                    let q_start = self.pos;
                    self.pos += qlen;
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::SyntaxError,
                        "f-string: expecting '}'",
                        self.range_from(q_start),
                    ));
                    // Pop entire broken f-string cleanly.
                    let popped = self.ft_stack.pop();
                    let end_flags = popped.map(|m| m.flags).unwrap_or(base_flags);
                    self.tokens.push(Token::with_flags(
                        end_kind,
                        end_flags,
                        self.range_from(q_start),
                    ));
                    return true;
                }
                break;
            }

            // Newline in single-quoted f/t-string (both middle and format_spec forbid raw newlines).
            if qlen == 1 && (b == b'\n' || b == b'\r') {
                if self.pos > start {
                    self.tokens.push(Token::with_flags(
                        middle_kind,
                        base_flags,
                        self.range_from(start),
                    ));
                }
                let err_range = self.range_from(start);
                let label = if mode.kind == FtKind::TString {
                    "t-string"
                } else {
                    "f-string"
                };
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::LexError,
                    format!("unterminated {label} literal"),
                    mode.start_range,
                ));
                let popped = self.ft_stack.pop();
                let end_flags = popped.map(|m| m.flags).unwrap_or(base_flags);
                self.tokens
                    .push(Token::with_flags(end_kind, end_flags, err_range));
                return true;
            }

            if b == b'\\' {
                let next = self.peek_at(1);
                // In non-raw f/t-strings, `\N{...}` suppresses `{` interpolation until `}`.
                // In raw f/t-strings, `\N{...}` does NOT suppress interpolation (verified on 3.14)!
                if !mode.raw && next == Some(b'N') && self.peek_at(2) == Some(b'{') {
                    in_unicode_name = true;
                    self.pos += 3;
                    continue;
                }
                // `\{` and `\}` in non-raw f/t-strings do NOT suppress brace handling!
                // Consume only the `\` so the next iteration handles `{` or `}` as a brace.
                if matches!(next, Some(b'{' | b'}')) {
                    self.pos += 1;
                    continue;
                }
                // Skip escaped character (including escaped quote or `\r\n`).
                self.pos += 1;
                if self.peek() == Some(b'\r') {
                    self.pos += 1;
                    if self.peek() == Some(b'\n') {
                        self.pos += 1;
                    }
                } else if let Some(c) = self.peek() {
                    if c < 0x80 {
                        self.pos += 1;
                    } else if let Some(ch) = self.src[self.pos..].chars().next() {
                        self.pos += ch.len_utf8();
                    }
                }
                continue;
            }

            if b == b'{' {
                // Outside format_spec, `{{` is an escaped literal brace; INSIDE format_spec it is NOT!
                if !in_format_spec && self.peek_at(1) == Some(b'{') {
                    self.pos += 2;
                    // Emit middle token ending right after `{{` (matches CPython PEP 701 chunking
                    // and ensures `decode_ftstring_middle` unescapes `{{` -> `{`).
                    continue;
                }
                // Emit any preceding middle text before `{`.
                if self.pos > start {
                    self.tokens.push(Token::with_flags(
                        middle_kind,
                        base_flags,
                        self.range_from(start),
                    ));
                    return true;
                }
                // Consume `{` and enter Expr mode!
                let brace_start = self.pos;
                self.pos += 1;
                let brace_range = self.range_from(brace_start);
                let max_nesting = self.version.max_fstring_expr_nesting();
                if let Some(m) = self.ft_stack.last_mut() {
                    m.bracket_depth = m.bracket_depth.saturating_add(1);
                    if m.expr_nesting >= max_nesting {
                        self.diagnostics.push(Diagnostic::error(
                            DiagnosticCode::SyntaxError,
                            "f-string: expressions nested too deeply",
                            brace_range,
                        ));
                    }
                    let idx = (m.expr_nesting as usize).min(3);
                    m.expr_start_depths[idx] = m.bracket_depth;
                    m.in_format_spec[idx] = false;
                    m.expr_nesting = m.expr_nesting.saturating_add(1).min(4);
                    m.sub_mode = FtSubMode::Expr;
                    m.after_conversion = false;
                }
                if self.paren_stack.len() < MAX_BRACKET_LEVEL {
                    self.paren_stack.push(OpenBracket {
                        kind: BracketKind::Brace,
                        range: brace_range,
                    });
                }
                self.tokens.push(Token::new(TokenKind::LBrace, brace_range));
                self.seen_token_on_line = true;
                return true;
            }

            if b == b'}' {
                if !in_format_spec {
                    if self.peek_at(1) == Some(b'}') {
                        self.pos += 2;
                        continue;
                    }
                    // Unmatched single `}` inside f/t-string middle!
                    if self.pos > start {
                        self.tokens.push(Token::with_flags(
                            middle_kind,
                            base_flags,
                            self.range_from(start),
                        ));
                        return true;
                    }
                    let err_start = self.pos;
                    self.pos += 1;
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::SyntaxError,
                        "f-string: single '}' is not allowed",
                        self.range_from(err_start),
                    ));
                    return true;
                }

                // Inside `in_format_spec`: `}` closes the enclosing `{...}` interpolation!
                if self.pos > start {
                    self.tokens.push(Token::with_flags(
                        middle_kind,
                        base_flags,
                        self.range_from(start),
                    ));
                    return true;
                }
                let brace_start = self.pos;
                self.pos += 1;
                let brace_range = self.range_from(brace_start);
                if let Some(m) = self.ft_stack.last_mut() {
                    m.bracket_depth = m.bracket_depth.saturating_sub(1);
                    if m.expr_nesting > 0 {
                        m.in_format_spec[(m.expr_nesting - 1) as usize] = false;
                        m.expr_nesting -= 1;
                    }
                    m.sub_mode = FtSubMode::Middle;
                    m.after_conversion = false;
                }
                if self
                    .paren_stack
                    .last()
                    .is_some_and(|o| o.kind == BracketKind::Brace)
                {
                    self.paren_stack.pop();
                }
                self.tokens.push(Token::new(TokenKind::RBrace, brace_range));
                self.seen_token_on_line = true;
                return true;
            }

            self.pos += 1;
        }

        if self.pos > start {
            self.tokens.push(Token::with_flags(
                middle_kind,
                base_flags,
                self.range_from(start),
            ));
            self.seen_token_on_line = true;
            return true;
        }

        // Reached EOF without closing quote.
        false
    }

    #[inline]
    fn matches_quote(&self, quote: u8, qlen: usize) -> bool {
        if qlen == 1 {
            self.peek() == Some(quote)
        } else {
            self.peek() == Some(quote)
                && self.peek_at(1) == Some(quote)
                && self.peek_at(2) == Some(quote)
        }
    }

    fn lex_number(&mut self, starts_with_dot: bool) {
        let start = self.pos;
        let mut flags = TokenFlags::EMPTY;
        let mut is_float = starts_with_dot;
        let mut is_hex_oct_bin = false;

        if starts_with_dot {
            self.pos += 1; // '.'
            self.scan_digits_with_underscores(10, &mut flags, start);
        } else if self.peek() == Some(b'0') {
            match self.peek_at(1) {
                Some(b'x' | b'X') => {
                    is_hex_oct_bin = true;
                    self.pos += 2;
                    let ok = self.scan_radix_digits(16, &mut flags, start);
                    if !ok {
                        self.diagnostics.push(Diagnostic::error(
                            DiagnosticCode::LexError,
                            "invalid hexadecimal literal",
                            self.range_from(start),
                        ));
                    }
                }
                Some(b'o' | b'O') => {
                    is_hex_oct_bin = true;
                    self.pos += 2;
                    let ok = self.scan_radix_digits(8, &mut flags, start);
                    if !ok {
                        self.diagnostics.push(Diagnostic::error(
                            DiagnosticCode::LexError,
                            "invalid octal literal",
                            self.range_from(start),
                        ));
                    }
                }
                Some(b'b' | b'B') => {
                    is_hex_oct_bin = true;
                    self.pos += 2;
                    let ok = self.scan_radix_digits(2, &mut flags, start);
                    if !ok {
                        self.diagnostics.push(Diagnostic::error(
                            DiagnosticCode::LexError,
                            "invalid binary literal",
                            self.range_from(start),
                        ));
                    }
                }
                _ => {
                    self.scan_digits_with_underscores(10, &mut flags, start);
                }
            }
        } else {
            self.scan_digits_with_underscores(10, &mut flags, start);
        }

        if !is_hex_oct_bin {
            // Optional fractional part `.digits` (only if not already started with `.`).
            if !is_float && self.peek() == Some(b'.') {
                is_float = true;
                self.pos += 1;
                if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.scan_digits_with_underscores(10, &mut flags, start);
                } else if self.peek() == Some(b'_') {
                    // Reject `1._0` (invalid decimal literal).
                    self.pos += 1;
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::LexError,
                        "invalid decimal literal",
                        self.range_from(start),
                    ));
                }
            }

            // Optional exponent part `[eE][+-]?digits`.
            if matches!(self.peek(), Some(b'e' | b'E')) {
                let saved = self.pos;
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    is_float = true;
                    self.scan_digits_with_underscores(10, &mut flags, start);
                } else {
                    // Not a valid exponent (e.g., `1else` -> let verify_end_of_number handle `else`!).
                    self.pos = saved;
                }
            }
        }

        // Optional imaginary suffix `j` / `J` (only on decimal / float literals, not 0x/0o/0b).
        let is_complex = if !is_hex_oct_bin && matches!(self.peek(), Some(b'j' | b'J')) {
            self.pos += 1;
            true
        } else {
            false
        };

        let range = self.range_from(start);

        // Leading-zero non-zero decimal integer check (`000` / `0_0` valid; `007` invalid; `007.5` / `007j` valid!).
        if !is_hex_oct_bin && !is_float && !is_complex {
            let raw = &self.bytes[start..self.pos];
            if raw.len() > 1 && raw[0] == b'0' && raw.iter().any(|&c| c != b'0' && c != b'_') {
                self.diagnostics.push(Diagnostic::error(
                    DiagnosticCode::LexError,
                    "leading zeros in decimal integer literals are not permitted; use an 0o prefix for octal integers",
                    range,
                ));
            }
        }

        // Version-gate PEP 515 underscores in numeric literals (3.6+).
        if flags.contains(TokenFlags::NUMBER_UNDERSCORE)
            && !self.version.supports_numeric_underscores()
        {
            self.diagnostics.push(Diagnostic::version_mismatch(
                "Underscores in numeric literals",
                PythonVersion::Py36,
                self.version,
                range,
            ));
        }

        // Verify end of number (`1and 2` warning vs `1foo` / `1.real` / `0x1and 2` error).
        self.verify_end_of_number(is_hex_oct_bin, is_float, is_complex, range);

        let kind = if is_complex {
            TokenKind::Complex
        } else if is_float {
            TokenKind::Float
        } else {
            TokenKind::Int
        };
        self.tokens.push(Token::with_flags(kind, flags, range));
        self.seen_token_on_line = true;
    }

    fn scan_radix_digits(&mut self, radix: u8, flags: &mut TokenFlags, start: usize) -> bool {
        // Python allows a single `_` right after `0x` / `0o` / `0b` (`0x_ff`), followed by a digit.
        if self.peek() == Some(b'_') {
            flags.insert(TokenFlags::NUMBER_UNDERSCORE);
            self.pos += 1;
        }
        if !self.peek().is_some_and(|c| is_radix_digit(c, radix)) {
            return false;
        }
        self.scan_digits_with_underscores(radix, flags, start);
        true
    }

    fn scan_digits_with_underscores(&mut self, radix: u8, flags: &mut TokenFlags, start: usize) {
        while let Some(b) = self.peek() {
            if is_radix_digit(b, radix) {
                self.pos += 1;
            } else if b == b'_' {
                flags.insert(TokenFlags::NUMBER_UNDERSCORE);
                if self.peek_at(1).is_some_and(|n| is_radix_digit(n, radix)) {
                    self.pos += 2;
                } else {
                    // Trailing or double underscore (`1_`, `1__0`, `1_.0`, `1_j`): consume `_` and report error.
                    self.pos += 1;
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::LexError,
                        "invalid numeric literal (misplaced underscore)",
                        self.range_from(start),
                    ));
                    break;
                }
            } else {
                break;
            }
        }
    }

    /// Mirrors CPython's `verify_end_of_number` (3.10+): emits `SyntaxWarning` when a decimal/float/imag
    /// literal is immediately followed by `and`/`else`/`for`/`if`/`in`/`is`/`or`/`not`, and `SyntaxError`
    /// on other immediately adjacent identifier starts (including `0x1and` or `1.real`).
    fn verify_end_of_number(
        &mut self,
        is_hex_oct_bin: bool,
        is_float: bool,
        is_complex: bool,
        range: TextRange,
    ) {
        let Some(next) = self.peek() else {
            return;
        };
        let is_ident_start = if next < 0x80 {
            next.is_ascii_alphabetic() || next == b'_'
        } else {
            self.src[self.pos..]
                .chars()
                .next()
                .is_some_and(is_python_ident_start)
        };
        if !is_ident_start {
            return;
        }

        // Peek full following identifier to see if it's one of the 8 Python keywords allowed after
        // a numeric literal with a SyntaxWarning.
        let mut end = self.pos;
        while let Some(&c) = self.bytes.get(end) {
            if c.is_ascii_alphanumeric() || c == b'_' {
                end += 1;
            } else if c >= 0x80 {
                if let Some(ch) = self.src[end..].chars().next()
                    && is_python_ident_continue(ch)
                {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let next_word = &self.src[self.pos..end];
        let is_adjacent_kw = matches!(
            next_word,
            "and" | "else" | "for" | "if" | "in" | "is" | "or" | "not"
        );

        // `0x1and 2`: because `a` is a hex digit, `0x1a` already consumed `a`, leaving `nd` (not a keyword).
        // `1.and`: in CPython, `1.and` is a SyntaxWarning (`invalid decimal literal`? Wait: `1.and` is actually
        // SyntaxError in CPython because a trailing dot cannot precede `and`? Actually `1.and` IS valid with
        // SyntaxWarning in 3.10-3.14; `1.real` is SyntaxError because `real` is not a keyword!).
        let _ = (is_hex_oct_bin, is_float, is_complex);
        if is_adjacent_kw {
            if self.version >= PythonVersion::Py310 {
                self.diagnostics.push(Diagnostic::syntax_warning(
                    DiagnosticCode::InvalidNumericLiteralWarning,
                    format!(
                        "invalid numeric literal immediately followed by keyword '{next_word}'"
                    ),
                    range,
                ));
            }
        } else {
            self.diagnostics.push(Diagnostic::error(
                DiagnosticCode::SyntaxError,
                "invalid numeric literal",
                range,
            ));
        }
    }
}

#[inline]
fn is_radix_digit(b: u8, radix: u8) -> bool {
    match radix {
        2 => matches!(b, b'0' | b'1'),
        8 => matches!(b, b'0'..=b'7'),
        10 => b.is_ascii_digit(),
        16 => b.is_ascii_hexdigit(),
        _ => false,
    }
}

/// PEP 3131 `id_start`: `XID_Start` + `_` + `Other_ID_Start`.
#[inline]
pub fn is_python_ident_start(ch: char) -> bool {
    ch == '_'
        || unicode_ident::is_xid_start(ch)
        || matches!(
            ch,
            '\u{1885}' | '\u{1886}' | '\u{2118}' | '\u{212E}' | '\u{309B}' | '\u{309C}'
        )
}

/// PEP 3131 `id_continue`: `XID_Continue` + `Other_ID_Continue`.
#[inline]
pub fn is_python_ident_continue(ch: char) -> bool {
    unicode_ident::is_xid_continue(ch)
        || matches!(
            ch,
            '\u{00B7}' | '\u{0387}' | '\u{1369}'
                ..='\u{1371}'
                    | '\u{19DA}'
                    | '\u{1885}'
                    | '\u{1886}'
                    | '\u{2118}'
                    | '\u{212E}'
                    | '\u{309B}'
                    | '\u{309C}'
        )
}

#[inline]
fn is_non_printable_unicode(ch: char) -> bool {
    !pyc_source::is_py_printable(ch)
}
