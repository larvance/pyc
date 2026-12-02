//! Operator, bracket, identifier, Unicode, and async/await tokenization.

#[allow(unused_imports)]
use super::*;

impl<'src> Lexer<'src> {
    pub(super) fn lex_token(&mut self, b: u8) {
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
    pub(super) fn single_char(&mut self, kind: TokenKind) {
        let start = self.pos;
        self.pos += 1;
        self.push_tok(kind, start);
    }

    #[inline]
    pub(super) fn two_char(&mut self, second: u8, combined: TokenKind, single: TokenKind) {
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
    pub(super) fn push_tok(&mut self, kind: TokenKind, start: usize) {
        self.tokens.push(Token::new(kind, self.range_from(start)));
        self.seen_token_on_line = true;
    }

    pub(super) fn lex_open_bracket(&mut self, bkind: BracketKind, tkind: TokenKind) {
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

    pub(super) fn lex_close_bracket(&mut self, expected: BracketKind, tkind: TokenKind) {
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

    pub(super) fn lex_close_brace(&mut self) {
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

    pub(super) fn lex_ident_or_string_prefix(&mut self) {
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

    pub(super) fn lex_unicode_start(&mut self) {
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

    pub(super) fn resolve_async_keyword(&mut self) -> TokenKind {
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

    pub(super) fn resolve_await_keyword(&self) -> TokenKind {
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
    pub(super) fn lookahead_is_def_keyword(&self) -> bool {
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
}
