//! String, f-string/t-string, numeric literal scanning, and Unicode ident predicates.

#[allow(unused_imports)]
use super::*;

impl<'src> Lexer<'src> {
    pub(super) fn match_string_prefix(&self) -> Option<(usize, TokenFlags, Option<FtKind>)> {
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

    pub(super) fn lex_string_or_ft(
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
    pub(super) fn lex_ft_middle(&mut self) -> bool {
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
    pub(super) fn matches_quote(&self, quote: u8, qlen: usize) -> bool {
        if qlen == 1 {
            self.peek() == Some(quote)
        } else {
            self.peek() == Some(quote)
                && self.peek_at(1) == Some(quote)
                && self.peek_at(2) == Some(quote)
        }
    }

    pub(super) fn lex_number(&mut self, starts_with_dot: bool) {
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

    pub(super) fn scan_radix_digits(
        &mut self,
        radix: u8,
        flags: &mut TokenFlags,
        start: usize,
    ) -> bool {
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

    pub(super) fn scan_digits_with_underscores(
        &mut self,
        radix: u8,
        flags: &mut TokenFlags,
        start: usize,
    ) {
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
    pub(super) fn verify_end_of_number(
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
pub(super) fn is_radix_digit(b: u8, radix: u8) -> bool {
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
pub(super) fn is_non_printable_unicode(ch: char) -> bool {
    !pyc_source::is_py_printable(ch)
}
