//! Core parser state, bounded checkpoints, recursion guard, and top-level entry points.

use pyc_ast::{
    Expr, ExprContext, FutureFlags, HasRange, Mod, ModExpression, ModFunctionType, ModInteractive,
    ModModule, Stmt, TypeIgnore,
};
use pyc_diagnostics::{Diagnostic, DiagnosticCode};
use pyc_lexer::{Token, TokenFlags, TokenKind, tokenize};
use pyc_source::{
    Interner, ParseMode, PythonVersion, SourceEncoding, SymbolId, TextRange, TextSize,
};

use crate::options::ParseOptions;

/// Hard recursive descent depth limit (guarantees zero stack overflow even on 2 MiB debug stacks).
pub const MAX_RECURSION_DEPTH: u32 = 256;

/// O(1) zero-allocation parser backtrack checkpoint.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) struct Checkpoint {
    pub(crate) pos: usize,
    pub(crate) diag_len: usize,
}

pub(crate) struct Parser<'src> {
    pub(crate) src: &'src str,
    pub(crate) tokens: Vec<Token>,
    pub(crate) pos: usize,
    pub(crate) options: ParseOptions,
    pub(crate) encoding: SourceEncoding,
    pub(crate) interner: Interner,
    pub(crate) type_ignores: Vec<TypeIgnore>,
    pub(crate) future_flags: FutureFlags,
    pub(crate) in_module_header: bool,
    pub(crate) seen_docstring: bool,
    pub(crate) diagnostics: Vec<Diagnostic>,
    pub(crate) recursion_depth: u32,
    pub(crate) eof_token: Token,
    /// Tracks whether the most recently parsed `parse_atom` / primary expression was wrapped in
    /// outer parentheses `(...)` (with its outer span), so `Stmt::Expr` matches CPython's span.
    pub(crate) last_paren_span: Option<TextRange>,
}

impl<'src> Parser<'src> {
    pub(crate) fn new(
        src: &'src str,
        options: ParseOptions,
        encoding: SourceEncoding,
    ) -> Self {
        let lex = tokenize(src, options.version, options.mode, options.type_comments);
        let mut type_ignores = Vec::new();
        let tokens = if options.type_comments {
            let mut filtered = Vec::with_capacity(lex.tokens.len());
            // Side-channel `# type: ignore[...]` tokens so they never perturb grammar parsing.
            for tok in lex.tokens {
                if tok.kind == TokenKind::TypeIgnore {
                    let tag = tok.range.slice(src).unwrap_or("");
                    type_ignores.push(TypeIgnore {
                        range: tok.range,
                        tag: Box::from(tag),
                    });
                } else {
                    filtered.push(tok);
                }
            }
            filtered
        } else {
            lex.tokens
        };

        let eof_pos = TextSize::from_usize_saturating(src.len());
        let eof_token = tokens
            .last()
            .copied()
            .unwrap_or_else(|| Token::new(TokenKind::Eof, TextRange::empty(eof_pos)));

        Self {
            src,
            tokens,
            pos: 0,
            options,
            encoding,
            interner: Interner::with_capacity((src.len() / 64).clamp(16, 4096)),
            type_ignores,
            future_flags: FutureFlags::EMPTY,
            in_module_header: true,
            seen_docstring: false,
            diagnostics: lex.diagnostics,
            recursion_depth: 0,
            eof_token,
            last_paren_span: None,
        }
    }

    pub(crate) fn parse(mut self) -> (Mod, Interner, Vec<Diagnostic>) {
        let module = match self.options.mode {
            ParseMode::Exec => self.parse_file_input(),
            ParseMode::Eval => self.parse_eval_input(),
            ParseMode::Single => self.parse_interactive_input(),
            ParseMode::FuncType => self.parse_func_type_input(),
        };
        (module, self.interner, self.diagnostics)
    }

    fn parse_file_input(&mut self) -> Mod {
        let mut body = Vec::new();
        while !self.at(TokenKind::Eof) {
            if self.eat(TokenKind::Newline).is_some() {
                continue;
            }
            let before = self.pos;
            self.parse_statement(&mut body);
            if self.pos == before && !self.at(TokenKind::Eof) {
                // Guaranteed forward progress on malformed input.
                let bad = self.bump();
                self.error(
                    DiagnosticCode::SyntaxError,
                    "invalid syntax",
                    bad.range,
                );
                body.push(Stmt::Error(bad.range));
            }
        }
        Mod::Module(ModModule {
            body,
            type_ignores: std::mem::take(&mut self.type_ignores),
            future_flags: self.future_flags,
            version: self.options.version,
            encoding: self.encoding.clone(),
        })
    }

    fn parse_eval_input(&mut self) -> Mod {
        while self.eat(TokenKind::Newline).is_some() {}
        let body = if self.at(TokenKind::Eof) {
            let r = self.current_range();
            self.error(DiagnosticCode::SyntaxError, "unexpected EOF while parsing", r);
            Expr::Error(r)
        } else {
            self.parse_expressions()
        };
        while self.eat(TokenKind::Newline).is_some() {}
        if !self.at(TokenKind::Eof) {
            let r = self.current_range();
            self.error(DiagnosticCode::SyntaxError, "invalid syntax", r);
        }
        Mod::Expression(ModExpression {
            body: Box::new(body),
        })
    }

    fn parse_interactive_input(&mut self) -> Mod {
        let mut body = Vec::new();
        if self.eat(TokenKind::Newline).is_none() && !self.at(TokenKind::Eof) {
            self.parse_statement(&mut body);
        }
        Mod::Interactive(ModInteractive { body })
    }

    fn parse_func_type_input(&mut self) -> Mod {
        while self.eat(TokenKind::Newline).is_some() {}
        let mut argtypes = Vec::new();
        self.expect(TokenKind::LParen);

        if !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            loop {
                if self.eat(TokenKind::DoubleStar).is_some() {
                    argtypes.push(self.parse_expression());
                    break;
                }
                if self.eat(TokenKind::Star).is_some() {
                    argtypes.push(self.parse_expression());
                    if self.eat(TokenKind::Comma).is_some()
                        && self.eat(TokenKind::DoubleStar).is_some()
                    {
                        argtypes.push(self.parse_expression());
                    }
                    break;
                }
                argtypes.push(self.parse_expression());
                if self.eat(TokenKind::Comma).is_none() || self.at(TokenKind::RParen) {
                    break;
                }
            }
        }
        self.expect(TokenKind::RParen);
        self.expect(TokenKind::Arrow);
        let returns = self.parse_expression();
        while self.eat(TokenKind::Newline).is_some() {}
        if !self.at(TokenKind::Eof) {
            let r = self.current_range();
            self.error(DiagnosticCode::SyntaxError, "invalid syntax", r);
        }
        Mod::FunctionType(ModFunctionType {
            argtypes,
            returns: Box::new(returns),
        })
    }

    // ------------------------------------------------------------------
    // Token navigation & O(1) checkpointing
    // ------------------------------------------------------------------

    #[inline]
    pub(crate) fn current(&self) -> Token {
        self.tokens.get(self.pos).copied().unwrap_or(self.eof_token)
    }

    #[inline]
    pub(crate) fn current_kind(&self) -> TokenKind {
        self.current().kind
    }

    #[inline]
    pub(crate) fn current_range(&self) -> TextRange {
        self.current().range
    }

    #[inline]
    pub(crate) fn peek(&self, offset: usize) -> Token {
        self.tokens
            .get(self.pos.saturating_add(offset))
            .copied()
            .unwrap_or(self.eof_token)
    }

    #[inline]
    pub(crate) fn peek_kind(&self, offset: usize) -> TokenKind {
        self.peek(offset).kind
    }

    #[inline]
    pub(crate) fn at(&self, kind: TokenKind) -> bool {
        self.current_kind() == kind
    }

    /// Exact raw-text soft keyword match (BEFORE NFKC normalization, per PEP 634 & PEP 695).
    #[inline]
    pub(crate) fn at_soft_keyword(&self, kw: &str) -> bool {
        let tok = self.current();
        tok.kind == TokenKind::Name
            && !tok.flags.contains(TokenFlags::NON_ASCII_IDENT)
            && tok.range.slice(self.src) == Some(kw)
    }

    #[inline]
    pub(crate) fn bump(&mut self) -> Token {
        let tok = self.current();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    #[inline]
    pub(crate) fn eat(&mut self, kind: TokenKind) -> Option<Token> {
        if self.at(kind) {
            Some(self.bump())
        } else {
            None
        }
    }

    pub(crate) fn expect(&mut self, kind: TokenKind) -> Option<Token> {
        if self.at(kind) {
            Some(self.bump())
        } else {
            let r = self.current_range();
            self.error(
                DiagnosticCode::SyntaxError,
                format!("expected {kind:?}"),
                r,
            );
            None
        }
    }

    #[inline]
    pub(crate) fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            pos: self.pos,
            diag_len: self.diagnostics.len(),
        }
    }

    #[inline]
    pub(crate) fn rewind(&mut self, cp: Checkpoint) {
        self.pos = cp.pos;
        self.diagnostics.truncate(cp.diag_len);
    }

    #[inline]
    pub(crate) fn prev_end(&self) -> TextSize {
        if self.pos > 0 {
            self.tokens
                .get(self.pos - 1)
                .map(|t| t.range.end())
                .unwrap_or(TextSize::ZERO)
        } else {
            TextSize::ZERO
        }
    }

    #[inline]
    pub(crate) fn text(&self, tok: Token) -> &'src str {
        tok.range.slice(self.src).unwrap_or("")
    }

    #[inline]
    pub(crate) fn intern_tok(&mut self, tok: Token) -> SymbolId {
        let raw = self.text(tok);
        if tok.flags.contains(TokenFlags::NON_ASCII_IDENT) {
            self.interner.intern_ident(raw)
        } else {
            self.interner.intern(raw)
        }
    }

    pub(crate) fn parse_name_token(&mut self) -> Option<(SymbolId, TextRange)> {
        if self.at(TokenKind::Name) {
            let tok = self.bump();
            let sym = self.intern_tok(tok);
            Some((sym, tok.range))
        } else {
            let r = self.current_range();
            self.error(DiagnosticCode::SyntaxError, "expected identifier", r);
            None
        }
    }

    // ------------------------------------------------------------------
    // Recursion guard & diagnostics
    // ------------------------------------------------------------------

    #[inline]
    pub(crate) fn enter_recursion(&mut self, range: TextRange) -> bool {
        if self.recursion_depth >= MAX_RECURSION_DEPTH {
            self.error(
                DiagnosticCode::LimitExceeded,
                "maximum recursion depth exceeded during parsing",
                range,
            );
            return false;
        }
        self.recursion_depth += 1;
        true
    }

    #[inline]
    pub(crate) fn leave_recursion(&mut self) {
        self.recursion_depth = self.recursion_depth.saturating_sub(1);
    }

    #[inline]
    pub(crate) fn error(
        &mut self,
        code: DiagnosticCode,
        message: impl Into<String>,
        range: TextRange,
    ) {
        self.diagnostics.push(Diagnostic::error(code, message, range));
    }

    #[inline]
    pub(crate) fn version_error(
        &mut self,
        feature: &str,
        min_version: PythonVersion,
        range: TextRange,
    ) {
        self.diagnostics.push(Diagnostic::version_mismatch(
            feature,
            min_version,
            self.options.version,
            range,
        ));
    }

    /// Recursively sets target [`ExprContext`] (`Store` or `Del`) and checks basic assignability.
    pub(crate) fn set_expr_context(&mut self, expr: &mut Expr, ctx: ExprContext) {
        match expr {
            Expr::Name(n) => n.ctx = ctx,
            Expr::Attribute(a) => a.ctx = ctx,
            Expr::Subscript(s) => s.ctx = ctx,
            Expr::Starred(s) => {
                if ctx == ExprContext::Del {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "cannot delete starred",
                        s.range,
                    );
                }
                s.ctx = ctx;
                self.set_expr_context(&mut s.value, ctx);
            }
            Expr::List(l) => {
                l.ctx = ctx;
                let mut starred_count = 0usize;
                for elt in &mut l.elts {
                    if matches!(elt, Expr::Starred(_)) {
                        starred_count += 1;
                    }
                    self.set_expr_context(elt, ctx);
                }
                if starred_count > 1
                    && ctx == ExprContext::Store
                    && self.options.validation == pyc_source::ValidationLevel::CompileStrict
                {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "multiple starred expressions in assignment",
                        l.range,
                    );
                }
            }
            Expr::Tuple(t) => {
                t.ctx = ctx;
                let mut starred_count = 0usize;
                for elt in &mut t.elts {
                    if matches!(elt, Expr::Starred(_)) {
                        starred_count += 1;
                    }
                    self.set_expr_context(elt, ctx);
                }
                if starred_count > 1
                    && ctx == ExprContext::Store
                    && self.options.validation == pyc_source::ValidationLevel::CompileStrict
                {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "multiple starred expressions in assignment",
                        t.range,
                    );
                }
            }
            Expr::Error(_) => {}
            other => {
                let verb = if ctx == ExprContext::Del {
                    "delete"
                } else {
                    "assign to"
                };
                let r = other.range();
                self.error(
                    DiagnosticCode::SyntaxError,
                    format!("cannot {verb} expression here"),
                    r,
                );
            }
        }
    }

}
