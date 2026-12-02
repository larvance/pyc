//! Compound statements (`def`, `class`, `if`, `while`, `for`, `with`, `try`, `match`) and suites.

#[allow(unused_imports)]
use super::*;

impl Parser<'_> {
    pub(super) fn parse_decorated(&mut self) -> Stmt {
        let mut decorators = Vec::new();
        while let Some(at_tok) = self.eat(TokenKind::At) {
            let dec = self.parse_named_expression();
            if !self.options.version.supports_arbitrary_decorators()
                && !is_pre39_valid_decorator(&dec)
            {
                self.version_error(
                    "Arbitrary decorator expression (PEP 614)",
                    PythonVersion::Py39,
                    at_tok.range.cover(dec.range()),
                );
            }
            decorators.push(dec);
            self.expect(TokenKind::Newline);
        }

        match self.current_kind() {
            TokenKind::Def => self.parse_function_def(decorators, false),
            TokenKind::Async if self.peek_kind(1) == TokenKind::Def => {
                let async_tok = self.bump();
                if !self.options.version.supports_async_await() {
                    self.version_error(
                        "'async def' (PEP 492)",
                        PythonVersion::Py35,
                        async_tok.range,
                    );
                }
                self.parse_function_def_with_start(decorators, true, async_tok.range.start())
            }
            TokenKind::Class => self.parse_class_def(decorators),
            _ => {
                let r = self.current_range();
                self.error(
                    DiagnosticCode::SyntaxError,
                    "expected 'def', 'async def', or 'class' after decorator",
                    r,
                );
                Stmt::Error(r)
            }
        }
    }

    pub(super) fn parse_function_def(&mut self, decorator_list: Vec<Expr>, is_async: bool) -> Stmt {
        let start = self.current_range().start();
        self.parse_function_def_with_start(decorator_list, is_async, start)
    }

    pub(super) fn parse_function_def_with_start(
        &mut self,
        decorator_list: Vec<Expr>,
        is_async: bool,
        start: pyc_source::TextSize,
    ) -> Stmt {
        let def_tok = self.bump(); // 'def'
        let (name, name_range) = self
            .parse_name_token()
            .unwrap_or_else(|| (self.interner.intern(""), def_tok.range));
        let type_params = self.parse_optional_type_params();

        self.expect(TokenKind::LParen);
        let args = self.parse_parameters(true, TokenKind::RParen);
        self.expect(TokenKind::RParen);

        let returns = if self.eat(TokenKind::Arrow).is_some() {
            Some(Box::new(self.parse_expression()))
        } else {
            None
        };

        if self.eat(TokenKind::Colon).is_none() {
            self.error(
                DiagnosticCode::SyntaxError,
                "expected ':' after function header",
                self.current_range(),
            );
            self.recover_to_colon_or_newline();
            let _ = self.eat(TokenKind::Colon);
        }

        let mut type_comment = self.eat_type_comment();
        let body = self.parse_func_body_suite(&mut type_comment);
        let end = body
            .last()
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| self.prev_end());

        Stmt::FunctionDef(Box::new(StmtFunctionDef {
            range: TextRange::new(start, end),
            is_async,
            name,
            name_range,
            type_params,
            args: Box::new(args),
            body,
            decorator_list,
            returns,
            type_comment,
        }))
    }

    pub(super) fn parse_class_def(&mut self, decorator_list: Vec<Expr>) -> Stmt {
        let class_tok = self.bump();
        let (name, name_range) = self
            .parse_name_token()
            .unwrap_or_else(|| (self.interner.intern(""), class_tok.range));
        let type_params = self.parse_optional_type_params();

        let (bases, keywords) = if let Some(lparen) = self.eat(TokenKind::LParen) {
            let pair = self.parse_call_arguments(lparen.range);
            self.expect(TokenKind::RParen);
            pair
        } else {
            (Vec::new(), Vec::new())
        };

        if self.eat(TokenKind::Colon).is_none() {
            self.error(
                DiagnosticCode::SyntaxError,
                "expected ':' after class header",
                self.current_range(),
            );
            self.recover_to_colon_or_newline();
            let _ = self.eat(TokenKind::Colon);
        }

        let body = self.parse_suite();
        let end = body
            .last()
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| self.prev_end());

        Stmt::ClassDef(Box::new(StmtClassDef {
            range: TextRange::new(class_tok.range.start(), end),
            name,
            name_range,
            type_params,
            bases,
            keywords,
            body,
            decorator_list,
        }))
    }

    pub(super) fn parse_if_stmt(&mut self) -> Stmt {
        let kw = self.bump(); // 'if' or 'elif'
        let test = self.parse_named_expression();
        if self.eat(TokenKind::Colon).is_none() {
            self.error(
                DiagnosticCode::SyntaxError,
                "expected ':'",
                self.current_range(),
            );
            self.recover_to_colon_or_newline();
            let _ = self.eat(TokenKind::Colon);
        }
        let body = self.parse_suite();

        let orelse = if self.at(TokenKind::Elif) {
            vec![self.parse_if_stmt()]
        } else if self.eat(TokenKind::Else).is_some() {
            self.expect(TokenKind::Colon);
            self.parse_suite()
        } else {
            Vec::new()
        };

        let end = orelse
            .last()
            .or_else(|| body.last())
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| self.prev_end());

        Stmt::If(Box::new(StmtIf {
            range: TextRange::new(kw.range.start(), end),
            test: Box::new(test),
            body,
            orelse,
        }))
    }

    pub(super) fn parse_while_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        let test = self.parse_named_expression();
        self.expect(TokenKind::Colon);
        let body = self.parse_suite();
        let orelse = if self.eat(TokenKind::Else).is_some() {
            self.expect(TokenKind::Colon);
            self.parse_suite()
        } else {
            Vec::new()
        };
        let end = orelse
            .last()
            .or_else(|| body.last())
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| self.prev_end());
        Stmt::While(Box::new(StmtWhile {
            range: TextRange::new(kw.range.start(), end),
            test: Box::new(test),
            body,
            orelse,
        }))
    }

    pub(super) fn parse_for_stmt(&mut self, is_async: bool) -> Stmt {
        let start = self.current_range().start();
        self.parse_for_stmt_with_start(is_async, start)
    }

    pub(super) fn parse_for_stmt_with_start(
        &mut self,
        is_async: bool,
        start: pyc_source::TextSize,
    ) -> Stmt {
        self.bump(); // 'for'
        let mut target = self.parse_for_targets();
        self.set_expr_context(&mut target, ExprContext::Store);
        self.expect(TokenKind::In);
        let iter = self.parse_star_expressions();
        if !self.options.version.supports_unpacking_in_for() && contains_top_level_starred(&iter) {
            self.version_error(
                "Iterable unpacking in 'for' loop",
                PythonVersion::Py39,
                iter.range(),
            );
        }
        self.expect(TokenKind::Colon);
        let type_comment = self.eat_type_comment();
        let body = self.parse_suite();
        let orelse = if self.eat(TokenKind::Else).is_some() {
            self.expect(TokenKind::Colon);
            self.parse_suite()
        } else {
            Vec::new()
        };
        let end = orelse
            .last()
            .or_else(|| body.last())
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| self.prev_end());
        Stmt::For(Box::new(StmtFor {
            range: TextRange::new(start, end),
            is_async,
            target: Box::new(target),
            iter: Box::new(iter),
            body,
            orelse,
            type_comment,
        }))
    }

    pub(super) fn parse_with_stmt(&mut self, is_async: bool) -> Stmt {
        let start = self.current_range().start();
        self.parse_with_stmt_with_start(is_async, start)
    }

    /// Exact multi-version `with` / `async with` parser:
    /// - Python 3.0: single `with_item` only.
    /// - Python 3.1–3.8: multiple unparenthesized `with_item`s (`with (a, b):` parses as 1 Tuple item!).
    /// - Python 3.9+: parenthesized multi-item `with (a, b):` via bounded checkpoint;
    ///   CPython 3.13+ adds `TYPE_COMMENT` to parenthesized sync `with` ONLY (not `async with`).
    pub(super) fn parse_with_stmt_with_start(
        &mut self,
        is_async: bool,
        start: pyc_source::TextSize,
    ) -> Stmt {
        let with_tok = self.bump(); // 'with'
        let mut items = Vec::new();
        let mut type_comment = None;
        let mut parsed_parenthesized = false;

        if self.at(TokenKind::LParen) && self.options.version.supports_parenthesized_with() {
            let cp = self.checkpoint();
            self.bump(); // '('
            let mut paren_items = Vec::new();
            let mut ok = !self.at(TokenKind::RParen);
            while ok && !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                let before_diags = self.diagnostics.len();
                let item = self.parse_with_item();
                if self.diagnostics.len() != before_diags {
                    ok = false;
                    break;
                }
                paren_items.push(item);
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
            }
            if ok && self.eat(TokenKind::RParen).is_some() && self.eat(TokenKind::Colon).is_some() {
                // Check CPython 3.13+ `TYPE_COMMENT` asymmetry:
                // - sync `with (a, b): # type: ...` -> parenthesized ONLY on >= Py313
                // - `async with (a, b): # type: ...` -> CPython 3.14 still falls back to unparenthesized!
                let has_tc = self.at(TokenKind::TypeComment);
                let allow_tc_here =
                    !is_async && self.options.version.supports_type_comment_on_paren_with();
                if has_tc && !allow_tc_here {
                    self.rewind(cp);
                } else {
                    if has_tc {
                        type_comment = self.eat_type_comment();
                    }
                    items = paren_items;
                    parsed_parenthesized = true;
                }
            } else {
                self.rewind(cp);
            }
        }

        if !parsed_parenthesized {
            loop {
                items.push(self.parse_with_item());
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
            }
            if items.len() > 1 && !self.options.version.supports_multi_item_with() {
                self.version_error(
                    "Multiple context managers in a single 'with' statement",
                    PythonVersion::Py31,
                    with_tok.range,
                );
            }
            self.expect(TokenKind::Colon);
            type_comment = self.eat_type_comment();
        }

        let body = self.parse_suite();
        let end = body
            .last()
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| self.prev_end());

        Stmt::With(Box::new(StmtWith {
            range: TextRange::new(start, end),
            is_async,
            items,
            body,
            type_comment,
        }))
    }

    pub(super) fn parse_with_item(&mut self) -> WithItem {
        let context_expr = self.parse_expression();
        let optional_vars = if self.eat(TokenKind::As).is_some() {
            let mut target = self.parse_single_star_target();
            self.set_expr_context(&mut target, ExprContext::Store);
            Some(target)
        } else {
            None
        };
        WithItem {
            context_expr,
            optional_vars,
        }
    }

    /// Parses a singular `star_target` (used by `with ... as target`, which does NOT consume `,`).
    pub(super) fn parse_single_star_target(&mut self) -> Expr {
        if let Some(star) = self.eat(TokenKind::Star) {
            let inner = self.parse_single_star_target();
            let range = TextRange::new(star.range.start(), inner.range().end());
            return Expr::Starred(Box::new(pyc_ast::ExprStarred {
                range,
                value: Box::new(inner),
                ctx: ExprContext::Load,
            }));
        }
        self.parse_primary()
    }

    pub(super) fn parse_try_stmt(&mut self) -> Stmt {
        let kw = self.bump(); // 'try'
        self.expect(TokenKind::Colon);
        let body = self.parse_suite();

        let mut handlers = Vec::new();
        let mut seen_regular_except = false;
        let mut seen_star_except = false;
        let mut seen_bare_except = false;

        while let Some(exc_tok) = self.eat(TokenKind::Except) {
            let is_star_handler = if let Some(star) = self.eat(TokenKind::Star) {
                if !self.options.version.supports_except_star() {
                    self.version_error(
                        "Exception group 'except*' (PEP 654)",
                        PythonVersion::Py311,
                        exc_tok.range.cover(star.range),
                    );
                }
                seen_star_except = true;
                true
            } else {
                seen_regular_except = true;
                false
            };

            if seen_bare_except {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "default 'except:' must be last",
                    exc_tok.range,
                );
            }

            let mut type_ = None;
            let mut name = None;
            let mut name_range = None;

            if self.at(TokenKind::Colon) {
                if is_star_handler {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "expected one or more exception types after 'except*'",
                        exc_tok.range,
                    );
                } else {
                    seen_bare_except = true;
                }
            } else {
                // PEP 758 (3.14+): `except A, B:` / `except A,:` / `except* A, B:` uses `expressions`
                // (not `star_expressions`) and forbids `as name` on unparenthesized tuples!
                let expr = self.parse_expressions();
                let is_unparen_tuple = matches!(&expr, Expr::Tuple(t) if !t.parenthesized);

                if is_unparen_tuple && !self.options.version.supports_unparenthesized_except() {
                    self.version_error(
                        "Unparenthesized multiple exception types (PEP 758)",
                        PythonVersion::Py314,
                        expr.range(),
                    );
                }

                if let Some(as_tok) = self.eat(TokenKind::As) {
                    if is_unparen_tuple {
                        self.error(
                            DiagnosticCode::SyntaxError,
                            "cannot use 'as' with unparenthesized multiple exception types",
                            as_tok.range,
                        );
                    }
                    if let Some((n, nr)) = self.parse_name_token() {
                        name = Some(n);
                        name_range = Some(nr);
                    }
                }
                type_ = Some(Box::new(expr));
            }

            self.expect(TokenKind::Colon);
            let hbody = self.parse_suite();
            let hend = hbody
                .last()
                .map(HasRange::range)
                .map(|r| r.end())
                .unwrap_or_else(|| self.prev_end());

            handlers.push(ExceptHandler {
                range: TextRange::new(exc_tok.range.start(), hend),
                type_,
                name,
                name_range,
                body: hbody,
            });
        }

        if seen_regular_except && seen_star_except {
            self.error(
                DiagnosticCode::SyntaxError,
                "cannot have both 'except' and 'except*' on the same 'try'",
                kw.range,
            );
        }

        let orelse = if let Some(else_tok) = self.eat(TokenKind::Else) {
            if handlers.is_empty() {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "'else' block requires at least one 'except' block",
                    else_tok.range,
                );
            }
            self.expect(TokenKind::Colon);
            self.parse_suite()
        } else {
            Vec::new()
        };

        let finalbody = if self.eat(TokenKind::Finally).is_some() {
            self.expect(TokenKind::Colon);
            self.parse_suite()
        } else {
            Vec::new()
        };

        if handlers.is_empty() && finalbody.is_empty() {
            self.error(
                DiagnosticCode::SyntaxError,
                "expected 'except' or 'finally' block",
                kw.range,
            );
        }

        let end = finalbody
            .last()
            .or_else(|| orelse.last())
            .or_else(|| handlers.last().and_then(|h| h.body.last()))
            .or_else(|| body.last())
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| self.prev_end());

        Stmt::Try(Box::new(StmtTry {
            range: TextRange::new(kw.range.start(), end),
            is_star: seen_star_except,
            body,
            handlers,
            orelse,
            finalbody,
        }))
    }

    /// Bounded PEP 634 `match` soft-keyword checkpoint:
    /// Succeeds ONLY if followed by a valid `subject_expr`, `:`, `NEWLINE`, and `INDENT`!
    pub(super) fn try_parse_match_stmt(&mut self) -> Option<Stmt> {
        // Quick rejection when clearly an identifier (`match = 1`, `match: int = 1`, `match.x`, `match;`).
        if matches!(
            self.peek_kind(1),
            TokenKind::Colon
                | TokenKind::Equal
                | TokenKind::Semi
                | TokenKind::Newline
                | TokenKind::Dot
                | TokenKind::Eof
        ) || self.peek_kind(1).is_augassign()
        {
            return None;
        }

        let cp = self.checkpoint();
        let match_tok = self.bump();
        let before_diags = self.diagnostics.len();
        let subject = self.parse_match_subject();

        if self.diagnostics.len() != before_diags
            || self.eat(TokenKind::Colon).is_none()
            || self.eat(TokenKind::Newline).is_none()
            || self.eat(TokenKind::Indent).is_none()
        {
            self.rewind(cp);
            return None;
        }

        if !self.options.version.supports_match_stmt() {
            self.version_error(
                "'match' statement (PEP 634)",
                PythonVersion::Py310,
                match_tok.range,
            );
        }

        let mut cases = Vec::new();
        while !matches!(self.current_kind(), TokenKind::Dedent | TokenKind::Eof) {
            if self.eat(TokenKind::Newline).is_some() {
                continue;
            }
            if !self.at_soft_keyword("case") {
                let r = self.current_range();
                self.error(
                    DiagnosticCode::SyntaxError,
                    "expected 'case' block inside 'match' statement",
                    r,
                );
                let before = self.pos;
                self.recover_to_stmt_end();
                let _ = self.eat(TokenKind::Newline);
                if self.pos == before
                    && !matches!(self.current_kind(), TokenKind::Dedent | TokenKind::Eof)
                {
                    self.bump();
                }
                continue;
            }
            self.bump(); // 'case'
            let pattern = self.parse_patterns();
            let guard = if self.eat(TokenKind::If).is_some() {
                Some(self.parse_named_expression())
            } else {
                None
            };
            self.expect(TokenKind::Colon);
            let body = self.parse_suite();
            cases.push(MatchCase {
                pattern,
                guard,
                body,
            });
        }

        self.expect(TokenKind::Dedent);
        if cases.is_empty() {
            self.error(
                DiagnosticCode::SyntaxError,
                "expected at least one 'case' block in 'match' statement",
                match_tok.range,
            );
        }

        let end = cases
            .last()
            .and_then(|c| c.body.last())
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| self.prev_end());

        Some(Stmt::Match(Box::new(StmtMatch {
            range: TextRange::new(match_tok.range.start(), end),
            subject: Box::new(subject),
            cases,
        })))
    }

    // ------------------------------------------------------------------
    // Suites & Type Comments
    // ------------------------------------------------------------------

    pub(super) fn eat_type_comment(&mut self) -> Option<Box<str>> {
        if self.at(TokenKind::TypeComment) {
            let tok = self.bump();
            Some(self.text(tok).trim().to_owned().into_boxed_str())
        } else {
            None
        }
    }

    pub(super) fn parse_suite(&mut self) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        if self.eat(TokenKind::Newline).is_some() {
            if self.eat(TokenKind::Indent).is_none() {
                self.error(
                    DiagnosticCode::IndentationError,
                    "expected an indented block",
                    self.current_range(),
                );
                return stmts;
            }
            while !matches!(self.current_kind(), TokenKind::Dedent | TokenKind::Eof) {
                if self.eat(TokenKind::Newline).is_some() {
                    continue;
                }
                let before = self.pos;
                self.parse_statement(&mut stmts);
                if self.pos == before
                    && !matches!(self.current_kind(), TokenKind::Dedent | TokenKind::Eof)
                {
                    let bad = self.bump();
                    self.error(DiagnosticCode::SyntaxError, "invalid syntax", bad.range);
                    stmts.push(Stmt::Error(bad.range));
                }
            }
            self.expect(TokenKind::Dedent);
        } else {
            self.parse_simple_stmts(&mut stmts);
        }
        stmts
    }

    /// Mirrors `func_body_suite` in CPython `python.gram`, allowing a `TYPE_COMMENT` on the
    /// line immediately before `INDENT` OR as the first indented line of a function body.
    pub(super) fn parse_func_body_suite(
        &mut self,
        type_comment: &mut Option<Box<str>>,
    ) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        if self.eat(TokenKind::Newline).is_some() {
            if self.at(TokenKind::TypeComment) {
                let tc = self.eat_type_comment();
                if type_comment.is_none() {
                    *type_comment = tc;
                }
                self.expect(TokenKind::Newline);
            }
            if self.eat(TokenKind::Indent).is_none() {
                self.error(
                    DiagnosticCode::IndentationError,
                    "expected an indented block",
                    self.current_range(),
                );
                return stmts;
            }
            if self.at(TokenKind::TypeComment) {
                let tc = self.eat_type_comment();
                if type_comment.is_none() {
                    *type_comment = tc;
                }
                self.expect(TokenKind::Newline);
            }
            while !matches!(self.current_kind(), TokenKind::Dedent | TokenKind::Eof) {
                if self.eat(TokenKind::Newline).is_some() {
                    continue;
                }
                let before = self.pos;
                self.parse_statement(&mut stmts);
                if self.pos == before
                    && !matches!(self.current_kind(), TokenKind::Dedent | TokenKind::Eof)
                {
                    let bad = self.bump();
                    self.error(DiagnosticCode::SyntaxError, "invalid syntax", bad.range);
                    stmts.push(Stmt::Error(bad.range));
                }
            }
            self.expect(TokenKind::Dedent);
        } else {
            self.parse_simple_stmts(&mut stmts);
        }
        stmts
    }
}

/// Checks Python 3.0–3.8 decorator syntax: `@dotted_name ['(' [arglist] ')']`.
pub(super) fn is_pre39_valid_decorator(expr: &Expr) -> bool {
    match expr {
        Expr::Name(_) => true,
        Expr::Attribute(a) => is_dotted_name(&a.value),
        Expr::Call(c) => is_dotted_name(&c.func),
        _ => false,
    }
}

pub(super) fn is_dotted_name(expr: &Expr) -> bool {
    match expr {
        Expr::Name(_) => true,
        Expr::Attribute(a) => is_dotted_name(&a.value),
        _ => false,
    }
}
