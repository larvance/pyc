//! Statement parser covering all 24 consolidated Python 3.0–3.14 statement forms and bounded PEG checkpoints.

use pyc_ast::{
    Alias, ExceptHandler, Expr, ExprContext, ExprName, FutureFeatureLookup, HasRange, MatchCase,
    Operator, Stmt, StmtAnnAssign, StmtAssert, StmtAssign, StmtAugAssign, StmtClassDef, StmtDelete,
    StmtExpr, StmtFor, StmtFunctionDef, StmtGlobal, StmtIf, StmtImport, StmtImportFrom, StmtMatch,
    StmtNonlocal, StmtRaise, StmtReturn, StmtTry, StmtTypeAlias, StmtWhile, StmtWith, WithItem,
    lookup_future_feature,
};
use pyc_diagnostics::DiagnosticCode;
use pyc_lexer::TokenKind;
use pyc_source::{PythonVersion, SymbolId, TextRange};

use crate::expr::{contains_top_level_starred, is_expr_list_terminator};
use crate::parser::Parser;

impl Parser<'_> {
    pub(crate) fn parse_statement(&mut self, out: &mut Vec<Stmt>) {
        if !self.enter_recursion(self.current_range()) {
            self.recover_to_stmt_end();
            let _ = self.eat(TokenKind::Newline);
            return;
        }

        if let Some(stmt) = self.try_parse_compound_stmt() {
            self.in_module_header = false;
            out.push(stmt);
        } else {
            self.parse_simple_stmts(out);
        }

        self.leave_recursion();
    }

    fn try_parse_compound_stmt(&mut self) -> Option<Stmt> {
        match self.current_kind() {
            TokenKind::At => Some(self.parse_decorated()),
            TokenKind::Def => Some(self.parse_function_def(Vec::new(), false)),
            TokenKind::Class => Some(self.parse_class_def(Vec::new())),
            TokenKind::If => Some(self.parse_if_stmt()),
            TokenKind::For => Some(self.parse_for_stmt(false)),
            TokenKind::While => Some(self.parse_while_stmt()),
            TokenKind::With => Some(self.parse_with_stmt(false)),
            TokenKind::Try => Some(self.parse_try_stmt()),
            TokenKind::Async => match self.peek_kind(1) {
                TokenKind::Def => {
                    let async_tok = self.bump();
                    if !self.options.version.supports_async_await() {
                        self.version_error(
                            "'async def' (PEP 492)",
                            PythonVersion::Py35,
                            async_tok.range,
                        );
                    }
                    Some(self.parse_function_def_with_start(
                        Vec::new(),
                        true,
                        async_tok.range.start(),
                    ))
                }
                TokenKind::For => {
                    let async_tok = self.bump();
                    if !self.options.version.supports_async_await() {
                        self.version_error(
                            "'async for' (PEP 492)",
                            PythonVersion::Py35,
                            async_tok.range,
                        );
                    }
                    Some(self.parse_for_stmt_with_start(true, async_tok.range.start()))
                }
                TokenKind::With => {
                    let async_tok = self.bump();
                    if !self.options.version.supports_async_await() {
                        self.version_error(
                            "'async with' (PEP 492)",
                            PythonVersion::Py35,
                            async_tok.range,
                        );
                    }
                    Some(self.parse_with_stmt_with_start(true, async_tok.range.start()))
                }
                _ => None,
            },
            // PEP 634 `match` soft keyword (bounded checkpoint!).
            TokenKind::Name if self.at_soft_keyword("match") => self.try_parse_match_stmt(),
            _ => None,
        }
    }

    fn parse_simple_stmts(&mut self, out: &mut Vec<Stmt>) {
        loop {
            if matches!(
                self.current_kind(),
                TokenKind::Newline | TokenKind::Dedent | TokenKind::Eof
            ) {
                break;
            }
            let stmt = self.parse_simple_stmt();
            self.update_module_header_state(&stmt);
            out.push(stmt);

            if self.eat(TokenKind::Semi).is_none() {
                break;
            }
        }

        if self.eat(TokenKind::Newline).is_none()
            && !matches!(self.current_kind(), TokenKind::Dedent | TokenKind::Eof)
        {
            let r = self.current_range();
            self.error(
                DiagnosticCode::SyntaxError,
                "invalid syntax (expected newline)",
                r,
            );
            self.recover_to_stmt_end();
            let _ = self.eat(TokenKind::Newline);
        }
    }

    fn parse_simple_stmt(&mut self) -> Stmt {
        match self.current_kind() {
            TokenKind::Pass => {
                let tok = self.bump();
                Stmt::Pass(tok.range)
            }
            TokenKind::Break => {
                let tok = self.bump();
                Stmt::Break(tok.range)
            }
            TokenKind::Continue => {
                let tok = self.bump();
                Stmt::Continue(tok.range)
            }
            TokenKind::Return => self.parse_return_stmt(),
            TokenKind::Raise => self.parse_raise_stmt(),
            TokenKind::Del => self.parse_delete_stmt(),
            TokenKind::Assert => self.parse_assert_stmt(),
            TokenKind::Global => self.parse_global_stmt(),
            TokenKind::Nonlocal => self.parse_nonlocal_stmt(),
            TokenKind::Import => self.parse_import_stmt(),
            TokenKind::From => self.parse_import_from_stmt(),
            TokenKind::Yield => {
                let expr = self.parse_yield_expr();
                Stmt::Expr(Box::new(StmtExpr {
                    range: expr.range(),
                    value: Box::new(expr),
                }))
            }
            // PEP 695 `type` soft keyword (simple_stmt position, allowed after `;`!).
            TokenKind::Name if self.looks_like_type_alias() => self.parse_type_alias_stmt(),
            _ => self.parse_assignment_or_expr_stmt(),
        }
    }

    // ------------------------------------------------------------------
    // Zero-backtrack assignment / annassign / augassign / expr statement
    // ------------------------------------------------------------------

    fn parse_assignment_or_expr_stmt(&mut self) -> Stmt {
        let start = self.current_range().start();
        let mut first = self.parse_star_expressions();
        let outer_paren_span = self.last_paren_span;
        let was_parenthesized = outer_paren_span.is_some();

        // 1. Annotated assignment: `target : annotation [= value]` (PEP 526, 3.6+)
        if let Some(colon) = self.eat(TokenKind::Colon) {
            if !self.options.version.supports_variable_annotations() {
                self.version_error(
                    "Variable annotations (PEP 526)",
                    PythonVersion::Py36,
                    colon.range,
                );
            }
            let simple = matches!(first, Expr::Name(_)) && !was_parenthesized;
            match &mut first {
                Expr::Name(_) | Expr::Attribute(_) | Expr::Subscript(_) => {
                    self.set_expr_context(&mut first, ExprContext::Store);
                }
                _ => {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "illegal target for annotation",
                        first.range(),
                    );
                }
            }
            let annotation = self.parse_expression();
            let value = if self.eat(TokenKind::Equal).is_some() {
                let rhs = if self.at(TokenKind::Yield) {
                    if !self.options.version.supports_broad_annassign_rhs() {
                        self.version_error(
                            "'yield' in annotated assignment",
                            PythonVersion::Py38,
                            self.current_range(),
                        );
                    }
                    self.parse_yield_expr()
                } else {
                    let e = self.parse_star_expressions();
                    if !self.options.version.supports_broad_annassign_rhs()
                        && matches!(e, Expr::Tuple(ref t) if !t.parenthesized)
                    {
                        self.version_error(
                            "Unparenthesized tuple/unpacking in annotated assignment",
                            PythonVersion::Py38,
                            e.range(),
                        );
                    }
                    e
                };
                Some(Box::new(rhs))
            } else {
                None
            };
            let end = self.prev_end();
            return Stmt::AnnAssign(Box::new(StmtAnnAssign {
                range: TextRange::new(start, end),
                target: Box::new(first),
                annotation: Box::new(annotation),
                value,
                simple,
            }));
        }

        // 2. Augmented assignment: `target op= value`
        if let Some(op) = self.eat_augassign_op() {
            match &mut first {
                Expr::Name(_) | Expr::Attribute(_) | Expr::Subscript(_) => {
                    self.set_expr_context(&mut first, ExprContext::Store);
                }
                _ => {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "illegal expression for augmented assignment",
                        first.range(),
                    );
                }
            }
            let value = if self.at(TokenKind::Yield) {
                self.parse_yield_expr()
            } else {
                let rhs = self.parse_star_expressions();
                if !self.options.version.supports_unpacking_in_augassign()
                    && contains_top_level_starred(&rhs)
                {
                    self.version_error(
                        "Iterable unpacking in augmented assignment",
                        PythonVersion::Py39,
                        rhs.range(),
                    );
                }
                rhs
            };
            let range = TextRange::new(start, self.prev_end());
            return Stmt::AugAssign(Box::new(StmtAugAssign {
                range,
                target: Box::new(first),
                op,
                value: Box::new(value),
            }));
        }

        // 3. Chained assignment: `t1 = t2 = ... = value`
        if self.at(TokenKind::Equal) {
            let mut targets = Vec::new();
            let mut cur = first;
            while self.eat(TokenKind::Equal).is_some() {
                if matches!(cur, Expr::Starred(_)) {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "starred assignment target must be in a list or tuple",
                        cur.range(),
                    );
                }
                self.set_expr_context(&mut cur, ExprContext::Store);
                targets.push(cur);

                if self.at(TokenKind::Yield) {
                    cur = self.parse_yield_expr();
                    break;
                }
                cur = self.parse_star_expressions();
            }

            let type_comment = self.eat_type_comment();
            let end = self.prev_end();
            return Stmt::Assign(Box::new(StmtAssign {
                range: TextRange::new(start, end),
                targets,
                value: Box::new(cur),
                type_comment,
            }));
        }

        // 4. Plain expression statement (`*a` is accepted by CPython `ast.parse` and rejected by `compile()`).
        let stmt_range = TextRange::new(start, self.prev_end());
        Stmt::Expr(Box::new(StmtExpr {
            range: stmt_range,
            value: Box::new(first),
        }))
    }

    fn eat_augassign_op(&mut self) -> Option<Operator> {
        let tok = self.current();
        let op = match tok.kind {
            TokenKind::PlusEqual => Operator::Add,
            TokenKind::MinusEqual => Operator::Sub,
            TokenKind::StarEqual => Operator::Mult,
            TokenKind::DoubleStarEqual => Operator::Pow,
            TokenKind::SlashEqual => Operator::Div,
            TokenKind::DoubleSlashEqual => Operator::FloorDiv,
            TokenKind::PercentEqual => Operator::Mod,
            TokenKind::AtEqual => {
                if !self.options.version.supports_matmul() {
                    self.version_error(
                        "Matrix multiplication '@=' (PEP 465)",
                        PythonVersion::Py35,
                        tok.range,
                    );
                }
                Operator::MatMult
            }
            TokenKind::BitAndEqual => Operator::BitAnd,
            TokenKind::BitOrEqual => Operator::BitOr,
            TokenKind::BitXorEqual => Operator::BitXor,
            TokenKind::LShiftEqual => Operator::LShift,
            TokenKind::RShiftEqual => Operator::RShift,
            _ => return None,
        };
        self.bump();
        Some(op)
    }

    // ------------------------------------------------------------------
    // Simple statements
    // ------------------------------------------------------------------

    fn parse_return_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        let value = if is_expr_list_terminator(self.current_kind()) {
            None
        } else {
            let e = self.parse_star_expressions();
            if !self.options.version.supports_unpacking_in_return_yield()
                && contains_top_level_starred(&e)
            {
                self.version_error(
                    "Iterable unpacking in 'return'",
                    PythonVersion::Py38,
                    e.range(),
                );
            }
            Some(Box::new(e))
        };
        let end = if value.is_some() {
            self.prev_end()
        } else {
            kw.range.end()
        };
        Stmt::Return(Box::new(StmtReturn {
            range: TextRange::new(kw.range.start(), end),
            value,
        }))
    }

    fn parse_raise_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        if is_expr_list_terminator(self.current_kind()) {
            return Stmt::Raise(Box::new(StmtRaise {
                range: kw.range,
                exc: None,
                cause: None,
            }));
        }
        let exc = self.parse_expression();
        let cause = if self.eat(TokenKind::From).is_some() {
            Some(Box::new(self.parse_expression()))
        } else {
            None
        };
        Stmt::Raise(Box::new(StmtRaise {
            range: TextRange::new(kw.range.start(), self.prev_end()),
            exc: Some(Box::new(exc)),
            cause,
        }))
    }

    fn parse_delete_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        let mut targets = Vec::new();
        while !is_expr_list_terminator(self.current_kind()) {
            let mut target = self.parse_expression();
            self.set_expr_context(&mut target, ExprContext::Del);
            targets.push(target);
            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }
        if targets.is_empty() {
            self.error(
                DiagnosticCode::SyntaxError,
                "invalid syntax (expected target after 'del')",
                kw.range,
            );
        }
        let range = TextRange::new(kw.range.start(), self.prev_end());
        Stmt::Delete(Box::new(StmtDelete { range, targets }))
    }

    fn parse_assert_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        let test = self.parse_expression();
        let msg = if self.eat(TokenKind::Comma).is_some() {
            Some(Box::new(self.parse_expression()))
        } else {
            None
        };
        Stmt::Assert(Box::new(StmtAssert {
            range: TextRange::new(kw.range.start(), self.prev_end()),
            test: Box::new(test),
            msg,
        }))
    }

    fn parse_global_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        let names = self.parse_name_list();
        Stmt::Global(Box::new(StmtGlobal {
            range: TextRange::new(kw.range.start(), self.prev_end()),
            names,
        }))
    }

    fn parse_nonlocal_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        let names = self.parse_name_list();
        Stmt::Nonlocal(Box::new(StmtNonlocal {
            range: TextRange::new(kw.range.start(), self.prev_end()),
            names,
        }))
    }

    fn parse_name_list(&mut self) -> Vec<SymbolId> {
        let mut names = Vec::new();
        if let Some((sym, _)) = self.parse_name_token() {
            names.push(sym);
            while self.eat(TokenKind::Comma).is_some() {
                if let Some((s, _)) = self.parse_name_token() {
                    names.push(s);
                } else {
                    break;
                }
            }
        }
        names
    }

    fn parse_import_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        let mut names = Vec::new();
        while let Some(alias) = self.parse_dotted_as_name() {
            names.push(alias);
            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }
        Stmt::Import(Box::new(StmtImport {
            range: TextRange::new(kw.range.start(), self.prev_end()),
            names,
        }))
    }

    fn parse_dotted_as_name(&mut self) -> Option<Alias> {
        let (first_sym, first_range) = self.parse_name_token()?;
        let start = first_range.start();
        let mut dotted = String::from(self.interner.resolve(first_sym));
        let mut end = first_range.end();
        while self.eat(TokenKind::Dot).is_some() {
            if let Some((next_sym, next_range)) = self.parse_name_token() {
                dotted.push('.');
                dotted.push_str(self.interner.resolve(next_sym));
                end = next_range.end();
            } else {
                break;
            }
        }
        let name = self.interner.intern(&dotted);
        let asname = if self.eat(TokenKind::As).is_some() {
            let (as_sym, as_range) = self.parse_name_token()?;
            end = as_range.end();
            Some(as_sym)
        } else {
            None
        };
        Some(Alias {
            range: TextRange::new(start, end),
            name,
            asname,
        })
    }

    fn parse_import_from_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        let mut level = 0u32;
        loop {
            if self.eat(TokenKind::Ellipsis).is_some() {
                level = level.saturating_add(3);
            } else if self.eat(TokenKind::Dot).is_some() {
                level = level.saturating_add(1);
            } else {
                break;
            }
        }

        let module = if self.at(TokenKind::Name) {
            let (first_sym, _) = self
                .parse_name_token()
                .unwrap_or_else(|| (self.interner.intern(""), self.current_range()));
            let mut dotted = String::from(self.interner.resolve(first_sym));
            while self.eat(TokenKind::Dot).is_some() {
                if let Some((next_sym, _)) = self.parse_name_token() {
                    dotted.push('.');
                    dotted.push_str(self.interner.resolve(next_sym));
                } else {
                    break;
                }
            }
            Some(self.interner.intern(&dotted))
        } else {
            if level == 0 {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "expected module name after 'from'",
                    self.current_range(),
                );
            }
            None
        };

        self.expect(TokenKind::Import);

        let mut names = Vec::new();
        if let Some(star) = self.eat(TokenKind::Star) {
            let sym = self.interner.intern("*");
            names.push(Alias {
                range: star.range,
                name: sym,
                asname: None,
            });
        } else if self.eat(TokenKind::LParen).is_some() {
            while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                let Some(alias) = self.parse_import_as_name() else {
                    self.recover_in_delimited(TokenKind::RParen);
                    break;
                };
                names.push(alias);
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
            }
            self.expect(TokenKind::RParen);
        } else {
            while let Some(alias) = self.parse_import_as_name() {
                names.push(alias);
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
                if is_expr_list_terminator(self.current_kind()) {
                    // Trailing comma without parens is a SyntaxError in Python!
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "trailing comma not allowed without surrounding parentheses",
                        self.current_range(),
                    );
                    break;
                }
            }
        }

        let range = TextRange::new(kw.range.start(), self.prev_end());

        // Track `from __future__ import ...` flags immediately during parse (needed for `barry_as_FLUFL`
        // AND Python 3.14 parse-time unknown future feature checking!).
        if level == 0 && module.is_some_and(|m| self.interner.resolve(m) == "__future__") {
            for alias in &names {
                let feat_name = self.interner.resolve(alias.name);
                match lookup_future_feature(feat_name) {
                    FutureFeatureLookup::Known { flag, min_version } => {
                        if self.options.version < min_version {
                            if self.options.version.checks_future_import_at_parse_time() {
                                self.error(
                                    DiagnosticCode::SyntaxError,
                                    format!("future feature {feat_name} is not defined"),
                                    alias.range,
                                );
                            }
                        } else if self.in_module_header {
                            self.future_flags.insert(flag);
                        }
                    }
                    FutureFeatureLookup::BracesEasterEgg => {
                        if self.options.version.checks_future_import_at_parse_time() {
                            self.error(DiagnosticCode::SyntaxError, "not a chance", alias.range);
                        }
                    }
                    FutureFeatureLookup::Unknown => {
                        if self.options.version.checks_future_import_at_parse_time() {
                            self.error(
                                DiagnosticCode::SyntaxError,
                                format!("future feature {feat_name} is not defined"),
                                alias.range,
                            );
                        }
                    }
                }
            }
        }

        Stmt::ImportFrom(Box::new(StmtImportFrom {
            range,
            module,
            names,
            level,
        }))
    }

    fn parse_import_as_name(&mut self) -> Option<Alias> {
        let (name, start_range) = self.parse_name_token()?;
        let mut end = start_range.end();
        let asname = if self.eat(TokenKind::As).is_some() {
            let (as_sym, as_range) = self.parse_name_token()?;
            end = as_range.end();
            Some(as_sym)
        } else {
            None
        };
        Some(Alias {
            range: TextRange::new(start_range.start(), end),
            name,
            asname,
        })
    }

    /// Exact lookahead for PEP 695 `type NAME ['[' ... ']'] '='`.
    fn looks_like_type_alias(&self) -> bool {
        if !self.at_soft_keyword("type") || self.peek_kind(1) != TokenKind::Name {
            return false;
        }
        let mut idx = 2usize;
        if self.peek_kind(idx) == TokenKind::Equal {
            return true;
        }
        if self.peek_kind(idx) == TokenKind::LBracket {
            let mut depth = 0u32;
            loop {
                match self.peek_kind(idx) {
                    TokenKind::LBracket => depth += 1,
                    TokenKind::RBracket => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return self.peek_kind(idx + 1) == TokenKind::Equal;
                        }
                    }
                    TokenKind::Eof | TokenKind::Newline => return false,
                    _ => {}
                }
                idx += 1;
            }
        }
        false
    }

    fn parse_type_alias_stmt(&mut self) -> Stmt {
        let kw = self.bump();
        if !self.options.version.supports_pep695_type_params() {
            self.version_error(
                "'type' alias statement (PEP 695)",
                PythonVersion::Py312,
                kw.range,
            );
        }
        let (name_sym, name_range) = self
            .parse_name_token()
            .unwrap_or_else(|| (self.interner.intern(""), kw.range));
        let name = Expr::Name(ExprName {
            range: name_range,
            id: name_sym,
            ctx: ExprContext::Store,
        });
        let type_params = self.parse_optional_type_params();
        self.expect(TokenKind::Equal);
        // PEP 695: RHS of `type` alias is a single `expression` (NOT a tuple!).
        let value = self.parse_expression();
        let range = TextRange::new(kw.range.start(), self.prev_end());
        Stmt::TypeAlias(Box::new(StmtTypeAlias {
            range,
            name: Box::new(name),
            type_params,
            value: Box::new(value),
        }))
    }

    fn update_module_header_state(&mut self, stmt: &Stmt) {
        if !self.in_module_header {
            return;
        }
        match stmt {
            // Optional leading module docstring (ONLY plain StringLiteral — NOT JoinedStr/TemplateStr/Bytes!).
            Stmt::Expr(e) if !self.seen_docstring && matches!(*e.value, Expr::StringLiteral(_)) => {
                self.seen_docstring = true;
            }
            Stmt::ImportFrom(imp)
                if imp.level == 0
                    && imp
                        .module
                        .is_some_and(|m| self.interner.resolve(m) == "__future__") =>
            {
                // Still inside module future-import header.
            }
            _ => {
                self.in_module_header = false;
            }
        }
    }

    // ------------------------------------------------------------------
    // Compound statements
    // ------------------------------------------------------------------

    fn parse_decorated(&mut self) -> Stmt {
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

    fn parse_function_def(&mut self, decorator_list: Vec<Expr>, is_async: bool) -> Stmt {
        let start = self.current_range().start();
        self.parse_function_def_with_start(decorator_list, is_async, start)
    }

    fn parse_function_def_with_start(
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

    fn parse_class_def(&mut self, decorator_list: Vec<Expr>) -> Stmt {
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

    fn parse_if_stmt(&mut self) -> Stmt {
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

    fn parse_while_stmt(&mut self) -> Stmt {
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

    fn parse_for_stmt(&mut self, is_async: bool) -> Stmt {
        let start = self.current_range().start();
        self.parse_for_stmt_with_start(is_async, start)
    }

    fn parse_for_stmt_with_start(&mut self, is_async: bool, start: pyc_source::TextSize) -> Stmt {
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

    fn parse_with_stmt(&mut self, is_async: bool) -> Stmt {
        let start = self.current_range().start();
        self.parse_with_stmt_with_start(is_async, start)
    }

    /// Exact multi-version `with` / `async with` parser:
    /// - Python 3.0: single `with_item` only.
    /// - Python 3.1–3.8: multiple unparenthesized `with_item`s (`with (a, b):` parses as 1 Tuple item!).
    /// - Python 3.9+: parenthesized multi-item `with (a, b):` via bounded checkpoint;
    ///   CPython 3.13+ adds `TYPE_COMMENT` to parenthesized sync `with` ONLY (not `async with`).
    fn parse_with_stmt_with_start(&mut self, is_async: bool, start: pyc_source::TextSize) -> Stmt {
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

    fn parse_with_item(&mut self) -> WithItem {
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
    fn parse_single_star_target(&mut self) -> Expr {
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

    fn parse_try_stmt(&mut self) -> Stmt {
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
    fn try_parse_match_stmt(&mut self) -> Option<Stmt> {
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

    fn eat_type_comment(&mut self) -> Option<Box<str>> {
        if self.at(TokenKind::TypeComment) {
            let tok = self.bump();
            Some(self.text(tok).trim().to_owned().into_boxed_str())
        } else {
            None
        }
    }

    fn parse_suite(&mut self) -> Vec<Stmt> {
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
    fn parse_func_body_suite(&mut self, type_comment: &mut Option<Box<str>>) -> Vec<Stmt> {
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
fn is_pre39_valid_decorator(expr: &Expr) -> bool {
    match expr {
        Expr::Name(_) => true,
        Expr::Attribute(a) => is_dotted_name(&a.value),
        Expr::Call(c) => is_dotted_name(&c.func),
        _ => false,
    }
}

fn is_dotted_name(expr: &Expr) -> bool {
    match expr {
        Expr::Name(_) => true,
        Expr::Attribute(a) => is_dotted_name(&a.value),
        _ => false,
    }
}
