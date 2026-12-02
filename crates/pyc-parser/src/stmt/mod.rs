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

mod compound;

#[allow(unused_imports)]
use compound::*;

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
}
