//! Atom literals, containers, `yield`, comprehensions, for-targets, and Pratt operator tables.

#[allow(unused_imports)]
use super::*;

impl Parser<'_> {
    pub(super) fn parse_atom(&mut self) -> Expr {
        self.last_paren_span = None;
        let tok = self.current();
        match tok.kind {
            TokenKind::Name => {
                self.bump();
                let id = self.intern_tok(tok);
                Expr::Name(ExprName {
                    range: tok.range,
                    id,
                    ctx: ExprContext::Load,
                })
            }
            TokenKind::True => {
                self.bump();
                Expr::BoolLiteral(ExprBoolLiteral {
                    range: tok.range,
                    value: true,
                })
            }
            TokenKind::False => {
                self.bump();
                Expr::BoolLiteral(ExprBoolLiteral {
                    range: tok.range,
                    value: false,
                })
            }
            TokenKind::None => {
                self.bump();
                Expr::NoneLiteral(tok.range)
            }
            TokenKind::Ellipsis => {
                self.bump();
                Expr::EllipsisLiteral(tok.range)
            }
            TokenKind::Int => {
                self.bump();
                let value = match parse_int_literal(self.text(tok), self.options.int_max_str_digits)
                {
                    Ok(v) => v,
                    Err(err) => {
                        self.report_number_error(err, tok.range);
                        IntValue::ZERO
                    }
                };
                Expr::IntLiteral(Box::new(ExprIntLiteral {
                    range: tok.range,
                    value,
                }))
            }
            TokenKind::Float => {
                self.bump();
                let value = parse_float_literal(self.text(tok)).unwrap_or(0.0);
                Expr::FloatLiteral(ExprFloatLiteral {
                    range: tok.range,
                    value,
                })
            }
            TokenKind::Complex => {
                self.bump();
                let imag = parse_complex_literal(self.text(tok)).unwrap_or(0.0);
                Expr::ComplexLiteral(ExprComplexLiteral {
                    range: tok.range,
                    imag,
                })
            }
            TokenKind::String
            | TokenKind::Bytes
            | TokenKind::FStringStart
            | TokenKind::TStringStart => self.parse_strings_or_bytes(),
            TokenKind::LParen => self.parse_paren_expr(),
            TokenKind::LBracket => self.parse_list_or_comp(),
            TokenKind::LBrace => self.parse_dict_or_set(),
            _ => {
                self.error(
                    DiagnosticCode::SyntaxError,
                    format!("unexpected token {:?}", tok.kind),
                    tok.range,
                );
                Expr::Error(tok.range)
            }
        }
    }

    pub(super) fn parse_paren_expr(&mut self) -> Expr {
        let lparen = self.bump();
        if let Some(rparen) = self.eat(TokenKind::RParen) {
            return Expr::Tuple(Box::new(ExprTuple {
                range: lparen.range.cover(rparen.range),
                elts: Vec::new(),
                ctx: ExprContext::Load,
                parenthesized: true,
            }));
        }

        // `(yield ...)`
        if self.at(TokenKind::Yield) {
            let y = self.parse_yield_expr();
            let rparen = self.expect(TokenKind::RParen);
            let outer_end = rparen
                .map(|t| t.range.end())
                .unwrap_or_else(|| self.prev_end());
            self.last_paren_span = Some(TextRange::new(lparen.range.start(), outer_end));
            return y;
        }

        let first = self.parse_star_named_expression();

        // Generator expression: `(elt for ...)`
        if self.at_comprehension_start() {
            if matches!(first, Expr::Starred(_)) {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "iterable unpacking cannot be used in comprehension",
                    first.range(),
                );
            }
            let generators = self.parse_comprehension_clauses();
            let rparen = self.expect(TokenKind::RParen);
            let end = rparen
                .map(|t| t.range.end())
                .unwrap_or_else(|| self.prev_end());
            return Expr::GeneratorExp(Box::new(ExprGeneratorExp {
                range: TextRange::new(lparen.range.start(), end),
                elt: Box::new(first),
                generators,
            }));
        }

        // Tuple: `(a, ...)`
        if self.eat(TokenKind::Comma).is_some() {
            let mut elts = vec![first];
            while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                elts.push(self.parse_star_named_expression());
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
            }
            let rparen = self.expect(TokenKind::RParen);
            let end = rparen
                .map(|t| t.range.end())
                .unwrap_or_else(|| self.prev_end());
            return Expr::Tuple(Box::new(ExprTuple {
                range: TextRange::new(lparen.range.start(), end),
                elts,
                ctx: ExprContext::Load,
                parenthesized: true,
            }));
        }

        // Single parenthesized expression `(x)` (cannot be `(*a)`!)
        if matches!(first, Expr::Starred(_)) {
            self.error(
                DiagnosticCode::SyntaxError,
                "cannot use starred expression here",
                first.range(),
            );
        }
        let rparen = self.expect(TokenKind::RParen);
        let outer_end = rparen
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        self.last_paren_span = Some(TextRange::new(lparen.range.start(), outer_end));
        first
    }

    pub(super) fn parse_list_or_comp(&mut self) -> Expr {
        let lbrack = self.bump();
        if let Some(rbrack) = self.eat(TokenKind::RBracket) {
            return Expr::List(Box::new(ExprList {
                range: lbrack.range.cover(rbrack.range),
                elts: Vec::new(),
                ctx: ExprContext::Load,
            }));
        }

        let first = self.parse_star_named_expression();
        if self.at_comprehension_start() {
            if matches!(first, Expr::Starred(_)) {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "iterable unpacking cannot be used in comprehension",
                    first.range(),
                );
            }
            let generators = self.parse_comprehension_clauses();
            let rbrack = self.expect(TokenKind::RBracket);
            let end = rbrack
                .map(|t| t.range.end())
                .unwrap_or_else(|| self.prev_end());
            return Expr::ListComp(Box::new(ExprListComp {
                range: TextRange::new(lbrack.range.start(), end),
                elt: Box::new(first),
                generators,
            }));
        }

        let mut elts = vec![first];
        while self.eat(TokenKind::Comma).is_some() {
            if self.at(TokenKind::RBracket) || self.at(TokenKind::Eof) {
                break;
            }
            elts.push(self.parse_star_named_expression());
        }
        let rbrack = self.expect(TokenKind::RBracket);
        let end = rbrack
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        Expr::List(Box::new(ExprList {
            range: TextRange::new(lbrack.range.start(), end),
            elts,
            ctx: ExprContext::Load,
        }))
    }

    pub(super) fn parse_dict_or_set(&mut self) -> Expr {
        let lbrace = self.bump();
        if let Some(rbrace) = self.eat(TokenKind::RBrace) {
            return Expr::Dict(Box::new(ExprDict {
                range: lbrace.range.cover(rbrace.range),
                keys: Vec::new(),
                values: Vec::new(),
            }));
        }

        // Starts with `**bitwise_or` -> definitely a Dict!
        if let Some(dstar) = self.eat(TokenKind::DoubleStar) {
            if !self.options.version.supports_pep448_unpacking() {
                self.version_error(
                    "Dictionary unpacking '**' in dict display (PEP 448)",
                    PythonVersion::Py35,
                    dstar.range,
                );
            }
            // `double_starred_kvpair` takes `bitwise_or` (level 8)!
            let first_val = self.parse_bitwise_or();
            return self.finish_dict(lbrace.range, None, first_val);
        }

        // Starts with `*bitwise_or` -> definitely a Set!
        if let Some(star) = self.eat(TokenKind::Star) {
            if !self.options.version.supports_pep448_unpacking() {
                self.version_error(
                    "Iterable unpacking '*' in set display (PEP 448)",
                    PythonVersion::Py35,
                    star.range,
                );
            }
            let inner = self.parse_bitwise_or();
            let first = Expr::Starred(Box::new(ExprStarred {
                range: TextRange::new(star.range.start(), inner.range().end()),
                value: Box::new(inner),
                ctx: ExprContext::Load,
            }));
            return self.finish_set(lbrace.range, first);
        }

        let first = self.parse_named_expression();

        // Dict or DictComp (`key : value`)
        if self.eat(TokenKind::Colon).is_some() {
            if matches!(first, Expr::NamedExpr(_)) {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "invalid syntax (unparenthesized assignment expression as dict key)",
                    first.range(),
                );
            }
            let val = self.parse_expression();
            if self.at_comprehension_start() {
                let generators = self.parse_comprehension_clauses();
                let rbrace = self.expect(TokenKind::RBrace);
                let end = rbrace
                    .map(|t| t.range.end())
                    .unwrap_or_else(|| self.prev_end());
                return Expr::DictComp(Box::new(ExprDictComp {
                    range: TextRange::new(lbrace.range.start(), end),
                    key: Box::new(first),
                    value: Box::new(val),
                    generators,
                }));
            }
            return self.finish_dict(lbrace.range, Some(first), val);
        }

        // Set or SetComp!
        if matches!(first, Expr::NamedExpr(_))
            && !self
                .options
                .version
                .supports_walrus_in_subscripts_and_sets()
            && self.options.version.supports_walrus()
        {
            self.version_error(
                "Assignment expression ':=' in set literal/comprehension",
                PythonVersion::Py310,
                first.range(),
            );
        }

        if self.at_comprehension_start() {
            let generators = self.parse_comprehension_clauses();
            let rbrace = self.expect(TokenKind::RBrace);
            let end = rbrace
                .map(|t| t.range.end())
                .unwrap_or_else(|| self.prev_end());
            return Expr::SetComp(Box::new(ExprSetComp {
                range: TextRange::new(lbrace.range.start(), end),
                elt: Box::new(first),
                generators,
            }));
        }

        self.finish_set(lbrace.range, first)
    }

    pub(super) fn finish_dict(
        &mut self,
        lbrace_range: TextRange,
        first_key: Option<Expr>,
        first_val: Expr,
    ) -> Expr {
        let mut keys = vec![first_key];
        let mut values = vec![first_val];

        while self.eat(TokenKind::Comma).is_some() {
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            if let Some(dstar) = self.eat(TokenKind::DoubleStar) {
                if !self.options.version.supports_pep448_unpacking() {
                    self.version_error(
                        "Dictionary unpacking '**' in dict display (PEP 448)",
                        PythonVersion::Py35,
                        dstar.range,
                    );
                }
                keys.push(None);
                values.push(self.parse_bitwise_or());
            } else {
                let k = self.parse_expression();
                self.expect(TokenKind::Colon);
                let v = self.parse_expression();
                keys.push(Some(k));
                values.push(v);
            }
        }

        let rbrace = self.expect(TokenKind::RBrace);
        let end = rbrace
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        Expr::Dict(Box::new(ExprDict {
            range: TextRange::new(lbrace_range.start(), end),
            keys,
            values,
        }))
    }

    pub(super) fn finish_set(&mut self, lbrace_range: TextRange, first: Expr) -> Expr {
        let mut elts = vec![first];
        while self.eat(TokenKind::Comma).is_some() {
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            let item = self.parse_star_named_expression();
            if matches!(item, Expr::NamedExpr(_))
                && !self
                    .options
                    .version
                    .supports_walrus_in_subscripts_and_sets()
                && self.options.version.supports_walrus()
            {
                self.version_error(
                    "Assignment expression ':=' in set literal",
                    PythonVersion::Py310,
                    item.range(),
                );
            }
            elts.push(item);
        }
        let rbrace = self.expect(TokenKind::RBrace);
        let end = rbrace
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        Expr::Set(Box::new(ExprSet {
            range: TextRange::new(lbrace_range.start(), end),
            elts,
        }))
    }

    // ------------------------------------------------------------------
    // Yield & Comprehensions
    // ------------------------------------------------------------------

    pub(crate) fn parse_yield_expr(&mut self) -> Expr {
        let yield_tok = self.bump();
        if let Some(from_tok) = self.eat(TokenKind::From) {
            if !self.options.version.supports_yield_from() {
                self.version_error(
                    "'yield from' expression (PEP 380)",
                    PythonVersion::Py33,
                    yield_tok.range.cover(from_tok.range),
                );
            }
            let value = self.parse_expression();
            let range = TextRange::new(yield_tok.range.start(), self.prev_end());
            return Expr::YieldFrom(Box::new(ExprYieldFrom {
                range,
                value: Box::new(value),
            }));
        }

        if is_expr_list_terminator(self.current_kind()) || self.at(TokenKind::Equal) {
            return Expr::Yield(Box::new(ExprYield {
                range: yield_tok.range,
                value: None,
            }));
        }

        let value = self.parse_star_expressions();
        if !self.options.version.supports_unpacking_in_return_yield()
            && contains_top_level_starred(&value)
        {
            self.version_error(
                "Iterable unpacking in 'yield'",
                PythonVersion::Py38,
                value.range(),
            );
        }
        let range = TextRange::new(yield_tok.range.start(), self.prev_end());
        Expr::Yield(Box::new(ExprYield {
            range,
            value: Some(Box::new(value)),
        }))
    }

    #[inline]
    pub(crate) fn at_comprehension_start(&self) -> bool {
        self.at(TokenKind::For)
            || (self.at(TokenKind::Async) && self.peek_kind(1) == TokenKind::For)
    }

    pub(crate) fn parse_comprehension_clauses(&mut self) -> Vec<Comprehension> {
        let mut clauses = Vec::new();
        while self.at_comprehension_start() {
            let is_async = if let Some(async_tok) = self.eat(TokenKind::Async) {
                if !self.options.version.supports_async_comprehensions() {
                    self.version_error(
                        "Asynchronous comprehensions (PEP 530)",
                        PythonVersion::Py36,
                        async_tok.range,
                    );
                }
                true
            } else {
                false
            };
            self.expect(TokenKind::For);
            let mut target = self.parse_for_targets();
            self.set_expr_context(&mut target, ExprContext::Store);
            self.expect(TokenKind::In);
            let iter = self.parse_disjunction();
            let mut ifs = Vec::new();
            while self.eat(TokenKind::If).is_some() {
                ifs.push(self.parse_disjunction());
            }
            clauses.push(Comprehension {
                target,
                iter,
                ifs,
                is_async,
            });
        }
        clauses
    }

    /// Parses `star_targets` of a `for` loop or comprehension (`for target in ...`):
    /// stops BEFORE `in`, using `bitwise_or` (level 8) elements (so `in` is never swallowed!).
    pub(crate) fn parse_for_targets(&mut self) -> Expr {
        let start = self.current_range().start();
        let first = self.parse_star_target_atom();
        if self.eat(TokenKind::Comma).is_none() {
            return first;
        }
        let mut elts = vec![first];
        while !matches!(
            self.current_kind(),
            TokenKind::In | TokenKind::Colon | TokenKind::Newline | TokenKind::Eof
        ) {
            elts.push(self.parse_star_target_atom());
            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }
        let range = TextRange::new(start, self.prev_end());
        Expr::Tuple(Box::new(ExprTuple {
            range,
            elts,
            ctx: ExprContext::Load,
            parenthesized: false,
        }))
    }

    pub(super) fn parse_star_target_atom(&mut self) -> Expr {
        if let Some(star) = self.eat(TokenKind::Star) {
            let inner = self.parse_bitwise_or();
            let range = TextRange::new(star.range.start(), self.prev_end());
            return Expr::Starred(Box::new(ExprStarred {
                range,
                value: Box::new(inner),
                ctx: ExprContext::Load,
            }));
        }
        self.parse_bitwise_or()
    }

    pub(crate) fn report_number_error(&mut self, err: NumberParseError, range: TextRange) {
        match err {
            NumberParseError::ExceedsMaxDigits { digits, limit } => {
                self.error(
                    DiagnosticCode::SyntaxError,
                    format!(
                        "Exceeds the limit ({limit} digits) for integer string conversion ({digits} digits)"
                    ),
                    range,
                );
            }
            NumberParseError::InvalidLiteral => {
                self.error(DiagnosticCode::LexError, "invalid numeric literal", range);
            }
        }
    }
}

#[inline]
pub(super) fn infix_binding_power(kind: TokenKind) -> Option<(Operator, u8, u8)> {
    // Left-associative binary operators: (op, left_bp, right_bp = left_bp + 1)
    // Levels 8..=13 (level 14 = unary, level 15 = `**` handled in parse_factor).
    match kind {
        TokenKind::BitOr => Some((Operator::BitOr, 8, 9)),
        TokenKind::BitXor => Some((Operator::BitXor, 9, 10)),
        TokenKind::BitAnd => Some((Operator::BitAnd, 10, 11)),
        TokenKind::LShift => Some((Operator::LShift, 11, 12)),
        TokenKind::RShift => Some((Operator::RShift, 11, 12)),
        TokenKind::Plus => Some((Operator::Add, 12, 13)),
        TokenKind::Minus => Some((Operator::Sub, 12, 13)),
        TokenKind::Star => Some((Operator::Mult, 13, 14)),
        TokenKind::Slash => Some((Operator::Div, 13, 14)),
        TokenKind::DoubleSlash => Some((Operator::FloorDiv, 13, 14)),
        TokenKind::Percent => Some((Operator::Mod, 13, 14)),
        TokenKind::At => Some((Operator::MatMult, 13, 14)),
        _ => None,
    }
}

#[inline]
pub(crate) fn is_expr_list_terminator(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Newline
            | TokenKind::Semi
            | TokenKind::Colon
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::RBrace
            | TokenKind::Equal
            | TokenKind::As
            | TokenKind::In
            | TokenKind::If
            | TokenKind::Else
            | TokenKind::For
            | TokenKind::Exclamation
            | TokenKind::TypeComment
            | TokenKind::Dedent
            | TokenKind::Eof
    ) || kind.is_augassign()
}

pub(crate) fn contains_top_level_starred(expr: &Expr) -> bool {
    match expr {
        Expr::Starred(_) => true,
        Expr::Tuple(t) if !t.parenthesized => t.elts.iter().any(|e| matches!(e, Expr::Starred(_))),
        _ => false,
    }
}
