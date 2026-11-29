//! Complete 18-level Pratt expression engine, comprehensions, calls, subscripts, and literals.

use pyc_ast::{
    BoolOp, CmpOp, Comprehension, Expr, ExprAttribute, ExprAwait, ExprBinOp, ExprBoolLiteral,
    ExprBoolOp, ExprCall, ExprCompare, ExprComplexLiteral, ExprContext, ExprDict, ExprDictComp,
    ExprFloatLiteral, ExprGeneratorExp, ExprIfExp, ExprIntLiteral, ExprLambda, ExprList,
    ExprListComp, ExprName, ExprNamedExpr, ExprSet, ExprSetComp, ExprSlice, ExprStarred,
    ExprSubscript, ExprTuple, ExprUnaryOp, ExprYield, ExprYieldFrom, HasRange, IntValue, Keyword,
    Operator, UnaryOp,
};
use pyc_diagnostics::DiagnosticCode;
use pyc_lexer::{
    NumberParseError, TokenKind, parse_complex_literal, parse_float_literal, parse_int_literal,
};
use pyc_source::{PythonVersion, TextRange};

use crate::parser::Parser;

impl Parser<'_> {
    // ------------------------------------------------------------------
    // Level 1: Named expression (`:=`), expressions, star_expressions
    // ------------------------------------------------------------------

    /// Parses `named_expression` (`NAME ':=' expression` | `expression`).
    pub(crate) fn parse_named_expression(&mut self) -> Expr {
        if self.at(TokenKind::Name) && self.peek_kind(1) == TokenKind::ColonEqual {
            let name_tok = self.bump();
            let op_tok = self.bump();
            if !self.options.version.supports_walrus() {
                self.version_error(
                    "Assignment expression ':='",
                    PythonVersion::Py38,
                    op_tok.range,
                );
            }
            let sym = self.intern_tok(name_tok);
            let target = Expr::Name(ExprName {
                range: name_tok.range,
                id: sym,
                ctx: ExprContext::Store,
            });
            let value = self.parse_expression();
            let range = TextRange::new(name_tok.range.start(), self.prev_end());
            return Expr::NamedExpr(Box::new(ExprNamedExpr {
                range,
                target: Box::new(target),
                value: Box::new(value),
            }));
        }
        let start = self.current_range().start();
        let expr = self.parse_expression();
        // Catch invalid LHS of `:=` (e.g. `(x) := 1` or `a.b := 1`) cleanly!
        if let Some(op_tok) = self.eat(TokenKind::ColonEqual) {
            self.error(
                DiagnosticCode::SyntaxError,
                "cannot use assignment expressions with non-name target",
                expr.range().cover(op_tok.range),
            );
            let value = self.parse_expression();
            let range = TextRange::new(start, self.prev_end());
            return Expr::NamedExpr(Box::new(ExprNamedExpr {
                range,
                target: Box::new(expr),
                value: Box::new(value),
            }));
        }
        expr
    }

    /// Parses `star_expression`: `'*' bitwise_or | expression` (strict level-8 operand!).
    pub(crate) fn parse_star_expression(&mut self) -> Expr {
        if let Some(star) = self.eat(TokenKind::Star) {
            let inner = self.parse_bitwise_or();
            let range = TextRange::new(star.range.start(), self.prev_end());
            return Expr::Starred(Box::new(ExprStarred {
                range,
                value: Box::new(inner),
                ctx: ExprContext::Load,
            }));
        }
        self.parse_expression()
    }

    /// Parses `star_named_expression`: `'*' bitwise_or | named_expression`.
    pub(crate) fn parse_star_named_expression(&mut self) -> Expr {
        if let Some(star) = self.eat(TokenKind::Star) {
            let inner = self.parse_bitwise_or();
            let range = TextRange::new(star.range.start(), self.prev_end());
            return Expr::Starred(Box::new(ExprStarred {
                range,
                value: Box::new(inner),
                ctx: ExprContext::Load,
            }));
        }
        self.parse_named_expression()
    }

    /// Parses `star_expressions`: comma-separated `star_expression` -> single expr or unparenthesized `Tuple`.
    pub(crate) fn parse_star_expressions(&mut self) -> Expr {
        let start = self.current_range().start();
        let first = self.parse_star_expression();
        if self.eat(TokenKind::Comma).is_none() {
            return first;
        }
        self.last_paren_span = None;
        let mut elts = vec![first];
        while !is_expr_list_terminator(self.current_kind()) {
            elts.push(self.parse_star_expression());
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

    /// Parses `expressions`: comma-separated `expression` (NO `*` allowed).
    pub(crate) fn parse_expressions(&mut self) -> Expr {
        let start = self.current_range().start();
        let first = self.parse_expression();
        if self.eat(TokenKind::Comma).is_none() {
            return first;
        }
        self.last_paren_span = None;
        let mut elts = vec![first];
        while !is_expr_list_terminator(self.current_kind()) {
            elts.push(self.parse_expression());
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

    /// Parses `subject_expr` of `match` statement:
    /// `star_named_expression ',' [star_named_expressions] | named_expression`.
    pub(crate) fn parse_match_subject(&mut self) -> Expr {
        let start = self.current_range().start();
        if self.at(TokenKind::Star) {
            let first = self.parse_star_named_expression();
            self.expect(TokenKind::Comma);
            let mut elts = vec![first];
            while !is_expr_list_terminator(self.current_kind()) {
                elts.push(self.parse_star_named_expression());
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
            }
            let range = TextRange::new(start, self.prev_end());
            return Expr::Tuple(Box::new(ExprTuple {
                range,
                elts,
                ctx: ExprContext::Load,
                parenthesized: false,
            }));
        }
        let first = self.parse_named_expression();
        if self.eat(TokenKind::Comma).is_none() {
            return first;
        }
        let mut elts = vec![first];
        while !is_expr_list_terminator(self.current_kind()) {
            elts.push(self.parse_star_named_expression());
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

    // ------------------------------------------------------------------
    // Levels 2–7: lambda, conditional `if/else`, `or`, `and`, `not`, comparisons
    // ------------------------------------------------------------------

    /// Parses `expression`: `lambdef | disjunction ['if' disjunction 'else' expression]`.
    pub(crate) fn parse_expression(&mut self) -> Expr {
        if !self.enter_recursion(self.current_range()) {
            return Expr::Error(self.current_range());
        }
        let start = self.current_range().start();
        let result = if self.at(TokenKind::Lambda) {
            self.parse_lambda()
        } else {
            let body = self.parse_disjunction();
            if self.eat(TokenKind::If).is_some() {
                self.last_paren_span = None;
                let test = self.parse_disjunction();
                self.expect(TokenKind::Else);
                let orelse = self.parse_expression();
                let range = TextRange::new(start, self.prev_end());
                Expr::IfExp(Box::new(ExprIfExp {
                    range,
                    test: Box::new(test),
                    body: Box::new(body),
                    orelse: Box::new(orelse),
                }))
            } else {
                body
            }
        };
        self.leave_recursion();
        result
    }

    fn parse_lambda(&mut self) -> Expr {
        let lam = self.bump();
        let args = self.parse_parameters(false, TokenKind::Colon);
        self.expect(TokenKind::Colon);
        let body = self.parse_expression();
        self.last_paren_span = None;
        let range = TextRange::new(lam.range.start(), self.prev_end());
        Expr::Lambda(Box::new(ExprLambda {
            range,
            args: Box::new(args),
            body: Box::new(body),
        }))
    }

    pub(crate) fn parse_disjunction(&mut self) -> Expr {
        let start = self.current_range().start();
        let first = self.parse_conjunction();
        if !self.at(TokenKind::Or) {
            return first;
        }
        self.last_paren_span = None;
        let mut values = vec![first];
        while self.eat(TokenKind::Or).is_some() {
            values.push(self.parse_conjunction());
        }
        Expr::BoolOp(Box::new(ExprBoolOp {
            range: TextRange::new(start, self.prev_end()),
            op: BoolOp::Or,
            values,
        }))
    }

    fn parse_conjunction(&mut self) -> Expr {
        let start = self.current_range().start();
        let first = self.parse_inversion();
        if !self.at(TokenKind::And) {
            return first;
        }
        self.last_paren_span = None;
        let mut values = vec![first];
        while self.eat(TokenKind::And).is_some() {
            values.push(self.parse_inversion());
        }
        Expr::BoolOp(Box::new(ExprBoolOp {
            range: TextRange::new(start, self.prev_end()),
            op: BoolOp::And,
            values,
        }))
    }

    fn parse_inversion(&mut self) -> Expr {
        if let Some(not_tok) = self.eat(TokenKind::Not) {
            if !self.enter_recursion(not_tok.range) {
                return Expr::Error(not_tok.range);
            }
            let operand = self.parse_inversion();
            self.leave_recursion();
            self.last_paren_span = None;
            let range = TextRange::new(not_tok.range.start(), self.prev_end());
            return Expr::UnaryOp(Box::new(ExprUnaryOp {
                range,
                op: UnaryOp::Not,
                operand: Box::new(operand),
            }));
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Expr {
        let start = self.current_range().start();
        let left = self.parse_bitwise_or();
        let Some(first_op) = self.eat_cmp_op() else {
            return left;
        };
        self.last_paren_span = None;
        let mut ops = vec![first_op];
        let mut comparators = vec![self.parse_bitwise_or()];

        while let Some(op) = self.eat_cmp_op() {
            ops.push(op);
            comparators.push(self.parse_bitwise_or());
        }

        Expr::Compare(Box::new(ExprCompare {
            range: TextRange::new(start, self.prev_end()),
            left: Box::new(left),
            ops,
            comparators,
        }))
    }

    fn eat_cmp_op(&mut self) -> Option<CmpOp> {
        match self.current_kind() {
            TokenKind::EqEqual => {
                self.bump();
                Some(CmpOp::Eq)
            }
            TokenKind::NotEqual => {
                let tok = self.bump();
                if self.future_flags.barry_as_flufl() {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "with Barry as BDFL, use '<>' instead of '!='",
                        tok.range,
                    );
                }
                Some(CmpOp::NotEq)
            }
            TokenKind::LtGt => {
                let tok = self.bump();
                if !self.future_flags.barry_as_flufl() {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "invalid syntax (use '!=' instead of '<>')",
                        tok.range,
                    );
                } else if !self.options.version.supports_barry_as_flufl() {
                    self.version_error(
                        "'barry_as_FLUFL' '<>' operator",
                        PythonVersion::Py31,
                        tok.range,
                    );
                }
                Some(CmpOp::NotEq)
            }
            TokenKind::Less => {
                self.bump();
                Some(CmpOp::Lt)
            }
            TokenKind::LessEqual => {
                self.bump();
                Some(CmpOp::LtE)
            }
            TokenKind::Greater => {
                self.bump();
                Some(CmpOp::Gt)
            }
            TokenKind::GreaterEqual => {
                self.bump();
                Some(CmpOp::GtE)
            }
            TokenKind::In => {
                self.bump();
                Some(CmpOp::In)
            }
            TokenKind::Not if self.peek_kind(1) == TokenKind::In => {
                self.bump();
                self.bump();
                Some(CmpOp::NotIn)
            }
            TokenKind::Is => {
                self.bump();
                if self.eat(TokenKind::Not).is_some() {
                    Some(CmpOp::IsNot)
                } else {
                    Some(CmpOp::Is)
                }
            }
            _ => None,
        }
    }

    // ------------------------------------------------------------------
    // Levels 8–16: Pratt loop (`|`..`**`), unary `+ - ~`, `await primary`
    // ------------------------------------------------------------------

    /// Parses `bitwise_or` (level 8) and all higher-precedence binary/unary/power/await operators.
    pub(crate) fn parse_bitwise_or(&mut self) -> Expr {
        self.parse_pratt_bp(8)
    }

    fn parse_pratt_bp(&mut self, min_bp: u8) -> Expr {
        let start = self.current_range().start();
        let mut lhs = self.parse_factor();

        while let Some((op, l_bp, r_bp)) = infix_binding_power(self.current_kind()) {
            if l_bp < min_bp {
                break;
            }
            let op_tok = self.bump();
            if op == Operator::MatMult && !self.options.version.supports_matmul() {
                self.version_error(
                    "Matrix multiplication operator '@' (PEP 465)",
                    PythonVersion::Py35,
                    op_tok.range,
                );
            }
            self.last_paren_span = None;
            let rhs = self.parse_pratt_bp(r_bp);
            let range = TextRange::new(start, self.prev_end());
            lhs = Expr::BinOp(Box::new(ExprBinOp {
                range,
                left: Box::new(lhs),
                op,
                right: Box::new(rhs),
            }));
        }

        lhs
    }

    /// Level 14 (`+x`, `-x`, `~x`) & Level 15 (`**` right-associative with RHS at level 14!).
    fn parse_factor(&mut self) -> Expr {
        let start = self.current_range().start();
        let unary_op = match self.current_kind() {
            TokenKind::Plus => Some(UnaryOp::UAdd),
            TokenKind::Minus => Some(UnaryOp::USub),
            TokenKind::Tilde => Some(UnaryOp::Invert),
            _ => None,
        };
        if let Some(op) = unary_op {
            let op_tok = self.bump();
            if !self.enter_recursion(op_tok.range) {
                return Expr::Error(op_tok.range);
            }
            let operand = self.parse_factor();
            self.leave_recursion();
            self.last_paren_span = None;
            let range = TextRange::new(op_tok.range.start(), self.prev_end());
            return Expr::UnaryOp(Box::new(ExprUnaryOp {
                range,
                op,
                operand: Box::new(operand),
            }));
        }

        let base = self.parse_await_primary();
        if self.eat(TokenKind::DoubleStar).is_some() {
            if !self.enter_recursion(base.range()) {
                return base;
            }
            let exp = self.parse_factor();
            self.leave_recursion();
            self.last_paren_span = None;
            let range = TextRange::new(start, self.prev_end());
            return Expr::BinOp(Box::new(ExprBinOp {
                range,
                left: Box::new(base),
                op: Operator::Pow,
                right: Box::new(exp),
            }));
        }
        base
    }

    /// Level 16: `await primary` (tighter than `**`, verified: `await x ** 2 == (await x) ** 2`).
    fn parse_await_primary(&mut self) -> Expr {
        if let Some(await_tok) = self.eat(TokenKind::Await) {
            if !self.options.version.supports_async_await() {
                self.version_error(
                    "'await' expression (PEP 492)",
                    PythonVersion::Py35,
                    await_tok.range,
                );
            }
            let value = self.parse_primary();
            self.last_paren_span = None;
            let range = TextRange::new(await_tok.range.start(), self.prev_end());
            return Expr::Await(Box::new(ExprAwait {
                range,
                value: Box::new(value),
            }));
        }
        self.parse_primary()
    }

    // ------------------------------------------------------------------
    // Level 17: Postfix `.attr`, `(args)`, `[slices]`
    // ------------------------------------------------------------------

    pub(crate) fn parse_primary(&mut self) -> Expr {
        let start = self.current_range().start();
        let mut expr = self.parse_atom();
        loop {
            match self.current_kind() {
                TokenKind::Dot => {
                    self.last_paren_span = None;
                    self.bump();
                    if let Some((attr, attr_range)) = self.parse_name_token() {
                        let range = TextRange::new(start, attr_range.end());
                        expr = Expr::Attribute(Box::new(ExprAttribute {
                            range,
                            value: Box::new(expr),
                            attr,
                            ctx: ExprContext::Load,
                        }));
                    } else {
                        break;
                    }
                }
                TokenKind::LParen => {
                    self.last_paren_span = None;
                    expr = self.parse_call_postfix(start, expr);
                }
                TokenKind::LBracket => {
                    self.last_paren_span = None;
                    expr = self.parse_subscript_postfix(start, expr);
                }
                _ => break,
            }
        }
        expr
    }

    fn parse_call_postfix(&mut self, start: pyc_source::TextSize, func: Expr) -> Expr {
        let lparen = self.bump();
        let (args, keywords) = self.parse_call_arguments(lparen.range);
        let rparen = self.expect(TokenKind::RParen);
        let end = rparen
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        let range = TextRange::new(start, end);
        Expr::Call(Box::new(ExprCall {
            range,
            func: Box::new(func),
            args,
            keywords,
        }))
    }

    /// Parses call or class-header arguments inside `(...)`.
    pub(crate) fn parse_call_arguments(
        &mut self,
        lparen_range: TextRange,
    ) -> (Vec<Expr>, Vec<Keyword>) {
        let mut args = Vec::new();
        let mut keywords = Vec::new();
        let mut seen_keyword = false;
        let mut seen_double_star = false;
        let mut seen_star_count = 0usize;
        let mut seen_dstar_count = 0usize;

        while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            if let Some(dstar) = self.eat(TokenKind::DoubleStar) {
                seen_double_star = true;
                seen_dstar_count += 1;
                if seen_dstar_count > 1 && !self.options.version.supports_pep448_unpacking() {
                    self.version_error(
                        "Multiple ** unpackings in call (PEP 448)",
                        PythonVersion::Py35,
                        dstar.range,
                    );
                }
                let value = self.parse_expression();
                let range = TextRange::new(dstar.range.start(), self.prev_end());
                keywords.push(Keyword {
                    range,
                    arg: None,
                    value,
                });
            } else if let Some(star) = self.eat(TokenKind::Star) {
                seen_star_count += 1;
                if seen_double_star {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "iterable argument unpacking follows keyword argument unpacking",
                        star.range,
                    );
                }
                if (seen_star_count > 1 || seen_keyword)
                    && !self.options.version.supports_pep448_unpacking()
                {
                    self.version_error(
                        "Generalized * unpacking in call (PEP 448)",
                        PythonVersion::Py35,
                        star.range,
                    );
                }
                // `starred_expression` in calls takes full `expression` (level 2)!
                let inner = self.parse_expression();
                let range = TextRange::new(star.range.start(), self.prev_end());
                args.push(Expr::Starred(Box::new(ExprStarred {
                    range,
                    value: Box::new(inner),
                    ctx: ExprContext::Load,
                })));
            } else if self.at(TokenKind::Name) && self.peek_kind(1) == TokenKind::Equal {
                let name_tok = self.bump();
                let name = self.intern_tok(name_tok);
                self.bump(); // '='
                let value = self.parse_expression();
                let range = TextRange::new(name_tok.range.start(), self.prev_end());
                if self.options.validation == pyc_source::ValidationLevel::CompileStrict
                    && keywords.iter().any(|k| k.arg == Some(name))
                {
                    let s = self.interner.resolve(name).to_owned();
                    self.error(
                        DiagnosticCode::SyntaxError,
                        format!("keyword argument repeated: {s}"),
                        range,
                    );
                }
                seen_keyword = true;
                keywords.push(Keyword {
                    range,
                    arg: Some(name),
                    value,
                });
            } else {
                let expr = self.parse_named_expression();
                // Check for unparenthesized generator expression: `f(x for x in y)`
                if self.at_comprehension_start() {
                    let generators = self.parse_comprehension_clauses();
                    let is_sole =
                        args.is_empty() && keywords.is_empty() && self.at(TokenKind::RParen);
                    if !is_sole {
                        self.error(
                            DiagnosticCode::SyntaxError,
                            "Generator expression must be parenthesized",
                            expr.range(),
                        );
                    }
                    let gen_range = if is_sole {
                        // CPython sets sole call-arg GeneratorExp span to the enclosing `(...)`!
                        TextRange::new(lparen_range.start(), self.current_range().end())
                    } else {
                        TextRange::new(expr.range().start(), self.prev_end())
                    };
                    args.push(Expr::GeneratorExp(Box::new(ExprGeneratorExp {
                        range: gen_range,
                        elt: Box::new(expr),
                        generators,
                    })));
                } else {
                    if seen_keyword || seen_double_star {
                        self.error(
                            DiagnosticCode::SyntaxError,
                            "positional argument follows keyword argument",
                            expr.range(),
                        );
                    }
                    args.push(expr);
                }
            }

            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }

        (args, keywords)
    }

    fn parse_subscript_postfix(&mut self, start: pyc_source::TextSize, value: Expr) -> Expr {
        let lbracket = self.bump();
        let slice = self.parse_slices();
        let rbracket = self.expect(TokenKind::RBracket);
        let end = rbracket
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        let range = TextRange::new(start, end);
        let _ = lbracket;
        Expr::Subscript(Box::new(ExprSubscript {
            range,
            value: Box::new(value),
            slice: Box::new(slice),
            ctx: ExprContext::Load,
        }))
    }

    fn parse_slices(&mut self) -> Expr {
        if self.at(TokenKind::RBracket) {
            let r = self.current_range();
            self.error(
                DiagnosticCode::SyntaxError,
                "invalid syntax (empty subscript)",
                r,
            );
            return Expr::Error(r);
        }

        let start = self.current_range().start();
        let first = self.parse_slice_or_starred();
        if self.eat(TokenKind::Comma).is_none() {
            // PEP 646 (3.11+): single starred slice `a[*b]` wraps in a 1-element Tuple!
            if matches!(first, Expr::Starred(_)) {
                let r = first.range();
                return Expr::Tuple(Box::new(ExprTuple {
                    range: r,
                    elts: vec![first],
                    ctx: ExprContext::Load,
                    parenthesized: false,
                }));
            }
            return first;
        }

        let mut elts = vec![first];
        while !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
            elts.push(self.parse_slice_or_starred());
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

    fn parse_slice_or_starred(&mut self) -> Expr {
        // PEP 646 (3.11+): `*expression` inside subscript slices (full level-2 `expression`!).
        if let Some(star) = self.eat(TokenKind::Star) {
            if !self.options.version.supports_starred_slices() {
                self.version_error(
                    "Starred expression in subscript (PEP 646)",
                    PythonVersion::Py311,
                    star.range,
                );
            }
            let inner = self.parse_expression();
            let range = TextRange::new(star.range.start(), self.prev_end());
            return Expr::Starred(Box::new(ExprStarred {
                range,
                value: Box::new(inner),
                ctx: ExprContext::Load,
            }));
        }

        let start = self.current_range().start();
        if self.at(TokenKind::Colon) {
            return self.parse_slice_after_lower(start, None);
        }

        // Python 3.10+ (bpo-40693) permits walrus `:=` in subscript slices!
        let expr = self.parse_named_expression();
        if matches!(expr, Expr::NamedExpr(_))
            && !self
                .options
                .version
                .supports_walrus_in_subscripts_and_sets()
            && self.options.version.supports_walrus()
        {
            self.version_error(
                "Assignment expression ':=' in subscript",
                PythonVersion::Py310,
                expr.range(),
            );
        }

        if self.at(TokenKind::Colon) {
            self.parse_slice_after_lower(start, Some(Box::new(expr)))
        } else {
            expr
        }
    }

    fn parse_slice_after_lower(
        &mut self,
        start: pyc_source::TextSize,
        lower: Option<Box<Expr>>,
    ) -> Expr {
        self.bump(); // first ':'
        let upper = if !matches!(
            self.current_kind(),
            TokenKind::Colon | TokenKind::Comma | TokenKind::RBracket | TokenKind::Eof
        ) {
            Some(Box::new(self.parse_expression()))
        } else {
            None
        };
        let step = if self.eat(TokenKind::Colon).is_some() {
            if !matches!(
                self.current_kind(),
                TokenKind::Comma | TokenKind::RBracket | TokenKind::Eof
            ) {
                Some(Box::new(self.parse_expression()))
            } else {
                None
            }
        } else {
            None
        };
        let range = TextRange::new(start, self.prev_end());
        Expr::Slice(Box::new(ExprSlice {
            range,
            lower,
            upper,
            step,
        }))
    }

    // ------------------------------------------------------------------
    // Level 18: Atoms & containers
    // ------------------------------------------------------------------

    fn parse_atom(&mut self) -> Expr {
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

    fn parse_paren_expr(&mut self) -> Expr {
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

    fn parse_list_or_comp(&mut self) -> Expr {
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

    fn parse_dict_or_set(&mut self) -> Expr {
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

    fn finish_dict(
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

    fn finish_set(&mut self, lbrace_range: TextRange, first: Expr) -> Expr {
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

    fn parse_star_target_atom(&mut self) -> Expr {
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
fn infix_binding_power(kind: TokenKind) -> Option<(Operator, u8, u8)> {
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
