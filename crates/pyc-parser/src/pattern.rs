//! PEP 634 structural pattern matching parser (Python 3.10+).

use pyc_ast::{
    Expr, ExprAttribute, ExprBinOp, ExprComplexLiteral, ExprContext, ExprFloatLiteral,
    ExprIntLiteral, ExprName, ExprUnaryOp, HasRange, Operator, Pattern, PatternMatchAs,
    PatternMatchClass, PatternMatchMapping, PatternMatchOr, PatternMatchSequence,
    PatternMatchSingleton, PatternMatchStar, PatternMatchValue, Singleton, UnaryOp,
};
use pyc_diagnostics::DiagnosticCode;
use pyc_lexer::{TokenKind, parse_complex_literal, parse_float_literal, parse_int_literal};
use pyc_source::{SymbolId, TextRange};

use crate::parser::Parser;

impl Parser<'_> {
    /// Entry point for `case <patterns> [if guard]:` (`open_sequence_pattern` or `pattern`).
    pub(crate) fn parse_patterns(&mut self) -> Pattern {
        let start = self.current_range().start();
        let first = self.parse_maybe_star_pattern();
        if self.eat(TokenKind::Comma).is_none() {
            if let Pattern::MatchStar(ref ms) = first {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "starred pattern cannot be used outside a sequence pattern",
                    ms.range,
                );
            }
            return first;
        }

        let mut patterns = vec![first];
        let mut star_count = usize::from(matches!(patterns[0], Pattern::MatchStar(_)));
        while !matches!(
            self.current_kind(),
            TokenKind::Colon | TokenKind::If | TokenKind::Newline | TokenKind::Eof
        ) {
            let pat = self.parse_maybe_star_pattern();
            if matches!(pat, Pattern::MatchStar(_)) {
                star_count += 1;
            }
            patterns.push(pat);
            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }
        let range = TextRange::new(start, self.prev_end());
        if star_count > 1 {
            self.error(
                DiagnosticCode::SyntaxError,
                "multiple starred names in sequence pattern",
                range,
            );
        }
        Pattern::MatchSequence(Box::new(PatternMatchSequence { range, patterns }))
    }

    pub(crate) fn parse_pattern(&mut self) -> Pattern {
        let start = self.current_range().start();
        if !self.enter_recursion(self.current_range()) {
            return Pattern::MatchAs(Box::new(PatternMatchAs {
                range: self.current_range(),
                pattern: None,
                name: None,
            }));
        }
        let pat = self.parse_or_pattern();
        let result = if self.eat(TokenKind::As).is_some() {
            // `pattern as target` — target cannot be `_`!
            if self.at_soft_keyword("_") {
                let u = self.bump();
                self.error(
                    DiagnosticCode::SyntaxError,
                    "cannot use '_' as a target",
                    u.range,
                );
                Pattern::MatchAs(Box::new(PatternMatchAs {
                    range: TextRange::new(start, u.range.end()),
                    pattern: Some(Box::new(pat)),
                    name: None,
                }))
            } else if let Some((name, name_range)) = self.parse_name_token() {
                Pattern::MatchAs(Box::new(PatternMatchAs {
                    range: TextRange::new(start, name_range.end()),
                    pattern: Some(Box::new(pat)),
                    name: Some(name),
                }))
            } else {
                pat
            }
        } else {
            pat
        };
        self.leave_recursion();
        result
    }

    fn parse_or_pattern(&mut self) -> Pattern {
        let start = self.current_range().start();
        let first = self.parse_closed_pattern();
        if !self.at(TokenKind::BitOr) {
            return first;
        }
        let mut patterns = vec![first];
        while self.eat(TokenKind::BitOr).is_some() {
            patterns.push(self.parse_closed_pattern());
        }
        let end = patterns
            .last()
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or(start);
        Pattern::MatchOr(Box::new(PatternMatchOr {
            range: TextRange::new(start, end),
            patterns,
        }))
    }

    fn parse_maybe_star_pattern(&mut self) -> Pattern {
        if let Some(star) = self.eat(TokenKind::Star) {
            if self.at_soft_keyword("_") {
                let u = self.bump();
                return Pattern::MatchStar(PatternMatchStar {
                    range: TextRange::new(star.range.start(), u.range.end()),
                    name: None,
                });
            }
            if let Some((name, name_range)) = self.parse_name_token() {
                return Pattern::MatchStar(PatternMatchStar {
                    range: TextRange::new(star.range.start(), name_range.end()),
                    name: Some(name),
                });
            }
            return Pattern::MatchStar(PatternMatchStar {
                range: star.range,
                name: None,
            });
        }
        self.parse_pattern()
    }

    fn parse_closed_pattern(&mut self) -> Pattern {
        match self.current_kind() {
            TokenKind::None => {
                let tok = self.bump();
                Pattern::MatchSingleton(PatternMatchSingleton {
                    range: tok.range,
                    value: Singleton::None,
                })
            }
            TokenKind::True => {
                let tok = self.bump();
                Pattern::MatchSingleton(PatternMatchSingleton {
                    range: tok.range,
                    value: Singleton::True,
                })
            }
            TokenKind::False => {
                let tok = self.bump();
                Pattern::MatchSingleton(PatternMatchSingleton {
                    range: tok.range,
                    value: Singleton::False,
                })
            }
            TokenKind::Minus | TokenKind::Int | TokenKind::Float | TokenKind::Complex => {
                let expr = self.parse_pattern_number();
                let range = expr.range();
                Pattern::MatchValue(Box::new(PatternMatchValue {
                    range,
                    value: Box::new(expr),
                }))
            }
            TokenKind::String
            | TokenKind::Bytes
            | TokenKind::FStringStart
            | TokenKind::TStringStart => {
                let expr = self.parse_strings_or_bytes();
                let range = expr.range();
                Pattern::MatchValue(Box::new(PatternMatchValue {
                    range,
                    value: Box::new(expr),
                }))
            }
            TokenKind::LParen => self.parse_group_or_sequence_pattern(TokenKind::RParen),
            TokenKind::LBracket => self.parse_bracket_sequence_pattern(),
            TokenKind::LBrace => self.parse_mapping_pattern(),
            TokenKind::Name => self.parse_name_attr_or_class_pattern(),
            _ => {
                let bad = self.current();
                self.error(DiagnosticCode::SyntaxError, "invalid pattern", bad.range);
                if !matches!(
                    bad.kind,
                    TokenKind::Colon
                        | TokenKind::RParen
                        | TokenKind::RBracket
                        | TokenKind::RBrace
                        | TokenKind::Eof
                ) {
                    self.bump();
                }
                Pattern::MatchAs(Box::new(PatternMatchAs {
                    range: bad.range,
                    pattern: None,
                    name: None,
                }))
            }
        }
    }

    /// Parses `signed_number` (`-? NUMBER`) or `complex_number` (`signed_real (+/-) imag`).
    fn parse_pattern_number(&mut self) -> Expr {
        let start = self.current_range().start();
        let left = self.parse_signed_number();
        // Complex pattern: `real_number ('+' | '-') imaginary_number`
        if matches!(self.current_kind(), TokenKind::Plus | TokenKind::Minus)
            && self.peek_kind(1) == TokenKind::Complex
            && !is_complex_expr(&left)
        {
            let op_tok = self.bump();
            let op = if op_tok.kind == TokenKind::Plus {
                Operator::Add
            } else {
                Operator::Sub
            };
            let right_tok = self.bump();
            let imag = parse_complex_literal(self.text(right_tok)).unwrap_or(0.0);
            let right = Expr::ComplexLiteral(ExprComplexLiteral {
                range: right_tok.range,
                imag,
            });
            let range = TextRange::new(start, right_tok.range.end());
            return Expr::BinOp(Box::new(ExprBinOp {
                range,
                left: Box::new(left),
                op,
                right: Box::new(right),
            }));
        }
        left
    }

    fn parse_signed_number(&mut self) -> Expr {
        if let Some(minus) = self.eat(TokenKind::Minus) {
            let inner = self.parse_unsigned_pattern_number();
            let range = TextRange::new(minus.range.start(), inner.range().end());
            Expr::UnaryOp(Box::new(ExprUnaryOp {
                range,
                op: UnaryOp::USub,
                operand: Box::new(inner),
            }))
        } else {
            self.parse_unsigned_pattern_number()
        }
    }

    fn parse_unsigned_pattern_number(&mut self) -> Expr {
        let tok = self.current();
        match tok.kind {
            TokenKind::Int => {
                self.bump();
                let value = match parse_int_literal(self.text(tok), self.options.int_max_str_digits)
                {
                    Ok(v) => v,
                    Err(err) => {
                        self.report_number_error(err, tok.range);
                        pyc_ast::IntValue::ZERO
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
            _ => {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "expected numeric literal in pattern",
                    tok.range,
                );
                Expr::Error(tok.range)
            }
        }
    }

    fn parse_group_or_sequence_pattern(&mut self, close: TokenKind) -> Pattern {
        let open = self.bump();
        if let Some(end) = self.eat(close) {
            return Pattern::MatchSequence(Box::new(PatternMatchSequence {
                range: open.range.cover(end.range),
                patterns: Vec::new(),
            }));
        }

        let first = self.parse_maybe_star_pattern();
        if self.eat(TokenKind::Comma).is_none() {
            if let Pattern::MatchStar(ref ms) = first {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "starred pattern cannot be used outside a sequence pattern",
                    ms.range,
                );
            }
            self.expect(close);
            return first;
        }

        let mut patterns = vec![first];
        let mut star_count = usize::from(matches!(patterns[0], Pattern::MatchStar(_)));
        while !self.at(close) && !self.at(TokenKind::Eof) {
            let pat = self.parse_maybe_star_pattern();
            if matches!(pat, Pattern::MatchStar(_)) {
                star_count += 1;
            }
            patterns.push(pat);
            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }
        let close_tok = self.expect(close);
        let end = close_tok
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        let range = TextRange::new(open.range.start(), end);
        if star_count > 1 {
            self.error(
                DiagnosticCode::SyntaxError,
                "multiple starred names in sequence pattern",
                range,
            );
        }
        Pattern::MatchSequence(Box::new(PatternMatchSequence { range, patterns }))
    }

    fn parse_bracket_sequence_pattern(&mut self) -> Pattern {
        let open = self.bump();
        let mut patterns = Vec::new();
        let mut star_count = 0usize;
        while !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
            let pat = self.parse_maybe_star_pattern();
            if matches!(pat, Pattern::MatchStar(_)) {
                star_count += 1;
            }
            patterns.push(pat);
            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }
        let close_tok = self.expect(TokenKind::RBracket);
        let end = close_tok
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        let range = TextRange::new(open.range.start(), end);
        if star_count > 1 {
            self.error(
                DiagnosticCode::SyntaxError,
                "multiple starred names in sequence pattern",
                range,
            );
        }
        Pattern::MatchSequence(Box::new(PatternMatchSequence { range, patterns }))
    }

    fn parse_mapping_pattern(&mut self) -> Pattern {
        let open = self.bump();
        let mut keys = Vec::new();
        let mut patterns = Vec::new();
        let mut rest: Option<SymbolId> = None;

        while !self.at(TokenKind::RBrace) && !self.at(TokenKind::Eof) {
            if let Some(dstar) = self.eat(TokenKind::DoubleStar) {
                if rest.is_some() {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "multiple double star patterns in mapping pattern",
                        dstar.range,
                    );
                }
                if self.at_soft_keyword("_") {
                    let u = self.bump();
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "cannot use '_' as a target",
                        u.range,
                    );
                } else if let Some((sym, _)) = self.parse_name_token() {
                    rest = Some(sym);
                }
                let _ = self.eat(TokenKind::Comma);
                if !self.at(TokenKind::RBrace) {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "double star pattern must be the last item in a mapping pattern",
                        self.current_range(),
                    );
                }
                continue;
            }

            let key = self.parse_mapping_pattern_key();
            self.expect(TokenKind::Colon);
            let pat = self.parse_pattern();
            keys.push(key);
            patterns.push(pat);

            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }

        let close_tok = self.expect(TokenKind::RBrace);
        let end = close_tok
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        Pattern::MatchMapping(Box::new(PatternMatchMapping {
            range: TextRange::new(open.range.start(), end),
            keys,
            patterns,
            rest,
        }))
    }

    fn parse_mapping_pattern_key(&mut self) -> Expr {
        match self.current_kind() {
            TokenKind::None => {
                let t = self.bump();
                Expr::NoneLiteral(t.range)
            }
            TokenKind::True => {
                let t = self.bump();
                Expr::BoolLiteral(pyc_ast::ExprBoolLiteral {
                    range: t.range,
                    value: true,
                })
            }
            TokenKind::False => {
                let t = self.bump();
                Expr::BoolLiteral(pyc_ast::ExprBoolLiteral {
                    range: t.range,
                    value: false,
                })
            }
            TokenKind::Minus | TokenKind::Int | TokenKind::Float | TokenKind::Complex => {
                self.parse_pattern_number()
            }
            TokenKind::String
            | TokenKind::Bytes
            | TokenKind::FStringStart
            | TokenKind::TStringStart => self.parse_strings_or_bytes(),
            TokenKind::Name => {
                let expr = self.parse_dotted_name_expr();
                if matches!(expr, Expr::Name(_)) {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "mapping pattern keys may only match literals and attribute lookups",
                        expr.range(),
                    );
                }
                expr
            }
            _ => {
                let r = self.current_range();
                self.error(
                    DiagnosticCode::SyntaxError,
                    "mapping pattern keys may only match literals and attribute lookups",
                    r,
                );
                Expr::Error(r)
            }
        }
    }

    fn parse_name_attr_or_class_pattern(&mut self) -> Pattern {
        let start = self.current_range().start();
        let is_wildcard = self.at_soft_keyword("_");
        let expr = self.parse_dotted_name_expr();

        // Class pattern: `name_or_attr '(' [pattern_args] ')'`
        if self.at(TokenKind::LParen) {
            self.bump();
            let mut patterns = Vec::new();
            let mut kwd_attrs = Vec::new();
            let mut kwd_patterns = Vec::new();
            let mut seen_kwd = false;

            while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                if self.at(TokenKind::Name) && self.peek_kind(1) == TokenKind::Equal {
                    seen_kwd = true;
                    let attr_tok = self.bump();
                    let attr = self.intern_tok(attr_tok);
                    self.bump(); // '='
                    let val_pat = self.parse_pattern();
                    kwd_attrs.push(attr);
                    kwd_patterns.push(val_pat);
                } else {
                    let pat = self.parse_pattern();
                    if seen_kwd {
                        self.error(
                            DiagnosticCode::SyntaxError,
                            "positional patterns follow keyword patterns",
                            pat.range(),
                        );
                    }
                    patterns.push(pat);
                }
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
            }
            let close = self.expect(TokenKind::RParen);
            let end = close
                .map(|t| t.range.end())
                .unwrap_or_else(|| self.prev_end());
            return Pattern::MatchClass(Box::new(PatternMatchClass {
                range: TextRange::new(start, end),
                cls: Box::new(expr),
                patterns,
                kwd_attrs,
                kwd_patterns,
            }));
        }

        // Dotted attribute `a.b` -> MatchValue!
        if matches!(expr, Expr::Attribute(_)) {
            let range = expr.range();
            return Pattern::MatchValue(Box::new(PatternMatchValue {
                range,
                value: Box::new(expr),
            }));
        }

        // Bare `_` -> wildcard MatchAs(pattern=None, name=None)
        if is_wildcard {
            return Pattern::MatchAs(Box::new(PatternMatchAs {
                range: expr.range(),
                pattern: None,
                name: None,
            }));
        }

        // Bare `NAME` -> capture MatchAs(pattern=None, name=Some(id))
        if let Expr::Name(n) = expr {
            return Pattern::MatchAs(Box::new(PatternMatchAs {
                range: n.range,
                pattern: None,
                name: Some(n.id),
            }));
        }

        Pattern::MatchAs(Box::new(PatternMatchAs {
            range: expr.range(),
            pattern: None,
            name: None,
        }))
    }

    fn parse_dotted_name_expr(&mut self) -> Expr {
        let tok = self.bump();
        let sym = self.intern_tok(tok);
        let mut expr = Expr::Name(ExprName {
            range: tok.range,
            id: sym,
            ctx: ExprContext::Load,
        });
        while self.eat(TokenKind::Dot).is_some() {
            if let Some((attr, attr_range)) = self.parse_name_token() {
                let range = TextRange::new(expr.range().start(), attr_range.end());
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
        expr
    }
}

fn is_complex_expr(expr: &Expr) -> bool {
    match expr {
        Expr::ComplexLiteral(_) => true,
        Expr::UnaryOp(u) => matches!(*u.operand, Expr::ComplexLiteral(_)),
        _ => false,
    }
}
