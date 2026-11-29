//! String, bytes, PEP 498/701 f-string, and PEP 750 t-string parsing and implicit concatenation.

use pyc_ast::{
    ConversionFlag, Expr, ExprBytesLiteral, ExprFormattedValue, ExprInterpolation, ExprJoinedStr,
    ExprStringLiteral, ExprTemplateStr, HasRange, PyStr, StringKind,
};
use pyc_diagnostics::DiagnosticCode;
use pyc_lexer::{
    TokenFlags, TokenKind, decode_bytes_literal, decode_ftstring_middle, decode_string_literal,
    extract_ftstring_expr_text,
};
use pyc_source::{PythonVersion, TextRange};

use crate::parser::Parser;

enum LiteralPiece {
    Str {
        range: TextRange,
        value: PyStr,
        kind: StringKind,
    },
    Bytes {
        range: TextRange,
        value: Box<[u8]>,
    },
    FString {
        values: Vec<Expr>,
    },
    TString {
        values: Vec<Expr>,
    },
}

impl Parser<'_> {
    /// Parses one or more implicitly concatenated string, bytes, f-string, or t-string literals.
    pub(crate) fn parse_strings_or_bytes(&mut self) -> Expr {
        let start = self.current_range().start();
        let mut pieces: Vec<LiteralPiece> = Vec::new();
        let mut has_str = false;
        let mut has_bytes = false;
        let mut has_fstring = false;
        let mut has_tstring = false;

        loop {
            match self.current_kind() {
                TokenKind::String => {
                    let tok = self.bump();
                    let raw = self.text(tok);
                    let value = decode_string_literal(
                        raw,
                        tok.flags,
                        tok.range,
                        self.options.version,
                        &mut self.diagnostics,
                    );
                    let kind = if tok.flags.contains(TokenFlags::UNICODE) {
                        StringKind::Unicode
                    } else {
                        StringKind::None
                    };
                    has_str = true;
                    pieces.push(LiteralPiece::Str {
                        range: tok.range,
                        value,
                        kind,
                    });
                }
                TokenKind::Bytes => {
                    let tok = self.bump();
                    let raw = self.text(tok);
                    let value = decode_bytes_literal(
                        raw,
                        tok.flags,
                        tok.range,
                        self.options.version,
                        &mut self.diagnostics,
                    );
                    has_bytes = true;
                    pieces.push(LiteralPiece::Bytes {
                        range: tok.range,
                        value,
                    });
                }
                TokenKind::FStringStart => {
                    let (_, values) = self.parse_single_ftstring(false);
                    has_fstring = true;
                    pieces.push(LiteralPiece::FString { values });
                }
                TokenKind::TStringStart => {
                    let (_, values) = self.parse_single_ftstring(true);
                    has_tstring = true;
                    pieces.push(LiteralPiece::TString { values });
                }
                _ => break,
            }
        }

        let end = self.prev_end();
        let full_range = TextRange::new(start, end);

        // Enforce Python literal concatenation compatibility rules.
        if has_bytes && (has_str || has_fstring || has_tstring) {
            self.error(
                DiagnosticCode::SyntaxError,
                "cannot mix bytes and nonbytes literals",
                full_range,
            );
        }
        if has_tstring && (has_str || has_fstring) {
            self.error(
                DiagnosticCode::SyntaxError,
                "cannot mix t-string literals with string or bytes literals",
                full_range,
            );
        }

        if has_bytes && !has_str && !has_fstring && !has_tstring {
            if pieces.len() == 1
                && let Some(LiteralPiece::Bytes { value, range }) = pieces.pop()
            {
                return Expr::BytesLiteral(Box::new(ExprBytesLiteral { range, value }));
            }
            let total: usize = pieces
                .iter()
                .map(|p| match p {
                    LiteralPiece::Bytes { value, .. } => value.len(),
                    _ => 0,
                })
                .sum();
            let mut merged = Vec::with_capacity(total);
            for p in pieces {
                if let LiteralPiece::Bytes { value, .. } = p {
                    merged.extend_from_slice(&value);
                }
            }
            return Expr::BytesLiteral(Box::new(ExprBytesLiteral {
                range: full_range,
                value: merged.into_boxed_slice(),
            }));
        }

        if !has_fstring && !has_tstring {
            if pieces.len() == 1
                && let Some(LiteralPiece::Str { range, value, kind }) = pieces.pop()
            {
                return Expr::StringLiteral(Box::new(ExprStringLiteral { range, value, kind }));
            }
            let first_kind = match pieces.first() {
                Some(LiteralPiece::Str { kind, .. }) => *kind,
                _ => StringKind::None,
            };
            let parts: Vec<PyStr> = pieces
                .into_iter()
                .filter_map(|p| match p {
                    LiteralPiece::Str { value, .. } => Some(value),
                    _ => None,
                })
                .collect();
            return Expr::StringLiteral(Box::new(ExprStringLiteral {
                range: full_range,
                value: PyStr::concat(&parts),
                kind: first_kind,
            }));
        }

        // Assemble JoinedStr or TemplateStr, collapsing adjacent constant string runs and
        // preserving `Constant.kind` of the FIRST segment in each contiguous collapsed run
        // (verified on CPython 3.14: `f"{x}" u"a"` keeps `kind='u'`, `f"a" "b"` collapses to `'ab'`).
        let mut flat: Vec<Expr> = Vec::new();
        for piece in pieces {
            match piece {
                LiteralPiece::Str { range, value, kind } => {
                    if !value.is_empty() {
                        push_collapsed_str(&mut flat, range, value, kind);
                    }
                }
                LiteralPiece::FString { values, .. } | LiteralPiece::TString { values, .. } => {
                    for expr in values {
                        match expr {
                            Expr::StringLiteral(lit) => {
                                if !lit.value.is_empty() {
                                    push_collapsed_str(&mut flat, lit.range, lit.value, lit.kind);
                                }
                            }
                            other => flat.push(other),
                        }
                    }
                }
                LiteralPiece::Bytes { .. } => {}
            }
        }

        if has_tstring {
            Expr::TemplateStr(Box::new(ExprTemplateStr {
                range: full_range,
                values: flat,
            }))
        } else {
            Expr::JoinedStr(Box::new(ExprJoinedStr {
                range: full_range,
                values: flat,
            }))
        }
    }

    fn parse_single_ftstring(&mut self, is_tstring: bool) -> (TextRange, Vec<Expr>) {
        let start_tok = self.bump();
        let start = start_tok.range.start();

        if is_tstring {
            if !self.options.version.supports_t_strings() {
                self.version_error(
                    "t-string literals",
                    PythonVersion::Py314,
                    start_tok.range,
                );
            }
        } else if !self.options.version.supports_f_strings() {
            self.version_error("f-string literals", PythonVersion::Py36, start_tok.range);
        }

        let middle_kind = if is_tstring {
            TokenKind::TStringMiddle
        } else {
            TokenKind::FStringMiddle
        };
        let end_kind = if is_tstring {
            TokenKind::TStringEnd
        } else {
            TokenKind::FStringEnd
        };

        let mut values: Vec<Expr> = Vec::new();
        let mut end_flags = start_tok.flags;

        loop {
            match self.current_kind() {
                k if k == middle_kind => {
                    let tok = self.bump();
                    let raw = self.text(tok);
                    let decoded = decode_ftstring_middle(
                        raw,
                        tok.flags,
                        tok.range,
                        self.options.version,
                        &mut self.diagnostics,
                    );
                    if !decoded.is_empty() {
                        push_collapsed_str(&mut values, tok.range, decoded, StringKind::None);
                    }
                }
                TokenKind::LBrace => {
                    self.parse_ft_replacement_field(is_tstring, middle_kind, &mut values);
                }
                k if k == end_kind => {
                    let end_tok = self.bump();
                    end_flags = end_tok.flags;
                    break;
                }
                TokenKind::Eof => break,
                _ => {
                    let bad = self.bump();
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "invalid syntax in formatted string literal",
                        bad.range,
                    );
                }
            }
        }

        let range = TextRange::new(start, self.prev_end());

        // Enforce pre-3.12 PEP 498 restrictions cleanly via TokenFlags on FStringEnd!
        if !is_tstring && !self.options.version.supports_pep701_fstrings() {
            if end_flags.contains(TokenFlags::FSTRING_QUOTE_REUSE) {
                self.version_error(
                    "Reusing outer quotes inside f-string expressions (PEP 701)",
                    PythonVersion::Py312,
                    range,
                );
            }
            if end_flags.contains(TokenFlags::FSTRING_BACKSLASH_IN_EXPR) {
                self.version_error(
                    "Backslashes inside f-string expressions (PEP 701)",
                    PythonVersion::Py312,
                    range,
                );
            }
            if end_flags.contains(TokenFlags::FSTRING_COMMENT_IN_EXPR) {
                self.version_error(
                    "Comments inside f-string expressions (PEP 701)",
                    PythonVersion::Py312,
                    range,
                );
            }
            if end_flags.contains(TokenFlags::FSTRING_NEWLINE_IN_SINGLE) {
                self.version_error(
                    "Newlines inside single-quoted f-string expressions (PEP 701)",
                    PythonVersion::Py312,
                    range,
                );
            }
            if end_flags.contains(TokenFlags::FSTRING_SPACE_AFTER_CONV) {
                self.version_error(
                    "Whitespace after f-string conversion specifier (PEP 701)",
                    PythonVersion::Py312,
                    range,
                );
            }
        }

        (range, values)
    }

    fn parse_ft_replacement_field(
        &mut self,
        is_tstring: bool,
        middle_kind: TokenKind,
        out_values: &mut Vec<Expr>,
    ) {
        let lbrace = self.bump();
        if !self.enter_recursion(lbrace.range) {
            return;
        }

        let expr_start = lbrace.range.end();
        let value = if self.at(TokenKind::RBrace) {
            self.error(
                DiagnosticCode::SyntaxError,
                "f-string: valid expression required before '}'",
                self.current_range(),
            );
            Expr::Error(self.current_range())
        } else if self.at(TokenKind::Yield) {
            self.parse_yield_expr()
        } else {
            // Inside `{...}`, `star_expressions` allows tuples `f"{1, 2}"`, `*a` (checked in CompileStrict),
            // and parenthesized `(x := 1)` (unparenthesized `x := 1` already lexed `:` as format_spec).
            self.parse_star_expressions()
        };

        // Optional `=` debug specifier (Python 3.8+).
        let eq_tok = self.eat(TokenKind::Equal);
        if let Some(eq) = eq_tok
            && !self.options.version.supports_fstring_debug_equals()
        {
            self.version_error(
                "f-string '=' debug specifier",
                PythonVersion::Py38,
                eq.range,
            );
        }

        // Capture exact end of debug text / t-string Interpolation.str right before `!`, `:`, or `}`.
        let after_expr_or_eq_end = self.current_range().start();

        // Optional `!s` / `!r` / `!a` conversion.
        let mut conversion = ConversionFlag::None;
        let mut has_explicit_conv = false;
        if let Some(bang) = self.eat(TokenKind::Exclamation) {
            has_explicit_conv = true;
            if self.at(TokenKind::Name) {
                let conv_tok = self.bump();
                if conv_tok.range.start() != bang.range.end() {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "f-string: conversion type must come right after the exclamation mark",
                        bang.range.cover(conv_tok.range),
                    );
                }
                let conv_str = self.text(conv_tok);
                if conv_str.len() == 1
                    && let Some(flag) = ConversionFlag::from_byte(conv_str.as_bytes()[0])
                {
                    conversion = flag;
                } else {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        format!("f-string: invalid conversion character '{conv_str}': expected 's', 'r', or 'a'"),
                        conv_tok.range,
                    );
                }
            } else {
                self.error(
                    DiagnosticCode::SyntaxError,
                    "f-string: expecting conversion character after '!'",
                    bang.range,
                );
            }
        }

        // Optional `:format_spec`.
        let format_spec = self
            .eat(TokenKind::Colon)
            .map(|colon| Box::new(self.parse_format_spec(colon.range, middle_kind)));

        let rbrace = self.eat(TokenKind::RBrace);
        let field_end = rbrace
            .map(|t| t.range.end())
            .unwrap_or_else(|| self.prev_end());
        let field_range = TextRange::new(lbrace.range.start(), field_end);

        // Debug `=` emits a preceding Constant and defaults conversion to `!r` when neither
        // explicit conversion nor format_spec is given.
        if let Some(eq) = eq_tok {
            let debug_range = TextRange::new(expr_start, after_expr_or_eq_end);
            let debug_text = extract_ftstring_expr_text(self.src, debug_range);
            if !debug_text.is_empty() {
                push_collapsed_str(out_values, debug_range, debug_text, StringKind::None);
            }
            if !has_explicit_conv && format_spec.is_none() {
                conversion = ConversionFlag::Repr;
            }
            if is_tstring {
                // PEP 750: `Interpolation.str` is the text strictly BEFORE `=` (unstripped, comment-stripped).
                let interp_text_range = TextRange::new(expr_start, eq.range.start());
                let expr_str = extract_ftstring_expr_text(self.src, interp_text_range);
                out_values.push(Expr::Interpolation(Box::new(ExprInterpolation {
                    range: field_range,
                    value: Box::new(value),
                    expr_str,
                    conversion,
                    format_spec,
                })));
            } else {
                out_values.push(Expr::FormattedValue(Box::new(ExprFormattedValue {
                    range: field_range,
                    value: Box::new(value),
                    conversion,
                    format_spec,
                })));
            }
        } else if is_tstring {
            let interp_text_range = TextRange::new(expr_start, after_expr_or_eq_end);
            let expr_str = extract_ftstring_expr_text(self.src, interp_text_range);
            out_values.push(Expr::Interpolation(Box::new(ExprInterpolation {
                range: field_range,
                value: Box::new(value),
                expr_str,
                conversion,
                format_spec,
            })));
        } else {
            out_values.push(Expr::FormattedValue(Box::new(ExprFormattedValue {
                range: field_range,
                value: Box::new(value),
                conversion,
                format_spec,
            })));
        }

        self.leave_recursion();
    }

    /// Parses a `:format_spec` into a `JoinedStr` (used by BOTH f-strings and PEP 750 t-strings!).
    fn parse_format_spec(&mut self, colon_range: TextRange, middle_kind: TokenKind) -> Expr {
        let mut spec_values: Vec<Expr> = Vec::new();
        while !matches!(
            self.current_kind(),
            TokenKind::RBrace
                | TokenKind::FStringEnd
                | TokenKind::TStringEnd
                | TokenKind::Eof
        ) {
            if self.current_kind() == middle_kind {
                let tok = self.bump();
                let raw = self.text(tok);
                let decoded = decode_ftstring_middle(
                    raw,
                    tok.flags,
                    tok.range,
                    self.options.version,
                    &mut self.diagnostics,
                );
                if !decoded.is_empty() {
                    push_collapsed_str(&mut spec_values, tok.range, decoded, StringKind::None);
                }
            } else if self.at(TokenKind::LBrace) {
                // Inside a format_spec, even for t-strings, nested fields are `FormattedValue`!
                self.parse_ft_replacement_field(false, middle_kind, &mut spec_values);
            } else {
                let bad = self.bump();
                self.error(
                    DiagnosticCode::SyntaxError,
                    "invalid syntax in format specifier",
                    bad.range,
                );
            }
        }
        let end = spec_values
            .last()
            .map(HasRange::range)
            .map(|r| r.end())
            .unwrap_or_else(|| colon_range.end());
        Expr::JoinedStr(Box::new(ExprJoinedStr {
            range: TextRange::new(colon_range.start(), end),
            values: spec_values,
        }))
    }
}

fn push_collapsed_str(out: &mut Vec<Expr>, range: TextRange, value: PyStr, kind: StringKind) {
    if let Some(Expr::StringLiteral(prev)) = out.last_mut() {
        prev.value = PyStr::concat(&[std::mem::take(&mut prev.value), value]);
        prev.range = prev.range.cover(range);
        // Preserve `prev.kind` (first segment of contiguous run wins, matching CPython 3.14).
        return;
    }
    out.push(Expr::StringLiteral(Box::new(ExprStringLiteral {
        range,
        value,
        kind,
    })));
}
