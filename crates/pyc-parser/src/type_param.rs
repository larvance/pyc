//! PEP 695 type parameters (`[T, U: Bound, *Ts, **P]`, 3.12+) and PEP 696 defaults (`= Default`, 3.13+).

use pyc_ast::{
    Expr, ExprContext, ExprStarred, HasRange, TypeParam, TypeParamParamSpec, TypeParamTypeVar,
    TypeParamTypeVarTuple,
};
use pyc_diagnostics::DiagnosticCode;
use pyc_lexer::TokenKind;
use pyc_source::{PythonVersion, TextRange};

use crate::parser::Parser;

impl Parser<'_> {
    /// Parses optional `[type_param, ...]` if the current token is `[`.
    pub(crate) fn parse_optional_type_params(&mut self) -> Vec<TypeParam> {
        if !self.at(TokenKind::LBracket) {
            return Vec::new();
        }
        let open = self.bump();
        if !self.options.version.supports_pep695_type_params() {
            self.version_error(
                "Type parameter syntax (PEP 695)",
                PythonVersion::Py312,
                open.range,
            );
        }

        let mut params = Vec::new();
        if self.at(TokenKind::RBracket) {
            let close = self.bump();
            self.error(
                DiagnosticCode::SyntaxError,
                "type parameter list cannot be empty",
                open.range.cover(close.range),
            );
            return params;
        }

        while !matches!(self.current_kind(), TokenKind::RBracket | TokenKind::Eof) {
            if let Some(tp) = self.parse_single_type_param() {
                params.push(tp);
            } else {
                self.recover_in_delimited(TokenKind::RBracket);
            }
            if self.eat(TokenKind::Comma).is_none() {
                break;
            }
        }

        self.expect(TokenKind::RBracket);
        params
    }

    fn parse_single_type_param(&mut self) -> Option<TypeParam> {
        if let Some(dstar) = self.eat(TokenKind::DoubleStar) {
            let (name, name_range) = self.parse_name_token()?;
            let mut end = name_range.end();
            let default_value = if let Some(eq) = self.eat(TokenKind::Equal) {
                if !self.options.version.supports_pep696_type_param_defaults() {
                    self.version_error(
                        "Type parameter defaults (PEP 696)",
                        PythonVersion::Py313,
                        eq.range,
                    );
                }
                let def = self.parse_expression();
                end = def.range().end();
                Some(Box::new(def))
            } else {
                None
            };
            return Some(TypeParam::ParamSpec(Box::new(TypeParamParamSpec {
                range: TextRange::new(dstar.range.start(), end),
                name,
                default_value,
            })));
        }

        if let Some(star) = self.eat(TokenKind::Star) {
            let (name, name_range) = self.parse_name_token()?;
            let mut end = name_range.end();
            let default_value = if let Some(eq) = self.eat(TokenKind::Equal) {
                if !self.options.version.supports_pep696_type_param_defaults() {
                    self.version_error(
                        "Type parameter defaults (PEP 696)",
                        PythonVersion::Py313,
                        eq.range,
                    );
                }
                // PEP 696: `*Ts = *expr` takes `star_expression` (`*bitwise_or` | `expression`).
                let def = if let Some(val_star) = self.eat(TokenKind::Star) {
                    let inner = self.parse_bitwise_or();
                    let r = TextRange::new(val_star.range.start(), inner.range().end());
                    Expr::Starred(Box::new(ExprStarred {
                        range: r,
                        value: Box::new(inner),
                        ctx: ExprContext::Load,
                    }))
                } else {
                    self.parse_expression()
                };
                end = def.range().end();
                Some(Box::new(def))
            } else {
                None
            };
            return Some(TypeParam::TypeVarTuple(Box::new(TypeParamTypeVarTuple {
                range: TextRange::new(star.range.start(), end),
                name,
                default_value,
            })));
        }

        let (name, name_range) = self.parse_name_token()?;
        let mut end = name_range.end();
        let bound = if self.eat(TokenKind::Colon).is_some() {
            let b = self.parse_expression();
            end = b.range().end();
            Some(Box::new(b))
        } else {
            None
        };
        let default_value = if let Some(eq) = self.eat(TokenKind::Equal) {
            if !self.options.version.supports_pep696_type_param_defaults() {
                self.version_error(
                    "Type parameter defaults (PEP 696)",
                    PythonVersion::Py313,
                    eq.range,
                );
            }
            let def = self.parse_expression();
            end = def.range().end();
            Some(Box::new(def))
        } else {
            None
        };

        Some(TypeParam::TypeVar(Box::new(TypeParamTypeVar {
            range: TextRange::new(name_range.start(), end),
            name,
            bound,
            default_value,
        })))
    }
}
