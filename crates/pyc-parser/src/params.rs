//! Function (`def`) and `lambda` parameter list parser (Python 3.0–3.14).
//!
//! Handles positional-only `/` (PEP 570, 3.8+), `*args` / bare `*` / keyword-only params,
//! `**kwargs`, trailing commas after `*`/`kwonly`/`**` (3.6+), starred `*args: *Ts` annotations
//! (PEP 646, 3.11+), and per-parameter `TYPE_COMMENT` (PEP 484, 3.8+).

use pyc_ast::{Arg, Arguments, Expr, ExprContext, ExprStarred, HasRange};
use pyc_diagnostics::DiagnosticCode;
use pyc_lexer::TokenKind;
use pyc_source::{PythonVersion, TextRange};

use crate::parser::Parser;

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum ParamSection {
    PosOnlyOrNormal,
    Normal,
    KwOnly,
    AfterKwArg,
}

impl Parser<'_> {
    /// Parses function parameters inside `(...)` (with `allow_annotations = true`) or `lambda`
    /// parameters terminated by `:` (with `allow_annotations = false`).
    pub(crate) fn parse_parameters(
        &mut self,
        allow_annotations: bool,
        end_token: TokenKind,
    ) -> Arguments {
        let mut args = Arguments::default();
        let mut section = ParamSection::PosOnlyOrNormal;
        let mut seen_default_in_pos = false;
        let mut bare_star_range: Option<TextRange> = None;

        while !self.at(end_token) && !self.at(TokenKind::Eof) {
            // Skip stray leading type comments in malformed input safely.
            if self.at(TokenKind::TypeComment) {
                let tc = self.bump();
                if allow_annotations {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "invalid syntax (misplaced type comment)",
                        tc.range,
                    );
                }
                continue;
            }

            if section == ParamSection::AfterKwArg {
                let r = self.current_range();
                self.error(
                    DiagnosticCode::SyntaxError,
                    "arguments cannot follow var-keyword argument",
                    r,
                );
                self.recover_in_delimited(end_token);
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
                continue;
            }

            // Positional-only separator `/` (PEP 570, 3.8+).
            if let Some(slash) = self.eat(TokenKind::Slash) {
                if !self.options.version.supports_positional_only_params() {
                    self.version_error(
                        "Positional-only parameters '/' (PEP 570)",
                        PythonVersion::Py38,
                        slash.range,
                    );
                }
                if section != ParamSection::PosOnlyOrNormal || args.args.is_empty() {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        if args.args.is_empty() && section == ParamSection::PosOnlyOrNormal {
                            "at least one argument must precede /"
                        } else {
                            "/ may appear only once and before *"
                        },
                        slash.range,
                    );
                } else {
                    args.posonlyargs = std::mem::take(&mut args.args);
                    section = ParamSection::Normal;
                }
                let has_comma = self.eat(TokenKind::Comma).is_some();
                // Allow optional TYPE_COMMENT after `/` (e.g., `/, # type: ...` -> attaches to last posonlyarg).
                if allow_annotations && self.at(TokenKind::TypeComment) {
                    let tc = self.bump();
                    let text = self.text(tc).trim().to_owned().into_boxed_str();
                    if let Some(last) = args.posonlyargs.last_mut()
                        && last.type_comment.is_none()
                    {
                        last.type_comment = Some(text);
                    }
                }
                if !has_comma {
                    break;
                }
                continue;
            }

            // `**kwargs`
            if let Some(dstar) = self.eat(TokenKind::DoubleStar) {
                if let Some(mut kwarg) = self.parse_single_arg(allow_annotations, false) {
                    // CPython arg span starts at parameter name (not `**`).
                    if self.eat(TokenKind::Equal).is_some() {
                        self.error(
                            DiagnosticCode::SyntaxError,
                            "var-keyword argument cannot have default value",
                            kwarg.range,
                        );
                        let _ = self.parse_expression();
                    }
                    let has_comma = self.eat(TokenKind::Comma).is_some();
                    if allow_annotations && self.at(TokenKind::TypeComment) {
                        let tc = self.bump();
                        kwarg.type_comment = Some(self.text(tc).trim().to_owned().into_boxed_str());
                    }
                    if has_comma
                        && self.at(end_token)
                        && !self.options.version.supports_trailing_comma_after_varargs()
                    {
                        self.version_error(
                            "Trailing comma after **kwargs",
                            PythonVersion::Py36,
                            dstar.range,
                        );
                    }
                    args.kwarg = Some(Box::new(kwarg));
                }
                section = ParamSection::AfterKwArg;
                continue;
            }

            // `*args` or bare `*`
            if let Some(star) = self.eat(TokenKind::Star) {
                if section == ParamSection::KwOnly {
                    self.error(
                        DiagnosticCode::SyntaxError,
                        "* argument may appear only once",
                        star.range,
                    );
                }
                section = ParamSection::KwOnly;

                if self.at(TokenKind::Name) {
                    if let Some(mut vararg) = self.parse_single_arg(allow_annotations, true) {
                        if self.eat(TokenKind::Equal).is_some() {
                            self.error(
                                DiagnosticCode::SyntaxError,
                                "var-positional argument cannot have default value",
                                vararg.range,
                            );
                            let _ = self.parse_expression();
                        }
                        let has_comma = self.eat(TokenKind::Comma).is_some();
                        if allow_annotations && self.at(TokenKind::TypeComment) {
                            let tc = self.bump();
                            vararg.type_comment =
                                Some(self.text(tc).trim().to_owned().into_boxed_str());
                        }
                        if has_comma
                            && self.at(end_token)
                            && !self.options.version.supports_trailing_comma_after_varargs()
                        {
                            self.version_error(
                                "Trailing comma after *args",
                                PythonVersion::Py36,
                                star.range,
                            );
                        }
                        args.vararg = Some(Box::new(vararg));
                        if !has_comma {
                            break;
                        }
                    }
                } else {
                    bare_star_range = Some(star.range);
                    let has_comma = self.eat(TokenKind::Comma).is_some();
                    // Allow standalone `*` + optional `TYPE_COMMENT` (`# type: *`).
                    if allow_annotations && self.at(TokenKind::TypeComment) {
                        let _ = self.bump();
                    }
                    if !has_comma {
                        break;
                    }
                }
                continue;
            }

            // Ordinary parameter (posonly/normal or kwonly).
            let Some(mut arg) = self.parse_single_arg(allow_annotations, false) else {
                self.recover_in_delimited(end_token);
                if self.eat(TokenKind::Comma).is_none() {
                    break;
                }
                continue;
            };

            let default_expr = if self.eat(TokenKind::Equal).is_some() {
                Some(self.parse_expression())
            } else {
                None
            };

            let has_comma = self.eat(TokenKind::Comma).is_some();
            if allow_annotations && self.at(TokenKind::TypeComment) {
                let tc = self.bump();
                arg.type_comment = Some(self.text(tc).trim().to_owned().into_boxed_str());
            }

            match section {
                ParamSection::PosOnlyOrNormal | ParamSection::Normal => {
                    if let Some(def) = default_expr {
                        seen_default_in_pos = true;
                        args.defaults.push(def);
                    } else if seen_default_in_pos {
                        self.error(
                            DiagnosticCode::SyntaxError,
                            "parameter without a default follows parameter with a default",
                            arg.range,
                        );
                    }
                    args.args.push(arg);
                }
                ParamSection::KwOnly => {
                    if has_comma
                        && self.at(end_token)
                        && !self.options.version.supports_trailing_comma_after_varargs()
                    {
                        self.version_error(
                            "Trailing comma after keyword-only parameter",
                            PythonVersion::Py36,
                            arg.range,
                        );
                    }
                    args.kwonlyargs.push(arg);
                    args.kw_defaults.push(default_expr);
                }
                ParamSection::AfterKwArg => {}
            }

            if !has_comma {
                break;
            }
        }

        // Bare `*` must be followed by at least one keyword-only parameter!
        if let Some(star_range) = bare_star_range
            && args.kwonlyargs.is_empty()
        {
            self.error(
                DiagnosticCode::SyntaxError,
                "named arguments must follow bare *",
                star_range,
            );
        }

        // Duplicate parameter names are accepted by CPython `ast.parse` and rejected by `compile()`.
        if self.options.validation == pyc_source::ValidationLevel::CompileStrict {
            let total = args.posonlyargs.len()
                + args.args.len()
                + usize::from(args.vararg.is_some())
                + args.kwonlyargs.len()
                + usize::from(args.kwarg.is_some());
            if total > 1 {
                if total <= 12 {
                    let mut seen: [pyc_source::SymbolId; 12] = [args
                        .posonlyargs
                        .first()
                        .or_else(|| args.args.first())
                        .or(args.vararg.as_deref())
                        .or_else(|| args.kwonlyargs.first())
                        .or(args.kwarg.as_deref())
                        .map(|a| a.arg)
                        .unwrap_or_else(|| self.interner.intern(""));
                        12];
                    let mut count = 0usize;
                    let iter = args
                        .posonlyargs
                        .iter()
                        .chain(args.args.iter())
                        .chain(args.vararg.iter().map(AsRef::as_ref))
                        .chain(args.kwonlyargs.iter())
                        .chain(args.kwarg.iter().map(AsRef::as_ref));
                    for a in iter {
                        if seen[..count].contains(&a.arg) {
                            let name = self.interner.resolve(a.arg).to_owned();
                            self.error(
                                DiagnosticCode::SyntaxError,
                                format!("duplicate argument '{name}' in function definition"),
                                a.range,
                            );
                        } else if count < 12 {
                            seen[count] = a.arg;
                            count += 1;
                        }
                    }
                } else {
                    let mut seen = rustc_hash::FxHashSet::default();
                    let iter = args
                        .posonlyargs
                        .iter()
                        .chain(args.args.iter())
                        .chain(args.vararg.iter().map(AsRef::as_ref))
                        .chain(args.kwonlyargs.iter())
                        .chain(args.kwarg.iter().map(AsRef::as_ref));
                    for a in iter {
                        if !seen.insert(a.arg) {
                            let name = self.interner.resolve(a.arg).to_owned();
                            self.error(
                                DiagnosticCode::SyntaxError,
                                format!("duplicate argument '{name}' in function definition"),
                                a.range,
                            );
                        }
                    }
                }
            }
        }

        args
    }

    fn parse_single_arg(&mut self, allow_annotations: bool, is_vararg: bool) -> Option<Arg> {
        let (arg, range) = self.parse_name_token()?;
        let annotation = if allow_annotations && self.eat(TokenKind::Colon).is_some() {
            let expr = if is_vararg && self.at(TokenKind::Star) {
                // PEP 646 (3.11+): `def f(*args: *Ts):`
                let star = self.bump();
                if !self.options.version.supports_starred_vararg_annotation() {
                    self.version_error(
                        "Starred annotation on *args (PEP 646)",
                        PythonVersion::Py311,
                        star.range,
                    );
                }
                let inner = self.parse_expression();
                let r = TextRange::new(star.range.start(), inner.range().end());
                Expr::Starred(Box::new(ExprStarred {
                    range: r,
                    value: Box::new(inner),
                    ctx: ExprContext::Load,
                }))
            } else {
                self.parse_expression()
            };
            Some(Box::new(expr))
        } else {
            None
        };

        let full_range = if annotation.is_some() {
            TextRange::new(range.start(), self.prev_end())
        } else {
            range
        };

        Some(Arg {
            range: full_range,
            arg,
            annotation,
            type_comment: None,
        })
    }
}
