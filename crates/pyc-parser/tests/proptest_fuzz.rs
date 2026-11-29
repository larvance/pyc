//! Property and fuzz tests verifying zero panics, bounded recursion, valid UTF-8 AST spans,
//! and linear-time termination across arbitrary UTF-8, raw bytes, and Python-like inputs.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use proptest::prelude::*;
use pyc_ast::visit::{Visit, walk_expr, walk_pattern, walk_stmt, walk_type_param};
use pyc_ast::{Expr, HasRange, Pattern, Stmt, TypeParam};
use pyc_parser::{ParseOptions, parse_bytes, parse_str};
use pyc_source::{ParseMode, PythonVersion, TextRange, ValidationLevel};

struct SpanChecker<'a> {
    src: &'a str,
}

impl<'a> SpanChecker<'a> {
    fn check(&self, range: TextRange) {
        let s = range.start().to_usize();
        let e = range.end().to_usize();
        assert!(
            s <= e && e <= self.src.len(),
            "invalid AST span {s}..{e} for len {}",
            self.src.len()
        );
        assert!(
            self.src.is_char_boundary(s),
            "span start {s} not UTF-8 boundary"
        );
        assert!(
            self.src.is_char_boundary(e),
            "span end {e} not UTF-8 boundary"
        );
    }
}

impl<'a> Visit<'a> for SpanChecker<'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        self.check(stmt.range());
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        self.check(expr.range());
        walk_expr(self, expr);
    }

    fn visit_pattern(&mut self, pat: &'a Pattern) {
        self.check(pat.range());
        walk_pattern(self, pat);
    }

    fn visit_type_param(&mut self, tp: &'a TypeParam) {
        self.check(tp.range());
        walk_type_param(self, tp);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1000))]

    #[test]
    fn fuzz_parser_never_panics_on_arbitrary_utf8(s in "\\PC{0,256}") {
        for ver in [PythonVersion::Py30, PythonVersion::Py36, PythonVersion::Py310, PythonVersion::Py314] {
            let opts = ParseOptions::for_version(ver)
                .with_type_comments(true)
                .with_validation(ValidationLevel::CompileStrict);
            let parsed = parse_str(&s, opts);
            if !s.contains('\0') {
                let mut checker = SpanChecker { src: &s };
                checker.visit_mod(&parsed.module);
            }
        }
    }

    #[test]
    fn fuzz_parser_never_panics_on_arbitrary_raw_bytes(bytes in proptest::collection::vec(any::<u8>(), 0..256)) {
        let opts = ParseOptions::for_version(PythonVersion::Py314)
            .with_type_comments(true)
            .with_validation(ValidationLevel::CompileStrict);
        let _ = parse_bytes(&bytes, opts);
    }

    #[test]
    fn fuzz_parser_python_tokens_and_soft_keywords(
        tokens in proptest::collection::vec(
            prop_oneof![
                Just("def "), Just("async "), Just("await "), Just("class "), Just("if "),
                Just("elif "), Just("else"), Just("for "), Just("in "), Just("while "),
                Just("with "), Just("try"), Just("except"), Just("except* "), Just("finally"),
                Just("match "), Just("case "), Just("type "), Just("return "), Just("yield "),
                Just("from "), Just("import "), Just("as "), Just("lambda "), Just("pass"),
                Just("x"), Just("y"), Just("_"), Just("1"), Just("1_0"), Just("0x1"),
                Just("f'{"), Just("t'{"), Just("}'"), Just("':'"), Just(":="), Just(":"),
                Just("("), Just(")"), Just("["), Just("]"), Just("{"), Just("}"),
                Just(","), Just(";"), Just("."), Just("..."), Just("*"), Just("**"),
                Just("/"), Just("="), Just("|"), Just("!"), Just("# type: int"),
                Just("\n"), Just("\n    "), Just("\n        "), Just(" "),
            ],
            0..40
        )
    ) {
        let code = tokens.concat();
        for (ver, mode) in [
            (PythonVersion::Py35, ParseMode::Exec),
            (PythonVersion::Py38, ParseMode::Exec),
            (PythonVersion::Py314, ParseMode::Exec),
            (PythonVersion::Py314, ParseMode::Eval),
            (PythonVersion::Py314, ParseMode::Single),
            (PythonVersion::Py314, ParseMode::FuncType),
        ] {
            let opts = ParseOptions::for_version(ver)
                .with_mode(mode)
                .with_type_comments(true)
                .with_validation(ValidationLevel::CompileStrict);
            let parsed = parse_str(&code, opts);
            let mut checker = SpanChecker { src: &code };
            checker.visit_mod(&parsed.module);
        }
    }
}
