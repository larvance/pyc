//! Multi-version single-pass Python 3.0 through 3.14 tokenizer.

pub mod lexer;
pub mod number;
pub mod string;
pub mod token;
pub mod unicode_names;

pub use lexer::{
    LexResult, MAX_BRACKET_LEVEL, MAX_FSTRING_LEVEL, MAX_INDENT, is_python_ident_continue,
    is_python_ident_start, tokenize,
};
pub use number::{
    DEFAULT_INT_MAX_STR_DIGITS, NumberParseError, parse_complex_literal, parse_float_literal,
    parse_int_literal,
};
pub use string::{
    decode_bytes_literal, decode_ftstring_middle, decode_string_literal,
    extract_ftstring_expr_text, strip_string_delimiters,
};
pub use token::{Token, TokenFlags, TokenKind};
pub use unicode_names::lookup_unicode_name;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use pyc_source::{ParseMode, PythonVersion};

    fn kinds(src: &str, ver: PythonVersion) -> Vec<TokenKind> {
        let res = tokenize(src, ver, ParseMode::Exec, false);
        assert!(
            res.diagnostics.iter().all(|d| !d.is_error()),
            "unexpected lex errors on {src:?}: {:?}",
            res.diagnostics
        );
        res.tokens.into_iter().map(|t| t.kind).collect()
    }

    #[test]
    fn indentation_and_formfeed() {
        let src = "if x:\n    a = 1\n    if y:\n        b = 2\nc = 3\n";
        assert_eq!(
            kinds(src, PythonVersion::Py314),
            vec![
                TokenKind::If,
                TokenKind::Name,
                TokenKind::Colon,
                TokenKind::Newline,
                TokenKind::Indent,
                TokenKind::Name,
                TokenKind::Equal,
                TokenKind::Int,
                TokenKind::Newline,
                TokenKind::If,
                TokenKind::Name,
                TokenKind::Colon,
                TokenKind::Newline,
                TokenKind::Indent,
                TokenKind::Name,
                TokenKind::Equal,
                TokenKind::Int,
                TokenKind::Newline,
                TokenKind::Dedent,
                TokenKind::Dedent,
                TokenKind::Name,
                TokenKind::Equal,
                TokenKind::Int,
                TokenKind::Newline,
                TokenKind::Eof,
            ]
        );
    }

    #[test]
    fn async_await_transitions_34_35_37() {
        let src = "async = 1\nawait(2)\n";
        assert_eq!(
            kinds(src, PythonVersion::Py34),
            vec![
                TokenKind::Name,
                TokenKind::Equal,
                TokenKind::Int,
                TokenKind::Newline,
                TokenKind::Name,
                TokenKind::LParen,
                TokenKind::Int,
                TokenKind::RParen,
                TokenKind::Newline,
                TokenKind::Eof,
            ]
        );
        // Python 3.5-3.6: outside async def, async/await are Name!
        assert_eq!(
            kinds(src, PythonVersion::Py36),
            kinds(src, PythonVersion::Py34)
        );
        // Python 3.7+: hard keywords!
        assert_eq!(kinds(src, PythonVersion::Py37)[0], TokenKind::Async);
        assert_eq!(kinds(src, PythonVersion::Py37)[4], TokenKind::Await);

        // Inside async def on 3.6: await is Await, then resets after dedent!
        let src36 = "async def f():\n    await g()\nasync = 1\n";
        let ks = kinds(src36, PythonVersion::Py36);
        assert_eq!(ks[0], TokenKind::Async);
        assert_eq!(ks[1], TokenKind::Def);
        assert!(ks.contains(&TokenKind::Await));
        // Final `async = 1` at col 0 must revert to Name!
        let last_async = ks[ks.len() - 5];
        assert_eq!(last_async, TokenKind::Name);
    }

    #[test]
    fn pep701_colon_before_colonequal_and_format_spec_nesting() {
        // `f"{x := 1}"` MUST emit Colon before `= 1`, NOT ColonEqual!
        let ks = kinds(r#"f"{x := 1}""#, PythonVersion::Py314);
        assert!(ks.contains(&TokenKind::Colon));
        assert!(!ks.contains(&TokenKind::ColonEqual));

        // Format spec nesting depth 3 allowed in 3.12+, rejected in 3.10
        let nested3 = r#"f"{x:{y:{z}}}""#;
        let ok312 = tokenize(nested3, PythonVersion::Py312, ParseMode::Exec, false);
        assert!(ok312.diagnostics.iter().all(|d| !d.is_error()));
        let err310 = tokenize(nested3, PythonVersion::Py310, ParseMode::Exec, false);
        assert!(err310.diagnostics.iter().any(|d| d.is_error()));

        // Depth 4 rejected even in 3.14
        let nested4 = r#"f"{x:{y:{z:{w}}}}""#;
        let err314 = tokenize(nested4, PythonVersion::Py314, ParseMode::Exec, false);
        assert!(err314.diagnostics.iter().any(|d| d.is_error()));
    }

    #[test]
    fn pep750_tstring_and_raw_unicode_escape() {
        let ks = kinds(r#"t"{ x = !r :.2f}""#, PythonVersion::Py314);
        assert_eq!(ks[0], TokenKind::TStringStart);
        assert!(ks.contains(&TokenKind::Exclamation));
        assert!(ks.contains(&TokenKind::Colon));
        assert_eq!(ks[ks.len() - 3], TokenKind::TStringEnd);

        // Raw f-string `\N{BULLET}` MUST NOT suppress interpolation!
        let raw_ks = kinds(r#"rf"\N{BULLET}""#, PythonVersion::Py314);
        assert!(raw_ks.contains(&TokenKind::LBrace));
        assert!(raw_ks.contains(&TokenKind::Name));

        // Non-raw f-string `\N{BULLET}` MUST suppress interpolation!
        let nonraw_ks = kinds(r#"f"\N{BULLET}""#, PythonVersion::Py314);
        assert!(!nonraw_ks.contains(&TokenKind::LBrace));
    }

    #[test]
    fn unicode_ident_keywords_match_raw_before_nfkc() {
        // U+FB01 'ﬁ' + "nally" normalizes to "finally", but MUST lex as Name, NOT Finally!
        let ks = kinds("\u{fb01}nally = 1\n", PythonVersion::Py314);
        assert_eq!(ks[0], TokenKind::Name);
    }

    #[test]
    fn type_comment_and_type_ignore_exact_cpython_rules() {
        let res1 = tokenize(
            "x = 1  # type: ignore_foo\n",
            PythonVersion::Py314,
            ParseMode::Exec,
            true,
        );
        assert!(res1.tokens.iter().any(|t| t.kind == TokenKind::TypeIgnore));

        let res2 = tokenize(
            "x = 1  # type: ignore2\n",
            PythonVersion::Py314,
            ParseMode::Exec,
            true,
        );
        assert!(res2.tokens.iter().any(|t| t.kind == TokenKind::TypeComment));
    }

    #[test]
    fn string_and_bytes_decoding_edge_cases() {
        let mut diags = Vec::new();
        let s = decode_string_literal(
            r#""\N{BEL}\400\ud800""#,
            TokenFlags::DOUBLE_QUOTE,
            pyc_source::TextRange::ZERO,
            PythonVersion::Py314,
            &mut diags,
        );
        let cps: Vec<u32> = s.codepoints().collect();
        assert_eq!(cps, vec![0x07, 0x100, 0xD800]);
        // Warning for \400 > 0o377
        assert!(diags.iter().any(|d| d.is_warning()));

        let mut bdiags = Vec::new();
        let b = decode_bytes_literal(
            r#"b"\400\x7f""#,
            TokenFlags::BYTES.union(TokenFlags::DOUBLE_QUOTE),
            pyc_source::TextRange::ZERO,
            PythonVersion::Py314,
            &mut bdiags,
        );
        assert_eq!(&*b, &[0x00, 0x7F]);
    }
}
