//! Core source management, spans, line indexing, versions, identifier interning, and PEP 263 decoding.

pub mod encoding;
pub mod interner;
pub mod line_index;
pub mod printable;
pub mod span;
pub mod version;

pub use encoding::{
    SourceDecodeError, SourceDecodeErrorKind, SourceEncoding, SourceInputKind, SourceText,
    find_pep263_encoding,
};
pub use interner::{Interner, SymbolId};
pub use line_index::{LineCol, LineIndex};
pub use printable::is_py_printable;
pub use span::{TextRange, TextSize};
pub use version::{
    AsyncKeywordMode, ParseMode, ParsePythonVersionError, PythonVersion, ValidationLevel,
};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn line_index_handles_mixed_newlines_and_utf8_bytes() {
        let src = "α = 1\r\nβ = 2\rγ = 3\n";
        let idx = LineIndex::new(src);
        assert_eq!(idx.line_count(), 4);

        // "α" is 2 UTF-8 bytes -> " = 1" starts at col 2.
        assert_eq!(idx.line_col(TextSize::new(0)), LineCol::new(1, 0));
        assert_eq!(idx.line_col(TextSize::new(2)), LineCol::new(1, 2));
        // Line 2 starts right after "α = 1\r\n" (2 + 4 + 2 = 8 bytes).
        assert_eq!(idx.line_col(TextSize::new(8)), LineCol::new(2, 0));
        assert_eq!(idx.line_text(1, src), Some("α = 1"));
        assert_eq!(idx.line_text(2, src), Some("β = 2"));
        assert_eq!(idx.line_text(3, src), Some("γ = 3"));
        assert_eq!(idx.line_text(4, src), Some(""));
    }

    #[test]
    fn source_text_bom_and_pep263_rules() {
        // &str preserves leading U+FEFF (matching CPython ast.parse(str))
        let s = SourceText::from_str("\u{feff}x = 1").unwrap();
        assert_eq!(s.as_str(), "\u{feff}x = 1");
        assert_eq!(s.input_kind(), SourceInputKind::Str);

        // &[u8] strips UTF-8 BOM
        let b = SourceText::from_bytes(b"\xef\xbb\xbfx = 1").unwrap();
        assert_eq!(b.as_str(), "x = 1");
        assert_eq!(b.encoding(), &SourceEncoding::Utf8Bom);

        // &[u8] BOM + conflicting coding cookie raises BomEncodingConflict
        let err = SourceText::from_bytes(b"\xef\xbb\xbf# coding: latin-1\nx = 1\n").unwrap_err();
        assert!(matches!(
            err.kind,
            SourceDecodeErrorKind::BomEncodingConflict { .. }
        ));

        // &[u8] BOM + utf-8 cookie succeeds
        let ok = SourceText::from_bytes(b"\xef\xbb\xbf# -*- coding: utf-8 -*-\nx = 1\n").unwrap();
        assert_eq!(ok.encoding(), &SourceEncoding::Utf8Bom);

        // Line 2 coding cookie after shebang
        let latin =
            SourceText::from_bytes(b"#!/usr/bin/env python3\n# coding=latin-1\nx = '\x80\xe9'\n")
                .unwrap();
        // Verify exact Python ISO-8859-1 mapping: 0x80 -> U+0080 (NOT U+20AC euro sign!)
        assert!(latin.as_str().contains('\u{0080}'));
        assert!(latin.as_str().contains('\u{00e9}'));

        // Line 2 coding cookie ignored if line 1 has code
        assert_eq!(find_pep263_encoding(b"x = 1\n# coding: latin-1\n"), None);

        // NUL byte rejected
        let nul_err = SourceText::from_str("x = 1\0").unwrap_err();
        assert_eq!(nul_err.kind, SourceDecodeErrorKind::NullByte);
    }

    #[test]
    fn interner_nfkc_normalization_and_ascii_fast_path() {
        let mut interner = Interner::new();
        let a = interner.intern_ident("finally");
        let b = interner.intern_ident("\u{fb01}nally"); // ligature fi + nally -> "finally"
        assert_eq!(a, b);
        assert_eq!(interner.resolve(a), "finally");

        let k1 = interner.intern_ident("K");
        let k2 = interner.intern_ident("\u{212a}"); // Kelvin sign -> "K"
        assert_eq!(k1, k2);
        assert_eq!(interner.len(), 2);
    }

    #[test]
    fn python_version_parsing_and_capabilities() {
        assert_eq!("3.0".parse::<PythonVersion>().unwrap(), PythonVersion::Py30);
        assert_eq!(
            "3.14".parse::<PythonVersion>().unwrap(),
            PythonVersion::Py314
        );
        assert_eq!(
            "py312".parse::<PythonVersion>().unwrap(),
            PythonVersion::Py312
        );
        assert!("2.7".parse::<PythonVersion>().is_err());
        assert!("3.15".parse::<PythonVersion>().is_err());

        assert_eq!(
            PythonVersion::Py34.async_keyword_mode(),
            AsyncKeywordMode::Identifier
        );
        assert_eq!(
            PythonVersion::Py36.async_keyword_mode(),
            AsyncKeywordMode::Contextual35_36
        );
        assert_eq!(
            PythonVersion::Py37.async_keyword_mode(),
            AsyncKeywordMode::HardKeyword
        );
        assert_eq!(PythonVersion::Py311.max_fstring_expr_nesting(), 2);
        assert_eq!(PythonVersion::Py312.max_fstring_expr_nesting(), 3);
    }
}
