//! Multi-version Python 3.0 through 3.14 recursive-descent + Pratt parser and syntax validator.

pub mod expr;
pub mod ftstring;
pub mod options;
pub mod params;
pub mod parser;
pub mod pattern;
pub mod recovery;
pub mod stmt;
pub mod type_param;
pub mod validate;

use pyc_ast::{FutureFlags, Mod, ModModule};
use pyc_diagnostics::{Diagnostic, DiagnosticCode};
use pyc_source::{Interner, SourceEncoding, SourceText};

pub use options::{ParseOptions, ParsedModule};
pub use parser::MAX_RECURSION_DEPTH;

/// Parses an already-decoded UTF-8 Python source string (`ast.parse(str)` semantics).
pub fn parse_str(source: &str, options: ParseOptions) -> ParsedModule {
    match SourceText::from_str(source) {
        Ok(src) => parse_source(&src, options),
        Err(err) => ParsedModule {
            module: empty_error_module(options, SourceEncoding::Utf8),
            interner: Interner::new(),
            diagnostics: vec![Diagnostic::error(
                DiagnosticCode::EncodingError,
                err.message,
                err.range,
            )],
        },
    }
}

/// Parses raw Python source bytes with UTF-8 BOM and PEP 263 decoding (`ast.parse(bytes)` semantics).
pub fn parse_bytes(bytes: &[u8], options: ParseOptions) -> ParsedModule {
    match SourceText::from_bytes(bytes) {
        Ok(src) => parse_source(&src, options),
        Err(err) => ParsedModule {
            module: empty_error_module(options, SourceEncoding::Utf8),
            interner: Interner::new(),
            diagnostics: vec![Diagnostic::error(
                DiagnosticCode::EncodingError,
                err.message,
                err.range,
            )],
        },
    }
}

/// Parses a pre-ingested [`SourceText`] using `options`.
pub fn parse_source(source: &SourceText<'_>, options: ParseOptions) -> ParsedModule {
    let parser = parser::Parser::new(source.as_str(), options, source.encoding().clone());
    let (module, interner, mut diagnostics) = parser.parse();
    if options.validation == pyc_source::ValidationLevel::CompileStrict
        || !options.version.supports_pep448_unpacking()
    {
        validate::validate_module(&module, &interner, options, &mut diagnostics);
    }
    ParsedModule {
        module,
        interner,
        diagnostics,
    }
}

fn empty_error_module(options: ParseOptions, encoding: SourceEncoding) -> Mod {
    Mod::Module(ModModule {
        body: Vec::new(),
        type_ignores: Vec::new(),
        future_flags: FutureFlags::EMPTY,
        version: options.version,
        encoding,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use pyc_ast::{AstDumpOptions, dump_mod};
    use pyc_source::{LineIndex, PythonVersion};

    fn dump(src: &str, version: PythonVersion) -> String {
        let parsed = parse_str(src, ParseOptions::for_version(version));
        assert!(
            !parsed.has_errors(),
            "unexpected parse errors for {src:?} ({version}): {:?}",
            parsed.diagnostics
        );
        let idx = LineIndex::new(src);
        dump_mod(
            &parsed.module,
            &parsed.interner,
            Some(&idx),
            AstDumpOptions::for_version(version),
        )
    }

    #[test]
    fn core_expressions_and_precedence() {
        assert_eq!(
            dump("2 ** -3", PythonVersion::Py314),
            "Module(body=[Expr(value=BinOp(left=Constant(value=2), op=Pow(), right=UnaryOp(op=USub(), operand=Constant(value=3))))])"
        );
        assert_eq!(
            dump("-2 ** 3", PythonVersion::Py314),
            "Module(body=[Expr(value=UnaryOp(op=USub(), operand=BinOp(left=Constant(value=2), op=Pow(), right=Constant(value=3))))])"
        );
        assert_eq!(
            dump("await x ** 2", PythonVersion::Py314),
            "Module(body=[Expr(value=BinOp(left=Await(value=Name(id='x', ctx=Load())), op=Pow(), right=Constant(value=2)))])"
        );
        assert_eq!(
            dump("a[*b]", PythonVersion::Py314),
            "Module(body=[Expr(value=Subscript(value=Name(id='a', ctx=Load()), slice=Tuple(elts=[Starred(value=Name(id='b', ctx=Load()), ctx=Load())], ctx=Load()), ctx=Load()))])"
        );
    }

    #[test]
    fn modern_312_314_syntax_features() {
        assert_eq!(
            dump("type X[T: int = str] = list[T]", PythonVersion::Py314),
            "Module(body=[TypeAlias(name=Name(id='X', ctx=Store()), type_params=[TypeVar(name='T', bound=Name(id='int', ctx=Load()), default_value=Name(id='str', ctx=Load()))], value=Subscript(value=Name(id='list', ctx=Load()), slice=Name(id='T', ctx=Load()), ctx=Load()))])"
        );
        assert_eq!(
            dump("try:\n pass\nexcept A, B:\n pass", PythonVersion::Py314),
            "Module(body=[Try(body=[Pass()], handlers=[ExceptHandler(type=Tuple(elts=[Name(id='A', ctx=Load()), Name(id='B', ctx=Load())], ctx=Load()), body=[Pass()])])])"
        );
        assert_eq!(
            dump("t\"{ x = }\"", PythonVersion::Py314),
            "Module(body=[Expr(value=TemplateStr(values=[Constant(value=' x = '), Interpolation(value=Name(id='x', ctx=Load()), str=' x ', conversion=114)]))])"
        );
    }

    #[test]
    fn soft_keyword_disambiguation() {
        // `match` as variable, call, subscript, and compound statement
        assert!(
            dump(
                "match = 1\nmatch(x)\nmatch[0]: int = 2\n",
                PythonVersion::Py314
            )
            .contains("Assign(")
        );
        assert!(
            dump("match x:\n case [a, *b]:\n  pass\n", PythonVersion::Py314).contains("Match(")
        );
        // `type` as variable, call, subscript, and alias
        assert!(
            dump("type = 1\ntype(x)\ntype[int] = 2\n", PythonVersion::Py314).contains("Subscript(")
        );
        assert!(dump("type A = int; type B = str\n", PythonVersion::Py314).contains("TypeAlias("));
    }

    #[test]
    fn with_version_break_38_vs_310_and_barry_as_flufl() {
        let d38 = dump("with (a, b):\n pass\n", PythonVersion::Py38);
        assert!(
            d38.contains("Tuple("),
            "3.8 should parse `with (a, b):` as 1 Tuple item, got {d38}"
        );
        let d310 = dump("with (a, b):\n pass\n", PythonVersion::Py310);
        assert!(
            !d310.contains("Tuple("),
            "3.10 should parse `with (a, b):` as 2 items, got {d310}"
        );

        let flufl = dump(
            "from __future__ import barry_as_FLUFL\nx <> y\n",
            PythonVersion::Py314,
        );
        assert!(flufl.contains("NotEq()"));
        let bad_neq = parse_str(
            "from __future__ import barry_as_FLUFL\nx != y\n",
            ParseOptions::for_version(PythonVersion::Py314),
        );
        assert!(bad_neq.has_errors());
    }
}
