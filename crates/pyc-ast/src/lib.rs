//! Unified Superset AST for Python 3.0 through 3.14.

pub mod dump;
pub mod future;
pub mod literal;
pub mod nodes;
pub mod visit;

pub use dump::{AstDumpOptions, dump_mod};
pub use future::{FutureFeatureLookup, FutureFlags, lookup_future_feature};
pub use literal::{
    ConversionFlag, IntValue, PyStr, PyStrBuilder, StringKind, format_py_bytes_repr,
    format_py_complex_repr, format_py_float_repr, format_py_str_repr,
};
pub use nodes::*;
pub use visit::{Visit, VisitMut};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use pyc_source::{Interner, LineIndex, PythonVersion, SourceEncoding, TextRange, TextSize};

    #[test]
    fn pystr_wtf8_preserves_lone_surrogates_and_repr() {
        let mut b = PyStrBuilder::default();
        b.push_str("a");
        b.push_codepoint(0xD800);
        b.push_codepoint(0xDC00);
        b.push_str("b");
        let s = b.finish();
        assert!(s.as_utf8().is_none());
        let cps: Vec<u32> = s.codepoints().collect();
        assert_eq!(cps, vec![0x61, 0xD800, 0xDC00, 0x62]);
        assert_eq!(format_py_str_repr(&s), r"'a\ud800\udc00b'");

        let plain = PyStr::from_utf8("a'b");
        assert_eq!(format_py_str_repr(&plain), "\"a'b\"");
        let both = PyStr::from_utf8("a'\"b");
        assert_eq!(format_py_str_repr(&both), r#"'a\'"b'"#);
    }

    #[test]
    fn float_and_complex_repr_match_cpython() {
        assert_eq!(format_py_float_repr(0.0), "0.0");
        assert_eq!(format_py_float_repr(1.0), "1.0");
        assert_eq!(format_py_float_repr(1e15), "1000000000000000.0");
        assert_eq!(format_py_float_repr(1e16), "1e+16");
        assert_eq!(format_py_float_repr(1e-4), "0.0001");
        assert_eq!(format_py_float_repr(1e-5), "1e-05");
        assert_eq!(format_py_float_repr(f64::INFINITY), "inf");

        assert_eq!(format_py_complex_repr(0.0), "0j");
        assert_eq!(format_py_complex_repr(1.0), "1j");
        assert_eq!(format_py_complex_repr(1.5), "1.5j");
        assert_eq!(format_py_complex_repr(1e15), "1000000000000000j");
        assert_eq!(format_py_complex_repr(1e16), "1e+16j");
        assert_eq!(format_py_complex_repr(1e-5), "1e-05j");
        assert_eq!(format_py_complex_repr(f64::INFINITY), "infj");
    }

    #[test]
    fn ast_dump_matches_cpython_310_312_313_314_conventions() {
        let mut interner = Interner::new();
        let src = "def f():\n    pass\n";
        let idx = LineIndex::new(src);
        let f_sym = interner.intern("f");
        let module = Mod::Module(ModModule {
            body: vec![Stmt::FunctionDef(Box::new(StmtFunctionDef {
                range: TextRange::new(TextSize::new(0), TextSize::new(17)),
                is_async: false,
                name: f_sym,
                name_range: TextRange::new(TextSize::new(4), TextSize::new(5)),
                type_params: Vec::new(),
                args: Box::default(),
                body: vec![Stmt::Pass(TextRange::new(
                    TextSize::new(13),
                    TextSize::new(17),
                ))],
                decorator_list: Vec::new(),
                returns: None,
                type_comment: None,
            }))],
            type_ignores: Vec::new(),
            future_flags: FutureFlags::EMPTY,
            version: PythonVersion::Py314,
            encoding: SourceEncoding::Utf8,
        });

        assert_eq!(
            dump_mod(
                &module,
                &interner,
                Some(&idx),
                AstDumpOptions::for_version(PythonVersion::Py310)
            ),
            "Module(body=[FunctionDef(name='f', args=arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]), body=[Pass()], decorator_list=[])], type_ignores=[])"
        );
        assert_eq!(
            dump_mod(
                &module,
                &interner,
                Some(&idx),
                AstDumpOptions::for_version(PythonVersion::Py312)
            ),
            "Module(body=[FunctionDef(name='f', args=arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]), body=[Pass()], decorator_list=[], type_params=[])], type_ignores=[])"
        );
        assert_eq!(
            dump_mod(
                &module,
                &interner,
                Some(&idx),
                AstDumpOptions::for_version(PythonVersion::Py314)
            ),
            "Module(body=[FunctionDef(name='f', args=arguments(), body=[Pass()])])"
        );
    }
}
