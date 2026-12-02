#![no_main]

use libfuzzer_sys::fuzz_target;
use pyc_ir::{lower_module, verify_module};
use pyc_lexer::tokenize;
use pyc_opt::optimize_module;
use pyc_parser::{ParseOptions, parse_bytes};
use pyc_sema::analyze;
use pyc_source::{ParseMode, PythonVersion, SourceText};

fuzz_target!(|data: &[u8]| {
    if data.len() > 64 * 1024 {
        return;
    }
    if let Ok(src) = SourceText::from_bytes(data) {
        let _ = tokenize(src.as_str(), PythonVersion::Py314, ParseMode::Exec, false);
    }
    let parsed = parse_bytes(
        data,
        ParseOptions {
            version: PythonVersion::Py314,
            ..ParseOptions::default()
        },
    );
    if !parsed.diagnostics.is_empty() {
        return;
    }
    let sema = analyze(&parsed.module, &parsed.interner);
    if !sema.diagnostics.is_empty() {
        return;
    }
    let mut ir = lower_module("fuzz_mod", &parsed.module, &parsed.interner, &sema);
    if let Err(err) = verify_module(&ir) {
        panic!("pre-opt SSA verification failed: {err:?}");
    }
    optimize_module(&mut ir);
    if let Err(err) = verify_module(&ir) {
        panic!("post-opt SSA verification failed: {err:?}");
    }
});
