//! Milestone 3 Grand Test:
//! 1. Tokenizes every `.py` file across local CPython 3.10, 3.12, 3.13, and 3.14 stdlibs.
//! 2. Verifies every lexical invariant (valid UTF-8 spans, balanced INDENT/DEDENT, final Eof).
//! 3. Proptest fuzzing across arbitrary UTF-8 strings and pathological nesting inputs.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use proptest::prelude::*;
use pyc_lexer::{TokenKind, tokenize};
use pyc_source::{ParseMode, PythonVersion, SourceText};

fn collect_py_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_py_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(path);
        }
    }
}

fn check_token_stream_invariants(src: &str, tokens: &[pyc_lexer::Token]) {
    assert!(!tokens.is_empty());
    assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);
    let mut indent_balance = 0i64;
    for tok in tokens {
        let s = tok.range.start().to_usize();
        let e = tok.range.end().to_usize();
        assert!(
            s <= e && e <= src.len(),
            "range out of bounds: {s}..{e} > {}",
            src.len()
        );
        assert!(src.is_char_boundary(s), "start {s} not UTF-8 char boundary");
        assert!(src.is_char_boundary(e), "end {e} not UTF-8 char boundary");
        match tok.kind {
            TokenKind::Indent => indent_balance += 1,
            TokenKind::Dedent => indent_balance -= 1,
            _ => {}
        }
        assert!(indent_balance >= 0, "negative INDENT/DEDENT balance");
    }
    assert_eq!(indent_balance, 0, "unbalanced INDENT/DEDENT at EOF");
}

#[test]
fn lex_all_local_cpython_stdlibs_zero_errors() {
    let corpora = [
        ("/usr/lib/python3.10", PythonVersion::Py310),
        ("/usr/lib/python3.12", PythonVersion::Py312),
        ("/usr/lib/python3.13", PythonVersion::Py313),
        ("/usr/lib/python3.14", PythonVersion::Py314),
    ];

    let mut total_files = 0usize;
    let mut total_tokens = 0usize;
    let mut failures = Vec::new();

    for (root, version) in corpora {
        let p = Path::new(root);
        if !p.is_dir() {
            continue;
        }
        let mut files = Vec::new();
        collect_py_files(p, &mut files);
        files.sort();

        for path in files {
            // Skip known intentionally invalid syntax test fixtures if any exist in stdlib.
            let path_str = path.to_string_lossy();
            if path_str.contains("badsyntax") || path_str.contains("bad_coding") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let Ok(source) = SourceText::from_bytes(&bytes) else {
                continue;
            };
            total_files += 1;
            let res = tokenize(source.as_str(), version, ParseMode::Exec, true);
            check_token_stream_invariants(source.as_str(), &res.tokens);
            total_tokens += res.tokens.len();

            let errors: Vec<_> = res.diagnostics.iter().filter(|d| d.is_error()).collect();
            if !errors.is_empty() {
                failures.push(format!(
                    "{} ({version}): {} errors, first: {:?}",
                    path.display(),
                    errors.len(),
                    errors[0]
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "lex failures in {} of {} stdlib files (total {} tokens):\n{}",
        failures.len(),
        total_files,
        total_tokens,
        failures
            .iter()
            .take(25)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        total_files >= 500,
        "expected >=500 stdlib files, got {total_files}"
    );
    assert!(
        total_tokens > 1_000_000,
        "expected >1M tokens, got {total_tokens}"
    );
}

#[test]
fn lexical_version_gates_and_limits() {
    // u"" and rb"" rejected on 3.0-3.2, accepted on 3.3+
    for v in [
        PythonVersion::Py30,
        PythonVersion::Py31,
        PythonVersion::Py32,
    ] {
        let r1 = tokenize("u'hi'\n", v, ParseMode::Exec, false);
        assert!(
            r1.diagnostics.iter().any(|d| d.is_error()),
            "u'' should error on {v}"
        );
        let r2 = tokenize("rb'hi'\n", v, ParseMode::Exec, false);
        assert!(
            r2.diagnostics.iter().any(|d| d.is_error()),
            "rb'' should error on {v}"
        );
    }
    let r33 = tokenize(
        "u'hi'\nrb'hi'\n",
        PythonVersion::Py33,
        ParseMode::Exec,
        false,
    );
    assert!(r33.diagnostics.iter().all(|d| !d.is_error()));

    // 1_000 rejected on 3.5, accepted on 3.6+
    assert!(
        tokenize("1_000\n", PythonVersion::Py35, ParseMode::Exec, false)
            .diagnostics
            .iter()
            .any(|d| d.is_error())
    );
    assert!(
        tokenize("1_000\n", PythonVersion::Py36, ParseMode::Exec, false)
            .diagnostics
            .iter()
            .all(|d| !d.is_error())
    );

    // Leading zeros
    assert!(
        tokenize(
            "000\n0_0\n007.5\n007j\n",
            PythonVersion::Py314,
            ParseMode::Exec,
            false
        )
        .diagnostics
        .iter()
        .all(|d| !d.is_error())
    );
    assert!(
        tokenize("007\n", PythonVersion::Py314, ParseMode::Exec, false)
            .diagnostics
            .iter()
            .any(|d| d.is_error())
    );

    // verify_end_of_number
    let w = tokenize("1and 2\n", PythonVersion::Py314, ParseMode::Exec, false);
    assert!(w.diagnostics.iter().all(|d| !d.is_error()));
    assert!(w.diagnostics.iter().any(|d| d.is_warning()));
    assert!(
        tokenize("1foo\n", PythonVersion::Py314, ParseMode::Exec, false)
            .diagnostics
            .iter()
            .any(|d| d.is_error())
    );
    assert!(
        tokenize("1.real\n", PythonVersion::Py314, ParseMode::Exec, false)
            .diagnostics
            .iter()
            .any(|d| d.is_error())
    );

    // TabError & IndentationError
    let tab_err = tokenize(
        "if x:\n    a = 1\n\tb = 2\n",
        PythonVersion::Py314,
        ParseMode::Exec,
        false,
    );
    assert!(
        tab_err
            .diagnostics
            .iter()
            .any(|d| d.code == pyc_diagnostics::DiagnosticCode::TabError)
    );
    let dedent_err = tokenize(
        "if x:\n    a = 1\n  b = 2\n",
        PythonVersion::Py314,
        ParseMode::Exec,
        false,
    );
    assert!(
        dedent_err
            .diagnostics
            .iter()
            .any(|d| d.code == pyc_diagnostics::DiagnosticCode::IndentationError)
    );

    // Leading U+FEFF on str rejected as non-printable
    assert!(
        tokenize(
            "\u{feff}x = 1\n",
            PythonVersion::Py314,
            ParseMode::Exec,
            false
        )
        .diagnostics
        .iter()
        .any(|d| d.is_error())
    );

    // Extreme nesting does not panic or stack overflow
    let deep_parens = format!("{}{}", "(".repeat(400), ")".repeat(400));
    let rp = tokenize(&deep_parens, PythonVersion::Py314, ParseMode::Exec, false);
    check_token_stream_invariants(&deep_parens, &rp.tokens);
    assert!(rp.diagnostics.iter().any(|d| d.is_error()));

    let mut deep_indent = String::new();
    for i in 0..120 {
        deep_indent.push_str(&" ".repeat(i));
        deep_indent.push_str("if x:\n");
    }
    let ri = tokenize(&deep_indent, PythonVersion::Py314, ParseMode::Exec, false);
    check_token_stream_invariants(&deep_indent, &ri.tokens);
    assert!(ri.diagnostics.iter().any(|d| d.is_error()));
}

#[test]
fn differential_tokenize_against_cpython_314() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    if !Path::new("/usr/bin/python3.14").exists() {
        return;
    }

    let sample = r#"
def greet[T](name: str, count: int = 1_000) -> str:
    if (n := count) > 0:
        msg = f"hello {name!r:^10} {n=}"
        tpl = t"raw {n + 1}"
        return msg
    return ""
"#;

    let script = r#"
import io, sys, tokenize
data = sys.stdin.buffer.read()
skip = {tokenize.ENCODING, tokenize.NL, tokenize.COMMENT}
for tok in tokenize.tokenize(io.BytesIO(data).readline):
    if tok.type in skip:
        continue
    print(f'{tokenize.tok_name[tok.type]}|{tok.string!r}')
"#;

    let mut child = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(sample.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());

    let cpy_lines: Vec<String> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();

    let pyc_res = tokenize(sample, PythonVersion::Py314, ParseMode::Exec, false);
    assert!(pyc_res.diagnostics.iter().all(|d| !d.is_error()));

    // Verify exact token count and exact token kind mapping against CPython 3.14 tokenize!
    assert_eq!(
        pyc_res.tokens.len(),
        cpy_lines.len(),
        "token count mismatch vs CPython tokenize:\ncpy={cpy_lines:?}\npyc={:?}",
        pyc_res.tokens
    );

    for (tok, cpy_line) in pyc_res.tokens.iter().zip(&cpy_lines) {
        let (cpy_name, _) = cpy_line.split_once('|').unwrap();
        let expected_cat = match tok.kind {
            TokenKind::Newline => "NEWLINE",
            TokenKind::Indent => "INDENT",
            TokenKind::Dedent => "DEDENT",
            TokenKind::Eof => "ENDMARKER",
            TokenKind::Int | TokenKind::Float | TokenKind::Complex => "NUMBER",
            TokenKind::String | TokenKind::Bytes => "STRING",
            TokenKind::FStringStart => "FSTRING_START",
            TokenKind::FStringMiddle => "FSTRING_MIDDLE",
            TokenKind::FStringEnd => "FSTRING_END",
            TokenKind::TStringStart => "TSTRING_START",
            TokenKind::TStringMiddle => "TSTRING_MIDDLE",
            TokenKind::TStringEnd => "TSTRING_END",
            TokenKind::Name
            | TokenKind::Def
            | TokenKind::If
            | TokenKind::Return
            | TokenKind::True
            | TokenKind::False
            | TokenKind::None => "NAME",
            _ => "OP",
        };
        assert_eq!(
            expected_cat, cpy_name,
            "token mismatch at {tok:?} vs {cpy_line}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1000))]

    #[test]
    fn fuzz_lexer_never_panics_on_arbitrary_utf8(s in "\\PC{0,256}") {
        if s.contains('\0') {
            return Ok(());
        }
        for ver in [PythonVersion::Py30, PythonVersion::Py36, PythonVersion::Py310, PythonVersion::Py314] {
            let res = tokenize(&s, ver, ParseMode::Exec, true);
            check_token_stream_invariants(&s, &res.tokens);
        }
    }

    #[test]
    fn fuzz_lexer_python_alphabet(
        s in "[a-zA-Z0-9_ \t\r\n'\"fFtTrRbBuU(){}\\[\\]:;=!.,#+\\-*/\\\\@<>|~^%&]{0,200}"
    ) {
        for ver in [PythonVersion::Py35, PythonVersion::Py312, PythonVersion::Py314] {
            let res = tokenize(&s, ver, ParseMode::Exec, true);
            check_token_stream_invariants(&s, &res.tokens);
        }
    }
}
