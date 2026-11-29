//! Automated byte-for-byte differential verification against local CPython 3.10, 3.13, and 3.14.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use pyc_ast::{AstDumpOptions, dump_mod};
use pyc_parser::{ParseOptions, parse_source, parse_str};
use pyc_source::{LineIndex, ParseMode, PythonVersion, SourceText};

fn py_dump_snippet(
    python: &str,
    code: &str,
    mode: &str,
    type_comments: bool,
    include_attributes: bool,
) -> Option<String> {
    let script = format!(
        "import ast, sys, warnings\n\
warnings.simplefilter('ignore')\n\
src = sys.stdin.read()\n\
tree = ast.parse(src, mode={mode:?}, type_comments={tc})\n\
sys.stdout.write(ast.dump(tree, include_attributes={attrs}))\n",
        tc = if type_comments { "True" } else { "False" },
        attrs = if include_attributes { "True" } else { "False" },
    );
    let mut child = Command::new(python)
        .arg("-c")
        .arg(&script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.as_mut()?.write_all(code.as_bytes()).ok()?;
    let output = child.wait_with_output().ok()?;
    assert!(
        output.status.success(),
        "CPython failed on {code:?} (mode={mode}): {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[test]
fn differential_edge_cases_all_modes_against_python314() {
    if !Path::new("/usr/bin/python3.14").exists() {
        return;
    }

    let exec_cases = [
        "from __future__ import annotations\n",
        "from __future__ import barry_as_FLUFL\nx = a <> b\n",
        "t'{ x = !r :.2f}'\n",
        "t'{ x # c\n = }'\n",
        "f'{x := 1}'\n",
        "f'{x:{y:{z}}}'\n",
        "u'a' f'{x}' u'b'\n",
        "rf'\\N{BULLET}'\n",
        "f'\\N{BULLET}'\n",
        "try:\n    pass\nexcept A, B:\n    pass\n",
        "try:\n    pass\nexcept A,:\n    pass\n",
        "try:\n    pass\nexcept *A, B:\n    pass\n",
        "def f[T: int = str, *Ts = *tuple[int, ...], **P = [int, str]](a, /, b: int = 1, *args: *Ts, c=2, **kw: P.kwargs) -> T:\n    return a\n",
        "type Alias[T] = list[T]; type B = int\n",
        "match *a, b:\n    case [1, *rest] as whole if (n := len(rest)) > 0:\n        pass\n    case {'k': C(1, x=2), **m}:\n        pass\n    case -1 + 2j | None | True | False | a.b:\n        pass\n    case _:\n        pass\n",
        "a[*b]\na[1, *b or c, x := 2]\n",
        "from .... import (a as b, c,)\n",
        "\u{fb01}nally = \u{212a}\n",
        "f(x for x in y)\n(x)\n(a, b)\n(yield 1)\n",
        "@x := dec\ndef g():\n    pass\n",
        "x = 2 ** -3 + (-2 ** 3) + (await y ** 2)\n",
    ];

    for code in exec_cases {
        let cpy = py_dump_snippet("/usr/bin/python3.14", code, "exec", false, true).unwrap();
        let parsed = parse_str(code, ParseOptions::for_version(PythonVersion::Py314));
        assert!(
            !parsed.has_errors(),
            "pyc errored on {code:?}: {:?}",
            parsed.diagnostics
        );
        let mut dump_opts = AstDumpOptions::for_version(PythonVersion::Py314);
        dump_opts.include_attributes = true;
        let pyc = dump_mod(
            &parsed.module,
            &parsed.interner,
            Some(&LineIndex::new(code)),
            dump_opts,
        );
        assert_eq!(pyc, cpy, "AST/span mismatch on exec snippet: {code:?}");
    }

    // Type comments (including body-first-line def comment, arg comment, with vs async with quirk)
    let tc_cases = [
        "def f(\n    x, # type: int\n    y=1, # type: str\n):\n    # type: (...) -> None\n    pass\n",
        "with (a, b): # type: int\n    pass\n",
        "async def g():\n    async with (a, b): # type: int\n        pass\n",
        "x = 1  # type: ignore_foo\ny = 2  # type: ignore2\n",
    ];
    for code in tc_cases {
        let cpy = py_dump_snippet("/usr/bin/python3.14", code, "exec", true, true).unwrap();
        let parsed = parse_str(
            code,
            ParseOptions::for_version(PythonVersion::Py314).with_type_comments(true),
        );
        assert!(
            !parsed.has_errors(),
            "pyc errored on tc {code:?}: {:?}",
            parsed.diagnostics
        );
        let mut dump_opts = AstDumpOptions::for_version(PythonVersion::Py314);
        dump_opts.include_attributes = true;
        let pyc = dump_mod(
            &parsed.module,
            &parsed.interner,
            Some(&LineIndex::new(code)),
            dump_opts,
        );
        assert_eq!(pyc, cpy, "type_comments mismatch on {code:?}");
    }

    // Eval, Single, and FuncType modes!
    let mode_cases = [
        ("eval", ParseMode::Eval, "1 + 2 * (3 - 4)"),
        ("single", ParseMode::Single, "if x:\n    y = 1\n"),
        (
            "func_type",
            ParseMode::FuncType,
            "(int, *str, **bytes) -> list[int]",
        ),
    ];
    for (py_mode, rust_mode, code) in mode_cases {
        let cpy = py_dump_snippet("/usr/bin/python3.14", code, py_mode, false, true).unwrap();
        let parsed = parse_str(
            code,
            ParseOptions::for_version(PythonVersion::Py314).with_mode(rust_mode),
        );
        assert!(
            !parsed.has_errors(),
            "pyc errored in mode {py_mode}: {:?}",
            parsed.diagnostics
        );
        let mut dump_opts = AstDumpOptions::for_version(PythonVersion::Py314);
        dump_opts.include_attributes = true;
        let pyc = dump_mod(
            &parsed.module,
            &parsed.interner,
            Some(&LineIndex::new(code)),
            dump_opts,
        );
        assert_eq!(pyc, cpy, "mode={py_mode} mismatch on {code:?}");
    }
}

fn run_batch_diff(
    python: &str,
    version: PythonVersion,
    dir: &str,
    include_attributes: bool,
    type_comments: bool,
) {
    if !Path::new(python).exists() || !Path::new(dir).is_dir() {
        return;
    }

    fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("py") {
                out.push(p);
            }
        }
    }

    let mut files = Vec::new();
    collect(Path::new(dir), &mut files);
    files.sort();

    let worker = format!(
        "import ast, sys, warnings\n\
warnings.simplefilter('ignore')\n\
for line in sys.stdin:\n\
\x20   p = line.rstrip('\\n')\n\
\x20   if not p:\n\
\x20       continue\n\
\x20   try:\n\
\x20       data = open(p, 'rb').read()\n\
\x20       tree = ast.parse(data, filename=p, type_comments={tc})\n\
\x20       out = ast.dump(tree, include_attributes={attrs}).encode('utf-8', 'surrogatepass')\n\
\x20       sys.stdout.buffer.write(f'OK {{len(out)}}\\n'.encode('ascii') + out + b'\\n')\n\
\x20   except Exception as e:\n\
\x20       msg = str(e).encode('utf-8', 'replace')\n\
\x20       sys.stdout.buffer.write(f'ERR {{len(msg)}}\\n'.encode('ascii') + msg + b'\\n')\n\
\x20   sys.stdout.buffer.flush()\n",
        tc = if type_comments { "True" } else { "False" },
        attrs = if include_attributes { "True" } else { "False" },
    );

    let mut child = Command::new(python)
        .arg("-c")
        .arg(&worker)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut py_in = child.stdin.take().unwrap();
    let mut py_out = BufReader::new(child.stdout.take().unwrap());

    let opts = ParseOptions::for_version(version).with_type_comments(type_comments);
    let mut dump_opts = AstDumpOptions::for_version(version);
    dump_opts.include_attributes = include_attributes;

    let mut checked = 0usize;
    let mut mismatches = Vec::new();

    for path in &files {
        let pstr = path.to_string_lossy();
        writeln!(py_in, "{pstr}").unwrap();
        py_in.flush().unwrap();

        let mut header = String::new();
        py_out.read_line(&mut header).unwrap();
        let mut parts = header.split_whitespace();
        let status = parts.next().unwrap();
        let len: usize = parts.next().unwrap().parse().unwrap();
        let mut payload = vec![0u8; len];
        py_out.read_exact(&mut payload).unwrap();
        let mut nl = [0u8; 1];
        py_out.read_exact(&mut nl).unwrap();

        let bytes = fs::read(path).unwrap();
        checked += 1;

        let pyc_res = SourceText::from_bytes(&bytes)
            .map_err(|e| e.message)
            .and_then(|src| {
                let parsed = parse_source(&src, opts);
                if parsed.has_errors() {
                    Err(parsed.errors().next().unwrap().message.clone())
                } else {
                    Ok(dump_mod(
                        &parsed.module,
                        &parsed.interner,
                        Some(src.line_index()),
                        dump_opts,
                    ))
                }
            });

        match (status, pyc_res) {
            ("ERR", Err(_)) => {}
            ("OK", Ok(pyc_dump)) => {
                let cpy_dump = String::from_utf8_lossy(&payload);
                if pyc_dump != cpy_dump {
                    mismatches.push(format!("{pstr}: AST mismatch"));
                }
            }
            ("OK", Err(e)) => {
                mismatches.push(format!("{pstr}: pyc failed ({e}), CPython succeeded"))
            }
            ("ERR", Ok(_)) => mismatches.push(format!("{pstr}: CPython failed, pyc succeeded")),
            _ => unreachable!(),
        }
    }

    drop(py_in);
    let _ = child.wait();
    assert_eq!(checked, files.len());
    assert!(
        mismatches.is_empty(),
        "{python} ({version}, attrs={include_attributes}, tc={type_comments}): {} mismatches in {} files:\n{}",
        mismatches.len(),
        checked,
        mismatches
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn differential_full_stdlib_314_with_attributes_and_type_comments() {
    run_batch_diff(
        "/usr/bin/python3.14",
        PythonVersion::Py314,
        "/usr/lib/python3.14",
        true,
        true,
    );
}

#[test]
fn differential_full_stdlib_313_with_attributes_and_type_comments() {
    run_batch_diff(
        "/usr/bin/python3.13",
        PythonVersion::Py313,
        "/usr/lib/python3.13",
        true,
        true,
    );
}

#[test]
fn differential_full_stdlib_310_structure() {
    run_batch_diff(
        "/usr/bin/python3.10",
        PythonVersion::Py310,
        "/usr/lib/python3.10",
        false,
        false,
    );
}

#[test]
fn differential_positive_and_negative_torture_suite() {
    if !Path::new("/usr/bin/python3.14").exists() {
        return;
    }

    // Mix of brutal negative syntax errors AND tricky valid edge cases verified against CPython 3.14 `ast.parse`!
    let cases = [
        "*a",
        "(*a)",
        "[*a or b]",
        "{**a or b}",
        "type X[*Ts = *a or b] = int",
        "type X = int, str",
        "def f[](): pass",
        "x: int = y := 1",
        "return x := 1",
        "{a: x := 1}",
        "[x for x in a if y := 1]",
        "(a.b := 1)",
        "((x) := 1)",
        "try:\n pass\nexcept A, B as e:\n pass",
        "try:\n pass\nexcept A, *B:\n pass",
        "try:\n pass\nexcept*:\n pass",
        "t\"a\" \"b\"",
        "t\"a\" f\"b\"",
        "b\"a\" \"b\"",
        "f\"{a:{b:{c:{d}}}}\"",
        "f\"{x! r}\"",
        "f\"{x!r=}\"",
        "f\"{x!z}\"",
        "f\"{}\"",
        "f\"}\"",
        "match x:\n case *a:\n  pass",
        "match x:\n case 1 as _:\n  pass",
        "match x:\n case {**_}:\n  pass",
        "match x:\n case {a: 1}:\n  pass",
        "match x:\n case +1:\n  pass",
        "f() = 1",
        "1 = 2",
        "del *a",
        "def f(a=1, b): pass",
        "def f(*): pass",
        "def f(/): pass",
        "f(a=1, 2)",
        "f(**a, *b)",
        "f(x for x in y, 1)",
        "from m import a,",
        "x = 01",
        "x = 0x1and 2",
        "x = 1__0",
        "x = 1_.0",
        "b\"\u{00e9}\"",
        "def f[*Ts: int](): pass",
        // Positive tricky cases
        "*a, *b = x",
        "def f(a, a): pass",
        "f(a=1, a=2)",
        "f\"{ {1: 2} }\"",
        "f\"{x == 1=}, {x != 1=}, {x <= 1=}, {x >= 1=}\"",
        "f\"\\{x}\"",
        "f\"{x:{{1}}}\"",
        "with (a as b): pass",
        "with (a, b) as c: pass",
        "with ((a, b) as c, d as e): pass",
        "(x): int = 1\n((y)): int = 2",
        "r\"\\\\\"\nr\"\\\"\"",
        "0x_1_f, 0o_7_7, 0b_1_0, 1_0.2_0e-3_0, 0_0.0_0j, .5_0, 1.",
        "(1).real, 1..real, 0x1.real",
        "for (a, [b, *c]) in x: pass",
        "match x:\n case a.b.C(1, k=2):\n  pass",
        "lambda a, /, b=1, *args, c, d=2, **kw: (a, b, args, c, d, kw)",
        "if True:\n  \\\n  x = 1\n",
        "if True:\n    x = 1\n\x0c    y = 2\n",
    ];

    let worker = r#"
import ast, sys, warnings
warnings.simplefilter('ignore')
for line in sys.stdin:
    code = bytes.fromhex(line.strip()).decode('utf-8')
    try:
        t = ast.parse(code)
        d = ast.dump(t, include_attributes=True).encode('utf-8')
        sys.stdout.buffer.write(f'OK {len(d)}\n'.encode('ascii') + d + b'\n')
    except SyntaxError:
        sys.stdout.buffer.write(b'ERR 0\n\n')
    sys.stdout.buffer.flush()
"#;

    let mut w = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(worker)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut win = w.stdin.take().unwrap();
    let mut wout = BufReader::new(w.stdout.take().unwrap());

    let mut dump_opts = AstDumpOptions::for_version(PythonVersion::Py314);
    dump_opts.include_attributes = true;

    for code in cases {
        let hex: String = code.as_bytes().iter().map(|b| format!("{b:02x}")).collect();
        writeln!(win, "{hex}").unwrap();
        win.flush().unwrap();

        let mut hdr = String::new();
        wout.read_line(&mut hdr).unwrap();
        let mut parts = hdr.split_whitespace();
        let st = parts.next().unwrap();
        let len: usize = parts.next().unwrap().parse().unwrap();
        let mut buf = vec![0u8; len];
        wout.read_exact(&mut buf).unwrap();
        let mut nl = [0u8; 1];
        wout.read_exact(&mut nl).unwrap();

        let parsed = parse_str(code, ParseOptions::for_version(PythonVersion::Py314));
        if st == "ERR" {
            assert!(
                parsed.has_errors(),
                "expected AstOnly syntax error matching CPython on {code:?}"
            );
        } else {
            assert!(
                !parsed.has_errors(),
                "expected AstOnly OK matching CPython on {code:?}, got {:?}",
                parsed.diagnostics
            );
            let pyc_dump = dump_mod(
                &parsed.module,
                &parsed.interner,
                Some(&LineIndex::new(code)),
                dump_opts,
            );
            let cpy_dump = String::from_utf8(buf).unwrap();
            assert_eq!(pyc_dump, cpy_dump, "torture AST/span mismatch on {code:?}");
        }
    }

    drop(win);
    let _ = w.wait();
}
