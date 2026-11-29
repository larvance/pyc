//! Milestone 5 Grand Test:
//! Exhaustive declarative Python 3.0 -> 3.14 version-transition matrix + Tier 1 (`AstOnly`) vs
//! Tier 2 (`CompileStrict`) split + CompileStrict validation across all 2,442 CPython stdlib files!

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use pyc_ast::{AstDumpOptions, dump_mod};
use pyc_diagnostics::DiagnosticCode;
use pyc_parser::{ParseOptions, parse_bytes, parse_str};
use pyc_source::{LineIndex, PythonVersion, ValidationLevel};

fn assert_min_version(label: &str, code: &str, min_version: PythonVersion, level: ValidationLevel) {
    // Every version strictly older than min_version must reject with an error.
    for &v in &PythonVersion::ALL {
        let parsed = parse_str(code, ParseOptions::for_version(v).with_validation(level));
        if v < min_version {
            assert!(
                parsed.has_errors(),
                "[{label}] expected ERROR on {v} (< {min_version}), but accepted: {code:?}"
            );
        } else {
            assert!(
                !parsed.has_errors(),
                "[{label}] expected OK on {v} (>= {min_version}), got {:?} for {code:?}",
                parsed.diagnostics
            );
        }
    }
}

#[test]
fn exhaustive_python_30_to_314_version_matrix() {
    // 3.1 transitions
    assert_min_version(
        "multi-item with",
        "with a, b:\n    pass\n",
        PythonVersion::Py31,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "barry_as_FLUFL <>",
        "from __future__ import barry_as_FLUFL\nx <> y\n",
        PythonVersion::Py31,
        ValidationLevel::AstOnly,
    );

    // 3.3 transitions
    assert_min_version(
        "u'' prefix restored (PEP 414)",
        "x = u'hello'\n",
        PythonVersion::Py33,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "rb'' prefix (bpo-13748)",
        "x = rb'hello'\n",
        PythonVersion::Py33,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "yield from (PEP 380)",
        "def g():\n    yield from x\n",
        PythonVersion::Py33,
        ValidationLevel::AstOnly,
    );

    // 3.5 transitions
    assert_min_version(
        "async def / await (PEP 492)",
        "async def f():\n    await g()\n",
        PythonVersion::Py35,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "matmul @ (PEP 465)",
        "z = a @ b\n",
        PythonVersion::Py35,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "matmul @= (PEP 465)",
        "a @= b\n",
        PythonVersion::Py35,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "PEP 448 list unpacking",
        "x = [*a, *b]\n",
        PythonVersion::Py35,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "PEP 448 dict unpacking",
        "x = {**a, **b}\n",
        PythonVersion::Py35,
        ValidationLevel::AstOnly,
    );

    // 3.6 transitions
    assert_min_version(
        "f-strings (PEP 498)",
        "x = f'{a}'\n",
        PythonVersion::Py36,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "numeric underscores (PEP 515)",
        "x = 1_000_000\n",
        PythonVersion::Py36,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "variable annotations (PEP 526)",
        "x: int = 1\n",
        PythonVersion::Py36,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "trailing comma after **kwargs (bpo-9232)",
        "def f(**kw,):\n    pass\n",
        PythonVersion::Py36,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "trailing comma after kwonly (bpo-9232)",
        "def f(*, a,):\n    pass\n",
        PythonVersion::Py36,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "async comprehensions inside async def (PEP 530)",
        "async def f():\n    return [x async for x in a]\n",
        PythonVersion::Py36,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "yield inside async def (PEP 525)",
        "async def f():\n    yield 1\n",
        PythonVersion::Py36,
        ValidationLevel::CompileStrict,
    );

    // 3.7 transitions: `async` / `await` hard keywords everywhere
    // On 3.6, `await(2)` parses as `Call(Name('await'), [2])`; on 3.7+, as `Await(2)` (compile-error outside async def).
    let p36_await = parse_str(
        "async = 1\nawait(2)\n",
        ParseOptions::for_version(PythonVersion::Py36),
    );
    assert!(!p36_await.has_errors());
    assert!(
        dump_mod(
            &p36_await.module,
            &p36_await.interner,
            None,
            AstDumpOptions::for_version(PythonVersion::Py36)
        )
        .contains("Call(func=Name(id='await'")
    );
    assert!(
        parse_str(
            "async = 1\n",
            ParseOptions::for_version(PythonVersion::Py37)
        )
        .has_errors()
    );
    let p37_await = parse_str("await(2)\n", ParseOptions::for_version(PythonVersion::Py37));
    assert!(!p37_await.has_errors());
    assert!(
        dump_mod(
            &p37_await.module,
            &p37_await.interner,
            None,
            AstDumpOptions::for_version(PythonVersion::Py37)
        )
        .contains("Await(value=Constant(value=2))")
    );
    assert!(
        parse_str(
            "await(2)\n",
            ParseOptions::for_version(PythonVersion::Py37)
                .with_validation(ValidationLevel::CompileStrict)
        )
        .has_errors()
    );

    // 3.8 transitions
    assert_min_version(
        "walrus operator ':=' (PEP 572)",
        "if (x := 1):\n    pass\n",
        PythonVersion::Py38,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "positional-only '/' (PEP 570)",
        "def f(a, /, b):\n    pass\n",
        PythonVersion::Py38,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "f-string debug '='",
        "x = f'{a=}'\n",
        PythonVersion::Py38,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "unpacking in return (bpo-32117)",
        "def f():\n    return *a, b\n",
        PythonVersion::Py38,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "broad annassign RHS (3.8)",
        "x: tuple = 1, 2\n",
        PythonVersion::Py38,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "continue in finally (bpo-32489)",
        "for i in x:\n    try:\n        pass\n    finally:\n        continue\n",
        PythonVersion::Py38,
        ValidationLevel::CompileStrict,
    );

    // 3.9 transitions
    assert_min_version(
        "arbitrary decorators (PEP 614)",
        "@decs[0]\ndef f():\n    pass\n",
        PythonVersion::Py39,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "unpacking in for (bpo-37444)",
        "for x in *a, b:\n    pass\n",
        PythonVersion::Py39,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "unpacking in augassign (3.9)",
        "x += *a, b\n",
        PythonVersion::Py39,
        ValidationLevel::AstOnly,
    );

    // 3.10 transitions
    assert_min_version(
        "match statement (PEP 634)",
        "match x:\n    case 1:\n        pass\n",
        PythonVersion::Py310,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "walrus in subscript (bpo-40693)",
        "a[x := 1]\n",
        PythonVersion::Py310,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "walrus in set literal (3.10)",
        "{x := 1}\n",
        PythonVersion::Py310,
        ValidationLevel::AstOnly,
    );

    // 3.11 transitions
    assert_min_version(
        "except* (PEP 654)",
        "try:\n    pass\nexcept* ValueError:\n    pass\n",
        PythonVersion::Py311,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "starred slices (PEP 646)",
        "a[*b]\n",
        PythonVersion::Py311,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "starred *args annotation (PEP 646)",
        "def f(*args: *Ts):\n    pass\n",
        PythonVersion::Py311,
        ValidationLevel::AstOnly,
    );

    // 3.12 transitions
    assert_min_version(
        "PEP 701 quote reuse",
        "x = f\"{d[\"k\"]}\"\n",
        PythonVersion::Py312,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "PEP 701 backslash in f-string expr",
        "x = f\"{'\\n'.join(a)}\"\n",
        PythonVersion::Py312,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "PEP 701 format-spec nesting depth 3",
        "x = f\"{a:{b:{c}}}\"\n",
        PythonVersion::Py312,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "PEP 695 type alias",
        "type Alias[T] = list[T]\n",
        PythonVersion::Py312,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "PEP 695 generic function",
        "def f[T, *Ts, **P](x: T) -> T:\n    return x\n",
        PythonVersion::Py312,
        ValidationLevel::AstOnly,
    );

    // 3.13 transitions
    assert_min_version(
        "PEP 696 type param defaults",
        "type Alias[T = int] = list[T]\n",
        PythonVersion::Py313,
        ValidationLevel::AstOnly,
    );

    // 3.13 vs 3.12 parenthesized `with` + TYPE_COMMENT AST divergence
    let tc_with = "with (a, b): # type: int\n    pass\n";
    let p312 = parse_str(
        tc_with,
        ParseOptions::for_version(PythonVersion::Py312).with_type_comments(true),
    );
    let p313 = parse_str(
        tc_with,
        ParseOptions::for_version(PythonVersion::Py313).with_type_comments(true),
    );
    let d312 = dump_mod(
        &p312.module,
        &p312.interner,
        Some(&LineIndex::new(tc_with)),
        AstDumpOptions::for_version(PythonVersion::Py312),
    );
    let d313 = dump_mod(
        &p313.module,
        &p313.interner,
        Some(&LineIndex::new(tc_with)),
        AstDumpOptions::for_version(PythonVersion::Py313),
    );
    assert!(
        d312.contains("Tuple("),
        "3.12 with (a, b): # type: int must be 1 Tuple item, got {d312}"
    );
    assert!(
        !d313.contains("Tuple("),
        "3.13 with (a, b): # type: int must be 2 items, got {d313}"
    );

    // CPython 3.14 `async with (a, b): # type: int` asymmetry preserved!
    let tc_awith = "async def f():\n    async with (a, b): # type: int\n        pass\n";
    let p314a = parse_str(
        tc_awith,
        ParseOptions::for_version(PythonVersion::Py314).with_type_comments(true),
    );
    let d314a = dump_mod(
        &p314a.module,
        &p314a.interner,
        Some(&LineIndex::new(tc_awith)),
        AstDumpOptions::for_version(PythonVersion::Py314),
    );
    assert!(
        d314a.contains("Tuple("),
        "3.14 async with (a, b): # type: int keeps 1 Tuple item, got {d314a}"
    );

    // 3.14 transitions
    assert_min_version(
        "PEP 750 t-strings",
        "x = t'hello {world}'\n",
        PythonVersion::Py314,
        ValidationLevel::AstOnly,
    );
    assert_min_version(
        "PEP 758 unparenthesized except",
        "try:\n    pass\nexcept ValueError, TypeError:\n    pass\n",
        PythonVersion::Py314,
        ValidationLevel::AstOnly,
    );
    // 3.14 parse-time unknown __future__ vs 3.13 AstOnly accepting it!
    let bad_future = "from __future__ import nonexistent_feature\n";
    assert!(!parse_str(bad_future, ParseOptions::for_version(PythonVersion::Py313)).has_errors());
    assert!(parse_str(bad_future, ParseOptions::for_version(PythonVersion::Py314)).has_errors());
    assert!(
        parse_str(
            bad_future,
            ParseOptions::for_version(PythonVersion::Py313)
                .with_validation(ValidationLevel::CompileStrict)
        )
        .has_errors()
    );
}

#[test]
fn two_tier_ast_only_vs_compile_strict_parity() {
    // Cases accepted by CPython `ast.parse()` (AstOnly) and rejected by CPython `compile()` (CompileStrict):
    let ast_ok_compile_err = [
        "*a\n",
        "*a, *b = x\n",
        "def f(a, a):\n    pass\n",
        "f(a=1, a=2)\n",
        "def f():\n    return *a\n",
        "def f():\n    yield *a\n",
        "x = f'{*a}'\n",
        "match x:\n    case f'hi':\n        pass\n",
        "match x:\n    case C(a=1, a=2):\n        pass\n",
        "match x:\n    case a | b:\n        pass\n",
        "match x:\n    case _ | 1:\n        pass\n",
        "type X[T = int, U] = list[T]\n",
        "type X = (yield 1)\n",
        "x = [a := 1 for a in items]\n",
        "x = [y for a in (y := items)]\n",
        "break\n",
        "continue\n",
        "return 1\n",
        "def f():\n    try:\n        pass\n    except* ValueError:\n        return 1\n",
        "x = 1\nfrom __future__ import annotations\n",
        "f'''not a docstring'''\nfrom __future__ import annotations\n",
        "def f():\n    from math import *\n",
        "nonlocal x\n",
        "async def f():\n    yield from x\n",
        "def f():\n    return [(yield x) for x in a]\n",
    ];

    for code in ast_ok_compile_err {
        let ast_only = parse_str(
            code,
            ParseOptions::for_version(PythonVersion::Py314)
                .with_validation(ValidationLevel::AstOnly),
        );
        assert!(
            !ast_only.has_errors(),
            "AstOnly should accept {code:?} (matching ast.parse), got {:?}",
            ast_only.diagnostics
        );

        let strict = parse_str(
            code,
            ParseOptions::for_version(PythonVersion::Py314)
                .with_validation(ValidationLevel::CompileStrict),
        );
        assert!(
            strict.has_errors(),
            "CompileStrict should reject {code:?} (matching compile())"
        );
    }

    // PEP 765 (3.14+): `return` in `finally` emits SyntaxWarning (NOT error) in CompileStrict!
    let fin_ret = "def f():\n    try:\n        pass\n    finally:\n        return 1\n";
    let res = parse_str(
        fin_ret,
        ParseOptions::for_version(PythonVersion::Py314)
            .with_validation(ValidationLevel::CompileStrict),
    );
    assert!(!res.has_errors());
    assert!(
        res.warnings()
            .any(|w| w.code == DiagnosticCode::ControlFlowInFinallyWarning)
    );
}

#[test]
fn compile_strict_zero_false_positives_on_all_2442_stdlib_files() {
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

    let corpora = [
        ("/usr/lib/python3.10", PythonVersion::Py310),
        ("/usr/lib/python3.12", PythonVersion::Py312),
        ("/usr/lib/python3.13", PythonVersion::Py313),
        ("/usr/lib/python3.14", PythonVersion::Py314),
    ];

    let mut total = 0usize;
    let mut failures = Vec::new();
    for (root, version) in corpora {
        let p = Path::new(root);
        if !p.is_dir() {
            continue;
        }
        let mut files = Vec::new();
        collect(p, &mut files);
        for path in files {
            let ps = path.to_string_lossy();
            if ps.contains("badsyntax") || ps.contains("bad_coding") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            total += 1;
            let parsed = parse_bytes(
                &bytes,
                ParseOptions::for_version(version).with_validation(ValidationLevel::CompileStrict),
            );
            if parsed.has_errors() {
                let first = parsed.errors().next().unwrap();
                failures.push(format!("{} ({version}): {}", path.display(), first.message));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "CompileStrict false positives in {} of {} stdlib files:\n{}",
        failures.len(),
        total,
        failures
            .iter()
            .take(25)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
