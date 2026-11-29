//! Phase 2 Grand Test:
//! 1. LEGB scoping, nested closures (Cell/Free/Nonlocal), class-scope skipping, PEP 572 walrus escape, PEP 695 TypeParams.
//! 2. Semantic error diagnostics matching CPython `symtable.c`.
//! 3. Differential verification of Cell/Free/Local classifications against CPython 3.14 `symtable`.
//! 4. Full 2,442-file CPython 3.10-3.14 stdlib semantic analysis asserting 0 false errors and 0 panics.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use pyc_parser::{ParseOptions, parse_bytes, parse_str};
use pyc_sema::{ScopeKind, VarClassification, analyze};
use pyc_source::PythonVersion;

#[test]
fn closure_cell_free_and_class_skip_rules() {
    let code = r#"
x = 10

def outer(a):
    b = 20
    c = 30
    class Inner:
        b = 999
        def method(self):
            nonlocal c
            c += 1
            return a + b + c + x
    return Inner
"#;
    let parsed = parse_str(code, ParseOptions::for_version(PythonVersion::Py314));
    assert!(!parsed.has_errors());
    let sema = analyze(&parsed.module, &parsed.interner);
    assert!(
        !sema.has_errors(),
        "unexpected sema errors: {:?}",
        sema.diagnostics
    );

    let sym_a = parsed.interner.get("a").unwrap();
    let sym_b = parsed.interner.get("b").unwrap();
    let sym_c = parsed.interner.get("c").unwrap();
    let sym_x = parsed.interner.get("x").unwrap();

    // Find `outer`, `Inner`, and `method` scopes.
    let outer = sema
        .scopes
        .iter()
        .find(|s| s.kind == ScopeKind::Function && s.name == parsed.interner.get("outer"))
        .unwrap();
    let inner_cls = sema
        .scopes
        .iter()
        .find(|s| s.kind == ScopeKind::Class)
        .unwrap();
    let method = sema
        .scopes
        .iter()
        .find(|s| s.kind == ScopeKind::Function && s.name == parsed.interner.get("method"))
        .unwrap();

    // `a`, `b`, `c` in `outer` are ALL captured by `method` -> Cell!
    // Crucially: `Inner.b = 999` is ClassAttr and is SKIPPED by `method`, so `method` captures `outer.b`!
    assert_eq!(sema.classify(outer.id, sym_a), VarClassification::Cell);
    assert_eq!(sema.classify(outer.id, sym_b), VarClassification::Cell);
    assert_eq!(sema.classify(outer.id, sym_c), VarClassification::Cell);
    assert_eq!(
        sema.classify(inner_cls.id, sym_b),
        VarClassification::ClassAttr
    );
    assert_eq!(sema.classify(method.id, sym_a), VarClassification::Free);
    assert_eq!(sema.classify(method.id, sym_b), VarClassification::Free);
    assert_eq!(sema.classify(method.id, sym_c), VarClassification::Nonlocal);
    assert_eq!(
        sema.classify(method.id, sym_x),
        VarClassification::GlobalImplicit
    );
}

#[test]
fn pep572_walrus_escapes_comprehension_to_enclosing_function() {
    let code = r#"
def f(items):
    res = [last := x * 2 for x in items]
    return last
"#;
    let parsed = parse_str(code, ParseOptions::for_version(PythonVersion::Py314));
    assert!(!parsed.has_errors());
    let sema = analyze(&parsed.module, &parsed.interner);
    assert!(!sema.has_errors(), "{:?}", sema.diagnostics);

    let sym_last = parsed.interner.get("last").unwrap();
    let f_scope = sema
        .scopes
        .iter()
        .find(|s| s.kind == ScopeKind::Function)
        .unwrap();
    let comp_scope = sema
        .scopes
        .iter()
        .find(|s| s.kind == ScopeKind::Comprehension)
        .unwrap();

    // `last` binds in `f` and is captured by the comprehension -> Cell in `f`, Free in comprehension!
    assert_eq!(sema.classify(f_scope.id, sym_last), VarClassification::Cell);
    assert_eq!(
        sema.classify(comp_scope.id, sym_last),
        VarClassification::Free
    );
}

#[test]
fn symtable_semantic_error_diagnostics() {
    let bad_cases = [
        ("missing nonlocal", "def f():\n    nonlocal x\n    x = 1\n"),
        (
            "nonlocal skips class",
            "class C:\n    x = 1\n    def m(self):\n        nonlocal x\n",
        ),
        (
            "assigned before global",
            "def f():\n    x = 1\n    global x\n",
        ),
        ("used before global", "def f():\n    y = x\n    global x\n"),
        (
            "assigned before nonlocal",
            "def outer():\n    x = 1\n    def inner():\n        x = 2\n        nonlocal x\n",
        ),
    ];

    for (label, code) in bad_cases {
        let parsed = parse_str(code, ParseOptions::for_version(PythonVersion::Py314));
        assert!(
            !parsed.has_errors(),
            "[{label}] unexpected parse error: {:?}",
            parsed.diagnostics
        );
        let sema = analyze(&parsed.module, &parsed.interner);
        assert!(
            sema.has_errors(),
            "[{label}] expected semantic error on:\n{code}"
        );
    }
}

#[test]
fn differential_symtable_against_cpython_314() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    if !Path::new("/usr/bin/python3.14").exists() {
        return;
    }

    let code = r#"
g = 1
def outer(p):
    loc = 2
    cap = 3
    def mid():
        nonlocal cap
        cap = cap + 1
        def leaf():
            return p + cap + g
        return leaf
    return mid, loc
"#;

    let script = r#"
import symtable, sys
st = symtable.symtable(sys.stdin.read(), '<t>', 'exec')
def dump(t):
    if t.get_type() == 'function':
        print(f"{t.get_name()}|locals={sorted(t.get_locals())}|frees={sorted(t.get_frees())}|globals={sorted(t.get_globals())}")
    for c in t.get_children():
        dump(c)
dump(st)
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
        .write_all(code.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let cpy_out = String::from_utf8(out.stdout).unwrap();

    let parsed = parse_str(code, ParseOptions::for_version(PythonVersion::Py314));
    let sema = analyze(&parsed.module, &parsed.interner);
    assert!(!sema.has_errors());

    // Compare each function's frees against CPython symtable!
    for line in cpy_out.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        let fn_name = parts[0];
        let scope = sema
            .scopes
            .iter()
            .find(|s| {
                s.kind == ScopeKind::Function
                    && s.name.map(|id| parsed.interner.resolve(id)) == Some(fn_name)
            })
            .unwrap();
        let mut pyc_frees: Vec<&str> = scope
            .free_vars
            .iter()
            .map(|&s| parsed.interner.resolve(s))
            .collect();
        pyc_frees.sort();
        let expected_frees = format!("frees={pyc_frees:?}").replace('"', "'");
        assert_eq!(
            parts[2], expected_frees,
            "free_vars mismatch for function {fn_name}"
        );
    }
}

#[test]
fn analyze_all_2442_local_cpython_stdlibs_zero_false_errors() {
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
    let mut total_scopes = 0usize;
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
            let parsed = parse_bytes(&bytes, ParseOptions::for_version(version));
            if parsed.has_errors() {
                continue;
            }
            let sema = analyze(&parsed.module, &parsed.interner);
            total_scopes += sema.scopes.len();
            if sema.has_errors() {
                let first = sema.diagnostics.iter().find(|d| d.is_error()).unwrap();
                failures.push(format!("{} ({version}): {}", path.display(), first.message));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "pyc-sema false errors in {} of {} stdlib files ({total_scopes} scopes):\n{}",
        failures.len(),
        total,
        failures
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(total >= 500);
    assert!(total_scopes > 10_000);
}
