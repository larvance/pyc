#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};

use pyc_ir::{IrOp, dump_module, lower_module, verify_module};
use pyc_parser::{ParseOptions, parse_bytes, parse_str};
use pyc_sema::analyze;
use pyc_source::PythonVersion;

fn lower_and_verify(src: &str) -> pyc_ir::IrModule {
    let parsed = parse_str(src, ParseOptions::for_version(PythonVersion::Py314));
    assert!(
        !parsed.has_errors(),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let sema = analyze(&parsed.module, &parsed.interner);
    assert!(!sema.has_errors(), "sema errors: {:?}", sema.diagnostics);
    let ir = lower_module("test", &parsed.module, &parsed.interner, &sema);
    if let Err(errs) = verify_module(&ir) {
        panic!(
            "IR verification failed:\n{}\n\nIR dump:\n{}",
            errs.join("\n"),
            dump_module(&ir)
        );
    }
    ir
}

#[test]
fn lower_recursive_fib_uses_call_direct() {
    let src = r#"
def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

print(fib(10))
"#;
    let ir = lower_and_verify(src);
    let fib_fn = ir
        .functions
        .iter()
        .find(|f| f.name == "fib")
        .expect("fib function exists");
    assert_eq!(fib_fn.annotated_return, Some(pyc_ir::IrType::Int64));
    assert_eq!(fib_fn.locals[0].annotated_ty, Some(pyc_ir::IrType::Int64));
    let direct_calls = fib_fn
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|inst| matches!(inst.op, IrOp::CallDirect { func, .. } if func == fib_fn.id))
        .count();
    assert_eq!(direct_calls, 2, "fib should emit 2 direct recursive calls");
}

#[test]
fn lower_closures_and_nonlocal_cells() {
    let src = r#"
def make_counter(start):
    count = start
    def inc(step=1):
        nonlocal count
        count += step
        return count
    return inc

c = make_counter(10)
print(c(), c(5))
"#;
    let ir = lower_and_verify(src);
    let dump = dump_module(&ir);
    assert!(dump.contains("MakeCell"), "expected MakeCell in:\n{dump}");
    assert!(
        dump.contains("LoadClosureEnv"),
        "expected LoadClosureEnv in:\n{dump}"
    );
    assert!(dump.contains("StoreCell"), "expected StoreCell in:\n{dump}");
}

#[test]
fn lower_all_major_python_constructs() {
    let src = r#"
import math
from math import sqrt as sq

class Vec2:
    __match_args__ = ("x", "y")
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def norm(self):
        return sq(self.x * self.x + self.y * self.y)

def f(a, *args, k=10, **kwargs):
    total = a + k
    for x in args:
        total += x
    return total

def demo(n):
    s = 0
    for i in range(0, n, 2):
        if i == 4:
            continue
        s += i
    squares = [x * x for x in range(n) if x % 2 == 0]
    d = {x: x + 1 for x in range(3)}
    st = {x for x in range(3)}
    g = (x * 2 for x in range(3))
    a, *mid, b = [1, 2, 3, 4, 5]
    chained = 0 < a < b < 10
    short = (a > 0) and (b > 0) or False
    tern = "yes" if short else "no"
    lam = lambda u, v=1: u + v
    msg = f"s={s}, len={len(squares)}, tern={tern!r}"
    try:
        if n < 0:
            raise ValueError("neg")
    except (ValueError, TypeError) as err:
        return str(err)
    except KeyError, IndexError:
        return "key"
    else:
        assert chained
    finally:
        done = True
    match [a, b]:
        case [1, y] if y > 2:
            res = y
        case _:
            res = 0
    return (msg, res, d, st, g, mid, lam(3), f(1, *mid, **{"z": 9}), Vec2(3, 4).norm())
"#;
    let ir = lower_and_verify(src);
    assert!(ir.functions.len() >= 6);
}

#[test]
fn lower_try_finally_early_return_and_with() {
    let src = r#"
class Ctx:
    def __enter__(self):
        return 42
    def __exit__(self, tp, val, tb):
        return False

def g(flag):
    with Ctx() as v:
        try:
            if flag:
                return v + 1
            return v + 2
        finally:
            x = 99
"#;
    let _ = lower_and_verify(src);
}

fn collect_py_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_py_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("py") {
            out.push(path);
        }
    }
}

#[test]
fn grand_lower_and_verify_python314_stdlib() {
    let stdlib_dir = Path::new("/usr/lib/python3.14");
    if !stdlib_dir.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_py_files(stdlib_dir, &mut files);
    assert!(files.len() > 500, "expected >500 stdlib files");

    let mut lowered_files = 0usize;
    let mut total_functions = 0usize;
    let mut total_blocks = 0usize;
    let mut total_insts = 0usize;
    let mut failures = Vec::new();

    for path in &files {
        let bytes = std::fs::read(path).expect("read stdlib file");
        let parsed = parse_bytes(&bytes, ParseOptions::for_version(PythonVersion::Py314));
        if parsed.has_errors() {
            continue;
        }
        let sema = analyze(&parsed.module, &parsed.interner);
        let ir = lower_module(
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("stdlib"),
            &parsed.module,
            &parsed.interner,
            &sema,
        );
        if let Err(errs) = verify_module(&ir) {
            failures.push(format!("{}: {}", path.display(), errs[0]));
        } else {
            lowered_files += 1;
            total_functions += ir.functions.len();
            for f in &ir.functions {
                total_blocks += f.blocks.len();
                for bb in &f.blocks {
                    total_insts += bb.insts.len();
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "IR verification failed on {} stdlib files (first 5):\n{}",
        failures.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(lowered_files, files.len());
    eprintln!(
        "Phase 3 Grand IR Verified: {lowered_files}/{} Python 3.14 stdlib files -> {total_functions} IR functions, {total_blocks} basic blocks, {total_insts} SSA insts (0 errors!)",
        files.len()
    );
}
