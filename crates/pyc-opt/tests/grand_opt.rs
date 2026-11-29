#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};

use pyc_ir::{IrOp, IrType, dump_module, lower_module, verify_module};
use pyc_opt::{MAX_SPECIALIZATIONS_PER_FN, optimize_module};
use pyc_parser::{ParseOptions, parse_bytes, parse_str};
use pyc_sema::analyze;
use pyc_source::PythonVersion;

fn compile_and_optimize(src: &str) -> pyc_ir::IrModule {
    let parsed = parse_str(src, ParseOptions::for_version(PythonVersion::Py314));
    assert!(
        !parsed.has_errors(),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let sema = analyze(&parsed.module, &parsed.interner);
    assert!(!sema.has_errors(), "sema errors: {:?}", sema.diagnostics);
    let mut ir = lower_module("opt_test", &parsed.module, &parsed.interner, &sema);
    verify_module(&ir).expect("pre-opt IR must verify");
    optimize_module(&mut ir);
    if let Err(errs) = verify_module(&ir) {
        panic!(
            "post-opt IR verification failed:\n{}\n\nIR dump:\n{}",
            errs.join("\n"),
            dump_module(&ir)
        );
    }
    ir
}

#[test]
fn fib_specializes_and_unboxes_completely_with_zero_runtime_ops() {
    let src = r#"
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

print(fib(30))
"#;
    let ir = compile_and_optimize(src);
    let spec = ir
        .functions
        .iter()
        .find(|f| f.name == "fib$i64")
        .unwrap_or_else(|| panic!("expected fib$i64 specialization:\n{}", dump_module(&ir)));
    assert!(spec.is_specialized);
    assert_eq!(spec.param_types, vec![IrType::Int64]);
    assert_eq!(spec.return_type, IrType::Int64);

    let dyn_ops: Vec<_> = spec
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| {
            matches!(
                i.op,
                IrOp::DynBinOp(_, _, _)
                    | IrOp::DynCmp(_, _, _)
                    | IrOp::BoxInt(_)
                    | IrOp::UnboxInt(_)
                    | IrOp::CheckExc
            )
        })
        .collect();
    assert!(
        dyn_ops.is_empty(),
        "fib$i64 should have ZERO dynamic/box/CheckExc ops, found {:?}\n{}",
        dyn_ops,
        dump_module(&ir)
    );
}

#[test]
fn polymorphic_add_respects_specialization_bound() {
    let src = r#"
def add(a, b):
    return a + b

print(add(1, 2))
print(add(1.5, 2.5))
print(add(1, 2.5))
print(add(1.5, 2))
print(add(True, False))
print(add("hello ", "world"))
"#;
    let ir = compile_and_optimize(src);
    let specs: Vec<_> = ir
        .functions
        .iter()
        .filter(|f| f.is_specialized && f.name.starts_with("add$"))
        .collect();
    assert!(
        !specs.is_empty(),
        "expected at least one add$ specialization"
    );
    assert!(
        specs.len() <= MAX_SPECIALIZATIONS_PER_FN,
        "exceeded MAX_SPECIALIZATIONS_PER_FN: {}",
        specs.len()
    );
    let int_spec = specs
        .iter()
        .find(|f| f.name == "add$i64_i64")
        .expect("add$i64_i64");
    assert_eq!(int_spec.return_type, IrType::Int64);
    let flt_spec = specs
        .iter()
        .find(|f| f.name == "add$f64_f64")
        .expect("add$f64_f64");
    assert_eq!(flt_spec.return_type, IrType::Float64);
}

#[test]
fn range_loop_and_mandelbrot_unbox_inner_arithmetic() {
    let src = r#"
def mandelbrot_point(cx, cy, max_iter):
    x = 0.0
    y = 0.0
    for i in range(max_iter):
        x2 = x * x
        y2 = y * y
        if x2 + y2 > 4.0:
            return i
        y = 2.0 * x * y + cy
        x = x2 - y2 + cx
    return max_iter

print(mandelbrot_point(-0.5, 0.25, 100))
"#;
    let ir = compile_and_optimize(src);
    let spec = ir
        .functions
        .iter()
        .find(|f| f.name == "mandelbrot_point$f64_f64_i64")
        .unwrap_or_else(|| {
            panic!(
                "expected mandelbrot_point$f64_f64_i64:\n{}",
                dump_module(&ir)
            )
        });
    assert_eq!(spec.return_type, IrType::Int64);
    let dyn_ops = spec
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, IrOp::DynBinOp(_, _, _) | IrOp::DynCmp(_, _, _)))
        .count();
    assert_eq!(
        dyn_ops,
        0,
        "mandelbrot inner loop should have ZERO dynamic ops:\n{}",
        dump_module(&ir)
    );
}

#[test]
fn bigint_factorial_keeps_accumulator_dynamic_while_unboxing_counter() {
    let src = r#"
def fact(n):
    res = 1
    for i in range(1, n + 1):
        res = res * i
    return res

print(fact(100))
"#;
    let ir = compile_and_optimize(src);
    let spec = ir
        .functions
        .iter()
        .find(|f| f.name == "fact$i64")
        .expect("fact$i64 should specialize n: i64");
    let res_local = spec
        .locals
        .iter()
        .find(|l| l.name == "res")
        .expect("res local");
    assert_eq!(
        res_local.ty,
        IrType::Dyn,
        "res *= i must stay Dyn for arbitrary-precision BigInt safety!"
    );
    let i_local = spec.locals.iter().find(|l| l.name == "i").expect("i local");
    assert_eq!(
        i_local.ty,
        IrType::Int64,
        "loop counter i should unbox to Int64"
    );
}

#[test]
fn dynamic_type_changing_programs_join_safely_to_dyn() {
    let src = r#"
def dynamic_branch(flag):
    if flag:
        x = 10
    else:
        x = "hello"
    return x

def dynamic_loop(n):
    x = 0
    for i in range(n):
        if i == 2:
            x = "switched"
        elif i < 2:
            x = x + i
    return x

print(dynamic_branch(True), dynamic_branch(False), dynamic_loop(5))
"#;
    let ir = compile_and_optimize(src);
    let dl = ir
        .functions
        .iter()
        .find(|f| f.name == "dynamic_loop$i64")
        .expect("dynamic_loop$i64");
    let x_loc = dl.locals.iter().find(|l| l.name == "x").expect("x local");
    assert_eq!(x_loc.ty, IrType::Dyn);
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
fn grand_optimize_and_verify_all_python314_stdlib() {
    let stdlib_dir = Path::new("/usr/lib/python3.14");
    if !stdlib_dir.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_py_files(stdlib_dir, &mut files);
    assert!(files.len() > 500);

    let mut verified = 0usize;
    let mut specialized_total = 0usize;
    let mut blocks_before = 0usize;
    let mut blocks_after = 0usize;
    let mut failures = Vec::new();

    for path in &files {
        let bytes = std::fs::read(path).expect("read stdlib");
        let parsed = parse_bytes(&bytes, ParseOptions::for_version(PythonVersion::Py314));
        if parsed.has_errors() {
            continue;
        }
        let sema = analyze(&parsed.module, &parsed.interner);
        let mut ir = lower_module("stdlib", &parsed.module, &parsed.interner, &sema);
        blocks_before += ir.functions.iter().map(|f| f.blocks.len()).sum::<usize>();
        optimize_module(&mut ir);
        blocks_after += ir.functions.iter().map(|f| f.blocks.len()).sum::<usize>();
        specialized_total += ir.functions.iter().filter(|f| f.is_specialized).count();
        if let Err(errs) = verify_module(&ir) {
            failures.push(format!("{}: {}", path.display(), errs[0]));
        } else {
            verified += 1;
        }
    }

    assert!(
        failures.is_empty(),
        "Post-opt IR verification failed on {} stdlib files (first 5):\n{}",
        failures.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(verified, files.len());
    eprintln!(
        "Phase 4 Grand Opt Verified: {verified}/{} Python 3.14 stdlib files, {specialized_total} specialized clones, basic blocks compacted {blocks_before} -> {blocks_after} (0 errors!)",
        files.len()
    );
}
