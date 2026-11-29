//! Phase 17 Grand Verification Suite - Native C/C++ Binding Generator (`pyc-bindgen`):
//! 1. libclang header parsing of a custom C header plus real system headers (`zlib.h`, `math.h`)
//!    into signature models (typed scalars, `cstr`, zero-copy `buf_*`, `ptr`) with recorded skip
//!    reasons for variadic / `long double` / `va_list` declarations.
//! 2. Generated pyc-native stub modules compiled AOT (Cranelift and LLVM) calling real shared
//!    libraries through the unboxed `__pyc_native__` intrinsic, byte-for-byte equal to the
//!    generated ctypes reference module running on CPython 3.14.
//! 3. Call-boundary speedups over ctypes on marshalling-heavy workloads (scalar, `array('d')`
//!    buffers, zlib `crc32` over `bytes`, C strings), plus error paths (bad argument types,
//!    missing symbol / library).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_bindgen::{BindgenOptions, GeneratedBindings, NativeToken, generate_bindings};
use pyc_codegen::{AotOptions, CodegenBackend};
use pyc_linker::{LinkOptions, build_project_executable};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase17_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

const MATHLIB_C: &str = r#"
#include <stdint.h>
#include <string.h>
double add_mul(int a, double b) { return a * 2.0 + b; }
double dot(const double *a, const double *b, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
}
int64_t sum_i64(const int64_t *p, int n) {
    int64_t s = 0; for (int i = 0; i < n; i++) s += p[i]; return s;
}
const char *greet(void) { return "hello"; }
int count_char(const char *s, int c) {
    int n = 0; for (; *s; s++) if (*s == c) n++; return n;
}
void scale_inplace(double *a, int n, double k) { for (int i = 0; i < n; i++) a[i] *= k; }
_Bool is_even(int64_t x) { return (x & 1) == 0; }
uint32_t mix32(uint32_t a, uint8_t b) { return a * 2654435761u + b; }
"#;

const MATHLIB_H: &str = r#"
#include <stdint.h>
double add_mul(int a, double b);
double dot(const double *a, const double *b, int n);
int64_t sum_i64(const int64_t *p, int n);
const char *greet(void);
int count_char(const char *s, int c);
void scale_inplace(double *a, int n, double k);
_Bool is_even(int64_t x);
uint32_t mix32(uint32_t a, uint8_t b);
int printf_like(const char *fmt, ...);
"#;

struct Fixture {
    root: PathBuf,
    /// Directory holding `main.py` plus pyc-native stub modules.
    app: PathBuf,
    /// Directory holding `main.py` plus ctypes reference modules (for CPython).
    reference: PathBuf,
    mathlib: GeneratedBindings,
}

fn bind(opts: &BindgenOptions) -> GeneratedBindings {
    generate_bindings(opts)
        .unwrap_or_else(|e| panic!("bindgen failed for {}: {e}", opts.module_name))
}

fn build_fixture(tag: &str) -> Fixture {
    let root = fresh_dir(tag);
    let app = root.join("app");
    let reference = root.join("ref");
    fs::create_dir_all(&app).unwrap_or_else(|e| panic!("mkdir: {e}"));
    fs::create_dir_all(&reference).unwrap_or_else(|e| panic!("mkdir: {e}"));

    let c_path = root.join("mathlib.c");
    let h_path = root.join("mathlib.h");
    let so_path = root.join("libmathlib.so");
    fs::write(&c_path, MATHLIB_C).unwrap_or_else(|e| panic!("write c: {e}"));
    fs::write(&h_path, MATHLIB_H).unwrap_or_else(|e| panic!("write h: {e}"));
    let cc = Command::new("cc")
        .args(["-shared", "-fPIC", "-O2", "-o"])
        .arg(&so_path)
        .arg(&c_path)
        .output()
        .unwrap_or_else(|e| panic!("cc failed to start: {e}"));
    assert!(
        cc.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let mathlib = bind(&BindgenOptions {
        headers: vec![h_path],
        library: so_path.to_string_lossy().into_owned(),
        module_name: "mathlib".into(),
        ..BindgenOptions::default()
    });
    let zlib = bind(&BindgenOptions {
        headers: vec![PathBuf::from("/usr/include/zlib.h")],
        library: "libz.so.1".into(),
        module_name: "zlibn".into(),
        only: vec!["crc32".into(), "adler32".into(), "zlibVersion".into()],
        ..BindgenOptions::default()
    });
    let libm = bind(&BindgenOptions {
        headers: vec![PathBuf::from("/usr/include/math.h")],
        library: "libm.so.6".into(),
        module_name: "libm_native".into(),
        follow_includes: true,
        only: vec!["cos".into(), "pow".into(), "hypot".into(), "fabs".into()],
        ..BindgenOptions::default()
    });
    for (name, g) in [
        ("mathlib", &mathlib),
        ("zlibn", &zlib),
        ("libm_native", &libm),
    ] {
        fs::write(app.join(format!("{name}.py")), &g.pyc_module_src)
            .unwrap_or_else(|e| panic!("write pyc module: {e}"));
        fs::write(app.join(format!("{name}.pyi")), &g.pyi_src)
            .unwrap_or_else(|e| panic!("write pyi: {e}"));
        fs::write(reference.join(format!("{name}.py")), &g.ctypes_module_src)
            .unwrap_or_else(|e| panic!("write ctypes module: {e}"));
    }
    Fixture {
        root,
        app,
        reference,
        mathlib,
    }
}

fn run_cpython(dir: &Path, main_src: &str) -> (String, f64) {
    let main_py = dir.join("main.py");
    fs::write(&main_py, main_src).unwrap_or_else(|e| panic!("write main: {e}"));
    let t0 = Instant::now();
    let out = Command::new("/usr/bin/python3.14")
        .arg(&main_py)
        .current_dir(dir)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    let secs = t0.elapsed().as_secs_f64();
    assert!(
        out.status.success(),
        "CPython failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (String::from_utf8_lossy(&out.stdout).into_owned(), secs)
}

fn run_pyc(dir: &Path, main_src: &str, backend: CodegenBackend, tag: &str) -> (String, f64) {
    let main_py = dir.join("main.py");
    fs::write(&main_py, main_src).unwrap_or_else(|e| panic!("write main: {e}"));
    let exe = dir.join(format!("prog_{tag}"));
    let opts = LinkOptions {
        aot: AotOptions {
            backend,
            ..AotOptions::default()
        },
        search_paths: vec![dir.to_path_buf()],
        cache_dir: Some(dir.join(format!(".cache_{tag}"))),
        ..LinkOptions::default()
    };
    let rep = build_project_executable(&main_py, &exe, &opts)
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let t0 = Instant::now();
    let out = Command::new(&rep.exe_path)
        .current_dir(dir)
        .env("PYTHONPATH", dir)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    let secs = t0.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "compiled binary {tag} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, secs)
}

fn backend_name(b: CodegenBackend) -> &'static str {
    match b {
        CodegenBackend::Llvm => "llvm",
        _ => "clif",
    }
}

#[test]
fn phase17_header_parsing_models_and_skips() {
    let fx = build_fixture("model");
    let by_name = |n: &str| {
        fx.mathlib
            .functions
            .iter()
            .find(|f| f.symbol == n)
            .unwrap_or_else(|| panic!("function {n} not bound"))
    };
    assert_eq!(by_name("add_mul").signature(), "i32,f64->f64");
    assert_eq!(by_name("dot").signature(), "buf_f64,buf_f64,i32->f64");
    assert_eq!(by_name("sum_i64").signature(), "buf_i64,i32->i64");
    assert_eq!(by_name("greet").signature(), "->cstr");
    assert_eq!(by_name("count_char").signature(), "cstr,i32->i32");
    assert_eq!(
        by_name("scale_inplace").signature(),
        "buf_f64,i32,f64->void"
    );
    assert_eq!(by_name("is_even").signature(), "i64->bool");
    assert_eq!(by_name("mix32").signature(), "u32,u8->u32");
    assert_eq!(by_name("is_even").ret, NativeToken::Bool);
    let skipped: Vec<&str> = fx.mathlib.skipped.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        skipped,
        vec!["printf_like"],
        "variadic function must be skipped"
    );
    assert!(fx.mathlib.skipped[0].reason.contains("variadic"));
    assert!(
        fx.mathlib
            .pyi_src
            .contains("def add_mul(a: int, b: float) -> float: ...")
    );
    assert!(fx.mathlib.pyc_module_src.contains("__pyc_native__"));
    assert!(fx.mathlib.ctypes_module_src.contains("argtypes"));

    // Full real-world header: every non-variadic zlib prototype must map or be explained.
    let zlib_all = bind(&BindgenOptions {
        headers: vec![PathBuf::from("/usr/include/zlib.h")],
        library: "z".into(),
        module_name: "zlib_all".into(),
        ..BindgenOptions::default()
    });
    assert!(
        zlib_all.functions.len() >= 60,
        "expected >= 60 zlib functions, got {}",
        zlib_all.functions.len()
    );
    let crc = zlib_all
        .functions
        .iter()
        .find(|f| f.symbol == "crc32")
        .unwrap_or_else(|| panic!("crc32 missing"));
    assert_eq!(crc.signature(), "u64,buf_u8,u32->u64");
    let skip_names: Vec<&str> = zlib_all.skipped.iter().map(|s| s.name.as_str()).collect();
    assert!(skip_names.contains(&"gzprintf"), "gzprintf is variadic");
    assert!(
        zlib_all.warnings.is_empty(),
        "clang errors: {:?}",
        zlib_all.warnings
    );
    eprintln!(
        "[Phase 17 Header Parsing] mathlib.h: {} bound, {} skipped | zlib.h: {} bound, {} skipped",
        fx.mathlib.functions.len(),
        fx.mathlib.skipped.len(),
        zlib_all.functions.len(),
        zlib_all.skipped.len()
    );

    // Umbrella header: `long double` variants are skipped with a reason, `double` ones bound.
    let libm_all = bind(&BindgenOptions {
        headers: vec![PathBuf::from("/usr/include/math.h")],
        library: "libm.so.6".into(),
        module_name: "libm_all".into(),
        follow_includes: true,
        only: vec!["cos".into(), "cosl".into()],
        ..BindgenOptions::default()
    });
    assert_eq!(libm_all.functions.len(), 1);
    assert_eq!(libm_all.functions[0].signature(), "f64->f64");
    assert!(libm_all.skipped.iter().any(|s| s.name == "cosl"));
    let _ = fs::remove_dir_all(&fx.root);
}

const PARITY_MAIN: &str = r#"
import array
import mathlib
import zlibn
import libm_native
from mathlib import mix32 as mix
from zlibn import adler32

def show(label, value):
    print(label, value)

show("add_mul", mathlib.add_mul(3, 1.5))
a = array.array('d', [1.0, 2.0, 3.0])
b = array.array('d', [4.0, 5.0, 6.0])
show("dot", mathlib.dot(a, b, 3))
show("sum_i64", mathlib.sum_i64(array.array('q', [1, 2, 3, 4, 5]), 5))
show("greet", mathlib.greet())
show("count_char", mathlib.count_char("banana", 97))
show("is_even", (mathlib.is_even(4), mathlib.is_even(7)))
mathlib.scale_inplace(a, 3, 2.0)
show("scale", list(a))
show("mix32", mathlib.mix32(4000000000, 200))
show("mix32 from-import", mix(7, 9))
data = b"The quick brown fox jumps over the lazy dog"
show("crc32", zlibn.crc32(0, data, len(data)))
show("adler32", zlibn.adler32(1, data, len(data)))
show("adler32 from-import", adler32(1, b"abc", 3))
show("zver", zlibn.zlibVersion()[0])
show("cos", libm_native.cos(0.0))
show("pow", libm_native.pow(2.0, 10.0))
show("hypot", libm_native.hypot(3.0, 4.0))
show("fabs", libm_native.fabs(-2.5))
try:
    mathlib.add_mul("x", 1.0)
except TypeError:
    print("TypeError add_mul")
try:
    mathlib.dot(1.5, 2.5, 1)
except TypeError:
    print("TypeError dot")
total = 0.0
for i in range(200):
    total += mathlib.add_mul(i, 0.25)
show("loop", total)
"#;

#[test]
fn phase17_native_modules_match_ctypes_reference_on_both_backends() {
    let fx = build_fixture("parity");
    let (expected, _) = run_cpython(&fx.reference, PARITY_MAIN);
    assert!(
        expected.contains("crc32 1095738169"),
        "unexpected reference: {expected}"
    );
    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let tag = format!("parity_{}", backend_name(backend));
        let (got, _) = run_pyc(&fx.app, PARITY_MAIN, backend, &tag);
        assert_eq!(
            got,
            expected,
            "{} native/ctypes output mismatch",
            backend_name(backend)
        );
    }
    let _ = fs::remove_dir_all(&fx.root);
}

const BENCH_SCALAR: &str = r#"
import mathlib

def run(n):
    t = 0.0
    for i in range(n):
        t += mathlib.add_mul(i & 1023, 0.5)
    return t

print("scalar", run(2000000))
"#;

const BENCH_BUFFER: &str = r#"
import array
import mathlib

def run(n):
    a = array.array('d', [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
    b = array.array('d', [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    t = 0.0
    for i in range(n):
        t += mathlib.dot(a, b, 8)
    return t

print("buffer", run(500000))
"#;

const BENCH_LIST: &str = r#"
import mathlib

def run(n):
    a = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    t = 0.0
    for i in range(n):
        t += mathlib.dot(a, b, 8)
    return t

print("list", run(500000))
"#;

const BENCH_CRC: &str = r#"
import zlibn

def run(n):
    data = b"0123456789abcdef0123456789abcdef"
    crc = 0
    for i in range(n):
        crc = zlibn.crc32(crc, data, 32)
    return crc

print("crc32", run(500000))
"#;

const BENCH_CSTR: &str = r#"
import mathlib

def run(n):
    s = "banana-bandana-cabana"
    t = 0
    for i in range(n):
        t += mathlib.count_char(s, 97)
    return t

print("cstr", run(500000))
"#;

#[test]
fn phase17_call_boundary_speedup_over_ctypes() {
    let fx = build_fixture("bench");
    let mut ratios: Vec<(&str, f64, f64, f64, f64)> = Vec::new();
    for (name, src, min_speedup) in [
        ("scalar add_mul x2M", BENCH_SCALAR, 10.0),
        // `array.array` objects come from the CPython-ABI extension bridge, so each call pays a
        // foreign `PyObject_GetBuffer`; the call boundary itself is still no slower than ctypes.
        ("array.array dot(8) x500K", BENCH_BUFFER, 1.0),
        ("list dot(8) x500K", BENCH_LIST, 2.0),
        ("zlib crc32(32B) x500K", BENCH_CRC, 5.0),
        ("cstr count_char x500K", BENCH_CSTR, 3.0),
    ] {
        let (expected, cpy) = run_cpython(&fx.reference, src);
        let (clif_out, clif) = run_pyc(&fx.app, src, CodegenBackend::Cranelift, "bench_clif");
        assert_eq!(clif_out, expected, "{name}: Cranelift output mismatch");
        let (llvm_out, llvm) = run_pyc(&fx.app, src, CodegenBackend::Llvm, "bench_llvm");
        assert_eq!(llvm_out, expected, "{name}: LLVM output mismatch");
        eprintln!(
            "[Phase 17 {name}] ctypes/CPython: {cpy:.4}s | pyc Cranelift: {clif:.4}s | pyc LLVM: {llvm:.4}s | speedup: {:.1}x / {:.1}x",
            cpy / clif.max(1e-6),
            cpy / llvm.max(1e-6)
        );
        ratios.push((name, cpy, clif, llvm, min_speedup));
    }
    let _ = fs::remove_dir_all(&fx.root);
    for (name, cpy, clif, llvm, min_speedup) in &ratios {
        let best = clif.min(*llvm);
        assert!(
            cpy / best.max(1e-6) >= *min_speedup,
            "{name}: expected >= {min_speedup}x over ctypes, got {:.2}x",
            cpy / best.max(1e-6)
        );
    }
}

#[test]
fn phase17_error_paths_missing_symbol_and_library() {
    let root = fresh_dir("errors");
    let src = r#"
def missing_symbol():
    return __pyc_native__("libm.so.6", "definitely_not_a_symbol", "f64->f64", 1.0)

def missing_library():
    return __pyc_native__("libdefinitely_missing_pyc.so", "cos", "f64->f64", 1.0)

def bad_arg():
    return __pyc_native__("libm.so.6", "cos", "f64->f64", "text")

ok = __pyc_native__("libm.so.6", "cos", "f64->f64", 0.0)
print("ok", ok)
for fn in (missing_symbol, missing_library, bad_arg):
    try:
        fn()
        print("no error", fn.__name__)
    except Exception as e:
        print(fn.__name__, type(e).__name__)
"#;
    let (out, _) = run_pyc(&root, src, CodegenBackend::Cranelift, "errors");
    let _ = fs::remove_dir_all(&root);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.first().copied(), Some("ok 1.0"), "output: {out}");
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("missing_symbol ") && !l.contains("no error")),
        "missing symbol must raise: {out}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("missing_library ") && !l.contains("no error")),
        "missing library must raise: {out}"
    );
    assert!(
        lines.iter().any(|l| l.trim() == "bad_arg TypeError"),
        "bad argument must raise TypeError: {out}"
    );
}

const SHADOW_MAIN: &str = r#"
import mathlib

class Fake:
    def add_mul(self, a, b):
        return "fake"

def through_param(mathlib):
    return mathlib.add_mul(1, 2.0)

def through_local():
    mathlib = Fake()
    return mathlib.add_mul(1, 2.0)

print(through_param(Fake()))
print(through_local())
print(mathlib.add_mul(1, 2.0))
try:
    mathlib.add_mul(1)
except TypeError:
    print("TypeError arity")
try:
    mathlib.add_mul(1, 2.0, 3)
except TypeError:
    print("TypeError arity high")
"#;

#[test]
fn phase17_stub_inlining_respects_shadowing_and_arity() {
    let fx = build_fixture("shadow");
    let (expected, _) = run_cpython(&fx.reference, SHADOW_MAIN);
    assert_eq!(
        expected,
        "fake\nfake\n4.0\nTypeError arity\nTypeError arity high\n"
    );
    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let tag = format!("shadow_{}", backend_name(backend));
        let (got, _) = run_pyc(&fx.app, SHADOW_MAIN, backend, &tag);
        assert_eq!(
            got,
            expected,
            "{} shadowing/arity mismatch",
            backend_name(backend)
        );
    }
    let _ = fs::remove_dir_all(&fx.root);
}
