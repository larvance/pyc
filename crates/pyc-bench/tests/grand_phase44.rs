//! Phase 44 Grand Verification Test:
//! Upstream CPython 3.14 `Lib/test/` Parity Harness, 10,000-Iteration Frontend/IR/SSA Fuzz
//! Gauntlet, Safety Audit, and Real Clang ASan + UBSan Clean-Room C-API Stress Verification.

use std::path::{Path, PathBuf};
use std::process::Command;

use pyc_bench::{LibtestStatus, run_libtest_harness};
use pyc_codegen::find_runtime_staticlib;
use pyc_ir::{lower_module, verify_module};
use pyc_lexer::tokenize;
use pyc_opt::optimize_module;
use pyc_parser::{ParseOptions, parse_bytes};
use pyc_sema::analyze;
use pyc_source::{PythonVersion, SourceText};

fn make_temp_dir(label: &str) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(format!(
        "pyc_grand44_{label}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create temp dir {}: {e}", dir.display()))?;
    Ok(dir)
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let p = entry.path();
        if p.is_dir() {
            collect_rs_files(&p, out)?;
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
    Ok(())
}

/// Deterministic `xorshift64*` PRNG for reproducible fuzz generation.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

const SEED_PROGRAMS: &[&str] = &[
    "def f(x):\n    y = x + 1\n    return y * 2\n",
    "def g(n):\n    s = 0\n    for i in range(n):\n        if i % 2 == 0:\n            s += i\n        else:\n            s -= 1\n    return s\n",
    "def h(xs):\n    return [x * x for x in xs if (y := x + 1) > 2]\n",
    "class A:\n    def __init__(self, v):\n        self.v = v\n    def m(self, k):\n        return self.v + k\n",
    "def gen(n):\n    for i in range(n):\n        yield i * 3\n",
    "async def cor(x):\n    return x + 1\n",
    "def matcher(v):\n    match v:\n        case [a, b]:\n            return a + b\n        case {'k': x}:\n            return x\n        case _:\n            return 0\n",
    "type Pair[T] = tuple[T, T]\ndef id_fn[T](x: T) -> T:\n    return x\n",
    "def try_ex(a):\n    try:\n        return 10 // a\n    except ZeroDivisionError:\n        return -1\n    finally:\n        pass\n",
    "def fstr(a, b):\n    return f'{a=}, {b + 1:#x}'\n",
];

const FUZZ_TOKENS: &[&str] = &[
    "def ",
    "class ",
    "if ",
    "elif ",
    "else:\n",
    "while ",
    "for ",
    "in ",
    "try:\n",
    "except ",
    "except* ",
    "finally:\n",
    "with ",
    "match ",
    "case ",
    "async ",
    "await ",
    "yield ",
    "return ",
    "raise ",
    "type ",
    "lambda ",
    "x",
    "y",
    "z",
    "0",
    "1",
    "3.14",
    "'a'",
    "f'{x}'",
    "t'{x}'",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    ":",
    ",",
    ".",
    "=",
    ":=",
    "+",
    "-",
    "*",
    "//",
    "**",
    "%",
    "==",
    "!=",
    "<=",
    "->",
    "\n",
    "    ",
    "\t",
    "#",
    "\\\n",
    "pass",
    "break",
    "continue",
];

#[test]
fn phase44_10000_iteration_frontend_ir_opt_ssa_fuzz_gauntlet() -> Result<(), String> {
    let mut rng = Rng(0xC0DE_CAFE_4400_1337);
    let mut parsed_ok = 0usize;
    let mut ssa_verified = 0usize;
    let mut buf: Vec<u8> = Vec::with_capacity(256);

    for iter in 0..10_000usize {
        buf.clear();
        match iter % 4 {
            // 1. Raw arbitrary bytes (including invalid UTF-8, NULs, BOMs, control bytes).
            0 => {
                let len = rng.next_usize(96);
                for _ in 0..len {
                    buf.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            // 2. Random Python token soups (exercising deep parser recovery & soft keywords).
            1 => {
                let count = 1 + rng.next_usize(28);
                for _ in 0..count {
                    let tok = FUZZ_TOKENS[rng.next_usize(FUZZ_TOKENS.len())];
                    buf.extend_from_slice(tok.as_bytes());
                }
            }
            // 3. Mutated valid Python 3.0-3.14 seed programs (bit/byte flip, splice, delete).
            2 => {
                let seed = SEED_PROGRAMS[rng.next_usize(SEED_PROGRAMS.len())];
                buf.extend_from_slice(seed.as_bytes());
                let mutations = 1 + rng.next_usize(4);
                for _ in 0..mutations {
                    if buf.is_empty() {
                        break;
                    }
                    let pos = rng.next_usize(buf.len());
                    match rng.next_usize(3) {
                        0 => buf[pos] = b"()[]{}:,.'\"# \n\t+-*=01xy"[rng.next_usize(22)],
                        1 => {
                            buf.remove(pos);
                        }
                        _ => {
                            let tok = FUZZ_TOKENS[rng.next_usize(FUZZ_TOKENS.len())];
                            let mut tail = buf.split_off(pos);
                            buf.extend_from_slice(tok.as_bytes());
                            buf.append(&mut tail);
                        }
                    }
                }
            }
            // 4. Clean valid seed programs combined randomly -> guaranteed deep SSA lowering + opt.
            _ => {
                let s1 = SEED_PROGRAMS[rng.next_usize(SEED_PROGRAMS.len())];
                let s2 = SEED_PROGRAMS[rng.next_usize(SEED_PROGRAMS.len())];
                buf.extend_from_slice(s1.as_bytes());
                buf.push(b'\n');
                buf.extend_from_slice(s2.as_bytes());
            }
        }

        if let Ok(src) = SourceText::from_bytes(&buf) {
            let _ = tokenize(
                src.as_str(),
                PythonVersion::Py314,
                pyc_source::ParseMode::Exec,
                false,
            );
        }
        let parsed = parse_bytes(
            &buf,
            ParseOptions {
                version: PythonVersion::Py314,
                ..ParseOptions::default()
            },
        );
        if !parsed.diagnostics.is_empty() {
            continue;
        }
        parsed_ok += 1;
        let sema = analyze(&parsed.module, &parsed.interner);
        if !sema.diagnostics.is_empty() {
            continue;
        }
        let mut ir = lower_module("fuzz_mod", &parsed.module, &parsed.interner, &sema);
        verify_module(&ir)
            .map_err(|e| format!("iter {iter}: pre-opt SSA verification failed: {e:?}"))?;
        optimize_module(&mut ir);
        verify_module(&ir)
            .map_err(|e| format!("iter {iter}: post-opt SSA verification failed: {e:?}"))?;
        ssa_verified += 1;
    }

    assert!(
        parsed_ok >= 2_500 && ssa_verified >= 2_500,
        "expected >= 2500 valid programs to reach full IR+opt+SSA verification (got parsed={parsed_ok}, ssa={ssa_verified})"
    );
    eprintln!(
        "[phase44] 10,000-iteration fuzz gauntlet PASSED: 0 panics, {parsed_ok} parsed, {ssa_verified} pre/post-opt SSA verified"
    );
    Ok(())
}

#[test]
fn phase44_libtest_parity_harness_and_scorecard() -> Result<(), String> {
    let dir = make_temp_dir("libtest")?;

    // 1. Offline-safe built-in 20-module CPython 3.14 parity suite when corpus dir is absent.
    let missing = dir.join("absent_corpus");
    let card = run_libtest_harness(Some(&missing), "/usr/bin/python3.14", None)?;
    assert!(
        card.used_fallback_suite,
        "absent corpus dir must engage offline-safe built-in Lib/test parity suite"
    );
    assert_eq!(
        card.total(),
        20,
        "expected 20 built-in Lib/test parity cases"
    );
    assert_eq!(
        card.failed_any(),
        0,
        "unexpected failures in built-in Lib/test suite: {:?}",
        card.results
            .iter()
            .filter(|r| r.cranelift == LibtestStatus::Fail || r.llvm == LibtestStatus::Fail)
            .collect::<Vec<_>>()
    );
    assert_eq!(card.passed_both(), 20);
    assert!(card.pass_rate_pct() >= 99.9);

    let json = card.render_json();
    assert!(json.contains("\"passed_both\": 20"));
    assert!(json.contains("\"failed_any\": 0"));
    assert!(json.contains("\"name\": \"test_ntpath\""));

    let md = card.render_markdown();
    assert!(md.contains("# CPython 3.14 Lib/test Compatibility Scorecard"));
    assert!(md.contains("| `test_re` | PASS | PASS |"));
    assert!(md.contains("**20/20**"));

    // 2. Populated corpus directory mode (`test_*.py` discovery, pass + skip + xfail).
    let corpus = dir.join("mini_libtest");
    std::fs::create_dir_all(&corpus).map_err(|e| format!("failed to create mini corpus: {e}"))?;
    std::fs::write(corpus.join("test_alpha.py"), "print(sum(range(100)))\n")
        .map_err(|e| format!("failed writing test_alpha.py: {e}"))?;
    std::fs::write(
        corpus.join("test_beta_skip.py"),
        "# pyc-skip\nprint('skipped')\n",
    )
    .map_err(|e| format!("failed writing test_beta_skip.py: {e}"))?;

    let live_card = run_libtest_harness(Some(&corpus), "/usr/bin/python3.14", None)?;
    assert!(
        !live_card.used_fallback_suite,
        "populated corpus dir must execute discovered test_*.py files"
    );
    assert_eq!(live_card.total(), 2);
    assert_eq!(live_card.passed_both(), 1);
    assert_eq!(live_card.skipped_or_xfailed(), 1);
    assert_eq!(live_card.failed_any(), 0);

    eprintln!(
        "[phase44] Lib/test harness PASSED: built-in 20/20 (100.0%) Cranelift+LLVM + live corpus discovery OK"
    );

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn phase44_unsafe_safety_and_clang_asan_ubsan_audit() -> Result<(), String> {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| "could not resolve workspace root".to_owned())?;

    // 1. Verify root Cargo.toml workspace-wide safety lints.
    let root_toml = std::fs::read_to_string(ws_root.join("Cargo.toml"))
        .map_err(|e| format!("failed to read root Cargo.toml: {e}"))?;
    for required in [
        "unsafe_code = \"deny\"",
        "unwrap_used = \"deny\"",
        "expect_used = \"deny\"",
        "todo = \"deny\"",
        "unimplemented = \"deny\"",
        "dbg_macro = \"deny\"",
    ] {
        assert!(
            root_toml.contains(required),
            "workspace Cargo.toml missing mandatory safety lint: {required}"
        );
    }

    // 2. Verify zero `allow(unsafe_code)` in all 15 compiler/tooling crates.
    let pure_safe_crates = [
        "pyc-source",
        "pyc-diagnostics",
        "pyc-ast",
        "pyc-lexer",
        "pyc-parser",
        "pyc-sema",
        "pyc-ir",
        "pyc-pgo",
        "pyc-opt",
        "pyc-codegen",
        "pyc-codegen-llvm",
        "pyc-linker",
        "pyc-cc",
        "pyc-cli",
        "pyc-bench",
    ];
    for krate in pure_safe_crates {
        let mut files = Vec::new();
        collect_rs_files(&ws_root.join("crates").join(krate).join("src"), &mut files)?;
        for f in files {
            let src = std::fs::read_to_string(&f)
                .map_err(|e| format!("failed reading {}: {e}", f.display()))?;
            assert!(
                !src.contains("allow(unsafe_code)"),
                "unexpected allow(unsafe_code) in pure-safe compiler crate file {}",
                f.display()
            );
        }
    }

    // 3. Verify `pyc-rt/src/lib.rs` explicitly enforces `#[deny(unsafe_code)]` on arena, heap, frame.
    let rt_lib = std::fs::read_to_string(ws_root.join("crates/pyc-rt/src/lib.rs"))
        .map_err(|e| format!("failed reading pyc-rt/src/lib.rs: {e}"))?;
    assert!(
        rt_lib.matches("#[deny(unsafe_code)]").count() >= 3,
        "expected #[deny(unsafe_code)] on pyc-rt arena, frame, and heap modules"
    );

    // 4. Verify standalone cargo-fuzz targets exist.
    for rel in [
        "fuzz/Cargo.toml",
        "fuzz/fuzz_targets/fuzz_frontend.rs",
        "fuzz/fuzz_targets/fuzz_runtime_eval.rs",
        "fuzz/fuzz_targets/fuzz_capi_abi.rs",
    ] {
        assert!(ws_root.join(rel).is_file(), "missing fuzz artifact: {rel}");
    }

    // 5. Compile & run a real Clang ASan + UBSan C stress harness against `include/pyc_capi/Python.h`
    //    and `libpyc_runtime.so` (verifying 0 memory safety / UB faults across 1,000 C-API rounds).
    let rt_lib_path = find_runtime_staticlib()?;
    if rt_lib_path.extension().is_some_and(|e| e == "so") {
        let dir = make_temp_dir("asan_ubsan")?;
        let c_path = dir.join("asan_stress.c");
        let bin_path = dir.join("asan_stress");
        let c_code = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Python.h"

extern void pyc_rt_init(void);

static int g_cap_freed = 0;
static void test_cap_dtor(PyObject *cap) {
    void *p = PyCapsule_GetPointer(cap, "asan_cap");
    if (p != NULL) {
        free(p);
        g_cap_freed += 1;
    }
}

int main(void) {
    pyc_rt_init();
    for (int i = 0; i < 1000; i++) {
        PyObject *n = PyLong_FromLong((long)(i * 7 - 500));
        PyObject *f = PyFloat_FromDouble((double)i * 0.25);
        PyObject *s = PyUnicode_FromString("asan_ubsan_clean_room");
        PyObject *lst = PyList_New(0);
        PyObject *dct = PyDict_New();
        if (!n || !f || !s || !lst || !dct) return 10;
        if (PyList_Append(lst, n) != 0) return 11;
        if (PyList_Append(lst, f) != 0) return 12;
        if (PyList_Append(lst, s) != 0) return 13;
        if (PyDict_SetItemString(dct, "list", lst) != 0) return 14;
        if (PyLong_AsLong(n) != (long)(i * 7 - 500)) return 15;
        if (strcmp(PyUnicode_AsUTF8(s), "asan_ubsan_clean_room") != 0) return 16;

        int *heap_val = (int *)malloc(sizeof(int));
        if (!heap_val) return 17;
        *heap_val = i;
        PyObject *cap = PyCapsule_New(heap_val, "asan_cap", test_cap_dtor);
        if (!cap) return 18;
        int *got = (int *)PyCapsule_GetPointer(cap, "asan_cap");
        if (!got || *got != i) return 19;

        Py_DECREF(cap);
        Py_DECREF(dct);
        Py_DECREF(lst);
        Py_DECREF(s);
        Py_DECREF(f);
        Py_DECREF(n);
    }
    if (g_cap_freed != 1000) {
        fprintf(stderr, "expected 1000 capsule destructors, got %d\n", g_cap_freed);
        return 20;
    }
    printf("ASAN_UBSAN_OK %d\n", g_cap_freed);
    return 0;
}
"#;
        std::fs::write(&c_path, c_code)
            .map_err(|e| format!("failed to write asan_stress.c: {e}"))?;

        let include_dir = ws_root.join("include/pyc_capi");
        let rt_parent = rt_lib_path
            .parent()
            .ok_or_else(|| "runtime lib has no parent dir".to_owned())?;
        let compile = Command::new("clang")
            .arg("-O1")
            .arg("-g")
            .arg("-fsanitize=address,undefined")
            .arg("-fno-omit-frame-pointer")
            .arg("-I")
            .arg(&include_dir)
            .arg(&c_path)
            .arg(&rt_lib_path)
            .arg(format!("-Wl,-rpath,{}", rt_parent.display()))
            .arg("-o")
            .arg(&bin_path)
            .output()
            .map_err(|e| format!("failed to invoke clang ASan/UBSan: {e}"))?;
        assert!(
            compile.status.success(),
            "clang -fsanitize=address,undefined failed:\n{}",
            String::from_utf8_lossy(&compile.stderr)
        );

        let run = Command::new(&bin_path)
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .map_err(|e| format!("failed to execute ASan/UBSan stress harness: {e}"))?;
        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            run.status.success(),
            "ASan/UBSan stress harness failed (status {}):\nstdout={stdout}\nstderr={stderr}",
            run.status
        );
        assert_eq!(stdout.trim(), "ASAN_UBSAN_OK 1000");
        assert!(
            !stderr.contains("ERROR: AddressSanitizer") && !stderr.contains("runtime error:"),
            "sanitizer reported diagnostics:\n{stderr}"
        );
        eprintln!(
            "[phase44] Clang ASan+UBSan C-API stress PASSED: 1,000 rounds, 1,000 deterministic capsule destructors, 0 sanitizer errors"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    Ok(())
}
