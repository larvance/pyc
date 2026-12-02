//! Phase 44 Continuous CPython 3.14 `Lib/test/` Parity Harness & Scorecard Generator.
//!
//! Supports two modes:
//! 1. **Upstream `Lib/test/` corpus mode**: when `.pyc_corpus/cpython-3.14/Lib/test/` (or a custom
//!    `--libtest-dir <DIR>`) exists and contains `test_*.py` files, compiles and runs each test on
//!    both Cranelift and LLVM `-O3`, diffing behavior against `/usr/bin/python3.14`.
//! 2. **Offline-safe built-in parity mode**: when `.pyc_corpus/` is absent, runs a self-contained
//!    20-module CPython 3.14 `Lib/test/`-derived differential suite across Cranelift and LLVM `-O3`
//!    so CI and `cargo test --workspace` remain 100% offline-safe and deterministic.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use pyc_codegen::{AotOptions, CodegenBackend};
use pyc_linker::{LinkOptions, build_project_executable};

use crate::fresh_work_dir;

/// Outcome classification for a single `Lib/test` case on one backend.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum LibtestStatus {
    Pass,
    Fail,
    Skip,
    XFail,
}

impl LibtestStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Skip => "SKIP",
            Self::XFail => "XFAIL",
        }
    }
}

/// Per-file differential test result across Cranelift and LLVM `-O3`.
#[derive(Clone, Debug)]
pub struct LibtestCaseResult {
    pub name: String,
    pub source: String,
    pub cranelift: LibtestStatus,
    pub llvm: LibtestStatus,
    pub cranelift_ms: f64,
    pub llvm_ms: f64,
    pub detail: Option<String>,
}

/// Aggregated scorecard produced by [`run_libtest_harness`].
#[derive(Clone, Debug)]
pub struct LibtestScorecard {
    pub corpus_dir: PathBuf,
    pub used_fallback_suite: bool,
    pub python_bin: String,
    pub results: Vec<LibtestCaseResult>,
}

impl LibtestScorecard {
    pub fn total(&self) -> usize {
        self.results.len()
    }

    pub fn passed_both(&self) -> usize {
        self.results
            .iter()
            .filter(|r| r.cranelift == LibtestStatus::Pass && r.llvm == LibtestStatus::Pass)
            .count()
    }

    pub fn failed_any(&self) -> usize {
        self.results
            .iter()
            .filter(|r| r.cranelift == LibtestStatus::Fail || r.llvm == LibtestStatus::Fail)
            .count()
    }

    pub fn skipped_or_xfailed(&self) -> usize {
        self.results
            .iter()
            .filter(|r| {
                matches!(r.cranelift, LibtestStatus::Skip | LibtestStatus::XFail)
                    || matches!(r.llvm, LibtestStatus::Skip | LibtestStatus::XFail)
            })
            .count()
    }

    pub fn pass_rate_pct(&self) -> f64 {
        let active = self.results.len().saturating_sub(self.skipped_or_xfailed());
        if active == 0 {
            100.0
        } else {
            (self.passed_both() as f64 / active as f64) * 100.0
        }
    }

    /// Renders a machine-readable JSON compatibility scorecard (zero external JSON deps).
    pub fn render_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        let _ = writeln!(
            out,
            "  \"corpus_dir\": \"{}\",",
            json_escape(&self.corpus_dir.display().to_string())
        );
        let _ = writeln!(
            out,
            "  \"used_fallback_suite\": {},",
            self.used_fallback_suite
        );
        let _ = writeln!(
            out,
            "  \"python_bin\": \"{}\",",
            json_escape(&self.python_bin)
        );
        let _ = writeln!(out, "  \"total\": {},", self.total());
        let _ = writeln!(out, "  \"passed_both\": {},", self.passed_both());
        let _ = writeln!(out, "  \"failed_any\": {},", self.failed_any());
        let _ = writeln!(
            out,
            "  \"skipped_or_xfailed\": {},",
            self.skipped_or_xfailed()
        );
        let _ = writeln!(out, "  \"pass_rate_pct\": {:.2},", self.pass_rate_pct());
        out.push_str("  \"cases\": [\n");
        for (idx, r) in self.results.iter().enumerate() {
            let comma = if idx + 1 < self.results.len() {
                ","
            } else {
                ""
            };
            let detail_json = match &r.detail {
                Some(d) => format!("\"{}\"", json_escape(d)),
                None => "null".to_owned(),
            };
            let _ = writeln!(
                out,
                "    {{\"name\": \"{}\", \"cranelift\": \"{}\", \"llvm\": \"{}\", \"cranelift_ms\": {:.2}, \"llvm_ms\": {:.2}, \"detail\": {detail_json}}}{comma}",
                json_escape(&r.name),
                r.cranelift.as_str(),
                r.llvm.as_str(),
                r.cranelift_ms,
                r.llvm_ms,
            );
        }
        out.push_str("  ]\n}\n");
        out
    }

    /// Renders a Markdown compatibility scorecard table suitable for CI summaries.
    pub fn render_markdown(&self) -> String {
        let mut out = String::new();
        let mode = if self.used_fallback_suite {
            "built-in CPython 3.14 Lib/test parity suite (offline-safe fallback)"
        } else {
            "upstream CPython Lib/test corpus"
        };
        let _ = writeln!(out, "# CPython 3.14 Lib/test Compatibility Scorecard\n");
        let _ = writeln!(out, "- Mode: {mode}");
        let _ = writeln!(out, "- Corpus path: `{}`", self.corpus_dir.display());
        let _ = writeln!(
            out,
            "- Summary: **{}/{}** passed both backends ({:.1}%), **{}** failed, **{}** skipped/xfailed\n",
            self.passed_both(),
            self.total(),
            self.pass_rate_pct(),
            self.failed_any(),
            self.skipped_or_xfailed()
        );
        out.push_str("| Test | Cranelift | LLVM -O3 | Cranelift (ms) | LLVM (ms) |\n");
        out.push_str("|---|---|---|---:|---:|\n");
        for r in &self.results {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {:.1} | {:.1} |",
                r.name,
                r.cranelift.as_str(),
                r.llvm.as_str(),
                r.cranelift_ms,
                r.llvm_ms
            );
        }
        out
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

struct BuiltinLibtestCase {
    name: &'static str,
    code: &'static str,
}

const BUILTIN_LIBTEST_CASES: &[BuiltinLibtestCase] = &[
    BuiltinLibtestCase {
        name: "test_int",
        code: "print((1 << 100) + (1 << 99), (-7) // 2, (-7) % 2, pow(3, 20, 97), int('ff', 16), bin(42))",
    },
    BuiltinLibtestCase {
        name: "test_float",
        code: "import math\nprint(round(3.14159, 3), math.isfinite(1.5), math.isinf(float('inf')), math.isnan(float('nan')), 1.5.as_integer_ratio())",
    },
    BuiltinLibtestCase {
        name: "test_str",
        code: "s = '  Hello, Python 3.14!  '\nprint(s.strip().lower(), s.strip().upper(), 'a-b-c'.split('-'), ','.join(['x', 'y', 'z']), 'abc'.replace('b', 'BB'))",
    },
    BuiltinLibtestCase {
        name: "test_list",
        code: "a = [3, 1, 4, 1, 5, 9]\na.sort()\na.append(2)\na[1:3] = [7, 8]\nprint(a, a[::-1], len(a))",
    },
    BuiltinLibtestCase {
        name: "test_dict",
        code: "d = {'a': 1, 'b': 2}\nd |= {'b': 20, 'c': 3}\nprint(sorted(d.items()), d.get('z', 99), d.pop('a'), len(d))",
    },
    BuiltinLibtestCase {
        name: "test_set",
        code: "a = {1, 2, 3, 4}\nb = {3, 4, 5}\nprint(sorted(a | b), sorted(a & b), sorted(a - b), sorted(a ^ b))",
    },
    BuiltinLibtestCase {
        name: "test_slice",
        code: "xs = list(range(12))\nprint(xs[2:9:2], xs[-3:], xs[::-3], tuple(xs)[1:5])",
    },
    BuiltinLibtestCase {
        name: "test_exceptions",
        code: "out = []\ntry:\n    try:\n        raise ValueError('inner')\n    except ValueError as e:\n        out.append(str(e))\n        raise KeyError('outer') from e\nexcept KeyError as k:\n    out.append(type(k.__cause__).__name__)\nfinally:\n    out.append('done')\nprint(out)",
    },
    BuiltinLibtestCase {
        name: "test_generators",
        code: "def fibs(n):\n    a, b = 0, 1\n    for _ in range(n):\n        yield a\n        a, b = b, a + b\nprint(list(fibs(10)), sum(x * x for x in range(10) if x % 2 == 1))",
    },
    BuiltinLibtestCase {
        name: "test_closures",
        code: "def make_acc(start):\n    total = start\n    def add(x):\n        nonlocal total\n        total += x\n        return total\n    return add\nf = make_acc(10)\nprint(f(3), f(7), f(-5))",
    },
    BuiltinLibtestCase {
        name: "test_decorators",
        code: "def trace(fn):\n    def wrap(x):\n        return fn(x) * 2 + 1\n    return wrap\n@trace\ndef inc(v):\n    return v + 1\nprint(inc(5), inc(10))",
    },
    BuiltinLibtestCase {
        name: "test_classes",
        code: "class Base:\n    def __init__(self, x):\n        self.x = x\n    def val(self):\n        return self.x\nclass Sub(Base):\n    def val(self):\n        return super().val() * 3\nprint(Sub(7).val(), isinstance(Sub(1), Base), issubclass(Sub, Base))",
    },
    BuiltinLibtestCase {
        name: "test_re",
        code: "import re\nm = re.search(r'(?P<k>[a-z]+)=(?P<v>\\d+)', 'x=10 y=25')\nprint(m.group('k'), m.group('v'), re.findall(r'\\d+', 'a1b22c333'), re.sub(r'(\\d+)', r'[\\1]', 'k=7'))",
    },
    BuiltinLibtestCase {
        name: "test_json",
        code: "import json\nobj = {'n': 42, 'ok': True, 'xs': [1, None, 'hi']}\ns = json.dumps(obj, sort_keys=True)\nprint(s, json.loads(s)['xs'][2])",
    },
    BuiltinLibtestCase {
        name: "test_datetime",
        code: "import datetime\nd = datetime.date(2026, 12, 2)\nt = datetime.timedelta(days=10)\nprint((d + t).isoformat(), d.weekday())",
    },
    BuiltinLibtestCase {
        name: "test_decimal",
        code: "from decimal import Decimal\nprint(str(Decimal('0.1') + Decimal('0.2')), str(Decimal('12.345').quantize(Decimal('0.01'))))",
    },
    BuiltinLibtestCase {
        name: "test_collections",
        code: "from collections import Counter, deque, defaultdict\nc = Counter('abracadabra')\nd = deque([1, 2, 3])\nd.appendleft(0)\ndd = defaultdict(list)\ndd['k'].append(9)\nprint(c.most_common(2), list(d), dict(dd))",
    },
    BuiltinLibtestCase {
        name: "test_itertools",
        code: "import itertools\nprint(list(itertools.chain([1, 2], [3])), list(itertools.islice(itertools.count(5, 2), 4)), list(itertools.accumulate([1, 2, 3, 4])))",
    },
    BuiltinLibtestCase {
        name: "test_struct",
        code: "import struct\nb = struct.pack('<Ihf', 1000, -7, 2.5)\nprint(len(b), struct.unpack('<Ihf', b))",
    },
    BuiltinLibtestCase {
        name: "test_ntpath",
        code: "import ntpath\nprint(ntpath.splitdrive(r'C:\\dir\\f.py'), ntpath.normpath(r'C:\\a\\..\\b\\c'), ntpath.isabs(r'\\\\srv\\sh\\x'))",
    },
];

fn run_single_script(
    name: &str,
    script_path: &Path,
    source_text: &str,
    python_bin: &str,
    work_dir: &Path,
) -> LibtestCaseResult {
    let is_skip = source_text.contains("# pyc-skip");
    let is_xfail = source_text.contains("# pyc-xfail");
    if is_skip {
        return LibtestCaseResult {
            name: name.to_owned(),
            source: script_path.display().to_string(),
            cranelift: LibtestStatus::Skip,
            llvm: LibtestStatus::Skip,
            cranelift_ms: 0.0,
            llvm_ms: 0.0,
            detail: Some("marked # pyc-skip".to_owned()),
        };
    }

    let cpy = match Command::new(python_bin).arg(script_path).output() {
        Ok(o) => o,
        Err(e) => {
            return LibtestCaseResult {
                name: name.to_owned(),
                source: script_path.display().to_string(),
                cranelift: LibtestStatus::Fail,
                llvm: LibtestStatus::Fail,
                cranelift_ms: 0.0,
                llvm_ms: 0.0,
                detail: Some(format!("failed invoking {python_bin}: {e}")),
            };
        }
    };
    if !cpy.status.success() {
        return LibtestCaseResult {
            name: name.to_owned(),
            source: script_path.display().to_string(),
            cranelift: LibtestStatus::Skip,
            llvm: LibtestStatus::Skip,
            cranelift_ms: 0.0,
            llvm_ms: 0.0,
            detail: Some("skipped: CPython baseline did not succeed".to_owned()),
        };
    }
    let expected = String::from_utf8_lossy(&cpy.stdout).into_owned();

    let run_one = |backend: CodegenBackend, tag: &str| -> (LibtestStatus, f64, Option<String>) {
        let exe = work_dir.join(format!("{name}_{tag}"));
        let opts = LinkOptions {
            aot: AotOptions {
                backend,
                ..AotOptions::default()
            },
            ..LinkOptions::default()
        };
        let t0 = Instant::now();
        if let Err(e) = build_project_executable(script_path, &exe, &opts) {
            let status = if is_xfail {
                LibtestStatus::XFail
            } else {
                LibtestStatus::Fail
            };
            return (
                status,
                t0.elapsed().as_secs_f64() * 1000.0,
                Some(format!("[{tag}] build failed: {e}")),
            );
        }
        let out = match Command::new(&exe).output() {
            Ok(o) => o,
            Err(e) => {
                let status = if is_xfail {
                    LibtestStatus::XFail
                } else {
                    LibtestStatus::Fail
                };
                return (
                    status,
                    t0.elapsed().as_secs_f64() * 1000.0,
                    Some(format!("[{tag}] exec failed: {e}")),
                );
            }
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = fs::remove_file(&exe);
        if !out.status.success() {
            let status = if is_xfail {
                LibtestStatus::XFail
            } else {
                LibtestStatus::Fail
            };
            return (
                status,
                ms,
                Some(format!(
                    "[{tag}] exit {}: {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                )),
            );
        }
        let got = String::from_utf8_lossy(&out.stdout);
        if got == expected {
            (LibtestStatus::Pass, ms, None)
        } else {
            let status = if is_xfail {
                LibtestStatus::XFail
            } else {
                LibtestStatus::Fail
            };
            (
                status,
                ms,
                Some(format!(
                    "[{tag}] stdout mismatch: got={got:?} expected={expected:?}"
                )),
            )
        }
    };

    let (cl_st, cl_ms, cl_det) = run_one(CodegenBackend::Cranelift, "clif");
    let (ll_st, ll_ms, ll_det) = run_one(CodegenBackend::Llvm, "llvm");
    let detail = cl_det.or(ll_det);

    LibtestCaseResult {
        name: name.to_owned(),
        source: script_path.display().to_string(),
        cranelift: cl_st,
        llvm: ll_st,
        cranelift_ms: cl_ms,
        llvm_ms: ll_ms,
        detail,
    }
}

/// Runs the continuous `Lib/test/` compatibility harness.
///
/// When `corpus_dir` exists and contains `test_*.py` files, runs those files (up to `max_tests`).
/// Otherwise, runs the built-in 20-module offline-safe CPython 3.14 differential suite.
pub fn run_libtest_harness(
    corpus_dir: Option<&Path>,
    python_bin: &str,
    max_tests: Option<usize>,
) -> Result<LibtestScorecard, String> {
    let default_dir = PathBuf::from(".pyc_corpus/cpython-3.14/Lib/test");
    let target_dir = corpus_dir.unwrap_or(&default_dir);

    let mut discovered: Vec<PathBuf> = Vec::new();
    if target_dir.is_dir()
        && let Ok(entries) = fs::read_dir(target_dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && let Some(fname) = p.file_name().and_then(|n| n.to_str())
                && fname.starts_with("test_")
                && fname.ends_with(".py")
            {
                discovered.push(p);
            }
        }
    }
    discovered.sort();
    if let Some(limit) = max_tests {
        discovered.truncate(limit);
    }

    let work_dir = fresh_work_dir("libtest")?;
    let mut results = Vec::new();
    let used_fallback_suite = discovered.is_empty();

    if used_fallback_suite {
        let iter = BUILTIN_LIBTEST_CASES
            .iter()
            .take(max_tests.unwrap_or(BUILTIN_LIBTEST_CASES.len()));
        for case in iter {
            let script = work_dir.join(format!("{}.py", case.name));
            fs::write(&script, case.code)
                .map_err(|e| format!("failed to write {}: {e}", script.display()))?;
            results.push(run_single_script(
                case.name, &script, case.code, python_bin, &work_dir,
            ));
        }
    } else {
        for script in &discovered {
            let name = script
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("test_unknown");
            let text = fs::read_to_string(script).unwrap_or_default();
            results.push(run_single_script(
                name, script, &text, python_bin, &work_dir,
            ));
        }
    }

    let _ = fs::remove_dir_all(&work_dir);

    Ok(LibtestScorecard {
        corpus_dir: target_dir.to_path_buf(),
        used_fallback_suite,
        python_bin: python_bin.to_owned(),
        results,
    })
}
