//! Criterion throughput benchmarks (MB/s) for `pyc-lexer` and `pyc-parser` on real CPython 3.14 stdlib modules.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use pyc_lexer::tokenize;
use pyc_parser::{ParseOptions, parse_source};
use pyc_source::{ParseMode, PythonVersion, SourceText};

fn collect_py_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_py_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(p);
        }
    }
}

fn bench_single_modules(c: &mut Criterion) {
    let candidates = [
        ("difflib.py", "/usr/lib/python3.14/difflib.py"),
        ("inspect.py", "/usr/lib/python3.14/inspect.py"),
        ("_pydecimal.py", "/usr/lib/python3.14/_pydecimal.py"),
    ];

    let mut group = c.benchmark_group("single_module");
    let opts = ParseOptions::for_version(PythonVersion::Py314);

    for (name, path) in candidates {
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        let Ok(src) = SourceText::from_bytes(&bytes) else {
            continue;
        };
        group.throughput(Throughput::Bytes(src.as_str().len() as u64));

        group.bench_with_input(BenchmarkId::new("lex", name), &src, |b, s| {
            b.iter(|| {
                let res = tokenize(
                    black_box(s.as_str()),
                    PythonVersion::Py314,
                    ParseMode::Exec,
                    false,
                );
                black_box(res.tokens.len())
            });
        });

        group.bench_with_input(BenchmarkId::new("parse", name), &src, |b, s| {
            b.iter(|| {
                let parsed = parse_source(black_box(s), opts);
                black_box(parsed.module)
            });
        });
    }
    group.finish();
}

fn bench_full_stdlib(c: &mut Criterion) {
    let root = Path::new("/usr/lib/python3.14");
    if !root.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_py_files(root, &mut files);
    files.sort();

    let mut decoded: Vec<String> = Vec::with_capacity(files.len());
    let mut total_bytes = 0usize;
    for p in files {
        if let Ok(bytes) = fs::read(&p)
            && let Ok(src) = SourceText::from_bytes(&bytes)
        {
            total_bytes += src.as_str().len();
            decoded.push(src.as_str().to_owned());
        }
    }
    let sources: Vec<SourceText<'_>> = decoded
        .iter()
        .filter_map(|s| SourceText::from_str(s).ok())
        .collect();

    let mut group = c.benchmark_group("stdlib_314_full");
    group.sample_size(20);
    group.throughput(Throughput::Bytes(total_bytes as u64));

    group.bench_function("lex_612_files", |b| {
        b.iter(|| {
            let mut toks = 0usize;
            for src in &sources {
                let res = tokenize(
                    black_box(src.as_str()),
                    PythonVersion::Py314,
                    ParseMode::Exec,
                    false,
                );
                toks += res.tokens.len();
            }
            black_box(toks)
        });
    });

    let opts = ParseOptions::for_version(PythonVersion::Py314);
    group.bench_function("parse_612_files", |b| {
        b.iter(|| {
            let mut count = 0usize;
            for src in &sources {
                let parsed = parse_source(black_box(src), opts);
                if !parsed.has_errors() {
                    count += 1;
                }
            }
            black_box(count)
        });
    });

    group.finish();
}

criterion_group!(benches, bench_single_modules, bench_full_stdlib);
criterion_main!(benches);
