//! Command-line driver for the `pyc` multi-version Python 3.0–3.14 AOT compiler.
//!
//! Subcommands:
//! - `lex`       — tokenize a file and display its token stream
//! - `parse`     — parse a file and report diagnostics + summary
//! - `dump-ast`  — emit CPython-compatible `ast.dump(...)` output
//! - `dump-ir`   — emit lowered/optimized SSA IR for a Python module
//! - `dump-llvm` — emit LLVM 18 IR (lowered / post-`-O3` optimized) or native assembly
//! - `build`     — compile a Python file AOT into a standalone native ELF executable
//! - `run`       — compile AOT to a temporary native executable and execute it
//! - `bundle`    — compile and statically bundle an app, modules, and assets into a single executable
//! - `bindgen`   — generate native C/C++ bindings from headers (libclang)
//! - `cc`        — Cython `.pyx` frontend, HPy/C-API recompilation, dual-entry kernel extraction
//! - `check`     — validate files/directories with `ValidationLevel::CompileStrict`
//! - `diff-test` — byte-for-byte differential comparison against CPython `ast.dump`
//! - Drop-in Python CLI: `pyc [-O|-OO] [-u] [-I] [-g] [-V] [-c cmd | -m mod | script.py] [args...]`

mod bindgen_cmd;
mod bundle_cmd;
mod cc_cmd;
mod emit_cmd;
mod profile_cmd;
mod python_cli;
mod wheel_cmd;

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

use pyc_ast::{AstDumpOptions, dump_mod};
use pyc_codegen::{AotOptions, RuntimeStartupFlags, frontend_to_ir};
use pyc_diagnostics::render_diagnostic;
use pyc_ir::dump_module;
use pyc_lexer::tokenize;
use pyc_linker::{EmitKinds, LinkOptions, build_project_executable};
use pyc_parser::{ParseOptions, parse_bytes};
use pyc_source::{ParseMode, PythonVersion, SourceText, ValidationLevel};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::from(2);
    };

    let rest = &args[1..];
    match cmd {
        "lex" => cmd_lex(rest),
        "parse" => cmd_parse(rest),
        "dump-ast" => cmd_dump_ast(rest),
        "dump-ir" => cmd_dump_ir(rest),
        "dump-llvm" => emit_cmd::cmd_dump_llvm(rest),
        "build" => cmd_build(rest),
        "run" => cmd_run(rest),
        "bundle" => bundle_cmd::cmd_bundle(rest),
        "pip" => wheel_cmd::cmd_pip(rest),
        "target" => cmd_target(rest),
        "profile" => profile_cmd::cmd_profile(rest),
        "check" => cmd_check(rest),
        "bindgen" => bindgen_cmd::cmd_bindgen(rest),
        "cc" => cc_cmd::cmd_cc(rest),
        "diff-test" => cmd_diff_test(rest),
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        "-V" | "--version" => {
            python_cli::print_version(false);
            ExitCode::SUCCESS
        }
        "-VV" => {
            python_cli::print_version(true);
            ExitCode::SUCCESS
        }
        other if other.starts_with('-') || other.ends_with(".py") || Path::new(other).is_file() => {
            python_cli::cmd_python(&args)
        }
        other => {
            eprintln!("error: unknown subcommand '{other}'");
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn cmd_target(args: &[String]) -> ExitCode {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    match sub {
        "list" => {
            let host = pyc_sys::TargetSpec::host();
            for spec in pyc_sys::TargetSpec::all_supported() {
                let marker = if *spec == host { " (host)" } else { "" };
                println!(
                    "{:<28} fmt={:?} ext={} abi3={}{}",
                    spec.llvm_triple(),
                    spec.object_format(),
                    spec.python_ext_suffix(PythonVersion::Py314),
                    spec.python_abi3_suffix(),
                    marker
                );
            }
            ExitCode::SUCCESS
        }
        "host" => {
            println!("{}", pyc_sys::TargetSpec::host().llvm_triple());
            ExitCode::SUCCESS
        }
        "info" => {
            let Some(triple) = args.get(1) else {
                eprintln!("error: `pyc target info <TRIPLE>` requires a target triple");
                return ExitCode::from(2);
            };
            match pyc_sys::TargetSpec::parse(triple) {
                Ok(spec) => {
                    println!("triple:      {}", spec.llvm_triple());
                    println!("format:      {:?}", spec.object_format());
                    println!("sym_prefix:  {:?}", spec.symbol_prefix());
                    println!("shared_lib:  {}", spec.runtime_lib_filename(false));
                    println!("static_lib:  {}", spec.runtime_lib_filename(true));
                    println!("exe_ext:     {:?}", spec.exe_ext());
                    println!("obj_ext:     {:?}", spec.obj_ext());
                    println!(
                        "ext_suffix:  {}",
                        spec.python_ext_suffix(PythonVersion::Py314)
                    );
                    println!("abi3_suffix: {}", spec.python_abi3_suffix());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::from(2)
                }
            }
        }
        "-h" | "--help" => {
            eprintln!("USAGE:\n    pyc target [list | host | info <TRIPLE>]");
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("error: unknown `pyc target` action '{other}' (expected list|host|info)");
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    eprintln!(
        "\
pyc — multi-version Python 3.0-3.14 AOT Rust compiler

USAGE:
    pyc <SUBCOMMAND> [OPTIONS]
    pyc [-O|-OO] [-u] [-I] [-g] [-V] [-c <CMD> | -m <MOD> | <SCRIPT.py>] [ARGS...]

SUBCOMMANDS:
    lex       [--version 3.14] [--type-comments] <FILE>
    parse     [--version 3.14] [--mode exec|eval|single|func_type] [--type-comments] [--strict] <FILE>
    dump-ast  [--version 3.14] [--mode exec|eval|single|func_type] [--type-comments] [--include-attributes] <FILE>
    dump-ir   [--version 3.14] [--no-opt] [--trace] <FILE>
    dump-llvm [--stage lowered|opt|asm] [--fn <NAME>] [--no-decls] [--all-modules] [-g] [--pgo <FILE>] [--target <TRIPLE>] [-o <OUT>] <FILE>
    build     [--version 3.14] [--no-opt] [--trace] [--backend cranelift|llvm] [--reproducible] [--emit ir,clif,llvm,llvm-opt,asm] [--emit-llvm] [--emit-clif] [-O|-OO] [-g] [-u] [-I] [--venv <DIR>] [-o <OUTPUT>] <FILE>
    run       [--version 3.14] [--no-opt] [--trace] [--backend cranelift|llvm] [-O|-OO] [-g] [-u] [-I] [--venv <DIR>] <FILE> [ARGS...]
    bundle    [-o <OUTPUT>] [--asset <SRC[:DEST]>]... [--include-module <MOD>]... [--venv <DIR>] [--backend cranelift|llvm] [--universal] [--reproducible] [-O|-OO] [-g] <FILE>
    pip       <tags|venv|list|install> [OPTIONS...]
    target    [list | host | info <TRIPLE>]
    profile   [--backend cranelift|llvm] [--runs N] [--folded <OUT>] [--perf-map <OUT>] <FILE> [ARGS...]
    check     [--version 3.14] [--type-comments] <FILE_OR_DIR>...
    bindgen   <HEADER>... -l <LIB> [-I <DIR>] [-D <MACRO>] [-o <OUTDIR>] [--module <NAME>] [--prefix <P>] [--only <a,b>] [--c++] [--follow-includes]
    cc        <FILE.pyx|FILE.c|FILE.cpp> [-o <OUTDIR>] [--module <NAME>] [-I <DIR>] [-D <MACRO>] [--no-extract] [--no-compile]
    diff-test --python <PY> --version <VER> --dir <DIR> [--include-attributes] [--type-comments] [--max-mismatches 20]"
    );
}

fn parse_version_arg(val: &str) -> Result<PythonVersion, String> {
    val.parse::<PythonVersion>().map_err(|e| e.to_string())
}

fn parse_mode_arg(val: &str) -> Result<ParseMode, String> {
    match val {
        "exec" => Ok(ParseMode::Exec),
        "eval" => Ok(ParseMode::Eval),
        "single" => Ok(ParseMode::Single),
        "func_type" => Ok(ParseMode::FuncType),
        _ => Err(format!(
            "unsupported parse mode '{val}' (expected exec|eval|single|func_type)"
        )),
    }
}

fn cmd_lex(args: &[String]) -> ExitCode {
    let mut version = PythonVersion::LATEST;
    let mut type_comments = false;
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--type-comments" => type_comments = true,
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let src = match SourceText::from_bytes(&bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("encoding error in '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let res = tokenize(src.as_str(), version, ParseMode::Exec, type_comments);
    for tok in &res.tokens {
        let lc = src.line_index().line_col(tok.range.start());
        let snippet = tok.range.slice(src.as_str()).unwrap_or("");
        println!("{}:{} {:?} {:?}", lc.line, lc.col, tok.kind, snippet);
    }
    let mut had_err = false;
    for diag in &res.diagnostics {
        if diag.is_error() {
            had_err = true;
        }
        eprint!(
            "{}",
            render_diagnostic(diag, path, src.as_str(), src.line_index())
        );
    }
    if had_err {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn cmd_parse(args: &[String]) -> ExitCode {
    let mut opts = ParseOptions::default();
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--mode" => {
                i += 1;
                let Some(m) = args.get(i) else {
                    eprintln!("error: --mode requires a value");
                    return ExitCode::from(2);
                };
                match parse_mode_arg(m) {
                    Ok(mode) => opts.mode = mode,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--type-comments" => opts.type_comments = true,
            "--strict" => opts.validation = ValidationLevel::CompileStrict,
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let src = match SourceText::from_bytes(&bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("encoding error in '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let parsed = pyc_parser::parse_source(&src, opts);
    let elapsed = t0.elapsed();

    for diag in &parsed.diagnostics {
        eprint!(
            "{}",
            render_diagnostic(diag, path, src.as_str(), src.line_index())
        );
    }

    if parsed.has_errors() {
        ExitCode::FAILURE
    } else {
        println!(
            "ok: parsed '{}' ({} bytes, Python {}) in {:.3} ms",
            path,
            bytes.len(),
            opts.version,
            elapsed.as_secs_f64() * 1000.0
        );
        ExitCode::SUCCESS
    }
}

fn cmd_dump_ast(args: &[String]) -> ExitCode {
    let mut opts = ParseOptions::default();
    let mut include_attributes = false;
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--mode" => {
                i += 1;
                let Some(m) = args.get(i) else {
                    eprintln!("error: --mode requires a value");
                    return ExitCode::from(2);
                };
                match parse_mode_arg(m) {
                    Ok(mode) => opts.mode = mode,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--type-comments" => opts.type_comments = true,
            "--include-attributes" => include_attributes = true,
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let src = match SourceText::from_bytes(&bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("encoding error in '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let parsed = pyc_parser::parse_source(&src, opts);
    for diag in &parsed.diagnostics {
        eprint!(
            "{}",
            render_diagnostic(diag, path, src.as_str(), src.line_index())
        );
    }
    let mut dump_opts = AstDumpOptions::for_version(opts.version);
    dump_opts.include_attributes = include_attributes;
    println!(
        "{}",
        dump_mod(
            &parsed.module,
            &parsed.interner,
            Some(src.line_index()),
            dump_opts
        )
    );
    if parsed.has_errors() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn cmd_check(args: &[String]) -> ExitCode {
    let mut opts = ParseOptions::default().with_validation(ValidationLevel::CompileStrict);
    let mut targets: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--type-comments" => opts.type_comments = true,
            path => targets.push(PathBuf::from(path)),
        }
        i += 1;
    }

    let mut files = Vec::new();
    for target in &targets {
        if target.is_dir() {
            collect_py_files(target, &mut files);
        } else {
            files.push(target.clone());
        }
    }
    files.sort();

    let t0 = Instant::now();
    let mut total_bytes = 0usize;
    let mut error_files = 0usize;
    for path in &files {
        let Ok(bytes) = fs::read(path) else {
            eprintln!("error: cannot read '{}'", path.display());
            error_files += 1;
            continue;
        };
        total_bytes += bytes.len();
        let src = match SourceText::from_bytes(&bytes) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("encoding error in '{}': {e}", path.display());
                error_files += 1;
                continue;
            }
        };
        let parsed = pyc_parser::parse_source(&src, opts);
        if parsed.has_errors() {
            error_files += 1;
        }
        let path_str = path.to_string_lossy();
        for diag in &parsed.diagnostics {
            if diag.is_error() {
                eprint!(
                    "{}",
                    render_diagnostic(diag, &path_str, src.as_str(), src.line_index())
                );
            }
        }
    }
    let elapsed = t0.elapsed();
    let mb_per_s = if elapsed.as_secs_f64() > 0.0 {
        (total_bytes as f64 / (1024.0 * 1024.0)) / elapsed.as_secs_f64()
    } else {
        0.0
    };
    println!(
        "checked {} files ({:.2} MB) in {:.3} s ({:.1} MB/s): {} file(s) with errors",
        files.len(),
        total_bytes as f64 / (1024.0 * 1024.0),
        elapsed.as_secs_f64(),
        mb_per_s,
        error_files
    );

    if error_files > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn cmd_diff_test(args: &[String]) -> ExitCode {
    let mut python_bin = String::from("python3");
    let mut version = PythonVersion::LATEST;
    let mut dir: Option<PathBuf> = None;
    let mut include_attributes = false;
    let mut type_comments = false;
    let mut max_mismatches = 20usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--python" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    python_bin = p.clone();
                }
            }
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--dir" => {
                i += 1;
                if let Some(d) = args.get(i) {
                    dir = Some(PathBuf::from(d));
                }
            }
            "--include-attributes" => include_attributes = true,
            "--type-comments" => type_comments = true,
            "--max-mismatches" => {
                i += 1;
                if let Some(n) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    max_mismatches = n;
                }
            }
            other => {
                eprintln!("error: unknown option '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(root_dir) = dir else {
        eprintln!("error: --dir is required");
        return ExitCode::from(2);
    };

    let mut files = Vec::new();
    collect_py_files(&root_dir, &mut files);
    files.sort();

    // Persistent Python batch worker returning exact ast.dump output per file.
    let worker_script = format!(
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

    let mut child = match Command::new(&python_bin)
        .arg("-c")
        .arg(&worker_script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to spawn '{python_bin}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let Some(mut py_in) = child.stdin.take() else {
        return ExitCode::FAILURE;
    };
    let Some(py_out) = child.stdout.take() else {
        return ExitCode::FAILURE;
    };
    let mut py_reader = BufReader::new(py_out);

    let opts = ParseOptions::for_version(version).with_type_comments(type_comments);
    let mut dump_opts = AstDumpOptions::for_version(version);
    dump_opts.include_attributes = include_attributes;

    let mut checked = 0usize;
    let mut matched = 0usize;
    let mut mismatches = 0usize;
    let mut pyc_time = std::time::Duration::ZERO;
    let mut total_bytes = 0usize;

    for path in &files {
        let path_str = path.to_string_lossy();
        if writeln!(py_in, "{path_str}").is_err() || py_in.flush().is_err() {
            break;
        }

        let mut header = String::new();
        if py_reader.read_line(&mut header).unwrap_or(0) == 0 {
            break;
        }
        let mut parts = header.split_whitespace();
        let status = parts.next().unwrap_or("ERR");
        let byte_len: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut payload = vec![0u8; byte_len];
        if py_reader.read_exact(&mut payload).is_err() {
            break;
        }
        let mut nl = [0u8; 1];
        let _ = py_reader.read_exact(&mut nl);

        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        total_bytes += bytes.len();
        checked += 1;

        let t0 = Instant::now();
        let src_res = SourceText::from_bytes(&bytes);
        let pyc_result = match &src_res {
            Ok(src) => {
                let parsed = pyc_parser::parse_source(src, opts);
                if parsed.has_errors() {
                    Err(parsed
                        .errors()
                        .next()
                        .map(|d| d.message.clone())
                        .unwrap_or_else(|| "parse error".to_owned()))
                } else {
                    Ok(dump_mod(
                        &parsed.module,
                        &parsed.interner,
                        Some(src.line_index()),
                        dump_opts,
                    ))
                }
            }
            Err(e) => Err(e.message.clone()),
        };
        pyc_time += t0.elapsed();

        // Also exercise parse_bytes directly on first file? Already exercised via SourceText + parse_source.
        let _ = parse_bytes;

        match (status, pyc_result) {
            ("ERR", Err(_)) => {
                matched += 1;
            }
            ("OK", Ok(pyc_dump)) => {
                let cpy_dump = String::from_utf8_lossy(&payload);
                if pyc_dump == cpy_dump {
                    matched += 1;
                } else {
                    mismatches += 1;
                    if mismatches <= max_mismatches {
                        print_first_diff(&path_str, &cpy_dump, &pyc_dump);
                    }
                }
            }
            ("OK", Err(err)) => {
                mismatches += 1;
                if mismatches <= max_mismatches {
                    eprintln!("MISMATCH {path_str}: CPython succeeded, pyc failed: {err}");
                }
            }
            ("ERR", Ok(_)) => {
                mismatches += 1;
                if mismatches <= max_mismatches {
                    let msg = String::from_utf8_lossy(&payload);
                    eprintln!("MISMATCH {path_str}: CPython errored ({msg}), pyc succeeded");
                }
            }
            _ => {}
        }
    }

    drop(py_in);
    let _ = child.wait();

    let mb = total_bytes as f64 / (1024.0 * 1024.0);
    let mb_s = if pyc_time.as_secs_f64() > 0.0 {
        mb / pyc_time.as_secs_f64()
    } else {
        0.0
    };
    println!(
        "diff-test ({python_bin}, Python {version}, attrs={include_attributes}, tc={type_comments}): \
         {matched}/{checked} matched ({mismatches} mismatches) | {mb:.2} MB parsed in {:.3}s ({mb_s:.1} MB/s)",
        pyc_time.as_secs_f64()
    );

    if mismatches > 0 || checked != files.len() {
        if checked != files.len() {
            eprintln!(
                "error: worker checked only {checked} of {} files",
                files.len()
            );
        }
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn print_first_diff(path: &str, cpy: &str, pyc: &str) {
    let mut diff_byte = 0usize;
    for (i, (a, b)) in cpy.bytes().zip(pyc.bytes()).enumerate() {
        if a != b {
            diff_byte = i;
            break;
        }
        diff_byte = i + 1;
    }
    let start = floor_char_boundary(cpy, diff_byte.saturating_sub(60));
    let cpy_end = ceil_char_boundary(cpy, (diff_byte + 100).min(cpy.len()));
    let pyc_start = floor_char_boundary(pyc, diff_byte.saturating_sub(60));
    let pyc_end = ceil_char_boundary(pyc, (diff_byte + 100).min(pyc.len()));
    eprintln!("MISMATCH {path} at byte {diff_byte}:");
    eprintln!("  CPython: {}", &cpy[start..cpy_end]);
    eprintln!("  pyc    : {}", &pyc[pyc_start..pyc_end]);
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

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

fn cmd_dump_ir(args: &[String]) -> ExitCode {
    let mut opts = AotOptions::default();
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--no-opt" => opts.optimize = false,
            "--trace" => opts.trace = true,
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let mod_name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("module");

    match frontend_to_ir(mod_name, &bytes, opts) {
        Ok(ir) => {
            print!("{}", dump_module(&ir));
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_build(args: &[String]) -> ExitCode {
    let mut opts = AotOptions::default();
    let mut file: Option<&str> = None;
    let mut output: Option<PathBuf> = None;
    let mut venv_dir: Option<PathBuf> = None;
    let mut emit = EmitKinds::default();
    let mut isolated = false;
    let mut unbuffered = false;
    let mut jobs: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--no-opt" => opts.optimize = false,
            "--trace" => opts.trace = true,
            "-O" => opts.optimize_level = opts.optimize_level.saturating_add(1).min(2),
            "-OO" => opts.optimize_level = 2,
            "-g" | "--debug-info" => opts.debug_info = true,
            "-u" => unbuffered = true,
            "-I" => isolated = true,
            "-j" | "--jobs" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: -j/--jobs requires a positive integer");
                    return ExitCode::from(2);
                };
                let Ok(n) = val.parse::<usize>() else {
                    eprintln!("error: invalid --jobs value '{val}'");
                    return ExitCode::from(2);
                };
                jobs = Some(n.max(1));
            }
            arg if arg.starts_with("--jobs=") => {
                let val = &arg["--jobs=".len()..];
                let Ok(n) = val.parse::<usize>() else {
                    eprintln!("error: invalid --jobs value '{val}'");
                    return ExitCode::from(2);
                };
                jobs = Some(n.max(1));
            }
            "--venv" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --venv requires a directory");
                    return ExitCode::from(2);
                };
                venv_dir = Some(PathBuf::from(d));
            }
            arg if arg.starts_with("--venv=") => {
                venv_dir = Some(PathBuf::from(&arg["--venv=".len()..]));
            }
            "--emit-clif" => {
                opts.emit_clif = true;
                emit.clif = true;
            }
            "--emit-llvm" => emit.llvm = true,
            "--emit" => {
                i += 1;
                let Some(spec) = args.get(i) else {
                    eprintln!("error: --emit requires ir,clif,llvm,llvm-opt,asm");
                    return ExitCode::from(2);
                };
                if let Err(e) = emit.parse_into(spec) {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
            arg if arg.starts_with("--emit=") => {
                if let Err(e) = emit.parse_into(&arg["--emit=".len()..]) {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
            "--target" => {
                i += 1;
                let Some(t) = args.get(i) else {
                    eprintln!("error: --target requires a target triple");
                    return ExitCode::from(2);
                };
                opts.target_triple = Some(t.clone());
            }
            arg if arg.starts_with("--target=") => {
                opts.target_triple = Some(arg["--target=".len()..].to_owned());
            }
            "--fast-i64" => opts.fast_i64 = true,
            "--reproducible" => opts.reproducible = true,
            "--backend" => {
                i += 1;
                let Some(b) = args.get(i) else {
                    eprintln!("error: --backend requires cranelift|llvm");
                    return ExitCode::from(2);
                };
                match b.as_str() {
                    "cranelift" => opts.backend = pyc_codegen::CodegenBackend::Cranelift,
                    "llvm" => opts.backend = pyc_codegen::CodegenBackend::Llvm,
                    other => {
                        eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--instrument" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --instrument requires an output .pycprof path");
                    return ExitCode::from(2);
                };
                opts.pgo_instrument = Some(PathBuf::from(p));
            }
            "--pgo" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --pgo requires a .pycprof path");
                    return ExitCode::from(2);
                };
                opts.pgo_use = Some(PathBuf::from(p));
            }
            arg if arg.starts_with("--pgo=") => {
                opts.pgo_use = Some(PathBuf::from(&arg["--pgo=".len()..]));
            }
            arg if arg.starts_with("--instrument=") => {
                opts.pgo_instrument = Some(PathBuf::from(&arg["--instrument=".len()..]));
            }
            arg if arg.starts_with("--backend=") => match &arg["--backend=".len()..] {
                "cranelift" => opts.backend = pyc_codegen::CodegenBackend::Cranelift,
                "llvm" => opts.backend = pyc_codegen::CodegenBackend::Llvm,
                other => {
                    eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                    return ExitCode::from(2);
                }
            },
            "-o" | "--output" => {
                i += 1;
                let Some(o) = args.get(i) else {
                    eprintln!("error: -o requires an output path");
                    return ExitCode::from(2);
                };
                output = Some(PathBuf::from(o));
            }
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let mod_name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("a.out");
    let out_exe = output.unwrap_or_else(|| PathBuf::from(mod_name));

    let startup_flags = RuntimeStartupFlags {
        optimize: opts.optimize_level,
        isolated,
        unbuffered,
        frozen: false,
    };
    let link_opts = LinkOptions {
        aot: opts,
        startup_flags,
        venv_dir,
        emit,
        jobs,
        ..LinkOptions::default()
    };

    let t0 = Instant::now();
    match build_project_executable(Path::new(path), &out_exe, &link_opts) {
        Ok(report) => {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "built '{}' ({} module(s), {} compiled, {} cached) in {:.1} ms",
                report.exe_path.display(),
                report.sub_modules.len() + 1,
                report.compiled_count,
                report.cache_hits,
                elapsed_ms
            );
            for ef in &report.emitted_files {
                eprintln!("emitted {}", ef.display());
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_run(args: &[String]) -> ExitCode {
    let mut opts = AotOptions::default();
    let mut file: Option<&str> = None;
    let mut script_args: Vec<String> = Vec::new();
    let mut venv_dir: Option<PathBuf> = None;
    let mut isolated = false;
    let mut unbuffered = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--no-opt" => opts.optimize = false,
            "--trace" => opts.trace = true,
            "-O" => opts.optimize_level = opts.optimize_level.saturating_add(1).min(2),
            "-OO" => opts.optimize_level = 2,
            "-g" | "--debug-info" => opts.debug_info = true,
            "-u" => unbuffered = true,
            "-I" => isolated = true,
            "--venv" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --venv requires a directory");
                    return ExitCode::from(2);
                };
                venv_dir = Some(PathBuf::from(d));
            }
            arg if arg.starts_with("--venv=") => {
                venv_dir = Some(PathBuf::from(&arg["--venv=".len()..]));
            }
            "--fast-i64" => opts.fast_i64 = true,
            "--backend" => {
                i += 1;
                let Some(b) = args.get(i) else {
                    eprintln!("error: --backend requires cranelift|llvm");
                    return ExitCode::from(2);
                };
                match b.as_str() {
                    "cranelift" => opts.backend = pyc_codegen::CodegenBackend::Cranelift,
                    "llvm" => opts.backend = pyc_codegen::CodegenBackend::Llvm,
                    other => {
                        eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--pgo" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --pgo requires a .pycprof path");
                    return ExitCode::from(2);
                };
                opts.pgo_use = Some(PathBuf::from(p));
            }
            arg if arg.starts_with("--pgo=") => {
                opts.pgo_use = Some(PathBuf::from(&arg["--pgo=".len()..]));
            }
            arg if arg.starts_with("--backend=") => match &arg["--backend=".len()..] {
                "cranelift" => opts.backend = pyc_codegen::CodegenBackend::Cranelift,
                "llvm" => opts.backend = pyc_codegen::CodegenBackend::Llvm,
                other => {
                    eprintln!("error: unknown backend '{other}' (expected cranelift|llvm)");
                    return ExitCode::from(2);
                }
            },
            path => {
                file = Some(path);
                script_args.extend_from_slice(&args[i + 1..]);
                break;
            }
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let mod_name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("pyc_run");

    let tmp_exe = env::temp_dir().join(format!("pyc_run_{}_{mod_name}", std::process::id()));
    let startup_flags = RuntimeStartupFlags {
        optimize: opts.optimize_level,
        isolated,
        unbuffered,
        frozen: false,
    };
    let link_opts = LinkOptions {
        aot: opts,
        startup_flags,
        venv_dir: venv_dir.clone(),
        ..LinkOptions::default()
    };
    if let Err(err) = build_project_executable(Path::new(path), &tmp_exe, &link_opts) {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }

    let mut cmd = Command::new(&tmp_exe);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.arg0(path);
    }
    cmd.args(&script_args);
    if let Some(ref vd) = venv_dir {
        cmd.env("PYC_VENV", vd);
    }
    let status = cmd.status();
    let _ = fs::remove_file(&tmp_exe);

    match status {
        Ok(st) => ExitCode::from(u8::try_from(st.code().unwrap_or(1)).unwrap_or(1)),
        Err(e) => {
            eprintln!("error: failed to execute compiled binary: {e}");
            ExitCode::FAILURE
        }
    }
}
