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

mod compile_cmd;
mod frontend_cmd;

#[allow(unused_imports)]
use compile_cmd::*;
#[allow(unused_imports)]
use frontend_cmd::*;

mod bindgen_cmd;
mod bundle_cmd;
mod cc_cmd;
mod emit_cmd;
mod opt_flags;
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
    dump-ir   [--version 3.14] [--opt-tier=0..3] [--f*] [--static-errors=off|warn|error] [--no-opt] [--trace] <FILE>
    dump-llvm [--stage lowered|opt|asm] [--opt-tier=0..3] [--f*] [--static-errors=off|warn|error] [--fn <NAME>] [--no-decls] [--all-modules] [-g] [--pgo <FILE>] [--target <TRIPLE>] [-o <OUT>] <FILE>
    build     [--version 3.14] [--opt-tier=0..3] [--f*] [--static-errors=off|warn|error] [--no-opt] [--trace] [--backend cranelift|llvm] [--reproducible] [--emit ir,clif,llvm,llvm-opt,asm] [--emit-llvm] [--emit-clif] [-O|-OO] [-g] [-u] [-I] [--venv <DIR>] [-o <OUTPUT>] <FILE>
    run       [--version 3.14] [--opt-tier=0..3] [--f*] [--static-errors=off|warn|error] [--no-opt] [--trace] [--backend cranelift|llvm] [-O|-OO] [-g] [-u] [-I] [--venv <DIR>] <FILE> [ARGS...]
    bundle    [-o <OUTPUT>] [--opt-tier=0..3] [--f*] [--static-errors=off|warn|error] [--asset <SRC[:DEST]>]... [--include-module <MOD>]... [--venv <DIR>] [--backend cranelift|llvm] [--universal] [--reproducible] [-O|-OO] [-g] <FILE>
    pip       <tags|venv|list|install> [OPTIONS...]
    target    [list | host | info <TRIPLE>]
    profile   [--backend cranelift|llvm] [--runs N] [--folded <OUT>] [--perf-map <OUT>] <FILE> [ARGS...]
    check     [--version 3.14] [--type-comments] [--static-errors=off|warn|error] [--warn-type-errors] [--strict-types] <FILE_OR_DIR>...
    bindgen   <HEADER>... -l <LIB> [-I <DIR>] [-D <MACRO>] [-o <OUTDIR>] [--module <NAME>] [--prefix <P>] [--only <a,b>] [--c++] [--follow-includes]
    cc        <FILE.pyx|FILE.c|FILE.cpp> [-o <OUTDIR>] [--module <NAME>] [-I <DIR>] [-D <MACRO>] [--no-extract] [--no-compile]
    diff-test --python <PY> --version <VER> --dir <DIR> [--include-attributes] [--type-comments] [--max-mismatches 20]

OPTIMIZATION & STATIC CHECK FLAGS (build, run, dump-ir, dump-llvm, bundle, check):
    --opt-tier=0|1|2|3       Optimization tier: 0=none, 1=default, 2=aggressive heuristics, 3=max
    --opt=none|default|aggressive|max, --opt-heuristics (=tier 2)
    --fglobal-opt            Whole-module global forwarding, lambda devirt, epoch folding (--fno-global-opt)
    --fconst-eval            Compile-time constant & f-string folding + guaranteed error lowering (--fno-const-eval)
    --fcontainer-sroa        Tuple/list/module-class/closure scalar replacement (--fno-container-sroa)
    --ffast-builtins         Guarded fast print/min/max/conversion intrinsics (--fno-fast-builtins)
    --fclean-codegen         Static line-sync lattice, precise temp-frame elision, dead thunk pruning (--fno-clean-codegen)
    --fast-i64               Unchecked wrapping 64-bit integer arithmetic (--fno-fast-i64)
    --static-errors=off|warn|error  Zero-false-positive compile-time sure error detection (default: off)
    --warn-type-errors       Alias for --static-errors=warn
    --strict-types           Alias for --static-errors=error (also --deny-type-errors)"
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
