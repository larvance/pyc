//! CLI runner for `pyc-bench` (`cargo run --release -p pyc-bench -- [--parity] [--bench] [--runs N]`).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use pyc_bench::{
    format_bench_markdown, format_ecosystem_markdown, format_parity_markdown, run_benchmark_suite,
    run_ecosystem_harness, run_parity_gauntlet,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut do_parity = false;
    let mut do_bench = false;
    let mut do_ecosystem = false;
    let mut corpus_dir = PathBuf::from(".pyc_corpus/wheels");
    let mut runs = 3usize;
    let mut python_bin = "/usr/bin/python3.14".to_owned();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--parity" => do_parity = true,
            "--bench" => do_bench = true,
            "--ecosystem" => do_ecosystem = true,
            "--corpus" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    corpus_dir = PathBuf::from(p);
                }
            }
            "--runs" => {
                i += 1;
                if let Some(n) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    runs = n.max(1);
                }
            }
            "--python" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    python_bin = p.clone();
                }
            }
            "-h" | "--help" => {
                eprintln!(
                    "USAGE: pyc-bench [--parity] [--bench] [--ecosystem] [--corpus .pyc_corpus/wheels] [--runs N] [--python /usr/bin/python3.14]"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("error: unknown option '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if !do_parity && !do_bench && !do_ecosystem {
        do_parity = true;
        do_bench = true;
    }

    let mut failed = false;
    if do_parity {
        match run_parity_gauntlet(&python_bin) {
            Ok(res) => {
                print!("{}", format_parity_markdown(&res));
                for r in &res {
                    if !r.cranelift_ok || !r.llvm_ok {
                        failed = true;
                        eprintln!("PARITY FAIL {}: {:?}", r.name, r.detail);
                    }
                }
            }
            Err(e) => {
                eprintln!("parity gauntlet error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if do_bench {
        if do_parity {
            println!();
        }
        match run_benchmark_suite(&python_bin, runs) {
            Ok(res) => {
                print!("{}", format_bench_markdown(&res));
                for r in &res {
                    if !r.output_match {
                        failed = true;
                        eprintln!("BENCH MISMATCH {}: {:?}", r.name, r.mismatch_detail);
                    }
                }
            }
            Err(e) => {
                eprintln!("benchmark suite error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if do_ecosystem {
        if do_parity || do_bench {
            println!();
        }
        match run_ecosystem_harness(&corpus_dir) {
            Ok(rep) => {
                print!("{}", format_ecosystem_markdown(&rep));
                if rep.failed_count() > 0 {
                    failed = true;
                }
            }
            Err(e) => {
                eprintln!("ecosystem harness error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
