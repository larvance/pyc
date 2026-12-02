//! `pyc-lsp` stdio Language Server binary.

#![deny(unsafe_code)]

use std::io::{self, BufReader};
use std::process::ExitCode;

fn main() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    match pyc_lsp::run_stdio_loop(&mut reader, &mut writer) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pyc-lsp error: {e}");
            ExitCode::FAILURE
        }
    }
}
