# Contributing to `pyc`

Thank you for your interest in contributing to `pyc`. This guide summarizes the development workflow, mandatory architecture and safety invariants, and pull request verification checklist.

## Prerequisites

- **Rust:** 1.88 or newer (Edition 2024, `rustfmt`, `clippy`).
- **System C linker:** `cc` (plus optional `mold` or `lld` for fast linking).
- **Clang 18+:** required to run LLVM `-O3` backend tests (`--backend llvm`, `dump-llvm --stage opt|asm`) and C/C++ interop tests.
- **Python 3.14 (optional):** used by differential parity and macro-benchmark test suites.

## Building and Testing

```bash
# 1. Build the host runtime libraries (required by AOT & bundle tests)
cargo build -p pyc-runtime

# 2. Run formatting and strict workspace lints (zero warnings required)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# 3. Run codebase hygiene invariants
cargo test -p pyc-cli --test codebase_hygiene

# 4. Run the full workspace test suite
cargo test --workspace --no-fail-fast

# 5. Run the standalone release archive packaging & CLI flag suites
cargo test -p pyc-cli --test release_packaging --test grand_opt_flags

# 6. Run parity, Lib/test, and macro-benchmarks (release mode)
cargo build --release -p pyc-runtime -p pyc-cli -p pyc-lsp -p pyc-bench
./target/release/pyc-bench --parity --libtest --bench --runs 3
```

## Mandatory Engineering Standards

Every pull request is automatically checked by workspace lints (`Cargo.toml`) and [crates/pyc-cli/tests/codebase_hygiene.rs](crates/pyc-cli/tests/codebase_hygiene.rs):

1. **Pure Safe Compiler Core:** Workspace sets `unsafe_code = "deny"`. All 16 compiler and tooling crates (`pyc-source`, `pyc-sys`, `pyc-diagnostics`, `pyc-ast`, `pyc-lexer`, `pyc-parser`, `pyc-sema`, `pyc-ir`, `pyc-pgo`, `pyc-opt`, `pyc-codegen`, `pyc-codegen-llvm`, `pyc-linker`, `pyc-cc`, `pyc-lsp`, `pyc-cli`, `pyc-bench`) and `pyc-rt::{arena, heap, frame}` must remain 100% `unsafe`-free. Any `unsafe` in leaf FFI/OS/C-API/JIT modules must carry an explicit `// SAFETY:` justification.
2. **No Panicking Helpers on Production Paths:** `clippy::unwrap_used`, `clippy::expect_used`, `clippy::todo`, `clippy::unimplemented`, and `clippy::dbg_macro` are denied workspace-wide (including tests).
3. **Modular File Budget:** Every `crates/*/src/**/*.rs` source file must remain at or below **1,100 lines**. Decompose new functionality into focused domain submodules rather than growing monolithic files.
4. **Single Source of Truth for NaN-Boxing Constants:** Always import canonical bitmasks (`QNAN_MASK`, `TAG_MASK_BITS`, `TAG_INT_PREFIX`, etc.) from `pyc_rt::val` instead of duplicating magic hex literals.
5. **CPython Fidelity & Zero False Positives:**
   - Default `--opt-tier=1` and `--static-errors=off` must preserve exact CPython 3.14 observable behavior (stdout, stderr, tracebacks, exception types, and dynamic escape hatches such as `globals()`, `exec()`, and monkey-patching).
   - Compile-time static error checks (`--static-errors=warn|error`) must never flag dynamic/unknown types, dead branches, or caught `try/except` blocks.
6. **Zero Emojis:** Do not include emojis in source files, comments, diagnostics, tests, commit messages, or documentation.

## Pull Request Checklist

- [ ] `cargo fmt --all -- --check` passes cleanly.
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes with zero warnings.
- [ ] `cargo test -p pyc-cli --test codebase_hygiene` passes all 4 checks.
- [ ] Relevant unit, parity, and regression tests added and passing.
- [ ] `CHANGELOG.md` updated under `[Unreleased]` for user-visible changes.
