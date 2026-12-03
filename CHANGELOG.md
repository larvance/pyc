# Changelog

All notable changes to `pyc` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-03

Initial public release of `pyc` — a pure-Rust ahead-of-time (AOT) Python 3.0–3.14 compiler, free-threaded native runtime, C/C++/Cython interop toolchain, and Language Server.

### Added
- **Multi-Version Python 3.0–3.14 Frontend (`pyc-source`, `pyc-lexer`, `pyc-parser`, `pyc-ast`, `pyc-sema`, `pyc-diagnostics`):**
  - Pure-safe single-pass lexer and hybrid recursive-descent / 18-level Pratt parser covering Python 3.0 through 3.14 (including PEP 634 `match`/`case`, PEP 654 `except*`, PEP 695/696 generics, PEP 701 f-strings, PEP 750 t-strings, PEP 758 unparenthesized `except`).
  - CPython `symtable.c`-faithful two-pass LEGB scoping and closure analysis.
- **Pruned-SSA IR & Optimizer (`pyc-ir`, `pyc-pgo`, `pyc-opt`):**
  - Dominator-tree `mem2reg` with `BasicBlock.params`, Wegman-Zadeck SCCP, dominator-tree GVN, `i128` interval overflow-free `checked_i64` proofs, `for`/`while` SCEV and 1D/2D bounds-check elimination, 4-way PIC devirtualization, math/builtin intrinsics, SROA, closure/generator/container escape elimination, multi-dtype & DLPack N-D tensor fusion, and `.pycprof` PGO support.
- **Progressive Optimization Tiers & Composable Pass Toggles:**
  - `--opt-tier=0|1|2|3` (aliases `--opt=none|default|aggressive|max`, `--opt-heuristics`) and per-pass `--f*`/`--fno-*` flags (`--fglobal-opt`, `--fconst-eval`, `--fcontainer-sroa`, `--ffast-builtins`, `--fclean-codegen`, `--fast-i64`) across `build`, `run`, `check`, `dump-ir`, `dump-llvm`, and `bundle`.
  - Default behavior preserved at `--opt-tier=1` and `--static-errors=off`.
- **Zero-False-Positive Compile-Time Static Error Detection:**
  - `--static-errors=off|warn|error`, `--warn-type-errors`, `--strict-types`, and `--deny-type-errors` orthogonal to optimization tier (`0..3`), detecting mathematically proven uncaught built-in errors (`E4001`–`E4006` / `W4001`–`W4006`) with exact source lines and zero false positives on dynamic code, dead branches, or `try/except`.
- **Dual Native Backends & Clean Codegen (`pyc-codegen`, `pyc-codegen-llvm`, `pyc-sys`, `pyc-linker`):**
  - Pure-safe Cranelift 0.138 and LLVM 18 `-O3` backends supporting `x86_64`/`aarch64` across ELF, Mach-O (including 16 KiB aligned Apple Universal Fat `0xCAFEBABE`), and Windows COFF + CodeView `.debug$S`.
  - Tier 2+ clean codegen featuring a 3-state static traceback line lattice, precise temp-frame/`drain_temps` may-allocation elision, non-raising leaf traceback elision, and unreachable function / unused thunk pruning.
  - Self-contained static single-file executables (`pyc bundle`), bit-for-bit deterministic builds (`--reproducible`), parallel multi-module compilation (`--jobs`), and symlink/tarball-aware `../lib/` runtime discovery.
- **Free-Threaded Native Runtime & Stdlib (`pyc-rt`, `pyc-stdlib`, `pyc-jit`, `pyc-runtime`):**
  - 64-bit NaN-boxed `PyVal`, lock-free sharded arena, PEP 703 biased RC + STW cycle GC, full Python 3.14 object model, adaptive homogeneous lists, embedded Cranelift JIT (`eval`/`exec`/`compile`), `epoll`/`kqueue` `asyncio`, pure-Rust `rustls` TLS, PikeVM + backtracking `re`, `datetime`/`zoneinfo`, compression/archives, `pickle` 0–5, `decimal`, `sqlite3`, `multiprocessing`, `unittest`/`mock`, `ctypes`/`libffi`, `http`/`urllib`/`email`/`xml`/`html`, `importlib`, and `posixpath`/`ntpath`.
- **C/C++/Cython/PyPI Ecosystem & Developer Tooling (`pyc-capi`, `pyc-capi-bridge`, `pyc-bindgen`, `pyc-cc`, `pyc-lsp`, `pyc-cli`, `pyc-bench`):**
  - Clean-room PEP 384/489/590 `abi3` + HPy 0.9 + DLPack capsules plus lazy `dlopen` Tier-1 `libpython` bridge.
  - `pyc bindgen` (C & C++17/20 via `libclang`), `pyc cc` (C/C++/Cython/`pybind11`/`nanobind`), `pyc pip` (PEP 425/427/517/660), `pyc dump-llvm`, `pyc profile`, `pyc target`, `pyc-lsp` JSON-RPC 2.0 Language Server, and GDB/LLDB `PyVal` pretty-printers.

### Platform Notes
- **Tier 1 (Verified):** `x86_64-unknown-linux-gnu`.
- **Preview:** `aarch64-apple-darwin` and `x86_64-pc-windows-msvc` (cross-emission and toolchain plans verified; native builds supported from source).
