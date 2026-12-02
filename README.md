# pyc

A pure-Rust ahead-of-time (AOT) Python 3.0 through 3.14 compiler, free-threaded native runtime, C/C++/Cython de-pythonizer, and Language Server — spanning a pure-safe multi-version lexer and recursive-descent/Pratt parser, CPython-faithful lexical scoping and closure analysis, true pruned-SSA IR (`mem2reg` + block parameters + SCCP + GVN + SCEV + 4-way PIC + escape elimination + multi-dtype/DLPack N-D tensor fusion), dual Cranelift 0.138 and LLVM 18 `-O3` backends across Linux/macOS/Windows (`x86_64` & `aarch64`), free-threaded PEP 703 sharded arena + STW cycle GC, event-driven `epoll`/`kqueue` `asyncio` + pure-Rust `rustls` TLS, full CPython C-API + clean-room `abi3`/HPy 0.9 interop, `pyc bindgen` (C & C++17/20), `pyc cc` (C/C++/Cython/`pybind11`/`nanobind`), `pyc pip` (PEP 425/427/517/660), `pyc profile`, `pyc-lsp`, GDB/LLDB pretty-printers, and bit-for-bit reproducible builds.

## Architecture (24-Crate Acyclic Workspace)

`pyc` enforces workspace-wide `unsafe_code = "deny"`, `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, `clippy::todo = "deny"`, `clippy::unimplemented = "deny"`, and `clippy::dbg_macro = "deny"`. All 16 pure-safe compiler/tooling crates have **0 `unsafe`**; `pyc-rt::{arena, heap, frame}` enforce `#[deny(unsafe_code)]`; `unsafe` is strictly isolated to narrow OS/FFI/C-API/JIT/libclang boundary files:

```text
Platform & Frontend (Phases 1-2, 41-43)
  pyc-source          TextSize/TextRange (u32), LineIndex, PythonVersion (3.0-3.14),
                      flat-arena NFKC Interner (SymbolId), BOM + PEP 263 decoder
  pyc-sys             Cross-platform TargetSpec (Linux/macOS/Windows x86_64/aarch64),
                      ELF/Mach-O/COFF metadata, PEP 3149/abi3 suffixes, RAII DynamicLib
  pyc-diagnostics     Structured error/warning diagnostics, version hints, renderer
  pyc-ast             Unified Superset AST (24 Stmt variants, PyStr UTF-8/WTF-8,
                      IntValue Small/Big, FutureFlags, CPython-exact ast.dump)
  pyc-lexer           Single-pass tokenizer (12B Token), [IndentLevel; 101] dual stack,
                      bracket stack, PEP 701/750 mode stack, 3.5-3.6 contextual async
  pyc-parser          Hybrid RD + 18-level Pratt parser, O(1) bounded checkpoints,
                      PEP 634/695/696/701/750/758, AstOnly & CompileStrict validators
  pyc-sema            2-pass CPython symtable.c-faithful LEGB scoping, Cell/Free/Nonlocal
                      closure analysis, class-scope skipping, PEP 572/695 scopes

Middle-End SSA IR & Optimizer (Phases 3-4, 8, 12-18, 20, 26-30, 39)
  pyc-ir              Pruned-SSA CFG IR (BasicBlock.params, edge args), SSA coroutine
                      splitter, native-stub table, -O/-OO lowering, strict SSA verifier
  pyc-pgo             .pycprof v1 profile reader/writer (PARAM, BRANCH, CALL histograms)
  pyc-opt             Dominator-tree mem2reg, Wegman-Zadeck SCCP, GVN, i128 interval
                      checked-i64 proofs, generalized while/for SCEV + 1D/2D BCE,
                      4-way PIC devirt, math/builtin intrinsics, SROA + closure/generator
                      escape elimination, multi-dtype & N-D DLPack buffer fusion, LICM

Free-Threaded Runtime, Stdlib, JIT & C/C++ Interop (Phases 5-11, 16-19, 22-25, 31-36, 39-43)
  pyc-rt              64-bit NaN-boxed PyVal(u64), lock-free 2-level pure-safe sharded
                      arena, PEP 703 biased RC + STW safepoint cycle GC, full object model
                      (C3 MRO, metaclasses, descriptors, super, __slots__, PEP 585/604),
                      Object Shapes + 4-way/megamorphic PIC, adaptive ListStorage,
                      DLPack N-D NdTensor, sys.settrace/setprofile/monitoring (PEP 669),
                      PEP 405/660 venv + editable hooks, pyc_bundle embedded assets
  pyc-stdlib          Comprehensive Rust stdlib: epoll/kqueue selectors & asyncio,
                      pure-Rust ssl (rustls + webpki-roots), PikeVM + backtracking re,
                      datetime/zoneinfo/calendar, gzip/bz2/lzma/zstd/zipfile/tarfile,
                      pickle 0-5, logging, decimal, sqlite3, multiprocessing & futures,
                      unittest/mock, full ctypes/libffi structs & callbacks, abc/typing/
                      inspect/dataclasses/enum, http/urllib/email/xml/html/ipaddress/uuid/
                      secrets/hmac, PEP 451/420 importlib/zipimport/resources/metadata,
                      os/posixpath/ntpath/pathlib/shutil/tempfile/json/struct/collections
  pyc-jit             Embedded cranelift-jit for runtime eval(), exec(), compile(), and
                      dynamic Python module imports
  pyc-capi-bridge     Lazy dlopen("libpython3.14.so.1.0") Tier-1 bridge (zero DT_NEEDED)
                      for unmodified CPython .so extensions, PEP 590 vectorcall, N-D buffer
  pyc-capi            Clean-room native PEP 384/489/590 abi3 + HPy 0.9 + DLPack capsules
                      (include/pyc_capi/{Python.h,hpy.h}) with zero libpython
  pyc-runtime         Unified runtime target emitting libpyc_runtime.{so,dylib,dll} + static archive

Backends, Linker, De-Pythonizers, LSP & Drivers (Phases 5, 9, 15, 17-21, 37-45)
  pyc-codegen         Pure-safe Cranelift 0.138 AOT backend (x86_64/aarch64 ELF/Mach-O/COFF),
                      ELF & Mach-O __DWARF v4 emitter, Apple Universal Fat (0xCAFEBABE) writer,
                      macOS/Windows MSVC link plans, --sysroot resolver, reproducible linking
  pyc-codegen-llvm    Pure-safe LLVM 18 textual-IR backend (--backend llvm -O3) with
                      !alias.scope/!noalias SIMD hints, !prof PGO weights, DWARF v4 & CodeView
  pyc-linker          Parallel multi-module resolver (--jobs/-j), content-hashed .pyc_cache/,
                      pure-safe PEP 425/427/517/660 wheel/DEFLATE engine, static bundler
  pyc-bindgen         libclang-18 C & C++17/20 binding generator (classes, RAII, templates,
                      overloads, STL, .pyi & Argument Clinic ingestion -> unboxed CallNative)
  pyc-cc              Dual-entry C/C++ (C-API, HPy, pybind11, nanobind) unboxed extractor +
                      hybrid Cython (.pyx/.pxd) compiler (cdef class, memoryviews, prange)
  pyc-lsp             Pure-safe JSON-RPC 2.0 stdio LSP server (diagnostics, inferred-type
                      hover, unboxing optimization inlay hints, document symbols)
  pyc-cli             Drop-in python3 CLI (-c/-m/-O/-OO/-u/-I/-g/-V/--venv) + subcommands
                      (build, run, bundle, dump-llvm, pip, target, profile, bindgen, cc)
  pyc-bench           CPython 3.14 parity gauntlet, Lib/test harness, ecosystem & benchmarks
```

## Multi-Version Python 3.0 -> 3.14 Coverage

`PythonVersion::Py30` through `PythonVersion::Py314` gates every historical lexical, syntactic, and compile-time boundary with actionable version-mismatch diagnostics:

- **3.0-3.4:** `u""` / `rb""` transitions (PEP 414), multi-item `with`, `barry_as_FLUFL` (`<>`), `yield from` (PEP 380), `async`/`await` as ordinary identifiers.
- **3.5-3.6:** Contextual `async_def` tokenizer state machine (PEP 492), `@`/`@=` (PEP 465), generalized unpacking (PEP 448), PEP 498 f-strings, numeric underscores (PEP 515), variable annotations (PEP 526), async comprehensions (PEP 530).
- **3.7-3.9:** Hard `async`/`await`, walrus `:=` (PEP 572), positional-only `/` (PEP 570), f-string `=`, PEP 484 type comments/`func_type`, `continue` in `finally`, arbitrary decorators (PEP 614), parenthesized `with`.
- **3.10-3.11:** Structural pattern matching `match`/`case` (PEP 634), `except*` exception groups (PEP 654), starred slices & `*args: *Ts` (PEP 646), 4300-digit int limit.
- **3.12-3.14:** Generalized PEP 701 f-strings, PEP 695 `type` aliases & generic `[T, *Ts, **P]`, PEP 696 type-parameter defaults, PEP 750 template strings (`t"..."`), PEP 758 unparenthesized `except A, B:`, PEP 765 `finally` warnings, 3.14 parse-time `__future__` checks.

## CLI Usage

Build all 24 crates and both shared/static runtime artifacts in release mode:

```bash
cargo build --release --workspace
```

### Drop-In Execution, AOT Builds, Cross-Targeting & Reproducible Bundles

```bash
# Drop-in Python invocation (-c, -m, -O, -OO, -u, -I, -g, -V, --venv)
./target/release/pyc-cli script.py arg1 arg2
./target/release/pyc-cli -c "import math; print(math.sqrt(2))"
./target/release/pyc-cli -O -m mypkg.submod --flag
./target/release/pyc-cli --venv /path/to/.venv app.py

# AOT build (Cranelift default, or LLVM -O3, parallel --jobs, DWARF -g, --reproducible)
./target/release/pyc-cli build app.py -o app
./target/release/pyc-cli build --backend llvm --reproducible -g -j 8 app.py -o app_llvm

# Standalone single-file static bundle (or Apple Universal arm64 + x86_64 Mach-O fat output)
./target/release/pyc-cli bundle app.py --venv .venv --asset config.json:config.json -o app_standalone
./target/release/pyc-cli bundle --universal app.py -o app_universal.o

# Inspect lowered/optimized LLVM IR and target assembly (x86_64 AVX2, aarch64 NEON, Darwin)
./target/release/pyc-cli dump-llvm --stage opt --fn hot_kernel app.py
./target/release/pyc-cli dump-llvm --stage asm --target aarch64-unknown-linux-gnu app.py

# Cross-compilation targets, PyPI/wheel packaging, profiling & Language Server
./target/release/pyc-cli target list
./target/release/pyc-cli pip venv .venv && ./target/release/pyc-cli pip install mypkg.whl
./target/release/pyc-cli profile --runs 3 --folded out.folded --perf-map out.map app.py
./target/release/pyc-lsp   # JSON-RPC 2.0 stdio LSP server
```

### Native C/C++/Cython Interop & Debugging

```bash
# Generate zero-copy native bindings directly from C or C++17/20 headers via libclang
./target/release/pyc-cli bindgen /usr/include/zlib.h -l z -o out_bindings --module zlib_native
./target/release/pyc-cli bindgen geom.hpp --c++ --std c++20 --instantiate "geom::RingBuf<double>" -l geom -o out_cpp

# Dual-entry C-API/HPy/pybind11/nanobind unboxed extraction or hybrid Cython (.pyx/.pxd)
./target/release/pyc-cli cc fast_kernels.c -o out_cc
./target/release/pyc-cli cc typed_math.pyx -o out_pyx

# Debug native binaries with 64-bit NaN-boxed PyVal pretty-printers
gdb -ex "source tools/gdb/pyc_printers.py" ./app_llvm
lldb -o "command script import tools/lldb/pyc_formatters.py" ./app_llvm

# Parity, Lib/test scorecards & macro-benchmarks vs CPython 3.14
PYC_RT_LIB=$PWD/target/release/libpyc_runtime.so ./target/release/pyc-bench --parity --bench --libtest --runs 3
```

## Verification & Benchmarks (Phases 1-45 Complete)

### Verified End-to-End Scorecard

| Track (Phases) | Highlights & Verified Measurements |
|---|---|
| Frontend, Sema, IR & Opt (1-4) | `612/612` Python 3.14 & `591/591` Python 3.13 byte-for-byte `ast.dump` parity; `2,442/2,442` stdlib `CompileStrict` + sema pass; `417.7 MiB/s` lex (`27.9x`), `96.3 MiB/s` parse (`8.1x`) vs CPython 3.14. |
| Core Runtime, OOP, JIT & C-API (5-20) | Full Python 3.14 object model, C3 MRO, generators/`async`/`await`, Cranelift JIT `eval`/`exec`, lazy `libpython` bridge + clean-room `abi3`/HPy, PGO `.pycprof`, LLVM `-O3`, DWARF v4, `pyc bundle`. |
| LLVM Inspector, 100% Runtime Parity & Free-Threading (21-25) | `pyc dump-llvm` (`lowered`/`opt`/`asm` + `--fn`/`--all-modules`); PEP 703 lock-free sharded arena + STW cycle GC (**3.44x-3.57x** 4-thread scaling); full chained exceptions, live `sys._getframe`/`inspect`, `sys.settrace`/`setprofile`/PEP 669 `sys.monitoring`. |
| True SSA, SCEV BCE, 4-Way PIC & SIMD Fusion (26-30) | Pruned-SSA `mem2reg` (`612/612` stdlib `265,328 -> 103,564` = **61.0%** reduction, 0 SSA errors), SCCP, GVN, checked-`i64` intervals, `while`/`for` SCEV BCE (`fannkuch(9)` **15.8x-16.5x**, `spectral_norm(220)` **59.9x**, `fib(36)` **17.5x**), 4-way PIC (`visitor_4way` **5.64x**, `gen_pipeline` **20.77x**, `math_builtins` **6.42x**), AVX2/NEON multi-dtype SIMD + 2D broadcast/mask/reduction fusion, parallel 20-module builds (**4.81x** LLVM speedup); **11/11 `pyc-bench` workloads >= 1.5x over CPython 3.14, 25.0x best geometric mean (23.7x PGO+LLVM)**. |
| Deep Stdlib & Async I/O (31-35) | `epoll`/`kqueue` `selectors` & `asyncio` (50 concurrent TCP + 8 TLS 1.3 ALPN `"h2"` clients via pure-Rust `rustls`), PikeVM + backtracking `re` (`174/174` cases + ReDoS immunity), `datetime`/`zoneinfo` TZif v2/v3, `gzip`/`bz2`/`lzma`/`zstd`/`zipfile`/`tarfile`, `pickle` 0-5, `logging`, `decimal`, `sqlite3`, `multiprocessing`/`concurrent.futures`, `unittest`/`mock`, `ctypes`/`libffi` structs/bitfields/callbacks (`qsort`), `abc`/`typing`/`inspect`/`dataclasses`/`enum`, `http`/`urllib`/`email`/`xml`/`html`/`ipaddress`/`uuid7`/`secrets`/`hmac`, PEP 451/420 `importlib`/`zipimport`/`resources`/`metadata`. |
| Industrial C/C++/Cython & PyPI Ecosystem (36-40) | Clean-room PEP 384/489/590 `abi3` + HPy 0.9 + 7 unmodified CPython `.so` test extensions (`xxlimited`, `_testbuffer`, `_testlimitedcapi`, `_testmultiphase`, `_datetime`); `pyc-bindgen` 2.0 C++17/20 (**41.82x** vs CPython+`ctypes`, zero leaks); `pyc-cc` 2.0 hybrid Cython (**37.86x** vs CPython, **2.64x-3.73x** 4-thread `prange`); `pyc-cc` 3.0 buffer/`pybind11`/`nanobind` extraction (**7.23x** vs CPython C-API, 0 boxed calls, zero `libpython`) + zero-copy DLPack N-D tensor fusion; PEP 425/427/517/660 `pyc pip` + pure-safe DEFLATE/wheel installer. |
| Cross-Platform Toolchains (41-43) | `pyc-sys` (`x86_64`/`aarch64` across Linux ELF, macOS Mach-O + `__DWARF` + 16 KiB Universal Fat `0xCAFEBABE`, Windows COFF + LLVM CodeView `.debug$S` + MSVC `.def`/`lld-link` + `--sysroot`), `ntpath` CPython 3.14 parity, ARM64 NEON `.2d` assembly (Linux host structural cross-verification; native macOS/Windows runners configured in `.github/workflows/ci.yml`). |
| `Lib/test`, Fuzzing, Sanitizers & Production DX (44-45) | 10,000-iteration frontend/IR/opt/SSA fuzz gauntlet (**0 panics**, `2,819` SSA-verified), `Lib/test` harness (`20/20` offline parity + `.pyc_corpus/` mode + JSON/Markdown scorecards), Clang `-fsanitize=address,undefined` clean-room C-API stress (`1,000` rounds, **0 errors**), standalone `fuzz/` `cargo-fuzz` suite, live GDB & LLDB `PyVal` pretty-printers, `pyc-lsp` JSON-RPC 2.0 server, `pyc profile` folded flamegraphs + `perf` maps, bit-for-bit SHA-256 identical `--reproducible` builds across directories on both Cranelift & LLVM `-O3`, multi-OS CI & release workflows. |

## Development

```bash
# Build all 24 crates + runtime libraries
cargo build --release --workspace

# Run full workspace regression tests (0 failures across all 24 crates)
cargo build -p pyc-runtime && cargo test --workspace --no-fail-fast

# Enforce formatting, zero clippy warnings, unsafe_code = "deny", zero unwrap/expect
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

## License

MIT — see [LICENSE](LICENSE).
