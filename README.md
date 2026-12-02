# pyc

**`pyc` v0.1.0** — a pure-Rust ahead-of-time (AOT) Python 3.0 through 3.14 compiler, free-threaded native runtime, C/C++/Cython interop toolchain, and Language Server.

`pyc` compiles Python into standalone native executables via dual **Cranelift 0.138** (fast default builds) and **LLVM 18 `-O3`** (maximum performance & SIMD vectorization) backends, backed by a pruned-SSA optimizer, progressive opt-in optimization tiers (`--opt-tier=0..3`), zero-false-positive compile-time static error detection (`--strict-types`), a free-threaded PEP 703 sharded runtime, an embedded Cranelift JIT for `eval()`/`exec()`, and clean-room C/C++/Cython/PyPI tooling.

## Platform Support Matrix (`v0.1.0`)

| Target | Status | Notes |
|---|---|---|
| `x86_64-unknown-linux-gnu` | **Tier 1 (Verified)** | Full test suite, 18/18 parity gauntlet, 20/20 `Lib/test`, ASan/UBSan, 10K fuzz, benchmarks |
| `aarch64-apple-darwin` | **Preview** | Native Mach-O + `__DWARF` + Universal Fat (`0xCAFEBABE`) + `kqueue` + ad-hoc `codesign`; validated in CI |
| `x86_64-pc-windows-msvc` | **Preview** | Native COFF + LLVM CodeView `.debug$S` + MSVC `link.exe`/`lld-link` + `ntpath`; validated in CI |
| Cross-compilation targets (`aarch64-linux`, `x86_64-darwin`, `aarch64-windows`, `musl`) | **Supported** | Object/assembly emission & `--sysroot` link planning (`pyc target list`) |

## Installation

### Prebuilt Release Archive (Recommended)

Download the archive for your platform from GitHub Releases and verify its checksum against `SHA256SUMS.txt`:

```bash
tar -xzf pyc-v0.1.0-x86_64-unknown-linux-gnu.tar.gz
export PATH="$PWD/pyc-v0.1.0-x86_64-unknown-linux-gnu/bin:$PATH"
pyc --version
```

The extracted layout (`bin/pyc`, `bin/pyc-lsp`, `lib/libpyc_runtime.*`, `include/pyc_capi/`, `tools/`) is self-contained: `pyc` automatically discovers its runtime libraries in `../lib/` relative to both the binary and any symlink pointing to it.

### Build From Source

Requires **Rust 1.88+** (no C/C++ build scripts — `0` `build.rs` files across all 24 crates):

```bash
git clone https://github.com/larvance/pyc.git
cd pyc
cargo build --release -p pyc-runtime -p pyc-cli -p pyc-lsp

# Optional: symlink into ~/.local/bin
mkdir -p ~/.local/bin
ln -sf "$PWD/target/release/pyc" ~/.local/bin/pyc
ln -sf "$PWD/target/release/pyc-lsp" ~/.local/bin/pyc-lsp
```

### Optional System Tools

- **`clang`** (LLVM 18+): required for `--backend llvm`, `pyc dump-llvm --stage opt|asm`, and C/C++ extraction in `pyc cc`.
- **`mold` or `lld`**: automatically detected for faster native linking (override via `PYC_LINKER=mold|lld|default`).
- **`libclang`** (runtime `dlopen`): required only for `pyc bindgen` on C/C++ headers.
- **`gdb` / `lldb`**: supported with 64-bit NaN-boxed `PyVal` pretty-printers in `tools/gdb/` and `tools/lldb/`.

## Quick Start

```bash
# Drop-in Python execution (-c, -m, -O, -OO, -u, -I, -g, -V, --venv)
pyc script.py arg1 arg2
pyc -c "import math; print(math.sqrt(2))"
pyc -O -m mypkg.submod --flag
pyc --venv /path/to/.venv app.py

# AOT compilation (Cranelift default, or LLVM -O3, parallel --jobs, DWARF -g, --reproducible)
pyc build app.py -o app
pyc build --backend llvm --opt-tier=2 --reproducible -g -j 8 app.py -o app_llvm

# Self-contained single-file static bundle (zero libpyc_runtime.so or libpython dependency)
pyc bundle app.py --opt-tier=2 --venv .venv --asset config.json:config.json -o app_standalone
pyc bundle --universal app.py -o app_universal.o
```

## Progressive Optimization Tiers & Static Error Detection

By default (`--opt-tier=1`, `--static-errors=off`), `pyc` preserves standard Python semantics and defers type/value errors to runtime just like CPython. You can progressively increase optimization or opt into zero-false-positive compile-time error detection on `build`, `run`, `check`, `dump-ir`, `dump-llvm`, and `bundle`:

```bash
# Optimization tiers
pyc build --opt-tier=0 app.py                    # Unoptimized SSA IR (fastest compile / debugging)
pyc build --opt-tier=1 app.py                    # Default standard optimizer
pyc build --opt-tier=2 --backend llvm app.py     # Aggressive CPython-exact heuristics + clean codegen
pyc build --opt-tier=3 --backend llvm app.py     # Max: Tier 2 + --fast-i64 + wider inlining

# Aliases & composable per-pass toggles (--f* / --fno-*)
pyc dump-llvm --opt-heuristics app.py            # Alias for --opt-tier=2
pyc dump-llvm --opt-tier=1 --fglobal-opt --fconst-eval app.py
pyc dump-llvm --opt-tier=2 --fno-clean-codegen app.py

# Zero-false-positive compile-time sure error detection (works at any tier 0..3)
pyc check --strict-types app.py                  # Exits non-zero on guaranteed E4001..E4006 errors
pyc check --warn-type-errors app.py              # Emits W4001..W4006 warnings and exits 0
pyc build --deny-type-errors app.py              # Aborts compilation before codegen on sure errors
```

| Flag Family | What It Controls |
|---|---|
| `--fglobal-opt` / `--fno-global-opt` | Whole-module global forwarding, lambda devirtualization, const global propagation, epoch folding, dead `StoreGlobal` DCE |
| `--fconst-eval` / `--fno-const-eval` | Compile-time constant & f-string evaluation, guaranteed built-in exception folding (`RaiseStatic`) |
| `--fcontainer-sroa` / `--fno-container-sroa` | Tuple/list/module-class/closure scalar replacement and identical-return branch collapsing |
| `--ffast-builtins` / `--fno-fast-builtins` | Direct unshadowed `print`, N-arg `min`/`max`, and constant scalar coercion intrinsics |
| `--fclean-codegen` / `--fno-clean-codegen` | 3-state static traceback line lattice, precise temp-frame/`drain_temps` elision, dead function/thunk pruning |
| `--fast-i64` / `--fno-fast-i64` | Unchecked wrapping 64-bit integer arithmetic (enabled by `--opt-tier=3`) |
| `--static-errors=off\|warn\|error` | Orthogonal compile-time diagnostics (`E4001`–`E4006`): incompatible built-in ops, invalid call/subscript/iter/`len`, arity mismatch, div-by-zero, OOB/missing literal key, undefined closed-world global — zero false positives on dynamic code, dead branches, or `try/except` |

## Inspection, Interop, Packaging, Profiling & LSP

```bash
# Inspect lowered IR, post-LLVM -O3 IR, and native assembly (x86_64 AVX2, aarch64 NEON, Darwin)
pyc dump-llvm --opt-tier=2 --stage lowered app.py
pyc dump-llvm --opt-tier=2 --stage opt --fn hot_kernel app.py
pyc dump-llvm --opt-tier=2 --stage asm --target aarch64-unknown-linux-gnu app.py

# Cross-compilation target info, PyPI/wheel tooling, profiling & Language Server
pyc target list
pyc pip venv .venv && pyc pip install mypkg.whl
pyc profile --runs 3 --folded out.folded --perf-map out.map app.py
pyc-lsp   # JSON-RPC 2.0 stdio Language Server

# Generate native C/C++17/20 bindings via libclang or extract C/C++/Cython kernels
pyc bindgen /usr/include/zlib.h -l z -o out_bindings --module zlib_native
pyc bindgen geom.hpp --c++ --std c++20 --instantiate "geom::RingBuf<double>" -l geom -o out_cpp
pyc cc fast_kernels.c -o out_cc
pyc cc typed_math.pyx -o out_pyx

# Debug compiled binaries with NaN-boxed PyVal pretty-printers
gdb -ex "source tools/gdb/pyc_printers.py" ./app_llvm
lldb -o "command script import tools/lldb/pyc_formatters.py" ./app_llvm
```

## Architecture (24-Crate Acyclic Workspace)

`pyc` enforces workspace-wide `unsafe_code = "deny"`, `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, `clippy::todo = "deny"`, `clippy::unimplemented = "deny"`, and `clippy::dbg_macro = "deny"`, plus automated hygiene tests ([codebase_hygiene.rs](crates/pyc-cli/tests/codebase_hygiene.rs)) enforcing a strict **1,100 LOC maximum** on every source file across all 340+ modular files. All 16 pure-safe compiler and tooling crates contain **0 `unsafe`**; `pyc-rt::{arena, heap, frame}` enforce `#[deny(unsafe_code)]`; `unsafe` is isolated to leaf OS/FFI/C-API/JIT/libclang boundary modules.

```text
Platform & Frontend (Python 3.0 -> 3.14)
  pyc-source          TextSize/TextRange (u32), LineIndex, PythonVersion (3.0-3.14),
                      flat-arena NFKC Interner (SymbolId), BOM + PEP 263 decoder
  pyc-sys             Cross-platform TargetSpec (Linux/macOS/Windows x86_64/aarch64),
                      ELF/Mach-O/COFF metadata, PEP 3149/abi3 suffixes, RAII DynamicLib
  pyc-diagnostics     Structured diagnostics, version-mismatch hints, source renderer
  pyc-ast             Unified Superset AST (24 Stmt variants, PyStr UTF-8/WTF-8,
                      IntValue Small/Big, FutureFlags, CPython-exact ast.dump)
  pyc-lexer           Single-pass tokenizer (12B Token), [IndentLevel; 101] stack,
                      PEP 701/750 nested f/t-string stack, 3.5-3.6 contextual async
  pyc-parser          Hybrid RD + 18-level Pratt parser, O(1) checkpoints,
                      PEP 634/695/696/701/750/758, AstOnly & CompileStrict validators
  pyc-sema            2-pass CPython symtable.c-faithful LEGB scoping & closure analysis

Middle-End SSA IR & Optimizer
  pyc-ir              Pruned-SSA CFG IR (BasicBlock.params, edge args), SSA coroutine
                      splitter, native-stub table, -O/-OO lowering, strict SSA verifier
  pyc-pgo             .pycprof v1 profile reader/writer (PARAM, BRANCH, CALL histograms)
  pyc-opt             Dominator-tree mem2reg, Wegman-Zadeck SCCP, GVN, i128 interval
                      checked-i64 proofs, while/for SCEV + 1D/2D BCE, 4-way PIC devirt,
                      math/builtin intrinsics, SROA + closure/generator/container escape
                      elimination, whole-module global forwarding, abstract const-eval,
                      zero-false-positive static error analyzer, N-D DLPack buffer fusion

Free-Threaded Runtime, Stdlib, JIT & C/C++ Interop
  pyc-rt              64-bit NaN-boxed PyVal(u64), lock-free 2-level pure-safe sharded
                      arena, PEP 703 biased RC + STW safepoint cycle GC, full object model
                      (C3 MRO, metaclasses, descriptors, super, __slots__, PEP 585/604),
                      Object Shapes + 4-way/megamorphic PIC, adaptive ListStorage,
                      DLPack N-D NdTensor, sys.settrace/setprofile/monitoring (PEP 669)
  pyc-stdlib          Comprehensive Rust stdlib: epoll/kqueue selectors & asyncio,
                      pure-Rust ssl (rustls + webpki-roots), PikeVM + backtracking re,
                      datetime/zoneinfo/calendar, gzip/bz2/lzma/zstd/zipfile/tarfile,
                      pickle 0-5, logging, decimal, sqlite3, multiprocessing & futures,
                      unittest/mock, ctypes/libffi, abc/typing/inspect/dataclasses/enum,
                      http/urllib/email/xml/html/ipaddress/uuid7/secrets/hmac,
                      PEP 451/420 importlib/zipimport/resources/metadata, posixpath/ntpath
  pyc-jit             Embedded cranelift-jit for runtime eval(), exec(), compile(), imports
  pyc-capi-bridge     Lazy dlopen("libpython3.14.so.1.0") Tier-1 bridge (zero DT_NEEDED)
  pyc-capi            Clean-room native PEP 384/489/590 abi3 + HPy 0.9 + DLPack capsules
  pyc-runtime         Unified runtime emitting libpyc_runtime.{so,dylib,dll} + static archive

Backends, Linker, De-Pythonizers, LSP & Drivers
  pyc-codegen         Pure-safe Cranelift 0.138 AOT backend (x86_64/aarch64 ELF/Mach-O/COFF),
                      ELF & Mach-O __DWARF v4, Apple Universal Fat writer, MSVC/macOS linking
  pyc-codegen-llvm    Pure-safe LLVM 18 textual-IR backend (--backend llvm -O3) with
                      3-state static line lattice, temp-frame elision, thunk pruning, SIMD/PGO
  pyc-linker          Parallel multi-module resolver (--jobs/-j), content-hashed .pyc_cache/,
                      pure-safe PEP 425/427/517/660 wheel/DEFLATE engine, static bundler
  pyc-bindgen         libclang C & C++17/20 binding generator -> unboxed CallNative
  pyc-cc              Dual-entry C/C++ (C-API/HPy/pybind11/nanobind) + hybrid Cython (.pyx)
  pyc-lsp             Pure-safe JSON-RPC 2.0 stdio LSP server
  pyc-cli             `pyc` CLI driver (drop-in python3 + subcommands)
  pyc-bench           CPython 3.14 parity gauntlet, Lib/test harness & macro-benchmarks
```

## Multi-Version Python 3.0 -> 3.14 Coverage

`PythonVersion::Py30` through `PythonVersion::Py314` gates historical lexical, syntactic, and compile-time rules with actionable version-mismatch diagnostics:

- **3.0–3.4:** `u""`/`rb""` transitions (PEP 414), multi-item `with`, `barry_as_FLUFL` (`<>`), `yield from` (PEP 380), `async`/`await` as identifiers.
- **3.5–3.6:** Contextual `async_def` tokenizer (PEP 492), `@`/`@=` (PEP 465), generalized unpacking (PEP 448), PEP 498 f-strings, numeric underscores (PEP 515), variable annotations (PEP 526), async comprehensions (PEP 530).
- **3.7–3.9:** Hard `async`/`await`, walrus `:=` (PEP 572), positional-only `/` (PEP 570), f-string `=`, PEP 484 type comments/`func_type`, `continue` in `finally`, arbitrary decorators (PEP 614), parenthesized `with`.
- **3.10–3.11:** Structural pattern matching `match`/`case` (PEP 634), `except*` exception groups (PEP 654), starred slices & `*args: *Ts` (PEP 646), 4300-digit int limit.
- **3.12–3.14:** Generalized PEP 701 f-strings, PEP 695 `type` aliases & generic `[T, *Ts, **P]`, PEP 696 type-parameter defaults, PEP 750 template strings (`t"..."`), PEP 758 unparenthesized `except A, B:`, PEP 765 `finally` warnings, 3.14 parse-time `__future__` checks.

## Verified Parity, IR Minimalism & Benchmarks (Linux x86_64 vs. CPython 3.14)

Reproduce locally:

```bash
cargo build --release -p pyc-runtime -p pyc-bench
./target/release/pyc-bench --parity --libtest --bench --runs 3
```

- **Frontend & SSA Verification:** `612/612` Python 3.14 & `591/591` Python 3.13 byte-for-byte `ast.dump` parity; `2,442/2,442` stdlib `CompileStrict` + sema pass; `612/612` stdlib pruned-SSA `mem2reg` (`19,659` functions, `0` SSA errors); `10,000`-iteration fuzz gauntlet (`0` panics); Clang ASan+UBSan clean-room C-API stress (`1,000` rounds, `0` errors).
- **Parity Suites:** `18/18` CPython 3.14 parity gauntlet on both Cranelift & LLVM `-O3`; `20/20` built-in `Lib/test` scorecard on both backends; **498/498** multi-tier (`0..3`) executions on the 80-example syntax corpus with **0** static-error false positives across all 4 tiers.
- **80-Example Tier 1 -> Tier 2 LLVM IR Reduction:** Lowered `__main__` lines `-55.8%` (`12,245 -> 5,411`), full-module post-`-O3` lines `-35.2%` (`16,571 -> 10,734`), `tb_sync` diamonds `-98.8%` (`502 -> 6`), `drain_temps` `-82.1%` (`162 -> 29`), `store_global` `-78.2%` (`156 -> 34`), `load_global` `-68.0%` (`284 -> 91`), unused thunks `-72.4%` (`127 -> 35`).
- **11-Workload Macro-Benchmarks (`pyc-bench`, 3 runs, Linux x86_64):** **13.2x** Cranelift, **16.8x** LLVM `-O3`, **23.1x** PGO + LLVM `-O3` (**23.7x** best geometric mean, `11/11` exact parity; `oop_physics` `112.0x`, `matmul` `110.0x`, `spectral_norm` `63.3x`, `sieve` `41.6x`, `mandelbrot` `30.4x`, `nbody` `25.5x`, `fib(36)` `19.0x`, `pgo_dispatch` `16.2x`, `fannkuch` `16.0x`).

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo build -p pyc-runtime
cargo test --workspace --no-fail-fast
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [SECURITY.md](SECURITY.md) for contribution standards, release history, and security policy.

## License

MIT — see [LICENSE](LICENSE).
