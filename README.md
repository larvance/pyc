# pyc

A Rust ahead-of-time (AOT) Python 3.0 through 3.14 compiler and native runtime — spanning a pure-safe multi-version lexer and recursive-descent/Pratt parser, CPython-faithful lexical scoping and closure analysis, typed CFG+SSA IR with coroutine splitting, lattice type inference, speculative specialization, object shapes and inline caches, loop BCE/LICM and buffer expression fusion, profile-guided optimization (PGO), dual Cranelift 0.138 and LLVM 18 `-O3` backends, DWARF v4 debug info, embedded Cranelift JIT (`eval`/`exec`), CPython C-API + clean-room HPy/`abi3` interop, `libclang` native binding generation (`pyc bindgen`) and dual-entry C/Cython extraction (`pyc cc`), drop-in Python CLI + PEP 405 `venv` support, and single-binary static bundling (`pyc bundle`).

## Architecture (22-Crate Acyclic Workspace)

`pyc` enforces `unsafe_code = "deny"`, `clippy::unwrap_used = "deny"`, and `clippy::expect_used = "deny"` across all 15 compiler and tooling crates (`unsafe` is isolated strictly to the 10 narrow runtime/FFI/C-API/bridge/JIT/libclang boundary files):

```text
Frontend (Phases 1-2)
  pyc-source          TextSize/TextRange (u32), LineIndex, PythonVersion (3.0-3.14),
                      flat-arena NFKC Interner (SymbolId), BOM + PEP 263 decoder
  pyc-diagnostics     Structured error/warning diagnostics, version hints, renderer
  pyc-ast             Unified Superset AST (24 Stmt variants, PyStr UTF-8/WTF-8,
                      IntValue Small/Big, FutureFlags, CPython-exact ast.dump)
  pyc-lexer           Single-pass tokenizer (12B Token), [IndentLevel; 101] dual stack,
                      bracket stack, PEP 701/750 mode stack, 3.5-3.6 contextual async
  pyc-parser          Hybrid RD + 18-level Pratt parser, O(1) bounded checkpoints,
                      PEP 634/695/696/701/750/758, AstOnly & CompileStrict validators
  pyc-sema            2-pass CPython symtable.c-faithful LEGB scoping, Cell/Free/Nonlocal
                      closure analysis, class-scope skipping, PEP 572/695 scopes

Middle-End IR & Optimizations (Phases 3-4, 8, 12-18, 20)
  pyc-ir              CFG+SSA IR (IrModule/IrFunction/BasicBlock/IrInst), SSA coroutine
                      splitter (yield/async/await), native-stub table, -O/-OO lowering,
                      direct parallel tuple assignment, structural SSA verifier
  pyc-pgo             .pycprof v1 profile reader/writer (PARAM, BRANCH, CALL histograms)
  pyc-opt             5-point lattice type inference, BigInt overflow safety, epoch-guarded
                      leaf inlining, value-class SROA, declaration/PGO entry guards,
                      bounded specialization (<=4/fn), guarded math.sqrt -> FloatSqrt,
                      scalar unboxing, CheckExc folding, loop LICM + 1D/2D BCE,
                      Py_buffer operator-DAG & comprehension fusion, native-call unbox

Runtime, Stdlib, JIT & C/C++ Interop (Phases 5-11, 16-19)
  pyc-rt              64-bit NaN-boxed PyVal(u64), pinned slab heap, PEP 703 biased RC,
                      trial-deletion cycle GC + weakref, OS threading, full object model
                      (C3 MRO, metaclasses, descriptors, super, __slots__, dunders),
                      Object Shapes (hidden classes) + thread-local inline caches,
                      adaptive homogeneous ListStorage, PEP 509 global/type epochs,
                      shadow-stack tracebacks, PEP 405 venv discovery, pyc_bundle assets
  pyc-stdlib          Rust stdlib: io, os/pathlib/shutil/tempfile, collections, itertools,
                      functools, operator, bisect, heapq, json, struct, base64, hashlib,
                      random, csv, string, copy, fractions, enum, dataclasses, re,
                      socket, subprocess, errno, platform, argparse, unittest, zlib, ctypes
  pyc-jit             Embedded cranelift-jit for runtime eval(), exec(), compile(), and
                      dynamic Python module imports
  pyc-capi-bridge     Lazy dlopen("libpython3.14.so.1.0") Tier-1 C-API bridge (zero
                      DT_NEEDED) for unmodified CPython .so extensions + Py_buffer
  pyc-capi            Clean-room native HPy + PEP 384 Stable ABI (abi3) + pinned-header
                      Core C-API (include/pyc_capi/{hpy.h,Python.h}) with zero libpython
  pyc-runtime         Unified runtime target emitting libpyc_runtime.so + libpyc_runtime.a

Backends, Linker, De-Pythonizers & Drivers (Phases 5, 9, 15, 17-20)
  pyc-codegen         Pure-safe Cranelift 0.138 AOT ELF codegen + pure-safe DWARF v4
                      (.debug_info/.debug_abbrev/.debug_str/.debug_line via gimli/object)
  pyc-codegen-llvm    Pure-safe LLVM 18 textual-IR backend (--backend llvm -O3 -march=native)
                      with !prof PGO branch weights and !DICompileUnit DWARF debug info
  pyc-linker          Multi-module package resolver, content-hashed .pyc_cache/ incremental
                      object cache, venv + .pth search paths, static archive bundling
  pyc-bindgen         libclang-18 header parser generating unboxed CallNative stubs + .pyi
  pyc-cc              libclang dual-entry C-API/HPy kernel extractor + typed Cython (.pyx)
  pyc-cli             Drop-in python3 CLI (-c/-m/-O/-OO/-u/-I/-g/-V/--venv) + subcommands
  pyc-bench           Standalone CPython 3.14 parity gauntlet & macro-benchmark harness
```

## Multi-Version Python 3.0 -> 3.14 Coverage

`PythonVersion::Py30` through `PythonVersion::Py314` gates every historical lexical, syntactic, and compile-time boundary with actionable version-mismatch diagnostics:

- **3.0-3.4:** `u""` / `rb""` transitions (PEP 414), multi-item `with`, `barry_as_FLUFL` (`<>`), `yield from` (PEP 380), `async`/`await` as ordinary identifiers.
- **3.5-3.6:** CPython 3.5-3.6 contextual `async_def` tokenizer state machine (PEP 492), `@`/`@=` (PEP 465), generalized unpacking (PEP 448), PEP 498 f-strings, numeric underscores (PEP 515), variable annotations (PEP 526), async comprehensions (PEP 530).
- **3.7-3.9:** Hard `async`/`await`, walrus `:=` (PEP 572), positional-only `/` (PEP 570), f-string `=`, PEP 484 type comments/`func_type`, `continue` in `finally`, arbitrary decorators (PEP 614), parenthesized `with`.
- **3.10-3.11:** Structural pattern matching `match`/`case` (PEP 634), `except*` exception groups (PEP 654), starred slices & `*args: *Ts` (PEP 646), 4300-digit int limit.
- **3.12-3.14:** Generalized PEP 701 f-strings, PEP 695 `type` aliases & generic `[T, *Ts, **P]`, PEP 696 type-parameter defaults, PEP 750 template strings (`t"..."`), PEP 758 unparenthesized `except A, B:`, PEP 765 `finally` warnings, 3.14 parse-time `__future__` checks.

## CLI Usage

Build all crates and both shared/static runtime artifacts in release mode:

```bash
cargo build --release --workspace
```

### Drop-In Python Execution & Standalone Bundling

```bash
# Drop-in Python invocation (supports -c, -m, -O, -OO, -u, -I, -g, -V, --venv)
./target/release/pyc-cli script.py arg1 arg2
./target/release/pyc-cli -c "import math; print(math.sqrt(2))"
./target/release/pyc-cli -O -m mypkg.submod --flag
./target/release/pyc-cli --venv /path/to/.venv app.py

# AOT build to a native ELF binary (Cranelift default, or LLVM -O3, with optional DWARF -g)
./target/release/pyc-cli build app.py -o app
./target/release/pyc-cli build --backend llvm -g app.py -o app_llvm

# Bundle script + project/venv modules + static assets into one zero-dependency ELF binary
./target/release/pyc-cli bundle app.py --venv .venv --asset config.json:config.json -o app_standalone
```

### Native C/C++ Bindings, Extension Retargeting & Frontend Tooling

```bash
# Generate zero-copy native bindings directly from C/C++ headers via libclang
./target/release/pyc-cli bindgen /usr/include/zlib.h -l z -o out_bindings --module zlib_native

# Dual-entry C-API/HPy unboxed kernel extraction or typed Cython (.pyx) compilation
./target/release/pyc-cli cc fast_kernels.c -o out_cc
./target/release/pyc-cli cc typed_math.pyx -o out_pyx

# Frontend & IR inspection + differential testing
./target/release/pyc-cli dump-ir app.py
./target/release/pyc-cli parse --version 3.14 --strict app.py
./target/release/pyc-cli diff-test --python /usr/bin/python3.14 --version 3.14 --dir /usr/lib/python3.14 --include-attributes --type-comments

# Run the standalone parity gauntlet & macro-benchmark harness against CPython 3.14
PYC_RT_LIB=$PWD/target/release/libpyc_runtime.so ./target/release/pyc-bench --runs 3
```

## Verification & Benchmarks

### End-to-End Verification Matrix (Phases 1-20)

| Track / Phase | Scope | Result |
|---|---|---|
| Frontend Lexer & Parser (Phase 1) | `/usr/lib/python3.14` (612) & `3.13` (591) `ast.dump(..., include_attributes=True, type_comments=True)` + 2,442 `CompileStrict` stdlib files + 3.0-3.14 matrix + 5,000 proptest fuzz cases | **100% PASS (0 mismatches, 0 panics); 417.7 MiB/s lex (27.9x), 96.3 MiB/s parse (8.1x)** |
| Sema, IR & Opt (Phases 2-4) | CPython 3.14 `symtable` diff + 2,442 stdlib sema + 612 stdlib SSA IR lowering & post-opt verification (`19,203` fns, `424,623 -> 396,821` BBs) | **100% PASS (0 verification errors)** |
| Core Runtime, OOP, Coroutines, Multi-Module & JIT (Phases 5-9) | `grand_aot` (42/42), `grand_phase6..9` (biased RC, cycle GC, threading, C3 MRO/metaclasses/descriptors/super, generators/`async`/`await`/`except*`/`contextvars`/`asyncio`, multi-module `.pyc_cache`, Cranelift JIT `eval`/`exec`, Rust stdlib, TCP sockets, `ctypes`/`libffi`) | **100% PASS (byte-for-byte vs CPython 3.14)** |
| C-API Bridge & Clean-Room HPy/`abi3` (Phases 10-11) | Unmodified CPython 3.14 `.so` extensions (`_decimal`, `_bz2`, `_sqlite3`, `array` + `memoryview`, custom C ext) + clean-room HPy / `abi3` / C++17 extensions with `/proc/self/maps` zero-`libpython` proof | **100% PASS** |
| Soundness, Shapes/SROA, Homogeneous Lists, PGO & LLVM (Phases 12-15) | Overflow-checked `i64` BigInt deopt, epoch watchpoints, multi-frame tracebacks, `Vec3` SROA, 1D/2D BCE + adaptive `ListStorage`, `.pycprof` PGO devirt/spec, LLVM 18 `-O3` backend | **100% PASS** |
| Buffer Fusion, `pyc-bindgen`, `pyc-cc`, CLI/`venv`/DWARF/`bundle` (Phases 16-19) | `Py_buffer` DAG & comprehension fusion, `libclang` `zlib.h`/`math.h` bindings, C-API/HPy dual-entry extraction + `.pyx`, drop-in `-c`/`-m`/`-O`/`-OO`/`-I`/`-g`/`--venv`, `readelf` DWARF v4 verification, static `pyc bundle` (`ldd` zero `libpyc_runtime.so`/`libpython`) | **100% PASS** |
| Full Workspace Gate (Phase 20) | `cargo test --workspace --no-fail-fast -- --test-threads=1` + `cargo clippy --workspace --all-targets -- -D warnings` + `cargo build --release --workspace` + zero-emoji & `unsafe` audits | **68 test binaries, 114/114 passed, 0 clippy warnings, 0 emojis, 0 `unsafe` in all 15 compiler crates** |

### Phase 20 CPython 3.14 Parity Gauntlet & Macro-Benchmark Suite (Release Profile)

Measured via `PYC_RT_LIB=$PWD/target/release/libpyc_runtime.so ./target/release/pyc-bench --runs 3` on Linux x86_64 against `/usr/bin/python3.14`:

- **Parity Gauntlet:** **18/18 PASS on Cranelift** (21-29 ms compile+link) and **18/18 PASS on LLVM `-O3`** (54-119 ms compile+link), covering core types, BigInt, `math.sqrt` domain/monkey-patch soundness, containers, closures, OOP/MRO/descriptors, `ExceptionGroup`/`except*`/PEP 758, generators/`async`/`await`, `match`/`case`, `collections`/`itertools`/`functools`, `json`/`struct`/`base64`/`hashlib`/`zlib`, `re`, `dataclasses`/`enum`/`fractions`/`bisect`/`heapq`, `os`/`pathlib`/`io`/`tempfile`, `threading`/`gc`/`weakref`, JIT `eval`/`exec`/`colorsys`, C-API bridge (`_decimal`/`_bz2`/`_sqlite3`/`array`), and `unittest.TestCase`. (Note: Debian's system Python 3.14 does not install upstream `Lib/test/test_*.py`, so these 18 suites are self-contained `Lib/test`-derived differential tests.)

| Benchmark | Category | CPython 3.14 | Cranelift | LLVM `-O3` | PGO + LLVM `-O3` | Best Speedup | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `oop_physics(400K)` | OOP + SROA + Shapes | 241.2 ms | 1.9 ms (124.4x) | 1.9 ms (128.7x) | 1.8 ms (136.2x) | **136.2x** | Exact |
| `matmul(150x150 x3)` | 2D BCE + SIMD | 653.7 ms | 32.7 ms (20.0x) | 13.9 ms (46.9x) | 12.1 ms (54.1x) | **54.1x** | Exact |
| `sieve(500K x8)` | Homogeneous `list[bool]` | 222.2 ms | 10.4 ms (21.3x) | 4.9 ms (44.9x) | 9.2 ms (24.3x) | **44.9x** | Exact |
| `nbody(300K)` | FP Physics (`f64` + `sqrt`) | 304.7 ms | 10.0 ms (30.6x) | 10.8 ms (28.2x) | 10.1 ms (30.1x) | **30.6x** | Exact |
| `mandelbrot(400x400)` | FP Compute | 219.5 ms | 10.0 ms (22.1x) | 7.2 ms (30.4x) | 7.3 ms (29.9x) | **30.4x** | Exact |
| `fused_arrays(150K x8)` | Buffer Comp Fusion | 108.7 ms | 16.8 ms (6.5x) | 19.0 ms (5.7x) | 18.3 ms (5.9x) | **6.5x** | Exact |
| `fib(36)` | Recursion (`i64`) | 1409.8 ms | 776.3 ms (1.8x) | 322.4 ms (4.4x) | 321.6 ms (4.4x) | **4.4x** | Exact |
| `json_regex(2K)` | Stdlib JSON + Regex | 25.7 ms | 10.7 ms (2.4x) | 24.8 ms (1.0x) | 24.6 ms (1.0x) | **2.4x** | Exact |
| `pgo_dispatch(1.5M)` | PGO Dynamic Dispatch | 121.6 ms | 333.5 ms (0.4x) | 317.3 ms (0.4x) | 159.3 ms (0.8x) | **0.8x** | Exact |
| `spectral_norm(220)` | Linear Algebra | 228.2 ms | 378.3 ms (0.6x) | 379.2 ms (0.6x) | 377.7 ms (0.6x) | **0.6x** | Exact |
| `fannkuch(9)` | Permutations (`list[i64]`) | 433.3 ms | 1124.5 ms (0.4x) | 1058.5 ms (0.4x) | 1053.0 ms (0.4x) | **0.4x** | Exact |
| **Geometric Mean** | **11 workloads** | **1.0x** | **5.3x** | **6.3x** | **6.5x** | **7.5x** | **11/11** |

Known performance gaps visible above: `pgo_dispatch` achieves a 2.0x PGO speedup over static LLVM (`317.3 ms -> 159.3 ms`) but trails CPython on integer kernels because chained `CheckedInt*` ops stay boxed on impure functions; `spectral_norm` suffers from inlining pure `eval_a` into an impure caller before specialization; `fannkuch` indexes lists inside `while` loops not yet handled by `loop_opt` BCE.

## Development

```bash
# Build all 22 crates + libpyc_runtime.{so,a} in release mode
cargo build --release --workspace

# Run the entire test suite (recommended single-threaded for timed benchmark tests)
cargo build -p pyc-runtime && cargo test --workspace -- --test-threads=1

# Enforce zero warnings, unsafe_code = "deny", and zero unwrap/expect
cargo clippy --workspace --all-targets -- -D warnings

# Run Criterion frontend throughput benchmarks
cargo bench -p pyc-parser
```

## License

MIT — see [LICENSE](LICENSE).
