# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report vulnerabilities privately via GitHub Security Advisories for `larvance/pyc` (Repository **Security** tab -> **Advisories** -> **Report a vulnerability**). Include:

- Affected `pyc` version (`pyc --version`), target triple (`pyc target host`), and backend (`cranelift` or `llvm`).
- Minimal reproduction input (`.py` source, C/C++ header, or wheel archive) and exact command flags.
- Observed impact (crash, memory corruption, sandbox escape, or miscompilation).

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with the reporter before publishing advisories.

## Security & Trust Boundaries

- **Compiler Frontend & Middle-End (Untrusted Input Hardened):** Lexing, parsing, semantic analysis, IR lowering, optimization, and codegen are written in pure safe Rust (`unsafe_code = "deny"`, zero `unwrap`/`expect`) and continuously fuzz-tested so malformed or adversarial Python source files must produce structured diagnostics without panics or memory corruption.
- **Compiled Executables, Runtime & Interop:** Executing compiled Python code runs with the same OS privileges as the invoking process, identical to CPython. Loading native C/C++/Cython extensions (`pyc-capi`, `pyc-capi-bridge`, `ctypes`), running `eval()`/`exec()` via `pyc-jit`, or installing third-party wheels executes untrusted native/Python code and should only be performed on trusted inputs or within an OS-level sandbox.
- **Deterministic Releases:** Official release archives include `SHA256SUMS.txt` checksums; user binaries can also be built deterministically with `pyc build --reproducible` / `pyc bundle --reproducible`.
