//! Unified Static Runtime Archive (`libpyc_runtime.a`).
//!
//! Combines `pyc-rt` (core NaN-boxed runtime), `pyc-stdlib` (core standard library), and
//! `pyc-jit` (embedded Cranelift JIT for `eval`/`exec`/dynamic `.py` import) into a SINGLE
//! Rust `staticlib` archive with zero duplicate `std` symbols.

#![allow(unsafe_code)]

pub use pyc_capi::*;

/// Initializes all extended runtime subsystems (`pyc-stdlib`, `pyc-jit`, Phase 11 `pyc-capi`, Phase 10 `pyc-capi-bridge`).
/// Called immediately after `pyc_rt_init()` in every AOT-compiled `main()`.
#[unsafe(no_mangle)]
pub extern "C" fn pyc_runtime_init() {
    pyc_rt::heap::init_runtime();
    pyc_stdlib::init_stdlib();
    pyc_jit::init_jit();
    pyc_capi::init_native_capi();
    pyc_capi_bridge::init_capi_bridge();
}
