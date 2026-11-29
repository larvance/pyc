//! `pyc-cc`: source-level extension retargeter.
//!
//! - [`pyx`]: typed Cython frontend (typed `.pyx` -> Python source -> `pyc-ir`, no C-API glue).
//! - [`driver`]: recompiles CPython C-API and HPy extension sources against the clean-room pyc
//!   headers and names the artifacts the pyc runtime loads (`.pyc_capi.so` / `.hpy.so`).
//! - [`extract`]: libclang dual-entry kernel extractor synthesizing `__pyc_unboxed_<fn>` entry
//!   points (marshaling stripped) next to the untouched `PyObject*` entry points.

pub mod driver;
pub mod extract;
pub mod pyx;

pub use driver::{CompileOutput, CompileRequest, capi_include_dir, compile_extension};
pub use extract::{
    Abi, ExtractOptions, Extraction, KernelParam, SkippedKernel, UnboxedEntry, extract_kernels,
    render_fast_stub,
};
pub use pyx::{PyxOutput, translate_pyx};
