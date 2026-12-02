//! `pyc-cc`: source-level extension retargeter and hybrid Cython (`.pyx`/`.pxd`) compiler.
//!
//! - [`pyx`] + [`pyx_ast`] + [`pyx_parser`] + [`pyx_lower`] + [`pyx_c_shim`]: hybrid Cython 2.0
//!   compiler routing typed scalars, `cdef class`, 1D/2D typed memoryviews, `for ... from`, and
//!   `prange` directly to native `pyc-ir`, while compiling `cdef struct`/`union`/`enum`/`ctypedef`,
//!   pointers, fixed C arrays, `sizeof`, and `cdef extern from` into clean-room C99 shims called
//!   via unboxed `__pyc_native__`.
//! - [`driver`]: recompiles CPython C-API and HPy extension sources against the clean-room pyc
//!   headers and names the artifacts the pyc runtime loads (`.pyc_capi.so` / `.hpy.so`).
//! - [`extract`]: libclang dual-entry kernel extractor synthesizing `__pyc_unboxed_<fn>` entry
//!   points (marshaling stripped) next to the untouched `PyObject*` entry points.

#![deny(unsafe_code)]

pub mod cpp_extract;
pub mod driver;
pub mod extract;
pub mod pyx;
pub mod pyx_ast;
pub mod pyx_c_shim;
pub mod pyx_lower;
pub mod pyx_parser;

pub use driver::{CompileOutput, CompileRequest, capi_include_dir, compile_extension};
pub use extract::{
    Abi, ExtractOptions, Extraction, KernelParam, SkippedKernel, UnboxedEntry, extract_kernels,
    render_fast_stub,
};
pub use pyx::{PyxCompileOutput, PyxCompileRequest, PyxOutput, compile_pyx, translate_pyx};
