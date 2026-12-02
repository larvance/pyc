//! Phase 6 Runtime (`pyc-rt`): IEEE-754 64-bit NaN-boxed `PyVal`, pinned slab allocator,
//! PEP 703-style biased reference counting, trial-deletion cycle GC, `weakref`,
//! OS multi-threading (`threading`/`queue`), and thin C-ABI linkage shim.

#[deny(unsafe_code)]
pub mod arena;
pub mod buffer_ops;
pub mod builtins;
pub mod codecs;
pub mod coro;
pub mod dict_storage;
pub mod dlpack;
pub mod ffi;
pub mod fmt;
#[deny(unsafe_code)]
pub mod frame;
pub mod gc;
#[deny(unsafe_code)]
pub mod heap;
pub mod hooks;
pub mod ic;
pub mod list_storage;
pub mod native_ffi;
pub mod object_model;
pub mod ops;
pub mod pgo;
pub mod shape;
pub mod str_storage;
pub mod threading;
pub mod val;
pub mod venv;

pub use dict_storage::{DictViewKind, OrderedAttrMap, PyDict, PySet};
pub use heap::{init_runtime, reset_runtime};
pub use list_storage::{ListStorage, PyList};
pub use str_storage::{PyStr, StrBuf};
pub use val::{ObjId, PyVal};
