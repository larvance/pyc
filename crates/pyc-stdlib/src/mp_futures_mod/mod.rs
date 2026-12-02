//! Phase 34 Concurrency Stdlib: `concurrent`, `concurrent.futures` (`ThreadPoolExecutor`,
//! `ProcessPoolExecutor`, `Future`, `as_completed`, `wait`), `multiprocessing` (`Process`,
//! `Queue`, `Pipe`, `Pool`, `Value`, `Array`, `Lock`, `RLock`, `Event`, `Semaphore`, `Manager`),
//! and `multiprocessing.shared_memory` (`SharedMemory`).
//!
//! All POSIX syscalls (`fork`, `pipe`, `socketpair`, `poll`, `waitpid`, `mmap`, `shm_open`) are
//! strictly isolated inside `mod os_ipc`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use pyc_rt::arena::{BlockingScope, PythonThreadGuard};
use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, dec_ref, frame_enter, frame_exit, inc_ref, set_thread_exc};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::pickle_logging_mod::{pickle_dumps_bytes, pickle_loads_bytes};
use crate::{
    as_bytes_exact, as_f64, as_i64, as_str_exact, collect_seq, ensure_exc_subclass,
    extract_payload, kw_get, make_exc_instance, make_fn, make_module, make_native_obj,
    make_native_obj_with, pin, py_bytes_val, py_dict_val, py_int_val, py_io_err, py_list_val,
    py_str_val, py_tuple_val, raise_exc,
};

// =========================================================================
// Shared Pending Exception Helper (RC-Safe)
// =========================================================================

mod futures_pool;
mod ipc_shm;
mod mp_api;
#[allow(unsafe_code)]
mod os_ipc;
mod process_pool;

#[allow(unused_imports)]
use futures_pool::*;
pub(crate) use ipc_shm::build_shared_memory_module;
#[allow(unused_imports)]
use ipc_shm::*;
pub(crate) use mp_api::build_multiprocessing_module;
#[allow(unused_imports)]
use mp_api::*;
#[allow(unused_imports)]
use process_pool::*;
pub(crate) use process_pool::{build_concurrent_futures_module, build_concurrent_pkg_module};
