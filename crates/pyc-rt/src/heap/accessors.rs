//! Arena-backed object allocation, type lookup, and `TbName`/`TracebackFrame` tables.

#[allow(unused_imports)]
use super::*;

/// Allocates a [`PyObject`] into the calling thread's home shard.
#[inline]
pub fn alloc(obj: PyObject) -> PyVal {
    crate::arena::alloc(obj)
}

/// Boxes a 64-bit signed integer inline if 48-bit, or as `PyObject::BigInt` in home shard.
#[inline]
pub fn make_int(n: i64) -> PyVal {
    match PyVal::try_from_inline_int(n) {
        Some(v) => v,
        None => crate::arena::alloc(PyObject::BigInt(BigInt::from(n))),
    }
}

/// Boxes a `BigInt`, demoting to 48-bit inline int whenever it fits.
#[inline]
pub fn make_bigint(n: BigInt) -> PyVal {
    if let Some(small) = n.to_i64()
        && let Some(inline) = PyVal::try_from_inline_int(small)
    {
        return inline;
    }
    crate::arena::alloc(PyObject::BigInt(n))
}

/// Allocates or returns a cached immortal `PyStr` (zero global runtime lock!).
#[inline]
pub fn make_str(s: impl Into<String>) -> PyVal {
    let s = s.into();
    if s.is_empty() {
        if let Some(cache) = *crate::arena::read_rw(ascii_cache_lock()) {
            return cache.empty_str;
        }
    } else if s.len() == 1
        && s.is_ascii()
        && let Some(cache) = *crate::arena::read_rw(ascii_cache_lock())
    {
        return cache.ascii_chars[s.as_bytes()[0] as usize];
    }
    crate::arena::alloc(PyObject::Str(crate::str_storage::PyStr::from_string(s)))
}

/// Allocates or returns a cached immortal `PyStr` from an existing `PyStr`.
#[inline]
pub fn make_pystr(s: crate::str_storage::PyStr) -> PyVal {
    if s.is_empty() {
        if let Some(cache) = *crate::arena::read_rw(ascii_cache_lock()) {
            return cache.empty_str;
        }
    } else if s.char_len() == 1
        && let Some(b) = s.ascii_byte_at(0)
        && let Some(cache) = *crate::arena::read_rw(ascii_cache_lock())
    {
        return cache.ascii_chars[b as usize];
    }
    crate::arena::alloc(PyObject::Str(s))
}

/// Returns the immortal cached single-byte ASCII string for `b < 128` (zero allocation!).
#[inline]
pub fn ascii_char_val(b: u8) -> PyVal {
    if let Some(cache) = *crate::arena::read_rw(ascii_cache_lock()) {
        return cache.ascii_chars[(b & 0x7f) as usize];
    }
    make_str((b as char).to_string())
}

#[inline]
pub fn make_dict_empty() -> PyVal {
    crate::arena::alloc(PyObject::Dict(crate::dict_storage::PyDict::new()))
}

#[inline]
pub fn make_dict_fast(pairs: Vec<(PyVal, PyVal)>) -> PyVal {
    let d = crate::dict_storage::PyDict::from_fast_pairs(pairs);
    crate::arena::alloc(PyObject::Dict(d))
}

pub fn make_str_dict(entries: &[(String, PyVal)]) -> PyVal {
    let pairs: Vec<(PyVal, PyVal)> = entries
        .iter()
        .map(|(k, v)| (make_str(k.clone()), *v))
        .collect();
    make_dict_fast(pairs)
}

#[inline]
pub fn make_set_empty() -> PyVal {
    crate::arena::alloc(PyObject::Set(crate::dict_storage::PySet::new()))
}

#[inline]
pub fn make_list(vals: Vec<PyVal>) -> PyVal {
    crate::arena::alloc(PyObject::List(crate::list_storage::PyList::from_vals(vals)))
}

#[inline]
pub fn alloc_pylist(pl: crate::list_storage::PyList) -> PyVal {
    crate::arena::alloc(PyObject::List(pl))
}

/// Extracts an `i64` from an inline int, `bool`, or immutable `BigInt` (zero lock!).
#[inline]
pub fn as_i64(v: PyVal) -> Option<i64> {
    if let Some(n) = v.as_inline_int() {
        return Some(n);
    }
    if let Some(b) = v.as_bool() {
        return Some(i64::from(b));
    }
    let id = v.as_obj()?;
    crate::arena::with_obj(id, |obj| match obj {
        PyObject::BigInt(bi) => bi.to_i64(),
        _ => None,
    })?
}

/// Extracts a `BigInt` from an inline int, `bool`, or immutable `BigInt` (zero lock!).
#[inline]
pub fn as_bigint(v: PyVal) -> Option<BigInt> {
    if let Some(n) = v.as_inline_int() {
        return Some(BigInt::from(n));
    }
    if let Some(b) = v.as_bool() {
        return Some(BigInt::from(i64::from(b)));
    }
    let id = v.as_obj()?;
    crate::arena::with_obj(id, |obj| match obj {
        PyObject::BigInt(bi) => Some(bi.clone()),
        _ => None,
    })?
}

/// Extracts an `f64` from a float, inline int, `bool`, or immutable `BigInt` (zero lock!).
#[inline]
pub fn as_f64(v: PyVal) -> Option<f64> {
    if let Some(f) = v.as_float() {
        return Some(f);
    }
    if let Some(n) = v.as_inline_int() {
        return Some(n as f64);
    }
    if let Some(b) = v.as_bool() {
        return Some(if b { 1.0 } else { 0.0 });
    }
    let id = v.as_obj()?;
    crate::arena::with_obj(id, |obj| match obj {
        PyObject::BigInt(bi) => bi.to_f64(),
        _ => None,
    })?
}

/// Raises an exception on the calling thread using only a shared `RwLock::read` for class lookup.
pub fn raise_msg(exc_name: &str, msg: impl Into<String>) -> PyVal {
    let cls = with_rt(|rt| {
        rt.exc_classes
            .get(exc_name)
            .copied()
            .or_else(|| rt.exc_classes.get("Exception").copied())
            .unwrap_or(PyVal::NONE)
    });
    let msg_val = make_str(msg);
    let mut pe = PyException::new(cls, exc_name.to_owned(), vec![msg_val], None);
    crate::frame::populate_new_exception_meta(&mut pe);
    let exc = crate::arena::alloc(PyObject::Exception(pe));
    crate::arena::inc_ref_val(exc);
    set_thread_exc(Some(exc));
    crate::frame::on_raise_event(exc);
    PyVal::NONE
}

/// Reads element `idx` from list `id` under only that list's per-object read lock.
pub fn list_get(id: ObjId, idx: usize) -> Option<PyVal> {
    let raw = crate::arena::with_obj(id, |obj| match obj {
        PyObject::List(pl) => pl.get_raw(idx),
        _ => None,
    })??;
    Some(match raw {
        Ok(v) => v,
        Err(i) => make_int(i),
    })
}

/// Extracts all elements of list `id` under only that list's per-object read lock.
pub fn list_to_vals(id: ObjId) -> Option<Vec<PyVal>> {
    let fast = crate::arena::with_obj(id, |obj| match obj {
        PyObject::List(pl) => Some(pl.try_to_vals_inline()),
        _ => None,
    })??;
    Some(match fast {
        Ok(v) => v,
        Err(raw) => raw.into_iter().map(make_int).collect(),
    })
}

/// Ensures list `id` uses `ListStorage::Dyn` under its per-object write lock.
pub fn list_widen_dyn(id: ObjId) {
    let _ = crate::arena::with_obj_mut(id, |obj| {
        if let PyObject::List(pl) = obj
            && !matches!(pl.storage, crate::list_storage::ListStorage::Dyn(_))
        {
            let vals = match pl.try_to_vals_inline() {
                Ok(v) => v,
                Err(raw) => raw.into_iter().map(make_int).collect(),
            };
            pl.storage = crate::list_storage::ListStorage::Dyn(vals);
        }
    });
}

/// Appends `val` to list `id` under ONLY that list's per-object write lock (zero global lock!).
pub fn list_push(id: ObjId, val: PyVal) {
    let _ = crate::arena::with_obj_mut(id, |obj| {
        let PyObject::List(pl) = obj else {
            return;
        };
        let needs_widen = match &mut pl.storage {
            crate::list_storage::ListStorage::Empty => {
                if let Some(b) = val.as_bool() {
                    pl.storage = crate::list_storage::ListStorage::Bool(vec![u8::from(b)]);
                    return;
                }
                if let Some(i) = val.as_inline_int() {
                    pl.storage = crate::list_storage::ListStorage::Int64(vec![i]);
                    return;
                }
                if let Some(f) = val.as_float() {
                    pl.storage = crate::list_storage::ListStorage::Float64(vec![f]);
                    return;
                }
                true
            }
            crate::list_storage::ListStorage::Bool(v) => {
                if let Some(b) = val.as_bool() {
                    v.push(u8::from(b));
                    return;
                }
                true
            }
            crate::list_storage::ListStorage::Int64(v) => {
                if let Some(i) = val.as_inline_int() {
                    v.push(i);
                    return;
                }
                true
            }
            crate::list_storage::ListStorage::Float64(v) => {
                if let Some(f) = val.as_float() {
                    v.push(f);
                    return;
                }
                true
            }
            crate::list_storage::ListStorage::Dyn(_) => false,
        };
        if needs_widen {
            let vals = match pl.try_to_vals_inline() {
                Ok(v) => v,
                Err(raw) => raw.into_iter().map(make_int).collect(),
            };
            pl.storage = crate::list_storage::ListStorage::Dyn(vals);
        }
        crate::arena::inc_ref_val(val);
        if let crate::list_storage::ListStorage::Dyn(v) = &mut pl.storage {
            v.push(val);
        }
    });
}

/// Sets `list[idx] = val` under ONLY that list's per-object write lock (zero global lock!).
pub fn list_set(id: ObjId, idx: usize, val: PyVal) -> Option<PyVal> {
    crate::arena::with_obj_mut(id, |obj| {
        let PyObject::List(pl) = obj else {
            return None;
        };
        let needs_widen = match &mut pl.storage {
            crate::list_storage::ListStorage::Bool(v) => {
                if let Some(b) = val.as_bool() {
                    v[idx] = u8::from(b);
                    return None;
                }
                true
            }
            crate::list_storage::ListStorage::Int64(v) => {
                if let Some(i) = val.as_inline_int() {
                    v[idx] = i;
                    return None;
                }
                true
            }
            crate::list_storage::ListStorage::Float64(v) => {
                if let Some(f) = val.as_float() {
                    v[idx] = f;
                    return None;
                }
                true
            }
            crate::list_storage::ListStorage::Dyn(_) => false,
            crate::list_storage::ListStorage::Empty => return None,
        };
        if needs_widen {
            let vals = match pl.try_to_vals_inline() {
                Ok(v) => v,
                Err(raw) => raw.into_iter().map(make_int).collect(),
            };
            pl.storage = crate::list_storage::ListStorage::Dyn(vals);
        }
        crate::arena::inc_ref_val(val);
        if let crate::list_storage::ListStorage::Dyn(v) = &mut pl.storage {
            return Some(std::mem::replace(&mut v[idx], val));
        }
        None
    })?
}

/// Removes and returns element at `idx` from list `id` under only its per-object write lock.
pub fn list_remove_at(id: ObjId, idx: usize) -> Option<PyVal> {
    let raw = crate::arena::with_obj_mut(id, |obj| match obj {
        PyObject::List(pl) => pl.remove_at(idx),
        _ => None,
    })??;
    Some(match raw {
        Ok(v) => v,
        Err(i) => make_int(i),
    })
}

/// Returns the C3 MRO vector for `cls` (zero global runtime lock!).
pub fn class_mro_arena(cls: PyVal) -> Vec<PyVal> {
    if let Some(id) = cls.as_obj()
        && let Some(Some(mro)) = crate::arena::with_obj(id, |obj| match obj {
            PyObject::Class(c) if !c.mro.is_empty() => Some(c.mro.clone()),
            _ => None,
        })
    {
        return mro;
    }
    vec![cls]
}

/// Checks if `cls` inherits from `target_cls` using per-class read locks (zero global lock!).
pub fn is_subclass_arena(cls: PyVal, target_cls: PyVal) -> bool {
    if cls == target_cls {
        return true;
    }
    if let Some(id) = cls.as_obj()
        && let Some(Some(found)) = crate::arena::with_obj(id, |obj| match obj {
            PyObject::Class(c) if !c.mro.is_empty() => Some(c.mro.contains(&target_cls)),
            _ => None,
        })
    {
        return found;
    }
    let mut stack = vec![cls];
    let mut depth = 0usize;
    while let Some(cur) = stack.pop() {
        if cur == target_cls {
            return true;
        }
        depth += 1;
        if depth > 64 {
            break;
        }
        if let Some(id) = cur.as_obj()
            && let Some(bases) = crate::arena::with_obj(id, |obj| match obj {
                PyObject::Class(c) => c.bases.clone(),
                _ => Vec::new(),
            })
        {
            stack.extend(bases);
        }
    }
    false
}

/// Looks up attribute `name` on class `cls` following exact C3 MRO order (zero global lock!).
pub fn class_lookup_arena(cls: PyVal, name: &str) -> Option<PyVal> {
    let mro = class_mro_arena(cls);
    for cur in mro {
        if let Some(cid) = cur.as_obj()
            && let Some(Some(v)) = crate::arena::with_obj(cid, |obj| match obj {
                PyObject::Class(mc) => mc.attrs.get(name),
                _ => None,
            })
        {
            return Some(v);
        }
    }
    None
}

/// Looks up attribute `name` in `obj_type.__mro__` strictly AFTER `start_type` (exact `super()`).
pub fn class_lookup_after_arena(obj_type: PyVal, start_type: PyVal, name: &str) -> Option<PyVal> {
    let mro = class_mro_arena(obj_type);
    let pos = mro.iter().position(|&c| c == start_type)?;
    for &cur in &mro[pos + 1..] {
        if let Some(cid) = cur.as_obj()
            && let Some(Some(v)) = crate::arena::with_obj(cid, |obj| match obj {
                PyObject::Class(mc) => mc.attrs.get(name),
                _ => None,
            })
        {
            return Some(v);
        }
    }
    None
}

// =========================================================================
// Global SharedRuntime (Concurrent RwLock) & Per-Thread ThreadState
// =========================================================================

pub(super) static SHARED_RUNTIME: OnceLock<RwLock<RuntimeState>> = OnceLock::new();
pub(super) static NEXT_TID: AtomicU32 = AtomicU32::new(0);
/// PEP 509 / CPython 3.12-style watchpoint epoch bumped whenever a module function/callable binding is monkey-patched.
pub(super) static GLOBAL_FN_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Type-dictionary watchpoint epoch bumped whenever any class attribute is mutated or deleted.
pub(super) static TYPE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Monotonic global/class mutation epoch counter (Phase 12 watchpoint foundation).
pub(super) static MUTATION_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub fn bump_epoch() {
    MUTATION_EPOCH.fetch_add(1, Ordering::Release);
}

#[inline]
pub fn get_epoch() -> u64 {
    MUTATION_EPOCH.load(Ordering::Acquire)
}

#[inline]
pub fn bump_global_fn_epoch() {
    GLOBAL_FN_EPOCH.fetch_add(1, Ordering::Release);
}

#[inline]
pub fn get_global_fn_epoch() -> u64 {
    GLOBAL_FN_EPOCH.load(Ordering::Acquire)
}

#[inline]
pub fn bump_type_epoch() {
    TYPE_EPOCH.fetch_add(1, Ordering::Release);
}

#[inline]
pub fn get_type_epoch() -> u64 {
    TYPE_EPOCH.load(Ordering::Acquire)
}

/// Compact `Copy` handle for interned traceback filename / function-name strings
/// (zero `Arc::clone` / `Arc::drop` on hot Python function entry/exit!).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub struct TbName(pub u32);

/// Reserved [`TbName`] ID for `"<module>"`.
pub const TB_NAME_MODULE: TbName = TbName(0);

pub(super) struct TbNameTable {
    pub(super) names: Vec<Arc<str>>,
    pub(super) by_str: FxHashMap<Arc<str>, TbName>,
}

impl TbNameTable {
    pub(super) fn new() -> Self {
        let mod_name: Arc<str> = Arc::from("<module>");
        let mut by_str = FxHashMap::default();
        by_str.insert(Arc::clone(&mod_name), TB_NAME_MODULE);
        Self {
            names: vec![mod_name],
            by_str,
        }
    }
}

pub(super) static TB_NAME_TABLE: OnceLock<RwLock<TbNameTable>> = OnceLock::new();

pub(super) fn tb_name_table() -> &'static RwLock<TbNameTable> {
    TB_NAME_TABLE.get_or_init(|| RwLock::new(TbNameTable::new()))
}

/// Interns `text` into the process-wide [`TbName`] table (called once per cold code site).
pub fn intern_tb_name(text: &str) -> TbName {
    if text == "<module>" {
        return TB_NAME_MODULE;
    }
    {
        let guard = crate::arena::read_rw(tb_name_table());
        if let Some(&id) = guard.by_str.get(text) {
            return id;
        }
    }
    let mut guard = crate::arena::write_rw(tb_name_table());
    if let Some(&id) = guard.by_str.get(text) {
        return id;
    }
    let id = TbName(u32::try_from(guard.names.len()).unwrap_or(0));
    let arc: Arc<str> = Arc::from(text);
    guard.names.push(Arc::clone(&arc));
    guard.by_str.insert(arc, id);
    id
}

impl TbName {
    /// Resolves this interned name back to an `Arc<str>` (cold path: exceptions, tracing, `sys._getframe`).
    pub fn to_arc(self) -> Arc<str> {
        let guard = crate::arena::read_rw(tb_name_table());
        guard
            .names
            .get(self.0 as usize)
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::from("<unknown>"))
    }
}

/// Shadow-stack frame entry for CPython-exact multi-frame tracebacks, lazy `Frame`
/// materialization, `f_locals`, `sys.settrace`, and PEP 669 `sys.monitoring`.
#[derive(Clone, Debug)]
pub struct TracebackFrame {
    pub file: TbName,
    pub func: TbName,
    pub first_line: u32,
    pub line: u32,
    pub last_traced_line: u32,
    pub lasti: i32,
    pub argcount: u32,
    pub is_module: bool,
    pub globals: Option<PyVal>,
    pub locals: Vec<(std::sync::Arc<str>, PyVal)>,
    pub local_trace: Option<PyVal>,
    pub code_obj: Option<PyVal>,
    /// Unique non-zero per-thread ID for live `PyFrame` identity and live `f_lineno`/`f_locals` reads.
    pub frame_id: u64,
    /// Cached lazily materialized `PyObject::Frame` while this frame is live on the stack.
    pub frame_obj: Option<PyVal>,
}

impl TracebackFrame {
    /// Captures a lightweight immutable snapshot for lazy exception `__traceback__` objects.
    pub fn snapshot(&self) -> TracebackFrameSnapshot {
        if let Some(g) = self.globals {
            crate::arena::inc_ref_val(g);
        }
        for &(_, v) in &self.locals {
            crate::arena::inc_ref_val(v);
        }
        TracebackFrameSnapshot {
            file: self.file.to_arc(),
            func: self.func.to_arc(),
            first_line: self.first_line,
            line: self.line,
            lasti: self.lasti,
            argcount: self.argcount,
            is_module: self.is_module,
            globals: self.globals,
            locals: self.locals.clone(),
        }
    }
}

/// Adaptive exact accumulator for streaming `sum()` and `sum(genexpr)` loops (zero BigInt alloc up to 128 bits!).
#[derive(Clone, Debug)]
pub enum SumAcc {
    I128(i128),
    Float(f64),
    Big(BigInt),
    Dyn(PyVal),
}

pub(super) fn shared_rt() -> &'static RwLock<RuntimeState> {
    SHARED_RUNTIME.get_or_init(|| RwLock::new(RuntimeState::new()))
}

/// Per-OS-thread execution state (exceptions, closure env frames, temp pools, super() frames,
/// PEP 567 contextvars, cooperative `asyncio` task queue, active module globals stack,
/// Phase 12 overflow deopt flag, shadow traceback stack, streaming sum accumulators,
/// active handled-exception stack, and per-thread `sys.settrace`/`sys.setprofile` hooks).
#[derive(Debug)]
pub struct ThreadLocalState {
    pub tid: u32,
    pub pending_exc: Option<PyVal>,
    /// Stack of active exceptions currently being handled inside enclosing `except` clauses
    /// (for `sys.exc_info()`, `sys.exception()`, bare `raise`, and implicit `__context__`).
    pub handled_exc_stack: Vec<PyVal>,
    pub env_stack: Vec<Vec<PyVal>>,
    /// Flat per-thread temporary-root stack + per-frame start marks (zero `Vec::new()` per call!).
    pub temp_pool: Vec<ObjId>,
    pub temp_marks: Vec<usize>,
    /// Active Python call frames: `(defining_class, first_positional_arg)` for 0-arg `super()` & `__class__`.
    pub call_stack: Vec<(Option<PyVal>, Option<PyVal>)>,
    /// Recursion guard for custom `__getattribute__` / `__setattr__` / `__delattr__`.
    pub in_attr_hook: Vec<(ObjId, String)>,
    /// `StopIteration.value` returned by the most recently finished sub-generator / awaitable.
    pub last_stop_value: PyVal,
    /// Active PEP 567 `contextvars` bindings (`ContextVar.id -> PyVal`).
    pub context_vars: Vec<(u64, PyVal)>,
    /// Active `asyncio.run()` cooperative event-loop task queue.
    pub event_loop_tasks: Vec<ObjId>,
    /// Active module/eval/exec globals namespaces (`Some(Module|Dict)` or `None` for `__main__`).
    pub globals_stack: Vec<Option<PyVal>>,
    /// Phase 12 hardware-overflow deoptimization flag for pure specialized `i64` functions.
    pub deopt_requested: bool,
    /// Live shadow call stack for CPython-exact tracebacks & lazy `Frame` introspection.
    pub tb_stack: Vec<TracebackFrame>,
    /// Captured traceback snapshot at the exact point the active exception was raised.
    pub captured_tb: Vec<TracebackFrame>,
    /// Active fast streaming `sum()` accumulators.
    pub sum_accs: Vec<SumAcc>,
    /// Per-thread `sys.settrace` callback (`None` when disabled).
    pub trace_fn: Option<PyVal>,
    /// Per-thread `sys.setprofile` callback (`None` when disabled).
    pub profile_fn: Option<PyVal>,
    /// Re-entrancy guard preventing trace/profile/monitoring callbacks from tracing themselves.
    pub in_trace_hook: bool,
    /// Monotonic counter assigning unique non-zero IDs to live shadow frames on this thread.
    pub next_frame_id: u64,
}

impl ThreadLocalState {
    pub(super) fn new() -> Self {
        Self {
            tid: NEXT_TID.fetch_add(1, Ordering::Relaxed),
            pending_exc: None,
            handled_exc_stack: Vec::new(),
            env_stack: Vec::new(),
            temp_pool: Vec::with_capacity(64),
            temp_marks: Vec::with_capacity(32),
            call_stack: Vec::with_capacity(32),
            in_attr_hook: Vec::new(),
            last_stop_value: PyVal::NONE,
            context_vars: Vec::new(),
            event_loop_tasks: Vec::new(),
            globals_stack: Vec::new(),
            deopt_requested: false,
            tb_stack: Vec::with_capacity(32),
            captured_tb: Vec::new(),
            sum_accs: Vec::new(),
            trace_fn: None,
            profile_fn: None,
            in_trace_hook: false,
            next_frame_id: 1,
        }
    }
}
