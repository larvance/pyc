//! Phase 6 Runtime Heap: Pinned Slab Allocator, PEP 703-style Biased Reference Counting,
//! deterministic `__del__` finalization, thread-safe `SharedRuntime`, and per-thread `ThreadState`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use rustc_hash::FxHashMap;

use crate::val::{ObjId, PyVal};

/// Uniform C-ABI dynamic thunk signature registered by compiled modules at startup.
pub type CompiledThunk = extern "C" fn(*const u64, u32) -> u64;

/// Built-in Python function identifiers.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum BuiltinId {
    Print,
    Len,
    Range,
    Abs,
    Min,
    Max,
    Sum,
    Int,
    Float,
    Str,
    Bool,
    List,
    Tuple,
    Dict,
    Set,
    Bytes,
    Complex,
    Chr,
    Ord,
    Repr,
    Ascii,
    Type,
    IsInstance,
    IsSubclass,
    Enumerate,
    Zip,
    Sorted,
    Reversed,
    Any,
    All,
    Map,
    Filter,
    Pow,
    DivMod,
    Round,
    Hex,
    Bin,
    Oct,
    Hash,
    Id,
    GetAttr,
    SetAttr,
    HasAttr,
    Callable,
    Iter,
    Next,
    // Math module builtins
    MathSqrt,
    MathSin,
    MathCos,
    MathTan,
    MathFloor,
    MathCeil,
    MathFabs,
    MathLog,
    MathLog2,
    MathLog10,
    MathExp,
    MathPow,
    MathGcd,
    MathFactorial,
    MathIsNan,
    MathIsInf,
    // Time module builtins
    TimePerfCounter,
    TimeTime,
    TimeSleep,
    // Functools module builtins
    FunctoolsReduce,
    // GC module builtins (Phase 6)
    GcCollect,
    GcEnable,
    GcDisable,
    GcIsEnabled,
    GcGetCount,
    GcGetStats,
    // Weakref module builtins (Phase 6)
    WeakRefNew,
    // Threading & queue builtins (Phase 6)
    ThreadingThread,
    ThreadingLock,
    ThreadingRLock,
    ThreadingEvent,
    ThreadingCurrentIdent,
    QueueNew,
    // Complete Object Model builtins (Phase 7)
    Property,
    ClassMethod,
    StaticMethod,
    Super,
    DelAttr,
    Vars,
    Dir,
    Format,
    ObjectNew,
    TypeNew,
    TypeCall,
    // Asyncio & ContextVars builtins (Phase 8)
    AsyncioRun,
    AsyncioSleep,
    AsyncioGather,
    AsyncioCreateTask,
    ContextVarNew,
    ContextNew,
    CopyContext,
    // Dynamic eval/exec, file I/O & imports (Phase 9)
    Eval,
    Exec,
    Compile,
    Globals,
    Locals,
    Open,
    BuiltinImport,
    MemoryView,
    SysIntern,
}

/// Built-in type kind for `isinstance`, `type()`, and class construction.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum BuiltinType {
    Object,
    NoneType,
    Bool,
    Int,
    Float,
    Complex,
    Str,
    Bytes,
    List,
    Tuple,
    Dict,
    Set,
    Range,
    Slice,
    Function,
    Type,
    Module,
    Exception,
    WeakRef,
    Thread,
    Lock,
    Event,
    Queue,
    Property,
    ClassMethod,
    StaticMethod,
    Super,
    NotImplementedType,
    Code,
    Generator,
    Coroutine,
    AsyncGenerator,
    ContextVar,
    Context,
    Token,
    Task,
    DictKeys,
    DictValues,
    DictItems,
}

/// Built-in method kind attached to strings, lists, dicts, sets, threading primitives, etc.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum BuiltinMethodKind {
    // str
    StrUpper,
    StrLower,
    StrStrip,
    StrLStrip,
    StrRStrip,
    StrSplit,
    StrRSplit,
    StrSplitLines,
    StrJoin,
    StrReplace,
    StrStartsWith,
    StrEndsWith,
    StrFind,
    StrRFind,
    StrIndex,
    StrRIndex,
    StrCount,
    StrIsDigit,
    StrIsAlpha,
    StrIsAlnum,
    StrIsSpace,
    StrIsAscii,
    StrIsDecimal,
    StrIsNumeric,
    StrIsIdentifier,
    StrIsLower,
    StrIsUpper,
    StrIsTitle,
    StrIsPrintable,
    StrTitle,
    StrCapitalize,
    StrSwapCase,
    StrCaseFold,
    StrRemovePrefix,
    StrRemoveSuffix,
    StrPartition,
    StrRPartition,
    StrCenter,
    StrLJust,
    StrRJust,
    StrZFill,
    StrExpandTabs,
    StrTranslate,
    StrFormat,
    StrFormatMap,
    StrEncode,
    // list
    ListAppend,
    ListExtend,
    ListPop,
    ListInsert,
    ListRemove,
    ListReverse,
    ListSort,
    ListCopy,
    ListClear,
    ListIndex,
    ListCount,
    // tuple
    TupleCount,
    TupleIndex,
    // dict
    DictGet,
    DictKeys,
    DictValues,
    DictItems,
    DictPop,
    DictPopItem,
    DictUpdate,
    DictSetDefault,
    DictCopy,
    DictClear,
    DictViewIsDisjoint,
    // set
    SetAdd,
    SetRemove,
    SetDiscard,
    SetPop,
    SetUpdate,
    SetUnion,
    SetIntersection,
    SetDifference,
    SetSymmetricDifference,
    SetIsSubset,
    SetIsSuperset,
    SetIsDisjoint,
    SetCopy,
    SetClear,
    // bytes
    BytesDecode,
    BytesHex,
    BytesUpper,
    BytesLower,
    BytesStrip,
    BytesLStrip,
    BytesRStrip,
    BytesSplit,
    BytesRSplit,
    BytesJoin,
    BytesReplace,
    BytesStartsWith,
    BytesEndsWith,
    BytesFind,
    BytesRFind,
    BytesIndex,
    BytesCount,
    BytesRemovePrefix,
    BytesRemoveSuffix,
    BytesPartition,
    BytesRPartition,
    // threading.Thread (Phase 6)
    ThreadStart,
    ThreadJoin,
    ThreadIsAlive,
    // threading.Lock / RLock (Phase 6)
    LockAcquire,
    LockRelease,
    LockEnter,
    LockExit,
    // threading.Event (Phase 6)
    EventSet,
    EventClear,
    EventIsSet,
    EventWait,
    // queue.Queue (Phase 6)
    QueuePut,
    QueueGet,
    QueueEmpty,
    QueueQsize,
    // property descriptors (Phase 7)
    PropGetter,
    PropSetter,
    PropDeleter,
    // generators, coroutines, asyncio, ExceptionGroup & contextvars (Phase 8)
    GenSend,
    GenThrow,
    GenClose,
    GenIter,
    GenNext,
    AsyncGenAiter,
    AsyncGenAnext,
    ExcGroupSplit,
    ExcGroupSubgroup,
    TaskDone,
    TaskResult,
    ContextVarGet,
    ContextVarSet,
    ContextVarReset,
    ContextRun,
    ContextCopy,
    ContextGet,
}

/// Compiled Python closure / function object.
#[derive(Clone, Debug)]
pub struct PyFunc {
    pub func_id: u32,
    pub name: String,
    pub qualname: String,
    pub doc: Option<String>,
    pub defining_class: Option<PyVal>,
    pub module_globals: Option<PyVal>,
    pub captures: Vec<PyVal>,
    pub defaults: Vec<PyVal>,
    pub kw_defaults: Vec<(String, PyVal)>,
    pub param_names: Vec<String>,
    pub kwonly_count: u32,
    pub has_vararg: bool,
    pub has_kwarg: bool,
    pub attrs: Vec<(String, PyVal)>,
}

/// Debug-printable wrapper around a native Rust callable (`pyc-stdlib` / `pyc-jit` / C-API).
#[derive(Clone)]
pub struct NativeFnWrapper(pub crate::hooks::NativeCallback);

impl std::fmt::Debug for NativeFnWrapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<native_fn>")
    }
}

/// Debug-printable wrapper around an opaque native object payload (`File`, `Socket`, `CDLL`, etc.).
#[derive(Clone)]
pub struct NativePayload(pub Arc<dyn std::any::Any + Send + Sync>);

impl std::fmt::Debug for NativePayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<native_payload>")
    }
}

/// Python class object (user-defined or built-in type / exception class).
#[derive(Clone, Debug)]
pub struct PyClass {
    pub name: String,
    pub qualname: String,
    pub doc: Option<String>,
    pub bases: Vec<PyVal>,
    pub mro: Vec<PyVal>,
    pub metaclass: PyVal,
    pub slots: Option<Vec<String>>,
    pub has_dict: bool,
    pub attrs: crate::dict_storage::OrderedAttrMap,
    pub builtin_type: Option<BuiltinType>,
    pub is_exception: bool,
}

/// Python user-defined class instance backed by Phase 13 Hidden-Class Object Shapes (`shape_id`, `slots`).
#[derive(Clone, Debug)]
pub struct PyInstance {
    pub class: PyVal,
    pub shape_id: u32,
    pub slots: Vec<PyVal>,
}

impl PyInstance {
    #[inline]
    pub const fn new(class: PyVal) -> Self {
        Self {
            class,
            shape_id: 0,
            slots: Vec::new(),
        }
    }
}

/// Python exception instance (also backs PEP 654 `ExceptionGroup` / `BaseExceptionGroup`).
#[derive(Clone, Debug)]
pub struct PyException {
    pub class: PyVal,
    pub type_name: String,
    pub args: Vec<PyVal>,
    pub exceptions: Option<Vec<PyVal>>,
}

/// Resumable state-machine kind (Phase 8).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum PyGenKind {
    Generator,
    Coroutine,
    AsyncGen,
}

/// Heap-pinned resumable generator, coroutine, or async generator frame (Phase 8).
#[derive(Clone, Debug)]
pub struct PyGenState {
    pub kind: PyGenKind,
    pub resume_func_id: u32,
    pub name: String,
    pub state: i64,
    pub running: bool,
    pub slots: Vec<PyVal>,
    pub return_val: PyVal,
    pub module_globals: Option<PyVal>,
}

/// Scheduled cooperative `asyncio.Task` state (Phase 8).
#[derive(Clone, Debug)]
pub struct PyAsyncTask {
    pub coro: PyVal,
    pub done: bool,
    pub result: PyVal,
    pub exc: Option<PyVal>,
    pub wake_at: Option<Instant>,
    pub waiting_on: Option<ObjId>,
    pub context: Vec<(u64, PyVal)>,
}

/// Python iterator state.
#[derive(Clone, Debug)]
pub enum PyIter {
    Seq {
        items: Vec<PyVal>,
        pos: usize,
    },
    ListRef {
        list_id: ObjId,
        pos: usize,
    },
    DictIter {
        dict_id: ObjId,
        next_idx: usize,
        kind: crate::dict_storage::DictViewKind,
        expected_size_version: u64,
        reverse: bool,
    },
    SetIter {
        set_id: ObjId,
        next_idx: usize,
        expected_size_version: u64,
    },
    Range {
        cur: i64,
        stop: i64,
        step: i64,
    },
    Enumerate {
        inner: ObjId,
        count: i64,
    },
    Zip {
        inners: Vec<ObjId>,
    },
    Map {
        func: PyVal,
        inners: Vec<ObjId>,
    },
    Filter {
        func: Option<PyVal>,
        inner: ObjId,
    },
    Custom(PyVal),
}

/// Thread-safe synchronization state for `threading.Lock` / `RLock`.
#[derive(Debug)]
pub struct PyLockState {
    pub reentrant: bool,
    pub inner: Mutex<(Option<u32>, u32)>,
    pub cv: Condvar,
}

/// Thread-safe synchronization state for `threading.Event`.
#[derive(Debug)]
pub struct PyEventState {
    pub flag: Mutex<bool>,
    pub cv: Condvar,
}

/// Thread-safe state for `threading.Thread`.
#[derive(Debug)]
pub struct PyThreadState {
    pub name: String,
    pub target: PyVal,
    pub args: Vec<PyVal>,
    pub kwargs: Vec<(String, PyVal)>,
    pub started: AtomicBool,
    pub alive: AtomicBool,
    pub handle: Mutex<Option<JoinHandle<()>>>,
}

/// Thread-safe FIFO queue backing `queue.Queue`.
#[derive(Debug)]
pub struct PyQueueState {
    pub items: Mutex<VecDeque<PyVal>>,
    pub cv: Condvar,
}

/// All heap-allocated Python objects stored inside the pinned slab heap.
#[derive(Clone, Debug)]
pub enum PyObject {
    BigInt(BigInt),
    Complex(f64, f64),
    Str(crate::str_storage::PyStr),
    Bytes(Vec<u8>),
    List(crate::list_storage::PyList),
    Tuple(Vec<PyVal>),
    Dict(crate::dict_storage::PyDict),
    Set(crate::dict_storage::PySet),
    DictView {
        dict_id: ObjId,
        kind: crate::dict_storage::DictViewKind,
    },
    Range {
        start: i64,
        stop: i64,
        step: i64,
    },
    Slice {
        start: Option<i64>,
        stop: Option<i64>,
        step: Option<i64>,
    },
    Iterator(PyIter),
    Cell(PyVal),
    Func(PyFunc),
    BuiltinFn(BuiltinId),
    BoundMethod {
        receiver: PyVal,
        func: PyVal,
    },
    BuiltinMethod {
        receiver: PyVal,
        kind: BuiltinMethodKind,
    },
    Class(PyClass),
    Instance(PyInstance),
    Exception(PyException),
    Module {
        name: String,
        attrs: crate::dict_storage::OrderedAttrMap,
    },
    WeakRef {
        target: Option<ObjId>,
    },
    Lock(Arc<PyLockState>),
    Event(Arc<PyEventState>),
    Thread(Arc<PyThreadState>),
    Queue(Arc<PyQueueState>),
    // Phase 7: Complete Python Object Model objects
    NotImplemented,
    Property {
        fget: Option<PyVal>,
        fset: Option<PyVal>,
        fdel: Option<PyVal>,
        doc: Option<PyVal>,
    },
    ClassMethod(PyVal),
    StaticMethod(PyVal),
    Super {
        start_type: PyVal,
        obj: PyVal,
        obj_type: PyVal,
    },
    CodeObj {
        name: String,
        qualname: String,
        argcount: i64,
        varnames: Vec<String>,
    },
    // Phase 8: Resumable Generators, Coroutines, Asyncio, ContextVars
    Generator(PyGenState),
    AsyncGenANext(PyVal),
    AsyncSleep {
        wake_at: Instant,
        done: bool,
    },
    AsyncTask(Box<PyAsyncTask>),
    AsyncGather(Vec<ObjId>),
    ContextVar {
        id: u64,
        name: String,
        default: Option<PyVal>,
    },
    ContextToken {
        var_id: u64,
        old_val: Option<PyVal>,
        used: bool,
    },
    Context(Vec<(u64, PyVal)>),
    // Phase 9: Extensible Native Stdlib / JIT / C-API Objects
    NativeFn {
        name: String,
        func: NativeFnWrapper,
    },
    NativeObj {
        type_name: String,
        payload: NativePayload,
        attrs: Vec<(String, PyVal)>,
    },
    CompiledCode {
        source: String,
        filename: String,
        mode: String,
    },
}

/// Per-object pinned slab header supporting PEP 703-style biased reference counting,
/// trial-deletion cycle GC, weak references, and Phase 13 Object Shapes.
#[derive(Clone, Debug)]
pub struct ObjHeader {
    pub owner_tid: u32,
    pub ref_local: u32,
    pub ref_shared: i64,
    pub gc_refs: i64,
    pub gc_tracked: bool,
    pub immortal: bool,
    pub finalizing: bool,
    pub shape_id: u32,
    pub alloc_seq: u64,
    pub weakrefs: Vec<ObjId>,
}

impl ObjHeader {
    #[inline]
    pub fn total_rc(&self) -> i64 {
        i64::from(self.ref_local) + self.ref_shared
    }
}

/// Single pinned slot in [`RuntimeState::slots`].
#[derive(Clone, Debug)]
pub struct HeapSlot {
    pub alive: bool,
    pub header: ObjHeader,
    pub obj: Option<PyObject>,
}

/// Visits every child [`PyVal`] owned by `obj` (single source of truth for RC and cycle GC!).
pub fn visit_object_children(obj: &PyObject, mut f: impl FnMut(PyVal)) {
    match obj {
        PyObject::List(pl) => pl.visit_children(f),
        PyObject::Tuple(xs) => {
            for &v in xs {
                f(v);
            }
        }
        PyObject::Dict(d) => d.visit_children(f),
        PyObject::Set(s) => s.visit_children(f),
        PyObject::DictView { dict_id, .. } => f(PyVal::from_obj(*dict_id)),
        PyObject::Cell(v) => f(*v),
        PyObject::Func(pf) => {
            if let Some(dc) = pf.defining_class {
                f(dc);
            }
            if let Some(mg) = pf.module_globals {
                f(mg);
            }
            for &v in &pf.captures {
                f(v);
            }
            for &v in &pf.defaults {
                f(v);
            }
            for &(_, v) in &pf.kw_defaults {
                f(v);
            }
            for &(_, v) in &pf.attrs {
                f(v);
            }
        }
        PyObject::BoundMethod { receiver, func } => {
            f(*receiver);
            f(*func);
        }
        PyObject::BuiltinMethod { receiver, .. } => f(*receiver),
        PyObject::Class(c) => {
            f(c.metaclass);
            for &b in &c.bases {
                f(b);
            }
            for &m in &c.mro {
                f(m);
            }
            for &(_, v) in c.attrs.as_slice() {
                f(v);
            }
        }
        PyObject::Instance(inst) => {
            f(inst.class);
            for &v in &inst.slots {
                f(v);
            }
        }
        PyObject::Exception(exc) => {
            f(exc.class);
            for &a in &exc.args {
                f(a);
            }
            if let Some(excs) = &exc.exceptions {
                for &e in excs {
                    f(e);
                }
            }
        }
        PyObject::Module { attrs, .. } => {
            for &(_, v) in attrs.as_slice() {
                f(v);
            }
        }
        PyObject::Iterator(it) => match it {
            PyIter::Seq { items, .. } => {
                for &v in items {
                    f(v);
                }
            }
            PyIter::ListRef { list_id, .. } => f(PyVal::from_obj(*list_id)),
            PyIter::DictIter { dict_id, .. } => f(PyVal::from_obj(*dict_id)),
            PyIter::SetIter { set_id, .. } => f(PyVal::from_obj(*set_id)),
            PyIter::Enumerate { inner, .. } => f(PyVal::from_obj(*inner)),
            PyIter::Zip { inners } => {
                for &id in inners {
                    f(PyVal::from_obj(id));
                }
            }
            PyIter::Map { func, inners } => {
                f(*func);
                for &id in inners {
                    f(PyVal::from_obj(id));
                }
            }
            PyIter::Filter { func, inner } => {
                if let Some(fv) = func {
                    f(*fv);
                }
                f(PyVal::from_obj(*inner));
            }
            PyIter::Custom(v) => f(*v),
            PyIter::Range { .. } => {}
        },
        PyObject::Thread(th) => {
            f(th.target);
            for &a in &th.args {
                f(a);
            }
            for &(_, v) in &th.kwargs {
                f(v);
            }
        }
        PyObject::Property {
            fget,
            fset,
            fdel,
            doc,
        } => {
            if let Some(v) = fget {
                f(*v);
            }
            if let Some(v) = fset {
                f(*v);
            }
            if let Some(v) = fdel {
                f(*v);
            }
            if let Some(v) = doc {
                f(*v);
            }
        }
        PyObject::ClassMethod(v) | PyObject::StaticMethod(v) => f(*v),
        PyObject::Super {
            start_type,
            obj,
            obj_type,
        } => {
            f(*start_type);
            f(*obj);
            f(*obj_type);
        }
        PyObject::Generator(g) => {
            for &s in &g.slots {
                f(s);
            }
            f(g.return_val);
            if let Some(mg) = g.module_globals {
                f(mg);
            }
        }
        PyObject::AsyncGenANext(agen) => f(*agen),
        PyObject::AsyncTask(t) => {
            f(t.coro);
            f(t.result);
            if let Some(e) = t.exc {
                f(e);
            }
            for &(_, v) in &t.context {
                f(v);
            }
        }
        PyObject::AsyncGather(ids) => {
            for &id in ids {
                f(PyVal::from_obj(id));
            }
        }
        PyObject::ContextVar { default, .. } => {
            if let Some(d) = default {
                f(*d);
            }
        }
        PyObject::ContextToken { old_val, .. } => {
            if let Some(v) = old_val {
                f(*v);
            }
        }
        PyObject::Context(entries) => {
            for &(_, v) in entries {
                f(v);
            }
        }
        PyObject::NativeObj { attrs, .. } => {
            for &(_, v) in attrs {
                f(v);
            }
        }
        PyObject::BigInt(_)
        | PyObject::Complex(_, _)
        | PyObject::Str(_)
        | PyObject::Bytes(_)
        | PyObject::Range { .. }
        | PyObject::Slice { .. }
        | PyObject::BuiltinFn(_)
        | PyObject::WeakRef { .. }
        | PyObject::Lock(_)
        | PyObject::Event(_)
        | PyObject::Queue(_)
        | PyObject::NotImplemented
        | PyObject::CodeObj { .. }
        | PyObject::AsyncSleep { .. }
        | PyObject::NativeFn { .. }
        | PyObject::CompiledCode { .. } => {}
    }
}

/// Returns `true` if `obj` can participate in a reference cycle.
#[inline]
pub const fn is_gc_tracked(obj: &PyObject) -> bool {
    matches!(
        obj,
        PyObject::List(_)
            | PyObject::Tuple(_)
            | PyObject::Dict(_)
            | PyObject::Set(_)
            | PyObject::DictView { .. }
            | PyObject::Cell(_)
            | PyObject::Func(_)
            | PyObject::BoundMethod { .. }
            | PyObject::Class(_)
            | PyObject::Instance(_)
            | PyObject::Exception(_)
            | PyObject::Module { .. }
            | PyObject::Iterator(_)
            | PyObject::Property { .. }
            | PyObject::ClassMethod(_)
            | PyObject::StaticMethod(_)
            | PyObject::Super { .. }
            | PyObject::Generator(_)
            | PyObject::AsyncGenANext(_)
            | PyObject::AsyncTask(_)
            | PyObject::AsyncGather(_)
            | PyObject::Context(_)
            | PyObject::NativeObj { .. }
    )
}

/// Shared process-wide runtime state (protected by a lightweight `Mutex`).
pub struct RuntimeState {
    pub slots: Vec<HeapSlot>,
    pub free_list: Vec<u32>,
    pub globals: FxHashMap<String, PyVal>,
    pub builtins: FxHashMap<String, PyVal>,
    pub exc_classes: FxHashMap<String, PyVal>,
    pub type_classes: FxHashMap<BuiltinType, PyVal>,
    pub modules: FxHashMap<String, PyVal>,
    pub aot_modules: FxHashMap<String, crate::hooks::AotModuleRecord>,
    pub sys_path: Vec<String>,
    pub sys_argv: Vec<String>,
    pub thunks: FxHashMap<u32, CompiledThunk>,
    pub not_implemented: PyVal,
    pub initialized: bool,
    pub gc_enabled: bool,
    pub gc_running: bool,
    pub total_allocs: u64,
    pub total_freed: u64,
    pub live_objects: u64,
    pub gc_collections: u64,
    pub gc_collected: u64,
    pub allocs_since_gc: u64,
    /// Monotonic global/class mutation epoch counter (Phase 12 watchpoint foundation).
    pub epoch: u64,
    /// Phase 13 Hidden-Class Object Shape transition table.
    pub shapes: crate::shape::ShapeTable,
    /// Phase 19 CPython CLI runtime flags (`-O`/`-OO`, `-I`, `-u`, `pyc bundle` frozen mode).
    pub optimize: u8,
    pub isolated: bool,
    pub unbuffered: bool,
    pub frozen: bool,
    /// `sys.prefix` and `sys.base_prefix` (reflecting PEP 405 `pyvenv.cfg` when active).
    pub prefix: String,
    pub base_prefix: String,
    /// Static embedded assets registered by `pyc bundle` (`pyc_bundle` module).
    pub bundled_assets: FxHashMap<String, Vec<u8>>,
    /// Phase 23 immortal cached empty string `""`.
    pub empty_str: PyVal,
    /// Phase 23 immortal cached single-byte ASCII strings `"\x00"`..`"\x7f"` for O(1) zero-alloc indexing.
    pub ascii_chars: [PyVal; 128],
    /// Phase 23 `sys.intern()` canonical string interning table.
    pub interned_strs: FxHashMap<String, ObjId>,
    /// Phase 23 custom codec search functions registered via `codecs.register()`.
    pub custom_codec_search: Vec<PyVal>,
    /// Phase 23 custom codec error handlers registered via `codecs.register_error()`.
    pub custom_error_handlers: FxHashMap<String, PyVal>,
}

impl std::fmt::Debug for RuntimeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeState")
            .field("slots", &self.slots.len())
            .field("live_objects", &self.live_objects)
            .field("free_slots", &self.free_list.len())
            .field("gc_collections", &self.gc_collections)
            .field("shapes", &self.shapes.shape_count())
            .field("optimize", &self.optimize)
            .field("isolated", &self.isolated)
            .field("frozen", &self.frozen)
            .finish()
    }
}

impl RuntimeState {
    fn new() -> Self {
        let optimize: u8 = std::env::var("PYC_OPTIMIZE")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(0)
            .min(2);
        let isolated = std::env::var("PYC_ISOLATED")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let unbuffered = std::env::var("PYC_UNBUFFERED")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            || std::env::var("PYTHONUNBUFFERED")
                .ok()
                .is_some_and(|v| !v.is_empty() && v != "0");
        let frozen = std::env::var("PYC_FROZEN")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let mut sys_path = Vec::new();
        if !isolated {
            sys_path.push("".to_owned());
            if let Ok(pp) = std::env::var("PYTHONPATH") {
                for p in pp.split(':').filter(|s| !s.is_empty()) {
                    if !sys_path.iter().any(|x| x == p) {
                        sys_path.push(p.to_owned());
                    }
                }
            }
        }
        let venv_info = if isolated {
            None
        } else {
            crate::venv::discover_venv(None)
        };
        if std::path::Path::new("/usr/lib/python3.14").is_dir() {
            sys_path.push("/usr/lib/python3.14".to_owned());
        }
        if std::path::Path::new("/usr/lib/python3.14/lib-dynload").is_dir() {
            sys_path.push("/usr/lib/python3.14/lib-dynload".to_owned());
        }
        let base_prefix = "/usr".to_owned();
        let prefix = if let Some(ref v) = venv_info {
            for sp in &v.site_packages {
                let s = sp.to_string_lossy().into_owned();
                if !sys_path.contains(&s) {
                    sys_path.push(s);
                }
            }
            if v.include_system_site_packages
                && std::path::Path::new("/usr/lib/python3/dist-packages").is_dir()
            {
                sys_path.push("/usr/lib/python3/dist-packages".to_owned());
            }
            v.root.to_string_lossy().into_owned()
        } else {
            base_prefix.clone()
        };
        let sys_argv: Vec<String> = std::env::args().collect();

        let mut rt = Self {
            slots: Vec::with_capacity(1024),
            free_list: Vec::new(),
            globals: FxHashMap::default(),
            builtins: FxHashMap::default(),
            exc_classes: FxHashMap::default(),
            type_classes: FxHashMap::default(),
            modules: FxHashMap::default(),
            aot_modules: FxHashMap::default(),
            sys_path,
            sys_argv,
            thunks: FxHashMap::default(),
            not_implemented: PyVal::NONE,
            initialized: false,
            gc_enabled: true,
            gc_running: false,
            total_allocs: 0,
            total_freed: 0,
            live_objects: 0,
            gc_collections: 0,
            gc_collected: 0,
            allocs_since_gc: 0,
            epoch: 1,
            shapes: crate::shape::ShapeTable::new(),
            optimize,
            isolated,
            unbuffered,
            frozen,
            prefix,
            base_prefix,
            bundled_assets: FxHashMap::default(),
            empty_str: PyVal::NONE,
            ascii_chars: [PyVal::NONE; 128],
            interned_strs: FxHashMap::default(),
            custom_codec_search: Vec::new(),
            custom_error_handlers: FxHashMap::default(),
        };
        let mut empty_ps = crate::str_storage::PyStr::empty();
        empty_ps.interned = true;
        let _ = empty_ps.cached_hash();
        let empty_val = rt.alloc(PyObject::Str(empty_ps));
        rt.empty_str = empty_val;
        if let Some(eid) = empty_val.as_obj() {
            rt.interned_strs.insert(String::new(), eid);
        }
        for b in 0u8..128u8 {
            let s = (b as char).to_string();
            let mut ps = crate::str_storage::PyStr::from_str_slice(&s);
            ps.interned = true;
            let _ = ps.cached_hash();
            let val = rt.alloc(PyObject::Str(ps));
            rt.ascii_chars[b as usize] = val;
            if let Some(cid) = val.as_obj() {
                rt.interned_strs.insert(s, cid);
            }
        }
        rt
    }

    /// Allocates a [`PyObject`] into a pinned slab slot (reusing freed slots via `free_list`),
    /// increments child refcounts, and registers the new temporary with the calling thread's
    /// active frame pool (if any).
    pub fn alloc(&mut self, obj: PyObject) -> PyVal {
        let tid = current_tid();
        let tracked = is_gc_tracked(&obj);
        let in_frame = has_active_temp_frame();

        // Increment refcounts of all direct children owned by `obj`.
        let mut child_ids = Vec::new();
        visit_object_children(&obj, |v| {
            if let Some(cid) = v.as_obj() {
                child_ids.push(cid);
            }
        });
        for cid in child_ids {
            self.inc_ref_id(cid, tid);
        }

        let header = ObjHeader {
            owner_tid: tid,
            ref_local: 1,
            ref_shared: 0,
            gc_refs: 0,
            gc_tracked: tracked,
            immortal: !in_frame && !self.initialized,
            finalizing: false,
            shape_id: 0,
            alloc_seq: self.total_allocs,
            weakrefs: Vec::new(),
        };

        let id = if let Some(recycled) = self.free_list.pop() {
            let slot = &mut self.slots[recycled as usize];
            slot.alive = true;
            slot.header = header;
            slot.obj = Some(obj);
            ObjId(recycled)
        } else {
            let idx = u32::try_from(self.slots.len()).unwrap_or(u32::MAX);
            self.slots.push(HeapSlot {
                alive: true,
                header,
                obj: Some(obj),
            });
            ObjId(idx)
        };

        self.total_allocs = self.total_allocs.saturating_add(1);
        self.live_objects = self.live_objects.saturating_add(1);
        if tracked {
            self.allocs_since_gc = self.allocs_since_gc.saturating_add(1);
        }

        if in_frame {
            push_temp_root(id);
        }

        PyVal::from_obj(id)
    }

    #[inline]
    pub fn get(&self, id: ObjId) -> Option<&PyObject> {
        let slot = self.slots.get(id.index())?;
        if slot.alive {
            slot.obj.as_ref()
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, id: ObjId) -> Option<&mut PyObject> {
        let slot = self.slots.get_mut(id.index())?;
        if slot.alive {
            slot.obj.as_mut()
        } else {
            None
        }
    }

    /// Increments the biased reference count of heap object `id`.
    #[inline]
    pub fn inc_ref_id(&mut self, id: ObjId, tid: u32) {
        if let Some(slot) = self.slots.get_mut(id.index())
            && slot.alive
            && !slot.header.immortal
        {
            if slot.header.owner_tid == tid {
                slot.header.ref_local = slot.header.ref_local.saturating_add(1);
            } else {
                slot.header.ref_shared = slot.header.ref_shared.saturating_add(1);
            }
        }
    }

    #[inline]
    pub fn inc_ref_val(&mut self, val: PyVal) {
        if let Some(id) = val.as_obj() {
            self.inc_ref_id(id, current_tid());
        }
    }

    /// Decrements `id` and returns any `(instance_val, __del__ method)` pairs that need
    /// finalizer invocation outside the runtime lock, while immediately recycling acyclic
    /// refcount-0 objects without finalizers.
    pub fn dec_ref_ids_collect_finalizers(
        &mut self,
        initial: impl IntoIterator<Item = ObjId>,
    ) -> Vec<(PyVal, PyVal)> {
        let tid = current_tid();
        let mut worklist: Vec<ObjId> = initial.into_iter().collect();
        let mut finalizers: Vec<(PyVal, PyVal)> = Vec::new();

        while let Some(id) = worklist.pop() {
            let should_reclaim = if let Some(slot) = self.slots.get_mut(id.index())
                && slot.alive
                && !slot.header.immortal
            {
                if slot.header.owner_tid == tid && slot.header.ref_local > 0 {
                    slot.header.ref_local -= 1;
                } else {
                    slot.header.ref_shared -= 1;
                }
                slot.header.total_rc() <= 0
            } else {
                false
            };

            if !should_reclaim {
                continue;
            }

            // Check if this is a user Instance with a `__del__` finalizer not yet run!
            let del_method = if let Some(slot) = self.slots.get(id.index())
                && !slot.header.finalizing
                && let Some(PyObject::Instance(inst)) = &slot.obj
            {
                self.class_lookup(inst.class, "__del__")
            } else {
                None
            };

            if let Some(del_fn) = del_method {
                if let Some(slot) = self.slots.get_mut(id.index()) {
                    slot.header.finalizing = true;
                    // Temporarily resurrect with rc=1 while `__del__(self)` executes outside lock.
                    slot.header.ref_local = 1;
                    slot.header.ref_shared = 0;
                }
                finalizers.push((PyVal::from_obj(id), del_fn));
                continue;
            }

            // Reclaim slot immediately: clear weakrefs, enqueue child decrefs, push to free_list.
            let weakrefs = if let Some(slot) = self.slots.get_mut(id.index()) {
                std::mem::take(&mut slot.header.weakrefs)
            } else {
                Vec::new()
            };
            for wid in weakrefs {
                if let Some(PyObject::WeakRef { target }) = self.get_mut(wid) {
                    *target = None;
                }
            }

            let old_obj = if let Some(slot) = self.slots.get_mut(id.index()) {
                slot.alive = false;
                slot.obj.take()
            } else {
                None
            };
            if let Some(obj) = old_obj {
                visit_object_children(&obj, |child| {
                    if let Some(cid) = child.as_obj() {
                        worklist.push(cid);
                    }
                });
                self.free_list.push(id.0);
                self.live_objects = self.live_objects.saturating_sub(1);
                self.total_freed = self.total_freed.saturating_add(1);
            }
        }

        finalizers
    }

    /// Boxes a 64-bit signed integer inline if 48-bit, or as `PyObject::BigInt` otherwise.
    #[inline]
    pub fn make_int(&mut self, n: i64) -> PyVal {
        match PyVal::try_from_inline_int(n) {
            Some(v) => v,
            None => self.alloc(PyObject::BigInt(BigInt::from(n))),
        }
    }

    /// Boxes a `BigInt`, demoting to 48-bit inline int whenever it fits.
    pub fn make_bigint(&mut self, n: BigInt) -> PyVal {
        if let Some(small) = n.to_i64()
            && let Some(inline) = PyVal::try_from_inline_int(small)
        {
            return inline;
        }
        self.alloc(PyObject::BigInt(n))
    }

    /// Allocates or returns a cached immortal `PyStr` from a Rust `String` / `&str`.
    #[inline]
    pub fn make_str(&mut self, s: impl Into<String>) -> PyVal {
        let s = s.into();
        if s.is_empty() && !self.empty_str.is_none() {
            return self.empty_str;
        }
        if s.len() == 1 && s.is_ascii() {
            let cached = self.ascii_chars[s.as_bytes()[0] as usize];
            if !cached.is_none() {
                return cached;
            }
        }
        self.alloc(PyObject::Str(crate::str_storage::PyStr::from_string(s)))
    }

    /// Allocates or returns a cached immortal `PyStr` from an existing `PyStr`.
    #[inline]
    pub fn make_pystr(&mut self, s: crate::str_storage::PyStr) -> PyVal {
        if s.is_empty() && !self.empty_str.is_none() {
            return self.empty_str;
        }
        if s.char_len() == 1
            && let Some(b) = s.ascii_byte_at(0)
        {
            let cached = self.ascii_chars[b as usize];
            if !cached.is_none() {
                return cached;
            }
        }
        self.alloc(PyObject::Str(s))
    }

    /// Returns the immortal cached single-byte ASCII string for `b < 128` (zero heap allocation).
    #[inline]
    pub fn ascii_char_val(&self, b: u8) -> PyVal {
        self.ascii_chars[(b & 0x7f) as usize]
    }

    /// Interns a Python `str` (`sys.intern(s)`), pinning and returning the canonical `PyVal`.
    pub fn intern_str(&mut self, val: PyVal) -> Option<PyVal> {
        let id = val.as_obj()?;
        let (key, is_wtf8) = match self.get(id) {
            Some(PyObject::Str(ps)) => (ps.to_owned_string(), ps.is_wtf8()),
            _ => return None,
        };
        if is_wtf8 {
            return Some(val);
        }
        if let Some(&existing_id) = self.interned_strs.get(&key) {
            return Some(PyVal::from_obj(existing_id));
        }
        if let Some(slot) = self.slots.get_mut(id.index()) {
            slot.header.immortal = true;
            if let Some(PyObject::Str(ref mut ps)) = slot.obj {
                ps.interned = true;
                let _ = ps.cached_hash();
            }
        }
        self.interned_strs.insert(key, id);
        Some(val)
    }

    /// Sets the calling thread's pending exception of type `exc_name` with message `msg`.
    pub fn raise_msg(&mut self, exc_name: &str, msg: impl Into<String>) -> PyVal {
        let cls = self
            .exc_classes
            .get(exc_name)
            .copied()
            .or_else(|| self.exc_classes.get("Exception").copied())
            .unwrap_or(PyVal::NONE);
        let msg_val = self.make_str(msg);
        let exc = self.alloc(PyObject::Exception(PyException {
            class: cls,
            type_name: exc_name.to_owned(),
            args: vec![msg_val],
            exceptions: None,
        }));
        self.inc_ref_val(exc);
        set_thread_exc(Some(exc));
        PyVal::NONE
    }

    /// Extracts an `i64` from an inline int, `bool`, or fitting `BigInt`.
    pub fn as_i64(&self, v: PyVal) -> Option<i64> {
        if let Some(n) = v.as_inline_int() {
            return Some(n);
        }
        if let Some(b) = v.as_bool() {
            return Some(i64::from(b));
        }
        if let Some(id) = v.as_obj()
            && let Some(PyObject::BigInt(bi)) = self.get(id)
        {
            return bi.to_i64();
        }
        None
    }

    /// Extracts a `BigInt` from an inline int, `bool`, or `BigInt`.
    pub fn as_bigint(&self, v: PyVal) -> Option<BigInt> {
        if let Some(n) = v.as_inline_int() {
            return Some(BigInt::from(n));
        }
        if let Some(b) = v.as_bool() {
            return Some(BigInt::from(i64::from(b)));
        }
        if let Some(id) = v.as_obj()
            && let Some(PyObject::BigInt(bi)) = self.get(id)
        {
            return Some(bi.clone());
        }
        None
    }

    /// Extracts an `f64` from a float, inline int, `bool`, or `BigInt`.
    pub fn as_f64(&self, v: PyVal) -> Option<f64> {
        if let Some(f) = v.as_float() {
            return Some(f);
        }
        if let Some(n) = v.as_inline_int() {
            return Some(n as f64);
        }
        if let Some(b) = v.as_bool() {
            return Some(if b { 1.0 } else { 0.0 });
        }
        if let Some(id) = v.as_obj()
            && let Some(PyObject::BigInt(bi)) = self.get(id)
        {
            return bi.to_f64();
        }
        None
    }

    #[inline]
    pub fn is_not_implemented(&self, v: PyVal) -> bool {
        !self.not_implemented.is_none() && v == self.not_implemented
    }

    /// Returns the class [`PyVal`] representing `type(v)` (metaclass-aware!).
    pub fn type_of(&self, v: PyVal) -> PyVal {
        let bt = if v.is_none() {
            BuiltinType::NoneType
        } else if v.as_bool().is_some() {
            BuiltinType::Bool
        } else if v.as_inline_int().is_some() {
            BuiltinType::Int
        } else if v.is_float() {
            BuiltinType::Float
        } else if let Some(id) = v.as_obj() {
            match self.get(id) {
                Some(PyObject::BigInt(_)) => BuiltinType::Int,
                Some(PyObject::Complex(_, _)) => BuiltinType::Complex,
                Some(PyObject::Str(_)) => BuiltinType::Str,
                Some(PyObject::Bytes(_)) => BuiltinType::Bytes,
                Some(PyObject::List(_)) => BuiltinType::List,
                Some(PyObject::Tuple(_)) => BuiltinType::Tuple,
                Some(PyObject::Dict(_)) => BuiltinType::Dict,
                Some(PyObject::Set(_)) => BuiltinType::Set,
                Some(PyObject::DictView { kind, .. }) => match kind {
                    crate::dict_storage::DictViewKind::Keys => BuiltinType::DictKeys,
                    crate::dict_storage::DictViewKind::Values => BuiltinType::DictValues,
                    crate::dict_storage::DictViewKind::Items => BuiltinType::DictItems,
                },
                Some(PyObject::Range { .. }) => BuiltinType::Range,
                Some(PyObject::Slice { .. }) => BuiltinType::Slice,
                Some(
                    PyObject::Func(_)
                    | PyObject::BuiltinFn(_)
                    | PyObject::NativeFn { .. }
                    | PyObject::BoundMethod { .. }
                    | PyObject::BuiltinMethod { .. },
                ) => BuiltinType::Function,
                Some(PyObject::Class(c)) => {
                    if !c.metaclass.is_none() {
                        return c.metaclass;
                    }
                    BuiltinType::Type
                }
                Some(PyObject::Module { .. }) => BuiltinType::Module,
                Some(PyObject::WeakRef { .. }) => BuiltinType::WeakRef,
                Some(PyObject::Thread(_)) => BuiltinType::Thread,
                Some(PyObject::Lock(_)) => BuiltinType::Lock,
                Some(PyObject::Event(_)) => BuiltinType::Event,
                Some(PyObject::Queue(_)) => BuiltinType::Queue,
                Some(PyObject::Property { .. }) => BuiltinType::Property,
                Some(PyObject::ClassMethod(_)) => BuiltinType::ClassMethod,
                Some(PyObject::StaticMethod(_)) => BuiltinType::StaticMethod,
                Some(PyObject::Super { .. }) => BuiltinType::Super,
                Some(PyObject::NotImplemented) => BuiltinType::NotImplementedType,
                Some(PyObject::CodeObj { .. } | PyObject::CompiledCode { .. }) => BuiltinType::Code,
                Some(PyObject::Generator(g)) => match g.kind {
                    PyGenKind::Generator => BuiltinType::Generator,
                    PyGenKind::Coroutine => BuiltinType::Coroutine,
                    PyGenKind::AsyncGen => BuiltinType::AsyncGenerator,
                },
                Some(PyObject::AsyncTask(_)) => BuiltinType::Task,
                Some(PyObject::ContextVar { .. }) => BuiltinType::ContextVar,
                Some(PyObject::Context(_)) => BuiltinType::Context,
                Some(PyObject::ContextToken { .. }) => BuiltinType::Token,
                Some(PyObject::Instance(inst)) => return inst.class,
                Some(PyObject::Exception(exc)) => return exc.class,
                _ => BuiltinType::Object,
            }
        } else {
            BuiltinType::Object
        };
        self.type_classes
            .get(&bt)
            .copied()
            .unwrap_or(PyVal::NONE)
    }

    /// Allocates an empty compact `PyDict`.
    #[inline]
    pub fn make_dict_empty(&mut self) -> PyVal {
        self.alloc(PyObject::Dict(crate::dict_storage::PyDict::new()))
    }

    /// Allocates a compact `PyDict` from fast-hashable `(key, val)` pairs.
    #[inline]
    pub fn make_dict_fast(&mut self, pairs: Vec<(PyVal, PyVal)>) -> PyVal {
        let d = crate::dict_storage::PyDict::from_fast_pairs(self, pairs);
        self.alloc(PyObject::Dict(d))
    }

    /// Allocates a compact `PyDict` from `(String, PyVal)` entries.
    pub fn make_str_dict(&mut self, entries: &[(String, PyVal)]) -> PyVal {
        let pairs: Vec<(PyVal, PyVal)> = entries
            .iter()
            .map(|(k, v)| (self.make_str(k.clone()), *v))
            .collect();
        self.make_dict_fast(pairs)
    }

    /// Allocates an empty compact `PySet`.
    #[inline]
    pub fn make_set_empty(&mut self) -> PyVal {
        self.alloc(PyObject::Set(crate::dict_storage::PySet::new()))
    }

    /// Allocates an adaptive homogeneous `PyList` from boxed `PyVal` items.
    #[inline]
    pub fn make_list(&mut self, vals: Vec<PyVal>) -> PyVal {
        self.alloc(PyObject::List(crate::list_storage::PyList::from_vals(vals)))
    }

    /// Allocates a `PyList` from an already-specialized [`crate::list_storage::PyList`].
    #[inline]
    pub fn alloc_pylist(&mut self, pl: crate::list_storage::PyList) -> PyVal {
        self.alloc(PyObject::List(pl))
    }

    /// Reads element `idx` from list `id`, allocating a `BigInt` if an `i64` exceeds 48-bit width.
    pub fn list_get(&mut self, id: ObjId, idx: usize) -> Option<PyVal> {
        let raw = match self.get(id)? {
            PyObject::List(pl) => pl.get_raw(idx)?,
            _ => return None,
        };
        Some(match raw {
            Ok(v) => v,
            Err(i) => self.make_int(i),
        })
    }

    /// Extracts all elements of list `id` as boxed `Vec<PyVal>`.
    pub fn list_to_vals(&mut self, id: ObjId) -> Option<Vec<PyVal>> {
        let fast = match self.get(id)? {
            PyObject::List(pl) => pl.try_to_vals_inline(),
            _ => return None,
        };
        Some(match fast {
            Ok(v) => v,
            Err(raw) => raw.into_iter().map(|i| self.make_int(i)).collect(),
        })
    }

    /// Ensures list `id` uses `ListStorage::Dyn` (widening from homogeneous storage if needed).
    pub fn list_widen_dyn(&mut self, id: ObjId) {
        let needs_widen = matches!(
            self.get(id),
            Some(PyObject::List(pl)) if !matches!(pl.storage, crate::list_storage::ListStorage::Dyn(_))
        );
        if needs_widen
            && let Some(vals) = self.list_to_vals(id)
            && let Some(PyObject::List(pl)) = self.get_mut(id)
        {
            pl.storage = crate::list_storage::ListStorage::Dyn(vals);
        }
    }

    /// Appends `val` to list `id`, preserving homogeneous storage when compatible (and inc_ref'ing when Dyn).
    pub fn list_push(&mut self, id: ObjId, val: PyVal) {
        let needs_widen = match self.get_mut(id) {
            Some(PyObject::List(pl)) => match &mut pl.storage {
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
            },
            _ => return,
        };
        if needs_widen {
            self.list_widen_dyn(id);
        }
        self.inc_ref_val(val);
        if let Some(PyObject::List(pl)) = self.get_mut(id)
            && let crate::list_storage::ListStorage::Dyn(v) = &mut pl.storage
        {
            v.push(val);
        }
    }

    /// Sets `list[idx] = val`, preserving homogeneous storage when matching or widening to `Dyn`.
    /// Returns `Some(old_val)` only when `Dyn` replaced an existing value (caller must `dec_ref`).
    pub fn list_set(&mut self, id: ObjId, idx: usize, val: PyVal) -> Option<PyVal> {
        let needs_widen = match self.get_mut(id) {
            Some(PyObject::List(pl)) => match &mut pl.storage {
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
            },
            _ => return None,
        };
        if needs_widen {
            self.list_widen_dyn(id);
        }
        self.inc_ref_val(val);
        if let Some(PyObject::List(pl)) = self.get_mut(id)
            && let crate::list_storage::ListStorage::Dyn(v) = &mut pl.storage
        {
            return Some(std::mem::replace(&mut v[idx], val));
        }
        None
    }

    /// Removes and returns element at `idx` from list `id`.
    pub fn list_remove_at(&mut self, id: ObjId, idx: usize) -> Option<PyVal> {
        let raw = match self.get_mut(id)? {
            PyObject::List(pl) => pl.remove_at(idx)?,
            _ => return None,
        };
        Some(match raw {
            Ok(v) => v,
            Err(i) => self.make_int(i),
        })
    }

    /// Returns the C3 MRO slice for `cls` (falling back to `[cls]` if not yet populated).
    pub fn class_mro(&self, cls: PyVal) -> Vec<PyVal> {
        if let Some(id) = cls.as_obj()
            && let Some(PyObject::Class(c)) = self.get(id)
            && !c.mro.is_empty()
        {
            return c.mro.clone();
        }
        vec![cls]
    }

    /// Returns `true` if `cls` is `target_cls` or inherits from `target_cls` (MRO-exact!).
    pub fn is_subclass(&self, cls: PyVal, target_cls: PyVal) -> bool {
        if cls == target_cls {
            return true;
        }
        if let Some(obj_cls) = self.type_classes.get(&BuiltinType::Object)
            && target_cls == *obj_cls
        {
            return true;
        }
        if let Some(id) = cls.as_obj()
            && let Some(PyObject::Class(c)) = self.get(id)
            && !c.mro.is_empty()
        {
            return c.mro.contains(&target_cls);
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
                && let Some(PyObject::Class(c)) = self.get(id)
            {
                for &b in &c.bases {
                    stack.push(b);
                }
            }
        }
        false
    }

    /// Looks up attribute `name` on class `cls` following exact C3 MRO order (O(1) per class).
    pub fn class_lookup(&self, cls: PyVal, name: &str) -> Option<PyVal> {
        if let Some(id) = cls.as_obj()
            && let Some(PyObject::Class(c)) = self.get(id)
            && !c.mro.is_empty()
        {
            for &cur in &c.mro {
                if let Some(cid) = cur.as_obj()
                    && let Some(PyObject::Class(mc)) = self.get(cid)
                    && let Some(v) = mc.attrs.get(name)
                {
                    return Some(v);
                }
            }
            return None;
        }
        let mut stack = vec![cls];
        let mut visited = Vec::new();
        while let Some(cur) = stack.pop() {
            if visited.contains(&cur) || visited.len() > 64 {
                continue;
            }
            visited.push(cur);
            if let Some(id) = cur.as_obj()
                && let Some(PyObject::Class(c)) = self.get(id)
            {
                if let Some(v) = c.attrs.get(name) {
                    return Some(v);
                }
                for &b in c.bases.iter().rev() {
                    stack.push(b);
                }
            }
        }
        None
    }

    /// Looks up attribute `name` in `obj_type.__mro__` strictly AFTER `start_type` (exact `super()`).
    pub fn class_lookup_after(&self, obj_type: PyVal, start_type: PyVal, name: &str) -> Option<PyVal> {
        let mro = self.class_mro(obj_type);
        let pos = mro.iter().position(|&c| c == start_type)?;
        for &cur in &mro[pos + 1..] {
            if let Some(cid) = cur.as_obj()
                && let Some(PyObject::Class(mc)) = self.get(cid)
                && let Some(v) = mc.attrs.get(name)
            {
                return Some(v);
            }
        }
        None
    }
}

// =========================================================================
// Global SharedRuntime & Per-Thread ThreadState
// =========================================================================

static SHARED_RUNTIME: OnceLock<Mutex<RuntimeState>> = OnceLock::new();
static NEXT_TID: AtomicU32 = AtomicU32::new(1);
/// PEP 509 / CPython 3.12-style watchpoint epoch bumped whenever a module function/callable binding is monkey-patched.
static GLOBAL_FN_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Type-dictionary watchpoint epoch bumped whenever any class attribute is mutated or deleted.
static TYPE_EPOCH: AtomicU64 = AtomicU64::new(0);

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

/// Shadow-stack frame entry for CPython-exact multi-frame tracebacks.
#[derive(Clone, Debug)]
pub struct TracebackFrame {
    pub file: std::sync::Arc<str>,
    pub func: std::sync::Arc<str>,
    pub line: u32,
}

/// Adaptive exact accumulator for streaming `sum()` and `sum(genexpr)` loops (zero BigInt alloc up to 128 bits!).
#[derive(Clone, Debug)]
pub enum SumAcc {
    I128(i128),
    Float(f64),
    Big(BigInt),
    Dyn(PyVal),
}

fn shared_rt() -> &'static Mutex<RuntimeState> {
    SHARED_RUNTIME.get_or_init(|| Mutex::new(RuntimeState::new()))
}

/// Per-OS-thread execution state (exceptions, closure env frames, temp pools, super() frames,
/// PEP 567 contextvars, cooperative `asyncio` task queue, active module globals stack,
/// Phase 12 overflow deopt flag, shadow traceback stack, and streaming sum accumulators).
#[derive(Debug)]
pub struct ThreadLocalState {
    pub tid: u32,
    pub pending_exc: Option<PyVal>,
    pub env_stack: Vec<Vec<PyVal>>,
    pub temp_frames: Vec<Vec<ObjId>>,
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
    /// Live shadow call stack for CPython-exact tracebacks.
    pub tb_stack: Vec<TracebackFrame>,
    /// Captured traceback snapshot at the exact point the active exception was raised.
    pub captured_tb: Vec<TracebackFrame>,
    /// Active fast streaming `sum()` accumulators.
    pub sum_accs: Vec<SumAcc>,
}

impl ThreadLocalState {
    fn new() -> Self {
        Self {
            tid: NEXT_TID.fetch_add(1, Ordering::Relaxed),
            pending_exc: None,
            env_stack: Vec::new(),
            temp_frames: Vec::new(),
            call_stack: Vec::new(),
            in_attr_hook: Vec::new(),
            last_stop_value: PyVal::NONE,
            context_vars: Vec::new(),
            event_loop_tasks: Vec::new(),
            globals_stack: Vec::new(),
            deopt_requested: false,
            tb_stack: Vec::new(),
            captured_tb: Vec::new(),
            sum_accs: Vec::new(),
        }
    }
}

thread_local! {
    static THREAD_STATE: RefCell<ThreadLocalState> = RefCell::new(ThreadLocalState::new());
}

/// Returns the compact numeric ID of the calling OS thread.
#[inline]
pub fn current_tid() -> u32 {
    THREAD_STATE.with(|ts| ts.borrow().tid)
}

#[inline]
pub fn with_thread<R>(f: impl FnOnce(&ThreadLocalState) -> R) -> R {
    THREAD_STATE.with(|ts| f(&ts.borrow()))
}

#[inline]
pub fn with_thread_mut<R>(f: impl FnOnce(&mut ThreadLocalState) -> R) -> R {
    THREAD_STATE.with(|ts| f(&mut ts.borrow_mut()))
}

#[inline]
pub fn set_thread_exc(exc: Option<PyVal>) {
    let old = with_thread_mut(|ts| {
        if exc.is_some() {
            if ts.captured_tb.is_empty() && !ts.tb_stack.is_empty() {
                ts.captured_tb = ts.tb_stack.clone();
            }
        } else {
            ts.captured_tb.clear();
        }
        std::mem::replace(&mut ts.pending_exc, exc)
    });
    let _ = old;
}

#[inline]
pub fn has_active_temp_frame() -> bool {
    with_thread(|ts| !ts.temp_frames.is_empty())
}

#[inline]
pub fn push_temp_root(id: ObjId) {
    with_thread_mut(|ts| {
        if let Some(frame) = ts.temp_frames.last_mut() {
            frame.push(id);
        }
    });
}

/// Runs `f` with immutable access to the shared process-wide [`RuntimeState`].
#[inline]
pub fn with_rt<R>(f: impl FnOnce(&RuntimeState) -> R) -> R {
    let guard = match shared_rt().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(&guard)
}

/// Runs `f` with mutable access to the shared process-wide [`RuntimeState`].
#[inline]
pub fn with_rt_mut<R>(f: impl FnOnce(&mut RuntimeState) -> R) -> R {
    let mut guard = match shared_rt().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(&mut guard)
}

/// Increments the reference count of `val` (no-op for unboxed scalars).
#[inline]
pub fn inc_ref(val: PyVal) {
    if val.as_obj().is_some() {
        with_rt_mut(|rt| rt.inc_ref_val(val));
    }
}

/// Decrements the reference count of `val`, invoking any `__del__` finalizers safely outside
/// the runtime lock and recycling freed slots into `free_list`.
pub fn dec_ref(val: PyVal) {
    let Some(id) = val.as_obj() else {
        return;
    };
    dec_ref_many([id]);
}

/// Batch-decrements `ids` and runs any triggered `__del__` finalizers safely outside the lock!
pub fn dec_ref_many(ids: impl IntoIterator<Item = ObjId>) {
    let finalizers = with_rt_mut(|rt| rt.dec_ref_ids_collect_finalizers(ids));
    run_finalizers(finalizers);
}

/// Executes pending `__del__` finalizers outside the runtime lock, then drops the temporary
/// resurrection reference so each finalized object is reclaimed.
pub fn run_finalizers(finalizers: Vec<(PyVal, PyVal)>) {
    if finalizers.is_empty() {
        return;
    }
    let saved_exc = with_thread_mut(|ts| ts.pending_exc.take());
    for (inst, del_fn) in finalizers {
        let _ = crate::ops::call_value(del_fn, &[inst], &[]);
        with_thread_mut(|ts| {
            ts.pending_exc = None;
        });
        if let Some(id) = inst.as_obj() {
            let more = with_rt_mut(|rt| rt.dec_ref_ids_collect_finalizers([id]));
            if !more.is_empty() {
                run_finalizers(more);
            }
        }
    }
    with_thread_mut(|ts| {
        ts.pending_exc = saved_exc;
    });
}

/// Enters a new frame-scoped temporary root pool.
#[inline]
pub fn frame_enter() {
    with_thread_mut(|ts| ts.temp_frames.push(Vec::new()));
}

/// Exits the active frame-scoped temp pool, transferring the caller's already-pinned
/// `ret_val` (+1 ref) into the parent frame's pool and releasing all temporaries allocated
/// during the exiting frame.
pub fn frame_exit(ret_val: PyVal) {
    if let Some(ret_id) = ret_val.as_obj() {
        with_thread_mut(|ts| {
            // Transfer ownership of the pre-pinned `ret_val` to the caller's temp frame if one exists.
            if ts.temp_frames.len() >= 2 {
                let caller_idx = ts.temp_frames.len() - 2;
                ts.temp_frames[caller_idx].push(ret_id);
            }
        });
    }
    let popped = with_thread_mut(|ts| ts.temp_frames.pop()).unwrap_or_default();
    if !popped.is_empty() {
        dec_ref_many(popped);
    }
}

/// Drains temporary roots accumulated in the current frame (safe at statement boundaries
/// and loop back-edges where zero `Dyn` SSA register values are live).
pub fn drain_current_temp_frame() {
    let drained = with_thread_mut(|ts| {
        ts.temp_frames
            .last_mut()
            .filter(|f| !f.is_empty())
            .map(std::mem::take)
            .unwrap_or_default()
    });
    if !drained.is_empty() {
        dec_ref_many(drained);
        let should_gc = with_rt(|rt| rt.gc_enabled && !rt.gc_running && rt.allocs_since_gc >= 8_192);
        if should_gc {
            let _ = crate::gc::gc_collect();
        }
    }
}

/// Updates a local variable slot (`old_val -> new_val`) with balanced RC (`inc_ref` first!).
#[inline]
pub fn store_local_rc(old_val: PyVal, new_val: PyVal) {
    if old_val == new_val {
        return;
    }
    if new_val.as_obj().is_some() {
        inc_ref(new_val);
    }
    if old_val.as_obj().is_some() {
        dec_ref(old_val);
    }
}

/// Initializes builtins, type objects, and standard exception classes (idempotent).
pub fn init_runtime() {
    crate::builtins::init_builtins();
}

/// Resets runtime state cleanly (used in unit tests).
pub fn reset_runtime() {
    with_rt_mut(|rt| {
        *rt = RuntimeState::new();
    });
    with_thread_mut(|ts| {
        ts.pending_exc = None;
        ts.env_stack.clear();
        ts.temp_frames.clear();
        ts.call_stack.clear();
        ts.in_attr_hook.clear();
        ts.last_stop_value = PyVal::NONE;
        ts.context_vars.clear();
        ts.event_loop_tasks.clear();
        ts.globals_stack.clear();
    });
    init_runtime();
}

/// Registers a compiled function thunk by its `FuncId`.
pub fn register_thunk(func_id: u32, thunk: CompiledThunk) {
    with_rt_mut(|rt| {
        rt.thunks.insert(func_id, thunk);
    });
}
