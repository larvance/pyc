//! Phase 6 Runtime Heap: Pinned Slab Allocator, PEP 703-style Biased Reference Counting,
//! deterministic `__del__` finalization, thread-safe `SharedRuntime`, and per-thread `ThreadState`.

mod accessors;
mod runtime;
mod tls;

#[allow(unused_imports)]
use crate::val::{ObjId, PyVal};
#[allow(unused_imports)]
use num_bigint::BigInt;
#[allow(unused_imports)]
use num_traits::ToPrimitive;
#[allow(unused_imports)]
use rustc_hash::FxHashMap;
#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::VecDeque;
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
#[allow(unused_imports)]
use std::thread::JoinHandle;
#[allow(unused_imports)]
use std::time::Instant;

#[allow(unused_imports)]
use self::accessors::{
    GLOBAL_FN_EPOCH, MUTATION_EPOCH, NEXT_TID, SHARED_RUNTIME, TB_NAME_TABLE, TYPE_EPOCH,
    TbNameTable, shared_rt, tb_name_table,
};
pub use self::accessors::{
    SumAcc, TB_NAME_MODULE, TbName, ThreadLocalState, TracebackFrame, alloc, alloc_pylist,
    as_bigint, as_f64, as_i64, ascii_char_val, bump_epoch, bump_global_fn_epoch, bump_type_epoch,
    class_lookup_after_arena, class_lookup_arena, class_mro_arena, get_epoch, get_global_fn_epoch,
    get_type_epoch, intern_tb_name, is_subclass_arena, list_get, list_push, list_remove_at,
    list_set, list_to_vals, list_widen_dyn, make_bigint, make_dict_empty, make_dict_fast, make_int,
    make_list, make_pystr, make_set_empty, make_str, make_str_dict, raise_msg,
};
#[allow(unused_imports)]
use self::runtime::{
    ASCII_CACHE, AsciiStrCache, GC_COLLECTED, GC_COLLECTIONS, GC_ENABLED, NOT_IMPLEMENTED_BITS,
    SHAPES, ascii_cache_lock, init_ascii_cache, shapes_lock,
};
pub use self::runtime::{
    RuntimeState, gc_collected, gc_collections, gc_is_enabled, is_gc_tracked,
    is_not_implemented_val, record_gc_cycle, set_gc_enabled, set_not_implemented_val,
    visit_object_children, with_shapes, with_shapes_mut,
};
pub use self::tls::{
    current_tid, dec_ref, dec_ref_many, drain_current_temp_frame, frame_enter, frame_exit,
    has_active_temp_frame, inc_ref, init_runtime, materialize_bundled_ext_dir, push_temp_root,
    record_temp_alloc, register_thunk, reset_runtime, run_finalizers, set_thread_exc,
    snapshot_current_thread_roots, store_local_rc, with_rt, with_rt_mut, with_thread,
    with_thread_mut,
};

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
    MathHypot,
    MathFma,
    MathGcd,
    MathFactorial,
    MathIsNan,
    MathIsInf,
    MathIsFinite,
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
    ObjectSetAttr,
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
    Frame,
    Traceback,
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
    // Phase 25: exception & frame methods
    ExcWithTraceback,
    ExcAddNote,
    FrameClear,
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

/// Lightweight snapshot of a shadow-stack frame captured at exception raise time for lazy
/// `PyObject::Traceback` / `PyObject::Frame` materialization.
#[derive(Clone, Debug)]
pub struct TracebackFrameSnapshot {
    pub file: Arc<str>,
    pub func: Arc<str>,
    pub first_line: u32,
    pub line: u32,
    pub lasti: i32,
    pub argcount: u32,
    pub is_module: bool,
    pub globals: Option<PyVal>,
    pub locals: Vec<(Arc<str>, PyVal)>,
}

/// Python `frame` object materialized lazily by `sys._getframe()`, `exc.__traceback__`,
/// `inspect.currentframe()`, `sys.settrace()`, or `inspect.stack()`.
#[derive(Clone, Debug)]
pub struct PyFrame {
    pub code: PyVal,
    pub globals: PyVal,
    pub locals: PyVal,
    pub builtins: PyVal,
    pub back: Option<PyVal>,
    pub lineno: i64,
    pub lasti: i64,
    pub trace: Option<PyVal>,
    pub trace_lines: bool,
    pub trace_opcodes: bool,
    /// Optional index into the owning thread's live `tb_stack` (for syncing `f_trace` mutations).
    pub live_depth: Option<usize>,
    /// Non-zero unique per-thread ID while this frame is live on `tb_stack`; `0` once exited/frozen.
    pub frame_id: u64,
}

/// Python `traceback` object (`tb_frame`, `tb_lineno`, `tb_lasti`, `tb_next`).
#[derive(Clone, Debug)]
pub struct PyTraceback {
    pub frame: PyVal,
    pub lineno: i64,
    pub lasti: i64,
    pub next: Option<PyVal>,
}

/// Python exception instance (also backs PEP 654 `ExceptionGroup` / `BaseExceptionGroup`).
#[derive(Clone, Debug)]
pub struct PyException {
    pub class: PyVal,
    pub type_name: String,
    pub args: Vec<PyVal>,
    pub exceptions: Option<Vec<PyVal>>,
    /// Lazily materialized or explicitly attached `PyObject::Traceback`.
    pub traceback: Option<PyVal>,
    /// Captured shadow-stack frames for lazy `__traceback__` construction (outermost -> innermost).
    pub tb_frames: Vec<TracebackFrameSnapshot>,
    /// Stack depth of the outermost frame currently recorded in `tb_frames` (for unwind prepending).
    pub tb_base_depth: Option<usize>,
    /// Explicit exception cause (`raise B from A`).
    pub cause: Option<PyVal>,
    /// Implicit exception context (raised during handling of another exception).
    pub context: Option<PyVal>,
    /// True when `raise B from X` (including `from None`) was used or `__cause__` was assigned.
    pub suppress_context: bool,
    /// Optional PEP 678 `__notes__` list (`add_note()`).
    pub notes: Option<PyVal>,
    /// Arbitrary extra user attributes assigned to this exception instance.
    pub extra_attrs: Vec<(String, PyVal)>,
}

impl PyException {
    /// Creates a fresh exception instance with empty traceback/chaining fields.
    #[inline]
    pub fn new(
        class: PyVal,
        type_name: String,
        args: Vec<PyVal>,
        exceptions: Option<Vec<PyVal>>,
    ) -> Self {
        Self {
            class,
            type_name,
            args,
            exceptions,
            traceback: None,
            tb_frames: Vec::new(),
            tb_base_depth: None,
            cause: None,
            context: None,
            suppress_context: false,
            notes: None,
            extra_attrs: Vec::new(),
        }
    }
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
        filename: String,
        firstlineno: i64,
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
    // Phase 25: Lazy Frame & Traceback Objects
    Frame(PyFrame),
    Traceback(PyTraceback),
}
