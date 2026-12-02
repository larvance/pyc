//! Phase 6 Runtime Heap: Pinned Slab Allocator, PEP 703-style Biased Reference Counting,
//! deterministic `__del__` finalization, thread-safe `SharedRuntime`, and per-thread `ThreadState`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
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
            if let Some(tb) = exc.traceback {
                f(tb);
            }
            if let Some(c) = exc.cause {
                f(c);
            }
            if let Some(ctx) = exc.context {
                f(ctx);
            }
            if let Some(notes) = exc.notes {
                f(notes);
            }
            for &(_, v) in &exc.extra_attrs {
                f(v);
            }
            for snap in &exc.tb_frames {
                if let Some(g) = snap.globals {
                    f(g);
                }
                for &(_, v) in &snap.locals {
                    f(v);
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
        PyObject::Frame(fr) => {
            f(fr.code);
            f(fr.globals);
            f(fr.locals);
            f(fr.builtins);
            if let Some(b) = fr.back {
                f(b);
            }
            if let Some(t) = fr.trace {
                f(t);
            }
        }
        PyObject::Traceback(tb) => {
            f(tb.frame);
            if let Some(n) = tb.next {
                f(n);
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
            | PyObject::Frame(_)
            | PyObject::Traceback(_)
    )
}

/// Shared process-wide runtime metadata (protected by a concurrent `RwLock`).
/// All live heap objects live in the lock-free 256-shard [`crate::arena`].
pub struct RuntimeState {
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
    /// Phase 23 `sys.intern()` canonical string interning table.
    pub interned_strs: FxHashMap<String, ObjId>,
    /// Phase 23 custom codec search functions registered via `codecs.register()`.
    pub custom_codec_search: Vec<PyVal>,
    /// Phase 23 custom codec error handlers registered via `codecs.register_error()`.
    pub custom_error_handlers: FxHashMap<String, PyVal>,
}

impl std::fmt::Debug for RuntimeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (_, _, live) = crate::arena::aggregate_stats();
        let slots = crate::arena::total_slot_capacity();
        let shapes = with_shapes(|s| s.shape_count());
        f.debug_struct("RuntimeState")
            .field("slots", &slots)
            .field("live_objects", &live)
            .field("shards", &crate::arena::active_shard_count())
            .field("gc_collections", &gc_collections())
            .field("shapes", &shapes)
            .field("optimize", &self.optimize)
            .field("isolated", &self.isolated)
            .field("frozen", &self.frozen)
            .finish()
    }
}

/// Immortal empty string + 128 single-byte ASCII string cache (zero global runtime lock on read!).
#[derive(Copy, Clone, Debug)]
struct AsciiStrCache {
    empty_str: PyVal,
    ascii_chars: [PyVal; 128],
}

static ASCII_CACHE: OnceLock<RwLock<Option<AsciiStrCache>>> = OnceLock::new();

fn ascii_cache_lock() -> &'static RwLock<Option<AsciiStrCache>> {
    ASCII_CACHE.get_or_init(|| RwLock::new(None))
}

fn init_ascii_cache(interned: &mut FxHashMap<String, ObjId>) {
    let mut empty_ps = crate::str_storage::PyStr::empty();
    empty_ps.interned = true;
    let _ = empty_ps.cached_hash();
    let empty_str = crate::arena::alloc_immortal(PyObject::Str(empty_ps));
    if let Some(eid) = empty_str.as_obj() {
        interned.insert(String::new(), eid);
    }
    let mut ascii_chars = [PyVal::NONE; 128];
    for b in 0u8..128u8 {
        let s = (b as char).to_string();
        let mut ps = crate::str_storage::PyStr::from_str_slice(&s);
        ps.interned = true;
        let _ = ps.cached_hash();
        let val = crate::arena::alloc_immortal(PyObject::Str(ps));
        ascii_chars[b as usize] = val;
        if let Some(cid) = val.as_obj() {
            interned.insert(s, cid);
        }
    }
    *crate::arena::write_rw(ascii_cache_lock()) = Some(AsciiStrCache {
        empty_str,
        ascii_chars,
    });
}

/// Phase 13/24 concurrent Hidden-Class Shape Table (separate `RwLock`, Rank 2.5).
static SHAPES: OnceLock<RwLock<crate::shape::ShapeTable>> = OnceLock::new();

fn shapes_lock() -> &'static RwLock<crate::shape::ShapeTable> {
    SHAPES.get_or_init(|| RwLock::new(crate::shape::ShapeTable::new()))
}

#[inline]
pub fn with_shapes<R>(f: impl FnOnce(&crate::shape::ShapeTable) -> R) -> R {
    let _depth = crate::arena::LockDepthGuard::enter();
    let guard = crate::arena::read_rw(shapes_lock());
    f(&guard)
}

#[inline]
pub fn with_shapes_mut<R>(f: impl FnOnce(&mut crate::shape::ShapeTable) -> R) -> R {
    let _depth = crate::arena::LockDepthGuard::enter();
    let mut guard = crate::arena::write_rw(shapes_lock());
    f(&mut guard)
}

/// Atomic GC control and statistics (zero global lock on hot allocation/drain paths).
static GC_ENABLED: AtomicBool = AtomicBool::new(true);
static GC_COLLECTIONS: AtomicU64 = AtomicU64::new(0);
static GC_COLLECTED: AtomicU64 = AtomicU64::new(0);
static NOT_IMPLEMENTED_BITS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn gc_is_enabled() -> bool {
    GC_ENABLED.load(Ordering::Relaxed)
}

#[inline]
pub fn set_gc_enabled(enabled: bool) {
    GC_ENABLED.store(enabled, Ordering::Release);
}

#[inline]
pub fn gc_collections() -> u64 {
    GC_COLLECTIONS.load(Ordering::Relaxed)
}

#[inline]
pub fn gc_collected() -> u64 {
    GC_COLLECTED.load(Ordering::Relaxed)
}

#[inline]
pub fn record_gc_cycle(collected: u64) {
    GC_COLLECTIONS.fetch_add(1, Ordering::Relaxed);
    GC_COLLECTED.fetch_add(collected, Ordering::Relaxed);
}

#[inline]
pub fn set_not_implemented_val(v: PyVal) {
    NOT_IMPLEMENTED_BITS.store(v.to_bits(), Ordering::Release);
}

#[inline]
pub fn is_not_implemented_val(v: PyVal) -> bool {
    let bits = NOT_IMPLEMENTED_BITS.load(Ordering::Acquire);
    bits != 0 && v.to_bits() == bits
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

        let mut interned_strs = FxHashMap::default();
        init_ascii_cache(&mut interned_strs);

        Self {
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
            optimize,
            isolated,
            unbuffered,
            frozen,
            prefix,
            base_prefix,
            bundled_assets: FxHashMap::default(),
            interned_strs,
            custom_codec_search: Vec::new(),
            custom_error_handlers: FxHashMap::default(),
        }
    }

    /// Allocates a [`PyObject`] into the calling thread's home shard in [`crate::arena`].
    #[inline]
    pub fn alloc(&self, obj: PyObject) -> PyVal {
        crate::arena::alloc(obj)
    }

    /// Reads object `id` with zero lock for immutable objects and a per-object read lock for mutable objects.
    #[inline]
    pub fn with_obj<R>(&self, id: ObjId, f: impl FnOnce(&PyObject) -> R) -> Option<R> {
        crate::arena::with_obj(id, f)
    }

    /// Mutates object `id` under its per-object critical section.
    #[inline]
    pub fn with_obj_mut<R>(&self, id: ObjId, f: impl FnOnce(&mut PyObject) -> R) -> Option<R> {
        crate::arena::with_obj_mut(id, f)
    }

    /// Increments the atomic/biased reference count of `val` (no-op for unboxed scalars).
    #[inline]
    pub fn inc_ref_val(&self, val: PyVal) {
        crate::arena::inc_ref_val(val);
    }

    /// Decrements `initial` IDs and returns any `(instance, __del__)` finalizers to invoke outside locks.
    #[inline]
    pub fn dec_ref_ids_collect_finalizers(
        &self,
        initial: impl IntoIterator<Item = ObjId>,
    ) -> Vec<(PyVal, PyVal)> {
        crate::arena::dec_ref_ids_collect_finalizers(initial)
    }

    /// Boxes a 64-bit signed integer inline if 48-bit, or as `PyObject::BigInt` otherwise.
    #[inline]
    pub fn make_int(&self, n: i64) -> PyVal {
        make_int(n)
    }

    /// Boxes a `BigInt`, demoting to 48-bit inline int whenever it fits.
    #[inline]
    pub fn make_bigint(&self, n: BigInt) -> PyVal {
        make_bigint(n)
    }

    /// Allocates or returns a cached immortal `PyStr` from a Rust `String` / `&str`.
    #[inline]
    pub fn make_str(&self, s: impl Into<String>) -> PyVal {
        make_str(s)
    }

    /// Allocates or returns a cached immortal `PyStr` from an existing `PyStr`.
    #[inline]
    pub fn make_pystr(&self, s: crate::str_storage::PyStr) -> PyVal {
        make_pystr(s)
    }

    /// Returns the immortal cached single-byte ASCII string for `b < 128` (zero heap allocation).
    #[inline]
    pub fn ascii_char_val(&self, b: u8) -> PyVal {
        ascii_char_val(b)
    }

    /// Interns a Python `str` (`sys.intern(s)`), pinning and returning the canonical `PyVal`.
    pub fn intern_str(&mut self, val: PyVal) -> Option<PyVal> {
        let id = val.as_obj()?;
        let (key, is_wtf8) = crate::arena::with_obj(id, |obj| match obj {
            PyObject::Str(ps) => Some((ps.to_owned_string(), ps.is_wtf8())),
            _ => None,
        })??;
        if is_wtf8 {
            return Some(val);
        }
        if let Some(&existing_id) = self.interned_strs.get(&key) {
            return Some(PyVal::from_obj(existing_id));
        }
        crate::arena::mark_immortal(id);
        let _ = crate::arena::with_obj(id, |obj| {
            if let PyObject::Str(ps) = obj {
                let _ = ps.cached_hash();
            }
        });
        self.interned_strs.insert(key, id);
        Some(val)
    }

    /// Sets the calling thread's pending exception of type `exc_name` with message `msg`.
    pub fn raise_msg(&self, exc_name: &str, msg: impl Into<String>) -> PyVal {
        let cls = self
            .exc_classes
            .get(exc_name)
            .copied()
            .or_else(|| self.exc_classes.get("Exception").copied())
            .unwrap_or(PyVal::NONE);
        let msg_val = make_str(msg);
        let mut pe = PyException::new(cls, exc_name.to_owned(), vec![msg_val], None);
        crate::frame::populate_new_exception_meta(&mut pe);
        let exc = crate::arena::alloc(PyObject::Exception(pe));
        crate::arena::inc_ref_val(exc);
        set_thread_exc(Some(exc));
        crate::frame::on_raise_event(exc);
        PyVal::NONE
    }

    /// Extracts an `i64` from an inline int, `bool`, or fitting `BigInt`.
    #[inline]
    pub fn as_i64(&self, v: PyVal) -> Option<i64> {
        as_i64(v)
    }

    /// Extracts a `BigInt` from an inline int, `bool`, or `BigInt`.
    #[inline]
    pub fn as_bigint(&self, v: PyVal) -> Option<BigInt> {
        as_bigint(v)
    }

    /// Extracts an `f64` from a float, inline int, `bool`, or `BigInt`.
    #[inline]
    pub fn as_f64(&self, v: PyVal) -> Option<f64> {
        as_f64(v)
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
            match crate::arena::with_obj(id, |obj| match obj {
                PyObject::BigInt(_) => Ok(BuiltinType::Int),
                PyObject::Complex(_, _) => Ok(BuiltinType::Complex),
                PyObject::Str(_) => Ok(BuiltinType::Str),
                PyObject::Bytes(_) => Ok(BuiltinType::Bytes),
                PyObject::List(_) => Ok(BuiltinType::List),
                PyObject::Tuple(_) => Ok(BuiltinType::Tuple),
                PyObject::Dict(_) => Ok(BuiltinType::Dict),
                PyObject::Set(_) => Ok(BuiltinType::Set),
                PyObject::DictView { kind, .. } => Ok(match kind {
                    crate::dict_storage::DictViewKind::Keys => BuiltinType::DictKeys,
                    crate::dict_storage::DictViewKind::Values => BuiltinType::DictValues,
                    crate::dict_storage::DictViewKind::Items => BuiltinType::DictItems,
                }),
                PyObject::Range { .. } => Ok(BuiltinType::Range),
                PyObject::Slice { .. } => Ok(BuiltinType::Slice),
                PyObject::Func(_)
                | PyObject::BuiltinFn(_)
                | PyObject::NativeFn { .. }
                | PyObject::BoundMethod { .. }
                | PyObject::BuiltinMethod { .. } => Ok(BuiltinType::Function),
                PyObject::Class(c) => {
                    if !c.metaclass.is_none() {
                        Err(c.metaclass)
                    } else {
                        Ok(BuiltinType::Type)
                    }
                }
                PyObject::Module { .. } => Ok(BuiltinType::Module),
                PyObject::WeakRef { .. } => Ok(BuiltinType::WeakRef),
                PyObject::Thread(_) => Ok(BuiltinType::Thread),
                PyObject::Lock(_) => Ok(BuiltinType::Lock),
                PyObject::Event(_) => Ok(BuiltinType::Event),
                PyObject::Queue(_) => Ok(BuiltinType::Queue),
                PyObject::Property { .. } => Ok(BuiltinType::Property),
                PyObject::ClassMethod(_) => Ok(BuiltinType::ClassMethod),
                PyObject::StaticMethod(_) => Ok(BuiltinType::StaticMethod),
                PyObject::Super { .. } => Ok(BuiltinType::Super),
                PyObject::NotImplemented => Ok(BuiltinType::NotImplementedType),
                PyObject::CodeObj { .. } | PyObject::CompiledCode { .. } => Ok(BuiltinType::Code),
                PyObject::Frame(_) => Ok(BuiltinType::Frame),
                PyObject::Traceback(_) => Ok(BuiltinType::Traceback),
                PyObject::Generator(g) => Ok(match g.kind {
                    PyGenKind::Generator => BuiltinType::Generator,
                    PyGenKind::Coroutine => BuiltinType::Coroutine,
                    PyGenKind::AsyncGen => BuiltinType::AsyncGenerator,
                }),
                PyObject::AsyncTask(_) => Ok(BuiltinType::Task),
                PyObject::ContextVar { .. } => Ok(BuiltinType::ContextVar),
                PyObject::Context(_) => Ok(BuiltinType::Context),
                PyObject::ContextToken { .. } => Ok(BuiltinType::Token),
                PyObject::Instance(inst) => Err(inst.class),
                PyObject::Exception(exc) => Err(exc.class),
                _ => Ok(BuiltinType::Object),
            }) {
                Some(Ok(b)) => b,
                Some(Err(cls_val)) => return cls_val,
                None => BuiltinType::Object,
            }
        } else {
            BuiltinType::Object
        };
        self.type_classes.get(&bt).copied().unwrap_or(PyVal::NONE)
    }

    #[inline]
    pub fn make_dict_empty(&self) -> PyVal {
        make_dict_empty()
    }

    #[inline]
    pub fn make_dict_fast(&self, pairs: Vec<(PyVal, PyVal)>) -> PyVal {
        make_dict_fast(pairs)
    }

    pub fn make_str_dict(&self, entries: &[(String, PyVal)]) -> PyVal {
        make_str_dict(entries)
    }

    #[inline]
    pub fn make_set_empty(&self) -> PyVal {
        make_set_empty()
    }

    #[inline]
    pub fn make_list(&self, vals: Vec<PyVal>) -> PyVal {
        make_list(vals)
    }

    #[inline]
    pub fn alloc_pylist(&self, pl: crate::list_storage::PyList) -> PyVal {
        alloc_pylist(pl)
    }

    #[inline]
    pub fn list_get(&self, id: ObjId, idx: usize) -> Option<PyVal> {
        list_get(id, idx)
    }

    #[inline]
    pub fn list_to_vals(&self, id: ObjId) -> Option<Vec<PyVal>> {
        list_to_vals(id)
    }

    #[inline]
    pub fn list_widen_dyn(&self, id: ObjId) {
        list_widen_dyn(id);
    }

    #[inline]
    pub fn list_push(&self, id: ObjId, val: PyVal) {
        list_push(id, val);
    }

    #[inline]
    pub fn list_set(&self, id: ObjId, idx: usize, val: PyVal) -> Option<PyVal> {
        list_set(id, idx, val)
    }

    #[inline]
    pub fn list_remove_at(&self, id: ObjId, idx: usize) -> Option<PyVal> {
        list_remove_at(id, idx)
    }

    #[inline]
    pub fn class_mro(&self, cls: PyVal) -> Vec<PyVal> {
        class_mro_arena(cls)
    }

    pub fn is_subclass(&self, cls: PyVal, target_cls: PyVal) -> bool {
        if cls == target_cls {
            return true;
        }
        if let Some(obj_cls) = self.type_classes.get(&BuiltinType::Object)
            && target_cls == *obj_cls
        {
            return true;
        }
        is_subclass_arena(cls, target_cls)
    }

    #[inline]
    pub fn class_lookup(&self, cls: PyVal, name: &str) -> Option<PyVal> {
        class_lookup_arena(cls, name)
    }

    #[inline]
    pub fn class_lookup_after(
        &self,
        obj_type: PyVal,
        start_type: PyVal,
        name: &str,
    ) -> Option<PyVal> {
        class_lookup_after_arena(obj_type, start_type, name)
    }
}

// =========================================================================
// Free-Threaded Sharded-Arena Helpers (Zero Global Lock!)
// =========================================================================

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

static SHARED_RUNTIME: OnceLock<RwLock<RuntimeState>> = OnceLock::new();
static NEXT_TID: AtomicU32 = AtomicU32::new(0);
/// PEP 509 / CPython 3.12-style watchpoint epoch bumped whenever a module function/callable binding is monkey-patched.
static GLOBAL_FN_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Type-dictionary watchpoint epoch bumped whenever any class attribute is mutated or deleted.
static TYPE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Monotonic global/class mutation epoch counter (Phase 12 watchpoint foundation).
static MUTATION_EPOCH: AtomicU64 = AtomicU64::new(1);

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

struct TbNameTable {
    names: Vec<Arc<str>>,
    by_str: FxHashMap<Arc<str>, TbName>,
}

impl TbNameTable {
    fn new() -> Self {
        let mod_name: Arc<str> = Arc::from("<module>");
        let mut by_str = FxHashMap::default();
        by_str.insert(Arc::clone(&mod_name), TB_NAME_MODULE);
        Self {
            names: vec![mod_name],
            by_str,
        }
    }
}

static TB_NAME_TABLE: OnceLock<RwLock<TbNameTable>> = OnceLock::new();

fn tb_name_table() -> &'static RwLock<TbNameTable> {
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

fn shared_rt() -> &'static RwLock<RuntimeState> {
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
    fn new() -> Self {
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

thread_local! {
    static THREAD_STATE: RefCell<ThreadLocalState> = RefCell::new(ThreadLocalState::new());
}

/// Returns the compact numeric ID of the calling OS thread (main thread = 0, workers = 1, 2, ...).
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

/// Snapshots all live stack roots held by the calling thread (for stop-the-world safepoint GC).
pub fn snapshot_current_thread_roots() -> Vec<ObjId> {
    with_thread(|ts| {
        let mut roots = Vec::new();
        if let Some(exc) = ts.pending_exc
            && let Some(id) = exc.as_obj()
        {
            roots.push(id);
        }
        for &exc in &ts.handled_exc_stack {
            if let Some(id) = exc.as_obj() {
                roots.push(id);
            }
        }
        if let Some(tf) = ts.trace_fn
            && let Some(id) = tf.as_obj()
        {
            roots.push(id);
        }
        if let Some(pf) = ts.profile_fn
            && let Some(id) = pf.as_obj()
        {
            roots.push(id);
        }
        for tf in &ts.tb_stack {
            if let Some(g) = tf.globals.and_then(PyVal::as_obj) {
                roots.push(g);
            }
            if let Some(lt) = tf.local_trace.and_then(PyVal::as_obj) {
                roots.push(lt);
            }
            if let Some(co) = tf.code_obj.and_then(PyVal::as_obj) {
                roots.push(co);
            }
            if let Some(fo) = tf.frame_obj.and_then(PyVal::as_obj) {
                roots.push(fo);
            }
            for &(_, v) in &tf.locals {
                if let Some(id) = v.as_obj() {
                    roots.push(id);
                }
            }
        }
        for frame in &ts.env_stack {
            for &v in frame {
                if let Some(id) = v.as_obj() {
                    roots.push(id);
                }
            }
        }
        roots.extend_from_slice(&ts.temp_pool);
        for &(c, s) in &ts.call_stack {
            if let Some(id) = c.and_then(PyVal::as_obj) {
                roots.push(id);
            }
            if let Some(id) = s.and_then(PyVal::as_obj) {
                roots.push(id);
            }
        }
        for &(_, v) in &ts.context_vars {
            if let Some(id) = v.as_obj() {
                roots.push(id);
            }
        }
        roots.extend_from_slice(&ts.event_loop_tasks);
        roots
    })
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
    with_thread(|ts| !ts.temp_marks.is_empty())
}

#[inline]
pub fn record_temp_alloc(id: ObjId) {
    push_temp_root(id);
}

#[inline]
pub fn push_temp_root(id: ObjId) {
    with_thread_mut(|ts| {
        if !ts.temp_marks.is_empty() {
            ts.temp_pool.push(id);
        }
    });
}

/// Runs `f` with concurrent shared read access (`RwLock::read`) to global [`RuntimeState`].
#[inline]
pub fn with_rt<R>(f: impl FnOnce(&RuntimeState) -> R) -> R {
    let _depth = crate::arena::LockDepthGuard::enter();
    let guard = crate::arena::read_rw(shared_rt());
    f(&guard)
}

/// Runs `f` with exclusive write access (`RwLock::write`) to global [`RuntimeState`].
#[inline]
pub fn with_rt_mut<R>(f: impl FnOnce(&mut RuntimeState) -> R) -> R {
    let _depth = crate::arena::LockDepthGuard::enter();
    let mut guard = crate::arena::write_rw(shared_rt());
    f(&mut guard)
}

/// Increments the atomic/biased reference count of `val` (zero global lock!).
#[inline]
pub fn inc_ref(val: PyVal) {
    crate::arena::inc_ref_val(val);
}

/// Decrements the reference count of `val`, invoking any `__del__` finalizers safely outside
/// locks and recycling freed slots into their home shard's `free_list` / `delayed_free`.
#[inline]
pub fn dec_ref(val: PyVal) {
    let Some(id) = val.as_obj() else {
        return;
    };
    if crate::arena::dec_ref_try_nonzero(id, current_tid()) {
        return;
    }
    dec_ref_many([id]);
}

/// Batch-decrements `ids` directly in [`crate::arena`] (zero global lock!) and runs any `__del__` finalizers.
pub fn dec_ref_many(ids: impl IntoIterator<Item = ObjId>) {
    let finalizers = crate::arena::dec_ref_ids_collect_finalizers(ids);
    run_finalizers(finalizers);
}

/// Executes pending `__del__` finalizers outside locks, then drops the temporary resurrection ref.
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
            let more = crate::arena::dec_ref_ids_collect_finalizers([id]);
            if !more.is_empty() {
                run_finalizers(more);
            }
        }
    }
    with_thread_mut(|ts| {
        ts.pending_exc = saved_exc;
    });
}

/// Enters a new frame-scoped temporary root pool (flat mark push: zero heap allocation!).
#[inline]
pub fn frame_enter() {
    with_thread_mut(|ts| {
        let mark = ts.temp_pool.len();
        ts.temp_marks.push(mark);
    });
}

/// Exits the active frame-scoped temp pool, transferring the caller's already-pinned
/// `ret_val` (+1 ref) into the parent frame's pool and releasing all temporaries allocated
/// during the exiting frame.
#[inline]
pub fn frame_exit(ret_val: PyVal) {
    let popped = with_thread_mut(|ts| {
        let mark = ts.temp_marks.pop().unwrap_or(0);
        let drained = if ts.temp_pool.len() > mark {
            ts.temp_pool.split_off(mark)
        } else {
            Vec::new()
        };
        if let Some(ret_id) = ret_val.as_obj()
            && !ts.temp_marks.is_empty()
        {
            ts.temp_pool.push(ret_id);
        }
        drained
    });
    if !popped.is_empty() {
        dec_ref_many(popped);
    }
    crate::arena::safepoint_poll();
}

/// Drains temporary roots accumulated in the current frame (safe at statement boundaries
/// and loop back-edges where zero `Dyn` SSA register values are live).
#[inline]
pub fn drain_current_temp_frame() {
    crate::arena::safepoint_poll();
    let drained = with_thread_mut(|ts| {
        if let Some(&mark) = ts.temp_marks.last()
            && ts.temp_pool.len() > mark
        {
            ts.temp_pool.split_off(mark)
        } else {
            Vec::new()
        }
    });
    if !drained.is_empty() {
        dec_ref_many(drained);
        if gc_is_enabled() && crate::arena::allocs_since_gc() >= 8_192 {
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

/// Resets runtime state cleanly (used in single-threaded unit tests).
pub fn reset_runtime() {
    crate::arena::reset_arena();
    with_shapes_mut(|s| *s = crate::shape::ShapeTable::new());
    GC_ENABLED.store(true, Ordering::Release);
    GC_COLLECTIONS.store(0, Ordering::Release);
    GC_COLLECTED.store(0, Ordering::Release);
    NOT_IMPLEMENTED_BITS.store(0, Ordering::Release);
    with_rt_mut(|rt| {
        *rt = RuntimeState::new();
    });
    with_thread_mut(|ts| {
        ts.pending_exc = None;
        ts.handled_exc_stack.clear();
        ts.env_stack.clear();
        ts.temp_pool.clear();
        ts.temp_marks.clear();
        ts.call_stack.clear();
        ts.in_attr_hook.clear();
        ts.last_stop_value = PyVal::NONE;
        ts.context_vars.clear();
        ts.event_loop_tasks.clear();
        ts.globals_stack.clear();
        ts.tb_stack.clear();
        ts.captured_tb.clear();
        ts.trace_fn = None;
        ts.profile_fn = None;
        ts.in_trace_hook = false;
    });
    crate::frame::reset_frame_state();
    init_runtime();
}

/// Registers a compiled function thunk by its `FuncId`.
pub fn register_thunk(func_id: u32, thunk: CompiledThunk) {
    with_rt_mut(|rt| {
        rt.thunks.insert(func_id, thunk);
    });
}

/// Extracts any bundled native C/abi3 extension assets (`__pyc_ext__/<rel>`) embedded by
/// `pyc bundle --venv` into a per-process temporary directory once and returns that directory
/// so both `pyc-capi` and `pyc-capi-bridge` can `dlopen` them in standalone bundled binaries.
pub fn materialize_bundled_ext_dir() -> Option<std::path::PathBuf> {
    static EXT_DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    EXT_DIR
        .get_or_init(|| {
            let exts: Vec<(String, Vec<u8>)> = with_rt(|rt| {
                rt.bundled_assets
                    .iter()
                    .filter_map(|(k, v)| {
                        k.strip_prefix("__pyc_ext__/")
                            .map(|rel| (rel.to_owned(), v.clone()))
                    })
                    .collect()
            });
            if exts.is_empty() {
                return None;
            }
            let dir = std::env::temp_dir().join(format!("pyc_bundle_ext_{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            for (rel, bytes) in exts {
                let target = dir.join(&rel);
                if let Some(parent) = target.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&target, &bytes);
            }
            Some(dir)
        })
        .clone()
}
