//! `RuntimeState` global object/intern/module storage and runtime lifecycle.

#[allow(unused_imports)]
use super::*;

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
pub(super) struct AsciiStrCache {
    pub(super) empty_str: PyVal,
    pub(super) ascii_chars: [PyVal; 128],
}

pub(super) static ASCII_CACHE: OnceLock<RwLock<Option<AsciiStrCache>>> = OnceLock::new();

pub(super) fn ascii_cache_lock() -> &'static RwLock<Option<AsciiStrCache>> {
    ASCII_CACHE.get_or_init(|| RwLock::new(None))
}

pub(super) fn init_ascii_cache(interned: &mut FxHashMap<String, ObjId>) {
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
pub(super) static SHAPES: OnceLock<RwLock<crate::shape::ShapeTable>> = OnceLock::new();

pub(super) fn shapes_lock() -> &'static RwLock<crate::shape::ShapeTable> {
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
pub(super) static GC_ENABLED: AtomicBool = AtomicBool::new(true);
pub(super) static GC_COLLECTIONS: AtomicU64 = AtomicU64::new(0);
pub(super) static GC_COLLECTED: AtomicU64 = AtomicU64::new(0);
pub(super) static NOT_IMPLEMENTED_BITS: AtomicU64 = AtomicU64::new(0);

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
    pub(super) fn new() -> Self {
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
