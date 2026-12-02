//! Phase 9 Runtime Hook Registry, Multi-Module Globals Stack, and `importlib`-faithful Import Resolver.
//!
//! Decouples `pyc-rt` cleanly from `pyc-stdlib`, `pyc-jit`, and Phase 10/11 C-API bridges while
//! keeping the entire workspace dependency graph acyclic and pure-safe.

mod import;

#[allow(unused_imports)]
use crate::builtins;
#[allow(unused_imports)]
use crate::fmt;
#[allow(unused_imports)]
use crate::heap::{PyObject, dec_ref, inc_ref, with_rt, with_rt_mut, with_thread, with_thread_mut};
#[allow(unused_imports)]
use crate::ops;
#[allow(unused_imports)]
use crate::val::PyVal;
#[allow(unused_imports)]
use std::sync::atomic::{AtomicU32, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, OnceLock};

#[allow(unused_imports)]
use self::import::{
    current_package_name, del_in_namespace, import_single_absolute_with_path, lookup_cached_module,
    lookup_in_namespace, resolve_relative_name, store_in_namespace, try_sys_meta_path,
};
pub use self::import::{
    get_sys_attr_if_loaded, import_from_attr, import_module_full, import_star,
    load_module_from_spec, module_from_spec_rt, sync_sys_module_remove, sync_sys_module_set,
};

/// Pure-safe native Rust callable stored inside `PyObject::NativeFn`.
pub type NativeCallback = Arc<dyn Fn(&[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;

/// Compiled AOT module entry-point signature registered at process startup by `pyc-linker`.
pub type AotModuleEntry = extern "C" fn() -> u64;

/// Metadata for an AOT-compiled Python module linked directly into the executable.
#[derive(Clone, Debug)]
pub struct AotModuleRecord {
    pub name: String,
    pub file: String,
    pub package: String,
    pub entry: AotModuleEntry,
}

/// Evaluation mode for `eval()`, `exec()`, and `compile()`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum EvalMode {
    Eval,
    Exec,
    Single,
}

/// Dynamic evaluation hook implemented by `pyc-jit` (`cranelift-jit`).
pub type EvalHook = fn(source: &str, mode: EvalMode, globals: PyVal, locals: PyVal) -> PyVal;

/// Dynamic module loader hook (`pyc-stdlib`, `pyc-jit` filesystem `.py` loader, Phase 10/11 C-API `.so` loader).
pub type ModuleLoaderHook = fn(mod_name: &str) -> Option<PyVal>;

/// Native `open()` hook implemented by `pyc-stdlib`.
pub type OpenHook = fn(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal;

/// Cross-runtime Buffer Protocol descriptor (`Py_buffer` / `memoryview` / Phase 14+16 SIMD loops).
#[derive(Clone, Debug)]
pub struct PyBufferView {
    pub ptr: usize,
    pub len: usize,
    pub itemsize: usize,
    pub ndim: usize,
    pub format: String,
    pub shape: Vec<isize>,
    pub strides: Vec<isize>,
    pub suboffsets: Vec<isize>,
    pub readonly: bool,
    pub bytes_copy: Vec<u8>,
}

/// Hook acquiring a Buffer Protocol view from a `ForeignPyObj` or native buffer exporter.
pub type BufferAcquireHook = fn(obj: PyVal) -> Option<PyBufferView>;

/// Hook constructing a Python `memoryview(obj)`.
pub type MemoryViewHook = fn(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal;

/// Hook for PEP 451/420 `sys.path_hooks`, `zipimport`, and namespace package resolution.
pub type ImportlibPathHook = fn(fullname: &str, parent_path: Option<PyVal>) -> Option<PyVal>;

/// Hook constructing a Python subclass of a bridged CPython C-extension type (`class Sub(ExtType):`).
pub type ForeignSubclassHook =
    fn(name: &str, bases: &[PyVal], namespace: PyVal, kw: &[(String, PyVal)]) -> Option<PyVal>;

/// Hook constructing a `weakref.ref` for bridged CPython C-extension objects.
pub type ForeignWeakrefHook = fn(target: PyVal, callback: Option<PyVal>) -> Option<PyVal>;

static STDLIB_IMPORT_HOOK: OnceLock<ModuleLoaderHook> = OnceLock::new();
static IMPORTLIB_PATH_HOOK: OnceLock<ImportlibPathHook> = OnceLock::new();
static JIT_EVAL_HOOK: OnceLock<EvalHook> = OnceLock::new();
static JIT_IMPORT_HOOK: OnceLock<ModuleLoaderHook> = OnceLock::new();
static NATIVE_CAPI_IMPORT_HOOK: OnceLock<ModuleLoaderHook> = OnceLock::new();
static EXT_IMPORT_HOOK: OnceLock<ModuleLoaderHook> = OnceLock::new();
static OPEN_HOOK: OnceLock<OpenHook> = OnceLock::new();
static NATIVE_BUFFER_HOOK: OnceLock<BufferAcquireHook> = OnceLock::new();
static BUFFER_HOOK: OnceLock<BufferAcquireHook> = OnceLock::new();
static MEMORYVIEW_HOOK: OnceLock<MemoryViewHook> = OnceLock::new();
static FOREIGN_SUBCLASS_HOOK: OnceLock<ForeignSubclassHook> = OnceLock::new();
static FOREIGN_WEAKREF_HOOK: OnceLock<ForeignWeakrefHook> = OnceLock::new();

/// Allocates globally unique non-overlapping `FuncId` ranges for JIT-compiled modules (starting at 100,000).
static NEXT_JIT_FUNC_ID: AtomicU32 = AtomicU32::new(100_000);

/// Reserves `count` fresh global `FuncId`s for a dynamically JIT-compiled module.
pub fn alloc_jit_func_id_block(count: u32) -> u32 {
    NEXT_JIT_FUNC_ID.fetch_add(count.max(1), Ordering::Relaxed)
}

/// Registers the `pyc-stdlib` module loader hook (idempotent).
pub fn register_stdlib_import_hook(hook: ModuleLoaderHook) {
    let _ = STDLIB_IMPORT_HOOK.set(hook);
}

/// Registers the `pyc-stdlib` PEP 451/420 path-hooks / `zipimport` / namespace importer (idempotent).
pub fn register_importlib_path_hook(hook: ImportlibPathHook) {
    let _ = IMPORTLIB_PATH_HOOK.set(hook);
}

/// Registers the `pyc-stdlib` `open()` implementation (idempotent).
pub fn register_open_hook(hook: OpenHook) {
    let _ = OPEN_HOOK.set(hook);
}

/// Registers the `pyc-jit` `eval()`/`exec()` hook (idempotent).
pub fn register_jit_eval_hook(hook: EvalHook) {
    let _ = JIT_EVAL_HOOK.set(hook);
}

/// Registers the `pyc-jit` runtime `.py` file importer hook (idempotent).
pub fn register_jit_import_hook(hook: ModuleLoaderHook) {
    let _ = JIT_IMPORT_HOOK.set(hook);
}

/// Registers the Phase 11 clean-room native C-API / HPy / `abi3` extension loader (tried BEFORE Tier-1 bridge!).
pub fn register_native_capi_import_hook(hook: ModuleLoaderHook) {
    let _ = NATIVE_CAPI_IMPORT_HOOK.set(hook);
}

/// Registers the Phase 10 Tier-1 CPython 3.14 `.so` extension bridge loader (idempotent).
pub fn register_ext_import_hook(hook: ModuleLoaderHook) {
    let _ = EXT_IMPORT_HOOK.set(hook);
}

/// Registers the Phase 11 clean-room native Buffer Protocol acquisition hook (`Py_buffer` without `libpython`).
pub fn register_native_buffer_hook(hook: BufferAcquireHook) {
    let _ = NATIVE_BUFFER_HOOK.set(hook);
}

/// Registers the Buffer Protocol acquisition hook (`Py_buffer`).
pub fn register_buffer_hook(hook: BufferAcquireHook) {
    let _ = BUFFER_HOOK.set(hook);
}

/// Registers the `memoryview()` constructor hook.
pub fn register_memoryview_hook(hook: MemoryViewHook) {
    let _ = MEMORYVIEW_HOOK.set(hook);
}

/// Registers the Phase 36 foreign C-extension subclassing hook (`class Sub(ExtType):`).
pub fn register_foreign_subclass_hook(hook: ForeignSubclassHook) {
    let _ = FOREIGN_SUBCLASS_HOOK.set(hook);
}

/// Registers the Phase 36 foreign C-extension `weakref.ref` hook.
pub fn register_foreign_weakref_hook(hook: ForeignWeakrefHook) {
    let _ = FOREIGN_WEAKREF_HOOK.set(hook);
}

/// Attempts to build a subclass of a bridged CPython C-extension type via `pyc-capi-bridge`.
pub fn try_foreign_subclass(
    name: &str,
    bases: &[PyVal],
    namespace: PyVal,
    kw: &[(String, PyVal)],
) -> Option<PyVal> {
    FOREIGN_SUBCLASS_HOOK
        .get()
        .and_then(|h| h(name, bases, namespace, kw))
}

/// Attempts to create a `weakref.ref` targeting a bridged CPython C-extension object.
pub fn try_foreign_weakref(target: PyVal, callback: Option<PyVal>) -> Option<PyVal> {
    FOREIGN_WEAKREF_HOOK.get().and_then(|h| h(target, callback))
}

thread_local! {
    static SKIP_BYTES_COPY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether buffer exporters must snapshot the exported bytes into [`PyBufferView::bytes_copy`].
/// False while a pointer-only acquisition (`acquire_buffer_view_nocopy`) is in progress.
pub fn buffer_copy_wanted() -> bool {
    !SKIP_BYTES_COPY.with(std::cell::Cell::get)
}

/// Like [`acquire_buffer_view`] but skips the `bytes_copy` snapshot. Used by zero-copy consumers
/// (`PinBuffer`, native FFI marshalling) that only need `ptr`/`len`/`format`/`strides` and would
/// otherwise memcpy the whole exported buffer on every call.
pub fn acquire_buffer_view_nocopy(obj: PyVal) -> Option<PyBufferView> {
    SKIP_BYTES_COPY.with(|c| c.set(true));
    let view = acquire_buffer_view(obj);
    SKIP_BYTES_COPY.with(|c| c.set(false));
    view
}

/// Attempts to acquire a [`PyBufferView`] from any Python object (`bytes`, `memoryview`, or C-API buffer exporter).
pub fn acquire_buffer_view(obj: PyVal) -> Option<PyBufferView> {
    enum LocalBuf {
        Bytes(Vec<u8>),
        MemView(PyBufferView),
    }
    if let Some(local) = obj.as_obj().and_then(|id| {
        crate::arena::with_obj(id, |o| match o {
            PyObject::Bytes(b) => Some(LocalBuf::Bytes(b.clone())),
            PyObject::NativeObj {
                type_name, payload, ..
            } if type_name == "memoryview" => payload
                .0
                .downcast_ref::<PyBufferView>()
                .cloned()
                .map(LocalBuf::MemView),
            _ => None,
        })
        .flatten()
    }) {
        return Some(match local {
            LocalBuf::Bytes(bs) => {
                let len = bs.len();
                PyBufferView {
                    ptr: 0,
                    len,
                    itemsize: 1,
                    ndim: 1,
                    format: "B".to_owned(),
                    shape: vec![len as isize],
                    strides: vec![1],
                    suboffsets: Vec::new(),
                    readonly: true,
                    bytes_copy: bs,
                }
            }
            LocalBuf::MemView(v) => v,
        });
    }
    if let Some(v) = NATIVE_BUFFER_HOOK.get().and_then(|h| h(obj)) {
        return Some(v);
    }
    BUFFER_HOOK.get().and_then(|h| h(obj))
}

/// Invokes the registered `memoryview()` constructor.
pub fn call_memoryview(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    if let Some(hook) = MEMORYVIEW_HOOK.get() {
        return hook(args, kw);
    }
    crate::heap::raise_msg("RuntimeError", "memoryview() requires C-API buffer runtime")
}

/// Registers an AOT-compiled Python module linked into this binary.
pub fn register_aot_module(name: String, file: String, package: String, entry: AotModuleEntry) {
    with_rt_mut(|rt| {
        rt.aot_modules.insert(
            name.clone(),
            AotModuleRecord {
                name,
                file,
                package,
                entry,
            },
        );
    });
}

/// Invokes the registered `open()` hook (or raises `NotImplementedError` if stdlib is not linked).
pub fn call_open(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    if let Some(hook) = OPEN_HOOK.get() {
        return hook(args, kw);
    }
    crate::heap::raise_msg("RuntimeError", "open() requires pyc-stdlib runtime linkage")
}

/// Invokes the registered `pyc-jit` `eval()` / `exec()` hook.
pub fn call_eval_hook(source: &str, mode: EvalMode, globals: PyVal, locals: PyVal) -> PyVal {
    if let Some(hook) = JIT_EVAL_HOOK.get() {
        return hook(source, mode, globals, locals);
    }
    crate::heap::raise_msg(
        "RuntimeError",
        "eval()/exec() requires pyc-jit runtime linkage",
    )
}

// =========================================================================
// Active Module / Frame Globals Stack
// =========================================================================

/// Returns the active globals container on the calling thread (`Some(Dict|Module)`), or `None` for `__main__`.
#[inline]
pub fn current_globals_frame() -> Option<PyVal> {
    with_thread(|ts| ts.globals_stack.last().copied().flatten())
}

/// Pushes a module or dict onto the active thread's globals stack.
#[inline]
pub fn push_globals_frame(g: PyVal) {
    let target = unwrap_module_dict(g).unwrap_or(g);
    inc_ref(target);
    with_thread_mut(|ts| ts.globals_stack.push(Some(target)));
}

/// Pushes an optional globals namespace (`None` = `__main__`, `Some(ns)` = module/dict).
#[inline]
pub fn push_globals_frame_opt(g: Option<PyVal>) {
    let target = g.map(|v| unwrap_module_dict(v).unwrap_or(v));
    if let Some(v) = target {
        inc_ref(v);
    }
    with_thread_mut(|ts| ts.globals_stack.push(target));
}

/// Pops the top globals container from the active thread's globals stack.
#[inline]
pub fn pop_globals_frame() {
    let popped = with_thread_mut(|ts| ts.globals_stack.pop()).flatten();
    if let Some(g) = popped {
        dec_ref(g);
    }
}

/// Looks up `name` in the active globals frame (or `__main__` `rt.globals`), then `rt.builtins`.
pub fn load_global_name(name: &str) -> PyVal {
    if name == "__class__"
        && let Some(cls) =
            with_thread(|ts| ts.call_stack.iter().rev().find_map(|&(def_cls, _)| def_cls))
    {
        return cls;
    }

    if let Some(frame) = current_globals_frame() {
        let found = lookup_in_namespace(frame, name);
        if let Some(v) = found {
            return v;
        }
        // Check custom `__builtins__` override inside dict if any, else `rt.builtins`.
        return with_rt(|rt| {
            if let Some(&v) = rt.builtins.get(name) {
                return v;
            }
            rt.raise_msg("NameError", format!("name '{name}' is not defined"))
        });
    }

    with_rt(|rt| {
        if let Some(&v) = rt.globals.get(name) {
            return v;
        }
        if let Some(&v) = rt.builtins.get(name) {
            return v;
        }
        rt.raise_msg("NameError", format!("name '{name}' is not defined"))
    })
}

fn is_callable_obj(_rt: &crate::heap::RuntimeState, v: PyVal) -> bool {
    v.as_obj().is_some_and(|id| {
        crate::arena::with_obj(id, |o| {
            matches!(
                o,
                PyObject::Func(_)
                    | PyObject::NativeFn { .. }
                    | PyObject::BuiltinFn(_)
                    | PyObject::BoundMethod { .. }
                    | PyObject::Class(_)
            )
        })
        .unwrap_or(false)
    })
}

/// Stores `name = val` into the active globals frame (or `__main__` `rt.globals`).
pub fn store_global_name(name: &str, val: PyVal) {
    crate::arena::immortalize_if_code(val);
    if let Some(frame) = current_globals_frame() {
        store_in_namespace(frame, name, val);
        return;
    }
    let old = with_rt_mut(|rt| {
        rt.inc_ref_val(val);
        crate::heap::bump_epoch();
        let prev = rt.globals.insert(name.to_owned(), val);
        if let Some(p) = prev
            && is_callable_obj(rt, p)
        {
            crate::heap::bump_global_fn_epoch();
        }
        prev
    });
    if let Some(o) = old {
        dec_ref(o);
    }
}

/// Deletes `name` from the active globals frame (or `__main__` `rt.globals`).
pub fn del_global_name(name: &str) {
    if let Some(frame) = current_globals_frame() {
        let removed = del_in_namespace(frame, name);
        if !removed {
            with_rt_mut(|rt| {
                rt.raise_msg("NameError", format!("name '{name}' is not defined"));
            });
        }
        return;
    }
    let old = with_rt_mut(|rt| {
        let removed = rt.globals.remove(name);
        if removed.is_none() {
            rt.raise_msg("NameError", format!("name '{name}' is not defined"));
        } else {
            crate::heap::bump_epoch();
            if let Some(p) = removed
                && is_callable_obj(rt, p)
            {
                crate::heap::bump_global_fn_epoch();
            }
        }
        removed
    });
    if let Some(o) = old {
        dec_ref(o);
    }
}

/// Returns a live mutable view of the active `globals()` namespace so `globals()["f"] = patched`
/// mutates live module globals and bumps the PEP 509 epoch watchpoint.
pub fn live_globals_view() -> PyVal {
    if let Some(frame) = current_globals_frame() {
        let is_dict = frame.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Dict(_))).unwrap_or(false)
        });
        if is_dict {
            return frame;
        }
    }
    let mk = |name: &str, f: NativeCallback| {
        let v = crate::heap::alloc(PyObject::NativeFn {
            name: name.to_owned(),
            func: crate::heap::NativeFnWrapper(f),
        });
        inc_ref(v);
        v
    };
    let target_frame = current_globals_frame();
    let getitem = mk(
        "__getitem__",
        Arc::new(move |args, _| {
            let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let found = if let Some(fr) = target_frame {
                lookup_in_namespace(fr, &key)
            } else {
                with_rt(|rt| rt.globals.get(&key).copied())
            };
            found.unwrap_or_else(|| crate::heap::raise_msg("KeyError", format!("'{key}'")))
        }),
    );
    let setitem = mk(
        "__setitem__",
        Arc::new(move |args, _| {
            if args.len() >= 2 {
                let key = fmt::py_str(args[0]);
                if let Some(fr) = target_frame {
                    store_in_namespace(fr, &key, args[1]);
                } else {
                    store_global_name(&key, args[1]);
                }
            }
            PyVal::NONE
        }),
    );
    let delitem = mk(
        "__delitem__",
        Arc::new(move |args, _| {
            if let Some(&k) = args.first() {
                let key = fmt::py_str(k);
                let ok = if let Some(fr) = target_frame {
                    del_in_namespace(fr, &key)
                } else {
                    let prev = with_rt_mut(|rt| {
                        let r = rt.globals.remove(&key);
                        if let Some(p) = r
                            && is_callable_obj(rt, p)
                        {
                            crate::heap::bump_global_fn_epoch();
                        }
                        r
                    });
                    if let Some(o) = prev {
                        dec_ref(o);
                        true
                    } else {
                        false
                    }
                };
                if !ok {
                    return crate::heap::raise_msg("KeyError", format!("'{key}'"));
                }
            }
            PyVal::NONE
        }),
    );
    let contains = mk(
        "__contains__",
        Arc::new(move |args, _| {
            let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let has = if let Some(fr) = target_frame {
                lookup_in_namespace(fr, &key).is_some()
            } else {
                with_rt(|rt| rt.globals.contains_key(&key))
            };
            PyVal::from_bool(has)
        }),
    );
    let get_fn = mk(
        "get",
        Arc::new(move |args, _| {
            let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let default = args.get(1).copied().unwrap_or(PyVal::NONE);
            let found = if let Some(fr) = target_frame {
                lookup_in_namespace(fr, &key)
            } else {
                with_rt(|rt| rt.globals.get(&key).copied())
            };
            found.unwrap_or(default)
        }),
    );
    crate::heap::alloc(PyObject::NativeObj {
        type_name: "GlobalsDict".to_owned(),
        attrs: vec![
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("__delitem__".to_owned(), delitem),
            ("__contains__".to_owned(), contains),
            ("get".to_owned(), get_fn),
        ],
        payload: crate::heap::NativePayload(Arc::new(target_frame)),
    })
}

/// Returns a Python `dict` representing the active `globals()` namespace.
pub fn current_globals_dict() -> PyVal {
    if let Some(frame) = current_globals_frame() {
        let is_dict = frame.as_obj().is_some_and(|id| {
            crate::arena::with_obj(id, |o| matches!(o, PyObject::Dict(_))).unwrap_or(false)
        });
        if is_dict {
            return frame;
        }
        // Snapshot Module attrs into a dict.
        let attrs = frame
            .as_obj()
            .and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Module { attrs, .. } => Some(attrs.to_vec()),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or_default();
        return crate::heap::make_str_dict(&attrs);
    }
    with_rt(|rt| {
        let entries: Vec<(String, PyVal)> =
            rt.globals.iter().map(|(k, &v)| (k.clone(), v)).collect();
        rt.make_str_dict(&entries)
    })
}

/// Copies all string keys from `src_dict` back into `__main__` globals (used by `exec(code)` without explicit globals).
pub fn sync_dict_into_main_globals(src_dict: PyVal) {
    let pairs = src_dict
        .as_obj()
        .and_then(|id| {
            (crate::arena::with_obj(id, |__o| match __o {
                PyObject::Dict(d) => Some(d.pairs_vec()),
                _ => None,
            }))
            .flatten()
        })
        .unwrap_or_default();
    for (k, v) in pairs {
        let kname = fmt::py_str(k);
        store_global_name(&kname, v);
    }
}

struct LiveModuleRef(PyVal);

impl Drop for LiveModuleRef {
    fn drop(&mut self) {
        dec_ref(self.0);
    }
}

/// Unwraps a live `ModuleDict` proxy back to its backing `PyObject::Module`.
pub fn unwrap_module_dict(v: PyVal) -> Option<PyVal> {
    let id = v.as_obj()?;
    crate::arena::with_obj(id, |o| match o {
        PyObject::NativeObj {
            type_name, payload, ..
        } if type_name == "ModuleDict" => payload.0.downcast_ref::<LiveModuleRef>().map(|r| r.0),
        _ => None,
    })
    .flatten()
}

/// Returns a live mutable dict-like view over a `PyObject::Module`'s attribute table so
/// `exec(src, mod.__dict__)` and `mod.__dict__['k'] = v` directly mutate the module.
pub fn live_module_dict_view(mod_val: PyVal) -> PyVal {
    inc_ref(mod_val);
    let mod_ref = Arc::new(LiveModuleRef(mod_val));
    let mk = |name: &str, f: NativeCallback| {
        let v = crate::heap::alloc(PyObject::NativeFn {
            name: name.to_owned(),
            func: crate::heap::NativeFnWrapper(f),
        });
        inc_ref(v);
        v
    };
    let snap = |m: PyVal| -> Vec<(String, PyVal)> {
        m.as_obj()
            .and_then(|id| {
                crate::arena::with_obj(id, |o| match o {
                    PyObject::Module { attrs, .. } => Some(attrs.to_vec()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default()
    };

    let r1 = Arc::clone(&mod_ref);
    let getitem = mk(
        "__getitem__",
        Arc::new(move |args, _| {
            let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            lookup_in_namespace(r1.0, &key)
                .unwrap_or_else(|| crate::heap::raise_msg("KeyError", format!("'{key}'")))
        }),
    );
    let r2 = Arc::clone(&mod_ref);
    let setitem = mk(
        "__setitem__",
        Arc::new(move |args, _| {
            if args.len() >= 2 {
                let key = fmt::py_str(args[0]);
                store_in_namespace(r2.0, &key, args[1]);
            }
            PyVal::NONE
        }),
    );
    let r3 = Arc::clone(&mod_ref);
    let delitem = mk(
        "__delitem__",
        Arc::new(move |args, _| {
            if let Some(&k) = args.first() {
                let key = fmt::py_str(k);
                if !del_in_namespace(r3.0, &key) {
                    return crate::heap::raise_msg("KeyError", format!("'{key}'"));
                }
            }
            PyVal::NONE
        }),
    );
    let r4 = Arc::clone(&mod_ref);
    let contains = mk(
        "__contains__",
        Arc::new(move |args, _| {
            let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            PyVal::from_bool(lookup_in_namespace(r4.0, &key).is_some())
        }),
    );
    let r5 = Arc::clone(&mod_ref);
    let len_fn = mk(
        "__len__",
        Arc::new(move |_, _| crate::heap::make_int(snap(r5.0).len() as i64)),
    );
    let r6 = Arc::clone(&mod_ref);
    let iter_fn = mk(
        "__iter__",
        Arc::new(move |_, _| {
            let ks: Vec<PyVal> = snap(r6.0)
                .into_iter()
                .map(|(k, _)| crate::heap::make_str(k))
                .collect();
            ops::py_get_iter(crate::heap::make_list(ks))
        }),
    );
    let r7 = Arc::clone(&mod_ref);
    let get_fn = mk(
        "get",
        Arc::new(move |args, _| {
            let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let default = args.get(1).copied().unwrap_or(PyVal::NONE);
            lookup_in_namespace(r7.0, &key).unwrap_or(default)
        }),
    );
    let r8 = Arc::clone(&mod_ref);
    let keys_fn = mk(
        "keys",
        Arc::new(move |_, _| {
            let ks: Vec<PyVal> = snap(r8.0)
                .into_iter()
                .map(|(k, _)| crate::heap::make_str(k))
                .collect();
            crate::heap::make_list(ks)
        }),
    );
    let r9 = Arc::clone(&mod_ref);
    let values_fn = mk(
        "values",
        Arc::new(move |_, _| {
            let vs: Vec<PyVal> = snap(r9.0).into_iter().map(|(_, v)| v).collect();
            crate::heap::make_list(vs)
        }),
    );
    let r10 = Arc::clone(&mod_ref);
    let items_fn = mk(
        "items",
        Arc::new(move |_, _| {
            let ps: Vec<PyVal> = snap(r10.0)
                .into_iter()
                .map(|(k, v)| {
                    crate::heap::alloc(PyObject::Tuple(vec![crate::heap::make_str(k), v]))
                })
                .collect();
            crate::heap::make_list(ps)
        }),
    );
    let r11 = Arc::clone(&mod_ref);
    let update_fn = mk(
        "update",
        Arc::new(move |args, kw| {
            if let Some(&src) = args.first() {
                if let Some(m2) = unwrap_module_dict(src) {
                    for (k, v) in snap(m2) {
                        store_in_namespace(r11.0, &k, v);
                    }
                } else if let Some(pairs) = src.as_obj().and_then(|id| {
                    crate::arena::with_obj(id, |o| match o {
                        PyObject::Dict(d) => Some(d.pairs_vec()),
                        _ => None,
                    })
                    .flatten()
                }) {
                    for (k, v) in pairs {
                        store_in_namespace(r11.0, &fmt::py_str(k), v);
                    }
                } else {
                    for item in ops::collect_iterable(src) {
                        let kv = ops::collect_iterable(item);
                        if kv.len() == 2 {
                            store_in_namespace(r11.0, &fmt::py_str(kv[0]), kv[1]);
                        }
                    }
                }
            }
            for (k, v) in kw {
                store_in_namespace(r11.0, k, *v);
            }
            PyVal::NONE
        }),
    );
    let r12 = Arc::clone(&mod_ref);
    let pop_fn = mk(
        "pop",
        Arc::new(move |args, _| {
            let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            if let Some(val) = lookup_in_namespace(r12.0, &key) {
                inc_ref(val);
                let _ = del_in_namespace(r12.0, &key);
                return val;
            }
            if let Some(&default) = args.get(1) {
                return default;
            }
            crate::heap::raise_msg("KeyError", format!("'{key}'"))
        }),
    );
    let r13 = Arc::clone(&mod_ref);
    let setdefault_fn = mk(
        "setdefault",
        Arc::new(move |args, _| {
            let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let default = args.get(1).copied().unwrap_or(PyVal::NONE);
            if let Some(v) = lookup_in_namespace(r13.0, &key) {
                return v;
            }
            store_in_namespace(r13.0, &key, default);
            default
        }),
    );
    let r14 = Arc::clone(&mod_ref);
    let copy_fn = mk(
        "copy",
        Arc::new(move |_, _| crate::heap::make_str_dict(&snap(r14.0))),
    );
    let r15 = Arc::clone(&mod_ref);
    let repr_fn = mk(
        "__repr__",
        Arc::new(move |_, _| {
            let d = crate::heap::make_str_dict(&snap(r15.0));
            crate::heap::make_str(fmt::py_repr(d))
        }),
    );

    crate::heap::alloc(PyObject::NativeObj {
        type_name: "ModuleDict".to_owned(),
        attrs: vec![
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("__delitem__".to_owned(), delitem),
            ("__contains__".to_owned(), contains),
            ("__len__".to_owned(), len_fn),
            ("__iter__".to_owned(), iter_fn),
            ("get".to_owned(), get_fn),
            ("keys".to_owned(), keys_fn),
            ("values".to_owned(), values_fn),
            ("items".to_owned(), items_fn),
            ("update".to_owned(), update_fn),
            ("pop".to_owned(), pop_fn),
            ("setdefault".to_owned(), setdefault_fn),
            ("copy".to_owned(), copy_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
        payload: crate::heap::NativePayload(mod_ref),
    })
}
