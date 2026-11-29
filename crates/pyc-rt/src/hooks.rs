//! Phase 9 Runtime Hook Registry, Multi-Module Globals Stack, and `importlib`-faithful Import Resolver.
//!
//! Decouples `pyc-rt` cleanly from `pyc-stdlib`, `pyc-jit`, and Phase 10/11 C-API bridges while
//! keeping the entire workspace dependency graph acyclic and pure-safe.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use crate::builtins;
use crate::fmt;
use crate::heap::{
    PyObject, dec_ref, inc_ref, with_rt, with_rt_mut, with_thread, with_thread_mut,
};
use crate::ops;
use crate::val::PyVal;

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
    pub readonly: bool,
    pub bytes_copy: Vec<u8>,
}

/// Hook acquiring a Buffer Protocol view from a `ForeignPyObj` or native buffer exporter.
pub type BufferAcquireHook = fn(obj: PyVal) -> Option<PyBufferView>;

/// Hook constructing a Python `memoryview(obj)`.
pub type MemoryViewHook = fn(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal;

static STDLIB_IMPORT_HOOK: OnceLock<ModuleLoaderHook> = OnceLock::new();
static JIT_EVAL_HOOK: OnceLock<EvalHook> = OnceLock::new();
static JIT_IMPORT_HOOK: OnceLock<ModuleLoaderHook> = OnceLock::new();
static NATIVE_CAPI_IMPORT_HOOK: OnceLock<ModuleLoaderHook> = OnceLock::new();
static EXT_IMPORT_HOOK: OnceLock<ModuleLoaderHook> = OnceLock::new();
static OPEN_HOOK: OnceLock<OpenHook> = OnceLock::new();
static NATIVE_BUFFER_HOOK: OnceLock<BufferAcquireHook> = OnceLock::new();
static BUFFER_HOOK: OnceLock<BufferAcquireHook> = OnceLock::new();
static MEMORYVIEW_HOOK: OnceLock<MemoryViewHook> = OnceLock::new();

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
    if let Some(local) = with_rt(|rt| {
        obj.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Bytes(b)) => Some(LocalBuf::Bytes(b.clone())),
            Some(PyObject::NativeObj {
                type_name, payload, ..
            }) if type_name == "memoryview" => payload
                .0
                .downcast_ref::<PyBufferView>()
                .cloned()
                .map(LocalBuf::MemView),
            _ => None,
        })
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
    with_rt_mut(|rt| rt.raise_msg("RuntimeError", "memoryview() requires C-API buffer runtime"))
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
    with_rt_mut(|rt| rt.raise_msg("RuntimeError", "open() requires pyc-stdlib runtime linkage"))
}

/// Invokes the registered `pyc-jit` `eval()` / `exec()` hook.
pub fn call_eval_hook(source: &str, mode: EvalMode, globals: PyVal, locals: PyVal) -> PyVal {
    if let Some(hook) = JIT_EVAL_HOOK.get() {
        return hook(source, mode, globals, locals);
    }
    with_rt_mut(|rt| {
        rt.raise_msg(
            "RuntimeError",
            "eval()/exec() requires pyc-jit runtime linkage",
        )
    })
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
    inc_ref(g);
    with_thread_mut(|ts| ts.globals_stack.push(Some(g)));
}

/// Pushes an optional globals namespace (`None` = `__main__`, `Some(ns)` = module/dict).
#[inline]
pub fn push_globals_frame_opt(g: Option<PyVal>) {
    if let Some(v) = g {
        inc_ref(v);
    }
    with_thread_mut(|ts| ts.globals_stack.push(g));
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
        && let Some(cls) = with_thread(|ts| {
            ts.call_stack
                .iter()
                .rev()
                .find_map(|&(def_cls, _)| def_cls)
        })
    {
        return cls;
    }

    if let Some(frame) = current_globals_frame() {
        let found = lookup_in_namespace(frame, name);
        if let Some(v) = found {
            return v;
        }
        // Check custom `__builtins__` override inside dict if any, else `rt.builtins`.
        return with_rt_mut(|rt| {
            if let Some(&v) = rt.builtins.get(name) {
                return v;
            }
            rt.raise_msg("NameError", format!("name '{name}' is not defined"))
        });
    }

    with_rt_mut(|rt| {
        if let Some(&v) = rt.globals.get(name) {
            return v;
        }
        if let Some(&v) = rt.builtins.get(name) {
            return v;
        }
        rt.raise_msg("NameError", format!("name '{name}' is not defined"))
    })
}

fn is_callable_obj(rt: &crate::heap::RuntimeState, v: PyVal) -> bool {
    v.as_obj().is_some_and(|id| {
        matches!(
            rt.get(id),
            Some(
                PyObject::Func(_)
                    | PyObject::NativeFn { .. }
                    | PyObject::BuiltinFn(_)
                    | PyObject::BoundMethod { .. }
                    | PyObject::Class(_)
            )
        )
    })
}

/// Stores `name = val` into the active globals frame (or `__main__` `rt.globals`).
pub fn store_global_name(name: &str, val: PyVal) {
    if let Some(frame) = current_globals_frame() {
        store_in_namespace(frame, name, val);
        return;
    }
    let old = with_rt_mut(|rt| {
        rt.inc_ref_val(val);
        rt.epoch = rt.epoch.wrapping_add(1);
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
            rt.epoch = rt.epoch.wrapping_add(1);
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
        let is_dict = with_rt(|rt| {
            frame
                .as_obj()
                .is_some_and(|id| matches!(rt.get(id), Some(PyObject::Dict(_))))
        });
        if is_dict {
            return frame;
        }
    }
    let mk = |name: &str, f: NativeCallback| {
        let v = with_rt_mut(|rt| {
            rt.alloc(PyObject::NativeFn {
                name: name.to_owned(),
                func: crate::heap::NativeFnWrapper(f),
            })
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
            found.unwrap_or_else(|| with_rt_mut(|rt| rt.raise_msg("KeyError", format!("'{key}'"))))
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
                    return with_rt_mut(|rt| rt.raise_msg("KeyError", format!("'{key}'")));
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
    with_rt_mut(|rt| {
        rt.alloc(PyObject::NativeObj {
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
    })
}

/// Returns a Python `dict` representing the active `globals()` namespace.
pub fn current_globals_dict() -> PyVal {
    if let Some(frame) = current_globals_frame() {
        let is_dict = with_rt(|rt| {
            frame
                .as_obj()
                .is_some_and(|id| matches!(rt.get(id), Some(PyObject::Dict(_))))
        });
        if is_dict {
            return frame;
        }
        // Snapshot Module attrs into a dict.
        let attrs = with_rt(|rt| {
            frame
                .as_obj()
                .and_then(|id| match rt.get(id) {
                    Some(PyObject::Module { attrs, .. }) => Some(attrs.clone()),
                    _ => None,
                })
                .unwrap_or_default()
        });
        return with_rt_mut(|rt| {
            let pairs: Vec<(PyVal, PyVal)> = attrs
                .into_iter()
                .map(|(k, v)| (rt.make_str(k), v))
                .collect();
            rt.alloc(PyObject::Dict(pairs))
        });
    }
    with_rt_mut(|rt| {
        let pairs: Vec<(PyVal, PyVal)> = rt
            .globals
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|(k, v)| (rt.make_str(k), v))
            .collect();
        rt.alloc(PyObject::Dict(pairs))
    })
}

/// Copies all string keys from `src_dict` back into `__main__` globals (used by `exec(code)` without explicit globals).
pub fn sync_dict_into_main_globals(src_dict: PyVal) {
    let pairs = with_rt(|rt| {
        src_dict
            .as_obj()
            .and_then(|id| match rt.get(id) {
                Some(PyObject::Dict(p)) => Some(p.clone()),
                _ => None,
            })
            .unwrap_or_default()
    });
    for (k, v) in pairs {
        let kname = fmt::py_str(k);
        store_global_name(&kname, v);
    }
}

fn lookup_in_namespace(ns: PyVal, name: &str) -> Option<PyVal> {
    let is_gview = with_rt(|rt| {
        ns.as_obj().is_some_and(|id| {
            matches!(rt.get(id), Some(PyObject::NativeObj { type_name, .. }) if type_name == "GlobalsDict")
        })
    });
    if is_gview {
        return with_rt(|rt| rt.globals.get(name).copied());
    }
    with_rt(|rt| {
        let id = ns.as_obj()?;
        match rt.get(id) {
            Some(PyObject::Module { attrs, .. }) => {
                attrs.iter().find(|(k, _)| k == name).map(|(_, v)| *v)
            }
            Some(PyObject::Dict(pairs)) => {
                for &(k, v) in pairs {
                    if let Some(kid) = k.as_obj()
                        && let Some(PyObject::Str(ks)) = rt.get(kid)
                        && ks == name
                    {
                        return Some(v);
                    }
                }
                None
            }
            _ => None,
        }
    })
}

fn store_in_namespace(ns: PyVal, name: &str, val: PyVal) {
    let (is_dict, is_gview) = with_rt(|rt| {
        ns.as_obj().map_or((false, false), |id| match rt.get(id) {
            Some(PyObject::Dict(_)) => (true, false),
            Some(PyObject::NativeObj { type_name, .. }) if type_name == "GlobalsDict" => {
                (false, true)
            }
            _ => (false, false),
        })
    });
    if is_gview {
        store_global_name(name, val);
        return;
    }
    if is_dict {
        let k = with_rt_mut(|rt| rt.make_str(name));
        ops::py_dict_set(ns, k, val);
        crate::heap::bump_global_fn_epoch();
        return;
    }
    let old = with_rt_mut(|rt| {
        rt.inc_ref_val(val);
        rt.epoch = rt.epoch.wrapping_add(1);
        let prev = if let Some(id) = ns.as_obj()
            && let Some(PyObject::Module { attrs, .. }) = rt.get_mut(id)
        {
            if let Some((_, slot)) = attrs.iter_mut().find(|(k, _)| k == name) {
                Some(std::mem::replace(slot, val))
            } else {
                attrs.push((name.to_owned(), val));
                None
            }
        } else {
            None
        };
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

fn del_in_namespace(ns: PyVal, name: &str) -> bool {
    let old = with_rt_mut(|rt| {
        let id = ns.as_obj()?;
        enum DelTarget {
            Module(usize),
            Dict(usize),
            None,
        }
        let target = match rt.get(id) {
            Some(PyObject::Module { attrs, .. }) => attrs
                .iter()
                .position(|(k, _)| k == name)
                .map_or(DelTarget::None, DelTarget::Module),
            Some(PyObject::Dict(pairs)) => {
                let mut found = None;
                for (i, &(k, _)) in pairs.iter().enumerate() {
                    if let Some(kid) = k.as_obj()
                        && let Some(PyObject::Str(ks)) = rt.get(kid)
                        && ks == name
                    {
                        found = Some(i);
                        break;
                    }
                }
                found.map_or(DelTarget::None, DelTarget::Dict)
            }
            _ => DelTarget::None,
        };
        let removed = match target {
            DelTarget::Module(pos) => match rt.get_mut(id) {
                Some(PyObject::Module { attrs, .. }) => Some(attrs.remove(pos).1),
                _ => None,
            },
            DelTarget::Dict(pos) => match rt.get_mut(id) {
                Some(PyObject::Dict(pairs)) => Some(pairs.remove(pos).1),
                _ => None,
            },
            DelTarget::None => None,
        };
        if removed.is_some() {
            rt.epoch = rt.epoch.wrapping_add(1);
        }
        removed
    });
    if let Some(o) = old {
        dec_ref(o);
        true
    } else {
        false
    }
}

// =========================================================================
// Full `importlib`-Faithful Import Resolver
// =========================================================================

/// Resolves relative imports (leading dots), dotted packages, circular `sys.modules` caching,
/// AOT-linked modules, built-ins, `pyc-stdlib`, `pyc-jit` `.py` modules, and C extensions.
pub fn import_module_full(spec: &str) -> PyVal {
    let abs_name = match resolve_relative_name(spec) {
        Ok(n) => n,
        Err(msg) => return with_rt_mut(|rt| rt.raise_msg("ImportError", msg)),
    };

    // For dotted names (`pkg.sub.leaf`), import parent packages recursively first and attach child attribute!
    if let Some((parent_name, child_attr)) = abs_name.rsplit_once('.') {
        let parent_mod = import_module_full(parent_name);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let child_mod = import_single_absolute(&abs_name);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        // Bind `parent_mod.<child_attr> = child_mod` if not already set.
        if lookup_in_namespace(parent_mod, child_attr).is_none() {
            store_in_namespace(parent_mod, child_attr, child_mod);
        }
        return child_mod;
    }

    import_single_absolute(&abs_name)
}

fn resolve_relative_name(spec: &str) -> Result<String, String> {
    let dots = spec.bytes().take_while(|&b| b == b'.').count();
    if dots == 0 {
        return Ok(spec.to_owned());
    }
    let tail = &spec[dots..];
    let pkg = current_package_name();
    if pkg.is_empty() {
        return Err("attempted relative import with no known parent package".to_owned());
    }
    let parts: Vec<&str> = pkg.split('.').collect();
    let up = dots - 1;
    if up > parts.len() {
        return Err("attempted relative import beyond top-level package".to_owned());
    }
    let base_parts = &parts[..parts.len() - up];
    if base_parts.is_empty() {
        if tail.is_empty() {
            return Err("attempted relative import beyond top-level package".to_owned());
        }
        return Ok(tail.to_owned());
    }
    let base = base_parts.join(".");
    if tail.is_empty() {
        Ok(base)
    } else {
        Ok(format!("{base}.{tail}"))
    }
}

fn current_package_name() -> String {
    if let Some(frame) = current_globals_frame()
        && let Some(pkg_val) = lookup_in_namespace(frame, "__package__")
        && !pkg_val.is_none()
    {
        return fmt::py_str(pkg_val);
    }
    with_rt(|rt| {
        rt.globals
            .get("__package__")
            .copied()
            .filter(|v| !v.is_none())
            .and_then(|v| {
                v.as_obj().and_then(|id| match rt.get(id) {
                    Some(PyObject::Str(s)) => Some(s.clone()),
                    _ => None,
                })
            })
            .unwrap_or_default()
    })
}

fn import_single_absolute(name: &str) -> PyVal {
    // 1. `sys.modules` cache hit (also breaks circular imports cleanly!).
    if let Some(cached) = with_rt(|rt| rt.modules.get(name).copied()) {
        return cached;
    }

    // 2. Registered AOT-compiled module linked into the binary.
    if let Some(rec) = with_rt(|rt| rt.aot_modules.get(name).cloned()) {
        let mod_val = with_rt_mut(|rt| {
            let n_str = rt.make_str(rec.name.clone());
            let f_str = rt.make_str(rec.file.clone());
            let p_str = rt.make_str(rec.package.clone());
            let mut attrs = vec![
                ("__name__".to_owned(), n_str),
                ("__file__".to_owned(), f_str),
                ("__package__".to_owned(), p_str),
            ];
            if rec.file.ends_with("__init__.py") {
                let dir_str = std::path::Path::new(&rec.file)
                    .parent()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let dir_val = rt.make_str(dir_str);
                let path_list = rt.make_list(vec![dir_val]);
                attrs.push(("__path__".to_owned(), path_list));
            }
            let m = rt.alloc(PyObject::Module {
                name: rec.name.clone(),
                attrs,
            });
            rt.inc_ref_val(m);
            rt.modules.insert(rec.name.clone(), m);
            m
        });

        push_globals_frame(mod_val);
        let _ = (rec.entry)();
        pop_globals_frame();

        if ops::has_exc() {
            let removed = with_rt_mut(|rt| rt.modules.remove(name));
            if let Some(r) = removed {
                dec_ref(r);
            }
            return PyVal::NONE;
        }
        return mod_val;
    }

    // 3. `pyc-stdlib` native Rust modules (allows overriding/extending built-ins like `sys`, `functools`, `time`!).
    if let Some(hook) = STDLIB_IMPORT_HOOK.get()
        && let Some(m) = hook(name)
    {
        if !ops::has_exc() {
            with_rt_mut(|rt| {
                if !rt.modules.contains_key(name) {
                    rt.inc_ref_val(m);
                    rt.modules.insert(name.to_owned(), m);
                }
            });
        }
        return m;
    }

    // 4. Built-in core modules inside `pyc-rt` (`math`, `sys`, `time`, `gc`, `weakref`, `threading`, `_thread`, `queue`, `asyncio`, `contextvars`).
    if let Some(m) = builtins::try_import_core_module(name) {
        return m;
    }

    // 5. `pyc-jit` filesystem `.py` module loader (`sys.path`, `PYTHONPATH`, `/usr/lib/python3.14`).
    if let Some(hook) = JIT_IMPORT_HOOK.get()
        && let Some(m) = hook(name)
    {
        return m;
    }

    // 6. Phase 11 clean-room native C-API / HPy / `abi3` `.so` extension loader (zero libpython!).
    if let Some(hook) = NATIVE_CAPI_IMPORT_HOOK.get()
        && let Some(m) = hook(name)
    {
        if !ops::has_exc() {
            with_rt_mut(|rt| {
                if !rt.modules.contains_key(name) {
                    rt.inc_ref_val(m);
                    rt.modules.insert(name.to_owned(), m);
                }
            });
        }
        return m;
    }

    // 7. Phase 10 Tier-1 CPython 3.14 C-API `.so` bridge loader.
    if let Some(hook) = EXT_IMPORT_HOOK.get()
        && let Some(m) = hook(name)
    {
        if !ops::has_exc() {
            with_rt_mut(|rt| {
                if !rt.modules.contains_key(name) {
                    rt.inc_ref_val(m);
                    rt.modules.insert(name.to_owned(), m);
                }
            });
        }
        return m;
    }

    with_rt_mut(|rt| rt.raise_msg("ModuleNotFoundError", format!("No module named '{name}'")))
}

/// Implements `from <mod_val> import <attr>` — checks attribute first, then tries submodule `<mod_name>.<attr>`!
pub fn import_from_attr(mod_val: PyVal, attr: &str) -> PyVal {
    if let Some(v) = lookup_in_namespace(mod_val, attr) {
        return v;
    }
    let mod_name = with_rt(|rt| {
        mod_val.as_obj().and_then(|id| match rt.get(id) {
            Some(PyObject::Module { name, .. }) => Some(name.clone()),
            _ => None,
        })
    });
    if let Some(mname) = mod_name {
        let sub_name = format!("{mname}.{attr}");
        let sub_mod = import_module_full(&sub_name);
        if !ops::has_exc() {
            store_in_namespace(mod_val, attr, sub_mod);
            return sub_mod;
        }
        ops::clear_exc();
        return with_rt_mut(|rt| {
            rt.raise_msg(
                "ImportError",
                format!("cannot import name '{attr}' from '{mname}'"),
            )
        });
    }
    ops::py_getattr(mod_val, attr)
}

/// Implements `from <mod_val> import *` respecting `__all__` when defined.
pub fn import_star(mod_val: PyVal) {
    if let Some(all_val) = lookup_in_namespace(mod_val, "__all__") {
        let names = ops::collect_iterable(all_val);
        if ops::has_exc() {
            return;
        }
        for name_v in names {
            let name = fmt::py_str(name_v);
            let v = import_from_attr(mod_val, &name);
            if ops::has_exc() {
                return;
            }
            store_global_name(&name, v);
        }
        return;
    }

    let entries = with_rt(|rt| {
        mod_val
            .as_obj()
            .and_then(|id| match rt.get(id) {
                Some(PyObject::Module { attrs, .. }) => Some(attrs.clone()),
                _ => None,
            })
            .unwrap_or_default()
    });
    for (k, v) in entries {
        if !k.starts_with('_') {
            store_global_name(&k, v);
        }
    }
}
