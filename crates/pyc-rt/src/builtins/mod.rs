//! Python built-in functions, built-in types, exception hierarchy, container methods,
//! and built-in standard library modules (`math`, `sys`, `time`, `functools`).

use std::cmp::Ordering;
use std::io::Write;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use num_bigint::BigInt;
use num_traits::{Num, Signed, Zero};

use crate::coro;
use crate::dict_storage::{self, DictViewKind, OrderedAttrMap, PyDict, PySet};
use crate::fmt;
use crate::gc;
use crate::heap::{
    BuiltinId, BuiltinMethodKind, BuiltinType, NativeFnWrapper, NativePayload, PyClass, PyIter,
    PyObject, current_tid, dec_ref, dec_ref_many, has_active_temp_frame, push_temp_root, with_rt,
    with_rt_mut,
};
use crate::object_model;
use crate::ops;
use crate::threading;
use crate::val::PyVal;

mod call_core;
mod call_math_sys;
mod call_types;
mod core_mods;
mod methods_bytes_other;
mod methods_containers;
mod methods_str;

pub use core_mods::try_import_core_module;

/// Initializes all built-in functions, type classes, and exception hierarchy in [`RuntimeState`].
pub fn init_builtins() {
    with_rt_mut(|rt| {
        if rt.initialized {
            return;
        }

        // 1. Built-in type classes (allocated while `initialized == false`, making them immortal).
        let obj_new = rt.alloc(PyObject::BuiltinFn(BuiltinId::ObjectNew));
        let obj_setattr = rt.alloc(PyObject::BuiltinFn(BuiltinId::ObjectSetAttr));
        let obj_cls = rt.alloc(PyObject::Class(PyClass {
            name: "object".to_owned(),
            qualname: "object".to_owned(),
            doc: None,
            bases: Vec::new(),
            mro: Vec::new(),
            metaclass: PyVal::NONE,
            slots: None,
            has_dict: false,
            attrs: OrderedAttrMap::from_vec(vec![
                ("__new__".to_owned(), obj_new),
                ("__setattr__".to_owned(), obj_setattr),
            ]),
            builtin_type: Some(BuiltinType::Object),
            is_exception: false,
        }));
        if let Some(oid) = obj_cls.as_obj() {
            let _ = crate::arena::with_obj_mut(oid, |o| {
                if let PyObject::Class(c) = o {
                    c.mro = vec![obj_cls];
                }
            });
        }
        rt.type_classes.insert(BuiltinType::Object, obj_cls);
        rt.builtins.insert("object".to_owned(), obj_cls);

        let type_new = rt.alloc(PyObject::BuiltinFn(BuiltinId::TypeNew));
        let type_call = rt.alloc(PyObject::BuiltinFn(BuiltinId::TypeCall));
        let type_cls = rt.alloc(PyObject::Class(PyClass {
            name: "type".to_owned(),
            qualname: "type".to_owned(),
            doc: None,
            bases: vec![obj_cls],
            mro: Vec::new(),
            metaclass: PyVal::NONE,
            slots: None,
            has_dict: false,
            attrs: OrderedAttrMap::from_vec(vec![
                ("__new__".to_owned(), type_new),
                ("__call__".to_owned(), type_call),
            ]),
            builtin_type: Some(BuiltinType::Type),
            is_exception: false,
        }));
        if let Some(tid) = type_cls.as_obj() {
            let _ = crate::arena::with_obj_mut(tid, |o| {
                if let PyObject::Class(c) = o {
                    c.mro = vec![type_cls, obj_cls];
                    c.metaclass = type_cls;
                }
            });
        }
        if let Some(oid) = obj_cls.as_obj() {
            let _ = crate::arena::with_obj_mut(oid, |o| {
                if let PyObject::Class(c) = o {
                    c.metaclass = type_cls;
                }
            });
        }
        rt.type_classes.insert(BuiltinType::Type, type_cls);
        rt.builtins.insert("type".to_owned(), type_cls);

        let mut reg_type = |name: &str, bt: BuiltinType, base: PyVal| -> PyVal {
            let mut mro = Vec::new();
            let base_mro = rt.class_mro(base);
            let cls = rt.alloc(PyObject::Class(PyClass {
                name: name.to_owned(),
                qualname: name.to_owned(),
                doc: None,
                bases: vec![base],
                mro: Vec::new(),
                metaclass: type_cls,
                slots: None,
                has_dict: false,
                attrs: OrderedAttrMap::new(),
                builtin_type: Some(bt),
                is_exception: false,
            }));
            mro.push(cls);
            mro.extend(base_mro);
            if let Some(cid) = cls.as_obj() {
                let _ = crate::arena::with_obj_mut(cid, |o| {
                    if let PyObject::Class(c) = o {
                        c.mro = mro;
                    }
                });
            }
            rt.type_classes.insert(bt, cls);
            rt.builtins.insert(name.to_owned(), cls);
            cls
        };

        let int_cls = reg_type("int", BuiltinType::Int, obj_cls);
        let _ = reg_type("bool", BuiltinType::Bool, int_cls);
        let _ = reg_type("float", BuiltinType::Float, obj_cls);
        let _ = reg_type("complex", BuiltinType::Complex, obj_cls);
        let str_cls = reg_type("str", BuiltinType::Str, obj_cls);
        let bytes_cls = reg_type("bytes", BuiltinType::Bytes, obj_cls);
        let _ = reg_type("list", BuiltinType::List, obj_cls);
        let _ = reg_type("tuple", BuiltinType::Tuple, obj_cls);
        let dict_cls = reg_type("dict", BuiltinType::Dict, obj_cls);
        let _ = reg_type("set", BuiltinType::Set, obj_cls);
        let _ = reg_type("range", BuiltinType::Range, obj_cls);
        let _ = reg_type("slice", BuiltinType::Slice, obj_cls);
        let _ = reg_type("property", BuiltinType::Property, obj_cls);
        let _ = reg_type("classmethod", BuiltinType::ClassMethod, obj_cls);
        let _ = reg_type("staticmethod", BuiltinType::StaticMethod, obj_cls);
        let _ = reg_type("super", BuiltinType::Super, obj_cls);

        let fromkeys_fn = rt.alloc(PyObject::NativeFn {
            name: "fromkeys".to_owned(),
            func: NativeFnWrapper(Arc::new(|args, _| {
                // ClassMethod passes `(cls, iterable[, value])`.
                let Some(&iterable) = args.get(1) else {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "fromkeys expected at least 1 argument",
                    );
                };
                let value = args.get(2).copied().unwrap_or(PyVal::NONE);
                let keys = ops::collect_iterable(iterable);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                let d = crate::heap::alloc(PyObject::Dict(PyDict::with_capacity(keys.len())));
                if let Some(did) = d.as_obj() {
                    for k in keys {
                        if dict_storage::dict_set(did, k, value).is_err() {
                            return PyVal::NONE;
                        }
                    }
                }
                d
            })),
        });
        let fromkeys_cm = rt.alloc(PyObject::ClassMethod(fromkeys_fn));
        if let Some(dcid) = dict_cls.as_obj() {
            let _ = crate::arena::with_obj_mut(dcid, |o| {
                if let PyObject::Class(dc) = o {
                    dc.attrs.set("fromkeys".to_owned(), fromkeys_cm);
                }
            });
        }

        let maketrans_fn = rt.alloc(PyObject::NativeFn {
            name: "maketrans".to_owned(),
            func: NativeFnWrapper(Arc::new(|args, _| {
                let d = crate::heap::make_dict_empty();
                let Some(did) = d.as_obj() else {
                    return d;
                };
                match args.len() {
                    1 => {
                        let pairs = args[0].as_obj().and_then(|id| {
                            (crate::arena::with_obj(id, |__o| match __o {
                                PyObject::Dict(src) => Some(src.pairs_vec()),
                                _ => None,
                            }))
                            .flatten()
                        });
                        let Some(pairs) = pairs else {
                            return crate::heap::raise_msg(
                                "TypeError",
                                "if you give only one argument to maketrans it must be a dict",
                            );
                        };
                        for (k, v) in pairs {
                            let code = if let Some(n) = crate::heap::as_i64(k) {
                                Some(n)
                            } else if let Some(kid) = k.as_obj()
                                && let Some(PyObject::Str(ps)) = &crate::arena::snap(kid)
                                && ps.char_len() == 1
                            {
                                ps.codepoint_at(0).map(i64::from)
                            } else {
                                None
                            };
                            let Some(cp) = code else {
                                return crate::heap::raise_msg(
                                    "ValueError",
                                    "string keys in translate table must be of length 1",
                                );
                            };
                            let kv = crate::heap::make_int(cp);
                            let _ = dict_storage::dict_set(did, kv, v);
                        }
                        d
                    }
                    2 | 3 => {
                        let x_cps = args[0].as_obj().and_then(|id| {
                            (crate::arena::with_obj(id, |__o| match __o {
                                PyObject::Str(ps) => Some(ps.to_codepoints()),
                                _ => None,
                            }))
                            .flatten()
                        });
                        let y_cps = args[1].as_obj().and_then(|id| {
                            (crate::arena::with_obj(id, |__o| match __o {
                                PyObject::Str(ps) => Some(ps.to_codepoints()),
                                _ => None,
                            }))
                            .flatten()
                        });
                        let (Some(xc), Some(yc)) = (x_cps, y_cps) else {
                            return crate::heap::raise_msg(
                                "TypeError",
                                "maketrans arguments must be strings",
                            );
                        };
                        if xc.len() != yc.len() {
                            return crate::heap::raise_msg(
                                "ValueError",
                                "the first two maketrans arguments must have equal length",
                            );
                        }
                        for (a, b) in xc.into_iter().zip(yc) {
                            let (kv, vv) = (
                                crate::heap::make_int(i64::from(a)),
                                crate::heap::make_int(i64::from(b)),
                            );
                            let _ = dict_storage::dict_set(did, kv, vv);
                        }
                        if let Some(&z) = args.get(2) {
                            let z_cps = z.as_obj().and_then(|id| {
                                (crate::arena::with_obj(id, |__o| match __o {
                                    PyObject::Str(ps) => Some(ps.to_codepoints()),
                                    _ => None,
                                }))
                                .flatten()
                            });
                            if let Some(zc) = z_cps {
                                for c in zc {
                                    let kv = crate::heap::make_int(i64::from(c));
                                    let _ = dict_storage::dict_set(did, kv, PyVal::NONE);
                                }
                            }
                        }
                        d
                    }
                    _ => crate::heap::raise_msg("TypeError", "maketrans expected 1 to 3 arguments"),
                }
            })),
        });
        let maketrans_sm = rt.alloc(PyObject::StaticMethod(maketrans_fn));
        if let Some(scid) = str_cls.as_obj() {
            let _ = crate::arena::with_obj_mut(scid, |o| {
                if let PyObject::Class(sc) = o {
                    sc.attrs.set("maketrans".to_owned(), maketrans_sm);
                }
            });
        }

        let fromhex_fn = rt.alloc(PyObject::NativeFn {
            name: "fromhex".to_owned(),
            func: NativeFnWrapper(Arc::new(|args, _| {
                // ClassMethod passes `(cls, string)`.
                let Some(&sval) = args.get(1) else {
                    return crate::heap::raise_msg("TypeError", "fromhex() takes exactly one argument");
                };
                let s = fmt::py_str(sval);
                let mut out = Vec::new();
                let mut hi: Option<u8> = None;
                for (pos, ch) in s.chars().enumerate() {
                    if ch.is_ascii_whitespace() {
                        if hi.is_some() {
                            return crate::heap::raise_msg(
                                    "ValueError",
                                    format!("non-hexadecimal number found in fromhex() arg at position {pos}"),
                                );
                        }
                        continue;
                    }
                    let Some(dig) = ch.to_digit(16).map(|d| d as u8) else {
                        return crate::heap::raise_msg(
                                "ValueError",
                                format!("non-hexadecimal number found in fromhex() arg at position {pos}"),
                            );
                    };
                    if let Some(h) = hi.take() {
                        out.push((h << 4) | dig);
                    } else {
                        hi = Some(dig);
                    }
                }
                if hi.is_some() {
                    return crate::heap::raise_msg("ValueError", "non-hexadecimal number found in fromhex() arg");
                }
                crate::heap::alloc(PyObject::Bytes(out))
            })),
        });
        let fromhex_cm = rt.alloc(PyObject::ClassMethod(fromhex_fn));
        if let Some(bcid) = bytes_cls.as_obj() {
            let _ = crate::arena::with_obj_mut(bcid, |o| {
                if let PyObject::Class(bc) = o {
                    bc.attrs.set("fromhex".to_owned(), fromhex_cm);
                }
            });
        }

        let mut reg_internal_type = |name: &str, bt: BuiltinType| {
            let cls = rt.alloc(PyObject::Class(PyClass {
                name: name.to_owned(),
                qualname: name.to_owned(),
                doc: None,
                bases: vec![obj_cls],
                mro: Vec::new(),
                metaclass: type_cls,
                slots: None,
                has_dict: false,
                attrs: OrderedAttrMap::new(),
                builtin_type: Some(bt),
                is_exception: false,
            }));
            if let Some(cid) = cls.as_obj() {
                let _ = crate::arena::with_obj_mut(cid, |o| {
                    if let PyObject::Class(c) = o {
                        c.mro = vec![cls, obj_cls];
                    }
                });
            }
            rt.type_classes.insert(bt, cls);
        };
        reg_internal_type("NoneType", BuiltinType::NoneType);
        reg_internal_type("function", BuiltinType::Function);
        reg_internal_type("module", BuiltinType::Module);
        reg_internal_type("weakref", BuiltinType::WeakRef);
        reg_internal_type("Thread", BuiltinType::Thread);
        reg_internal_type("lock", BuiltinType::Lock);
        reg_internal_type("Event", BuiltinType::Event);
        reg_internal_type("Queue", BuiltinType::Queue);
        reg_internal_type("NotImplementedType", BuiltinType::NotImplementedType);
        reg_internal_type("code", BuiltinType::Code);
        reg_internal_type("generator", BuiltinType::Generator);
        reg_internal_type("coroutine", BuiltinType::Coroutine);
        reg_internal_type("async_generator", BuiltinType::AsyncGenerator);
        reg_internal_type("ContextVar", BuiltinType::ContextVar);
        reg_internal_type("Context", BuiltinType::Context);
        reg_internal_type("Token", BuiltinType::Token);
        reg_internal_type("Task", BuiltinType::Task);
        reg_internal_type("dict_keys", BuiltinType::DictKeys);
        reg_internal_type("dict_values", BuiltinType::DictValues);
        reg_internal_type("dict_items", BuiltinType::DictItems);
        reg_internal_type("frame", BuiltinType::Frame);
        reg_internal_type("traceback", BuiltinType::Traceback);

        // 2. Standard Python exception hierarchy.
        let mut reg_exc = |name: &str, base: PyVal| -> PyVal {
            let base_mro = rt.class_mro(base);
            let cls = rt.alloc(PyObject::Class(PyClass {
                name: name.to_owned(),
                qualname: name.to_owned(),
                doc: None,
                bases: vec![base],
                mro: Vec::new(),
                metaclass: type_cls,
                slots: None,
                has_dict: true,
                attrs: OrderedAttrMap::new(),
                builtin_type: Some(BuiltinType::Exception),
                is_exception: true,
            }));
            let mut mro = vec![cls];
            mro.extend(base_mro);
            if let Some(cid) = cls.as_obj() {
                let _ = crate::arena::with_obj_mut(cid, |o| {
                    if let PyObject::Class(c) = o {
                        c.mro = mro;
                    }
                });
            }
            rt.exc_classes.insert(name.to_owned(), cls);
            rt.builtins.insert(name.to_owned(), cls);
            cls
        };

        let base_exc = reg_exc("BaseException", obj_cls);
        let _ = reg_exc("GeneratorExit", base_exc);
        let exc = reg_exc("Exception", base_exc);
        let base_exc_group = reg_exc("BaseExceptionGroup", base_exc);
        let arith = reg_exc("ArithmeticError", exc);
        let _ = reg_exc("ZeroDivisionError", arith);
        let _ = reg_exc("OverflowError", arith);
        let lookup = reg_exc("LookupError", exc);
        let _ = reg_exc("IndexError", lookup);
        let _ = reg_exc("KeyError", lookup);
        let _ = reg_exc("ValueError", exc);
        let _ = reg_exc("TypeError", exc);
        let _ = reg_exc("AttributeError", exc);
        let _ = reg_exc("NameError", exc);
        let _ = reg_exc("UnboundLocalError", exc);
        let _ = reg_exc("RuntimeError", exc);
        let _ = reg_exc("NotImplementedError", exc);
        let _ = reg_exc("AssertionError", exc);
        let _ = reg_exc("StopIteration", exc);
        let _ = reg_exc("StopAsyncIteration", exc);
        let _ = reg_exc("ImportError", exc);
        let _ = reg_exc("ModuleNotFoundError", exc);
        let os_err = reg_exc("OSError", exc);
        let _ = reg_exc("BlockingIOError", os_err);
        let _ = reg_exc("ChildProcessError", os_err);
        let _ = reg_exc("FileNotFoundError", os_err);
        let _ = reg_exc("FileExistsError", os_err);
        let _ = reg_exc("PermissionError", os_err);
        let _ = reg_exc("IsADirectoryError", os_err);
        let _ = reg_exc("NotADirectoryError", os_err);
        let _ = reg_exc("ProcessLookupError", os_err);
        let _ = reg_exc("TimeoutError", os_err);
        let conn_err = reg_exc("ConnectionError", os_err);
        let _ = reg_exc("BrokenPipeError", conn_err);
        let _ = reg_exc("ConnectionAbortedError", conn_err);
        let _ = reg_exc("ConnectionRefusedError", conn_err);
        let _ = reg_exc("ConnectionResetError", conn_err);
        let _ = reg_exc("SyntaxError", exc);
        let _ = reg_exc("RecursionError", exc);
        let _ = reg_exc("MemoryError", exc);
        let _ = reg_exc("BufferError", exc);
        let _ = reg_exc("SystemError", exc);
        let _ = reg_exc("EOFError", exc);
        let unicode_err = reg_exc("UnicodeError", exc);
        let _ = reg_exc("UnicodeDecodeError", unicode_err);
        let _ = reg_exc("UnicodeEncodeError", unicode_err);
        let _ = reg_exc("SystemExit", base_exc);
        let _ = reg_exc("KeyboardInterrupt", base_exc);
        let warning_cls = reg_exc("Warning", exc);
        let _ = reg_exc("UserWarning", warning_cls);
        let _ = reg_exc("DeprecationWarning", warning_cls);
        let _ = reg_exc("PendingDeprecationWarning", warning_cls);
        let _ = reg_exc("SyntaxWarning", warning_cls);
        let _ = reg_exc("RuntimeWarning", warning_cls);
        let _ = reg_exc("FutureWarning", warning_cls);
        let _ = reg_exc("ImportWarning", warning_cls);
        let _ = reg_exc("UnicodeWarning", warning_cls);
        let _ = reg_exc("EncodingWarning", warning_cls);
        let _ = reg_exc("BytesWarning", warning_cls);
        let _ = reg_exc("ResourceWarning", warning_cls);

        // `ExceptionGroup` inherits from `(BaseExceptionGroup, Exception)` per PEP 654!
        let exc_group = rt.alloc(PyObject::Class(PyClass {
            name: "ExceptionGroup".to_owned(),
            qualname: "ExceptionGroup".to_owned(),
            doc: None,
            bases: vec![base_exc_group, exc],
            mro: Vec::new(),
            metaclass: type_cls,
            slots: None,
            has_dict: true,
            attrs: OrderedAttrMap::new(),
            builtin_type: Some(BuiltinType::Exception),
            is_exception: true,
        }));
        if let Some(cid) = exc_group.as_obj() {
            let _ = crate::arena::with_obj_mut(cid, |o| {
                if let PyObject::Class(c) = o {
                    c.mro = vec![exc_group, base_exc_group, exc, base_exc, obj_cls];
                }
            });
        }
        rt.exc_classes
            .insert("ExceptionGroup".to_owned(), exc_group);
        rt.builtins.insert("ExceptionGroup".to_owned(), exc_group);

        // 3. Built-in functions.
        let funcs: &[(&str, BuiltinId)] = &[
            ("print", BuiltinId::Print),
            ("len", BuiltinId::Len),
            ("abs", BuiltinId::Abs),
            ("min", BuiltinId::Min),
            ("max", BuiltinId::Max),
            ("sum", BuiltinId::Sum),
            ("chr", BuiltinId::Chr),
            ("ord", BuiltinId::Ord),
            ("repr", BuiltinId::Repr),
            ("ascii", BuiltinId::Ascii),
            ("isinstance", BuiltinId::IsInstance),
            ("issubclass", BuiltinId::IsSubclass),
            ("enumerate", BuiltinId::Enumerate),
            ("zip", BuiltinId::Zip),
            ("sorted", BuiltinId::Sorted),
            ("reversed", BuiltinId::Reversed),
            ("any", BuiltinId::Any),
            ("all", BuiltinId::All),
            ("map", BuiltinId::Map),
            ("filter", BuiltinId::Filter),
            ("pow", BuiltinId::Pow),
            ("divmod", BuiltinId::DivMod),
            ("round", BuiltinId::Round),
            ("hex", BuiltinId::Hex),
            ("bin", BuiltinId::Bin),
            ("oct", BuiltinId::Oct),
            ("hash", BuiltinId::Hash),
            ("id", BuiltinId::Id),
            ("getattr", BuiltinId::GetAttr),
            ("setattr", BuiltinId::SetAttr),
            ("delattr", BuiltinId::DelAttr),
            ("hasattr", BuiltinId::HasAttr),
            ("callable", BuiltinId::Callable),
            ("iter", BuiltinId::Iter),
            ("next", BuiltinId::Next),
            ("vars", BuiltinId::Vars),
            ("dir", BuiltinId::Dir),
            ("format", BuiltinId::Format),
            ("eval", BuiltinId::Eval),
            ("exec", BuiltinId::Exec),
            ("compile", BuiltinId::Compile),
            ("globals", BuiltinId::Globals),
            ("locals", BuiltinId::Locals),
            ("open", BuiltinId::Open),
            ("__import__", BuiltinId::BuiltinImport),
            ("memoryview", BuiltinId::MemoryView),
        ];
        for &(name, id) in funcs {
            let v = rt.alloc(PyObject::BuiltinFn(id));
            rt.builtins.insert(name.to_owned(), v);
        }

        // Standard module singletons & constants.
        let not_impl = rt.alloc(PyObject::NotImplemented);
        rt.not_implemented = not_impl;
        crate::heap::set_not_implemented_val(not_impl);
        rt.builtins.insert("NotImplemented".to_owned(), not_impl);
        rt.builtins.insert("True".to_owned(), PyVal::TRUE);
        rt.builtins.insert("False".to_owned(), PyVal::FALSE);
        rt.builtins.insert("None".to_owned(), PyVal::NONE);
        let debug_val = PyVal::from_bool(rt.optimize == 0);
        rt.builtins.insert("__debug__".to_owned(), debug_val);
        let main_name = rt.make_str("__main__");
        rt.globals.insert("__name__".to_owned(), main_name);
        rt.initialized = true;
        crate::arena::set_runtime_initialized(true);
    });
}

/// Imports any module through the full Phase 9 resolver (`sys.modules`, AOT, stdlib, JIT, C-API).
pub fn import_module(name: &str) -> PyVal {
    crate::hooks::import_module_full(name)
}

/// Calls a built-in type constructor (`int`, `float`, `str`, `bool`, `list`, `tuple`, `dict`, `set`, `range`, `type`, ...).
pub fn call_builtin_type(bt: BuiltinType, args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    match bt {
        BuiltinType::Int => call_builtin(BuiltinId::Int, args, kw),
        BuiltinType::Float => call_builtin(BuiltinId::Float, args, kw),
        BuiltinType::Str => call_builtin(BuiltinId::Str, args, kw),
        BuiltinType::Bool => call_builtin(BuiltinId::Bool, args, kw),
        BuiltinType::List => call_builtin(BuiltinId::List, args, kw),
        BuiltinType::Tuple => call_builtin(BuiltinId::Tuple, args, kw),
        BuiltinType::Dict => call_builtin(BuiltinId::Dict, args, kw),
        BuiltinType::Set => call_builtin(BuiltinId::Set, args, kw),
        BuiltinType::Bytes => call_builtin(BuiltinId::Bytes, args, kw),
        BuiltinType::Complex => call_builtin(BuiltinId::Complex, args, kw),
        BuiltinType::Range => call_builtin(BuiltinId::Range, args, kw),
        BuiltinType::Type => call_builtin(BuiltinId::Type, args, kw),
        BuiltinType::Property => call_builtin(BuiltinId::Property, args, kw),
        BuiltinType::ClassMethod => call_builtin(BuiltinId::ClassMethod, args, kw),
        BuiltinType::StaticMethod => call_builtin(BuiltinId::StaticMethod, args, kw),
        BuiltinType::Super => call_builtin(BuiltinId::Super, args, kw),
        BuiltinType::Slice => {
            let (s, e, st) = match args.len() {
                1 => (None, crate::heap::as_i64(args[0]), None),
                2 => (
                    crate::heap::as_i64(args[0]),
                    crate::heap::as_i64(args[1]),
                    None,
                ),
                3 => (
                    crate::heap::as_i64(args[0]),
                    crate::heap::as_i64(args[1]),
                    crate::heap::as_i64(args[2]),
                ),
                _ => {
                    return crate::heap::raise_msg("TypeError", "slice expected 1 to 3 arguments");
                }
            };
            crate::heap::alloc(PyObject::Slice {
                start: s,
                stop: e,
                step: st,
            })
        }
        BuiltinType::Object => with_rt(|rt| {
            let cls = rt
                .type_classes
                .get(&BuiltinType::Object)
                .copied()
                .unwrap_or(PyVal::NONE);
            rt.alloc(PyObject::Instance(crate::heap::PyInstance::new(cls)))
        }),
        _ => PyVal::NONE,
    }
}

/// Dispatches all built-in Python functions.
pub fn call_builtin(id: BuiltinId, args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    match id {
        BuiltinId::Print
        | BuiltinId::Len
        | BuiltinId::Range
        | BuiltinId::Abs
        | BuiltinId::Min
        | BuiltinId::Max
        | BuiltinId::Sum
        | BuiltinId::Int
        | BuiltinId::Float
        | BuiltinId::Str
        | BuiltinId::Bool
        | BuiltinId::List
        | BuiltinId::Tuple
        | BuiltinId::Dict
        | BuiltinId::Set
        | BuiltinId::Bytes
        | BuiltinId::Complex
        | BuiltinId::Chr
        | BuiltinId::Ord
        | BuiltinId::Repr
        | BuiltinId::Ascii
        | BuiltinId::Type
        | BuiltinId::IsInstance
        | BuiltinId::IsSubclass => call_types::call_builtin_types(id, args, kw),
        BuiltinId::MathSqrt
        | BuiltinId::MathSin
        | BuiltinId::MathCos
        | BuiltinId::MathTan
        | BuiltinId::MathFabs
        | BuiltinId::MathExp
        | BuiltinId::MathLog2
        | BuiltinId::MathLog10
        | BuiltinId::MathLog
        | BuiltinId::MathFloor
        | BuiltinId::MathCeil
        | BuiltinId::MathPow
        | BuiltinId::MathHypot
        | BuiltinId::MathFma
        | BuiltinId::MathGcd
        | BuiltinId::MathFactorial
        | BuiltinId::MathIsNan
        | BuiltinId::MathIsInf
        | BuiltinId::MathIsFinite
        | BuiltinId::TimePerfCounter
        | BuiltinId::TimeTime
        | BuiltinId::TimeSleep
        | BuiltinId::FunctoolsReduce
        | BuiltinId::GcCollect
        | BuiltinId::GcEnable
        | BuiltinId::GcDisable
        | BuiltinId::GcIsEnabled
        | BuiltinId::GcGetCount
        | BuiltinId::GcGetStats
        | BuiltinId::WeakRefNew
        | BuiltinId::ThreadingThread
        | BuiltinId::ThreadingLock
        | BuiltinId::ThreadingRLock
        | BuiltinId::ThreadingEvent
        | BuiltinId::ThreadingCurrentIdent
        | BuiltinId::QueueNew => call_math_sys::call_builtin_math_sys(id, args, kw),
        BuiltinId::Enumerate
        | BuiltinId::Zip
        | BuiltinId::Sorted
        | BuiltinId::Reversed
        | BuiltinId::Any
        | BuiltinId::All
        | BuiltinId::Map
        | BuiltinId::Filter
        | BuiltinId::Pow
        | BuiltinId::DivMod
        | BuiltinId::Round
        | BuiltinId::Hex
        | BuiltinId::Bin
        | BuiltinId::Oct
        | BuiltinId::Hash
        | BuiltinId::Id
        | BuiltinId::GetAttr
        | BuiltinId::SetAttr
        | BuiltinId::HasAttr
        | BuiltinId::Callable
        | BuiltinId::Iter
        | BuiltinId::Next
        | BuiltinId::Property
        | BuiltinId::ClassMethod
        | BuiltinId::StaticMethod
        | BuiltinId::Super
        | BuiltinId::DelAttr
        | BuiltinId::Vars
        | BuiltinId::Dir
        | BuiltinId::Format
        | BuiltinId::ObjectNew
        | BuiltinId::ObjectSetAttr
        | BuiltinId::TypeNew
        | BuiltinId::TypeCall
        | BuiltinId::AsyncioRun
        | BuiltinId::AsyncioSleep
        | BuiltinId::AsyncioGather
        | BuiltinId::AsyncioCreateTask
        | BuiltinId::ContextVarNew
        | BuiltinId::ContextNew
        | BuiltinId::CopyContext
        | BuiltinId::Eval
        | BuiltinId::Exec
        | BuiltinId::Compile
        | BuiltinId::Globals
        | BuiltinId::Locals
        | BuiltinId::Open
        | BuiltinId::BuiltinImport
        | BuiltinId::MemoryView
        | BuiltinId::SysIntern => call_core::call_builtin_core(id, args, kw),
    }
}

/// Dispatches built-in methods on `str`, `list`, `tuple`, `dict`, `set`, and `bytes`.
pub fn call_builtin_method(
    recv: PyVal,
    kind: BuiltinMethodKind,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> PyVal {
    let Some(rid) = recv.as_obj() else {
        return PyVal::NONE;
    };
    match kind {
        BuiltinMethodKind::StrUpper
        | BuiltinMethodKind::StrLower
        | BuiltinMethodKind::StrSwapCase
        | BuiltinMethodKind::StrCaseFold
        | BuiltinMethodKind::StrStrip
        | BuiltinMethodKind::StrLStrip
        | BuiltinMethodKind::StrRStrip
        | BuiltinMethodKind::StrSplit
        | BuiltinMethodKind::StrRSplit
        | BuiltinMethodKind::StrSplitLines
        | BuiltinMethodKind::StrJoin
        | BuiltinMethodKind::StrReplace
        | BuiltinMethodKind::StrStartsWith
        | BuiltinMethodKind::StrEndsWith
        | BuiltinMethodKind::StrFind
        | BuiltinMethodKind::StrIndex
        | BuiltinMethodKind::StrRFind
        | BuiltinMethodKind::StrRIndex
        | BuiltinMethodKind::StrCount
        | BuiltinMethodKind::StrIsDigit
        | BuiltinMethodKind::StrIsDecimal
        | BuiltinMethodKind::StrIsNumeric
        | BuiltinMethodKind::StrIsAlpha
        | BuiltinMethodKind::StrIsAlnum
        | BuiltinMethodKind::StrIsSpace
        | BuiltinMethodKind::StrIsAscii
        | BuiltinMethodKind::StrIsIdentifier
        | BuiltinMethodKind::StrIsLower
        | BuiltinMethodKind::StrIsUpper
        | BuiltinMethodKind::StrIsTitle
        | BuiltinMethodKind::StrIsPrintable
        | BuiltinMethodKind::StrTitle
        | BuiltinMethodKind::StrCapitalize
        | BuiltinMethodKind::StrRemovePrefix
        | BuiltinMethodKind::StrRemoveSuffix
        | BuiltinMethodKind::StrPartition
        | BuiltinMethodKind::StrRPartition
        | BuiltinMethodKind::StrCenter
        | BuiltinMethodKind::StrLJust
        | BuiltinMethodKind::StrRJust
        | BuiltinMethodKind::StrZFill
        | BuiltinMethodKind::StrExpandTabs
        | BuiltinMethodKind::StrTranslate
        | BuiltinMethodKind::StrFormat
        | BuiltinMethodKind::StrFormatMap
        | BuiltinMethodKind::StrEncode => methods_str::call_str_method(recv, rid, kind, args, kw),
        BuiltinMethodKind::ListAppend
        | BuiltinMethodKind::ListExtend
        | BuiltinMethodKind::ListPop
        | BuiltinMethodKind::ListInsert
        | BuiltinMethodKind::ListRemove
        | BuiltinMethodKind::ListReverse
        | BuiltinMethodKind::ListSort
        | BuiltinMethodKind::ListCopy
        | BuiltinMethodKind::ListClear
        | BuiltinMethodKind::ListIndex
        | BuiltinMethodKind::TupleIndex
        | BuiltinMethodKind::ListCount
        | BuiltinMethodKind::TupleCount
        | BuiltinMethodKind::DictGet
        | BuiltinMethodKind::DictKeys
        | BuiltinMethodKind::DictValues
        | BuiltinMethodKind::DictItems
        | BuiltinMethodKind::DictPop
        | BuiltinMethodKind::DictPopItem
        | BuiltinMethodKind::DictUpdate
        | BuiltinMethodKind::DictSetDefault
        | BuiltinMethodKind::DictCopy
        | BuiltinMethodKind::DictClear
        | BuiltinMethodKind::DictViewIsDisjoint
        | BuiltinMethodKind::SetAdd
        | BuiltinMethodKind::SetRemove
        | BuiltinMethodKind::SetDiscard
        | BuiltinMethodKind::SetPop
        | BuiltinMethodKind::SetUpdate
        | BuiltinMethodKind::SetUnion
        | BuiltinMethodKind::SetIntersection
        | BuiltinMethodKind::SetDifference
        | BuiltinMethodKind::SetSymmetricDifference
        | BuiltinMethodKind::SetIsSubset
        | BuiltinMethodKind::SetIsSuperset
        | BuiltinMethodKind::SetIsDisjoint
        | BuiltinMethodKind::SetCopy
        | BuiltinMethodKind::SetClear => {
            methods_containers::call_container_method(recv, rid, kind, args, kw)
        }
        BuiltinMethodKind::BytesDecode
        | BuiltinMethodKind::BytesHex
        | BuiltinMethodKind::BytesUpper
        | BuiltinMethodKind::BytesLower
        | BuiltinMethodKind::BytesStrip
        | BuiltinMethodKind::BytesLStrip
        | BuiltinMethodKind::BytesRStrip
        | BuiltinMethodKind::BytesSplit
        | BuiltinMethodKind::BytesRSplit
        | BuiltinMethodKind::BytesJoin
        | BuiltinMethodKind::BytesReplace
        | BuiltinMethodKind::BytesStartsWith
        | BuiltinMethodKind::BytesEndsWith
        | BuiltinMethodKind::BytesFind
        | BuiltinMethodKind::BytesRFind
        | BuiltinMethodKind::BytesIndex
        | BuiltinMethodKind::BytesCount
        | BuiltinMethodKind::BytesRemovePrefix
        | BuiltinMethodKind::BytesRemoveSuffix
        | BuiltinMethodKind::BytesPartition
        | BuiltinMethodKind::BytesRPartition
        | BuiltinMethodKind::ThreadStart
        | BuiltinMethodKind::ThreadJoin
        | BuiltinMethodKind::ThreadIsAlive
        | BuiltinMethodKind::LockAcquire
        | BuiltinMethodKind::LockRelease
        | BuiltinMethodKind::LockEnter
        | BuiltinMethodKind::LockExit
        | BuiltinMethodKind::EventSet
        | BuiltinMethodKind::EventClear
        | BuiltinMethodKind::EventIsSet
        | BuiltinMethodKind::EventWait
        | BuiltinMethodKind::QueuePut
        | BuiltinMethodKind::QueueGet
        | BuiltinMethodKind::QueueEmpty
        | BuiltinMethodKind::QueueQsize
        | BuiltinMethodKind::PropGetter
        | BuiltinMethodKind::PropSetter
        | BuiltinMethodKind::PropDeleter
        | BuiltinMethodKind::GenSend
        | BuiltinMethodKind::GenThrow
        | BuiltinMethodKind::GenClose
        | BuiltinMethodKind::GenIter
        | BuiltinMethodKind::AsyncGenAiter
        | BuiltinMethodKind::GenNext
        | BuiltinMethodKind::AsyncGenAnext
        | BuiltinMethodKind::ExcGroupSplit
        | BuiltinMethodKind::ExcGroupSubgroup
        | BuiltinMethodKind::TaskDone
        | BuiltinMethodKind::TaskResult
        | BuiltinMethodKind::ContextVarGet
        | BuiltinMethodKind::ContextVarSet
        | BuiltinMethodKind::ContextVarReset
        | BuiltinMethodKind::ContextRun
        | BuiltinMethodKind::ContextCopy
        | BuiltinMethodKind::ContextGet
        | BuiltinMethodKind::ExcWithTraceback
        | BuiltinMethodKind::ExcAddNote
        | BuiltinMethodKind::FrameClear => {
            methods_bytes_other::call_bytes_other_method(rid, kind, args, kw)
        }
    }
}
