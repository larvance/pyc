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

/// Imports a built-in core module hosted inside `pyc-rt`.
pub fn try_import_core_module(name: &str) -> Option<PyVal> {
    with_rt_mut(|rt| {
        if let Some(&cached) = rt.modules.get(name) {
            return Some(cached);
        }
        let m = match name {
            "math" => {
                let attrs = vec![
                    ("pi".to_owned(), PyVal::from_float(std::f64::consts::PI)),
                    ("e".to_owned(), PyVal::from_float(std::f64::consts::E)),
                    ("tau".to_owned(), PyVal::from_float(std::f64::consts::TAU)),
                    ("inf".to_owned(), PyVal::from_float(f64::INFINITY)),
                    ("nan".to_owned(), PyVal::from_float(f64::NAN)),
                    (
                        "sqrt".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathSqrt)),
                    ),
                    (
                        "sin".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathSin)),
                    ),
                    (
                        "cos".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathCos)),
                    ),
                    (
                        "tan".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathTan)),
                    ),
                    (
                        "floor".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathFloor)),
                    ),
                    (
                        "ceil".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathCeil)),
                    ),
                    (
                        "fabs".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathFabs)),
                    ),
                    (
                        "log".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathLog)),
                    ),
                    (
                        "log2".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathLog2)),
                    ),
                    (
                        "log10".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathLog10)),
                    ),
                    (
                        "exp".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathExp)),
                    ),
                    (
                        "pow".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathPow)),
                    ),
                    (
                        "hypot".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathHypot)),
                    ),
                    (
                        "fma".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathFma)),
                    ),
                    (
                        "gcd".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathGcd)),
                    ),
                    (
                        "factorial".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathFactorial)),
                    ),
                    (
                        "isnan".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathIsNan)),
                    ),
                    (
                        "isinf".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathIsInf)),
                    ),
                    (
                        "isfinite".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathIsFinite)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "math".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "sys" => {
                let maxsize = rt.make_int(i64::MAX);
                let plat = rt.make_str(std::env::consts::OS);
                let argv_items: Vec<PyVal> = rt
                    .sys_argv
                    .clone()
                    .into_iter()
                    .map(|s| rt.make_str(s))
                    .collect();
                let argv = rt.make_list(argv_items);
                let path_items: Vec<PyVal> = rt
                    .sys_path
                    .clone()
                    .into_iter()
                    .map(|s| rt.make_str(s))
                    .collect();
                let path = rt.make_list(path_items);
                let ver = rt.make_str("3.14.0 (pyc)");
                let vinfo = {
                    let a = rt.make_int(3);
                    let b = rt.make_int(14);
                    let c = rt.make_int(0);
                    let d = rt.make_str("final");
                    let e = rt.make_int(0);
                    rt.alloc(PyObject::Tuple(vec![a, b, c, d, e]))
                };
                let byteorder = rt.make_str(if cfg!(target_endian = "little") {
                    "little"
                } else {
                    "big"
                });
                let prefix = rt.make_str(rt.prefix.clone());
                let base_prefix = rt.make_str(rt.base_prefix.clone());
                let exec_str = std::env::current_exe()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let executable = rt.make_str(exec_str);
                let flags_obj = {
                    let opt = rt.make_int(i64::from(rt.optimize));
                    let iso = rt.make_int(i64::from(rt.isolated));
                    let zero = rt.make_int(0);
                    let one = rt.make_int(1);
                    rt.alloc(PyObject::NativeObj {
                        type_name: "sys.flags".to_owned(),
                        attrs: vec![
                            ("debug".to_owned(), zero),
                            ("inspect".to_owned(), zero),
                            ("interactive".to_owned(), zero),
                            ("optimize".to_owned(), opt),
                            ("dont_write_bytecode".to_owned(), zero),
                            ("no_user_site".to_owned(), iso),
                            ("no_site".to_owned(), zero),
                            ("ignore_environment".to_owned(), iso),
                            ("verbose".to_owned(), zero),
                            ("bytes_warning".to_owned(), zero),
                            ("quiet".to_owned(), zero),
                            ("hash_randomization".to_owned(), one),
                            ("isolated".to_owned(), iso),
                            ("dev_mode".to_owned(), PyVal::FALSE),
                            ("utf8_mode".to_owned(), one),
                            ("safe_path".to_owned(), PyVal::from_bool(rt.isolated)),
                        ],
                        payload: NativePayload(Arc::new(())),
                    })
                };
                let exit_fn = rt.alloc(PyObject::NativeFn {
                    name: "exit".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        with_rt(|rt| {
                            let cls = rt
                                .exc_classes
                                .get("SystemExit")
                                .copied()
                                .unwrap_or(PyVal::NONE);
                            let exc = rt.alloc(PyObject::Exception(crate::heap::PyException::new(
                                cls,
                                "SystemExit".to_owned(),
                                args.to_vec(),
                                None,
                            )));
                            rt.inc_ref_val(exc);
                            crate::heap::set_thread_exc(Some(exc));
                            PyVal::NONE
                        })
                    })),
                });
                let stdout_write = rt.alloc(PyObject::NativeFn {
                    name: "write".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let s = args.first().map(|v| fmt::py_str(*v)).unwrap_or_default();
                        let len = s.chars().count();
                        let unbuf = with_rt(|rt| rt.unbuffered);
                        let mut out = std::io::stdout().lock();
                        let _ = out.write_all(s.as_bytes());
                        if unbuf {
                            let _ = out.flush();
                        }
                        crate::heap::make_int(i64::try_from(len).unwrap_or(i64::MAX))
                    })),
                });
                let stdout_flush = rt.alloc(PyObject::NativeFn {
                    name: "flush".to_owned(),
                    func: NativeFnWrapper(Arc::new(|_, _| {
                        let _ = std::io::stdout().flush();
                        PyVal::NONE
                    })),
                });
                let utf8 = rt.make_str("utf-8");
                let stdout_obj = rt.alloc(PyObject::NativeObj {
                    type_name: "TextIOWrapper".to_owned(),
                    attrs: vec![
                        ("write".to_owned(), stdout_write),
                        ("flush".to_owned(), stdout_flush),
                        ("encoding".to_owned(), utf8),
                    ],
                    payload: NativePayload(Arc::new(())),
                });
                let stderr_write = rt.alloc(PyObject::NativeFn {
                    name: "write".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let s = args.first().map(|v| fmt::py_str(*v)).unwrap_or_default();
                        let len = s.chars().count();
                        let unbuf = with_rt(|rt| rt.unbuffered);
                        let mut err = std::io::stderr().lock();
                        let _ = err.write_all(s.as_bytes());
                        if unbuf {
                            let _ = err.flush();
                        }
                        crate::heap::make_int(i64::try_from(len).unwrap_or(i64::MAX))
                    })),
                });
                let stderr_flush = rt.alloc(PyObject::NativeFn {
                    name: "flush".to_owned(),
                    func: NativeFnWrapper(Arc::new(|_, _| {
                        let _ = std::io::stderr().flush();
                        PyVal::NONE
                    })),
                });
                let stderr_obj = rt.alloc(PyObject::NativeObj {
                    type_name: "TextIOWrapper".to_owned(),
                    attrs: vec![
                        ("write".to_owned(), stderr_write),
                        ("flush".to_owned(), stderr_flush),
                        ("encoding".to_owned(), utf8),
                    ],
                    payload: NativePayload(Arc::new(())),
                });
                let mod_pairs: Vec<(PyVal, PyVal)> = rt
                    .modules
                    .clone()
                    .into_iter()
                    .map(|(k, v)| (rt.make_str(k), v))
                    .collect();
                let modules_dict = rt.make_dict_fast(mod_pairs);
                let meta_path = rt.make_list(Vec::new());
                let path_hooks = rt.make_list(Vec::new());
                let path_importer_cache = rt.make_dict_fast(Vec::new());
                let mut attrs = vec![
                    ("maxsize".to_owned(), maxsize),
                    ("platform".to_owned(), plat),
                    ("argv".to_owned(), argv),
                    ("path".to_owned(), path),
                    ("meta_path".to_owned(), meta_path),
                    ("path_hooks".to_owned(), path_hooks),
                    ("path_importer_cache".to_owned(), path_importer_cache),
                    ("version".to_owned(), ver),
                    ("version_info".to_owned(), vinfo),
                    ("byteorder".to_owned(), byteorder),
                    ("prefix".to_owned(), prefix),
                    ("base_prefix".to_owned(), base_prefix),
                    ("executable".to_owned(), executable),
                    ("flags".to_owned(), flags_obj),
                    ("exit".to_owned(), exit_fn),
                    ("stdout".to_owned(), stdout_obj),
                    ("stderr".to_owned(), stderr_obj),
                    ("modules".to_owned(), modules_dict),
                    (
                        "intern".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::SysIntern)),
                    ),
                    (
                        "_getframe".to_owned(),
                        crate::frame::build_sys_getframe_fn(),
                    ),
                    ("exc_info".to_owned(), crate::frame::build_sys_exc_info_fn()),
                    (
                        "exception".to_owned(),
                        crate::frame::build_sys_exception_fn(),
                    ),
                    ("settrace".to_owned(), crate::frame::build_sys_settrace_fn()),
                    ("gettrace".to_owned(), crate::frame::build_sys_gettrace_fn()),
                    (
                        "setprofile".to_owned(),
                        crate::frame::build_sys_setprofile_fn(),
                    ),
                    (
                        "getprofile".to_owned(),
                        crate::frame::build_sys_getprofile_fn(),
                    ),
                ];
                let mon_mod = crate::frame::build_sys_monitoring_module();
                rt.modules.insert("sys.monitoring".to_owned(), mon_mod);
                attrs.push(("monitoring".to_owned(), mon_mod));
                if rt.frozen {
                    attrs.push(("frozen".to_owned(), PyVal::TRUE));
                }
                rt.alloc(PyObject::Module {
                    name: "sys".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "sys.monitoring" => crate::frame::build_sys_monitoring_module(),
            "time" => {
                let attrs = vec![
                    (
                        "perf_counter".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::TimePerfCounter)),
                    ),
                    (
                        "time".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::TimeTime)),
                    ),
                    (
                        "sleep".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::TimeSleep)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "time".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "functools" => {
                let attrs = vec![(
                    "reduce".to_owned(),
                    rt.alloc(PyObject::BuiltinFn(BuiltinId::FunctoolsReduce)),
                )];
                rt.alloc(PyObject::Module {
                    name: "functools".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "gc" => {
                let attrs = vec![
                    (
                        "collect".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcCollect)),
                    ),
                    (
                        "enable".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcEnable)),
                    ),
                    (
                        "disable".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcDisable)),
                    ),
                    (
                        "isenabled".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcIsEnabled)),
                    ),
                    (
                        "get_count".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcGetCount)),
                    ),
                    (
                        "get_stats".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcGetStats)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "gc".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "weakref" => {
                let attrs = vec![(
                    "ref".to_owned(),
                    rt.alloc(PyObject::BuiltinFn(BuiltinId::WeakRefNew)),
                )];
                rt.alloc(PyObject::Module {
                    name: "weakref".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "threading" => {
                let attrs = vec![
                    (
                        "Thread".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingThread)),
                    ),
                    (
                        "Lock".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingLock)),
                    ),
                    (
                        "RLock".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingRLock)),
                    ),
                    (
                        "Event".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingEvent)),
                    ),
                    (
                        "get_ident".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingCurrentIdent)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "threading".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "_thread" => {
                let attrs = vec![
                    (
                        "allocate_lock".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingLock)),
                    ),
                    (
                        "RLock".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingRLock)),
                    ),
                    (
                        "get_ident".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingCurrentIdent)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "_thread".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "queue" => {
                let attrs = vec![(
                    "Queue".to_owned(),
                    rt.alloc(PyObject::BuiltinFn(BuiltinId::QueueNew)),
                )];
                rt.alloc(PyObject::Module {
                    name: "queue".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "asyncio" => {
                let attrs = vec![
                    (
                        "run".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::AsyncioRun)),
                    ),
                    (
                        "sleep".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::AsyncioSleep)),
                    ),
                    (
                        "gather".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::AsyncioGather)),
                    ),
                    (
                        "create_task".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::AsyncioCreateTask)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "asyncio".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "contextvars" => {
                let attrs = vec![
                    (
                        "ContextVar".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ContextVarNew)),
                    ),
                    (
                        "Context".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ContextNew)),
                    ),
                    (
                        "copy_context".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::CopyContext)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "contextvars".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "builtins" => {
                let attrs: Vec<(String, PyVal)> =
                    rt.builtins.iter().map(|(k, &v)| (k.clone(), v)).collect();
                rt.alloc(PyObject::Module {
                    name: "builtins".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "pyc_bundle" => {
                let list_assets = rt.alloc(PyObject::NativeFn {
                    name: "list_assets".to_owned(),
                    func: NativeFnWrapper(Arc::new(|_, _| {
                        with_rt(|rt| {
                            let mut names: Vec<String> =
                                rt.bundled_assets.keys().cloned().collect();
                            names.sort();
                            let vals: Vec<PyVal> =
                                names.into_iter().map(|n| rt.make_str(n)).collect();
                            rt.make_list(vals)
                        })
                    })),
                });
                let has_asset = rt.alloc(PyObject::NativeFn {
                    name: "has_asset".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let key = args.first().map(|v| fmt::py_str(*v)).unwrap_or_default();
                        let found = with_rt(|rt| rt.bundled_assets.contains_key(&key));
                        PyVal::from_bool(found)
                    })),
                });
                let read_bytes = rt.alloc(PyObject::NativeFn {
                    name: "read_bytes".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let Some(&a0) = args.first() else {
                            return crate::heap::raise_msg(
                                "TypeError",
                                "read_bytes() requires asset name",
                            );
                        };
                        let key = fmt::py_str(a0);
                        with_rt_mut(|rt| match rt.bundled_assets.get(&key).cloned() {
                            Some(data) => rt.alloc(PyObject::Bytes(data)),
                            None => rt.raise_msg(
                                "FileNotFoundError",
                                format!("bundled asset not found: {key}"),
                            ),
                        })
                    })),
                });
                let read_text = rt.alloc(PyObject::NativeFn {
                    name: "read_text".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let Some(&a0) = args.first() else {
                            return with_rt_mut(|rt| {
                                rt.raise_msg("TypeError", "read_text() requires asset name")
                            });
                        };
                        let key = fmt::py_str(a0);
                        with_rt_mut(|rt| match rt.bundled_assets.get(&key).cloned() {
                            Some(data) => match String::from_utf8(data) {
                                Ok(s) => rt.make_str(s),
                                Err(e) => rt.raise_msg(
                                    "UnicodeDecodeError",
                                    format!("asset '{key}' is not valid UTF-8: {e}"),
                                ),
                            },
                            None => rt.raise_msg(
                                "FileNotFoundError",
                                format!("bundled asset not found: {key}"),
                            ),
                        })
                    })),
                });
                rt.alloc(PyObject::Module {
                    name: "pyc_bundle".to_owned(),
                    attrs: OrderedAttrMap::from_vec(vec![
                        ("list_assets".to_owned(), list_assets),
                        ("has_asset".to_owned(), has_asset),
                        ("read_bytes".to_owned(), read_bytes),
                        ("read_text".to_owned(), read_text),
                    ]),
                })
            }
            _ => return None,
        };
        rt.inc_ref_val(m);
        rt.modules.insert(name.to_owned(), m);
        Some(m)
    })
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
        BuiltinId::Print => {
            let mut sep = " ".to_owned();
            let mut end = "\n".to_owned();
            let mut flush = false;
            let mut file_obj: Option<PyVal> = None;
            for (k, v) in kw {
                if k == "sep" && !v.is_none() {
                    sep = fmt::py_str(*v);
                } else if k == "end" && !v.is_none() {
                    end = fmt::py_str(*v);
                } else if k == "flush" {
                    flush = ops::py_truthy(*v);
                } else if k == "file" && !v.is_none() {
                    file_obj = Some(*v);
                }
            }
            let mut out = String::new();
            for (i, &arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(&sep);
                }
                out.push_str(&fmt::py_str(arg));
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            out.push_str(&end);
            let unbuf = with_rt(|rt| rt.unbuffered);
            if let Some(fobj) = file_obj {
                let write_fn = ops::py_getattr(fobj, "write");
                if !ops::has_exc() {
                    let s_val = crate::heap::make_str(out);
                    let _ = ops::call_value(write_fn, &[s_val], &[]);
                }
                if (flush || unbuf) && !ops::has_exc() {
                    let flush_fn = ops::py_getattr(fobj, "flush");
                    if !ops::has_exc() {
                        let _ = ops::call_value(flush_fn, &[], &[]);
                    }
                }
            } else {
                let mut stdout = std::io::stdout().lock();
                let _ = stdout.write_all(out.as_bytes());
                if flush || unbuf {
                    let _ = stdout.flush();
                }
            }
            PyVal::NONE
        }
        BuiltinId::Len => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "len() takes exactly one argument");
            };
            match ops::py_len(v) {
                Some(n) => crate::heap::make_int(n),
                None if ops::has_exc() => PyVal::NONE,
                None => crate::heap::raise_msg("TypeError", "object has no len()"),
            }
        }
        BuiltinId::Range => {
            let (start, stop, step) = match args.len() {
                1 => (0, crate::heap::as_i64(args[0]), Some(1)),
                2 => (
                    crate::heap::as_i64(args[0]).unwrap_or(0),
                    crate::heap::as_i64(args[1]),
                    Some(1),
                ),
                3 => (
                    crate::heap::as_i64(args[0]).unwrap_or(0),
                    crate::heap::as_i64(args[1]),
                    crate::heap::as_i64(args[2]),
                ),
                _ => {
                    return crate::heap::raise_msg("TypeError", "range expected 1 to 3 arguments");
                }
            };
            let (Some(stop), Some(step)) = (stop, step) else {
                return crate::heap::raise_msg("TypeError", "range() arguments must be ints");
            };
            if step == 0 {
                return crate::heap::raise_msg("ValueError", "range() arg 3 must not be zero");
            }
            crate::heap::alloc(PyObject::Range { start, stop, step })
        }
        BuiltinId::Abs => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "abs() takes one argument");
            };
            let dunder = (|| {
                if let Some(oid) = v.as_obj()
                    && let Some(PyObject::Instance(inst)) = &crate::arena::snap(oid)
                {
                    return crate::heap::class_lookup_arena(inst.class, "__abs__");
                }
                None
            })();
            if let Some(m) = dunder {
                return ops::call_value(m, &[v], &[]);
            }
            (|| {
                if let Some(f) = v.as_float() {
                    return PyVal::from_float(f.abs());
                }
                if let Some(bi) = crate::heap::as_bigint(v) {
                    return crate::heap::make_bigint(bi.abs());
                }
                if let Some(oid) = v.as_obj()
                    && let Some(PyObject::Complex(r, i)) = &crate::arena::snap(oid)
                {
                    return PyVal::from_float(r.hypot(*i));
                }
                crate::heap::raise_msg("TypeError", "bad operand type for abs()")
            })()
        }
        BuiltinId::Min | BuiltinId::Max => {
            let is_max = id == BuiltinId::Max;
            let key_fn = kw.iter().find(|(k, _)| k == "key").map(|(_, v)| *v);
            let default_v = kw.iter().find(|(k, _)| k == "default").map(|(_, v)| *v);
            let items = if args.len() == 1 {
                ops::collect_iterable(args[0])
            } else {
                args.to_vec()
            };
            if ops::has_exc() {
                return PyVal::NONE;
            }
            if items.is_empty() {
                if let Some(d) = default_v {
                    return d;
                }
                return crate::heap::raise_msg("ValueError", "arg is an empty sequence");
            }
            let mut best = items[0];
            let mut best_key = match key_fn {
                Some(kf) if !kf.is_none() => ops::call_value(kf, &[best], &[]),
                _ => best,
            };
            for &item in &items[1..] {
                let k = match key_fn {
                    Some(kf) if !kf.is_none() => ops::call_value(kf, &[item], &[]),
                    _ => item,
                };
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                let cmp_v =
                    ops::py_cmp(if is_max { ops::CMP_GT } else { ops::CMP_LT }, k, best_key);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if ops::py_truthy(cmp_v) {
                    best = item;
                    best_key = k;
                }
            }
            best
        }
        BuiltinId::Sum => {
            let Some(&iter_v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "sum() missing iterable");
            };
            let start = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "start").map(|(_, v)| *v));
            let iter = ops::py_get_iter(iter_v);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            crate::heap::inc_ref(iter);
            let mut acc = match start {
                None => crate::heap::SumAcc::I128(0),
                Some(s) => {
                    if let Some(n) = crate::heap::as_i64(s) {
                        crate::heap::SumAcc::I128(i128::from(n))
                    } else if let Some(f) = s.as_float() {
                        crate::heap::SumAcc::Float(f)
                    } else {
                        crate::heap::inc_ref(s);
                        crate::heap::SumAcc::Dyn(s)
                    }
                }
            };
            let mut steps: u32 = 0;
            crate::heap::frame_enter();
            loop {
                let item = ops::py_iter_next(iter);
                if ops::has_exc() {
                    crate::heap::frame_exit(PyVal::NONE);
                    crate::heap::dec_ref(iter);
                    if let crate::heap::SumAcc::Dyn(v) = acc {
                        crate::heap::dec_ref(v);
                    }
                    return PyVal::NONE;
                }
                if item == PyVal::STOP_ITER {
                    break;
                }
                crate::ffi::sum_acc_add_val(&mut acc, item);
                if ops::has_exc() {
                    crate::heap::frame_exit(PyVal::NONE);
                    crate::heap::dec_ref(iter);
                    if let crate::heap::SumAcc::Dyn(v) = acc {
                        crate::heap::dec_ref(v);
                    }
                    return PyVal::NONE;
                }
                steps = steps.wrapping_add(1);
                if steps & 1023 == 0 {
                    crate::heap::drain_current_temp_frame();
                }
            }
            crate::heap::frame_exit(PyVal::NONE);
            crate::heap::dec_ref(iter);
            crate::ffi::sum_acc_into_pyval(acc)
        }
        BuiltinId::Int => {
            if args.is_empty() {
                return crate::heap::make_int(0);
            }
            let v = args[0];
            let base = args
                .get(1)
                .and_then(|&b| crate::heap::as_i64(b))
                .or_else(|| {
                    kw.iter()
                        .find(|(k, _)| k == "base")
                        .and_then(|(_, b)| crate::heap::as_i64(*b))
                });
            if base.is_none() {
                let dunder = with_rt(|rt| {
                    if let Some(oid) = v.as_obj() {
                        match &crate::arena::snap(oid) {
                            Some(PyObject::Instance(inst)) => {
                                return rt
                                    .class_lookup(inst.class, "__int__")
                                    .or_else(|| rt.class_lookup(inst.class, "__index__"))
                                    .map(|m| (m, true));
                            }
                            Some(PyObject::NativeObj { attrs, .. }) => {
                                return attrs
                                    .iter()
                                    .find(|(k, _)| k == "__int__")
                                    .or_else(|| attrs.iter().find(|(k, _)| k == "__index__"))
                                    .map(|(_, m)| (*m, false));
                            }
                            _ => {}
                        }
                    }
                    None
                });
                if let Some((m, pass_self)) = dunder {
                    return if pass_self {
                        ops::call_value(m, &[v], &[])
                    } else {
                        ops::call_value(m, &[], &[])
                    };
                }
            }
            (|| {
                if let Some(s) = v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.to_owned_string()),
                        _ => None,
                    }))
                    .flatten()
                }) {
                    let trimmed = s.trim().replace('_', "");
                    let radix = match base {
                        None => 10u32,
                        Some(0) => {
                            let body = trimmed.trim_start_matches(['+', '-']);
                            if body.starts_with("0x") || body.starts_with("0X") {
                                16
                            } else if body.starts_with("0b") || body.starts_with("0B") {
                                2
                            } else if body.starts_with("0o") || body.starts_with("0O") {
                                8
                            } else {
                                10
                            }
                        }
                        Some(b) if (2..=36).contains(&b) => b as u32,
                        Some(_) => {
                            return crate::heap::raise_msg(
                                "ValueError",
                                "int() base must be >= 2 and <= 36",
                            );
                        }
                    };
                    let neg = trimmed.starts_with('-');
                    let mut body = trimmed.trim_start_matches(['+', '-']);
                    if (radix == 16 && (body.starts_with("0x") || body.starts_with("0X")))
                        || (radix == 2 && (body.starts_with("0b") || body.starts_with("0B")))
                        || (radix == 8 && (body.starts_with("0o") || body.starts_with("0O")))
                    {
                        body = &body[2..];
                    }
                    return match BigInt::from_str_radix(body, radix) {
                        Ok(bi) => crate::heap::make_bigint(if neg { -bi } else { bi }),
                        Err(_) => crate::heap::raise_msg(
                            "ValueError",
                            format!("invalid literal for int(): '{s}'"),
                        ),
                    };
                }
                if let Some(bi) = crate::heap::as_bigint(v)
                    && !v.is_float()
                {
                    return crate::heap::make_bigint(bi);
                }
                if let Some(f) = v.as_float() {
                    return crate::heap::make_int(f.trunc() as i64);
                }
                crate::heap::raise_msg("TypeError", "int() argument must be a string or number")
            })()
        }
        BuiltinId::Float => {
            if args.is_empty() {
                return PyVal::from_float(0.0);
            }
            let v = args[0];
            (|| {
                if let Some(f) = crate::heap::as_f64(v) {
                    return PyVal::from_float(f);
                }
                if let Some(s) = v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.to_owned_string()),
                        _ => None,
                    }))
                    .flatten()
                }) {
                    let clean = s.trim().replace('_', "");
                    if let Ok(f) = clean.parse::<f64>() {
                        return PyVal::from_float(f);
                    }
                    return crate::heap::raise_msg(
                        "ValueError",
                        format!("could not convert string to float: '{s}'"),
                    );
                }
                crate::heap::raise_msg("TypeError", "float() argument must be a string or number")
            })()
        }
        BuiltinId::Str => {
            let enc_arg = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v));
            let err_arg = args
                .get(2)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v));
            if enc_arg.is_some() || err_arg.is_some() {
                let Some(&obj) = args.first() else {
                    return crate::heap::make_str("");
                };
                let enc = enc_arg.map_or_else(|| "utf-8".to_owned(), fmt::py_str);
                let err = err_arg.map_or_else(|| "strict".to_owned(), fmt::py_str);
                let bytes = obj.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                });
                let Some(bs) = bytes else {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "decoding to str: need a bytes-like object",
                    );
                };
                return match crate::codecs::decode_bytes(&bs, &enc, &err) {
                    Some(ps) => crate::heap::make_pystr(ps),
                    None => PyVal::NONE,
                };
            }
            if let Some(&v) = args.first() {
                let is_str = v.as_obj().is_some_and(|id| {
                    crate::arena::with_obj(id, |o| matches!(o, PyObject::Str(_))).unwrap_or(false)
                });
                if is_str {
                    return v;
                }
                let s = fmt::py_str(v);
                return crate::heap::make_str(s);
            }
            crate::heap::make_str("")
        }
        BuiltinId::Bool => PyVal::from_bool(args.first().copied().is_some_and(ops::py_truthy)),
        BuiltinId::List => {
            let items = match args.first() {
                Some(&v) => ops::collect_iterable(v),
                None => Vec::new(),
            };
            crate::heap::make_list(items)
        }
        BuiltinId::Tuple => {
            let items = match args.first() {
                Some(&v) => ops::collect_iterable(v),
                None => Vec::new(),
            };
            crate::heap::alloc(PyObject::Tuple(items))
        }
        BuiltinId::Dict => {
            let dict = crate::heap::make_dict_empty();
            if let Some(&src) = args.first() {
                let is_dict = src.as_obj().is_some_and(|id| {
                    crate::arena::with_obj(id, |o| matches!(o, PyObject::Dict(_))).unwrap_or(false)
                });
                if is_dict {
                    ops::py_dict_update(dict, src);
                } else {
                    let kf_raw = ops::py_getattr(src, "keys");
                    let keys_fn = if ops::has_exc() {
                        ops::clear_exc();
                        None
                    } else {
                        Some(kf_raw)
                    };
                    if let Some(kf) = keys_fn {
                        let ks_iter = ops::call_value(kf, &[], &[]);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        let ks = ops::collect_iterable(ks_iter);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        for k in ks {
                            let v = ops::py_getitem(src, k);
                            if ops::has_exc() {
                                return PyVal::NONE;
                            }
                            ops::py_dict_set(dict, k, v);
                            if ops::has_exc() {
                                return PyVal::NONE;
                            }
                        }
                    } else {
                        let pairs = ops::collect_iterable(src);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        for p in pairs {
                            let kv = ops::collect_iterable(p);
                            if ops::has_exc() {
                                return PyVal::NONE;
                            }
                            if kv.len() == 2 {
                                ops::py_dict_set(dict, kv[0], kv[1]);
                                if ops::has_exc() {
                                    return PyVal::NONE;
                                }
                            } else {
                                return crate::heap::raise_msg(
                                    "ValueError",
                                    format!(
                                        "dictionary update sequence element has length {}; 2 is required",
                                        kv.len()
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            for (k, v) in kw {
                let ks = crate::heap::make_str(k.clone());
                ops::py_dict_set(dict, ks, *v);
            }
            dict
        }
        BuiltinId::Set => {
            let set = crate::heap::make_set_empty();
            if let Some(&src) = args.first() {
                ops::py_set_update(set, src);
            }
            set
        }
        BuiltinId::Bytes => {
            if args.is_empty() {
                return crate::heap::alloc(PyObject::Bytes(Vec::new()));
            }
            if let Some(ps) = args[0].as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(s.clone()),
                    _ => None,
                }))
                .flatten()
            }) {
                let enc_arg = args
                    .get(1)
                    .copied()
                    .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v));
                let Some(ev) = enc_arg else {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "string argument without an encoding",
                    );
                };
                let enc = fmt::py_str(ev);
                let err = args
                    .get(2)
                    .copied()
                    .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
                    .map_or_else(|| "strict".to_owned(), fmt::py_str);
                return match crate::codecs::encode_pystr(&ps, &enc, &err) {
                    Some(bs) => crate::heap::alloc(PyObject::Bytes(bs)),
                    None => PyVal::NONE,
                };
            }
            if let Some(bs) = args[0].as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Bytes(b) => Some(b.clone()),
                    _ => None,
                }))
                .flatten()
            }) {
                return crate::heap::alloc(PyObject::Bytes(bs));
            }
            if let Some(n) = crate::heap::as_i64(args[0]) {
                if n < 0 {
                    return crate::heap::raise_msg("ValueError", "negative count");
                }
                return crate::heap::alloc(PyObject::Bytes(vec![0u8; n as usize]));
            }
            let items = ops::collect_iterable(args[0]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let mut bs = Vec::with_capacity(items.len());
            for v in items {
                let Some(n) = crate::heap::as_i64(v) else {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "bytes iterable elements must be integers",
                    );
                };
                if !(0..=255).contains(&n) {
                    return crate::heap::raise_msg("ValueError", "bytes must be in range(0, 256)");
                }
                bs.push(n as u8);
            }
            crate::heap::alloc(PyObject::Bytes(bs))
        }
        BuiltinId::Complex => {
            let r = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            let i = args
                .get(1)
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            crate::heap::alloc(PyObject::Complex(r, i))
        }
        BuiltinId::Chr => {
            let Some(cp) = args.first().and_then(|&v| crate::heap::as_i64(v)) else {
                return crate::heap::raise_msg("TypeError", "chr() requires an integer");
            };
            if !(0..=0x10_FFFF).contains(&cp) {
                return crate::heap::raise_msg("ValueError", "chr() arg not in range(0x110000)");
            }
            let cp = cp as u32;
            if cp < 128 {
                crate::heap::ascii_char_val(cp as u8)
            } else {
                crate::heap::make_pystr(crate::str_storage::PyStr::from_codepoint(cp))
            }
        }
        BuiltinId::Ord => {
            let code = args.first().and_then(|&v| {
                v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) if s.char_len() == 1 => s.codepoint_at(0).map(i64::from),
                        PyObject::Bytes(b) if b.len() == 1 => Some(i64::from(b[0])),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            match code {
                Some(cp) => crate::heap::make_int(cp),
                None => crate::heap::raise_msg("TypeError", "ord() expected a character"),
            }
        }
        BuiltinId::Repr => {
            let r = args.first().map_or_else(String::new, |&v| fmt::py_repr(v));
            crate::heap::make_str(r)
        }
        BuiltinId::Ascii => {
            let r = args.first().map_or_else(String::new, |&v| fmt::py_ascii(v));
            crate::heap::make_str(r)
        }
        BuiltinId::Type => match args.len() {
            1 => with_rt(|rt| rt.type_of(args[0])),
            3 => {
                let name = fmt::py_str(args[0]);
                let bases = ops::collect_iterable(args[1]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                let type_cls = with_rt(|rt| {
                    rt.type_classes
                        .get(&BuiltinType::Type)
                        .copied()
                        .unwrap_or(PyVal::NONE)
                });
                object_model::create_class_from_type(type_cls, &name, &bases, args[2], kw)
            }
            _ => crate::heap::raise_msg("TypeError", "type() takes 1 or 3 arguments"),
        },
        BuiltinId::IsInstance => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "isinstance expected 2 args");
            }
            let inst = args[0];
            let target = args[1];
            fn check_inst(inst: PyVal, target: PyVal, depth: u8) -> Result<bool, ()> {
                if depth > 16 {
                    return Ok(false);
                }
                if let Some(tid) = target.as_obj() {
                    enum TargetKind {
                        Tuple(Vec<PyVal>),
                        NativeCheck(PyVal),
                        MetaCheck(PyVal),
                        MemoryView,
                        Normal,
                    }
                    let kind = crate::arena::with_obj(tid, |o| match o {
                        PyObject::Tuple(elts) => TargetKind::Tuple(elts.clone()),
                        PyObject::NativeObj { attrs, .. } => attrs
                            .iter()
                            .find(|(k, _)| k == "__instancecheck__")
                            .map_or(TargetKind::Normal, |(_, m)| TargetKind::NativeCheck(*m)),
                        PyObject::Class(c) => TargetKind::MetaCheck(c.metaclass),
                        PyObject::BuiltinFn(BuiltinId::MemoryView) => TargetKind::MemoryView,
                        _ => TargetKind::Normal,
                    })
                    .unwrap_or(TargetKind::Normal);
                    match kind {
                        TargetKind::Tuple(elts) => {
                            for t in elts {
                                if check_inst(inst, t, depth + 1)? {
                                    return Ok(true);
                                }
                            }
                            return Ok(false);
                        }
                        TargetKind::NativeCheck(m) => {
                            let r = ops::call_value(m, &[inst], &[]);
                            if ops::has_exc() {
                                return Err(());
                            }
                            return Ok(ops::py_truthy(r));
                        }
                        TargetKind::MetaCheck(meta) => {
                            if let Some(m) =
                                crate::heap::class_lookup_arena(meta, "__instancecheck__")
                            {
                                let r = ops::call_value(m, &[target, inst], &[]);
                                if ops::has_exc() {
                                    return Err(());
                                }
                                return Ok(ops::py_truthy(r));
                            }
                        }
                        TargetKind::MemoryView => {
                            let is_mv = inst.as_obj().is_some_and(|oid| {
                                crate::arena::with_obj(oid, |o| {
                                    matches!(
                                        o,
                                        PyObject::NativeObj { type_name, .. }
                                            if type_name == "memoryview"
                                    )
                                })
                                .unwrap_or(false)
                            });
                            return Ok(is_mv);
                        }
                        TargetKind::Normal => {}
                    }
                }
                let obj_ty = with_rt(|rt| rt.type_of(inst));
                Ok(crate::heap::is_subclass_arena(obj_ty, target))
            }
            match check_inst(inst, target, 0) {
                Ok(b) => PyVal::from_bool(b),
                Err(()) => PyVal::NONE,
            }
        }
        BuiltinId::IsSubclass => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "issubclass expected 2 args");
            }
            let sub = args[0];
            let target = args[1];
            fn check_sub(sub: PyVal, target: PyVal, depth: u8) -> Result<bool, ()> {
                if depth > 16 {
                    return Ok(false);
                }
                if let Some(tid) = target.as_obj() {
                    enum TargetKind {
                        Tuple(Vec<PyVal>),
                        NativeCheck(PyVal),
                        MetaCheck(PyVal),
                        Normal,
                    }
                    let kind = crate::arena::with_obj(tid, |o| match o {
                        PyObject::Tuple(elts) => TargetKind::Tuple(elts.clone()),
                        PyObject::NativeObj { attrs, .. } => attrs
                            .iter()
                            .find(|(k, _)| k == "__subclasscheck__")
                            .map_or(TargetKind::Normal, |(_, m)| TargetKind::NativeCheck(*m)),
                        PyObject::Class(c) => TargetKind::MetaCheck(c.metaclass),
                        _ => TargetKind::Normal,
                    })
                    .unwrap_or(TargetKind::Normal);
                    match kind {
                        TargetKind::Tuple(elts) => {
                            for t in elts {
                                if check_sub(sub, t, depth + 1)? {
                                    return Ok(true);
                                }
                            }
                            return Ok(false);
                        }
                        TargetKind::NativeCheck(m) => {
                            let r = ops::call_value(m, &[sub], &[]);
                            if ops::has_exc() {
                                return Err(());
                            }
                            return Ok(ops::py_truthy(r));
                        }
                        TargetKind::MetaCheck(meta) => {
                            if let Some(m) =
                                crate::heap::class_lookup_arena(meta, "__subclasscheck__")
                            {
                                let r = ops::call_value(m, &[target, sub], &[]);
                                if ops::has_exc() {
                                    return Err(());
                                }
                                return Ok(ops::py_truthy(r));
                            }
                        }
                        TargetKind::Normal => {}
                    }
                }
                Ok(crate::heap::is_subclass_arena(sub, target))
            }
            match check_sub(sub, target, 0) {
                Ok(b) => PyVal::from_bool(b),
                Err(()) => PyVal::NONE,
            }
        }
        BuiltinId::Enumerate => {
            let Some(&src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "enumerate() missing iterable");
            };
            let start = args
                .get(1)
                .and_then(|&v| crate::heap::as_i64(v))
                .or_else(|| {
                    kw.iter()
                        .find(|(k, _)| k == "start")
                        .and_then(|(_, v)| crate::heap::as_i64(*v))
                })
                .unwrap_or(0);
            let inner = ops::py_get_iter(src);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let Some(iid) = inner.as_obj() else {
                return PyVal::NONE;
            };
            crate::heap::alloc(PyObject::Iterator(PyIter::Enumerate {
                inner: iid,
                count: start,
            }))
        }
        BuiltinId::Zip => {
            let mut inners = Vec::with_capacity(args.len());
            for &a in args {
                let it = ops::py_get_iter(a);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(id) = it.as_obj() {
                    inners.push(id);
                }
            }
            crate::heap::alloc(PyObject::Iterator(PyIter::Zip { inners }))
        }
        BuiltinId::Sorted => {
            let Some(&src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "sorted() missing iterable");
            };
            let key_fn = kw.iter().find(|(k, _)| k == "key").map(|(_, v)| *v);
            let reverse = kw
                .iter()
                .find(|(k, _)| k == "reverse")
                .is_some_and(|(_, v)| ops::py_truthy(*v));
            let items = ops::collect_iterable(src);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let sorted = sort_py_items(items, key_fn, reverse);
            crate::heap::make_list(sorted)
        }
        BuiltinId::Reversed => {
            let Some(&src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "reversed() missing sequence");
            };
            let dunder = (|| {
                if let Some(oid) = src.as_obj()
                    && let Some(PyObject::Instance(inst)) = &crate::arena::snap(oid)
                {
                    return crate::heap::class_lookup_arena(inst.class, "__reversed__");
                }
                None
            })();
            if let Some(m) = dunder {
                return ops::call_value(m, &[src], &[]);
            }
            let dict_rev = (|| {
                let oid = src.as_obj()?;
                let (did, kind) = match &crate::arena::snap(oid) {
                    Some(PyObject::Dict(_)) => (oid, DictViewKind::Keys),
                    Some(PyObject::DictView { dict_id, kind }) => (*dict_id, *kind),
                    _ => return None,
                };
                let (len, sv) = match &crate::arena::snap(did) {
                    Some(PyObject::Dict(d)) => (d.entries.len(), d.size_version),
                    _ => return None,
                };
                Some(crate::heap::alloc(PyObject::Iterator(PyIter::DictIter {
                    dict_id: did,
                    next_idx: len,
                    kind,
                    expected_size_version: sv,
                    reverse: true,
                })))
            })();
            if let Some(it) = dict_rev {
                return it;
            }
            let mut items = ops::collect_iterable(src);
            items.reverse();
            crate::heap::alloc(PyObject::Iterator(PyIter::Seq { items, pos: 0 }))
        }
        BuiltinId::Any => {
            let Some(&src) = args.first() else {
                return PyVal::FALSE;
            };
            let it = ops::py_get_iter(src);
            loop {
                let v = ops::py_iter_next(it);
                if ops::has_exc() || v.is_stop_iter() {
                    return PyVal::FALSE;
                }
                if ops::py_truthy(v) {
                    return PyVal::TRUE;
                }
            }
        }
        BuiltinId::All => {
            let Some(&src) = args.first() else {
                return PyVal::TRUE;
            };
            let it = ops::py_get_iter(src);
            loop {
                let v = ops::py_iter_next(it);
                if ops::has_exc() || v.is_stop_iter() {
                    return PyVal::TRUE;
                }
                if !ops::py_truthy(v) {
                    return PyVal::FALSE;
                }
            }
        }
        BuiltinId::Map => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "map() requires at least 2 args");
            }
            let func = args[0];
            let mut inners = Vec::with_capacity(args.len() - 1);
            for &a in &args[1..] {
                let it = ops::py_get_iter(a);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(id) = it.as_obj() {
                    inners.push(id);
                }
            }
            crate::heap::alloc(PyObject::Iterator(PyIter::Map { func, inners }))
        }
        BuiltinId::Filter => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "filter() requires 2 args");
            }
            let func = if args[0].is_none() {
                None
            } else {
                Some(args[0])
            };
            let it = ops::py_get_iter(args[1]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let Some(inner) = it.as_obj() else {
                return PyVal::NONE;
            };
            crate::heap::alloc(PyObject::Iterator(PyIter::Filter { func, inner }))
        }
        BuiltinId::Pow => {
            if args.len() == 2 {
                ops::py_binop(ops::BINOP_POW, args[0], args[1])
            } else if args.len() == 3 {
                (|| {
                    let (Some(a), Some(b), Some(m)) = (
                        crate::heap::as_bigint(args[0]),
                        crate::heap::as_bigint(args[1]),
                        crate::heap::as_bigint(args[2]),
                    ) else {
                        return crate::heap::raise_msg("TypeError", "pow() 3-arg requires ints");
                    };
                    if m.is_zero() {
                        return crate::heap::raise_msg(
                            "ValueError",
                            "pow() 3rd argument cannot be 0",
                        );
                    }
                    crate::heap::make_bigint(a.modpow(&b, &m))
                })()
            } else {
                crate::heap::raise_msg("TypeError", "pow() expected 2 or 3 args")
            }
        }
        BuiltinId::DivMod => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "divmod() expected 2 args");
            }
            let q = ops::py_binop(ops::BINOP_FLOORDIV, args[0], args[1]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let r = ops::py_binop(ops::BINOP_MOD, args[0], args[1]);
            crate::heap::alloc(PyObject::Tuple(vec![q, r]))
        }
        BuiltinId::Round => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "round() missing argument");
            };
            let ndigits = args
                .get(1)
                .filter(|v| !v.is_none())
                .and_then(|&d| crate::heap::as_i64(d));
            let Some(f) = crate::heap::as_f64(v) else {
                return crate::heap::raise_msg("TypeError", "round() requires number");
            };
            if let Some(nd) = ndigits {
                let scale = 10f64.powi(nd as i32);
                let r = (f * scale).round_ties_even() / scale;
                if v.is_float() {
                    PyVal::from_float(r)
                } else {
                    crate::heap::make_int(r as i64)
                }
            } else {
                let r = f.round_ties_even() as i64;
                crate::heap::make_int(r)
            }
        }
        BuiltinId::Hex => {
            let Some(bi) = args.first().and_then(|&v| crate::heap::as_bigint(v)) else {
                return crate::heap::raise_msg("TypeError", "hex() requires int");
            };
            let s = if bi.is_negative() {
                format!("-0x{:x}", -bi)
            } else {
                format!("0x{bi:x}")
            };
            crate::heap::make_str(s)
        }
        BuiltinId::Bin => {
            let Some(bi) = args.first().and_then(|&v| crate::heap::as_bigint(v)) else {
                return crate::heap::raise_msg("TypeError", "bin() requires int");
            };
            let s = if bi.is_negative() {
                format!("-0b{:b}", -bi)
            } else {
                format!("0b{bi:b}")
            };
            crate::heap::make_str(s)
        }
        BuiltinId::Oct => {
            let Some(bi) = args.first().and_then(|&v| crate::heap::as_bigint(v)) else {
                return crate::heap::raise_msg("TypeError", "oct() requires int");
            };
            let s = if bi.is_negative() {
                format!("-0o{:o}", -bi)
            } else {
                format!("0o{bi:o}")
            };
            crate::heap::make_str(s)
        }
        BuiltinId::Hash => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "hash() takes exactly one argument");
            };
            match dict_storage::py_hash_u64(v) {
                Some(h) => crate::heap::make_int(h as i64),
                None => PyVal::NONE,
            }
        }
        BuiltinId::Id => {
            let bits = args.first().map_or(0, |v| v.to_bits());
            crate::heap::make_int((bits & 0x7FFF_FFFF_FFFF) as i64)
        }
        BuiltinId::GetAttr => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "getattr expected 2 or 3 args");
            }
            let name = fmt::py_str(args[1]);
            let v = ops::py_getattr(args[0], &name);
            if ops::has_exc()
                && let Some(&default) = args.get(2)
            {
                ops::clear_exc();
                return default;
            }
            v
        }
        BuiltinId::SetAttr => {
            if args.len() < 3 {
                return crate::heap::raise_msg("TypeError", "setattr expected 3 args");
            }
            let name = fmt::py_str(args[1]);
            ops::py_setattr(args[0], &name, args[2]);
            PyVal::NONE
        }
        BuiltinId::HasAttr => {
            if args.len() < 2 {
                return PyVal::FALSE;
            }
            let name = fmt::py_str(args[1]);
            let _ = ops::py_getattr(args[0], &name);
            if ops::has_exc() {
                ops::clear_exc();
                PyVal::FALSE
            } else {
                PyVal::TRUE
            }
        }
        BuiltinId::Callable => {
            let Some(&v) = args.first() else {
                return PyVal::FALSE;
            };
            let ok = v.as_obj().is_some_and(|id| match &crate::arena::snap(id) {
                Some(PyObject::Func(_))
                | Some(PyObject::BuiltinFn(_))
                | Some(PyObject::BoundMethod { .. })
                | Some(PyObject::BuiltinMethod { .. })
                | Some(PyObject::Class(_))
                | Some(PyObject::WeakRef { .. }) => true,
                Some(PyObject::Instance(inst)) => {
                    crate::heap::class_lookup_arena(inst.class, "__call__").is_some()
                }
                _ => false,
            });
            PyVal::from_bool(ok)
        }
        BuiltinId::Iter => match args.first() {
            Some(&v) => ops::py_get_iter(v),
            None => crate::heap::raise_msg("TypeError", "iter() expected at least 1 arg"),
        },
        BuiltinId::Next => {
            let Some(&it) = args.first() else {
                return crate::heap::raise_msg("TypeError", "next() expected 1 or 2 args");
            };
            coro::set_last_stop_value(PyVal::NONE);
            let v = ops::py_iter_next(it);
            if v.is_stop_iter() {
                if let Some(&default) = args.get(1) {
                    return default;
                }
                return coro::raise_stop_iteration(coro::last_stop_value());
            }
            v
        }
        // Math builtins
        BuiltinId::MathSqrt => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if x < 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            PyVal::from_float(x.sqrt())
        }
        BuiltinId::MathSin => math_trig(args, f64::sin),
        BuiltinId::MathCos => math_trig(args, f64::cos),
        BuiltinId::MathTan => math_trig(args, f64::tan),
        BuiltinId::MathFabs => math_unary(args, f64::abs),
        BuiltinId::MathExp => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let r = x.exp();
            if x.is_finite() && r.is_infinite() {
                return crate::heap::raise_msg("OverflowError", "math range error");
            }
            PyVal::from_float(r)
        }
        BuiltinId::MathLog2 => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if x <= 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            PyVal::from_float(x.log2())
        }
        BuiltinId::MathLog10 => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if x <= 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            PyVal::from_float(x.log10())
        }
        BuiltinId::MathLog => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if x <= 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            if let Some(base) = args.get(1).and_then(|&v| crate::heap::as_f64(v)) {
                if base <= 0.0 {
                    return crate::heap::raise_msg("ValueError", "math domain error");
                }
                PyVal::from_float(x.log(base))
            } else {
                PyVal::from_float(x.ln())
            }
        }
        BuiltinId::MathFloor => math_floor_ceil(args, false),
        BuiltinId::MathCeil => math_floor_ceil(args, true),
        BuiltinId::MathPow => {
            if args.len() != 2 {
                return crate::heap::raise_msg("TypeError", "pow expected 2 arguments");
            }
            let Some(a) = crate::heap::as_f64(args[0]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let Some(b) = crate::heap::as_f64(args[1]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if a == 0.0 && b < 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            if a < 0.0 && a.is_finite() && b.is_finite() && b.fract() != 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            let r = a.powf(b);
            if a.is_finite() && b.is_finite() && r.is_infinite() {
                return crate::heap::raise_msg("OverflowError", "math range error");
            }
            PyVal::from_float(r)
        }
        BuiltinId::MathHypot => {
            let mut max_val = 0.0f64;
            let mut has_inf = false;
            let mut has_nan = false;
            let mut coords = Vec::with_capacity(args.len());
            for &arg in args {
                let Some(v) = crate::heap::as_f64(arg) else {
                    return crate::heap::raise_msg("TypeError", "must be real number");
                };
                let av = v.abs();
                if av.is_infinite() {
                    has_inf = true;
                } else if av.is_nan() {
                    has_nan = true;
                } else if av > max_val {
                    max_val = av;
                }
                coords.push(av);
            }
            if has_inf {
                return PyVal::from_float(f64::INFINITY);
            }
            if has_nan {
                return PyVal::from_float(f64::NAN);
            }
            if coords.len() == 2 {
                return PyVal::from_float(coords[0].hypot(coords[1]));
            }
            if max_val == 0.0 {
                return PyVal::from_float(0.0);
            }
            let mut sum = 0.0f64;
            for c in coords {
                let sc = c / max_val;
                sum += sc * sc;
            }
            PyVal::from_float(max_val * sum.sqrt())
        }
        BuiltinId::MathFma => {
            if args.len() != 3 {
                return crate::heap::raise_msg("TypeError", "fma expected 3 arguments");
            }
            let Some(x) = crate::heap::as_f64(args[0]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let Some(y) = crate::heap::as_f64(args[1]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let Some(z) = crate::heap::as_f64(args[2]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let r = x.mul_add(y, z);
            if r.is_nan() && !x.is_nan() && !y.is_nan() && !z.is_nan() {
                return crate::heap::raise_msg("ValueError", "invalid operation in fma");
            }
            if r.is_infinite() && x.is_finite() && y.is_finite() && z.is_finite() {
                return crate::heap::raise_msg("OverflowError", "overflow in fma");
            }
            PyVal::from_float(r)
        }
        BuiltinId::MathGcd => {
            let mut g = BigInt::zero();
            for &arg in args {
                let Some(bi) = crate::heap::as_bigint(arg) else {
                    return crate::heap::raise_msg("TypeError", "gcd() requires ints");
                };
                g = bigint_gcd(g, bi.abs());
            }
            crate::heap::make_bigint(g)
        }
        BuiltinId::MathFactorial => {
            let Some(n) = args.first().and_then(|&v| crate::heap::as_i64(v)) else {
                return crate::heap::raise_msg("TypeError", "factorial() requires int");
            };
            if n < 0 {
                return crate::heap::raise_msg(
                    "ValueError",
                    "factorial() not defined for negative values",
                );
            }
            let mut acc = BigInt::from(1);
            for k in 2..=n {
                acc *= k;
            }
            crate::heap::make_bigint(acc)
        }
        BuiltinId::MathIsNan => {
            let x = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            PyVal::from_bool(x.is_nan())
        }
        BuiltinId::MathIsInf => {
            let x = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            PyVal::from_bool(x.is_infinite())
        }
        BuiltinId::MathIsFinite => {
            let x = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            PyVal::from_bool(x.is_finite())
        }
        BuiltinId::TimePerfCounter => {
            thread_local! {
                static START: Instant = Instant::now();
            }
            let secs = START.with(|s| s.elapsed().as_secs_f64());
            PyVal::from_float(secs)
        }
        BuiltinId::TimeTime => {
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64());
            PyVal::from_float(secs)
        }
        BuiltinId::TimeSleep => {
            let secs = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            if secs > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(secs));
            }
            PyVal::NONE
        }
        BuiltinId::FunctoolsReduce => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "reduce() requires 2 or 3 args");
            }
            let func = args[0];
            let items = ops::collect_iterable(args[1]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let mut iter = items.into_iter();
            let mut acc = if let Some(&init) = args.get(2) {
                init
            } else if let Some(first) = iter.next() {
                first
            } else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "reduce() of empty iterable with no initial value",
                );
            };
            for item in iter {
                acc = ops::call_value(func, &[acc, item], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            acc
        }
        // Phase 6: GC builtins
        BuiltinId::GcCollect => {
            let collected = gc::gc_collect();
            crate::heap::make_int(collected)
        }
        BuiltinId::GcEnable => {
            crate::heap::set_gc_enabled(true);
            PyVal::NONE
        }
        BuiltinId::GcDisable => {
            crate::heap::set_gc_enabled(false);
            PyVal::NONE
        }
        BuiltinId::GcIsEnabled => PyVal::from_bool(crate::heap::gc_is_enabled()),
        BuiltinId::GcGetCount => {
            let (_, _, live) = crate::arena::aggregate_stats();
            let a = crate::heap::make_int(crate::arena::allocs_since_gc() as i64);
            let b = crate::heap::make_int(live as i64);
            let c = crate::heap::make_int(crate::arena::total_slot_capacity() as i64);
            crate::heap::alloc(PyObject::Tuple(vec![a, b, c]))
        }
        BuiltinId::GcGetStats => {
            let (_, freed, live) = crate::arena::aggregate_stats();
            let k_col = crate::heap::make_str("collections");
            let v_col = crate::heap::make_int(crate::heap::gc_collections() as i64);
            let k_cld = crate::heap::make_str("collected");
            let v_cld = crate::heap::make_int(crate::heap::gc_collected() as i64);
            let k_live = crate::heap::make_str("live_objects");
            let v_live = crate::heap::make_int(live as i64);
            let k_slots = crate::heap::make_str("slots");
            let v_slots = crate::heap::make_int(crate::arena::total_slot_capacity() as i64);
            let k_freed = crate::heap::make_str("freed");
            let v_freed = crate::heap::make_int(freed as i64);
            let d = crate::heap::make_dict_fast(vec![
                (k_col, v_col),
                (k_cld, v_cld),
                (k_live, v_live),
                (k_slots, v_slots),
                (k_freed, v_freed),
            ]);
            crate::heap::make_list(vec![d])
        }
        // Phase 6: Weakref
        BuiltinId::WeakRefNew => {
            let Some(&target) = args.first() else {
                return crate::heap::raise_msg("TypeError", "ref() expected at least 1 argument");
            };
            if let Some(wr) = crate::hooks::try_foreign_weakref(target, args.get(1).copied()) {
                return wr;
            }
            gc::make_weakref(target)
        }
        // Phase 6: Threading & queue
        BuiltinId::ThreadingThread => threading::make_thread(args, kw),
        BuiltinId::ThreadingLock => threading::make_lock(false),
        BuiltinId::ThreadingRLock => threading::make_lock(true),
        BuiltinId::ThreadingEvent => threading::make_event(),
        BuiltinId::ThreadingCurrentIdent => crate::heap::make_int(i64::from(current_tid())),
        BuiltinId::QueueNew => threading::make_queue(),
        // Phase 7: Complete Object Model builtins
        BuiltinId::Property => {
            let get_opt = |idx: usize, key: &str| -> Option<PyVal> {
                args.get(idx)
                    .copied()
                    .or_else(|| kw.iter().find(|(k, _)| k == key).map(|(_, v)| *v))
                    .filter(|v| !v.is_none())
            };
            let fget = get_opt(0, "fget");
            let fset = get_opt(1, "fset");
            let fdel = get_opt(2, "fdel");
            let doc = get_opt(3, "doc");
            crate::heap::alloc(PyObject::Property {
                fget,
                fset,
                fdel,
                doc,
            })
        }
        BuiltinId::ClassMethod => {
            let Some(&f) = args.first() else {
                return crate::heap::raise_msg("TypeError", "classmethod expected 1 argument");
            };
            crate::heap::alloc(PyObject::ClassMethod(f))
        }
        BuiltinId::StaticMethod => {
            let Some(&f) = args.first() else {
                return crate::heap::raise_msg("TypeError", "staticmethod expected 1 argument");
            };
            crate::heap::alloc(PyObject::StaticMethod(f))
        }
        BuiltinId::Super => object_model::make_super(args),
        BuiltinId::DelAttr => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "delattr expected 2 arguments");
            }
            let name = fmt::py_str(args[1]);
            ops::py_delattr(args[0], &name);
            PyVal::NONE
        }
        BuiltinId::Vars => {
            let Some(&obj) = args.first() else {
                return crate::frame::materialize_current_locals();
            };
            ops::py_getattr(obj, "__dict__")
        }
        BuiltinId::Dir => {
            let Some(&obj) = args.first() else {
                let mut names: Vec<String> = with_rt(|rt| rt.globals.keys().cloned().collect());
                names.sort();
                return {
                    let vals: Vec<PyVal> = names.into_iter().map(crate::heap::make_str).collect();
                    crate::heap::make_list(vals)
                };
            };
            let mut names: Vec<String> = with_rt(|rt| {
                let mut set: Vec<String> = Vec::new();
                let mut push_uniq = |s: &str| {
                    if !set.iter().any(|x| x == s) {
                        set.push(s.to_owned());
                    }
                };
                if let Some(id) = obj.as_obj() {
                    match &crate::arena::snap(id) {
                        Some(PyObject::Instance(inst)) => {
                            for k in
                                &crate::heap::with_shapes(|sh| sh.names(inst.shape_id).to_vec())
                            {
                                push_uniq(k);
                            }
                            for m in rt.class_mro(inst.class) {
                                if let Some(cid) = m.as_obj()
                                    && let Some(PyObject::Class(c)) = &crate::arena::snap(cid)
                                {
                                    for (k, _) in c.attrs.as_slice() {
                                        push_uniq(k);
                                    }
                                }
                            }
                        }
                        Some(PyObject::Class(_)) => {
                            for m in rt.class_mro(obj) {
                                if let Some(cid) = m.as_obj()
                                    && let Some(PyObject::Class(c)) = &crate::arena::snap(cid)
                                {
                                    for (k, _) in c.attrs.as_slice() {
                                        push_uniq(k);
                                    }
                                }
                            }
                        }
                        Some(PyObject::Module { attrs, .. }) => {
                            for (k, _) in attrs.as_slice() {
                                push_uniq(k);
                            }
                        }
                        _ => {}
                    }
                }
                set
            });
            names.sort();
            {
                let vals: Vec<PyVal> = names.into_iter().map(crate::heap::make_str).collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinId::Format => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "format() takes 1 or 2 arguments");
            };
            let spec = args.get(1).map_or_else(String::new, |&s| fmt::py_str(s));
            let formatted = fmt::apply_format_spec(v, &spec);
            crate::heap::make_str(formatted)
        }
        BuiltinId::ObjectNew => {
            let Some(&cls) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "object.__new__(): not enough arguments",
                );
            };
            object_model::object_new(cls)
        }
        BuiltinId::ObjectSetAttr => {
            if args.len() != 3 {
                return crate::heap::raise_msg(
                    "TypeError",
                    "object.__setattr__() takes exactly 3 arguments",
                );
            }
            let name = fmt::py_str(args[1]);
            object_model::object_setattr(args[0], &name, args[2]);
            PyVal::NONE
        }
        BuiltinId::TypeNew => {
            if args.len() < 4 {
                return crate::heap::raise_msg(
                    "TypeError",
                    "type.__new__() takes 4 arguments (mcs, name, bases, dict)",
                );
            }
            let mcs = args[0];
            let name = fmt::py_str(args[1]);
            let bases = ops::collect_iterable(args[2]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            object_model::create_class_from_type(mcs, &name, &bases, args[3], kw)
        }
        BuiltinId::TypeCall => {
            let Some(&cls) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "type.__call__() requires a class argument",
                );
            };
            ops::type_call_default(cls, &args[1..], kw)
        }
        BuiltinId::AsyncioRun => coro::asyncio_run(args),
        BuiltinId::AsyncioSleep => coro::asyncio_sleep(args),
        BuiltinId::AsyncioGather => coro::asyncio_gather(args),
        BuiltinId::AsyncioCreateTask => coro::asyncio_create_task(args),
        BuiltinId::ContextVarNew => coro::contextvar_new(args, kw),
        BuiltinId::ContextNew => coro::context_new(),
        BuiltinId::CopyContext => coro::copy_context(),
        BuiltinId::Eval => {
            let Some(&code_or_src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "eval expected at least 1 argument");
            };
            let src = extract_eval_source(code_or_src);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let globals = args.get(1).copied().unwrap_or(PyVal::NONE);
            let locals = args.get(2).copied().unwrap_or(PyVal::NONE);
            crate::hooks::call_eval_hook(&src, crate::hooks::EvalMode::Eval, globals, locals)
        }
        BuiltinId::Exec => {
            let Some(&code_or_src) = args.first() else {
                return crate::heap::raise_msg("TypeError", "exec expected at least 1 argument");
            };
            let src = extract_eval_source(code_or_src);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let globals = args.get(1).copied().unwrap_or(PyVal::NONE);
            let locals = args.get(2).copied().unwrap_or(PyVal::NONE);
            let _ =
                crate::hooks::call_eval_hook(&src, crate::hooks::EvalMode::Exec, globals, locals);
            PyVal::NONE
        }
        BuiltinId::Compile => {
            if args.len() < 3 {
                return crate::heap::raise_msg(
                    "TypeError",
                    "compile() requires source, filename, and mode",
                );
            }
            let source = fmt::py_str(args[0]);
            let filename = fmt::py_str(args[1]);
            let mode = fmt::py_str(args[2]);
            if !matches!(mode.as_str(), "exec" | "eval" | "single") {
                return crate::heap::raise_msg(
                    "ValueError",
                    "compile() mode must be 'exec', 'eval' or 'single'",
                );
            }
            crate::heap::alloc(PyObject::CompiledCode {
                source,
                filename,
                mode,
            })
        }
        BuiltinId::Globals => crate::hooks::live_globals_view(),
        BuiltinId::Locals => crate::frame::materialize_current_locals(),
        BuiltinId::Open => crate::hooks::call_open(args, kw),
        BuiltinId::BuiltinImport => {
            let Some(&name_v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "__import__() missing argument 'name'");
            };
            let name = fmt::py_str(name_v);
            crate::hooks::import_module_full(&name)
        }
        BuiltinId::MemoryView => crate::hooks::call_memoryview(args, kw),
        BuiltinId::SysIntern => {
            let Some(&val) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "sys.intern() takes exactly 1 argument",
                );
            };
            with_rt_mut(|rt| match rt.intern_str(val) {
                Some(interned) => interned,
                None => rt.raise_msg("TypeError", "intern() argument must be str"),
            })
        }
    }
}

fn extract_eval_source(val: PyVal) -> String {
    let compiled = val.as_obj().and_then(|id| {
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::CompiledCode { source, .. } => Some(source.clone()),
            PyObject::Str(s) => Some(s.to_owned_string()),
            _ => None,
        }))
        .flatten()
    });
    if let Some(s) = compiled {
        return s;
    }
    {
        crate::heap::raise_msg("TypeError", "arg 1 must be a string, bytes or code object");
    };
    String::new()
}

fn math_unary(args: &[PyVal], f: fn(f64) -> f64) -> PyVal {
    let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
        return crate::heap::raise_msg("TypeError", "must be real number");
    };
    PyVal::from_float(f(x))
}

fn math_trig(args: &[PyVal], f: fn(f64) -> f64) -> PyVal {
    let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
        return crate::heap::raise_msg("TypeError", "must be real number");
    };
    if x.is_infinite() {
        return crate::heap::raise_msg("ValueError", "math domain error");
    }
    PyVal::from_float(f(x))
}

fn math_floor_ceil(args: &[PyVal], is_ceil: bool) -> PyVal {
    let Some(&v) = args.first() else {
        return crate::heap::raise_msg("TypeError", "expected 1 argument");
    };
    if let Some(i) = v.as_inline_int() {
        return crate::heap::make_int(i);
    }
    if let Some(b) = v.as_bool() {
        return crate::heap::make_int(i64::from(b));
    }
    if let Some(oid) = v.as_obj()
        && let Some(bi) = crate::arena::with_obj(oid, |o| match o {
            PyObject::BigInt(n) => Some(n.clone()),
            _ => None,
        })
        .flatten()
    {
        return crate::heap::make_bigint(bi);
    }
    let Some(x) = crate::heap::as_f64(v) else {
        return crate::heap::raise_msg("TypeError", "must be real number");
    };
    if x.is_nan() {
        return crate::heap::raise_msg("ValueError", "cannot convert float NaN to integer");
    }
    if x.is_infinite() {
        return crate::heap::raise_msg("OverflowError", "cannot convert float infinity to integer");
    }
    let r = if is_ceil { x.ceil() } else { x.floor() };
    if r.abs() < 9_007_199_254_740_992.0 {
        return crate::heap::make_int(r as i64);
    }
    let bits = r.to_bits();
    let neg = (bits >> 63) != 0;
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023 - 52;
    let mant = (bits & 0x000f_ffff_ffff_ffff) | (1u64 << 52);
    let mut bi = BigInt::from(mant);
    if exp >= 0 {
        bi <<= exp as usize;
    } else {
        bi >>= (-exp) as usize;
    }
    if neg {
        bi = -bi;
    }
    crate::heap::make_bigint(bi)
}

fn bigint_gcd(mut a: BigInt, mut b: BigInt) -> BigInt {
    while !b.is_zero() {
        let r = &a % &b;
        a = b;
        b = r;
    }
    a
}

fn sort_py_items(items: Vec<PyVal>, key_fn: Option<PyVal>, reverse: bool) -> Vec<PyVal> {
    let mut keyed: Vec<(PyVal, PyVal)> = Vec::with_capacity(items.len());
    for item in items {
        let k = match key_fn {
            Some(kf) if !kf.is_none() => ops::call_value(kf, &[item], &[]),
            _ => item,
        };
        if ops::has_exc() {
            return Vec::new();
        }
        keyed.push((item, k));
    }
    keyed.sort_by(|a, b| {
        let ord = ops::py_order(a.1, b.1).unwrap_or(Ordering::Equal);
        if reverse { ord.reverse() } else { ord }
    });
    keyed.into_iter().map(|(item, _)| item).collect()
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

    let get_pystr = || -> crate::str_storage::PyStr {
        (crate::arena::with_obj(rid, |__o| match __o {
            PyObject::Str(s) => s.clone(),
            _ => crate::str_storage::PyStr::empty(),
        }))
        .unwrap_or(crate::str_storage::PyStr::empty())
    };
    let get_str = || -> String {
        (crate::arena::with_obj(rid, |__o| match __o {
            PyObject::Str(s) => s.to_owned_string(),
            _ => String::new(),
        }))
        .unwrap_or(String::new())
    };
    let arg_pystr = |v: PyVal| -> crate::str_storage::PyStr {
        v.as_obj()
            .and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(s.clone()),
                    _ => None,
                }))
                .flatten()
            })
            .unwrap_or_else(|| crate::str_storage::PyStr::from_string(fmt::py_str(v)))
    };

    match kind {
        // ---------------- str methods ----------------
        BuiltinMethodKind::StrUpper => {
            let s = get_str().to_uppercase();
            crate::heap::make_str(s)
        }
        BuiltinMethodKind::StrLower => {
            let s = get_str().to_lowercase();
            crate::heap::make_str(s)
        }
        BuiltinMethodKind::StrSwapCase => {
            let s = get_str();
            let mut out = String::with_capacity(s.len());
            for ch in s.chars() {
                if ch.is_uppercase() {
                    for lc in ch.to_lowercase() {
                        out.push(lc);
                    }
                } else if ch.is_lowercase() {
                    for uc in ch.to_uppercase() {
                        out.push(uc);
                    }
                } else {
                    out.push(ch);
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrCaseFold => {
            let s = get_str();
            let mut out = String::with_capacity(s.len());
            for ch in s.chars() {
                match ch {
                    '\u{00DF}' | '\u{1E9E}' => out.push_str("ss"),
                    _ => {
                        for lc in ch.to_lowercase() {
                            out.push(lc);
                        }
                    }
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrStrip => {
            let s = get_str();
            let res = match args.first().filter(|v| !v.is_none()) {
                Some(&chars_v) => {
                    let cs: Vec<char> = fmt::py_str(chars_v).chars().collect();
                    s.trim_matches(|c| cs.contains(&c)).to_owned()
                }
                None => s.trim().to_owned(),
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrLStrip => {
            let s = get_str();
            let res = match args.first().filter(|v| !v.is_none()) {
                Some(&chars_v) => {
                    let cs: Vec<char> = fmt::py_str(chars_v).chars().collect();
                    s.trim_start_matches(|c| cs.contains(&c)).to_owned()
                }
                None => s.trim_start().to_owned(),
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrRStrip => {
            let s = get_str();
            let res = match args.first().filter(|v| !v.is_none()) {
                Some(&chars_v) => {
                    let cs: Vec<char> = fmt::py_str(chars_v).chars().collect();
                    s.trim_end_matches(|c| cs.contains(&c)).to_owned()
                }
                None => s.trim_end().to_owned(),
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrSplit => {
            let s = get_str();
            let sep_arg = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "sep").map(|(_, v)| *v))
                .filter(|v| !v.is_none());
            let maxsplit = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "maxsplit").map(|(_, v)| *v))
                .and_then(crate::heap::as_i64)
                .unwrap_or(-1);
            let parts: Vec<String> = match sep_arg {
                Some(sep_v) => {
                    let sep = fmt::py_str(sep_v);
                    if sep.is_empty() {
                        return crate::heap::raise_msg("ValueError", "empty separator");
                    }
                    if maxsplit >= 0 {
                        s.splitn(maxsplit as usize + 1, &sep)
                            .map(str::to_owned)
                            .collect()
                    } else {
                        s.split(&sep).map(str::to_owned).collect()
                    }
                }
                None => {
                    if maxsplit < 0 {
                        s.split_whitespace().map(str::to_owned).collect()
                    } else {
                        let mut out = Vec::new();
                        let mut rest = s.trim_start();
                        for _ in 0..maxsplit {
                            if let Some(pos) = rest.find(char::is_whitespace) {
                                out.push(rest[..pos].to_owned());
                                rest = rest[pos..].trim_start();
                            } else {
                                break;
                            }
                        }
                        if !rest.is_empty() {
                            out.push(rest.to_owned());
                        }
                        out
                    }
                }
            };
            {
                let vals: Vec<PyVal> = parts.into_iter().map(crate::heap::make_str).collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinMethodKind::StrRSplit => {
            let s = get_str();
            let sep_arg = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "sep").map(|(_, v)| *v))
                .filter(|v| !v.is_none());
            let maxsplit = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "maxsplit").map(|(_, v)| *v))
                .and_then(crate::heap::as_i64)
                .unwrap_or(-1);
            let mut parts: Vec<String> = match sep_arg {
                Some(sep_v) => {
                    let sep = fmt::py_str(sep_v);
                    if sep.is_empty() {
                        return crate::heap::raise_msg("ValueError", "empty separator");
                    }
                    if maxsplit >= 0 {
                        s.rsplitn(maxsplit as usize + 1, &sep)
                            .map(str::to_owned)
                            .collect()
                    } else {
                        s.rsplit(&sep).map(str::to_owned).collect()
                    }
                }
                None => {
                    if maxsplit < 0 {
                        s.split_whitespace().rev().map(str::to_owned).collect()
                    } else {
                        let mut out = Vec::new();
                        let mut rest = s.trim_end();
                        for _ in 0..maxsplit {
                            if let Some(pos) = rest.rfind(char::is_whitespace) {
                                let ws_len = rest[pos..].chars().next().map_or(1, char::len_utf8);
                                out.push(rest[pos + ws_len..].to_owned());
                                rest = rest[..pos].trim_end();
                            } else {
                                break;
                            }
                        }
                        if !rest.is_empty() {
                            out.push(rest.to_owned());
                        }
                        out
                    }
                }
            };
            parts.reverse();
            {
                let vals: Vec<PyVal> = parts.into_iter().map(crate::heap::make_str).collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinMethodKind::StrSplitLines => {
            let s = get_str();
            let keepends = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "keepends").map(|(_, v)| *v))
                .is_some_and(ops::py_truthy);
            let mut lines: Vec<String> = Vec::new();
            let bytes = s.as_bytes();
            let mut i = 0;
            let mut start = 0;
            while i < bytes.len() {
                if bytes[i] == b'\r' {
                    let end = i;
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'\n' {
                        i += 1;
                    }
                    lines.push(if keepends {
                        s[start..i].to_owned()
                    } else {
                        s[start..end].to_owned()
                    });
                    start = i;
                } else if bytes[i] == b'\n' {
                    let end = i;
                    i += 1;
                    lines.push(if keepends {
                        s[start..i].to_owned()
                    } else {
                        s[start..end].to_owned()
                    });
                    start = i;
                } else {
                    i += 1;
                }
            }
            if start < bytes.len() {
                lines.push(s[start..].to_owned());
            }
            {
                let vals: Vec<PyVal> = lines.into_iter().map(crate::heap::make_str).collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinMethodKind::StrJoin => {
            let sep = get_pystr();
            let Some(&iter_v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "join() requires an iterable");
            };
            let items = ops::collect_iterable(iter_v);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let mut any_wtf8 = sep.is_wtf8();
            let mut parts: Vec<crate::str_storage::PyStr> = Vec::with_capacity(items.len());
            for item in items {
                let ps = item.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.clone()),
                        _ => None,
                    }))
                    .flatten()
                });
                match ps {
                    Some(p) => {
                        any_wtf8 |= p.is_wtf8();
                        parts.push(p);
                    }
                    None => {
                        return crate::heap::raise_msg(
                            "TypeError",
                            "sequence item: expected str instance",
                        );
                    }
                }
            }
            if any_wtf8 {
                let sep_u = sep.to_codepoints();
                let mut units = Vec::new();
                for (idx, p) in parts.iter().enumerate() {
                    if idx > 0 {
                        units.extend_from_slice(&sep_u);
                    }
                    units.extend(p.to_codepoints());
                }
                return crate::heap::make_pystr(crate::str_storage::PyStr::from_codepoints(units));
            }
            let total_len: usize = parts.iter().map(|p| p.as_str().len()).sum::<usize>()
                + sep
                    .as_str()
                    .len()
                    .saturating_mul(parts.len().saturating_sub(1));
            let mut out = String::with_capacity(total_len);
            for (idx, p) in parts.iter().enumerate() {
                if idx > 0 {
                    out.push_str(sep.as_str());
                }
                out.push_str(p.as_str());
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrReplace => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "replace() requires 2 args");
            }
            let s = get_str();
            let old = fmt::py_str(args[0]);
            let new = fmt::py_str(args[1]);
            let res = match args.get(2).and_then(|&v| crate::heap::as_i64(v)) {
                Some(cnt) if cnt >= 0 => s.replacen(&old, &new, cnt as usize),
                _ => s.replace(&old, &new),
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrStartsWith | BuiltinMethodKind::StrEndsWith => {
            let ps = get_pystr();
            let start = args.get(1).and_then(|&v| crate::heap::as_i64(v));
            let end = args.get(2).and_then(|&v| crate::heap::as_i64(v));
            let (lo, hi) = ps.clamp_search_bounds(start, end);
            if lo > hi {
                return PyVal::FALSE;
            }
            let slice = ps
                .slice_range(Some(lo as i64), Some(hi as i64), Some(1))
                .unwrap_or_default();
            let Some(&target) = args.first() else {
                return PyVal::FALSE;
            };
            let candidates: Vec<String> = if let Some(tid) = target.as_obj() {
                match &crate::arena::snap(tid) {
                    Some(PyObject::Tuple(elts)) => elts
                        .iter()
                        .filter_map(|&e| {
                            e.as_obj().and_then(|id| match &crate::arena::snap(id) {
                                Some(PyObject::Str(s)) => Some(s.to_owned_string()),
                                _ => None,
                            })
                        })
                        .collect(),
                    Some(PyObject::Str(s)) => vec![s.to_owned_string()],
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };
            let hay = slice.as_str();
            let matched = if kind == BuiltinMethodKind::StrStartsWith {
                candidates.iter().any(|p| hay.starts_with(p.as_str()))
            } else {
                candidates.iter().any(|p| hay.ends_with(p.as_str()))
            };
            PyVal::from_bool(matched)
        }
        BuiltinMethodKind::StrFind | BuiltinMethodKind::StrIndex => {
            let ps = get_pystr();
            let sub = args
                .first()
                .map_or_else(crate::str_storage::PyStr::empty, |&v| arg_pystr(v));
            let start = args.get(1).and_then(|&v| crate::heap::as_i64(v));
            let end = args.get(2).and_then(|&v| crate::heap::as_i64(v));
            if let Some(char_pos) = ps.find_sub(&sub, start, end) {
                crate::heap::make_int(char_pos as i64)
            } else if kind == BuiltinMethodKind::StrIndex {
                crate::heap::raise_msg("ValueError", "substring not found")
            } else {
                crate::heap::make_int(-1)
            }
        }
        BuiltinMethodKind::StrRFind | BuiltinMethodKind::StrRIndex => {
            let ps = get_pystr();
            let sub = args
                .first()
                .map_or_else(crate::str_storage::PyStr::empty, |&v| arg_pystr(v));
            let start = args.get(1).and_then(|&v| crate::heap::as_i64(v));
            let end = args.get(2).and_then(|&v| crate::heap::as_i64(v));
            if let Some(char_pos) = ps.rfind_sub(&sub, start, end) {
                crate::heap::make_int(char_pos as i64)
            } else if kind == BuiltinMethodKind::StrRIndex {
                crate::heap::raise_msg("ValueError", "substring not found")
            } else {
                crate::heap::make_int(-1)
            }
        }
        BuiltinMethodKind::StrCount => {
            let ps = get_pystr();
            let sub = args
                .first()
                .map_or_else(crate::str_storage::PyStr::empty, |&v| arg_pystr(v));
            let start = args.get(1).and_then(|&v| crate::heap::as_i64(v));
            let end = args.get(2).and_then(|&v| crate::heap::as_i64(v));
            crate::heap::make_int(ps.count_sub(&sub, start, end) as i64)
        }
        BuiltinMethodKind::StrIsDigit | BuiltinMethodKind::StrIsDecimal => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
        }
        BuiltinMethodKind::StrIsNumeric => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(char::is_numeric))
        }
        BuiltinMethodKind::StrIsAlpha => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(char::is_alphabetic))
        }
        BuiltinMethodKind::StrIsAlnum => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(char::is_alphanumeric))
        }
        BuiltinMethodKind::StrIsSpace => {
            let s = get_str();
            PyVal::from_bool(!s.is_empty() && s.chars().all(char::is_whitespace))
        }
        BuiltinMethodKind::StrIsAscii => {
            let ps = get_pystr();
            PyVal::from_bool(ps.is_ascii())
        }
        BuiltinMethodKind::StrIsIdentifier => {
            let s = get_str();
            let mut chars = s.chars();
            let ok = match chars.next() {
                Some(first) => {
                    (first == '_' || first.is_alphabetic())
                        && chars.all(|c| c == '_' || c.is_alphanumeric())
                }
                None => false,
            };
            PyVal::from_bool(ok)
        }
        BuiltinMethodKind::StrIsLower => {
            let s = get_str();
            let mut has_cased = false;
            let mut ok = true;
            for c in s.chars() {
                if c.is_uppercase() {
                    ok = false;
                    break;
                }
                if c.is_lowercase() {
                    has_cased = true;
                }
            }
            PyVal::from_bool(ok && has_cased)
        }
        BuiltinMethodKind::StrIsUpper => {
            let s = get_str();
            let mut has_cased = false;
            let mut ok = true;
            for c in s.chars() {
                if c.is_lowercase() {
                    ok = false;
                    break;
                }
                if c.is_uppercase() {
                    has_cased = true;
                }
            }
            PyVal::from_bool(ok && has_cased)
        }
        BuiltinMethodKind::StrIsTitle => {
            let s = get_str();
            let mut prev_cased = false;
            let mut has_cased = false;
            let mut ok = true;
            for c in s.chars() {
                if c.is_uppercase() {
                    if prev_cased {
                        ok = false;
                        break;
                    }
                    prev_cased = true;
                    has_cased = true;
                } else if c.is_lowercase() {
                    if !prev_cased {
                        ok = false;
                        break;
                    }
                    has_cased = true;
                } else {
                    prev_cased = false;
                }
            }
            PyVal::from_bool(ok && has_cased)
        }
        BuiltinMethodKind::StrIsPrintable => {
            let ps = get_pystr();
            if ps.is_wtf8() {
                return PyVal::FALSE;
            }
            let ok = ps
                .as_str()
                .chars()
                .all(|c| c == ' ' || (!c.is_control() && !c.is_whitespace()));
            PyVal::from_bool(ok)
        }
        BuiltinMethodKind::StrTitle => {
            let s = get_str();
            let mut out = String::with_capacity(s.len());
            let mut prev_cased = false;
            for ch in s.chars() {
                if ch.is_alphabetic() {
                    if prev_cased {
                        for lc in ch.to_lowercase() {
                            out.push(lc);
                        }
                    } else {
                        for uc in ch.to_uppercase() {
                            out.push(uc);
                        }
                    }
                    prev_cased = true;
                } else {
                    out.push(ch);
                    prev_cased = false;
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrCapitalize => {
            let s = get_str();
            let mut chars = s.chars();
            let mut out = String::with_capacity(s.len());
            if let Some(first) = chars.next() {
                for uc in first.to_uppercase() {
                    out.push(uc);
                }
                for rest in chars {
                    for lc in rest.to_lowercase() {
                        out.push(lc);
                    }
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrRemovePrefix => {
            let s = get_str();
            let pfx = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let res = s.strip_prefix(&pfx).unwrap_or(&s).to_owned();
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrRemoveSuffix => {
            let s = get_str();
            let sfx = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let res = s.strip_suffix(&sfx).unwrap_or(&s).to_owned();
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrPartition => {
            let s = get_str();
            let sep = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            if sep.is_empty() {
                return crate::heap::raise_msg("ValueError", "empty separator");
            }
            let (a, b, c) = match s.find(&sep) {
                Some(pos) => (
                    s[..pos].to_owned(),
                    sep.clone(),
                    s[pos + sep.len()..].to_owned(),
                ),
                None => (s, String::new(), String::new()),
            };
            {
                let va = crate::heap::make_str(a);
                let vb = crate::heap::make_str(b);
                let vc = crate::heap::make_str(c);
                crate::heap::alloc(PyObject::Tuple(vec![va, vb, vc]))
            }
        }
        BuiltinMethodKind::StrRPartition => {
            let s = get_str();
            let sep = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            if sep.is_empty() {
                return crate::heap::raise_msg("ValueError", "empty separator");
            }
            let (a, b, c) = match s.rfind(&sep) {
                Some(pos) => (
                    s[..pos].to_owned(),
                    sep.clone(),
                    s[pos + sep.len()..].to_owned(),
                ),
                None => (String::new(), String::new(), s),
            };
            {
                let va = crate::heap::make_str(a);
                let vb = crate::heap::make_str(b);
                let vc = crate::heap::make_str(c);
                crate::heap::alloc(PyObject::Tuple(vec![va, vb, vc]))
            }
        }
        BuiltinMethodKind::StrCenter
        | BuiltinMethodKind::StrLJust
        | BuiltinMethodKind::StrRJust => {
            let ps = get_pystr();
            let width = args
                .first()
                .and_then(|&v| crate::heap::as_i64(v))
                .unwrap_or(0)
                .max(0) as usize;
            let fill = match args.get(1) {
                Some(&fv) => {
                    let fs = fmt::py_str(fv);
                    let mut fc = fs.chars();
                    match (fc.next(), fc.next()) {
                        (Some(ch), None) => ch,
                        _ => {
                            return crate::heap::raise_msg(
                                "TypeError",
                                "The fill character must be exactly one character long",
                            );
                        }
                    }
                }
                None => ' ',
            };
            let len = ps.char_len();
            if width <= len {
                return recv;
            }
            let pad = width - len;
            let s = ps.as_str();
            let res = match kind {
                BuiltinMethodKind::StrLJust => {
                    let mut out = String::with_capacity(s.len() + pad * fill.len_utf8());
                    out.push_str(s);
                    for _ in 0..pad {
                        out.push(fill);
                    }
                    out
                }
                BuiltinMethodKind::StrRJust => {
                    let mut out = String::with_capacity(s.len() + pad * fill.len_utf8());
                    for _ in 0..pad {
                        out.push(fill);
                    }
                    out.push_str(s);
                    out
                }
                _ => {
                    // CPython center: extra pad char goes on left when width is odd and len is even.
                    let left = pad / 2 + usize::from(pad % 2 == 1 && width % 2 == 1);
                    let right = pad - left;
                    let mut out = String::with_capacity(s.len() + pad * fill.len_utf8());
                    for _ in 0..left {
                        out.push(fill);
                    }
                    out.push_str(s);
                    for _ in 0..right {
                        out.push(fill);
                    }
                    out
                }
            };
            crate::heap::make_str(res)
        }
        BuiltinMethodKind::StrZFill => {
            let ps = get_pystr();
            let width = args
                .first()
                .and_then(|&v| crate::heap::as_i64(v))
                .unwrap_or(0)
                .max(0) as usize;
            let len = ps.char_len();
            if width <= len {
                return recv;
            }
            let pad = width - len;
            let s = ps.as_str();
            let mut out = String::with_capacity(s.len() + pad);
            if let Some(rest) = s.strip_prefix('+').or_else(|| s.strip_prefix('-')) {
                out.push(s.as_bytes()[0] as char);
                for _ in 0..pad {
                    out.push('0');
                }
                out.push_str(rest);
            } else {
                for _ in 0..pad {
                    out.push('0');
                }
                out.push_str(s);
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrExpandTabs => {
            let s = get_str();
            let tabsize = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "tabsize").map(|(_, v)| *v))
                .and_then(crate::heap::as_i64)
                .unwrap_or(8);
            let mut out = String::with_capacity(s.len());
            let mut col = 0usize;
            for ch in s.chars() {
                if ch == '\t' {
                    if tabsize > 0 {
                        let ts = tabsize as usize;
                        let spaces = ts - (col % ts);
                        for _ in 0..spaces {
                            out.push(' ');
                        }
                        col += spaces;
                    }
                } else {
                    out.push(ch);
                    if ch == '\n' || ch == '\r' {
                        col = 0;
                    } else {
                        col += 1;
                    }
                }
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::StrTranslate => {
            let Some(&table) = args.first() else {
                return crate::heap::raise_msg("TypeError", "translate() takes exactly 1 argument");
            };
            let cps = get_pystr().to_codepoints();
            let mut out_units: Vec<u32> = Vec::with_capacity(cps.len());
            for cp in cps {
                let kv = crate::heap::make_int(i64::from(cp));
                let mapped = ops::py_getitem(table, kv);
                if ops::has_exc() {
                    ops::clear_exc();
                    out_units.push(cp);
                    continue;
                }
                if mapped.is_none() {
                    continue; // Delete character
                }
                let replacement = if let Some(n) = crate::heap::as_i64(mapped) {
                    Some(vec![n as u32])
                } else if let Some(mid) = mapped.as_obj()
                    && let Some(PyObject::Str(ms)) = &crate::arena::snap(mid)
                {
                    Some(ms.to_codepoints())
                } else {
                    None
                };
                match replacement {
                    Some(us) => out_units.extend(us),
                    None => {
                        return crate::heap::raise_msg(
                            "TypeError",
                            "character mapping must return integer, None or str",
                        );
                    }
                }
            }
            crate::heap::make_pystr(crate::str_storage::PyStr::from_codepoints(out_units))
        }
        BuiltinMethodKind::StrFormat => {
            let tmpl = get_str();
            let formatted = simple_str_format(&tmpl, args, kw, None);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            crate::heap::make_str(formatted)
        }
        BuiltinMethodKind::StrFormatMap => {
            let tmpl = get_str();
            let Some(&mapping) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "format_map() takes exactly 1 argument",
                );
            };
            let formatted = simple_str_format(&tmpl, &[], &[], Some(mapping));
            if ops::has_exc() {
                return PyVal::NONE;
            }
            crate::heap::make_str(formatted)
        }
        BuiltinMethodKind::StrEncode => {
            let ps = get_pystr();
            let enc = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v))
                .map_or_else(|| "utf-8".to_owned(), fmt::py_str);
            let err = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
                .map_or_else(|| "strict".to_owned(), fmt::py_str);
            match crate::codecs::encode_pystr(&ps, &enc, &err) {
                Some(bs) => crate::heap::alloc(PyObject::Bytes(bs)),
                None => PyVal::NONE,
            }
        }

        // ---------------- list methods ----------------
        BuiltinMethodKind::ListAppend => {
            if let Some(&v) = args.first() {
                {
                    crate::heap::list_push(rid, v);
                };
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListExtend => {
            if let Some(&other) = args.first() {
                ops::py_list_extend(recv, other);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListPop => {
            let idx_arg = args.first().and_then(|&v| crate::heap::as_i64(v));
            let popped = (|| {
                let len = match &crate::arena::snap(rid) {
                    Some(PyObject::List(xs)) => xs.len(),
                    _ => return None,
                };
                if len == 0 {
                    let _ = crate::heap::raise_msg("IndexError", "pop from empty list");
                    return None;
                }
                let mut i = idx_arg.unwrap_or(len as i64 - 1);
                if i < 0 {
                    i += len as i64;
                }
                if i >= 0 && (i as usize) < len {
                    crate::heap::list_remove_at(rid, i as usize)
                } else {
                    let _ = crate::heap::raise_msg("IndexError", "pop index out of range");
                    None
                }
            })();
            if let Some(val) = popped {
                if let Some(id) = val.as_obj()
                    && has_active_temp_frame()
                {
                    push_temp_root(id);
                }
                val
            } else {
                PyVal::NONE
            }
        }
        BuiltinMethodKind::ListInsert => {
            if args.len() >= 2 {
                let idx = crate::heap::as_i64(args[0]).unwrap_or(0);
                let val = args[1];
                let inserted = crate::arena::with_obj_mut(rid, |o| {
                    let PyObject::List(pl) = o else {
                        return false;
                    };
                    if !matches!(pl.storage, crate::list_storage::ListStorage::Dyn(_)) {
                        let vals = match pl.try_to_vals_inline() {
                            Ok(v) => v,
                            Err(raw) => raw.into_iter().map(crate::heap::make_int).collect(),
                        };
                        pl.storage = crate::list_storage::ListStorage::Dyn(vals);
                    }
                    if let crate::list_storage::ListStorage::Dyn(xs) = &mut pl.storage {
                        let len = xs.len() as i64;
                        let pos = if idx < 0 {
                            (len + idx).max(0) as usize
                        } else {
                            (idx as usize).min(xs.len())
                        };
                        xs.insert(pos, val);
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
                if inserted {
                    crate::arena::inc_ref_val(val);
                }
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListRemove => {
            if let Some(&target) = args.first() {
                let xs = crate::heap::list_to_vals(rid).unwrap_or_default();
                if let Some(pos) = xs.iter().position(|&x| ops::py_eq(x, target)) {
                    let removed = crate::heap::list_remove_at(rid, pos);
                    if let Some(old) = removed {
                        dec_ref(old);
                    }
                } else {
                    return crate::heap::raise_msg("ValueError", "list.remove(x): x not in list");
                }
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListReverse => {
            let _ = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::List(xs) = o {
                    xs.reverse();
                }
            });
            PyVal::NONE
        }
        BuiltinMethodKind::ListSort => {
            let key_fn = kw.iter().find(|(k, _)| k == "key").map(|(_, v)| *v);
            let reverse = kw
                .iter()
                .find(|(k, _)| k == "reverse")
                .is_some_and(|(_, v)| ops::py_truthy(*v));
            let xs = crate::heap::list_to_vals(rid).unwrap_or_default();
            let sorted = sort_py_items(xs, key_fn, reverse);
            if !ops::has_exc() {
                let _ = crate::arena::with_obj_mut(rid, |o| {
                    if let PyObject::List(list) = o {
                        *list = crate::list_storage::PyList::from_vals(sorted);
                    }
                });
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListCopy => {
            let cloned = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::List(xs) => xs.clone(),
                _ => crate::list_storage::PyList::new(),
            }))
            .unwrap_or(crate::list_storage::PyList::new());
            crate::heap::alloc_pylist(cloned)
        }
        BuiltinMethodKind::ListClear => {
            let old_ids: Vec<_> = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::List(pl) = o {
                    let ids = match &mut pl.storage {
                        crate::list_storage::ListStorage::Dyn(xs) => {
                            xs.drain(..).filter_map(PyVal::as_obj).collect()
                        }
                        _ => Vec::new(),
                    };
                    pl.clear();
                    ids
                } else {
                    Vec::new()
                }
            })
            .unwrap_or_default();
            if !old_ids.is_empty() {
                dec_ref_many(old_ids);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::ListIndex | BuiltinMethodKind::TupleIndex => {
            let Some(&target) = args.first() else {
                return crate::heap::raise_msg("TypeError", "index() requires 1 arg");
            };
            let xs = if crate::arena::with_obj(rid, |o| matches!(o, PyObject::List(_)))
                .unwrap_or(false)
            {
                crate::heap::list_to_vals(rid).unwrap_or_default()
            } else if let Some(PyObject::Tuple(t)) = &crate::arena::snap(rid) {
                t.clone()
            } else {
                Vec::new()
            };
            if let Some(pos) = xs.iter().position(|&x| ops::py_eq(x, target)) {
                crate::heap::make_int(pos as i64)
            } else {
                crate::heap::raise_msg("ValueError", "value not in sequence")
            }
        }
        BuiltinMethodKind::ListCount | BuiltinMethodKind::TupleCount => {
            let Some(&target) = args.first() else {
                return crate::heap::make_int(0);
            };
            let xs = if crate::arena::with_obj(rid, |o| matches!(o, PyObject::List(_)))
                .unwrap_or(false)
            {
                crate::heap::list_to_vals(rid).unwrap_or_default()
            } else if let Some(PyObject::Tuple(t)) = &crate::arena::snap(rid) {
                t.clone()
            } else {
                Vec::new()
            };
            let c = xs.iter().filter(|&&x| ops::py_eq(x, target)).count() as i64;
            crate::heap::make_int(c)
        }

        // ---------------- dict methods ----------------
        BuiltinMethodKind::DictGet => {
            let Some(&key) = args.first() else {
                return crate::heap::raise_msg("TypeError", "get expected at least 1 argument");
            };
            let default = args.get(1).copied().unwrap_or(PyVal::NONE);
            match dict_storage::dict_get(rid, key) {
                Ok(Some(v)) => v,
                Ok(None) => default,
                Err(_) => PyVal::NONE,
            }
        }
        BuiltinMethodKind::DictKeys => crate::heap::alloc(PyObject::DictView {
            dict_id: rid,
            kind: DictViewKind::Keys,
        }),
        BuiltinMethodKind::DictValues => crate::heap::alloc(PyObject::DictView {
            dict_id: rid,
            kind: DictViewKind::Values,
        }),
        BuiltinMethodKind::DictItems => crate::heap::alloc(PyObject::DictView {
            dict_id: rid,
            kind: DictViewKind::Items,
        }),
        BuiltinMethodKind::DictPop => {
            let Some(&key) = args.first() else {
                return crate::heap::raise_msg("TypeError", "pop expected at least 1 arg");
            };
            match dict_storage::dict_remove(rid, key) {
                Ok(Some(rv)) => {
                    if let Some(id) = rv.as_obj()
                        && has_active_temp_frame()
                    {
                        push_temp_root(id);
                    }
                    rv
                }
                Ok(None) => {
                    if let Some(&def) = args.get(1) {
                        def
                    } else {
                        let ks = fmt::py_repr(key);
                        crate::heap::raise_msg("KeyError", ks)
                    }
                }
                Err(_) => PyVal::NONE,
            }
        }
        BuiltinMethodKind::DictPopItem => {
            let kv = crate::arena::with_obj_mut(rid, |o| match o {
                PyObject::Dict(d) => d.popitem(),
                _ => None,
            })
            .flatten();
            let popped = if let Some((k, v)) = kv {
                let tup = crate::heap::alloc(PyObject::Tuple(vec![k, v]));
                Some((tup, k, v))
            } else {
                crate::heap::raise_msg("KeyError", "popitem(): dictionary is empty");
                None
            };
            if let Some((tup, k, v)) = popped {
                // `rt.alloc(Tuple)` incremented refs for `k` and `v`; release the dict's transferred refs.
                dec_ref(k);
                dec_ref(v);
                tup
            } else {
                PyVal::NONE
            }
        }
        BuiltinMethodKind::DictUpdate => {
            if let Some(&other) = args.first() {
                ops::py_dict_update(recv, other);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            for (k, v) in kw {
                let ks = crate::heap::make_str(k.clone());
                ops::py_dict_set(recv, ks, *v);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::DictSetDefault => {
            let Some(&key) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "setdefault expected at least 1 argument",
                );
            };
            let default = args.get(1).copied().unwrap_or(PyVal::NONE);
            match dict_storage::dict_get(rid, key) {
                Ok(Some(v)) => v,
                Ok(None) => {
                    if dict_storage::dict_set(rid, key, default).is_err() {
                        PyVal::NONE
                    } else {
                        default
                    }
                }
                Err(_) => PyVal::NONE,
            }
        }
        BuiltinMethodKind::DictCopy => {
            let copied = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Dict(d) => d.clone(),
                _ => PyDict::new(),
            }))
            .unwrap_or(PyDict::new());
            crate::heap::alloc(PyObject::Dict(copied))
        }
        BuiltinMethodKind::DictClear => {
            let old_ids: Vec<_> = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::Dict(d) = o {
                    d.clear()
                        .into_iter()
                        .flat_map(|(k, v)| [k.as_obj(), v.as_obj()])
                        .flatten()
                        .collect()
                } else {
                    Vec::new()
                }
            })
            .unwrap_or_default();
            if !old_ids.is_empty() {
                dec_ref_many(old_ids);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::DictViewIsDisjoint => {
            let Some(&other) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "isdisjoint() takes exactly one argument",
                );
            };
            let Some(sid) = dict_storage::materialize_as_set(recv) else {
                return PyVal::NONE;
            };
            PyVal::from_bool(dict_storage::set_isdisjoint_iter(sid, other))
        }

        // ---------------- set methods ----------------
        BuiltinMethodKind::SetAdd => {
            if let Some(&v) = args.first() {
                ops::py_set_add(recv, v);
            }
            PyVal::NONE
        }
        BuiltinMethodKind::SetRemove | BuiltinMethodKind::SetDiscard => {
            if let Some(&target) = args.first() {
                match dict_storage::set_remove(rid, target) {
                    Ok(true) => {}
                    Ok(false) => {
                        if kind == BuiltinMethodKind::SetRemove {
                            let ks = fmt::py_repr(target);
                            return crate::heap::raise_msg("KeyError", ks);
                        }
                    }
                    Err(_) => {}
                }
            }
            PyVal::NONE
        }
        BuiltinMethodKind::SetPop => {
            let popped = crate::arena::with_obj_mut(rid, |o| match o {
                PyObject::Set(s) => s.pop(),
                _ => None,
            })
            .flatten();
            if popped.is_none() {
                crate::heap::raise_msg("KeyError", "pop from an empty set");
            }
            if let Some(v) = popped {
                if let Some(id) = v.as_obj()
                    && has_active_temp_frame()
                {
                    push_temp_root(id);
                }
                v
            } else {
                PyVal::NONE
            }
        }
        BuiltinMethodKind::SetUpdate => {
            for &a in args {
                ops::py_set_update(recv, a);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            PyVal::NONE
        }
        BuiltinMethodKind::SetUnion => {
            let base = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Set(s) => s.clone(),
                _ => PySet::new(),
            }))
            .unwrap_or(PySet::new());
            let out = crate::heap::alloc(PyObject::Set(base));
            for &a in args {
                ops::py_set_update(out, a);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            out
        }
        BuiltinMethodKind::SetIntersection => {
            let mut cur_id = rid;
            let mut cur_val = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Set(s) => Some(s.clone()),
                _ => None,
            }))
            .flatten()
            .map(|s| crate::heap::alloc(PyObject::Set(s)))
            .unwrap_or_else(crate::heap::make_set_empty);
            if let Some(id) = cur_val.as_obj() {
                cur_id = id;
            }
            for &a in args {
                let Some(oid) = dict_storage::materialize_as_set(a) else {
                    return PyVal::NONE;
                };
                cur_val = dict_storage::set_binop(ops::BINOP_BITAND, cur_id, oid);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(id) = cur_val.as_obj() {
                    cur_id = id;
                }
            }
            cur_val
        }
        BuiltinMethodKind::SetDifference => {
            let mut cur_id = rid;
            let mut cur_val = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Set(s) => Some(s.clone()),
                _ => None,
            }))
            .flatten()
            .map(|s| crate::heap::alloc(PyObject::Set(s)))
            .unwrap_or_else(crate::heap::make_set_empty);
            if let Some(id) = cur_val.as_obj() {
                cur_id = id;
            }
            for &a in args {
                let Some(oid) = dict_storage::materialize_as_set(a) else {
                    return PyVal::NONE;
                };
                cur_val = dict_storage::set_binop(ops::BINOP_SUB, cur_id, oid);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if let Some(id) = cur_val.as_obj() {
                    cur_id = id;
                }
            }
            cur_val
        }
        BuiltinMethodKind::SetSymmetricDifference => {
            let Some(&a) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "symmetric_difference() takes exactly one argument",
                );
            };
            let Some(oid) = dict_storage::materialize_as_set(a) else {
                return PyVal::NONE;
            };
            dict_storage::set_binop(ops::BINOP_BITXOR, rid, oid)
        }
        BuiltinMethodKind::SetIsSubset => {
            let Some(&a) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "issubset() takes exactly one argument",
                );
            };
            let Some(oid) = dict_storage::materialize_as_set(a) else {
                return PyVal::NONE;
            };
            PyVal::from_bool(dict_storage::set_issubset(rid, oid))
        }
        BuiltinMethodKind::SetIsSuperset => {
            let Some(&a) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "issuperset() takes exactly one argument",
                );
            };
            let Some(oid) = dict_storage::materialize_as_set(a) else {
                return PyVal::NONE;
            };
            PyVal::from_bool(dict_storage::set_issubset(oid, rid))
        }
        BuiltinMethodKind::SetIsDisjoint => {
            let Some(&a) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "isdisjoint() takes exactly one argument",
                );
            };
            PyVal::from_bool(dict_storage::set_isdisjoint_iter(rid, a))
        }
        BuiltinMethodKind::SetCopy => {
            let copied = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Set(s) => s.clone(),
                _ => PySet::new(),
            }))
            .unwrap_or(PySet::new());
            crate::heap::alloc(PyObject::Set(copied))
        }
        BuiltinMethodKind::SetClear => {
            let old_ids: Vec<_> = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::Set(s) = o {
                    s.clear().into_iter().filter_map(PyVal::as_obj).collect()
                } else {
                    Vec::new()
                }
            })
            .unwrap_or_default();
            if !old_ids.is_empty() {
                dec_ref_many(old_ids);
            }
            PyVal::NONE
        }

        // ---------------- bytes methods ----------------
        BuiltinMethodKind::BytesDecode => {
            let bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let enc = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v))
                .map_or_else(|| "utf-8".to_owned(), fmt::py_str);
            let err = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
                .map_or_else(|| "strict".to_owned(), fmt::py_str);
            match crate::codecs::decode_bytes(&bs, &enc, &err) {
                Some(ps) => crate::heap::make_pystr(ps),
                None => PyVal::NONE,
            }
        }
        BuiltinMethodKind::BytesHex => {
            let bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let sep = args.first().map(|&v| fmt::py_str(v));
            let bps = args
                .get(1)
                .and_then(|&v| crate::heap::as_i64(v))
                .unwrap_or(1);
            let mut out = String::with_capacity(bs.len() * 2 + bs.len());
            let step = bps.unsigned_abs().max(1) as usize;
            let len = bs.len();
            for (idx, &b) in bs.iter().enumerate() {
                if let Some(ref sp) = sep
                    && idx > 0
                {
                    let insert_sep = if bps > 0 {
                        (len - idx).is_multiple_of(step)
                    } else {
                        idx.is_multiple_of(step)
                    };
                    if insert_sep {
                        out.push_str(sp);
                    }
                }
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::BytesUpper => {
            let mut bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            bs.make_ascii_uppercase();
            crate::heap::alloc(PyObject::Bytes(bs))
        }
        BuiltinMethodKind::BytesLower => {
            let mut bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            bs.make_ascii_lowercase();
            crate::heap::alloc(PyObject::Bytes(bs))
        }
        BuiltinMethodKind::BytesStrip
        | BuiltinMethodKind::BytesLStrip
        | BuiltinMethodKind::BytesRStrip => {
            let bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let chars: Option<Vec<u8>> = args.first().filter(|v| !v.is_none()).and_then(|&v| {
                v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            let is_match = |b: u8| match &chars {
                Some(cs) => cs.contains(&b),
                None => b.is_ascii_whitespace(),
            };
            let mut lo = 0usize;
            let mut hi = bs.len();
            if matches!(
                kind,
                BuiltinMethodKind::BytesStrip | BuiltinMethodKind::BytesLStrip
            ) {
                while lo < hi && is_match(bs[lo]) {
                    lo += 1;
                }
            }
            if matches!(
                kind,
                BuiltinMethodKind::BytesStrip | BuiltinMethodKind::BytesRStrip
            ) {
                while hi > lo && is_match(bs[hi - 1]) {
                    hi -= 1;
                }
            }
            crate::heap::alloc(PyObject::Bytes(bs[lo..hi].to_vec()))
        }
        BuiltinMethodKind::BytesSplit | BuiltinMethodKind::BytesRSplit => {
            let bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let maxsplit = args
                .get(1)
                .and_then(|&v| crate::heap::as_i64(v))
                .unwrap_or(-1);
            let sep: Option<Vec<u8>> = args.first().filter(|v| !v.is_none()).and_then(|&v| {
                v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            let mut parts: Vec<Vec<u8>> = Vec::new();
            match sep {
                Some(sp) => {
                    if sp.is_empty() {
                        return crate::heap::raise_msg("ValueError", "empty separator");
                    }
                    if kind == BuiltinMethodKind::BytesSplit {
                        let mut cur = bs.as_slice();
                        let mut splits = 0i64;
                        while maxsplit < 0 || splits < maxsplit {
                            if let Some(pos) =
                                cur.windows(sp.len()).position(|w| w == sp.as_slice())
                            {
                                parts.push(cur[..pos].to_vec());
                                cur = &cur[pos + sp.len()..];
                                splits += 1;
                            } else {
                                break;
                            }
                        }
                        parts.push(cur.to_vec());
                    } else {
                        let mut cur = bs.as_slice();
                        let mut splits = 0i64;
                        while maxsplit < 0 || splits < maxsplit {
                            if let Some(pos) =
                                cur.windows(sp.len()).rposition(|w| w == sp.as_slice())
                            {
                                parts.push(cur[pos + sp.len()..].to_vec());
                                cur = &cur[..pos];
                                splits += 1;
                            } else {
                                break;
                            }
                        }
                        parts.push(cur.to_vec());
                        parts.reverse();
                    }
                }
                None => {
                    let mut i = 0;
                    while i < bs.len() {
                        while i < bs.len() && bs[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        if i >= bs.len() {
                            break;
                        }
                        let start = i;
                        while i < bs.len() && !bs[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        parts.push(bs[start..i].to_vec());
                    }
                }
            }
            {
                let vals: Vec<PyVal> = parts
                    .into_iter()
                    .map(|p| crate::heap::alloc(PyObject::Bytes(p)))
                    .collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinMethodKind::BytesJoin => {
            let sep = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let Some(&iter_v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "join() requires an iterable");
            };
            let items = ops::collect_iterable(iter_v);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let mut out = Vec::new();
            for (idx, item) in items.into_iter().enumerate() {
                if idx > 0 {
                    out.extend_from_slice(&sep);
                }
                let maybe_b = item.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                });
                match maybe_b {
                    Some(b) => out.extend_from_slice(&b),
                    None => {
                        return crate::heap::raise_msg(
                            "TypeError",
                            "sequence item: expected a bytes-like object",
                        );
                    }
                }
            }
            crate::heap::alloc(PyObject::Bytes(out))
        }
        BuiltinMethodKind::BytesReplace => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "replace() requires 2 args");
            }
            let (bs, old, new, count) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let old = args[0]
                    .as_obj()
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                let new = args[1]
                    .as_obj()
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                let cnt = args
                    .get(2)
                    .and_then(|&v| crate::heap::as_i64(v))
                    .unwrap_or(-1);
                (bs, old, new, cnt)
            };
            let mut out = Vec::with_capacity(bs.len());
            if old.is_empty() {
                let mut done = 0i64;
                for &b in &bs {
                    if count < 0 || done < count {
                        out.extend_from_slice(&new);
                        done += 1;
                    }
                    out.push(b);
                }
                if count < 0 || done < count {
                    out.extend_from_slice(&new);
                }
            } else {
                let mut cur = bs.as_slice();
                let mut done = 0i64;
                while count < 0 || done < count {
                    if let Some(pos) = cur.windows(old.len()).position(|w| w == old.as_slice()) {
                        out.extend_from_slice(&cur[..pos]);
                        out.extend_from_slice(&new);
                        cur = &cur[pos + old.len()..];
                        done += 1;
                    } else {
                        break;
                    }
                }
                out.extend_from_slice(cur);
            }
            crate::heap::alloc(PyObject::Bytes(out))
        }
        BuiltinMethodKind::BytesStartsWith | BuiltinMethodKind::BytesEndsWith => {
            let (bs, pat) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let pat = args
                    .first()
                    .and_then(|&v| v.as_obj())
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                (bs, pat)
            };
            let ok = if kind == BuiltinMethodKind::BytesStartsWith {
                bs.starts_with(&pat)
            } else {
                bs.ends_with(&pat)
            };
            PyVal::from_bool(ok)
        }
        BuiltinMethodKind::BytesFind
        | BuiltinMethodKind::BytesRFind
        | BuiltinMethodKind::BytesIndex
        | BuiltinMethodKind::BytesCount => {
            let (bs, sub) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let sub = args
                    .first()
                    .and_then(|&v| {
                        if let Some(n) = crate::heap::as_i64(v)
                            && (0..=255).contains(&n)
                        {
                            return Some(vec![n as u8]);
                        }
                        v.as_obj().and_then(|id| {
                            (crate::arena::with_obj(id, |__o| match __o {
                                PyObject::Bytes(b) => Some(b.clone()),
                                _ => None,
                            }))
                            .flatten()
                        })
                    })
                    .unwrap_or_default();
                (bs, sub)
            };
            if kind == BuiltinMethodKind::BytesCount {
                let cnt = if sub.is_empty() {
                    bs.len() + 1
                } else {
                    let mut i = 0;
                    let mut c = 0;
                    while i + sub.len() <= bs.len() {
                        if &bs[i..i + sub.len()] == sub.as_slice() {
                            c += 1;
                            i += sub.len();
                        } else {
                            i += 1;
                        }
                    }
                    c
                };
                return crate::heap::make_int(cnt as i64);
            }
            let found = if sub.is_empty() {
                Some(if kind == BuiltinMethodKind::BytesRFind {
                    bs.len()
                } else {
                    0
                })
            } else if kind == BuiltinMethodKind::BytesRFind {
                bs.windows(sub.len()).rposition(|w| w == sub.as_slice())
            } else {
                bs.windows(sub.len()).position(|w| w == sub.as_slice())
            };
            match found {
                Some(pos) => crate::heap::make_int(pos as i64),
                None if kind == BuiltinMethodKind::BytesIndex => {
                    crate::heap::raise_msg("ValueError", "subsection not found")
                }
                None => crate::heap::make_int(-1),
            }
        }
        BuiltinMethodKind::BytesRemovePrefix | BuiltinMethodKind::BytesRemoveSuffix => {
            let (bs, pat) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let pat = args
                    .first()
                    .and_then(|&v| v.as_obj())
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                (bs, pat)
            };
            let out = if kind == BuiltinMethodKind::BytesRemovePrefix {
                bs.strip_prefix(pat.as_slice()).unwrap_or(&bs).to_vec()
            } else {
                bs.strip_suffix(pat.as_slice()).unwrap_or(&bs).to_vec()
            };
            crate::heap::alloc(PyObject::Bytes(out))
        }
        BuiltinMethodKind::BytesPartition | BuiltinMethodKind::BytesRPartition => {
            let (bs, sep) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let sep = args
                    .first()
                    .and_then(|&v| v.as_obj())
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                (bs, sep)
            };
            if sep.is_empty() {
                return crate::heap::raise_msg("ValueError", "empty separator");
            }
            let pos = if kind == BuiltinMethodKind::BytesPartition {
                bs.windows(sep.len()).position(|w| w == sep.as_slice())
            } else {
                bs.windows(sep.len()).rposition(|w| w == sep.as_slice())
            };
            let (a, b, c) = match pos {
                Some(p) => (bs[..p].to_vec(), sep.clone(), bs[p + sep.len()..].to_vec()),
                None if kind == BuiltinMethodKind::BytesPartition => (bs, Vec::new(), Vec::new()),
                None => (Vec::new(), Vec::new(), bs),
            };
            {
                let va = crate::heap::alloc(PyObject::Bytes(a));
                let vb = crate::heap::alloc(PyObject::Bytes(b));
                let vc = crate::heap::alloc(PyObject::Bytes(c));
                crate::heap::alloc(PyObject::Tuple(vec![va, vb, vc]))
            }
        }

        // ---------------- Phase 6: threading & queue methods ----------------
        BuiltinMethodKind::ThreadStart => threading::thread_start(rid),
        BuiltinMethodKind::ThreadJoin => threading::thread_join(rid),
        BuiltinMethodKind::ThreadIsAlive => threading::thread_is_alive(rid),
        BuiltinMethodKind::LockAcquire => {
            let blocking = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "blocking").map(|(_, v)| *v))
                .is_none_or(ops::py_truthy);
            threading::lock_acquire(rid, blocking)
        }
        BuiltinMethodKind::LockRelease => threading::lock_release(rid),
        BuiltinMethodKind::LockEnter => threading::lock_acquire(rid, true),
        BuiltinMethodKind::LockExit => {
            let _ = threading::lock_release(rid);
            PyVal::FALSE
        }
        BuiltinMethodKind::EventSet => threading::event_set(rid),
        BuiltinMethodKind::EventClear => threading::event_clear(rid),
        BuiltinMethodKind::EventIsSet => threading::event_is_set(rid),
        BuiltinMethodKind::EventWait => {
            let timeout = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "timeout").map(|(_, v)| *v))
                .filter(|v| !v.is_none())
                .and_then(crate::heap::as_f64);
            threading::event_wait(rid, timeout)
        }
        BuiltinMethodKind::QueuePut => {
            let val = args.first().copied().unwrap_or(PyVal::NONE);
            threading::queue_put(rid, val)
        }
        BuiltinMethodKind::QueueGet => {
            let block = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "block").map(|(_, v)| *v))
                .is_none_or(ops::py_truthy);
            threading::queue_get(rid, block)
        }
        BuiltinMethodKind::QueueEmpty => threading::queue_empty(rid),
        BuiltinMethodKind::QueueQsize => threading::queue_qsize(rid),

        // ---------------- Phase 7: property decorator methods ----------------
        BuiltinMethodKind::PropGetter
        | BuiltinMethodKind::PropSetter
        | BuiltinMethodKind::PropDeleter => {
            let new_fn = args.first().copied().filter(|v| !v.is_none());
            {
                let (mut fget, mut fset, mut fdel, doc) =
                    (crate::arena::with_obj(rid, |__o| match __o {
                        PyObject::Property {
                            fget,
                            fset,
                            fdel,
                            doc,
                        } => (*fget, *fset, *fdel, *doc),
                        _ => (None, None, None, None),
                    }))
                    .unwrap_or((None, None, None, None));
                match kind {
                    BuiltinMethodKind::PropGetter => fget = new_fn,
                    BuiltinMethodKind::PropSetter => fset = new_fn,
                    BuiltinMethodKind::PropDeleter => fdel = new_fn,
                    _ => {}
                }
                crate::heap::alloc(PyObject::Property {
                    fget,
                    fset,
                    fdel,
                    doc,
                })
            }
        }

        // ---------------- Phase 8: generators, coroutines, ExceptionGroup, asyncio, contextvars ----------------
        BuiltinMethodKind::GenSend => {
            let sent = args.first().copied().unwrap_or(PyVal::NONE);
            coro::gen_send(PyVal::from_obj(rid), sent)
        }
        BuiltinMethodKind::GenThrow => coro::gen_throw(PyVal::from_obj(rid), args),
        BuiltinMethodKind::GenClose => coro::gen_close(PyVal::from_obj(rid)),
        BuiltinMethodKind::GenIter | BuiltinMethodKind::AsyncGenAiter => PyVal::from_obj(rid),
        BuiltinMethodKind::GenNext => coro::gen_send(PyVal::from_obj(rid), PyVal::NONE),
        BuiltinMethodKind::AsyncGenAnext => coro::async_gen_anext(PyVal::from_obj(rid)),
        BuiltinMethodKind::ExcGroupSplit => {
            coro::exc_group_method_split(PyVal::from_obj(rid), args)
        }
        BuiltinMethodKind::ExcGroupSubgroup => {
            coro::exc_group_method_subgroup(PyVal::from_obj(rid), args)
        }
        BuiltinMethodKind::TaskDone => coro::task_done(rid),
        BuiltinMethodKind::TaskResult => coro::task_result(rid),
        BuiltinMethodKind::ContextVarGet => coro::contextvar_get(rid, args),
        BuiltinMethodKind::ContextVarSet => coro::contextvar_set(rid, args),
        BuiltinMethodKind::ContextVarReset => coro::contextvar_reset(rid, args),
        BuiltinMethodKind::ContextRun => coro::context_run(rid, args, kw),
        BuiltinMethodKind::ContextCopy => coro::context_copy(rid),
        BuiltinMethodKind::ContextGet => coro::context_get(rid, args),
        BuiltinMethodKind::ExcWithTraceback => {
            let Some(&tb_v) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "with_traceback() takes exactly one argument (0 given)",
                );
            };
            let recv = PyVal::from_obj(rid);
            ops::py_setattr(recv, "__traceback__", tb_v);
            if ops::has_exc() { PyVal::NONE } else { recv }
        }
        BuiltinMethodKind::ExcAddNote => {
            let Some(&note_v) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "add_note() takes exactly one argument (0 given)",
                );
            };
            let is_str = note_v.as_obj().is_some_and(|nid| {
                crate::arena::with_obj(nid, |o| matches!(o, PyObject::Str(_))).unwrap_or(false)
            });
            if !is_str {
                return crate::heap::raise_msg("TypeError", "note must be a str");
            }
            let existing = crate::arena::with_obj(rid, |o| match o {
                PyObject::Exception(e) => e.notes,
                _ => None,
            })
            .flatten();
            if let Some(notes_list) = existing {
                if let Some(lid) = notes_list.as_obj() {
                    crate::heap::list_push(lid, note_v);
                }
            } else {
                let new_list = crate::heap::make_list(vec![note_v]);
                crate::arena::inc_ref_val(new_list);
                let _ = crate::arena::with_obj_mut(rid, |o| {
                    if let PyObject::Exception(e) = o {
                        e.notes = Some(new_list);
                    }
                });
            }
            PyVal::NONE
        }
        BuiltinMethodKind::FrameClear => {
            let empty = crate::heap::make_dict_empty();
            crate::arena::inc_ref_val(empty);
            let old = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::Frame(fr) = o {
                    Some(std::mem::replace(&mut fr.locals, empty))
                } else {
                    None
                }
            })
            .flatten();
            if let Some(o) = old {
                crate::heap::dec_ref(o);
            } else {
                crate::heap::dec_ref(empty);
            }
            PyVal::NONE
        }
    }
}

fn simple_str_format(
    tmpl: &str,
    args: &[PyVal],
    kw: &[(String, PyVal)],
    mapping: Option<PyVal>,
) -> String {
    let mut out = String::with_capacity(tmpl.len());
    let chars: Vec<char> = tmpl.chars().collect();
    let mut i = 0usize;
    let mut auto_idx = 0usize;
    while i < chars.len() {
        if chars[i] == '{' {
            if i + 1 < chars.len() && chars[i + 1] == '{' {
                out.push('{');
                i += 2;
                continue;
            }
            // Scan balanced `{...}` supporting nested `{}` inside format_spec (e.g. `{x:>{w}}`).
            let mut depth = 1usize;
            let mut j = i + 1;
            while j < chars.len() && depth > 0 {
                if chars[j] == '{' {
                    depth += 1;
                } else if chars[j] == '}' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
            }
            if depth != 0 {
                crate::heap::raise_msg("ValueError", "Single '{' encountered in format string");
                return String::new();
            }
            let field: String = chars[i + 1..j].iter().collect();
            let (before_spec, raw_spec) = match field.split_once(':') {
                Some((n, s)) => (n, s),
                None => (field.as_str(), ""),
            };
            let (name_part, conv) = match before_spec.rsplit_once('!') {
                Some((n, c)) if matches!(c, "r" | "s" | "a") => (n, Some(c)),
                _ => (before_spec, None),
            };
            // Parse base field name plus optional `.attr` / `[index]` chain.
            let mut base_end = name_part.len();
            for (pos, ch) in name_part.char_indices() {
                if ch == '.' || ch == '[' {
                    base_end = pos;
                    break;
                }
            }
            let base_name = &name_part[..base_end];
            let mut val = if base_name.is_empty() {
                let v = args.get(auto_idx).copied().unwrap_or(PyVal::NONE);
                auto_idx += 1;
                v
            } else if let Ok(idx) = base_name.parse::<usize>() {
                args.get(idx).copied().unwrap_or(PyVal::NONE)
            } else if let Some(map_v) = mapping {
                let kv = crate::heap::make_str(base_name);
                let fetched = ops::py_getitem(map_v, kv);
                if ops::has_exc() {
                    return String::new();
                }
                fetched
            } else if let Some((_, v)) = kw.iter().find(|(k, _)| k == base_name) {
                *v
            } else {
                crate::heap::raise_msg("KeyError", format!("'{base_name}'"));
                return String::new();
            };

            // Follow `.attr` / `[key]` suffix operations.
            let mut rest = &name_part[base_end..];
            while !rest.is_empty() {
                if let Some(after_dot) = rest.strip_prefix('.') {
                    let end = after_dot.find(['.', '[']).unwrap_or(after_dot.len());
                    let attr = &after_dot[..end];
                    val = ops::py_getattr(val, attr);
                    if ops::has_exc() {
                        return String::new();
                    }
                    rest = &after_dot[end..];
                } else if let Some(after_lb) = rest.strip_prefix('[') {
                    let Some(rb) = after_lb.find(']') else {
                        break;
                    };
                    let key_s = &after_lb[..rb];
                    let kv = if let Ok(n) = key_s.parse::<i64>() {
                        crate::heap::make_int(n)
                    } else {
                        crate::heap::make_str(key_s)
                    };
                    val = ops::py_getitem(val, kv);
                    if ops::has_exc() {
                        return String::new();
                    }
                    rest = &after_lb[rb + 1..];
                } else {
                    break;
                }
            }

            // Apply `!s` / `!r` / `!a` conversion before format_spec.
            if let Some(c) = conv {
                let converted = match c {
                    "r" => fmt::py_repr(val),
                    "a" => fmt::py_ascii(val),
                    _ => fmt::py_str(val),
                };
                if ops::has_exc() {
                    return String::new();
                }
                val = crate::heap::make_str(converted);
            }

            // Recursively resolve nested `{...}` inside `raw_spec` if present.
            let spec_resolved = if raw_spec.contains('{') {
                simple_str_format(raw_spec, args, kw, mapping)
            } else {
                raw_spec.to_owned()
            };
            if ops::has_exc() {
                return String::new();
            }
            out.push_str(&fmt::apply_format_spec(val, &spec_resolved));
            i = j + 1;
            continue;
        } else if chars[i] == '}' && i + 1 < chars.len() && chars[i + 1] == '}' {
            out.push('}');
            i += 2;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}
