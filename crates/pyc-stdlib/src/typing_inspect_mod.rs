//! Phase 34 Runtime Type System, ABC, Dataclasses & Enum Stdlib (100% pure safe Rust):
//! - `abc`: `ABCMeta`, `ABC`, `@abstractmethod`, virtual `.register()`, `__subclasshook__`,
//!   `get_cache_token()`, `update_abstractmethods()`.
//! - `typing`: `Generic`, `Protocol`, `@runtime_checkable`, `TypeVar`, `ParamSpec`,
//!   `TypeVarTuple`, `Union`, `Optional`, `Literal`, `Annotated`, `Callable`, `Final`,
//!   `ClassVar`, `Never`, `NoReturn`, `Self`, `Any`, `TypedDict`, `NamedTuple`,
//!   `get_origin`, `get_args`, `get_type_hints`, `cast`, `overload`, `final`, `override`.
//! - `dataclasses`: full `@dataclass(init, repr, eq, order, unsafe_hash, frozen, kw_only, slots)`,
//!   `field(default, default_factory, ...)`, `__post_init__`, `FrozenInstanceError`, `fields`,
//!   `asdict`, `astuple`, `replace`, `is_dataclass`, `make_dataclass`, `MISSING`, `KW_ONLY`.
//! - `enum`: `EnumType`/`EnumMeta`, `Enum`, `IntEnum`, `StrEnum`, `Flag`, `IntFlag`,
//!   `auto()`, `@unique`, iteration, `len()`, lookup by value `E(v)` & name `E["NAME"]`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, inc_ref, with_rt};
use pyc_rt::ops;
use pyc_rt::val::{ObjId, PyVal};

use crate::{
    as_i64, collect_seq, ensure_exc_subclass, extract_payload, kw_get, make_fn, make_module,
    make_native_obj, make_native_obj_with, py_dict_val, py_int_val, py_list_val,
    py_not_implemented, py_str_val, py_tuple_val, raise_exc,
};

// =========================================================================
// Shared ABC Module (`abc`)
// =========================================================================

static ABC_CACHE_TOKEN: AtomicI64 = AtomicI64::new(1);
static ABC_VIRTUAL_SUBS: OnceLock<Mutex<HashMap<ObjId, Vec<PyVal>>>> = OnceLock::new();

fn abc_virtual_subs() -> &'static Mutex<HashMap<ObjId, Vec<PyVal>>> {
    ABC_VIRTUAL_SUBS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn is_abstract_attr(v: PyVal) -> bool {
    let flag = ops::py_getattr(v, "__isabstractmethod__");
    if ops::has_exc() {
        ops::clear_exc();
        false
    } else {
        ops::py_truthy(flag)
    }
}

fn compute_abstract_methods(cls: PyVal) -> PyVal {
    let mro = with_rt(|rt| rt.class_mro(cls));
    let mut abstracts: Vec<String> = Vec::new();
    // Walk from base to derived so derived concrete definitions clear base abstract methods.
    for &c in mro.iter().rev() {
        let Some(cid) = c.as_obj() else {
            continue;
        };
        let entries: Vec<(String, PyVal)> = pyc_rt::arena::with_obj(cid, |o| match o {
            PyObject::Class(pc) => pc.attrs.iter().map(|(k, v)| (k.clone(), *v)).collect(),
            _ => Vec::new(),
        })
        .unwrap_or_default();
        for (k, v) in entries {
            if is_abstract_attr(v) {
                if !abstracts.contains(&k) {
                    abstracts.push(k);
                }
            } else if let Some(pos) = abstracts.iter().position(|x| x == &k) {
                abstracts.remove(pos);
            }
        }
    }
    let items: Vec<PyVal> = abstracts.into_iter().map(py_str_val).collect();
    pyc_rt::dict_storage::alloc_set_from_items(items)
}

fn abc_subclasscheck_impl(cls: PyVal, sub: PyVal) -> bool {
    if pyc_rt::heap::is_subclass_arena(sub, cls) {
        return true;
    }
    // Check registered virtual subclasses (and subclasses of registered virtual subclasses).
    if let Some(cid) = cls.as_obj() {
        let regs = abc_virtual_subs()
            .lock()
            .ok()
            .and_then(|g| g.get(&cid).cloned())
            .unwrap_or_default();
        for r in regs {
            if pyc_rt::heap::is_subclass_arena(sub, r) {
                return true;
            }
        }
    }
    // Check `__subclasshook__(cls, sub)` if defined on `cls`!
    if let Some(hook) = pyc_rt::heap::class_lookup_arena(cls, "__subclasshook__") {
        let f = hook
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::ClassMethod(inner) => Some(*inner),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or(hook);
        let res = ops::call_value(f, &[cls, sub], &[]);
        if ops::has_exc() {
            ops::clear_exc();
        } else if !pyc_rt::heap::is_not_implemented_val(res) {
            return ops::py_truthy(res);
        }
    }
    false
}

fn get_or_build_abc_classes() -> (PyVal, PyVal) {
    static ABC_PAIR: OnceLock<(u64, u64)> = OnceLock::new();
    let &(meta_bits, abc_bits) = ABC_PAIR.get_or_init(|| {
        let type_cls = with_rt(|rt| rt.builtins.get("type").copied().unwrap_or(PyVal::NONE));
        let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

        let register_fn = make_fn("register", |args, _| {
            if args.len() < 2 {
                return raise_exc("TypeError", "register() requires (cls, subclass)");
            }
            let cls = args[0];
            let sub = args[1];
            if let Some(cid) = cls.as_obj()
                && let Ok(mut g) = abc_virtual_subs().lock()
            {
                let entry = g.entry(cid).or_default();
                if !entry.contains(&sub) {
                    inc_ref(sub);
                    entry.push(sub);
                }
            }
            ABC_CACHE_TOKEN.fetch_add(1, Ordering::Relaxed);
            sub
        });

        let subcheck_fn = make_fn("__subclasscheck__", |args, _| {
            if args.len() < 2 {
                return PyVal::FALSE;
            }
            PyVal::from_bool(abc_subclasscheck_impl(args[0], args[1]))
        });

        let instcheck_fn = make_fn("__instancecheck__", |args, _| {
            if args.len() < 2 {
                return PyVal::FALSE;
            }
            let cls = args[0];
            let inst = args[1];
            let inst_ty = with_rt(|rt| rt.type_of(inst));
            PyVal::from_bool(abc_subclasscheck_impl(cls, inst_ty))
        });

        let abc_meta = pyc_rt::object_model::build_class(
            "ABCMeta",
            &[type_cls],
            py_dict_val(vec![
                (py_str_val("register"), register_fn),
                (py_str_val("__subclasscheck__"), subcheck_fn),
                (py_str_val("__instancecheck__"), instcheck_fn),
            ]),
            &[],
        );

        let init_sub = make_fn("__init_subclass__", |args, _| {
            if let Some(&sub_cls) = args.first() {
                let ab = compute_abstract_methods(sub_cls);
                ops::py_setattr(sub_cls, "__abstractmethods__", ab);
            }
            PyVal::NONE
        });

        // Attach class-level `register` classmethod on ABC as well so `MyABC.register(Sub)` works!
        let abc_register_cm = pyc_rt::heap::alloc(PyObject::ClassMethod(register_fn));
        let abc_cls = pyc_rt::object_model::build_class(
            "ABC",
            &[obj_cls],
            py_dict_val(vec![
                (py_str_val("__init_subclass__"), init_sub),
                (py_str_val("register"), abc_register_cm),
            ]),
            &[("metaclass".to_owned(), abc_meta)],
        );
        inc_ref(abc_meta);
        inc_ref(abc_cls);
        (abc_meta.to_bits(), abc_cls.to_bits())
    });
    (PyVal::from_bits(meta_bits), PyVal::from_bits(abc_bits))
}

pub(crate) fn build_abc_module() -> PyVal {
    let (abc_meta, abc_cls) = get_or_build_abc_classes();
    let abstractmethod_fn = make_fn("abstractmethod", |args, _| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "abstractmethod() missing function");
        };
        ops::py_setattr(func, "__isabstractmethod__", PyVal::TRUE);
        func
    });
    let update_ab_fn = make_fn("update_abstractmethods", |args, _| {
        let Some(&cls) = args.first() else {
            return PyVal::NONE;
        };
        let ab = compute_abstract_methods(cls);
        ops::py_setattr(cls, "__abstractmethods__", ab);
        cls
    });
    let get_tok_fn = make_fn("get_cache_token", |_, _| {
        py_int_val(ABC_CACHE_TOKEN.load(Ordering::Relaxed))
    });

    make_module(
        "abc",
        vec![
            ("ABCMeta".to_owned(), abc_meta),
            ("ABC".to_owned(), abc_cls),
            ("abstractmethod".to_owned(), abstractmethod_fn),
            ("update_abstractmethods".to_owned(), update_ab_fn),
            ("get_cache_token".to_owned(), get_tok_fn),
        ],
    )
}

// =========================================================================
// Runtime `typing` Module
// =========================================================================

fn make_special_form(name: &'static str, origin_opt: Option<PyVal>) -> PyVal {
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sr_get = Arc::clone(&self_ref);
    let sr_or = Arc::clone(&self_ref);
    let getitem = make_fn("__getitem__", move |args, _| {
        let key = args.first().copied().unwrap_or(PyVal::NONE);
        let me = sr_get.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        let orig = origin_opt.unwrap_or(me);
        if name == "Optional" {
            let none_ty = with_rt(|rt| rt.type_of(PyVal::NONE));
            return ops::make_pep604_union(key, none_ty);
        }
        if name == "Union" {
            let items = key
                .as_obj()
                .and_then(|id| {
                    pyc_rt::arena::with_obj(id, |o| match o {
                        PyObject::Tuple(xs) => Some(xs.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| vec![key]);
            if items.is_empty() {
                return me;
            }
            let mut acc = items[0];
            for &it in &items[1..] {
                acc = ops::make_pep604_union(acc, it);
            }
            return acc;
        }
        if name == "Annotated" {
            let items = key
                .as_obj()
                .and_then(|id| {
                    pyc_rt::arena::with_obj(id, |o| match o {
                        PyObject::Tuple(xs) => Some(xs.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| vec![key]);
            let base = items.first().copied().unwrap_or(PyVal::NONE);
            let meta = py_tuple_val(items.get(1..).map(<[PyVal]>::to_vec).unwrap_or_default());
            let args_tup = py_tuple_val(items);
            return make_native_obj(
                "_AnnotatedAlias",
                vec![
                    ("__origin__".to_owned(), base),
                    ("__metadata__".to_owned(), meta),
                    ("__args__".to_owned(), args_tup),
                ],
            );
        }
        ops::make_generic_alias(orig, key)
    });
    let or_fn = make_fn("__or__", move |args, _| {
        let me = sr_or.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        let other = args.first().copied().unwrap_or(PyVal::NONE);
        ops::make_pep604_union(me, other)
    });
    let repr_fn = make_fn("__repr__", move |_, _| py_str_val(format!("typing.{name}")));
    let obj = make_native_obj(
        "_SpecialForm",
        vec![
            ("_name".to_owned(), py_str_val(name)),
            ("__getitem__".to_owned(), getitem),
            ("__or__".to_owned(), or_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__str__".to_owned(), repr_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

fn protocol_required_members(proto_cls: PyVal) -> Vec<(String, bool)> {
    let mro = with_rt(|rt| rt.class_mro(proto_cls));
    let mut members: Vec<(String, bool)> = Vec::new();
    for c in mro {
        let Some(cid) = c.as_obj() else {
            continue;
        };
        let (cname, attrs_list, ann_names) = pyc_rt::arena::with_obj(cid, |o| match o {
            PyObject::Class(pc) => {
                let mut anns = Vec::new();
                if let Some(av) = pc.attrs.get("__annotations__")
                    && let Some(aid) = av.as_obj()
                {
                    let _ = pyc_rt::arena::with_obj(aid, |ao| {
                        if let PyObject::Dict(d) = ao {
                            for k in d.iter_keys() {
                                anns.push(fmt::py_str(k));
                            }
                        }
                    });
                }
                let attrs: Vec<(String, PyVal)> =
                    pc.attrs.iter().map(|(k, v)| (k.clone(), *v)).collect();
                (pc.name.clone(), attrs, anns)
            }
            _ => (String::new(), Vec::new(), Vec::new()),
        })
        .unwrap_or((String::new(), Vec::new(), Vec::new()));

        if matches!(cname.as_str(), "object" | "Protocol" | "Generic" | "ABC") {
            continue;
        }
        for (k, v) in attrs_list {
            if k.starts_with('_') {
                continue;
            }
            let is_method = v.as_obj().is_some_and(|id| {
                pyc_rt::arena::with_obj(id, |o| {
                    matches!(
                        o,
                        PyObject::Func(_)
                            | PyObject::BuiltinFn(_)
                            | PyObject::NativeFn { .. }
                            | PyObject::ClassMethod(_)
                            | PyObject::StaticMethod(_)
                    )
                })
                .unwrap_or(false)
            });
            if !members.iter().any(|(n, _)| n == &k) {
                members.push((k, is_method));
            }
        }
        for an in ann_names {
            if !an.starts_with('_') && !members.iter().any(|(n, _)| n == &an) {
                members.push((an, false));
            }
        }
    }
    members
}

fn check_protocol_instance(proto_cls: PyVal, inst: PyVal) -> Result<bool, String> {
    let inst_ty = with_rt(|rt| rt.type_of(inst));
    if pyc_rt::heap::is_subclass_arena(inst_ty, proto_cls) {
        return Ok(true);
    }
    let rt_flag = ops::py_getattr(proto_cls, "_is_runtime_protocol");
    let is_rt = if ops::has_exc() {
        ops::clear_exc();
        false
    } else {
        ops::py_truthy(rt_flag)
    };
    if !is_rt {
        return Err(
            "Instance and class checks can only be used with @runtime_checkable protocols"
                .to_owned(),
        );
    }
    let members = protocol_required_members(proto_cls);
    for (name, expect_callable) in members {
        let attr = ops::py_getattr(inst, &name);
        if ops::has_exc() {
            ops::clear_exc();
            return Ok(false);
        }
        if expect_callable {
            let callable_fn =
                with_rt(|rt| rt.builtins.get("callable").copied().unwrap_or(PyVal::NONE));
            let is_c = ops::call_value(callable_fn, &[attr], &[]);
            if ops::has_exc() {
                ops::clear_exc();
                return Ok(false);
            }
            if !ops::py_truthy(is_c) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn make_namedtuple_class(name: &str, field_names: Vec<String>) -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let fnames = Arc::new(field_names);
    let fn_new = Arc::clone(&fnames);
    let fn_get = Arc::clone(&fnames);
    let fn_iter = Arc::clone(&fnames);
    let fn_len = Arc::clone(&fnames);
    let fn_repr = Arc::clone(&fnames);
    let fn_eq = Arc::clone(&fnames);
    let fn_asdict = Arc::clone(&fnames);
    let fn_replace = Arc::clone(&fnames);
    let cname = name.to_owned();

    let init_fn = make_fn("__init__", move |args, kw| {
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let pos = &args[1..];
        let mut vals = Vec::with_capacity(fn_new.len());
        for (i, fname) in fn_new.iter().enumerate() {
            let v = if let Some(&p) = pos.get(i) {
                p
            } else if let Some(kv) = kw_get(kw, fname) {
                kv
            } else {
                return raise_exc(
                    "TypeError",
                    format!("__new__() missing required positional argument: '{fname}'"),
                );
            };
            ops::py_setattr(self_v, fname, v);
            vals.push(v);
        }
        ops::py_setattr(self_v, "_nt_values", py_tuple_val(vals));
        PyVal::NONE
    });
    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let _ = &fn_get;
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let key = args.get(1).copied().unwrap_or(PyVal::NONE);
        let tup = ops::py_getattr(self_v, "_nt_values");
        ops::py_getitem(tup, key)
    });
    let iter_fn = make_fn("__iter__", move |args, _| {
        let _ = &fn_iter;
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let tup = ops::py_getattr(self_v, "_nt_values");
        ops::py_get_iter(tup)
    });
    let len_fn = make_fn("__len__", move |_, _| py_int_val(fn_len.len() as i64));
    let repr_fn = make_fn("__repr__", move |args, _| {
        let Some(&self_v) = args.first() else {
            return py_str_val(format!("{cname}()"));
        };
        let parts: Vec<String> = fn_repr
            .iter()
            .map(|f| {
                let v = ops::py_getattr(self_v, f);
                format!("{f}={}", fmt::py_repr(v))
            })
            .collect();
        py_str_val(format!("{cname}({})", parts.join(", ")))
    });
    let eq_fn = make_fn("__eq__", move |args, _| {
        let _ = &fn_eq;
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        let a = ops::py_getattr(args[0], "_nt_values");
        let b = {
            let v = ops::py_getattr(args[1], "_nt_values");
            if ops::has_exc() {
                ops::clear_exc();
                args[1]
            } else {
                v
            }
        };
        PyVal::from_bool(ops::py_eq(a, b))
    });
    type NtMethodFn = Arc<dyn Fn(PyVal, &[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;
    let mk_nt_desc = |mname: &'static str, f: NtMethodFn| -> PyVal {
        let get_fn = make_fn("__get__", move |gargs, _| {
            let inst = gargs.get(1).copied().unwrap_or(PyVal::NONE);
            let fa = Arc::clone(&f);
            if inst.is_none() {
                return make_fn(mname, move |cargs, ckw| {
                    let Some(&sv) = cargs.first() else {
                        return raise_exc("TypeError", "missing self");
                    };
                    fa(sv, &cargs[1..], ckw)
                });
            }
            let ik = crate::KeepVal::new(inst);
            make_fn(mname, move |cargs, ckw| fa(ik.val(), cargs, ckw))
        });
        let d_cls = pyc_rt::object_model::build_class(
            "_NTMethodDesc",
            &[obj_cls],
            py_dict_val(vec![(py_str_val("__get__"), get_fn)]),
            &[],
        );
        pyc_rt::object_model::object_new(d_cls)
    };
    let asdict_fn = mk_nt_desc(
        "_asdict",
        Arc::new(move |self_v, _, _| {
            let pairs: Vec<(PyVal, PyVal)> = fn_asdict
                .iter()
                .map(|f| (py_str_val(f.clone()), ops::py_getattr(self_v, f)))
                .collect();
            py_dict_val(pairs)
        }),
    );
    let replace_fn = mk_nt_desc(
        "_replace",
        Arc::new(move |self_v, _, kw| {
            let cls = with_rt(|rt| rt.type_of(self_v));
            let mut new_args = Vec::with_capacity(fn_replace.len());
            for f in fn_replace.iter() {
                let v = kw_get(kw, f).unwrap_or_else(|| ops::py_getattr(self_v, f));
                new_args.push(v);
            }
            ops::call_value(cls, &new_args, &[])
        }),
    );
    let fields_tup = py_tuple_val(fnames.iter().map(|s| py_str_val(s.clone())).collect());
    let dict = py_dict_val(vec![
        (py_str_val("_fields"), fields_tup),
        (py_str_val("__init__"), init_fn),
        (py_str_val("__getitem__"), getitem_fn),
        (py_str_val("__iter__"), iter_fn),
        (py_str_val("__len__"), len_fn),
        (py_str_val("__repr__"), repr_fn),
        (py_str_val("__eq__"), eq_fn),
        (py_str_val("_asdict"), asdict_fn),
        (py_str_val("_replace"), replace_fn),
    ]);
    pyc_rt::object_model::build_class(name, &[obj_cls], dict, &[])
}

pub(crate) fn build_typing_module() -> PyVal {
    let (abc_meta, _) = get_or_build_abc_classes();
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let dict_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::Dict)
            .copied()
            .unwrap_or(obj_cls)
    });
    let list_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::List)
            .copied()
            .unwrap_or(obj_cls)
    });
    let set_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::Set)
            .copied()
            .unwrap_or(obj_cls)
    });
    let tuple_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::Tuple)
            .copied()
            .unwrap_or(obj_cls)
    });

    // Generic: `__class_getitem__` returns a real subclass proxy so `class Box(Generic[T]):` works!
    let generic_cls_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let gcr = Arc::clone(&generic_cls_ref);
    let generic_cgi = make_fn("__class_getitem__", move |args, _| {
        let base_cls = args
            .first()
            .copied()
            .unwrap_or_else(|| gcr.lock().ok().and_then(|g| *g).unwrap_or(obj_cls));
        let key = args.get(1).copied().unwrap_or(PyVal::NONE);
        let args_vec = key
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Tuple(xs) => Some(xs.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| vec![key]);
        let cname = base_cls
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "Generic".to_owned());
        let ns = py_dict_val(vec![
            (py_str_val("__origin__"), base_cls),
            (py_str_val("__args__"), py_tuple_val(args_vec)),
        ]);
        pyc_rt::object_model::build_class(&cname, &[base_cls], ns, &[])
    });
    let generic_cls = pyc_rt::object_model::build_class(
        "Generic",
        &[obj_cls],
        py_dict_val(vec![(
            py_str_val("__class_getitem__"),
            pyc_rt::heap::alloc(PyObject::ClassMethod(generic_cgi)),
        )]),
        &[],
    );
    if let Ok(mut g) = generic_cls_ref.lock() {
        *g = Some(generic_cls);
    }

    // Protocol + _ProtocolMeta + @runtime_checkable
    let proto_instcheck = make_fn("__instancecheck__", |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        match check_protocol_instance(args[0], args[1]) {
            Ok(b) => PyVal::from_bool(b),
            Err(e) => raise_exc("TypeError", e),
        }
    });
    let proto_subcheck = make_fn("__subclasscheck__", |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        let proto_cls = args[0];
        let sub_cls = args[1];
        if pyc_rt::heap::is_subclass_arena(sub_cls, proto_cls) {
            return PyVal::TRUE;
        }
        let rt_flag = ops::py_getattr(proto_cls, "_is_runtime_protocol");
        let is_rt = if ops::has_exc() {
            ops::clear_exc();
            false
        } else {
            ops::py_truthy(rt_flag)
        };
        if !is_rt {
            return raise_exc(
                "TypeError",
                "Instance and class checks can only be used with @runtime_checkable protocols",
            );
        }
        let members = protocol_required_members(proto_cls);
        for (name, _) in members {
            if pyc_rt::heap::class_lookup_arena(sub_cls, &name).is_none() {
                return PyVal::FALSE;
            }
        }
        PyVal::TRUE
    });
    let proto_meta = pyc_rt::object_model::build_class(
        "_ProtocolMeta",
        &[abc_meta],
        py_dict_val(vec![
            (py_str_val("__instancecheck__"), proto_instcheck),
            (py_str_val("__subclasscheck__"), proto_subcheck),
        ]),
        &[],
    );
    let proto_cls = pyc_rt::object_model::build_class(
        "Protocol",
        &[generic_cls],
        py_dict_val(vec![(py_str_val("_is_protocol"), PyVal::TRUE)]),
        &[("metaclass".to_owned(), proto_meta)],
    );
    let runtime_checkable_fn = make_fn("runtime_checkable", |args, _| {
        let Some(&cls) = args.first() else {
            return raise_exc("TypeError", "runtime_checkable() requires a Protocol class");
        };
        ops::py_setattr(cls, "_is_runtime_protocol", PyVal::TRUE);
        cls
    });

    // TypeVar, ParamSpec, TypeVarTuple
    let typevar_ctor = make_fn("TypeVar", |args, kw| {
        let name = args
            .first()
            .map_or_else(|| "T".to_owned(), |&v| fmt::py_str(v));
        let bound = kw_get(kw, "bound").unwrap_or(PyVal::NONE);
        let constraints = py_tuple_val(args.get(1..).map(<[PyVal]>::to_vec).unwrap_or_default());
        let nm_repr = name.clone();
        make_native_obj(
            "TypeVar",
            vec![
                ("__name__".to_owned(), py_str_val(name)),
                ("__bound__".to_owned(), bound),
                ("__constraints__".to_owned(), constraints),
                (
                    "__repr__".to_owned(),
                    make_fn("__repr__", move |_, _| py_str_val(format!("~{nm_repr}"))),
                ),
            ],
        )
    });
    let paramspec_ctor = make_fn("ParamSpec", |args, _| {
        let name = args
            .first()
            .map_or_else(|| "P".to_owned(), |&v| fmt::py_str(v));
        let nm_r = name.clone();
        make_native_obj(
            "ParamSpec",
            vec![
                ("__name__".to_owned(), py_str_val(name)),
                (
                    "__repr__".to_owned(),
                    make_fn("__repr__", move |_, _| py_str_val(format!("~{nm_r}"))),
                ),
            ],
        )
    });
    let tvt_ctor = make_fn("TypeVarTuple", |args, _| {
        let name = args
            .first()
            .map_or_else(|| "Ts".to_owned(), |&v| fmt::py_str(v));
        let nm_r = name.clone();
        make_native_obj(
            "TypeVarTuple",
            vec![
                ("__name__".to_owned(), py_str_val(name)),
                (
                    "__repr__".to_owned(),
                    make_fn("__repr__", move |_, _| py_str_val(nm_r.clone())),
                ),
            ],
        )
    });

    // TypedDict: supports both `class Movie(TypedDict): ...` and `TypedDict("Movie", {...})`!
    let td_new = make_fn("__new__", move |args, kw| {
        // Functional call: `TypedDict("Movie", {"x": int})` vs instantiation of subclass `Movie(x=1)`
        let Some(&cls) = args.first() else {
            return py_dict_val(Vec::new());
        };
        let cls_name = cls
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        if cls_name == "TypedDict" && args.len() >= 3 {
            let td_name = fmt::py_str(args[1]);
            let ann = args[2];
            let sub = pyc_rt::object_model::build_class(
                &td_name,
                &[cls],
                py_dict_val(vec![(py_str_val("__annotations__"), ann)]),
                &[],
            );
            return sub;
        }
        if let Some(&mapping) = args.get(1) {
            ops::call_value(dict_cls, &[mapping], kw)
        } else {
            py_dict_val(
                kw.iter()
                    .map(|(k, v)| (py_str_val(k.clone()), *v))
                    .collect(),
            )
        }
    });
    let typeddict_cls = pyc_rt::object_model::build_class(
        "TypedDict",
        &[dict_cls],
        py_dict_val(vec![(py_str_val("__new__"), td_new)]),
        &[],
    );

    // NamedTuple: supports both `class Pt(NamedTuple): x: int; y: int` and `NamedTuple("Pt", [("x", int)])`
    let nt_init_sub = make_fn("__init_subclass__", |args, _| {
        let Some(&sub_cls) = args.first() else {
            return PyVal::NONE;
        };
        let (cname, field_names) = sub_cls
            .as_obj()
            .and_then(|cid| {
                pyc_rt::arena::with_obj(cid, |o| match o {
                    PyObject::Class(c) => {
                        let mut fns = Vec::new();
                        if let Some(av) = c.attrs.get("__annotations__")
                            && let Some(aid) = av.as_obj()
                        {
                            let _ = pyc_rt::arena::with_obj(aid, |ao| {
                                if let PyObject::Dict(d) = ao {
                                    for k in d.iter_keys() {
                                        fns.push(fmt::py_str(k));
                                    }
                                }
                            });
                        }
                        Some((c.name.clone(), fns))
                    }
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        let helper = make_namedtuple_class(&cname, field_names);
        // Copy generated NamedTuple methods onto `sub_cls`!
        if let Some(hid) = helper.as_obj() {
            let methods: Vec<(String, PyVal)> = pyc_rt::arena::with_obj(hid, |o| match o {
                PyObject::Class(c) => c.attrs.iter().map(|(k, v)| (k.clone(), *v)).collect(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
            for (k, v) in methods {
                ops::py_setattr(sub_cls, &k, v);
            }
        }
        PyVal::NONE
    });
    let nt_new = make_fn("__new__", |args, _| {
        let Some(&cls) = args.first() else {
            return PyVal::NONE;
        };
        let cls_name = cls
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        if cls_name == "NamedTuple" && args.len() >= 3 {
            let nm = fmt::py_str(args[1]);
            let mut fnames = Vec::new();
            for item in collect_seq(args[2]) {
                let parts = collect_seq(item);
                if let Some(&first) = parts.first() {
                    fnames.push(fmt::py_str(first));
                }
            }
            return make_namedtuple_class(&nm, fnames);
        }
        pyc_rt::object_model::object_new(cls)
    });
    let namedtuple_cls = pyc_rt::object_model::build_class(
        "NamedTuple",
        &[obj_cls],
        py_dict_val(vec![
            (py_str_val("__init_subclass__"), nt_init_sub),
            (py_str_val("__new__"), nt_new),
        ]),
        &[],
    );

    let union_form = make_special_form("Union", None);
    let union_form_for_origin = union_form;
    let get_origin_fn = make_fn("get_origin", move |args, _| {
        let Some(&tp) = args.first() else {
            return PyVal::NONE;
        };
        if let Some(id) = tp.as_obj() {
            let is_union = pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::NativeObj { type_name, .. } => type_name == "types.UnionType",
                _ => false,
            })
            .unwrap_or(false);
            if is_union {
                return union_form_for_origin;
            }
        }
        let orig = ops::py_getattr(tp, "__origin__");
        if ops::has_exc() {
            ops::clear_exc();
            PyVal::NONE
        } else {
            orig
        }
    });
    let get_args_fn = make_fn("get_args", |args, _| {
        let Some(&tp) = args.first() else {
            return py_tuple_val(Vec::new());
        };
        let a = ops::py_getattr(tp, "__args__");
        if ops::has_exc() {
            ops::clear_exc();
            py_tuple_val(Vec::new())
        } else {
            a
        }
    });
    let get_type_hints_fn = make_fn("get_type_hints", |args, _| {
        let Some(&obj) = args.first() else {
            return py_dict_val(Vec::new());
        };
        let ann = ops::py_getattr(obj, "__annotations__");
        if ops::has_exc() {
            ops::clear_exc();
            return py_dict_val(Vec::new());
        }
        let pairs: Vec<(PyVal, PyVal)> = ann
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Dict(d) => Some(d.iter_pairs().collect::<Vec<_>>()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        py_dict_val(pairs)
    });
    let cast_fn = make_fn("cast", |args, _| {
        args.get(1).copied().unwrap_or(PyVal::NONE)
    });
    let identity_dec = make_fn("identity_decorator", |args, _| {
        args.first().copied().unwrap_or(PyVal::NONE)
    });

    make_module(
        "typing",
        vec![
            ("Any".to_owned(), make_special_form("Any", None)),
            ("Union".to_owned(), union_form),
            ("Optional".to_owned(), make_special_form("Optional", None)),
            ("Literal".to_owned(), make_special_form("Literal", None)),
            ("Annotated".to_owned(), make_special_form("Annotated", None)),
            ("Callable".to_owned(), make_special_form("Callable", None)),
            ("Final".to_owned(), make_special_form("Final", None)),
            ("ClassVar".to_owned(), make_special_form("ClassVar", None)),
            ("Never".to_owned(), make_special_form("Never", None)),
            ("NoReturn".to_owned(), make_special_form("NoReturn", None)),
            ("Self".to_owned(), make_special_form("Self", None)),
            ("Unpack".to_owned(), make_special_form("Unpack", None)),
            ("List".to_owned(), make_special_form("List", Some(list_cls))),
            ("Dict".to_owned(), make_special_form("Dict", Some(dict_cls))),
            ("Set".to_owned(), make_special_form("Set", Some(set_cls))),
            (
                "FrozenSet".to_owned(),
                make_special_form("FrozenSet", Some(set_cls)),
            ),
            (
                "Tuple".to_owned(),
                make_special_form("Tuple", Some(tuple_cls)),
            ),
            ("Sequence".to_owned(), make_special_form("Sequence", None)),
            (
                "MutableSequence".to_owned(),
                make_special_form("MutableSequence", None),
            ),
            ("Mapping".to_owned(), make_special_form("Mapping", None)),
            (
                "MutableMapping".to_owned(),
                make_special_form("MutableMapping", None),
            ),
            ("Iterable".to_owned(), make_special_form("Iterable", None)),
            ("Iterator".to_owned(), make_special_form("Iterator", None)),
            ("Generator".to_owned(), make_special_form("Generator", None)),
            ("Awaitable".to_owned(), make_special_form("Awaitable", None)),
            ("Coroutine".to_owned(), make_special_form("Coroutine", None)),
            ("Type".to_owned(), make_special_form("Type", None)),
            ("Generic".to_owned(), generic_cls),
            ("Protocol".to_owned(), proto_cls),
            ("runtime_checkable".to_owned(), runtime_checkable_fn),
            ("TypeVar".to_owned(), typevar_ctor),
            ("ParamSpec".to_owned(), paramspec_ctor),
            ("TypeVarTuple".to_owned(), tvt_ctor),
            ("TypedDict".to_owned(), typeddict_cls),
            ("NamedTuple".to_owned(), namedtuple_cls),
            ("get_origin".to_owned(), get_origin_fn),
            ("get_args".to_owned(), get_args_fn),
            ("get_type_hints".to_owned(), get_type_hints_fn),
            ("cast".to_owned(), cast_fn),
            ("overload".to_owned(), identity_dec),
            ("final".to_owned(), identity_dec),
            ("override".to_owned(), identity_dec),
            ("TYPE_CHECKING".to_owned(), PyVal::FALSE),
        ],
    )
}

// =========================================================================
// Full `dataclasses` Module
// =========================================================================

struct MissingSentinel;
struct KwOnlySentinel;

#[derive(Clone)]
struct FieldSpec {
    name: String,
    typ: crate::KeepVal,
    default: Option<crate::KeepVal>,
    default_factory: Option<crate::KeepVal>,
    init: bool,
    repr: bool,
    compare: bool,
    kw_only: bool,
    metadata: crate::KeepVal,
}

fn is_missing(v: PyVal) -> bool {
    extract_payload::<MissingSentinel>(v).is_some()
}

fn is_kw_only_marker(v: PyVal) -> bool {
    extract_payload::<KwOnlySentinel>(v).is_some()
}

fn make_field_obj(spec: &FieldSpec, missing_val: PyVal) -> PyVal {
    make_native_obj_with(
        "Field",
        vec![
            ("name".to_owned(), py_str_val(spec.name.clone())),
            ("type".to_owned(), spec.typ.val()),
            (
                "default".to_owned(),
                spec.default.as_ref().map_or(missing_val, |k| k.val()),
            ),
            (
                "default_factory".to_owned(),
                spec.default_factory
                    .as_ref()
                    .map_or(missing_val, |k| k.val()),
            ),
            ("init".to_owned(), PyVal::from_bool(spec.init)),
            ("repr".to_owned(), PyVal::from_bool(spec.repr)),
            ("compare".to_owned(), PyVal::from_bool(spec.compare)),
            ("kw_only".to_owned(), PyVal::from_bool(spec.kw_only)),
            ("metadata".to_owned(), spec.metadata.val()),
        ],
        spec.clone(),
    )
}

fn extract_dc_fields(cls: PyVal) -> Vec<FieldSpec> {
    let fdict = ops::py_getattr(cls, "__dataclass_fields__");
    if ops::has_exc() {
        ops::clear_exc();
        return Vec::new();
    }
    let vals: Vec<PyVal> = fdict
        .as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Dict(d) => Some(d.iter_pairs().map(|(_, v)| v).collect::<Vec<_>>()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_default();
    vals.into_iter()
        .filter_map(|v| extract_payload::<FieldSpec>(v).map(|f| (*f).clone()))
        .collect()
}

fn dc_asdict_rec(val: PyVal) -> PyVal {
    let cls = with_rt(|rt| rt.type_of(val));
    let fspecs = extract_dc_fields(cls);
    if !fspecs.is_empty() {
        let mut pairs = Vec::with_capacity(fspecs.len());
        for f in &fspecs {
            let fv = ops::py_getattr(val, &f.name);
            pairs.push((py_str_val(f.name.clone()), dc_asdict_rec(fv)));
        }
        return py_dict_val(pairs);
    }
    if let Some(id) = val.as_obj() {
        let kind = pyc_rt::arena::with_obj(id, |o| match o {
            PyObject::List(_) => 1u8,
            PyObject::Tuple(_) => 2u8,
            PyObject::Dict(_) => 3u8,
            _ => 0u8,
        })
        .unwrap_or(0);
        match kind {
            1 => {
                let xs = collect_seq(val).into_iter().map(dc_asdict_rec).collect();
                return py_list_val(xs);
            }
            2 => {
                let xs = collect_seq(val).into_iter().map(dc_asdict_rec).collect();
                return py_tuple_val(xs);
            }
            3 => {
                let pairs: Vec<(PyVal, PyVal)> = pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                    _ => Vec::new(),
                })
                .unwrap_or_default();
                return py_dict_val(
                    pairs
                        .into_iter()
                        .map(|(k, v)| (dc_asdict_rec(k), dc_asdict_rec(v)))
                        .collect(),
                );
            }
            _ => {}
        }
    }
    val
}

fn dc_astuple_rec(val: PyVal) -> PyVal {
    let cls = with_rt(|rt| rt.type_of(val));
    let fspecs = extract_dc_fields(cls);
    if !fspecs.is_empty() {
        let mut items = Vec::with_capacity(fspecs.len());
        for f in &fspecs {
            let fv = ops::py_getattr(val, &f.name);
            items.push(dc_astuple_rec(fv));
        }
        return py_tuple_val(items);
    }
    if let Some(id) = val.as_obj() {
        let kind = pyc_rt::arena::with_obj(id, |o| match o {
            PyObject::List(_) => 1u8,
            PyObject::Tuple(_) => 2u8,
            _ => 0u8,
        })
        .unwrap_or(0);
        match kind {
            1 => return py_list_val(collect_seq(val).into_iter().map(dc_astuple_rec).collect()),
            2 => return py_tuple_val(collect_seq(val).into_iter().map(dc_astuple_rec).collect()),
            _ => {}
        }
    }
    val
}

pub(crate) fn build_dataclasses_module() -> PyVal {
    let frozen_err = ensure_exc_subclass("FrozenInstanceError", "AttributeError");
    let missing_val = make_native_obj_with(
        "_MISSING_TYPE",
        vec![(
            "__repr__".to_owned(),
            make_fn("__repr__", |_, _| py_str_val("MISSING")),
        )],
        MissingSentinel,
    );
    let kw_only_val = make_native_obj_with(
        "_KW_ONLY_TYPE",
        vec![(
            "__repr__".to_owned(),
            make_fn("__repr__", |_, _| py_str_val("KW_ONLY")),
        )],
        KwOnlySentinel,
    );

    let m_for_field = missing_val;
    let field_fn = make_fn("field", move |_, kw| {
        let def = kw_get(kw, "default").filter(|v| !is_missing(*v));
        let def_fac = kw_get(kw, "default_factory").filter(|v| !is_missing(*v));
        if def.is_some() && def_fac.is_some() {
            return raise_exc(
                "ValueError",
                "cannot specify both default and default_factory",
            );
        }
        let spec = FieldSpec {
            name: String::new(),
            typ: crate::KeepVal::new(PyVal::NONE),
            default: def.map(crate::KeepVal::new),
            default_factory: def_fac.map(crate::KeepVal::new),
            init: kw_get(kw, "init").is_none_or(ops::py_truthy),
            repr: kw_get(kw, "repr").is_none_or(ops::py_truthy),
            compare: kw_get(kw, "compare").is_none_or(ops::py_truthy),
            kw_only: kw_get(kw, "kw_only").is_some_and(|v| !is_missing(v) && ops::py_truthy(v)),
            metadata: crate::KeepVal::new(
                kw_get(kw, "metadata")
                    .filter(|v| !v.is_none())
                    .unwrap_or_else(|| py_dict_val(Vec::new())),
            ),
        };
        make_field_obj(&spec, m_for_field)
    });

    let m_for_dc = missing_val;
    let dataclass_fn = make_fn("dataclass", move |args, kw| {
        let gen_init = kw_get(kw, "init").is_none_or(ops::py_truthy);
        let gen_repr = kw_get(kw, "repr").is_none_or(ops::py_truthy);
        let gen_eq = kw_get(kw, "eq").is_none_or(ops::py_truthy);
        let gen_order = kw_get(kw, "order").is_some_and(ops::py_truthy);
        let unsafe_hash = kw_get(kw, "unsafe_hash").is_some_and(ops::py_truthy);
        let frozen = kw_get(kw, "frozen").is_some_and(ops::py_truthy);
        let cls_kw_only = kw_get(kw, "kw_only").is_some_and(ops::py_truthy);
        let use_slots = kw_get(kw, "slots").is_some_and(ops::py_truthy);
        let missing_v = m_for_dc;

        let decorate = move |cls: PyVal| -> PyVal {
            let mro = with_rt(|rt| rt.class_mro(cls));
            let (cls_name, has_init, has_repr, has_eq, has_hash) = cls
                .as_obj()
                .and_then(|cid| {
                    pyc_rt::arena::with_obj(cid, |o| match o {
                        PyObject::Class(c) => Some((
                            c.name.clone(),
                            c.attrs.contains_key("__init__"),
                            c.attrs.contains_key("__repr__"),
                            c.attrs.contains_key("__eq__"),
                            c.attrs.contains_key("__hash__"),
                        )),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| (String::new(), true, true, true, true));

            // Collect inherited + own dataclass fields in MRO base->derived order!
            let mut specs: Vec<FieldSpec> = Vec::new();
            for &base in mro.iter().rev() {
                if base == cls {
                    continue;
                }
                for bf in extract_dc_fields(base) {
                    if let Some(pos) = specs.iter().position(|x| x.name == bf.name) {
                        specs[pos] = bf;
                    } else {
                        specs.push(bf);
                    }
                }
            }
            let own_ann: Vec<(String, PyVal)> = cls
                .as_obj()
                .and_then(|cid| {
                    pyc_rt::arena::with_obj(cid, |o| match o {
                        PyObject::Class(c) => c.attrs.get("__annotations__"),
                        _ => None,
                    })
                    .flatten()
                })
                .and_then(|av| {
                    av.as_obj().and_then(|aid| {
                        pyc_rt::arena::with_obj(aid, |o| match o {
                            PyObject::Dict(d) => {
                                Some(d.iter_pairs().map(|(k, v)| (fmt::py_str(k), v)).collect())
                            }
                            _ => None,
                        })
                        .flatten()
                    })
                })
                .unwrap_or_default();

            let mut after_kw_only = cls_kw_only;
            for (fname, ftyp) in own_ann {
                if is_kw_only_marker(ftyp) {
                    after_kw_only = true;
                    continue;
                }
                let attr_val = cls.as_obj().and_then(|cid| {
                    pyc_rt::arena::with_obj(cid, |o| match o {
                        PyObject::Class(c) => c.attrs.get(&fname),
                        _ => None,
                    })
                    .flatten()
                });
                let spec = if let Some(av) = attr_val
                    && let Some(fs) = extract_payload::<FieldSpec>(av)
                {
                    let mut s = (*fs).clone();
                    s.name = fname.clone();
                    s.typ = crate::KeepVal::new(ftyp);
                    if after_kw_only {
                        s.kw_only = true;
                    }
                    s
                } else {
                    FieldSpec {
                        name: fname.clone(),
                        typ: crate::KeepVal::new(ftyp),
                        default: attr_val.map(crate::KeepVal::new),
                        default_factory: None,
                        init: true,
                        repr: true,
                        compare: true,
                        kw_only: after_kw_only,
                        metadata: crate::KeepVal::new(py_dict_val(Vec::new())),
                    }
                };
                if let Some(pos) = specs.iter().position(|x| x.name == spec.name) {
                    specs[pos] = spec;
                } else {
                    specs.push(spec);
                }
            }

            let dc_field_pairs: Vec<(PyVal, PyVal)> = specs
                .iter()
                .map(|s| (py_str_val(s.name.clone()), make_field_obj(s, missing_v)))
                .collect();
            ops::py_setattr(cls, "__dataclass_fields__", py_dict_val(dc_field_pairs));

            if use_slots {
                let slot_names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
                let slots_tup =
                    py_tuple_val(slot_names.iter().map(|s| py_str_val(s.clone())).collect());
                ops::py_setattr(cls, "__slots__", slots_tup);
                if let Some(cid) = cls.as_obj() {
                    let mut s_all = slot_names;
                    if frozen {
                        s_all.push("_dc_frozen_done".to_owned());
                    }
                    let _ = pyc_rt::arena::with_obj_mut(cid, |o| {
                        if let PyObject::Class(c) = o {
                            c.slots = Some(s_all);
                            c.has_dict = false;
                        }
                    });
                }
            }

            let specs_arc = Arc::new(specs);

            if gen_init && !has_init {
                let sf = Arc::clone(&specs_arc);
                let is_frozen = frozen;
                let init_fn = make_fn("__init__", move |iargs, ikw| {
                    let Some(&self_v) = iargs.first() else {
                        return PyVal::NONE;
                    };
                    let pos = &iargs[1..];
                    let pos_fields: Vec<&FieldSpec> =
                        sf.iter().filter(|f| f.init && !f.kw_only).collect();
                    if pos.len() > pos_fields.len() {
                        return raise_exc(
                            "TypeError",
                            format!(
                                "__init__() takes {} positional arguments but {} were given",
                                pos_fields.len() + 1,
                                pos.len() + 1
                            ),
                        );
                    }
                    let mut pos_idx = 0usize;
                    for f in sf.iter() {
                        let val = if !f.init {
                            if let Some(ref df) = f.default_factory {
                                let r = ops::call_value(df.val(), &[], &[]);
                                if ops::has_exc() {
                                    return PyVal::NONE;
                                }
                                r
                            } else if let Some(ref dv) = f.default {
                                dv.val()
                            } else {
                                continue;
                            }
                        } else if !f.kw_only && pos_idx < pos.len() {
                            let v = pos[pos_idx];
                            pos_idx += 1;
                            v
                        } else if let Some(kv) = kw_get(ikw, &f.name) {
                            kv
                        } else if let Some(ref df) = f.default_factory {
                            let r = ops::call_value(df.val(), &[], &[]);
                            if ops::has_exc() {
                                return PyVal::NONE;
                            }
                            r
                        } else if let Some(ref dv) = f.default {
                            dv.val()
                        } else {
                            return raise_exc(
                                "TypeError",
                                format!("__init__() missing required argument: '{}'", f.name),
                            );
                        };
                        pyc_rt::object_model::object_setattr(self_v, &f.name, val);
                    }
                    // Invoke `__post_init__` if defined on class!
                    let cls_now = with_rt(|rt| rt.type_of(self_v));
                    if let Some(post) = pyc_rt::heap::class_lookup_arena(cls_now, "__post_init__") {
                        let _ = ops::call_value(post, &[self_v], &[]);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                    }
                    if is_frozen {
                        pyc_rt::object_model::object_setattr(
                            self_v,
                            "_dc_frozen_done",
                            PyVal::TRUE,
                        );
                    }
                    PyVal::NONE
                });
                ops::py_setattr(cls, "__init__", init_fn);
            }

            if frozen {
                let sa_fn = make_fn("__setattr__", |sargs, _| {
                    let Some(&self_v) = sargs.first() else {
                        return PyVal::NONE;
                    };
                    let attr = sargs.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
                    let val = sargs.get(2).copied().unwrap_or(PyVal::NONE);
                    let done = self_v.as_obj().is_some_and(|oid| {
                        pyc_rt::arena::with_obj(oid, |o| match o {
                            PyObject::Instance(inst) => {
                                let names =
                                    pyc_rt::heap::with_shapes(|s| s.names(inst.shape_id).to_vec());
                                names.iter().any(|n| n == "_dc_frozen_done")
                            }
                            _ => false,
                        })
                        .unwrap_or(false)
                    });
                    if done {
                        return raise_exc(
                            "FrozenInstanceError",
                            format!("cannot assign to field '{attr}'"),
                        );
                    }
                    pyc_rt::object_model::object_setattr(self_v, &attr, val);
                    PyVal::NONE
                });
                let da_fn = make_fn("__delattr__", |dargs, _| {
                    let attr = dargs.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
                    raise_exc(
                        "FrozenInstanceError",
                        format!("cannot delete field '{attr}'"),
                    )
                });
                ops::py_setattr(cls, "__setattr__", sa_fn);
                ops::py_setattr(cls, "__delattr__", da_fn);
            }

            if gen_repr && !has_repr {
                let sf = Arc::clone(&specs_arc);
                let cname = cls_name.clone();
                let repr_fn = make_fn("__repr__", move |rargs, _| {
                    let Some(&self_v) = rargs.first() else {
                        return py_str_val(format!("{cname}()"));
                    };
                    let parts: Vec<String> = sf
                        .iter()
                        .filter(|f| f.repr)
                        .map(|f| {
                            let v = ops::py_getattr(self_v, &f.name);
                            format!("{}={}", f.name, fmt::py_repr(v))
                        })
                        .collect();
                    py_str_val(format!("{cname}({})", parts.join(", ")))
                });
                ops::py_setattr(cls, "__repr__", repr_fn);
            }

            if gen_eq && !has_eq {
                let sf = Arc::clone(&specs_arc);
                let eq_fn = make_fn("__eq__", move |eargs, _| {
                    if eargs.len() < 2 {
                        return py_not_implemented();
                    }
                    let c1 = with_rt(|rt| rt.type_of(eargs[0]));
                    let c2 = with_rt(|rt| rt.type_of(eargs[1]));
                    if c1 != c2 {
                        return py_not_implemented();
                    }
                    for f in sf.iter().filter(|f| f.compare) {
                        let a = ops::py_getattr(eargs[0], &f.name);
                        let b = ops::py_getattr(eargs[1], &f.name);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        if !ops::py_eq(a, b) {
                            return PyVal::FALSE;
                        }
                    }
                    PyVal::TRUE
                });
                ops::py_setattr(cls, "__eq__", eq_fn);
            }

            if gen_order {
                let mk_cmp = |op: u8, dname: &'static str, sf: Arc<Vec<FieldSpec>>| {
                    make_fn(dname, move |cargs, _| {
                        if cargs.len() < 2 {
                            return py_not_implemented();
                        }
                        let c1 = with_rt(|rt| rt.type_of(cargs[0]));
                        let c2 = with_rt(|rt| rt.type_of(cargs[1]));
                        if c1 != c2 {
                            return py_not_implemented();
                        }
                        let t1 = py_tuple_val(
                            sf.iter()
                                .filter(|f| f.compare)
                                .map(|f| ops::py_getattr(cargs[0], &f.name))
                                .collect(),
                        );
                        let t2 = py_tuple_val(
                            sf.iter()
                                .filter(|f| f.compare)
                                .map(|f| ops::py_getattr(cargs[1], &f.name))
                                .collect(),
                        );
                        ops::py_cmp(op, t1, t2)
                    })
                };
                ops::py_setattr(
                    cls,
                    "__lt__",
                    mk_cmp(ops::CMP_LT, "__lt__", Arc::clone(&specs_arc)),
                );
                ops::py_setattr(
                    cls,
                    "__le__",
                    mk_cmp(ops::CMP_LTE, "__le__", Arc::clone(&specs_arc)),
                );
                ops::py_setattr(
                    cls,
                    "__gt__",
                    mk_cmp(ops::CMP_GT, "__gt__", Arc::clone(&specs_arc)),
                );
                ops::py_setattr(
                    cls,
                    "__ge__",
                    mk_cmp(ops::CMP_GTE, "__ge__", Arc::clone(&specs_arc)),
                );
            }

            if (frozen || unsafe_hash) && !has_hash {
                let sf = Arc::clone(&specs_arc);
                let hash_fn = make_fn("__hash__", move |hargs, _| {
                    let Some(&self_v) = hargs.first() else {
                        return py_int_val(0);
                    };
                    let tup = py_tuple_val(
                        sf.iter()
                            .filter(|f| f.compare)
                            .map(|f| ops::py_getattr(self_v, &f.name))
                            .collect(),
                    );
                    let h = pyc_rt::dict_storage::py_hash_u64(tup).unwrap_or(0);
                    py_int_val(h as i64)
                });
                ops::py_setattr(cls, "__hash__", hash_fn);
            }
            cls
        };

        if let Some(&cls) = args.first()
            && !cls.is_none()
        {
            decorate(cls)
        } else {
            make_fn("dataclass_decorator", move |dargs, _| {
                if let Some(&cls) = dargs.first() {
                    decorate(cls)
                } else {
                    PyVal::NONE
                }
            })
        }
    });

    let m_for_fields = missing_val;
    let fields_fn = make_fn("fields", move |args, _| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "fields() requires 1 argument");
        };
        let cls = if obj.as_obj().is_some_and(|id| {
            pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
        }) {
            obj
        } else {
            with_rt(|rt| rt.type_of(obj))
        };
        let specs = extract_dc_fields(cls);
        py_tuple_val(
            specs
                .iter()
                .map(|s| make_field_obj(s, m_for_fields))
                .collect(),
        )
    });

    let asdict_fn = make_fn("asdict", |args, _| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "asdict() requires 1 argument");
        };
        dc_asdict_rec(obj)
    });

    let astuple_fn = make_fn("astuple", |args, _| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "astuple() requires 1 argument");
        };
        dc_astuple_rec(obj)
    });

    let replace_fn = make_fn("replace", |args, kw| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "replace() requires 1 argument");
        };
        let cls = with_rt(|rt| rt.type_of(obj));
        let specs = extract_dc_fields(cls);
        let mut new_kw: Vec<(String, PyVal)> = Vec::new();
        for f in specs.iter().filter(|f| f.init) {
            let v = kw_get(kw, &f.name).unwrap_or_else(|| ops::py_getattr(obj, &f.name));
            new_kw.push((f.name.clone(), v));
        }
        ops::call_value(cls, &[], &new_kw)
    });

    let is_dc_fn = make_fn("is_dataclass", |args, _| {
        let Some(&obj) = args.first() else {
            return PyVal::FALSE;
        };
        let cls = if obj.as_obj().is_some_and(|id| {
            pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
        }) {
            obj
        } else {
            with_rt(|rt| rt.type_of(obj))
        };
        PyVal::from_bool(!extract_dc_fields(cls).is_empty())
    });

    make_module(
        "dataclasses",
        vec![
            ("dataclass".to_owned(), dataclass_fn),
            ("field".to_owned(), field_fn),
            ("fields".to_owned(), fields_fn),
            ("asdict".to_owned(), asdict_fn),
            ("astuple".to_owned(), astuple_fn),
            ("replace".to_owned(), replace_fn),
            ("is_dataclass".to_owned(), is_dc_fn),
            ("MISSING".to_owned(), missing_val),
            ("KW_ONLY".to_owned(), kw_only_val),
            ("FrozenInstanceError".to_owned(), frozen_err),
        ],
    )
}

// =========================================================================
// Full `enum` Module (`Enum`, `IntEnum`, `StrEnum`, `Flag`, `IntFlag`, `auto`, `unique`)
// =========================================================================

struct AutoSentinel;

fn is_auto_val(v: PyVal) -> bool {
    extract_payload::<AutoSentinel>(v).is_some()
}

fn enum_members_list(cls: PyVal) -> Vec<PyVal> {
    let mlist = ops::py_getattr(cls, "_member_list_");
    if ops::has_exc() {
        ops::clear_exc();
        Vec::new()
    } else {
        collect_seq(mlist)
    }
}

fn make_flag_composite(cls: PyVal, val: i64) -> PyVal {
    // Return exact existing member if one matches `val`!
    for m in enum_members_list(cls) {
        let mv = ops::py_getattr(m, "value");
        if !ops::has_exc() && as_i64(mv) == Some(val) {
            return m;
        }
        if ops::has_exc() {
            ops::clear_exc();
        }
    }
    let mut parts = Vec::new();
    for m in enum_members_list(cls) {
        let mv = as_i64(ops::py_getattr(m, "value")).unwrap_or(0);
        if mv != 0 && (val & mv) == mv {
            parts.push(fmt::py_str(ops::py_getattr(m, "name")));
        }
    }
    let comp = pyc_rt::object_model::object_new(cls);
    let nm = if parts.is_empty() {
        PyVal::NONE
    } else {
        py_str_val(parts.join("|"))
    };
    ops::py_setattr(comp, "name", nm);
    ops::py_setattr(comp, "value", py_int_val(val));
    comp
}

pub(crate) fn build_enum_module() -> PyVal {
    let type_cls = with_rt(|rt| rt.builtins.get("type").copied().unwrap_or(PyVal::NONE));
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

    let meta_iter = make_fn("__iter__", |args, _| {
        let Some(&cls) = args.first() else {
            return ops::py_get_iter(py_list_val(Vec::new()));
        };
        ops::py_get_iter(py_list_val(enum_members_list(cls)))
    });
    let meta_len = make_fn("__len__", |args, _| {
        let Some(&cls) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(enum_members_list(cls).len() as i64)
    });
    let meta_getitem = make_fn("__getitem__", |args, _| {
        let Some(&cls) = args.first() else {
            return raise_exc("KeyError", "missing enum name");
        };
        let key = args.get(1).copied().unwrap_or(PyVal::NONE);
        let mmap = ops::py_getattr(cls, "_member_map_");
        if ops::has_exc() {
            ops::clear_exc();
            return raise_exc("KeyError", fmt::py_repr(key));
        }
        ops::py_getitem(mmap, key)
    });
    let meta_call = make_fn("__call__", |args, _| {
        let Some(&cls) = args.first() else {
            return raise_exc("TypeError", "Enum lookup requires value");
        };
        let Some(&val) = args.get(1) else {
            return raise_exc("TypeError", "Enum lookup missing value");
        };
        let vmap = ops::py_getattr(cls, "_value2member_map_");
        if !ops::has_exc() {
            let found = ops::py_getitem(vmap, val);
            if !ops::has_exc() {
                return found;
            }
            ops::clear_exc();
        } else {
            ops::clear_exc();
        }
        // For Flag/IntFlag, allow composite bitwise combinations like `Perm(3)`!
        let is_flag = ops::py_getattr(cls, "_is_flag_");
        if !ops::has_exc()
            && ops::py_truthy(is_flag)
            && let Some(n) = as_i64(val)
        {
            return make_flag_composite(cls, n);
        }
        if ops::has_exc() {
            ops::clear_exc();
        }
        raise_exc(
            "ValueError",
            format!("{} is not a valid enum value", fmt::py_repr(val)),
        )
    });

    let enum_meta = pyc_rt::object_model::build_class(
        "EnumType",
        &[type_cls],
        py_dict_val(vec![
            (py_str_val("__iter__"), meta_iter),
            (py_str_val("__len__"), meta_len),
            (py_str_val("__getitem__"), meta_getitem),
            (py_str_val("__call__"), meta_call),
        ]),
        &[],
    );

    let init_subclass = make_fn("__init_subclass__", |args, _| {
        let Some(&cls_val) = args.first() else {
            return PyVal::NONE;
        };
        let is_flag = {
            let v = ops::py_getattr(cls_val, "_is_flag_");
            if ops::has_exc() {
                ops::clear_exc();
                false
            } else {
                ops::py_truthy(v)
            }
        };
        let is_str_enum = {
            let v = ops::py_getattr(cls_val, "_is_str_enum_");
            if ops::has_exc() {
                ops::clear_exc();
                false
            } else {
                ops::py_truthy(v)
            }
        };
        let raw_members: Vec<(String, PyVal)> = cls_val
            .as_obj()
            .and_then(|cid| {
                pyc_rt::arena::with_obj(cid, |o| match o {
                    PyObject::Class(c) => {
                        let mut members = Vec::new();
                        for (k, v) in &c.attrs {
                            if k.starts_with('_') {
                                continue;
                            }
                            let is_callable_or_desc = v.as_obj().is_some_and(|oid| {
                                pyc_rt::arena::with_obj(oid, |mo| {
                                    matches!(
                                        mo,
                                        PyObject::Func(_)
                                            | PyObject::BuiltinFn(_)
                                            | PyObject::NativeFn { .. }
                                            | PyObject::Class(_)
                                            | PyObject::StaticMethod(_)
                                            | PyObject::ClassMethod(_)
                                            | PyObject::Property { .. }
                                    )
                                })
                                .unwrap_or(false)
                            });
                            if !is_callable_or_desc {
                                members.push((k.clone(), *v));
                            }
                        }
                        Some(members)
                    }
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();

        let mut member_map = Vec::with_capacity(raw_members.len());
        let mut val_map: Vec<(PyVal, PyVal)> = Vec::new();
        let mut member_list = Vec::new();
        let mut next_auto: i64 = 1;
        let mut seen_vals: Vec<(PyVal, PyVal)> = Vec::new();

        for (mname, raw_v) in raw_members {
            let mval = if is_auto_val(raw_v) {
                if is_str_enum {
                    py_str_val(mname.to_ascii_lowercase())
                } else if is_flag {
                    let v = next_auto;
                    next_auto <<= 1;
                    py_int_val(v)
                } else {
                    let v = next_auto;
                    next_auto += 1;
                    py_int_val(v)
                }
            } else {
                if let Some(n) = as_i64(raw_v) {
                    if is_flag {
                        if n > 0 {
                            let mut p = 1i64;
                            while p <= n {
                                p <<= 1;
                            }
                            next_auto = next_auto.max(p);
                        }
                    } else {
                        next_auto = next_auto.max(n + 1);
                    }
                }
                raw_v
            };

            // Alias handling: if another member already has the exact same value, point to canonical!
            if let Some((_, canonical)) = seen_vals.iter().find(|(sv, _)| ops::py_eq(*sv, mval)) {
                ops::py_setattr(cls_val, &mname, *canonical);
                member_map.push((py_str_val(mname), *canonical));
                continue;
            }
            let member = pyc_rt::object_model::object_new(cls_val);
            ops::py_setattr(member, "name", py_str_val(mname.clone()));
            ops::py_setattr(member, "value", mval);
            ops::py_setattr(cls_val, &mname, member);
            member_map.push((py_str_val(mname), member));
            val_map.push((mval, member));
            seen_vals.push((mval, member));
            member_list.push(member);
        }
        ops::py_setattr(cls_val, "_member_map_", py_dict_val(member_map));
        ops::py_setattr(cls_val, "_value2member_map_", py_dict_val(val_map));
        ops::py_setattr(cls_val, "_member_list_", py_list_val(member_list));
        PyVal::NONE
    });

    let enum_repr = make_fn("__repr__", |args, _| {
        let Some(&self_v) = args.first() else {
            return py_str_val("<Enum>");
        };
        let cname = with_rt(|rt| rt.type_of(self_v))
            .as_obj()
            .and_then(|cid| {
                pyc_rt::arena::with_obj(cid, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "Enum".to_owned());
        let mname = ops::py_getattr(self_v, "name");
        let mval = ops::py_getattr(self_v, "value");
        py_str_val(format!(
            "<{cname}.{}: {}>",
            fmt::py_str(mname),
            fmt::py_repr(mval)
        ))
    });
    let enum_str = make_fn("__str__", |args, _| {
        let Some(&self_v) = args.first() else {
            return py_str_val("Enum");
        };
        let cname = with_rt(|rt| rt.type_of(self_v))
            .as_obj()
            .and_then(|cid| {
                pyc_rt::arena::with_obj(cid, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "Enum".to_owned());
        let mname = ops::py_getattr(self_v, "name");
        py_str_val(format!("{cname}.{}", fmt::py_str(mname)))
    });
    let enum_eq = make_fn("__eq__", |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        PyVal::from_bool(args[0] == args[1])
    });
    let enum_hash = make_fn("__hash__", |args, _| {
        let Some(&self_v) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(pyc_rt::dict_storage::mix64(self_v.to_bits()) as i64)
    });

    let enum_cls = pyc_rt::object_model::build_class(
        "Enum",
        &[obj_cls],
        py_dict_val(vec![
            (py_str_val("__init_subclass__"), init_subclass),
            (py_str_val("__repr__"), enum_repr),
            (py_str_val("__str__"), enum_str),
            (py_str_val("__eq__"), enum_eq),
            (py_str_val("__hash__"), enum_hash),
        ]),
        &[("metaclass".to_owned(), enum_meta)],
    );

    let extract_enum_val = |v: PyVal| -> PyVal {
        let gv = ops::py_getattr(v, "value");
        if ops::has_exc() {
            ops::clear_exc();
            v
        } else {
            gv
        }
    };

    let int_enum_eq = make_fn("__eq__", move |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        PyVal::from_bool(ops::py_eq(
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        ))
    });
    let int_enum_lt = make_fn("__lt__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_cmp(
            ops::CMP_LT,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_le = make_fn("__le__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_cmp(
            ops::CMP_LTE,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_gt = make_fn("__gt__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_cmp(
            ops::CMP_GT,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_ge = make_fn("__ge__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_cmp(
            ops::CMP_GTE,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_add = make_fn("__add__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_binop(
            ops::BINOP_ADD,
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        )
    });
    let int_enum_radd = make_fn("__radd__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        ops::py_binop(
            ops::BINOP_ADD,
            extract_enum_val(args[1]),
            extract_enum_val(args[0]),
        )
    });
    let int_enum_hash = make_fn("__hash__", move |args, _| {
        let Some(&s) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(pyc_rt::dict_storage::py_hash_u64(extract_enum_val(s)).unwrap_or(0) as i64)
    });
    let int_enum_int = make_fn("__int__", move |args, _| {
        args.first().map_or(py_int_val(0), |&s| extract_enum_val(s))
    });
    let int_enum_cls = pyc_rt::object_model::build_class(
        "IntEnum",
        &[enum_cls],
        py_dict_val(vec![
            (py_str_val("__eq__"), int_enum_eq),
            (py_str_val("__lt__"), int_enum_lt),
            (py_str_val("__le__"), int_enum_le),
            (py_str_val("__gt__"), int_enum_gt),
            (py_str_val("__ge__"), int_enum_ge),
            (py_str_val("__add__"), int_enum_add),
            (py_str_val("__radd__"), int_enum_radd),
            (py_str_val("__hash__"), int_enum_hash),
            (py_str_val("__int__"), int_enum_int),
        ]),
        &[],
    );

    // StrEnum
    let str_enum_str = make_fn("__str__", move |args, _| {
        args.first()
            .map_or_else(|| py_str_val(""), |&s| extract_enum_val(s))
    });
    let str_enum_eq = make_fn("__eq__", move |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        PyVal::from_bool(ops::py_eq(
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        ))
    });
    let str_enum_hash = make_fn("__hash__", move |args, _| {
        let Some(&s) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(pyc_rt::dict_storage::py_hash_u64(extract_enum_val(s)).unwrap_or(0) as i64)
    });
    let str_enum_len = make_fn("__len__", move |args, _| {
        let Some(&s) = args.first() else {
            return py_int_val(0);
        };
        py_int_val(ops::py_len(extract_enum_val(s)).unwrap_or(0))
    });
    let str_enum_cls = pyc_rt::object_model::build_class(
        "StrEnum",
        &[enum_cls],
        py_dict_val(vec![
            (py_str_val("_is_str_enum_"), PyVal::TRUE),
            (py_str_val("__str__"), str_enum_str),
            (py_str_val("__eq__"), str_enum_eq),
            (py_str_val("__hash__"), str_enum_hash),
            (py_str_val("__len__"), str_enum_len),
        ]),
        &[],
    );

    // Flag & IntFlag
    let flag_or = make_fn("__or__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        let cls = with_rt(|rt| rt.type_of(args[0]));
        let a = as_i64(extract_enum_val(args[0])).unwrap_or(0);
        let b = as_i64(extract_enum_val(args[1])).unwrap_or(0);
        make_flag_composite(cls, a | b)
    });
    let flag_and = make_fn("__and__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        let cls = with_rt(|rt| rt.type_of(args[0]));
        let a = as_i64(extract_enum_val(args[0])).unwrap_or(0);
        let b = as_i64(extract_enum_val(args[1])).unwrap_or(0);
        make_flag_composite(cls, a & b)
    });
    let flag_xor = make_fn("__xor__", move |args, _| {
        if args.len() < 2 {
            return py_not_implemented();
        }
        let cls = with_rt(|rt| rt.type_of(args[0]));
        let a = as_i64(extract_enum_val(args[0])).unwrap_or(0);
        let b = as_i64(extract_enum_val(args[1])).unwrap_or(0);
        make_flag_composite(cls, a ^ b)
    });
    let flag_invert = make_fn("__invert__", move |args, _| {
        let Some(&s) = args.first() else {
            return py_not_implemented();
        };
        let cls = with_rt(|rt| rt.type_of(s));
        let mut all_bits = 0i64;
        for m in enum_members_list(cls) {
            all_bits |= as_i64(ops::py_getattr(m, "value")).unwrap_or(0);
        }
        let a = as_i64(extract_enum_val(s)).unwrap_or(0);
        make_flag_composite(cls, all_bits & !a)
    });
    let flag_contains = make_fn("__contains__", move |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        let a = as_i64(extract_enum_val(args[0])).unwrap_or(0);
        let b = as_i64(extract_enum_val(args[1])).unwrap_or(0);
        PyVal::from_bool((a & b) == b)
    });
    let flag_bool = make_fn("__bool__", move |args, _| {
        let Some(&s) = args.first() else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(as_i64(extract_enum_val(s)).unwrap_or(0) != 0)
    });
    let flag_eq = make_fn("__eq__", move |args, _| {
        if args.len() < 2 {
            return PyVal::FALSE;
        }
        let c1 = with_rt(|rt| rt.type_of(args[0]));
        let c2 = with_rt(|rt| rt.type_of(args[1]));
        if c1 != c2 {
            return PyVal::FALSE;
        }
        PyVal::from_bool(ops::py_eq(
            extract_enum_val(args[0]),
            extract_enum_val(args[1]),
        ))
    });

    let flag_cls = pyc_rt::object_model::build_class(
        "Flag",
        &[enum_cls],
        py_dict_val(vec![
            (py_str_val("_is_flag_"), PyVal::TRUE),
            (py_str_val("__or__"), flag_or),
            (py_str_val("__and__"), flag_and),
            (py_str_val("__xor__"), flag_xor),
            (py_str_val("__invert__"), flag_invert),
            (py_str_val("__contains__"), flag_contains),
            (py_str_val("__bool__"), flag_bool),
            (py_str_val("__eq__"), flag_eq),
        ]),
        &[],
    );

    let int_flag_cls = pyc_rt::object_model::build_class(
        "IntFlag",
        &[int_enum_cls, flag_cls],
        py_dict_val(vec![
            (py_str_val("_is_flag_"), PyVal::TRUE),
            (py_str_val("__eq__"), int_enum_eq),
            (py_str_val("__or__"), flag_or),
            (py_str_val("__and__"), flag_and),
            (py_str_val("__xor__"), flag_xor),
            (py_str_val("__invert__"), flag_invert),
            (py_str_val("__contains__"), flag_contains),
            (py_str_val("__bool__"), flag_bool),
            (py_str_val("__int__"), int_enum_int),
            (py_str_val("__hash__"), int_enum_hash),
        ]),
        &[],
    );

    let auto_fn = make_fn("auto", |_, _| {
        make_native_obj_with("auto", Vec::new(), AutoSentinel)
    });

    let unique_fn = make_fn("unique", |args, _| {
        let Some(&cls) = args.first() else {
            return PyVal::NONE;
        };
        let mmap = ops::py_getattr(cls, "_member_map_");
        if ops::has_exc() {
            ops::clear_exc();
            return cls;
        }
        let pairs: Vec<(String, PyVal)> = mmap
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Dict(d) => {
                        Some(d.iter_pairs().map(|(k, v)| (fmt::py_str(k), v)).collect())
                    }
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_default();
        let mut dups = Vec::new();
        for (name, member) in pairs {
            let canonical_name = fmt::py_str(ops::py_getattr(member, "name"));
            if name != canonical_name {
                dups.push(format!("{name} -> {canonical_name}"));
            }
        }
        if !dups.is_empty() {
            return raise_exc(
                "ValueError",
                format!("duplicate values found in enum: {}", dups.join(", ")),
            );
        }
        cls
    });

    make_module(
        "enum",
        vec![
            ("Enum".to_owned(), enum_cls),
            ("IntEnum".to_owned(), int_enum_cls),
            ("StrEnum".to_owned(), str_enum_cls),
            ("Flag".to_owned(), flag_cls),
            ("IntFlag".to_owned(), int_flag_cls),
            ("EnumType".to_owned(), enum_meta),
            ("EnumMeta".to_owned(), enum_meta),
            ("auto".to_owned(), auto_fn),
            ("unique".to_owned(), unique_fn),
        ],
    )
}
