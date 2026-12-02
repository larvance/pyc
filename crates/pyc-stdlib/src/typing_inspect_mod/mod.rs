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

mod dataclasses_mod;
mod enum_mod;
mod typing_mod;

pub(crate) use dataclasses_mod::build_dataclasses_module;
#[allow(unused_imports)]
use dataclasses_mod::*;
pub(crate) use enum_mod::build_enum_module;
#[allow(unused_imports)]
use enum_mod::*;
pub(crate) use typing_mod::build_typing_module;
#[allow(unused_imports)]
use typing_mod::*;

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
