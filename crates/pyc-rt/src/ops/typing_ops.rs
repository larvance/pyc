//! PEP 604 union types (`X | Y`) and PEP 585 `GenericAlias` construction.

#[allow(unused_imports)]
use super::*;

pub(super) fn flatten_union_arg(v: PyVal, out: &mut Vec<PyVal>) {
    let norm = if v.is_none() {
        with_rt(|rt| rt.type_of(PyVal::NONE))
    } else {
        v
    };
    if let Some(id) = norm.as_obj() {
        let nested_args = crate::arena::with_obj(id, |o| match o {
            PyObject::NativeObj {
                type_name, attrs, ..
            } if type_name == "types.UnionType" => {
                attrs.iter().find(|(k, _)| k == "__args__").map(|(_, a)| *a)
            }
            _ => None,
        })
        .flatten();
        if let Some(na) = nested_args {
            for item in collect_iterable(na) {
                if !out.contains(&item) {
                    out.push(item);
                }
            }
            return;
        }
    }
    if !out.contains(&norm) {
        out.push(norm);
    }
}

/// Constructs a PEP 604 `types.UnionType` (`X | Y`) with `__args__`, `__or__`, `__ror__`,
/// `__instancecheck__`, `__subclasscheck__`, and `__eq__`.
pub fn make_pep604_union(lhs: PyVal, rhs: PyVal) -> PyVal {
    let mut flat = Vec::new();
    flatten_union_arg(lhs, &mut flat);
    flatten_union_arg(rhs, &mut flat);
    if flat.len() == 1 {
        return flat[0];
    }
    make_pep604_union_from_vec(flat)
}

pub fn make_pep604_union_from_vec(flat: Vec<PyVal>) -> PyVal {
    let args_tup = crate::heap::alloc(PyObject::Tuple(flat.clone()));
    let flat_ic = flat.clone();
    let inst_check = crate::heap::alloc(PyObject::NativeFn {
        name: "__instancecheck__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&inst) = cargs.first() else {
                return PyVal::FALSE;
            };
            let isinst = with_rt(|rt| {
                rt.builtins
                    .get("isinstance")
                    .copied()
                    .unwrap_or(PyVal::NONE)
            });
            for &t in &flat_ic {
                let r = call_value(isinst, &[inst, t], &[]);
                if has_exc() {
                    return PyVal::NONE;
                }
                if py_truthy(r) {
                    return PyVal::TRUE;
                }
            }
            PyVal::FALSE
        })),
    });
    let flat_sc = flat.clone();
    let sub_check = crate::heap::alloc(PyObject::NativeFn {
        name: "__subclasscheck__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&sub) = cargs.first() else {
                return PyVal::FALSE;
            };
            let issub = with_rt(|rt| {
                rt.builtins
                    .get("issubclass")
                    .copied()
                    .unwrap_or(PyVal::NONE)
            });
            for &t in &flat_sc {
                let r = call_value(issub, &[sub, t], &[]);
                if has_exc() {
                    return PyVal::NONE;
                }
                if py_truthy(r) {
                    return PyVal::TRUE;
                }
            }
            PyVal::FALSE
        })),
    });
    let flat_or = flat.clone();
    let or_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__or__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return with_rt(|rt| rt.not_implemented);
            };
            let mut next = flat_or.clone();
            flatten_union_arg(other, &mut next);
            make_pep604_union_from_vec(next)
        })),
    });
    let flat_ror = flat.clone();
    let ror_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__ror__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return with_rt(|rt| rt.not_implemented);
            };
            let mut next = Vec::new();
            flatten_union_arg(other, &mut next);
            for &x in &flat_ror {
                if !next.contains(&x) {
                    next.push(x);
                }
            }
            make_pep604_union_from_vec(next)
        })),
    });
    let flat_eq = flat.clone();
    let eq_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__eq__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return PyVal::FALSE;
            };
            let o_args = other.as_obj().and_then(|id| {
                crate::arena::with_obj(id, |o| match o {
                    PyObject::NativeObj {
                        type_name, attrs, ..
                    } if type_name == "types.UnionType" => {
                        attrs.iter().find(|(k, _)| k == "__args__").map(|(_, a)| *a)
                    }
                    _ => None,
                })
                .flatten()
            });
            let Some(oa) = o_args else {
                return PyVal::FALSE;
            };
            let o_vec = collect_iterable(oa);
            PyVal::from_bool(
                o_vec.len() == flat_eq.len() && flat_eq.iter().all(|x| o_vec.contains(x)),
            )
        })),
    });
    let repr_parts: Vec<String> = flat
        .iter()
        .map(|&v| {
            v.as_obj()
                .and_then(|id| {
                    crate::arena::with_obj(id, |o| match o {
                        PyObject::Class(c) => Some(c.name.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| fmt::py_repr(v))
        })
        .collect();
    let repr_str = repr_parts.join(" | ");
    let repr_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__repr__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
            crate::heap::make_str(&repr_str)
        })),
    });
    crate::heap::alloc(PyObject::NativeObj {
        type_name: "types.UnionType".to_owned(),
        payload: crate::heap::NativePayload(std::sync::Arc::new(())),
        attrs: vec![
            ("__args__".to_owned(), args_tup),
            ("__instancecheck__".to_owned(), inst_check),
            ("__subclasscheck__".to_owned(), sub_check),
            ("__or__".to_owned(), or_fn),
            ("__ror__".to_owned(), ror_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__str__".to_owned(), repr_fn),
        ],
    })
}

/// Constructs a PEP 585 `types.GenericAlias` (`list[int]`, `dict[str, int]`, etc.).
pub fn make_generic_alias(origin: PyVal, key: PyVal) -> PyVal {
    let args_vec: Vec<PyVal> = key
        .as_obj()
        .and_then(|id| {
            crate::arena::with_obj(id, |o| match o {
                PyObject::Tuple(xs) => Some(xs.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| vec![key]);
    let args_tup = crate::heap::alloc(PyObject::Tuple(args_vec.clone()));
    let call_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__call__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, ckw| {
            call_value(origin, cargs, ckw)
        })),
    });
    let orig_name = origin
        .as_obj()
        .and_then(|id| {
            crate::arena::with_obj(id, |o| match o {
                PyObject::Class(c) => Some(c.name.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| fmt::py_repr(origin));
    let arg_names: Vec<String> = args_vec
        .iter()
        .map(|&v| {
            v.as_obj()
                .and_then(|id| {
                    crate::arena::with_obj(id, |o| match o {
                        PyObject::Class(c) => Some(c.name.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| fmt::py_repr(v))
        })
        .collect();
    let repr_s = format!("{orig_name}[{}]", arg_names.join(", "));
    let repr_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__repr__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
            crate::heap::make_str(&repr_s)
        })),
    });
    let eq_origin = origin;
    let eq_args = args_vec;
    let eq_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__eq__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return PyVal::FALSE;
            };
            let o_orig = py_getattr(other, "__origin__");
            if has_exc() {
                clear_exc();
                return PyVal::FALSE;
            }
            let o_args = py_getattr(other, "__args__");
            if has_exc() {
                clear_exc();
                return PyVal::FALSE;
            }
            let o_vec = collect_iterable(o_args);
            PyVal::from_bool(
                py_eq(eq_origin, o_orig)
                    && eq_args.len() == o_vec.len()
                    && eq_args.iter().zip(o_vec.iter()).all(|(&a, &b)| py_eq(a, b)),
            )
        })),
    });
    let self_ref: std::sync::Arc<std::sync::Mutex<Option<PyVal>>> =
        std::sync::Arc::new(std::sync::Mutex::new(None));
    let sr1 = std::sync::Arc::clone(&self_ref);
    let or_fn = crate::heap::alloc(PyObject::NativeFn {
        name: "__or__".to_owned(),
        func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |cargs, _| {
            let Some(&other) = cargs.first() else {
                return with_rt(|rt| rt.not_implemented);
            };
            let me = sr1.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
            make_pep604_union(me, other)
        })),
    });
    let obj = crate::heap::alloc(PyObject::NativeObj {
        type_name: "types.GenericAlias".to_owned(),
        payload: crate::heap::NativePayload(std::sync::Arc::new(())),
        attrs: vec![
            ("__origin__".to_owned(), origin),
            ("__args__".to_owned(), args_tup),
            ("__call__".to_owned(), call_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__str__".to_owned(), repr_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__or__".to_owned(), or_fn),
        ],
    });
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}
