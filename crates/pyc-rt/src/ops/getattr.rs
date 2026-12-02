//! Sequence unpacking and comprehensive `py_getattr` attribute resolution.

#[allow(unused_imports)]
use super::*;

/// Collects any Python iterable into a `Vec<PyVal>`.
pub fn collect_iterable(obj: PyVal) -> Vec<PyVal> {
    let it = py_get_iter(obj);
    if has_exc() {
        return Vec::new();
    }
    let mut out = Vec::new();
    loop {
        let v = py_iter_next(it);
        if has_exc() || v.is_stop_iter() {
            break;
        }
        out.push(v);
    }
    out
}

/// Unpacks element at signed `idx` (supports negative indexing from end).
pub fn py_unpack_get(seq: PyVal, idx: i64) -> PyVal {
    let Some(sid) = seq.as_obj() else {
        return crate::heap::raise_msg("TypeError", "cannot unpack non-iterable");
    };
    enum Got {
        Val(PyVal),
        ListAt(usize),
        Short,
        NotSeq,
    }
    let got = crate::arena::with_obj(sid, |o| match o {
        PyObject::List(pl) => {
            let len = pl.len() as i64;
            let actual = if idx < 0 { len + idx } else { idx };
            if actual >= 0 && actual < len {
                Got::ListAt(actual as usize)
            } else {
                Got::Short
            }
        }
        PyObject::Tuple(xs) => {
            let len = xs.len() as i64;
            let actual = if idx < 0 { len + idx } else { idx };
            if actual >= 0 && actual < len {
                Got::Val(xs[actual as usize])
            } else {
                Got::Short
            }
        }
        _ => Got::NotSeq,
    })
    .unwrap_or(Got::NotSeq);
    match got {
        Got::Val(v) => v,
        Got::ListAt(i) => crate::heap::list_get(sid, i).unwrap_or(PyVal::NONE),
        Got::Short => crate::heap::raise_msg("ValueError", "not enough values to unpack"),
        Got::NotSeq => crate::heap::raise_msg("TypeError", "cannot unpack object"),
    }
}

/// Materializes iterable into a list slice `[before .. len - after]`.
pub fn py_unpack_slice(val: PyVal, before: i64, after: i64) -> PyVal {
    let items = collect_iterable(val);
    if has_exc() {
        return PyVal::NONE;
    }
    let b = before.max(0) as usize;
    let a = after.max(0) as usize;
    if b + a > items.len() {
        return crate::heap::raise_msg("ValueError", "not enough values to unpack");
    }
    let end = items.len() - a;
    crate::heap::make_list(items[b..end].to_vec())
}

/// Attribute read (`getattr(obj, name)`).
/// Zero-sized stand-in for [`crate::heap::RuntimeState`] whose allocation helpers use only the
/// lock-free arena entry points; global runtime state is read lazily (and briefly) on cold paths.
pub(super) struct LockFreeRt;

impl LockFreeRt {
    #[inline]
    pub(super) fn alloc(&self, obj: PyObject) -> PyVal {
        crate::heap::alloc(obj)
    }

    #[inline]
    pub(super) fn make_str(&self, s: impl Into<String>) -> PyVal {
        crate::heap::make_str(s)
    }

    #[inline]
    pub(super) fn make_int(&self, i: i64) -> PyVal {
        crate::heap::make_int(i)
    }

    #[inline]
    pub(super) fn raise_msg(&self, name: &str, msg: impl Into<String>) -> PyVal {
        crate::heap::raise_msg(name, msg)
    }

    #[inline]
    pub(super) fn type_of(&self, v: PyVal) -> PyVal {
        with_rt(|rt| rt.type_of(v))
    }
}

pub fn py_getattr(obj: PyVal, name: &str) -> PyVal {
    enum FastDispatch {
        Instance(ObjId),
        Class(ObjId),
        Super {
            start_type: PyVal,
            sobj: PyVal,
            obj_type: PyVal,
        },
        Property(ObjId),
        NativeObj(ObjId),
        Other,
    }

    let dispatch = (|| {
        let Some(oid) = obj.as_obj() else {
            return FastDispatch::Other;
        };
        (crate::arena::with_obj(oid, |__o| match __o {
            PyObject::Instance(_) => FastDispatch::Instance(oid),
            PyObject::Class(_) => FastDispatch::Class(oid),
            PyObject::Super {
                start_type,
                obj: sobj,
                obj_type,
            } => FastDispatch::Super {
                start_type: *start_type,
                sobj: *sobj,
                obj_type: *obj_type,
            },
            PyObject::Property { .. } => FastDispatch::Property(oid),
            PyObject::NativeObj { .. } => FastDispatch::NativeObj(oid),
            _ => FastDispatch::Other,
        }))
        .unwrap_or(FastDispatch::Other)
    })();

    match dispatch {
        FastDispatch::Instance(oid) => return object_model::instance_getattr(obj, oid, name),
        FastDispatch::Class(cid) => return object_model::class_getattr(obj, cid, name),
        FastDispatch::Super {
            start_type,
            sobj,
            obj_type,
        } => return object_model::super_getattr(start_type, sobj, obj_type, name),
        FastDispatch::Property(pid) => return object_model::property_getattr(obj, pid, name),
        FastDispatch::NativeObj(nid) => {
            if name == "__class__" {
                return with_rt(|rt| rt.type_of(obj));
            }
            let (found, dyn_ga, tname) = (crate::arena::with_obj(nid, |__o| match __o {
                PyObject::NativeObj {
                    type_name, attrs, ..
                } => {
                    let f = attrs.iter().find(|(k, _)| k == name).map(|(_, v)| *v);
                    let ga = attrs
                        .iter()
                        .find(|(k, _)| k == "__getattr__")
                        .map(|(_, v)| *v);
                    (f, ga, type_name.clone())
                }
                _ => (None, None, String::new()),
            }))
            .unwrap_or((None, None, String::new()));
            if let Some(v) = found {
                return v;
            }
            if let Some(ga) = dyn_ga {
                let nval = crate::heap::make_str(name);
                return call_value(ga, &[nval], &[]);
            }
            return crate::heap::raise_msg(
                "AttributeError",
                format!("'{tname}' object has no attribute '{name}'"),
            );
        }
        FastDispatch::Other => {}
    }

    if name != "__class__"
        && name != "__dict__"
        && let Some(oid) = obj.as_obj()
    {
        let module_hit = crate::arena::with_obj(oid, |o| match o {
            PyObject::Module { name: mname, attrs } => {
                Some(attrs.get(name).ok_or_else(|| mname.clone()))
            }
            _ => None,
        })
        .flatten();
        match module_hit {
            Some(Ok(v)) => return v,
            Some(Err(mname)) => {
                return crate::heap::raise_msg(
                    "AttributeError",
                    format!("module '{mname}' has no attribute '{name}'"),
                );
            }
            None => {}
        }
    }

    (|rt: &LockFreeRt| {
        if name == "__class__" {
            return rt.type_of(obj);
        }
        let Some(oid) = obj.as_obj() else {
            if let Some(f) = obj.as_float() {
                match name {
                    "real" => return obj,
                    "imag" => return PyVal::from_float(0.0),
                    "conjugate" => {
                        return rt.alloc(PyObject::NativeFn {
                            name: "conjugate".to_owned(),
                            func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
                                PyVal::from_float(f)
                            })),
                        });
                    }
                    "is_integer" => {
                        return rt.alloc(PyObject::NativeFn {
                            name: "is_integer".to_owned(),
                            func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
                                PyVal::from_bool(f.is_finite() && f.fract() == 0.0)
                            })),
                        });
                    }
                    "as_integer_ratio" => {
                        return rt.alloc(PyObject::NativeFn {
                            name: "as_integer_ratio".to_owned(),
                            func: crate::heap::NativeFnWrapper(std::sync::Arc::new(move |_, _| {
                                if f.is_nan() {
                                    return crate::heap::raise_msg(
                                        "ValueError",
                                        "cannot convert NaN to integer ratio",
                                    );
                                }
                                if f.is_infinite() {
                                    return crate::heap::raise_msg(
                                        "OverflowError",
                                        "cannot convert Infinity to integer ratio",
                                    );
                                }
                                if f == 0.0 {
                                    return crate::heap::alloc(PyObject::Tuple(vec![
                                        crate::heap::make_int(0),
                                        crate::heap::make_int(1),
                                    ]));
                                }
                                let bits = f.to_bits();
                                let neg = (bits >> 63) != 0;
                                let raw_exp = ((bits >> 52) & 0x7FF) as i32;
                                let raw_frac = bits & 0x000F_FFFF_FFFF_FFFF;
                                let (mut mant, mut exp) = if raw_exp == 0 {
                                    (raw_frac, -1074i32)
                                } else {
                                    (raw_frac | (1u64 << 52), raw_exp - 1075)
                                };
                                let tz = mant.trailing_zeros();
                                mant >>= tz;
                                exp += tz as i32;
                                let (num_bi, den_bi) = if exp >= 0 {
                                    let mut n = BigInt::from(mant) << (exp as usize);
                                    if neg {
                                        n = -n;
                                    }
                                    (n, BigInt::from(1u8))
                                } else {
                                    let mut n = BigInt::from(mant);
                                    if neg {
                                        n = -n;
                                    }
                                    (n, BigInt::from(1u8) << ((-exp) as usize))
                                };
                                crate::heap::alloc(PyObject::Tuple(vec![
                                    crate::heap::make_bigint(num_bi),
                                    crate::heap::make_bigint(den_bi),
                                ]))
                            })),
                        });
                    }
                    _ => {}
                }
            }
            return rt.raise_msg(
                "AttributeError",
                format!("object has no attribute '{name}'"),
            );
        };

        #[allow(clippy::large_enum_variant)]
        enum AttrRes {
            Val(PyVal),
            Str(String),
            Alloc(PyObject),
            Err(String),
        }

        let res = match &crate::arena::shallow_snap(oid) {
            Some(PyObject::Func(pf)) => match name {
                "__name__" => AttrRes::Str(pf.name.clone()),
                "__qualname__" => AttrRes::Str(pf.qualname.clone()),
                "__doc__" => match &pf.doc {
                    Some(d) => AttrRes::Str(d.clone()),
                    None => AttrRes::Val(PyVal::NONE),
                },
                "__defaults__" => {
                    if pf.defaults.is_empty() {
                        AttrRes::Val(PyVal::NONE)
                    } else {
                        AttrRes::Alloc(PyObject::Tuple(pf.defaults.clone()))
                    }
                }
                "__code__" => {
                    let vararg_slots = usize::from(pf.has_vararg);
                    let kwarg_slots = usize::from(pf.has_kwarg);
                    let pos_count = pf
                        .param_names
                        .len()
                        .saturating_sub(vararg_slots + kwarg_slots + pf.kwonly_count as usize);
                    AttrRes::Alloc(PyObject::CodeObj {
                        name: pf.name.clone(),
                        qualname: pf.qualname.clone(),
                        filename: "<compiled>".to_owned(),
                        firstlineno: 1,
                        argcount: pos_count as i64,
                        varnames: pf.param_names.clone(),
                    })
                }
                _ => {
                    if let Some((_, v)) = pf.attrs.iter().find(|(k, _)| k == name) {
                        AttrRes::Val(*v)
                    } else {
                        AttrRes::Err(format!("'function' object has no attribute '{name}'"))
                    }
                }
            },
            Some(PyObject::CodeObj {
                name: cname,
                qualname,
                filename,
                firstlineno,
                argcount,
                varnames,
            }) => match name {
                "co_name" => AttrRes::Str(cname.clone()),
                "co_qualname" => AttrRes::Str(qualname.clone()),
                "co_filename" => AttrRes::Str(filename.clone()),
                "co_firstlineno" => return rt.make_int(*firstlineno),
                "co_argcount" => return rt.make_int(*argcount),
                "co_posonlyargcount" | "co_kwonlyargcount" | "co_flags" | "co_stacksize" => {
                    return rt.make_int(0);
                }
                "co_nlocals" => return rt.make_int(varnames.len() as i64),
                "co_varnames" => {
                    let names = varnames.clone();
                    let vals: Vec<PyVal> = names.into_iter().map(|s| rt.make_str(s)).collect();
                    return rt.alloc(PyObject::Tuple(vals));
                }
                "co_freevars" | "co_cellvars" | "co_names" | "co_consts" => {
                    return rt.alloc(PyObject::Tuple(Vec::new()));
                }
                "co_code" => return rt.alloc(PyObject::Bytes(Vec::new())),
                _ => AttrRes::Err(format!("'code' object has no attribute '{name}'")),
            },
            Some(PyObject::Frame(fr)) => match name {
                "f_code" => AttrRes::Val(fr.code),
                "f_globals" => AttrRes::Val(fr.globals),
                "f_locals" => {
                    if fr.frame_id != 0
                        && let Some(live) = crate::frame::live_frame_locals(fr.frame_id)
                    {
                        return live;
                    }
                    AttrRes::Val(fr.locals)
                }
                "f_builtins" => AttrRes::Val(fr.builtins),
                "f_back" => AttrRes::Val(fr.back.unwrap_or(PyVal::NONE)),
                "f_lineno" => {
                    let ln = if fr.frame_id != 0 {
                        crate::frame::live_frame_lineno(fr.frame_id).unwrap_or(fr.lineno)
                    } else {
                        fr.lineno
                    };
                    return rt.make_int(ln);
                }
                "f_lasti" => {
                    let li = if fr.frame_id != 0 {
                        crate::frame::live_frame_lasti(fr.frame_id).unwrap_or(fr.lasti)
                    } else {
                        fr.lasti
                    };
                    return rt.make_int(li);
                }
                "f_trace" => {
                    if fr.frame_id != 0
                        && let Some(tr) = crate::frame::live_frame_trace(fr.frame_id)
                    {
                        return tr.unwrap_or(PyVal::NONE);
                    }
                    AttrRes::Val(fr.trace.unwrap_or(PyVal::NONE))
                }
                "f_trace_lines" => AttrRes::Val(PyVal::from_bool(fr.trace_lines)),
                "f_trace_opcodes" => AttrRes::Val(PyVal::from_bool(fr.trace_opcodes)),
                "clear" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::FrameClear,
                }),
                _ => AttrRes::Err(format!("'frame' object has no attribute '{name}'")),
            },
            Some(PyObject::Traceback(tb)) => match name {
                "tb_frame" => AttrRes::Val(tb.frame),
                "tb_lineno" => return rt.make_int(tb.lineno),
                "tb_lasti" => return rt.make_int(tb.lasti),
                "tb_next" => AttrRes::Val(tb.next.unwrap_or(PyVal::NONE)),
                _ => AttrRes::Err(format!("'traceback' object has no attribute '{name}'")),
            },
            Some(PyObject::Module { name: mname, attrs }) => {
                if name == "__dict__" {
                    return crate::hooks::live_module_dict_view(obj);
                } else if let Some(v) = attrs.get(name) {
                    AttrRes::Val(v)
                } else {
                    AttrRes::Err(format!("module '{mname}' has no attribute '{name}'"))
                }
            }
            Some(PyObject::Exception(exc)) => match name {
                "args" => AttrRes::Alloc(PyObject::Tuple(exc.args.clone())),
                "__traceback__" => {
                    return crate::frame::get_or_materialize_exc_traceback(obj);
                }
                "__cause__" => AttrRes::Val(exc.cause.unwrap_or(PyVal::NONE)),
                "__context__" => AttrRes::Val(exc.context.unwrap_or(PyVal::NONE)),
                "__suppress_context__" => AttrRes::Val(PyVal::from_bool(exc.suppress_context)),
                "__notes__" => match exc.notes {
                    Some(n) => AttrRes::Val(n),
                    None => AttrRes::Err(format!(
                        "'{}' object has no attribute '__notes__'",
                        exc.type_name
                    )),
                },
                "with_traceback" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcWithTraceback,
                }),
                "add_note" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcAddNote,
                }),
                "value" if exc.type_name == "StopIteration" => {
                    AttrRes::Val(exc.args.first().copied().unwrap_or(PyVal::NONE))
                }
                "message" if exc.exceptions.is_some() => {
                    AttrRes::Val(exc.args.first().copied().unwrap_or(PyVal::NONE))
                }
                "exceptions" if exc.exceptions.is_some() => {
                    AttrRes::Alloc(PyObject::Tuple(exc.exceptions.clone().unwrap_or_default()))
                }
                "split" if exc.exceptions.is_some() => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcGroupSplit,
                }),
                "subgroup" if exc.exceptions.is_some() => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ExcGroupSubgroup,
                }),
                _ => {
                    if let Some((_, v)) = exc.extra_attrs.iter().find(|(k, _)| k == name) {
                        AttrRes::Val(*v)
                    } else if let Some(v) = crate::heap::class_lookup_arena(exc.class, name) {
                        // Bind method if class attr is a function.
                        let is_fn = v.as_obj().is_some_and(|fid| {
                            crate::arena::with_obj(fid, |o| matches!(o, PyObject::Func(_)))
                                .unwrap_or(false)
                        });
                        if is_fn {
                            AttrRes::Alloc(PyObject::BoundMethod {
                                receiver: obj,
                                func: v,
                            })
                        } else {
                            AttrRes::Val(v)
                        }
                    } else {
                        AttrRes::Err(format!(
                            "'{}' object has no attribute '{name}'",
                            exc.type_name
                        ))
                    }
                }
            },
            Some(PyObject::Str(_)) => {
                let kind = match name {
                    "upper" => Some(BuiltinMethodKind::StrUpper),
                    "lower" => Some(BuiltinMethodKind::StrLower),
                    "strip" => Some(BuiltinMethodKind::StrStrip),
                    "lstrip" => Some(BuiltinMethodKind::StrLStrip),
                    "rstrip" => Some(BuiltinMethodKind::StrRStrip),
                    "split" => Some(BuiltinMethodKind::StrSplit),
                    "rsplit" => Some(BuiltinMethodKind::StrRSplit),
                    "splitlines" => Some(BuiltinMethodKind::StrSplitLines),
                    "join" => Some(BuiltinMethodKind::StrJoin),
                    "replace" => Some(BuiltinMethodKind::StrReplace),
                    "startswith" => Some(BuiltinMethodKind::StrStartsWith),
                    "endswith" => Some(BuiltinMethodKind::StrEndsWith),
                    "find" => Some(BuiltinMethodKind::StrFind),
                    "rfind" => Some(BuiltinMethodKind::StrRFind),
                    "index" => Some(BuiltinMethodKind::StrIndex),
                    "rindex" => Some(BuiltinMethodKind::StrRIndex),
                    "count" => Some(BuiltinMethodKind::StrCount),
                    "isdigit" => Some(BuiltinMethodKind::StrIsDigit),
                    "isalpha" => Some(BuiltinMethodKind::StrIsAlpha),
                    "isalnum" => Some(BuiltinMethodKind::StrIsAlnum),
                    "isspace" => Some(BuiltinMethodKind::StrIsSpace),
                    "isascii" => Some(BuiltinMethodKind::StrIsAscii),
                    "isdecimal" => Some(BuiltinMethodKind::StrIsDecimal),
                    "isnumeric" => Some(BuiltinMethodKind::StrIsNumeric),
                    "isidentifier" => Some(BuiltinMethodKind::StrIsIdentifier),
                    "islower" => Some(BuiltinMethodKind::StrIsLower),
                    "isupper" => Some(BuiltinMethodKind::StrIsUpper),
                    "istitle" => Some(BuiltinMethodKind::StrIsTitle),
                    "isprintable" => Some(BuiltinMethodKind::StrIsPrintable),
                    "title" => Some(BuiltinMethodKind::StrTitle),
                    "capitalize" => Some(BuiltinMethodKind::StrCapitalize),
                    "swapcase" => Some(BuiltinMethodKind::StrSwapCase),
                    "casefold" => Some(BuiltinMethodKind::StrCaseFold),
                    "removeprefix" => Some(BuiltinMethodKind::StrRemovePrefix),
                    "removesuffix" => Some(BuiltinMethodKind::StrRemoveSuffix),
                    "partition" => Some(BuiltinMethodKind::StrPartition),
                    "rpartition" => Some(BuiltinMethodKind::StrRPartition),
                    "center" => Some(BuiltinMethodKind::StrCenter),
                    "ljust" => Some(BuiltinMethodKind::StrLJust),
                    "rjust" => Some(BuiltinMethodKind::StrRJust),
                    "zfill" => Some(BuiltinMethodKind::StrZFill),
                    "expandtabs" => Some(BuiltinMethodKind::StrExpandTabs),
                    "translate" => Some(BuiltinMethodKind::StrTranslate),
                    "format" => Some(BuiltinMethodKind::StrFormat),
                    "format_map" => Some(BuiltinMethodKind::StrFormatMap),
                    "encode" => Some(BuiltinMethodKind::StrEncode),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'str' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::List(_)) => {
                let kind = match name {
                    "append" => Some(BuiltinMethodKind::ListAppend),
                    "extend" => Some(BuiltinMethodKind::ListExtend),
                    "pop" => Some(BuiltinMethodKind::ListPop),
                    "insert" => Some(BuiltinMethodKind::ListInsert),
                    "remove" => Some(BuiltinMethodKind::ListRemove),
                    "reverse" => Some(BuiltinMethodKind::ListReverse),
                    "sort" => Some(BuiltinMethodKind::ListSort),
                    "copy" => Some(BuiltinMethodKind::ListCopy),
                    "clear" => Some(BuiltinMethodKind::ListClear),
                    "index" => Some(BuiltinMethodKind::ListIndex),
                    "count" => Some(BuiltinMethodKind::ListCount),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'list' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::Tuple(_)) => {
                let kind = match name {
                    "count" => Some(BuiltinMethodKind::TupleCount),
                    "index" => Some(BuiltinMethodKind::TupleIndex),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'tuple' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::Dict(_)) => {
                let kind = match name {
                    "get" => Some(BuiltinMethodKind::DictGet),
                    "keys" => Some(BuiltinMethodKind::DictKeys),
                    "values" => Some(BuiltinMethodKind::DictValues),
                    "items" => Some(BuiltinMethodKind::DictItems),
                    "pop" => Some(BuiltinMethodKind::DictPop),
                    "popitem" => Some(BuiltinMethodKind::DictPopItem),
                    "update" => Some(BuiltinMethodKind::DictUpdate),
                    "setdefault" => Some(BuiltinMethodKind::DictSetDefault),
                    "copy" => Some(BuiltinMethodKind::DictCopy),
                    "clear" => Some(BuiltinMethodKind::DictClear),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'dict' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::DictView { kind, .. }) => {
                if name == "isdisjoint" && matches!(kind, DictViewKind::Keys | DictViewKind::Items)
                {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::DictViewIsDisjoint,
                    })
                } else {
                    AttrRes::Err(format!(
                        "'{}' object has no attribute '{name}'",
                        kind.type_name()
                    ))
                }
            }
            Some(PyObject::Set(_)) => {
                let kind = match name {
                    "add" => Some(BuiltinMethodKind::SetAdd),
                    "remove" => Some(BuiltinMethodKind::SetRemove),
                    "discard" => Some(BuiltinMethodKind::SetDiscard),
                    "pop" => Some(BuiltinMethodKind::SetPop),
                    "update" => Some(BuiltinMethodKind::SetUpdate),
                    "union" => Some(BuiltinMethodKind::SetUnion),
                    "intersection" => Some(BuiltinMethodKind::SetIntersection),
                    "difference" => Some(BuiltinMethodKind::SetDifference),
                    "symmetric_difference" => Some(BuiltinMethodKind::SetSymmetricDifference),
                    "issubset" => Some(BuiltinMethodKind::SetIsSubset),
                    "issuperset" => Some(BuiltinMethodKind::SetIsSuperset),
                    "isdisjoint" => Some(BuiltinMethodKind::SetIsDisjoint),
                    "copy" => Some(BuiltinMethodKind::SetCopy),
                    "clear" => Some(BuiltinMethodKind::SetClear),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'set' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::Bytes(_)) => {
                let kind = match name {
                    "decode" => Some(BuiltinMethodKind::BytesDecode),
                    "hex" => Some(BuiltinMethodKind::BytesHex),
                    "upper" => Some(BuiltinMethodKind::BytesUpper),
                    "lower" => Some(BuiltinMethodKind::BytesLower),
                    "strip" => Some(BuiltinMethodKind::BytesStrip),
                    "lstrip" => Some(BuiltinMethodKind::BytesLStrip),
                    "rstrip" => Some(BuiltinMethodKind::BytesRStrip),
                    "split" => Some(BuiltinMethodKind::BytesSplit),
                    "rsplit" => Some(BuiltinMethodKind::BytesRSplit),
                    "join" => Some(BuiltinMethodKind::BytesJoin),
                    "replace" => Some(BuiltinMethodKind::BytesReplace),
                    "startswith" => Some(BuiltinMethodKind::BytesStartsWith),
                    "endswith" => Some(BuiltinMethodKind::BytesEndsWith),
                    "find" => Some(BuiltinMethodKind::BytesFind),
                    "rfind" => Some(BuiltinMethodKind::BytesRFind),
                    "index" => Some(BuiltinMethodKind::BytesIndex),
                    "count" => Some(BuiltinMethodKind::BytesCount),
                    "removeprefix" => Some(BuiltinMethodKind::BytesRemovePrefix),
                    "removesuffix" => Some(BuiltinMethodKind::BytesRemoveSuffix),
                    "partition" => Some(BuiltinMethodKind::BytesPartition),
                    "rpartition" => Some(BuiltinMethodKind::BytesRPartition),
                    _ => None,
                };
                match kind {
                    Some(k) => AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: k,
                    }),
                    None => AttrRes::Err(format!("'bytes' object has no attribute '{name}'")),
                }
            }
            Some(PyObject::Complex(r, i)) => match name {
                "real" => AttrRes::Val(PyVal::from_float(*r)),
                "imag" => AttrRes::Val(PyVal::from_float(*i)),
                _ => AttrRes::Err(format!("'complex' object has no attribute '{name}'")),
            },
            Some(PyObject::Thread(th)) => match name {
                "start" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ThreadStart,
                }),
                "join" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ThreadJoin,
                }),
                "is_alive" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ThreadIsAlive,
                }),
                "name" => AttrRes::Str(th.name.clone()),
                _ => AttrRes::Err(format!("'Thread' object has no attribute '{name}'")),
            },
            Some(PyObject::Lock(_)) => match name {
                "acquire" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::LockAcquire,
                }),
                "release" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::LockRelease,
                }),
                "__enter__" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::LockEnter,
                }),
                "__exit__" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::LockExit,
                }),
                _ => AttrRes::Err(format!("'lock' object has no attribute '{name}'")),
            },
            Some(PyObject::Event(_)) => match name {
                "set" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::EventSet,
                }),
                "clear" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::EventClear,
                }),
                "is_set" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::EventIsSet,
                }),
                "wait" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::EventWait,
                }),
                _ => AttrRes::Err(format!("'Event' object has no attribute '{name}'")),
            },
            Some(PyObject::Queue(_)) => match name {
                "put" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::QueuePut,
                }),
                "get" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::QueueGet,
                }),
                "empty" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::QueueEmpty,
                }),
                "qsize" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::QueueQsize,
                }),
                _ => AttrRes::Err(format!("'Queue' object has no attribute '{name}'")),
            },
            Some(PyObject::Generator(g)) => match (g.kind, name) {
                (PyGenKind::Generator | PyGenKind::Coroutine, "send") => {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::GenSend,
                    })
                }
                (PyGenKind::Generator | PyGenKind::Coroutine, "throw") => {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::GenThrow,
                    })
                }
                (PyGenKind::Generator | PyGenKind::Coroutine, "close") => {
                    AttrRes::Alloc(PyObject::BuiltinMethod {
                        receiver: obj,
                        kind: BuiltinMethodKind::GenClose,
                    })
                }
                (PyGenKind::Generator, "__iter__") => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::GenIter,
                }),
                (PyGenKind::Generator, "__next__") => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::GenNext,
                }),
                (PyGenKind::AsyncGen, "__aiter__") => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::AsyncGenAiter,
                }),
                (PyGenKind::AsyncGen, "__anext__") => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::AsyncGenAnext,
                }),
                (_, "__name__") => AttrRes::Str(g.name.clone()),
                (PyGenKind::Generator, "gi_running")
                | (PyGenKind::Coroutine, "cr_running")
                | (PyGenKind::AsyncGen, "ag_running") => AttrRes::Val(PyVal::from_bool(g.running)),
                _ => AttrRes::Err(format!("generator/coroutine has no attribute '{name}'")),
            },
            Some(PyObject::AsyncTask(_)) => match name {
                "done" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::TaskDone,
                }),
                "result" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::TaskResult,
                }),
                _ => AttrRes::Err(format!("'Task' object has no attribute '{name}'")),
            },
            Some(PyObject::ContextVar { name: cname, .. }) => match name {
                "name" => AttrRes::Str(cname.clone()),
                "get" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextVarGet,
                }),
                "set" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextVarSet,
                }),
                "reset" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextVarReset,
                }),
                _ => AttrRes::Err(format!("'ContextVar' object has no attribute '{name}'")),
            },
            Some(PyObject::Context(_)) => match name {
                "run" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextRun,
                }),
                "copy" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextCopy,
                }),
                "get" => AttrRes::Alloc(PyObject::BuiltinMethod {
                    receiver: obj,
                    kind: BuiltinMethodKind::ContextGet,
                }),
                _ => AttrRes::Err(format!("'Context' object has no attribute '{name}'")),
            },
            Some(PyObject::ContextToken { old_val, .. }) => match name {
                "old_value" => AttrRes::Val(old_val.unwrap_or(PyVal::NONE)),
                _ => AttrRes::Err(format!("'Token' object has no attribute '{name}'")),
            },
            Some(PyObject::NativeFn { name: fname, .. }) => match name {
                "__name__" | "__qualname__" => AttrRes::Str(fname.clone()),
                _ => AttrRes::Err(format!(
                    "'builtin_function_or_method' object has no attribute '{name}'"
                )),
            },
            Some(PyObject::CompiledCode { filename, mode, .. }) => match name {
                "co_filename" => AttrRes::Str(filename.clone()),
                "co_name" => AttrRes::Str(match mode.as_str() {
                    "eval" => "<eval>".to_owned(),
                    "single" => "<single>".to_owned(),
                    _ => "<module>".to_owned(),
                }),
                _ => AttrRes::Err(format!("'code' object has no attribute '{name}'")),
            },
            Some(PyObject::NativeObj {
                type_name, attrs, ..
            }) => {
                if let Some((_, v)) = attrs.iter().find(|(k, _)| k == name) {
                    AttrRes::Val(*v)
                } else {
                    AttrRes::Err(format!("'{type_name}' object has no attribute '{name}'"))
                }
            }
            _ => AttrRes::Err(format!("object has no attribute '{name}'")),
        };

        match res {
            AttrRes::Val(v) => v,
            AttrRes::Str(s) => rt.make_str(s),
            AttrRes::Alloc(o) => rt.alloc(o),
            AttrRes::Err(msg) => rt.raise_msg("AttributeError", msg),
        }
    })(&LockFreeRt)
}
