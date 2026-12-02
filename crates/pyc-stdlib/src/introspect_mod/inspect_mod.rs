//! `inspect` signature, frame, and source introspection.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_frame_info_obj(frame_val: PyVal, lineno: i64, context: i64) -> PyVal {
    let (file, func) = frame_val
        .as_obj()
        .and_then(|fid| {
            arena::with_obj(fid, |o| match o {
                PyObject::Frame(fr) => Some(fr.code),
                _ => None,
            })
            .flatten()
        })
        .and_then(|cv| {
            cv.as_obj().and_then(|cid| {
                arena::with_obj(cid, |o| match o {
                    PyObject::CodeObj { name, filename, .. } => {
                        Some((filename.clone(), name.clone()))
                    }
                    _ => None,
                })
                .flatten()
            })
        })
        .unwrap_or_else(|| ("<unknown>".to_owned(), "<module>".to_owned()));

    let (code_context, index_v) = if context > 0 {
        if let Some(src_line) = frame::read_source_line(&file, lineno) {
            (
                py_list_val(vec![py_str_val(format!("{src_line}\n"))]),
                py_int_val(0),
            )
        } else {
            (PyVal::NONE, PyVal::NONE)
        }
    } else {
        (PyVal::NONE, PyVal::NONE)
    };

    let f_v = py_str_val(&file);
    let ln_v = py_int_val(lineno.max(1));
    let fn_v = py_str_val(&func);
    let fields = vec![frame_val, f_v, ln_v, fn_v, code_context, index_v];
    let get_fields = fields.clone();
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(idx) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "FrameInfo indices must be integers");
        };
        let len = get_fields.len() as i64;
        let i = if idx < 0 { len + idx } else { idx };
        if i < 0 || i >= len {
            return raise_exc("IndexError", "FrameInfo index out of range");
        }
        get_fields[i as usize]
    });
    let iter_fields = fields.clone();
    let iter_fn = make_fn("__iter__", move |_, _| {
        let tup = py_tuple_val(iter_fields.clone());
        ops::py_get_iter(tup)
    });
    let len_fn = make_fn("__len__", |_, _| py_int_val(6));
    let field_names = py_tuple_val(vec![
        py_str_val("frame"),
        py_str_val("filename"),
        py_str_val("lineno"),
        py_str_val("function"),
        py_str_val("code_context"),
        py_str_val("index"),
    ]);
    make_native_obj(
        "FrameInfo",
        vec![
            ("frame".to_owned(), frame_val),
            ("filename".to_owned(), f_v),
            ("lineno".to_owned(), ln_v),
            ("function".to_owned(), fn_v),
            ("code_context".to_owned(), code_context),
            ("index".to_owned(), index_v),
            ("_fields".to_owned(), field_names),
            ("__getitem__".to_owned(), getitem),
            ("__iter__".to_owned(), iter_fn),
            ("__len__".to_owned(), len_fn),
        ],
    )
}

pub(super) fn cleandoc_str(doc: &str) -> String {
    let lines: Vec<String> = doc
        .replace('\t', "        ")
        .lines()
        .map(str::to_owned)
        .collect();
    if lines.is_empty() {
        return String::new();
    }
    let mut margin = usize::MAX;
    for line in lines.iter().skip(1) {
        let trimmed = line.trim_start();
        if !trimmed.is_empty() {
            margin = margin.min(line.len() - trimmed.len());
        }
    }
    let mut out = Vec::with_capacity(lines.len());
    out.push(lines[0].trim().to_owned());
    for line in lines.iter().skip(1) {
        if margin < usize::MAX && line.len() >= margin {
            out.push(line[margin..].trim_end().to_owned());
        } else {
            out.push(line.trim_end().to_owned());
        }
    }
    while out.last().is_some_and(String::is_empty) {
        out.pop();
    }
    while out.first().is_some_and(String::is_empty) {
        out.remove(0);
    }
    out.join("\n")
}

pub(crate) fn build_inspect_module() -> PyVal {
    let currentframe_fn = make_fn("currentframe", |_, _| {
        frame::materialize_frame_at(0).unwrap_or(PyVal::NONE)
    });

    let stack_fn = make_fn("stack", |args, kw| {
        let context = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "context"))
            .and_then(as_i64)
            .unwrap_or(1);
        let mut out = Vec::new();
        let mut cur = frame::materialize_frame_at(0);
        let mut seen = FxHashSet::default();
        while let Some(fv) = cur {
            let Some(fid) = fv.as_obj() else {
                break;
            };
            if !seen.insert(fid) {
                break;
            }
            let info = arena::with_obj(fid, |o| match o {
                PyObject::Frame(fr) => Some((fr.lineno, fr.back)),
                _ => None,
            })
            .flatten();
            let Some((lineno, back)) = info else {
                break;
            };
            out.push(make_frame_info_obj(fv, lineno, context));
            cur = back;
        }
        py_list_val(out)
    });

    let trace_fn = make_fn("trace", |args, kw| {
        let context = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "context"))
            .and_then(as_i64)
            .unwrap_or(1);
        let active = with_thread(|ts| ts.handled_exc_stack.last().copied());
        let Some(exc) = active else {
            return py_list_val(Vec::new());
        };
        let mut cur = Some(frame::get_or_materialize_exc_traceback(exc));
        let mut out = Vec::new();
        let mut seen = FxHashSet::default();
        while let Some(tv) = cur {
            if tv.is_none() {
                break;
            }
            let Some(tid) = tv.as_obj() else {
                break;
            };
            if !seen.insert(tid) {
                break;
            }
            let info = arena::with_obj(tid, |o| match o {
                PyObject::Traceback(tb) => Some((tb.frame, tb.lineno, tb.next)),
                _ => None,
            })
            .flatten();
            let Some((fv, lineno, next_tb)) = info else {
                break;
            };
            out.push(make_frame_info_obj(fv, lineno, context));
            cur = next_tb;
        }
        py_list_val(out)
    });

    let getframeinfo_fn = make_fn("getframeinfo", |args, kw| {
        let Some(&obj) = args.first() else {
            return raise_exc(
                "TypeError",
                "getframeinfo() missing required argument 'frame'",
            );
        };
        let context = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "context"))
            .and_then(as_i64)
            .unwrap_or(1);
        let (fv, lineno) = obj
            .as_obj()
            .and_then(|id| {
                arena::with_obj(id, |o| match o {
                    PyObject::Frame(fr) => Some((obj, fr.lineno)),
                    PyObject::Traceback(tb) => Some((tb.frame, tb.lineno)),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or((obj, 1));
        let fi = make_frame_info_obj(fv, lineno, context);
        let filename = ops::py_getattr(fi, "filename");
        let lineno_v = ops::py_getattr(fi, "lineno");
        let function = ops::py_getattr(fi, "function");
        let code_context = ops::py_getattr(fi, "code_context");
        let index = ops::py_getattr(fi, "index");
        make_native_obj(
            "Traceback",
            vec![
                ("filename".to_owned(), filename),
                ("lineno".to_owned(), lineno_v),
                ("function".to_owned(), function),
                ("code_context".to_owned(), code_context),
                ("index".to_owned(), index),
            ],
        )
    });

    let make_pred = |name: &'static str, f: fn(&PyObject) -> bool| {
        make_fn(name, move |args, _| {
            let res = args
                .first()
                .and_then(|v| v.as_obj())
                .and_then(|id| arena::with_obj(id, f))
                .unwrap_or(false);
            PyVal::from_bool(res)
        })
    };

    let getdoc_fn = make_fn("getdoc", |args, _| {
        let Some(&obj) = args.first() else {
            return PyVal::NONE;
        };
        let doc = ops::py_getattr(obj, "__doc__");
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::NONE;
        }
        if doc.is_none() {
            return PyVal::NONE;
        }
        match as_str_exact(doc) {
            Some(s) => py_str_val(cleandoc_str(&s)),
            None => PyVal::NONE,
        }
    });

    let cleandoc_fn = make_fn("cleandoc", |args, _| {
        let s = args.first().map(|&v| fmt::py_str(v)).unwrap_or_default();
        py_str_val(cleandoc_str(&s))
    });

    let getmro_fn = make_fn("getmro", |args, _| {
        let Some(&cls) = args.first() else {
            return raise_exc("TypeError", "getmro() missing argument 'cls'");
        };
        let mro = with_rt(|rt| rt.class_mro(cls));
        py_tuple_val(mro)
    });

    let getfile_fn = make_fn("getfile", |args, _| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "getfile() missing argument 'object'");
        };
        let mut cur = obj;
        // Unwrap Traceback -> Frame -> CodeObj using sequential single-object reads.
        if let Some(id) = cur.as_obj()
            && let Some(fv) = arena::with_obj(id, |o| match o {
                PyObject::Traceback(tb) => Some(tb.frame),
                _ => None,
            })
            .flatten()
        {
            cur = fv;
        }
        if let Some(id) = cur.as_obj()
            && let Some(cv) = arena::with_obj(id, |o| match o {
                PyObject::Frame(fr) => Some(fr.code),
                _ => None,
            })
            .flatten()
        {
            cur = cv;
        }
        let found = cur.as_obj().and_then(|id| {
            arena::with_obj(id, |o| match o {
                PyObject::CodeObj { filename, .. } => Some(filename.clone()),
                _ => None,
            })
            .flatten()
        });
        if let Some(f) = found {
            return py_str_val(f);
        }
        let file_attr = ops::py_getattr(obj, "__file__");
        if !ops::has_exc() && !file_attr.is_none() {
            return file_attr;
        }
        ops::clear_exc();
        raise_exc("TypeError", "cannot determine source file for object")
    });

    let getmembers_fn = make_fn("getmembers", |args, _| {
        let Some(&obj) = args.first() else {
            return raise_exc("TypeError", "getmembers() missing argument 'object'");
        };
        let pred = args.get(1).copied().filter(|v| !v.is_none());
        let dir_fn = with_rt(|rt| rt.builtins.get("dir").copied().unwrap_or(PyVal::NONE));
        let names_v = ops::call_value(dir_fn, &[obj], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let names = crate::collect_seq(names_v);
        let mut pairs = Vec::new();
        for nv in names {
            let k = fmt::py_str(nv);
            let val = ops::py_getattr(obj, &k);
            if ops::has_exc() {
                ops::clear_exc();
                continue;
            }
            if let Some(p) = pred {
                let keep = ops::call_value(p, &[val], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if !ops::py_truthy(keep) {
                    continue;
                }
            }
            pairs.push(py_tuple_val(vec![nv, val]));
        }
        py_list_val(pairs)
    });

    let unwrap_fn = make_fn("unwrap", |args, _| {
        let mut cur = args.first().copied().unwrap_or(PyVal::NONE);
        for _ in 0..64 {
            let wrapped = ops::py_getattr(cur, "__wrapped__");
            if ops::has_exc() {
                ops::clear_exc();
                break;
            }
            cur = wrapped;
        }
        cur
    });

    let empty_sentinel = make_native_obj(
        "_empty",
        vec![(
            "__repr__".to_owned(),
            make_fn("__repr__", |_, _| py_str_val("<class 'inspect._empty'>")),
        )],
    );

    #[derive(Clone)]
    struct SigParam {
        name: String,
        kind: i64, // 0=POS_ONLY, 1=POS_OR_KW, 2=VAR_POS, 3=KW_ONLY, 4=VAR_KW
        default: Option<crate::KeepVal>,
        annotation: Option<crate::KeepVal>,
    }

    let make_bound_args = move |params: Arc<Vec<SigParam>>,
                                bound_pairs: Vec<(String, PyVal)>,
                                empty_v: PyVal|
          -> PyVal {
        let dict_pairs: Vec<(PyVal, PyVal)> = bound_pairs
            .iter()
            .map(|(k, v)| (py_str_val(k.clone()), *v))
            .collect();
        let args_dict = crate::py_dict_val(dict_pairs);
        let args_dict_apply = crate::KeepVal::new(args_dict);
        let args_dict_ga = crate::KeepVal::new(args_dict);
        let p_apply = Arc::clone(&params);
        let apply_defaults = make_fn("apply_defaults", move |_, _| {
            let ad = args_dict_apply.val();
            for sp in p_apply.iter() {
                let k = py_str_val(&sp.name);
                let _ = ops::py_getitem(ad, k);
                if ops::has_exc() {
                    ops::clear_exc();
                    if let Some(ref dv) = sp.default {
                        ops::py_setitem(ad, k, dv.val());
                    } else if sp.kind == 2 {
                        ops::py_setitem(ad, k, py_tuple_val(Vec::new()));
                    } else if sp.kind == 4 {
                        ops::py_setitem(ad, k, crate::py_dict_val(Vec::new()));
                    }
                }
            }
            PyVal::NONE
        });
        let p_ga = Arc::clone(&params);
        let _ = empty_v;
        let ga = make_fn("BoundArguments.__getattr__", move |gargs, _| {
            let ad = args_dict_ga.val();
            let attr = gargs.first().map_or_else(String::new, |&v| fmt::py_str(v));
            match attr.as_str() {
                "args" => {
                    let mut pos = Vec::new();
                    for sp in p_ga.iter() {
                        if sp.kind == 3 || sp.kind == 4 {
                            break;
                        }
                        let v = ops::py_getitem(ad, py_str_val(&sp.name));
                        if ops::has_exc() {
                            ops::clear_exc();
                            break;
                        }
                        if sp.kind == 2 {
                            pos.extend(crate::collect_seq(v));
                        } else {
                            pos.push(v);
                        }
                    }
                    py_tuple_val(pos)
                }
                "kwargs" => {
                    let mut kw = Vec::new();
                    for sp in p_ga.iter() {
                        if sp.kind == 3 {
                            let v = ops::py_getitem(ad, py_str_val(&sp.name));
                            if ops::has_exc() {
                                ops::clear_exc();
                            } else {
                                kw.push((py_str_val(&sp.name), v));
                            }
                        } else if sp.kind == 4 {
                            let v = ops::py_getitem(ad, py_str_val(&sp.name));
                            if ops::has_exc() {
                                ops::clear_exc();
                            } else if let Some(did) = v.as_obj() {
                                let pairs = arena::with_obj(did, |o| match o {
                                    PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                                    _ => Vec::new(),
                                })
                                .unwrap_or_default();
                                kw.extend(pairs);
                            }
                        }
                    }
                    crate::py_dict_val(kw)
                }
                _ => raise_exc("AttributeError", attr),
            }
        });
        make_native_obj(
            "BoundArguments",
            vec![
                ("arguments".to_owned(), args_dict),
                ("apply_defaults".to_owned(), apply_defaults),
                ("__getattr__".to_owned(), ga),
            ],
        )
    };

    let empty_for_sig = empty_sentinel;
    let signature_fn = make_fn("signature", move |args, _| {
        let Some(&raw_obj) = args.first() else {
            return raise_exc("TypeError", "signature() missing argument 'obj'");
        };
        // Unwrap BoundMethod -> (func, skip_self=true); Class -> __init__
        let (target_fn, drop_first) = raw_obj
            .as_obj()
            .and_then(|id| {
                arena::with_obj(id, |o| match o {
                    PyObject::BoundMethod { func, .. } => Some((*func, true)),
                    PyObject::Class(_) => pyc_rt::heap::class_lookup_arena(raw_obj, "__init__")
                        .map(|init| (init, true)),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or((raw_obj, false));

        let fn_meta = target_fn.as_obj().and_then(|id| {
            arena::with_obj(id, |o| match o {
                PyObject::Func(pf) => Some((
                    pf.param_names.clone(),
                    pf.defaults.clone(),
                    pf.kw_defaults.clone(),
                    pf.kwonly_count as usize,
                    pf.has_vararg,
                    pf.has_kwarg,
                    pf.attrs
                        .iter()
                        .find(|(k, _)| k == "__annotations__")
                        .map(|(_, v)| *v),
                )),
                _ => None,
            })
            .flatten()
        });

        let mut sig_params: Vec<SigParam> = Vec::new();
        let mut ret_ann = empty_for_sig;
        if let Some((pnames, defaults, kw_defaults, kwonly_n, has_vararg, has_kwarg, ann_opt)) =
            fn_meta
        {
            let mut ann_map: Vec<(String, PyVal)> = Vec::new();
            if let Some(av) = ann_opt
                && let Some(aid) = av.as_obj()
            {
                let _ = arena::with_obj(aid, |o| {
                    if let PyObject::Dict(d) = o {
                        for (k, v) in d.iter_pairs() {
                            ann_map.push((fmt::py_str(k), v));
                        }
                    }
                });
            }
            if let Some((_, rv)) = ann_map.iter().find(|(k, _)| k == "return") {
                ret_ann = *rv;
            }
            // PyFunc.param_names layout (matching ops.rs call_py_func):
            //   [0..pos_count]                 -> positional / keyword params
            //   [pos_count..named_end]         -> keyword-only params
            //   [named_end]                    -> *vararg (if has_vararg)
            //   [named_end + vararg_slot]      -> **kwarg (if has_kwarg)
            // Present in syntactic Python signature order: pos, *vararg, kwonly, **kwarg.
            let total = pnames.len();
            let kwarg_slot = usize::from(has_kwarg);
            let vararg_slot = usize::from(has_vararg);
            let pos_count = total.saturating_sub(kwonly_n + vararg_slot + kwarg_slot);
            let named_end = (pos_count + kwonly_n).min(total);
            let def_start = pos_count.saturating_sub(defaults.len());

            // 1. Positional / keyword parameters
            for (i, pname) in pnames.iter().enumerate().take(pos_count) {
                if drop_first && i == 0 {
                    continue;
                }
                let def = if i >= def_start {
                    defaults
                        .get(i - def_start)
                        .copied()
                        .map(crate::KeepVal::new)
                } else {
                    None
                };
                let ann = ann_map
                    .iter()
                    .find(|(k, _)| k == pname)
                    .map(|(_, v)| crate::KeepVal::new(*v));
                sig_params.push(SigParam {
                    name: pname.clone(),
                    kind: 1, // POSITIONAL_OR_KEYWORD
                    default: def,
                    annotation: ann,
                });
            }
            // 2. *vararg
            if has_vararg && let Some(pname) = pnames.get(named_end) {
                let ann = ann_map
                    .iter()
                    .find(|(k, _)| k == pname)
                    .map(|(_, v)| crate::KeepVal::new(*v));
                sig_params.push(SigParam {
                    name: pname.clone(),
                    kind: 2, // VAR_POSITIONAL
                    default: None,
                    annotation: ann,
                });
            }
            // 3. Keyword-only parameters
            for pname in pnames.iter().take(named_end).skip(pos_count) {
                let def = kw_defaults
                    .iter()
                    .find(|(k, _)| k == pname)
                    .map(|(_, v)| crate::KeepVal::new(*v));
                let ann = ann_map
                    .iter()
                    .find(|(k, _)| k == pname)
                    .map(|(_, v)| crate::KeepVal::new(*v));
                sig_params.push(SigParam {
                    name: pname.clone(),
                    kind: 3, // KEYWORD_ONLY
                    default: def,
                    annotation: ann,
                });
            }
            // 4. **kwarg
            if has_kwarg && let Some(pname) = pnames.get(named_end + vararg_slot) {
                let ann = ann_map
                    .iter()
                    .find(|(k, _)| k == pname)
                    .map(|(_, v)| crate::KeepVal::new(*v));
                sig_params.push(SigParam {
                    name: pname.clone(),
                    kind: 4, // VAR_KEYWORD
                    default: None,
                    annotation: ann,
                });
            }
        }

        let mut pairs = Vec::with_capacity(sig_params.len());
        let mut str_parts = Vec::with_capacity(sig_params.len());
        for sp in &sig_params {
            let p_obj = make_native_obj(
                "Parameter",
                vec![
                    ("name".to_owned(), py_str_val(&sp.name)),
                    ("kind".to_owned(), py_int_val(sp.kind)),
                    (
                        "default".to_owned(),
                        sp.default.as_ref().map_or(empty_for_sig, |k| k.val()),
                    ),
                    (
                        "annotation".to_owned(),
                        sp.annotation.as_ref().map_or(empty_for_sig, |k| k.val()),
                    ),
                    ("empty".to_owned(), empty_for_sig),
                ],
            );
            pairs.push((py_str_val(&sp.name), p_obj));
            let mut piece = match sp.kind {
                2 => format!("*{}", sp.name),
                4 => format!("**{}", sp.name),
                _ => sp.name.clone(),
            };
            if let Some(ref dv) = sp.default {
                piece.push_str(&format!("={}", fmt::py_repr(dv.val())));
            }
            str_parts.push(piece);
        }
        let params_dict = crate::py_dict_val(pairs);
        let sig_str = format!("({})", str_parts.join(", "));
        let str_fn = make_fn("__str__", move |_, _| py_str_val(sig_str.clone()));
        let params_arc = Arc::new(sig_params);

        let mk_bind = |partial: bool, pa: Arc<Vec<SigParam>>| {
            let ev = empty_for_sig;
            make_fn(
                if partial { "bind_partial" } else { "bind" },
                move |bargs, bkw| {
                    let mut bound: Vec<(String, PyVal)> = Vec::new();
                    let mut pos_idx = 0usize;
                    let mut used_kw: Vec<String> = Vec::new();
                    for sp in pa.iter() {
                        match sp.kind {
                            0 | 1 => {
                                if pos_idx < bargs.len() {
                                    if sp.kind == 1 && bkw.iter().any(|(k, _)| k == &sp.name) {
                                        return raise_exc(
                                            "TypeError",
                                            format!("multiple values for argument '{}'", sp.name),
                                        );
                                    }
                                    bound.push((sp.name.clone(), bargs[pos_idx]));
                                    pos_idx += 1;
                                } else if sp.kind == 1
                                    && let Some((_, v)) = bkw.iter().find(|(k, _)| k == &sp.name)
                                {
                                    bound.push((sp.name.clone(), *v));
                                    used_kw.push(sp.name.clone());
                                } else if !partial && sp.default.is_none() {
                                    return raise_exc(
                                        "TypeError",
                                        format!("missing a required argument: '{}'", sp.name),
                                    );
                                }
                            }
                            2 => {
                                let rest = bargs[pos_idx..].to_vec();
                                pos_idx = bargs.len();
                                bound.push((sp.name.clone(), py_tuple_val(rest)));
                            }
                            3 => {
                                if let Some((_, v)) = bkw.iter().find(|(k, _)| k == &sp.name) {
                                    bound.push((sp.name.clone(), *v));
                                    used_kw.push(sp.name.clone());
                                } else if !partial && sp.default.is_none() {
                                    return raise_exc(
                                        "TypeError",
                                        format!(
                                            "missing a required keyword-only argument: '{}'",
                                            sp.name
                                        ),
                                    );
                                }
                            }
                            4 => {
                                let mut extra = Vec::new();
                                for (k, v) in bkw {
                                    if !used_kw.contains(k) {
                                        used_kw.push(k.clone());
                                        extra.push((py_str_val(k.clone()), *v));
                                    }
                                }
                                bound.push((sp.name.clone(), crate::py_dict_val(extra)));
                            }
                            _ => {}
                        }
                    }
                    if pos_idx < bargs.len() {
                        return raise_exc("TypeError", "too many positional arguments");
                    }
                    for (k, _) in bkw {
                        if !used_kw.contains(k) {
                            return raise_exc(
                                "TypeError",
                                format!("got an unexpected keyword argument '{k}'"),
                            );
                        }
                    }
                    make_bound_args(Arc::clone(&pa), bound, ev)
                },
            )
        };

        make_native_obj(
            "Signature",
            vec![
                ("parameters".to_owned(), params_dict),
                ("return_annotation".to_owned(), ret_ann),
                ("empty".to_owned(), empty_for_sig),
                ("bind".to_owned(), mk_bind(false, Arc::clone(&params_arc))),
                ("bind_partial".to_owned(), mk_bind(true, params_arc)),
                ("__str__".to_owned(), str_fn),
            ],
        )
    });

    let param_ns = make_native_obj(
        "Parameter",
        vec![
            ("POSITIONAL_ONLY".to_owned(), py_int_val(0)),
            ("POSITIONAL_OR_KEYWORD".to_owned(), py_int_val(1)),
            ("VAR_POSITIONAL".to_owned(), py_int_val(2)),
            ("KEYWORD_ONLY".to_owned(), py_int_val(3)),
            ("VAR_KEYWORD".to_owned(), py_int_val(4)),
            ("empty".to_owned(), empty_sentinel),
        ],
    );
    let sig_ns = make_native_obj("Signature", vec![("empty".to_owned(), empty_sentinel)]);

    let iscorofn = make_fn("iscoroutinefunction", |args, _| {
        let Some(&v) = args.first() else {
            return PyVal::FALSE;
        };
        let flag = ops::py_getattr(v, "_is_coroutine");
        if !ops::has_exc() && ops::py_truthy(flag) {
            return PyVal::TRUE;
        }
        if ops::has_exc() {
            ops::clear_exc();
        }
        let co = ops::py_getattr(v, "__code__");
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        let flags = ops::py_getattr(co, "co_flags");
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        PyVal::from_bool((crate::as_i64(flags).unwrap_or(0) & 0x80) != 0)
    });

    let isgenfn = make_fn("isgeneratorfunction", |args, _| {
        let Some(&v) = args.first() else {
            return PyVal::FALSE;
        };
        let co = ops::py_getattr(v, "__code__");
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        let flags = ops::py_getattr(co, "co_flags");
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        PyVal::from_bool((crate::as_i64(flags).unwrap_or(0) & 0x20) != 0)
    });

    make_module(
        "inspect",
        vec![
            ("currentframe".to_owned(), currentframe_fn),
            ("stack".to_owned(), stack_fn),
            ("trace".to_owned(), trace_fn),
            ("getframeinfo".to_owned(), getframeinfo_fn),
            (
                "isframe".to_owned(),
                make_pred("isframe", |o| matches!(o, PyObject::Frame(_))),
            ),
            (
                "istraceback".to_owned(),
                make_pred("istraceback", |o| matches!(o, PyObject::Traceback(_))),
            ),
            (
                "iscode".to_owned(),
                make_pred("iscode", |o| {
                    matches!(o, PyObject::CodeObj { .. } | PyObject::CompiledCode { .. })
                }),
            ),
            (
                "isfunction".to_owned(),
                make_pred("isfunction", |o| matches!(o, PyObject::Func(_))),
            ),
            (
                "ismethod".to_owned(),
                make_pred("ismethod", |o| matches!(o, PyObject::BoundMethod { .. })),
            ),
            (
                "isclass".to_owned(),
                make_pred("isclass", |o| matches!(o, PyObject::Class(_))),
            ),
            (
                "ismodule".to_owned(),
                make_pred("ismodule", |o| matches!(o, PyObject::Module { .. })),
            ),
            (
                "isbuiltin".to_owned(),
                make_pred("isbuiltin", |o| {
                    matches!(
                        o,
                        PyObject::BuiltinFn(_)
                            | PyObject::NativeFn { .. }
                            | PyObject::BuiltinMethod { .. }
                    )
                }),
            ),
            (
                "isroutine".to_owned(),
                make_pred("isroutine", |o| {
                    matches!(
                        o,
                        PyObject::Func(_)
                            | PyObject::BoundMethod { .. }
                            | PyObject::BuiltinFn(_)
                            | PyObject::NativeFn { .. }
                            | PyObject::BuiltinMethod { .. }
                    )
                }),
            ),
            (
                "isgenerator".to_owned(),
                make_pred("isgenerator", |o| {
                    matches!(
                        o,
                        PyObject::Generator(g) if g.kind == pyc_rt::heap::PyGenKind::Generator
                    )
                }),
            ),
            (
                "iscoroutine".to_owned(),
                make_pred("iscoroutine", |o| {
                    matches!(
                        o,
                        PyObject::Generator(g) if g.kind == pyc_rt::heap::PyGenKind::Coroutine
                    )
                }),
            ),
            ("iscoroutinefunction".to_owned(), iscorofn),
            ("isgeneratorfunction".to_owned(), isgenfn),
            ("getdoc".to_owned(), getdoc_fn),
            ("cleandoc".to_owned(), cleandoc_fn),
            ("getmro".to_owned(), getmro_fn),
            ("getfile".to_owned(), getfile_fn),
            ("getsourcefile".to_owned(), getfile_fn),
            ("getmembers".to_owned(), getmembers_fn),
            ("unwrap".to_owned(), unwrap_fn),
            ("signature".to_owned(), signature_fn),
            ("Parameter".to_owned(), param_ns),
            ("Signature".to_owned(), sig_ns),
            ("_empty".to_owned(), empty_sentinel),
        ],
    )
}
