//! `traceback` frame summaries and exception formatting.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_frame_summary(file: &str, lineno: i64, name: &str) -> PyVal {
    let line_str = frame::read_source_line(file, lineno).unwrap_or_default();
    let f_v = py_str_val(file);
    let ln_v = py_int_val(lineno);
    let n_v = py_str_val(name);
    let l_v = py_str_val(line_str);
    let tuple_items = vec![f_v, ln_v, n_v, l_v];
    let get_items = tuple_items.clone();
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(idx) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "FrameSummary indices must be integers");
        };
        let len = get_items.len() as i64;
        let i = if idx < 0 { len + idx } else { idx };
        if i < 0 || i >= len {
            return raise_exc("IndexError", "FrameSummary index out of range");
        }
        get_items[i as usize]
    });
    let iter_items = tuple_items.clone();
    let iter_fn = make_fn("__iter__", move |_, _| {
        let tup = py_tuple_val(iter_items.clone());
        ops::py_get_iter(tup)
    });
    let len_fn = make_fn("__len__", |_, _| py_int_val(4));
    let repr_s = format!("<FrameSummary file {file}, line {lineno} in {name}>");
    let repr_fn = make_fn("__repr__", move |_, _| py_str_val(repr_s.clone()));
    make_native_obj(
        "FrameSummary",
        vec![
            ("filename".to_owned(), f_v),
            ("lineno".to_owned(), ln_v),
            ("name".to_owned(), n_v),
            ("line".to_owned(), l_v),
            ("__getitem__".to_owned(), getitem),
            ("__iter__".to_owned(), iter_fn),
            ("__len__".to_owned(), len_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
    )
}

pub(super) fn format_entries_to_py_list(entries: &[(String, i64, String)]) -> PyVal {
    let vals: Vec<PyVal> = entries
        .iter()
        .map(|(file, lineno, func)| {
            let mut s = format!("  File \"{file}\", line {lineno}, in {func}\n");
            if let Some(src_line) = frame::read_source_line(file, *lineno) {
                s.push_str(&format!("    {src_line}\n"));
            }
            py_str_val(s)
        })
        .collect();
    py_list_val(vals)
}

pub(super) fn extract_frame_chain_entries(
    start_frame: PyVal,
    limit: Option<isize>,
) -> Vec<(String, i64, String)> {
    let mut entries = Vec::new();
    let mut cur = if start_frame.is_none() {
        frame::materialize_frame_at(0)
    } else {
        Some(start_frame)
    };
    let mut seen: FxHashSet<ObjId> = FxHashSet::default();
    while let Some(fv) = cur {
        let Some(fid) = fv.as_obj() else {
            break;
        };
        if !seen.insert(fid) {
            break;
        }
        let info = arena::with_obj(fid, |o| match o {
            PyObject::Frame(fr) => Some((fr.code, fr.lineno, fr.back)),
            _ => None,
        })
        .flatten();
        let Some((code_v, lineno, back)) = info else {
            break;
        };
        let (file, func) = code_v
            .as_obj()
            .and_then(|cid| {
                arena::with_obj(cid, |o| match o {
                    PyObject::CodeObj { name, filename, .. } => {
                        Some((filename.clone(), name.clone()))
                    }
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| ("<unknown>".to_owned(), "<module>".to_owned()));
        entries.push((file, lineno.max(1), func));
        cur = back;
    }
    entries.reverse();
    frame::apply_tb_limit(entries, limit)
}

pub(super) fn parse_exc_args(
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> (PyVal, Option<PyVal>, Option<isize>, bool) {
    let limit = kw_get(kw, "limit").and_then(as_i64).map(|n| n as isize);
    let chain = kw_get(kw, "chain").is_none_or(ops::py_truthy);
    if args.len() == 1 {
        // Python 3.10+ 1-arg form: `format_exception(exc)`
        (args[0], None, limit, chain)
    } else {
        // Classic 3-arg form: `format_exception(etype, value, tb, limit=..., chain=...)`
        let exc_val = args.get(1).copied().unwrap_or(PyVal::NONE);
        let tb_opt = args.get(2).copied();
        let lim = limit.or_else(|| args.get(3).and_then(|&v| as_i64(v)).map(|n| n as isize));
        let ch = if args.len() >= 5 {
            ops::py_truthy(args[4])
        } else {
            chain
        };
        (exc_val, tb_opt, lim, ch)
    }
}

pub(crate) fn build_traceback_module() -> PyVal {
    let format_exception_fn = make_fn("format_exception", |args, kw| {
        let (exc_val, tb_opt, limit, chain) = parse_exc_args(args, kw);
        let lines = frame::format_exception_chain(exc_val, tb_opt, limit, chain);
        let vals: Vec<PyVal> = lines.into_iter().map(py_str_val).collect();
        py_list_val(vals)
    });

    let format_exception_only_fn = make_fn("format_exception_only", |args, _| {
        let exc_val = if args.len() >= 2 {
            args[1]
        } else {
            args.first().copied().unwrap_or(PyVal::NONE)
        };
        let lines = frame::format_exception_only_lines(exc_val);
        let vals: Vec<PyVal> = lines.into_iter().map(py_str_val).collect();
        py_list_val(vals)
    });

    let format_tb_fn = make_fn("format_tb", |args, kw| {
        let tb_v = args.first().copied().unwrap_or(PyVal::NONE);
        let limit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "limit"))
            .and_then(as_i64)
            .map(|n| n as isize);
        let entries = frame::extract_tb_entries(tb_v, limit);
        format_entries_to_py_list(&entries)
    });

    let extract_tb_fn = make_fn("extract_tb", |args, kw| {
        let tb_v = args.first().copied().unwrap_or(PyVal::NONE);
        let limit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "limit"))
            .and_then(as_i64)
            .map(|n| n as isize);
        let entries = frame::extract_tb_entries(tb_v, limit);
        let vals: Vec<PyVal> = entries
            .iter()
            .map(|(f, l, n)| make_frame_summary(f, *l, n))
            .collect();
        py_list_val(vals)
    });

    let format_stack_fn = make_fn("format_stack", |args, kw| {
        let f_v = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "f"))
            .unwrap_or(PyVal::NONE);
        let limit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "limit"))
            .and_then(as_i64)
            .map(|n| n as isize);
        let entries = extract_frame_chain_entries(f_v, limit);
        format_entries_to_py_list(&entries)
    });

    let extract_stack_fn = make_fn("extract_stack", |args, kw| {
        let f_v = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "f"))
            .unwrap_or(PyVal::NONE);
        let limit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "limit"))
            .and_then(as_i64)
            .map(|n| n as isize);
        let entries = extract_frame_chain_entries(f_v, limit);
        let vals: Vec<PyVal> = entries
            .iter()
            .map(|(f, l, n)| make_frame_summary(f, *l, n))
            .collect();
        py_list_val(vals)
    });

    let format_list_fn = make_fn("format_list", |args, _| {
        let Some(&seq) = args.first() else {
            return py_list_val(Vec::new());
        };
        let items = crate::collect_seq(seq);
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let f = fmt::py_str(ops::py_getitem(item, py_int_val(0)));
            let l = as_i64(ops::py_getitem(item, py_int_val(1))).unwrap_or(1);
            let n = fmt::py_str(ops::py_getitem(item, py_int_val(2)));
            let line = fmt::py_str(ops::py_getitem(item, py_int_val(3)));
            if ops::has_exc() {
                ops::clear_exc();
                continue;
            }
            let mut s = format!("  File \"{f}\", line {l}, in {n}\n");
            if !line.trim().is_empty() {
                s.push_str(&format!("    {}\n", line.trim()));
            }
            out.push(py_str_val(s));
        }
        py_list_val(out)
    });

    let format_exc_fn = make_fn("format_exc", |args, kw| {
        let limit = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "limit"))
            .and_then(as_i64)
            .map(|n| n as isize);
        let chain = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "chain"))
            .is_none_or(ops::py_truthy);
        let active = with_thread(|ts| ts.handled_exc_stack.last().copied());
        match active {
            Some(exc) => {
                let lines = frame::format_exception_chain(exc, None, limit, chain);
                py_str_val(lines.concat())
            }
            None => py_str_val("NoneType: None\n"),
        }
    });

    let write_lines_to = |lines: &[String], file_v: PyVal| {
        let joined = lines.concat();
        if file_v.is_none() {
            let mut stderr = std::io::stderr().lock();
            let _ = stderr.write_all(joined.as_bytes());
        } else {
            let w = ops::py_getattr(file_v, "write");
            if !ops::has_exc() {
                let _ = ops::call_value(w, &[py_str_val(joined)], &[]);
            }
        }
    };

    let print_exception_fn = make_fn("print_exception", move |args, kw| {
        let (exc_val, tb_opt, limit, chain) = parse_exc_args(args, kw);
        let file_v = kw_get(kw, "file").unwrap_or(PyVal::NONE);
        let lines = frame::format_exception_chain(exc_val, tb_opt, limit, chain);
        write_lines_to(&lines, file_v);
        PyVal::NONE
    });

    let print_exc_fn = make_fn("print_exc", move |args, kw| {
        let limit = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "limit"))
            .and_then(as_i64)
            .map(|n| n as isize);
        let file_v = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "file"))
            .unwrap_or(PyVal::NONE);
        let chain = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "chain"))
            .is_none_or(ops::py_truthy);
        let active = with_thread(|ts| ts.handled_exc_stack.last().copied());
        let lines = match active {
            Some(exc) => frame::format_exception_chain(exc, None, limit, chain),
            None => vec!["NoneType: None\n".to_owned()],
        };
        write_lines_to(&lines, file_v);
        PyVal::NONE
    });

    let print_tb_fn = make_fn("print_tb", move |args, kw| {
        let tb_v = args.first().copied().unwrap_or(PyVal::NONE);
        let limit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "limit"))
            .and_then(as_i64)
            .map(|n| n as isize);
        let file_v = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "file"))
            .unwrap_or(PyVal::NONE);
        let entries = frame::extract_tb_entries(tb_v, limit);
        let lines: Vec<String> = entries
            .iter()
            .map(|(f, l, n)| {
                let mut s = format!("  File \"{f}\", line {l}, in {n}\n");
                if let Some(sl) = frame::read_source_line(f, *l) {
                    s.push_str(&format!("    {sl}\n"));
                }
                s
            })
            .collect();
        write_lines_to(&lines, file_v);
        PyVal::NONE
    });

    let print_stack_fn = make_fn("print_stack", move |args, kw| {
        let f_v = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "f"))
            .unwrap_or(PyVal::NONE);
        let limit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "limit"))
            .and_then(as_i64)
            .map(|n| n as isize);
        let file_v = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "file"))
            .unwrap_or(PyVal::NONE);
        let entries = extract_frame_chain_entries(f_v, limit);
        let lines: Vec<String> = entries
            .iter()
            .map(|(f, l, n)| {
                let mut s = format!("  File \"{f}\", line {l}, in {n}\n");
                if let Some(sl) = frame::read_source_line(f, *l) {
                    s.push_str(&format!("    {sl}\n"));
                }
                s
            })
            .collect();
        write_lines_to(&lines, file_v);
        PyVal::NONE
    });

    let clear_frames_fn = make_fn("clear_frames", |args, _| {
        let mut cur = args.first().copied().filter(|v| !v.is_none());
        let mut seen = FxHashSet::default();
        while let Some(tv) = cur {
            let Some(tid) = tv.as_obj() else {
                break;
            };
            if !seen.insert(tid) {
                break;
            }
            let next_info = arena::with_obj(tid, |o| match o {
                PyObject::Traceback(tb) => Some((tb.frame, tb.next)),
                _ => None,
            })
            .flatten();
            let Some((fv, next_tb)) = next_info else {
                break;
            };
            let clear_m = ops::py_getattr(fv, "clear");
            if !ops::has_exc() {
                let _ = ops::call_value(clear_m, &[], &[]);
            } else {
                ops::clear_exc();
            }
            cur = next_tb;
        }
        PyVal::NONE
    });

    make_module(
        "traceback",
        vec![
            ("format_exception".to_owned(), format_exception_fn),
            ("format_exception_only".to_owned(), format_exception_only_fn),
            ("format_tb".to_owned(), format_tb_fn),
            ("extract_tb".to_owned(), extract_tb_fn),
            ("format_stack".to_owned(), format_stack_fn),
            ("extract_stack".to_owned(), extract_stack_fn),
            ("format_list".to_owned(), format_list_fn),
            ("format_exc".to_owned(), format_exc_fn),
            ("print_exception".to_owned(), print_exception_fn),
            ("print_exc".to_owned(), print_exc_fn),
            ("print_tb".to_owned(), print_tb_fn),
            ("print_stack".to_owned(), print_stack_fn),
            ("clear_frames".to_owned(), clear_frames_fn),
        ],
    )
}

// =========================================================================
// `inspect`
// =========================================================================
