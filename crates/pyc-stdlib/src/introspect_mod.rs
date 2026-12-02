//! Phase 25 Pure-Safe Introspection & Diagnostics Stdlib Modules:
//! - `warnings` / `_warnings` (`warn`, `warn_explicit`, `filterwarnings`, `simplefilter`,
//!   `resetwarnings`, `catch_warnings`, `WarningMessage`, `formatwarning`, `showwarning`, `filters`)
//! - `traceback` (`format_exception`, `format_exception_only`, `format_tb`, `format_stack`,
//!   `format_list`, `format_exc`, `extract_tb`, `extract_stack`, `print_tb`, `print_exc`,
//!   `print_exception`, `print_stack`, `clear_frames`, `FrameSummary`)
//! - `inspect` (`currentframe`, `stack`, `trace`, `getframeinfo`, `FrameInfo`, `Traceback`,
//!   type predicates, `getdoc`, `cleandoc`, `getmro`, `getfile`, `getsourcefile`, `getmembers`,
//!   `unwrap`, `signature`, `Parameter`, `Signature`)

use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::arena::{self, lock_mutex};
use pyc_rt::fmt;
use pyc_rt::frame;
use pyc_rt::heap::{PyObject, with_rt, with_thread};
use pyc_rt::ops;
use pyc_rt::val::{ObjId, PyVal};
use rustc_hash::FxHashSet;

use crate::{
    as_i64, as_str_exact, kw_get, make_fn, make_module, make_native_obj, py_int_val, py_list_val,
    py_str_val, py_tuple_val, raise_exc, re_mod,
};

// =========================================================================
// `warnings` / `_warnings`
// =========================================================================

struct WarningsRegistries {
    once: FxHashSet<(String, u64)>,
    module: FxHashSet<(String, u64, String)>,
    default: FxHashSet<(String, u64, String, i64)>,
    filters_list: Option<PyVal>,
    showwarning_fn: Option<PyVal>,
}

impl WarningsRegistries {
    fn new() -> Self {
        Self {
            once: FxHashSet::default(),
            module: FxHashSet::default(),
            default: FxHashSet::default(),
            filters_list: None,
            showwarning_fn: None,
        }
    }
}

static WARNINGS_STATE: OnceLock<Mutex<WarningsRegistries>> = OnceLock::new();

fn warnings_state() -> &'static Mutex<WarningsRegistries> {
    WARNINGS_STATE.get_or_init(|| Mutex::new(WarningsRegistries::new()))
}

fn lookup_warning_class(name: &str) -> PyVal {
    with_rt(|rt| {
        rt.exc_classes
            .get(name)
            .copied()
            .or_else(|| rt.exc_classes.get("Warning").copied())
            .unwrap_or(PyVal::NONE)
    })
}

fn build_default_filters_vec() -> Vec<PyVal> {
    // Matches CPython 3.14 default warning filters.
    let make_entry = |action: &str, cat_name: &str, mod_pat: &str| -> PyVal {
        let act = py_str_val(action);
        let cat = lookup_warning_class(cat_name);
        let mp = if mod_pat.is_empty() {
            PyVal::NONE
        } else {
            py_str_val(mod_pat)
        };
        py_tuple_val(vec![act, PyVal::NONE, cat, mp, py_int_val(0)])
    };
    vec![
        make_entry("default", "DeprecationWarning", "__main__"),
        make_entry("ignore", "DeprecationWarning", ""),
        make_entry("ignore", "PendingDeprecationWarning", ""),
        make_entry("ignore", "ImportWarning", ""),
        make_entry("ignore", "ResourceWarning", ""),
    ]
}

fn get_or_init_filters_list() -> PyVal {
    let existing = lock_mutex(warnings_state()).filters_list;
    if let Some(fl) = existing {
        return fl;
    }
    let items = build_default_filters_vec();
    let list_val = py_list_val(items);
    pyc_rt::heap::inc_ref(list_val);
    let mut st = lock_mutex(warnings_state());
    *st.filters_list.get_or_insert(list_val)
}

fn format_warning_str(
    message: PyVal,
    category: PyVal,
    filename: &str,
    lineno: i64,
    line_opt: Option<PyVal>,
) -> String {
    let cat_name = category
        .as_obj()
        .and_then(|cid| {
            arena::with_obj(cid, |o| match o {
                PyObject::Class(c) => Some(c.name.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| "Warning".to_owned());
    let msg_str = fmt::py_str(message);
    let mut out = format!("{filename}:{lineno}: {cat_name}: {msg_str}\n");
    let src_line = match line_opt {
        Some(lv) if !lv.is_none() => {
            let s = fmt::py_str(lv);
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        _ => frame::read_source_line(filename, lineno),
    };
    if let Some(sl) = src_line {
        out.push_str(&format!("  {sl}\n"));
    }
    out
}

fn default_showwarning_impl(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let message = args.first().copied().unwrap_or(PyVal::NONE);
    let category = args
        .get(1)
        .copied()
        .unwrap_or_else(|| lookup_warning_class("UserWarning"));
    let filename = args
        .get(2)
        .map(|&v| fmt::py_str(v))
        .unwrap_or_else(|| "<unknown>".to_owned());
    let lineno = args.get(3).and_then(|&v| as_i64(v)).unwrap_or(1);
    let file_v = args
        .get(4)
        .copied()
        .or_else(|| kw_get(kw, "file"))
        .unwrap_or(PyVal::NONE);
    let line_v = args.get(5).copied().or_else(|| kw_get(kw, "line"));
    let formatted = format_warning_str(message, category, &filename, lineno, line_v);
    if file_v.is_none() {
        let mut stderr = std::io::stderr().lock();
        let _ = stderr.write_all(formatted.as_bytes());
    } else {
        let write_fn = ops::py_getattr(file_v, "write");
        if !ops::has_exc() {
            let s = py_str_val(formatted);
            let _ = ops::call_value(write_fn, &[s], &[]);
        }
    }
    PyVal::NONE
}

fn make_warning_message_obj(
    message: PyVal,
    category: PyVal,
    filename: PyVal,
    lineno: PyVal,
    file: PyVal,
    line: PyVal,
    source: PyVal,
) -> PyVal {
    let attrs = vec![
        ("message".to_owned(), message),
        ("category".to_owned(), category),
        ("filename".to_owned(), filename),
        ("lineno".to_owned(), lineno),
        ("file".to_owned(), file),
        ("line".to_owned(), line),
        ("source".to_owned(), source),
    ];
    make_native_obj("WarningMessage", attrs)
}

fn pattern_matches(pat_val: PyVal, text: &str, icase: bool) -> bool {
    if pat_val.is_none() {
        return true;
    }
    if let Some(s) = as_str_exact(pat_val) {
        return re_mod::regex_match_prefix(&s, text, icase);
    }
    // Compiled regex pattern object: call `.match(text)` and check truthiness.
    let match_m = ops::py_getattr(pat_val, "match");
    if ops::has_exc() {
        ops::clear_exc();
        return false;
    }
    let tv = py_str_val(text);
    let res = ops::call_value(match_m, &[tv], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return false;
    }
    !res.is_none()
}

fn warn_explicit_impl(
    message: PyVal,
    category: PyVal,
    filename: &str,
    lineno: i64,
    module_name: &str,
    source: PyVal,
) -> PyVal {
    // 1. Normalize (message, category).
    let warning_base = lookup_warning_class("Warning");
    let msg_is_warning = with_rt(|rt| {
        let ty = rt.type_of(message);
        rt.is_subclass(ty, warning_base)
    });
    let (msg_obj, cat_cls, text) = if msg_is_warning {
        let cat = with_rt(|rt| rt.type_of(message));
        let txt = fmt::py_str(message);
        (message, cat, txt)
    } else {
        let cat = if category.is_none() {
            lookup_warning_class("UserWarning")
        } else {
            category
        };
        let txt = fmt::py_str(message);
        let obj = ops::call_value(cat, &[message], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        (obj, cat, txt)
    };

    // 2. Match against `warnings.filters` in order.
    let filters_list = get_or_init_filters_list();
    let filter_items = filters_list
        .as_obj()
        .and_then(pyc_rt::heap::list_to_vals)
        .unwrap_or_default();

    let mut matched_action = "default".to_owned();
    for item in filter_items {
        let tuple_elts = item.as_obj().and_then(|id| {
            arena::with_obj(id, |o| match o {
                PyObject::Tuple(elts) if elts.len() >= 5 => Some(elts.clone()),
                _ => None,
            })
            .flatten()
        });
        let Some(elts) = tuple_elts else {
            continue;
        };
        let act = fmt::py_str(elts[0]);
        let msg_pat = elts[1];
        let cat_filter = elts[2];
        let mod_pat = elts[3];
        let f_lineno = as_i64(elts[4]).unwrap_or(0);

        if f_lineno != 0 && f_lineno != lineno {
            continue;
        }
        let cat_ok = with_rt(|rt| rt.is_subclass(cat_cls, cat_filter));
        if !cat_ok {
            continue;
        }
        if !pattern_matches(msg_pat, &text, true) {
            continue;
        }
        if !pattern_matches(mod_pat, module_name, false) {
            continue;
        }
        matched_action = act;
        break;
    }

    let cat_bits = cat_cls.to_bits();
    match matched_action.as_str() {
        "ignore" => return PyVal::NONE,
        "error" => {
            ops::raise_val(Some(msg_obj));
            return PyVal::NONE;
        }
        "always" => {}
        "once" => {
            let mut st = lock_mutex(warnings_state());
            if !st.once.insert((text.clone(), cat_bits)) {
                return PyVal::NONE;
            }
        }
        "module" => {
            let mut st = lock_mutex(warnings_state());
            if !st
                .module
                .insert((text.clone(), cat_bits, module_name.to_owned()))
            {
                return PyVal::NONE;
            }
        }
        _ => {
            // "default"
            let mut st = lock_mutex(warnings_state());
            if !st
                .default
                .insert((text.clone(), cat_bits, filename.to_owned(), lineno))
            {
                return PyVal::NONE;
            }
        }
    }

    // 3. Emit via active `warnings.showwarning`.
    let show_fn = lock_mutex(warnings_state()).showwarning_fn;
    let fn_val = py_str_val(filename);
    let ln_val = py_int_val(lineno);
    if let Some(cb) = show_fn {
        let _ = ops::call_value(
            cb,
            &[msg_obj, cat_cls, fn_val, ln_val, PyVal::NONE, PyVal::NONE],
            &[],
        );
    } else {
        let _ = default_showwarning_impl(
            &[msg_obj, cat_cls, fn_val, ln_val, PyVal::NONE, PyVal::NONE],
            &[],
        );
    }
    let _ = source;
    PyVal::NONE
}

fn insert_filter_tuple(entry: PyVal, append: bool) {
    let fl = get_or_init_filters_list();
    let Some(lid) = fl.as_obj() else {
        return;
    };
    pyc_rt::heap::inc_ref(entry);
    if append {
        pyc_rt::heap::list_push(lid, entry);
        return;
    }
    let mut vals = pyc_rt::heap::list_to_vals(lid).unwrap_or_default();
    vals.insert(0, entry);
    let _ = arena::with_obj_mut(lid, |o| {
        if let PyObject::List(pl) = o {
            *pl = pyc_rt::PyList::from_vals(vals);
        }
    });
}

fn validate_warning_action(action: &str) -> bool {
    matches!(
        action,
        "error" | "ignore" | "always" | "all" | "default" | "module" | "once"
    )
}

pub(crate) fn build_warnings_module(mod_name: &str) -> PyVal {
    let filters_list = get_or_init_filters_list();
    let default_show = make_fn("showwarning", default_showwarning_impl);
    {
        let mut st = lock_mutex(warnings_state());
        if st.showwarning_fn.is_none() {
            pyc_rt::heap::inc_ref(default_show);
            st.showwarning_fn = Some(default_show);
        }
    }

    let formatwarning_fn = make_fn("formatwarning", |args, kw| {
        let message = args.first().copied().unwrap_or(PyVal::NONE);
        let category = args
            .get(1)
            .copied()
            .unwrap_or_else(|| lookup_warning_class("UserWarning"));
        let filename = args
            .get(2)
            .map(|&v| fmt::py_str(v))
            .unwrap_or_else(|| "<unknown>".to_owned());
        let lineno = args.get(3).and_then(|&v| as_i64(v)).unwrap_or(1);
        let line_v = args.get(4).copied().or_else(|| kw_get(kw, "line"));
        py_str_val(format_warning_str(
            message, category, &filename, lineno, line_v,
        ))
    });

    let warn_fn = make_fn("warn", |args, kw| {
        let Some(&message) = args.first() else {
            return raise_exc("TypeError", "warn() missing required argument 'message'");
        };
        let category = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "category"))
            .unwrap_or(PyVal::NONE);
        let stacklevel = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "stacklevel"))
            .and_then(as_i64)
            .unwrap_or(1)
            .max(1) as usize;
        let source = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "source"))
            .unwrap_or(PyVal::NONE);

        // Locate caller frame at `stacklevel - 1` (depth 0 = direct caller of `warnings.warn`).
        let (filename, lineno, module_name) = with_thread(|ts| {
            let len = ts.tb_stack.len();
            let depth = stacklevel.saturating_sub(1);
            if len == 0 {
                return ("<sys>".to_owned(), 1i64, "__main__".to_owned());
            }
            let idx = len.saturating_sub(1 + depth);
            let fr = &ts.tb_stack[idx];
            let fname = fr.file.to_arc();
            let mname = if fr.is_module {
                "__main__".to_owned()
            } else {
                fname
                    .rsplit('/')
                    .next()
                    .unwrap_or(&fname)
                    .trim_end_matches(".py")
                    .to_owned()
            };
            (fname.to_string(), i64::from(fr.line.max(1)), mname)
        });
        warn_explicit_impl(message, category, &filename, lineno, &module_name, source)
    });

    let warn_explicit_fn = make_fn("warn_explicit", |args, kw| {
        let message = args.first().copied().unwrap_or(PyVal::NONE);
        let category = args.get(1).copied().unwrap_or(PyVal::NONE);
        let filename = args
            .get(2)
            .map(|&v| fmt::py_str(v))
            .unwrap_or_else(|| "<unknown>".to_owned());
        let lineno = args.get(3).and_then(|&v| as_i64(v)).unwrap_or(1);
        let module_name = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "module"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| "__main__".to_owned());
        let source = args
            .get(7)
            .copied()
            .or_else(|| kw_get(kw, "source"))
            .unwrap_or(PyVal::NONE);
        warn_explicit_impl(message, category, &filename, lineno, &module_name, source)
    });

    let simplefilter_fn = make_fn("simplefilter", |args, kw| {
        let Some(&act_v) = args.first() else {
            return raise_exc(
                "TypeError",
                "simplefilter() missing required argument 'action'",
            );
        };
        let action = fmt::py_str(act_v);
        if !validate_warning_action(&action) {
            return raise_exc("ValueError", format!("invalid action: '{action}'"));
        }
        let norm_act = if action == "all" { "always" } else { &action };
        let category = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "category"))
            .unwrap_or_else(|| lookup_warning_class("Warning"));
        let lineno = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "lineno"))
            .and_then(as_i64)
            .unwrap_or(0);
        let append = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "append"))
            .is_some_and(ops::py_truthy);
        let entry = py_tuple_val(vec![
            py_str_val(norm_act),
            PyVal::NONE,
            category,
            PyVal::NONE,
            py_int_val(lineno),
        ]);
        insert_filter_tuple(entry, append);
        PyVal::NONE
    });

    let filterwarnings_fn = make_fn("filterwarnings", |args, kw| {
        let Some(&act_v) = args.first() else {
            return raise_exc(
                "TypeError",
                "filterwarnings() missing required argument 'action'",
            );
        };
        let action = fmt::py_str(act_v);
        if !validate_warning_action(&action) {
            return raise_exc("ValueError", format!("invalid action: '{action}'"));
        }
        let norm_act = if action == "all" { "always" } else { &action };
        let msg_v = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "message"))
            .unwrap_or_else(|| py_str_val(""));
        let msg_pat = if as_str_exact(msg_v).is_some_and(|s| s.is_empty()) {
            PyVal::NONE
        } else {
            msg_v
        };
        let category = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "category"))
            .unwrap_or_else(|| lookup_warning_class("Warning"));
        let mod_v = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "module"))
            .unwrap_or_else(|| py_str_val(""));
        let mod_pat = if as_str_exact(mod_v).is_some_and(|s| s.is_empty()) {
            PyVal::NONE
        } else {
            mod_v
        };
        let lineno = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "lineno"))
            .and_then(as_i64)
            .unwrap_or(0);
        let append = args
            .get(5)
            .copied()
            .or_else(|| kw_get(kw, "append"))
            .is_some_and(ops::py_truthy);
        let entry = py_tuple_val(vec![
            py_str_val(norm_act),
            msg_pat,
            category,
            mod_pat,
            py_int_val(lineno),
        ]);
        insert_filter_tuple(entry, append);
        PyVal::NONE
    });

    let resetwarnings_fn = make_fn("resetwarnings", |_, _| {
        let fl = get_or_init_filters_list();
        if let Some(lid) = fl.as_obj() {
            let _ = arena::with_obj_mut(lid, |o| {
                if let PyObject::List(pl) = o {
                    pl.clear();
                }
            });
        }
        let mut st = lock_mutex(warnings_state());
        st.once.clear();
        st.module.clear();
        st.default.clear();
        PyVal::NONE
    });

    let warning_msg_ctor = make_fn("WarningMessage", |args, kw| {
        let message = args.first().copied().unwrap_or(PyVal::NONE);
        let category = args.get(1).copied().unwrap_or(PyVal::NONE);
        let filename = args.get(2).copied().unwrap_or(PyVal::NONE);
        let lineno = args.get(3).copied().unwrap_or(PyVal::NONE);
        let file = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "file"))
            .unwrap_or(PyVal::NONE);
        let line = args
            .get(5)
            .copied()
            .or_else(|| kw_get(kw, "line"))
            .unwrap_or(PyVal::NONE);
        let source = args
            .get(6)
            .copied()
            .or_else(|| kw_get(kw, "source"))
            .unwrap_or(PyVal::NONE);
        make_warning_message_obj(message, category, filename, lineno, file, line, source)
    });

    struct CatchState {
        record: bool,
        action: Option<String>,
        category: PyVal,
        lineno: i64,
        append: bool,
        saved_filters: Vec<PyVal>,
        saved_show: Option<PyVal>,
        saved_once: FxHashSet<(String, u64)>,
        saved_default: FxHashSet<(String, u64, String, i64)>,
    }

    let catch_warnings_fn = make_fn("catch_warnings", |args, kw| {
        let record = kw_get(kw, "record")
            .or_else(|| args.first().copied())
            .is_some_and(ops::py_truthy);
        let action = kw_get(kw, "action")
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let category = kw_get(kw, "category")
            .filter(|v| !v.is_none())
            .unwrap_or_else(|| lookup_warning_class("Warning"));
        let lineno = kw_get(kw, "lineno").and_then(as_i64).unwrap_or(0);
        let append = kw_get(kw, "append").is_some_and(ops::py_truthy);

        let st_cell = Arc::new(Mutex::new(CatchState {
            record,
            action,
            category,
            lineno,
            append,
            saved_filters: Vec::new(),
            saved_show: None,
            saved_once: FxHashSet::default(),
            saved_default: FxHashSet::default(),
        }));
        let enter_cell = Arc::clone(&st_cell);
        let exit_cell = Arc::clone(&st_cell);

        let enter_fn = make_fn("__enter__", move |_, _| {
            let fl = get_or_init_filters_list();
            let cur_filters = fl
                .as_obj()
                .and_then(pyc_rt::heap::list_to_vals)
                .unwrap_or_default();
            for &v in &cur_filters {
                pyc_rt::heap::inc_ref(v);
            }
            let (old_show, old_once, old_default) = {
                let mut ws = lock_mutex(warnings_state());
                let os = ws.showwarning_fn;
                if let Some(s) = os {
                    pyc_rt::heap::inc_ref(s);
                }
                let oo = ws.once.clone();
                let od = ws.default.clone();
                ws.once.clear();
                ws.default.clear();
                (os, oo, od)
            };
            let (do_record, opt_act, cat, lno, app) = {
                let mut cs = lock_mutex(&enter_cell);
                cs.saved_filters = cur_filters;
                cs.saved_show = old_show;
                cs.saved_once = old_once;
                cs.saved_default = old_default;
                (
                    cs.record,
                    cs.action.clone(),
                    cs.category,
                    cs.lineno,
                    cs.append,
                )
            };
            if let Some(act) = opt_act {
                let norm = if act == "all" { "always" } else { &act };
                let entry = py_tuple_val(vec![
                    py_str_val(norm),
                    PyVal::NONE,
                    cat,
                    PyVal::NONE,
                    py_int_val(lno),
                ]);
                insert_filter_tuple(entry, app);
            }
            if do_record {
                let log_list = py_list_val(Vec::new());
                pyc_rt::heap::inc_ref(log_list);
                let log_copy = log_list;
                let recorder = make_fn("_record_warning", move |rargs, _| {
                    let msg = rargs.first().copied().unwrap_or(PyVal::NONE);
                    let cat = rargs.get(1).copied().unwrap_or(PyVal::NONE);
                    let fname = rargs.get(2).copied().unwrap_or(PyVal::NONE);
                    let lno = rargs.get(3).copied().unwrap_or(PyVal::NONE);
                    let file = rargs.get(4).copied().unwrap_or(PyVal::NONE);
                    let line = rargs.get(5).copied().unwrap_or(PyVal::NONE);
                    let wm =
                        make_warning_message_obj(msg, cat, fname, lno, file, line, PyVal::NONE);
                    if let Some(lid) = log_copy.as_obj() {
                        pyc_rt::heap::list_push(lid, wm);
                    }
                    PyVal::NONE
                });
                pyc_rt::heap::inc_ref(recorder);
                let mut ws = lock_mutex(warnings_state());
                ws.showwarning_fn = Some(recorder);
                log_list
            } else {
                PyVal::NONE
            }
        });

        let exit_fn = make_fn("__exit__", move |_, _| {
            let (saved_filters, saved_show, saved_once, saved_default) = {
                let mut cs = lock_mutex(&exit_cell);
                (
                    std::mem::take(&mut cs.saved_filters),
                    cs.saved_show.take(),
                    std::mem::take(&mut cs.saved_once),
                    std::mem::take(&mut cs.saved_default),
                )
            };
            let fl = get_or_init_filters_list();
            if let Some(lid) = fl.as_obj() {
                let _ = arena::with_obj_mut(lid, |o| {
                    if let PyObject::List(pl) = o {
                        *pl = pyc_rt::PyList::from_vals(saved_filters);
                    }
                });
            }
            let prev_show = {
                let mut ws = lock_mutex(warnings_state());
                ws.once = saved_once;
                ws.default = saved_default;
                std::mem::replace(&mut ws.showwarning_fn, saved_show)
            };
            if let Some(p) = prev_show {
                pyc_rt::heap::dec_ref(p);
            }
            PyVal::FALSE
        });

        make_native_obj(
            "catch_warnings",
            vec![
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        )
    });

    make_module(
        mod_name,
        vec![
            ("filters".to_owned(), filters_list),
            ("warn".to_owned(), warn_fn),
            ("warn_explicit".to_owned(), warn_explicit_fn),
            ("simplefilter".to_owned(), simplefilter_fn),
            ("filterwarnings".to_owned(), filterwarnings_fn),
            ("resetwarnings".to_owned(), resetwarnings_fn),
            ("formatwarning".to_owned(), formatwarning_fn),
            ("showwarning".to_owned(), default_show),
            ("WarningMessage".to_owned(), warning_msg_ctor),
            ("catch_warnings".to_owned(), catch_warnings_fn),
        ],
    )
}

// =========================================================================
// `traceback`
// =========================================================================

fn make_frame_summary(file: &str, lineno: i64, name: &str) -> PyVal {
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

fn format_entries_to_py_list(entries: &[(String, i64, String)]) -> PyVal {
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

fn extract_frame_chain_entries(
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

fn parse_exc_args(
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

fn make_frame_info_obj(frame_val: PyVal, lineno: i64, context: i64) -> PyVal {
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

fn cleandoc_str(doc: &str) -> String {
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
