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

mod inspect_mod;
mod traceback_mod;

pub(crate) use inspect_mod::build_inspect_module;
#[allow(unused_imports)]
use inspect_mod::*;
pub(crate) use traceback_mod::build_traceback_module;
#[allow(unused_imports)]
use traceback_mod::*;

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
