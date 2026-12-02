//! Hierarchical `logging` loggers, handlers, formatters, and filters.

#[allow(unused_imports)]
use super::*;

pub(super) const LOG_NOTSET: i64 = 0;
pub(super) const LOG_DEBUG: i64 = 10;
pub(super) const LOG_INFO: i64 = 20;
pub(super) const LOG_WARNING: i64 = 30;
pub(super) const LOG_ERROR: i64 = 40;
pub(super) const LOG_CRITICAL: i64 = 50;

pub(super) fn level_to_name(level: i64) -> String {
    match level {
        LOG_NOTSET => "NOTSET".to_owned(),
        LOG_DEBUG => "DEBUG".to_owned(),
        LOG_INFO => "INFO".to_owned(),
        LOG_WARNING => "WARNING".to_owned(),
        LOG_ERROR => "ERROR".to_owned(),
        LOG_CRITICAL => "CRITICAL".to_owned(),
        other => format!("Level {other}"),
    }
}

pub(super) fn name_to_level(v: PyVal) -> i64 {
    if let Some(n) = as_i64(v) {
        return n;
    }
    match fmt::py_str(v).to_ascii_uppercase().as_str() {
        "CRITICAL" | "FATAL" => LOG_CRITICAL,
        "ERROR" => LOG_ERROR,
        "WARNING" | "WARN" => LOG_WARNING,
        "INFO" => LOG_INFO,
        "DEBUG" => LOG_DEBUG,
        _ => LOG_NOTSET,
    }
}

pub(super) struct FormatterState {
    pub(super) fmt: String,
}
pub(super) struct FormatterHandle(pub(super) Arc<Mutex<FormatterState>>);

pub(super) enum HandlerSink {
    Null,
    Stderr,
    Stream(PyVal),
    File(String),
}

pub(super) struct HandlerState {
    pub(super) level: i64,
    pub(super) formatter: Option<Arc<Mutex<FormatterState>>>,
    pub(super) filters: Vec<PyVal>,
    pub(super) sink: HandlerSink,
}
pub(super) struct HandlerHandle(pub(super) Arc<Mutex<HandlerState>>);

pub(super) struct LoggerInner {
    pub(super) name: String,
    pub(super) level: i64,
    pub(super) propagate: bool,
    pub(super) handlers: Vec<PyVal>,
    pub(super) filters: Vec<PyVal>,
}

pub(super) struct LoggerState {
    pub(super) inner: Mutex<LoggerInner>,
}

pub(super) fn logger_registry() -> &'static Mutex<HashMap<String, Arc<LoggerState>>> {
    static REG: OnceLock<Mutex<HashMap<String, Arc<LoggerState>>>> = OnceLock::new();
    REG.get_or_init(|| {
        let mut map = HashMap::new();
        map.insert(
            "root".to_owned(),
            Arc::new(LoggerState {
                inner: Mutex::new(LoggerInner {
                    name: "root".to_owned(),
                    level: LOG_WARNING,
                    propagate: true,
                    handlers: Vec::new(),
                    filters: Vec::new(),
                }),
            }),
        );
        Mutex::new(map)
    })
}

pub(super) fn get_or_create_logger(name: &str) -> Arc<LoggerState> {
    let key = if name.is_empty() || name == "root" {
        "root".to_owned()
    } else {
        name.to_owned()
    };
    let reg = logger_registry();
    if let Ok(mut g) = reg.lock() {
        if let Some(existing) = g.get(&key) {
            return Arc::clone(existing);
        }
        let lg = Arc::new(LoggerState {
            inner: Mutex::new(LoggerInner {
                name: key.clone(),
                level: LOG_NOTSET,
                propagate: true,
                handlers: Vec::new(),
                filters: Vec::new(),
            }),
        });
        g.insert(key, Arc::clone(&lg));
        return lg;
    }
    Arc::new(LoggerState {
        inner: Mutex::new(LoggerInner {
            name: key,
            level: LOG_NOTSET,
            propagate: true,
            handlers: Vec::new(),
            filters: Vec::new(),
        }),
    })
}

pub(super) fn parent_logger_name(name: &str) -> Option<String> {
    if name == "root" || name.is_empty() {
        return None;
    }
    match name.rfind('.') {
        Some(dot) => Some(name[..dot].to_owned()),
        None => Some("root".to_owned()),
    }
}

pub(super) fn effective_level(lg: &Arc<LoggerState>) -> i64 {
    let mut cur = Arc::clone(lg);
    loop {
        let (lvl, name) = cur
            .inner
            .lock()
            .ok()
            .map(|g| (g.level, g.name.clone()))
            .unwrap_or((LOG_NOTSET, "root".to_owned()));
        if lvl != LOG_NOTSET {
            return lvl;
        }
        let Some(p_name) = parent_logger_name(&name) else {
            return LOG_NOTSET;
        };
        cur = get_or_create_logger(&p_name);
    }
}

pub(super) fn format_log_message(msg: PyVal, args: &[PyVal]) -> String {
    let base = fmt::py_str(msg);
    if args.is_empty() {
        return base;
    }
    // Use Python `%` formatting (`ops::py_binop` Mod) cleanly!
    let rhs = if args.len() == 1 {
        args[0]
    } else {
        py_tuple_val(args.to_vec())
    };
    let formatted = ops::py_binop(ops::BINOP_MOD, py_str_val(&base), rhs);
    if ops::has_exc() {
        ops::clear_exc();
        base
    } else {
        fmt::py_str(formatted)
    }
}

pub(super) fn format_record_with(
    fmt_str: &str,
    name: &str,
    level: i64,
    levelname: &str,
    message: &str,
) -> String {
    fmt_str
        .replace("%(levelname)s", levelname)
        .replace("%(name)s", name)
        .replace("%(message)s", message)
        .replace("%(levelno)d", &level.to_string())
        .replace("%(levelno)s", &level.to_string())
}

pub(super) fn make_log_record_obj(name: &str, level: i64, msg: &str) -> PyVal {
    let levelname = level_to_name(level);
    let msg_s = msg.to_owned();
    let get_msg = make_fn("getMessage", move |_, _| py_str_val(msg_s.clone()));
    make_native_obj(
        "LogRecord",
        vec![
            ("name".to_owned(), py_str_val(name)),
            ("levelno".to_owned(), py_int_val(level)),
            ("levelname".to_owned(), py_str_val(levelname)),
            ("msg".to_owned(), py_str_val(msg)),
            ("message".to_owned(), py_str_val(msg)),
            ("getMessage".to_owned(), get_msg),
        ],
    )
}

pub(super) fn passes_filters(filters: &[PyVal], record: PyVal, _rec_name: &str) -> bool {
    for &f in filters {
        let filter_m = ops::py_getattr(f, "filter");
        let res = if !ops::has_exc() {
            ops::call_value(filter_m, &[record], &[])
        } else {
            ops::clear_exc();
            ops::call_value(f, &[record], &[])
        };
        if ops::has_exc() {
            ops::clear_exc();
            return false;
        }
        if !ops::py_truthy(res) {
            return false;
        }
    }
    true
}

pub(super) fn emit_to_handler(
    handler_val: PyVal,
    record: PyVal,
    name: &str,
    level: i64,
    msg: &str,
) {
    if let Some(hh) = extract_payload::<HandlerHandle>(handler_val) {
        let (h_lvl, filters, fmt_str, sink_kind) = {
            let Ok(g) = hh.0.lock() else {
                return;
            };
            let fstr = g
                .formatter
                .as_ref()
                .and_then(|f| f.lock().ok().map(|fg| fg.fmt.clone()))
                .unwrap_or_else(|| "%(message)s".to_owned());
            let sk = match &g.sink {
                HandlerSink::Null => 0u8,
                HandlerSink::Stderr => 1u8,
                HandlerSink::Stream(sv) => {
                    let _ = sv;
                    2u8
                }
                HandlerSink::File(_) => 3u8,
            };
            (g.level, g.filters.clone(), fstr, sk)
        };
        if level < h_lvl || !passes_filters(&filters, record, name) {
            return;
        }
        let line = format!(
            "{}\n",
            format_record_with(&fmt_str, name, level, &level_to_name(level), msg)
        );
        match sink_kind {
            0 => {}
            1 => {
                let _ = std::io::stderr().write_all(line.as_bytes());
            }
            2 => {
                let stream_v = hh.0.lock().ok().and_then(|g| match g.sink {
                    HandlerSink::Stream(sv) => Some(sv),
                    _ => None,
                });
                if let Some(sv) = stream_v {
                    let wm = ops::py_getattr(sv, "write");
                    if !ops::has_exc() {
                        let _ = ops::call_value(wm, &[py_str_val(line)], &[]);
                        if ops::has_exc() {
                            ops::clear_exc();
                        }
                    } else {
                        ops::clear_exc();
                    }
                }
            }
            3 => {
                let path = hh.0.lock().ok().and_then(|g| match &g.sink {
                    HandlerSink::File(p) => Some(p.clone()),
                    _ => None,
                });
                if let Some(p) = path
                    && let Ok(mut f) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(p)
                {
                    let _ = f.write_all(line.as_bytes());
                }
            }
            _ => {}
        }
        return;
    }
    // Custom Python Handler subclass: call `handler.handle(record)` or `handler.emit(record)`.
    let hm = ops::py_getattr(handler_val, "handle");
    if !ops::has_exc() {
        let _ = ops::call_value(hm, &[record], &[]);
    } else {
        ops::clear_exc();
        let em = ops::py_getattr(handler_val, "emit");
        if !ops::has_exc() {
            let _ = ops::call_value(em, &[record], &[]);
        }
    }
    if ops::has_exc() {
        ops::clear_exc();
    }
}

pub(super) fn logger_log_impl(lg: &Arc<LoggerState>, level: i64, msg: PyVal, msg_args: &[PyVal]) {
    if level < effective_level(lg) {
        return;
    }
    let rec_name = lg
        .inner
        .lock()
        .ok()
        .map(|g| g.name.clone())
        .unwrap_or_else(|| "root".to_owned());
    let formatted_msg = format_log_message(msg, msg_args);
    let record = make_log_record_obj(&rec_name, level, &formatted_msg);

    let own_filters = lg
        .inner
        .lock()
        .ok()
        .map(|g| g.filters.clone())
        .unwrap_or_default();
    if !passes_filters(&own_filters, record, &rec_name) {
        return;
    }

    let mut cur = Arc::clone(lg);
    let mut found_any_handler = false;
    loop {
        let (handlers, propagate, name) = cur
            .inner
            .lock()
            .ok()
            .map(|g| (g.handlers.clone(), g.propagate, g.name.clone()))
            .unwrap_or((Vec::new(), false, "root".to_owned()));
        for h in handlers {
            found_any_handler = true;
            emit_to_handler(h, record, &rec_name, level, &formatted_msg);
        }
        if !propagate {
            break;
        }
        let Some(p_name) = parent_logger_name(&name) else {
            break;
        };
        cur = get_or_create_logger(&p_name);
    }
    if !found_any_handler && level >= LOG_WARNING {
        let _ = std::io::stderr().write_all(format!("{formatted_msg}\n").as_bytes());
    }
}

pub(super) fn wrap_handler(sink: HandlerSink, type_name: &'static str) -> PyVal {
    let st = Arc::new(Mutex::new(HandlerState {
        level: LOG_NOTSET,
        formatter: None,
        filters: Vec::new(),
        sink,
    }));

    let s = Arc::clone(&st);
    let set_level = make_fn("setLevel", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = s.lock()
        {
            g.level = name_to_level(v);
        }
        PyVal::NONE
    });
    let s = Arc::clone(&st);
    let set_fmt = make_fn("setFormatter", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = s.lock()
        {
            g.formatter = extract_payload::<FormatterHandle>(v).map(|fh| Arc::clone(&fh.0));
        }
        PyVal::NONE
    });
    let s = Arc::clone(&st);
    let add_flt = make_fn("addFilter", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = s.lock()
        {
            pin(v);
            g.filters.push(v);
        }
        PyVal::NONE
    });
    let s = Arc::clone(&st);
    let rem_flt = make_fn("removeFilter", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = s.lock()
        {
            g.filters.retain(|&x| x.to_bits() != v.to_bits());
        }
        PyVal::NONE
    });
    let flush_fn = make_fn("flush", |_, _| PyVal::NONE);
    let close_fn = make_fn("close", |_, _| PyVal::NONE);

    make_native_obj_with(
        type_name,
        vec![
            ("setLevel".to_owned(), set_level),
            ("setFormatter".to_owned(), set_fmt),
            ("addFilter".to_owned(), add_flt),
            ("removeFilter".to_owned(), rem_flt),
            ("flush".to_owned(), flush_fn),
            ("close".to_owned(), close_fn),
        ],
        HandlerHandle(st),
    )
}

pub(super) fn wrap_logger(lg: Arc<LoggerState>) -> PyVal {
    let l = Arc::clone(&lg);
    let set_level = make_fn("setLevel", move |args, _| {
        if let Some(&v) = args.first()
            && let Ok(mut g) = l.inner.lock()
        {
            g.level = name_to_level(v);
        }
        PyVal::NONE
    });
    let l = Arc::clone(&lg);
    let get_eff = make_fn("getEffectiveLevel", move |_, _| {
        py_int_val(effective_level(&l))
    });
    let l = Arc::clone(&lg);
    let is_en = make_fn("isEnabledFor", move |args, _| {
        let lvl = args.first().map_or(LOG_NOTSET, |&v| name_to_level(v));
        PyVal::from_bool(lvl >= effective_level(&l))
    });
    let l = Arc::clone(&lg);
    let add_h = make_fn("addHandler", move |args, _| {
        if let Some(&h) = args.first()
            && let Ok(mut g) = l.inner.lock()
            && !g.handlers.iter().any(|&x| x.to_bits() == h.to_bits())
        {
            pin(h);
            g.handlers.push(h);
        }
        PyVal::NONE
    });
    let l = Arc::clone(&lg);
    let rem_h = make_fn("removeHandler", move |args, _| {
        if let Some(&h) = args.first()
            && let Ok(mut g) = l.inner.lock()
        {
            g.handlers.retain(|&x| x.to_bits() != h.to_bits());
        }
        PyVal::NONE
    });
    let l = Arc::clone(&lg);
    let add_f = make_fn("addFilter", move |args, _| {
        if let Some(&f) = args.first()
            && let Ok(mut g) = l.inner.lock()
        {
            pin(f);
            g.filters.push(f);
        }
        PyVal::NONE
    });
    let l = Arc::clone(&lg);
    let rem_f = make_fn("removeFilter", move |args, _| {
        if let Some(&f) = args.first()
            && let Ok(mut g) = l.inner.lock()
        {
            g.filters.retain(|&x| x.to_bits() != f.to_bits());
        }
        PyVal::NONE
    });

    let make_lvl_method = |mname: &'static str, lvl: i64, lg_c: Arc<LoggerState>| {
        make_fn(mname, move |args, _| {
            if let Some(&msg) = args.first() {
                logger_log_impl(&lg_c, lvl, msg, &args[1..]);
            }
            PyVal::NONE
        })
    };

    let l = Arc::clone(&lg);
    let log_fn = make_fn("log", move |args, _| {
        if args.len() >= 2 {
            let lvl = name_to_level(args[0]);
            logger_log_impl(&l, lvl, args[1], &args[2..]);
        }
        PyVal::NONE
    });

    let l = Arc::clone(&lg);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let k = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        let Ok(g) = l.inner.lock() else {
            return raise_exc("RuntimeError", "Logger lock poisoned");
        };
        match k.as_str() {
            "name" => py_str_val(g.name.clone()),
            "level" => py_int_val(g.level),
            "propagate" => PyVal::from_bool(g.propagate),
            "handlers" => py_list_val(g.handlers.clone()),
            "parent" => {
                let pname = parent_logger_name(&g.name);
                drop(g);
                match pname {
                    Some(pn) => wrap_logger(get_or_create_logger(&pn)),
                    None => PyVal::NONE,
                }
            }
            _ => raise_exc(
                "AttributeError",
                format!("'Logger' object has no attribute '{k}'"),
            ),
        }
    });

    let l = Arc::clone(&lg);
    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let k = as_str_exact(args[0]).unwrap_or_default();
        if let Ok(mut g) = l.inner.lock() {
            match k.as_str() {
                "propagate" => g.propagate = ops::py_truthy(args[1]),
                "level" => g.level = name_to_level(args[1]),
                _ => {}
            }
        }
        PyVal::NONE
    });

    make_native_obj(
        "Logger",
        vec![
            ("setLevel".to_owned(), set_level),
            ("getEffectiveLevel".to_owned(), get_eff),
            ("isEnabledFor".to_owned(), is_en),
            ("addHandler".to_owned(), add_h),
            ("removeHandler".to_owned(), rem_h),
            ("addFilter".to_owned(), add_f),
            ("removeFilter".to_owned(), rem_f),
            (
                "debug".to_owned(),
                make_lvl_method("debug", LOG_DEBUG, Arc::clone(&lg)),
            ),
            (
                "info".to_owned(),
                make_lvl_method("info", LOG_INFO, Arc::clone(&lg)),
            ),
            (
                "warning".to_owned(),
                make_lvl_method("warning", LOG_WARNING, Arc::clone(&lg)),
            ),
            (
                "warn".to_owned(),
                make_lvl_method("warn", LOG_WARNING, Arc::clone(&lg)),
            ),
            (
                "error".to_owned(),
                make_lvl_method("error", LOG_ERROR, Arc::clone(&lg)),
            ),
            (
                "exception".to_owned(),
                make_lvl_method("exception", LOG_ERROR, Arc::clone(&lg)),
            ),
            (
                "critical".to_owned(),
                make_lvl_method("critical", LOG_CRITICAL, Arc::clone(&lg)),
            ),
            (
                "fatal".to_owned(),
                make_lvl_method("fatal", LOG_CRITICAL, Arc::clone(&lg)),
            ),
            ("log".to_owned(), log_fn),
            ("__getattr__".to_owned(), getattr_fn),
            ("__setattr__".to_owned(), setattr_fn),
        ],
    )
}

pub(crate) fn build_logging_module() -> PyVal {
    let get_logger = make_fn("getLogger", |args, _| {
        let name = args
            .first()
            .filter(|v| !v.is_none())
            .map_or_else(|| "root".to_owned(), |&v| fmt::py_str(v));
        wrap_logger(get_or_create_logger(&name))
    });

    let get_level_name = make_fn("getLevelName", |args, _| {
        let Some(&v) = args.first() else {
            return py_str_val("NOTSET");
        };
        if let Some(n) = as_i64(v) {
            py_str_val(level_to_name(n))
        } else {
            py_int_val(name_to_level(v))
        }
    });

    let formatter_ctor = make_fn("Formatter", |args, kw| {
        let fmt_s = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "fmt"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| "%(message)s".to_owned());
        let st = Arc::new(Mutex::new(FormatterState { fmt: fmt_s }));
        let s = Arc::clone(&st);
        let format_fn = make_fn("format", move |args, _| {
            let Some(&rec) = args.first() else {
                return py_str_val(String::new());
            };
            let name = fmt::py_str(ops::py_getattr(rec, "name"));
            let level = as_i64(ops::py_getattr(rec, "levelno")).unwrap_or(0);
            let lname = fmt::py_str(ops::py_getattr(rec, "levelname"));
            let get_m = ops::py_getattr(rec, "getMessage");
            let msg = if !ops::has_exc() {
                fmt::py_str(ops::call_value(get_m, &[], &[]))
            } else {
                ops::clear_exc();
                fmt::py_str(ops::py_getattr(rec, "msg"))
            };
            if ops::has_exc() {
                ops::clear_exc();
            }
            let fs = s
                .lock()
                .ok()
                .map(|g| g.fmt.clone())
                .unwrap_or_else(|| "%(message)s".to_owned());
            py_str_val(format_record_with(&fs, &name, level, &lname, &msg))
        });
        make_native_obj_with(
            "Formatter",
            vec![("format".to_owned(), format_fn)],
            FormatterHandle(st),
        )
    });

    type BoundMethodFn = Arc<dyn Fn(PyVal, &[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;
    let make_method_desc = |mname: &'static str, f: BoundMethodFn| -> PyVal {
        let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
        let get_fn = make_fn("__get__", move |args, _| {
            let inst = args.get(1).copied().unwrap_or(PyVal::NONE);
            if inst.is_none() {
                let fa = Arc::clone(&f);
                return make_fn(mname, move |cargs, ckw| {
                    let Some(&self_v) = cargs.first() else {
                        return raise_exc("TypeError", "missing self argument");
                    };
                    fa(self_v, &cargs[1..], ckw)
                });
            }
            let fa = Arc::clone(&f);
            make_fn(mname, move |cargs, ckw| fa(inst, cargs, ckw))
        });
        let d_dict = py_dict_val(vec![(py_str_val("__get__"), get_fn)]);
        let d_cls = pyc_rt::object_model::build_class("_MethodDesc", &[obj_cls], d_dict, &[]);
        pyc_rt::object_model::object_new(d_cls)
    };

    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let filter_init = make_fn("__init__", |args, kw| {
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let name = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_default();
        let nlen = name.len() as i64;
        ops::py_setattr(self_v, "name", py_str_val(name));
        ops::py_setattr(self_v, "nlen", py_int_val(nlen));
        PyVal::NONE
    });
    let filter_method = make_method_desc(
        "filter",
        Arc::new(|self_v, args, _| {
            let Some(&rec) = args.first() else {
                return PyVal::TRUE;
            };
            let prefix_v = ops::py_getattr(self_v, "name");
            let prefix = if ops::has_exc() {
                ops::clear_exc();
                String::new()
            } else {
                fmt::py_str(prefix_v)
            };
            let rec_name_v = ops::py_getattr(rec, "name");
            let rec_name = if ops::has_exc() {
                ops::clear_exc();
                String::new()
            } else {
                fmt::py_str(rec_name_v)
            };
            let ok = prefix.is_empty()
                || rec_name == prefix
                || rec_name.starts_with(&format!("{prefix}."));
            PyVal::from_bool(ok)
        }),
    );
    let filter_dict = py_dict_val(vec![
        (py_str_val("__init__"), filter_init),
        (py_str_val("filter"), filter_method),
    ]);
    let filter_ctor = pyc_rt::object_model::build_class("Filter", &[obj_cls], filter_dict, &[]);

    let stream_handler_ctor = make_fn("StreamHandler", |args, kw| {
        let stream = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "stream"))
            .filter(|v| !v.is_none());
        let sink = match stream {
            Some(sv) => {
                pin(sv);
                HandlerSink::Stream(sv)
            }
            None => HandlerSink::Stderr,
        };
        wrap_handler(sink, "StreamHandler")
    });

    let file_handler_ctor = make_fn("FileHandler", |args, kw| {
        let Some(fname) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "filename"))
            .map(fmt::py_str)
        else {
            return raise_exc("TypeError", "FileHandler() missing filename");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "a".to_owned());
        if mode.starts_with('w') {
            let _ = std::fs::write(&fname, b"");
        }
        wrap_handler(HandlerSink::File(fname), "FileHandler")
    });

    let null_handler_ctor = make_fn("NullHandler", |_, _| {
        wrap_handler(HandlerSink::Null, "NullHandler")
    });

    let basic_config = make_fn("basicConfig", |_, kw| {
        let root = get_or_create_logger("root");
        let force = kw_get(kw, "force").is_some_and(ops::py_truthy);
        if force && let Ok(mut g) = root.inner.lock() {
            g.handlers.clear();
        }
        if let Some(lvl_v) = kw_get(kw, "level").filter(|v| !v.is_none())
            && let Ok(mut g) = root.inner.lock()
        {
            g.level = name_to_level(lvl_v);
        }
        let fmt_str = kw_get(kw, "format")
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| "%(levelname)s:%(name)s:%(message)s".to_owned());
        let formatter = Arc::new(Mutex::new(FormatterState { fmt: fmt_str }));

        let need_handler = root
            .inner
            .lock()
            .ok()
            .is_some_and(|g| g.handlers.is_empty());
        if need_handler {
            let h = if let Some(hv) = kw_get(kw, "handlers").filter(|v| !v.is_none()) {
                for item in collect_seq(hv) {
                    pin(item);
                    if let Ok(mut g) = root.inner.lock() {
                        g.handlers.push(item);
                    }
                }
                return PyVal::NONE;
            } else if let Some(fv) = kw_get(kw, "filename").filter(|v| !v.is_none()) {
                let p = fmt::py_str(fv);
                let mode = kw_get(kw, "filemode")
                    .and_then(as_str_exact)
                    .unwrap_or_else(|| "a".to_owned());
                if mode.starts_with('w') {
                    let _ = std::fs::write(&p, b"");
                }
                wrap_handler(HandlerSink::File(p), "FileHandler")
            } else if let Some(sv) = kw_get(kw, "stream").filter(|v| !v.is_none()) {
                pin(sv);
                wrap_handler(HandlerSink::Stream(sv), "StreamHandler")
            } else {
                wrap_handler(HandlerSink::Stderr, "StreamHandler")
            };
            if let Some(hh) = extract_payload::<HandlerHandle>(h)
                && let Ok(mut hg) = hh.0.lock()
            {
                hg.formatter = Some(formatter);
            }
            pin(h);
            if let Ok(mut g) = root.inner.lock() {
                g.handlers.push(h);
            }
        }
        PyVal::NONE
    });

    let root_shortcut = |mname: &'static str, lvl: i64| {
        make_fn(mname, move |args, _| {
            if let Some(&msg) = args.first() {
                let root = get_or_create_logger("root");
                logger_log_impl(&root, lvl, msg, &args[1..]);
            }
            PyVal::NONE
        })
    };

    make_module(
        "logging",
        vec![
            ("NOTSET".to_owned(), py_int_val(LOG_NOTSET)),
            ("DEBUG".to_owned(), py_int_val(LOG_DEBUG)),
            ("INFO".to_owned(), py_int_val(LOG_INFO)),
            ("WARNING".to_owned(), py_int_val(LOG_WARNING)),
            ("WARN".to_owned(), py_int_val(LOG_WARNING)),
            ("ERROR".to_owned(), py_int_val(LOG_ERROR)),
            ("CRITICAL".to_owned(), py_int_val(LOG_CRITICAL)),
            ("FATAL".to_owned(), py_int_val(LOG_CRITICAL)),
            ("getLogger".to_owned(), get_logger),
            ("getLevelName".to_owned(), get_level_name),
            ("Formatter".to_owned(), formatter_ctor),
            ("Filter".to_owned(), filter_ctor),
            ("Handler".to_owned(), stream_handler_ctor),
            ("StreamHandler".to_owned(), stream_handler_ctor),
            ("FileHandler".to_owned(), file_handler_ctor),
            ("NullHandler".to_owned(), null_handler_ctor),
            ("basicConfig".to_owned(), basic_config),
            ("debug".to_owned(), root_shortcut("debug", LOG_DEBUG)),
            ("info".to_owned(), root_shortcut("info", LOG_INFO)),
            ("warning".to_owned(), root_shortcut("warning", LOG_WARNING)),
            ("error".to_owned(), root_shortcut("error", LOG_ERROR)),
            (
                "critical".to_owned(),
                root_shortcut("critical", LOG_CRITICAL),
            ),
        ],
    )
}

// =========================================================================
// PART 3: `decimal` / `_decimal` (IBM General Decimal Arithmetic / IEEE 754-2008)
// =========================================================================
