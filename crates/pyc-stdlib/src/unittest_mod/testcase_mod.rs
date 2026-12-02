//! `TestCase` assertions and `unittest` module builder.

#[allow(unused_imports)]
use super::*;

pub(crate) fn build_unittest_module() -> PyVal {
    let skip_test_cls = ensure_exc_subclass("SkipTest", "Exception");
    let obj_cls = with_rt(|rt| {
        rt.type_classes
            .get(&pyc_rt::heap::BuiltinType::Object)
            .copied()
            .unwrap_or(PyVal::NONE)
    });

    let tc_dict = py_dict_val(vec![
        (
            py_str_val("__init__"),
            make_fn("__init__", |a, _| {
                if let Some(&self_v) = a.first() {
                    let mname = a
                        .get(1)
                        .and_then(|&v| as_str_exact(v))
                        .unwrap_or_else(|| "runTest".to_owned());
                    ops::py_setattr(self_v, "_testMethodName", py_str_val(mname));
                    ops::py_setattr(self_v, "_cleanups", py_list_val(Vec::new()));
                }
                PyVal::NONE
            }),
        ),
        (
            py_str_val("setUp"),
            make_method_desc("setUp", Arc::new(|_, _, _| PyVal::NONE)),
        ),
        (
            py_str_val("tearDown"),
            make_method_desc("tearDown", Arc::new(|_, _, _| PyVal::NONE)),
        ),
        (
            py_str_val("setUpClass"),
            pyc_rt::heap::alloc(PyObject::ClassMethod(make_fn("setUpClass", |_, _| {
                PyVal::NONE
            }))),
        ),
        (
            py_str_val("tearDownClass"),
            pyc_rt::heap::alloc(PyObject::ClassMethod(make_fn("tearDownClass", |_, _| {
                PyVal::NONE
            }))),
        ),
        (
            py_str_val("addCleanup"),
            make_method_desc(
                "addCleanup",
                Arc::new(|self_v, a, kw| {
                    let Some(&func) = a.first() else {
                        return PyVal::NONE;
                    };
                    let cleanups = ops::py_getattr(self_v, "_cleanups");
                    let cleanups = if ops::has_exc() {
                        ops::clear_exc();
                        let l = py_list_val(Vec::new());
                        ops::py_setattr(self_v, "_cleanups", l);
                        l
                    } else {
                        cleanups
                    };
                    let entry = py_tuple_val(vec![
                        func,
                        py_tuple_val(a[1..].to_vec()),
                        py_dict_val(
                            kw.iter()
                                .map(|(k, v)| (py_str_val(k.clone()), *v))
                                .collect(),
                        ),
                    ]);
                    let app = ops::py_getattr(cleanups, "append");
                    if !ops::has_exc() {
                        let _ = ops::call_value(app, &[entry], &[]);
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("doCleanups"),
            make_method_desc(
                "doCleanups",
                Arc::new(|self_v, _, _| {
                    let cleanups = ops::py_getattr(self_v, "_cleanups");
                    if ops::has_exc() {
                        ops::clear_exc();
                        return PyVal::TRUE;
                    }
                    let mut items = collect_seq(cleanups);
                    ops::py_setattr(self_v, "_cleanups", py_list_val(Vec::new()));
                    let mut ok = true;
                    while let Some(entry) = items.pop() {
                        let parts = collect_seq(entry);
                        if parts.len() >= 3 {
                            let f = parts[0];
                            let fargs = collect_seq(parts[1]);
                            let mut fkw = Vec::new();
                            if let Some(did) = parts[2].as_obj() {
                                let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                                    PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                                    _ => Vec::new(),
                                })
                                .unwrap_or_default();
                                for (k, v) in pairs {
                                    fkw.push((fmt::py_str(k), v));
                                }
                            }
                            let _ = ops::call_value(f, &fargs, &fkw);
                            if ops::has_exc() {
                                ops::clear_exc();
                                ok = false;
                            }
                        }
                    }
                    PyVal::from_bool(ok)
                }),
            ),
        ),
        (
            py_str_val("subTest"),
            make_method_desc(
                "subTest",
                Arc::new(|_, _, _| {
                    make_native_obj(
                        "_SubTest",
                        vec![
                            (
                                "__enter__".to_owned(),
                                make_fn("__enter__", |_, _| PyVal::NONE),
                            ),
                            (
                                "__exit__".to_owned(),
                                make_fn("__exit__", |_, _| PyVal::FALSE),
                            ),
                        ],
                    )
                }),
            ),
        ),
        (
            py_str_val("skipTest"),
            make_method_desc(
                "skipTest",
                Arc::new(|_, a, _| {
                    let reason = a.first().map_or_else(String::new, |&v| fmt::py_str(v));
                    raise_exc("SkipTest", reason)
                }),
            ),
        ),
        (
            py_str_val("fail"),
            make_method_desc(
                "fail",
                Arc::new(|_, a, _| {
                    let msg = a
                        .first()
                        .map_or_else(|| "None".to_owned(), |&v| fmt::py_str(v));
                    raise_exc("AssertionError", msg)
                }),
            ),
        ),
        (
            py_str_val("assertEqual"),
            make_method_desc(
                "assertEqual",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && !ops::py_eq(a[0], a[1]) {
                        return raise_exc(
                            "AssertionError",
                            format!("{} != {}", fmt::py_repr(a[0]), fmt::py_repr(a[1])),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertNotEqual"),
            make_method_desc(
                "assertNotEqual",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && ops::py_eq(a[0], a[1]) {
                        return raise_exc(
                            "AssertionError",
                            format!("{} == {}", fmt::py_repr(a[0]), fmt::py_repr(a[1])),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertTrue"),
            make_method_desc(
                "assertTrue",
                Arc::new(|_, a, _| {
                    if !a.is_empty() && !ops::py_truthy(a[0]) {
                        return raise_exc("AssertionError", "False is not true");
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertFalse"),
            make_method_desc(
                "assertFalse",
                Arc::new(|_, a, _| {
                    if !a.is_empty() && ops::py_truthy(a[0]) {
                        return raise_exc("AssertionError", "True is not false");
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertIn"),
            make_method_desc(
                "assertIn",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && !ops::py_contains(a[0], a[1]) {
                        return raise_exc(
                            "AssertionError",
                            format!("{} not found in {}", fmt::py_repr(a[0]), fmt::py_repr(a[1])),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertNotIn"),
            make_method_desc(
                "assertNotIn",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && ops::py_contains(a[0], a[1]) {
                        return raise_exc(
                            "AssertionError",
                            format!(
                                "{} unexpectedly found in {}",
                                fmt::py_repr(a[0]),
                                fmt::py_repr(a[1])
                            ),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertIs"),
            make_method_desc(
                "assertIs",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && a[0] != a[1] {
                        return raise_exc(
                            "AssertionError",
                            format!("{} is not {}", fmt::py_repr(a[0]), fmt::py_repr(a[1])),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertIsNot"),
            make_method_desc(
                "assertIsNot",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && a[0] == a[1] {
                        return raise_exc(
                            "AssertionError",
                            format!("unexpectedly identical: {}", fmt::py_repr(a[0])),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertIsNone"),
            make_method_desc(
                "assertIsNone",
                Arc::new(|_, a, _| {
                    if !a.is_empty() && !a[0].is_none() {
                        return raise_exc(
                            "AssertionError",
                            format!("{} is not None", fmt::py_repr(a[0])),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertIsNotNone"),
            make_method_desc(
                "assertIsNotNone",
                Arc::new(|_, a, _| {
                    if !a.is_empty() && a[0].is_none() {
                        return raise_exc("AssertionError", "unexpectedly None");
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertIsInstance"),
            make_method_desc(
                "assertIsInstance",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 {
                        let isinst = with_rt(|rt| {
                            rt.builtins
                                .get("isinstance")
                                .copied()
                                .unwrap_or(PyVal::NONE)
                        });
                        let ok = ops::call_value(isinst, &[a[0], a[1]], &[]);
                        if !ops::has_exc() && !ops::py_truthy(ok) {
                            return raise_exc(
                                "AssertionError",
                                format!(
                                    "{} is not an instance of {}",
                                    fmt::py_repr(a[0]),
                                    fmt::py_repr(a[1])
                                ),
                            );
                        }
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertNotIsInstance"),
            make_method_desc(
                "assertNotIsInstance",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 {
                        let isinst = with_rt(|rt| {
                            rt.builtins
                                .get("isinstance")
                                .copied()
                                .unwrap_or(PyVal::NONE)
                        });
                        let ok = ops::call_value(isinst, &[a[0], a[1]], &[]);
                        if !ops::has_exc() && ops::py_truthy(ok) {
                            return raise_exc(
                                "AssertionError",
                                format!(
                                    "{} is an instance of {}",
                                    fmt::py_repr(a[0]),
                                    fmt::py_repr(a[1])
                                ),
                            );
                        }
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertGreater"),
            make_method_desc(
                "assertGreater",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && !ops::py_truthy(ops::py_cmp(ops::CMP_GT, a[0], a[1])) {
                        return raise_exc(
                            "AssertionError",
                            format!(
                                "{} not greater than {}",
                                fmt::py_repr(a[0]),
                                fmt::py_repr(a[1])
                            ),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertGreaterEqual"),
            make_method_desc(
                "assertGreaterEqual",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && !ops::py_truthy(ops::py_cmp(ops::CMP_GTE, a[0], a[1])) {
                        return raise_exc(
                            "AssertionError",
                            format!(
                                "{} not greater than or equal to {}",
                                fmt::py_repr(a[0]),
                                fmt::py_repr(a[1])
                            ),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertLess"),
            make_method_desc(
                "assertLess",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && !ops::py_truthy(ops::py_cmp(ops::CMP_LT, a[0], a[1])) {
                        return raise_exc(
                            "AssertionError",
                            format!(
                                "{} not less than {}",
                                fmt::py_repr(a[0]),
                                fmt::py_repr(a[1])
                            ),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertLessEqual"),
            make_method_desc(
                "assertLessEqual",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 && !ops::py_truthy(ops::py_cmp(ops::CMP_LTE, a[0], a[1])) {
                        return raise_exc(
                            "AssertionError",
                            format!(
                                "{} not less than or equal to {}",
                                fmt::py_repr(a[0]),
                                fmt::py_repr(a[1])
                            ),
                        );
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertAlmostEqual"),
            make_method_desc(
                "assertAlmostEqual",
                Arc::new(|_, a, kw| {
                    if a.len() >= 2
                        && let (Some(x), Some(y)) = (as_f64(a[0]), as_f64(a[1]))
                    {
                        let places = a
                            .get(2)
                            .copied()
                            .or_else(|| kw_get(kw, "places"))
                            .and_then(as_i64)
                            .unwrap_or(7)
                            .clamp(0, 15) as i32;
                        let tol = kw_get(kw, "delta")
                            .and_then(as_f64)
                            .unwrap_or_else(|| 0.5 * 10.0_f64.powi(-places));
                        if (x - y).abs() >= tol {
                            return raise_exc(
                                "AssertionError",
                                format!("{x} != {y} within {places} places"),
                            );
                        }
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertRegex"),
            make_method_desc(
                "assertRegex",
                Arc::new(|_, a, _| {
                    if a.len() >= 2 {
                        let re_mod = pyc_rt::hooks::import_module_full("re");
                        let search = ops::py_getattr(re_mod, "search");
                        let m = ops::call_value(search, &[a[1], a[0]], &[]);
                        if !ops::has_exc() && m.is_none() {
                            return raise_exc(
                                "AssertionError",
                                format!(
                                    "Regex didn't match: {} not found in {}",
                                    fmt::py_repr(a[1]),
                                    fmt::py_repr(a[0])
                                ),
                            );
                        }
                    }
                    PyVal::NONE
                }),
            ),
        ),
        (
            py_str_val("assertRaises"),
            make_method_desc(
                "assertRaises",
                Arc::new(|_, a, kw| {
                    let expected = a.first().copied().unwrap_or(PyVal::NONE);
                    // Callable form: `self.assertRaises(ValueError, fn, *args, **kw)`
                    if let Some(&func) = a.get(1) {
                        let _ = ops::call_value(func, &a[2..], kw);
                        if !ops::has_exc() {
                            return raise_exc(
                                "AssertionError",
                                format!("{} not raised", fmt::py_repr(expected)),
                            );
                        }
                        let exc = take_pending_exc();
                        let matched = ops::exc_matches(exc, expected);
                        if matched {
                            dec_ref(exc);
                            return PyVal::NONE;
                        }
                        set_thread_exc(Some(exc));
                        return PyVal::NONE;
                    }
                    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
                    let expected_keep = KeepVal::new(expected);
                    let sr_enter = Arc::clone(&self_ref);
                    let enter_fn = make_fn("__enter__", move |_, _| {
                        sr_enter.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                    });
                    let sr_exit = Arc::clone(&self_ref);
                    let exit_fn = make_fn("__exit__", move |eargs, _| {
                        let expected = expected_keep.val();
                        let exc_type = eargs.first().copied().unwrap_or(PyVal::NONE);
                        let exc_val = eargs.get(1).copied().unwrap_or(PyVal::NONE);
                        if exc_type.is_none() {
                            return raise_exc(
                                "AssertionError",
                                format!("{} not raised", fmt::py_repr(expected)),
                            );
                        }
                        let matched = ops::exc_matches(exc_val, expected)
                            || pyc_rt::heap::is_subclass_arena(exc_type, expected);
                        if matched {
                            if let Some(ctx) = sr_exit.lock().ok().and_then(|g| *g) {
                                ops::py_setattr(ctx, "exception", exc_val);
                            }
                            PyVal::TRUE
                        } else {
                            PyVal::FALSE
                        }
                    });
                    let ctx = make_native_obj(
                        "_AssertRaisesContext",
                        vec![
                            ("exception".to_owned(), PyVal::NONE),
                            ("__enter__".to_owned(), enter_fn),
                            ("__exit__".to_owned(), exit_fn),
                        ],
                    );
                    if let Ok(mut g) = self_ref.lock() {
                        *g = Some(ctx);
                    }
                    ctx
                }),
            ),
        ),
        (
            py_str_val("assertRaisesRegex"),
            make_method_desc(
                "assertRaisesRegex",
                Arc::new(|_, a, _| {
                    let expected_keep = KeepVal::new(a.first().copied().unwrap_or(PyVal::NONE));
                    let regex_keep = KeepVal::new(a.get(1).copied().unwrap_or(PyVal::NONE));
                    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
                    let sr_en = Arc::clone(&self_ref);
                    let sr_ex = Arc::clone(&self_ref);
                    let ctx = make_native_obj(
                        "_AssertRaisesContext",
                        vec![
                            ("exception".to_owned(), PyVal::NONE),
                            (
                                "__enter__".to_owned(),
                                make_fn("__enter__", move |_, _| {
                                    sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                                }),
                            ),
                            (
                                "__exit__".to_owned(),
                                make_fn("__exit__", move |eargs, _| {
                                    let expected = expected_keep.val();
                                    let regex = regex_keep.val();
                                    let exc_type = eargs.first().copied().unwrap_or(PyVal::NONE);
                                    let exc_val = eargs.get(1).copied().unwrap_or(PyVal::NONE);
                                    if exc_type.is_none() {
                                        return raise_exc(
                                            "AssertionError",
                                            format!("{} not raised", fmt::py_repr(expected)),
                                        );
                                    }
                                    let matched = ops::exc_matches(exc_val, expected)
                                        || pyc_rt::heap::is_subclass_arena(exc_type, expected);
                                    if !matched {
                                        return PyVal::FALSE;
                                    }
                                    let re_mod = pyc_rt::hooks::import_module_full("re");
                                    let search = ops::py_getattr(re_mod, "search");
                                    let msg = py_str_val(fmt::py_str(exc_val));
                                    let m = ops::call_value(search, &[regex, msg], &[]);
                                    if !ops::has_exc() && m.is_none() {
                                        return raise_exc(
                                            "AssertionError",
                                            format!(
                                                "{} does not match {}",
                                                fmt::py_repr(regex),
                                                fmt::py_repr(msg)
                                            ),
                                        );
                                    }
                                    if let Some(c) = sr_ex.lock().ok().and_then(|g| *g) {
                                        ops::py_setattr(c, "exception", exc_val);
                                    }
                                    PyVal::TRUE
                                }),
                            ),
                        ],
                    );
                    if let Ok(mut g) = self_ref.lock() {
                        *g = Some(ctx);
                    }
                    ctx
                }),
            ),
        ),
        (
            py_str_val("assertWarns"),
            make_method_desc(
                "assertWarns",
                Arc::new(|_, _, _| {
                    make_native_obj(
                        "_AssertWarnsContext",
                        vec![
                            ("warnings".to_owned(), py_list_val(Vec::new())),
                            (
                                "__enter__".to_owned(),
                                make_fn("__enter__", |_, _| PyVal::NONE),
                            ),
                            (
                                "__exit__".to_owned(),
                                make_fn("__exit__", |_, _| PyVal::FALSE),
                            ),
                        ],
                    )
                }),
            ),
        ),
        (
            py_str_val("assertLogs"),
            make_method_desc(
                "assertLogs",
                Arc::new(|_, a, kw| {
                    let logger_name = a
                        .first()
                        .copied()
                        .or_else(|| kw_get(kw, "logger"))
                        .filter(|v| !v.is_none())
                        .map_or_else(|| "root".to_owned(), fmt::py_str);
                    let level_keep = KeepVal::new(
                        a.get(1)
                            .copied()
                            .or_else(|| kw_get(kw, "level"))
                            .unwrap_or_else(|| py_str_val("INFO")),
                    );
                    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
                    type LogTriple = (KeepVal, KeepVal, KeepVal);
                    let buf_ref: Arc<Mutex<Option<LogTriple>>> = Arc::new(Mutex::new(None));
                    let sr_en = Arc::clone(&self_ref);
                    let br_en = Arc::clone(&buf_ref);
                    let br_ex = Arc::clone(&buf_ref);
                    let sr_ex = Arc::clone(&self_ref);
                    let lname = logger_name;
                    let ctx = make_native_obj(
                        "_AssertLogsContext",
                        vec![
                            ("output".to_owned(), py_list_val(Vec::new())),
                            ("records".to_owned(), py_list_val(Vec::new())),
                            (
                                "__enter__".to_owned(),
                                make_fn("__enter__", move |_, _| {
                                    let level = level_keep.val();
                                    let log_mod = pyc_rt::hooks::import_module_full("logging");
                                    let io_mod = pyc_rt::hooks::import_module_full("io");
                                    let get_l = ops::py_getattr(log_mod, "getLogger");
                                    let lg = ops::call_value(get_l, &[py_str_val(&lname)], &[]);
                                    let sio_cls = ops::py_getattr(io_mod, "StringIO");
                                    let sio = ops::call_value(sio_cls, &[], &[]);
                                    let sh_cls = ops::py_getattr(log_mod, "StreamHandler");
                                    let sh = ops::call_value(sh_cls, &[sio], &[]);
                                    let fmt_cls = ops::py_getattr(log_mod, "Formatter");
                                    let fmt_o = ops::call_value(
                                        fmt_cls,
                                        &[py_str_val("%(levelname)s:%(name)s:%(message)s")],
                                        &[],
                                    );
                                    let sf = ops::py_getattr(sh, "setFormatter");
                                    let _ = ops::call_value(sf, &[fmt_o], &[]);
                                    let sl = ops::py_getattr(sh, "setLevel");
                                    let _ = ops::call_value(sl, &[level], &[]);
                                    let lsl = ops::py_getattr(lg, "setLevel");
                                    let _ = ops::call_value(lsl, &[level], &[]);
                                    let ah = ops::py_getattr(lg, "addHandler");
                                    let _ = ops::call_value(ah, &[sh], &[]);
                                    if let Ok(mut g) = br_en.lock() {
                                        *g = Some((
                                            KeepVal::new(lg),
                                            KeepVal::new(sh),
                                            KeepVal::new(sio),
                                        ));
                                    }
                                    sr_en.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
                                }),
                            ),
                            (
                                "__exit__".to_owned(),
                                make_fn("__exit__", move |eargs, _| {
                                    let exc_t = eargs.first().copied().unwrap_or(PyVal::NONE);
                                    if let Some((lg, sh, sio)) =
                                        br_ex.lock().ok().and_then(|mut g| g.take())
                                    {
                                        let rh = ops::py_getattr(lg.val(), "removeHandler");
                                        let _ = ops::call_value(rh, &[sh.val()], &[]);
                                        let gv = ops::py_getattr(sio.val(), "getvalue");
                                        let txt = fmt::py_str(ops::call_value(gv, &[], &[]));
                                        let lines: Vec<PyVal> = txt
                                            .lines()
                                            .filter(|l| !l.is_empty())
                                            .map(|l| py_str_val(l.to_owned()))
                                            .collect();
                                        let empty = lines.is_empty();
                                        if let Some(c) = sr_ex.lock().ok().and_then(|g| *g) {
                                            ops::py_setattr(c, "output", py_list_val(lines));
                                        }
                                        if exc_t.is_none() && empty {
                                            return raise_exc(
                                                "AssertionError",
                                                "no logs of level INFO or higher triggered",
                                            );
                                        }
                                    }
                                    PyVal::FALSE
                                }),
                            ),
                        ],
                    );
                    if let Ok(mut g) = self_ref.lock() {
                        *g = Some(ctx);
                    }
                    ctx
                }),
            ),
        ),
    ]);
    let tc_cls = pyc_rt::object_model::build_class("TestCase", &[obj_cls], tc_dict, &[]);

    let skip_fn = make_fn("skip", |args, _| {
        let reason = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        make_fn("skip_decorator", move |dargs, _| {
            let Some(&item) = dargs.first() else {
                return PyVal::NONE;
            };
            ops::py_setattr(item, "__unittest_skip__", PyVal::TRUE);
            ops::py_setattr(item, "__unittest_skip_why__", py_str_val(reason.clone()));
            item
        })
    });
    let skip_if_fn = make_fn("skipIf", |args, _| {
        let cond = args.first().is_some_and(|&v| ops::py_truthy(v));
        let reason = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        make_fn("skipIf_decorator", move |dargs, _| {
            let Some(&item) = dargs.first() else {
                return PyVal::NONE;
            };
            if cond {
                ops::py_setattr(item, "__unittest_skip__", PyVal::TRUE);
                ops::py_setattr(item, "__unittest_skip_why__", py_str_val(reason.clone()));
            }
            item
        })
    });
    let skip_unless_fn = make_fn("skipUnless", |args, _| {
        let cond = args.first().is_some_and(|&v| ops::py_truthy(v));
        let reason = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        make_fn("skipUnless_decorator", move |dargs, _| {
            let Some(&item) = dargs.first() else {
                return PyVal::NONE;
            };
            if !cond {
                ops::py_setattr(item, "__unittest_skip__", PyVal::TRUE);
                ops::py_setattr(item, "__unittest_skip_why__", py_str_val(reason.clone()));
            }
            item
        })
    });
    let expected_failure_fn = make_fn("expectedFailure", |args, _| {
        let Some(&item) = args.first() else {
            return PyVal::NONE;
        };
        ops::py_setattr(item, "__unittest_expecting_failure__", PyVal::TRUE);
        item
    });

    let test_result_ctor = make_fn("TestResult", |_, _| {
        wrap_test_result(Arc::new(Mutex::new(TestResultState {
            tests_run: 0,
            failures: Vec::new(),
            errors: Vec::new(),
            skipped: Vec::new(),
            expected_failures: Vec::new(),
            unexpected_successes: Vec::new(),
            failfast: false,
        })))
    });

    let test_suite_ctor = make_fn("TestSuite", |args, _| {
        let items = Arc::new(Mutex::new(Vec::new()));
        let suite = wrap_test_suite(items);
        if let Some(&init) = args.first() {
            let adds = ops::py_getattr(suite, "addTests");
            let _ = ops::call_value(adds, &[init], &[]);
        }
        suite
    });

    let tc_for_loader = tc_cls;
    let test_loader_ctor = make_fn("TestLoader", move |_, _| {
        let tc1 = tc_for_loader;
        let tc2 = tc_for_loader;
        make_native_obj(
            "TestLoader",
            vec![
                (
                    "loadTestsFromTestCase".to_owned(),
                    make_fn("TestLoader.loadTestsFromTestCase", |args, _| {
                        let Some(&cls) = args.first() else {
                            return wrap_test_suite(Arc::new(Mutex::new(Vec::new())));
                        };
                        let items = collect_test_methods_for_class(cls);
                        wrap_test_suite(Arc::new(Mutex::new(items)))
                    }),
                ),
                (
                    "loadTestsFromModule".to_owned(),
                    make_fn("TestLoader.loadTestsFromModule", move |args, _| {
                        let Some(&mod_v) = args.first() else {
                            return wrap_test_suite(Arc::new(Mutex::new(Vec::new())));
                        };
                        let pairs: Vec<(String, PyVal)> = mod_v
                            .as_obj()
                            .and_then(|id| {
                                pyc_rt::arena::with_obj(id, |o| match o {
                                    PyObject::Module { attrs, .. } => {
                                        Some(attrs.iter().map(|(k, v)| (k.clone(), *v)).collect())
                                    }
                                    PyObject::Dict(d) => Some(
                                        d.iter_pairs().map(|(k, v)| (fmt::py_str(k), v)).collect(),
                                    ),
                                    _ => None,
                                })
                                .flatten()
                            })
                            .unwrap_or_default();
                        let items = collect_testcases_from_pairs(pairs, tc1);
                        wrap_test_suite(Arc::new(Mutex::new(items)))
                    }),
                ),
                (
                    "discover".to_owned(),
                    make_fn("TestLoader.discover", move |args, kw| {
                        let start_dir = args
                            .first()
                            .copied()
                            .or_else(|| kw_get(kw, "start_dir"))
                            .map_or_else(|| ".".to_owned(), fmt::py_str);
                        let pattern = args
                            .get(1)
                            .copied()
                            .or_else(|| kw_get(kw, "pattern"))
                            .and_then(as_str_exact)
                            .unwrap_or_else(|| "test*.py".to_owned());
                        let mut found = Vec::new();
                        discover_dir_recursive(Path::new(&start_dir), &pattern, tc2, &mut found);
                        wrap_test_suite(Arc::new(Mutex::new(found)))
                    }),
                ),
            ],
        )
    });

    let runner_ctor = make_fn("TextTestRunner", |args, kw| {
        let stream = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "stream"))
            .filter(|v| !v.is_none())
            .map(KeepVal::new);
        let verbosity = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "verbosity"))
            .and_then(as_i64)
            .unwrap_or(1);
        let failfast = kw_get(kw, "failfast").is_some_and(ops::py_truthy);
        make_native_obj(
            "TextTestRunner",
            vec![(
                "run".to_owned(),
                make_fn("TextTestRunner.run", move |rargs, _| {
                    let test = rargs.first().copied().unwrap_or(PyVal::NONE);
                    let res_state = Arc::new(Mutex::new(TestResultState {
                        tests_run: 0,
                        failures: Vec::new(),
                        errors: Vec::new(),
                        skipped: Vec::new(),
                        expected_failures: Vec::new(),
                        unexpected_successes: Vec::new(),
                        failfast,
                    }));
                    let res_obj = wrap_test_result(Arc::clone(&res_state));
                    let run_m = ops::py_getattr(test, "run");
                    if !ops::has_exc() {
                        let _ = ops::call_value(run_m, &[res_obj], &[]);
                    } else {
                        ops::clear_exc();
                    }
                    if let Some(ref sv) = stream
                        && verbosity > 0
                        && let Ok(g) = res_state.lock()
                    {
                        let status = if g.failures.is_empty() && g.errors.is_empty() {
                            "OK"
                        } else {
                            "FAILED"
                        };
                        let summary = format!("Ran {} tests\n\n{status}\n", g.tests_run);
                        let wm = ops::py_getattr(sv.val(), "write");
                        if !ops::has_exc() {
                            let _ = ops::call_value(wm, &[py_str_val(summary)], &[]);
                        } else {
                            ops::clear_exc();
                        }
                    }
                    res_obj
                }),
            )],
        )
    });

    let tc_for_main = tc_cls;
    let main_fn = make_fn("main", move |_, kw| {
        let do_exit = kw_get(kw, "exit").is_none_or(ops::py_truthy);
        let verbosity = kw_get(kw, "verbosity").and_then(as_i64).unwrap_or(1);
        let pairs: Vec<(String, PyVal)> =
            with_rt(|rt| rt.globals.iter().map(|(k, &v)| (k.clone(), v)).collect());
        let items = collect_testcases_from_pairs(pairs, tc_for_main);
        let suite = wrap_test_suite(Arc::new(Mutex::new(items)));
        let res_state = Arc::new(Mutex::new(TestResultState {
            tests_run: 0,
            failures: Vec::new(),
            errors: Vec::new(),
            skipped: Vec::new(),
            expected_failures: Vec::new(),
            unexpected_successes: Vec::new(),
            failfast: false,
        }));
        let res_obj = wrap_test_result(Arc::clone(&res_state));
        let rm = ops::py_getattr(suite, "run");
        let _ = ops::call_value(rm, &[res_obj], &[]);
        let ok = res_state.lock().is_ok_and(|g| {
            g.failures.is_empty() && g.errors.is_empty() && g.unexpected_successes.is_empty()
        });
        if verbosity > 0
            && let Ok(g) = res_state.lock()
        {
            eprintln!(
                "Ran {} tests ({})",
                g.tests_run,
                if ok { "OK" } else { "FAILED" }
            );
        }
        if do_exit {
            return raise_exc("SystemExit", if ok { "0" } else { "1" });
        }
        make_native_obj("TestProgram", vec![("result".to_owned(), res_obj)])
    });

    let mock_mod = build_unittest_mock_module();
    let default_loader = ops::call_value(test_loader_ctor, &[], &[]);

    make_module(
        "unittest",
        vec![
            ("TestCase".to_owned(), tc_cls),
            ("TestSuite".to_owned(), test_suite_ctor),
            ("TestResult".to_owned(), test_result_ctor),
            ("TestLoader".to_owned(), test_loader_ctor),
            ("defaultTestLoader".to_owned(), default_loader),
            ("TextTestRunner".to_owned(), runner_ctor),
            ("SkipTest".to_owned(), skip_test_cls),
            ("skip".to_owned(), skip_fn),
            ("skipIf".to_owned(), skip_if_fn),
            ("skipUnless".to_owned(), skip_unless_fn),
            ("expectedFailure".to_owned(), expected_failure_fn),
            ("main".to_owned(), main_fn),
            ("mock".to_owned(), mock_mod),
        ],
    )
}
