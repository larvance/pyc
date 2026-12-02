//! `TestResult`, `TestSuite`, test discovery, and runner.

#[allow(unused_imports)]
use super::*;

pub(super) struct TestResultState {
    pub(super) tests_run: i64,
    pub(super) failures: Vec<(String, String)>,
    pub(super) errors: Vec<(String, String)>,
    pub(super) skipped: Vec<(String, String)>,
    pub(super) expected_failures: Vec<(String, String)>,
    pub(super) unexpected_successes: Vec<String>,
    pub(super) failfast: bool,
}

pub(super) fn wrap_test_result(st: Arc<Mutex<TestResultState>>) -> PyVal {
    let s_ok = Arc::clone(&st);
    let s_ga = Arc::clone(&st);
    make_native_obj_with(
        "TestResult",
        vec![
            (
                "wasSuccessful".to_owned(),
                make_fn("TestResult.wasSuccessful", move |_, _| {
                    PyVal::from_bool(s_ok.lock().is_ok_and(|g| {
                        g.failures.is_empty()
                            && g.errors.is_empty()
                            && g.unexpected_successes.is_empty()
                    }))
                }),
            ),
            (
                "__getattr__".to_owned(),
                make_fn("TestResult.__getattr__", move |args, _| {
                    let attr = args
                        .first()
                        .and_then(|&v| as_str_exact(v))
                        .unwrap_or_default();
                    let Ok(g) = s_ga.lock() else {
                        return raise_exc("AttributeError", attr);
                    };
                    let pair_list = |xs: &[(String, String)]| {
                        py_list_val(
                            xs.iter()
                                .map(|(a, b)| {
                                    py_tuple_val(vec![py_str_val(a.clone()), py_str_val(b.clone())])
                                })
                                .collect(),
                        )
                    };
                    match attr.as_str() {
                        "testsRun" => py_int_val(g.tests_run),
                        "failures" => pair_list(&g.failures),
                        "errors" => pair_list(&g.errors),
                        "skipped" => pair_list(&g.skipped),
                        "expectedFailures" => pair_list(&g.expected_failures),
                        "unexpectedSuccesses" => py_list_val(
                            g.unexpected_successes
                                .iter()
                                .map(|s| py_str_val(s.clone()))
                                .collect(),
                        ),
                        _ => raise_exc("AttributeError", attr),
                    }
                }),
            ),
        ],
        st,
    )
}

#[derive(Clone)]
pub(super) enum SuiteItem {
    Case { cls: PyVal, method: String },
    SubSuite(Arc<Mutex<Vec<SuiteItem>>>),
}

pub(super) fn count_suite_items(items: &[SuiteItem]) -> usize {
    let mut n = 0;
    for it in items {
        match it {
            SuiteItem::Case { .. } => n += 1,
            SuiteItem::SubSuite(sub) => {
                if let Ok(g) = sub.lock() {
                    n += count_suite_items(&g);
                }
            }
        }
    }
    n
}

pub(super) fn flatten_suite_items(items: &[SuiteItem], out: &mut Vec<(PyVal, String)>) {
    for it in items {
        match it {
            SuiteItem::Case { cls, method } => out.push((*cls, method.clone())),
            SuiteItem::SubSuite(sub) => {
                if let Ok(g) = sub.lock() {
                    flatten_suite_items(&g, out);
                }
            }
        }
    }
}

pub(super) fn run_flattened_tests(tests: &[(PyVal, String)], result: &Arc<Mutex<TestResultState>>) {
    // Group consecutive tests by TestCase class so setUpClass / tearDownClass run once per class!
    let mut idx = 0;
    while idx < tests.len() {
        let cls = tests[idx].0;
        let mut end = idx + 1;
        while end < tests.len() && tests[end].0 == cls {
            end += 1;
        }
        let cls_name = cls
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::Class(c) => Some(c.name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "TestCase".to_owned());

        // Check class-level skip
        let cls_skip = ops::py_getattr(cls, "__unittest_skip__");
        let cls_skipped = if ops::has_exc() {
            ops::clear_exc();
            false
        } else {
            ops::py_truthy(cls_skip)
        };
        if cls_skipped {
            let why_v = ops::py_getattr(cls, "__unittest_skip_why__");
            let why = if ops::has_exc() {
                ops::clear_exc();
                String::new()
            } else {
                fmt::py_str(why_v)
            };
            if let Ok(mut g) = result.lock() {
                for (_, m) in &tests[idx..end] {
                    g.tests_run += 1;
                    g.skipped.push((format!("{cls_name}.{m}"), why.clone()));
                }
            }
            idx = end;
            continue;
        }

        // Run setUpClass if defined
        let suc = ops::py_getattr(cls, "setUpClass");
        let mut setup_cls_ok = true;
        if !ops::has_exc() {
            let _ = ops::call_value(suc, &[], &[]);
            if ops::has_exc() {
                let exc = take_pending_exc();
                let msg = fmt::py_str(exc);
                dec_ref(exc);
                if let Ok(mut g) = result.lock() {
                    g.errors.push((format!("setUpClass ({cls_name})"), msg));
                }
                setup_cls_ok = false;
            }
        } else {
            ops::clear_exc();
        }

        if setup_cls_ok {
            for (_, mname) in &tests[idx..end] {
                let failfast_hit = result
                    .lock()
                    .is_ok_and(|g| g.failfast && (!g.failures.is_empty() || !g.errors.is_empty()));
                if failfast_hit {
                    break;
                }
                run_single_test(cls, &cls_name, mname, result);
            }
            let tdc = ops::py_getattr(cls, "tearDownClass");
            if !ops::has_exc() {
                let _ = ops::call_value(tdc, &[], &[]);
                if ops::has_exc() {
                    let exc = take_pending_exc();
                    let msg = fmt::py_str(exc);
                    dec_ref(exc);
                    if let Ok(mut g) = result.lock() {
                        g.errors.push((format!("tearDownClass ({cls_name})"), msg));
                    }
                }
            } else {
                ops::clear_exc();
            }
        }
        idx = end;
    }
}

pub(super) fn run_single_test(
    cls: PyVal,
    cls_name: &str,
    method_name: &str,
    result: &Arc<Mutex<TestResultState>>,
) {
    let full_id = format!("{cls_name}.{method_name}");
    if let Ok(mut g) = result.lock() {
        g.tests_run += 1;
    }
    let inst = ops::call_value(cls, &[py_str_val(method_name)], &[]);
    let inst = if ops::has_exc() {
        ops::clear_exc();
        let i2 = ops::call_value(cls, &[], &[]);
        if ops::has_exc() {
            let exc = take_pending_exc();
            let msg = fmt::py_str(exc);
            dec_ref(exc);
            if let Ok(mut g) = result.lock() {
                g.errors.push((full_id, msg));
            }
            return;
        }
        i2
    } else {
        inst
    };

    let m = ops::py_getattr(inst, method_name);
    if ops::has_exc() {
        let exc = take_pending_exc();
        let msg = fmt::py_str(exc);
        dec_ref(exc);
        if let Ok(mut g) = result.lock() {
            g.errors.push((full_id, msg));
        }
        return;
    }

    // Check method-level @skip / @skipIf / @skipUnless / @expectedFailure
    let raw_m = pyc_rt::heap::class_lookup_arena(cls, method_name).unwrap_or(m);
    let skip_flag = ops::py_getattr(raw_m, "__unittest_skip__");
    let is_skipped = if ops::has_exc() {
        ops::clear_exc();
        false
    } else {
        ops::py_truthy(skip_flag)
    };
    if is_skipped {
        let why_v = ops::py_getattr(raw_m, "__unittest_skip_why__");
        let why = if ops::has_exc() {
            ops::clear_exc();
            String::new()
        } else {
            fmt::py_str(why_v)
        };
        if let Ok(mut g) = result.lock() {
            g.skipped.push((full_id, why));
        }
        return;
    }
    let exp_fail_v = ops::py_getattr(raw_m, "__unittest_expecting_failure__");
    let expecting_failure = if ops::has_exc() {
        ops::clear_exc();
        false
    } else {
        ops::py_truthy(exp_fail_v)
    };

    // setUp()
    let su = ops::py_getattr(inst, "setUp");
    let mut setup_ok = true;
    if !ops::has_exc() {
        let _ = ops::call_value(su, &[], &[]);
        if ops::has_exc() {
            let exc = take_pending_exc();
            let (ename, emsg) = exc_type_and_msg(exc);
            dec_ref(exc);
            if let Ok(mut g) = result.lock() {
                if ename == "SkipTest" {
                    g.skipped.push((full_id.clone(), emsg));
                } else {
                    g.errors.push((full_id.clone(), format!("{ename}: {emsg}")));
                }
            }
            setup_ok = false;
        }
    } else {
        ops::clear_exc();
    }

    if setup_ok {
        let _ = ops::call_value(m, &[], &[]);
        if ops::has_exc() {
            let exc = take_pending_exc();
            let (ename, emsg) = exc_type_and_msg(exc);
            dec_ref(exc);
            if let Ok(mut g) = result.lock() {
                if ename == "SkipTest" {
                    g.skipped.push((full_id.clone(), emsg));
                } else if expecting_failure {
                    g.expected_failures
                        .push((full_id.clone(), format!("{ename}: {emsg}")));
                } else if ename == "AssertionError" {
                    g.failures.push((full_id.clone(), emsg));
                } else {
                    g.errors.push((full_id.clone(), format!("{ename}: {emsg}")));
                }
            }
        } else if expecting_failure && let Ok(mut g) = result.lock() {
            g.unexpected_successes.push(full_id.clone());
        }

        // tearDown()
        let td = ops::py_getattr(inst, "tearDown");
        if !ops::has_exc() {
            let _ = ops::call_value(td, &[], &[]);
            if ops::has_exc() {
                let exc = take_pending_exc();
                let (ename, emsg) = exc_type_and_msg(exc);
                dec_ref(exc);
                if let Ok(mut g) = result.lock() {
                    g.errors.push((full_id.clone(), format!("{ename}: {emsg}")));
                }
            }
        } else {
            ops::clear_exc();
        }
    }

    // doCleanups()
    let dc = ops::py_getattr(inst, "doCleanups");
    if !ops::has_exc() {
        let _ = ops::call_value(dc, &[], &[]);
        if ops::has_exc() {
            ops::clear_exc();
        }
    } else {
        ops::clear_exc();
    }
}

pub(super) fn exc_type_and_msg(exc: PyVal) -> (String, String) {
    let ename = exc
        .as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Exception(e) => Some(e.type_name.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| "Exception".to_owned());
    (ename, fmt::py_str(exc))
}

pub(super) fn wrap_test_suite(items: Arc<Mutex<Vec<SuiteItem>>>) -> PyVal {
    let it_add = Arc::clone(&items);
    let it_adds = Arc::clone(&items);
    let it_cnt = Arc::clone(&items);
    let it_run = Arc::clone(&items);
    let it_iter = Arc::clone(&items);

    make_native_obj_with(
        "TestSuite",
        vec![
            (
                "addTest".to_owned(),
                make_fn("TestSuite.addTest", move |args, _| {
                    let Some(&t) = args.first() else {
                        return PyVal::NONE;
                    };
                    if let Some(sub) = extract_payload::<Arc<Mutex<Vec<SuiteItem>>>>(t) {
                        if let Ok(mut g) = it_add.lock() {
                            g.push(SuiteItem::SubSuite((*sub).clone()));
                        }
                    } else if let Some(cid) = t.as_obj() {
                        let case_pair = pyc_rt::arena::with_obj(cid, |o| match o {
                            PyObject::Instance(i) => Some(i.class),
                            _ => None,
                        })
                        .flatten();
                        if let Some(cls) = case_pair {
                            let m_v = ops::py_getattr(t, "_testMethodName");
                            let m = if ops::has_exc() {
                                ops::clear_exc();
                                "runTest".to_owned()
                            } else {
                                fmt::py_str(m_v)
                            };
                            if let Ok(mut g) = it_add.lock() {
                                g.push(SuiteItem::Case { cls, method: m });
                            }
                        }
                    }
                    PyVal::NONE
                }),
            ),
            (
                "addTests".to_owned(),
                make_fn("TestSuite.addTests", move |args, _| {
                    if let Some(&seq) = args.first() {
                        for t in collect_seq(seq) {
                            if let Some(sub) = extract_payload::<Arc<Mutex<Vec<SuiteItem>>>>(t) {
                                if let Ok(mut g) = it_adds.lock() {
                                    g.push(SuiteItem::SubSuite((*sub).clone()));
                                }
                            } else if let Some(cid) = t.as_obj() {
                                let case_pair = pyc_rt::arena::with_obj(cid, |o| match o {
                                    PyObject::Instance(i) => Some(i.class),
                                    _ => None,
                                })
                                .flatten();
                                if let Some(cls) = case_pair {
                                    let m_v = ops::py_getattr(t, "_testMethodName");
                                    let m = if ops::has_exc() {
                                        ops::clear_exc();
                                        "runTest".to_owned()
                                    } else {
                                        fmt::py_str(m_v)
                                    };
                                    if let Ok(mut g) = it_adds.lock() {
                                        g.push(SuiteItem::Case { cls, method: m });
                                    }
                                }
                            }
                        }
                    }
                    PyVal::NONE
                }),
            ),
            (
                "countTestCases".to_owned(),
                make_fn("TestSuite.countTestCases", move |_, _| {
                    let n = it_cnt.lock().map(|g| count_suite_items(&g)).unwrap_or(0);
                    py_int_val(n as i64)
                }),
            ),
            (
                "run".to_owned(),
                make_fn("TestSuite.run", move |args, _| {
                    let res_val = args.first().copied().unwrap_or_else(|| {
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
                    let Some(st) = extract_payload::<Arc<Mutex<TestResultState>>>(res_val) else {
                        return res_val;
                    };
                    let mut flat = Vec::new();
                    if let Ok(g) = it_run.lock() {
                        flatten_suite_items(&g, &mut flat);
                    }
                    run_flattened_tests(&flat, &st);
                    res_val
                }),
            ),
            (
                "__iter__".to_owned(),
                make_fn("TestSuite.__iter__", move |_, _| {
                    let mut flat = Vec::new();
                    if let Ok(g) = it_iter.lock() {
                        flatten_suite_items(&g, &mut flat);
                    }
                    let items: Vec<PyVal> = flat
                        .into_iter()
                        .map(|(cls, m)| {
                            let inst = pyc_rt::object_model::object_new(cls);
                            ops::py_setattr(inst, "_testMethodName", py_str_val(m));
                            inst
                        })
                        .collect();
                    ops::py_get_iter(py_list_val(items))
                }),
            ),
        ],
        items,
    )
}

pub(super) fn collect_test_methods_for_class(cls: PyVal) -> Vec<SuiteItem> {
    let mut names = Vec::new();
    let mro = with_rt(|rt| rt.class_mro(cls));
    for c in mro {
        if let Some(cid) = c.as_obj() {
            let keys: Vec<String> = pyc_rt::arena::with_obj(cid, |o| match o {
                PyObject::Class(pc) => pc.attrs.iter().map(|(k, _)| k.clone()).collect(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
            for k in keys {
                if k.starts_with("test") && !names.contains(&k) {
                    names.push(k);
                }
            }
        }
    }
    names.sort();
    names
        .into_iter()
        .map(|method| SuiteItem::Case { cls, method })
        .collect()
}

pub(super) fn collect_testcases_from_pairs(
    pairs: Vec<(String, PyVal)>,
    tc_cls: PyVal,
) -> Vec<SuiteItem> {
    let mut classes: Vec<(String, PyVal)> = Vec::new();
    for (name, val) in pairs {
        if val == tc_cls {
            continue;
        }
        let is_tc_sub = val.as_obj().is_some_and(|id| {
            pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::Class(_))).unwrap_or(false)
                && pyc_rt::heap::is_subclass_arena(val, tc_cls)
        });
        if is_tc_sub {
            classes.push((name, val));
        }
    }
    classes.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Vec::new();
    for (_, cls) in classes {
        let items = collect_test_methods_for_class(cls);
        if !items.is_empty() {
            out.push(SuiteItem::SubSuite(Arc::new(Mutex::new(items))));
        }
    }
    out
}

pub(super) fn discover_dir_recursive(
    dir: &Path,
    pattern: &str,
    tc_cls: PyVal,
    out: &mut Vec<SuiteItem>,
) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<std::path::PathBuf> =
        rd.filter_map(Result::ok).map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !fname.starts_with('.') && fname != "__pycache__" {
                discover_dir_recursive(&path, pattern, tc_cls, out);
            }
        } else if path.is_file() {
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname.ends_with(".py")
                && fnmatch_simple(pattern, fname)
                && let Ok(src) = std::fs::read_to_string(&path)
            {
                let mod_name = fname.trim_end_matches(".py").to_owned();
                let ns = py_dict_val(vec![
                    (py_str_val("__name__"), py_str_val(mod_name)),
                    (
                        py_str_val("__file__"),
                        py_str_val(path.to_string_lossy().into_owned()),
                    ),
                ]);
                let _ = pyc_rt::hooks::call_eval_hook(&src, pyc_rt::hooks::EvalMode::Exec, ns, ns);
                if ops::has_exc() {
                    ops::clear_exc();
                    continue;
                }
                let pairs: Vec<(String, PyVal)> = ns
                    .as_obj()
                    .and_then(|id| {
                        pyc_rt::arena::with_obj(id, |o| match o {
                            PyObject::Dict(d) => Some(
                                d.iter_pairs()
                                    .map(|(k, v)| (fmt::py_str(k), v))
                                    .collect::<Vec<_>>(),
                            ),
                            _ => None,
                        })
                        .flatten()
                    })
                    .unwrap_or_default();
                let found = collect_testcases_from_pairs(pairs, tc_cls);
                out.extend(found);
            }
        }
    }
}
