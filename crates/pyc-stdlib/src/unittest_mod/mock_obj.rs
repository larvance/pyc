//! `Mock`, `MagicMock`, `patch`, and `unittest.mock`.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_mock_obj(is_magic: bool, init_kw: &[(String, PyVal)]) -> PyVal {
    let mut state = MockState {
        is_magic,
        name: kw_get(init_kw, "name")
            .filter(|v| !v.is_none())
            .map(fmt::py_str),
        return_value: None,
        side_effect: None,
        side_effect_items: None,
        side_effect_pos: 0,
        calls: Vec::new(),
        children: HashMap::new(),
        custom_attrs: HashMap::new(),
    };
    if let Some(rv) = kw_get(init_kw, "return_value")
        && !is_default_sentinel(rv)
    {
        inc_ref(rv);
        state.return_value = Some(rv);
    }
    if let Some(se) = kw_get(init_kw, "side_effect")
        && !se.is_none()
        && !is_default_sentinel(se)
    {
        configure_side_effect(&mut state, se);
    }
    for (k, v) in init_kw {
        if !matches!(
            k.as_str(),
            "return_value" | "side_effect" | "name" | "spec" | "spec_set" | "wraps" | "unsafe"
        ) {
            inc_ref(*v);
            state.custom_attrs.insert(k.clone(), *v);
        }
    }

    let st = Arc::new(Mutex::new(state));
    let s_call = Arc::clone(&st);
    let s_ga = Arc::clone(&st);
    let s_sa = Arc::clone(&st);
    let s_reset = Arc::clone(&st);
    let s_ac = Arc::clone(&st);
    let s_aco = Arc::clone(&st);
    let s_acw = Arc::clone(&st);
    let s_acow = Arc::clone(&st);
    let s_aac = Arc::clone(&st);
    let s_ahc = Arc::clone(&st);
    let s_anc = Arc::clone(&st);
    let s_cfg = Arc::clone(&st);

    let mut attrs = vec![
        (
            "__call__".to_owned(),
            make_fn("Mock.__call__", move |args, kw| {
                enum Action {
                    Raise(PyVal),
                    Call(PyVal),
                    Return(PyVal),
                    LazyChild(bool),
                }
                let action = {
                    let Ok(mut g) = s_call.lock() else {
                        return PyVal::NONE;
                    };
                    for &a in args {
                        inc_ref(a);
                    }
                    for (_, v) in kw {
                        inc_ref(*v);
                    }
                    g.calls.push((args.to_vec(), kw.to_vec()));

                    if let Some(ref items) = g.side_effect_items {
                        if g.side_effect_pos < items.len() {
                            let item = items[g.side_effect_pos];
                            g.side_effect_pos += 1;
                            if is_exception_class_or_inst(item) {
                                Action::Raise(item)
                            } else {
                                Action::Return(item)
                            }
                        } else {
                            return raise_exc("StopIteration", "");
                        }
                    } else if let Some(se) = g.side_effect {
                        if is_exception_class_or_inst(se) {
                            Action::Raise(se)
                        } else if is_callable_val(se) {
                            Action::Call(se)
                        } else {
                            Action::Return(se)
                        }
                    } else if let Some(rv) = g.return_value {
                        Action::Return(rv)
                    } else {
                        Action::LazyChild(g.is_magic)
                    }
                };
                match action {
                    Action::Raise(e) => {
                        ops::raise_val(Some(e));
                        PyVal::NONE
                    }
                    Action::Call(f) => {
                        let r = ops::call_value(f, args, kw);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        if is_default_sentinel(r)
                            && let Ok(mut g) = s_call.lock()
                        {
                            if let Some(rv) = g.return_value {
                                return rv;
                            }
                            let child = make_mock_obj(g.is_magic, &[]);
                            inc_ref(child);
                            g.return_value = Some(child);
                            return child;
                        }
                        r
                    }
                    Action::Return(v) => v,
                    Action::LazyChild(magic) => {
                        let child = make_mock_obj(magic, &[]);
                        if let Ok(mut g) = s_call.lock() {
                            inc_ref(child);
                            g.return_value = Some(child);
                        }
                        child
                    }
                }
            }),
        ),
        (
            "assert_called".to_owned(),
            make_fn("Mock.assert_called", move |_, _| {
                let n = s_ac.lock().map(|g| g.calls.len()).unwrap_or(0);
                if n == 0 {
                    return raise_exc("AssertionError", "Expected mock to have been called.");
                }
                PyVal::NONE
            }),
        ),
        (
            "assert_called_once".to_owned(),
            make_fn("Mock.assert_called_once", move |_, _| {
                let n = s_aco.lock().map(|g| g.calls.len()).unwrap_or(0);
                if n != 1 {
                    return raise_exc(
                        "AssertionError",
                        format!("Expected mock to be called once. Called {n} times."),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            "assert_not_called".to_owned(),
            make_fn("Mock.assert_not_called", move |_, _| {
                let n = s_anc.lock().map(|g| g.calls.len()).unwrap_or(0);
                if n != 0 {
                    return raise_exc(
                        "AssertionError",
                        format!("Expected mock to not have been called. Called {n} times."),
                    );
                }
                PyVal::NONE
            }),
        ),
        (
            "assert_called_with".to_owned(),
            make_fn("Mock.assert_called_with", move |args, kw| {
                let last = s_acw.lock().ok().and_then(|g| g.calls.last().cloned());
                match last {
                    Some((la, lkw)) if call_tuple_eq(&la, &lkw, args, kw) => PyVal::NONE,
                    Some(_) => raise_exc("AssertionError", "expected call not found."),
                    None => raise_exc("AssertionError", "Expected mock to be called. Not called."),
                }
            }),
        ),
        (
            "assert_called_once_with".to_owned(),
            make_fn("Mock.assert_called_once_with", move |args, kw| {
                let calls = s_acow.lock().map(|g| g.calls.clone()).unwrap_or_default();
                if calls.len() != 1 {
                    return raise_exc(
                        "AssertionError",
                        format!(
                            "Expected mock to be called once. Called {} times.",
                            calls.len()
                        ),
                    );
                }
                if !call_tuple_eq(&calls[0].0, &calls[0].1, args, kw) {
                    return raise_exc("AssertionError", "expected call not found.");
                }
                PyVal::NONE
            }),
        ),
        (
            "assert_any_call".to_owned(),
            make_fn("Mock.assert_any_call", move |args, kw| {
                let calls = s_aac.lock().map(|g| g.calls.clone()).unwrap_or_default();
                if calls
                    .iter()
                    .any(|(ca, ckw)| call_tuple_eq(ca, ckw, args, kw))
                {
                    PyVal::NONE
                } else {
                    raise_exc("AssertionError", "expected call not found in call list.")
                }
            }),
        ),
        (
            "assert_has_calls".to_owned(),
            make_fn("Mock.assert_has_calls", move |args, kw| {
                let expected = args.first().copied().map(collect_seq).unwrap_or_default();
                let any_order = args
                    .get(1)
                    .copied()
                    .or_else(|| kw_get(kw, "any_order"))
                    .is_some_and(ops::py_truthy);
                let actual: Vec<PyVal> = s_ahc
                    .lock()
                    .map(|g| {
                        g.calls
                            .iter()
                            .map(|(a, k)| make_call_obj(String::new(), a.clone(), k.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                if any_order {
                    for exp in &expected {
                        if !actual.iter().any(|&act| ops::py_eq(act, *exp)) {
                            return raise_exc("AssertionError", "Calls not found.");
                        }
                    }
                    return PyVal::NONE;
                }
                if expected.is_empty() {
                    return PyVal::NONE;
                }
                let mut found = false;
                if actual.len() >= expected.len() {
                    for start in 0..=(actual.len() - expected.len()) {
                        if expected
                            .iter()
                            .enumerate()
                            .all(|(i, &e)| ops::py_eq(actual[start + i], e))
                        {
                            found = true;
                            break;
                        }
                    }
                }
                if found {
                    PyVal::NONE
                } else {
                    raise_exc("AssertionError", "Calls not found in order.")
                }
            }),
        ),
        (
            "reset_mock".to_owned(),
            make_fn("Mock.reset_mock", move |_, kw| {
                let reset_rv = kw_get(kw, "return_value").is_some_and(ops::py_truthy);
                let reset_se = kw_get(kw, "side_effect").is_some_and(ops::py_truthy);
                if let Ok(mut g) = s_reset.lock() {
                    for (a, k) in g.calls.drain(..) {
                        for v in a {
                            dec_ref(v);
                        }
                        for (_, v) in k {
                            dec_ref(v);
                        }
                    }
                    if reset_rv && let Some(rv) = g.return_value.take() {
                        dec_ref(rv);
                    }
                    if reset_se {
                        configure_side_effect(&mut g, PyVal::NONE);
                    }
                }
                PyVal::NONE
            }),
        ),
        (
            "configure_mock".to_owned(),
            make_fn("Mock.configure_mock", move |_, kw| {
                if let Ok(mut g) = s_cfg.lock() {
                    for (k, v) in kw {
                        if k == "return_value" {
                            if let Some(old) = g.return_value.take() {
                                dec_ref(old);
                            }
                            inc_ref(*v);
                            g.return_value = Some(*v);
                        } else if k == "side_effect" {
                            configure_side_effect(&mut g, *v);
                        } else {
                            inc_ref(*v);
                            if let Some(old) = g.custom_attrs.insert(k.clone(), *v) {
                                dec_ref(old);
                            }
                        }
                    }
                }
                PyVal::NONE
            }),
        ),
        (
            "__getattr__".to_owned(),
            make_fn("Mock.__getattr__", move |args, _| {
                let attr = args
                    .first()
                    .and_then(|&v| as_str_exact(v))
                    .unwrap_or_default();
                let (is_magic, cached) = {
                    let Ok(g) = s_ga.lock() else {
                        return raise_exc("AttributeError", attr);
                    };
                    match attr.as_str() {
                        "called" => return PyVal::from_bool(!g.calls.is_empty()),
                        "call_count" => return py_int_val(g.calls.len() as i64),
                        "call_args" => {
                            return match g.calls.last() {
                                Some((a, k)) => make_call_obj(String::new(), a.clone(), k.clone()),
                                None => PyVal::NONE,
                            };
                        }
                        "call_args_list" | "mock_calls" => {
                            let lst: Vec<PyVal> = g
                                .calls
                                .iter()
                                .map(|(a, k)| make_call_obj(String::new(), a.clone(), k.clone()))
                                .collect();
                            return py_list_val(lst);
                        }
                        "return_value" => {
                            if let Some(rv) = g.return_value {
                                return rv;
                            }
                            let magic = g.is_magic;
                            drop(g);
                            let child = make_mock_obj(magic, &[]);
                            if let Ok(mut g2) = s_ga.lock() {
                                inc_ref(child);
                                g2.return_value = Some(child);
                            }
                            return child;
                        }
                        "side_effect" => return g.side_effect.unwrap_or(PyVal::NONE),
                        "_mock_name" => {
                            return g
                                .name
                                .as_ref()
                                .map_or(PyVal::NONE, |n| py_str_val(n.clone()));
                        }
                        _ => {}
                    }
                    if let Some(&v) = g.custom_attrs.get(&attr) {
                        return v;
                    }
                    if let Some(&ch) = g.children.get(&attr) {
                        (g.is_magic, Some(ch))
                    } else {
                        (g.is_magic, None)
                    }
                };
                if let Some(ch) = cached {
                    return ch;
                }
                if attr.starts_with("__") && attr.ends_with("__") {
                    return raise_exc("AttributeError", attr);
                }
                let child = make_mock_obj(is_magic, &[]);
                if let Ok(mut g) = s_ga.lock() {
                    inc_ref(child);
                    g.children.insert(attr, child);
                }
                child
            }),
        ),
        (
            "__setattr__".to_owned(),
            make_fn("Mock.__setattr__", move |args, _| {
                let attr = args
                    .first()
                    .and_then(|&v| as_str_exact(v))
                    .unwrap_or_default();
                let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                if let Ok(mut g) = s_sa.lock() {
                    if attr == "return_value" {
                        if let Some(old) = g.return_value.take() {
                            dec_ref(old);
                        }
                        inc_ref(val);
                        g.return_value = Some(val);
                    } else if attr == "side_effect" {
                        configure_side_effect(&mut g, val);
                    } else {
                        inc_ref(val);
                        if let Some(old) = g.custom_attrs.insert(attr, val) {
                            dec_ref(old);
                        }
                    }
                }
                PyVal::NONE
            }),
        ),
    ];

    if is_magic {
        let s_len = Arc::clone(&st);
        let s_enter = Arc::clone(&st);
        let s_get = Arc::clone(&st);
        attrs.push((
            "__len__".to_owned(),
            make_fn("MagicMock.__len__", move |_, _| {
                if let Ok(g) = s_len.lock()
                    && let Some(&m) = g
                        .custom_attrs
                        .get("__len__")
                        .or_else(|| g.children.get("__len__"))
                {
                    let r = ops::call_value(m, &[], &[]);
                    if !ops::has_exc() {
                        return r;
                    }
                    ops::clear_exc();
                }
                py_int_val(0)
            }),
        ));
        attrs.push((
            "__iter__".to_owned(),
            make_fn("MagicMock.__iter__", |_, _| {
                ops::py_get_iter(py_list_val(Vec::new()))
            }),
        ));
        attrs.push((
            "__getitem__".to_owned(),
            make_fn("MagicMock.__getitem__", move |args, _| {
                if let Ok(g) = s_get.lock()
                    && let Some(&m) = g
                        .custom_attrs
                        .get("__getitem__")
                        .or_else(|| g.children.get("__getitem__"))
                {
                    return ops::call_value(m, args, &[]);
                }
                make_mock_obj(true, &[])
            }),
        ));
        attrs.push((
            "__enter__".to_owned(),
            make_fn("MagicMock.__enter__", move |_, _| {
                let child = {
                    let Ok(mut g) = s_enter.lock() else {
                        return make_mock_obj(true, &[]);
                    };
                    if let Some(&m) = g
                        .custom_attrs
                        .get("__enter__")
                        .or_else(|| g.children.get("__enter__"))
                    {
                        Some(m)
                    } else {
                        let c = make_mock_obj(true, &[]);
                        inc_ref(c);
                        g.children.insert("__enter__".to_owned(), c);
                        Some(c)
                    }
                };
                match child {
                    Some(m) => ops::call_value(m, &[], &[]),
                    None => make_mock_obj(true, &[]),
                }
            }),
        ));
        attrs.push((
            "__exit__".to_owned(),
            make_fn("MagicMock.__exit__", |_, _| PyVal::FALSE),
        ));
        attrs.push((
            "__bool__".to_owned(),
            make_fn("MagicMock.__bool__", |_, _| PyVal::TRUE),
        ));
    }

    make_native_obj(if is_magic { "MagicMock" } else { "Mock" }, attrs)
}

pub(super) enum PatchTarget {
    ModuleAttr { target_path: String },
    ObjAttr { owner: KeepVal, attr: String },
}

pub(super) type SavedPatchState = (KeepVal, String, Option<KeepVal>, bool);

pub(super) struct PatchConfig {
    pub(super) target: PatchTarget,
    pub(super) new_val: Option<PyVal>,
    pub(super) create: bool,
    pub(super) extra_kw: Vec<(String, PyVal)>,
    pub(super) saved: Mutex<Option<SavedPatchState>>,
}

impl Drop for PatchConfig {
    fn drop(&mut self) {
        if let Some(nv) = self.new_val.take() {
            dec_ref(nv);
        }
        for (_, v) in self.extra_kw.drain(..) {
            dec_ref(v);
        }
    }
}

pub(super) fn resolve_patch_owner(path: &str) -> Result<(PyVal, String, bool), String> {
    let Some((owner_path, attr)) = path.rsplit_once('.') else {
        return Err(format!(
            "Need a valid target to patch. You supplied: '{path}'"
        ));
    };
    if owner_path == "__main__" {
        return Ok((PyVal::NONE, attr.to_owned(), true));
    }
    // Try importing longest module prefix first, then walk remaining attributes.
    let parts: Vec<&str> = owner_path.split('.').collect();
    for split in (1..=parts.len()).rev() {
        let mod_name = parts[..split].join(".");
        let m = pyc_rt::hooks::import_module_full(&mod_name);
        if !ops::has_exc() {
            let mut cur = m;
            let mut ok = true;
            for &p in &parts[split..] {
                cur = ops::py_getattr(cur, p);
                if ops::has_exc() {
                    ops::clear_exc();
                    ok = false;
                    break;
                }
            }
            if ok {
                return Ok((cur, attr.to_owned(), false));
            }
        } else {
            ops::clear_exc();
        }
    }
    // Fallback: look up root name in `__main__` globals!
    let root = parts[0];
    if let Some(mut cur) = with_rt(|rt| rt.globals.get(root).copied()) {
        for &p in &parts[1..] {
            cur = ops::py_getattr(cur, p);
            if ops::has_exc() {
                ops::clear_exc();
                return Err(format!("could not resolve patch target '{path}'"));
            }
        }
        return Ok((cur, attr.to_owned(), false));
    }
    Err(format!("could not resolve patch target '{path}'"))
}

pub(super) fn patch_enter(cfg: &PatchConfig) -> Result<PyVal, String> {
    let (owner, attr, is_main_global) = match &cfg.target {
        PatchTarget::ModuleAttr { target_path } => resolve_patch_owner(target_path)?,
        PatchTarget::ObjAttr { owner, attr } => (owner.val(), attr.clone(), false),
    };
    let old = if is_main_global {
        with_rt(|rt| rt.globals.get(&attr).copied())
    } else {
        let v = ops::py_getattr(owner, &attr);
        if ops::has_exc() {
            ops::clear_exc();
            None
        } else {
            Some(v)
        }
    };
    if old.is_none() && !cfg.create {
        return Err(format!("target does not have the attribute '{attr}'"));
    }
    let old_keep = old.map(KeepVal::new);
    let replacement = match cfg.new_val {
        Some(v) => v,
        None => make_mock_obj(true, &cfg.extra_kw),
    };
    if is_main_global {
        pyc_rt::heap::with_rt_mut(|rt| {
            inc_ref(replacement);
            rt.globals.insert(attr.clone(), replacement);
        });
        pyc_rt::heap::bump_global_fn_epoch();
    } else {
        ops::py_setattr(owner, &attr, replacement);
        if ops::has_exc() {
            let msg = fmt::py_str(ops::get_exc());
            ops::clear_exc();
            return Err(msg);
        }
    }
    if let Ok(mut sg) = cfg.saved.lock() {
        *sg = Some((KeepVal::new(owner), attr, old_keep, is_main_global));
    }
    Ok(replacement)
}

pub(super) fn patch_exit(cfg: &PatchConfig) {
    let saved = cfg.saved.lock().ok().and_then(|mut g| g.take());
    let Some((owner, attr, old, is_main_global)) = saved else {
        return;
    };
    if is_main_global {
        pyc_rt::heap::with_rt_mut(|rt| {
            if let Some(ov) = old {
                inc_ref(ov.val());
                rt.globals.insert(attr, ov.val());
            } else {
                rt.globals.remove(&attr);
            }
        });
        pyc_rt::heap::bump_global_fn_epoch();
    } else if let Some(ov) = old {
        ops::py_setattr(owner.val(), &attr, ov.val());
        if ops::has_exc() {
            ops::clear_exc();
        }
    } else {
        ops::py_delattr(owner.val(), &attr);
        if ops::has_exc() {
            ops::clear_exc();
        }
    }
}

pub(super) fn make_patcher_obj(cfg: Arc<PatchConfig>) -> PyVal {
    let c_en = Arc::clone(&cfg);
    let c_ex = Arc::clone(&cfg);
    let c_st = Arc::clone(&cfg);
    let c_sp = Arc::clone(&cfg);
    let c_call = Arc::clone(&cfg);

    make_native_obj(
        "_patch",
        vec![
            (
                "__enter__".to_owned(),
                make_fn("_patch.__enter__", move |_, _| match patch_enter(&c_en) {
                    Ok(v) => v,
                    Err(e) => raise_exc("AttributeError", e),
                }),
            ),
            (
                "__exit__".to_owned(),
                make_fn("_patch.__exit__", move |_, _| {
                    patch_exit(&c_ex);
                    PyVal::FALSE
                }),
            ),
            (
                "start".to_owned(),
                make_fn("_patch.start", move |_, _| match patch_enter(&c_st) {
                    Ok(v) => v,
                    Err(e) => raise_exc("AttributeError", e),
                }),
            ),
            (
                "stop".to_owned(),
                make_fn("_patch.stop", move |_, _| {
                    patch_exit(&c_sp);
                    PyVal::NONE
                }),
            ),
            (
                "__call__".to_owned(),
                make_fn("_patch.__call__", move |args, _| {
                    let Some(&func) = args.first() else {
                        return raise_exc("TypeError", "patch decorator missing callable");
                    };
                    let cfg_c = Arc::clone(&c_call);
                    let pass_mock = cfg_c.new_val.is_none();
                    let func_keep = KeepVal::new(func);
                    let wrapper = make_fn("patched", move |wargs, wkw| {
                        let mock = match patch_enter(&cfg_c) {
                            Ok(v) => v,
                            Err(e) => return raise_exc("AttributeError", e),
                        };
                        let res = if pass_mock {
                            let mut full = wargs.to_vec();
                            full.push(mock);
                            ops::call_value(func_keep.val(), &full, wkw)
                        } else {
                            ops::call_value(func_keep.val(), wargs, wkw)
                        };
                        patch_exit(&cfg_c);
                        res
                    });
                    // Preserve `__name__` so TestLoader discovers `@patch(...) def test_foo(...)`!
                    let fname = ops::py_getattr(func, "__name__");
                    if !ops::has_exc() {
                        ops::py_setattr(wrapper, "__name__", fname);
                    } else {
                        ops::clear_exc();
                    }
                    wrapper
                }),
            ),
        ],
    )
}

pub(crate) fn build_unittest_mock_module() -> PyVal {
    let any_val = make_any_sentinel();
    let default_val = make_native_obj_with("sentinel.DEFAULT", Vec::new(), DefaultSentinel);

    let call_fn = make_fn("call", |args, kw| {
        make_call_obj(String::new(), args.to_vec(), kw.to_vec())
    });

    let mock_ctor = make_fn("Mock", |args, kw| {
        let mut all_kw = kw.to_vec();
        if let Some(&spec) = args.first() {
            all_kw.push(("spec".to_owned(), spec));
        }
        make_mock_obj(false, &all_kw)
    });
    let magic_mock_ctor = make_fn("MagicMock", |args, kw| {
        let mut all_kw = kw.to_vec();
        if let Some(&spec) = args.first() {
            all_kw.push(("spec".to_owned(), spec));
        }
        make_mock_obj(true, &all_kw)
    });

    let patch_call = make_fn("patch", |args, kw| {
        let Some(target) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "target"))
            .and_then(as_str_exact)
        else {
            return raise_exc("TypeError", "patch() requires target str");
        };
        let new_val = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "new"))
            .filter(|v| !is_default_sentinel(*v));
        if let Some(nv) = new_val {
            inc_ref(nv);
        }
        let create = kw_get(kw, "create").is_some_and(ops::py_truthy);
        let extra_kw: Vec<(String, PyVal)> = kw
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "target" | "new" | "create"))
            .map(|(k, v)| {
                inc_ref(*v);
                (k.clone(), *v)
            })
            .collect();
        make_patcher_obj(Arc::new(PatchConfig {
            target: PatchTarget::ModuleAttr {
                target_path: target,
            },
            new_val,
            create,
            extra_kw,
            saved: Mutex::new(None),
        }))
    });

    let patch_object = make_fn("patch.object", |args, kw| {
        let Some(&owner) = args.first() else {
            return raise_exc("TypeError", "patch.object() missing target");
        };
        let Some(attr) = args.get(1).and_then(|&v| as_str_exact(v)) else {
            return raise_exc("TypeError", "patch.object() missing attribute name");
        };
        let new_val = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "new"))
            .filter(|v| !is_default_sentinel(*v));
        if let Some(nv) = new_val {
            inc_ref(nv);
        }
        let create = kw_get(kw, "create").is_some_and(ops::py_truthy);
        let extra_kw: Vec<(String, PyVal)> = kw
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "target" | "attribute" | "new" | "create"))
            .map(|(k, v)| {
                inc_ref(*v);
                (k.clone(), *v)
            })
            .collect();
        make_patcher_obj(Arc::new(PatchConfig {
            target: PatchTarget::ObjAttr {
                owner: KeepVal::new(owner),
                attr,
            },
            new_val,
            create,
            extra_kw,
            saved: Mutex::new(None),
        }))
    });

    let patch_dict = make_fn("patch.dict", |args, kw| {
        let target_d = KeepVal::new(args.first().copied().unwrap_or(PyVal::NONE));
        let values = KeepVal::new(args.get(1).copied().unwrap_or(PyVal::NONE));
        let clear = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "clear"))
            .is_some_and(ops::py_truthy);
        let extra: Vec<(String, KeepVal)> = kw
            .iter()
            .filter(|(k, _)| k != "clear" && k != "values" && k != "in_dict")
            .map(|(k, v)| (k.clone(), KeepVal::new(*v)))
            .collect();
        type SavedDictPairs = Arc<Mutex<Option<Vec<(KeepVal, KeepVal)>>>>;
        let saved: SavedDictPairs = Arc::new(Mutex::new(None));
        let sv_en = Arc::clone(&saved);
        let sv_ex = Arc::clone(&saved);
        let td_en = target_d.clone();
        let td_ex = target_d;
        make_native_obj(
            "_patch_dict",
            vec![
                (
                    "__enter__".to_owned(),
                    make_fn("__enter__", move |_, _| {
                        let td = td_en.val();
                        let orig: Vec<(KeepVal, KeepVal)> = td
                            .as_obj()
                            .and_then(|id| {
                                pyc_rt::arena::with_obj(id, |o| match o {
                                    PyObject::Dict(d) => Some(
                                        d.iter_pairs()
                                            .map(|(k, v)| (KeepVal::new(k), KeepVal::new(v)))
                                            .collect::<Vec<_>>(),
                                    ),
                                    _ => None,
                                })
                                .flatten()
                            })
                            .unwrap_or_default();
                        if let Ok(mut g) = sv_en.lock() {
                            *g = Some(orig);
                        }
                        if clear {
                            let clr = ops::py_getattr(td, "clear");
                            if !ops::has_exc() {
                                let _ = ops::call_value(clr, &[], &[]);
                            } else {
                                ops::clear_exc();
                            }
                        }
                        if !values.val().is_none() {
                            let upd = ops::py_getattr(td, "update");
                            if !ops::has_exc() {
                                let _ = ops::call_value(upd, &[values.val()], &[]);
                            } else {
                                ops::clear_exc();
                            }
                        }
                        for (k, v) in &extra {
                            ops::py_setitem(td, py_str_val(k.clone()), v.val());
                        }
                        td
                    }),
                ),
                (
                    "__exit__".to_owned(),
                    make_fn("__exit__", move |_, _| {
                        let td = td_ex.val();
                        if let Some(orig) = sv_ex.lock().ok().and_then(|mut g| g.take()) {
                            let clr = ops::py_getattr(td, "clear");
                            if !ops::has_exc() {
                                let _ = ops::call_value(clr, &[], &[]);
                            } else {
                                ops::clear_exc();
                            }
                            for (k, v) in orig {
                                ops::py_setitem(td, k.val(), v.val());
                            }
                        }
                        PyVal::FALSE
                    }),
                ),
            ],
        )
    });

    let patch_obj = make_native_obj(
        "_patch_ns",
        vec![
            ("__call__".to_owned(), patch_call),
            ("object".to_owned(), patch_object),
            ("dict".to_owned(), patch_dict),
        ],
    );

    make_module(
        "unittest.mock",
        vec![
            ("Mock".to_owned(), mock_ctor),
            ("MagicMock".to_owned(), magic_mock_ctor),
            ("patch".to_owned(), patch_obj),
            ("call".to_owned(), call_fn),
            ("ANY".to_owned(), any_val),
            ("DEFAULT".to_owned(), default_val),
        ],
    )
}

// =========================================================================
// unittest Core (`TestCase`, `TestSuite`, `TestResult`, `TestLoader`, `TextTestRunner`, `main`)
// =========================================================================
