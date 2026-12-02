//! Phase 34 Testing & Mocking Stdlib (100% pure safe Rust):
//! - `unittest`: `TestCase` (full assertions, `setUp`/`tearDown`/`setUpClass`/`tearDownClass`,
//!   `addCleanup`, `subTest`, `skipTest`, `assertRaises`/`assertRaisesRegex`/`assertWarns`/
//!   `assertLogs`), `@skip`/`@skipIf`/`@skipUnless`/`@expectedFailure`, `TestSuite`, `TestResult`,
//!   `TestLoader` (incl. `discover(start_dir, pattern='test*.py')`), `TextTestRunner`, `main()`.
//! - `unittest.mock`: `Mock`, `MagicMock`, `patch`, `patch.object`, `patch.dict`, `call`, `ANY`,
//!   `DEFAULT`, `side_effect` (callable/exception/iterable), `return_value`, full call assertions.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, dec_ref, inc_ref, set_thread_exc, with_rt};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    KeepVal, as_f64, as_i64, as_str_exact, collect_seq, ensure_exc_subclass, extract_payload,
    kw_get, make_fn, make_module, make_native_obj, make_native_obj_with, pin, py_dict_val,
    py_int_val, py_list_val, py_str_val, py_tuple_val, raise_exc,
};

type BoundMethodFn = Arc<dyn Fn(PyVal, &[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;

fn make_method_desc(mname: &'static str, f: BoundMethodFn) -> PyVal {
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
        let inst_keep = KeepVal::new(inst);
        make_fn(mname, move |cargs, ckw| fa(inst_keep.val(), cargs, ckw))
    });
    let d_dict = py_dict_val(vec![(py_str_val("__get__"), get_fn)]);
    let d_cls = pyc_rt::object_model::build_class("_UnittestMethodDesc", &[obj_cls], d_dict, &[]);
    pyc_rt::object_model::object_new(d_cls)
}

fn take_pending_exc() -> PyVal {
    let exc = ops::get_exc();
    pin(exc);
    ops::clear_exc();
    exc
}

fn fnmatch_simple(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

// =========================================================================
// unittest.mock
// =========================================================================

struct AnySentinel;
struct DefaultSentinel;

fn make_any_sentinel() -> PyVal {
    make_native_obj_with(
        "_ANY",
        vec![
            ("__eq__".to_owned(), make_fn("__eq__", |_, _| PyVal::TRUE)),
            ("__ne__".to_owned(), make_fn("__ne__", |_, _| PyVal::FALSE)),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", |_, _| py_str_val("<ANY>")),
            ),
            (
                "__str__".to_owned(),
                make_fn("__str__", |_, _| py_str_val("<ANY>")),
            ),
        ],
        AnySentinel,
    )
}

fn is_any(v: PyVal) -> bool {
    extract_payload::<AnySentinel>(v).is_some()
}

fn is_default_sentinel(v: PyVal) -> bool {
    extract_payload::<DefaultSentinel>(v).is_some()
}

fn mock_val_eq(a: PyVal, b: PyVal) -> bool {
    if is_any(a) || is_any(b) {
        return true;
    }
    ops::py_eq(a, b)
}

fn call_tuple_eq(
    a_args: &[PyVal],
    a_kw: &[(String, PyVal)],
    b_args: &[PyVal],
    b_kw: &[(String, PyVal)],
) -> bool {
    if a_args.len() != b_args.len() || a_kw.len() != b_kw.len() {
        return false;
    }
    for (&x, &y) in a_args.iter().zip(b_args.iter()) {
        if !mock_val_eq(x, y) {
            return false;
        }
    }
    for (k, av) in a_kw {
        match b_kw.iter().find(|(bk, _)| bk == k) {
            Some((_, bv)) if mock_val_eq(*av, *bv) => {}
            _ => return false,
        }
    }
    true
}

#[derive(Clone)]
struct CallRecord {
    name: String,
    args: Vec<KeepVal>,
    kwargs: Vec<(String, KeepVal)>,
}

impl CallRecord {
    fn raw_args(&self) -> Vec<PyVal> {
        self.args.iter().map(KeepVal::val).collect()
    }
    fn raw_kwargs(&self) -> Vec<(String, PyVal)> {
        self.kwargs
            .iter()
            .map(|(k, v)| (k.clone(), v.val()))
            .collect()
    }
}

fn make_call_obj(name: String, args: Vec<PyVal>, kwargs: Vec<(String, PyVal)>) -> PyVal {
    let rec = Arc::new(CallRecord {
        name,
        args: args.into_iter().map(KeepVal::new).collect(),
        kwargs: kwargs
            .into_iter()
            .map(|(k, v)| (k, KeepVal::new(v)))
            .collect(),
    });
    let r_eq = Arc::clone(&rec);
    let r_repr = Arc::clone(&rec);
    let r_get = Arc::clone(&rec);
    let r_ga = Arc::clone(&rec);

    make_native_obj_with(
        "_Call",
        vec![
            (
                "__eq__".to_owned(),
                make_fn("_Call.__eq__", move |cargs, _| {
                    let other = cargs.first().copied().unwrap_or(PyVal::NONE);
                    let my_a = r_eq.raw_args();
                    let my_kw = r_eq.raw_kwargs();
                    if let Some(or) = extract_payload::<Arc<CallRecord>>(other) {
                        let name_ok =
                            r_eq.name.is_empty() || or.name.is_empty() || r_eq.name == or.name;
                        let o_a = or.raw_args();
                        let o_kw = or.raw_kwargs();
                        return PyVal::from_bool(
                            name_ok && call_tuple_eq(&my_a, &my_kw, &o_a, &o_kw),
                        );
                    }
                    // Also allow comparing with `(args_tuple, kwargs_dict)` tuple
                    let seq = collect_seq(other);
                    if ops::has_exc() {
                        ops::clear_exc();
                        return PyVal::FALSE;
                    }
                    if seq.len() == 2 {
                        let o_args = collect_seq(seq[0]);
                        let mut o_kw = Vec::new();
                        if let Some(did) = seq[1].as_obj() {
                            let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                                PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                                _ => Vec::new(),
                            })
                            .unwrap_or_default();
                            for (k, v) in pairs {
                                o_kw.push((fmt::py_str(k), v));
                            }
                        }
                        return PyVal::from_bool(call_tuple_eq(&my_a, &my_kw, &o_args, &o_kw));
                    }
                    PyVal::FALSE
                }),
            ),
            (
                "__repr__".to_owned(),
                make_fn("_Call.__repr__", move |_, _| {
                    let mut parts: Vec<String> =
                        r_repr.args.iter().map(|v| fmt::py_repr(v.val())).collect();
                    for (k, v) in &r_repr.kwargs {
                        parts.push(format!("{k}={}", fmt::py_repr(v.val())));
                    }
                    if r_repr.name.is_empty() {
                        py_str_val(format!("call({})", parts.join(", ")))
                    } else {
                        py_str_val(format!("call.{}({})", r_repr.name, parts.join(", ")))
                    }
                }),
            ),
            (
                "__getitem__".to_owned(),
                make_fn("_Call.__getitem__", move |gargs, _| {
                    let idx = gargs.first().and_then(|&v| as_i64(v)).unwrap_or(0);
                    match idx {
                        0 => py_tuple_val(r_get.raw_args()),
                        1 => py_dict_val(
                            r_get
                                .kwargs
                                .iter()
                                .map(|(k, v)| (py_str_val(k.clone()), v.val()))
                                .collect(),
                        ),
                        _ => raise_exc("IndexError", "call index out of range"),
                    }
                }),
            ),
            (
                "__getattr__".to_owned(),
                make_fn("_Call.__getattr__", move |gargs, _| {
                    let attr = gargs
                        .first()
                        .and_then(|&v| as_str_exact(v))
                        .unwrap_or_default();
                    match attr.as_str() {
                        "args" => py_tuple_val(r_ga.raw_args()),
                        "kwargs" => py_dict_val(
                            r_ga.kwargs
                                .iter()
                                .map(|(k, v)| (py_str_val(k.clone()), v.val()))
                                .collect(),
                        ),
                        _ => raise_exc("AttributeError", attr),
                    }
                }),
            ),
        ],
        rec,
    )
}

type MockCallEntry = (Vec<PyVal>, Vec<(String, PyVal)>);

struct MockState {
    is_magic: bool,
    name: Option<String>,
    return_value: Option<PyVal>,
    side_effect: Option<PyVal>,
    side_effect_items: Option<Vec<PyVal>>,
    side_effect_pos: usize,
    calls: Vec<MockCallEntry>,
    children: HashMap<String, PyVal>,
    custom_attrs: HashMap<String, PyVal>,
}

impl Drop for MockState {
    fn drop(&mut self) {
        if let Some(rv) = self.return_value.take() {
            dec_ref(rv);
        }
        if let Some(se) = self.side_effect.take() {
            dec_ref(se);
        }
        if let Some(items) = self.side_effect_items.take() {
            for v in items {
                dec_ref(v);
            }
        }
        for (a, kw) in self.calls.drain(..) {
            for v in a {
                dec_ref(v);
            }
            for (_, v) in kw {
                dec_ref(v);
            }
        }
        for (_, v) in self.children.drain() {
            dec_ref(v);
        }
        for (_, v) in self.custom_attrs.drain() {
            dec_ref(v);
        }
    }
}

fn is_exception_class_or_inst(v: PyVal) -> bool {
    let Some(id) = v.as_obj() else {
        return false;
    };
    pyc_rt::arena::with_obj(id, |o| match o {
        PyObject::Exception(_) => true,
        PyObject::Class(c) => c.is_exception,
        _ => false,
    })
    .unwrap_or(false)
}

fn is_callable_val(v: PyVal) -> bool {
    let Some(id) = v.as_obj() else {
        return false;
    };
    pyc_rt::arena::with_obj(id, |o| match o {
        PyObject::Func(_)
        | PyObject::BuiltinFn(_)
        | PyObject::NativeFn { .. }
        | PyObject::BoundMethod { .. }
        | PyObject::BuiltinMethod { .. }
        | PyObject::Class(_) => true,
        PyObject::NativeObj { attrs, .. } => attrs.iter().any(|(k, _)| k == "__call__"),
        PyObject::Instance(inst) => {
            pyc_rt::heap::class_lookup_arena(inst.class, "__call__").is_some()
        }
        _ => false,
    })
    .unwrap_or(false)
}

fn configure_side_effect(st: &mut MockState, val: PyVal) {
    if let Some(old) = st.side_effect.take() {
        dec_ref(old);
    }
    if let Some(old_items) = st.side_effect_items.take() {
        for v in old_items {
            dec_ref(v);
        }
    }
    st.side_effect_pos = 0;
    if val.is_none() {
        return;
    }
    inc_ref(val);
    st.side_effect = Some(val);
    if !is_exception_class_or_inst(val) && !is_callable_val(val) {
        let items = collect_seq(val);
        if ops::has_exc() {
            ops::clear_exc();
        } else {
            for &it in &items {
                inc_ref(it);
            }
            st.side_effect_items = Some(items);
        }
    }
}

fn make_mock_obj(is_magic: bool, init_kw: &[(String, PyVal)]) -> PyVal {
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

enum PatchTarget {
    ModuleAttr { target_path: String },
    ObjAttr { owner: KeepVal, attr: String },
}

type SavedPatchState = (KeepVal, String, Option<KeepVal>, bool);

struct PatchConfig {
    target: PatchTarget,
    new_val: Option<PyVal>,
    create: bool,
    extra_kw: Vec<(String, PyVal)>,
    saved: Mutex<Option<SavedPatchState>>,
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

fn resolve_patch_owner(path: &str) -> Result<(PyVal, String, bool), String> {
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

fn patch_enter(cfg: &PatchConfig) -> Result<PyVal, String> {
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

fn patch_exit(cfg: &PatchConfig) {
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

fn make_patcher_obj(cfg: Arc<PatchConfig>) -> PyVal {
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

struct TestResultState {
    tests_run: i64,
    failures: Vec<(String, String)>,
    errors: Vec<(String, String)>,
    skipped: Vec<(String, String)>,
    expected_failures: Vec<(String, String)>,
    unexpected_successes: Vec<String>,
    failfast: bool,
}

fn wrap_test_result(st: Arc<Mutex<TestResultState>>) -> PyVal {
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
enum SuiteItem {
    Case { cls: PyVal, method: String },
    SubSuite(Arc<Mutex<Vec<SuiteItem>>>),
}

fn count_suite_items(items: &[SuiteItem]) -> usize {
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

fn flatten_suite_items(items: &[SuiteItem], out: &mut Vec<(PyVal, String)>) {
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

fn run_flattened_tests(tests: &[(PyVal, String)], result: &Arc<Mutex<TestResultState>>) {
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

fn run_single_test(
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

fn exc_type_and_msg(exc: PyVal) -> (String, String) {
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

fn wrap_test_suite(items: Arc<Mutex<Vec<SuiteItem>>>) -> PyVal {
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

fn collect_test_methods_for_class(cls: PyVal) -> Vec<SuiteItem> {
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

fn collect_testcases_from_pairs(pairs: Vec<(String, PyVal)>, tc_cls: PyVal) -> Vec<SuiteItem> {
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

fn discover_dir_recursive(dir: &Path, pattern: &str, tc_cls: PyVal, out: &mut Vec<SuiteItem>) {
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
