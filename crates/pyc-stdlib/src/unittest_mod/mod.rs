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

mod mock_obj;
mod runner;
mod testcase_mod;

pub(crate) use mock_obj::build_unittest_mock_module;
#[allow(unused_imports)]
use mock_obj::*;
#[allow(unused_imports)]
use runner::*;
pub(crate) use testcase_mod::build_unittest_module;
#[allow(unused_imports)]
use testcase_mod::*;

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
