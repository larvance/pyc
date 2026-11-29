//! `collections` / `_collections`: `deque`, `Counter`, `defaultdict`, `OrderedDict`, `namedtuple`.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, with_rt};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_i64, collect_seq, kw_get, make_fn, make_module, make_native_obj, py_dict_val, py_int_val,
    py_list_val, py_str_val, py_tuple_val, raise_exc,
};

struct DequeState {
    items: VecDeque<PyVal>,
    maxlen: Option<usize>,
}

fn make_deque_obj(init: Vec<PyVal>, maxlen: Option<usize>) -> PyVal {
    let mut dq = VecDeque::from(init);
    if let Some(m) = maxlen {
        while dq.len() > m {
            dq.pop_front();
        }
    }
    for &v in &dq {
        crate::pin(v);
    }
    let st = Arc::new(Mutex::new(DequeState { items: dq, maxlen }));

    let s = Arc::clone(&st);
    let append = make_fn("append", move |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "append() takes exactly 1 argument");
        };
        crate::pin(v);
        if let Ok(mut g) = s.lock() {
            if let Some(m) = g.maxlen {
                if m == 0 {
                    return PyVal::NONE;
                }
                while g.items.len() >= m {
                    g.items.pop_front();
                }
            }
            g.items.push_back(v);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let appendleft = make_fn("appendleft", move |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "appendleft() takes exactly 1 argument");
        };
        crate::pin(v);
        if let Ok(mut g) = s.lock() {
            if let Some(m) = g.maxlen {
                if m == 0 {
                    return PyVal::NONE;
                }
                while g.items.len() >= m {
                    g.items.pop_back();
                }
            }
            g.items.push_front(v);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let pop = make_fn("pop", move |_, _| {
        if let Ok(mut g) = s.lock() {
            if let Some(v) = g.items.pop_back() {
                return v;
            }
            return raise_exc("IndexError", "pop from an empty deque");
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let popleft = make_fn("popleft", move |_, _| {
        if let Ok(mut g) = s.lock() {
            if let Some(v) = g.items.pop_front() {
                return v;
            }
            return raise_exc("IndexError", "pop from an empty deque");
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let extend = make_fn("extend", move |args, _| {
        if let Some(&it) = args.first() {
            let xs = collect_seq(it);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            if let Ok(mut g) = s.lock() {
                for v in xs {
                    if let Some(m) = g.maxlen {
                        if m == 0 {
                            continue;
                        }
                        while g.items.len() >= m {
                            g.items.pop_front();
                        }
                    }
                    g.items.push_back(v);
                }
            }
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let extendleft = make_fn("extendleft", move |args, _| {
        if let Some(&it) = args.first() {
            let xs = collect_seq(it);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            if let Ok(mut g) = s.lock() {
                for v in xs {
                    if let Some(m) = g.maxlen {
                        if m == 0 {
                            continue;
                        }
                        while g.items.len() >= m {
                            g.items.pop_back();
                        }
                    }
                    g.items.push_front(v);
                }
            }
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let rotate = make_fn("rotate", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(1);
        if let Ok(mut g) = s.lock() {
            let len = g.items.len();
            if len > 0 {
                let shift = n.rem_euclid(len as i64) as usize;
                g.items.rotate_right(shift);
            }
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let clear = make_fn("clear", move |_, _| {
        if let Ok(mut g) = s.lock() {
            g.items.clear();
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let len_fn = make_fn("__len__", move |_, _| {
        let n = s.lock().map_or(0, |g| g.items.len());
        py_int_val(n as i64)
    });

    let s = Arc::clone(&st);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let items: Vec<PyVal> = s
            .lock()
            .map_or_else(|_| Vec::new(), |g| g.items.iter().copied().collect());
        ops::py_get_iter(py_list_val(items))
    });

    let s = Arc::clone(&st);
    let getitem = make_fn("__getitem__", move |args, _| {
        let idx = args.first().and_then(|&v| as_i64(v));
        let Some(mut i) = idx else {
            return raise_exc("TypeError", "deque indices must be integers");
        };
        if let Ok(g) = s.lock() {
            let len = g.items.len() as i64;
            if i < 0 {
                i += len;
            }
            if i >= 0 && i < len {
                return g.items[i as usize];
            }
        }
        raise_exc("IndexError", "deque index out of range")
    });

    let s = Arc::clone(&st);
    let setitem = make_fn("__setitem__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let Some(mut i) = as_i64(args[0]) else {
            return raise_exc("TypeError", "deque indices must be integers");
        };
        if let Ok(mut g) = s.lock() {
            let len = g.items.len() as i64;
            if i < 0 {
                i += len;
            }
            if i >= 0 && i < len {
                g.items[i as usize] = args[1];
                return PyVal::NONE;
            }
        }
        raise_exc("IndexError", "deque index out of range")
    });

    let s = Arc::clone(&st);
    let repr_fn = make_fn("__repr__", move |_, _| {
        let items: Vec<PyVal> = s
            .lock()
            .map_or_else(|_| Vec::new(), |g| g.items.iter().copied().collect());
        let inner = fmt::py_repr(py_list_val(items));
        let ml = s.lock().ok().and_then(|g| g.maxlen);
        if let Some(m) = ml {
            py_str_val(format!("deque({inner}, maxlen={m})"))
        } else {
            py_str_val(format!("deque({inner})"))
        }
    });

    let s = Arc::clone(&st);
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        let mine: Vec<PyVal> = s
            .lock()
            .map_or_else(|_| Vec::new(), |g| g.items.iter().copied().collect());
        let theirs = collect_seq(other);
        if ops::has_exc() {
            ops::clear_exc();
            return PyVal::FALSE;
        }
        if mine.len() != theirs.len() {
            return PyVal::FALSE;
        }
        PyVal::from_bool(
            mine.iter()
                .zip(theirs.iter())
                .all(|(&a, &b)| ops::py_eq(a, b)),
        )
    });

    let ml_val = maxlen.map_or(PyVal::NONE, |m| py_int_val(m as i64));
    make_native_obj(
        "deque",
        vec![
            ("append".to_owned(), append),
            ("appendleft".to_owned(), appendleft),
            ("pop".to_owned(), pop),
            ("popleft".to_owned(), popleft),
            ("extend".to_owned(), extend),
            ("extendleft".to_owned(), extendleft),
            ("rotate".to_owned(), rotate),
            ("clear".to_owned(), clear),
            ("maxlen".to_owned(), ml_val),
            ("__len__".to_owned(), len_fn),
            ("__iter__".to_owned(), iter_fn),
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("__repr__".to_owned(), repr_fn),
            ("__eq__".to_owned(), eq_fn),
        ],
    )
}

fn make_counter_obj(pairs: Vec<(PyVal, i64)>) -> PyVal {
    for &(k, _) in &pairs {
        crate::pin(k);
    }
    let map = Arc::new(Mutex::new(pairs));

    let inc_key = |m: &mut Vec<(PyVal, i64)>, k: PyVal, delta: i64| {
        if let Some((_, c)) = m.iter_mut().find(|(ek, _)| ops::py_eq(*ek, k)) {
            *c += delta;
        } else {
            crate::pin(k);
            m.push((k, delta));
        }
    };

    let m = Arc::clone(&map);
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(&k) = args.first() else {
            return py_int_val(0);
        };
        let entries = m.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        for (ek, c) in entries {
            if ops::py_eq(ek, k) {
                return py_int_val(c);
            }
        }
        py_int_val(0)
    });

    let m = Arc::clone(&map);
    let setitem = make_fn("__setitem__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let k = args[0];
        let v = as_i64(args[1]).unwrap_or(0);
        let entries = m.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        let pos = entries.iter().position(|(ek, _)| ops::py_eq(*ek, k));
        if let Ok(mut g) = m.lock() {
            if let Some(i) = pos
                && i < g.len()
            {
                g[i].1 = v;
            } else {
                g.push((k, v));
            }
        }
        PyVal::NONE
    });

    let m = Arc::clone(&map);
    let most_common = make_fn("most_common", move |args, _| {
        let n = args
            .first()
            .and_then(|&v| if v.is_none() { None } else { as_i64(v) });
        let mut entries = m.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        entries.sort_by_key(|a| std::cmp::Reverse(a.1));
        if let Some(lim) = n {
            entries.truncate(lim.max(0) as usize);
        }
        let tups: Vec<PyVal> = entries
            .into_iter()
            .map(|(k, c)| py_tuple_val(vec![k, py_int_val(c)]))
            .collect();
        py_list_val(tups)
    });

    let m = Arc::clone(&map);
    let update = make_fn("update", move |args, kw| {
        let mut cur = m.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        if let Some(&src) = args.first() {
            let as_dict = with_rt(|_rt| {
                src.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Dict(d) => Some(d.pairs_vec()),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            if let Some(ps) = as_dict {
                for (k, v) in ps {
                    inc_key(&mut cur, k, as_i64(v).unwrap_or(0));
                }
            } else {
                for item in collect_seq(src) {
                    inc_key(&mut cur, item, 1);
                }
            }
        }
        for (k, v) in kw {
            inc_key(&mut cur, py_str_val(k.clone()), as_i64(*v).unwrap_or(0));
        }
        if let Ok(mut g) = m.lock() {
            *g = cur;
        }
        PyVal::NONE
    });

    let m = Arc::clone(&map);
    let total = make_fn("total", move |_, _| {
        let sum: i64 = m.lock().map_or(0, |g| g.iter().map(|(_, c)| *c).sum());
        py_int_val(sum)
    });

    let m = Arc::clone(&map);
    let keys = make_fn("keys", move |_, _| {
        let ks: Vec<PyVal> = m
            .lock()
            .map_or_else(|_| Vec::new(), |g| g.iter().map(|(k, _)| *k).collect());
        py_list_val(ks)
    });

    let m = Arc::clone(&map);
    let items = make_fn("items", move |_, _| {
        let its: Vec<PyVal> = m.lock().map_or_else(
            |_| Vec::new(),
            |g| {
                g.iter()
                    .map(|&(k, c)| py_tuple_val(vec![k, py_int_val(c)]))
                    .collect()
            },
        );
        py_list_val(its)
    });

    let m = Arc::clone(&map);
    let len_fn = make_fn("__len__", move |_, _| {
        py_int_val(m.lock().map_or(0, |g| g.len() as i64))
    });

    let m = Arc::clone(&map);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let ks: Vec<PyVal> = m
            .lock()
            .map_or_else(|_| Vec::new(), |g| g.iter().map(|(k, _)| *k).collect());
        ops::py_get_iter(py_list_val(ks))
    });

    let m = Arc::clone(&map);
    let repr_fn = make_fn("__repr__", move |_, _| {
        let mut entries = m.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        entries.sort_by_key(|a| std::cmp::Reverse(a.1));
        let d = py_dict_val(
            entries
                .into_iter()
                .map(|(k, c)| (k, py_int_val(c)))
                .collect(),
        );
        py_str_val(format!("Counter({})", fmt::py_repr(d)))
    });

    make_native_obj(
        "Counter",
        vec![
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("most_common".to_owned(), most_common),
            ("update".to_owned(), update),
            ("total".to_owned(), total),
            ("keys".to_owned(), keys),
            ("items".to_owned(), items),
            ("__len__".to_owned(), len_fn),
            ("__iter__".to_owned(), iter_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
    )
}

fn make_defaultdict_obj(factory: PyVal, init_pairs: Vec<(PyVal, PyVal)>) -> PyVal {
    for &(k, v) in &init_pairs {
        crate::pin(k);
        crate::pin(v);
    }
    let entries = Arc::new(Mutex::new(init_pairs));

    let e = Arc::clone(&entries);
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(&k) = args.first() else {
            return raise_exc("KeyError", "missing key");
        };
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        for (ek, ev) in snap {
            if ops::py_eq(ek, k) {
                return ev;
            }
        }
        if factory.is_none() {
            return raise_exc("KeyError", fmt::py_repr(k));
        }
        let def_v = ops::call_value(factory, &[], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        crate::pin(k);
        crate::pin(def_v);
        if let Ok(mut g) = e.lock() {
            g.push((k, def_v));
        }
        def_v
    });

    let e = Arc::clone(&entries);
    let setitem = make_fn("__setitem__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let (k, v) = (args[0], args[1]);
        crate::pin(k);
        crate::pin(v);
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        let pos = snap.iter().position(|(ek, _)| ops::py_eq(*ek, k));
        if let Ok(mut g) = e.lock() {
            if let Some(i) = pos
                && i < g.len()
            {
                g[i].1 = v;
            } else {
                g.push((k, v));
            }
        }
        PyVal::NONE
    });

    let e = Arc::clone(&entries);
    let contains = make_fn("__contains__", move |args, _| {
        let Some(&k) = args.first() else {
            return PyVal::FALSE;
        };
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        PyVal::from_bool(snap.iter().any(|(ek, _)| ops::py_eq(*ek, k)))
    });

    let e = Arc::clone(&entries);
    let items_fn = make_fn("items", move |_, _| {
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        py_list_val(
            snap.into_iter()
                .map(|(k, v)| py_tuple_val(vec![k, v]))
                .collect(),
        )
    });

    let e = Arc::clone(&entries);
    let keys_fn = make_fn("keys", move |_, _| {
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        py_list_val(snap.into_iter().map(|(k, _)| k).collect())
    });

    let e = Arc::clone(&entries);
    let len_fn = make_fn("__len__", move |_, _| {
        py_int_val(e.lock().map_or(0, |g| g.len() as i64))
    });

    let e = Arc::clone(&entries);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        let ks: Vec<PyVal> = snap.into_iter().map(|(k, _)| k).collect();
        ops::py_get_iter(py_list_val(ks))
    });

    let e = Arc::clone(&entries);
    let repr_fn = make_fn("__repr__", move |_, _| {
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        let d = py_dict_val(snap);
        py_str_val(format!(
            "defaultdict({}, {})",
            fmt::py_repr(factory),
            fmt::py_repr(d)
        ))
    });

    make_native_obj(
        "defaultdict",
        vec![
            ("default_factory".to_owned(), factory),
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("__contains__".to_owned(), contains),
            ("items".to_owned(), items_fn),
            ("keys".to_owned(), keys_fn),
            ("__len__".to_owned(), len_fn),
            ("__iter__".to_owned(), iter_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
    )
}

fn make_ordered_dict(init: Vec<(PyVal, PyVal)>) -> PyVal {
    for &(k, v) in &init {
        crate::pin(k);
        crate::pin(v);
    }
    let entries = Arc::new(Mutex::new(init));

    let e = Arc::clone(&entries);
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(&k) = args.first() else {
            return raise_exc("KeyError", "");
        };
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        for (ek, ev) in snap {
            if ops::py_eq(ek, k) {
                return ev;
            }
        }
        raise_exc("KeyError", fmt::py_repr(k))
    });

    let e = Arc::clone(&entries);
    let setitem = make_fn("__setitem__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let (k, v) = (args[0], args[1]);
        crate::pin(k);
        crate::pin(v);
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        let pos = snap.iter().position(|(ek, _)| ops::py_eq(*ek, k));
        if let Ok(mut g) = e.lock() {
            if let Some(i) = pos
                && i < g.len()
            {
                g[i].1 = v;
            } else {
                g.push((k, v));
            }
        }
        PyVal::NONE
    });

    let e = Arc::clone(&entries);
    let move_to_end = make_fn("move_to_end", move |args, kw| {
        let Some(&k) = args.first() else {
            return raise_exc("TypeError", "move_to_end() missing key");
        };
        let last = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "last"))
            .is_none_or(ops::py_truthy);
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        let Some(pos) = snap.iter().position(|(ek, _)| ops::py_eq(*ek, k)) else {
            return raise_exc("KeyError", fmt::py_repr(k));
        };
        if let Ok(mut g) = e.lock()
            && pos < g.len()
        {
            let pair = g.remove(pos);
            if last {
                g.push(pair);
            } else {
                g.insert(0, pair);
            }
        }
        PyVal::NONE
    });

    let e = Arc::clone(&entries);
    let popitem = make_fn("popitem", move |args, kw| {
        let last = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "last"))
            .is_none_or(ops::py_truthy);
        if let Ok(mut g) = e.lock() {
            let pair = if last {
                g.pop()
            } else if g.is_empty() {
                None
            } else {
                Some(g.remove(0))
            };
            if let Some((k, v)) = pair {
                return py_tuple_val(vec![k, v]);
            }
        }
        raise_exc("KeyError", "dictionary is empty")
    });

    let e = Arc::clone(&entries);
    let keys_fn = make_fn("keys", move |_, _| {
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        py_list_val(snap.into_iter().map(|(k, _)| k).collect())
    });

    let e = Arc::clone(&entries);
    let len_fn = make_fn("__len__", move |_, _| {
        py_int_val(e.lock().map_or(0, |g| g.len() as i64))
    });

    let e = Arc::clone(&entries);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let snap = e.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        ops::py_get_iter(py_list_val(snap.into_iter().map(|(k, _)| k).collect()))
    });

    make_native_obj(
        "OrderedDict",
        vec![
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("move_to_end".to_owned(), move_to_end),
            ("popitem".to_owned(), popitem),
            ("keys".to_owned(), keys_fn),
            ("__len__".to_owned(), len_fn),
            ("__iter__".to_owned(), iter_fn),
        ],
    )
}

pub(crate) fn build_collections_module(name: &str) -> PyVal {
    let deque_ctor = make_fn("deque", |args, kw| {
        let init = args.first().map_or_else(Vec::new, |&it| collect_seq(it));
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let ml = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "maxlen"))
            .and_then(|v| {
                if v.is_none() {
                    None
                } else {
                    as_i64(v).map(|n| n.max(0) as usize)
                }
            });
        make_deque_obj(init, ml)
    });

    let counter_ctor = make_fn("Counter", |args, kw| {
        let mut counts: Vec<(PyVal, i64)> = Vec::new();
        let add = |m: &mut Vec<(PyVal, i64)>, k: PyVal, d: i64| {
            if let Some((_, c)) = m.iter_mut().find(|(ek, _)| ops::py_eq(*ek, k)) {
                *c += d;
            } else {
                m.push((k, d));
            }
        };
        if let Some(&src) = args.first() {
            let as_dict = with_rt(|_rt| {
                src.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Dict(d) => Some(d.pairs_vec()),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            if let Some(ps) = as_dict {
                for (k, v) in ps {
                    add(&mut counts, k, as_i64(v).unwrap_or(0));
                }
            } else {
                for item in collect_seq(src) {
                    add(&mut counts, item, 1);
                }
            }
        }
        for (k, v) in kw {
            add(&mut counts, py_str_val(k.clone()), as_i64(*v).unwrap_or(0));
        }
        make_counter_obj(counts)
    });

    let defaultdict_ctor = make_fn("defaultdict", |args, kw| {
        let factory = args.first().copied().unwrap_or(PyVal::NONE);
        let mut pairs = Vec::new();
        for (k, v) in kw {
            pairs.push((py_str_val(k.clone()), *v));
        }
        make_defaultdict_obj(factory, pairs)
    });

    let ordered_dict_ctor = make_fn("OrderedDict", |args, kw| {
        let mut pairs = Vec::new();
        if let Some(&src) = args.first() {
            let as_dict = with_rt(|_rt| {
                src.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Dict(d) => Some(d.pairs_vec()),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            if let Some(ps) = as_dict {
                pairs.extend(ps);
            } else {
                for item in collect_seq(src) {
                    let pair = collect_seq(item);
                    if pair.len() == 2 {
                        pairs.push((pair[0], pair[1]));
                    }
                }
            }
        }
        for (k, v) in kw {
            pairs.push((py_str_val(k.clone()), *v));
        }
        make_ordered_dict(pairs)
    });

    let namedtuple_fn = make_fn("namedtuple", |args, _| {
        if args.len() < 2 {
            return raise_exc(
                "TypeError",
                "namedtuple() requires typename and field_names",
            );
        }
        let typename = fmt::py_str(args[0]);
        let field_names: Vec<String> = with_rt(|_rt| {
            args[1].as_obj().and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(
                        s.as_str()
                            .replace(',', " ")
                            .split_whitespace()
                            .map(str::to_owned)
                            .collect(),
                    ),
                    _ => None,
                }))
                .flatten()
            })
        })
        .unwrap_or_else(|| collect_seq(args[1]).into_iter().map(fmt::py_str).collect());

        let fields_arc = Arc::new(field_names);
        let tname_arc = Arc::new(typename.clone());
        make_fn(&typename, move |cargs, ckw| {
            let mut vals = Vec::with_capacity(fields_arc.len());
            for (i, fname) in fields_arc.iter().enumerate() {
                if let Some(&v) = cargs.get(i) {
                    vals.push(v);
                } else if let Some(v) = kw_get(ckw, fname) {
                    vals.push(v);
                } else {
                    return raise_exc(
                        "TypeError",
                        format!("{}() missing required argument: '{fname}'", tname_arc),
                    );
                }
            }
            let vals_arc = Arc::new(vals.clone());
            let mut attrs = Vec::new();
            for (fname, &val) in fields_arc.iter().zip(vals.iter()) {
                attrs.push((fname.clone(), val));
            }
            let va1 = Arc::clone(&vals_arc);
            attrs.push((
                "__getitem__".to_owned(),
                make_fn("__getitem__", move |ga, _| {
                    let Some(mut i) = ga.first().and_then(|&v| as_i64(v)) else {
                        return raise_exc("TypeError", "tuple indices must be integers");
                    };
                    let len = va1.len() as i64;
                    if i < 0 {
                        i += len;
                    }
                    if i >= 0 && i < len {
                        va1[i as usize]
                    } else {
                        raise_exc("IndexError", "tuple index out of range")
                    }
                }),
            ));
            let va2 = Arc::clone(&vals_arc);
            attrs.push((
                "__len__".to_owned(),
                make_fn("__len__", move |_, _| py_int_val(va2.len() as i64)),
            ));
            let va3 = Arc::clone(&vals_arc);
            attrs.push((
                "__iter__".to_owned(),
                make_fn("__iter__", move |_, _| {
                    ops::py_get_iter(py_tuple_val((*va3).clone()))
                }),
            ));
            let va4 = Arc::clone(&vals_arc);
            let fa4 = Arc::clone(&fields_arc);
            let tn4 = Arc::clone(&tname_arc);
            attrs.push((
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| {
                    let parts: Vec<String> = fa4
                        .iter()
                        .zip(va4.iter())
                        .map(|(f, &v)| format!("{f}={}", fmt::py_repr(v)))
                        .collect();
                    py_str_val(format!("{}({})", tn4, parts.join(", ")))
                }),
            ));
            let va5 = Arc::clone(&vals_arc);
            attrs.push((
                "__eq__".to_owned(),
                make_fn("__eq__", move |ea, _| {
                    let Some(&other) = ea.first() else {
                        return PyVal::FALSE;
                    };
                    let theirs = collect_seq(other);
                    if ops::has_exc() {
                        ops::clear_exc();
                        return PyVal::FALSE;
                    }
                    PyVal::from_bool(
                        va5.len() == theirs.len()
                            && va5
                                .iter()
                                .zip(theirs.iter())
                                .all(|(&a, &b)| ops::py_eq(a, b)),
                    )
                }),
            ));
            attrs.push((
                "_fields".to_owned(),
                py_tuple_val(fields_arc.iter().cloned().map(py_str_val).collect()),
            ));
            make_native_obj(&tname_arc, attrs)
        })
    });

    make_module(
        name,
        vec![
            ("deque".to_owned(), deque_ctor),
            ("Counter".to_owned(), counter_ctor),
            ("defaultdict".to_owned(), defaultdict_ctor),
            ("OrderedDict".to_owned(), ordered_dict_ctor),
            ("namedtuple".to_owned(), namedtuple_fn),
        ],
    )
}
