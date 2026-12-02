//! `functools`, `operator`, `bisect`, and `heapq` modules.

#[allow(unused_imports)]
use super::*;

pub(super) fn wrap_memoized_fn(target: PyVal, maxsize: Option<usize>) -> PyVal {
    type MemoEntry = (Vec<PyVal>, Vec<(String, PyVal)>, PyVal);
    let cache: Arc<Mutex<Vec<MemoEntry>>> = Arc::new(Mutex::new(Vec::new()));
    let c1 = Arc::clone(&cache);
    let call_fn = make_fn("__call__", move |args, kw| {
        let snap = c1.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        for (k_args, k_kw, cached_val) in snap {
            if k_args.len() == args.len()
                && k_kw.len() == kw.len()
                && k_args
                    .iter()
                    .zip(args.iter())
                    .all(|(&a, &b)| ops::py_eq(a, b))
                && k_kw
                    .iter()
                    .zip(kw.iter())
                    .all(|((ka, va), (kb, vb))| ka == kb && ops::py_eq(*va, *vb))
            {
                return cached_val;
            }
        }
        let res = ops::call_value(target, args, kw);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if let Ok(mut g) = c1.lock() {
            if let Some(lim) = maxsize {
                if lim == 0 {
                    return res;
                }
                while g.len() >= lim {
                    g.remove(0);
                }
            }
            for &a in args {
                crate::pin(a);
            }
            for (_, v) in kw {
                crate::pin(*v);
            }
            crate::pin(res);
            g.push((args.to_vec(), kw.to_vec(), res));
        }
        res
    });
    let c2 = Arc::clone(&cache);
    let clear_fn = make_fn("cache_clear", move |_, _| {
        if let Ok(mut g) = c2.lock() {
            g.clear();
        }
        PyVal::NONE
    });
    let wrapped_name = ops::py_getattr(target, "__name__");
    if ops::has_exc() {
        ops::clear_exc();
    }
    make_native_obj(
        "_lru_cache_wrapper",
        vec![
            ("__call__".to_owned(), call_fn),
            ("cache_clear".to_owned(), clear_fn),
            ("__wrapped__".to_owned(), target),
            ("__name__".to_owned(), wrapped_name),
        ],
    )
}

pub(crate) fn build_functools_module(name: &str) -> PyVal {
    let reduce_fn = make_fn("reduce", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "reduce expected at least 2 arguments");
        }
        let func = args[0];
        let items = collect_seq(args[1]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let mut iter = items.into_iter();
        let mut acc = if let Some(&init) = args.get(2) {
            init
        } else if let Some(first) = iter.next() {
            first
        } else {
            return raise_exc(
                "TypeError",
                "reduce() of empty iterable with no initial value",
            );
        };
        for item in iter {
            acc = ops::call_value(func, &[acc, item], &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
        }
        acc
    });

    let partial_fn = make_fn("partial", |args, kw| {
        let Some(&func) = args.first() else {
            return raise_exc("TypeError", "partial expected at least 1 argument");
        };
        let bound_args = args[1..].to_vec();
        let bound_kw = kw.to_vec();
        let ba = bound_args.clone();
        let bk = bound_kw.clone();
        let call_fn = make_fn("__call__", move |cargs, ckw| {
            let mut full_args = ba.clone();
            full_args.extend_from_slice(cargs);
            let mut full_kw = bk.clone();
            for (k, v) in ckw {
                if let Some((_, slot)) = full_kw.iter_mut().find(|(ek, _)| ek == k) {
                    *slot = *v;
                } else {
                    full_kw.push((k.clone(), *v));
                }
            }
            ops::call_value(func, &full_args, &full_kw)
        });
        make_native_obj(
            "partial",
            vec![
                ("func".to_owned(), func),
                ("args".to_owned(), py_tuple_val(bound_args)),
                ("__call__".to_owned(), call_fn),
            ],
        )
    });

    let lru_cache_fn = make_fn("lru_cache", |args, kw| {
        // Supports BOTH `@lru_cache` directly on a function AND `@lru_cache(maxsize=128)`!
        if let Some(&first) = args.first() {
            let is_callable = with_rt(|_rt| {
                first.as_obj().is_some_and(|id| {
                    pyc_rt::arena::with_obj(id, |o| {
                        matches!(
                            o,
                            PyObject::Func(_) | PyObject::NativeFn { .. } | PyObject::BuiltinFn(_)
                        )
                    })
                    .unwrap_or(false)
                })
            });
            if is_callable {
                return wrap_memoized_fn(first, Some(128));
            }
        }
        let maxsize = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "maxsize"))
            .and_then(|v| {
                if v.is_none() {
                    None
                } else {
                    as_i64(v).map(|n| n.max(0) as usize)
                }
            });
        make_fn("lru_cache_decorator", move |dargs, _| {
            let Some(&f) = dargs.first() else {
                return PyVal::NONE;
            };
            wrap_memoized_fn(f, maxsize)
        })
    });

    let cache_fn = make_fn("cache", |args, _| {
        let Some(&f) = args.first() else {
            return PyVal::NONE;
        };
        wrap_memoized_fn(f, None)
    });

    let update_wrapper_fn = make_fn("update_wrapper", |args, _| {
        if args.len() < 2 {
            return args.first().copied().unwrap_or(PyVal::NONE);
        }
        let (wrapper, wrapped) = (args[0], args[1]);
        for attr in ["__name__", "__qualname__", "__doc__"] {
            let v = ops::py_getattr(wrapped, attr);
            if ops::has_exc() {
                ops::clear_exc();
            } else {
                ops::py_setattr(wrapper, attr, v);
                if ops::has_exc() {
                    ops::clear_exc();
                }
            }
        }
        ops::py_setattr(wrapper, "__wrapped__", wrapped);
        if ops::has_exc() {
            ops::clear_exc();
        }
        wrapper
    });

    let wraps_fn = make_fn("wraps", move |args, _| {
        let wrapped = args.first().copied().unwrap_or(PyVal::NONE);
        make_fn("wraps_decorator", move |dargs, _| {
            let Some(&wrapper) = dargs.first() else {
                return PyVal::NONE;
            };
            ops::call_value(update_wrapper_fn, &[wrapper, wrapped], &[])
        })
    });

    let cmp_to_key_fn = make_fn("cmp_to_key", |args, _| {
        let cmp = args.first().copied().unwrap_or(PyVal::NONE);
        make_fn("K", move |kargs, _| {
            let val = kargs.first().copied().unwrap_or(PyVal::NONE);
            let lt = make_fn("__lt__", move |a, _| {
                let other = a
                    .first()
                    .map_or(PyVal::NONE, |&o| ops::py_getattr(o, "obj"));
                let r = ops::call_value(cmp, &[val, other], &[]);
                PyVal::from_bool(as_i64(r).is_some_and(|n| n < 0))
            });
            let eq = make_fn("__eq__", move |a, _| {
                let other = a
                    .first()
                    .map_or(PyVal::NONE, |&o| ops::py_getattr(o, "obj"));
                let r = ops::call_value(cmp, &[val, other], &[]);
                PyVal::from_bool(as_i64(r).is_some_and(|n| n == 0))
            });
            make_native_obj(
                "K",
                vec![
                    ("obj".to_owned(), val),
                    ("__lt__".to_owned(), lt),
                    ("__eq__".to_owned(), eq),
                ],
            )
        })
    });

    make_module(
        name,
        vec![
            ("reduce".to_owned(), reduce_fn),
            ("partial".to_owned(), partial_fn),
            ("lru_cache".to_owned(), lru_cache_fn),
            ("cache".to_owned(), cache_fn),
            ("wraps".to_owned(), wraps_fn),
            ("update_wrapper".to_owned(), update_wrapper_fn),
            ("cmp_to_key".to_owned(), cmp_to_key_fn),
        ],
    )
}

// =========================================================================
// operator
// =========================================================================

pub(crate) fn build_operator_module(name: &str) -> PyVal {
    let bin = |n: &'static str, code: u8| {
        make_fn(n, move |a, _| {
            if a.len() < 2 {
                return raise_exc("TypeError", format!("{n}() requires 2 arguments"));
            }
            ops::py_binop(code, a[0], a[1])
        })
    };
    let cmp = |n: &'static str, code: u8| {
        make_fn(n, move |a, _| {
            if a.len() < 2 {
                return raise_exc("TypeError", format!("{n}() requires 2 arguments"));
            }
            ops::py_cmp(code, a[0], a[1])
        })
    };
    let itemgetter = make_fn("itemgetter", |keys, _| {
        let ks = keys.to_vec();
        make_fn("itemgetter_call", move |a, _| {
            let Some(&obj) = a.first() else {
                return raise_exc("TypeError", "itemgetter expected 1 argument");
            };
            if ks.len() == 1 {
                ops::py_getitem(obj, ks[0])
            } else {
                let vals: Vec<PyVal> = ks.iter().map(|&k| ops::py_getitem(obj, k)).collect();
                py_tuple_val(vals)
            }
        })
    });
    let attrgetter = make_fn("attrgetter", |attrs, _| {
        let names: Vec<String> = attrs.iter().map(|&a| fmt::py_str(a)).collect();
        make_fn("attrgetter_call", move |a, _| {
            let Some(&obj) = a.first() else {
                return raise_exc("TypeError", "attrgetter expected 1 argument");
            };
            let resolve = |path: &str| {
                let mut cur = obj;
                for part in path.split('.') {
                    cur = ops::py_getattr(cur, part);
                    if ops::has_exc() {
                        return PyVal::NONE;
                    }
                }
                cur
            };
            if names.len() == 1 {
                resolve(&names[0])
            } else {
                py_tuple_val(names.iter().map(|n| resolve(n)).collect())
            }
        })
    });
    let methodcaller = make_fn("methodcaller", |args, kw| {
        let mname = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let margs = args.get(1..).unwrap_or(&[]).to_vec();
        let mkw = kw.to_vec();
        make_fn("methodcaller_call", move |a, _| {
            let Some(&obj) = a.first() else {
                return raise_exc("TypeError", "methodcaller expected 1 argument");
            };
            let m = ops::py_getattr(obj, &mname);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            ops::call_value(m, &margs, &mkw)
        })
    });
    make_module(
        name,
        vec![
            ("add".to_owned(), bin("add", BINOP_ADD)),
            ("sub".to_owned(), bin("sub", BINOP_SUB)),
            ("mul".to_owned(), bin("mul", BINOP_MUL)),
            ("truediv".to_owned(), bin("truediv", BINOP_DIV)),
            ("floordiv".to_owned(), bin("floordiv", BINOP_FLOORDIV)),
            ("mod".to_owned(), bin("mod", BINOP_MOD)),
            ("pow".to_owned(), bin("pow", BINOP_POW)),
            ("eq".to_owned(), cmp("eq", CMP_EQ)),
            ("ne".to_owned(), cmp("ne", CMP_NOTEQ)),
            ("lt".to_owned(), cmp("lt", CMP_LT)),
            ("le".to_owned(), cmp("le", CMP_LTE)),
            ("gt".to_owned(), cmp("gt", CMP_GT)),
            ("ge".to_owned(), cmp("ge", CMP_GTE)),
            (
                "neg".to_owned(),
                make_fn("neg", |a, _| {
                    ops::py_unaryop(UNARY_NEG, a.first().copied().unwrap_or(PyVal::NONE))
                }),
            ),
            (
                "pos".to_owned(),
                make_fn("pos", |a, _| {
                    ops::py_unaryop(UNARY_POS, a.first().copied().unwrap_or(PyVal::NONE))
                }),
            ),
            (
                "not_".to_owned(),
                make_fn("not_", |a, _| {
                    PyVal::from_bool(!ops::py_truthy(a.first().copied().unwrap_or(PyVal::NONE)))
                }),
            ),
            (
                "truth".to_owned(),
                make_fn("truth", |a, _| {
                    PyVal::from_bool(ops::py_truthy(a.first().copied().unwrap_or(PyVal::NONE)))
                }),
            ),
            (
                "getitem".to_owned(),
                make_fn("getitem", |a, _| {
                    if a.len() < 2 {
                        return raise_exc("TypeError", "getitem requires 2 args");
                    }
                    ops::py_getitem(a[0], a[1])
                }),
            ),
            ("itemgetter".to_owned(), itemgetter),
            ("attrgetter".to_owned(), attrgetter),
            ("methodcaller".to_owned(), methodcaller),
        ],
    )
}

// =========================================================================
// bisect
// =========================================================================

pub(super) fn bisect_impl(args: &[PyVal], kw: &[(String, PyVal)], right: bool) -> usize {
    let seq = args.first().map_or_else(Vec::new, |&a| collect_seq(a));
    let x = args.get(1).copied().unwrap_or(PyVal::NONE);
    let mut lo = args
        .get(2)
        .copied()
        .or_else(|| kw_get(kw, "lo"))
        .and_then(as_i64)
        .unwrap_or(0)
        .max(0) as usize;
    let mut hi = args
        .get(3)
        .copied()
        .or_else(|| kw_get(kw, "hi"))
        .and_then(|v| if v.is_none() { None } else { as_i64(v) })
        .map_or(seq.len(), |n| (n.max(0) as usize).min(seq.len()));
    let key_fn = kw_get(kw, "key").filter(|v| !v.is_none());

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mid_v = match key_fn {
            Some(kf) => ops::call_value(kf, &[seq[mid]], &[]),
            None => seq[mid],
        };
        let cond = if right {
            ops::py_order(x, mid_v) == Some(Ordering::Less)
        } else {
            ops::py_order(mid_v, x) != Some(Ordering::Less)
        };
        if cond {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

pub(crate) fn build_bisect_module(name: &str) -> PyVal {
    let bisect_left = make_fn("bisect_left", |a, kw| {
        py_int_val(bisect_impl(a, kw, false) as i64)
    });
    let bisect_right = make_fn("bisect_right", |a, kw| {
        py_int_val(bisect_impl(a, kw, true) as i64)
    });
    let insort_left = make_fn("insort_left", |a, kw| {
        if a.len() < 2 {
            return raise_exc("TypeError", "insort_left() requires list and x");
        }
        let pos = bisect_impl(a, kw, false);
        if let Some(id) = a[0].as_obj() {
            pyc_rt::heap::list_widen_dyn(id);
            pyc_rt::arena::inc_ref_val(a[1]);
            let _ = pyc_rt::arena::with_obj_mut(id, |o| {
                if let PyObject::List(pl) = o
                    && let pyc_rt::ListStorage::Dyn(xs) = &mut pl.storage
                {
                    xs.insert(pos.min(xs.len()), a[1]);
                }
            });
        }
        PyVal::NONE
    });
    let insort_right = make_fn("insort_right", |a, kw| {
        if a.len() < 2 {
            return raise_exc("TypeError", "insort_right() requires list and x");
        }
        let pos = bisect_impl(a, kw, true);
        if let Some(id) = a[0].as_obj() {
            pyc_rt::heap::list_widen_dyn(id);
            pyc_rt::arena::inc_ref_val(a[1]);
            let _ = pyc_rt::arena::with_obj_mut(id, |o| {
                if let PyObject::List(pl) = o
                    && let pyc_rt::ListStorage::Dyn(xs) = &mut pl.storage
                {
                    xs.insert(pos.min(xs.len()), a[1]);
                }
            });
        }
        PyVal::NONE
    });

    make_module(
        name,
        vec![
            ("bisect_left".to_owned(), bisect_left),
            ("bisect_right".to_owned(), bisect_right),
            ("bisect".to_owned(), bisect_right),
            ("insort_left".to_owned(), insort_left),
            ("insort_right".to_owned(), insort_right),
            ("insort".to_owned(), insort_right),
        ],
    )
}

// =========================================================================
// heapq (min-heap on Python `list`)
// =========================================================================

pub(super) fn py_lt(a: PyVal, b: PyVal) -> bool {
    let r = ops::py_cmp(CMP_LT, a, b);
    if ops::has_exc() {
        false
    } else {
        ops::py_truthy(r)
    }
}

pub(super) fn sift_down(heap: &mut [PyVal], startpos: usize, mut pos: usize) {
    let newitem = heap[pos];
    while pos > startpos {
        let parentpos = (pos - 1) >> 1;
        let parent = heap[parentpos];
        if py_lt(newitem, parent) {
            heap[pos] = parent;
            pos = parentpos;
        } else {
            break;
        }
    }
    heap[pos] = newitem;
}

pub(super) fn sift_up(heap: &mut [PyVal], mut pos: usize) {
    let endpos = heap.len();
    let startpos = pos;
    let newitem = heap[pos];
    let mut childpos = 2 * pos + 1;
    while childpos < endpos {
        let rightpos = childpos + 1;
        if rightpos < endpos && !py_lt(heap[childpos], heap[rightpos]) {
            childpos = rightpos;
        }
        heap[pos] = heap[childpos];
        pos = childpos;
        childpos = 2 * pos + 1;
    }
    heap[pos] = newitem;
    sift_down(heap, startpos, pos);
}

pub(super) fn read_list(v: PyVal) -> Option<Vec<PyVal>> {
    with_rt_mut(|rt| v.as_obj().and_then(|id| rt.list_to_vals(id)))
}

pub(super) fn write_list(v: PyVal, new_xs: Vec<PyVal>) {
    if let Some(id) = v.as_obj() {
        let pl = pyc_rt::PyList::from_vals(new_xs);
        if let pyc_rt::ListStorage::Dyn(ref vs) = pl.storage {
            for &x in vs {
                pyc_rt::arena::inc_ref_val(x);
            }
        }
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PyObject::List(xs) = o {
                *xs = pl;
            }
        });
    }
}

pub(crate) fn build_heapq_module(name: &str) -> PyVal {
    let heappush = make_fn("heappush", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "heappush() requires heap and item");
        }
        let Some(mut xs) = read_list(args[0]) else {
            return raise_exc("TypeError", "heap argument must be list");
        };
        xs.push(args[1]);
        let last = xs.len() - 1;
        sift_down(&mut xs, 0, last);
        write_list(args[0], xs);
        PyVal::NONE
    });

    let heappop = make_fn("heappop", |args, _| {
        let Some(&h) = args.first() else {
            return raise_exc("TypeError", "heappop() requires heap");
        };
        let Some(mut xs) = read_list(h) else {
            return raise_exc("TypeError", "heap argument must be list");
        };
        let Some(lastelt) = xs.pop() else {
            return raise_exc("IndexError", "index out of range");
        };
        let ret = if !xs.is_empty() {
            let r = xs[0];
            xs[0] = lastelt;
            sift_up(&mut xs, 0);
            r
        } else {
            lastelt
        };
        write_list(h, xs);
        ret
    });

    let heapify = make_fn("heapify", |args, _| {
        let Some(&h) = args.first() else {
            return raise_exc("TypeError", "heapify() requires list");
        };
        let Some(mut xs) = read_list(h) else {
            return raise_exc("TypeError", "heap argument must be list");
        };
        for i in (0..xs.len() / 2).rev() {
            sift_up(&mut xs, i);
        }
        write_list(h, xs);
        PyVal::NONE
    });

    let heapreplace = make_fn("heapreplace", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "heapreplace() requires heap and item");
        }
        let Some(mut xs) = read_list(args[0]) else {
            return raise_exc("TypeError", "heap argument must be list");
        };
        if xs.is_empty() {
            return raise_exc("IndexError", "index out of range");
        }
        let ret = xs[0];
        xs[0] = args[1];
        sift_up(&mut xs, 0);
        write_list(args[0], xs);
        ret
    });

    let nlargest = make_fn("nlargest", |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "nlargest() requires n and iterable");
        }
        let n = as_i64(args[0]).unwrap_or(0).max(0) as usize;
        let key_fn = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "key"))
            .filter(|v| !v.is_none());
        let mut items: Vec<(PyVal, PyVal)> = collect_seq(args[1])
            .into_iter()
            .map(|x| {
                let k = match key_fn {
                    Some(kf) => ops::call_value(kf, &[x], &[]),
                    None => x,
                };
                (x, k)
            })
            .collect();
        items.sort_by(|a, b| ops::py_order(b.1, a.1).unwrap_or(Ordering::Equal));
        items.truncate(n);
        py_list_val(items.into_iter().map(|(x, _)| x).collect())
    });

    let nsmallest = make_fn("nsmallest", |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "nsmallest() requires n and iterable");
        }
        let n = as_i64(args[0]).unwrap_or(0).max(0) as usize;
        let key_fn = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "key"))
            .filter(|v| !v.is_none());
        let mut items: Vec<(PyVal, PyVal)> = collect_seq(args[1])
            .into_iter()
            .map(|x| {
                let k = match key_fn {
                    Some(kf) => ops::call_value(kf, &[x], &[]),
                    None => x,
                };
                (x, k)
            })
            .collect();
        items.sort_by(|a, b| ops::py_order(a.1, b.1).unwrap_or(Ordering::Equal));
        items.truncate(n);
        py_list_val(items.into_iter().map(|(x, _)| x).collect())
    });

    make_module(
        name,
        vec![
            ("heappush".to_owned(), heappush),
            ("heappop".to_owned(), heappop),
            ("heapify".to_owned(), heapify),
            ("heapreplace".to_owned(), heapreplace),
            ("nlargest".to_owned(), nlargest),
            ("nsmallest".to_owned(), nsmallest),
        ],
    )
}
