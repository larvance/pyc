//! `itertools`, `functools`, `operator`, `bisect`, and `heapq`.

use std::cmp::Ordering;
use std::sync::{Arc, Mutex};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, with_rt, with_rt_mut};
use pyc_rt::ops::{
    self, BINOP_ADD, BINOP_DIV, BINOP_FLOORDIV, BINOP_MOD, BINOP_MUL, BINOP_POW, BINOP_SUB, CMP_EQ,
    CMP_GT, CMP_GTE, CMP_LT, CMP_LTE, CMP_NOTEQ, UNARY_NEG, UNARY_POS,
};
use pyc_rt::val::PyVal;

use crate::{
    as_i64, collect_seq, kw_get, make_fn, make_iter_obj, make_module, make_native_obj, py_int_val,
    py_list_val, py_tuple_val, raise_exc,
};

// =========================================================================
// itertools
// =========================================================================

pub(crate) fn build_itertools_module(name: &str) -> PyVal {
    let count_fn = make_fn("count", |args, kw| {
        let start = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "start"))
            .unwrap_or_else(|| py_int_val(0));
        let step = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "step"))
            .unwrap_or_else(|| py_int_val(1));
        let cur = Arc::new(Mutex::new(start));
        make_iter_obj("count", move || {
            let Ok(mut g) = cur.lock() else {
                return raise_exc("StopIteration", "");
            };
            let v = *g;
            *g = ops::py_binop(BINOP_ADD, v, step);
            v
        })
    });

    let cycle_fn = make_fn("cycle", |args, _| {
        let items = args.first().map_or_else(Vec::new, |&it| collect_seq(it));
        let idx = Arc::new(Mutex::new(0usize));
        make_iter_obj("cycle", move || {
            if items.is_empty() {
                return raise_exc("StopIteration", "");
            }
            let Ok(mut g) = idx.lock() else {
                return raise_exc("StopIteration", "");
            };
            let v = items[*g % items.len()];
            *g = (*g + 1) % items.len();
            v
        })
    });

    let repeat_fn = make_fn("repeat", |args, kw| {
        let val = args.first().copied().unwrap_or(PyVal::NONE);
        let times = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "times"))
            .and_then(as_i64);
        let rem = Arc::new(Mutex::new(times));
        make_iter_obj("repeat", move || {
            let Ok(mut g) = rem.lock() else {
                return raise_exc("StopIteration", "");
            };
            match &mut *g {
                Some(n) => {
                    if *n <= 0 {
                        raise_exc("StopIteration", "")
                    } else {
                        *n -= 1;
                        val
                    }
                }
                None => val,
            }
        })
    });

    let chain_call = make_fn("__call__", |args, _| {
        let mut out = Vec::new();
        for &it in args {
            out.extend(collect_seq(it));
            if ops::has_exc() {
                return PyVal::NONE;
            }
        }
        ops::py_get_iter(py_list_val(out))
    });
    let chain_from_iter = make_fn("from_iterable", |args, _| {
        let mut out = Vec::new();
        if let Some(&outer) = args.first() {
            for inner in collect_seq(outer) {
                out.extend(collect_seq(inner));
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
        }
        ops::py_get_iter(py_list_val(out))
    });
    let chain_obj = make_native_obj(
        "chain",
        vec![
            ("__call__".to_owned(), chain_call),
            ("from_iterable".to_owned(), chain_from_iter),
        ],
    );

    let islice_fn = make_fn("islice", |args, _| {
        let Some(&iterable) = args.first() else {
            return raise_exc("TypeError", "islice expected at least 2 arguments");
        };
        let (start, stop, step) = match args.len() {
            2 => (
                0usize,
                if args[1].is_none() {
                    None
                } else {
                    as_i64(args[1]).map(|n| n.max(0) as usize)
                },
                1usize,
            ),
            3 => (
                as_i64(args[1]).unwrap_or(0).max(0) as usize,
                if args[2].is_none() {
                    None
                } else {
                    as_i64(args[2]).map(|n| n.max(0) as usize)
                },
                1usize,
            ),
            4.. => (
                as_i64(args[1]).unwrap_or(0).max(0) as usize,
                if args[2].is_none() {
                    None
                } else {
                    as_i64(args[2]).map(|n| n.max(0) as usize)
                },
                as_i64(args[3]).unwrap_or(1).max(1) as usize,
            ),
            _ => return raise_exc("TypeError", "islice expected 2 to 4 arguments"),
        };
        let it = ops::py_get_iter(iterable);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let mut out = Vec::new();
        let mut idx = 0usize;
        let mut next_take = start;
        loop {
            if let Some(lim) = stop
                && idx >= lim
            {
                break;
            }
            let v = ops::py_iter_next(it);
            if ops::has_exc() || v.is_stop_iter() {
                break;
            }
            if idx == next_take {
                out.push(v);
                next_take += step;
            }
            idx += 1;
        }
        ops::py_get_iter(py_list_val(out))
    });

    let accumulate_fn = make_fn("accumulate", |args, kw| {
        let Some(&iterable) = args.first() else {
            return raise_exc("TypeError", "accumulate() requires iterable");
        };
        let func = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "func"))
            .filter(|v| !v.is_none());
        let initial = kw_get(kw, "initial").filter(|v| !v.is_none());
        let items = collect_seq(iterable);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let mut out = Vec::new();
        let mut acc = initial;
        if let Some(iv) = acc {
            out.push(iv);
        }
        for item in items {
            let next = match acc {
                None => item,
                Some(prev) => match func {
                    Some(f) => ops::call_value(f, &[prev, item], &[]),
                    None => ops::py_binop(BINOP_ADD, prev, item),
                },
            };
            if ops::has_exc() {
                return PyVal::NONE;
            }
            acc = Some(next);
            out.push(next);
        }
        ops::py_get_iter(py_list_val(out))
    });

    let takewhile_fn = make_fn("takewhile", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "takewhile() requires predicate and iterable");
        }
        let (pred, it) = (args[0], ops::py_get_iter(args[1]));
        let mut out = Vec::new();
        loop {
            let v = ops::py_iter_next(it);
            if ops::has_exc() || v.is_stop_iter() {
                break;
            }
            let keep = ops::call_value(pred, &[v], &[]);
            if ops::has_exc() || !ops::py_truthy(keep) {
                break;
            }
            out.push(v);
        }
        ops::py_get_iter(py_list_val(out))
    });

    let dropwhile_fn = make_fn("dropwhile", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "dropwhile() requires predicate and iterable");
        }
        let (pred, items) = (args[0], collect_seq(args[1]));
        let mut out = Vec::new();
        let mut dropping = true;
        for v in items {
            if dropping {
                let r = ops::call_value(pred, &[v], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if ops::py_truthy(r) {
                    continue;
                }
                dropping = false;
            }
            out.push(v);
        }
        ops::py_get_iter(py_list_val(out))
    });

    let filterfalse_fn = make_fn("filterfalse", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "filterfalse() requires predicate and iterable");
        }
        let pred = args[0];
        let items = collect_seq(args[1]);
        let mut out = Vec::new();
        for v in items {
            let truth = if pred.is_none() {
                ops::py_truthy(v)
            } else {
                let r = ops::call_value(pred, &[v], &[]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::py_truthy(r)
            };
            if !truth {
                out.push(v);
            }
        }
        ops::py_get_iter(py_list_val(out))
    });

    let compress_fn = make_fn("compress", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "compress() requires data and selectors");
        }
        let data = collect_seq(args[0]);
        let sels = collect_seq(args[1]);
        let out: Vec<PyVal> = data
            .into_iter()
            .zip(sels)
            .filter(|&(_, s)| ops::py_truthy(s))
            .map(|(d, _)| d)
            .collect();
        ops::py_get_iter(py_list_val(out))
    });

    let starmap_fn = make_fn("starmap", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "starmap() requires func and iterable");
        }
        let func = args[0];
        let items = collect_seq(args[1]);
        let mut out = Vec::new();
        for item in items {
            let tup = collect_seq(item);
            let r = ops::call_value(func, &tup, &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            out.push(r);
        }
        ops::py_get_iter(py_list_val(out))
    });

    let zip_longest_fn = make_fn("zip_longest", |args, kw| {
        let fill = kw_get(kw, "fillvalue").unwrap_or(PyVal::NONE);
        let seqs: Vec<Vec<PyVal>> = args.iter().map(|&a| collect_seq(a)).collect();
        let max_len = seqs.iter().map(Vec::len).max().unwrap_or(0);
        let mut out = Vec::with_capacity(max_len);
        for i in 0..max_len {
            let row: Vec<PyVal> = seqs
                .iter()
                .map(|s| s.get(i).copied().unwrap_or(fill))
                .collect();
            out.push(py_tuple_val(row));
        }
        ops::py_get_iter(py_list_val(out))
    });

    let groupby_fn = make_fn("groupby", |args, kw| {
        let Some(&iterable) = args.first() else {
            return raise_exc("TypeError", "groupby() requires iterable");
        };
        let key_fn = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "key"))
            .filter(|v| !v.is_none());
        let items = collect_seq(iterable);
        let mut groups: Vec<(PyVal, Vec<PyVal>)> = Vec::new();
        for item in items {
            let k = match key_fn {
                Some(kf) => {
                    let r = ops::call_value(kf, &[item], &[]);
                    if ops::has_exc() {
                        return PyVal::NONE;
                    }
                    r
                }
                None => item,
            };
            if let Some((last_k, bucket)) = groups.last_mut()
                && ops::py_eq(*last_k, k)
            {
                bucket.push(item);
            } else {
                groups.push((k, vec![item]));
            }
        }
        let out: Vec<PyVal> = groups
            .into_iter()
            .map(|(k, b)| py_tuple_val(vec![k, ops::py_get_iter(py_list_val(b))]))
            .collect();
        ops::py_get_iter(py_list_val(out))
    });

    let product_fn = make_fn("product", |args, kw| {
        let repeat = kw_get(kw, "repeat").and_then(as_i64).unwrap_or(1).max(0) as usize;
        let base_pools: Vec<Vec<PyVal>> = args.iter().map(|&a| collect_seq(a)).collect();
        let mut pools = Vec::with_capacity(base_pools.len() * repeat);
        for _ in 0..repeat {
            for p in &base_pools {
                pools.push(p.clone());
            }
        }
        let mut acc: Vec<Vec<PyVal>> = vec![Vec::new()];
        for pool in pools {
            let mut next = Vec::with_capacity(acc.len() * pool.len());
            for prefix in &acc {
                for &item in &pool {
                    let mut row = prefix.clone();
                    row.push(item);
                    next.push(row);
                }
            }
            acc = next;
        }
        ops::py_get_iter(py_list_val(acc.into_iter().map(py_tuple_val).collect()))
    });

    let permutations_fn = make_fn("permutations", |args, _| {
        let Some(&iterable) = args.first() else {
            return raise_exc("TypeError", "permutations() requires iterable");
        };
        let pool = collect_seq(iterable);
        let r = args
            .get(1)
            .and_then(|&v| if v.is_none() { None } else { as_i64(v) })
            .map_or(pool.len(), |n| n.max(0) as usize);
        let mut out = Vec::new();
        if r <= pool.len() {
            let mut used = vec![false; pool.len()];
            let mut cur = Vec::with_capacity(r);
            fn gen_perm(
                pool: &[PyVal],
                r: usize,
                used: &mut [bool],
                cur: &mut Vec<PyVal>,
                out: &mut Vec<PyVal>,
            ) {
                if cur.len() == r {
                    out.push(py_tuple_val(cur.clone()));
                    return;
                }
                for i in 0..pool.len() {
                    if !used[i] {
                        used[i] = true;
                        cur.push(pool[i]);
                        gen_perm(pool, r, used, cur, out);
                        cur.pop();
                        used[i] = false;
                    }
                }
            }
            gen_perm(&pool, r, &mut used, &mut cur, &mut out);
        }
        ops::py_get_iter(py_list_val(out))
    });

    let combinations_fn = make_fn("combinations", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "combinations() requires iterable and r");
        }
        let pool = collect_seq(args[0]);
        let r = as_i64(args[1]).unwrap_or(0).max(0) as usize;
        let mut out = Vec::new();
        if r <= pool.len() {
            let mut cur = Vec::with_capacity(r);
            fn gen_comb(
                pool: &[PyVal],
                start: usize,
                r: usize,
                cur: &mut Vec<PyVal>,
                out: &mut Vec<PyVal>,
            ) {
                if cur.len() == r {
                    out.push(py_tuple_val(cur.clone()));
                    return;
                }
                for i in start..pool.len() {
                    cur.push(pool[i]);
                    gen_comb(pool, i + 1, r, cur, out);
                    cur.pop();
                }
            }
            gen_comb(&pool, 0, r, &mut cur, &mut out);
        }
        ops::py_get_iter(py_list_val(out))
    });

    let combinations_wr_fn = make_fn("combinations_with_replacement", |args, _| {
        if args.len() < 2 {
            return raise_exc(
                "TypeError",
                "combinations_with_replacement() requires iterable and r",
            );
        }
        let pool = collect_seq(args[0]);
        let r = as_i64(args[1]).unwrap_or(0).max(0) as usize;
        let mut out = Vec::new();
        let mut cur = Vec::with_capacity(r);
        fn gen_cwr(
            pool: &[PyVal],
            start: usize,
            r: usize,
            cur: &mut Vec<PyVal>,
            out: &mut Vec<PyVal>,
        ) {
            if cur.len() == r {
                out.push(py_tuple_val(cur.clone()));
                return;
            }
            for i in start..pool.len() {
                cur.push(pool[i]);
                gen_cwr(pool, i, r, cur, out);
                cur.pop();
            }
        }
        if r == 0 || !pool.is_empty() {
            gen_cwr(&pool, 0, r, &mut cur, &mut out);
        }
        ops::py_get_iter(py_list_val(out))
    });

    let pairwise_fn = make_fn("pairwise", |args, _| {
        let items = args.first().map_or_else(Vec::new, |&a| collect_seq(a));
        let out: Vec<PyVal> = items
            .windows(2)
            .map(|w| py_tuple_val(vec![w[0], w[1]]))
            .collect();
        ops::py_get_iter(py_list_val(out))
    });

    let batched_fn = make_fn("batched", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "batched() requires iterable and n");
        }
        let items = collect_seq(args[0]);
        let n = as_i64(args[1]).unwrap_or(1);
        if n < 1 {
            return raise_exc("ValueError", "n must be at least one");
        }
        let out: Vec<PyVal> = items
            .chunks(n as usize)
            .map(|c| py_tuple_val(c.to_vec()))
            .collect();
        ops::py_get_iter(py_list_val(out))
    });

    make_module(
        name,
        vec![
            ("count".to_owned(), count_fn),
            ("cycle".to_owned(), cycle_fn),
            ("repeat".to_owned(), repeat_fn),
            ("chain".to_owned(), chain_obj),
            ("islice".to_owned(), islice_fn),
            ("accumulate".to_owned(), accumulate_fn),
            ("takewhile".to_owned(), takewhile_fn),
            ("dropwhile".to_owned(), dropwhile_fn),
            ("filterfalse".to_owned(), filterfalse_fn),
            ("compress".to_owned(), compress_fn),
            ("starmap".to_owned(), starmap_fn),
            ("zip_longest".to_owned(), zip_longest_fn),
            ("groupby".to_owned(), groupby_fn),
            ("product".to_owned(), product_fn),
            ("permutations".to_owned(), permutations_fn),
            ("combinations".to_owned(), combinations_fn),
            (
                "combinations_with_replacement".to_owned(),
                combinations_wr_fn,
            ),
            ("pairwise".to_owned(), pairwise_fn),
            ("batched".to_owned(), batched_fn),
        ],
    )
}

// =========================================================================
// functools
// =========================================================================

fn wrap_memoized_fn(target: PyVal, maxsize: Option<usize>) -> PyVal {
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

fn bisect_impl(args: &[PyVal], kw: &[(String, PyVal)], right: bool) -> usize {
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

fn py_lt(a: PyVal, b: PyVal) -> bool {
    let r = ops::py_cmp(CMP_LT, a, b);
    if ops::has_exc() {
        false
    } else {
        ops::py_truthy(r)
    }
}

fn sift_down(heap: &mut [PyVal], startpos: usize, mut pos: usize) {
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

fn sift_up(heap: &mut [PyVal], mut pos: usize) {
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

fn read_list(v: PyVal) -> Option<Vec<PyVal>> {
    with_rt_mut(|rt| v.as_obj().and_then(|id| rt.list_to_vals(id)))
}

fn write_list(v: PyVal, new_xs: Vec<PyVal>) {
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
