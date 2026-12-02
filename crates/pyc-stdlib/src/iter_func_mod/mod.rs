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

mod func_ops;

#[allow(unused_imports)]
use func_ops::*;
pub(crate) use func_ops::{
    build_bisect_module, build_functools_module, build_heapq_module, build_operator_module,
};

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
