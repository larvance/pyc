//! `random`, `csv`, `string`, `copy`, and `fractions` modules.

#[allow(unused_imports)]
use super::*;

pub(super) struct Prng(pub(super) u64);

impl Prng {
    pub(super) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(super) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

pub(crate) fn build_random_module(name: &str) -> PyVal {
    let state = Arc::new(Mutex::new(Prng(0x1234_5678_9abc_def0)));

    let s = Arc::clone(&state);
    let seed_fn = make_fn("seed", move |args, _| {
        let seed_v = match args.first() {
            Some(&v) if !v.is_none() => as_i64(v).map_or_else(
                || {
                    let st = fmt::py_str(v);
                    st.bytes().fold(0xcbf2_9ce4_8422_2325u64, |acc, b| {
                        (acc ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3)
                    })
                },
                |n| n as u64,
            ),
            _ => std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(42, |d| d.as_nanos() as u64),
        };
        if let Ok(mut g) = s.lock() {
            g.0 = seed_v;
        }
        PyVal::NONE
    });

    let s = Arc::clone(&state);
    let random_fn = make_fn("random", move |_, _| {
        let v = s.lock().map_or(0.0, |mut g| g.next_f64());
        PyVal::from_float(v)
    });

    let s = Arc::clone(&state);
    let randint_fn = make_fn("randint", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "randint() requires a and b");
        }
        let a = as_i64(args[0]).unwrap_or(0);
        let b = as_i64(args[1]).unwrap_or(0);
        if a > b {
            return raise_exc("ValueError", "empty range for randint()");
        }
        let span = (b - a) as u64 + 1;
        let r = s.lock().map_or(0, |mut g| g.next_u64() % span);
        py_int_val(a + r as i64)
    });

    let s = Arc::clone(&state);
    let uniform_fn = make_fn("uniform", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "uniform() requires a and b");
        }
        let a = as_f64(args[0]).unwrap_or(0.0);
        let b = as_f64(args[1]).unwrap_or(1.0);
        let u = s.lock().map_or(0.0, |mut g| g.next_f64());
        PyVal::from_float(a + (b - a) * u)
    });

    let s = Arc::clone(&state);
    let choice_fn = make_fn("choice", move |args, _| {
        let seq = args.first().map_or_else(Vec::new, |&a| collect_seq(a));
        if seq.is_empty() {
            return raise_exc("IndexError", "Cannot choose from an empty sequence");
        }
        let idx = s
            .lock()
            .map_or(0, |mut g| (g.next_u64() as usize) % seq.len());
        seq[idx]
    });

    let s = Arc::clone(&state);
    let shuffle_fn = make_fn("shuffle", move |args, _| {
        let Some(&lst) = args.first() else {
            return PyVal::NONE;
        };
        let Some(id) = lst.as_obj() else {
            return PyVal::NONE;
        };
        pyc_rt::heap::list_widen_dyn(id);
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PyObject::List(pl) = o
                && let pyc_rt::ListStorage::Dyn(xs) = &mut pl.storage
                && let Ok(mut g) = s.lock()
            {
                for i in (1..xs.len()).rev() {
                    let j = (g.next_u64() as usize) % (i + 1);
                    xs.swap(i, j);
                }
            }
        });
        PyVal::NONE
    });

    let s = Arc::clone(&state);
    let sample_fn = make_fn("sample", move |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sample() requires population and k");
        }
        let mut pool = collect_seq(args[0]);
        let k = as_i64(args[1]).unwrap_or(0).max(0) as usize;
        if k > pool.len() {
            return raise_exc("ValueError", "Sample larger than population");
        }
        let mut out = Vec::with_capacity(k);
        if let Ok(mut g) = s.lock() {
            for _ in 0..k {
                let idx = (g.next_u64() as usize) % pool.len();
                out.push(pool.swap_remove(idx));
            }
        }
        py_list_val(out)
    });

    make_module(
        name,
        vec![
            ("seed".to_owned(), seed_fn),
            ("random".to_owned(), random_fn),
            ("randint".to_owned(), randint_fn),
            ("uniform".to_owned(), uniform_fn),
            ("choice".to_owned(), choice_fn),
            ("shuffle".to_owned(), shuffle_fn),
            ("sample".to_owned(), sample_fn),
        ],
    )
}

// =========================================================================
// csv, string, copy, fractions, enum, dataclasses
// =========================================================================

pub(crate) fn build_csv_module() -> PyVal {
    let reader_fn = make_fn("reader", |args, kw| {
        let lines = args.first().map_or_else(Vec::new, |&a| collect_seq(a));
        let delim =
            kw_get(kw, "delimiter").map_or(',', |v| fmt::py_str(v).chars().next().unwrap_or(','));
        let mut rows = Vec::new();
        for lv in lines {
            let line = fmt::py_str(lv);
            let line = line.trim_end_matches(['\r', '\n']);
            let mut fields = Vec::new();
            let mut cur = String::new();
            let mut in_quotes = false;
            let chars: Vec<char> = line.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                let c = chars[i];
                if in_quotes {
                    if c == '"' {
                        if chars.get(i + 1) == Some(&'"') {
                            cur.push('"');
                            i += 2;
                            continue;
                        }
                        in_quotes = false;
                    } else {
                        cur.push(c);
                    }
                } else if c == '"' && cur.is_empty() {
                    in_quotes = true;
                } else if c == delim {
                    fields.push(py_str_val(std::mem::take(&mut cur)));
                } else {
                    cur.push(c);
                }
                i += 1;
            }
            fields.push(py_str_val(cur));
            rows.push(py_list_val(fields));
        }
        ops::py_get_iter(py_list_val(rows))
    });

    let writer_fn = make_fn("writer", |args, kw| {
        let fp = args.first().copied().unwrap_or(PyVal::NONE);
        let delim = kw_get(kw, "delimiter").map_or_else(|| ",".to_owned(), fmt::py_str);
        let d1 = delim.clone();
        let writerow = make_fn("writerow", move |wargs, _| {
            let items = wargs.first().map_or_else(Vec::new, |&a| collect_seq(a));
            let cells: Vec<String> = items
                .into_iter()
                .map(|x| {
                    let s = fmt::py_str(x);
                    if s.contains(&d1) || s.contains('"') || s.contains('\n') {
                        format!("\"{}\"", s.replace('"', "\"\""))
                    } else {
                        s
                    }
                })
                .collect();
            let line = format!("{}\r\n", cells.join(&d1));
            let wm = ops::py_getattr(fp, "write");
            ops::call_value(wm, &[py_str_val(line)], &[])
        });
        let writerows = make_fn("writerows", move |wargs, _| {
            for row in wargs.first().map_or_else(Vec::new, |&a| collect_seq(a)) {
                let _ = ops::call_value(writerow, &[row], &[]);
            }
            PyVal::NONE
        });
        make_native_obj(
            "writer",
            vec![
                ("writerow".to_owned(), writerow),
                ("writerows".to_owned(), writerows),
            ],
        )
    });

    make_module(
        "csv",
        vec![
            ("reader".to_owned(), reader_fn),
            ("writer".to_owned(), writer_fn),
        ],
    )
}

pub(crate) fn build_string_module() -> PyVal {
    let lower = "abcdefghijklmnopqrstuvwxyz";
    let upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let digits = "0123456789";
    let punct = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    let ws = " \t\n\r\x0b\x0c";
    make_module(
        "string",
        vec![
            ("ascii_lowercase".to_owned(), py_str_val(lower)),
            ("ascii_uppercase".to_owned(), py_str_val(upper)),
            (
                "ascii_letters".to_owned(),
                py_str_val(format!("{lower}{upper}")),
            ),
            ("digits".to_owned(), py_str_val(digits)),
            ("hexdigits".to_owned(), py_str_val("0123456789abcdefABCDEF")),
            ("octdigits".to_owned(), py_str_val("01234567")),
            ("punctuation".to_owned(), py_str_val(punct)),
            ("whitespace".to_owned(), py_str_val(ws)),
            (
                "printable".to_owned(),
                py_str_val(format!("{digits}{lower}{upper}{punct}{ws}")),
            ),
        ],
    )
}

pub(super) fn deep_clone_val(v: PyVal) -> PyVal {
    enum Kind {
        Leaf,
        List(Vec<PyVal>),
        Tuple(Vec<PyVal>),
        Dict(Vec<(PyVal, PyVal)>),
        Set(Vec<PyVal>),
    }
    let k = with_rt_mut(|rt| {
        let Some(id) = v.as_obj() else {
            return Kind::Leaf;
        };
        if pyc_rt::arena::with_obj(id, |o| matches!(o, PyObject::List(_))).unwrap_or(false) {
            return Kind::List(rt.list_to_vals(id).unwrap_or_default());
        }
        (pyc_rt::arena::with_obj(id, |__o| match __o {
            PyObject::Tuple(xs) => Kind::Tuple(xs.clone()),
            PyObject::Dict(d) => Kind::Dict(d.pairs_vec()),
            PyObject::Set(s) => Kind::Set(s.items_vec()),
            _ => Kind::Leaf,
        }))
        .unwrap_or(Kind::Leaf)
    });
    match k {
        Kind::Leaf => v,
        Kind::List(xs) => py_list_val(xs.into_iter().map(deep_clone_val).collect()),
        Kind::Tuple(xs) => py_tuple_val(xs.into_iter().map(deep_clone_val).collect()),
        Kind::Dict(ps) => py_dict_val(
            ps.into_iter()
                .map(|(dk, dv)| (deep_clone_val(dk), deep_clone_val(dv)))
                .collect(),
        ),
        Kind::Set(xs) => {
            let cloned: Vec<PyVal> = xs.into_iter().map(deep_clone_val).collect();
            pyc_rt::dict_storage::alloc_set_from_items(cloned)
        }
    }
}

pub(crate) fn build_copy_module() -> PyVal {
    let copy_fn = make_fn("copy", |a, _| {
        let Some(&v) = a.first() else {
            return PyVal::NONE;
        };
        let Some(id) = v.as_obj() else { return v };
        match pyc_rt::arena::snap(id) {
            Some(PyObject::List(xs)) => pyc_rt::heap::alloc(PyObject::List(xs)),
            Some(PyObject::Dict(d)) => pyc_rt::heap::alloc(PyObject::Dict(d)),
            Some(PyObject::Set(s)) => pyc_rt::heap::alloc(PyObject::Set(s)),
            _ => v,
        }
    });
    let deepcopy_fn = make_fn("deepcopy", |a, _| {
        a.first().map_or(PyVal::NONE, |&v| deep_clone_val(v))
    });
    make_module(
        "copy",
        vec![
            ("copy".to_owned(), copy_fn),
            ("deepcopy".to_owned(), deepcopy_fn),
        ],
    )
}

pub(super) fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

pub(super) fn make_fraction(mut num: i64, mut den: i64) -> PyVal {
    if den == 0 {
        return raise_exc("ZeroDivisionError", "Fraction(n, 0)");
    }
    if den < 0 {
        num = -num;
        den = -den;
    }
    let g = gcd_i64(num, den);
    num /= g;
    den /= g;

    let extract = |v: PyVal| -> Option<(i64, i64)> {
        if let Some(i) = as_i64(v) {
            return Some((i, 1));
        }
        let n = ops::py_getattr(v, "numerator");
        if ops::has_exc() {
            ops::clear_exc();
            return None;
        }
        let d = ops::py_getattr(v, "denominator");
        if ops::has_exc() {
            ops::clear_exc();
            return None;
        }
        Some((as_i64(n)?, as_i64(d)?))
    };

    let add = make_fn("__add__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return with_rt(|rt| rt.not_implemented);
        };
        make_fraction(num * od + on * den, den * od)
    });
    let sub = make_fn("__sub__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return with_rt(|rt| rt.not_implemented);
        };
        make_fraction(num * od - on * den, den * od)
    });
    let mul = make_fn("__mul__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return with_rt(|rt| rt.not_implemented);
        };
        make_fraction(num * on, den * od)
    });
    let div = make_fn("__truediv__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return with_rt(|rt| rt.not_implemented);
        };
        make_fraction(num * od, den * on)
    });
    let eq = make_fn("__eq__", move |a, _| {
        let Some((on, od)) = a.first().and_then(|&v| extract(v)) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(num * od == on * den)
    });
    let str_fn = make_fn("__str__", move |_, _| {
        if den == 1 {
            py_str_val(format!("{num}"))
        } else {
            py_str_val(format!("{num}/{den}"))
        }
    });
    let repr_fn = make_fn("__repr__", move |_, _| {
        py_str_val(format!("Fraction({num}, {den})"))
    });
    make_native_obj(
        "Fraction",
        vec![
            ("numerator".to_owned(), py_int_val(num)),
            ("denominator".to_owned(), py_int_val(den)),
            ("__add__".to_owned(), add),
            ("__sub__".to_owned(), sub),
            ("__mul__".to_owned(), mul),
            ("__truediv__".to_owned(), div),
            ("__eq__".to_owned(), eq),
            ("__str__".to_owned(), str_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
    )
}

pub(crate) fn build_fractions_module() -> PyVal {
    let frac = make_fn("Fraction", |args, _| {
        let num = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
        let den = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(1);
        make_fraction(num, den)
    });
    make_module("fractions", vec![("Fraction".to_owned(), frac)])
}
