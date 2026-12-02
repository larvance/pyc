//! Math, time, functools, garbage-collection, weakref, and threading built-ins.

#[allow(unused_imports)]
use super::*;

pub(super) fn call_builtin_math_sys(
    id: BuiltinId,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> PyVal {
    match id {
        // Math builtins
        BuiltinId::MathSqrt => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if x < 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            PyVal::from_float(x.sqrt())
        }
        BuiltinId::MathSin => math_trig(args, f64::sin),
        BuiltinId::MathCos => math_trig(args, f64::cos),
        BuiltinId::MathTan => math_trig(args, f64::tan),
        BuiltinId::MathFabs => math_unary(args, f64::abs),
        BuiltinId::MathExp => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let r = x.exp();
            if x.is_finite() && r.is_infinite() {
                return crate::heap::raise_msg("OverflowError", "math range error");
            }
            PyVal::from_float(r)
        }
        BuiltinId::MathLog2 => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if x <= 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            PyVal::from_float(x.log2())
        }
        BuiltinId::MathLog10 => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if x <= 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            PyVal::from_float(x.log10())
        }
        BuiltinId::MathLog => {
            let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if x <= 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            if let Some(base) = args.get(1).and_then(|&v| crate::heap::as_f64(v)) {
                if base <= 0.0 {
                    return crate::heap::raise_msg("ValueError", "math domain error");
                }
                PyVal::from_float(x.log(base))
            } else {
                PyVal::from_float(x.ln())
            }
        }
        BuiltinId::MathFloor => math_floor_ceil(args, false),
        BuiltinId::MathCeil => math_floor_ceil(args, true),
        BuiltinId::MathPow => {
            if args.len() != 2 {
                return crate::heap::raise_msg("TypeError", "pow expected 2 arguments");
            }
            let Some(a) = crate::heap::as_f64(args[0]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let Some(b) = crate::heap::as_f64(args[1]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            if a == 0.0 && b < 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            if a < 0.0 && a.is_finite() && b.is_finite() && b.fract() != 0.0 {
                return crate::heap::raise_msg("ValueError", "math domain error");
            }
            let r = a.powf(b);
            if a.is_finite() && b.is_finite() && r.is_infinite() {
                return crate::heap::raise_msg("OverflowError", "math range error");
            }
            PyVal::from_float(r)
        }
        BuiltinId::MathHypot => {
            let mut max_val = 0.0f64;
            let mut has_inf = false;
            let mut has_nan = false;
            let mut coords = Vec::with_capacity(args.len());
            for &arg in args {
                let Some(v) = crate::heap::as_f64(arg) else {
                    return crate::heap::raise_msg("TypeError", "must be real number");
                };
                let av = v.abs();
                if av.is_infinite() {
                    has_inf = true;
                } else if av.is_nan() {
                    has_nan = true;
                } else if av > max_val {
                    max_val = av;
                }
                coords.push(av);
            }
            if has_inf {
                return PyVal::from_float(f64::INFINITY);
            }
            if has_nan {
                return PyVal::from_float(f64::NAN);
            }
            if coords.len() == 2 {
                return PyVal::from_float(coords[0].hypot(coords[1]));
            }
            if max_val == 0.0 {
                return PyVal::from_float(0.0);
            }
            let mut sum = 0.0f64;
            for c in coords {
                let sc = c / max_val;
                sum += sc * sc;
            }
            PyVal::from_float(max_val * sum.sqrt())
        }
        BuiltinId::MathFma => {
            if args.len() != 3 {
                return crate::heap::raise_msg("TypeError", "fma expected 3 arguments");
            }
            let Some(x) = crate::heap::as_f64(args[0]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let Some(y) = crate::heap::as_f64(args[1]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let Some(z) = crate::heap::as_f64(args[2]) else {
                return crate::heap::raise_msg("TypeError", "must be real number");
            };
            let r = x.mul_add(y, z);
            if r.is_nan() && !x.is_nan() && !y.is_nan() && !z.is_nan() {
                return crate::heap::raise_msg("ValueError", "invalid operation in fma");
            }
            if r.is_infinite() && x.is_finite() && y.is_finite() && z.is_finite() {
                return crate::heap::raise_msg("OverflowError", "overflow in fma");
            }
            PyVal::from_float(r)
        }
        BuiltinId::MathGcd => {
            let mut g = BigInt::zero();
            for &arg in args {
                let Some(bi) = crate::heap::as_bigint(arg) else {
                    return crate::heap::raise_msg("TypeError", "gcd() requires ints");
                };
                g = bigint_gcd(g, bi.abs());
            }
            crate::heap::make_bigint(g)
        }
        BuiltinId::MathFactorial => {
            let Some(n) = args.first().and_then(|&v| crate::heap::as_i64(v)) else {
                return crate::heap::raise_msg("TypeError", "factorial() requires int");
            };
            if n < 0 {
                return crate::heap::raise_msg(
                    "ValueError",
                    "factorial() not defined for negative values",
                );
            }
            let mut acc = BigInt::from(1);
            for k in 2..=n {
                acc *= k;
            }
            crate::heap::make_bigint(acc)
        }
        BuiltinId::MathIsNan => {
            let x = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            PyVal::from_bool(x.is_nan())
        }
        BuiltinId::MathIsInf => {
            let x = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            PyVal::from_bool(x.is_infinite())
        }
        BuiltinId::MathIsFinite => {
            let x = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            PyVal::from_bool(x.is_finite())
        }
        BuiltinId::TimePerfCounter => {
            thread_local! {
                static START: Instant = Instant::now();
            }
            let secs = START.with(|s| s.elapsed().as_secs_f64());
            PyVal::from_float(secs)
        }
        BuiltinId::TimeTime => {
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64());
            PyVal::from_float(secs)
        }
        BuiltinId::TimeSleep => {
            let secs = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            if secs > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(secs));
            }
            PyVal::NONE
        }
        BuiltinId::FunctoolsReduce => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "reduce() requires 2 or 3 args");
            }
            let func = args[0];
            let items = ops::collect_iterable(args[1]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let mut iter = items.into_iter();
            let mut acc = if let Some(&init) = args.get(2) {
                init
            } else if let Some(first) = iter.next() {
                first
            } else {
                return crate::heap::raise_msg(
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
        }
        // Phase 6: GC builtins
        BuiltinId::GcCollect => {
            let collected = gc::gc_collect();
            crate::heap::make_int(collected)
        }
        BuiltinId::GcEnable => {
            crate::heap::set_gc_enabled(true);
            PyVal::NONE
        }
        BuiltinId::GcDisable => {
            crate::heap::set_gc_enabled(false);
            PyVal::NONE
        }
        BuiltinId::GcIsEnabled => PyVal::from_bool(crate::heap::gc_is_enabled()),
        BuiltinId::GcGetCount => {
            let (_, _, live) = crate::arena::aggregate_stats();
            let a = crate::heap::make_int(crate::arena::allocs_since_gc() as i64);
            let b = crate::heap::make_int(live as i64);
            let c = crate::heap::make_int(crate::arena::total_slot_capacity() as i64);
            crate::heap::alloc(PyObject::Tuple(vec![a, b, c]))
        }
        BuiltinId::GcGetStats => {
            let (_, freed, live) = crate::arena::aggregate_stats();
            let k_col = crate::heap::make_str("collections");
            let v_col = crate::heap::make_int(crate::heap::gc_collections() as i64);
            let k_cld = crate::heap::make_str("collected");
            let v_cld = crate::heap::make_int(crate::heap::gc_collected() as i64);
            let k_live = crate::heap::make_str("live_objects");
            let v_live = crate::heap::make_int(live as i64);
            let k_slots = crate::heap::make_str("slots");
            let v_slots = crate::heap::make_int(crate::arena::total_slot_capacity() as i64);
            let k_freed = crate::heap::make_str("freed");
            let v_freed = crate::heap::make_int(freed as i64);
            let d = crate::heap::make_dict_fast(vec![
                (k_col, v_col),
                (k_cld, v_cld),
                (k_live, v_live),
                (k_slots, v_slots),
                (k_freed, v_freed),
            ]);
            crate::heap::make_list(vec![d])
        }
        // Phase 6: Weakref
        BuiltinId::WeakRefNew => {
            let Some(&target) = args.first() else {
                return crate::heap::raise_msg("TypeError", "ref() expected at least 1 argument");
            };
            if let Some(wr) = crate::hooks::try_foreign_weakref(target, args.get(1).copied()) {
                return wr;
            }
            gc::make_weakref(target)
        }
        // Phase 6: Threading & queue
        BuiltinId::ThreadingThread => threading::make_thread(args, kw),
        BuiltinId::ThreadingLock => threading::make_lock(false),
        BuiltinId::ThreadingRLock => threading::make_lock(true),
        BuiltinId::ThreadingEvent => threading::make_event(),
        BuiltinId::ThreadingCurrentIdent => crate::heap::make_int(i64::from(current_tid())),
        BuiltinId::QueueNew => threading::make_queue(),
        _ => PyVal::NONE,
    }
}

fn math_unary(args: &[PyVal], f: fn(f64) -> f64) -> PyVal {
    let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
        return crate::heap::raise_msg("TypeError", "must be real number");
    };
    PyVal::from_float(f(x))
}

fn math_trig(args: &[PyVal], f: fn(f64) -> f64) -> PyVal {
    let Some(x) = args.first().and_then(|&v| crate::heap::as_f64(v)) else {
        return crate::heap::raise_msg("TypeError", "must be real number");
    };
    if x.is_infinite() {
        return crate::heap::raise_msg("ValueError", "math domain error");
    }
    PyVal::from_float(f(x))
}

fn math_floor_ceil(args: &[PyVal], is_ceil: bool) -> PyVal {
    let Some(&v) = args.first() else {
        return crate::heap::raise_msg("TypeError", "expected 1 argument");
    };
    if let Some(i) = v.as_inline_int() {
        return crate::heap::make_int(i);
    }
    if let Some(b) = v.as_bool() {
        return crate::heap::make_int(i64::from(b));
    }
    if let Some(oid) = v.as_obj()
        && let Some(bi) = crate::arena::with_obj(oid, |o| match o {
            PyObject::BigInt(n) => Some(n.clone()),
            _ => None,
        })
        .flatten()
    {
        return crate::heap::make_bigint(bi);
    }
    let Some(x) = crate::heap::as_f64(v) else {
        return crate::heap::raise_msg("TypeError", "must be real number");
    };
    if x.is_nan() {
        return crate::heap::raise_msg("ValueError", "cannot convert float NaN to integer");
    }
    if x.is_infinite() {
        return crate::heap::raise_msg("OverflowError", "cannot convert float infinity to integer");
    }
    let r = if is_ceil { x.ceil() } else { x.floor() };
    if r.abs() < 9_007_199_254_740_992.0 {
        return crate::heap::make_int(r as i64);
    }
    let bits = r.to_bits();
    let neg = (bits >> 63) != 0;
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023 - 52;
    let mant = (bits & 0x000f_ffff_ffff_ffff) | (1u64 << 52);
    let mut bi = BigInt::from(mant);
    if exp >= 0 {
        bi <<= exp as usize;
    } else {
        bi >>= (-exp) as usize;
    }
    if neg {
        bi = -bi;
    }
    crate::heap::make_bigint(bi)
}

fn bigint_gcd(mut a: BigInt, mut b: BigInt) -> BigInt {
    while !b.is_zero() {
        let r = &a % &b;
        a = b;
        b = r;
    }
    a
}
