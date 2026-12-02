//! IBM General Decimal Arithmetic / IEEE 754-2008 (`decimal`).

#[allow(unused_imports)]
use super::*;

pub(super) const R_CEILING: &str = "ROUND_CEILING";
pub(super) const R_DOWN: &str = "ROUND_DOWN";
pub(super) const R_FLOOR: &str = "ROUND_FLOOR";
pub(super) const R_HALF_DOWN: &str = "ROUND_HALF_DOWN";
pub(super) const R_HALF_EVEN: &str = "ROUND_HALF_EVEN";
pub(super) const R_HALF_UP: &str = "ROUND_HALF_UP";
pub(super) const R_UP: &str = "ROUND_UP";
pub(super) const R_05UP: &str = "ROUND_05UP";

#[derive(Clone, Debug)]
pub(super) struct DecContext {
    pub(super) prec: usize,
    pub(super) rounding: String,
}

impl Default for DecContext {
    fn default() -> Self {
        Self {
            prec: 28,
            rounding: R_HALF_EVEN.to_owned(),
        }
    }
}

thread_local! {
    pub(super) static DEC_CTX: RefCell<Arc<Mutex<DecContext>>> =
        RefCell::new(Arc::new(Mutex::new(DecContext::default())));
}

pub(super) fn current_dec_ctx() -> DecContext {
    DEC_CTX.with(|c| {
        c.borrow()
            .lock()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_default()
    })
}

#[derive(Clone, Debug)]
pub(super) enum DecNum {
    Finite { neg: bool, coeff: BigUint, exp: i64 },
    Inf { neg: bool },
    NaN,
}

pub(super) fn pow10(n: usize) -> BigUint {
    BigUint::from(10u32).pow(n as u32)
}

pub(super) fn count_digits(n: &BigUint) -> usize {
    if n.is_zero() {
        1
    } else {
        n.to_str_radix(10).len()
    }
}

pub(super) fn parse_decimal_str(raw: &str) -> Result<DecNum, String> {
    let mut s = raw.trim().replace('_', "");
    if s.is_empty() {
        return Err(format!("Invalid literal for Decimal: '{raw}'"));
    }
    let mut neg = false;
    if let Some(r) = s.strip_prefix('-') {
        neg = true;
        s = r.to_owned();
    } else if let Some(r) = s.strip_prefix('+') {
        s = r.to_owned();
    }
    let low = s.to_ascii_lowercase();
    if low == "inf" || low == "infinity" {
        return Ok(DecNum::Inf { neg });
    }
    if low == "nan" || low == "snan" {
        return Ok(DecNum::NaN);
    }
    let (mant, exp_part) = match s.find(['e', 'E']) {
        Some(pos) => (&s[..pos], Some(&s[pos + 1..])),
        None => (s.as_str(), None),
    };
    let explicit_exp = if let Some(es) = exp_part {
        es.parse::<i64>()
            .map_err(|_| format!("Invalid literal for Decimal: '{raw}'"))?
    } else {
        0
    };
    let (digits_str, frac_len) = match mant.split_once('.') {
        Some((i_part, f_part)) => (format!("{i_part}{f_part}"), f_part.len() as i64),
        None => (mant.to_owned(), 0i64),
    };
    if digits_str.is_empty() || !digits_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("Invalid literal for Decimal: '{raw}'"));
    }
    let coeff = BigUint::parse_bytes(digits_str.as_bytes(), 10)
        .ok_or_else(|| format!("Invalid literal for Decimal: '{raw}'"))?;
    Ok(DecNum::Finite {
        neg,
        coeff,
        exp: explicit_exp - frac_len,
    })
}

pub(super) fn should_round_up(
    neg: bool,
    q: &BigUint,
    rem: &BigUint,
    div: &BigUint,
    mode: &str,
) -> bool {
    if rem.is_zero() {
        return false;
    }
    match mode {
        R_DOWN => false,
        R_UP => true,
        R_CEILING => !neg,
        R_FLOOR => neg,
        R_HALF_UP => {
            let twice = rem << 1usize;
            twice >= *div
        }
        R_HALF_DOWN => {
            let twice = rem << 1usize;
            twice > *div
        }
        R_HALF_EVEN => {
            let twice = rem << 1usize;
            if twice > *div {
                true
            } else if twice < *div {
                false
            } else {
                // Tie -> round to even last digit!
                !(q % 2u32).is_zero()
            }
        }
        R_05UP => {
            let last = (q % 10u32).to_u32().unwrap_or(0);
            last == 0 || last == 5
        }
        _ => {
            let twice = rem << 1usize;
            twice > *div || (twice == *div && !(q % 2u32).is_zero())
        }
    }
}

impl DecNum {
    pub(super) fn round_to_prec(self, prec: usize, mode: &str) -> Self {
        let Self::Finite { neg, coeff, exp } = self else {
            return self;
        };
        let digits = count_digits(&coeff);
        if digits <= prec {
            return Self::Finite { neg, coeff, exp };
        }
        let drop = digits - prec;
        let div = pow10(drop);
        let q = &coeff / &div;
        let rem = &coeff % &div;
        let mut out_q = if should_round_up(neg, &q, &rem, &div, mode) {
            q + BigUint::one()
        } else {
            q
        };
        let mut out_exp = exp + drop as i64;
        if count_digits(&out_q) > prec {
            out_q /= 10u32;
            out_exp += 1;
        }
        Self::Finite {
            neg,
            coeff: out_q,
            exp: out_exp,
        }
    }

    pub(super) fn quantize(&self, target_exp: i64, mode: &str) -> Result<Self, &'static str> {
        let Self::Finite { neg, coeff, exp } = self else {
            return Err("quantize on non-finite Decimal");
        };
        if *exp == target_exp {
            return Ok(self.clone());
        }
        if *exp > target_exp {
            let shift = (*exp - target_exp) as usize;
            return Ok(Self::Finite {
                neg: *neg,
                coeff: coeff * pow10(shift),
                exp: target_exp,
            });
        }
        let drop = (target_exp - *exp) as usize;
        let div = pow10(drop);
        let q = coeff / &div;
        let rem = coeff % &div;
        let out_q = if should_round_up(*neg, &q, &rem, &div, mode) {
            q + BigUint::one()
        } else {
            q
        };
        Ok(Self::Finite {
            neg: *neg,
            coeff: out_q,
            exp: target_exp,
        })
    }

    pub(super) fn normalize(&self) -> Self {
        let Self::Finite { neg, coeff, exp } = self else {
            return self.clone();
        };
        if coeff.is_zero() {
            return Self::Finite {
                neg: *neg,
                coeff: BigUint::zero(),
                exp: 0,
            };
        }
        let mut c = coeff.clone();
        let mut e = *exp;
        while (&c % 10u32).is_zero() {
            c /= 10u32;
            e += 1;
        }
        Self::Finite {
            neg: *neg,
            coeff: c,
            exp: e,
        }
    }

    pub(super) fn to_signed(&self) -> Option<(BigInt, i64)> {
        match self {
            Self::Finite { neg, coeff, exp } => {
                let sign = if *neg && !coeff.is_zero() {
                    Sign::Minus
                } else {
                    Sign::Plus
                };
                Some((BigInt::from_biguint(sign, coeff.clone()), *exp))
            }
            _ => None,
        }
    }

    pub(super) fn add_impl(&self, other: &Self, ctx: &DecContext) -> Result<Self, &'static str> {
        match (self, other) {
            (Self::NaN, _) | (_, Self::NaN) => Ok(Self::NaN),
            (Self::Inf { neg: a }, Self::Inf { neg: b }) => {
                if a == b {
                    Ok(Self::Inf { neg: *a })
                } else {
                    Err("InvalidOperation")
                }
            }
            (Self::Inf { neg }, _) | (_, Self::Inf { neg }) => Ok(Self::Inf { neg: *neg }),
            (
                Self::Finite {
                    neg: na,
                    coeff: ca,
                    exp: ea,
                },
                Self::Finite {
                    neg: nb,
                    coeff: cb,
                    exp: eb,
                },
            ) => {
                let min_e = (*ea).min(*eb);
                let sa = BigInt::from_biguint(
                    if *na && !ca.is_zero() {
                        Sign::Minus
                    } else {
                        Sign::Plus
                    },
                    ca * pow10((*ea - min_e) as usize),
                );
                let sb = BigInt::from_biguint(
                    if *nb && !cb.is_zero() {
                        Sign::Minus
                    } else {
                        Sign::Plus
                    },
                    cb * pow10((*eb - min_e) as usize),
                );
                let sum = sa + sb;
                let neg = if sum.is_zero() {
                    *na && *nb || (ctx.rounding == R_FLOOR && (*na || *nb))
                } else {
                    sum.is_negative()
                };
                let mag = sum.magnitude().clone();
                Ok(Self::Finite {
                    neg,
                    coeff: mag,
                    exp: min_e,
                }
                .round_to_prec(ctx.prec, &ctx.rounding))
            }
        }
    }

    pub(super) fn neg_val(&self) -> Self {
        match self {
            Self::Finite { neg, coeff, exp } => Self::Finite {
                neg: !neg,
                coeff: coeff.clone(),
                exp: *exp,
            },
            Self::Inf { neg } => Self::Inf { neg: !neg },
            Self::NaN => Self::NaN,
        }
    }

    pub(super) fn mul_impl(&self, other: &Self, ctx: &DecContext) -> Result<Self, &'static str> {
        match (self, other) {
            (Self::NaN, _) | (_, Self::NaN) => Ok(Self::NaN),
            (Self::Inf { neg: a }, Self::Finite { neg: b, coeff, .. })
            | (Self::Finite { neg: b, coeff, .. }, Self::Inf { neg: a }) => {
                if coeff.is_zero() {
                    Err("InvalidOperation")
                } else {
                    Ok(Self::Inf { neg: *a ^ *b })
                }
            }
            (Self::Inf { neg: a }, Self::Inf { neg: b }) => Ok(Self::Inf { neg: *a ^ *b }),
            (
                Self::Finite {
                    neg: na,
                    coeff: ca,
                    exp: ea,
                },
                Self::Finite {
                    neg: nb,
                    coeff: cb,
                    exp: eb,
                },
            ) => Ok(Self::Finite {
                neg: *na ^ *nb,
                coeff: ca * cb,
                exp: *ea + *eb,
            }
            .round_to_prec(ctx.prec, &ctx.rounding)),
        }
    }

    pub(super) fn div_impl(&self, other: &Self, ctx: &DecContext) -> Result<Self, &'static str> {
        match (self, other) {
            (Self::NaN, _) | (_, Self::NaN) => Ok(Self::NaN),
            (Self::Finite { coeff: cb, .. }, Self::Finite { coeff: ca, .. }) if ca.is_zero() => {
                if cb.is_zero() {
                    Err("InvalidOperation")
                } else {
                    Err("DivisionByZero")
                }
            }
            (
                Self::Finite {
                    neg: na,
                    coeff: ca,
                    exp: ea,
                },
                Self::Finite {
                    neg: nb,
                    coeff: cb,
                    exp: eb,
                },
            ) => {
                let neg = *na ^ *nb;
                if ca.is_zero() {
                    return Ok(Self::Finite {
                        neg,
                        coeff: BigUint::zero(),
                        exp: *ea - *eb,
                    });
                }
                // Compute quotient with `ctx.prec` significant digits + exact remainder rounding.
                let da = count_digits(ca) as i64;
                let db = count_digits(cb) as i64;
                let mut shift = (ctx.prec as i64) + db - da;
                if shift < 0 {
                    shift = 0;
                }
                let mut num = ca * pow10(shift as usize);
                let mut q = &num / cb;
                let mut rem = &num % cb;
                // Ensure `q` has at least `ctx.prec` digits when remainder is non-zero.
                while !rem.is_zero() && count_digits(&q) < ctx.prec {
                    shift += 1;
                    num *= 10u32;
                    q = &num / cb;
                    rem = &num % cb;
                }
                let mut exp = *ea - *eb - shift;
                // Trim excess digits above `ctx.prec` cleanly, keeping remainder sticky.
                while count_digits(&q) > ctx.prec {
                    let tail = &q % 10u32;
                    q /= 10u32;
                    if !tail.is_zero() || !rem.is_zero() {
                        // Scale up for exact rounding on final digit drop.
                        rem = tail * cb + rem;
                        let div = cb * 10u32;
                        if count_digits(&q) == ctx.prec {
                            if should_round_up(neg, &q, &rem, &div, &ctx.rounding) {
                                q += BigUint::one();
                            }
                            exp += 1;
                            if count_digits(&q) > ctx.prec {
                                q /= 10u32;
                                exp += 1;
                            }
                            return Ok(Self::Finite { neg, coeff: q, exp });
                        }
                    }
                    exp += 1;
                }
                if !rem.is_zero() && should_round_up(neg, &q, &rem, cb, &ctx.rounding) {
                    q += BigUint::one();
                    if count_digits(&q) > ctx.prec {
                        q /= 10u32;
                        exp += 1;
                    }
                } else if rem.is_zero() {
                    // Exact quotient: strip trailing zeros back toward preferred exponent `ea - eb`.
                    let pref_exp = *ea - *eb;
                    while exp < pref_exp && (&q % 10u32).is_zero() {
                        q /= 10u32;
                        exp += 1;
                    }
                }
                Ok(Self::Finite { neg, coeff: q, exp })
            }
            _ => Err("InvalidOperation"),
        }
    }

    pub(super) fn sqrt_impl(&self, ctx: &DecContext) -> Result<Self, &'static str> {
        let Self::Finite { neg, coeff, exp } = self else {
            return Err("InvalidOperation");
        };
        if coeff.is_zero() {
            return Ok(Self::Finite {
                neg: *neg,
                coeff: BigUint::zero(),
                exp: exp.div_euclid(2),
            });
        }
        if *neg {
            return Err("InvalidOperation");
        }
        // Scale so exponent is even and we have >= 2*(prec+2) digits for exact rounding.
        let extra = (ctx.prec + 4) * 2;
        let cur_digits = count_digits(coeff);
        let mut scale = extra.saturating_sub(cur_digits);
        if ((*exp - scale as i64) & 1) != 0 {
            scale += 1;
        }
        let scaled = coeff * pow10(scale);
        let out_exp = (*exp - scale as i64) / 2;
        // Exact integer square root via Newton-Raphson.
        let mut x = pow10(count_digits(&scaled).div_ceil(2));
        loop {
            let next = (&x + &scaled / &x) >> 1usize;
            if next >= x {
                break;
            }
            x = next;
        }
        let exact = &x * &x == scaled;
        let res = Self::Finite {
            neg: false,
            coeff: x,
            exp: out_exp,
        }
        .round_to_prec(ctx.prec, &ctx.rounding);
        if exact { Ok(res.normalize()) } else { Ok(res) }
    }

    pub(super) fn cmp_num(&self, other: &Self) -> Option<std::cmp::Ordering> {
        match (self, other) {
            (Self::NaN, _) | (_, Self::NaN) => None,
            (Self::Inf { neg: a }, Self::Inf { neg: b }) => Some(b.cmp(a)),
            (Self::Inf { neg }, _) => Some(if *neg {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }),
            (_, Self::Inf { neg }) => Some(if *neg {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            }),
            (Self::Finite { .. }, Self::Finite { .. }) => {
                let (sa, ea) = self.to_signed()?;
                let (sb, eb) = other.to_signed()?;
                if sa.is_zero() && sb.is_zero() {
                    return Some(std::cmp::Ordering::Equal);
                }
                let min_e = ea.min(eb);
                let la = sa * BigInt::from(pow10((ea - min_e) as usize));
                let lb = sb * BigInt::from(pow10((eb - min_e) as usize));
                Some(la.cmp(&lb))
            }
        }
    }

    pub(super) fn format_str(&self) -> String {
        match self {
            Self::NaN => "NaN".to_owned(),
            Self::Inf { neg } => {
                if *neg {
                    "-Infinity".to_owned()
                } else {
                    "Infinity".to_owned()
                }
            }
            Self::Finite { neg, coeff, exp } => {
                let sign = if *neg { "-" } else { "" };
                let digits = coeff.to_str_radix(10);
                let adj = *exp + (digits.len() as i64) - 1;
                if *exp <= 0 && adj >= -6 {
                    if *exp == 0 {
                        return format!("{sign}{digits}");
                    }
                    let frac_len = (-*exp) as usize;
                    if digits.len() > frac_len {
                        let split = digits.len() - frac_len;
                        format!("{sign}{}.{}", &digits[..split], &digits[split..])
                    } else {
                        let zeros = "0".repeat(frac_len - digits.len());
                        format!("{sign}0.{zeros}{digits}")
                    }
                } else {
                    let mant = if digits.len() == 1 {
                        digits
                    } else {
                        format!("{}.{}", &digits[..1], &digits[1..])
                    };
                    if adj >= 0 {
                        format!("{sign}{mant}E+{adj}")
                    } else {
                        format!("{sign}{mant}E{adj}")
                    }
                }
            }
        }
    }
}

pub(super) fn coerce_decimal(v: PyVal) -> Option<DecNum> {
    if let Some(d) = extract_payload::<DecNum>(v) {
        return Some((*d).clone());
    }
    if let Some(i) = as_i64(v) {
        return Some(DecNum::Finite {
            neg: i < 0,
            coeff: BigUint::from(i.unsigned_abs()),
            exp: 0,
        });
    }
    if let Some(oid) = v.as_obj() {
        let bi_opt = pyc_rt::arena::with_obj(oid, |o| match o {
            PyObject::BigInt(bi) => Some(bi.clone()),
            _ => None,
        })
        .flatten();
        if let Some(bi) = bi_opt {
            return Some(DecNum::Finite {
                neg: bi.is_negative(),
                coeff: bi.magnitude().clone(),
                exp: 0,
            });
        }
    }
    None
}

pub(super) fn wrap_decimal(d: DecNum) -> PyVal {
    let d_arc = Arc::new(d);

    let d1 = Arc::clone(&d_arc);
    let str_fn = make_fn("__str__", move |_, _| py_str_val(d1.format_str()));
    let d2 = Arc::clone(&d_arc);
    let repr_fn = make_fn("__repr__", move |_, _| {
        py_str_val(format!("Decimal('{}')", d2.format_str()))
    });
    let d3 = Arc::clone(&d_arc);
    let bool_fn = make_fn("__bool__", move |_, _| {
        let nz = match &*d3 {
            DecNum::Finite { coeff, .. } => !coeff.is_zero(),
            _ => true,
        };
        PyVal::from_bool(nz)
    });
    let d4 = Arc::clone(&d_arc);
    let neg_fn = make_fn("__neg__", move |_, _| wrap_decimal(d4.neg_val()));
    let d5 = Arc::clone(&d_arc);
    let pos_fn = make_fn("__pos__", move |_, _| wrap_decimal((*d5).clone()));
    let d6 = Arc::clone(&d_arc);
    let abs_fn = make_fn("__abs__", move |_, _| match &*d6 {
        DecNum::Finite { coeff, exp, .. } => wrap_decimal(DecNum::Finite {
            neg: false,
            coeff: coeff.clone(),
            exp: *exp,
        }),
        DecNum::Inf { .. } => wrap_decimal(DecNum::Inf { neg: false }),
        DecNum::NaN => wrap_decimal(DecNum::NaN),
    });

    let bin = |op: &'static str, d_c: Arc<DecNum>, swap: bool| {
        make_fn(op, move |args, _| {
            let Some(other) = args.first().and_then(|&v| coerce_decimal(v)) else {
                return py_not_implemented();
            };
            let (lhs, rhs) = if swap {
                (&other, &*d_c)
            } else {
                (&*d_c, &other)
            };
            let ctx = current_dec_ctx();
            let res = match op {
                "__add__" | "__radd__" => lhs.add_impl(rhs, &ctx),
                "__sub__" | "__rsub__" => lhs.add_impl(&rhs.neg_val(), &ctx),
                "__mul__" | "__rmul__" => lhs.mul_impl(rhs, &ctx),
                "__truediv__" | "__rtruediv__" => lhs.div_impl(rhs, &ctx),
                _ => return py_not_implemented(),
            };
            match res {
                Ok(v) => wrap_decimal(v),
                Err(kind) => raise_exc(kind, kind),
            }
        })
    };

    let d_q = Arc::clone(&d_arc);
    let quantize_fn = make_fn("quantize", move |args, kw| {
        let Some(exp_d) = args.first().and_then(|&v| coerce_decimal(v)) else {
            return raise_exc("TypeError", "quantize() requires Decimal exponent");
        };
        let DecNum::Finite { exp: target_e, .. } = exp_d else {
            return raise_exc("InvalidOperation", "quantize exponent must be finite");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "rounding"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| current_dec_ctx().rounding);
        match d_q.quantize(target_e, &mode) {
            Ok(v) => wrap_decimal(v),
            Err(e) => raise_exc("InvalidOperation", e),
        }
    });

    let d_sq = Arc::clone(&d_arc);
    let sqrt_fn = make_fn("sqrt", move |_, _| {
        match d_sq.sqrt_impl(&current_dec_ctx()) {
            Ok(v) => wrap_decimal(v),
            Err(e) => raise_exc("InvalidOperation", e),
        }
    });

    let d_norm = Arc::clone(&d_arc);
    let normalize_fn = make_fn("normalize", move |_, _| wrap_decimal(d_norm.normalize()));

    let d_eq = Arc::clone(&d_arc);
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(other) = args.first().and_then(|&v| coerce_decimal(v)) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(d_eq.cmp_num(&other) == Some(std::cmp::Ordering::Equal))
    });

    let cmp_fn = |op: &'static str, d_c: Arc<DecNum>| {
        make_fn(op, move |args, _| {
            let Some(other) = args.first().and_then(|&v| coerce_decimal(v)) else {
                return py_not_implemented();
            };
            let ord = d_c.cmp_num(&other);
            let res = matches!(
                (op, ord),
                ("__lt__", Some(std::cmp::Ordering::Less))
                    | (
                        "__le__",
                        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    )
                    | ("__gt__", Some(std::cmp::Ordering::Greater))
                    | (
                        "__ge__",
                        Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
                    )
            );
            PyVal::from_bool(res)
        })
    };

    let d_f = Arc::clone(&d_arc);
    let float_fn = make_fn("__float__", move |_, _| {
        let f = d_f.format_str().parse::<f64>().unwrap_or(f64::NAN);
        PyVal::from_float(f)
    });
    let d_i = Arc::clone(&d_arc);
    let int_fn = make_fn("__int__", move |_, _| {
        let Ok(DecNum::Finite { neg, coeff, .. }) = d_i.quantize(0, R_DOWN) else {
            return raise_exc("ValueError", "cannot convert non-finite Decimal to int");
        };
        let bi = BigInt::from_biguint(
            if neg && !coeff.is_zero() {
                Sign::Minus
            } else {
                Sign::Plus
            },
            coeff,
        );
        make_int_from_bigint(bi)
    });

    let d_fin = Arc::clone(&d_arc);
    let is_finite = make_fn("is_finite", move |_, _| {
        PyVal::from_bool(matches!(&*d_fin, DecNum::Finite { .. }))
    });
    let d_nan = Arc::clone(&d_arc);
    let is_nan = make_fn("is_nan", move |_, _| {
        PyVal::from_bool(matches!(&*d_nan, DecNum::NaN))
    });
    let d_inf = Arc::clone(&d_arc);
    let is_infinite = make_fn("is_infinite", move |_, _| {
        PyVal::from_bool(matches!(&*d_inf, DecNum::Inf { .. }))
    });
    let d_zero = Arc::clone(&d_arc);
    let is_zero = make_fn("is_zero", move |_, _| {
        PyVal::from_bool(matches!(&*d_zero, DecNum::Finite { coeff, .. } if coeff.is_zero()))
    });

    make_native_obj_with(
        "Decimal",
        vec![
            ("__str__".to_owned(), str_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__bool__".to_owned(), bool_fn),
            ("__neg__".to_owned(), neg_fn),
            ("__pos__".to_owned(), pos_fn),
            ("__abs__".to_owned(), abs_fn),
            (
                "__add__".to_owned(),
                bin("__add__", Arc::clone(&d_arc), false),
            ),
            (
                "__radd__".to_owned(),
                bin("__radd__", Arc::clone(&d_arc), true),
            ),
            (
                "__sub__".to_owned(),
                bin("__sub__", Arc::clone(&d_arc), false),
            ),
            (
                "__rsub__".to_owned(),
                bin("__rsub__", Arc::clone(&d_arc), true),
            ),
            (
                "__mul__".to_owned(),
                bin("__mul__", Arc::clone(&d_arc), false),
            ),
            (
                "__rmul__".to_owned(),
                bin("__rmul__", Arc::clone(&d_arc), true),
            ),
            (
                "__truediv__".to_owned(),
                bin("__truediv__", Arc::clone(&d_arc), false),
            ),
            (
                "__rtruediv__".to_owned(),
                bin("__rtruediv__", Arc::clone(&d_arc), true),
            ),
            ("quantize".to_owned(), quantize_fn),
            ("sqrt".to_owned(), sqrt_fn),
            ("normalize".to_owned(), normalize_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__lt__".to_owned(), cmp_fn("__lt__", Arc::clone(&d_arc))),
            ("__le__".to_owned(), cmp_fn("__le__", Arc::clone(&d_arc))),
            ("__gt__".to_owned(), cmp_fn("__gt__", Arc::clone(&d_arc))),
            ("__ge__".to_owned(), cmp_fn("__ge__", Arc::clone(&d_arc))),
            ("__float__".to_owned(), float_fn),
            ("__int__".to_owned(), int_fn),
            ("is_finite".to_owned(), is_finite),
            ("is_nan".to_owned(), is_nan),
            ("is_infinite".to_owned(), is_infinite),
            ("is_zero".to_owned(), is_zero),
        ],
        (*d_arc).clone(),
    )
}

pub(super) struct ContextHandle(pub(super) Arc<Mutex<DecContext>>);

pub(super) fn wrap_dec_context(ctx: Arc<Mutex<DecContext>>) -> PyVal {
    let c1 = Arc::clone(&ctx);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let k = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        let Ok(g) = c1.lock() else {
            return raise_exc("RuntimeError", "Context lock poisoned");
        };
        match k.as_str() {
            "prec" => py_int_val(g.prec as i64),
            "rounding" => py_str_val(g.rounding.clone()),
            _ => raise_exc(
                "AttributeError",
                format!("'Context' object has no attribute '{k}'"),
            ),
        }
    });
    let c2 = Arc::clone(&ctx);
    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let k = as_str_exact(args[0]).unwrap_or_default();
        if let Ok(mut g) = c2.lock() {
            match k.as_str() {
                "prec" => {
                    if let Some(p) = as_i64(args[1]) {
                        g.prec = p.max(1) as usize;
                    }
                }
                "rounding" => {
                    g.rounding = fmt::py_str(args[1]);
                }
                _ => {}
            }
        }
        PyVal::NONE
    });
    let c3 = Arc::clone(&ctx);
    let copy_fn = make_fn("copy", move |_, _| {
        let snap = c3.lock().ok().map(|g| g.clone()).unwrap_or_default();
        wrap_dec_context(Arc::new(Mutex::new(snap)))
    });
    make_native_obj_with(
        "Context",
        vec![
            ("__getattr__".to_owned(), getattr_fn),
            ("__setattr__".to_owned(), setattr_fn),
            ("copy".to_owned(), copy_fn),
        ],
        ContextHandle(ctx),
    )
}

pub(crate) fn build_decimal_module(name: &str) -> PyVal {
    let dec_exc = ensure_exc_subclass("DecimalException", "ArithmeticError");
    let inv_op = ensure_exc_subclass("InvalidOperation", "DecimalException");
    let div_zero = ensure_exc_subclass("DivisionByZero", "DecimalException");

    let dec_ctor = make_fn("Decimal", |args, _| {
        let Some(&arg) = args.first() else {
            return wrap_decimal(DecNum::Finite {
                neg: false,
                coeff: BigUint::zero(),
                exp: 0,
            });
        };
        if let Some(d) = coerce_decimal(arg) {
            return wrap_decimal(d);
        }
        if let Some(f) = arg.as_float() {
            let s = format!("{f}");
            return match parse_decimal_str(&s) {
                Ok(d) => wrap_decimal(d),
                Err(e) => raise_exc("InvalidOperation", e),
            };
        }
        let s = fmt::py_str(arg);
        match parse_decimal_str(&s) {
            Ok(d) => wrap_decimal(d),
            Err(e) => raise_exc("InvalidOperation", e),
        }
    });

    let ctx_ctor = make_fn("Context", |args, kw| {
        let mut ctx = DecContext::default();
        if let Some(p) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "prec"))
            .and_then(as_i64)
        {
            ctx.prec = p.max(1) as usize;
        }
        if let Some(r) = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "rounding"))
            .filter(|v| !v.is_none())
        {
            ctx.rounding = fmt::py_str(r);
        }
        wrap_dec_context(Arc::new(Mutex::new(ctx)))
    });

    let getctx_fn = make_fn("getcontext", |_, _| {
        DEC_CTX.with(|c| wrap_dec_context(Arc::clone(&c.borrow())))
    });

    let setctx_fn = make_fn("setcontext", |args, _| {
        if let Some(ch) = args
            .first()
            .and_then(|&v| extract_payload::<ContextHandle>(v))
        {
            DEC_CTX.with(|c| *c.borrow_mut() = Arc::clone(&ch.0));
        }
        PyVal::NONE
    });

    let localctx_fn = make_fn("localcontext", |args, kw| {
        let base_snap = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "ctx"))
            .filter(|v| !v.is_none())
            .and_then(extract_payload::<ContextHandle>)
            .and_then(|ch| ch.0.lock().ok().map(|g| g.clone()))
            .unwrap_or_else(current_dec_ctx);
        let mut new_ctx = base_snap;
        if let Some(p) = kw_get(kw, "prec").and_then(as_i64) {
            new_ctx.prec = p.max(1) as usize;
        }
        if let Some(r) = kw_get(kw, "rounding").filter(|v| !v.is_none()) {
            new_ctx.rounding = fmt::py_str(r);
        }
        let new_arc = Arc::new(Mutex::new(new_ctx));
        let saved: Arc<Mutex<Option<Arc<Mutex<DecContext>>>>> = Arc::new(Mutex::new(None));

        let n_c = Arc::clone(&new_arc);
        let s_c = Arc::clone(&saved);
        let enter_fn = make_fn("__enter__", move |_, _| {
            let prev = DEC_CTX.with(|c| std::mem::replace(&mut *c.borrow_mut(), Arc::clone(&n_c)));
            if let Ok(mut g) = s_c.lock() {
                *g = Some(prev);
            }
            wrap_dec_context(Arc::clone(&n_c))
        });
        let s_c = Arc::clone(&saved);
        let exit_fn = make_fn("__exit__", move |_, _| {
            if let Ok(mut g) = s_c.lock()
                && let Some(prev) = g.take()
            {
                DEC_CTX.with(|c| *c.borrow_mut() = prev);
            }
            PyVal::FALSE
        });
        make_native_obj(
            "_ContextManager",
            vec![
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        )
    });

    make_module(
        name,
        vec![
            ("Decimal".to_owned(), dec_ctor),
            ("Context".to_owned(), ctx_ctor),
            ("getcontext".to_owned(), getctx_fn),
            ("setcontext".to_owned(), setctx_fn),
            ("localcontext".to_owned(), localctx_fn),
            ("DecimalException".to_owned(), dec_exc),
            ("InvalidOperation".to_owned(), inv_op),
            ("DivisionByZero".to_owned(), div_zero),
            ("ROUND_CEILING".to_owned(), py_str_val(R_CEILING)),
            ("ROUND_DOWN".to_owned(), py_str_val(R_DOWN)),
            ("ROUND_FLOOR".to_owned(), py_str_val(R_FLOOR)),
            ("ROUND_HALF_DOWN".to_owned(), py_str_val(R_HALF_DOWN)),
            ("ROUND_HALF_EVEN".to_owned(), py_str_val(R_HALF_EVEN)),
            ("ROUND_HALF_UP".to_owned(), py_str_val(R_HALF_UP)),
            ("ROUND_UP".to_owned(), py_str_val(R_UP)),
            ("ROUND_05UP".to_owned(), py_str_val(R_05UP)),
        ],
    )
}
