//! Python object wrappers for `timedelta`, `timezone`, `date`, `time`, and `datetime`.

#[allow(unused_imports)]
use super::*;

pub(super) fn wrap_timedelta(td: TimedeltaData) -> PyVal {
    let (days, seconds, microseconds) = td.normalized();

    let total_secs_fn = make_fn("total_seconds", move |_, _| {
        PyVal::from_float(td.total_seconds())
    });
    let str_fn = make_fn("__str__", move |_, _| py_str_val(td.format_str()));
    let repr_fn = make_fn("__repr__", move |_, _| {
        let mut parts = Vec::new();
        if days != 0 {
            parts.push(format!("days={days}"));
        }
        if seconds != 0 {
            parts.push(format!("seconds={seconds}"));
        }
        if microseconds != 0 {
            parts.push(format!("microseconds={microseconds}"));
        }
        if parts.is_empty() {
            py_str_val("datetime.timedelta(0)")
        } else {
            py_str_val(format!("datetime.timedelta({})", parts.join(", ")))
        }
    });
    let bool_fn = make_fn("__bool__", move |_, _| PyVal::from_bool(td.total_us != 0));
    let neg_fn = make_fn("__neg__", move |_, _| {
        wrap_timedelta(TimedeltaData {
            total_us: -td.total_us,
        })
    });
    let pos_fn = make_fn("__pos__", move |_, _| wrap_timedelta(td));
    let abs_fn = make_fn("__abs__", move |_, _| {
        wrap_timedelta(TimedeltaData {
            total_us: td.total_us.abs(),
        })
    });
    let add_fn = make_fn("__add__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        if let Some(otd) = extract_payload::<TimedeltaData>(other) {
            return wrap_timedelta(TimedeltaData {
                total_us: td.total_us + otd.total_us,
            });
        }
        crate::py_not_implemented()
    });
    let sub_fn = make_fn("__sub__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        if let Some(otd) = extract_payload::<TimedeltaData>(other) {
            return wrap_timedelta(TimedeltaData {
                total_us: td.total_us - otd.total_us,
            });
        }
        crate::py_not_implemented()
    });
    let mul_fn = make_fn("__mul__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        if let Some(n) = as_i64(other) {
            return wrap_timedelta(TimedeltaData {
                total_us: td.total_us * i128::from(n),
            });
        }
        if let Some(f) = as_f64(other) {
            return wrap_timedelta(TimedeltaData {
                total_us: ((td.total_us as f64) * f).round() as i128,
            });
        }
        crate::py_not_implemented()
    });
    let rmul_fn = mul_fn;
    let floordiv_fn = make_fn("__floordiv__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        if let Some(otd) = extract_payload::<TimedeltaData>(other) {
            if otd.total_us == 0 {
                return raise_exc("ZeroDivisionError", "integer division or modulo by zero");
            }
            return py_int_val(td.total_us.div_euclid(otd.total_us) as i64);
        }
        if let Some(n) = as_i64(other) {
            if n == 0 {
                return raise_exc("ZeroDivisionError", "integer division or modulo by zero");
            }
            return wrap_timedelta(TimedeltaData {
                total_us: td.total_us.div_euclid(i128::from(n)),
            });
        }
        crate::py_not_implemented()
    });
    let truediv_fn = make_fn("__truediv__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        if let Some(otd) = extract_payload::<TimedeltaData>(other) {
            if otd.total_us == 0 {
                return raise_exc("ZeroDivisionError", "division by zero");
            }
            return PyVal::from_float((td.total_us as f64) / (otd.total_us as f64));
        }
        if let Some(f) = as_f64(other) {
            if f == 0.0 {
                return raise_exc("ZeroDivisionError", "division by zero");
            }
            return wrap_timedelta(TimedeltaData {
                total_us: ((td.total_us as f64) / f).round() as i128,
            });
        }
        crate::py_not_implemented()
    });
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        match extract_payload::<TimedeltaData>(other) {
            Some(o) => PyVal::from_bool(td.total_us == o.total_us),
            None => PyVal::FALSE,
        }
    });
    let lt_fn = make_fn("__lt__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        match extract_payload::<TimedeltaData>(other) {
            Some(o) => PyVal::from_bool(td.total_us < o.total_us),
            None => crate::py_not_implemented(),
        }
    });
    let le_fn = make_fn("__le__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        match extract_payload::<TimedeltaData>(other) {
            Some(o) => PyVal::from_bool(td.total_us <= o.total_us),
            None => crate::py_not_implemented(),
        }
    });
    let gt_fn = make_fn("__gt__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        match extract_payload::<TimedeltaData>(other) {
            Some(o) => PyVal::from_bool(td.total_us > o.total_us),
            None => crate::py_not_implemented(),
        }
    });
    let ge_fn = make_fn("__ge__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        match extract_payload::<TimedeltaData>(other) {
            Some(o) => PyVal::from_bool(td.total_us >= o.total_us),
            None => crate::py_not_implemented(),
        }
    });
    let hash_fn = make_fn("__hash__", move |_, _| py_int_val(td.total_us as i64));

    make_native_obj_with(
        "timedelta",
        vec![
            ("days".to_owned(), py_int_val(days)),
            ("seconds".to_owned(), py_int_val(seconds)),
            ("microseconds".to_owned(), py_int_val(microseconds)),
            ("total_seconds".to_owned(), total_secs_fn),
            ("__str__".to_owned(), str_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__bool__".to_owned(), bool_fn),
            ("__neg__".to_owned(), neg_fn),
            ("__pos__".to_owned(), pos_fn),
            ("__abs__".to_owned(), abs_fn),
            ("__add__".to_owned(), add_fn),
            ("__sub__".to_owned(), sub_fn),
            ("__mul__".to_owned(), mul_fn),
            ("__rmul__".to_owned(), rmul_fn),
            ("__floordiv__".to_owned(), floordiv_fn),
            ("__truediv__".to_owned(), truediv_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__lt__".to_owned(), lt_fn),
            ("__le__".to_owned(), le_fn),
            ("__gt__".to_owned(), gt_fn),
            ("__ge__".to_owned(), ge_fn),
            ("__hash__".to_owned(), hash_fn),
        ],
        td,
    )
}

pub(super) fn wrap_tz(tz: TzData) -> PyVal {
    let tz1 = tz.clone();
    let utcoffset_fn = make_fn("utcoffset", move |args, _| {
        let dt_opt = args
            .first()
            .filter(|v| !v.is_none())
            .and_then(|&v| extract_payload::<DateTimeData>(v));
        match (&tz1, dt_opt) {
            (TzData::Fixed { offset_secs, .. }, _) => {
                wrap_timedelta(TimedeltaData::from_parts(0, *offset_secs, 0))
            }
            (TzData::Iana(_), Some(dt)) => {
                wrap_timedelta(TimedeltaData::from_parts(0, tz1.utcoffset_for_dt(&dt), 0))
            }
            (TzData::Iana(_), None) => PyVal::NONE,
        }
    });

    let tz2 = tz.clone();
    let dst_fn = make_fn("dst", move |args, _| {
        let dt_opt = args
            .first()
            .filter(|v| !v.is_none())
            .and_then(|&v| extract_payload::<DateTimeData>(v));
        match (&tz2, dt_opt) {
            (TzData::Fixed { .. }, _) => PyVal::NONE,
            (TzData::Iana(_), Some(dt)) => match tz2.dst_for_dt(&dt) {
                Some(d) => wrap_timedelta(TimedeltaData::from_parts(0, d, 0)),
                None => PyVal::NONE,
            },
            (TzData::Iana(_), None) => PyVal::NONE,
        }
    });

    let tz3 = tz.clone();
    let tzname_fn = make_fn("tzname", move |args, _| {
        let dt_opt = args
            .first()
            .filter(|v| !v.is_none())
            .and_then(|&v| extract_payload::<DateTimeData>(v));
        match (&tz3, dt_opt) {
            (TzData::Fixed { .. }, dt) => py_str_val(tz3.tzname_for_dt(dt.as_deref())),
            (TzData::Iana(_), Some(dt)) => py_str_val(tz3.tzname_for_dt(Some(&dt))),
            (TzData::Iana(_), None) => PyVal::NONE,
        }
    });

    let tz4 = tz.clone();
    let str_fn = make_fn("__str__", move |_, _| match &tz4 {
        TzData::Iana(z) => py_str_val(z.key.clone()),
        TzData::Fixed { .. } => py_str_val(tz4.tzname_for_dt(None)),
    });

    let tz5 = tz.clone();
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(other) = args.first().and_then(|&v| extract_payload::<TzData>(v)) else {
            return PyVal::FALSE;
        };
        let same = match (&tz5, &*other) {
            (TzData::Fixed { offset_secs: a, .. }, TzData::Fixed { offset_secs: b, .. }) => a == b,
            (TzData::Iana(a), TzData::Iana(b)) => a.key == b.key,
            _ => false,
        };
        PyVal::from_bool(same)
    });

    let mut attrs = vec![
        ("utcoffset".to_owned(), utcoffset_fn),
        ("dst".to_owned(), dst_fn),
        ("tzname".to_owned(), tzname_fn),
        ("__str__".to_owned(), str_fn),
        ("__eq__".to_owned(), eq_fn),
    ];
    let type_name = match &tz {
        TzData::Iana(z) => {
            attrs.push(("key".to_owned(), py_str_val(z.key.clone())));
            "ZoneInfo"
        }
        TzData::Fixed { .. } => "timezone",
    };

    make_native_obj_with(type_name, attrs, tz)
}

pub(super) fn wrap_date(d: DateData) -> PyVal {
    let toordinal_fn = make_fn("toordinal", move |_, _| {
        py_int_val(date_to_ordinal(d.year, d.month, d.day))
    });
    let weekday_fn = make_fn("weekday", move |_, _| {
        py_int_val(date_weekday(d.year, d.month, d.day))
    });
    let isoweekday_fn = make_fn("isoweekday", move |_, _| {
        py_int_val(date_weekday(d.year, d.month, d.day) + 1)
    });
    let isocalendar_fn = make_fn("isocalendar", move |_, _| {
        let (iy, iw, iwd) = date_iso_calendar(d.year, d.month, d.day);
        py_tuple_val(vec![py_int_val(iy), py_int_val(iw), py_int_val(iwd)])
    });
    let isoformat_fn = make_fn("isoformat", move |_, _| {
        py_str_val(format!("{:04}-{:02}-{:02}", d.year, d.month, d.day))
    });
    let strftime_fn = make_fn("strftime", move |args, _| {
        let f = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let dt = DateTimeData {
            year: d.year,
            month: d.month,
            day: d.day,
            hour: 0,
            minute: 0,
            second: 0,
            microsecond: 0,
            tz: None,
            fold: 0,
        };
        py_str_val(format_strftime(&dt, &f))
    });
    let replace_fn = make_fn("replace", move |args, kw| {
        let y = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "year"))
            .and_then(as_i64)
            .unwrap_or(d.year);
        let m = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "month"))
            .and_then(as_i64)
            .unwrap_or(d.month);
        let dy = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "day"))
            .and_then(as_i64)
            .unwrap_or(d.day);
        if let Err(e) = validate_date(y, m, dy) {
            return raise_exc("ValueError", e);
        }
        wrap_date(DateData {
            year: y,
            month: m,
            day: dy,
        })
    });
    let str_fn = make_fn("__str__", move |_, _| {
        py_str_val(format!("{:04}-{:02}-{:02}", d.year, d.month, d.day))
    });
    let repr_fn = make_fn("__repr__", move |_, _| {
        py_str_val(format!("datetime.date({}, {}, {})", d.year, d.month, d.day))
    });
    let add_fn = make_fn("__add__", move |args, _| {
        let Some(td) = args
            .first()
            .and_then(|&v| extract_payload::<TimedeltaData>(v))
        else {
            return crate::py_not_implemented();
        };
        let (delta_days, _, _) = td.normalized();
        let ord = date_to_ordinal(d.year, d.month, d.day) + delta_days;
        match ordinal_to_date(ord) {
            Ok((y, m, dy)) => wrap_date(DateData {
                year: y,
                month: m,
                day: dy,
            }),
            Err(e) => raise_exc("OverflowError", e),
        }
    });
    let sub_fn = make_fn("__sub__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        if let Some(td) = extract_payload::<TimedeltaData>(other) {
            let (delta_days, _, _) = td.normalized();
            let ord = date_to_ordinal(d.year, d.month, d.day) - delta_days;
            return match ordinal_to_date(ord) {
                Ok((y, m, dy)) => wrap_date(DateData {
                    year: y,
                    month: m,
                    day: dy,
                }),
                Err(e) => raise_exc("OverflowError", e),
            };
        }
        if let Some(od) = extract_payload::<DateData>(other) {
            let diff = date_to_ordinal(d.year, d.month, d.day)
                - date_to_ordinal(od.year, od.month, od.day);
            return wrap_timedelta(TimedeltaData::from_parts(diff, 0, 0));
        }
        crate::py_not_implemented()
    });
    let eq_fn = make_fn("__eq__", move |args, _| {
        match args.first().and_then(|&v| extract_payload::<DateData>(v)) {
            Some(o) => PyVal::from_bool(d == *o),
            None => PyVal::FALSE,
        }
    });
    let lt_fn = make_fn("__lt__", move |args, _| {
        match args.first().and_then(|&v| extract_payload::<DateData>(v)) {
            Some(o) => PyVal::from_bool(d < *o),
            None => crate::py_not_implemented(),
        }
    });
    let le_fn = make_fn("__le__", move |args, _| {
        match args.first().and_then(|&v| extract_payload::<DateData>(v)) {
            Some(o) => PyVal::from_bool(d <= *o),
            None => crate::py_not_implemented(),
        }
    });
    let gt_fn = make_fn("__gt__", move |args, _| {
        match args.first().and_then(|&v| extract_payload::<DateData>(v)) {
            Some(o) => PyVal::from_bool(d > *o),
            None => crate::py_not_implemented(),
        }
    });
    let ge_fn = make_fn("__ge__", move |args, _| {
        match args.first().and_then(|&v| extract_payload::<DateData>(v)) {
            Some(o) => PyVal::from_bool(d >= *o),
            None => crate::py_not_implemented(),
        }
    });
    let hash_fn = make_fn("__hash__", move |_, _| {
        py_int_val(date_to_ordinal(d.year, d.month, d.day))
    });

    make_native_obj_with(
        "date",
        vec![
            ("year".to_owned(), py_int_val(d.year)),
            ("month".to_owned(), py_int_val(d.month)),
            ("day".to_owned(), py_int_val(d.day)),
            ("toordinal".to_owned(), toordinal_fn),
            ("weekday".to_owned(), weekday_fn),
            ("isoweekday".to_owned(), isoweekday_fn),
            ("isocalendar".to_owned(), isocalendar_fn),
            ("isoformat".to_owned(), isoformat_fn),
            ("strftime".to_owned(), strftime_fn),
            ("replace".to_owned(), replace_fn),
            ("__str__".to_owned(), str_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__add__".to_owned(), add_fn),
            ("__sub__".to_owned(), sub_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__lt__".to_owned(), lt_fn),
            ("__le__".to_owned(), le_fn),
            ("__gt__".to_owned(), gt_fn),
            ("__ge__".to_owned(), ge_fn),
            ("__hash__".to_owned(), hash_fn),
        ],
        d,
    )
}

pub(super) fn wrap_time(t: TimeData) -> PyVal {
    let t_arc = Arc::new(t);
    let t1 = Arc::clone(&t_arc);
    let isoformat_fn = make_fn("isoformat", move |_, _| {
        let mut s = if t1.microsecond != 0 {
            format!(
                "{:02}:{:02}:{:02}.{:06}",
                t1.hour, t1.minute, t1.second, t1.microsecond
            )
        } else {
            format!("{:02}:{:02}:{:02}", t1.hour, t1.minute, t1.second)
        };
        if let Some(TzData::Fixed { offset_secs, .. }) = &t1.tz {
            s.push_str(&DateTimeData::format_offset(*offset_secs, true));
        }
        py_str_val(s)
    });
    let str_fn = isoformat_fn;

    let t2 = Arc::clone(&t_arc);
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(o) = args.first().and_then(|&v| extract_payload::<TimeData>(v)) else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(
            t2.hour == o.hour
                && t2.minute == o.minute
                && t2.second == o.second
                && t2.microsecond == o.microsecond,
        )
    });

    let t3 = Arc::clone(&t_arc);
    let strftime_fn = make_fn("strftime", move |args, _| {
        let Some(fmt_s) = args.first().and_then(|&v| as_str_exact(v)) else {
            return raise_exc("TypeError", "strftime() argument 1 must be str");
        };
        let dt_proxy = DateTimeData {
            year: 1900,
            month: 1,
            day: 1,
            hour: t3.hour,
            minute: t3.minute,
            second: t3.second,
            microsecond: t3.microsecond,
            tz: t3.tz.clone(),
            fold: t3.fold,
        };
        py_str_val(format_strftime(&dt_proxy, &fmt_s))
    });

    let t4 = Arc::clone(&t_arc);
    let replace_fn = make_fn("replace", move |args, kw| {
        let hour = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "hour"))
            .and_then(as_i64)
            .unwrap_or(t4.hour);
        let minute = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "minute"))
            .and_then(as_i64)
            .unwrap_or(t4.minute);
        let second = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "second"))
            .and_then(as_i64)
            .unwrap_or(t4.second);
        let microsecond = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "microsecond"))
            .and_then(as_i64)
            .unwrap_or(t4.microsecond);
        let fold = kw_get(kw, "fold")
            .and_then(as_i64)
            .map_or(t4.fold, |v| if v != 0 { 1 } else { 0 });
        if !(0..=23).contains(&hour)
            || !(0..=59).contains(&minute)
            || !(0..=59).contains(&second)
            || !(0..=999_999).contains(&microsecond)
        {
            return raise_exc("ValueError", "time field out of range");
        }
        wrap_time(TimeData {
            hour,
            minute,
            second,
            microsecond,
            tz: t4.tz.clone(),
            fold,
        })
    });

    let t5 = Arc::clone(&t_arc);
    let repr_fn = make_fn("__repr__", move |_, _| {
        if t5.microsecond != 0 {
            py_str_val(format!(
                "datetime.time({}, {}, {}, {})",
                t5.hour, t5.minute, t5.second, t5.microsecond
            ))
        } else if t5.second != 0 {
            py_str_val(format!(
                "datetime.time({}, {}, {})",
                t5.hour, t5.minute, t5.second
            ))
        } else {
            py_str_val(format!("datetime.time({}, {})", t5.hour, t5.minute))
        }
    });

    let tzinfo_val = match &t_arc.tz {
        Some(tz) => wrap_tz(tz.clone()),
        None => PyVal::NONE,
    };

    make_native_obj_with(
        "time",
        vec![
            ("hour".to_owned(), py_int_val(t_arc.hour)),
            ("minute".to_owned(), py_int_val(t_arc.minute)),
            ("second".to_owned(), py_int_val(t_arc.second)),
            ("microsecond".to_owned(), py_int_val(t_arc.microsecond)),
            ("fold".to_owned(), py_int_val(i64::from(t_arc.fold))),
            ("tzinfo".to_owned(), tzinfo_val),
            ("isoformat".to_owned(), isoformat_fn),
            ("strftime".to_owned(), strftime_fn),
            ("replace".to_owned(), replace_fn),
            ("__str__".to_owned(), str_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__eq__".to_owned(), eq_fn),
        ],
        (*t_arc).clone(),
    )
}

pub(super) fn wrap_datetime(dt: DateTimeData) -> PyVal {
    let dt_arc = Arc::new(dt);

    let d1 = Arc::clone(&dt_arc);
    let date_fn = make_fn("date", move |_, _| {
        wrap_date(DateData {
            year: d1.year,
            month: d1.month,
            day: d1.day,
        })
    });

    let d2 = Arc::clone(&dt_arc);
    let time_fn = make_fn("time", move |_, _| {
        wrap_time(TimeData {
            hour: d2.hour,
            minute: d2.minute,
            second: d2.second,
            microsecond: d2.microsecond,
            tz: None,
            fold: d2.fold,
        })
    });

    let d2b = Arc::clone(&dt_arc);
    let timetz_fn = make_fn("timetz", move |_, _| {
        wrap_time(TimeData {
            hour: d2b.hour,
            minute: d2b.minute,
            second: d2b.second,
            microsecond: d2b.microsecond,
            tz: d2b.tz.clone(),
            fold: d2b.fold,
        })
    });

    let d3 = Arc::clone(&dt_arc);
    let isoformat_fn = make_fn("isoformat", move |args, kw| {
        let sep = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "sep"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "T".to_owned());
        let timespec = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "timespec"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "auto".to_owned());
        py_str_val(d3.isoformat(&sep, &timespec))
    });

    let d4 = Arc::clone(&dt_arc);
    let str_fn = make_fn("__str__", move |_, _| py_str_val(d4.isoformat(" ", "auto")));

    let d5 = Arc::clone(&dt_arc);
    let strftime_fn = make_fn("strftime", move |args, _| {
        let f = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(format_strftime(&d5, &f))
    });

    let d6 = Arc::clone(&dt_arc);
    let utcoffset_fn = make_fn("utcoffset", move |_, _| match &d6.tz {
        Some(tz) => wrap_timedelta(TimedeltaData::from_parts(0, tz.utcoffset_for_dt(&d6), 0)),
        None => PyVal::NONE,
    });

    let d7 = Arc::clone(&dt_arc);
    let dst_fn = make_fn("dst", move |_, _| match &d7.tz {
        Some(tz) => match tz.dst_for_dt(&d7) {
            Some(secs) => wrap_timedelta(TimedeltaData::from_parts(0, secs, 0)),
            None => PyVal::NONE,
        },
        None => PyVal::NONE,
    });

    let d8 = Arc::clone(&dt_arc);
    let tzname_fn = make_fn("tzname", move |_, _| match &d8.tz {
        Some(tz) => py_str_val(tz.tzname_for_dt(Some(&d8))),
        None => PyVal::NONE,
    });

    let d9 = Arc::clone(&dt_arc);
    let timestamp_fn = make_fn("timestamp", move |_, _| {
        PyVal::from_float((d9.utc_us() as f64) / 1_000_000.0)
    });

    let d10 = Arc::clone(&dt_arc);
    let astimezone_fn = make_fn("astimezone", move |args, kw| {
        let target_v = args.first().copied().or_else(|| kw_get(kw, "tz"));
        let target_tz = match target_v {
            Some(v) if !v.is_none() => match extract_payload::<TzData>(v) {
                Some(t) => (*t).clone(),
                None => return raise_exc("TypeError", "tz argument must be a tzinfo instance"),
            },
            _ => TzData::utc(),
        };
        let utc_us = d10.utc_us();
        match DateTimeData::from_utc_us(utc_us, Some(target_tz)) {
            Ok(converted) => wrap_datetime(converted),
            Err(e) => raise_exc("OverflowError", e),
        }
    });

    let d11 = Arc::clone(&dt_arc);
    let replace_fn = make_fn("replace", move |args, kw| {
        let y = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "year"))
            .and_then(as_i64)
            .unwrap_or(d11.year);
        let m = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "month"))
            .and_then(as_i64)
            .unwrap_or(d11.month);
        let dy = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "day"))
            .and_then(as_i64)
            .unwrap_or(d11.day);
        let h = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "hour"))
            .and_then(as_i64)
            .unwrap_or(d11.hour);
        let mi = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "minute"))
            .and_then(as_i64)
            .unwrap_or(d11.minute);
        let s = args
            .get(5)
            .copied()
            .or_else(|| kw_get(kw, "second"))
            .and_then(as_i64)
            .unwrap_or(d11.second);
        let us = args
            .get(6)
            .copied()
            .or_else(|| kw_get(kw, "microsecond"))
            .and_then(as_i64)
            .unwrap_or(d11.microsecond);
        let fold = kw_get(kw, "fold")
            .and_then(as_i64)
            .unwrap_or(i64::from(d11.fold));
        let tz = if let Some(tzv) = args.get(7).copied().or_else(|| kw_get(kw, "tzinfo")) {
            if tzv.is_none() {
                None
            } else if let Some(t) = extract_payload::<TzData>(tzv) {
                Some((*t).clone())
            } else {
                return raise_exc("TypeError", "tzinfo argument must be None or tzinfo");
            }
        } else {
            d11.tz.clone()
        };
        if let Err(e) = validate_date(y, m, dy) {
            return raise_exc("ValueError", e);
        }
        if let Err(e) = validate_time(h, mi, s, us, fold) {
            return raise_exc("ValueError", e);
        }
        wrap_datetime(DateTimeData {
            year: y,
            month: m,
            day: dy,
            hour: h,
            minute: mi,
            second: s,
            microsecond: us,
            tz,
            fold: fold as u8,
        })
    });

    let d12 = Arc::clone(&dt_arc);
    let toordinal_fn = make_fn("toordinal", move |_, _| {
        py_int_val(date_to_ordinal(d12.year, d12.month, d12.day))
    });
    let d13 = Arc::clone(&dt_arc);
    let weekday_fn = make_fn("weekday", move |_, _| {
        py_int_val(date_weekday(d13.year, d13.month, d13.day))
    });
    let d14 = Arc::clone(&dt_arc);
    let isoweekday_fn = make_fn("isoweekday", move |_, _| {
        py_int_val(date_weekday(d14.year, d14.month, d14.day) + 1)
    });
    let d15 = Arc::clone(&dt_arc);
    let isocalendar_fn = make_fn("isocalendar", move |_, _| {
        let (iy, iw, iwd) = date_iso_calendar(d15.year, d15.month, d15.day);
        py_tuple_val(vec![py_int_val(iy), py_int_val(iw), py_int_val(iwd)])
    });

    let d_add = Arc::clone(&dt_arc);
    let add_fn = make_fn("__add__", move |args, _| {
        let Some(td) = args
            .first()
            .and_then(|&v| extract_payload::<TimedeltaData>(v))
        else {
            return crate::py_not_implemented();
        };
        // CPython datetime + timedelta performs wall-clock arithmetic preserving tzinfo!
        let new_wall = d_add.wall_us() + td.total_us;
        match DateTimeData::from_wall_us(new_wall, d_add.tz.clone(), 0) {
            Ok(res) => wrap_datetime(res),
            Err(e) => raise_exc("OverflowError", e),
        }
    });

    let d_sub = Arc::clone(&dt_arc);
    let sub_fn = make_fn("__sub__", move |args, _| {
        let Some(&other) = args.first() else {
            return crate::py_not_implemented();
        };
        if let Some(td) = extract_payload::<TimedeltaData>(other) {
            let new_wall = d_sub.wall_us() - td.total_us;
            return match DateTimeData::from_wall_us(new_wall, d_sub.tz.clone(), 0) {
                Ok(res) => wrap_datetime(res),
                Err(e) => raise_exc("OverflowError", e),
            };
        }
        if let Some(odt) = extract_payload::<DateTimeData>(other) {
            if d_sub.tz.is_some() != odt.tz.is_some() {
                return raise_exc(
                    "TypeError",
                    "can't subtract offset-naive and offset-aware datetimes",
                );
            }
            // Same-zone aware subtraction in CPython: wall clock when same zone object, UTC across zones.
            let diff_us = if d_sub.tz.is_some() {
                d_sub.utc_us() - odt.utc_us()
            } else {
                d_sub.wall_us() - odt.wall_us()
            };
            return wrap_timedelta(TimedeltaData { total_us: diff_us });
        }
        crate::py_not_implemented()
    });

    let d_eq = Arc::clone(&dt_arc);
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(o) = args
            .first()
            .and_then(|&v| extract_payload::<DateTimeData>(v))
        else {
            return PyVal::FALSE;
        };
        if d_eq.tz.is_some() != o.tz.is_some() {
            return PyVal::FALSE;
        }
        let eq = if d_eq.tz.is_some() {
            d_eq.utc_us() == o.utc_us()
        } else {
            d_eq.wall_us() == o.wall_us()
        };
        PyVal::from_bool(eq)
    });

    let cmp_builder = |op: &'static str, d_c: Arc<DateTimeData>| {
        make_fn(op, move |args, _| {
            let Some(o) = args
                .first()
                .and_then(|&v| extract_payload::<DateTimeData>(v))
            else {
                return crate::py_not_implemented();
            };
            if d_c.tz.is_some() != o.tz.is_some() {
                return raise_exc(
                    "TypeError",
                    "can't compare offset-naive and offset-aware datetimes",
                );
            }
            let (a, b) = if d_c.tz.is_some() {
                (d_c.utc_us(), o.utc_us())
            } else {
                (d_c.wall_us(), o.wall_us())
            };
            let res = match op {
                "__lt__" => a < b,
                "__le__" => a <= b,
                "__gt__" => a > b,
                _ => a >= b,
            };
            PyVal::from_bool(res)
        })
    };

    let d_hash = Arc::clone(&dt_arc);
    let hash_fn = make_fn("__hash__", move |_, _| {
        let key = if d_hash.tz.is_some() {
            d_hash.utc_us()
        } else {
            d_hash.wall_us()
        };
        py_int_val(key as i64)
    });

    let tzinfo_val = match &dt_arc.tz {
        Some(tz) => wrap_tz(tz.clone()),
        None => PyVal::NONE,
    };

    make_native_obj_with(
        "datetime",
        vec![
            ("year".to_owned(), py_int_val(dt_arc.year)),
            ("month".to_owned(), py_int_val(dt_arc.month)),
            ("day".to_owned(), py_int_val(dt_arc.day)),
            ("hour".to_owned(), py_int_val(dt_arc.hour)),
            ("minute".to_owned(), py_int_val(dt_arc.minute)),
            ("second".to_owned(), py_int_val(dt_arc.second)),
            ("microsecond".to_owned(), py_int_val(dt_arc.microsecond)),
            ("fold".to_owned(), py_int_val(i64::from(dt_arc.fold))),
            ("tzinfo".to_owned(), tzinfo_val),
            ("date".to_owned(), date_fn),
            ("time".to_owned(), time_fn),
            ("timetz".to_owned(), timetz_fn),
            ("isoformat".to_owned(), isoformat_fn),
            ("strftime".to_owned(), strftime_fn),
            ("utcoffset".to_owned(), utcoffset_fn),
            ("dst".to_owned(), dst_fn),
            ("tzname".to_owned(), tzname_fn),
            ("timestamp".to_owned(), timestamp_fn),
            ("astimezone".to_owned(), astimezone_fn),
            ("replace".to_owned(), replace_fn),
            ("toordinal".to_owned(), toordinal_fn),
            ("weekday".to_owned(), weekday_fn),
            ("isoweekday".to_owned(), isoweekday_fn),
            ("isocalendar".to_owned(), isocalendar_fn),
            ("__str__".to_owned(), str_fn),
            ("__add__".to_owned(), add_fn),
            ("__sub__".to_owned(), sub_fn),
            ("__eq__".to_owned(), eq_fn),
            (
                "__lt__".to_owned(),
                cmp_builder("__lt__", Arc::clone(&dt_arc)),
            ),
            (
                "__le__".to_owned(),
                cmp_builder("__le__", Arc::clone(&dt_arc)),
            ),
            (
                "__gt__".to_owned(),
                cmp_builder("__gt__", Arc::clone(&dt_arc)),
            ),
            (
                "__ge__".to_owned(),
                cmp_builder("__ge__", Arc::clone(&dt_arc)),
            ),
            ("__hash__".to_owned(), hash_fn),
        ],
        (*dt_arc).clone(),
    )
}

pub(super) fn current_utc_us() -> i128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as i128)
}

// =========================================================================
// Public Module Builders (`datetime`, `zoneinfo`, `calendar`)
// =========================================================================
