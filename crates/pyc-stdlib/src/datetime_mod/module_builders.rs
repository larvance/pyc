//! Module builders for `datetime`, `zoneinfo`, and `calendar`.

#[allow(unused_imports)]
use super::*;

pub(crate) fn build_datetime_module(name: &str) -> PyVal {
    let utc_tz = wrap_tz(TzData::utc());

    // `timedelta` callable constructor + class attributes
    let td_call = make_fn("__call__", |args, kw| {
        let get_f = |idx: usize, k: &str| -> f64 {
            args.get(idx)
                .copied()
                .or_else(|| kw_get(kw, k))
                .and_then(as_f64)
                .unwrap_or(0.0)
        };
        let days = get_f(0, "days");
        let seconds = get_f(1, "seconds");
        let microseconds = get_f(2, "microseconds");
        let milliseconds = get_f(3, "milliseconds");
        let minutes = get_f(4, "minutes");
        let hours = get_f(5, "hours");
        let weeks = get_f(6, "weeks");
        let total_us = ((days + weeks * 7.0) * 86_400_000_000.0
            + (hours * 3600.0 + minutes * 60.0 + seconds) * 1_000_000.0
            + milliseconds * 1_000.0
            + microseconds)
            .round() as i128;
        wrap_timedelta(TimedeltaData { total_us })
    });
    let td_cls = make_native_obj(
        "type",
        vec![
            ("__call__".to_owned(), td_call),
            (
                "min".to_owned(),
                wrap_timedelta(TimedeltaData::from_parts(-999_999_999, 0, 0)),
            ),
            (
                "max".to_owned(),
                wrap_timedelta(TimedeltaData::from_parts(999_999_999, 86_399, 999_999)),
            ),
            (
                "resolution".to_owned(),
                wrap_timedelta(TimedeltaData { total_us: 1 }),
            ),
        ],
    );

    // `timezone` callable constructor + `timezone.utc`
    let tz_call = make_fn("__call__", |args, kw| {
        let Some(off_td) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "offset"))
            .and_then(extract_payload::<TimedeltaData>)
        else {
            return raise_exc(
                "TypeError",
                "timezone() argument 'offset' must be timedelta",
            );
        };
        if off_td.total_us.abs() >= US_PER_DAY {
            return raise_exc(
                "ValueError",
                "offset must be a timedelta strictly between -timedelta(hours=24) and timedelta(hours=24)",
            );
        }
        let tz_name = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        wrap_tz(TzData::Fixed {
            offset_secs: (off_td.total_us / US_PER_SEC) as i64,
            name: tz_name,
        })
    });
    let tz_cls = make_native_obj(
        "type",
        vec![("__call__".to_owned(), tz_call), ("utc".to_owned(), utc_tz)],
    );

    let tzinfo_cls = make_native_obj("type", Vec::new());

    // `date` class with `today`, `fromtimestamp`, `fromordinal`, `fromisoformat`
    let date_call = make_fn("__call__", |args, kw| {
        let y = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "year"))
            .and_then(as_i64)
            .unwrap_or(0);
        let m = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "month"))
            .and_then(as_i64)
            .unwrap_or(0);
        let d = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "day"))
            .and_then(as_i64)
            .unwrap_or(0);
        if let Err(e) = validate_date(y, m, d) {
            return raise_exc("ValueError", e);
        }
        wrap_date(DateData {
            year: y,
            month: m,
            day: d,
        })
    });
    let date_today = make_fn("today", |_, _| {
        let days = current_utc_us().div_euclid(US_PER_DAY) as i64;
        let (y, m, d) = civil_from_days(days);
        wrap_date(DateData {
            year: y,
            month: m,
            day: d,
        })
    });
    let date_fromord = make_fn("fromordinal", |args, _| {
        let ord = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
        match ordinal_to_date(ord) {
            Ok((y, m, d)) => wrap_date(DateData {
                year: y,
                month: m,
                day: d,
            }),
            Err(e) => raise_exc("ValueError", e),
        }
    });
    let date_fromiso = make_fn("fromisoformat", |args, _| {
        let Some(s) = args.first().and_then(|&v| as_str_exact(v)) else {
            return raise_exc("TypeError", "fromisoformat: argument must be str");
        };
        match parse_iso_date(&s) {
            Ok(d) => wrap_date(d),
            Err(e) => raise_exc("ValueError", e),
        }
    });
    let date_fromts = make_fn("fromtimestamp", |args, _| {
        let ts = args.first().and_then(|&v| as_f64(v)).unwrap_or(0.0);
        let days = (ts.floor() as i64).div_euclid(86_400);
        let (y, m, d) = civil_from_days(days);
        wrap_date(DateData {
            year: y,
            month: m,
            day: d,
        })
    });
    let date_cls = make_native_obj(
        "type",
        vec![
            ("__call__".to_owned(), date_call),
            ("today".to_owned(), date_today),
            ("fromordinal".to_owned(), date_fromord),
            ("fromisoformat".to_owned(), date_fromiso),
            ("fromtimestamp".to_owned(), date_fromts),
            (
                "min".to_owned(),
                wrap_date(DateData {
                    year: 1,
                    month: 1,
                    day: 1,
                }),
            ),
            (
                "max".to_owned(),
                wrap_date(DateData {
                    year: 9999,
                    month: 12,
                    day: 31,
                }),
            ),
        ],
    );

    // `time` class with `fromisoformat`
    let time_call = make_fn("__call__", |args, kw| {
        let h = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "hour"))
            .and_then(as_i64)
            .unwrap_or(0);
        let mi = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "minute"))
            .and_then(as_i64)
            .unwrap_or(0);
        let s = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "second"))
            .and_then(as_i64)
            .unwrap_or(0);
        let us = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "microsecond"))
            .and_then(as_i64)
            .unwrap_or(0);
        let fold = kw_get(kw, "fold").and_then(as_i64).unwrap_or(0);
        let tz = match args.get(4).copied().or_else(|| kw_get(kw, "tzinfo")) {
            Some(v) if !v.is_none() => extract_payload::<TzData>(v).map(|t| (*t).clone()),
            _ => None,
        };
        if let Err(e) = validate_time(h, mi, s, us, fold) {
            return raise_exc("ValueError", e);
        }
        wrap_time(TimeData {
            hour: h,
            minute: mi,
            second: s,
            microsecond: us,
            tz,
            fold: fold as u8,
        })
    });
    let time_fromiso = make_fn("fromisoformat", |args, _| {
        let Some(s) = args.first().and_then(|&v| as_str_exact(v)) else {
            return raise_exc("TypeError", "fromisoformat: argument must be str");
        };
        match parse_iso_time(&s) {
            Ok(t) => wrap_time(t),
            Err(e) => raise_exc("ValueError", e),
        }
    });
    let time_cls = make_native_obj(
        "type",
        vec![
            ("__call__".to_owned(), time_call),
            ("fromisoformat".to_owned(), time_fromiso),
        ],
    );

    // `datetime` class with `now`, `today`, `fromtimestamp`, `strptime`, `fromisoformat`, `combine`
    let dt_call = make_fn("__call__", |args, kw| {
        let y = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "year"))
            .and_then(as_i64)
            .unwrap_or(0);
        let m = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "month"))
            .and_then(as_i64)
            .unwrap_or(0);
        let d = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "day"))
            .and_then(as_i64)
            .unwrap_or(0);
        let h = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "hour"))
            .and_then(as_i64)
            .unwrap_or(0);
        let mi = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "minute"))
            .and_then(as_i64)
            .unwrap_or(0);
        let s = args
            .get(5)
            .copied()
            .or_else(|| kw_get(kw, "second"))
            .and_then(as_i64)
            .unwrap_or(0);
        let us = args
            .get(6)
            .copied()
            .or_else(|| kw_get(kw, "microsecond"))
            .and_then(as_i64)
            .unwrap_or(0);
        let fold = kw_get(kw, "fold").and_then(as_i64).unwrap_or(0);
        let tz = match args.get(7).copied().or_else(|| kw_get(kw, "tzinfo")) {
            Some(v) if !v.is_none() => match extract_payload::<TzData>(v) {
                Some(t) => Some((*t).clone()),
                None => return raise_exc("TypeError", "tzinfo argument must be None or tzinfo"),
            },
            _ => None,
        };
        if let Err(e) = validate_date(y, m, d) {
            return raise_exc("ValueError", e);
        }
        if let Err(e) = validate_time(h, mi, s, us, fold) {
            return raise_exc("ValueError", e);
        }
        wrap_datetime(DateTimeData {
            year: y,
            month: m,
            day: d,
            hour: h,
            minute: mi,
            second: s,
            microsecond: us,
            tz,
            fold: fold as u8,
        })
    });
    let dt_now = make_fn("now", |args, kw| {
        let tz = match args.first().copied().or_else(|| kw_get(kw, "tz")) {
            Some(v) if !v.is_none() => extract_payload::<TzData>(v).map(|t| (*t).clone()),
            _ => None,
        };
        match DateTimeData::from_utc_us(current_utc_us(), tz) {
            Ok(dt) => wrap_datetime(dt),
            Err(e) => raise_exc("OverflowError", e),
        }
    });
    let dt_today = make_fn("today", |_, _| {
        match DateTimeData::from_utc_us(current_utc_us(), None) {
            Ok(dt) => wrap_datetime(dt),
            Err(e) => raise_exc("OverflowError", e),
        }
    });
    let dt_fromts = make_fn("fromtimestamp", |args, kw| {
        let Some(ts) = args.first().and_then(|&v| as_f64(v)) else {
            return raise_exc("TypeError", "fromtimestamp() requires numeric timestamp");
        };
        let tz = match args.get(1).copied().or_else(|| kw_get(kw, "tz")) {
            Some(v) if !v.is_none() => match extract_payload::<TzData>(v) {
                Some(t) => Some((*t).clone()),
                None => return raise_exc("TypeError", "tz argument must be None or tzinfo"),
            },
            _ => None,
        };
        let us = (ts * 1_000_000.0).round() as i128;
        match DateTimeData::from_utc_us(us, tz) {
            Ok(dt) => wrap_datetime(dt),
            Err(e) => raise_exc("OverflowError", e),
        }
    });
    let dt_strptime = make_fn("strptime", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "strptime() takes exactly 2 arguments");
        }
        let s = fmt::py_str(args[0]);
        let f = fmt::py_str(args[1]);
        match parse_strptime(&s, &f) {
            Ok(dt) => wrap_datetime(dt),
            Err(e) => raise_exc("ValueError", e),
        }
    });
    let dt_fromiso = make_fn("fromisoformat", |args, _| {
        let Some(s) = args.first().and_then(|&v| as_str_exact(v)) else {
            return raise_exc("TypeError", "fromisoformat: argument must be str");
        };
        match parse_iso_datetime(&s) {
            Ok(dt) => wrap_datetime(dt),
            Err(e) => raise_exc("ValueError", e),
        }
    });
    let dt_combine = make_fn("combine", |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "combine() requires date and time");
        }
        let Some(d) = extract_payload::<DateData>(args[0]) else {
            return raise_exc("TypeError", "combine() argument 1 must be datetime.date");
        };
        let Some(t) = extract_payload::<TimeData>(args[1]) else {
            return raise_exc("TypeError", "combine() argument 2 must be datetime.time");
        };
        let tz = if let Some(tzv) = args.get(2).copied().or_else(|| kw_get(kw, "tzinfo")) {
            if tzv.is_none() {
                None
            } else {
                extract_payload::<TzData>(tzv).map(|z| (*z).clone())
            }
        } else {
            t.tz.clone()
        };
        wrap_datetime(DateTimeData {
            year: d.year,
            month: d.month,
            day: d.day,
            hour: t.hour,
            minute: t.minute,
            second: t.second,
            microsecond: t.microsecond,
            tz,
            fold: t.fold,
        })
    });
    let dt_cls = make_native_obj(
        "type",
        vec![
            ("__call__".to_owned(), dt_call),
            ("now".to_owned(), dt_now),
            ("today".to_owned(), dt_today),
            ("fromtimestamp".to_owned(), dt_fromts),
            ("strptime".to_owned(), dt_strptime),
            ("fromisoformat".to_owned(), dt_fromiso),
            ("combine".to_owned(), dt_combine),
        ],
    );

    make_module(
        name,
        vec![
            ("MINYEAR".to_owned(), py_int_val(MINYEAR)),
            ("MAXYEAR".to_owned(), py_int_val(MAXYEAR)),
            ("UTC".to_owned(), utc_tz),
            ("timedelta".to_owned(), td_cls),
            ("timezone".to_owned(), tz_cls),
            ("tzinfo".to_owned(), tzinfo_cls),
            ("date".to_owned(), date_cls),
            ("time".to_owned(), time_cls),
            ("datetime".to_owned(), dt_cls),
        ],
    )
}

pub(crate) fn build_zoneinfo_module(name: &str) -> PyVal {
    let not_found_cls = ensure_exc_subclass("ZoneInfoNotFoundError", "KeyError");

    let zi_ctor = make_fn("ZoneInfo", |args, kw| {
        let Some(key) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "key"))
            .and_then(as_str_exact)
        else {
            return raise_exc("TypeError", "ZoneInfo() requires string key");
        };
        match load_zoneinfo(&key) {
            Ok(z) => wrap_tz(TzData::Iana(z)),
            Err(msg) => {
                let _ = ensure_exc_subclass("ZoneInfoNotFoundError", "KeyError");
                raise_exc("ZoneInfoNotFoundError", msg)
            }
        }
    });

    let avail_fn = make_fn("available_timezones", |_, _| {
        let mut out = Vec::new();
        let root = Path::new("/usr/share/zoneinfo");
        fn walk(base: &Path, cur: &Path, out: &mut Vec<PyVal>) {
            let Ok(rd) = std::fs::read_dir(cur) else {
                return;
            };
            for ent in rd.flatten() {
                let p = ent.path();
                let fname = ent.file_name();
                let s = fname.to_string_lossy();
                if s.starts_with('.') || matches!(s.as_ref(), "posix" | "right" | "localtime") {
                    continue;
                }
                if p.is_dir() {
                    walk(base, &p, out);
                } else if let Ok(rel) = p.strip_prefix(base)
                    && let Ok(head) = std::fs::read(&p)
                    && head.starts_with(b"TZif")
                {
                    out.push(py_str_val(rel.to_string_lossy().into_owned()));
                }
            }
        }
        walk(root, root, &mut out);
        pyc_rt::dict_storage::alloc_set_from_items(out)
    });

    make_module(
        name,
        vec![
            ("ZoneInfo".to_owned(), zi_ctor),
            ("ZoneInfoNotFoundError".to_owned(), not_found_cls),
            ("available_timezones".to_owned(), avail_fn),
        ],
    )
}

pub(crate) fn build_calendar_module() -> PyVal {
    let isleap_fn = make_fn("isleap", |args, _| {
        let y = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
        PyVal::from_bool(is_leap_year(y))
    });
    let leapdays_fn = make_fn("leapdays", |args, _| {
        let y1 = args.first().and_then(|&v| as_i64(v)).unwrap_or(0) - 1;
        let y2 = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(0) - 1;
        let count = |y: i64| y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400);
        py_int_val(count(y2) - count(y1))
    });
    let weekday_fn = make_fn("weekday", |args, _| {
        let y = args.first().and_then(|&v| as_i64(v)).unwrap_or(1);
        let m = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(1);
        let d = args.get(2).and_then(|&v| as_i64(v)).unwrap_or(1);
        py_int_val(date_weekday(y, m, d))
    });
    let monthrange_fn = make_fn("monthrange", |args, _| {
        let y = args.first().and_then(|&v| as_i64(v)).unwrap_or(1);
        let m = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(1);
        if !(1..=12).contains(&m) {
            return raise_exc("ValueError", format!("bad month number {m}; must be 1-12"));
        }
        py_tuple_val(vec![
            py_int_val(date_weekday(y, m, 1)),
            py_int_val(days_in_month(y, m)),
        ])
    });
    let monthcalendar_fn = make_fn("monthcalendar", |args, _| {
        let y = args.first().and_then(|&v| as_i64(v)).unwrap_or(1);
        let m = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(1);
        if !(1..=12).contains(&m) {
            return raise_exc("ValueError", format!("bad month number {m}; must be 1-12"));
        }
        let first_wd = date_weekday(y, m, 1) as usize;
        let dim = days_in_month(y, m);
        let mut weeks = Vec::new();
        let mut week = vec![0i64; 7];
        let mut col = first_wd;
        for day in 1..=dim {
            week[col] = day;
            col += 1;
            if col == 7 {
                weeks.push(py_list_val(week.iter().map(|&x| py_int_val(x)).collect()));
                week = vec![0i64; 7];
                col = 0;
            }
        }
        if col > 0 {
            weeks.push(py_list_val(week.iter().map(|&x| py_int_val(x)).collect()));
        }
        py_list_val(weeks)
    });
    let timegm_fn = make_fn("timegm", |args, _| {
        let Some(&tup) = args.first() else {
            return raise_exc("TypeError", "timegm() requires a 6-tuple");
        };
        let items = ops::collect_iterable(tup);
        if items.len() < 6 {
            return raise_exc("TypeError", "timegm() requires at least 6 fields");
        }
        let y = as_i64(items[0]).unwrap_or(1970);
        let m = as_i64(items[1]).unwrap_or(1);
        let d = as_i64(items[2]).unwrap_or(1);
        let h = as_i64(items[3]).unwrap_or(0);
        let mi = as_i64(items[4]).unwrap_or(0);
        let s = as_i64(items[5]).unwrap_or(0);
        py_int_val(days_from_civil(y, m, d) * 86_400 + h * 3600 + mi * 60 + s)
    });

    make_module(
        "calendar",
        vec![
            ("isleap".to_owned(), isleap_fn),
            ("leapdays".to_owned(), leapdays_fn),
            ("weekday".to_owned(), weekday_fn),
            ("monthrange".to_owned(), monthrange_fn),
            ("monthcalendar".to_owned(), monthcalendar_fn),
            ("timegm".to_owned(), timegm_fn),
            (
                "day_name".to_owned(),
                py_list_val(DAY_NAMES.iter().map(|&s| py_str_val(s)).collect()),
            ),
            (
                "day_abbr".to_owned(),
                py_list_val(DAY_ABBRS.iter().map(|&s| py_str_val(s)).collect()),
            ),
            (
                "month_name".to_owned(),
                py_list_val(MONTH_NAMES.iter().map(|&s| py_str_val(s)).collect()),
            ),
            (
                "month_abbr".to_owned(),
                py_list_val(MONTH_ABBRS.iter().map(|&s| py_str_val(s)).collect()),
            ),
            ("MONDAY".to_owned(), py_int_val(0)),
            ("TUESDAY".to_owned(), py_int_val(1)),
            ("WEDNESDAY".to_owned(), py_int_val(2)),
            ("THURSDAY".to_owned(), py_int_val(3)),
            ("FRIDAY".to_owned(), py_int_val(4)),
            ("SATURDAY".to_owned(), py_int_val(5)),
            ("SUNDAY".to_owned(), py_int_val(6)),
        ],
    )
}
