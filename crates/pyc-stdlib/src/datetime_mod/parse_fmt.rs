//! Core date/time/timedelta types, `strftime`, `strptime`, and ISO parsers.

#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TimedeltaData {
    pub(super) total_us: i128,
}

impl TimedeltaData {
    pub(super) fn from_parts(days: i64, secs: i64, us: i64) -> Self {
        let total = i128::from(days) * US_PER_DAY + i128::from(secs) * US_PER_SEC + i128::from(us);
        Self { total_us: total }
    }

    pub(super) fn normalized(self) -> (i64, i64, i64) {
        let days = self.total_us.div_euclid(US_PER_DAY);
        let rem_us = self.total_us.rem_euclid(US_PER_DAY);
        let secs = rem_us / US_PER_SEC;
        let us = rem_us % US_PER_SEC;
        (days as i64, secs as i64, us as i64)
    }

    pub(super) fn total_seconds(self) -> f64 {
        (self.total_us as f64) / 1_000_000.0
    }

    pub(super) fn format_str(self) -> String {
        let (d, s, us) = self.normalized();
        let h = s / 3600;
        let m = (s % 3600) / 60;
        let sec = s % 60;
        let time_s = if us != 0 {
            format!("{h}:{m:02}:{sec:02}.{us:06}")
        } else {
            format!("{h}:{m:02}:{sec:02}")
        };
        if d == 0 {
            time_s
        } else if d == 1 || d == -1 {
            format!("{d} day, {time_s}")
        } else {
            format!("{d} days, {time_s}")
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum TzData {
    Fixed {
        offset_secs: i64,
        name: Option<String>,
    },
    Iana(Arc<TzifZone>),
}

impl TzData {
    pub(super) fn utc() -> Self {
        Self::Fixed {
            offset_secs: 0,
            name: Some("UTC".to_owned()),
        }
    }

    pub(super) fn utcoffset_for_dt(&self, dt: &DateTimeData) -> i64 {
        match self {
            Self::Fixed { offset_secs, .. } => *offset_secs,
            Self::Iana(z) => z.info_for_local(dt.wall_secs(), dt.fold).0,
        }
    }

    pub(super) fn dst_for_dt(&self, dt: &DateTimeData) -> Option<i64> {
        match self {
            Self::Fixed { .. } => None,
            Self::Iana(z) => Some(z.info_for_local(dt.wall_secs(), dt.fold).1),
        }
    }

    pub(super) fn tzname_for_dt(&self, dt: Option<&DateTimeData>) -> String {
        match self {
            Self::Fixed { offset_secs, name } => {
                if let Some(n) = name {
                    return n.clone();
                }
                if *offset_secs == 0 {
                    return "UTC".to_owned();
                }
                let sign = if *offset_secs < 0 { '-' } else { '+' };
                let abs = offset_secs.abs();
                let h = abs / 3600;
                let m = (abs % 3600) / 60;
                let s = abs % 60;
                if s == 0 {
                    format!("UTC{sign}{h:02}:{m:02}")
                } else {
                    format!("UTC{sign}{h:02}:{m:02}:{s:02}")
                }
            }
            Self::Iana(z) => match dt {
                Some(d) => z.info_for_local(d.wall_secs(), d.fold).2,
                None => z.key.clone(),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct DateData {
    pub(super) year: i64,
    pub(super) month: i64,
    pub(super) day: i64,
}

#[derive(Clone, Debug)]
pub(super) struct TimeData {
    pub(super) hour: i64,
    pub(super) minute: i64,
    pub(super) second: i64,
    pub(super) microsecond: i64,
    pub(super) tz: Option<TzData>,
    pub(super) fold: u8,
}

#[derive(Clone, Debug)]
pub(super) struct DateTimeData {
    pub(super) year: i64,
    pub(super) month: i64,
    pub(super) day: i64,
    pub(super) hour: i64,
    pub(super) minute: i64,
    pub(super) second: i64,
    pub(super) microsecond: i64,
    pub(super) tz: Option<TzData>,
    pub(super) fold: u8,
}

impl DateTimeData {
    pub(super) fn wall_secs(&self) -> i64 {
        days_from_civil(self.year, self.month, self.day) * 86_400
            + self.hour * 3600
            + self.minute * 60
            + self.second
    }

    pub(super) fn wall_us(&self) -> i128 {
        i128::from(self.wall_secs()) * US_PER_SEC + i128::from(self.microsecond)
    }

    pub(super) fn utc_us(&self) -> i128 {
        let off = self
            .tz
            .as_ref()
            .map_or(0i64, |tz| tz.utcoffset_for_dt(self));
        self.wall_us() - i128::from(off) * US_PER_SEC
    }

    pub(super) fn from_wall_us(us: i128, tz: Option<TzData>, fold: u8) -> Result<Self, String> {
        let days = us.div_euclid(US_PER_DAY) as i64;
        let rem = us.rem_euclid(US_PER_DAY);
        let secs = (rem / US_PER_SEC) as i64;
        let micro = (rem % US_PER_SEC) as i64;
        let (year, month, day) = civil_from_days(days);
        validate_date(year, month, day)?;
        Ok(Self {
            year,
            month,
            day,
            hour: secs / 3600,
            minute: (secs % 3600) / 60,
            second: secs % 60,
            microsecond: micro,
            tz,
            fold,
        })
    }

    pub(super) fn from_utc_us(utc_us: i128, tz: Option<TzData>) -> Result<Self, String> {
        let utc_secs = utc_us.div_euclid(US_PER_SEC) as i64;
        let micro = utc_us.rem_euclid(US_PER_SEC) as i64;
        let (wall_secs, fold) = match &tz {
            None => (utc_secs, 0),
            Some(TzData::Fixed { offset_secs, .. }) => (utc_secs + *offset_secs, 0),
            Some(TzData::Iana(z)) => z.local_and_fold_from_utc(utc_secs),
        };
        let wall_us = i128::from(wall_secs) * US_PER_SEC + i128::from(micro);
        Self::from_wall_us(wall_us, tz, fold)
    }

    pub(super) fn format_offset(off_secs: i64, colon: bool) -> String {
        let sign = if off_secs < 0 { '-' } else { '+' };
        let abs = off_secs.abs();
        let h = abs / 3600;
        let m = (abs % 3600) / 60;
        let s = abs % 60;
        if colon {
            if s == 0 {
                format!("{sign}{h:02}:{m:02}")
            } else {
                format!("{sign}{h:02}:{m:02}:{s:02}")
            }
        } else if s == 0 {
            format!("{sign}{h:02}{m:02}")
        } else {
            format!("{sign}{h:02}{m:02}{s:02}")
        }
    }

    pub(super) fn isoformat(&self, sep: &str, timespec: &str) -> String {
        let time_s = match timespec {
            "hours" => format!("{:02}", self.hour),
            "minutes" => format!("{:02}:{:02}", self.hour, self.minute),
            "seconds" => format!("{:02}:{:02}:{:02}", self.hour, self.minute, self.second),
            "milliseconds" => format!(
                "{:02}:{:02}:{:02}.{:03}",
                self.hour,
                self.minute,
                self.second,
                self.microsecond / 1000
            ),
            "microseconds" => format!(
                "{:02}:{:02}:{:02}.{:06}",
                self.hour, self.minute, self.second, self.microsecond
            ),
            _ => {
                if self.microsecond != 0 {
                    format!(
                        "{:02}:{:02}:{:02}.{:06}",
                        self.hour, self.minute, self.second, self.microsecond
                    )
                } else {
                    format!("{:02}:{:02}:{:02}", self.hour, self.minute, self.second)
                }
            }
        };
        let mut out = format!(
            "{:04}-{:02}-{:02}{sep}{time_s}",
            self.year, self.month, self.day
        );
        if let Some(ref tz) = self.tz {
            out.push_str(&Self::format_offset(tz.utcoffset_for_dt(self), true));
        }
        out
    }
}

// =========================================================================
// `strftime` & `strptime` & `fromisoformat`
// =========================================================================

pub(super) fn format_strftime(dt: &DateTimeData, fmt_str: &str) -> String {
    let mut out = String::with_capacity(fmt_str.len() + 16);
    let mut chars = fmt_str.chars();
    let wd = date_weekday(dt.year, dt.month, dt.day) as usize;
    let doy = date_day_of_year(dt.year, dt.month, dt.day);
    let (iso_y, iso_w, iso_wd) = date_iso_calendar(dt.year, dt.month, dt.day);

    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let Some(code) = chars.next() else {
            out.push('%');
            break;
        };
        match code {
            '%' => out.push('%'),
            'Y' => out.push_str(&format!("{:04}", dt.year)),
            'y' => out.push_str(&format!("{:02}", dt.year.rem_euclid(100))),
            'm' => out.push_str(&format!("{:02}", dt.month)),
            'd' => out.push_str(&format!("{:02}", dt.day)),
            'H' => out.push_str(&format!("{:02}", dt.hour)),
            'I' => {
                let h12 = match dt.hour % 12 {
                    0 => 12,
                    v => v,
                };
                out.push_str(&format!("{h12:02}"));
            }
            'p' => out.push_str(if dt.hour < 12 { "AM" } else { "PM" }),
            'M' => out.push_str(&format!("{:02}", dt.minute)),
            'S' => out.push_str(&format!("{:02}", dt.second)),
            'f' => out.push_str(&format!("{:06}", dt.microsecond)),
            'j' => out.push_str(&format!("{doy:03}")),
            'w' => out.push_str(&format!("{}", (wd + 1) % 7)), // 0=Sunday..6=Saturday
            'u' => out.push_str(&format!("{iso_wd}")),
            'a' => out.push_str(DAY_ABBRS[wd]),
            'A' => out.push_str(DAY_NAMES[wd]),
            'b' => out.push_str(MONTH_ABBRS[dt.month as usize]),
            'B' => out.push_str(MONTH_NAMES[dt.month as usize]),
            'G' => out.push_str(&format!("{iso_y:04}")),
            'V' => out.push_str(&format!("{iso_w:02}")),
            'z' => {
                if let Some(ref tz) = dt.tz {
                    out.push_str(&DateTimeData::format_offset(tz.utcoffset_for_dt(dt), false));
                }
            }
            'Z' => {
                if let Some(ref tz) = dt.tz {
                    out.push_str(&tz.tzname_for_dt(Some(dt)));
                }
            }
            'x' => out.push_str(&format!(
                "{:02}/{:02}/{:02}",
                dt.month,
                dt.day,
                dt.year.rem_euclid(100)
            )),
            'X' => out.push_str(&format!("{:02}:{:02}:{:02}", dt.hour, dt.minute, dt.second)),
            'c' => out.push_str(&format!(
                "{} {} {:2} {:02}:{:02}:{:02} {:04}",
                DAY_ABBRS[wd],
                MONTH_ABBRS[dt.month as usize],
                dt.day,
                dt.hour,
                dt.minute,
                dt.second,
                dt.year
            )),
            other => {
                out.push('%');
                out.push(other);
            }
        }
    }
    out
}

pub(super) fn parse_strptime(input: &str, fmt_str: &str) -> Result<DateTimeData, String> {
    let mut year = 1900i64;
    let mut month = 1i64;
    let mut day = 1i64;
    let mut hour = 0i64;
    let mut minute = 0i64;
    let mut second = 0i64;
    let mut microsecond = 0i64;
    let mut is_pm: Option<bool> = None;
    let mut tz: Option<TzData> = None;

    let mut inp = input;
    let mut fchars = fmt_str.chars().peekable();

    let read_digits = |s: &mut &str, max_len: usize| -> Option<String> {
        let mut end = 0usize;
        for (idx, c) in s.char_indices() {
            if c.is_ascii_digit() && end < max_len {
                end = idx + c.len_utf8();
            } else {
                break;
            }
        }
        if end == 0 {
            return None;
        }
        let tok = s[..end].to_owned();
        *s = &s[end..];
        Some(tok)
    };

    while let Some(fc) = fchars.next() {
        if fc.is_whitespace() {
            inp = inp.trim_start();
            continue;
        }
        if fc != '%' {
            let Some(rest) = inp.strip_prefix(fc) else {
                return Err(format!(
                    "time data '{input}' does not match format '{fmt_str}'"
                ));
            };
            inp = rest;
            continue;
        }
        let Some(code) = fchars.next() else {
            return Err("stray % in strptime format".to_owned());
        };
        match code {
            '%' => {
                inp = inp.strip_prefix('%').ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
            }
            'Y' => {
                let d = read_digits(&mut inp, 4).ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
                year = d.parse::<i64>().map_err(|_| "invalid year".to_owned())?;
            }
            'y' => {
                let d = read_digits(&mut inp, 2).ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
                let v = d.parse::<i64>().map_err(|_| "invalid year".to_owned())?;
                year = if v >= 69 { 1900 + v } else { 2000 + v };
            }
            'm' => {
                let d = read_digits(&mut inp, 2).ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
                month = d.parse::<i64>().map_err(|_| "invalid month".to_owned())?;
            }
            'd' => {
                let d = read_digits(&mut inp, 2).ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
                day = d.parse::<i64>().map_err(|_| "invalid day".to_owned())?;
            }
            'H' | 'I' => {
                let d = read_digits(&mut inp, 2).ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
                hour = d.parse::<i64>().map_err(|_| "invalid hour".to_owned())?;
            }
            'M' => {
                let d = read_digits(&mut inp, 2).ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
                minute = d.parse::<i64>().map_err(|_| "invalid minute".to_owned())?;
            }
            'S' => {
                let d = read_digits(&mut inp, 2).ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
                second = d.parse::<i64>().map_err(|_| "invalid second".to_owned())?;
            }
            'f' => {
                let mut d = read_digits(&mut inp, 6).ok_or_else(|| {
                    format!("time data '{input}' does not match format '{fmt_str}'")
                })?;
                while d.len() < 6 {
                    d.push('0');
                }
                microsecond = d
                    .parse::<i64>()
                    .map_err(|_| "invalid microsecond".to_owned())?;
            }
            'p' => {
                let up = inp.get(..2).map(str::to_ascii_uppercase);
                match up.as_deref() {
                    Some("AM") => {
                        is_pm = Some(false);
                        inp = &inp[2..];
                    }
                    Some("PM") => {
                        is_pm = Some(true);
                        inp = &inp[2..];
                    }
                    _ => {
                        return Err(format!(
                            "time data '{input}' does not match format '{fmt_str}'"
                        ));
                    }
                }
            }
            'b' | 'B' => {
                let names = if code == 'b' {
                    &MONTH_ABBRS[1..]
                } else {
                    &MONTH_NAMES[1..]
                };
                let mut matched = false;
                for (i, &nm) in names.iter().enumerate() {
                    if inp.len() >= nm.len() && inp[..nm.len()].eq_ignore_ascii_case(nm) {
                        month = (i + 1) as i64;
                        inp = &inp[nm.len()..];
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    return Err(format!(
                        "time data '{input}' does not match format '{fmt_str}'"
                    ));
                }
            }
            'a' | 'A' => {
                let names = if code == 'a' {
                    &DAY_ABBRS[..]
                } else {
                    &DAY_NAMES[..]
                };
                let mut matched = false;
                for &nm in names {
                    if inp.len() >= nm.len() && inp[..nm.len()].eq_ignore_ascii_case(nm) {
                        inp = &inp[nm.len()..];
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    return Err(format!(
                        "time data '{input}' does not match format '{fmt_str}'"
                    ));
                }
            }
            'z' => {
                if let Some(rest) = inp.strip_prefix('Z').or_else(|| inp.strip_prefix('z')) {
                    tz = Some(TzData::utc());
                    inp = rest;
                } else {
                    let sign = if let Some(r) = inp.strip_prefix('+') {
                        inp = r;
                        1i64
                    } else if let Some(r) = inp.strip_prefix('-') {
                        inp = r;
                        -1i64
                    } else {
                        return Err(format!(
                            "time data '{input}' does not match format '{fmt_str}'"
                        ));
                    };
                    let hh = read_digits(&mut inp, 2)
                        .ok_or_else(|| "invalid %z offset".to_owned())?
                        .parse::<i64>()
                        .map_err(|_| "invalid %z hour".to_owned())?;
                    if let Some(r) = inp.strip_prefix(':') {
                        inp = r;
                    }
                    let mm = read_digits(&mut inp, 2)
                        .ok_or_else(|| "invalid %z offset".to_owned())?
                        .parse::<i64>()
                        .map_err(|_| "invalid %z minute".to_owned())?;
                    let mut ss = 0i64;
                    if let Some(r) = inp.strip_prefix(':') {
                        inp = r;
                        ss = read_digits(&mut inp, 2)
                            .unwrap_or_else(|| "0".to_owned())
                            .parse::<i64>()
                            .unwrap_or(0);
                    }
                    let off_secs = sign * (hh * 3600 + mm * 60 + ss);
                    tz = Some(TzData::Fixed {
                        offset_secs: off_secs,
                        name: if off_secs == 0 {
                            Some("UTC".to_owned())
                        } else {
                            None
                        },
                    });
                }
            }
            _ => {
                return Err(format!("'{code}' is a bad directive in format '{fmt_str}'"));
            }
        }
    }
    if !inp.is_empty() {
        return Err(format!("unconverted data remains: {inp}"));
    }
    if let Some(pm) = is_pm {
        if pm && hour < 12 {
            hour += 12;
        } else if !pm && hour == 12 {
            hour = 0;
        }
    }
    validate_date(year, month, day)?;
    validate_time(hour, minute, second, microsecond, 0)?;
    Ok(DateTimeData {
        year,
        month,
        day,
        hour,
        minute,
        second,
        microsecond,
        tz,
        fold: 0,
    })
}

pub(super) fn parse_iso_date(s: &str) -> Result<DateData, String> {
    if s.len() == 10 && &s[4..5] == "-" && &s[7..8] == "-" {
        let y = s[0..4]
            .parse::<i64>()
            .map_err(|_| format!("Invalid isoformat string: '{s}'"))?;
        let m = s[5..7]
            .parse::<i64>()
            .map_err(|_| format!("Invalid isoformat string: '{s}'"))?;
        let d = s[8..10]
            .parse::<i64>()
            .map_err(|_| format!("Invalid isoformat string: '{s}'"))?;
        validate_date(y, m, d)?;
        return Ok(DateData {
            year: y,
            month: m,
            day: d,
        });
    }
    if s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()) {
        let y = s[0..4]
            .parse::<i64>()
            .map_err(|_| format!("Invalid isoformat string: '{s}'"))?;
        let m = s[4..6]
            .parse::<i64>()
            .map_err(|_| format!("Invalid isoformat string: '{s}'"))?;
        let d = s[6..8]
            .parse::<i64>()
            .map_err(|_| format!("Invalid isoformat string: '{s}'"))?;
        validate_date(y, m, d)?;
        return Ok(DateData {
            year: y,
            month: m,
            day: d,
        });
    }
    Err(format!("Invalid isoformat string: '{s}'"))
}

pub(super) fn parse_iso_time(s: &str) -> Result<TimeData, String> {
    let mut rest = s;
    let tz = if let Some(prefix) = rest.strip_suffix('Z').or_else(|| rest.strip_suffix('z')) {
        rest = prefix;
        Some(TzData::utc())
    } else if let Some(tz_pos) = rest.rfind(['+', '-']) {
        let tz_s = &rest[tz_pos..];
        rest = &rest[..tz_pos];
        let sign = if tz_s.starts_with('-') { -1i64 } else { 1i64 };
        let body = &tz_s[1..];
        let parts: Vec<&str> = body.split(':').collect();
        let (hh, mm, ss) = if parts.len() == 1 && body.len() == 4 {
            (
                body[0..2]
                    .parse::<i64>()
                    .map_err(|_| format!("Invalid isoformat string: '{s}'"))?,
                body[2..4]
                    .parse::<i64>()
                    .map_err(|_| format!("Invalid isoformat string: '{s}'"))?,
                0i64,
            )
        } else {
            let h = parts
                .first()
                .and_then(|x| x.parse::<i64>().ok())
                .ok_or_else(|| format!("Invalid isoformat string: '{s}'"))?;
            let m = parts
                .get(1)
                .and_then(|x| x.parse::<i64>().ok())
                .unwrap_or(0);
            let sec = parts
                .get(2)
                .and_then(|x| x.parse::<i64>().ok())
                .unwrap_or(0);
            (h, m, sec)
        };
        let off = sign * (hh * 3600 + mm * 60 + ss);
        Some(TzData::Fixed {
            offset_secs: off,
            name: if off == 0 {
                Some("UTC".to_owned())
            } else {
                None
            },
        })
    } else {
        None
    };

    let (hms, frac) = match rest.split_once('.') {
        Some((a, b)) => (a, Some(b)),
        None => (rest, None),
    };
    let parts: Vec<&str> = hms.split(':').collect();
    let hour = parts
        .first()
        .and_then(|x| x.parse::<i64>().ok())
        .ok_or_else(|| format!("Invalid isoformat string: '{s}'"))?;
    let minute = parts
        .get(1)
        .and_then(|x| x.parse::<i64>().ok())
        .unwrap_or(0);
    let second = parts
        .get(2)
        .and_then(|x| x.parse::<i64>().ok())
        .unwrap_or(0);
    let microsecond = if let Some(f) = frac {
        let mut padded = f.chars().take(6).collect::<String>();
        while padded.len() < 6 {
            padded.push('0');
        }
        padded
            .parse::<i64>()
            .map_err(|_| format!("Invalid isoformat string: '{s}'"))?
    } else {
        0
    };
    validate_time(hour, minute, second, microsecond, 0)?;
    Ok(TimeData {
        hour,
        minute,
        second,
        microsecond,
        tz,
        fold: 0,
    })
}

pub(super) fn parse_iso_datetime(s: &str) -> Result<DateTimeData, String> {
    if s.len() <= 10 {
        let d = parse_iso_date(s)?;
        return Ok(DateTimeData {
            year: d.year,
            month: d.month,
            day: d.day,
            hour: 0,
            minute: 0,
            second: 0,
            microsecond: 0,
            tz: None,
            fold: 0,
        });
    }
    let date_len = if s.as_bytes().get(4) == Some(&b'-') {
        10
    } else {
        8
    };
    let d = parse_iso_date(&s[..date_len])?;
    let rest = &s[date_len + 1..];
    let t = parse_iso_time(rest)?;
    Ok(DateTimeData {
        year: d.year,
        month: d.month,
        day: d.day,
        hour: t.hour,
        minute: t.minute,
        second: t.second,
        microsecond: t.microsecond,
        tz: t.tz,
        fold: 0,
    })
}

// =========================================================================
// Python Object Wrappers (`timedelta`, `timezone`, `ZoneInfo`, `date`, `time`, `datetime`)
// =========================================================================
