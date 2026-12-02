//! Phase 33 Date, Time & IANA Timezone Stdlib: `datetime`, `zoneinfo` (TZif v2/v3 + PEP 495),
//! and `calendar` — 100% pure safe Rust, zero `unsafe`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use pyc_rt::fmt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_f64, as_i64, as_str_exact, ensure_exc_subclass, extract_payload, kw_get, make_fn,
    make_module, make_native_obj, make_native_obj_with, py_int_val, py_list_val, py_str_val,
    py_tuple_val, raise_exc,
};

mod module_builders;
mod parse_fmt;
mod wrappers;

#[allow(unused_imports)]
use module_builders::*;
pub(crate) use module_builders::{
    build_calendar_module, build_datetime_module, build_zoneinfo_module,
};
#[allow(unused_imports)]
use parse_fmt::*;
#[allow(unused_imports)]
use wrappers::*;

const MINYEAR: i64 = 1;
const MAXYEAR: i64 = 9999;
const UNIX_EPOCH_ORDINAL: i64 = 719_163; // date(1970, 1, 1).toordinal()
const US_PER_SEC: i128 = 1_000_000;
const US_PER_DAY: i128 = 86_400 * US_PER_SEC;

const DAY_NAMES: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];
const DAY_ABBRS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const MONTH_NAMES: [&str; 13] = [
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const MONTH_ABBRS: [&str; 13] = [
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

// =========================================================================
// Proleptic Gregorian Calendar Math (Howard Hinnant Exact Algorithms)
// =========================================================================

#[inline]
fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

#[inline]
fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Days since 1970-01-01 (can be negative).
#[inline]
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = y_adj.div_euclid(400);
    let yoe = y_adj - era * 400;
    let m_adj = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * m_adj + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Converts days since 1970-01-01 back to `(year, month, day)`.
#[inline]
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d)
}

#[inline]
fn date_to_ordinal(y: i64, m: i64, d: i64) -> i64 {
    days_from_civil(y, m, d) + UNIX_EPOCH_ORDINAL
}

#[inline]
fn ordinal_to_date(ord: i64) -> Result<(i64, i64, i64), &'static str> {
    if ord < 1 {
        return Err("ordinal must be >= 1");
    }
    let (y, m, d) = civil_from_days(ord - UNIX_EPOCH_ORDINAL);
    if !(MINYEAR..=MAXYEAR).contains(&y) {
        return Err("year out of range");
    }
    Ok((y, m, d))
}

/// Monday = 0, ..., Sunday = 6 (Python `date.weekday()`).
#[inline]
fn date_weekday(y: i64, m: i64, d: i64) -> i64 {
    // 1970-01-01 was Thursday (3).
    (days_from_civil(y, m, d) + 3).rem_euclid(7)
}

fn date_day_of_year(y: i64, m: i64, d: i64) -> i64 {
    days_from_civil(y, m, d) - days_from_civil(y, 1, 1) + 1
}

fn date_iso_calendar(y: i64, m: i64, d: i64) -> (i64, i64, i64) {
    let iso_wd = date_weekday(y, m, d) + 1; // 1..=7
    let ordinal = date_to_ordinal(y, m, d);
    // Thursday of the same ISO week determines the ISO year.
    let thu_ord = ordinal + (4 - iso_wd);
    let (iso_y, _, _) = civil_from_days(thu_ord - UNIX_EPOCH_ORDINAL);
    let jan4_ord = date_to_ordinal(iso_y, 1, 4);
    let jan4_wd = date_weekday(iso_y, 1, 4) + 1;
    let week1_mon = jan4_ord - (jan4_wd - 1);
    let iso_w = (ordinal - week1_mon) / 7 + 1;
    (iso_y, iso_w, iso_wd)
}

fn validate_date(y: i64, m: i64, d: i64) -> Result<(), String> {
    if !(MINYEAR..=MAXYEAR).contains(&y) {
        return Err(format!("year {y} is out of range"));
    }
    if !(1..=12).contains(&m) {
        return Err(format!("month must be in 1..12, not {m}"));
    }
    let dim = days_in_month(y, m);
    if !(1..=dim).contains(&d) {
        return Err(format!("day is out of range for month: {d}"));
    }
    Ok(())
}

fn validate_time(h: i64, mi: i64, s: i64, us: i64, fold: i64) -> Result<(), String> {
    if !(0..=23).contains(&h) {
        return Err(format!("hour must be in 0..23, not {h}"));
    }
    if !(0..=59).contains(&mi) {
        return Err(format!("minute must be in 0..59, not {mi}"));
    }
    if !(0..=59).contains(&s) {
        return Err(format!("second must be in 0..59, not {s}"));
    }
    if !(0..=999_999).contains(&us) {
        return Err(format!("microsecond must be in 0..999999, not {us}"));
    }
    if fold != 0 && fold != 1 {
        return Err(format!("fold must be either 0 or 1, not {fold}"));
    }
    Ok(())
}

// =========================================================================
// TZif v2/v3 Binary Parser + POSIX TZ Footer (RFC 8536 & PEP 495)
// =========================================================================

#[derive(Clone, Debug)]
struct TtInfo {
    utoff: i64,
    isdst: bool,
    abbr: String,
}

#[derive(Clone, Debug)]
struct PosixRule {
    month: i64,
    week: i64, // 1..=5 (5 = last occurrence in month)
    day: i64,  // 0 = Sunday .. 6 = Saturday
    time_secs: i64,
}

#[derive(Clone, Debug)]
struct PosixTz {
    std_abbr: String,
    std_off: i64, // positive east of UTC (opposite of POSIX sign)
    dst_abbr: Option<String>,
    dst_off: i64,
    dst_start: Option<PosixRule>,
    dst_end: Option<PosixRule>,
}

#[derive(Clone, Debug)]
struct TzifZone {
    key: String,
    transitions: Vec<i64>,
    type_indices: Vec<usize>,
    ttinfos: Vec<TtInfo>,
    posix: Option<PosixTz>,
}

fn parse_posix_offset(s: &str, pos: &mut usize) -> Option<i64> {
    let bytes = s.as_bytes();
    let mut sign = 1i64;
    if *pos < bytes.len() && bytes[*pos] == b'-' {
        sign = -1;
        *pos += 1;
    } else if *pos < bytes.len() && bytes[*pos] == b'+' {
        *pos += 1;
    }
    let read_num = |p: &mut usize| -> Option<i64> {
        let start = *p;
        while *p < bytes.len() && bytes[*p].is_ascii_digit() {
            *p += 1;
        }
        if *p == start {
            None
        } else {
            s[start..*p].parse::<i64>().ok()
        }
    };
    let h = read_num(pos)?;
    let mut m = 0i64;
    let mut sec = 0i64;
    if *pos < bytes.len() && bytes[*pos] == b':' {
        *pos += 1;
        m = read_num(pos).unwrap_or(0);
        if *pos < bytes.len() && bytes[*pos] == b':' {
            *pos += 1;
            sec = read_num(pos).unwrap_or(0);
        }
    }
    // POSIX sign is inverted relative to ISO/UTC east-positive offset!
    Some(-sign * (h * 3600 + m * 60 + sec))
}

fn parse_posix_abbr(s: &str, pos: &mut usize) -> Option<String> {
    let bytes = s.as_bytes();
    if *pos >= bytes.len() {
        return None;
    }
    if bytes[*pos] == b'<' {
        *pos += 1;
        let start = *pos;
        while *pos < bytes.len() && bytes[*pos] != b'>' {
            *pos += 1;
        }
        let abbr = s[start..*pos].to_owned();
        if *pos < bytes.len() {
            *pos += 1;
        }
        return Some(abbr);
    }
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_alphabetic() {
        *pos += 1;
    }
    if *pos == start {
        None
    } else {
        Some(s[start..*pos].to_owned())
    }
}

fn parse_posix_m_rule(s: &str) -> Option<PosixRule> {
    let (date_part, time_part) = match s.split_once('/') {
        Some((d, t)) => (d, Some(t)),
        None => (s, None),
    };
    let rest = date_part.strip_prefix('M')?;
    let mut parts = rest.split('.');
    let month = parts.next()?.parse::<i64>().ok()?;
    let week = parts.next()?.parse::<i64>().ok()?;
    let day = parts.next()?.parse::<i64>().ok()?;
    let time_secs = if let Some(tp) = time_part {
        let mut p = 0usize;
        // Time inside rule uses normal positive sign, so negate `parse_posix_offset`.
        -parse_posix_offset(tp, &mut p).unwrap_or(-7200)
    } else {
        7200 // 02:00:00 default
    };
    Some(PosixRule {
        month,
        week,
        day,
        time_secs,
    })
}

fn parse_posix_tz(raw: &str) -> Option<PosixTz> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (head, rules_opt) = match s.split_once(',') {
        Some((h, r)) => (h, Some(r)),
        None => (s, None),
    };
    let mut pos = 0usize;
    let std_abbr = parse_posix_abbr(head, &mut pos)?;
    let std_off = parse_posix_offset(head, &mut pos)?;
    let (dst_abbr, dst_off) = if pos < head.len() {
        let da = parse_posix_abbr(head, &mut pos);
        let doff = if pos < head.len() {
            parse_posix_offset(head, &mut pos).unwrap_or(std_off + 3600)
        } else {
            std_off + 3600
        };
        (da, doff)
    } else {
        (None, std_off)
    };
    let (dst_start, dst_end) = if let Some(rules) = rules_opt {
        if let Some((rs, re)) = rules.split_once(',') {
            (parse_posix_m_rule(rs), parse_posix_m_rule(re))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    Some(PosixTz {
        std_abbr,
        std_off,
        dst_abbr,
        dst_off,
        dst_start,
        dst_end,
    })
}

fn posix_rule_utc_secs(year: i64, rule: &PosixRule, active_off: i64) -> i64 {
    // Convert POSIX weekday (0=Sun..6=Sat) to Python weekday (0=Mon..6=Sun).
    let target_wd = (rule.day + 6) % 7;
    let first_wd = date_weekday(year, rule.month, 1);
    let delta = (target_wd - first_wd).rem_euclid(7);
    let mut dom = 1 + delta + (rule.week - 1) * 7;
    let dim = days_in_month(year, rule.month);
    while dom > dim {
        dom -= 7;
    }
    let local_secs = days_from_civil(year, rule.month, dom) * 86_400 + rule.time_secs;
    local_secs - active_off
}

fn parse_tzif_bytes(key: String, data: &[u8]) -> Result<TzifZone, String> {
    if data.len() < 44 || &data[0..4] != b"TZif" {
        return Err(format!("invalid TZif file for timezone '{key}'"));
    }
    let read_u32 = |off: usize| -> Result<usize, String> {
        let b: [u8; 4] = data
            .get(off..off + 4)
            .ok_or_else(|| "truncated TZif header".to_owned())?
            .try_into()
            .map_err(|_| "truncated TZif u32".to_owned())?;
        Ok(u32::from_be_bytes(b) as usize)
    };
    let read_i32 = |off: usize| -> Result<i32, String> {
        let b: [u8; 4] = data
            .get(off..off + 4)
            .ok_or_else(|| "truncated TZif i32".to_owned())?
            .try_into()
            .map_err(|_| "truncated TZif i32".to_owned())?;
        Ok(i32::from_be_bytes(b))
    };
    let read_i64 = |off: usize| -> Result<i64, String> {
        let b: [u8; 8] = data
            .get(off..off + 8)
            .ok_or_else(|| "truncated TZif i64".to_owned())?
            .try_into()
            .map_err(|_| "truncated TZif i64".to_owned())?;
        Ok(i64::from_be_bytes(b))
    };

    let version = data[4];
    let mut base = 0usize;
    let is_64 = if version == b'2' || version == b'3' || version == b'4' {
        let v1_isut = read_u32(20)?;
        let v1_isstd = read_u32(24)?;
        let v1_leap = read_u32(28)?;
        let v1_time = read_u32(32)?;
        let v1_type = read_u32(36)?;
        let v1_char = read_u32(40)?;
        let v1_size =
            44 + v1_time * 4 + v1_time + v1_type * 6 + v1_char + v1_leap * 8 + v1_isstd + v1_isut;
        if v1_size + 44 <= data.len() && &data[v1_size..v1_size + 4] == b"TZif" {
            base = v1_size;
            true
        } else {
            false
        }
    } else {
        false
    };

    let isutcnt = read_u32(base + 20)?;
    let isstdcnt = read_u32(base + 24)?;
    let leapcnt = read_u32(base + 28)?;
    let timecnt = read_u32(base + 32)?;
    let typecnt = read_u32(base + 36)?;
    let charcnt = read_u32(base + 40)?;

    let mut off = base + 44;
    let mut transitions = Vec::with_capacity(timecnt);
    if is_64 {
        for _ in 0..timecnt {
            transitions.push(read_i64(off)?);
            off += 8;
        }
    } else {
        for _ in 0..timecnt {
            transitions.push(i64::from(read_i32(off)?));
            off += 4;
        }
    }

    let mut type_indices = Vec::with_capacity(timecnt);
    for _ in 0..timecnt {
        let idx = *data
            .get(off)
            .ok_or_else(|| "truncated TZif type_indices".to_owned())?;
        type_indices.push(usize::from(idx));
        off += 1;
    }

    let mut raw_tt = Vec::with_capacity(typecnt);
    for _ in 0..typecnt {
        let utoff = i64::from(read_i32(off)?);
        let isdst = *data
            .get(off + 4)
            .ok_or_else(|| "truncated TZif ttinfo".to_owned())?
            != 0;
        let abbr_idx = usize::from(
            *data
                .get(off + 5)
                .ok_or_else(|| "truncated TZif abbr".to_owned())?,
        );
        raw_tt.push((utoff, isdst, abbr_idx));
        off += 6;
    }

    let abbr_slice = data
        .get(off..off + charcnt)
        .ok_or_else(|| "truncated TZif abbr table".to_owned())?;
    off += charcnt;

    let mut ttinfos = Vec::with_capacity(typecnt);
    for (utoff, isdst, abbr_idx) in raw_tt {
        let end = abbr_slice
            .get(abbr_idx..)
            .and_then(|s| s.iter().position(|&b| b == 0).map(|p| abbr_idx + p))
            .unwrap_or(abbr_slice.len());
        let abbr = abbr_slice
            .get(abbr_idx..end)
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .unwrap_or_default();
        ttinfos.push(TtInfo { utoff, isdst, abbr });
    }

    let leap_entry_size = if is_64 { 12 } else { 8 };
    off += leapcnt * leap_entry_size + isstdcnt + isutcnt;

    let posix = if is_64 && off < data.len() {
        let footer = String::from_utf8_lossy(&data[off..]);
        parse_posix_tz(&footer)
    } else {
        None
    };

    Ok(TzifZone {
        key,
        transitions,
        type_indices,
        ttinfos,
        posix,
    })
}

impl TzifZone {
    fn info_for_utc(&self, utc_secs: i64) -> (i64, i64, String) {
        // Returns `(utoff_secs, dst_secs, abbr)`.
        if let Some(&last_tr) = self.transitions.last()
            && utc_secs >= last_tr
            && let Some(ref pz) = self.posix
        {
            return self.posix_info_for_utc(pz, utc_secs);
        }
        if self.transitions.is_empty() {
            if let Some(ref pz) = self.posix {
                return self.posix_info_for_utc(pz, utc_secs);
            }
            if let Some(tt) = self.ttinfos.first() {
                return (tt.utoff, if tt.isdst { 3600 } else { 0 }, tt.abbr.clone());
            }
            return (0, 0, String::new());
        }
        let pos = self.transitions.partition_point(|&t| t <= utc_secs);
        let idx = if pos == 0 {
            self.ttinfos.iter().position(|t| !t.isdst).unwrap_or(0)
        } else {
            self.type_indices[pos - 1]
        };
        self.ttinfo_with_dst(idx, pos.saturating_sub(1))
    }

    fn ttinfo_with_dst(&self, tt_idx: usize, tr_idx: usize) -> (i64, i64, String) {
        let Some(tt) = self.ttinfos.get(tt_idx) else {
            return (0, 0, String::new());
        };
        if !tt.isdst {
            return (tt.utoff, 0, tt.abbr.clone());
        }
        // Compute DST delta relative to adjacent non-DST transition offset (matches CPython zoneinfo).
        let mut std_off = None;
        for &neighbor in &[tr_idx.wrapping_sub(1), tr_idx + 1] {
            if let Some(&ti) = self.type_indices.get(neighbor)
                && let Some(ntt) = self.ttinfos.get(ti)
                && !ntt.isdst
            {
                std_off = Some(ntt.utoff);
                break;
            }
        }
        let dst = std_off.map_or(3600, |so| tt.utoff - so);
        (tt.utoff, dst, tt.abbr.clone())
    }

    fn posix_info_for_utc(&self, pz: &PosixTz, utc_secs: i64) -> (i64, i64, String) {
        let (Some(dst_abbr), Some(start_r), Some(end_r)) =
            (&pz.dst_abbr, &pz.dst_start, &pz.dst_end)
        else {
            return (pz.std_off, 0, pz.std_abbr.clone());
        };
        let (year, _, _) = civil_from_days((utc_secs + pz.std_off).div_euclid(86_400));
        let start_utc = posix_rule_utc_secs(year, start_r, pz.std_off);
        let end_utc = posix_rule_utc_secs(year, end_r, pz.dst_off);
        let in_dst = if start_utc < end_utc {
            utc_secs >= start_utc && utc_secs < end_utc
        } else {
            // Southern hemisphere
            utc_secs >= start_utc || utc_secs < end_utc
        };
        if in_dst {
            (pz.dst_off, pz.dst_off - pz.std_off, dst_abbr.clone())
        } else {
            (pz.std_off, 0, pz.std_abbr.clone())
        }
    }

    /// Resolves local wall-clock seconds + PEP 495 `fold` (`0` or `1`) to `(utoff, dst, abbr)`.
    fn info_for_local(&self, wall_secs: i64, fold: u8) -> (i64, i64, String) {
        // Probe both `wall_secs - max_off` and `wall_secs - min_off` via two-point check:
        // First try offset at `wall_secs` (approximate UTC), then refine around nearby transitions.
        let (off0, _, _) = self.info_for_utc(wall_secs);
        let cand_utc0 = wall_secs - off0;
        let (off_a, dst_a, abbr_a) = self.info_for_utc(cand_utc0);
        // Check a point 3 hours earlier and 3 hours later to detect any transition overlap/gap!
        let (off_early, dst_early, abbr_early) = self.info_for_utc(cand_utc0 - 10_800);
        let (off_late, dst_late, abbr_late) = self.info_for_utc(cand_utc0 + 10_800);

        let mut valid: Vec<(i64, i64, i64, String)> = Vec::new();
        for &(cand_off, cand_dst, ref cand_abbr) in &[
            (off_early, dst_early, abbr_early),
            (off_a, dst_a, abbr_a),
            (off_late, dst_late, abbr_late),
        ] {
            let utc = wall_secs - cand_off;
            let (check_off, _, _) = self.info_for_utc(utc);
            if check_off == cand_off && !valid.iter().any(|&(u, _, _, _)| u == utc) {
                valid.push((utc, cand_off, cand_dst, cand_abbr.clone()));
            }
        }
        valid.sort_by_key(|&(utc, _, _, _)| utc);
        if valid.len() >= 2 {
            // Ambiguous fall-back wall time! `fold=0` picks earlier UTC (first), `fold=1` picks later UTC!
            let pick = if fold == 0 { &valid[0] } else { &valid[1] };
            return (pick.1, pick.2, pick.3.clone());
        }
        if let Some(only) = valid.first() {
            return (only.1, only.2, only.3.clone());
        }
        // Imaginary gap time (spring-forward): CPython PEP 495 uses pre-transition offset for fold=0,
        // post-transition offset for fold=1.
        if fold == 0 {
            let (o, d, a) = self.info_for_utc(cand_utc0 - 10_800);
            (o, d, a)
        } else {
            let (o, d, a) = self.info_for_utc(cand_utc0 + 10_800);
            (o, d, a)
        }
    }

    /// Computes `(local_wall_secs, fold)` from an exact UTC timestamp.
    fn local_and_fold_from_utc(&self, utc_secs: i64) -> (i64, u8) {
        let (utoff, _, _) = self.info_for_utc(utc_secs);
        let wall = utc_secs + utoff;
        // Check if an earlier UTC mapped to the same wall time (meaning this is `fold = 1`).
        let (prev_off, _, _) = self.info_for_utc(utc_secs - 7200);
        if prev_off > utoff {
            let earlier_utc = wall - prev_off;
            if earlier_utc < utc_secs && self.info_for_utc(earlier_utc).0 == prev_off {
                return (wall, 1);
            }
        }
        (wall, 0)
    }
}

fn load_zoneinfo(key: &str) -> Result<Arc<TzifZone>, String> {
    if key.is_empty() || key.starts_with('/') || key.contains("..") {
        return Err(format!("No time zone found with key {key}"));
    }
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<TzifZone>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = cache.lock()
        && let Some(hit) = g.get(key)
    {
        return Ok(Arc::clone(hit));
    }
    let dirs = [
        "/usr/share/zoneinfo",
        "/usr/lib/zoneinfo",
        "/usr/share/lib/zoneinfo",
        "/etc/zoneinfo",
    ];
    for base in dirs {
        let p: PathBuf = Path::new(base).join(key);
        if let Ok(bytes) = std::fs::read(&p) {
            let zone = Arc::new(parse_tzif_bytes(key.to_owned(), &bytes)?);
            if let Ok(mut g) = cache.lock() {
                g.insert(key.to_owned(), Arc::clone(&zone));
            }
            return Ok(zone);
        }
    }
    Err(format!("No time zone found with key {key}"))
}

// =========================================================================
// Internal Payloads (`TimedeltaData`, `TzData`, `DateData`, `TimeData`, `DateTimeData`)
// =========================================================================
