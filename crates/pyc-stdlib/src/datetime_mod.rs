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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TimedeltaData {
    total_us: i128,
}

impl TimedeltaData {
    fn from_parts(days: i64, secs: i64, us: i64) -> Self {
        let total = i128::from(days) * US_PER_DAY + i128::from(secs) * US_PER_SEC + i128::from(us);
        Self { total_us: total }
    }

    fn normalized(self) -> (i64, i64, i64) {
        let days = self.total_us.div_euclid(US_PER_DAY);
        let rem_us = self.total_us.rem_euclid(US_PER_DAY);
        let secs = rem_us / US_PER_SEC;
        let us = rem_us % US_PER_SEC;
        (days as i64, secs as i64, us as i64)
    }

    fn total_seconds(self) -> f64 {
        (self.total_us as f64) / 1_000_000.0
    }

    fn format_str(self) -> String {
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
enum TzData {
    Fixed {
        offset_secs: i64,
        name: Option<String>,
    },
    Iana(Arc<TzifZone>),
}

impl TzData {
    fn utc() -> Self {
        Self::Fixed {
            offset_secs: 0,
            name: Some("UTC".to_owned()),
        }
    }

    fn utcoffset_for_dt(&self, dt: &DateTimeData) -> i64 {
        match self {
            Self::Fixed { offset_secs, .. } => *offset_secs,
            Self::Iana(z) => z.info_for_local(dt.wall_secs(), dt.fold).0,
        }
    }

    fn dst_for_dt(&self, dt: &DateTimeData) -> Option<i64> {
        match self {
            Self::Fixed { .. } => None,
            Self::Iana(z) => Some(z.info_for_local(dt.wall_secs(), dt.fold).1),
        }
    }

    fn tzname_for_dt(&self, dt: Option<&DateTimeData>) -> String {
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
struct DateData {
    year: i64,
    month: i64,
    day: i64,
}

#[derive(Clone, Debug)]
struct TimeData {
    hour: i64,
    minute: i64,
    second: i64,
    microsecond: i64,
    tz: Option<TzData>,
    fold: u8,
}

#[derive(Clone, Debug)]
struct DateTimeData {
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: i64,
    microsecond: i64,
    tz: Option<TzData>,
    fold: u8,
}

impl DateTimeData {
    fn wall_secs(&self) -> i64 {
        days_from_civil(self.year, self.month, self.day) * 86_400
            + self.hour * 3600
            + self.minute * 60
            + self.second
    }

    fn wall_us(&self) -> i128 {
        i128::from(self.wall_secs()) * US_PER_SEC + i128::from(self.microsecond)
    }

    fn utc_us(&self) -> i128 {
        let off = self
            .tz
            .as_ref()
            .map_or(0i64, |tz| tz.utcoffset_for_dt(self));
        self.wall_us() - i128::from(off) * US_PER_SEC
    }

    fn from_wall_us(us: i128, tz: Option<TzData>, fold: u8) -> Result<Self, String> {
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

    fn from_utc_us(utc_us: i128, tz: Option<TzData>) -> Result<Self, String> {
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

    fn format_offset(off_secs: i64, colon: bool) -> String {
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

    fn isoformat(&self, sep: &str, timespec: &str) -> String {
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

fn format_strftime(dt: &DateTimeData, fmt_str: &str) -> String {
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

fn parse_strptime(input: &str, fmt_str: &str) -> Result<DateTimeData, String> {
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

fn parse_iso_date(s: &str) -> Result<DateData, String> {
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

fn parse_iso_time(s: &str) -> Result<TimeData, String> {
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

fn parse_iso_datetime(s: &str) -> Result<DateTimeData, String> {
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

fn wrap_timedelta(td: TimedeltaData) -> PyVal {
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

fn wrap_tz(tz: TzData) -> PyVal {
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

fn wrap_date(d: DateData) -> PyVal {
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

fn wrap_time(t: TimeData) -> PyVal {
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

fn wrap_datetime(dt: DateTimeData) -> PyVal {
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

fn current_utc_us() -> i128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as i128)
}

// =========================================================================
// Public Module Builders (`datetime`, `zoneinfo`, `calendar`)
// =========================================================================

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
