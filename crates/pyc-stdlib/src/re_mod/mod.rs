//! Phase 32 Complete Python Regular Expression Engine (`re` / `_sre`), 100% pure safe Rust.
//!
//! Dual-engine architecture:
//! 1. **Fast Linear-Time PikeVM + Literal Prefix Prefilter:** Automatically used for regular
//!    patterns (no backreferences, lookarounds, conditionals, atomic groups, or possessive
//!    quantifiers), guaranteeing $O(n \cdot m)$ worst-case execution (immune to ReDoS) with
//!    exact Python leftmost-first semantics.
//! 2. **Full CPython-Exact Backtracking VM:** Handles numbered & named backreferences (`\1`,
//!    `(?P=name)`), positive/negative lookahead & fixed-width lookbehind, conditionals
//!    `(?(id)yes|no)`, atomic groups `(?>...)`, possessive quantifiers (`*+`/`++`/`?+`/`{m,n}+`),
//!    scoped inline flags `(?aiLmsux-imsx:...)`, `str` and `bytes` patterns, and full `Pattern` /
//!    `Match` / `re.PatternError` (`re.error`) APIs.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::fmt;
use pyc_rt::heap::PyObject;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_i64, as_str_exact, ensure_exc_subclass, extract_payload, kw_get,
    make_exc_instance, make_fn, make_module, make_native_obj, make_native_obj_with, pin,
    py_bytes_val, py_dict_val, py_int_val, py_list_val, py_str_val, py_tuple_val, raise_exc,
};

// =========================================================================
// Standard CPython 3.14 Regex Flag Constants
// =========================================================================

mod backtrack;
mod match_obj;
mod parser;
mod pattern_api;
mod pikevm;

#[allow(unused_imports)]
use backtrack::*;
#[allow(unused_imports)]
use match_obj::*;
#[allow(unused_imports)]
use parser::*;
#[allow(unused_imports)]
use pattern_api::*;
pub(crate) use pattern_api::{build_re_module, regex_match_prefix};
#[allow(unused_imports)]
use pikevm::*;

const FLAG_NOFLAG: i64 = 0;
const FLAG_IGNORECASE: i64 = 2;
const FLAG_LOCALE: i64 = 4;
const FLAG_MULTILINE: i64 = 8;
const FLAG_DOTALL: i64 = 16;
const FLAG_UNICODE: i64 = 32;
const FLAG_VERBOSE: i64 = 64;
const FLAG_DEBUG: i64 = 128;
const FLAG_ASCII: i64 = 256;

const MAX_CACHE_ENTRIES: usize = 512;

// =========================================================================
// Regex Compilation Error (`re.PatternError` / `re.error`)
// =========================================================================

#[derive(Clone, Debug)]
struct RegexError {
    msg: String,
    pos: Option<usize>,
}

impl RegexError {
    fn at(msg: impl Into<String>, pos: usize) -> Self {
        Self {
            msg: msg.into(),
            pos: Some(pos),
        }
    }

    fn plain(msg: impl Into<String>) -> Self {
        Self {
            msg: msg.into(),
            pos: None,
        }
    }
}

fn ensure_pattern_error_cls() -> PyVal {
    ensure_exc_subclass("PatternError", "Exception")
}

fn raise_pattern_error(
    err: &RegexError,
    pat_val: Option<PyVal>,
    pat_units: Option<&[u32]>,
) -> PyVal {
    let _ = ensure_pattern_error_cls();
    let full_msg = match err.pos {
        Some(p) => format!("{} at position {p}", err.msg),
        None => err.msg.clone(),
    };
    let exc = make_exc_instance("PatternError", full_msg);
    ops::py_setattr(exc, "msg", py_str_val(&err.msg));
    ops::py_setattr(exc, "pattern", pat_val.unwrap_or(PyVal::NONE));
    match err.pos {
        Some(p) => {
            ops::py_setattr(exc, "pos", py_int_val(p as i64));
            let (lineno, colno) = if let Some(units) = pat_units {
                let mut line = 1i64;
                let mut col = 1i64;
                for &u in units.iter().take(p) {
                    if u == b'\n' as u32 {
                        line += 1;
                        col = 1;
                    } else {
                        col += 1;
                    }
                }
                (line, col)
            } else {
                (1, p as i64 + 1)
            };
            ops::py_setattr(exc, "lineno", py_int_val(lineno));
            ops::py_setattr(exc, "colno", py_int_val(colno));
        }
        None => {
            ops::py_setattr(exc, "pos", PyVal::NONE);
            ops::py_setattr(exc, "lineno", PyVal::NONE);
            ops::py_setattr(exc, "colno", PyVal::NONE);
        }
    }
    pyc_rt::heap::inc_ref(exc);
    pyc_rt::heap::set_thread_exc(Some(exc));
    PyVal::NONE
}

// =========================================================================
// Character Classification & Case Folding (Unicode + ASCII / Bytes)
// =========================================================================

#[inline]
fn is_word_unit(u: u32, unicode: bool) -> bool {
    if !unicode || u < 128 {
        let b = u as u8;
        u < 128 && (b.is_ascii_alphanumeric() || b == b'_')
    } else {
        char::from_u32(u).is_some_and(|c| c.is_alphanumeric() || c == '_')
    }
}

#[inline]
fn is_digit_unit(u: u32, unicode: bool) -> bool {
    if !unicode || u < 128 {
        u < 128 && (u as u8).is_ascii_digit()
    } else {
        // Unicode General Category Nd (decimal digits) are numeric with a single base-10 value.
        char::from_u32(u).is_some_and(|c| c.is_ascii_digit() || c.is_numeric())
    }
}

#[inline]
fn is_space_unit(u: u32, unicode: bool) -> bool {
    if !unicode || u < 128 {
        matches!(u, 0x09 | 0x0A | 0x0B | 0x0C | 0x0D | 0x20)
    } else {
        matches!(u, 0x1C..=0x1F) || char::from_u32(u).is_some_and(char::is_whitespace)
    }
}

#[inline]
fn fold_unit(u: u32, unicode: bool) -> u32 {
    if u < 128 {
        let b = u as u8;
        u32::from(b.to_ascii_lowercase())
    } else if unicode {
        if let Some(c) = char::from_u32(u) {
            c.to_lowercase().next().map_or(u, |lc| lc as u32)
        } else {
            u
        }
    } else {
        u
    }
}

#[inline]
fn units_eq(a: u32, b: u32, icase: bool, unicode: bool) -> bool {
    if a == b {
        return true;
    }
    if !icase {
        return false;
    }
    if a < 128 && b < 128 {
        return (a as u8).eq_ignore_ascii_case(&(b as u8));
    }
    if !unicode {
        return false;
    }
    fold_unit(a, true) == fold_unit(b, true)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShorthandKind {
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
}

#[inline]
fn matches_shorthand(kind: ShorthandKind, u: u32, unicode: bool) -> bool {
    match kind {
        ShorthandKind::Digit => is_digit_unit(u, unicode),
        ShorthandKind::NotDigit => !is_digit_unit(u, unicode),
        ShorthandKind::Word => is_word_unit(u, unicode),
        ShorthandKind::NotWord => !is_word_unit(u, unicode),
        ShorthandKind::Space => is_space_unit(u, unicode),
        ShorthandKind::NotSpace => !is_space_unit(u, unicode),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnchorKind {
    Caret { multiline: bool },
    Dollar { multiline: bool },
    StartA,
    EndZ,
    WordBoundary { positive: bool, unicode: bool },
}

#[inline]
fn matches_anchor(kind: AnchorKind, text: &[u32], idx: usize, endpos: usize) -> bool {
    match kind {
        AnchorKind::Caret { multiline } => {
            idx == 0 || (multiline && idx > 0 && text.get(idx - 1) == Some(&(b'\n' as u32)))
        }
        AnchorKind::Dollar { multiline } => {
            if multiline {
                idx == endpos || text.get(idx) == Some(&(b'\n' as u32))
            } else {
                idx == endpos || (idx + 1 == endpos && text.get(idx) == Some(&(b'\n' as u32)))
            }
        }
        AnchorKind::StartA => idx == 0,
        AnchorKind::EndZ => idx == endpos,
        AnchorKind::WordBoundary { positive, unicode } => {
            let before = idx > 0 && text.get(idx - 1).is_some_and(|&c| is_word_unit(c, unicode));
            let after = idx < endpos && text.get(idx).is_some_and(|&c| is_word_unit(c, unicode));
            let is_b = before != after;
            if positive { is_b } else { !is_b }
        }
    }
}

#[derive(Clone, Debug)]
enum ClassItem {
    Unit(u32),
    Range(u32, u32),
    Shorthand(ShorthandKind),
}

fn matches_class(negated: bool, items: &[ClassItem], u: u32, icase: bool, unicode: bool) -> bool {
    let mut hit = false;
    for item in items {
        let matched = match *item {
            ClassItem::Unit(c) => units_eq(u, c, icase, unicode),
            ClassItem::Range(lo, hi) => {
                if u >= lo && u <= hi {
                    true
                } else if icase {
                    let fu = fold_unit(u, unicode);
                    let flo = fold_unit(lo, unicode);
                    let fhi = fold_unit(hi, unicode);
                    if flo <= fhi && fu >= flo && fu <= fhi {
                        true
                    } else if lo < 128 && hi < 128 && u < 128 {
                        let bu = u as u8;
                        let up = bu.to_ascii_uppercase() as u32;
                        let dn = bu.to_ascii_lowercase() as u32;
                        (up >= lo && up <= hi) || (dn >= lo && dn <= hi)
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            ClassItem::Shorthand(k) => matches_shorthand(k, u, unicode),
        };
        if matched {
            hit = true;
            break;
        }
    }
    if negated { !hit } else { hit }
}

// =========================================================================
// Regex AST & Quantifier Modes
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantMode {
    Greedy,
    Lazy,
    Possessive,
}

#[derive(Clone, Debug)]
enum Node {
    Empty,
    Lit {
        ch: u32,
        icase: bool,
        unicode: bool,
    },
    Dot {
        dotall: bool,
    },
    Shorthand {
        kind: ShorthandKind,
        unicode: bool,
    },
    Class {
        negated: bool,
        items: Vec<ClassItem>,
        icase: bool,
        unicode: bool,
    },
    Anchor(AnchorKind),
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Group {
        index: Option<usize>,
        inner: Box<Node>,
    },
    Atomic(Box<Node>),
    Repeat {
        inner: Box<Node>,
        min: usize,
        max: Option<usize>,
        mode: QuantMode,
    },
    BackRef {
        index: usize,
        icase: bool,
        unicode: bool,
    },
    LookAround {
        positive: bool,
        behind: bool,
        width: usize,
        inner: Box<Node>,
    },
    Conditional {
        group: usize,
        yes: Box<Node>,
        no: Option<Box<Node>>,
    },
}

/// Computes exact fixed character width of `node` (for CPython fixed-width lookbehind checks).
fn fixed_width(node: &Node) -> Option<usize> {
    match node {
        Node::Empty | Node::Anchor(_) | Node::LookAround { .. } => Some(0),
        Node::Lit { .. } | Node::Dot { .. } | Node::Shorthand { .. } | Node::Class { .. } => {
            Some(1)
        }
        Node::Seq(items) => {
            let mut sum = 0usize;
            for item in items {
                sum = sum.checked_add(fixed_width(item)?)?;
            }
            Some(sum)
        }
        Node::Alt(branches) => {
            let first = fixed_width(branches.first()?)?;
            for b in &branches[1..] {
                if fixed_width(b)? != first {
                    return None;
                }
            }
            Some(first)
        }
        Node::Group { inner, .. } | Node::Atomic(inner) => fixed_width(inner),
        Node::Repeat {
            inner, min, max, ..
        } => {
            let max_v = (*max)?;
            if *min != max_v {
                return None;
            }
            fixed_width(inner)?.checked_mul(*min)
        }
        Node::BackRef { .. } => None,
        Node::Conditional { yes, no, .. } => {
            let yw = fixed_width(yes)?;
            let nw = match no {
                Some(n) => fixed_width(n)?,
                None => 0,
            };
            if yw == nw { Some(yw) } else { None }
        }
    }
}

fn node_can_match_empty(node: &Node) -> bool {
    match node {
        Node::Empty | Node::Anchor(_) | Node::LookAround { .. } => true,
        Node::Lit { .. } | Node::Dot { .. } | Node::Shorthand { .. } | Node::Class { .. } => false,
        Node::Seq(items) => items.iter().all(node_can_match_empty),
        Node::Alt(branches) => branches.iter().any(node_can_match_empty),
        Node::Group { inner, .. } | Node::Atomic(inner) => node_can_match_empty(inner),
        Node::Repeat { inner, min, .. } => *min == 0 || node_can_match_empty(inner),
        Node::BackRef { .. } => true,
        Node::Conditional { yes, no, .. } => {
            node_can_match_empty(yes) || no.as_deref().is_none_or(node_can_match_empty)
        }
    }
}

fn node_has_capture(node: &Node) -> bool {
    match node {
        Node::Group { index: Some(_), .. } => true,
        Node::Group {
            index: None, inner, ..
        }
        | Node::Atomic(inner)
        | Node::Repeat { inner, .. }
        | Node::LookAround { inner, .. } => node_has_capture(inner),
        Node::Seq(xs) | Node::Alt(xs) => xs.iter().any(node_has_capture),
        Node::Conditional { yes, no, .. } => {
            node_has_capture(yes) || no.as_deref().is_some_and(node_has_capture)
        }
        _ => false,
    }
}

// =========================================================================
// Python 3.14 Regex Parser
// =========================================================================

struct ParsedRegex {
    ast: Node,
    flags: i64,
    num_groups: usize,
    named_groups: Vec<(String, usize)>,
}

struct RegexParser {
    units: Vec<u32>,
    pos: usize,
    is_bytes: bool,
    flags: i64,
    global_flags: i64,
    num_groups: usize,
    named_groups: Vec<(String, usize)>,
    pending_named_refs: Vec<(String, usize)>,
    pending_num_refs: Vec<(usize, usize)>,
    open_groups: Vec<usize>,
}
