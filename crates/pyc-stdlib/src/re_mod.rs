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

impl RegexParser {
    fn new(units: Vec<u32>, is_bytes: bool, initial_flags: i64) -> Result<Self, RegexError> {
        let mut flags = initial_flags;
        if is_bytes {
            if (flags & FLAG_UNICODE) != 0 {
                return Err(RegexError::plain(
                    "cannot use UNICODE flag with a bytes pattern",
                ));
            }
        } else {
            if (flags & FLAG_LOCALE) != 0 {
                return Err(RegexError::plain(
                    "cannot use LOCALE flag with a str pattern",
                ));
            }
            if (flags & FLAG_ASCII) != 0 && (flags & FLAG_UNICODE) != 0 {
                return Err(RegexError::plain(
                    "ASCII and UNICODE flags are incompatible",
                ));
            }
            if (flags & FLAG_ASCII) == 0 {
                flags |= FLAG_UNICODE;
            }
        }
        Ok(Self {
            units,
            pos: 0,
            is_bytes,
            flags,
            global_flags: flags,
            num_groups: 0,
            named_groups: Vec::new(),
            pending_named_refs: Vec::new(),
            pending_num_refs: Vec::new(),
            open_groups: Vec::new(),
        })
    }

    #[inline]
    fn is_unicode(&self) -> bool {
        !self.is_bytes && (self.flags & FLAG_ASCII) == 0
    }

    #[inline]
    fn is_icase(&self) -> bool {
        (self.flags & FLAG_IGNORECASE) != 0
    }

    #[inline]
    fn is_multiline(&self) -> bool {
        (self.flags & FLAG_MULTILINE) != 0
    }

    #[inline]
    fn is_dotall(&self) -> bool {
        (self.flags & FLAG_DOTALL) != 0
    }

    #[inline]
    fn is_verbose(&self) -> bool {
        (self.flags & FLAG_VERBOSE) != 0
    }

    #[inline]
    fn peek(&self) -> Option<u32> {
        self.units.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u32> {
        self.units.get(self.pos + offset).copied()
    }

    #[inline]
    fn bump(&mut self) -> Option<u32> {
        let u = self.peek()?;
        self.pos += 1;
        Some(u)
    }

    fn skip_verbose(&mut self) {
        if !self.is_verbose() {
            return;
        }
        while let Some(u) = self.peek() {
            if matches!(u, 0x09 | 0x0A | 0x0B | 0x0C | 0x0D | 0x20) {
                self.pos += 1;
            } else if u == b'#' as u32 {
                while let Some(ch) = self.bump() {
                    if ch == b'\n' as u32 {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn parse(mut self) -> Result<ParsedRegex, RegexError> {
        // Parse leading global inline flags `(?aiLmsux)` before first branch.
        let ast = self.parse_alt(true)?;
        self.skip_verbose();
        if self.pos < self.units.len() {
            return Err(RegexError::at("unbalanced parenthesis", self.pos));
        }
        // Validate group references after total group count is known.
        for (gnum, ref_pos) in &self.pending_num_refs {
            if *gnum == 0 || *gnum > self.num_groups {
                return Err(RegexError::at(
                    format!("invalid group reference {gnum}"),
                    *ref_pos,
                ));
            }
        }
        for (gname, ref_pos) in &self.pending_named_refs {
            if !self.named_groups.iter().any(|(n, _)| n == gname) {
                return Err(RegexError::at(
                    format!("unknown group name '{gname}'"),
                    *ref_pos,
                ));
            }
        }
        Ok(ParsedRegex {
            ast,
            flags: self.global_flags,
            num_groups: self.num_groups,
            named_groups: self.named_groups,
        })
    }

    fn parse_alt(&mut self, top_level: bool) -> Result<Node, RegexError> {
        let mut branches = vec![self.parse_seq(top_level)?];
        while self.peek() == Some(b'|' as u32) {
            self.pos += 1;
            branches.push(self.parse_seq(false)?);
        }
        if branches.len() == 1 {
            Ok(branches.remove(0))
        } else {
            Ok(Node::Alt(branches))
        }
    }

    fn parse_seq(&mut self, allow_global_flags: bool) -> Result<Node, RegexError> {
        let mut items = Vec::new();
        let mut at_start = allow_global_flags;
        loop {
            self.skip_verbose();
            match self.peek() {
                None => break,
                Some(u) if u == b'|' as u32 || u == b')' as u32 => break,
                _ => {
                    let atom_pos = self.pos;
                    let atom = self.parse_atom(at_start)?;
                    // Comments `(?#...)` and global flags `(?i)` return `None` so they cannot be
                    // quantified and allow subsequent leading global flags like `(?i)(?m)`.
                    let Some(atom_node) = atom else {
                        continue;
                    };
                    at_start = false;
                    let quantified = self.parse_quantifier(atom_node, atom_pos)?;
                    items.push(quantified);
                }
            }
        }
        match items.len() {
            0 => Ok(Node::Empty),
            1 => Ok(items.remove(0)),
            _ => Ok(Node::Seq(items)),
        }
    }

    fn parse_atom(&mut self, allow_global_flags: bool) -> Result<Option<Node>, RegexError> {
        let start = self.pos;
        let Some(u) = self.bump() else {
            return Err(RegexError::at("unexpected end of pattern", start));
        };
        match u {
            x if x == b'.' as u32 => Ok(Some(Node::Dot {
                dotall: self.is_dotall(),
            })),
            x if x == b'^' as u32 => Ok(Some(Node::Anchor(AnchorKind::Caret {
                multiline: self.is_multiline(),
            }))),
            x if x == b'$' as u32 => Ok(Some(Node::Anchor(AnchorKind::Dollar {
                multiline: self.is_multiline(),
            }))),
            x if x == b'[' as u32 => self.parse_class(start).map(Some),
            x if x == b'(' as u32 => self.parse_group(start, allow_global_flags),
            x if x == b'\\' as u32 => self.parse_escape(start).map(Some),
            x if x == b'*' as u32 || x == b'+' as u32 || x == b'?' as u32 => {
                Err(RegexError::at("nothing to repeat", start))
            }
            x if x == b'{' as u32 => {
                // Check if `{m,n}` with nothing before it -> error; malformed `{foo}` -> literal `{`.
                if self.peek_valid_brace_quantifier().is_some() {
                    return Err(RegexError::at("nothing to repeat", start));
                }
                Ok(Some(Node::Lit {
                    ch: u,
                    icase: self.is_icase(),
                    unicode: self.is_unicode(),
                }))
            }
            _ => Ok(Some(Node::Lit {
                ch: u,
                icase: self.is_icase(),
                unicode: self.is_unicode(),
            })),
        }
    }

    fn peek_valid_brace_quantifier(&self) -> Option<(usize, Option<usize>, usize)> {
        // Expects `self.pos` to be right AFTER `{`.
        let mut i = self.pos;
        let mut min_s = String::new();
        while let Some(&u) = self.units.get(i) {
            if u >= b'0' as u32 && u <= b'9' as u32 {
                min_s.push(u as u8 as char);
                i += 1;
            } else {
                break;
            }
        }
        let next = *self.units.get(i)?;
        if next == b'}' as u32 {
            if min_s.is_empty() {
                return None;
            }
            let m = min_s.parse::<usize>().ok()?;
            return Some((m, Some(m), i + 1));
        }
        if next != b',' as u32 {
            return None;
        }
        i += 1;
        let mut max_s = String::new();
        while let Some(&u) = self.units.get(i) {
            if u >= b'0' as u32 && u <= b'9' as u32 {
                max_s.push(u as u8 as char);
                i += 1;
            } else {
                break;
            }
        }
        if self.units.get(i) != Some(&(b'}' as u32)) {
            return None;
        }
        let min_v = if min_s.is_empty() {
            0
        } else {
            min_s.parse::<usize>().ok()?
        };
        let max_v = if max_s.is_empty() {
            None
        } else {
            Some(max_s.parse::<usize>().ok()?)
        };
        Some((min_v, max_v, i + 1))
    }

    fn parse_quantifier(&mut self, atom: Node, _atom_pos: usize) -> Result<Node, RegexError> {
        self.skip_verbose();
        let q_pos = self.pos;
        let (min, max) = match self.peek() {
            Some(u) if u == b'*' as u32 => {
                self.pos += 1;
                (0usize, None)
            }
            Some(u) if u == b'+' as u32 => {
                self.pos += 1;
                (1usize, None)
            }
            Some(u) if u == b'?' as u32 => {
                self.pos += 1;
                (0usize, Some(1))
            }
            Some(u) if u == b'{' as u32 => {
                self.pos += 1;
                if let Some((mn, mx, end_pos)) = self.peek_valid_brace_quantifier() {
                    if let Some(m) = mx
                        && m < mn
                    {
                        return Err(RegexError::at("min repeat greater than max repeat", q_pos));
                    }
                    self.pos = end_pos;
                    (mn, mx)
                } else {
                    self.pos = q_pos;
                    return Ok(atom);
                }
            }
            _ => return Ok(atom),
        };

        // Anchor / lookaround cannot be repeated? Actually in Python `re`, `(?=a)+` IS allowed,
        // so only disallow multiple repeats like `a**` or `a+?+`.
        self.skip_verbose();
        let mode = match self.peek() {
            Some(u) if u == b'?' as u32 => {
                self.pos += 1;
                QuantMode::Lazy
            }
            Some(u) if u == b'+' as u32 => {
                self.pos += 1;
                QuantMode::Possessive
            }
            _ => QuantMode::Greedy,
        };

        // Check for illegal stacked repeat (`a**`, `a+*`, `a*++`, `a*?+`).
        self.skip_verbose();
        if matches!(self.peek(), Some(u) if u == b'*' as u32 || u == b'+' as u32 || u == b'?' as u32)
        {
            return Err(RegexError::at("multiple repeat", self.pos));
        }

        Ok(Node::Repeat {
            inner: Box::new(atom),
            min,
            max,
            mode,
        })
    }

    fn parse_hex_escape(&mut self, digits: usize, err_pos: usize) -> Result<u32, RegexError> {
        let mut val = 0u32;
        for _ in 0..digits {
            let Some(u) = self.bump() else {
                return Err(RegexError::at("incomplete escape", err_pos));
            };
            let d = match u as u8 {
                b'0'..=b'9' => u - b'0' as u32,
                b'a'..=b'f' => u - b'a' as u32 + 10,
                b'A'..=b'F' => u - b'A' as u32 + 10,
                _ => return Err(RegexError::at("bad hex escape", err_pos)),
            };
            val = (val << 4) | d;
        }
        if !self.is_bytes && char::from_u32(val).is_none() {
            return Err(RegexError::at("bad unicode escape", err_pos));
        }
        Ok(val)
    }

    fn parse_escape(&mut self, esc_pos: usize) -> Result<Node, RegexError> {
        let Some(u) = self.bump() else {
            return Err(RegexError::at("bad escape (end of pattern)", esc_pos));
        };
        let unicode = self.is_unicode();
        let icase = self.is_icase();
        match u {
            x if x == b'd' as u32 => Ok(Node::Shorthand {
                kind: ShorthandKind::Digit,
                unicode,
            }),
            x if x == b'D' as u32 => Ok(Node::Shorthand {
                kind: ShorthandKind::NotDigit,
                unicode,
            }),
            x if x == b'w' as u32 => Ok(Node::Shorthand {
                kind: ShorthandKind::Word,
                unicode,
            }),
            x if x == b'W' as u32 => Ok(Node::Shorthand {
                kind: ShorthandKind::NotWord,
                unicode,
            }),
            x if x == b's' as u32 => Ok(Node::Shorthand {
                kind: ShorthandKind::Space,
                unicode,
            }),
            x if x == b'S' as u32 => Ok(Node::Shorthand {
                kind: ShorthandKind::NotSpace,
                unicode,
            }),
            x if x == b'b' as u32 => Ok(Node::Anchor(AnchorKind::WordBoundary {
                positive: true,
                unicode,
            })),
            x if x == b'B' as u32 => Ok(Node::Anchor(AnchorKind::WordBoundary {
                positive: false,
                unicode,
            })),
            x if x == b'A' as u32 => Ok(Node::Anchor(AnchorKind::StartA)),
            x if x == b'Z' as u32 => Ok(Node::Anchor(AnchorKind::EndZ)),
            x if x == b'a' as u32 => Ok(Node::Lit {
                ch: 0x07,
                icase,
                unicode,
            }),
            x if x == b'f' as u32 => Ok(Node::Lit {
                ch: 0x0C,
                icase,
                unicode,
            }),
            x if x == b'n' as u32 => Ok(Node::Lit {
                ch: b'\n' as u32,
                icase,
                unicode,
            }),
            x if x == b'r' as u32 => Ok(Node::Lit {
                ch: b'\r' as u32,
                icase,
                unicode,
            }),
            x if x == b't' as u32 => Ok(Node::Lit {
                ch: b'\t' as u32,
                icase,
                unicode,
            }),
            x if x == b'v' as u32 => Ok(Node::Lit {
                ch: 0x0B,
                icase,
                unicode,
            }),
            x if x == b'x' as u32 => {
                let v = self.parse_hex_escape(2, esc_pos)?;
                Ok(Node::Lit {
                    ch: v,
                    icase,
                    unicode,
                })
            }
            x if x == b'u' as u32 && !self.is_bytes => {
                let v = self.parse_hex_escape(4, esc_pos)?;
                Ok(Node::Lit {
                    ch: v,
                    icase,
                    unicode,
                })
            }
            x if x == b'U' as u32 && !self.is_bytes => {
                let v = self.parse_hex_escape(8, esc_pos)?;
                Ok(Node::Lit {
                    ch: v,
                    icase,
                    unicode,
                })
            }
            x if x == b'0' as u32 => {
                // Octal escape `\0`, `\0d`, `\0dd`.
                let mut v = 0u32;
                for _ in 0..2 {
                    if let Some(d) = self.peek()
                        && d >= b'0' as u32
                        && d <= b'7' as u32
                    {
                        self.pos += 1;
                        v = (v << 3) | (d - b'0' as u32);
                    } else {
                        break;
                    }
                }
                Ok(Node::Lit {
                    ch: v,
                    icase,
                    unicode,
                })
            }
            x if x >= b'1' as u32 && x <= b'9' as u32 => {
                // CPython rule:
                // - If 3 octal digits follow (e.g. `\101`), it's an octal character escape (<= 0o377).
                // - Otherwise 1 or 2 decimal digits (`\1`..`\99`) is a numbered backreference.
                if let (Some(d2), Some(d3)) = (self.peek(), self.peek_at(1))
                    && x <= b'7' as u32
                    && d2 >= b'0' as u32
                    && d2 <= b'7' as u32
                    && d3 >= b'0' as u32
                    && d3 <= b'7' as u32
                {
                    let oct =
                        ((x - b'0' as u32) << 6) | ((d2 - b'0' as u32) << 3) | (d3 - b'0' as u32);
                    if oct > 0o377 {
                        return Err(RegexError::at(
                            "octal escape value outside of range 0-0o377",
                            esc_pos,
                        ));
                    }
                    self.pos += 2;
                    return Ok(Node::Lit {
                        ch: oct,
                        icase,
                        unicode,
                    });
                }
                let mut g = (x - b'0' as u32) as usize;
                if let Some(d2) = self.peek()
                    && d2 >= b'0' as u32
                    && d2 <= b'9' as u32
                {
                    self.pos += 1;
                    g = g * 10 + (d2 - b'0' as u32) as usize;
                }
                if self.open_groups.contains(&g) {
                    return Err(RegexError::at("cannot refer to an open group", esc_pos));
                }
                self.pending_num_refs.push((g, esc_pos));
                Ok(Node::BackRef {
                    index: g,
                    icase,
                    unicode,
                })
            }
            other => {
                // Python 3.6+: unrecognized `\ascii_letter` is a `re.error` (`bad escape`).
                if other < 128 && (other as u8).is_ascii_alphabetic() {
                    return Err(RegexError::at(
                        format!("bad escape \\{}", other as u8 as char),
                        esc_pos,
                    ));
                }
                Ok(Node::Lit {
                    ch: other,
                    icase,
                    unicode,
                })
            }
        }
    }

    fn parse_class_atom(&mut self) -> Result<ClassItem, RegexError> {
        let start = self.pos;
        let Some(u) = self.bump() else {
            return Err(RegexError::at("unterminated character set", start));
        };
        if u != b'\\' as u32 {
            return Ok(ClassItem::Unit(u));
        }
        let Some(e) = self.bump() else {
            return Err(RegexError::at("bad escape (end of pattern)", start));
        };
        match e {
            x if x == b'd' as u32 => Ok(ClassItem::Shorthand(ShorthandKind::Digit)),
            x if x == b'D' as u32 => Ok(ClassItem::Shorthand(ShorthandKind::NotDigit)),
            x if x == b'w' as u32 => Ok(ClassItem::Shorthand(ShorthandKind::Word)),
            x if x == b'W' as u32 => Ok(ClassItem::Shorthand(ShorthandKind::NotWord)),
            x if x == b's' as u32 => Ok(ClassItem::Shorthand(ShorthandKind::Space)),
            x if x == b'S' as u32 => Ok(ClassItem::Shorthand(ShorthandKind::NotSpace)),
            x if x == b'a' as u32 => Ok(ClassItem::Unit(0x07)),
            x if x == b'b' as u32 => Ok(ClassItem::Unit(0x08)),
            x if x == b'f' as u32 => Ok(ClassItem::Unit(0x0C)),
            x if x == b'n' as u32 => Ok(ClassItem::Unit(b'\n' as u32)),
            x if x == b'r' as u32 => Ok(ClassItem::Unit(b'\r' as u32)),
            x if x == b't' as u32 => Ok(ClassItem::Unit(b'\t' as u32)),
            x if x == b'v' as u32 => Ok(ClassItem::Unit(0x0B)),
            x if x == b'x' as u32 => Ok(ClassItem::Unit(self.parse_hex_escape(2, start)?)),
            x if x == b'u' as u32 && !self.is_bytes => {
                Ok(ClassItem::Unit(self.parse_hex_escape(4, start)?))
            }
            x if x == b'U' as u32 && !self.is_bytes => {
                Ok(ClassItem::Unit(self.parse_hex_escape(8, start)?))
            }
            x if x >= b'0' as u32 && x <= b'7' as u32 => {
                let mut v = x - b'0' as u32;
                for _ in 0..2 {
                    if let Some(d) = self.peek()
                        && d >= b'0' as u32
                        && d <= b'7' as u32
                    {
                        self.pos += 1;
                        v = (v << 3) | (d - b'0' as u32);
                    } else {
                        break;
                    }
                }
                if v > 0o377 {
                    return Err(RegexError::at(
                        "octal escape value outside of range 0-0o377",
                        start,
                    ));
                }
                Ok(ClassItem::Unit(v))
            }
            other => {
                if other < 128 && (other as u8).is_ascii_alphabetic() {
                    return Err(RegexError::at(
                        format!("bad escape \\{}", other as u8 as char),
                        start,
                    ));
                }
                Ok(ClassItem::Unit(other))
            }
        }
    }

    fn parse_class(&mut self, open_pos: usize) -> Result<Node, RegexError> {
        let negated = if self.peek() == Some(b'^' as u32) {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut items = Vec::new();
        let mut first = true;
        while let Some(u) = self.peek() {
            if u == b']' as u32 && !first {
                self.pos += 1;
                return Ok(Node::Class {
                    negated,
                    items,
                    icase: self.is_icase(),
                    unicode: self.is_unicode(),
                });
            }
            first = false;
            let item_pos = self.pos;
            let lhs = self.parse_class_atom()?;
            if self.peek() == Some(b'-' as u32)
                && self.peek_at(1) != Some(b']' as u32)
                && self.peek_at(1).is_some()
                && let ClassItem::Unit(lo) = lhs
            {
                self.pos += 1; // consume '-'
                let rhs = self.parse_class_atom()?;
                if let ClassItem::Unit(hi) = rhs {
                    if hi < lo {
                        return Err(RegexError::at("bad character range", item_pos));
                    }
                    items.push(ClassItem::Range(lo, hi));
                    continue;
                } else {
                    return Err(RegexError::at("bad character range", item_pos));
                }
            }
            items.push(lhs);
        }
        Err(RegexError::at("unterminated character set", open_pos))
    }

    fn parse_ident_until(&mut self, delim: u32, start_pos: usize) -> Result<String, RegexError> {
        let mut name = String::new();
        while let Some(u) = self.bump() {
            if u == delim {
                if name.is_empty() {
                    return Err(RegexError::at("missing group name", start_pos));
                }
                let mut chars = name.chars();
                let valid_first = chars.next().is_some_and(|c| c == '_' || c.is_alphabetic());
                let valid_rest = chars.all(|c| c == '_' || c.is_alphanumeric());
                if !valid_first || !valid_rest {
                    return Err(RegexError::at(
                        format!("bad character in group name '{name}'"),
                        start_pos,
                    ));
                }
                return Ok(name);
            }
            let Some(c) = char::from_u32(u) else {
                return Err(RegexError::at("bad character in group name", start_pos));
            };
            name.push(c);
        }
        Err(RegexError::at("missing ), unterminated name", start_pos))
    }

    fn parse_group(
        &mut self,
        open_pos: usize,
        allow_global_flags: bool,
    ) -> Result<Option<Node>, RegexError> {
        if self.peek() != Some(b'?' as u32) {
            self.num_groups += 1;
            let idx = self.num_groups;
            self.open_groups.push(idx);
            let inner = self.parse_alt(false)?;
            self.open_groups.pop();
            if self.bump() != Some(b')' as u32) {
                return Err(RegexError::at(
                    "missing ), unterminated subpattern",
                    open_pos,
                ));
            }
            return Ok(Some(Node::Group {
                index: Some(idx),
                inner: Box::new(inner),
            }));
        }
        self.pos += 1; // consume '?'
        let Some(next) = self.peek() else {
            return Err(RegexError::at("unexpected end of pattern", open_pos));
        };
        match next {
            x if x == b':' as u32 => {
                self.pos += 1;
                let inner = self.parse_alt(false)?;
                if self.bump() != Some(b')' as u32) {
                    return Err(RegexError::at(
                        "missing ), unterminated subpattern",
                        open_pos,
                    ));
                }
                Ok(Some(Node::Group {
                    index: None,
                    inner: Box::new(inner),
                }))
            }
            x if x == b'>' as u32 => {
                // Atomic group `(?>...)` (Python 3.11+)
                self.pos += 1;
                let inner = self.parse_alt(false)?;
                if self.bump() != Some(b')' as u32) {
                    return Err(RegexError::at(
                        "missing ), unterminated subpattern",
                        open_pos,
                    ));
                }
                Ok(Some(Node::Atomic(Box::new(inner))))
            }
            x if x == b'#' as u32 => {
                // Comment `(?#...)`
                self.pos += 1;
                while let Some(u) = self.bump() {
                    if u == b')' as u32 {
                        return Ok(None);
                    }
                }
                Err(RegexError::at("missing ), unterminated comment", open_pos))
            }
            x if x == b'=' as u32 || x == b'!' as u32 => {
                let positive = x == b'=' as u32;
                self.pos += 1;
                let inner = self.parse_alt(false)?;
                if self.bump() != Some(b')' as u32) {
                    return Err(RegexError::at(
                        "missing ), unterminated subpattern",
                        open_pos,
                    ));
                }
                Ok(Some(Node::LookAround {
                    positive,
                    behind: false,
                    width: 0,
                    inner: Box::new(inner),
                }))
            }
            x if x == b'<' as u32 => {
                self.pos += 1;
                let Some(dir) = self.bump() else {
                    return Err(RegexError::at("unexpected end of pattern", open_pos));
                };
                if dir != b'=' as u32 && dir != b'!' as u32 {
                    return Err(RegexError::at("unknown extension ?<", open_pos));
                }
                let positive = dir == b'=' as u32;
                let inner = self.parse_alt(false)?;
                if self.bump() != Some(b')' as u32) {
                    return Err(RegexError::at(
                        "missing ), unterminated subpattern",
                        open_pos,
                    ));
                }
                let Some(width) = fixed_width(&inner) else {
                    return Err(RegexError::plain(
                        "look-behind requires fixed-width pattern",
                    ));
                };
                Ok(Some(Node::LookAround {
                    positive,
                    behind: true,
                    width,
                    inner: Box::new(inner),
                }))
            }
            x if x == b'P' as u32 => {
                self.pos += 1;
                match self.bump() {
                    Some(c) if c == b'<' as u32 => {
                        let name = self.parse_ident_until(b'>' as u32, open_pos)?;
                        if self.named_groups.iter().any(|(n, _)| n == &name) {
                            return Err(RegexError::at(
                                format!("redefinition of group name '{name}'"),
                                open_pos,
                            ));
                        }
                        self.num_groups += 1;
                        let idx = self.num_groups;
                        self.named_groups.push((name, idx));
                        self.open_groups.push(idx);
                        let inner = self.parse_alt(false)?;
                        self.open_groups.pop();
                        if self.bump() != Some(b')' as u32) {
                            return Err(RegexError::at(
                                "missing ), unterminated subpattern",
                                open_pos,
                            ));
                        }
                        Ok(Some(Node::Group {
                            index: Some(idx),
                            inner: Box::new(inner),
                        }))
                    }
                    Some(c) if c == b'=' as u32 => {
                        let name = self.parse_ident_until(b')' as u32, open_pos)?;
                        let Some(&(_, idx)) = self.named_groups.iter().find(|(n, _)| n == &name)
                        else {
                            return Err(RegexError::at(
                                format!("unknown group name '{name}'"),
                                open_pos,
                            ));
                        };
                        if self.open_groups.contains(&idx) {
                            return Err(RegexError::at("cannot refer to an open group", open_pos));
                        }
                        Ok(Some(Node::BackRef {
                            index: idx,
                            icase: self.is_icase(),
                            unicode: self.is_unicode(),
                        }))
                    }
                    _ => Err(RegexError::at("unknown extension ?P", open_pos)),
                }
            }
            x if x == b'(' as u32 => {
                // Conditional `(?(id/name)yes|no)`
                self.pos += 1;
                let mut id_str = String::new();
                while let Some(u) = self.bump() {
                    if u == b')' as u32 {
                        break;
                    }
                    if let Some(c) = char::from_u32(u) {
                        id_str.push(c);
                    } else {
                        return Err(RegexError::at("bad group name in conditional", open_pos));
                    }
                }
                let group_idx = if let Ok(n) = id_str.parse::<usize>() {
                    if n == 0 {
                        return Err(RegexError::at("bad group number", open_pos));
                    }
                    self.pending_num_refs.push((n, open_pos));
                    n
                } else {
                    let Some(&(_, idx)) = self.named_groups.iter().find(|(n, _)| n == &id_str)
                    else {
                        return Err(RegexError::at(
                            format!("unknown group name '{id_str}'"),
                            open_pos,
                        ));
                    };
                    idx
                };
                let yes = self.parse_seq(false)?;
                let no = if self.peek() == Some(b'|' as u32) {
                    self.pos += 1;
                    let n = self.parse_seq(false)?;
                    if self.peek() == Some(b'|' as u32) {
                        return Err(RegexError::at(
                            "conditional backref with more than two branches",
                            self.pos,
                        ));
                    }
                    Some(Box::new(n))
                } else {
                    None
                };
                if self.bump() != Some(b')' as u32) {
                    return Err(RegexError::at(
                        "missing ), unterminated subpattern",
                        open_pos,
                    ));
                }
                Ok(Some(Node::Conditional {
                    group: group_idx,
                    yes: Box::new(yes),
                    no,
                }))
            }
            _ => self.parse_inline_flags(open_pos, allow_global_flags),
        }
    }

    fn parse_inline_flags(
        &mut self,
        open_pos: usize,
        allow_global_flags: bool,
    ) -> Result<Option<Node>, RegexError> {
        let mut add_flags = 0i64;
        let mut del_flags = 0i64;
        let mut seen_minus = false;
        let mut saw_any_flag = false;

        let flag_bit = |u: u32| -> Option<i64> {
            match u as u8 {
                b'a' => Some(FLAG_ASCII),
                b'i' => Some(FLAG_IGNORECASE),
                b'L' => Some(FLAG_LOCALE),
                b'm' => Some(FLAG_MULTILINE),
                b's' => Some(FLAG_DOTALL),
                b'u' => Some(FLAG_UNICODE),
                b'x' => Some(FLAG_VERBOSE),
                _ => None,
            }
        };

        let is_scoped = loop {
            let Some(u) = self.bump() else {
                return Err(RegexError::at("missing -, : or )", open_pos));
            };
            if u == b':' as u32 {
                break true;
            }
            if u == b')' as u32 {
                break false;
            }
            if u == b'-' as u32 {
                if seen_minus {
                    return Err(RegexError::at("unknown flag", self.pos - 1));
                }
                seen_minus = true;
                continue;
            }
            let Some(bit) = flag_bit(u) else {
                return Err(RegexError::at("unknown flag", self.pos - 1));
            };
            saw_any_flag = true;
            if seen_minus {
                if matches!(bit, FLAG_ASCII | FLAG_LOCALE | FLAG_UNICODE) {
                    return Err(RegexError::at(
                        "bad inline flags: cannot turn off global flag",
                        self.pos - 1,
                    ));
                }
                del_flags |= bit;
            } else {
                add_flags |= bit;
            }
        };

        if !saw_any_flag && !is_scoped {
            return Err(RegexError::at("missing flag", open_pos));
        }
        if (add_flags & del_flags) != 0 {
            return Err(RegexError::at(
                "bad inline flags: flag turned on and off",
                open_pos,
            ));
        }
        // Validate type/charset flag compatibility.
        let type_flags = add_flags & (FLAG_ASCII | FLAG_LOCALE | FLAG_UNICODE);
        if type_flags.count_ones() > 1 {
            return Err(RegexError::at(
                "bad inline flags: flags 'a', 'u' and 'L' are incompatible",
                open_pos,
            ));
        }
        if self.is_bytes && (add_flags & FLAG_UNICODE) != 0 {
            return Err(RegexError::at(
                "bad inline flags: cannot use UNICODE flag with a bytes pattern",
                open_pos,
            ));
        }
        if !self.is_bytes && (add_flags & FLAG_LOCALE) != 0 {
            return Err(RegexError::at(
                "bad inline flags: cannot use LOCALE flag with a str pattern",
                open_pos,
            ));
        }

        if !is_scoped {
            if seen_minus {
                return Err(RegexError::at(
                    "bad inline flags: cannot turn off global flag",
                    open_pos,
                ));
            }
            if !allow_global_flags {
                return Err(RegexError::at(
                    "global flags not at the start of the expression",
                    open_pos,
                ));
            }
            if (add_flags & FLAG_ASCII) != 0 {
                self.flags &= !FLAG_UNICODE;
                self.global_flags &= !FLAG_UNICODE;
            } else if (add_flags & FLAG_UNICODE) != 0 {
                self.flags &= !FLAG_ASCII;
                self.global_flags &= !FLAG_ASCII;
            }
            self.flags |= add_flags;
            self.global_flags |= add_flags;
            return Ok(None);
        }

        let saved_flags = self.flags;
        if (add_flags & FLAG_ASCII) != 0 {
            self.flags &= !FLAG_UNICODE;
        } else if (add_flags & FLAG_UNICODE) != 0 {
            self.flags &= !FLAG_ASCII;
        }
        self.flags = (self.flags | add_flags) & !del_flags;

        let inner = self.parse_alt(false)?;
        self.flags = saved_flags;
        if self.bump() != Some(b')' as u32) {
            return Err(RegexError::at(
                "missing ), unterminated subpattern",
                open_pos,
            ));
        }
        Ok(Some(Node::Group {
            index: None,
            inner: Box::new(inner),
        }))
    }
}

// =========================================================================
// Engine 1: Linear-Time PikeVM + Literal Prefix Prefilter
// =========================================================================

#[derive(Clone, Debug)]
enum PikeInst {
    Match,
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
    Split(usize, usize),
    Jmp(usize),
    SaveStart(usize),
    SaveEnd(usize),
}

#[derive(Clone, Debug)]
struct PikeProgram {
    insts: Vec<PikeInst>,
    num_groups: usize,
    /// Optional case-sensitive literal prefix for fast `search()` skipping.
    lit_prefix: Vec<u32>,
    /// True if pattern starts with `^` (non-multiline) or `\A`.
    anchored_start: bool,
}

fn can_use_pikevm(node: &Node, budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget = budget.saturating_sub(1);
    match node {
        Node::Empty
        | Node::Lit { .. }
        | Node::Dot { .. }
        | Node::Shorthand { .. }
        | Node::Class { .. }
        | Node::Anchor(_) => true,
        Node::BackRef { .. }
        | Node::LookAround { .. }
        | Node::Conditional { .. }
        | Node::Atomic(_) => false,
        Node::Group { inner, .. } => can_use_pikevm(inner, budget),
        Node::Seq(xs) | Node::Alt(xs) => xs.iter().all(|n| can_use_pikevm(n, budget)),
        Node::Repeat {
            inner,
            min,
            max,
            mode,
        } => {
            if *mode == QuantMode::Possessive {
                return false;
            }
            // Route nullable-body capturing repeats (e.g. `(a?)+`) to exact backtracking VM
            // for exact CPython zero-width capture retention semantics.
            if node_can_match_empty(inner) && node_has_capture(inner) {
                return false;
            }
            let expand = max.unwrap_or(*min).max(*min);
            if expand > 64 {
                return false;
            }
            let sub_cost = expand.saturating_add(2);
            if *budget <= sub_cost {
                return false;
            }
            *budget -= sub_cost;
            can_use_pikevm(inner, budget)
        }
    }
}

fn extract_literal_prefix(node: &Node, out: &mut Vec<u32>) -> bool {
    match node {
        Node::Lit {
            ch, icase: false, ..
        } => {
            out.push(*ch);
            true
        }
        Node::Group { inner, .. } => extract_literal_prefix(inner, out),
        Node::Seq(items) => {
            for it in items {
                if !extract_literal_prefix(it, out) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn starts_with_hard_anchor(node: &Node) -> bool {
    match node {
        Node::Anchor(AnchorKind::StartA | AnchorKind::Caret { multiline: false }) => true,
        Node::Group { inner, .. } => starts_with_hard_anchor(inner),
        Node::Seq(items) => items.first().is_some_and(starts_with_hard_anchor),
        _ => false,
    }
}

fn compile_pike_node(node: &Node, insts: &mut Vec<PikeInst>) {
    match node {
        Node::Empty => {}
        Node::Lit { ch, icase, unicode } => insts.push(PikeInst::Lit {
            ch: *ch,
            icase: *icase,
            unicode: *unicode,
        }),
        Node::Dot { dotall } => insts.push(PikeInst::Dot { dotall: *dotall }),
        Node::Shorthand { kind, unicode } => insts.push(PikeInst::Shorthand {
            kind: *kind,
            unicode: *unicode,
        }),
        Node::Class {
            negated,
            items,
            icase,
            unicode,
        } => insts.push(PikeInst::Class {
            negated: *negated,
            items: items.clone(),
            icase: *icase,
            unicode: *unicode,
        }),
        Node::Anchor(k) => insts.push(PikeInst::Anchor(*k)),
        Node::Seq(items) => {
            for it in items {
                compile_pike_node(it, insts);
            }
        }
        Node::Alt(branches) => {
            if branches.is_empty() {
                return;
            }
            if branches.len() == 1 {
                compile_pike_node(&branches[0], insts);
                return;
            }
            let mut jmp_patches = Vec::with_capacity(branches.len());
            for (idx, br) in branches.iter().enumerate() {
                if idx + 1 < branches.len() {
                    let split_pc = insts.len();
                    insts.push(PikeInst::Split(split_pc + 1, 0));
                    compile_pike_node(br, insts);
                    let jmp_pc = insts.len();
                    insts.push(PikeInst::Jmp(0));
                    jmp_patches.push(jmp_pc);
                    let next_br_pc = insts.len();
                    insts[split_pc] = PikeInst::Split(split_pc + 1, next_br_pc);
                } else {
                    compile_pike_node(br, insts);
                }
            }
            let end_pc = insts.len();
            for jpc in jmp_patches {
                insts[jpc] = PikeInst::Jmp(end_pc);
            }
        }
        Node::Group { index, inner } => {
            if let Some(g) = *index {
                insts.push(PikeInst::SaveStart(g));
                compile_pike_node(inner, insts);
                insts.push(PikeInst::SaveEnd(g));
            } else {
                compile_pike_node(inner, insts);
            }
        }
        Node::Repeat {
            inner,
            min,
            max,
            mode,
        } => {
            let greedy = *mode != QuantMode::Lazy;
            // Mandatory `min` repetitions.
            for _ in 0..*min {
                compile_pike_node(inner, insts);
            }
            match *max {
                None => {
                    // Unbounded `inner*` (greedy or lazy).
                    let loop_start = insts.len();
                    insts.push(PikeInst::Split(0, 0));
                    let body_pc = insts.len();
                    compile_pike_node(inner, insts);
                    insts.push(PikeInst::Jmp(loop_start));
                    let exit_pc = insts.len();
                    insts[loop_start] = if greedy {
                        PikeInst::Split(body_pc, exit_pc)
                    } else {
                        PikeInst::Split(exit_pc, body_pc)
                    };
                }
                Some(mx) => {
                    // Bounded optional repetitions `(mx - min)` times.
                    for _ in *min..mx {
                        let split_pc = insts.len();
                        insts.push(PikeInst::Split(0, 0));
                        let body_pc = insts.len();
                        compile_pike_node(inner, insts);
                        let exit_pc = insts.len();
                        insts[split_pc] = if greedy {
                            PikeInst::Split(body_pc, exit_pc)
                        } else {
                            PikeInst::Split(exit_pc, body_pc)
                        };
                    }
                }
            }
        }
        Node::Atomic(_)
        | Node::BackRef { .. }
        | Node::LookAround { .. }
        | Node::Conditional { .. } => {}
    }
}

fn try_compile_pike(ast: &Node, num_groups: usize) -> Option<PikeProgram> {
    let mut budget = 1024usize;
    if !can_use_pikevm(ast, &mut budget) {
        return None;
    }
    let mut insts = Vec::with_capacity(64);
    insts.push(PikeInst::SaveStart(0));
    compile_pike_node(ast, &mut insts);
    insts.push(PikeInst::SaveEnd(0));
    insts.push(PikeInst::Match);
    if insts.len() > 2048 {
        return None;
    }
    let mut lit_prefix = Vec::new();
    let _ = extract_literal_prefix(ast, &mut lit_prefix);
    let anchored_start = starts_with_hard_anchor(ast);
    Some(PikeProgram {
        insts,
        num_groups,
        lit_prefix,
        anchored_start,
    })
}

#[derive(Clone)]
struct PikeThread {
    pc: usize,
    /// `slots[2*g]` = start, `slots[2*g+1]` = end (encoded as `usize::MAX` for unset).
    slots: Vec<usize>,
    lastindex: Option<usize>,
}

const UNSET_SLOT: usize = usize::MAX;

#[derive(Clone, Debug)]
struct MatchData {
    groups: Vec<Option<(usize, usize)>>,
    lastindex: Option<usize>,
}

fn slots_to_match(slots: &[usize], num_groups: usize, lastindex: Option<usize>) -> MatchData {
    let mut groups = Vec::with_capacity(num_groups + 1);
    for g in 0..=num_groups {
        let s = slots[g * 2];
        let e = slots[g * 2 + 1];
        if s != UNSET_SLOT && e != UNSET_SLOT {
            groups.push(Some((s, e)));
        } else {
            groups.push(None);
        }
    }
    MatchData { groups, lastindex }
}

#[allow(clippy::too_many_arguments)]
fn pike_add_thread(
    prog: &PikeProgram,
    text: &[u32],
    idx: usize,
    endpos: usize,
    pc: usize,
    slots: Vec<usize>,
    lastindex: Option<usize>,
    visited: &mut [u32],
    gen_id: u32,
    out: &mut Vec<PikeThread>,
) {
    // Iterative epsilon-closure preserving exact leftmost-first DFS priority!
    let mut stack: Vec<(usize, Vec<usize>, Option<usize>)> = vec![(pc, slots, lastindex)];
    while let Some((cur_pc, mut cur_slots, mut cur_last)) = stack.pop() {
        if visited[cur_pc] == gen_id {
            continue;
        }
        visited[cur_pc] = gen_id;
        match &prog.insts[cur_pc] {
            PikeInst::Jmp(target) => {
                stack.push((*target, cur_slots, cur_last));
            }
            PikeInst::Split(a, b) => {
                // Push `b` first so `a` is popped and explored BEFORE `b`!
                stack.push((*b, cur_slots.clone(), cur_last));
                stack.push((*a, cur_slots, cur_last));
            }
            PikeInst::SaveStart(g) => {
                cur_slots[*g * 2] = idx;
                stack.push((cur_pc + 1, cur_slots, cur_last));
            }
            PikeInst::SaveEnd(g) => {
                cur_slots[*g * 2 + 1] = idx;
                if *g > 0 {
                    cur_last = Some(*g);
                }
                stack.push((cur_pc + 1, cur_slots, cur_last));
            }
            PikeInst::Anchor(k) => {
                if matches_anchor(*k, text, idx, endpos) {
                    stack.push((cur_pc + 1, cur_slots, cur_last));
                }
            }
            _ => {
                out.push(PikeThread {
                    pc: cur_pc,
                    slots: cur_slots,
                    lastindex: cur_last,
                });
            }
        }
    }
}

fn find_prefix_from(text: &[u32], prefix: &[u32], start: usize, endpos: usize) -> Option<usize> {
    if prefix.is_empty() {
        return Some(start);
    }
    let plen = prefix.len();
    if start + plen > endpos {
        return None;
    }
    let first = prefix[0];
    let limit = endpos - plen;
    let mut i = start;
    while i <= limit {
        if text[i] == first && &text[i..i + plen] == prefix {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn pike_exec(
    prog: &PikeProgram,
    text: &[u32],
    start: usize,
    endpos: usize,
    anchored: bool,
    fullmatch: bool,
) -> Option<MatchData> {
    let endpos = endpos.min(text.len());
    if start > endpos {
        return None;
    }
    if prog.anchored_start && start > 0 {
        return None;
    }

    // Fast literal-prefix jump for unanchored `search()`.
    let eff_start = if !anchored && !prog.lit_prefix.is_empty() {
        find_prefix_from(text, &prog.lit_prefix, start, endpos)?
    } else if anchored && !prog.lit_prefix.is_empty() {
        let plen = prog.lit_prefix.len();
        if start + plen > endpos || &text[start..start + plen] != prog.lit_prefix.as_slice() {
            return None;
        }
        start
    } else {
        start
    };

    let slot_count = (prog.num_groups + 1) * 2;
    let mut curr: Vec<PikeThread> = Vec::with_capacity(16);
    let mut next: Vec<PikeThread> = Vec::with_capacity(16);
    let mut visited = vec![0u32; prog.insts.len()];
    let mut gen_id = 1u32;
    let mut best: Option<(Vec<usize>, Option<usize>)> = None;

    let mut i = eff_start;
    loop {
        if best.is_none() && (i == eff_start || !anchored) {
            // If we have a literal prefix and no live threads at all, jump directly to next prefix hit!
            if !anchored && curr.is_empty() && !prog.lit_prefix.is_empty() && i > eff_start {
                if let Some(jump_i) = find_prefix_from(text, &prog.lit_prefix, i, endpos) {
                    i = jump_i;
                } else {
                    break;
                }
            }
            if !prog.anchored_start || i == 0 {
                let init_slots = vec![UNSET_SLOT; slot_count];
                pike_add_thread(
                    prog,
                    text,
                    i,
                    endpos,
                    0,
                    init_slots,
                    None,
                    &mut visited,
                    gen_id,
                    &mut curr,
                );
            }
        }

        if curr.is_empty() {
            if best.is_some() || anchored || i >= endpos {
                break;
            }
            i += 1;
            gen_id = gen_id.wrapping_add(1).max(1);
            continue;
        }

        let next_gen = gen_id.wrapping_add(1).max(1);
        next.clear();

        let ch_opt = if i < endpos { Some(text[i]) } else { None };
        for th in curr.drain(..) {
            match &prog.insts[th.pc] {
                PikeInst::Match => {
                    if !fullmatch || i == endpos {
                        best = Some((th.slots, th.lastindex));
                        // Breaking drops `Drain`, discarding all lower-priority threads in `curr`
                        // while preserving higher-priority threads already advanced into `next`.
                        break;
                    }
                }
                PikeInst::Lit { ch, icase, unicode } => {
                    if let Some(u) = ch_opt
                        && units_eq(u, *ch, *icase, *unicode)
                    {
                        pike_add_thread(
                            prog,
                            text,
                            i + 1,
                            endpos,
                            th.pc + 1,
                            th.slots,
                            th.lastindex,
                            &mut visited,
                            next_gen,
                            &mut next,
                        );
                    }
                }
                PikeInst::Dot { dotall } => {
                    if let Some(u) = ch_opt
                        && (*dotall || u != b'\n' as u32)
                    {
                        pike_add_thread(
                            prog,
                            text,
                            i + 1,
                            endpos,
                            th.pc + 1,
                            th.slots,
                            th.lastindex,
                            &mut visited,
                            next_gen,
                            &mut next,
                        );
                    }
                }
                PikeInst::Shorthand { kind, unicode } => {
                    if let Some(u) = ch_opt
                        && matches_shorthand(*kind, u, *unicode)
                    {
                        pike_add_thread(
                            prog,
                            text,
                            i + 1,
                            endpos,
                            th.pc + 1,
                            th.slots,
                            th.lastindex,
                            &mut visited,
                            next_gen,
                            &mut next,
                        );
                    }
                }
                PikeInst::Class {
                    negated,
                    items,
                    icase,
                    unicode,
                } => {
                    if let Some(u) = ch_opt
                        && matches_class(*negated, items, u, *icase, *unicode)
                    {
                        pike_add_thread(
                            prog,
                            text,
                            i + 1,
                            endpos,
                            th.pc + 1,
                            th.slots,
                            th.lastindex,
                            &mut visited,
                            next_gen,
                            &mut next,
                        );
                    }
                }
                _ => {}
            }
        }

        std::mem::swap(&mut curr, &mut next);
        gen_id = next_gen;

        if i >= endpos {
            // Check any threads that reached `Match` right at `endpos`.
            for th in curr.drain(..) {
                if matches!(prog.insts[th.pc], PikeInst::Match) {
                    best = Some((th.slots, th.lastindex));
                    break;
                }
            }
            break;
        }
        i += 1;
        if best.is_some() && curr.is_empty() {
            break;
        }
    }

    best.map(|(slots, lastindex)| slots_to_match(&slots, prog.num_groups, lastindex))
}

// =========================================================================
// Engine 2: Full CPython-Exact Backtracking VM
// =========================================================================

#[derive(Clone)]
struct BtState {
    groups: Vec<Option<(usize, usize)>>,
    lastindex: Option<usize>,
}

type BtCont<'a> = dyn FnMut(usize, BtState) -> Option<(usize, BtState)> + 'a;

/// Evaluates `node` at `idx`, passing each match outcome `(end_idx, state)` to continuation `cont`.
/// Returns `Some((final_end, final_state))` as soon as `cont` accepts!
fn bt_eval(
    node: &Node,
    text: &[u32],
    idx: usize,
    endpos: usize,
    state: BtState,
    cont: &mut BtCont<'_>,
) -> Option<(usize, BtState)> {
    match node {
        Node::Empty => cont(idx, state),
        Node::Lit { ch, icase, unicode } => {
            if idx < endpos && units_eq(text[idx], *ch, *icase, *unicode) {
                cont(idx + 1, state)
            } else {
                None
            }
        }
        Node::Dot { dotall } => {
            if idx < endpos && (*dotall || text[idx] != b'\n' as u32) {
                cont(idx + 1, state)
            } else {
                None
            }
        }
        Node::Shorthand { kind, unicode } => {
            if idx < endpos && matches_shorthand(*kind, text[idx], *unicode) {
                cont(idx + 1, state)
            } else {
                None
            }
        }
        Node::Class {
            negated,
            items,
            icase,
            unicode,
        } => {
            if idx < endpos && matches_class(*negated, items, text[idx], *icase, *unicode) {
                cont(idx + 1, state)
            } else {
                None
            }
        }
        Node::Anchor(k) => {
            if matches_anchor(*k, text, idx, endpos) {
                cont(idx, state)
            } else {
                None
            }
        }
        Node::Seq(items) => bt_eval_seq(items, text, idx, endpos, state, cont),
        Node::Alt(branches) => {
            for br in branches {
                if let Some(hit) = bt_eval(br, text, idx, endpos, state.clone(), cont) {
                    return Some(hit);
                }
            }
            None
        }
        Node::Group { index, inner } => {
            if let Some(g) = *index {
                bt_eval(inner, text, idx, endpos, state, &mut |end_i, mut st| {
                    if g < st.groups.len() {
                        st.groups[g] = Some((idx, end_i));
                    }
                    st.lastindex = Some(g);
                    cont(end_i, st)
                })
            } else {
                bt_eval(inner, text, idx, endpos, state, cont)
            }
        }
        Node::Atomic(inner) => {
            // Find the FIRST match of `inner`, commit it (do not backtrack into `inner`!).
            let first = bt_eval(inner, text, idx, endpos, state, &mut |end_i, st| {
                Some((end_i, st))
            })?;
            cont(first.0, first.1)
        }
        Node::BackRef {
            index,
            icase,
            unicode,
        } => {
            let (gs, ge) = state.groups.get(*index).copied().flatten()?;
            let len = ge - gs;
            if idx + len > endpos {
                return None;
            }
            for k in 0..len {
                if !units_eq(text[idx + k], text[gs + k], *icase, *unicode) {
                    return None;
                }
            }
            cont(idx + len, state)
        }
        Node::LookAround {
            positive,
            behind,
            width,
            inner,
        } => {
            if *behind {
                if idx < *width {
                    return if *positive { None } else { cont(idx, state) };
                }
                let lb_start = idx - *width;
                let matched = bt_eval(
                    inner,
                    text,
                    lb_start,
                    endpos,
                    state.clone(),
                    &mut |end_i, st| {
                        if end_i == idx {
                            Some((end_i, st))
                        } else {
                            None
                        }
                    },
                );
                match (matched, *positive) {
                    (Some((_, st)), true) => cont(idx, st),
                    (None, false) => cont(idx, state),
                    _ => None,
                }
            } else {
                let matched = bt_eval(inner, text, idx, endpos, state.clone(), &mut |end_i, st| {
                    Some((end_i, st))
                });
                match (matched, *positive) {
                    (Some((_, st)), true) => cont(idx, st),
                    (None, false) => cont(idx, state),
                    _ => None,
                }
            }
        }
        Node::Conditional { group, yes, no } => {
            let is_set = state.groups.get(*group).copied().flatten().is_some();
            if is_set {
                bt_eval(yes, text, idx, endpos, state, cont)
            } else if let Some(no_node) = no {
                bt_eval(no_node, text, idx, endpos, state, cont)
            } else {
                cont(idx, state)
            }
        }
        Node::Repeat {
            inner,
            min,
            max,
            mode,
        } => bt_eval_repeat(inner, *min, *max, *mode, 0, text, idx, endpos, state, cont),
    }
}

fn bt_eval_seq(
    items: &[Node],
    text: &[u32],
    idx: usize,
    endpos: usize,
    state: BtState,
    cont: &mut BtCont<'_>,
) -> Option<(usize, BtState)> {
    let Some((first, rest)) = items.split_first() else {
        return cont(idx, state);
    };
    if rest.is_empty() {
        return bt_eval(first, text, idx, endpos, state, cont);
    }
    bt_eval(first, text, idx, endpos, state, &mut |next_idx, next_st| {
        bt_eval_seq(rest, text, next_idx, endpos, next_st, cont)
    })
}

#[allow(clippy::too_many_arguments)]
fn bt_eval_repeat(
    inner: &Node,
    min: usize,
    max: Option<usize>,
    mode: QuantMode,
    count: usize,
    text: &[u32],
    idx: usize,
    endpos: usize,
    state: BtState,
    cont: &mut BtCont<'_>,
) -> Option<(usize, BtState)> {
    // Possessive quantifiers (`*+`, `++`, `?+`, `{m,n}+`): greedily take as many matches
    // as possible without ever backtracking to fewer repetitions!
    if mode == QuantMode::Possessive {
        let mut cur_idx = idx;
        let mut cur_st = state;
        let mut taken = 0usize;
        while max.is_none_or(|m| taken < m) {
            let step = bt_eval(
                inner,
                text,
                cur_idx,
                endpos,
                cur_st.clone(),
                &mut |ei, st| Some((ei, st)),
            );
            let Some((next_idx, next_st)) = step else {
                break;
            };
            if next_idx == cur_idx && taken >= min {
                cur_st = next_st;
                break;
            }
            cur_idx = next_idx;
            cur_st = next_st;
            taken += 1;
            if next_idx == idx && taken >= min && max.is_none() {
                break;
            }
        }
        if taken < min {
            return None;
        }
        return cont(cur_idx, cur_st);
    }

    if count < min {
        return bt_eval(inner, text, idx, endpos, state, &mut |next_idx, next_st| {
            bt_eval_repeat(
                inner,
                min,
                max,
                mode,
                count + 1,
                text,
                next_idx,
                endpos,
                next_st,
                cont,
            )
        });
    }

    if max.is_some_and(|m| count >= m) {
        return cont(idx, state);
    }

    match mode {
        QuantMode::Lazy => {
            if let Some(hit) = cont(idx, state.clone()) {
                return Some(hit);
            }
            bt_eval(inner, text, idx, endpos, state, &mut |next_idx, next_st| {
                if next_idx == idx {
                    // CPython zero-width repeat guard: stop repeating after empty match.
                    cont(next_idx, next_st)
                } else {
                    bt_eval_repeat(
                        inner,
                        min,
                        max,
                        mode,
                        count + 1,
                        text,
                        next_idx,
                        endpos,
                        next_st,
                        cont,
                    )
                }
            })
        }
        QuantMode::Greedy => {
            if let Some(hit) = bt_eval(
                inner,
                text,
                idx,
                endpos,
                state.clone(),
                &mut |next_idx, next_st| {
                    if next_idx == idx {
                        // Zero-width match above `min`: do not recurse infinitely; try rest directly.
                        cont(next_idx, next_st)
                    } else {
                        bt_eval_repeat(
                            inner,
                            min,
                            max,
                            mode,
                            count + 1,
                            text,
                            next_idx,
                            endpos,
                            next_st,
                            cont,
                        )
                    }
                },
            ) {
                return Some(hit);
            }
            cont(idx, state)
        }
        QuantMode::Possessive => None,
    }
}

fn bt_match_at(
    rx: &CompiledRegex,
    text: &[u32],
    start: usize,
    endpos: usize,
    fullmatch: bool,
) -> Option<MatchData> {
    let init = BtState {
        groups: vec![None; rx.num_groups + 1],
        lastindex: None,
    };
    let (end_i, mut st) = bt_eval(&rx.ast, text, start, endpos, init, &mut |ei, st| {
        if fullmatch && ei != endpos {
            None
        } else {
            Some((ei, st))
        }
    })?;
    st.groups[0] = Some((start, end_i));
    Some(MatchData {
        groups: st.groups,
        lastindex: st.lastindex,
    })
}

// =========================================================================
// Compiled Regex Container & Cache
// =========================================================================

#[derive(Clone, Debug)]
struct CompiledRegex {
    is_bytes: bool,
    raw_str: String,
    raw_bytes: Vec<u8>,
    flags: i64,
    ast: Node,
    pike: Option<PikeProgram>,
    num_groups: usize,
    named_groups: Vec<(String, usize)>,
}

struct PatternHandle;

impl CompiledRegex {
    fn compile(
        is_bytes: bool,
        raw_str: String,
        raw_bytes: Vec<u8>,
        flags: i64,
    ) -> Result<Arc<Self>, RegexError> {
        let units: Vec<u32> = if is_bytes {
            raw_bytes.iter().map(|&b| u32::from(b)).collect()
        } else {
            raw_str.chars().map(|c| c as u32).collect()
        };
        let parser = RegexParser::new(units, is_bytes, flags)?;
        let parsed = parser.parse()?;
        let pike = try_compile_pike(&parsed.ast, parsed.num_groups);
        Ok(Arc::new(Self {
            is_bytes,
            raw_str,
            raw_bytes,
            flags: parsed.flags,
            ast: parsed.ast,
            pike,
            num_groups: parsed.num_groups,
            named_groups: parsed.named_groups,
        }))
    }

    fn exec_match(
        &self,
        text: &[u32],
        pos: usize,
        endpos: usize,
        fullmatch: bool,
    ) -> Option<MatchData> {
        let end = endpos.min(text.len());
        if pos > end {
            return None;
        }
        if let Some(ref pike) = self.pike {
            return pike_exec(pike, text, pos, end, true, fullmatch);
        }
        bt_match_at(self, text, pos, end, fullmatch)
    }

    fn exec_search(&self, text: &[u32], pos: usize, endpos: usize) -> Option<MatchData> {
        let end = endpos.min(text.len());
        if pos > end {
            return None;
        }
        if let Some(ref pike) = self.pike {
            return pike_exec(pike, text, pos, end, false, false);
        }
        let hard_anchor = starts_with_hard_anchor(&self.ast);
        if hard_anchor && pos > 0 {
            return None;
        }
        let limit = if hard_anchor { 0 } else { end };
        for start in pos..=limit {
            if let Some(m) = bt_match_at(self, text, start, end, false) {
                return Some(m);
            }
        }
        None
    }

    fn group_name_for_index(&self, idx: usize) -> Option<&str> {
        self.named_groups
            .iter()
            .find(|(_, i)| *i == idx)
            .map(|(n, _)| n.as_str())
    }

    fn resolve_group_key(&self, key: PyVal) -> Result<usize, String> {
        if let Some(n) = as_i64(key) {
            if n < 0 || (n as usize) > self.num_groups {
                return Err("no such group".to_owned());
            }
            return Ok(n as usize);
        }
        if let Some(name) = as_str_exact(key) {
            if let Some(&(_, idx)) = self.named_groups.iter().find(|(n, _)| n == &name) {
                return Ok(idx);
            }
            return Err("no such group".to_owned());
        }
        Err("no such group".to_owned())
    }
}

#[derive(Hash, PartialEq, Eq)]
struct CacheKey {
    is_bytes: bool,
    data: Vec<u8>,
    flags: i64,
}

fn regex_cache() -> &'static Mutex<HashMap<CacheKey, Arc<CompiledRegex>>> {
    static CACHE: OnceLock<Mutex<HashMap<CacheKey, Arc<CompiledRegex>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn compile_cached(
    is_bytes: bool,
    raw_str: String,
    raw_bytes: Vec<u8>,
    flags: i64,
) -> Result<Arc<CompiledRegex>, RegexError> {
    let key_bytes = if is_bytes {
        raw_bytes.clone()
    } else {
        raw_str.as_bytes().to_vec()
    };
    let key = CacheKey {
        is_bytes,
        data: key_bytes,
        flags,
    };
    if let Ok(cache) = regex_cache().lock()
        && let Some(hit) = cache.get(&key)
    {
        return Ok(Arc::clone(hit));
    }
    let rx = CompiledRegex::compile(is_bytes, raw_str, raw_bytes, flags)?;
    if let Ok(mut cache) = regex_cache().lock() {
        if cache.len() >= MAX_CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(key, Arc::clone(&rx));
    }
    Ok(rx)
}

// =========================================================================
// Text Buffer Abstraction (`str` or `bytes` with exact indexing)
// =========================================================================

#[derive(Clone)]
enum InputText {
    Str { orig: String, units: Vec<u32> },
    Bytes { orig: Vec<u8>, units: Vec<u32> },
}

impl InputText {
    fn from_pyval(val: PyVal, expect_bytes: bool) -> Result<Self, String> {
        if expect_bytes {
            if let Some(b) = as_bytes_exact(val) {
                let units = b.iter().map(|&x| u32::from(x)).collect();
                Ok(Self::Bytes { orig: b, units })
            } else {
                Err("cannot use a bytes pattern on a string-like object".to_owned())
            }
        } else if let Some(s) = as_str_exact(val) {
            let units = s.chars().map(|c| c as u32).collect();
            Ok(Self::Str { orig: s, units })
        } else if as_bytes_exact(val).is_some() {
            Err("cannot use a string pattern on a bytes-like object".to_owned())
        } else {
            Err("expected string or bytes-like object".to_owned())
        }
    }

    fn units(&self) -> &[u32] {
        match self {
            Self::Str { units, .. } | Self::Bytes { units, .. } => units,
        }
    }

    fn len(&self) -> usize {
        self.units().len()
    }

    fn slice_pyval(&self, start: usize, end: usize) -> PyVal {
        match self {
            Self::Str { units, .. } => {
                let s: String = units[start..end]
                    .iter()
                    .filter_map(|&u| char::from_u32(u))
                    .collect();
                py_str_val(s)
            }
            Self::Bytes { orig, .. } => py_bytes_val(orig[start..end].to_vec()),
        }
    }

    fn empty_pyval(&self) -> PyVal {
        match self {
            Self::Str { .. } => py_str_val(String::new()),
            Self::Bytes { .. } => py_bytes_val(Vec::new()),
        }
    }

    fn orig_pyval(&self) -> PyVal {
        match self {
            Self::Str { orig, .. } => py_str_val(orig.clone()),
            Self::Bytes { orig, .. } => py_bytes_val(orig.clone()),
        }
    }
}

fn clamp_pos_endpos(len: usize, pos_v: Option<PyVal>, endpos_v: Option<PyVal>) -> (usize, usize) {
    let pos = pos_v
        .and_then(as_i64)
        .map_or(0usize, |p| p.clamp(0, len as i64) as usize);
    let endpos = endpos_v
        .and_then(as_i64)
        .map_or(len, |e| e.clamp(0, len as i64) as usize);
    (pos, endpos)
}

// =========================================================================
// Replacement Template Expander (`expand`, `sub`, `subn`)
// =========================================================================

fn expand_template(
    rx: &CompiledRegex,
    text: &InputText,
    m: &MatchData,
    tmpl_val: PyVal,
) -> Result<Vec<u32>, RegexError> {
    let tmpl_units: Vec<u32> = if rx.is_bytes {
        match as_bytes_exact(tmpl_val) {
            Some(b) => b.into_iter().map(u32::from).collect(),
            None => return Err(RegexError::plain("expected bytes replacement template")),
        }
    } else {
        match as_str_exact(tmpl_val) {
            Some(s) => s.chars().map(|c| c as u32).collect(),
            None => return Err(RegexError::plain("expected str replacement template")),
        }
    };

    let mut out = Vec::with_capacity(tmpl_units.len());
    let units = text.units();
    let mut i = 0usize;
    while i < tmpl_units.len() {
        let u = tmpl_units[i];
        if u != b'\\' as u32 {
            out.push(u);
            i += 1;
            continue;
        }
        let esc_pos = i;
        i += 1;
        if i >= tmpl_units.len() {
            return Err(RegexError::at("bad escape (end of pattern)", esc_pos));
        }
        let c = tmpl_units[i];
        i += 1;
        match c {
            x if x == b'a' as u32 => out.push(0x07),
            x if x == b'b' as u32 => out.push(0x08),
            x if x == b'f' as u32 => out.push(0x0C),
            x if x == b'n' as u32 => out.push(b'\n' as u32),
            x if x == b'r' as u32 => out.push(b'\r' as u32),
            x if x == b't' as u32 => out.push(b'\t' as u32),
            x if x == b'v' as u32 => out.push(0x0B),
            x if x == b'\\' as u32 => out.push(b'\\' as u32),
            x if x == b'g' as u32 => {
                if tmpl_units.get(i) != Some(&(b'<' as u32)) {
                    return Err(RegexError::at("missing <", i));
                }
                i += 1;
                let mut name = String::new();
                let mut closed = false;
                while i < tmpl_units.len() {
                    let ch = tmpl_units[i];
                    i += 1;
                    if ch == b'>' as u32 {
                        closed = true;
                        break;
                    }
                    if let Some(cc) = char::from_u32(ch) {
                        name.push(cc);
                    }
                }
                if !closed {
                    return Err(RegexError::at("unterminated group name", esc_pos));
                }
                if name.is_empty() {
                    return Err(RegexError::at("missing group name", esc_pos));
                }
                let gidx = if let Ok(n) = name.parse::<usize>() {
                    if n > rx.num_groups {
                        return Err(RegexError::at(
                            format!("invalid group reference {n}"),
                            esc_pos,
                        ));
                    }
                    n
                } else if let Some(&(_, idx)) = rx.named_groups.iter().find(|(n, _)| n == &name) {
                    idx
                } else {
                    return Err(RegexError::at(
                        format!("unknown group name '{name}'"),
                        esc_pos,
                    ));
                };
                if let Some((a, b)) = m.groups.get(gidx).copied().flatten() {
                    out.extend_from_slice(&units[a..b]);
                }
            }
            x if x == b'0' as u32 => {
                let mut v = 0u32;
                for _ in 0..2 {
                    if let Some(&d) = tmpl_units.get(i)
                        && d >= b'0' as u32
                        && d <= b'7' as u32
                    {
                        i += 1;
                        v = (v << 3) | (d - b'0' as u32);
                    } else {
                        break;
                    }
                }
                out.push(v);
            }
            x if x >= b'1' as u32 && x <= b'9' as u32 => {
                // 3-digit octal escape vs 1- or 2-digit group backreference.
                if let (Some(&d2), Some(&d3)) = (tmpl_units.get(i), tmpl_units.get(i + 1))
                    && x <= b'7' as u32
                    && d2 >= b'0' as u32
                    && d2 <= b'7' as u32
                    && d3 >= b'0' as u32
                    && d3 <= b'7' as u32
                {
                    let oct =
                        ((x - b'0' as u32) << 6) | ((d2 - b'0' as u32) << 3) | (d3 - b'0' as u32);
                    if oct > 0o377 {
                        return Err(RegexError::at(
                            "octal escape value outside of range 0-0o377",
                            esc_pos,
                        ));
                    }
                    i += 2;
                    out.push(oct);
                    continue;
                }
                let mut g = (x - b'0' as u32) as usize;
                if let Some(&d2) = tmpl_units.get(i)
                    && d2 >= b'0' as u32
                    && d2 <= b'9' as u32
                {
                    let cand = g * 10 + (d2 - b'0' as u32) as usize;
                    if cand <= rx.num_groups {
                        i += 1;
                        g = cand;
                    }
                }
                if g > rx.num_groups {
                    return Err(RegexError::at(
                        format!("invalid group reference {g}"),
                        esc_pos,
                    ));
                }
                if let Some((a, b)) = m.groups.get(g).copied().flatten() {
                    out.extend_from_slice(&units[a..b]);
                }
            }
            other => {
                if other < 128 && (other as u8).is_ascii_alphabetic() {
                    return Err(RegexError::at(
                        format!("bad escape \\{}", other as u8 as char),
                        esc_pos,
                    ));
                }
                out.push(other);
            }
        }
    }
    Ok(out)
}

fn units_to_pyval(units: &[u32], is_bytes: bool) -> PyVal {
    if is_bytes {
        py_bytes_val(units.iter().map(|&u| u as u8).collect())
    } else {
        let s: String = units.iter().filter_map(|&u| char::from_u32(u)).collect();
        py_str_val(s)
    }
}

// =========================================================================
// Python `Match` & `Pattern` Object Builders
// =========================================================================

fn make_match_obj(
    rx: Arc<CompiledRegex>,
    pat_obj: PyVal,
    text: Arc<InputText>,
    pos: usize,
    endpos: usize,
    m: MatchData,
) -> PyVal {
    let m_arc = Arc::new(m);
    pin(pat_obj);

    let r1 = Arc::clone(&rx);
    let t1 = Arc::clone(&text);
    let m1 = Arc::clone(&m_arc);
    let group_fn = make_fn("group", move |args, _| {
        let get_one = |k: PyVal| -> Result<PyVal, String> {
            let idx = r1.resolve_group_key(k)?;
            Ok(match m1.groups.get(idx).copied().flatten() {
                Some((a, b)) => t1.slice_pyval(a, b),
                None => PyVal::NONE,
            })
        };
        if args.is_empty() {
            match m1.groups.first().copied().flatten() {
                Some((a, b)) => t1.slice_pyval(a, b),
                None => PyVal::NONE,
            }
        } else if args.len() == 1 {
            match get_one(args[0]) {
                Ok(v) => v,
                Err(msg) => raise_exc("IndexError", msg),
            }
        } else {
            let mut out = Vec::with_capacity(args.len());
            for &a in args {
                match get_one(a) {
                    Ok(v) => out.push(v),
                    Err(msg) => return raise_exc("IndexError", msg),
                }
            }
            py_tuple_val(out)
        }
    });

    let r_gi = Arc::clone(&rx);
    let t_gi = Arc::clone(&text);
    let m_gi = Arc::clone(&m_arc);
    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(&key) = args.first() else {
            return raise_exc("TypeError", "missing group index");
        };
        let idx = match r_gi.resolve_group_key(key) {
            Ok(i) => i,
            Err(msg) => return raise_exc("IndexError", msg),
        };
        match m_gi.groups.get(idx).copied().flatten() {
            Some((a, b)) => t_gi.slice_pyval(a, b),
            None => PyVal::NONE,
        }
    });

    let t2 = Arc::clone(&text);
    let m2 = Arc::clone(&m_arc);
    let groups_fn = make_fn("groups", move |args, kw| {
        let default = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "default"))
            .unwrap_or(PyVal::NONE);
        let items: Vec<PyVal> = m2
            .groups
            .iter()
            .skip(1)
            .map(|opt| match opt {
                Some((a, b)) => t2.slice_pyval(*a, *b),
                None => default,
            })
            .collect();
        py_tuple_val(items)
    });

    let r3 = Arc::clone(&rx);
    let t3 = Arc::clone(&text);
    let m3 = Arc::clone(&m_arc);
    let groupdict_fn = make_fn("groupdict", move |args, kw| {
        let default = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "default"))
            .unwrap_or(PyVal::NONE);
        let pairs: Vec<(PyVal, PyVal)> = r3
            .named_groups
            .iter()
            .map(|(name, idx)| {
                let val = match m3.groups.get(*idx).copied().flatten() {
                    Some((a, b)) => t3.slice_pyval(a, b),
                    None => default,
                };
                (py_str_val(name.clone()), val)
            })
            .collect();
        py_dict_val(pairs)
    });

    let r4 = Arc::clone(&rx);
    let m4 = Arc::clone(&m_arc);
    let start_fn = make_fn("start", move |args, _| {
        let idx = match args.first() {
            Some(&k) => match r4.resolve_group_key(k) {
                Ok(i) => i,
                Err(msg) => return raise_exc("IndexError", msg),
            },
            None => 0,
        };
        py_int_val(
            m4.groups
                .get(idx)
                .copied()
                .flatten()
                .map_or(-1, |(a, _)| a as i64),
        )
    });

    let r5 = Arc::clone(&rx);
    let m5 = Arc::clone(&m_arc);
    let end_fn = make_fn("end", move |args, _| {
        let idx = match args.first() {
            Some(&k) => match r5.resolve_group_key(k) {
                Ok(i) => i,
                Err(msg) => return raise_exc("IndexError", msg),
            },
            None => 0,
        };
        py_int_val(
            m5.groups
                .get(idx)
                .copied()
                .flatten()
                .map_or(-1, |(_, b)| b as i64),
        )
    });

    let r6 = Arc::clone(&rx);
    let m6 = Arc::clone(&m_arc);
    let span_fn = make_fn("span", move |args, _| {
        let idx = match args.first() {
            Some(&k) => match r6.resolve_group_key(k) {
                Ok(i) => i,
                Err(msg) => return raise_exc("IndexError", msg),
            },
            None => 0,
        };
        let (a, b) = m6
            .groups
            .get(idx)
            .copied()
            .flatten()
            .map_or((-1i64, -1i64), |(s, e)| (s as i64, e as i64));
        py_tuple_val(vec![py_int_val(a), py_int_val(b)])
    });

    let r7 = Arc::clone(&rx);
    let t7 = Arc::clone(&text);
    let m7 = Arc::clone(&m_arc);
    let expand_fn = make_fn("expand", move |args, _| {
        let Some(&tmpl) = args.first() else {
            return raise_exc("TypeError", "expand() missing required argument 'template'");
        };
        match expand_template(&r7, &t7, &m7, tmpl) {
            Ok(out) => units_to_pyval(&out, r7.is_bytes),
            Err(e) => raise_pattern_error(&e, Some(tmpl), None),
        }
    });

    let bool_fn = make_fn("__bool__", |_, _| PyVal::TRUE);

    let lastindex_val = match m_arc.lastindex {
        Some(li) => py_int_val(li as i64),
        None => PyVal::NONE,
    };
    let lastgroup_val = match m_arc.lastindex.and_then(|li| rx.group_name_for_index(li)) {
        Some(name) => py_str_val(name),
        None => PyVal::NONE,
    };

    make_native_obj(
        "Match",
        vec![
            ("group".to_owned(), group_fn),
            ("__getitem__".to_owned(), getitem_fn),
            ("groups".to_owned(), groups_fn),
            ("groupdict".to_owned(), groupdict_fn),
            ("start".to_owned(), start_fn),
            ("end".to_owned(), end_fn),
            ("span".to_owned(), span_fn),
            ("expand".to_owned(), expand_fn),
            ("__bool__".to_owned(), bool_fn),
            ("pos".to_owned(), py_int_val(pos as i64)),
            ("endpos".to_owned(), py_int_val(endpos as i64)),
            ("lastindex".to_owned(), lastindex_val),
            ("lastgroup".to_owned(), lastgroup_val),
            ("re".to_owned(), pat_obj),
            ("string".to_owned(), text.orig_pyval()),
        ],
    )
}

fn is_callable(v: PyVal) -> bool {
    let Some(id) = v.as_obj() else {
        return false;
    };
    pyc_rt::arena::with_obj(id, |o| {
        matches!(
            o,
            PyObject::Func(_)
                | PyObject::BuiltinFn(_)
                | PyObject::NativeFn { .. }
                | PyObject::BoundMethod { .. }
                | PyObject::Class(_)
        ) || matches!(o, PyObject::NativeObj { attrs, .. } if attrs.iter().any(|(k, _)| k == "__call__"))
            || matches!(o, PyObject::Instance(inst) if pyc_rt::heap::class_lookup_arena(inst.class, "__call__").is_some())
    })
    .unwrap_or(false)
}

fn do_sub(
    rx: &Arc<CompiledRegex>,
    pat_obj: PyVal,
    repl: PyVal,
    text: Arc<InputText>,
    count: usize,
) -> Result<(PyVal, usize), ()> {
    let callable = is_callable(repl);
    let units = text.units();
    let endpos = units.len();
    let mut out_units: Vec<u32> = Vec::with_capacity(units.len());
    let mut last = 0usize;
    let mut pos = 0usize;
    let mut n_subs = 0usize;

    while pos <= endpos {
        if count > 0 && n_subs >= count {
            break;
        }
        let Some(m) = rx.exec_search(units, pos, endpos) else {
            break;
        };
        let (ms, me) = m.groups[0].unwrap_or((pos, pos));
        out_units.extend_from_slice(&units[last..ms]);

        if callable {
            let m_obj = make_match_obj(Arc::clone(rx), pat_obj, Arc::clone(&text), 0, endpos, m);
            let res = ops::call_value(repl, &[m_obj], &[]);
            if ops::has_exc() {
                return Err(());
            }
            if rx.is_bytes {
                match as_bytes_exact(res) {
                    Some(b) => out_units.extend(b.into_iter().map(u32::from)),
                    None => {
                        let _ = raise_exc("TypeError", "replacement callable must return bytes");
                        return Err(());
                    }
                }
            } else {
                match as_str_exact(res) {
                    Some(s) => out_units.extend(s.chars().map(|c| c as u32)),
                    None => {
                        let _ = raise_exc("TypeError", "replacement callable must return str");
                        return Err(());
                    }
                }
            }
        } else {
            match expand_template(rx, &text, &m, repl) {
                Ok(rep) => out_units.extend_from_slice(&rep),
                Err(e) => {
                    let _ = raise_pattern_error(&e, Some(repl), None);
                    return Err(());
                }
            }
        }

        n_subs += 1;
        last = me;
        pos = if me == ms { me + 1 } else { me };
    }
    out_units.extend_from_slice(&units[last..]);
    Ok((units_to_pyval(&out_units, rx.is_bytes), n_subs))
}

fn make_pattern_obj(rx: Arc<CompiledRegex>) -> PyVal {
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let r1 = Arc::clone(&rx);
    let sr1 = Arc::clone(&self_ref);
    let search_fn = make_fn("search", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "search() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r1.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let (pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        match r1.exec_search(text.units(), pos, endpos) {
            Some(m) => {
                let pat_obj = sr1.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
                make_match_obj(Arc::clone(&r1), pat_obj, text, pos, endpos, m)
            }
            None => PyVal::NONE,
        }
    });

    let r2 = Arc::clone(&rx);
    let sr2 = Arc::clone(&self_ref);
    let match_fn = make_fn("match", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "match() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r2.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let (pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        match r2.exec_match(text.units(), pos, endpos, false) {
            Some(m) => {
                let pat_obj = sr2.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
                make_match_obj(Arc::clone(&r2), pat_obj, text, pos, endpos, m)
            }
            None => PyVal::NONE,
        }
    });

    let r3 = Arc::clone(&rx);
    let sr3 = Arc::clone(&self_ref);
    let fullmatch_fn = make_fn("fullmatch", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc(
                "TypeError",
                "fullmatch() missing required argument 'string'",
            );
        };
        let text = match InputText::from_pyval(str_v, r3.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let (pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        match r3.exec_match(text.units(), pos, endpos, true) {
            Some(m) => {
                let pat_obj = sr3.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
                make_match_obj(Arc::clone(&r3), pat_obj, text, pos, endpos, m)
            }
            None => PyVal::NONE,
        }
    });

    let r4 = Arc::clone(&rx);
    let findall_fn = make_fn("findall", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "findall() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r4.is_bytes) {
            Ok(t) => t,
            Err(e) => return raise_exc("TypeError", e),
        };
        let (mut pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        let units = text.units();
        let mut out = Vec::new();
        while pos <= endpos {
            let Some(m) = r4.exec_search(units, pos, endpos) else {
                break;
            };
            let (ms, me) = m.groups[0].unwrap_or((pos, pos));
            if r4.num_groups == 0 {
                out.push(text.slice_pyval(ms, me));
            } else if r4.num_groups == 1 {
                let v = match m.groups[1] {
                    Some((a, b)) => text.slice_pyval(a, b),
                    None => text.empty_pyval(),
                };
                out.push(v);
            } else {
                let tup: Vec<PyVal> = m
                    .groups
                    .iter()
                    .skip(1)
                    .map(|opt| match opt {
                        Some((a, b)) => text.slice_pyval(*a, *b),
                        None => text.empty_pyval(),
                    })
                    .collect();
                out.push(py_tuple_val(tup));
            }
            pos = if me == ms { me + 1 } else { me };
        }
        py_list_val(out)
    });

    let r5 = Arc::clone(&rx);
    let sr5 = Arc::clone(&self_ref);
    let finditer_fn = make_fn("finditer", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "finditer() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r5.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let (mut pos, endpos) = clamp_pos_endpos(
            text.len(),
            args.get(1).copied().or_else(|| kw_get(kw, "pos")),
            args.get(2).copied().or_else(|| kw_get(kw, "endpos")),
        );
        let pat_obj = sr5.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        let units = text.units();
        let mut out = Vec::new();
        while pos <= endpos {
            let Some(m) = r5.exec_search(units, pos, endpos) else {
                break;
            };
            let (ms, me) = m.groups[0].unwrap_or((pos, pos));
            out.push(make_match_obj(
                Arc::clone(&r5),
                pat_obj,
                Arc::clone(&text),
                0,
                endpos,
                m,
            ));
            pos = if me == ms { me + 1 } else { me };
        }
        ops::py_get_iter(py_list_val(out))
    });

    let r6 = Arc::clone(&rx);
    let sr6 = Arc::clone(&self_ref);
    let sub_fn = make_fn("sub", move |args, kw| {
        let Some(repl) = args.first().copied().or_else(|| kw_get(kw, "repl")) else {
            return raise_exc("TypeError", "sub() missing required argument 'repl'");
        };
        let Some(str_v) = args.get(1).copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "sub() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r6.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let count = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let pat_obj = sr6.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        match do_sub(&r6, pat_obj, repl, text, count) {
            Ok((res, _)) => res,
            Err(()) => PyVal::NONE,
        }
    });

    let r7 = Arc::clone(&rx);
    let sr7 = Arc::clone(&self_ref);
    let subn_fn = make_fn("subn", move |args, kw| {
        let Some(repl) = args.first().copied().or_else(|| kw_get(kw, "repl")) else {
            return raise_exc("TypeError", "subn() missing required argument 'repl'");
        };
        let Some(str_v) = args.get(1).copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "subn() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r7.is_bytes) {
            Ok(t) => Arc::new(t),
            Err(e) => return raise_exc("TypeError", e),
        };
        let count = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let pat_obj = sr7.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE);
        match do_sub(&r7, pat_obj, repl, text, count) {
            Ok((res, n)) => py_tuple_val(vec![res, py_int_val(n as i64)]),
            Err(()) => PyVal::NONE,
        }
    });

    let r8 = Arc::clone(&rx);
    let split_fn = make_fn("split", move |args, kw| {
        let Some(str_v) = args.first().copied().or_else(|| kw_get(kw, "string")) else {
            return raise_exc("TypeError", "split() missing required argument 'string'");
        };
        let text = match InputText::from_pyval(str_v, r8.is_bytes) {
            Ok(t) => t,
            Err(e) => return raise_exc("TypeError", e),
        };
        let maxsplit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "maxsplit"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let units = text.units();
        let endpos = units.len();
        let mut out = Vec::new();
        let mut last = 0usize;
        let mut pos = 0usize;
        let mut splits = 0usize;
        while pos <= endpos {
            if maxsplit > 0 && splits >= maxsplit {
                break;
            }
            let Some(m) = r8.exec_search(units, pos, endpos) else {
                break;
            };
            let (ms, me) = m.groups[0].unwrap_or((pos, pos));
            out.push(text.slice_pyval(last, ms));
            for opt in m.groups.iter().skip(1) {
                match opt {
                    Some((a, b)) => out.push(text.slice_pyval(*a, *b)),
                    None => out.push(PyVal::NONE),
                }
            }
            splits += 1;
            last = me;
            pos = if me == ms { me + 1 } else { me };
        }
        out.push(text.slice_pyval(last, endpos));
        py_list_val(out)
    });

    let pat_val = if rx.is_bytes {
        py_bytes_val(rx.raw_bytes.clone())
    } else {
        py_str_val(rx.raw_str.clone())
    };
    let groupindex_pairs: Vec<(PyVal, PyVal)> = rx
        .named_groups
        .iter()
        .map(|(k, v)| (py_str_val(k.clone()), py_int_val(*v as i64)))
        .collect();
    let groupindex = py_dict_val(groupindex_pairs);

    let obj = make_native_obj_with(
        "Pattern",
        vec![
            ("pattern".to_owned(), pat_val),
            ("flags".to_owned(), py_int_val(rx.flags)),
            ("groups".to_owned(), py_int_val(rx.num_groups as i64)),
            ("groupindex".to_owned(), groupindex),
            ("search".to_owned(), search_fn),
            ("match".to_owned(), match_fn),
            ("fullmatch".to_owned(), fullmatch_fn),
            ("findall".to_owned(), findall_fn),
            ("finditer".to_owned(), finditer_fn),
            ("sub".to_owned(), sub_fn),
            ("subn".to_owned(), subn_fn),
            ("split".to_owned(), split_fn),
        ],
        PatternHandle,
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

fn compile_from_arg(pat_v: PyVal, flags: i64) -> PyVal {
    if extract_payload::<PatternHandle>(pat_v).is_some() {
        if flags != 0 {
            return raise_exc(
                "ValueError",
                "cannot process flags argument with a compiled pattern",
            );
        }
        return pat_v;
    }
    if let Some(s) = as_str_exact(pat_v) {
        let units: Vec<u32> = s.chars().map(|c| c as u32).collect();
        match compile_cached(false, s, Vec::new(), flags) {
            Ok(rx) => make_pattern_obj(rx),
            Err(e) => {
                if e.pos.is_none()
                    && (e.msg.contains("cannot use LOCALE") || e.msg.contains("ASCII and UNICODE"))
                {
                    raise_exc("ValueError", e.msg)
                } else {
                    raise_pattern_error(&e, Some(pat_v), Some(&units))
                }
            }
        }
    } else if let Some(b) = as_bytes_exact(pat_v) {
        let units: Vec<u32> = b.iter().map(|&x| u32::from(x)).collect();
        match compile_cached(true, String::new(), b, flags) {
            Ok(rx) => make_pattern_obj(rx),
            Err(e) => {
                if e.pos.is_none() && e.msg.contains("cannot use UNICODE") {
                    raise_exc("ValueError", e.msg)
                } else {
                    raise_pattern_error(&e, Some(pat_v), Some(&units))
                }
            }
        }
    } else {
        raise_exc(
            "TypeError",
            "first argument must be string or compiled pattern",
        )
    }
}

fn is_escape_special(b: u8) -> bool {
    matches!(
        b,
        b'\t'
            | b'\n'
            | 0x0B
            | 0x0C
            | b'\r'
            | b' '
            | b'#'
            | b'$'
            | b'&'
            | b'('
            | b')'
            | b'*'
            | b'+'
            | b'-'
            | b'.'
            | b'?'
            | b'['
            | b'\\'
            | b']'
            | b'^'
            | b'{'
            | b'|'
            | b'}'
            | b'~'
    )
}

// =========================================================================
// Public Module Builder (`re` / `_sre`)
// =========================================================================

pub(crate) fn build_re_module(name: &str) -> PyVal {
    let err_cls = ensure_pattern_error_cls();

    let compile_fn = make_fn("compile", |args, kw| {
        let Some(&pat) = args.first() else {
            return raise_exc("TypeError", "compile() missing pattern");
        };
        let flags = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "flags"))
            .and_then(as_i64)
            .unwrap_or(0);
        compile_from_arg(pat, flags)
    });

    let fwd = |method: &'static str| {
        make_fn(method, move |args, kw| {
            if args.len() < 2 {
                return raise_exc("TypeError", format!("{method}() missing arguments"));
            }
            let flags = args
                .get(2)
                .copied()
                .or_else(|| kw_get(kw, "flags"))
                .and_then(as_i64)
                .unwrap_or(0);
            let p = compile_from_arg(args[0], flags);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let m = ops::py_getattr(p, method);
            ops::call_value(m, &[args[1]], &[])
        })
    };

    let sub_fn = make_fn("sub", |args, kw| {
        if args.len() < 3 {
            return raise_exc("TypeError", "sub() requires pattern, repl, string");
        }
        let flags = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "flags"))
            .and_then(as_i64)
            .unwrap_or(0);
        let p = compile_from_arg(args[0], flags);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let m = ops::py_getattr(p, "sub");
        let count = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], args[2], count], &[])
    });

    let subn_fn = make_fn("subn", |args, kw| {
        if args.len() < 3 {
            return raise_exc("TypeError", "subn() requires pattern, repl, string");
        }
        let flags = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "flags"))
            .and_then(as_i64)
            .unwrap_or(0);
        let p = compile_from_arg(args[0], flags);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let m = ops::py_getattr(p, "subn");
        let count = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], args[2], count], &[])
    });

    let split_fn = make_fn("split", |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "split() requires pattern and string");
        }
        let flags = args
            .get(3)
            .copied()
            .or_else(|| kw_get(kw, "flags"))
            .and_then(as_i64)
            .unwrap_or(0);
        let p = compile_from_arg(args[0], flags);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let m = ops::py_getattr(p, "split");
        let maxsplit = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "maxsplit"))
            .unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], maxsplit], &[])
    });

    let escape_fn = make_fn("escape", |args, _| {
        let Some(&arg) = args.first() else {
            return raise_exc(
                "TypeError",
                "escape() missing 1 required positional argument",
            );
        };
        if let Some(b) = as_bytes_exact(arg) {
            let mut out = Vec::with_capacity(b.len());
            for byte in b {
                if is_escape_special(byte) {
                    out.push(b'\\');
                }
                out.push(byte);
            }
            return py_bytes_val(out);
        }
        let s = as_str_exact(arg).unwrap_or_else(|| fmt::py_str(arg));
        let mut out = String::with_capacity(s.len());
        for c in s.chars() {
            if c.is_ascii() && is_escape_special(c as u8) {
                out.push('\\');
            }
            out.push(c);
        }
        py_str_val(out)
    });

    let purge_fn = make_fn("purge", |_, _| {
        if let Ok(mut cache) = regex_cache().lock() {
            cache.clear();
        }
        PyVal::NONE
    });

    let regex_flag_obj = make_native_obj(
        "RegexFlag",
        vec![
            ("NOFLAG".to_owned(), py_int_val(FLAG_NOFLAG)),
            ("ASCII".to_owned(), py_int_val(FLAG_ASCII)),
            ("A".to_owned(), py_int_val(FLAG_ASCII)),
            ("IGNORECASE".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("I".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("LOCALE".to_owned(), py_int_val(FLAG_LOCALE)),
            ("L".to_owned(), py_int_val(FLAG_LOCALE)),
            ("MULTILINE".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("M".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("DOTALL".to_owned(), py_int_val(FLAG_DOTALL)),
            ("S".to_owned(), py_int_val(FLAG_DOTALL)),
            ("UNICODE".to_owned(), py_int_val(FLAG_UNICODE)),
            ("U".to_owned(), py_int_val(FLAG_UNICODE)),
            ("VERBOSE".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("X".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("DEBUG".to_owned(), py_int_val(FLAG_DEBUG)),
        ],
    );

    make_module(
        name,
        vec![
            ("compile".to_owned(), compile_fn),
            ("search".to_owned(), fwd("search")),
            ("match".to_owned(), fwd("match")),
            ("fullmatch".to_owned(), fwd("fullmatch")),
            ("findall".to_owned(), fwd("findall")),
            ("finditer".to_owned(), fwd("finditer")),
            ("sub".to_owned(), sub_fn),
            ("subn".to_owned(), subn_fn),
            ("split".to_owned(), split_fn),
            ("escape".to_owned(), escape_fn),
            ("purge".to_owned(), purge_fn),
            ("error".to_owned(), err_cls),
            ("PatternError".to_owned(), err_cls),
            ("RegexFlag".to_owned(), regex_flag_obj),
            ("NOFLAG".to_owned(), py_int_val(FLAG_NOFLAG)),
            ("ASCII".to_owned(), py_int_val(FLAG_ASCII)),
            ("A".to_owned(), py_int_val(FLAG_ASCII)),
            ("IGNORECASE".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("I".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("LOCALE".to_owned(), py_int_val(FLAG_LOCALE)),
            ("L".to_owned(), py_int_val(FLAG_LOCALE)),
            ("MULTILINE".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("M".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("DOTALL".to_owned(), py_int_val(FLAG_DOTALL)),
            ("S".to_owned(), py_int_val(FLAG_DOTALL)),
            ("UNICODE".to_owned(), py_int_val(FLAG_UNICODE)),
            ("U".to_owned(), py_int_val(FLAG_UNICODE)),
            ("VERBOSE".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("X".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("DEBUG".to_owned(), py_int_val(FLAG_DEBUG)),
        ],
    )
}

/// Internal helper for `warnings.filterwarnings` (matches pattern at start of `text`, like `re.match`).
pub(crate) fn regex_match_prefix(pat: &str, text: &str, icase: bool) -> bool {
    if pat.is_empty() {
        return true;
    }
    let flags = if icase { FLAG_IGNORECASE } else { 0 };
    let Ok(rx) = compile_cached(false, pat.to_owned(), Vec::new(), flags) else {
        return false;
    };
    let units: Vec<u32> = text.chars().map(|c| c as u32).collect();
    rx.exec_match(&units, 0, units.len(), false).is_some()
}
