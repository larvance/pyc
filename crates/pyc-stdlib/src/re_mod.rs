//! `re` / `_sre` — pure-safe Python-compatible backtracking NFA regex engine.

use std::sync::Arc;

use pyc_rt::fmt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_i64, kw_get, make_fn, make_module, make_native_obj, py_dict_val, py_int_val, py_list_val,
    py_str_val, py_tuple_val, raise_exc,
};

const FLAG_IGNORECASE: i64 = 2;
const FLAG_MULTILINE: i64 = 8;
const FLAG_DOTALL: i64 = 16;
const FLAG_VERBOSE: i64 = 64;

#[derive(Clone, Debug)]
enum ClassItem {
    Char(char),
    Range(char, char),
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
}

#[derive(Clone, Debug)]
enum Node {
    Lit(char),
    Dot,
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
    StartAnchor,
    EndAnchor,
    WordBoundary(bool),
    Class {
        negated: bool,
        items: Vec<ClassItem>,
    },
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Group {
        index: Option<usize>,
        inner: Box<Node>,
    },
    Repeat {
        inner: Box<Node>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
    },
    BackRef(usize),
    LookAhead {
        positive: bool,
        inner: Box<Node>,
    },
}

#[derive(Clone, Debug)]
struct CompiledRegex {
    pattern: String,
    flags: i64,
    ast: Node,
    num_groups: usize,
    named_groups: Vec<(String, usize)>,
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    flags: i64,
    num_groups: usize,
    named_groups: Vec<(String, usize)>,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> Parser<'a> {
    fn new(pat: &'a str, flags: i64) -> Self {
        Self {
            chars: pat.chars().collect(),
            pos: 0,
            flags,
            num_groups: 0,
            named_groups: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn skip_verbose(&mut self) {
        if (self.flags & FLAG_VERBOSE) == 0 {
            return;
        }
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.pos += 1;
            } else if c == '#' {
                while let Some(ch) = self.bump() {
                    if ch == '\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn parse_alt(&mut self) -> Result<Node, String> {
        let mut branches = vec![self.parse_seq()?];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_seq()?);
        }
        if branches.len() == 1 {
            Ok(branches.remove(0))
        } else {
            Ok(Node::Alt(branches))
        }
    }

    fn parse_seq(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        loop {
            self.skip_verbose();
            match self.peek() {
                None | Some('|') | Some(')') => break,
                _ => {
                    let atom = self.parse_atom()?;
                    let quantified = self.parse_quantifier(atom)?;
                    items.push(quantified);
                }
            }
        }
        if items.len() == 1 {
            Ok(items.remove(0))
        } else {
            Ok(Node::Seq(items))
        }
    }

    fn parse_atom(&mut self) -> Result<Node, String> {
        let Some(c) = self.bump() else {
            return Err("unexpected end of pattern".to_owned());
        };
        match c {
            '.' => Ok(Node::Dot),
            '^' => Ok(Node::StartAnchor),
            '$' => Ok(Node::EndAnchor),
            '[' => self.parse_class(),
            '(' => self.parse_group(),
            '\\' => self.parse_escape(),
            '*' | '+' | '?' => Err(format!("nothing to repeat: '{c}'")),
            _ => Ok(Node::Lit(c)),
        }
    }

    fn parse_escape(&mut self) -> Result<Node, String> {
        let Some(c) = self.bump() else {
            return Err("bad escape (end of pattern)".to_owned());
        };
        match c {
            'd' => Ok(Node::Digit),
            'D' => Ok(Node::NotDigit),
            'w' => Ok(Node::Word),
            'W' => Ok(Node::NotWord),
            's' => Ok(Node::Space),
            'S' => Ok(Node::NotSpace),
            'b' => Ok(Node::WordBoundary(true)),
            'B' => Ok(Node::WordBoundary(false)),
            'A' => Ok(Node::StartAnchor),
            'Z' => Ok(Node::EndAnchor),
            'n' => Ok(Node::Lit('\n')),
            'r' => Ok(Node::Lit('\r')),
            't' => Ok(Node::Lit('\t')),
            '1'..='9' => Ok(Node::BackRef((c as u8 - b'0') as usize)),
            other => Ok(Node::Lit(other)),
        }
    }

    fn parse_class(&mut self) -> Result<Node, String> {
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut items = Vec::new();
        let mut first = true;
        while let Some(c) = self.bump() {
            if c == ']' && !first {
                return Ok(Node::Class { negated, items });
            }
            first = false;
            let item = if c == '\\' {
                match self.bump() {
                    Some('d') => ClassItem::Digit,
                    Some('D') => ClassItem::NotDigit,
                    Some('w') => ClassItem::Word,
                    Some('W') => ClassItem::NotWord,
                    Some('s') => ClassItem::Space,
                    Some('S') => ClassItem::NotSpace,
                    Some('n') => ClassItem::Char('\n'),
                    Some('r') => ClassItem::Char('\r'),
                    Some('t') => ClassItem::Char('\t'),
                    Some(x) => ClassItem::Char(x),
                    None => return Err("unterminated character set".to_owned()),
                }
            } else {
                ClassItem::Char(c)
            };
            if let ClassItem::Char(start_c) = item
                && self.peek() == Some('-')
                && self.chars.get(self.pos + 1).is_some_and(|&nc| nc != ']')
            {
                self.pos += 1; // consume '-'
                let end_c = match self.bump() {
                    Some('\\') => match self.bump() {
                        Some('n') => '\n',
                        Some('r') => '\r',
                        Some('t') => '\t',
                        Some(x) => x,
                        None => return Err("unterminated character set".to_owned()),
                    },
                    Some(x) => x,
                    None => return Err("unterminated character set".to_owned()),
                };
                items.push(ClassItem::Range(start_c, end_c));
            } else {
                items.push(item);
            }
        }
        Err("unterminated character set".to_owned())
    }

    fn parse_group(&mut self) -> Result<Node, String> {
        if self.peek() == Some('?') {
            self.pos += 1;
            match self.peek() {
                Some(':') => {
                    self.pos += 1;
                    let inner = self.parse_alt()?;
                    if self.bump() != Some(')') {
                        return Err("missing )".to_owned());
                    }
                    return Ok(Node::Group {
                        index: None,
                        inner: Box::new(inner),
                    });
                }
                Some('=') | Some('!') => {
                    let positive = self.bump() == Some('=');
                    let inner = self.parse_alt()?;
                    if self.bump() != Some(')') {
                        return Err("missing )".to_owned());
                    }
                    return Ok(Node::LookAhead {
                        positive,
                        inner: Box::new(inner),
                    });
                }
                Some('P') => {
                    self.pos += 1;
                    if self.bump() != Some('<') {
                        return Err("expected < in named group".to_owned());
                    }
                    let mut gname = String::new();
                    while let Some(c) = self.bump() {
                        if c == '>' {
                            break;
                        }
                        gname.push(c);
                    }
                    self.num_groups += 1;
                    let idx = self.num_groups;
                    self.named_groups.push((gname, idx));
                    let inner = self.parse_alt()?;
                    if self.bump() != Some(')') {
                        return Err("missing )".to_owned());
                    }
                    return Ok(Node::Group {
                        index: Some(idx),
                        inner: Box::new(inner),
                    });
                }
                Some('i' | 'm' | 's' | 'x') => {
                    while let Some(fc) = self.peek() {
                        match fc {
                            'i' => self.flags |= FLAG_IGNORECASE,
                            'm' => self.flags |= FLAG_MULTILINE,
                            's' => self.flags |= FLAG_DOTALL,
                            'x' => self.flags |= FLAG_VERBOSE,
                            ')' => {
                                self.pos += 1;
                                return Ok(Node::Seq(Vec::new()));
                            }
                            ':' => {
                                self.pos += 1;
                                let inner = self.parse_alt()?;
                                if self.bump() != Some(')') {
                                    return Err("missing )".to_owned());
                                }
                                return Ok(Node::Group {
                                    index: None,
                                    inner: Box::new(inner),
                                });
                            }
                            _ => break,
                        }
                        self.pos += 1;
                    }
                }
                _ => return Err("unknown extension ?".to_owned()),
            }
        }
        self.num_groups += 1;
        let idx = self.num_groups;
        let inner = self.parse_alt()?;
        if self.bump() != Some(')') {
            return Err("missing )".to_owned());
        }
        Ok(Node::Group {
            index: Some(idx),
            inner: Box::new(inner),
        })
    }

    fn parse_quantifier(&mut self, atom: Node) -> Result<Node, String> {
        let (min, max) = match self.peek() {
            Some('*') => {
                self.pos += 1;
                (0, None)
            }
            Some('+') => {
                self.pos += 1;
                (1, None)
            }
            Some('?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some('{') => {
                let save = self.pos;
                self.pos += 1;
                let mut n1 = String::new();
                while let Some(c) = self.peek()
                    && c.is_ascii_digit()
                {
                    n1.push(c);
                    self.pos += 1;
                }
                if let Ok(min_v) = n1.parse::<usize>() {
                    if self.peek() == Some('}') {
                        self.pos += 1;
                        (min_v, Some(min_v))
                    } else if self.peek() == Some(',') {
                        self.pos += 1;
                        let mut n2 = String::new();
                        while let Some(c) = self.peek()
                            && c.is_ascii_digit()
                        {
                            n2.push(c);
                            self.pos += 1;
                        }
                        if self.peek() == Some('}') {
                            self.pos += 1;
                            let max_v = if n2.is_empty() {
                                None
                            } else {
                                n2.parse::<usize>().ok()
                            };
                            (min_v, max_v)
                        } else {
                            self.pos = save;
                            return Ok(atom);
                        }
                    } else {
                        self.pos = save;
                        return Ok(atom);
                    }
                } else {
                    self.pos = save;
                    return Ok(atom);
                }
            }
            _ => return Ok(atom),
        };
        let greedy = if self.peek() == Some('?') {
            self.pos += 1;
            false
        } else {
            true
        };
        Ok(Node::Repeat {
            inner: Box::new(atom),
            min,
            max,
            greedy,
        })
    }
}

fn compile_regex(pat: &str, flags: i64) -> Result<CompiledRegex, String> {
    let mut p = Parser::new(pat, flags);
    let ast = p.parse_alt()?;
    if p.pos < p.chars.len() {
        return Err("unbalanced parenthesis".to_owned());
    }
    Ok(CompiledRegex {
        pattern: pat.to_owned(),
        flags: p.flags,
        ast,
        num_groups: p.num_groups,
        named_groups: p.named_groups,
    })
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn char_eq(a: char, b: char, icase: bool) -> bool {
    if icase {
        a.to_lowercase().eq(b.to_lowercase())
    } else {
        a == b
    }
}

#[derive(Clone)]
struct MatchRes {
    end: usize,
    groups: Vec<Option<(usize, usize)>>,
}

type RegexCont<'a> = &'a dyn Fn(usize, &[Option<(usize, usize)>]) -> Option<MatchRes>;

fn eval_node(
    node: &Node,
    chars: &[char],
    pos: usize,
    flags: i64,
    groups: &[Option<(usize, usize)>],
    cont: RegexCont<'_>,
) -> Option<MatchRes> {
    let icase = (flags & FLAG_IGNORECASE) != 0;
    let dotall = (flags & FLAG_DOTALL) != 0;
    let multiline = (flags & FLAG_MULTILINE) != 0;

    match node {
        Node::Lit(expected) => {
            if chars
                .get(pos)
                .is_some_and(|&c| char_eq(c, *expected, icase))
            {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::Dot => {
            if chars.get(pos).is_some_and(|&c| dotall || c != '\n') {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::Digit => {
            if chars.get(pos).is_some_and(|c| c.is_ascii_digit()) {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::NotDigit => {
            if chars.get(pos).is_some_and(|c| !c.is_ascii_digit()) {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::Word => {
            if chars.get(pos).is_some_and(|&c| is_word_char(c)) {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::NotWord => {
            if chars.get(pos).is_some_and(|&c| !is_word_char(c)) {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::Space => {
            if chars.get(pos).is_some_and(|c| c.is_whitespace()) {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::NotSpace => {
            if chars.get(pos).is_some_and(|c| !c.is_whitespace()) {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::StartAnchor => {
            let ok = pos == 0 || (multiline && pos > 0 && chars[pos - 1] == '\n');
            if ok { cont(pos, groups) } else { None }
        }
        Node::EndAnchor => {
            let ok = pos == chars.len() || (multiline && chars.get(pos) == Some(&'\n'));
            if ok { cont(pos, groups) } else { None }
        }
        Node::WordBoundary(want_boundary) => {
            let left_w = pos > 0 && is_word_char(chars[pos - 1]);
            let right_w = pos < chars.len() && is_word_char(chars[pos]);
            let is_b = left_w != right_w;
            if is_b == *want_boundary {
                cont(pos, groups)
            } else {
                None
            }
        }
        Node::Class { negated, items } => {
            let &ch = chars.get(pos)?;
            let matched = items.iter().any(|it| match it {
                ClassItem::Char(x) => char_eq(ch, *x, icase),
                ClassItem::Range(lo, hi) => {
                    if icase {
                        let cl = ch.to_ascii_lowercase();
                        cl >= lo.to_ascii_lowercase() && cl <= hi.to_ascii_lowercase()
                    } else {
                        ch >= *lo && ch <= *hi
                    }
                }
                ClassItem::Digit => ch.is_ascii_digit(),
                ClassItem::NotDigit => !ch.is_ascii_digit(),
                ClassItem::Word => is_word_char(ch),
                ClassItem::NotWord => !is_word_char(ch),
                ClassItem::Space => ch.is_whitespace(),
                ClassItem::NotSpace => !ch.is_whitespace(),
            });
            if matched != *negated {
                cont(pos + 1, groups)
            } else {
                None
            }
        }
        Node::Seq(nodes) => eval_seq(nodes, chars, pos, flags, groups, cont),
        Node::Alt(branches) => {
            for b in branches {
                if let Some(m) = eval_node(b, chars, pos, flags, groups, cont) {
                    return Some(m);
                }
            }
            None
        }
        Node::Group { index, inner } => {
            let start = pos;
            eval_node(inner, chars, pos, flags, groups, &|end_p, gs| {
                if let Some(idx) = index {
                    let mut updated = gs.to_vec();
                    if *idx < updated.len() {
                        updated[*idx] = Some((start, end_p));
                    }
                    cont(end_p, &updated)
                } else {
                    cont(end_p, gs)
                }
            })
        }
        Node::Repeat {
            inner,
            min,
            max,
            greedy,
        } => eval_repeat(
            inner, *min, *max, *greedy, 0, chars, pos, flags, groups, cont,
        ),
        Node::BackRef(idx) => {
            let Some(Some((s, e))) = groups.get(*idx).copied() else {
                return None;
            };
            let ref_slice = &chars[s..e];
            if pos + ref_slice.len() > chars.len() {
                return None;
            }
            for (a, b) in chars[pos..pos + ref_slice.len()].iter().zip(ref_slice) {
                if !char_eq(*a, *b, icase) {
                    return None;
                }
            }
            cont(pos + ref_slice.len(), groups)
        }
        Node::LookAhead { positive, inner } => {
            let ok = eval_node(inner, chars, pos, flags, groups, &|p, gs| {
                Some(MatchRes {
                    end: p,
                    groups: gs.to_vec(),
                })
            })
            .is_some();
            if ok == *positive {
                cont(pos, groups)
            } else {
                None
            }
        }
    }
}

fn eval_seq(
    nodes: &[Node],
    chars: &[char],
    pos: usize,
    flags: i64,
    groups: &[Option<(usize, usize)>],
    cont: RegexCont<'_>,
) -> Option<MatchRes> {
    if let Some((first, rest)) = nodes.split_first() {
        eval_node(first, chars, pos, flags, groups, &|np, gs| {
            eval_seq(rest, chars, np, flags, gs, cont)
        })
    } else {
        cont(pos, groups)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_repeat(
    inner: &Node,
    min: usize,
    max: Option<usize>,
    greedy: bool,
    count: usize,
    chars: &[char],
    pos: usize,
    flags: i64,
    groups: &[Option<(usize, usize)>],
    cont: RegexCont<'_>,
) -> Option<MatchRes> {
    if count < min {
        return eval_node(inner, chars, pos, flags, groups, &|np, gs| {
            eval_repeat(
                inner,
                min,
                max,
                greedy,
                count + 1,
                chars,
                np,
                flags,
                gs,
                cont,
            )
        });
    }
    let can_more = max.is_none_or(|m| count < m);
    if !can_more {
        return cont(pos, groups);
    }
    if greedy {
        if let Some(m) = eval_node(inner, chars, pos, flags, groups, &|np, gs| {
            if np == pos && count >= min {
                // Prevent zero-width infinite loop!
                cont(np, gs)
            } else {
                eval_repeat(
                    inner,
                    min,
                    max,
                    greedy,
                    count + 1,
                    chars,
                    np,
                    flags,
                    gs,
                    cont,
                )
            }
        }) {
            return Some(m);
        }
        cont(pos, groups)
    } else {
        if let Some(m) = cont(pos, groups) {
            return Some(m);
        }
        eval_node(inner, chars, pos, flags, groups, &|np, gs| {
            if np == pos {
                None
            } else {
                eval_repeat(
                    inner,
                    min,
                    max,
                    greedy,
                    count + 1,
                    chars,
                    np,
                    flags,
                    gs,
                    cont,
                )
            }
        })
    }
}

fn match_at(rx: &CompiledRegex, chars: &[char], start: usize, full: bool) -> Option<MatchRes> {
    let mut groups = vec![None; rx.num_groups + 1];
    eval_node(&rx.ast, chars, start, rx.flags, &groups, &|end_p, gs| {
        if full && end_p != chars.len() {
            return None;
        }
        let mut g2 = gs.to_vec();
        g2[0] = Some((start, end_p));
        Some(MatchRes {
            end: end_p,
            groups: g2,
        })
    })
    .map(|mut m| {
        if m.groups.is_empty() {
            groups[0] = Some((start, m.end));
            m.groups = groups;
        }
        m
    })
}

fn search_from(rx: &CompiledRegex, chars: &[char], from: usize) -> Option<MatchRes> {
    for start in from..=chars.len() {
        if let Some(m) = match_at(rx, chars, start, false) {
            return Some(m);
        }
    }
    None
}

fn make_match_obj(rx: Arc<CompiledRegex>, text: String, m: MatchRes) -> PyVal {
    let chars: Arc<Vec<char>> = Arc::new(text.chars().collect());
    let groups_arc = Arc::new(m.groups);

    let resolve_idx = |rx: &CompiledRegex, arg: PyVal| -> Option<usize> {
        if let Some(i) = as_i64(arg) {
            if i >= 0 && (i as usize) <= rx.num_groups {
                return Some(i as usize);
            }
            return None;
        }
        let name = fmt::py_str(arg);
        rx.named_groups
            .iter()
            .find(|(n, _)| n == &name)
            .map(|(_, idx)| *idx)
    };

    let ch1 = Arc::clone(&chars);
    let gr1 = Arc::clone(&groups_arc);
    let rx1 = Arc::clone(&rx);
    let group_fn = make_fn("group", move |args, _| {
        let get_one = |arg: PyVal| -> Result<PyVal, String> {
            let Some(idx) = resolve_idx(&rx1, arg) else {
                return Err("no such group".to_owned());
            };
            match gr1.get(idx).copied().flatten() {
                Some((s, e)) => Ok(py_str_val(ch1[s..e].iter().collect::<String>())),
                None => Ok(PyVal::NONE),
            }
        };
        if args.is_empty() {
            match get_one(py_int_val(0)) {
                Ok(v) => v,
                Err(msg) => raise_exc("IndexError", msg),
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

    let ch2 = Arc::clone(&chars);
    let gr2 = Arc::clone(&groups_arc);
    let groups_fn = make_fn("groups", move |args, _| {
        let default = args.first().copied().unwrap_or(PyVal::NONE);
        let vals: Vec<PyVal> = gr2
            .iter()
            .skip(1)
            .map(|opt| match opt {
                Some((s, e)) => py_str_val(ch2[*s..*e].iter().collect::<String>()),
                None => default,
            })
            .collect();
        py_tuple_val(vals)
    });

    let ch3 = Arc::clone(&chars);
    let gr3 = Arc::clone(&groups_arc);
    let rx3 = Arc::clone(&rx);
    let groupdict_fn = make_fn("groupdict", move |args, _| {
        let default = args.first().copied().unwrap_or(PyVal::NONE);
        let pairs: Vec<(PyVal, PyVal)> = rx3
            .named_groups
            .iter()
            .map(|(gname, idx)| {
                let v = match gr3.get(*idx).copied().flatten() {
                    Some((s, e)) => py_str_val(ch3[s..e].iter().collect::<String>()),
                    None => default,
                };
                (py_str_val(gname.clone()), v)
            })
            .collect();
        py_dict_val(pairs)
    });

    let gr4 = Arc::clone(&groups_arc);
    let rx4 = Arc::clone(&rx);
    let start_fn = make_fn("start", move |args, _| {
        let arg = args.first().copied().unwrap_or_else(|| py_int_val(0));
        let Some(idx) = resolve_idx(&rx4, arg) else {
            return raise_exc("IndexError", "no such group");
        };
        py_int_val(
            gr4.get(idx)
                .copied()
                .flatten()
                .map_or(-1, |(s, _)| s as i64),
        )
    });

    let gr5 = Arc::clone(&groups_arc);
    let rx5 = Arc::clone(&rx);
    let end_fn = make_fn("end", move |args, _| {
        let arg = args.first().copied().unwrap_or_else(|| py_int_val(0));
        let Some(idx) = resolve_idx(&rx5, arg) else {
            return raise_exc("IndexError", "no such group");
        };
        py_int_val(
            gr5.get(idx)
                .copied()
                .flatten()
                .map_or(-1, |(_, e)| e as i64),
        )
    });

    let gr6 = Arc::clone(&groups_arc);
    let rx6 = Arc::clone(&rx);
    let span_fn = make_fn("span", move |args, _| {
        let arg = args.first().copied().unwrap_or_else(|| py_int_val(0));
        let Some(idx) = resolve_idx(&rx6, arg) else {
            return raise_exc("IndexError", "no such group");
        };
        let (s, e) = gr6
            .get(idx)
            .copied()
            .flatten()
            .map_or((-1, -1), |(a, b)| (a as i64, b as i64));
        py_tuple_val(vec![py_int_val(s), py_int_val(e)])
    });

    let (s0, e0) = groups_arc.first().copied().flatten().unwrap_or((0, 0));
    let matched_s: String = chars[s0..e0].iter().collect();
    let repr_fn = make_fn("__repr__", move |_, _| {
        py_str_val(format!(
            "<re.Match object; span=({s0}, {e0}), match='{matched_s}'>"
        ))
    });

    make_native_obj(
        "Match",
        vec![
            ("group".to_owned(), group_fn),
            ("groups".to_owned(), groups_fn),
            ("groupdict".to_owned(), groupdict_fn),
            ("start".to_owned(), start_fn),
            ("end".to_owned(), end_fn),
            ("span".to_owned(), span_fn),
            ("string".to_owned(), py_str_val(text)),
            ("__getitem__".to_owned(), group_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
    )
}

fn expand_repl(repl: &str, chars: &[char], groups: &[Option<(usize, usize)>]) -> String {
    let mut out = String::new();
    let rchars: Vec<char> = repl.chars().collect();
    let mut i = 0;
    while i < rchars.len() {
        if rchars[i] == '\\' && i + 1 < rchars.len() {
            let nxt = rchars[i + 1];
            if nxt.is_ascii_digit() {
                let idx = (nxt as u8 - b'0') as usize;
                if let Some(Some((s, e))) = groups.get(idx).copied() {
                    out.extend(&chars[s..e]);
                }
                i += 2;
                continue;
            }
            if nxt == 'n' {
                out.push('\n');
                i += 2;
                continue;
            }
            if nxt == 't' {
                out.push('\t');
                i += 2;
                continue;
            }
            if nxt == '\\' {
                out.push('\\');
                i += 2;
                continue;
            }
        }
        out.push(rchars[i]);
        i += 1;
    }
    out
}

fn do_sub(rx: &Arc<CompiledRegex>, repl: PyVal, text: &str, count: usize) -> (String, usize) {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut pos = 0usize;
    let mut num_subs = 0usize;
    let is_callable = pyc_rt::heap::with_rt(|_rt| {
        repl.as_obj().is_some_and(|id| {
            pyc_rt::arena::with_obj(id, |o| {
                matches!(
                    o,
                    pyc_rt::heap::PyObject::Func(_)
                        | pyc_rt::heap::PyObject::NativeFn { .. }
                        | pyc_rt::heap::PyObject::BuiltinFn(_)
                )
            })
            .unwrap_or(false)
        })
    });
    let repl_str = if is_callable {
        String::new()
    } else {
        fmt::py_str(repl)
    };

    while pos <= chars.len() {
        if count > 0 && num_subs >= count {
            break;
        }
        let Some(m) = search_from(rx, &chars, pos) else {
            break;
        };
        let (ms, me) = m.groups[0].unwrap_or((pos, pos));
        out.extend(&chars[pos..ms]);
        if is_callable {
            let mobj = make_match_obj(Arc::clone(rx), text.to_owned(), m);
            let rv = ops::call_value(repl, &[mobj], &[]);
            if ops::has_exc() {
                return (out, num_subs);
            }
            out.push_str(&fmt::py_str(rv));
        } else {
            out.push_str(&expand_repl(&repl_str, &chars, &m.groups));
        }
        num_subs += 1;
        if me == pos {
            if pos < chars.len() {
                out.push(chars[pos]);
            }
            pos += 1;
        } else {
            pos = me;
        }
    }
    if pos < chars.len() {
        out.extend(&chars[pos..]);
    }
    (out, num_subs)
}

fn make_pattern_obj(rx: Arc<CompiledRegex>) -> PyVal {
    let r1 = Arc::clone(&rx);
    let search_fn = make_fn("search", move |args, _| {
        let text = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let chars: Vec<char> = text.chars().collect();
        match search_from(&r1, &chars, 0) {
            Some(m) => make_match_obj(Arc::clone(&r1), text, m),
            None => PyVal::NONE,
        }
    });
    let r2 = Arc::clone(&rx);
    let match_fn = make_fn("match", move |args, _| {
        let text = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let chars: Vec<char> = text.chars().collect();
        match match_at(&r2, &chars, 0, false) {
            Some(m) => make_match_obj(Arc::clone(&r2), text, m),
            None => PyVal::NONE,
        }
    });
    let r3 = Arc::clone(&rx);
    let fullmatch_fn = make_fn("fullmatch", move |args, _| {
        let text = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let chars: Vec<char> = text.chars().collect();
        match match_at(&r3, &chars, 0, true) {
            Some(m) => make_match_obj(Arc::clone(&r3), text, m),
            None => PyVal::NONE,
        }
    });
    let r4 = Arc::clone(&rx);
    let findall_fn = make_fn("findall", move |args, _| {
        let text = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos <= chars.len() {
            let Some(m) = search_from(&r4, &chars, pos) else {
                break;
            };
            let (ms, me) = m.groups[0].unwrap_or((pos, pos));
            if r4.num_groups == 0 {
                out.push(py_str_val(chars[ms..me].iter().collect::<String>()));
            } else if r4.num_groups == 1 {
                let s = m.groups[1]
                    .map(|(a, b)| chars[a..b].iter().collect::<String>())
                    .unwrap_or_default();
                out.push(py_str_val(s));
            } else {
                let tup: Vec<PyVal> = m
                    .groups
                    .iter()
                    .skip(1)
                    .map(|opt| {
                        let s = opt
                            .map(|(a, b)| chars[a..b].iter().collect::<String>())
                            .unwrap_or_default();
                        py_str_val(s)
                    })
                    .collect();
                out.push(py_tuple_val(tup));
            }
            pos = if me == pos { pos + 1 } else { me };
        }
        py_list_val(out)
    });
    let r5 = Arc::clone(&rx);
    let finditer_fn = make_fn("finditer", move |args, _| {
        let text = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos <= chars.len() {
            let Some(m) = search_from(&r5, &chars, pos) else {
                break;
            };
            let (_, me) = m.groups[0].unwrap_or((pos, pos));
            out.push(make_match_obj(Arc::clone(&r5), text.clone(), m));
            pos = if me == pos { pos + 1 } else { me };
        }
        ops::py_get_iter(py_list_val(out))
    });
    let r6 = Arc::clone(&rx);
    let sub_fn = make_fn("sub", move |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "sub() requires repl and string");
        }
        let text = fmt::py_str(args[1]);
        let count = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let (res, _) = do_sub(&r6, args[0], &text, count);
        py_str_val(res)
    });
    let r7 = Arc::clone(&rx);
    let subn_fn = make_fn("subn", move |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "subn() requires repl and string");
        }
        let text = fmt::py_str(args[1]);
        let count = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "count"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let (res, n) = do_sub(&r7, args[0], &text, count);
        py_tuple_val(vec![py_str_val(res), py_int_val(n as i64)])
    });
    let r8 = Arc::clone(&rx);
    let split_fn = make_fn("split", move |args, kw| {
        let text = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let maxsplit = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "maxsplit"))
            .and_then(as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut last = 0usize;
        let mut pos = 0usize;
        let mut splits = 0usize;
        while pos <= chars.len() {
            if maxsplit > 0 && splits >= maxsplit {
                break;
            }
            let Some(m) = search_from(&r8, &chars, pos) else {
                break;
            };
            let (ms, me) = m.groups[0].unwrap_or((pos, pos));
            out.push(py_str_val(chars[last..ms].iter().collect::<String>()));
            for opt in m.groups.iter().skip(1) {
                match opt {
                    Some((a, b)) => out.push(py_str_val(chars[*a..*b].iter().collect::<String>())),
                    None => out.push(PyVal::NONE),
                }
            }
            splits += 1;
            last = me;
            pos = if me == pos { pos + 1 } else { me };
        }
        out.push(py_str_val(chars[last..].iter().collect::<String>()));
        py_list_val(out)
    });

    make_native_obj(
        "Pattern",
        vec![
            ("pattern".to_owned(), py_str_val(rx.pattern.clone())),
            ("flags".to_owned(), py_int_val(rx.flags)),
            ("groups".to_owned(), py_int_val(rx.num_groups as i64)),
            ("search".to_owned(), search_fn),
            ("match".to_owned(), match_fn),
            ("fullmatch".to_owned(), fullmatch_fn),
            ("findall".to_owned(), findall_fn),
            ("finditer".to_owned(), finditer_fn),
            ("sub".to_owned(), sub_fn),
            ("subn".to_owned(), subn_fn),
            ("split".to_owned(), split_fn),
        ],
    )
}

fn compile_from_arg(pat_v: PyVal, flags: i64) -> Result<PyVal, String> {
    let pat = fmt::py_str(pat_v);
    let rx = compile_regex(&pat, flags)?;
    Ok(make_pattern_obj(Arc::new(rx)))
}

pub(crate) fn build_re_module(name: &str) -> PyVal {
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
        match compile_from_arg(pat, flags) {
            Ok(p) => p,
            Err(msg) => raise_exc("ValueError", msg),
        }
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
            let p = match compile_from_arg(args[0], flags) {
                Ok(p) => p,
                Err(msg) => return raise_exc("ValueError", msg),
            };
            let m = ops::py_getattr(p, method);
            ops::call_value(m, &[args[1]], kw)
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
        let p = match compile_from_arg(args[0], flags) {
            Ok(p) => p,
            Err(msg) => return raise_exc("ValueError", msg),
        };
        let m = ops::py_getattr(p, "sub");
        let count = args.get(3).copied().unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], args[2], count], kw)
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
        let p = match compile_from_arg(args[0], flags) {
            Ok(p) => p,
            Err(msg) => return raise_exc("ValueError", msg),
        };
        let m = ops::py_getattr(p, "subn");
        let count = args.get(3).copied().unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], args[2], count], kw)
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
        let p = match compile_from_arg(args[0], flags) {
            Ok(p) => p,
            Err(msg) => return raise_exc("ValueError", msg),
        };
        let m = ops::py_getattr(p, "split");
        let maxsplit = args.get(2).copied().unwrap_or_else(|| py_int_val(0));
        ops::call_value(m, &[args[1], maxsplit], kw)
    });

    let escape_fn = make_fn("escape", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let mut out = String::with_capacity(s.len());
        for c in s.chars() {
            if matches!(
                c,
                '\\' | '.' | '^' | '$' | '*' | '+' | '?' | '{' | '}' | '[' | ']' | '|' | '(' | ')'
            ) {
                out.push('\\');
            }
            out.push(c);
        }
        py_str_val(out)
    });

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
            ("IGNORECASE".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("I".to_owned(), py_int_val(FLAG_IGNORECASE)),
            ("MULTILINE".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("M".to_owned(), py_int_val(FLAG_MULTILINE)),
            ("DOTALL".to_owned(), py_int_val(FLAG_DOTALL)),
            ("S".to_owned(), py_int_val(FLAG_DOTALL)),
            ("VERBOSE".to_owned(), py_int_val(FLAG_VERBOSE)),
            ("X".to_owned(), py_int_val(FLAG_VERBOSE)),
        ],
    )
}

/// Internal helper for `warnings.filterwarnings` (matches pattern at start of `text`, like `re.match`).
pub(crate) fn regex_match_prefix(pat: &str, text: &str, icase: bool) -> bool {
    if pat.is_empty() {
        return true;
    }
    let flags = if icase { FLAG_IGNORECASE } else { 0 };
    let Ok(rx) = compile_regex(pat, flags) else {
        return false;
    };
    let chars: Vec<char> = text.chars().collect();
    match_at(&rx, &chars, 0, false).is_some()
}
