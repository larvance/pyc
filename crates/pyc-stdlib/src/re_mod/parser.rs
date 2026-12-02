//! Regular expression pattern parser.

#[allow(unused_imports)]
use super::*;

impl RegexParser {
    pub(super) fn new(
        units: Vec<u32>,
        is_bytes: bool,
        initial_flags: i64,
    ) -> Result<Self, RegexError> {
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
    pub(super) fn is_unicode(&self) -> bool {
        !self.is_bytes && (self.flags & FLAG_ASCII) == 0
    }

    #[inline]
    pub(super) fn is_icase(&self) -> bool {
        (self.flags & FLAG_IGNORECASE) != 0
    }

    #[inline]
    pub(super) fn is_multiline(&self) -> bool {
        (self.flags & FLAG_MULTILINE) != 0
    }

    #[inline]
    pub(super) fn is_dotall(&self) -> bool {
        (self.flags & FLAG_DOTALL) != 0
    }

    #[inline]
    pub(super) fn is_verbose(&self) -> bool {
        (self.flags & FLAG_VERBOSE) != 0
    }

    #[inline]
    pub(super) fn peek(&self) -> Option<u32> {
        self.units.get(self.pos).copied()
    }

    #[inline]
    pub(super) fn peek_at(&self, offset: usize) -> Option<u32> {
        self.units.get(self.pos + offset).copied()
    }

    #[inline]
    pub(super) fn bump(&mut self) -> Option<u32> {
        let u = self.peek()?;
        self.pos += 1;
        Some(u)
    }

    pub(super) fn skip_verbose(&mut self) {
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

    pub(super) fn parse(mut self) -> Result<ParsedRegex, RegexError> {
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

    pub(super) fn parse_alt(&mut self, top_level: bool) -> Result<Node, RegexError> {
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

    pub(super) fn parse_seq(&mut self, allow_global_flags: bool) -> Result<Node, RegexError> {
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

    pub(super) fn parse_atom(
        &mut self,
        allow_global_flags: bool,
    ) -> Result<Option<Node>, RegexError> {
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
