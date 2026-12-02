//! CPython-exact backtracking regex VM and `CompiledRegex` entrypoints.

#[allow(unused_imports)]
use super::*;

#[derive(Clone)]
pub(super) struct BtState {
    pub(super) groups: Vec<Option<(usize, usize)>>,
    pub(super) lastindex: Option<usize>,
}

pub(super) type BtCont<'a> = dyn FnMut(usize, BtState) -> Option<(usize, BtState)> + 'a;

/// Evaluates `node` at `idx`, passing each match outcome `(end_idx, state)` to continuation `cont`.
/// Returns `Some((final_end, final_state))` as soon as `cont` accepts!
pub(super) fn bt_eval(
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

pub(super) fn bt_eval_seq(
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
pub(super) fn bt_eval_repeat(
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

pub(super) fn bt_match_at(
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
pub(super) struct CompiledRegex {
    pub(super) is_bytes: bool,
    pub(super) raw_str: String,
    pub(super) raw_bytes: Vec<u8>,
    pub(super) flags: i64,
    pub(super) ast: Node,
    pub(super) pike: Option<PikeProgram>,
    pub(super) num_groups: usize,
    pub(super) named_groups: Vec<(String, usize)>,
}

pub(super) struct PatternHandle;

impl CompiledRegex {
    pub(super) fn compile(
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

    pub(super) fn exec_match(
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

    pub(super) fn exec_search(&self, text: &[u32], pos: usize, endpos: usize) -> Option<MatchData> {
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

    pub(super) fn group_name_for_index(&self, idx: usize) -> Option<&str> {
        self.named_groups
            .iter()
            .find(|(_, i)| *i == idx)
            .map(|(n, _)| n.as_str())
    }

    pub(super) fn resolve_group_key(&self, key: PyVal) -> Result<usize, String> {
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
