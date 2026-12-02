//! Linear-time PikeVM NFA compiler and executor.

#[allow(unused_imports)]
use super::*;

#[derive(Clone, Debug)]
pub(super) enum PikeInst {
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
pub(super) struct PikeProgram {
    pub(super) insts: Vec<PikeInst>,
    pub(super) num_groups: usize,
    /// Optional case-sensitive literal prefix for fast `search()` skipping.
    pub(super) lit_prefix: Vec<u32>,
    /// True if pattern starts with `^` (non-multiline) or `\A`.
    pub(super) anchored_start: bool,
}

pub(super) fn can_use_pikevm(node: &Node, budget: &mut usize) -> bool {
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

pub(super) fn extract_literal_prefix(node: &Node, out: &mut Vec<u32>) -> bool {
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

pub(super) fn starts_with_hard_anchor(node: &Node) -> bool {
    match node {
        Node::Anchor(AnchorKind::StartA | AnchorKind::Caret { multiline: false }) => true,
        Node::Group { inner, .. } => starts_with_hard_anchor(inner),
        Node::Seq(items) => items.first().is_some_and(starts_with_hard_anchor),
        _ => false,
    }
}

pub(super) fn compile_pike_node(node: &Node, insts: &mut Vec<PikeInst>) {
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

pub(super) fn try_compile_pike(ast: &Node, num_groups: usize) -> Option<PikeProgram> {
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
pub(super) struct PikeThread {
    pub(super) pc: usize,
    /// `slots[2*g]` = start, `slots[2*g+1]` = end (encoded as `usize::MAX` for unset).
    pub(super) slots: Vec<usize>,
    pub(super) lastindex: Option<usize>,
}

pub(super) const UNSET_SLOT: usize = usize::MAX;

#[derive(Clone, Debug)]
pub(super) struct MatchData {
    pub(super) groups: Vec<Option<(usize, usize)>>,
    pub(super) lastindex: Option<usize>,
}

pub(super) fn slots_to_match(
    slots: &[usize],
    num_groups: usize,
    lastindex: Option<usize>,
) -> MatchData {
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
pub(super) fn pike_add_thread(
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

pub(super) fn find_prefix_from(
    text: &[u32],
    prefix: &[u32],
    start: usize,
    endpos: usize,
) -> Option<usize> {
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

pub(super) fn pike_exec(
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
