//! Cooper-Harvey-Kennedy dominator tree, dominance frontiers, and RPO traversal.

use rustc_hash::FxHashSet;

use pyc_ir::{BlockId, IrFunction, Terminator};

/// Dominator tree, dominance frontiers, and RPO back-edge analysis for an [`IrFunction`].
#[derive(Clone, Debug)]
pub struct DomTree {
    pub rpo: Vec<BlockId>,
    pub rpo_num: Vec<Option<usize>>,
    pub preds: Vec<Vec<BlockId>>,
    pub idom: Vec<Option<BlockId>>,
    pub children: Vec<Vec<BlockId>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
    pub dom_frontier: Vec<Vec<BlockId>>,
    pub has_back_edge: bool,
}

impl DomTree {
    /// Builds the dominator tree and dominance frontiers from entry block `BlockId(0)`.
    pub fn build(func: &IrFunction) -> Self {
        let n = func.blocks.len();
        let rpo = compute_rpo(func);
        let mut rpo_num = vec![None; n];
        for (pos, &bid) in rpo.iter().enumerate() {
            if bid.index() < n {
                rpo_num[bid.index()] = Some(pos);
            }
        }

        let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        let mut has_back_edge = false;
        for &bid in &rpo {
            let src_pos = rpo_num[bid.index()].unwrap_or(0);
            func.blocks[bid.index()].terminator.for_each_succ(|succ| {
                if succ.index() < n
                    && let Some(dst_pos) = rpo_num[succ.index()]
                {
                    preds[succ.index()].push(bid);
                    if dst_pos <= src_pos {
                        has_back_edge = true;
                    }
                }
            });
        }

        // Cooper-Harvey-Kennedy iterative dominator algorithm.
        let mut idom: Vec<Option<BlockId>> = vec![None; n];
        if n > 0 {
            idom[0] = Some(BlockId(0));
        }

        let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>]| -> BlockId {
            while b1 != b2 {
                let mut p1 = rpo_num[b1.index()].unwrap_or(0);
                let mut p2 = rpo_num[b2.index()].unwrap_or(0);
                while p1 > p2 {
                    b1 = idom[b1.index()].unwrap_or(BlockId(0));
                    p1 = rpo_num[b1.index()].unwrap_or(0);
                }
                while p2 > p1 {
                    b2 = idom[b2.index()].unwrap_or(BlockId(0));
                    p2 = rpo_num[b2.index()].unwrap_or(0);
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<BlockId> = None;
                for &p in &preds[b.index()] {
                    if idom[p.index()].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if new_idom.is_some() && idom[b.index()] != new_idom {
                    idom[b.index()] = new_idom;
                    changed = true;
                }
            }
        }

        let mut children: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            if let Some(d) = idom[b.index()]
                && d != b
            {
                children[d.index()].push(b);
            }
        }

        // Iterative DFS to compute Euler entry/exit times for O(1) dominance queries.
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        if n > 0 {
            let mut timer = 1u32;
            let mut stack: Vec<(BlockId, bool)> = vec![(BlockId(0), false)];
            while let Some((u, exit)) = stack.pop() {
                if exit {
                    tout[u.index()] = timer;
                    timer = timer.saturating_add(1);
                } else {
                    tin[u.index()] = timer;
                    timer = timer.saturating_add(1);
                    stack.push((u, true));
                    for &c in children[u.index()].iter().rev() {
                        stack.push((c, false));
                    }
                }
            }
        }

        // Dominance frontiers (Cooper-Harvey-Kennedy).
        let mut dom_frontier: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &b in &rpo {
            if preds[b.index()].len() < 2 {
                continue;
            }
            let Some(b_idom) = idom[b.index()] else {
                continue;
            };
            for &p in &preds[b.index()] {
                let mut runner = p;
                while runner != b_idom {
                    let df = &mut dom_frontier[runner.index()];
                    if !df.contains(&b) {
                        df.push(b);
                    }
                    let Some(next) = idom[runner.index()] else {
                        break;
                    };
                    if next == runner {
                        break;
                    }
                    runner = next;
                }
            }
        }

        Self {
            rpo,
            rpo_num,
            preds,
            idom,
            children,
            tin,
            tout,
            dom_frontier,
            has_back_edge,
        }
    }

    /// Returns `true` iff block `a` dominates block `b` (`a == b` is `true` for reachable blocks).
    #[inline]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let (ai, bi) = (a.index(), b.index());
        ai < self.tin.len()
            && bi < self.tin.len()
            && self.tin[ai] != 0
            && self.tin[bi] != 0
            && self.tin[ai] <= self.tin[bi]
            && self.tout[bi] <= self.tout[ai]
    }
}

pub(super) fn compute_rpo(func: &IrFunction) -> Vec<BlockId> {
    let mut visited = FxHashSet::default();
    let mut postorder = Vec::with_capacity(func.blocks.len());
    if func.blocks.is_empty() {
        return postorder;
    }
    let mut stack: Vec<(BlockId, bool)> = vec![(BlockId(0), false)];
    while let Some((bid, expanded)) = stack.pop() {
        if expanded {
            postorder.push(bid);
            continue;
        }
        if !visited.insert(bid) {
            continue;
        }
        stack.push((bid, true));
        if let Some(bb) = func.blocks.get(bid.index()) {
            match &bb.terminator {
                Terminator::Jump(t, _) => {
                    if !visited.contains(t) {
                        stack.push((*t, false));
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if !visited.contains(else_bb) {
                        stack.push((*else_bb, false));
                    }
                    if !visited.contains(then_bb) {
                        stack.push((*then_bb, false));
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
    }
    postorder.reverse();
    postorder
}

// =========================================================================
// 2. Pruned SSA Construction (`mem2reg`)
// =========================================================================
