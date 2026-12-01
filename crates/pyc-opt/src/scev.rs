//! Phase 28 Generalized Loop Scalar Evolution (SCEV) & Interval Bounds Analysis (`scev.rs`).
//!
//! Analyzes arbitrary natural loops (`for` and `while`) to recover:
//! - Affine add-recurrences `{start, +, step}_L` (both ascending `i += 1` and descending `j -= 1`),
//! - Loop header guard inequalities (`i < j`, `i < r`, `i < n`, `lo <= hi`, `r != 1`),
//! - Per-access bounds proofs (`AccessBoundProof::{ProvenInBounds, ProvenNonNeg, Unknown}`) enabling
//!   Tier-1 inline negative-wrap/bounds checks and Tier-2 full Bounds-Check Elimination (BCE) in
//!   `loop_opt.rs`,
//! - Overflow-free induction-step proofs when guarded by `SAFE_IDX_BOUND`.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    BinOpKind, BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, Terminator, ValueId,
};

use crate::mem2reg::DomTree;

/// Upper bound (`10^9`) matching `loop_opt::SAFE_IDX_BOUND`.
pub const SCEV_SAFE_BOUND: i64 = 1_000_000_000;

/// Scalar Evolution expression for an integer-valued SSA value or local inside a loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScevExpr {
    /// Compile-time signed 64-bit integer constant.
    Const(i64),
    /// Loop-invariant (or function-scoped) local variable.
    Local(LocalId),
    /// Affine add-recurrence `{start, +, step}` iterating at natural loop `loop_hdr`.
    AddRec {
        loop_hdr: BlockId,
        start: Box<ScevExpr>,
        step: i64,
    },
    /// Affine offset `base + offset` (e.g., `i + 1`, `r - 1`).
    AddOffset(Box<ScevExpr>, i64),
    /// Non-affine or unknown expression.
    Unknown,
}

impl ScevExpr {
    /// Adds a constant signed offset to this SCEV expression.
    pub fn add_const(self, offset: i64) -> Self {
        if offset == 0 {
            return self;
        }
        match self {
            ScevExpr::Const(k) => k
                .checked_add(offset)
                .map_or(ScevExpr::Unknown, ScevExpr::Const),
            ScevExpr::AddOffset(inner, prev) => match prev.checked_add(offset) {
                Some(0) => *inner,
                Some(sum) => ScevExpr::AddOffset(inner, sum),
                None => ScevExpr::Unknown,
            },
            ScevExpr::Unknown => ScevExpr::Unknown,
            other => ScevExpr::AddOffset(Box::new(other), offset),
        }
    }
}

/// Natural loop discovered by back-edge analysis over the dominator tree.
#[derive(Clone, Debug)]
pub struct ScevLoop {
    pub header: BlockId,
    pub body: FxHashSet<BlockId>,
    pub latches: Vec<BlockId>,
    pub outside_preds: Vec<BlockId>,
    /// Affine induction variables `loc -> (start, step)` updated strictly by `loc += step` in `body`.
    pub ivs: FxHashMap<LocalId, (ScevExpr, i64)>,
    /// Dominating header guard `(lhs, cmp, rhs)` holding throughout `guarded_blocks`.
    pub guard: Option<LoopGuard>,
}

/// Header branch guard holding on the entered loop body blocks.
#[derive(Clone, Debug)]
pub struct LoopGuard {
    pub lhs_local: LocalId,
    pub kind: CmpKind,
    pub rhs: ScevExpr,
    pub guarded_entry: BlockId,
}

/// Per-access bounds-check strength produced by SCEV for a specific `(BlockId, ValueId)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AccessBoundProof {
    /// Mathematically proven `0 <= idx < len(container)` (Tier-2 BCE: zero bounds check!).
    ProvenInBounds,
    /// Mathematically proven `idx >= 0` (Tier-1b: skip negative-wrap, check only `idx < len`!).
    ProvenNonNeg,
    /// General index (Tier-1a: inline negative-wrap `if idx < 0 { idx + len }` + `0 <= eff < len`!).
    Unknown,
}

/// Complete SCEV analysis for all natural loops in an [`IrFunction`].
#[derive(Clone, Debug)]
pub struct FunctionScev {
    pub dom: DomTree,
    pub loops: Vec<ScevLoop>,
    /// Map `loop_header -> index in self.loops`.
    pub loop_by_hdr: FxHashMap<BlockId, usize>,
    /// For each block, indices into `self.loops` containing this block, sorted innermost-first.
    pub loops_for_block: FxHashMap<BlockId, Vec<usize>>,
    /// Locals whose value is proven strictly `< bound_local` inside specific dominated blocks
    /// (e.g., `if r == n: return` makes `r < n` on the false branch if `r <= n`).
    strict_lt_guards: Vec<(BlockId, LocalId, LocalId)>,
    /// Locals whose value is proven `>= 0` inside specific dominated blocks.
    nonneg_guards: Vec<(BlockId, LocalId)>,
}

impl FunctionScev {
    /// Analyzes all natural loops, affine induction variables, and header/branch guards in `func`.
    pub fn analyze(func: &IrFunction) -> Self {
        let dom = DomTree::build(func);
        let n = func.blocks.len();
        let mut def_map: FxHashMap<ValueId, &IrInst> = FxHashMap::default();
        for &bid in &dom.rpo {
            for inst in &func.blocks[bid.index()].insts {
                def_map.insert(inst.result, inst);
            }
        }

        // 1. Discover all natural loops from dominator back-edges.
        let mut by_header: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        for &tail in &dom.rpo {
            func.blocks[tail.index()].terminator.for_each_succ(|succ| {
                if succ.index() < n && dom.dominates(succ, tail) {
                    by_header.entry(succ).or_default().push(tail);
                }
            });
        }

        let mut loops: Vec<ScevLoop> = Vec::new();
        for (hdr, latches) in by_header {
            let mut body: FxHashSet<BlockId> = FxHashSet::default();
            body.insert(hdr);
            let mut work: Vec<BlockId> = Vec::new();
            for &lt in &latches {
                if body.insert(lt) {
                    work.push(lt);
                }
            }
            while let Some(cur) = work.pop() {
                for &p in &dom.preds[cur.index()] {
                    if body.insert(p) {
                        work.push(p);
                    }
                }
            }
            let outside_preds: Vec<BlockId> = dom.preds[hdr.index()]
                .iter()
                .copied()
                .filter(|p| !body.contains(p))
                .collect();

            let ivs = discover_loop_ivs(func, hdr, &body, &outside_preds, &dom, &def_map);
            let guard = discover_loop_guard(func, hdr, &body, &def_map);
            loops.push(ScevLoop {
                header: hdr,
                body,
                latches,
                outside_preds,
                ivs,
                guard,
            });
        }

        // Sort loops innermost-first (smallest body first) for deterministic lookup.
        loops.sort_by_key(|l| (l.body.len(), l.header.0));
        let mut loop_by_hdr = FxHashMap::default();
        let mut loops_for_block: FxHashMap<BlockId, Vec<usize>> = FxHashMap::default();
        for (idx, lp) in loops.iter().enumerate() {
            loop_by_hdr.insert(lp.header, idx);
            for &b in &lp.body {
                loops_for_block.entry(b).or_default().push(idx);
            }
        }

        // 2. Discover dominating single-predecessor branch guards (`x >= 0`, `x < dim`, `x != dim`).
        let mut strict_lt_guards: Vec<(BlockId, LocalId, LocalId)> = Vec::new();
        let mut nonneg_guards: Vec<(BlockId, LocalId)> = Vec::new();
        for &bid in &dom.rpo {
            if let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } = func.blocks[bid.index()].terminator
                && then_bb != else_bb
                && let Some((kind, a, b)) = extract_cmp(cond, &def_map)
            {
                let la = unwrap_local(a, &def_map);
                let lb = unwrap_local(b, &def_map);
                let cb = unwrap_const_i64(b, &def_map);

                // `a < b` on `then_bb` (when `then_bb` has sole pred `bid`).
                if dom.preds[then_bb.index()].len() == 1 {
                    match kind {
                        CmpKind::Lt => {
                            if let (Some(x), Some(y)) = (la, lb) {
                                strict_lt_guards.push((then_bb, x, y));
                            }
                        }
                        CmpKind::Gt => {
                            if let (Some(x), Some(y)) = (la, lb) {
                                strict_lt_guards.push((then_bb, y, x));
                            }
                            if let (Some(x), Some(c)) = (la, cb)
                                && c >= -1
                            {
                                nonneg_guards.push((then_bb, x));
                            }
                        }
                        CmpKind::GtE => {
                            if let (Some(x), Some(c)) = (la, cb)
                                && c >= 0
                            {
                                nonneg_guards.push((then_bb, x));
                            }
                        }
                        _ => {}
                    }
                }
                if dom.preds[else_bb.index()].len() == 1 {
                    match kind {
                        CmpKind::GtE => {
                            if let (Some(x), Some(y)) = (la, lb) {
                                strict_lt_guards.push((else_bb, x, y));
                            }
                        }
                        CmpKind::LtE => {
                            if let (Some(x), Some(y)) = (la, lb) {
                                strict_lt_guards.push((else_bb, y, x));
                            }
                        }
                        CmpKind::Lt => {
                            if let (Some(x), Some(c)) = (la, cb)
                                && c >= 0
                            {
                                nonneg_guards.push((else_bb, x));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        Self {
            dom,
            loops,
            loop_by_hdr,
            loops_for_block,
            strict_lt_guards,
            nonneg_guards,
        }
    }

    /// Evaluates the SCEV expression for SSA value `val` at block `bid`.
    pub fn eval_val(
        &self,
        bid: BlockId,
        val: ValueId,
        def_map: &FxHashMap<ValueId, &IrInst>,
    ) -> ScevExpr {
        self.eval_val_rec(bid, val, def_map, 6)
    }

    fn eval_val_rec(
        &self,
        bid: BlockId,
        val: ValueId,
        def_map: &FxHashMap<ValueId, &IrInst>,
        depth: u8,
    ) -> ScevExpr {
        if depth == 0 {
            return ScevExpr::Unknown;
        }
        let Some(inst) = def_map.get(&val) else {
            return ScevExpr::Unknown;
        };
        match inst.op {
            IrOp::ConstInt(k) => ScevExpr::Const(k),
            IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s) => {
                self.eval_val_rec(bid, s, def_map, depth - 1)
            }
            IrOp::LoadLocal(loc) => self.eval_local(bid, loc),
            IrOp::IntAdd(a, b)
            | IrOp::CheckedIntAdd(a, b)
            | IrOp::DynBinOp(BinOpKind::Add, a, b) => {
                if let Some(c) = unwrap_const_i64(b, def_map) {
                    self.eval_val_rec(bid, a, def_map, depth - 1).add_const(c)
                } else if let Some(c) = unwrap_const_i64(a, def_map) {
                    self.eval_val_rec(bid, b, def_map, depth - 1).add_const(c)
                } else {
                    ScevExpr::Unknown
                }
            }
            IrOp::IntSub(a, b)
            | IrOp::CheckedIntSub(a, b)
            | IrOp::DynBinOp(BinOpKind::Sub, a, b) => {
                if let Some(c) = unwrap_const_i64(b, def_map)
                    && let Some(neg) = c.checked_neg()
                {
                    self.eval_val_rec(bid, a, def_map, depth - 1).add_const(neg)
                } else {
                    ScevExpr::Unknown
                }
            }
            _ => ScevExpr::Unknown,
        }
    }

    /// Resolves local `loc` at block `bid` to its innermost enclosing loop add-recurrence or `Local(loc)`.
    pub fn eval_local(&self, bid: BlockId, loc: LocalId) -> ScevExpr {
        if let Some(loop_idxs) = self.loops_for_block.get(&bid) {
            for &li in loop_idxs {
                let lp = &self.loops[li];
                if let Some((start, step)) = lp.ivs.get(&loc) {
                    return ScevExpr::AddRec {
                        loop_hdr: lp.header,
                        start: Box::new(start.clone()),
                        step: *step,
                    };
                }
            }
        }
        ScevExpr::Local(loc)
    }

    /// Returns `true` if `loc` is proven `>= 0` at block `bid` given `nonneg_locals` (preheader
    /// guarded non-negative locals like `n >= 0`).
    pub fn is_local_nonneg(
        &self,
        bid: BlockId,
        loc: LocalId,
        nonneg_locals: &FxHashSet<LocalId>,
    ) -> bool {
        if nonneg_locals.contains(&loc) {
            return true;
        }
        for &(gbb, gloc) in &self.nonneg_guards {
            if gloc == loc && self.dom.dominates(gbb, bid) {
                return true;
            }
        }
        // Check if `loc` is an ascending IV `{start >= 0, +, step > 0}` whose loop guard prevents wrap.
        if let Some(loop_idxs) = self.loops_for_block.get(&bid) {
            for &li in loop_idxs {
                let lp = &self.loops[li];
                if let Some((start, step)) = lp.ivs.get(&loc)
                    && *step > 0
                    && self.is_scev_nonneg_at(lp.header, start, nonneg_locals)
                    && let Some(ref g) = lp.guard
                    && g.lhs_local == loc
                    && matches!(g.kind, CmpKind::Lt | CmpKind::LtE)
                    && self.dom.dominates(g.guarded_entry, bid)
                {
                    return true;
                }
                // Converging two-pointer guard `while i < j:` -> if `i >= 0` and `bid` is inside
                // the guarded body, then `j > i >= 0` -> `j >= 1 >= 0`!
                if let Some(ref g) = lp.guard
                    && self.dom.dominates(g.guarded_entry, bid)
                    && matches!(g.kind, CmpKind::Lt | CmpKind::LtE)
                    && matches!(&g.rhs, ScevExpr::Local(rl) if *rl == loc)
                    && self.is_local_nonneg_without_two_ptr(bid, g.lhs_local, nonneg_locals)
                {
                    return true;
                }
            }
        }
        false
    }

    fn is_local_nonneg_without_two_ptr(
        &self,
        bid: BlockId,
        loc: LocalId,
        nonneg_locals: &FxHashSet<LocalId>,
    ) -> bool {
        if nonneg_locals.contains(&loc) {
            return true;
        }
        if let Some(loop_idxs) = self.loops_for_block.get(&bid) {
            for &li in loop_idxs {
                let lp = &self.loops[li];
                if let Some((start, step)) = lp.ivs.get(&loc)
                    && *step > 0
                    && matches!(start, ScevExpr::Const(c) if *c >= 0)
                    && let Some(ref g) = lp.guard
                    && g.lhs_local == loc
                    && matches!(g.kind, CmpKind::Lt | CmpKind::LtE)
                    && self.dom.dominates(g.guarded_entry, bid)
                {
                    return true;
                }
            }
        }
        false
    }

    fn is_scev_nonneg_at(
        &self,
        bid: BlockId,
        expr: &ScevExpr,
        nonneg_locals: &FxHashSet<LocalId>,
    ) -> bool {
        match expr {
            ScevExpr::Const(k) => *k >= 0,
            ScevExpr::Local(l) => {
                nonneg_locals.contains(l)
                    || self
                        .nonneg_guards
                        .iter()
                        .any(|&(gbb, gl)| gl == *l && self.dom.dominates(gbb, bid))
            }
            ScevExpr::AddOffset(inner, off) => {
                *off >= 0 && self.is_scev_nonneg_at(bid, inner, nonneg_locals)
            }
            _ => false,
        }
    }

    /// Proves Tier-2 (`ProvenInBounds`) or Tier-1b (`ProvenNonNeg`) bounds for a single subscript
    /// index `idx` at block `bid` accessing a pinned container whose length satisfies `len >= d` for
    /// every `d` in `len_ge_locals` (and `len >= 1` if `len_ge_one` is true).
    pub fn prove_access_bound(
        &self,
        bid: BlockId,
        idx: ValueId,
        def_map: &FxHashMap<ValueId, &IrInst>,
        len_ge_locals: &FxHashSet<LocalId>,
        nonneg_locals: &FxHashSet<LocalId>,
        len_ge_one: bool,
    ) -> AccessBoundProof {
        let scev = self.eval_val(bid, idx, def_map);
        match &scev {
            ScevExpr::Const(k) => {
                if *k == 0 && len_ge_one {
                    return AccessBoundProof::ProvenInBounds;
                }
                if *k >= 0 {
                    return AccessBoundProof::ProvenNonNeg;
                }
                AccessBoundProof::Unknown
            }
            ScevExpr::AddRec {
                loop_hdr,
                start,
                step,
            } => self.prove_addrec_offset(
                *loop_hdr,
                start,
                *step,
                0,
                bid,
                len_ge_locals,
                nonneg_locals,
            ),
            ScevExpr::AddOffset(inner, off) => match inner.as_ref() {
                ScevExpr::AddRec {
                    loop_hdr,
                    start,
                    step,
                } => self.prove_addrec_offset(
                    *loop_hdr,
                    start,
                    *step,
                    *off,
                    bid,
                    len_ge_locals,
                    nonneg_locals,
                ),
                ScevExpr::Local(loc) => {
                    if *off >= 0 && self.is_local_nonneg(bid, *loc, nonneg_locals) {
                        if *off == 0 && self.is_local_strictly_lt_any(bid, *loc, len_ge_locals) {
                            return AccessBoundProof::ProvenInBounds;
                        }
                        return AccessBoundProof::ProvenNonNeg;
                    }
                    AccessBoundProof::Unknown
                }
                _ => AccessBoundProof::Unknown,
            },
            ScevExpr::Local(loc) => {
                let nonneg = self.is_local_nonneg(bid, *loc, nonneg_locals);
                if nonneg && self.is_local_strictly_lt_any(bid, *loc, len_ge_locals) {
                    return AccessBoundProof::ProvenInBounds;
                }
                if nonneg {
                    return AccessBoundProof::ProvenNonNeg;
                }
                AccessBoundProof::Unknown
            }
            ScevExpr::Unknown => AccessBoundProof::Unknown,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_addrec_offset(
        &self,
        loop_hdr: BlockId,
        start: &ScevExpr,
        step: i64,
        offset: i64,
        bid: BlockId,
        len_ge_locals: &FxHashSet<LocalId>,
        nonneg_locals: &FxHashSet<LocalId>,
    ) -> AccessBoundProof {
        let Some(&li) = self.loop_by_hdr.get(&loop_hdr) else {
            return AccessBoundProof::Unknown;
        };
        let lp = &self.loops[li];

        // Case A: Ascending IV `{start >= 0, +, step > 0}` guarded by `iv < rhs`!
        if step > 0
            && let Some(ref g) = lp.guard
            && self.dom.dominates(g.guarded_entry, bid)
            && lp
                .ivs
                .get(&g.lhs_local)
                .is_some_and(|(s, st)| s == start && *st == step)
        {
            let nonneg = match start {
                ScevExpr::Const(c) => c.saturating_add(offset) >= 0,
                _ => offset >= 0 && self.is_scev_nonneg_at(loop_hdr, start, nonneg_locals),
            };
            if nonneg {
                if g.kind == CmpKind::Lt && offset <= 0 {
                    match &g.rhs {
                        ScevExpr::Local(ub) if len_ge_locals.contains(ub) => {
                            return AccessBoundProof::ProvenInBounds;
                        }
                        ScevExpr::Local(ub)
                            if self.is_local_strictly_lt_any(bid, *ub, len_ge_locals) =>
                        {
                            return AccessBoundProof::ProvenInBounds;
                        }
                        _ => {}
                    }
                }
                // `while i < r:` where `r < len` -> `i + 1 <= r < len` is ALSO proven in bounds!
                if g.kind == CmpKind::Lt
                    && offset == 1
                    && let ScevExpr::Local(ub) = &g.rhs
                    && self.is_local_strictly_lt_any(bid, *ub, len_ge_locals)
                {
                    return AccessBoundProof::ProvenInBounds;
                }
                return AccessBoundProof::ProvenNonNeg;
            }
        }

        // Case B: Descending IV `{k, +, -1}` in two-pointer `while i < j:`!
        if step < 0
            && offset >= 0
            && let Some(ref g) = lp.guard
            && self.dom.dominates(g.guarded_entry, bid)
            && matches!(g.kind, CmpKind::Lt | CmpKind::LtE)
            && let ScevExpr::Local(rl) = &g.rhs
            && lp
                .ivs
                .get(rl)
                .is_some_and(|(s, st)| s == start && *st == step)
            && self.is_local_nonneg_without_two_ptr(bid, g.lhs_local, nonneg_locals)
        {
            return AccessBoundProof::ProvenNonNeg;
        }

        AccessBoundProof::Unknown
    }

    fn is_local_strictly_lt_any(
        &self,
        bid: BlockId,
        loc: LocalId,
        bound_locals: &FxHashSet<LocalId>,
    ) -> bool {
        for &(gbb, gloc, bound) in &self.strict_lt_guards {
            if gloc == loc && bound_locals.contains(&bound) && self.dom.dominates(gbb, bid) {
                return true;
            }
        }
        // Also check enclosing loop header guards `loc < ub` where `ub` is in `bound_locals`.
        if let Some(loop_idxs) = self.loops_for_block.get(&bid) {
            for &li in loop_idxs {
                let lp = &self.loops[li];
                if let Some(ref g) = lp.guard
                    && g.lhs_local == loc
                    && g.kind == CmpKind::Lt
                    && self.dom.dominates(g.guarded_entry, bid)
                    && let ScevExpr::Local(ub) = &g.rhs
                    && bound_locals.contains(ub)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Returns `true` if updating `loc += delta` inside block `bid` is statically guaranteed not
    /// to overflow `i64` (e.g., an ascending IV bounded by a `SAFE_IDX_BOUND`-guarded local or
    /// a two-pointer descending IV bounded below by `0`).
    pub fn is_bounded_iv_step(
        &self,
        bid: BlockId,
        loc: LocalId,
        delta: i64,
        bounded_locals: &FxHashSet<LocalId>,
    ) -> bool {
        if delta.unsigned_abs() > 1024 {
            return false;
        }
        let Some(loop_idxs) = self.loops_for_block.get(&bid) else {
            return false;
        };
        for &li in loop_idxs {
            let lp = &self.loops[li];
            let Some((start, step)) = lp.ivs.get(&loc) else {
                continue;
            };
            if *step != delta {
                continue;
            }
            let Some(ref g) = lp.guard else {
                continue;
            };
            if !self.dom.dominates(g.guarded_entry, bid) {
                continue;
            }
            if delta > 0
                && g.lhs_local == loc
                && matches!(g.kind, CmpKind::Lt | CmpKind::LtE)
                && matches!(start, ScevExpr::Const(c) if (0..=SCEV_SAFE_BOUND).contains(c))
            {
                // `iv < rhs` with `delta == 1` can NEVER overflow `i64` for ANY `i64` `rhs`
                // because `iv < rhs <= i64::MAX` implies `iv + 1 <= i64::MAX`!
                if delta == 1 && g.kind == CmpKind::Lt {
                    return true;
                }
                match &g.rhs {
                    ScevExpr::Const(hi) if *hi <= SCEV_SAFE_BOUND => return true,
                    ScevExpr::Local(ub) if bounded_locals.contains(ub) => return true,
                    _ => {}
                }
            }
            if delta == -1
                && g.kind == CmpKind::Lt
                && let ScevExpr::Local(rl) = &g.rhs
                && *rl == loc
                && self.is_local_nonneg_without_two_ptr(bid, g.lhs_local, bounded_locals)
            {
                // `lhs < iv` with `lhs >= 0` implies `iv >= 1`, so `iv - 1 >= 0` NEVER underflows!
                return true;
            }
            if delta < 0
                && matches!(g.kind, CmpKind::Lt | CmpKind::LtE)
                && let ScevExpr::Local(rl) = &g.rhs
                && *rl == loc
                && self.is_local_nonneg_without_two_ptr(bid, g.lhs_local, bounded_locals)
            {
                return true;
            }
        }
        false
    }
}

/// Discovers affine induction variables `{start, +, step}` inside natural loop `(hdr, body)`.
fn discover_loop_ivs(
    func: &IrFunction,
    hdr: BlockId,
    body: &FxHashSet<BlockId>,
    outside_preds: &[BlockId],
    dom: &DomTree,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> FxHashMap<LocalId, (ScevExpr, i64)> {
    // Gather all stores to each local inside `body`.
    let mut body_stores: FxHashMap<LocalId, Vec<ValueId>> = FxHashMap::default();
    for &b in body {
        for inst in &func.blocks[b.index()].insts {
            if let IrOp::StoreLocal(loc, val) = inst.op {
                body_stores.entry(loc).or_default().push(val);
            }
        }
    }

    let mut ivs: FxHashMap<LocalId, (ScevExpr, i64)> = FxHashMap::default();
    for (loc, vals) in body_stores {
        if func.locals[loc.index()].is_cell {
            continue;
        }
        // Every store to `loc` inside `body` must be `loc + step` with the same non-zero `step`.
        let mut step_opt: Option<i64> = None;
        let mut ok = true;
        for val in vals {
            if let Some(d) = extract_self_add_const(val, loc, def_map)
                && d != 0
            {
                match step_opt {
                    None => step_opt = Some(d),
                    Some(prev) if prev == d => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                }
            } else {
                ok = false;
                break;
            }
        }
        let Some(step) = step_opt else {
            continue;
        };
        if !ok {
            continue;
        }

        // Find the unique dominating pre-loop initialization of `loc` right before `hdr`.
        let start = find_preloop_init(func, hdr, outside_preds, loc, dom, def_map);
        ivs.insert(loc, (start, step));
    }
    ivs
}

/// Resolves `loc`'s initial value along dominating pre-loop blocks into a `ScevExpr`.
fn find_preloop_init(
    func: &IrFunction,
    hdr: BlockId,
    outside_preds: &[BlockId],
    loc: LocalId,
    dom: &DomTree,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> ScevExpr {
    // Walk up the single-preheader / immediate dominator chain looking for the most recent
    // store to `loc` dominating `hdr`.
    let mut cur_opt = if outside_preds.len() == 1 {
        Some(outside_preds[0])
    } else {
        dom.idom[hdr.index()].filter(|&d| d != hdr)
    };
    let mut visited = FxHashSet::default();
    while let Some(cur) = cur_opt {
        if !visited.insert(cur) {
            break;
        }
        for inst in func.blocks[cur.index()].insts.iter().rev() {
            if let IrOp::StoreLocal(dst, val) = inst.op
                && dst == loc
            {
                if let Some(c) = unwrap_const_i64(val, def_map) {
                    return ScevExpr::Const(c);
                }
                if let Some(src_l) = unwrap_local(val, def_map) {
                    return ScevExpr::Local(src_l);
                }
                // Handle `hi = n - 1` or `lo = a + 1`.
                if let Some((base_l, off)) = extract_local_plus_const(val, def_map) {
                    return ScevExpr::Local(base_l).add_const(off);
                }
                return ScevExpr::Unknown;
            }
        }
        cur_opt = dom.idom[cur.index()].filter(|&d| d != cur);
    }
    ScevExpr::Unknown
}

/// Discovers the header comparison guard (`while i < j:`, `while i < r:`, `for i in range(n):`).
fn discover_loop_guard(
    func: &IrFunction,
    hdr: BlockId,
    body: &FxHashSet<BlockId>,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> Option<LoopGuard> {
    // Walk at most 2 unconditional/CheckExc header blocks (since DynCmp is followed by CheckExc -> DynTruthy -> Branch!).
    let mut cur = hdr;
    let mut cmp_info: Option<(CmpKind, ValueId, ValueId)> = None;
    for _step in 0..3 {
        let bb = &func.blocks[cur.index()];
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
            ..
        } = bb.terminator
        else {
            return None;
        };

        // Skip `CheckExc` branch (`then` = unwind outside loop, `else` = continuation inside loop).
        if def_map
            .get(&cond)
            .is_some_and(|i| matches!(i.op, IrOp::CheckExc))
        {
            if body.contains(&else_bb) && !body.contains(&then_bb) {
                // Capture any DynCmp immediately preceding CheckExc.
                for inst in bb.insts.iter().rev() {
                    if let IrOp::DynCmp(k, a, b) | IrOp::IntCmp(k, a, b) = inst.op {
                        cmp_info = Some((k, a, b));
                        break;
                    }
                }
                cur = else_bb;
                continue;
            }
            return None;
        }

        let extracted = extract_cmp(cond, def_map).or(cmp_info)?;
        let (raw_kind, a, b) = extracted;
        let then_in = body.contains(&then_bb);
        let else_in = body.contains(&else_bb);
        if then_in == else_in {
            return None;
        }
        let (kind, guarded_entry) = if then_in {
            (raw_kind, then_bb)
        } else {
            (invert_cmp(raw_kind)?, else_bb)
        };

        if let Some(lhs_local) = unwrap_local(a, def_map) {
            let rhs = if let Some(c) = unwrap_const_i64(b, def_map) {
                ScevExpr::Const(c)
            } else if let Some(rl) = unwrap_local(b, def_map) {
                ScevExpr::Local(rl)
            } else if let Some((rl, off)) = extract_local_plus_const(b, def_map) {
                ScevExpr::Local(rl).add_const(off)
            } else {
                ScevExpr::Unknown
            };
            return Some(LoopGuard {
                lhs_local,
                kind,
                rhs,
                guarded_entry,
            });
        }
        // Handle flipped comparison `0 < r` -> `r > 0`.
        if let Some(rhs_local) = unwrap_local(b, def_map) {
            let flipped = flip_cmp(kind)?;
            let lhs_as_rhs = if let Some(c) = unwrap_const_i64(a, def_map) {
                ScevExpr::Const(c)
            } else if let Some(ll) = unwrap_local(a, def_map) {
                ScevExpr::Local(ll)
            } else {
                ScevExpr::Unknown
            };
            return Some(LoopGuard {
                lhs_local: rhs_local,
                kind: flipped,
                rhs: lhs_as_rhs,
                guarded_entry,
            });
        }
        return None;
    }
    None
}

fn invert_cmp(k: CmpKind) -> Option<CmpKind> {
    match k {
        CmpKind::Lt => Some(CmpKind::GtE),
        CmpKind::LtE => Some(CmpKind::Gt),
        CmpKind::Gt => Some(CmpKind::LtE),
        CmpKind::GtE => Some(CmpKind::Lt),
        CmpKind::Eq => Some(CmpKind::NotEq),
        CmpKind::NotEq => Some(CmpKind::Eq),
        _ => None,
    }
}

fn flip_cmp(k: CmpKind) -> Option<CmpKind> {
    match k {
        CmpKind::Lt => Some(CmpKind::Gt),
        CmpKind::LtE => Some(CmpKind::GtE),
        CmpKind::Gt => Some(CmpKind::Lt),
        CmpKind::GtE => Some(CmpKind::LtE),
        CmpKind::Eq => Some(CmpKind::Eq),
        CmpKind::NotEq => Some(CmpKind::NotEq),
        _ => None,
    }
}

fn extract_cmp(
    mut v: ValueId,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> Option<(CmpKind, ValueId, ValueId)> {
    for _ in 0..4 {
        let inst = def_map.get(&v)?;
        match inst.op {
            IrOp::IntCmp(k, a, b) | IrOp::DynCmp(k, a, b) => return Some((k, a, b)),
            IrOp::DynTruthy(s) | IrOp::UnboxBool(s) | IrOp::BoxBool(s) | IrOp::Copy(s) => v = s,
            _ => return None,
        }
    }
    None
}

fn unwrap_const_i64(mut v: ValueId, def_map: &FxHashMap<ValueId, &IrInst>) -> Option<i64> {
    for _ in 0..4 {
        let inst = def_map.get(&v)?;
        match inst.op {
            IrOp::ConstInt(k) => return Some(k),
            IrOp::BoxInt(s) | IrOp::UnboxInt(s) | IrOp::Copy(s) => v = s,
            _ => return None,
        }
    }
    None
}

fn unwrap_local(mut v: ValueId, def_map: &FxHashMap<ValueId, &IrInst>) -> Option<LocalId> {
    for _ in 0..4 {
        let inst = def_map.get(&v)?;
        match inst.op {
            IrOp::LoadLocal(loc) => return Some(loc),
            IrOp::BoxInt(s) | IrOp::UnboxInt(s) | IrOp::Copy(s) => v = s,
            _ => return None,
        }
    }
    None
}

fn extract_local_plus_const(
    mut v: ValueId,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> Option<(LocalId, i64)> {
    for _ in 0..3 {
        let inst = def_map.get(&v)?;
        match inst.op {
            IrOp::Copy(s) | IrOp::BoxInt(s) | IrOp::UnboxInt(s) => v = s,
            IrOp::IntAdd(a, b)
            | IrOp::CheckedIntAdd(a, b)
            | IrOp::DynBinOp(BinOpKind::Add, a, b)
            | IrOp::DynInplaceBinOp(BinOpKind::Add, a, b) => {
                if let (Some(l), Some(c)) = (unwrap_local(a, def_map), unwrap_const_i64(b, def_map))
                {
                    return Some((l, c));
                }
                if let (Some(c), Some(l)) = (unwrap_const_i64(a, def_map), unwrap_local(b, def_map))
                {
                    return Some((l, c));
                }
                return None;
            }
            IrOp::IntSub(a, b)
            | IrOp::CheckedIntSub(a, b)
            | IrOp::DynBinOp(BinOpKind::Sub, a, b)
            | IrOp::DynInplaceBinOp(BinOpKind::Sub, a, b) => {
                if let (Some(l), Some(c)) = (unwrap_local(a, def_map), unwrap_const_i64(b, def_map))
                {
                    return c.checked_neg().map(|neg| (l, neg));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn extract_self_add_const(
    v: ValueId,
    target_loc: LocalId,
    def_map: &FxHashMap<ValueId, &IrInst>,
) -> Option<i64> {
    let (base, off) = extract_local_plus_const(v, def_map)?;
    if base == target_loc { Some(off) } else { None }
}

/// Checks whether a value has `IrType::Int64` or unboxes cleanly from a known integer local/op.
pub fn is_int_typed(inst: &IrInst) -> bool {
    inst.ty == IrType::Int64
        || matches!(
            inst.op,
            IrOp::BoxInt(_)
                | IrOp::ConstInt(_)
                | IrOp::CheckedIntAdd(_, _)
                | IrOp::CheckedIntSub(_, _)
                | IrOp::CheckedIntMul(_, _)
        )
}
