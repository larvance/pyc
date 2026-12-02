//! Structural pattern matching (`match`/`case`), assignment targets, unpacking, augmented assign, and `del`.

use pyc_ast::{Expr, Operator, Pattern, Singleton, StmtMatch};

use crate::ir::{BlockId, CmpKind, IrOp, IrType, Terminator, ValueId};

use super::builder::FnBuilder;
use super::prescan::map_binop;

impl<'m, 'a> FnBuilder<'m, 'a> {
    pub(super) fn lower_match(&mut self, m: &'a StmtMatch) {
        let subj = self.lower_expr(&m.subject);
        let subj_loc = self.new_temp_local("match_subj");
        self.emit(IrType::Dyn, IrOp::StoreLocal(subj_loc, subj));
        let after_bb = self.new_block();

        for case in &m.cases {
            let next_case_bb = self.new_block();
            let cur_subj = self.emit(IrType::Dyn, IrOp::LoadLocal(subj_loc));
            self.lower_pattern(&case.pattern, cur_subj, next_case_bb);

            if let Some(guard) = &case.guard {
                let g_v = self.lower_expr(guard);
                let g_ok = self.emit(IrType::Bool, IrOp::DynTruthy(g_v));
                let body_bb = self.new_block();
                self.terminate(Terminator::branch(g_ok, body_bb, next_case_bb));
                self.cur_bb = body_bb;
            }

            self.lower_stmts(&case.body);
            if !self.is_terminated() {
                self.terminate(Terminator::jump(after_bb));
            }
            self.cur_bb = next_case_bb;
        }

        if !self.is_terminated() {
            self.terminate(Terminator::jump(after_bb));
        }
        self.cur_bb = after_bb;
    }

    pub(super) fn lower_pattern(&mut self, pat: &'a Pattern, subj: ValueId, fail_bb: BlockId) {
        match pat {
            Pattern::MatchSingleton(s) => {
                let target = match s.value {
                    Singleton::None => self.emit_none(),
                    Singleton::True => self.emit_boxed_bool(true),
                    Singleton::False => self.emit_boxed_bool(false),
                };
                let eq = self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Is, subj, target));
                let ok = self.emit(IrType::Bool, IrOp::DynTruthy(eq));
                let ok_bb = self.new_block();
                self.terminate(Terminator::branch(ok, ok_bb, fail_bb));
                self.cur_bb = ok_bb;
            }
            Pattern::MatchValue(v) => {
                let val = self.lower_expr(&v.value);
                let eq = self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Eq, subj, val));
                self.check_exc();
                let ok = self.emit(IrType::Bool, IrOp::DynTruthy(eq));
                let ok_bb = self.new_block();
                self.terminate(Terminator::branch(ok, ok_bb, fail_bb));
                self.cur_bb = ok_bb;
            }
            Pattern::MatchAs(a) => {
                if let Some(inner) = &a.pattern {
                    self.lower_pattern(inner, subj, fail_bb);
                }
                if let Some(name) = a.name {
                    self.store_symbol(name, subj);
                }
            }
            Pattern::MatchOr(o) => {
                let ok_bb = self.new_block();
                for sub in &o.patterns {
                    let try_next_bb = self.new_block();
                    self.lower_pattern(sub, subj, try_next_bb);
                    self.terminate(Terminator::jump(ok_bb));
                    self.cur_bb = try_next_bb;
                }
                self.terminate(Terminator::jump(fail_bb));
                self.cur_bb = ok_bb;
            }
            Pattern::MatchSequence(seq) => {
                let is_seq = self.emit(IrType::Bool, IrOp::IsSequence(subj));
                let len_bb = self.new_block();
                self.terminate(Terminator::branch(is_seq, len_bb, fail_bb));
                self.cur_bb = len_bb;

                let star_idx = seq
                    .patterns
                    .iter()
                    .position(|p| matches!(p, Pattern::MatchStar(_)));
                let actual_len = self.emit(IrType::Int64, IrOp::SeqLen(subj));
                let (cmp_kind, req_len) = if star_idx.is_some() {
                    (CmpKind::GtE, (seq.patterns.len() - 1) as i64)
                } else {
                    (CmpKind::Eq, seq.patterns.len() as i64)
                };
                let expected_len = self.emit(IrType::Int64, IrOp::ConstInt(req_len));
                let len_ok = self.emit(
                    IrType::Bool,
                    IrOp::IntCmp(cmp_kind, actual_len, expected_len),
                );
                let elem_bb = self.new_block();
                self.terminate(Terminator::branch(len_ok, elem_bb, fail_bb));
                self.cur_bb = elem_bb;

                if let Some(si) = star_idx {
                    for (i, p) in seq.patterns[..si].iter().enumerate() {
                        let item = self.emit(IrType::Dyn, IrOp::UnpackGet(subj, i as i64));
                        self.check_exc();
                        self.lower_pattern(p, item, fail_bb);
                    }
                    let after_count = (seq.patterns.len() - 1 - si) as i64;
                    if let Pattern::MatchStar(ms) = &seq.patterns[si]
                        && let Some(name) = ms.name
                    {
                        let slice =
                            self.emit(IrType::Dyn, IrOp::UnpackSlice(subj, si as i64, after_count));
                        self.check_exc();
                        self.store_symbol(name, slice);
                    }
                    for (offset, p) in seq.patterns[si + 1..].iter().enumerate() {
                        let neg = -((seq.patterns.len() - (si + 1 + offset)) as i64);
                        let item = self.emit(IrType::Dyn, IrOp::UnpackGet(subj, neg));
                        self.check_exc();
                        self.lower_pattern(p, item, fail_bb);
                    }
                } else {
                    for (i, p) in seq.patterns.iter().enumerate() {
                        let item = self.emit(IrType::Dyn, IrOp::UnpackGet(subj, i as i64));
                        self.check_exc();
                        self.lower_pattern(p, item, fail_bb);
                    }
                }
            }
            Pattern::MatchMapping(map) => {
                let is_map = self.emit(IrType::Bool, IrOp::IsMapping(subj));
                let body_bb = self.new_block();
                self.terminate(Terminator::branch(is_map, body_bb, fail_bb));
                self.cur_bb = body_bb;

                let mut matched_keys = Vec::with_capacity(map.keys.len());
                for (k_expr, p) in map.keys.iter().zip(map.patterns.iter()) {
                    let k_val = self.lower_expr(k_expr);
                    matched_keys.push(k_val);
                    let has_k = self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::In, k_val, subj));
                    self.check_exc();
                    let ok = self.emit(IrType::Bool, IrOp::DynTruthy(has_k));
                    let got_bb = self.new_block();
                    self.terminate(Terminator::branch(ok, got_bb, fail_bb));
                    self.cur_bb = got_bb;
                    let item = self.emit(IrType::Dyn, IrOp::GetItem(subj, k_val));
                    self.check_exc();
                    self.lower_pattern(p, item, fail_bb);
                }

                if let Some(rest_sym) = map.rest {
                    let rest_dict = self.emit(IrType::Dyn, IrOp::MakeDict(Vec::new()));
                    self.emit(IrType::Dyn, IrOp::DictUpdate(rest_dict, subj));
                    for k_val in matched_keys {
                        self.emit(IrType::Dyn, IrOp::DelItem(rest_dict, k_val));
                    }
                    self.store_symbol(rest_sym, rest_dict);
                }
            }
            Pattern::MatchClass(mc) => {
                let cls_v = self.lower_expr(&mc.cls);
                let isinstance_fn =
                    self.emit(IrType::Dyn, IrOp::LoadGlobal("isinstance".to_owned()));
                self.check_exc();
                let is_inst = self.emit(
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: isinstance_fn,
                        args: vec![subj, cls_v],
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                self.check_exc();
                let ok = self.emit(IrType::Bool, IrOp::DynTruthy(is_inst));
                let attrs_bb = self.new_block();
                self.terminate(Terminator::branch(ok, attrs_bb, fail_bb));
                self.cur_bb = attrs_bb;

                // Positional sub-patterns via `__match_args__` (when present) or builtin self-match.
                if !mc.patterns.is_empty() {
                    let has_ma_fn = self.emit(IrType::Dyn, IrOp::LoadGlobal("hasattr".to_owned()));
                    let ma_key =
                        self.emit(IrType::Dyn, IrOp::ConstStr("__match_args__".to_owned()));
                    let has_ma = self.emit(
                        IrType::Dyn,
                        IrOp::CallDyn {
                            callee: has_ma_fn,
                            args: vec![cls_v, ma_key],
                            kw_names: Vec::new(),
                            kw_vals: Vec::new(),
                        },
                    );
                    let has_ma_b = self.emit(IrType::Bool, IrOp::DynTruthy(has_ma));
                    let with_ma_bb = self.new_block();
                    let self_match_bb = self.new_block();
                    let pos_done_bb = self.new_block();
                    self.terminate(Terminator::branch(has_ma_b, with_ma_bb, self_match_bb));

                    self.cur_bb = with_ma_bb;
                    let ma = self.emit(
                        IrType::Dyn,
                        IrOp::GetAttr(cls_v, "__match_args__".to_owned()),
                    );
                    self.check_exc();
                    let ma_len = self.emit(IrType::Int64, IrOp::SeqLen(ma));
                    let need_len =
                        self.emit(IrType::Int64, IrOp::ConstInt(mc.patterns.len() as i64));
                    let enough =
                        self.emit(IrType::Bool, IrOp::IntCmp(CmpKind::GtE, ma_len, need_len));
                    let pos_ok_bb = self.new_block();
                    self.terminate(Terminator::branch(enough, pos_ok_bb, fail_bb));
                    self.cur_bb = pos_ok_bb;
                    for (i, p) in mc.patterns.iter().enumerate() {
                        let attr_name = self.emit(IrType::Dyn, IrOp::UnpackGet(ma, i as i64));
                        let getattr_fn =
                            self.emit(IrType::Dyn, IrOp::LoadGlobal("getattr".to_owned()));
                        let val = self.emit(
                            IrType::Dyn,
                            IrOp::CallDyn {
                                callee: getattr_fn,
                                args: vec![subj, attr_name],
                                kw_names: Vec::new(),
                                kw_vals: Vec::new(),
                            },
                        );
                        self.check_exc();
                        self.lower_pattern(p, val, fail_bb);
                    }
                    self.terminate(Terminator::jump(pos_done_bb));

                    self.cur_bb = self_match_bb;
                    if mc.patterns.len() == 1 {
                        self.lower_pattern(&mc.patterns[0], subj, fail_bb);
                        self.terminate(Terminator::jump(pos_done_bb));
                    } else {
                        self.terminate(Terminator::jump(fail_bb));
                    }

                    self.cur_bb = pos_done_bb;
                }

                for (&attr_sym, p) in mc.kwd_attrs.iter().zip(mc.kwd_patterns.iter()) {
                    let attr = self.mod_lowerer.interner.resolve(attr_sym).to_owned();
                    let hasattr_fn = self.emit(IrType::Dyn, IrOp::LoadGlobal("hasattr".to_owned()));
                    let attr_str = self.emit(IrType::Dyn, IrOp::ConstStr(attr.clone()));
                    let has_a = self.emit(
                        IrType::Dyn,
                        IrOp::CallDyn {
                            callee: hasattr_fn,
                            args: vec![subj, attr_str],
                            kw_names: Vec::new(),
                            kw_vals: Vec::new(),
                        },
                    );
                    let has_b = self.emit(IrType::Bool, IrOp::DynTruthy(has_a));
                    let get_bb = self.new_block();
                    self.terminate(Terminator::branch(has_b, get_bb, fail_bb));
                    self.cur_bb = get_bb;
                    let val = self.emit(IrType::Dyn, IrOp::GetAttr(subj, attr));
                    self.check_exc();
                    self.lower_pattern(p, val, fail_bb);
                }
            }
            Pattern::MatchStar(s) => {
                if let Some(name) = s.name {
                    self.store_symbol(name, subj);
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // Assignment, Augmented Assignment & Delete Targets
    // -----------------------------------------------------------------

    pub(super) fn lower_assign_target(&mut self, target: &'a Expr, val: ValueId) {
        match target {
            Expr::Name(n) => self.store_symbol(n.id, val),
            Expr::Attribute(a) => {
                let obj = self.lower_expr(&a.value);
                let attr = self.mod_lowerer.interner.resolve(a.attr).to_owned();
                self.emit(IrType::Dyn, IrOp::SetAttr(obj, attr, val));
                self.check_exc();
            }
            Expr::Subscript(s) => {
                let obj = self.lower_expr(&s.value);
                let idx = self.lower_expr(&s.slice);
                self.emit(IrType::Dyn, IrOp::SetItem(obj, idx, val));
                self.check_exc();
            }
            Expr::Tuple(t) => self.lower_unpack_target(&t.elts, val),
            Expr::List(l) => self.lower_unpack_target(&l.elts, val),
            Expr::Starred(s) => self.lower_assign_target(&s.value, val),
            _ => {}
        }
    }

    pub(super) fn lower_unpack_target(&mut self, elts: &'a [Expr], val: ValueId) {
        // Materialize any iterable into a sequence via `UnpackSlice(val, 0, 0)`.
        let seq = self.emit(IrType::Dyn, IrOp::UnpackSlice(val, 0, 0));
        self.check_exc();

        let star_idx = elts.iter().position(|e| matches!(e, Expr::Starred(_)));
        if let Some(si) = star_idx {
            for (i, elt) in elts[..si].iter().enumerate() {
                let item = self.emit(IrType::Dyn, IrOp::UnpackGet(seq, i as i64));
                self.check_exc();
                self.lower_assign_target(elt, item);
            }
            let after = (elts.len() - 1 - si) as i64;
            let mid = self.emit(IrType::Dyn, IrOp::UnpackSlice(seq, si as i64, after));
            self.check_exc();
            self.lower_assign_target(&elts[si], mid);
            for (offset, elt) in elts[si + 1..].iter().enumerate() {
                let neg = -((elts.len() - (si + 1 + offset)) as i64);
                let item = self.emit(IrType::Dyn, IrOp::UnpackGet(seq, neg));
                self.check_exc();
                self.lower_assign_target(elt, item);
            }
        } else {
            for (i, elt) in elts.iter().enumerate() {
                let item = self.emit(IrType::Dyn, IrOp::UnpackGet(seq, i as i64));
                self.check_exc();
                self.lower_assign_target(elt, item);
            }
        }
    }

    pub(super) fn lower_aug_assign(&mut self, target: &'a Expr, op: Operator, value: &'a Expr) {
        let binop = map_binop(op);
        match target {
            Expr::Name(n) => {
                let cur = self.load_symbol(n.id);
                let rhs = self.lower_expr(value);
                let res = self.emit(IrType::Dyn, IrOp::DynInplaceBinOp(binop, cur, rhs));
                self.check_exc();
                self.store_symbol(n.id, res);
            }
            Expr::Attribute(a) => {
                let obj = self.lower_expr(&a.value);
                let attr = self.mod_lowerer.interner.resolve(a.attr).to_owned();
                let cur = self.emit(IrType::Dyn, IrOp::GetAttr(obj, attr.clone()));
                self.check_exc();
                let rhs = self.lower_expr(value);
                let res = self.emit(IrType::Dyn, IrOp::DynInplaceBinOp(binop, cur, rhs));
                self.check_exc();
                self.emit(IrType::Dyn, IrOp::SetAttr(obj, attr, res));
                self.check_exc();
            }
            Expr::Subscript(s) => {
                let obj = self.lower_expr(&s.value);
                let idx = self.lower_expr(&s.slice);
                let cur = self.emit(IrType::Dyn, IrOp::GetItem(obj, idx));
                self.check_exc();
                let rhs = self.lower_expr(value);
                let res = self.emit(IrType::Dyn, IrOp::DynInplaceBinOp(binop, cur, rhs));
                self.check_exc();
                self.emit(IrType::Dyn, IrOp::SetItem(obj, idx, res));
                self.check_exc();
            }
            _ => {
                let _ = self.lower_expr(value);
            }
        }
    }

    pub(super) fn lower_delete_target(&mut self, target: &'a Expr) {
        match target {
            Expr::Name(n) => self.delete_symbol(n.id),
            Expr::Attribute(a) => {
                let obj = self.lower_expr(&a.value);
                let attr = self.mod_lowerer.interner.resolve(a.attr).to_owned();
                self.emit(IrType::Dyn, IrOp::DelAttr(obj, attr));
                self.check_exc();
            }
            Expr::Subscript(s) => {
                let obj = self.lower_expr(&s.value);
                let idx = self.lower_expr(&s.slice);
                self.emit(IrType::Dyn, IrOp::DelItem(obj, idx));
                self.check_exc();
            }
            Expr::Tuple(t) => {
                for elt in &t.elts {
                    self.lower_delete_target(elt);
                }
            }
            Expr::List(l) => {
                for elt in &l.elts {
                    self.lower_delete_target(elt);
                }
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------
}
